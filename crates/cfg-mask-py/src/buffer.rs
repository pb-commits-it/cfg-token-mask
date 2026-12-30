//! Zero-copy PEP 3118 / PEP 688 writable C-contiguous `Py_buffer` RAII guard.

use pyo3::exceptions::{PyBufferError, PyValueError};
use pyo3::ffi::{PyObject, Py_ssize_t};
use pyo3::prelude::*;
use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_ulong, c_void};
use std::pin::Pin;
use std::ptr::{self, NonNull};

const PYBUF_WRITABLE: c_int = 0x0001;
const PYBUF_FORMAT: c_int = 0x0004;
const PYBUF_ND: c_int = 0x0008;
const PYBUF_STRIDES: c_int = 0x0010 | PYBUF_ND;
// CPython stable ABI `Py_buffer` layout (PEP 3118; part of Limited API from Python 3.11+ on Windows,
// and exported across CPython 3.10+ on Unix/macOS).
const PYBUF_REQ_FLAGS: c_int = PYBUF_WRITABLE | PYBUF_FORMAT | PYBUF_STRIDES;

#[repr(C)]
struct RawPyBuffer {
    buf: *mut c_void,
    obj: *mut PyObject,
    len: Py_ssize_t,
    itemsize: Py_ssize_t,
    readonly: c_int,
    ndim: c_int,
    format: *mut c_char,
    shape: *mut Py_ssize_t,
    strides: *mut Py_ssize_t,
    suboffsets: *mut Py_ssize_t,
    internal: *mut c_void,
}

impl RawPyBuffer {
    const fn zeroed() -> Self {
        Self {
            buf: ptr::null_mut(),
            obj: ptr::null_mut(),
            len: 0,
            itemsize: 0,
            readonly: 0,
            ndim: 0,
            format: ptr::null_mut(),
            shape: ptr::null_mut(),
            strides: ptr::null_mut(),
            suboffsets: ptr::null_mut(),
            internal: ptr::null_mut(),
        }
    }
}

extern "C" {
    fn PyObject_GetBuffer(obj: *mut PyObject, view: *mut RawPyBuffer, flags: c_int) -> c_int;
    fn PyBuffer_Release(view: *mut RawPyBuffer);
}

pub(crate) trait BufferScalar: Copy {
    const NAME: &'static str;
    fn matches_format(fmt: &[u8]) -> bool;
}

impl BufferScalar for f32 {
    const NAME: &'static str = "float32";
    fn matches_format(fmt: &[u8]) -> bool {
        if cfg!(target_endian = "little") {
            matches!(fmt, b"f" | b"@f" | b"=f" | b"<f")
        } else {
            matches!(fmt, b"f" | b"@f" | b"=f" | b">f" | b"!f")
        }
    }
}

impl BufferScalar for u64 {
    const NAME: &'static str = "uint64";
    fn matches_format(fmt: &[u8]) -> bool {
        let q_ok = if cfg!(target_endian = "little") {
            matches!(fmt, b"Q" | b"@Q" | b"=Q" | b"<Q")
        } else {
            matches!(fmt, b"Q" | b"@Q" | b"=Q" | b">Q" | b"!Q")
        };
        let l_ok = std::mem::size_of::<c_ulong>() == 8
            && if cfg!(target_endian = "little") {
                matches!(fmt, b"L" | b"@L" | b"=L" | b"<L")
            } else {
                matches!(fmt, b"L" | b"@L" | b"=L" | b">L" | b"!L")
            };
        q_ok || l_ok
    }
}

struct PinnedPyBuffer {
    inner: Pin<Box<RawPyBuffer>>,
}

impl Drop for PinnedPyBuffer {
    fn drop(&mut self) {
        let ptr: *mut RawPyBuffer = &mut *self.inner;
        // SAFETY: `self.inner` was initialized by a successful `PyObject_GetBuffer` call at a
        // pinned heap address, and `PinnedPyBuffer` is strictly stack-scoped while holding the GIL.
        unsafe { PyBuffer_Release(ptr) };
    }
}

/// Acquires a writable, C-contiguous, 1-D, aligned slice of `T` of exact `expected_len` elements
/// and executes pure-Rust closure `f` with zero heap copies and zero Python re-entrancy.
pub(crate) fn with_writable_1d_buffer<T, F, R>(
    obj: &Bound<'_, PyAny>,
    expected_len: usize,
    f: F,
) -> PyResult<R>
where
    T: BufferScalar,
    F: FnOnce(&mut [T]) -> R,
{
    let py = obj.py();
    let mut boxed = Box::pin(RawPyBuffer::zeroed());
    let raw_ptr: *mut RawPyBuffer = &mut *boxed;
    // SAFETY: `obj.as_ptr()` is a valid borrowed `PyObject*` under the GIL and `raw_ptr` points to
    // a pinned `RawPyBuffer` matching CPython's ABI.
    let rc = unsafe { PyObject_GetBuffer(obj.as_ptr(), raw_ptr, PYBUF_REQ_FLAGS) };
    if rc != 0 {
        let err = PyErr::fetch(py);
        if err.is_instance_of::<PyValueError>(py) {
            return Err(PyBufferError::new_err(format!(
                "writable buffer rejected: {err}"
            )));
        }
        return Err(err);
    }
    let guard = PinnedPyBuffer { inner: boxed };
    let view = &*guard.inner;

    if view.readonly != 0 {
        return Err(PyBufferError::new_err("target buffer is read-only"));
    }
    if !view.suboffsets.is_null() {
        return Err(PyBufferError::new_err(
            "indirect suboffset buffers are not supported",
        ));
    }
    if view.ndim != 1 || view.shape.is_null() {
        return Err(PyValueError::new_err(format!(
            "expected 1-D {} buffer, got ndim={}",
            T::NAME,
            view.ndim
        )));
    }
    let fmt_bytes = if view.format.is_null() {
        b"B".as_slice()
    } else {
        // SAFETY: `PYBUF_FORMAT` guarantees a NUL-terminated format string when non-null.
        unsafe { CStr::from_ptr(view.format).to_bytes() }
    };
    let elem_size = std::mem::size_of::<T>();
    if !T::matches_format(fmt_bytes) || view.itemsize != elem_size as Py_ssize_t {
        return Err(PyValueError::new_err(format!(
            "expected {} buffer (itemsize={elem_size}), got format={:?} itemsize={}",
            T::NAME,
            String::from_utf8_lossy(fmt_bytes),
            view.itemsize
        )));
    }
    // SAFETY: `ndim == 1` and `!view.shape.is_null()` verified above.
    let shape0 = unsafe { *view.shape };
    let expected_bytes = expected_len
        .checked_mul(elem_size)
        .and_then(|b| Py_ssize_t::try_from(b).ok())
        .ok_or_else(|| PyValueError::new_err("buffer length overflow"))?;
    if shape0 != expected_len as Py_ssize_t || view.len != expected_bytes {
        return Err(PyValueError::new_err(format!(
            "expected {} buffer of length {expected_len}, got {shape0}",
            T::NAME
        )));
    }
    if !view.strides.is_null() {
        // SAFETY: `ndim == 1` and `!view.strides.is_null()` verified above.
        let stride0 = unsafe { *view.strides };
        if stride0 != elem_size as Py_ssize_t {
            return Err(PyBufferError::new_err("buffer is not C-contiguous"));
        }
    }
    let data_ptr: *mut T = if expected_len == 0 {
        NonNull::<T>::dangling().as_ptr()
    } else {
        if view.buf.is_null() {
            return Err(PyBufferError::new_err("buffer data pointer is null"));
        }
        if (view.buf as usize) % std::mem::align_of::<T>() != 0 {
            return Err(PyBufferError::new_err(format!(
                "buffer pointer {:p} is not {}-byte aligned for {}",
                view.buf,
                std::mem::align_of::<T>(),
                T::NAME
            )));
        }
        view.buf.cast::<T>()
    };

    // SAFETY: `data_ptr` is non-null, aligned for `T`, writable, and C-contiguous over
    // `expected_len` elements while the GIL is held; `f` is pure Rust with zero Python re-entrancy.
    // As with all PEP 3118 consumers, callers must not concurrently mutate the backing memory from
    // an external non-GIL thread during this call.
    let out = {
        let slice = unsafe { std::slice::from_raw_parts_mut(data_ptr, expected_len) };
        f(slice)
    };
    drop(guard);
    Ok(out)
}
