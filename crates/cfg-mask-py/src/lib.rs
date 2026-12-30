//! PyO3 `abi3-py310` bindings for `cfg_token_mask` (`0` torch/numpy compile-time link deps).

mod buffer;

use buffer::{with_writable_1d_buffer, with_writable_2d_buffer};
use cfg_mask_core::{
    CompileLimits, CompiledArtifact, CompiledGrammar as CoreGrammar, MaskSnapshot, OwnedMaskState,
    VocabIndex as CoreVocab, DEFAULT_MAX_CFGM_DECODED_BYTES,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

const BATCH_PARALLEL_MIN_ROWS: usize = 8;
const BATCH_PARALLEL_MIN_ELEMS: usize = 2_097_152; // 8 MiB of f32 logits (measured crossover)
const BATCH_ELEMS_PER_WORKER: usize = 1_048_576; // 4 MiB per worker amortizes OS thread spawn
const BATCH_PARALLEL_MAX_WORKERS: usize = 16;

#[pyclass(name = "VocabIndex", frozen)]
pub struct PyVocabIndex {
    inner: Arc<CoreVocab>,
}

#[pymethods]
impl PyVocabIndex {
    #[staticmethod]
    #[pyo3(signature = (raw_bytes, eos_token_id=None))]
    pub fn from_hf_tokenizer_json(
        raw_bytes: &Bound<'_, PyAny>,
        eos_token_id: Option<u32>,
    ) -> PyResult<Self> {
        let bytes: Vec<u8> = if let Ok(b) = raw_bytes.extract::<Vec<u8>>() {
            b
        } else if let Ok(s) = raw_bytes.extract::<String>() {
            s.into_bytes()
        } else {
            return Err(PyValueError::new_err(
                "raw_bytes must be bytes, bytearray, or str",
            ));
        };
        let vocab = CoreVocab::from_hf_tokenizer_json_with_eos(&bytes, eos_token_id)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Arc::new(vocab),
        })
    }

    #[staticmethod]
    pub fn from_byte_tokens(tokens: Vec<Vec<u8>>, eos_token_id: u32) -> PyResult<Self> {
        let vocab = CoreVocab::from_byte_tokens(&tokens, eos_token_id)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Arc::new(vocab),
        })
    }

    #[staticmethod]
    pub fn synthetic_bpe(vocab_size: usize) -> PyResult<Self> {
        let vocab = CoreVocab::synthetic_bpe(vocab_size)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Arc::new(vocab),
        })
    }

    #[getter]
    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    #[getter]
    pub fn eos_token_id(&self) -> u32 {
        self.inner.eos_token_id()
    }

    pub fn sha256<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.sha256())
    }
}

fn parse_opt_sha256(raw: Option<&[u8]>, name: &str) -> PyResult<Option<[u8; 32]>> {
    match raw {
        Some(b) => Ok(Some(b.try_into().map_err(|_| {
            PyValueError::new_err(format!("{name} must be 32 bytes"))
        })?)),
        None => Ok(None),
    }
}

#[pyclass(name = "CompiledGrammar", frozen)]
pub struct PyCompiledGrammar {
    inner: Arc<CoreGrammar>,
}

fn validate_py_limits(
    max_dfa_states: u32,
    max_stack_depth: u16,
    max_schema_bytes: usize,
) -> PyResult<CompileLimits> {
    if !(1..=262_144).contains(&max_dfa_states) {
        return Err(PyValueError::new_err(
            "max_dfa_states must be in 1..=262144",
        ));
    }
    if !(1..=2_048).contains(&max_stack_depth) {
        return Err(PyValueError::new_err("max_stack_depth must be in 1..=2048"));
    }
    if !(1..=16_777_216).contains(&max_schema_bytes) {
        return Err(PyValueError::new_err(
            "max_schema_bytes must be in 1..=16777216",
        ));
    }
    Ok(CompileLimits {
        max_dfa_states,
        max_stack_depth,
        max_schema_bytes,
    })
}

#[pymethods]
impl PyCompiledGrammar {
    #[staticmethod]
    #[pyo3(signature = (schema_str, vocab, max_dfa_states=65_536, max_stack_depth=512, max_schema_bytes=1_048_576))]
    pub fn from_json_schema(
        py: Python<'_>,
        schema_str: &str,
        vocab: &PyVocabIndex,
        max_dfa_states: u32,
        max_stack_depth: u16,
        max_schema_bytes: usize,
    ) -> PyResult<Self> {
        let lim = validate_py_limits(max_dfa_states, max_stack_depth, max_schema_bytes)?;
        let vocab_arc = Arc::clone(&vocab.inner);
        let g = py
            .detach(|| CoreGrammar::compile_json_schema(schema_str, &vocab_arc, lim))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner: Arc::new(g) })
    }

    #[staticmethod]
    #[pyo3(signature = (ebnf_str, vocab, max_dfa_states=65_536, max_stack_depth=512, max_schema_bytes=1_048_576))]
    pub fn from_ebnf(
        py: Python<'_>,
        ebnf_str: &str,
        vocab: &PyVocabIndex,
        max_dfa_states: u32,
        max_stack_depth: u16,
        max_schema_bytes: usize,
    ) -> PyResult<Self> {
        let lim = validate_py_limits(max_dfa_states, max_stack_depth, max_schema_bytes)?;
        let vocab_arc = Arc::clone(&vocab.inner);
        let g = py
            .detach(|| CoreGrammar::compile_ebnf(ebnf_str, &vocab_arc, lim))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner: Arc::new(g) })
    }

    #[staticmethod]
    #[pyo3(signature = (raw_bytes, expected_vocab_sha, expected_grammar_sha=None))]
    pub fn from_cache_bytes(
        py: Python<'_>,
        raw_bytes: &[u8],
        expected_vocab_sha: &[u8],
        expected_grammar_sha: Option<&[u8]>,
    ) -> PyResult<Self> {
        let sha: [u8; 32] = expected_vocab_sha
            .try_into()
            .map_err(|_| PyValueError::new_err("expected_vocab_sha must be 32 bytes"))?;
        let g_sha = parse_opt_sha256(expected_grammar_sha, "expected_grammar_sha")?;
        let g = py
            .detach(|| CoreGrammar::from_cache_bytes_verified(raw_bytes, sha, g_sha))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner: Arc::new(g) })
    }

    pub fn to_cache_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self
            .inner
            .try_to_cache_bytes(DEFAULT_MAX_CFGM_DECODED_BYTES)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyo3(signature = (vocab, max_decoded_bytes=None))]
    pub fn to_cfgm_bytes<'py>(
        &self,
        py: Python<'py>,
        vocab: &PyVocabIndex,
        max_decoded_bytes: Option<usize>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let vocab_arc = Arc::clone(&vocab.inner);
        let grammar_arc = Arc::clone(&self.inner);
        let bytes = py
            .detach(|| match max_decoded_bytes {
                Some(budget) => grammar_arc.to_cfgm_bytes_with_budget(&vocab_arc, budget),
                None => grammar_arc.to_cfgm_bytes(&vocab_arc),
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[staticmethod]
    #[pyo3(signature = (raw_bytes, vocab, expected_grammar_sha=None, max_decoded_bytes=None))]
    pub fn from_cfgm_bytes_with_vocab(
        py: Python<'_>,
        raw_bytes: &[u8],
        vocab: &PyVocabIndex,
        expected_grammar_sha: Option<&[u8]>,
        max_decoded_bytes: Option<usize>,
    ) -> PyResult<Self> {
        let g_sha = parse_opt_sha256(expected_grammar_sha, "expected_grammar_sha")?;
        let budget = max_decoded_bytes.unwrap_or(DEFAULT_MAX_CFGM_DECODED_BYTES);
        let vocab_arc = Arc::clone(&vocab.inner);
        let g = py
            .detach(|| {
                CoreGrammar::from_cfgm_bytes_with_vocab_and_budget(
                    raw_bytes, &vocab_arc, g_sha, budget,
                )
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner: Arc::new(g) })
    }

    #[staticmethod]
    #[pyo3(signature = (raw_bytes, expected_vocab_sha=None, expected_grammar_sha=None, max_decoded_bytes=None))]
    pub fn from_cfgm_bytes(
        py: Python<'_>,
        raw_bytes: &[u8],
        expected_vocab_sha: Option<&[u8]>,
        expected_grammar_sha: Option<&[u8]>,
        max_decoded_bytes: Option<usize>,
    ) -> PyResult<(PyVocabIndex, Self)> {
        let v_sha = parse_opt_sha256(expected_vocab_sha, "expected_vocab_sha")?;
        let g_sha = parse_opt_sha256(expected_grammar_sha, "expected_grammar_sha")?;
        let budget = max_decoded_bytes.unwrap_or(DEFAULT_MAX_CFGM_DECODED_BYTES);
        let art = py
            .detach(|| {
                CompiledArtifact::from_cfgm_bytes_with_budget(raw_bytes, v_sha, g_sha, budget)
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            PyVocabIndex {
                inner: Arc::new(art.vocab),
            },
            Self {
                inner: Arc::new(art.grammar),
            },
        ))
    }

    pub fn new_matcher(&self) -> PyMatcher {
        PyMatcher {
            state: OwnedMaskState::new(Arc::clone(&self.inner)),
            vocab_size: self.inner.vocab_size(),
            stride_u64: self.inner.bitset_stride_u64(),
        }
    }

    #[getter]
    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    #[getter]
    pub fn eos_token_id(&self) -> u32 {
        self.inner.eos_token_id()
    }

    #[getter]
    pub fn num_pda_states(&self) -> usize {
        self.inner.num_pda_states()
    }

    #[getter]
    pub fn bitset_stride_u64(&self) -> usize {
        self.inner.bitset_stride_u64()
    }

    #[getter]
    pub fn pda_fingerprint<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.pda_fingerprint())
    }

    #[getter]
    pub fn vocab_sha256<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.vocab_sha256())
    }

    #[getter]
    pub fn grammar_sha256<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.grammar_sha256())
    }
}

#[pyclass(name = "MatcherSnapshot", frozen)]
pub struct PyMatcherSnapshot {
    inner: MaskSnapshot,
}

#[pymethods]
impl PyMatcherSnapshot {
    #[getter]
    pub fn is_terminated(&self) -> bool {
        self.inner.is_terminated()
    }

    #[getter]
    pub fn pda_fingerprint<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.pda_fingerprint())
    }
}

#[pyclass(name = "BatchAcceptResult", frozen)]
pub struct PyBatchAcceptResult {
    accepted: usize,
    reached_eos: bool,
    first_error: Option<String>,
}

#[pymethods]
impl PyBatchAcceptResult {
    #[getter]
    pub fn accepted(&self) -> usize {
        self.accepted
    }

    #[getter]
    pub fn reached_eos(&self) -> bool {
        self.reached_eos
    }

    #[getter]
    pub fn first_error(&self) -> Option<&str> {
        self.first_error.as_deref()
    }
}

#[pyclass(name = "Matcher")]
pub struct PyMatcher {
    state: OwnedMaskState,
    vocab_size: usize,
    stride_u64: usize,
}

#[pymethods]
impl PyMatcher {
    pub fn fill_bitmask(&self, uint64_buf: &Bound<'_, PyAny>) -> PyResult<()> {
        with_writable_1d_buffer::<u64, _, ()>(uint64_buf, self.stride_u64, |words| {
            self.state.write_valid_bitmask(words);
        })
    }

    pub fn mask_logits_inplace(&self, float32_buf: &Bound<'_, PyAny>) -> PyResult<()> {
        with_writable_1d_buffer::<f32, _, ()>(float32_buf, self.vocab_size, |logits| {
            self.state.apply_logit_mask_f32(logits);
        })
    }

    pub fn advance_token(&mut self, token_id: u32) -> PyResult<bool> {
        self.state
            .advance_token(token_id)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    pub fn accept_batch(&mut self, tokens: Vec<u32>) -> PyResult<PyBatchAcceptResult> {
        let res = self
            .state
            .accept_batch(&tokens)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyBatchAcceptResult {
            accepted: res.accepted,
            reached_eos: res.reached_eos,
            first_error: res.first_error.map(|e| e.to_string()),
        })
    }

    pub fn accept_batch_atomic(&mut self, tokens: Vec<u32>) -> PyResult<bool> {
        self.state
            .accept_batch_atomic(&tokens)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    pub fn snapshot(&self) -> PyMatcherSnapshot {
        PyMatcherSnapshot {
            inner: self.state.snapshot(),
        }
    }

    pub fn restore(&mut self, snapshot: &PyMatcherSnapshot) -> PyResult<()> {
        self.state
            .restore(&snapshot.inner)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    pub fn reset(&mut self) {
        self.state.reset();
    }

    #[getter]
    pub fn is_terminated(&self) -> bool {
        self.state.is_terminated()
    }

    #[getter]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }
}

/// Apply in-place `-inf` masks across a batch of `B` matchers into a writable, C-contiguous,
/// 4-byte-aligned 2-D `(B, V)` `float32` PEP 3118 buffer with zero copies.
///
/// The GIL remains held across `PyObject_GetBuffer`, pure-Rust disjoint row masking (using
/// `std::thread::scope` above the parallel crossover), and `PyBuffer_Release`.
#[pyfunction]
pub fn apply_mask_batch(
    matchers: Vec<PyRef<'_, PyMatcher>>,
    float32_2d_buf: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let b = matchers.len();
    if b == 0 {
        return with_writable_2d_buffer::<f32, _, ()>(float32_2d_buf, 0, None, |_| {});
    }
    let v = matchers[0].vocab_size;
    for (idx, m) in matchers.iter().enumerate().skip(1) {
        if m.vocab_size != v {
            return Err(PyValueError::new_err(format!(
                "heterogeneous matcher vocab_size in apply_mask_batch: matcher 0 has {v}, matcher {idx} has {}",
                m.vocab_size
            )));
        }
    }

    let jobs: Vec<(Arc<CoreGrammar>, MaskSnapshot)> = matchers
        .iter()
        .map(|m| (m.state.grammar_arc(), m.state.snapshot()))
        .collect();

    with_writable_2d_buffer::<f32, _, PyResult<()>>(
        float32_2d_buf,
        b,
        Some(v),
        |flat_logits| -> PyResult<()> {
            let total_elems = b.saturating_mul(v);
            let workers = if b >= BATCH_PARALLEL_MIN_ROWS && total_elems >= BATCH_PARALLEL_MIN_ELEMS
            {
                let avail = std::thread::available_parallelism()
                    .map(NonZeroUsize::get)
                    .unwrap_or(1);
                (total_elems / BATCH_ELEMS_PER_WORKER)
                    .max(2)
                    .min(avail)
                    .min(b)
                    .min(BATCH_PARALLEL_MAX_WORKERS)
            } else {
                1
            };

            if workers <= 1 {
                for ((grammar, snap), row) in jobs.iter().zip(flat_logits.chunks_exact_mut(v)) {
                    grammar
                        .apply_logit_mask_snapshot_f32(snap, row)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?;
                }
                return Ok(());
            }

            let rows_per_worker = b.div_ceil(workers);
            let chunk_elems = rows_per_worker.saturating_mul(v);
            let err_slot: Mutex<Option<String>> = Mutex::new(None);
            let mut job_chunks = jobs.chunks(rows_per_worker);
            let mut row_chunks = flat_logits.chunks_mut(chunk_elems);
            let first_jobs = job_chunks.next();
            let first_rows = row_chunks.next();
            std::thread::scope(|scope| {
                for (jc, rc) in job_chunks.zip(row_chunks) {
                    let err_ref = &err_slot;
                    scope.spawn(move || {
                        for ((grammar, snap), row) in jc.iter().zip(rc.chunks_exact_mut(v)) {
                            if let Err(e) = grammar.apply_logit_mask_snapshot_f32(snap, row) {
                                let mut guard = err_ref.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some(e.to_string());
                                }
                                return;
                            }
                        }
                    });
                }
                if let (Some(jc), Some(rc)) = (first_jobs, first_rows) {
                    for ((grammar, snap), row) in jc.iter().zip(rc.chunks_exact_mut(v)) {
                        if let Err(e) = grammar.apply_logit_mask_snapshot_f32(snap, row) {
                            let mut guard = err_slot.lock().unwrap();
                            if guard.is_none() {
                                *guard = Some(e.to_string());
                            }
                            break;
                        }
                    }
                }
            });
            if let Some(msg) = err_slot.into_inner().unwrap() {
                return Err(PyValueError::new_err(msg));
            }
            Ok(())
        },
    )?
}

#[pymodule]
fn cfg_token_mask(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyVocabIndex>()?;
    m.add_class::<PyCompiledGrammar>()?;
    m.add_class::<PyMatcher>()?;
    m.add_class::<PyMatcherSnapshot>()?;
    m.add_class::<PyBatchAcceptResult>()?;
    m.add_function(wrap_pyfunction!(apply_mask_batch, m)?)?;
    Ok(())
}
