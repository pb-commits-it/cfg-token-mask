//! PyO3 `abi3-py310` bindings for `cfg_token_mask` (`0` torch/numpy compile-time link deps).

mod buffer;

use buffer::with_writable_1d_buffer;
use cfg_mask_core::{
    CompileLimits, CompiledGrammar as CoreGrammar, OwnedMaskState, VocabIndex as CoreVocab,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::sync::Arc;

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
        let g_sha: Option<[u8; 32]> = match expected_grammar_sha {
            Some(b) => Some(
                b.try_into()
                    .map_err(|_| PyValueError::new_err("expected_grammar_sha must be 32 bytes"))?,
            ),
            None => None,
        };
        let g = py
            .detach(|| CoreGrammar::from_cache_bytes_verified(raw_bytes, sha, g_sha))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner: Arc::new(g) })
    }

    pub fn to_cache_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_cache_bytes())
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

    pub fn reset(&mut self) {
        self.state.reset();
    }

    #[getter]
    pub fn is_terminated(&self) -> bool {
        self.state.is_terminated()
    }
}

#[pymodule]
fn cfg_token_mask(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyVocabIndex>()?;
    m.add_class::<PyCompiledGrammar>()?;
    m.add_class::<PyMatcher>()?;
    Ok(())
}
