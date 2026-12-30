//! Pushdown stack automaton, `[u64]` token bitmask engine, and branchless `f32` logit masker.

use crate::cache::{deserialize_cache, serialize_cache};
use crate::ebnf::parse_ebnf;
use crate::errors::{CacheError, CompileError, StepError};
use crate::ir::GrammarIr;
use crate::pda_compile::{precompute_bitsets, CompiledStateMeta};
use crate::pda_graph::{build_pda_graph, PdaState};
use crate::pda_step::{
    eager_pop_close, step_configs_bytes, PdaConfig, MAX_ACTIVE_CONFIGS, ROOT_DONE,
};
use crate::trie::VocabIndex;
use crate::CompileLimits;
use sha2::{Digest, Sha256};

const STACK_BUF_WORDS: usize = 4096; // Zero-alloc scratch up to V = 262,144

/// Pre-indexed `[u64]` token bitsets and pushdown transition tables for constrained decoding.
#[derive(Clone, Debug)]
pub struct CompiledGrammar {
    pub(crate) vocab_sha256: [u8; 32],
    pub(crate) grammar_sha256: [u8; 32],
    pub(crate) vocab_size: usize,
    pub(crate) eos_token_id: u32,
    pub(crate) bitset_stride_u64: usize,
    pub(crate) limits: CompileLimits,
    pub(crate) root_entry: u32,
    pub(crate) states: Vec<PdaState>,
    pub(crate) metas: Vec<CompiledStateMeta>,
    pub(crate) bitsets: Vec<u64>,
    pub(crate) token_offsets: Vec<u32>,
    pub(crate) token_data: Vec<u8>,
}

impl CompiledGrammar {
    pub fn compile_ebnf(
        ebnf: &str,
        vocab: &VocabIndex,
        lim: CompileLimits,
    ) -> Result<Self, CompileError> {
        let ir = parse_ebnf(ebnf, lim)?;
        let grammar_sha = Sha256::digest(ebnf.as_bytes()).into();
        Self::from_ir(&ir, grammar_sha, vocab, lim)
    }

    pub fn compile_json_schema(
        schema: &str,
        vocab: &VocabIndex,
        lim: CompileLimits,
    ) -> Result<Self, CompileError> {
        crate::json_schema::compile_json_schema_str(schema, vocab, lim)
    }

    pub(crate) fn from_ir(
        ir: &GrammarIr,
        grammar_sha256: [u8; 32],
        vocab: &VocabIndex,
        lim: CompileLimits,
    ) -> Result<Self, CompileError> {
        let graph = build_pda_graph(ir, lim)?;
        let mut init_cfgs = Vec::with_capacity(4);
        let mut init_overflow = false;
        eager_pop_close(
            &graph.states,
            PdaConfig {
                state: graph.root_entry,
                stack: Vec::new(),
                stack_floor: 0,
            },
            lim.max_stack_depth as usize,
            &mut init_cfgs,
            &mut init_overflow,
        );
        if init_overflow {
            return Err(CompileError::AmbiguityLimitExceeded {
                limit: MAX_ACTIVE_CONFIGS,
            });
        }
        let (bitsets, metas, stride) = precompute_bitsets(&graph, vocab, lim.max_stack_depth)?;

        let v = vocab.vocab_size();
        let mut token_offsets = Vec::with_capacity(v + 1);
        let mut token_data = Vec::new();
        for id in 0..v {
            token_offsets.push(token_data.len() as u32);
            if let Some(bs) = vocab.token_bytes(id as u32) {
                token_data.extend_from_slice(bs);
            }
        }
        token_offsets.push(token_data.len() as u32);

        Ok(Self {
            vocab_sha256: vocab.sha256(),
            grammar_sha256,
            vocab_size: v,
            eos_token_id: vocab.eos_token_id(),
            bitset_stride_u64: stride,
            limits: lim,
            root_entry: graph.root_entry,
            states: graph.states,
            metas,
            bitsets,
            token_offsets,
            token_data,
        })
    }

    pub fn to_cache_bytes(&self) -> Vec<u8> {
        serialize_cache(self)
    }

    pub fn from_cache_bytes(
        bytes: &[u8],
        expected_vocab_sha: [u8; 32],
    ) -> Result<Self, CacheError> {
        deserialize_cache(bytes, expected_vocab_sha)
    }

    pub fn from_cache_bytes_verified(
        bytes: &[u8],
        expected_vocab_sha: [u8; 32],
        expected_grammar_sha: Option<[u8; 32]>,
    ) -> Result<Self, CacheError> {
        let g = deserialize_cache(bytes, expected_vocab_sha)?;
        if let Some(want) = expected_grammar_sha {
            if g.grammar_sha256 != want {
                return Err(CacheError::GrammarMismatch);
            }
        }
        Ok(g)
    }

    pub fn new_state(&self) -> MaskState<'_> {
        let mut configs = Vec::with_capacity(4);
        let seed = PdaConfig {
            state: self.root_entry,
            stack: Vec::new(),
            stack_floor: 0,
        };
        let mut overflowed = false;
        eager_pop_close(
            &self.states,
            seed,
            self.limits.max_stack_depth as usize,
            &mut configs,
            &mut overflowed,
        );
        MaskState {
            grammar: self,
            configs,
            terminated: false,
        }
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }
    #[inline]
    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }
    #[inline]
    pub fn vocab_sha256(&self) -> [u8; 32] {
        self.vocab_sha256
    }
    #[inline]
    pub fn grammar_sha256(&self) -> [u8; 32] {
        self.grammar_sha256
    }
    #[inline]
    pub fn num_pda_states(&self) -> usize {
        self.states.len()
    }
    #[inline]
    pub fn bitset_stride_u64(&self) -> usize {
        self.bitset_stride_u64
    }

    #[inline]
    pub(crate) fn token_bytes_raw(&self, token_id: u32) -> &[u8] {
        let i = token_id as usize;
        let s = self.token_offsets[i] as usize;
        let e = self.token_offsets[i + 1] as usize;
        &self.token_data[s..e]
    }
}

/// Active pushdown decoding state over a borrowed `CompiledGrammar`.
#[derive(Clone, Debug)]
pub struct MaskState<'g> {
    grammar: &'g CompiledGrammar,
    configs: Vec<PdaConfig>,
    terminated: bool,
}

impl MaskState<'_> {
    pub fn reset(&mut self) {
        self.configs.clear();
        let seed = PdaConfig {
            state: self.grammar.root_entry,
            stack: Vec::new(),
            stack_floor: 0,
        };
        let mut overflowed = false;
        eager_pop_close(
            &self.grammar.states,
            seed,
            self.grammar.limits.max_stack_depth as usize,
            &mut self.configs,
            &mut overflowed,
        );
        self.terminated = false;
    }

    #[inline]
    pub fn is_terminated(&self) -> bool {
        self.terminated
    }

    /// Writes `ceil(V / 64)` packed `u64` validity bits in `<35 us` for `V = 128_000`.
    pub fn write_valid_bitmask(&self, out_words: &mut [u64]) {
        write_valid_bitmask_raw(self.grammar, &self.configs, self.terminated, out_words);
    }

    /// Sets disallowed `logits[i] = f32::NEG_INFINITY` in-place via branchless 64-wide word scan.
    pub fn apply_logit_mask_f32(&self, logits: &mut [f32]) {
        apply_logit_mask_f32_raw(self.grammar, &self.configs, self.terminated, logits);
    }

    pub fn advance_token(&mut self, token_id: u32) -> Result<bool, StepError> {
        if self.terminated {
            return Err(StepError::AlreadyTerminated);
        }
        let g = self.grammar;
        if token_id as usize >= g.vocab_size {
            return Err(StepError::TokenOutOfRange {
                token_id,
                vocab_size: g.vocab_size,
            });
        }
        if token_id == g.eos_token_id {
            if self.configs.iter().any(|c| c.state == ROOT_DONE) {
                self.terminated = true;
                self.configs.clear();
                return Ok(true);
            }
            return Err(StepError::DisallowedToken { token_id });
        }
        let bytes = g.token_bytes_raw(token_id);
        if bytes.is_empty() {
            return Err(StepError::DisallowedToken { token_id });
        }
        let mut overflowed = false;
        let next = step_configs_bytes(
            &g.states,
            self.configs.clone(),
            bytes,
            g.limits.max_stack_depth as usize,
            &mut overflowed,
        );
        if overflowed {
            return Err(StepError::ConfigLimitExceeded {
                limit: MAX_ACTIVE_CONFIGS,
            });
        }
        if next.is_empty() {
            return Err(StepError::DisallowedToken { token_id });
        }
        self.configs = next;
        Ok(false)
    }
}

/// Owned reference-counted decoding state (`'static`) for FFI and Python bindings.
#[derive(Clone, Debug)]
pub struct OwnedMaskState {
    grammar: std::sync::Arc<CompiledGrammar>,
    configs: Vec<PdaConfig>,
    terminated: bool,
}

impl OwnedMaskState {
    pub fn new(grammar: std::sync::Arc<CompiledGrammar>) -> Self {
        let init = grammar.new_state();
        Self {
            configs: init.configs,
            terminated: init.terminated,
            grammar,
        }
    }

    pub fn reset(&mut self) {
        let init = self.grammar.new_state();
        self.configs = init.configs;
        self.terminated = false;
    }

    #[inline]
    pub fn is_terminated(&self) -> bool {
        self.terminated
    }

    pub fn write_valid_bitmask(&self, out_words: &mut [u64]) {
        write_valid_bitmask_raw(&self.grammar, &self.configs, self.terminated, out_words);
    }

    pub fn apply_logit_mask_f32(&self, logits: &mut [f32]) {
        apply_logit_mask_f32_raw(&self.grammar, &self.configs, self.terminated, logits);
    }

    pub fn advance_token(&mut self, token_id: u32) -> Result<bool, StepError> {
        let mut view = MaskState {
            grammar: &self.grammar,
            configs: std::mem::take(&mut self.configs),
            terminated: self.terminated,
        };
        let res = view.advance_token(token_id);
        self.configs = view.configs;
        self.terminated = view.terminated;
        res
    }
}

fn write_valid_bitmask_raw(
    g: &CompiledGrammar,
    configs: &[PdaConfig],
    terminated: bool,
    out_words: &mut [u64],
) {
    let stride = g.bitset_stride_u64;
    let n = out_words.len().min(stride);
    if n < out_words.len() {
        out_words[n..].fill(0);
    }
    if terminated || n == 0 || configs.is_empty() {
        out_words[..n].fill(0);
        return;
    }

    let max_depth = g.limits.max_stack_depth as usize;
    let mut initialized = false;
    for cfg in configs {
        if cfg.state == ROOT_DONE {
            if !initialized {
                out_words[..n].fill(0);
                initialized = true;
            }
            let eos = g.eos_token_id as usize;
            if (eos >> 6) < n {
                out_words[eos >> 6] |= 1u64 << (eos & 63);
            }
            continue;
        }
        let st_idx = cfg.state as usize;
        let meta = &g.metas[st_idx];
        let src = &g.bitsets[st_idx * stride..st_idx * stride + n];
        let depth = cfg.stack.len() + 1;

        if depth <= meta.fast_safe_depth as usize {
            if !initialized {
                out_words[..n].copy_from_slice(src);
                initialized = true;
            } else {
                for (d, &s) in out_words[..n].iter_mut().zip(src.iter()) {
                    *d |= s;
                }
            }
        } else if !initialized {
            out_words[..n].copy_from_slice(src);
            initialized = true;
            for &(tid, extra) in &meta.push_bounds {
                if depth + extra as usize > max_depth {
                    let w = tid as usize >> 6;
                    if w < n {
                        out_words[w] &= !(1u64 << (tid & 63));
                    }
                }
            }
        } else {
            let mut filtered = src.to_vec();
            for &(tid, extra) in &meta.push_bounds {
                if depth + extra as usize > max_depth {
                    let w = tid as usize >> 6;
                    if w < n {
                        filtered[w] &= !(1u64 << (tid & 63));
                    }
                }
            }
            for (d, &s) in out_words[..n].iter_mut().zip(filtered.iter()) {
                *d |= s;
            }
        }

        if !meta.pop_groups.is_empty() && !cfg.stack.is_empty() {
            let ret = *cfg.stack.last().unwrap();
            let caller_stack = &cfg.stack[..cfg.stack.len() - 1];
            let mut floor = 0u16;
            for (i, &r) in caller_stack.iter().enumerate() {
                floor =
                    floor.max((i as u16 + 1).saturating_add(g.states[r as usize].min_stack_need));
            }
            let mut caller_seeds = Vec::with_capacity(2);
            let mut caller_overflow = false;
            eager_pop_close(
                &g.states,
                PdaConfig {
                    state: ret,
                    stack: caller_stack.to_vec(),
                    stack_floor: floor,
                },
                max_depth,
                &mut caller_seeds,
                &mut caller_overflow,
            );
            if !caller_seeds.is_empty() {
                for grp in &meta.pop_groups {
                    if depth + grp.internal_extra as usize > max_depth {
                        continue;
                    }
                    let mut pop_overflow = caller_overflow;
                    let after = step_configs_bytes(
                        &g.states,
                        caller_seeds.clone(),
                        &grp.suffix,
                        max_depth,
                        &mut pop_overflow,
                    );
                    if !after.is_empty() && !pop_overflow {
                        for &tid in &grp.token_ids {
                            let w = tid as usize >> 6;
                            if w < n {
                                out_words[w] |= 1u64 << (tid & 63);
                            }
                        }
                    }
                }
            }
        }
    }
}

fn apply_logit_mask_f32_raw(
    g: &CompiledGrammar,
    configs: &[PdaConfig],
    terminated: bool,
    logits: &mut [f32],
) {
    if terminated || configs.is_empty() {
        logits.fill(f32::NEG_INFINITY);
        return;
    }
    let stride = g.bitset_stride_u64;
    if let [cfg] = configs {
        if cfg.state != ROOT_DONE {
            let st_idx = cfg.state as usize;
            let meta = &g.metas[st_idx];
            if cfg.stack.len() < meta.fast_safe_depth as usize
                && (meta.pop_groups.is_empty() || cfg.stack.is_empty())
            {
                let src = &g.bitsets[st_idx * stride..(st_idx + 1) * stride];
                apply_words_to_logits(src, g.vocab_size, logits);
                return;
            }
        }
    }
    if stride <= 512 {
        let mut stack_words = [0u64; 512];
        let slice = &mut stack_words[..stride];
        write_valid_bitmask_raw(g, configs, terminated, slice);
        apply_words_to_logits(slice, g.vocab_size, logits);
    } else if stride <= 2048 {
        let mut stack_words = [0u64; 2048];
        let slice = &mut stack_words[..stride];
        write_valid_bitmask_raw(g, configs, terminated, slice);
        apply_words_to_logits(slice, g.vocab_size, logits);
    } else if stride <= STACK_BUF_WORDS {
        let mut stack_words = [0u64; STACK_BUF_WORDS];
        let slice = &mut stack_words[..stride];
        write_valid_bitmask_raw(g, configs, terminated, slice);
        apply_words_to_logits(slice, g.vocab_size, logits);
    } else {
        let mut heap_words = vec![0u64; stride];
        write_valid_bitmask_raw(g, configs, terminated, &mut heap_words);
        apply_words_to_logits(&heap_words, g.vocab_size, logits);
    }
}

#[inline]
fn apply_words_to_logits(words: &[u64], vocab_size: usize, logits: &mut [f32]) {
    let valid_len = logits.len().min(vocab_size);
    let full = valid_len >> 6;
    for (blk, &w) in words.iter().take(full).enumerate() {
        let chunk = &mut logits[blk << 6..(blk + 1) << 6];
        if w == 0 {
            chunk.fill(f32::NEG_INFINITY);
        } else if w != u64::MAX {
            for (b_idx, &byte_mask) in w.to_le_bytes().iter().enumerate() {
                let sub = &mut chunk[b_idx << 3..(b_idx + 1) << 3];
                if byte_mask == 0 {
                    sub.fill(f32::NEG_INFINITY);
                } else if byte_mask != 0xFF {
                    for (bit, slot) in sub.iter_mut().enumerate() {
                        let keep = 0u32.wrapping_sub(((byte_mask >> bit) & 1) as u32);
                        *slot = f32::from_bits((slot.to_bits() & keep) | (0xFF80_0000u32 & !keep));
                    }
                }
            }
        }
    }
    let rem = full << 6;
    if rem < valid_len {
        let w = words.get(full).copied().unwrap_or(0);
        for (k, slot) in logits[rem..valid_len].iter_mut().enumerate() {
            if ((w >> k) & 1) == 0 {
                *slot = f32::NEG_INFINITY;
            }
        }
    }
    if valid_len < logits.len() {
        logits[valid_len..].fill(f32::NEG_INFINITY);
    }
}
