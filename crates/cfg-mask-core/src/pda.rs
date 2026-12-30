//! Pushdown stack automaton, `[u64]` token bitmask engine, and branchless `f32` logit masker.

use crate::cache::{deserialize_cache, serialize_cache, serialize_cache_checked};
use crate::cfgm::{
    deserialize_cfgm_with_vocab_and_budget, serialize_cfgm, DEFAULT_MAX_CFGM_DECODED_BYTES,
};
use crate::diagnostics::{
    compute_grammar_diagnostics, state_allowed_token_sample, state_diagnostics_snapshot,
    AllowedTokenSample, GrammarDiagnostics, SchemaLoweringStats, StateDiagnostics,
};
use crate::ebnf::parse_ebnf;
use crate::errors::{CacheError, CompileError, StepError};
use crate::ir::GrammarIr;
use crate::pda_compile::{precompute_bitsets, CompiledStateMeta};
use crate::pda_graph::{build_pda_graph, PdaState};
use crate::pda_step::{
    eager_pop_close, step_configs_bytes, PdaConfig, PersistentStack, MAX_ACTIVE_CONFIGS, ROOT_DONE,
};
use crate::speculative::{
    apply_speculative_tree_logits_f32_raw, mask_speculative_tree_into_raw,
    mask_speculative_tree_raw, BatchAcceptResult, MaskSnapshot, SpeculativeTree,
    SpeculativeTreeMask, SpeculativeTreeSummary,
};
use crate::trie::VocabIndex;
use crate::CompileLimits;
use sha2::{Digest, Sha256};
use std::sync::Arc;

const STACK_BUF_WORDS: usize = 4096; // Zero-alloc scratch up to V = 262,144

/// Canonical SHA-256 fingerprint over compiled PDA tables, limits, and source hashes.
pub(crate) fn compute_pda_fingerprint(
    vocab_sha256: &[u8; 32],
    grammar_sha256: &[u8; 32],
    vocab_size: usize,
    eos_token_id: u32,
    root_entry: u32,
    limits: CompileLimits,
    states: &[PdaState],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"CFGM_PDA_FP_V1");
    h.update(vocab_sha256);
    h.update(grammar_sha256);
    h.update((vocab_size as u64).to_le_bytes());
    h.update(eos_token_id.to_le_bytes());
    h.update(root_entry.to_le_bytes());
    h.update(limits.max_dfa_states.to_le_bytes());
    h.update(limits.max_stack_depth.to_le_bytes());
    h.update((limits.max_schema_bytes as u64).to_le_bytes());
    h.update((states.len() as u64).to_le_bytes());
    for st in states {
        h.update([u8::from(st.can_pop)]);
        h.update(st.min_stack_need.to_le_bytes());
        h.update((st.byte_edges.len() as u32).to_le_bytes());
        for &(lo, hi, dst) in &st.byte_edges {
            h.update([lo, hi]);
            h.update(dst.to_le_bytes());
        }
        h.update((st.calls.len() as u32).to_le_bytes());
        for &(ce, ret) in &st.calls {
            h.update(ce.to_le_bytes());
            h.update(ret.to_le_bytes());
        }
    }
    h.finalize().into()
}

/// Pre-indexed `[u64]` token bitsets and pushdown transition tables for constrained decoding.
#[derive(Clone, Debug)]
pub struct CompiledGrammar {
    pub(crate) vocab_sha256: [u8; 32],
    pub(crate) grammar_sha256: [u8; 32],
    pub(crate) pda_fingerprint: [u8; 32],
    pub(crate) vocab_size: usize,
    pub(crate) eos_token_id: u32,
    pub(crate) bitset_stride_u64: usize,
    pub(crate) limits: CompileLimits,
    pub(crate) root_entry: u32,
    pub(crate) states: Vec<PdaState>,
    pub(crate) metas: Vec<CompiledStateMeta>,
    pub(crate) state_bitset_row: Vec<u32>,
    pub(crate) bitsets: Vec<u64>,
    pub(crate) token_offsets: Vec<u32>,
    pub(crate) token_data: Vec<u8>,
    pub(crate) init_configs: Arc<[PdaConfig]>,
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

    /// Compile a JSON Schema Draft 2020-12 string and return lowering statistics for diagnostics.
    pub fn compile_json_schema_with_stats(
        schema: &str,
        vocab: &VocabIndex,
        lim: CompileLimits,
    ) -> Result<(Self, SchemaLoweringStats), CompileError> {
        crate::json_schema::compile_json_schema_with_stats(schema, vocab, lim)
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
                stack: PersistentStack::empty(),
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
        let (raw_bitsets, metas, stride) = precompute_bitsets(&graph, vocab, lim.max_stack_depth)?;
        let n_states = graph.states.len();
        let mut row_map: std::collections::HashMap<&[u64], u32> =
            std::collections::HashMap::with_capacity(n_states);
        let mut bitsets: Vec<u64> = Vec::new();
        let mut state_bitset_row: Vec<u32> = Vec::with_capacity(n_states);
        let mut unique_rows = 0u32;
        for st_idx in 0..n_states {
            let row = &raw_bitsets[st_idx * stride..(st_idx + 1) * stride];
            let rid = if let Some(&existing) = row_map.get(row) {
                existing
            } else {
                let id = unique_rows;
                unique_rows += 1;
                row_map.insert(row, id);
                bitsets.extend_from_slice(row);
                id
            };
            state_bitset_row.push(rid);
        }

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

        let vocab_sha256 = vocab.sha256();
        let eos_token_id = vocab.eos_token_id();
        let pda_fingerprint = compute_pda_fingerprint(
            &vocab_sha256,
            &grammar_sha256,
            v,
            eos_token_id,
            graph.root_entry,
            lim,
            &graph.states,
        );

        Ok(Self {
            vocab_sha256,
            grammar_sha256,
            pda_fingerprint,
            vocab_size: v,
            eos_token_id,
            bitset_stride_u64: stride,
            limits: lim,
            root_entry: graph.root_entry,
            states: graph.states,
            metas,
            state_bitset_row,
            bitsets,
            token_offsets,
            token_data,
            init_configs: Arc::from(init_cfgs),
        })
    }

    pub fn to_cache_bytes(&self) -> Vec<u8> {
        serialize_cache(self)
    }

    /// Size-checked `CTMK\x01` serialization bounding expanded dense bitset output to `max_bytes`.
    pub fn try_to_cache_bytes(&self, max_bytes: usize) -> Result<Vec<u8>, CacheError> {
        serialize_cache_checked(self, max_bytes)
    }

    /// Serialize into a deterministic `.cfgm` v1 artifact embedding validated vocab trie tables.
    pub fn to_cfgm_bytes(&self, vocab: &VocabIndex) -> Result<Vec<u8>, CacheError> {
        serialize_cfgm(self, vocab, None)
    }

    /// Serialize into a deterministic `.cfgm` v1 artifact, failing closed if the decoded footprint
    /// would exceed `max_decoded_bytes`.
    pub fn to_cfgm_bytes_with_budget(
        &self,
        vocab: &VocabIndex,
        max_decoded_bytes: usize,
    ) -> Result<Vec<u8>, CacheError> {
        serialize_cfgm(self, vocab, Some(max_decoded_bytes))
    }

    /// Load a `.cfgm` v1 artifact against an already-resident `VocabIndex` (skipping `TRIE` decode),
    /// enforcing `DEFAULT_MAX_CFGM_DECODED_BYTES` (`256 MiB`).
    pub fn from_cfgm_bytes_with_vocab(
        bytes: &[u8],
        vocab: &VocabIndex,
        expected_grammar_sha: Option<[u8; 32]>,
    ) -> Result<Self, CacheError> {
        deserialize_cfgm_with_vocab_and_budget(
            bytes,
            vocab,
            expected_grammar_sha,
            DEFAULT_MAX_CFGM_DECODED_BYTES,
        )
    }

    /// Load a `.cfgm` v1 artifact against a resident `VocabIndex` with a caller-specified decode budget.
    pub fn from_cfgm_bytes_with_vocab_and_budget(
        bytes: &[u8],
        vocab: &VocabIndex,
        expected_grammar_sha: Option<[u8; 32]>,
        max_decoded_bytes: usize,
    ) -> Result<Self, CacheError> {
        deserialize_cfgm_with_vocab_and_budget(
            bytes,
            vocab,
            expected_grammar_sha,
            max_decoded_bytes,
        )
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

    /// Construct a fresh decoder state in O(1) via shared `init_configs`.
    #[inline]
    pub fn new_state(&self) -> MaskState<'_> {
        MaskState {
            grammar: self,
            configs: Arc::clone(&self.init_configs),
            terminated: false,
        }
    }

    /// Apply a verified `MaskSnapshot`'s logit mask directly without constructing a temporary state.
    pub fn apply_logit_mask_snapshot_f32(
        &self,
        snap: &MaskSnapshot,
        logits: &mut [f32],
    ) -> Result<(), StepError> {
        if snap.pda_fingerprint != self.pda_fingerprint {
            return Err(StepError::SnapshotGrammarMismatch);
        }
        apply_logit_mask_f32_raw(self, &snap.configs, snap.terminated, logits);
        Ok(())
    }

    /// Write a verified `MaskSnapshot`'s packed `[u64]` validity bitmask directly.
    pub fn write_valid_bitmask_snapshot(
        &self,
        snap: &MaskSnapshot,
        out_words: &mut [u64],
    ) -> Result<(), StepError> {
        if snap.pda_fingerprint != self.pda_fingerprint {
            return Err(StepError::SnapshotGrammarMismatch);
        }
        write_valid_bitmask_raw(self, &snap.configs, snap.terminated, out_words);
        Ok(())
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
    pub fn pda_fingerprint(&self) -> [u8; 32] {
        self.pda_fingerprint
    }
    #[inline]
    pub fn num_pda_states(&self) -> usize {
        self.states.len()
    }
    #[inline]
    pub fn bitset_stride_u64(&self) -> usize {
        self.bitset_stride_u64
    }

    /// Return static structural diagnostics over this compiled PDA and bitset table.
    pub fn diagnostics(&self) -> GrammarDiagnostics {
        compute_grammar_diagnostics(self, None)
    }

    /// Return static structural diagnostics attached with optional JSON Schema lowering stats.
    pub fn diagnostics_with_schema_stats(
        &self,
        stats: Option<SchemaLoweringStats>,
    ) -> GrammarDiagnostics {
        compute_grammar_diagnostics(self, stats)
    }

    /// Borrow the raw byte sequence for `token_id` embedded in this compiled grammar.
    #[inline]
    pub fn token_bytes(&self, token_id: u32) -> Option<&[u8]> {
        ((token_id as usize) < self.vocab_size).then(|| self.token_bytes_raw(token_id))
    }

    #[inline]
    pub(crate) fn token_bytes_raw(&self, token_id: u32) -> &[u8] {
        let i = token_id as usize;
        let s = self.token_offsets[i] as usize;
        let e = self.token_offsets[i + 1] as usize;
        &self.token_data[s..e]
    }
}

pub(crate) fn step_configs_token(
    g: &CompiledGrammar,
    configs: &[PdaConfig],
    terminated: bool,
    token_id: u32,
) -> Result<(Arc<[PdaConfig]>, bool), StepError> {
    if terminated {
        return Err(StepError::AlreadyTerminated);
    }
    if token_id as usize >= g.vocab_size {
        return Err(StepError::TokenOutOfRange {
            token_id,
            vocab_size: g.vocab_size,
        });
    }
    if token_id == g.eos_token_id {
        if configs.iter().any(|c| c.state == ROOT_DONE) {
            return Ok((Arc::from([]), true));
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
        configs,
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
    Ok((Arc::from(next), false))
}

fn accept_batch_raw(
    g: &CompiledGrammar,
    configs: &mut Arc<[PdaConfig]>,
    terminated: &mut bool,
    tokens: &[u32],
) -> Result<BatchAcceptResult, StepError> {
    if tokens.is_empty() {
        return Ok(BatchAcceptResult {
            accepted: 0,
            reached_eos: *terminated,
            first_error: None,
        });
    }
    let saved_configs = Arc::clone(configs);
    let saved_terminated = *terminated;
    let mut accepted = 0usize;

    for (idx, &tok) in tokens.iter().enumerate() {
        match step_configs_token(g, configs, *terminated, tok) {
            Ok((next_cfgs, next_term)) => {
                *configs = next_cfgs;
                *terminated = next_term;
                accepted += 1;
                if next_term {
                    let trailing_err = if idx + 1 < tokens.len() {
                        Some(StepError::AlreadyTerminated)
                    } else {
                        None
                    };
                    return Ok(BatchAcceptResult {
                        accepted,
                        reached_eos: true,
                        first_error: trailing_err,
                    });
                }
            }
            Err(
                e @ (StepError::ConfigLimitExceeded { .. } | StepError::StackDepthExceeded { .. }),
            ) => {
                *configs = saved_configs;
                *terminated = saved_terminated;
                return Err(e);
            }
            Err(e) => {
                return Ok(BatchAcceptResult {
                    accepted,
                    reached_eos: *terminated,
                    first_error: Some(e),
                });
            }
        }
    }

    Ok(BatchAcceptResult {
        accepted,
        reached_eos: *terminated,
        first_error: None,
    })
}

fn accept_batch_atomic_raw(
    g: &CompiledGrammar,
    configs: &mut Arc<[PdaConfig]>,
    terminated: &mut bool,
    tokens: &[u32],
) -> Result<bool, StepError> {
    let saved_configs = Arc::clone(configs);
    let saved_terminated = *terminated;
    for &tok in tokens {
        match step_configs_token(g, configs, *terminated, tok) {
            Ok((next_cfgs, next_term)) => {
                *configs = next_cfgs;
                *terminated = next_term;
            }
            Err(e) => {
                *configs = saved_configs;
                *terminated = saved_terminated;
                return Err(e);
            }
        }
    }
    Ok(*terminated)
}

/// Active pushdown decoding state over a borrowed `CompiledGrammar`.
#[derive(Clone, Debug)]
pub struct MaskState<'g> {
    grammar: &'g CompiledGrammar,
    configs: Arc<[PdaConfig]>,
    terminated: bool,
}

impl MaskState<'_> {
    #[inline]
    pub fn reset(&mut self) {
        self.configs = Arc::clone(&self.grammar.init_configs);
        self.terminated = false;
    }

    #[inline]
    pub fn is_terminated(&self) -> bool {
        self.terminated
    }

    #[inline]
    pub fn active_config_count(&self) -> usize {
        self.configs.len()
    }

    #[inline]
    pub fn max_active_stack_depth(&self) -> usize {
        self.configs
            .iter()
            .map(|c| c.stack.len())
            .max()
            .unwrap_or(0)
    }

    #[inline]
    pub fn can_accept_eos(&self) -> bool {
        !self.terminated && self.configs.iter().any(|c| c.state == ROOT_DONE)
    }

    pub fn allowed_token_sample(&self, limit: usize) -> Vec<AllowedTokenSample> {
        state_allowed_token_sample(self.grammar, &self.configs, self.terminated, limit).1
    }

    pub fn diagnostics_snapshot(&self, sample_limit: usize) -> StateDiagnostics {
        state_diagnostics_snapshot(self.grammar, &self.configs, self.terminated, sample_limit)
    }

    /// Capture an O(1) persistent snapshot (1 atomic refcount increment, zero heap allocation).
    #[inline]
    pub fn snapshot(&self) -> MaskSnapshot {
        MaskSnapshot {
            pda_fingerprint: self.grammar.pda_fingerprint,
            configs: Arc::clone(&self.configs),
            terminated: self.terminated,
        }
    }

    /// Restore an O(1) persistent snapshot after validating its canonical `pda_fingerprint`.
    #[inline]
    pub fn restore(&mut self, snap: &MaskSnapshot) -> Result<(), StepError> {
        if snap.pda_fingerprint != self.grammar.pda_fingerprint {
            return Err(StepError::SnapshotGrammarMismatch);
        }
        self.configs = Arc::clone(&snap.configs);
        self.terminated = snap.terminated;
        Ok(())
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
        let (next, term) =
            step_configs_token(self.grammar, &self.configs, self.terminated, token_id)?;
        self.configs = next;
        self.terminated = term;
        Ok(term)
    }

    /// Advance through the longest valid prefix of `tokens`, committing accepted tokens.
    pub fn accept_batch(&mut self, tokens: &[u32]) -> Result<BatchAcceptResult, StepError> {
        accept_batch_raw(
            self.grammar,
            &mut self.configs,
            &mut self.terminated,
            tokens,
        )
    }

    /// Advance through all `tokens` atomically; rolls back in O(1) if any token fails.
    pub fn accept_batch_atomic(&mut self, tokens: &[u32]) -> Result<bool, StepError> {
        accept_batch_atomic_raw(
            self.grammar,
            &mut self.configs,
            &mut self.terminated,
            tokens,
        )
    }

    /// Evaluate a validated speculative lookahead tree without mutating `self` (enforces 16 MiB cap).
    pub fn mask_speculative_tree(
        &self,
        tree: &SpeculativeTree,
    ) -> Result<SpeculativeTreeMask, StepError> {
        let base = self.snapshot();
        mask_speculative_tree_raw(self.grammar, &base, tree)
    }

    /// Evaluate a speculative lookahead tree into caller-supplied `[M * stride]` words.
    pub fn mask_speculative_tree_into(
        &self,
        tree: &SpeculativeTree,
        out_words: &mut [u64],
    ) -> Result<SpeculativeTreeSummary, StepError> {
        let base = self.snapshot();
        mask_speculative_tree_into_raw(self.grammar, &base, tree, out_words)
    }

    /// Apply speculative lookahead masks directly to a row-major `[M * V]` `f32` logit buffer.
    pub fn apply_speculative_tree_logits_f32(
        &self,
        tree: &SpeculativeTree,
        logits_2d: &mut [f32],
    ) -> Result<SpeculativeTreeSummary, StepError> {
        let base = self.snapshot();
        apply_speculative_tree_logits_f32_raw(self.grammar, &base, tree, logits_2d)
    }
}

/// Owned reference-counted decoding state (`'static`) for FFI and Python bindings.
#[derive(Clone, Debug)]
pub struct OwnedMaskState {
    grammar: Arc<CompiledGrammar>,
    configs: Arc<[PdaConfig]>,
    terminated: bool,
}

impl OwnedMaskState {
    pub fn new(grammar: Arc<CompiledGrammar>) -> Self {
        let configs = Arc::clone(&grammar.init_configs);
        Self {
            grammar,
            configs,
            terminated: false,
        }
    }

    #[inline]
    pub fn grammar_arc(&self) -> Arc<CompiledGrammar> {
        Arc::clone(&self.grammar)
    }

    #[inline]
    pub fn reset(&mut self) {
        self.configs = Arc::clone(&self.grammar.init_configs);
        self.terminated = false;
    }

    #[inline]
    pub fn is_terminated(&self) -> bool {
        self.terminated
    }

    #[inline]
    pub fn active_config_count(&self) -> usize {
        self.configs.len()
    }

    #[inline]
    pub fn max_active_stack_depth(&self) -> usize {
        self.configs
            .iter()
            .map(|c| c.stack.len())
            .max()
            .unwrap_or(0)
    }

    #[inline]
    pub fn can_accept_eos(&self) -> bool {
        !self.terminated && self.configs.iter().any(|c| c.state == ROOT_DONE)
    }

    pub fn allowed_token_sample(&self, limit: usize) -> Vec<AllowedTokenSample> {
        state_allowed_token_sample(&self.grammar, &self.configs, self.terminated, limit).1
    }

    pub fn diagnostics_snapshot(&self, sample_limit: usize) -> StateDiagnostics {
        state_diagnostics_snapshot(&self.grammar, &self.configs, self.terminated, sample_limit)
    }

    #[inline]
    pub fn snapshot(&self) -> MaskSnapshot {
        MaskSnapshot {
            pda_fingerprint: self.grammar.pda_fingerprint,
            configs: Arc::clone(&self.configs),
            terminated: self.terminated,
        }
    }

    #[inline]
    pub fn restore(&mut self, snap: &MaskSnapshot) -> Result<(), StepError> {
        if snap.pda_fingerprint != self.grammar.pda_fingerprint {
            return Err(StepError::SnapshotGrammarMismatch);
        }
        self.configs = Arc::clone(&snap.configs);
        self.terminated = snap.terminated;
        Ok(())
    }

    pub fn write_valid_bitmask(&self, out_words: &mut [u64]) {
        write_valid_bitmask_raw(&self.grammar, &self.configs, self.terminated, out_words);
    }

    pub fn apply_logit_mask_f32(&self, logits: &mut [f32]) {
        apply_logit_mask_f32_raw(&self.grammar, &self.configs, self.terminated, logits);
    }

    pub fn advance_token(&mut self, token_id: u32) -> Result<bool, StepError> {
        let (next, term) =
            step_configs_token(&self.grammar, &self.configs, self.terminated, token_id)?;
        self.configs = next;
        self.terminated = term;
        Ok(term)
    }

    pub fn accept_batch(&mut self, tokens: &[u32]) -> Result<BatchAcceptResult, StepError> {
        accept_batch_raw(
            &self.grammar,
            &mut self.configs,
            &mut self.terminated,
            tokens,
        )
    }

    pub fn accept_batch_atomic(&mut self, tokens: &[u32]) -> Result<bool, StepError> {
        accept_batch_atomic_raw(
            &self.grammar,
            &mut self.configs,
            &mut self.terminated,
            tokens,
        )
    }

    pub fn mask_speculative_tree(
        &self,
        tree: &SpeculativeTree,
    ) -> Result<SpeculativeTreeMask, StepError> {
        let base = self.snapshot();
        mask_speculative_tree_raw(&self.grammar, &base, tree)
    }

    pub fn mask_speculative_tree_into(
        &self,
        tree: &SpeculativeTree,
        out_words: &mut [u64],
    ) -> Result<SpeculativeTreeSummary, StepError> {
        let base = self.snapshot();
        mask_speculative_tree_into_raw(&self.grammar, &base, tree, out_words)
    }

    pub fn apply_speculative_tree_logits_f32(
        &self,
        tree: &SpeculativeTree,
        logits_2d: &mut [f32],
    ) -> Result<SpeculativeTreeSummary, StepError> {
        let base = self.snapshot();
        apply_speculative_tree_logits_f32_raw(&self.grammar, &base, tree, logits_2d)
    }
}

pub(crate) fn write_valid_bitmask_raw(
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
        let row_idx = g.state_bitset_row[st_idx] as usize;
        let src = &g.bitsets[row_idx * stride..row_idx * stride + n];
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

        if !meta.pop_groups.is_empty() {
            if let Some((ret, caller_stack)) = cfg.stack.pop() {
                let mut caller_seeds = Vec::with_capacity(2);
                let mut caller_overflow = false;
                eager_pop_close(
                    &g.states,
                    PdaConfig {
                        state: ret,
                        stack: caller_stack,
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
                            &caller_seeds,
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
}

pub(crate) fn apply_logit_mask_f32_raw(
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
                let row_idx = g.state_bitset_row[st_idx] as usize;
                let src = &g.bitsets[row_idx * stride..(row_idx + 1) * stride];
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
