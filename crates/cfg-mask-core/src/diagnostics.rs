//! Pure-Rust read-only grammar introspection, schema-lowering telemetry, conflict-hotspot
//! analysis, and streaming decoder state diagnostics.

use crate::pda::{write_valid_bitmask_raw, CompiledGrammar};
use crate::pda_compile::compute_state_first_bytes;
use crate::pda_step::{PdaConfig, ROOT_DONE};

/// Disambiguation mechanism applied to a JSON Schema `oneOf` combinator during lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnionDisambiguationKind {
    /// Branches separated across pairwise-disjoint JSON value partitions (null/bool/number/string/array/object).
    DisjointValueTypes,
    /// Exact value-canonical DFA XOR (`ByteDfa::one_of_exact`) over decoded UTF-8 strings or `L_canon_num` numbers.
    RegularDfaXor,
    /// Tagged object union proven disjoint via common required discriminator property domains.
    TaggedDiscriminator,
    /// Object union proven disjoint via required-vs-forbidden key incompatibility.
    KeyIncompatibility,
    /// Exact value-level literal XOR over constant/enum array or object sets.
    LiteralXor,
    /// Single-branch or empty `oneOf`.
    SingleOrEmpty,
}

impl UnionDisambiguationKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DisjointValueTypes => "disjoint_value_types",
            Self::RegularDfaXor => "regular_dfa_xor",
            Self::TaggedDiscriminator => "tagged_discriminator",
            Self::KeyIncompatibility => "key_incompatibility",
            Self::LiteralXor => "literal_xor",
            Self::SingleOrEmpty => "single_or_empty",
        }
    }
}

/// Summary counters captured while lowering a JSON Schema Draft 2020-12 document.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SchemaLoweringStats {
    pub subset_objects: usize,
    pub ordered_objects: usize,
    pub numeric_constrained_fields: usize,
    pub string_constrained_fields: usize,
    pub any_of_count: usize,
    pub one_of_count: usize,
    pub one_of_modes: Vec<UnionDisambiguationKind>,
    pub ref_count: usize,
}

/// Single pushdown state exhibiting multi-call or call-vs-byte first-byte overlap.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConflictHotspot {
    pub state_id: u32,
    pub call_count: usize,
    pub byte_edge_count: usize,
    pub overlapping_first_bytes: usize,
    pub kind: &'static str,
}

/// Sampled allowed token entry returned by state diagnostics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllowedTokenSample {
    pub token_id: u32,
    pub bytes: Vec<u8>,
    pub is_eos: bool,
}

/// Static structural diagnostics over a `CompiledGrammar`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrammarDiagnostics {
    pub num_pda_states: usize,
    pub unique_bitset_rows: usize,
    pub total_byte_edges: usize,
    pub total_call_edges: usize,
    pub can_pop_states: usize,
    pub dead_state_count: usize,
    pub zero_token_state_count: usize,
    pub conflict_hotspots: Vec<ConflictHotspot>,
    pub min_root_stack_need: u16,
    pub max_stack_depth_limit: u16,
    pub schema_stats: Option<SchemaLoweringStats>,
}

/// Point-in-time decoder diagnostics snapshot for streaming trace inspection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateDiagnostics {
    pub active_configs: usize,
    pub max_stack_depth: usize,
    pub allowed_count: usize,
    pub eos_allowed: bool,
    pub terminated: bool,
    pub allowed_sample: Vec<AllowedTokenSample>,
}

const MAX_REPORTED_HOTSPOTS: usize = 32;

pub(crate) fn compute_grammar_diagnostics(
    g: &CompiledGrammar,
    schema_stats: Option<SchemaLoweringStats>,
) -> GrammarDiagnostics {
    let num_pda_states = g.states.len();
    let stride = g.bitset_stride_u64;
    let unique_bitset_rows = g.bitsets.len().checked_div(stride).unwrap_or(0);

    let mut total_byte_edges = 0usize;
    let mut total_call_edges = 0usize;
    let mut can_pop_states = 0usize;
    let mut dead_state_count = 0usize;
    let mut zero_token_state_count = 0usize;

    let first_bytes = compute_state_first_bytes(&g.states);
    let mut conflict_hotspots = Vec::new();

    for (idx, st) in g.states.iter().enumerate() {
        total_byte_edges += st.byte_edges.len();
        total_call_edges += st.calls.len();
        if st.can_pop {
            can_pop_states += 1;
        }
        if st.min_stack_need == u16::MAX {
            dead_state_count += 1;
        }

        let row_idx = g.state_bitset_row[idx] as usize;
        let row = &g.bitsets[row_idx * stride..(row_idx + 1) * stride];
        let has_bitset_token = row.iter().any(|&w| w != 0);
        if !has_bitset_token && g.metas[idx].pop_groups.is_empty() && !st.can_pop {
            zero_token_state_count += 1;
        }

        // Detect first-byte overlap among direct byte edges and outgoing rule calls.
        if !st.calls.is_empty() && (st.calls.len() >= 2 || !st.byte_edges.is_empty()) {
            let mut seen_once = [0u64; 4];
            let mut seen_multi = [0u64; 4];

            let mut byte_mask = [0u64; 4];
            let mut has_byte = false;
            for &(lo, hi, _) in &st.byte_edges {
                has_byte = true;
                for b in lo..=hi {
                    byte_mask[b as usize >> 6] |= 1u64 << (b & 63);
                }
            }
            if has_byte {
                for w in 0..4 {
                    seen_once[w] |= byte_mask[w];
                }
            }

            let mut call_byte_overlap = false;
            for &(ce, _) in &st.calls {
                let fb = &first_bytes[ce as usize];
                for w in 0..4 {
                    if has_byte && (byte_mask[w] & fb[w]) != 0 {
                        call_byte_overlap = true;
                    }
                    seen_multi[w] |= seen_once[w] & fb[w];
                    seen_once[w] |= fb[w];
                }
            }

            let overlapping_first_bytes: usize =
                seen_multi.iter().map(|w| w.count_ones() as usize).sum();
            if overlapping_first_bytes > 0 || st.calls.len() >= 2 {
                let kind = if call_byte_overlap {
                    "call_byte_overlap"
                } else if overlapping_first_bytes > 0 {
                    "multi_call_overlap"
                } else {
                    "multi_call"
                };
                conflict_hotspots.push(ConflictHotspot {
                    state_id: idx as u32,
                    call_count: st.calls.len(),
                    byte_edge_count: st.byte_edges.len(),
                    overlapping_first_bytes,
                    kind,
                });
            }
        }
    }

    conflict_hotspots.sort_by(|a, b| {
        b.overlapping_first_bytes
            .cmp(&a.overlapping_first_bytes)
            .then_with(|| b.call_count.cmp(&a.call_count))
            .then_with(|| a.state_id.cmp(&b.state_id))
    });
    conflict_hotspots.truncate(MAX_REPORTED_HOTSPOTS);

    let min_root_stack_need = g
        .states
        .get(g.root_entry as usize)
        .map_or(u16::MAX, |s| s.min_stack_need);

    GrammarDiagnostics {
        num_pda_states,
        unique_bitset_rows,
        total_byte_edges,
        total_call_edges,
        can_pop_states,
        dead_state_count,
        zero_token_state_count,
        conflict_hotspots,
        min_root_stack_need,
        max_stack_depth_limit: g.limits.max_stack_depth,
        schema_stats,
    }
}

pub(crate) fn state_allowed_token_sample(
    g: &CompiledGrammar,
    configs: &[PdaConfig],
    terminated: bool,
    limit: usize,
) -> (usize, Vec<AllowedTokenSample>) {
    let mut words = vec![0u64; g.bitset_stride_u64];
    write_valid_bitmask_raw(g, configs, terminated, &mut words);
    let mut total = 0usize;
    let mut sample = Vec::with_capacity(limit.min(64));
    let eos = g.eos_token_id;
    let vocab_size = g.vocab_size;

    for (wi, &w_orig) in words.iter().enumerate() {
        total += w_orig.count_ones() as usize;
        if sample.len() >= limit {
            continue;
        }
        let mut w = w_orig;
        while w != 0 && sample.len() < limit {
            let bit = w.trailing_zeros() as usize;
            w &= w - 1;
            let tid = (wi << 6) + bit;
            if tid >= vocab_size {
                break;
            }
            let tid_u32 = tid as u32;
            sample.push(AllowedTokenSample {
                token_id: tid_u32,
                bytes: g.token_bytes_raw(tid_u32).to_vec(),
                is_eos: tid_u32 == eos,
            });
        }
    }
    (total, sample)
}

pub(crate) fn state_diagnostics_snapshot(
    g: &CompiledGrammar,
    configs: &[PdaConfig],
    terminated: bool,
    sample_limit: usize,
) -> StateDiagnostics {
    let active_configs = configs.len();
    let max_stack_depth = configs.iter().map(|c| c.stack.len()).max().unwrap_or(0);
    let eos_allowed = !terminated && configs.iter().any(|c| c.state == ROOT_DONE);
    let (allowed_count, allowed_sample) =
        state_allowed_token_sample(g, configs, terminated, sample_limit);
    StateDiagnostics {
        active_configs,
        max_stack_depth,
        allowed_count,
        eos_allowed,
        terminated,
        allowed_sample,
    }
}
