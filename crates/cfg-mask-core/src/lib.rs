//! Core pushdown JSON-Schema and EBNF token-mask compiler.
#![forbid(unsafe_code)]

pub mod cache;
pub mod cfgm;
pub mod dfa;
pub mod diagnostics;
mod ebnf;
pub mod errors;
mod hf_vocab;
mod ir;
mod json_dfa;
mod json_numeric;
mod json_object;
mod json_primitives;
pub mod json_schema;
mod json_union;
mod nfa;
pub mod pda;
mod pda_compile;
mod pda_graph;
mod pda_step;
mod pda_validate;
mod rule_nfa;
pub mod speculative;
pub mod trie;
mod utf8_carry;
mod utf8_dfa;
mod utf8_ranges;

pub use cfgm::{CompiledArtifact, DEFAULT_MAX_CFGM_DECODED_BYTES};
pub use diagnostics::{
    AllowedTokenSample, ConflictHotspot, GrammarDiagnostics, SchemaLoweringStats, StateDiagnostics,
    UnionDisambiguationKind,
};
pub use errors::{CacheError, CompileError, StepError, Utf8StepError, VocabError};
pub use pda::{CompiledGrammar, MaskState, OwnedMaskState};
pub use speculative::{
    BatchAcceptResult, MaskSnapshot, SpeculativeNode, SpeculativeTree, SpeculativeTreeMask,
    SpeculativeTreeSummary, DEFAULT_MAX_SPECULATIVE_MASK_BYTES, MAX_SPECULATIVE_NODES,
};
pub use trie::VocabIndex;

/// Resource bounds enforced while lowering grammars and deterministic automata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompileLimits {
    pub max_dfa_states: u32,
    pub max_stack_depth: u16,
    pub max_schema_bytes: usize,
}

impl Default for CompileLimits {
    fn default() -> Self {
        Self {
            max_dfa_states: 65_536,
            max_stack_depth: 512,
            max_schema_bytes: 1_048_576,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::CompileLimits;

    #[test]
    fn default_limits_match_contract() {
        let lim = CompileLimits::default();
        assert_eq!(lim.max_dfa_states, 65_536);
        assert_eq!(lim.max_stack_depth, 512);
        assert_eq!(lim.max_schema_bytes, 1_048_576);
    }
}
