//! O(1) fingerprinted persistent snapshots and speculative-decoding batch/tree lookahead API.

use crate::errors::StepError;
use crate::pda::{
    apply_logit_mask_f32_raw, step_configs_token, write_valid_bitmask_raw, CompiledGrammar,
};
use crate::pda_step::PdaConfig;
use std::sync::Arc;

/// Hard ceiling on nodes in a single speculative lookahead tree.
pub const MAX_SPECULATIVE_NODES: usize = 4_096;

/// Default maximum total decoded bitmask bytes allocated by `mask_speculative_tree` (`16 MiB`).
/// Callers needing larger trees may supply their own buffer via `mask_speculative_tree_into`
/// or mask logits directly via `apply_speculative_tree_logits_f32`.
pub const DEFAULT_MAX_SPECULATIVE_MASK_BYTES: usize = 16 * 1024 * 1024;

/// O(1)-cloneable persistent pushdown decoder snapshot bound to a canonical `CompiledGrammar`
/// fingerprint (`pda_fingerprint`). Restoring into a grammar compiled with different rules,
/// vocabulary, or `CompileLimits` fails closed with `StepError::SnapshotGrammarMismatch`.
#[derive(Clone, Debug)]
pub struct MaskSnapshot {
    pub(crate) pda_fingerprint: [u8; 32],
    pub(crate) configs: Arc<[PdaConfig]>,
    pub(crate) terminated: bool,
}

impl MaskSnapshot {
    /// 32-byte canonical SHA-256 fingerprint of the `CompiledGrammar` that produced this snapshot.
    #[inline]
    pub fn pda_fingerprint(&self) -> [u8; 32] {
        self.pda_fingerprint
    }

    /// Returns `true` if this snapshot has already accepted EOS.
    #[inline]
    pub fn is_terminated(&self) -> bool {
        self.terminated
    }
}

/// Outcome of advancing a candidate draft token batch via `accept_batch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchAcceptResult {
    /// Number of leading tokens accepted and committed into the decoder state.
    pub accepted: usize,
    /// `true` if EOS was accepted (decoder is now terminated).
    pub reached_eos: bool,
    /// First rejection error if the batch stopped early (e.g., disallowed token or trailing token after EOS).
    pub first_error: Option<StepError>,
}

/// Single node in a topologically ordered speculative lookahead tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeculativeNode {
    /// `None` for the root node (index `0`); `Some(parent_idx)` with `parent_idx < node_idx` otherwise.
    pub parent: Option<usize>,
    /// Candidate token to step from the parent's state (`None` on node `0` evaluates the current state directly;
    /// `Some(token_id)` on node `0` steps the current state first; required `Some` for all nodes `i >= 1`).
    pub token_id: Option<u32>,
}

/// Validated, topologically ordered speculative-decoding draft token tree (`1 <= M <= 4_096`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeculativeTree {
    nodes: Vec<SpeculativeNode>,
}

impl SpeculativeTree {
    /// Validate and construct a `SpeculativeTree` fail-closed before lookahead allocation.
    pub fn new(nodes: Vec<SpeculativeNode>) -> Result<Self, StepError> {
        if nodes.is_empty() {
            return Err(StepError::InvalidSpeculativeTree(
                "speculative tree must contain at least one node",
            ));
        }
        if nodes.len() > MAX_SPECULATIVE_NODES {
            return Err(StepError::InvalidSpeculativeTree(
                "speculative tree exceeds MAX_SPECULATIVE_NODES (4096)",
            ));
        }
        if nodes[0].parent.is_some() {
            return Err(StepError::InvalidSpeculativeTree(
                "root node 0 must have parent = None",
            ));
        }
        for (i, node) in nodes.iter().enumerate().skip(1) {
            let Some(p) = node.parent else {
                return Err(StepError::InvalidSpeculativeTree(
                    "non-root node must specify parent index",
                ));
            };
            if p >= i {
                return Err(StepError::InvalidSpeculativeTree(
                    "node parent index must be strictly less than node index (topological order)",
                ));
            }
            if node.token_id.is_none() {
                return Err(StepError::InvalidSpeculativeTree(
                    "non-root node must specify token_id",
                ));
            }
        }
        Ok(Self { nodes })
    }

    #[inline]
    pub fn nodes(&self) -> &[SpeculativeNode] {
        &self.nodes
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

/// Per-node validity and O(1) persistent snapshots produced by speculative tree evaluation.
#[derive(Clone, Debug)]
pub struct SpeculativeTreeSummary {
    pub num_nodes: usize,
    pub stride_u64: usize,
    pub node_valid: Vec<bool>,
    pub node_snapshots: Vec<Option<MaskSnapshot>>,
}

impl SpeculativeTreeSummary {
    #[inline]
    pub fn is_node_valid(&self, node_idx: usize) -> bool {
        self.node_valid.get(node_idx).copied().unwrap_or(false)
    }

    #[inline]
    pub fn snapshot(&self, node_idx: usize) -> Option<&MaskSnapshot> {
        self.node_snapshots.get(node_idx).and_then(Option::as_ref)
    }
}

/// Allocated row-major `[num_nodes * stride_u64]` bitmask table + per-node O(1) snapshots.
#[derive(Clone, Debug)]
pub struct SpeculativeTreeMask {
    pub summary: SpeculativeTreeSummary,
    pub bitmasks: Vec<u64>,
}

impl SpeculativeTreeMask {
    #[inline]
    pub fn is_node_valid(&self, node_idx: usize) -> bool {
        self.summary.is_node_valid(node_idx)
    }

    #[inline]
    pub fn snapshot(&self, node_idx: usize) -> Option<&MaskSnapshot> {
        self.summary.snapshot(node_idx)
    }

    #[inline]
    pub fn row(&self, node_idx: usize) -> Option<&[u64]> {
        if node_idx >= self.summary.num_nodes {
            return None;
        }
        let s = node_idx * self.summary.stride_u64;
        Some(&self.bitmasks[s..s + self.summary.stride_u64])
    }
}

fn eval_tree_nodes(
    grammar: &CompiledGrammar,
    base: &MaskSnapshot,
    tree: &SpeculativeTree,
) -> Result<SpeculativeTreeSummary, StepError> {
    let m = tree.len();
    let stride = grammar.bitset_stride_u64();
    let mut node_valid = vec![false; m];
    let mut node_snapshots: Vec<Option<MaskSnapshot>> = vec![None; m];

    for (i, node) in tree.nodes().iter().enumerate() {
        let parent_snap: &MaskSnapshot = if i == 0 {
            base
        } else {
            let p = node.parent.unwrap();
            if !node_valid[p] {
                continue;
            }
            node_snapshots[p].as_ref().unwrap()
        };

        let next_snap = match node.token_id {
            None => {
                // Only valid for root node 0 (validated by SpeculativeTree::new).
                Ok(parent_snap.clone())
            }
            Some(tok) => {
                step_configs_token(grammar, &parent_snap.configs, parent_snap.terminated, tok).map(
                    |(configs, terminated)| MaskSnapshot {
                        pda_fingerprint: grammar.pda_fingerprint(),
                        configs,
                        terminated,
                    },
                )
            }
        };

        match next_snap {
            Ok(snap) => {
                node_valid[i] = true;
                node_snapshots[i] = Some(snap);
            }
            Err(
                e @ (StepError::ConfigLimitExceeded { .. } | StepError::StackDepthExceeded { .. }),
            ) => {
                return Err(e);
            }
            Err(
                StepError::DisallowedToken { .. }
                | StepError::TokenOutOfRange { .. }
                | StepError::AlreadyTerminated
                | StepError::SnapshotGrammarMismatch
                | StepError::InvalidSpeculativeTree(_),
            ) => {
                node_valid[i] = false;
                node_snapshots[i] = None;
            }
        }
    }

    Ok(SpeculativeTreeSummary {
        num_nodes: m,
        stride_u64: stride,
        node_valid,
        node_snapshots,
    })
}

pub(crate) fn mask_speculative_tree_into_raw(
    grammar: &CompiledGrammar,
    base: &MaskSnapshot,
    tree: &SpeculativeTree,
    out_words: &mut [u64],
) -> Result<SpeculativeTreeSummary, StepError> {
    let m = tree.len();
    let stride = grammar.bitset_stride_u64();
    let expected = m
        .checked_mul(stride)
        .ok_or(StepError::InvalidSpeculativeTree(
            "bitmask table length overflow",
        ))?;
    if out_words.len() != expected {
        return Err(StepError::InvalidSpeculativeTree(
            "output bitmask slice length must equal num_nodes * bitset_stride_u64",
        ));
    }
    let summary = eval_tree_nodes(grammar, base, tree)?;
    for i in 0..m {
        let row = &mut out_words[i * stride..(i + 1) * stride];
        if let Some(snap) = &summary.node_snapshots[i] {
            write_valid_bitmask_raw(grammar, &snap.configs, snap.terminated, row);
        } else {
            row.fill(0);
        }
    }
    Ok(summary)
}

pub(crate) fn mask_speculative_tree_raw(
    grammar: &CompiledGrammar,
    base: &MaskSnapshot,
    tree: &SpeculativeTree,
) -> Result<SpeculativeTreeMask, StepError> {
    let m = tree.len();
    let stride = grammar.bitset_stride_u64();
    let words = m
        .checked_mul(stride)
        .ok_or(StepError::InvalidSpeculativeTree(
            "bitmask table length overflow",
        ))?;
    let bytes = words
        .checked_mul(8)
        .ok_or(StepError::InvalidSpeculativeTree(
            "bitmask byte size overflow",
        ))?;
    if bytes > DEFAULT_MAX_SPECULATIVE_MASK_BYTES {
        return Err(StepError::InvalidSpeculativeTree(
            "speculative tree bitmask exceeds 16 MiB default budget; use mask_speculative_tree_into or apply_speculative_tree_logits_f32",
        ));
    }
    let mut bitmasks = vec![0u64; words];
    let summary = mask_speculative_tree_into_raw(grammar, base, tree, &mut bitmasks)?;
    Ok(SpeculativeTreeMask { summary, bitmasks })
}

pub(crate) fn apply_speculative_tree_logits_f32_raw(
    grammar: &CompiledGrammar,
    base: &MaskSnapshot,
    tree: &SpeculativeTree,
    logits_2d: &mut [f32],
) -> Result<SpeculativeTreeSummary, StepError> {
    let m = tree.len();
    let v = grammar.vocab_size();
    let expected = m.checked_mul(v).ok_or(StepError::InvalidSpeculativeTree(
        "logit table length overflow",
    ))?;
    if logits_2d.len() != expected {
        return Err(StepError::InvalidSpeculativeTree(
            "output logit slice length must equal num_nodes * vocab_size",
        ));
    }
    let summary = eval_tree_nodes(grammar, base, tree)?;
    for i in 0..m {
        let row = &mut logits_2d[i * v..(i + 1) * v];
        if let Some(snap) = &summary.node_snapshots[i] {
            apply_logit_mask_f32_raw(grammar, &snap.configs, snap.terminated, row);
        } else {
            row.fill(f32::NEG_INFINITY);
        }
    }
    Ok(summary)
}
