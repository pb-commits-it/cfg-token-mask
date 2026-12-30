//! Compile-time PDA `[u64]` token bitset precomputation and suffix-grouped mid-token pop tables.

use crate::errors::CompileError;
use crate::pda_graph::{PdaGraph, PdaState};
use crate::pda_step::{
    step_config_byte_with_peak, PdaConfig, PersistentStack, MAX_ACTIVE_CONFIGS, MAX_STEP_WORK,
    ROOT_DONE,
};
use crate::trie::{CacheAlignedTrieNode, VocabIndex};
use std::collections::{BTreeSet, HashMap};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PopSuffixGroup {
    pub suffix: Vec<u8>,
    pub internal_extra: u16,
    pub token_ids: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CompiledStateMeta {
    pub fast_safe_depth: u16,
    pub push_bounds: Vec<(u32, u16)>,
    pub pop_groups: Vec<PopSuffixGroup>,
}

type SuffixMap = HashMap<Vec<u8>, (u16, Vec<u32>)>;

pub(crate) fn precompute_bitsets(
    graph: &PdaGraph,
    vocab: &VocabIndex,
    max_depth: u16,
) -> Result<(Vec<u64>, Vec<CompiledStateMeta>, usize), CompileError> {
    let stride = vocab.vocab_size().div_ceil(64);
    let n = graph.states.len();
    let state_first = compute_state_first_bytes(&graph.states);
    let rule_pop_first = compute_rule_pop_first_bytes(graph, &state_first);
    let mut bitsets = vec![0u64; n * stride];
    let mut metas = Vec::with_capacity(n);

    for st_idx in 0..n {
        let mask_slice = &mut bitsets[st_idx * stride..(st_idx + 1) * stride];
        let mut best_extra: HashMap<u32, u16> = HashMap::new();
        let mut suffix_map: SuffixMap = HashMap::new();
        let pop_first = &rule_pop_first[graph.state_rule[st_idx]];
        let mut overflowed = false;

        let init = vec![(
            PdaConfig {
                state: st_idx as u32,
                stack: PersistentStack::empty(),
            },
            0u16,
        )];
        walk_state_trie(
            &graph.states,
            init,
            &vocab.nodes()[0],
            vocab,
            max_depth as usize,
            pop_first,
            &mut best_extra,
            &mut suffix_map,
            &mut overflowed,
        );
        if overflowed {
            return Err(CompileError::AmbiguityLimitExceeded {
                limit: MAX_ACTIVE_CONFIGS,
            });
        }

        let base_need = graph.states[st_idx].min_stack_need;
        let mut max_extra = base_need;
        let mut push_bounds = Vec::new();
        for (tid, extra) in best_extra {
            if extra < max_depth {
                mask_slice[tid as usize >> 6] |= 1u64 << (tid & 63);
                max_extra = max_extra.max(extra);
                if extra > base_need {
                    push_bounds.push((tid, extra));
                }
            }
        }
        push_bounds.sort_unstable();
        let fast_safe_depth = max_depth.saturating_sub(max_extra);

        let mut pop_groups: Vec<PopSuffixGroup> = suffix_map
            .into_iter()
            .map(|(suffix, (internal_extra, mut token_ids))| {
                token_ids.sort_unstable();
                token_ids.dedup();
                PopSuffixGroup {
                    suffix,
                    internal_extra,
                    token_ids,
                }
            })
            .collect();
        pop_groups.sort_by(|a, b| a.suffix.cmp(&b.suffix));
        metas.push(CompiledStateMeta {
            fast_safe_depth,
            push_bounds,
            pop_groups,
        });
    }
    Ok((bitsets, metas, stride))
}

fn step_tracked(
    states: &[PdaState],
    tracked: &[(PdaConfig, u16)],
    b: u8,
    max_depth: usize,
    overflowed: &mut bool,
) -> (Vec<(PdaConfig, u16)>, Option<u16>) {
    let mut stayed: Vec<(PdaConfig, u16)> = Vec::new();
    let mut best_pop: Option<u16> = None;
    let mut budget = MAX_STEP_WORK;
    for (cfg, peak) in tracked {
        if *overflowed {
            break;
        }
        let mut next = Vec::with_capacity(4);
        step_config_byte_with_peak(
            states,
            cfg,
            *peak,
            b,
            max_depth,
            &mut next,
            overflowed,
            &mut budget,
        );
        for (c, new_peak) in next {
            if c.state == ROOT_DONE {
                best_pop = Some(best_pop.map_or(new_peak, |p| p.min(new_peak)));
            } else if let Some(ex) = stayed.iter_mut().find(|(ec, _)| *ec == c) {
                ex.1 = ex.1.min(new_peak);
            } else if stayed.len() < MAX_ACTIVE_CONFIGS {
                stayed.push((c, new_peak));
            } else {
                *overflowed = true;
            }
        }
    }
    (stayed, best_pop)
}

#[allow(clippy::too_many_arguments)]
fn walk_state_trie(
    states: &[PdaState],
    mut cfgs: Vec<(PdaConfig, u16)>,
    node: &CacheAlignedTrieNode,
    vocab: &VocabIndex,
    max_depth: usize,
    pop_first: &[u64; 4],
    best_extra: &mut HashMap<u32, u16>,
    suffix_map: &mut SuffixMap,
    overflowed: &mut bool,
) {
    if *overflowed {
        return;
    }
    let prefix = vocab.node_prefix(node);
    for (i, &b) in prefix.iter().enumerate() {
        let (stayed, popped) = step_tracked(states, &cfgs, b, max_depth, overflowed);
        if *overflowed {
            return;
        }
        if let Some(pop_peak) = popped {
            collect_subtree_suffixes(
                node,
                &prefix[i + 1..],
                pop_peak,
                vocab,
                pop_first,
                best_extra,
                suffix_map,
            );
        }
        cfgs = stayed;
        if cfgs.is_empty() {
            return;
        }
    }

    let min_extra = cfgs
        .iter()
        .map(|(c, peak)| {
            let top =
                (c.stack.len() as u16).saturating_add(states[c.state as usize].min_stack_need);
            top.max(c.stack.stack_floor().saturating_sub(1)).max(*peak)
        })
        .min()
        .unwrap_or(u16::MAX);

    for &tid in vocab.node_tokens(node) {
        let entry = best_extra.entry(tid).or_insert(u16::MAX);
        *entry = (*entry).min(min_extra);
    }

    let (cbytes, ctargets) = vocab.node_children(node);
    for (&b, &cid) in cbytes.iter().zip(ctargets.iter()) {
        let child = &vocab.nodes()[cid as usize];
        let (stayed, popped) = step_tracked(states, &cfgs, b, max_depth, overflowed);
        if *overflowed {
            return;
        }
        if let Some(pop_peak) = popped {
            collect_subtree_suffixes(
                child,
                vocab.node_prefix(child),
                pop_peak,
                vocab,
                pop_first,
                best_extra,
                suffix_map,
            );
        }
        if !stayed.is_empty() {
            walk_state_trie(
                states, stayed, child, vocab, max_depth, pop_first, best_extra, suffix_map,
                overflowed,
            );
        }
    }
}

fn collect_subtree_suffixes(
    node: &CacheAlignedTrieNode,
    cur_suffix: &[u8],
    pop_peak: u16,
    vocab: &VocabIndex,
    pop_first: &[u64; 4],
    best_extra: &mut HashMap<u32, u16>,
    suffix_map: &mut SuffixMap,
) {
    if let Some(&b0) = cur_suffix.first() {
        if (pop_first[b0 as usize >> 6] & (1u64 << (b0 & 63))) == 0 {
            return;
        }
    }
    if cur_suffix.is_empty() {
        for &tid in vocab.node_tokens(node) {
            let entry = best_extra.entry(tid).or_insert(u16::MAX);
            *entry = (*entry).min(pop_peak);
        }
    } else if !vocab.node_tokens(node).is_empty() {
        let e = suffix_map
            .entry(cur_suffix.to_vec())
            .or_insert_with(|| (pop_peak, Vec::new()));
        e.0 = e.0.min(pop_peak);
        e.1.extend_from_slice(vocab.node_tokens(node));
    }
    let (cbytes, ctargets) = vocab.node_children(node);
    for (&b, &cid) in cbytes.iter().zip(ctargets.iter()) {
        if cur_suffix.is_empty() && (pop_first[b as usize >> 6] & (1u64 << (b & 63))) == 0 {
            continue;
        }
        let child = &vocab.nodes()[cid as usize];
        let cp = vocab.node_prefix(child);
        let mut next_suf = Vec::with_capacity(cur_suffix.len() + 1 + cp.len());
        next_suf.extend_from_slice(cur_suffix);
        next_suf.push(b);
        next_suf.extend_from_slice(cp);
        collect_subtree_suffixes(
            child, &next_suf, pop_peak, vocab, pop_first, best_extra, suffix_map,
        );
    }
}

pub(crate) fn compute_state_first_bytes(states: &[PdaState]) -> Vec<[u64; 4]> {
    let n = states.len();
    let mut fb = vec![[0u64; 4]; n];
    for (i, st) in states.iter().enumerate() {
        for &(lo, hi, _) in &st.byte_edges {
            for b in lo..=hi {
                fb[i][b as usize >> 6] |= 1u64 << (b & 63);
            }
        }
    }
    loop {
        let mut changed = false;
        for i in 0..n {
            let mut cur = fb[i];
            for &(ce, _) in &states[i].calls {
                for (dst, &src) in cur.iter_mut().zip(fb[ce as usize].iter()) {
                    *dst |= src;
                }
            }
            if cur != fb[i] {
                fb[i] = cur;
                changed = true;
            }
        }
        if !changed {
            return fb;
        }
    }
}

fn compute_rule_pop_first_bytes(graph: &PdaGraph, state_first: &[[u64; 4]]) -> Vec<[u64; 4]> {
    let num_rules = graph.rule_entries.len();
    let mut entry_to_rules: HashMap<u32, Vec<usize>> = HashMap::with_capacity(num_rules);
    for (r, &entry) in graph.rule_entries.iter().enumerate() {
        entry_to_rules.entry(entry).or_default().push(r);
    }
    let mut callers: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); num_rules];
    for st in &graph.states {
        for &(ce, ret) in &st.calls {
            if let Some(rules) = entry_to_rules.get(&ce) {
                for &r in rules {
                    callers[r].insert(ret);
                }
            }
        }
    }
    loop {
        let mut changed = false;
        for r in 0..num_rules {
            let cur_rets: Vec<u32> = callers[r].iter().copied().collect();
            for ret in cur_rets {
                if graph.states[ret as usize].can_pop {
                    let parent_r = graph.state_rule[ret as usize];
                    let parent_set: Vec<u32> = callers[parent_r].iter().copied().collect();
                    for pr in parent_set {
                        if callers[r].insert(pr) {
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut out = vec![[0u64; 4]; num_rules];
    for r in 0..num_rules {
        for &ret in &callers[r] {
            for w in 0..4 {
                out[r][w] |= state_first[ret as usize][w];
            }
        }
    }
    out
}
