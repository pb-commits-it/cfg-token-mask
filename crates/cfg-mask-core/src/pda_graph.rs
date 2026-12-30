//! Pushdown Automaton (PDA) determinization, unguarded-cycle detection, and stack-bound pruning.

use crate::errors::CompileError;
use crate::ir::GrammarIr;
use crate::pda_validate::{
    compute_min_stack_needs, find_reachable_call_cycle, MAX_CACHE_STATES, MAX_HARD_STACK_DEPTH,
};
use crate::rule_nfa::{compute_nullable, RuleNfa};
use crate::CompileLimits;
use std::collections::{BTreeMap, HashMap, VecDeque};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PdaState {
    pub byte_edges: Vec<(u8, u8, u32)>,
    pub calls: Vec<(u32, u32)>, // (callee_entry_state, return_state)
    pub can_pop: bool,
    pub min_stack_need: u16,
}

#[derive(Clone, Debug)]
pub(crate) struct PdaGraph {
    pub states: Vec<PdaState>,
    pub state_rule: Vec<usize>,
    pub rule_entries: Vec<u32>,
    pub root_entry: u32,
}

pub(crate) fn build_pda_graph(
    ir: &GrammarIr,
    lim: CompileLimits,
) -> Result<PdaGraph, CompileError> {
    let nullable = compute_nullable(ir);
    let mut states: Vec<PdaState> = Vec::new();
    let mut state_rule: Vec<usize> = Vec::new();
    let mut rule_entries = vec![0u32; ir.rules.len()];
    let mut raw_calls: Vec<(usize, usize, u32)> = Vec::new();
    let max_subset_u32s = (lim.max_dfa_states as usize)
        .saturating_mul(32)
        .min(2_097_152);
    let mut total_subset_u32s = 0usize;

    for (r_idx, rule) in ir.rules.iter().enumerate() {
        let mut nfa = RuleNfa {
            nodes: Vec::new(),
            dfa_limit: lim.max_dfa_states,
        };
        let (s0, exit) = nfa.build(&rule.expr, &nullable)?;
        let init = nfa.closure([s0]);
        let mut sub_map: HashMap<Vec<u32>, u32> = HashMap::new();
        let mut q: VecDeque<Vec<u32>> = VecDeque::new();

        let mut alloc_sub = |set: Vec<u32>,
                             states: &mut Vec<PdaState>,
                             state_rule: &mut Vec<usize>,
                             sub_map: &mut HashMap<Vec<u32>, u32>,
                             q: &mut VecDeque<Vec<u32>>|
         -> Result<u32, CompileError> {
            if let Some(&id) = sub_map.get(&set) {
                return Ok(id);
            }
            total_subset_u32s = total_subset_u32s.saturating_add(set.len());
            if states.len() >= lim.max_dfa_states as usize || total_subset_u32s > max_subset_u32s {
                return Err(CompileError::DfaStateLimitExceeded {
                    limit: lim.max_dfa_states,
                });
            }
            let id = states.len() as u32;
            let can_pop = set.binary_search(&exit).is_ok();
            states.push(PdaState {
                byte_edges: Vec::new(),
                calls: Vec::new(),
                can_pop,
                min_stack_need: u16::MAX,
            });
            state_rule.push(r_idx);
            sub_map.insert(set.clone(), id);
            q.push_back(set);
            Ok(id)
        };

        rule_entries[r_idx] = alloc_sub(init, &mut states, &mut state_rule, &mut sub_map, &mut q)?;
        while let Some(cur) = q.pop_front() {
            let cur_id = sub_map[&cur] as usize;
            let mut cuts = [false; 257];
            cuts[0] = true;
            cuts[256] = true;
            let mut call_groups: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
            for &u in &cur {
                for &(lo, hi, _) in &nfa.nodes[u as usize].bytes {
                    cuts[lo as usize] = true;
                    cuts[hi as usize + 1] = true;
                }
                for &(cr, ret_nfa) in &nfa.nodes[u as usize].calls {
                    call_groups.entry(cr).or_default().push(ret_nfa);
                }
            }
            for (cr, ret_seeds) in call_groups {
                let ret_id = alloc_sub(
                    nfa.closure(ret_seeds),
                    &mut states,
                    &mut state_rule,
                    &mut sub_map,
                    &mut q,
                )?;
                raw_calls.push((cur_id, cr, ret_id));
            }
            let mut b = 0usize;
            while b < 256 {
                let mut nb = b + 1;
                while nb < 256 && !cuts[nb] {
                    nb += 1;
                }
                let probe = b as u8;
                let mut dsts = Vec::new();
                for &u in &cur {
                    for &(lo, hi, d) in &nfa.nodes[u as usize].bytes {
                        if lo <= probe && probe <= hi {
                            dsts.push(d);
                        }
                    }
                }
                if !dsts.is_empty() {
                    let nxt_id = alloc_sub(
                        nfa.closure(dsts),
                        &mut states,
                        &mut state_rule,
                        &mut sub_map,
                        &mut q,
                    )?;
                    states[cur_id]
                        .byte_edges
                        .push((b as u8, (nb - 1) as u8, nxt_id));
                }
                b = nb;
            }
        }
    }
    for (src, cr, ret_id) in raw_calls {
        states[src].calls.push((rule_entries[cr], ret_id));
        states[src].calls.sort_unstable();
        states[src].calls.dedup();
    }
    let root_entry = rule_entries[ir.root];
    let mut graph = PdaGraph {
        states,
        state_rule,
        rule_entries,
        root_entry,
    };
    validate_and_prune(&mut graph, lim)?;
    Ok(graph)
}

fn validate_and_prune(g: &mut PdaGraph, lim: CompileLimits) -> Result<(), CompileError> {
    if lim.max_dfa_states == 0 || lim.max_dfa_states as usize > MAX_CACHE_STATES {
        return Err(CompileError::DfaStateLimitExceeded {
            limit: lim.max_dfa_states,
        });
    }
    if lim.max_stack_depth == 0 || lim.max_stack_depth > MAX_HARD_STACK_DEPTH {
        return Err(CompileError::StackDepthLimitExceeded {
            limit: lim.max_stack_depth,
        });
    }
    if let Some(cyc) = find_reachable_call_cycle(&g.states, g.root_entry) {
        return Err(CompileError::UnguardedRecursion(format!("state {cyc}")));
    }
    let needs = compute_min_stack_needs(&g.states);
    for (st, &need) in g.states.iter_mut().zip(needs.iter()) {
        st.min_stack_need = need;
    }
    let root_need = g.states[g.root_entry as usize].min_stack_need;
    if root_need == u16::MAX {
        return Err(CompileError::UnproductiveGrammar(
            "root cannot reach terminal acceptance".into(),
        ));
    }
    if root_need.saturating_add(1) > lim.max_stack_depth {
        return Err(CompileError::StackDepthLimitExceeded {
            limit: lim.max_stack_depth,
        });
    }
    let dead: Vec<bool> = g
        .states
        .iter()
        .map(|s| s.min_stack_need == u16::MAX)
        .collect();
    for s in &mut g.states {
        s.byte_edges.retain(|&(_, _, d)| !dead[d as usize]);
        s.calls
            .retain(|&(ce, ret)| !dead[ce as usize] && !dead[ret as usize]);
    }
    Ok(())
}
