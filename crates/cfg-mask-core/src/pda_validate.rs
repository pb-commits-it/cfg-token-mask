//! Shared `O((N + E) log N)` PDA acyclicity, productivity, and untrusted cache invariant checks.

use crate::pda_graph::PdaState;
use crate::CompileLimits;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

pub(crate) const MAX_HARD_STACK_DEPTH: u16 = 2_048;
pub(crate) const MAX_CACHE_STATES: usize = 262_144;

/// Iterative `O(N + E)` 3-color DFS detecting 0-byte call cycles among states reachable from `root_entry`.
pub(crate) fn find_reachable_call_cycle(states: &[PdaState], root_entry: u32) -> Option<usize> {
    let n = states.len();
    if root_entry as usize >= n {
        return None;
    }
    let mut reach = vec![false; n];
    let mut rq = VecDeque::from([root_entry as usize]);
    reach[root_entry as usize] = true;
    while let Some(u) = rq.pop_front() {
        for &(_, _, d) in &states[u].byte_edges {
            if !reach[d as usize] {
                reach[d as usize] = true;
                rq.push_back(d as usize);
            }
        }
        for &(ce, ret) in &states[u].calls {
            for nxt in [ce as usize, ret as usize] {
                if !reach[nxt] {
                    reach[nxt] = true;
                    rq.push_back(nxt);
                }
            }
        }
    }

    let mut color = vec![0u8; n];
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for start in 0..n {
        if !reach[start] || color[start] != 0 {
            continue;
        }
        color[start] = 1;
        stack.push((start, 0));
        while let Some((u, idx)) = stack.last_mut() {
            let u_val = *u;
            if *idx < states[u_val].calls.len() {
                let ce = states[u_val].calls[*idx].0 as usize;
                *idx += 1;
                if !reach[ce] {
                    continue;
                }
                match color[ce] {
                    1 => return Some(ce),
                    0 => {
                        color[ce] = 1;
                        stack.push((ce, 0));
                    }
                    _ => {}
                }
            } else {
                color[u_val] = 2;
                stack.pop();
            }
        }
    }
    None
}

/// Monotone Dijkstra worklist (`O((N + E) log N)`) computing exact `min_stack_need` for all states.
pub(crate) fn compute_min_stack_needs(states: &[PdaState]) -> Vec<u16> {
    let n = states.len();
    let mut rev_byte: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut rev_callee: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    let mut rev_ret: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    let mut needs = vec![u16::MAX; n];
    let mut heap: BinaryHeap<Reverse<(u16, usize)>> = BinaryHeap::new();

    for (u, st) in states.iter().enumerate() {
        if st.can_pop {
            needs[u] = 0;
            heap.push(Reverse((0, u)));
        }
        for &(_, _, d) in &st.byte_edges {
            rev_byte[d as usize].push(u);
        }
        for &(ce, ret) in &st.calls {
            rev_callee[ce as usize].push((u, ret as usize));
            rev_ret[ret as usize].push((u, ce as usize));
        }
    }

    while let Some(Reverse((cost, v))) = heap.pop() {
        if cost > needs[v] {
            continue;
        }
        for &u in &rev_byte[v] {
            if cost < needs[u] {
                needs[u] = cost;
                heap.push(Reverse((cost, u)));
            }
        }
        for &(u, ret) in &rev_callee[v] {
            let nr = needs[ret];
            if nr < u16::MAX {
                let cand = cost.saturating_add(1).max(nr);
                if cand < needs[u] {
                    needs[u] = cand;
                    heap.push(Reverse((cand, u)));
                }
            }
        }
        for &(u, ce) in &rev_ret[v] {
            let nc = needs[ce];
            if nc < u16::MAX {
                let cand = nc.saturating_add(1).max(cost);
                if cand < needs[u] {
                    needs[u] = cand;
                    heap.push(Reverse((cand, u)));
                }
            }
        }
    }
    needs
}

pub(crate) fn verify_pda_invariants(
    states: &[PdaState],
    root_entry: u32,
    lim: CompileLimits,
) -> Result<(), &'static str> {
    if lim.max_stack_depth == 0 || lim.max_stack_depth > MAX_HARD_STACK_DEPTH {
        return Err("max_stack_depth out of allowed range 1..=2048");
    }
    if lim.max_dfa_states == 0 || lim.max_dfa_states as usize > MAX_CACHE_STATES {
        return Err("max_dfa_states out of allowed range 1..=262144");
    }
    if states.len() > lim.max_dfa_states as usize {
        return Err("num_states exceeds max_dfa_states");
    }
    if root_entry as usize >= states.len() {
        return Err("root_entry out of bounds");
    }
    for st in states {
        if st.byte_edges.windows(2).any(|w| w[0].1 >= w[1].0) {
            return Err("unsorted or overlapping byte_edges");
        }
        if st.calls.windows(2).any(|w| w[0] >= w[1]) {
            return Err("unsorted or duplicate calls");
        }
    }
    if find_reachable_call_cycle(states, root_entry).is_some() {
        return Err("cyclic 0-byte call graph in cache");
    }
    let needs = compute_min_stack_needs(states);
    let root_need = needs[root_entry as usize];
    if root_need == u16::MAX || root_need.saturating_add(1) > lim.max_stack_depth {
        return Err("unproductive root or stack depth exceeded");
    }
    for (st, &need) in states.iter().zip(needs.iter()) {
        if st.min_stack_need != need {
            return Err("stored min_stack_need mismatch");
        }
        if st
            .byte_edges
            .iter()
            .any(|&(_, _, d)| needs[d as usize] == u16::MAX)
            || st
                .calls
                .iter()
                .any(|&(ce, ret)| needs[ce as usize] == u16::MAX || needs[ret as usize] == u16::MAX)
        {
            return Err("unpruned transition to dead state");
        }
    }
    Ok(())
}
