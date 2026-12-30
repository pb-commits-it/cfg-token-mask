//! Pushdown stack configuration stepping and eager pop-closure semantics.

use crate::pda_graph::PdaState;
use crate::pda_validate::MAX_HARD_STACK_DEPTH;

pub(crate) const ROOT_DONE: u32 = u32::MAX - 1;
pub(crate) const MAX_ACTIVE_CONFIGS: usize = 256;
pub(crate) const MAX_STEP_WORK: usize = 4_096;

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct PdaConfig {
    pub state: u32,
    pub stack: Vec<u32>,
    pub stack_floor: u16,
}

#[inline]
pub(crate) fn find_byte_edge(st: &PdaState, b: u8) -> Option<u32> {
    let edges = &st.byte_edges;
    let idx = edges.partition_point(|&(lo, _, _)| lo <= b);
    if idx == 0 {
        return None;
    }
    let (_, hi, dst) = edges[idx - 1];
    (b <= hi).then_some(dst)
}

#[inline]
pub(crate) fn config_within_depth(
    states: &[PdaState],
    state: u32,
    stack_len: usize,
    floor: u16,
    max_depth: usize,
) -> bool {
    if state == ROOT_DONE {
        return floor as usize <= max_depth;
    }
    let need = states[state as usize].min_stack_need as usize;
    floor as usize <= max_depth && stack_len + 1 + need <= max_depth
}

#[inline]
fn push_bounded(out: &mut Vec<PdaConfig>, cfg: PdaConfig, overflowed: &mut bool) {
    if !out.contains(&cfg) {
        if out.len() < MAX_ACTIVE_CONFIGS {
            out.push(cfg);
        } else {
            *overflowed = true;
        }
    }
}

pub(crate) fn eager_pop_close(
    states: &[PdaState],
    seed: PdaConfig,
    max_depth: usize,
    out: &mut Vec<PdaConfig>,
    overflowed: &mut bool,
) {
    let cap = max_depth.min(MAX_HARD_STACK_DEPTH as usize);
    if !config_within_depth(states, seed.state, seed.stack.len(), seed.stack_floor, cap) {
        return;
    }
    let mut cur = seed;
    loop {
        push_bounded(out, cur.clone(), overflowed);
        if *overflowed || cur.state == ROOT_DONE || !states[cur.state as usize].can_pop {
            break;
        }
        if let Some(ret) = cur.stack.pop() {
            let mut floor = 0u16;
            for (i, &r) in cur.stack.iter().enumerate() {
                floor = floor.max((i as u16 + 1).saturating_add(states[r as usize].min_stack_need));
            }
            cur.state = ret;
            cur.stack_floor = floor;
        } else {
            cur.state = ROOT_DONE;
            cur.stack_floor = 0;
            push_bounded(out, cur, overflowed);
            break;
        }
    }
}

pub(crate) fn step_configs_byte(
    states: &[PdaState],
    configs: &[PdaConfig],
    b: u8,
    max_depth: usize,
    overflowed: &mut bool,
) -> Vec<PdaConfig> {
    let cap = max_depth.min(MAX_HARD_STACK_DEPTH as usize);
    let mut next = Vec::with_capacity(configs.len());
    let mut budget = MAX_STEP_WORK;
    for cfg in configs {
        if *overflowed {
            break;
        }
        if cfg.state == ROOT_DONE {
            continue;
        }
        step_from_frame(
            states,
            cfg.state,
            &cfg.stack,
            cfg.stack_floor,
            b,
            cap,
            &mut next,
            overflowed,
            &mut budget,
        );
    }
    next
}

pub(crate) fn step_configs_bytes(
    states: &[PdaState],
    mut configs: Vec<PdaConfig>,
    bytes: &[u8],
    max_depth: usize,
    overflowed: &mut bool,
) -> Vec<PdaConfig> {
    for &b in bytes {
        configs = step_configs_byte(states, &configs, b, max_depth, overflowed);
        if configs.is_empty() || *overflowed {
            break;
        }
    }
    configs
}

#[allow(clippy::too_many_arguments)]
fn step_from_frame(
    states: &[PdaState],
    u: u32,
    stack: &[u32],
    floor: u16,
    b: u8,
    max_depth: usize,
    out: &mut Vec<PdaConfig>,
    overflowed: &mut bool,
    budget: &mut usize,
) {
    if *overflowed {
        return;
    }
    if *budget == 0 {
        *overflowed = true;
        return;
    }
    *budget -= 1;
    if let Some(dst) = find_byte_edge(&states[u as usize], b) {
        eager_pop_close(
            states,
            PdaConfig {
                state: dst,
                stack: stack.to_vec(),
                stack_floor: floor,
            },
            max_depth,
            out,
            overflowed,
        );
    }
    for &(ce, ret) in &states[u as usize].calls {
        if *overflowed {
            break;
        }
        let new_depth = stack.len() + 1;
        if new_depth >= max_depth {
            continue;
        }
        let new_floor =
            floor.max((new_depth as u16).saturating_add(states[ret as usize].min_stack_need));
        if new_floor as usize > max_depth {
            continue;
        }
        let mut pushed = Vec::with_capacity(new_depth);
        pushed.extend_from_slice(stack);
        pushed.push(ret);
        step_from_frame(
            states, ce, &pushed, new_floor, b, max_depth, out, overflowed, budget,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_config_byte_with_peak(
    states: &[PdaState],
    cfg: &PdaConfig,
    cur_peak: u16,
    b: u8,
    max_depth: usize,
    out: &mut Vec<(PdaConfig, u16)>,
    overflowed: &mut bool,
    budget: &mut usize,
) {
    if cfg.state == ROOT_DONE || *overflowed {
        return;
    }
    let cap = max_depth.min(MAX_HARD_STACK_DEPTH as usize);
    step_frame_peak(
        states,
        cfg.state,
        &cfg.stack,
        cfg.stack_floor,
        cur_peak,
        b,
        cap,
        out,
        overflowed,
        budget,
    );
}

#[allow(clippy::too_many_arguments)]
fn step_frame_peak(
    states: &[PdaState],
    u: u32,
    stack: &[u32],
    floor: u16,
    cur_peak: u16,
    b: u8,
    max_depth: usize,
    out: &mut Vec<(PdaConfig, u16)>,
    overflowed: &mut bool,
    budget: &mut usize,
) {
    if *overflowed {
        return;
    }
    if *budget == 0 {
        *overflowed = true;
        return;
    }
    *budget -= 1;
    if let Some(dst) = find_byte_edge(&states[u as usize], b) {
        let pre_pop = (stack.len() as u16)
            .saturating_add(states[dst as usize].min_stack_need)
            .max(floor.saturating_sub(1))
            .max(cur_peak);
        let mut closed = Vec::with_capacity(2);
        eager_pop_close(
            states,
            PdaConfig {
                state: dst,
                stack: stack.to_vec(),
                stack_floor: floor,
            },
            max_depth,
            &mut closed,
            overflowed,
        );
        for c in closed {
            out.push((c, pre_pop));
        }
    }
    for &(ce, ret) in &states[u as usize].calls {
        if *overflowed {
            break;
        }
        let new_depth = stack.len() + 1;
        if new_depth >= max_depth {
            continue;
        }
        let new_floor =
            floor.max((new_depth as u16).saturating_add(states[ret as usize].min_stack_need));
        if new_floor as usize > max_depth {
            continue;
        }
        let next_peak = cur_peak
            .max(new_depth as u16)
            .max(new_floor.saturating_sub(1));
        let mut pushed = Vec::with_capacity(new_depth);
        pushed.extend_from_slice(stack);
        pushed.push(ret);
        step_frame_peak(
            states, ce, &pushed, new_floor, next_peak, b, max_depth, out, overflowed, budget,
        );
    }
}
