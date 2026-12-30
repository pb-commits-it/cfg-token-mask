//! Pushdown stack configuration stepping and eager pop-closure semantics with O(1) persistent stacks.

use crate::pda_graph::PdaState;
use crate::pda_validate::MAX_HARD_STACK_DEPTH;
use std::sync::Arc;

pub(crate) const ROOT_DONE: u32 = u32::MAX - 1;
pub(crate) const MAX_ACTIVE_CONFIGS: usize = 256;
pub(crate) const MAX_STEP_WORK: usize = 4_096;

#[derive(Debug)]
struct StackNode {
    ret_state: u32,
    depth: u16,
    stack_floor: u16,
    stack_hash: u64,
    parent: Option<Arc<StackNode>>,
}

impl Drop for StackNode {
    fn drop(&mut self) {
        // Iterative O(1)-native-stack drop prevents stack overflow on 2,048-deep chains.
        let mut cur = self.parent.take();
        while let Some(arc) = cur {
            match Arc::try_unwrap(arc) {
                Ok(mut node) => {
                    cur = node.parent.take();
                }
                Err(_) => break,
            }
        }
    }
}

/// Persistent reference-counted pushdown call stack with O(1) push/pop/clone/depth/floor.
#[derive(Clone, Debug, Default)]
pub(crate) struct PersistentStack(Option<Arc<StackNode>>);

impl PersistentStack {
    #[inline]
    pub const fn empty() -> Self {
        Self(None)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.0.as_ref().map_or(0, |n| n.depth as usize)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }

    #[inline]
    pub fn stack_floor(&self) -> u16 {
        self.0.as_ref().map_or(0, |n| n.stack_floor)
    }

    #[inline]
    fn stack_hash(&self) -> u64 {
        self.0.as_ref().map_or(0, |n| n.stack_hash)
    }

    #[inline]
    pub fn push(&self, ret_state: u32, ret_min_need: u16) -> Self {
        let new_depth = (self.len() as u16).saturating_add(1);
        let new_floor = self
            .stack_floor()
            .max(new_depth.saturating_add(ret_min_need));
        let new_hash = self
            .stack_hash()
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(u64::from(ret_state) ^ 0xBF58_476D_1CE4_E5B9)
            .rotate_left(17);
        Self(Some(Arc::new(StackNode {
            ret_state,
            depth: new_depth,
            stack_floor: new_floor,
            stack_hash: new_hash,
            parent: self.0.clone(),
        })))
    }

    #[inline]
    pub fn pop(&self) -> Option<(u32, Self)> {
        let node = self.0.as_ref()?;
        Some((node.ret_state, Self(node.parent.clone())))
    }
}

impl PartialEq for PersistentStack {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                if Arc::ptr_eq(a, b) {
                    return true;
                }
                if a.depth != b.depth || a.stack_hash != b.stack_hash {
                    return false;
                }
                let mut pa = Some(a);
                let mut pb = Some(b);
                while let (Some(na), Some(nb)) = (pa, pb) {
                    if Arc::ptr_eq(na, nb) {
                        return true;
                    }
                    if na.ret_state != nb.ret_state {
                        return false;
                    }
                    pa = na.parent.as_ref();
                    pb = nb.parent.as_ref();
                }
                pa.is_none() && pb.is_none()
            }
            _ => false,
        }
    }
}
impl Eq for PersistentStack {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PdaConfig {
    pub state: u32,
    pub stack: PersistentStack,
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
    if !config_within_depth(
        states,
        seed.state,
        seed.stack.len(),
        seed.stack.stack_floor(),
        cap,
    ) {
        return;
    }
    let mut cur = seed;
    loop {
        push_bounded(out, cur.clone(), overflowed);
        if *overflowed || cur.state == ROOT_DONE || !states[cur.state as usize].can_pop {
            break;
        }
        if let Some((ret, parent)) = cur.stack.pop() {
            cur.state = ret;
            cur.stack = parent;
        } else {
            cur.state = ROOT_DONE;
            cur.stack = PersistentStack::empty();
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
    configs: &[PdaConfig],
    bytes: &[u8],
    max_depth: usize,
    overflowed: &mut bool,
) -> Vec<PdaConfig> {
    let Some((&first, rest)) = bytes.split_first() else {
        return configs.to_vec();
    };
    let mut cur = step_configs_byte(states, configs, first, max_depth, overflowed);
    if cur.is_empty() || *overflowed {
        return cur;
    }
    for &b in rest {
        cur = step_configs_byte(states, &cur, b, max_depth, overflowed);
        if cur.is_empty() || *overflowed {
            break;
        }
    }
    cur
}

#[allow(clippy::too_many_arguments)]
fn step_from_frame(
    states: &[PdaState],
    u: u32,
    stack: &PersistentStack,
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
                stack: stack.clone(),
            },
            max_depth,
            out,
            overflowed,
        );
    }
    let cur_depth = stack.len();
    let cur_floor = stack.stack_floor();
    for &(ce, ret) in &states[u as usize].calls {
        if *overflowed {
            break;
        }
        let new_depth = cur_depth + 1;
        if new_depth >= max_depth {
            continue;
        }
        let ret_need = states[ret as usize].min_stack_need;
        let new_floor = cur_floor.max((new_depth as u16).saturating_add(ret_need));
        if new_floor as usize > max_depth {
            continue;
        }
        let pushed = stack.push(ret, ret_need);
        step_from_frame(states, ce, &pushed, b, max_depth, out, overflowed, budget);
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
        states, cfg.state, &cfg.stack, cur_peak, b, cap, out, overflowed, budget,
    );
}

#[allow(clippy::too_many_arguments)]
fn step_frame_peak(
    states: &[PdaState],
    u: u32,
    stack: &PersistentStack,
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
    let cur_depth = stack.len();
    let cur_floor = stack.stack_floor();
    if let Some(dst) = find_byte_edge(&states[u as usize], b) {
        let pre_pop = (cur_depth as u16)
            .saturating_add(states[dst as usize].min_stack_need)
            .max(cur_floor.saturating_sub(1))
            .max(cur_peak);
        let mut closed = Vec::with_capacity(2);
        eager_pop_close(
            states,
            PdaConfig {
                state: dst,
                stack: stack.clone(),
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
        let new_depth = cur_depth + 1;
        if new_depth >= max_depth {
            continue;
        }
        let ret_need = states[ret as usize].min_stack_need;
        let new_floor = cur_floor.max((new_depth as u16).saturating_add(ret_need));
        if new_floor as usize > max_depth {
            continue;
        }
        let next_peak = cur_peak
            .max(new_depth as u16)
            .max(new_floor.saturating_sub(1));
        let pushed = stack.push(ret, ret_need);
        step_frame_peak(
            states, ce, &pushed, next_peak, b, max_depth, out, overflowed, budget,
        );
    }
}
