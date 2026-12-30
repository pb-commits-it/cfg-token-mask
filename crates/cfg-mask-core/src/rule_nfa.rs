//! Rule-level NFA builder and nullability fixed-point for `GrammarIr`.

use crate::dfa::DEAD_STATE;
use crate::errors::CompileError;
use crate::ir::{GrammarIr, IrExpr};
use std::collections::BTreeSet;

#[derive(Clone, Default)]
pub(crate) struct RuleNfaNode {
    pub bytes: Vec<(u8, u8, u32)>,
    pub calls: Vec<(usize, u32)>,
    pub eps: Vec<u32>,
}

pub(crate) struct RuleNfa {
    pub nodes: Vec<RuleNfaNode>,
    pub dfa_limit: u32,
}

impl RuleNfa {
    fn alloc(&mut self) -> Result<u32, CompileError> {
        if self.nodes.len() >= self.dfa_limit as usize {
            return Err(CompileError::DfaStateLimitExceeded {
                limit: self.dfa_limit,
            });
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(RuleNfaNode::default());
        Ok(id)
    }

    pub fn build(&mut self, expr: &IrExpr, nullable: &[bool]) -> Result<(u32, u32), CompileError> {
        match expr {
            IrExpr::Empty => {
                let s = self.alloc()?;
                Ok((s, s))
            }
            IrExpr::Bytes(bs) => {
                let s = self.alloc()?;
                let mut cur = s;
                for &b in bs {
                    let nxt = self.alloc()?;
                    self.nodes[cur as usize].bytes.push((b, b, nxt));
                    cur = nxt;
                }
                Ok((s, cur))
            }
            IrExpr::ByteRange(lo, hi) => {
                let (s, e) = (self.alloc()?, self.alloc()?);
                self.nodes[s as usize].bytes.push((*lo, *hi, e));
                Ok((s, e))
            }
            IrExpr::Dfa(dfa) => {
                if dfa.start_state() == DEAD_STATE {
                    return Ok((self.alloc()?, self.alloc()?));
                }
                let e = self.alloc()?;
                let mut map = Vec::with_capacity(dfa.num_states());
                for _ in 0..dfa.num_states() {
                    map.push(self.alloc()?);
                }
                for (st_idx, row) in dfa.transitions().iter().enumerate() {
                    let u = map[st_idx];
                    if dfa.is_accepting(st_idx as u32) {
                        self.nodes[u as usize].eps.push(e);
                    }
                    let mut b = 0usize;
                    while b < 256 {
                        let dst = row[b];
                        let mut nb = b + 1;
                        while nb < 256 && row[nb] == dst {
                            nb += 1;
                        }
                        if dst != DEAD_STATE {
                            self.nodes[u as usize].bytes.push((
                                b as u8,
                                (nb - 1) as u8,
                                map[dst as usize],
                            ));
                        }
                        b = nb;
                    }
                }
                Ok((map[dfa.start_state() as usize], e))
            }
            IrExpr::RuleRef(r) => {
                let (s, e) = (self.alloc()?, self.alloc()?);
                self.nodes[s as usize].calls.push((*r, e));
                if nullable[*r] {
                    self.nodes[s as usize].eps.push(e);
                }
                Ok((s, e))
            }
            IrExpr::Seq(v) => {
                if v.is_empty() {
                    let s = self.alloc()?;
                    return Ok((s, s));
                }
                let (fs, mut pe) = self.build(&v[0], nullable)?;
                for item in &v[1..] {
                    let (ns, ne) = self.build(item, nullable)?;
                    self.nodes[pe as usize].eps.push(ns);
                    pe = ne;
                }
                Ok((fs, pe))
            }
            IrExpr::Alt(v) => {
                let (s, e) = (self.alloc()?, self.alloc()?);
                for br in v {
                    let (bs, be) = self.build(br, nullable)?;
                    self.nodes[s as usize].eps.push(bs);
                    self.nodes[be as usize].eps.push(e);
                }
                Ok((s, e))
            }
            IrExpr::Repeat { sub, min, max } => {
                let cap = max.unwrap_or(*min);
                if *min > self.dfa_limit || cap > self.dfa_limit {
                    return Err(CompileError::DfaStateLimitExceeded {
                        limit: self.dfa_limit,
                    });
                }
                let mut parts = Vec::new();
                for _ in 0..*min {
                    parts.push(self.build(sub, nullable)?);
                }
                match max {
                    None => {
                        let (ls, le) = self.build(sub, nullable)?;
                        let (ws, we) = (self.alloc()?, self.alloc()?);
                        self.nodes[ws as usize].eps.extend([ls, we]);
                        self.nodes[le as usize].eps.extend([ls, we]);
                        parts.push((ws, we));
                    }
                    Some(mx) => {
                        for _ in *min..*mx {
                            let (os, oe) = self.build(sub, nullable)?;
                            let (ws, we) = (self.alloc()?, self.alloc()?);
                            self.nodes[ws as usize].eps.extend([os, we]);
                            self.nodes[oe as usize].eps.push(we);
                            parts.push((ws, we));
                        }
                    }
                }
                if parts.is_empty() {
                    let s = self.alloc()?;
                    return Ok((s, s));
                }
                let (fs, mut pe) = parts[0];
                for &(ns, ne) in &parts[1..] {
                    self.nodes[pe as usize].eps.push(ns);
                    pe = ne;
                }
                Ok((fs, pe))
            }
        }
    }

    pub fn closure(&self, seeds: impl IntoIterator<Item = u32>) -> Vec<u32> {
        let mut set = BTreeSet::new();
        let mut stack: Vec<u32> = seeds.into_iter().collect();
        while let Some(u) = stack.pop() {
            if set.insert(u) {
                stack.extend_from_slice(&self.nodes[u as usize].eps);
            }
        }
        set.into_iter().collect()
    }
}

pub(crate) fn compute_nullable(ir: &GrammarIr) -> Vec<bool> {
    fn eval(e: &IrExpr, n: &[bool]) -> bool {
        match e {
            IrExpr::Empty => true,
            IrExpr::Bytes(b) => b.is_empty(),
            IrExpr::ByteRange(_, _) => false,
            IrExpr::Dfa(d) => d.is_accepting(d.start_state()),
            IrExpr::RuleRef(r) => n[*r],
            IrExpr::Seq(v) => v.iter().all(|x| eval(x, n)),
            IrExpr::Alt(v) => v.iter().any(|x| eval(x, n)),
            IrExpr::Repeat { sub, min, .. } => *min == 0 || eval(sub, n),
        }
    }
    let mut nul = vec![false; ir.rules.len()];
    loop {
        let mut changed = false;
        for (i, r) in ir.rules.iter().enumerate() {
            if !nul[i] && eval(&r.expr, &nul) {
                nul[i] = true;
                changed = true;
            }
        }
        if !changed {
            return nul;
        }
    }
}
