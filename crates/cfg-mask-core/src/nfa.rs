//! Bounded Thompson NFA construction over UTF-8 byte ranges.

use crate::errors::CompileError;
use crate::utf8_dfa::RegexAst;
use crate::utf8_ranges::utf8_byte_sequences;
use std::collections::BTreeSet;

#[derive(Clone, Debug)]
pub(crate) struct NfaState {
    pub bytes: Vec<(u8, u8, u32)>,
    pub eps: Vec<u32>,
}

pub(crate) struct NfaBuilder {
    pub states: Vec<NfaState>,
    dfa_limit: u32,
    nfa_cap: usize,
}

impl NfaBuilder {
    pub fn new(dfa_limit: u32) -> Self {
        Self {
            states: Vec::new(),
            dfa_limit,
            nfa_cap: dfa_limit as usize,
        }
    }

    fn alloc(&mut self) -> Result<u32, CompileError> {
        if self.states.len() >= self.nfa_cap {
            return Err(CompileError::DfaStateLimitExceeded {
                limit: self.dfa_limit,
            });
        }
        let id = self.states.len() as u32;
        self.states.push(NfaState {
            bytes: Vec::new(),
            eps: Vec::new(),
        });
        Ok(id)
    }

    pub fn compile(&mut self, ast: &RegexAst) -> Result<(u32, u32), CompileError> {
        match ast {
            RegexAst::Empty => {
                let s = self.alloc()?;
                Ok((s, s))
            }
            RegexAst::ByteRange(lo, hi) => {
                let (s, e) = (self.alloc()?, self.alloc()?);
                self.states[s as usize].bytes.push((*lo, *hi, e));
                Ok((s, e))
            }
            RegexAst::Codepoints(ranges) => {
                let (s, e) = (self.alloc()?, self.alloc()?);
                let mut seqs = Vec::new();
                for &(lo, hi) in ranges {
                    utf8_byte_sequences(lo, hi, &mut seqs);
                }
                for seq in seqs {
                    let mut cur = s;
                    for (i, &(blo, bhi)) in seq.iter().enumerate() {
                        let next = if i + 1 == seq.len() { e } else { self.alloc()? };
                        self.states[cur as usize].bytes.push((blo, bhi, next));
                        cur = next;
                    }
                }
                Ok((s, e))
            }
            RegexAst::Seq(items) => {
                if items.is_empty() {
                    let s = self.alloc()?;
                    return Ok((s, s));
                }
                let (first_s, mut prev_e) = self.compile(&items[0])?;
                for item in &items[1..] {
                    let (ns, ne) = self.compile(item)?;
                    self.states[prev_e as usize].eps.push(ns);
                    prev_e = ne;
                }
                Ok((first_s, prev_e))
            }
            RegexAst::Alt(branches) => {
                let (s, e) = (self.alloc()?, self.alloc()?);
                for br in branches {
                    let (bs, be) = self.compile(br)?;
                    self.states[s as usize].eps.push(bs);
                    self.states[be as usize].eps.push(e);
                }
                Ok((s, e))
            }
            RegexAst::Repeat { sub, min, max } => {
                let max_check = max.unwrap_or(*min);
                if *min > self.dfa_limit || max_check > self.dfa_limit {
                    return Err(CompileError::DfaStateLimitExceeded {
                        limit: self.dfa_limit,
                    });
                }
                let mut parts: Vec<(u32, u32)> = Vec::new();
                for _ in 0..*min {
                    parts.push(self.compile(sub)?);
                }
                match max {
                    None => {
                        let (ls, le) = self.compile(sub)?;
                        let (ws, we) = (self.alloc()?, self.alloc()?);
                        self.states[ws as usize].eps.extend([ls, we]);
                        self.states[le as usize].eps.extend([ls, we]);
                        parts.push((ws, we));
                    }
                    Some(mx) => {
                        for _ in *min..*mx {
                            let (os, oe) = self.compile(sub)?;
                            let (ws, we) = (self.alloc()?, self.alloc()?);
                            self.states[ws as usize].eps.extend([os, we]);
                            self.states[oe as usize].eps.push(we);
                            parts.push((ws, we));
                        }
                    }
                }
                if parts.is_empty() {
                    let s = self.alloc()?;
                    return Ok((s, s));
                }
                let (first_s, mut prev_e) = parts[0];
                for &(ns, ne) in &parts[1..] {
                    self.states[prev_e as usize].eps.push(ns);
                    prev_e = ne;
                }
                Ok((first_s, prev_e))
            }
        }
    }

    pub fn eps_closure(&self, seeds: impl IntoIterator<Item = u32>) -> Vec<u32> {
        let mut set = BTreeSet::new();
        let mut stack: Vec<u32> = seeds.into_iter().collect();
        while let Some(u) = stack.pop() {
            if set.insert(u) {
                stack.extend_from_slice(&self.states[u as usize].eps);
            }
        }
        set.into_iter().collect()
    }
}
