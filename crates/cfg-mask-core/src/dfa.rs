//! Linear-time bounded byte DFA compiler (`0` backtracking, `0` ReDoS).

use crate::errors::CompileError;
use crate::nfa::NfaBuilder;
use crate::trie::{CacheAlignedTrieNode, VocabIndex};
use crate::utf8_dfa::{parse_regex, RegexAst};
use crate::CompileLimits;
use std::collections::{HashMap, VecDeque};

pub const DEAD_STATE: u32 = u32::MAX;

/// Deterministic byte automaton (`O(len)` matching, zero backtracking).
#[derive(Clone, Debug)]
pub struct ByteDfa {
    transitions: Vec<[u32; 256]>,
    accepting: Vec<bool>,
    start: u32,
}

impl ByteDfa {
    /// Compile an anchored regex/terminal pattern (`^...$` or full-slice match).
    pub fn compile_anchored(pattern: &str, lim: CompileLimits) -> Result<Self, CompileError> {
        let parsed = parse_regex(pattern)?;
        Self::from_ast(&parsed.ast, lim)
    }

    /// Compile an ECMA-262 / JSON Schema `pattern` (unanchored substring match unless `^` / `$`).
    pub fn compile_json_pattern(pattern: &str, lim: CompileLimits) -> Result<Self, CompileError> {
        let parsed = parse_regex(pattern)?;
        let any_unicode = RegexAst::Repeat {
            sub: Box::new(RegexAst::Codepoints(vec![(0x00, 0x10FFFF)])),
            min: 0,
            max: None,
        };
        let mut seq = Vec::new();
        if !parsed.anchored_start {
            seq.push(any_unicode.clone());
        }
        seq.push(parsed.ast);
        if !parsed.anchored_end {
            seq.push(any_unicode);
        }
        Self::from_ast(&RegexAst::Seq(seq), lim)
    }

    pub(crate) fn from_ast(ast: &RegexAst, lim: CompileLimits) -> Result<Self, CompileError> {
        let mut nfa = NfaBuilder::new(lim.max_dfa_states);
        let (nfa_s, nfa_accept) = nfa.compile(ast)?;
        let init_subset = nfa.eps_closure([nfa_s]);

        let max_subset_u32s = (lim.max_dfa_states as usize)
            .saturating_mul(32)
            .min(2_097_152);
        let mut total_subset_u32s = init_subset.len();
        if lim.max_dfa_states == 0 || total_subset_u32s > max_subset_u32s {
            return Err(CompileError::DfaStateLimitExceeded {
                limit: lim.max_dfa_states,
            });
        }

        let mut subset_to_id: HashMap<Vec<u32>, u32> = HashMap::new();
        let mut queue: VecDeque<Vec<u32>> = VecDeque::new();
        let mut transitions: Vec<[u32; 256]> = Vec::new();
        let mut accepting: Vec<bool> = Vec::new();

        subset_to_id.insert(init_subset.clone(), 0);
        accepting.push(init_subset.binary_search(&nfa_accept).is_ok());
        transitions.push([DEAD_STATE; 256]);
        queue.push_back(init_subset);

        while let Some(cur_set) = queue.pop_front() {
            let cur_id = subset_to_id[&cur_set] as usize;
            let mut cuts = [false; 257];
            cuts[0] = true;
            cuts[256] = true;
            for &u in &cur_set {
                for &(lo, hi, _) in &nfa.states[u as usize].bytes {
                    cuts[lo as usize] = true;
                    cuts[hi as usize + 1] = true;
                }
            }
            let mut b = 0usize;
            while b < 256 {
                let mut next_b = b + 1;
                while next_b < 256 && !cuts[next_b] {
                    next_b += 1;
                }
                let probe = b as u8;
                let mut targets = Vec::new();
                for &u in &cur_set {
                    for &(lo, hi, dst) in &nfa.states[u as usize].bytes {
                        if lo <= probe && probe <= hi {
                            targets.push(dst);
                        }
                    }
                }
                if !targets.is_empty() {
                    let next_set = nfa.eps_closure(targets);
                    let next_id = if let Some(&id) = subset_to_id.get(&next_set) {
                        id
                    } else {
                        total_subset_u32s = total_subset_u32s.saturating_add(next_set.len());
                        if transitions.len() >= lim.max_dfa_states as usize
                            || total_subset_u32s > max_subset_u32s
                        {
                            return Err(CompileError::DfaStateLimitExceeded {
                                limit: lim.max_dfa_states,
                            });
                        }
                        let id = transitions.len() as u32;
                        subset_to_id.insert(next_set.clone(), id);
                        accepting.push(next_set.binary_search(&nfa_accept).is_ok());
                        transitions.push([DEAD_STATE; 256]);
                        queue.push_back(next_set);
                        id
                    };
                    transitions[cur_id][b..next_b].fill(next_id);
                }
                b = next_b;
            }
        }
        Ok(Self {
            transitions,
            accepting,
            start: 0,
        }
        .prune_dead())
    }

    pub(crate) fn new_pruned(
        transitions: Vec<[u32; 256]>,
        accepting: Vec<bool>,
        start: u32,
    ) -> Self {
        if start == DEAD_STATE {
            return Self {
                transitions,
                accepting,
                start,
            };
        }
        Self {
            transitions,
            accepting,
            start,
        }
        .prune_dead()
    }

    fn prune_dead(mut self) -> Self {
        let n = self.transitions.len();
        let mut rev: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (u, row) in self.transitions.iter().enumerate() {
            for &v in row {
                if v != DEAD_STATE {
                    rev[v as usize].push(u);
                }
            }
        }
        let mut live = vec![false; n];
        let mut q: VecDeque<usize> = VecDeque::new();
        for (i, &acc) in self.accepting.iter().enumerate() {
            if acc {
                live[i] = true;
                q.push_back(i);
            }
        }
        while let Some(v) = q.pop_front() {
            for &u in &rev[v] {
                if !live[u] {
                    live[u] = true;
                    q.push_back(u);
                }
            }
        }
        if !live[self.start as usize] {
            self.start = DEAD_STATE;
        }
        for row in &mut self.transitions {
            for dst in row.iter_mut() {
                if *dst != DEAD_STATE && !live[*dst as usize] {
                    *dst = DEAD_STATE;
                }
            }
        }
        self
    }

    #[inline]
    pub fn start_state(&self) -> u32 {
        self.start
    }
    #[inline]
    pub fn num_states(&self) -> usize {
        self.transitions.len()
    }
    #[inline]
    pub fn is_accepting(&self, state: u32) -> bool {
        state != DEAD_STATE && self.accepting.get(state as usize).copied().unwrap_or(false)
    }
    #[inline]
    pub fn step_byte(&self, state: u32, b: u8) -> Option<u32> {
        if state == DEAD_STATE {
            return None;
        }
        let nxt = self.transitions[state as usize][b as usize];
        (nxt != DEAD_STATE).then_some(nxt)
    }
    pub fn advance_bytes(&self, mut state: u32, bytes: &[u8]) -> Option<u32> {
        for &b in bytes {
            state = self.step_byte(state, b)?;
        }
        Some(state)
    }
    #[inline]
    pub fn transitions(&self) -> &[[u32; 256]] {
        &self.transitions
    }

    pub fn valid_token_bitmask(&self, state: u32, vocab: &VocabIndex) -> Vec<u64> {
        let mut words = vec![0u64; vocab.vocab_size().div_ceil(64)];
        if state == DEAD_STATE {
            return words;
        }
        if self.is_accepting(state) {
            let eos = vocab.eos_token_id() as usize;
            words[eos >> 6] |= 1u64 << (eos & 63);
        }
        self.walk_trie_node(state, &vocab.nodes()[0], vocab, &mut words);
        words
    }

    fn walk_trie_node(
        &self,
        mut st: u32,
        node: &CacheAlignedTrieNode,
        vocab: &VocabIndex,
        words: &mut [u64],
    ) {
        for &b in vocab.node_prefix(node) {
            let Some(nxt) = self.step_byte(st, b) else {
                return;
            };
            st = nxt;
        }
        for &tid in vocab.node_tokens(node) {
            let idx = tid as usize;
            words[idx >> 6] |= 1u64 << (idx & 63);
        }
        let (cbytes, ctargets) = vocab.node_children(node);
        for (&b, &cid) in cbytes.iter().zip(ctargets.iter()) {
            if let Some(nxt) = self.step_byte(st, b) {
                self.walk_trie_node(nxt, &vocab.nodes()[cid as usize], vocab, words);
            }
        }
    }
}
