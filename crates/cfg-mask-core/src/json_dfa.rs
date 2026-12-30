//! DFA product operations (`intersect`, `difference`, `union_all`, `one_of_exact`) and RFC 8259 JSON string transducer.

use crate::dfa::{ByteDfa, DEAD_STATE};
use crate::errors::CompileError;
use crate::CompileLimits;
use std::collections::{HashMap, VecDeque};

impl ByteDfa {
    pub(crate) fn from_raw_parts(
        transitions: Vec<[u32; 256]>,
        accepting: Vec<bool>,
        start: u32,
    ) -> Self {
        Self::new_pruned(transitions, accepting, start)
    }

    pub(crate) fn empty() -> Self {
        Self::from_raw_parts(vec![[DEAD_STATE; 256]], vec![false], DEAD_STATE)
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.start_state() == DEAD_STATE
    }

    /// Build a deterministic `ByteDfa` matching exactly `bytes`.
    pub(crate) fn from_literal_bytes(
        bytes: &[u8],
        lim: CompileLimits,
    ) -> Result<ByteDfa, CompileError> {
        let needed = bytes.len().saturating_add(1);
        if needed > lim.max_dfa_states as usize {
            return Err(CompileError::DfaStateLimitExceeded {
                limit: lim.max_dfa_states,
            });
        }
        let mut trans = vec![[DEAD_STATE; 256]; needed];
        let mut acc = vec![false; needed];
        for (i, &b) in bytes.iter().enumerate() {
            trans[i][b as usize] = (i + 1) as u32;
        }
        acc[bytes.len()] = true;
        Ok(Self::from_raw_parts(trans, acc, 0))
    }

    /// Exact DFA intersection `L(self) ∩ L(other)` bounded by `lim.max_dfa_states`.
    pub fn intersect(&self, other: &ByteDfa, lim: CompileLimits) -> Result<ByteDfa, CompileError> {
        if self.start_state() == DEAD_STATE || other.start_state() == DEAD_STATE {
            return Ok(Self::empty());
        }
        let mut map: HashMap<(u32, u32), u32> = HashMap::new();
        let mut q: VecDeque<(u32, u32)> = VecDeque::new();
        let mut trans = vec![[DEAD_STATE; 256]];
        let s0 = (self.start_state(), other.start_state());
        let mut acc = vec![self.is_accepting(s0.0) && other.is_accepting(s0.1)];
        map.insert(s0, 0);
        q.push_back(s0);

        while let Some((a, b)) = q.pop_front() {
            let cur = map[&(a, b)] as usize;
            let (ra, rb) = (
                &self.transitions()[a as usize],
                &other.transitions()[b as usize],
            );
            for byte in 0..256usize {
                let (na, nb) = (ra[byte], rb[byte]);
                if na == DEAD_STATE || nb == DEAD_STATE {
                    continue;
                }
                let nid = if let Some(&id) = map.get(&(na, nb)) {
                    id
                } else {
                    if trans.len() >= lim.max_dfa_states as usize {
                        return Err(CompileError::DfaStateLimitExceeded {
                            limit: lim.max_dfa_states,
                        });
                    }
                    let id = trans.len() as u32;
                    map.insert((na, nb), id);
                    acc.push(self.is_accepting(na) && other.is_accepting(nb));
                    trans.push([DEAD_STATE; 256]);
                    q.push_back((na, nb));
                    id
                };
                trans[cur][byte] = nid;
            }
        }
        Ok(Self::from_raw_parts(trans, acc, 0))
    }

    /// Return `true` iff `L(self) ∩ L(other) = ∅`, short-circuiting on the first witness.
    pub(crate) fn is_disjoint(
        &self,
        other: &ByteDfa,
        lim: CompileLimits,
    ) -> Result<bool, CompileError> {
        if self.start_state() == DEAD_STATE || other.start_state() == DEAD_STATE {
            return Ok(true);
        }
        let s0 = (self.start_state(), other.start_state());
        if self.is_accepting(s0.0) && other.is_accepting(s0.1) {
            return Ok(false);
        }
        let mut seen: HashMap<(u32, u32), ()> = HashMap::new();
        let mut q: VecDeque<(u32, u32)> = VecDeque::new();
        seen.insert(s0, ());
        q.push_back(s0);

        while let Some((a, b)) = q.pop_front() {
            let (ra, rb) = (
                &self.transitions()[a as usize],
                &other.transitions()[b as usize],
            );
            for byte in 0..256usize {
                let (na, nb) = (ra[byte], rb[byte]);
                if na == DEAD_STATE || nb == DEAD_STATE {
                    continue;
                }
                if self.is_accepting(na) && other.is_accepting(nb) {
                    return Ok(false);
                }
                if !seen.contains_key(&(na, nb)) {
                    if seen.len() >= lim.max_dfa_states as usize {
                        return Err(CompileError::DfaStateLimitExceeded {
                            limit: lim.max_dfa_states,
                        });
                    }
                    seen.insert((na, nb), ());
                    q.push_back((na, nb));
                }
            }
        }
        Ok(true)
    }

    /// Exact DFA set difference `L(self) \ L(excluded)` bounded by `lim.max_dfa_states`.
    pub fn difference(
        &self,
        excluded: &ByteDfa,
        lim: CompileLimits,
    ) -> Result<ByteDfa, CompileError> {
        if self.start_state() == DEAD_STATE {
            return Ok(Self::empty());
        }
        let mut map: HashMap<(u32, u32), u32> = HashMap::new();
        let mut q: VecDeque<(u32, u32)> = VecDeque::new();
        let s0 = (self.start_state(), excluded.start_state());
        let mut trans = vec![[DEAD_STATE; 256]];
        let mut acc = vec![self.is_accepting(s0.0) && !excluded.is_accepting(s0.1)];
        map.insert(s0, 0);
        q.push_back(s0);

        while let Some((a, b)) = q.pop_front() {
            let cur = map[&(a, b)] as usize;
            let ra = &self.transitions()[a as usize];
            for (byte, &na) in ra.iter().enumerate() {
                if na == DEAD_STATE {
                    continue;
                }
                let nb = if b == DEAD_STATE {
                    DEAD_STATE
                } else {
                    excluded.transitions()[b as usize][byte]
                };
                let nid = if let Some(&id) = map.get(&(na, nb)) {
                    id
                } else {
                    if trans.len() >= lim.max_dfa_states as usize {
                        return Err(CompileError::DfaStateLimitExceeded {
                            limit: lim.max_dfa_states,
                        });
                    }
                    let id = trans.len() as u32;
                    map.insert((na, nb), id);
                    acc.push(self.is_accepting(na) && !excluded.is_accepting(nb));
                    trans.push([DEAD_STATE; 256]);
                    q.push_back((na, nb));
                    id
                };
                trans[cur][byte] = nid;
            }
        }
        Ok(Self::from_raw_parts(trans, acc, 0))
    }

    /// Exact DFA union `⋃_i L(dfas[i])` bounded by `lim.max_dfa_states`.
    pub fn union_all(dfas: &[&ByteDfa], lim: CompileLimits) -> Result<ByteDfa, CompileError> {
        product_multi_dfa(dfas, false, lim)
    }

    /// Exact DFA exclusive-or matching strings accepted by **exactly one** `dfas[i]`,
    /// bounded by `lim.max_dfa_states`.
    pub fn one_of_exact(dfas: &[&ByteDfa], lim: CompileLimits) -> Result<ByteDfa, CompileError> {
        product_multi_dfa(dfas, true, lim)
    }
}

fn product_multi_dfa(
    dfas: &[&ByteDfa],
    exactly_one: bool,
    lim: CompileLimits,
) -> Result<ByteDfa, CompileError> {
    let live: Vec<&ByteDfa> = dfas.iter().copied().filter(|d| !d.is_empty()).collect();
    if live.is_empty() {
        return Ok(ByteDfa::empty());
    }
    if live.len() == 1 {
        return Ok(live[0].clone());
    }

    let max_tuple_entries = (lim.max_dfa_states as usize)
        .saturating_mul(32)
        .min(2_097_152);
    if lim.max_dfa_states == 0 || live.len() > max_tuple_entries {
        return Err(CompileError::DfaStateLimitExceeded {
            limit: lim.max_dfa_states,
        });
    }

    let start_tuple: Vec<(u32, u32)> = live
        .iter()
        .enumerate()
        .map(|(i, d)| (i as u32, d.start_state()))
        .collect();
    let is_acc = |tuple: &[(u32, u32)]| -> bool {
        let mut hits = 0usize;
        for &(idx, st) in tuple {
            if live[idx as usize].is_accepting(st) {
                hits += 1;
                if !exactly_one {
                    return true;
                }
                if hits > 1 {
                    return false;
                }
            }
        }
        hits == 1
    };

    let mut total_entries = start_tuple.len();
    let mut map: HashMap<Vec<(u32, u32)>, u32> = HashMap::new();
    let mut q: VecDeque<Vec<(u32, u32)>> = VecDeque::new();
    let mut trans = vec![[DEAD_STATE; 256]];
    let mut acc = vec![is_acc(&start_tuple)];
    map.insert(start_tuple.clone(), 0);
    q.push_back(start_tuple);

    let mut next_buf: Vec<(u32, u32)> = Vec::with_capacity(live.len());
    while let Some(cur_tuple) = q.pop_front() {
        let cur_id = map[&cur_tuple] as usize;
        for byte in 0..256usize {
            next_buf.clear();
            for &(idx, st) in &cur_tuple {
                let nxt = live[idx as usize].transitions()[st as usize][byte];
                if nxt != DEAD_STATE {
                    next_buf.push((idx, nxt));
                }
            }
            if next_buf.is_empty() {
                continue;
            }
            let nid = if let Some(&id) = map.get(&next_buf) {
                id
            } else {
                total_entries = total_entries.saturating_add(next_buf.len());
                if trans.len() >= lim.max_dfa_states as usize || total_entries > max_tuple_entries {
                    return Err(CompileError::DfaStateLimitExceeded {
                        limit: lim.max_dfa_states,
                    });
                }
                let cloned = next_buf.clone();
                let id = trans.len() as u32;
                acc.push(is_acc(&cloned));
                trans.push([DEAD_STATE; 256]);
                map.insert(cloned.clone(), id);
                q.push_back(cloned);
                id
            };
            trans[cur_id][byte] = nid;
        }
    }
    Ok(ByteDfa::from_raw_parts(trans, acc, 0))
}

/// Wire one self-validating RFC 3629 UTF-8 Unicode scalar transition from `src` to `dst`
/// using 7 continuation helper states (rejecting overlongs, UTF-16 surrogates, and >U+10FFFF).
fn wire_rfc3629_scalar(trans: &mut Vec<[u32; 256]>, acc: &mut Vec<bool>, src: u32, dst: u32) {
    let c1 = trans.len() as u32;
    let c_e0 = c1 + 1;
    let c2 = c1 + 2;
    let c_ed = c1 + 3;
    let c_f0 = c1 + 4;
    let c3 = c1 + 5;
    let c_f4 = c1 + 6;
    trans.resize(trans.len() + 7, [DEAD_STATE; 256]);
    acc.resize(acc.len() + 7, false);

    // 1-byte ASCII: 0x00..=0x7F -> dst
    trans[src as usize][0x00..=0x7F].fill(dst);
    // 2-byte: 0xC2..=0xDF -> c1 -> 0x80..=0xBF -> dst
    trans[src as usize][0xC2..=0xDF].fill(c1);
    trans[c1 as usize][0x80..=0xBF].fill(dst);
    // 3-byte: E0 -> [A0..BF] -> c1; E1..EC, EE..EF -> [80..BF] -> c1; ED -> [80..9F] -> c1
    trans[src as usize][0xE0] = c_e0;
    trans[c_e0 as usize][0xA0..=0xBF].fill(c1);
    trans[src as usize][0xE1..=0xEC].fill(c2);
    trans[src as usize][0xEE..=0xEF].fill(c2);
    trans[c2 as usize][0x80..=0xBF].fill(c1);
    trans[src as usize][0xED] = c_ed;
    trans[c_ed as usize][0x80..=0x9F].fill(c1);
    // 4-byte: F0 -> [90..BF] -> c2; F1..F3 -> [80..BF] -> c2; F4 -> [80..8F] -> c2
    trans[src as usize][0xF0] = c_f0;
    trans[c_f0 as usize][0x90..=0xBF].fill(c2);
    trans[src as usize][0xF1..=0xF3].fill(c3);
    trans[c3 as usize][0x80..=0xBF].fill(c2);
    trans[src as usize][0xF4] = c_f4;
    trans[c_f4 as usize][0x80..=0x8F].fill(c2);
}

/// Direct `O(max_len)` self-validating RFC 3629 Unicode scalar-length DFA over decoded UTF-8 bytes.
pub(crate) fn compile_codepoint_length_dfa(
    min_len: u32,
    max_len: Option<u32>,
    lim: CompileLimits,
) -> Result<ByteDfa, CompileError> {
    if let Some(mx) = max_len {
        if mx < min_len {
            return Ok(ByteDfa::empty());
        }
    }
    let limit_k = max_len.unwrap_or(min_len) as usize;
    let est_states = limit_k.saturating_mul(8).saturating_add(10);
    if est_states > lim.max_dfa_states as usize {
        return Err(CompileError::DfaStateLimitExceeded {
            limit: lim.max_dfa_states,
        });
    }

    let boundaries = limit_k + 1;
    let mut trans = vec![[DEAD_STATE; 256]; boundaries];
    let mut acc = vec![false; boundaries];
    for (k, slot) in acc.iter_mut().enumerate().take(boundaries) {
        if k >= min_len as usize {
            *slot = true;
        }
    }
    for k in 0..limit_k {
        wire_rfc3629_scalar(&mut trans, &mut acc, k as u32, (k + 1) as u32);
    }
    if max_len.is_none() {
        wire_rfc3629_scalar(&mut trans, &mut acc, limit_k as u32, limit_k as u32);
    }
    Ok(ByteDfa::from_raw_parts(trans, acc, 0))
}

/// Compact `(limit_k + 1)`-state UTF-8 lead-byte counter for intersecting with an already
/// RFC 3629-validated decoded pattern DFA (`ByteDfa::compile_json_pattern`).
fn compile_utf8_lead_length_dfa(
    min_len: u32,
    max_len: Option<u32>,
    lim: CompileLimits,
) -> Result<ByteDfa, CompileError> {
    if let Some(mx) = max_len {
        if mx < min_len {
            return Ok(ByteDfa::empty());
        }
    }
    let limit_k = match max_len {
        Some(mx) => mx as usize,
        None => min_len.max(1) as usize,
    };
    if limit_k.saturating_add(2) > lim.max_dfa_states as usize {
        return Err(CompileError::DfaStateLimitExceeded {
            limit: lim.max_dfa_states,
        });
    }
    let n = limit_k + 1;
    let mut trans = vec![[DEAD_STATE; 256]; n];
    let mut acc = vec![false; n];
    for k in 0..n {
        if k >= min_len as usize {
            acc[k] = true;
        }
        // Continuation bytes stay in the same scalar position (valid only after at least one lead byte).
        if k > 0 {
            trans[k][0x80..=0xBF].fill(k as u32);
        }
        let next_lead = if k < limit_k {
            Some((k + 1) as u32)
        } else if max_len.is_none() {
            Some(limit_k as u32)
        } else {
            None
        };
        if let Some(dst) = next_lead {
            trans[k][0x00..=0x7F].fill(dst);
            trans[k][0xC2..=0xF4].fill(dst);
        }
    }
    Ok(ByteDfa::from_raw_parts(trans, acc, 0))
}

/// Build a `ByteDfa` over **decoded UTF-8 content bytes** matching `pattern` and length bounds.
/// Shared by `compile_constrained_json_string` and value-canonical `oneOf` string lowering.
pub(crate) fn compile_decoded_json_string_dfa(
    pattern: Option<&str>,
    min_len: Option<u32>,
    max_len: Option<u32>,
    lim: CompileLimits,
) -> Result<ByteDfa, CompileError> {
    if let (Some(mn), Some(mx)) = (min_len, max_len) {
        if mx < mn {
            return Ok(ByteDfa::empty());
        }
    }
    match pattern {
        Some(pat) => {
            let pat_dfa = ByteDfa::compile_json_pattern(pat, lim)?;
            if min_len.unwrap_or(0) == 0 && max_len.is_none() {
                return Ok(pat_dfa);
            }
            let lead_len = compile_utf8_lead_length_dfa(min_len.unwrap_or(0), max_len, lim)?;
            pat_dfa.intersect(&lead_len, lim)
        }
        None => compile_codepoint_length_dfa(min_len.unwrap_or(0), max_len, lim),
    }
}

/// Build a `ByteDfa` over JSON-quoted bytes `"..."` whose decoded content satisfies `pattern` and length bounds.
pub(crate) fn compile_constrained_json_string(
    pattern: Option<&str>,
    min_len: Option<u32>,
    max_len: Option<u32>,
    lim: CompileLimits,
) -> Result<ByteDfa, CompileError> {
    let decoded = compile_decoded_json_string_dfa(pattern, min_len, max_len, lim)?;
    wrap_decoded_as_json_string(&decoded, lim)
}

/// Build a deterministic `ByteDfa` matching every RFC 8259 JSON-quoted spelling of `key`
/// (unescaped UTF-8, `\"`/`\\`/`\/`/`\b`/`\f`/`\n`/`\r`/`\t`, `\uXXXX`, and UTF-16 surrogate pairs).
pub(crate) fn compile_exact_json_key_dfa(
    key: &str,
    lim: CompileLimits,
) -> Result<ByteDfa, CompileError> {
    fn push_state(
        trans: &mut Vec<[u32; 256]>,
        acc: &mut Vec<bool>,
        lim: u32,
    ) -> Result<u32, CompileError> {
        if trans.len() >= lim as usize {
            return Err(CompileError::DfaStateLimitExceeded { limit: lim });
        }
        let id = trans.len() as u32;
        trans.push([DEAD_STATE; 256]);
        acc.push(false);
        Ok(id)
    }
    fn set_hex_nibble(row: &mut [u32; 256], nib: u8, dst: u32) {
        if nib < 10 {
            row[(b'0' + nib) as usize] = dst;
        } else {
            row[(b'a' + nib - 10) as usize] = dst;
            row[(b'A' + nib - 10) as usize] = dst;
        }
    }
    fn wire_hex4(
        trans: &mut Vec<[u32; 256]>,
        acc: &mut Vec<bool>,
        lim: u32,
        from_u_state: u32,
        code16: u16,
        dst: u32,
    ) -> Result<(), CompileError> {
        let h1 = push_state(trans, acc, lim)?;
        let h2 = push_state(trans, acc, lim)?;
        let h3 = push_state(trans, acc, lim)?;
        set_hex_nibble(
            &mut trans[from_u_state as usize],
            ((code16 >> 12) & 0xF) as u8,
            h1,
        );
        set_hex_nibble(&mut trans[h1 as usize], ((code16 >> 8) & 0xF) as u8, h2);
        set_hex_nibble(&mut trans[h2 as usize], ((code16 >> 4) & 0xF) as u8, h3);
        set_hex_nibble(&mut trans[h3 as usize], (code16 & 0xF) as u8, dst);
        Ok(())
    }

    let chars: Vec<char> = key.chars().collect();
    let mut trans = Vec::new();
    let mut acc = Vec::new();
    let start = push_state(&mut trans, &mut acc, lim.max_dfa_states)?;
    let accept = push_state(&mut trans, &mut acc, lim.max_dfa_states)?;
    acc[accept as usize] = true;

    let mut chain = Vec::with_capacity(chars.len() + 1);
    for _ in 0..=chars.len() {
        chain.push(push_state(&mut trans, &mut acc, lim.max_dfa_states)?);
    }
    trans[start as usize][b'"' as usize] = chain[0];
    trans[chain[chars.len()] as usize][b'"' as usize] = accept;

    for (idx, &ch) in chars.iter().enumerate() {
        let cur = chain[idx];
        let nxt = chain[idx + 1];
        let cp = ch as u32;

        // 1. Unescaped UTF-8 sequence (valid for scalars >= 0x20 except '"' and '\\')
        if cp >= 0x20 && ch != '"' && ch != '\\' {
            let mut ubuf = [0u8; 4];
            let ubytes = ch.encode_utf8(&mut ubuf).as_bytes();
            let mut ucur = cur;
            for (bi, &b) in ubytes.iter().enumerate() {
                let udst = if bi + 1 == ubytes.len() {
                    nxt
                } else {
                    push_state(&mut trans, &mut acc, lim.max_dfa_states)?
                };
                trans[ucur as usize][b as usize] = udst;
                ucur = udst;
            }
        }

        // 2. Escape sequence starting with '\\'
        let esc_st = push_state(&mut trans, &mut acc, lim.max_dfa_states)?;
        trans[cur as usize][b'\\' as usize] = esc_st;
        let short_esc = match ch {
            '"' => Some(b'"'),
            '\\' => Some(b'\\'),
            '/' => Some(b'/'),
            '\x08' => Some(b'b'),
            '\x0C' => Some(b'f'),
            '\n' => Some(b'n'),
            '\r' => Some(b'r'),
            '\t' => Some(b't'),
            _ => None,
        };
        if let Some(ec) = short_esc {
            trans[esc_st as usize][ec as usize] = nxt;
        }
        let u_st = push_state(&mut trans, &mut acc, lim.max_dfa_states)?;
        trans[esc_st as usize][b'u' as usize] = u_st;
        if cp <= 0xFFFF {
            wire_hex4(
                &mut trans,
                &mut acc,
                lim.max_dfa_states,
                u_st,
                cp as u16,
                nxt,
            )?;
        } else {
            let off = cp - 0x10000;
            let hi = (0xD800 + (off >> 10)) as u16;
            let lo = (0xDC00 + (off & 0x3FF)) as u16;
            let mid_bs = push_state(&mut trans, &mut acc, lim.max_dfa_states)?;
            let mid_u = push_state(&mut trans, &mut acc, lim.max_dfa_states)?;
            trans[mid_bs as usize][b'\\' as usize] = mid_u;
            wire_hex4(&mut trans, &mut acc, lim.max_dfa_states, u_st, hi, mid_bs)?;
            wire_hex4(&mut trans, &mut acc, lim.max_dfa_states, mid_u, lo, nxt)?;
        }
    }
    Ok(ByteDfa::from_raw_parts(trans, acc, start))
}

/// Transduce a decoded-UTF-8 `ByteDfa` into an RFC 8259 quoted JSON string `ByteDfa`.
/// Emits unescaped UTF-8 (`>= 0x20` except `"` and `\`), short escapes (`\"`, `\\`, `\/`,
/// `\b`, `\f`, `\n`, `\r`, `\t`), and `\u00XX` escapes for control characters `U+0000..=U+001F`
/// so every Unicode scalar remains representable.
pub(crate) fn wrap_decoded_as_json_string(
    decoded: &ByteDfa,
    lim: CompileLimits,
) -> Result<ByteDfa, CompileError> {
    fn alloc_state(
        trans: &mut Vec<[u32; 256]>,
        acc: &mut Vec<bool>,
        lim: u32,
    ) -> Result<u32, CompileError> {
        if trans.len() >= lim as usize {
            return Err(CompileError::DfaStateLimitExceeded { limit: lim });
        }
        let id = trans.len() as u32;
        trans.push([DEAD_STATE; 256]);
        acc.push(false);
        Ok(id)
    }

    fn set_hex_nibble(row: &mut [u32; 256], nib: u8, dst: u32) {
        if nib < 10 {
            row[(b'0' + nib) as usize] = dst;
        } else {
            row[(b'a' + nib - 10) as usize] = dst;
            row[(b'A' + nib - 10) as usize] = dst;
        }
    }

    if decoded.start_state() == DEAD_STATE {
        return Ok(ByteDfa::empty());
    }
    let dec_n = decoded.num_states();
    if dec_n.saturating_add(2) > lim.max_dfa_states as usize {
        return Err(CompileError::DfaStateLimitExceeded {
            limit: lim.max_dfa_states,
        });
    }
    // Layout: 0 = before '"', 1 = after closing '"' (accept), 2..2+dec_n = decoded states, then escape helpers
    let mut trans = vec![[DEAD_STATE; 256]; 2 + dec_n];
    let mut acc = vec![false; 2 + dec_n];
    acc[1] = true;
    trans[0][b'"' as usize] = 2 + decoded.start_state();

    // Share \u00XX escape helper subgraphs across decoded states with identical control-byte targets.
    let mut ctrl_u_memo: HashMap<[u32; 32], u32> = HashMap::new();

    for s in 0..dec_n {
        let u = 2 + s;
        if decoded.is_accepting(s as u32) {
            trans[u][b'"' as usize] = 1;
        }
        // Unescaped bytes: valid JSON string bytes >= 0x20 excluding '"' (0x22) and '\' (0x5C)
        for b in 0x20u8..=0xF4 {
            if b == b'"' || b == b'\\' {
                continue;
            }
            let dst = decoded.transitions()[s][b as usize];
            if dst != DEAD_STATE {
                trans[u][b as usize] = 2 + dst;
            }
        }
        // Escaped sequences starting with '\'
        let mut esc_row = [DEAD_STATE; 256];
        let mut any_esc = false;
        for &(esc_ch, raw_b) in &[
            (b'"', b'"'),
            (b'\\', b'\\'),
            (b'/', b'/'),
            (b'b', 0x08),
            (b'f', 0x0C),
            (b'n', b'\n'),
            (b'r', b'\r'),
            (b't', b'\t'),
        ] {
            let dst = decoded.transitions()[s][raw_b as usize];
            if dst != DEAD_STATE {
                esc_row[esc_ch as usize] = 2 + dst;
                any_esc = true;
            }
        }
        // Control characters U+0000..=U+001F via \u00XX
        let mut ctrl_targets = [DEAD_STATE; 32];
        let mut any_ctrl = false;
        for (c, slot) in ctrl_targets.iter_mut().enumerate() {
            let dst = decoded.transitions()[s][c];
            if dst != DEAD_STATE {
                *slot = 2 + dst;
                any_ctrl = true;
            }
        }
        if any_ctrl {
            let u_st = if let Some(&cached) = ctrl_u_memo.get(&ctrl_targets) {
                cached
            } else {
                let u_st = alloc_state(&mut trans, &mut acc, lim.max_dfa_states)?;
                let z1 = alloc_state(&mut trans, &mut acc, lim.max_dfa_states)?;
                let z2 = alloc_state(&mut trans, &mut acc, lim.max_dfa_states)?;
                trans[u_st as usize][b'0' as usize] = z1;
                trans[z1 as usize][b'0' as usize] = z2;

                let has_lo = ctrl_targets[0..16].iter().any(|&d| d != DEAD_STATE);
                let has_hi = ctrl_targets[16..32].iter().any(|&d| d != DEAD_STATE);
                if has_lo && has_hi && ctrl_targets[0..16] == ctrl_targets[16..32] {
                    let shared = alloc_state(&mut trans, &mut acc, lim.max_dfa_states)?;
                    trans[z2 as usize][b'0' as usize] = shared;
                    trans[z2 as usize][b'1' as usize] = shared;
                    for (nib, &dst) in ctrl_targets[0..16].iter().enumerate() {
                        if dst != DEAD_STATE {
                            set_hex_nibble(&mut trans[shared as usize], nib as u8, dst);
                        }
                    }
                } else {
                    if has_lo {
                        let lo_st = alloc_state(&mut trans, &mut acc, lim.max_dfa_states)?;
                        trans[z2 as usize][b'0' as usize] = lo_st;
                        for (nib, &dst) in ctrl_targets[0..16].iter().enumerate() {
                            if dst != DEAD_STATE {
                                set_hex_nibble(&mut trans[lo_st as usize], nib as u8, dst);
                            }
                        }
                    }
                    if has_hi {
                        let hi_st = alloc_state(&mut trans, &mut acc, lim.max_dfa_states)?;
                        trans[z2 as usize][b'1' as usize] = hi_st;
                        for (nib, &dst) in ctrl_targets[16..32].iter().enumerate() {
                            if dst != DEAD_STATE {
                                set_hex_nibble(&mut trans[hi_st as usize], nib as u8, dst);
                            }
                        }
                    }
                }
                ctrl_u_memo.insert(ctrl_targets, u_st);
                u_st
            };
            esc_row[b'u' as usize] = u_st;
            any_esc = true;
        }
        if any_esc {
            let esc_id = alloc_state(&mut trans, &mut acc, lim.max_dfa_states)?;
            trans[esc_id as usize] = esc_row;
            trans[u][b'\\' as usize] = esc_id;
        }
    }
    Ok(ByteDfa::from_raw_parts(trans, acc, 0))
}
