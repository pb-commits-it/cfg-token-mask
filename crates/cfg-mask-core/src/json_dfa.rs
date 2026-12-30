//! DFA product operations (`intersect`, `difference`) and RFC 8259 JSON string transducer.

use crate::dfa::{ByteDfa, DEAD_STATE};
use crate::errors::CompileError;
use crate::utf8_dfa::RegexAst;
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

    /// Exact DFA intersection `L(self) ∩ L(other)` bounded by `lim.max_dfa_states`.
    pub fn intersect(&self, other: &ByteDfa, lim: CompileLimits) -> Result<ByteDfa, CompileError> {
        if self.start_state() == DEAD_STATE || other.start_state() == DEAD_STATE {
            return Ok(Self::from_raw_parts(
                vec![[DEAD_STATE; 256]],
                vec![false],
                DEAD_STATE,
            ));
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

    /// Exact DFA set difference `L(self) \ L(excluded)` bounded by `lim.max_dfa_states`.
    pub fn difference(
        &self,
        excluded: &ByteDfa,
        lim: CompileLimits,
    ) -> Result<ByteDfa, CompileError> {
        if self.start_state() == DEAD_STATE {
            return Ok(Self::from_raw_parts(
                vec![[DEAD_STATE; 256]],
                vec![false],
                DEAD_STATE,
            ));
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
}

/// Build a `ByteDfa` over JSON-quoted bytes `"..."` whose decoded content satisfies `pattern` and length bounds.
pub(crate) fn compile_constrained_json_string(
    pattern: Option<&str>,
    min_len: Option<u32>,
    max_len: Option<u32>,
    lim: CompileLimits,
) -> Result<ByteDfa, CompileError> {
    let mut decoded = match pattern {
        Some(pat) => ByteDfa::compile_json_pattern(pat, lim)?,
        None => ByteDfa::from_ast(
            &RegexAst::Repeat {
                sub: Box::new(RegexAst::Codepoints(vec![(0x00, 0x10FFFF)])),
                min: 0,
                max: None,
            },
            lim,
        )?,
    };
    if min_len.is_some() || max_len.is_some() {
        let len_ast = RegexAst::Repeat {
            sub: Box::new(RegexAst::Codepoints(vec![(0x00, 0x10FFFF)])),
            min: min_len.unwrap_or(0),
            max: max_len,
        };
        let len_dfa = ByteDfa::from_ast(&len_ast, lim)?;
        decoded = decoded.intersect(&len_dfa, lim)?;
    }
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
fn wrap_decoded_as_json_string(
    decoded: &ByteDfa,
    lim: CompileLimits,
) -> Result<ByteDfa, CompileError> {
    if decoded.start_state() == DEAD_STATE {
        return Ok(ByteDfa::from_raw_parts(
            vec![[DEAD_STATE; 256]],
            vec![false],
            DEAD_STATE,
        ));
    }
    let dec_n = decoded.num_states();
    // Layout: 0 = before '"', 1 = after closing '"' (accept), 2..2+dec_n = decoded states, then escape helpers
    let mut trans = vec![[DEAD_STATE; 256]; 2 + dec_n];
    let mut acc = vec![false; 2 + dec_n];
    acc[1] = true;
    trans[0][b'"' as usize] = 2 + decoded.start_state();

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
        if any_esc {
            if trans.len() >= lim.max_dfa_states as usize {
                return Err(CompileError::DfaStateLimitExceeded {
                    limit: lim.max_dfa_states,
                });
            }
            let esc_id = trans.len() as u32;
            trans.push(esc_row);
            acc.push(false);
            trans[u][b'\\' as usize] = esc_id;
        }
    }
    Ok(ByteDfa::from_raw_parts(trans, acc, 0))
}
