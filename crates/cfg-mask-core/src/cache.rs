//! `CTMK\x01` binary artifact serializer and untrusted validator (64B-aligned `[u64]` bitsets + CRC-32C).

use crate::cfgm::{crc32c_update, DEFAULT_MAX_CFGM_DECODED_BYTES, MAX_ARTIFACT_VOCAB_SIZE};
use crate::errors::CacheError;
use crate::pda::{compute_pda_fingerprint, CompiledGrammar};
use crate::pda_compile::{CompiledStateMeta, PopSuffixGroup};
use crate::pda_graph::PdaState;
use crate::pda_step::{eager_pop_close, PdaConfig, PersistentStack};
use crate::pda_validate::{verify_pda_invariants, MAX_CACHE_STATES, MAX_HARD_STACK_DEPTH};
use crate::trie::MAX_TOKEN_BYTES;
use crate::CompileLimits;
use sha2::{Digest, Sha256};
use std::sync::Arc;

const HEADER_ALIGNED_LEN: usize = 128; // 88B prefix + 40B zero pad -> 64B-aligned bitset array

fn compute_cache_crc(buf: &[u8]) -> u32 {
    let mut crc = !0u32;
    crc = crc32c_update(crc, &buf[0..84]);
    crc = crc32c_update(crc, &buf[88..]);
    !crc
}

pub(crate) fn serialize_cache(g: &CompiledGrammar) -> Vec<u8> {
    serialize_cache_checked(g, DEFAULT_MAX_CFGM_DECODED_BYTES).expect(
        "CTMK dense bitset serialization exceeds DEFAULT_MAX_CFGM_DECODED_BYTES; use try_to_cache_bytes or to_cfgm_bytes",
    )
}

pub(crate) fn serialize_cache_checked(
    g: &CompiledGrammar,
    max_bytes: usize,
) -> Result<Vec<u8>, CacheError> {
    let dense_words = g
        .states
        .len()
        .checked_mul(g.bitset_stride_u64)
        .ok_or(CacheError::CorruptPayload("CTMK bitset words overflow"))?;
    let dense_bytes = dense_words
        .checked_mul(8)
        .ok_or(CacheError::CorruptPayload("CTMK bitset byte overflow"))?;
    let min_required = HEADER_ALIGNED_LEN
        .checked_add(dense_bytes)
        .and_then(|v| v.checked_add(g.token_data.len()))
        .ok_or(CacheError::CorruptPayload("CTMK size overflow"))?;
    if min_required > max_bytes {
        return Err(CacheError::DecodedSizeLimitExceeded {
            required: min_required,
            limit: max_bytes,
        });
    }

    let mut out = Vec::with_capacity(min_required.saturating_add(1024));
    out.extend_from_slice(b"CTMK");
    out.push(1u8); // version
    out.push(0u8); // little-endian
    out.extend_from_slice(&0u16.to_le_bytes()); // reserved
    out.extend_from_slice(&g.vocab_sha256);
    out.extend_from_slice(&g.grammar_sha256);
    out.extend_from_slice(&(g.vocab_size as u32).to_le_bytes());
    out.extend_from_slice(&(g.states.len() as u32).to_le_bytes());
    out.extend_from_slice(&(g.bitset_stride_u64 as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // crc32c placeholder at 84..88
    out.resize(HEADER_ALIGNED_LEN, 0u8);

    let stride = g.bitset_stride_u64;
    for &row_id in &g.state_bitset_row {
        let r = row_id as usize;
        for &w in &g.bitsets[r * stride..(r + 1) * stride] {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    while out.len() % 64 != 0 {
        out.push(0u8);
    }

    put_u32(&mut out, g.eos_token_id);
    put_u32(&mut out, g.root_entry);
    put_u32(&mut out, g.limits.max_dfa_states);
    put_u16(&mut out, g.limits.max_stack_depth);
    put_u64(&mut out, g.limits.max_schema_bytes as u64);

    for (st, meta) in g.states.iter().zip(g.metas.iter()) {
        out.push(u8::from(st.can_pop));
        put_u16(&mut out, st.min_stack_need);
        put_u16(&mut out, meta.fast_safe_depth);
        put_u32(&mut out, st.byte_edges.len() as u32);
        for &(lo, hi, dst) in &st.byte_edges {
            out.push(lo);
            out.push(hi);
            put_u32(&mut out, dst);
        }
        put_u32(&mut out, st.calls.len() as u32);
        for &(ce, ret) in &st.calls {
            put_u32(&mut out, ce);
            put_u32(&mut out, ret);
        }
        put_u32(&mut out, meta.push_bounds.len() as u32);
        for &(tid, ex) in &meta.push_bounds {
            put_u32(&mut out, tid);
            put_u16(&mut out, ex);
        }
        put_u32(&mut out, meta.pop_groups.len() as u32);
        for grp in &meta.pop_groups {
            put_u16(&mut out, grp.internal_extra);
            put_u32(&mut out, grp.suffix.len() as u32);
            out.extend_from_slice(&grp.suffix);
            put_u32(&mut out, grp.token_ids.len() as u32);
            for &tid in &grp.token_ids {
                put_u32(&mut out, tid);
            }
        }
    }
    put_u32(&mut out, g.token_offsets.len() as u32);
    for &off in &g.token_offsets {
        put_u32(&mut out, off);
    }
    put_u32(&mut out, g.token_data.len() as u32);
    out.extend_from_slice(&g.token_data);

    let crc = compute_cache_crc(&out);
    out[84..88].copy_from_slice(&crc.to_le_bytes());
    if out.len() > max_bytes {
        return Err(CacheError::DecodedSizeLimitExceeded {
            required: out.len(),
            limit: max_bytes,
        });
    }
    Ok(out)
}

pub(crate) fn deserialize_cache(
    bytes: &[u8],
    expected_vocab_sha: [u8; 32],
) -> Result<CompiledGrammar, CacheError> {
    if bytes.len() < HEADER_ALIGNED_LEN {
        return Err(CacheError::Truncated);
    }
    if &bytes[0..4] != b"CTMK" {
        return Err(CacheError::BadMagic);
    }
    if bytes[4] != 1 {
        return Err(CacheError::UnsupportedVersion(u16::from(bytes[4])));
    }
    if bytes[5] != 0 {
        return Err(CacheError::EndianMismatch(bytes[5]));
    }
    if bytes[6..8] != [0, 0] || bytes[88..HEADER_ALIGNED_LEN].iter().any(|&b| b != 0) {
        return Err(CacheError::CorruptPayload("non-zero header padding"));
    }
    let mut vocab_sha256 = [0u8; 32];
    vocab_sha256.copy_from_slice(&bytes[8..40]);
    if vocab_sha256 != expected_vocab_sha {
        return Err(CacheError::VocabMismatch);
    }

    let stored_crc = u32::from_le_bytes(bytes[84..88].try_into().unwrap());
    if compute_cache_crc(bytes) != stored_crc {
        return Err(CacheError::ChecksumMismatch);
    }

    let mut grammar_sha256 = [0u8; 32];
    grammar_sha256.copy_from_slice(&bytes[40..72]);
    let vocab_size = u32::from_le_bytes(bytes[72..76].try_into().unwrap()) as usize;
    let num_states = u32::from_le_bytes(bytes[76..80].try_into().unwrap()) as usize;
    let stride = u32::from_le_bytes(bytes[80..84].try_into().unwrap()) as usize;
    if vocab_size == 0
        || vocab_size > MAX_ARTIFACT_VOCAB_SIZE
        || stride != vocab_size.div_ceil(64)
        || num_states == 0
        || num_states > MAX_CACHE_STATES
    {
        return Err(CacheError::CorruptPayload("invalid dimensions"));
    }

    let words_len = num_states
        .checked_mul(stride)
        .ok_or(CacheError::CorruptPayload("bitset overflow"))?;
    let bitset_bytes = words_len
        .checked_mul(8)
        .ok_or(CacheError::CorruptPayload("bitset byte overflow"))?;
    let padded_bitset = bitset_bytes
        .div_ceil(64)
        .checked_mul(64)
        .ok_or(CacheError::CorruptPayload("align overflow"))?;
    let after_bitsets = HEADER_ALIGNED_LEN
        .checked_add(padded_bitset)
        .ok_or(CacheError::CorruptPayload("offset overflow"))?;
    if bytes.len() < after_bitsets {
        return Err(CacheError::Truncated);
    }

    let mut bitsets = Vec::with_capacity(words_len);
    let tail_rem = vocab_size & 63;
    let tail_mask = if tail_rem == 0 {
        u64::MAX
    } else {
        (1u64 << tail_rem) - 1
    };
    for st in 0..num_states {
        for w in 0..stride {
            let off = HEADER_ALIGNED_LEN + (st * stride + w) * 8;
            let val = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
            if w + 1 == stride && (val & !tail_mask) != 0 {
                return Err(CacheError::CorruptPayload(
                    "trailing bitmask bits set past vocab_size",
                ));
            }
            bitsets.push(val);
        }
    }

    let mut r = Reader {
        b: bytes,
        p: after_bitsets,
    };
    let eos_token_id = r.u32()?;
    let root_entry = r.u32()?;
    if eos_token_id as usize >= vocab_size || root_entry as usize >= num_states {
        return Err(CacheError::CorruptPayload(
            "eos or root_entry out of bounds",
        ));
    }
    let limits = CompileLimits {
        max_dfa_states: r.u32()?,
        max_stack_depth: r.u16()?,
        max_schema_bytes: usize::try_from(r.u64()?)
            .map_err(|_| CacheError::CorruptPayload("schema_bytes overflow"))?,
    };
    if limits.max_stack_depth == 0
        || limits.max_stack_depth > MAX_HARD_STACK_DEPTH
        || limits.max_dfa_states == 0
        || limits.max_dfa_states as usize > MAX_CACHE_STATES
        || num_states > limits.max_dfa_states as usize
    {
        return Err(CacheError::CorruptPayload(
            "limits or state count out of range",
        ));
    }
    if num_states > r.remaining() / 21 {
        return Err(CacheError::Truncated);
    }

    let mut states = Vec::with_capacity(num_states);
    let mut metas = Vec::with_capacity(num_states);
    for _ in 0..num_states {
        let can_pop = match r.u8()? {
            0 => false,
            1 => true,
            _ => return Err(CacheError::CorruptPayload("bad bool")),
        };
        let min_stack_need = r.u16()?;
        let fast_safe_depth = r.u16()?;
        if fast_safe_depth > limits.max_stack_depth {
            return Err(CacheError::CorruptPayload("fast_safe_depth exceeds limit"));
        }
        let be_n = r.u32()? as usize;
        if be_n > 256 || be_n > r.remaining() / 6 {
            return Err(CacheError::CorruptPayload("too many byte edges"));
        }
        let mut byte_edges = Vec::with_capacity(be_n);
        for _ in 0..be_n {
            let (lo, hi, dst) = (r.u8()?, r.u8()?, r.u32()?);
            if lo > hi || dst as usize >= num_states {
                return Err(CacheError::CorruptPayload("bad byte edge"));
            }
            byte_edges.push((lo, hi, dst));
        }
        let call_n = r.u32()? as usize;
        if call_n > num_states.saturating_mul(4) || call_n > r.remaining() / 8 {
            return Err(CacheError::CorruptPayload("too many calls"));
        }
        let mut calls = Vec::with_capacity(call_n);
        for _ in 0..call_n {
            let (ce, ret) = (r.u32()?, r.u32()?);
            if ce as usize >= num_states || ret as usize >= num_states {
                return Err(CacheError::CorruptPayload("bad call"));
            }
            calls.push((ce, ret));
        }
        let pb_n = r.u32()? as usize;
        if pb_n > vocab_size || pb_n > r.remaining() / 6 {
            return Err(CacheError::CorruptPayload("too many push_bounds"));
        }
        let mut push_bounds = Vec::with_capacity(pb_n);
        for _ in 0..pb_n {
            let (tid, ex) = (r.u32()?, r.u16()?);
            if tid as usize >= vocab_size {
                return Err(CacheError::CorruptPayload("bad push_bound tid"));
            }
            push_bounds.push((tid, ex));
        }
        let pg_n = r.u32()? as usize;
        if pg_n > vocab_size || pg_n > r.remaining() / 10 {
            return Err(CacheError::CorruptPayload("too many pop_groups"));
        }
        let mut pop_groups = Vec::with_capacity(pg_n);
        for _ in 0..pg_n {
            let internal_extra = r.u16()?;
            let slen = r.u32()? as usize;
            let suffix = r.slice(slen)?.to_vec();
            let tn = r.u32()? as usize;
            if tn > vocab_size || tn > r.remaining() / 4 {
                return Err(CacheError::CorruptPayload("bad pop_group len"));
            }
            let mut token_ids = Vec::with_capacity(tn);
            for _ in 0..tn {
                let tid = r.u32()?;
                if tid as usize >= vocab_size {
                    return Err(CacheError::CorruptPayload("bad pop_group tid"));
                }
                token_ids.push(tid);
            }
            pop_groups.push(PopSuffixGroup {
                suffix,
                internal_extra,
                token_ids,
            });
        }
        states.push(PdaState {
            byte_edges,
            calls,
            can_pop,
            min_stack_need,
        });
        metas.push(CompiledStateMeta {
            fast_safe_depth,
            push_bounds,
            pop_groups,
        });
    }
    let off_n = r.u32()? as usize;
    if off_n != vocab_size + 1 || off_n > r.remaining() / 4 {
        return Err(CacheError::CorruptPayload("bad token_offsets len"));
    }
    let mut token_offsets = Vec::with_capacity(off_n);
    for _ in 0..off_n {
        token_offsets.push(r.u32()?);
    }
    let data_len = r.u32()? as usize;
    let token_data = r.slice(data_len)?.to_vec();
    if r.p != bytes.len()
        || token_offsets.first() != Some(&0)
        || token_offsets.last() != Some(&(data_len as u32))
        || token_offsets.windows(2).any(|w| w[0] > w[1])
    {
        return Err(CacheError::CorruptPayload("corrupt token table"));
    }
    let mut v_hasher = Sha256::new();
    v_hasher.update((vocab_size as u64).to_le_bytes());
    v_hasher.update(eos_token_id.to_le_bytes());
    for pair in token_offsets.windows(2) {
        let (s, e) = (pair[0] as usize, pair[1] as usize);
        let tok_slice = &token_data[s..e];
        if tok_slice.len() > MAX_TOKEN_BYTES {
            return Err(CacheError::CorruptPayload(
                "embedded token exceeds MAX_TOKEN_BYTES",
            ));
        }
        v_hasher.update((tok_slice.len() as u32).to_le_bytes());
        v_hasher.update(tok_slice);
    }
    let derived_vocab_sha: [u8; 32] = v_hasher.finalize().into();
    if derived_vocab_sha != expected_vocab_sha {
        return Err(CacheError::VocabMismatch);
    }
    verify_pda_invariants(&states, root_entry, limits).map_err(CacheError::CorruptPayload)?;
    let mut init_cfgs = Vec::with_capacity(4);
    let mut init_overflow = false;
    eager_pop_close(
        &states,
        PdaConfig {
            state: root_entry,
            stack: PersistentStack::empty(),
        },
        limits.max_stack_depth as usize,
        &mut init_cfgs,
        &mut init_overflow,
    );
    if init_overflow {
        return Err(CacheError::CorruptPayload(
            "initial config ambiguity overflow",
        ));
    }
    let pda_fingerprint = compute_pda_fingerprint(
        &vocab_sha256,
        &grammar_sha256,
        vocab_size,
        eos_token_id,
        root_entry,
        limits,
        &states,
    );
    let state_bitset_row: Vec<u32> = (0..num_states as u32).collect();
    Ok(CompiledGrammar {
        vocab_sha256,
        grammar_sha256,
        pda_fingerprint,
        vocab_size,
        eos_token_id,
        bitset_stride_u64: stride,
        limits,
        root_entry,
        states,
        metas,
        state_bitset_row,
        bitsets,
        token_offsets,
        token_data,
        init_configs: Arc::from(init_cfgs),
    })
}

fn put_u16(o: &mut Vec<u8>, v: u16) {
    o.extend_from_slice(&v.to_le_bytes());
}
fn put_u32(o: &mut Vec<u8>, v: u32) {
    o.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(o: &mut Vec<u8>, v: u64) {
    o.extend_from_slice(&v.to_le_bytes());
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}
impl<'a> Reader<'a> {
    fn remaining(&self) -> usize {
        self.b.len().saturating_sub(self.p)
    }
    fn slice(&mut self, n: usize) -> Result<&'a [u8], CacheError> {
        let end = self.p.checked_add(n).ok_or(CacheError::Truncated)?;
        let s = self.b.get(self.p..end).ok_or(CacheError::Truncated)?;
        self.p = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, CacheError> {
        Ok(self.slice(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, CacheError> {
        Ok(u16::from_le_bytes(self.slice(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, CacheError> {
        Ok(u32::from_le_bytes(self.slice(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, CacheError> {
        Ok(u64::from_le_bytes(self.slice(8)?.try_into().unwrap()))
    }
}
