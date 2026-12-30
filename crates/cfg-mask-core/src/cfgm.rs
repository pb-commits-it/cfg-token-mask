//! Deterministic `.cfgm` v1 precompiled mask-index artifact serializer and untrusted validator.
//!
//! Features:
//! - 128-byte header + 64-byte section directory (`TRIE`, `BITS`, `PDAS`, `INIT`)
//! - Shared pure-Rust slicing-by-8 Castagnoli CRC-32C (`0x82F6_3B78`)
//! - Deduplicated sparse/dense/all-zero/all-ones bitset rows
//! - Packed 24-byte/node vocabulary radix trie tables (zero `TrieBuilder` rebuild on cold start)
//! - Strict pre-allocation decoded-size anti-DoS budget (`DEFAULT_MAX_CFGM_DECODED_BYTES = 256 MiB`)

use crate::errors::CacheError;
use crate::pda::{compute_pda_fingerprint, CompiledGrammar};
use crate::pda_compile::{CompiledStateMeta, PopSuffixGroup};
use crate::pda_graph::PdaState;
use crate::pda_step::{eager_pop_close, PdaConfig, PersistentStack, MAX_ACTIVE_CONFIGS, ROOT_DONE};
use crate::pda_validate::{verify_pda_invariants, MAX_CACHE_STATES, MAX_HARD_STACK_DEPTH};
use crate::trie::{CacheAlignedTrieNode, Utf8Carry, VocabIndex, MAX_TOKEN_BYTES};
use crate::CompileLimits;
use std::mem::size_of;
use std::sync::Arc;

/// Default maximum decoded in-memory byte footprint permitted when loading a `.cfgm` artifact (`256 MiB`).
pub const DEFAULT_MAX_CFGM_DECODED_BYTES: usize = 256 * 1024 * 1024;

/// Maximum supported vocabulary size for `.cfgm` / `.ctmk` artifacts.
pub(crate) const MAX_ARTIFACT_VOCAB_SIZE: usize = 2_000_000;

const CFGM_HEADER_LEN: usize = 128;
const CFGM_DIR_LEN: usize = 64;
const CFGM_PREFIX_LEN: usize = CFGM_HEADER_LEN + CFGM_DIR_LEN; // 192 (64-byte aligned)

const FLAG_SPARSE_DEDUP_BITSETS: u16 = 0x0001;
const FLAG_INCLUDES_VOCAB_TRIE: u16 = 0x0002;
const KNOWN_FLAGS_MASK: u16 = FLAG_SPARSE_DEDUP_BITSETS | FLAG_INCLUDES_VOCAB_TRIE;

const ROW_TAG_ALL_ZERO: u8 = 0;
const ROW_TAG_ALL_ONES: u8 = 1;
const ROW_TAG_SPARSE: u8 = 2;
const ROW_TAG_DENSE: u8 = 3;

const PACKED_TRIE_NODE_BYTES: usize = 24;

/// Slicing-by-8 Castagnoli CRC-32C lookup tables (polynomial `0x82F6_3B78`, `#![forbid(unsafe_code)]`).
const CRC32C_TABLES: [[u32; 256]; 8] = {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            let mask = 0u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0x82F6_3B78 & mask);
            bit += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }
    let mut k = 1usize;
    while k < 8 {
        let mut j = 0usize;
        while j < 256 {
            let prev = tables[k - 1][j];
            tables[k][j] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            j += 1;
        }
        k += 1;
    }
    tables
};

/// Update a running inverted Castagnoli CRC-32C state via slicing-by-8.
#[inline]
pub(crate) fn crc32c_update(mut crc: u32, data: &[u8]) -> u32 {
    let chunks = data.chunks_exact(8);
    let rem = chunks.remainder();
    for c in chunks {
        let lo = crc ^ u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        let hi = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
        crc = CRC32C_TABLES[7][(lo & 0xFF) as usize]
            ^ CRC32C_TABLES[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC32C_TABLES[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC32C_TABLES[4][(lo >> 24) as usize]
            ^ CRC32C_TABLES[3][(hi & 0xFF) as usize]
            ^ CRC32C_TABLES[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC32C_TABLES[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC32C_TABLES[0][(hi >> 24) as usize];
    }
    for &b in rem {
        crc = (crc >> 8) ^ CRC32C_TABLES[0][((crc as u8) ^ b) as usize];
    }
    crc
}

/// Compute Castagnoli CRC-32C over `data`.
#[inline]
pub(crate) fn crc32c(data: &[u8]) -> u32 {
    !crc32c_update(!0u32, data)
}

/// Standalone precompiled artifact combining a validated `VocabIndex` and `CompiledGrammar`.
#[derive(Clone, Debug)]
pub struct CompiledArtifact {
    pub vocab: VocabIndex,
    pub grammar: CompiledGrammar,
}

impl CompiledArtifact {
    /// Load both `VocabIndex` and `CompiledGrammar` from a standalone `.cfgm` v1 artifact
    /// using `DEFAULT_MAX_CFGM_DECODED_BYTES` (`256 MiB`).
    pub fn from_cfgm_bytes(
        bytes: &[u8],
        expected_vocab_sha: Option<[u8; 32]>,
        expected_grammar_sha: Option<[u8; 32]>,
    ) -> Result<Self, CacheError> {
        Self::from_cfgm_bytes_with_budget(
            bytes,
            expected_vocab_sha,
            expected_grammar_sha,
            DEFAULT_MAX_CFGM_DECODED_BYTES,
        )
    }

    /// Load both `VocabIndex` and `CompiledGrammar` from a `.cfgm` v1 artifact enforcing
    /// a caller-specified `max_decoded_bytes` pre-allocation ceiling.
    pub fn from_cfgm_bytes_with_budget(
        bytes: &[u8],
        expected_vocab_sha: Option<[u8; 32]>,
        expected_grammar_sha: Option<[u8; 32]>,
        max_decoded_bytes: usize,
    ) -> Result<Self, CacheError> {
        deserialize_cfgm_with_budget(
            bytes,
            expected_vocab_sha,
            expected_grammar_sha,
            max_decoded_bytes,
        )
    }
}

fn align64(n: usize) -> Result<usize, CacheError> {
    n.checked_add(63)
        .map(|v| v & !63)
        .ok_or(CacheError::CorruptPayload("alignment overflow"))
}

fn put_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn tail_mask_for(vocab_size: usize) -> u64 {
    let rem = vocab_size & 63;
    if rem == 0 {
        u64::MAX
    } else {
        (1u64 << rem) - 1
    }
}

/// Estimate the exact decoded RAM footprint (for budget checking during both serialize & load).
fn estimate_grammar_decoded_bytes(
    num_states: usize,
    unique_rows: usize,
    stride: usize,
    pdas_wire_len: usize,
    init_wire_len: usize,
    trie_decoded: usize,
    token_table_decoded: usize,
) -> Result<usize, CacheError> {
    let bits_words = unique_rows
        .checked_mul(stride)
        .and_then(|w| w.checked_mul(8))
        .ok_or(CacheError::CorruptPayload("bitset decoded size overflow"))?;
    let row_map = num_states
        .checked_mul(4)
        .ok_or(CacheError::CorruptPayload("row map decoded size overflow"))?;
    let pda_structs = num_states
        .checked_mul(size_of::<PdaState>() + size_of::<CompiledStateMeta>())
        .and_then(|v| v.checked_add(pdas_wire_len))
        .ok_or(CacheError::CorruptPayload("PDA decoded size overflow"))?;
    bits_words
        .checked_add(row_map)
        .and_then(|v| v.checked_add(pda_structs))
        .and_then(|v| v.checked_add(init_wire_len))
        .and_then(|v| v.checked_add(trie_decoded))
        .and_then(|v| v.checked_add(token_table_decoded))
        .ok_or(CacheError::CorruptPayload("total decoded size overflow"))
}

fn encode_trie_section(vocab: &VocabIndex, g: &CompiledGrammar) -> Vec<u8> {
    let parts = vocab.raw_trie_parts();
    let num_nodes = parts.nodes.len();
    let est = 20
        + num_nodes * PACKED_TRIE_NODE_BYTES
        + parts.prefix_bytes.len()
        + parts.child_bytes.len() * 5
        + parts.leaf_tokens.len() * 4
        + g.token_offsets.len() * 4
        + g.token_data.len();
    let mut out = Vec::with_capacity(est);
    put_u32(&mut out, num_nodes as u32);
    put_u32(&mut out, parts.prefix_bytes.len() as u32);
    put_u32(&mut out, parts.child_bytes.len() as u32);
    put_u32(&mut out, parts.leaf_tokens.len() as u32);
    put_u32(&mut out, g.token_data.len() as u32);

    for node in parts.nodes {
        put_u32(&mut out, node.prefix_offset);
        put_u32(&mut out, node.children_offset);
        put_u32(&mut out, node.token_offset);
        put_u32(&mut out, node.token_count);
        put_u16(&mut out, node.prefix_len);
        put_u16(&mut out, node.child_count);
        out.push(node.carry_from_root.remaining);
        out.push(node.carry_from_root.first_min);
        out.push(node.carry_from_root.first_max);
        out.push(node.valid_utf8_prefix);
    }
    out.extend_from_slice(parts.prefix_bytes);
    out.extend_from_slice(parts.child_bytes);
    for &t in parts.child_targets {
        put_u32(&mut out, t);
    }
    for &tid in parts.leaf_tokens {
        put_u32(&mut out, tid);
    }
    for &off in &g.token_offsets {
        put_u32(&mut out, off);
    }
    out.extend_from_slice(&g.token_data);
    out
}

fn encode_bits_section(g: &CompiledGrammar) -> Vec<u8> {
    let stride = g.bitset_stride_u64;
    let unique_rows = g.bitsets.len().checked_div(stride).unwrap_or(0);
    let tail_mask = tail_mask_for(g.vocab_size);
    let mut out = Vec::with_capacity(4 + g.state_bitset_row.len() * 4 + unique_rows * 64);
    put_u32(&mut out, unique_rows as u32);
    for &rid in &g.state_bitset_row {
        put_u32(&mut out, rid);
    }

    for r in 0..unique_rows {
        let row = &g.bitsets[r * stride..(r + 1) * stride];
        let mut nnz = 0usize;
        let mut all_ones = true;
        for (wi, &w) in row.iter().enumerate() {
            if w != 0 {
                nnz += 1;
            }
            let expected_ones = if wi + 1 == stride {
                tail_mask
            } else {
                u64::MAX
            };
            if w != expected_ones {
                all_ones = false;
            }
        }
        if nnz == 0 {
            out.push(ROW_TAG_ALL_ZERO);
        } else if all_ones {
            out.push(ROW_TAG_ALL_ONES);
        } else if 4 + nnz * 12 < stride * 8 {
            out.push(ROW_TAG_SPARSE);
            put_u32(&mut out, nnz as u32);
            for (wi, &w) in row.iter().enumerate() {
                if w != 0 {
                    put_u32(&mut out, wi as u32);
                    put_u64(&mut out, w);
                }
            }
        } else {
            out.push(ROW_TAG_DENSE);
            for &w in row {
                put_u64(&mut out, w);
            }
        }
    }
    out
}

fn encode_pdas_section(g: &CompiledGrammar) -> Vec<u8> {
    let mut out = Vec::with_capacity(g.states.len() * 32);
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
    out
}

fn encode_init_section(g: &CompiledGrammar) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + g.init_configs.len() * 4 + 32);
    put_u32(&mut out, g.init_configs.len() as u32);
    for cfg in g.init_configs.iter() {
        put_u32(&mut out, cfg.state);
    }
    out.extend_from_slice(&g.pda_fingerprint);
    out
}

/// Serialize `CompiledGrammar` + `VocabIndex` into a deterministic `.cfgm` v1 artifact.
/// Checks `g.vocab_sha256 == vocab.sha256()`, failing closed with `CacheError::VocabMismatch`.
pub(crate) fn serialize_cfgm(
    g: &CompiledGrammar,
    vocab: &VocabIndex,
    max_decoded_bytes: Option<usize>,
) -> Result<Vec<u8>, CacheError> {
    if g.vocab_sha256 != vocab.sha256()
        || g.vocab_size != vocab.vocab_size()
        || g.eos_token_id != vocab.eos_token_id()
    {
        return Err(CacheError::VocabMismatch);
    }

    let trie_sec = encode_trie_section(vocab, g);
    let bits_sec = encode_bits_section(g);
    let pdas_sec = encode_pdas_section(g);
    let init_sec = encode_init_section(g);

    if let Some(limit) = max_decoded_bytes {
        let parts = vocab.raw_trie_parts();
        let trie_decoded = parts
            .nodes
            .len()
            .checked_mul(size_of::<CacheAlignedTrieNode>())
            .and_then(|v| v.checked_add(parts.prefix_bytes.len()))
            .and_then(|v| v.checked_add(parts.child_bytes.len().saturating_mul(5)))
            .and_then(|v| v.checked_add(parts.leaf_tokens.len().saturating_mul(4)))
            .ok_or(CacheError::CorruptPayload("trie size overflow"))?;
        let token_decoded = g
            .token_offsets
            .len()
            .saturating_mul(4)
            .saturating_add(g.token_data.len().saturating_mul(2));
        let unique_rows = g
            .bitsets
            .len()
            .checked_div(g.bitset_stride_u64)
            .unwrap_or(0);
        let required = estimate_grammar_decoded_bytes(
            g.states.len(),
            unique_rows,
            g.bitset_stride_u64,
            pdas_sec.len(),
            init_sec.len(),
            trie_decoded,
            token_decoded,
        )?;
        if required > limit {
            return Err(CacheError::DecodedSizeLimitExceeded { required, limit });
        }
    }

    let off_trie = CFGM_PREFIX_LEN;
    let off_bits = align64(off_trie + trie_sec.len())?;
    let off_pdas = align64(off_bits + bits_sec.len())?;
    let off_init = align64(off_pdas + pdas_sec.len())?;
    let total_len = align64(off_init + init_sec.len())?;
    let payload_len = (total_len - CFGM_HEADER_LEN) as u64;

    let mut out = vec![0u8; total_len];
    out[0..4].copy_from_slice(b"CFGM");
    out[4..6].copy_from_slice(&1u16.to_le_bytes());
    let flags = FLAG_SPARSE_DEDUP_BITSETS | FLAG_INCLUDES_VOCAB_TRIE;
    out[6..8].copy_from_slice(&flags.to_le_bytes());
    out[8] = 0u8; // little-endian
    out[9..12].copy_from_slice(&[0, 0, 0]);
    out[12..44].copy_from_slice(&g.vocab_sha256);
    out[44..76].copy_from_slice(&g.grammar_sha256);
    out[76..80].copy_from_slice(&(g.vocab_size as u32).to_le_bytes());
    out[80..84].copy_from_slice(&g.eos_token_id.to_le_bytes());
    out[84..88].copy_from_slice(&(g.states.len() as u32).to_le_bytes());
    out[88..92].copy_from_slice(&(g.bitset_stride_u64 as u32).to_le_bytes());
    out[92..96].copy_from_slice(&g.root_entry.to_le_bytes());
    out[96..100].copy_from_slice(&g.limits.max_dfa_states.to_le_bytes());
    out[100..102].copy_from_slice(&g.limits.max_stack_depth.to_le_bytes());
    out[102..104].copy_from_slice(&4u16.to_le_bytes());
    out[104..112].copy_from_slice(&(g.limits.max_schema_bytes as u64).to_le_bytes());
    out[112..120].copy_from_slice(&payload_len.to_le_bytes());

    let dir_entries: [([u8; 4], usize, usize); 4] = [
        (*b"TRIE", off_trie, trie_sec.len()),
        (*b"BITS", off_bits, bits_sec.len()),
        (*b"PDAS", off_pdas, pdas_sec.len()),
        (*b"INIT", off_init, init_sec.len()),
    ];
    for (idx, (tag, off, len)) in dir_entries.iter().enumerate() {
        let base = CFGM_HEADER_LEN + idx * 16;
        out[base..base + 4].copy_from_slice(tag);
        out[base + 4..base + 12].copy_from_slice(&(*off as u64).to_le_bytes());
        out[base + 12..base + 16].copy_from_slice(&(*len as u32).to_le_bytes());
    }

    out[off_trie..off_trie + trie_sec.len()].copy_from_slice(&trie_sec);
    out[off_bits..off_bits + bits_sec.len()].copy_from_slice(&bits_sec);
    out[off_pdas..off_pdas + pdas_sec.len()].copy_from_slice(&pdas_sec);
    out[off_init..off_init + init_sec.len()].copy_from_slice(&init_sec);

    let payload_crc = crc32c(&out[CFGM_HEADER_LEN..]);
    out[120..124].copy_from_slice(&payload_crc.to_le_bytes());
    let header_crc = crc32c(&out[0..124]);
    out[124..128].copy_from_slice(&header_crc.to_le_bytes());
    Ok(out)
}

struct ParsedHeader<'a> {
    flags: u16,
    vocab_sha256: [u8; 32],
    grammar_sha256: [u8; 32],
    vocab_size: usize,
    eos_token_id: u32,
    num_states: usize,
    stride: usize,
    root_entry: u32,
    limits: CompileLimits,
    trie_sec: &'a [u8],
    bits_sec: &'a [u8],
    pdas_sec: &'a [u8],
    init_sec: &'a [u8],
}

fn parse_header_and_directory(bytes: &[u8]) -> Result<ParsedHeader<'_>, CacheError> {
    if bytes.len() < CFGM_PREFIX_LEN {
        return Err(CacheError::Truncated);
    }
    if &bytes[0..4] != b"CFGM" {
        return Err(CacheError::BadMagic);
    }
    let version = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
    if version != 1 {
        return Err(CacheError::UnsupportedVersion(version));
    }
    let flags = u16::from_le_bytes(bytes[6..8].try_into().unwrap());
    if (flags & !KNOWN_FLAGS_MASK) != 0 {
        return Err(CacheError::UnsupportedFlags(flags));
    }
    if bytes[8] != 0 {
        return Err(CacheError::EndianMismatch(bytes[8]));
    }
    if bytes[9..12] != [0, 0, 0] {
        return Err(CacheError::CorruptPayload("non-zero reserved header bytes"));
    }

    let stored_header_crc = u32::from_le_bytes(bytes[124..128].try_into().unwrap());
    if crc32c(&bytes[0..124]) != stored_header_crc {
        return Err(CacheError::ChecksumMismatch);
    }
    let payload_len = u64::from_le_bytes(bytes[112..120].try_into().unwrap());
    if payload_len != (bytes.len() - CFGM_HEADER_LEN) as u64 {
        return Err(CacheError::CorruptPayload(
            "payload_len does not match file length",
        ));
    }
    let stored_payload_crc = u32::from_le_bytes(bytes[120..124].try_into().unwrap());
    if crc32c(&bytes[CFGM_HEADER_LEN..]) != stored_payload_crc {
        return Err(CacheError::ChecksumMismatch);
    }

    let mut vocab_sha256 = [0u8; 32];
    vocab_sha256.copy_from_slice(&bytes[12..44]);
    let mut grammar_sha256 = [0u8; 32];
    grammar_sha256.copy_from_slice(&bytes[44..76]);

    let vocab_size = u32::from_le_bytes(bytes[76..80].try_into().unwrap()) as usize;
    let eos_token_id = u32::from_le_bytes(bytes[80..84].try_into().unwrap());
    let num_states = u32::from_le_bytes(bytes[84..88].try_into().unwrap()) as usize;
    let stride = u32::from_le_bytes(bytes[88..92].try_into().unwrap()) as usize;
    let root_entry = u32::from_le_bytes(bytes[92..96].try_into().unwrap());
    let max_dfa_states = u32::from_le_bytes(bytes[96..100].try_into().unwrap());
    let max_stack_depth = u16::from_le_bytes(bytes[100..102].try_into().unwrap());
    let section_count = u16::from_le_bytes(bytes[102..104].try_into().unwrap());
    let max_schema_bytes = usize::try_from(u64::from_le_bytes(bytes[104..112].try_into().unwrap()))
        .map_err(|_| CacheError::CorruptPayload("max_schema_bytes overflow"))?;

    if section_count != 4
        || vocab_size == 0
        || vocab_size > MAX_ARTIFACT_VOCAB_SIZE
        || eos_token_id as usize >= vocab_size
        || stride != vocab_size.div_ceil(64)
        || num_states == 0
        || num_states > MAX_CACHE_STATES
        || root_entry as usize >= num_states
        || max_dfa_states == 0
        || max_dfa_states as usize > MAX_CACHE_STATES
        || num_states > max_dfa_states as usize
        || max_stack_depth == 0
        || max_stack_depth > MAX_HARD_STACK_DEPTH
    {
        return Err(CacheError::CorruptPayload(
            "invalid header dimensions or limits",
        ));
    }

    let expected_tags: [[u8; 4]; 4] = [*b"TRIE", *b"BITS", *b"PDAS", *b"INIT"];
    let mut slices: [&[u8]; 4] = [&[]; 4];
    let mut min_next_off = CFGM_PREFIX_LEN;

    for (idx, expected_tag) in expected_tags.iter().enumerate() {
        let base = CFGM_HEADER_LEN + idx * 16;
        if &bytes[base..base + 4] != expected_tag {
            return Err(CacheError::CorruptPayload(
                "invalid or out-of-order section directory tag",
            ));
        }
        let off = usize::try_from(u64::from_le_bytes(
            bytes[base + 4..base + 12].try_into().unwrap(),
        ))
        .map_err(|_| CacheError::CorruptPayload("section offset overflow"))?;
        let len = u32::from_le_bytes(bytes[base + 12..base + 16].try_into().unwrap()) as usize;
        if off % 64 != 0 || off < min_next_off {
            return Err(CacheError::CorruptPayload(
                "unaligned, non-monotonic, or overlapping section",
            ));
        }
        if off > bytes.len() {
            return Err(CacheError::Truncated);
        }
        // Any inter-section alignment padding must be zero.
        let inter_pad = bytes.get(min_next_off..off).ok_or(CacheError::Truncated)?;
        if inter_pad.iter().any(|&b| b != 0) {
            return Err(CacheError::CorruptPayload(
                "non-zero padding between sections",
            ));
        }
        let end = off
            .checked_add(len)
            .ok_or(CacheError::CorruptPayload("section end overflow"))?;
        let sec_slice = bytes.get(off..end).ok_or(CacheError::Truncated)?;
        slices[idx] = sec_slice;
        min_next_off = align64(end)?;
        let tail_pad = bytes.get(end..min_next_off).ok_or(CacheError::Truncated)?;
        if tail_pad.iter().any(|&b| b != 0) {
            return Err(CacheError::CorruptPayload("non-zero section tail padding"));
        }
    }

    if min_next_off != bytes.len() {
        return Err(CacheError::CorruptPayload(
            "trailing bytes past last section",
        ));
    }

    Ok(ParsedHeader {
        flags,
        vocab_sha256,
        grammar_sha256,
        vocab_size,
        eos_token_id,
        num_states,
        stride,
        root_entry,
        limits: CompileLimits {
            max_dfa_states,
            max_stack_depth,
            max_schema_bytes,
        },
        trie_sec: slices[0],
        bits_sec: slices[1],
        pdas_sec: slices[2],
        init_sec: slices[3],
    })
}

fn precheck_bits_unique_rows(bits_sec: &[u8], num_states: usize) -> Result<usize, CacheError> {
    if bits_sec.len() < 4 {
        return Err(CacheError::Truncated);
    }
    let unique_rows = u32::from_le_bytes(bits_sec[0..4].try_into().unwrap()) as usize;
    if unique_rows == 0 || unique_rows > num_states {
        return Err(CacheError::CorruptPayload(
            "unique bitset row count out of bounds",
        ));
    }
    let min_bytes = 4usize
        .checked_add(
            num_states
                .checked_mul(4)
                .ok_or(CacheError::CorruptPayload("state_bitset_row overflow"))?,
        )
        .and_then(|v| v.checked_add(unique_rows))
        .ok_or(CacheError::CorruptPayload("BITS section size overflow"))?;
    if bits_sec.len() < min_bytes {
        return Err(CacheError::Truncated);
    }
    Ok(unique_rows)
}

fn precheck_trie_decoded_bytes(
    trie_sec: &[u8],
    vocab_size: usize,
) -> Result<(usize, usize), CacheError> {
    if trie_sec.len() < 20 {
        return Err(CacheError::Truncated);
    }
    let num_nodes = u32::from_le_bytes(trie_sec[0..4].try_into().unwrap()) as usize;
    let prefix_len = u32::from_le_bytes(trie_sec[4..8].try_into().unwrap()) as usize;
    let child_len = u32::from_le_bytes(trie_sec[8..12].try_into().unwrap()) as usize;
    let leaf_len = u32::from_le_bytes(trie_sec[12..16].try_into().unwrap()) as usize;
    let token_data_len = u32::from_le_bytes(trie_sec[16..20].try_into().unwrap()) as usize;
    if num_nodes == 0 {
        return Err(CacheError::CorruptPayload("empty TRIE section"));
    }
    let exact_wire = 20usize
        .checked_add(
            num_nodes
                .checked_mul(PACKED_TRIE_NODE_BYTES)
                .ok_or(CacheError::CorruptPayload("trie node wire overflow"))?,
        )
        .and_then(|v| v.checked_add(prefix_len))
        .and_then(|v| v.checked_add(child_len.checked_mul(5)?))
        .and_then(|v| v.checked_add(leaf_len.checked_mul(4)?))
        .and_then(|v| v.checked_add(vocab_size.checked_add(1)?.checked_mul(4)?))
        .and_then(|v| v.checked_add(token_data_len))
        .ok_or(CacheError::CorruptPayload("TRIE wire size overflow"))?;
    if trie_sec.len() != exact_wire {
        return Err(CacheError::CorruptPayload("TRIE section length mismatch"));
    }
    let trie_decoded = num_nodes
        .checked_mul(size_of::<CacheAlignedTrieNode>())
        .and_then(|v| v.checked_add(prefix_len))
        .and_then(|v| v.checked_add(child_len.checked_mul(5)?))
        .and_then(|v| v.checked_add(leaf_len.checked_mul(4)?))
        .ok_or(CacheError::CorruptPayload("TRIE decoded size overflow"))?;
    let token_decoded = vocab_size
        .checked_add(1)
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_add(token_data_len.checked_mul(2)?))
        .ok_or(CacheError::CorruptPayload(
            "token table decoded size overflow",
        ))?;
    Ok((trie_decoded, token_decoded))
}

fn decode_bits_section(
    bits_sec: &[u8],
    num_states: usize,
    stride: usize,
    vocab_size: usize,
) -> Result<(Vec<u64>, Vec<u32>), CacheError> {
    let mut r = Reader { b: bits_sec, p: 0 };
    let unique_rows = r.u32()? as usize;
    if unique_rows == 0 || unique_rows > num_states {
        return Err(CacheError::CorruptPayload("unique_rows out of range"));
    }
    let mut state_bitset_row = Vec::with_capacity(num_states);
    for _ in 0..num_states {
        let rid = r.u32()?;
        if rid as usize >= unique_rows {
            return Err(CacheError::CorruptPayload(
                "state_bitset_row index out of range",
            ));
        }
        state_bitset_row.push(rid);
    }

    let total_words = unique_rows
        .checked_mul(stride)
        .ok_or(CacheError::CorruptPayload("bitset words overflow"))?;
    let mut bitsets = vec![0u64; total_words];
    let tail_mask = tail_mask_for(vocab_size);

    for row_idx in 0..unique_rows {
        let row = &mut bitsets[row_idx * stride..(row_idx + 1) * stride];
        let tag = r.u8()?;
        match tag {
            ROW_TAG_ALL_ZERO => {}
            ROW_TAG_ALL_ONES => {
                if stride > 0 {
                    row[..stride - 1].fill(u64::MAX);
                    row[stride - 1] = tail_mask;
                }
            }
            ROW_TAG_SPARSE => {
                let nnz = r.u32()? as usize;
                if nnz > stride || nnz > r.remaining() / 12 {
                    return Err(CacheError::CorruptPayload("bad sparse bitset count"));
                }
                let mut prev_idx: Option<usize> = None;
                for _ in 0..nnz {
                    let wi = r.u32()? as usize;
                    let wval = r.u64()?;
                    if wi >= stride || wval == 0 {
                        return Err(CacheError::CorruptPayload(
                            "sparse bitset index out of range or zero word",
                        ));
                    }
                    if let Some(prev) = prev_idx {
                        if wi <= prev {
                            return Err(CacheError::CorruptPayload(
                                "sparse bitset indices not strictly ascending",
                            ));
                        }
                    }
                    if wi + 1 == stride && (wval & !tail_mask) != 0 {
                        return Err(CacheError::CorruptPayload(
                            "trailing bitmask bits set past vocab_size",
                        ));
                    }
                    row[wi] = wval;
                    prev_idx = Some(wi);
                }
            }
            ROW_TAG_DENSE => {
                if stride > r.remaining() / 8 {
                    return Err(CacheError::Truncated);
                }
                for (wi, slot) in row.iter_mut().enumerate() {
                    let wval = r.u64()?;
                    if wi + 1 == stride && (wval & !tail_mask) != 0 {
                        return Err(CacheError::CorruptPayload(
                            "trailing bitmask bits set past vocab_size",
                        ));
                    }
                    *slot = wval;
                }
            }
            _ => {
                return Err(CacheError::CorruptPayload("unknown bitset row tag"));
            }
        }
    }

    if r.p != bits_sec.len() {
        return Err(CacheError::CorruptPayload("trailing bytes in BITS section"));
    }
    Ok((bitsets, state_bitset_row))
}

fn decode_pdas_section(
    pdas_sec: &[u8],
    num_states: usize,
    vocab_size: usize,
    limits: CompileLimits,
) -> Result<(Vec<PdaState>, Vec<CompiledStateMeta>), CacheError> {
    let mut r = Reader { b: pdas_sec, p: 0 };
    if num_states > r.remaining() / 21 {
        return Err(CacheError::Truncated);
    }
    let mut states = Vec::with_capacity(num_states);
    let mut metas = Vec::with_capacity(num_states);
    for _ in 0..num_states {
        let can_pop = match r.u8()? {
            0 => false,
            1 => true,
            _ => return Err(CacheError::CorruptPayload("bad bool in PDAS")),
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
    if r.p != pdas_sec.len() {
        return Err(CacheError::CorruptPayload("trailing bytes in PDAS section"));
    }
    Ok((states, metas))
}

fn decode_and_verify_init_section(
    init_sec: &[u8],
    states: &[PdaState],
    root_entry: u32,
    limits: CompileLimits,
    expected_fp: [u8; 32],
) -> Result<Arc<[PdaConfig]>, CacheError> {
    let mut r = Reader { b: init_sec, p: 0 };
    let cnt = r.u32()? as usize;
    if cnt == 0 || cnt > MAX_ACTIVE_CONFIGS || cnt > r.remaining() / 4 {
        return Err(CacheError::CorruptPayload("invalid INIT config count"));
    }
    let mut stored_states = Vec::with_capacity(cnt);
    for _ in 0..cnt {
        let st = r.u32()?;
        if st != ROOT_DONE && st as usize >= states.len() {
            return Err(CacheError::CorruptPayload("invalid INIT state id"));
        }
        stored_states.push(st);
    }
    let fp_slice = r.slice(32)?;
    if r.p != init_sec.len() {
        return Err(CacheError::CorruptPayload("trailing bytes in INIT section"));
    }
    if fp_slice != expected_fp {
        return Err(CacheError::CorruptPayload("INIT pda_fingerprint mismatch"));
    }

    let mut init_cfgs = Vec::with_capacity(cnt);
    let mut overflowed = false;
    eager_pop_close(
        states,
        PdaConfig {
            state: root_entry,
            stack: PersistentStack::empty(),
        },
        limits.max_stack_depth as usize,
        &mut init_cfgs,
        &mut overflowed,
    );
    if overflowed {
        return Err(CacheError::CorruptPayload(
            "initial config ambiguity overflow",
        ));
    }
    let derived_states: Vec<u32> = init_cfgs.iter().map(|c| c.state).collect();
    if derived_states != stored_states {
        return Err(CacheError::CorruptPayload(
            "INIT states do not match root eager pop closure",
        ));
    }
    Ok(Arc::from(init_cfgs))
}

fn decode_trie_section(
    trie_sec: &[u8],
    vocab_size: usize,
    eos_token_id: u32,
    expected_vocab_sha: [u8; 32],
) -> Result<(VocabIndex, Vec<u32>, Vec<u8>), CacheError> {
    let mut r = Reader { b: trie_sec, p: 0 };
    let num_nodes = r.u32()? as usize;
    let prefix_len = r.u32()? as usize;
    let child_len = r.u32()? as usize;
    let leaf_len = r.u32()? as usize;
    let token_data_len = r.u32()? as usize;

    let mut nodes = Vec::with_capacity(num_nodes);
    for _ in 0..num_nodes {
        let prefix_offset = r.u32()?;
        let children_offset = r.u32()?;
        let token_offset = r.u32()?;
        let token_count = r.u32()?;
        let p_len = r.u16()?;
        let c_cnt = r.u16()?;
        let remaining = r.u8()?;
        let first_min = r.u8()?;
        let first_max = r.u8()?;
        let valid_utf8_prefix = r.u8()?;
        if valid_utf8_prefix > 1 {
            return Err(CacheError::CorruptPayload("invalid trie utf8 flag"));
        }
        nodes.push(CacheAlignedTrieNode {
            prefix_offset,
            children_offset,
            token_offset,
            token_count,
            prefix_len: p_len,
            child_count: c_cnt,
            carry_from_root: Utf8Carry {
                remaining,
                first_min,
                first_max,
                _pad: 0,
            },
            valid_utf8_prefix,
            _reserved: [0; 39],
        });
    }

    let prefix_bytes = r.slice(prefix_len)?.to_vec();
    let child_bytes = r.slice(child_len)?.to_vec();
    let mut child_targets = Vec::with_capacity(child_len);
    for _ in 0..child_len {
        child_targets.push(r.u32()?);
    }
    let mut leaf_tokens = Vec::with_capacity(leaf_len);
    for _ in 0..leaf_len {
        leaf_tokens.push(r.u32()?);
    }
    let mut token_offsets = Vec::with_capacity(vocab_size + 1);
    for _ in 0..=vocab_size {
        token_offsets.push(r.u32()?);
    }
    let token_data = r.slice(token_data_len)?.to_vec();
    if r.p != trie_sec.len()
        || token_offsets.first() != Some(&0)
        || token_offsets.last() != Some(&(token_data_len as u32))
        || token_offsets.windows(2).any(|w| w[0] > w[1])
    {
        return Err(CacheError::CorruptPayload("corrupt TRIE token table"));
    }

    let mut tokens = Vec::with_capacity(vocab_size);
    for pair in token_offsets.windows(2) {
        let (s, e) = (pair[0] as usize, pair[1] as usize);
        let tok = token_data
            .get(s..e)
            .ok_or(CacheError::CorruptPayload("corrupt TRIE token offset"))?;
        if tok.len() > MAX_TOKEN_BYTES {
            return Err(CacheError::CorruptPayload(
                "embedded token exceeds MAX_TOKEN_BYTES",
            ));
        }
        tokens.push(tok.to_vec());
    }

    let vocab = VocabIndex::from_validated_trie_parts(
        tokens,
        eos_token_id,
        expected_vocab_sha,
        nodes,
        prefix_bytes,
        child_bytes,
        child_targets,
        leaf_tokens,
    )?;

    Ok((vocab, token_offsets, token_data))
}

/// Deserialize a standalone `.cfgm` v1 artifact (both `VocabIndex` and `CompiledGrammar`)
/// enforcing `max_decoded_bytes` strictly BEFORE allocating any decoded table.
pub(crate) fn deserialize_cfgm_with_budget(
    bytes: &[u8],
    expected_vocab_sha: Option<[u8; 32]>,
    expected_grammar_sha: Option<[u8; 32]>,
    max_decoded_bytes: usize,
) -> Result<CompiledArtifact, CacheError> {
    let hdr = parse_header_and_directory(bytes)?;
    if (hdr.flags & FLAG_INCLUDES_VOCAB_TRIE) == 0 {
        return Err(CacheError::CorruptPayload(
            "standalone .cfgm load requires INCLUDES_VOCAB_TRIE flag",
        ));
    }
    if let Some(want_v) = expected_vocab_sha {
        if hdr.vocab_sha256 != want_v {
            return Err(CacheError::VocabMismatch);
        }
    }
    if let Some(want_g) = expected_grammar_sha {
        if hdr.grammar_sha256 != want_g {
            return Err(CacheError::GrammarMismatch);
        }
    }

    // Strict pre-allocation decoded-size anti-DoS budget check.
    let unique_rows = precheck_bits_unique_rows(hdr.bits_sec, hdr.num_states)?;
    let (trie_decoded, token_decoded) = precheck_trie_decoded_bytes(hdr.trie_sec, hdr.vocab_size)?;
    let required = estimate_grammar_decoded_bytes(
        hdr.num_states,
        unique_rows,
        hdr.stride,
        hdr.pdas_sec.len(),
        hdr.init_sec.len(),
        trie_decoded,
        token_decoded,
    )?;
    if required > max_decoded_bytes {
        return Err(CacheError::DecodedSizeLimitExceeded {
            required,
            limit: max_decoded_bytes,
        });
    }

    let (vocab, token_offsets, token_data) = decode_trie_section(
        hdr.trie_sec,
        hdr.vocab_size,
        hdr.eos_token_id,
        hdr.vocab_sha256,
    )?;
    let (bitsets, state_bitset_row) =
        decode_bits_section(hdr.bits_sec, hdr.num_states, hdr.stride, hdr.vocab_size)?;
    let (states, metas) =
        decode_pdas_section(hdr.pdas_sec, hdr.num_states, hdr.vocab_size, hdr.limits)?;
    verify_pda_invariants(&states, hdr.root_entry, hdr.limits)
        .map_err(CacheError::CorruptPayload)?;

    let pda_fingerprint = compute_pda_fingerprint(
        &hdr.vocab_sha256,
        &hdr.grammar_sha256,
        hdr.vocab_size,
        hdr.eos_token_id,
        hdr.root_entry,
        hdr.limits,
        &states,
    );
    let init_configs = decode_and_verify_init_section(
        hdr.init_sec,
        &states,
        hdr.root_entry,
        hdr.limits,
        pda_fingerprint,
    )?;

    let grammar = CompiledGrammar {
        vocab_sha256: hdr.vocab_sha256,
        grammar_sha256: hdr.grammar_sha256,
        pda_fingerprint,
        vocab_size: hdr.vocab_size,
        eos_token_id: hdr.eos_token_id,
        bitset_stride_u64: hdr.stride,
        limits: hdr.limits,
        root_entry: hdr.root_entry,
        states,
        metas,
        state_bitset_row,
        bitsets,
        token_offsets,
        token_data,
        init_configs,
    };
    Ok(CompiledArtifact { vocab, grammar })
}

/// Deserialize a `.cfgm` v1 artifact using an already-resident `VocabIndex` (skipping `TRIE` decode),
/// enforcing `max_decoded_bytes` strictly BEFORE allocating any decoded table.
pub(crate) fn deserialize_cfgm_with_vocab_and_budget(
    bytes: &[u8],
    vocab: &VocabIndex,
    expected_grammar_sha: Option<[u8; 32]>,
    max_decoded_bytes: usize,
) -> Result<CompiledGrammar, CacheError> {
    let hdr = parse_header_and_directory(bytes)?;
    if hdr.vocab_sha256 != vocab.sha256()
        || hdr.vocab_size != vocab.vocab_size()
        || hdr.eos_token_id != vocab.eos_token_id()
    {
        return Err(CacheError::VocabMismatch);
    }
    if let Some(want_g) = expected_grammar_sha {
        if hdr.grammar_sha256 != want_g {
            return Err(CacheError::GrammarMismatch);
        }
    }

    // Strict pre-allocation decoded-size anti-DoS budget check.
    let unique_rows = precheck_bits_unique_rows(hdr.bits_sec, hdr.num_states)?;
    let token_decoded = vocab
        .vocab_size()
        .checked_add(1)
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_add(vocab.total_token_bytes()))
        .ok_or(CacheError::CorruptPayload("token table size overflow"))?;
    let required = estimate_grammar_decoded_bytes(
        hdr.num_states,
        unique_rows,
        hdr.stride,
        hdr.pdas_sec.len(),
        hdr.init_sec.len(),
        0,
        token_decoded,
    )?;
    if required > max_decoded_bytes {
        return Err(CacheError::DecodedSizeLimitExceeded {
            required,
            limit: max_decoded_bytes,
        });
    }

    let (bitsets, state_bitset_row) =
        decode_bits_section(hdr.bits_sec, hdr.num_states, hdr.stride, hdr.vocab_size)?;
    let (states, metas) =
        decode_pdas_section(hdr.pdas_sec, hdr.num_states, hdr.vocab_size, hdr.limits)?;
    verify_pda_invariants(&states, hdr.root_entry, hdr.limits)
        .map_err(CacheError::CorruptPayload)?;

    let pda_fingerprint = compute_pda_fingerprint(
        &hdr.vocab_sha256,
        &hdr.grammar_sha256,
        hdr.vocab_size,
        hdr.eos_token_id,
        hdr.root_entry,
        hdr.limits,
        &states,
    );
    let init_configs = decode_and_verify_init_section(
        hdr.init_sec,
        &states,
        hdr.root_entry,
        hdr.limits,
        pda_fingerprint,
    )?;

    let v = vocab.vocab_size();
    let mut token_offsets = Vec::with_capacity(v + 1);
    let mut token_data = Vec::with_capacity(vocab.total_token_bytes());
    for id in 0..v {
        token_offsets.push(token_data.len() as u32);
        if let Some(bs) = vocab.token_bytes(id as u32) {
            token_data.extend_from_slice(bs);
        }
    }
    token_offsets.push(token_data.len() as u32);

    Ok(CompiledGrammar {
        vocab_sha256: hdr.vocab_sha256,
        grammar_sha256: hdr.grammar_sha256,
        pda_fingerprint,
        vocab_size: hdr.vocab_size,
        eos_token_id: hdr.eos_token_id,
        bitset_stride_u64: hdr.stride,
        limits: hdr.limits,
        root_entry: hdr.root_entry,
        states,
        metas,
        state_bitset_row,
        bitsets,
        token_offsets,
        token_data,
        init_configs,
    })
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

#[cfg(test)]
mod tests {
    use super::crc32c;

    #[test]
    fn slicing_by_8_castagnoli_matches_rfc3720_and_bytewise() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        let payload: Vec<u8> = (0..137u8).map(|i| i.wrapping_mul(37) ^ 0x5A).collect();
        let mut ref_crc = !0u32;
        for &b in &payload {
            ref_crc ^= u32::from(b);
            for _ in 0..8 {
                let m = 0u32.wrapping_sub(ref_crc & 1);
                ref_crc = (ref_crc >> 1) ^ (0x82F6_3B78 & m);
            }
        }
        assert_eq!(crc32c(&payload), !ref_crc);
    }
}
