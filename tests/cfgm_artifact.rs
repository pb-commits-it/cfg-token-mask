#![forbid(unsafe_code)]

//! Deterministic `.cfgm` v1 artifact round-trip, anti-DoS decoded-size budget,
//! CTMK expansion bound, and crafted-CRC32C adversarial validation tests.

use cfg_mask_core::{
    CacheError, CompileLimits, CompiledArtifact, CompiledGrammar, VocabIndex,
    DEFAULT_MAX_CFGM_DECODED_BYTES,
};
use sha2::{Digest, Sha256};

fn test_vocab() -> VocabIndex {
    let mut tokens = vec![b"<eos>".to_vec()];
    for b in 0u8..=255 {
        tokens.push(vec![b]);
    }
    for &frag in &[
        b"{\"id\":".as_slice(),
        b"\"name\":",
        b"\"next\":",
        b"null",
        b"true",
        b"false",
        b"42",
        "\u{1F980}".as_bytes(),
        "\u{6F22}".as_bytes(),
        &[0xF0, 0x9F],
        &[0xA6, 0x80],
    ] {
        tokens.push(frag.to_vec());
    }
    VocabIndex::from_byte_tokens(&tokens, 0).unwrap()
}

fn recursive_schema() -> &'static str {
    r##"{
      "$defs": {
        "Item": {
          "type": "object",
          "properties": {
            "id": { "type": "integer", "minimum": 0, "maximum": 1000, "multipleOf": 2 },
            "name": { "type": "string", "minLength": 1, "maxLength": 8 },
            "next": { "anyOf": [{ "$ref": "#/$defs/Item" }, { "type": "null" }] }
          },
          "required": ["id", "name", "next"],
          "additionalProperties": false
        }
      },
      "$ref": "#/$defs/Item"
    }"##
}

fn crc32c_ref(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = 0u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0x82F6_3B78 & mask);
        }
    }
    !crc
}

fn resign_cfgm_crcs(buf: &mut [u8]) {
    let payload_crc = crc32c_ref(&buf[128..]);
    buf[120..124].copy_from_slice(&payload_crc.to_le_bytes());
    let header_crc = crc32c_ref(&buf[0..124]);
    buf[124..128].copy_from_slice(&header_crc.to_le_bytes());
}

fn align64(n: usize) -> usize {
    n.div_ceil(64) * 64
}

#[allow(clippy::too_many_arguments)]
fn build_crafted_cfgm(
    vocab_sha: [u8; 32],
    grammar_sha: [u8; 32],
    vocab_size: u32,
    eos_token_id: u32,
    num_states: u32,
    stride: u32,
    root_entry: u32,
    max_dfa_states: u32,
    max_stack_depth: u16,
    flags: u16,
    trie_sec: &[u8],
    bits_sec: &[u8],
    pdas_sec: &[u8],
    init_sec: &[u8],
) -> Vec<u8> {
    let off_trie = 192usize;
    let off_bits = align64(off_trie + trie_sec.len());
    let off_pdas = align64(off_bits + bits_sec.len());
    let off_init = align64(off_pdas + pdas_sec.len());
    let total_len = align64(off_init + init_sec.len());
    let payload_len = (total_len - 128) as u64;

    let mut out = vec![0u8; total_len];
    out[0..4].copy_from_slice(b"CFGM");
    out[4..6].copy_from_slice(&1u16.to_le_bytes());
    out[6..8].copy_from_slice(&flags.to_le_bytes());
    out[8] = 0; // little-endian
    out[12..44].copy_from_slice(&vocab_sha);
    out[44..76].copy_from_slice(&grammar_sha);
    out[76..80].copy_from_slice(&vocab_size.to_le_bytes());
    out[80..84].copy_from_slice(&eos_token_id.to_le_bytes());
    out[84..88].copy_from_slice(&num_states.to_le_bytes());
    out[88..92].copy_from_slice(&stride.to_le_bytes());
    out[92..96].copy_from_slice(&root_entry.to_le_bytes());
    out[96..100].copy_from_slice(&max_dfa_states.to_le_bytes());
    out[100..102].copy_from_slice(&max_stack_depth.to_le_bytes());
    out[102..104].copy_from_slice(&4u16.to_le_bytes());
    out[104..112].copy_from_slice(&1_048_576u64.to_le_bytes());
    out[112..120].copy_from_slice(&payload_len.to_le_bytes());

    let dirs: [([u8; 4], usize, usize); 4] = [
        (*b"TRIE", off_trie, trie_sec.len()),
        (*b"BITS", off_bits, bits_sec.len()),
        (*b"PDAS", off_pdas, pdas_sec.len()),
        (*b"INIT", off_init, init_sec.len()),
    ];
    for (idx, (tag, off, len)) in dirs.iter().enumerate() {
        let base = 128 + idx * 16;
        out[base..base + 4].copy_from_slice(tag);
        out[base + 4..base + 12].copy_from_slice(&(*off as u64).to_le_bytes());
        out[base + 12..base + 16].copy_from_slice(&(*len as u32).to_le_bytes());
    }
    out[off_trie..off_trie + trie_sec.len()].copy_from_slice(trie_sec);
    out[off_bits..off_bits + bits_sec.len()].copy_from_slice(bits_sec);
    out[off_pdas..off_pdas + pdas_sec.len()].copy_from_slice(pdas_sec);
    out[off_init..off_init + init_sec.len()].copy_from_slice(init_sec);
    resign_cfgm_crcs(&mut out);
    out
}

#[test]
fn cfgm_serialization_is_byte_identical_across_sixteen_runs() {
    let vocab = test_vocab();
    let schema = recursive_schema();
    let mut first_sha = None;
    for _ in 0..16 {
        let g =
            CompiledGrammar::compile_json_schema(schema, &vocab, CompileLimits::default()).unwrap();
        let bytes = g.to_cfgm_bytes(&vocab).unwrap();
        let sha: [u8; 32] = Sha256::digest(&bytes).into();
        if let Some(prev) = first_sha {
            assert_eq!(sha, prev, ".cfgm bytes must be deterministic across runs");
        } else {
            first_sha = Some(sha);
        }
    }
}

#[test]
fn cfgm_full_roundtrip_standalone_and_with_resident_vocab() {
    let vocab = test_vocab();
    let schema = recursive_schema();
    let g_orig =
        CompiledGrammar::compile_json_schema(schema, &vocab, CompileLimits::default()).unwrap();
    let cfgm_bytes = g_orig.to_cfgm_bytes(&vocab).unwrap();

    // Standalone cold-start load restores both VocabIndex and CompiledGrammar.
    let artifact = CompiledArtifact::from_cfgm_bytes(
        &cfgm_bytes,
        Some(vocab.sha256()),
        Some(g_orig.grammar_sha256()),
    )
    .expect("standalone .cfgm load");
    assert_eq!(artifact.vocab.sha256(), vocab.sha256());
    assert_eq!(artifact.vocab.vocab_size(), vocab.vocab_size());
    assert_eq!(artifact.vocab.eos_token_id(), vocab.eos_token_id());
    assert_eq!(artifact.grammar.pda_fingerprint(), g_orig.pda_fingerprint());
    for tid in 0..vocab.vocab_size() as u32 {
        assert_eq!(artifact.vocab.token_bytes(tid), vocab.token_bytes(tid));
    }

    // Resident-vocab load skips TRIE decode and produces identical fingerprint & masks.
    let g_res = CompiledGrammar::from_cfgm_bytes_with_vocab(
        &cfgm_bytes,
        &vocab,
        Some(g_orig.grammar_sha256()),
    )
    .expect("resident-vocab .cfgm load");
    assert_eq!(g_res.pda_fingerprint(), g_orig.pda_fingerprint());

    // Trace a multi-token payload including split UTF-8 emoji `[0xF0, 0x9F]` + `[0xA6, 0x80]`.
    let tok_open = (0..vocab.vocab_size() as u32)
        .find(|&t| vocab.token_bytes(t) == Some(b"{\"id\":"))
        .unwrap();
    let tok_42 = (0..vocab.vocab_size() as u32)
        .find(|&t| vocab.token_bytes(t) == Some(b"42"))
        .unwrap();
    let tok_name = (0..vocab.vocab_size() as u32)
        .find(|&t| vocab.token_bytes(t) == Some(b"\"name\":"))
        .unwrap();
    let tok_next = (0..vocab.vocab_size() as u32)
        .find(|&t| vocab.token_bytes(t) == Some(b"\"next\":"))
        .unwrap();
    let tok_null = (0..vocab.vocab_size() as u32)
        .find(|&t| vocab.token_bytes(t) == Some(b"null"))
        .unwrap();
    let tok_e1 = (0..vocab.vocab_size() as u32)
        .find(|&t| vocab.token_bytes(t) == Some(&[0xF0, 0x9F]))
        .unwrap();
    let tok_e2 = (0..vocab.vocab_size() as u32)
        .find(|&t| vocab.token_bytes(t) == Some(&[0xA6, 0x80]))
        .unwrap();

    let seq = [
        tok_open,
        tok_42,
        1 + b',' as u32,
        tok_name,
        1 + b'"' as u32,
        tok_e1,
        tok_e2,
        1 + b'"' as u32,
        1 + b',' as u32,
        tok_next,
        tok_null,
        1 + b'}' as u32,
    ];

    let mut s_orig = g_orig.new_state();
    let mut s_art = artifact.grammar.new_state();
    let mut s_res = g_res.new_state();

    let stride = g_orig.bitset_stride_u64();
    let mut m_orig = vec![0u64; stride];
    let mut m_art = vec![0u64; stride];
    let mut m_res = vec![0u64; stride];

    for &tok in &seq {
        s_orig.write_valid_bitmask(&mut m_orig);
        s_art.write_valid_bitmask(&mut m_art);
        s_res.write_valid_bitmask(&mut m_res);
        assert_eq!(m_orig, m_art);
        assert_eq!(m_orig, m_res);

        let mut l_orig = vec![0.5f32; vocab.vocab_size()];
        let mut l_res = vec![0.5f32; vocab.vocab_size()];
        s_orig.apply_logit_mask_f32(&mut l_orig);
        s_res.apply_logit_mask_f32(&mut l_res);
        assert_eq!(l_orig, l_res);

        assert_eq!(s_orig.advance_token(tok), Ok(false));
        assert_eq!(s_art.advance_token(tok), Ok(false));
        assert_eq!(s_res.advance_token(tok), Ok(false));
    }

    // Snapshot interoperability across fresh compile and .cfgm load.
    let snap = s_orig.snapshot();
    s_res
        .restore(&snap)
        .expect("fresh-compile snapshot must restore into .cfgm grammar");
    assert_eq!(s_orig.advance_token(0), Ok(true));
    assert_eq!(s_art.advance_token(0), Ok(true));
    assert_eq!(s_res.advance_token(0), Ok(true));

    // Vocab mismatch rejected by to_cfgm_bytes and loaders.
    let other_vocab = VocabIndex::synthetic_bpe(64).unwrap();
    assert_eq!(
        g_orig.to_cfgm_bytes(&other_vocab),
        Err(CacheError::VocabMismatch)
    );
    assert_eq!(
        CompiledGrammar::from_cfgm_bytes_with_vocab(&cfgm_bytes, &other_vocab, None).unwrap_err(),
        CacheError::VocabMismatch
    );
    assert_eq!(
        CompiledArtifact::from_cfgm_bytes(&cfgm_bytes, Some(other_vocab.sha256()), None)
            .unwrap_err(),
        CacheError::VocabMismatch
    );
    assert_eq!(
        CompiledArtifact::from_cfgm_bytes(&cfgm_bytes, None, Some([0xAA; 32])).unwrap_err(),
        CacheError::GrammarMismatch
    );
}

#[test]
fn sparse_row_decompression_bomb_rejected_before_allocation() {
    // Craft a tiny (< 128 KiB) valid-CRC32C `.cfgm` declaring V = 256_000 (stride = 4_000 u64s = 32_000 B/row)
    // and 9_000 unique sparse rows -> 9_000 * 32_000 = 288_000_000 B (~274.7 MiB > 256 MiB = 268_435_456 B).
    let vocab_256k = VocabIndex::synthetic_bpe(256_000).unwrap();
    let vocab_size = 256_000u32;
    let stride = 4_000u32;
    let num_states = 9_000u32;

    let mut bits_sec = Vec::with_capacity(4 + (num_states as usize) * 5);
    bits_sec.extend_from_slice(&num_states.to_le_bytes()); // unique_rows = 9_000
    for i in 0..num_states {
        bits_sec.extend_from_slice(&i.to_le_bytes());
    }
    bits_sec.resize(bits_sec.len() + num_states as usize, 0u8); // ALL_ZERO tag (1 byte per row!)

    let bomb = build_crafted_cfgm(
        vocab_256k.sha256(),
        [0u8; 32],
        vocab_size,
        0,
        num_states,
        stride,
        0,
        num_states,
        64,
        0x0001, // SPARSE_DEDUP_BITSETS only
        &[],
        &bits_sec,
        &[],
        &[],
    );
    assert!(
        bomb.len() < 128 * 1024,
        "crafted bomb artifact must be < 128 KiB, got {} B",
        bomb.len()
    );

    let err = CompiledGrammar::from_cfgm_bytes_with_vocab(&bomb, &vocab_256k, None)
        .expect_err("274.7 MiB sparse decompression bomb must be rejected before allocation");
    match err {
        CacheError::DecodedSizeLimitExceeded { required, limit } => {
            assert_eq!(limit, DEFAULT_MAX_CFGM_DECODED_BYTES);
            assert!(
                required >= 288_000_000,
                "expected required >= 288_000_000 B (274.7 MiB), got {required}"
            );
        }
        other => panic!("expected DecodedSizeLimitExceeded, got {other:?}"),
    }

    // Tight caller budget (1 MiB) also rejects cleanly via *_with_budget.
    let small_vocab = test_vocab();
    let g = CompiledGrammar::compile_json_schema(
        recursive_schema(),
        &small_vocab,
        CompileLimits::default(),
    )
    .unwrap();
    let cfgm_bytes = g.to_cfgm_bytes(&small_vocab).unwrap();
    assert!(matches!(
        CompiledArtifact::from_cfgm_bytes_with_budget(&cfgm_bytes, None, None, 128),
        Err(CacheError::DecodedSizeLimitExceeded { limit: 128, .. })
    ));
    assert!(matches!(
        g.to_cfgm_bytes_with_budget(&small_vocab, 128),
        Err(CacheError::DecodedSizeLimitExceeded { limit: 128, .. })
    ));
}

#[test]
fn deduplicated_cfgm_cannot_trigger_unbounded_ctmk_expansion() {
    // Build a valid `.cfgm` with 10_000 PDA states sharing 1 deduplicated bitset row at V = 256_000.
    // Decoded `.cfgm` RAM is tiny (< 2 MiB), but dense CTMK expansion would require 10_000 * 32_000 = 320_000_000 B (~305.2 MiB > 256 MiB).
    let vocab_256k = VocabIndex::synthetic_bpe(256_000).unwrap();
    let vocab_size = 256_000u32;
    let stride = 4_000u32;
    let num_states = 10_000u32;

    let mut bits_sec = Vec::new();
    bits_sec.extend_from_slice(&1u32.to_le_bytes()); // 1 unique row!
    for _ in 0..num_states {
        bits_sec.extend_from_slice(&0u32.to_le_bytes()); // all states map to row 0
    }
    bits_sec.push(0u8); // row 0 = ALL_ZERO

    // Build 10_000 valid accepting states (can_pop = true, min_stack_need = 0, no edges/calls).
    let mut pdas_sec = Vec::with_capacity(num_states as usize * 21);
    for _ in 0..num_states {
        pdas_sec.push(1u8); // can_pop = true
        pdas_sec.extend_from_slice(&0u16.to_le_bytes()); // min_stack_need = 0
        pdas_sec.extend_from_slice(&64u16.to_le_bytes()); // fast_safe_depth = 64
        pdas_sec.extend_from_slice(&0u32.to_le_bytes()); // 0 byte edges
        pdas_sec.extend_from_slice(&0u32.to_le_bytes()); // 0 calls
        pdas_sec.extend_from_slice(&0u32.to_le_bytes()); // 0 push_bounds
        pdas_sec.extend_from_slice(&0u32.to_le_bytes()); // 0 pop_groups
    }

    // Compute exact INIT section (root_entry=0 has can_pop=true -> [0, ROOT_DONE]) & fingerprint.
    let mut h = Sha256::new();
    h.update(b"CFGM_PDA_FP_V1");
    h.update(vocab_256k.sha256());
    h.update([0u8; 32]);
    h.update((vocab_size as u64).to_le_bytes());
    h.update(0u32.to_le_bytes()); // eos
    h.update(0u32.to_le_bytes()); // root_entry
    h.update(num_states.to_le_bytes()); // max_dfa_states
    h.update(64u16.to_le_bytes()); // max_stack_depth
    h.update(1_048_576u64.to_le_bytes()); // max_schema_bytes
    h.update((num_states as u64).to_le_bytes());
    for _ in 0..num_states {
        h.update([1u8]);
        h.update(0u16.to_le_bytes());
        h.update(0u32.to_le_bytes());
        h.update(0u32.to_le_bytes());
    }
    let fp: [u8; 32] = h.finalize().into();

    let mut init_sec = Vec::new();
    init_sec.extend_from_slice(&2u32.to_le_bytes());
    init_sec.extend_from_slice(&0u32.to_le_bytes());
    init_sec.extend_from_slice(&(u32::MAX - 1).to_le_bytes()); // ROOT_DONE
    init_sec.extend_from_slice(&fp);

    let cfgm = build_crafted_cfgm(
        vocab_256k.sha256(),
        [0u8; 32],
        vocab_size,
        0,
        num_states,
        stride,
        0,
        num_states,
        64,
        0x0001,
        &[],
        &bits_sec,
        &pdas_sec,
        &init_sec,
    );

    let g = CompiledGrammar::from_cfgm_bytes_with_vocab(&cfgm, &vocab_256k, None)
        .expect("deduplicated .cfgm fits easily within 256 MiB decode budget");
    let err = g
        .try_to_cache_bytes(DEFAULT_MAX_CFGM_DECODED_BYTES)
        .expect_err("CTMK expansion of 10k * 32 KiB must fail closed via DecodedSizeLimitExceeded");
    assert!(matches!(
        err,
        CacheError::DecodedSizeLimitExceeded { required, limit }
        if required >= 320_000_000 && limit == DEFAULT_MAX_CFGM_DECODED_BYTES
    ));
}

#[test]
fn crafted_crc32c_adversarial_cfgm_vectors_all_fail_closed() {
    let vocab = test_vocab();
    let g = CompiledGrammar::compile_json_schema(
        r#"{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"],"additionalProperties":false}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    let valid = g.to_cfgm_bytes(&vocab).unwrap();

    // 1. Truncated header
    assert_eq!(
        CompiledArtifact::from_cfgm_bytes(&valid[..64], None, None).unwrap_err(),
        CacheError::Truncated
    );

    // 2. Bad magic
    let mut bad_magic = valid.clone();
    bad_magic[0..4].copy_from_slice(b"NOPE");
    assert_eq!(
        CompiledArtifact::from_cfgm_bytes(&bad_magic, None, None).unwrap_err(),
        CacheError::BadMagic
    );

    // 3. Unsupported version (u16)
    let mut bad_ver = valid.clone();
    bad_ver[4..6].copy_from_slice(&99u16.to_le_bytes());
    resign_cfgm_crcs(&mut bad_ver);
    assert_eq!(
        CompiledArtifact::from_cfgm_bytes(&bad_ver, None, None).unwrap_err(),
        CacheError::UnsupportedVersion(99)
    );

    // 4. Unsupported flags
    let mut bad_flags = valid.clone();
    bad_flags[6..8].copy_from_slice(&0x0080u16.to_le_bytes());
    resign_cfgm_crcs(&mut bad_flags);
    assert_eq!(
        CompiledArtifact::from_cfgm_bytes(&bad_flags, None, None).unwrap_err(),
        CacheError::UnsupportedFlags(0x0080)
    );

    // 5. Endian mismatch
    let mut bad_endian = valid.clone();
    bad_endian[8] = 1;
    resign_cfgm_crcs(&mut bad_endian);
    assert_eq!(
        CompiledArtifact::from_cfgm_bytes(&bad_endian, None, None).unwrap_err(),
        CacheError::EndianMismatch(1)
    );

    // 6. Non-zero reserved bytes
    let mut bad_res = valid.clone();
    bad_res[9] = 1;
    resign_cfgm_crcs(&mut bad_res);
    assert!(matches!(
        CompiledArtifact::from_cfgm_bytes(&bad_res, None, None),
        Err(CacheError::CorruptPayload(_))
    ));

    // 7. Trailing garbage (without updating payload_len -> mismatch, and with updated payload_len -> trailing bytes)
    let mut trailing = valid.clone();
    trailing.extend_from_slice(&[0u8; 64]);
    resign_cfgm_crcs(&mut trailing);
    assert!(matches!(
        CompiledArtifact::from_cfgm_bytes(&trailing, None, None),
        Err(CacheError::CorruptPayload(_))
    ));
    let new_plen = (trailing.len() - 128) as u64;
    trailing[112..120].copy_from_slice(&new_plen.to_le_bytes());
    resign_cfgm_crcs(&mut trailing);
    assert!(matches!(
        CompiledArtifact::from_cfgm_bytes(&trailing, None, None),
        Err(CacheError::CorruptPayload(_))
    ));

    // 8. Checksum mismatch on 1-bit flip
    let mut flipped = valid.clone();
    flipped[200] ^= 0x01;
    assert_eq!(
        CompiledArtifact::from_cfgm_bytes(&flipped, None, None).unwrap_err(),
        CacheError::ChecksumMismatch
    );

    // 9. vocab_size > 2_000_000 with valid CRC
    let mut huge_v = valid.clone();
    huge_v[76..80].copy_from_slice(&2_000_001u32.to_le_bytes());
    resign_cfgm_crcs(&mut huge_v);
    assert!(matches!(
        CompiledArtifact::from_cfgm_bytes(&huge_v, None, None),
        Err(CacheError::CorruptPayload(_))
    ));

    // 10. Overlapping sections in section directory with valid CRC
    let mut overlap = valid.clone();
    let trie_off = u64::from_le_bytes(overlap[132..140].try_into().unwrap());
    overlap[148..156].copy_from_slice(&trie_off.to_le_bytes()); // BITS offset = TRIE offset
    resign_cfgm_crcs(&mut overlap);
    assert!(matches!(
        CompiledArtifact::from_cfgm_bytes(&overlap, None, None),
        Err(CacheError::CorruptPayload(_))
    ));

    // 11. Forged cyclic trie node with valid CRC
    let mut cyc = valid.clone();
    let t_off = u64::from_le_bytes(cyc[132..140].try_into().unwrap()) as usize;
    let num_nodes = u32::from_le_bytes(cyc[t_off..t_off + 4].try_into().unwrap()) as usize;
    let pref_len = u32::from_le_bytes(cyc[t_off + 4..t_off + 8].try_into().unwrap()) as usize;
    let child_len = u32::from_le_bytes(cyc[t_off + 8..t_off + 12].try_into().unwrap()) as usize;
    let child_targets_off = t_off + 20 + num_nodes * 24 + pref_len + child_len;
    cyc[child_targets_off..child_targets_off + 4].copy_from_slice(&0u32.to_le_bytes()); // point child to root 0!
    resign_cfgm_crcs(&mut cyc);
    assert!(matches!(
        CompiledArtifact::from_cfgm_bytes(&cyc, None, None),
        Err(CacheError::CorruptPayload(_))
    ));

    // 12. Forged token byte inside TRIE fails SHA-256 re-derivation (VocabMismatch)
    let mut bad_tok = valid.clone();
    let t_len = u32::from_le_bytes(bad_tok[140..144].try_into().unwrap()) as usize;
    bad_tok[t_off + t_len - 1] ^= 0xFF;
    resign_cfgm_crcs(&mut bad_tok);
    assert!(matches!(
        CompiledArtifact::from_cfgm_bytes(&bad_tok, None, None),
        Err(CacheError::VocabMismatch | CacheError::CorruptPayload(_))
    ));

    // 13. Unsorted/duplicate sparse word indices and trailing bits past vocab_size
    let tiny_vocab = VocabIndex::from_byte_tokens(&[b"<eos>".to_vec(), b"a".to_vec()], 0).unwrap();
    let mut bad_sparse = Vec::new();
    bad_sparse.extend_from_slice(&1u32.to_le_bytes()); // unique_rows = 1
    bad_sparse.extend_from_slice(&0u32.to_le_bytes()); // state 0 -> row 0
    bad_sparse.push(2u8); // SPARSE
    bad_sparse.extend_from_slice(&1u32.to_le_bytes()); // nnz = 1
    bad_sparse.extend_from_slice(&0u32.to_le_bytes()); // word_idx = 0
    bad_sparse.extend_from_slice(&u64::MAX.to_le_bytes()); // trailing bits past vocab_size=2!
    let bad_trail_cfgm = build_crafted_cfgm(
        tiny_vocab.sha256(),
        [0u8; 32],
        2,
        0,
        1,
        1,
        0,
        64,
        16,
        0x0001,
        &[],
        &bad_sparse,
        &[],
        &[],
    );
    assert!(matches!(
        CompiledGrammar::from_cfgm_bytes_with_vocab(&bad_trail_cfgm, &tiny_vocab, None),
        Err(CacheError::CorruptPayload(_))
    ));

    // Duplicate sparse word indices (0, 0) on V=128 (stride=2)
    let v128 = VocabIndex::synthetic_bpe(128).unwrap();
    let mut dup_sparse = Vec::new();
    dup_sparse.extend_from_slice(&1u32.to_le_bytes());
    dup_sparse.extend_from_slice(&0u32.to_le_bytes());
    dup_sparse.push(2u8); // SPARSE
    dup_sparse.extend_from_slice(&2u32.to_le_bytes()); // nnz = 2
    dup_sparse.extend_from_slice(&0u32.to_le_bytes());
    dup_sparse.extend_from_slice(&1u64.to_le_bytes());
    dup_sparse.extend_from_slice(&0u32.to_le_bytes()); // duplicate index 0!
    dup_sparse.extend_from_slice(&2u64.to_le_bytes());
    let dup_cfgm = build_crafted_cfgm(
        v128.sha256(),
        [0u8; 32],
        128,
        0,
        1,
        2,
        0,
        64,
        16,
        0x0001,
        &[],
        &dup_sparse,
        &[],
        &[],
    );
    assert!(matches!(
        CompiledGrammar::from_cfgm_bytes_with_vocab(&dup_cfgm, &v128, None),
        Err(CacheError::CorruptPayload(_))
    ));

    // 14. Forged max_stack_depth > 2048 and forged min_stack_need
    let mut bad_depth = valid.clone();
    bad_depth[100..102].copy_from_slice(&3_000u16.to_le_bytes());
    resign_cfgm_crcs(&mut bad_depth);
    assert!(matches!(
        CompiledArtifact::from_cfgm_bytes(&bad_depth, None, None),
        Err(CacheError::CorruptPayload(_))
    ));

    let mut bad_need = valid.clone();
    let pdas_off = u64::from_le_bytes(bad_need[164..172].try_into().unwrap()) as usize;
    bad_need[pdas_off + 1..pdas_off + 3].copy_from_slice(&999u16.to_le_bytes());
    resign_cfgm_crcs(&mut bad_need);
    assert!(matches!(
        CompiledArtifact::from_cfgm_bytes(&bad_need, None, None),
        Err(CacheError::CorruptPayload(_))
    ));

    // 15. Section directory offsets past EOF (1 MiB and 2^63, 64-byte aligned, valid CRC-32C)
    //     for all four sections (TRIE, BITS, PDAS, INIT) must return Err(Truncated) without panicking.
    for sec_idx in 0..4usize {
        for bad_off in [1_048_576u64, 1u64 << 63, !63u64] {
            let mut crafted = valid.clone();
            let off_pos = 128 + sec_idx * 16 + 4;
            crafted[off_pos..off_pos + 8].copy_from_slice(&bad_off.to_le_bytes());
            resign_cfgm_crcs(&mut crafted);
            assert_eq!(
                CompiledArtifact::from_cfgm_bytes(&crafted, None, None).unwrap_err(),
                CacheError::Truncated,
                "standalone load must return Truncated for section {sec_idx} offset {bad_off}"
            );
            assert_eq!(
                CompiledArtifact::from_cfgm_bytes_with_budget(
                    &crafted,
                    None,
                    None,
                    DEFAULT_MAX_CFGM_DECODED_BYTES
                )
                .unwrap_err(),
                CacheError::Truncated
            );
            assert_eq!(
                CompiledGrammar::from_cfgm_bytes_with_vocab(&crafted, &vocab, None).unwrap_err(),
                CacheError::Truncated,
                "with-vocab load must return Truncated for section {sec_idx} offset {bad_off}"
            );
            assert_eq!(
                CompiledGrammar::from_cfgm_bytes_with_vocab_and_budget(
                    &crafted,
                    &vocab,
                    None,
                    DEFAULT_MAX_CFGM_DECODED_BYTES
                )
                .unwrap_err(),
                CacheError::Truncated
            );
        }
    }
}
