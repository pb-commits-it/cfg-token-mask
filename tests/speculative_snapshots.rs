#![forbid(unsafe_code)]

//! Deterministic PDA compilation, O(1) fingerprinted persistent snapshots,
//! and speculative-decoding batch/tree lookahead tests.

use cfg_mask_core::{
    CompileLimits, CompiledGrammar, OwnedMaskState, SpeculativeNode, SpeculativeTree, StepError,
    VocabIndex, DEFAULT_MAX_SPECULATIVE_MASK_BYTES,
};
use proptest::prelude::*;
use sha2::{Digest, Sha256};
use std::sync::Arc;

fn byte_vocab_with_fragments() -> VocabIndex {
    let mut tokens = vec![b"<eos>".to_vec()];
    for b in 0u8..=255 {
        tokens.push(vec![b]);
    }
    for &frag in &[
        b"{\"k\":".as_slice(),
        b"\"kind\":",
        b"\"ok\"",
        b"\"err\"",
        b"123",
        b"456",
        b"true",
        b"false",
        b"null",
    ] {
        tokens.push(frag.to_vec());
    }
    VocabIndex::from_byte_tokens(&tokens, 0).unwrap()
}

fn find_tok(vocab: &VocabIndex, bytes: &[u8]) -> u32 {
    (0..vocab.vocab_size() as u32)
        .find(|&t| vocab.token_bytes(t) == Some(bytes))
        .expect("token must exist")
}

#[test]
fn compilation_is_byte_identical_across_sixteen_runs() {
    let vocab = byte_vocab_with_fragments();
    let schema = r##"{
      "$defs": {
        "Node": {
          "type": "object",
          "properties": {
            "kind": { "enum": ["ok", "err"] },
            "val": { "anyOf": [{ "type": "integer", "minimum": 0, "maximum": 999 }, { "type": "string", "minLength": 1, "maxLength": 4 }] },
            "next": { "anyOf": [{ "$ref": "#/$defs/Node" }, { "type": "null" }] }
          },
          "required": ["kind", "val", "next"],
          "additionalProperties": false
        }
      },
      "$ref": "#/$defs/Node"
    }"##;
    let ebnf = r#"
      root ::= expr ;
      expr ::= term (("+" | "-") term)* ;
      term ::= factor (("*" | "/") factor)* ;
      factor ::= [0-9]+ | "(" expr ")" ;
    "#;

    let mut schema_fp = None;
    let mut schema_cache_sha = None;
    let mut ebnf_fp = None;
    let mut ebnf_cache_sha = None;

    for _ in 0..16 {
        let g_s = CompiledGrammar::compile_json_schema(schema, &vocab, CompileLimits::default())
            .expect("compile schema");
        let fp_s = g_s.pda_fingerprint();
        let sha_s: [u8; 32] = Sha256::digest(g_s.to_cache_bytes()).into();
        if let Some(prev) = schema_fp {
            assert_eq!(
                fp_s, prev,
                "JSON Schema pda_fingerprint must be deterministic"
            );
        } else {
            schema_fp = Some(fp_s);
        }
        if let Some(prev) = schema_cache_sha {
            assert_eq!(
                sha_s, prev,
                "JSON Schema CTMK serialization must be byte-identical across runs"
            );
        } else {
            schema_cache_sha = Some(sha_s);
        }

        let g_e = CompiledGrammar::compile_ebnf(ebnf, &vocab, CompileLimits::default())
            .expect("compile ebnf");
        let fp_e = g_e.pda_fingerprint();
        let sha_e: [u8; 32] = Sha256::digest(g_e.to_cache_bytes()).into();
        if let Some(prev) = ebnf_fp {
            assert_eq!(fp_e, prev, "EBNF pda_fingerprint must be deterministic");
        } else {
            ebnf_fp = Some(fp_e);
        }
        if let Some(prev) = ebnf_cache_sha {
            assert_eq!(
                sha_e, prev,
                "EBNF CTMK serialization must be byte-identical across runs"
            );
        } else {
            ebnf_cache_sha = Some(sha_e);
        }
    }
}

#[test]
fn ctmk_roundtrip_preserves_fingerprint_and_snapshot_restore() {
    let vocab = byte_vocab_with_fragments();
    let schema = r#"{"type":"object","properties":{"k":{"type":"integer"}},"required":["k"],"additionalProperties":false}"#;
    let g1 =
        CompiledGrammar::compile_json_schema(schema, &vocab, CompileLimits::default()).unwrap();
    let bytes = g1.to_cache_bytes();
    let g2 = CompiledGrammar::from_cache_bytes(&bytes, vocab.sha256()).unwrap();
    assert_eq!(g1.pda_fingerprint(), g2.pda_fingerprint());

    let mut s1 = g1.new_state();
    let tok_open = find_tok(&vocab, b"{\"k\":");
    s1.advance_token(tok_open).unwrap();
    let snap = s1.snapshot();

    let mut s2 = g2.new_state();
    s2.restore(&snap)
        .expect("snapshot from identical CTMK-loaded grammar must restore");

    let mut m1 = vec![0u64; g1.bitset_stride_u64()];
    let mut m2 = vec![0u64; g2.bitset_stride_u64()];
    s1.write_valid_bitmask(&mut m1);
    s2.write_valid_bitmask(&mut m2);
    assert_eq!(m1, m2);
}

#[test]
fn snapshot_branching_and_cross_grammar_or_limit_mismatch_rejected() {
    let vocab = byte_vocab_with_fragments();
    let schema_a = r#"{"type":"object","properties":{"k":{"anyOf":[{"type":"integer"},{"type":"boolean"}]}},"required":["k"],"additionalProperties":false}"#;
    let schema_b = r#"{"type":"object","properties":{"k":{"type":"string"}},"required":["k"],"additionalProperties":false}"#;

    let ga = Arc::new(
        CompiledGrammar::compile_json_schema(schema_a, &vocab, CompileLimits::default()).unwrap(),
    );
    let gb =
        CompiledGrammar::compile_json_schema(schema_b, &vocab, CompileLimits::default()).unwrap();
    let ga_diff_lim = CompiledGrammar::compile_json_schema(
        schema_a,
        &vocab,
        CompileLimits {
            max_stack_depth: 64,
            ..CompileLimits::default()
        },
    )
    .unwrap();
    assert_ne!(ga.pda_fingerprint(), gb.pda_fingerprint());
    assert_ne!(ga.pda_fingerprint(), ga_diff_lim.pda_fingerprint());

    let mut st = OwnedMaskState::new(Arc::clone(&ga));
    assert!(Arc::ptr_eq(&st.grammar_arc(), &ga));
    let tok_open = find_tok(&vocab, b"{\"k\":");
    let tok_123 = find_tok(&vocab, b"123");
    let tok_true = find_tok(&vocab, b"true");
    let tok_close = 1 + b'}' as u32;

    st.advance_token(tok_open).unwrap();
    let branch_point = st.snapshot();

    // Branch 1: integer path to EOS
    st.advance_token(tok_123).unwrap();
    st.advance_token(tok_close).unwrap();
    assert!(st.advance_token(ga.eos_token_id()).unwrap());
    assert!(st.is_terminated());

    // Restore branch point and take boolean path
    st.restore(&branch_point).unwrap();
    assert!(!st.is_terminated());
    st.advance_token(tok_true).unwrap();
    st.advance_token(tok_close).unwrap();
    assert!(st.advance_token(ga.eos_token_id()).unwrap());

    // Cross-grammar and different-limit restore must fail closed
    let mut sb = gb.new_state();
    assert_eq!(
        sb.restore(&branch_point),
        Err(StepError::SnapshotGrammarMismatch)
    );
    let mut slim = ga_diff_lim.new_state();
    assert_eq!(
        slim.restore(&branch_point),
        Err(StepError::SnapshotGrammarMismatch)
    );

    // Direct snapshot masking helper rejects wrong grammar
    let mut logits = vec![0.0f32; vocab.vocab_size()];
    assert_eq!(
        gb.apply_logit_mask_snapshot_f32(&branch_point, &mut logits),
        Err(StepError::SnapshotGrammarMismatch)
    );
    let mut words = vec![0u64; gb.bitset_stride_u64()];
    assert_eq!(
        gb.write_valid_bitmask_snapshot(&branch_point, &mut words),
        Err(StepError::SnapshotGrammarMismatch)
    );
}

#[test]
fn deep_persistent_stack_iterative_drop_is_safe_at_2048_depth() {
    let mut tokens = vec![
        b"<eos>".to_vec(),
        b"(".to_vec(),
        b")".to_vec(),
        b"x".to_vec(),
    ];
    let vocab = VocabIndex::from_byte_tokens(&tokens, 0).unwrap();
    tokens.clear();
    let ebnf = r#"s ::= "(" s ")" | "x" ;"#;
    let lim = CompileLimits {
        max_stack_depth: 2_048,
        ..CompileLimits::default()
    };
    let g = CompiledGrammar::compile_ebnf(ebnf, &vocab, lim).unwrap();
    let mut st = g.new_state();
    let mut snaps = Vec::with_capacity(2_040);
    for _ in 0..2_040 {
        st.advance_token(1).unwrap(); // "("
        snaps.push(st.snapshot());
    }
    st.advance_token(3).unwrap(); // "x"
    for _ in 0..2_040 {
        st.advance_token(2).unwrap(); // ")"
    }
    assert!(st.advance_token(0).unwrap());
    // Dropping all 2,040 deep persistent snapshots must not overflow native call stack.
    drop(snaps);
    drop(st);
}

#[test]
fn accept_batch_and_atomic_match_sequential_advance() {
    let vocab = byte_vocab_with_fragments();
    let schema = r#"{"type":"object","properties":{"k":{"type":"integer"}},"required":["k"],"additionalProperties":false}"#;
    let g = CompiledGrammar::compile_json_schema(schema, &vocab, CompileLimits::default()).unwrap();

    let tok_open = find_tok(&vocab, b"{\"k\":");
    let tok_123 = find_tok(&vocab, b"123");
    let tok_bad = find_tok(&vocab, b"\"ok\"");
    let tok_close = 1 + b'}' as u32;
    let eos = g.eos_token_id();

    // Partial accept_batch stops at first bad token while keeping valid prefix committed.
    let mut st = g.new_state();
    let res = st
        .accept_batch(&[tok_open, tok_123, tok_bad, tok_close])
        .unwrap();
    assert_eq!(res.accepted, 2);
    assert!(!res.reached_eos);
    assert_eq!(
        res.first_error,
        Some(StepError::DisallowedToken { token_id: tok_bad })
    );

    // Remaining valid tokens finish cleanly.
    let res2 = st.accept_batch(&[tok_close, eos]).unwrap();
    assert_eq!(res2.accepted, 2);
    assert!(res2.reached_eos);
    assert_eq!(res2.first_error, None);
    assert!(st.is_terminated());

    // accept_batch_atomic rolls back completely on failure.
    let mut st_atomic = g.new_state();
    let before_snap = st_atomic.snapshot();
    let err = st_atomic
        .accept_batch_atomic(&[tok_open, tok_123, tok_bad])
        .unwrap_err();
    assert_eq!(err, StepError::DisallowedToken { token_id: tok_bad });
    let mut m_before = vec![0u64; g.bitset_stride_u64()];
    let mut m_after = vec![0u64; g.bitset_stride_u64()];
    g.write_valid_bitmask_snapshot(&before_snap, &mut m_before)
        .unwrap();
    st_atomic.write_valid_bitmask(&mut m_after);
    assert_eq!(m_before, m_after);

    assert_eq!(
        st_atomic.accept_batch_atomic(&[tok_open, tok_123, tok_close, eos]),
        Ok(true)
    );
    assert!(st_atomic.is_terminated());
}

#[test]
fn speculative_tree_lookahead_equivalence_and_validation() {
    let vocab = byte_vocab_with_fragments();
    let schema = r#"{"type":"object","properties":{"k":{"anyOf":[{"type":"integer"},{"type":"boolean"}]}},"required":["k"],"additionalProperties":false}"#;
    let g = CompiledGrammar::compile_json_schema(schema, &vocab, CompileLimits::default()).unwrap();

    let tok_open = find_tok(&vocab, b"{\"k\":");
    let tok_123 = find_tok(&vocab, b"123");
    let tok_true = find_tok(&vocab, b"true");
    let tok_bad = find_tok(&vocab, b"\"ok\"");
    let tok_close = 1 + b'}' as u32;
    let eos = g.eos_token_id();

    let mut base = g.new_state();
    base.advance_token(tok_open).unwrap();
    let base_snap = base.snapshot();

    // Tree rooted at current state:
    // 0: root (current state after `{"k":`)
    // 1: child of 0 via `123` (valid)
    // 2: child of 0 via `"ok"` (invalid)
    // 3: child of 1 via `}` (valid)
    // 4: child of 2 via `}` (invalid because parent 2 is invalid)
    // 5: child of 0 via `true` (valid)
    // 6: child of 5 via `}` (valid)
    let tree = SpeculativeTree::new(vec![
        SpeculativeNode {
            parent: None,
            token_id: None,
        },
        SpeculativeNode {
            parent: Some(0),
            token_id: Some(tok_123),
        },
        SpeculativeNode {
            parent: Some(0),
            token_id: Some(tok_bad),
        },
        SpeculativeNode {
            parent: Some(1),
            token_id: Some(tok_close),
        },
        SpeculativeNode {
            parent: Some(2),
            token_id: Some(tok_close),
        },
        SpeculativeNode {
            parent: Some(0),
            token_id: Some(tok_true),
        },
        SpeculativeNode {
            parent: Some(5),
            token_id: Some(tok_close),
        },
    ])
    .unwrap();

    let tree_mask = base.mask_speculative_tree(&tree).unwrap();
    assert_eq!(
        tree_mask.summary.node_valid,
        vec![true, true, false, true, false, true, true]
    );

    // Caller-buffer mask_speculative_tree_into matches bit-for-bit.
    let stride = g.bitset_stride_u64();
    let mut into_words = vec![u64::MAX; tree.len() * stride];
    let sum_into = base
        .mask_speculative_tree_into(&tree, &mut into_words)
        .unwrap();
    assert_eq!(sum_into.node_valid, tree_mask.summary.node_valid);
    assert_eq!(into_words, tree_mask.bitmasks);

    // Zero-intermediate apply_speculative_tree_logits_f32 agrees with bitmasks.
    let v = g.vocab_size();
    let mut logits_2d = vec![1.0f32; tree.len() * v];
    let sum_logits = base
        .apply_speculative_tree_logits_f32(&tree, &mut logits_2d)
        .unwrap();
    assert_eq!(sum_logits.node_valid, tree_mask.summary.node_valid);
    for ni in 0..tree.len() {
        let row_w = tree_mask.row(ni).unwrap();
        let row_l = &logits_2d[ni * v..(ni + 1) * v];
        for (ti, &lv) in row_l.iter().enumerate() {
            let allowed = ((row_w[ti >> 6] >> (ti & 63)) & 1) != 0;
            assert_eq!(lv.is_finite(), allowed, "mismatch at node {ni} token {ti}");
        }
    }

    // Winning branch O(1) commit via snapshot restore without re-stepping.
    let winner = tree_mask.snapshot(6).unwrap();
    base.restore(winner).unwrap();
    assert!(base.advance_token(eos).unwrap());

    // Original base_snap was unaffected by tree lookahead.
    base.restore(&base_snap).unwrap();
    assert!(!base.is_terminated());

    // Malformed trees fail closed.
    assert!(matches!(
        SpeculativeTree::new(vec![]),
        Err(StepError::InvalidSpeculativeTree(_))
    ));
    assert!(matches!(
        SpeculativeTree::new(vec![SpeculativeNode {
            parent: Some(0),
            token_id: None
        }]),
        Err(StepError::InvalidSpeculativeTree(_))
    ));
    assert!(matches!(
        SpeculativeTree::new(vec![
            SpeculativeNode {
                parent: None,
                token_id: None
            },
            SpeculativeNode {
                parent: Some(1),
                token_id: Some(tok_123)
            },
        ]),
        Err(StepError::InvalidSpeculativeTree(_))
    ));
    assert!(matches!(
        SpeculativeTree::new(vec![
            SpeculativeNode {
                parent: None,
                token_id: None
            },
            SpeculativeNode {
                parent: Some(2),
                token_id: Some(tok_123)
            },
            SpeculativeNode {
                parent: Some(0),
                token_id: Some(tok_true)
            },
        ]),
        Err(StepError::InvalidSpeculativeTree(_))
    ));

    // Byte-budget overflow (> 16 MiB) fails closed before allocation.
    let big_vocab = VocabIndex::synthetic_bpe(256_000).unwrap();
    let big_g = CompiledGrammar::compile_json_schema(
        r#"{"type":"integer"}"#,
        &big_vocab,
        CompileLimits::default(),
    )
    .unwrap();
    let big_stride_bytes = big_g.bitset_stride_u64() * 8;
    let over_nodes = (DEFAULT_MAX_SPECULATIVE_MASK_BYTES / big_stride_bytes) + 2;
    let mut over_vec = Vec::with_capacity(over_nodes);
    over_vec.push(SpeculativeNode {
        parent: None,
        token_id: None,
    });
    for _ in 1..over_nodes {
        over_vec.push(SpeculativeNode {
            parent: Some(0),
            token_id: Some(1 + b'1' as u32),
        });
    }
    let big_tree = SpeculativeTree::new(over_vec).unwrap();
    let big_st = big_g.new_state();
    assert!(matches!(
        big_st.mask_speculative_tree(&big_tree),
        Err(StepError::InvalidSpeculativeTree(_))
    ));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]
    #[test]
    fn prop_accept_batch_and_tree_match_sequential_stepping(
        seq in prop::collection::vec(0u32..266, 1..12)
    ) {
        let vocab = byte_vocab_with_fragments();
        let schema = r#"{"type":"object","properties":{"k":{"type":"integer"}},"required":["k"],"additionalProperties":false}"#;
        let g = CompiledGrammar::compile_json_schema(schema, &vocab, CompileLimits::default()).unwrap();

        let mut seq_state = g.new_state();
        let mut expected_accepted = 0usize;
        let mut expected_eos = false;
        let mut expected_err = None;
        for &tok in &seq {
            match seq_state.advance_token(tok) {
                Ok(false) => expected_accepted += 1,
                Ok(true) => {
                    expected_accepted += 1;
                    expected_eos = true;
                }
                Err(e) => {
                    expected_err = Some(e);
                    break;
                }
            }
        }

        let mut batch_state = g.new_state();
        let got = batch_state.accept_batch(&seq).unwrap();
        prop_assert_eq!(got.accepted, expected_accepted);
        prop_assert_eq!(got.reached_eos, expected_eos);
        prop_assert_eq!(got.first_error, expected_err);
        prop_assert_eq!(batch_state.is_terminated(), seq_state.is_terminated());

        let mut m1 = vec![0u64; g.bitset_stride_u64()];
        let mut m2 = vec![0u64; g.bitset_stride_u64()];
        seq_state.write_valid_bitmask(&mut m1);
        batch_state.write_valid_bitmask(&mut m2);
        prop_assert_eq!(m1, m2);

        // Linear speculative tree matches the same prefix validity.
        let mut nodes = Vec::with_capacity(seq.len() + 1);
        nodes.push(SpeculativeNode { parent: None, token_id: None });
        for (idx, &tok) in seq.iter().enumerate() {
            nodes.push(SpeculativeNode { parent: Some(idx), token_id: Some(tok) });
        }
        let tree = SpeculativeTree::new(nodes).unwrap();
        let root_st = g.new_state();
        let tm = root_st.mask_speculative_tree(&tree).unwrap();
        for k in 0..=seq.len() {
            prop_assert_eq!(tm.is_node_valid(k), k <= expected_accepted);
        }
    }
}
