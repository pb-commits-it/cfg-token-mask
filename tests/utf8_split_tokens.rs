//! UTF-8 split-token BPE trie and bounded byte-DFA conformance suite:
//! - 64-byte-aligned VocabIndex over byte-level BPE tokens with incomplete UTF-8 splits
//! - Multi-token emoji (U+1F980) and CJK (U+6F22) continuations across DFA + UTF-8 carry
//! - Overlong and surrogate UTF-8 rejection
//! - Linear-time bounded DFA state-explosion guard (`a{1,100000}` -> DfaStateLimitExceeded)

use cfg_mask_core::dfa::ByteDfa;
use cfg_mask_core::trie::{CacheAlignedTrieNode, Utf8Carry};
use cfg_mask_core::{CompileError, CompileLimits, VocabIndex};

#[test]
fn trie_nodes_are_64_byte_cache_line_aligned() {
    assert_eq!(std::mem::align_of::<CacheAlignedTrieNode>(), 64);
    assert_eq!(std::mem::size_of::<CacheAlignedTrieNode>(), 64);
}

#[test]
fn utf8_split_emoji_and_cjk_tokens_advance_and_reject_incomplete_close() {
    // 🦀 U+1F980 = [0xF0, 0x9F, 0xA6, 0x80]
    // 漢 U+6F22  = [0xE6, 0xBC, 0xA2]
    let tokens: Vec<Vec<u8>> = vec![
        b"<eos>".to_vec(),      // 0: EOS
        b"\"".to_vec(),         // 1: quote
        vec![0xF0, 0x9F],       // 2: first half of 🦀
        vec![0xA6, 0x80],       // 3: second half of 🦀
        vec![0xE6],             // 4: byte 1 of 漢
        vec![0xBC, 0xA2],       // 5: bytes 2..3 of 漢
        vec![0xED, 0xA0, 0x80], // 6: invalid UTF-16 surrogate U+D800
        vec![0xC0, 0xAF],       // 7: invalid overlong '/'
        b"ok".to_vec(),         // 8: ASCII
    ];
    let vocab = VocabIndex::from_byte_tokens(&tokens, 0).expect("valid vocab");
    assert_eq!(vocab.vocab_size(), 9);

    // Anchored string literal matching `^"[^"]+"$` (1+ valid non-quote Unicode chars inside quotes)
    let dfa = ByteDfa::compile_anchored(r#"^"[^"]+"$"#, CompileLimits::default())
        .expect("compile anchored regex");

    let s0 = dfa.start_state();
    let mask0 = dfa.valid_token_bitmask(s0, &vocab);
    // At start, only opening quote (token 1) can begin matching `^".+"$`
    assert_ne!(mask0[0] & (1 << 1), 0, "opening quote must be valid");
    assert_eq!(
        mask0[0] & (1 << 2),
        0,
        "bare emoji half before quote must be invalid"
    );

    // Step opening quote
    let s1 = dfa.advance_bytes(s0, &tokens[1]).expect("step quote");
    let mask1 = dfa.valid_token_bitmask(s1, &vocab);
    assert_ne!(
        mask1[0] & (1 << 2),
        0,
        "first half of emoji must be valid inside string"
    );
    assert_ne!(
        mask1[0] & (1 << 4),
        0,
        "first byte of CJK must be valid inside string"
    );
    assert_ne!(
        mask1[0] & (1 << 8),
        0,
        "ASCII 'ok' must be valid inside string"
    );
    assert_eq!(
        mask1[0] & (1 << 1),
        0,
        "empty string not allowed by .+ quantifier"
    );
    assert_eq!(
        mask1[0] & (1 << 6),
        0,
        "UTF-16 surrogate bytes must be rejected"
    );
    assert_eq!(
        mask1[0] & (1 << 7),
        0,
        "overlong UTF-8 bytes must be rejected"
    );

    // Step first half of 🦀: [0xF0, 0x9F]
    let s2 = dfa
        .advance_bytes(s1, &tokens[2])
        .expect("step emoji lead half");
    let carry = Utf8Carry::default()
        .feed_bytes(&tokens[2])
        .expect("valid prefix");
    assert!(
        !carry.is_complete(),
        "2 of 4 emoji bytes must leave incomplete UTF-8 carry"
    );

    let mask2 = dfa.valid_token_bitmask(s2, &vocab);
    // While mid-codepoint, closing quote (1) and ASCII (8) MUST be disallowed; second half (3) MUST be allowed!
    assert_ne!(
        mask2[0] & (1 << 3),
        0,
        "emoji continuation half must be allowed"
    );
    assert_eq!(
        mask2[0] & (1 << 1),
        0,
        "closing quote mid-emoji must be disallowed"
    );
    assert_eq!(mask2[0] & (1 << 8), 0, "ASCII mid-emoji must be disallowed");

    // Complete 🦀 with [0xA6, 0x80], then emit 漢 across [0xE6] + [0xBC, 0xA2], then close quote
    let s3 = dfa.advance_bytes(s2, &tokens[3]).expect("complete emoji");
    assert!(carry
        .feed_bytes(&tokens[3])
        .expect("complete carry")
        .is_complete());
    let s4 = dfa.advance_bytes(s3, &tokens[4]).expect("cjk byte 1");
    let mask4 = dfa.valid_token_bitmask(s4, &vocab);
    assert_eq!(
        mask4[0] & (1 << 1),
        0,
        "closing quote mid-CJK must be disallowed"
    );
    assert_ne!(
        mask4[0] & (1 << 5),
        0,
        "CJK continuation bytes must be allowed"
    );

    let s5 = dfa.advance_bytes(s4, &tokens[5]).expect("complete cjk");
    let s6 = dfa.advance_bytes(s5, &tokens[1]).expect("closing quote");
    assert!(
        dfa.is_accepting(s6),
        "completed UTF-8 string must be accepted"
    );
}

#[test]
fn bounded_repetition_state_explosion_returns_dfa_limit_error() {
    let err = ByteDfa::compile_anchored("a{1,100000}", CompileLimits::default())
        .expect_err("a{1,100000} must exceed default 65,536 DFA state cap");
    assert_eq!(err, CompileError::DfaStateLimitExceeded { limit: 65_536 });
}

#[test]
fn nested_quantifier_and_subset_explosion_return_dfa_limit_error() {
    let err_nested_mid = ByteDfa::compile_anchored("(a{1,80}){1,80}", CompileLimits::default())
        .map(|d| d.num_states())
        .expect_err("(a{1,80}){1,80} must trip cumulative subset memory cap");
    assert_eq!(
        err_nested_mid,
        CompileError::DfaStateLimitExceeded { limit: 65_536 }
    );

    let err_nested_big = ByteDfa::compile_anchored("(a{1,500}){1,500}", CompileLimits::default())
        .map(|d| d.num_states())
        .expect_err("(a{1,500}){1,500} must trip NFA state cap");
    assert_eq!(
        err_nested_big,
        CompileError::DfaStateLimitExceeded { limit: 65_536 }
    );

    let tight = CompileLimits {
        max_dfa_states: 1_024,
        ..CompileLimits::default()
    };
    let err_exp = ByteDfa::compile_anchored("[ab]*a[ab]{40}", tight)
        .map(|d| d.num_states())
        .expect_err("[ab]*a[ab]{40} must trip DFA state/subset cap");
    assert_eq!(
        err_exp,
        CompileError::DfaStateLimitExceeded { limit: 1_024 }
    );
}

#[test]
fn hf_tokenizer_bytelevel_detected_when_decoder_is_null_or_sequence() {
    let tok_null_decoder = br#"{
      "decoder": null,
      "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false },
      "model": {
        "type": "BPE",
        "vocab": { "<|eot_id|>": 0, "\u0120hello": 1, "\u010a": 2 }
      },
      "added_tokens": [{ "id": 0, "content": "<|eot_id|>", "special": true }]
    }"#;
    let v1 = VocabIndex::from_hf_tokenizer_json(tok_null_decoder).expect("parse null-decoder hf");
    assert_eq!(v1.token_bytes(1), Some(&b" hello"[..]));
    assert_eq!(v1.token_bytes(2), Some(&b"\n"[..]));

    let tok_seq = br#"{
      "decoder": { "type": "Sequence", "decoders": [{ "type": "Strip" }] },
      "pre_tokenizer": {
        "type": "Sequence",
        "pretokenizers": [{ "type": "Split" }, { "type": "ByteLevel" }]
      },
      "model": {
        "type": "BPE",
        "vocab": { "</s>": 0, "\u0120world": 1 }
      }
    }"#;
    let v2 = VocabIndex::from_hf_tokenizer_json(tok_seq).expect("parse sequence hf");
    assert_eq!(v2.token_bytes(1), Some(&b" world"[..]));
}

#[test]
fn unicode_range_lowering_exact_for_shared_lead_byte_splits() {
    let dfa_small =
        ByteDfa::compile_anchored(r"^[\u0801-\u0840]$", CompileLimits::default()).unwrap();
    for cp in 0x07F0u32..=0x0860 {
        let ch = char::from_u32(cp).unwrap();
        let mut buf = [0u8; 4];
        let bs = ch.encode_utf8(&mut buf).as_bytes();
        let accepted = dfa_small
            .advance_bytes(dfa_small.start_state(), bs)
            .is_some_and(|s| dfa_small.is_accepting(s));
        assert_eq!(accepted, (0x0801..=0x0840).contains(&cp), "cp=U+{cp:04X}");
    }
    // Reject invalid duplicated lead byte [0xE0, 0xE0, 0xA1, 0x80]
    assert!(dfa_small
        .advance_bytes(dfa_small.start_state(), &[0xE0, 0xE0, 0xA1, 0x80])
        .is_none());

    let dfa_cjk =
        ByteDfa::compile_anchored(r"^[\u4e00-\u9fa5]$", CompileLimits::default()).unwrap();
    for cp in [0x4DFFu32, 0x4E00, 0x9000, 0x903F, 0x9FA5, 0x9FA6] {
        let ch = char::from_u32(cp).unwrap();
        let mut buf = [0u8; 4];
        let bs = ch.encode_utf8(&mut buf).as_bytes();
        let accepted = dfa_cjk
            .advance_bytes(dfa_cjk.start_state(), bs)
            .is_some_and(|s| dfa_cjk.is_accepting(s));
        assert_eq!(accepted, (0x4E00..=0x9FA5).contains(&cp), "cp=U+{cp:04X}");
    }
    assert!(dfa_cjk
        .advance_bytes(dfa_cjk.start_state(), &[0xE9, 0xE9, 0x80, 0x80])
        .is_none());
}

#[test]
fn deep_regex_group_nesting_returns_clean_syntax_error() {
    let deep = format!("{}a{}", "(".repeat(300), ")".repeat(300));
    let err = ByteDfa::compile_anchored(&deep, CompileLimits::default())
        .map(|d| d.num_states())
        .expect_err("deep regex group nesting must fail closed before native stack overflow");
    assert!(matches!(err, CompileError::RegexSyntax(_)));
}

#[test]
fn regression_hf_tokenizer_u64_max_id_and_oversized_token_rejected() {
    // Regression: id = u64::MAX in tokenizer.json must return InvalidTokenizerJson without wrapping +1
    let bad_hf = br#"{"model":{"vocab":{"a":18446744073709551615}}}"#;
    assert!(VocabIndex::from_hf_tokenizer_json(bad_hf).is_err());

    // Regression: single token > 512 bytes must fail closed before deep trie recursion
    let huge_toks = vec![b"<eos>".to_vec(), vec![b'a'; 10_000]];
    assert!(VocabIndex::from_byte_tokens(&huge_toks, 0).is_err());
}

#[test]
fn regression_regex_mid_anchors_unknown_escapes_and_dot_line_terminators() {
    let lim = CompileLimits::default();
    assert!(matches!(
        ByteDfa::compile_json_pattern("a$|b", lim),
        Err(CompileError::RegexSyntax(_))
    ));
    assert!(matches!(
        ByteDfa::compile_json_pattern("^a|b$", lim),
        Err(CompileError::RegexSyntax(_))
    ));
    assert!(matches!(
        ByteDfa::compile_anchored(r"^\b$", lim),
        Err(CompileError::RegexSyntax(_))
    ));
    assert!(matches!(
        ByteDfa::compile_anchored(r"^\1$", lim),
        Err(CompileError::RegexSyntax(_))
    ));

    let dot = ByteDfa::compile_anchored("^.$", lim).unwrap();
    for forbidden in ["\n", "\r", "\u{2028}", "\u{2029}"] {
        let matched = dot
            .advance_bytes(dot.start_state(), forbidden.as_bytes())
            .is_some_and(|s| dot.is_accepting(s));
        assert!(
            !matched,
            "ECMA-262 '.' must reject line terminator {forbidden:?}"
        );
    }
    assert!(dot
        .advance_bytes(dot.start_state(), "a".as_bytes())
        .is_some_and(|s| dot.is_accepting(s)));
}
