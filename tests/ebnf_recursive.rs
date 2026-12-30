//! Recursive EBNF pushdown conformance suite: 10,000 random masked walks and CTMK\x01 cache validation.

use cfg_mask_core::{
    CacheError, CompileError, CompileLimits, CompiledGrammar, StepError, VocabIndex,
};

fn build_bpe_vocab() -> VocabIndex {
    let mut tokens: Vec<Vec<u8>> = Vec::new();
    tokens.push(b"<eos>".to_vec());
    for b in 0u8..=127 {
        tokens.push(vec![b]);
    }
    for fused in [
        &b"(+"[..],
        b"(-",
        b"(*",
        b"((",
        b"))",
        b") ",
        b" (",
        b")+(",
        b"12",
        b"345",
        b"x1",
        b" + ",
        b" * ",
        b"(add ",
        b"(mul ",
        b" 42)",
        b")) ",
        b"0)",
        b"(x)",
    ] {
        tokens.push(fused.to_vec());
    }
    VocabIndex::from_byte_tokens(&tokens, 0).expect("valid BPE vocab")
}

fn verify_balanced_arith(s: &str) -> bool {
    fn parse_expr(b: &[u8], i: &mut usize) -> bool {
        if !parse_term(b, i) {
            return false;
        }
        while *i < b.len() && (b[*i] == b'+' || b[*i] == b'-') {
            *i += 1;
            if !parse_term(b, i) {
                return false;
            }
        }
        true
    }
    fn parse_term(b: &[u8], i: &mut usize) -> bool {
        if !parse_factor(b, i) {
            return false;
        }
        while *i < b.len() && (b[*i] == b'*' || b[*i] == b'/') {
            *i += 1;
            if !parse_factor(b, i) {
                return false;
            }
        }
        true
    }
    fn parse_factor(b: &[u8], i: &mut usize) -> bool {
        if *i >= b.len() {
            return false;
        }
        if b[*i] == b'(' {
            *i += 1;
            if !parse_expr(b, i) || *i >= b.len() || b[*i] != b')' {
                return false;
            }
            *i += 1;
            true
        } else if b[*i].is_ascii_digit() {
            while *i < b.len() && b[*i].is_ascii_digit() {
                *i += 1;
            }
            true
        } else {
            false
        }
    }
    let bytes = s.as_bytes();
    let mut idx = 0;
    parse_expr(bytes, &mut idx) && idx == bytes.len()
}

fn verify_sexpr(s: &str) -> bool {
    fn skip_ws(b: &[u8], i: &mut usize) {
        while *i < b.len() && b[*i] == b' ' {
            *i += 1;
        }
    }
    fn parse_node(b: &[u8], i: &mut usize) -> bool {
        if *i >= b.len() {
            return false;
        }
        if b[*i] == b'(' {
            *i += 1;
            skip_ws(b, i);
            if !parse_node(b, i) {
                return false;
            }
            loop {
                let save = *i;
                if *i < b.len() && b[*i] == b' ' {
                    skip_ws(b, i);
                    if *i < b.len() && b[*i] != b')' {
                        if !parse_node(b, i) {
                            return false;
                        }
                        continue;
                    }
                    *i = save;
                }
                break;
            }
            skip_ws(b, i);
            if *i >= b.len() || b[*i] != b')' {
                return false;
            }
            *i += 1;
            true
        } else if b[*i].is_ascii_alphanumeric() {
            while *i < b.len() && b[*i].is_ascii_alphanumeric() {
                *i += 1;
            }
            true
        } else {
            false
        }
    }
    let bytes = s.as_bytes();
    let mut idx = 0;
    parse_node(bytes, &mut idx) && idx == bytes.len()
}

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[test]
fn ten_thousand_random_masked_walks_on_recursive_arith_and_sexpr_have_zero_invalid_parses() {
    let vocab = build_bpe_vocab();
    let arith_ebnf = r#"
        expr   ::= term (("+" | "-") term)* ;
        term   ::= factor (("*" | "/") factor)* ;
        factor ::= [0-9]+ | "(" expr ")" ;
    "#;
    let sexpr_ebnf = r#"
        sexpr ::= atom | "(" " "* sexpr (" "+ sexpr)* " "* ")" ;
        atom  ::= [a-z0-9]+ ;
    "#;
    let lim = CompileLimits {
        max_stack_depth: 24,
        ..CompileLimits::default()
    };

    let g_arith = CompiledGrammar::compile_ebnf(arith_ebnf, &vocab, lim).expect("compile arith");
    let g_sexpr = CompiledGrammar::compile_ebnf(sexpr_ebnf, &vocab, lim).expect("compile sexpr");

    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let v = vocab.vocab_size();
    let mut logits = vec![0.0f32; v];
    let mut valid_ids = Vec::with_capacity(v);

    for walk in 0..10_000usize {
        let (grammar, is_arith) = if walk % 2 == 0 {
            (&g_arith, true)
        } else {
            (&g_sexpr, false)
        };
        let mut state = grammar.new_state();
        let mut out_bytes = Vec::new();
        let mut steps = 0usize;

        loop {
            for slot in &mut logits {
                *slot = ((xorshift64(&mut rng) & 0xFFFF) as f32) * (1.0 / 65535.0);
            }
            if steps >= 48 {
                logits[vocab.eos_token_id() as usize] += 10.0;
            }
            state.apply_logit_mask_f32(&mut logits);
            valid_ids.clear();
            for (tid, &val) in logits.iter().enumerate() {
                if val.is_finite() {
                    valid_ids.push(tid as u32);
                }
            }
            assert!(
                !valid_ids.is_empty(),
                "walk {walk} step {steps} hit dead-end!"
            );
            let mut best_id = valid_ids[0];
            for &tid in &valid_ids[1..] {
                if logits[tid as usize] > logits[best_id as usize] {
                    best_id = tid;
                }
            }
            if state
                .advance_token(best_id)
                .expect("masked token must advance")
            {
                break;
            }
            out_bytes.extend_from_slice(vocab.token_bytes(best_id).unwrap());
            steps += 1;
            assert!(steps < 512, "walk {walk} failed to terminate");
        }
        let text = std::str::from_utf8(&out_bytes).expect("valid UTF-8");
        if is_arith {
            assert!(
                verify_balanced_arith(text),
                "invalid arith trace on walk {walk}: {text:?}"
            );
        } else {
            assert!(
                verify_sexpr(text),
                "invalid sexpr trace on walk {walk}: {text:?}"
            );
        }
    }
}

#[test]
fn ctmk_cache_roundtrip_and_tamper_detection() {
    let vocab = build_bpe_vocab();
    let ebnf = r#"root ::= "(" root ")" | "x" ;"#;
    let grammar = CompiledGrammar::compile_ebnf(ebnf, &vocab, CompileLimits::default()).unwrap();
    let bytes = grammar.to_cache_bytes();
    assert_eq!(&bytes[0..4], b"CTMK");
    assert_eq!(bytes[4], 1);

    let mut bad_sha = vocab.sha256();
    bad_sha[0] ^= 0xFF;
    assert_eq!(
        CompiledGrammar::from_cache_bytes(&bytes, bad_sha).unwrap_err(),
        CacheError::VocabMismatch
    );

    let mut tampered = bytes.clone();
    let last = tampered.len() - 1;
    tampered[last] ^= 0x01;
    assert_eq!(
        CompiledGrammar::from_cache_bytes(&tampered, vocab.sha256()).unwrap_err(),
        CacheError::ChecksumMismatch
    );

    let loaded = CompiledGrammar::from_cache_bytes(&bytes, vocab.sha256()).expect("valid cache");
    let mut w1 = vec![0u64; vocab.vocab_size().div_ceil(64)];
    let mut w2 = vec![0u64; vocab.vocab_size().div_ceil(64)];
    grammar.new_state().write_valid_bitmask(&mut w1);
    loaded.new_state().write_valid_bitmask(&mut w2);
    assert_eq!(w1, w2);
}

#[test]
fn unguarded_cycle_is_rejected_at_compile_time() {
    let vocab = build_bpe_vocab();
    let err =
        CompiledGrammar::compile_ebnf("a ::= b ; b ::= a ;", &vocab, CompileLimits::default())
            .unwrap_err();
    assert!(matches!(
        err,
        CompileError::UnguardedRecursion(_) | CompileError::UnproductiveGrammar(_)
    ));
}

#[test]
fn pda_config_overflow_surfaces_explicit_error_instead_of_silent_truncation() {
    let vocab = build_bpe_vocab();
    let ambig = r#"
        root ::= b1 | b2 ;
        b1   ::= "(" root ")" | "x" ;
        b2   ::= "(" root "]" | "x" ;
    "#;
    let grammar =
        CompiledGrammar::compile_ebnf(ambig, &vocab, CompileLimits::default()).expect("compile");
    let mut state = grammar.new_state();
    let open_paren_tid = 1 + (b'(' as u32);
    for step in 1..=8 {
        assert_eq!(
            state.advance_token(open_paren_tid),
            Ok(false),
            "step {step} ({} configs) must succeed",
            1usize << step
        );
    }
    let ninth = state.advance_token(open_paren_tid);
    assert_eq!(ninth, Err(StepError::ConfigLimitExceeded { limit: 256 }));

    let mut wide = String::from("root ::= r0");
    for i in 1..260 {
        wide.push_str(&format!(" | r{i}"));
    }
    wide.push_str(" ;\n");
    for i in 0..260 {
        wide.push_str(&format!("r{i} ::= \"(\" r{i} \")\" | \"x\" ;\n"));
    }
    assert_eq!(
        CompiledGrammar::compile_ebnf(&wide, &vocab, CompileLimits::default()).unwrap_err(),
        CompileError::AmbiguityLimitExceeded { limit: 256 }
    );
}

#[test]
fn exponential_nonconsuming_call_dag_terminates_in_milliseconds() {
    let vocab = build_bpe_vocab();
    let make_fib_dag = |n: usize| -> String {
        let mut s = String::from("root ::= r0 ;\n");
        for i in 0..n {
            s.push_str(&format!("r{i} ::= r{} | r{} ;\n", i + 1, i + 2));
        }
        s.push_str(&format!("r{n} ::= \"x\" ;\n"));
        s.push_str(&format!("r{} ::= \"y\" ;\n", n + 1));
        s
    };

    let t22 = std::time::Instant::now();
    let err22 = CompiledGrammar::compile_ebnf(&make_fib_dag(22), &vocab, CompileLimits::default())
        .unwrap_err();
    assert_eq!(err22, CompileError::AmbiguityLimitExceeded { limit: 256 });
    assert!(t22.elapsed() < std::time::Duration::from_secs(5));

    let t60 = std::time::Instant::now();
    let err60 = CompiledGrammar::compile_ebnf(&make_fib_dag(60), &vocab, CompileLimits::default())
        .unwrap_err();
    assert_eq!(err60, CompileError::AmbiguityLimitExceeded { limit: 256 });
    assert!(t60.elapsed() < std::time::Duration::from_secs(5));
}

#[test]
fn deep_ebnf_parentheses_rejected_cleanly() {
    let vocab = build_bpe_vocab();
    let deep = format!("root ::= {}\"x\"{} ;", "(".repeat(300), ")".repeat(300));
    let err = CompiledGrammar::compile_ebnf(&deep, &vocab, CompileLimits::default())
        .map(|g| g.num_pda_states())
        .expect_err("deep EBNF parens must fail closed before native stack overflow");
    assert!(matches!(err, CompileError::EbnfSyntax(_)));
}

#[test]
fn forged_ctmk_cache_with_recomputed_crc32c_is_rejected() {
    fn crc32c(buf: &[u8]) -> u32 {
        let mut crc = !0u32;
        for &b in buf[0..84].iter().chain(&buf[88..]) {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = 0u32.wrapping_sub(crc & 1);
                crc = (crc >> 1) ^ (0x82F6_3B78 & mask);
            }
        }
        !crc
    }

    let vocab = build_bpe_vocab();
    let grammar =
        CompiledGrammar::compile_ebnf("root ::= \"x\" ;", &vocab, CompileLimits::default())
            .unwrap();
    let mut forged = grammar.to_cache_bytes();

    // Locate `max_stack_depth` right after 128B header + 64B-aligned bitsets + eos(4) + root(4) + max_dfa(4)
    let num_states = u32::from_le_bytes(forged[76..80].try_into().unwrap()) as usize;
    let stride = u32::from_le_bytes(forged[80..84].try_into().unwrap()) as usize;
    let padded_bitsets = (num_states * stride * 8).div_ceil(64) * 64;
    let max_stack_off = 128 + padded_bitsets + 12;
    // Forge max_stack_depth = 60,000 and recompute valid CRC-32C
    forged[max_stack_off..max_stack_off + 2].copy_from_slice(&60_000u16.to_le_bytes());
    let new_crc = crc32c(&forged);
    forged[84..88].copy_from_slice(&new_crc.to_le_bytes());

    let res = CompiledGrammar::from_cache_bytes(&forged, vocab.sha256());
    assert!(
        matches!(res, Err(CacheError::CorruptPayload(_))),
        "forged CTMK cache with excessive max_stack_depth must be rejected, got {res:?}"
    );

    // Also forge corrupt `min_stack_need` (set to 99 on a state with valid max_stack_depth = 512) + valid CRC-32C:
    let mut forged_need = grammar.to_cache_bytes();
    let state0_min_need_off = 128 + padded_bitsets + 22 + 1;
    forged_need[state0_min_need_off..state0_min_need_off + 2].copy_from_slice(&99u16.to_le_bytes());
    let crc2 = crc32c(&forged_need);
    forged_need[84..88].copy_from_slice(&crc2.to_le_bytes());
    assert!(matches!(
        CompiledGrammar::from_cache_bytes(&forged_need, vocab.sha256()),
        Err(CacheError::CorruptPayload(_))
    ));

    // Also forge `max_dfa_states = 1` (< `num_states = 2`) with valid CRC-32C -> must be rejected:
    let mut forged_dfa_cap = grammar.to_cache_bytes();
    let max_dfa_off = 128 + padded_bitsets + 8;
    forged_dfa_cap[max_dfa_off..max_dfa_off + 4].copy_from_slice(&1u32.to_le_bytes());
    let crc3 = crc32c(&forged_dfa_cap);
    forged_dfa_cap[84..88].copy_from_slice(&crc3.to_le_bytes());
    assert!(matches!(
        CompiledGrammar::from_cache_bytes(&forged_dfa_cap, vocab.sha256()),
        Err(CacheError::CorruptPayload(_))
    ));

    // Regression: forging embedded token_data byte + valid CRC-32C must fail vocab SHA-256 re-derivation:
    let mut forged_tok = grammar.to_cache_bytes();
    let last_byte = forged_tok.len() - 1;
    forged_tok[last_byte] ^= 0x01;
    let crc4 = crc32c(&forged_tok);
    forged_tok[84..88].copy_from_slice(&crc4.to_le_bytes());
    assert_eq!(
        CompiledGrammar::from_cache_bytes(&forged_tok, vocab.sha256()).unwrap_err(),
        CacheError::VocabMismatch
    );
}
