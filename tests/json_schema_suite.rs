//! JSON Schema Draft 2020-12 conformance suite and 50,000 random 128K BPE masked walks.

use cfg_mask_core::{CompileLimits, CompiledGrammar, VocabIndex};
use serde_json::Value;

fn build_synthetic_128k_bpe_vocab() -> VocabIndex {
    let mut tokens: Vec<Vec<u8>> = Vec::with_capacity(128_000);
    tokens.push(b"<|eot_id|>".to_vec()); // 0 = EOS
    for b in 0u8..=255 {
        tokens.push(vec![b]);
    }
    let fragments: &[&[u8]] = &[
        b"{\"",
        b"\"}",
        b"\":",
        b"\": ",
        b"\",\"",
        b"\", \"",
        b":[",
        b"],\"",
        b"null",
        b"true",
        b"false",
        b"0",
        b"1",
        b"42",
        b"-1",
        b"2026",
        b"-12-",
        b"23",
        b"\"id\":",
        b"\"name\":",
        b"\"kind\":",
        b"\"next\":",
        b"\"items\":",
        b"\"tags\":",
        b"\"ok\"",
        b"\"err\"",
        b"\"val\":",
        b"}}",
        b"}]",
        b" [",
        b" {",
        b"\n  \"",
        b"\\n",
        b"\\\"",
        b"\\u0041",
        "\u{1F980}".as_bytes(),
        "\u{6F22}".as_bytes(),
        &[0xF0, 0x9F],
        &[0xA6, 0x80],
    ];
    for &frag in fragments {
        tokens.push(frag.to_vec());
    }
    let mut idx = 0u32;
    while tokens.len() < 128_000 {
        let s = match idx % 4 {
            0 => format!("tok_{idx}"),
            1 => format!("\"field_{idx}\""),
            2 => format!("{}", idx % 99_999),
            _ => format!(" w{:04x}", idx & 0xFFFF),
        };
        tokens.push(s.into_bytes());
        idx += 1;
    }
    VocabIndex::from_byte_tokens(&tokens, 0).expect("128K BPE vocab")
}

fn trace_instance_bytes(grammar: &CompiledGrammar, byte_tok_offset: u32, data: &[u8]) -> bool {
    let mut state = grammar.new_state();
    for &b in data {
        let tid = byte_tok_offset + b as u32;
        if state.advance_token(tid).is_err() {
            return false;
        }
    }
    state.advance_token(grammar.eos_token_id()) == Ok(true)
}

#[test]
fn draft2020_12_suite_positive_and_negative_vectors() {
    let mut base_tokens = vec![b"<eos>".to_vec()];
    for b in 0u8..=255 {
        base_tokens.push(vec![b]);
    }
    let vocab = VocabIndex::from_byte_tokens(&base_tokens, 0).unwrap();
    let suite_raw = include_str!("fixtures/json_schema_draft2020_12.json");
    let groups: Vec<Value> = serde_json::from_str(suite_raw).unwrap();

    for group in &groups {
        let desc = group["description"].as_str().unwrap();
        let schema_str = serde_json::to_string(&group["schema"]).unwrap();
        let grammar =
            CompiledGrammar::compile_json_schema(&schema_str, &vocab, CompileLimits::default())
                .unwrap_or_else(|e| panic!("failed to compile schema group '{desc}': {e}"));

        for tc in group["tests"].as_array().unwrap() {
            let tdesc = tc["description"].as_str().unwrap();
            let data = tc["data"].as_str().unwrap();
            let expected = tc["valid"].as_bool().unwrap();
            let got = trace_instance_bytes(&grammar, 1, data.as_bytes());
            assert_eq!(
                got, expected,
                "mismatch in '{desc}' -> '{tdesc}' on instance {data}: got {got}, expected {expected}"
            );
        }
    }
}

fn validate_generated_record(v: &Value) -> bool {
    let Some(obj) = v.as_object() else {
        return false;
    };
    let allowed = ["id", "name", "tags", "outcome", "next"];
    if !obj.keys().all(|k| allowed.contains(&k.as_str())) {
        return false;
    }
    let Some(id) = obj.get("id") else {
        return false;
    };
    if !(id.is_i64() || id.is_u64()) {
        return false;
    }
    let Some(name) = obj.get("name").and_then(Value::as_str) else {
        return false;
    };
    let nchars = name.chars().count();
    if !(1..=12).contains(&nchars) {
        return false;
    }

    let Some(tags) = obj.get("tags").and_then(Value::as_array) else {
        return false;
    };
    if !(1..=3).contains(&tags.len()) {
        return false;
    }
    for t in tags {
        let Some(ts) = t.as_str() else { return false };
        if ts.len() != 4 || !ts.bytes().all(|b| b.is_ascii_lowercase()) {
            return false;
        }
    }

    let Some(outcome) = obj.get("outcome").and_then(Value::as_object) else {
        return false;
    };
    match outcome.get("kind").and_then(Value::as_str) {
        Some("ok") => {
            if outcome.len() != 2
                || !matches!(outcome.get("code").and_then(Value::as_i64), Some(200 | 204))
            {
                return false;
            }
        }
        Some("err") => {
            if outcome.len() != 2 || !outcome.get("retry").is_some_and(Value::is_boolean) {
                return false;
            }
        }
        _ => return false,
    }

    match obj.get("next") {
        None | Some(Value::Null) => true,
        Some(child) => validate_generated_record(child),
    }
}

#[inline]
fn next_u64(rng: &mut u64) -> u64 {
    let mut x = *rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *rng = x;
    x
}

#[test]
fn fifty_thousand_random_logit_walks_over_128k_bpe_vocab_emit_100_percent_valid_json() {
    let vocab = build_synthetic_128k_bpe_vocab();
    assert_eq!(vocab.vocab_size(), 128_000);

    let schema = r##"{
      "$defs": {
        "Record": {
          "type": "object",
          "properties": {
            "id": { "type": "integer" },
            "name": { "type": "string", "minLength": 1, "maxLength": 12 },
            "tags": {
              "type": "array",
              "items": { "type": "string", "pattern": "^[a-z]{4}$" },
              "minItems": 1,
              "maxItems": 3
            },
            "outcome": {
              "anyOf": [
                {
                  "type": "object",
                  "properties": { "kind": { "const": "ok" }, "code": { "enum": [200, 204] } },
                  "required": ["kind", "code"],
                  "additionalProperties": false
                },
                {
                  "type": "object",
                  "properties": { "kind": { "const": "err" }, "retry": { "type": "boolean" } },
                  "required": ["kind", "retry"],
                  "additionalProperties": false
                }
              ]
            },
            "next": { "anyOf": [{ "$ref": "#/$defs/Record" }, { "type": "null" }] }
          },
          "required": ["id", "name", "tags", "outcome"],
          "additionalProperties": false
        }
      },
      "$ref": "#/$defs/Record"
    }"##;

    let lim = CompileLimits {
        max_stack_depth: 14,
        ..CompileLimits::default()
    };
    let grammar =
        CompiledGrammar::compile_json_schema(schema, &vocab, lim).expect("compile 128K schema");
    let stride = grammar.bitset_stride_u64();
    let mut bitmask = vec![0u64; stride];
    let mut rng = 0xD1B5_4A32_D192_ED03u64;

    for walk in 0..50_000usize {
        let mut state = grammar.new_state();
        let mut trace = Vec::with_capacity(128);
        let mut steps = 0usize;

        loop {
            state.write_valid_bitmask(&mut bitmask);
            let eos = grammar.eos_token_id();
            if steps >= 32 && (bitmask[eos as usize >> 6] & (1u64 << (eos & 63))) != 0 {
                assert!(state.advance_token(eos).unwrap());
                break;
            }
            let total_valid: u32 = bitmask.iter().map(|w| w.count_ones()).sum();
            assert!(total_valid > 0, "dead-end at walk {walk} step {steps}");
            let mut rank = (next_u64(&mut rng) % (total_valid as u64)) as u32;
            let mut chosen = 0u32;
            for (wi, &w) in bitmask.iter().enumerate() {
                let ones = w.count_ones();
                if rank < ones {
                    let mut bits = w;
                    for _ in 0..rank {
                        bits &= bits - 1;
                    }
                    chosen = (wi * 64 + bits.trailing_zeros() as usize) as u32;
                    break;
                }
                rank -= ones;
            }
            if state
                .advance_token(chosen)
                .expect("valid bitmask token must advance")
            {
                break;
            }
            trace.extend_from_slice(vocab.token_bytes(chosen).unwrap());
            steps += 1;
            assert!(
                steps < 2048,
                "walk {walk} exceeded step bound; trace={:?}",
                String::from_utf8_lossy(&trace)
            );
        }

        // Also spot-check apply_logit_mask_f32 equivalence every 5,000th walk
        if walk % 5_000 == 0 {
            let mut logits = vec![1.0f32; vocab.vocab_size()];
            let s0 = grammar.new_state();
            s0.write_valid_bitmask(&mut bitmask);
            s0.apply_logit_mask_f32(&mut logits);
            for (i, &lv) in logits.iter().enumerate() {
                let allowed = ((bitmask[i >> 6] >> (i & 63)) & 1) != 0;
                assert_eq!(lv.is_finite(), allowed);
            }
        }

        let parsed: Value = serde_json::from_slice(&trace).unwrap_or_else(|e| {
            panic!(
                "walk {walk} emitted invalid JSON ({e}): {:?}",
                String::from_utf8_lossy(&trace)
            )
        });
        assert!(
            validate_generated_record(&parsed),
            "walk {walk} violated JSON Schema: {parsed}"
        );
    }
}

#[test]
fn ten_property_subset_arbitrary_order_and_thirty_property_linear_fallback() {
    let mut base_tokens = vec![b"<eos>".to_vec()];
    for b in 0u8..=255 {
        base_tokens.push(vec![b]);
    }
    let vocab = VocabIndex::from_byte_tokens(&base_tokens, 0).unwrap();

    // 1. K = 10 properties: arbitrary key-order subset bitmasks must accept reversed keys.
    let mut props10 = serde_json::Map::new();
    for i in 0..10 {
        props10.insert(format!("k{i:02}"), serde_json::json!({ "type": "integer" }));
    }
    let schema10 = serde_json::json!({
        "type": "object",
        "properties": props10,
        "required": ["k00", "k09"],
        "additionalProperties": false
    })
    .to_string();
    let g10 = CompiledGrammar::compile_json_schema(&schema10, &vocab, CompileLimits::default())
        .expect("compile 10-prop schema");
    assert!(
        trace_instance_bytes(&g10, 1, br#"{"k09": 9, "k04": 4, "k00": 0}"#),
        "10-property schema must accept arbitrary key order"
    );
    assert!(!trace_instance_bytes(&g10, 1, br#"{"k09": 9}"#));
    assert!(!trace_instance_bytes(
        &g10,
        1,
        br#"{"k00": 0, "k00": 1, "k09": 9}"#
    ));

    // 2. K = 30 optional properties: canonical O(K) lowering avoids 2^30 blowup and allows extra-only keys.
    let mut props30 = serde_json::Map::new();
    for i in 0..30 {
        props30.insert(format!("p{i:02}"), serde_json::json!({ "type": "integer" }));
    }
    let schema30 = serde_json::json!({
        "type": "object",
        "properties": props30
    })
    .to_string();
    let g30 = CompiledGrammar::compile_json_schema(&schema30, &vocab, CompileLimits::default())
        .expect("compile 30-prop schema without 2^30 blowup");
    assert!(
        g30.num_pda_states() < 3_500,
        "expected linear O(K) PDA states (<3,500), got {}",
        g30.num_pda_states()
    );
    assert!(trace_instance_bytes(&g30, 1, br#"{}"#));
    assert!(trace_instance_bytes(
        &g30,
        1,
        br#"{"p02": 2, "p17": 17, "p29": 29}"#
    ));
    assert!(
        trace_instance_bytes(&g30, 1, br#"{"extra_only": 1}"#),
        "all-optional >10-prop schema with additionalProperties:true must allow extra-only keys"
    );
}

fn byte_vocab_256() -> VocabIndex {
    let mut base_tokens = vec![b"<eos>".to_vec()];
    for b in 0u8..=255 {
        base_tokens.push(vec![b]);
    }
    VocabIndex::from_byte_tokens(&base_tokens, 0).unwrap()
}

#[test]
fn repeated_unsatisfiable_ref_never_matches_empty() {
    let vocab = byte_vocab_256();
    let s1 = r##"{"$defs":{"F":false},"anyOf":[{"$ref":"#/$defs/F"},{"$ref":"#/$defs/F"}]}"##;
    assert!(
        CompiledGrammar::compile_json_schema(s1, &vocab, CompileLimits::default()).is_err(),
        "repeated unsatisfiable $ref must fail compilation, not match empty string"
    );

    let s2 = r##"{
      "$defs": { "F": false },
      "type": "object",
      "properties": { "a": { "$ref": "#/$defs/F" }, "b": { "$ref": "#/$defs/F" } },
      "required": ["b"],
      "additionalProperties": false
    }"##;
    assert!(
        CompiledGrammar::compile_json_schema(s2, &vocab, CompileLimits::default()).is_err(),
        "required property referencing unsatisfiable $def second time must fail compilation"
    );

    let s3 = r##"{
      "$defs": {
        "SelfUnsat": {
          "type": "array",
          "prefixItems": [{ "$ref": "#/$defs/SelfUnsat" }, false],
          "minItems": 2
        }
      },
      "anyOf": [{ "$ref": "#/$defs/SelfUnsat" }, { "$ref": "#/$defs/SelfUnsat" }, { "const": 7 }]
    }"##;
    let g3 = CompiledGrammar::compile_json_schema(s3, &vocab, CompileLimits::default()).unwrap();
    assert!(trace_instance_bytes(&g3, 1, b"7"));
    assert!(!trace_instance_bytes(&g3, 1, b""));
    assert!(!trace_instance_bytes(&g3, 1, b"[]"));
}

#[test]
fn escaped_property_key_cannot_bypass_property_schema() {
    let vocab = byte_vocab_256();
    let schema = r#"{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}"#;
    let g = CompiledGrammar::compile_json_schema(schema, &vocab, CompileLimits::default()).unwrap();
    assert!(trace_instance_bytes(&g, 1, br#"{"a": 1}"#));
    assert!(trace_instance_bytes(&g, 1, br#"{"\u0061": 1}"#));
    assert!(
        !trace_instance_bytes(&g, 1, br#"{"a": 1, "\u0061": "x"}"#),
        "unicode-escaped duplicate key \\u0061 must not bypass property 'a' schema via additionalProperties"
    );
}

#[test]
fn deep_ref_chain_rejected_without_stack_overflow() {
    let vocab = byte_vocab_256();
    let mut defs = serde_json::Map::new();
    for i in 0..400 {
        defs.insert(
            format!("n{i}"),
            serde_json::json!({ "$ref": format!("#/$defs/n{}", i + 1) }),
        );
    }
    defs.insert("n400".into(), serde_json::json!({ "type": "integer" }));
    let schema = serde_json::json!({ "$defs": defs, "$ref": "#/$defs/n0" }).to_string();
    let err = CompiledGrammar::compile_json_schema(&schema, &vocab, CompileLimits::default())
        .map(|g| g.num_pda_states())
        .expect_err("400-deep $ref chain must exceed schema/ref recursion depth cap");
    assert!(matches!(
        err,
        cfg_mask_core::CompileError::StackDepthLimitExceeded { .. }
            | cfg_mask_core::CompileError::InvalidJsonSchema(_)
    ));
}

#[test]
fn shared_property_rules_and_bounded_prefix_items_prevent_ir_blowup() {
    let vocab = byte_vocab_256();
    // 1. 10-property object with 20-char regex patterns shares RuleRef(prop_i) instead of 5,120 inline DFA clones
    // (inline cloning would produce 5,120 * ~25 > 128,000 states -> DfaStateLimitExceeded; shared rules stay < 18,000 states)
    let mut props10 = serde_json::Map::new();
    for i in 0..10 {
        props10.insert(
            format!("prop_{i}"),
            serde_json::json!({ "type": "string", "pattern": "^[a-z]{20}$" }),
        );
    }
    let s10 = serde_json::json!({
        "type": "object",
        "properties": props10,
        "required": ["prop_0"],
        "additionalProperties": false
    })
    .to_string();
    let g10 = CompiledGrammar::compile_json_schema(&s10, &vocab, CompileLimits::default())
        .expect("shared RuleRef property lowering must not duplicate pattern DFAs 5,120x");
    assert!(
        g10.num_pda_states() < 18_000,
        "shared RuleRef property lowering must keep 10-prop pattern object <18,000 PDA states, got {}",
        g10.num_pda_states()
    );

    // 2. Oversized prefixItems exceeding max_dfa_states fails immediately before O(L^2) IR allocation
    let big_prefix: Vec<Value> = (0..600).map(|_| serde_json::json!(true)).collect();
    let s_arr = serde_json::json!({ "type": "array", "prefixItems": big_prefix }).to_string();
    let tight = CompileLimits {
        max_dfa_states: 256,
        ..CompileLimits::default()
    };
    let t0 = std::time::Instant::now();
    assert_eq!(
        CompiledGrammar::compile_json_schema(&s_arr, &vocab, tight).unwrap_err(),
        cfg_mask_core::CompileError::DfaStateLimitExceeded { limit: 256 }
    );
    assert!(t0.elapsed() < std::time::Duration::from_secs(5));

    // 3. Array `items` with 201-state pattern DFA and minItems=400 shares one RuleRef($arr_item)
    //    instead of cloning 400 * 201 = 80,400 DFA states (> 65,536):
    let s_min400 = r#"{"type":"array","items":{"type":"string","pattern":"^[a-z]{0,200}$"},"minItems":400,"maxItems":400}"#;
    let g_min400 = CompiledGrammar::compile_json_schema(s_min400, &vocab, CompileLimits::default())
        .expect("shared RuleRef($arr_item) must avoid 400x inline DFA cloning");
    assert!(g_min400.num_pda_states() < 3_000);

    // 4. Pathological minItems=60000 fails in <10ms without cloning pattern DFAs:
    let s_min60k =
        r#"{"type":"array","items":{"type":"string","pattern":"^[a-z]{0,200}$"},"minItems":60000}"#;
    let t1 = std::time::Instant::now();
    assert_eq!(
        CompiledGrammar::compile_json_schema(s_min60k, &vocab, CompileLimits::default())
            .unwrap_err(),
        cfg_mask_core::CompileError::DfaStateLimitExceeded { limit: 65_536 }
    );
    assert!(t1.elapsed() < std::time::Duration::from_secs(5));

    // 5. Object `required` keys not in `properties` share one RuleRef($obj_add_val) for `additionalProperties`
    //    instead of cloning a ~403-state pattern DFA 180 times (180 * 403 = 72,540 > 65,536):
    let req180: Vec<String> = (0..180).map(|i| format!("r{i:03}")).collect();
    let s_req_add = serde_json::json!({
        "type": "object",
        "additionalProperties": { "type": "string", "pattern": "^[a-z]{0,200}$" },
        "required": req180
    })
    .to_string();
    let g_req_add =
        CompiledGrammar::compile_json_schema(&s_req_add, &vocab, CompileLimits::default())
            .expect("required keys falling back to additionalProperties must share one RuleRef");
    assert!(g_req_add.num_pda_states() < 16_000);

    // 6. Pathological 25,000 required keys with pattern additionalProperties fails immediately via DfaStateLimitExceeded:
    let req25k: Vec<String> = (0..25_000).map(|i| format!("k{i}")).collect();
    let s_req25k = serde_json::json!({
        "type": "object",
        "additionalProperties": { "type": "string", "pattern": "^[a-z]{0,200}$" },
        "required": req25k
    })
    .to_string();
    let t2 = std::time::Instant::now();
    assert_eq!(
        CompiledGrammar::compile_json_schema(&s_req25k, &vocab, CompileLimits::default())
            .unwrap_err(),
        cfg_mask_core::CompileError::DfaStateLimitExceeded { limit: 65_536 }
    );
    assert!(t2.elapsed() < std::time::Duration::from_secs(5));

    // 7. All-optional ordered object (`p = 15,000`, `additionalProperties: false`) charges quadratic
    //    `p*(p+1)/2 * 5 > 262,144` IR budget in O(p) before allocating key DFAs or 40 GB of branches:
    let mut opt15k = String::with_capacity(220_000);
    opt15k.push_str(r#"{"type":"object","additionalProperties":false,"properties":{"#);
    for i in 0..15_000 {
        if i > 0 {
            opt15k.push(',');
        }
        opt15k.push_str(&format!(r#""k{i}":true"#));
    }
    opt15k.push_str("}}");
    let t3 = std::time::Instant::now();
    assert_eq!(
        CompiledGrammar::compile_json_schema(&opt15k, &vocab, CompileLimits::default())
            .unwrap_err(),
        cfg_mask_core::CompileError::DfaStateLimitExceeded { limit: 65_536 }
    );
    assert!(t3.elapsed() < std::time::Duration::from_secs(5));
}

#[test]
fn regression_unsupported_json_schema_keywords_rejected_cleanly() {
    let vocab = byte_vocab_256();
    for unsupported in [
        r#"{"allOf":[{"type":"integer"}]}"#,
        r#"{"not":{"type":"null"}}"#,
        r#"{"type":"string","format":"email"}"#,
        r#"{"type":"object","patternProperties":{"^a":{"type":"integer"}}}"#,
        r#"{"type":"array","items":{"type":"string"},"uniqueItems":true}"#,
        r#"{"type":"object","properties":{"id":{"type":"integer"}},"requried":["id"]}"#,
        r##"{"$defs":{"A":{"type":"string"}},"$ref":"#/$defs/A","minLength":3}"##,
        r#"{"anyOf":[{"type":"integer"}],"oneOf":[{"type":"string"}]}"#,
    ] {
        let res =
            CompiledGrammar::compile_json_schema(unsupported, &vocab, CompileLimits::default());
        assert!(
            matches!(res, Err(cfg_mask_core::CompileError::InvalidJsonSchema(_))),
            "unsupported schema {unsupported} must fail closed instead of silently widening: {res:?}"
        );
    }
}

#[test]
fn numeric_bounds_and_multiple_of_exact_semantics() {
    let vocab = byte_vocab_256();

    // Fractional bounds round inward for integers.
    let g_int = CompiledGrammar::compile_json_schema(
        r#"{"type":"integer","minimum":5.1,"maximum":5.9}"#,
        &vocab,
        CompileLimits::default(),
    );
    assert!(matches!(
        g_int,
        Err(cfg_mask_core::CompileError::UnproductiveGrammar(_))
    ));

    let g_int2 = CompiledGrammar::compile_json_schema(
        r#"{"type":"integer","minimum":-2.7,"maximum":2.9}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    for valid in ["-2", "-1", "0", "1", "2"] {
        assert!(
            trace_instance_bytes(&g_int2, 1, valid.as_bytes()),
            "expected {valid} valid"
        );
    }
    for invalid in ["-3", "3", "2.5", "0.0", "1e1"] {
        assert!(
            !trace_instance_bytes(&g_int2, 1, invalid.as_bytes()),
            "expected {invalid} invalid"
        );
    }

    // Integer exclusive bounds & fractional multipleOf.
    let g_excl = CompiledGrammar::compile_json_schema(
        r#"{"type":"integer","exclusiveMinimum":0,"exclusiveMaximum":10,"multipleOf":1.5}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    for valid in ["3", "6", "9"] {
        assert!(trace_instance_bytes(&g_excl, 1, valid.as_bytes()));
    }
    for invalid in ["0", "1", "2", "4", "5", "10", "12", "-3"] {
        assert!(!trace_instance_bytes(&g_excl, 1, invalid.as_bytes()));
    }

    // Decimal bounds crossing zero with exclusiveMinimum.
    let g_dec = CompiledGrammar::compile_json_schema(
        r#"{"type":"number","exclusiveMinimum":-0.5,"maximum":0.5,"multipleOf":0.25}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    for valid in ["-0.25", "0", "0.25", "0.5"] {
        assert!(
            trace_instance_bytes(&g_dec, 1, valid.as_bytes()),
            "expected {valid} valid"
        );
    }
    for invalid in ["-0.5", "-0.75", "0.75", "0.1", "0.3", "-0.0"] {
        assert!(
            !trace_instance_bytes(&g_dec, 1, invalid.as_bytes()),
            "expected {invalid} invalid"
        );
    }

    // Invalid multipleOf <= 0 fails closed.
    for bad in [
        r#"{"type":"integer","multipleOf":0}"#,
        r#"{"type":"number","multipleOf":-2.5}"#,
        r#"{"type":"number","minimum":"5"}"#,
    ] {
        assert!(matches!(
            CompiledGrammar::compile_json_schema(bad, &vocab, CompileLimits::default()),
            Err(cfg_mask_core::CompileError::InvalidJsonSchema(_))
        ));
    }

    // Out-of-domain minimum: 1e20 fails closed with UnproductiveGrammar.
    assert!(matches!(
        CompiledGrammar::compile_json_schema(
            r#"{"type":"number","minimum":1e20}"#,
            &vocab,
            CompileLimits::default()
        ),
        Err(cfg_mask_core::CompileError::UnproductiveGrammar(_))
    ));
    assert!(matches!(
        CompiledGrammar::compile_json_schema(
            r#"{"type":"integer","minimum":1,"maximum":4,"multipleOf":5}"#,
            &vocab,
            CompileLimits::default()
        ),
        Err(cfg_mask_core::CompileError::UnproductiveGrammar(_))
    ));

    // State-limit DoS guard on huge multipleOf modulus.
    let tight = CompileLimits {
        max_dfa_states: 128,
        ..CompileLimits::default()
    };
    assert!(matches!(
        CompiledGrammar::compile_json_schema(
            r#"{"type":"number","multipleOf":0.097}"#,
            &vocab,
            tight
        ),
        Err(cfg_mask_core::CompileError::DfaStateLimitExceeded { limit: 128 })
    ));
    assert!(matches!(
        CompiledGrammar::compile_json_schema(
            r#"{"type":"integer","multipleOf":997}"#,
            &vocab,
            tight
        ),
        Err(cfg_mask_core::CompileError::DfaStateLimitExceeded { limit: 128 })
    ));
}

#[test]
fn bounded_string_length_pattern_and_control_escapes() {
    let vocab = byte_vocab_256();

    // Empty-string boundary minLength=0, maxLength=0.
    let g_empty = CompiledGrammar::compile_json_schema(
        r#"{"type":"string","minLength":0,"maxLength":0}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    assert!(trace_instance_bytes(&g_empty, 1, br#""""#));
    assert!(!trace_instance_bytes(&g_empty, 1, br#""a""#));

    // Control character U+0001 reachable via \u0001 in constrained string and oneOf.
    let g_ctrl = CompiledGrammar::compile_json_schema(
        r#"{"type":"string","minLength":1,"maxLength":1}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    assert!(trace_instance_bytes(&g_ctrl, 1, br#""\u0001""#));
    assert!(trace_instance_bytes(&g_ctrl, 1, br#""\u001f""#));
    assert!(trace_instance_bytes(&g_ctrl, 1, "\"🦀\"".as_bytes()));
    assert!(!trace_instance_bytes(&g_ctrl, 1, br#""""#));
    assert!(!trace_instance_bytes(&g_ctrl, 1, br#""\u0001a""#));

    let g_ctrl_oneof = CompiledGrammar::compile_json_schema(
        r#"{"oneOf":[{"const":"\u0001"},{"const":"a"}]}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    assert!(trace_instance_bytes(&g_ctrl_oneof, 1, br#""\u0001""#));
    assert!(trace_instance_bytes(&g_ctrl_oneof, 1, br#""a""#));
    assert!(!trace_instance_bytes(&g_ctrl_oneof, 1, br#""b""#));

    // Direct O(1) state-limit pre-check rejects huge maxLength immediately.
    let tight = CompileLimits {
        max_dfa_states: 256,
        ..CompileLimits::default()
    };
    assert_eq!(
        CompiledGrammar::compile_json_schema(r#"{"type":"string","maxLength":500}"#, &vocab, tight)
            .unwrap_err(),
        cfg_mask_core::CompileError::DfaStateLimitExceeded { limit: 256 }
    );
}

#[test]
fn value_canonical_one_of_disambiguation_and_fail_closed() {
    let vocab = byte_vocab_256();

    // Decoded string XOR: "a" and "\u0061" are both excluded.
    let g_str = CompiledGrammar::compile_json_schema(
        r#"{"oneOf":[{"const":"a"},{"type":"string","maxLength":1}]}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    assert!(!trace_instance_bytes(&g_str, 1, br#""a""#));
    assert!(!trace_instance_bytes(&g_str, 1, br#""\u0061""#));
    assert!(trace_instance_bytes(&g_str, 1, br#""""#));
    assert!(trace_instance_bytes(&g_str, 1, br#""b""#));
    assert!(trace_instance_bytes(&g_str, 1, "\"🦀\"".as_bytes()));

    // Numeric partition unification: integer XOR number rejects all integers including 5.0, 1e2, -0.
    let g_num = CompiledGrammar::compile_json_schema(
        r#"{"oneOf":[{"type":"integer"},{"type":"number"}]}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    for valid in ["5.5", "-0.25", "0.0001"] {
        assert!(
            trace_instance_bytes(&g_num, 1, valid.as_bytes()),
            "expected {valid} valid"
        );
    }
    for invalid in ["5", "5.0", "1e2", "-0", "0", "-7", "5.50"] {
        assert!(
            !trace_instance_bytes(&g_num, 1, invalid.as_bytes()),
            "expected {invalid} invalid"
        );
    }

    // Integer vs multipleOf 0.5: only half-integers survive.
    let g_half = CompiledGrammar::compile_json_schema(
        r#"{"oneOf":[{"type":"integer"},{"type":"number","multipleOf":0.5}]}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    assert!(trace_instance_bytes(&g_half, 1, b"5.5"));
    assert!(trace_instance_bytes(&g_half, 1, b"-0.5"));
    assert!(!trace_instance_bytes(&g_half, 1, b"5"));
    assert!(!trace_instance_bytes(&g_half, 1, b"5.0"));
    assert!(!trace_instance_bytes(&g_half, 1, b"5.25"));

    // Integer multipleOf 3 XOR multipleOf 5: 15 and 0 excluded, 3 and 5 accepted.
    let g_fizz = CompiledGrammar::compile_json_schema(
        r#"{"oneOf":[{"type":"integer","multipleOf":3},{"type":"integer","multipleOf":5}]}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    for valid in ["3", "5", "6", "9", "10", "-3", "-5"] {
        assert!(trace_instance_bytes(&g_fizz, 1, valid.as_bytes()));
    }
    for invalid in ["0", "15", "-15", "30", "1", "2", "4"] {
        assert!(!trace_instance_bytes(&g_fizz, 1, invalid.as_bytes()));
    }

    // Equal numeric consts 1 and 1.0 cancel completely.
    assert!(matches!(
        CompiledGrammar::compile_json_schema(
            r#"{"oneOf":[{"const":1},{"const":1.0}]}"#,
            &vocab,
            CompileLimits::default()
        ),
        Err(cfg_mask_core::CompileError::UnproductiveGrammar(_))
    ));

    // Tagged union with overlapping const "ok" vs pattern "^ok$" must fail closed.
    let overlapping_tag = r#"{
      "oneOf": [
        {
          "type": "object",
          "properties": { "kind": { "const": "ok" }, "a": { "type": "integer" } },
          "required": ["kind", "a"],
          "additionalProperties": false
        },
        {
          "type": "object",
          "properties": { "kind": { "type": "string", "pattern": "^ok$" }, "a": { "type": "integer" } },
          "required": ["kind", "a"],
          "additionalProperties": false
        }
      ]
    }"#;
    assert!(matches!(
        CompiledGrammar::compile_json_schema(overlapping_tag, &vocab, CompileLimits::default()),
        Err(cfg_mask_core::CompileError::InvalidJsonSchema(_))
    ));

    // Key-incompatibility tagged union (A requires "a", B forbids "a").
    let key_disjoint = r#"{
      "oneOf": [
        {
          "type": "object",
          "properties": { "a": { "type": "integer" } },
          "required": ["a"],
          "additionalProperties": false
        },
        {
          "type": "object",
          "properties": { "b": { "type": "string" } },
          "required": ["b"],
          "additionalProperties": false
        }
      ]
    }"#;
    let g_kd = CompiledGrammar::compile_json_schema(key_disjoint, &vocab, CompileLimits::default())
        .unwrap();
    assert!(trace_instance_bytes(&g_kd, 1, br#"{"a":1}"#));
    assert!(trace_instance_bytes(&g_kd, 1, br#"{"b":"hi"}"#));
    assert!(!trace_instance_bytes(&g_kd, 1, br#"{"a":1,"b":"hi"}"#));

    // Sibling type alongside anyOf/oneOf containing $ref fails closed; boolean true narrows cleanly.
    let ref_sibling =
        r##"{"$defs":{"S":{"type":"string"}},"type":"string","anyOf":[{"$ref":"#/$defs/S"}]}"##;
    assert!(matches!(
        CompiledGrammar::compile_json_schema(ref_sibling, &vocab, CompileLimits::default()),
        Err(cfg_mask_core::CompileError::InvalidJsonSchema(_))
    ));

    let true_narrowed = CompiledGrammar::compile_json_schema(
        r#"{"type":"integer","anyOf":[true]}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    assert!(trace_instance_bytes(&true_narrowed, 1, b"42"));
    assert!(!trace_instance_bytes(&true_narrowed, 1, br#""42""#));
}

#[test]
fn const_and_enum_respect_sibling_constraints() {
    let vocab = byte_vocab_256();

    // {"type":"string","const":5} is unsatisfiable.
    assert!(matches!(
        CompiledGrammar::compile_json_schema(
            r#"{"type":"string","const":5}"#,
            &vocab,
            CompileLimits::default()
        ),
        Err(cfg_mask_core::CompileError::UnproductiveGrammar(_))
    ));

    // {"enum":["a","bb"],"maxLength":1} never emits "bb".
    let g_len = CompiledGrammar::compile_json_schema(
        r#"{"enum":["a","bb"],"maxLength":1}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    assert!(trace_instance_bytes(&g_len, 1, br#""a""#));
    assert!(!trace_instance_bytes(&g_len, 1, br#""bb""#));

    // {"enum":[1,5,10],"minimum":4} never emits 1.
    let g_min = CompiledGrammar::compile_json_schema(
        r#"{"enum":[1,5,10],"minimum":4}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    assert!(!trace_instance_bytes(&g_min, 1, b"1"));
    assert!(trace_instance_bytes(&g_min, 1, b"5"));
    assert!(trace_instance_bytes(&g_min, 1, b"10"));

    // {"type":"string","anyOf":[{"const":5},{"const":"x"}]} never emits 5.
    let g_sib = CompiledGrammar::compile_json_schema(
        r#"{"type":"string","anyOf":[{"const":5},{"const":"x"}]}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    assert!(!trace_instance_bytes(&g_sib, 1, b"5"));
    assert!(trace_instance_bytes(&g_sib, 1, br#""x""#));

    // Enum filtered by decimal multipleOf.
    let g_mult = CompiledGrammar::compile_json_schema(
        r#"{"enum":[0.1,0.25,0.5,0.7],"multipleOf":0.25}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    assert!(trace_instance_bytes(&g_mult, 1, b"0.25"));
    assert!(trace_instance_bytes(&g_mult, 1, b"0.5"));
    assert!(!trace_instance_bytes(&g_mult, 1, b"0.1"));
    assert!(!trace_instance_bytes(&g_mult, 1, b"0.7"));
}

#[test]
fn untyped_one_of_branches_model_full_draft2020_12_domain() {
    let vocab = byte_vocab_256();

    // {"oneOf":[{"required":["a"]},{"type":"string"}]} never emits a string!
    let g_req = CompiledGrammar::compile_json_schema(
        r#"{"oneOf":[{"required":["a"]},{"type":"string"}]}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    for bad in [br#""x""#.as_slice(), br#""""#, br#""\u0061""#, br#"{}"#] {
        assert!(
            !trace_instance_bytes(&g_req, 1, bad),
            "must reject {:?}",
            String::from_utf8_lossy(bad)
        );
    }
    for good in [br#"{"a":1}"#.as_slice(), b"null", b"true", b"42", b"[1,2]"] {
        assert!(
            trace_instance_bytes(&g_req, 1, good),
            "must accept {:?}",
            String::from_utf8_lossy(good)
        );
    }

    // {"oneOf":[{"minimum":5},{"type":"string"}]} never emits a string!
    let g_min = CompiledGrammar::compile_json_schema(
        r#"{"oneOf":[{"minimum":5},{"type":"string"}]}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    for bad in [br#""x""#.as_slice(), br#""""#, b"4", b"4.99"] {
        assert!(
            !trace_instance_bytes(&g_min, 1, bad),
            "must reject {:?}",
            String::from_utf8_lossy(bad)
        );
    }
    for good in [b"5".as_slice(), b"10.5", b"null", b"false", b"[]", b"{}"] {
        assert!(
            trace_instance_bytes(&g_min, 1, good),
            "must accept {:?}",
            String::from_utf8_lossy(good)
        );
    }

    // Overlapping untyped branches in non-regular partitions fail closed.
    assert!(matches!(
        CompiledGrammar::compile_json_schema(
            r#"{"oneOf":[{"minimum":5},{"type":"array","minItems":1}]}"#,
            &vocab,
            CompileLimits::default()
        ),
        Err(cfg_mask_core::CompileError::InvalidJsonSchema(_))
    ));
    assert!(matches!(
        CompiledGrammar::compile_json_schema(
            r#"{"oneOf":[{"required":["a"]},{"required":["b"]}]}"#,
            &vocab,
            CompileLimits::default()
        ),
        Err(cfg_mask_core::CompileError::InvalidJsonSchema(_))
    ));
}

// Independent Draft 2020-12 semantic oracle (does not reuse compiler type inference or lossy f64).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OracleDec {
    mantissa: i128,
    exp10: i32,
}

impl OracleDec {
    fn normalize(mut mantissa: i128, mut exp10: i32) -> Self {
        if mantissa == 0 {
            return Self {
                mantissa: 0,
                exp10: 0,
            };
        }
        while mantissa % 10 == 0 {
            mantissa /= 10;
            exp10 += 1;
        }
        Self { mantissa, exp10 }
    }

    fn parse_raw(raw: &str) -> Self {
        let s = raw.trim();
        let (mant_part, exp_part) = if let Some((a, b)) = s.split_once(['e', 'E']) {
            (a, b.parse::<i32>().unwrap())
        } else {
            (s, 0)
        };
        let neg = mant_part.starts_with('-');
        let body = mant_part.strip_prefix('-').unwrap_or(mant_part);
        let (digits, frac_len) = if let Some((ip, fp)) = body.split_once('.') {
            (format!("{ip}{fp}"), fp.len() as i32)
        } else {
            (body.to_string(), 0)
        };
        let mag: i128 = digits.parse().unwrap();
        Self::normalize(if neg { -mag } else { mag }, exp_part - frac_len)
    }

    fn from_json_num(n: &serde_json::Number) -> Self {
        if let Some(i) = n.as_i64() {
            Self::normalize(i as i128, 0)
        } else if let Some(u) = n.as_u64() {
            Self::normalize(u as i128, 0)
        } else {
            Self::parse_raw(&format!("{:e}", n.as_f64().unwrap()))
        }
    }

    fn is_integer(self) -> bool {
        self.exp10 >= 0
    }

    fn cmp_exact(self, other: Self) -> std::cmp::Ordering {
        let sa = self.mantissa.cmp(&0);
        let sb = other.mantissa.cmp(&0);
        if sa != sb {
            return sa.cmp(&sb);
        }
        if sa == std::cmp::Ordering::Equal {
            return std::cmp::Ordering::Equal;
        }
        let digits = |mut v: u128| -> i32 {
            let mut c = 0;
            while v > 0 {
                v /= 10;
                c += 1;
            }
            c
        };
        let ma = digits(self.mantissa.unsigned_abs()) - 1 + self.exp10;
        let mb = digits(other.mantissa.unsigned_abs()) - 1 + other.exp10;
        if ma != mb {
            return if sa == std::cmp::Ordering::Greater {
                ma.cmp(&mb)
            } else {
                mb.cmp(&ma)
            };
        }
        if self.exp10 >= other.exp10 {
            let d = (self.exp10 - other.exp10) as u32;
            (self.mantissa * 10i128.pow(d)).cmp(&other.mantissa)
        } else {
            let d = (other.exp10 - self.exp10) as u32;
            self.mantissa.cmp(&(other.mantissa * 10i128.pow(d)))
        }
    }

    fn is_multiple_of(self, div: Self) -> bool {
        if self.mantissa == 0 {
            return true;
        }
        let diff = self.exp10 - div.exp10;
        if diff < 0 {
            return false;
        }
        let (mut a, mut b) = (self.mantissa.unsigned_abs(), div.mantissa.unsigned_abs());
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        let mut b_red = div.mantissa.unsigned_abs() / a;
        let d = diff as u32;
        let (mut t, mut f) = (0u32, 0u32);
        while t < d && b_red % 2 == 0 {
            b_red /= 2;
            t += 1;
        }
        while f < d && b_red % 5 == 0 {
            b_red /= 5;
            f += 1;
        }
        b_red == 1
    }
}

fn oracle_dec(v: &Value, raw_num: Option<&str>) -> Option<OracleDec> {
    if !v.is_number() {
        return None;
    }
    if let Some(raw) = raw_num {
        return Some(OracleDec::parse_raw(raw));
    }
    v.as_number().map(OracleDec::from_json_num)
}

fn oracle_matches_type(v: &Value, raw_num: Option<&str>, ty: &str) -> bool {
    match (ty, v) {
        ("null", Value::Null) => true,
        ("boolean", Value::Bool(_)) => true,
        ("integer", Value::Number(_)) => oracle_dec(v, raw_num).is_some_and(OracleDec::is_integer),
        ("number", Value::Number(_)) => true,
        ("string", Value::String(_)) => true,
        ("array", Value::Array(_)) => true,
        ("object", Value::Object(_)) => true,
        _ => false,
    }
}

fn oracle_json_equal(a: &Value, raw_a: Option<&str>, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(_), Value::Number(nb)) => {
            oracle_dec(a, raw_a) == Some(OracleDec::from_json_num(nb))
        }
        (Value::Array(aa), Value::Array(ab)) => {
            aa.len() == ab.len()
                && aa
                    .iter()
                    .zip(ab)
                    .all(|(x, y)| oracle_json_equal(x, None, y))
        }
        (Value::Object(oa), Value::Object(ob)) => {
            oa.len() == ob.len()
                && oa
                    .iter()
                    .all(|(k, va)| ob.get(k).is_some_and(|vb| oracle_json_equal(va, None, vb)))
        }
        _ => a == b,
    }
}

fn oracle_validate(root: &Value, schema: &Value, instance: &Value, raw_num: Option<&str>) -> bool {
    match schema {
        Value::Bool(b) => *b,
        Value::Object(obj) => {
            if let Some(r) = obj.get("$ref").and_then(Value::as_str) {
                let mut cur = root;
                if let Some(rest) = r.strip_prefix("#/") {
                    for seg in rest.split('/') {
                        let dec = seg.replace("~1", "/").replace("~0", "~");
                        cur = &cur[dec];
                    }
                }
                if !oracle_validate(root, cur, instance, raw_num) {
                    return false;
                }
            }
            if let Some(t) = obj.get("type") {
                let ok = match t {
                    Value::String(s) => oracle_matches_type(instance, raw_num, s),
                    Value::Array(arr) => arr.iter().any(|x| {
                        x.as_str()
                            .is_some_and(|s| oracle_matches_type(instance, raw_num, s))
                    }),
                    _ => false,
                };
                if !ok {
                    return false;
                }
            }
            if let Some(cv) = obj.get("const") {
                if !oracle_json_equal(instance, raw_num, cv) {
                    return false;
                }
            }
            if let Some(ev) = obj.get("enum").and_then(Value::as_array) {
                if !ev.iter().any(|c| oracle_json_equal(instance, raw_num, c)) {
                    return false;
                }
            }
            if let Some(ao) = obj.get("anyOf").and_then(Value::as_array) {
                if !ao
                    .iter()
                    .any(|s| oracle_validate(root, s, instance, raw_num))
                {
                    return false;
                }
            }
            if let Some(oo) = obj.get("oneOf").and_then(Value::as_array) {
                let hits = oo
                    .iter()
                    .filter(|s| oracle_validate(root, s, instance, raw_num))
                    .count();
                if hits != 1 {
                    return false;
                }
            }
            if let Some(vd) = oracle_dec(instance, raw_num) {
                if let Some(Value::Number(mn)) = obj.get("minimum") {
                    if vd.cmp_exact(OracleDec::from_json_num(mn)) == std::cmp::Ordering::Less {
                        return false;
                    }
                }
                if let Some(Value::Number(mx)) = obj.get("maximum") {
                    if vd.cmp_exact(OracleDec::from_json_num(mx)) == std::cmp::Ordering::Greater {
                        return false;
                    }
                }
                if let Some(Value::Number(emn)) = obj.get("exclusiveMinimum") {
                    if vd.cmp_exact(OracleDec::from_json_num(emn)) != std::cmp::Ordering::Greater {
                        return false;
                    }
                }
                if let Some(Value::Number(emx)) = obj.get("exclusiveMaximum") {
                    if vd.cmp_exact(OracleDec::from_json_num(emx)) != std::cmp::Ordering::Less {
                        return false;
                    }
                }
                if let Some(Value::Number(mo)) = obj.get("multipleOf") {
                    if !vd.is_multiple_of(OracleDec::from_json_num(mo)) {
                        return false;
                    }
                }
            }
            if let Value::String(s) = instance {
                let len = s.chars().count();
                if let Some(mn) = obj.get("minLength").and_then(Value::as_u64) {
                    if len < mn as usize {
                        return false;
                    }
                }
                if let Some(mx) = obj.get("maxLength").and_then(Value::as_u64) {
                    if len > mx as usize {
                        return false;
                    }
                }
                if let Some(pat) = obj.get("pattern").and_then(Value::as_str) {
                    let dfa = cfg_mask_core::dfa::ByteDfa::compile_json_pattern(
                        pat,
                        CompileLimits::default(),
                    )
                    .unwrap();
                    let ok = dfa
                        .advance_bytes(dfa.start_state(), s.as_bytes())
                        .is_some_and(|st| dfa.is_accepting(st));
                    if !ok {
                        return false;
                    }
                }
            }
            if let Value::Array(arr) = instance {
                if let Some(mn) = obj.get("minItems").and_then(Value::as_u64) {
                    if arr.len() < mn as usize {
                        return false;
                    }
                }
                if let Some(mx) = obj.get("maxItems").and_then(Value::as_u64) {
                    if arr.len() > mx as usize {
                        return false;
                    }
                }
                let pref_len = if let Some(pi) = obj.get("prefixItems").and_then(Value::as_array) {
                    for (item, sub) in arr.iter().zip(pi.iter()) {
                        if !oracle_validate(root, sub, item, None) {
                            return false;
                        }
                    }
                    pi.len()
                } else {
                    0
                };
                if let Some(items_sub) = obj.get("items") {
                    for item in arr.iter().skip(pref_len) {
                        if !oracle_validate(root, items_sub, item, None) {
                            return false;
                        }
                    }
                }
            }
            if let Value::Object(map) = instance {
                if let Some(req) = obj.get("required").and_then(Value::as_array) {
                    for r in req {
                        let k = r.as_str().unwrap();
                        if !map.contains_key(k) {
                            return false;
                        }
                    }
                }
                let props = obj.get("properties").and_then(Value::as_object);
                for (k, v) in map {
                    if let Some(sub) = props.and_then(|p| p.get(k)) {
                        if !oracle_validate(root, sub, v, None) {
                            return false;
                        }
                    } else if let Some(add_sub) = obj.get("additionalProperties") {
                        if !oracle_validate(root, add_sub, v, None) {
                            return false;
                        }
                    }
                }
            }
            true
        }
        _ => false,
    }
}

#[test]
fn independent_semantic_oracle_validates_extended_random_walks() {
    let mut tokens = vec![b"<eos>".to_vec()];
    for b in 0u8..=255 {
        tokens.push(vec![b]);
    }
    for &frag in &[
        b"\"a\":".as_slice(),
        b"\"x\"",
        b"\"b\"",
        b"null",
        b"true",
        b"false",
        b"0.25",
        b"0.5",
        b"-0.25",
        b"5.5",
        b"10",
        b"15",
        b"[]",
        b"{}",
        "\u{1F980}".as_bytes(),
        &[0xF0, 0x9F],
        &[0xA6, 0x80],
    ] {
        tokens.push(frag.to_vec());
    }
    let vocab = VocabIndex::from_byte_tokens(&tokens, 0).unwrap();
    let schemas = [
        r#"{"type":"integer","minimum":-25,"maximum":40,"multipleOf":5}"#,
        r#"{"type":"number","exclusiveMinimum":-2.5,"maximum":3.5,"multipleOf":0.25}"#,
        r#"{"type":"string","pattern":"^[a-z🦀]{1,4}$","minLength":2,"maxLength":3}"#,
        r#"{"oneOf":[{"const":"a"},{"type":"string","maxLength":2}]}"#,
        r#"{"oneOf":[{"type":"integer","multipleOf":3},{"type":"integer","multipleOf":5}]}"#,
        r#"{"oneOf":[{"type":"integer"},{"type":"number","multipleOf":0.5}]}"#,
        r#"{"oneOf":[{"required":["a"]},{"type":"string"}]}"#,
        r#"{"oneOf":[{"minimum":5},{"type":"string"}]}"#,
        r#"{"enum":[1,5,10],"minimum":4}"#,
        r#"{"type":"string","anyOf":[{"const":5},{"const":"x"}]}"#,
    ];

    let lim = CompileLimits {
        max_stack_depth: 10,
        ..CompileLimits::default()
    };
    let mut rng = 0x517C_C1B7_2722_0A95u64;

    for schema_str in schemas {
        let schema_val: Value = serde_json::from_str(schema_str).unwrap();
        let grammar = CompiledGrammar::compile_json_schema(schema_str, &vocab, lim)
            .unwrap_or_else(|e| panic!("failed to compile {schema_str}: {e}"));
        let stride = grammar.bitset_stride_u64();
        let mut bitmask = vec![0u64; stride];

        for walk in 0..200usize {
            let mut state = grammar.new_state();
            let mut trace = Vec::new();
            let mut steps = 0usize;
            loop {
                state.write_valid_bitmask(&mut bitmask);
                let eos = grammar.eos_token_id();
                let is_allowed =
                    |tid: u32| -> bool { (bitmask[tid as usize >> 6] & (1u64 << (tid & 63))) != 0 };
                if steps >= 24 && is_allowed(eos) {
                    assert!(state.advance_token(eos).unwrap());
                    break;
                }
                let total_valid: u32 = bitmask.iter().map(|w| w.count_ones()).sum();
                assert!(total_valid > 0, "dead-end on {schema_str} walk {walk}");
                let chosen = if steps >= 48 && is_allowed(257) {
                    257
                } else if steps >= 48
                    && is_allowed(1 + b'a' as u32)
                    && is_allowed(1 + b'"' as u32)
                    && (next_u64(&mut rng) % 4) != 0
                {
                    1 + b'"' as u32
                } else if steps >= 48 && !is_allowed(1 + b'a' as u32) && is_allowed(1 + b'}' as u32)
                {
                    1 + b'}' as u32
                } else if steps >= 48 && !is_allowed(1 + b'a' as u32) && is_allowed(1 + b']' as u32)
                {
                    1 + b']' as u32
                } else if steps >= 48 && !is_allowed(1 + b'a' as u32) && is_allowed(1 + b'n' as u32)
                {
                    1 + b'n' as u32
                } else {
                    let mut rank = (next_u64(&mut rng) % (total_valid as u64)) as u32;
                    let mut picked = 0u32;
                    for (wi, &w) in bitmask.iter().enumerate() {
                        let ones = w.count_ones();
                        if rank < ones {
                            let mut bits = w;
                            for _ in 0..rank {
                                bits &= bits - 1;
                            }
                            picked = (wi * 64 + bits.trailing_zeros() as usize) as u32;
                            break;
                        }
                        rank -= ones;
                    }
                    picked
                };
                if state.advance_token(chosen).unwrap() {
                    break;
                }
                trace.extend_from_slice(vocab.token_bytes(chosen).unwrap());
                steps += 1;
                if steps > 128 && (bitmask[eos as usize >> 6] & (1u64 << (eos & 63))) != 0 {
                    assert!(state.advance_token(eos).unwrap());
                    break;
                }
                assert!(steps < 1024, "walk did not terminate on {schema_str}");
            }
            let parsed: Value = serde_json::from_slice(&trace).unwrap_or_else(|e| {
                panic!(
                    "invalid JSON ({e}) for {schema_str}: {:?}",
                    String::from_utf8_lossy(&trace)
                )
            });
            let raw_str = std::str::from_utf8(&trace).unwrap();
            let raw_num = parsed.is_number().then_some(raw_str);
            assert!(
                oracle_validate(&schema_val, &schema_val, &parsed, raw_num),
                "oracle rejected {parsed} for schema {schema_str} (raw {raw_str:?})"
            );
        }
    }
}

#[test]
fn one_of_out_of_domain_numeric_discriminators_fail_closed() {
    let vocab = byte_vocab_256();

    // Out-of-domain numeric discriminators overlapping unconstrained number / integer / true / absent
    // must fail closed instead of proving false disjointness and emitting dual-matching values.
    let overlapping_cases = [
        (
            r#"{"oneOf":[{"type":"object","properties":{"k":{"type":"number","minimum":1e20}},"required":["k"]},{"type":"object","properties":{"k":{"type":"number"}},"required":["k"]}]}"#,
            br#"{"k":1e20}"#.as_slice(),
        ),
        (
            r#"{"oneOf":[{"type":"object","properties":{"k":{"type":"number","exclusiveMinimum":0,"exclusiveMaximum":1e-12}},"required":["k"]},{"type":"object","properties":{"k":{"type":"number"}},"required":["k"]}]}"#,
            br#"{"k":5e-13}"#.as_slice(),
        ),
        (
            r#"{"oneOf":[{"type":"object","properties":{"k":{"type":"integer","minimum":1000000000000000000}},"required":["k"]},{"type":"object","properties":{"k":true},"required":["k"]}]}"#,
            br#"{"k":1e18}"#.as_slice(),
        ),
        (
            r#"{"oneOf":[{"type":"object","properties":{"k":{"type":"number","minimum":1e20}},"required":["k"]},{"type":"object","required":["k"]}]}"#,
            br#"{"k":1e20}"#.as_slice(),
        ),
    ];

    for (schema, witness) in overlapping_cases {
        let res = CompiledGrammar::compile_json_schema(schema, &vocab, CompileLimits::default());
        assert!(
            matches!(res, Err(cfg_mask_core::CompileError::InvalidJsonSchema(_))),
            "overlapping out-of-domain numeric discriminator must fail closed for {schema} (witness {:?}): {res:?}",
            String::from_utf8_lossy(witness)
        );
    }

    // Scalar oneOf with an out-of-domain numeric branch must never emit values matching both branches.
    let scalar_hi = CompiledGrammar::compile_json_schema(
        r#"{"oneOf":[{"type":"number","minimum":1e20},{"type":"number"}]}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    assert!(!trace_instance_bytes(&scalar_hi, 1, b"1e20"));
    assert!(!trace_instance_bytes(&scalar_hi, 1, b"1E21"));
    assert!(trace_instance_bytes(&scalar_hi, 1, b"42.5"));

    let scalar_tiny = CompiledGrammar::compile_json_schema(
        r#"{"oneOf":[{"type":"number","exclusiveMinimum":0,"exclusiveMaximum":1e-12},{"type":"number"}]}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    assert!(!trace_instance_bytes(&scalar_tiny, 1, b"5e-13"));
    assert!(trace_instance_bytes(&scalar_tiny, 1, b"0"));
    assert!(trace_instance_bytes(&scalar_tiny, 1, b"0.5"));

    // Genuinely disjoint real intervals remain provably disjoint and compile cleanly.
    let disjoint_ranges = CompiledGrammar::compile_json_schema(
        r#"{"oneOf":[{"type":"object","properties":{"k":{"type":"number","minimum":0,"maximum":1}},"required":["k"],"additionalProperties":false},{"type":"object","properties":{"k":{"type":"number","exclusiveMinimum":1,"maximum":2}},"required":["k"],"additionalProperties":false}]}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    assert!(trace_instance_bytes(&disjoint_ranges, 1, br#"{"k":0.5}"#));
    assert!(trace_instance_bytes(&disjoint_ranges, 1, br#"{"k":1}"#));
    assert!(trace_instance_bytes(&disjoint_ranges, 1, br#"{"k":1.5}"#));
    assert!(!trace_instance_bytes(&disjoint_ranges, 1, br#"{"k":2.5}"#));
}

#[test]
fn min_length_zero_with_pattern_preserves_non_ascii_utf8_in_plain_and_one_of() {
    let vocab = byte_vocab_256();

    // Plain schema: minLength 0 + pattern (no maxLength) must accept multi-byte UTF-8 scalars.
    let g_plain = CompiledGrammar::compile_json_schema(
        r#"{"type":"string","minLength":0,"pattern":"x"}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    assert!(trace_instance_bytes(&g_plain, 1, "\"éx\"".as_bytes()));
    assert!(trace_instance_bytes(&g_plain, 1, "\"🦀x\"".as_bytes()));
    assert!(trace_instance_bytes(&g_plain, 1, br#""x""#));
    assert!(!trace_instance_bytes(&g_plain, 1, "\"é\"".as_bytes()));

    let g_non_ascii_pat = CompiledGrammar::compile_json_schema(
        r#"{"type":"string","minLength":0,"pattern":"^é"}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    assert!(trace_instance_bytes(
        &g_non_ascii_pat,
        1,
        "\"é\"".as_bytes()
    ));
    assert!(trace_instance_bytes(
        &g_non_ascii_pat,
        1,
        "\"éa\"".as_bytes()
    ));
    assert!(!trace_instance_bytes(&g_non_ascii_pat, 1, br#""a""#));

    // Scalar oneOf: "éx" matches both branches and must be rejected.
    let g_oneof = CompiledGrammar::compile_json_schema(
        r#"{"oneOf":[{"type":"string","minLength":0,"pattern":"x"},{"type":"string"}]}"#,
        &vocab,
        CompileLimits::default(),
    )
    .unwrap();
    assert!(!trace_instance_bytes(&g_oneof, 1, "\"éx\"".as_bytes()));
    assert!(!trace_instance_bytes(&g_oneof, 1, "\"🦀x\"".as_bytes()));
    assert!(!trace_instance_bytes(&g_oneof, 1, br#""x""#));
    assert!(trace_instance_bytes(&g_oneof, 1, "\"é\"".as_bytes()));
    assert!(trace_instance_bytes(&g_oneof, 1, "\"🦀\"".as_bytes()));
    assert!(trace_instance_bytes(&g_oneof, 1, br#""""#));

    // Object tagged-union discriminator with minLength 0 + non-ASCII pattern overlaps plain string.
    let obj_overlap = r#"{"oneOf":[{"type":"object","properties":{"k":{"type":"string","minLength":0,"pattern":"^é"}},"required":["k"]},{"type":"object","properties":{"k":{"type":"string"}},"required":["k"]}]}"#;
    assert!(matches!(
        CompiledGrammar::compile_json_schema(obj_overlap, &vocab, CompileLimits::default()),
        Err(cfg_mask_core::CompileError::InvalidJsonSchema(_))
    ));
}

#[test]
fn const_and_enum_sibling_ref_dag_is_linear_and_bounded() {
    let vocab = byte_vocab_256();

    let build_dag_schema = |depth: usize, combinator: &str, fanout: usize, leaf: Value| -> String {
        let mut defs = serde_json::Map::new();
        for i in 0..depth {
            let next_ref = serde_json::json!({ "$ref": format!("#/$defs/d{}", i + 1) });
            let branches: Vec<Value> = (0..fanout).map(|_| next_ref.clone()).collect();
            let mut node = serde_json::Map::new();
            node.insert(combinator.to_string(), Value::Array(branches));
            defs.insert(format!("d{i}"), Value::Object(node));
        }
        defs.insert(format!("d{depth}"), leaf);
        serde_json::json!({
            "$defs": defs,
            "const": [1],
            "items": { "$ref": "#/$defs/d0" }
        })
        .to_string()
    };

    // Depth-30 2-way oneOf DAG (2^30 paths without memoization) must fail closed promptly.
    let dag_oneof_2 = build_dag_schema(30, "oneOf", 2, serde_json::json!({"type": "integer"}));
    let t0 = std::time::Instant::now();
    let res0 = CompiledGrammar::compile_json_schema(&dag_oneof_2, &vocab, CompileLimits::default());
    assert!(
        matches!(
            res0,
            Err(cfg_mask_core::CompileError::UnproductiveGrammar(_)
                | cfg_mask_core::CompileError::DfaStateLimitExceeded { .. })
        ),
        "depth-30 2-way oneOf DAG must fail closed: {res0:?}"
    );
    assert!(
        t0.elapsed() < std::time::Duration::from_secs(2),
        "depth-30 2-way oneOf DAG took {:?}",
        t0.elapsed()
    );

    // Depth-30 2-way anyOf with never-matching leaf must fail closed promptly.
    let dag_anyof_nomatch = build_dag_schema(30, "anyOf", 2, serde_json::json!({"type": "string"}));
    let t1 = std::time::Instant::now();
    let res1 =
        CompiledGrammar::compile_json_schema(&dag_anyof_nomatch, &vocab, CompileLimits::default());
    assert!(
        matches!(
            res1,
            Err(cfg_mask_core::CompileError::UnproductiveGrammar(_)
                | cfg_mask_core::CompileError::DfaStateLimitExceeded { .. })
        ),
        "depth-30 non-matching anyOf DAG must fail closed: {res1:?}"
    );
    assert!(t1.elapsed() < std::time::Duration::from_secs(2));

    // Depth-30 3-way oneOf DAG (3^30 paths without memoization) must fail closed promptly.
    let dag_oneof_3 = build_dag_schema(30, "oneOf", 3, serde_json::json!({"type": "integer"}));
    let t2 = std::time::Instant::now();
    let res2 = CompiledGrammar::compile_json_schema(&dag_oneof_3, &vocab, CompileLimits::default());
    assert!(matches!(
        res2,
        Err(cfg_mask_core::CompileError::UnproductiveGrammar(_)
            | cfg_mask_core::CompileError::DfaStateLimitExceeded { .. })
    ));
    assert!(t2.elapsed() < std::time::Duration::from_secs(2));

    // Depth-30 matching 2-way anyOf DAG compiles promptly and accepts [1].
    let dag_anyof_match = build_dag_schema(30, "anyOf", 2, serde_json::json!({"type": "integer"}));
    let t3 = std::time::Instant::now();
    let g_ok =
        CompiledGrammar::compile_json_schema(&dag_anyof_match, &vocab, CompileLimits::default())
            .expect("depth-30 matching anyOf DAG should compile in linear time");
    assert!(t3.elapsed() < std::time::Duration::from_secs(2));
    assert!(trace_instance_bytes(&g_ok, 1, b"[1]"));
    assert!(!trace_instance_bytes(&g_ok, 1, b"[2]"));
}
