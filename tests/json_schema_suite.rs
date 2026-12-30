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
        r#"{"type":"integer","minimum":5}"#,
        r#"{"type":"array","items":{"type":"string"},"uniqueItems":true}"#,
        r#"{"type":"object","properties":{"id":{"type":"integer"}},"requried":["id"]}"#,
        r##"{"$defs":{"A":{"type":"string"}},"$ref":"#/$defs/A","minLength":3}"##,
    ] {
        let res =
            CompiledGrammar::compile_json_schema(unsupported, &vocab, CompileLimits::default());
        assert!(
            matches!(res, Err(cfg_mask_core::CompileError::InvalidJsonSchema(_))),
            "unsupported schema {unsupported} must fail closed instead of silently widening: {res:?}"
        );
    }
}
