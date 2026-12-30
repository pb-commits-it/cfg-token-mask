//! Property-based fuzzing suite (`proptest`) for UTF-8 DFAs, EBNF/JSON-Schema walks, and `CTMK\x01` caches.

use cfg_mask_core::dfa::ByteDfa;
use cfg_mask_core::{CompileLimits, CompiledGrammar, VocabIndex};
use proptest::prelude::*;
use serde_json::{json, Value};

fn fuzz_vocab() -> VocabIndex {
    let mut toks = vec![b"<eos>".to_vec()];
    for b in 0u8..=255 {
        toks.push(vec![b]);
    }
    for f in [
        &b"{\""[..],
        b"\"}",
        b"\":",
        b"\",",
        b":[",
        b"]}",
        b"true",
        b"false",
        b"null",
    ] {
        toks.push(f.to_vec());
    }
    VocabIndex::from_byte_tokens(&toks, 0).unwrap()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_utf8_codepoint_interval_dfa_matches_scalar_bounds(
        a in 0u32..=0x10FFFFu32,
        span in 0u32..=2048u32,
        probes in prop::collection::vec(0u32..=0x10FFFFu32, 16)
    ) {
        let lo = if (0xD800..=0xDFFF).contains(&a) { 0xE000 } else { a };
        let raw_hi = lo.saturating_add(span).min(0x10FFFF);
        let hi = if (0xD800..=0xDFFF).contains(&raw_hi) { 0xD7FF.min(raw_hi) } else { raw_hi };
        if lo > hi || char::from_u32(lo).is_none() || char::from_u32(hi).is_none() {
            return Ok(());
        }
        if lo <= 0xFFFF && hi <= 0xFFFF {
            let pat = format!(r"^[\u{lo:04x}-\u{hi:04x}]$");
            let dfa = ByteDfa::compile_anchored(&pat, CompileLimits::default()).unwrap();
            for p in probes.into_iter().chain([lo, hi, lo.saturating_sub(1), (hi + 1).min(0x10FFFF)]) {
                let Some(ch) = char::from_u32(p) else { continue };
                let mut buf = [0u8; 4];
                let bs = ch.encode_utf8(&mut buf).as_bytes();
                let got = dfa.advance_bytes(dfa.start_state(), bs).is_some_and(|s| dfa.is_accepting(s));
                let want = (lo..=hi).contains(&p) && !(0xD800..=0xDFFF).contains(&p);
                prop_assert_eq!(got, want);
            }
        }
    }

    #[test]
    fn prop_random_json_schema_masked_walks_always_parse(
        n_props in 1usize..=5,
        req_bits in 0u8..=31,
        min_len in 0u32..=3,
        extra_len in 1u32..=4,
        seed in any::<u64>()
    ) {
        let vocab = fuzz_vocab();
        let mut props = serde_json::Map::new();
        let mut req = Vec::new();
        for i in 0..n_props {
            let k = format!("f{i}");
            let sub = match i % 3 {
                0 => json!({ "type": "integer" }),
                1 => json!({ "type": "string", "minLength": min_len, "maxLength": min_len + extra_len }),
                _ => json!({ "type": "boolean" }),
            };
            if (req_bits >> i) & 1 != 0 {
                req.push(Value::String(k.clone()));
            }
            props.insert(k, sub);
        }
        let schema = json!({
            "type": "object",
            "properties": props,
            "required": req,
            "additionalProperties": false
        }).to_string();

        let g = CompiledGrammar::compile_json_schema(&schema, &vocab, CompileLimits::default()).unwrap();
        let mut state = g.new_state();
        let mut mask = vec![0u64; g.bitset_stride_u64()];
        let mut rng = seed | 1;
        let mut out = Vec::new();

        for step in 0..256usize {
            state.write_valid_bitmask(&mut mask);
            if step >= 24 && (mask[0] & 1) != 0 {
                prop_assert_eq!(state.advance_token(0), Ok(true));
                break;
            }
            let ones: u32 = mask.iter().map(|w| w.count_ones()).sum();
            prop_assert!(ones > 0);
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let mut rank = (rng % ones as u64) as u32;
            let mut chosen = 0u32;
            for (wi, &w) in mask.iter().enumerate() {
                let c = w.count_ones();
                if rank < c {
                    let mut b = w;
                    for _ in 0..rank { b &= b - 1; }
                    chosen = (wi * 64 + b.trailing_zeros() as usize) as u32;
                    break;
                }
                rank -= c;
            }
            if state.advance_token(chosen).unwrap() {
                break;
            }
            out.extend_from_slice(vocab.token_bytes(chosen).unwrap());
        }
        let parsed: Value = serde_json::from_slice(&out).expect("valid JSON");
        prop_assert!(parsed.is_object());
    }

    #[test]
    fn prop_ctmk_arbitrary_byte_corruption_never_panics(
        flip_idx in 0usize..4096,
        flip_mask in 1u8..=255u8,
        truncate_at in 0usize..512
    ) {
        let vocab = fuzz_vocab();
        let g = CompiledGrammar::compile_ebnf(r#"root ::= "(" root ")" | "a" ;"#, &vocab, CompileLimits::default()).unwrap();
        let bytes = g.to_cache_bytes();

        let mut flipped = bytes.clone();
        let pos = flip_idx % flipped.len();
        flipped[pos] ^= flip_mask;
        prop_assert!(CompiledGrammar::from_cache_bytes(&flipped, vocab.sha256()).is_err());

        if truncate_at < bytes.len() {
            prop_assert!(CompiledGrammar::from_cache_bytes(&bytes[..truncate_at], vocab.sha256()).is_err());
        }
    }

    #[test]
    fn prop_cfgm_arbitrary_byte_corruption_and_random_streams_never_panic(
        flip_idx in 0usize..8192,
        flip_mask in 1u8..=255u8,
        truncate_at in 0usize..1024,
        garbage in prop::collection::vec(any::<u8>(), 0..512)
    ) {
        let vocab = fuzz_vocab();
        let g = CompiledGrammar::compile_ebnf(
            r#"root ::= "(" root ")" | "a" ;"#,
            &vocab,
            CompileLimits::default(),
        )
        .unwrap();
        let bytes = g.to_cfgm_bytes(&vocab).unwrap();

        let mut flipped = bytes.clone();
        let pos = flip_idx % flipped.len();
        flipped[pos] ^= flip_mask;
        prop_assert!(cfg_mask_core::CompiledArtifact::from_cfgm_bytes(&flipped, None, None).is_err());
        prop_assert!(CompiledGrammar::from_cfgm_bytes_with_vocab(&flipped, &vocab, None).is_err());

        if truncate_at < bytes.len() {
            prop_assert!(
                cfg_mask_core::CompiledArtifact::from_cfgm_bytes(&bytes[..truncate_at], None, None)
                    .is_err()
            );
        }

        // Random byte streams must return Err cleanly without panicking or OOMing.
        prop_assert!(cfg_mask_core::CompiledArtifact::from_cfgm_bytes(&garbage, None, None).is_err());
    }
}
