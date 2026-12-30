//! Benchmark subcommand execution with optional speculative metrics and `--max-p50-us` latency guard.

use cfg_mask_core::{CompileLimits, CompiledGrammar, SpeculativeNode, SpeculativeTree, VocabIndex};
use serde_json::{json, Value};
use std::time::Instant;

pub(crate) const DEFAULT_BENCH_SCHEMA: &str = r#"{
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
    "ok": { "type": "boolean" }
  },
  "required": ["id", "name", "tags", "ok"],
  "additionalProperties": false
}"#;

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = if *state == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        *state
    };
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn percentile_ns(sorted: &[u64], num: usize, den: usize) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) * num) / den;
    sorted[idx] as f64 / 1_000.0
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn measure_speculative_block(vocab: &VocabIndex, grammar: &CompiledGrammar) -> Value {
    let mut st = grammar.new_state();
    let v = vocab.vocab_size();
    let open_tid = (0..v as u32)
        .find(|&t| vocab.token_bytes(t) == Some(b"{\"id\":"))
        .or_else(|| (0..v as u32).find(|&t| vocab.token_bytes(t) == Some(b"{")))
        .unwrap_or(1);
    let _ = st.advance_token(open_tid);
    let base_snap = st.snapshot();

    let iters = 200usize;
    let mut snap_ns = Vec::with_capacity(iters);
    let mut batch_ns = Vec::with_capacity(iters);
    let mut tree_ns = Vec::with_capacity(iters);

    for _ in 0..32 {
        let s = st.snapshot();
        let _ = st.restore(&s);
    }
    for _ in 0..iters {
        let t0 = Instant::now();
        let s = st.snapshot();
        let _ = st.restore(&s);
        snap_ns.push(t0.elapsed().as_nanos() as u64);
    }

    let find_byte = |b: u8| -> u32 {
        (0..v as u32)
            .find(|&t| vocab.token_bytes(t) == Some(&[b]))
            .unwrap_or(1)
    };
    let batch_k8 = [
        find_byte(b'1'),
        find_byte(b'2'),
        find_byte(b'3'),
        find_byte(b','),
        find_byte(b'"'),
        find_byte(b'o'),
        find_byte(b'k'),
        find_byte(b'"'),
    ];
    for _ in 0..iters {
        let _ = st.restore(&base_snap);
        let t0 = Instant::now();
        let _ = st.accept_batch(&batch_k8);
        batch_ns.push(t0.elapsed().as_nanos() as u64);
    }
    let _ = st.restore(&base_snap);

    let tree_m8 = SpeculativeTree::new(vec![
        SpeculativeNode {
            parent: None,
            token_id: None,
        },
        SpeculativeNode {
            parent: Some(0),
            token_id: Some(find_byte(b'1')),
        },
        SpeculativeNode {
            parent: Some(0),
            token_id: Some(find_byte(b'2')),
        },
        SpeculativeNode {
            parent: Some(1),
            token_id: Some(find_byte(b'0')),
        },
        SpeculativeNode {
            parent: Some(1),
            token_id: Some(find_byte(b',')),
        },
        SpeculativeNode {
            parent: Some(2),
            token_id: Some(find_byte(b'5')),
        },
        SpeculativeNode {
            parent: Some(3),
            token_id: Some(find_byte(b',')),
        },
        SpeculativeNode {
            parent: Some(5),
            token_id: Some(find_byte(b',')),
        },
    ])
    .expect("valid speculative benchmark tree");
    let mut tree_words = vec![0u64; tree_m8.len() * grammar.bitset_stride_u64()];
    for _ in 0..iters {
        let t0 = Instant::now();
        let _ = st.mask_speculative_tree_into(&tree_m8, &mut tree_words);
        tree_ns.push(t0.elapsed().as_nanos() as u64);
    }

    snap_ns.sort_unstable();
    batch_ns.sort_unstable();
    tree_ns.sort_unstable();

    json!({
        "iterations": iters,
        "snapshot_restore_o1_us": {
            "p50": round2(percentile_ns(&snap_ns, 50, 100)),
            "p99": round2(percentile_ns(&snap_ns, 99, 100)),
        },
        "accept_batch_k8_us": {
            "p50": round2(percentile_ns(&batch_ns, 50, 100)),
            "p99": round2(percentile_ns(&batch_ns, 99, 100)),
        },
        "mask_speculative_tree_m8_us": {
            "p50": round2(percentile_ns(&tree_ns, 50, 100)),
            "p99": round2(percentile_ns(&tree_ns, 99, 100)),
        },
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_bench(
    vocab: &VocabIndex,
    schema: Option<&str>,
    ebnf: Option<&str>,
    steps: usize,
    seed: u64,
    emit_json: bool,
    speculative: bool,
    max_p50_us: Option<f64>,
    lim: CompileLimits,
) -> Result<i32, (i32, String)> {
    let t_comp = Instant::now();
    let (grammar, check_json) = match (schema, ebnf) {
        (Some(_), Some(_)) => return Err((2, "specify at most one of --schema or --ebnf".into())),
        (None, Some(g)) => (
            CompiledGrammar::compile_ebnf(g, vocab, lim).map_err(|e| (2, e.to_string()))?,
            false,
        ),
        (Some(s), None) => (
            CompiledGrammar::compile_json_schema(s, vocab, lim).map_err(|e| (2, e.to_string()))?,
            true,
        ),
        (None, None) => (
            CompiledGrammar::compile_json_schema(DEFAULT_BENCH_SCHEMA, vocab, lim)
                .map_err(|e| (2, e.to_string()))?,
            true,
        ),
    };
    let compile_ms = t_comp.elapsed().as_secs_f64() * 1_000.0;

    let v = vocab.vocab_size();
    let stride = grammar.bitset_stride_u64();
    let mut bitmask = vec![0u64; stride];
    let mut logits = vec![0.25f32; v];
    let mut rng = seed;

    let mut bitmask_ns = Vec::with_capacity(steps);
    let mut mask_f32_ns = Vec::with_capacity(steps);
    let mut step_total_ns = Vec::with_capacity(steps);

    let mut state = grammar.new_state();
    let mut cur_trace = Vec::with_capacity(128);
    let mut trace_steps = 0usize;
    let mut completed_traces = 0usize;
    let mut invalid_json = 0usize;

    // Warmup 128 steps
    for _ in 0..128 {
        state.write_valid_bitmask(&mut bitmask);
        state.apply_logit_mask_f32(&mut logits);
    }

    for _ in 0..steps.max(1) {
        logits.fill(0.25f32);
        let t0 = Instant::now();
        state.write_valid_bitmask(&mut bitmask);
        let t1 = Instant::now();
        state.apply_logit_mask_f32(&mut logits);
        let t2 = Instant::now();

        let eos = grammar.eos_token_id();
        let chosen =
            if trace_steps >= 24 && (bitmask[eos as usize >> 6] & (1u64 << (eos & 63))) != 0 {
                eos
            } else {
                let total_ones: u32 = bitmask.iter().map(|w| w.count_ones()).sum();
                if total_ones == 0 {
                    return Err((1, "matcher reached dead-end with zero valid tokens".into()));
                }
                let mut rank = (xorshift64(&mut rng) % (total_ones as u64)) as u32;
                let mut pick = 0u32;
                for (wi, &w) in bitmask.iter().enumerate() {
                    let ones = w.count_ones();
                    if rank < ones {
                        let mut bits = w;
                        for _ in 0..rank {
                            bits &= bits - 1;
                        }
                        pick = (wi * 64 + bits.trailing_zeros() as usize) as u32;
                        break;
                    }
                    rank -= ones;
                }
                pick
            };

        let reached_eos = state
            .advance_token(chosen)
            .map_err(|e| (1, format!("advance_token failed: {e}")))?;
        let t3 = Instant::now();

        bitmask_ns.push((t1 - t0).as_nanos() as u64);
        mask_f32_ns.push((t2 - t1).as_nanos() as u64);
        step_total_ns.push(((t1 - t0) + (t3 - t2)).as_nanos() as u64);

        if reached_eos {
            completed_traces += 1;
            if check_json && serde_json::from_slice::<Value>(&cur_trace).is_err() {
                invalid_json += 1;
            }
            cur_trace.clear();
            trace_steps = 0;
            state.reset();
        } else {
            cur_trace.extend_from_slice(vocab.token_bytes(chosen).unwrap_or(&[]));
            trace_steps += 1;
        }
    }

    bitmask_ns.sort_unstable();
    mask_f32_ns.sort_unstable();
    step_total_ns.sort_unstable();

    let mask_f32_p50 = percentile_ns(&mask_f32_ns, 50, 100);
    let latency_guard_passed = max_p50_us.map(|limit| mask_f32_p50 <= limit);
    let spec_block = speculative.then(|| measure_speculative_block(vocab, &grammar));

    let mut report = json!({
        "vocab_size": v,
        "num_pda_states": grammar.num_pda_states(),
        "steps": steps,
        "seed": seed,
        "compile_ms": round2(compile_ms),
        "write_valid_bitmask_us": {
            "p50": round2(percentile_ns(&bitmask_ns, 50, 100)),
            "p95": round2(percentile_ns(&bitmask_ns, 95, 100)),
            "p99": round2(percentile_ns(&bitmask_ns, 99, 100)),
        },
        "apply_logit_mask_f32_us": {
            "p50": round2(mask_f32_p50),
            "p95": round2(percentile_ns(&mask_f32_ns, 95, 100)),
            "p99": round2(percentile_ns(&mask_f32_ns, 99, 100)),
        },
        "bitmask_plus_advance_us": {
            "p50": round2(percentile_ns(&step_total_ns, 50, 100)),
            "p99": round2(percentile_ns(&step_total_ns, 99, 100)),
        },
        "completed_traces": completed_traces,
        "invalid_json_traces": invalid_json,
    });
    if let Some(sb) = &spec_block {
        report["speculative"] = sb.clone();
    }
    if let (Some(limit), Some(ok)) = (max_p50_us, latency_guard_passed) {
        report["max_p50_us"] = json!(limit);
        report["latency_guard_passed"] = json!(ok);
    }

    if emit_json {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        println!(
            "vocab={} states={} compile={:.2}ms | bitmask p50={:.2}us p99={:.2}us | mask_f32 p50={:.2}us p99={:.2}us | traces={} invalid_json={}",
            v,
            grammar.num_pda_states(),
            compile_ms,
            percentile_ns(&bitmask_ns, 50, 100),
            percentile_ns(&bitmask_ns, 99, 100),
            mask_f32_p50,
            percentile_ns(&mask_f32_ns, 99, 100),
            completed_traces,
            invalid_json,
        );
        if let Some(sb) = &spec_block {
            println!(
                "speculative: snapshot_restore p50={}us | accept_batch_k8 p50={}us | tree_m8 p50={}us",
                sb["snapshot_restore_o1_us"]["p50"],
                sb["accept_batch_k8_us"]["p50"],
                sb["mask_speculative_tree_m8_us"]["p50"],
            );
        }
    }

    if invalid_json != 0 {
        return Ok(1);
    }
    if let Some(limit) = max_p50_us {
        if mask_f32_p50 > limit {
            eprintln!(
                "error: apply_logit_mask_f32 p50 {:.2} us exceeded --max-p50-us {:.2} us",
                mask_f32_p50, limit
            );
            return Ok(1);
        }
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::run_bench;
    use cfg_mask_core::{CompileLimits, VocabIndex};

    #[test]
    fn max_p50_us_guard_rejects_impossible_threshold_and_accepts_generous_bound() {
        let vocab = VocabIndex::synthetic_bpe(512).unwrap();
        let rc_fail = run_bench(
            &vocab,
            None,
            None,
            100,
            42,
            false,
            true,
            Some(0.0001),
            CompileLimits::default(),
        )
        .unwrap();
        assert_eq!(rc_fail, 1);

        let rc_ok = run_bench(
            &vocab,
            None,
            None,
            100,
            42,
            false,
            true,
            Some(10_000.0),
            CompileLimits::default(),
        )
        .unwrap();
        assert_eq!(rc_ok, 0);
    }
}
