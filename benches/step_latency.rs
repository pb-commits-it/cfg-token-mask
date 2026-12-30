//! Criterion CPU benchmark across 32K, 128K, and 256K BPE vocabularies.

use cfg_mask_core::{
    CompileLimits, CompiledArtifact, CompiledGrammar, SpeculativeNode, SpeculativeTree, VocabIndex,
};
use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use std::time::Duration;

const BENCH_SCHEMA: &str = r#"{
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

fn bench_step_latency(c: &mut Criterion) {
    let lim = CompileLimits::default();
    let mut group = c.benchmark_group("token_mask_step");
    group.warm_up_time(Duration::from_millis(500));
    group.measurement_time(Duration::from_secs(2));
    group.sample_size(60);

    for &vocab_size in &[32_000usize, 128_000, 256_000] {
        let vocab = VocabIndex::synthetic_bpe(vocab_size).expect("synthetic vocab");
        let grammar = CompiledGrammar::compile_json_schema(BENCH_SCHEMA, &vocab, lim)
            .expect("compile benchmark schema");

        // Advance two tokens into mid-object state (`{"id":`) for realistic active bitmask density
        let mut mid_state = grammar.new_state();
        let brace_tid = (0..vocab_size as u32)
            .find(|&t| vocab.token_bytes(t) == Some(b"{\"id\":"))
            .unwrap_or(1 + b'{' as u32);
        mid_state
            .advance_token(brace_tid)
            .expect("advance mid-object token");

        let mut out_words = vec![0u64; grammar.bitset_stride_u64()];
        group.bench_with_input(
            BenchmarkId::new("write_valid_bitmask", vocab_size),
            &vocab_size,
            |b, _| {
                b.iter(|| {
                    mid_state.write_valid_bitmask(black_box(&mut out_words));
                    black_box(out_words[0])
                });
            },
        );

        let mut logits = vec![0.5f32; vocab_size];
        group.bench_with_input(
            BenchmarkId::new("apply_logit_mask_f32", vocab_size),
            &vocab_size,
            |b, _| {
                b.iter(|| {
                    // `apply_logit_mask_f32` branches strictly on bitmask words (never on existing
                    // logit values), executing identical stores and bit-ops on every call.
                    mid_state.apply_logit_mask_f32(black_box(&mut logits));
                    black_box(logits[0])
                });
            },
        );
    }
    group.finish();

    let mut spec_grp = c.benchmark_group("speculative_batch");
    spec_grp.warm_up_time(Duration::from_millis(300));
    spec_grp.measurement_time(Duration::from_secs(1));
    spec_grp.sample_size(40);
    for &vocab_size in &[32_000usize, 128_000, 256_000] {
        let vocab = VocabIndex::synthetic_bpe(vocab_size).expect("synthetic vocab");
        let grammar = CompiledGrammar::compile_json_schema(BENCH_SCHEMA, &vocab, lim)
            .expect("compile benchmark schema");
        let mut st = grammar.new_state();
        let open_tid = (0..vocab_size as u32)
            .find(|&t| vocab.token_bytes(t) == Some(b"{\"id\":"))
            .unwrap_or(1 + b'{' as u32);
        st.advance_token(open_tid).expect("advance open");
        let snap = st.snapshot();

        spec_grp.bench_with_input(
            BenchmarkId::new("snapshot_restore_o1", vocab_size),
            &vocab_size,
            |b, _| {
                b.iter(|| {
                    let s = st.snapshot();
                    st.restore(black_box(&s)).unwrap();
                    black_box(st.is_terminated())
                });
            },
        );

        let batch_k8: [u32; 8] = [
            1 + b'1' as u32,
            1 + b'2' as u32,
            1 + b'3' as u32,
            1 + b',' as u32,
            1 + b'"' as u32,
            1 + b'o' as u32,
            1 + b'k' as u32,
            1 + b'"' as u32,
        ];
        spec_grp.bench_with_input(
            BenchmarkId::new("accept_batch_k8", vocab_size),
            &vocab_size,
            |b, _| {
                b.iter(|| {
                    st.restore(&snap).unwrap();
                    let res = st.accept_batch(black_box(&batch_k8)).unwrap();
                    black_box(res.accepted)
                });
            },
        );

        let tree_m8 = SpeculativeTree::new(vec![
            SpeculativeNode {
                parent: None,
                token_id: None,
            },
            SpeculativeNode {
                parent: Some(0),
                token_id: Some(1 + b'1' as u32),
            },
            SpeculativeNode {
                parent: Some(0),
                token_id: Some(1 + b'2' as u32),
            },
            SpeculativeNode {
                parent: Some(1),
                token_id: Some(1 + b'0' as u32),
            },
            SpeculativeNode {
                parent: Some(1),
                token_id: Some(1 + b',' as u32),
            },
            SpeculativeNode {
                parent: Some(2),
                token_id: Some(1 + b'5' as u32),
            },
            SpeculativeNode {
                parent: Some(3),
                token_id: Some(1 + b',' as u32),
            },
            SpeculativeNode {
                parent: Some(5),
                token_id: Some(1 + b',' as u32),
            },
        ])
        .unwrap();
        let mut tree_words = vec![0u64; tree_m8.len() * grammar.bitset_stride_u64()];
        spec_grp.bench_with_input(
            BenchmarkId::new("mask_speculative_tree_m8", vocab_size),
            &vocab_size,
            |b, _| {
                b.iter(|| {
                    let sum = st
                        .mask_speculative_tree_into(black_box(&tree_m8), black_box(&mut tree_words))
                        .unwrap();
                    black_box(sum.num_nodes)
                });
            },
        );
    }
    spec_grp.finish();

    let vocab_128k = VocabIndex::synthetic_bpe(128_000).expect("128K vocab");
    let compiled_128k =
        CompiledGrammar::compile_json_schema(BENCH_SCHEMA, &vocab_128k, lim).unwrap();
    let cache_bytes = compiled_128k.to_cache_bytes();
    let sha = vocab_128k.sha256();

    let mut cache_grp = c.benchmark_group("cache_128k");
    cache_grp.warm_up_time(Duration::from_millis(300));
    cache_grp.measurement_time(Duration::from_secs(1));
    cache_grp.sample_size(30);
    cache_grp.bench_function("from_cache_bytes_128k", |b| {
        b.iter(|| {
            let g = CompiledGrammar::from_cache_bytes(black_box(&cache_bytes), sha).unwrap();
            black_box(g.num_pda_states())
        });
    });
    cache_grp.finish();

    let mut cfgm_grp = c.benchmark_group("cfgm_cold_start");
    cfgm_grp.warm_up_time(Duration::from_millis(300));
    cfgm_grp.measurement_time(Duration::from_secs(1));
    cfgm_grp.sample_size(30);
    for &vocab_size in &[32_000usize, 128_000, 256_000] {
        let vocab = VocabIndex::synthetic_bpe(vocab_size).expect("synthetic vocab");
        let g = CompiledGrammar::compile_json_schema(BENCH_SCHEMA, &vocab, lim)
            .expect("compile cfgm benchmark schema");
        let cfgm_bytes = g.to_cfgm_bytes(&vocab).expect("serialize .cfgm");
        let g_sha = g.grammar_sha256();
        let v_sha = vocab.sha256();

        cfgm_grp.bench_with_input(
            BenchmarkId::new("from_cfgm_bytes_with_vocab", vocab_size),
            &vocab_size,
            |b, _| {
                b.iter(|| {
                    let loaded = CompiledGrammar::from_cfgm_bytes_with_vocab(
                        black_box(&cfgm_bytes),
                        &vocab,
                        Some(g_sha),
                    )
                    .unwrap();
                    black_box(loaded.num_pda_states())
                });
            },
        );
        cfgm_grp.bench_with_input(
            BenchmarkId::new("from_cfgm_bytes_standalone", vocab_size),
            &vocab_size,
            |b, _| {
                b.iter(|| {
                    let art = CompiledArtifact::from_cfgm_bytes(
                        black_box(&cfgm_bytes),
                        Some(v_sha),
                        Some(g_sha),
                    )
                    .unwrap();
                    black_box(art.grammar.num_pda_states())
                });
            },
        );
    }
    cfgm_grp.finish();
}

criterion_group!(benches, bench_step_latency);
criterion_main!(benches);
