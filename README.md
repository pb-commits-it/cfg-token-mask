# cfg-token-mask

Pushdown JSON-Schema (Draft 2020-12) and EBNF token-mask compiler over byte-level BPE vocabularies in Rust and Python (`PyO3` `abi3-py310`), delivering **5.46 µs p50** in-place `f32` logit masking and **0.04 µs p50** O(1) persistent snapshots at `V = 128,000` on CPU with zero C++, LLVM, or `torch` build dependencies.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/cfg-token-mask-plate-dark.svg">
  <img alt="cfg-token-mask compile and decode pipeline and measured CPU step latency across 32K, 128K, and 256K BPE vocabularies" src="assets/cfg-token-mask-plate.svg" width="100%">
</picture>

## Why This Exists

Constrained decoding keeps structured LLM outputs (`JSON Schema`, `EBNF` DSLs) syntactically and semantically valid by masking disallowed token logits to `-inf` before sampling. Staying off the GPU decode critical path requires keeping total host CPU work under **35 µs per step** at `V = 128,000` (`512 KiB` of `float32` logits).

Three engineering bottlenecks break straightforward implementations:

1. **Out-of-place mask application blows the budget before touching a grammar:** On an `AMD Ryzen 7 9700X`, evaluating `np.where(mask, logits, -np.inf)` over `128,000` `float32` logits (`128 KiB` `bool` mask + `512 KiB` output allocation) takes **53.85 µs p50** (`100.31 µs` p99, `n = 500` unloaded) and **104.35 µs p50** under concurrent load—already `1.5x–3.0x` over a `35 µs` step budget with zero grammar logic.
2. **Byte-level BPE tokens split UTF-8 codepoints and fuse grammar boundaries:** Real tokenizers (`ByteLevel` GPT/Llama/Qwen and SentencePiece `ByteFallback`) split 3-byte CJK and 4-byte emoji sequences across adjacent tokens (`[0xF0, 0x9F]` + `[0xA6, 0x80]`) while fusing structural punctuation (`{"id":`, `"},`, `]}`) into single tokens.
3. **Untrusted schemas create severe DoS surfaces:** Pathological bounded regex quantifiers (`(a{1,500}){1,500}`), non-consuming `$ref`/`anyOf` DAGs, and `2^K` optional-property permutations can exhaust gigabytes of RAM or overflow the native call stack unless bounded at every lowering stage.

## Architecture & What Did Not Work

- **64-byte-aligned byte radix trie (`VocabIndex`):** Token byte strings (`<= 512 B` per token) are indexed into `#[repr(C, align(64))]` compressed radix nodes (`CacheAlignedTrieNode`, exact `64 B` size and alignment) annotated with RFC 3629 `Utf8Carry` state, while JSON-Schema and regex automata lower Unicode scalar ranges directly into non-surrogate RFC 3629 UTF-8 byte transitions (rejecting `0xC0..=0xC1` overlongs, `U+D800..=U+DFFF` surrogates, and premature string closes mid-codepoint; explicit `\xNN` byte escapes in raw EBNF rules match raw bytes).
- **L1-resident `[u64]` bitsets + suffix-grouped mid-token pops (`CompiledGrammar`):** Each deterministic pushdown state precomputes `ceil(V / 64)` `u64` words (`16,000 B` at `128K`, fitting inside a `48 KiB` L1d cache). Tokens consumed within the active rule frame resolve in `O(1)` bitset lookup; trie branches that pop the active frame mid-token are grouped by distinct byte suffix and intersected against caller return frames at decode time.
- **Word-skipping branchless `f32` scan & zero-copy PEP 3118 `Py_buffer`:** `apply_logit_mask_f32` skips `u64::MAX` words (`0` stores), vector-fills `0` words (`64` `-inf` stores), and scans mixed words in 8-wide byte blocks directly inside the caller's writable C-contiguous `numpy.float32` or CPU `torch.Tensor` buffer (`0` heap copies, `0` `torch` link dependencies).
- **What did not work during development:**
  - *Full `2^K` key-order subsets on wide objects:* Tracking arbitrary key permutations via bitmask subsets (`2^K` states) passes the 23 Draft 2020-12 positive/negative conformance vectors (`tests/fixtures/json_schema_draft2020_12.json`) cleanly up to `K = 10` properties, but blows up past `K > 10` and duplicates inline pattern DFAs if sub-rules are not shared. `cfg-token-mask` uses shared `RuleRef` property sub-rules with exact arbitrary-order subsets for `K <= 10` and switches to `O(K)` declaration-order lowering for `K > 10`.
  - *Unconditional stack-scratch bitmask copies:* Copying `16 KiB–32 KiB` bitmasks onto a stack buffer before `apply_logit_mask_f32` doubled L1 traffic on unambiguous states. Fast-pathing single-configuration states directly over the precomputed `[u64]` slice cut `128K` masking latency to `5.23 µs` p50.

## Measured CPU Benchmarks (v0.2.0)

Recorded on a single `AMD Ryzen 7 9700X 8-Core Processor` (16 threads, Linux x86_64, `rustc 1.100.1 --release --offline --locked`, `Python 3.12.3` stdlib PEP 3118 `array`/`memoryview`, recorded 1-min host load average `54.61–58.92` during measurement). End-to-end GPU decode throughput (`benchmarks/optional_gpu_decode.py`) is **not measured** on this host (no GPU required for local verification).

| Operation | Vocab (`V`) | p50 (`µs`) | p95 (`µs`) | p99 (`µs`) | Conformance / Notes |
|---|---:|---:|---:|---:|---|
| `MaskState::write_valid_bitmask` | `32,000` | `0.29` | `0.70` | `0.96` | `10,000` steps (`seed=42`), `0` invalid JSON |
| `MaskState::apply_logit_mask_f32` | `32,000` | `1.63` | `15.82` | `19.24` | In-place `128 KiB` `f32` scan |
| **`MaskState::write_valid_bitmask`** | **`128,000`** | **`0.89`** | **`2.38`** | **`3.55`** | **`39.3x` under `35 µs` target (`16 KiB` `[u64]`)** |
| **`MaskState::apply_logit_mask_f32`** | **`128,000`** | **`5.46`** | **`58.88`** | **`73.73`** | **`6.4x` under `35 µs` p50 target (`512 KiB` `f32`, guard PASS)** |
| `MaskState::snapshot` + `restore` (O(1)) | `128,000` | `0.04` | — | `0.05` | Persistent `Arc` refcount + 32B `pda_fingerprint` check (`n = 200`) |
| `MaskState::accept_batch` (`k = 8`) | `128,000` | `0.24` | — | `0.35` | 8-token draft verification (`n = 200`) |
| `MaskState::mask_speculative_tree_into` (`M = 8`) | `128,000` | `1.49` | — | `1.94` | 8-node speculative tree bitmask table (`n = 200`) |
| `PyO3 Matcher.mask_logits_inplace` (1-D) | `128,000` | `4.50` | `5.36` | `6.21` | Zero-copy `Py_buffer` (`n = 2,000` stdlib `array('f')`) |
| `PyO3 apply_mask_batch` (`B = 4`, 2-D) | `128,000` | `19.83` | `24.40` | `90.90` | `4.96 µs/seq`, GIL-held zero-copy 2-D `memoryview` (`n = 500`) |
| `PyO3 apply_mask_batch` (`B = 16`, 2-D) | `128,000` | `88.66` | `234.41` | `3101.23` | `5.54 µs/seq`, GIL-held zero-copy 2-D `memoryview` (`n = 200`) |
| `PyO3 apply_mask_batch` (`B = 64`, 2-D) | `128,000` | `3877.10` | `7973.35` | `9637.97` | Parallel `std::thread::scope` (`n = 80`; tail reflects load avg `~55`) |
| `MaskState::write_valid_bitmask` | `256,000` | `1.64` | `3.67` | `5.23` | `32 KiB` packed `[u64]` bitset |
| `MaskState::apply_logit_mask_f32` | `256,000` | `11.59` | `121.80` | `153.01` | In-place `1 MiB` `f32` scan |
| Baseline (v0.1): `numpy.where(mask, logits, -inf)` | `128,000` | `53.85` | — | `100.31` | Out-of-place (`n = 500` unloaded; `104.35 µs` p50 paired) |
| Optional GPU decode (`optional_gpu_decode.py`) | `128,000` | not measured | not measured | not measured | Optional `12 GB` CUDA harness (`--dry-run-cpu` in local `scripts/verify.sh`) |

Additional verified metrics (v0.2.0, same host, load average `54.89–58.92`):

- **Random walk & Draft 2020-12 soundness:** `50,000 / 50,000` seeded random constrained logit walks over a `128,000`-token synthetic BPE vocabulary (including split multi-byte UTF-8 and recursive `$defs`/`$ref` + `anyOf` + `pattern`), plus `2,000` randomized walks across 10 extended Draft 2020-12 numeric/string/value-canonical `oneOf` schemas verified by an independent exact-decimal semantic oracle and Python `jsonschema.Draft202012Validator` (`0` invalid emissions, `0` dead-ends).
- **Criterion microbenchmarks (`cargo bench --offline --locked --bench step_latency`):**
  - `token_mask_step`: `write_valid_bitmask` median `0.051 µs` (`32K`), `0.266 µs` (`128K`), `0.495 µs` (`256K`); `apply_logit_mask_f32` median `3.188 µs` (`32K`), `7.184 µs` (`128K`), `36.37 µs` (`256K`).
  - `speculative_batch`: `snapshot_restore_o1` median `69.1 ns` (`32K`), `29.5 ns` (`128K`), `44.5 ns` (`256K`); `accept_batch_k8` median `0.442 µs` (`32K`), `0.231 µs` (`128K`), `0.239 µs` (`256K`); `mask_speculative_tree_m8` median `1.579 µs` (`32K`), `1.408 µs` (`128K`), `2.603 µs` (`256K`).
  - Cold-start artifact loading (`128K` vs `503.92 ms` full schema compile): `.cfgm` v1 `from_cfgm_bytes_with_vocab` median **`6.31 ms`** (`0.92 ms` at `32K`, `10.52 ms` at `256K`), standalone `.cfgm` v1 `from_cfgm_bytes_standalone` (full validated `VocabIndex` + `CompiledGrammar` without `TrieBuilder` rebuild) median **`29.96 ms`** (`3.06 ms` at `32K`, `63.57 ms` at `256K`), and `CTMK\x01` `from_cache_bytes_128k` median **`7.40 ms`** (accelerated via shared slicing-by-8 Castagnoli CRC-32C).

### Reproduce Locally

`./scripts/verify.sh` runs the complete offline Rust + PyO3 verification suite locally (`LC_ALL=C`, formatting, optional Rust `1.85.0` MSRV check when installed, clippy `-D warnings`, release tests including 50,000 128K BPE walks and `proptest`, Criterion smoke test, CLI Draft 2020-12 conformance, CLI `explain --json` smoke, CLI 128K `bench --speculative` with recorded host load average, offline Python ABI3 extension build via `maturin` or direct `cargo build --release --offline --locked -p cfg-mask-py`, `pytest`, and CPU dry-run decode). Pass `ENFORCE_LATENCY_GUARD=1 ./scripts/verify.sh` to enforce `--max-p50-us 35.0`, `SKIP_PYTHON=1 ./scripts/verify.sh` for Rust-only checks, or `RUN_SECURITY_CHECKS=1 ./scripts/verify.sh` when local offline `gitleaks` and `cargo-audit` binaries are installed.

```bash
ENFORCE_LATENCY_GUARD=1 ./scripts/verify.sh
cargo run --release --offline --locked -p cfg-mask-cli -- bench --synthetic-vocab 128000 --steps 10000 --seed 42 --speculative --max-p50-us 35.0 --json
cargo bench --offline --locked --bench step_latency
```

## Quickstart

### Python (`cfg_token_mask` Zero-Copy Buffer Protocol)

```bash
maturin develop --release -m crates/cfg-mask-py/Cargo.toml
```

```python
import numpy as np
import cfg_token_mask

vocab = cfg_token_mask.VocabIndex.from_hf_tokenizer_json(open("tokenizer.json", "rb").read())
grammar = cfg_token_mask.CompiledGrammar.from_json_schema(
    '{"type":"object","properties":{"id":{"type":"integer"},"ok":{"type":"boolean"}},'
    '"required":["id","ok"],"additionalProperties":false}',
    vocab,
)
matcher = grammar.new_matcher()

logits = np.zeros(vocab.vocab_size, dtype=np.float32)
matcher.mask_logits_inplace(logits)  # Zero-copy PEP 3118 in-place -inf mask (also accepts CPU torch.float32.numpy())
next_token = int(np.argmax(logits))
reached_eos = matcher.advance_token(next_token)

# O(1) snapshot/restore, batched draft verification, 2-D zero-copy batch masking, and .cfgm v1 persistence:
snap = matcher.snapshot()
batch_res = matcher.accept_batch([next_token])  # .accepted, .reached_eos, .first_error
matcher.restore(snap)

batch_logits = np.zeros((2, vocab.vocab_size), dtype=np.float32)
cfg_token_mask.apply_mask_batch([matcher, grammar.new_matcher()], batch_logits)  # GIL-held disjoint row writes

cfgm_bytes = grammar.to_cfgm_bytes(vocab)
vocab2, grammar2 = cfg_token_mask.CompiledGrammar.from_cfgm_bytes(cfgm_bytes)
```

- **GIL-held zero-copy 2-D safety contract:** `apply_mask_batch(matchers, float32_2d_buf)` validates homogeneous `vocab_size == V` across all matchers and holds the GIL from `PyObject_GetBuffer` through disjoint `std::thread::scope` row writes (capped at `min(cpus, B, 16)` above the measured parallel crossover `B >= 8 && B * V >= 2_097_152`, 4 MiB per worker) until `PyBuffer_Release`, with zero Python C-API calls inside worker threads. Read-only, Fortran/transposed, row/column-strided, unaligned, or wrong-rank/dtype buffers fail closed with `BufferError` or `ValueError`. `.cfgm` loaders expose optional `max_decoded_bytes` (default `256 MiB`) and release the GIL (`py.detach`) strictly over immutable byte buffers.

### Rust (`cfg-mask-core`)

```rust
use cfg_mask_core::{CompileLimits, CompiledGrammar, SpeculativeNode, SpeculativeTree, VocabIndex};

let vocab = VocabIndex::synthetic_bpe(128_000)?;
let grammar = CompiledGrammar::compile_ebnf(
    r#"expr ::= term (("+" | "-") term)* ; term ::= [0-9]+ | "(" expr ")" ;"#,
    &vocab,
    CompileLimits::default(),
)?;
let mut state = grammar.new_state();
let mut logits = vec![0.0f32; vocab.vocab_size()];
state.apply_logit_mask_f32(&mut logits);

// O(1) fingerprinted persistent snapshot/restore and speculative lookahead:
let checkpoint = state.snapshot();
let batch = state.accept_batch(&[1 + b'(' as u32, 1 + b'1' as u32])?;
state.restore(&checkpoint)?; // validates canonical pda_fingerprint in O(1)
let tree = SpeculativeTree::new(vec![
    SpeculativeNode { parent: None, token_id: None },
    SpeculativeNode { parent: Some(0), token_id: Some(1 + b'1' as u32) },
])?;
let lookahead = state.mask_speculative_tree(&tree)?; // 16 MiB default cap; or mask_speculative_tree_into
```

- **Deterministic compilation & O(1) snapshots:** PDA determinization produces byte-identical state numbering and canonical 32-byte `pda_fingerprint` hashes across runs. `MaskState` / `OwnedMaskState` store persistent `Arc`-linked pushdown stacks (with iterative `Drop` for 2,048-deep chains), making `snapshot()`/`restore(&snap)` O(1) while rejecting cross-grammar or different-`CompileLimits` restores with `StepError::SnapshotGrammarMismatch`. Speculative lookahead supports `accept_batch`, `accept_batch_atomic`, `mask_speculative_tree` (default `16 MiB` bitmask cap, `<= 4,096` nodes), caller-buffered `mask_speculative_tree_into`, and zero-intermediate `apply_speculative_tree_logits_f32`.

### CLI (`cfg-token-mask`)

```bash
cfg-token-mask compile --vocab tokenizer.json --schema schema.json -o schema.cfgm   # --format cfgm|ctmk (auto-inferred)
cfg-token-mask explain --vocab tokenizer.json --schema schema.json --json           # PDA metrics, lowering stats & conflict hotspots
cfg-token-mask trace   --cache schema.cfgm --input - --stream --top-tokens 8        # Streaming NDJSON debugger (auto-detects CFGM/CTMK)
cfg-token-mask trace   --cache schema.cfgm --tokens 123,34,105,100,34,58,49,125,0 --json
cfg-token-mask conformance --suite tests/fixtures/json_schema_draft2020_12.json
```

- `compile` infers `.cfgm` v1 vs `CTMK\x01` from the output extension (or explicit `--format cfgm|ctmk`) and accepts `--max-decoded-bytes <B>`.
- `explain` reports PDA state/row counts, `SchemaLoweringStats` (`subset_objects`, `ordered_objects`, numeric/string constrained fields, `oneOf` disambiguation modes), first-byte `conflict_hotspots`, and initial allowed-token samples (emitting structured diagnostic JSON on compile errors with exit code `2`).
- `trace` auto-detects `CFGM` (including standalone loading without `--vocab`) vs `CTMK` magic, accepts `--input <file | ->` (stdin streaming) or `--tokens <id,id,...>`, and supports quiet mode (default), `--verbose`, `--json`, or per-step NDJSON `--stream` with exact rejection byte offset and expected-token samples.

Exit codes: `0` success, `1` conformance or token-step rejection, `2` invalid grammar or resource limit exceeded.

## Supported Grammar Surface, Security Bounds & Limits

- **JSON Schema Draft 2020-12 (fail-closed keyword validation):** `type` (single or union array, including sibling `type` with `anyOf`/`oneOf` over non-`$ref` branches), `const`, `enum` (filtered against all sibling validation keywords), `properties`, `required`, `additionalProperties` (`bool` or subschema, with full RFC 8259 `\uXXXX` and surrogate-pair key-escape equivalence so escaped keys cannot bypass property schemas), `items`, `prefixItems`, `minItems`, `maxItems`, `minLength`, `maxLength`, ECMA-262 `pattern`, numeric `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf`, `anyOf`, exact value-canonical `oneOf` (6-way JSON value-type partitioning unifying `integer`/`number` over canonical non-exponent numeric spellings `L_canon_num`, decoded-UTF-8 string XOR wrapped once, full untyped-branch Draft 2020-12 domain modeling, and value-canonical tagged-union / key-incompatibility object disjointness proofs, failing closed on unprovably disjoint non-regular branches), and local JSON Pointer `$defs` / `$ref` (including guarded cyclic `$ref`). Unsupported validation keywords (`allOf`, `not`, `uniqueItems`, `patternProperties`, `format`, `if`/`then`/`else`, simultaneous `anyOf`+`oneOf`) return `Err(CompileError::InvalidJsonSchema)` rather than silently widening the grammar. Constrained strings (`pattern`/`minLength`/`maxLength`) emit unescaped UTF-8, short `\"`/`\\`/`\/`/`\b`/`\f`/`\n`/`\r`/`\t` escapes, and `\u00XX` control escapes (`U+0000`–`U+001F`). Integer bounds parse exactly via `i64`/`u64`, while fractional `f64` bounds and `multipleOf` preserve Rust's shortest round-trip decimal precision (~17 significant digits); constrained numbers omit scientific exponents and bound significands to 18 integer digits (`[-999_999_999_999_999_999, 999_999_999_999_999_999]`) and 12 fractional digits (schemas whose feasible values lie entirely outside this domain fail closed with `CompileError::UnproductiveGrammar`), and inter-token whitespace runs cap at 8 characters.
- **Object key ordering policy:** Objects with `<= 10` properties allow arbitrary key order via exact subset bitmasks (`0` duplicate keys); objects with `> 10` properties emit keys in canonical declaration order (`O(K)` states) bounded by a `262,144`-unit IR branch budget (~320 consecutive optional properties).
- **Untrusted input & cache hardening (`CompileLimits`):**
  - `max_schema_bytes`: `1,048,576` (`1 MiB` default; `16 MiB` Python ceiling).
  - `max_dfa_states`: `65,536` default (`262,144` hard ceiling), bounding NFA states, cumulative DFA subset memory, and regex/EBNF/`$ref` nesting depth (`<= 128`).
  - `max_stack_depth`: `512` default (`2,048` hard ceiling), enforced dead-end-free via Dijkstra `O((N + E) log N)` `min_stack_need` analysis.
  - Active pushdown configurations cap at `256` (`4,096` call-step work budget/byte), failing closed with `CompileError::AmbiguityLimitExceeded` or `StepError::ConfigLimitExceeded` rather than silently dropping valid parses.
  - `CTMK\x01` cache deserialization verifies magic/version/endianness, shared slicing-by-8 Castagnoli `crc32c` corruption checks, cryptographic `SHA-256` re-derivation of the embedded token table against `expected_vocab_sha` (plus optional `expected_grammar_sha` staleness check via `from_cache_bytes_verified`), zeroed trailing bitset bits, call-graph acyclicity, and exact `min_stack_need` invariants. Dense `CTMK` re-serialization is size-checked (`try_to_cache_bytes`, bounded by `DEFAULT_MAX_CFGM_DECODED_BYTES`) so deduplicated `.cfgm` grammars cannot trigger unbounded dense expansion.
  - **Deterministic `.cfgm` v1 precompiled artifacts:** Embeds a 128-byte header, 64-byte aligned section directory (`TRIE`, `BITS`, `PDAS`, `INIT`), deduplicated sparse/dense/zero/ones bitset rows, and packed 24-byte/node vocabulary radix trie tables that unpack directly into 64B-aligned `VocabIndex` RAM without rebuilding `TrieBuilder` (`CompiledArtifact::from_cfgm_bytes`, or `CompiledGrammar::from_cfgm_bytes_with_vocab` to skip `TRIE` decode against a resident vocabulary). Every `.cfgm` loader enforces a strict pre-allocation decoded-size anti-DoS budget (`DEFAULT_MAX_CFGM_DECODED_BYTES = 256 MiB`, configurable via `*_with_budget` and `to_cfgm_bytes_with_budget`) and `vocab_size <= 2_000_000` before allocating decoded tables, plus single-pass trie acyclicity/carry/token-path validation and `INIT` fingerprint verification. (`CRC-32C` and header `SHA-256` hashes detect accidental corruption or stale artifacts, not adversarial forgery of `BITS`/`PDAS` payloads; only an external MAC/signature or recompiling from source authenticates untrusted artifact bytes.)

## License

MIT — Copyright (c) 2026 Paul E. Bergeron. See [`LICENSE`](LICENSE).
