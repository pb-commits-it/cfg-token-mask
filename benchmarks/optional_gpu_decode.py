#!/usr/bin/env python3
"""Optional end-to-end host-pinned logit-masking decode benchmark.

Zero GPU requirement for local verification: `--dry-run-cpu` exercises the exact PEP 3118 zero-copy
`Matcher.mask_logits_inplace` host loop over `numpy.float32` (or stdlib `array('f')` when `numpy`
is absent) without importing `torch` or touching any CUDA device. Passing
`--cuda-model <model_id_or_path>` measures unconstrained vs constrained decode tok/s on an
available CUDA GPU when explicitly run.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import random
import sys
import time
from typing import Any

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - stdlib fallback when numpy is absent
    np = None  # type: ignore

import cfg_token_mask

DEFAULT_SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "id": {"type": "integer"},
            "name": {"type": "string", "minLength": 1, "maxLength": 12},
            "tags": {
                "type": "array",
                "items": {"type": "string", "pattern": "^[a-z]{4}$"},
                "minItems": 1,
                "maxItems": 3,
            },
            "ok": {"type": "boolean"},
        },
        "required": ["id", "name", "tags", "ok"],
        "additionalProperties": False,
    }
)


def _pct_us(samples_ns: list[int], pct: int) -> float:
    if not samples_ns:
        return 0.0
    idx = ((len(samples_ns) - 1) * pct) // 100
    return round(samples_ns[idx] / 1000.0, 2)


def run_dry_cpu(vocab_size: int, steps: int, seed: int) -> dict[str, Any]:
    tokens: list[bytes] = [b"<|eot_id|>"] + [bytes([b]) for b in range(min(256, max(1, vocab_size - 1)))]
    idx = 0
    while len(tokens) < vocab_size:
        tokens.append(f"tok_{idx}".encode("utf-8"))
        idx += 1

    vocab = cfg_token_mask.VocabIndex.from_byte_tokens(tokens[:vocab_size], 0)
    grammar = cfg_token_mask.CompiledGrammar.from_json_schema(DEFAULT_SCHEMA, vocab)
    matcher = grammar.new_matcher()

    mask_ns: list[int] = []
    trace = bytearray()
    trace_steps = 0
    completed = 0
    invalid_json = 0

    if np is not None:
        rng = np.random.default_rng(seed)
        logits = np.empty(vocab.vocab_size, dtype=np.float32)
        for _ in range(32):
            logits.fill(0.25)
            matcher.mask_logits_inplace(logits)

        for _ in range(max(1, steps)):
            logits[:] = rng.standard_normal(vocab.vocab_size, dtype=np.float32)
            if trace_steps >= 28:
                logits[0] += 15.0

            t0 = time.perf_counter_ns()
            matcher.mask_logits_inplace(logits)
            t1 = time.perf_counter_ns()
            mask_ns.append(t1 - t0)

            chosen = int(np.argmax(logits))
            if not math.isfinite(float(logits[chosen])):
                raise RuntimeError("matcher produced all -inf logits")

            if matcher.advance_token(chosen):
                completed += 1
                try:
                    json.loads(trace.decode("utf-8"))
                except Exception:
                    invalid_json += 1
                trace.clear()
                trace_steps = 0
                matcher.reset()
            else:
                trace.extend(tokens[chosen])
                trace_steps += 1
    else:
        py_rng = random.Random(seed)
        v = vocab.vocab_size
        base_logits = array.array("f", [-0.5] * v)
        logits_arr = array.array("f", base_logits)
        active_cap = min(257, v)

        for _ in range(32):
            logits_arr[:] = base_logits
            matcher.mask_logits_inplace(logits_arr)

        for _ in range(max(1, steps)):
            logits_arr[:] = base_logits
            for tid in range(active_cap):
                logits_arr[tid] = py_rng.gauss(0.0, 1.0)
            if trace_steps >= 28:
                logits_arr[0] += 15.0

            t0 = time.perf_counter_ns()
            matcher.mask_logits_inplace(logits_arr)
            t1 = time.perf_counter_ns()
            mask_ns.append(t1 - t0)

            best_val = max(logits_arr)
            if not math.isfinite(best_val):
                raise RuntimeError("matcher produced all -inf logits")
            chosen = logits_arr.index(best_val)

            if matcher.advance_token(chosen):
                completed += 1
                try:
                    json.loads(trace.decode("utf-8"))
                except Exception:
                    invalid_json += 1
                trace.clear()
                trace_steps = 0
                matcher.reset()
            else:
                trace.extend(tokens[chosen])
                trace_steps += 1

    mask_ns.sort()
    return {
        "mode": "dry-run-cpu",
        "vocab_size": vocab.vocab_size,
        "steps": steps,
        "seed": seed,
        "completed_traces": completed,
        "invalid_json": invalid_json,
        "mask_logits_inplace_us": {
            "p50": _pct_us(mask_ns, 50),
            "p95": _pct_us(mask_ns, 95),
            "p99": _pct_us(mask_ns, 99),
        },
    }


def run_optional_cuda(model_id: str, steps: int) -> dict[str, Any]:
    if np is None:
        raise SystemExit("numpy is required for --cuda-model; use --dry-run-cpu without numpy")
    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except ImportError as exc:
        raise SystemExit(f"optional CUDA dependencies missing ({exc}); use --dry-run-cpu") from exc

    if not torch.cuda.is_available():
        raise SystemExit("torch.cuda.is_available() is False; GPU decode requires an active CUDA slot")

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    tok_json = tok.backend_tokenizer.to_str().encode("utf-8")
    vocab = cfg_token_mask.VocabIndex.from_hf_tokenizer_json(tok_json, eos_token_id=tok.eos_token_id)
    grammar = cfg_token_mask.CompiledGrammar.from_json_schema(DEFAULT_SCHEMA, vocab)

    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="cuda:0", local_files_only=True
    ).eval()
    prompt_ids = tok("Generate JSON:\n", return_tensors="pt").input_ids.to("cuda:0")
    host_pinned = torch.empty(vocab.vocab_size, dtype=torch.float32, pin_memory=True)
    host_np = host_pinned.numpy()

    def measure(constrained: bool) -> float:
        matcher = grammar.new_matcher()
        cur = prompt_ids
        past_kv = None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(steps):
                out = model(cur, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values
                next_logits = out.logits[0, -1, : vocab.vocab_size].float()
                if constrained:
                    host_pinned.copy_(next_logits, non_blocking=False)
                    matcher.mask_logits_inplace(host_np)
                    tid = int(np.argmax(host_np))
                    if matcher.advance_token(tid):
                        matcher.reset()
                else:
                    tid = int(torch.argmax(next_logits).item())
                cur = torch.tensor([[tid]], device="cuda:0")
        torch.cuda.synchronize()
        return round(steps / (time.perf_counter() - t0), 2)

    unconstrained_tps = measure(False)
    constrained_tps = measure(True)
    return {
        "mode": "cuda",
        "device": torch.cuda.get_device_name(0),
        "vocab_size": vocab.vocab_size,
        "steps": steps,
        "unconstrained_tok_s": unconstrained_tps,
        "constrained_tok_s": constrained_tps,
        "overhead_pct": round(100.0 * (1.0 - constrained_tps / max(unconstrained_tps, 1e-9)), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--dry-run-cpu", action="store_true", help="Run CPU-only host buffer verification (0 GPU touch)")
    grp.add_argument("--cuda-model", default=None, help="Local HF model directory for optional CUDA decode bench")
    ap.add_argument("--vocab-size", type=int, default=128000)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    result = (
        run_dry_cpu(args.vocab_size, args.steps, args.seed)
        if args.dry_run_cpu
        else run_optional_cuda(args.cuda_model, args.steps)
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(result)
    return 0 if result.get("invalid_json", 0) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
