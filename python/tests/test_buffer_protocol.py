"""Python PEP 3118 zero-copy buffer-protocol and end-to-end JSON Schema validation tests."""

from __future__ import annotations

import array
import ctypes
import json
import math
import random

import jsonschema
import pytest

import cfg_token_mask


def make_hf_tokenizer_bytes() -> bytes:
    vocab: dict[str, int] = {"<|eot_id|>": 0}
    nxt = 1
    for ch in '{}[]:,"0123456789-abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_ ':
        if ch not in vocab:
            vocab[ch] = nxt
            nxt += 1
    for fused in ['{"', '"}', '":', '",', '"id":', '"tags":', '"ok"', "true", "false", "null"]:
        vocab[fused] = nxt
        nxt += 1
    doc = {
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "added_tokens": [{"id": 0, "content": "<|eot_id|>", "special": True}],
    }
    return json.dumps(doc).encode("utf-8")


def test_inplace_float32_masking_and_uint64_bitmask_equivalence() -> None:
    vocab = cfg_token_mask.VocabIndex.from_hf_tokenizer_json(make_hf_tokenizer_bytes())
    schema = json.dumps(
        {
            "type": "object",
            "properties": {
                "id": {"type": "integer"},
                "tags": {
                    "type": "array",
                    "items": {"enum": ["ok"]},
                    "minItems": 1,
                    "maxItems": 2,
                },
            },
            "required": ["id", "tags"],
            "additionalProperties": False,
        }
    )
    grammar = cfg_token_mask.CompiledGrammar.from_json_schema(schema, vocab)
    matcher = grammar.new_matcher()

    v = vocab.vocab_size
    stride = (v + 63) // 64
    bitmask = array.array("Q", [0] * stride)
    logits = array.array("f", [-1.0 + (3.0 * i) / max(1, v - 1) for i in range(v)])
    orig_ptr = logits.buffer_info()[0]
    orig_copy = array.array("f", logits)

    matcher.fill_bitmask(bitmask)
    matcher.mask_logits_inplace(logits)
    assert logits.buffer_info()[0] == orig_ptr, "must mutate buffer in-place without realloc"

    for tid in range(v):
        allowed = bool((int(bitmask[tid >> 6]) >> (tid & 63)) & 1)
        if allowed:
            assert logits[tid] == orig_copy[tid]
        else:
            assert logits[tid] == -math.inf


def test_buffer_protocol_rejects_readonly_strided_unaligned_and_wrong_shape() -> None:
    vocab = cfg_token_mask.VocabIndex.from_hf_tokenizer_json(make_hf_tokenizer_bytes())
    grammar = cfg_token_mask.CompiledGrammar.from_json_schema('{"type": "boolean"}', vocab)
    matcher = grammar.new_matcher()
    v = vocab.vocab_size
    stride = (v + 63) // 64

    # 1. Read-only float32 memoryview backed by bytes -> BufferError
    ro_logits = memoryview(bytes(v * 4)).cast("f")
    with pytest.raises(BufferError):
        matcher.mask_logits_inplace(ro_logits)

    # 2. Read-only bytes object -> BufferError
    with pytest.raises(BufferError):
        matcher.fill_bitmask(b"\x00" * (stride * 8))

    # 3. Wrong 1-D length -> ValueError
    with pytest.raises(ValueError):
        matcher.mask_logits_inplace(array.array("f", [0.0] * (v + 1)))
    with pytest.raises(ValueError):
        matcher.fill_bitmask(array.array("Q", [0] * (stride + 1)))

    # 4. Wrong rank (2-D view) -> ValueError
    mv_2d = memoryview(array.array("f", [0.0] * v)).cast("B").cast("f", shape=(1, v))
    with pytest.raises(ValueError):
        matcher.mask_logits_inplace(mv_2d)

    # 5. Wrong dtype (int32 disguised as 4-byte itemsize, float64 disguised as 8-byte itemsize) -> ValueError
    with pytest.raises(ValueError):
        matcher.mask_logits_inplace(array.array("i", [0] * v))
    with pytest.raises(ValueError):
        matcher.fill_bitmask(array.array("d", [0.0] * stride))

    # 6. Non-contiguous strided slice -> BufferError
    strided = memoryview(array.array("f", [0.0] * (v * 2)))[::2]
    assert strided.shape == (v,)
    with pytest.raises(BufferError):
        matcher.mask_logits_inplace(strided)

    # 7. Unaligned float32 ctypes packed struct shifted by +1 byte -> BufferError (prevents Rust UB)
    class PackedUnaligned1D(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("pad", ctypes.c_uint8), ("vec", ctypes.c_float * v)]

    packed = PackedUnaligned1D()
    assert ctypes.addressof(packed.vec) % 4 != 0
    with pytest.raises(BufferError):
        matcher.mask_logits_inplace(packed.vec)

    # 8. Raw uint8 memoryview -> ValueError / BufferError
    raw = bytearray(4 + v * 4)
    unaligned_view = memoryview(raw)[1 : 1 + v * 4].cast("B")
    with pytest.raises((BufferError, ValueError)):
        matcher.mask_logits_inplace(unaligned_view)


def test_optional_numpy_1d_buffer_parity() -> None:
    np = pytest.importorskip("numpy")
    vocab = cfg_token_mask.VocabIndex.from_hf_tokenizer_json(make_hf_tokenizer_bytes())
    grammar = cfg_token_mask.CompiledGrammar.from_json_schema('{"type": "boolean"}', vocab)
    matcher = grammar.new_matcher()
    v = vocab.vocab_size
    stride = (v + 63) // 64

    logits = np.linspace(-1.0, 2.0, num=v, dtype=np.float32)
    ptr = logits.__array_interface__["data"][0]
    bitmask = np.zeros(stride, dtype=np.uint64)
    matcher.fill_bitmask(bitmask)
    matcher.mask_logits_inplace(logits)
    assert logits.__array_interface__["data"][0] == ptr

    ro_logits = np.zeros(v, dtype=np.float32)
    ro_logits.flags.writeable = False
    with pytest.raises(BufferError):
        matcher.mask_logits_inplace(ro_logits)

    raw = bytearray(4 + v * 4)
    misaligned_f32 = np.ndarray(shape=(v,), dtype=np.float32, buffer=raw, offset=1)
    with pytest.raises(BufferError):
        matcher.mask_logits_inplace(misaligned_f32)


def test_end_to_end_masked_walks_validate_under_python_jsonschema() -> None:
    raw_tok = make_hf_tokenizer_bytes()
    tok_doc = json.loads(raw_tok)
    id_to_bytes: dict[int, bytes] = {v: k.encode("utf-8") for k, v in tok_doc["model"]["vocab"].items()}
    id_to_bytes[0] = b""

    vocab = cfg_token_mask.VocabIndex.from_hf_tokenizer_json(raw_tok)
    schema_obj = {
        "type": "object",
        "properties": {
            "id": {"type": "integer"},
            "ok": {"type": "boolean"},
            "tags": {
                "type": "array",
                "items": {"type": "string", "minLength": 1, "maxLength": 4},
                "minItems": 1,
                "maxItems": 2,
            },
        },
        "required": ["id", "ok", "tags"],
        "additionalProperties": False,
    }
    validator = jsonschema.Draft202012Validator(schema_obj)
    grammar = cfg_token_mask.CompiledGrammar.from_json_schema(json.dumps(schema_obj), vocab)

    rng = random.Random(20261223)
    v = vocab.vocab_size
    for _ in range(200):
        matcher = grammar.new_matcher()
        out = bytearray()
        for step in range(256):
            logits = array.array("f", [rng.gauss(0.0, 1.0) for _ in range(v)])
            if step >= 32:
                logits[0] += 15.0
            matcher.mask_logits_inplace(logits)
            best_val = max(logits)
            assert math.isfinite(best_val)
            best = logits.index(best_val)
            if matcher.advance_token(best):
                break
            out.extend(id_to_bytes[best])
        instance = json.loads(out.decode("utf-8"))
        validator.validate(instance)


def test_untrusted_limits_unsat_ref_and_escape_key_hardening() -> None:
    vocab = cfg_token_mask.VocabIndex.from_byte_tokens(
        [b"<eos>"] + [bytes([b]) for b in range(256)], 0
    )

    # 1. Excessive max_stack_depth (> 2048) or max_dfa_states (> 262_144) rejected cleanly
    with pytest.raises(ValueError):
        cfg_token_mask.CompiledGrammar.from_json_schema(
            '{"type": "integer"}', vocab, max_stack_depth=10_000
        )
    with pytest.raises(ValueError):
        cfg_token_mask.CompiledGrammar.from_json_schema(
            '{"type": "integer"}', vocab, max_dfa_states=2_000_000
        )

    # 2. Repeated unsatisfiable $ref rejected cleanly (never accepts empty string)
    unsat_dup = '{"$defs":{"F":false},"anyOf":[{"$ref":"#/$defs/F"},{"$ref":"#/$defs/F"}]}'
    with pytest.raises(ValueError):
        cfg_token_mask.CompiledGrammar.from_json_schema(unsat_dup, vocab)

    # 3. Escaped duplicate key \u0061 cannot bypass property 'a' schema via additionalProperties
    g = cfg_token_mask.CompiledGrammar.from_json_schema(
        '{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}', vocab
    )
    m = g.new_matcher()
    for b in br'{"a":1,"\u0061":"x"}':
        try:
            m.advance_token(1 + b)
        except ValueError:
            break
    else:
        with pytest.raises(ValueError):
            m.advance_token(0)
