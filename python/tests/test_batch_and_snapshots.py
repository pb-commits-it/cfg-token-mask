"""Stdlib-first 2-D batched masking, MatcherSnapshot, .cfgm, and extended-schema pytest suite."""

from __future__ import annotations

import array
import ctypes
import json
import math
import random
from concurrent.futures import ThreadPoolExecutor

import jsonschema
import pytest

import cfg_token_mask


def make_byte_vocab_with_fragments() -> tuple[cfg_token_mask.VocabIndex, list[bytes]]:
    tokens: list[bytes] = [b"<eos>"] + [bytes([b]) for b in range(256)]
    for frag in [
        b'{"',
        b'"}',
        b'":',
        b'",',
        b'"id":',
        b'"kind":',
        b'"ok"',
        b'"err"',
        b'"val":',
        b"true",
        b"false",
        b"null",
        b"0.25",
        b"0.5",
        b"5.5",
    ]:
        tokens.append(frag)
    return cfg_token_mask.VocabIndex.from_byte_tokens(tokens, 0), tokens


def make_2d_f32_buf(rows: int, cols: int, fill: float = 1.25) -> tuple[array.array, memoryview]:
    arr = array.array("f", [fill] * (rows * cols))
    mv = memoryview(arr).cast("B").cast("f", shape=(rows, cols))
    return arr, mv


def test_apply_mask_batch_matches_1d_bit_for_bit_across_batch_sizes() -> None:
    vocab, tokens = make_byte_vocab_with_fragments()
    v = vocab.vocab_size
    schema = json.dumps(
        {
            "type": "object",
            "properties": {
                "id": {"type": "integer", "minimum": 0, "maximum": 999},
                "ok": {"type": "boolean"},
            },
            "required": ["id", "ok"],
            "additionalProperties": False,
        }
    )
    grammar = cfg_token_mask.CompiledGrammar.from_json_schema(schema, vocab)

    # B = 0 empty 2-D float32 buffer via ctypes zero-row array
    empty_2d = ((ctypes.c_float * v) * 0)()
    cfg_token_mask.apply_mask_batch([], empty_2d)

    tok_open = tokens.index(b'{"')
    tok_id = tokens.index(b'"id":')

    # Test B in {1, 2, 16, 64} with heterogeneous, terminated, and duplicate matcher refs
    for b in (1, 2, 16, 64):
        matchers: list[cfg_token_mask.Matcher] = []
        base_m = grammar.new_matcher()
        for i in range(b):
            if i % 5 == 4 and matchers:
                # Duplicate matcher reference (must safely write disjoint row i)
                matchers.append(matchers[0])
                continue
            m = grammar.new_matcher()
            if i % 4 == 1:
                m.advance_token(tok_open)
            elif i % 4 == 2:
                m.advance_token(1 + ord("{"))
                m.advance_token(tok_id)
            elif i % 4 == 3:
                # Terminated matcher
                for ch in b'{"id":7,"ok":true}':
                    m.advance_token(1 + ch)
                assert m.advance_token(0) is True
            matchers.append(m)

        rng = random.Random(1000 + b)
        flat_vals = [rng.uniform(-3.0, 3.0) for _ in range(b * v)]
        arr_2d = array.array("f", flat_vals)
        orig_ptr = arr_2d.buffer_info()[0]
        mv_2d = memoryview(arr_2d).cast("B").cast("f", shape=(b, v))

        cfg_token_mask.apply_mask_batch(matchers, mv_2d)
        assert arr_2d.buffer_info()[0] == orig_ptr, "2-D batch masking must mutate in-place"

        for i, m in enumerate(matchers):
            row_ref = array.array("f", flat_vals[i * v : (i + 1) * v])
            m.mask_logits_inplace(row_ref)
            got_row = arr_2d[i * v : (i + 1) * v]
            assert got_row == row_ref, f"row {i} mismatch at B={b}"
        del base_m


def test_apply_mask_batch_parallel_crossover_and_homogeneous_vocab_check() -> None:
    # Exercise large B * V >= 2_097_152 parallel thread-scope path (B = 64, V = 32_768 -> 2_097_152 floats)
    vocab_large = cfg_token_mask.VocabIndex.synthetic_bpe(32_768)
    g_large = cfg_token_mask.CompiledGrammar.from_json_schema('{"type": "integer"}', vocab_large)
    b = 64
    v = vocab_large.vocab_size
    matchers = [g_large.new_matcher() for _ in range(b)]
    for i in range(1, b):
        if i % 2 == 1:
            matchers[i].advance_token(1 + ord("1"))

    arr, mv = make_2d_f32_buf(b, v, fill=0.75)
    orig_ptr = arr.buffer_info()[0]
    cfg_token_mask.apply_mask_batch(matchers, mv)
    assert arr.buffer_info()[0] == orig_ptr

    for i, m in enumerate(matchers):
        ref = array.array("f", [0.75] * v)
        m.mask_logits_inplace(ref)
        assert arr[i * v : (i + 1) * v] == ref

    # Heterogeneous vocab_size mismatch raises ValueError
    vocab_small = cfg_token_mask.VocabIndex.synthetic_bpe(64)
    g_small = cfg_token_mask.CompiledGrammar.from_json_schema('{"type": "integer"}', vocab_small)
    _, mv_small = make_2d_f32_buf(2, v)
    with pytest.raises(ValueError, match="vocab_size"):
        cfg_token_mask.apply_mask_batch([g_large.new_matcher(), g_small.new_matcher()], mv_small)


def test_apply_mask_batch_2d_buffer_safety_errors_stdlib() -> None:
    vocab, _ = make_byte_vocab_with_fragments()
    v = vocab.vocab_size
    g = cfg_token_mask.CompiledGrammar.from_json_schema('{"type": "boolean"}', vocab)
    matchers = [g.new_matcher(), g.new_matcher()]

    # 1. Read-only 2-D memoryview backed by bytes -> BufferError
    ro_mv = memoryview(bytes(2 * v * 4)).cast("f", shape=(2, v))
    with pytest.raises(BufferError):
        cfg_token_mask.apply_mask_batch(matchers, ro_mv)

    # 2. Row-strided 2-D slice mv[::2] -> BufferError
    _, mv4 = make_2d_f32_buf(4, v)
    strided_rows = mv4[::2]
    assert strided_rows.shape == (2, v)
    with pytest.raises(BufferError):
        cfg_token_mask.apply_mask_batch(matchers, strided_rows)

    # 3. Unaligned +1B ctypes packed struct exporting 2-D float32 field -> BufferError
    class PackedUnaligned2D(ctypes.Structure):
        _pack_ = 1
        _fields_ = [
            ("pad", ctypes.c_uint8),
            ("mat", (ctypes.c_float * v) * 2),
        ]

    packed = PackedUnaligned2D()
    assert ctypes.addressof(packed.mat) % 4 != 0
    with pytest.raises(BufferError):
        cfg_token_mask.apply_mask_batch(matchers, packed.mat)

    # 4. Wrong rank: 1-D and 3-D -> ValueError
    flat_1d = array.array("f", [0.0] * (2 * v))
    with pytest.raises(ValueError):
        cfg_token_mask.apply_mask_batch(matchers, flat_1d)
    mv_3d = memoryview(flat_1d).cast("B").cast("f", shape=(1, 2, v))
    with pytest.raises(ValueError):
        cfg_token_mask.apply_mask_batch(matchers, mv_3d)

    # 5. Wrong dtype: int32 format 'i' -> ValueError
    i32_arr = array.array("i", [0] * (2 * v))
    mv_i32 = memoryview(i32_arr).cast("B").cast("i", shape=(2, v))
    with pytest.raises(ValueError):
        cfg_token_mask.apply_mask_batch(matchers, mv_i32)

    # 6. Wrong batch size or vocab size -> ValueError
    _, mv_bad_b = make_2d_f32_buf(3, v)
    with pytest.raises(ValueError):
        cfg_token_mask.apply_mask_batch(matchers, mv_bad_b)
    _, mv_bad_v = make_2d_f32_buf(2, v + 1)
    with pytest.raises(ValueError):
        cfg_token_mask.apply_mask_batch(matchers, mv_bad_v)


def test_multithreaded_distinct_arrays_concurrency_safety() -> None:
    vocab, _ = make_byte_vocab_with_fragments()
    v = vocab.vocab_size
    g = cfg_token_mask.CompiledGrammar.from_json_schema(
        '{"type":"integer","minimum":-100,"maximum":100,"multipleOf":5}', vocab
    )

    def worker(seed: int) -> bool:
        m0 = g.new_matcher()
        m1 = g.new_matcher()
        m1.advance_token(1 + ord("5"))
        arr, mv = make_2d_f32_buf(2, v, fill=float(seed))
        for _ in range(25):
            for idx in range(len(arr)):
                arr[idx] = 1.0
            cfg_token_mask.apply_mask_batch([m0, m1], mv)
            # Token 1+ord('5') allowed for m0; EOS allowed for m1 (after '5')
            if not math.isfinite(arr[1 + ord("5")]) or not math.isfinite(arr[v + 0]):
                return False
        return True

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(4)))
    assert all(results)


def test_matcher_snapshot_accept_batch_and_cfgm_roundtrip() -> None:
    vocab, tokens = make_byte_vocab_with_fragments()
    v = vocab.vocab_size
    schema = json.dumps(
        {
            "type": "object",
            "properties": {"id": {"type": "integer", "minimum": 1, "maximum": 99}},
            "required": ["id"],
            "additionalProperties": False,
        }
    )
    g1 = cfg_token_mask.CompiledGrammar.from_json_schema(schema, vocab)
    g_other = cfg_token_mask.CompiledGrammar.from_json_schema('{"type":"string"}', vocab)

    # .cfgm serialization & standalone / resident-vocab round-trip
    cfgm_bytes = g1.to_cfgm_bytes(vocab)
    assert cfgm_bytes[:4] == b"CFGM"
    g_res = cfg_token_mask.CompiledGrammar.from_cfgm_bytes_with_vocab(
        cfgm_bytes, vocab, expected_grammar_sha=g1.grammar_sha256
    )
    vocab_loaded, g_standalone = cfg_token_mask.CompiledGrammar.from_cfgm_bytes(
        cfgm_bytes,
        expected_vocab_sha=vocab.sha256(),
        expected_grammar_sha=g1.grammar_sha256,
    )
    assert vocab_loaded.vocab_size == v
    assert vocab_loaded.sha256() == vocab.sha256()
    assert g_res.pda_fingerprint == g1.pda_fingerprint
    assert g_standalone.pda_fingerprint == g1.pda_fingerprint

    # Tight decode budget fails closed with ValueError
    with pytest.raises(ValueError, match="budget"):
        cfg_token_mask.CompiledGrammar.from_cfgm_bytes(cfgm_bytes, max_decoded_bytes=64)
    with pytest.raises(ValueError, match="budget"):
        g1.to_cfgm_bytes(vocab, max_decoded_bytes=64)

    # Snapshot branching, restore across .cfgm-loaded grammar, and cross-grammar rejection
    m1 = g1.new_matcher()
    tok_id = tokens.index(b'"id":')
    res_batch = m1.accept_batch([1 + ord("{"), tok_id, 1 + ord("x")])
    assert res_batch.accepted == 2
    assert res_batch.reached_eos is False
    assert res_batch.first_error is not None

    snap = m1.snapshot()
    assert snap.is_terminated is False
    assert snap.pda_fingerprint == g1.pda_fingerprint

    # Finish branch 1 via accept_batch_atomic
    assert m1.accept_batch_atomic([1 + ord("4"), 1 + ord("2"), 1 + ord("}"), 0]) is True
    assert m1.is_terminated is True

    # Restore into .cfgm-loaded matcher and take a different branch
    m_res = g_res.new_matcher()
    m_res.restore(snap)
    assert m_res.accept_batch_atomic([1 + ord("9"), 1 + ord("}"), 0]) is True

    # Cross-grammar restore fails closed
    m_other = g_other.new_matcher()
    with pytest.raises(ValueError):
        m_other.restore(snap)


def test_extended_v02_schemas_validate_under_python_jsonschema() -> None:
    vocab, tokens = make_byte_vocab_with_fragments()
    v = vocab.vocab_size
    schemas = [
        {"type": "integer", "minimum": -15, "maximum": 25, "multipleOf": 5},
        {"type": "number", "exclusiveMinimum": -1.0, "maximum": 2.0, "multipleOf": 0.25},
        {"oneOf": [{"const": "a"}, {"type": "string", "maxLength": 2}]},
        {"oneOf": [{"type": "integer", "multipleOf": 3}, {"type": "integer", "multipleOf": 5}]},
        {"oneOf": [{"required": ["id"]}, {"type": "string"}]},
        {"oneOf": [{"minimum": 5}, {"type": "string"}]},
        {"enum": [1, 5, 10], "minimum": 4},
        {"type": "string", "anyOf": [{"const": 5}, {"const": "ok"}]},
    ]
    rng = random.Random(20261230)
    tok_id_colon = tokens.index(b'"id":')
    for schema_obj in schemas:
        validator = jsonschema.Draft202012Validator(schema_obj)
        g = cfg_token_mask.CompiledGrammar.from_json_schema(
            json.dumps(schema_obj), vocab, max_stack_depth=10
        )
        for _ in range(40):
            m = g.new_matcher()
            out = bytearray()
            for step in range(256):
                logits = array.array("f", [rng.gauss(0.0, 1.0) for _ in range(v)])
                if step >= 20:
                    logits[0] += 25.0
                m.mask_logits_inplace(logits)
                if step >= 32:
                    if math.isfinite(logits[tok_id_colon]):
                        logits[tok_id_colon] += 20.0
                    elif math.isfinite(logits[1 + ord("a")]) and math.isfinite(logits[1 + ord('"')]):
                        logits[1 + ord('"')] += 20.0
                    elif not math.isfinite(logits[1 + ord("a")]):
                        for ch in ("}", "]", "n"):
                            tid = 1 + ord(ch)
                            if math.isfinite(logits[tid]):
                                logits[tid] += 20.0
                best_val = max(logits)
                assert math.isfinite(best_val)
                best = logits.index(best_val)
                if m.advance_token(best):
                    break
                out.extend(tokens[best])
            instance = json.loads(out.decode("utf-8"))
            validator.validate(instance)


def test_optional_numpy_2d_parity_and_layout_rejections() -> None:
    np = pytest.importorskip("numpy")
    vocab, _ = make_byte_vocab_with_fragments()
    v = vocab.vocab_size
    g = cfg_token_mask.CompiledGrammar.from_json_schema('{"type":"integer"}', vocab)
    matchers = [g.new_matcher(), g.new_matcher()]
    matchers[1].advance_token(1 + ord("4"))

    # C-contiguous numpy 2-D matches 1-D bit-for-bit
    mat = np.ones((2, v), dtype=np.float32)
    ptr = mat.__array_interface__["data"][0]
    cfg_token_mask.apply_mask_batch(matchers, mat)
    assert mat.__array_interface__["data"][0] == ptr
    for i, m in enumerate(matchers):
        ref = np.ones(v, dtype=np.float32)
        m.mask_logits_inplace(ref)
        assert np.array_equal(mat[i], ref)

    # Fortran order, transpose, column-strided, and +1B unaligned ndarray all raise BufferError
    with pytest.raises(BufferError):
        cfg_token_mask.apply_mask_batch(matchers, np.asfortranarray(np.zeros((2, v), dtype=np.float32)))
    with pytest.raises(BufferError):
        cfg_token_mask.apply_mask_batch(matchers, np.zeros((v, 2), dtype=np.float32).T)
    with pytest.raises(BufferError):
        cfg_token_mask.apply_mask_batch(matchers, np.zeros((2, v * 2), dtype=np.float32)[:, ::2])
    raw = bytearray(4 + 2 * v * 4)
    misaligned = np.ndarray(shape=(2, v), dtype=np.float32, buffer=raw, offset=1)
    with pytest.raises(BufferError):
        cfg_token_mask.apply_mask_batch(matchers, misaligned)


def test_cfgm_past_eof_section_offsets_raise_value_error_not_panic() -> None:
    vocab, _ = make_byte_vocab_with_fragments()
    g = cfg_token_mask.CompiledGrammar.from_json_schema('{"type":"integer"}', vocab)
    valid = bytearray(g.to_cfgm_bytes(vocab))

    def crc32c(data: bytes | bytearray) -> int:
        crc = 0xFFFFFFFF
        for b in data:
            crc ^= b
            for _ in range(8):
                mask = -(crc & 1) & 0xFFFFFFFF
                crc = (crc >> 1) ^ (0x82F63B78 & mask)
        return (~crc) & 0xFFFFFFFF

    for sec_idx in range(4):
        for bad_off in (1_048_576, 1 << 63):
            crafted = bytearray(valid)
            pos = 128 + sec_idx * 16 + 4
            crafted[pos : pos + 8] = bad_off.to_bytes(8, "little")
            crafted[120:124] = crc32c(crafted[128:]).to_bytes(4, "little")
            crafted[124:128] = crc32c(crafted[:124]).to_bytes(4, "little")
            raw = bytes(crafted)
            with pytest.raises(ValueError):
                cfg_token_mask.CompiledGrammar.from_cfgm_bytes(raw)
            with pytest.raises(ValueError):
                cfg_token_mask.CompiledGrammar.from_cfgm_bytes_with_vocab(raw, vocab)

