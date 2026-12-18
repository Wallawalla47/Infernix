"""Exact GGUF block import (docs/maintainer/qwen3_8-flash-next-design.md §19.3.25).

The codec's decoder is checked against gguf-py's reference dequantizer on random blocks (every byte
pattern is a valid encoding once the binary16 scales are finite), the raw reader against a written
GGUF, and the expert-bank import against the stored bytes, record by record.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

gguf = pytest.importorskip("gguf")

from tools.artifact.codecs import ggml
from tools.artifact.layouts import encoded_size, ggml_expert_geometry, ggml_rows_geometry, ggml_tiles16_geometry
from tools.convert.sources.gguf_raw import GgufStore


def _random_blocks(fmt: ggml.GgmlType, blocks: int, rng: np.random.Generator) -> np.ndarray:
    data = rng.integers(0, 256, size=(blocks, fmt.block_bytes), dtype=np.uint8)
    # Finite binary16 scales of moderate magnitude.
    words = (rng.integers(0, 1 << 10, size=(blocks, 2)) | (rng.integers(5, 21, size=(blocks, 2)) << 10)
             | (rng.integers(0, 2, size=(blocks, 2)) << 15)).astype("<u2")
    offsets = [208] if fmt is ggml.Q6_K else [0, 2] if fmt.has_min else [0]
    for i, offset in enumerate(offsets):
        data[:, offset : offset + 2] = words[:, i : i + 1].view(np.uint8).reshape(blocks, 2)
    return data


@pytest.mark.parametrize("name", sorted(ggml.GGML_TYPES))
def test_decoder_matches_the_reference_dequantizer(name):
    fmt = ggml.GGML_TYPES[name]
    rng = np.random.default_rng(fmt.ggml_id)
    k = fmt.block_elems * 4
    raw = _random_blocks(fmt, 3 * 4, rng)
    ours = ggml.decode_values(fmt, raw, 3, k)
    if fmt is ggml.Q2_0:
        # Not in gguf-py: the formula itself, (c - 1) * d over 2-bit codes.
        d = raw[:, 0:2].copy().view("<f2").astype(np.float64)[:, 0]
        codes = np.stack([(raw[:, 2 + j // 4] >> (2 * (j % 4))) & 3 for j in range(64)], axis=1).astype(np.float64) - 1
        assert np.array_equal(ours.reshape(-1, 64), codes * d[:, None])
        return
    ref = gguf.quants.dequantize(raw, gguf.GGMLQuantizationType(fmt.ggml_id)).astype(np.float64).reshape(3, k)
    # gguf-py rounds each product to binary32; the exact values round to the same binary32 values.
    assert np.array_equal(ours.astype(np.float32), ref.astype(np.float32))


@pytest.mark.parametrize("name", sorted(ggml.GGML_TYPES))
def test_non_finite_scales_are_rejected(name):
    fmt = ggml.GGML_TYPES[name]
    rng = np.random.default_rng(11)
    k = fmt.block_elems * 2
    raw = _random_blocks(fmt, 3 * 2, rng)
    ggml.require_finite_scales(fmt, raw, 3, k, "finite")
    offsets = [208] if fmt is ggml.Q6_K else [0, 2] if fmt.has_min else [0]
    for offset in offsets:
        for word in (0x7C00, 0xFE00):  # +inf, a NaN
            bad = raw.copy()
            bad[5, offset : offset + 2] = np.array([word], "<u2").view(np.uint8)
            with pytest.raises(ValueError, match="row 2"):
                ggml.require_finite_scales(fmt, bad, 3, k, "bad")


def test_terms_reconstruct_the_values():
    rng = np.random.default_rng(7)
    for fmt in ggml.GGML_TYPES.values():
        k = fmt.block_elems * 2
        raw = _random_blocks(fmt, 2 * 2, rng)
        t = ggml.decode_terms(fmt, raw, 2, k)
        assert t.code.dtype == np.int32 and np.abs(t.code).max() <= 127
        value = t.d * t.sub * t.code - (0 if t.min_sub is None else t.dmin * t.min_sub)
        assert np.array_equal(value * fmt.kappa, ggml.decode_values(fmt, raw, 2, k))


def test_store_reads_stored_rows(tmp_path):
    rng = np.random.default_rng(3)
    fmt = ggml.IQ4_NL
    raw = _random_blocks(fmt, 6 * 2, rng)  # 6 rows of 64 elements
    path = tmp_path / "rows.gguf"
    writer = gguf.GGUFWriter(str(path), "test")
    writer.add_tensor("w", raw.reshape(6, 2 * fmt.block_bytes), raw_dtype=gguf.GGMLQuantizationType.IQ4_NL)
    writer.add_tensor("f", np.arange(10, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    with GgufStore([path]) as store:
        t = store.tensor("w")
        assert t.shape == (6, 64) and t.ggml_type == fmt.ggml_id and t.row_bytes == 36
        assert np.array_equal(np.asarray(store.raw("w", 2, 5)), raw.reshape(6, 36)[2:5])
        assert np.array_equal(store.plain("f"), np.arange(10, dtype=np.float64))


def test_a_tiny_norm_scale_cannot_become_a_zero_scale_through_its_offset(tmp_path):
    """RX-759: 2^-60 - 1 rounds to -1 in binary64 (BF16 exact), and the runtime's offset + 1 would give 0."""
    from tools.convert.sources.gguf_logical import plain

    path = tmp_path / "norm.gguf"
    writer = gguf.GGUFWriter(str(path), "test")
    writer.add_tensor("ok", np.array([1.0, 1.5, 0.5, 2.0], dtype=np.float32))
    writer.add_tensor("tiny", np.array([1.0, 2.0**-60], dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    with GgufStore([path]) as store:
        assert plain(store, "ok", (4,), minus_one=True).values().tolist() == [0.0, 0.5, -0.5, 1.0]
        with pytest.raises(ValueError, match="too small"):
            plain(store, "tiny", (2,), minus_one=True).values()


def test_plain_source_shape_must_match_up_to_unit_dimensions(tmp_path):
    from tools.convert.sources.gguf_logical import plain

    path = tmp_path / "plain.gguf"
    writer = gguf.GGUFWriter(str(path), "test")
    writer.add_tensor("conv", np.arange(12, dtype=np.float32).reshape(6, 2))  # (channels, taps)
    writer.add_tensor("score", np.arange(4, dtype=np.float32))  # a one-row matrix stored as a vector
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    with GgufStore([path]) as store:
        assert torch.equal(plain(store, "conv", (6, 2)).values(), torch.arange(12, dtype=torch.float64))
        assert torch.equal(plain(store, "score", (1, 4)).values(), torch.arange(4, dtype=torch.float64))
        # The same element count in another order would bind the values transposed.
        with pytest.raises(ValueError, match="differs"):
            plain(store, "conv", (2, 6))
        with pytest.raises(ValueError, match="differs"):
            plain(store, "conv", (3, 4))


def test_q8_0_rows_take_the_row_split_padding(tmp_path):
    """A Q8_0 matrix whose K is not whole 128-element units (Unsloth's hyper-connection up matrices,
    K = 320) is stored with the row-split layout's zero groups, its own blocks unchanged."""

    from tools.artifact.codecs.row_split import encode_row_split
    from tools.artifact.layouts import row_split_geometry
    from tools.convert.sources.gguf_logical import ggml_matrix

    rng = np.random.default_rng(5)
    rows, k = 6, 320
    codes = rng.integers(-127, 128, size=(rows, k // 32, 32), dtype=np.int8)
    scales = rng.uniform(1e-3, 1.0, size=(rows, k // 32)).astype(np.float16)
    raw = np.concatenate([scales.view(np.uint8).reshape(rows, k // 32, 2), codes.view(np.uint8)], axis=2)
    path = tmp_path / "q8.gguf"
    writer = gguf.GGUFWriter(str(path), "test")
    writer.add_tensor("w", raw.reshape(rows, k // 32 * 34), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    with GgufStore([path]) as store:
        source = ggml_matrix(store, "w", (rows, k))
        words = source.read_encoded(1, 5)
        geometry = row_split_geometry("q8_g32_fp16", (4, k))
        assert geometry.k_pad == 384 and tuple(words.codes.shape) == (4, geometry.groups_per_row, 32)
        assert np.array_equal(words.codes[:, :10].numpy(), codes[1:5])
        assert np.array_equal(words.scales[:, :10].numpy(), scales[1:5])
        assert not words.codes[:, 10:].any() and not words.scales[:, 10:].any()
        # The exact values are the stored blocks', and the padded words encode.
        want = codes.astype(np.float64) * scales.astype(np.float64)[..., None]
        assert np.array_equal(source.rows(0, rows).numpy().reshape(rows, k), want.reshape(rows, k))
        assert len(encode_row_split(words.codes, words.scales, "q8_g32_fp16", (4, k))) == geometry.payload_bytes


def test_plain_inject_beside_a_q8_0_down_is_stored_exactly(tmp_path):
    """Unsloth's dynamic quants hold a hyper-connection down matrix as Q8_0 and its inject rows as F32: the
    inject keeps the GGUF's values (exact BF16 values, no re-quantization) while down keeps its Q8_0
    blocks, so the recipe stores them as two parents and the engine runs inject as its own projection."""

    from tools.convert.model import Model
    from tools.convert.qwen4_gguf import _Builder

    rng = np.random.default_rng(9)
    streams, hidden, rank = 2, 64, 4
    width = streams * hidden
    codes = rng.integers(-127, 128, size=(rank, width // 32, 32), dtype=np.int8)
    scales = rng.uniform(1e-3, 1.0, size=(rank, width // 32)).astype(np.float16)
    down = np.concatenate([scales.view(np.uint8).reshape(rank, width // 32, 2), codes.view(np.uint8)], axis=2)
    inject = _bf16_values(rng, streams, width)
    path = tmp_path / "hc.gguf"
    writer = gguf.GGUFWriter(str(path), "test")
    writer.add_tensor("blk.0.hc.norm.weight", _bf16_values(rng, width) + np.float32(1))
    writer.add_tensor("blk.0.hc.down.weight", down.reshape(rank, width // 32 * 34),
                      raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    writer.add_tensor("blk.0.hc.up.weight", _bf16_values(rng, width, rank))
    writer.add_tensor("blk.0.hc.inject.weight", inject)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    with GgufStore([path]) as store:
        model = Model(components={})
        _Builder(model, store, {"hc_count": streams, "hidden_size": hidden, "hc_lowrank": rank}).hyper_connection(
            "layer/hc/", "blk.0.hc.")
        stored = model.parameters["layer/hc/inject"].source
        assert stored.read_encoded is None, "the inject rows must be the GGUF's values, not re-encoded rows"
        assert np.array_equal(stored.values().numpy().reshape(streams, width), inject.astype(np.float64))
        assert model.parameters["layer/hc/down"].source.read_encoded(0, rank).format == "q8_g32_fp16"
        assert ("layer/hc/down", "layer/hc/inject") in model.packing_groups


def test_gdn_output_moves_every_native_format_to_hugging_face_order(tmp_path):
    """ssm_out's columns are value heads in ggml's tiled order. GGUF block rows keep it (the runtime permutes
    their input); Q8_0 and plain values are native projections read as stored, so their columns move to
    Hugging Face order, exactly: a plain F32 ssm_out left tiled would run silently wrong."""

    from tools.convert.qwen4_gguf import gdn_output
    from tools.convert.sources.gguf_logical import value_head_slots

    rng = np.random.default_rng(13)
    rows, heads, key_heads, width = 2, 4, 2, 32
    k = heads * width
    plain_values = _bf16_values(rng, rows, k)
    codes = rng.integers(-127, 128, size=(rows, k // 32, 32), dtype=np.int8)
    scales = rng.uniform(1e-3, 1.0, size=(rows, k // 32)).astype(np.float16)
    q8 = np.concatenate([scales.view(np.uint8).reshape(rows, k // 32, 2), codes.view(np.uint8)], axis=2)
    blocks = _random_blocks(ggml.IQ4_NL, rows * k // 32, rng)
    path = tmp_path / "ssm_out.gguf"
    writer = gguf.GGUFWriter(str(path), "test")
    writer.add_tensor("plain", plain_values)
    writer.add_tensor("q8", q8.reshape(rows, k // 32 * 34), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    writer.add_tensor("blocks", blocks.reshape(rows, k // 32 * ggml.IQ4_NL.block_bytes),
                      raw_dtype=gguf.GGMLQuantizationType.IQ4_NL)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    order = value_head_slots(heads, key_heads)  # Hugging Face head h is ggml slot order[h]
    with GgufStore([path]) as store:
        moved = gdn_output(store, "plain", (rows, k), heads, width, key_heads).values().numpy().reshape(rows, heads, width)
        tiled = plain_values.astype(np.float64).reshape(rows, heads, width)
        assert all(np.array_equal(moved[:, h], tiled[:, g]) for h, g in enumerate(order))
        assert order != list(range(heads)), "the test's heads must actually move"
        q = gdn_output(store, "q8", (rows, k), heads, width, key_heads).read_encoded(0, rows)
        assert q.format == "q8_g32_fp16"
        assert all(np.array_equal(q.codes[:, h].numpy(), codes[:, g]) for h, g in enumerate(order))
        kept = gdn_output(store, "blocks", (rows, k), heads, width, key_heads).read_encoded(0, rows)
        assert np.array_equal(kept.codes.numpy().reshape(rows, -1), blocks.reshape(rows, -1))


def test_layout_geometry():
    g = ggml_rows_geometry("ggml_q6_k", (10240, 2560))
    assert g.row_bytes == 10 * 210 and g.payload_bytes == 10240 * 2100
    e = ggml_expert_geometry("ggml_expert_iq4_nl_v1", "ggml_iq2_s", (512, 2560, 640))
    assert e.gate_row_bytes == 10 * 82 and e.down_row_bytes == 20 * 18
    assert e.record_bytes == 1_971_200 and e.record_stride == 1_974_272  # IQ2_S is 2.5625 bits per weight
    q = ggml_expert_geometry("ggml_expert_q2_0_v1", "ggml_iq3_s", (512, 2560, 640))
    assert q.record_bytes == 1_868_800 and q.record_stride == 1_871_872 and q.record_stride % 4096 == 0
    assert encoded_size("ggml_expert_q2_0_v1", "ggml_iq3_s", (512, 2560, 640)) == 512 * 1_871_872
    with pytest.raises(ValueError):
        ggml_rows_geometry("ggml_q4_k", (8, 100))
    # GSQ-RCO IQ3_XXS's 2-bit gate/up formats: expert banks only (no dense route decodes them).
    xxs = ggml_expert_geometry("ggml_expert_iq4_nl_v1", "ggml_iq2_xxs", (512, 2560, 640))
    assert xxs.gate_row_bytes == 10 * 66 and xxs.record_bytes == 2 * 640 * 660 + 2560 * 360
    xs = ggml_expert_geometry("ggml_expert_q2_0_v1", "ggml_iq2_xs", (512, 2560, 640))
    assert xs.gate_row_bytes == 10 * 74 and xs.down_row_bytes == 10 * 18 and xs.record_stride % 4096 == 0
    # Unsloth's Dynamic GGUFs store most layers' down matrices in Q5_0 (22-byte blocks of 32): down matrices only.
    q5 = ggml_expert_geometry("ggml_expert_q5_0_v1", "ggml_iq4_xs", (512, 2560, 640))
    assert q5.gate_row_bytes == 10 * 136 and q5.down_row_bytes == 20 * 22
    assert q5.record_bytes == 2 * 640 * 1360 + 2560 * 440 and q5.record_stride % 4096 == 0
    with pytest.raises(ValueError):
        ggml_expert_geometry("ggml_expert_iq4_nl_v1", "ggml_q5_0", (512, 2560, 640))
    for name in ("ggml_iq2_xxs", "ggml_iq2_xs", "ggml_q5_0"):
        with pytest.raises(ValueError):
            ggml_rows_geometry(name, (16, 2560))


def test_tiles16_layout_is_a_block_permutation():
    """ggml_tiles16_v1 (ggml_linear.h): tile i at 16 i row_bytes, block b of the tile's row r at
    (16 b + r) block_bytes, the last tile padded with zero blocks; untiling returns every row's bytes
    and the converter writes it chunk by chunk at the rows layout's offsets."""
    from tools.convert.methods import ggml_tiles16_blocks, ggml_tiles16_rows
    from tools.flash_next.verify_gguf_artifact import tiles16_rows

    rng = np.random.default_rng(16)
    fmt = ggml.Q6_K
    g = ggml_tiles16_geometry("ggml_q6_k", (37, 768))
    assert g.row_bytes == 3 * 210 and g.payload_bytes == 48 * 3 * 210
    rows = _random_blocks(fmt, 37 * 3, rng).reshape(37, g.row_bytes)
    tiled = ggml_tiles16_blocks(torch.from_numpy(rows), fmt.block_bytes).numpy()
    assert tiled.size == g.payload_bytes
    for row in (0, 15, 16, 36):
        for b in range(3):
            at = row // 16 * 16 * g.row_bytes + (16 * b + row % 16) * fmt.block_bytes
            assert np.array_equal(tiled[at : at + fmt.block_bytes], rows[row, b * fmt.block_bytes : (b + 1) * fmt.block_bytes])
    assert not tiled.reshape(3, 3, 16, fmt.block_bytes)[2, :, 5:].any()  # rows 37..47: zero blocks
    assert np.array_equal(ggml_tiles16_rows(torch.from_numpy(tiled), 37, g.row_bytes, fmt.block_bytes).numpy(), rows)
    assert np.array_equal(tiles16_rows(tiled.tobytes(), 37, g.row_bytes, fmt.block_bytes), rows)
    # Chunks of whole tiles land where the whole matrix's tiles do.
    chunked = np.concatenate([ggml_tiles16_blocks(torch.from_numpy(rows[i : i + 16]), fmt.block_bytes).numpy()
                              for i in range(0, 37, 16)])
    assert np.array_equal(chunked, tiled)
    bad = tiled.copy()
    bad[-1] = 1
    with pytest.raises(ValueError):
        tiles16_rows(bad.tobytes(), 37, g.row_bytes, fmt.block_bytes)
    with pytest.raises(ValueError):
        ggml_tiles16_geometry("ggml_iq4_nl", (16, 256))


_VISION = {"depth": 1, "hidden_size": 1152, "intermediate_size": 12, "num_heads": 16, "patch_size": 2,
           "temporal_patch_size": 2, "spatial_merge_size": 2, "num_position_embeddings": 4}


def _bf16_values(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return torch.from_numpy(rng.standard_normal(shape).astype(np.float32)).to(torch.bfloat16).float().numpy()


def _write_mmproj(path, tensors: dict, *, blocks: int = 1, projection: int = 16) -> None:
    writer = gguf.GGUFWriter(str(path), "clip")
    writer.add_string("clip.projector_type", "qwen3vl_merger")
    writer.add_uint32("clip.vision.block_count", blocks)
    writer.add_uint32("clip.vision.embedding_length", _VISION["hidden_size"])
    writer.add_uint32("clip.vision.feed_forward_length", _VISION["intermediate_size"])
    writer.add_uint32("clip.vision.attention.head_count", _VISION["num_heads"])
    writer.add_uint32("clip.vision.patch_size", _VISION["patch_size"])
    writer.add_uint32("clip.vision.spatial_merge_size", _VISION["spatial_merge_size"])
    writer.add_uint32("clip.vision.projection_dim", projection)
    writer.add_uint32("clip.vision.image_size", 4)
    writer.add_array("clip.vision.is_deepstack_layers", [False] * blocks)
    for name, values in tensors.items():
        if name.endswith("attn_qkv.weight"):  # BF16, as the mmproj stores matrices
            words = torch.from_numpy(values).to(torch.bfloat16).view(torch.int16).numpy()
            writer.add_tensor(name, words.view(np.uint8), raw_dtype=gguf.GGMLQuantizationType.BF16)
        else:
            writer.add_tensor(name, values)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _mmproj_tensors(rng: np.random.Generator) -> dict:
    h, i, ps = _VISION["hidden_size"], _VISION["intermediate_size"], _VISION["patch_size"]
    merged = 4 * h
    t = {"v.patch_embd.weight": _bf16_values(rng, h, 3, ps, ps), "v.patch_embd.weight.1": _bf16_values(rng, h, 3, ps, ps),
         "v.patch_embd.bias": _bf16_values(rng, h), "v.position_embd.weight": _bf16_values(rng, 4, h),
         "v.post_ln.weight": _bf16_values(rng, h), "v.post_ln.bias": _bf16_values(rng, h),
         "mm.0.weight": _bf16_values(rng, merged, merged), "mm.0.bias": _bf16_values(rng, merged),
         "mm.2.weight": _bf16_values(rng, 16, merged), "mm.2.bias": _bf16_values(rng, 16)}
    for role, shape in (("ln1.weight", (h,)), ("ln1.bias", (h,)), ("ln2.weight", (h,)), ("ln2.bias", (h,)),
                        ("attn_qkv.weight", (3 * h, h)), ("attn_qkv.bias", (3 * h,)), ("attn_out.weight", (h, h)),
                        ("attn_out.bias", (h,)), ("ffn_up.weight", (i, h)), ("ffn_up.bias", (i,)),
                        ("ffn_down.weight", (h, i)), ("ffn_down.bias", (h,))):
        t["v.blk.0." + role] = _bf16_values(rng, *shape)
    return t


def test_mmproj_vision_tower_is_exact(tmp_path):
    """The mmproj's tensors under the checkpoint's names: the Conv3d patch kernel reassembled from
    its two temporal slices, BF16 and F32 values exact, the metadata checked against vision_config."""

    from tools.convert.qwen4_gguf import _mmproj_checks, vision_source
    from tools.convert.sources.gguf import GGUFSource

    rng = np.random.default_rng(5)
    tensors = _mmproj_tensors(rng)
    path = tmp_path / "mmproj.gguf"
    _write_mmproj(path, tensors)
    with GGUFSource(path) as mmproj:
        _mmproj_checks(mmproj, _VISION, {"hidden_size": 16})
        source = vision_source(mmproj, _VISION)
        qkv = source.read_flat("model.visual.blocks.0.attn.qkv.weight")
        assert torch.equal(qkv, torch.from_numpy(tensors["v.blk.0.attn_qkv.weight"]).reshape(-1))
        assert source.describe("model.visual.blocks.0.attn.qkv.weight").shape == (3 * 1152, 1152)
        kernel = source.read_flat("model.visual.patch_embed.proj.weight").reshape(1152, 3, 2, 2, 2)
        assert torch.equal(kernel[:, :, 0], torch.from_numpy(tensors["v.patch_embd.weight"]))
        assert torch.equal(kernel[:, :, 1], torch.from_numpy(tensors["v.patch_embd.weight.1"]))
        assert torch.equal(source.read_flat("model.visual.merger.norm.bias"), torch.from_numpy(tensors["v.post_ln.bias"]))
        with pytest.raises(ValueError, match="projection_dim"):
            _mmproj_checks(mmproj, _VISION, {"hidden_size": 32})
        with pytest.raises(ValueError, match="block_count"):
            _mmproj_checks(mmproj, {**_VISION, "depth": 2}, {"hidden_size": 16})

    tensors["v.blk.0.ln1.bias"][3] = np.float32(1.0 + 2.0 ** -12)  # not a BF16 value
    inexact = tmp_path / "inexact.gguf"
    _write_mmproj(inexact, tensors)
    with GGUFSource(inexact) as mmproj:
        with pytest.raises(ValueError, match="not exact in BF16"):
            vision_source(mmproj, _VISION).read_flat("model.visual.blocks.0.norm1.bias")


@pytest.mark.parametrize("gate_type, down_type, message", [
    ("Q4_K", "IQ4_NL", "gate/up format Q4_K is not one of IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_XS"),
    ("IQ3_S", "Q4_K", "down format Q4_K is not one of IQ4_NL, Q2_0, Q5_0"),
])
def test_expert_bank_refuses_formats_the_kernels_do_not_decode(tmp_path, gate_type, down_type, message):
    """A bank whose gate/up or down format no expert kernel decodes is refused by name, with the accepted set."""

    from tools.convert.qwen4_gguf import GgmlExpertBank

    rng = np.random.default_rng(12)
    experts, hidden, inter = 2, 256, 256
    gate_fmt, down_fmt = getattr(ggml, gate_type), getattr(ggml, down_type)
    gate_row = hidden // gate_fmt.block_elems * gate_fmt.block_bytes
    down_row = inter // down_fmt.block_elems * down_fmt.block_bytes
    path = tmp_path / "experts.gguf"
    writer = gguf.GGUFWriter(str(path), "test")
    for name in ("gate", "up"):
        blocks = _random_blocks(gate_fmt, experts * inter * hidden // gate_fmt.block_elems, rng)
        writer.add_tensor(f"blk.0.ffn_{name}_exps.weight", blocks.reshape(experts, inter, gate_row),
                          raw_dtype=getattr(gguf.GGMLQuantizationType, gate_type))
    down = _random_blocks(down_fmt, experts * hidden * inter // down_fmt.block_elems, rng)
    writer.add_tensor("blk.0.ffn_down_exps.weight", down.reshape(experts, hidden, down_row),
                      raw_dtype=getattr(gguf.GGMLQuantizationType, down_type))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    with GgufStore([path]) as store, pytest.raises(ValueError, match=message):
        GgmlExpertBank(store, 0, (experts, hidden, inter))


def test_expert_bank_import_is_verbatim(tmp_path):
    """Each record is the expert's gate rows, up rows and down rows, as stored, padded to 4 KiB."""

    from tools.convert.qwen4_gguf import GgmlExpertBank, import_ggml_expert_bank
    from tools.convert.methods import MethodInput, PrepareRequest
    from tools.artifact.schema import TensorSpec

    rng = np.random.default_rng(11)
    experts, hidden, inter = 3, 256, 64
    gate = _random_blocks(ggml.IQ3_S, experts * inter * 1, rng)
    up = _random_blocks(ggml.IQ3_S, experts * inter * 1, rng)
    down = _random_blocks(ggml.IQ4_NL, experts * hidden * 2, rng)
    path = tmp_path / "experts.gguf"
    writer = gguf.GGUFWriter(str(path), "test")
    writer.add_tensor("blk.0.ffn_gate_exps.weight", gate.reshape(experts, inter, 110),
                      raw_dtype=gguf.GGMLQuantizationType.IQ3_S)
    writer.add_tensor("blk.0.ffn_up_exps.weight", up.reshape(experts, inter, 110),
                      raw_dtype=gguf.GGMLQuantizationType.IQ3_S)
    writer.add_tensor("blk.0.ffn_down_exps.weight", down.reshape(experts, hidden, 36),
                      raw_dtype=gguf.GGMLQuantizationType.IQ4_NL)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    class Output:
        def __init__(self, size):
            self.data = bytearray(size)

        def write_bytes(self, offset, data):
            self.data[offset : offset + len(data)] = data

    with GgufStore([path]) as store:
        bank = GgmlExpertBank(store, 0, (experts, hidden, inter))
        assert bank.layout == "ggml_expert_iq4_nl_v1" and bank.gate_up_format == "ggml_iq3_s"
        g = ggml_expert_geometry(bank.layout, bank.gate_up_format, bank.shape)
        spec = TensorSpec("weight/0", bank.shape, bank.gate_up_format, bank.layout)
        request = PrepareRequest(spec, (MethodInput("experts", bank, ()),), {}, {})
        out = Output(g.payload_bytes)
        import_ggml_expert_bank(request).produce(out)
    for e in range(experts):
        record = bytes(out.data[e * g.record_stride : (e + 1) * g.record_stride])
        expected = (gate.reshape(experts, -1)[e].tobytes() + up.reshape(experts, -1)[e].tobytes()
                    + down.reshape(experts, -1)[e].tobytes())
        assert record[: g.record_bytes] == expected
        assert record[g.record_bytes :] == bytes(g.record_stride - g.record_bytes)


def _q8_gguf(path, codes, scales, rows, k):
    raw = np.concatenate([scales.view(np.uint8).reshape(rows, k // 32, 2), codes.view(np.uint8)], axis=2)
    writer = gguf.GGUFWriter(str(path), "test")
    writer.add_tensor("w", raw.reshape(rows, k // 32 * 34), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_moving_value_head_columns_keeps_the_row_split_padding(tmp_path):
    """K = 192 is 6 blocks of 32 but 8 groups in the row-split layout (whole 128 units): the two padding groups stay
    last, the six logical ones move."""

    from tools.convert.sources.gguf_logical import ggml_matrix, value_head_columns, value_head_slots

    rng = np.random.default_rng(21)
    rows, heads, key_heads, width = 3, 6, 2, 32
    k = heads * width
    codes = rng.integers(-127, 128, size=(rows, k // 32, 32), dtype=np.int8)
    scales = rng.uniform(1e-3, 1.0, size=(rows, k // 32)).astype(np.float16)
    _q8_gguf(tmp_path / "q8.gguf", codes, scales, rows, k)
    order = value_head_slots(heads, key_heads)
    assert order != list(range(heads))
    with GgufStore([tmp_path / "q8.gguf"]) as store:
        moved = value_head_columns(ggml_matrix(store, "w", (rows, k)), heads, width, key_heads).read_encoded(0, rows)
    assert tuple(moved.codes.shape) == (rows, 8, 32) and tuple(moved.scales.shape) == (rows, 8)
    assert all(np.array_equal(moved.codes[:, h, :].numpy(), codes[:, g, :]) for h, g in enumerate(order))
    assert all(np.array_equal(moved.scales[:, h].numpy(), scales[:, g]) for h, g in enumerate(order))
    assert not moved.codes[:, 6:].any() and not moved.scales[:, 6:].any()


def test_a_q8_0_block_with_a_nonfinite_scale_is_refused(tmp_path):
    from tools.convert.sources.gguf_logical import ggml_matrix

    rows, k = 2, 64
    codes = np.ones((rows, k // 32, 32), dtype=np.int8)
    for bad in (np.float16("nan"), np.float16("inf"), -np.float16("inf")):
        scales = np.full((rows, k // 32), 0.5, dtype=np.float16)
        scales[1, 1] = bad
        _q8_gguf(tmp_path / "bad.gguf", codes, scales, rows, k)
        with GgufStore([tmp_path / "bad.gguf"]) as store:
            source = ggml_matrix(store, "w", (rows, k))
            source.read_encoded(0, 1)  # the finite row reads
            with pytest.raises(ValueError, match="not finite"):
                source.read_encoded(0, rows)
            with pytest.raises(ValueError, match="not finite"):
                source.values(0, rows * k)
