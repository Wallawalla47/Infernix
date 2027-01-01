from __future__ import annotations

import json
import os
import struct

import pytest
import torch
from safetensors.torch import save_file

from tools.convert.sources.safetensors import SafetensorsSource
from tools.convert.sources.compressed_tensors import (
    compressed_matrix_source,
    matrix_source,
)
from tools.convert.sources.logical import select_rows


def test_nvfp4_divisor_bf16_single_rounding(tmp_path):
    import struct
    from fractions import Fraction
    from safetensors.torch import save_file
    from tools.convert.methods import bf16_from_float64
    from tools.convert.sources.safetensors import SafetensorsSource

    codes = torch.full((128, 32), 0x91, dtype=torch.uint8)
    codes[:, 1] = 0x80
    scales = torch.full((128, 4), 0x3c, dtype=torch.uint8).view(torch.float8_e4m3fn)
    for bits in (0x401c09c0, 0x401c09c1, 0x401c09c2):
        divisor = struct.unpack("<f", struct.pack("<I", bits))[0]
        path = tmp_path / f"{bits}.safetensors"
        save_file({"p.weight_packed": codes, "p.weight_scale": scales,
                   "p.weight_global_scale": torch.tensor([divisor], dtype=torch.float32)}, str(path))
        exact = Fraction(3, 4) / Fraction(divisor)
        # In this binade the BF16 spacing is 2^-9. Round a rational directly to its nearest grid point.
        expected = 0x3e80 + round(exact * 512) - 128
        with SafetensorsSource(path) as source:
            matrix = compressed_matrix_source(source, "p", (128, 64), "nvfp4")
            flat = matrix.values(64, 68)
            assert flat.dtype == torch.float64 and flat[0].item() == float(exact)
            assert flat.float()[0].item() == struct.unpack("<f", struct.pack("<f", float(exact)))[0]
            words = bf16_from_float64(flat).view(torch.int16).int() & 0xffff
            assert words.tolist() == [expected, expected | 0x8000, 0, 0x8000]
            stored = matrix.read_encoded(0, 128)
            assert torch.equal(stored.codes, codes) and torch.equal(stored.scales, scales.view(torch.uint8))
            assert stored.weight_divisor == struct.pack("<I", bits)
            if bits == 0x401c09c1:
                assert expected == 0x3e9d and flat.float().bfloat16().view(torch.int16)[0].item() == 0x3e9e


def test_nvfp4_source_preserves_words_and_decodes_independently(tmp_path):
    codes = torch.tensor(
        [[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]] * 2, dtype=torch.uint8
    )
    scales = torch.tensor([[0x38], [0x40]], dtype=torch.uint8)
    save_file(
        {
            "proj.weight_packed": codes,
            "proj.weight_scale": scales.view(torch.float8_e4m3fn),
            "proj.weight_global_scale": torch.tensor([2.0], dtype=torch.float32),
            "proj.input_global_scale": torch.tensor([1.5], dtype=torch.float32),
        },
        str(tmp_path / "model.safetensors"),
    )
    with SafetensorsSource(tmp_path) as store:
        source = matrix_source(store, "proj.weight", (2, 16))
        words = source.read_encoded(0, 2)
        assert torch.equal(words.codes, codes) and torch.equal(words.scales, scales)
        assert words.weight_divisor == struct.pack("<f", 2.0)
        expected = torch.tensor(
            [
                0.0,
                0.5,
                1.0,
                1.5,
                2.0,
                3.0,
                4.0,
                6.0,
                -0.0,
                -0.5,
                -1.0,
                -1.5,
                -2.0,
                -3.0,
                -4.0,
                -6.0,
            ]
        )
        expected = torch.stack((expected / 2, expected))
        assert torch.equal(source.values().reshape(2, 16), expected)
        assert source.input_divisor() == struct.pack("<f", 1.5)
        assert source.values(16, 16).numel() == 0


def test_nvfp4_modelopt_naming_preserves_words_and_decodes(tmp_path):
    codes = torch.tensor(
        [[0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0]] * 2, dtype=torch.uint8
    )
    scales = torch.tensor([[0x3C], [0x30]], dtype=torch.uint8)
    save_file(
        {
            "proj.weight": codes,
            "proj.weight_scale": scales.view(torch.float8_e4m3fn),
            "proj.weight_scale_2": torch.tensor([4.0], dtype=torch.float32),
            "proj.input_scale": torch.tensor([2.0], dtype=torch.float32),
        },
        str(tmp_path / "model.safetensors"),
    )
    with SafetensorsSource(tmp_path) as store:
        source = matrix_source(store, "proj.weight", (2, 16))
        assert source is not None
        words = source.read_encoded(0, 2)
        assert words.format == "nvfp4"
        assert torch.equal(words.codes, codes) and torch.equal(words.scales, scales)
        # ModelOpt global scales are multipliers; the v3 codec divides, so the
        # stored divisor word is the reciprocal of weight_scale_2.
        assert words.weight_divisor == struct.pack("<f", 0.25)
        assert source.weight_divisor() == struct.pack("<f", 0.25)
        assert source.input_divisor() == struct.pack("<f", 0.5)
        # dequantised values equal the checkpoint values: code value * scale *
        # 4.0 (equivalently code value * scale / 0.25)
        lo = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
             -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
        )
        nibbles = torch.stack((codes & 15, codes >> 4), dim=-1).reshape(2, 16)
        expected = lo[nibbles.long()]
        expected = expected * scales.view(
            torch.float8_e4m3fn
        ).float().repeat_interleave(16, dim=1) * 4.0
        assert torch.equal(source.values().reshape(2, 16), expected)


def test_row_fp8_source_and_reordered_encoded_rows(tmp_path):
    codes = torch.tensor([[0x38, 0xB8, 0x40], [0x30, 0xB0, 0x80]], dtype=torch.uint8)
    scales = torch.tensor([[2.0], [0.5]], dtype=torch.bfloat16)
    save_file(
        {
            "proj.weight": codes.view(torch.float8_e4m3fn),
            "proj.weight_scale": scales,
        },
        str(tmp_path / "model.safetensors"),
    )
    with SafetensorsSource(tmp_path) as store:
        source = compressed_matrix_source(store, "proj", (2, 3), "fp8_e4m3fn_row_bf16")
        assert torch.equal(
            source.values().reshape(2, 3),
            torch.tensor([[2.0, -2.0, 4.0], [0.25, -0.25, -0.0]]),
        )
        reordered = select_rows(source, ((1, 2), (0, 1)))
        words = reordered.read_encoded(0, 2)
        assert torch.equal(words.codes, codes.flip(0))
        assert torch.equal(words.scales, scales.flatten().flip(0))


def test_row_fp8_modelopt_f32_scales_round_to_bf16(tmp_path):
    codes = torch.tensor([[0x38, 0xB8, 0x40], [0x30, 0xB0, 0x80]], dtype=torch.uint8)
    # 2.0000001 is not exactly representable in BF16; the stored word must be
    # the round-to-nearest BF16 form, not the raw FP32 bits.
    f32 = torch.tensor([[2.0000001], [0.5]], dtype=torch.float32)
    save_file(
        {
            "proj.weight": codes.view(torch.float8_e4m3fn),
            "proj.weight_scale": f32,
        },
        str(tmp_path / "model.safetensors"),
    )
    with SafetensorsSource(tmp_path) as store:
        source = compressed_matrix_source(store, "proj", (2, 3), "fp8_e4m3fn_row_bf16")
        words = source.read_encoded(0, 2)
        assert words.scales.dtype == torch.bfloat16
        assert torch.equal(words.scales.flatten(), f32.flatten().to(torch.bfloat16))
        bf16 = f32.flatten().to(torch.bfloat16).float()
        assert torch.equal(
            source.values().reshape(2, 3).float(),
            codes.view(torch.float8_e4m3fn).float() * bf16[:, None],
        )


def test_row_fp8_modelopt_per_tensor_scale_replicates_rows(tmp_path):
    codes = torch.tensor([[0x38, 0xB8, 0x40], [0x30, 0xB0, 0x80]], dtype=torch.uint8)
    global_scale = torch.tensor([0.25], dtype=torch.float32)
    save_file(
        {
            "proj.weight": codes.view(torch.float8_e4m3fn),
            "proj.weight_scale": global_scale,
        },
        str(tmp_path / "model.safetensors"),
    )
    with SafetensorsSource(tmp_path) as store:
        source = compressed_matrix_source(store, "proj", (2, 3), "fp8_e4m3fn_row_bf16")
        words = source.read_encoded(0, 2)
        # the global F32 scale is replicated per row and rounded to BF16 words
        assert words.scales.dtype == torch.bfloat16
        assert torch.equal(words.scales, global_scale.to(torch.bfloat16).repeat(2))
        expected = (
            codes.view(torch.float8_e4m3fn).float() * 0.25
        )
        assert torch.equal(source.values().reshape(2, 3).float(), expected)


def test_shards_without_index_are_discovered(tmp_path):
    first = torch.arange(6, dtype=torch.float32).to(torch.bfloat16).reshape(2, 3)
    second = torch.arange(4, dtype=torch.int32)
    save_file({"a.weight": first}, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file({"b.weight": second}, str(tmp_path / "model-00002-of-00002.safetensors"))
    with SafetensorsSource(tmp_path) as store:
        assert sorted(store.weight_map) == ["a.weight", "b.weight"]
        assert store.describe("b.weight").file.name == "model-00002-of-00002.safetensors"
        assert torch.equal(store.read_flat("a.weight"), first.reshape(-1))
        assert torch.equal(store.read_flat("b.weight"), second)


def _replace_shard(directory, name, tensors):
    """Atomically replace a shard with another valid one (new file identity)."""
    save_file(tensors, str(directory / "replacement.tmp"))
    (directory / "replacement.tmp").replace(directory / name)


def _two_shards(tmp_path):
    first = "model-00001-of-00002.safetensors"
    save_file({"x": torch.tensor([10, 20], dtype=torch.int32),
               "y": torch.tensor([30, 40], dtype=torch.int32)}, str(tmp_path / first))
    save_file({"z": torch.tensor([1, 2], dtype=torch.int32)}, str(tmp_path / "model-00002-of-00002.safetensors"))
    return first


def test_shard_replaced_before_the_first_payload_read_is_refused(tmp_path):
    first = _two_shards(tmp_path)
    with SafetensorsSource(tmp_path) as store:
        assert store.describe("x").shape == (2,)
        _replace_shard(tmp_path, first, {"y": torch.tensor([30, 40], dtype=torch.int32),
                                         "x": torch.tensor([10, 20], dtype=torch.int32)})
        with pytest.raises(ValueError, match="shard changed"):
            store.read_flat("x")


def test_shard_replaced_after_descriptor_eviction_is_refused(tmp_path):
    for i in range(5):
        save_file({f"t{i}": torch.tensor([i, i + 1], dtype=torch.int32)}, str(tmp_path / f"s{i}.safetensors"))
    with SafetensorsSource(tmp_path) as store:
        for i in range(5):  # five shards through four descriptors evict s0
            assert store.read_flat(f"t{i}").tolist() == [i, i + 1]
        _replace_shard(tmp_path, "s0.safetensors", {"t0": torch.tensor([9, 9], dtype=torch.int32)})
        with pytest.raises(ValueError, match="shard changed"):
            store.read_flat("t0")


def test_shard_rewritten_in_place_under_a_warm_descriptor_is_refused(tmp_path):
    path = tmp_path / "model.safetensors"
    save_file({"x": torch.tensor([10, 20], dtype=torch.int32)}, str(path))
    with SafetensorsSource(tmp_path) as store:
        assert store.read_flat("x").tolist() == [10, 20]  # the descriptor is now cached
        before = path.stat()
        data = bytearray(path.read_bytes())
        data[-8:] = torch.tensor([30, 40], dtype=torch.int32).numpy().tobytes()  # same length, same inode
        with path.open("r+b") as stream:
            stream.write(data)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 5_000_000_000))
        with pytest.raises(ValueError, match="shard changed"):
            store.read_flat("x")


def test_unchanged_shards_read_through_eviction_and_reopen(tmp_path):
    for i in range(5):
        save_file({f"t{i}": torch.tensor([i, i + 1], dtype=torch.int32)}, str(tmp_path / f"s{i}.safetensors"))
    with SafetensorsSource(tmp_path) as store:
        for _ in range(2):
            for i in range(5):
                assert store.read_flat(f"t{i}").tolist() == [i, i + 1]


def test_shards_without_index_reject_duplicate_tensors(tmp_path):
    save_file({"a.weight": torch.zeros(2)}, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file({"a.weight": torch.ones(2)}, str(tmp_path / "model-00002-of-00002.safetensors"))
    with pytest.raises(ValueError, match="'a.weight' is in both"):
        SafetensorsSource(tmp_path)


def test_an_index_opened_by_a_relative_path_keeps_reading_its_own_shards_after_a_cwd_change(tmp_path, monkeypatch):
    for name, value in (("a", 7), ("b", 9)):
        (tmp_path / name).mkdir()
        save_file({"w": torch.tensor([value], dtype=torch.int32)}, str(tmp_path / name / "model-0001.safetensors"))
        (tmp_path / name / "model.safetensors.index.json").write_text(
            '{"weight_map": {"w": "model-0001.safetensors"}}', encoding="utf-8")
    monkeypatch.chdir(tmp_path / "a")
    with SafetensorsSource(".") as source:
        monkeypatch.chdir(tmp_path / "b")  # a different checkpoint of the same names and shapes
        assert source.describe("w").shape == (1,)
        assert source.read_flat("w").tolist() == [7]


def test_a_repeated_tensor_in_a_header_or_an_index_is_refused(tmp_path):
    shard = tmp_path / "dup" / "model.safetensors"
    shard.parent.mkdir()
    header = b'{"w":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"w":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}'
    shard.write_bytes(struct.pack("<Q", len(header)) + header + bytes([7, 9]))
    with pytest.raises(ValueError, match="duplicate member 'w'"):
        SafetensorsSource(shard.parent)
    indexed = tmp_path / "indexed"
    indexed.mkdir()
    save_file({"w": torch.tensor([7], dtype=torch.int32)}, str(indexed / "a.safetensors"))
    (indexed / "model.safetensors.index.json").write_text(
        '{"weight_map": {"w": "a.safetensors", "w": "b.safetensors"}}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate member 'w'"):
        SafetensorsSource(indexed)


def test_an_absent_indexed_shard_cannot_join_later(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text(
        '{"weight_map": {"a": "a.safetensors", "b": "b.safetensors"}}', encoding="utf-8")
    save_file({"a": torch.tensor([7])}, str(tmp_path / "a.safetensors"))
    with SafetensorsSource(tmp_path) as store:
        assert store.describe("a").shape == (1,)
        save_file({"b": torch.tensor([9])}, str(tmp_path / "b.safetensors"))
        with pytest.raises(ValueError, match="shard changed"):
            store.describe("b")


def test_a_shard_replaced_before_its_first_header_read_is_refused_under_an_index(tmp_path):
    """RX-755: every indexed shard is noted at entry, so a refresh cannot mix generations before a lazy header read."""
    for name, value in (("a", 7), ("b", 9)):
        save_file({name: torch.tensor([value], dtype=torch.int32)}, str(tmp_path / f"{name}.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        '{"weight_map": {"a": "a.safetensors", "b": "b.safetensors"}}', encoding="utf-8")
    with SafetensorsSource(tmp_path) as store:
        assert store.describe("a").shape == (1,)
        # A same-shape replacement of the not yet opened shard.
        _replace_shard(tmp_path, "b.safetensors", {"b": torch.tensor([5], dtype=torch.int32)})
        os.utime(tmp_path / "b.safetensors", ns=(0, 1_000_000_000_000))
        with pytest.raises(ValueError, match="shard changed"):
            store.describe("b")


def test_an_unread_shard_replaced_by_one_of_the_same_size_and_time_is_refused(tmp_path):
    """RX-1430: a refresh that keeps the publisher's timestamps passed the size and time check, and the artifact held
    both generations. Untouched shards read as before."""
    for name, value in (("a", 7), ("b", 9)):
        save_file({name: torch.tensor([value], dtype=torch.int32)}, str(tmp_path / f"{name}.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        '{"weight_map": {"a": "a.safetensors", "b": "b.safetensors"}}', encoding="utf-8")
    with SafetensorsSource(tmp_path) as store:
        assert store.read_flat("a").tolist() == [7] and store.read_flat("b").tolist() == [9]
    before = (tmp_path / "b.safetensors").stat()
    with SafetensorsSource(tmp_path) as store:
        assert store.read_flat("a").tolist() == [7]
        _replace_shard(tmp_path, "b.safetensors", {"b": torch.tensor([5], dtype=torch.int32)})
        os.utime(tmp_path / "b.safetensors", ns=(before.st_atime_ns, before.st_mtime_ns))
        after = (tmp_path / "b.safetensors").stat()
        assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
        with pytest.raises(ValueError, match="shard changed"):
            store.read_flat("b")


@pytest.mark.parametrize("field", ["shape", "dtype", "data_offsets"])
def test_missing_tensor_fields_are_refused(tmp_path, field):
    item = {"shape": [1], "dtype": "U8", "data_offsets": [0, 1]}
    del item[field]
    header = json.dumps({"w": item}).encode()
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(1))
    with pytest.raises(ValueError, match=field):
        SafetensorsSource(tmp_path)


@pytest.mark.parametrize("header", [{}, {"weight_map": []}, {"weight_map": {"w": 1}}])
def test_invalid_index_map_is_refused(tmp_path, header):
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(header), encoding="utf-8")
    with pytest.raises(ValueError, match="weight_map"):
        SafetensorsSource(tmp_path)


def test_overlapping_tensor_spans_in_a_header_are_refused(tmp_path):
    """RX-756: two tensors never share data bytes; touching spans and empty tensors are fine."""
    def write(name, spans):
        header = ("{" + ",".join(
            f'"{n}":{{"dtype":"U8","shape":[{e - b}],"data_offsets":[{b},{e}]}}' for n, b, e in spans) + "}").encode()
        directory = tmp_path / name
        directory.mkdir()
        (directory / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(8))
        return directory

    store = SafetensorsSource(write("ok", [("a", 0, 4), ("b", 4, 8), ("empty", 4, 4)]))
    assert sorted(store.weight_map) == ["a", "b", "empty"]
    with pytest.raises(ValueError, match="overlap"):
        SafetensorsSource(write("bad", [("a", 0, 5), ("b", 4, 8)]))
