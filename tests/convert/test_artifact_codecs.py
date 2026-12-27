"""tools/artifact encoders and streaming outputs: what a rejected or unaligned input must leave behind."""

from __future__ import annotations

import struct

import pytest
import torch

from tools.artifact.codecs.direct import encode_direct
from tools.artifact.codecs.row_split import (
    decode_row_split_codes,
    dequantize_row_split,
    encode_row_split,
    row_split_geometry,
    split_row_planes,
)
from tools.artifact.schema import TensorSpec
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import ArtifactWriter


def test_a_rejected_multiplier_change_writes_nothing_and_the_block_can_be_retried(tmp_path):
    """RX-792: the multiplier of a later row block is checked before any byte or coverage is written."""
    writer = ArtifactWriter(
        tmp_path / "m.infernix",
        [TensorSpec("w", (32, 32), "nvfp4_mul", "nvfp4_rg16_v1")],
        components={"text": {"config": {}}},
        bindings={},
    )
    output = TensorOutput(writer, "w")
    first, second = struct.pack("<f", 2.0), struct.pack("<f", 4.0)
    codes = torch.zeros(16, 16, dtype=torch.uint8)
    scales = torch.full((16, 2), 0x38, dtype=torch.uint8)
    output.write_codes(0, codes, scales, weight_multiplier=first)
    with pytest.raises(ValueError, match="multiplier changed"):
        output.write_codes(16, codes, scales, weight_multiplier=second)
    output.write_codes(16, codes, scales, weight_multiplier=first)  # not "overlapping coverage": nothing was written
    writer.finish()


def test_an_activation_scale_whose_fp32_reciprocal_overflows_is_refused():
    """RX-832: the smallest FP32 subnormal is positive and finite, but the engine's fl32(1 / s) is infinite."""
    from tools.convert.methods import AuxiliaryValue

    AuxiliaryValue.activation_scale(0.0390625)
    AuxiliaryValue.activation_scale(2.0**-120)
    for tiny in (struct.pack("<I", 1), 2.0**-130):
        with pytest.raises(ValueError, match="reciprocal"):
            AuxiliaryValue.activation_scale(tiny)


def test_a_destination_without_hard_links_is_refused_before_any_conversion_work(tmp_path, monkeypatch):
    """RX-897: publication is hard-link only; discover that first."""
    import os

    from tools.artifact.writer import require_hard_links
    from tools.convert.pipeline import convert

    require_hard_links(tmp_path / "fresh" / "dir")  # supported: passes, leaves nothing behind
    assert list((tmp_path / "fresh" / "dir").iterdir()) == []

    def no_links(*args, **kwargs):
        raise OSError(1, "Operation not permitted")

    monkeypatch.setattr(os, "link", no_links)
    with pytest.raises(OSError, match="hard links"):
        require_hard_links(tmp_path)
    assert list(tmp_path.glob(".linkcheck.*")) == []

    class Unprepared:
        def prepare(self, **_):
            raise AssertionError("conversion work started before the publication check")

    with pytest.raises(OSError, match="hard links"):
        convert(None, Unprepared(), tmp_path / "out.infernix", device="cpu")


def _codes_and_scales(rows=4, k=128):
    geometry = row_split_geometry("q4_g64_fp16", (rows, k))
    codes = torch.randint(-8, 8, (rows, geometry.groups_per_row, 64), dtype=torch.int8)
    scales = torch.full((rows, geometry.groups_per_row), 0.5, dtype=torch.float16)
    return codes, scales


@pytest.mark.parametrize(("format", "dtype", "one", "negative_zero"), [
    ("bf16", torch.bfloat16, "803f", "0080"),
    ("fp32", torch.float32, "0000803f", "00000080"),
    ("int32", torch.int32, "01000000", "00000000"),
])
def test_a_one_element_view_with_a_wide_stride_encodes(format, dtype, one, negative_zero):
    # PyTorch calls it contiguous whatever its stride, and a view as bytes refused it.
    words = torch.tensor([1, 2, 3], dtype=dtype)
    view = words[::2][:1]
    assert view.stride() == (2,)
    for shaped in (view, view.reshape(()), view.reshape(1, 1, 1)):
        assert encode_direct(shaped, format).hex() == one
    offset = words[::2][1:]
    assert encode_direct(offset, format) == encode_direct(torch.tensor([3], dtype=dtype), format)
    zero = torch.tensor([-0.0, 1.0, 1.0]).to(dtype)[::2][:1]
    assert encode_direct(zero, format).hex() == negative_zero
    with pytest.raises(TypeError, match="encoding requires"):
        encode_direct(view.to(torch.float64), format)


def test_one_group_with_a_wide_stride_scale_encodes():
    codes = torch.arange(128, dtype=torch.int8).reshape(1, 1, 128)  # one group a row, so one scale
    scales = torch.tensor([0.5, 2.0], dtype=torch.float16).reshape(1, 2)[:, ::2]
    assert scales.stride(-1) == 2
    assert encode_row_split(codes, scales, "q8_g128_fp16", (1, 128)) == encode_row_split(
        codes, torch.tensor([[0.5]], dtype=torch.float16), "q8_g128_fp16", (1, 128))


def test_grouped_encoding_refuses_nonfinite_scales_but_keeps_signed_and_zero_ones():
    """RX-793."""
    codes, scales = _codes_and_scales()
    encode_row_split(codes, scales, "q4_g64_fp16", (4, 128))
    for ok in (-0.5, 0.0):
        scales[0, 0] = ok
        encode_row_split(codes, scales, "q4_g64_fp16", (4, 128))
    for bad in (float("nan"), float("inf"), float("-inf")):
        scales[1, 1] = bad
        with pytest.raises(ValueError, match="finite"):
            encode_row_split(codes, scales, "q4_g64_fp16", (4, 128))


def test_a_scale_plane_at_an_odd_storage_offset_decodes_like_the_same_bytes_alone():
    """RX-867: same-device slices and borrowed RowPlanes may start anywhere in a larger byte buffer."""
    codes, scales = _codes_and_scales()
    payload = encode_row_split(codes, scales, "q4_g64_fp16", (4, 128))
    geometry = row_split_geometry("q4_g64_fp16", (4, 128))
    reference = decode_row_split_codes(payload, "q4_g64_fp16", (4, 128))
    shifted = torch.cat((torch.zeros(1, dtype=torch.uint8), torch.frombuffer(bytearray(payload), dtype=torch.uint8)))
    view = shifted[1:]  # a contiguous slice starting at storage offset 1
    got_scales, got_codes = decode_row_split_codes(view, "q4_g64_fp16", (4, 128))
    assert torch.equal(got_scales, reference[0]) and torch.equal(got_codes, reference[1])
    planes = split_row_planes(view, geometry)
    assert planes.scale.storage_offset() % 2 == 1
    got_scales, got_codes = decode_row_split_codes(planes, "q4_g64_fp16", (4, 128))
    assert torch.equal(got_scales, reference[0]) and torch.equal(got_codes, reference[1])
    assert torch.equal(dequantize_row_split(view, "q4_g64_fp16", (4, 128)),
                       dequantize_row_split(payload, "q4_g64_fp16", (4, 128)))
