"""``mxfp4_e2m1_g32_e8m0`` and ``mxfp4_expert_rg16_v1`` (tools/artifact/codecs/mxfp4_expert.py): the exact value
decoder on hand-checked words, the exact record round trip, the quad order of a unit, the record geometry the C++
reader shares (tests/artifact/test_reader.cpp), Mistral 5's record size, and the refused scale words."""

from __future__ import annotations

import pytest
import torch

from tools.artifact.codecs.mxfp4_expert import (
    MXFP4_INT64_ROW_SPREAD,
    MXFP4_MAX_ROW_SPREAD,
    decode_mxfp4,
    decode_mxfp4_expert_bank_words,
    encode_mxfp4_expert_records,
    require_row_spread,
    row_exponent_spread,
    unpack_nibbles,
    validate_mxfp4_words,
)
from tools.artifact.layouts import encoded_size, mxfp4_expert_geometry

E, H, I = 3, 64, 96


def _words(seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    def codes(*shape):
        return torch.randint(0, 256, shape, generator=g, dtype=torch.uint8)

    def scales(*shape):
        return torch.randint(3, 247, shape, generator=g, dtype=torch.uint8)

    return {
        "up_codes": codes(E, I, H // 2), "up_scales": scales(E, I, H // 32),
        "down_codes": codes(E, H, I // 2), "down_scales": scales(E, H, I // 32),
    }


def test_values_are_exact():
    # Byte 0x21: element 0 (low nibble) is code 1 = +0.5, element 1 is code 2 = +1.0; 0xF8: -0.0 then -6.0.
    packed = torch.tensor([[0x21, 0xF8] + [0x77] * 14], dtype=torch.uint8)
    values = decode_mxfp4(packed, torch.tensor([[130]], dtype=torch.uint8))  # 2^(130 - 127) = 8
    assert values[0, :4].tolist() == [4.0, 8.0, 0.0, -48.0]
    assert torch.signbit(values[0, 2])
    assert values[0, 4:].tolist() == [48.0] * 28  # code 7 = 6.0
    tiny = decode_mxfp4(torch.full((1, 16), 0x11, dtype=torch.uint8), torch.tensor([[3]], dtype=torch.uint8))
    assert tiny[0, 0].item() == 2.0 ** -125  # 0.5 * 2^(3 - 127): a normal FP32 value


def test_round_trip_is_exact():
    words = _words()
    payload = encode_mxfp4_expert_records(*words.values(), (E, H, I))
    assert len(payload) == encoded_size("mxfp4_expert_rg16_v1", "mxfp4_e2m1_g32_e8m0", (E, H, I))
    decoded = decode_mxfp4_expert_bank_words(payload, (E, H, I))
    assert all(torch.equal(words[key], decoded[key]) for key in words)


def test_unit_is_nvfp4_quad_order_on_32_element_blocks():
    words = _words(1)
    payload = torch.frombuffer(bytearray(encode_mxfp4_expert_records(*words.values(), (E, H, I))), dtype=torch.uint8)
    g = mxfp4_expert_geometry("mxfp4_e2m1_g32_e8m0", (E, H, I))
    up = unpack_nibbles(words["up_codes"])
    expert, group, block = 2, 3, 1
    base = expert * g.record_stride + (group * g.up_blocks + block) * 272
    for q in range(8):
        for j in range(32):
            k = 32 * block + 4 * q + j % 4
            low = up[expert, 16 * group + j // 4, k]
            high = up[expert, 16 * group + 8 + j // 4, k]
            assert payload[base + 32 * q + j].item() == (low | (high << 4)).item()
    assert torch.equal(payload[base + 256:base + 272], words["up_scales"][expert, 16 * group:16 * group + 16, block])
    # The down matrix starts at up_bytes (row 0's first four k with row 8's in the high nibbles); the padding is zero.
    down = unpack_nibbles(words["down_codes"])
    first = payload[expert * g.record_stride + g.up_bytes:][:4]
    assert torch.equal(first, down[expert, 0, :4] | (down[expert, 8, :4] << 4))
    assert g.record_stride > g.record_bytes
    assert not payload[expert * g.record_stride + g.record_bytes:(expert + 1) * g.record_stride].any()


def test_mistral5_record():
    g = mxfp4_expert_geometry("mxfp4_e2m1_g32_e8m0", (512, 768, 4096))
    # 6,291,456 weights at 4.25 bits: codes plus one scale word per 32, already a multiple of 4 KiB.
    assert (g.up_bytes, g.record_bytes, g.record_stride) == (1_671_168, 3_342_336, 3_342_336)
    assert g.payload_bytes == 512 * 3_342_336


def test_refused_words():
    words = _words(2)
    bad = words["up_scales"].clone()
    for word in (0, 2, 247, 255):
        bad[0, 0, 0] = word
        with pytest.raises(ValueError, match="scale words"):
            encode_mxfp4_expert_records(words["up_codes"], bad, words["down_codes"], words["down_scales"], (E, H, I))
    with pytest.raises(ValueError, match="do not pair"):
        validate_mxfp4_words(torch.zeros(4, 16, dtype=torch.uint8), torch.zeros(4, 2, dtype=torch.uint8) + 127)
    with pytest.raises(TypeError):
        encode_mxfp4_expert_records(words["up_codes"][:, :-1], words["up_scales"], words["down_codes"],
                                    words["down_scales"], (E, H, I))
    with pytest.raises(ValueError, match="divisible by 32"):
        mxfp4_expert_geometry("mxfp4_e2m1_g32_e8m0", (1, 48, 64))


def test_row_exponent_spread_ignores_zero_blocks():
    packed = torch.zeros(2, 64, dtype=torch.uint8)  # two rows of 128 elements: four blocks each
    packed[0, :16] = 0x11
    packed[0, 32:48] = 0x11
    packed[1, 48:64] = 0x22
    scales = torch.tensor([[120, 200, 125, 250], [10, 20, 30, 127]], dtype=torch.uint8)
    assert row_exponent_spread(packed, scales) == 5  # row 0: blocks 0 and 2 live (120, 125); row 1: block 3 only


def test_row_spread_bounds_hold_the_worst_row():
    # The bounds' own arithmetic (provisional on the kernel's limb form): 128 blocks of the largest partial, |c| <= 12
    # against |X| <= 2^21 (a16_limbs.cuh), each shifted by the largest admitted spread.
    largest_partial = 32 * 12 * 2**21
    assert largest_partial < 2**31  # a block's partial is exact in int32
    row = 128 * largest_partial
    assert row * 2**MXFP4_INT64_ROW_SPREAD < 2**63 <= row * 2**(MXFP4_INT64_ROW_SPREAD + 1)
    assert row * 2**MXFP4_MAX_ROW_SPREAD < 2**127 <= row * 2**(MXFP4_MAX_ROW_SPREAD + 1)
    packed = torch.full((1, 64), 0x11, dtype=torch.uint8)  # four live blocks
    at_bound = torch.tensor([[100, 100, 100, 100 + MXFP4_MAX_ROW_SPREAD]], dtype=torch.uint8)
    assert require_row_spread(packed, at_bound) == MXFP4_MAX_ROW_SPREAD
    with pytest.raises(ValueError, match="binades"):
        require_row_spread(packed, at_bound + torch.tensor([[0, 0, 0, 1]], dtype=torch.uint8))
    dead = packed.clone()
    dead[0, 48:] = 0  # the far block has no nonzero code, so its scale does not count
    assert require_row_spread(dead, at_bound + torch.tensor([[0, 0, 0, 1]], dtype=torch.uint8)) == 0
