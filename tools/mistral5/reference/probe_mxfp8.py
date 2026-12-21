"""Probe R1's actual SM120 dynamic MXFP8 quantizer at Mistral 5 projection widths.

Run from the pinned R1 environment. This exercises the same quantizer
and scale swizzle as FlashInferCutlassMxfp8LinearKernel.apply_weights.
The host oracle uses powers of two, nearest-even rounding and finite
saturation, without any torch quantization, GPU code or swizzle helper.
"""

import argparse
import json

import numpy as np


def inputs(k):
    # Each finite absolute BF16 bit pattern leads a group of 32.
    # Its neighbours hit mantissa ties, small subnormals and signed zeros.
    rows = (0x7f80 * 32 + 128 * k - 1) // (128 * k) * 128
    peak = np.arange(rows * k // 32, dtype=np.int32) % 0x7f80
    offsets = [0, 1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 48, 64, 80, 96,
               112, 127, 128, 256, 512, 768, 1024, 1536, 1920, 2048, 2176,
               2200, 2240, 2304, 32768, 32768]
    words = np.maximum(peak[:, None] - np.asarray(offsets), 0).astype(np.uint16)
    words[:, 1::2] |= 0x8000
    words[1::2] ^= 0x8000
    return words.reshape(rows, k)


def oracle(words):
    x = (words.astype('<u4') << 16).view('<f4').reshape(-1, 32).astype(np.float64)
    peak = np.max(abs(x), axis=1)
    fraction, exponent = np.frexp(peak)
    # 448 = 0.875 * 2^9. Use the smallest E8M0 power covering the group.
    e = np.where(peak == 0, -127, np.maximum(-127, exponent - 9 + (fraction > 0.875)))
    scaled = np.ldexp(abs(x), -e[:, None])
    _, exp = np.frexp(scaled)
    step = np.where(scaled == 0, -9, np.maximum(-9, exp - 4))
    significand = np.rint(np.ldexp(scaled, -step)).astype(np.int32)
    # A rounded significand of 16 carries into the next binade.
    code = np.minimum(126, (step + 9) * 8 + significand)
    code |= np.signbit(x).astype(np.int32) << 7
    return code.astype(np.uint8), (e + 127).astype(np.uint8)


def probe(k):
    import torch
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        _flashinfer_mxfp8_quantize, mxfp8_e4m3_quantize,
    )
    if _flashinfer_mxfp8_quantize() is None:
        raise RuntimeError("missing R1 FlashInfer quantizer")
    words = inputs(k)
    rows = words.shape[0]
    x = torch.from_numpy(words.view(np.int16)).view(torch.bfloat16).cuda()
    q, s = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
    actual = q.view(torch.uint8).cpu().numpy().reshape(-1, 32)
    scales = s.view(torch.uint8).cpu().numpy().reshape(rows // 128, k // 128, 32, 4, 4)
    scales = scales.transpose(0, 3, 2, 1, 4).reshape(-1)
    expected, want = oracle(words)
    # Keep the mathematical comparison intact. Separately test the
    # hypothesis that scale byte zero flushes the whole group to
    # signed zero on R1. Count mismatches elsewhere independently.
    flushed = np.where(want[:, None] == 0, expected & 128, expected)
    wrong = (actual != expected).any(axis=1) | (scales != want)
    result = dict(k=k, rows=rows, groups=len(want), scales=int((scales != want).sum()),
                  nonzero_scale_mismatches=int((wrong & (want != 0)).sum()),
                  flush_residual_codes=int((actual != flushed).sum()),
                  codes=int((actual != expected).sum()), mismatched_groups=int(wrong.sum()), examples=[])
    if wrong.any():
        bad = np.flatnonzero(wrong)
        for i in np.unique(bad[np.linspace(0, len(bad) - 1, 6, dtype=int)]):
            indices = np.flatnonzero(actual[i] != expected[i])
            j = indices[0] if len(indices) else 0
            result["examples"].append(dict(peak=int(words.reshape(-1, 32)[i, 0] & 0x7fff),
                                           scale=[int(scales[i]), int(want[i])],
                                           code=[int(actual[i, j]), int(expected[i, j])]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-flush", action="store_true",
                        help="check the SM120 signed zero convention and still report mathematical differences")
    args = parser.parse_args()
    results = [probe(k) for k in (3072, 4096, 12288)]
    print(json.dumps(results, indent=2))
    if args.expect_flush:
        raise SystemExit(int(any(r["scales"] or r["flush_residual_codes"] for r in results)))
    raise SystemExit(int(any(r["mismatched_groups"] for r in results)))
