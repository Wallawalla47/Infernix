"""Analytic and separately evaluated synthetic Muse text fixtures (CPU only)."""

import math
import struct
import unittest

import numpy as np

from tools.muse_glimmer.reference.text_oracle import (
    TextBlock,
    bf16,
    executorch_text_rope,
    hf_eager_attention,
    hf_eager_text,
    hf_text_rope,
    local_staging_span,
    rms_bf16,
    transform_logits,
    visible_span,
)


def _r16_scalar(value: float) -> float:
    """Independent scalar rounding for finite fixture values using division."""
    word, = struct.unpack("<I", struct.pack("<f", value))
    head, remainder = divmod(word, 65536)
    if remainder > 32768 or remainder == 32768 and head % 2:
        head += 1
    return struct.unpack("<f", struct.pack("<I", head * 65536))[0]


class MuseGlimmerTextOracleTest(unittest.TestCase):
    def test_bf16_midpoints_negative_zero_and_nan(self):
        u = np.array([0x3F808000, 0x3F818000, 0xBF808000, 0x80000000,
                      0x00008000, 0x00018000, 0x7F800001], dtype=np.uint32)
        got = bf16(u.view(np.float32)).view(np.uint32)
        np.testing.assert_array_equal(got[:-1], [0x3F800000, 0x3F820000, 0xBF800000,
                                                0x80000000, 0, 0x00020000])
        self.assertTrue(np.isnan(got[-1:].view(np.float32)[0]))

    def test_distinct_embedding_centered_and_final_gain(self):
        x = np.array([[1.0, 1.75, -2.0, 0.375]], dtype=np.float32)
        gain = np.array([0.03125, -0.5, 0.3125, 0.125], dtype=np.float32)
        root = math.sqrt(sum(float(v) ** 2 for v in x[0]) / 4 + 1e-5)
        expected = [_r16_scalar(float(v) / root * (1 + float(g))) for v, g in zip(x[0], gain)]
        got = rms_bf16(x, gain=gain, centered=True)
        np.testing.assert_array_equal(got[0], expected)
        wrong = [_r16_scalar(_r16_scalar(float(v) / root) * (1 + float(g))) for v, g in zip(x[0], gain)]
        self.assertNotEqual(expected, wrong, "fixture must distinguish premature cast")
        plain = [_r16_scalar(float(v) / root * float(g)) for v, g in zip(x[0], gain)]
        np.testing.assert_array_equal(rms_bf16(x, gain=gain)[0], plain)
        np.testing.assert_array_equal(rms_bf16(x)[0], [_r16_scalar(float(v) / root) for v in x[0]])

    def test_real_geometry_causal_window_and_group_boundary(self):
        # Uniform scores make the independent analytic result simple. Token
        # zero distinguishes the first drop; token 2049 is poisonous future.
        positions = [2046, 2047, 2048]
        q = np.zeros((len(positions), 32, 128), dtype=np.float32)
        k = np.zeros((2050, 2, 128), dtype=np.float32)
        v = k.copy()
        v[0, :, 0] = [2048, -4096]
        v[2049, :, 0] = [4096, 4096]
        local = hf_eager_attention(q, k, v, positions, local=True)
        global_ = hf_eager_attention(q, k, v, positions, local=False)
        for i, p in enumerate(positions):
            effective_n = min(p + 1, 2048)
            local_expected = np.repeat(
                [2048 * _r16_scalar(1 / effective_n), -4096 * _r16_scalar(1 / effective_n)], 16
            ) if p < 2048 else np.zeros(32)
            global_expected = np.repeat(
                [2048 * _r16_scalar(1 / (p + 1)), -4096 * _r16_scalar(1 / (p + 1))], 16
            )
            np.testing.assert_array_equal(local[i, :, 0], local_expected)
            np.testing.assert_array_equal(global_[i, :, 0], global_expected)
        np.testing.assert_array_equal(local[..., 1:], np.zeros_like(local[..., 1:]))
        np.testing.assert_array_equal(hf_eager_attention(q[-1:], k[1:], v[1:], [2048],
                                                         local=True, key_start=1), local[-1:])
        with self.assertRaisesRegex(ValueError, "missing visible"):
            hf_eager_attention(q[-1:], k[2:], v[2:], [2048], local=True, key_start=2)
        with self.assertRaisesRegex(ValueError, "missing visible"):
            hf_eager_attention(q[-1:], k[1:], v[1:], [2048], local=False, key_start=1)

    def test_partial_logits_and_pv_boundaries(self):
        # Independent two-key softmax with nontrivial scaled, rounded score.
        q = np.array([[[1.5, -0.75]]], dtype=np.float32)
        k = np.array([[[1.25, 0.5]], [[-0.5, 0.25]]], dtype=np.float32)
        v = np.array([[[2.0, 0.5]], [[-3.0, 1.0]]], dtype=np.float32)
        scores = [_r16_scalar(_r16_scalar(1.5 * x - 0.75 * y) / math.sqrt(2.0)) for x, y in k[:, 0]]
        a, b = (math.exp(s - max(scores)) for s in scores)
        p0, p1 = _r16_scalar(a / (a + b)), _r16_scalar(b / (a + b))
        expected = [_r16_scalar(p0 * 2 - p1 * 3), _r16_scalar(p0 / 2 + p1)]
        np.testing.assert_array_equal(hf_eager_attention(q, k, v, [1], local=False)[0, 0], expected)

    def test_staging_span_wrap_partial_commit(self):
        for pos, expected in [(2046, (0, 2047)), (2047, (0, 2048)), (2048, (1, 2049)),
                              (4096, (2049, 4097)), (1_048_575, (1_046_528, 1_048_576))]:
            self.assertEqual(visible_span(pos, local=True), expected)
            self.assertEqual(visible_span(pos, local=False), (0, pos + 1))
        begin, end = local_staging_span(2048, 3)
        self.assertEqual((begin, end), (1, 2051))
        self.assertEqual(end - begin, 2047 + 3)
        # A subsequent trial after accepting 1 row retains an older key that
        # a premature 3-row commit would overwrite in a 2,048-slot ring.
        self.assertEqual(visible_span(2048 + 1, local=True), (2, 2050))
        self.assertNotEqual(2 % 2048, 2049 % 2048)
        self.assertEqual(2 % 2048, 2050 % 2048)
        with self.assertRaises(ValueError):
            local_staging_span(2048, 0)

    def test_absolute_rope_and_nope_at_window_wraps(self):
        positions = [0, 2048, 4096, 1_048_575]
        x = np.zeros((len(positions), 1, 128), dtype=np.float32)
        x[..., 0] = 1.0
        h = hf_text_rope(x, positions, local=True)
        e = executorch_text_rope(x, positions, local=True)
        for i, p in enumerate(positions):
            # Frequency of the first pair is exactly 1, at all theta.
            c, s = _r16_scalar(math.cos(p)), _r16_scalar(math.sin(p))
            self.assertEqual((h[i, 0, 0], h[i, 0, 64]), (c, s))
            self.assertEqual((e[i, 0, 0], e[i, 0, 1]), (c, s))
        self.assertNotEqual(h[0, 0, 64], h[1, 0, 64], "must not reset position modulo 2048")
        np.testing.assert_array_equal(hf_text_rope(x, positions, local=False), x)
        np.testing.assert_array_equal(executorch_text_rope(x, positions, local=False), x)

    def test_rope_reference_casts_are_distinct(self):
        # Convert equivalent half-split coordinates to interleaved before
        # comparing. At least one component is different from extra HF casts.
        x = np.array([[[0.171875, -1.375, -2.25, 0.8125]]], dtype=np.float32)
        interleaved = x[..., [0, 2, 1, 3]]
        hf = hf_text_rope(x, [2049], local=True)[..., [0, 2, 1, 3]]
        et = executorch_text_rope(interleaved, [2049], local=True)
        self.assertFalse(np.array_equal(hf, et))

    def test_raw_logits_and_distinct_softcap_order(self):
        raw = [0.5078125, -9.625, 10.6875, 100, 1024]
        expected = [_r16_scalar(_r16_scalar(math.tanh(_r16_scalar(_r16_scalar(x * (1 / math.sqrt(26))) / 20))) * 20)
                    for x in raw]
        hf = transform_logits(raw, route="transformers-eager")
        et = transform_logits(raw, route="executorch-fp32")
        np.testing.assert_array_equal(hf, expected)
        np.testing.assert_allclose(et, [20 * math.tanh(x / (20 * math.sqrt(26))) for x in raw], rtol=2e-7)
        self.assertFalse(np.array_equal(hf, et))
        self.assertNotEqual(hf[-1], raw[-1])
        self.assertTrue(np.max(np.abs(hf)) <= 20)
        with self.assertRaisesRegex(ValueError, "unknown softcap"):
            transform_logits(raw, route="unspecified")

    def test_four_block_trace_preserves_local_and_global(self):
        ident = np.eye(4, dtype=np.float32)
        zeros = np.zeros(4, dtype=np.float32)
        zmat = np.zeros_like(ident)
        # Identity attention path plus deliberately nonzero MLP for stage
        # visibility; tiny layout: 2 Q heads, 1 KV head, D=2, local span 2.
        block = TextBlock(zeros, zeros, zeros, zeros,
                          ident, ident[:2], ident[:2], zmat, ident, ident, ident, ident)
        raw = np.array([[1, 2, 3, 4], [0, 1, 1, 1], [-1, 2, 1, 4]], np.float32)
        trace = hf_eager_text(raw, [block] * 4, np.ones(4, dtype=np.float32), ident,
                              q_heads=2, kv_heads=1, dim=2, window=2)
        self.assertEqual(len(trace["blocks"]), 4)
        for layer in trace["blocks"][:3]:
            self.assertFalse(np.array_equal(layer["q_rotated"][1:], layer["q_scaled"][1:]))
        np.testing.assert_array_equal(trace["blocks"][3]["q_rotated"], trace["blocks"][3]["q_scaled"])
        np.testing.assert_array_equal(trace["raw_logits"], trace["final_norm"])
        self.assertFalse(np.array_equal(trace["raw_logits"], trace["logits"]))
        self.assertFalse(np.array_equal(trace["blocks"][0]["ffn_post_norm"], np.zeros_like(raw)))


if __name__ == "__main__":
    unittest.main()
