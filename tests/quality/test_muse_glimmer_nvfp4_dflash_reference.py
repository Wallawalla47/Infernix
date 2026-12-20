"""Synthetic mutation-sensitive tests of the Muse NVFP4 and DFlash2 boundary."""

import unittest

import numpy as np

from tools.muse_glimmer.reference import dflash2_contract as draft
from tools.muse_glimmer.reference import nvfp4_projection as fp4


class MuseNvfp4Tests(unittest.TestCase):
    def test_wire_scale_and_halfway_rounding(self):
        # amax=6 and s_a=1/8, so the encoded FP8 scale is 8 (0x50).
        # The even nibble wins each mathematical midpoint.
        x = np.array([[6., 5., 3.5, 2.5, 1.75, 1.25, .75, .25,
                       -6., -5., -3.5, -2.5, -1.75, -1.25, -.75, -.25]], np.float32)
        packed, scales = fp4.quantize_activation(x, np.float32(.125))
        np.testing.assert_array_equal(scales, [[0x50]])
        np.testing.assert_array_equal(packed, [[0x67, 0x46, 0x24, 0x02, 0xEF, 0xCE, 0xAC, 0x8A]])
        self.assertEqual(fp4.launch_alpha(.125, .5), .0625)
        # Reciprocal misuse can be invisible after decode with convenient
        # scales; assert the scaled wire plane independently.
        _, wrong = fp4.quantize_activation(x, np.float32(8))
        self.assertNotEqual(wrong[0, 0], scales[0, 0])

    def test_zero_underflow_and_saturation(self):
        x = np.array([[0]*16, [2**-20]*16, [2**10]*16], np.float32)
        packed, scales = fp4.quantize_activation(x, np.float32(.125))
        np.testing.assert_array_equal(scales[:, 0], [0, 0, 126])
        np.testing.assert_array_equal(packed[:, 0], [0, 0, 0x77])
        self.assertEqual(fp4.E4M3FN[126], 448)
        with self.assertRaisesRegex(ValueError, "positive FP32"):
            fp4.quantize_activation(x, 0.0)
        with self.assertRaisesRegex(ValueError, "finite"):
            fp4.quantize_activation(np.full((1, 16), np.inf), .125)

    def test_code_order_and_weight_scale_multiplier(self):
        codes = np.tile(np.array([0x23], dtype=np.uint8), (1, 8))
        scales = np.array([[0x40]], dtype=np.uint8)
        np.testing.assert_array_equal(fp4.logical_weight(codes, scales, .25),
                                      [[.75, .5] * 8])
        with self.assertRaisesRegex(ValueError, "finite nonnegative"):
            fp4.logical_weight(codes, np.array([[0x7f]], dtype=np.uint8), .25)
        with self.assertRaisesRegex(ValueError, "finite nonnegative"):
            fp4.logical_weight(codes, np.array([[0x80]], dtype=np.uint8), .25)

    def test_static_w4a4_nontrivial_alpha_and_bf16_boundary(self):
        # Every stored weight decodes to one: e2m1=1, group scale=2, w2=1/2.
        codes = np.full((1, 8), 0x22, dtype=np.uint8)
        scales = np.array([[0x40]], dtype=np.uint8)
        x = w = np.ones((1, 16), dtype=np.float32)
        out = fp4.projection_diagnostic(x, w, codes, scales, .5, .125)
        self.assertEqual(out["bf16_control"], [[16]])
        self.assertEqual(out["nvfp4_weight_only"], [[16]])
        # E4M3 rounds 8/6 to 1.375, E2M1 ratios round to 6,
        # so output is 16 * (6*1.375/8) = 16.5, exactly BF16.
        self.assertEqual(out["nvfp4_w4a4_cpu_diagnostic"], [[16.5]])
        self.assertEqual(out["launch_alpha_rn"], .0625)


class MuseDFlash2ContractTests(unittest.TestCase):
    def test_tap_order_and_full_noise_before_prefix_selection(self):
        layers = {i: np.array([[i, 10 + i]], dtype=np.float32) for i in range(52)}
        np.testing.assert_array_equal(draft.concatenate_taps(layers),
                                      [[1, 11, 13, 23, 25, 35, 37, 47, 49, 59]])
        self.assertEqual(draft.BLOCK_INPUT_SLOTS, (2, 14, 26, 38, 50))
        ids, pos, keep = draft.proposal_block(2048, 5, 2)
        self.assertEqual(ids, (5,) + (201818,) * 15)
        self.assertEqual(pos, tuple(range(2048, 2064)))
        self.assertEqual(pos[keep], (2049, 2050))
        self.assertEqual(draft.proposal_block(2048, 5, 15)[:2], (ids, pos))
        with self.assertRaisesRegex(ValueError, "target-only"):
            draft.proposal_block(draft.MAX_CONTEXT - 15, 5, 1)

    def test_absolute_noncausal_mask_and_tail_noise_dependency(self):
        keys, visible = draft.draft_visibility(2049)
        # This key has a physical slot but is just outside the anchor window.
        self.assertEqual(keys[1], 1)
        self.assertFalse(visible[0, 1])
        self.assertTrue(visible[0, 2])
        self.assertTrue(visible[0, -1], "last future noise row remains visible")
        self.assertFalse(visible[-1, 2])
        cold_keys, cold_visible = draft.draft_visibility(1)
        self.assertTrue(cold_visible[0, 0])
        self.assertTrue(np.all(cold_keys[1:2048] < 0))
        self.assertFalse(np.any(cold_visible[:, 1:2048]))
        # Simple equal logits: the first proposal attends to the last noise
        # row. Short-circuiting the noise block measurably changes that row.
        weights = np.zeros(len(keys)); weights[-1] = 9.0
        self.assertGreater(np.mean(weights[visible[1]]), 0)
        short_keys, short = draft.draft_visibility(2049, noise_width=3)
        self.assertFalse(np.any(short_keys == keys[-1]))
        self.assertEqual(np.mean(np.zeros(len(short_keys))[short[1]]), 0)

    def test_grouped_convolution_does_not_carry_previous_block(self):
        x = np.arange(1, 9, dtype=np.float32).reshape(2, 4)
        base = np.stack((np.ones(4), 2 * np.ones(4))).astype(np.float32)
        # First pair has +1 tap-0 in row 1; second pair has -1 tap-1.
        delta = np.zeros((2, 2, 2), dtype=np.float32)
        delta[1, 0, 0] = 1
        delta[1, 1, 1] = -1
        y = draft.convolve_one_side(x, base, delta, group_size=2)
        np.testing.assert_array_equal(y, [[1, 2, 3, 4], [12, 16, 10, 12]])
        np.testing.assert_array_equal(draft.convolve_one_side(x[1:], base, delta[1:], group_size=2), [[10, 12, 7, 8]])

    def test_selector_both_bf16_casts_change_greedy_path(self):
        pred = np.zeros((33, 256), np.float32)
        succ = np.zeros_like(pred)
        pred[0, 0], pred[2, 0] = 1.0078125, 2
        succ[1, 0], succ[17, 0] = 1.078125, -1
        h = np.zeros((2, 256), np.float32)
        h[:, 0] = 1.0390625
        ids = np.arange(1, 33).reshape(2, 16)
        raw = np.full((2, 16), -8, np.float32)
        raw[0, 0], raw[0, 1] = 0, 1.127
        raw[1, 0], raw[1, 1] = 1.5, 0
        edges = draft.selector_edges(ids, raw, h, pred, succ, 0)
        self.assertEqual(edges[0, 0, 0], np.float32(1.125))
        self.assertEqual(edges[0, 0, 1], np.float32(1.127))
        self.assertEqual(draft.select_greedy_path(ids, edges, 0), (0, 2, 18))
        # The actual predecessor is token 2. Scoring as if predecessor slot
        # zero had been selected makes step two choose token 17 instead.
        self.assertEqual(np.argmax(edges[1, 0]), 0)
        self.assertEqual(np.argmax(edges[1, 1]), 1)
        # Omitting either of the two BF16 casts changes the first choice.
        for wrong in (1.1328125, 1.128662109375):
            altered = edges.copy()
            altered[0, 0, 0] = wrong
            self.assertEqual(draft.select_greedy_path(ids, altered, 0), (0, 1, 17))

    def test_commit_drops_rejected_suffix_and_noise_even_at_wrap(self):
        c = draft.Frontier(2048, 2046, 2)
        # Reject draft token 13, and keep the correction as new pending.
        p = draft.commit(c, 10, (11, 12, 13), 2, 33, 3)
        self.assertEqual(p, draft.Commitment(draft.Frontier(2051, 2048, 3), (10, 11, 12), (11, 12, 33), 33))
        tail = draft.commit(c, 10, (11, 12, 13), 2, 33, 2, terminal=True)
        self.assertEqual(tail.input_tokens, (10, 11))
        self.assertEqual(tail.output_tokens, (11, 12))
        self.assertIsNone(tail.pending)
        reject_first = draft.commit(c, 10, (11, 12, 13), 0, 33, 1, eagerly_materialize=True)
        self.assertEqual(reject_first, draft.Commitment(draft.Frontier(2049, 2049, 0), (10,), (33,), 33))
        cancelled = draft.commit(c, 10, (11, 12, 13), 2, 33, 3, cancelled=True)
        self.assertEqual(cancelled, draft.Commitment(c, (), (), None))
        with self.assertRaisesRegex(ValueError, "verified"):
            draft.commit(c, 10, (11, 12, 13), 2, 33, 4)


if __name__ == "__main__":
    unittest.main()
