"""CPU checks for residual, route and logit alignment on a forced prefix."""

import unittest

import numpy as np

from tests.models.mistral5.check_prefix_trace import insertions, paired, spread


class PrefixTrace(unittest.TestCase):
    def test_alignment(self):
        a = np.full((2, 128, 3, 2), 0x3f80, dtype="<u2")
        b = a.copy()
        b[1, 82, 2] = 0x4000
        rows = np.tile(np.arange(10), (1, 128, 1))
        ranked = rows[..., ::-1].copy()
        ranked[0, 82, :2] = (12, 23)
        scores = np.zeros((128, 4), dtype=np.float32)
        other = scores.copy()
        other[82, 1] = 3
        result = paired((a, rows, scores), (b, ranked, other), [(0, "M", "-"), (2, "*", "E")])
        self.assertEqual(result["first_difference"], 1)
        self.assertEqual(result["first_route_difference"], 1)
        self.assertEqual(result["changed_sets"], 1)
        self.assertEqual(result["exchanges"], 2)
        block = result["layers"][1]
        self.assertEqual((block["token"], block["stream"], block["worst"]), (82, 2, 1.0))
        self.assertEqual(result["logits"]["mismatch_positions"], [82])

    def test_corrupt(self):
        x = np.arange(10).reshape(1, -1)
        self.assertEqual(insertions(x, x[..., ::-1]).item(), 0)
        for bad in [-1, 512, 6]:
            other = x.copy()
            other[0, 0] = bad
            with self.assertRaisesRegex(ValueError, "route IDs"):
                insertions(x, other)
        a = np.zeros((3, 3, 1), dtype="<u2")
        b = a.copy()
        b[0, 1, 0] = 0x7f80
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            spread(a, b)
        with self.assertRaisesRegex(ValueError, "three residual"):
            spread(a, b[:1])


if __name__ == "__main__":
    unittest.main()
