"""The shared tokenizer golden corpus always carries its seeded random mixtures (DR-898)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tokenizer_corpus import corpus  # noqa: E402


class TokenizerCorpus(unittest.TestCase):
    def test_random_quota_is_independent_of_the_target_size(self):
        fixed = corpus(size=0, random_cases=0)
        for size in (2200, 2600):
            with self.subTest(size=size):
                texts = corpus(size=size)
                self.assertGreaterEqual(len(texts), size)
                self.assertEqual(texts[: len(fixed)], fixed)
                self.assertGreaterEqual(len(texts) - len(fixed), 400)
                self.assertEqual(len(texts), len(set(texts)))
                self.assertTrue(all(texts))

    def test_deterministic(self):
        self.assertEqual(corpus(["x"], size=2600), corpus(["x"], size=2600))


if __name__ == "__main__":
    unittest.main()
