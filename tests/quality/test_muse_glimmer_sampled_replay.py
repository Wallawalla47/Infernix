"""Seeded target-only vs speculative transaction equivalence on frozen toy rows."""
import unittest

from tools.muse_glimmer.reference import sampled_replay as r


class SampledReplayTests(unittest.TestCase):
    def test_stable_counter_words_and_distinct_domains(self):
        # Values generated independently with fixed wraparound operations in V8.
        self.assertEqual(r.counter_word(123, 2047, 6, 7), 0xeef325586fbb5566)
        self.assertNotEqual(r.counter_word(123, 2047, 6, 7), r.counter_word(123, 2048, 6, 7))
        self.assertNotEqual(r.counter_word(123, 2047, 6, 7), r.counter_word(123, 2047, 2, 7))
        self.assertNotEqual(r.token_noise(123, 2047, 7), r.token_noise(123, 2047, 7, full=True))

    def test_multi_round_assisted_preserves_full_and_filtered_draws(self):
        prompt = tuple(i % 11 for i in range(2048))
        width = 32
        def logits(h):
            k = sum((i + 3) * t for i, t in enumerate(h[-7:])) + 19 * len(h)
            return [(((k + t * 37) * (t + 13)) % 67 - 30) / 17 for t in range(11)]
        def legal(h):
            # An accepted prefix switches the allowed next tokens. The known
            # outer state's mask alone is not valid for the entire draft block.
            return [t for t in range(11) if t != (h[-1] + 1) % 11 and t != (h[-1] + h[-2] + 2) % 11]
        for config in (r.Settings(27, .83), r.Settings(27, .83, 6, .90, .09, .19, .37),
                       r.Settings(104, .61, 0, .87, .05, .11, .41)):
            def propose(h, cap):
                out = []
                # Pull known toy draws to force controlled matches. Then insert
                # a wrong legal proposal in alternating rounds, including a
                # suffix which does not get to alter counts or target draws.
                first = len(h)
                for i in range(min(cap, 4)):
                    prefix = h + tuple(out)
                    v = r.target_draw(logits(prefix), config, len(prefix) - 1,
                                      permitted=legal(prefix), generated=prefix[len(prompt):])
                    if i == 1 and first % 2 == 0:
                        v = next(t for t in legal(prefix) if t != v)
                    out.append(v)
                return out
            plain, _ = r.generate(prompt, width, config, logits, legal_for=legal)
            drafted, ledger = r.generate(prompt, width, config, logits, proposal_for=propose, legal_for=legal)
            self.assertEqual(plain, drafted)
            self.assertTrue(any(a.matched > 0 for a in ledger))
            self.assertTrue(any(a.matched < len(a.drafted) for a in ledger))
            self.assertEqual(tuple(x for a in ledger for x in a.query_counters), tuple(range(2047, 2047 + width)))
            self.assertEqual(tuple(x for a in ledger for x in a.retained_inputs), (prompt[-1], *plain[:-1]))
            mutant, _ = r.generate(prompt, width, config, logits, proposal_for=propose,
                                   legal_for=legal, mutate_offset=True)
            self.assertNotEqual(mutant, plain, "one extra counter step must be detected")

    def test_filter_normalizer_includes_removed_tail_mass(self):
        # min-p removes the low
        # candidate but must not renormalize before testing the top-p threshold.
        logits = {0: 0., 1: -.2, 2: -1.5}
        c = r.Settings(1, 1., top_k=3, top_p=.535, min_p=.4)
        self.assertEqual(r.exact_support(logits, c), (0, 1))


if __name__ == "__main__":
    unittest.main()
