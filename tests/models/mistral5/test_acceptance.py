"""Conditional acceptance must count the correction, but never the bonus or an unpublished tail."""
import copy
import unittest

import numpy as np

from tools.bench.mistral5_acceptance import pair_rounds, totals
from tools.bench.mistral5_drafting import sampled_comparison
from tools.expert_cache_replay.host_tier import PREFILL, DECODE, VERIFY, Round, Trace


def trace_fixture():
    trace = Trace(dict(version=3, layers=28, experts=512, top_k=10, frames=4096, lanes=1, max_width=4,
                       mtp_draft_tokens=3, ngram_draft_tokens=0, prefill_chunk=512))

    def add(kind, width, live, pos=0):
        trace.rounds.append(Round(kind, 1, width, width, 0, pos, np.array([0]),
                                  np.arange(width) < live, np.empty(0), 4096))

    add(PREFILL, 16, 16)
    add(VERIFY, 3, 2)
    add(PREFILL, 16, 16)
    add(VERIFY, 4, 3)
    add(PREFILL, 512, 512)
    add(PREFILL, 10, 10, 512)
    add(VERIFY, 4, 4)  # all three matched, one bonus
    add(VERIFY, 4, 2)  # one match, one correction
    add(VERIFY, 3, 1)  # stopped after first match
    add(PREFILL, 73, 73)
    add(VERIFY, 4, 1)  # immediate correction
    add(VERIFY, 2, 2)  # short round at the limit, match plus bonus
    add(DECODE, 1, 1)

    def request(length, offers, matched, counts):
        return dict(phase="test", name="example", ids=list(range(10)), drafted=offers, accepted=sum(matched),
                    timings=dict(prompt_n=length),
                    verification=dict(rounds=sum(counts), accepted_per_position=matched, rounds_by_draft_length=counts,
                                      ngram_rounds=0, tree_rounds=0))

    return trace, [request(522, 8, [3, 1, 1], [0, 1, 2]), request(73, 4, [1, 0, 0], [1, 0, 1])]


class AcceptanceTest(unittest.TestCase):
    def test_different_output_lengths(self):
        def row(tokens, ms):
            return dict(name="example", phase="first", timings=dict(predicted_ms=ms, prompt_n=42),
                        prefill=.5, wall=.5 + ms / 1000, ttft=.51, ids=list(range(tokens)),
                        finish="length" if tokens == 8 else "stop", accepted=2, drafted=4)

        a, b = [row(8, 70), row(6, 30)], [row(4, 45), row(6, 25)]
        report = sampled_comparison(a, b)
        self.assertEqual(report["changed"], 1)
        self.assertEqual(report["changed_finish"], 1)
        self.assertEqual(report["control"]["decode_tps"], 120)
        self.assertAlmostEqual(report["sampled"]["decode_tps"], 8000 / 70)
        self.assertEqual(report["cost_ratios"]["decode_ms_per_token"]["faster"], 1)
        self.assertEqual(report["cost_ratios"]["wall_s"]["faster"], 2)
        b[0]["timings"]["prompt_n"] += 1
        with self.assertRaisesRegex(ValueError, "different prompts"):
            sampled_comparison(a, b)

    def test_reached(self):
        trace, rows = trace_fixture()
        requests = list(pair_rounds(trace, rows, 4096, 3))
        self.assertEqual([r["reached"] for r in requests], [[3, 2, 1], [2, 0, 0]])
        self.assertIsNone(totals(requests[1:], 3)["positions"][1]["acceptance"])
        all_rows = totals(requests, 3)
        self.assertEqual(all_rows["positions"][1], dict(position=2, reached=2, matched=1, reach_rate=.4, acceptance=.5))
        self.assertEqual(all_rows["accepted_per_round"], 1.2)
        self.assertEqual(all_rows["emitted_per_round"], 2.0)

    def test_inconsistent_arms(self):
        reference, records = trace_fixture()
        for damage in ("depth", "pool", "round", "hole", "truncated", "overcount", "ngram", "offers", "live",
                       "missing warmup", "extra warmup", "wrong length", "gap"):
            with self.subTest(damage=damage), self.assertRaises(ValueError):
                trace, rows = copy.deepcopy((reference, records))
                if damage == "depth":
                    trace.header["mtp_draft_tokens"] = 2
                elif damage == "pool":
                    trace.header["frames"] -= 1
                elif damage == "round":
                    trace.rounds[6].frames -= 1
                elif damage == "hole":
                    trace.rounds[7].live[:] = [1, 0, 1, 0]
                elif damage == "missing warmup":
                    del trace.rounds[:2]
                elif damage == "extra warmup":
                    trace.rounds[:0] = trace.rounds[:2]
                elif damage == "wrong length":
                    rows[1]["timings"]["prompt_n"] -= 1
                elif damage == "gap":
                    trace.rounds[5].position -= 1
                elif damage == "truncated":
                    rows.pop()
                elif damage == "overcount":
                    rows[0]["verification"]["accepted_per_position"] = [1, 3, 1]
                elif damage == "ngram":
                    rows[1]["verification"]["ngram_rounds"] = 1
                elif damage == "offers":
                    rows[1]["drafted"] += 1
                else:
                    trace.rounds[6].live[:] = False
                list(pair_rounds(trace, rows, 4096, 3))


if __name__ == "__main__":
    unittest.main()
