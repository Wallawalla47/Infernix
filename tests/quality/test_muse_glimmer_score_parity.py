"""CPU-only target scoring capture/replay; all miniature logits are synthetic."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from tools.muse_glimmer.reference import score_parity as s


class ScoringParityTests(unittest.TestCase):
    def setUp(self):
        self.case = {"token_ids": [0, 1, 2] * 684, "query_positions": [2047, 2048, 2049],
                     "top_k": 2, "candidates": [1, 2, 3]}
        self.meta = {"producer": "synthetic-control"}
        self.raw = np.array([[20, 14, -16, -3, -9], [16, 4, -10, 12, -9],
                             [8, 4, -6, 12, 8]], dtype=np.float32)

    def test_route_differences_are_measured_not_hidden(self):
        t = s.dense_trace(self.case, self.raw, metadata=self.meta, transform="vllm-bf16")
        u = s.dense_trace(self.case, self.raw, metadata=self.meta, transform="executorch-fp32")
        report = s.compare(t, u)
        self.assertEqual(report["reference_scope"], "synthetic-only")
        self.assertEqual(report["top1_agreement"], 1)
        self.assertGreater(report["candidate_plus_teacher_max_abs"], .001)
        self.assertFalse(report["runner_claims_verified_by_comparator"])
        self.assertEqual([r["query_position"] for r in report["rows"]], [2047, 2048, 2049])
        self.assertEqual(report["rows"][0]["teacher_id"], self.case["token_ids"][2048])

    def test_demands_same_query_teacher_case(self):
        t = s.dense_trace(self.case, self.raw, metadata=self.meta)
        edited = copy.deepcopy(t)
        edited["rows"][1]["teacher_id"] = 4
        with self.assertRaisesRegex(ValueError, "misaligned"):
            s.compare(t, edited)
        edited = copy.deepcopy(t)
        edited["case"]["token_ids"][2048] = 4
        with self.assertRaises(ValueError):
            s.compare(t, edited)
        bad = {**self.case, "query_positions": [len(self.case["token_ids"]) - 1]}
        with self.assertRaisesRegex(ValueError, "query position"):
            s.normalize_case(bad, 5)

    def test_vllm_adapter_uses_query_plus_one_and_exact_candidate_rows(self):
        a = {"token_ids": [200000, 20, 33, 42], "query_positions": [0, 2],
             "top_k": 2, "candidates": [777]}
        def ranked(rank, lp):
            return SimpleNamespace(logprob=lp, rank=rank)
        r = SimpleNamespace(prompt_token_ids=a["token_ids"], prompt_logprobs=[
            None, {20: ranked(3, -5), 3: ranked(1, -1), 1: ranked(2, -2)},
            {33: ranked(1, -.5), 4: ranked(2, -2)},
            {42: ranked(3, -6), 5: ranked(2, -2), 2: ranked(1, -.9)}],
            prompt_token_id_logprobs=np.array([[-3.14], [-99], [-2.34]]))
        meta = {"producer": "vllm-upstream", "runner_revision": s.VLLM, "capture_contract": s.VLLM_CAPTURE, "checkpoint": {
            "repository": s.SOURCE_REPO, "revision": s.SOURCE_REVISION,
            "config_sha256": s.NVFP4_CONFIG_SHA, "index_sha256": s.NVFP4_INDEX_SHA,
            "shard_identity": "sha256-verified"}}
        report = s._vllm_result(a, r, meta)
        self.assertEqual(report["rows"][0]["top_ids"], [3, 1])
        self.assertEqual(report["rows"][1]["top_ids"], [2, 5])
        self.assertEqual(dict(report["rows"][1]["scores"])[777], -2.34)
        self.assertEqual(dict(report["rows"][1]["scores"])[42], -6)
        self.assertEqual(s.compare(report, report)["reference_scope"], "independent-vllm-checkpoint-declared")
        mutated = copy.deepcopy(report)
        mutated["metadata"]["runner_revision"] = "main"
        with self.assertRaisesRegex(ValueError, "pinned"):
            s.compare(mutated, report)

    def test_cli_replays_binary_and_reports_threshold_failure(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "case.json").write_text(json.dumps(self.case), encoding="utf8")
            self.raw.astype("<f4").tofile(p / "raw.f32")
            for name, transform in (("a", "vllm-bf16"), ("b", "executorch-fp32")):
                self.assertEqual(s.main(["capture-dense", str(p / "case.json"), str(p / "raw.f32"),
                                        "--out", str(p / (name + ".json")), "--vocab", "5",
                                        "--producer", "synthetic-control", "--transform", transform]), 0)
            self.assertEqual(s.main(["compare", str(p / "a.json"), str(p / "b.json"),
                                    "--out", str(p / "r.json"), "--max-candidate-logprob-delta", "0"]), 2)
            self.assertFalse(s._read(p / "r.json")["requested_thresholds_pass"])

    def test_rejects_noisy_raw_fp32_and_nearest_argmax_differences(self):
        noisy = self.raw.copy()
        noisy[0, 0] += .001
        with self.assertRaisesRegex(ValueError, "representable BF16"):
            s.dense_trace(self.case, noisy, metadata=self.meta, transform="vllm-bf16")
        t = s.dense_trace(self.case, self.raw, metadata=self.meta)
        noisy[2, 1] += 100
        r = s.compare(t, s.dense_trace(self.case, noisy, metadata=self.meta))
        self.assertEqual(r["top1_agreement"], 2 / 3)
        self.assertEqual(r["rows"][2]["top1_candidate"], 1)


if __name__ == "__main__":
    unittest.main()
