"""Tiny CPU-only R1 fixtures. Run from the repository root with unittest."""

from types import SimpleNamespace
import unittest

import numpy as np

from tools.mistral5.reference.capture_checks import NativeWideReads, check_captures


class TestCaptureChecks(unittest.TestCase):
    def setUp(self):
        self.params = dict(prompt=3, generated=2, layers=2, dim=2, streams=2, vocab=4)
        hidden = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
        logits = np.eye(4, dtype=np.float32) * 4

        def extended():
            return {"blocks": [(0, hidden.copy()), (1, -hidden)],
                    "logits": [logits[-1:].copy(), logits[:2].copy(), logits[2:].copy()]}

        self.first = {"blocks": [(0, hidden[:3]), (1, -hidden[:3]), (0, hidden[3:]), (1, -hidden[3:])],
                      "logits": [logits[2:3].copy(), logits[3:].copy()]}
        self.second = extended()
        self.repeat = extended()

    def report(self):
        return check_captures(self.first, self.second, self.repeat, **self.params)

    def test_alignment(self):
        self.first["blocks"][-1][1][0, 2:] *= 1.5
        self.first["logits"][0][0, 0] = 5
        self.repeat["logits"][1][1, 2] += 2
        result = self.report()
        decode = result["decode_vs_prefill"]
        self.assertEqual(decode["blocks"][1][0]["max_rel_l2"], 0)
        self.assertEqual(decode["blocks"][1][1], {"max_rel_l2": 0.5, "position": 3})
        self.assertEqual(decode["logits"]["top1_matches"], 1)
        self.assertEqual(decode["logits"]["max_kl_position"], 2)
        self.assertGreater(decode["logits"]["max_kl"], 0)
        repeat = result["repeat_vs_prefill"]
        self.assertEqual(repeat["logits"]["max_abs_position"], 1)
        self.assertEqual(repeat["logits"]["rows"], 4)
        self.assertEqual(repeat["sample"]["rows"], 1)

    def test_early_eos(self):
        self.first["logits"].pop()
        del self.first["blocks"][2:]
        self.params["generated"] = 1
        self.repeat = None
        self.second["blocks"] = self.first["blocks"]
        self.second["logits"][0] = self.first["logits"][0]
        self.second["logits"][-1] = self.second["logits"][-1][:1]
        self.assertEqual(self.report()["decode_vs_prefill"]["logits"]["max_abs"], 0)

    def test_bad_rows(self):
        for fault in ("missing block", "wrong layer", "missing logit", "missing position",
                      "wrong vocab", "nonfinite sample", "nonfinite block"):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.setUp()
                if fault == "missing block":
                    self.first["blocks"].pop()
                elif fault == "wrong layer":
                    self.repeat["blocks"].reverse()
                elif fault == "missing logit":
                    self.first["logits"].pop()
                elif fault == "missing position":
                    self.second["logits"].pop()
                elif fault == "wrong vocab":
                    self.repeat["logits"][-1] = self.repeat["logits"][-1][:, :3]
                elif fault == "nonfinite sample":
                    self.second["logits"][0][0, 0] = np.inf
                else:
                    self.repeat["blocks"][0][1][2, 1] = np.nan
                self.report()

    def test_local_gate(self):
        envs = SimpleNamespace(VLLM_BATCH_INVARIANT=False, other=object())
        gate = NativeWideReads(envs)
        self.assertTrue(gate.VLLM_BATCH_INVARIANT)
        self.assertEqual(gate.calls, 1)
        self.assertFalse(envs.VLLM_BATCH_INVARIANT)
        self.assertIs(gate.other, envs.other)


if __name__ == "__main__":
    unittest.main()
