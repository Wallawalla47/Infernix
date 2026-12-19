"""Tiny CPU-only R1 fixtures. Run from the repository root with unittest."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools.mistral5.reference.capture_checks import NativeWideReads, check_captures
from tools.mistral5.reference.build_slices import write_safetensors
from tools.mistral5.reference.llama_check import block_positions, check_expert, compare_full, compare_rows, step_order, tensors
from tools.mistral5.upstream_check import DIM, FORK, GDP_WIDTHS, compare, compare_gdp, compare_sparse, reference_digest


class TestCaptureChecks(unittest.TestCase):
    def test_comparator(self):
        # In checkpoint order the first 16 codes increase, then 16 decrease.
        src = np.array([list(range(16)) + list(range(15, -1, -1))], dtype=np.uint8)
        adj = src[:, ::2] + 16 * src[:, 1::2]
        scale = np.array([[129]], dtype=np.uint8)
        block = np.array([[[129] + [i + 16 * (15 - i) for i in range(16)]]], dtype=np.uint8)
        check_expert(block, adj, scale)
        for index, what in [(0, "scale"), (1, "code"), (16, "code")]:
            bad = block.copy()
            bad[0, 0, index] ^= 129
            with self.assertRaisesRegex(ValueError, what):
                check_expert(bad, adj, scale)
        order = step_order(np.arange(24 * 3 * 2).reshape(-1, 1))
        for head in range(24):
            for step in range(3):
                self.assertEqual(order[2 * (step * 24 + head) + 1, 0], 6 * head + 2 * step + 1)
        a = np.array([[1., 0.], [2., -3.]])
        b = a.copy()
        b[1, 1] = 4.
        report = compare_rows(a, b, [0, 63])
        self.assertEqual(report["mismatch_positions"], [63])
        self.assertEqual(report["max_kl_position"], 63)
        self.assertEqual(report["max_abs"], 7.)

    def test_dense_shortcut_offsets(self):
        pattern = "M-M*EME"
        self.assertEqual(list(block_positions(pattern)), [(0, "M", "-"), (2, "M", None),
                                                         (3, "*", "E"), (5, "M", "E")])
        names = list(tensors(pattern))
        by_target = {dst: src for src, dst in names}
        self.assertEqual(len(names), len(by_target))
        self.assertEqual(len(names), len(dict(names)))
        self.assertEqual(by_target["blk.0.ffn_up.weight"], "layers.1.ffn.ffn.w1.weight")
        self.assertNotIn("blk.1.ffn_norm.weight", by_target)
        self.assertEqual(by_target["blk.2.indexer.proj.weight"], "layers.3.attention.indexer.weights_proj.weight")
        self.assertEqual(by_target["blk.3.ffn_gate_inp.weight"], "layers.5.gate.weight")
        with self.assertRaisesRegex(ValueError, "mixer"):
            list(block_positions("M-EE"))

    @patch("tools.mistral5.reference.llama_check.VOCAB", 3)
    def test_matched_history(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            seq = dict(id="tiny", domain="chat", positions=[0, 2], tokens=[2, 0, 1, 2])
            np.array(seq["tokens"], dtype="<i4").tofile(d / "ids.i32")
            batch = np.zeros((4, 3), dtype="<f4")
            batch[1, 1] = 12
            batch.tofile(d / "prefill.f32")
            batch[2, 2] = np.log(2)
            batch.tofile(d / "decode.f32")
            exact = np.zeros((3, 3), dtype="<f4")
            exact[0, 1] = 8
            got = compare_full(d, exact, seq, 1)
            self.assertEqual(got["exact_vs_batch"]["mean_kl"], 0.)
            self.assertEqual(got["batch_vs_single"]["mismatch_positions"], [2])
            self.assertAlmostEqual(got["exact_vs_single"]["mean_dnll"], np.log(2 / 3) / 2)
            native = np.zeros((2, 3), dtype="<f4")
            arm = compare_full(d, exact, seq, 1, native=native)
            self.assertEqual(arm["batch_vs_native"]["mean_kl"], 0.)
            self.assertAlmostEqual(arm["single_vs_native"]["mean_dnll"], np.log(1.5) / 2)
            with self.assertRaisesRegex(ValueError, "native rows"):
                compare_full(d, exact, seq, 1, native=native[:1])
            native[1, 0] = np.nan
            with self.assertRaisesRegex(ValueError, "native rows"):
                compare_full(d, exact, seq, 1, native=native)
            with self.assertRaisesRegex(ValueError, "history"):
                compare_full(d, exact, dict(seq, tokens=[2, 0, 0, 2]), 1)
            with self.assertRaisesRegex(ValueError, "positions"):
                compare_full(d, exact, dict(seq, positions=[0, 3]), 1)
            batch[2, 1] = np.nan
            batch.tofile(d / "prefill.f32")
            with self.assertRaisesRegex(ValueError, "invalid llama"):
                compare_full(d, exact, seq, 1)

    def test_sparse_probe(self):
        routes = np.tile(np.arange(10, dtype=np.int32), (3, 1))
        values = np.ones((3, 256), dtype=np.float32)
        values[2, 0] = 2.0 ** -26
        before = np.ones((3, 3 * DIM), dtype=np.float32)
        stage = dict(blocks=[(0, before), (1, before)], values=[values], routes=[routes])
        ref = dict(ids=[1, 2], generated=[3, 4], second=stage, repeat=stage)
        ids = routes[:, ::-1].copy()
        ids[2, 1] = 499
        post = before.copy()
        post[2, DIM:2 * DIM] *= 0.75

        def bits(a):
            return (a.view("<u4") >> 16).astype("<u2")
        result = compare_sparse(ref, ids, bits(values), bits(post))
        self.assertEqual(result["engine_values"]["fp16_changes"], 1)
        self.assertEqual(result["different_values"], 0)
        self.assertEqual(result["exchanges"], [dict(position=2, only_engine=[499], only_fork=[8])])
        self.assertEqual(result["grouped"]["changed"]["maxima"][1], dict(max_rel_l2=0.25, position=2))
        for bad in (0, -1, 512):
            ids[0, 0] = bad
            with self.assertRaises(ValueError):
                compare_sparse(ref, ids, bits(values), bits(post))

    def test_gdp_probe(self):
        prefill = [(k, np.full((2, w), i + 1, dtype=np.float32))
                   for i, (k, w) in enumerate(GDP_WIDTHS.items())]
        words = (np.concatenate([x.ravel() for _, x in prefill]).view("<u4") >> 16).astype("<u2")
        probe = {"second": {"gdp": prefill[::-1]}, "repeat": {"gdp": list(prefill)}}
        self.assertFalse(any(x["different"] for x in compare_gdp(probe, words, 2).values()))
        words[-1] = 0
        changed = compare_gdp(probe, words, 2)["output"]
        self.assertEqual((changed["different"], changed["first_difference"], changed["max_abs"]), (1, 1, 6))
        with self.assertRaises(ValueError):
            compare_gdp(probe, words[:-1], 2)
        words[0] = 0x7f80
        with self.assertRaises(ValueError):
            compare_gdp(probe, words, 2)
        probe["repeat"]["gdp"][-1] = prefill[0]
        with self.assertRaises(ValueError):
            compare_gdp(probe, np.zeros_like(words), 2)

    def test_stripped_reference_digest(self):
        a = ("a", "BF16", [2], b"abcd")
        b = ("b", "U8", [3], b"xyz")
        scale = ("a.qscale_weight", "F32", [1], b"\x00\x00\x80\x3f")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "served"
            full = write_safetensors(path, [a, scale, b])
            stripped = write_safetensors(Path(tmp) / "exact", [a, b])
            for layout, want in (("served", full), ("exact", stripped)):
                with path.open("rb") as stream:
                    self.assertEqual(reference_digest(stream, layout), want)
            write_safetensors(path, [a, scale, (*b[:3], b"xyZ")])
            with path.open("rb") as stream:
                self.assertNotEqual(reference_digest(stream, "exact"), stripped)
            with (Path(tmp) / "exact").open("rb") as stream, self.assertRaises(ValueError):
                reference_digest(stream, "exact")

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

    def test_engine_pair(self):
        prompt, generated = [0, 1, 3], [2, 3]
        # Three 1-wide streams. Decode diverges at the first step, but
        # every distribution after it is still compared by forced history.
        for snapshot in (self.first, self.second, self.repeat):
            snapshot["blocks"] = [(i, h[:, :3]) for i, h in snapshot["blocks"]]
        self.params.update(dim=1, streams=3)
        manifest = {"layout": "served", "vocab": 4, "sha256": "source"}
        ref = dict(ids=prompt, generated=generated, first=self.first, second=self.second, repeat=self.repeat)
        report = dict(slice_manifest=manifest, fork_commit=FORK, blocks=["gdp", "mqa"], generated=generated,
                      prompt_tokens=3, finite=True, comparison=self.report(), kv_cache_dtype="bfloat16",
                      native_wide_reads=False, native_gate_checks=0)
        engine = dict(slice_manifest=manifest, route="served-a16-bf16kv", layers=2, prompt=prompt,
                      generated=generated, free=[3, 2], positions=[0, 2, 3], native_wide_reads=False,
                      decode_equals_scoring=True)
        bits = (np.stack([h for _, h in self.second["blocks"]]).view("<u4") >> 16).astype("<u2")
        bits[1, 3, 2] ^= 1
        logits = np.eye(4, dtype=np.float32)[[0, 2, 3]] * 4
        logits[2, 0] = 5

        def pair(**changes):
            return compare(report, ref, engine | changes, bits, logits, bits, logits[-2:], vocab=4, dim=1)

        result = pair()
        self.assertEqual(result["first_greedy_difference"]["output_index"], 0)
        self.assertEqual(result["logits_vs_prefill"]["max_kl_position"], 3)
        self.assertEqual(result["logits_vs_decode"]["top1_matches"], 1)
        self.assertTrue(result["blocks_vs_prefill"][1][2]["repeat_vs_prefill"]["exceeded"])
        for change in (dict(positions=[0, 1, 3]), dict(prompt=[0, 2, 3]), dict(generated=[1, 3]),
                       dict(native_wide_reads=True), dict(route="default"), dict(slice_manifest={}),
                       dict(route="exact-lossless-bf16kv"),
                       dict(decode_equals_scoring=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                pair(**change)

        self.assertEqual(pair(route="served-reference-bf16experts-bf16kv")["reference"], "R1-SB")
        s8 = "served-reference-bf16experts-fp8blockedkv"
        with self.assertRaises(ValueError):
            pair(route=s8)
        report["kv_cache_dtype"] = "fp8_ds_mla"
        self.assertEqual(pair(route=s8)["reference"], "R1-S8")
        for incompatible in ("served-reference-bf16experts-bf16kv", "served-reference-mxfp8experts-fp8blockedkv",
                             "served-a16-bf16kv"):
            with self.assertRaises(ValueError):
                pair(route=incompatible)
        report["kv_cache_dtype"] = "bfloat16"
        with self.assertRaises(ValueError):
            pair(route="served-reference-mxfp8experts-bf16kv")
        manifest["layout"] = "exact"
        with self.assertRaises(ValueError):
            pair()
        result = pair(route="exact-a16-bf16kv")
        self.assertEqual(result["reference"], "R1-EB")
        self.assertTrue(result["diagnostic_only"])
        self.assertEqual(pair(route="exact-lossless-bf16kv")["reference"], "R1-EB")
        e8 = "exact-reference-bf16experts-fp8blockedkv"
        with self.assertRaises(ValueError):
            pair(route=e8)
        report["kv_cache_dtype"] = "fp8_ds_mla"
        self.assertEqual(pair(route=e8)["reference"], "R1-E8")
        for incompatible in (s8, "exact-lossless-bf16kv", "exact-reference-mxfp8experts-fp8blockedkv"):
            with self.assertRaises(ValueError):
                pair(route=incompatible)
        report["kv_cache_dtype"] = "bfloat16"
        report.update(native_wide_reads=True, native_gate_checks=1, native_wide_norm=True)
        flags = dict(route="exact-lossless-bf16kv", native_wide_reads=True)
        with self.assertRaises(ValueError):
            pair(**flags, native_wide_norm=True)
        report["native_norm_calls"] = 1
        with self.assertRaises(ValueError):
            pair(**flags)
        self.assertEqual(pair(**flags, native_wide_norm=True)["reference"], "R1-EB-native-norm")
        report.update(native_wide_reads=False, native_gate_checks=0)
        with self.assertRaises(ValueError):
            pair(route=flags["route"], native_wide_norm=True)


if __name__ == "__main__":
    unittest.main()
