"""Fast CPU tests for dense Muse reference transport; no external engines."""
import importlib
import pathlib
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "muse_glimmer" / "reference"))
capture = importlib.import_module("capture_dense_reference")


class DenseReferenceTest(unittest.TestCase):
    def test_sorted_raw_order_is_not_token_order(self):
        scores = [(2, SimpleNamespace(logprob=0.375)), (0, -0.9), (1, 0.125)]
        got = capture.reconstruct(scores, vocab=3)
        self.assertEqual(got.tobytes(), np.asarray([-.9, .125, .375], dtype="<f4").tobytes())

    def test_refuse_sparse_duplicate_masked_and_uncapped(self):
        for bad in ({0: .1}, [(0, .1), (1, .2), (1, .3)], {0: np.inf, 1: .1},
                    {0: -.1, 1: 22}, {False: -.2, 1: .2}, {0: -.2, 2: .2}):
            with self.subTest(bad=bad), self.assertRaises(capture.ContractError):
                capture.reconstruct(bad, vocab=2)

    def test_vllm_uses_exact_prefix_per_teacher(self):
        ids = [200000, 900, 212, 301, 88]
        seen = []
        params = object()

        class Engine:
            def generate(self, prompts, input_params, use_tqdm):
                assert input_params is params and use_tqdm is False
                seen.append(list(prompts[0]["prompt_token_ids"]))
                return [SimpleNamespace(prompt_token_ids=seen[-1], outputs=[
                    SimpleNamespace(token_ids=[17], logprobs=[{0: -.3, 1: .4}])])]

        original = capture.reconstruct
        with mock.patch.object(capture, "reconstruct", lambda value: original(value, vocab=2)):
            rows = list(capture.vllm_rows(Engine(), params, ids, [1, 3, 4]))
        self.assertEqual(seen, [ids[:1], ids[:3], ids[:4]])
        self.assertEqual(len(rows), 3)
        np.testing.assert_array_equal(rows[0], np.asarray([-.3, .4], dtype="<f4"))

    def test_wrong_ids_rejected_before_transport(self):
        class Engine:
            def generate(self, *a, **kw):
                return [SimpleNamespace(prompt_token_ids=[0])]
        with self.assertRaisesRegex(capture.ContractError, "did not run the frozen exact prefix"):
            list(capture.vllm_rows(Engine(), None, [200000, 1], [1]))

    def test_smoke_export_binary_and_cannot_be_quality_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "external-smoke.json"

            def good(ids, positions):
                self.assertEqual(len(ids), 13)
                self.assertEqual(positions, [12])
                yield np.arange(capture.VOCAB, dtype=np.float32) / 100000

            capture.write_capture(p, "", {}, "external", {}, good, smoke=True)
            sidecar = capture.read_json(p)
            self.assertEqual(sidecar["schema"], capture.SMOKE_SCHEMA)
            self.assertNotIn("plan_sha256", sidecar)
            self.assertEqual(p.with_suffix(".f32").stat().st_size, capture.VOCAB * 4)
            self.assertEqual(sidecar["logits_sha256"], capture.sha(p.with_suffix(".f32")))
            with self.assertRaisesRegex(capture.ContractError, "capture must be"):
                capture.write_capture(p, "", {}, "external", {}, good, smoke=True)

    def test_failed_export_is_not_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "failed.json"
            with self.assertRaisesRegex(capture.ContractError, "not full"):
                capture.write_capture(p, "", {}, "external", {}, lambda i, t: iter([[.1]]), smoke=True)
            self.assertFalse(p.exists())
            self.assertFalse(p.with_suffix(".f32").exists())

    def test_weight_receipt_recognizes_pin_and_changed_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            model = base / "model"
            model.mkdir()
            f = model / "model.safetensors"
            f.write_bytes(b"placeholder")
            metadata = model / "config.json"
            metadata.write_text("{}")
            pin = {"repo": "official", "revision": "a" * 40,
                   "files": {p.name: {"bytes": p.stat().st_size, "sha256": capture.sha(p)}
                             for p in (f, metadata)}}
            receipt = base / "receipt.json"
            with mock.patch.object(capture, "source_pin", return_value=pin):
                capture.verify_source(model, "nvfp4", receipt)
                got, digest = capture.check_snapshot(model, receipt, "nvfp4")
                self.assertEqual(got, pin)
                self.assertEqual(digest, capture.sha(receipt))
                f.write_bytes(b"replacement")
                with self.assertRaisesRegex(capture.ContractError, "source changed"):
                    capture.check_snapshot(model, receipt, "nvfp4")

    def test_runtime_kernel_audit_rejects_silent_mlp_fallback(self):
        selected = {f"model.layers.{i}.mlp.{projection}": "FlashInferCutlassNvFp4LinearKernel"
                    for i in range(52) for projection in ("gate_up_proj", "down_proj")}
        capture.check_mlp_kernels(selected)
        with self.assertRaisesRegex(capture.ContractError, "weight-only or emulation"):
            capture.check_mlp_kernels(selected, exact_backend="CutlassNvFp4LinearKernel")
        explicit = dict.fromkeys(selected, "CutlassNvFp4LinearKernel")
        capture.check_mlp_kernels(explicit, exact_backend="CutlassNvFp4LinearKernel")
        selected["model.layers.27.mlp.down_proj"] = "MarlinNvFp4LinearKernel"
        with self.assertRaisesRegex(capture.ContractError, "weight-only or emulation"):
            capture.check_mlp_kernels(selected)
        del selected["model.layers.27.mlp.down_proj"]
        with self.assertRaisesRegex(capture.ContractError, "complete official W4A4"):
            capture.check_mlp_kernels(selected)

    def test_prefix_cache_freezes_a_distinct_route(self):
        pin = capture.source_pin("nvfp4")
        cold = capture.observable_provenance("external", pin, "e" * 64)
        warm = capture.observable_provenance("external", pin, "e" * 64, prefix_cache=True)
        self.assertNotEqual(cold["route"], warm["route"])
        self.assertEqual(cold["weights_manifest_sha256"], warm["weights_manifest_sha256"])

    def test_production_pin_text_and_full_sizes(self):
        expected = {"nvfp4": (5, 17401429896), "bf16": (12, 59553432752)}
        for precision, (count, size) in expected.items():
            pin = capture.source_pin(precision)
            self.assertEqual(pin["files"]["tokenizer.json"]["sha256"], capture.SEMANTICS["tokenizer_sha256"])
            self.assertEqual(len(capture.pinned_weight_files(pin)), count)
            self.assertEqual(sum(pin["files"][n]["bytes"] for n in capture.pinned_weight_files(pin)), size)


if __name__ == "__main__":
    unittest.main()
