"""Host-only tests of the campaign CLI; no engine import, inference, or GPU."""
import contextlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "muse_glimmer" / "reference"))

import muse_quality_campaign as c
from capture_dense_reference import write_capture
from dense_quality_gate import SEMANTICS, VOCAB, read_json, sha, write_json

SUITE = ROOT / "tests" / "models" / "muse_glimmer" / "fixtures" / "muse_quality_holdout_v1.json"


class QualityCampaignTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        d = self.d = Path(temp.name)
        self.device = "NVIDIA GeForce RTX 5090"
        self.rev = "1" * 40
        self.exporter = d / "score exporter.exe"
        self.exporter.write_bytes(b"not executable; host tests must never launch it")
        self.artifact = d / "target.infernix"
        self.aid = bytes.fromhex("1234567890abcdef1234567890abcdef")
        self.artifact.write_bytes(struct.pack("<8sQ16s", b"NINFER\x00\x03", 2, self.aid) + b"{}")
        self.report = d / "conversion.json"
        nvfp4 = c.source_pin("nvfp4")
        source = {n: {"size": x["bytes"], "sha256": x["sha256"]} for n, x in nvfp4["files"].items()}
        skipped = "model-00005-of-00005.safetensors"
        self.conversion = {"artifact_id": self.aid.hex(), "output": str(self.artifact), "components": {"text": {}},
                           "provenance": {"converter": "infernix-v3", "recipe": "muse_glimmer_1_5_nvfp4",
                           "sources": {"base": {"repository": nvfp4["repo"], "revision": nvfp4["revision"],
                           "files": source, "excluded_unverified_shards": {
                               skipped: {**source.pop(skipped), "reason": "vision-only"}}}}}}
        write_json(self.report, self.conversion)
        self.route = d / "native-route.json"
        write_json(self.route, {"projection_signature": "muse.nvfp4.text." + c.SIGNATURES["block-mlp"],
                                "cuda_device": self.device, "architecture": SEMANTICS["architecture"],
                                "score_stage": "post_softcap_logits"})
        execution = {"compute_capability": [12, 0], "engine_version": "test", "torch_version": "test",
                     "cuda_runtime": "test", "device": self.device}
        placement = c.explicit_placement(20, 24 << 30, 40 << 30, 32 << 30, 48 << 30)
        self.executions = {
            "gold": {**execution, "attention_implementation": "eager", "text_parameter_dtype": "bfloat16",
                     "text_parameters": 627, "text_resident_weight_bytes": placement.resident_bytes,
                     "cpu_storage_weight_bytes": placement.cpu_bytes,
                     "device_map": {k: str(v) for k, v in placement.device_map.items()}},
            "external": {**execution, "prefix_cache": False, "max_model_len": 4096,
                         "max_num_batched_tokens": 2400,
                         "vllm_mlp_kernels": {f"model.layers.{i}.mlp.{p}": "CutlassNvFp4LinearKernel"
                             for i in range(52) for p in ("gate_up_proj", "down_proj")}},
        }
        self.campaign = d / "quality"
        self.roles = {}
        for role in c.REFERENCES:
            model, checkout = d / (role + " snapshot with space"), d / (role + " checkout")
            model.mkdir()
            checkout.mkdir()
            receipt, smoke, proof = (d / (role + k + ".json") for k in ("-weights", "-smoke", "-proof"))
            precision = c.ENGINE[role][2]
            pin = c.source_pin(precision)
            write_json(receipt, {"schema": c.ARTIFACT, "snapshot": pin, "model": str(model.resolve()),
                                 "stats": {n: {"bytes": v["bytes"]} for n, v in pin["files"].items()}})
            p = c.profile(role, 2400, .9, 20, 24, 40)
            provenance = c.prov(role, pin, sha(receipt), p)
            write_capture(smoke, None, {}, role, provenance,
                          lambda ids, pos: np.zeros((1, VOCAB), dtype="<f4"),
                          smoke=True, execution=self.executions[role])
            self.roles[role] = {k: str(v) for k, v in dict(model=model, checkout=checkout, receipt=receipt,
                                                         smoke=smoke, proof=proof).items()}
        guard = patch.object(c, "git_clean", return_value=None)
        guard.start()
        self.addCleanup(guard.stop)
        guard = patch.object(c, "check_snapshot", side_effect=lambda m, r, p: (c.source_pin(p), sha(r)))
        guard.start()
        self.addCleanup(guard.stop)
        for role in c.REFERENCES:
            values = self.roles[role]
            rc, out, err = self.cli("prove-reference", "--role", role, *sum(
                (["--" + field, values[field]] for field in ("model", "receipt", "checkout", "smoke")), []),
                "--out", values["proof"])
            self.assertEqual(rc, 0, err)

    def cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            rc = c.main([str(a) for a in args])
        return rc, json.loads(stdout.getvalue() or "{}"), stderr.getvalue()

    def freeze(self, **changes):
        spec = {"campaign": self.campaign, "suite": SUITE, "exporter": self.exporter, "artifact": self.artifact,
                "conversion": self.report, "native-route-receipt": self.route,
                "expect-exporter-sha256": sha(self.exporter), "source-revision": self.rev,
                "variant": "block-mlp", "cuda-device": self.device}
        spec.update({f"{r}-{name}": self.roles[r][name] for r in c.REFERENCES for name in ("proof", "receipt")})
        spec.update(changes)
        return self.cli("freeze", *sum((["--" + k, v] for k, v in spec.items()), []))

    def bound(self, action, seal, *args):
        return self.cli(action, "--campaign", self.campaign,
                        "--plan-sha256", seal["plan_sha256"], "--campaign-sha256", seal["campaign_sha256"], *args)

    def test_complete_freeze_and_per_lease_commands(self):
        rc, seal, err = self.freeze()
        self.assertEqual(rc, 0, err)
        self.assertEqual((seal["cases"], seal["rows"]), (12, 224))
        plan = read_json(self.campaign / "plan.json")
        self.assertEqual(len(plan["cases"]), 12)
        self.assertEqual(plan["native_build"]["artifact_container_id"], self.aid.hex())
        for role, flag in (("external", "--vllm-max-batched-tokens"), ("gold", "--hf-text-resident-layers")):
            rc, lease, err = self.bound("next", seal, "--role", role, "--case", "coast-record", "--max-cases", 1)
            self.assertEqual(rc, 0, err)
            self.assertEqual(lease["cases"], ["coast-record"])
            self.assertEqual(lease["env"]["TRANSFORMERS_OFFLINE"], "1")
            self.assertIn(flag, lease["argv"])
            self.assertIn(str(Path(self.roles[role]["model"]).resolve()), lease["argv"])
            self.assertFalse((self.campaign / (role + "-shards")).exists())
        rc, lease, err = self.bound("next", seal, "--role", "candidate", "--native-run", "native-02")
        self.assertEqual(rc, 0, err)
        self.assertEqual(len(lease["cases"]), 12)
        self.assertIn(str(self.exporter.resolve()), lease["argv"])
        self.assertNotIn("WSL", str(lease["argv"]))
        self.assertFalse((self.campaign / "native-02").exists())

    def test_no_freeze_if_native_build_or_conversion_is_wrong(self):
        rc, _, err = self.freeze(**{"expect-exporter-sha256": "0" * 64})
        self.assertEqual(rc, 1)
        self.assertIn("executable digest", err)
        self.assertFalse(self.campaign.exists())
        self.conversion["artifact_id"] = "f" * 32
        self.report.unlink()
        write_json(self.report, self.conversion)
        rc, _, err = self.freeze()
        self.assertEqual(rc, 1)
        self.assertIn("does not bind", err)
        self.assertFalse(self.campaign.exists())

    def test_wrong_reference_receipt_or_cold_policy_not_interchangeable(self):
        rc, _, err = self.freeze(**{"gold-receipt": self.roles["external"]["receipt"]})
        self.assertEqual(rc, 1)
        self.assertIn("wrong snapshot", err)
        args = self.roles["external"]
        rc, _, err = self.cli("prove-reference", "--role", "external",
                              *sum((["--" + field, args[field]] for field in ("model", "receipt", "checkout", "smoke")), []),
                              "--batch-tokens", 4096, "--out", self.d / "wrong.json")
        self.assertEqual(rc, 1)
        self.assertIn("smoke does not prove", err)

    def test_preflight_hash_change_retry_and_missing_finalization(self):
        rc, seal, err = self.freeze()
        self.assertEqual(rc, 0, err)
        rc, status, err = self.bound("status", seal)
        self.assertEqual(rc, 0, err)
        self.assertEqual(len(status["gold"]["pending"]), 12)
        rc, _, err = self.bound("finish", seal, "--candidate", self.campaign / "native-01" / "candidate.json")
        self.assertEqual(rc, 1)
        self.assertIn("pending cases", err)
        self.assertFalse((self.campaign / "result").exists())
        (self.campaign / "native-01").mkdir()
        rc, _, err = self.bound("next", seal, "--role", "candidate")
        self.assertEqual(rc, 1)
        self.assertIn("new native-* directory", err)
        self.exporter.write_bytes(b"substituted binary")
        rc, _, err = self.bound("next", seal, "--role", "candidate", "--native-run", "native-02")
        self.assertEqual(rc, 1)
        self.assertIn("pinned file", err)
        proof = self.campaign / "gold-proof.json"
        proof.write_bytes(proof.read_bytes() + b" ")
        rc, _, err = self.bound("status", seal)
        self.assertEqual(rc, 1)
        self.assertIn("proof changed", err)

    def test_committed_runtime_match_and_skip(self):
        rc, seal, err = self.freeze()
        self.assertEqual(rc, 0, err)
        state = {**self.executions["external"], "gpu_memory_utilization": .90}
        with patch.object(c.Shards, "inspect", return_value=(["coast-record"], state)):
            rc, payload, err = self.bound("next", seal, "--role", "external", "--case", "coast-record")
            self.assertEqual(rc, 0, err)
            self.assertIsNone(payload["argv"])
        state["torch_version"] = "changed"
        with patch.object(c.Shards, "inspect", return_value=(["coast-record"], state)):
            rc, _, err = self.bound("next", seal, "--role", "external")
            self.assertEqual(rc, 1)
            self.assertIn("not the qualified smoke runtime", err)

    def test_offline_result_publishes_only_after_both_roles_and_candidate(self):
        rc, seal, err = self.freeze()
        self.assertEqual(rc, 0, err)
        selected = self.campaign / "native-01" / "candidate.json"
        payload = {"status": "not-qualified", "quality_pass": False}
        def assembled(_shards, sidecar):
            sidecar.write_text("{}")
        with patch.object(c, "progress", side_effect=lambda shards, _: list(shards.names)), \
             patch.object(c, "check_candidate", return_value=selected) as candidate, \
             patch.object(c.Shards, "assemble", autospec=True, side_effect=assembled), \
             patch.object(c, "evaluate", return_value=payload) as evaluate:
            rc, result, err = self.bound("finish", seal, "--candidate", selected)
            self.assertEqual(rc, 2, err)
            self.assertFalse(result["quality_pass"])
            self.assertEqual(read_json(self.campaign / "result" / "quality.json"), payload)
            candidate.assert_called_once()
            called = evaluate.call_args.args[2]
            self.assertEqual(set(called), {"gold", "external", "candidate"})
            self.assertEqual(called["candidate"], selected)
            rc, _, err = self.bound("finish", seal, "--candidate", selected)
            self.assertEqual(rc, 1)
            self.assertIn("replace the final result", err)

    def test_full_size_smoke_still_rejects_nan(self):
        file = Path(self.roles["gold"]["smoke"])
        m = read_json(file)
        binary = file.with_name(m["logits_file"])
        with binary.open("r+b") as stream:
            stream.write(struct.pack("<f", float("nan")))
        m["logits_sha256"] = sha(binary)
        file.unlink()
        write_json(file, m)
        with self.assertRaisesRegex(ValueError, "NaN"):
            c.audit_smoke(file, "gold", m["provenance"], c.profile("gold", 2400, .9, 20, 24, 40))


if __name__ == "__main__":
    unittest.main()
