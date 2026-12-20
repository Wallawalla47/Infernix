"""Private Muse native capture packaging tests; never launch the GPU runner."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.muse_glimmer.reference import capture_native_media as capture
from tools.muse_glimmer.reference import media_qualification as contract


class NativeCaptureContractTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "work"
        self.out = self.root / "output"
        self.work.mkdir()
        self.out.mkdir()
        self.artifacts = tuple(self.root / name for name in ("run.exe", "target.infernix", "vision.infernix"))
        for path in self.artifacts:
            path.write_bytes(path.name.encode("ascii"))
        pins = self.root / "roles.json"
        native = {key: contract.file_sha(path) for path, key in zip(self.artifacts, capture.FILE_KEYS)}
        native["git_revision"] = "3"*40
        contract.write_json(pins, {"native": native, "external": {"runner_sha256": "7"*64,
                                                                 "weights_receipt_sha256": "8"*64,
                                                                 "native_wheel_receipt_sha256": "9"*64}})
        self.plan_path = self.root / "plan.json"
        self.plan_sha = contract.freeze(pins, contract.FIXTURES / "codec", self.plan_path)
        self.plan = contract.read_plan(self.plan_path, self.plan_sha)

    def raw(self, edit=None, data_edit=None):
        rows = deepcopy(contract.planned_rows(self.plan))
        for row in rows:
            row["processed_patch_f32le_sha256"] = ["1"*64 if m["kind"] == "image" else "2"*64 for m in row["media"]]
        raw = bytes(len(rows) * contract.VOCAB * 4)
        if data_edit:
            raw = data_edit(raw)
        envelope = {"schema": capture.OBSERVATION_SCHEMA, "plan_sha256": self.plan_sha,
                    "rows": rows, "logits_sha256": contract.digest(raw)}
        if edit:
            edit(envelope)
        contract.write_json(self.work / "observations.json", envelope)
        (self.work / "raw.f32").write_bytes(raw)

    def package(self):
        return capture.package_observation(self.work, self.out, self.plan_sha, self.plan)

    def test_native_transport_to_existing_receipt_contract(self):
        self.raw()
        final = self.package()
        rows = contract.planned_rows(self.plan)
        words, _, checked = contract.check_capture(final, "native", self.plan_sha, self.plan, rows)
        self.assertEqual(words.stat().st_size, 6*202048*4)
        self.assertEqual(contract.file_sha(words), checked["logits_sha256"])
        self.assertEqual([r["case"] for r in checked["rows"]], ["image", "image", "video", "video", "mixed", "mixed"])

    def test_geometry_or_labels_cannot_be_replaced_by_plan(self):
        self.raw(lambda env: env["rows"][2]["media"][0]["selected_frame_ordinals"].__setitem__(2, 37))
        with self.assertRaisesRegex(contract.ContractError, "observed media"):
            self.package()
        self.assertEqual(list(self.out.iterdir()), [])

    def test_wrong_plan_run_binding_stops_before_publication(self):
        self.raw(lambda env: env.__setitem__("plan_sha256", "0"*64))
        with self.assertRaisesRegex(contract.ContractError, "run/plan binding"):
            self.package()
        self.assertEqual(list(self.out.iterdir()), [])

    def test_partial_native_bytes_are_not_a_capture(self):
        self.raw(data_edit=lambda raw: raw[:-4])
        with self.assertRaisesRegex(contract.ContractError, "incomplete"):
            self.package()
        self.assertEqual(list(self.out.iterdir()), [])

    def test_prehash_refuses_substitution_and_never_launches(self):
        # Correct preflight does not launch a process or create the output folder.
        out = self.root / "not-yet-created"
        args = (self.root, self.plan_path, self.plan_sha, *self.artifacts, out, 120)
        with patch.object(capture, "verify_checkout") as verify, \
                patch.object(capture.subprocess, "run", side_effect=AssertionError("GPU process forbidden")):
            self.assertIsNone(capture.capture(*args, run=False))
            verify.assert_called_once_with(self.root.resolve(strict=True), "3"*40)
            self.assertFalse(out.exists())
            self.artifacts[2].write_bytes(b"substituted vision")
            with self.assertRaisesRegex(contract.ContractError, "vision_artifact_sha256"):
                capture.capture(*args, run=False)

    def test_capture_requires_separate_explicit_permission(self):
        with patch.dict(capture.os.environ, {capture.PERMIT_ENV: "0"}):
            with self.assertRaisesRegex(contract.ContractError, "under the GPU lease"):
                capture.capture(self.root, self.plan_path, self.plan_sha, *self.artifacts, self.out, 120, run=True)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_native_checkout_identity_is_checked(self):
        with patch.object(capture.subprocess, "check_output", side_effect=["3"*40, " M private_runner.cpp"]):
            with self.assertRaisesRegex(contract.ContractError, "checkout must be clean"):
                capture.verify_checkout(self.root, "3"*40)


if __name__ == "__main__":
    unittest.main()
