"""CPU tests for the Muse independent media diagnostic contract (no engine import)."""

from __future__ import annotations

from array import array
import contextlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

from tools.muse_glimmer.reference import media_qualification as m


PINS = {"native": {"git_revision": "a"*40, "runner_sha256": "b"*64,
                   "target_artifact_sha256": "c"*64, "vision_artifact_sha256": "d"*64},
        "external": {"runner_sha256": "9"*64, "weights_receipt_sha256": "e"*64, "native_wheel_receipt_sha256": "f"*64}}


def words(values: array) -> bytes:
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


class MediaDiagnosticTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.dir = Path(self.temporary.name)
        self.role_file = self.dir / "pins.json"
        m.write_json(self.role_file, PINS)
        self.plan_path = self.dir / "plan.json"
        self.plan_sha = m.freeze(self.role_file, m.FIXTURES / "codec", self.plan_path)
        self.plan = m.read_plan(self.plan_path, self.plan_sha)
        self.observations = m.planned_rows(self.plan)

    def capture(self, role, *, row_edit=None, sidecar_edit=None, binary_edit=None):
        path = self.dir / (role + ".json")
        # Deliberately synthetic but full width; place an unequal rank near
        # the vocabulary end so taking only the first k columns cannot pass.
        row = array("f", [0]) * m.VOCAB
        row[m.VOCAB-1 if role == "native" else m.VOCAB-2] = 3
        raw = words(row) * len(self.observations)
        if binary_edit:
            raw = binary_edit(raw)
        rows = json.loads(json.dumps(self.observations))
        for observation in rows:
            observation["processed_patch_f32le_sha256"] = [
                ("a" if item["kind"] == "image" else "b") * 64 for item in observation["media"]
            ]
        if row_edit:
            row_edit(rows)
        receipt = {"schema": m.RECEIPT_SCHEMA, "role": role, "plan_sha256": self.plan_sha,
                   "provenance": self.plan["roles"][role], "stage": m.STAGE, "rows": rows,
                   "logits_sha256": m.digest(raw)}
        if sidecar_edit:
            sidecar_edit(receipt)
        m.write_json(path, receipt)
        path.with_suffix(".f32").write_bytes(raw)
        return path

    def compare(self, native, external):
        return m.compare(self.plan_path, self.plan_sha, native, external)

    def test_frozen_encoded_layout_and_teacher_alignment(self):
        cases = self.plan["cases"]
        self.assertEqual([len(c["expanded_ids"]) for c in cases], [164, 180, 188])
        self.assertEqual([r["query_index"] for r in self.observations], [163, 167, 179, 183, 187, 191])
        self.assertEqual([r["teacher_id"] for r in self.observations], [328, 2556] * 3)
        self.assertEqual(cases[-1]["projected_rows"], [[154,0,0],[169,1,0],[178,1,1]])
        self.assertEqual([v["kind"] for v in self.observations[-1]["media"]], ["image", "video"])
        self.assertEqual(cases[1]["teacher_ids"][:4], self.observations[3]["prefix_ids"][-4:])
        self.assertEqual(m.MEDIA["video"]["selected_frame_ordinals"], [0,18,36,55])
        self.assertEqual(self.plan["roles"]["external"]["vllm_revision"], m.VLLM_REV)

    def test_cli_full_vocabulary_metrics_do_not_grant_quality(self):
        native, external = self.capture("native"), self.capture("external")
        out = self.dir / "report.json"
        argv = ["compare", "--plan", str(self.plan_path), "--expected-plan-sha256", self.plan_sha,
                "--native", str(native), "--external", str(external), "--out", str(out)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(m.main(argv), 0)
        report = m.json_file(out)
        self.assertEqual(report["vocab_size"], 202048)
        self.assertIs(report["quality_pass"], False)
        self.assertIs(report["public_media_qualified"], False)
        self.assertEqual([report["by_modality"][c]["rows"] for c in m.CASES], [2, 2, 2])
        self.assertTrue(all(r["native_top1"] == 202047 and r["external_top1"] == 202046
                            and r["kl_external_to_native_nats"] > 0 and r["max_abs_logit_delta"] == 3
                            for r in report["rows"]))
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(m.main(argv), 1)

    def test_encoded_substitution_and_plan_changes_are_refused(self):
        codecs = self.dir / "codecs"
        shutil.copytree(m.FIXTURES / "codec", codecs)
        altered = codecs / "exact.mkv"
        body = altered.read_bytes()
        altered.write_bytes(body[:-1] + bytes([body[-1] ^ 1]))
        with self.assertRaisesRegex(m.ContractError, "encoded exact.mkv"):
            m.freeze(self.role_file, codecs, self.dir / "bad-plan.json")
        self.plan["cases"][2]["fixture_order"].reverse()
        changed = self.dir / "changed.json"
        m.write_json(changed, self.plan)
        with self.assertRaisesRegex(m.ContractError, "plan digest"):
            m.read_plan(changed, self.plan_sha)
        with self.assertRaisesRegex(m.ContractError, "changed pinned media"):
            m.read_plan(changed, m.file_sha(changed))

    def test_rejects_missing_wrong_or_relabelled_receipts(self):
        native = self.capture("native")
        variants = {
            "missing independent": lambda rows: rows.pop(),
            "query_index": lambda rows: rows[5].__setitem__("query_index", rows[5]["query_index"] - 1),
            "teacher_id": lambda rows: rows[4].__setitem__("teacher_id", 329),
            "prefix_ids": lambda rows: rows[4]["prefix_ids"].__setitem__(-1, 7),
            "projected_rows": lambda rows: rows[4]["projected_rows"].reverse(),
            "media": lambda rows: rows[4]["media"].reverse(),
            "observed media": lambda rows: rows[2]["media"][0]["selected_frame_ordinals"].__setitem__(2, 37),
            "wrong row schema": lambda rows: rows[2].pop("processed_patch_f32le_sha256"),
            "changed processor patches": lambda rows: rows[3]["processed_patch_f32le_sha256"].__setitem__(0, "9" * 64),
        }
        for detail, edit in variants.items():
            with self.subTest(detail=detail):
                external = self.capture("external", row_edit=edit)
                with self.assertRaisesRegex(m.ContractError, detail):
                    self.compare(native, external)
                external.unlink()
        for key, value in (("role", "native"), ("stage", {**m.STAGE, "name": "normalized-logprobs"})):
            with self.subTest(key=key):
                external = self.capture("external", sidecar_edit=lambda receipt: receipt.__setitem__(key, value))
                with self.assertRaisesRegex(m.ContractError, "wrong provenance"):
                    self.compare(native, external)
                external.unlink()

    def test_rejects_sparse_masked_uncapped_and_change_after_capture(self):
        native = self.capture("native")
        cases = [
            ("incomplete", lambda raw: raw[:10*4]),
            ("nonfinite", lambda raw: words(array("f", [float("inf")])) + raw[4:]),
            ("outside post-softcap", lambda raw: words(array("f", [20.001])) + raw[4:]),
        ]
        for detail, edit in cases:
            with self.subTest(detail=detail):
                external = self.capture("external", binary_edit=edit)
                with self.assertRaisesRegex(m.ContractError, detail):
                    self.compare(native, external)
                external.unlink()
        external = self.capture("external")
        changed = external.with_suffix(".f32")
        raw = changed.read_bytes()
        changed.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
        with self.assertRaisesRegex(m.ContractError, "changed full-vocabulary"):
            self.compare(native, external)

    def test_strict_role_metadata_and_row_types(self):
        native = self.capture("native")
        external = self.capture("external", row_edit=lambda rows: rows[0]["projected_rows"][0].__setitem__(1, False))
        with self.assertRaisesRegex(m.ContractError, "projected_rows"):
            self.compare(native, external)
        with self.assertRaisesRegex(m.ContractError, "distinct receipts"):
            m.roles({"native": PINS["native"], "external": {"runner_sha256": "9"*64, "weights_receipt_sha256": "e"*64,
                                                           "native_wheel_receipt_sha256": "e"*64}})
        with self.assertRaisesRegex(m.ContractError, "duplicate JSON"):
            m.load_json(b'{"schema":"one","schema":"two"}')


if __name__ == "__main__":
    unittest.main()
