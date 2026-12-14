"""Coordinator capacity, cancellation, redaction and provenance behaviour (fake backend)."""

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from infernix_eval.backends.base import BackendRun, WorkPlan
from infernix_eval.config import load_config
from infernix_eval.coordinator import Coordinator, RunState, load_resume_config
from infernix_eval.events import EventSink
from infernix_eval.result import DatasetResult, ResultCounts

KEY = "dummy-key-0123456789"


class FakeBackend:
    name = "fake"

    def __init__(self):
        self.calls: list[str] = []
        self.revision: str | None = "rev-A"
        self.fail: set[str] = set()
        self.fail_message = "boom"
        self.job_status = "completed"
        self.on_run = None

    def validate(self, job, target, for_run=False):
        pass

    def plan(self, job, target):
        return WorkPlan(total=1)

    def run(self, context, events):
        self.calls.append(context.job.id)
        if self.on_run:
            self.on_run(context)
        if context.job.id in self.fail:
            raise RuntimeError(self.fail_message)
        return BackendRun(0.0, 1.0, {})

    def normalize(self, context, run):
        return DatasetResult(
            job_id=context.job.id,
            backend=self.name,
            dataset=context.job.dataset,
            status=self.job_status,
            primary_metric="accuracy",
            metrics={"accuracy": 1.0},
            counts=ResultCounts(planned=1, completed=1, scored=1),
            duration_seconds=1.0,
            error=None if self.job_status == "completed" else "request failures",
        )

    def identify(self, job, target):
        return self.revision


class CoordinatorFailureBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.backend = FakeBackend()
        os.environ["EVAL_TEST_KEY"] = KEY
        self.addCleanup(os.environ.pop, "EVAL_TEST_KEY", None)

    def config(self, parallel=2, capacity=1, jobs=("first", "second")):
        path = self.root / "suite.yaml"
        job_text = "".join(
            f"      - id: {name}\n        backend: fake\n        dataset: {name}\n"
            "        target: api\n"
            for name in jobs
        )
        path.write_text(
            f"""
schema_version: 1
targets:
  api:
    protocol: openai_chat
    base_url: http://127.0.0.1:8000/v1
    model: alias
    api_key_env: EVAL_TEST_KEY
    max_concurrency: {capacity}
suites:
  all:
    jobs:
{job_text}runtime:
  max_parallel_jobs: {parallel}
  runs_dir: {self.root / 'runs'}
  progress:
    enabled: false
""",
            encoding="utf-8",
        )
        return load_config(path)

    def run_suite(self, config=None, cancel=None, resume=None, timeout=20):
        config = config or self.config()
        cancel = cancel or threading.Event()
        out: dict = {}

        def target():
            try:
                with mock.patch(
                    "infernix_eval.coordinator.get_backend", lambda name: self.backend
                ):
                    out["dir"] = Coordinator(config, "all", cancel).run(resume_dir=resume)
            except BaseException as exc:  # noqa: BLE001 - reported by the test
                out["error"] = exc

        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        thread.join(timeout)
        if thread.is_alive():
            cancel.set()  # release any waiter so the interpreter can exit
            thread.join(5)
            self.fail("run did not finish: target capacity was never returned")
        if "error" in out:
            raise out["error"]
        return out["dir"]

    @staticmethod
    def summary(run_dir: Path) -> dict:
        return json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))

    def statuses(self, run_dir: Path) -> dict[str, str]:
        return {r["job_id"]: r["status"] for r in self.summary(run_dir)["results"]}


class SetupFailureReleasesCapacityTest(CoordinatorFailureBase):
    """RX-211: a failure after the slot is acquired must still return it."""

    def check(self, patcher):
        with patcher:
            run_dir = self.run_suite()
        self.assertEqual(self.statuses(run_dir), {"first": "failed", "second": "completed"})

    def test_job_directory_creation_failure(self):
        real_mkdir = Path.mkdir

        def mkdir(path, *args, **kwargs):
            if path.name == "first" and path.parent.name == "backends":
                raise FileExistsError(str(path))
            return real_mkdir(path, *args, **kwargs)

        self.check(mock.patch.object(Path, "mkdir", mkdir))

    def test_state_update_failure(self):
        real = RunState.update_job

        def update_job(state, job_id, **values):
            if job_id == "first" and values.get("status") == "running":
                raise OSError("state disk full")
            return real(state, job_id, **values)

        self.check(mock.patch.object(RunState, "update_job", update_job))

    def test_event_emission_failure(self):
        real = EventSink.emit

        def emit(sink, event):
            if event.kind == "job_start" and event.job_id == "first":
                raise OSError("event log closed")
            return real(sink, event)

        self.check(mock.patch.object(EventSink, "emit", emit))


class CancellationTest(CoordinatorFailureBase):
    """RX-216: a cancelled run must not submit queued jobs to the backend."""

    def test_cancel_before_start_dispatches_nothing(self):
        cancel = threading.Event()
        cancel.set()
        run_dir = self.run_suite(cancel=cancel)
        self.assertEqual(self.backend.calls, [])
        self.assertEqual(self.summary(run_dir)["status"], "cancelled")
        self.assertEqual(self.statuses(run_dir), {"first": "cancelled", "second": "cancelled"})
        state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual({j["status"] for j in state["jobs"].values()}, {"cancelled"})

    def test_cancel_during_a_job_does_not_start_the_next_one(self):
        cancel = threading.Event()
        self.backend.on_run = lambda context: cancel.set()
        run_dir = self.run_suite(self.config(parallel=1, capacity=1), cancel=cancel)
        self.assertEqual(self.backend.calls, ["first"])
        self.assertEqual(self.summary(run_dir)["status"], "cancelled")
        self.assertEqual(self.statuses(run_dir)["second"], "cancelled")


class FailedJobResumeTest(CoordinatorFailureBase):
    """RX-209: a job whose result is not completed is retried, not skipped."""

    def test_failed_result_is_not_recorded_completed_and_resume_reruns_it(self):
        self.backend.job_status = "failed"
        run_dir = self.run_suite()
        self.assertEqual(self.summary(run_dir)["status"], "failed")
        state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual({j["status"] for j in state["jobs"].values()}, {"failed"})
        self.backend.job_status = "completed"
        self.backend.calls.clear()
        config, _ = load_resume_config(run_dir)
        self.run_suite(config, resume=run_dir)
        self.assertCountEqual(self.backend.calls, ["first", "second"])
        self.assertEqual(self.summary(run_dir)["status"], "completed")


class RedactionTest(CoordinatorFailureBase):
    """RX-217: exception text is redacted before any artifact is written."""

    def test_backend_error_text_is_redacted_everywhere(self):
        self.backend.fail = {"first"}
        self.backend.fail_message = f"401 Unauthorized for key {KEY}"
        run_dir = self.run_suite()
        leaked = [
            str(path.relative_to(run_dir))
            for path in run_dir.rglob("*")
            if path.is_file() and KEY in path.read_text(encoding="utf-8", errors="replace")
        ]
        self.assertEqual(leaked, [])
        self.assertIn("<redacted>", self.summary(run_dir)["results"][0]["error"])


class ProvenanceTest(CoordinatorFailureBase):
    """RX-218: results from different live identities are not one unchanged run."""

    def test_identity_change_across_resume_is_reported_as_mixed(self):
        self.backend.fail = {"second"}
        run_dir = self.run_suite(self.config(parallel=1, capacity=1))
        self.assertEqual(self.summary(run_dir)["status"], "partial")
        self.backend.fail = set()
        self.backend.revision = "rev-B"
        config, _ = load_resume_config(run_dir)
        self.run_suite(config, resume=run_dir)
        summary = self.summary(run_dir)
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["provenance"]["status"], "mixed")
        self.assertEqual(
            sorted(summary["provenance"]["identities"]), ["rev-A", "rev-B"]
        )
        self.assertIn("mixed", (run_dir / "summary.md").read_text(encoding="utf-8"))

    def test_unchanged_identity_is_verified(self):
        run_dir = self.run_suite()
        provenance = self.summary(run_dir)["provenance"]
        self.assertEqual(provenance["status"], "verified")
        self.assertEqual(provenance["identities"], ["rev-A"])

    def test_backend_without_identity_is_unverified(self):
        self.backend.revision = None
        run_dir = self.run_suite()
        self.assertEqual(self.summary(run_dir)["provenance"]["status"], "unverified")


if __name__ == "__main__":
    unittest.main()
