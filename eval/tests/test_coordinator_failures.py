"""Coordinator capacity, cancellation, redaction and provenance behaviour (fake backend)."""

import json
import os
import tempfile
import threading
import time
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
        self.plan_fail: set[str] = set()
        self.identities: list | None = None  # successive identify() answers, then revision
        self.discarded: list[str] = []
        self.confirmed: list[str] = []

    def validate(self, job, target, for_run=False):
        pass

    def plan(self, job, target):
        if job.id in self.plan_fail:
            raise RuntimeError(f"cannot plan {job.id}")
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
        if self.identities:
            return self.identities.pop(0)
        return self.revision

    def confirm_resume_cache(self, context):
        self.confirmed.append(context.job.id)

    def discard_resume_cache(self, context):
        self.discarded.append(context.job.id)


class CoordinatorFailureBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.backend = FakeBackend()
        os.environ["EVAL_TEST_KEY"] = KEY
        self.addCleanup(os.environ.pop, "EVAL_TEST_KEY", None)

    def config(self, parallel=2, capacity=1, jobs=("first", "second"), backend="fake"):
        path = self.root / "suite.yaml"
        job_text = "".join(
            f"      - id: {name}\n        backend: {backend}\n        dataset: {name}\n"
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


class SecondInterruptTest(CoordinatorFailureBase):
    """RX-852: a backend call that never looks at the cancellation flag is not waited for after the second
    interrupt."""

    def test_second_interrupt_unwinds_while_a_backend_call_blocks(self):
        import _thread

        release = threading.Event()
        started = threading.Event()

        def on_run(context):
            started.set()
            release.wait(30)

        self.backend.on_run = on_run
        config = self.config(parallel=1, capacity=1, jobs=("first",))

        def interrupt():  # while the backend call blocks, however long the run takes to get there
            if started.wait(30):
                _thread.interrupt_main()

        interrupter = threading.Thread(target=interrupt, daemon=True)
        before = set(threading.enumerate())
        began = time.monotonic()
        try:
            with mock.patch("infernix_eval.coordinator.get_backend", lambda name: self.backend):
                interrupter.start()
                with self.assertRaises(KeyboardInterrupt):
                    Coordinator(config, "all").run()
            self.assertLess(time.monotonic() - began, 25)  # not the call's 30 s
        finally:
            release.set()
            for thread in set(threading.enumerate()) - before:  # the abandoned call still writes into the folder
                thread.join(30)
        run_dir = next((self.root / "runs").iterdir())
        state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "cancelled")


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


class ResumeAndRecordTest(CoordinatorFailureBase):
    """DR-024, DR-025, DR-026, DR-049, DR-050, DR-051, DR-073, DR-548."""

    def completed_run(self, **kwargs):
        return self.run_suite(self.config(**kwargs))

    def test_a_damaged_or_foreign_saved_result_is_run_again(self):
        run_dir = self.completed_run()
        first = run_dir / "backends" / "first" / "job-result.json"
        second = run_dir / "backends" / "second" / "job-result.json"
        first.write_text("{ not json", encoding="utf-8")
        # the swap: second's slot holds a valid completed result of the first job
        foreign = DatasetResult(
            job_id="first", backend="fake", dataset="first", status="completed", primary_metric="accuracy",
            metrics={"accuracy": 1.0}, counts=ResultCounts(planned=1, completed=1, scored=1), duration_seconds=1.0,
        )
        second.write_text(json.dumps(foreign.to_dict()), encoding="utf-8")
        self.backend.calls.clear()
        config, _ = load_resume_config(run_dir)
        self.run_suite(config, resume=run_dir)
        self.assertCountEqual(self.backend.calls, ["first", "second"])
        self.assertEqual(self.statuses(run_dir), {"first": "completed", "second": "completed"})
        events = (run_dir / "events.jsonl").read_text(encoding="utf-8")
        self.assertIn("saved result not reused", events)

    def test_a_completed_result_without_its_evidence_is_run_again(self):
        """IC-D444."""
        run_dir = self.completed_run()
        path = run_dir / "backends" / "first" / "job-result.json"
        good = json.loads(path.read_text(encoding="utf-8"))
        damages = (
            {"metrics": {}, "counts": {"planned": 1, "completed": 0, "scored": 0, "failed": 3, "skipped": 0}},
            {"metrics": None},
            {"metrics": {"accuracy": None}},
            {"primary_metric": None},
            {"identity": []},
            {"counts": {**good["counts"], "failed": 3}},
            {"counts": {**good["counts"], "scored": "1"}},
            {"counts": {**good["counts"], "planned": 5}},
        )
        config, _ = load_resume_config(run_dir)
        for damage in damages:
            with self.subTest(damage=damage):
                path.write_text(json.dumps({**good, **damage}), encoding="utf-8")
                self.backend.calls.clear()
                self.run_suite(config, resume=run_dir)
                self.assertEqual(self.backend.calls, ["first"])
                self.assertEqual(self.summary(run_dir)["status"], "completed")
                self.assertIn("first", (run_dir / "summary.md").read_text(encoding="utf-8"))
        # an unknown total and an unverified identity are legitimate
        path.write_text(json.dumps({**good, "identity": None, "counts": {**good["counts"], "planned": None}}),
                        encoding="utf-8")
        self.backend.calls.clear()
        self.run_suite(config, resume=run_dir)
        self.assertEqual(self.backend.calls, [])
        self.assertEqual(self.summary(run_dir)["provenance"]["status"], "unverified")

    def test_the_closing_check_confirms_however_the_attempt_ended(self):
        """IC-D443."""
        self.backend.fail = {"first"}
        self.completed_run()
        self.assertCountEqual(self.backend.confirmed, ["first", "second"])

    def test_an_attempt_that_ends_on_another_model_is_not_confirmed(self):
        """IC-D443."""
        self.backend.fail = {"first"}
        self.backend.identities = ["rev-A", "rev-B"]
        self.completed_run(jobs=("first",))
        self.assertEqual((self.backend.confirmed, self.backend.discarded), ([], ["first"]))

    def test_a_planning_failure_is_recorded_for_its_job(self):
        self.backend.plan_fail = {"first"}
        run_dir = self.completed_run()
        self.assertEqual(self.statuses(run_dir), {"first": "failed", "second": "completed"})
        state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["jobs"]["first"]["status"], "failed")
        self.assertIn("planning failed", state["jobs"]["first"]["error"])
        saved = json.loads((run_dir / "backends" / "first" / "job-result.json").read_text(encoding="utf-8"))
        self.assertEqual((saved["status"], saved["counts"]["planned"]), ("failed", None))

    def test_two_runs_starting_in_one_second_get_their_own_directories(self):
        config = self.config()
        with mock.patch("infernix_eval.coordinator._utc_compact", lambda: "20260101T000000Z"):
            first = self.run_suite(config)
            fingerprint = config.fingerprint("all")[:8]
            taken = Path(first)
            real_exists = Path.exists

            def stale_exists(path):  # another process created the directory after the check
                if path.name == taken.name:
                    return False
                return real_exists(path)

            with mock.patch.object(Path, "exists", stale_exists):
                second = self.run_suite(config)
        self.assertNotEqual(first, second)
        self.assertTrue(second.name.startswith(f"20260101T000000Z-{fingerprint}-"))

    def test_a_failing_progress_display_does_not_turn_a_success_into_a_failure(self):
        class Broken:
            def __init__(self, *args, **kwargs):
                pass

            def handle(self, event):
                if event.kind in {"job_end", "run_end"}:
                    raise RuntimeError("display exploded")

            def close(self):
                raise RuntimeError("display exploded on close")

        with mock.patch("infernix_eval.coordinator.ProgressRenderer", Broken):
            run_dir = self.completed_run()
        self.assertEqual(self.statuses(run_dir), {"first": "completed", "second": "completed"})
        state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual({j["status"] for j in state["jobs"].values()}, {"completed"})

    def test_a_second_resume_of_a_run_in_progress_is_refused(self):
        from infernix_eval.config import ConfigError
        from infernix_eval.coordinator import _RunLock

        run_dir = self.completed_run()
        lock = _RunLock(run_dir / "run.lock")
        lock.acquire()
        try:
            config, _ = load_resume_config(run_dir)
            with self.assertRaises(ConfigError) as caught:
                self.run_suite(config, resume=run_dir)
            self.assertIn("in use by another process", str(caught.exception))
        finally:
            lock.release()
        self.run_suite(config, resume=run_dir)  # free again

    def test_resume_refuses_changed_backend_package_versions(self):
        from infernix_eval.config import ConfigError

        config = self.config(backend="evalscope")
        with mock.patch("infernix_eval.coordinator._package_version", lambda name: "1.0"):
            run_dir = self.run_suite(config)
        resumed, _ = load_resume_config(run_dir)
        with mock.patch("infernix_eval.coordinator._package_version", lambda name: "2.0"):
            with self.assertRaisesRegex(ConfigError, "backend version mismatch: .*evalscope 1.0 -> 2.0"):
                self.run_suite(resumed, resume=run_dir)
        with mock.patch("infernix_eval.coordinator._package_version", lambda name: "1.0"):
            self.run_suite(resumed, resume=run_dir)

    def test_a_model_replaced_during_a_job_leaves_its_result_unverified(self):
        self.backend.identities = ["rev-A", "rev-B"]  # before and after the first job
        run_dir = self.run_suite(self.config(parallel=1, capacity=1, jobs=("first",)))
        result = self.summary(run_dir)["results"][0]
        self.assertIsNone(result["identity"])
        self.assertEqual(self.summary(run_dir)["provenance"]["status"], "unverified")
        self.assertEqual(self.backend.discarded, ["first"])  # RX-783: nothing is resumed from its cache

    def test_an_unchanged_identity_keeps_the_resume_cache(self):
        self.run_suite(self.config(parallel=1, capacity=1, jobs=("first",)))
        self.assertEqual(self.backend.discarded, [])


class RunStateAndSetupTest(CoordinatorFailureBase):
    """RX-835, RX-843, RX-844, RX-851."""

    def two_alias_config(self, first_capacity=1, second_capacity=1):
        path = self.root / "aliases.yaml"
        path.write_text(
            f"""
schema_version: 1
targets:
  one:
    protocol: openai_chat
    base_url: http://127.0.0.1:8000/v1
    model: alias
    api_key_env: EVAL_TEST_KEY
    max_concurrency: {first_capacity}
  two:
    protocol: openai_chat
    base_url: http://127.0.0.1:8000/v1/
    model: alias
    api_key_env: EVAL_TEST_KEY
    max_concurrency: {second_capacity}
suites:
  all:
    jobs:
      - id: a
        backend: fake
        dataset: a
        target: one
      - id: b
        backend: fake
        dataset: b
        target: two
runtime:
  max_parallel_jobs: 2
  runs_dir: {self.root / 'runs'}
  progress:
    enabled: false
""",
            encoding="utf-8",
        )
        return load_config(path)

    def test_aliases_of_one_server_share_its_capacity(self):
        active = []
        peak = []
        lock = threading.Lock()

        def on_run(context):
            with lock:
                active.append(context.job.id)
                peak.append(len(active))
            time.sleep(0.4)
            with lock:
                active.remove(context.job.id)

        self.backend.on_run = on_run
        run_dir = self.run_suite(self.two_alias_config())
        self.assertEqual(max(peak), 1)
        self.assertEqual(self.statuses(run_dir), {"a": "completed", "b": "completed"})

    def test_aliases_of_one_server_with_different_capacities_are_refused(self):
        from infernix_eval.config import ConfigError

        with self.assertRaisesRegex(ConfigError, "address one server"):
            self.run_suite(self.two_alias_config(1, 2))

    def test_paths_that_differ_in_case_are_two_servers(self):
        """RX-1439: a reverse proxy may send /ModelA/v1 and /modela/v1 to different servers."""
        from infernix_eval.config import RequestConfig, TargetConfig
        from infernix_eval.coordinator import TargetReservations

        def target(name, url, capacity):
            return TargetConfig(name, "openai_chat", url, "m", None, capacity, RequestConfig())

        urls = {"one": "http://127.0.0.1:8000/ModelA/v1", "two": "http://127.0.0.1:8000/modela/v1/"}
        config = self.two_alias_config(1, 2)
        for name, url in urls.items():
            object.__setattr__(config.targets[name], "base_url", url)
        self.assertEqual(self.statuses(self.run_suite(config)), {"a": "completed", "b": "completed"})

        never = threading.Event()
        pools = TargetReservations({"one": target("one", urls["one"], 1), "two": target("two", urls["two"], 2)})
        self.assertEqual(pools.acquire("one", 1, never), 1)
        self.assertEqual(pools.acquire("two", 2, never), 2)  # does not wait for the other server
        # The host and the scheme ignore case: these are aliases of one server and share its one slot.
        pools = TargetReservations({"one": target("one", "http://HOST:8000/ModelA/v1", 1),
                                    "two": target("two", "HTTP://host:8000/ModelA/v1/", 1)})
        self.assertEqual(pools.acquire("one", 1, never), 1)
        cancelled = threading.Event()
        cancelled.set()
        with self.assertRaises(InterruptedError):
            pools.acquire("two", 1, cancelled)

    def test_a_startup_persistence_failure_releases_the_display(self):
        closed = []

        class Renderer:
            def __init__(self, *args, **kwargs):
                pass

            def handle(self, event):
                pass

            def close(self):
                closed.append(True)

        def broken(*args, **kwargs):
            raise OSError("state file is not writable")

        with mock.patch("infernix_eval.coordinator.ProgressRenderer", Renderer), mock.patch(
            "infernix_eval.coordinator.RunState", broken
        ):
            with self.assertRaises(OSError):
                self.run_suite()
        self.assertEqual(closed, [True])

    def test_a_resumed_attempt_does_not_show_the_previous_attempts_end(self):
        self.backend.job_status = "failed"
        run_dir = self.run_suite()
        before = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        self.assertIn("finished_at", before)
        seen = []

        def on_run(context):
            state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
            seen.append((state.get("finished_at"), state["jobs"][context.job.id].get("finished_at"),
                         state["jobs"][context.job.id].get("result")))

        self.backend.job_status = "completed"
        self.backend.on_run = on_run
        config, _ = load_resume_config(run_dir)
        self.run_suite(config, resume=run_dir)
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(item == (None, None, None) for item in seen), seen)

    def test_an_unwritable_markdown_view_does_not_leave_the_state_running(self):
        def on_run(context):
            (context.job_dir.parent.parent / "summary.md").mkdir(exist_ok=True)  # a view that cannot be replaced

        self.backend.on_run = on_run
        run_dir = self.run_suite()
        state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "completed")
        self.assertEqual(self.summary(run_dir)["status"], "completed")


if __name__ == "__main__":
    unittest.main()
