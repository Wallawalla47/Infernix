"""Completion, failure accounting and report binding of the EvalScope backend.

EvalScope itself is not installed here: a stub module stands in for ``run_task`` so the
production ``run`` and ``normalize`` code paths execute against files it writes.
"""

import http.server
import importlib.machinery
import json
import logging
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from infernix_eval.backends.base import RunContext, WorkPlan
from infernix_eval.backends.evalscope import _DATASET_COUNTS, EvalScopeBackend
from infernix_eval.config import JobConfig, RequestConfig, TargetConfig
from infernix_eval.events import EventSink
from infernix_eval.secrets import ResolvedTarget

TARGET = ResolvedTarget(
    TargetConfig("api", "openai_chat", "http://localhost/v1", "m", None, 1, RequestConfig()),
    None,
)


@contextmanager
def stub_evalscope(run_task):
    module = types.ModuleType("evalscope")
    module.__spec__ = importlib.machinery.ModuleSpec("evalscope", None)
    module.TaskConfig = lambda **kwargs: kwargs
    module.run_task = run_task
    previous = sys.modules.get("evalscope")
    sys.modules["evalscope"] = module
    try:
        yield
    finally:
        if previous is None:
            sys.modules.pop("evalscope", None)
        else:
            sys.modules["evalscope"] = previous


def write_predictions(job_dir: Path, records: list[dict]) -> None:
    directory = job_dir / "predictions" / "model"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "data.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )


GOOD = {"model_output": {"error": None, "choices": [{"message": {"content": "ok"}}]}}
BAD = {"model_output": {"error": "connection refused", "choices": []}}


def run_job(root: Path, job: JobConfig, total, run_task, retention="all", resume=False, identity=None):
    """Execute backend.run and backend.normalize the way the coordinator does."""
    job_dir = root / "backends" / job.id
    job_dir.mkdir(parents=True, exist_ok=True)
    backend = EvalScopeBackend()
    plan = backend.plan(job, TARGET)
    context = RunContext(
        "run", job, job_dir, TARGET, 1, threading.Event(), resume, plan,
        sample_retention=retention, identity=identity,
    )
    sink = EventSink(root / "events.jsonl", logging.getLogger("test-evalscope"))
    try:
        with stub_evalscope(run_task):
            run = backend.run(context, sink)
        return backend.normalize(context, run)
    finally:
        sink.close()


def bfcl_report(counts: dict[str, int], overall=0.91, top_num=None) -> dict:
    subsets = [{"name": name, "score": 0.9, "num": num} for name, num in counts.items()]
    subsets.append({"name": "OVERALL", "score": overall, "num": sum(counts.values())})
    return {
        "bfcl_v4": {
            "score": overall,
            "num": sum(counts.values()) if top_num is None else top_num,
            "metrics": [{"categories": [{"subsets": subsets}]}],
        }
    }


class BfclCoverageTest(unittest.TestCase):
    def bfcl_job(self, **kwargs):
        return JobConfig("bfcl", "evalscope", "bfcl_v4", "api", 1, None, 1, {}, kwargs)

    def test_one_row_report_for_a_full_job_is_not_an_official_overall(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = bfcl_report({"simple_python": 1}, top_num=1)
            result = run_job(Path(tmp), self.bfcl_job(), 5106, lambda cfg: report)
        self.assertNotEqual(result.status, "completed")
        self.assertNotIn("overall", result.metrics)
        self.assertEqual(result.primary_metric, "accuracy")
        self.assertIn("coverage", result.error)

    def test_full_coverage_publishes_official_overall(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = bfcl_report(dict(_DATASET_COUNTS["bfcl_v4"]))
            result = run_job(Path(tmp), self.bfcl_job(), 5106, lambda cfg: report)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.primary_metric, "overall")
        self.assertEqual(result.metrics["overall"], 0.91)

    def test_one_short_subset_withholds_overall(self):
        counts = dict(_DATASET_COUNTS["bfcl_v4"])
        counts["live_multiple"] -= 1
        with tempfile.TemporaryDirectory() as tmp:
            report = bfcl_report(counts, top_num=sum(_DATASET_COUNTS["bfcl_v4"].values()))
            result = run_job(Path(tmp), self.bfcl_job(), 5106, lambda cfg: report)
        self.assertNotEqual(result.status, "completed")
        self.assertNotIn("overall", result.metrics)

    def test_invalid_rows_withhold_overall(self):
        def task(cfg):
            write_predictions(Path(cfg["work_dir"]), [GOOD, BAD])
            return bfcl_report(dict(_DATASET_COUNTS["bfcl_v4"]))

        with tempfile.TemporaryDirectory() as tmp:
            result = run_job(Path(tmp), self.bfcl_job(), 5106, task)
        self.assertNotEqual(result.status, "completed")
        self.assertNotIn("overall", result.metrics)


class CustomBfclAndIfbenchEvidenceTest(unittest.TestCase):
    """RX-781, RX-782, RX-783."""

    def test_a_limited_bfcl_run_that_scored_nothing_is_not_complete(self):
        job = JobConfig("bfcl", "evalscope", "bfcl_v4", "api", 1, 3, 1, {}, {"subset_list": ["simple_python"]})
        with tempfile.TemporaryDirectory() as tmp:
            report = {"bfcl_v4": {"score": 0.0, "num": 0, "metrics": []}}
            result = run_job(Path(tmp), job, None, lambda cfg: report)
        self.assertEqual(result.status, "failed")
        self.assertIn("scored no samples", result.error)

    def test_a_limited_bfcl_run_that_scored_rows_is_complete(self):
        job = JobConfig("bfcl", "evalscope", "bfcl_v4", "api", 1, 3, 1, {}, {"subset_list": ["simple_python"]})
        with tempfile.TemporaryDirectory() as tmp:
            report = {"bfcl_v4": {"score": 0.5, "num": 3, "metrics": []}}
            result = run_job(Path(tmp), job, None, lambda cfg: report)
        self.assertEqual(result.status, "completed")

    def test_a_generic_score_is_not_labelled_prompt_level_strict(self):
        job = JobConfig("ifb", "evalscope", "ifbench", "api", 1, None, 1, {}, {})
        with tempfile.TemporaryDirectory() as tmp:
            report = {"ifbench": {"score": 0.7, "num": 300, "metrics": [
                {"name": "mean_inst_level_loose", "score": 0.7, "num": 300}]}}
            result = run_job(Path(tmp), job, 300, lambda cfg: report)
        self.assertEqual(result.status, "failed")
        self.assertNotIn("prompt_level_strict", result.metrics)
        self.assertIn("prompt_level_strict", result.error)

    def test_a_switch_detected_after_a_job_leaves_no_cache_to_resume_from(self):
        job = JobConfig("aime", "evalscope", "aime25", "api", 1, None, 1, {}, {})
        seen = []

        def run_task(cfg):
            seen.append("use_cache" in cfg)
            directory = Path(cfg["work_dir"]) / "predictions" / "model"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "data.jsonl").write_text(json.dumps(GOOD) + "\n", encoding="utf-8")
            path = Path(cfg["work_dir"]) / "reports" / "model" / "aime25.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"dataset_name": "aime25", "score": 0.5, "num": 30, "metrics": []}),
                            encoding="utf-8")
            return {}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_job(root, job, 30, run_task, identity="model-A")
            context = RunContext("run", job, root / "backends" / "aime", TARGET, 1, threading.Event(), True,
                                 EvalScopeBackend().plan(job, TARGET), identity="model-A")
            EvalScopeBackend().discard_resume_cache(context)  # the coordinator saw the alias move
            run_job(root, job, 30, run_task, resume=True, identity="model-A")  # back on the first model
        self.assertEqual(seen, [False, False])


class PredictionFailureTest(unittest.TestCase):
    def job(self):
        return JobConfig("gpqa", "evalscope", "gpqa_diamond", "api", 1, None, 1, {}, {})

    def task(self, records):
        def run_task(cfg):
            write_predictions(Path(cfg["work_dir"]), records)
            return {"gpqa_diamond": {"score": 0.5, "num": 198, "metrics": []}}

        return run_task

    def test_detected_request_failure_does_not_complete_the_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_job(Path(tmp), self.job(), 198, self.task([GOOD, BAD]))
        self.assertEqual(result.counts.failed, 1)
        self.assertNotEqual(result.status, "completed")
        self.assertIn("failure", result.error)

    def test_failure_count_does_not_depend_on_sample_retention(self):
        counts = {}
        for retention in ("all", "errors", "none"):
            with self.subTest(retention=retention), tempfile.TemporaryDirectory() as tmp:
                result = run_job(
                    Path(tmp), self.job(), 198, self.task([GOOD, BAD]), retention=retention
                )
                counts[retention] = result.counts.failed
                self.assertEqual(result.status, "failed")
                if retention != "none":
                    continue
                self.assertFalse((Path(tmp) / "backends" / "gpqa" / "predictions").exists())
        self.assertEqual(counts, {"all": 1, "errors": 1, "none": 1})

    def test_failed_positions_are_saved_before_pruning(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_job(
                Path(tmp), self.job(), 198, self.task([GOOD, BAD]), retention="none"
            )
            saved = Path(tmp) / "backends" / "gpqa" / "prediction-failures.json"
            self.assertTrue(saved.exists())
            self.assertEqual(len(json.loads(saved.read_text(encoding="utf-8"))), 1)
        self.assertTrue(any(name.endswith("prediction-failures.json") for name in result.artifacts))


class ReportBindingTest(unittest.TestCase):
    def job(self):
        return JobConfig("aime", "evalscope", "aime25", "api", 1, None, 1, {}, {})

    def old_report(self, job_dir: Path) -> Path:
        path = job_dir / "reports" / "model" / "aime25.json"
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps({"dataset_name": "aime25", "score": 1.0, "num": 30, "metrics": []}),
            encoding="utf-8",
        )
        os.utime(path, (1_000_000, 1_000_000))
        return path

    def test_stale_report_is_not_reused_when_the_attempt_produced_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.old_report(root / "backends" / "aime")
            with self.assertRaisesRegex(RuntimeError, "did not produce a report"):
                run_job(root, self.job(), 30, lambda cfg: {}, resume=True)

    def test_report_written_by_this_attempt_is_used(self):
        def run_task(cfg):
            path = Path(cfg["work_dir"]) / "reports" / "model" / "aime25.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps({"dataset_name": "aime25", "score": 0.5, "num": 30, "metrics": []}),
                encoding="utf-8",
            )
            return {}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.old_report(root / "backends" / "aime")
            result = run_job(root, self.job(), 30, run_task, resume=True)
        self.assertEqual(result.metrics["accuracy"], 0.5)


class ReportEvidenceTest(unittest.TestCase):
    """DR-083, DR-084, DR-085, DR-086, DR-135: a job is completed only on the report's own usable evidence."""

    def job(self, dataset="gpqa_diamond", limit=None, repeats=1, **args):
        return JobConfig("j", "evalscope", dataset, "api", 1, limit, repeats, {}, args)

    def run_report(self, job, report, total=None):
        with tempfile.TemporaryDirectory() as tmp:
            return run_job(Path(tmp), job, total, lambda cfg: {job.dataset: report})

    def test_a_missing_or_nonfinite_primary_score_is_a_failed_job_not_zero(self):
        for score in (None, float("nan"), float("inf"), True):
            with self.subTest(score=score):
                report = {"num": 198, "metrics": []}
                if score is not None:
                    report["score"] = score
                result = self.run_report(self.job(), report)
                self.assertEqual(result.status, "failed")
                self.assertNotIn("accuracy", result.metrics)
                self.assertIn("no usable primary score", result.error)

    def test_a_sample_count_must_be_a_whole_nonnegative_number(self):
        for num in (-1, 1.5, "3", True):
            with self.subTest(num=num):
                result = self.run_report(self.job(limit=5), {"score": 0.5, "num": num, "metrics": []})
                self.assertEqual(result.status, "failed")
                self.assertIn("not a whole non-negative number", result.error)
        ok = self.run_report(self.job(limit=5), {"score": 0.5, "num": 5.0, "metrics": []})
        self.assertEqual((ok.status, ok.counts.completed), ("completed", 5))

    def test_repeated_metric_views_do_not_double_a_subset(self):
        half = {name: (count + 1) // 2 for name, count in _DATASET_COUNTS["bfcl_v4"].items()}  # twice: full
        view = {"categories": [{"subsets": [{"name": n, "score": 0.9, "num": c} for n, c in half.items()]
                                + [{"name": "OVERALL", "score": 0.91, "num": sum(half.values())}]}]}
        report = {"score": 0.91, "num": sum(half.values()), "metrics": [view, dict(view)]}
        result = self.run_report(
            JobConfig("bfcl", "evalscope", "bfcl_v4", "api", 1, None, 1, {}, {}), report, 5106
        )
        self.assertNotEqual(result.status, "completed")
        self.assertNotIn("overall", result.metrics)

    def test_a_nested_subset_selection_is_the_one_planned_and_checked(self):
        job = self.job("erqa", dataset_args={"subset_list": ["Pointing"]})
        plan = EvalScopeBackend().plan(job, TARGET)
        self.assertEqual((plan.total, plan.subsets), (34, ("Pointing",)))
        result = self.run_report(job, {"score": 0.5, "num": 34, "metrics": []})
        self.assertEqual(result.status, "completed")
        # a top-level list still takes precedence, as in the task passed to EvalScope
        both = self.job("erqa", subset_list=["Other"], dataset_args={"subset_list": ["Pointing"]})
        self.assertEqual(EvalScopeBackend().plan(both, TARGET).total, 14)

    def test_a_short_limited_or_repeated_run_is_not_complete(self):
        job = self.job("aime25", limit=5, repeats=2)
        self.assertEqual(EvalScopeBackend().plan(job, TARGET).total, 10)
        short = self.run_report(job, {"score": 0.5, "num": 1, "metrics": []})
        self.assertEqual(short.status, "failed")
        self.assertIn("1 of 5 planned", short.error)
        whole = self.run_report(job, {"score": 0.5, "num": 5, "metrics": []})
        self.assertEqual(whole.status, "completed")
        every_repeat = self.run_report(job, {"score": 0.5, "num": 10, "metrics": []})
        self.assertEqual(every_repeat.status, "completed")


class PredictionEvidenceTest(unittest.TestCase):
    """DR-087, DR-136, DR-137, DR-170, DR-555."""

    def job(self):
        return JobConfig("gpqa", "evalscope", "gpqa_diamond", "api", 1, None, 1, {}, {})

    @staticmethod
    def task(lines):
        def run_task(cfg):
            directory = Path(cfg["work_dir"]) / "predictions" / "model"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "data.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            return {"gpqa_diamond": {"score": 0.5, "num": 198, "metrics": []}}

        return run_task

    def test_unreadable_records_are_located_and_withhold_completion(self):
        lines = [json.dumps(GOOD), "{ torn", "[]", json.dumps({"model_output": []}), json.dumps(GOOD)]
        with tempfile.TemporaryDirectory() as tmp:
            result = run_job(Path(tmp), self.job(), 198, self.task(lines))
            saved = json.loads(
                (Path(tmp) / "backends" / "gpqa" / "prediction-failures.json").read_text(encoding="utf-8")
            )
        self.assertEqual((result.status, result.counts.failed), ("failed", 3))
        self.assertEqual([item["line"] for item in saved], [2, 3, 4])
        self.assertTrue(all("invalid" in item for item in saved))

    def test_a_structured_answer_with_error_keys_is_an_answer(self):
        answer = {"model_output": {"error": None, "choices": [{"message": {
            "content": json.dumps({"error": False, "error_message": "No error"})}}]}}
        with tempfile.TemporaryDirectory() as tmp:
            result = run_job(Path(tmp), self.job(), 198, self.task([json.dumps(answer)]))
        self.assertEqual((result.status, result.counts.failed), ("completed", 0))

    def test_each_attempt_publishes_its_own_failure_account(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_job(root, self.job(), 198, self.task([json.dumps(GOOD), json.dumps(BAD)]))
            path = root / "backends" / "gpqa" / "prediction-failures.json"
            self.assertEqual(len(json.loads(path.read_text(encoding="utf-8"))), 1)
            result = run_job(root, self.job(), 198, self.task([json.dumps(GOOD)]), resume=True)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), [])
        self.assertEqual(result.status, "completed")

    def test_errors_retention_discards_successful_records_whose_error_field_is_null(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_job(Path(tmp), self.job(), 198, self.task([json.dumps(GOOD), json.dumps(BAD)]),
                             retention="errors")
            kept = (Path(tmp) / "backends" / "gpqa" / "predictions" / "model" / "data.jsonl").read_text(
                encoding="utf-8").splitlines()
        self.assertEqual(len(kept), 1)
        self.assertIn("connection refused", kept[0])
        self.assertEqual(result.counts.failed, 1)


class AttemptBindingTest(unittest.TestCase):
    """DR-088, DR-156, DR-169: what an attempt reads is what it made."""

    def job(self):
        return JobConfig("aime", "evalscope", "aime25", "api", 1, None, 1, {}, {})

    def test_a_report_in_the_same_clock_tick_as_the_attempt_is_still_an_earlier_attempts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / "backends" / "aime" / "reports" / "model" / "aime25.json"
            report.parent.mkdir(parents=True)
            report.write_text(json.dumps({"dataset_name": "aime25", "score": 1.0, "num": 30, "metrics": []}),
                              encoding="utf-8")
            future = time.time() + 3600  # at least as new as the attempt's marker
            os.utime(report, (future, future))
            with self.assertRaisesRegex(RuntimeError, "did not produce a report"):
                run_job(root, self.job(), 30, lambda cfg: {}, resume=True)
            self.assertTrue((root / "backends" / "aime" / "reports-previous" / "model" / "aime25.json").exists())

    def test_cached_predictions_are_continued_only_by_the_model_that_made_them(self):
        seen = []

        def run_task(cfg):
            seen.append("use_cache" in cfg)
            directory = Path(cfg["work_dir"]) / "predictions" / "model"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "data.jsonl").write_text(json.dumps(GOOD) + "\n", encoding="utf-8")
            path = Path(cfg["work_dir"]) / "reports" / "model" / "aime25.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"dataset_name": "aime25", "score": 0.5, "num": 30, "metrics": []}),
                            encoding="utf-8")
            return {}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_job(root, self.job(), 30, run_task, identity="model-A")
            run_job(root, self.job(), 30, run_task, resume=True, identity="model-B")   # the alias moved
            run_job(root, self.job(), 30, run_task, resume=True, identity="model-B")
            run_job(root, self.job(), 30, run_task, resume=True, identity=None)        # not verifiable
            # Each set aside under a name of its own, and said.
            self.assertTrue((root / "backends" / "aime" / "predictions-other-model").exists())
            self.assertTrue((root / "backends" / "aime" / "predictions-other-model-2").exists())
            log = (root / "events.jsonl").read_text(encoding="utf-8")
            self.assertEqual(log.count("the job starts again and they are kept beside it"), 2)
        self.assertEqual(seen, [False, False, True, False])

    def test_a_progress_file_of_the_wrong_shape_does_not_stop_the_poller(self):
        events = []

        class Sink:
            def emit(self, event):
                events.append(event)

        with tempfile.TemporaryDirectory() as tmp:
            job_dir = Path(tmp)
            progress = job_dir / "progress.json"
            context = RunContext("run", self.job(), job_dir, TARGET, 1, threading.Event(), False, WorkPlan(5))
            stop = threading.Event()
            thread = threading.Thread(
                target=EvalScopeBackend._poll_progress, args=(context, Sink(), stop, 0.0), daemon=True
            )
            thread.start()
            try:
                for body in ("[]", '{"processed_count": -3, "total_count": 5}',
                             '{"processed_count": 2, "total_count": 5, "status": "running"}'):
                    progress.write_text(body, encoding="utf-8")
                    deadline = time.time() + 5
                    while time.time() < deadline and not events:
                        time.sleep(0.05)
                    time.sleep(0.7)
                self.assertTrue(thread.is_alive())
                self.assertEqual([e.completed for e in events if e.level == "info"][-1], 2)
                self.assertEqual(sum(1 for e in events if e.level == "warning"), 1)
            finally:
                stop.set()
                thread.join(5)


class IdentityTest(unittest.TestCase):
    """RX-218: identity comes from the server's own listing, never from the alias."""

    def identify(self, listing):
        body = json.dumps(listing).encode("utf-8")
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = body
        with mock.patch("urllib.request.urlopen", return_value=response):
            return EvalScopeBackend().identify(
                JobConfig("j", "evalscope", "aime25", "api", 1, None, 1, {}, {}), TARGET
            )

    def test_reported_build_facts_form_the_identity(self):
        entry = {"id": "m", "object": "model", "max_model_len": 4096,
                 "meta": {"size": 123, "n_params": 7}}
        first = self.identify({"data": [entry]})
        changed = dict(entry, meta={"size": 124, "n_params": 7})
        self.assertIsNotNone(first)
        self.assertNotEqual(first, self.identify({"data": [changed]}))

    @contextmanager
    def infernix_server(self, engine):
        """An infernix-serve stand-in whose /v1/models entry never changes; `engine` is what /metrics reports."""

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/v1/models":
                    body = {"object": "list", "data": [{"id": "m", "object": "model", "owned_by": "infernix", "created": 1,
                                                        "meta": {"size": 123, "n_params": 7, "ftype": "nvfp4"}}]}
                elif self.path == "/metrics?format=json" and engine is not None:
                    body = {"schema": "infernix.telemetry/1", "time": time.time(), "engine": engine}
                else:
                    self.send_error(404)
                    return
                data = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield ResolvedTarget(TargetConfig("api", "openai_chat", f"http://127.0.0.1:{server.server_port}/v1", "m",
                                              None, 1, RequestConfig()), None)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(5)

    def test_an_infernix_server_is_identified_by_its_build_artifact_and_options(self):
        """IC-D28: the /v1/models entry of a rebuilt server, or of one with another KV format, is the same."""
        job = JobConfig("j", "evalscope", "aime25", "api", 1, None, 1, {}, {})
        engine = {"model": "m", "kv": "int8", "build": "a;size=1;mtime=2", "artifact": "m.infernix;size=3;mtime=4"}

        def identity(facts):
            with self.infernix_server(facts) as target:
                return EvalScopeBackend().identify(job, target)

        first = identity(engine)
        self.assertIsNotNone(first)
        self.assertEqual(first, identity(dict(engine)))  # restarted: another port and start time, the same server
        for change in ({"build": "b;size=1;mtime=5"}, {"kv": "nvfp4"}, {"artifact": "m.infernix;size=3;mtime=9"}):
            self.assertNotEqual(first, identity({**engine, **change}), change)
        # An older server, one that does not know its build, and one without the endpoint cannot be verified.
        self.assertIsNone(identity({"model": "m", "kv": "int8"}))
        self.assertIsNone(identity({**engine, "build": None}))
        self.assertIsNone(identity(None))

    def test_alias_only_listing_is_unverified(self):
        self.assertIsNone(self.identify({"data": [{"id": "m", "object": "model"}]}))

    def test_unreachable_server_is_unverified(self):
        with mock.patch("urllib.request.urlopen", side_effect=OSError("refused")):
            job = JobConfig("j", "evalscope", "aime25", "api", 1, None, 1, {}, {})
            self.assertIsNone(EvalScopeBackend().identify(job, TARGET))


if __name__ == "__main__":
    unittest.main()
