from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import shutil
import threading
import time
import urllib.request
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from ..config import ConfigError, JobConfig
from ..events import EventSink, RunEvent
from ..result import DatasetResult, ResultCounts
from ..secrets import ResolvedTarget
from .base import BackendDependencyError, BackendRun, RunContext, WorkPlan

_DATASET_COUNTS = {
    "aime25": {"default": 30},
    "aime26": {"default": 30},
    "erqa": {
        "Trajectory Reasoning": 66,
        "Action Reasoning": 72,
        "Pointing": 34,
        "State Estimation": 55,
        "Spatial Reasoning": 84,
        "Multi-view Reasoning": 37,
        "Task Reasoning": 38,
        "Other": 14,
    },
    "gpqa_diamond": {"default": 198},
    "ifbench": {"default": 300},
    "real_world_qa": {"default": 765},
    "bfcl_v4": {
        "simple_python": 400,
        "simple_java": 100,
        "simple_javascript": 50,
        "multiple": 200,
        "parallel": 200,
        "parallel_multiple": 200,
        "irrelevance": 240,
        "live_simple": 258,
        "live_multiple": 1053,
        "live_parallel": 16,
        "live_parallel_multiple": 24,
        "live_irrelevance": 884,
        "live_relevance": 16,
        "multi_turn_base": 200,
        "multi_turn_miss_func": 200,
        "multi_turn_miss_param": 200,
        "multi_turn_long_context": 200,
        "web_search_base": 100,
        "web_search_no_snippet": 100,
        "memory_kv": 155,
        "memory_vector": 155,
        "memory_rec_sum": 155,
    },
}

_BFCL_AGGREGATES = {
    "agentic",
    "multi_turn",
    "non_live",
    "live",
    "hallucination",
    "overall",
}

# Options that must be real Booleans: the string "false" is truthy and would turn them on.
_BOOLEAN_ARGS = (
    "allow_network_downloads",
    "collect_perf",
    "debug",
    "ignore_errors",
    "is_fc_model",
    "shuffle",
    "underscore_to_dot",
)

_EVALSCOPE_VERSION = "1.10.0"
_IFBENCH_METRICS = {
    "prompt_level_strict",
    "inst_level_strict",
    "prompt_level_loose",
    "inst_level_loose",
}


def _finite(value: Any) -> bool:
    """A real, finite, non-Boolean number."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _whole_count(value: Any) -> int | None:
    """The value as a whole non-negative count, or None when it is anything else (-1, 1.5, True, "3")."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and math.isfinite(value) and value.is_integer() and value >= 0:
        return int(value)
    return None


def _subset_list(job: JobConfig) -> list[str] | None:
    """The subsets the backend is given: the top-level list, else the one inside dataset_args (the same
    precedence _task_dict applies), so planning, validation and completeness use what runs."""
    top = job.backend_args.get("subset_list")
    if top is not None:
        return top
    nested = job.backend_args.get("dataset_args", {})
    return nested.get("subset_list") if isinstance(nested, dict) else None


# The predictions' record of who made them, the copy of the confirmed rows that an attempt continues from, and the
# directories EvalScope resumes from.
_STAMP = "predictions-model.json"
_CHECKED = "resume-checked"
_CACHE_DIRS = ("predictions", "reviews")


def _read_stamp(path: Path) -> tuple[str | None, bool]:
    """(identity, confirmed). A missing or damaged stamp, or one from before confirmation was recorded, is not
    confirmed."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        return record.get("identity"), record.get("checked") is True
    except (OSError, ValueError, AttributeError):
        return None, False


def _write_stamp(path: Path, identity: str | None, confirmed: bool) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps({"identity": identity, "checked": confirmed}) + "\n", encoding="utf-8")
    temporary.replace(path)


def _set_aside(job_dir: Path, suffix: str) -> None:
    """Keep the cached rows beside the job, under a number of their own: a second time does not delete what the
    first one set aside."""
    base, number = suffix, 1
    while any((job_dir / f"{name}{suffix}").exists() for name in _CACHE_DIRS):
        number += 1
        suffix = f"{base}-{number}"
    for dirname in _CACHE_DIRS:
        path = job_dir / dirname
        if path.exists():
            path.rename(job_dir / f"{dirname}{suffix}")


def _save_checked(job_dir: Path, identity: str | None) -> None:
    """Copy the confirmed rows aside before an attempt appends to them; complete or not there at all."""
    checked = job_dir / _CHECKED
    building = job_dir / f"{_CHECKED}.tmp"
    for path in (checked, building):
        if path.exists():
            shutil.rmtree(path)
    building.mkdir()
    for dirname in _CACHE_DIRS:
        if (job_dir / dirname).exists():
            shutil.copytree(job_dir / dirname, building / dirname)
    _write_stamp(building / _STAMP, identity, True)
    building.rename(checked)


def _needle_grid(job: JobConfig) -> tuple[int, int]:
    """How many context lengths and needle depths a needle_haystack job plans."""
    params = job.backend_args.get("dataset_args", {}).get("extra_params", {})
    return (
        int(params.get("context_lengths_num_intervals", 10)),
        int(params.get("document_depth_percent_intervals", 10)),
    )


def _planned_of(count: int, limit: int | float | None) -> int:
    """The samples of a subset of `count` that a job with this limit runs, once each."""
    if isinstance(limit, int):
        return min(count, limit)
    if isinstance(limit, float):
        return max(1, int(count * limit))
    return count


_NEEDLE_CELL = re.compile(r"context\D*?(\d+).*?depth\D*?(\d+(?:\.\d+)?)", re.IGNORECASE)


def _jsonl_lines(path: Path) -> list[str]:
    """The file's physical lines. str.splitlines() would also cut a record at a U+2028, U+2029 or U+0085
    inside one of its strings."""
    lines = path.read_text(encoding="utf-8").split("\n")
    if lines and not lines[-1]:
        lines.pop()
    return lines


class EvalScopeBackend:
    name = "evalscope"
    _serpapi_lock = threading.Lock()

    _ALLOWED_ARGS = {
        "subset_list",
        "dataset_args",
        "few_shot_num",
        "shuffle",
        "judge_strategy",
        "judge_model_args",
        "dataset_hub",
        "dataset_dir",
        "collect_perf",
        "ignore_errors",
        "debug",
        "is_fc_model",
        "underscore_to_dot",
        "serpapi_api_key_env",
        "allow_network_downloads",
    }

    def validate(
        self, job: JobConfig, target: ResolvedTarget | None, for_run: bool = False
    ) -> None:
        if target is None:
            raise ConfigError(f"EvalScope job {job.id} requires a target")
        if target.config.protocol != "openai_chat":
            raise ConfigError(
                f"EvalScope job {job.id} currently supports protocol openai_chat, got {target.config.protocol}"
            )
        unknown = sorted(set(job.backend_args) - self._ALLOWED_ARGS)
        if unknown:
            raise ConfigError(
                f"EvalScope job {job.id} has unknown backend_args: {', '.join(unknown)}"
            )
        for key in _BOOLEAN_ARGS:
            if key not in job.backend_args:
                continue
            value = job.backend_args[key]
            if not isinstance(value, bool) and not (key == "shuffle" and value is None):
                raise ConfigError(
                    f"EvalScope job {job.id} backend_args.{key} must be true or false, got {value!r}"
                )
        subsets = _subset_list(job)
        if subsets is not None and (
            not isinstance(subsets, list)
            or not subsets
            or not all(isinstance(value, str) for value in subsets)
        ):
            raise ConfigError(
                f"EvalScope job {job.id} subset_list must be a non-empty string list"
            )
        if job.dataset == "bfcl_v4":
            self._validate_bfcl(job, for_run)
        if for_run:
            self._require_package("evalscope", _EVALSCOPE_VERSION)

    def _validate_bfcl(self, job: JobConfig, for_run: bool) -> None:
        subsets = set(_subset_list(job) or _DATASET_COUNTS["bfcl_v4"])
        unknown = sorted(subsets - set(_DATASET_COUNTS["bfcl_v4"]))
        if unknown:
            raise ConfigError(
                f"BFCL-v4 job {job.id} has unknown subsets: {', '.join(unknown)}"
            )
        if for_run:
            self._require_package("bfcl-eval", "2025.10.27.1")
            self._require_package("soundfile", "0.14.0")
            web = {"web_search_base", "web_search_no_snippet"}
            env_name = job.backend_args.get("serpapi_api_key_env")
            if subsets & web and (not env_name or not os.environ.get(str(env_name))):
                raise ConfigError(
                    f"BFCL-v4 job {job.id} includes web-search subsets and requires "
                    "backend_args.serpapi_api_key_env pointing to a populated environment variable"
                )
            if "memory_vector" in subsets and not job.backend_args.get(
                "allow_network_downloads", False
            ):
                raise ConfigError(
                    f"BFCL-v4 job {job.id} includes memory_vector; set "
                    "backend_args.allow_network_downloads=true to acknowledge its model download"
                )

    @staticmethod
    def _require_package(package: str, expected: str) -> None:
        try:
            installed = version(package)
        except PackageNotFoundError as exc:
            raise BackendDependencyError(
                f"required package is not installed: {package}=={expected}"
            ) from exc
        if installed != expected:
            raise BackendDependencyError(
                f"{package} version mismatch: installed={installed}, required={expected}"
            )

    def plan(self, job: JobConfig, target: ResolvedTarget | None) -> WorkPlan:
        del target
        counts = _DATASET_COUNTS.get(job.dataset)
        if job.dataset == "needle_haystack":
            lengths, depths = _needle_grid(job)
            per_subset = lengths * depths
            counts = {subset: per_subset for subset in ("english", "chinese")}
        subsets = tuple(_subset_list(job) or (counts.keys() if counts else ()))
        total = None
        if counts:
            total = 0
            for subset in subsets:
                count = counts.get(subset)
                if count is None:
                    continue
                total += _planned_of(count, job.limit) * job.repeats
        requirements = [f"evalscope=={_EVALSCOPE_VERSION}"]
        warnings: list[str] = []
        if job.dataset == "bfcl_v4":
            requirements.append("bfcl-eval==2025.10.27.1")
            requirements.append("soundfile==0.14.0")
            if {"web_search_base", "web_search_no_snippet"} & set(subsets):
                requirements.append("SerpAPI key")
            if "memory_vector" in subsets:
                requirements.append("network access for the BFCL memory-vector model")
            warnings.append(
                "BFCL multi-turn samples may issue more than one model request"
            )
        elif job.dataset == "ifbench":
            requirements.append("EvalScope ifbench extra (emoji, nltk>=3.9, syllapy)")
        return WorkPlan(
            total=total,
            unit="samples",
            subsets=subsets,
            supports_resume=True,
            requirements=tuple(requirements),
            warnings=tuple(warnings),
        )

    def identify(self, job: JobConfig, target: ResolvedTarget | None) -> str | None:
        """Identity of what answers behind the alias, from the server's own reports.

        The ``/models`` entry for the configured alias is returned as canonical JSON.
        For Infernix that entry holds the model's shape and format only, which a rebuilt
        server, another KV format and another conversion of the same model all share, so
        the constant ``engine`` object of its ``/metrics?format=json`` is part of the
        identity: the executable, the artifact file, the KV format, the drafter, the
        route, the adapters and, under ``serving``, the defaults and ceilings that
        change a reply. A server that reports nothing beyond the alias, an Infernix
        server that does not report its build or those settings (an older one, or one
        reached through the launcher), or one that cannot be reached gives None: its provenance
        is then unverified, never assumed.
        """
        del job
        if target is None:
            return None
        base_url = target.config.base_url.rstrip("/")
        listing = self._get_json(f"{base_url}/models", target.api_key)
        for entry in (listing or {}).get("data") or []:
            if isinstance(entry, dict) and entry.get("id") == target.config.model:
                facts = {k: v for k, v in entry.items() if k not in {"created"}}
                if set(facts) <= {"id", "object", "owned_by"}:
                    return None  # an alias alone does not identify a build
                if entry.get("owned_by") == "infernix":
                    # beside the API root, not below it
                    metrics = self._get_json(f"{base_url.removesuffix('/v1')}/metrics?format=json", target.api_key)
                    engine = (metrics or {}).get("engine")
                    if (
                        not isinstance(engine, dict)
                        or not engine.get("build")
                        or not engine.get("artifact")
                        or not isinstance(engine.get("serving"), dict)
                    ):
                        return None
                    facts = {"model": facts, "engine": engine}
                return json.dumps(facts, sort_keys=True, ensure_ascii=False)
        return None

    @staticmethod
    def _get_json(url: str, api_key: str | None) -> dict[str, Any] | None:
        request = urllib.request.Request(url)
        if api_key:
            request.add_header("Authorization", f"Bearer {api_key}")
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                value = json.loads(response.read().decode("utf-8"))
        except (OSError, ValueError):
            return None
        return value if isinstance(value, dict) else None

    def run(self, context: RunContext, events: EventSink) -> BackendRun:
        if importlib.util.find_spec("evalscope") is None:
            raise RuntimeError("EvalScope is not installed")
        from evalscope import TaskConfig, run_task

        earlier_predictions = context.resume and (context.job_dir / "predictions").exists()
        use_cache, unconfirmed = self._prepare_attempt(context)
        warning = None
        if earlier_predictions and not use_cache:
            warning = (
                "the earlier predictions are not known to come from the server that answers now (its build, "
                "artifact, KV format or options differ, it does not report them, or the attempt that made them "
                "never passed the closing identity check): the job starts again and they are kept beside it as "
                + ("predictions-unverified*" if unconfirmed else "predictions-other-model*")
            )
        elif unconfirmed:
            warning = (
                "the last attempt never passed the closing identity check: the job continues from the checked "
                "predictions before it, and that attempt's files are kept beside it as predictions-unverified*"
            )
        if warning:
            events.emit(
                RunEvent(
                    kind="retry",
                    run_id=context.run_id,
                    job_id=context.job.id,
                    message=warning,
                    level="warning",
                )
            )
        task_dict = self._task_dict(context, use_cache)
        task_path = context.job_dir / "evalscope-task.json"
        safe_task = dict(task_dict)
        if safe_task.get("api_key") not in {None, "EMPTY"}:
            safe_task["api_key"] = "<redacted>"
        task_path.write_text(
            json.dumps(safe_task, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )

        events.emit(
            RunEvent(
                kind="phase",
                run_id=context.run_id,
                job_id=context.job.id,
                phase="loading",
                completed=0,
                total=context.plan.total,
                unit=context.plan.unit,
                message="loading EvalScope benchmark",
            )
        )
        stop_poll = threading.Event()
        # The attempt's start on the file system's own clock (a marker's modification time): reports and progress
        # files older than it are an earlier attempt's. time.time() can run ahead of the coarser file timestamps, so a
        # report this attempt writes at once could otherwise look older than its start.
        marker = context.job_dir / "attempt-started"
        marker.write_text(f"{time.time()}\n", encoding="utf-8")
        run_started_wall = marker.stat().st_mtime
        poller = threading.Thread(
            target=self._poll_progress,
            args=(context, events, stop_poll, run_started_wall),
            name=f"evalscope-progress-{context.job.id}",
            daemon=True,
        )
        poller.start()
        start = time.monotonic()
        try:
            with self._bfcl_environment(context.job):
                raw = run_task(TaskConfig(**task_dict))
        finally:
            stop_poll.set()
            poller.join(timeout=5)
        finish = time.monotonic()
        raw_path = context.job_dir / "evalscope-return.json"
        raw_path.write_text(
            json.dumps(raw, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        artifacts = [task_path, raw_path]
        report = self._find_report_file(
            context.job_dir, context.job.dataset, run_started_wall
        )
        if report:
            artifacts.append(report)
        # Count and save the failed requests before retention can prune the records. The file is this attempt's
        # whole account, an empty list included: an earlier attempt's failures are not left as the current ones.
        failures = self._prediction_failures(context.job_dir)
        failures_path = context.job_dir / "prediction-failures.json"
        failures_path.write_text(json.dumps(failures, indent=2) + "\n", encoding="utf-8")
        artifacts.append(failures_path)
        self._apply_sample_retention(context.job_dir, context.sample_retention)
        events.emit(
            RunEvent(
                kind="phase",
                run_id=context.run_id,
                job_id=context.job.id,
                phase="reporting",
                completed=context.plan.total,
                total=context.plan.total,
                unit=context.plan.unit,
                message="normalizing EvalScope report",
            )
        )
        return BackendRun(
            start,
            finish,
            raw,
            artifacts,
            started_wall=run_started_wall,
            prediction_failures=len(failures),
        )

    @staticmethod
    def _prepare_attempt(context: RunContext) -> tuple[bool, bool]:
        """Make this attempt's files its own; say whether it may continue from cached predictions, and whether
        an unconfirmed attempt's files were set aside.

        Reports an earlier attempt left are moved aside, so a report found afterwards is this attempt's whatever
        the file system's clock resolution. Cached predictions are continued only when the same live model
        identity made them and the closing check confirmed it (confirm_resume_cache). The confirmed rows are
        copied before the attempt adds to them, so an unconfirmed attempt does not cost the checked work before
        it. Anything else is kept beside the job, not deleted, and the job starts again.
        """
        job_dir = context.job_dir
        reports = job_dir / "reports"
        if reports.exists():
            previous = job_dir / "reports-previous"
            if previous.exists():
                shutil.rmtree(previous)
            reports.rename(previous)
        stamp = job_dir / _STAMP
        checked = job_dir / _CHECKED
        cache = False
        unconfirmed = False
        if context.resume and ((job_dir / "predictions").exists() or checked.exists()):
            identity = context.identity
            recorded, confirmed = _read_stamp(stamp)
            if identity is not None and confirmed and recorded == identity:
                cache = (job_dir / "predictions").exists()
            elif identity is not None and _read_stamp(checked / _STAMP) == (identity, True):
                unconfirmed = True
                _set_aside(job_dir, "-unverified")
                for dirname in _CACHE_DIRS:
                    if (checked / dirname).exists():
                        (checked / dirname).rename(job_dir / dirname)
                cache = (job_dir / "predictions").exists()
            else:
                unconfirmed = identity is not None and recorded == identity
                _set_aside(job_dir, "-unverified" if unconfirmed else "-other-model")
        if cache:
            _save_checked(job_dir, context.identity)
        _write_stamp(stamp, context.identity, False)
        return cache, unconfirmed

    def confirm_resume_cache(self, context: RunContext) -> None:
        """The closing identity check passed: what this attempt cached may be continued from."""
        if context.identity is None:
            return
        _write_stamp(context.job_dir / _STAMP, context.identity, True)
        shutil.rmtree(context.job_dir / _CHECKED, ignore_errors=True)

    def discard_resume_cache(self, context: RunContext) -> None:
        """Mark the cached predictions as made by no verifiable model: the next resume sets them aside."""
        _write_stamp(context.job_dir / _STAMP, None, False)

    def _task_dict(self, context: RunContext, use_cache: bool = False) -> dict[str, Any]:
        assert context.target is not None
        job = context.job
        args = job.backend_args
        dataset_args = dict(args.get("dataset_args", {}))
        if args.get("subset_list") is not None:
            dataset_args["subset_list"] = args["subset_list"]
        if args.get("few_shot_num") is not None:
            dataset_args["few_shot_num"] = args["few_shot_num"]
        if args.get("shuffle") is not None:
            dataset_args["shuffle"] = args["shuffle"]
        if job.dataset == "bfcl_v4":
            extra = dict(dataset_args.get("extra_params", {}))
            extra["is_fc_model"] = bool(args.get("is_fc_model", True))
            extra["underscore_to_dot"] = bool(args.get("underscore_to_dot", True))
            dataset_args["extra_params"] = extra

        generation = dict(job.generation)
        generation.setdefault("timeout", context.target.config.request.timeout_seconds)
        generation.setdefault("retries", context.target.config.request.retries)
        generation.setdefault(
            "retry_interval", context.target.config.request.retry_interval_seconds
        )
        if context.target.config.request.headers:
            generation.setdefault(
                "extra_headers", context.target.config.request.headers
            )
        seed = generation.get("seed", 42)
        task: dict[str, Any] = {
            "model": context.target.config.model,
            "model_id": context.target.config.model,
            "api_url": context.target.config.base_url,
            "api_key": context.target.api_key or "EMPTY",
            "eval_type": "openai_api",
            "datasets": [job.dataset],
            "dataset_args": {job.dataset: dataset_args},
            "eval_batch_size": context.granted_concurrency,
            "generation_config": generation,
            "limit": job.limit,
            "repeats": job.repeats,
            "seed": seed,
            "judge_strategy": args.get("judge_strategy", "auto"),
            "judge_model_args": args.get("judge_model_args", {}),
            "collect_perf": bool(args.get("collect_perf", True)),
            "ignore_errors": bool(args.get("ignore_errors", False)),
            "debug": bool(args.get("debug", False)),
            "enable_progress_tracker": True,
            "work_dir": str(context.job_dir),
            "no_timestamp": True,
        }
        if args.get("dataset_hub") is not None:
            task["dataset_hub"] = args["dataset_hub"]
        if args.get("dataset_dir") is not None:
            task["dataset_dir"] = args["dataset_dir"]
        if use_cache:
            task["use_cache"] = str(context.job_dir)
        return task

    @staticmethod
    def _poll_progress(
        context: RunContext,
        events: EventSink,
        stop: threading.Event,
        started_wall: float,
    ) -> None:
        path = context.job_dir / "progress.json"
        last: tuple[Any, ...] | None = None
        warned = False
        while not stop.wait(0.5):
            if context.cancel_event.is_set():
                return
            try:
                if path.stat().st_mtime < started_wall:
                    continue
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError(f"the snapshot is a {type(data).__name__}, not an object")
                completed = _whole_count(data.get("processed_count"))
                total = _whole_count(data.get("total_count"))
                status = data.get("status")
                key = (completed, total, status if isinstance(status, str) else None)
                if key == last:
                    continue
                last = key
                events.emit(
                    RunEvent(
                        kind="progress",
                        run_id=context.run_id,
                        job_id=context.job.id,
                        phase="inference",
                        completed=completed,
                        total=total,
                        unit="samples",
                        message=f"EvalScope {key[2] or 'running'}",
                    )
                )
            except (FileNotFoundError, json.JSONDecodeError):
                continue  # not written yet, or caught mid-write: the next snapshot is read
            except (OSError, ValueError, TypeError) as exc:
                # a snapshot of the wrong shape ends nothing: report it once and wait for the next one
                if not warned:
                    warned = True
                    events.emit(
                        RunEvent(
                            kind="progress",
                            run_id=context.run_id,
                            job_id=context.job.id,
                            phase="inference",
                            message=f"ignoring an unreadable EvalScope progress file: {exc}"[:200],
                            level="warning",
                        )
                    )

    def normalize(self, context: RunContext, run: BackendRun) -> DatasetResult:
        report = self._report_dict(context, run.raw_result, run.started_wall)
        score = report.get("score")
        raw_num = report.get("num")
        num = 0 if raw_num is None else _whole_count(raw_num)
        metrics: dict[str, Any] = {}
        primary = "accuracy"
        problems: list[str] = []
        if num is None:
            problems.append(f"the report's sample count {raw_num!r} is not a whole non-negative number")
            num = 0
        failed = run.prediction_failures
        if failed:
            problems.append(f"{failed} prediction request failure(s) or unreadable record(s)")
        if context.job.dataset == "needle_haystack":
            score, num, needle_metrics = self._needle_haystack_metrics(report)
            metrics.update(needle_metrics)
            gap = self._needle_grid_gap(context.job, report)
            if gap:
                problems.append(f"needle grid incomplete: {gap}")
        elif context.job.dataset == "bfcl_v4":
            metrics.update(self._bfcl_metrics(report))
            full_subsets = set(
                _subset_list(context.job) or _DATASET_COUNTS["bfcl_v4"]
            )
            is_formal_full = (
                full_subsets == set(_DATASET_COUNTS["bfcl_v4"])
                and context.job.limit is None
                and context.job.repeats == 1
            )
            gap = self._bfcl_coverage_gap(report, num) if is_formal_full else None
            if is_formal_full and gap is None and "overall" not in metrics:
                raise RuntimeError(
                    "full BFCL-v4 run did not produce the official OVERALL score"
                )
            # any problem with the report's evidence (a failed request, a bad count) withholds the official score
            if is_formal_full and gap is None and not problems:
                score = metrics["overall"]
                primary = "overall"
            else:
                # BFCL still emits an OVERALL aggregate for partial subset runs, but
                # its fixed category weighting includes categories absent from the
                # run. Use the report's selected-sample accuracy for smoke/custom
                # subsets and reserve official OVERALL for the complete benchmark
                # with every row valid. A full job that falls short keeps the
                # reported value only as an explicit partial diagnostic.
                partial = metrics.pop("overall", None)
                if is_formal_full and partial is not None:
                    metrics["overall_partial_unofficial"] = partial
            if gap is not None:
                problems.append(f"BFCL-v4 coverage incomplete: {gap}")
            elif not is_formal_full and num == 0:
                # custom, limited or repeated runs have no official coverage gate, but a score over no sample is
                # no result
                problems.append("the report scored no samples")
        elif context.job.dataset == "ifbench":
            metrics.update(self._named_metrics(report, _IFBENCH_METRICS))
            primary = "prompt_level_strict"
            # only the report's own prompt_level_strict metric carries that label: a generic score is not evidence
            # of which IFBench measure it is
            if "prompt_level_strict" not in metrics:
                problems.append("the report holds no usable prompt_level_strict metric")
        if primary == "accuracy":
            # the report's own score, never a substitute: a missing or nonfinite one is a failed job
            if _finite(score):
                metrics["accuracy"] = float(score)
            else:
                problems.append(f"the report holds no usable primary score ({score!r})")
        if context.job.dataset != "bfcl_v4":
            shortfall = self._coverage_shortfall(context, num)
            if shortfall:
                problems.append(shortfall)
        report_path = self._find_report_file(
            context.job_dir, context.job.dataset, run.started_wall
        )
        artifacts = [
            str(path.relative_to(context.job_dir.parent.parent))
            for path in run.artifacts
            if path.exists()
        ]
        if (
            report_path
            and str(report_path.relative_to(context.job_dir.parent.parent))
            not in artifacts
        ):
            artifacts.append(
                str(report_path.relative_to(context.job_dir.parent.parent))
            )
        return DatasetResult(
            job_id=context.job.id,
            backend=self.name,
            dataset=context.job.dataset,
            status="failed" if problems else "completed",
            primary_metric=primary,
            metrics=metrics,
            counts=ResultCounts(
                planned=context.plan.total,
                completed=num,
                scored=num,
                failed=failed,
            ),
            duration_seconds=run.duration_seconds,
            artifacts=artifacts,
            error="; ".join(problems) or None,
        )

    @staticmethod
    def _coverage_shortfall(context: RunContext, num: int) -> str | None:
        """Report scored samples short of the plan when the plan is a complete dataset."""
        planned = context.plan.total
        if num == 0:
            return "the report scored no samples"
        if planned is not None:
            # The plan already applies the limit and counts every repeat; the report counts the distinct samples
            # (or every repeat of them), so it may not fall below the plan's distinct samples. A dataset whose
            # size is unknown has no plan total and no coverage claim.
            distinct = planned // context.job.repeats
            if num < distinct:
                return f"the report scored {num} of {distinct} planned samples"
        return None

    @staticmethod
    def _bfcl_coverage_gap(report: dict[str, Any], num: int) -> str | None:
        """Describe missing or contradictory BFCL-v4 counts, or None when every subset is fully scored.

        The per-subset entries of the report are authoritative; a report that carries
        none is judged by its total sample count.
        """
        expected = _DATASET_COUNTS["bfcl_v4"]
        total = sum(expected.values())
        seen: dict[str, int] = {}
        # Each metric entry is a view of the same samples, so views are compared, never added together.
        for metric in report.get("metrics", []):
            listed: set[str] = set()
            for category in metric.get("categories", []):
                for subset in category.get("subsets", []):
                    name = str(subset.get("name", "")).lower()
                    if name not in expected:
                        continue
                    count = _whole_count(subset.get("num"))
                    if count is None:
                        return f"{name} has the sample count {subset.get('num')!r}"
                    # a second entry is a repeated total or another part of the subset: the report does not say
                    if name in listed:
                        return f"{name} is listed twice"
                    listed.add(name)
                    if seen.setdefault(name, count) != count:
                        return f"{name} is counted as both {seen[name]} and {count}"
        if seen:
            wrong = [
                f"{name} {seen.get(name, 0)}/{count}"
                for name, count in expected.items()
                if seen.get(name, 0) != count
            ]
            if wrong:
                return ", ".join(wrong)
        return None if num >= total else f"{num} of {total} rows scored"

    @staticmethod
    def _needle_grid_gap(job: JobConfig, report: dict[str, Any]) -> str | None:
        """Describe duplicate or missing cells of the planned (context length, depth, language) grid, or None.

        Each metric is one length and depth, named for them; a name that carries no coordinates stands for
        itself, so the cells are still counted.
        """
        lengths, depths = _needle_grid(job)
        subsets = [name.lower() for name in _subset_list(job) or ("english", "chinese")]
        cells: dict[str, set[Any]] = {name: set() for name in subsets}
        seen_lengths: set[int] = set()
        seen_depths: set[float] = set()
        for metric in report.get("metrics", []):
            name = str(metric.get("name", ""))
            match = _NEEDLE_CELL.search(name)
            cell: Any = name
            if match:
                cell = (int(match[1]), float(match[2]))
            listed = [
                str(subset.get("name", "")).lower()
                for category in metric.get("categories", [])
                for subset in category.get("subsets", [])
                if (_whole_count(subset.get("num")) or 0) > 0 and _finite(subset.get("score"))
            ]
            for subset in listed:
                if subset not in cells:
                    return f"a cell for the unplanned subset {subset!r}"
                if cell in cells[subset]:
                    return f"{subset} reports {name!r} twice"
                cells[subset].add(cell)
                if match:
                    seen_lengths.add(cell[0])
                    seen_depths.add(cell[1])
        if len(seen_lengths) > lengths or len(seen_depths) > depths:
            return (
                f"{len(seen_lengths)} context lengths and {len(seen_depths)} depths where "
                f"{lengths} and {depths} were planned"
            )
        planned = _planned_of(lengths * depths, job.limit)
        short = [f"{name} {len(found)}/{planned} cells" for name, found in cells.items() if len(found) < planned]
        return ", ".join(short) or None

    @staticmethod
    def _named_metrics(
        report: dict[str, Any], names: set[str]
    ) -> dict[str, float]:
        values: dict[str, float] = {}
        for metric in report.get("metrics", []):
            name = str(metric.get("name", "")).lower()
            if name.startswith("mean_"):
                name = name.removeprefix("mean_")
            score = metric.get("score")
            if name in names and _finite(score):
                values[name] = float(score)
        return values

    @staticmethod
    def _needle_haystack_metrics(
        report: dict[str, Any],
    ) -> tuple[float, int, dict[str, float]]:
        """Aggregate EvalScope's per-length/depth NIAH metrics.

        EvalScope 1.9 emits one metric for every generated grid point. Its
        top-level score is not the aggregate, and its top-level sample count may
        describe only one grid point. Weight the retained cells by their sample
        counts so the normalized run reflects every generated request.
        """
        weighted_score = 0.0
        total = 0
        subset_scores: dict[str, float] = {}
        subset_counts: dict[str, int] = {}
        for metric in report.get("metrics", []):
            metric_num = _whole_count(metric.get("num")) or 0
            metric_score = metric.get("score")
            if metric_num > 0 and _finite(metric_score):
                weighted_score += float(metric_score) * metric_num
                total += metric_num
            for category in metric.get("categories", []):
                for subset in category.get("subsets", []):
                    name = str(subset.get("name", "")).lower()
                    count = _whole_count(subset.get("num")) or 0
                    value = subset.get("score")
                    if not name or count <= 0 or not _finite(value):
                        continue
                    subset_scores[name] = subset_scores.get(name, 0.0) + float(value) * count
                    subset_counts[name] = subset_counts.get(name, 0) + count
        if total == 0:
            return 0.0, 0, {}
        breakdown = {
            f"{name}_accuracy": subset_scores[name] / subset_counts[name]
            for name in sorted(subset_scores)
            if subset_counts[name] > 0
        }
        return weighted_score / total, total, breakdown

    @staticmethod
    def _prediction_failures(job_dir: Path) -> list[dict[str, Any]]:
        """Locate EvalScope records that wrapped an inference exception as output.

        BFCL catches provider errors and serializes them into an assistant message,
        so its report still counts the sample and the outer task still succeeds.
        Audit the predictions to keep those infrastructure failures visible in the
        normalized result instead of silently treating them as model mistakes. This
        runs before sample retention prunes the records, so the count does not depend
        on the storage policy.
        """
        failures: list[dict[str, Any]] = []
        for path in sorted((job_dir / "predictions").glob("**/*.jsonl")):
            where = {"file": path.relative_to(job_dir).as_posix()}
            for number, line in enumerate(_jsonl_lines(path), start=1):
                if not line.strip():
                    continue
                verdict = EvalScopeBackend._classify_prediction(line)
                if verdict == "failed":
                    failures.append({**where, "line": number})
                elif verdict != "ok":
                    # a record that cannot be read is not evidence of a good answer: it counts, with its location
                    failures.append({**where, "line": number, "invalid": verdict})
        return failures

    @staticmethod
    def _classify_prediction(line: str) -> str:
        """"ok", "failed" (an inference exception EvalScope recorded as output), or why the record is unreadable.

        A failure is the backend's own error field, or BFCL's wrapper of a provider error: an assistant message
        whose content is a JSON object holding "error" (truthy) and "error_message". A model's ordinary
        structured answer that merely has such keys ({"error": false, ...}) is an answer.
        """
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            return "not JSON"
        if not isinstance(record, dict):
            return f"the record is a {type(record).__name__}, not an object"
        output = record.get("model_output")
        if output is None:
            output = {}
        if not isinstance(output, dict):
            return f"model_output is a {type(output).__name__}, not an object"
        if output.get("error") is not None:
            return "failed"
        choices = output.get("choices") or []
        if not isinstance(choices, list):
            return f"choices is a {type(choices).__name__}, not a list"
        try:
            content = choices[0]["message"]["content"] if choices else None
        except (KeyError, IndexError, TypeError):
            return "ok"
        if not isinstance(content, str):
            return "ok"
        try:
            wrapped = json.loads(content)
        except json.JSONDecodeError:
            return "ok"
        if (
            isinstance(wrapped, dict)
            and {"error", "error_message"} <= wrapped.keys()
            and wrapped["error"] not in (None, False, "", 0)
        ):
            return "failed"
        return "ok"

    def _report_dict(
        self, context: RunContext, raw: Any, since: float
    ) -> dict[str, Any]:
        if isinstance(raw, dict):
            candidate = raw.get(context.job.dataset)
            if isinstance(candidate, dict) and (
                "score" in candidate or "metrics" in candidate
            ):
                return candidate
            if raw.get("dataset_name") == context.job.dataset:
                return raw
        report_path = self._find_report_file(
            context.job_dir, context.job.dataset, since
        )
        if report_path is None:
            raise RuntimeError(
                f"EvalScope did not produce a report for {context.job.dataset} "
                "in this attempt (an older report in the job directory is not reused)"
            )
        return json.loads(report_path.read_text(encoding="utf-8"))

    @staticmethod
    def _find_report_file(root: Path, dataset: str, since: float) -> Path | None:
        """The report this attempt wrote: files older than its start are stale."""
        candidates = sorted(
            path
            for path in root.glob(f"reports/**/{dataset}.json")
            if path.stat().st_mtime >= since
        )
        return candidates[0] if candidates else None

    @staticmethod
    def _bfcl_metrics(report: dict[str, Any]) -> dict[str, float]:
        values: dict[str, float] = {}
        for metric in report.get("metrics", []):
            for category in metric.get("categories", []):
                for subset in category.get("subsets", []):
                    name = str(subset.get("name", "")).lower()
                    if name in _BFCL_AGGREGATES and _finite(subset.get("score")):
                        values[name] = float(subset["score"])
        return values

    @classmethod
    @contextmanager
    def _bfcl_environment(cls, job: JobConfig):
        env_name = (
            job.backend_args.get("serpapi_api_key_env")
            if job.dataset == "bfcl_v4"
            else None
        )
        if not env_name:
            yield
            return
        value = os.environ.get(str(env_name))
        with cls._serpapi_lock:
            old = os.environ.get("SERPAPI_API_KEY")
            if value:
                os.environ["SERPAPI_API_KEY"] = value
            try:
                yield
            finally:
                if old is None:
                    os.environ.pop("SERPAPI_API_KEY", None)
                else:
                    os.environ["SERPAPI_API_KEY"] = old

    @staticmethod
    def _holds_error(value: Any) -> bool:
        """Whether a review record carries an error: an "error" or "error_message" field with a value (a null or
        false one is none), or a traceback or exception text."""
        if isinstance(value, dict):
            for key, item in value.items():
                if key in ("error", "error_message") and item not in (None, False, "", 0):
                    return True
                if EvalScopeBackend._holds_error(item):
                    return True
            return False
        if isinstance(value, list):
            return any(EvalScopeBackend._holds_error(item) for item in value)
        if isinstance(value, str):
            lowered = value.lower()
            return "traceback" in lowered or "exception" in lowered
        return False

    @staticmethod
    def _apply_sample_retention(job_dir: Path, policy: str) -> None:
        if policy == "all":
            return
        for dirname in ("predictions", "reviews"):
            root = job_dir / dirname
            if not root.exists():
                continue
            if policy == "none":
                shutil.rmtree(root)
                continue
            for path in root.rglob("*.jsonl"):
                kept: list[str] = []
                for line in _jsonl_lines(path):
                    if dirname == "predictions":
                        # the classifier that counted the failures: an unreadable record is kept too
                        if line.strip() and EvalScopeBackend._classify_prediction(line) != "ok":
                            kept.append(line)
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        kept.append(line)
                        continue
                    if EvalScopeBackend._holds_error(record):
                        kept.append(line)
                if kept:
                    path.write_text("\n".join(kept) + "\n", encoding="utf-8")
                else:
                    path.unlink()
