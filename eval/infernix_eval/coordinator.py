from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from . import __version__
from .backends.base import RunContext
from .backends.registry import get_backend
from .config import AppConfig, ConfigError, JobConfig, TargetConfig, dump_config, load_config
from .events import EventSink, RunEvent
from .logging import close_logger, create_run_logger
from .progress import ProgressRenderer
from .result import DatasetResult, ResultCounts, _atomic_json, write_summary
from .secrets import ResolvedTarget, resolve_target


def _utc_compact() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# The packages whose versions a backend's results depend on, checked when a run resumes.
BACKEND_PACKAGES = {"evalscope": ("evalscope", "bfcl-eval", "soundfile")}


class _RunLock:
    """The operating system's exclusive lock on a run directory's lock file, held while one process works on the
    run; released when the process ends, however it ends."""

    def __init__(self, path: Path):
        self.path = path
        self._file = None

    def acquire(self) -> None:
        handle = self.path.open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            raise ConfigError(
                f"run directory {self.path.parent} is in use by another process"
            ) from None
        self._file = handle

    def release(self) -> None:
        if self._file is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self._file.seek(0)
                msvcrt.locking(self._file.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            self._file.close()
            self._file = None


def _load_reusable(path: Path, job: JobConfig) -> tuple[DatasetResult | None, str]:
    """A saved completed result this job may take instead of running, or why not: a damaged file, a result that
    is not completed or does not hold what a completed one holds, or one that is another job's (a copied or
    swapped file) is run again."""
    try:
        result = DatasetResult.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return None, f"{path.name} is unreadable ({type(exc).__name__})"
    if result.status != "completed":
        return None, f"its stored status is {result.status}"
    stored = (result.job_id, result.backend, result.dataset)
    if stored != (job.id, job.backend, job.dataset):
        return None, f"it holds the result of {stored}, not of {(job.id, job.backend, job.dataset)}"
    problem = _completion_problem(result, job)
    if problem:
        return None, f"it is marked completed but {problem}"
    return result, ""


def _completion_problem(result: DatasetResult, job: JobConfig) -> str | None:
    """What a saved "completed" result lacks. Every backend's completed result has a score, scored samples and no
    failed request; a planned total (unknown for some jobs) is covered, except by BFCL-v4, which is judged by
    its subsets."""
    counts = result.counts
    if not result.primary_metric or not _number(result.metrics.get(result.primary_metric)):
        return "it has no usable primary metric"
    if counts.failed:
        return f"it counts {counts.failed} failed request(s)"
    if not counts.scored or not counts.completed:
        return "it scored no samples"
    if job.dataset != "bfcl_v4" and counts.planned is not None and counts.scored < counts.planned // job.repeats:
        return f"it scored {counts.scored} of {counts.planned} planned samples"
    return None


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _endpoint(target: TargetConfig) -> str:
    """What a target's capacity belongs to: the server it addresses, whatever alias names it. Only the scheme and
    the host ignore case; a reverse proxy may send /ModelA/v1 and /modela/v1 to different servers (RX-1439)."""
    parts = urlsplit(target.base_url.rstrip("/"))
    credentials, at, host = parts.netloc.rpartition("@")
    return urlunsplit((parts.scheme.lower(), credentials + at + host.lower(), parts.path, parts.query, parts.fragment))


class TargetReservations:
    """Capacity per endpoint: aliases of one server share its budget."""

    def __init__(self, targets: dict[str, TargetConfig]):
        self._endpoint = {name: _endpoint(target) for name, target in targets.items()}
        self._capacities: dict[str, int] = {}
        for name, target in targets.items():
            self._capacities.setdefault(self._endpoint[name], target.max_concurrency)
        self._available = dict(self._capacities)
        self._condition = threading.Condition()

    def acquire(
        self, target: str | None, requested: int, cancel: threading.Event
    ) -> int:
        if target is None:
            return requested
        target = self._endpoint[target]
        with self._condition:
            while self._available[target] <= 0:
                if cancel.is_set():
                    raise InterruptedError(
                        "run cancelled while waiting for target capacity"
                    )
                self._condition.wait(timeout=0.2)
            grant = min(requested, self._available[target])
            self._available[target] -= grant
            return grant

    def release(self, target: str | None, granted: int) -> None:
        if target is None:
            return
        target = self._endpoint[target]
        with self._condition:
            self._available[target] += granted
            if self._available[target] > self._capacities[target]:
                raise RuntimeError(f"released too many slots for target {target}")
            self._condition.notify_all()


class RunState:
    def __init__(
        self,
        path: Path,
        run_id: str,
        jobs: tuple[JobConfig, ...],
        existing: dict | None = None,
    ):
        self.path = path
        self._lock = threading.Lock()
        self.data = existing or {
            "schema_version": 1,
            "run_id": run_id,
            "status": "running",
            "jobs": {job.id: {"status": "pending"} for job in jobs},
        }
        self.write()

    def update_job(self, job_id: str, **values: Any) -> None:
        with self._lock:
            self.data["jobs"].setdefault(job_id, {}).update(values)
            self._write_unlocked()

    def update_run(self, **values: Any) -> None:
        with self._lock:
            self.data.update(values)
            self._write_unlocked()

    def write(self) -> None:
        with self._lock:
            self._write_unlocked()

    def _write_unlocked(self) -> None:
        _atomic_json(self.path, self.data)


def validate_suite(config: AppConfig, suite_name: str, for_run: bool = False) -> None:
    suite = config.suite(suite_name)
    by_endpoint: dict[str, TargetConfig] = {}
    for name in sorted({job.target for job in suite.jobs if job.target is not None}):
        target_cfg = config.target(name)
        other = by_endpoint.setdefault(_endpoint(target_cfg), target_cfg)
        if other.max_concurrency != target_cfg.max_concurrency:
            raise ConfigError(
                f"targets {other.name} and {target_cfg.name} address one server but declare capacities "
                f"{other.max_concurrency} and {target_cfg.max_concurrency}: give them one"
            )
    for job in suite.jobs:
        target_cfg = config.target(job.target)
        target = (
            resolve_target(target_cfg)
            if for_run
            else (ResolvedTarget(target_cfg, None) if target_cfg is not None else None)
        )
        backend = get_backend(job.backend)
        backend.validate(job, target, for_run=for_run)
        if (
            target_cfg
            and job.max_concurrency
            and job.max_concurrency > target_cfg.max_concurrency
        ):
            raise ConfigError(
                f"job {job.id} max_concurrency {job.max_concurrency} exceeds target "
                f"{target_cfg.name} capacity {target_cfg.max_concurrency}"
            )


def plan_suite(
    config: AppConfig, suite_name: str, for_run: bool = False
) -> list[dict[str, Any]]:
    validate_suite(config, suite_name, for_run=for_run)
    plans = []
    for job in config.suite(suite_name).jobs:
        target_cfg = config.target(job.target)
        target = (
            resolve_target(target_cfg)
            if for_run
            else (ResolvedTarget(target_cfg, None) if target_cfg is not None else None)
        )
        plan = get_backend(job.backend).plan(job, target)
        requested = job.max_concurrency or (
            target_cfg.max_concurrency if target_cfg else 1
        )
        plans.append(
            {
                "job_id": job.id,
                "backend": job.backend,
                "dataset": job.dataset,
                "target": job.target,
                "requested_concurrency": requested,
                "total": plan.total,
                "unit": plan.unit,
                "subsets": list(plan.subsets),
                "supports_resume": plan.supports_resume,
                "requirements": list(plan.requirements),
                "warnings": list(plan.warnings),
            }
        )
    return plans


class Coordinator:
    def __init__(
        self,
        config: AppConfig,
        suite_name: str,
        cancel_event: threading.Event | None = None,
    ):
        self.config = config
        self.suite = config.suite(suite_name)
        self.suite_name = suite_name
        self.cancel_event = cancel_event or threading.Event()

    def run(self, resume_dir: Path | None = None) -> Path:
        validate_suite(self.config, self.suite_name, for_run=True)
        fingerprint = self.config.fingerprint(self.suite_name)
        if resume_dir is None:
            base_id = f"{_utc_compact()}-{fingerprint[:8]}"
            runs = Path(self.config.runtime.runs_dir).resolve()
            runs.mkdir(parents=True, exist_ok=True)
            suffix = 0
            while True:
                # the directory itself is the reservation: of two equal runs, one creates it and the other
                # takes the next suffix
                run_id = base_id if suffix == 0 else f"{base_id}-{suffix}"
                run_dir = runs / run_id
                try:
                    run_dir.mkdir()
                    break
                except FileExistsError:
                    suffix += 1
        else:
            run_dir = resume_dir.resolve()
            run_id = None
        # One process works on a run directory at a time: a second resume would read the same pending jobs and
        # write the same results. The lock is the operating system's, so a crashed run leaves none behind.
        lock = _RunLock(run_dir / "run.lock")
        lock.acquire()
        try:
            return self._run_locked(run_dir, run_id, fingerprint, resume_dir is not None)
        finally:
            lock.release()

    def _run_locked(
        self, run_dir: Path, run_id: str | None, fingerprint: str, resuming: bool
    ) -> Path:
        if not resuming:
            dump_config(self.config, run_dir / "effective-config.yaml")
            state_existing = None
            manifest = self._make_manifest(run_id, fingerprint)
            _atomic_json(run_dir / "manifest.json", manifest)
        else:
            manifest = json.loads(
                (run_dir / "manifest.json").read_text(encoding="utf-8")
            )
            if manifest.get("config_fingerprint") != fingerprint:
                raise ConfigError(
                    "resume configuration fingerprint mismatch: "
                    f"stored={manifest.get('config_fingerprint')} current={fingerprint}"
                )
            self._check_backend_versions(manifest)
            run_id = manifest["run_id"]
            state_existing = json.loads(
                (run_dir / "state.json").read_text(encoding="utf-8")
            )
            state_existing["status"] = "running"
            state_existing.pop("finished_at", None)  # the previous attempt's end is not this one's

        jobs_dir = run_dir / "backends"
        jobs_dir.mkdir(exist_ok=True)
        logger = create_run_logger(run_dir)
        renderer = None
        events = None
        try:
            used_target_names = {
                job.target for job in self.suite.jobs if job.target is not None
            }
            resolved_targets = {
                name: resolve_target(self.config.targets[name])
                for name in used_target_names
            }
            secrets = [
                target.api_key
                for target in resolved_targets.values()
                if target and target.api_key
            ]
            secrets.extend(_configured_backend_secrets(self.suite.jobs))
            renderer = ProgressRenderer(
                enabled=self.config.runtime.progress.enabled,
                heartbeat_seconds=self.config.runtime.progress.heartbeat_seconds,
                refresh_seconds=self.config.runtime.progress.refresh_seconds,
            )
            events = EventSink(run_dir / "events.jsonl", logger, renderer, secrets)
            state = RunState(
                run_dir / "state.json", run_id, self.suite.jobs, state_existing
            )
            reservations = TargetReservations(
                {name: self.config.targets[name] for name in used_target_names}
            )
            events.emit(
                RunEvent(
                    kind="run_start",
                    run_id=run_id,
                    completed=0,
                    total=len(self.suite.jobs),
                    unit="jobs",
                    message=f"suite={self.suite_name}",
                )
            )
        except BaseException:
            # what startup acquired is released before the failure leaves: the heartbeat and the display of a
            # run that never began must not outlive it
            if events is not None:
                events.close()
            elif renderer is not None:
                renderer.close()
            close_logger(logger)
            raise

        results_by_id: dict[str, DatasetResult] = {}
        runnable: list[JobConfig] = []
        try:
            for job in self.suite.jobs:
                saved = state.data["jobs"].get(job.id, {})
                result_path = jobs_dir / job.id / "job-result.json"
                reused = None
                if saved.get("status") == "completed" and result_path.exists():
                    reused, why = _load_reusable(result_path, job)
                    if reused is None:
                        events.emit(
                            RunEvent(
                                kind="retry",
                                run_id=run_id,
                                job_id=job.id,
                                message=f"saved result not reused, the job runs again: {why}",
                                level="warning",
                            )
                        )
                if reused is not None:
                    results_by_id[job.id] = reused
                    events.emit(
                        RunEvent(
                            kind="job_skipped",
                            run_id=run_id,
                            job_id=job.id,
                            message="already completed",
                        )
                    )
                else:
                    runnable.append(job)
            pool = ThreadPoolExecutor(max_workers=self.config.runtime.max_parallel_jobs)
            abandoned = False
            try:
                futures = {
                    pool.submit(
                        self._run_job,
                        job,
                        run_id,
                        jobs_dir,
                        resolved_targets.get(job.target) if job.target else None,
                        reservations,
                        state,
                        events,
                        resuming,
                    ): job
                    for job in runnable
                }
                pending = set(futures)
                while pending:
                    # a wait with a timeout: an untimed wait cannot be interrupted on Windows
                    done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                    for future in done:
                        job = futures[future]
                        try:
                            results_by_id[job.id] = future.result()
                        except InterruptedError as exc:
                            self.cancel_event.set()
                            results_by_id[job.id] = self._failed_result(
                                job, "cancelled", events.redact_text(str(exc))
                            )
                        except Exception as exc:
                            results_by_id[job.id] = self._failed_result(
                                job, "failed", events.redact_text(str(exc))
                            )
            except KeyboardInterrupt:
                # The second interrupt: a backend call that never looks at the cancellation flag is not waited
                # for. The run is recorded as cancelled; a resume repeats the jobs that did not finish.
                abandoned = True
                self.cancel_event.set()
                try:
                    state.update_run(
                        status="cancelled", finished_at=datetime.now(timezone.utc).isoformat()
                    )
                except Exception:  # noqa: BLE001 - the interrupt, not this record, is what propagates
                    pass
                raise
            finally:
                pool.shutdown(wait=not abandoned, cancel_futures=abandoned)
            ordered = [results_by_id[job.id] for job in self.suite.jobs]
            if self.cancel_event.is_set():
                final_status = "cancelled"
            elif all(result.status == "completed" for result in ordered):
                final_status = "completed"
            elif any(result.status == "completed" for result in ordered):
                final_status = "partial"
            else:
                final_status = "failed"
            write_summary(run_dir, run_id, final_status, ordered)
            state.update_run(
                status=final_status, finished_at=datetime.now(timezone.utc).isoformat()
            )
            events.emit(
                RunEvent(
                    kind="run_end",
                    run_id=run_id,
                    completed=len(ordered),
                    total=len(ordered),
                    unit="jobs",
                    message=final_status,
                )
            )
        finally:
            events.close()
            close_logger(logger)
        return run_dir

    def _run_job(
        self,
        job: JobConfig,
        run_id: str,
        jobs_dir: Path,
        target: ResolvedTarget | None,
        reservations: TargetReservations,
        state: RunState,
        events: EventSink,
        resume: bool,
    ) -> DatasetResult:
        target_cfg = target.config if target else None
        requested = job.max_concurrency or (
            target_cfg.max_concurrency if target_cfg else 1
        )
        job_dir = jobs_dir / job.id
        granted: int | None = None
        started = time.monotonic()
        plan = None  # None until planning succeeds: a planning failure is recorded without counts
        try:
            backend = get_backend(job.backend)
            plan = backend.plan(job, target)
            # Everything after the acquisition is inside the release guard.
            granted = reservations.acquire(job.target, requested, self.cancel_event)
            if self.cancel_event.is_set():
                raise InterruptedError("run cancelled before the job was dispatched")
            job_dir.mkdir(parents=True, exist_ok=True)
            context = RunContext(
                run_id=run_id,
                job=job,
                job_dir=job_dir,
                target=target,
                granted_concurrency=granted,
                cancel_event=self.cancel_event,
                resume=resume,
                plan=plan,
                sample_retention=self.config.runtime.sample_retention,
            )
            state.update_job(
                job.id,
                status="running",
                error=None,
                granted_concurrency=granted,
                started_at=datetime.now(timezone.utc).isoformat(),
                finished_at=None,  # a restarted job carries nothing of its previous attempt's end or verdict
                result=None,
            )
            events.emit(
                RunEvent(
                    kind="job_start",
                    run_id=run_id,
                    job_id=job.id,
                    phase="planning",
                    completed=0,
                    total=plan.total,
                    unit=plan.unit,
                    message=f"backend={job.backend} dataset={job.dataset} concurrency={granted}",
                )
            )
            started = time.monotonic()
            context.identity = self._identity(backend, job, target)
            try:
                backend_run = backend.run(context, events)
                result = backend.normalize(context, backend_run)
            except Exception:
                # A failed or cancelled attempt is checked too, or a resume could not use what it predicted.
                try:
                    self._close_identity(backend, job, target, context, events)
                except Exception:  # noqa: BLE001 - the attempt's own failure is what is reported
                    pass
                raise
            result.identity = self._close_identity(backend, job, target, context, events)
            if result.error:
                result.error = events.redact_text(result.error)
            _atomic_json(job_dir / "job-result.json", result.to_dict())
            state.update_job(
                job.id,
                status=result.status,
                error=result.error,
                finished_at=datetime.now(timezone.utc).isoformat(),
                result=str((job_dir / "job-result.json").relative_to(jobs_dir.parent)),
            )
            events.emit(
                RunEvent(
                    kind="job_end" if result.status == "completed" else "job_failed",
                    run_id=run_id,
                    job_id=job.id,
                    phase="reporting",
                    completed=result.counts.completed,
                    total=plan.total,
                    unit=plan.unit,
                    message=result.status
                    if result.status == "completed"
                    else f"{result.status}: {result.error}",
                    level="info" if result.status == "completed" else "error",
                )
            )
            return result
        except InterruptedError:
            result = self._failed_result(
                job,
                "cancelled",
                "run cancelled",
                plan.total if plan is not None else None,
                time.monotonic() - started,
            )
            _atomic_json(job_dir / "job-result.json", result.to_dict())
            state.update_job(
                job.id,
                status="cancelled",
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
            events.emit(
                RunEvent(
                    kind="job_cancelled",
                    run_id=run_id,
                    job_id=job.id,
                    message="cancelled",
                    level="warning",
                )
            )
            return result
        except Exception as exc:
            error = events.redact_text(str(exc))
            result = self._failed_result(
                job,
                "failed",
                error if plan is not None else f"planning failed: {error}",
                plan.total if plan is not None else None,
                time.monotonic() - started,
            )
            _atomic_json(job_dir / "job-result.json", result.to_dict())
            state.update_job(
                job.id,
                status="failed",
                error=result.error,
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
            events.emit(
                RunEvent(
                    kind="job_failed",
                    run_id=run_id,
                    job_id=job.id,
                    message=result.error or error,
                    level="error",
                )
            )
            return result
        finally:
            if granted is not None:
                reservations.release(job.target, granted)

    def _check_backend_versions(self, manifest: dict[str, Any]) -> None:
        """A resume may not blend results of other backend package versions (README: resume rejects a changed
        backend version); a fresh run is the way to measure with the new ones."""
        recorded = manifest.get("packages", {})
        changed = []
        for name in sorted(
            {
                package
                for job in self.suite.jobs
                for package in BACKEND_PACKAGES.get(job.backend, ())
            }
        ):
            current = _package_version(name)
            if recorded.get(name) != current:
                changed.append(f"{name} {recorded.get(name)} -> {current}")
        if changed:
            raise ConfigError(
                "resume backend version mismatch: " + "; ".join(changed) + " (start a new run)"
            )

    def _close_identity(
        self,
        backend: Any,
        job: JobConfig,
        target: ResolvedTarget | None,
        context: RunContext,
        events: EventSink,
    ) -> str | None:
        """The attempt's verified identity, or None. The model behind the alias may have been replaced while the
        job ran: the identity stands for the attempt only if it is the same after it."""
        before = context.identity
        after = self._identity(backend, job, target)
        if before != after:
            events.emit(
                RunEvent(
                    kind="retry",
                    run_id=context.run_id,
                    job_id=job.id,
                    message=f"model identity changed during the job ({before!r} -> {after!r}): "
                    "its result is unverified",
                    level="warning",
                )
            )
            backend.discard_resume_cache(context)
            return None
        if before is not None:
            backend.confirm_resume_cache(context)
        return before

    @staticmethod
    def _identity(
        backend: Any, job: JobConfig, target: ResolvedTarget | None
    ) -> str | None:
        """Live model identity for provenance; None whenever it cannot be verified."""
        try:
            return backend.identify(job, target)
        except Exception:
            return None

    def _failed_result(
        self,
        job: JobConfig,
        status: str,
        error: str,
        planned: int | None = None,
        duration: float = 0.0,
    ) -> DatasetResult:
        return DatasetResult(
            job_id=job.id,
            backend=job.backend,
            dataset=job.dataset,
            status=status,
            primary_metric=None,
            metrics={},
            counts=ResultCounts(planned=planned, failed=1),
            duration_seconds=duration,
            error=error,
        )

    def _make_manifest(self, run_id: str, fingerprint: str) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "run_id": run_id,
            "suite": self.suite_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "config_fingerprint": fingerprint,
            "framework_version": __version__,
            "python": sys.version,
            "platform": platform.platform(),
            "hostname": platform.node(),
            "repository": _git_identity(),
            "packages": {
                name: _package_version(name)
                for name in ("evalscope", "bfcl-eval", "soundfile", "PyYAML", "rich")
            },
            "sample_retention": self.config.runtime.sample_retention,
            "targets": {
                name: {
                    "protocol": target.protocol,
                    "base_url": target.base_url,
                    "model": target.model,
                    "api_key_env": target.api_key_env,
                    "max_concurrency": target.max_concurrency,
                    "provenance": target.provenance,
                }
                for name, target in self.config.targets.items()
            },
        }


def load_resume_config(run_dir: Path) -> tuple[AppConfig, str]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    return load_config(run_dir / "effective-config.yaml"), manifest["suite"]


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _git_identity() -> dict[str, Any]:
    try:
        root = Path(__file__).resolve().parents[2]
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                text=True,
                capture_output=True,
                check=True,
            ).stdout.strip()
        )
        return {"commit": commit, "dirty": dirty}
    except Exception:
        return {"commit": None, "dirty": None}


def _configured_backend_secrets(jobs: tuple[JobConfig, ...]) -> list[str]:
    values: list[str] = []
    for job in jobs:
        for key, env_name in job.backend_args.items():
            if key.endswith("_env") and isinstance(env_name, str):
                value = os.environ.get(env_name)
                if value:
                    values.append(value)
    return values
