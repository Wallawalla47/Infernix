from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..config import JobConfig
from ..events import EventSink
from ..result import DatasetResult
from ..secrets import ResolvedTarget


class BackendDependencyError(RuntimeError):
    """Raised when a configured backend dependency is absent or incompatible."""


@dataclass(frozen=True)
class WorkPlan:
    total: int | None
    unit: str = "samples"
    subsets: tuple[str, ...] = ()
    supports_resume: bool = False
    requirements: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass
class RunContext:
    run_id: str
    job: JobConfig
    job_dir: Path
    target: ResolvedTarget | None
    granted_concurrency: int
    cancel_event: threading.Event
    resume: bool
    plan: WorkPlan
    sample_retention: str = "all"
    # Live identity of the model behind the target when the attempt starts (None: not verifiable).
    identity: str | None = None
    # Set only after the attempt owns its working prediction files, including on resume.
    resume_cache_ready: bool = False


@dataclass
class BackendRun:
    started_monotonic: float
    finished_monotonic: float
    raw_result: Any
    artifacts: list[Path] = field(default_factory=list)
    # Wall-clock start of this attempt: a report file older than it was not produced by it.
    started_wall: float = 0.0
    # Failed requests audited from the backend's own records before any retention pruning.
    prediction_failures: int = 0

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.finished_monotonic - self.started_monotonic)


class EvaluationBackend(Protocol):
    name: str

    def validate(
        self, job: JobConfig, target: ResolvedTarget | None, for_run: bool = False
    ) -> None: ...
    def plan(self, job: JobConfig, target: ResolvedTarget | None) -> WorkPlan: ...
    def run(self, context: RunContext, events: EventSink) -> BackendRun: ...
    def normalize(self, context: RunContext, run: BackendRun) -> DatasetResult: ...
    def identify(self, job: JobConfig, target: ResolvedTarget | None) -> str | None:
        """Live identity of the model behind the target, or None when it cannot be verified."""
        ...
    def confirm_resume_cache(self, context: RunContext) -> None:
        """The model behind the target was the same, verified one before and after the attempt, however the
        attempt ended: what the backend kept to resume from may be continued from. An attempt that is never
        confirmed (the process was killed) must not be."""
        ...
    def discard_resume_cache(self, context: RunContext) -> None:
        """The model behind the target changed while the job ran: whatever the backend kept to resume from was
        not made by the identity it recorded, so a later resume must not continue from it."""
        ...
