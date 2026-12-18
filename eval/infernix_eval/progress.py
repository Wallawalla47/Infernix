from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass

from .events import RunEvent


_TERMINAL = {"job_end", "job_failed", "job_cancelled", "job_skipped", "run_end"}
# Progress is kept per ("job", id) and, apart from every job id a user may choose, for the run as a whole.
_OVERALL = ("overall", None)


def _key(event: RunEvent) -> tuple:
    return _OVERALL if event.job_id is None else ("job", event.job_id)


@dataclass
class _PlainState:
    last_print: float = 0.0
    started: float = 0.0
    last_event: RunEvent | None = None  # the latest progress known: what a heartbeat reports
    active: bool = True


class ProgressRenderer:
    """Render structured progress with Rich on a TTY and heartbeats otherwise."""

    CLOSE_WAIT_SECONDS = 5.0

    def __init__(
        self,
        enabled: bool,
        heartbeat_seconds: float,
        refresh_seconds: float = 1.0,
        stream=None,
    ):
        self.enabled = enabled
        self.heartbeat_seconds = heartbeat_seconds
        self.stream = stream or sys.stderr
        self._lock = threading.Lock()
        self._plain: dict[str, _PlainState] = {}
        self._rich = None
        self._tasks: dict[tuple, int] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if enabled and getattr(self.stream, "isatty", lambda: False)():
            from rich.console import Console
            from rich.progress import (
                BarColumn,
                MofNCompleteColumn,
                Progress,
                SpinnerColumn,
                TaskProgressColumn,
                TextColumn,
                TimeElapsedColumn,
                TimeRemainingColumn,
            )

            self._rich = Progress(
                SpinnerColumn(),
                TextColumn("[bold]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                console=Console(file=self.stream),
                refresh_per_second=max(0.25, min(10.0, 1.0 / refresh_seconds)),
            )
            self._rich.start()
        elif enabled and heartbeat_seconds > 0:
            # a job that sends no event for a long time (one slow first sample) still gets its heartbeat
            self._thread = threading.Thread(target=self._beat, name="eval-heartbeat", daemon=True)
            self._thread.start()

    def _beat(self) -> None:
        tick = max(0.01, self.heartbeat_seconds / 4)
        while not self._stop.wait(tick):
            # The lines are chosen under the lock and written outside it: a display that blocks (an unread pipe)
            # must not keep the lock that close() and handle() need.
            with self._lock:
                now = time.monotonic()
                lines = [
                    self._format(state.last_event, state, now)
                    for state in self._plain.values()
                    if state.active
                    and state.last_event is not None
                    and now - state.last_print >= self.heartbeat_seconds
                ]
            try:
                for line in lines:
                    self._write(line)
            except Exception:  # noqa: BLE001 - the display is gone: the heartbeat ends with it
                return

    def handle(self, event: RunEvent) -> None:
        if not self.enabled:
            return
        with self._lock:
            if self._rich is not None:
                self._handle_rich(event)
                return
            line = self._handle_plain(event)
        if line is not None:
            self._write(line)

    def _handle_rich(self, event: RunEvent) -> None:
        job = _key(event)
        if event.job_id is None:
            description = "overall"
        else:
            description = f"{event.job_id} [{event.phase or event.kind}]"
        task_id = self._tasks.get(job)
        if task_id is None:
            total = event.total if event.total is not None else None
            task_id = self._rich.add_task(description, total=total)
            self._tasks[job] = task_id
        kwargs = {"description": description}
        if event.total is not None:
            kwargs["total"] = event.total
        if event.completed is not None:
            kwargs["completed"] = event.completed
        if event.kind in {"job_end", "job_failed", "job_cancelled", "job_skipped"}:
            task = self._rich.tasks[task_id]
            if task.total is None:
                kwargs["total"] = max(task.completed, 1)
                kwargs["completed"] = max(task.completed, 1)
        self._rich.update(task_id, **kwargs)
        if event.job_id is not None and event.kind in {
            "job_end",
            "job_failed",
            "job_cancelled",
            "job_skipped",
        }:
            overall = self._tasks.get(_OVERALL)
            if overall is not None:
                self._rich.advance(overall, 1)

    def _handle_plain(self, event: RunEvent) -> str | None:
        now = time.monotonic()
        state = self._plain.setdefault(_key(event), _PlainState())
        if state.started == 0.0:
            state.started = now
        state.last_event = event
        state.active = event.kind not in _TERMINAL
        important = event.kind in {
            "run_start",
            "run_end",
            "job_start",
            "job_end",
            "job_failed",
            "job_cancelled",
            "job_skipped",
            "retry",
        }
        if not important and now - state.last_print < self.heartbeat_seconds:
            return None
        return self._format(event, state, now)

    def _write(self, line: str) -> None:
        self.stream.write(line + "\n")
        self.stream.flush()

    def _format(self, event: RunEvent, state: _PlainState, now: float) -> str:
        state.last_print = now
        count = ""
        if event.completed is not None:
            count = f" {event.completed}/{event.total if event.total is not None else '?'} {event.unit or ''}"
        elapsed = max(0.0, now - state.started)
        timing = f" elapsed={elapsed:.1f}s"
        if event.completed and elapsed > 0:
            rate = event.completed / elapsed
            timing += f" rate={rate:.2f}/{event.unit or 'unit'}/s"
            if event.total is not None and event.total >= event.completed:
                timing += f" eta={(event.total - event.completed) / rate:.1f}s"
        return f"[{event.timestamp}] [{event.job_id or 'overall'}] {event.phase or event.kind}{count}{timing} {event.message}".rstrip()

    def close(self) -> None:
        """Stop the heartbeat and the live display; each wait is bounded, so a display that no longer accepts
        output cannot hold the run's shutdown."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.CLOSE_WAIT_SECONDS)
            self._thread = None
        if not self._lock.acquire(timeout=self.CLOSE_WAIT_SECONDS):
            return
        try:
            rich, self._rich = self._rich, None
        finally:
            self._lock.release()
        if rich is not None:
            stopper = threading.Thread(target=rich.stop, name="eval-progress-stop", daemon=True)
            stopper.start()
            stopper.join(timeout=self.CLOSE_WAIT_SECONDS)
