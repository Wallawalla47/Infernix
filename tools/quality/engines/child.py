"""The line protocol of a native engine child (Strata, Basalt): READY after load, then one DONE or ERR line per GEN
request, QUIT to finish. Each phase has one deadline, which covers writing its request as well as reading the
answer: a child that stays alive but says nothing, keeps printing other lines, or stops reading its input fails the
phase instead of stopping the campaign, and the child is always reaped; its exit status is part of the result."""

from __future__ import annotations

import queue
import subprocess
import threading
import time
from pathlib import Path


class ChildFailed(RuntimeError):
    """The child did not follow the protocol or did not finish cleanly."""


class Child:
    def __init__(self, command: list[str], stderr_path: Path, name: str, **popen_args) -> None:
        self.name, self.stderr_path = name, stderr_path
        self._err = stderr_path.open("w", encoding="utf-8")
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err,
                                            text=True, bufsize=1, **popen_args)
        except BaseException:
            self._err.close()
            raise
        self._lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        try:
            for line in self.process.stdout:
                self._lines.put(line)
        finally:
            self._lines.put(None)  # the pipe closed

    def _silent(self, phase: str, timeout: float) -> ChildFailed:
        return ChildFailed(f"{self.name} answered nothing for {timeout:g} s during {phase}; see {self.stderr_path}")

    def read_until(self, prefixes: tuple[str, ...], phase: str, timeout: float,
                   deadline: float | None = None) -> str:
        """The first stdout line starting with one of `prefixes`; ChildFailed when the child ends or the phase's
        `timeout` (from now, or the `deadline` already set for the phase) passes first. Other lines the child prints
        meanwhile do not extend the phase (RX-718)."""
        if deadline is None:
            deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise self._silent(phase, timeout)
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty:
                raise self._silent(phase, timeout) from None
            if line is None:
                self._lines.put(None)
                raise ChildFailed(f"{self.name} ended during {phase} (exit {self.process.poll()}); "
                                  f"see {self.stderr_path}")
            if line.startswith(prefixes):
                return line.strip()

    def _write(self, line: str, phase: str, timeout: float, deadline: float) -> None:
        """Write one line before `deadline`. A child that stops reading would block the write once its input pipe is
        full (RX-824): the write runs beside this thread, and the child is killed when the deadline passes first."""
        failure: list[BaseException] = []

        def write() -> None:
            try:
                self.process.stdin.write(line + "\n")
                self.process.stdin.flush()
            except BaseException as error:  # noqa: BLE001 - handed to the caller
                failure.append(error)

        writer = threading.Thread(target=write, daemon=True)
        writer.start()
        writer.join(max(0.0, deadline - time.monotonic()))
        if writer.is_alive():
            self.stop()  # closes the pipe under the blocked write, which then ends
            writer.join()
            raise ChildFailed(f"{self.name} took no input for {timeout:g} s during {phase} (killed); "
                              f"see {self.stderr_path}")
        if failure:
            if isinstance(failure[0], OSError):
                raise ChildFailed(f"{self.name} ended during {phase} (exit {self.process.poll()}); "
                                  f"see {self.stderr_path}") from None
            raise failure[0]

    def send(self, line: str, phase: str = "a request", timeout: float = 600.0) -> None:
        self._write(line, phase, timeout, time.monotonic() + timeout)

    def request(self, line: str, prefixes: tuple[str, ...], phase: str, timeout: float) -> str:
        """Send `line`, then read its answer: one `timeout` for both."""
        deadline = time.monotonic() + timeout
        self._write(line, phase, timeout, deadline)
        return self.read_until(prefixes, phase, timeout, deadline)

    def stop(self) -> None:
        """Kill the child if it is still running and reap it."""
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self._err.close()

    def finish(self, grace: float = 600.0) -> None:
        """QUIT, then require a clean exit within `grace` seconds (writing QUIT included)."""
        deadline = time.monotonic() + grace
        try:
            self._write("QUIT", "QUIT", grace, deadline)
        except ChildFailed:
            # A write that used the whole grace has had the child killed: that is the failure. Otherwise its input
            # closed (it may close it after its last answer, as it exits): its exit within the same grace says whether
            # it finished, not the failed write, and one that does not exit is killed below (RX-1383).
            if time.monotonic() >= deadline:
                raise
        try:
            self.process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            self.stop()
            raise ChildFailed(f"{self.name} did not exit {grace:g} s after QUIT (killed)") from None
        code = self.process.wait()
        self._err.close()
        if code != 0:
            raise ChildFailed(f"{self.name} exited {code} after QUIT; see {self.stderr_path}")
