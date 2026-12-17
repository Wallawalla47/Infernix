"""The line protocol of a native engine child (Strata, Basalt): READY after load, then one DONE or ERR line per GEN
request, QUIT to finish. Reads have a deadline, so a child that stays alive but says nothing fails its phase instead of
stopping the campaign, and the child is always reaped; its exit status is part of the result."""

from __future__ import annotations

import queue
import subprocess
import threading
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

    def read_until(self, prefixes: tuple[str, ...], phase: str, timeout: float) -> str:
        """The first stdout line starting with one of `prefixes`; ChildFailed when the child ends or stays silent
        for `timeout` seconds."""
        while True:
            try:
                line = self._lines.get(timeout=timeout)
            except queue.Empty:
                raise ChildFailed(f"{self.name} answered nothing for {timeout:g} s during {phase}; "
                                  f"see {self.stderr_path}") from None
            if line is None:
                self._lines.put(None)
                raise ChildFailed(f"{self.name} ended during {phase} (exit {self.process.poll()}); "
                                  f"see {self.stderr_path}")
            if line.startswith(prefixes):
                return line.strip()

    def send(self, line: str) -> None:
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()

    def stop(self) -> None:
        """Kill the child if it is still running and reap it."""
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self._err.close()

    def finish(self, grace: float = 600.0) -> None:
        """QUIT, then require a clean exit within `grace` seconds."""
        try:
            self.send("QUIT")
            self.process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            self.stop()
            raise ChildFailed(f"{self.name} did not exit {grace:g} s after QUIT (killed)") from None
        except OSError:
            pass  # the pipe is gone: the exit status below says why
        code = self.process.wait()
        self._err.close()
        if code != 0:
            raise ChildFailed(f"{self.name} exited {code} after QUIT; see {self.stderr_path}")
