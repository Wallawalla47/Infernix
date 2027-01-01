"""Lifecycle of infernix-serve children owned by a test or benchmark."""

import json
import os
from pathlib import Path
import time
import signal
import subprocess
import sys

from tools import gpu_session


def start(command, **options) -> subprocess.Popen:
    # Ctrl+Break targets a group. Never broadcast it to the runner's console.
    if os.name == "nt":
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    with gpu_session.child_options() as lease:
        return subprocess.Popen(command, **options, **lease)


def stop(process: subprocess.Popen, timeout: float = 90, *, log: Path | None = None,
         require_clean: bool = False) -> dict:
    """Record owned-process exit separately from the outcome of measured requests."""
    original = sys.exception()
    started = time.monotonic()
    receipt = dict(pid=process.pid, status="failed", clean=False, forced=False, returncode=None,
                   signal=None, timeout_seconds=timeout)
    try:
        try:
            code = process.poll()
            if code is not None:
                receipt.update(status="already_exited", returncode=code)
            else:
                sig = signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGTERM
                receipt["signal"] = sig.name
                try:
                    process.send_signal(sig)
                    code = process.wait(timeout=timeout)
                    clean = code == 0 or (os.name != "nt" and code == -sig)
                    receipt.update(status="signalled", clean=clean, returncode=code)
                except (OSError, subprocess.TimeoutExpired) as error:
                    receipt.update(status="timeout" if isinstance(error, subprocess.TimeoutExpired)
                                   else "signal_failed", error=str(error))
                    code = process.poll()
                    if code is None:
                        receipt["forced"] = True
                        print(f"infernix-serve (pid {process.pid}) forcing exit after {error}", file=sys.stderr)
                        process.kill()
                        try:
                            code = process.wait(timeout=60)
                        except subprocess.TimeoutExpired:
                            receipt["status"] = "still_running"
                            raise RuntimeError(f"infernix-serve (pid {process.pid}) did not exit after being killed") from None
                    receipt["returncode"] = code
        finally:
            receipt["elapsed_seconds"] = time.monotonic() - started
            if log is not None:
                with Path(str(log) + ".shutdown.jsonl").open("a", encoding="utf-8") as out:
                    print(json.dumps(receipt), file=out)
        if require_clean and not receipt["clean"]:
            raise RuntimeError(f"unqualified server shutdown: {receipt}")
    except Exception as error:
        if original is None:
            raise
        original.add_note(f"server cleanup failed: {error}")
    return receipt
