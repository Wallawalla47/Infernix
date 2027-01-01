"""Lifecycle of infernix-serve children owned by a test or benchmark."""

import os
import signal
import subprocess
import sys


def start(command, **options) -> subprocess.Popen:
    # Ctrl+Break targets a group. Never broadcast it to the runner's console.
    if os.name == "nt":
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    return subprocess.Popen(command, **options)


def stop(process: subprocess.Popen, timeout: float = 90) -> None:
    """Give the server time to release CUDA resources before the next run."""
    if process.poll() is not None:
        return
    try:
        # Windows terminate() skips server teardown and can trigger nvlddmkm
        # event 153 even after the client has received its final response.
        process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGTERM)
        process.wait(timeout=timeout)
        return
    except (OSError, subprocess.TimeoutExpired) as error:
        if process.poll() is not None:
            return
        print(f"infernix-serve (pid {process.pid}) could not stop cleanly ({error}), forcing exit",
              file=sys.stderr)
    process.kill()
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"infernix-serve (pid {process.pid}) did not exit after being killed") from None
