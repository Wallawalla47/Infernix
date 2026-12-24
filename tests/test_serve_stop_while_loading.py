"""infernix-serve ends on SIGTERM and SIGINT while it starts, as an ordinary process and as process 1 of a container.

    python tests/test_serve_stop_while_loading.py SERVE_EXE    (Linux; exit 77 skips)

Before the server listens nothing handles a stop, so the signal's default action has to end the process. The kernel gives
process 1 of a PID namespace, which is what the README's Docker command makes of the server, no default action: `docker
stop` and Ctrl+C did nothing while a model loaded. The start is held where it opens --log-file, a pipe nobody reads: after
the signals are routed and before anything needs a GPU.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

START_SECONDS = 30  # until the process has routed the signals
STOP_SECONDS = 10   # from the signal to its end
UNSHARE = ["unshare", "--user", "--map-root-user", "--pid", "--fork", "--kill-child"]


def write_artifact(path: Path) -> None:
    """An artifact as far as the options are checked against it: a text component that names its architecture."""
    from tools.artifact.schema import TensorSpec
    from tools.artifact.writer import ArtifactWriter

    with ArtifactWriter(path, [TensorSpec("matrix", (2, 2), "bf16", "contiguous_le_v1")],
                        components={"text": {"config": {"architectures": ["Qwen3_5ForCausalLM"]}}},
                        bindings={"whole": {"object": "matrix"}}) as writer:
        writer.write_object("matrix", bytes(8))


def server_pid(started: subprocess.Popen, serve: str) -> int | None:
    """The server's process id: the started process, or the one unshare forked."""
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            parent = int((entry / "stat").read_text().rsplit(")", 1)[1].split()[1])
            program = (entry / "cmdline").read_bytes().split(b"\0", 1)[0]
        except (OSError, IndexError, ValueError):
            continue
        if program == os.fsencode(serve) and started.pid in (int(entry.name), parent):
            return int(entry.name)
    return None


def routes_signals(pid: int) -> bool:
    """Whether its main thread blocks both signals, which then wait for the thread that takes them."""
    try:
        blocked = next(line for line in Path(f"/proc/{pid}/status").read_text().splitlines() if line.startswith("SigBlk:"))
    except (OSError, StopIteration):
        return False
    mask = int(blocked.split()[1], 16)
    return all(mask >> (number - 1) & 1 for number in (signal.SIGTERM, signal.SIGINT))


def ended_with(serve: str, artifact: Path, pipe: Path, number: signal.Signals, first: bool) -> int | str:
    """The status the server ends with when the signal reaches it during its start, or what went wrong."""
    command = [serve, str(artifact), "--log-file", str(pipe)]
    started = subprocess.Popen([*UNSHARE, *command] if first else command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    pid = None
    try:
        deadline = time.monotonic() + START_SECONDS
        while time.monotonic() < deadline and started.poll() is None:
            pid = server_pid(started, serve)
            if pid is not None and routes_signals(pid):
                break
            time.sleep(0.05)
        else:
            return "the server did not get as far as opening its log file"
        os.kill(pid, number)
        try:
            return started.wait(timeout=STOP_SECONDS)
        except subprocess.TimeoutExpired:
            return f"it still runs {STOP_SECONDS} s after the signal"
    finally:
        if started.poll() is None:
            started.kill()  # --kill-child: unshare takes the server with it
        error = started.communicate()[1].decode("utf-8", errors="replace").strip()
        if error:
            print(error, file=sys.stderr)


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    serve = str(Path(sys.argv[1]).resolve())
    if not sys.platform.startswith("linux") or shutil.which("unshare") is None or \
            subprocess.run([*UNSHARE, "true"], capture_output=True).returncode != 0:
        print("SKIP: needs Linux and the right to make a PID namespace")
        return 77
    failures = 0
    with tempfile.TemporaryDirectory(prefix="infernix_stop_loading_") as scratch:
        artifact, pipe = Path(scratch) / "model.infernix", Path(scratch) / "serve.log"
        write_artifact(artifact)
        os.mkfifo(pipe)
        for first in (False, True):
            for number in (signal.SIGTERM, signal.SIGINT):
                expected = 128 + number if first else -number
                status = ended_with(serve, artifact, pipe, number, first)
                name = f"{number.name} to {'process 1' if first else 'an ordinary process'}"
                print(f"{name}: {status}")
                if status != expected:
                    print(f"FAIL: {name}: expected status {int(expected)}, got: {status}", file=sys.stderr)
                    failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
