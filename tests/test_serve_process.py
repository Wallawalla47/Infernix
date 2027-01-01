import json
import os
import signal
import subprocess
import sys
from unittest.mock import Mock

import pytest

from tools import serve_process


@pytest.mark.parametrize("code", [0, 7])
def test_exit_before_shutdown(code):
    proc = Mock(pid=42)
    proc.poll.return_value = code
    receipt = serve_process.stop(proc)
    assert receipt["status"] == "already_exited" and not receipt["clean"] and receipt["returncode"] == code
    proc.send_signal.assert_not_called()


def test_normal_signal():
    proc = Mock(pid=42)
    proc.poll.return_value = None
    proc.wait.return_value = 0 if os.name == "nt" else -signal.SIGTERM
    receipt = serve_process.stop(proc)
    assert receipt["clean"] and not receipt["forced"]
    proc.send_signal.assert_called_once_with(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGTERM)


@pytest.mark.parametrize("failed", [True, False])
def test_forced_cleanup(tmp_path, failed):
    proc = Mock(pid=42)
    proc.poll.return_value = None
    proc.send_signal.side_effect = OSError("signal") if failed else None
    proc.wait.side_effect = [9] if failed else [subprocess.TimeoutExpired("serve", 15), 9]
    receipt = serve_process.stop(proc, log=tmp_path / "server")
    assert receipt == json.loads((tmp_path / "server.shutdown.jsonl").read_text())
    assert receipt["returncode"] == 9 and receipt["forced"] and not receipt["clean"]
    assert receipt["status"] == ("signal_failed" if failed else "timeout")


def test_unkillable(tmp_path):
    proc = Mock(pid=42)
    proc.poll.return_value = None
    proc.wait.side_effect = subprocess.TimeoutExpired("serve", 15)
    with pytest.raises(RuntimeError, match="did not exit"):
        serve_process.stop(proc)
    with pytest.raises(ValueError, match="client failed") as exc:
        try:
            raise ValueError("client failed")
        finally:
            serve_process.stop(proc, log=tmp_path / "server")
    assert "did not exit" in exc.value.__notes__[0]
    assert json.loads((tmp_path / "server.shutdown.jsonl").read_text())["status"] == "still_running"


def test_owned_child_exit():
    with serve_process.start([sys.executable, "-c", "raise SystemExit(7)"]) as proc:
        proc.wait(timeout=15)
        receipt = serve_process.stop(proc)
    assert receipt["returncode"] == 7 and not receipt["clean"]
