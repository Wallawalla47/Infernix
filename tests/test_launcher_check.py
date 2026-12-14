"""tools/launcher/launcher_check.py: the harness starts its own launcher or fails, and runs the groups it was asked for (no
GPU, no launcher: a stand-in listener and a process that exits stand in for them)."""

import http.server
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "launcher"))

import launcher_check  # noqa: E402


class Healthy(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *args):
        pass


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_start_refuses_a_port_another_listener_holds(tmp_path):
    """A healthy listener that is not the child must not pass for it: the tests change launcher settings."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Healthy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        # The stand-in "launcher" exits at once (python rejects --port), as a launcher that lost the port would.
        launcher = launcher_check.Launcher(Path(sys.executable), Path("fake"), tmp_path, server.server_address[1])
        with pytest.raises(RuntimeError, match="already in use|exited"):
            launcher.start()
    finally:
        launcher.kill()
        server.shutdown()
        server.server_close()


def test_start_fails_at_once_when_the_child_exits_instead_of_waiting_for_a_port(tmp_path):
    launcher = launcher_check.Launcher(Path(sys.executable), Path("fake"), tmp_path, free_port())
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="exited"):
            launcher.start()
    finally:
        launcher.kill()
    assert time.monotonic() - started < 15  # not the 20 s wait for a health answer that cannot come


def run_main(monkeypatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["launcher_check.py", "--launcher", "launcher", "--fake", "fake", "--models",
                                      "models", *argv])
    monkeypatch.setattr(launcher_check, "results", [])
    monkeypatch.setattr(launcher_check, "skipped", [])
    return launcher_check.main()


def test_an_unknown_group_name_is_an_error_not_a_pass(monkeypatch):
    with pytest.raises(SystemExit) as refused:
        run_main(monkeypatch, "--groups", "featurs", "--keep")
    assert "featurs" in str(refused.value.code)  # a message, so a nonzero exit
    with pytest.raises(SystemExit) as refused:
        run_main(monkeypatch, "--groups", "features,nope")
    assert "nope" in str(refused.value.code)


def test_an_empty_group_selection_is_an_error(monkeypatch):
    with pytest.raises(SystemExit) as refused:
        run_main(monkeypatch, "--groups", " , ")
    assert "no group selected" in str(refused.value.code)


def test_a_selection_of_only_windows_groups_off_windows_is_not_a_pass(monkeypatch, capsys):
    monkeypatch.setattr(launcher_check, "WINDOWS", False)
    assert run_main(monkeypatch, "--groups", "windowless") != 0
    printed = capsys.readouterr().out
    assert "SKIPPED windowless: runs on Windows only" in printed and "nothing ran" in printed
