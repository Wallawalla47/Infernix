"""bench/ab/ab_runner.py: a failed comparison leaves no AB_DONE.txt, an earlier run's included. No server, no GPU."""
import importlib.util
import sys
from pathlib import Path

import pytest

RIG = Path(__file__).resolve().parents[1] / "bench" / "ab"


def test_a_failed_rerun_leaves_no_done_marker(tmp_path, monkeypatch):
    monkeypatch.setenv("AB_DEPLOY", str(tmp_path))
    monkeypatch.syspath_prepend(str(RIG))
    spec = importlib.util.spec_from_file_location("ab_runner_under_test", RIG / "ab_runner.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    done = tmp_path / "AB_DONE.txt"
    done.write_text("OK at an earlier time\n", encoding="utf-8")

    def fail():
        raise RuntimeError("the GPU never went idle")

    monkeypatch.setattr(runner, "DONE", str(done))
    monkeypatch.setattr(runner, "log", lambda message: None)
    monkeypatch.setattr(runner, "wait_gpu_idle", fail)
    monkeypatch.setattr(runner, "restart_production", lambda: None)
    with pytest.raises(SystemExit):
        runner.run_comparison([], [], [], [])
    assert not done.exists()
