"""Every driver that starts a GPU program holds the reservation while it runs, and hands the child the lease,
so that killing the driver does not free the card under the child (tools/gpu_session.py). No GPU: the programs are
stubs, and the lock is a private file."""
import argparse
import contextlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import gpu_session  # noqa: E402


def module(path):
    spec = importlib.util.spec_from_file_location("leases_" + Path(path).stem, ROOT / path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = loaded
    sys.path.insert(0, str((ROOT / path).parent))  # as when the script is run
    try:
        spec.loader.exec_module(loaded)
    finally:
        sys.path.remove(str((ROOT / path).parent))
    return loaded


class Started(Exception):
    """Raised by the stub instead of starting anything."""


@pytest.fixture
def started(monkeypatch, tmp_path):
    """What each stubbed launch saw: whether the reservation was held and whether it was given the lease."""
    monkeypatch.setenv("INFERNIX_GPU_LOCK", str(tmp_path / "gpu.lock"))
    monkeypatch.delenv("INFERNIX_GPU_SESSION", raising=False)

    @contextlib.contextmanager
    def child_options():
        yield {"lease_marker": True}

    monkeypatch.setattr(gpu_session, "child_options", child_options)
    seen = []

    def launch(command, **options):
        free = gpu_session._try_lock(gpu_session.lock_path())
        if free is not None:
            free.close()
        seen.append({"held": free is None, "lease": options.get("lease_marker", False)})
        raise Started

    monkeypatch.setattr(subprocess, "run", launch)
    monkeypatch.setattr(subprocess, "Popen", launch)
    return seen


def test_engine_comparison(started, tmp_path, monkeypatch):
    compare = module("tools/quality/engine_compare.py")
    step = argparse.Namespace(id="reference", role="reference", argv=["stub"], minutes=1)
    monkeypatch.setattr(compare, "_work", lambda config: tmp_path)
    monkeypatch.setattr(compare, "plan", lambda config: ([step], []))
    monkeypatch.setattr(compare, "resume_problems", lambda *args, **kwargs: [])
    monkeypatch.setattr(compare, "manifest", lambda config: {})
    monkeypatch.setattr(compare, "_done", lambda config, s: False)
    monkeypatch.setattr(compare, "_log", lambda config, entry: None)
    with pytest.raises(Started):
        compare.run({})
    assert started == [{"held": True, "lease": True}]


def test_basalt_parity(started, tmp_path, monkeypatch):
    parity = module("tools/bench/basalt_parity.py")
    monkeypatch.setattr(parity, "plan", lambda args: [("community", "plain", "conv", 0, [1], 1, 0.0, 64, False)])
    with pytest.raises(Started):
        parity.main(["--bench", "b", "--model", "m", "--fixtures", "f", "--out", str(tmp_path)])
    assert started == [{"held": True, "lease": True}]


def test_nano_basalt_driver(started, tmp_path, monkeypatch):
    from tools.bench import mistral5_basalt as driver
    monkeypatch.setattr(driver, "inputs", lambda fixtures: [("conv", [1], 1)])
    args = argparse.Namespace(fixtures=tmp_path, case=None, repetitions=1, timeout=5, out=tmp_path / "out",
                              engine=Path("e"), model=Path("m"), drafts=0, revision="r", profile=False)
    with pytest.raises(Started):
        driver.run(args)
    assert started == [{"held": True, "lease": True}]


def test_bench_matrix(started, tmp_path):
    matrix = module("tools/bench/run_infernix_bench_matrix.py")
    with gpu_session.session(), pytest.raises(Started):
        matrix.run_command(["stub"], tmp_path / "out", tmp_path / "err")
    assert started == [{"held": True, "lease": True}]


def test_trace_collection(started, tmp_path, monkeypatch):
    from tools.expert_cache_replay import collect_traces as traces
    monkeypatch.setattr(traces, "require_free_port", lambda port: None)
    args = argparse.Namespace(out=tmp_path, serve="s", artifact="a", port=1, serve_flags="", seed=0)
    with gpu_session.session(), pytest.raises(Started):
        traces.run_arm(args, "plain", [], [])
    assert started == [{"held": True, "lease": True}]


def test_option_sweep(started):
    options = module("tools/smoke/options.py")
    with gpu_session.session(), pytest.raises(Started):
        options.reply(Path("infernix"), [], 5)
    assert started == [{"held": True, "lease": True}]


def test_op_memcheck(started, tmp_path):
    memcheck = module("tools/op_memcheck.py")
    test = {"name": "t", "command": ["stub"], "cwd": str(tmp_path), "env": {}, "seconds": 1, "skip": 77}
    with gpu_session.session(), pytest.raises(Started):
        memcheck.run_tests([test], "sanitizer", tmp_path, [])
    assert started == [{"held": True, "lease": True}]


def test_agentic_external_server(started, tmp_path, monkeypatch):
    runner = module("bench/agentic_ab/runner.py")
    server = runner.ExternalServe.__new__(runner.ExternalServe)
    server.serve_log = str(tmp_path / "serve.log")
    monkeypatch.setattr(runner, "port_open", lambda: False)
    monkeypatch.setattr(server, "wait_idle", lambda: None, raising=False)
    monkeypatch.setattr(server, "command", lambda: (["stub"], str(tmp_path)), raising=False)
    monkeypatch.setattr(runner, "CREATE_NEW_PROCESS_GROUP", 0, raising=False)
    with gpu_session.session(), pytest.raises(Started):
        server.start()
    assert started == [{"held": True, "lease": True}]


def test_certification_step(started, tmp_path):
    certify = module("tools/quality/certify.py")
    (tmp_path / "logs").mkdir()
    step = argparse.Namespace(name="s", env={}, outputs=[], argv=["stub"], minutes=1)
    with gpu_session.session(), pytest.raises(Started):
        certify.run_step(step, tmp_path)
    assert started == [{"held": True, "lease": True}]


def test_real_test_runner(started, tmp_path, monkeypatch):
    real_tests = module("tools/smoke/real_tests.py")
    monkeypatch.setattr(real_tests, "ctest_command", lambda: ["ctest"])
    monkeypatch.setattr(real_tests, "not_built", lambda command: None)
    member = real_tests.Plan({"name": "t", "command": []}, None, {}, [])
    with gpu_session.session(), pytest.raises(Started):
        real_tests.run_group(tmp_path, [member], tmp_path / "out")
    assert started == [{"held": True, "lease": True}]
