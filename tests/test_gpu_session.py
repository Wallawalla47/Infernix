"""Exercise session boundaries with ordinary CPU processes and a private test lock."""

import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from tools import gpu_session


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("INFERNIX_GPU_LOCK", str(tmp_path / "shared" / "gpu.lock"))
    monkeypatch.delenv("INFERNIX_GPU_SESSION", raising=False)
    return tmp_path


def wait_until(predicate):
    until = time.monotonic() + 15
    while not predicate():
        if time.monotonic() > until:
            pytest.fail("timed out waiting for test session")
        time.sleep(0.025)


def test_outer_session_covers_gaps_and_nested_launches(isolated):
    script = gpu_session.__file__
    command = [sys.executable, script, "--", sys.executable, "-c", "raise SystemExit(17)"]
    independent = dict(os.environ)
    with gpu_session.session():
        assert subprocess.run(command, timeout=10).returncode == 17
        # A separate driver arrives after one child has exited.
        other = subprocess.Popen(command, env=independent, stderr=subprocess.PIPE, text=True)
        try:
            assert "Waiting for the GPU" in other.stderr.readline()
            assert subprocess.run(command, timeout=10).returncode == 17
            assert other.poll() is None
        finally:
            other.stderr.close()
    assert other.wait(timeout=10) == 17
    assert "INFERNIX_GPU_SESSION" not in os.environ


def test_ctest_owns_gpu_across_parallel_entries_but_cpu_runs_alone(isolated):
    # Two mock GPU jobs have to meet *inside* the same invocation. A lock
    # per test would deadlock them. Another CTest must wait even in a different tree.
    driver = Path(gpu_session.__file__).resolve()
    include = driver.parents[1] / "tests/cmake/GpuSession.cmake"
    python = Path(sys._base_executable).as_posix()
    code = isolated / "job.py"
    code.write_text('''
import sys, time
from pathlib import Path
directory, name = Path.cwd(), sys.argv[1]
(directory / name).touch()
if name != "cpu":
    until = time.monotonic() + 20
    while not (directory / "release").exists():
        if time.monotonic() > until:
            raise SystemExit(1)
        time.sleep(0.02)
''', encoding="utf-8")
    a, b = isolated / "a", isolated / "b"
    for tree in (a, b):
        tree.mkdir()
        (tree / "CTestTestfile.cmake").write_text(f'''
include("{include.as_posix()}")
add_test(setup "{python}" "-S" "{driver.as_posix()}" "--ctest")
set_tests_properties(setup PROPERTIES FIXTURES_SETUP card LABELS gpu)
foreach(job IN ITEMS one two cpu)
  add_test(${{job}} "{python}" "{code.as_posix()}" "${{job}}")
endforeach()
set_tests_properties(one two PROPERTIES FIXTURES_REQUIRED card LABELS gpu)
set_tests_properties(cpu PROPERTIES LABELS cpu)
''', encoding="utf-8")
    ctest = ["ctest", "-j", "2", "--output-on-failure"]
    first = subprocess.Popen([*ctest, "-L", "gpu"], cwd=a)
    second = None
    try:
        wait_until(lambda: (a / "one").exists() and (a / "two").exists())
        with pytest.raises(TimeoutError):
            with gpu_session.session(timeout=0):
                pytest.fail("independent runner entered during CTest")
        subprocess.run([*ctest, "-L", "cpu"], cwd=b, timeout=10, check=True)
        assert (b / "cpu").exists()
        (b / "release").touch()
        second = subprocess.Popen([*ctest, "-R", "^one$", "--repeat", "until-fail:2"], cwd=b)
        with pytest.raises(subprocess.TimeoutExpired):
            second.wait(timeout=0.7)
        assert not (b / "one").exists()
    finally:
        (a / "release").touch()
        assert first.wait(timeout=10) == 0
        if second:
            assert second.wait(timeout=10) == 0
    assert (b / "one").exists()


def test_interrupted_owner_releases_gpu(isolated):
    marker = isolated / "ready"
    code = ("from tools import gpu_session as g\n"
            "from pathlib import Path\nimport time\n"
            f"with g.session():\n Path({str(marker)!r}).touch()\n time.sleep(30)")
    child = subprocess.Popen([sys.executable, "-c", code], cwd=Path(gpu_session.__file__).parents[1])
    try:
        wait_until(marker.exists)
    finally:
        child.terminate()
        child.wait(timeout=10)
    with gpu_session.session(timeout=3):
        pass


def test_ctrl_c_allows_child_cleanup_under_reservation(isolated, monkeypatch):
    # Interrupt only the wrapper's first wait, leaving the actual subprocess
    # free to check the reservation and complete its shutdown.
    finished = isolated / "finished"
    code = f"""
from tools import gpu_session
import os, time
from pathlib import Path
time.sleep(0.25)
os.environ.pop("INFERNIX_GPU_SESSION", None)
try:
    with gpu_session.session(timeout=0):
        raise SystemExit("GPU released before cleanup")
except TimeoutError:
    Path({str(finished)!r}).touch()
"""
    wait = subprocess.Popen.wait

    def interrupt(*args, **kwargs):
        monkeypatch.setattr(subprocess.Popen, "wait", wait)
        raise KeyboardInterrupt

    monkeypatch.chdir(Path(gpu_session.__file__).parents[1])
    monkeypatch.setattr(subprocess.Popen, "wait", interrupt)
    assert gpu_session.run([sys.executable, "-c", code]) == 130
    assert finished.exists()


def test_abandoned_marker_requires_real_lease(isolated, monkeypatch):
    path = gpu_session.lock_path()
    path.parent.mkdir()
    gpu_session._owner_file(path).write_text("stale", encoding="ascii")
    monkeypatch.setenv("INFERNIX_GPU_SESSION", "stale")
    with gpu_session.session(timeout=0):
        assert gpu_session._try_lock(path) is None
    with gpu_session._try_lock(path):
        with pytest.raises(TimeoutError):
            with gpu_session.session(timeout=0):
                pytest.fail("joined an unrelated exclusive owner")


def test_surviving_nested_driver_retains_lease(isolated):
    ready, done = isolated / "ready", isolated / "done"
    code = f"""
from tools import gpu_session
from pathlib import Path
import time
with gpu_session.session(timeout=2):
    Path({str(ready)!r}).touch()
    for _ in range(200):
        if Path({str(done)!r}).exists():
            break
        time.sleep(.05)
"""
    with gpu_session.session():
        child = subprocess.Popen([sys.executable, "-c", code], cwd=Path(gpu_session.__file__).parents[1])
        wait_until(ready.exists)
    try:
        with pytest.raises(TimeoutError):
            with gpu_session.session(timeout=0):
                pytest.fail("lost a surviving child's reservation")
    finally:
        done.touch()
        assert child.wait(timeout=12) == 0
    with gpu_session.session(timeout=1):
        pass


def test_killed_wrapper_leaves_child_protected(isolated):
    ready, done, finished = (isolated / name for name in ("ready", "done", "finished"))
    code = f"""
from pathlib import Path
import time
Path({str(ready)!r}).touch()
for _ in range(200):
    if Path({str(done)!r}).exists():
        break
    time.sleep(.05)
Path({str(finished)!r}).touch()
"""
    executable = sys._base_executable
    wrapper = subprocess.Popen([executable, gpu_session.__file__, "--", executable, "-c", code])
    try:
        wait_until(ready.exists)
        wrapper.kill()
        wrapper.wait(timeout=5)
        with pytest.raises(TimeoutError):
            with gpu_session.session(timeout=0):
                pytest.fail("another campaign entered during child cleanup")
    finally:
        done.touch()
        wrapper.wait(timeout=15)
    wait_until(finished.exists)
    with gpu_session.session(timeout=5):
        pass
