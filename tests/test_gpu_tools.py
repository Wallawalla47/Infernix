"""The two tools that read what the GPU did (tools/op_memcheck.py, tools/bench/round_timeline.py), without a GPU: what a memcheck run says of tests that were
never built, where its reports go, and how a trace's time is divided."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def module(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


memcheck = module("tools/op_memcheck.py")
timeline = module("tools/bench/round_timeline.py")


# ---- memcheck

class Done:
    def __init__(self, stdout="", returncode=0):
        self.stdout, self.returncode = stdout, returncode


@pytest.fixture
def run(monkeypatch, tmp_path, capsys):
    """main() over a listing; the checker's stand-in writes its report from the test's own folder, as the real one does."""
    folder = tmp_path / "tests of the build"
    monkeypatch.setenv("INFERNIX_GPU_LOCK", str(tmp_path / "mock-gpu.lock"))
    folder.mkdir()

    def go(tests, *arguments):
        listing = {"tests": [{"name": name, **({"command": ["program"]} if built else {}), "properties": [{"name": "WORKING_DIRECTORY", "value": str(folder)}]} for name, built in tests]}

        def stand_in(command, **options):
            if command[0] == "ctest":
                return Done(json.dumps(listing))
            log = Path(options["cwd"]) / command[command.index("--log-file") + 1] # a relative name is one of that folder's
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("========= COMPUTE-SANITIZER\n========= ERROR SUMMARY: 0 errors\n", encoding="utf-8")
            return Done()
        monkeypatch.setattr(memcheck.subprocess, "run", stand_in)
        monkeypatch.setattr(memcheck.shutil, "which", lambda *a, **k: "compute-sanitizer")
        monkeypatch.setattr(sys, "argv", ["op_memcheck.py", "build", *arguments])
        monkeypatch.chdir(tmp_path)
        code = memcheck.main()
        return code, capsys.readouterr().out
    return go


def test_a_test_that_was_not_built_is_no_success(run):
    code, said = run([("a_test", False)])
    assert code != 0 and "a_test" in said
    code, said = run([("a_test", True), ("b_test", False)])
    assert code != 0 and "1 of 1 clean" in said and "b_test" in said
    code, said = run([("a_test", True), ("b_test", False)], "--match", "^a_")
    assert code == 0 and "b_test" not in said


def test_an_empty_choice_is_no_success(run):
    assert run([("a_test", True)], "--match", "nothing")[0] != 0


def test_one_left_out_on_purpose_is_neither(run):
    code, said = run([("a_test", True), ("infernix_device_test", False)])
    assert code == 0 and "not built" not in said


@pytest.mark.parametrize("out", [[], ["--out", "my reports"]])
def test_a_relative_folder_is_the_callers(run, tmp_path, out):
    code, said = run([("a_test", True)], *out)
    assert code == 0, said
    assert (tmp_path / (out[1] if out else "build/op_memcheck") / "a_test.txt").exists()


# ---- the timeline: rows are (launch, graph, start, end, label), times in ns

def kernels(*spans, launch=1):
    return [(launch, 7, int(1e3 * a), int(1e3 * b), label) for label, a, b in spans]


@pytest.mark.parametrize("turn", [1, -1])
def test_a_kernel_inside_another_takes_no_more_than_it_runs(turn):
    shares = timeline.alone(kernels(("long", 0, 100), ("short", 10, 20))[::turn])
    assert shares["long"] == 90 and shares["short"] == 0 and shares[timeline.MANY] == 10
    assert sum(shares.values()) == 100


def test_gaps_belong_to_no_kernel():
    shares = timeline.alone(kernels(("a", 0, 10), ("b", 30, 40), ("c", 35, 40)))
    assert (shares["a"], shares["b"], shares["c"], shares[timeline.MANY], shares[timeline.NONE]) == (10, 5, 0, 5, 20)


def test_a_gap_filled_by_a_kernel_outside_the_graphs_is_none():
    rows = kernels(("a", 0, 10)) + kernels(("a", 50, 60), launch=2) + kernels(("a", 70, 80), launch=3)
    span = lambda a, b: (int(1e3 * a), int(1e3 * b))
    assert timeline.between(rows, [span(10, 50)]) == (2, 5.0, 0.01, 0.04)
    count, _, empty, filled = timeline.between(rows, [span(20, 30), span(25, 40), span(75, 78)]) # two that overlap count once
    assert count == 2 and empty == pytest.approx(0.03) and filled == pytest.approx(0.02)


def graph(last):
    launches = [[(n, 7, int(1e3 * (100 * n + k)), int(1e3 * (100 * n + k + 1)), "X" if k < 7 else last) for k in range(8)] for n in range(3)]
    return timeline.Graph(7, launches)


@pytest.mark.parametrize("pair", [("X", "Y"), ("Y", "X"), ("X", "X")])
def test_graphs_as_long_as_each_other_differ_by_nothing(pair, capsys):
    timeline.show(graph(pair[0]), graph(pair[1]), 16)
    whole = [line for line in capsys.readouterr().out.splitlines() if "the whole" in line]
    assert whole and all(line.rstrip().endswith("+0.00") for line in whole)
