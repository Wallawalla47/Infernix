"""tools/smoke/real_tests.py on CPU with a fake ctest and a small fake test tree.

A real test that skipped, or passed with an arm skipped, must be named as not run, and the exit status must say so."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "smoke"))

import real_tests  # noqa: E402

# --show-only prints listing.json; a run writes the JUnit report and -V lines that scenario.json names for the test, and
# records the environment it got.
FAKE_CTEST = """
import json, os, sys
from pathlib import Path
here = Path(__file__).parent
args = sys.argv[1:]
if "--show-only=json-v1" in args:
    print((here / "listing.json").read_text())
    sys.exit(0)
name = args[args.index("-R") + 1].strip("^$").replace("\\\\", "")
spec = json.loads((here / "scenario.json").read_text())[name]
env = {k: v for k, v in os.environ.items() if k.startswith("INFERNIX_")}
cpu_dir = env.get("INFERNIX_TEST_MISTRAL5_CPU_DIR")
env["cpu_dir_existed"] = bool(cpu_dir) and Path(cpu_dir).exists()
(here / (name + ".env.json")).write_text(json.dumps(env))
print("    Start 7: " + name)
for line in spec.get("output", []):
    print("7: " + line)
inner = {"run": "", "fail": '<failure message="Failed"/>',
         "notrun": '<skipped message="SKIP_RETURN_CODE=77"/>'}[spec["status"]]
Path(args[args.index("--output-junit") + 1]).write_text(
    '<testsuite><testcase name="%s" status="%s" time="%s">%s</testcase></testsuite>'
    % (name, spec["status"], spec.get("seconds", 1), inner))
sys.exit(8 if spec["status"] == "fail" else 0)
"""

SOURCE = """
#include "shared.h"
int main() { getenv("INFERNIX_TEST_ARTIFACT"); test_env("INFERNIX_TEST_LORA"); }
"""


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for name in [v for v in real_tests.os.environ if v.startswith("INFERNIX_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("INFERNIX_GPU_LOCK", str(tmp_path / "mock-gpu.lock"))
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "shared.h").write_text('constexpr auto kTokenizer = "INFERNIX_TEST_TOKENIZER_DIR";\n')
    (tests / "test_a.cpp").write_text(SOURCE)
    (tests / "test_invariance.cpp").write_text(SOURCE)
    (tests / "a.cmake").write_text(
        'infernix_add_test(infernix_qwen3_5_a_real_test GPU\n  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_a.cpp")\n'
        'infernix_add_test(infernix_qwen3_5_invariance_real_test GPU SOURCES test_invariance.cpp)\n')
    fake = tmp_path / "ctest.py"
    fake.write_text(FAKE_CTEST, encoding="utf-8")
    monkeypatch.setattr(real_tests, "ctest_command", lambda: [sys.executable, str(fake)])
    monkeypatch.setattr(real_tests, "TESTS", tests)
    real_tests.target_sources.cache_clear()
    build = tmp_path / "build"
    build.mkdir()
    artifact = tmp_path / "dense.ninfer"
    artifact.write_text("x")
    lora = tmp_path / "lora"
    lora.mkdir()
    listed = tmp_path / "local.json"

    class Rig:
        root = tmp_path

        def run(self, scenario: dict[str, dict], entry: dict | None = None, *extra: str) -> int:
            tests_listed = []
            for name, spec in scenario.items():
                target = spec.get("target", "infernix_qwen3_5_a_real_test")
                exe = build / f"{target}.exe"
                if spec.get("built", True):
                    exe.write_text("x")
                tests_listed.append({"name": name, "command": [str(exe)],
                                     "properties": [{"name": "LABELS", "value": ["gpu", "real"]}]})
            (tmp_path / "listing.json").write_text(json.dumps({"tests": tests_listed}))
            (tmp_path / "scenario.json").write_text(json.dumps(scenario))
            listed.write_text(json.dumps({"q27": entry or {"path": str(artifact)}}))
            return real_tests.main(["--build", str(build), "--artifacts", str(listed), "--out", str(tmp_path / "out"),
                                    *extra])

        def environment(self, name: str) -> dict:
            return json.loads((tmp_path / f"{name}.env.json").read_text())

        def ran(self, name: str) -> bool:
            return (tmp_path / f"{name}.env.json").exists()

    Rig.artifact, Rig.lora = str(artifact), str(lora)
    return Rig()


PASS = {"status": "run", "output": ["all checks passed", "  taps created 3, skipped 2, retried 1"]}


def test_all_ran_is_exit_0_with_the_lists_variables(rig, capsys: pytest.CaptureFixture) -> None:
    assert rig.run({"infernix_qwen3_5_a_real_test": PASS}) == 0
    assert "1 passed, 0 failed, 0 not run, 0 passed with a skipped arm" in capsys.readouterr().out
    env = rig.environment("infernix_qwen3_5_a_real_test")
    assert env["INFERNIX_TEST_ARTIFACT"] == rig.artifact
    assert "INFERNIX_TEST_LORA" not in env  # unset, never set empty
    assert env["cpu_dir_existed"] is False and env["INFERNIX_TEST_MISTRAL5_CPU_DIR"]


def test_a_skip_is_not_run_with_the_variable_that_was_missing(rig, capsys: pytest.CaptureFixture) -> None:
    skip = {"status": "notrun", "output": ["skip: INFERNIX_TEST_TOKENIZER_DIR is not set"]}
    assert rig.run({"infernix_qwen3_5_a_real_test": skip}) == 3
    out = capsys.readouterr().out
    assert "0 passed, 0 failed, 1 not run" in out
    assert "infernix_qwen3_5_a_real_test: missing INFERNIX_TEST_TOKENIZER_DIR" in out


def test_a_silent_skip_names_what_its_sources_read(rig, capsys: pytest.CaptureFixture) -> None:
    assert rig.run({"infernix_qwen3_5_a_real_test": {"status": "notrun"}}) == 3
    assert "unset: INFERNIX_TEST_LORA, INFERNIX_TEST_TOKENIZER_DIR" in capsys.readouterr().out


def test_a_skip_without_a_line_or_a_path_names_the_optional_variables(rig, capsys: pytest.CaptureFixture) -> None:
    (rig.root / "tests" / "test_a.cpp").write_text('getenv("INFERNIX_TEST_MISTRAL5_R1");\n'
                                                   'getenv("INFERNIX_TEST_MISTRAL5_TRACE");\n')
    assert rig.run({"infernix_qwen3_5_a_real_test": {"status": "notrun"}}) == 3
    out = capsys.readouterr().out
    assert "it reads: INFERNIX_TEST_MISTRAL5_R1, INFERNIX_TEST_MISTRAL5_TRACE" in out


def test_a_pass_with_a_skipped_arm_is_reported_and_is_not_exit_0(rig, capsys: pytest.CaptureFixture) -> None:
    arm = {"status": "run", "output": ["skip dflash2: INFERNIX_QWEN4_DFLASH2 is not set", "resume passed (2 cases)"]}
    assert rig.run({"infernix_qwen3_5_a_real_test": arm}) == 3
    out = capsys.readouterr().out
    assert "1 passed with a skipped arm" in out
    assert "missing INFERNIX_QWEN4_DFLASH2" in out and "skip dflash2" in out


def test_a_failure_wins_over_not_run(rig, capsys: pytest.CaptureFixture) -> None:
    assert rig.run({"infernix_qwen3_5_a_real_test": {"status": "fail", "output": ["FAIL: 1 checks failed"]},
                    "infernix_qwen3_5_b_real_test": {"status": "notrun"}}) == 1
    assert "1 failed, 1 not run" in capsys.readouterr().out


def test_an_executable_that_is_not_built_is_not_run(rig, capsys: pytest.CaptureFixture) -> None:
    scenario = {"infernix_qwen3_5_c_real_test": {**PASS, "built": False, "target": "infernix_unbuilt"}}
    assert rig.run(scenario) == 3
    assert "not built" in capsys.readouterr().out
    assert not rig.ran("infernix_qwen3_5_c_real_test")


def test_seconds_are_recorded_and_the_ten_longest_printed(rig, capsys: pytest.CaptureFixture) -> None:
    # Twelve tests of 1.5 to 12.5 s, listed out of order; a failed one is timed too, one not built is not.
    scenario = {f"infernix_qwen3_5_t{n:02d}_real_test": {**PASS, "seconds": n + 0.5} for n in (*range(2, 13), 1)}
    scenario["infernix_qwen3_5_t07_real_test"]["status"] = "fail"
    scenario["infernix_qwen3_5_u_real_test"] = {**PASS, "built": False, "target": "infernix_unbuilt"}
    assert rig.run(scenario) == 1
    out = capsys.readouterr().out
    listed = re.findall(r"(?m)^ +([0-9.]+) s  (\S+)$", out.split("longest:")[1])
    assert listed == [(f"{n}.5", f"infernix_qwen3_5_t{n:02d}_real_test") for n in range(12, 2, -1)]
    lines = (rig.root / "out" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    seconds = {row["test"]: row["seconds"] for row in map(json.loads, lines)}
    assert seconds["infernix_qwen3_5_t01_real_test"] == 1.5 and seconds["infernix_qwen3_5_t07_real_test"] == 7.5
    assert seconds["infernix_qwen3_5_u_real_test"] is None


def test_no_test_chosen_is_not_success(rig) -> None:
    assert rig.run({"infernix_qwen3_5_a_real_test": PASS}, None, "--only", "nothing") == 3


def test_the_invariance_case_does_not_get_the_adapter_from_the_list(rig) -> None:
    entry = {"path": rig.artifact, "lora": rig.lora}
    assert rig.run({"infernix_qwen3_5_a_real_test": PASS,
                    "infernix_qwen3_5_invariance_real_test":
                        {**PASS, "target": "infernix_qwen3_5_invariance_real_test"}}, entry) == 0
    assert rig.environment("infernix_qwen3_5_a_real_test")["INFERNIX_TEST_LORA"] == rig.lora
    assert "INFERNIX_TEST_LORA" not in rig.environment("infernix_qwen3_5_invariance_real_test")


@pytest.mark.parametrize("line", [
    "skip: INFERNIX_TEST_ARTIFACT is not set",
    "  skip 6: INFERNIX_TEST_LORA is not set",
    "  (8. skipped: INFERNIX_QWEN4_LOOP_ADAPTER is not set)",
    "raw-dflash2, chat-dflash2: skipped (set INFERNIX_QWEN4_DFLASH2)",
    "== DFlash2: not run (INFERNIX_QWEN4_DFLASH2 is not set)",
    "scoring skipped: INFERNIX_INKLING2_PROMPT_LOGITS_GUARD is not set",
    "loop-depths: left out (set INFERNIX_TEST_LOOP_ADAPTER)",
    "SKIP real latent path (INFERNIX_TEST_MISTRAL5_ARTIFACT unset)",
    "-- case dspine2_drafts: SKIPPED (0.0 s)",
    "negative control skipped: the default route runs no request-coupling fast path",
    "part 2 left out: the routed experts are resident, so no prompt walks"])
def test_the_tests_wordings_of_a_skipped_arm(line: str) -> None:
    assert real_tests.skipped_lines([line]) == [line.strip()]


@pytest.mark.parametrize("line", [
    "        taps created 3, skipped 2, retried 1",
    "; endpoints 4, skipped 1, taps skipped for a slot 0",
    "tap retry: skipped at 512, retried at 768: skipped 1",
    "expert-a4-residual-3: registered for --a16-activations alone, left out by --reproducible",
    "-- case prefix: PASSED (3.1 s)",
    "cases: 3 passed, 0 skipped, 0 failed"])
def test_counter_lines_are_not_skipped_arms(line: str) -> None:
    assert real_tests.skipped_lines([line]) == []


def test_commands_come_from_the_testfile_while_nothing_is_built(tmp_path: Path) -> None:
    (tmp_path / "CTestTestfile.cmake").write_text(
        'if(CTEST_CONFIGURATION_TYPE MATCHES "Release")\n'
        '  add_test("infernix_x_real_test" "E:/b/tests/Release/infernix_x.exe" "--shared" "int8")\n'
        'else()\n  add_test("infernix_x_real_test" NOT_AVAILABLE)\nendif()\n')
    assert real_tests.testfile_commands(tmp_path) == {
        "infernix_x_real_test": ["E:/b/tests/Release/infernix_x.exe", "--shared", "int8"]}


def test_every_variable_the_tests_read_is_known() -> None:
    """A new variable must be given by the list, or said to be a switch, an output or no real test's."""
    names: set[str] = set()
    tests = ROOT / "tests"
    for file in [*tests.rglob("*.cpp"), *tests.rglob("*.h"), *tests.rglob("*.cu"), *(tests / "models").rglob("*.py")]:
        names.update(re.findall(r"[\"'](INFERNIX_(?:TEST|QWEN4|INKLING2)_[A-Z0-9_]*[A-Z0-9])[\"']",
                                file.read_text(encoding="utf-8", errors="replace")))
    known = (set(real_tests.VARIABLES) | set(real_tests.PROPERTIES) | set(real_tests.SCRATCH)
             | set(real_tests.SWITCHES) | set(real_tests.EXTRA_PATHS) | set(real_tests.OUTPUTS) | set(real_tests.NOT_REAL))
    assert not sorted(names - known)


def test_help_names_what_a_real_model_test_reads():
    """Every variable a real-model test reads itself, whatever its prefix, is one --help names."""
    names: set[str] = set()
    for file in (ROOT / "tests" / "models").rglob("*_real.cpp"):
        names.update(re.findall(r"\b(?:getenv|test_env|setting|env)\(\s*\"(INFERNIX_[A-Z0-9_]+)\"",
                                file.read_text(encoding="utf-8", errors="replace")))
    known = (set(real_tests.VARIABLES) | set(real_tests.PROPERTIES) | set(real_tests.SCRATCH)
             | set(real_tests.SWITCHES) | set(real_tests.EXTRA_PATHS) | set(real_tests.OUTPUTS))
    assert names and not sorted(names - known)


def test_ctest_fixture_is_run_once_and_cleanup_failure_counts(tmp_path):
    build, out = tmp_path / "build", tmp_path / "out"
    build.mkdir()
    (build / "CTestTestfile.cmake").write_text(
        'add_test(setup "cmake" "-E" "true")\n'
        'set_tests_properties(setup PROPERTIES FIXTURES_SETUP model LABELS real)\n'
        'add_test(score "cmake" "-E" "true")\n'
        'set_tests_properties(score PROPERTIES FIXTURES_REQUIRED model LABELS real)\n'
        'add_test(cleanup "cmake" "-E" "false")\n'
        'set_tests_properties(cleanup PROPERTIES FIXTURES_CLEANUP model LABELS real)\n')
    plans = [real_tests.plan(t, {}) for t in real_tests.registered(build, "real")]
    for i, selected in enumerate((plans, [p for p in plans if p.test["name"] == "score"])):
        dest = out / str(i)
        assert real_tests.run(build, selected, dest) == 1
        assert len(list((dest / "junit").glob("*.xml"))) == 1
        rows = [json.loads(line) for line in (dest / "results.jsonl").read_text().splitlines()]
        assert {row["test"]: row["outcome"] for row in rows} == {"setup": "passed", "score": "passed", "cleanup": "failed"}
