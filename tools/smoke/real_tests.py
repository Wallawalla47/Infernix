"""Runs the CTest real-model tests and says what did not run.

  python tools/smoke/real_tests.py --build DIR --artifacts LOCAL.json --out DIR [--family NAME]... [--only REGEX]
  python tools/smoke/real_tests.py --build DIR --artifacts LOCAL.json --list

A real test without its environment variable skips and the suite stays green. This sets the variables the artifact list
can give, runs the chosen tests through ctest one at a time (they share the GPU), and reports each as passed, failed or
not run, and a pass whose output says an arm was skipped. Exit status: 1 when a test failed; 3 when something did not
run (a test or an arm) and nothing failed; 0 only when everything chosen ran; 2 for a list or build tree it cannot use.

The list wins over the caller's environment. A variable it cannot give is left as the caller has it. Switches (they
change what a test does, so they are the caller's): {switches}. Paths that add to or change a run, which the list does
not give, so they are the caller's too: {extra}. Outputs (the caller's): {outputs}."""

from __future__ import annotations

import argparse
import functools
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import artifacts

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import gpu_session  # noqa: E402

TESTS = Path(__file__).resolve().parents[2] / "tests"
FAMILIES = ("qwen3_5", "qwen4", "inkling2", "mistral5", "muse_glimmer")
# The entry that stands for whichever artifact the Qwen4 tests run on (--qwen4-artifact).
QWEN4 = "@qwen4"


@dataclass(frozen=True)
class From:
    key: str
    field: str = "path"
    optional: bool = False  # the test has a default, or the arm is a diagnostic: its absence is not reported as missing
    strip: str = ""         # a suffix taken off the path (a variable that names a path prefix)


def _each(prefix: str, names: str) -> tuple[str, ...]:
    return tuple(prefix + name for name in names.split())


VARIABLES = {
    "INFERNIX_TEST_ARTIFACT": From("q27"),
    "INFERNIX_TEST_MOE_ARTIFACT": From("q35"),
    "INFERNIX_TEST_OFFLOADED_ARTIFACT": From("ornith"),
    "INFERNIX_TEST_TOKENIZER_DIR": From("q27_tokenizer"),
    "INFERNIX_TEST_VIDEO_RESOURCES_DIR": From("q27_video_resources"),
    "INFERNIX_TEST_VIDEO_GOLDEN": From("video_golden", optional=True),
    "INFERNIX_TEST_DSPINE_DRAFTER": From("q27", "dspine_drafter"),
    "INFERNIX_TEST_LORA": From("q27", "lora"),
    "INFERNIX_TEST_LOOP_ADAPTER": From("q27", "loop_adapter"),
    "INFERNIX_TEST_SSD_DIR": From("ssd_dir", optional=True),
    "INFERNIX_QWEN4_ARTIFACT": From(QWEN4),
    "INFERNIX_QWEN4_NGRAM": From(QWEN4, "ngram_volume"),
    "INFERNIX_QWEN4_DFLASH2": From(QWEN4, "draft_model"),
    "INFERNIX_QWEN4_DSPINE2": From(QWEN4, "dspine_drafter"),
    "INFERNIX_QWEN4_BF16_ARTIFACT": From("q4m_exact"),
    "INFERNIX_QWEN4_FP8_ARTIFACT": From("q4m_fp8"),
    "INFERNIX_QWEN4_LORA": From(QWEN4, "lora"),
    "INFERNIX_QWEN4_LOOP_ADAPTER": From(QWEN4, "loop_adapter"),
    "INFERNIX_TEST_QWEN4_TOKENIZER_DIR": From("qwen4_tokenizer"),
    "INFERNIX_INKLING2_ARTIFACT": From("inkling"),
    "INFERNIX_INKLING2_VISION_ARTIFACT": From("inkling"),
    "INFERNIX_INKLING2_DFLASH2": From("inkling", "draft_model"),
    "INFERNIX_INKLING2_REFERENCE": From("inkling_reference", strip=".json"),
    "INFERNIX_INKLING2_VISION_GOLDEN": From("inkling_vision_golden", optional=True),
    "INFERNIX_TEST_INKLING_TOKENIZER_DIR": From("inkling_tokenizer"),
    "INFERNIX_TEST_INKLING_TOKENIZER_GOLDEN": From("inkling_tokenizer_golden", optional=True),
    "INFERNIX_TEST_MISTRAL5_FULL": From("mistral5"),
    "INFERNIX_TEST_MISTRAL5_ARTIFACT": From("mistral5"),
    "INFERNIX_TEST_MISTRAL5_INDEXED": From("mistral5"),
    "INFERNIX_TEST_MISTRAL5_HOST": From("mistral5"),
    "INFERNIX_TEST_MISTRAL5_SLICE": From("mistral5_slice"),
    "INFERNIX_TEST_MISTRAL5_TIER": From("mistral5_slice"),
    "INFERNIX_TEST_MISTRAL5_TEKKEN": From("mistral5_tekken"),
    "INFERNIX_TEST_MISTRAL5_CORPUS": From("mistral5_corpus"),
    "INFERNIX_TEST_MISTRAL5_R1": From("mistral5_r1", optional=True),
    "INFERNIX_TEST_MISTRAL5_TOKENIZER_GOLDEN": From("mistral5_tokenizer_golden", optional=True),
    "INFERNIX_TEST_MUSE_TARGET_ARTIFACT": From("muse"),
    "INFERNIX_TEST_MUSE_VISION_ARTIFACT": From("muse"),
    "INFERNIX_TEST_MUSE_DFLASH2_ARTIFACT": From("muse", "draft_model"),
    "INFERNIX_TEST_MUSE_RELEASE_METADATA": From("muse_release_metadata"),
}
# A fact about the artifact: "1" when the entry says so.
PROPERTIES = {"INFERNIX_TEST_MISTRAL5_SCREENED": From("mistral5", "screened_heads", optional=True)}
# A directory that must not exist yet: a new one under --out for every test.
SCRATCH = ("INFERNIX_TEST_MISTRAL5_CPU_DIR",)
# These run every comparison of the invariance case with the adapter, so it does not get them from the list.
ADAPTERS = ("INFERNIX_TEST_LORA", "INFERNIX_TEST_LOOP_ADAPTER")
SWITCHES = (
    _each("INFERNIX_QWEN4_", "A16 A8 EXPERT_A4 FAST_PATH KV LANES PREFILL_GROUPS_OFF REPRODUCIBLE TREE_COSTS "
                             "TREE_DRAFTS TREE_NEURAL_ONLY")
    + _each("INFERNIX_TEST_", "BACKEND BATCH CONSTRAINT DRAFT_TOKENS DRAFT_TREE_NODES FRESH_STARTS KV_DTYPE "
                              "NGRAM_DRAFT_TOKENS OOM_SWEEP_STRIDE SPECULATIVE")
    + _each("INFERNIX_TEST_MISTRAL5_", "A4 A8 A8_ONLY BF16 BF16_MMA BLOCKED CHART FAST GATE GRAPHS K3 LENT LOSSLESS "
                                       "REFERENCE VERIFY_FORK WIDE WIDE_MIXED8")
    + _each("INFERNIX_INKLING2_", "A16 A4R3 A8 CONTEXT DFLASH2_ENGINE_ONLY DFLASH2_ORACLE_ONLY DRAFTER DRIFT "
                                  "GROUP_WIDTH HYBRID KV LANES_PROFILE NO_DSPARK NO_OWNER_CONFIG "
                                  "NO_PREFIX_CACHE NO_SCALE_CASE ONLY_CANCEL_CASE ONLY_CONTROL_CASE PACK PREFILL_DECODE "
                                  "PREFILL_PROFILE PREFIX_LINEAGE_ONLY PREFIX_NEXT_TURN_ONLY PREFIX_RAM_ONLY "
                                  "PREFIX_SSD_ONLY PREFIX_TIMING PROFILE PROMPT_LANES_PROFILE "
                                  "PROMPT_PATHS PROMPT_WIDTH Q8 RANKED READOUT_ONLY SKELETON STALL_ONLY TIME WINDOW")
    + _each("INFERNIX_", "DYNAMIC_ABLATION_KV_DTYPE EXPERT_RAM_MIB HYBRID_KV_DTYPE HYBRID_REAL_SCENARIO "
                         "NGRAM_COPIES_PROBE_TOKENS NGRAM_COPIES_SECTIONS NGRAM_TEST_MAX_CONTEXT NGRAM_TEST_NO_GRAPH "
                         "PREEMPTION_REAL_SCENARIO PREFILL_GROUPS_CANDIDATE PREFILL_GROUPS_OFF PREFILL_GROUP_SPEC "
                         "PREFIX_REAL_SCENARIO"))
# Input paths the list does not give.
EXTRA_PATHS = (_each("INFERNIX_TEST_", "ABLATE NGRAM_VOLUME MISTRAL5_STRIPE")
               + _each("INFERNIX_INKLING2_", "LOGITS_GUARD PROMPT_LOGITS_GUARD")
               + ("INFERNIX_DYNAMIC_LORA", "INFERNIX_NGRAM_COPIES_PROBE_PROMPTS"))
OUTPUTS = (_each("INFERNIX_TEST_", "CODEC_DUMP MISTRAL5_TRACE MISTRAL5_VISION_TRACE MUSE_VISION_DUMP SCHEMA_REPORT "
                                   "TOOL_REPORT")
           + _each("INFERNIX_INKLING2_", "DUMP HYBRID_OUT LOGITS_OUT PROMPT_LOGITS_OUT VISION_DUMP")
           + ("INFERNIX_DECIDE_DUMP",))
# Read by tests that are no real-model tests of CTest.
NOT_REAL = _each("INFERNIX_TEST_", "LAN MISTRAL5_CHECKPOINT MUSE_ASSISTANT_METADATA MUSE_NVFP4_METADATA")

# What a skipped arm looks like in a test's output. Counter lines ("taps created 3, skipped 2") match none of these.
SKIPPED_ARM = tuple(re.compile(pattern) for pattern in (
    r"^\s*\(?(?:\d+\.\s*)?(?:skip|skipped|Skip|SKIP)\b(?:\s+[\w.\-]+){0,3}\s*:",
    r"^\s*SKIP\b",
    r"^\s*(?:Need|need|Set|set) INFERNIX_\w+",
    r"^-- case .+: SKIPPED\b",
    r"(?:skipped|not run|left out|omitted|not checked|is not set).*INFERNIX_\w+",
    r"INFERNIX_\w+.*(?:skipped|not run|left out|omitted|not checked|is not set)",
    r"(?::|case|check|control) skipped[:(]|: skipped \(|: not run \(|check did not run",
    r"^\s*part \d+ left out\b",
))


class BuildError(Exception):
    """The build tree cannot be read."""


def skipped_lines(output: list[str]) -> list[str]:
    return [line.strip() for line in output if any(pattern.search(line) for pattern in SKIPPED_ARM)]


def ctest_command() -> list[str]:
    return [shutil.which("ctest") or "C:/Program Files/CMake/bin/ctest.exe"]


def _words(text: str) -> list[str]:
    found = re.findall(r'\[=*\[(.*?)\]=*\]|"((?:[^"\\]|\\.)*)"|([^\s()"]+)', text)
    return [a or b or c for a, b, c in found]


def testfile_commands(build: Path) -> dict[str, list[str]]:
    """Each test's command from the CTestTestfile.cmake files: ctest's JSON leaves it out while the executable is not
    built."""
    commands: dict[str, list[str]] = {}
    for file in build.rglob("CTestTestfile.cmake"):
        for line in file.read_text(encoding="utf-8", errors="replace").splitlines():
            text = line.strip()
            if not text.startswith("add_test(") or not text.endswith(")"):
                continue
            words = _words(text[len("add_test("):-1])
            if len(words) < 2 or words[1] == "NOT_AVAILABLE":
                continue
            if words[0] not in commands or "/Release/" in words[1]:
                commands[words[0]] = words[1:]
    return commands


def registered(build: Path, label: str) -> list[dict]:
    listing = subprocess.run(ctest_command() + ["--test-dir", str(build), "-C", "Release", "--show-only=json-v1"],
                             capture_output=True)
    try:
        found = json.loads(listing.stdout.decode("utf-8", "replace"))["tests"]
    except (ValueError, KeyError) as exc:
        said = listing.stderr.decode("utf-8", "replace").strip()
        raise BuildError(f"{build}: ctest --show-only=json-v1 gave no test list ({said or exc})") from exc
    commands = testfile_commands(build)
    out = []
    for test in found:
        properties = {p["name"]: p["value"] for p in test.get("properties", [])}
        if label in properties.get("LABELS", []):
            out.append({"name": test["name"], "command": test.get("command") or commands.get(test["name"], []),
                        "fixtures": {f for k, values in properties.items() if k.startswith("FIXTURES_") for f in values},
                        "environment": {v.split("=", 1)[0] for v in properties.get("ENVIRONMENT", [])}})
    return out


def family(name: str) -> str:
    found = re.match(r"infernix_(?:conformance_)?(%s)_" % "|".join(FAMILIES), name)
    if found:
        return found.group(1)
    return "qwen3_5" if name == "infernix_conformance_real_test" else "other"


@functools.lru_cache(maxsize=None)
def target_sources(tests: Path) -> dict[str, list[Path]]:
    sources: dict[str, list[Path]] = {}
    for file in [*tests.rglob("*.cmake"), *tests.rglob("CMakeLists.txt")]:
        text = re.sub(r"(?m)^\s*#.*$", "", file.read_text(encoding="utf-8", errors="replace"))
        for call in re.finditer(r"\b(?:infernix_add_test|infernix_add_real_case|add_executable)\(\s*([\w.]+)([^)]*)\)",
                                text):
            for word in _words(call.group(2)):
                if not word.endswith((".cpp", ".cu")):
                    continue
                word = word.replace("${CMAKE_CURRENT_LIST_DIR}", file.parent.as_posix())
                word = word.replace("${PROJECT_SOURCE_DIR}", tests.parent.as_posix())
                for path in (Path(word), file.parent / word, tests / word):
                    if path.is_file():
                        sources.setdefault(call.group(1), []).append(path.resolve())
                        break
    return sources


@functools.lru_cache(maxsize=None)
def case_sources(tests: Path, name: str) -> dict[str, Path]:
    members = {}
    for file in (tests / "models" / name).rglob("*.cpp"):
        for found in re.finditer(r"INFERNIX_REAL_TEST(?:_REPEATABLE)?\(\s*(\w+)",
                                 file.read_text(encoding="utf-8", errors="replace")):
            members[found.group(1)] = file
    return members


def sources_of(command: list[str], tests: Path) -> list[Path] | None:
    """The test's own source files, or None when they cannot be told."""
    if not command:
        return None
    target = Path(command[0]).stem
    if target == "cmake" and "-E" in command:
        return []  # a file operation between two tests: it reads no variable
    if scripts := [word for word in command[1:] if word.endswith(".py")]:
        found = [path for word in scripts for path in (Path(word), *tests.rglob(Path(word).name)) if path.is_file()]
        return found[:len(scripts)] or None
    if real := re.fullmatch(r"infernix_(\w+)_real_cases", target):
        members = case_sources(tests, real.group(1))
        cases = [word for i, word in enumerate(command[1:]) if i == 0 or command[i] == "+"]
        if not cases or any(case not in members for case in cases):
            return None
        return [members[case] for case in cases]
    return target_sources(tests).get(target)


def variables_read(sources: list[Path], tests: Path) -> set[str]:
    """The INFERNIX_ names the sources and the test headers they include hold as string literals."""
    names: set[str] = set()
    queue, seen = list(sources), set()
    while queue:
        file = queue.pop().resolve()
        if file in seen:
            continue
        seen.add(file)
        text = file.read_text(encoding="utf-8", errors="replace")
        names.update(re.findall(r"[\"'](INFERNIX_[A-Z0-9_]*[A-Z0-9])[\"']", text))
        for include in re.findall(r'(?m)^\s*#include\s+"([^"]+)"', text):
            for path in (file.parent / include, tests / include):
                if path.is_file():
                    queue.append(path)
                    break
    return names


def resolve(entries: dict, qwen4: str) -> dict[str, str]:
    """The variables the list can give."""
    out = {}
    for variable, source in VARIABLES.items():
        value = entries.get(qwen4 if source.key == QWEN4 else source.key, {}).get(source.field)
        if value is not None:
            out[variable] = value.removesuffix(source.strip)
    for variable, source in PROPERTIES.items():
        if entries.get(source.key, {}).get(source.field):
            out[variable] = "1"
    return out


@dataclass
class Plan:
    test: dict
    reads: set[str] | None  # None: the sources cannot be told
    given: dict[str, str]
    withheld: list[str]

    def unset(self, environment: dict[str, str]) -> list[str]:
        """The path variables the test reads that neither the list, the caller nor ctest sets."""
        name = family(self.test["name"])
        prefixes = {"qwen4": ("INFERNIX_QWEN4_", "INFERNIX_TEST_QWEN4_"), "inkling2": ("INFERNIX_INKLING2_",
                    "INFERNIX_TEST_INKLING_"), "mistral5": ("INFERNIX_TEST_MISTRAL5_",),
                    "muse_glimmer": ("INFERNIX_TEST_MUSE_",)}
        out = []
        for variable in sorted(self.reads or ()):
            source = VARIABLES.get(variable)
            if source is None or source.optional or variable in self.given or environment.get(variable):
                continue
            # A shared header names every family's variable: keep this family's.
            owner = next((key for key, starts in prefixes.items() if variable.startswith(starts)), "qwen3_5")
            if variable not in self.test["environment"] and (name == "other" or owner == name):
                out.append(variable)
        return out


def plan(test: dict, values: dict[str, str]) -> Plan:
    sources = sources_of(test["command"], TESTS)
    reads = None if sources is None else variables_read(sources, TESTS)
    given = dict(values)
    withheld = []
    if sources is None or any("invariance" in path.name for path in sources):
        withheld = [v for v in ADAPTERS if given.pop(v, None) is not None]
    return Plan(test, reads, given, withheld)


def not_built(command: list[str]) -> str | None:
    for word in command:
        if (word == command[0] or word.endswith(".exe")) and Path(word).is_absolute() and not Path(word).is_file():
            return word
    return None


def run_group(build: Path, members: list[Plan], out: Path) -> dict[str, dict]:
    """Run a fixture-connected group once. Keep each JUnit receipt, including auto-added fixtures."""
    names = [p.test["name"] for p in members]
    name = names[0]
    pattern = re.escape(name) if len(names) == 1 else "(" + "|".join(map(re.escape, names)) + ")"
    for member in members:
        if absent := not_built(member.test["command"]):
            return {n: {"outcome": "not run", "output": [], "note": f"not built: {absent}"} for n in names}
    environment = {**os.environ, **members[0].given}
    scratch = out / "scratch" / f"{name}-{time.time_ns()}"
    scratch.parent.mkdir(parents=True, exist_ok=True)
    for variable in SCRATCH:
        environment[variable] = str(scratch)
    junit = out / "junit" / f"{name}.xml"
    junit.parent.mkdir(parents=True, exist_ok=True)
    junit.unlink(missing_ok=True)
    started = time.monotonic()
    with gpu_session.child_options() as lease:
        done = subprocess.run(ctest_command() + ["--test-dir", str(build), "-C", "Release", "-R", f"^{pattern}$",
                                                 "-V", "--output-junit", str(junit)],
                              env=environment, capture_output=True, **lease)
    wall = time.monotonic() - started
    text = done.stdout.decode("utf-8", "replace") + done.stderr.decode("utf-8", "replace")
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "logs" / f"{name}.log").write_text(text, encoding="utf-8")
    try:
        cases = {c.get("name"): c for c in ElementTree.parse(junit).getroot().iter("testcase")}
    except (OSError, ElementTree.ParseError):
        cases = {}
    results = {}
    for n in dict.fromkeys([*names, *cases]):
        number = re.search(rf"(?m)^\s*Start\s+(\d+): {re.escape(n)}\s*$", text)
        prefix = f"{number.group(1)}: " if number else None
        output = [line[len(prefix):] for line in text.splitlines() if prefix and line.startswith(prefix)]
        case = cases.get(n)
        if case is None:
            results[n] = {"outcome": "failed", "output": output, "seconds": wall,
                          "note": f"ctest reported no result (exit {done.returncode})"}
            continue
        status, skip = case.get("status"), case.find("skipped")
        if case.find("failure") is not None or case.find("error") is not None:
            outcome = "failed"
        elif status == "disabled" or skip is not None:
            outcome = "not run"
        else:
            outcome = "passed" if status == "run" else "failed"
        results[n] = {"outcome": outcome, "output": output, "seconds": float(case.get("time") or wall),
                      "note": f"ctest status {status}" if outcome == "failed" else "disabled" if status == "disabled" else ""}
    if done.returncode and not any(r["outcome"] == "failed" for r in results.values()):
        results[name].update(outcome="failed", note=f"ctest exit {done.returncode}")
    return results


def explain(chosen: Plan, result: dict) -> str:
    """Why a test or an arm did not run: the variables its own lines name, else those its sources read."""
    environment = dict(os.environ)
    lines = skipped_lines(result["output"])
    named = sorted({v for line in lines for v in re.findall(r"INFERNIX_\w*[A-Z0-9]", line)
                    if v not in chosen.given and not environment.get(v) and v not in chosen.test["environment"]})
    parts = [result["note"]] if result["note"] else []
    if named:
        parts.append("missing " + ", ".join(named))
    elif not lines and not result["note"]:
        if chosen.reads is None:
            parts.append("variables unknown")
        elif unset := chosen.unset(environment):
            parts.append("unset: " + ", ".join(unset))
        elif unset := sorted(v for v in chosen.reads if not environment.get(v) and v not in chosen.given
                             and (v in OUTPUTS or v in EXTRA_PATHS or (v in VARIABLES and VARIABLES[v].optional))):
            parts.append("the output gives no reason; unset optional or output variables it reads: " + ", ".join(unset))
        else:
            parts.append("the output gives no reason")
    if withheld := [v for v in named if v in chosen.withheld]:
        parts.append(f"{', '.join(withheld)} withheld: the invariance case would run with the adapter")
    parts += [f"\"{line}\"" for line in lines[:6]]
    if len(lines) > 6:
        parts.append(f"and {len(lines) - 6} more lines (see the log)")
    return "; ".join(parts)


def run(build: Path, plans: list[Plan], out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    groups: dict[str, list[str]] = {"passed": [], "failed": [], "not run": [], "passed with a skipped arm": []}
    timed: list[tuple[float, str]] = []
    remaining = list(plans)
    results = {}
    selected = {p.test["name"]: p for p in plans}
    while remaining:
        first = remaining.pop(0)
        members = [first]
        fixtures = set()
        for member in members:
            fixtures.update(member.test.get("fixtures", ()))
            for other in remaining.copy():
                if fixtures.intersection(other.test.get("fixtures", ())):
                    if first.given != other.given:
                        raise BuildError("incompatible environments for shared CTest fixtures")
                    members.append(other)
                    remaining.remove(other)
        print("running " + ", ".join(p.test["name"] for p in members), flush=True)
        receipts = run_group(build, members, out)
        for name in receipts:
            if name not in selected:
                selected[name] = Plan({"name": name, "environment": set()}, None, first.given, [])
        results.update(receipts)
    for number, chosen in enumerate(selected.values(), 1):
        name = chosen.test["name"]
        print(f"[{number}/{len(selected)}] {name}", flush=True)
        result = results[name]
        outcome = result["outcome"]
        if outcome == "passed" and skipped_lines(result["output"]):
            outcome = "passed with a skipped arm"
        detail = result["note"] if outcome in ("passed", "failed") else explain(chosen, result)
        groups[outcome].append(f"{name}: {detail}" if detail else name)
        print(f"  {outcome}" + (f": {detail}" if detail else ""), flush=True)
        seconds = result.get("seconds")  # none for a test that was not started
        if seconds is not None:
            timed.append((seconds, name))
        with (out / "results.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"test": name, "outcome": outcome, "detail": detail, "seconds": seconds,
                                     "variables": chosen.given}) + "\n")
    print("\n" + ", ".join(f"{len(names)} {outcome}" for outcome, names in groups.items()))
    for outcome in ("failed", "not run", "passed with a skipped arm"):
        if groups[outcome]:
            print(f"{outcome}:\n  " + "\n  ".join(groups[outcome]))
    if timed:
        longest = sorted(timed, reverse=True)[:10]
        print("longest:\n  " + "\n  ".join(f"{seconds:8.1f} s  {name}" for seconds, name in longest))
    if groups["failed"]:
        return 1
    return 3 if groups["not run"] or groups["passed with a skipped arm"] or not plans else 0


def main(argv: list[str] | None = None) -> int:
    description = __doc__.replace("{switches}", ", ".join(SWITCHES)).replace("{outputs}", ", ".join(OUTPUTS))
    description = description.replace("{extra}", ", ".join(EXTRA_PATHS))
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", type=Path, required=True, help="a configured CMake build tree")
    parser.add_argument("--artifacts", type=Path, required=True, help="the artifact list (LOCAL.json)")
    parser.add_argument("--out", type=Path, help="directory of the logs and results.jsonl")
    parser.add_argument("--family", action="append", choices=FAMILIES, help="only these families; repeatable")
    parser.add_argument("--only", metavar="REGEX", help="only tests whose name matches")
    parser.add_argument("--label", default="real", help="the CTest label to run (real, real_case, artifact_pass)")
    parser.add_argument("--qwen4-artifact", default="rc", metavar="KEY",
                        help="the list entry the Qwen4 tests run on (default: rc; q4m for the cases of the 35B)")
    parser.add_argument("--list", action="store_true", help="print the tests and their variables; run nothing")
    args = parser.parse_args(argv)
    try:
        entries = artifacts.load(args.artifacts)
        tests = registered(args.build.resolve(), args.label)
    except (artifacts.ListError, BuildError) as exc:
        print(exc, file=sys.stderr)
        return 2
    values = resolve(entries, args.qwen4_artifact)
    plans = [plan(test, values) for test in tests
             if (not args.family or family(test["name"]) in args.family)
             and (not args.only or re.search(args.only, test["name"]))]
    print(f"{len(plans)} of {len(tests)} tests with label {args.label}; Qwen4 tests run on \"{args.qwen4_artifact}\"")
    ambient = sorted(v for v in VARIABLES if v not in values and os.environ.get(v))
    if ambient:
        print("taken from your environment, not from the list: " + ", ".join(ambient))
    if args.list:
        for chosen in plans:
            absent = not_built(chosen.test["command"])
            unset = chosen.unset(dict(os.environ))
            state = "variables unknown" if chosen.reads is None else "unset: " + ", ".join(unset) if unset else "set"
            print(f"{chosen.test['name']}  [{state}{'; not built' if absent else ''}]")
        print(f"{sum(p.reads is None for p in plans)} with unknown variables, "
              f"{sum(bool(p.unset(dict(os.environ))) for p in plans)} with an unset path variable")
        return 0
    if args.out is None:
        parser.error("--out is needed to run tests")
    with gpu_session.session():
        return run(args.build.resolve(), plans, args.out.resolve())


if __name__ == "__main__":
    sys.exit(main())
