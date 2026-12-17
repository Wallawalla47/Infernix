"""tools/bench/basalt_parity.py: the fixture prompts, the run plan and the community summary."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "bench"))

import basalt_parity as parity  # noqa: E402


def write_fixtures(directory: Path) -> None:
    (directory / "conv.ids").write_text("1,2,3\n", encoding="utf-8")
    (directory / "struct.ids").write_text("4,5\n", encoding="utf-8")
    (directory / "prose.ids").write_text("6\n", encoding="utf-8")
    (directory / "prefill.ids").write_text("10,11\n20,21,22\n30\n", encoding="utf-8")


def test_filler_prompt_cuts_and_repeats_the_body() -> None:
    parts = [[10, 11], [20, 21, 22], [30]]
    prompt = parity.filler_prompt(parts, 7, random.Random(1))
    assert prompt[:2] == [10, 11] and prompt[-1] == 30
    assert prompt[2 + parity.FILLER_RANDOM_IDS:-1] == [20, 21, 22, 20, 21, 22, 20]
    assert len(prompt) == 2 + parity.FILLER_RANDOM_IDS + 7 + 1
    assert all(parity.RANDOM_ID_RANGE[0] <= t < parity.RANDOM_ID_RANGE[1] for t in prompt[2:6])


def test_fitted_context_rounds_up() -> None:
    assert parity.fitted_context(100, 1200) == 1536
    assert parity.fitted_context(1, 1) == 256


def test_plan_runs_greedy_struct_once_and_fits_the_chart_context(tmp_path: Path) -> None:
    write_fixtures(tmp_path)
    args = argparse.Namespace(fixtures=tmp_path, arms=["plain", "mtp"], suite="both", seeds=3, route_trace_arm="mtp")
    jobs = parity.plan(args)
    community = [j for j in jobs if j[0] == "community" and j[1] == "plain"]
    names = [j[2] for j in community]
    assert names.count("struct") == 1 and names.count("conv") == 3 and names.count("prose") == 3
    assert {"prefill16384", "prefill65536"} <= set(names)
    traced = [j for j in jobs if j[8]]
    assert {j[1] for j in traced} == {"mtp"} and {j[3] for j in traced} == {0} and len(traced) == 3
    for job in jobs:
        if job[0] == "chart":
            assert len(job[4]) + job[5] <= parity.CHART_MAX_CONTEXT


def test_exit_code_fails_on_nothing_measured() -> None:
    def run(report: dict | None, code: int = 0, problems: list[str] | None = None) -> parity.Run:
        return parity.Run("community", "mtp", "struct", 0, report, code, 1.0, problems or [])

    measured = {"tests": [{"decode_output_tok_s_mean": 100.0, "decode_seconds_mean": 2.0,
                           "reps": [{"generated_output_tokens": 201}]}]}
    assert parity.exit_code([run(measured), run(measured)]) == 0
    # A struct text that differs from Basalt's (another quantization) is a note, not a failure.
    assert parity.exit_code([run(measured, problems=["struct generated 7000 tokens, Basalt 7230: the texts differ"])]) == 0
    # A process that exited 0 without writing its measurement, a failed process, or no runs at all: nothing certified.
    assert parity.exit_code([run(measured), run(None)]) == 1
    assert parity.exit_code([run(measured), run(measured, code=3)]) == 1
    assert parity.exit_code([]) == 1


def test_community_decode_tps_is_token_weighted_per_seed() -> None:
    def run(name: str, seed: int, tokens: int, seconds: float) -> parity.Run:
        report = {"tests": [{"decode_output_tok_s_mean": (tokens - 1) / seconds, "decode_seconds_mean": seconds,
                             "reps": [{"generated_output_tokens": tokens}], "speculative": {}}]}
        return parity.Run("community", "mtp", name, seed, report, 0, 1.0)

    runs = [run("struct", 0, 1001, 2.0)]
    for seed in (0, 1):
        runs += [run("conv", seed, 101, 1.0), run("prose", seed, 201, 1.0 + seed)]
    summary = parity.summarize(runs)["community"]["mtp"]
    per_seed = summary["decode_tps"]["per_seed"]
    # Seed 0: (100 + 1000 + 200) / (1 + 2 + 1); seed 1 reuses the greedy struct run.
    assert per_seed == [1300 / 4.0, 1300 / 5.0]
    assert summary["conv"]["decode_tok_s"] == 100.0


def test_the_same_case_has_the_same_prompt_in_every_arm_and_arm_order() -> None:
    """RX-554: one generator advanced across arms gave plain and dflash2 different chart prompts."""
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        write_fixtures(Path(directory))

        def prompts(arms: list[str]) -> dict[tuple[str, str], list[int]]:
            args = argparse.Namespace(fixtures=directory, arms=arms, suite="both", seeds=1, route_trace_arm="none")
            return {(j[1], j[2]): j[4] for j in parity.plan(args)}

        forward, backward = prompts(["plain", "dflash2"]), prompts(["dflash2", "plain"])
    for case in ("chart16384-t0", "chart16384-t1", "prefill16384", "prefill65536"):
        assert forward[("plain", case)] == forward[("dflash2", case)] == backward[("plain", case)]


def fake_bench(monkeypatch, tmp_path: Path, *, code: int, report: dict | None) -> parity.Run:
    """run_bench with the child stubbed: it exits `code` and writes `report` (when given) to --output-file."""
    def fake_run(command, **kwargs):
        if report is not None:
            Path(command[command.index("--output-file") + 1]).write_text(json.dumps(report), encoding="utf-8")
        return subprocess.CompletedProcess(command, code)

    monkeypatch.setattr(parity.subprocess, "run", fake_run)
    args = argparse.Namespace(out=tmp_path, bench="bench", model="m", ngram_volume=None, draft_model=None,
                              extra_arg=[], timeout=10.0)
    return parity.run_bench(args, "community", "plain", "conv", 0, [1, 2], 10, 0.0, 256, False)


def test_a_failed_child_leaves_no_stale_numbers_and_an_empty_test_row_is_not_a_measurement(
        tmp_path: Path, monkeypatch) -> None:
    """RX-555, DR-599."""
    stale = {"tests": [{"decode_output_tok_s_mean": 123.0, "decode_seconds_mean": 2.0,
                        "reps": [{"generated_output_tokens": 201}]}]}
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "community-plain-conv-s0.json").write_text(json.dumps(stale), encoding="utf-8")

    failed = fake_bench(monkeypatch, tmp_path, code=1, report=None)
    assert failed.report is None and parity.summarize([failed])["community"]["plain"]["conv"][
        "decode_tok_s"] is None
    assert parity.exit_code([failed]) == 1

    # A child that wrote rows and then failed contributes no figure either.
    partial = fake_bench(monkeypatch, tmp_path, code=2, report=stale)
    assert parity.figures(partial) == {}
    assert parity.summarize([partial])["community"]["plain"]["conv"]["decode_tok_s"] is None

    unrelated = fake_bench(monkeypatch, tmp_path, code=0, report={"tests": [{"label": "x"}]})
    assert any("no usable measurement" in p for p in unrelated.problems)
    assert parity.exit_code([unrelated]) == 1
    nan = fake_bench(monkeypatch, tmp_path, code=0, report={"tests": [dict(
        stale["tests"][0], decode_output_tok_s_mean=float("nan"))]})
    assert parity.exit_code([nan]) == 1
    assert parity.exit_code([fake_bench(monkeypatch, tmp_path, code=0, report=stale)]) == 0
