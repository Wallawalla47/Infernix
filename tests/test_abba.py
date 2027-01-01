"""tools/bench/abba.py: statistics, schedule and per-sample evidence checks (no GPU)."""

import json
import math

import pytest

from tools.bench import abba


@pytest.fixture(autouse=True)
def private_lock(tmp_path, monkeypatch):
    monkeypatch.setenv("INFERNIX_GPU_LOCK", str(tmp_path / "gpu.lock"))
    monkeypatch.delenv("INFERNIX_GPU_SESSION", raising=False)


def test_wilcoxon_exact_matches_known_values():
    # Five positive differences: the most extreme of 2^5 sign patterns, two-sided p = 2/32.
    assert math.isclose(abba.wilcoxon_signed_rank([1, 2, 3, 4, 5]), 2 / 32)
    # Symmetric differences give p = 1.
    assert abba.wilcoxon_signed_rank([1, -1, 2, -2]) == 1.0
    # Zeros are dropped; nothing left means no evidence.
    assert abba.wilcoxon_signed_rank([0.0, 0.0]) == 1.0


def test_wilcoxon_ties_and_normal_branch_agree_in_direction():
    small = abba.wilcoxon_signed_rank([1.0, 1.0, 2.0, 3.0, -0.5, 4.0])
    assert 0.0 < small < 0.2
    large = abba.wilcoxon_signed_rank([1.0 + 0.01 * i for i in range(30)])
    assert large < 1e-5


def test_holm_is_monotone_and_bounded():
    adjusted = abba.holm([0.01, 0.04, 0.03])
    assert adjusted == [0.03, 0.06, 0.06]
    assert all(p <= 1.0 for p in abba.holm([0.9, 0.8, 0.7]))


def test_schedule_balances_positions():
    order = abba.schedule(["a", "b"], 4)
    assert order == [["a", "b"], ["b", "a"], ["a", "b"], ["b", "a"]]
    three = abba.schedule(["a", "b", "c"], 6)
    firsts = [block[0] for block in three]
    assert set(firsts) == {"a", "b", "c"}


def test_parse_switches_and_sample_checks():
    record = "INFERNIX_TMP_STAGING_SLOTS=64 | INFERNIX_TMP_QSA_PROMPT_V2=unset"
    assert abba.parse_switches(record) == {"INFERNIX_TMP_STAGING_SLOTS": "64",
                                           "INFERNIX_TMP_QSA_PROMPT_V2": "unset"}
    arm = abba.Arm("slots", env={"INFERNIX_TMP_STAGING_SLOTS": "64"},
                   args=["--fast-path", "dflash2-pairs"],
                   expect_switches={"INFERNIX_TMP_STAGING_SLOTS": "64"})
    good = abba.Sample("slots", 0, 0, {"config": {"temporary_switches": record,
                                                       "fast_paths": "dflash2-pairs"}},
                       "PCIe link to the GPU: 27.9 GB/s\n", 0, 1.0)
    abba.check_sample(good, arm, 20.0)
    assert good.problems == []
    bad = abba.Sample("slots", 0, 0, {"config": {"temporary_switches": "INFERNIX_TMP_STAGING_SLOTS=unset",
                                                      "fast_paths": ""}},
                      "PCIe link to the GPU: 3.0 GB/s\n", 0, 1.0)
    abba.check_sample(bad, arm, 20.0)
    assert len(bad.problems) == 3  # switch unset, fast path missing, link probe flake


def machine_report(width=16, *, generation=5, max_width=16, decode=100.0, probe=True):
    """A report with the machine probe and one test, as infernix_bench writes them."""
    machine = {"pcie_generation": generation,
               "pcie_width": width if probe else None,  # null when the probe measured nothing
               "pcie_max_generation": 5, "pcie_max_width": max_width, "h2d_gbps": 57.8}
    return {"machine": machine, "config": {"temporary_switches": "", "fast_paths": ""},
            "tests": [{"label": "t", "decode_output_tok_s_mean": decode}]}


def test_link_of_reads_the_report_probe_and_says_what_it_cannot():
    link = abba.link_of(machine_report(width=8, max_width=16))
    assert (link.generation, link.width, link.max_width) == (5, 8, 16)
    assert str(link) == "gen5 x8"
    assert link.full == "gen5 x8 of gen5 x16"
    assert link.order < abba.link_of(machine_report(width=16)).order  # narrowest sorts first

    # A report whose probe measured nothing still shows the generation it read; one with no machine
    # block (an older schema) shows neither.
    unprobed = abba.link_of(machine_report(probe=False))
    assert unprobed.width is None and str(unprobed) == "gen5 x?" and unprobed.order == (0, 5)
    for report in ({"tests": []}, None):
        blank = abba.link_of(report)
        assert blank.width is None and str(blank) == "gen? x?" and blank.order == (0, 0)


def test_the_link_guard_says_what_a_width_fails_to_show():
    assert abba.link_problem(abba.link_of(machine_report(width=8)), None) is None
    assert abba.link_problem(abba.link_of(machine_report(width=8)), 8) is None
    assert abba.link_problem(abba.link_of(machine_report(width=8)), 16) == "link width gen5 x8 (expected x16)"
    assert "cannot be checked against x16" in abba.link_problem(abba.link_of({"tests": []}), 16)


def test_check_sample_drops_a_sample_that_ran_on_the_wrong_link():
    arm = abba.Arm("base")
    report = {"config": {"temporary_switches": "", "fast_paths": ""},
              "machine": {"pcie_width": 8, "pcie_generation": 5}}
    wrong = abba.Sample("base", 0, 0, report, "PCIe link to the GPU: 28.9 GB/s\n", 0, 1.0)
    abba.check_sample(wrong, arm, 20.0, expect_width=16)
    assert wrong.problems == ["link width gen5 x8 (expected x16)"]
    # The bandwidth probe alone cannot see this: an x8 card still reads a plausible 28.9 GB/s.
    same_but_unguarded = abba.Sample("base", 0, 0, report, "PCIe link to the GPU: 28.9 GB/s\n", 0, 1.0)
    abba.check_sample(same_but_unguarded, arm, 20.0)
    assert same_but_unguarded.problems == []

    unprobed = abba.Sample("base", 0, 0, {"config": {}, "machine": {}}, "", 0, 1.0)
    abba.check_sample(unprobed, arm, 20.0, expect_width=16)
    assert len(unprobed.problems) == 1 and "no PCIe link width in the report" in unprobed.problems[0]

    right = abba.Sample("base", 0, 0, machine_report(width=16), "", 0, 1.0)
    abba.check_sample(right, arm, 20.0, expect_width=16)
    assert right.problems == []


def test_a_link_that_changed_mid_run_excludes_its_samples_instead_of_pairing_them():
    arms = {"base": abba.Arm("base"), "new": abba.Arm("new")}
    widths = [16, 16, 8, 16, 16]

    def build():
        samples = []
        for block, (base, new, width) in enumerate(zip([100, 101, 99, 100, 102], [104, 105, 103, 103, 106],
                                                       widths)):
            for arm, value in (("base", base), ("new", new)):
                samples.append(abba.Sample(arm, block, block, machine_report(width=width, decode=value),
                                           "", 0, 1.0))
        return samples

    metric = [{"name": "decode_output_tok_s"}]
    samples = build()
    results = abba.analyse(samples, arms, "base", metric, None, 0.15)
    assert results["link"]["width"] == 16 and results["link"]["widths"] == [8, 16]
    assert len(results["excluded"]) == 2  # both of the x8 block's samples
    assert all("differs from this run's x16" in problem for item in results["excluded"]
               for problem in item["problems"])
    assert results["metrics"]["decode_output_tok_s"]["arms"][0]["pairs"] == 4

    # With an explicit expectation the width is that expectation, not the run's own majority, so the
    # four x16 blocks leave and the one x8 block is the only pair left.
    samples = build()
    for sample in samples:  # what the runner does for every process it starts
        abba.check_sample(sample, arms[sample.arm], 0.0, 8)
    results = abba.analyse(samples, arms, "base", metric, None, 0.15, expect_width=8)
    assert results["link"]["width"] == 8 and results["link"]["run"] == "gen5 x8"
    assert len(results["excluded"]) == 8
    assert all("expected x8" in problem for item in results["excluded"] for problem in item["problems"])
    assert results["metrics"]["decode_output_tok_s"]["arms"][0]["pairs"] == 1


def test_a_report_without_a_probe_is_counted_not_quietly_ignored():
    samples = [abba.Sample("base", 0, 0, machine_report(probe=False), "", 0, 1.0),
               abba.Sample("base", 1, 0, machine_report(width=8), "", 0, 1.0),
               abba.Sample("base", 2, 0, {"tests": []}, "", 0, 1.0)]
    link = abba.apply_link_guard(samples, None)
    assert link["width"] == 8 and link["without_probe"] == 2 and link["run"] == "gen5 x8"
    assert all(not s.problems for s in samples)  # with no expectation, an old report is not a fault

    # A run asked for one width and given another: the evidence says so instead of naming a link it
    # never saw.
    link = abba.apply_link_guard(samples, 16)
    assert link == {"run": None, "width": 16, "expected": 16, "widths": [8], "without_probe": 2}


def test_the_run_refuses_to_start_on_a_link_it_did_not_ask_for(tmp_path, monkeypatch, capsys):
    arms_file = tmp_path / "arms.json"
    arms_file.write_text(json.dumps({"bench": "infernix_bench", "control": "base",
                                     "arms": [{"name": "base"}, {"name": "new"}],
                                     "metrics": [{"name": "decode_output_tok_s"}]}), encoding="utf-8")
    calls = []

    def stub(arm, config, out, tag, extra, timeout):
        calls.append(arm.name)
        return abba.Sample(arm.name, -1, -1, machine_report(width=8, decode=100.0), "", 0, 1.0)

    monkeypatch.setattr(abba, "run_sample", stub)
    code = abba.main([str(arms_file), "--out", str(tmp_path / "out"), "--expect-width", "16"])
    assert code == 4
    assert calls == ["base"]  # only the discarded warm-up ran; the measured blocks never started
    printed = capsys.readouterr()
    assert "refusing to start: link width gen5 x8 (expected x16)" in printed.err
    assert "link probe in the warm-up report: gen5 x8 of gen5 x16" in printed.out


def test_the_arm_file_can_carry_the_link_guard_for_everyone_who_uses_it(tmp_path, monkeypatch, capsys):
    arms_file = tmp_path / "arms.json"
    arms_file.write_text(json.dumps({"bench": "infernix_bench", "control": "base", "expect_width": 16,
                                     "arms": [{"name": "base"}, {"name": "new"}],
                                     "metrics": [{"name": "decode_output_tok_s"}]}), encoding="utf-8")
    monkeypatch.setattr(abba, "run_sample",
                        lambda arm, config, out, tag, extra, timeout: abba.Sample(
                            arm.name, -1, -1, machine_report(width=8), "", 0, 1.0))
    assert abba.main([str(arms_file), "--out", str(tmp_path / "out")]) == 4
    capsys.readouterr()


def test_a_run_starts_and_reports_the_link_when_the_probe_agrees(tmp_path, monkeypatch, capsys):
    arms_file = tmp_path / "arms.json"
    arms_file.write_text(json.dumps({"bench": "infernix_bench", "control": "base",
                                     "arms": [{"name": "base"}, {"name": "new"}],
                                     "metrics": [{"name": "decode_output_tok_s"}]}), encoding="utf-8")
    calls: list[str] = []
    sessions = set()

    def stub(arm, config, out, tag, extra, timeout):
        assert abba.gpu_session._try_lock(abba.gpu_session.lock_path()) is None
        sessions.add(abba.os.environ["INFERNIX_GPU_SESSION"])
        calls.append(tag)
        block = int(tag.split("-")[0][1:]) if tag.startswith("b") else -1
        decode = 100.0 + block + (4.0 if arm.name != "base" else 0.0)
        return abba.Sample(arm.name, block, 0, machine_report(width=16, decode=decode), "", 0, 1.0)

    monkeypatch.setattr(abba, "run_sample", stub)
    out = tmp_path / "out"
    assert abba.main([str(arms_file), "--out", str(out), "--expect-width", "16", "--blocks", "3",
                     "--no-noise-arm"]) == 0
    printed = capsys.readouterr().out
    assert "link probe in the warm-up report: gen5 x16 of gen5 x16" in printed
    assert len(sessions) == 1
    assert len(calls) == 7  # the warm-up plus three blocks of two arms
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["link"] == {"run": "gen5 x16", "width": 16, "expected": 16, "widths": [16],
                              "without_probe": 0}
    row = summary["metrics"]["decode_output_tok_s"]["arms"][0]
    assert row["pairs"] == 3 and row["better"] == 3


def test_report_and_summary_record_the_link_the_run_ran_on(tmp_path):
    arms = {"base": abba.Arm("base"), "new": abba.Arm("new")}
    samples = []
    for block, (base, new) in enumerate([(100, 104), (101, 105), (99, 103)]):
        samples.append(abba.Sample("base", block, 0, machine_report(width=8, decode=base), "", 0, 1.0))
        samples.append(abba.Sample("new", block, 1, machine_report(width=8, decode=new), "", 0, 1.0))
    results = abba.analyse(samples, arms, "base", [{"name": "decode_output_tok_s"}], None, 0.15)
    out = tmp_path / "out"
    out.mkdir()
    abba.write_report(out, results, {"control": "base"}, None, 0.05)
    assert "PCIe link: `gen5 x8`" in (out / "report.md").read_text(encoding="utf-8")
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["link"]["width"] == 8

    # A run that was guarded to one width and probed another says so in the same line.
    results["link"] = abba.apply_link_guard(
        [abba.Sample("base", 0, 0, machine_report(width=8), "", 0, 1.0)], 16)
    abba.write_report(out, results, {"control": "base"}, None, 0.05)
    assert "PCIe link: no report probed the guarded x16" in (out / "report.md").read_text(
        encoding="utf-8")

    results["link"] = abba.apply_link_guard(
        [abba.Sample("base", 0, 0, machine_report(width=16), "", 0, 1.0)], 16)
    abba.write_report(out, results, {"control": "base"}, None, 0.05)
    assert "PCIe link: `gen5 x16`, guarded at x16" in (out / "report.md").read_text(encoding="utf-8")


def test_analyse_pairs_by_block():
    def report(value):
        return {"tests": [{"label": "t", "decode_output_tok_s_mean": value}]}

    arms = {"base": abba.Arm("base"), "new": abba.Arm("new")}
    samples = []
    for block, (base, new) in enumerate([(100, 104), (101, 105), (99, 103), (100, 103), (102, 106)]):
        samples.append(abba.Sample("base", block, 0, report(base), "", 0, 1.0))
        samples.append(abba.Sample("new", block, 1, report(new), "", 0, 1.0))
    results = abba.analyse(samples, arms, "base", [{"name": "decode_output_tok_s"}], None, 0.15)
    row = results["metrics"]["decode_output_tok_s"]["arms"][0]
    assert row["pairs"] == 5 and row["better"] == 5
    assert math.isclose(row["p"], 2 / 32)
    assert row["pooled_mean_ratio"] > 1.03


def test_replay_bench_metrics_read_the_last_release_line():
    def log(per_round):
        return ("replay bench: 10 rounds, 120.000000 ms device time, 20.000000 ms CPU waits, "
                "100.000000 ms less waits (11.000000 ms a round); residency frozen\n"
                f"replay bench: 20 rounds, 240.000000 ms device time, 40.000000 ms CPU waits, "
                f"200.000000 ms less waits ({per_round:.6f} ms a round); residency frozen\n")

    assert abba.replay_value(log(10.0), "replay_ms_per_round") == 10.0
    assert abba.replay_value(log(10.0), "replay_wait_ms") == 40.0
    assert abba.replay_value("no line", "replay_ms_per_round") is None
    arms = {"base": abba.Arm("base"), "new": abba.Arm("new")}
    samples = []
    for block, (base, new) in enumerate([(10.0, 9.9), (10.1, 10.0), (10.0, 9.95), (10.05, 9.97), (10.02, 9.94)]):
        samples.append(abba.Sample("base", block, 0, {"tests": []}, log(base), 0, 1.0))
        samples.append(abba.Sample("new", block, 1, {"tests": []}, log(new), 0, 1.0))
    results = abba.analyse(samples, arms, "base", [{"name": "replay_ms_per_round", "higher_is_better": False}],
                           None, 0.15)
    row = results["metrics"]["replay_ms_per_round"]["arms"][0]
    assert row["pairs"] == 5 and row["better"] == 5


def paired(arm_values, control_values, higher=True, metric="decode_output_tok_s"):
    """analyse() over one arm and its control, one pair per list position."""
    arms = {"base": abba.Arm("base"), "new": abba.Arm("new")}
    samples = []
    for block, (new, base) in enumerate(zip(arm_values, control_values)):
        for name, value in (("base", base), ("new", new)):
            samples.append(abba.Sample(name, block, 0, {"tests": [{"label": "t", f"{metric}_mean": value}]},
                                       "", 0, 1.0))
    results = abba.analyse(samples, arms, "base", [{"name": metric, "higher_is_better": higher}], None, 0.15)
    return results["metrics"][metric]["arms"][0]


def test_the_verdict_follows_the_paired_test_not_the_pooled_mean():
    # 19 pairs lose one unit and one gains a lot: the signed ranks are significantly against the arm, the pooled
    # mean ratio (1.49) is carried by the one outlier. The verdict agrees with the test, the mean is shown apart.
    row = paired([99.0] * 19 + [1101.0], [100.0] * 20)
    assert row["p_holm"] < 0.05 and row["pooled_mean_ratio"] > 1.4 and row["median_ratio"] < 1.0
    assert abba.verdict(row, True, 0.05) == "worse"
    # The same shape for a lower-is-better metric favours the arm.
    row = paired([99.0] * 19 + [1900.0], [100.0] * 20, higher=False)
    assert row["p_holm"] < 0.05 and row["pooled_mean_ratio"] > 1.4
    assert abba.verdict(row, False, 0.05) == "better"


def test_pairs_that_tie_are_counted_and_never_called_worse():
    row = paired([100.0] * 4, [100.0] * 4)
    assert (row["pairs"], row["better"], row["worse"], row["ties"]) == (4, 0, 0, 4)
    assert abba.verdict(row, True, 0.05) == "identical in every pair"
    row = paired([100.0, 100.0, 99.0, 98.0], [100.0] * 4)
    assert (row["better"], row["worse"], row["ties"]) == (0, 2, 2)
    # Two ties are not "worse in every pair", and four pairs can decide nothing either way.
    assert abba.verdict(row, True, 0.05) == "**undecidable: 4 pairs are too few**"
    row = paired([99.0] * 3, [100.0] * 3)
    assert abba.verdict(row, True, 0.05) == "worse in every pair, **undecidable: 3 pairs are too few**"
    row = paired([100.0] * 6 + [99.0, 98.0], [100.0] * 8)
    assert abba.verdict(row, True, 0.05) == "no resolved difference"  # eight pairs could have decided


def interleaved(factors, blocks, noise="base-again"):
    """analyse() and the written files of a run with the noise arm, each arm at a fixed factor of the control."""
    arms = {"base": abba.Arm("base"), **{name: abba.Arm(name) for name in factors}, noise: abba.Arm(noise)}
    samples = []
    for block in range(blocks):
        base = 100.0 + block
        # The noise arm wanders to both sides of the control, as a quiet pair does.
        values = {"base": base, noise: base + (0.1 if block % 2 else -0.1) * (block + 1),
                  **{name: base * factor for name, factor in factors.items()}}
        samples += [abba.Sample(name, block, i, machine_report(decode=value), "", 0, 1.0)
                    for i, (name, value) in enumerate(values.items())]
    return abba.analyse(samples, arms, "base", [{"name": "decode_output_tok_s"}], None, 0.15, noise=noise)


def test_the_noise_arm_does_not_cost_the_real_arm_its_significance():
    """IC-D26: six agreeing pairs give p = 0.031; counted beside the noise arm that became 0.0625, so no arm could
    ever be called better or worse."""
    rows = {r["arm"]: r for r in interleaved({"slow": 0.9}, 6)["metrics"]["decode_output_tok_s"]["arms"]}
    assert math.isclose(rows["slow"]["p_holm"], 2 / 64)
    assert abba.verdict(rows["slow"], True, 0.05) == "worse"
    assert rows["base-again"]["p_holm"] == rows["base-again"]["p"]
    assert abba.verdict(rows["base-again"], True, 0.05) == "no resolved difference"
    # The real arms still share the correction among themselves.
    rows = {r["arm"]: r for r in interleaved({"slow": 0.9, "fast": 1.1}, 8)["metrics"]["decode_output_tok_s"]["arms"]}
    assert math.isclose(rows["slow"]["p_holm"], 2 * 2 / 256)
    assert abba.verdict(rows["slow"], True, 0.05) == "worse" and abba.verdict(rows["fast"], True, 0.05) == "better"


def test_a_noise_arm_that_differs_marks_the_run_noisy(tmp_path):
    results = interleaved({"slow": 0.9, "slower": 0.8}, 6, noise="base-again")
    noise = next(r for r in results["metrics"]["decode_output_tok_s"]["arms"] if r["arm"] == "base-again")
    noise.update(p=2 / 64, p_holm=2 / 64, better=6, worse=0, rank_balance=10.5)
    abba.write_report(tmp_path, results, {"control": "base"}, "base-again", 0.05)
    assert "this run is noisy" in (tmp_path / "report.md").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))["noisy"] is True


def test_a_run_with_too_few_pairs_says_first_that_it_decides_nothing(tmp_path):
    results = interleaved({"slow": 0.9}, 5)
    abba.write_report(tmp_path, results, {"control": "base"}, "base-again", 0.05)
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert report.index("THIS RUN CANNOT DECIDE") < report.index("## decode_output_tok_s")
    assert "`slow` on decode_output_tok_s (5 pairs)" in report and "need 6 blocks" in report
    assert "worse in every pair, **undecidable: 5 pairs are too few**" in report
    # Neither the arm nor the noise arm is reported as showing no difference.
    assert "no resolved difference" not in report and "cannot show that it is quiet" in report
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert {u["arm"] for u in summary["undecidable"]} == {"slow", "base-again"}

    results = interleaved({"slow": 0.9}, 6)
    abba.write_report(tmp_path, results, {"control": "base"}, "base-again", 0.05)
    assert "CANNOT DECIDE" not in (tmp_path / "report.md").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))["undecidable"] == []


def test_blocks_needed_is_the_smallest_even_count_that_can_decide():
    assert [abba.blocks_needed(n, 0.05) for n in (1, 2, 3, 6, 7)] == [6, 8, 8, 8, 10]
    for tests in range(1, 12):
        blocks = abba.blocks_needed(tests, 0.05)
        assert abba.smallest_p(blocks, tests) < 0.05 <= abba.smallest_p(blocks - 2, tests)
        # It is what the test itself gives when every pair agrees and the other arms show nothing.
        p = abba.wilcoxon_signed_rank([float(i + 1) for i in range(blocks)])
        assert math.isclose(min(abba.holm([p] + [1.0] * (tests - 1))), abba.smallest_p(blocks, tests))


def test_the_default_run_resolves_a_slower_arm_and_a_short_one_warns_before_it_starts(tmp_path, monkeypatch, capsys):
    arms_file = tmp_path / "arms.json"
    arms_file.write_text(json.dumps({"bench": "infernix_bench", "control": "base",
                                     "arms": [{"name": "base"}, {"name": "slow"}],
                                     "metrics": [{"name": "decode_output_tok_s"}]}), encoding="utf-8")
    started = []

    def stub(arm, config, out, tag, extra, timeout):
        if not started:
            started.append(capsys.readouterr().err)  # what the user had been told when the first process started
        block = int(tag.split("-")[0][1:]) if tag.startswith("b") else 0
        value = 100.0 + block + {"slow": -1.0, "base": 0.0}.get(arm.name, 0.01 * (-1) ** block * (block + 1))
        return abba.Sample(arm.name, block, 0, machine_report(decode=value), "", 0, 1.0)

    monkeypatch.setattr(abba, "run_sample", stub)
    assert abba.main([str(arms_file), "--out", str(tmp_path / "default")]) == 0
    assert started.pop() == ""
    assert "| slow | 8 | 0 | 8 |" in (tmp_path / "default" / "report.md").read_text(encoding="utf-8")
    assert "| worse |" in (tmp_path / "default" / "report.md").read_text(encoding="utf-8")
    assert abba.main([str(arms_file), "--out", str(tmp_path / "short"), "--blocks", "4"]) == 0
    assert "4 blocks cannot resolve any difference of 1 arm(s)" in started[0] and "--blocks 6" in started[0]
    capsys.readouterr()


def test_signed_replay_measurements_with_a_zero_pooled_control_mean_use_differences():
    # replay_less_waits_ms can be negative: controls -1 and +1 pool to a zero mean, so no ratio exists.
    row = paired([0.0, 2.0], [-1.0, 1.0])
    assert row["pairs"] == 2 and row["pooled_mean_ratio"] is None and row["median_ratio"] is None
    assert row["mean_difference"] == 1.0 and row["better"] == 2
    # A control that is zero in one pair still pairs: the difference is defined, the ratios are not.
    row = paired([1.0, 3.0], [0.0, 2.0])
    assert row["pairs"] == 2 and row["pooled_mean_ratio"] is None and row["better"] == 2


def test_a_signed_zero_mean_metric_still_writes_its_report(tmp_path):
    arms = {"base": abba.Arm("base"), "new": abba.Arm("new")}
    samples = []
    for block, (new, base) in enumerate([(0.0, -1.0), (2.0, 1.0)]):
        for name, value in (("base", base), ("new", new)):
            samples.append(abba.Sample(name, block, 0, {"tests": []},
                                       f"replay bench: 1 rounds, 1.0 ms device time, 1.0 ms CPU waits, "
                                       f"{value} ms less waits (1.0 ms a round)", 0, 1.0))
    results = abba.analyse(samples, arms, "base", [{"name": "replay_less_waits_ms"}], None, 0.15)
    abba.write_report(tmp_path, results, {"control": "base"}, None, 0.05)
    assert "n/a" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_a_sample_must_show_the_requested_residency_and_exact_fast_path_names():
    arm = abba.Arm("volume", args=["--fast-path", "dflash2-pairs", "--ngram-residency", "volume"])

    def problems(config, common=()):
        sample = abba.Sample("volume", 0, 0, {"config": {"temporary_switches": "", **config}}, "", 0, 1.0)
        abba.check_sample(sample, arm, 0.0, common_args=list(common))
        return sample.problems

    assert problems({"fast_paths": "dflash2-pairs", "ngram_residency": "volume"}) == []
    assert problems({"fast_paths": "a,dflash2-pairs,b", "ngram_residency": "volume"}) == []
    assert any("ngram_residency" in p for p in problems({"fast_paths": "dflash2-pairs", "ngram_residency": "ram"}))
    # A longer name containing the requested one is another path.
    assert any("dflash2-pairs" in p for p in problems({"fast_paths": "dflash2-pairs-v2", "ngram_residency": "volume"}))
    # The arm's own request wins over the common arguments; with none the default is auto.
    assert problems({"fast_paths": "dflash2-pairs", "ngram_residency": "volume"}, ["--ngram-residency", "ram"]) == []
    plain = abba.Arm("plain")
    sample = abba.Sample("plain", 0, 0, {"config": {"temporary_switches": "", "ngram_residency": "ram"}}, "", 0, 1.0)
    abba.check_sample(sample, plain, 0.0, common_args=["--ngram-residency", "ram"])
    assert sample.problems == []
    abba.check_sample(sample, plain, 0.0)
    assert any("ngram_residency" in p for p in sample.problems)


def test_a_process_that_writes_no_report_does_not_inherit_the_previous_one(tmp_path, monkeypatch):
    stale = {"tests": [{"label": "t", "decode_output_tok_s_mean": 123.0}]}
    (tmp_path / "b00-0-base.json").write_text(json.dumps(stale), encoding="utf-8")
    monkeypatch.setattr(abba.subprocess, "run", lambda *a, **k: abba.subprocess.CompletedProcess(a, 0))
    sample = abba.run_sample(abba.Arm("base"), {"bench": "bench"}, tmp_path, "b00-0-base", [], 10.0)
    assert sample.report is None
    abba.check_sample(sample, abba.Arm("base"), 0.0)
    assert sample.problems  # excluded, not counted as a measurement

    def writes(command, **kwargs):
        (tmp_path / "b00-0-base.json").write_text(json.dumps({"tests": []}), encoding="utf-8")
        return abba.subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(abba.subprocess, "run", writes)
    assert abba.run_sample(abba.Arm("base"), {"bench": "bench"}, tmp_path, "b00-0-base", [], 10.0).report == {
        "tests": []}


def test_a_run_whose_every_process_fails_keeps_its_diagnostics_and_exits_nonzero(tmp_path, monkeypatch, capsys):
    arms_file = tmp_path / "arms.json"
    arms_file.write_text(json.dumps({"bench": "infernix_bench", "control": "base",
                                     "arms": [{"name": "base"}, {"name": "new"}],
                                     "metrics": [{"name": "decode_output_tok_s"}]}), encoding="utf-8")
    monkeypatch.setattr(abba, "run_sample", lambda arm, config, out, tag, extra, timeout: abba.Sample(
        arm.name, -1, -1, None, "", 1, 1.0))
    out = tmp_path / "out"
    code = abba.main([str(arms_file), "--out", str(out), "--blocks", "2"])
    assert code != 0 and code != 4
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "no valid pairs" in report and "Excluded samples" in report
    # The noise control was never measured, which is not the same as measured quiet.
    assert "not measured" in report and "no resolved difference" not in report
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["noise"] == {"arm": "base-again", "measured": False, "noisy": False}
    capsys.readouterr()

    # With comparisons the run still exits zero, and a measured quiet control says so.
    monkeypatch.setattr(abba, "run_sample", lambda arm, config, out, tag, extra, timeout: abba.Sample(
        arm.name, -1, -1, machine_report(decode=100.0), "", 0, 1.0))
    assert abba.main([str(arms_file), "--out", str(tmp_path / "ok"), "--blocks", "6"]) == 0
    assert "no resolved difference" in (tmp_path / "ok" / "report.md").read_text(encoding="utf-8")
    capsys.readouterr()


def test_the_summary_lists_every_sample_and_whether_it_was_accepted(tmp_path):
    arms = {"base": abba.Arm("base"), "new": abba.Arm("new")}
    samples = [abba.Sample("base", 0, 0, machine_report(decode=100.0), "", 0, 1.0),
               abba.Sample("new", 0, 1, machine_report(decode=101.0), "", 0, 1.0)]
    samples[1].problems.append("switch X absent")
    results = abba.analyse(samples, arms, "base", [{"name": "decode_output_tok_s"}], None, 0.15)
    assert results["samples"] == [{"tag": "b00-0-base", "arm": "base", "block": 0, "accepted": True},
                                  {"tag": "b00-1-new", "arm": "new", "block": 0, "accepted": False}]


def test_samples_already_rejected_do_not_set_the_run_link_or_cpu_median():
    """DR-045: three samples rejected for another reason (and on another link, at another CPU rate) must not
    outvote the two good ones."""
    arms = {"base": abba.Arm("base"), "new": abba.Arm("new")}
    cpu = "CPU expert team: 8 workers, x, {} experts/s\n"
    samples = []
    for block in range(1):
        samples += [abba.Sample("base", block, 0, machine_report(width=16, decode=100.0), cpu.format(1000), 0, 1.0),
                    abba.Sample("new", block, 1, machine_report(width=16, decode=104.0), cpu.format(1000), 0, 1.0)]
    for block in range(1, 4):
        bad = abba.Sample("base", block, 0, machine_report(width=8, decode=50.0), cpu.format(10), 0, 1.0)
        bad.problems.append("switch X absent")
        samples.append(bad)
    results = abba.analyse(samples, arms, "base", [{"name": "decode_output_tok_s"}], None, 0.15)
    assert results["link"]["width"] == 16
    accepted = [s["tag"] for s in results["samples"] if s["accepted"]]
    assert len(accepted) == 2
    assert results["metrics"]["decode_output_tok_s"]["arms"][0]["pairs"] == 1


def test_default_case_must_agree_and_nonfinite_metrics_are_unavailable():
    """DR-046, DR-047: tg32 against tg256 is not a pair; a NaN or Boolean metric is not a number."""
    def report(label, value):
        return {"tests": [{"label": label, "decode_output_tok_s_mean": value}]}

    arms = {"base": abba.Arm("base"), "new": abba.Arm("new")}
    samples = [abba.Sample("base", 0, 0, report("tg32", 100.0), "", 0, 1.0),
               abba.Sample("new", 0, 1, report("tg256", 120.0), "", 0, 1.0)]
    row = abba.analyse(samples, arms, "base", [{"name": "decode_output_tok_s"}], None, 0.15)[
        "metrics"]["decode_output_tok_s"]["arms"][0]
    assert row["pairs"] == 0 and row["mismatched_cases"] == 1
    named = abba.analyse(samples, arms, "base", [{"name": "decode_output_tok_s"}], "tg32", 0.15)
    assert named["metrics"]["decode_output_tok_s"]["arms"][0]["pairs"] == 0  # tg32 is absent in `new`

    for bad in (float("nan"), float("inf"), True):
        samples = [abba.Sample("base", 0, 0, report("t", 100.0), "", 0, 1.0),
                   abba.Sample("new", 0, 1, report("t", bad), "", 0, 1.0)]
        row = abba.analyse(samples, arms, "base", [{"name": "decode_output_tok_s"}], None, 0.15)[
            "metrics"]["decode_output_tok_s"]["arms"][0]
        assert row["pairs"] == 0


def test_check_sample_enforces_the_floor_from_the_report_probe_and_the_common_settings():
    """DR-361, DR-362, DR-363."""
    arm = abba.Arm("base")
    slow = abba.Sample("base", 0, 0, {"machine": {"h2d_gbps": 2.0}, "config": {}}, "", 0, 1.0)
    abba.check_sample(slow, arm, 20.0, require_link_reading=True)
    assert any("link probe 2 GB/s below 20" in p for p in slow.problems)
    # By default only the engine's logged link counts: a resident model's run (no link line) on a slow probe is
    # not excluded, as before the explicit floor existed.
    resident = abba.Sample("base", 0, 0, {"machine": {"h2d_gbps": 2.0}, "config": {}}, "", 0, 1.0)
    abba.check_sample(resident, arm, 20.0)
    assert resident.problems == []
    logged = abba.Sample("base", 0, 0, {"config": {}}, "PCIe link to the GPU: 2.0 GB/s", 0, 1.0)
    abba.check_sample(logged, arm, 20.0)
    assert any("link probe 2 GB/s below 20" in p for p in logged.problems)
    unknown = abba.Sample("base", 0, 0, {"config": {}}, "", 0, 1.0)
    abba.check_sample(unknown, arm, 20.0)
    assert unknown.problems == []  # the default floor is best-effort
    abba.check_sample(unknown, arm, 20.0, require_link_reading=True)
    assert any("no host-to-device throughput reading" in p for p in unknown.problems)

    ignored = abba.Sample("base", 0, 0, {"config": {"temporary_switches": "", "corpus_offset": 0}}, "", 0, 1.0)
    abba.check_sample(ignored, arm, 0.0, common_env={"INFERNIX_TMP_GATE": "1"}, expected_offset=4096)
    assert any("switch INFERNIX_TMP_GATE=absent (expected 1)" in p for p in ignored.problems)
    assert any("corpus offset 0 (the block's paired offset is 4096)" in p for p in ignored.problems)
    # An arm's own value takes precedence over the common one.
    override = abba.Arm("o", env={"INFERNIX_TMP_GATE": "2"})
    fine = abba.Sample("o", 0, 0, {"config": {"temporary_switches": "INFERNIX_TMP_GATE=2"}}, "", 0, 1.0)
    abba.check_sample(fine, override, 0.0, common_env={"INFERNIX_TMP_GATE": "1"})
    assert fine.problems == []


def test_an_arm_cannot_collide_with_the_noise_arm_or_override_the_paired_offset(tmp_path):
    """DR-048, DR-362."""
    def arms_file(**extra):
        path = tmp_path / "arms.json"
        path.write_text(json.dumps({"bench": "b", "control": "base", "metrics": [{"name": "decode_output_tok_s"}],
                                    **extra}), encoding="utf-8")
        return path

    with pytest.raises(SystemExit, match="collides with the noise arm"):
        abba.main([str(arms_file(arms=[{"name": "base"}, {"name": "base-again"}])), "--out", str(tmp_path / "o1")])
    with pytest.raises(SystemExit, match="sets --corpus-offset"):
        abba.main([str(arms_file(arms=[{"name": "base"}, {"name": "new", "args": ["--corpus-offset", "7"]}],
                                 corpus_offsets=[0, 4096])), "--out", str(tmp_path / "o2")])
