"""Regression tests for the agentic A/B suite (bench/agentic_ab) and the Windows A/B rig (bench/ab).

CPU only: the HTTP client is exercised against a local socket server, git against a temporary repository,
and the analysis against hand-built logs. Nothing here starts a serve or touches the GPU.
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("AB_DEPLOY", str(ROOT))   # ab_runner / ab_watchdog refuse to import without it
for sub in ("agentic_ab", "ab"):
    sys.path.insert(0, str(ROOT / "bench" / sub))

import ab_runner  # noqa: E402
import ab_watchdog  # noqa: E402
import ab_workloads  # noqa: E402
import analyze  # noqa: E402
import runner  # noqa: E402
import workload  # noqa: E402


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def client_row(seed, **kw):
    row = {"arm": "treatment", "actor": "A", "tag": "A#%d" % seed, "cls": "loop", "copy": False,
           "seed": seed, "status": "ok", "t_send": 100.0, "t_first": 101.0, "t_done": 111.0}
    row.update(kw)
    return row


def done_event(seed, completion=11, rounds=5, **kw):
    spec = {"accepted_tokens": 0, "drafted_tokens": 0}
    if rounds is not None:
        spec["rounds"] = rounds
    result = {"prompt_tokens": 1000, "prefix_cache_hit_tokens": 0, "computed_prefill_tokens": 1000,
              "completion_tokens": completion, "finish_reason": "stop_token"}
    result.update(kw)
    return {"event": "request_done", "request": {"sampling": {"seed": seed}}, "result": result,
            "speculative": spec}


def make_arm(run_dir: Path, arm: str, clients, servers, serve_log=None) -> None:
    write_jsonl(run_dir / arm / "client.jsonl", clients)
    write_jsonl(run_dir / arm / "request_log.jsonl", servers)
    if serve_log is not None:
        (run_dir / arm / "serve.log").write_text(serve_log, encoding="utf-8")


# ---------------------------------------------------------------------------------------
# analyze.py
# ---------------------------------------------------------------------------------------

def test_labels_do_not_carry_over_between_runs():  # DR-585
    analyze.use_labels({"control_label": "Other engine"})
    assert analyze.LABEL["control"] == "Other engine"
    analyze.use_labels({})
    assert analyze.LABEL["control"] == analyze.DEFAULT_LABEL["control"]
    assert analyze.SHORT["control"] == analyze.DEFAULT_SHORT["control"]


def test_log_damage_in_the_middle_is_an_error_but_a_cut_final_record_is_not(tmp_path):  # DR-268
    good = tmp_path / "good.jsonl"
    good.write_bytes(b'{"a": 1}\n{"a": 2}\n{"a": 3, "b"')
    assert analyze.load_jsonl(str(good)) == [{"a": 1}, {"a": 2}]
    cut_at_a_brace = tmp_path / "cut.jsonl"                 # a cut record may even end in `}`
    cut_at_a_brace.write_bytes(b'{"a": 1}\n{"a": {"b": 2}')
    assert analyze.load_jsonl(str(cut_at_a_brace)) == [{"a": 1}]
    terminated_but_damaged = tmp_path / "last.jsonl"        # a newline-terminated bad last line is real damage
    terminated_but_damaged.write_bytes(b'{"a": 1}\n{"a": 2\n')
    with pytest.raises(SystemExit, match="line 2"):
        analyze.load_jsonl(str(terminated_but_damaged))
    bad = tmp_path / "bad.jsonl"
    bad.write_bytes(b'{"a": 1}\n{"a": 2\n{"a": 3}\n')
    with pytest.raises(SystemExit, match="line 2"):
        analyze.load_jsonl(str(bad))
    invalid_utf8 = tmp_path / "utf8.jsonl"
    invalid_utf8.write_bytes(b'{"a": "\xff"}\n{"a": 3}\n')
    with pytest.raises(SystemExit, match="line 1"):
        analyze.load_jsonl(str(invalid_utf8))
    not_object = tmp_path / "list.jsonl"
    not_object.write_bytes(b'[1]\n{"a": 3}\n')
    with pytest.raises(SystemExit, match="line 1"):
        analyze.load_jsonl(str(not_object))


def test_duplicate_seeds_are_rejected(tmp_path):  # DR-211
    make_arm(tmp_path, "treatment", [client_row(7)], [done_event(7), done_event(7)])
    with pytest.raises(SystemExit, match="twice"):
        analyze.load_arm(str(tmp_path), "treatment")
    make_arm(tmp_path, "treatment", [client_row(7), client_row(7)], [done_event(7)])
    with pytest.raises(SystemExit, match="twice"):
        analyze.load_arm(str(tmp_path), "treatment")


def test_a_stream_the_client_lost_is_not_a_measured_request(tmp_path):  # DR-993
    make_arm(tmp_path, "treatment", [client_row(1), client_row(2, status="error")],
             [done_event(1), done_event(2)])
    arm = analyze.load_arm(str(tmp_path), "treatment")
    m = analyze.metrics(arm, set(), set())
    assert m["n"] == 1 and m["n_failed"] == 1


def test_stream_ends_at_the_last_token_and_durations_use_the_monotonic_clock(tmp_path):  # DR-251, DR-985
    row = client_row(1, t_send=5000.0, t_first=5001.0, t_done=5020.0,       # wall clock, stepped back below
                     m_send=10.0, m_first=11.0, m_done=21.0, m_last=15.0)
    make_arm(tmp_path, "treatment", [row], [done_event(1, completion=41)])
    r = analyze.load_arm(str(tmp_path), "treatment")["requests"][0]
    assert r["ttft"] == pytest.approx(1.0)
    assert r["stream_s"] == pytest.approx(4.0)           # first to last token, not to the protocol end at 21
    old = client_row(2)                                    # a client log without the new fields still reads
    make_arm(tmp_path, "treatment", [old], [done_event(2)])
    assert analyze.load_arm(str(tmp_path), "treatment")["requests"][0]["stream_s"] == pytest.approx(10.0)


def test_build_identity_is_the_whole_logged_value(tmp_path):  # DR-270
    for line, want in [("[info] build windows-2026.12.15-755e91aa7-dirty (CUDA 13.0)\n",
                        "windows-2026.12.15-755e91aa7-dirty"),
                       ("build 755e91aa7\n", "755e91aa7"),
                       ("starting the build of everything\n", "?")]:
        make_arm(tmp_path, "treatment", [], [], serve_log=line)
        assert analyze.load_arm(str(tmp_path), "treatment")["build"] == want


def test_rounds_without_drafts_count():  # IC-D367
    assert analyze.decode_rounds({"engine_timing": {"decode": {"rounds": 100}}, "speculative": {"rounds": 90}}) == 100
    assert analyze.decode_rounds({"speculative": {"rounds": 90, "fallback_steps": 10}}) == 100
    assert analyze.decode_rounds({"speculative": {}}) is None and analyze.decode_rounds({}) is None


@pytest.mark.parametrize("known", [0, 1, 4, 5])
def test_round_coverage_and_cohort_product(known):
    rows = [{"completion": 11 if i < known else 101, "stream_s": 2.0,
             "rounds": 5 if i < known else None} for i in range(5)]
    result = analyze.stream_rate(rows)
    assert result["known_rounds"] == known and result["tps"]["n"] == 5
    assert result["tps"]["value"] == (10 * known + 100 * (5 - known)) / 10
    for key in ("known_tps", "rounds_per_s", "tokens_per_row_round"):
        metric = result[key]
        assert metric["n"] == known
        assert (metric["lo"] is not None) == (known >= 5)
        assert (metric["hi"] is not None) == (known >= 5)
    if known:
        product = result["rounds_per_s"]["value"] * result["tokens_per_row_round"]["value"]
        assert result["known_tps"]["value"] == product == 5
    else:
        assert result["known_tps"]["value"] is None
    plain = analyze.stream_rate([{"completion": 8, "stream_s": 1, "rounds": 7}])
    assert plain["tokens_per_row_round"]["value"] == 1
    zero = analyze.stream_rate([{"completion": 1, "stream_s": 0, "rounds": 0}] * 5)
    assert zero["tokens_per_row_round"]["value"] is None and zero["known_tps"]["lo"] is None


def test_missing_round_counts_are_not_zero_rounds():  # DR-584
    rows = [{"completion": 11, "stream_s": 2.0, "rounds": 5}, {"completion": 11, "stream_s": 2.0, "rounds": None}]
    s = analyze.stream_rate(rows)
    assert s["rounds_per_s"]["value"] == pytest.approx(2.5)        # 5 rounds over the 2 s that had a count
    assert s["tokens_per_row_round"]["value"] == pytest.approx(10 / 5)
    assert s["tps"]["value"] == pytest.approx(20 / 4)             # token rate still uses every request


def request(seed, send, first, done, **kw):
    r = {"seed": seed, "t_send": send, "t_first": first, "t_done": done, "cls": "cold_resume",
         "ttft": first - send, "hit": 0, "computed": 8000, "server": {"done": True}}
    r.update(kw)
    return r


def test_cold_prefill_must_be_alone_until_its_first_token():  # DR-588
    # Another request starts 0.5 s after the cold one is sent and before its first token at t = 3: the
    # old check looked only at the first microsecond after the send.
    alone = {"requests": [request(1, 10.0, 13.0, 14.0)]}
    contaminated = {"requests": [request(1, 10.0, 13.0, 14.0), request(2, 10.5, 16.0, 17.0)]}
    assert analyze.matched_cold_seeds({"a": alone}, ["a"]) == {1}
    assert analyze.matched_cold_seeds({"a": contaminated}, ["a"]) == set()


def interval_rows(n, hit=lambda i: 0):
    return [{"t_send": i + 1.0, "cls": "loop", "ttft": 1.0, "hit": hit(i), "computed": 1000, "prompt": 1000}
            for i in range(n)]


@pytest.mark.parametrize("n", [41, 50, 51, 101])
def test_identical_requests_give_intervals_of_zero_width(n):
    intervals = analyze.request_intervals(interval_rows(n))
    assert intervals["computed_tokens"] == (1000 * n, 1000 * n)
    assert intervals["cont_full_prefill_main"] == (n, n)
    assert intervals["ttft_mean"] == (1.0, 1.0) and intervals["hit_rate"] == (0.0, 0.0)


@pytest.mark.parametrize("n", [49, 50, 51])
def test_clustered_requests_are_resampled_at_the_observed_count(n):
    # Cached requests in one stretch: the counts move with the draws but stay within the requests there are.
    intervals = analyze.request_intervals(interval_rows(n, hit=lambda i: 1000 if i < 20 else 0))
    lo, hi = intervals["cont_full_prefill_main"]
    assert 0 <= lo < n - 20 < hi <= n
    assert intervals["computed_tokens"] == (1000 * n, 1000 * n)    # a fixed total over exactly n requests


@pytest.mark.parametrize("heavy", [0, 30, 58], ids=["first", "middle", "last"])
def test_every_request_is_drawn_as_often_as_the_others(monkeypatch, heavy):  # IC-D188
    # Ten requests hold nearly all the computed tokens, as a run's first, cold prompts do: over the resamples the
    # total must come out at the run's own wherever the ten lie.
    rows = interval_rows(68)
    for i, r in enumerate(rows):
        r.update(prompt=10000, computed=10000 if heavy <= i < heavy + 10 else 100)
        r["hit"] = r["prompt"] - r["computed"]
    total = sum(r["computed"] for r in rows)
    monkeypatch.setattr(analyze, "pct", lambda values, q: sum(values) / len(values))  # the resamples' mean
    means = analyze.request_intervals(rows)
    assert means["computed_tokens"][0] == pytest.approx(total, rel=0.04)
    assert means["hit_rate"][0] == pytest.approx(1 - total / (10000 * len(rows)), abs=0.01)


def test_too_few_blocks_of_requests_give_no_interval():
    assert analyze.request_intervals(interval_rows(40)) == {}
    assert analyze.request_intervals(interval_rows(41))


def cold_run(run_dir: Path, sizes):
    """A run of one isolated no-hit request per column of `sizes` (arm -> prompt sizes), TTFT 8 s then 1 s."""
    cfg = {"model": "m.infernix", "max_context": 100000, "bat_max_context": 100000, "scale": 1.0, "corpus_commit": "c",
           "seed": 1, "agent_max_tokens": 100, "control_exe": "old.exe", "treatment_exe": "new.exe"}
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    for arm, arm_sizes in sizes.items():
        clients = [client_row(11 + i, arm=arm, cls="cold_resume", t_send=100.0 * i + 10, t_first=100.0 * i + 10 + ttft,
                              t_done=100.0 * i + 30) for i, ttft in enumerate((8.0, 1.0))]
        make_arm(run_dir, arm, clients, [done_event(11 + i, prompt_tokens=n, computed_prefill_tokens=n)
                                         for i, n in enumerate(arm_sizes)])
    analyze.main([str(run_dir)])
    return json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("short", ["control", "treatment", "alt"])
def test_the_32k_prefill_rate_covers_the_same_requests_in_every_arm(tmp_path, capsys, short):
    sizes = {arm: (32767 if arm == short else 32768, 40000) for arm in ("control", "treatment", "alt")}
    summary = cold_run(tmp_path / "run", sizes)
    assert summary["cold_seeds"] == [11, 12] and summary["cold_big_seeds"] == [12]
    for arm in sizes:
        assert summary[arm]["n_cold_big"] == 1 and summary[arm]["cold_prefill_big"] == pytest.approx(40000.0)
        assert summary[arm]["n_cold"] == 2                          # the broader row keeps both
    assert "2 paired requests, 1 of them 32K+" in capsys.readouterr().out
    report = (tmp_path / "run" / "report.md").read_text(encoding="utf-8")
    assert "1 of them 32K+ in every arm" in report


def test_no_common_32k_request_gives_no_rate(tmp_path):
    summary = cold_run(tmp_path / "run", {"control": (40000, 8000), "treatment": (8000, 40000)})
    for arm in ("control", "treatment"):
        assert summary[arm]["n_cold_big"] == 0 and summary[arm]["cold_prefill_big"] is None


def test_the_combined_report_counts_the_paired_requests(tmp_path, capsys):
    sizes = {"control": (32768, 40000), "treatment": (32767, 40000)}
    cold_run(tmp_path / "run", sizes)
    analyze.main(["--aggregate", str(tmp_path), str(tmp_path / "run")])
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "| Paired no-hit requests | 32K+ of them |" in report and "Validity warnings" not in report
    # A summary from before the arms shared one 32K+ set is named.
    path = tmp_path / "run" / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    del summary["cold_big_seeds"]
    path.write_text(json.dumps(summary), encoding="utf-8")
    analyze.main(["--aggregate", str(tmp_path), str(tmp_path / "run")])
    assert "over each arm's own requests" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_a_planned_abort_is_not_a_paired_prefill_request():
    arm = {"requests": [request(1, 10.0, 13.0, 14.0, cls="aborted"), request(2, 20.0, 23.0, 24.0)]}
    assert analyze.matched_cold_seeds({"a": arm}, ["a"]) == {2}


def test_arms_that_sent_different_requests_are_flagged(tmp_path):  # DR-210
    A = {"control": {"requests": [{"seed": 1}, {"seed": 2}]}, "treatment": {"requests": [{"seed": 1}]}}
    assert analyze.request_identity_problems(A, ["control", "treatment"], str(tmp_path))
    plan = {"actors": [{"steps": [{"op": "request", "seed": 1}, {"op": "request", "seed": 2}]}]}
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    problems = analyze.request_identity_problems(A, ["control", "treatment"], str(tmp_path))
    assert len(problems) == 1 and problems[0].startswith("treatment")


def test_pooling_needs_one_comparison_and_distinct_seeds(tmp_path):  # DR-212
    base = {"model": "m", "max_context": 1000, "scale": 1.0, "corpus_commit": "c", "seed": 1,
            "treatment_flags": [["--a", None]]}
    assert analyze.pooling_differences([base, dict(base, seed=2)]) == []
    assert analyze.pooling_differences([base, dict(base, seed=2, model="other")]) == ["model"]
    summary = {"config": base, "control": {"n": 1, "n_failed": 0}, "treatment": {"n": 1, "n_failed": 0}}
    dirs = []
    for name, cfg in (("a", base), ("b", dict(base))):             # the same seed twice: a copy of one run
        (tmp_path / name).mkdir()
        (tmp_path / name / "summary.json").write_text(json.dumps(dict(summary, config=cfg)), encoding="utf-8")
        dirs.append(str(tmp_path / name))
    with pytest.raises(SystemExit, match="distinct"):
        analyze.aggregate(str(tmp_path), dirs)


def test_the_combined_report_keeps_each_runs_validity_warnings(tmp_path, capsys):
    """IC-D58: a seed whose client log is short, or whose context guard fired, was averaged without a word."""
    dirs = []
    for seed, missing in ((1, False), (2, True)):
        run_dir = tmp_path / ("seed%d" % seed)
        cfg = {"model": "m.infernix", "max_context": 100000, "bat_max_context": 100000, "scale": 1.0, "corpus_commit": "c",
               "seed": seed, "agent_max_tokens": 100, "control_exe": "old.exe", "treatment_exe": "new.exe"}
        requests = [11, 12, 13]
        plan = {"actors": [{"steps": [{"op": "request", "seed": s} for s in requests]}]}
        run_dir.mkdir()
        (run_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (run_dir / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
        for arm in ("control", "treatment"):
            sent = requests[:2] if missing and arm == "treatment" else requests
            clients = [client_row(s, arm=arm, t_send=100.0 * s, t_first=100.0 * s + 1, t_done=100.0 * s + 11) for s in sent]
            if missing and arm == "control":
                clients.append({"arm": arm, "actor": "A", "event": "context_guard"})
            make_arm(run_dir, arm, clients, [done_event(s) for s in sent])
        analyze.main([str(run_dir)])
        dirs.append(str(run_dir))
    capsys.readouterr()
    analyze.main(["--aggregate", str(tmp_path), *dirs])
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    warnings = next(line for line in report.splitlines() if line.startswith("**Validity warnings:**"))
    assert "seed 2 treatment: client log has 2 of the plan's 3 request seeds" in warnings
    assert "seed 2 control: the client context guard fired 1 time(s)" in warnings and "seed 1" not in warnings
    # A summary written before the warnings were kept says so instead of looking clean.
    summary = json.loads((tmp_path / "seed1" / "summary.json").read_text(encoding="utf-8"))
    del summary["validity_warnings"]
    (tmp_path / "seed1" / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    analyze.main(["--aggregate", str(tmp_path), *dirs])
    assert "does not record whether its arms sent the same requests" in (tmp_path / "report.md").read_text(encoding="utf-8")


def arm_settings(**over):
    """An arm.json as the runner writes it."""
    meta = {"exe": "llama C:\\llama\\llama-server.exe", "flags": [["--ctx-size", None], ["1000", None]], "env": {},
            "engine_config": None, "wall_seconds": 60.0}
    meta.update(over)
    return meta


def seed_run(run_dir: Path, seed, control=None, treatment=None, config=(), build="b1"):
    cfg = {"model": "m.infernix", "max_context": 100000, "bat_max_context": 100000, "scale": 1.0, "corpus_commit": "c",
           "seed": seed, "agent_max_tokens": 100, "control_exe": "old.exe", "treatment_exe": "new.exe",
           "expert_state_reset": "auto", **dict(config)}
    run_dir.mkdir()
    (run_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    for arm, meta in (("control", control or arm_settings()), ("treatment", treatment or arm_settings())):
        make_arm(run_dir, arm, [client_row(seed, arm=arm)], [done_event(seed)],
                 serve_log="build %s\n" % build if build else "ready\n")
        (run_dir / arm / "arm.json").write_text(json.dumps(meta), encoding="utf-8")
    analyze.main([str(run_dir)])
    return str(run_dir)


def combined(tmp_path, first=(), second=()):
    dirs = [seed_run(tmp_path / "a", 1, **dict(first)), seed_run(tmp_path / "b", 2, **dict(second))]
    analyze.main(["--aggregate", str(tmp_path), *dirs])
    return (tmp_path / "report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("changed, named", [
    ({"control": arm_settings(flags=[["--ctx-size", None], ["2000", None]])}, "control flags"),
    ({"treatment": arm_settings(env={"INFERNIX_TMP_X": "1"})}, "treatment environment"),
    ({"control": arm_settings(engine_config={"engine": {"threads": 8}})}, "control engine configuration"),
    ({"control": arm_settings(exe="llama D:\\other\\llama-server.exe")}, "control executable"),
    ({"build": "b2"}, "treatment build"),
    ({"config": {"expert_state_reset": "off"}}, "expert_state_reset"),
])
def test_runs_with_other_engine_settings_are_not_pooled(tmp_path, changed, named):
    with pytest.raises(SystemExit, match=named):
        combined(tmp_path, second=changed)


def test_log_locations_do_not_make_two_comparisons(tmp_path):
    def settings(run):
        return arm_settings(
            flags=[["--log-file", None], ["C:\\%s\\llama.txt" % run, None], ["--route-trace", "C:\\%s\\t" % run],
                   ["--log=C:\\%s\\x" % run, None], ["--ctx-size", None], ["1000", None], ["engine.log_dir", run]],
            engine_config={"log": "C:\\%s\\engine.log" % run, "args": ["--log-file", "C:\\%s\\y" % run, "--fast"]})

    report = combined(tmp_path, {"control": settings("a")}, {"control": settings("b")})
    assert "Validity warnings" not in report and "not recorded" not in report
    assert analyze.arm_identity(str(tmp_path / "a"), "control")["flags"] == [["--ctx-size", None], ["1000", None]]
    assert analyze.arm_identity(str(tmp_path / "a"), "control")["engine_config"] == {"args": ["--fast"]}


def test_missing_identity_is_noted_and_older_runs_still_pool(tmp_path):
    old = arm_settings()
    del old["engine_config"]
    dirs = [seed_run(tmp_path / "a", 1, config={"control_kind": "basalt"}, control=old, build=None),
            seed_run(tmp_path / "b", 2, config={"control_kind": "basalt"})]
    (tmp_path / "b" / "treatment" / "arm.json").unlink()
    for run in ("a", "b"):                                     # summaries from before they carried the identity
        path = tmp_path / run / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        del summary["identity"]
        path.write_text(json.dumps(summary), encoding="utf-8")
    analyze.main(["--aggregate", str(tmp_path), *dirs])
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    note = next(line for line in report.splitlines() if line.startswith("**Not recorded"))
    assert "seed 1 control: engine configuration, build" in note
    assert "seed 2 treatment: executable, flags, environment" in note
    assert "Validity warnings" not in report


# ---------------------------------------------------------------------------------------
# runner.py: parsing and bookkeeping
# ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind, name, content", [
    ("basalt", "BASALT_CONFIG", {"server": {"host": "h", "port": 1}, "engine": {"threads": 4}, "cache": {"gib": 8}}),
    ("strata", "STRATA_CONFIG", {"args": ["--threads", "4"], "model": "m.gguf"}),
])
def test_an_external_arm_records_its_configuration_contents(tmp_path, monkeypatch, kind, name, content):
    config = tmp_path / "engine.json"
    config.write_text(json.dumps(content), encoding="utf-8")
    monkeypatch.setattr(runner, "CONTROL_KIND", kind)
    monkeypatch.setattr(runner, name, str(config))
    monkeypatch.setattr(runner, "STRATA_EXTRA_ARGS", [])
    monkeypatch.setattr(runner, "STRATA_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "STRATA_PYTHON", "python.exe")
    monkeypatch.setattr(runner, "BASALT_EXE", str(tmp_path / "bin" / "basalt.exe"))
    serve = runner.ExternalServe(str(tmp_path))
    serve.command()
    recorded = serve.engine_config
    for key in content:
        if key != "server":                                    # the runner sets its own host and port there
            assert recorded[key] == content[key]

def test_split_args_keeps_quoted_paths_whole():  # DR-254
    assert runner.split_args('--a --model "D:\\Model Library\\x.infernix" --name="a b" --n=3') == [
        "--a", "--model", "D:\\Model Library\\x.infernix", "--name=a b", "--n=3"]


def test_extra_flags_keep_quoted_values_whole(monkeypatch):  # DR-254
    monkeypatch.setenv("AB_X", '--lora="C:\\Model Library\\adapter" --switch --n=3')
    assert runner._extra_flags("AB_X") == [("--lora", "C:\\Model Library\\adapter"), ("--switch", None), ("--n", "3")]


def test_extra_flags_that_repeat_add_up_and_the_others_replace():
    treatment = runner.apply_extras([("--no-fast-path", "A"), ("--draft-tokens", "3")],
                                    [("--no-fast-path", "B"), ("--no-fast-path", "C"), ("--fast-path", "D"),
                                     ("--draft-tokens", "7"), ("--vision", None)])
    assert treatment == [("--no-fast-path", "A"), ("--no-fast-path", "B"), ("--no-fast-path", "C"), ("--fast-path", "D"),
                         ("--draft-tokens", "7"), ("--vision", None)]
    # The alternative arm adds to the treatment's; a value already there is not given twice (some models refuse that).
    alt = runner.apply_extras(treatment, [("--fast-path", "E"), ("--no-fast-path", "B"), ("--vision", None)])
    assert alt == treatment + [("--fast-path", "E")]
    # The server's own table of the options that repeat.
    table = (ROOT / "src" / "serve" / "serve_options.cpp").read_text(encoding="utf-8")
    assert set(re.findall(r'ServeOptionArity\{"([^"]+)", true, true\}', table)) == set(runner.REPEATABLE_FLAGS)


def test_launch_script_with_caret_continuations(tmp_path):  # DR-992
    bat = tmp_path / "launch.bat"
    bat.write_bytes(b'@echo off\r\n"C:\\bin\\infernix-serve.exe" "D:\\m\\model.infernix" ^\r\n'
                    b'  --max-context 220000 ^\r\n  --spec dflash2 --lm-head-draft\r\n')
    model, flags = runner.parse_bat(str(bat))
    assert model == "D:\\m\\model.infernix"
    assert flags == [("--max-context", "220000"), ("--spec", "dflash2"), ("--lm-head-draft", None)]


def test_failing_help_does_not_define_the_supported_flags(monkeypatch, tmp_path):  # DR-293
    exe = tmp_path / "serve.exe"
    exe.write_text("", encoding="utf-8")
    failed = subprocess.CompletedProcess([], 1, stdout="", stderr="error: try --spec or --kv-dtype")
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: failed)
    with pytest.raises(SystemExit, match="--help failed"):
        runner.help_flags(str(exe))
    ok = subprocess.CompletedProcess([], 0, stdout="  --spec X\n  --kv-dtype Y\n", stderr="")
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: ok)
    assert runner.help_flags(str(exe)) == {"--spec", "--kv-dtype"}


def test_gpu_idle_check_reads_the_card_the_arm_uses():  # DR-269
    rows = [(0, "GPU-aaaa-1111", 300), (1, "GPU-bbbb-2222", 30000)]
    assert runner.select_gpu_row(rows, None, 0) == 300
    assert runner.select_gpu_row(rows, "1", 0) == 30000
    assert runner.select_gpu_row(rows, "GPU-bbbb", 0) == 30000
    assert runner.select_gpu_row(rows, "1,0", 1) == 300
    assert runner.select_gpu_row(rows, "7", 0) is None
    assert runner.flag_device([("--device", "1")]) == 1 and runner.flag_device([]) == 0


def test_ignis_lanes_must_be_positive(monkeypatch):  # DR-994
    monkeypatch.setenv("AB_IGNIS_LANES", "2")
    assert runner.ignis_lanes() == 2
    for bad in ("0", "-1", "two"):
        monkeypatch.setenv("AB_IGNIS_LANES", bad)
        with pytest.raises(SystemExit):
            runner.ignis_lanes()


def test_an_arm_directory_with_a_client_log_is_not_reused(tmp_path):  # DR-233
    runner.claim_arm_dir(str(tmp_path / "run" / "control"))
    runner.claim_arm_dir(str(tmp_path / "run" / "treatment"))     # another arm of the same run: fine
    (tmp_path / "run" / "control" / "client.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="client log"):
        runner.claim_arm_dir(str(tmp_path / "run" / "control"))


def test_server_start_reader_ignores_records_that_are_not_objects(tmp_path):  # DR-234
    log = tmp_path / "request_log.jsonl"
    log.write_text('[1, 2]\n"text"\n{"event": "server_start", "k": 1}\n', encoding="utf-8")
    assert runner.read_server_start(str(log)) == {"event": "server_start", "k": 1}


def test_external_arm_log_prompt_size_and_unpaired_rounds(tmp_path, monkeypatch):  # DR-249, DR-250, DR-584
    monkeypatch.setattr(runner, "CONTROL_KIND", "llama")
    row = {"seed": 5, "status": "ok", "t_done": 100.0, "finish": "stop", "usage": {"completion_tokens": 5},
           "timings": {"cache_n": 40, "prompt_n": 60, "predicted_n": 5}}
    write_jsonl(tmp_path / "client.jsonl", [row])
    runner.write_client_log(str(tmp_path))
    out = [json.loads(ln) for ln in (tmp_path / "request_log.jsonl").read_text(encoding="utf-8").splitlines()]
    done = out[1]
    assert done["result"]["prompt_tokens"] == 100 and done["result"]["prefix_cache_hit_tokens"] == 40
    assert done["result"]["computed_prefill_tokens"] == 60


def test_equal_length_concurrent_requests_are_not_paired_by_guess():  # DR-250
    rows = [{"t_done": 100.0, "usage": {"completion_tokens": 50}}, {"t_done": 101.0, "usage": {"completion_tokens": 50}}]
    events = [{"t": 100.2, "tokens": 50, "accepted": 3, "drafted": 7, "used": False},
              {"t": 100.9, "tokens": 50, "accepted": 9, "drafted": 9, "used": False}]
    assert runner.pair_ignis_events(rows, events) == {}
    rows = [{"t_done": 100.0, "usage": {"completion_tokens": 50}}, {"t_done": 300.0, "usage": {"completion_tokens": 50}}]
    events = [{"t": 100.2, "tokens": 50, "accepted": 3, "drafted": 7, "used": False}]
    assert runner.pair_ignis_events(rows, events) == {0: events[0]}


def test_ignis_mixed_ambiguity(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "CONTROL_KIND", "ignis")
    rows = [{"seed": i, "status": "ok", "t_done": t, "finish": "stop",
             "usage": {"completion_tokens": 1011, "prompt_tokens": 90}} for i, t in enumerate([105., 101.])]
    events = [{"t": t, "tokens": 1011, "accepted": 700, "drafted": 710, "used": False} for t in (100., 94.)]
    for order in (rows, rows[::-1]):
        assert runner.pair_ignis_events(order, events) == {}
        assert not any(e["used"] for e in events)
    assert runner.pair_ignis_events([dict(rows[0], t_done=110.)], events) == {}
    monkeypatch.setattr(runner, "ignis_done_events", lambda path: events)
    write_jsonl(tmp_path / "client.jsonl", rows)
    runner.write_client_log(str(tmp_path))
    records = (tmp_path / "request_log.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(records) == 3 and all(json.loads(row)["speculative"] == {} for row in records[1:])


def test_unobserved_rounds_stay_unobserved_in_the_external_log(tmp_path, monkeypatch):  # DR-584
    monkeypatch.setattr(runner, "CONTROL_KIND", "ignis")
    monkeypatch.setattr(runner, "ignis_done_events", lambda path: [])
    row = {"seed": 5, "status": "ok", "t_done": 100.0, "finish": "stop",
           "usage": {"completion_tokens": 5, "prompt_tokens": 90}}
    write_jsonl(tmp_path / "client.jsonl", [row])
    runner.write_client_log(str(tmp_path))
    done = [json.loads(ln) for ln in (tmp_path / "request_log.jsonl").read_text(encoding="utf-8").splitlines()][1]
    assert "rounds" not in done["speculative"]


def test_planned_aborts_are_counted_apart_from_turns():  # DR-589
    plan = {"personas": {"p": {"tools": [], "system": ""}}, "seed": 1, "scale": 1.0, "corpus_commit": "c",
            "actors": [{"name": "A", "persona": "p", "initial": [], "steps": [
                {"op": "request", "cls": "loop"}, {"op": "request", "cls": "loop", "abort_after": 1.5}]}]}
    last = workload.summarize(plan).splitlines()[-1]
    assert "2 logical turns" in last and "3 sends (1 planned aborts)" in last


# ---------------------------------------------------------------------------------------
# runner.py: the streaming client against a local server
# ---------------------------------------------------------------------------------------

class SseServer:
    """Serves one canned response per connection: a status line, then the given raw body, then closes."""

    def __init__(self, body: bytes, linger: float = 0.0):
        self.body, self.linger = body, linger
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self.handle, args=(conn,), daemon=True).start()

    def handle(self, conn):
        try:
            conn.settimeout(5)
            data = b""
            while b"\r\n\r\n" not in data:
                data += conn.recv(65536)
            head, _, rest = data.partition(b"\r\n\r\n")
            length = int([h.split(b":")[1] for h in head.split(b"\r\n") if h.lower().startswith(b"content-length")][0])
            while len(rest) < length:
                rest += conn.recv(65536)
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n" + self.body)
            time.sleep(self.linger)
        except OSError:
            pass
        finally:
            conn.close()

    def close(self):
        self.sock.close()


def frame(obj) -> bytes:
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def delta(text, finish=None) -> bytes:
    return frame({"choices": [{"delta": {"content": text}, "finish_reason": finish}]})


def make_client(tmp_path, port, monkeypatch):
    monkeypatch.setattr(runner, "PORT", port)
    monkeypatch.setattr(runner, "HOST", "127.0.0.1")
    plan = {"personas": {}, "actors": []}
    return runner.ArmClient("treatment", plan, "m", str(tmp_path), 100000)


def test_a_stream_without_a_terminal_event_is_not_a_success(tmp_path, monkeypatch):  # DR-231
    srv = SseServer(delta("par") + delta("tial"))                          # no finish_reason, no [DONE]
    try:
        r = make_client(tmp_path, srv.port, monkeypatch).post([{"role": "user", "content": "x"}], [], 8, 1)
    finally:
        srv.close()
    assert r.status == "error" and "terminal" in r.error and r.content == "partial"
    srv = SseServer(delta("ok", "stop") + frame({"usage": {"prompt_tokens": 3, "completion_tokens": 1}}) + b"data: [DONE]\n\n")
    try:
        r = make_client(tmp_path, srv.port, monkeypatch).post([{"role": "user", "content": "x"}], [], 8, 1)
    finally:
        srv.close()
    assert r.status == "ok" and r.finish == "stop"
    assert r.m_last is not None and r.m_first <= r.m_last <= r.m_done


def test_a_refused_connection_is_an_error_even_when_an_abort_was_planned(tmp_path, monkeypatch):  # DR-232
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()                                                          # nothing listens here now
    client = make_client(tmp_path, port, monkeypatch)
    r = client.post([{"role": "user", "content": "x"}], [], 8, 1, abort_after=30.0)
    assert r.status == "error"


def test_the_abort_that_fired_is_an_abort(tmp_path, monkeypatch):  # DR-232
    srv = SseServer(delta("par"), linger=5.0)                              # one frame, then the connection idles
    try:
        r = make_client(tmp_path, srv.port, monkeypatch).post([{"role": "user", "content": "x"}], [], 8, 1,
                                                              abort_after=0.5)
    finally:
        srv.close()
    assert r.status == "aborted"


def test_a_crashed_actor_does_not_strand_the_actors_waiting_for_its_signal(tmp_path):  # DR-984
    plan = {"personas": {"p": {"tools": []}}, "actors": [
        {"name": "A", "persona": "p", "initial": [], "top": True,
         "steps": [{"op": "bogus"}, {"op": "signal", "name": "A_ready"}]},
        {"name": "B", "persona": "p", "initial": [], "top": True,
         "steps": [{"op": "wait", "signal": "A_ready"}, {"op": "signal", "name": "B_done"}]}]}
    client = runner.ArmClient("treatment", plan, "m", str(tmp_path), 100000)
    threads = [threading.Thread(target=client.run_actor, args=(a,), daemon=True) for a in plan["actors"]]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not any(t.is_alive() for t in threads)
    assert client.failures and client.failures[0][0] == "A"


def test_a_crash_before_a_spawn_does_not_hold_up_the_send_order(tmp_path, monkeypatch):  # IC-D297
    # A crashes before it starts its subagent, which would have started one of its own: neither will ever take its
    # place in the send order or set its signal, and B comes after both.
    def request(order):
        return {"op": "request", "cls": "loop", "seed": order, "order": order, "user": "x"}

    plan = {"personas": {"p": {"tools": []}}, "actors": [
        {"name": "A", "persona": "p", "initial": [], "top": True,
         "steps": [{"op": "bogus"}, {"op": "spawn", "actors": ["sub"]}]},
        {"name": "sub", "persona": "p", "initial": [],
         "steps": [request(0), {"op": "spawn", "actors": ["subsub"]}]},
        {"name": "subsub", "persona": "p", "initial": [],
         "steps": [request(1), {"op": "signal", "name": "subsub_done"}]},
        {"name": "B", "persona": "p", "initial": [], "top": True,
         "steps": [{"op": "wait", "signal": "subsub_done"}, request(2)]}]}
    srv = SseServer(delta("ok", "stop") + b"data: [DONE]\n\n")
    make_client(tmp_path, srv.port, monkeypatch)  # points the runner at the server
    client = runner.ArmClient("treatment", plan, "m", str(tmp_path), 100000)
    run = threading.Thread(target=client.run, daemon=True)
    try:
        run.start()
        run.join(timeout=20)
    finally:
        srv.close()
    assert not run.is_alive()
    assert [name for name, _ in client.failures] == ["A"]
    sent = [json.loads(ln) for ln in (tmp_path / "client.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(r["actor"], r["status"]) for r in sent] == [("B", "ok")]


def test_a_failed_prime_refuses_the_arm_and_stops_the_serve(tmp_path, monkeypatch):  # DR-578, DR-234
    stopped = []

    class FakeServe:
        model_id = "m"
        request_log = str(tmp_path / "missing.jsonl")

        def __init__(self, *a, **k):
            pass

        def start(self):
            return self

        def stop(self):
            stopped.append(True)

    class FailedPrime(runner.ArmClient):
        def post(self, *a, **k):
            r = runner.Result()
            r.error = "HTTP 500"
            return r

    monkeypatch.setattr(runner, "Serve", FakeServe)
    monkeypatch.setattr(runner, "ArmClient", FailedPrime)
    with pytest.raises(RuntimeError, match="priming"):
        runner.run_arm("treatment", "exe", "model", [], {"personas": {}, "actors": []}, str(tmp_path), 1000)
    assert stopped


def test_an_invalid_seed_publishes_no_comparison_report(tmp_path, monkeypatch):  # DR-579
    called = []
    fake = type(sys)("analyze")
    fake.main = lambda argv: called.append(argv)
    monkeypatch.setitem(sys.modules, "analyze", fake)
    monkeypatch.setattr(runner, "run_arm", lambda *a, **k: (None, [("tag", "boom")]))
    plan = {"personas": {}, "actors": [], "seed": 1, "scale": 1.0, "corpus_commit": "c"}
    failures = runner.run_seed(1, plan, str(tmp_path), ["treatment", "control"], "m",
                               {"treatment": [], "control": [], "alt": []}, {}, 1000)
    assert failures and called == []
    monkeypatch.setattr(runner, "run_arm", lambda *a, **k: (None, []))
    runner.run_seed(1, plan, str(tmp_path), ["treatment", "control"], "m",
                    {"treatment": [], "control": [], "alt": []}, {}, 1000)
    assert called == [[str(tmp_path)]]


# ---------------------------------------------------------------------------------------
# workload.py: corpus reads
# ---------------------------------------------------------------------------------------

def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          capture_output=True, check=True).stdout.decode()


def test_corpus_names_are_exact_and_the_reference_is_pinned(tmp_path, monkeypatch):  # DR-569, DR-570
    git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "docs").mkdir()
    name = "docs/caf\u00e9 notes.md"
    (tmp_path / name).write_text("first\n", encoding="utf-8")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "one")
    monkeypatch.setattr(workload, "REPO", str(tmp_path))
    pinned = workload._resolve_commit("main")
    assert len(pinned) == 40
    assert name in workload._tree_names(pinned)
    (tmp_path / name).write_text("second\n", encoding="utf-8")
    git(tmp_path, "commit", "-q", "-am", "two")                     # the branch advances
    assert workload._resolve_commit("main") != pinned
    assert workload._git("show", "%s:%s" % (pinned, name)).strip() == "first"
    with pytest.raises(SystemExit, match="not in"):
        workload._resolve_commit("no-such-ref")


# ---------------------------------------------------------------------------------------
# bench/ab
# ---------------------------------------------------------------------------------------

def test_cancelled_and_decode_accounting_in_the_ab_log(tmp_path):  # DR-609, DR-622
    def rec(rid, finish, completion, decode):
        return {"event": "request_done", "request": {"request_id": rid, "message_count": 5},
                "result": {"finish_reason": finish, "prompt_tokens": 100, "completion_tokens": completion,
                           "computed_prefill_tokens": 100, "prefix_reuse_path": "root"},
                "timings_seconds": {"ttft": 1.0, "prefill": 1.0, "decode": decode, "total": 1.0 + decode}}
    write_jsonl(tmp_path / "log.jsonl", [rec("a", "stop_token", 11, 8.0), rec("b", "cancelled", 3, 1.0)])
    parsed = ab_runner.parse_arm_log(str(tmp_path / "log.jsonl"))
    agg = parsed["aggregates"]
    assert agg["n_requests"] == 1 and agg["n_cancelled"] == 1
    assert agg["ttft_s_median"] == 1.0                              # the cancelled 1 s decode is not a sample
    assert agg["output_tps_overall"] == pytest.approx(10 / 8.0)     # 10 decoded tokens, not 11
    assert agg["response_tps_overall"] == pytest.approx(11 / 9.0)


def test_ab_verdict_needs_the_whole_workload_in_every_arm(tmp_path):  # DR-615
    empty = ab_runner.parse_arm_log(str(tmp_path / "absent.jsonl"))
    assert ab_runner.coverage_problems("control", empty, 10, [])
    full = {"aggregates": {"n_requests": 10, "n_errors": 0, "n_cancelled": 0}}
    assert ab_runner.coverage_problems("control", full, 10, []) == []
    assert ab_runner.coverage_problems("control", full, 10, [301])           # an HTTP call failed
    assert ab_runner.coverage_problems("control", dict(aggregates=dict(full["aggregates"], n_requests=9)), 10, [])


def test_the_measured_request_is_the_last_message_with_arguments_from_its_tool_schema():  # DR-567, DR-568
    tools = ab_workloads.build_tools()
    import random
    rng = random.Random(1)
    base = ab_workloads.build_base(rng, tools, 4000)
    msgs = ab_workloads._extend(rng, tools, base, 3000, 100, "the question")
    assert msgs[-1] == {"role": "user", "content": "the question"}
    ab_workloads.validate_history(msgs, tools)
    calls = [tc["function"] for m in msgs for tc in m.get("tool_calls") or []]
    assert calls
    by_name = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    for fn in calls:
        assert set(json.loads(fn["arguments"])) == set(by_name[fn["name"]]["properties"])
    broken = json.loads(json.dumps(msgs))
    for m in broken:
        for tc in m.get("tool_calls") or []:
            tc["function"]["arguments"] = "{}"
    with pytest.raises(ValueError, match="lacks"):
        ab_workloads.validate_history(broken, tools)


@pytest.mark.skipif(sys.platform != "win32", reason="the runner's serves are Windows processes")
def test_watchdog_timeout_ends_the_runner_children_too(tmp_path):  # DR-253
    pid_file = tmp_path / "child.pid"
    child = ("import subprocess, sys, time\n"
             "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
             "open(%r, 'w').write(str(p.pid))\n"
             "time.sleep(60)\n" % str(pid_file))
    script = tmp_path / "runner_stub.py"
    script.write_text(child, encoding="utf-8")
    ab_watchdog.DEPLOY = str(tmp_path)
    with pytest.raises(subprocess.TimeoutExpired):
        ab_watchdog.run_runner([sys.executable, str(script)], timeout=3)
    pid = int(pid_file.read_text())
    time.sleep(1)
    alive = subprocess.run(["tasklist", "/FI", "PID eq %d" % pid], capture_output=True, text=True).stdout
    assert str(pid) not in alive.replace("PID eq", "")


# ---------------------------------------------------------------------------------------
# bench/decode_quality/copy_prompts.py, bench/engine_quality/make_vllm_27b_copy.py
# ---------------------------------------------------------------------------------------

def load_script(path: Path, name: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_copy_rename_target_is_a_code_identifier_not_prose():  # DR-524
    copy_prompts = load_script(ROOT / "bench/decode_quality/copy_prompts.py", "copy_prompts")
    text = ("// compaction compaction compaction compaction\n"
            "/* compaction again */\n"
            'const char* note = "compaction compaction";\n'
            "int run_compute(int a) { return a ? run_compute(a - 1) : 0; }\n")
    assert copy_prompts.renamed_identifier(text) == "run_compute"
    py = "# compaction compaction compaction\n'''compaction compaction'''\ndef run_compute(a):\n    return run_compute(a)\n"
    assert copy_prompts.renamed_identifier(py, python=True) == "run_compute"
    assert copy_prompts.renamed_identifier("// only compaction compaction prose\n") is None


def write_safetensors(path: Path, name: str, dtype: str, shape, payload: bytes) -> None:
    header = json.dumps({name: {"dtype": dtype, "shape": shape, "data_offsets": [0, len(payload)]}}).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header + payload)


def test_vllm_copy_decodes_only_the_expected_encoding_and_publishes_atomically(tmp_path, monkeypatch):  # DR-525, DR-526
    pytest.importorskip("torch")
    mod = load_script(ROOT / "bench/engine_quality/make_vllm_27b_copy.py", "make_vllm_27b_copy")
    from types import SimpleNamespace

    def fake_artifact(fmt, raw, shape=(2, 4), nbytes=None):
        obj = SimpleNamespace(id=mod.EMBEDDING, format=fmt, shape=shape,
                              bytes=len(raw) if nbytes is None else nbytes)

        class Fake:
            objects = [obj]

            def __init__(self, path):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read_object(self, object_id):
                return raw

        return Fake

    source = tmp_path / "src"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    codes = bytes([0x38] * 8)                       # E4M3 1.0
    scales = bytes([0x80, 0x3F, 0x00, 0x40])        # BF16 1.0 and 2.0
    # incompatible destination dtype: refused before anything is copied, nothing left behind
    write_safetensors(source / "model.safetensors", mod.NAME, "F16", [2, 4], bytes(16))
    monkeypatch.setattr(mod, "Artifact", fake_artifact(mod.ENCODING, codes + scales))
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="not BF16"):
        mod.make_copy(source, "artifact", out)
    assert not out.exists() and [p.name for p in tmp_path.iterdir()] == ["src"]
    # a source encoding that is not FP8 rows with BF16 scales is never decoded as one
    write_safetensors(source / "model.safetensors", mod.NAME, "BF16", [2, 4], bytes(16))
    monkeypatch.setattr(mod, "Artifact", fake_artifact("raw_f32", bytes(32), nbytes=32))
    with pytest.raises(SystemExit, match="not fp8_e4m3fn_row_bf16"):
        mod.make_copy(source, "artifact", out)
    monkeypatch.setattr(mod, "Artifact", fake_artifact(mod.ENCODING, codes + scales, nbytes=11))
    with pytest.raises(SystemExit, match="bytes, not"):
        mod.make_copy(source, "artifact", out)
    assert not out.exists() and [p.name for p in tmp_path.iterdir()] == ["src"]
    # the compatible case writes bf16(code x scale) and publishes the finished directory
    monkeypatch.setattr(mod, "Artifact", fake_artifact(mod.ENCODING, codes + scales))
    mod.make_copy(source, "artifact", out)
    data = (out / "model.safetensors").read_bytes()
    assert data[-16:] == bytes([0x80, 0x3F] * 4 + [0x00, 0x40] * 4)
    assert (out / "ENGINE-COMPARE.txt").exists() and sorted(p.name for p in tmp_path.iterdir()) == ["out", "src"]


@pytest.mark.parametrize("present", range(8))
def test_ab_restores_ranks_and_both_calibrations(tmp_path, monkeypatch, present):
    monkeypatch.setattr(runner, "STATE_DIR", tmp_path)
    monkeypatch.setattr(runner, "_expert_state_snapshots", {})
    monkeypatch.setattr(runner, "EXPERT_STATE_RESET", "auto")
    files = [tmp_path / ("m.expert-state" + suffix) for suffix in ("", ".cpu-rates", ".cpu-rates-decode")]
    for i, path in enumerate(files):
        if present & (1 << i):
            path.write_bytes(bytes([i]))
    runner.reset_expert_state("m", [], tmp_path)
    for path in files:
        path.write_bytes(b"arm A")
    runner._expert_state_snapshots = json.loads(json.dumps(runner._expert_state_snapshots))
    runner.reset_expert_state("other", [("--expert-state", "./m.expert-state")], tmp_path)
    assert len(runner._expert_state_snapshots) == 1
    for i, path in enumerate(files):
        assert path.read_bytes() == bytes([i]) if present & (1 << i) else not path.exists()


def test_explicit_seed_keeps_target_calibration_and_checks_snapshot_before_restore(tmp_path, monkeypatch):
    saved, target, rates = tmp_path / "saved", tmp_path / "state", tmp_path / "state.cpu-rates"
    saved.write_bytes(b"seed")
    rates.write_bytes(b"initial")
    monkeypatch.setattr(runner, "STATE_DIR", tmp_path)
    monkeypatch.setattr(runner, "_expert_state_snapshots", {})
    monkeypatch.setattr(runner, "EXPERT_STATE_RESET", f"{saved}|{target}")
    flags = [("--expert-state", "state")]
    key = runner.reset_expert_state("m", flags, tmp_path)
    assert target.read_bytes() == b"seed"
    rates.write_bytes(b"arm A")
    runner.reset_expert_state("m", [("--expert-state", "off")], tmp_path)
    assert rates.read_bytes() == b"arm A"
    runner.reset_expert_state("m", flags, tmp_path)
    assert rates.read_bytes() == b"initial"
    digest = runner._expert_state_snapshots[key][".cpu-rates"]["sha256"]
    (tmp_path / f"expert-state-{digest}.snapshot").write_bytes(b"corrupt")
    target.write_bytes(b"arm B")
    with pytest.raises(ValueError, match="snapshot changed"):
        runner.reset_expert_state("m", flags, tmp_path)
    assert target.read_bytes() == b"arm B"
    monkeypatch.setattr(runner, "EXPERT_STATE_RESET", "off")
    runner.reset_expert_state("m", flags, tmp_path)
    assert target.read_bytes() == b"arm B"
