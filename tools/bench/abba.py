#!/usr/bin/env python3
"""Interleaved A/B (ABBA) timing of infernix_bench arms, with the checks this repository's A/Bs need.

Each sample is one fresh infernix_bench process. Arms differ by environment (INFERNIX_TMP_* switches)
and/or arguments (--fast-path, options); the bench binary may differ per arm too. The runner:

* runs a discarded warm-up process first (the first session after a build decodes slow);
* interleaves the arms in rotating order per block (A B / B A for two arms, a Latin rotation for
  more), so drift lands on every arm alike;
* adds a noise arm (the control again, under another name) unless --no-noise-arm: a same-engine pair
  whose verdict must be "no difference", else the run is marked noisy;
* checks every process's startup evidence: the `temporary switches |` record must show each arm's
  expected switch values (a positive control that the arm really ran), the PCIe link probe must read
  at least --min-link-gbs, the CPU expert team rate must lie within --cpu-rate-tolerance of the run's
  median, and the configured fast paths and n-gram residency must match the arm;
* guards the PCIe link *width*, which is a different question from the probe rate: a card sitting in
  an x8 slot instead of an x16 one (or a link that trained down mid-run) changes what the arms are
  measuring, and a bandwidth probe alone cannot tell the two apart. The discarded warm-up's report
  must show `--expect-width` (the run refuses to start otherwise), and every sample's own probe must
  match it -- or, with no explicit width, match the width the run's other reports show;
* varies the prompt per block when the arm file lists corpus offsets (a repeated prompt flatters a
  warm expert cache);
* reports, per metric and arm against the control: pairs where the arm was better, worse and tied, the
  mean paired difference, the median paired ratio, the ratio of pooled means (descriptive: the verdict's
  direction is the signed-rank test's, and a ratio is "n/a" for a zero or signed control), and a two-sided
  exact Wilcoxon signed-rank p-value with Holm's correction over the metric's arms, so one run decides
  several arms honestly (each metric is its own family). The noise arm is tested by itself, outside that
  correction;
* says before it starts, and first in its report, when the pairs are too few for any outcome to be
  significant: such an arm is "undecidable", never "no resolved difference". n pairs that all agree give
  p = 2 / 2^n, times the number of arms: 6 blocks can resolve one arm, 8 blocks up to six.

Arm file (JSON):

    {
      "bench": "E:/Infernix/.local/build-integrate/bench/Release/infernix_bench.exe",
      "common_args": ["--weights", "D:/.../FP4-Local-00001-of-00003.infernix", "--kv-dtype", "int8",
                      "-pg", "1280,256", "-r", "2", "--warmup", "1", "--ngram-residency", "volume"],
      "env": {"PATH": "..."},                      # optional, added to every arm
      "corpus_offsets": [0, 40000, 80000],         # optional: --corpus-offset per block, rotating
      "metrics": [{"name": "decode_output_tok_s", "higher_is_better": true},
                  {"name": "prefill_tok_s", "higher_is_better": true}],
      "expect_width": 16,                          # optional: refuse to start at another link width
      "test": "pg1280,256",                        # optional: the test label to read (default: first)
      "control": "base",
      "arms": [
        {"name": "base"},
        {"name": "slots", "env": {"INFERNIX_TMP_STAGING_SLOTS": "64"},
         "expect_switches": {"INFERNIX_TMP_STAGING_SLOTS": "64"}},
        {"name": "f16", "args": ["--fast-path", "f16-accumulate-prefill"]}
      ]
    }

Replay-bench metrics (candidates §8.5 CF-03): with "INFERNIX_TMP_REPLAY_BENCH": "<warm rounds>" in the
common env, a greedy request with --expert-state (or warm rounds) replays the same rounds against a
frozen expert cache, and the metrics "replay_ms_per_round" (device time less CPU waits per decode
round), "replay_device_ms", "replay_wait_ms" and "replay_less_waits_ms" (all lower is better) are read
from each process's log; use them for exact sub-1 % items.

Several runs of the same arm file, kept in separate --out directories, are compared afterwards with
`join_reports.py`, which joins stored reports across link widths and builds.

Usage: abba.py ARMS.json --out DIR [--blocks 8] [--timeout 1800] [--expect-width 16]
Writes DIR/report.md and DIR/summary.json (with the inventory of samples and which were accepted), and keeps
every process's JSON report and logs. Exit status: 0 with at least one arm compared against the control, 4
when the link guard refuses to start, 5 when no pair was usable (the outputs are still written).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import gpu_session

LINK_RE = re.compile(r"PCIe link to the GPU: ([0-9.]+) GB/s")
CPU_RATE_RE = re.compile(r"CPU expert team: (\d+) workers[^,]*, ([0-9.]+) experts/s")
# INFERNIX_TMP_REPLAY_BENCH's release line (models/qwen4/program/lanes.cpp release()).
REPLAY_RE = re.compile(r"replay bench: (\d+) rounds, ([0-9.]+) ms device time, ([0-9.]+) ms CPU waits, "
                       r"(-?[0-9.]+) ms less waits \((-?[0-9.]+) ms a round\)")


@dataclass(frozen=True)
class Link:
    """The PCIe link an `infernix_bench` report's probe recorded, taken right after its measured runs
    (an idle GPU drops its link generation, so the bench probes while the device is still loaded)."""

    generation: int | None = None
    width: int | None = None
    max_generation: int | None = None
    max_width: int | None = None

    def __str__(self) -> str:
        gen = f"gen{self.generation}" if self.generation else "gen?"
        width = f"x{self.width}" if self.width else "x?"
        return f"{gen} {width}"

    @property
    def order(self) -> tuple[int, int]:
        """Narrowest and slowest first, so a ratio reads as the better link over the worse one."""
        return (self.width or 0, self.generation or 0)

    @property
    def full(self) -> str:
        """The reading beside the device's own maximum: `gen5 x8 of gen5 x16`."""
        if self.max_width is None and self.max_generation is None:
            return str(self)
        return f"{self} of gen{self.max_generation or '?'} x{self.max_width or '?'}"


def link_of(report: dict[str, Any] | None) -> Link:
    """A report's machine probe. `infernix_bench` writes an unmeasured 0 as null, so None is honest."""
    machine = (report or {}).get("machine") or {}

    def number(name: str) -> int | None:
        value = machine.get(name)
        return int(value) if isinstance(value, (int, float)) and value else None

    return Link(number("pcie_generation"), number("pcie_width"),
                number("pcie_max_generation"), number("pcie_max_width"))


def link_problem(link: Link, expect_width: int | None) -> str | None:
    """What this link fails to show about a run meant to run at `expect_width`, or None."""
    if expect_width is None:
        return None
    if link.width is None:
        return (f"no PCIe link width in the report, so it cannot be checked against x{expect_width} "
                "(the probe needs a device the bench can query)")
    if link.width != expect_width:
        return f"link width {link} (expected x{expect_width})"
    return None


@dataclass
class Arm:
    name: str
    env: dict[str, str] = field(default_factory=dict)
    args: list[str] = field(default_factory=list)
    bench: str | None = None
    expect_switches: dict[str, str] = field(default_factory=dict)


@dataclass
class Sample:
    arm: str
    block: int
    order: int
    report: dict[str, Any] | None
    log_text: str
    returncode: int
    seconds: float
    problems: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------------------------
# Statistics


def signed_ranks(differences: list[float]) -> tuple[list[float], list[float]]:
    """The non-zero differences and the rank of each by absolute size (the average rank for ties)."""
    d = [x for x in differences if x != 0.0]
    n = len(d)
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        average = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = average
        i = j + 1
    return d, ranks


def signed_rank_balance(differences: list[float]) -> float:
    """The signed-rank statistic's direction: the positive differences' rank sum less its mean under no
    difference. Positive when the positive differences carry the larger ranks, which is the side a
    significant signed-rank p-value then favours."""
    d, ranks = signed_ranks(differences)
    return sum(r for r, x in zip(ranks, d) if x > 0) - len(d) * (len(d) + 1) / 4.0


def wilcoxon_signed_rank(differences: list[float]) -> float:
    """Two-sided p-value of the Wilcoxon signed-rank test (zeros dropped, average ranks for ties).

    Exact by enumeration up to 20 non-zero differences, the normal approximation with a tie
    correction above that."""
    d, ranks = signed_ranks(differences)
    n = len(d)
    if n == 0:
        return 1.0
    w_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    total = n * (n + 1) / 2.0
    if n <= 20:
        # Distribution of W+ over every sign assignment of these ranks.
        doubled = [int(round(2 * r)) for r in ranks]
        counts: dict[int, int] = {0: 1}
        for r in doubled:
            nxt: dict[int, int] = {}
            for s, c in counts.items():
                nxt[s] = nxt.get(s, 0) + c
                nxt[s + r] = nxt.get(s + r, 0) + c
            counts = nxt
        observed = int(round(2 * w_plus))
        centre = int(round(total))  # 2 * (total / 2)
        distance = abs(observed - centre)
        extreme = sum(c for s, c in counts.items() if abs(s - centre) >= distance)
        return min(1.0, extreme / float(2**n))
    mean = total / 2.0
    tie_sum = 0.0
    for _, group in itertools.groupby(sorted(abs(x) for x in d)):
        t = len(list(group))
        tie_sum += t**3 - t
    variance = n * (n + 1) * (2 * n + 1) / 24.0 - tie_sum / 48.0
    if variance <= 0:
        return 1.0
    z = (abs(w_plus - mean) - 0.5) / math.sqrt(variance)
    return min(1.0, math.erfc(max(z, 0.0) / math.sqrt(2.0)))


def holm(p_values: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def smallest_p(pairs: int, tests: int = 1) -> float:
    """The smallest Holm-adjusted p-value the signed-rank test can give one of `tests` arms over `pairs` pairs
    while the other arms show nothing: every pair agrees, so only the two extreme sign patterns count."""
    return min(1.0, tests * 2.0 ** (1 - pairs)) if pairs > 0 else 1.0


def blocks_needed(tests: int, alpha: float) -> int:
    """The fewest blocks with which one of `tests` arms can reach significance by itself, rounded up to an even
    number: the schedule reverses its order every second block, so only an even count balances drift."""
    blocks = 2
    while smallest_p(blocks, tests) >= alpha:
        blocks += 2
    return blocks


# ---------------------------------------------------------------------------------------------
# Schedule and checks


def schedule(arm_names: list[str], blocks: int) -> list[list[str]]:
    """Per block, the arm order: A B then B A for two arms; a rotation of the arms for more, each
    block reversing the previous direction, so every arm takes every position equally often."""
    out = []
    n = len(arm_names)
    for block in range(blocks):
        shift = (block // 2) % n if n > 2 else 0
        rotated = arm_names[shift:] + arm_names[:shift]
        out.append(rotated if block % 2 == 0 else list(reversed(rotated)))
    return out


def sample_tag(block: int, position: int, arm: str) -> str:
    """A sample's file stem: its report is `<tag>.json` and its log `<tag>.log` (join_reports.py reads the tag back)."""
    return f"b{block:02d}-{position}-{arm}"


def parse_switches(record: str) -> dict[str, str]:
    """`NAME=value | NAME=value | ...` (the startup log's temporary switches record) as a dict."""
    out: dict[str, str] = {}
    for part in record.split("|"):
        part = part.strip()
        if "=" in part:
            name, value = part.split("=", 1)
            out[name.strip()] = value.strip()
    return out


def option_value(args: list[str], option: str) -> str | None:
    """The last `option VALUE` in an argument list (the bench takes the last of a repeated option)."""
    found = None
    for i, arg in enumerate(args[:-1]):
        if arg == option:
            found = args[i + 1]
    return found


def check_sample(sample: Sample, arm: Arm, min_link_gbs: float,
                 expect_width: int | None = None, common_args: list[str] | None = None,
                 common_env: dict[str, str] | None = None, expected_offset: int | None = None,
                 require_link_reading: bool = False) -> None:
    if sample.returncode != 0 or sample.report is None:
        sample.problems.append(f"exit {sample.returncode} or no report")
        return
    # infernix_bench's JSON report records the run's switches and fast paths in its config object.
    config = sample.report.get("config", {})
    switches = parse_switches(config.get("temporary_switches", ""))
    # Every INFERNIX_TMP_* value the process was given (the common environment, then the arm's own, which
    # takes precedence) must show in the record, as must expect_switches.
    expected = {k: v for k, v in (common_env or {}).items() if k.startswith("INFERNIX_TMP_")}
    expected.update({k: v for k, v in arm.env.items() if k.startswith("INFERNIX_TMP_")})
    expected.update(arm.expect_switches)
    for name, value in expected.items():
        if switches.get(name) != value:
            sample.problems.append(f"switch {name}={switches.get(name, 'absent')} (expected {value})")
    # The report's fast_paths is the comma-separated list of the paths the run had (or "none" / "off"): compare names.
    arguments = [*(common_args or []), *arm.args]
    wanted = [a for i, a in enumerate(arguments) if i > 0 and arguments[i - 1] == "--fast-path"]
    configured = config.get("fast_paths", "")
    have = {name.strip() for name in configured.split(",")}
    for path in wanted:
        if path not in have:
            sample.problems.append(f"fast path {path} not in the report's fast_paths ({configured})")
    # The n-gram residency the bench was asked for (the last request; auto when none) is what its report records.
    requested = option_value(arguments, "--ngram-residency")
    observed = config.get("ngram_residency")
    if observed is not None or requested is not None:
        if observed != (requested or "auto"):
            sample.problems.append(f"ngram_residency {observed or 'absent'} (requested {requested or 'auto'})")
    # The paired corpus offset is the runner's to set; a report that shows another one ran another workload.
    if expected_offset is not None:
        reported = config.get("corpus_offset")
        if reported is not None and reported != expected_offset:
            sample.problems.append(f"corpus offset {reported} (the block's paired offset is {expected_offset})")
    # The throughput floor reads the engine's logged link rate. Only a floor asked for explicitly also reads the
    # report's own machine probe when the log has no such line, and refuses a run that shows neither: by default
    # a run whose engine logs no link (a resident model, which does not stream weights over it) is not held to the
    # floor, as before.
    link = LINK_RE.findall(sample.log_text)
    machine = sample.report.get("machine")
    structured = machine.get("h2d_gbps") if isinstance(machine, dict) else None
    if link:
        reading: float | None = float(link[-1])
    elif require_link_reading and isinstance(structured, (int, float)) and not isinstance(structured, bool) \
            and math.isfinite(structured):
        reading = float(structured)
    else:
        reading = None
    if reading is None:
        if require_link_reading:
            sample.problems.append(f"no host-to-device throughput reading, so the {min_link_gbs} GB/s floor "
                                   "cannot be checked")
    elif reading < min_link_gbs:
        sample.problems.append(f"link probe {reading:g} GB/s below {min_link_gbs}")
    problem = link_problem(link_of(sample.report), expect_width)
    if problem:
        sample.problems.append(problem)


def apply_link_guard(samples: list[Sample], expect_width: int | None) -> dict[str, Any]:
    """Exclude the samples whose report shows another PCIe link width than the run's, and describe the
    link the run was made on.

    Without an expectation the run's width is the one its reports mostly record (the first seen wins a
    tie) and every disagreeing sample is excluded here. Under --expect-width the expectation is the
    authority and check_sample has already marked each mismatched sample, so nothing new is excluded
    here and the run's majority width must not outrank it; the evidence is still collected for the
    report.
    """
    pairs = [(s, link_of(s.report)) for s in samples]
    widths = [link.width for _, link in pairs if link.width is not None]
    # The run's own width is the majority of the samples still standing: one already excluded for another
    # reason (a failed switch check, say) is diagnostic evidence and must not outvote the good ones.
    standing = [link.width for sample, link in pairs if not sample.problems and link.width is not None]
    run_width = expect_width if expect_width is not None else (
        statistics.mode(standing) if standing else None)
    run_link = next((link for _, link in pairs if link.width == run_width), None)
    if expect_width is None and run_width is not None:
        for sample, link in pairs:
            if link.width is not None and link.width != run_width:
                sample.problems.append(
                    f"link width x{link.width} differs from this run's x{run_width} "
                    "(the card moved, or the link retrained, mid-run)")
    return {"run": str(run_link) if run_link else None, "width": run_width, "expected": expect_width,
            "widths": sorted(set(widths)),
            "without_probe": sum(1 for s, link in pairs if s.report is not None and link.width is None)}


def cpu_rate(sample: Sample) -> float | None:
    found = CPU_RATE_RE.findall(sample.log_text)
    return float(found[-1][1]) if found else None


def replay_value(log_text: str, metric: str) -> float | None:
    """The replay bench's last release line (INFERNIX_TMP_REPLAY_BENCH; cumulative since startup)."""
    found = REPLAY_RE.findall(log_text)
    if not found:
        return None
    rounds, device_ms, wait_ms, less_ms, per_round = found[-1]
    return {"replay_ms_per_round": float(per_round), "replay_device_ms": float(device_ms),
            "replay_wait_ms": float(wait_ms), "replay_less_waits_ms": float(less_ms)}.get(metric)


def sample_value(sample: Sample, test: str | None, metric: str) -> float | None:
    if metric.startswith("replay_"):
        return replay_value(sample.log_text, metric)
    return metric_value(sample.report, test, metric) if sample.report is not None else None


def chosen_test(report: dict[str, Any], test: str | None) -> dict[str, Any] | None:
    """The test row a comparison reads: the one labelled `test`, or the report's first when none is named."""
    tests = report.get("tests", [])
    if not isinstance(tests, list):
        return None
    return next((t for t in tests if isinstance(t, dict) and (test is None or t.get("label") == test)), None)


def metric_value(report: dict[str, Any], test: str | None, metric: str) -> float | None:
    chosen = chosen_test(report, test)
    if chosen is None:
        return None
    value = chosen.get(metric + "_mean")
    # A NaN, an infinity or a Boolean is an unavailable metric, not a number to rank.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


# ---------------------------------------------------------------------------------------------
# Running


def run_sample(arm: Arm, config: dict[str, Any], out: Path, tag: str, extra: list[str],
               timeout: float) -> Sample:
    bench = arm.bench or config["bench"]
    report_path = out / f"{tag}.json"
    log_path = out / f"{tag}.log"
    command = [bench, *config.get("common_args", []), *extra, *arm.args, "-o", "json",
               "--output-file", str(report_path)]
    env = dict(os.environ)
    env.update(config.get("env", {}))
    env.update(arm.env)
    # A report on disk afterwards must be this process's: a file left by an earlier run of the same tag is removed.
    report_path.unlink(missing_ok=True)
    start = time.time()
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        log.write(" ".join(command) + "\n")
        log.flush()
        try:
            with gpu_session.child_options() as lease:
                process = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                         timeout=timeout, check=False, **lease)
            code = process.returncode
        except subprocess.TimeoutExpired:
            code = -9
    seconds = time.time() - start
    text = log_path.read_text(encoding="utf-8", errors="replace")
    report = None
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            report = None
    return Sample(arm.name, -1, -1, report, text, code, seconds)


def analyse(samples: list[Sample], arms: dict[str, Arm], control: str, metrics: list[dict[str, Any]],
            test: str | None, cpu_tolerance: float, expect_width: int | None = None,
            noise: str | None = None) -> dict[str, Any]:
    """Pair every arm with the control per block and test each metric. `noise` names the noise arm: it asks
    whether the run is quiet, not whether an arm differs, so it is tested by itself and never costs the real
    arms a share of Holm's correction."""
    link = apply_link_guard(samples, expect_width)
    # The run's median CPU rate comes from the samples still standing; excluded ones are diagnostic only.
    rates = [r for r in (cpu_rate(s) for s in samples if not s.problems) if r]
    if rates:
        median_rate = statistics.median(rates)
        for s in [s for s in samples if not s.problems]:
            r = cpu_rate(s)
            if r and abs(r / median_rate - 1.0) > cpu_tolerance:
                s.problems.append(f"CPU expert rate {r:.0f}/s vs run median {median_rate:.0f}/s")
    valid = [s for s in samples if not s.problems]
    by_block: dict[int, dict[str, Sample]] = {}
    for s in valid:
        by_block.setdefault(s.block, {})[s.arm] = s
    results: dict[str, Any] = {"link": link, "metrics": {}, "excluded": [
        {"arm": s.arm, "block": s.block, "problems": s.problems} for s in samples if s.problems],
        # Every sample run and whether its report may be used: join_reports.py joins only the accepted ones.
        "samples": [{"tag": sample_tag(s.block, s.order, s.arm), "arm": s.arm, "block": s.block,
                     "accepted": not s.problems} for s in samples]}
    for metric in metrics:
        name = metric["name"]
        higher = bool(metric.get("higher_is_better", True))
        rows = []
        p_values = []
        for arm in arms:
            if arm == control:
                continue
            pairs = []
            mismatched = 0
            for block in sorted(by_block):
                group = by_block[block]
                if arm in group and control in group:
                    if test is None and not name.startswith("replay_"):
                        # With no test named, each report's first test is read: the two must be the same case.
                        labels = [(chosen_test(group[x].report, None) or {}).get("label")
                                  for x in (arm, control) if group[x].report is not None]
                        if len(set(labels)) > 1:
                            mismatched += 1
                            continue
                    a = sample_value(group[arm], test, name)
                    c = sample_value(group[control], test, name)
                    if a is not None and c is not None:
                        pairs.append((a, c))
            if not pairs:
                rows.append({"arm": arm, "pairs": 0, "mismatched_cases": mismatched})
                p_values.append(1.0)
                continue
            differences = [a - c for a, c in pairs]
            better = sum(1 for d in differences if (d > 0 if higher else d < 0))
            worse = sum(1 for d in differences if (d < 0 if higher else d > 0))
            p = wilcoxon_signed_rank(differences)
            p_values.append(p)
            # The paired differences are the evidence and always exist. Ratios need a positive control in every pair
            # (a zero or signed control, as the replay metrics can give, has none), else they are unavailable.
            ratios = [a / c for a, c in pairs] if all(c > 0 for _, c in pairs) else None
            control_mean = statistics.fmean(c for _, c in pairs)
            rows.append({
                "arm": arm,
                "pairs": len(pairs),
                "mismatched_cases": mismatched,
                "better": better,
                "worse": worse,
                "ties": len(pairs) - better - worse,
                "rank_balance": signed_rank_balance(differences),
                "mean_difference": statistics.fmean(differences),
                "median_ratio": statistics.median(ratios) if ratios else None,
                "worst_ratio": (min(ratios) if higher else max(ratios)) if ratios else None,
                "pooled_mean_ratio": statistics.fmean(a for a, _ in pairs) / control_mean if ratios else None,
                "arm_mean": statistics.fmean(a for a, _ in pairs),
                "control_mean": control_mean,
                "p": p,
            })
        for family in ([i for i, row in enumerate(rows) if row["arm"] != noise],
                       [i for i, row in enumerate(rows) if row["arm"] == noise]):
            for i, adjusted in zip(family, holm([p_values[i] for i in family])):
                rows[i]["p_holm"] = adjusted
                rows[i]["smallest_p_holm"] = smallest_p(rows[i]["pairs"], len(family))
        results["metrics"][name] = {"higher_is_better": higher, "arms": rows}
    return results


def verdict(row: dict[str, Any], higher: bool, alpha: float) -> str:
    if not row.get("pairs"):
        return "no valid pairs"
    if row["p_holm"] < alpha:
        # The direction is the signed-rank test's own, never the pooled mean's (an outlier can carry that one).
        return "better" if (row["rank_balance"] > 0) == higher else "worse"
    if row["ties"] == row["pairs"]:
        return "identical in every pair"
    if row["smallest_p_holm"] >= alpha:
        # No outcome of this many pairs is significant, so the absence of a verdict says nothing about the arm.
        side = ("better in every pair, " if row["better"] == row["pairs"]
                else "worse in every pair, " if row["worse"] == row["pairs"] else "")
        return f"{side}**undecidable: {row['pairs']} pairs are too few**"
    return "no resolved difference"


def ratio_text(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def write_report(out: Path, results: dict[str, Any], config: dict[str, Any], noise: str | None,
                 alpha: float) -> None:
    lines = ["# ABBA report", "", f"Control: `{config['control']}`. Samples are fresh processes; "
             "ratios are arm / control per block.", ""]
    link = results.get("link") or {}
    if link:
        if link.get("run"):
            note = f"PCIe link: `{link['run']}`"
            if link.get("expected") is not None:
                note += f", guarded at x{link['expected']}"
        elif link.get("width"):
            note = f"PCIe link: no report probed the guarded x{link['width']}"
        else:
            note = "PCIe link: no report carried a width probe"
        if len(link.get("widths", [])) > 1:
            note += " — its reports disagreed on width: " + ", ".join(f"x{w}" for w in link["widths"])
        if link.get("without_probe"):
            note += f"; {link['without_probe']} report(s) carried no probe"
        lines += [note, ""]
    # An arm or noise arm with too few valid pairs (too few blocks, or samples dropped) for any outcome to be
    # significant: said first, because "not significant" would read as "no difference".
    undecidable = [{"metric": name, "arm": row["arm"], "pairs": row["pairs"]}
                   for name, metric in results["metrics"].items() for row in metric["arms"]
                   if row.get("pairs") and row["smallest_p_holm"] >= alpha and row["p_holm"] >= alpha]
    if undecidable:
        tested = len({row["arm"] for metric in results["metrics"].values() for row in metric["arms"]} - {noise})
        lines += ["**THIS RUN CANNOT DECIDE: "
                  + "; ".join(f"`{u['arm']}` on {u['metric']} ({u['pairs']} pairs)" for u in undecidable)
                  + f".** Even if every pair agreed, the p-value could not fall below {alpha:g}. It is no evidence "
                  f"that the arms are equal. {tested} arm(s) under test need {blocks_needed(max(1, tested), alpha)} "
                  "blocks, none of them dropped.", ""]
    noisy = False
    noise_measured = False
    for name, metric in results["metrics"].items():
        higher = metric["higher_is_better"]
        lines += [f"## {name} ({'higher' if higher else 'lower'} is better)", "",
                  "The verdict follows the paired signed-rank test; the pooled-mean ratio is shown beside it, "
                  "not decisive. A ratio is `n/a` when a control is zero or negative in some pair. Holm's correction "
                  "covers the arms of this metric" + (f", without the noise arm `{noise}`, which is tested by itself."
                                                      if noise else "."), "",
                  "| Arm | Pairs | Better | Worse | Ties | Mean paired diff | Median ratio | Worst ratio | "
                  "Pooled-mean ratio | p | p (Holm) | Verdict |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for row in metric["arms"]:
            if not row.get("pairs"):
                note = ""
                if row.get("mismatched_cases"):
                    note = (f" ({row['mismatched_cases']} block(s) read different cases in the arm and the "
                            "control; name one with \"test\")")
                lines.append(f"| {row['arm']} | 0 | | | | | | | | | | no valid pairs{note} |")
                continue
            v = verdict(row, higher, alpha)
            if row["arm"] == noise:
                noise_measured = True
                if v in ("better", "worse"):
                    noisy = True
            lines.append(
                f"| {row['arm']} | {row['pairs']} | {row['better']} | {row['worse']} | {row['ties']} | "
                f"{row['mean_difference']:.4g} | {ratio_text(row['median_ratio'])} | "
                f"{ratio_text(row['worst_ratio'])} | {ratio_text(row['pooled_mean_ratio'])} | {row['p']:.3g} | "
                f"{row['p_holm']:.3g} | {v} |")
        lines.append("")
    if noise:
        if not noise_measured:
            lines += [f"Noise arm `{noise}` (the control again): **not measured (no valid pairs), so this run "
                      "cannot show that it is quiet.**", ""]
        elif not noisy and any(u["arm"] == noise for u in undecidable):
            lines += [f"Noise arm `{noise}` (the control again): **too few pairs to resolve any difference, so this "
                      "run cannot show that it is quiet.**", ""]
        else:
            lines += [f"Noise arm `{noise}` (the control again): "
                      + ("**a resolved difference: this run is noisy, do not trust its verdicts.**" if noisy
                         else "no resolved difference."), ""]
    if results["excluded"]:
        lines += ["## Excluded samples", ""]
        for item in results["excluded"]:
            lines.append(f"- {item['arm']} block {item['block']}: {'; '.join(item['problems'])}")
        lines.append("")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    summary = {"noisy": noisy, "undecidable": undecidable, **results}
    if noise:
        summary["noise"] = {"arm": noise, "measured": noise_measured, "noisy": noisy}
    # The acceptance inventory decides which samples join_reports admits, so publish it whole or not at all:
    # an interrupted write must not leave a truncated summary.json beside the reports.
    pending = out / "summary.json.tmp"
    pending.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(pending, out / "summary.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("arms", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=8,
                        help="interleaved blocks, one sample of every arm in each (default 8, which can resolve up "
                             "to six arms at --alpha 0.05; six blocks resolve one arm only if no sample is "
                             "dropped)")
    parser.add_argument("--timeout", type=float, default=1800.0, help="seconds per process")
    parser.add_argument("--min-link-gbs", type=float, default=None,
                        help="the measured host-to-device rate every process must at least reach (default "
                             "20; a process with no reading at all is refused only when this is given)")
    parser.add_argument("--expect-width", type=int, default=None, metavar="N",
                        help="refuse to start, and drop any sample whose report shows another width, "
                             "unless every report's PCIe probe reads xN (8, 16, ...)")
    parser.add_argument("--cpu-rate-tolerance", type=float, default=0.15)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--no-noise-arm", action="store_true")
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args(argv)

    config = json.loads(args.arms.read_text(encoding="utf-8"))
    arms = {a["name"]: Arm(**a) for a in config["arms"]}
    control = config["control"]
    if control not in arms:
        raise SystemExit(f"control arm {control!r} is not in the arm file")
    expect_width = args.expect_width if args.expect_width is not None else config.get("expect_width")
    offsets = config.get("corpus_offsets", [])
    if offsets:
        # The rotating offset is each block's paired workload: the bench takes the last --corpus-offset it
        # is given, so one an arm or the common arguments carry would silently replace it.
        for owner, owned in [("common_args", config.get("common_args", [])),
                             *((f"arm {a.name!r}", a.args) for a in arms.values())]:
            if "--corpus-offset" in owned:
                raise SystemExit(f"{owner} sets --corpus-offset, which corpus_offsets owns for every arm")
    noise = None
    if not args.no_noise_arm:
        noise = control + "-again"
        if noise in arms:
            raise SystemExit(f"arm {noise!r} collides with the noise arm (the control again) this run adds; "
                             "rename it or pass --no-noise-arm")
        base = arms[control]
        arms[noise] = Arm(noise, dict(base.env), list(base.args), base.bench, dict(base.expect_switches))
    args.out.mkdir(parents=True, exist_ok=True)
    min_link_gbs = 20.0 if args.min_link_gbs is None else args.min_link_gbs
    tested = max(1, len(arms) - 1 - (noise is not None))
    if smallest_p(args.blocks, tested) >= args.alpha:
        print(f"abba.py: WARNING: {args.blocks} blocks cannot resolve any difference of {tested} arm(s) at alpha "
              f"{args.alpha:g}, however large; pass --blocks {blocks_needed(tested, args.alpha)} or more",
              file=sys.stderr, flush=True)

    with gpu_session.session():
        if not args.no_warmup:
            print("warm-up process (discarded)", flush=True)
            warm = run_sample(arms[control], config, args.out, "warmup", [], args.timeout)
            warm_link = link_of(warm.report)
            print(f"link probe in the warm-up report: {warm_link.full}", flush=True)
            problem = link_problem(warm_link, expect_width)
            if problem:
                print(f"abba.py: refusing to start: {problem}", file=sys.stderr, flush=True)
                return 4

        samples: list[Sample] = []
        for block, order in enumerate(schedule(list(arms), args.blocks)):
            extra = ["--corpus-offset", str(offsets[block % len(offsets)])] if offsets else []
            for position, name in enumerate(order):
                tag = sample_tag(block, position, name)
                sample = run_sample(arms[name], config, args.out, tag, extra, args.timeout)
                sample.block, sample.order = block, position
                check_sample(sample, arms[name], min_link_gbs, expect_width, config.get("common_args", []),
                             config.get("env", {}), offsets[block % len(offsets)] if offsets else None,
                             args.min_link_gbs is not None)
                samples.append(sample)
                status = "ok" if not sample.problems else "; ".join(sample.problems)
                print(f"block {block} {name}: {sample.seconds:.0f} s, {status}", flush=True)

    results = analyse(samples, arms, control, config.get("metrics", [{"name": "decode_output_tok_s"}]),
                      config.get("test"), args.cpu_rate_tolerance, expect_width, noise)
    write_report(args.out, results, config, noise, args.alpha)
    print((args.out / "report.md").read_text(encoding="utf-8"))
    # The outputs above are the diagnostics; a run that compared no arm with its control is not a result.
    if not any(row.get("pairs") for metric in results["metrics"].values() for row in metric["arms"]
               if row["arm"] != noise):
        print("abba.py: no valid pair of any arm with the control: the run is inconclusive", file=sys.stderr)
        return 5
    return 0


if __name__ == "__main__":
    sys.exit(main())
