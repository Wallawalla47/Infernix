"""tools/bench/idle_gap_ttft.py: sample validity, idle-time accounting and GPU-state parsing (RX-243..245).

No server, no GPU: post_stream/gpu_state/sleep are replaced and the clock is fake."""

from __future__ import annotations

import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "bench"))

import idle_gap_ttft  # noqa: E402


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def perf_counter(self) -> float:
        return self.now

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def stream(first: float | None, *, done: bool = True, prompt: int | None = 20000, cached: int | None = 0):
    return idle_gap_ttft.StreamResult(first=first, total=1.0, done=done, prompt_tokens=prompt, cached_tokens=cached)


def run_pairs(tmp_path: Path, monkeypatch, replies: list, gaps: str, probe_seconds: float = 0.0) -> list[dict]:
    clock = FakeClock()
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("word " * 20000, encoding="utf-8")
    out = tmp_path / "arm.jsonl"
    replies = list(replies)
    monkeypatch.setattr(idle_gap_ttft, "time", clock)
    monkeypatch.setattr(idle_gap_ttft, "wait_healthy", lambda *_: None)
    monkeypatch.setattr(idle_gap_ttft, "post_stream", lambda *_a, **_k: replies.pop(0))

    def probe(gpu: str = "0") -> dict:
        clock.sleep(probe_seconds)
        return {"pstate": "P0", "sm_mhz": 2000.0, "watts": 50.0}

    monkeypatch.setattr(idle_gap_ttft, "gpu_state", probe)
    args = Namespace(
        seed=1, corpus=str(corpus), doc_tokens=100, question_tokens=10, gaps=gaps, url="http://x", model="m",
        out=str(out), repeats=1, startup_seconds=1.0, gpu="0",
    )
    assert idle_gap_ttft.run(args) == 0
    return [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]


def good_pair() -> list:
    return [stream(0.5, prompt=1000, cached=0), stream(0.05, prompt=1100, cached=900)]


def test_a_seed_that_produced_no_output_is_not_a_measured_sample(tmp_path, monkeypatch) -> None:
    replies = [stream(None, done=False), stream(0.05, cached=0)] * 2  # the discarded pair, then the measured one
    rows = run_pairs(tmp_path, monkeypatch, replies, "0")
    assert len(rows) == 1 and rows[0]["ttft2"] is None and "seed" in rows[0]["rejected"]
    out = tmp_path / "arm.jsonl"
    assert idle_gap_ttft.summary([str(out)]) == 1  # no measured gap-0 pair: no baseline


def test_a_continuation_without_a_prefix_hit_is_not_a_warm_sample(tmp_path, monkeypatch) -> None:
    replies = [stream(0.5, prompt=1000), stream(0.05, prompt=1100, cached=0)] * 2
    rows = run_pairs(tmp_path, monkeypatch, replies, "0")
    assert rows[0]["ttft2"] is None and "prefix" in rows[0]["rejected"]


def test_a_seeded_continuation_with_a_prefix_hit_is_recorded(tmp_path, monkeypatch) -> None:
    rows = run_pairs(tmp_path, monkeypatch, good_pair() * 2, "0")
    assert rows[0]["ttft2"] == 0.05 and rows[0]["cached_tokens"] == 900 and "rejected" not in rows[0]


def test_the_zero_gap_arm_is_not_delayed_by_the_gpu_probe(tmp_path, monkeypatch) -> None:
    rows = run_pairs(tmp_path, monkeypatch, good_pair() * 2, "0", probe_seconds=2.0)
    assert rows[0]["idle_s"] < 0.5


def test_the_recorded_idle_time_is_the_measured_one(tmp_path, monkeypatch) -> None:
    rows = run_pairs(tmp_path, monkeypatch, good_pair() * 2, "3", probe_seconds=2.0)
    assert rows[0]["gap"] == 3.0 and rows[0]["idle_s"] == pytest.approx(4.7)  # 2.7 s wait + the 2 s probe


def test_gpu_state_reads_the_serving_gpu_among_several(monkeypatch) -> None:
    calls: list[list[str]] = []

    def two_gpus(command, **_kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="0, P0, 2100, 410.5\n1, P8, 180, 20.25\n", stderr="")

    monkeypatch.setattr(idle_gap_ttft.subprocess, "run", two_gpus)
    assert idle_gap_ttft.gpu_state("1") == {"pstate": "P8", "sm_mhz": 180.0, "watts": 20.25}
    assert idle_gap_ttft.gpu_state() == {"pstate": "P0", "sm_mhz": 2100.0, "watts": 410.5}
    assert calls[0][calls[0].index("-i") + 1] == "1"
