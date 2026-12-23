"""tools/bench/idle_gap_ttft.py: sample validity, idle-time accounting and GPU-state parsing (RX-243..245).

No server, no GPU: post_stream/gpu_state/sleep are replaced and the clock is fake."""

from __future__ import annotations

import hashlib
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


def stream(first: float | None, *, done: bool = True, prompt: int | None = 20000, cached: int | None = 0,
           finish: str | None = "length", error: str | None = None):
    return idle_gap_ttft.StreamResult(first=first, total=1.0, done=done, prompt_tokens=prompt, cached_tokens=cached,
                                      finish_reason=finish, error=error)


def run_pairs(tmp_path: Path, monkeypatch, replies: list, gaps: str, probe_seconds: float = 0.0,
              code: int = 0, corpus_text: str = "word " * 20000, **extra) -> list[dict]:
    clock = FakeClock()
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(corpus_text, encoding="utf-8")
    out = tmp_path / "arm.jsonl"
    replies = list(replies)
    monkeypatch.setattr(idle_gap_ttft, "time", clock)
    monkeypatch.setattr(idle_gap_ttft, "wait_healthy", lambda *_: None)
    monkeypatch.setattr(idle_gap_ttft, "post_stream", lambda *_a, **_k: replies.pop(0))

    def probe(gpu: str = "0") -> dict:
        clock.sleep(probe_seconds)
        return {"pstate": "P0", "sm_mhz": 2000.0, "watts": 50.0}

    monkeypatch.setattr(idle_gap_ttft, "gpu_state", probe)
    options = dict(seed=1, corpus=str(corpus), doc_tokens=100, question_tokens=10, gaps=gaps, url="http://x",
                   model="m", out=str(out), repeats=1, startup_seconds=1.0, gpu="0", append=False)
    args = Namespace(**{**options, **extra})
    assert idle_gap_ttft.run(args) == code
    return [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]


def good_pair() -> list:
    return [stream(0.5, prompt=1000, cached=0), stream(0.05, prompt=1100, cached=900)]


def test_a_seed_that_produced_no_output_is_not_a_measured_sample(tmp_path, monkeypatch) -> None:
    replies = [stream(None, done=False), stream(0.05, cached=0)] * 2  # the discarded pair, then the measured one
    rows = run_pairs(tmp_path, monkeypatch, replies, "0", code=1)
    assert len(rows) == 1 and rows[0]["ttft2"] is None and "seed" in rows[0]["rejected"]
    out = tmp_path / "arm.jsonl"
    assert idle_gap_ttft.summary([str(out)]) == 1  # no measured gap-0 pair: no baseline


def test_a_continuation_without_a_prefix_hit_is_not_a_warm_sample(tmp_path, monkeypatch) -> None:
    replies = [stream(0.5, prompt=1000), stream(0.05, prompt=1100, cached=0)] * 2
    rows = run_pairs(tmp_path, monkeypatch, replies, "0", code=1)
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


def test_a_short_positive_gap_is_waited_out_but_not_probed(tmp_path, monkeypatch) -> None:
    """RX-535: 0.25 s used to be logged as a 0.25 s gap with zero idle time."""
    rows = run_pairs(tmp_path, monkeypatch, good_pair() * 2, "0.25", probe_seconds=2.0)
    assert rows[0]["gap"] == 0.25 and rows[0]["idle_s"] == pytest.approx(0.25)
    assert rows[0]["state_phase"] == "after_request2"  # not the state request 2 found


def test_the_state_before_request_2_is_labelled_and_a_post_request_reading_is_not_counted(
        tmp_path, monkeypatch, capsys) -> None:
    """DR-433."""
    rows = run_pairs(tmp_path, monkeypatch, good_pair() * 2, "3")
    assert rows[0]["state_phase"] == "before_request2" and rows[0]["state_idle_s"] == pytest.approx(2.7)
    (tmp_path / "again").mkdir()
    run_pairs(tmp_path / "again", monkeypatch, good_pair() * 2, "0")
    assert idle_gap_ttft.summary([str(tmp_path / "arm.jsonl"), str(tmp_path / "again" / "arm.jsonl")]) == 1  # the gap-3 file has no baseline
    lines = capsys.readouterr().out.splitlines()
    assert any(line.split()[1:2] == ["3"] and "{'P0': 1}" in line for line in lines)
    assert any(line.split()[1:2] == ["0"] and "{'?': 1}" in line for line in lines)


def test_a_run_where_every_pair_was_rejected_fails_but_keeps_the_rows(tmp_path, monkeypatch, capsys) -> None:
    """DR-906 (the rejected-pair rows are asserted by the two tests above, which now expect exit 1)."""
    rows = run_pairs(tmp_path, monkeypatch, [stream(0.5, prompt=1000), stream(0.05, cached=None)] * 2, "0", code=1)
    assert rows and all(row["ttft2"] is None for row in rows)
    assert "no accepted pair at gap(s) 0 s" in capsys.readouterr().err


def test_reruns_do_not_pool_unrelated_workloads(tmp_path, monkeypatch, capsys) -> None:
    """DR-432."""
    run_pairs(tmp_path, monkeypatch, good_pair() * 2, "0")
    with pytest.raises(SystemExit, match="already has rows"):
        run_pairs(tmp_path, monkeypatch, good_pair() * 2, "0")
    with pytest.raises(SystemExit, match="another experiment"):
        run_pairs(tmp_path, monkeypatch, good_pair() * 2, "0", append=True, doc_tokens=200)
    rows = run_pairs(tmp_path, monkeypatch, good_pair() * 2, "0", append=True)
    assert len(rows) == 2
    # Rows of two experiments in one file are summarized apart, each with its own baseline.
    other = dict(rows[0], experiment=dict(rows[0]["experiment"], doc_tokens=5), ttft2=0.9)
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_text("\n".join(json.dumps(r) for r in [rows[0], other]) + "\n", encoding="utf-8")
    capsys.readouterr()
    assert idle_gap_ttft.summary([str(mixed)]) == 0
    printed = capsys.readouterr().out
    assert printed.count("experiment {") == 2 and "50.0" in printed and "900.0" in printed


class FakeSse:
    """urlopen's response: the stream's bytes, delivered one read1 at a time."""

    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = list(chunks)

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> None:
        return None

    def read1(self, _size: int) -> bytes:
        return self.chunks.pop(0) if self.chunks else b""


def test_done_counts_only_after_its_frame_is_terminated(monkeypatch) -> None:
    """RX-536: a newline-terminated [DONE] line without the closing blank line is a truncated stream."""
    content = b'data: {"choices": [{"delta": {"content": "x"}}]}\n\n'
    usage = b'data: {"choices": [], "usage": {"prompt_tokens": 9, "prompt_tokens_details": {"cached_tokens": 4}}}\n\n'

    def read(tail: bytes) -> idle_gap_ttft.StreamResult:
        monkeypatch.setattr(idle_gap_ttft.urllib.request, "urlopen", lambda *_a, **_k: FakeSse(
            [content, usage + tail]))
        return idle_gap_ttft.post_stream("http://x", {})

    assert read(b"data: [DONE]\n").done is False
    complete = read(b"data: [DONE]\n\n")
    assert complete.done is True and complete.first is not None
    assert (complete.prompt_tokens, complete.cached_tokens) == (9, 4)


def test_an_empty_log_is_not_a_successful_summary(tmp_path, capsys) -> None:
    """RX-766."""
    for text in ("", "  \n\n"):
        empty = tmp_path / "empty.jsonl"
        empty.write_text(text, encoding="utf-8")
        assert idle_gap_ttft.summary([str(empty)]) == 1
    assert "no rows" in capsys.readouterr().out


def test_a_rewritten_corpus_of_the_same_size_is_another_experiment(tmp_path, monkeypatch) -> None:
    """RX-767: same name, same size, other bytes."""
    run_pairs(tmp_path, monkeypatch, good_pair() * 2, "0")
    with pytest.raises(SystemExit, match="another experiment"):
        run_pairs(tmp_path, monkeypatch, good_pair() * 2, "0", append=True, corpus_text="pord " * 20000)


def test_a_corpus_replaced_while_the_server_starts_does_not_name_the_old_prompts(tmp_path, monkeypatch) -> None:
    """RX-1431: the prompts were read before the health wait and the fingerprint after it, so rows of the old corpus
    carried the new one's and pooled with its measurements."""
    first, second = "word " * 20000, "pord " * 20000
    run_pairs(tmp_path, monkeypatch, good_pair() * 2, "0", corpus_text=second)  # the new corpus's own rows
    sent = []

    def restart(*_):
        (tmp_path / "corpus.txt").write_text(second, encoding="utf-8")

    def post(_url, body):
        sent.append(body["messages"][0]["content"])
        return good_pair()[len(sent) % 2 - 1]

    monkeypatch.setattr(idle_gap_ttft, "wait_healthy", restart)
    monkeypatch.setattr(idle_gap_ttft, "post_stream", post)
    (tmp_path / "corpus.txt").write_text(first, encoding="utf-8")
    args = Namespace(seed=1, corpus=str(tmp_path / "corpus.txt"), doc_tokens=100, question_tokens=10, gaps="0",
                     url="http://x", model="m", out=str(tmp_path / "arm.jsonl"), repeats=1, startup_seconds=1.0, gpu="0",
                     append=True)
    with pytest.raises(SystemExit, match="another experiment"):
        idle_gap_ttft.run(args)
    # Into a file of their own the rows name the corpus their prompts came from.
    (tmp_path / "corpus.txt").write_text(first, encoding="utf-8")
    args.out = str(tmp_path / "own.jsonl")
    assert idle_gap_ttft.run(args) == 0
    row = json.loads((tmp_path / "own.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["experiment"]["corpus_sha256"] == hashlib.sha256(first.encode()).hexdigest()
    assert sent and all("word" in prompt and "pord" not in prompt for prompt in sent)


def test_a_gap_the_probe_stretched_is_summarized_apart(tmp_path, monkeypatch, capsys) -> None:
    """RX-807: a 3 s gap whose probe took 2 s measured 4.7 s of idle time."""
    run_pairs(tmp_path, monkeypatch, good_pair() * 2, "3", probe_seconds=2.0)
    capsys.readouterr()
    idle_gap_ttft.summary([str(tmp_path / "arm.jsonl")])
    printed = capsys.readouterr().out
    assert any(line.split()[1:2] == ["3+"] and "idle 4.7 s" in line for line in printed.splitlines())


def test_an_error_event_or_a_failed_finish_is_not_a_completed_sample(tmp_path, monkeypatch) -> None:
    """RX-808: a [DONE] and usage are not enough; the choice must have ended as intended."""
    bad_follows = (stream(0.05, cached=900, finish="content_filter"), stream(0.05, cached=900, finish=None),
                   stream(0.05, cached=900, error="engine failed"))
    for index, bad in enumerate(bad_follows):
        folder = tmp_path / f"case{index}"
        folder.mkdir()
        rows = run_pairs(folder, monkeypatch, [stream(0.5, prompt=1000), bad] * 2, "0", code=1)
        assert rows[0]["ttft2"] is None and "continuation" in rows[0]["rejected"]


def test_error_and_finish_are_read_from_the_stream(monkeypatch) -> None:
    content = b'data: {"choices": [{"delta": {"content": "x"}}]}\n\n'
    finish = b'data: {"choices": [{"delta": {}, "finish_reason": "length"}]}\n\n'
    failure = b'data: {"error": {"message": "boom"}}\n\n'
    monkeypatch.setattr(idle_gap_ttft.urllib.request, "urlopen",
                        lambda *_a, **_k: FakeSse([content, finish + b"data: [DONE]\n\n"]))
    ok = idle_gap_ttft.post_stream("http://x", {})
    assert ok.finish_reason == "length" and ok.error is None
    monkeypatch.setattr(idle_gap_ttft.urllib.request, "urlopen",
                        lambda *_a, **_k: FakeSse([content, failure + b"data: [DONE]\n\n"]))
    failed = idle_gap_ttft.post_stream("http://x", {})
    assert failed.error == "boom" and failed.finish_reason is None


def test_gpu_state_reads_the_serving_gpu_among_several(monkeypatch) -> None:
    calls: list[list[str]] = []

    def two_gpus(command, **_kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="0, P0, 2100, 410.5\n1, P8, 180, 20.25\n", stderr="")

    monkeypatch.setattr(idle_gap_ttft.subprocess, "run", two_gpus)
    assert idle_gap_ttft.gpu_state("1") == {"pstate": "P8", "sm_mhz": 180.0, "watts": 20.25}
    assert idle_gap_ttft.gpu_state() == {"pstate": "P0", "sm_mhz": 2100.0, "watts": 410.5}
    assert calls[0][calls[0].index("-i") + 1] == "1"
