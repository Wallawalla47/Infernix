#!/usr/bin/env python3
"""TTFT of a short continuing turn after an idle gap (candidates NN-09: the 2026-10-26 sizing found 6-9 ms of
excess at 12-60 s gaps, so the GPU keep-warm was not built into the Engine).

Against a running `infernix-serve` (prefix cache on, one request at a time), each pair is
  request 1   a long document (about --doc-tokens tokens) as the first user turn; prefilled and cached
  <gap>       the client sleeps --gaps seconds (the server and the GPU are idle)
  request 2   the same document, a short assistant turn and a new question of about --question-tokens
              tokens: the document is a cache hit, so the request prefills only the question
and the time from sending request 2 to its first streamed token is the measurement. A GPU that has
dropped to a low-power clock state pays the climb back inside it. Gaps are shuffled within every repeat.
Inside a gap longer than 0.5 s the client reads the serving GPU's (--gpu) performance state and SM clock from
nvidia-smi (state_phase "before_request2"); a shorter gap is waited out without a probe, and its reading is taken
right after request 2 so the probe never delays it (state_phase "after_request2", not the state request 2 found, and
not counted as a P-state in the summary). Every row records the measured idle time (idle_s) and its experiment
(model, sizes, corpus); a non-empty --out is refused unless --append adds to the same experiment, and the summary
never pools rows of different experiments. The run exits 1 when a requested gap has no accepted pair. A pair counts only if both streams finished with output and request 2 reused at least half of request 1's
prompt tokens (the usage chunk's cached_tokens); any other pair is written with ttft2 null and a "rejected" reason.

  idle_gap_ttft.py run --url http://127.0.0.1:8095 [--model NAME] --corpus docs.txt --out arm.jsonl
                       [--gaps 0,3,12,30,60] [--repeats 6] [--doc-tokens 20000] [--question-tokens 200] [--gpu 0]
  idle_gap_ttft.py summary arm_a.jsonl [arm_b.jsonl ...]    per gap: n, median and p90 TTFT, P-state counts
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.streaming_http.sse import SseDecoder  # noqa: E402

CHARS_PER_TOKEN = 3.6  # English prose and markdown; the server's own counts are in its request log
OVERSHOOT_S = 1.0  # a measured idle time this far past its gap (a slow device probe) is summarized apart
MIN_CACHED_FRACTION = 0.5  # of the seed's prompt tokens the continuation must reuse to count as a warm-prefix sample


@dataclass
class StreamResult:
    first: float | None  # seconds to the first streamed token (None: the stream produced no output)
    total: float
    done: bool  # the stream ended with its [DONE] frame
    prompt_tokens: int | None  # from the final usage chunk, None when the server sent none
    cached_tokens: int | None
    finish_reason: str | None  # the choice's finish reason ("length" for the intended one-token reply), None if none came
    error: str | None  # the message of an error event in the stream, None when there was none


def post_stream(url: str, body: dict, timeout: float = 900.0) -> StreamResult:
    """Seconds to the first streamed token and to the end of the response, whether the stream finished, and the
    prompt and cached prompt tokens of its usage chunk."""
    request = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    first = None
    done = False
    prompt_tokens = cached_tokens = None
    finish_reason = error = None
    decoder = SseDecoder()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        # Frames are complete only at their blank line: a [DONE] line without it is a truncated stream.
        while not done:
            data = response.read1(65536)
            now = time.perf_counter()
            events = decoder.feed(data, 0) if data else decoder.finish(0)
            for event in events:
                if event.data.strip() == "[DONE]":
                    done = True
                    break
                chunk = json.loads(event.data)
                if isinstance(chunk.get("error"), (dict, str)):
                    # A failure after the stream started is one error event (docs/serving.md): not a reply.
                    detail = chunk["error"]
                    error = str(detail.get("message", detail) if isinstance(detail, dict) else detail)
                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    prompt_tokens = usage.get("prompt_tokens")
                    cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                for choice in chunk.get("choices", ()):
                    delta = choice.get("delta") or {}
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
                    if first is None and (delta.get("content") or delta.get("reasoning_content")
                                          or delta.get("tool_calls")):
                        first = now - start
            if not data:
                break
    return StreamResult(first, time.perf_counter() - start, done, prompt_tokens, cached_tokens, finish_reason, error)


def gpu_state(gpu: str = "0") -> dict:
    """P-state, SM clock and power of the serving GPU (an nvidia-smi index). A listing of several GPUs is read by its
    index column, so another device's row is never taken for the serving one."""
    try:
        text = subprocess.run(
            ["nvidia-smi", "-i", str(gpu), "--query-gpu=index,pstate,clocks.sm,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
        rows = [[cell.strip() for cell in row] for row in csv.reader(text.splitlines()) if row]
        row = next((r for r in rows if r[0] == str(gpu)), rows[0] if len(rows) == 1 else None)
        if row is None:
            return {}
        return {"pstate": row[1], "sm_mhz": float(row[2]), "watts": float(row[3])}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {}


def wait_healthy(url: str, seconds: float) -> None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url + "/health", timeout=5) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(3)
    raise SystemExit("the server did not become healthy")


def run(args: argparse.Namespace) -> int:
    rng = random.Random(args.seed)
    # One read: the prompts, the size and the digest are of the same bytes, whatever replaces the file while the server
    # starts. Decoded as a text file is (any line ending is a newline).
    corpus = Path(args.corpus).read_bytes()
    text = io.TextIOWrapper(io.BytesIO(corpus), encoding="utf-8", errors="replace").read()
    doc_chars, question_chars = int(args.doc_tokens * CHARS_PER_TOKEN), int(args.question_tokens * CHARS_PER_TOKEN)
    if len(text) < doc_chars + question_chars:
        raise SystemExit("the corpus is shorter than one pair")
    gaps = [float(g) for g in args.gaps.split(",")]
    wait_healthy(args.url, args.startup_seconds)
    model = args.model
    if not model:
        with urllib.request.urlopen(args.url + "/v1/models", timeout=30) as response:
            model = json.loads(response.read())["data"][0]["id"]

    def window(chars: int) -> str:
        begin = rng.randrange(0, len(text) - chars)
        return text[begin : begin + chars]

    def body(messages: list[dict]) -> dict:
        return {
            "model": model, "messages": messages, "max_tokens": 1, "stream": True, "temperature": 0,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False},
        }

    def rejection(seed: StreamResult, follow: StreamResult) -> str | None:
        """Why a pair is not a warm-prefix measurement (None: it is one)."""
        for name, stream in (("seed request", seed), ("continuation", follow)):
            if stream.error is not None:
                return f"{name} got an error event: {stream.error}"
            if not stream.done or stream.first is None:
                return f"{name} did not finish with output"
            if stream.finish_reason not in ("length", "stop"):
                return f"{name} ended with finish_reason {stream.finish_reason!r}, not the intended completion"
        if not seed.prompt_tokens or follow.cached_tokens is None:
            return "no usage reported: prefix reuse unconfirmed"
        if follow.cached_tokens < MIN_CACHED_FRACTION * seed.prompt_tokens:
            return f"no prefix hit: {follow.cached_tokens} of the seed's {seed.prompt_tokens} tokens cached"
        return None

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # What a row measured: rows of different workloads must never be pooled into one baseline.
    experiment = {"model": model, "doc_tokens": args.doc_tokens, "question_tokens": args.question_tokens,
                  "corpus": Path(args.corpus).name, "corpus_bytes": len(corpus),
                  # The bytes themselves: a rewritten corpus of the same name and size is another workload.
                  "corpus_sha256": hashlib.sha256(corpus).hexdigest()}
    if out.exists() and out.stat().st_size > 0:
        if not args.append:
            raise SystemExit(f"{out} already has rows: write a new file, or pass --append to add to it")
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip() and json.loads(line).get("experiment") != experiment:
                raise SystemExit(f"{out} holds rows of another experiment than {experiment}: "
                                 "--append only adds to the same workload")
    accepted: dict[float, int] = {gap: 0 for gap in gaps}
    with out.open("a", encoding="utf-8") as sink:
        # One discarded pair first: the first request after a server start is slow.
        for repeat in range(-1, args.repeats):
            order = gaps[:]
            rng.shuffle(order)
            for gap in order:
                document = window(doc_chars)
                question = "Answer in one word: " + window(question_chars)
                seed = post_stream(args.url, body([{"role": "user", "content": document}]))
                idle_start = time.perf_counter()
                state: dict = {}
                state_phase, state_at = None, None
                if gap > 0.5:
                    # The probe runs inside the gap; the wait ends at the gap, or when the probe does if it ran over.
                    time.sleep(gap - 0.3)
                    state = gpu_state(args.gpu)
                    if state:
                        state_phase, state_at = "before_request2", time.perf_counter() - idle_start
                    time.sleep(max(0.0, gap - (time.perf_counter() - idle_start)))
                elif gap > 0:
                    time.sleep(gap)  # too short for a probe inside it, but still an idle gap
                idle_s = time.perf_counter() - idle_start
                follow = post_stream(args.url, body([
                    {"role": "user", "content": document},
                    {"role": "assistant", "content": "Understood."},
                    {"role": "user", "content": question},
                ]))
                if not state:
                    # A (near) zero gap is not delayed by the probe, so it is read right after request 2. That
                    # reading is the device after the request (which can itself wake it), and the row says so.
                    state = gpu_state(args.gpu)
                    if state:
                        state_phase, state_at = "after_request2", None
                if repeat >= 0:
                    why = rejection(seed, follow)
                    row = {"experiment": experiment, "repeat": repeat, "gap": gap, "idle_s": round(idle_s, 3),
                           "ttft1": seed.first, "ttft2": follow.first if why is None else None,
                           "total2": follow.total, "prompt_tokens": seed.prompt_tokens,
                           "cached_tokens": follow.cached_tokens, **state}
                    if state_phase is not None:
                        row["state_phase"] = state_phase
                        if state_at is not None:
                            row["state_idle_s"] = round(state_at, 3)
                    if why is not None:
                        row["rejected"] = why
                    else:
                        accepted[gap] += 1
                    sink.write(json.dumps(row) + "\n")
                    sink.flush()
    empty = sorted(gap for gap, count in accepted.items() if count == 0)
    if empty:
        print("idle_gap_ttft: no accepted pair at gap(s) " + ", ".join(f"{g:g}" for g in empty)
              + " s (every pair was rejected; the rows are kept with their reasons)", file=sys.stderr)
        return 1
    return 0


def p90(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(0.9 * (len(ordered) - 1))))]


def summary(paths: list[str]) -> int:
    """Per file and gap: the TTFT of request 2 and its excess over the gap-0 median (no idle time). A file without a
    measured gap-0 pair has no baseline: its excess is not printed and the summary exits 1, since measuring it against
    the smallest gap that did run would hide that gap's own excess."""
    print(f"{'file':32} {'gap s':>6} {'n':>3} {'median ms':>10} {'p90 ms':>8} {'excess ms':>10}  P-states before request 2")
    status = 0
    for path in paths:
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            print(f"{Path(path).name[:32]:32} no rows: nothing measured, no baseline")
            status = 1
            continue
        # Rows of different workloads are never pooled: each experiment has its own baseline.
        experiments: dict[str, list[dict]] = {}
        for row in rows:
            experiments.setdefault(json.dumps(row.get("experiment"), sort_keys=True), []).append(row)
        for experiment, members in experiments.items():
            if len(experiments) > 1:
                print(f"{Path(path).name[:32]:32} experiment {experiment}")
            # A gap the probe made run over its configured length is a longer gap than its name says: such rows are
            # summarized apart (marked "+"), with the idle time actually measured, and never pooled with the nominal gap.
            by_gap: dict[tuple[float, bool], list[dict]] = {}
            for row in members:
                if row.get("ttft2") is not None:
                    over = row.get("idle_s", row["gap"]) > row["gap"] + OVERSHOOT_S
                    by_gap.setdefault((row["gap"], over), []).append(row)
            base = statistics.median([r["ttft2"] for r in by_gap[(0, False)]]) if (0, False) in by_gap else None
            if base is None:
                print(f"{Path(path).name[:32]:32} no measured gap-0 pair: no baseline for the excess")
                status = 1
            for gap, over in sorted(by_gap):
                ttfts = [r["ttft2"] for r in by_gap[(gap, over)]]
                # Only a reading taken inside the gap, before request 2, is the state request 2 found.
                states = Counter(r.get("pstate", "?") if r.get("state_phase") == "before_request2" else "?"
                                 for r in by_gap[(gap, over)])
                median = statistics.median(ttfts)
                idle = statistics.median([r.get("idle_s", gap) for r in by_gap[(gap, over)]])
                excess = f"{1000 * (median - base):>10.1f}" if base is not None else f"{'-':>10}"
                label = f"{gap:g}+" if over else f"{gap:g}"
                print(f"{Path(path).name[:32]:32} {label:>6} {len(ttfts):>3} {1000 * median:>10.1f} "
                      f"{1000 * p90(ttfts):>8.1f} {excess}  {dict(states)}  idle {idle:.1f} s")
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    runner = sub.add_parser("run")
    runner.add_argument("--url", required=True)
    runner.add_argument("--model", default="", help="the served alias (default: the server's first model)")
    runner.add_argument("--corpus", required=True)
    runner.add_argument("--out", required=True)
    runner.add_argument("--gaps", default="0,3,12,30,60")
    runner.add_argument("--repeats", type=int, default=6)
    runner.add_argument("--doc-tokens", type=int, default=20000)
    runner.add_argument("--question-tokens", type=int, default=200)
    runner.add_argument("--gpu", default="0", help="the serving GPU's nvidia-smi index (default 0)")
    runner.add_argument("--append", action="store_true",
                        help="add to an existing --out of the same experiment (model, document and question sizes, "
                             "corpus); by default a non-empty --out is refused")
    runner.add_argument("--seed", type=int, default=20261026)
    runner.add_argument("--startup-seconds", type=float, default=600.0)
    reporter = sub.add_parser("summary")
    reporter.add_argument("files", nargs="+")
    args = parser.parse_args()
    return run(args) if args.command == "run" else summary(args.files)


if __name__ == "__main__":
    sys.exit(main())
