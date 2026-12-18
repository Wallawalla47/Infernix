"""Measure paired greedy Mistral 5 Nano drafting through a local single-lane server.

Run with python -m tools.bench.mistral5_drafting --artifact ... --serve ... --out ...
A fresh process for each depth. The first pass fills the expert cache,
then the same requests repeat without prefix reuse. No staging of weights.
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
from pathlib import Path
import time

from tools.bench.run_serve_ttft_campaign import HOST, PORT, REPO_ROOT, RunningServe, _server_command


def prompts():
    root = REPO_ROOT / "eval/corpora/decode-4m"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for stream in manifest["streams"]:
        with (root / stream["path"]).open(encoding="utf-8") as f:
            text = f.read(8192)
        for offset in (0, 4096):
            excerpt = text[offset:offset + 320]
            if len(excerpt) != 320:
                raise ValueError("short excerpt")
            yield f"{stream['id']}-{offset}", (
                "Continue this excerpt in its original language and style for at least 150 words. "
                "Write only the continuation.\n\n" + excerpt
            )


def generate(model, prompt):
    payload = json.dumps({"model": model, "temperature": 0, "max_tokens": 128, "reasoning_effort": "low",
                          "messages": [{"role": "user", "content": prompt}]}).encode()
    client = http.client.HTTPConnection(HOST, PORT, timeout=50)
    start = time.perf_counter()
    try:
        client.request("POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
        response = client.getresponse()
        body = json.loads(response.read())
        elapsed = time.perf_counter() - start
        if response.status != 200:
            raise RuntimeError(body)
        return body["timings"], elapsed
    finally:
        client.close()


def measure(serve, artifact, folder, depth):
    prefix = folder / f"k{depth}"
    log = prefix.with_suffix(".jsonl")
    options = ["--max-context", "1024", "--kv-capacity", "auto", "--max-concurrency", "1",
               "--kv-dtype", "int8", "--weights", "default", "--no-prefix-reuse", "--greedy",
               "--default-thinking-budget", "5", "--prefill-chunk", "512"]
    options += ["--spec", "mtp", "--draft-tokens", str(depth)] if depth else ["--spec", "off"]
    command = _server_command(serve, artifact, log, options, [])
    rows = []
    with RunningServe(command, prefix.with_suffix(".log"), 90):
        for phase in ("first", "repeat"):
            for name, prompt in prompts():
                timings, elapsed = generate(artifact.stem, prompt)
                rows.append(dict(phase=phase, name=name, timings=timings, wall=elapsed))
    with log.open(encoding="utf-8") as f:
        records = [r for r in map(json.loads, f) if "result" in r]
    for row, record in zip(rows, records, strict=True):
        t, result, spec = row["timings"], record["result"], record["speculative"]
        ids = result["generated_token_ids"]
        if (t["cache_n"] or len(ids) != t["predicted_n"] or len(ids) < 2 or
                t["prompt_n"] != result["prompt_tokens"] or
                not all(math.isfinite(t[k]) and t[k] > 0 for k in ("prompt_ms", "predicted_ms"))):
            raise ValueError(f"invalid timing or prefix reuse at {row['name']}")
        row.update(ids=ids, finish=result["finish_reason"], accepted=spec["accepted_tokens"],
                   drafted=spec["drafted_tokens"])
    if bool(depth) != any(r["drafted"] for r in rows):
        raise ValueError("unexpected drafting activity")
    prefix.with_suffix(".json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def compare(plain, rows):
    groups = {}
    for baseline, row in zip(plain, rows, strict=True):
        if (row["name"] != baseline["name"] or row["phase"] != baseline["phase"] or
                row["ids"] != baseline["ids"] or row["finish"] != baseline["finish"] or
                row["timings"]["prompt_n"] != baseline["timings"]["prompt_n"]):
            raise ValueError(f"unpaired or divergent request {row['phase']} {row['name']}")
        groups.setdefault(row["phase"], []).append((baseline, row))
    for phase, pairs in groups.items():
        samples = [r for _, r in pairs]
        tokens = sum(len(r["ids"]) - 1 for r in samples)
        ratios = [b["timings"]["predicted_ms"] / r["timings"]["predicted_ms"] for b, r in pairs]
        yield dict(phase=phase, requests=len(samples), intervals=tokens,
                   decode_tps=tokens * 1000 / sum(r["timings"]["predicted_ms"] for r in samples),
                   prompt_ms=sum(r["timings"]["prompt_ms"] for r in samples) / len(samples),
                   wall=sum(r["wall"] for r in samples),
                   faster=sum(x > 1 for x in ratios), minimum_ratio=min(ratios), maximum_ratio=max(ratios),
                   accepted=sum(r["accepted"] for r in samples), drafted=sum(r["drafted"] for r in samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("artifact", "serve", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    folder = args.out.resolve()
    folder.mkdir(parents=True)
    plain = None
    for depth in range(4):
        rows = measure(args.serve.resolve(strict=True), args.artifact.resolve(strict=True), folder, depth)
        if not depth:
            plain = rows
        for result in compare(plain, rows):
            print(f"K{depth}", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
