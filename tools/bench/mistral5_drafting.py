"""Measure paired Mistral 5 Nano drafting through a local single-lane server.

Run with python -m tools.bench.mistral5_drafting --artifact ... --serve ... --out ...
A fresh process for each depth. The first pass fills the expert cache,
then the same requests repeat without prefix reuse. No staging of weights.
--compare-graphs pairs each depth with eager execution, alternating run order.
--compare-seed pairs cold and calibrated starts with graphs. Each seeded
start gets a new sidecar path, so no earlier request can train its seed.
--compare-layout pairs full and exclusive expert RAM with fresh calibrated starts.
--seeded uses a fresh calibrated start at every depth.
--weights selects one weight set for all pairs. Omit for the engine's selection.
--spec-min-p uses the same confidence cut at every positive depth.
--compare-heads pairs the full and indexed heads on the same artifact.
--compare-screens pairs indexed proposals with and without the 2-bit screen.
--sampled-abba K compares ordinary and sampled screened drafts at fixed depth K using sampled targets.
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
from pathlib import Path
import time

from tools import gpu_session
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


def generate(model, prompt, sampled):
    draw = {"seed": 9017} if sampled else {"temperature": 0, "seed": 9017}
    payload = json.dumps({"model": model, **draw, "max_tokens": 128, "reasoning_effort": "low",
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


def runtime_profile(start):
    # Bind execution choices, excluding per-artifact signatures and generated paths.
    engine = start["engine"]
    artifact = start["artifact"]
    return dict(environment=start["environment"],
                engine={k: engine[k] for k in (
                    "device", "max_context", "kv_cache", "prefill_chunk", "max_concurrency", "cuda_graph",
                    "fast_paths", "speculative_backend", "speculative_draft_window", "spec_min_p", "proposal_head",
                    "ngram_draft_window", "draft_tree_nodes", "draft_tree_paths", "expert_tail_skip", "logits_dtype")},
                paths={k: artifact[k] for k in ("temporary_switches", "fast_paths", "fast_path_configuration")},
                defaults=start["sampling_defaults"])


def measure(serve, artifact, folder, depth, *, eager=False, seeded=False, sampled=False, layout=None,
            weights=None, spec_min_p=None, head=None, trace=None, sampled_drafts=False, receipt=None):
    arm = f"{layout}-" if layout else "seed-" if seeded else "eager-" if eager else ""
    if head:
        arm = head + "-" + arm
    prefix = folder / f"{arm}k{depth}"
    log = prefix.with_suffix(".jsonl")
    state = prefix.with_suffix(".expert-state")
    if seeded and state.exists():
        raise ValueError("calibrated run needs a fresh sidecar path")
    options = ["--max-context", "1024", "--kv-capacity", "auto", "--max-concurrency", "1",
               "--kv-dtype", "int8", "--no-prefix-reuse",
               "--default-thinking-budget", "5", "--prefill-chunk", "512",
               "--expert-state", str(state) if seeded else "off"]
    if weights:
        options.extend(["--weights", weights])
    if depth and spec_min_p is not None:
        options.extend(["--spec-min-p", str(spec_min_p)])
    if layout:
        options.extend(["--expert-ram-layout", layout])
    if trace is not None:
        options.extend(["--route-trace", str(trace)])
    elif not sampled:
        options.append("--greedy")
    if eager:
        options.append("--no-cuda-graph")
    if sampled_drafts:
        options.extend(["--fast-path", "sampled-mtp-drafts"])
    options += ["--spec", "mtp", "--draft-tokens", str(depth)] if depth else ["--spec", "off"]
    if head and depth:
        options.append("--no-lm-head-draft" if head == "full" else "--lm-head-draft")
        if head == "indexed":
            options.append("--no-head-screens")
    command = _server_command(serve, artifact, log, options, [])
    rows = []
    server_log = prefix.with_suffix(".log")
    started = time.perf_counter()
    with RunningServe(command, server_log, 90) as owned:
        ready = time.perf_counter() - started
        workloads = list(prompts())
        phases = (("first", sampled), ("repeat", sampled))
        if trace is not None:
            phases = (("greedy", False), ("sampled", True))
            workloads.extend([
                ("chat-plan", "I have carrots, a lemon and red lentils. Give me a simple dinner plan for two."),
                ("chat-explain", "Explain to a ten-year-old why the moon does not fall straight to Earth."),
            ])
        for phase, draw in phases:
            for name, prompt in workloads:
                timings, elapsed = generate(artifact.stem, prompt, draw)
                rows.append(dict(phase=phase, name=name, timings=timings, wall=elapsed, ready=ready,
                                 weights=weights or "auto", spec_min_p=spec_min_p if depth else None, head=head))
    if not owned.shutdown["clean"]:
        raise ValueError(f"unqualified server shutdown: {owned.shutdown}")
    observed = server_log.read_text(encoding="utf-8", errors="replace")
    if sampled_drafts != ("sampled-mtp-drafts candidate" in observed):
        raise ValueError("unexpected sampled MTP selection")
    if head and depth:
        tag = {"full": "full", "indexed": "indexed Q4", "screened": "screened indexed Q4"}[head]
        if f"drafts, {tag} head" not in observed:
            raise ValueError("requested draft head missing from startup log")
    if layout and (layout == "exclusive") != ("Mistral 5 SSD expert tier" in observed):
        raise ValueError("layout comparison requires a full pinned control and an exclusive tier")
    if seeded != ("routed experts from the calibrated order" in observed):
        raise ValueError("unexpected expert startup policy")
    with log.open(encoding="utf-8") as f:
        events = list(map(json.loads, f))
    records = [r for r in events if "result" in r]
    if receipt is not None:
        start, = [r for r in events if r["event"] == "server_start"]
        if any(r["server_instance_id"] != start["server_instance_id"] for r in records):
            raise ValueError("unmatched server instance")
        receipt.update(runtime_profile(start), workload=[])

    for row, record in zip(rows, records, strict=True):
        t, result, spec = row["timings"], record["result"], record["speculative"]
        if receipt is not None:
            digest = result["prompt_ids_sha256"]
            if len(bytes.fromhex(digest)) != 32:
                raise ValueError("missing prompt ID digest")
            receipt["workload"].append(dict(name=row["name"], phase=row["phase"], prompt_ids_sha256=digest,
                                            sampling=record["request"]["sampling"], max_tokens=128))
        if depth and (spec["backend"] != "mtp" or spec["draft_window"] != depth):
            raise ValueError("requested MTP configuration was not active")
        ids = result["generated_token_ids"]
        if (t["cache_n"] or len(ids) != t["predicted_n"] or len(ids) < 2 or
                t["prompt_n"] != result["prompt_tokens"] or
                not all(math.isfinite(t[k]) and t[k] > 0 for k in ("prompt_ms", "predicted_ms"))):
            raise ValueError(f"invalid timing or prefix reuse at {row['name']}")
        times = record["timings_seconds"]
        if trace is not None:
            row["verification"] = {key: spec[key] for key in (
                "rounds", "accepted_per_position", "rounds_by_draft_length", "ngram_rounds", "tree_rounds")}
        if not all(math.isfinite(times[k]) and times[k] > 0 for k in ("prefill", "ttft")):
            raise ValueError("invalid server prefill or first-token duration")
        row.update(ids=ids, finish=result["finish_reason"], accepted=spec["accepted_tokens"],
                   drafted=spec["drafted_tokens"], prefill=times["prefill"], ttft=times["ttft"])
    if (not depth or not spec_min_p) and bool(depth) != any(r["drafted"] for r in rows):
        raise ValueError("unexpected drafting activity")
    prefix.with_suffix(".json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def compare(plain, rows, *, same_depth=False):
    groups = {}
    for baseline, row in zip(plain, rows, strict=True):
        if (row["name"] != baseline["name"] or row["phase"] != baseline["phase"] or
                row["ids"] != baseline["ids"] or row["finish"] != baseline["finish"] or
                row["timings"]["prompt_n"] != baseline["timings"]["prompt_n"]):
            raise ValueError(f"unpaired or divergent request {row['phase']} {row['name']}")
        if same_depth and any(row[k] != baseline[k] for k in ("accepted", "drafted")):
            raise ValueError(f"acceptance changed at {row['phase']} {row['name']}")
        groups.setdefault(row["phase"], []).append((baseline, row))
    for phase, pairs in groups.items():
        samples = [r for _, r in pairs]
        tokens = sum(len(r["ids"]) - 1 for r in samples)
        ratios = [b["timings"]["predicted_ms"] / r["timings"]["predicted_ms"] for b, r in pairs]
        ttft = [r["ttft"] / b["ttft"] for b, r in pairs]
        pp = [b["prefill"] / r["prefill"] for b, r in pairs]
        yield dict(phase=phase, requests=len(samples), intervals=tokens,
                   ttft_ms=1000 * sum(r["ttft"] for r in samples) / len(samples),
                   ttft_faster=sum(x < 1 for x in ttft), worst_ttft_ratio=max(ttft),
                   prefill_tps=sum(r["timings"]["prompt_n"] for r in samples) / sum(r["prefill"] for r in samples),
                   prefill_faster=sum(x > 1 for x in pp), worst_prefill_ratio=min(pp),
                   decode_tps=tokens * 1000 / sum(r["timings"]["predicted_ms"] for r in samples),
                   prompt_ms=sum(r["timings"]["prompt_ms"] for r in samples) / len(samples),
                   wall=sum(r["wall"] for r in samples),
                   faster=sum(x > 1 for x in ratios), minimum_ratio=min(ratios), maximum_ratio=max(ratios),
                   accepted=sum(r["accepted"] for r in samples), drafted=sum(r["drafted"] for r in samples))


def sampled_comparison(control, trial):
    """Same prompts, independent output lengths. Pool tokens over time, not request rates."""
    def costs(row):
        return {"decode_ms_per_token": row["timings"]["predicted_ms"] / (len(row["ids"]) - 1),
                "prefill_s": row["prefill"], "ttft_s": row["ttft"], "wall_s": row["wall"]}

    def pooled(rows):
        decode = sum(len(r["ids"]) - 1 for r in rows)
        prompts = sum(r["timings"]["prompt_n"] for r in rows)
        return dict(intervals=decode, accepted=sum(r["accepted"] for r in rows), drafted=sum(r["drafted"] for r in rows),
                    ttft_ms=sum(r["ttft"] for r in rows) * 1000 / len(rows),
                    prefill_tps=prompts / sum(r["prefill"] for r in rows),
                    decode_tps=decode * 1000 / sum(r["timings"]["predicted_ms"] for r in rows),
                    wall_s=sum(r["wall"] for r in rows))

    ratios = {}
    changes = stops = 0
    for a, b in zip(control, trial, strict=True):
        if (a["phase"], a["name"], a["timings"]["prompt_n"]) != (b["phase"], b["name"], b["timings"]["prompt_n"]):
            raise ValueError("different prompts in the sampled-draft trial")
        changes += a["ids"] != b["ids"]
        stops += a["finish"] != b["finish"]
        baseline = costs(a)
        for name, value in costs(b).items():
            ratios.setdefault(name, []).append(value / baseline[name])
    return dict(control=pooled(control), sampled=pooled(trial), requests=len(control),
                changed=changes, changed_finish=stops,
                cost_ratios={key: dict(faster=sum(v < 1 for v in values), best=min(values), worst=max(values))
                             for key, values in ratios.items()})


def sampled_abba(args, folder):
    records = {}
    for arm in ("control1", "trial1", "trial2", "control2"):
        target = folder / arm
        target.mkdir()
        records[arm] = measure(args.serve.resolve(strict=True), args.artifact.resolve(strict=True), target,
                               args.sampled_abba, sampled=True, seeded=True, weights=args.weights,
                               head="screened", sampled_drafts=arm.startswith("trial"))
    report = {"depth": args.sampled_abba}
    for i in ("1", "2"):
        a, b = records["control" + i], records["trial" + i]
        report[i] = sampled_comparison(a, b)
    report["pooled"] = sampled_comparison(records["control1"] + records["control2"],
                                          records["trial1"] + records["trial2"])
    text = json.dumps(report, allow_nan=False, indent=2)
    (folder / "sampled.json").write_text(text, encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("artifact", "serve", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-graphs", action="store_true")
    mode.add_argument("--compare-seed", action="store_true")
    mode.add_argument("--compare-layout", action="store_true")
    mode.add_argument("--compare-heads", action="store_true")
    mode.add_argument("--compare-screens", action="store_true")
    mode.add_argument("--sampled-abba", type=int, choices=range(1, 8), metavar="K")
    mode.add_argument("--seeded", action="store_true")
    parser.add_argument("--weights", choices=("dense8", "mixed8", "exact"))
    parser.add_argument("--spec-min-p", type=float)
    parser.add_argument("--sample", action="store_true", help="use the model's own sampling preset with seed 9017")
    parser.add_argument("--max-depth", type=int, choices=range(1, 8))
    args = parser.parse_args()
    if args.sampled_abba and (args.spec_min_p is not None or args.max_depth or args.sample):
        parser.error("--sampled-abba K sets one depth, sampled targets and no confidence cut")
    if args.compare_screens and args.spec_min_p is not None:
        parser.error("the confidence cut requires unscreened proposals")
    if args.spec_min_p is not None and not 0 <= args.spec_min_p <= 1:
        parser.error("--spec-min-p must be between 0 and 1")
    with gpu_session.session():
        return run_campaign(args, parser)


def run_campaign(args, parser):
    folder = args.out.resolve()
    folder.mkdir(parents=True)
    if args.sampled_abba:
        return sampled_abba(args, folder)
    plain = {}
    for depth in range((args.max_depth or 3) + 1):
        arms = {}
        paired = args.compare_graphs or args.compare_seed or args.compare_layout or args.compare_heads or args.compare_screens
        for variant in ((depth % 2 == 0, depth % 2 != 0) if paired else (False,)):
            eager = variant and args.compare_graphs
            seeded = (args.seeded or args.compare_layout or args.compare_heads or args.compare_screens
                      or (variant and args.compare_seed))
            head = ("indexed" if variant else "full") if args.compare_heads else None
            if args.compare_screens:
                head = "screened" if variant else "indexed"
            layout = ("exclusive" if variant else "full") if args.compare_layout else None
            rows = measure(args.serve.resolve(strict=True), args.artifact.resolve(strict=True), folder, depth,
                           eager=eager, seeded=seeded, sampled=args.sample, layout=layout, weights=args.weights,
                           spec_min_p=args.spec_min_p, head=head)
            arms[variant] = rows
            if not depth:
                plain[variant] = rows
            label = head or layout or ("calibrated" if seeded else "eager" if eager else "graph")
            print(label, f"K{depth}", "ready", rows[0]["ready"], "first TTFT ms", 1000 * rows[0]["ttft"],
                  "ready + requests", rows[0]["ready"] + sum(row["wall"] for row in rows), flush=True)
            for result in compare(plain[variant], rows):
                print(label, f"K{depth}", json.dumps(result), flush=True)
        if args.compare_seed or args.compare_layout:
            for result in compare(arms[False], arms[True], same_depth=True):
                comparison = "exclusive vs full" if args.compare_layout else "calibrated vs cold"
                print(comparison, f"K{depth}", json.dumps(result), flush=True)
        if args.compare_heads or args.compare_screens:
            for result in compare(arms[False], arms[True]):
                print("screened vs indexed" if args.compare_screens else "indexed vs full",
                      f"K{depth}", json.dumps(result), flush=True)
        if args.compare_graphs:
            for result in compare(arms[True], arms[False], same_depth=True):
                print("graph vs eager", f"K{depth}", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
