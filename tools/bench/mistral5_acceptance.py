"""Nano §9.12 stage 1. Measure draft acceptance on the same targets, without timing claims."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

from tools import gpu_session
from tools.bench.mistral5_drafting import compare, measure
from tools.expert_cache_replay.host_tier import PREFILL, VERIFY, read_trace


def pair_rounds(trace, rows, frames, depth):
    """Use each committed prefix, not the scheduled width, for the reached denominator.

    Each active proposal that matches produces one output. A correction counts
    as one reached proposal. A bonus is emitted only beyond all offered slots.
    Stops can leave a shorter prefix without a correction or bonus.
    """
    wanted = dict(version=3, layers=28, experts=512, top_k=10, frames=frames, lanes=1,
                  max_width=depth + 1, mtp_draft_tokens=depth, ngram_draft_tokens=0, prefill_chunk=512)
    if any(trace.header.get(k) != v for k, v in wanted.items()):
        raise ValueError("unexpected frame count, route geometry or draft depth")
    requests = []
    prompt_lengths = []
    for r in trace.rounds:
        if r.frames != frames or r.rows != 1 or int(r.lanes[0]) != 0:
            raise ValueError("frame count or lane changed during the run")
        if r.kind == PREFILL and r.position == 0:
            requests.append([])
            prompt_lengths.append(0)
        if not requests:
            raise ValueError("round outside a fresh request")
        if r.kind == PREFILL:
            if r.position != prompt_lengths[-1] or not r.live.all():
                raise ValueError("noncontiguous prompt in the route trace")
            prompt_lengths[-1] += r.width
        if r.kind == VERIFY:
            live = int(r.live.sum())
            if not 2 <= r.width <= depth + 1 or not 0 < live <= r.width or not r.live[:live].all():
                raise ValueError("invalid verification width or non-prefix live mask")
            requests[-1].append((r.width - 1, live))
    # GenerationService::warmup issues "hi" twice at C1, once
    # before its staggered batch. Both are recorded in the trace
    # before READY, neither is an HTTP completion. Match the entire
    # sequence rather than silently taking a suffix of the trace.
    if prompt_lengths != [16, 16, *(row["timings"]["prompt_n"] for row in rows)]:
        raise ValueError("startup or measured prompts differ from the route trace")
    for row, rounds in zip(rows, requests[2:], strict=True):
        stats = row["verification"]
        histogram = Counter(width for width, _ in rounds)
        matched = stats["accepted_per_position"]
        offered = sum(width for width, _ in rounds)
        if (stats["rounds"] != len(rounds) or stats["ngram_rounds"] or stats["tree_rounds"] or
                len(matched) != depth or stats["rounds_by_draft_length"] !=
                [histogram[j + 1] for j in range(depth)] or row["drafted"] != offered or
                sum(matched) != row["accepted"]):
            raise ValueError("verification counters differ from the fixed-depth trial")
        reached = [sum(min(width, live) > j for width, live in rounds) for j in range(depth)]
        for j, count in enumerate(matched):
            # A live successor is possible only if this draft was accepted.
            certain = sum(live > j + 1 for _, live in rounds)
            if not certain <= count <= reached[j] or (j and reached[j] > matched[j - 1]):
                raise ValueError("acceptance is inconsistent with committed positions")
        emitted = sum(live for _, live in rounds)
        if emitted > len(row["ids"]) or not row["accepted"] <= emitted <= row["accepted"] + len(rounds):
            raise ValueError("verification emitted an impossible number of tokens")
        yield dict(phase=row["phase"], name=row["name"], rounds=len(rounds), emitted=emitted,
                   offered=offered, reached=reached, matched=matched)


def totals(requests, depth):
    rounds = sum(r["rounds"] for r in requests)
    if not rounds:
        raise ValueError("no neural draft rounds")
    positions = []
    for j in range(depth):
        reached = sum(r["reached"][j] for r in requests)
        matched = sum(r["matched"][j] for r in requests)
        positions.append(dict(position=j + 1, reached=reached, matched=matched,
                              reach_rate=reached / rounds, acceptance=matched / reached if reached else None))
    return dict(requests=len(requests), rounds=rounds, offered=sum(r["offered"] for r in requests),
                accepted_per_round=sum(p["matched"] for p in positions) / rounds,
                emitted_per_round=sum(r["emitted"] for r in requests) / rounds, positions=positions)


def qualify(path, report):
    from tools.artifact.reader import Artifact

    data = json.loads(report.read_text(encoding="utf-8"))
    with Artifact(path) as artifact:
        identity = artifact.artifact_id.hex()
        provenance = artifact.directory.provenance
    if data["artifact_id"] != identity or data["unconverted"] or data["mxfp4_banks"] != 28:
        raise ValueError("expected verification of this complete artifact")
    trial = data["mtp_trial"]
    if not trial["encoding"] or not provenance.get("mtp_forms"):
        raise ValueError("rebuild MTP to record the encoder before the format trial")
    if trial["encoding"] != provenance.get("mtp_encoding") or trial["forms"] != provenance["mtp_forms"]:
        raise ValueError("draft format or encoding record differs from the verified report")
    # Rebuild compares kept objects, including the two screens, to
    # their source. Every variant starts from the same trunk artifact.
    history = provenance.get("rebuilt", [])
    trunk = (history[-1]["from_artifact"]["artifact_id"] if history and history[-1]["component"] == "mtp"
             else identity)
    return dict(artifact_id=identity, trunk=trunk, trial=trial)


@contextmanager
def trial_frames(count):
    name = "INFERNIX_TMP_MISTRAL5_DRAFT_FRAMES"
    old = os.environ.get(name)
    os.environ[name] = str(count)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(name)
        else:
            os.environ[name] = old


def executable_digest(serve):
    with serve.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_control(info, other):
    if info["targets"] != other["targets"]:
        raise ValueError("the plain target differs between variants")
    for key in ("serve_sha256", "profiles"):
        if info[key] != other.get(key):
            raise ValueError(f"target parity only: different or missing control {key}")
    return dict(control_artifact=other["artifact_id"], variant_artifact=info["artifact_id"],
                control_encoding=other["trial"]["encoding"], variant_encoding=info["trial"]["encoding"],
                control_forms=other["trial"]["forms"], variant_forms=info["trial"]["forms"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("artifact", "report", "serve", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--frames", type=int, default=4096)
    parser.add_argument("--head", choices=("indexed", "screened", "full"), default="indexed")
    parser.add_argument("--depths", nargs="+", type=int, choices=range(1, 8), default=list(range(1, 8)))
    parser.add_argument("--control", type=Path, help="another run's acceptance.json for the common target check")
    args = parser.parse_args()
    if not 0 < args.frames <= 28 * 512 or len(set(args.depths)) != len(args.depths):
        parser.error("expected a feasible frame count and distinct positive depths")
    artifact, serve = args.artifact.resolve(strict=True), args.serve.resolve(strict=True)
    info = qualify(artifact, args.report)
    info.update(frames=args.frames, head=args.head, weights="mixed8", kv="int8", sample_seed=9017, levels={},
                serve_sha256=executable_digest(serve), profiles={})
    other = None
    if args.control:
        other = json.loads(args.control.read_text(encoding="utf-8"))
        for field in ("trunk", "frames", "head", "weights", "kv", "sample_seed"):
            if info[field] != other[field]:
                raise ValueError(f"different control {field}")
        if info["trial"]["source_sha256"] != other["trial"]["source_sha256"]:
            raise ValueError("different MTP sources")
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    with gpu_session.session(), trial_frames(args.frames):
        for depth in [0, *args.depths]:
            trace = folder / f"k{depth}.trace"
            profile = info["profiles"][str(depth)] = {}
            rows = measure(serve, artifact, folder, depth, seeded=True, weights="mixed8", head=args.head,
                           trace=trace, receipt=profile)
            if executable_digest(serve) != info["serve_sha256"]:
                raise ValueError("server binary replaced during acceptance trial")
            if depth and profile["workload"] != info["profiles"]["0"]["workload"]:
                raise ValueError("different sampling or tokenized prompts at this depth")
            requests = list(pair_rounds(read_trace(trace), rows, args.frames, depth))
            targets = [{k: r[k] for k in ("phase", "name", "ids", "finish")} |
                       {"tokens": r["timings"]["prompt_n"]} for r in rows]
            if not depth:
                plain = rows
                info["targets"] = targets
            else:
                list(compare(plain, rows))
                info["levels"][depth] = {}
                for phase in ("greedy", "sampled"):
                    subset = [r for r in requests if r["phase"] == phase]
                    result = totals(subset, depth)
                    info["levels"][depth][phase] = dict(result, details=subset)
                    print(depth, phase, json.dumps(result, allow_nan=False), flush=True)
    if other is not None:
        try:
            info["comparison"] = check_control(info, other)
        except ValueError as error:
            info["comparison_error"] = str(error)
            (folder / "unqualified.json").write_text(json.dumps(info, allow_nan=False, indent=2), encoding="utf-8")
            raise
    (folder / "acceptance.json").write_text(json.dumps(info, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
