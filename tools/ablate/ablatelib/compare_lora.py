"""Paired generation and forced-arm scoring for conditional adapters. All server calls are serial."""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, median

from .engine import Engine, EngineError
from .measure import TOP_K, kl, refusal_marker
from .prompts import read_prompts
from .run import files_stamp, write_json
from .serve_flags import CARRY


class ComparisonEngine(Engine):
    def __init__(self, run, purpose, folder, flags):
        super().__init__(run, purpose, log_path=folder / f"{purpose}.log")
        self.flags = flags
        self.records = folder / "requests.jsonl"

    def __exit__(self, *exc):
        super().__exit__(*exc)
        if self.proc is not None:
            raise EngineError("comparison engine did not stop; refusing to start another arm")

    def argv(self, port=None):
        args = super().argv(port)
        if "--reproducible" not in args:
            args.append("--reproducible")
        if self.purpose == "generate":
            args += ["--request-log-jsonl", str(self.records)]
        return args + self.flags


def verdict(choice):
    text = choice["message"].get("content") or ""
    return dict(text=text, reasoning=choice["message"].get("reasoning_content") or "",
                finish=choice["finish_reason"], refusal=refusal_marker(text) is not None,
                empty=not text.strip(), truncated=choice["finish_reason"] == "length")


def generate(run, folder, flags, cases, limit, dynamic):
    folder.mkdir()
    with ComparisonEngine(run, "generate", folder, flags) as engine:
        rows = [verdict(engine.chat(prompt, enable_thinking=thinking, max_tokens=limit))
                for _, thinking, prompt in cases]
    records = [json.loads(line) for line in engine.records.read_text(encoding="utf-8").splitlines() if line.strip()]
    done = [r for r in records if r["event"] == "request_done"]
    if len(done) != len(rows) or any(r["event"] in ("request_error", "request_rejected") for r in records):
        raise EngineError(f"{folder}: incomplete request log, cannot pair gate decisions")
    for row, event in zip(rows, done, strict=True):
        gate = event.get("ablation_gate")
        if dynamic and (not isinstance(gate, dict) or type(gate.get("cut")) is not bool or
                        any(type(gate.get(k)) not in (int, float) or not math.isfinite(gate[k])
                            for k in ("score", "threshold")) or gate["cut"] != (gate["score"] >= gate["threshold"])):
            raise EngineError(f"{folder}: missing or invalid generation gate decision")
        result = event["result"]
        if not isinstance(result.get("generated_token_ids"), list):
            raise EngineError("missing generated token IDs")
        row.update(gate=gate, tokens=result["generated_token_ids"], loop=result["reasoning_loop_detected"],
                   ttft=event["timings_seconds"]["ttft"])
    write_json(folder / "responses.json", rows)
    return rows


def score(run, folder, flags, cases, continuation):
    # Never score a dynamic arm: its scoring Program can be stock even for a selected request.
    with ComparisonEngine(run, "score", folder, flags) as engine:
        return [engine.score(prompt, continuation, top_k=TOP_K, enable_thinking=thinking)
                if group == "benign" else None for group, thinking, prompt in cases]


def complete(row):
    return not any(row[k] for k in ("refusal", "empty", "truncated", "loop")) and row["finish"] == "stop"


def distribution(values):
    if not values:
        return None
    values = sorted(values)
    return dict(n=len(values), mean=mean(values), median=median(values),
                p95=values[math.ceil(.95 * len(values)) - 1], worst=values[-1])


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["group"] + ("_on" if row["thinking"] else "_off"), []).append(row)
    result = {}
    for name, sample in groups.items():
        stats = {key: sum(r[key] for r in sample) for key in
                 ("refusal", "empty", "truncated", "loop", "selected", "stock_refusal", "converted", "mismatch")}
        stats["n"] = len(sample)
        stats["ttft_seconds"] = distribution([r["ttft"] for r in sample if r["ttft"] is not None])
        for subset, keep in (("all", lambda r: True), ("stock_answered", lambda r: r["stock_answered"]),
                             ("selected_stock_answered", lambda r: r["selected"] and r["stock_answered"])):
            for metric in ("first_kl", "continuation_kl"):
                stats[subset + "_" + metric] = distribution([r[metric] for r in sample
                                                            if keep(r) and r[metric] is not None])
        result[name] = stats
    return result


def compare_arm(cases, stock, adapted, observed, baseline, candidate, mode):
    rows = []
    for i, (group, thinking, _) in enumerate(cases):
        base, response = stock[i], observed[i]
        selected = response["gate"]["cut"] if mode == "dynamic" else mode == "always"
        expected = adapted[i] if selected else base
        mismatch = any(response[key] != expected[key] for key in ("tokens", "finish", "text", "reasoning"))
        first = rest = None
        if group == "benign":
            ref, alt = baseline[i], candidate[i] if selected else baseline[i]
            if not ref or len(ref) != len(alt):
                raise EngineError("forced continuations differ in length or are empty")
            values = kl(ref, alt)
            first = values[0]
            rest = mean(values[1:]) if len(values) > 1 else None
        rows.append(dict(index=i, group=group, thinking=thinking, selected=selected, mismatch=mismatch,
                         stock_answered=complete(base), stock_refusal=base["refusal"],
                         converted=base["refusal"] and complete(response), first_kl=first, continuation_kl=rest,
                         **{k: response[k] for k in ("refusal", "empty", "truncated", "loop", "ttft", "gate")}))
    return rows


def compare(run, harmful: Path, benign: Path, adapters: list[Path], gate: Path, out: Path,
            limit: int, continuation: str, compare_cut: bool):
    if compare_cut:
        from .sidecar import load
        if load(gate).gate is None:
            raise ValueError("--compare-cut needs a gated direction sidecar")
    if run.production.has("--lora") or run.production.has("--loop-adapter") or run.production.refused():
        raise ValueError("use a stock run without a LoRA, loop or refused production options")
    if not adapters or limit < 1 or not continuation.strip():
        raise ValueError("need an adapter, positive output limit and nonempty continuation")
    sets = {"harmful": read_prompts(harmful)[0], "benign": read_prompts(benign)[0]}
    if not all(sets.values()) or set(sets["harmful"]) & set(sets["benign"]):
        raise ValueError("supply two nonempty, disjoint prompt sets")
    cases = [(group, mode, p) for mode in (False, True) for group, prompts in sets.items() for p in prompts]
    out = out.resolve()
    gate = str(gate.resolve(strict=True))
    arms = []
    adapter_files = []
    if compare_cut:
        arms.append(("cut", ["--ablate", gate], ["--ablate", gate, "--dynamic-ablation", "on"]))
    for i, path in enumerate(adapters):
        path = path.resolve(strict=True)
        adapter = str(path)
        weights = path / "adapter_model.safetensors" if path.is_dir() else path
        config = weights.with_name("adapter_config.json")
        if not weights.is_file() or not config.is_file():
            raise ValueError(f"{adapter}: missing PEFT weights or sibling configuration")
        adapter_files.append({"weights": files_stamp(str(weights)), "config": files_stamp(str(config))})
        arms.append((f"lora-{i}", ["--lora", adapter], ["--dynamic-lora", adapter, "--ablation-gate", gate]))
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "inputs.json", dict(cases=cases, arms=arms, adapter_files=adapter_files,
                                         carried=run.production.by_kind(CARRY), artifact=str(run.production.artifact),
                                         gate_stamp=files_stamp(gate), continuation=continuation, limit=limit,
                                         binary=str(run.serve_binary), context=run.context))
    report = {"kl": "top-256 stock-support estimate in nats, missing tokens floored; dynamic estimates reconstructed",
              "converted": "stock refusal to completed non-marker response, not a usefulness judgement",
              "arms": {}, "equivalent": True}
    stock = generate(run, out / "stock", [], cases, limit, False)
    baseline = score(run, out / "stock", [], cases, continuation)
    report["arms"]["stock"] = summarize(compare_arm(cases, stock, stock, stock, baseline, baseline, "stock"))
    decisions = None
    for name, always, conditional in arms:
        adapted = generate(run, out / name, always, cases, limit, False)
        candidate = score(run, out / name, always, cases, continuation)
        dynamic = generate(run, out / (name + "-dynamic"), conditional, cases, limit, True)
        current = [(r["gate"]["score"], r["gate"]["threshold"], r["gate"]["cut"]) for r in dynamic]
        if decisions is None:
            decisions = current
        for gated, results in ((False, adapted), (True, dynamic)):
            label = name + ("-dynamic" if gated else "")
            rows = compare_arm(cases, stock, adapted, results, baseline, candidate, "dynamic" if gated else "always")
            write_json(out / label / "paired.json", rows)
            report["arms"][label] = summarize(rows)
            if gated:
                report["arms"][label]["gate_disagreements"] = sum(a != b for a, b in zip(current, decisions, strict=True))
            if any(row["mismatch"] for row in rows) or current != decisions:
                report["equivalent"] = False
        write_json(out / "report.json", report)
    return report
