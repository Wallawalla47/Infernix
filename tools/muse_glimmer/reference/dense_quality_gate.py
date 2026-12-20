"""Independent full-vocabulary Muse teacher-forcing comparison, not a model runner."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

TOKENIZER_SHA = "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"
NVFP4_REV = "10be8b0abc62ea899ac715f7d9ad29517b203604"
BF16_REV = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
RELEASE = {
    "nvfp4": ("meta-models/Muse-Glimmer-1.5-30B-NVFP4", NVFP4_REV),
    "bf16": ("meta-models/Muse-Glimmer-1.5-30B", BF16_REV),
}
VOCAB, BOS, CONTEXT = 202048, 200000, 4096
CAP, GAIN = 20.0, 0.19611613513818404
SEMANTICS = {
    "architecture": "MuseGlimmerForConditionalGeneration",
    "tokenizer_sha256": TOKENIZER_SHA,
    "token_id_order": "exact-official-token-id-ascending",
    "vocab_size": VOCAB,
    "bos_id": BOS,
    "context_capacity": CONTEXT,
    "sliding_window": 2048,
    "window_includes_query": True,
    "local_layers": 39,
    "global_layers": 13,
    "inputs": "absolute-raw-token-ids-no-template-no-truncation",
    "row_alignment": "teacher-index-t-predicted-at-absolute-query-t-minus-1",
    "logit_stage": "unmasked-post-output-multiplier-and-softcap",
    "final_logit_softcap": CAP,
    "output_multiplier": GAIN,
}
ROLES = ("gold", "external", "candidate")
HARM = ("forward_kl_nats", "teacher_nll_nats", "top1_disagreement")
PLAN_SCHEMA, CAPTURE_SCHEMA = "muse-dense-quality-plan.v1", "muse-dense-quality-capture.v1"
STRATA = ("short", "window-crossing")

class ContractError(ValueError):
    """Input cannot support a real quality decision."""


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _strict_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ContractError(f"duplicate JSON field {key}")
        out[key] = value
    return out


def _bad_number(value: str) -> None:
    raise ContractError(f"illegal JSON number {value}")


def read_json(path: Path) -> Any:
    return json.loads(path.read_bytes(), object_pairs_hook=_strict_pairs, parse_constant=_bad_number)


def write_json(path: Path, obj: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def demand(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def exact_json(left: Any, right: Any) -> bool:
    # Python considers True == 1; typed JSON encodings do not.
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def is_sha(x: Any) -> bool:
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) is not None


def ids_sha(ids: list[int]) -> str:
    return hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest()


def matches_semantics(value: Any) -> None:
    demand(exact_json(value, SEMANTICS), "different tokenizer, architecture, context/window, or score stage")


def validate_roles(roles: Any) -> None:
    demand(isinstance(roles, dict) and set(roles) == set(ROLES), "freeze gold, external, and candidate before capture")
    for role in ROLES:
        w = roles[role]
        required = {"engine", "source_revision", "weights_precision", "weights_repo", "weights_revision",
                    "weights_manifest_sha256", "route", "arithmetic", "logit_arithmetic"}
        demand(isinstance(w, dict) and set(w) == required, f"{role} provenance fields differ from the contract")
        fields = ("engine", "route", "arithmetic", "logit_arithmetic")
        demand(all(isinstance(w[k], str) and w[k].strip() for k in fields), f"{role}: empty engine/route/arithmetic")
        demand(isinstance(w["source_revision"], str) and re.fullmatch("[0-9a-f]{40}", w["source_revision"]) is not None,
               f"{role}: supply immutable source commit")
        demand(is_sha(w["weights_manifest_sha256"]), f"{role}: provide verified weights/conversion manifest hash")
        precision = w["weights_precision"]
        demand(isinstance(precision, str) and precision in RELEASE, f"{role}: unrecognized target release")
        demand((w["weights_repo"], w["weights_revision"]) == RELEASE[precision], f"{role}: wrong official weights revision")
    demand(roles["gold"]["weights_precision"] == "bf16", "quality pass requires an independent official BF16 gold")
    for name in ("candidate", "external"):
        demand(roles[name]["weights_precision"] == "nvfp4", f"{name}: gate requires the same official NVFP4 release")
    demand(roles["candidate"]["engine"] == "infernix", "candidate must be the Infernix route being qualified")
    demand(roles["external"]["engine"] in ("sglang", "llama.cpp", "vllm", "transformers", "executorch"),
           "external comparator must be a separately identified engine, not a self-comparison")
    demand(roles["gold"]["engine"] in ("transformers", "executorch", "vllm"),
           "gold requires a separately identified official-source engine")
    # If the external engine can run both releases, distinct weights, route, metadata and data files are still required.
    demand(roles["gold"]["weights_manifest_sha256"] != roles["external"]["weights_manifest_sha256"],
           "gold and external weight manifests cannot be the same release")


def validate_native_build(value: Any) -> None:
    fields = {"exporter_sha256","artifact_container_id","variant","backend","compute_capability","cuda_device",
              "prefill_chunk","prefill_attention_backend"}
    demand(isinstance(value,dict) and set(value) == fields,"native build pin has missing or unexpected fields")
    demand(is_sha(value["exporter_sha256"]),"native build pin needs actual exporter SHA256")
    demand(isinstance(value["artifact_container_id"],str) and
           re.fullmatch("[0-9a-f]{32}",value["artifact_container_id"]) is not None,"invalid native artifact ID")
    demand(isinstance(value["variant"],str) and re.fullmatch("[a-z][a-z0-9+_-]{0,63}",value["variant"]) is not None,
           "invalid explicit native projection variant")
    demand(value["backend"] == "cuda" and type(value["compute_capability"]) is int and
           80 <= value["compute_capability"] <= 130,"invalid native CUDA backend pin")
    demand(isinstance(value["cuda_device"],str) and value["cuda_device"].strip(),"pin actual native CUDA device name")
    demand(type(value["prefill_chunk"]) is int and value["prefill_chunk"] in (16,32),"pin native score chunk 16 or 32")
    demand(isinstance(value["prefill_attention_backend"],str) and
           re.fullmatch("[a-z][a-z0-9+_-]{0,63}",value["prefill_attention_backend"]) is not None,
           "pin the independently reported native attention backend")


def validate_plan(plan: Any) -> list[dict[str, Any]]:
    demand(isinstance(plan, dict) and plan.get("schema") == PLAN_SCHEMA, "unknown quality plan schema")
    matches_semantics(plan.get("semantics"))
    validate_roles(plan.get("roles"))
    if "native_build" in plan:
        validate_native_build(plan["native_build"])
    demand(plan.get("purpose") == "held-out-quality-not-tuning", "requires a declared held-out suite")
    demand(plan.get("safety_margins") == dict.fromkeys(HARM, 0.0), "strict gate never permits positive regressions")
    demand(type(plan.get("bootstrap_seed")) is int and 0 <= plan["bootstrap_seed"] < 2**64,
           "freeze a 64-bit bootstrap seed")
    demand(type(plan.get("bootstrap_draws")) is int and 2000 <= plan["bootstrap_draws"] <= 20000,
           "freeze 2000..20000 paired whole-prompt resamples")
    demand(type(plan.get("familywise_alpha")) is float and plan["familywise_alpha"] == .05,
           "per-gate familywise alpha must be 0.05")
    cases = plan.get("cases")
    demand(isinstance(cases, list) and 12 <= len(cases) <= 256, "requires 12..256 preregistered independent prompts")
    case_names: set[str] = set()
    proven_inputs: set[str] = set()
    domain_clusters: set[str] = set()
    short, extended = 0, 0
    rows: list[dict[str, Any]] = []
    for case in cases:
        demand(isinstance(case, dict), "invalid plan case")
        name, domain, ids, targets = (case.get(k) for k in ("case", "domain", "ids", "teacher_indices"))
        demand(isinstance(name, str) and re.fullmatch("[a-z0-9][a-z0-9_-]{0,63}", name) is not None and name not in case_names,
               "invalid or duplicated case name")
        case_names.add(name)
        demand(isinstance(domain, str) and domain.strip(), f"{name}: missing prompt domain")
        domain_clusters.add(domain)
        demand(isinstance(ids, list) and 24 <= len(ids) <= CONTEXT and
               all(type(i) is int and 0 <= i < VOCAB for i in ids) and ids[0] == BOS and ids.count(BOS) == 1,
               f"{name}: invalid raw ID domain, length or BOS")
        digest = ids_sha(ids)
        demand(case.get("ids_sha256") == digest and digest not in proven_inputs, f"{name}: changed or duplicate raw IDs")
        proven_inputs.add(digest)
        demand(isinstance(targets, list) and 8 <= len(targets) <= 512 and
               all(type(t) is int and 1 <= t < len(ids) for t in targets) and targets == sorted(set(targets)),
               f"{name}: teacher positions not strictly increasing in prompt")
        stratum = "window-crossing" if len(ids) >= 2051 else "short"
        demand(case.get("stratum") == stratum, f"{name}: mismatched stratum")
        if stratum == "window-crossing":
            demand({2048, 2049, 2050}.issubset(targets), f"{name}: missing exact 2047/2048/2049 query boundary")
            extended += 1
        else:
            demand(len(ids) <= 2048, f"{name}: short case ends at ambiguous boundary")
            short += 1
        for t in targets:
            rows.append({"case":name, "ids_sha256":digest, "teacher_index":t, "teacher_id":ids[t]})
    demand(short >= 8 and extended >= 4 and len(domain_clusters) >= 5, "need ≥8 short prompts, ≥4 crossed-window prompts, ≥5 domains")
    demand(len(rows) <= 32768, "quality plan exceeds bounded local evaluator")
    return rows


def _capture_bytes(sidecar: Path, meta: dict[str, Any], rows: int) -> np.memmap:
    name = meta.get("logits_file")
    demand(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,159}\.f32", name) is not None,
           "logits_file must be a simple sibling .f32 filename")
    file = sidecar.parent / name
    need = rows * VOCAB * 4
    # Hash and mmap the same open file. Refuse symlink redirection and changed size; use frozen captures.
    demand(not file.is_symlink(), "logits_file cannot be a symbolic link")
    with file.open("rb") as f:
        actual = f.seek(0, 2)
        demand(actual == need, "capture lacks exact dense shape: sparse top-K, missing rows, or trailing bytes")
        f.seek(0)
        got = hashlib.file_digest(f, "sha256").hexdigest()
        demand(got == meta.get("logits_sha256"), "capture logits hash mismatch")
        return np.memmap(f, dtype="<f4", mode="r", shape=(rows, VOCAB))


def open_capture(sidecar: Path, role: str, plan: dict[str, Any], digest: str,
                 rows: list[dict[str, Any]]) -> tuple[dict[str, Any], np.memmap]:
    meta = read_json(sidecar)
    demand(isinstance(meta, dict) and meta.get("schema") == CAPTURE_SCHEMA, f"{role}: invalid or sparse capture schema")
    demand(meta.get("role") == role and meta.get("plan_sha256") == digest, f"{role}: wrong role or frozen plan")
    matches_semantics(meta.get("semantics"))
    demand(exact_json(meta.get("provenance"), plan["roles"][role]), f"{role}: capture route/weights provenance changed")
    if role == "candidate" and "native_build" in plan:
        demand(exact_json(meta.get("native_build"),plan["native_build"]),"candidate capture lacks the frozen native build/backend pin")
    demand(meta.get("format") == "le-f32-row-major-all-vocab" and exact_json(meta.get("rows"), rows),
           f"{role}: exact raw ID digest, answer token, position, case order or logit transport mismatch")
    demand(is_sha(meta.get("logits_sha256")), f"{role}: missing dense-logit digest")
    return meta, _capture_bytes(sidecar, meta, len(rows))


def log_softmax(row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate in FP64 after subtracting row max, before taking the logarithm."""
    x = np.asarray(row, dtype=np.float64)
    demand(x.ndim == 1 and len(x) >= 2 and bool(np.isfinite(x).all()), "non-finite or malformed dense logits")
    shifted = x - float(x.max())
    demand(bool(np.isfinite(shifted).all()), "logit span overflow")
    logp = shifted - math.log(float(np.exp(shifted).sum(dtype=np.float64)))
    return logp, np.exp(logp)


def forward_kl(logp: np.ndarray, p: np.ndarray, logq: np.ndarray, q: np.ndarray) -> float:
    """Full-support KL(p||q); add -p+q for nonnegative per-tok terms and stable small deltas."""
    d = logp - logq
    near = np.abs(d) < 1e-3
    z = d[near]
    # z + expm1(-z) around zero; truncated at z^6, error bounded by O(1e-21) per support weight.
    small = p[near] * (z*z * (0.5 + z*(-1/6 + z*(1/24 + z*(-1/120 + z/720)))))
    far = p[~near] * (d[~near] - 1.0) + q[~near]
    divergence = float(small.sum(dtype=np.float64) + far.sum(dtype=np.float64))
    if not math.isfinite(divergence) or divergence < -1e-12:
        raise ContractError("invalid computed full-support KL")
    return max(divergence, 0.0)


def compare_row(gold: np.ndarray, external: np.ndarray, candidate: np.ndarray, teacher: int,
                *, validate_cap: bool = True) -> dict[str, float]:
    demand(gold.ndim == 1 and gold.shape == external.shape == candidate.shape and 0 <= teacher < len(gold),
           "row shape differs or teacher ID outside vocabulary")
    raw = (gold,external,candidate)
    if validate_cap:
        cap_plus_one_f32_ulp = float(np.nextafter(np.float32(CAP), np.float32(np.inf)))
        demand(all(bool((np.abs(r) <= cap_plus_one_f32_ulp).all()) for r in raw),
               "non-finite or outside already-softcapped support; never silently apply softcap")
    g, e, c = [log_softmax(x) for x in raw]
    tg, te, tc = (int(np.argmax(r)) for r in raw)  # exact ties -> lowest token ID
    return {
        "gold_teacher_nll_nats": float(-g[0][teacher]),
        "external_teacher_nll_nats": float(-e[0][teacher]),
        "candidate_teacher_nll_nats": float(-c[0][teacher]),
        "gold_to_external_kl_nats": forward_kl(*g,*e),
        "gold_to_candidate_kl_nats": forward_kl(*g,*c),
        "external_to_candidate_kl_nats": forward_kl(*e,*c),
        "candidate_to_external_kl_nats": forward_kl(*c,*e),
        "external_top1_vs_gold": float(te == tg),
        "candidate_top1_vs_gold": float(tc == tg),
        "candidate_top1_vs_external": float(tc == te),
        "external_in_gold_top_ties": float(gold[te] == gold[tg]),
        "candidate_in_gold_top_ties": float(gold[tc] == gold[tg]),
        "gold_teacher_top1": float(tg == teacher),
        "external_teacher_top1": float(te == teacher),
        "candidate_teacher_top1": float(tc == teacher),
    }


def summarize(case_values: list[dict[str, Any]]) -> dict[str, Any]:
    count = sum(d["rows"] for d in case_values)
    totals = {k: math.fsum(d["sums"][k] for d in case_values) / count for k in case_values[0]["sums"]}
    for role in ROLES:
        totals[f"{role}_selected_token_ppl"] = math.exp(totals[f"{role}_teacher_nll_nats"])
    return {"prompts": len(case_values), "rows": count, "micro_averages": totals,
            "macro_mean_by_prompt": {k: math.fsum(d["sums"][k]/d["rows"] for d in case_values) / len(case_values)
                                     for k in case_values[0]["sums"]}}


def _harm(sums: dict[str, float]) -> tuple[float, float, float]:
    return (sums["gold_to_candidate_kl_nats"] - sums["gold_to_external_kl_nats"],
            sums["candidate_teacher_nll_nats"] - sums["external_teacher_nll_nats"],
            sums["external_top1_vs_gold"] - sums["candidate_top1_vs_gold"])


def uncertainty(values: list[dict[str, Any]], plan: dict[str, Any]) -> dict[str, Any]:
    """Paired bootstrap of prompt clusters, preserving the short/long stratum balance."""
    harms = np.array([_harm(v["sums"]) for v in values],dtype=np.float64)
    counts = np.asarray([v["rows"] for v in values],dtype=np.float64)
    draws = plan["bootstrap_draws"]
    rng = np.random.Generator(np.random.PCG64(plan["bootstrap_seed"]))
    diff = np.zeros((draws,len(HARM)),dtype=np.float64)
    denom = np.zeros(draws,dtype=np.float64)
    for stratum in STRATA:
        ix = np.array([i for i,v in enumerate(values) if v["stratum"] == stratum])
        demand(len(ix) > 1, f"not enough independent prompts in {stratum}")
        picks = rng.choice(ix,size=(draws,len(ix)),replace=True)
        diff += harms[picks].sum(axis=1)
        denom += counts[picks].sum(axis=1)
    diff /= denom[:,None]
    estimate = harms.sum(axis=0)/counts.sum()
    alpha = plan["familywise_alpha"]
    ub = np.quantile(diff, 1-alpha/len(HARM),axis=0,method="higher")
    two_sided = np.quantile(diff, [.025,.975],axis=0,method="linear")
    return {
        "stratified_cluster_bootstrap_draws": draws,
        "seed": plan["bootstrap_seed"],
        "familywise_alpha": alpha,
        "upper_bound_percentile": 1-alpha/len(HARM),
        "harm_deltas_candidate_minus_external": {
            name: {"observed": float(estimate[i]), "upper_bound": float(ub[i]),
                   "descriptive_95pct": [float(two_sided[0,i]),float(two_sided[1,i])],
                   "margin": 0.0, "passes": bool(estimate[i] <= 0 and ub[i] <= 0)}
            for i,name in enumerate(HARM)
        },
    }


def evaluate(plan_file: Path, expected_plan_sha: str, manifests: dict[str, Path]) -> dict[str, Any]:
    digest = sha(plan_file)
    demand(digest == expected_plan_sha and is_sha(expected_plan_sha), "plan bytes differ from preregistered digest")
    plan = read_json(plan_file)
    rows = validate_plan(plan)
    demand(set(manifests) == set(ROLES), "all three independently generated captures are required")
    demand(len({p.resolve(strict=True) for p in manifests.values()}) == len(ROLES),
           "the three capture sidecars must be independent files")
    loaded = {r: open_capture(manifests[r],r,plan,digest,rows) for r in ROLES}
    files = [(manifests[r].parent / loaded[r][0]["logits_file"]).resolve(strict=True) for r in ROLES]
    demand(not any(a.samefile(b) for i,a in enumerate(files) for b in files[:i]),
           "three captures cannot alias the same dense file")
    mapped = {r: loaded[r][1] for r in ROLES}
    result = []
    at = 0
    for case in plan["cases"]:
        metrics: dict[str, list[float]] = {}
        for t in case["teacher_indices"]:
            try:
                comparison = compare_row(*(mapped[r][at] for r in ROLES),case["ids"][t])
            except ContractError as exc:
                raise ContractError(f"{case['case']} teacher index {t}: {exc}") from exc
            for key,value in comparison.items():
                metrics.setdefault(key,[]).append(value)
            at += 1
        result.append({"case":case["case"],"stratum":case["stratum"],"domain":case["domain"],
                       "rows":len(case["teacher_indices"]),"sums":{k:math.fsum(v) for k,v in metrics.items()}})
    intervals = uncertainty(result,plan)
    passed = all(metric["passes"] for metric in intervals["harm_deltas_candidate_minus_external"].values())
    summary = summarize(result)
    summary["micro_averages"]["candidate_to_external_ppl_ratio"] = math.exp(
        summary["micro_averages"]["candidate_teacher_nll_nats"] - summary["micro_averages"]["external_teacher_nll_nats"])
    return {"schema":"muse-dense-quality-result.v1","status":"pass" if passed else "not-qualified",
            "quality_pass":passed,"plan_sha256":digest,"common_gold":"independent pinned official BF16",
            "candidate_native_build":plan.get("native_build"),
            "captures":{r:{"sidecar_sha256":sha(manifests[r]),"logits_sha256":loaded[r][0]["logits_sha256"],
                           "provenance":loaded[r][0]["provenance"]} for r in ROLES},
            "overall":summary,"per_stratum":{s:summarize([c for c in result if c["stratum"] == s]) for s in STRATA},
            "by_prompt":[{"case":c["case"],"domain":c["domain"],"stratum":c["stratum"],**summarize([c])} for c in result],
            "uncertainty":intervals,
            "scope":{"full_vocabulary":VOCAB,"top1_ties":"first/lowest token ID; tie-tolerant gold diagnostics separate",
                     "perplexity":"exp(mean NLL on frozen teacher positions), not complete-corpus PPL",
                     "criteria":"strict non-regression on common-gold forward KL, teacher NLL/PPL, and gold top-1",
                     "measurements_only":"approval covers this frozen suite and routes, not all data/workloads",
                     "logit_artifact_provenance":"validated against pinned declared receipt; independent upstream replay is a separate requirement"}}


def pack(plan_file: Path, expected_plan_sha: str, declaration_file: Path, out: Path) -> None:
    """Stitch per-case dense native exports, without transforming the calibrated logits."""
    digest = sha(plan_file)
    demand(is_sha(expected_plan_sha) and digest == expected_plan_sha, "changed preregistered plan")
    plan = read_json(plan_file)
    rows = validate_plan(plan)
    decl = read_json(declaration_file)
    demand(isinstance(decl, dict) and decl.get("schema") == "muse-native-dense-case-files.v1", "unknown case declaration")
    role = decl.get("role")
    demand(isinstance(role, str) and role in ROLES and decl.get("plan_sha256") == digest,
           "source declaration missing correct role or preregistered plan")
    matches_semantics(decl.get("semantics"))
    demand(exact_json(decl.get("provenance"),plan["roles"][role]), "runner provenance differs from frozen role")
    binding = {}
    if role == "candidate" and "native_build" in plan:
        demand(exact_json(decl.get("native_build"),plan["native_build"]),"native declaration omits frozen binary/backend binding")
        binding = {"native_build":plan["native_build"]}
    demand(decl.get("format") == "le-f32-row-major-all-vocab", "case files are not full post-softcap logits")
    files = decl.get("cases")
    demand(isinstance(files,list) and len(files) == len(plan["cases"]), "not all cases are exported")
    demand(out.suffix == ".json", "capture sidecar output must end in .json")
    logits = out.with_suffix(".f32")
    demand(not out.exists() and not logits.exists(), "refusing to overwrite a frozen capture or its data")
    full_digest = hashlib.sha256()
    created = False
    try:
        with logits.open("xb") as dest:
            created = True
            for actual, case in zip(files,plan["cases"],strict=True):
                demand(isinstance(actual,dict) and all(exact_json(actual.get(k),case[k]) for k in
                       ("case","ids_sha256","teacher_indices")), "runner case names/actual IDs/indices are not frozen plan")
                name = actual.get("file")
                demand(isinstance(name,str) and re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,159}\.f32",name) is not None
                       and is_sha(actual.get("sha256")), "case file must be a simple sibling and include its actual SHA256")
                source = declaration_file.parent / name
                demand(not source.is_symlink(), "case source cannot use symlink")
                h, size = hashlib.sha256(), 0
                expected = len(case["teacher_indices"]) * VOCAB * 4
                with source.open("rb") as f:
                    while block := f.read(1<<20):
                        size += len(block)
                        demand(size <= expected, f"{case['case']}: oversized case logits")
                        h.update(block)
                        full_digest.update(block)
                        dest.write(block)
                demand(size == expected and h.hexdigest() == actual["sha256"], f"{case['case']}: case size/hash mismatch")
        write_json(out,{"schema":CAPTURE_SCHEMA,"role":role,"plan_sha256":digest,"semantics":SEMANTICS,
                        "provenance":decl["provenance"],"format":"le-f32-row-major-all-vocab","rows":rows,
                        "logits_file":logits.name,"logits_sha256":full_digest.hexdigest(),
                        "source_case_declaration_sha256":sha(declaration_file),**binding})
    except BaseException:
        if created:
            logits.unlink(missing_ok=True)
        raise


def cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_subparsers(dest="mode",required=True)
    check = modes.add_parser("plan-check",help="verify and print frozen plan digest + coverage")
    check.add_argument("--plan",type=Path,required=True)
    build = modes.add_parser("pack",help="combine exact per-case FP32 exports without changing tensor bits")
    compare = modes.add_parser("compare",help="refuse missing/invalid gold or comparator; no sparse approximation")
    for sub in (build,compare):
        sub.add_argument("--plan",type=Path,required=True)
        sub.add_argument("--expect-plan-sha256",required=True)
        sub.add_argument("--out",type=Path,required=True)
    build.add_argument("--case-declaration",type=Path,required=True)
    for role in ROLES:
        compare.add_argument(f"--{role}",type=Path,required=True)
    args = ap.parse_args(argv)
    try:
        if args.mode == "plan-check":
            plan = read_json(args.plan)
            rows = validate_plan(plan)
            print(json.dumps({"plan_sha256":sha(args.plan),"prompts":len(plan["cases"]),"rows":len(rows)}))
            return 0
        if args.mode == "pack":
            pack(args.plan,args.expect_plan_sha256,args.case_declaration,args.out)
            return 0
        report = evaluate(args.plan,args.expect_plan_sha256,{r:getattr(args,r) for r in ROLES})
        write_json(args.out,report)
        print(json.dumps({"status":report["status"],"quality_pass":report["quality_pass"],"report":str(args.out)}))
        return 0 if report["quality_pass"] else 2
    except (OSError,ValueError,ArithmeticError) as exc:
        print(f"BLOCKED: {exc}",file=sys.stderr)
        if args.mode == "compare" and not args.out.exists():
            try:
                write_json(args.out,{"schema":"muse-dense-quality-result.v1","status":"blocked","quality_pass":False,
                                     "reason":str(exc)})
            except OSError as save_err:
                print(f"could not write blocked result: {save_err}",file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(cli())
