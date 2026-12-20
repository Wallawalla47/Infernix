"""CPU-only operator for the pinned Muse 1.5 three-arm quality campaign.

This program never starts an inference engine, GPU lease, download, or WSL.
The next command returns one argv vector to run under a separate approved lease.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

from bf16_gold_placement import explicit_placement
from capture_dense_reference import (
    ARTIFACT, ENGINE, FORMAT, SMOKE_IDS, SMOKE_SCHEMA, SMOKE_TEACHER,
    check_mlp_kernels, check_snapshot, observable_provenance, source_pin, validate_logits,
)
from dense_quality_gate import (
    RELEASE, SEMANTICS, _capture_bytes, demand, evaluate, exact_json, ids_sha,
    is_sha, open_capture, read_json, sha, validate_plan, write_json,
)
from dense_quality_suite import freeze_plan
from dense_reference_shards import Shards, load_plan
from infernix_dense_batch import components, pinned_plan

HERE = Path(__file__).resolve().parent
SUITE_SHA = "1806283bafdf636e58d579b2853ec1dc660422744931047f893ebf9c6fd1313c"
CAMPAIGN, PROOF = "muse-quality-campaign.v1", "muse-quality-reference-proof.v1"
REFERENCES = ("external", "gold")
SIGNATURES = {
    "scalar": "packed-scalar.v1",
    "block": "sm120a-blockscale-mma.v1",
    "block-mlp": "sm120a-blockscale-static-mlp-mma.v1",
    "block-attention": "sm120a-blockscale-attention-w4a16-mma.v1",
    "head1": "packed-scalar.v1.rg16-fused-t1.v1",
    "block-head1": "sm120a-blockscale-mma.v1.rg16-fused-t1.v1",
}
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "DO_NOT_TRACK": "1"}
CLEAN_INTERPRETER_FILES = (
    "capture_dense_reference.py", "dense_reference_shards.py", "dense_quality_gate.py",
    "bf16_gold_placement.py", "causal_alignment_probe.py", "muse_reference_pins.json",
)
NATIVE_INTERPRETER_FILES = ("infernix_dense_batch.py", "dense_quality_gate.py")


def hashes(names):
    return {name: sha(HERE / name) for name in names}


def existing_file(path: Path) -> Path:
    demand(path.is_file() and not path.is_symlink(), f"missing, non-file or redirected input: {path}")
    return path.resolve(strict=True)


def git_clean(checkout: Path, revision: str) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()
    demand(Path(git("rev-parse", "--show-toplevel")).resolve(strict=True) == checkout,
           "reference checkout must be the Git root")
    demand(git("rev-parse", "HEAD") == revision, "reference checkout is not the pinned commit")
    demand(not git("status", "--porcelain", "--untracked-files=no"), "tracked reference code is dirty")


def profile(role: str, batch_tokens: int, gpu_util: float, resident: int, gpu_gib: int, cpu_gib: int) -> dict:
    if role == "external":
        demand(type(batch_tokens) is int and 2368 <= batch_tokens <= 4096, "external batch would split a suite prefix")
        demand(type(gpu_util) is float and .56 <= gpu_util <= .90, "invalid external GPU utilization")
        return {"batch_tokens": batch_tokens, "gpu_util": gpu_util}
    demand(role == "gold" and type(resident) is int and 1 <= resident < 52, "invalid BF16 resident depth")
    demand(all(type(n) is int and n > 0 for n in (gpu_gib, cpu_gib)), "invalid explicit BF16 memory budgets")
    return {"resident": resident, "gpu_gib": gpu_gib, "cpu_gib": cpu_gib}


def prov(role, pin, receipt_hash, p):
    return observable_provenance(role, pin, receipt_hash,
                                 hf_text_resident_layers=p.get("resident"),
                                 vllm_max_batched_tokens=p.get("batch_tokens"))


def audit_smoke(smoke: Path, role: str, expected: dict, p: dict) -> dict:
    m = read_json(existing_file(smoke))
    required = {"schema": SMOKE_SCHEMA, "role": role, "semantics": SEMANTICS, "format": FORMAT,
                "provenance": expected, "smoke_prompt_ids": SMOKE_IDS, "rows": [
                    {"case": "reference-smoke-13", "ids_sha256": ids_sha(SMOKE_IDS),
                     "teacher_index": SMOKE_TEACHER, "teacher_id": SMOKE_IDS[SMOKE_TEACHER]}]}
    demand(all(exact_json(m.get(k), v) for k, v in required.items()) and "plan_sha256" not in m,
           f"{role}: smoke does not prove the declared exact route/prefix")
    binary = _capture_bytes(smoke, m, 1)
    try:
        validate_logits(binary, 1)
    finally:
        del binary
    identity = m.get("observed_execution")
    demand(isinstance(identity, dict) and identity.get("compute_capability") == [12, 0]
           and all(isinstance(identity.get(k), str) and identity[k] for k in
                   ("engine_version", "torch_version", "cuda_runtime", "device")),
           f"{role}: missing observed SM120 or runtime version")
    if role == "external":
        demand(identity.get("prefix_cache") is False and identity.get("max_model_len") == 4096 and
               identity.get("max_num_batched_tokens") == p["batch_tokens"],
               "external smoke is not the frozen single-prefix cold route")
        kernels = identity.get("vllm_mlp_kernels")
        demand(isinstance(kernels, dict), "external smoke lacks real MLP selection")
        check_mlp_kernels(kernels, exact_backend="CutlassNvFp4LinearKernel")
    else:
        gpu, cpu = p["gpu_gib"] << 30, p["cpu_gib"] << 30
        expected = explicit_placement(p["resident"], gpu, cpu, 32 << 30, cpu + (8 << 30))
        demand(identity.get("attention_implementation") == "eager" and
               identity.get("text_parameter_dtype") == "bfloat16" and identity.get("text_parameters") == 627 and
               identity.get("text_resident_weight_bytes") == expected.resident_bytes and
               identity.get("cpu_storage_weight_bytes") == expected.cpu_bytes and
               exact_json(identity.get("device_map"), {k: str(v) for k, v in expected.device_map.items()}),
               "BF16 smoke lacks audited CUDA/eager placement")
    # Capacities and optional independent causal proof are not numeric runtime identity.
    return {k: v for k, v in identity.items() if k not in ("free_after_load_bytes", "causal_alignment")}


def make_proof(role: str, p: dict, model: Path, receipt: Path, checkout: Path, smoke: Path,
               python: str) -> dict:
    checkout = checkout.resolve(strict=True)
    git_clean(checkout, ENGINE[role][1])
    receipt = existing_file(receipt)
    pin, receipt_hash = check_snapshot(model, receipt, ENGINE[role][2])
    provenance = prov(role, pin, receipt_hash, p)
    return {"schema": PROOF, "role": role, "provenance": provenance, "profile": p,
            "execution": audit_smoke(smoke, role, provenance, p), "smoke_sha256": sha(smoke),
            "model": str(model.resolve(strict=True)), "receipt": str(receipt), "checkout": str(checkout),
            # Do not resolve the executable symlink; a venv's entry name selects its packages.
            "python": str(Path(python).absolute()), "code_sha256": hashes(CLEAN_INTERPRETER_FILES)}


def checked_proof(proof: dict, original_receipt: Path, role: str) -> dict:
    demand(isinstance(proof, dict) and proof.get("schema") == PROOF and proof.get("role") == role,
           "missing or wrong-host reference proof")
    p = proof.get("profile", {})
    demand(type(p) is dict and set(p) == ({"batch_tokens", "gpu_util"} if role == "external" else
                                        {"resident", "gpu_gib", "cpu_gib"}), "wrong reference resource profile")
    profile(role, p.get("batch_tokens", 2400), p.get("gpu_util", .90), p.get("resident", 20),
            p.get("gpu_gib", 24), p.get("cpu_gib", 40))
    demand(exact_json(proof.get("code_sha256"), hashes(CLEAN_INTERPRETER_FILES)),
           f"{role}: capture files differ from the proof; do not mix tool revisions")
    precision = ENGINE[role][2]
    pin = source_pin(precision)
    receipt = read_json(existing_file(original_receipt))
    demand(receipt.get("schema") == ARTIFACT and exact_json(receipt.get("snapshot"), pin) and
           receipt.get("model") == proof.get("model") and set(receipt.get("stats", {})) == set(pin["files"]),
           f"{role}: original WSL source receipt absent, incomplete, or wrong snapshot")
    for name, entry in pin["files"].items():
        demand(receipt["stats"][name].get("bytes") == entry["bytes"], f"{role}: wrong receipt size for {name}")
    expected = prov(role, pin, sha(original_receipt), p)
    demand(exact_json(proof.get("provenance"), expected), f"{role}: receipt/profile changed after smoke")
    demand(is_sha(proof.get("smoke_sha256")) and all(isinstance(proof.get(k), str) and proof[k]
           for k in ("model", "checkout", "receipt", "python")) and isinstance(proof.get("execution"), dict)
           and proof["execution"].get("compute_capability") == [12, 0],
           f"{role}: incomplete qualifying-source evidence")
    return expected


def artifact_proof(artifact: Path, report_file: Path) -> tuple[str, str]:
    artifact, report_file = existing_file(artifact), existing_file(report_file)
    with artifact.open("rb") as f:
        header = f.read(32)
    demand(len(header) == 32, "truncated artifact header")
    magic, directory_length, id_bytes = struct.unpack("<8sQ16s", header)
    demand(magic == b"NINFER\x00\x03" and 0 < directory_length <= artifact.stat().st_size - 32,
           "not a v3 native artifact")
    digest = sha(report_file)
    report = read_json(report_file)
    demand(sha(report_file) == digest, "conversion report changed during preflight")
    pin = source_pin("nvfp4")
    provenance = report.get("provenance", {})
    base = provenance.get("sources", {}).get("base", {})
    aid = id_bytes.hex()
    demand(report.get("artifact_id") == aid and Path(report.get("output", "")).resolve() == artifact and
           set(report.get("components", {})) == {"text"} and provenance.get("converter") == "infernix-v3" and
           provenance.get("recipe") == "muse_glimmer_1_5_nvfp4" and
           (base.get("repository"), base.get("revision")) == (pin["repo"], pin["revision"]),
           "conversion report does not bind this text-only v3 container and official release")
    source_files, skipped = base.get("files", {}), base.get("excluded_unverified_shards", {})
    shards = {n: e for n, e in pin["files"].items() if n.endswith(".safetensors")}
    demand(set(skipped) <= {"model-00005-of-00005.safetensors"} and
           set(shards) == ({n for n in source_files if n.endswith(".safetensors")} | set(skipped)) and
           not set(skipped) & set(source_files), "conversion report has wrong source shard coverage")
    for name, data in shards.items():
        note = source_files.get(name, skipped.get(name, {}))
        demand((note.get("size"), note.get("sha256")) == (data["bytes"], data["sha256"])
               and (name not in skipped or note.get("reason") == "vision-only"), f"unverified conversion shard {name}")
    demand(source_files.get("tokenizer.json", {}).get("sha256") == SEMANTICS["tokenizer_sha256"],
           "conversion did not bind the official tokenizer")
    return aid, digest


def native_proof(a) -> tuple[dict, dict]:
    exporter = existing_file(a.exporter)
    demand(exporter.suffix.lower() == ".exe", "expected the frozen Windows exporter binary")
    demand(is_sha(a.expect_exporter_sha256) and sha(exporter) == a.expect_exporter_sha256 and
           isinstance(a.source_revision, str) and re.fullmatch("[0-9a-f]{40}", a.source_revision) is not None,
           "provide independent build receipt's exact executable digest and full source commit")
    aid, manifest_sha = artifact_proof(a.artifact, a.conversion)
    demand(a.variant in {*SIGNATURES, "attn-wmma", *(n + "+attn-wmma" for n in SIGNATURES)},
           "not an explicitly supported native quality mode")
    base = a.variant.removesuffix("+attn-wmma")
    base = "scalar" if base == "attn-wmma" else base
    selected = components(a.variant)
    wmma = a.variant == "attn-wmma" or a.variant.endswith("+attn-wmma")
    signature = "muse.nvfp4.text." + SIGNATURES[base]
    prior = read_json(existing_file(a.native_route_receipt))
    demand(prior.get("projection_signature") == signature and prior.get("cuda_device") == a.cuda_device
           and prior.get("architecture") == SEMANTICS["architecture"] and
           prior.get("score_stage") == "post_softcap_logits",
           "separately observed native route/device/stage does not match; no default signature assumed")
    if wmma:
        demand(prior.get("prefill_attention_backend") == "sm120a-wmma-bf16" and
               prior.get("prefill_attention_signature") == "muse.prefill.sm120a-bf16-wmma-pbf16.v1",
               "native WMMA route needs a matching runtime observation")
    pin = {"exporter_sha256": a.expect_exporter_sha256, "artifact_container_id": aid, "variant": a.variant,
           "backend": "cuda", "compute_capability": 120, "cuda_device": a.cuda_device,
           "prefill_chunk": 16 if base in ("head1", "block-head1") else 32,
           "prefill_attention_backend": "sm120a-wmma-bf16" if wmma else "serial-kv-bf16"}
    repo, revision = RELEASE["nvfp4"]
    provenance = {"engine": "infernix", "source_revision": a.source_revision, "weights_precision": "nvfp4",
                  "weights_repo": repo, "weights_revision": revision, "weights_manifest_sha256": manifest_sha,
                  "route": signature, "arithmetic": "; ".join([*selected.values(), pin["prefill_attention_backend"],
                  "BF16 K/V", "target only", "no user score transforms"]),
                  "logit_arithmetic": "native gain then cap20; full unmasked post-softcap FP32 token-ID order"}
    return pin, provenance


def freeze(a) -> dict:
    demand(sha(a.suite) == SUITE_SHA, "suite differs from the independent 12/224 byte freeze")
    pin, native = native_proof(a)
    receipts = {"external": a.external_receipt, "gold": a.gold_receipt}
    proofs = {}
    roles = {"candidate": native}
    for role in REFERENCES:
        path = getattr(a, role + "_proof")
        proof = read_json(existing_file(path))
        roles[role] = checked_proof(proof, receipts[role], role)
        demand(proof["execution"]["device"] == a.cuda_device, f"{role}: smoke device did not match native GPU")
        proofs[role] = proof
    root = a.campaign.absolute()
    demand(not root.exists() and not root.is_symlink(), "refusing to replace a campaign")
    with TemporaryDirectory(prefix=".campaign-", dir=root.parent) as tmp:
        staged = Path(tmp) / "payload"
        staged.mkdir()
        for name, value in (("roles", roles), ("native-build", pin),
                            *((r + "-proof", p) for r, p in proofs.items())):
            write_json(staged / (name + ".json"), value)
        rows = freeze_plan(a.suite, staged / "roles.json", staged / "plan.json",
                           20261220, 10000, staged / "native-build.json")
        demand(len(rows) == 224 and sha(a.suite) == SUITE_SHA, "wrong or changed suite/teacher count")
        plan_sha = sha(staged / "plan.json")
        # Bind code, all role proofs and native inputs before any held-out capture is started.
        info = {"schema": CAMPAIGN, "plan_sha256": plan_sha,
                "proofs_sha256": {r: sha(staged / (r + "-proof.json")) for r in REFERENCES},
                "native_code_sha256": hashes(NATIVE_INTERPRETER_FILES),
                "native_route_receipt_sha256": sha(a.native_route_receipt),
                "native": {"exporter": str(a.exporter.resolve()), "artifact": str(a.artifact.resolve()),
                           "conversion": str(a.conversion.resolve()), "source_revision": a.source_revision}}
        write_json(staged / "campaign.json", info)
        staged.rename(root)
    return {"plan_sha256": plan_sha, "campaign_sha256": sha(root / "campaign.json"), "cases": 12, "rows": 224}


def campaign(root: Path, expected_plan: str, expected_campaign: str):
    meta = existing_file(root / "campaign.json")
    demand(is_sha(expected_campaign) and sha(meta) == expected_campaign, "campaign bytes differ from preregistration")
    info = read_json(meta)
    demand(info.get("schema") == CAMPAIGN and info.get("plan_sha256") == expected_plan and
           sha(meta) == expected_campaign, "wrong campaign manifest or preregistered digest")
    plan = load_plan(existing_file(root / "plan.json"), expected_plan)
    demand(plan.get("suite_sha256") == SUITE_SHA and len(plan["cases"]) == 12 and len(validate_plan(plan)) == 224,
           "campaign requires the unchanged holdout")
    proofs = {}
    for role in REFERENCES:
        path = existing_file(root / (role + "-proof.json"))
        demand(sha(path) == info["proofs_sha256"][role], f"{role}: campaign proof changed")
        proofs[role] = read_json(path)
        demand(exact_json(proofs[role]["provenance"], plan["roles"][role]) and
               sha(path) == info["proofs_sha256"][role], f"{role}: frozen role proof changed")
    return info, plan, proofs


def progress(shards: Shards, proof: dict) -> list[str]:
    done, actual = shards.inspect()
    if done:
        # Engine/version/device/kernel/map evidence must also match the qualifying smoke.
        expected = proof["execution"]
        demand(all(k in actual and exact_json(actual[k], value) for k, value in expected.items()),
               f"{shards.role}: completed shard runtime is not the qualified smoke runtime")
        profile = proof["profile"]
        effective = ({"gpu_memory_utilization": profile["gpu_util"]} if shards.role == "external" else
                     {"gpu_memory": f"{profile['gpu_gib']}GiB", "cpu_memory": f"{profile['cpu_gib']}GiB",
                      "allow_cpu_only": False, "tensor_offload": False})
        demand(all(k in actual and exact_json(actual[k], value) for k, value in effective.items()),
               f"{shards.role}: captured resource/offload policy differs from preregistration")
    return done


def next_command(a, info, plan, proofs) -> dict:
    root = a.campaign.resolve(strict=True)
    common = ["--plan", str(root / "plan.json"), "--expect-plan-sha256", a.plan_sha256]
    if a.role == "candidate":
        demand(not a.case and a.max_cases is None, "native scores every frozen case once resident")
        name = a.native_run
        demand(re.fullmatch(r"native-[a-z0-9][a-z0-9-]{0,47}", name) is not None, "invalid fresh native run name")
        work = root / name
        demand(not work.exists() and not work.is_symlink(), "retry candidate only in a new native-* directory")
        demand(exact_json(info["native_code_sha256"], hashes(NATIVE_INTERPRETER_FILES)), "native batch code changed")
        n = info["native"]
        artifact, conversion, exporter = map(Path, (n["artifact"], n["conversion"], n["exporter"]))
        aid, _ = artifact_proof(artifact, conversion)
        demand(aid == plan["native_build"]["artifact_container_id"], "native artifact was replaced")
        pinned_plan(root / "plan.json", a.plan_sha256, exporter, conversion, n["source_revision"])
        demand(10 <= a.native_timeout <= 3600, "invalid native timeout")
        argv = [sys.executable, "-B", str(HERE / "infernix_dense_batch.py"), *common,
                "--exporter", str(exporter), "--artifact", str(artifact), "--verified-manifest", str(conversion),
                "--source-revision", n["source_revision"], "--timeout", str(a.native_timeout),
                "--output-directory", str(work)]
        return {"state": "ready-under-independent-gpu-lease", "argv": argv, "env": {},
                "cases": [c["case"] for c in plan["cases"]], "output": str(work / "candidate.json")}

    proof = proofs[a.role]
    p = proof["profile"]
    receipt = Path(proof["receipt"])
    checked_proof(proof, receipt, a.role)
    git_clean(Path(proof["checkout"]), ENGINE[a.role][1])
    _, digest = check_snapshot(Path(proof["model"]), receipt, ENGINE[a.role][2])
    demand(digest == proof["provenance"]["weights_manifest_sha256"], "capture-host receipt changed")
    python = Path(proof["python"])
    demand(python.is_absolute() and python.is_file(), "locate the exact reference venv on its capture host")
    demand(a.native_run == "native-01", "--native-run is candidate only")
    shards = Shards(root / (a.role + "-shards"), plan, a.plan_sha256, a.role)
    done = progress(shards, proof)
    limit = 1 if a.max_cases is None else a.max_cases
    demand(1 <= limit <= len(shards.names) and len(a.case) == len(set(a.case)) and
           set(a.case) <= set(shards.names), "invalid frozen lease case selection")
    cases = [n for n in shards.names if n not in done and (not a.case or n in a.case)][:limit]
    if not cases:
        return {"state": "no-pending-requested-cases", "complete": done, "argv": None}
    env = dict(OFFLINE)
    if a.role == "external":
        env.update(VLLM_USE_FLASHINFER_SAMPLER="0", VLLM_NO_USAGE_STATS="1",
                   VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_ALLOW_INSECURE_SERIALIZATION="0",
                   DO_NOT_TRACK="1")
        flags = ["--vllm-max-batched-tokens", str(p["batch_tokens"]), "--gpu-memory-utilization", str(p["gpu_util"])]
    else:
        flags = ["--hf-text-resident-layers", str(p["resident"]), "--gpu-memory", f"{p['gpu_gib']}GiB",
                 "--cpu-memory", f"{p['cpu_gib']}GiB"]
    argv = [str(python), "-B", str(HERE / "capture_dense_reference.py"), "capture", "--role", a.role,
            "--receipt", proof["receipt"], "--model", proof["model"], "--engine-checkout", proof["checkout"],
            *flags, *common, "--shard-dir", str(shards.root), "--max-cases", str(len(cases))]
    for case in cases:
        argv.extend(("--case", case))
    return {"state": "ready-under-independent-gpu-lease", "argv": argv, "env": env, "cases": cases, "complete": done}


def check_candidate(root: Path, candidate: Path, plan: dict, expected: str) -> Path:
    candidate = existing_file(candidate)
    demand(candidate.parent.parent == root.resolve() and candidate.name == "candidate.json" and
           re.fullmatch(r"native-[a-z0-9][a-z0-9-]{0,47}", candidate.parent.name) is not None,
           "choose the explicit sealed candidate in a campaign native-* directory")
    meta, dense = open_capture(candidate, "candidate", plan, expected, validate_plan(plan))
    del dense
    receipt = read_json(existing_file(candidate.parent / "capture.receipt.json"))
    demand(receipt.get("status") == "capture-complete" and receipt.get("quality_pass") is False and
           receipt.get("resident_model_loads") == 1 and receipt.get("capture_sha256") == sha(candidate) and
           receipt.get("logits_sha256") == meta["logits_sha256"] and
           exact_json(receipt.get("native_build"), plan["native_build"]),
           "candidate did not complete through the bound single-resident batch runner")
    return candidate


def finish(root: Path, plan: dict, expected: str, proofs: dict, candidate: Path) -> dict:
    shards = {r: Shards(root / (r + "-shards"), plan, expected, r) for r in REFERENCES}
    for r, s in shards.items():
        done = progress(s, proofs[r])
        demand(done == list(s.names), f"{r}: pending cases: " + ", ".join(n for n in s.names if n not in done))
    candidate = check_candidate(root, candidate, plan, expected)
    dest = root / "result"
    demand(not dest.exists() and not dest.is_symlink(), "refusing to replace the final result")
    with TemporaryDirectory(prefix=".finalize-", dir=root) as tmp:
        staging = Path(tmp) / "result"
        staging.mkdir()
        inputs = {"candidate": candidate, **{r: staging / (r + ".json") for r in REFERENCES}}
        for r in REFERENCES:
            shards[r].assemble(inputs[r])
        result = evaluate(root / "plan.json", expected, inputs)
        write_json(staging / "quality.json", result)
        staging.rename(dest)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    pr = sub.add_parser("prove-reference")
    pr.add_argument("--role", choices=REFERENCES, required=True)
    for key in ("model", "receipt", "checkout", "smoke", "out"):
        pr.add_argument("--" + key, type=Path, required=True)
    pr.add_argument("--batch-tokens", type=int, default=2400)
    pr.add_argument("--gpu-util", type=float, default=.90)
    pr.add_argument("--resident", type=int, default=20)
    pr.add_argument("--gpu-gib", type=int, default=24)
    pr.add_argument("--cpu-gib", type=int, default=40)
    f = sub.add_parser("freeze")
    for key in ("campaign", "suite", "external-proof", "gold-proof", "external-receipt", "gold-receipt",
                "exporter", "artifact", "conversion", "native-route-receipt"):
        f.add_argument("--" + key, type=Path, required=True)
    for key in ("expect-exporter-sha256", "source-revision", "variant", "cuda-device"):
        f.add_argument("--" + key, required=True)
    for action in ("status", "next", "finish"):
        x = sub.add_parser(action)
        x.add_argument("--campaign", type=Path, required=True)
        x.add_argument("--plan-sha256", required=True)
        x.add_argument("--campaign-sha256", required=True)
        if action == "next":
            x.add_argument("--role", choices=("candidate", *REFERENCES), required=True)
            x.add_argument("--case", action="append", default=[])
            x.add_argument("--max-cases", type=int)
            x.add_argument("--native-run", default="native-01")
            x.add_argument("--native-timeout", default=900, type=int)
        if action in ("status", "finish"):
            x.add_argument("--candidate", type=Path, required=(action == "finish"))
    a = parser.parse_args(argv)
    try:
        if a.action == "prove-reference":
            p = profile(a.role, a.batch_tokens, a.gpu_util, a.resident, a.gpu_gib, a.cpu_gib)
            proof = make_proof(a.role, p, a.model, a.receipt, a.checkout, a.smoke, sys.executable)
            write_json(a.out, proof)
            result = {"role": a.role, "proof_sha256": sha(a.out), "quality_pass": None}
        elif a.action == "freeze":
            result = freeze(a)
        else:
            info, plan, proofs = campaign(a.campaign, a.plan_sha256, a.campaign_sha256)
            if a.action == "next":
                result = next_command(a, info, plan, proofs)
            elif a.action == "finish":
                result = finish(a.campaign, plan, a.plan_sha256, proofs, a.candidate)
                print(json.dumps({"status": result["status"], "quality_pass": result["quality_pass"],
                                  "report": str(a.campaign / "result" / "quality.json")}))
                return 0 if result["quality_pass"] else 2
            else:
                result = {"quality_pass": None}
                for role in REFERENCES:
                    shards = Shards(a.campaign / (role + "-shards"), plan, a.plan_sha256, role)
                    done = progress(shards, proofs[role])
                    result[role] = {"complete": done, "pending": [c for c in shards.names if c not in done]}
                result["candidate"] = "not-selected"
                if a.candidate is not None:
                    check_candidate(a.campaign, a.candidate, plan, a.plan_sha256)
                    result["candidate"] = "dense-capture-validated"
        print(json.dumps(result, sort_keys=True))
        return 0
    except (OSError, ValueError, AttributeError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
