"""Capture full post-model logits from independently pinned Muse implementations.

Install the selected external inference engine separately. This file does not
install packages, download snapshots, change the source checkout or score a row
whose identity, vocabulary, or native FP32 stage cannot be verified.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
import json
import platform
import math
import re
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, Iterator

import numpy as np

# Support both the documented standalone invocation and repository package imports.
if __package__:
    from .dense_reference_shards import Shards, load_plan
    from .bf16_gold_placement import audit_model, explicit_placement
    from .causal_alignment_probe import POLICIES, reference_proof
    from .dense_quality_gate import (
        BOS, CAP, CAPTURE_SCHEMA, CONTEXT, SEMANTICS, VOCAB, ContractError, demand,
        ids_sha, is_sha, read_json, sha, validate_plan, write_json,
    )
else:
    from dense_reference_shards import Shards, load_plan
    from bf16_gold_placement import audit_model, explicit_placement
    from causal_alignment_probe import POLICIES, reference_proof
    from dense_quality_gate import (
        BOS, CAP, CAPTURE_SCHEMA, CONTEXT, SEMANTICS, VOCAB, ContractError, demand,
        ids_sha, is_sha, read_json, sha, validate_plan, write_json,
    )

VLLM_REV = "9a768a06047ee64ea7c9b8598d4f3c67e3174162"
HF_REV = "db29288bb61f29535a855fa8611cf7c6d4b2c74e"
VLLM_ROUTE = "vllm-pinned-cutlass-w4a4-marlin-w4a16-bf16-kv-raw-logits"
HF_ROUTE = "transformers-pinned-bf16-eager-selective-logits"
FORMAT = "le-f32-row-major-all-vocab"
ARTIFACT = "muse-official-weight-verification.v1"
SMOKE_SCHEMA = "muse-dense-reference-smoke.v1"
SMOKE_IDS = [BOS, 517, 532, 700, 986, 3000, 1024, 958, 625, 765, 523, 230, 771]
SMOKE_TEACHER = 12  # the 13th token is held out; the model receives exactly 12.

ENGINE = {
    "external": ("vllm", VLLM_REV, "nvfp4", VLLM_ROUTE,
                 "official mixed ModelOpt; CUTLASS W4A4 MLP and Marlin W4A16; BF16 KV; TP1; no speculation",
                 "native model output multiplier then tanh cap; vLLM raw_logits; FP32 ID order"),
    "gold": ("transformers", HF_REV, "bf16", HF_ROUTE,
             "official BF16 parameters and eager attention; inference; no speculation",
             "native model output multiplier then tanh cap; selective head; cast transport only to FP32"),
}


def source_pin(precision: str) -> dict[str, Any]:
    return read_json(Path(__file__).with_name("muse_reference_pins.json"))[precision]


def fingerprint_file(model: Path, name: str, expected: dict[str, Any]) -> dict[str, Any]:
    p = model / name
    before = p.stat()
    demand(p.is_file() and before.st_size == expected["bytes"], f"{name}: wrong official byte count")
    digest = sha(p)
    after = p.stat()
    demand(stat_data(before) == stat_data(after), f"{name}: file changed while hashing")
    demand(digest == expected["sha256"], f"{name}: official SHA-256 mismatch")
    return stat_data(after)


def stat_data(stat) -> dict[str, int]:
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns,
            "file_id": stat.st_ino, "device": stat.st_dev}


def verify_source(model: Path, precision: str, receipt: Path) -> None:
    model = model.resolve(strict=True)
    pin = source_pin(precision)
    demand(not receipt.exists(), "refusing to overwrite a source receipt")
    demand(known_weight_files(model) == pinned_weight_files(pin), "unexpected or missing model shards")
    stats = {}
    for name, expected in pin["files"].items():
        stats[name] = fingerprint_file(model, name, expected)
        print(f"verified {name}", file=sys.stderr, flush=True)
    write_json(receipt, {"schema": ARTIFACT, "snapshot": pin, "model": str(model), "stats": stats})


def known_weight_files(model: Path) -> set[str]:
    return {p.name for p in model.iterdir() if p.suffix in (".safetensors", ".bin")}


def pinned_weight_files(pin: dict[str, Any]) -> set[str]:
    return {name for name in pin["files"] if name.endswith(".safetensors")}


def check_snapshot(model: Path, receipt: Path, precision: str, *, hash_metadata: bool = True) -> tuple[dict[str, Any], str]:
    pin = source_pin(precision)
    raw = receipt.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    r = read_json(receipt)
    demand(sha(receipt) == digest, "weight receipt changed while reading")
    demand(r.get("schema") == ARTIFACT and r.get("snapshot") == pin, "not a verified official source receipt")
    demand(r.get("model") == str(model.resolve(strict=True)), "weight receipt is for another local directory")
    demand(known_weight_files(model) == pinned_weight_files(pin), "unexpected or missing model shards")
    demand(set(r.get("stats", {})) == set(pin["files"]), "incomplete weight receipt")
    for name, source in pin["files"].items():
        p = model / name
        st = stat_data(p.stat())
        demand(st == r["stats"][name] and st["bytes"] == source["bytes"],
               f"{name}: source changed; re-run verify-source")
        # Metadata is small (including the tokenizer). Recheck bytes each run.
        if hash_metadata and not name.endswith(".safetensors"):
            demand(sha(p) == source["sha256"], f"{name}: pinned metadata SHA changed")
    return pin, digest


def observable_provenance(role: str, pin: dict[str, Any], receipt_hash: str, prefix_cache: bool = False,
                          hf_text_resident_layers: int | None = None,
                          vllm_max_batched_tokens: int | None = None) -> dict[str, str]:
    engine, rev, precision, route, arithmetic, logits = ENGINE[role]
    if prefix_cache:
        demand(role == "external", "prefix-cache applies only to the separate vLLM profile")
        route += "-prefix-reuse"
    if vllm_max_batched_tokens is not None:
        demand(role == "external" and 1 <= vllm_max_batched_tokens <= CONTEXT,
               "vLLM batch-token override requires the external role and 1..4096 tokens")
        route += f"-batch{vllm_max_batched_tokens}"
    if hf_text_resident_layers is not None:
        demand(role=="gold" and 1<=hf_text_resident_layers<52,
               "explicit BF16 CUDA placement is a gold-only route with 1..51 resident layers")
        route += f"-cuda0-text-resident-{hf_text_resident_layers}"
        arithmetic += "; text only resident on CUDA; remaining text staged from CPU for eager CUDA execution"
    return {"engine": engine, "source_revision": rev, "weights_precision": precision,
            "weights_repo": pin["repo"], "weights_revision": pin["revision"],
            "weights_manifest_sha256": receipt_hash, "route": route, "arithmetic": arithmetic,
            "logit_arithmetic": logits}


def exact_checkout(module: Any, repo: Path, revision: str) -> None:
    repo = repo.resolve(strict=True)
    root = Path(subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--show-toplevel"],
                                       text=True).strip()).resolve(strict=True)
    module_path = Path(module.__file__).resolve(strict=True)
    demand(root == repo and module_path.is_relative_to(root),
           "imported engine is not the specified editable source checkout")
    ref = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    demand(ref == revision, f"wrong source checkout: {ref}; expected {revision}")
    status = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                                     text=True)
    demand(not status, "tracked external engine source differs from pinned commit")


def validate_logits(values: Any, rows: int) -> np.ndarray:
    out = np.asarray(values, dtype="<f4", order="C")
    demand(out.shape == (rows, VOCAB), "logit matrix is not full official-vocabulary FP32")
    demand(bool(np.isfinite(out).all()), "masked, NaN or infinite logits")
    demand(bool((np.abs(out) <= CAP).all()), "logits are not in the official 20-cap interval")
    return out


def reconstruct(values: Any, vocab: int = VOCAB) -> np.ndarray:
    """Restore raw sampler values in exact token-ID order, not score-sort order."""
    if isinstance(values, Mapping):
        items = values.items()
    else:
        demand(isinstance(values, (list, tuple)), "no raw vocabulary values returned")
        items = values
    out = np.empty(vocab, dtype="<f4")
    seen = np.zeros(vocab, dtype=np.bool_)
    seen_count = 0
    for token, item in items:
        demand(type(token) is int and 0 <= token < vocab and not seen[token],
               "duplicate or invalid token ID in dense raw-logits transport")
        seen[token] = True
        number = getattr(item, "logprob", item)
        demand(isinstance(number, (int, float)) and type(number) is not bool and
               math.isfinite(number) and abs(number) <= CAP, "non-finite, masked or uncapped raw logit")
        out[token] = number
        seen_count += 1
    demand(seen_count == vocab, "missing vocabulary IDs; will not fall back to top-k or logprobs")
    return out


def vllm_rows(engine, params, ids: list[int], targets: list[int]) -> Iterator[np.ndarray]:
    for t in targets:
        prefix = ids[:t]
        result = engine.generate([{"prompt_token_ids": list(prefix)}], params, use_tqdm=False)
        demand(len(result) == 1 and list(result[0].prompt_token_ids) == prefix,
               f"teacher {t}: vLLM did not run the frozen exact prefix")
        completions = result[0].outputs
        demand(len(completions) == 1 and len(completions[0].token_ids) == 1,
               f"teacher {t}: expected one generated position for raw capture")
        packed = completions[0].logprobs
        demand(packed is not None and len(packed) == 1, f"teacher {t}: missing raw sampler row")
        yield reconstruct(packed[0])



def list_mlp_kernels(model) -> dict[str, str]:
    # This callback only reads Python metadata on the worker; it does not
    # move parameters, mutate the model, or launch any computation.
    selected = {}
    for name, module in model.named_modules():
        if re.search(r"(?:^|\.)layers\.\d+\.mlp\.(?:gate_up_proj|gate_proj|up_proj|down_proj)$", name):
            quant = getattr(module, "quant_method", None)
            kernel = getattr(quant, "kernel", None)
            selected[name] = type(kernel).__name__ if kernel is not None else "no-kernel"
    return selected


def check_mlp_kernels(kernels: dict[str, str], exact_backend: str | None = None) -> None:
    native = {"FlashInferCutlassNvFp4LinearKernel", "FlashInferB12xNvFp4LinearKernel",
              "CutlassNvFp4LinearKernel", "FlashInferCudnnNvFp4LinearKernel",
              "B12xNvFp4LinearKernel", "FlashInferCuteDslNvFp4LinearKernel"}
    if exact_backend is not None:
        demand(exact_backend in native, 'unsupported explicit native MLP kernel')
        native = {exact_backend}
    layers = {}
    for name, chosen in kernels.items():
        matched = re.search(r"(?:^|\.)layers\.(\d+)\.mlp\.(\w+)$", name)
        demand(matched is not None and chosen in native,
               f"unexpected W4A4 MLP backend {name}: {chosen}; refusing weight-only or emulation fallback")
        assert matched is not None
        layers.setdefault(int(matched[1]), set()).add(matched[2])
    demand(set(layers) == set(range(52)) and all(v in ({"gate_up_proj", "down_proj"},
           {"gate_proj", "up_proj", "down_proj"}) for v in layers.values()),
           "did not observe complete official W4A4 MLP topology (52 layers)")


def make_vllm(args) -> tuple[Callable, dict]:
    import torch
    import vllm
    exact_checkout(vllm, args.engine_checkout, VLLM_REV)
    demand(torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (12, 0),
           "reference NVFP4 runner requires a qualified SM120 CUDA device")
    batch_tokens = args.vllm_max_batched_tokens or CONTEXT
    # Pin the score stage at the engine level; no generic HTTP or logprobs fallback.
    engine = vllm.LLM(model=str(args.model), tokenizer=str(args.model),
                      tensor_parallel_size=1, language_model_only=True, dtype="bfloat16",
                      max_model_len=CONTEXT, max_num_seqs=1, max_logprobs=-1,
                      logprobs_mode="raw_logits", max_num_batched_tokens=batch_tokens,
                      enable_chunked_prefill=True,
                      enable_prefix_caching=args.prefix_cache, enforce_eager=True,
                      gpu_memory_utilization=args.gpu_memory_utilization, kv_cache_dtype="auto",
                      kernel_config={"linear_backend_per_quant": {"nvfp4_w4a4": "cutlass",
                                                                 "nvfp4_w4a16": "marlin"}},
                      trust_remote_code=False)
    engine_config = engine.llm_engine.vllm_config
    scheduler = engine_config.scheduler_config
    demand(scheduler.max_num_batched_tokens == batch_tokens and scheduler.max_num_seqs == 1
           and engine_config.model_config.max_model_len == CONTEXT,
           "vLLM effective profiling batch or context differs from the declared route")
    selections = engine.apply_model(list_mlp_kernels)
    demand(len(selections) == 1, "expected one independent TP1 engine worker")
    check_mlp_kernels(selections[0], exact_backend="CutlassNvFp4LinearKernel")
    params = vllm.SamplingParams(n=1, temperature=0.0, max_tokens=1, logprobs=-1,
                                 prompt_logprobs=None, detokenize=False, flat_logprobs=False)
    free, total = torch.cuda.mem_get_info(0)
    actual = {"engine_version": vllm.__version__, "torch_version": str(torch.__version__),
              "cuda_runtime": torch.version.cuda, "device": torch.cuda.get_device_name(0),
              "max_num_batched_tokens": batch_tokens, "max_model_len": CONTEXT,
              "free_after_load_bytes": free, "device_total_bytes": total,
              "vllm_mlp_kernels": selections[0], "prefix_cache": args.prefix_cache,
              "compute_capability": list(torch.cuda.get_device_capability(0)),
              "torch_cpu_threads": torch.get_num_threads()}
    return (lambda ids, positions: vllm_rows(engine, params, ids, positions)), actual


def make_hf(args) -> tuple[Callable, dict]:
    import accelerate
    import torch
    import transformers
    exact_checkout(transformers, args.engine_checkout, HF_REV)
    demand(not args.prefix_cache, "selective Transformers route does not use model KV replay")
    demand(args.gpu_memory or args.allow_cpu_only,
           "BF16 requires an explicit CUDA budget or --allow-cpu-only after checking available RAM")
    limits = {"cpu": args.cpu_memory}
    if args.gpu_memory:
        demand(torch.cuda.is_available(), "no GPU for requested Transformers memory map")
        limits[0] = args.gpu_memory
    placement = None
    selected_map = "balanced" if args.gpu_memory else {"": "cpu"}
    if args.hf_text_resident_layers is not None:
        from accelerate.utils.modeling import convert_file_size_to_int
        import psutil
        demand(args.gpu_memory and not args.allow_cpu_only and not args.offload_dir,
               "explicit BF16 CUDA placement needs a GPU budget and no CPU-only fallback or disk offload")
        free_gpu,_ = torch.cuda.mem_get_info(0)
        placement = explicit_placement(args.hf_text_resident_layers,
                                       convert_file_size_to_int(args.gpu_memory),
                                       convert_file_size_to_int(args.cpu_memory),
                                       free_gpu, psutil.virtual_memory().available)
        selected_map = placement.device_map
    kwargs = dict(dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False,
                  attn_implementation="eager", use_kernels=False, device_map=selected_map,
                  max_memory=limits, output_loading_info=True)
    if args.offload_dir:
        kwargs["offload_folder"] = str(args.offload_dir)
    model, loading = transformers.MuseGlimmerForConditionalGeneration.from_pretrained(str(args.model), **kwargs)
    demand(all(not loading.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")),
           "BF16 gold requires exact stock full-checkpoint loading without missing, extra, or mismatched tensors")
    model.eval()
    audit = audit_model(model,placement)
    embedding = model.get_input_embeddings().weight
    candidate = embedding.device
    if candidate.type == "meta":
        # Accelerate may store the embedding off-device; its dispatch entry
        # device for a mixed CPU/GPU map is the first available GPU.
        candidate = torch.device("cuda:0" if args.gpu_memory else "cpu")

    def run(ids, positions, *, full_context=False):
        with torch.inference_mode():
            # Score the last teacher from its prefix, not from that token or
            # unused suffix. Other requested positions are causal in this pass.
            used_ids = ids if full_context else ids[:positions[-1]]
            input_ids = torch.tensor([used_ids], dtype=torch.long, device=candidate)
            keep = torch.tensor([t - 1 for t in positions], dtype=torch.long, device=candidate)
            result = model(input_ids=input_ids, use_cache=False, logits_to_keep=keep)
            demand(result.logits.dtype==torch.bfloat16, "gold model emitted non-BF16 values before FP32 transport")
            if placement is not None:
                demand(result.logits.device == torch.device("cuda:0"), "explicit BF16 gold did not return CUDA logits")
            demand(tuple(result.logits.shape) == (1, len(positions), VOCAB),
                   "Transformers ignored selective logits_to_keep or returned wrong shape")
            yield from validate_logits(result.logits[0].float().cpu().numpy(), len(positions))
    actual = {**audit, "engine_version": transformers.__version__, "torch_version": str(torch.__version__),
              "accelerate_version": accelerate.__version__,
              "text_resident_weight_bytes": placement.resident_bytes if placement is not None else None,
              "cpu_storage_weight_bytes": placement.cpu_bytes if placement is not None else None,
              "cuda_runtime": torch.version.cuda,
              "device_map": {str(k): str(v) for k,v in model.hf_device_map.items()},
              "compute_capability": list(torch.cuda.get_device_capability(0)) if args.gpu_memory else None,
              "device": torch.cuda.get_device_name(0) if args.gpu_memory else "cpu",
              "torch_cpu_threads": torch.get_num_threads()}
    return run, actual


def write_capture(out: Path, plan_hash: str, plan: dict, role: str, provenance: dict,
                  score: Callable, *, smoke: bool = False, execution: dict | None = None) -> None:
    bin_path = out.with_suffix(".f32")
    demand(out.suffix == ".json" and not out.exists() and not bin_path.exists(),
           "capture must be a new .json with a new sibling .f32")
    if smoke:
        cases = [{"case": "reference-smoke-13", "ids": SMOKE_IDS,
                  "ids_sha256": ids_sha(SMOKE_IDS), "teacher_indices": [SMOKE_TEACHER]}]
        schema = SMOKE_SCHEMA
        rows = [{"case": cases[0]["case"], "ids_sha256": cases[0]["ids_sha256"],
                 "teacher_index": SMOKE_TEACHER, "teacher_id": SMOKE_IDS[SMOKE_TEACHER]}]
    else:
        rows = validate_plan(plan)
        cases = plan["cases"]
        schema = CAPTURE_SCHEMA
    h = hashlib.sha256()
    bytes_created = False
    meta_created = False
    try:
        with bin_path.open("xb") as dst:
            bytes_created = True
            for case in cases:
                targets = case["teacher_indices"]
                actual = score(list(case["ids"]), list(targets))
                for row, _ in zip(actual, targets, strict=True):
                    serialized = validate_logits(np.asarray(row)[None, :], 1).tobytes()
                    h.update(serialized)
                    dst.write(serialized)
                print(f"captured {case['case']} ({len(targets)} matched positions)", file=sys.stderr, flush=True)
        demand(bin_path.stat().st_size == len(rows) * VOCAB * 4, "incomplete logits capture")
        result = {"schema": schema, "role": role, "semantics": SEMANTICS, "provenance": provenance,
                  "format": FORMAT, "rows": rows, "logits_file": bin_path.name, "logits_sha256": h.hexdigest()}
        if execution is not None:
            result["observed_execution"] = execution
        if not smoke:
            result["plan_sha256"] = plan_hash
        else:
            result["smoke_prompt_ids"] = SMOKE_IDS
        # Keep the sidecar unpublished until every requested row is verified.
        with out.open("x", encoding="utf-8", newline="\n") as f:
            meta_created = True
            import json
            json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
    except BaseException:
        if bytes_created:
            bin_path.unlink(missing_ok=True)
        if meta_created:
            out.unlink(missing_ok=True)
        raise


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_subparsers(dest="mode", required=True)
    verify = modes.add_parser("verify-source")
    verify.add_argument("--precision", required=True, choices=("nvfp4", "bf16"))
    verify.add_argument("--model", type=Path, required=True)
    verify.add_argument("--receipt", type=Path, required=True)
    describe = modes.add_parser("provenance", help="print the role declaration to freeze in the plan")
    capture = modes.add_parser("capture", help="write all preregistered rows (or one 13-token smoke row)")
    for p in (describe, capture):
        p.add_argument("--role", choices=ENGINE, required=True)
        p.add_argument("--model", type=Path, required=True)
        p.add_argument("--receipt", type=Path, required=True)
        p.add_argument("--hf-text-resident-layers", type=int, help="gold only: pin first N BF16 decoder layers on CUDA0")
        p.add_argument("--vllm-max-batched-tokens", type=int,
                       help="external only: bound prefill profiling while keeping the 4096 context")
        p.add_argument("--prefix-cache", action="store_true",
                       help="separate vLLM prefix-reuse profile; qualify overlap against cold score")
    capture.add_argument("--engine-checkout", type=Path, required=True)
    destination = capture.add_mutually_exclusive_group(required=True)
    destination.add_argument("--out", type=Path)
    destination.add_argument("--shard-dir", type=Path, help="commit complete frozen cases independently across cold leases")
    capture.add_argument("--case", action="append", default=[], help="optional frozen case name (repeatable; original order)")
    capture.add_argument("--max-cases", type=int, help="limit new complete cases to attempt in this lease")
    capture.add_argument("--plan", type=Path)
    capture.add_argument("--expect-plan-sha256")
    capture.add_argument("--smoke", action="store_true")
    capture.add_argument("--causal-proof", choices=POLICIES, help="smoke only; prove teacher alignment before capture")
    capture.add_argument("--gpu-memory-utilization", type=float, default=0.72)
    capture.add_argument("--cpu-memory", default="40GiB")
    capture.add_argument("--allow-cpu-only", action="store_true")
    capture.add_argument("--gpu-memory", default=None, help="Transformers BF16 GPU budget, e.g. 24GiB")
    capture.add_argument("--offload-dir", type=Path)
    status = modes.add_parser("shard-status",help="verify completed shard identity/digests without loading a model")
    assemble = modes.add_parser("assemble-shards",help="assemble all frozen cases into the ordinary dense capture format")
    for p in (status,assemble):
        p.add_argument("--role",choices=ENGINE,required=True)
        p.add_argument("--plan",type=Path,required=True)
        p.add_argument("--expect-plan-sha256",required=True)
        p.add_argument("--shard-dir",type=Path,required=True)
    assemble.add_argument("--out",type=Path,required=True)
    args = ap.parse_args(argv)
    try:
        if args.mode in ("shard-status","assemble-shards"):
            plan=load_plan(args.plan,args.expect_plan_sha256)
            shards=Shards(args.shard_dir,plan,args.expect_plan_sha256,args.role)
            if args.mode=="assemble-shards":
                shards.assemble(args.out)
            else:
                done,_=shards.inspect()
                print(json.dumps({"role":args.role,"complete":done,"pending":[c for c in shards.names if c not in done]}))
            return 0
        if args.mode == "verify-source":
            verify_source(args.model, args.precision, args.receipt)
        else:
            args.model = args.model.resolve(strict=True)
            pin, digest = check_snapshot(args.model, args.receipt, ENGINE[args.role][2])
            provenance = observable_provenance(args.role, pin, digest, args.prefix_cache,
                                               args.hf_text_resident_layers, args.vllm_max_batched_tokens)
            if args.mode == "provenance":
                print(json.dumps(provenance, indent=2, sort_keys=True))
                return 0
            if args.shard_dir is None:
                demand(not args.case and args.max_cases is None,"case selection applies only to case-sharded capture")
                demand(args.out.suffix == ".json" and not args.out.exists() and not args.out.with_suffix(".f32").exists(),
                       "capture needs a new .json and .f32 before engine startup")
            else:
                demand(not args.smoke and not args.prefix_cache,
                       "resumable shards require a frozen non-smoke cold route (no cross-lease prefix-cache history)")
            demand(args.causal_proof is None or args.smoke, "causal proof is only a standalone smoke diagnostic")
            demand(args.causal_proof != "bf16-shape-1ulp" or args.role == "gold",
                   "only HF gold accepts the predeclared BF16 shape-ULP control")
            plan = {}
            if args.smoke:
                demand(args.plan is None and args.expect_plan_sha256 is None,
                       "a smoke capture cannot satisfy or modify a frozen plan")
            else:
                demand(args.plan is not None,"a held-out capture must use its frozen plan")
                plan = load_plan(args.plan,args.expect_plan_sha256)
                demand(plan["roles"][args.role] == provenance, "actual role provenance differs from frozen plan")
            if args.role == "external":
                longest = SMOKE_TEACHER if args.smoke else max(
                    max(c["teacher_indices"]) for c in plan["cases"])
                demand((args.vllm_max_batched_tokens or CONTEXT) >= longest + 1,
                       "vLLM batch-token policy would split a preregistered scoring prefix")
            demand(0.56 <= args.gpu_memory_utilization <= .9, "explicit vLLM memory cap must be between .56 and .9")
            shards=None
            if args.shard_dir is not None:
                shards=Shards(args.shard_dir,plan,args.expect_plan_sha256,args.role)
                limit=len(plan["cases"]) if args.max_cases is None else args.max_cases
                chosen,prior=shards.pending(args.case,limit)
                if not chosen:
                    print("No pending requested cases; no engine loaded.")
                    return 0
                print("This lease: "+", ".join(c["case"] for c in chosen),file=sys.stderr,flush=True)
            score, execution = make_vllm(args) if args.role == "external" else make_hf(args)
            if shards is not None:
                # Free capacity varies across stopped processes; effective numeric backend, device,
                # software stack and all resource-policy settings that can alter placement must not.
                identity={k:v for k,v in execution.items() if k != "free_after_load_bytes"}
                identity.update({"platform":platform.machine(),"python":platform.python_version(),
                                 "gpu_memory_utilization":args.gpu_memory_utilization,"gpu_memory":args.gpu_memory,
                                 "cpu_memory":args.cpu_memory,"allow_cpu_only":args.allow_cpu_only,
                                 "tensor_offload":args.offload_dir is not None})
                def recheck():
                    _, current=check_snapshot(args.model,args.receipt,ENGINE[args.role][2],hash_metadata=False)
                    demand(current==digest,"verified official receipt changed within the lease")
                    demand(sha(args.plan)==args.expect_plan_sha256,"frozen plan changed during lease")
                shards.capture(chosen,prior,identity,score,validate_logits,recheck=recheck)
                return 0
            if args.causal_proof:
                execution["causal_alignment"] = reference_proof(score,args.role,args.causal_proof)
            write_capture(args.out, args.expect_plan_sha256, plan, args.role, provenance, score,
                          smoke=args.smoke, execution=execution)
        return 0
    except (ContractError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
