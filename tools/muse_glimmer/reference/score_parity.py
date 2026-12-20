"""Independent Muse Glimmer target scoring capture and sparse replay.

The vLLM path is explicit, needs a local prepared CUDA environment, and runs
the full released 30B checkpoint. No downloads, package installs, remote
model code or Infernix wheel are used. Metadata-only and synthetic replay
do not claim full-checkpoint or official-device parity.

Pinned public software:
  vLLM 9a768a06047ee64ea7c9b8598d4f3c67e3174162:
    vllm/model_executor/models/muse_glimmer.py, vllm/sampling_params.py,
    vllm/outputs.py. Native NVFP4 kernels chosen by the installed backend.
  ExecuTorch 3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574:
    examples/models/muse-glimmer/model/model.py, extension/llm/export/nvfp4.py.
    Imported dense scores are labelled as an external capture, not executed
    or certified by this harness. Its FP32 output transform is distinct.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .source_census import check_config, digest, unique_json
from .text_oracle import bf16, transform_logits
from .nvfp4_projection import NVFP4_CONFIG_SHA, NVFP4_INDEX_SHA

VLLM = "9a768a06047ee64ea7c9b8598d4f3c67e3174162"
EXECUTORCH = "3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574"
SOURCE_REPO = "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
SOURCE_REVISION = "10be8b0abc62ea899ac715f7d9ad29517b203604"
SCHEMA = "muse-glimmer-scoring-v1"
VOCAB = 202048
MAX_PROMPT = 8193
MAX_ROWS = 48
MAX_TOP = 32
MAX_CANDIDATES = 48
MAX_JSON = 1 << 20
# Complete official public NVFP4 shard receipts (LFS identities).
SHARDS = {
    "model-00001-of-00005.safetensors": (4453729620, "577b775ce43d7b3d25bc5e4ee0e7d816ec7ad5c0c9228e1381c6c8bb4c426ebc"),
    "model-00002-of-00005.safetensors": (4486716256, "902df414111bb503977d1f9b37543d4bd4e97790344dfe4729e61f0952cb383d"),
    "model-00003-of-00005.safetensors": (4486716240, "e7f1b594a42bf44e5777fd34736b5825ce87b7625dbc70d1577d95623d8dfddd"),
    "model-00004-of-00005.safetensors": (2243357852, "8d18a0b35eaf0d2d4a0cb6d1bc4a5b5642e4659ae7e1e5b275006110d1aa8b4b"),
    "model-00005-of-00005.safetensors": (1730909928, "331a47e37b049a1bc10e1c37bcc30ae8558046618ec048a491d5fac7f3fad32b"),
}
RAW_TRANSFORMS = {
    "vllm-bf16": "transformers-eager",
    "executorch-fp32": "executorch-fp32",
}
PRODUCERS = {"vllm-upstream", "executorch-import", "infernix-import", "synthetic-control"}
VLLM_CAPTURE = {
    "score_stage": "post-model-softcap-normalized-logprobs",
    "raw_pre_softcap_logits_exposed": False,
    "decode_selector": "ordinary-greedy-one-token-not-used-for-teacher-scores",
    "prompt_selector": "unpadded-teacher-token-topk-and-explicit-candidates",
    "query_axis": "absolute_input_q_predicts_teacher_q_plus_1",
    "input_dtype": "bfloat16",
    "kv_dtype": "bfloat16-via-auto-with-bfloat16-model",
    "context_layers": {"local": 39, "window": 2048, "global": 13},
}


def _read(path, cap=MAX_JSON):
    with Path(path).open("rb") as f:
        raw = f.read(cap + 1)
    if len(raw) > cap:
        raise ValueError(f"input exceeds the bounded {cap}-byte limit")
    return unique_json(raw)


def _ids(value, label, limit, vocab, *, allow_empty=False):
    if (not isinstance(value, list) or len(value) > limit or (not allow_empty and not value) or
            not all(type(x) is int and 0 <= x < vocab for x in value)):
        raise ValueError(f"invalid {label} IDs or count")
    return value


def normalize_case(obj, vocab=VOCAB):
    if (type(vocab) is not int or not 2 <= vocab <= VOCAB or not isinstance(obj, dict)
            or set(obj) != {"token_ids", "query_positions", "candidates", "top_k"}):
        raise ValueError("expected token_ids, query_positions, candidates, top_k")
    ids = _ids(obj["token_ids"], "prompt", MAX_PROMPT, vocab)
    if len(ids) < 2 or (vocab == VOCAB and any(x in (200091, 200092) for x in ids)):
        raise ValueError("text-only scoring needs at least two text token IDs")
    q = _ids(obj["query_positions"], "query position", MAX_ROWS, len(ids) - 1)
    c = _ids(obj["candidates"], "candidate", MAX_CANDIDATES, vocab, allow_empty=True)
    n = obj["top_k"]
    if q != sorted(set(q)) or len(set(c)) != len(c) or type(n) is not int or not 1 <= n <= min(MAX_TOP, vocab):
        raise ValueError("positions must be sorted and distinct; candidate IDs distinct and top_k bounded")
    return {"token_ids": ids, "query_positions": q, "candidates": c, "top_k": n}


def upstream_metadata(root, verify_shards=False, *, metadata_only=False):
    """Validate exact published config/index and bounded metadata before GPU work."""
    root = Path(root)
    config = (root / "config.json")
    index = (root / "model.safetensors.index.json")
    for path, pin in ((config, NVFP4_CONFIG_SHA), (index, NVFP4_INDEX_SHA)):
        with path.open("rb") as f:
            raw = f.read(MAX_JSON + 1)
        if len(raw) > MAX_JSON or digest(raw) != pin:
            raise ValueError(f"invalid release metadata receipt for {path.name}")
    c = _read(config)
    # Independent pinned source census (architecture and derived numerical identity).
    check_config(c, "nvfp4")
    word_map = _read(index)["weight_map"]
    if not isinstance(word_map, dict) or set(word_map.values()) != set(SHARDS):
        raise ValueError("unexpected pinned checkpoint index shard set")
    for name, (size, sha) in (() if metadata_only else SHARDS.items()):
        path = root / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"missing or truncated official shard {name}")
        if verify_shards:
            with path.open("rb") as f:
                before = os.fstat(f.fileno())
                got = hashlib.file_digest(f, "sha256").hexdigest()
                after = os.fstat(f.fileno())
            if ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                    != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) or got != sha):
                raise ValueError(f"invalid official size/byte identity for {name}")
    return {"repository": SOURCE_REPO, "revision": SOURCE_REVISION,
            "config_sha256": NVFP4_CONFIG_SHA, "index_sha256": NVFP4_INDEX_SHA,
            "shard_identity": ("metadata-only" if metadata_only else
                               "sha256-verified" if verify_shards else "size-checked")}


def _row(q, case, top, lp):
    if len(top) != case["top_k"] or len(set(top)) != len(top):
        raise ValueError("wrong number of top token IDs")
    teacher = case["token_ids"][q + 1]
    ids = sorted({teacher, *case["candidates"], *top})
    if not set(ids) <= lp.keys() or not all(math.isfinite(lp[t]) for t in ids):
        raise ValueError("trace omitted a required score or returned nonfinite scores")
    values = [float(lp[t]) for t in ids]
    if any(p > 1e-6 for p in values):
        raise ValueError("trace expected normalized log probabilities, not raw logits")
    return {"query_position": q, "teacher_id": teacher, "top_ids": top, "scores": list(zip(ids, values))}


def _trace(case, vocab, metadata, rows):
    return {"schema": SCHEMA, "vocab": vocab, "domain": "post-softcap-logprob",
            "case": case, "metadata": metadata, "rows": rows}


def dense_trace(case, logits, *, metadata, transform="post-softcap"):
    logits = np.asarray(logits, dtype=np.float32)
    if logits.ndim != 2:
        raise ValueError("rank-2 dense scoring rows required")
    case = normalize_case(case, logits.shape[1])
    if logits.shape[0] != len(case["query_positions"]) or not np.isfinite(logits).all():
        raise ValueError("dense rows or finite values do not match case")
    if transform in RAW_TRANSFORMS:
        if not np.array_equal(bf16(logits), logits):
            raise ValueError("raw head inputs must be exactly representable BF16 words")
        logits = transform_logits(logits, route=RAW_TRANSFORMS[transform])
    elif transform != "post-softcap":
        raise ValueError("invalid dense arithmetic stage")
    rows = []
    for q, data in zip(case["query_positions"], logits, strict=True):
        # Independent stable FP64 logsumexp. Use id ascending as a reproducible tie-break,
        # then report the actual disagreement with any different upstream tie policy.
        order = np.lexsort((np.arange(len(data), dtype=np.int64), -data))
        top = list(map(int, order[:case["top_k"]]))
        vals = data.astype(np.float64)
        m = np.max(vals)
        denom = m + np.log(np.sum(np.exp(vals - m), dtype=np.float64))
        tokens = {case["token_ids"][q + 1], *case["candidates"], *top}
        rows.append(_row(q, case, top, {t: vals[t] - denom for t in tokens}))
    return _trace(case, logits.shape[1], {**metadata, "dense_transform": transform}, rows)


def _validate(trace):
    if (not isinstance(trace, dict) or trace.get("schema") != SCHEMA
            or trace.get("domain") != "post-softcap-logprob"):
        raise ValueError("unrecognized score trace schema or domain")
    vocab, meta = trace["vocab"], trace["metadata"]
    case = normalize_case(trace["case"], vocab)
    if not isinstance(meta, dict) or meta.get("producer") not in PRODUCERS:
        raise ValueError("unrecognized trace producer")
    if meta["producer"] == "vllm-upstream":
        receipt = meta.get("checkpoint")
        if (vocab != VOCAB or meta.get("runner_revision") != VLLM or not isinstance(receipt, dict) or
                receipt.get("config_sha256") != NVFP4_CONFIG_SHA or receipt.get("index_sha256") != NVFP4_INDEX_SHA or
                receipt.get("repository") != SOURCE_REPO or receipt.get("revision") != SOURCE_REVISION or
                receipt.get("shard_identity") != "sha256-verified" or meta.get("capture_contract") != VLLM_CAPTURE):
            raise ValueError("vLLM trace does not declare the pinned independent runner and checkpoint")
    if meta["producer"] == "executorch-import" and meta.get("runner_revision") != EXECUTORCH:
        raise ValueError("ExecuTorch import lacks the pinned runner revision")
    if len(trace["rows"]) != len(case["query_positions"]):
        raise ValueError("trace omitted position rows")
    for row, q in zip(trace["rows"], case["query_positions"], strict=True):
        top = _ids(row["top_ids"], "top", MAX_TOP, vocab)
        entries = row["scores"]
        lp = {}
        if not isinstance(entries, list) or len(entries) > MAX_TOP + MAX_CANDIDATES + 1:
            raise ValueError("oversized or invalid score row")
        for token, score in entries:
            if type(token) is not int or not 0 <= token < vocab or token in lp or type(score) not in (float, int):
                raise ValueError("malformed or duplicate score token")
            lp[token] = score
        want = _row(q, case, top, lp)
        if (row["query_position"] != want["query_position"] or row["teacher_id"] != want["teacher_id"] or
                len(lp) != len(want["scores"])):
            raise ValueError("misaligned query-to-teacher teacher-forcing trace")
    return case


def compare(reference, candidate):
    a, b = _validate(reference), _validate(candidate)
    if a != b or reference["vocab"] != candidate["vocab"]:
        raise ValueError("score traces used different teacher-forced cases")
    rows = []
    explicit = set(a["candidates"])
    for ar, br in zip(reference["rows"], candidate["rows"], strict=True):
        al, bl = dict(ar["scores"]), dict(br["scores"])
        ids = sorted(explicit | {ar["teacher_id"]})
        deltas = [bl[t] - al[t] for t in ids]
        ak, bk = ar["top_ids"], br["top_ids"]
        rows.append({"query_position": ar["query_position"], "teacher_id": ar["teacher_id"],
                     "teacher_logprob_delta": bl[ar["teacher_id"]] - al[ar["teacher_id"]],
                     "candidate_plus_teacher_comparisons": len(ids),
                     "candidate_plus_teacher_max_abs": max(map(abs, deltas)),
                     "top1_agrees": ak[0] == bk[0], "top1_ref": ak[0], "top1_candidate": bk[0],
                     "topk_overlap": len(set(ak) & set(bk)),
                     "top1_margin_ref": al[ak[0]] - al[ak[1]] if len(ak) > 1 else None,
                     "top1_margin_candidate": bl[bk[0]] - bl[bk[1]] if len(bk) > 1 else None})
    meta = reference["metadata"]
    kind = ("independent-vllm-checkpoint-declared" if meta["producer"] == "vllm-upstream"
            else "external-executorch-capture-declared" if meta["producer"] == "executorch-import"
            else "synthetic-only" if meta["producer"] == "synthetic-control" else "same-family-replay")
    return {"schema": SCHEMA + "/comparison", "reference_scope": kind,
            "runner_claims_verified_by_comparator": False,
            "candidate_plus_teacher_max_abs": max(r["candidate_plus_teacher_max_abs"] for r in rows),
            "top1_agreement": sum(r["top1_agrees"] for r in rows) / len(rows), "rows": rows}


def _vllm_result(case, response, metadata):
    # No +0 ambiguity: input q predicts the existing token q+1; prompt_logprobs[0] has no parent.
    if (list(response.prompt_token_ids) != case["token_ids"] or
            len(response.prompt_logprobs) != len(case["token_ids"]) or response.prompt_logprobs[0] is not None):
        raise ValueError("vLLM did not return the aligned prompt token/logprob list")
    provided = response.prompt_token_id_logprobs
    if case["candidates"]:
        provided = np.asarray(provided, dtype=np.float64)
        if provided.shape != (len(case["token_ids"]) - 1, len(case["candidates"])):
            raise ValueError("vLLM did not return aligned explicit candidate log probabilities")
    rows = []
    for q in case["query_positions"]:
        values = response.prompt_logprobs[q + 1]
        # Top-K prompt scores include the teacher even when it isn't in top K.
        # The saved score for a teacher outside top K must not replace a top token.
        candidates = sorted(values, key=lambda t: (-values[t].logprob, values[t].rank or VOCAB, t))
        lp = {int(t): float(s.logprob) for t, s in values.items()}
        if case["candidates"]:
            for i, t in enumerate(case["candidates"]):
                lp[t] = float(provided[q, i])
        rows.append(_row(q, case, list(map(int, candidates[:case["top_k"]])), lp))
    return _trace(case, VOCAB, metadata, rows)


def capture_vllm(case, checkpoint, checkout, *, verify_shards, memory_utilization):
    checkpoint, checkout = Path(checkpoint).resolve(), Path(checkout).resolve()
    case = normalize_case(case)
    if not verify_shards:
        raise ValueError("independent vLLM capture requires --verify-shards for the exact official weights")
    receipt = upstream_metadata(checkpoint, verify_shards)
    revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain",
                                      "--untracked-files=normal"], text=True)
    if revision != VLLM or dirty.strip():
        raise ValueError("expected clean vLLM checkout at the pinned Muse revision")
    if not 0.1 <= memory_utilization <= 0.98:
        raise ValueError("memory utilization must be in [0.1, 0.98]")
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(checkout))
    mod = importlib.import_module("vllm")
    if not Path(mod.__file__).resolve().is_relative_to(checkout):
        raise ValueError("vLLM package import is not from the verified checkout")
    llm = mod.LLM(model=str(checkpoint), dtype="bfloat16", trust_remote_code=False,
                  skip_tokenizer_init=True, tensor_parallel_size=1, language_model_only=True,
                  enable_prefix_caching=False, kv_cache_dtype="auto",
                  max_logprobs=max(case["top_k"], len(case["candidates"])),
                  max_model_len=len(case["token_ids"]) + 1, logprobs_mode="raw_logprobs",
                  enforce_eager=True, gpu_memory_utilization=memory_utilization, max_num_seqs=1)
    import torch
    cfg = getattr(llm.llm_engine, "model_config", None)
    if cfg is None or cfg.dtype != torch.bfloat16:
        raise ValueError("vLLM did not confirm the requested BF16 model dtype")
    params = mod.SamplingParams(temperature=0.0, detokenize=False, max_tokens=1,
                                prompt_logprobs=case["top_k"],
                                prompt_logprob_token_ids=([case["candidates"]] * (len(case["token_ids"]) - 1)
                                                          if case["candidates"] else None))
    response, = llm.generate([{"prompt_token_ids": case["token_ids"]}], params, use_tqdm=False)
    metadata = {"producer": "vllm-upstream", "runner_revision": VLLM,
                "capture_contract": VLLM_CAPTURE, "serving_quantization": str(cfg.quantization),
                "checkpoint": receipt, "dtype": "BF16", "attention_backend": "vLLM automatic",
                "nvfp4_backend": "vLLM automatic", "torch_version": str(torch.__version__),
                "cuda_toolkit": str(torch.version.cuda), "device": str(torch.cuda.get_device_name()),
                "torch_device_capability": list(torch.cuda.get_device_capability()),
                "compute_path": "vLLM raw normalized prompt log probabilities, not exposed raw logits"}
    return _vllm_result(case, response, metadata)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect-metadata", help="validate only the pinned official config and index")
    inspect.add_argument("checkpoint", type=Path)
    dense = commands.add_parser("capture-dense")
    dense.add_argument("case", type=Path)
    dense.add_argument("f32le", type=Path)
    dense.add_argument("--producer", choices=("infernix-import", "executorch-import", "synthetic-control"), required=True)
    dense.add_argument("--vocab", type=int, default=VOCAB)
    dense.add_argument("--transform", choices=("post-softcap", *RAW_TRANSFORMS), default="post-softcap")
    dense.add_argument("--runner-revision", default=None)
    up = commands.add_parser("capture-vllm", help="explicitly launch the independent CUDA runner")
    up.add_argument("case", type=Path)
    up.add_argument("checkpoint", type=Path)
    up.add_argument("checkout", type=Path)
    up.add_argument("--verify-shards", action="store_true", required=True,
                    help="stream SHA-256 over every released shard before launch (required)")
    up.add_argument("--memory-utilization", type=float, default=.90)
    replay = commands.add_parser("compare")
    replay.add_argument("reference", type=Path)
    replay.add_argument("candidate", type=Path)
    replay.add_argument("--max-candidate-logprob-delta", type=float)
    replay.add_argument("--min-top1-agreement", type=float)
    for cmd in (inspect, dense, up, replay):
        cmd.add_argument("--out", type=Path, help="create a new JSON report; otherwise write to stdout")
    a = p.parse_args(argv)
    try:
        ok = True
        if a.command == "inspect-metadata":
            report = upstream_metadata(a.checkpoint, metadata_only=True)
        elif a.command == "capture-dense":
            case = normalize_case(_read(a.case), a.vocab)
            expected_bytes = len(case["query_positions"]) * a.vocab * 4
            with a.f32le.open("rb") as f:
                raw = f.read(expected_bytes + 1)
            if len(raw) != expected_bytes:
                raise ValueError("expected exact contiguous little-endian FP32 rows in query order")
            x = np.frombuffer(raw, dtype="<f4").reshape(-1, a.vocab)
            report = dense_trace(case, x, metadata={"producer": a.producer,
                                 "runner_revision": a.runner_revision, "capture_bytes_sha256": digest(raw),
                                 "capture_status": "external-sparse-replay"}, transform=a.transform)
            _validate(report)
        elif a.command == "capture-vllm":
            report = capture_vllm(_read(a.case), a.checkpoint, a.checkout, verify_shards=a.verify_shards,
                                  memory_utilization=a.memory_utilization)
        else:
            report = compare(_read(a.reference), _read(a.candidate))
            cap, floor = a.max_candidate_logprob_delta, a.min_top1_agreement
            if cap is not None and (not math.isfinite(cap) or cap < 0):
                raise ValueError("invalid log probability delta threshold")
            if floor is not None and not 0 <= floor <= 1:
                raise ValueError("invalid agreement threshold")
            ok = ((cap is None or report["candidate_plus_teacher_max_abs"] <= cap)
                  and (floor is None or report["top1_agreement"] >= floor))
            report["requested_thresholds_pass"] = ok
        formatted = json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n"
        if a.out:
            with a.out.open("x", encoding="utf-8", newline="\n") as f:
                f.write(formatted)
        else:
            print(formatted, end="")
        return 0 if ok else 2
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError, subprocess.SubprocessError) as error:
        print(f"Muse score parity: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
