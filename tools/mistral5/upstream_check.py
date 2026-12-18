"""Compare an Infernix trace with a fixed Mistral 5 R1-SB or R1-EB capture on CPU.

The public Engine test already checked the tapped pass and forced decoding
against public scoring. This comparison is diagnostic. The two engines use
different arithmetic, so this cannot qualify the exact M1 or lossless row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from tools.mistral5.reference.build_slices import slice_header
from tools.mistral5.reference.capture_checks import _blocks, _flatten, _logits, _prompt_logits, _rows, _spread

FORK = "16916ca8d880553d3fa46e40715654c1b6d2f2c3"
VOCAB = 262144
DIM = 3072
GDP_WIDTHS = {"input": DIM, "qkvz": 18432, "gates": 96, "readout": 1536, "normalized": 1536, "output": DIM}


def compare_gdp(reference, words, count):
    """First-layer diagnostics. Do not substitute fork repeat spread for an Op tolerance."""
    def boundaries(stage):
        entries = reference[stage]["gdp"]
        tensors = dict(entries)
        if len(entries) != len(GDP_WIDTHS) or tensors.keys() != GDP_WIDTHS.keys():
            raise ValueError(f"{stage} missing, extra or duplicate GDP capture")
        return {k: _rows(tensors[k], count, width, k) for k, width in GDP_WIDTHS.items()}

    if words.shape != (count * sum(GDP_WIDTHS.values()),):
        raise ValueError("wrong GDP trace length")
    prefill, repeat = boundaries("second"), boundaries("repeat")
    result = {}
    start = 0
    for key, width in GDP_WIDTHS.items():
        end = start + count * width
        data = (words[start:end].astype("<u4") << 16).view("<f4").reshape(count, width)
        candidate = _rows(data, count, width, key)
        original = prefill[key]
        unequal = candidate != original
        result[key] = {
            **_spread(candidate, original, 1, 0)[0],
            "first_difference": int(unequal.any(axis=1).argmax()) if unequal.any() else None,
            "different": int(unequal.sum()), "values": candidate.size,
            "max_abs": float(np.abs(candidate - original).max()),
            "repeat": _spread(repeat[key], original, 1, 0)[0],
        }
        start = end
    return result


def compare_sparse(reference, engine_routes, value_bits, post_bits):
    """Attribute on paired V and router rows without assuming equal upstream inputs."""
    count = len(reference["ids"]) + len(reference["generated"]) - 1

    def captured(key, width, stage="second"):
        entries = reference[stage][key]
        if len(entries) != 1:
            raise ValueError(f"expected one {key} capture")
        return _rows(entries[0], count, width, key)

    def ordered(ids):
        if ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= 512:
            raise ValueError("invalid expert IDs")
        rows = np.sort(ids, axis=1)
        if np.any(rows[:, 1:] == rows[:, :-1]):
            raise ValueError("duplicate expert IDs")
        return rows

    def storage(values):
        with np.errstate(over="ignore"):
            rounded = values.astype("<f2").astype("<f4")
        return {"fp16_changes": int((rounded != values).sum()), "overflows": int((~np.isfinite(rounded)).sum())}

    ids = ordered(_rows(engine_routes, count, 10, "engine routes"))
    fork = ordered(captured("routes", 10))
    repeat = ordered(captured("routes", 10, "repeat"))
    common = np.sum((ids[:, :, None] == fork[:, None, :]).any(axis=2), axis=1)
    original = captured("values", 256)
    later = captured("values", 256, "repeat")
    values = _rows((value_bits.astype("<u4") << 16).view("<f4"), count, 256, "engine V")
    baseline = _blocks(reference["second"], [count], 2, 3 * DIM, "extended")[1][0]
    post = _rows((post_bits.astype("<u4") << 16).view("<f4"), count, 3 * DIM, "post-sparse")
    by_route = {}
    for identical, label in ((True, "same"), (False, "changed")):
        positions = np.flatnonzero((common == 10) == identical)
        if len(positions):
            streams = _spread(post[positions], baseline[positions], 3, 0)
            for s in streams:
                s["position"] = int(positions[s["position"]])
            by_route[label] = {"rows": len(positions), "maxima": streams}
    return {"reference_values": storage(original), "engine_values": storage(values),
            "different_values": int((original != values).sum()), "repeat_values": int((original != later).sum()),
            "repeat_route_changes": int(np.any(fork != repeat, axis=1).sum()), "grouped": by_route,
            "exchanges": [{"position": int(t), "only_engine": np.setdiff1d(ids[t], fork[t]).tolist(),
                           "only_fork": np.setdiff1d(fork[t], ids[t]).tolist()} for t in np.flatnonzero(common != 10)]}


def reference_digest(stream, layout):
    """Reconstruct the fork's exact file digest directly from the verified served tensors."""
    if layout == "served":
        return hashlib.file_digest(stream, "sha256").hexdigest()
    if layout != "exact":
        raise ValueError("unknown reference layout")
    size, = struct.unpack("<Q", stream.read(8))
    source = json.loads(stream.read(size))
    kept = {name: entry for name, entry in source.items() if not name.endswith("qscale_weight")}
    if not kept or len(kept) == len(source):
        raise ValueError("expected served slice with scales")
    header = slice_header((name, t["dtype"], t["shape"], t["data_offsets"][1] - t["data_offsets"][0])
                          for name, t in kept.items())
    digest = hashlib.sha256(header)
    for t in kept.values():
        begin, end = t["data_offsets"]
        stream.seek(8 + size + begin)
        while begin < end:
            data = stream.read(min(end - begin, 1 << 20))
            if not data:
                raise ValueError("truncated served tensors")
            digest.update(data)
            begin += len(data)
    return digest.hexdigest()


def compare(report, reference, engine, stream_bits, logits, decode_bits, decode_logits, *, vocab=VOCAB, dim=DIM):
    """Validate pairing before reading any error metrics."""
    manifest = report["slice_manifest"]
    layout = manifest["layout"]
    kv = report["kv_cache_dtype"]
    routes = {
        ("served", "bfloat16"): ("served-a16-bf16kv", "served-reference-bf16experts-bf16kv"),
        ("exact", "bfloat16"): ("exact-a16-bf16kv", "exact-lossless-bf16kv"),
        ("served", "fp8_ds_mla"): ("served-reference-bf16experts-fp8blockedkv",),
        ("exact", "fp8_ds_mla"): ("exact-reference-bf16experts-fp8blockedkv",),
    }
    if (manifest != engine["slice_manifest"] or layout not in ("served", "exact") or
            manifest["vocab"] != vocab or report["fork_commit"] != FORK or
            engine["route"] not in routes.get((layout, kv), ())):
        raise ValueError("reference identity, slice or arithmetic mismatch")
    native = report["native_wide_reads"]
    if native != engine["native_wide_reads"] or native != (report["native_gate_checks"] > 0):
        raise ValueError("mixed residual controls")
    precast = report.get("native_wide_norm", False)
    if (precast != engine.get("native_wide_norm", False) or precast != (report.get("native_norm_calls", 0) > 0)
            or (precast and not native)):
        raise ValueError("mixed or inactive norm control")
    if (not report["finite"] or reference["repeat"] is None or
            "repeat_vs_prefill" not in report["comparison"]):
        raise ValueError("need a complete repeat envelope")
    prompt = reference["ids"]
    generated = reference["generated"]
    free = engine["free"]
    if (not prompt or not generated or engine["prompt"] != prompt or engine["generated"] != generated or
            generated != report["generated"] or len(prompt) != report["prompt_tokens"] or
            len(generated) != len(free) or any(type(t) is not int or not 0 <= t < vocab
                                             for t in prompt + generated + free)):
        raise ValueError("comparison requires identical teacher-forced histories")
    count = len(prompt) + len(generated) - 1
    start = len(prompt) - 1
    positions = sorted({p for p in [0, 2047, 2048, *range(start, count)] if p < count})
    layers = len(report["blocks"])
    if engine["positions"] != positions or not layers or engine["layers"] != layers:
        raise ValueError("position or layer mismatch")
    if any(x.shape != (layers, count, 3 * dim) or x.dtype != np.dtype("<u2") for x in (stream_bits, decode_bits)):
        raise ValueError("incomplete engine block trace")
    logits = _rows(logits, len(positions), vocab, "engine logits")
    decode_logits = _rows(decode_logits, len(generated), vocab, "engine forced logits")
    if np.array_equal(decode_logits, logits[-len(generated):]) != engine["decode_equals_scoring"]:
        raise ValueError("inconsistent forced logit comparison")
    second = reference["second"]
    prefill = _blocks(second, [count], layers, 3 * dim, "R1 prefill")
    _, chunks = _prompt_logits(second, count, vocab, "R1 prefill")
    wanted = set(positions)
    selected = [row for i, row in enumerate(_flatten(chunks)) if i in wanted]
    if len(reference["first"]["logits"]) != len(generated):
        raise ValueError("incomplete R1 decode")
    decode = [_rows(t, 1, vocab, "R1 decode")[0] for t in reference["first"]["logits"]]
    metrics, forced_metrics, internal = [], [], []
    original_decode = _blocks(reference["first"], [len(prompt)] + [1] * (len(generated) - 1),
                              layers, 3 * dim, "reference decode")
    for layer, (original,) in enumerate(prefill):
        candidate = (stream_bits[layer].astype("<u4") << 16).view("<f4")
        forced = (decode_bits[layer].astype("<u4") << 16).view("<f4")
        if not np.isfinite(candidate).all() or not np.isfinite(forced).all():
            raise ValueError("non-finite engine stream")
        forced_metrics.append(_spread(forced, np.concatenate(original_decode[layer]), 3, 0))
        changed = stream_bits[layer] != decode_bits[layer]
        internal.append({"different_words": int(changed.sum()),
                         "first_position": int(changed.any(axis=1).argmax()) if changed.any() else None,
                         "streams": _spread(forced, candidate, 3, 0)})
        error = _spread(candidate, original, 3, 0)
        for key in ("decode_vs_prefill", "repeat_vs_prefill"):
            bounds = report["comparison"][key]["blocks"][layer]
            for item, bound in zip(error, bounds, strict=True):
                maximum = bound["max_rel_l2"]
                if len(bounds) != 3 or not np.isfinite(maximum) or maximum < 0:
                    raise ValueError("invalid reference envelope")
                item[key] = {"baseline": maximum, "exceeded": item["max_rel_l2"] > maximum}
        metrics.append(error)
    prompt_stats = _logits(zip(selected, logits, strict=True), 0)
    for key in ("max_abs_position", "max_kl_position"):
        prompt_stats[key] = positions[prompt_stats[key]]
    divergence = next((i for i, (x, y) in enumerate(zip(generated, free, strict=True)) if x != y), None)
    return {
        "route": engine["route"],
        "reference": ("R1-" + ("S" if layout == "served" else "E") + ("8" if kv == "fp8_ds_mla" else "B")) + (
            "-native-norm" if precast else "-native" if native else ""),
        "slice_sha256": manifest["sha256"], "diagnostic_only": True,
        "first_greedy_difference": None if divergence is None else {
            "output_index": divergence, "position": start + divergence,
            "reference_token": generated[divergence], "engine_token": free[divergence]},
        "positions": positions, "blocks_vs_prefill": metrics, "logits_vs_prefill": prompt_stats,
        "blocks_vs_decode": forced_metrics,
        "logits_vs_decode": _logits(zip(decode, decode_logits, strict=True), start),
        "internal_blocks": internal,
        "internal_logits": _logits(zip(logits[-len(generated):], decode_logits, strict=True), start),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r1", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True, help="served slice verified against the artifact")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import torch
    from tools.artifact.reader import Artifact
    from tools.convert.verify_mistral5 import verify

    report = json.loads((args.r1 / "report.json").read_text(encoding="utf-8"))
    reference = torch.load(args.r1 / "captures.pt", mmap=True, map_location="cpu", weights_only=True)
    engine = json.loads((args.engine / "engine.json").read_text(encoding="utf-8"))
    artifact = Path(engine["artifact"])
    with Artifact(artifact) as entry:
        if list(entry.artifact_id) != engine["artifact_id"]:
            raise ValueError("artifact changed after capture")
    with (args.source / "consolidated.safetensors").open("rb") as stream:
        if reference_digest(stream, report["slice_manifest"]["layout"]) != report["slice_manifest"]["sha256"]:
            raise ValueError("source differs from the R1 checkpoint")
    verification = verify(args.source, artifact)
    bits = np.memmap(args.engine / "streams.bf16", mode="r", dtype="<u2").reshape(engine["layers"], -1, 3 * DIM)
    logits = np.memmap(args.engine / "logits.f32", mode="r", dtype="<f4").reshape(-1, VOCAB)
    decoded = np.memmap(args.engine / "decode.f32", mode="r", dtype="<f4").reshape(-1, VOCAB)
    forced_bits = np.memmap(args.engine / "decode-streams.bf16", mode="r", dtype="<u2").reshape(bits.shape)
    result = compare(report, reference, engine, bits, logits, forced_bits, decoded)
    if report.get("probe_gdp"):
        if engine["route"] not in ("exact-lossless-bf16kv", "served-reference-bf16experts-bf16kv"):
            raise ValueError("GDP probe requires lossless or M1")
        result["first_gdp"] = compare_gdp(reference, np.fromfile(args.engine / "gdp.bf16", "<u2"), bits.shape[1])
    result["artifact_verification"] = verification
    if report.get("probe_sparse"):
        if engine["layers"] != 2 or engine["route"] not in ("exact-lossless-bf16kv", "served-reference-bf16experts-bf16kv"):
            raise ValueError("sparse probe requires the two-block lossless or M1 pair")
        result["sparse"] = compare_sparse(reference,
                                          np.fromfile(args.engine / "routes.i32", "<i4").reshape(-1, 10),
                                          np.fromfile(args.engine / "values.bf16", "<u2").reshape(-1, 256), bits[1])
    result["artifact_id"] = bytes(engine["artifact_id"]).hex()
    text = json.dumps(result, indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
