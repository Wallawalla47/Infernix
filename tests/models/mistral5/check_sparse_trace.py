"""Replay expert choices at the differing rows of a verified sparse pair on CPU.

Both sets of post-GDP streams feed the same exact wide read and router.
Only the Engine must match the oracle. On fork operands this tests
whether the upstream differences alone can explain the exchange.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from check_gdp_trace import dot, normalized_row, op
from tools.mistral5.reference.capture_checks import _blocks
from tools.mistral5.upstream_check import DIM


def inputs(streams, coeff, gain, eps):
    mix = [op.round_fraction(sum(c * op.bf16_value(v) for c, v in zip(coeff, feature, strict=True)), 8)
           for feature in streams.reshape(3, DIM).T.tolist()]
    return normalized_row(mix, gain, eps)


def project(normalized, router):
    return [dot(normalized, row.tolist(), 24) for row in router]


def route(words, bias):
    logits = [op.f32_value(int(word)) for word in words]
    scores = [op.f32_of(op.cr32(op.cr.SIGMOID, x) + b) for x, b in zip(logits, bias, strict=True)]
    ids = sorted(range(512), key=lambda i: (-scores[i], i))
    return ids[:10], float(scores[ids[9]] - scores[ids[10]])


def check(source, r1, engine):
    import torch

    metadata = json.loads((engine / "engine.json").read_text(encoding="utf-8"))
    ref = torch.load(r1 / "captures.pt", weights_only=True, mmap=True, map_location="cpu")
    if (ref["ids"] != metadata["prompt"] or ref["generated"] != metadata["generated"] or
            metadata["layers"] != 2 or metadata["route"] not in
            ("exact-lossless-bf16kv", "served-reference-bf16experts-bf16kv")):
        raise ValueError("requires a paired 4,5 reference or lossless trace")
    count = len(ref["ids"]) + len(ref["generated"]) - 1
    ids = np.fromfile(engine / "routes.i32", "<i4").reshape(count, 10)
    other, = ref["second"]["routes"]
    other = np.asarray(other).reshape(count, 10)
    changed = np.flatnonzero(np.any(np.sort(ids) != np.sort(other), axis=1))
    own = np.memmap(engine / "streams.bf16", mode="r", dtype="<u2").reshape(2, count, 3 * DIM)[0]
    their = _blocks(ref["second"], [count], 2, 3 * DIM, "fork")[0][0]
    path = source / "consolidated.safetensors"
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(size))

    def read(name, kind="BF16"):
        item = header["layers.1." + name]
        if item["dtype"] != kind:
            raise ValueError(name)
        return np.memmap(path, dtype="<u2" if kind == "BF16" else "<u4", mode="r",
                         offset=8 + size + item["data_offsets"][0], shape=tuple(item["shape"]))

    params = json.loads((source / "params.json").read_text(encoding="utf-8"))
    if params["moe"]["router_bias_space"] != "score":
        raise ValueError("need score-space bias")
    coeff = [op.bf16_of(op.cr32(op.cr.SIGMOID, op.bf16_value(x)))
             for x in read("shortcut_moe_reader.read_logit").tolist()]
    args = (coeff, read("shortcut_moe_pre_norm.weight").tolist(), params["norm_eps"])
    router = read("gate.weight")
    bias = [op.f32_value(v) for v in read("router_biases", "F32").tolist()]
    gate, = ref["second"]["gate_input"]
    logits, = ref["second"]["gate_logits"]
    if (gate.shape != (count, DIM) or gate.dtype != torch.bfloat16 or
            logits.shape != (count, 512) or logits.dtype != torch.float32 or
            not gate.isfinite().all() or not logits.isfinite().all()):
        raise ValueError("invalid router capture")
    gate = gate.view(torch.int16).numpy().view("<u2")
    logits = logits.numpy().view("<u4")
    for t in sorted({0, *changed.tolist()}):
        ours, _ = inputs(own[t], *args)
        standard, fused = inputs((their[t].view("<u4") >> 16).astype("<u2"), *args)
        expected, gap = route(project(ours, router), bias)
        alternate, alt_gap = route(project(standard, router), bias)
        on_gate = project(gate[t].tolist(), router)
        projected, _ = route(on_gate, bias)
        single, _ = route(on_gate if np.array_equal(gate[t], fused) else project(fused, router), bias)
        on_logits, _ = route(logits[t], bias)
        delta = np.array(on_gate, dtype="<u4").view("<f4").astype(np.float64) - logits[t].view("<f4")
        observed = ids[t].tolist()
        print(json.dumps({"token": t, "engine": observed, "expected": expected, "gap": gap,
                          "fork": other[t].tolist(), "oracle_on_fork": alternate, "fork_gap": alt_gap,
                          "single": single, "on_gate": projected, "on_logits": on_logits,
                          "double_diff": int(np.count_nonzero(gate[t] != standard)),
                          "single_diff": int(np.count_nonzero(gate[t] != fused)),
                          "max_logit_diff": float(np.max(np.abs(delta)))}, allow_nan=False))
        if observed != expected:
            raise ValueError("Engine routing differs from the exact oracle")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "r1", "engine"):
        parser.add_argument("--" + arg, type=Path, required=True)
    options = parser.parse_args()
    check(options.source, options.r1, options.engine)
