"""Compare complete Nano residual and routing traces on the fixed IQS chat prefix."""

import argparse
import json
from pathlib import Path

import numpy as np

from tools.mistral5.reference.llama_check import VOCAB, audited_histories, block_positions, compare_full, compare_rows, metadata

TOKENS = 128
SIGNATURES = {"reference": "mistral5-reference-mxfp8-fp8-blocked",
              "hopper": "mistral5-reference-bf16-fp8-blocked",
              "a16": "mistral5-a16-fp8-blocked", "a8": "mistral5-mxfp8-fp8-blocked",
              "exact": "mistral5-lossless"}


def insertions(a, b):
    """Count IDs leaving each unordered set, ignoring changes in rank."""
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 10:
        raise ValueError("expected aligned rows of ten routes")
    for x in (a, b):
        if (x < 0).any() or (x >= 512).any() or (np.diff(np.sort(x, axis=1), axis=1) == 0).any():
            raise ValueError("bad route IDs")
    return (~(a[:, :, None] == b[:, None, :]).any(axis=2)).sum(axis=1)


def spread(a, b):
    if a.shape != b.shape or a.ndim != 3 or a.shape[1] != 3:
        raise ValueError("expected three residual streams")
    x, y = [np.left_shift(t.astype(np.uint32), 16).view(np.float32).astype(np.float64) for t in (a, b)]
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite residual")
    den = np.linalg.norm(x, axis=2)
    err = np.linalg.norm(x - y, axis=2)
    if ((den == 0) & (err != 0)).any():
        raise ValueError("nonzero residual against zero reference")
    return np.divide(err, den, out=np.zeros_like(err), where=den > 0)


def paired(ref, other, blocks):
    base, routes, logits = ref
    actual, chosen, scores = other
    mismatch = np.zeros(len(logits), dtype=np.int32)
    layers = []
    bank = 0
    probes = [0, 31, 82, 97, 102, 127]
    for i, (pos, kind, ffn) in enumerate(blocks):
        r = spread(base[i], actual[i])
        token, stream = np.unravel_index(r.argmax(), r.shape)
        item = dict(block=i, source=pos, kind=kind + (ffn or ""), changed=int((base[i] != actual[i]).sum()),
                    rms=float(np.sqrt(np.mean(r * r))), worst=float(r[token, stream]),
                    token=int(token), stream=int(stream), relative_l2=r[probes].max(axis=1).tolist())
        if ffn == "E":
            d = insertions(routes[bank], chosen[bank])
            item.update(exchanged=int(d.sum()), different_sets=int(np.count_nonzero(d)),
                        worst_exchange=int(d.max()), exchanged_at_probes=d[probes].tolist())
            mismatch += d.astype(np.int32)
            bank += 1
        layers.append(item)
    if bank != len(routes):
        raise ValueError("wrong number of banks")
    result = compare_rows(logits, scores, list(range(len(logits))))
    return dict(layers=layers, positions=probes, logits=result,
                first_difference=next((x["block"] for x in layers if x["changed"]), None),
                first_route_difference=next((x["block"] for x in layers if x.get("different_sets")), None),
                changed_sets=sum(x.get("different_sets", 0) for x in layers),
                exchanges=int(mismatch.sum()), exchanges_at_probes=mismatch[probes].tolist())


def read(directory, mode, tokens, artifact):
    root = directory / mode
    m = metadata(root / "engine.json")
    if (m["mode"] != mode or m["signature"] != SIGNATURES[mode] or m["tokens"] != tokens or
            Path(m["artifact"]).resolve() != artifact.resolve()):
        raise ValueError(f"mismatched capture {mode}")

    def plane(file, dtype, shape):
        return np.memmap(root / file, mode="r", dtype=dtype).reshape(shape)

    logits = plane("logits.f32", "<f4", (TOKENS, VOCAB))
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite scores")
    return (plane("streams.bf16", "<u2", (40, TOKENS, 3, 3072)),
            plane("routes.i32", "<i4", (28, TOKENS, 10)), logits)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("artifact", type=Path)
    p.add_argument("capture", type=Path)
    p.add_argument("traces", type=Path)
    p.add_argument("--other", nargs="+", choices=tuple(SIGNATURES), default=["a8", "a16"])
    p.add_argument("--base", choices=tuple(SIGNATURES), default="reference")
    p.add_argument("--llama", action="store_true")
    args = p.parse_args()
    blocks = list(block_positions(metadata(args.model / "params.json")["hybrid_layer_pattern"]))
    if len(blocks) != 40:
        raise ValueError("wrong layer pattern")
    sequences = metadata(args.capture / "exact.json")["sequences"]
    seq, = (s for s in sequences if s["index"] == 24)
    if seq["domain"] != "chat" or len(seq["tokens"]) != TOKENS + 1 or seq["positions"] != list(range(TOKENS)):
        raise ValueError("unexpected IQS history")
    ref = read(args.traces, args.base, seq["tokens"], args.artifact)
    for mode in args.other:
        result = paired(ref, read(args.traces, mode, seq["tokens"], args.artifact), blocks)
        print(json.dumps(dict(base=args.base, other=mode, **result), allow_nan=False), flush=True)
    if args.llama:
        if args.base != "exact":
            raise ValueError("the llama.cpp BF16 comparison requires the exact base")
        rows = np.memmap(args.capture / "exact.f32", mode="r", dtype="<f4").reshape(-1, VOCAB)
        offset = sum(len(s["positions"]) for s in sequences[:sequences.index(seq)])
        if not np.array_equal(ref[2], rows[offset:offset + TOKENS]):
            raise ValueError("lossless trace differs from certified capture")
        snapshot = audited_histories(args.capture)
        result = compare_full(args.capture / seq["id"], ref[2], seq, 0)
        snapshot.finish()
        print(json.dumps(dict(base=args.base, other="llama", **result), allow_nan=False))


if __name__ == "__main__":
    main()
