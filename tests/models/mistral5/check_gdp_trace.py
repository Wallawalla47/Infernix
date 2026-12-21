"""Check a GDP-first R1 pair at the first differences using the exact CPU Op oracles.

Run after upstream_check on the same verified slice and capture. Each
operation consumes the actual Engine inputs. Check every input feature,
all parent and gate differences if the inputs agree (otherwise sample
the first and largest differences), and one recurrent head from
the empty state through its first differing readout. No model inference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ops"))
import lossless_ops_oracle as op  # noqa: E402
from tools.mistral5.upstream_check import GDP_WIDTHS  # noqa: E402


def input_row(embedding, logits, gain, eps):
    mix = sum(op.bf16_of(op.cr32(op.cr.SIGMOID, op.bf16_value(v))) for v in logits)
    row = [op.round_fraction(mix * op.bf16_value(v), 8) for v in embedding]
    return normalized_row(row, gain, eps)


def normalized_row(row, gain, eps):
    mean = op.f32_of(sum(op.bf16_value(v)**2 for v in row) / len(row))
    inv = op.cr32(op.cr.RSQRT, op.f32_of(mean + op.f32_value(op.f32_bits(eps))))
    answer, single_cast = [], []
    for value, weight in zip(row, gain, strict=True):
        normalized = op.f32_of(op.bf16_value(value) * inv)
        b = op.signed_round(normalized, 8, bool(value >> 15))
        answer.append(op.signed_round(op.bf16_value(b) * op.bf16_value(weight), 8, bool((b ^ weight) >> 15)))
        # Control only. A CUDA norm may multiply by the gain before its first BF16 cast.
        single_cast.append(op.round_fraction(op.f32_of(normalized * op.bf16_value(weight)), 8))
    return answer, single_cast


def dot(x, y, precision=8):
    # Exact signed integer product in units of 2^-298. One final rounding.
    return op.round_scaled(sum(op.f32_int(a << 16) * op.f32_int(b << 16)
                               for a, b in zip(x, y, strict=True)), 2 * op.F32_SCALE, precision)


def probes(a, b):
    delta = np.abs((a.astype("<u4") << 16).view("<f4") - b)
    return [divmod(i, a.shape[1]) for i in sorted({0, a.size - 1, int((delta != 0).argmax()),
                                                    int(delta.argmax())})]


def run(source, r1, engine):
    import torch
    history = json.loads((engine / "engine.json").read_text(encoding="utf-8"))
    ref = torch.load(r1 / "captures.pt", mmap=True, weights_only=True, map_location="cpu")
    if ref["ids"] != history["prompt"] or ref["generated"] != history["generated"]:
        raise ValueError("different histories")
    expected = dict(ref["second"]["gdp"])
    count = len(history["prompt"]) + len(history["generated"]) - 1
    raw = np.fromfile(engine / "gdp.bf16", "<u2")
    blocks = {}
    start = 0
    for k, width in GDP_WIDTHS.items():
        blocks[k] = raw[start:start + width * count].reshape(count, width)
        start += width * count
    if start != raw.size:
        raise ValueError("wrong GDP trace size")
    path = source / "consolidated.safetensors"
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        manifest = json.loads(stream.read(size))
    eps = json.loads((source / "params.json").read_text(encoding="utf-8"))["norm_eps"]

    def weight(name):
        item = manifest[name]
        if item["dtype"] != "BF16":
            raise ValueError(name)
        return np.memmap(path, dtype="<u2", mode="r", offset=8 + size + item["data_offsets"][0],
                         shape=tuple(item["shape"]))

    def att(name):
        return weight("layers.0.attention." + name)

    stats = {key: [0, 0, 0] for key in GDP_WIDTHS}

    def check(key, t, col, want):
        bits = np.asarray(want, "<u2")
        got = blocks[key][t, col:col + len(bits)]
        other = np.asarray(expected[key][t, col:col + len(bits)])
        stats[key][0] += len(bits)
        stats[key][1] += int((bits != got).sum())
        stats[key][2] += int(((bits.astype("<u4") << 16).view("<f4") != other).sum())

    selected = {k: probes(v, np.asarray(expected[k])) for k, v in blocks.items()}
    ids = ref["ids"] + ref["generated"][:-1]
    single_cast_differences = 0
    embeddings = weight("tok_embeddings.weight")
    reader = weight("layers.0.attention_connection.reader.read_logit").tolist()
    gain = weight("layers.0.attention_norm.weight").tolist()
    by_token = {}
    for t, token in enumerate(ids):
        if token not in by_token:
            by_token[token] = input_row(embeddings[token].tolist(), reader, gain, eps)
        answer, control = by_token[token]
        check("input", t, 0, answer)
        single_cast_differences += int(np.count_nonzero(
            (np.asarray(control, "<u4") << 16).view("<f4") != np.asarray(expected["input"][t])))
    # With matching inputs, re-evaluate every differing dot at the
    # next boundary. Keep the other controls sampled downstream of
    # the known norm difference.
    if not stats["input"][2]:
        for key in ("qkvz", "gates"):
            represented = (blocks[key].astype("<u4") << 16).view("<f4")
            rows, cols = np.nonzero(represented != np.asarray(expected[key]))
            selected[key] = sorted(set(selected[key]).union(zip(rows.tolist(), cols.tolist())))
    for key, matrices in (("qkvz", ("wq", "wk", "wv", "wo_gate")), ("gates", ("w_decay", "w_beta")),
                          ("output", ("wo",))):
        x = blocks["normalized" if key == "output" else "input"]
        start = 0
        for name in matrices:
            w = att(name + ".weight")
            points = {(t, j) for t, j in selected[key] if start <= j < start + len(w)}
            for t, j in sorted(points | {(0, start), (0, start + len(w) - 1)}):
                check(key, t, j, [dot(x[t].tolist(), w[j - start].tolist())])
            start += len(w)
    for t, h in sorted({(t, j // 64) for t, j in selected["normalized"]}):
        span = slice(h * 64, (h + 1) * 64)
        check("normalized", t, h * 64, op.rmsnorm_gate_first_rows(
            blocks["readout"][t, span].tolist(), blocks["qkvz"][t, -1536:][span].tolist(),
            att("o_norm.weight")[span].tolist(), eps, 1))

    different = (blocks["readout"].astype("<u4") << 16).view("<f4") != np.asarray(expected["readout"])
    t, col = divmod(int(different.argmax()), 1536)
    head = col // 64
    width = t + 1
    convolved = []
    for name, offset, channels in (("q", 0, 128), ("k", 3072, 384), ("v", 12288, 192)):
        start = offset + head * channels
        qkv = blocks["qkvz"][:width, start:start + channels].ravel().tolist()
        taps = att(name + "_conv1d.weight")[head * channels:(head + 1) * channels].T.ravel().tolist()
        values, _ = op.conv_slots(qkv, taps, [0] * (3 * channels), [0], [0], channels, width, 1, 4)
        convolved.append(values)
    logits = blocks["gates"][:width, [head, *range(24 + 3 * head, 27 + 3 * head)]].ravel().tolist()
    a, dt = [[int(att("decay." + name)[head]) << 16] for name in ("A_log", "dt_bias")]
    g, beta = op.gdp_gates(logits, a, dt, 1, width)
    readout, _ = op.gdp_slots(*convolved, g, beta, 1, width, 1, [0] * (128 * 64), [0], [0])
    for t in range(width):
        check("readout", t, head * 64, readout[64 * t:64 * (t + 1)])
    print(json.dumps({"positions": {k: v[:4] for k, v in selected.items()}, "head": head, "through": width - 1,
                      "input_single_cast_vs_fork": single_cast_differences,
                      "checked_engine_mismatches_fork_differences": stats}))
    if any(row[1] for row in stats.values()):
        raise ValueError("Engine boundary differed from exact oracle")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "r1", "engine"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.r1, args.engine)
