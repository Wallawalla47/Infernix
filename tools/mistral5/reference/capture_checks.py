"""Validate R1 snapshots and measure the reference against itself, on CPU."""

import numpy as np


class NativeWideReads:
    """Override only wide_residual.py's local envs lookup at the pinned fork revision."""

    def __init__(self, envs):
        self.envs = envs
        self.calls = 0

    @property
    def VLLM_BATCH_INVARIANT(self):
        self.calls += 1
        return True

    def __getattr__(self, key):
        return getattr(self.envs, key)


def _rows(tensor, count, width, name):
    array = np.asarray(tensor)
    if array.shape != (count, width) or not count:
        raise ValueError(f"{name} expected {(count, width)}, got {array.shape}")
    for start in range(0, count, 64):
        if not np.isfinite(array[start:start + 64]).all():
            raise ValueError(f"{name} contains non-finite values")
    return array


def _blocks(snapshot, counts, layers, width, stage):
    entries = snapshot["blocks"]
    if len(entries) != len(counts) * layers:
        raise ValueError(f"{stage} incomplete block captures")
    result = [[] for _ in range(layers)]
    for index, (block, tensor) in enumerate(entries):
        if block != index % layers:
            raise ValueError(f"{stage} wrong block at capture {index}")
        result[block].append(_rows(tensor, counts[index // layers], width, f"{stage} block {block}"))
    return result


def _prompt_logits(snapshot, total, vocab, stage):
    # The GPU runner samples the final position first. PromptLogprobsWorker
    # then evaluates all positions, including the last, in sequential chunks.
    # Retain both evaluations. They need not be bitwise identical.
    chunks = snapshot["logits"]
    if len(chunks) < 2:
        raise ValueError(f"{stage} missing prompt logits")
    sample = _rows(chunks[0], 1, vocab, f"{stage} sample")
    rows = [_rows(t, len(t), vocab, f"{stage} prompt") for t in chunks[1:]]
    if sum(map(len, rows)) != total:
        raise ValueError(f"{stage} incomplete prompt logits")
    return sample[0], rows


def _spread(a, b, streams, start):
    a = a.astype(np.float64).reshape(len(a), streams, -1)
    b = b.astype(np.float64).reshape(len(b), streams, -1)
    diff = np.linalg.norm(a - b, axis=2)
    norm = np.linalg.norm(b, axis=2)
    if np.any((norm == 0) & (diff != 0)):
        raise ValueError("relative error undefined for zero reference stream")
    rel = np.divide(diff, norm, out=np.zeros_like(diff), where=norm != 0)
    return [{"max_rel_l2": float(row.max()), "position": start + int(row.argmax())} for row in rel.T]


def _logits(pairs, start):
    # Bound scratch to a single vocabulary row. KL(reference || other).
    worst = {"max_kl": -1.0, "max_abs": -1.0}
    total = 0.0
    matches = count = 0
    for index, (reference, other) in enumerate(pairs, start):
        a = reference.astype(np.float64)
        b = other.astype(np.float64)
        delta = float(np.abs(a - b).max())
        if delta > worst["max_abs"]:
            worst.update(max_abs=delta, max_abs_position=index)
        matches += int(a.argmax() == b.argmax())
        a -= a.max()
        b -= b.max()
        a -= np.log(np.exp(a).sum())
        b -= np.log(np.exp(b).sum())
        kl = float((np.exp(a) * (a - b)).sum())
        if kl > worst["max_kl"]:
            worst.update(max_kl=kl, max_kl_position=index)
        total += kl
        count += 1
    return dict(worst, rows=count, mean_kl=total / count, top1_matches=matches)


def _flatten(chunks):
    for chunk in chunks:
        yield from chunk


def check_captures(first, second, repeat, *, prompt, generated, layers, dim, streams, vocab):
    if min(prompt, generated, layers, dim, streams, vocab) < 1:
        raise ValueError("empty R1 capture geometry")
    total = prompt + generated - 1
    width = dim * streams
    decode = _blocks(first, [prompt] + [1] * (generated - 1), layers, width, "decode")
    prefill = _blocks(second, [total], layers, width, "prefill")
    if len(first["logits"]) != generated:
        raise ValueError("incomplete decode logits")
    steps = [_rows(t, 1, vocab, "decode logits")[0] for t in first["logits"]]
    sample, logits = _prompt_logits(second, total, vocab, "prefill")
    start = prompt - 1
    suffix = [row for pos, row in enumerate(_flatten(logits)) if pos >= start]
    result = {
        "positions": {"first_prediction": start, "last_prediction": total - 1},
        "decode_vs_prefill": {
            "blocks": [_spread(np.concatenate(stage), ref[0], streams, 0)
                       for stage, ref in zip(decode, prefill, strict=True)],
            "logits": _logits(zip(suffix, steps, strict=True), start),
        },
        "prefill_final_sample_vs_prompt": _logits([(suffix[-1], sample)], total - 1),
    }
    if repeat is not None:
        repeated = _blocks(repeat, [total], layers, width, "repeat")
        again, chunks = _prompt_logits(repeat, total, vocab, "repeat")
        result["repeat_vs_prefill"] = {
            "blocks": [_spread(b[0], a[0], streams, 0) for a, b in zip(prefill, repeated, strict=True)],
            "logits": _logits(zip(_flatten(logits), _flatten(chunks), strict=True), 0),
            "sample": _logits([(sample, again)], total - 1),
        }
    return result
