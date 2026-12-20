"""Pairing, visibility and commit oracle for the official Muse 1.5 NVFP4 DFlash2.

This is small CPU reference tooling; it does not evaluate draft weights or
declare greedy/sampled parity. Pinned Meta modelopt companion:
meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant@29586efd3008f8df8f0c6fd573ec283e3cd85e43.
Pinned ExecuTorch 3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574:
examples/models/muse-glimmer/{loaders/dflash_loader.py,model/dflash_model.py,
model/dflash2.py,runtime/engine/dflash_session.cpp}.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

import numpy as np

from .source_census import digest, unique_json
from .text_oracle import bf16

REPO = "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
REVISION = "29586efd3008f8df8f0c6fd573ec283e3cd85e43"
CONFIG_SHA256 = "f9fc7c8777e92da5c9802b34b0940f57500080cb78f413ac59a867b2c6e45b53"
TAP_OUTPUTS = (1, 13, 25, 37, 49)
BLOCK_INPUT_SLOTS = tuple(i + 1 for i in TAP_OUTPUTS)
WINDOW = 2048
WIDTH = 16
MASK = 201818
VOCAB = 202048
MAX_CONTEXT = 1_048_576


def companion_manifest(raw: bytes):
    if digest(raw) != CONFIG_SHA256:
        raise ValueError("not the official pinned Muse 1.5 NVFP4 DFlash2 companion config")
    c = unique_json(raw)
    # Values are tied to the digest but checked here to guard accidentally
    # driving a fixture from incompatible assumptions.
    if c["architectures"] != ["DFlash2DraftModel"] or c["model_type"] != "qwen3":
        raise ValueError("unexpected paired DFlash2 class")
    expected = {
        "hidden_size": 6656, "intermediate_size": 19968, "num_hidden_layers": 5,
        "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
        "rms_norm_eps": 1e-5, "dtype": "bfloat16", "is_causal": False,
        "vocab_size": VOCAB, "num_target_layers": 52, "max_position_embeddings": MAX_CONTEXT,
        "use_sliding_window": True, "sliding_window": WINDOW, "max_window_layers": 5,
        "layer_types": ["sliding_attention"] * 5,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
    }
    if any(c[k] != v for k, v in expected.items()):
        raise ValueError("paired DFlash geometry or arithmetic differs")
    d = c["dflash_config"]
    if d != {"block_size": WIDTH, "mask_token_id": MASK, "target_layer_ids": list(TAP_OUTPUTS),
             "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16}:
        raise ValueError("paired DFlash tap, draft block, or selector contract differs")
    q = c["quantization_config"]
    if (q.get("quant_method"), q.get("quant_algo"), q.get("group_size"), q.get("kv_cache_quant_algo")) != (
            "modelopt", "W4A16_NVFP4", 16, None):
        raise ValueError("paired draft is not the released BF16-activation ModelOpt format")
    return {"repo": REPO, "revision": REVISION, "config_sha256": CONFIG_SHA256,
            "target_decoder_outputs_zero_based": TAP_OUTPUTS, "target_block_inputs": BLOCK_INPUT_SLOTS,
            "draft_rope": "half-split, FP32 rotation then cast BF16",
            "reuse_target_raw_embedding": True, "draft_output_multiplier": 1.0, "draft_logit_softcap": None,
            "context_and_noise": "accepted target features are historical; all 16 draft noise rows temporary",
            "release_geometry": {**expected, **d}}


def _token(token):
    if type(token) is not int or not 0 <= token < VOCAB:
        raise ValueError("out-of-domain draft or target token")
    return token


def proposal_block(frontier: int, anchor: int, verify_drafts: int):
    """Full noise block plus a smaller selector range; never shorten the forward."""
    if type(frontier) is not int or not 0 <= frontier <= MAX_CONTEXT - WIDTH:
        raise ValueError("full noise block exceeds the legal logical positions; stay target-only")
    if type(verify_drafts) is not int or not 1 <= verify_drafts < WIDTH:
        raise ValueError("select one to fifteen proposals from a full noise block")
    return (_token(anchor),) + (MASK,) * (WIDTH - 1), tuple(range(frontier, frontier + WIDTH)), slice(1, 1 + verify_drafts)


def draft_visibility(frontier: int, *, window: int = WINDOW, ring_size: int = WINDOW, noise_width: int = WIDTH):
    """Map physical ring slots to logical positions, preserving invalid cold slots.

    Returns physical key tags (context + distinct transient noise K/V) and the
    [query,key] boolean oracle. Tiny window and width overrides are for tests.
    """
    if not 0 <= frontier <= MAX_CONTEXT - noise_width or not 0 < noise_width <= WIDTH or not 0 < window <= ring_size:
        raise ValueError("invalid reference ring geometry")
    slots = np.arange(ring_size, dtype=np.int64)
    logical = slots + np.floor_divide(frontier - 1 - slots, ring_size) * ring_size
    queries = np.arange(frontier, frontier + noise_width, dtype=np.int64)
    keys = np.concatenate((logical, queries))
    return keys, (keys[None, :] >= 0) & (np.abs(queries[:, None] - keys[None, :]) < window)


def concatenate_taps(layer_outputs):
    """Each value is the selected pre-next-block output, not the layer input."""
    taps = [bf16(layer_outputs[i]) for i in TAP_OUTPUTS]
    if any(t.ndim != 2 or t.shape != taps[0].shape for t in taps):
        raise ValueError("DFlash taps need common [rows, residual] shape")
    return np.concatenate(taps, axis=-1)


def convolve_one_side(x, base, delta, group_size=16):
    """Per-position coefficients from the normalized branch input; two taps."""
    x, base, delta = bf16(x), bf16(base), bf16(delta)
    if x.ndim != 2 or x.shape[-1] % group_size or not all(x.shape):
        raise ValueError("draft convolution expects nonempty [row, channel] with complete groups")
    rows, dim = x.shape
    groups = dim // group_size
    if base.shape != (2, dim) or delta.shape != (rows, 2, groups):
        raise ValueError("invalid draft convolution coefficients")
    coeff = base[None, :, :] + np.repeat(delta, group_size, axis=-1)
    y = coeff[:, 0] * x
    y[1:] += coeff[1:, 1] * x[:-1]
    return bf16(y)


def selector_edges(candidate_ids, unary_logits, projected_hidden, predecessor, successor, anchor):
    """ET CandidateSelector edge scores using already projected rank-256 hidden.

    Inputs are candidate ids/FP32 raw head unary logits [row,16], BF16
    projected hidden [row,256], and BF16 codebooks [vocabulary,256].
    Returns [row, predecessor_slot, successor_slot]. NumPy reduction need
    not match an arbitrary GPU FP32 reduction order on real data.
    """
    ids, unary = np.asarray(candidate_ids), np.asarray(unary_logits, dtype=np.float32)
    h, pred, succ = map(np.asarray, (projected_hidden, predecessor, successor))
    if (ids.ndim != 2 or ids.shape[1] != WIDTH or not 1 <= len(ids) < WIDTH
            or not np.issubdtype(ids.dtype, np.integer) or unary.shape != ids.shape
            or h.shape != (len(ids), 256) or pred.ndim != 2 or pred.shape[1] != 256
            or succ.shape != pred.shape or not 0 <= _token(anchor) < len(pred)
            or np.any(ids < 0) or np.any(ids >= min(VOCAB, len(pred)))
            or not np.all(np.isfinite(unary))):
        raise ValueError("invalid DFlash2 candidate selector dimensions or values")
    if np.any(np.diff(np.sort(ids, axis=-1), axis=-1) == 0):
        raise ValueError("duplicate DFlash2 successor within candidate row")
    ids = ids.astype(np.int64, copy=False)
    previous = np.concatenate((np.full_like(ids[:1], anchor), ids[:-1]), axis=0)
    mixed = bf16(bf16(pred[previous]) * bf16(h)[:, None, :])
    correction = bf16(np.einsum("tpr,tcr->tpc", mixed, bf16(succ[ids]), dtype=np.float32, optimize=False))
    out = unary[:, None, :] + correction
    if not np.all(np.isfinite(out)):
        raise ValueError("nonfinite DFlash2 selector edge")
    return out


def select_greedy_path(candidate_ids, edges, anchor):
    """Independent per-step argmax conditioned on the actually selected predecessor."""
    ids, scores = np.asarray(candidate_ids), np.asarray(edges, dtype=np.float32)
    if (ids.ndim != 2 or ids.shape[1] != WIDTH or not 1 <= len(ids) < WIDTH
            or scores.shape != (len(ids), WIDTH, WIDTH) or not np.issubdtype(ids.dtype, np.integer)
            or np.any(ids < 0) or np.any(ids >= VOCAB)):
        raise ValueError("invalid DFlash2 greedy path input")
    out = [_token(anchor)]
    previous = 0
    for i, row in enumerate(ids):
        current = scores[i, previous]
        if not np.all(np.isfinite(current)):
            raise ValueError("nonfinite DFlash2 greedy row")
        previous = int(np.argmax(current))
        out.append(_token(int(row[previous])))
    return tuple(out)


@dataclass(frozen=True)
class Frontier:
    target: int
    draft: int
    backlog: int

    def __post_init__(self):
        if not 0 <= self.draft <= self.target <= MAX_CONTEXT or self.backlog != self.target - self.draft:
            raise ValueError("frontier invariant F=C+H failed")


@dataclass(frozen=True)
class Commitment:
    state: Frontier
    input_tokens: tuple[int, ...]
    output_tokens: tuple[int, ...]
    pending: int | None


def commit(before: Frontier, anchor: int, proposals: tuple[int, ...], accepts: int, correction: int, final_count: int,
           *, terminal: bool = False, cancelled: bool = False, eagerly_materialize: bool = False) -> Commitment:
    """Map verified/engine-approved outputs to persistent input rows.

    Cancel discards the entire transaction, including speculative noise and
    any unaccepted target taps. Termination never promotes the last output's KV.
    """
    if cancelled:
        return Commitment(before, (), (), None)
    ins = (_token(anchor), *(_token(t) for t in proposals))
    if len(ins) > WIDTH or not 0 <= accepts <= len(proposals) or not 0 <= final_count <= accepts + 1:
        raise ValueError("accepted output length exceeds verified proposal prefix")
    if final_count == 0:
        return Commitment(before, (), (), None)
    outs = (*proposals[:accepts], _token(correction))[:final_count]
    f = before.target + final_count
    # Historical catchup through the old exclusive F happens in the transaction.
    c = f if eagerly_materialize else before.target
    return Commitment(Frontier(f, c, f - c), ins[:final_count], outs, None if terminal else outs[-1])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="local copy of the original pinned official companion config.json")
    ns = parser.parse_args(argv)
    try:
        with ns.config.open("rb") as f:
            raw = f.read((1 << 20) + 1)
        if len(raw) > 1 << 20:
            raise ValueError("companion configuration unexpectedly large")
        report = companion_manifest(raw)
    except (OSError, ValueError, TypeError, KeyError) as e:
        print(f"Muse DFlash2 diagnostic: {e}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
