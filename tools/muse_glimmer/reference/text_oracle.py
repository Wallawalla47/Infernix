"""Small independent CPU oracle for the Muse Glimmer 1.5 BF16 text contract.

Uses ordinary contiguous arrays and logical positions, not Infernix's CUDA
operators, page tables, artifact loader or packed model. It is intended for
small fixtures and intermediate comparisons, not full-checkpoint inference.
GEMM and reductions use NumPy FP32 accumulation; hardware reductions and libm
can differ from PyTorch. In particular, the two upstream arithmetic routes are
not interchangeable or advertised as bit-identical.

Pinned upstream source (verified for these boundaries):
* Transformers db29288bb61f29535a855fa8611cf7c6d4b2c74e,
  src/transformers/models/muse_glimmer/modeling_muse_glimmer.py:88-373,
  493-502, 1208-1217 (HF eager text; normalized embedding, centered block
  gains, BF16 half-split rotation, eager matmul/softmax, BF16 softcap).
* ExecuTorch 3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574,
  examples/models/muse-glimmer/model/model.py:229-288, 342-345, 492-526,
  663-694 (interleaved FP32 rotation, SDPA, ring visibility, FP32 softcap).
* Meta BF16 config 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa from
  meta-models/Muse-Glimmer-1.5-30B (geometry and constants).
"""

from dataclasses import dataclass

import numpy as np

WINDOW = 2048
LOCAL_THETA = 500_000.0
QUERY_MULTIPLIER = np.float32(3.87)
OUTPUT_MULTIPLIER = np.float32(0.19611613513818404)
SOFTCAP = np.float32(20)
RMS_EPS = 1e-5
POST_EPS = 1e-8


def bf16(x):
    """Round binary32 to BF16 ties-to-even; return widened binary32 values."""
    f = np.asarray(x, dtype=np.float32)
    u = f.view(np.uint32)
    halfway = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    top = (u + halfway) & np.uint32(0xFFFF0000)
    # Preserve NaNs even if their payload was entirely in the discarded bits.
    top = np.where(np.isnan(f), (u & np.uint32(0xFFFF0000)) | np.uint32(0x00400000), top)
    return top.astype(np.uint32, copy=False).view(np.float32)


def rms_bf16(x, *, eps=RMS_EPS, gain=None, centered=False):
    """Embedding/QK use no gain; blocks centered; the final gain is plain."""
    x = bf16(x)
    if centered and gain is None:
        raise ValueError("centered RMSNorm requires gain")
    variance = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32) + np.float32(eps)
    inv = (
        np.float32(1) / np.sqrt(variance)
        if centered
        else np.power(variance, np.float32(-0.5))
    )
    y = x * inv
    if gain is not None:
        g = bf16(gain)
        y *= np.float32(1) + g if centered else g
    return bf16(y)


def visible_span(position: int, *, local: bool, window: int = WINDOW) -> tuple[int, int]:
    """Half-open logical key interval for a single query (includes current)."""
    if position < 0 or window <= 0:
        raise ValueError("invalid attention position/window")
    return (max(0, position - window + 1) if local else 0, position + 1)


def local_staging_span(frontier: int, live_inputs: int, *, window: int = WINDOW) -> tuple[int, int]:
    """Union of local key intervals for consecutive live trial inputs."""
    if live_inputs <= 0:
        raise ValueError("trial must contain a live input")
    begin, _ = visible_span(frontier, local=True, window=window)
    return begin, frontier + live_inputs


def _phase(positions, dim: int, theta: float):
    if dim <= 0 or dim % 2 or theta <= 0:
        raise ValueError("invalid rotary dimension/theta")
    p = np.asarray(positions)
    if p.ndim != 1 or p.dtype.kind not in "iu" or np.any(p < 0):
        raise ValueError("positions must be an absolute one-dimensional integer list")
    exponents = np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)
    inv_freq = np.float32(1) / np.power(np.float32(theta), exponents)
    return p.astype(np.float32)[:, None, None] * inv_freq[None, None, :]


def hf_text_rope(x, positions, *, local: bool, theta: float = LOCAL_THETA):
    """Input [token, head, dim] in HF half-split order; global is NoPE."""
    x = bf16(x)
    if x.ndim != 3 or len(positions) != x.shape[0]:
        raise ValueError("RoPE expects [token, head, dim] and one position per token")
    if not local:
        return x
    phase = _phase(positions, x.shape[-1], theta)
    c, s = bf16(np.cos(phase)), bf16(np.sin(phase))
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate((bf16(bf16(a * c) - bf16(b * s)),
                           bf16(bf16(b * c) + bf16(a * s))), axis=-1)


def executorch_text_rope(x, positions, *, local: bool, theta: float = LOCAL_THETA):
    """Input [token, head, dim] already in interleaved order; FP32 products.

    Only the rotation boundary is modeled, not ExecuTorch's SDPA or its
    export-specific norm/residual configuration.
    """
    x = bf16(x)
    if x.ndim != 3 or len(positions) != x.shape[0]:
        raise ValueError("RoPE expects [token, head, dim] and one position per token")
    if not local:
        return x
    phase = _phase(positions, x.shape[-1], theta)
    c, s = np.cos(phase), np.sin(phase)
    a, b = x[..., ::2], x[..., 1::2]
    return bf16(np.stack((a * c - b * s, b * c + a * s), axis=-1).reshape(x.shape))


def hf_eager_attention(q, k, v, query_positions, *, local: bool, key_start: int = 0,
                       window: int = WINDOW):
    """Scalar logical query/head walk; Q/K already normalized and rotated.

    Inputs are [token, head, dim]. Actual 1.5 target groups 16 query heads
    onto each of two KV heads. Smaller shapes enable synthetic block tests.
    key_start denotes the first consecutive logical K/V row. No ambiguous
    missing prefix is considered masked: all visible rows must be provided.
    """
    q, k, v = bf16(q), bf16(k), bf16(v)
    positions = np.asarray(query_positions)
    if (q.ndim != 3 or k.ndim != 3 or v.shape != k.shape or q.shape[-1] != k.shape[-1]
            or not all(q.shape) or not all(k.shape) or q.shape[1] % k.shape[1]
            or positions.shape != (q.shape[0],) or positions.dtype.kind not in "iu"
            or key_start < 0):
        raise ValueError("invalid GQA layout")
    out = np.empty_like(q)
    groups = q.shape[1] // k.shape[1]
    scale = np.float32(q.shape[-1] ** -0.5)
    for n, pos in enumerate(positions.tolist()):
        lo, hi = visible_span(pos, local=local, window=window)
        if lo < key_start or hi > key_start + k.shape[0]:
            raise ValueError("missing visible K/V rows")
        sl = slice(lo - key_start, hi - key_start)
        for h in range(q.shape[1]):
            kk, vv = k[sl, h // groups], v[sl, h // groups]
            logits = bf16(bf16(kk @ q[n, h]) * scale)
            ex = np.exp(logits - np.max(logits))
            probs = bf16(ex / np.sum(ex, dtype=np.float32))
            out[n, h] = bf16(probs @ vv)
    return out


def transform_logits(raw, *, route: str):
    """The head already returned BF16; choose the post-head cast contract."""
    x = bf16(raw)
    if route == "transformers-eager":
        scaled = bf16(x * OUTPUT_MULTIPLIER)
        divided = bf16(scaled / SOFTCAP)
        return bf16(bf16(np.tanh(divided)) * SOFTCAP)
    if route == "executorch-fp32":
        return np.tanh(x * OUTPUT_MULTIPLIER / SOFTCAP) * SOFTCAP
    raise ValueError("unknown softcap route")


def _linear(x, weight):
    return bf16(bf16(x) @ bf16(weight).T)


def _sigmoid(x):
    # Stable form avoids the exp overflow for large negative inputs.
    a = np.exp(-np.abs(x))
    return np.where(x >= 0, np.float32(1) / (1 + a), a / (1 + a))


@dataclass(frozen=True)
class TextBlock:
    """Logical weights in [output,input] order; gain vectors are not shifted."""
    input_gain: np.ndarray
    post_attention_gain: np.ndarray
    pre_ffn_gain: np.ndarray
    post_ffn_gain: np.ndarray
    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    attn_gate: np.ndarray
    o: np.ndarray
    ffn_gate: np.ndarray
    ffn_up: np.ndarray
    ffn_down: np.ndarray


def hf_eager_block(x, weight: TextBlock, *, local: bool, q_heads: int = 32, kv_heads: int = 2,
                   dim: int = 128, window: int = WINDOW):
    """Cold, contiguous block from position 0, collecting cast boundaries."""
    x = bf16(x)
    if x.ndim != 2 or not all(x.shape):
        raise ValueError("block expects nonempty [token, residual]")
    pos = np.arange(x.shape[0], dtype=np.int64)
    a = rms_bf16(x, gain=weight.input_gain, centered=True)
    q_norm = rms_bf16(_linear(a, weight.q).reshape(len(pos), q_heads, dim))
    k_norm = rms_bf16(_linear(a, weight.k).reshape(len(pos), kv_heads, dim))
    v = _linear(a, weight.v).reshape(len(pos), kv_heads, dim)
    q_scaled = bf16(q_norm * QUERY_MULTIPLIER)
    q_rot = hf_text_rope(q_scaled, pos, local=local)
    k_rot = hf_text_rope(k_norm, pos, local=local)
    ctx = hf_eager_attention(q_rot, k_rot, v, pos, local=local, window=window)
    attn_gate = bf16(_sigmoid(_linear(a, weight.attn_gate)))
    gated = bf16(ctx.reshape(len(pos), -1) * attn_gate)
    attn_proj = _linear(gated, weight.o)
    attn_post = rms_bf16(attn_proj, eps=POST_EPS, gain=weight.post_attention_gain, centered=True)
    y = bf16(x + attn_post)
    b = rms_bf16(y, gain=weight.pre_ffn_gain, centered=True)
    g, up = _linear(b, weight.ffn_gate), _linear(b, weight.ffn_up)
    silu = bf16(g * _sigmoid(g))
    ffn_hidden = bf16(silu * up)
    ff = _linear(ffn_hidden, weight.ffn_down)
    ffn_post = rms_bf16(ff, eps=POST_EPS, gain=weight.post_ffn_gain, centered=True)
    return {
        "input_norm": a, "q_norm": q_norm, "q_scaled": q_scaled, "q_rotated": q_rot,
        "k_norm": k_norm, "k_rotated": k_rot, "v": v, "attention_context": ctx,
        "attention_gate": attn_gate, "attention_projection": attn_proj,
        "attention_post_norm": attn_post, "after_attention": y, "pre_ffn_norm": b,
        "ffn_hidden": ffn_hidden, "ffn_projection": ff, "ffn_post_norm": ffn_post,
        "block_output": bf16(y + ffn_post),
    }


def hf_eager_text(raw_embeddings, blocks, head_gain, head_weight, *, q_heads: int = 32,
                  kv_heads: int = 2, dim: int = 128, window: int = WINDOW):
    """Tiny cold trace for local/local/local/global cycle; accepts deliberate mini shapes."""
    x = rms_bf16(raw_embeddings)
    normalized = x
    traces = []
    for i, block in enumerate(blocks):
        trace = hf_eager_block(x, block, local=i % 4 != 3, q_heads=q_heads, kv_heads=kv_heads,
                               dim=dim, window=window)
        x = trace["block_output"]
        traces.append(trace)
    final = rms_bf16(x, gain=head_gain)
    raw = _linear(final, head_weight)
    return {"embedding_norm": normalized, "blocks": traces, "final_norm": final,
            "raw_logits": raw, "logits": transform_logits(raw, route="transformers-eager")}
