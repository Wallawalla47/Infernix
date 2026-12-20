"""Bounded official Muse NVFP4 projection audit with matched BF16 rows.

This uses the pinned Meta source indices and exact HTTP 206 replies for a few
complete rows of selected 1.5 text projections, never full checkpoints. It
implements a scalar/NumPy CPU numerical diagnostic, not a CUTLASS hardware
oracle or full-model comparison. The retained report contains byte digests,
not model weights.

Scale contract cross-check: vLLM Muse PR head
9a768a06047ee64ea7c9b8598d4f3c67e3174162, modelopt.py KNvfp4Static,
KNvfp4Dynamic and maybe_fuse_global_scales; nvfp4/base.py and cutlass.py.
The CUDA quantizer uses rcp.approx.ftz: this CPU diagnostic uses RN FP32
arithmetic, so midpoint-equivalent byte identity needs native confirmation.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

import numpy as np

from .source_census import (
    CONTENT_RANGE, PACKAGES, SHARD_NAME, TEXT, bounded_metadata, check_config,
    digest, fetch_header, unique_json,
)
from .text_oracle import bf16, rms_bf16

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
E4M3FN = np.asarray([
    math.ldexp((n & 7) / 8 if n < 8 else 1 + (n & 7) / 8,
               -6 if n < 8 else (n >> 3) - 7)
    for n in range(127)
], dtype=np.float32)
SELECT = (
    (TEXT + "layers.0.mlp.gate_proj", 19968, 6656, True),
    (TEXT + "layers.0.mlp.up_proj", 19968, 6656, True),
    (TEXT + "layers.0.mlp.down_proj", 6656, 19968, True),
    (TEXT + "layers.3.self_attn.q_proj", 4096, 6656, False),
    (TEXT + "embed_tokens", 202048, 6656, False),
    ("lm_head", 202048, 6656, False),
)
BF16_CONFIG_SHA = "31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e"
BF16_INDEX_SHA = "4f2dfe74a36e18dc6ce8f2a45e9c44eb4bd513d689a37c0c17c0385add651780"
NVFP4_CONFIG_SHA = "9d3946613433099a0ef754071e75d04ffec69cc844d839bd2c91602bc9fa869e"
NVFP4_INDEX_SHA = "a2fa2095e1b2ee844f0f03075c9672191a03893433689fe7b1b77197707e309a"
MAX_SPAN_BYTES = 1 << 16


def _positive_scale(raw, label: str):
    a = np.float32(raw)
    if a.ndim or not np.isfinite(a) or a <= 0:
        raise ValueError(f"{label} must be one finite positive FP32 scalar")
    return a


def _round_code(values, lut):
    """Nearest finite magnitude; ties to the even encoded integer."""
    if np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError("quantizer expects finite nonnegative magnitudes")
    hi = np.minimum(np.searchsorted(lut, values, side="left"), len(lut) - 1)
    lo = np.maximum(hi - 1, 0)
    left, right = values - lut[lo], lut[hi] - values
    return np.where((right < left) | ((right == left) & ((hi & 1) == 0)), hi, lo).astype(np.uint8)


def unpack_e2m1(packed):
    if packed.dtype != np.uint8:
        raise ValueError("packed FP4 words must be uint8")
    nibbles = np.stack((packed & 15, packed >> 4), axis=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    magnitude = E2M1[nibbles & 7]
    return np.copysign(magnitude, np.where(nibbles & 8, -1.0, 1.0)).astype(np.float32)


def quantize_activation(x, input_scale):
    """Return packed E2M1 and *group-local* E4M3FN for static ModelOpt input_scale.

    F32 RN is deliberate, since CUDA reciprocal approximation/flush-to-zero
    must be measured independently rather than blindly matched at ties.
    """
    a = _positive_scale(input_scale, "input_scale")
    with np.errstate(over="ignore", divide="ignore"):
        encode = np.float32(1) / a
    if not np.isfinite(encode):
        raise ValueError("input_scale reciprocal is not finite")
    x = bf16(x)
    if x.ndim != 2 or not all(x.shape) or x.shape[-1] % 16 or not np.isfinite(x).all():
        raise ValueError("activation must be finite rank-2 BF16 with K divisible by 16")
    rows = x.reshape(x.shape[0], -1, 16)
    amax = np.max(np.abs(rows), axis=-1)
    with np.errstate(over="ignore"):
        scale_values = np.minimum(np.float32(448), encode * (amax * np.float32(1 / 6)))
    scales = _round_code(scale_values, E4M3FN)
    physical = E4M3FN[scales] * (np.float32(1) / encode)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        reciprocal = np.divide(np.float32(1), physical, out=np.zeros_like(physical), where=physical != 0)
        # Saturate after multiplying finite BF16 input. Guard zero explicitly
        # when an extreme valid FP32 deployment value produces an infinite inverse.
        scaled = np.multiply(rows, reciprocal[..., None], out=np.copysign(np.zeros_like(rows), rows),
                             where=rows != 0)
        u = np.minimum(np.abs(scaled), np.float32(6))
    nibbles = _round_code(u, E2M1) | (np.signbit(rows).astype(np.uint8) << 3)
    nibbles = nibbles.reshape(x.shape)
    return nibbles[..., ::2] | (nibbles[..., 1::2] << 4), scales


def _group_scaled(words, scale_words):
    vals = unpack_e2m1(words)
    if (vals.ndim != 2 or vals.shape[-1] % 16 or scale_words.dtype != np.uint8
            or scale_words.shape != (vals.shape[0], vals.shape[1] // 16)
            or np.any(scale_words >= 127)):
        raise ValueError("expected one finite nonnegative E4M3FN byte per 16 values")
    return vals.astype(np.float64) * np.repeat(E4M3FN[scale_words], 16, axis=-1)


def logical_weight(words, local_scales, weight_scale_2):
    """Stored represented weights, before any compute kernel's casts."""
    return _group_scaled(words, local_scales) * float(_positive_scale(weight_scale_2, "weight_scale_2"))


def launch_alpha(input_scale, weight_scale_2):
    a = _positive_scale(input_scale, "input_scale")
    b = _positive_scale(weight_scale_2, "weight_scale_2")
    with np.errstate(over="ignore"):
        combined = np.float32(a * b)
    if not np.isfinite(combined) or combined <= 0:
        raise ValueError("launch alpha is not a finite positive float")
    return combined


def _metrics(candidate, control):
    c = np.asarray(control, dtype=np.float64)
    d = np.asarray(candidate, dtype=np.float64) - c
    if not np.isfinite(d).all():
        raise ValueError("nonfinite projection output in fixture")
    return {
        "max_abs": float(np.max(np.abs(d))),
        "relative_l2": float(np.linalg.norm(d) / max(np.linalg.norm(c), np.finfo(np.float64).tiny)),
        "worst_index": [int(i) for i in np.unravel_index(np.argmax(np.abs(d)), d.shape)],
    }


def projection_diagnostic(x, w_bf16, codes, scale_words, w2, a, *, embedding=False):
    """Matched coordinates, not identical weights: BF16 vs trained NVFP4."""
    want = logical_weight(codes, scale_words, w2)
    if w_bf16.shape != want.shape:
        raise ValueError("control and NVFP4 coordinates do not align")
    if embedding:
        # vLLM lookup multiplies block scale by the global decode multiplier
        # in F32, multiplies E2M1 in F32, then casts to BF16 before model RMS.
        row_scales = np.repeat(E4M3FN[scale_words] * np.float32(w2), 16, axis=-1)
        rows = bf16(unpack_e2m1(codes) * row_scales)
        return {"route": "lookup_then_embedding_rms", "bf16_rows_vs_nvfp4": _metrics(rows, w_bf16),
                "post_embedding_rms_vs_bf16": _metrics(rms_bf16(rows), rms_bf16(w_bf16))}
    x = bf16(x)
    control = bf16(x.astype(np.float64) @ w_bf16.astype(np.float64).T)
    # This labeled W4A16 diagnostic keeps the represented weight in FP64; it
    # is neither the actual Marlin/TMA kernel nor a claim of bit parity.
    w4a16 = bf16(x.astype(np.float64) @ want.T)
    out = {"route": "W4A16" if a is None else "W4A4_static_outer", "bf16_control": control.tolist(),
           "nvfp4_weight_only": w4a16.tolist(), "nvfp4_weight_only_vs_bf16": _metrics(w4a16, control)}
    if a is not None:
        xcode, xscale = quantize_activation(x, a)
        alpha = launch_alpha(a, w2)
        lift = _group_scaled(xcode, xscale) @ _group_scaled(codes, scale_words).T
        output = bf16(lift * float(alpha))
        out.update({
            "calibrated_input_scale": float(a), "encode_multiplier_rn": float(np.float32(1) / a),
            "weight_decode_multiplier": float(w2), "launch_alpha_rn": float(alpha),
            "activation_e2m1_sha256": digest(xcode.tobytes()),
            "activation_e4m3fn_sha256": digest(xscale.tobytes()),
            "activation_max_code_scale_groups": int(np.sum(xscale == 126)),
            "activation_zero_scale_groups": int(np.sum(xscale == 0)),
            "nvfp4_w4a4_cpu_diagnostic": output.tolist(),
            "nvfp4_w4a4_vs_bf16": _metrics(output, control),
            "nvfp4_static_activation_delta_vs_weight_only": _metrics(output, w4a16),
        })
    return out


def _payload_range(url: str, lo: int, hi: int, total: int) -> bytes:
    size = hi - lo
    if not 0 < size <= MAX_SPAN_BYTES or not 0 <= lo < hi <= total:
        raise ValueError("weight sample range exceeds the bounded diagnostic scope")
    request = Request(f"{url}?download=false&muse_projection={lo}-{hi - 1}",
                      headers={"Range": f"bytes={lo}-{hi - 1}", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=20) as response:
        h = CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
        end = urlsplit(response.geturl())
        host = end.hostname or ""
        if (end.scheme != "https" or not (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co")))
                or response.status != 206 or not h or tuple(map(int, h.groups())) != (lo, hi - 1, total)
                or response.headers.get("Content-Encoding") not in (None, "identity")
                or response.headers.get("Content-Length") not in (None, str(size))):
            raise ValueError("weight sample did not return an exact pinned HTTP 206 range")
        answer = response.read(size + 1)
    if len(answer) != size:
        raise ValueError("wrong payload length")
    return answer


class PackageRows:
    def __init__(self, profile: str, *, max_payload_bytes: int):
        package, rev = PACKAGES[profile]
        self.base = f"https://huggingface.co/meta-models/{package}/resolve/{rev}/"
        self.identity = {"profile": profile, "repo": f"meta-models/{package}", "revision": rev}
        config = bounded_metadata(self.base + "config.json")
        index = bounded_metadata(self.base + "model.safetensors.index.json")
        pins = (BF16_CONFIG_SHA, BF16_INDEX_SHA) if profile == "bf16" else (NVFP4_CONFIG_SHA, NVFP4_INDEX_SHA)
        if (digest(config), digest(index)) != pins:
            raise ValueError(f"{profile}: config/index is not the pinned release")
        check_config(unique_json(config), profile)
        self.weight_map = unique_json(index)["weight_map"]
        self.identity.update({"config_sha256": digest(config), "index_sha256": digest(index)})
        self.headers = {}
        self.snapshots = {}
        self.max_payload_bytes = max_payload_bytes
        self.used = 0

    def _ranges(self, name, shape, dtype, rows=None):
        shard = self.weight_map[name]
        if not SHARD_NAME.fullmatch(shard):
            raise ValueError(f"{name}: invalid shard filename")
        url = self.base + quote(shard, safe="")
        if shard not in self.headers:
            self.headers[shard] = fetch_header(url)
        entries, total, header_bytes, header_sha = self.headers[shard]
        t = entries[name]
        if t["shape"] != shape or t["dtype"] != dtype:
            raise ValueError(f"{name}: reference shape or dtype differs")
        lo, hi = t["data_offsets"]
        if rows is None:
            ranges = [(header_bytes + lo, header_bytes + hi)]
        else:
            n = shape[0]
            if not rows or list(rows) != sorted(set(rows)) or not 0 <= rows[0] <= rows[-1] < n:
                raise ValueError("invalid ordered subset of tensor rows")
            stride = (hi - lo) // n
            ranges = [(header_bytes + lo + stride * i, header_bytes + lo + stride * (i + 1)) for i in rows]
        sha = []
        answer = []
        for start, end in ranges:
            if self.used + end - start > self.max_payload_bytes:
                raise ValueError("sample would exceed package download cap")
            data = _payload_range(url, start, end, total)
            self.used += len(data)
            sha.append({"start": start, "end_exclusive": end, "sha256": digest(data)})
            answer.append(data)
        self.snapshots[name] = {"shard": shard, "shard_size": total, "header_sha256": header_sha,
                                "ranges": sha, "rows": list(rows) if rows is not None else None,
                                "dtype": dtype, "shape": shape}
        return b"".join(answer)

    def bf16_rows(self, stem, n, k, rows):
        values = self._ranges(stem + ".weight", [n, k], "BF16", rows)
        u16 = np.frombuffer(values, dtype="<u2").astype(np.uint32)
        return (u16 << 16).view(np.float32).reshape(len(rows), k)

    def fp4_rows(self, stem, n, k, rows, w4a4):
        words = self._ranges(stem + ".weight", [n, k // 2], "U8", rows)
        scales = self._ranges(stem + ".weight_scale", [n, k // 16], "F8_E4M3", rows)
        w2, = struct.unpack("<f", self._ranges(stem + ".weight_scale_2", [] if w4a4 else [1], "F32"))
        if w4a4:
            input_scale, = struct.unpack("<f", self._ranges(stem + ".input_scale", [], "F32"))
        else:
            if stem + ".input_scale" in self.weight_map:
                raise ValueError(f"{stem}: W4A16 unexpectedly has an activation scale")
            input_scale = None
        return (np.frombuffer(words, np.uint8).reshape(len(rows), k // 2),
                np.frombuffer(scales, np.uint8).reshape(len(rows), k // 16),
                _positive_scale(w2, "weight_scale_2"),
                None if input_scale is None else _positive_scale(input_scale, "input_scale"))


def run_sample():
    # Four row coordinates per projection; both estimable upper bounds are
    # sub-MiB. These cannot trigger full checkpoints, even on HTTP fallback.
    bf, nv = PackageRows("bf16", max_payload_bytes=1 << 20), PackageRows("nvfp4", max_payload_bytes=1 << 20)
    units = []
    gate_calibration = None
    for stem, n, k, calib in SELECT:
        rows = [0, 1, n // 2, n - 1]
        w = bf.bf16_rows(stem, n, k, rows)
        raw, scales, w2, a = nv.fp4_rows(stem, n, k, rows, calib)
        if stem.endswith(".gate_proj"):
            gate_calibration = (w2.tobytes(), a.tobytes())
        elif stem.endswith(".up_proj") and (w2.tobytes(), a.tobytes()) != gate_calibration:
            raise ValueError("first-layer gate/up cannot share fused global scales")
        # Bounded deterministic BF16 rows, including zero and stress rows.
        x = (((np.arange(k, dtype=np.int32) % 23) - 11) / np.float32(16))[None, :]
        x = np.concatenate((np.zeros_like(x), x, x * np.float32(1024), x * np.float32(2**-12)), axis=0)
        data = projection_diagnostic(x, w, raw, scales, w2, a, embedding=stem.endswith(".embed_tokens"))
        units.append({"tensor_stem": stem, "sampled_rows": rows,
                      "word_order": "even coordinate low nibble",
                      "BF16_input_sha256": digest((bf16(x).view(np.uint32) >> np.uint32(16)).astype("<u2").tobytes()),
                      "weight_scale_2_fp32_bits": w2.view(np.uint32).item(),
                      "input_scale_fp32_bits": None if a is None else a.view(np.uint32).item(), **data})
    return {"schema": 1, "diagnostic_only": True, "actual_inference_run": False,
            "output_arithmetic": "NumPy decoded FP64 accumulation then BF16; activation encode and alpha RN FP32",
            "bf16": {**bf.identity, "payload_bytes": bf.used, "ranges": bf.snapshots},
            "nvfp4": {**nv.identity, "payload_bytes": nv.used, "ranges": nv.snapshots}, "probes": units}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample-official", action="store_true", required=True,
                   help="fetch validated bounded official row slices; does not load any model")
    p.parse_args(argv)
    try:
        result = run_sample()
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    except (ValueError, OSError, TypeError, KeyError, struct.error) as e:
        print(f"Muse official NVFP4 projection diagnostic: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
