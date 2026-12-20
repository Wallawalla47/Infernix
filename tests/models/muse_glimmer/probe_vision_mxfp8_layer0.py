#!/usr/bin/env python3
"""Read only bounded rows from pinned layer-0 vision weights, then compare CPU accumulation schedules.

The inputs are deterministic synthetic BF16 activations, not vision pipeline outputs.
The serial-block model is an ideal FP32-group proxy, not the undocumented internal SM120 adder.
No third-party modules, CUDA, model import, or downloads.
"""
import argparse
import base64
import bisect
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import struct

HEADER_SHA = "1ece91ca465722b6e380e31a595995fb7bc473ed62866f9609e60cca748be542"
SIZE = 1730909928
ROWS = (0, 1, 2, 3, 8, 9, 10, 11)
PROBE_BYTES = 124688
SITES = dict.fromkeys(("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj"), 1536) | {"mlp.fc2": 8960}
F, U, H = (struct.Struct(s) for s in ("<f", "<I", "<H"))


def read_shard(path):
    with path.open("rb") as f:
        if path.stat().st_size != SIZE or struct.unpack("<Q", f.read(8))[0] != 139800:
            raise ValueError("unrecognized pinned shard extent")
        raw = f.read(139800)
        if hashlib.sha256(raw).hexdigest() != HEADER_SHA:
            raise ValueError("unrecognized pinned shard header")
        h = json.loads(raw)
        result = {}
        count = 0
        for site, k in SITES.items():
            result[site] = {"k": k}
            for suffix, dtype, shape, width in (
                ("weight", "F8_E4M3", [1536, k], k),
                ("weight_scale_inv", "U8", [1536, k // 32], k // 32),
                ("bias", "BF16", [1536], 2),
            ):
                obj = h[f"model.vision_tower.layers.0.{site}.{suffix}"]
                a, b = obj["data_offsets"]
                if (obj["dtype"] != dtype or obj["shape"] != shape or b - a != 1536 * width
                        or a < 0 or 139808 + b > SIZE):
                    raise ValueError("wrong pinned tensor shape/type")
                buf = bytearray()
                for start in (0, 8):
                    f.seek(139808 + a + start * width)
                    part = f.read(4 * width)
                    if len(part) != 4 * width:
                        raise ValueError("short weight read")
                    buf.extend(part)
                    count += len(part)
                result[site][suffix] = base64.b64encode(buf).decode()
        return dict(header_sha=HEADER_SHA, checkpoint_size=SIZE, payload_bytes=count, rows=ROWS, sites=result)


def f32(x):
    return F.unpack(F.pack(x))[0]


def bf16word(x):
    bits = U.unpack(F.pack(x))[0]
    return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16


def bf16value(word):
    return F.unpack(U.pack(word << 16))[0]


def e4m3(code):
    exponent, mantissa = (code >> 3) & 15, code & 7
    if (exponent, mantissa) == (15, 7):
        raise ValueError("unexpected nonfinite E4M3FN word")
    x = math.ldexp(mantissa, -9) if not exponent else math.ldexp(8 + mantissa, exponent - 10)
    return -x if code & 0x80 else x


E4MAG = [e4m3(x) for x in range(127)]
E4 = {x: (0 if (x & 0x7F) == 0x7F else e4m3(x)) for x in range(256)}


def activation(k, token):
    result = []
    for g in range(k // 32):
        # Fully specified BF16 lattice with variable signs, per-row magnitudes and cancellation.
        base = [bf16value(bf16word(math.ldexp(((19 * i + 31 * g + 7 * token) % 263) - 131,
                                             ((g + 3 * token) % 9) - 11))) for i in range(32)]
        raw = f32(max(map(abs, base)) * f32(1 / 448))
        exp = math.ceil(math.log2(raw)) if raw else -127
        scale = math.ldexp(1.0, exp)
        for v in base:
            q = min(448, abs(v) / scale)
            hi = min(126, bisect.bisect_left(E4MAG, q))
            lo = max(0, hi - 1)
            word = min((lo, hi), key=lambda i: (abs(E4MAG[i] - q), i & 1))
            result.append(math.copysign(E4MAG[word] * scale, v))
    return result


def check_bytes(doc):
    if (doc["header_sha"] != HEADER_SHA or doc["checkpoint_size"] != SIZE
            or doc["payload_bytes"] != PROBE_BYTES or tuple(doc["rows"]) != ROWS
            or list(doc["sites"]) != list(SITES)):
        raise ValueError("wrong transferred fixture identity")
    sha = hashlib.sha256()
    result = {}
    for ksite, k in SITES.items():
        site = doc["sites"][ksite]
        w, scale, bias = (base64.b64decode(site[x], validate=True) for x in ("weight", "weight_scale_inv", "bias"))
        if (site["k"] != k or len(w) != 8*k or len(scale) != 8*(k//32) or len(bias) != 16
                or any((x & 127) == 127 for x in w) or any(not 3 <= s <= 246 for s in scale)):
            raise ValueError("pinned finite MXFP8 words or fixture extent mismatch")
        for raw in (w, scale, bias): sha.update(raw)
        # Real row-major [N,K/32] is logically remapped to the 16-row artifact tile.
        G = k // 32
        tiled = bytearray([255] * (16*G))
        for j, r in enumerate(ROWS):
            for g in range(G): tiled[g*16+r] = scale[j*G+g]
        for j, r in enumerate(ROWS):
            if bytes(tiled[g*16+r] for g in range(G)) != scale[j*G:(j+1)*G]:
                raise AssertionError("scale bytes changed under physical relayout")
        result[ksite] = (k, w, tiled, list(struct.unpack("<8H", bias)))
    return sha.hexdigest(), result


def compare(doc):
    sha, sites = check_bytes(doc)
    print(json.dumps(dict(raw_sample_sha256=sha, payload_bytes=PROBE_BYTES, note="real weights, synthetic activations, CPU only")))
    xs = {(k, t): activation(k, t) for k in set(SITES.values()) for t in (0, 1, 7, 8, 16, 32)}
    for site, (k, raw, tiled, beta) in sites.items():
        differences = 0
        max_fp32_orders = max_bf16_orders = 0.0
        max_errs = [0.0, 0.0]
        golden = hashlib.sha256()
        for j, r in enumerate(ROWS):
            w = [math.ldexp(E4[raw[j*k+i]], tiled[(i//32)*16+r]-127) for i in range(k)]
            b = bf16value(beta[j])
            for t in (0, 1, 7, 8, 16, 32):
                x = xs[k, t]
                terms = [f32(xi*wi) for xi, wi in zip(x,w)]
                truth = math.fsum(ax*aw for ax, aw in zip(x,w)) + b
                # Scalar CUDA route: K/32 terms in each lane, then butterfly reduction.
                leaves = [0.0] * 32
                block_proxy = 0.0
                for g in range(0, k, 32):
                    block = terms[g:g+32]
                    leaves = [f32(a+q) for a,q in zip(leaves,block)]
                    block_proxy = f32(block_proxy+math.fsum(block))
                for cut in (16,8,4,2,1):
                    for jlane in range(cut): leaves[jlane]=f32(leaves[jlane]+leaves[jlane+cut])
                scalar, proxy = f32(leaves[0]+b), f32(block_proxy+b)
                s, p = bf16word(scalar), bf16word(proxy)
                golden.update(H.pack(s))
                differences += s != p
                max_fp32_orders = max(max_fp32_orders, abs(scalar-proxy))
                max_bf16_orders = max(max_bf16_orders, abs(bf16value(s)-bf16value(p)))
                max_errs[0] = max(max_errs[0], abs(scalar-truth))
                max_errs[1] = max(max_errs[1], abs(proxy-truth))
        print(json.dumps(dict(site=site, count=48, bf16_differences=differences,
                              max_fp32_order_delta=max_fp32_orders, max_bf16_order_delta=max_bf16_orders,
                              max_scalar_error=max_errs[0], max_group_proxy_error=max_errs[1],
                              scalar_bf16_reference_sha256=golden.hexdigest())))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sel = ap.add_mutually_exclusive_group(required=True)
    sel.add_argument("--shard", type=Path, help="local pinned official safetensors shard; bounded reads only")
    sel.add_argument("--sealed-rows", type=Path, help="private base64/gzip bounded-row receipt")
    args = ap.parse_args()
    if args.shard:
        payload = read_shard(args.shard)
    else:
        sealed = args.sealed_rows.read_bytes()
        if len(sealed) > 216000:
            raise ValueError("oversized bounded transfer")
        with gzip.GzipFile(fileobj=io.BytesIO(base64.b64decode(sealed, validate=True))) as f:
            raw = f.read(200001)
        if len(raw) > 200000:
            raise ValueError("oversized unpacked receipt")
        payload = json.loads(raw)
    compare(payload)


if __name__ == "__main__":
    main()
