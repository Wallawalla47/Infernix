"""Read the official Muse Glimmer 1.5 BF16/NVFP4 indices and bounded shard headers.

This is an independent source census, not weight-payload authentication or inference.
It uses only public, commit-pinned URLs, never executes model code, and refuses a
server's full-body fallback when probing a shard.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import re
import struct
import sys
from urllib.parse import quote
from urllib.request import Request, urlopen

PACKAGES = {
    "bf16": ("Muse-Glimmer-1.5-30B", "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"),
    "nvfp4": ("Muse-Glimmer-1.5-30B-NVFP4", "10be8b0abc62ea899ac715f7d9ad29517b203604"),
}
METADATA_LIMIT = 1 << 20
HEADER_LIMIT = 1 << 20
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1, "I8": 1}
SHARD_NAME = re.compile(r"model-\d{5}-of-\d{5}\.safetensors")
CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")
TEXT = "model.language_model."
HEAD = "lm_head."


def unique_json(raw: bytes):
    def pairs(entries):
        obj = {}
        for k, v in entries:
            if k in obj:
                raise ValueError(f"duplicate JSON key: {k}")
            obj[k] = v
        return obj

    def constant(name):
        raise ValueError(f"nonfinite JSON constant: {name}")

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def bounded_metadata(url: str) -> bytes:
    with urlopen(url, timeout=20) as response:
        obj = response.read(METADATA_LIMIT + 1)
    if len(obj) > METADATA_LIMIT:
        raise ValueError(f"metadata exceeds {METADATA_LIMIT} bytes")
    return obj


def read_range(url: str, start: int, end: int) -> tuple[bytes, int]:
    if not (0 <= start <= end < 8 + HEADER_LIMIT):
        raise ValueError("request is outside the allowed SafeTensors header interval")
    request = Request(f"{url}?download=false&muse_header={start}-{end}",
                      headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=20) as response:
        # Do not read even the first payload byte when a server ignores Range.
        got = CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
        if response.status != 206 or got is None:
            raise ValueError("SafeTensors range request did not return bounded HTTP 206")
        actual_start, actual_end, total = map(int, got.groups())
        if (actual_start, actual_end) != (start, end) or total <= end:
            raise ValueError("SafeTensors reply does not match the requested range")
        if response.headers.get("Content-Encoding") not in (None, "identity"):
            raise ValueError("SafeTensors range unexpectedly encoded")
        size = end - start + 1
        obj = response.read(size + 1)
    if len(obj) != size:
        raise ValueError("short or overlong SafeTensors range response")
    return obj, total


def parse_header(raw: bytes, payload: int) -> dict:
    entries = unique_json(raw)
    if not isinstance(entries, dict):
        raise ValueError("SafeTensors header must be an object")
    entries.pop("__metadata__", None)
    ranges = []
    for name, t in entries.items():
        if not isinstance(t, dict) or t.get("dtype") not in DTYPE_BYTES:
            raise ValueError(f"unexpected tensor dtype for {name}")
        shape, offsets = t.get("shape"), t.get("data_offsets")
        if not isinstance(shape, list) or not all(type(n) is int and n > 0 for n in shape):
            raise ValueError(f"invalid shape for {name}")
        if not isinstance(offsets, list) or len(offsets) != 2 or not all(type(n) is int for n in offsets):
            raise ValueError(f"invalid offsets for {name}")
        lo, hi = offsets
        if not 0 <= lo <= hi <= payload or hi - lo != math.prod(shape) * DTYPE_BYTES[t["dtype"]]:
            raise ValueError(f"range/shape mismatch for {name}")
        ranges.append((lo, hi, name))
    frontier = 0
    for lo, hi, name in sorted(ranges):
        if lo != frontier:
            raise ValueError(f"overlap or gap before {name}")
        frontier = hi
    if frontier != payload:
        raise ValueError("tensor spans do not fill the declared file payload")
    return entries


def fetch_header(url: str) -> tuple[dict, int, int, str]:
    prefix, total = read_range(url, 0, 7)
    header_size, = struct.unpack("<Q", prefix)
    if not 2 <= header_size <= HEADER_LIMIT or header_size >= total - 8:
        raise ValueError(f"invalid SafeTensors header size: {header_size}")
    raw, second_total = read_range(url, 8, 7 + header_size)
    if second_total != total:
        raise ValueError("shard size changed between range requests")
    return parse_header(raw, total - 8 - header_size), total, 8 + header_size, digest(raw)


def check_config(config: dict, profile: str) -> None:
    if (config.get("architectures") != ["MuseGlimmerForConditionalGeneration"] or
            config.get("model_type") != "muse_glimmer" or config.get("dtype") != "bfloat16" or
            config.get("image_token_id") != 200092 or config.get("video_token_id") != 200091):
        raise ValueError("not the pinned Muse Glimmer 1.5 target config")
    t = config["text_config"]
    expected = {
        "model_type": "muse_glimmer_text", "num_hidden_layers": 52, "hidden_size": 6656,
        "intermediate_size": 19968, "vocab_size": 202048, "head_dim": 128,
        "num_attention_heads": 32, "num_key_value_heads": 2, "max_position_embeddings": 1048576,
        "sliding_window": 2048, "tie_word_embeddings": False, "attention_bias": False,
        "qk_scale_factor": 3.87, "output_multiplier": 0.19611613513818404, "final_logit_softcapping": 20.0,
        "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "hidden_activation": "silu",
        "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
        "layer_rope_theta": [500000.0] * 3 + [0],
    }
    for k in ("layer_types", "layer_rope_theta"):
        expected[k] *= 13
    for k, v in expected.items():
        if t.get(k) != v or (type(v) in (int, bool) and type(t.get(k)) is not type(v)):
            raise ValueError(f"unexpected text_config.{k}")
    if profile == "bf16" and "quantization_config" in config:
        raise ValueError("BF16 package declares a quantizer")
    if profile == "nvfp4":
        q = config["quantization_config"]
        if (q.get("quant_method") != "modelopt" or q.get("quant_algo") != "MIXED_PRECISION" or
                "kv_cache_quant_algo" not in q or q["kv_cache_quant_algo"] is not None):
            raise ValueError("not the shipped ModelOpt mixed-precision package")


def expected_text() -> tuple[dict, dict, set]:
    matrices = {"lm_head.weight": [202048, 6656], TEXT + "embed_tokens.weight": [202048, 6656]}
    norms = {TEXT + "norm.weight": [6656]}
    mlp_matrices = set()
    rows = {"q_proj": 4096, "k_proj": 256, "v_proj": 256, "gate_proj": 4096}
    for i in range(52):
        base = f"{TEXT}layers.{i}."
        for kind in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                     "post_feedforward_layernorm"):
            norms[base + kind + ".weight"] = [6656]
        for kind, size in rows.items():
            matrices[base + "self_attn." + kind + ".weight"] = [size, 6656]
        matrices[base + "self_attn.o_proj.weight"] = [6656, 4096]
        for kind, shape in (("gate_proj", [19968, 6656]), ("up_proj", [19968, 6656]),
                            ("down_proj", [6656, 19968])):
            name = base + "mlp." + kind + ".weight"
            matrices[name] = shape
            mlp_matrices.add(name)
    return matrices, norms, mlp_matrices


def check_text(entries: dict, profile: str) -> None:
    matrices, norms, mlps = expected_text()
    expected = {name: ("BF16", shape) for name, shape in norms.items()}
    for name, (n, k) in matrices.items():
        if profile == "bf16":
            expected[name] = ("BF16", [n, k])
        elif profile == "nvfp4":
            stem = name.removesuffix(".weight")
            expected[name] = ("U8", [n, k // 2])
            expected[stem + ".weight_scale"] = ("F8_E4M3", [n, k // 16])
            expected[stem + ".weight_scale_2"] = ("F32", [] if name in mlps else [1])
            if name in mlps:
                expected[stem + ".input_scale"] = ("F32", [])
    if entries.keys() != expected.keys():
        missing = sorted(expected.keys() - entries.keys())
        extra = sorted(entries.keys() - expected.keys())
        raise ValueError(f"text inventory differs: missing {missing[:5]}, unexpected {extra[:5]}")
    for name, (dtype, shape) in expected.items():
        item = entries[name]
        if (item["dtype"], item["shape"]) != (dtype, shape):
            raise ValueError(f"{name}: expected {dtype} {shape}, got {item['dtype']} {item['shape']}")


def byte_count(t: dict) -> int:
    lo, hi = t["data_offsets"]
    return hi - lo


def four_block_reference_ranges(text: dict, index: dict, shards: dict) -> list[dict]:
    """First local/local/local/global group plus untied embedding/head for a debug, not production, model."""
    first_group = tuple(f"{TEXT}layers.{i}." for i in range(4))
    anchors = {"lm_head.weight", TEXT + "norm.weight", TEXT + "embed_tokens.weight"}
    out = []
    for name, t in sorted(text.items()):
        if name not in anchors and not name.startswith(first_group):
            continue
        shard = index[name]
        data_start = shards[shard]["framing_bytes"]
        lo, hi = t["data_offsets"]
        out.append({"tensor": name, "shard": shard, "dtype": t["dtype"], "shape": t["shape"],
                    "file_start": data_start + lo, "file_end_exclusive": data_start + hi})
    return out


def census(profile: str, include_slice_ranges: bool = False) -> dict:
    name, rev = PACKAGES[profile]
    repo = f"meta-models/{name}"
    root = f"https://huggingface.co/{repo}/resolve/{rev}/"
    small = ["config.json", "model.safetensors.index.json", "tokenizer_config.json",
             "chat_template.jinja", "processor_config.json", "generation_config.json"]
    if profile == "nvfp4":
        small += ["hf_quant_config.json", "qat_quantization_spec.json"]
    blobs = {key: bounded_metadata(root + key) for key in small}
    config = unique_json(blobs["config.json"])
    check_config(config, profile)
    idx = unique_json(blobs["model.safetensors.index.json"])
    weights = idx["weight_map"]
    if not weights or any(not isinstance(s, str) or not SHARD_NAME.fullmatch(s)
                          for s in weights.values()):
        raise ValueError("invalid shard path in weight index")
    if profile == "nvfp4":
        q = config["quantization_config"]
        h = unique_json(blobs["hf_quant_config.json"])
        if h["producer"] != {"name": "modelopt", "version": "0.39.0"}:
            raise ValueError("unexpected ModelOpt publisher version")
        if any(q.get(k) != h["quantization"].get(k) for k in
               ("quant_algo", "kv_cache_quant_algo", "exclude_modules", "quantized_layers")):
            raise ValueError("ModelOpt and config quantization metadata differ")
    by_shard = {}
    for tensor, shard in weights.items():
        by_shard.setdefault(shard, set()).add(tensor)
    entries = {}
    shards = {}
    for shard, expected in sorted(by_shard.items()):
        ts, total, framing, sha = fetch_header(root + quote(shard, safe=""))
        if ts.keys() != expected:
            raise ValueError(f"{shard}: index/header membership differs")
        entries.update(ts)
        shards[shard] = {"size_bytes": total, "framing_bytes": framing, "header_sha256": sha,
                         "tensor_count": len(ts)}
    text = {k: v for k, v in entries.items() if k.startswith((TEXT, HEAD))}
    check_text(text, profile)
    text_bytes = sum(map(byte_count, text.values()))
    all_bytes = sum(map(byte_count, entries.values()))
    framing = sum(s["framing_bytes"] for s in shards.values())
    # The BF16 index counts tensor bytes; the ModelOpt index counts complete files.
    if idx["metadata"]["total_size"] != all_bytes + (framing if profile == "nvfp4" else 0):
        raise ValueError("index total_size uses neither the expected payload/file convention")
    ranges = four_block_reference_ranges(text, weights, shards) if profile == "bf16" else []
    slice_bytes = sum(x["file_end_exclusive"] - x["file_start"] for x in ranges)
    result = {"profile": profile, "repo": repo, "revision": rev,
            "metadata_sha256": {k: digest(v) for k, v in blobs.items()},
            "shards": shards, "text_tensors": len(text), "all_tensors": len(entries),
            "text_dtypes": dict(Counter(t["dtype"] for t in text.values())),
            "text_payload_bytes": text_bytes, "nontext_payload_bytes": all_bytes - text_bytes,
            "four_block_text_payload_bytes": slice_bytes if profile == "bf16" else None,
            "payload_hashes_verified": False}
    if include_slice_ranges and ranges:
        result["four_block_reference_ranges"] = ranges
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", nargs="+", choices=tuple(PACKAGES))
    parser.add_argument("--include-slice-ranges", action="store_true",
                        help="list absolute shard intervals for the truncated BF16 four-block reference")
    args = parser.parse_args(argv)
    try:
        report = [census(profile, args.include_slice_ranges) for profile in args.profiles]
    except (ValueError, OSError, KeyError, TypeError) as e:
        print(f"Muse source census: {e}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
