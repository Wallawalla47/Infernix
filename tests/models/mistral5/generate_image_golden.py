"""Golden image encodings for the Mistral 5 image test (models/mistral5/frontend/image.cpp).

Each case is an image encoded by mistral-common's ImageEncoder with the checkpoint's tekken.json (patch 14, max side
1540, merge 2): a small PNG (seeded random pixels in a PIL mode) stored whole, or a larger RGB image of formula pixels
(formula_rgb, recomputed by the C++ test). Recorded: the token grid (cells across and down; the [IMG] / [IMG_BREAK] /
[IMG_END] ids) and the processed float32 image (C, H, W): its SHA-256, a weighted sum of its bits (bits_checksum, which
the C++ test recomputes), and its values whole up to MAX_STORED_VALUES or SAMPLES of them at a fixed stride. The resize
is OpenCV's INTER_AREA, so OpenCV's version is recorded with mistral-common's.

usage: python -I generate_image_golden.py TEKKEN_JSON GOLDEN_JSON   (the mistral-common venv, with opencv-python-headless)
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os

import cv2
import mistral_common
import numpy as np
from mistral_common.protocol.instruct.chunk import ImageChunk
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from PIL import Image

MAX_STORED_VALUES = 3 * 28 * 56
SAMPLES = 512  # values sampled at a fixed stride from a larger output (an error bound when it is not bit-equal)
MAX_PNG_PIXELS = 112 * 112  # larger images are formula pixels (formula_rgb), which the C++ test recomputes

# (name, mode, width, height): every resize regime of INTER_AREA (integer and fractional shrinking, enlarging, mixed),
# the 1540 cap with half-to-even rounding, extreme aspects, and each mode's path to RGB.
CASES = [
    ("rgb 1x1 (enlarge)", "RGB", 1, 1),
    ("rgb 28x28 (exact)", "RGB", 28, 28),
    ("rgb 29x27 (mixed)", "RGB", 29, 27),
    ("rgb 13x41 (enlarge)", "RGB", 13, 41),
    ("rgb 56x84 (exact)", "RGB", 56, 84),
    ("rgb 100x37", "RGB", 100, 37),
    ("rgb 112x111", "RGB", 112, 111),
    ("rgb 224x168 (2x)", "RGB", 224, 168),
    ("rgb 300x200", "RGB", 300, 200),
    ("rgb 1540x1540 (max)", "RGB", 1540, 1540),
    ("rgb 1541x700 (cap)", "RGB", 1541, 700),
    ("rgb 3080x1000 (cap 2x)", "RGB", 3080, 1000),
    ("rgb 2000x1001 (cap)", "RGB", 2000, 1001),
    ("rgb 3080x1009 (cap, tie 504.5 -> 504: 18 rows)", "RGB", 3080, 1009),
    ("rgb 3080x56 (whole factor 2)", "RGB", 3080, 56),
    ("rgb 4620x84 (whole factor 3)", "RGB", 4620, 84),
    ("rgb 4x3000 (extreme)", "RGB", 4, 3000),
    ("rgb 5000x3 (extreme)", "RGB", 5000, 3),
    ("rgba 40x30", "RGBA", 40, 30),
    ("rgba 90x61", "RGBA", 90, 61),
    ("l 33x47", "L", 33, 47),
    ("la 50x20", "LA", 50, 20),
    ("p transparent 37x23", "P", 37, 23),
]

# Other containers through the media decoder (Pillow decodes JPEG with libjpeg-turbo and WebP with libwebp; the
# decoder's own codecs may round differently, which the test reports): (name, format, save options, mode, width,
# height).
ENCODED = [
    ("jpeg 4:2:0 64x48", "JPEG", {"quality": 90}, "RGB", 64, 48),
    ("jpeg 4:4:4 64x48", "JPEG", {"quality": 90, "subsampling": 0}, "RGB", 64, 48),
    ("jpeg gray 40x40", "JPEG", {"quality": 90}, "L", 40, 40),
    ("webp lossless rgba 40x30", "WEBP", {"lossless": True}, "RGBA", 40, 30),
    ("webp lossy 64x48", "WEBP", {"quality": 90}, "RGB", 64, 48),
]


MASK64 = (1 << 64) - 1


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return x ^ (x >> 31)


def formula_rgb(width: int, height: int, seed: int) -> np.ndarray:
    """Byte (y, x, c) = splitmix64(seed * 2^32 + (y * width + x) * 3 + c) & 255, vectorised (the C++ test's formula)."""
    index = (np.arange(height * width * 3, dtype=np.uint64) + np.uint64((seed << 32) & MASK64))
    with np.errstate(over="ignore"):
        x = index + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x & np.uint64(255)).astype(np.uint8).reshape(height, width, 3)


def bits_checksum(values: np.ndarray) -> int:
    """Sum over i of bits(v_i) * ((i * 0x9E3779B97F4A7C15 + 1) | 1), mod 2^64: any one changed value changes it."""
    bits = np.ascontiguousarray(values, dtype=np.float32).reshape(-1).view(np.uint32).astype(np.uint64)
    with np.errstate(over="ignore"):
        weights = (np.arange(bits.size, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(1)) | np.uint64(1)
        return int(np.sum(bits * weights, dtype=np.uint64))


def make_image(mode: str, width: int, height: int, seed: int, fmt: str = "PNG", options: dict | None = None) -> bytes:
    rng = np.random.default_rng(seed)
    if mode == "P":
        image = Image.fromarray(rng.integers(0, 16, (height, width), dtype=np.uint8), mode="L").convert("P")
        palette = rng.integers(0, 256, 16 * 3, dtype=np.uint8).tolist()
        image.putpalette(palette)
        image.info["transparency"] = 3  # palette index 3 transparent (PNG tRNS)
    else:
        channels = {"RGB": 3, "RGBA": 4, "L": 1, "LA": 2}[mode]
        pixels = rng.integers(0, 256, (height, width, channels), dtype=np.uint8)
        if mode in ("RGBA", "LA"):  # alpha in every regime: opaque, transparent and between
            pixels[..., -1] = np.where(rng.random((height, width)) < 0.3, 255, pixels[..., -1])
            pixels[..., -1] = np.where(rng.random((height, width)) < 0.1, 0, pixels[..., -1])
        image = Image.fromarray(pixels[..., 0] if channels == 1 else pixels, mode=mode)
    out = io.BytesIO()
    if fmt == "PNG":
        image.save(out, format="PNG", **({"transparency": 3} if mode == "P" else {}))
    else:
        image.save(out, format=fmt, **(options or {}))
    return out.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tekken")
    parser.add_argument("golden")
    args = parser.parse_args()
    tokenizer = MistralTokenizer.from_file(args.tekken)
    encoder = tokenizer.instruct_tokenizer.image_encoder
    assert encoder is not None, "the tekken.json has no image config"
    config = encoder.image_config
    out = []
    every = [(n, m, w, h, "PNG", {}) for n, m, w, h in CASES] + [(n, m, w, h, f, o) for n, f, o, m, w, h in ENCODED]
    for seed, (name, mode, width, height, fmt, options) in enumerate(every):
        formula = width * height > MAX_PNG_PIXELS
        if formula:
            assert mode == "RGB" and fmt == "PNG"
            encoded = None
            image = Image.fromarray(formula_rgb(width, height, seed), mode="RGB")
        else:
            encoded = make_image(mode, width, height, 20261218 + seed, fmt, options)
            image = Image.open(io.BytesIO(encoded))
        encoding = encoder(ImageChunk(image=image))
        tokens = list(encoding.tokens)
        cols = tokens.index(encoder.special_ids.img_break) if encoder.special_ids.img_break in tokens else len(tokens) - 1
        rows = len(tokens) // (cols + 1)
        processed = np.ascontiguousarray(encoding.image, dtype=np.float32)
        entry = {"name": name, "mode": mode, "width": width, "height": height, "cols": cols, "rows": rows,
                 "token_count": len(tokens), "shape": list(processed.shape),
                 "bits_checksum": str(bits_checksum(processed)),
                 "sha256": hashlib.sha256(processed.tobytes()).hexdigest()}
        if formula:
            entry["formula_seed"] = seed
        else:
            entry["format"] = fmt
            entry["encoded_base64"] = base64.b64encode(encoded).decode("ascii")
        flat = processed.reshape(-1)
        if flat.size <= MAX_STORED_VALUES:
            entry["values_base64"] = base64.b64encode(flat.tobytes()).decode("ascii")
        else:
            stride = flat.size // SAMPLES
            entry["sample_stride"] = stride
            entry["samples_base64"] = base64.b64encode(flat[::stride][:SAMPLES].tobytes()).decode("ascii")
        out.append(entry)
    with open(args.tekken, "rb") as f:
        tekken_sha = hashlib.sha256(f.read()).hexdigest()
    golden = {"mistral_common": mistral_common.__version__, "opencv": cv2.__version__, "numpy": np.__version__,
              "tekken_sha256": tekken_sha, "tekken_json_bytes": os.path.getsize(args.tekken),
              "image_patch_size": config.image_patch_size, "max_image_size": config.max_image_size,
              "spatial_merge_size": config.spatial_merge_size,
              "ids": {"img": encoder.special_ids.img, "img_break": encoder.special_ids.img_break,
                      "img_end": encoder.special_ids.img_end},
              "cases": out}
    with open(args.golden, "w", encoding="utf-8", newline="\n") as f:
        json.dump(golden, f, indent=1)
        f.write("\n")
    print(f"{len(out)} images, {sum('values_base64' in c for c in out)} with stored values")


if __name__ == "__main__":
    main()
