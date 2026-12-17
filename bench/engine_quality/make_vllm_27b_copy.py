"""The 27B quality comparison's vLLM checkpoint: unsloth/Qwen3.8-27B-NVFP4 with only its token embedding replaced by
the embedding NInfer's official artifact holds, so vLLM, NInfer, TensorSharp and Infernix run one model.

NInfer's artifact (neroued/Qwen3.8-27B-nvfp4-NInfer, SHA256 74d2c571...) keeps Unsloth's NVFP4 and FP8 words
unchanged and stores the embedding as FP8 rows (E4M3 codes with one BF16 scale per row, object weight/000242). vLLM
loads only a BF16 embedding; an embedding row's output is BF16 in the model (the hidden states), so the table
bf16(code x scale) (the exact product, at most 12 significant bits, rounded once to nearest even) gives the same
model. The copy keeps every file as it is and overwrites the embedding tensor's bytes in place (the same dtype and
shape), so nothing else can change.

  python bench/engine_quality/make_vllm_27b_copy.py UNSLOTH_DIR NINFER_ARTIFACT OUT_DIR
"""
import json
import os
import shutil
import struct
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.artifact.reader import Artifact  # noqa: E402

NAME = "model.language_model.embed_tokens.weight"
EMBEDDING = "weight/000242"


def tensor_span(path: Path, name: str) -> tuple[int, int, str, list[int]]:
    with path.open("rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
    entry = header[name]
    begin, end = entry["data_offsets"]
    return 8 + size + begin, end - begin, entry["dtype"], entry["shape"]


ENCODING = "fp8_e4m3fn_row_bf16"   # E4M3 codes (n*k bytes), then one BF16 scale per row (2*n bytes)


def make_copy(source: Path, ninfer: str, out: Path) -> None:
    """Writes the copy into a staging directory beside `out` and renames it into place only when complete."""
    if out.exists():
        raise SystemExit(f"{out} exists")
    with Artifact(ninfer) as artifact:
        obj = next(o for o in artifact.objects if getattr(o, "id", "") == EMBEDDING)
        # The bytes below are decoded as FP8 rows with BF16 scales: refuse any other encoding or geometry.
        if getattr(obj, "format", None) != ENCODING or len(obj.shape) != 2:
            raise SystemExit(f"{EMBEDDING}: {getattr(obj, 'format', None)} {list(obj.shape)}, not {ENCODING} [n, k]")
        n, k = obj.shape
        if obj.bytes != n * k + 2 * n:
            raise SystemExit(f"{EMBEDDING}: {obj.bytes} bytes, not {n * k + 2 * n} for {ENCODING} [{n}, {k}]")
        # The destination's embedding must be BF16 [n, k] before anything is copied.
        offset, nbytes, dtype, shape = tensor_span(source / "model.safetensors", NAME)
        if dtype != "BF16" or shape != [n, k] or nbytes != 2 * n * k:
            raise SystemExit(f"{NAME}: {dtype} {shape}, not BF16 [{n}, {k}]")
        raw = torch.frombuffer(bytearray(artifact.read_object(obj.id)), dtype=torch.uint8)
    codes = raw[: n * k].reshape(n, k).view(torch.float8_e4m3fn)
    scales = raw[n * k: n * k + 2 * n].view(torch.bfloat16)
    staging = out.with_name(f"{out.name}.staging-{os.getpid()}")
    try:
        shutil.copytree(source, staging)
        target = staging / "model.safetensors"
        with target.open("r+b") as f:
            for first in range(0, n, 8192):
                last = min(n, first + 8192)
                # code x scale exactly in FP32 (4 + 8 significant bits), rounded once to BF16
                rows = (codes[first:last].to(torch.float32) * scales[first:last].to(torch.float32)[:, None]).to(torch.bfloat16)
                f.seek(offset + 2 * first * k)
                f.write(rows.contiguous().view(torch.uint8).numpy().tobytes())
        (staging / "ENGINE-COMPARE.txt").write_text(
            f"unsloth/Qwen3.8-27B-NVFP4 with {NAME} replaced by bf16(code x scale) of {ninfer} {EMBEDDING} "
            "(Infernix engine quality comparison, bench/engine_quality/make_vllm_27b_copy.py).\n", encoding="utf-8")
        os.replace(staging, out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    make_copy(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
    print("wrote", sys.argv[3])
    return 0


if __name__ == "__main__":
    sys.exit(main())
