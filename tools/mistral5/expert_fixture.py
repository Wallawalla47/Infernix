"""Write one routed expert of the Mistral 5 checkpoint as fixtures for the MXFP4 expert tests.

usage: python -m tools.mistral5.expert_fixture CHECKPOINT PREFIX OUT_DIR
  e.g. python -m tools.mistral5.expert_fixture E:/Infernix-Models/sources/NemoChonk-Nano-95B-A7B-Preview \
           layers.5.experts.74. fixtures/l5e74

Writes, from the consolidated checkpoint's ``{PREFIX}w1.*`` and ``{PREFIX}w2.*`` words:
  up.bin, down.bin  each int32 rows, int32 k, then the packed codes [rows, k / 2] and scale words [rows, k / 32]
                    (infernix_mxfp4_exact_test's INFERNIX_MXFP4_MATRIX_FIXTURE takes either);
  record.bin        the expert's ``mxfp4_expert_rg16_v1`` record through the converter's own encoder
                    (tools/artifact/codecs/mxfp4_expert.py), which infernix_offloaded_moe_mxfp4_cpu_test compares
                    with its own packer: INFERNIX_MXFP4_EXPERT_FIXTURE=OUT_DIR.
Layer 5's expert 74 (``layers.5.experts.74.``) has the checkpoint's widest down rows (live scale words spanning
24-32 binades); an ordinary expert (e.g. ``layers.30.experts.1.``) spans 0-2.
"""
import argparse
import json
import struct
from pathlib import Path

import torch

from tools.artifact.codecs.mxfp4_expert import encode_mxfp4_expert_records


def read_u8(root: Path, index: dict, name: str) -> tuple[list[int], bytes]:
    path = root / index[name]
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        info = json.loads(f.read(n))[name]
        if info["dtype"] != "U8":
            raise ValueError(f"{name}: expected U8, got {info['dtype']}")
        begin, end = info["data_offsets"]
        f.seek(8 + n + begin)
        return info["shape"], f.read(end - begin)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("prefix", help="the expert's tensor prefix, e.g. layers.5.experts.74.")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    index = json.loads((args.checkpoint / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    args.out.mkdir(parents=True, exist_ok=True)
    words = {}
    for matrix, file in (("w1", "up.bin"), ("w2", "down.bin")):
        (rows, half), codes = read_u8(args.checkpoint, index, f"{args.prefix}{matrix}.weight")
        (srows, blocks), scales = read_u8(args.checkpoint, index, f"{args.prefix}{matrix}.weight_scale")
        if srows != rows or 16 * blocks != half:
            raise ValueError(f"{args.prefix}{matrix}: codes [{rows}, {half}] and scales [{srows}, {blocks}] disagree")
        (args.out / file).write_bytes(struct.pack("<ii", rows, 2 * half) + codes + scales)
        words[matrix] = (torch.frombuffer(bytearray(codes), dtype=torch.uint8).reshape(1, rows, half),
                         torch.frombuffer(bytearray(scales), dtype=torch.uint8).reshape(1, rows, blocks))
    (up_codes, up_scales), (down_codes, down_scales) = words["w1"], words["w2"]
    intermediate, hidden = up_codes.shape[1], 2 * up_codes.shape[2]
    record = encode_mxfp4_expert_records(up_codes, up_scales, down_codes, down_scales, (1, hidden, intermediate))
    (args.out / "record.bin").write_bytes(record)
    print(f"{args.prefix}: up [{intermediate}, {hidden}], down [{hidden}, {intermediate}], record {len(record)} bytes "
          f"-> {args.out}")


if __name__ == "__main__":
    main()
