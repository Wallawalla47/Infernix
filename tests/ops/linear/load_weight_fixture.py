"""Make the optional 512 x 3072 real-weight cases for infernix_ops_linear_test load_weight.

From the repository root with Python 3.11:
    python tests/ops/linear/load_weight_fixture.py CHECKPOINT OUTPUT
    infernix_ops_linear_test load_weight OUTPUT
"""

import argparse
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.artifact.codecs.fp8_g32 import rows16_scale_plane
from tools.convert.quantization.groupwise import quantize_matrix


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    index = args.checkpoint / "consolidated.safetensors.index.json"
    files = json.loads(index.read_text(encoding="utf-8"))["weight_map"]

    def rows(name: str) -> torch.Tensor:
        with safe_open(args.checkpoint / files[name], framework="pt", device="cpu") as shard:
            return shard.get_slice(name)[:512]

    gdp = rows("layers.4.attention.wq.weight")
    q8 = quantize_matrix(gdp, "q8_g32_fp16", device="cpu")
    query = rows("layers.5.attention.indexer.wq_b.weight")
    scale = rows("layers.5.attention.indexer.wq_b.qscale_weight")
    assert gdp.shape == query.shape == (512, 3072) and gdp.dtype == query.dtype == torch.bfloat16
    assert scale.shape == (512, 96) and scale.dtype == torch.float32

    # ML5 model.py quantize_weight_to_mxfp8 on CPU. Read the original FP32 scales before
    # checking that the BF16 auxiliary words retain them exactly.
    exponent = torch.frexp(scale).exponent + 126
    assert torch.all((3 <= exponent) & (exponent <= 246))
    assert torch.equal(scale, torch.ldexp(torch.ones_like(scale), exponent - 127))
    scaled = query.float().view(512, 96, 32) / scale.unsqueeze(-1)
    codes = scaled.clamp(-448, 448).to(torch.float8_e4m3fn)
    with args.output.open("wb") as out:
        for plane in (gdp, q8.codes, q8.scales, query, scale.bfloat16(), codes, rows16_scale_plane(exponent.byte())):
            out.write(plane.contiguous().view(torch.uint8).numpy().tobytes())


if __name__ == "__main__":
    main()
