"""Compare the Nano cell projection to the pinned vLLM fork.

Run in the R1 venv under the shared GPU protocol. The native test
emits planar FP32 samples and final BF16 cells. This check reads only
the released vision parameters, without loading a language model.
"""
import argparse
from contextlib import ExitStack
from dataclasses import fields
from datetime import timedelta
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch
from safetensors import safe_open

from r1_capture import fork_commit

FORK = "16916ca8d880553d3fa46e40715654c1b6d2f2c3"


def load_tower(source):
    from vllm.model_executor.models import pixtral as px
    from vllm.model_executor.layers.layernorm import RMSNorm

    config = json.loads((source / "params.json").read_text(encoding="utf-8"))
    vision = config["vision_encoder"]
    args = px.VisionEncoderArgs(**{k.name: vision[k.name] for k in fields(px.VisionEncoderArgs) if k.name in vision})
    with torch.device("cuda"):
        model = SimpleNamespace(
            vision_args=args, vision_encoder=px.VisionTransformer(args),
            patch_merger=px.PatchMerger(args.hidden_size, args.spatial_merge_size),
            pre_mm_projector_norm=RMSNorm(args.hidden_size, eps=config["norm_eps"]),
            vision_language_adapter=px.VisionLanguageAdapter(args, dim=config["dim"]))
    # MistralLarge5ForConditionalGeneration sets these two choices in
    # nvidia/model.py after constructing the Pixtral modules.
    model.vision_language_adapter.gelu.approximate = "tanh" if vision["projector_gelu_tanh_approximate"] else "none"
    index = json.loads((source / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    modules = {key: value for key, value in vars(model).items() if isinstance(value, torch.nn.Module)}
    expected = {key for key in index if key.partition(".")[0] in modules}
    used = set()
    with ExitStack() as files:
        handles = {f: files.enter_context(safe_open(str(source / f), framework="pt", device="cpu"))
                   for f in {index[key] for key in expected}}

        def take(name):
            if name in used:
                raise ValueError(f"duplicate {name}")
            used.add(name)
            return handles[index[name]].get_tensor(name)

        for prefix, module in modules.items():
            module.eval()
            for name, param in module.named_parameters():
                name = f"{prefix}.{name}"
                if ".qkv_proj." in name:
                    value = torch.cat([take(name.replace(".qkv_proj.", f".{part}.")) for part in ("wq", "wk", "wv")])
                elif ".gate_up_proj." in name:
                    value = torch.cat([take(name.replace(".gate_up_proj.", f".{part}.")) for part in ("w1", "w3")])
                else:
                    value = take(name.replace(".o_proj.", ".wo.").replace(".down_proj.", ".w2."))
                if value.shape != param.shape or value.dtype != torch.bfloat16 or param.dtype != value.dtype:
                    raise ValueError(f"{name}: {value.shape} {value.dtype} vs {param.shape} {param.dtype}")
                param.copy_(value)
    if used != expected or len(used) != 276:
        raise ValueError("incomplete Pixtral checkpoint")
    return model


def compare(a, b):
    delta = a.double() - b.double()
    norms = torch.linalg.vector_norm(b.double(), dim=-1)
    rel = torch.linalg.vector_norm(delta, dim=-1) / norms
    cos = torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=-1)
    return dict(different=int((a != b).sum()), max_abs=delta.abs().max().item(), worst_cell=rel.argmax().item(),
                max_rel_l2=rel.max().item(), rel_l2=(delta.norm() / b.double().norm()).item(),
                min_cosine=cos.min().item())


@torch.inference_mode()
def capture(args):
    from vllm.model_executor.models.pixtral import PixtralForConditionalGeneration
    tower = load_tower(args.source)
    rows = {}
    for cols, height in [(1, 1), (7, 3), (2, 55), (55, 2), (55, 55)]:
        key = f"{cols}x{height}"
        pixels = torch.from_file(str(args.trace / f"{key}.pixels.f32"), size=cols * height * 28 * 28 * 3,
                                 dtype=torch.float32).reshape(3, height * 28, cols * 28).cuda()
        native = torch.from_file(str(args.trace / f"{key}.cells.bf16"), size=cols * height * 3072,
                                 dtype=torch.bfloat16).reshape(-1, 3072)

        def run():
            output, = PixtralForConditionalGeneration._process_image_input(tower, {"images": [pixels]})
            if output.dtype != native.dtype or output.shape != native.shape or not output.isfinite().all():
                raise ValueError(f"{key} output type or data")
            return output.cpu()

        actual, repeat = run(), run()
        rows[key] = dict(native=compare(native, actual), repeat=compare(repeat, actual))
        print(key, rows[key], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "trace", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or fork_commit() != FORK:
        parser.error("need a fresh output and the pinned fork")
    from vllm import distributed as dist
    from vllm.config import VllmConfig, set_current_vllm_config
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory() as tmp, set_current_vllm_config(VllmConfig()):
        init = (Path(tmp) / "rendezvous").as_uri()
        dist.init_distributed_environment(1, 0, init, 0, timeout=timedelta(seconds=60))
        try:
            dist.ensure_model_parallel_initialized(1, 1)
            torch.set_default_dtype(torch.bfloat16)
            report = dict(fork=FORK, device=torch.cuda.get_device_name(), cells=capture(args))
            with args.out.open("x", encoding="utf-8") as f:
                json.dump(report, f, indent=2, allow_nan=False)
        finally:
            dist.destroy_model_parallel()
            dist.destroy_distributed_environment()


if __name__ == "__main__":
    main()
