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
from unittest.mock import patch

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


def layer_check(tower, path, run, native_cells, ordinary):
    """Compare fork taps, then restart each operation from the native input.

    Only the first pass is an unmodified reference. The second deliberately
    replaces the recorded intermediates *after* comparing each operation,
    to distinguish accumulated drift from a local implementation error.
    """
    enc = tower.vision_encoder
    layers = enc.transformer.layers
    first = layers[0]
    n = native_cells.shape[0] * 4
    size = 43 * n * 2048
    if len(layers) != 30 or path.stat().st_size != 2 * size:
        raise ValueError("unexpected Pixtral layer capture")
    trace = torch.from_file(str(path), size=size, dtype=torch.bfloat16).cuda().view(43, n, 2048)
    taps = [(enc.ln_pre, "patch", 0, True), (enc.ln_pre, "pre", 1, False),
            (first.attention_norm, "norm", 2, False), (first.attention.qkv_proj, "qkv", 3, False),
            (first.attention.attn, "rotated", 6, True), (first.attention.attn, "attention", 9, False),
            (first.ffn_norm, "residual", 10, True)]
    taps.extend((layer, f"layer{i}", 11 + i, False) for i, layer in enumerate(layers))
    taps.extend([(tower.pre_mm_projector_norm, "merge_norm", 41, False),
                 (tower.patch_merger.merging_layer, "unfold", 42, True)])
    reports = {}
    for replace in (False, True):
        metrics = {}

        def install(stack, module, name, plane, before):
            def check(value):
                if name == "rotated":
                    q, k, v = value
                    actual = torch.cat([a.reshape(n, 2048) for a in (q, k, v)], dim=1)
                else:
                    actual = value[0] if isinstance(value, tuple) else value
                width = 6144 if plane in (3, 6) else 8192 if plane == 42 else 2048
                native = trace[plane:plane + (3 if width == 6144 else 1)].reshape(-1, width)
                if name in metrics or native.numel() != actual.numel() or actual.dtype != native.dtype:
                    raise ValueError(f"bad tap {name}")
                metrics[name] = compare(native, actual.reshape(-1, width))
                if not replace:
                    return None
                if name == "rotated":
                    return tuple(a.reshape_as(q).contiguous() for a in native.chunk(3, dim=-1))
                replacement = native.view_as(actual).clone()
                return (replacement, *value[1:]) if isinstance(value, tuple) else replacement

            # The fork's compile decorator calls self.forward directly
            # in eager mode, bypassing torch.nn.Module's hook machinery.
            forward = module.forward

            def observe(*values, **kwargs):
                if before:
                    replacement = check(values)
                    if replacement is not None:
                        values = replacement
                output = forward(*values, **kwargs)
                if not before:
                    replacement = check(output)
                    if replacement is not None:
                        return replacement
                return output

            stack.enter_context(patch.object(module, "forward", observe))

        with ExitStack() as stack:
            for tap in taps:
                install(stack, *tap)
            if not replace:
                activations = {}
                ffn = first.feed_forward

                def projected(_module, _inputs, output):
                    activations["pair"] = output[0].detach().clone()

                def consumed(_module, inputs):
                    activations["active"] = inputs[0].detach().clone()

                stack.callback(ffn.gate_up_proj.register_forward_hook(projected).remove)
                stack.callback(ffn.down_proj.register_forward_pre_hook(consumed).remove)
            result = run()
        if len(metrics) != len(taps) or (not replace and not torch.equal(result, ordinary)):
            missing = {key for _, key, _, _ in taps}.difference(metrics)
            raise ValueError(f"missing taps {missing}, changed words {int((result != ordinary).sum())}")
        mode = "reset" if replace else "natural"
        reports[mode] = dict(taps=metrics, cells=compare(native_cells, result))
        if not replace:
            gate, up = activations["pair"].double().chunk(2, dim=-1)
            actual = activations["active"]
            if actual.shape != gate.shape or actual.dtype != torch.bfloat16:
                raise ValueError("unexpected fork SwiGLU")
            sig = gate / (1.0 + (-gate).exp())
            single = (sig * up).bfloat16()
            double = (sig.bfloat16().double() * up).bfloat16()
            reports[mode]["swiglu"] = dict(count=actual.numel(), single=int((actual != single).sum()),
                                           double=int((actual != double).sum()))
            print("fork SwiGLU", reports[mode]["swiglu"], flush=True)
        print(mode, {k: (v["different"], round(v["rel_l2"], 7)) for k, v in metrics.items()
                     if k in {"patch", "pre", "norm", "qkv", "rotated", "attention", "residual",
                              "layer0", "layer14", "layer29", "merge_norm", "unfold"}}, flush=True)
    return reports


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
        layers = args.trace / f"{key}.layers.bf16"
        if layers.exists():
            rows[key]["layers"] = layer_check(tower, layers, run, native, actual)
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
