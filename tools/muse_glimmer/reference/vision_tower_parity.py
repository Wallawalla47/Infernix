"""Compare Infernix's vision tower with Transformers' own MuseGlimmerVisionModel on the NVFP4 release's weights.

infernix_muse_glimmer_vision_tower_real_test writes its image and its video when INFERNIX_TEST_MUSE_VISION_DUMP names a
directory: the patch bytes, the CPU reference's input to every block, its projected rows and the GPU tower's. This runs the
official model code in FP32 over the same patches: the embedding, every block from the CPU reference's input to it, the
projector, and the whole tower end to end. The stored weights are decoded here from the source shard, and the MXFP8
projections' inputs are quantized to E4M3 with a shared exponent per 32 values, as the release's recipe does.

  python vision_tower_parity.py <dump directory> <NVFP4 source directory> <modeling_muse_glimmer.py and configuration_... directory>

The last directory holds the two files of the Transformers commit the design document pins: release 5.26 implements version
1.0 only (no video pooling, transposed position table). Needs torch and transformers; runs on the CPU.
"""

import importlib.util
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

PACKAGE = "transformers.models.muse_glimmer"
BLOCK_LIMIT = 0.05  # a block's update against the official one's: the test's own limit
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def load(directory: Path, name: str):
    """A file of the pinned commit as a module of the installed package, for its relative imports."""
    spec = importlib.util.spec_from_file_location(f"{PACKAGE}.{name}", directory / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def e4m3(codes: torch.Tensor) -> torch.Tensor:
    codes = codes.to(torch.int32)
    exponent, mantissa = codes >> 3 & 15, (codes & 7).float()
    value = torch.where(exponent == 0, mantissa * 2.0**-9, (1 + mantissa / 8) * torch.exp2(exponent.float() - 7))
    return torch.where(codes >= 128, -value, value)


def mxfp8(x: torch.Tensor) -> torch.Tensor:
    """E4M3 values with the least shared power-of-two scale per 32 that keeps them within 448."""
    groups = x.reshape(*x.shape[:-1], -1, 32)
    largest = groups.abs().amax(-1, keepdim=True)
    scale = torch.exp2(torch.ceil(torch.log2(largest.clamp_min(2.0**-100) / 448)))
    scaled = groups / scale
    step = torch.exp2(torch.floor(torch.log2(scaled.abs().clamp_min(2.0**-6))) - 3)
    return ((scaled / step).round() * step).clamp(-448, 448).mul(scale).reshape(x.shape)


def weights(source: Path) -> dict[str, torch.Tensor]:
    out = {}
    with safe_open(source / "model-00005-of-00005.safetensors", "pt") as shard:
        names = set(shard.keys())
        for name in names:
            if name.endswith((".weight_scale", ".weight_scale_2", ".weight_scale_inv")):
                continue
            value = shard.get_tensor(name)
            if name + "_scale_inv" in names:  # MXFP8: the field holds the shared exponents
                exponents = shard.get_tensor(name + "_scale_inv").float() - 127
                value = e4m3(value.view(torch.uint8)) * torch.exp2(exponents).repeat_interleave(32, -1)
            elif name + "_scale_2" in names:  # NVFP4: two E2M1 codes a byte, the first in the low half
                codes = torch.stack([value & 15, value >> 4], -1).flatten(-2).to(torch.int64)
                value = torch.where(codes >= 8, -1.0, 1.0) * E2M1[codes & 7]
                value = value * e4m3(shard.get_tensor(name + "_scale").view(torch.uint8)).repeat_interleave(16, -1)
                value = value * shard.get_tensor(name + "_scale_2")
            out[name.removeprefix("model.")] = value.float()
    return out


def distance(got: torch.Tensor, want: torch.Tensor, base: torch.Tensor | float = 0.0) -> float:
    return float((got - want).double().norm() / (want - base).double().norm())


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    dump, source, code = map(Path, sys.argv[1:])
    importlib.import_module(PACKAGE)
    config_module = load(code, "configuration_muse_glimmer")
    modeling = load(code, "modeling_muse_glimmer")
    raw = json.loads((source / "config.json").read_text(encoding="utf-8"))
    vision = {k: v for k, v in raw["vision_config"].items()}
    vision["rope_parameters"] = {**vision["rope_parameters"], "rope_type": "axial"}
    config = config_module.MuseGlimmerConfig(vision_config=vision, **{k: raw[k] for k in (
        "out_hidden_size", "projector_hidden_size", "projector_hidden_act")})
    config.vision_config._attn_implementation = "eager"
    torch.set_grad_enabled(False)
    tower = modeling.MuseGlimmerVisionModel(config.vision_config).float().eval()
    adapter = modeling.MuseGlimmerVisionAdapter(config).float().eval()
    stored = weights(source)

    def take(module, prefix):
        module.load_state_dict({k.removeprefix(prefix): v for k, v in stored.items() if k.startswith(prefix)}, strict=True)

    take(tower, "vision_tower.")
    take(adapter, "vision_adapter.")
    projection = stored["vision_projection.weight"]
    for block in tower.layers:
        for linear in (block.attn.q_proj, block.attn.k_proj, block.attn.v_proj, block.attn.proj, block.mlp.fc2):
            linear.register_forward_pre_hook(lambda _, args: (mxfp8(args[0]),))

    def project(hidden):
        rows = adapter(hidden) @ projection.T
        return rows * torch.pow(rows.pow(2).mean(-1, keepdim=True) + raw["text_config"]["rms_norm_eps"], -0.5)

    ok = True
    for path in sorted(dump.glob("*.bin")):
        data = path.read_bytes()
        t, h, w, pool, layers = struct.unpack("<5I", data[:20])
        rows = t * h * w
        patches = torch.from_numpy(np.frombuffer(data, np.uint8, rows * 1176, 20).copy()).reshape(rows, 1176).float()
        patches = patches / 127.5 - 1
        values = torch.from_numpy(np.frombuffer(data, np.float32, -1, 20 + rows * 1176).copy())
        stream = values[: (layers + 1) * rows * 1536].reshape(layers + 1, rows, 1536)
        reference, device = values[stream.numel():].reshape(2, -1, projection.shape[0])
        grid = torch.tensor([[t, h, w]])

        # Each block as the model calls it, from the reference's input to it; what it got in the whole run is kept aside.
        updates, runs = [], []
        hooks = []
        for i, block in enumerate(tower.layers):
            def hook(module, args, kwargs, output, i=i):
                runs.append((distance(args[0], stream[i]), kwargs))
            hooks.append(block.register_forward_hook(hook, with_kwargs=True))
        whole = project(tower(patches, grid, pool_factor=pool).last_hidden_state)
        for hook in hooks:
            hook.remove()
        for i, block in enumerate(tower.layers):
            updates.append(distance(stream[i + 1], block(stream[i], **runs[i][1]), stream[i]))
        worst = max(range(layers), key=updates.__getitem__)
        # The reference's last stream through the official output path: a tower whose blocks return it.
        keep = [block.forward for block in tower.layers]
        for block in tower.layers:
            block.forward = lambda hidden, **_: stream[layers]
        tail = project(tower(patches, grid, pool_factor=pool).last_hidden_state)
        for block, forward in zip(tower.layers, keep):
            block.forward = forward
        print(f"{path.stem} {t} x {h} x {w}, against the official code in FP32:")
        print(f"  embedded patches: CPU reference {runs[0][0]:.4f}")
        print(f"  a block's update from the same input: CPU reference {sum(updates) / layers:.4f} mean, {updates[worst]:.4f} worst (block {worst})")
        print(f"  last norm, pooling, merge, adapter and projection from the same stream: CPU reference {distance(reference, tail):.4f}")
        print(f"  the whole tower: CPU reference {distance(reference, whole):.4f}, GPU tower {distance(device, whole):.4f}")
        ok = ok and runs[0][0] < BLOCK_LIMIT and updates[worst] < BLOCK_LIMIT and distance(reference, tail) < BLOCK_LIMIT
    print("OK" if ok else "FAILED: a step differs from the official code")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
