"""Independent Torch CPU reference for the tiny mixed Muse tower fixture."""
import argparse
import json
import os
from pathlib import Path
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ATEN_CPU_CAPABILITY"] = "default"
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    import torch
    import torch.nn.functional as f

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    h, ffn = 64, 128
    def bf(x):
        return x.to(torch.bfloat16).float()

    def bias(n):
        return (torch.arange(n) % 5 - 2).float() / 64

    def dense(n, k, salt):
        w = torch.zeros(n, k)
        for r in range(n):
            w[r, (r * 9 + salt) % k] += 0.5
            w[r, (r * 3 + salt + 1) % k] -= 0.125
        return w

    def mx(n, k, salt):
        w = torch.zeros(n, k)
        for r in range(n):
            a, b = (r + salt) % k, (r + salt + k // 2) % k
            w[r, a] = 2. ** ((r + a // 32) % 2 - 1)
            w[r, b] = -0.40625 * 2. ** ((r + b // 32) % 2 - 1)
        return w

    def nv():
        w = torch.zeros(ffn, h)
        for r in range(ffn):
            j = (r % h) & ~1
            w[r, j] = 0.5
            w[r, j + 1] = -0.5
        return w

    def dynamic(x):
        groups = x.reshape(-1, 32)
        maxima = groups.abs().amax(-1, keepdim=True)
        raw = maxima * (1.0 / 448)
        exponent = torch.where(raw > 0, raw.log2().ceil(), -127)
        scale = exponent.exp2()
        encoded = (groups / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float()
        return (encoded * scale).reshape_as(x)

    def linear(x, w, b=None, mx_dynamic=False):
        x = bf(x)
        if mx_dynamic:
            x = dynamic(x)
        return bf(f.linear(x, w, b))

    def norm(x):
        return f.layer_norm(x.bfloat16(), (h,), torch.ones(h).bfloat16(), bias(h).bfloat16(), 1e-5).float()

    perm = torch.tensor([0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15])
    pixels = (((torch.arange(16 * 8) * 19) % 23 - 11).float() * 0.07).view(16, 8)
    patch = linear(pixels, dense(h, 8, 5))
    pos = dense(16, h, 11).reshape(4, 4, h).permute(2, 0, 1)[None]
    ny, nx = torch.meshgrid(torch.arange(2), torch.arange(4), indexing="ij")
    sampling = torch.stack(((nx + 0.5) / 2 - 1, (ny + 0.5) - 1), -1)[None]
    pos_interp = f.grid_sample(pos, sampling, mode="bilinear", padding_mode="zeros", align_corners=False)
    pos_interp = pos_interp[0].permute(1, 2, 0).reshape(8, h).repeat(2, 1)
    base = norm(bf(patch + bf(pos_interp)))[perm]

    inv = 1. / 10000. ** (torch.arange(0, 16, 2).float() / 16)
    wh1 = torch.stack((nx.flatten() + 1, ny.flatten() + 1), -1).repeat(2, 1)[perm]
    angle = (wh1[..., None] * inv).reshape(16, 16)
    angle = torch.cat((angle, angle), -1)[:, None, :]
    cos, sin = bf(angle.cos()), bf(angle.sin())
    def rotate(x):
        a, b = x.chunk(2, -1)
        return bf(x * cos + torch.cat((-b, a), -1) * sin)

    def layer(global_attention, mx_dynamic):
        qkv = linear(norm(base), mx(3*h, h, 1), bias(3*h), mx_dynamic).reshape(16, 3, 2, 32)
        q, k, v = rotate(qkv[:, 0]), rotate(qkv[:, 1]), qkv[:, 2]
        parts = []
        span = 8 if global_attention else 4
        for i in range(0, 16, span):
            qh, kh, vh = (x[i:i + span].transpose(0, 1) for x in (q, k, v))
            scores = bf(bf(qh @ kh.transpose(-1, -2)) * (32 ** -0.5))
            parts.append(bf(bf(scores.softmax(-1)) @ vh).transpose(0, 1).reshape(span, h))
        a = bf(base + linear(torch.cat(parts, 0), mx(h, h, 2), bias(h), mx_dynamic))
        u = bf(f.gelu(linear(norm(a), nv(), bias(ffn)), approximate="none"))
        return bf(a + linear(u, mx(h, ffn, 3), bias(h), mx_dynamic))

    def projector(x):
        x = norm(x[perm.argsort()]).reshape(2, 2, 4, h)
        x = x.reshape(2, 1, 2, 2, 2, h).permute(0, 1, 3, 5, 2, 4).reshape(4, 4 * h)
        x = bf(f.gelu(linear(x, dense(32, 4 * h, 2)), approximate="none"))
        x = bf(f.gelu(linear(x, dense(32, 32, 3)), approximate="none"))
        x = linear(x, dense(16, 32, 6))
        return bf(x * (x.square().mean(-1, keepdim=True) + 1e-5).pow(-0.5))

    wide = layer(True, True)
    trace = {name: y.flatten().tolist() for name, y in
             (("base", base), ("local", layer(False, True)), ("wide", wide),
              ("a16", layer(True, False)), ("projected", projector(wide)))}
    args.fixture.write_bytes((json.dumps(trace, separators=(",", ":")) + "\n").encode())
    print(f"Independent single-thread CPU synthetic vision layer: rows=16, width={h}, "
          f"FF={ffn}, trace values={sum(len(x) for x in trace.values())}, elapsed={time.monotonic()-start:.3f}s")


if __name__ == "__main__":
    main()
