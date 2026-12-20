"""Reproduce Muse media fixtures with the optional PyTorch CPU reference.

TorchVision 0.27+ delegates the RGB24 Lanczos resize to this ATen operator with
antialiasing and no aligned corners. Use the scalar CPU backend so the fixture
does not depend on which SIMD kernel the validation machine dispatches to.
"""
import argparse
import json
import os
from pathlib import Path
import struct
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ATEN_CPU_CAPABILITY"] = "default"
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"


def fnv(buf):
    h = 0xcbf29ce484222325
    for x in buf:
        h = ((h ^ x) * 0x100000001b3) & 0xffffffffffffffff
    return f"{h:016x}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    import torch
    from torch.nn.functional import interpolate

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cases = [
        (7, 11, 28, 28), (57, 76, 28, 56), (105, 163, 56, 112), (97, 13, 28, 84),
        (3, 43, 3, 9), (73, 2, 8, 2), (1, 1, 56, 56), (13, 21, 13, 21), (67, 193, 1, 1),
        (101, 163, 37, 49), (29, 19, 57, 71), (3, 19, 80, 19),
    ]
    resize = []
    for salt, (h, w, oh, ow) in enumerate(cases):
        i = torch.arange(h * w * 3, dtype=torch.int64, device="cpu")
        rgb = ((i * 37 + (i // 11) * 19) ^ ((i // 9) * 131 + salt * 73)).bitwise_and(255)
        a = rgb.to(torch.uint8).reshape(1, h, w, 3).permute(0, 3, 1, 2)
        b = interpolate(a, size=(oh, ow), mode="lanczos", align_corners=False, antialias=True)
        c = interpolate(a.contiguous(), size=(oh, ow), mode="lanczos", align_corners=False, antialias=True)
        assert torch.equal(b, c), (h, w, oh, ow)
        samples = bytes(b.permute(0, 2, 3, 1).contiguous().flatten().tolist())
        resize.append({"input": [h, w], "output": [oh, ow], "fnv": fnv(samples)})
    video = []
    videos = [(1, None), (2, None), (17, 24.), (48, 30.), (99, 24.), (49, 1.), (901, 3.),
              (1147, 7.5), (40, 4.4), (6149, 29.97), (25331, 30.), (2159, 60.), (1042, 2.1), (360, 60.), (706, 24.)]
    for total, fps in videos:
        nominal = fps or 24.
        count = max(2, min(600, total, max(2, int(total * 2 / nominal))) // 2 * 2)
        picks = torch.linspace(0, total - 1, count, dtype=torch.float64, device="cpu").long().tolist()
        samples = b"".join(struct.pack("<Id", x, x / nominal) for x in picks)
        row = {"frames": total, "fps": fps, "count": count, "fnv": fnv(samples)}
        # Explicit regression vectors from the pinned Transformers selection rule.
        if total in (1, 360, 706):
            row["indices"] = picks
        video.append(row)
    result = {"backend": str(torch.__version__), "resize": resize, "video": video}
    args.fixture.write_bytes((json.dumps(result, indent=2) + "\n").encode())
    print(f"{torch.__version__} ({torch.backends.cpu.get_cpu_capability()}), threads={torch.get_num_threads()}, "
          f"resize_cases={len(cases)}, video_cases={len(videos)}, "
          f"max_input_pixels={max(h*w for h,w,_,_ in cases)}, "
          f"max_output_pixels={max(h*w for _,_,h,w in cases)}, "
          f"combined_resize_pixels={sum(h*w+oh*ow for h,w,oh,ow in cases)}, "
          f"max_video_metadata_frames={max(x for x,_ in videos)}, "
          f"max_sample_count={max(x['count'] for x in video)}, elapsed={time.monotonic()-start:.3f}s")


if __name__ == "__main__":
    main()
