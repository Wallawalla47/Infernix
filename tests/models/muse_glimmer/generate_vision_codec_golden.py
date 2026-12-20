"""Regenerate deterministic sample pixels and codec fixtures (requires Pillow and ffmpeg)."""
import argparse
from pathlib import Path
import subprocess
import tempfile

from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture_directory", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    root = args.fixture_directory
    root.mkdir(exist_ok=True, parents=True)
    samples = bytes((t * 19 + y * 7 + x * 3 + c * 43) & 255
                    for t in range(56) for y in range(28) for x in range(28) for c in range(3))
    image = Image.frombytes("RGB", (28, 28), samples[:28 * 28 * 3])
    image.save(root / "one.png")
    image.save(root / "one.jpg", quality=91, subsampling=0)
    with Image.open(root / "one.jpg") as jpeg:
        (root / "jpeg.pillow.rgb24").write_bytes(jpeg.convert("RGB").tobytes())
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "frames.rgb24"
        raw.write_bytes(samples)
        common = [args.ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "1",
                  "-filter_threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "28x28", "-r", "24",
                  "-i", str(raw), "-c:v", "ffv1", "-pix_fmt", "bgr0", "-threads", "1", "-y"]
        subprocess.run(common + [str(root / "exact.mkv")], check=True)
        subprocess.run(common + ["-frames:v", "1", str(root / "one.mkv")], check=True)


if __name__ == "__main__":
    main()
