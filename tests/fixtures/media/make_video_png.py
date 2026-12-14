"""Writes tests/fixtures/media/video_png.h: tiny lossless FFV1 clips made with the ffmpeg CLI (variable frame rate,
anamorphic, colour-tagged, an asymmetric picture for display-matrix orientation) and Adam7 PNGs with their
non-interlaced twins, for tests/test_media_decode.cpp (candidates RX-266..269, RX-287, RX-288).

py -3.13 -I tests/fixtures/media/make_video_png.py tests/fixtures/media/video_png.h    (ffmpeg and ffprobe 8.1 on PATH)

The expected colour samples are what ffmpeg's own converter returns for the tagged clips (rgb24).
"""
import base64
import pathlib
import struct
import subprocess
import sys
import tempfile
import zlib

FFMPEG = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
BITEXACT = ["-fflags", "+bitexact", "-flags:v", "+bitexact"]

ORIENT_W, ORIENT_H = 16, 8


def orient_pixel(x, y):
    """The asymmetric picture the orientation test rebuilds (tests/test_media_decode.cpp uses the same formula)."""
    return (x * 16 + 5, y * 30 + 7, (x * 7 + y * 13) * 3 % 256)


def run(args):
    subprocess.run(args, check=True)


def b64(data):
    text = base64.b64encode(data).decode()
    return "\n".join(text[i:i + 100] for i in range(0, len(text), 100))


# ---- video ----
def vfr_mp4(tmp):
    """Five 16x16 pictures presented at 0, 0.2, 3.2, 3.4, 3.6 s."""
    out = tmp / "vfr.mp4"
    run(FFMPEG + ["-f", "lavfi", "-i", "testsrc=size=16x16:rate=25:duration=0.2", "-vf",
                  "setpts='if(lt(N,2),N*0.2/TB,(N+14)*0.2/TB)'", "-c:v", "ffv1", "-fps_mode", "passthrough"] + BITEXACT +
        [str(out)])
    return out


def vfr_mkv(tmp, mp4):
    """The same five pictures in Matroska, which stores no frame count (bitexact: no statistics tags) and a nominal 25 fps:
    3.64 s x 25 fps estimates 91 frames."""
    out = tmp / "vfr.mkv"
    run(FFMPEG + ["-i", str(mp4), "-c", "copy", "-r", "25"] + BITEXACT + [str(out)])
    return out


def anamorphic_mp4(tmp):
    """16x16 coded pictures with a 2:1 sample aspect ratio: 32x16 displayed."""
    out = tmp / "sar.mp4"
    run(FFMPEG + ["-f", "lavfi", "-i", "testsrc=size=16x16:rate=2:duration=1", "-vf", "setsar=2", "-c:v", "ffv1"] +
        BITEXACT + [str(out)])
    return out


def colour_quadrants():
    """16x16 yuv420p of four saturated flat quadrants, converted once so every tagged clip holds the same samples."""
    colours = [(220, 40, 40), (40, 200, 60), (30, 60, 220), (230, 150, 20)]
    rgb = bytearray()
    for y in range(16):
        for x in range(16):
            rgb += bytes(colours[(y // 8) * 2 + x // 8])
    return bytes(rgb)


def colour_mkv(tmp, tag):
    rgb = tmp / "quad.rgb"
    rgb.write_bytes(colour_quadrants())
    yuv = tmp / "quad.yuv"
    if not yuv.exists():
        run(FFMPEG + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "16x16", "-i", str(rgb), "-pix_fmt", "yuv420p",
                      "-f", "rawvideo", str(yuv)])
    out = tmp / f"quad_{tag}.mkv"
    run(FFMPEG + ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "16x16", "-i", str(yuv), "-frames:v", "1", "-vf",
                  f"setparams=colorspace={tag}:range=tv", "-c:v", "ffv1"] + BITEXACT + [str(out)])
    return out


def ffmpeg_rgb(path):
    raw = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path), "-frames:v", "1", "-f",
                          "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    return [raw[(y * 16 + x) * 3:(y * 16 + x) * 3 + 3] for y, x in ((4, 4), (4, 12), (12, 4), (12, 12))]


def orient_mp4(tmp):
    rgb = tmp / "orient.rgb"
    rgb.write_bytes(bytes(c for y in range(ORIENT_H) for x in range(ORIENT_W) for c in orient_pixel(x, y)))
    out = tmp / "orient.mp4"
    run(FFMPEG + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ORIENT_W}x{ORIENT_H}", "-i", str(rgb), "-frames:v",
                  "1", "-pix_fmt", "gbrp", "-c:v", "ffv1"] + BITEXACT + [str(out)])
    return out


# ---- PNG ----
ADAM7 = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


def sample(x, y, c, depth):
    return (x * 37 + y * 91 + c * 53 + 11) & ((1 << depth) - 1)


def pack_row(values, depth):
    bits = "".join(format(v, f"0{depth}b") for v in values)
    bits += "0" * (-len(bits) % 8)
    return bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8))


def filter_row(kind, raw, prev, bpp):
    out = bytearray()
    for i, v in enumerate(raw):
        a = raw[i - bpp] if i >= bpp else 0
        b = prev[i]
        c = prev[i - bpp] if i >= bpp else 0
        if kind == 0:
            p = 0
        elif kind == 1:
            p = a
        elif kind == 2:
            p = b
        elif kind == 3:
            p = (a + b) >> 1
        else:
            pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
            p = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
        out.append((v - p) & 255)
    return bytes([kind]) + bytes(out)


def png(width, height, color_type, depth, interlace):
    channels = CHANNELS[color_type]
    bpp = max(1, channels * depth // 8)
    passes = ADAM7 if interlace else [(0, 0, 1, 1)]
    data = bytearray()
    for x0, y0, dx, dy in passes:
        xs, ys = range(x0, width, dx), range(y0, height, dy)
        if not xs or not ys:
            continue
        prev = bytes(len(pack_row([0] * (len(xs) * channels), depth)))
        for row_index, y in enumerate(ys):
            raw = pack_row([sample(x, y, c, depth) for x in xs for c in range(channels)], depth)
            data += filter_row((row_index + y0) % 5, raw, prev, bpp)
            prev = raw
    def chunk(tag, payload):
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, depth, color_type, 0, 0, interlace))
    if color_type == 3:
        out += chunk(b"PLTE", bytes(v for i in range(1 << depth) for v in (i * 15 & 255, i * 7 + 20 & 255, 255 - i * 9 & 255)))
    return out + chunk(b"IDAT", zlib.compress(bytes(data), 9)) + chunk(b"IEND", b"")


PNG_CASES = [("rgb8", 13, 11, 2, 8), ("gray2", 5, 3, 0, 2), ("rgba8", 7, 5, 6, 8), ("palette4", 9, 6, 3, 4),
             ("rgb16", 6, 9, 2, 16)]


def main():
    out = pathlib.Path(sys.argv[1])
    with tempfile.TemporaryDirectory() as t:
        tmp = pathlib.Path(t)
        mp4 = vfr_mp4(tmp)
        files = {"vfr_mp4": mp4, "vfr_mkv": vfr_mkv(tmp, mp4), "anamorphic_mp4": anamorphic_mp4(tmp),
                 "orient_mp4": orient_mp4(tmp), "colour_709_mkv": colour_mkv(tmp, "bt709"),
                 "colour_601_mkv": colour_mkv(tmp, "smpte170m")}
        lines = ["#pragma once", "", "#include <array>", "#include <string_view>", "",
                 "// Written by make_video_png.py (ffmpeg CLI clips, Python-built PNGs): candidates RX-266..269, RX-287, RX-288.",
                 "namespace video_png_fixtures {", ""]
        for name, path in files.items():
            lines += [f'constexpr std::string_view {name} = R"data(', b64(path.read_bytes()), ')data";', ""]
        for tag in ("709", "601"):
            colours = ffmpeg_rgb(files[f"colour_{tag}_mkv"])
            body = ", ".join("{" + ", ".join(str(v) for v in c) + "}" for c in colours)
            lines += ["// ffmpeg's rgb24 at (x, y) = (4, 4), (12, 4), (4, 12), (12, 12).",
                      f"constexpr std::array<std::array<int, 3>, 4> colour_{tag}_expected = {{{{{body}}}}};", ""]
        lines += ["struct PngCase {", "    std::string_view name;", "    int width;", "    int height;",
                  "    std::string_view adam7;", "    std::string_view plain;", "};", "",
                  f"constexpr std::array<PngCase, {len(PNG_CASES)}> png_cases = {{{{"]
        for name, w, h, ct, depth in PNG_CASES:
            lines += [f'{{"{name}", {w}, {h}, R"data(', b64(png(w, h, ct, depth, 1)), ')data", R"data(',
                      b64(png(w, h, ct, depth, 0)), ')data"},']
        lines += ["}};", "", "} // namespace video_png_fixtures", ""]
        out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
        # The PNG pixels are checked against ffmpeg's own decoder.
        for name, w, h, ct, depth in PNG_CASES:
            pa, pb = tmp / f"{name}_a.png", tmp / f"{name}_p.png"
            pa.write_bytes(png(w, h, ct, depth, 1))
            pb.write_bytes(png(w, h, ct, depth, 0))
            ref = [subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(p), "-f", "rawvideo",
                                   "-pix_fmt", "rgba64le", "-"], check=True, capture_output=True).stdout for p in (pa, pb)]
            if ref[0] != ref[1]:
                raise SystemExit(f"ffmpeg decodes {name} differently interlaced and plain")
    print("wrote", out)


if __name__ == "__main__":
    main()
