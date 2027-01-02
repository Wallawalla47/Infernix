"""Writes tests/fixtures/media/video_extra.h: tiny clips for tests/test_media_decode.cpp (defect-fix round DR-2026-12-16:
DR-393 eight frames sampled to four, RX-588 a container duration below the real frame count, DR-473 a long audio track
beside a short video, DR-598 a stream whose size changes, DR-700 a 30-degree display matrix, DR-285 a BT.2020
constant-luminance tag, DR-834 an H.264 frame-side orientation, FD-39 an MP4 trimmed by a stream copy, a transport stream cut
between two key frames).

python3.11 -I tests/fixtures/media/make_video_extra.py tests/fixtures/media/video_extra.h    (ffmpeg 8.1 on PATH)

Every clip is lossless or tiny; the files are base64 in the header, as video_png.h's are.
"""
import base64
import pathlib
import struct
import subprocess
import sys
import tempfile


def run(*args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def source(color, size, frames, rate):
    return ["-f", "lavfi", "-i", f"color=c={color}:s={size}:r={rate}:d={frames / rate}"]


BITEXACT = ["-fflags", "+bitexact", "-flags:v", "+bitexact", "-flags:a", "+bitexact", "-map_metadata", "-1"]


def patch_matroska_duration(data, milliseconds):
    """Overwrites the Segment Info Duration (a float64 in the 1 ms timestamp scale) without changing any size."""
    marker = bytes([0x44, 0x89, 0x88])
    at = data.index(marker) + len(marker)
    return data[:at] + struct.pack(">d", milliseconds) + data[at + 8:]


def build(directory):
    out = {}
    # DR-393: eight frames at eight frames per second.
    run(*source("0x2060c0", "16x16", 8, 8), "-c:v", "ffv1", *BITEXACT, str(directory / "eight.mkv"))
    out["eight_frame_mkv"] = (directory / "eight.mkv").read_bytes()
    # RX-588: ten frames at 25 fps whose container says 0.2 s (an estimate of five frames).
    run(*source("0x2060c0", "16x16", 10, 25), "-c:v", "ffv1", *BITEXACT, str(directory / "ten.mkv"))
    out["underestimated_mkv"] = patch_matroska_duration((directory / "ten.mkv").read_bytes(), 200.0)
    # DR-473: four frames at four per second (one second of video) beside five seconds of audio.
    run(*source("0x2060c0", "16x16", 4, 4), "-f", "lavfi", "-i", "sine=frequency=100:sample_rate=1000:duration=5",
        "-c:v", "ffv1", "-c:a", "pcm_u8", *BITEXACT, str(directory / "audio.mkv"))
    out["audio_long_mkv"] = (directory / "audio.mkv").read_bytes()
    # DR-598: one 64x64 picture, then one 16x16 picture, in one stream.
    run(*source("0x2060c0", "64x64", 1, 1), "-c:v", "mjpeg", "-q:v", "3", "-f", "mjpeg", str(directory / "big.mjpeg"))
    run(*source("0x2060c0", "16x16", 1, 1), "-c:v", "mjpeg", "-q:v", "3", "-f", "mjpeg", str(directory / "small.mjpeg"))
    joined = (directory / "big.mjpeg").read_bytes() + (directory / "small.mjpeg").read_bytes()
    (directory / "joined.mjpeg").write_bytes(joined)
    run("-framerate", "1", "-f", "mjpeg", "-i", str(directory / "joined.mjpeg"), "-c:v", "copy", *BITEXACT,
        str(directory / "mixed.mp4"))
    out["mixed_resolution_mp4"] = (directory / "mixed.mp4").read_bytes()
    # DR-700: a 64x32 clip whose display matrix turns it 30 degrees (no quarter turn).
    run(*source("0x2060c0", "64x32", 1, 1), "-c:v", "ffv1", *BITEXACT, str(directory / "plain.mkv"))
    run("-display_rotation:v:0", "30", "-i", str(directory / "plain.mkv"), "-c", "copy", *BITEXACT,
        str(directory / "rotated30.mp4"))
    out["rotated_30_mp4"] = (directory / "rotated30.mp4").read_bytes()
    # DR-285: one 16x16 picture tagged BT.2020 constant luminance.
    run(*source("0x2060c0", "16x16", 1, 1), "-vf", "format=yuv420p,setparams=colorspace=bt2020c:range=tv",
        "-c:v", "ffv1", *BITEXACT, str(directory / "bt2020c.mkv"))
    out["bt2020_cl_mkv"] = (directory / "bt2020c.mkv").read_bytes()
    # DR-834: a 64x32 H.264 clip whose 90-degree orientation is only a display-orientation SEI on its frames (no
    # container matrix).
    run(*source("0x2060c0", "64x32", 2, 2), "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-bsf:v", "h264_metadata=display_orientation=insert:rotate=90", *BITEXACT, str(directory / "sei.mp4"))
    out["h264_frame_rotation_mp4"] = (directory / "sei.mp4").read_bytes()
    # FD-39: twelve frames at ten per second trimmed from 0.55 s on without encoding again: the MP4 keeps and counts all
    # twelve, and its edit list shows the last six.
    run(*source("0x2060c0", "16x16", 12, 10), "-c:v", "mpeg4", "-g", "12", "-bf", "0", *BITEXACT, str(directory / "whole.mp4"))
    run("-ss", "0.55", "-i", str(directory / "whole.mp4"), "-c", "copy", *BITEXACT, str(directory / "trimmed.mp4"))
    out["trimmed_mp4"] = (directory / "trimmed.mp4").read_bytes()
    # A transport stream of 44 H.264 frames in 11 s with key frames at 0 and 40, cut behind the first: as a recorder or a broadcast
    # begins, with packets that need a key frame it does not have. The last four can be shown. FFmpeg looks at the first 7 s before it
    # opens a decoder: the key frame lies behind them, so the decoder begins without its parameters and refuses each packet.
    run(*source("0x2060c0", "32x32", 44, 4), "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-g", "40", "-keyint_min", "40",
        "-sc_threshold", "0", "-bf", "0", *BITEXACT, "-f", "mpegts", "-pat_period", "5", "-sdt_period", "5", str(directory / "whole.ts"))
    whole = (directory / "whole.ts").read_bytes()
    out["cut_ts"] = whole[len(whole) // 188 // 8 * 188:]
    return out


def main():
    target = pathlib.Path(sys.argv[1])
    with tempfile.TemporaryDirectory() as name:
        clips = build(pathlib.Path(name))
    lines = ["#pragma once", "", "// Generated by make_video_extra.py; do not edit.", "", "#include <string_view>", "",
             "namespace video_extra_fixtures {", ""]
    for key, data in clips.items():
        text = base64.b64encode(data).decode()
        wrapped = "\n".join(text[i:i + 100] for i in range(0, len(text), 100))
        lines += [f"constexpr std::string_view {key} = R\"data(", wrapped, ")data\";", ""]
    lines.append("} // namespace video_extra_fixtures")
    target.write_text("\n".join(lines) + "\n")
    for key, data in clips.items():
        print(key, len(data), "bytes")


main()
