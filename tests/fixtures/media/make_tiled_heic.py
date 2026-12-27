"""Writes tests/fixtures/media/tiled_heic.h: a HEIC picture as an iPhone stores a photo, and a short AV1 clip.

The picture is four 64 x 64 HEVC tiles (red, green, blue, yellow) and a grid item of 128 x 128 that joins them; the clip is
two grey 64 x 64 frames in an MP4 (IC-D344, IC-D364).

python -I tests/fixtures/media/make_tiled_heic.py tests/fixtures/media/tiled_heic.h    (PyAV with x265 and AV1, numpy)
"""
import base64
import io
import struct
import sys

import av
import numpy as np

SIDE = 64
COLOURS = [(220, 30, 30), (30, 200, 30), (30, 30, 220), (230, 220, 30)]


def box(kind, *parts):
    body = b"".join(parts)
    return struct.pack(">I", 8 + len(body)) + kind + body


def full(kind, version, flags, *parts):
    return box(kind, struct.pack(">I", version << 24 | flags), *parts)


def find(data, *path):
    at = 0
    while at + 8 <= len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        if kind == path[0]:
            body = data[at + 8:at + size]
            return body if len(path) == 1 else find(body, *path[1:])
        at += size
    raise KeyError(path)


def encoded(codec, colours, options, tag=None):
    out = io.BytesIO()
    with av.open(out, "w", format="mp4") as container:
        stream = container.add_stream(codec, rate=2)
        stream.width = stream.height = SIDE
        stream.pix_fmt = "yuv420p"
        stream.options = options
        if tag:
            stream.codec_context.codec_tag = tag
        for colour in colours:
            frame = av.VideoFrame.from_ndarray(np.full((SIDE, SIDE, 3), colour, np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return out.getvalue()


def tile(colour):
    """One HEVC picture of one colour: its hvcC box and its sample."""
    data = encoded("libx265", [colour], {"x265-params": "log-level=none:keyint=1:info=0:qp=40"}, "hvc1")
    stsd = find(data, b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd")
    at = stsd.index(b"hvcC") - 4
    return stsd[at:at + struct.unpack(">I", stsd[at:at + 4])[0]], find(data, b"mdat")


def tiled_picture():
    tiles = [tile(colour) for colour in COLOURS]
    grid = struct.pack(">BBBBHH", 0, 0, 1, 1, 2 * SIDE, 2 * SIDE)  # 2 x 2 tiles

    def extent(side):
        return full(b"ispe", 0, 0, struct.pack(">II", side, side))

    def item(number, kind):
        return full(b"infe", 2, 0 if kind == b"grid" else 1, struct.pack(">HH", number, 0), kind, b"\0")

    def meta(first):  # `first`: where the media data begins in the file
        rows, at = [], first
        for i, (_, sample) in enumerate(tiles):
            rows.append(struct.pack(">HHHHII", i + 1, 0, 0, 1, at, len(sample)))
            at += len(sample)
        rows.append(struct.pack(">HHHHII", 5, 1, 0, 1, 0, len(grid)))
        properties = b"".join(struct.pack(">HB", i, 2) + bytes([0x81, 2]) for i in range(1, 5))
        return full(b"meta", 0, 0,
                    full(b"hdlr", 0, 0, b"\0" * 4, b"pict", b"\0" * 13),
                    full(b"pitm", 0, 0, struct.pack(">H", 5)),
                    full(b"iloc", 1, 0, bytes([0x44, 0x00]), struct.pack(">H", 5), *rows),
                    full(b"iinf", 0, 0, struct.pack(">H", 5), *[item(i, b"hvc1") for i in range(1, 5)], item(5, b"grid")),
                    full(b"iref", 0, 0, box(b"dimg", struct.pack(">HH4H", 5, 4, 1, 2, 3, 4))),
                    box(b"iprp", box(b"ipco", tiles[0][0], extent(SIDE), extent(2 * SIDE)),
                        full(b"ipma", 0, 0, struct.pack(">I", 5), properties + struct.pack(">HB", 5, 1) + bytes([3]))),
                    box(b"idat", grid))

    ftyp = box(b"ftyp", b"heic", struct.pack(">I", 0), b"mif1", b"heic")
    first = len(ftyp) + len(meta(0)) + 8
    return ftyp + meta(first) + box(b"mdat", *[sample for _, sample in tiles])


def av1_clip():
    for codec, options in (("libsvtav1", {"crf": "60", "preset": "12"}), ("libaom-av1", {"crf": "60", "cpu-used": "8"})):
        try:
            return encoded(codec, [(90, 90, 90), (150, 150, 150)], options)
        except Exception as error:  # this PyAV has no such encoder
            print(f"{codec}: {error}", file=sys.stderr)
    raise SystemExit("no AV1 encoder")


def literal(name, data):
    text = base64.b64encode(data).decode()
    lines = "\n".join(text[i:i + 120] for i in range(0, len(text), 120))
    return f'inline constexpr std::string_view {name} = R"b64(\n{lines}\n)b64";\n'


with open(sys.argv[1], "w", encoding="ascii", newline="\n") as out:
    out.write("#pragma once\n\n// make_tiled_heic.py wrote these: base64, line breaks to be skipped.\n\n#include <string_view>\n\n")
    out.write("namespace tiled_heic_fixtures {\n\n")
    out.write(literal("tiled_heic", tiled_picture()) + "\n" + literal("av1_clip", av1_clip()))
    out.write("\n} // namespace tiled_heic_fixtures\n")
