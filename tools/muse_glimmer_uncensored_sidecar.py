"""Convert OpenUncensored's abliteration_edit.safetensors into an Infernix
ablate-direction-v3 sidecar with one shared post-norm direction.

Source: OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored, recipe rmean28_s1.0:
`direction` is the shared refusal direction in residual-stream space, extracted
from layer 28. The per-layer V.layers.<L>.<lane>.V values are that direction
pre-warped by each post-norm's channel gain (1 + w). Infernix cuts the already
normed lane output, so the shared `direction` (r) is the right vector: applying
y -= alpha * (r.y) * r post-norm zeroes r with minimum distortion. Using the
pre-warped V there would double-tilt it. The engine normalizes the row at load.
"""
import json
import struct
import sys

SRC = r"D:\Infernix\models\abliteration_edit.safetensors"
OUT = r"D:\Infernix\models\muse-glimmer-uncensored.safetensors"
HIDDEN = 6656
NLAYERS = 52
# Header bytes 16..32 of the wallawalla47 .infernix entry (Reader::Impl reads them as the ArtifactId).
ARTIFACT_ID = "d199c9cb76684d3ca20ac1f58cd0ccee"

def read_source(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        base = 8 + n

        def get(key):
            start, end = header[key]["data_offsets"]
            f.seek(base + start)
            return struct.unpack("<%df" % ((end - start) // 4), f.read(end - start))

        vec = get("direction")
        assert len(vec) == HIDDEN
        return vec


def write_safetensors(path, tensors, metadata):
    """tensors: list of (name, shape, bytes). metadata: dict of str -> str."""
    header = {"__metadata__": metadata}
    offset = 0
    for name, shape, data in tensors:
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * ((8 - len(blob) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        for _, _, data in tensors:
            f.write(data)


def main():
    direction = read_source(SRC)
    config = {
        "alpha_per_layer": {str(i): 1.0 for i in range(NLAYERS)},
        "generation": {
            "source": "OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored abliteration_edit.safetensors (recipe rmean28_s1.0)",
            "notes": "shared post-norm direction (layer 28, residual-stream space); cut applied to the normed lane output, not the pre-warped per-layer V",
        },
        "artifact_id": ARTIFACT_ID,
    }
    write_safetensors(
        OUT,
        [
            ("direction", [1, HIDDEN], struct.pack(f"<{HIDDEN}f", *direction)),
        ],
        {"format": "ablate-direction-v3", "config": json.dumps(config, separators=(",", ":"))},
    )
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())