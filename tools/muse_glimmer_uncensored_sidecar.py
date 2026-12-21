"""Convert OpenUncensored's abliteration_edit.safetensors into an Infernix
ablate-direction-v3 sidecar with per-lane direction stacks.

Source: OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored, recipe rmean28_s1.0:
per layer, V.layers.<L>.attn.V / .mlp.V (unit, [6656, 1]) and .s = 1.0.
The engine cuts the normed lane output: y -= alpha * (d.y) * d, so alpha = s.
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

        attn, mlp = [], []
        for layer in range(NLAYERS):
            for name, stack in (("attn", attn), ("mlp", mlp)):
                vec = get(f"V.layers.{layer}.{name}.V")
                strength = get(f"V.layers.{layer}.{name}.s")[0]
                assert strength == 1.0, (layer, name, strength)
                assert len(vec) == HIDDEN
                stack.append(vec)
        return attn, mlp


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
    attn, mlp = read_source(SRC)
    config = {
        "alpha_attn_per_layer": {str(i): 1.0 for i in range(NLAYERS)},
        "alpha_mlp_per_layer": {str(i): 1.0 for i in range(NLAYERS)},
        "generation": {
            "source": "OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored abliteration_edit.safetensors (recipe rmean28_s1.0)",
            "notes": "per-layer attn/mlp unit vectors, s=1.0; cut applied to the normed lane output",
        },
        "artifact_id": ARTIFACT_ID,
    }
    write_safetensors(
        OUT,
        [
            ("direction_attn", [NLAYERS, HIDDEN], struct.pack(f"<{NLAYERS * HIDDEN}f", *(v for row in attn for v in row))),
            ("direction_mlp", [NLAYERS, HIDDEN], struct.pack(f"<{NLAYERS * HIDDEN}f", *(v for row in mlp for v in row))),
        ],
        {"format": "ablate-direction-v3", "config": json.dumps(config, separators=(",", ":"))},
    )
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())