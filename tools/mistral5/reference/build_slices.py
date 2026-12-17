"""Cut a Mistral 5 Nano checkpoint down to a few blocks for the R1 reference (docs/maintainer/mistral5_nano-design.md
§14.4).

The slice keeps the blocks at the chosen source pattern positions (each block's name index is the pattern position
of its mixer; its FFN/MoE character follows it in the pattern), the final norm, the wide-residual readout, and the
first VOCAB rows of the embedding and head (row-major, so a prefix read). MTP and vision are dropped. Tensor bytes
are copied unchanged; only names and params.json change. Tensors come from a local checkpoint directory
(--source) or, before the download, from Hugging Face by HTTP range reads.

Writes two layouts under OUT, each with a slice.json manifest (source positions, vocabulary, the SHA-256 of the
safetensors file):
  served/  every tensor, including the F32 qscale_weight tensors (the fork quantizes those weights to MXFP8)
  exact/   the same file without the qscale_weight tensors (the fork then loads the trunk in BF16)

usage: python -I tools/mistral5/reference/build_slices.py META_DIR OUT_DIR [--positions 4,5] [--vocab 32768]
           [--source CHECKPOINT_DIR]
META_DIR holds params.json and the safetensors index (consolidated.safetensors.index.json or index.json): the checkpoint
directory itself works. Without --source it also holds each shard's header
(hdrN.json) and header length (hN.len).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import urllib.request

REPO = "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/main/"
SHARD = "consolidated-%05d-of-00004.safetensors"
MIXERS = set("M*")  # GDP and sparse-MQA mixers; '-' (dense FFN) and 'E' (MoE) follow their mixer


def block_pattern(pattern: str, position: int) -> str:
    """The pattern characters of the block whose mixer sits at `position`: the mixer and the FFN after it."""
    if pattern[position] not in MIXERS:
        raise ValueError("pattern position %d (%r) is not a mixer" % (position, pattern[position]))
    end = position + 1
    while end < len(pattern) and pattern[end] not in MIXERS:
        end += 1
    return pattern[position:end]


def read_headers(meta: str, source: str | None) -> tuple[dict[int, dict], dict[int, int]]:
    headers, lengths = {}, {}
    for shard in range(1, 5):
        if source:
            with open(os.path.join(source, SHARD % shard), "rb") as f:
                lengths[shard] = struct.unpack("<Q", f.read(8))[0]
                headers[shard] = json.loads(f.read(lengths[shard]))
        else:
            with open(os.path.join(meta, "h%d.len" % shard), "rb") as f:
                lengths[shard] = struct.unpack("<Q", f.read())[0]
            with open(os.path.join(meta, "hdr%d.json" % shard), "rb") as f:
                headers[shard] = json.load(f)
        headers[shard].pop("__metadata__", None)
    return headers, lengths


def read_range(source: str | None, shard: int, start: int, end: int) -> bytes:
    if source:
        with open(os.path.join(source, SHARD % shard), "rb") as f:
            f.seek(start)
            data = f.read(end - start)
    else:
        request = urllib.request.Request(REPO + SHARD % shard, headers={"Range": "bytes=%d-%d" % (start, end - 1)})
        parts = []
        with urllib.request.urlopen(request) as response:
            while chunk := response.read(16 << 20):
                parts.append(chunk)
        data = b"".join(parts)
    if len(data) != end - start:
        raise IOError("shard %d: read %d bytes of %d" % (shard, len(data), end - start))
    return data


def write_safetensors(path: str, entries: list[tuple[str, str, list[int], bytes]]) -> str:
    header, offset = {}, 0
    for name, dtype, shape, blob in entries:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(blob)]}
        offset += len(blob)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    digest = hashlib.sha256()
    with open(path, "wb") as f:
        for part in (struct.pack("<Q", len(encoded)), encoded, *(blob for *_, blob in entries)):
            f.write(part)
            digest.update(part)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("meta")
    parser.add_argument("out")
    parser.add_argument("--positions", default="4,5", help="source pattern positions of the kept blocks' mixers")
    parser.add_argument("--vocab", type=int, default=32768, help="embedding and head rows kept (0: all)")
    parser.add_argument("--source", help="a local checkpoint directory instead of Hugging Face range reads")
    args = parser.parse_args()

    with open(os.path.join(args.meta, "params.json"), encoding="utf-8") as f:
        params = json.load(f)
    index = next(p for p in (os.path.join(args.meta, n) for n in ("consolidated.safetensors.index.json", "index.json"))
                 if os.path.exists(p))
    with open(index, encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]
    pattern = params["hybrid_layer_pattern"]
    positions = [int(p) for p in args.positions.split(",")]
    blocks = [block_pattern(pattern, p) for p in positions]
    renumber = {}  # source position -> target position (the mixer's position in the new pattern)
    cursor = 0
    for position, block in zip(positions, blocks):
        renumber[position] = cursor
        cursor += len(block)
    vocab = args.vocab or params["vocab_size"]
    headers, lengths = read_headers(args.meta, args.source)

    plan = []  # (source name, target name, shard, start, end, shape, dtype)
    for name, file in weight_map.items():
        if name.startswith("layers."):
            position = int(name.split(".")[1])
            if position not in renumber:
                continue
            target = "layers.%d.%s" % (renumber[position], name.split(".", 2)[2])
        elif name in ("norm.weight", "wide_residual_readout.read_logit", "tok_embeddings.weight", "output.weight"):
            target = name
        else:
            continue  # MTP, vision
        shard = int(file.split("-")[1])
        meta = headers[shard][name]
        start, end = meta["data_offsets"]
        shape = list(meta["shape"])
        if name in ("tok_embeddings.weight", "output.weight") and vocab < shape[0]:
            end = start + (end - start) // shape[0] * vocab
            shape[0] = vocab
        base = 8 + lengths[shard]
        plan.append((name, target, shard, base + start, base + end, shape, meta["dtype"]))

    # One read per run of tensors less than 4 MiB apart in the same shard.
    data, total = {}, 0
    for shard in sorted({p[2] for p in plan}):
        items = sorted((p[3], p[4], p[0]) for p in plan if p[2] == shard)
        groups: list[list] = []
        for start, end, name in items:
            if groups and start - groups[-1][1] < (4 << 20):
                groups[-1][1] = max(groups[-1][1], end)
                groups[-1][2].append((start, end, name))
            else:
                groups.append([start, end, [(start, end, name)]])
        for start, end, members in groups:
            blob = read_range(args.source, shard, start, end)
            total += len(blob)
            for a, b, name in members:
                data[name] = blob[a - start:b - start]
            print("shard %d: %.1f MB for %d tensors (%.2f GB in all)" % (shard, len(blob) / 1e6, len(members),
                                                                         total / 1e9), flush=True)

    sliced = dict(params)
    sliced["hybrid_layer_pattern"] = "".join(blocks)
    sliced["n_layers"] = len(sliced["hybrid_layer_pattern"])
    sliced["vocab_size"] = vocab
    sharing = params["dsa"]["sharing"].split(",")
    sliced["dsa"] = dict(params["dsa"], sharing=",".join(
        sharing[p + i] for p, block in zip(positions, blocks) for i in range(len(block))))
    sliced.pop("vision_encoder", None)
    sliced.pop("mtp", None)

    entries = [(target, dtype, shape, data[name]) for name, target, _, _, _, shape, dtype in plan]
    for layout, keep in (("served", lambda n: True), ("exact", lambda n: not n.endswith("qscale_weight"))):
        directory = os.path.join(args.out, layout)
        os.makedirs(directory, exist_ok=True)
        kept = [e for e in entries if keep(e[0])]
        digest = write_safetensors(os.path.join(directory, "consolidated.safetensors"), kept)
        with open(os.path.join(directory, "params.json"), "w", encoding="utf-8") as f:
            json.dump(sliced, f, indent=2)
        manifest = {"layout": layout, "positions": positions, "pattern": sliced["hybrid_layer_pattern"],
                    "vocab": vocab, "tensors": len(kept), "sha256": digest,
                    "source": args.source or REPO}
        with open(os.path.join(directory, "slice.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        print(layout, "written:", len(kept), "tensors, sha256", digest)


if __name__ == "__main__":
    main()
