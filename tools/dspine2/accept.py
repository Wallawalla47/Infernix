"""Greedy acceptance of the DSpine2 reference on a target dump (infernix_qwen4_forward_real_test --dspine2-dump).

At each dumped anchor a the reference drafts 7 tokens, which are compared with the target's own greedy tokens
a + 1 .. a + 7: the accepted drafts are the longest matching prefix, and a round commits them plus the target's bonus
token. Two ways to visit anchors:

  --walk (needs a dump made with --every 1): speculative rounds as an engine runs them, from the first anchor, each
          round starting where the last one's accepted drafts and bonus token end (tokens a round = committed / rounds);
  default: every dumped anchor (a uniform sample of positions).

Contexts past 2,048 positions read the target's selection at a - 1 (selections.bin): Tencent's rule keeps the
selected positions below a - 512 in the selection's list order, up to 1,536, then the window [a - 512, a). Infernix's
qsa_select lists blocks in ascending order; --selection compares truncation orders: asc (the first 1,536), late (the
last 1,536) or all (no cap).

  python -m tools.dspine2.accept --checkpoint DIR --dump DIR [--dump DIR ...] [--walk] [--candidates K] [--quant SPEC]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tools.dspine2.reference import QSA_LAYERS, DraftInputs, DSpine2Reference

H = 2048
K_SEL = 2048
W_LOC = 512
RATIO = 4
TOP = 512  # selected blocks


def load_dump(path: Path, device: str):
    meta = json.loads((path / "meta.json").read_text())
    V = meta["vocab"]
    tokens = np.fromfile(path / "tokens.bin", dtype=np.int32)
    sv = meta["state_values"]
    rec = 4 + 12 * H * 2 + 2 * sv * 4
    raw = (path / "anchors.bin").read_bytes()
    sel_path = path / "selections.bin"
    sel = np.fromfile(sel_path, dtype=np.int32).reshape(meta["anchors"], 5, TOP + 1) if sel_path.exists() else None
    anchors = {}
    for i in range(meta["anchors"]):
        chunk = raw[i * rec:(i + 1) * rec]
        a = int(np.frombuffer(chunk[:4], dtype=np.int32)[0])
        anchors[a] = (i, chunk)
    table_ne = meta["table"]
    table = np.fromfile(path / "block_table.bin", dtype=np.int32).reshape(table_ne[1], table_ne[0])[0]
    total = len(tokens)
    kv = {}
    for layer in QSA_LAYERS:
        compact = layer // 4
        ne = meta["kv_layers"][compact]
        k = np.fromfile(path / f"kv_{compact}_k.bin", dtype=np.uint16)
        v = np.fromfile(path / f"kv_{compact}_v.bin", dtype=np.float16)
        page_major = ne[2] == 2
        shape = (ne[3], ne[2], ne[1], ne[0])  # outermost first
        k = torch.from_numpy(k.astype(np.int16)).view(torch.bfloat16).view(*shape).float()
        v = torch.from_numpy(v.astype(np.float32)).view(*shape)
        pos = np.arange(total)
        page, slot = table[pos // 64], pos % 64
        if page_major:  # [pages, heads, 64, 256]
            kk, vv = k[page, :, slot, :], v[page, :, slot, :]
        else:  # [heads, pages, 64, 256]
            kk, vv = k[:, page, slot, :].permute(1, 0, 2), v[:, page, slot, :].permute(1, 0, 2)
        kv[layer] = (kk.to(device), vv.to(device))
    embed = torch.from_numpy(np.fromfile(path / "embed.bin", dtype=np.uint16).astype(np.int16)).view(torch.bfloat16).view(V, H)
    head = torch.from_numpy(np.fromfile(path / "head.bin", dtype=np.uint16).astype(np.int16)).view(torch.bfloat16).view(V, H)
    return meta, tokens, anchors, sel, kv, embed, head


def decode_anchor(chunk: bytes, sv: int):
    vec = torch.from_numpy(np.frombuffer(chunk[4:4 + 12 * H * 2], dtype=np.uint16).astype(np.int16).copy())
    vec = vec.view(torch.bfloat16).view(12, H)
    states = torch.from_numpy(np.frombuffer(chunk[4 + 12 * H * 2:], dtype=np.float32).copy()).view(2, 32, 128, 128)
    return vec, states


def positions(a: int, record, rule: str) -> np.ndarray:
    """The positions a drafter at committed length a attends in one layer (record: count, then TOP block ids)."""
    if a <= K_SEL:
        return np.arange(a)
    count = int(record[0])
    blocks = np.arange(a // RATIO) if count < 0 else np.asarray(record[1:1 + count])
    pos = (blocks[:, None] * RATIO + np.arange(RATIO)[None]).reshape(-1)
    tail_start = a - W_LOC
    old = pos[pos < tail_start]
    cap = K_SEL - W_LOC
    if rule == "asc":
        old = old[:cap]
    elif rule == "late":
        old = old[-cap:]
    elif rule != "all":
        raise ValueError(rule)
    return np.concatenate([old, np.arange(tail_start, a)])


def require_same_target(ref, embed: torch.Tensor, head: torch.Tensor, dump) -> None:
    """The reference embeds the anchor and scores with one target's tables: a dump of another target would be replayed with
    the first one's, and its acceptance would mean nothing."""
    for name, held, given in (("embedding", ref.embed, embed), ("output head", ref.head, head)):
        if held.shape != given.shape or not torch.equal(held.cpu(), given.cpu()):
            raise ValueError(f"{dump}: its {name} is not the first dump's; replay each target's dumps in a run of their own")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dump", action="append", required=True)
    ap.add_argument("--candidates", type=int, default=1024)
    ap.add_argument("--quant", default="bf16")
    ap.add_argument("--selection", default="asc", choices=("asc", "late", "all"))
    ap.add_argument("--walk", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    ref = None
    all_committed = all_rounds = 0
    for dump in args.dump:
        meta, tokens, anchors, sel, kv, embed, head = load_dump(Path(dump), args.device)
        if ref is None:
            from tools.dspine2.quantize import fake_quantizer
            ref = DSpine2Reference(args.checkpoint, embed, head, args.device, args.candidates,
                                   fake_quantizer(args.quant))
        else:
            require_same_target(ref, embed, head, dump)
        order = sorted(anchors)
        accepted = []

        def run(a: int) -> int:
            i, chunk = anchors[a]
            vec, states = decode_anchor(chunk, meta["state_values"])
            pos = {}
            for li, layer in enumerate(QSA_LAYERS):
                record = sel[i, li] if sel is not None else None
                if a > K_SEL and record is None:
                    raise ValueError(f"anchor {a}: contexts past {K_SEL} need selections.bin")
                p = torch.from_numpy(positions(a, record, args.selection)).to(args.device)
                pos[layer] = p
            inp = DraftInputs(anchor=int(tokens[a]), position=a, h_prev=vec[0], aux=vec[1:6],
                              bnd={34: vec[6:9], 38: vec[9:12]}, bnd_valid=torch.ones(3, dtype=torch.bool),
                              state={34: states[0], 38: states[1]},
                              keys={l: kv[l][0][pos[l]] for l in QSA_LAYERS},
                              values={l: kv[l][1][pos[l]] for l in QSA_LAYERS})
            out = ref.draft(inp)
            n = 0
            while n < 7 and out.tokens[n] == int(tokens[a + 1 + n]):
                n += 1
            return n

        if args.walk:
            a, last = order[0], len(tokens) - 8
            while a in anchors and a <= last:
                n = run(a)
                accepted.append(n)
                a += n + 1
        else:
            accepted = [run(a) for a in order if a + 7 < len(tokens)]
        committed = sum(accepted) + len(accepted)
        all_committed += committed
        all_rounds += len(accepted)
        print(f"{dump}: {len(accepted)} rounds, context {order[0]}..{order[-1]}, tokens a round "
              f"{committed / len(accepted):.3f}; histogram {np.bincount(accepted, minlength=8).tolist()}", flush=True)
    print(f"all: {all_rounds} rounds, tokens a round {all_committed / all_rounds:.3f}")


if __name__ == "__main__":
    main()
