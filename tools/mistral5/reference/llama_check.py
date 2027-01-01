"""Audit the pinned llama.cpp BF16 conversion and compare the R1-EB slice or full IQS histories."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from tools.mistral5.reference.capture_checks import _logits, _prompt_logits, _rows
from tools.mistral5.upstream_check import FORK
from tools.mistral5.reference import llama_receipt as receipts

VOCAB = 262144


def metadata(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_vocab(path, tekken):
    from tools.convert.proposal import tekken_vocabulary_spellings

    spellings = tekken_vocabulary_spellings(tekken)
    if len(spellings) != VOCAB:
        raise ValueError("wrong Tekken domain")
    differences = []
    with path.open("rb") as stream:
        for token, want in enumerate(spellings):
            size, = struct.unpack("<I", stream.read(4))
            got = stream.read(size)
            if len(got) != size:
                raise ValueError("truncated spelling")
            if got != want:
                differences.append(token)
        if stream.read(1):
            raise ValueError("extra spellings")
    return dict(mismatches=len(differences), first=differences[:10],
                ordinary=sum(i >= tekken["config"]["default_num_special_tokens"] for i in differences))


def check_expert(blocks, weights, scales):
    """Reverse ggml split-half packing into checkpoint adjacent pairs, without dequantizing."""
    if blocks.shape != (*scales.shape, 17) or weights.shape != (len(scales), scales.shape[1] * 16):
        raise ValueError("expert shape")
    if not np.array_equal(blocks[..., 0], scales):
        raise ValueError("E8M0 scale")
    codes = blocks[..., 1:]
    pairs = np.empty_like(codes)
    pairs[..., :8] = (codes[..., ::2] & 15) | (codes[..., 1::2] << 4)
    pairs[..., 8:] = (codes[..., ::2] >> 4) | (codes[..., 1::2] & 240)
    if not np.array_equal(pairs.reshape(weights.shape), weights):
        raise ValueError("MXFP4 code")


def block_positions(pattern):
    """The source numbers mixers and dense FFNs separately. A shortcut MoE uses the mixer's number."""
    offset = 0
    while offset < len(pattern):
        kind = pattern[offset]
        if kind not in ("M", "*"):
            raise ValueError("invalid mixer position")
        suffix = pattern[offset + 1:offset + 2]
        ffn = suffix if suffix in ("-", "E") else None
        yield offset, kind, ffn
        offset += 1 + int(ffn is not None)


def tensors(pattern="M*E"):
    yield "tok_embeddings.weight", "token_embd.weight"
    yield "output.weight", "output.weight"
    yield "norm.weight", "output_norm.weight"
    yield "wide_residual_readout.read_logit", "hc_head_read.weight"
    for i, (pos, mixer, ffn) in enumerate(block_positions(pattern)):
        layer, block = f"layers.{pos}.", f"blk.{i}."
        yield layer + "attention_norm.weight", block + "attn_norm.weight"
        for a, b in zip("qkvo", ("q", "k", "v", "output"), strict=True):
            yield layer + f"attention.w{a}.weight", block + f"attn_{b}.weight"
        ffn_layer = f"layers.{pos + int(ffn == '-')}."
        for parent, a, b in [(layer, "attention", "attn")] + ([(ffn_layer, "ffn", "ffn")] if ffn else []):
            for x, y in (("reader.read", "read"), ("writer.write", "write"),
                         ("writer.discount.retention", "mix")):
                yield parent + f"{a}_connection.{x}_logit", block + f"hc_{b}_{y}.weight"
        if mixer == "M":
            for a, b in (("wo_gate", "attn_gate"), ("w_beta", "ssm_beta"), ("w_decay", "ssm_alpha"),
                         ("o_norm", "ssm_norm")):
                yield layer + f"attention.{a}.weight", block + f"{b}.weight"
            yield layer + "attention.decay.A_log", block + "ssm_a.weight"
            yield layer + "attention.decay.dt_bias", block + "ssm_dt.bias"
        else:
            for a, b in (("q_input_norm", "q_norm"), ("k_norm", "k_norm"), ("wk", "attn_k"),
                         ("wq_b", "attn_q_b"), ("weights_proj", "proj")):
                for suffix in (["weight", "bias"] if a.endswith("norm") else ["weight"]):
                    yield layer + f"attention.indexer.{a}.{suffix}", block + f"indexer.{b}.{suffix}"
        if ffn:
            yield ffn_layer + "ffn_norm.weight", block + "ffn_norm.weight"
        if ffn == "-":
            yield ffn_layer + "ffn.ffn.w1.weight", block + "ffn_up.weight"
            yield ffn_layer + "ffn.ffn.w2.weight", block + "ffn_down.weight"
        elif ffn == "E":
            for a, b in (("gate", "gate_inp"), ("routed_expert_down_proj", "latent_down"),
                         ("routed_expert_up_proj", "latent_up"), ("routed_expert_norm", "routed_norm"),
                         ("shared_experts.w1", "up_shexp"), ("shared_experts.w2", "down_shexp"),
                         ("shortcut_moe_pre_norm", "pre_exp_norm")):
                yield layer + f"{a}.weight", block + f"ffn_{b}.weight"
            yield layer + "router_biases", block + "exp_probs_b.bias"
            yield layer + "shortcut_moe_reader.read_logit", block + "hc_moe_read.weight"


def step_order(x):
    # Source leading index is (head * 3 + step) * head_dim + channel.
    return np.concatenate([x.reshape(24, 3, -1, x.shape[-1])[:, i] for i in range(3)]).reshape(x.shape)


def audit_weights(gguf_path, source):
    from contextlib import ExitStack
    import gguf
    import torch
    from safetensors import safe_open

    readers = [gguf.GGUFReader(part) for part in receipts.parts(gguf_path)]
    tensor_count = sum(len(reader.tensors) for reader in readers)
    remaining = {t.name: t for reader in readers for t in reader.tensors}
    if len(remaining) != tensor_count:
        raise ValueError("duplicate GGUF tensor")
    full = source.is_dir()
    with ExitStack() as stack:
        if full:
            params = metadata(source / "params.json")
            pattern = params["hybrid_layer_pattern"]
            if len(list(block_positions(pattern))) != 40 or pattern.count("E") != 28:
                raise ValueError("expected complete Nano trunk")
            index = metadata(source / "consolidated.safetensors.index.json")["weight_map"]
            names = {name: shard for name, shard in index.items() if name.startswith("layers.") or
                     name in ("tok_embeddings.weight", "output.weight", "norm.weight", "wide_residual_readout.read_logit")}
            files = {shard: stack.enter_context(safe_open(source / shard, framework="pt", device="cpu"))
                     for shard in set(names.values())}

            def fetch(name):
                return files[names[name]].get_tensor(name)

            keys = set(names)
        else:
            pattern = "M*E"
            s = stack.enter_context(safe_open(source, framework="pt", device="cpu"))
            fetch = s.get_tensor
            keys = set(s.keys())
            if len(remaining) != 49 or len(keys) != 2097:
                raise ValueError("expected the two-block slice")
        total = len(keys)
        dropped = 0
        blocks = list(block_positions(pattern))
        gdp = {f"layers.{pos}.attention.{kind}.weight" for pos, m, _ in blocks if m == "M"
               for kind in ("wk", "wv", "w_beta")}

        def read(name):
            keys.remove(name)
            return fetch(name)

        def verify(name, values):
            t = remaining.pop(name)
            if tuple(t.shape[::-1]) != values.shape:
                raise ValueError(f"{name} geometry: {t.shape} vs {values.shape}")
            if t.tensor_type == gguf.GGMLQuantizationType.BF16 and values.dtype == np.uint16:
                target = t.data.view("<u2").reshape(values.shape)
            elif t.tensor_type == gguf.GGMLQuantizationType.F32 and values.dtype == np.float32:
                target = t.data
            else:
                raise ValueError(f"{name} precision {t.tensor_type} vs {values.dtype}")
            if not np.array_equal(values, target):
                raise ValueError(f"{name} contents")
        for src, dst in tensors(pattern):
            x = read(src)
            # The pinned converter drops qscale_weight for a BF16 source.
            # Check the plane itself and verify the matrix's unscaled words.
            scale = src.removesuffix(".weight") + ".qscale_weight"
            if scale in keys:
                scales = read(scale)
                if (x.dtype != torch.bfloat16 or scales.dtype != torch.float32 or
                        tuple(scales.shape) != (x.shape[0], x.shape[1] // 32)):
                    raise ValueError(f"{src} unexpected scales")
                bits = scales.numpy().view(np.uint32)
                if (bits & 0x807fffff).any() or (bits >> 23).min() < 3 or (bits >> 23).max() > 246:
                    raise ValueError(f"{src} invalid UE8M0 plane")
                dropped += 1
            if src.endswith(("_logit", ".A_log")):
                x = x.float()
            if src.endswith(".read_logit"):
                x = torch.sigmoid(x)
            elif src.endswith(".write_logit"):
                x = 2 * torch.sigmoid(x)
            elif src.endswith(".retention_logit"):
                x = torch.diag(1 - 0.1 * torch.sigmoid(-x))
            elif src.endswith(".A_log"):
                x = -torch.exp(x)
            if src in gdp:
                verify(dst, step_order(x.view(torch.uint16).numpy()))
            elif x.ndim == 2 and not dst.endswith((".indexer.proj.weight", ".ffn_gate_inp.weight", "_mix.weight")):
                verify(dst, x.view(torch.uint16).numpy())
            else:
                verify(dst, x.float().numpy())
        if full and dropped != 104:
            raise ValueError(f"unexpected number of checkpoint scale planes: {dropped}")
        experts = 0
        for index, (pos, mixer, ffn) in enumerate(blocks):
            if mixer == "M":
                q, k, v = (read(f"layers.{pos}.attention.{p}_conv1d.weight").float().numpy() for p in "qkv")
                verify(f"blk.{index}.ssm_conv1d.weight", np.concatenate([q, step_order(k), step_order(v)]))
            if ffn != "E":
                continue
            for part, direction, rows, cols in [(1, "up", 4096, 768), (2, "down", 768, 4096)]:
                t = remaining.pop(f"blk.{index}.ffn_{direction}_exps.weight")
                if t.tensor_type != gguf.GGMLQuantizationType.MXFP4 or tuple(t.shape) != (cols, rows, 512):
                    raise ValueError("wrong expert storage")
                packed = t.data.reshape(512, rows, cols // 32, 17)
                for i in range(512):
                    name = f"layers.{pos}.experts.{i}.w{part}.weight"
                    check_expert(packed[i], read(name).view(torch.uint8).numpy(),
                                 read(name + "_scale").view(torch.uint8).numpy())
                    experts += 1
        if keys or remaining:
            raise ValueError(f"unaccounted source or GGUF tensors {sorted(keys)[:3]} {list(remaining)[:3]}")
    return dict(source=total, gguf=tensor_count, expert_matrices=experts, dropped_scales=dropped)


def compare_rows(ref, got, positions):
    result = _logits(zip(ref, got, strict=True), 0)
    for key in ("max_abs_position", "max_kl_position"):
        result[key] = int(positions[result[key]])
    result["mismatch_positions"] = [int(i) for i, a, b in zip(positions, ref, got, strict=True)
                                    if a.argmax() != b.argmax()]
    return result


def compare_history(capture, engine, reference):
    import torch

    meta = metadata(engine / "engine.json")
    report = metadata(reference / "report.json")
    if (meta["slice_manifest"] != report["slice_manifest"] or report["fork_commit"] != FORK or
            report["native_wide_reads"] or meta["native_wide_reads"] or
            meta["slice_manifest"]["positions"] != [4, 5] or meta["route"] != "exact-lossless-bf16kv" or
            report["kv_cache_dtype"] != "bfloat16"):
        raise ValueError("unmatched R1-EB slice")
    fork = torch.load(reference / "captures.pt", map_location="cpu", weights_only=True)
    if list(fork["ids"]) != meta["prompt"] or list(fork["generated"]) != meta["generated"]:
        raise ValueError("different forced histories")
    history = meta["prompt"] + meta["generated"][:-1]
    if np.fromfile(capture / "ids.i32", dtype="<i4").tolist() != history:
        raise ValueError("llama.cpp token mismatch")
    positions = meta["positions"]
    suffix = list(range(len(meta["prompt"]) - 1, len(history)))

    def logits(file, n):
        x = np.fromfile(file, dtype="<f4").reshape(-1, VOCAB)
        return _rows(x, n, VOCAB, str(file))

    batch = logits(capture / "prefill.f32", len(history))
    single = logits(capture / "decode.f32", len(history))
    _, chunks = _prompt_logits(fork["second"], len(history), VOCAB, "R1")
    steps = np.concatenate([_rows(t, 1, VOCAB, "R1 step") for t in fork["first"]["logits"]])
    return dict(r1_batch=compare_rows(np.concatenate(chunks), batch, range(len(history))),
                r1_steps=compare_rows(steps, single[suffix], suffix),
                engine_batch=compare_rows(logits(engine / "logits.f32", len(positions)), batch[positions], positions),
                engine_steps=compare_rows(logits(engine / "decode.f32", len(suffix)), single[suffix], suffix),
                llama_batch_vs_single=compare_rows(batch, single, range(len(history))))


def compare_full(capture, exact, sequence, offset, *, native=None):
    """Compare the same next-token distributions in nats, including target negative log likelihood."""
    tokens = sequence["tokens"]
    positions = sequence["positions"]
    if (not positions or sorted(set(positions)) != positions or positions[0] < 0 or positions[-1] >= len(tokens) - 1 or
            any(not 0 <= x < VOCAB for x in tokens)):
        raise ValueError("invalid sequence or capture positions")
    if np.fromfile(capture / "ids.i32", dtype="<i4").tolist() != tokens:
        raise ValueError("llama.cpp history differs from Engine")
    ref = exact[offset:offset + len(positions)]
    if ref.shape != (len(positions), VOCAB) or not np.isfinite(ref).all():
        raise ValueError("missing or invalid lossless rows")
    targets = [tokens[p + 1] for p in positions]

    def read(file):
        x = np.memmap(capture / file, mode="r", dtype="<f4").reshape(-1, VOCAB)
        if x.shape != (len(tokens), VOCAB) or not np.isfinite(x).all():
            raise ValueError(f"invalid llama.cpp capture: {file}")
        return x[positions]

    def compare(a, b):
        def nll(row, target):
            shifted = row.astype(np.float64) - float(row[target])
            peak = shifted.max()
            return peak + np.log(np.exp(shifted - peak).sum())

        result = compare_rows(a, b, positions)
        delta = [nll(y, t) - nll(x, t) for x, y, t in zip(a, b, targets, strict=True)]
        return {**result, "mean_dnll": float(np.mean(delta)), "max_abs_dnll": float(np.max(np.abs(delta)))}

    batch = read("prefill.f32")
    single = read("decode.f32")
    if native is not None:
        if native.shape != ref.shape or not np.isfinite(native).all():
            raise ValueError("missing or invalid native rows")
        return {"id": sequence["id"], "domain": sequence["domain"], "positions": len(positions),
                "exact_vs_native": compare(ref, native), "batch_vs_native": compare(batch, native),
                "single_vs_native": compare(single, native)}
    return {"id": sequence["id"], "domain": sequence["domain"], "positions": len(positions),
            "exact_vs_batch": compare(ref, batch), "exact_vs_single": compare(ref, single),
            "batch_vs_single": compare(batch, single)}


def verified_histories(folder, gguf, snapshot):
    model = receipts.inputs(snapshot, gguf)
    exact = {f: snapshot.digest(folder / f) for f in ("exact.json", "exact.f32")}
    sequences = metadata(folder / "exact.json")["sequences"]
    histories = [receipts.verify(snapshot, model, folder / s["id"], s["tokens"]) for s in sequences]
    return dict(model=model, histories=histories, exact=exact)


def audited_histories(folder):
    audit = metadata(folder / "llama-audit.json")
    snapshot = receipts.Snapshot()
    gguf = Path(audit["model"]["gguf"][0]["path"])
    if verified_histories(folder, gguf, snapshot) != audit:
        raise ValueError("capture differs from the completed full weight audit")
    return snapshot


def compare_native(folder, profile):
    """Use the audited full captures to assess a forced native generation run."""
    snapshot = audited_histories(folder)
    header = metadata(profile / "engine.json")
    meta = metadata(folder / "exact.json")
    sequences = meta["sequences"]
    if (header["sequences"] != sequences or [s["index"] for s in sequences] != [0, 8, 16, 24] or
            meta["route"] != "lossless" or meta["load"]["mistral5"]["weights"] != "exact" or
            header["signature"] != "mistral5-a16" or header["profile"] not in {"exact", "mixed8", "dense8"}):
        raise ValueError("native and audited profiles are inconsistent")
    exact = np.memmap(folder / "exact.f32", mode="r", dtype="<f4").reshape(-1, VOCAB)
    if len(exact) != sum(len(s["positions"]) for s in sequences):
        raise ValueError("inconsistent exact row count")
    offset = 0
    results = []
    for i, (seq, counts) in enumerate(zip(sequences, header["verification"], strict=True)):
        if not 0 < counts["accepted"] < counts["drafted"]:
            raise ValueError("expected real matches and corrections")
        native = np.memmap(profile / f"{i}.f32", mode="r", dtype="<f4").reshape(-1, VOCAB)
        result = compare_full(folder / seq["id"], exact, seq, offset, native=native)
        results.append(dict(result, **counts, profile=header["profile"]))
        offset += result["positions"]
    snapshot.finish()
    yield from results


def full_comparison(source, gguf, folder):
    meta = metadata(folder / "exact.json")
    if (meta["route"] != "lossless" or meta["vocab"] != VOCAB or
            meta["load"]["mistral5"]["weights"] != "exact"):
        raise ValueError("expected an exact-weight lossless Engine capture")
    sequences = meta["sequences"]
    if [s["index"] for s in sequences] != [0, 8, 16, 24]:
        raise ValueError("expected four matched domains")
    snapshot = receipts.Snapshot()
    audit = verified_histories(folder, gguf, snapshot)
    weights = audit_weights(gguf, source)
    print("weights", json.dumps(weights), flush=True)
    tekken = metadata(source / "tekken.json")
    for seq in sequences:
        vocab = check_vocab(folder / seq["id"] / "pieces.bin", tekken)
        if vocab["mismatches"]:
            raise ValueError(f"token spellings differ: {vocab}")
    print("vocabulary", json.dumps(vocab), flush=True)
    exact = np.memmap(folder / "exact.f32", dtype="<f4", mode="r").reshape(-1, VOCAB)
    if len(exact) != sum(len(seq["positions"]) for seq in sequences):
        raise ValueError("capture and logits file disagree")
    offset = 0
    for seq in sequences:
        result = compare_full(folder / seq["id"], exact, seq, offset)
        print("logits", json.dumps(result, allow_nan=False), flush=True)
        offset += len(seq["positions"])
    snapshot.finish()
    (folder / "llama-audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="slice folder or, with --full, original checkpoint")
    parser.add_argument("gguf", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--full", action="store_true", help="compare the full model using an IQS lossless capture")
    args = parser.parse_args()
    if args.full:
        full_comparison(args.source, args.gguf, args.capture)
        return
    source = args.source / "exact"
    manifest = metadata(source / "slice.json")
    with (source / "consolidated.safetensors").open("rb") as stream:
        if (manifest != metadata(args.source / "R1-EB" / "report.json")["slice_manifest"] or
                hashlib.file_digest(stream, "sha256").hexdigest() != manifest["sha256"]):
            raise ValueError("wrong reference slice")
    snapshot = receipts.Snapshot()
    meta = metadata(args.source / "engine-R1-EB-lossless" / "engine.json")
    receipts.verify(snapshot, receipts.inputs(snapshot, args.gguf), args.capture, meta["prompt"] + meta["generated"][:-1])
    vocab = check_vocab(args.capture / "pieces.bin", metadata(source / "tekken.json"))
    print("vocabulary", json.dumps(vocab), flush=True)
    print("logits", json.dumps(compare_history(args.capture, args.source / "engine-R1-EB-lossless",
                                               args.source / "R1-EB"), allow_nan=False), flush=True)
    print("weights", json.dumps(audit_weights(args.gguf, source / "consolidated.safetensors")))
    snapshot.finish()
    if vocab["mismatches"]:
        raise ValueError("token spellings differ")


if __name__ == "__main__":
    main()
