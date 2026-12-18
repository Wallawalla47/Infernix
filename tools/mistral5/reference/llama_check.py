"""Audit the pinned llama.cpp M*E BF16 slice and compare frozen R1-EB histories on CPU."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from tools.mistral5.reference.capture_checks import _logits, _prompt_logits, _rows
from tools.mistral5.upstream_check import FORK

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


def tensors():
    yield "tok_embeddings.weight", "token_embd.weight"
    yield "output.weight", "output.weight"
    yield "norm.weight", "output_norm.weight"
    yield "wide_residual_readout.read_logit", "hc_head_read.weight"
    for i in (0, 1):
        layer, block = f"layers.{i}.", f"blk.{i}."
        yield layer + "attention_norm.weight", block + "attn_norm.weight"
        for a, b in zip("qkvo", ("q", "k", "v", "output"), strict=True):
            yield layer + f"attention.w{a}.weight", block + f"attn_{b}.weight"
        for a, b in [("attention", "attn")] + ([("ffn", "ffn")] if i else []):
            for x, y in (("reader.read", "read"), ("writer.write", "write"),
                         ("writer.discount.retention", "mix")):
                yield layer + f"{a}_connection.{x}_logit", block + f"hc_{b}_{y}.weight"
    for a, b in (("wo_gate", "attn_gate"), ("w_beta", "ssm_beta"), ("w_decay", "ssm_alpha"),
                 ("o_norm", "ssm_norm")):
        yield f"layers.0.attention.{a}.weight", f"blk.0.{b}.weight"
    yield "layers.0.attention.decay.A_log", "blk.0.ssm_a.weight"
    yield "layers.0.attention.decay.dt_bias", "blk.0.ssm_dt.bias"
    for a, b in (("q_input_norm", "q_norm"), ("k_norm", "k_norm"), ("wk", "attn_k"),
                 ("wq_b", "attn_q_b"), ("weights_proj", "proj")):
        for suffix in (["weight", "bias"] if a.endswith("norm") else ["weight"]):
            yield f"layers.1.attention.indexer.{a}.{suffix}", f"blk.1.indexer.{b}.{suffix}"
    for a, b in (("ffn_norm", "norm"), ("gate", "gate_inp"), ("routed_expert_down_proj", "latent_down"),
                 ("routed_expert_up_proj", "latent_up"), ("routed_expert_norm", "routed_norm"),
                 ("shared_experts.w1", "up_shexp"), ("shared_experts.w2", "down_shexp"),
                 ("shortcut_moe_pre_norm", "pre_exp_norm")):
        yield f"layers.1.{a}.weight", f"blk.1.ffn_{b}.weight"
    yield "layers.1.router_biases", "blk.1.exp_probs_b.bias"
    yield "layers.1.shortcut_moe_reader.read_logit", "blk.1.hc_moe_read.weight"


def step_order(x):
    # Source leading index is (head * 3 + step) * head_dim + channel.
    return np.concatenate([x.reshape(24, 3, -1, x.shape[-1])[:, i] for i in range(3)]).reshape(x.shape)


def audit_weights(gguf_path, source):
    import gguf
    import torch
    from safetensors import safe_open

    reader = gguf.GGUFReader(gguf_path)
    remaining = {t.name: t for t in reader.tensors}
    if len(remaining) != 49 or len(reader.tensors) != 49:
        raise ValueError("expected 49 GGUF tensors")
    with safe_open(source, framework="pt", device="cpu") as s:
        keys = set(s.keys())

        def read(name):
            keys.remove(name)
            return s.get_tensor(name)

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

        for src, dst in tensors():
            x = read(src)
            # conversion/base.py promotes BF16 before modify_tensors.
            # Reordering and exact BF16 copies below use the original words.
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
            if src in ("layers.0.attention.wk.weight", "layers.0.attention.wv.weight",
                       "layers.0.attention.w_beta.weight"):
                verify(dst, step_order(x.view(torch.uint16).numpy()))
            elif (x.ndim == 2 and dst not in ("blk.1.indexer.proj.weight", "blk.1.ffn_gate_inp.weight")
                  and not dst.endswith("_mix.weight")):
                verify(dst, x.view(torch.uint16).numpy())
            else:
                verify(dst, x.float().numpy())
        q, k, v = (read(f"layers.0.attention.{p}_conv1d.weight").float().numpy() for p in "qkv")
        verify("blk.0.ssm_conv1d.weight", np.concatenate([q, step_order(k), step_order(v)]))
        for part, direction, rows, cols in [(1, "up", 4096, 768), (2, "down", 768, 4096)]:
            t = remaining.pop(f"blk.1.ffn_{direction}_exps.weight")
            if t.tensor_type != gguf.GGMLQuantizationType.MXFP4 or tuple(t.shape) != (cols, rows, 512):
                raise ValueError("wrong expert storage")
            blocks = t.data.reshape(512, rows, cols // 32, 17)
            for i in range(512):
                name = f"layers.1.experts.{i}.w{part}.weight"
                check_expert(blocks[i], read(name).view(torch.uint8).numpy(),
                             read(name + "_scale").view(torch.uint8).numpy())
        if keys or remaining:
            raise ValueError(f"unaccounted source or GGUF tensors {sorted(keys)[:3]} {list(remaining)[:3]}")
    return dict(source=2097, gguf=49, expert_matrices=1024)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slice", type=Path)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    source = args.slice / "exact"
    manifest = metadata(source / "slice.json")
    with (source / "consolidated.safetensors").open("rb") as stream:
        if (manifest != metadata(args.slice / "R1-EB" / "report.json")["slice_manifest"] or
                hashlib.file_digest(stream, "sha256").hexdigest() != manifest["sha256"]):
            raise ValueError("wrong reference slice")
    vocab = check_vocab(args.capture / "pieces.bin", metadata(source / "tekken.json"))
    print("vocabulary", json.dumps(vocab), flush=True)
    print("logits", json.dumps(compare_history(args.capture, args.slice / "engine-R1-EB-lossless",
                                               args.slice / "R1-EB"), allow_nan=False), flush=True)
    print("weights", json.dumps(audit_weights(args.gguf, source / "consolidated.safetensors")))
    if vocab["mismatches"]:
        raise ValueError("token spellings differ")


if __name__ == "__main__":
    main()
