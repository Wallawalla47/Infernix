"""Nano G1: execute Mistral's pinned decoder with CPU operators from lossless-route.md §2c.

Read only the publisher methods we execute. Importing vLLM itself would initialize its
CUDA extensions and replace the reference operations with hardware-specific kernels.
The input is one or more independent causal sequences. The standard G1 capture
is shorter than the selector budget, so every causal key participates.
"""

from __future__ import annotations

import ast
from functools import partial
import hashlib
import math
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import torch

from tools.artifact.schema import binding_parts
from . import exact
from .overrides import exact_attention, exact_causal_conv, fla_gated_delta_rule
from .tensor import Shadow, value

BF16, FP32 = torch.bfloat16, torch.float32
FORK = "16916ca8d880553d3fa46e40715654c1b6d2f2c3"
# UTF-8 files with newlines normalized, independent of autocrlf.
FILES = {
    "model": "d946533e0630c027fc307a96bff44608f4d3198eb8882cbddb5fe07d93151348",
    "moe": "4a1eeb196129d38ae5d60f25ab56096e0ea967b0be123df62cde865e15f0c620",
    "mlp": "fa90acbee467dc966ccf4ae367a70ad4b2ea9d43ef04d0fba81ef44ae6dbc1a7",
    "gdp": "9ebe8e459f49a91a97efcae263511f48df8dcc3a25cf14b0d84a7f399059f3b9",
}


def publisher(root: Path) -> SimpleNamespace:
    folder = root / "vllm/models/mistral/mistral_large5/nvidia"
    modules = {}
    for name, digest in FILES.items():
        path = folder / (name + ".py")
        source = path.read_text(encoding="utf-8")
        if hashlib.sha256(source.encode()).hexdigest() != digest:
            raise ValueError(f"{path} differs from pinned Mistral fork {FORK}")
        modules[name] = ast.parse(source, str(path))

    def method(unit, cls, name, **bindings):
        tree = modules[unit]
        if cls:
            tree, = (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
        fn, = (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        if fn.decorator_list:
            raise ValueError(f"unexpected decorator on {cls}.{name}")
        # Annotations stay deferred. Only the single-rank, no-overlap
        # branches receive bindings. Any unexpected extension call fails.
        bindings.setdefault("torch", torch)
        exec(compile(ast.Module([fn], []), str(folder / (unit + ".py")), "exec"), bindings)
        return bindings[name]

    layer = partial(method, "model", "MistralLarge5DecoderLayer")
    types = {"MistralGDPAttention": GDP, "MistralLatentMoE": Latent,
             "WideRead": lambda connection, norm, *args, **kwargs: (connection, norm)}
    ops = SimpleNamespace(vllm=SimpleNamespace(mistral_large5_clamped_relu2=clamped))
    group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    return SimpleNamespace(
        group=group,
        expand=method("gdp", None, "_expand_householder_updates"),
        feed=method("mlp", "ClampedReLU2FeedForward", "forward", torch=SimpleNamespace(ops=ops),
                    call_row_parallel=lambda w, x: w(x)),
        latent=method("moe", "MistralLatentMoE", "forward"),
        inputs=layer("input_reads", **types),
        block=layer("forward", wide_reads=lambda streams, reads: (streams, read_all(streams, reads)), **types),
        model=method("model", "MistralLarge5Model", "forward",
                     get_pp_group=lambda: group, IntermediateTensors=lambda data: data),
    )


def f(x):
    return exact.round_to(x, FP32)


def b(x):
    return exact.round_to(x, BF16)


def clamped(x, cap, *, routed=False):
    positive = torch.clamp_min(x, 0)
    y = f(cap * exact.transcendental("tanh", f(positive / cap), FP32))
    if routed:
        y = b(y)
    return b(f(y * y))


def normalize(x, gain, eps, *, gate=None):
    if gate is not None:
        x = f(x * exact.transcendental("silu", gate, FP32))
    squares = x * x
    m = exact.reduce_sum(f(squares) if gate is not None else squares, [-1], True, FP32, x.shape[-1])
    inv = exact.transcendental("rsqrt", f(m + float(np.float32(eps))), FP32)
    unit = f(x * inv)
    return b(f(unit * gain)) if gate is not None else b(b(unit) * gain)


def read_all(streams, reads):
    results = []
    for read, norm in reads:
        x = read.read_normed(streams, norm)
        results.append((x, x))
    return tuple(results)


class Connection:
    def __init__(self, w, path, forget=None):
        def sigma(name, sign=1):
            return exact.transcendental("sigmoid", sign * w.logical(name, (3,)), FP32)

        self.mix = b(sigma(path if forget is None else path + "read"))
        if forget is not None:
            self.scale = b(2 * sigma(path + "write"))
            self.keep = b(f(1 - f(float(np.float32(forget)) * sigma(path + "retention", -1))))

    def read_normed(self, streams, norm):
        x = streams.reshape(len(streams), 3, -1)
        return norm(exact.reduce_sum(x * self.mix[:, None], [1], False, BF16))

    def write(self, streams, update):
        retained = b(streams.reshape(len(streams), 3, -1) * self.keep[:, None])
        # The publisher adds the two branches in the unfused path.
        # Round that addition before applying the single FP32 FMA.
        update = b(f(update))
        return b(f(retained + update[:, None] * self.scale[:, None])).reshape_as(streams)

    def write_and_read(self, streams, update, extra, reads, *, reduce_update):
        assert not reduce_update and extra is None
        result = self.write(streams, update)
        return result, read_all(result, reads)


def linear(w, name, k, n, dtype=BF16):
    weight = w.logical(name, (n, k))
    return lambda x: (exact.matmul(x, weight.T, dtype), None)


def ffn(w, path, inner, ref):
    layer = SimpleNamespace(w1=linear(w, path + "up", 3072, inner),
                            w2=linear(w, path + "down", inner, 3072), clamp_scale=16.)
    return Bound(layer, ref.feed)


class Bound:
    def __init__(self, fields, forward):
        self.__dict__.update(vars(fields))
        self.forward = forward

    def __call__(self, *args, **kwargs):
        return self.forward(self, *args, **kwargs)


# One selected RG16 record at a time. The row pairs are eight rows
# apart, and each of their 32 consecutive weights spans eight quads.
def unpack(raw, rows, k):
    tiles = np.frombuffer(raw, dtype=np.uint8).reshape(rows // 16, k // 32, 272)
    pairs = tiles[:, :, :256].reshape(rows // 16, k // 32, 8, 8, 4).transpose(0, 3, 1, 2, 4)
    codes = np.concatenate((pairs & 15, pairs >> 4), axis=1).reshape(rows, k // 32, 32)
    exponents = tiles[:, :, 256:].transpose(0, 2, 1).astype(np.int16).reshape(rows, k // 32, 1) - 127
    levels = np.array([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.])
    return torch.from_numpy(np.ldexp(levels[codes], exponents).reshape(rows, k))


def route(logits, bias, scale, top_k):
    probabilities = exact.transcendental("sigmoid", logits, FP32)
    keys = f(probabilities + bias)
    ids = keys.argsort(dim=-1, descending=True, stable=True)[:, :top_k]
    chosen = probabilities.gather(1, ids)
    total = exact.reduce_sum(chosen, [1], True, FP32)
    return ids, f(f(chosen / total) * float(np.float32(scale)))


class Experts:
    def __init__(self, w, path, config):
        name = path + "experts"
        (oid, start, stop), = binding_parts(w.bindings[name], w.objects, name)
        bank = w.objects[oid]
        self.read = w.artifact.read_range
        self.offset = bank.offset
        self.count, self.hidden, self.inner = bank.shape
        if (bank.format != "mxfp4_e2m1_g32_e8m0" or start or self.hidden != 768 or self.inner != 4096 or
                stop != self.count * self.hidden * self.inner or self.count != config["num_experts"]):
            raise ValueError("expected a complete Nano expert bank")
        self.bias = w.logical(path + "router_bias", (self.count,))
        self.scale = config["routed_scale"]
        self.top_k = config["num_experts_per_tok"]

    def __call__(self, x, logits):
        ids, weights = route(logits, self.bias, self.scale, self.top_k)
        output = x.new_empty((len(x), self.top_k, self.hidden))
        matrix = self.hidden * self.inner // 32 * 17
        for expert in ids.unique().tolist():
            token, rank = torch.where(ids == expert)
            raw = memoryview(self.read(self.offset + 2 * expert * matrix, 2 * matrix))
            up = unpack(raw[:matrix], self.inner, self.hidden)
            hidden = clamped(exact.matmul(x[token], up.T, BF16), 16., routed=True)
            down = unpack(raw[matrix:], self.hidden, self.inner)
            output[token, rank] = exact.matmul(hidden, down.T, BF16)
        return b(exact.reduce_sum(f(output * weights[..., None]), [1], False, FP32))


class Latent(Bound):
    def __init__(self, w, path, params, ref):
        fields = SimpleNamespace(
            shortcut_wide_residual=Connection(w, path + "reader"),
            shortcut_norm=norm(w, path + "pre_norm", params),
            gate=linear(w, path + "router", 3072, params["moe"]["num_experts"], FP32),
            routed_expert_down_proj=linear(w, path + "latent_down", 3072, 768),
            experts=Experts(w, path, params["moe"]),
            routed_expert_norm=norm(w, path + "latent_norm", params, 768),
            routed_expert_up_proj=linear(w, path + "latent_up", 768, 3072),
            shared_experts=ffn(w, path + "shared/", 4096, ref),
        )
        super().__init__(fields, ref.latent)


def norm(w, name, params, width=3072):
    return partial(normalize, gain=w.logical(name, (width,)), eps=params["norm_eps"])


class GDP:
    wqkv_gate = None

    def __init__(self, w, path, params, ref, batch=1):
        self.w, self.path, self.params, self.ref = w, path, params, ref
        self.batch = batch

    def __call__(self, positions, x, *, qkv_gate_input):
        assert qkv_gate_input is x
        c = self.params["gdp"]
        heads, dk, dv = c["n_qk_heads"], c["qk_head_dim"], c["v_head_dim"]
        steps = c["num_householder"]
        h = self.params["dim"]

        def projected(name, width):
            return linear(self.w, self.path + name, h, width)(x)[0]

        def conv(name, width):
            data = projected(name, width)
            taps = self.w.logical(self.path + name + "_conv", (width, c["conv_kernel_size"]))
            streams = data.reshape(self.batch, -1, width).transpose(1, 2)
            result = exact_causal_conv(Shadow(streams, BF16), Shadow(taps, BF16), activation="silu")
            return value(result).transpose(1, 2).reshape(-1, width)

        q = conv("query", heads * dk).reshape(-1, heads, dk)
        k = conv("key", heads * steps * dk).reshape(-1, heads, steps, dk)
        v = conv("value", heads * steps * dv).reshape(-1, heads, steps, dv)
        gate = projected("gate", heads * dv).reshape(-1, heads, dv)
        beta = exact.transcendental("sigmoid", projected("beta", heads * steps), FP32).reshape(-1, heads, steps)
        dt = f(projected("decay", heads) + self.w.logical(self.path + "dt_bias", (heads,)))
        rate = exact.transcendental("exp", self.w.logical(self.path + "a_log", (heads,)), FP32)
        g = f(-rate * exact.softplus(dt, 1., math.inf, FP32))
        expanded = self.ref.expand(q, k, v, g, beta)
        operands = [Shadow(z.reshape(self.batch, -1, *z.shape[2:]), dtype)
                    for z, dtype in zip(expanded, (BF16, BF16, BF16, FP32, FP32), strict=True)]
        out, _ = fla_gated_delta_rule(*operands, use_qk_l2norm_in_kernel=True)
        gain = self.w.logical(self.path + "output_norm", (heads, dv))
        readout = value(out)[:, steps - 1::steps].reshape(-1, heads, dv)
        y = normalize(readout, gain, self.params["norm_eps"], gate=gate)
        return linear(self.w, self.path + "output", heads * dv, h)(y.flatten(1))[0]


class MQA:
    # The presence of an indexer makes the publisher keep the normalized input.
    indexer = True

    def __init__(self, w, path, params, batch=1):
        self.w, self.path, self.params = w, path, params
        self.batch = batch

    def __call__(self, x, *, normed_hidden_states):
        assert x is normed_hidden_states
        h, heads, d = self.params["dim"], self.params["n_heads"], self.params["head_dim"]

        def operand(name, count):
            y = linear(self.w, self.path + name, h, count * d)(x)[0]
            return Shadow(y.reshape(self.batch, -1, count, d).transpose(1, 2), BF16)

        q, k, v = operand("query", heads), operand("key", 1), operand("value", 1)
        y, _ = exact_attention(None, q, k, v, None, 1 / math.sqrt(d))
        return linear(self.w, self.path + "output", heads * d, h)(value(y).reshape(len(x), -1))[0]


class Layers:
    """Bind a block when the fork requests it, releasing its weights at the next block."""

    def __init__(self, w, ref, log, batch=1):
        self.batch = batch
        self.w, self.ref, self.log = w, ref, log
        self.params = w.config["params"]
        pattern = self.params["hybrid_layer_pattern"]
        self.blocks = re.findall(r"[M*][E-]?", pattern)
        if not self.blocks or "".join(self.blocks) != pattern or self.params["dim"] != 3072:
            raise ValueError("unsupported Nano block sequence")

    def __getitem__(self, i):
        w, ref, p = self.w, self.ref, self.params
        w.release()
        self.log(f"Nano block {i + 1}/{len(self.blocks)}")
        path = f"text/blocks/{i}/"
        forget = p["residual"]["wide_residual"]["retention"]["max_forget"]
        pattern = self.blocks[i]
        mixer = (GDP(w, path + "gdp/", p, ref, self.batch) if pattern[0] == "M"
                 else MQA(w, path + "attention/", p, self.batch))
        mlp = None
        if pattern.endswith("E"):
            mlp = Latent(w, path + "moe/", p, ref)
        elif pattern.endswith("-"):
            mlp = ffn(w, path + "ffn/", p["hidden_dim"], ref)
        layer = SimpleNamespace(
            self_attn=mixer, mlp=mlp, fuse_wide_ar=False, routed_moe_overlap=None, next_wide_reads=None,
            input_layernorm=norm(w, path + "attention_norm", p),
            attention_wide_residual=Connection(w, path + "attention_connection/", forget),
        )
        if mlp is not None:
            layer.post_attention_layernorm = norm(w, path + "ffn_norm", p)
            layer.ffn_wide_residual = Connection(w, path + "ffn_connection/", forget)
        layer.input_reads = partial(ref.inputs, layer)
        return Bound(layer, ref.block)


def head(w, x):
    # The head is too large for the shadow's full binary64 matrix
    # plus the two absolute-value operands. Decode a row tile at a time.
    name = "text/output_head"
    (oid, start, stop), = binding_parts(w.bindings[name], w.objects, name)
    obj = w.objects[oid]
    vocab, dim = obj.shape
    if start or stop != vocab * dim or obj.format != "bf16" or vocab != w.config["params"]["vocab_size"]:
        raise ValueError("expected one complete BF16 head")
    rows = []
    for first in range(0, vocab, 4096):
        n = min(vocab - first, 4096)
        data = w.artifact.read_range(obj.offset + first * dim * 2, n * dim * 2)
        u = np.frombuffer(data, dtype="<u2").astype(np.uint32) << 16
        weights = torch.from_numpy(u.view(np.float32)).double().reshape(n, dim)
        rows.append(exact.matmul(x, weights.T, FP32))
    return torch.cat(rows, dim=1)


def resume_key(w, tokens):
    """A checkpoint belongs to one artifact, input order, fork and exact operator implementation."""
    owner = w.artifact
    stamp = []
    for i, entry in enumerate(owner.directory.files):
        file = owner.path.parent / entry.path if i else owner.path
        info = file.stat()
        stamp.append((str(file.resolve()), info.st_size, info.st_mtime_ns))
    digest = hashlib.sha256(repr((owner.artifact_id.hex(), stamp, tokens, FILES, torch.__version__)).encode())
    for name in ("mistral5", "overrides", "exact", "tensor", "weights"):
        digest.update(Path(__file__).with_name(name + ".py").read_bytes())
    return digest.hexdigest()


class Progress:
    """A single atomic snapshot of the publisher's inter-stage BF16 streams."""

    def __init__(self, path, key):
        self.path, self.key = Path(path), key

    def stamp(self, count, bits):
        digest = hashlib.sha256(f"{self.key}:{count}:{bits.shape}".encode())
        digest.update(bits)
        return digest.hexdigest()

    def restore(self, rows, blocks):
        if not self.path.exists():
            return 0, None
        with np.load(self.path, allow_pickle=False) as saved:
            n, data = int(saved["completed"].item()), saved["streams"]
            if (n < 1 or n > blocks or data.shape != (rows, 3 * 3072) or data.dtype != np.uint16 or
                    self.stamp(n, data) != saved["stamp"].item()):
                raise ValueError(f"{self.path}: incompatible or corrupt Nano shadow checkpoint")
        return n, torch.from_numpy(data).view(BF16).double()

    def save(self, completed, streams):
        import tempfile
        words = streams.bfloat16().contiguous()
        if not torch.equal(words.double(), streams):
            raise ValueError("inter-stage output did not preserve BF16 streams")
        data = words.view(torch.uint16).numpy()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as tmp:
            np.savez(tmp, completed=completed, streams=data, stamp=self.stamp(completed, data))
        Path(tmp.name).replace(self.path)


def trunk(model, ref, ids, progress=None, until=None):
    if progress is None:
        return ref.model(model, ids, torch.arange(len(ids)))
    # Use the fork's pipeline interface. It passes only the three
    # residual streams between stages. GDP and attention states are
    # private to their own layer and never cross such a boundary.
    blocks = len(model.layers.blocks)
    first, streams = progress.restore(len(ids), blocks)
    positions = torch.arange(len(ids))
    ref.group.is_last_rank = False
    for layer in range(first, blocks):
        ref.group.is_first_rank = layer == 0
        model.start_layer, model.end_layer = layer, layer + 1
        streams = ref.model(model, ids, positions, intermediate_tensors={"hidden_states": streams})["hidden_states"]
        progress.save(layer + 1, streams)
        if until is not None and layer + 1 >= until:
            return None
    ref.group.is_first_rank, ref.group.is_last_rank = False, True
    model.start_layer = model.end_layer = blocks
    return ref.model(model, ids, positions, intermediate_tensors={"hidden_states": streams})


def run(w, tokens, positions, log, root, *, checkpoint=None, until=None):
    ref = publisher(Path(root))
    p = w.config["params"]
    for sequence, keep in zip(tokens, positions, strict=True):
        if len(sequence) > p["dsa"]["topk"]:
            raise ValueError("Nano G1 covers causal prefixes only through the sparse selection budget")
        if not keep or min(keep) < 0 or max(keep) >= len(sequence):
            raise ValueError("position outside Nano capture")
    uniform = len(set(map(len, tokens))) == 1
    if checkpoint is not None and not uniform:
        raise ValueError("Nano checkpointing needs equal-length sequences")
    progress = Progress(checkpoint, resume_key(w, tokens)) if checkpoint is not None else None
    # Pack only the independent rows. Each convolution, recurrence and
    # causal attention explicitly restores the sequence dimension.
    layers = Layers(w, ref, log, len(tokens) if uniform else 1)
    model = SimpleNamespace(
        embed_input_ids=lambda ids: w.rows("text/token_embedding", ids.tolist()),
        residual_in_fp32=False, num_residual_streams=3, sp_residual=None,
        start_layer=0, end_layer=len(layers.blocks), layers=layers,
        norm=norm(w, "text/final_norm", p), wide_residual_readout=Connection(w, "text/readout"),
    )
    if uniform:
        output = trunk(model, ref, torch.tensor(tokens).flatten(), progress, until)
        if output is None:
            return None
        selected = [seq[keep] for seq, keep in zip(output.chunk(len(tokens)), positions, strict=True)]
    else:
        selected = [trunk(model, ref, torch.tensor(seq))[keep] for seq, keep in zip(tokens, positions, strict=True)]
    w.release()
    log("Nano FP32 vocabulary logits")
    return head(w, torch.cat(selected)).split([len(keep) for keep in positions])
