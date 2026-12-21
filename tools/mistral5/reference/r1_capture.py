"""R1: run Mistral's own vLLM fork on a checkpoint slice and capture its block outputs and logits
(docs/maintainer/mistral5_nano-design.md §14.4, the R1 coverage matrix).

The fork does all the work itself: config adaptation, weight mapping and quantization, layer classes, attention and
GDP metadata, KV cache, kernels. The default uses two runtime patches choosing paths the fork already has, so
that it runs on SM120 (listed in the report):
  1. the sparse-MQA backend's capability gate also accepts major 12 (its Triton kernels and indexer then run);
  2. the MXFP4 routed experts take the fork's SM90 branch (MXFP4 x BF16, Humming), because its CuTe-DSL
     MXFP4 x MXFP8 experts run on SM100/SM103 only. This is the `--reference-experts bf16` arithmetic.
An optional --native-wide-reads control takes the fork's own native residual branch in isolation.

Captures (captures.pt): each block's output streams (forward hooks on the decoder layers) and the full-vocabulary
logits copied inside `compute_logits`, before any logprob or top-k step. Prompt logprobs are requested only so that
the engine computes logits at every prompt position.

Runs, in order:
  - a prefill of the prompt plus greedy decode steps (--max-tokens);
  - one prefill of the prompt extended by the generated tokens (decode against prefill at the same positions);
  - with --repeat, the extended prefill again (R1's run-to-run spread, row R1-EB-repeat).

usage (in the fork's environment): python r1_capture.py SLICE_DIR OUT_DIR (--ids IDS_JSON | --corpus TEXT --tokenizer TEKKEN_JSON)
           [--kv-cache-dtype auto|fp8_ds_mla|bfloat16] [--prompt-tokens 3000] [--max-tokens 8] [--repeat]
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

from capture_checks import NativeWideReads, check_captures

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch  # noqa: E402

PATCHES = []
CAPTURE = {"blocks": [], "logits": []}


def patch_sparse_mqa_capability():
    from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa

    cls = sparse_mqa.MistralSparseMQABackend
    original = cls.supports_compute_capability.__func__

    def supports(klass, capability):
        return capability.major in (9, 10, 12) or original(klass, capability)

    cls.supports_compute_capability = classmethod(supports)
    PATCHES.append("MistralSparseMQABackend.supports_compute_capability: also major 12 (Triton kernels)")


def patch_experts_sm120():
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.models.mistral.mistral_large5.nvidia import moe, mxfp4_routed_experts as mx
    from vllm.platforms import current_platform

    def sm120():
        return current_platform.is_cuda() and current_platform.get_device_capability().major == 12

    base = mx.MistralModelOptMxfp4Mxfp8RoutedExpertsConfig
    original_method = base.get_quant_method

    def get_quant_method(self, layer, prefix):
        if sm120() and isinstance(layer, RoutedExperts) and not self.is_layer_excluded(prefix):
            if self.packed_routed_experts:
                return mx.Mxfp4MoEMethod(moe=layer.moe_config)
            return mx.MistralHopperOnlineMxfp4MoEMethod(moe=layer.moe_config)
        return original_method(self, layer, prefix)

    base.get_quant_method = get_quant_method
    original_route = moe.ClampedReLU2RoutedExperts._get_quant_method

    def _get_quant_method(self, prefix, quant_config, moe_config):
        if quant_config is not None and moe_config.moe_backend == "auto" and sm120():
            moe_config.moe_backend = "humming"
        return original_route(self, prefix, quant_config, moe_config)

    moe.ClampedReLU2RoutedExperts._get_quant_method = _get_quant_method
    PATCHES.append("MXFP4 routed experts on SM120: the fork's SM90 branch (Mxfp4MoEMethod for packed experts, "
                   "moe_backend=humming), MXFP4 weights x BF16 activations")


def install_hooks(model):
    trunk = model.model
    for i, layer in enumerate(trunk.layers):
        def hook(module, args, output, i=i):
            streams = output[0] if isinstance(output, tuple) else output
            CAPTURE["blocks"].append((i, streams.detach().float().cpu()))
        layer.register_forward_hook(hook)

    original = model.compute_logits

    def compute_logits(hidden_states):
        logits = original(hidden_states)
        if logits is not None:
            CAPTURE["logits"].append(logits.detach().float().cpu())
        return logits
    model.compute_logits = compute_logits
    return [type(layer.self_attn).__name__ + "/" + type(layer.mlp).__name__ for layer in trunk.layers]


def install_gdp_probe(model):
    """Attach only after generation. Fused decode may leave decay/beta unwritten."""
    gdp = model.model.layers[0].self_attn
    CAPTURE["gdp"] = []

    def record(name, value):
        CAPTURE["gdp"].append((name, value.detach().float().cpu()))

    def parent(module, args, output):
        record("qkvz", output[0])

    original = gdp._decay_beta

    def decay_beta(hidden_states):
        if gdp._use_fused_decode_prep():
            raise RuntimeError("GDP probe needs a full prefill")
        record("input", hidden_states)
        logits = original(hidden_states)
        record("gates", logits)
        return logits

    def norm(module, args, output):
        record("normalized", output)

    def readout(module, args):
        record("readout", args[0])

    def output(module, args, result):
        record("output", result)

    gdp._decay_beta = decay_beta
    gdp.wqkv_gate.register_forward_hook(parent)
    gdp.o_norm.register_forward_pre_hook(readout)
    gdp.o_norm.register_forward_hook(norm)
    gdp.register_forward_hook(output)


def install_sparse_probe(model):
    """Observe the single sparse block and routed bank of the 4,5 pair."""
    from vllm.models.mistral.mistral_large5.nvidia import moe

    layers = model.model.layers
    if len(layers) != 2 or layers[0].mlp is not None or layers[1].mlp is None:
        raise RuntimeError("sparse probe needs the 4,5 pair")
    CAPTURE["values"] = []
    CAPTURE["routes"] = []
    CAPTURE["gate_input"] = []
    CAPTURE["gate_logits"] = []

    def gate_input(_module, args):
        x = args[0]
        if x.ndim != 2 or x.shape[1] != 3072 or x.dtype != torch.bfloat16:
            raise RuntimeError("unexpected shortcut at gate input")
        CAPTURE["gate_input"].append(x.detach().cpu())

    def qkv(module, args, result):
        projected = result[0]
        if projected.shape[1] != 4608 or projected.dtype != torch.bfloat16:
            raise RuntimeError("unexpected QKV projection")
        CAPTURE["values"].append(projected[:, -256:].detach().float().cpu())

    original = moe.sigmoid_bias_topk

    def routing(*args, **kwargs):
        weights, ids = original(*args, **kwargs)
        logits = args[0] if args else kwargs["logits"]
        if logits.dtype != torch.float32 or logits.shape != (ids.shape[0], 512):
            raise RuntimeError("unexpected sigmoid routing operand")
        CAPTURE["gate_logits"].append(logits.detach().cpu())
        CAPTURE["routes"].append(ids.detach().cpu())
        return weights, ids

    layers[1].self_attn.qkv_proj.register_forward_hook(qkv)
    layers[1].mlp.gate.register_forward_pre_hook(gate_input)
    moe.sigmoid_bias_topk = routing


def quant_methods(model):
    rows = []
    for name, module in model.named_modules():
        method = getattr(module, "quant_method", None)
        if method is not None and name.count(".") <= 5:
            weight = getattr(module, "weight", None)
            rows.append("%s: %s%s" % (name, type(method).__name__, "" if weight is None else " weight=%s" % weight.dtype))
    return rows


def fork_commit():
    import vllm

    root = os.path.dirname(os.path.dirname(os.path.abspath(vllm.__file__)))
    try:
        return subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown (%s)" % root


def prompt_ids(args, vocab):
    if args.ids:
        with open(args.ids, encoding="utf-8") as f:
            ids = json.load(f)
        if not isinstance(ids, list) or not ids or any(type(t) is not int or not 0 <= t < vocab for t in ids):
            raise SystemExit("an id in %s is outside the slice's vocabulary of %d" % (args.ids, vocab))
        return ids[:args.prompt_tokens]
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer

    with open(args.corpus, encoding="utf-8", errors="replace") as f:
        text = f.read()
    ids = [t for t in Tekkenizer.from_file(args.tokenizer).encode(text, bos=True, eos=False) if t < vocab]
    if len(ids) < args.prompt_tokens:
        raise SystemExit("the corpus gives %d tokens below the slice's vocabulary; %d wanted"
                         % (len(ids), args.prompt_tokens))
    return ids[:args.prompt_tokens]


def snapshot():
    taken = {k: list(v) for k, v in CAPTURE.items()}
    for v in CAPTURE.values():
        v.clear()
    return taken


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("slice")
    parser.add_argument("out")
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--ids", help="a JSON list of prompt token ids (as a previous run's ids.json)")
    prompt.add_argument("--corpus", help="a UTF-8 text file the prompt is encoded from (needs --tokenizer)")
    parser.add_argument("--tokenizer", help="the checkpoint's tekken.json")
    parser.add_argument("--kv-cache-dtype", default="auto")
    parser.add_argument("--prompt-tokens", type=int, default=3000)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--repeat", action="store_true", help="run the extended prefill again (run-to-run spread)")
    parser.add_argument("--native-wide-reads", action="store_true", help="isolate native residual rounding")
    parser.add_argument("--native-wide-norm", action="store_true",
                        help="also force the fork's native IR RMSNorm on the wide reads only")
    parser.add_argument("--probe-gdp", action="store_true", help="record first GDP boundaries in both prefills")
    parser.add_argument("--probe-sparse", action="store_true", help="record projected V and selected experts on 4,5")
    args = parser.parse_args()
    if args.prompt_tokens < 1 or args.max_tokens < 1:
        parser.error("token limits must be positive")
    if args.probe_gdp and not args.repeat:
        parser.error("--probe-gdp requires --repeat")
    if args.probe_sparse and not args.repeat:
        parser.error("--probe-sparse requires --repeat")
    if args.native_wide_norm and not args.native_wide_reads:
        parser.error("--native-wide-norm requires --native-wide-reads")
    os.makedirs(args.out, exist_ok=True)

    patch_sparse_mqa_capability()
    patch_experts_sm120()

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.models.mistral.mistral_large5.nvidia import wide_residual

    if wide_residual.envs.VLLM_BATCH_INVARIANT:
        parser.error("unset VLLM_BATCH_INVARIANT to avoid changing unrelated kernels")
    native = None
    if args.native_wide_reads:
        native = NativeWideReads(wide_residual.envs)
        wide_residual.envs = native
        PATCHES.append("wide_residual.wide_reads only: select native write/read/norm branch")
    if args.native_wide_norm:
        from vllm.ir.ops.layernorm import rms_norm

        ir_norm = rms_norm.impls["native"].impl_fn

        def native_norm(readout, streams, norm):
            nonlocal norm_calls
            norm_calls += 1
            x = readout.read(streams).to(norm.weight.dtype)
            return ir_norm(x, norm.weight, norm.variance_epsilon, norm.variance_size_override)

        norm_calls = 0
        wide_residual.WideResidualReadout.read_normed = native_norm
        PATCHES.append("WideResidualReadout.read_normed only: native IR rms_norm")

    with open(os.path.join(args.slice, "params.json"), encoding="utf-8") as f:
        params = json.load(f)
        vocab = params["vocab_size"]
    with open(os.path.join(args.slice, "slice.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    with open(os.path.join(args.slice, "consolidated.safetensors"), "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != manifest["sha256"]:
            raise ValueError("staged checkpoint does not match slice.json")
    if args.corpus and not args.tokenizer:
        parser.error("--corpus needs --tokenizer")
    ids = prompt_ids(args, vocab)
    with open(os.path.join(args.out, "ids.json"), "w", encoding="utf-8") as f:
        json.dump(ids, f)

    start = time.time()
    llm = LLM(model=args.slice, tokenizer_mode="mistral", config_format="mistral", load_format="mistral",
              skip_tokenizer_init=True, dtype="bfloat16", enforce_eager=True, compilation_config={"mode": 0},
              enable_prefix_caching=False, kv_cache_dtype=args.kv_cache_dtype,
              max_model_len=max(8192, args.prompt_tokens + args.max_tokens + 16), max_num_seqs=1,
              max_num_batched_tokens=max(8192, args.prompt_tokens + args.max_tokens + 16),
              gpu_memory_utilization=0.5, seed=0)
    load_seconds = time.time() - start
    kinds = llm.apply_model(install_hooks)[0]
    methods = llm.apply_model(quant_methods)[0]
    norm_calls = 0
    if native:
        native.calls = 0  # exclude model load and warmup

    decode = SamplingParams(max_tokens=args.max_tokens, temperature=0.0, logprobs=5, detokenize=False)
    generated = list(llm.generate([TokensPrompt(prompt_token_ids=ids)], decode, use_tqdm=False)[0]
                     .outputs[0].token_ids)
    first = snapshot()
    if args.probe_gdp:
        llm.apply_model(install_gdp_probe)
        PATCHES.append("first GDP prefill boundary hooks")
    if args.probe_sparse:
        llm.apply_model(install_sparse_probe)
        PATCHES.append("sparse V, gate input, routing logits and sigmoid_bias_topk captures after decode")
    prefill = SamplingParams(max_tokens=1, temperature=0.0, detokenize=False, prompt_logprobs=0)
    llm.generate([TokensPrompt(prompt_token_ids=ids + generated[:-1])], prefill, use_tqdm=False)
    second = snapshot()
    third = None
    if args.repeat:
        llm.generate([TokensPrompt(prompt_token_ids=ids + generated[:-1])], prefill, use_tqdm=False)
        third = snapshot()

    report = {
        "slice": args.slice,
        "slice_manifest": manifest,
        "fork_commit": fork_commit(),
        "kv_cache_dtype": args.kv_cache_dtype,
        "patches": PATCHES,
        "blocks": kinds,
        "quant_methods": methods,
        "load_seconds": round(load_seconds, 1),
        "prompt_tokens": len(ids),
        "generated": generated,
        "native_wide_reads": native is not None,
        "native_wide_norm": args.native_wide_norm,
        "native_norm_calls": norm_calls,
        "probe_gdp": args.probe_gdp,
        "probe_sparse": args.probe_sparse,
        "native_gate_checks": native.calls if native else 0,
    }
    if native and not native.calls:
        raise RuntimeError("native wide-read gate never evaluated during capture")
    if args.native_wide_norm and not norm_calls:
        raise RuntimeError("native IR norm never evaluated during capture")
    if args.probe_sparse and any(len(s[key]) != 1 for s in (second, third)
                                 for key in ("routes", "values", "gate_input", "gate_logits")):
        raise RuntimeError("incomplete sparse capture")
    report["comparison"] = check_captures(
        first, second, third, prompt=len(ids), generated=len(generated), layers=len(kinds),
        dim=params["dim"], streams=params["residual"]["wide_residual"]["num_residuals"], vocab=vocab)
    report["finite"] = True
    torch.save({"ids": ids, "generated": generated, "first": first, "second": second, "repeat": third},
               os.path.join(args.out, "captures.pt"))
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in report.items() if k != "quant_methods"}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
