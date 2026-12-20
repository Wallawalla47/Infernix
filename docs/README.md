# Infernix documentation

Start with the [project README](../README.md) to build Infernix, download a published artifact, and
run the CLI or HTTP server.

## User guides

| Document | Purpose |
|---|---|
| [Launcher](launcher.md) | the web interface and model-switching endpoint: downloads, model folders, model configurations, dashboard, chat, usage, updates, connecting coding tools |
| [CLI](cli.md) | text, chat-history, image/video input, output streams, sampling, MTP, and common runtime options |
| [Mistral 5 Nano](mistral5-nano.md) | Mistral's 95B mixture of experts with its experts in RAM: requirements, the three weight sets, drafting, speed, long contexts, images and quality; [every option](cli.md#mistral-5-nano-text-generation) |
| [HTTP serving](serving.md) | OpenAI Responses/Chat Completions, Anthropic Messages, state, streaming, token counting, authentication, and tool calls |
| [Qwen3.8-Flash-Next](qwen3_8-flash-next.md) | requirements, conversion (recipes A and B, the GSQ-RCO IQ3_S GGUF import), recommended flags, the n-gram table in RAM, measured speed and quality of the offloaded-expert model |
| [Qwen4-35B-A3B](qwen4-35b-a3b.md) | Qwen4's 35B MoE resident on one RTX 5090 (in progress): conversion from RadixArk's NVFP4 with the MTP and DFlash2 drafters and the vision tower bundled, running, drafting, what is not supported yet |
| [Qwen3.5-122B-A10B](qwen3_5-122b.md) | Ornith-1.5-122B-NVFP4 and its UNCENSORED export with offloaded experts (in progress): requirements, conversion and verification, running, measured speed |
| [Inkling 2 Mini](inkling2-mini.md) | Thinking Machines' looped model resident on one RTX 5090: requirements, running, what is not supported yet, DSpark, the DFlash2 companion and `--lm-head-draft`, precision routes, KV formats, images, conversion and the token ranking |
| [Muse Glimmer 1.5](muse-glimmer.md) | Meta's dense 30B with vision resident on one RTX 5090: the published artifact or preparing it from the official NVFP4 release, running, the DFlash2 drafter, KV formats, images and video, adapters, reproducible and lossless output |
| [Ngram copy proposals](ngram.md) | optional copy acceleration alongside MTP, DFlash or DFlash2 at any concurrency |
| [Ablation sidecars](ablate.md) | `--ablate`: directional ablation (refusal removal) applied to any model at runtime; the sidecar format, what it cuts, memory and speed |
| [Fitting an ablation sidecar](ablate-fitting.md) | `tools/ablate`: fitting a refusal-ablation sidecar for your own setup and evaluating it; prompt sets, requirements, time, reading the results |
| [Looped Qwen](looped-qwen.md) | `--loop-adapter`, `--loop-passes`, `--loop-cd-omega`, per-request depth (`loop_passes`): the recurrent-depth loop adapters on the Qwen3.8-27B and Qwen4-35B-A3B artifacts at runtime; why looping needs the adapter; what it computes, what is not supported yet, measured perplexity and speed |
| [LoRA adapters](lora.md) | `--lora`: a Hugging Face PEFT adapter applied to the Qwen3.8-27B artifacts at runtime; what it may adapt, how the term is computed, memory |
| [Performance](performance.md) | RTX 5090 measurement coverage, per-model serving results, [engine comparisons](performance/engine-comparison.md), methodology, and publication rules |
| [Quality](quality.md) | output quality of Infernix and other engines against the exact model (KL divergence on WikiText-2): results, statistics, engine settings, and how to repeat the runs |
| [Weight conversion](weight-conversion.md) | official recipes, custom formats and sources, conversion methods, optional components and artifact output |
| [Perplexity](perplexity.md) | fixed-corpus and custom-text causal perplexity, comparison rules, progress, and reports |
| [CLI examples](../examples/cli/) | committed text, multimodal, thinking, long-decode, and long-context inputs |

The executable `--help` output is the exact source for command-line option spelling and defaults.

## Model artifacts

The [project README](../README.md#models) lists every supported model with its Hugging Face
repository and the Qwen3.8-Flash-Next n-gram volumes. [`model-cards/`](../model-cards/) holds the
versioned source of each repository's model card.

## Repository-local guides

- [Benchmarks](../bench/README.md)
- [Tests](../tests/README.md)
- [Tools](../tools/README.md)
- [Capability evaluation](../eval/README.md)

## Maintainer references

The active references under [`maintainer/`](maintainer/) record current architecture, model,
artifact, and maintenance contracts. These files are not additional user workflows or installed
API documentation.

[Engine architecture](maintainer/engine-architecture.md) is the single top-level reference. The
other references own narrower contracts:

| Document | Responsibility |
|---|---|
| [Engine architecture](maintainer/engine-architecture.md) | model/config/weight ownership, loading-to-execution flow, requests, scheduling, transactions and graphs |
| [Build system](maintainer/build-system.md) | CMake targets, explicit source ownership, CUDA compilation boundaries, presets and developer configuration |
| [Artifact container](maintainer/artifact-container.md) | v3 directory, objects, logical bindings, Uses, resources and file framing/sharding |
| [Numeric formats](maintainer/tensor-formats.md) | represented values, codes/scales, conversion arithmetic and numerical interpretation |
| [Storage layouts](maintainer/storage-layouts.md) | packing, plane offsets, padding, encoded sizes and view addressing |
| [Qwen3.5 model](maintainer/qwen3_5-model.md) | Dense/MoE mathematics, instance config, logical parameters, MTP, Vision and state semantics |
| [DFlash and DFlash2](maintainer/dflash.md) | conditioning, masked draft computation, proposal distributions and backend state |
| [DSpine](maintainer/dspine.md) | the standalone DSpine drafter beside a Qwen3.5-family model: its artifact, causal block, code bridge, refinement and state |
| [DSpine2](maintainer/dspine2.md) | Tencent's DSpine2 drafter beside Qwen4-35B-A3B: its artifact and formats, what it reads of the target, its round and its speed against DFlash2 |
| [Constrained decoding](maintainer/constrained-decoding.md) | GBNF/JSON/choice/regex, tool policies, masks, speculative transactions and observations |
| [Tree verification](maintainer/tree-verification.md) | DFlash2 and DFlash per-round draft trees, tree acceptance and its exactness, automatic and per-batch-size tree widths, accepted-path compaction |
| [Resource scheduling and context cache](maintainer/resource-scheduling-and-context-cache.md) | core design for incremental resources, admission, preemption and Replay recovery |
| [Hybrid prefix cache](maintainer/hybrid-prefix-cache-spec.md) | the prefix cache: block tree, sparse state snapshots, tap placement, Host slab tier, eviction and automatic configuration |
| [Paged KV context store](maintainer/paged-kv-cache.md) | typed pools, pages, replicas, address spaces, reservations and consumer views |
| [ReplaySSM GDN](maintainer/replayssm-gdn.md) | raw transition records and faithful commitment of the verified state prefix |
| [Model bring-up playbook](maintainer/model-bring-up-playbook.md) | how to bring up a derivative, new geometry or new family, start real Engine checks early, and prove feature parity across families, numerical correctness and performance. Includes the dated Qwen4-35B inventory and lessons from Inkling 2 |
| [Op development](maintainer/op-development.md) | semantic boundaries, source ownership, numerical qualification and performance evidence |
| [Model-level numerical quality](maintainer/model-quality.md) | rounding noise at model scale, the lossless-route reference, Infernix-versus-NInfer prefill and decode results, Flash-Next NVFP4 against Unsloth UD-Q4_K_XL |
| [Basalt port assessment](maintainer/basalt-port-assessment.md) | which mechanisms of Basalt (a Strata fork for Flash-Next) are adopted, candidates, parked or rejected, and why |
| [NVFP4 quantization-method adoption](maintainer/nvfp4-quantization-methods.md) | evaluated converter-side 4-bit methods, what each demands of the stored representation, and the measured reason none is adopted |
| [Operational logging](maintainer/logging.md) | log ownership, presentation, severity and data policy |
| [Linear benchmark](maintainer/linear-benchmark.md) | pure Linear measurement, metrics and suites |
| [Linear tuning and reports](maintainer/linear-tuning.md) | tuning ranges, priority points, dispatch tradeoffs and final performance report format |
| [Qwen3.8-Flash-Next design](maintainer/qwen3_8-flash-next-design.md) | temporary design proposal (partly implemented; status in §19.1): bit-exact import of NVIDIA's NVFP4 checkpoint with exact W4A4 expert arithmetic, host-resident experts with CPU miss service and a VRAM expert cache, NVMe n-gram table, QSA over every KV profile (262K `int8` first), performance model and milestones; the exact GGUF IQ3_S and official FP8 imports (§16.2.2 arithmetic, §12.5 n-gram rows and RAM residency, §19.3.25 routes, results and rejected alternatives) |
| [Qwen3.5-122B-A10B offload plan](maintainer/qwen3_5-122b-offload-design.md) | temporary implementation plan (in progress; runs end to end, first measurements in §0): Ornith-1.5-122B-NVFP4 on one RTX 5090 with every weight bit-exact except the re-quantized MTP drafter, FP8 projections at static A8 in prefill and BF16 in decode, canonical W4A16 experts/shared expert/head, host-resident experts behind a VRAM cache via a shared offload component, GQA-16 attention over every KV profile, Vision with offload; checkpoint findings, vLLM/SGLang/KTransformers comparison, performance model, targets and phases |
| [GLM-5.3-Flash design](maintainer/glm5_3-flash-design.md) | temporary design proposal (not implemented): the EXL3 3.05 bpw GLM-5.3-Flash builds (MikeRoz's uncensored, turboderp's base) on one RTX 5090 with exact E3A16 experts in VRAM, pinned RAM and expert volumes striped over several NVMe drives; sparse MLA, pooled indexer, KDA and mHC Ops; measured storage topology, performance model and milestones |
| [Inkling 2 Mini design](maintainer/inkling2_mini-design.md) | the design behind the implemented family (parts predate the code: where they differ, the [user guide](inkling2-mini.md), [CLI](cli.md), [serving](serving.md) and the code are current): Thinking Machines' looped `Inkling2LoopForConditionalGeneration` resident on one RTX 5090 with bit-exact NVFP4/MXFP8 experts at their trained four-over-six A4 and MXFP8 activations, losslessly packed BF16 projections, a relative-bias sliding/full attention family, block attention residuals and loop message gates, window KV as StateImage rings, DSpark; vLLM, SGLang and TokenSpeed reviewed, Infernix's measured optimisation lessons applied, performance model, targets and milestones |
| [Mistral 5 Nano design](maintainer/mistral5_nano-design.md) | design and implementation plan (implementation authorized 2026-12-17, text generation and scoring in development, feature status in §16): Mistral's NemoChonk-Nano-95B-A7B-Preview on one RTX 5090 as a new `mistral5` family: one artifact whose weight set is chosen at load (Mistral’s serving set by default, `--weights default` for experimental Q8 and `--weights exact` for stored bytes), MXFP4 experts offloaded behind a VRAM expert cache, Gated DeltaProduct on the GDN kernels, sparse MQA with a per-token FP8 indexer on the QSA machinery, a static three-stream wide residual, latent ReLU² MoE with the shortcut overlap, MTP, a Pixtral tower and the tekken/v15 frontend; reference semantics from Mistral's vLLM fork, a reference run on this machine, performance model, parity table and milestones |
| [Muse Glimmer 1.5 design](maintainer/muse-glimmer-1.5-bring-up.md) | the sources, the model, how the `muse_glimmer` family is built, its limits, and its measured quality and speed |
| [Qwen4-35B-A3B design](maintainer/qwen4_35b_a3b-design.md) | the design behind the implemented resident path of the `qwen4` family (in progress, status per feature in §16; where it differs, the [user guide](qwen4-35b-a3b.md), [CLI](cli.md), [serving](serving.md) and the code are current): RadixArk's NVFP4 `Qwen4MoeForCausalLM` resident on one RTX 5090 with exact A16 expert decode, the Dense8 and bit-exact artifacts, the PLE n-gram table in FP8 or lossless BF16 P12 from RAM or NVMe, hyper-connections, QSA and GDN at hidden 2,048, MTP and the bundled DFlash2 drafter (batched `dflash2-rows` rounds), the request-coupling fast paths; SGLang, vLLM, TokenSpeed, llama.cpp, Basalt and Strata reviewed, performance model, quality plan and milestones |

Model cards contain official artifact facts and source provenance. The
[conversion guide](weight-conversion.md) is the entry point for making an artifact. Exact config
fields, parameter expansion and native supported domains are maintained by the code linked from
these references.
