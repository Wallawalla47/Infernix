# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) in Infernix: design and implementation plan

Started 2026-12-17 following the [model bring-up playbook](model-bring-up-playbook.md).
The owner authorized implementation phase by phase (§17) and adopted O1–O16 (§19).

## Implementation handover · 2026-12-19, Codex

**Start here.** The public Engine runs Nano. Full reference quality, performance
qualification and §16 parity are still open. This snapshot supersedes the
December 18 status below. The dated Built entries give the evidence. A claim
alone records intent. All outstanding Codex claims are available to the next
agent. No Nano job or GPU reservation carries over.

**Working copy.** Use `E:\Infernix\.local\wt-mistral5-design` on
`docs/mistral5-nano-design`. The last code commit at handover is
`ad02f5b4a`. No push or publication. Read the repo's `AGENTS.md` and
`E:\Infernix\.local\nemochonk\codex-gpu-protocol.md` before any build
or GPU use. Coordinate with Dot in
`E:\Infernix\.local\gpu\handoff-to-dot-20261219-0706.txt`. The last
Nano window released at 11:11:18 UTC per `gpu\log.txt`. A release grants
no reservation. Observe all five locks for three continuous minutes,
process and RAM checks, atomic GPU and build locks, bounded steps, cleanup
and logging. This tree is shared. Three pre-existing edits at the old
integration paragraph and the end of the reviews belong to another
session. Leave those edits intact. Commit only your paths and design
hunks locally with the Codex trailer and dated records.

**What works.** The converter and native loader, text generation, scoring,
chain MTP, indexed proposals, screens, GPU and host expert paths, sparse
attention and indexing, GDP recurrence and replay, vision, prefix reuse,
tools, LoRA and ablation have implementations and varying levels of tests.
See §§6, 9, 11–16 for scope. Use the optimized invariant BF16 grids
(`0c8c65f65`), sparse selection (`4286a5be7`), staged experts
(`edb9b733b`), K3 verification overlap (`c1a12b284`, small workspace
test `29dc4b98e`) and new GDP and expert schedules (`5957c4eb7`).
These are already in the branch. The old review's assumption that no
proposal head exists applies only to the earlier artifact.

**Weights and quality.** All three modes load the same file (§§6.3–6.4).
Ordinary generation defaults to `served`, using the checkpoint's scales
for MXFP8 and retaining BF16 on unscaled matrices. Explicit
`--weights default` also quantizes the large GDP and latent projections
and the vocabulary head to Q8 at startup. The routed experts remain
MXFP4. The extra Q8 conversion failed the matched eight-window check
(mean KL .087811, upper .245680 vs .00136). Keep it experimental.
`--weights exact` keeps stored BF16. Do not assume exact arithmetic
from the weight choice. On blocked FP8 KV the eight-window quality
probe missed the .171547 upper KL budget with both ordinary arithmetic
(.194019) and `--fast-path bf16-prompt-mma` (.199650). Keep MMA
opt-in. The R1 slice comparisons in §14.4 include successful winner
checks but intermediate stream errors still exceed bounds. No
full-depth release-quality equivalence has been established.

**Local inputs.** PowerShell from this worktree, inside a protocol
window for commands that touch the GPU or build. Use fresh output
names and keep the saved comparisons.

```powershell
$base = 'E:\Infernix\.local\nemochonk\codex-score-1218'
$study = "$base\basalt-019"
$ids = "$study\baseline-k0-1"
$model = "$base\nano-screens-2.infernix"
$full = 'E:\Infernix\.local\nemochonk\out\mistral5-nano-full-20261218.infernix'
$py = 'E:\Infernix\.local\venv311-cuda\Scripts\python.exe'
$tests = '.\build-windows\tests\Release'
$bench = '.\build-windows\bench\Release\infernix_bench.exe'
```

Use `$model` for the screened K3 trials. `$full` is the earlier
artifact without those screens. The source checkpoint is
`E:\Infernix-Models\sources\NemoChonk-Nano-95B-A7B-Preview`.
The reference fork is under `E:\Infernix\.local\nemochonk\fork-src`.
Use §14.4 for the exact reference variants and judgments, and §16.9
for Basalt commit `6e8f36f1d369f005c683841d57bb78e7a9bbfe27`,
its source review, actual runs, Nsight captures and comparison caveats.
There is no need to download it again. The JSON and SQLite captures
are in `$study`, including `infernix-k3-pp*-combined-*.json` and
`trace-infernix-k3-pp16384-combined-mma-1.sqlite`.

**Next work, in order.**

1. Closed 2026-12-19 (Claude, §11): the final graph test and the served
   wide K0/K1 checks passed on the handed-over build. Keep the 4K
   regression visible. The combined results and unresolved attribution
   are in §11.
2. Continue the Basalt-inspired speed work. Run the real-weight P12
   sweep (§9.9), then the disabled L2 trial (§16.9). Compare the
   screened K3 implicit 128 chunk with explicit 4096 (§11), including
   the smaller-cache cost, short-prompt wall time and pressure fallback.
   Profile K0 and K1 separately. Compare 32768/65536 vs 131072 proposal
   rows (§9.12) with identical target verification. Only the trial plan
   exists for narrower screens. Complete draft format, depth, sampled
   distribution and acceptance trials (§§9.12, 12). Remove unused
   temporary switches after the controls, including the draft frame cap.
3. Resolve the numerical gaps in §14.4 on the original masks, inputs
   and pinned reference. Finish the 64-window quality and noise-twin
   runs, independent G1, retrieval and long-context checks. Use fresh
   outputs. Keep lossless, reference, reproducible and opt-in results
   separate. Check §13's new KV formats (`87d9de1ba`) with their own
   rollback and packed-BF16 failure tests.
4. Finish §16 parity. Per-unit preemption and protected Replay,
   coordinated RAM pressure, tree drafting, full vision and tool
   checks, launcher packaging, ablation fitting and the remaining
   release rows still need work. The pressure and tree plans are
   not implemented by this handover. Reconcile each Pending row
   against the nearby dated evidence before repeating work. Keep
   commits local.

**Historical integration status, 2026-12-18**

- **Phase 0 complete.** Checkpoint revision `9cd610c3` is local. The patched reference ran a two-block slice
  (§14.4). The coupling review chose a new Program on the shared expert runtime (§5.1).
- **Components in progress.** The real text, MTP and vision conversion passed independent verification (§6.2).
  The configuration readers, frontend and expert kernels have component-level coverage (§§9.8, 15, 16).
  Both load-time encoders passed their GPU checks (§6.3). The public Engine
  now loads all three weight sets. Plain text generation and teacher-forced
  scoring have real-artifact tests (§5.1), including shared KV capacity
  (§13) and constrained chat on loopback (§15). These are integration
  checks. The R1-SB pairing and release gates remain open.
  The artifact still lacks the proposal head and screens. The precision and schedule choices await the probes
  and in-graph measurements (§§9.0, 10).
- **Next integration check.** [M1](#17-milestones-and-schedule) compares plain decode and scoring through the public
  Engine with R1-SB on identical inputs and weights. The reference spike alone establishes no Engine result.
  See [§16](#16-feature-parity-table-playbook-24-from-the-whole-engine) for parity and [§19](#19-owner-decisions)
  for open decisions O17–O19. Reviews and their dispositions are in §§20, 23–25.

**Checkpoint and evidence**

- **Scope.** `mistralai/NemoChonk-Nano-95B-A7B-Preview`, released 2026-12-17, as Mistral's consolidated
  checkpoint (`params.json`, `consolidated-0000N-of-00004.safetensors`, `tekken.json`).
- **Tags.**
  - [P]: primary source read (checkpoint headers, `params.json`, `tekken.json`, the reference code).
  - [M]: measured here (range reads of the checkpoint, Infernix code).
  - [E]: estimate from §8.
  - [U]: unconfirmed.
- **Reference.** Mistral's vLLM fork `mistral/Mistral5-NemoChonk-Preview`. The class that reads this checkpoint is
  `vllm/models/mistral/mistral_large5/nvidia/*` ("ML5"). The HF-format sibling `vllm/models/nemotron_shortcut/` is
  used only as a cross-check and is marked "(sibling)" wherever cited.
- **Working notes.** `.local/nemochonk/` holds the header census and scripts (`feasibility-2026-12-17.md`). Its
  numbers are copied here (§9.3 of the playbook).

---

## 0. Requirements (the acceptance contract)

| # | Requirement | Source | Where it is met |
|---|---|---|---|
| R1 | Feature-complete: every applicable feature of the whole engine, each with its check. A row leaves scope only by the owner's word | owner rule 2026-12-10; playbook §2.4 | §16 parity table |
| R2 | Optimised from the first version: tensor cores where the arithmetic allows, ≥ 2 CTAs/SM where intended, ≤ 101,376 B shared memory a CTA, no spills, PDL, whole-wave grids, op benches against targets | owner rule 2026-10-21; playbook §5 | §9 (every Op names its tile plan, nearest optimised kernel and target) |
| R3 | Reuse as much as possible, including the kernel architecture and design strategies of the existing optimised kernels for every new kernel | owner 2026-12-17 | §5 (Program and family), §9 (each new Op is built on a named existing kernel's structure) |
| R4 | Dense layers 8-bit by default, with a 16-bit option | owner 2026-12-17 | D3, D4, D5, §6; the meaning of "8-bit" (weights or arithmetic) is O4 |
| R5 | Preserve VRAM and RAM: in 8-bit mode the weights are held as 8-bit, never as 16-bit plus a copy | owner 2026-12-17 | D3, §6.3, §7 |
| R6 | Artifact form is my choice: one artifact quantised to 8-bit at load (fast, accurate, disclosed at load, with a documented bit-exact load) or two artifacts as on Flash-Next | owner 2026-12-17 | D3 (one artifact), §6, rejected alternative in §21 |
| R7 | Everything runs on this machine (RTX 5090, i9-13900K, 96 GB DDR5-5800, PCIe link 27.6 GB/s); no rented GPU | owner 2026-12-17 | D12 (reference), §14 |
| R8 | The advisor reviews the full design | owner 2026-12-17 | §20 records the review |
| R9 | The standing contracts: the reproducible route deterministic and request-invariant; the lossless route correctly rounded with fixed bits; fast paths qualified under [model quality §6](model-quality.md#6-numerical-acceptance-policy-and-fast-paths) and registered only where measured faster | AGENTS.md | §14 |
| R10 | Maximum single-GPU performance: the fastest implementation on one RTX 5090 at the reference model's quality | AGENTS.md product goal | §2, §8 |
| R11 | The MTP drafter is stored as small as drafting quality allows. It starts with Q8 dense layers and Q2 experts; trials of the formats on acceptance and end-to-end speed choose the uploaded forms, before the artifact is finalised for Hugging Face | owner 2026-12-17 | §6.1, §9.12, §17 |

---

## 1. Decisions at a glance

Provisional entries say "provisional" and name the evidence that settles them (playbook §3.3). Owner-level choices
are collected in §19.

| # | Decision | Why (short) | Alternatives rejected (§21) |
|---|---|---|---|
| D1 | **A new model family, `mistral5`.** It stores the reference's architecture name `MistralLarge5ForCausalLM` (text model type `mistral_large5`), with the vision tower `pixtral` and the drafter `MistralLarge5MTP`. The names are fixed before any artifact is written (owner decision O1) | New mathematics in every block (GDP, per-token sparse MQA, static wide residual, latent ReLU² MoE), a new config format and a new frontend. The reference resolves this checkpoint to `MistralLarge5ForCausalLM` (`vllm/transformers_utils/configs/mistral.py`, `adapt_config_dict`) [P] | a mode of the `qwen4` family (other mathematics, config and frontend) |
| D2 | **A new `mistral5` Program on the shared offload component (option (c)), decided by the Phase 0 coupling review on 2026-12-17 under O2's rule** (§5.1). It is built on Inkling 2's Program structure and drives the shared residency engine (`src/runtime/expert_offload/`) as the 122B's `qwen3_5` Program does (`qwen3_5/program/offload.{h,cpp}`, 625 lines of offload integration). The review found no seam between Qwen4's Forward and its Program: the Program owns the concrete Forward and handles GDN, QSA and hyper-connection state geometry throughout, so sharing it (a) would spread family hooks through it. The D10 reorder lives in the new Forward alone, on ops that already split issue from wait | (a) reuses lanes, rounds, prefill walk, offloaded-expert residency, graphs, pause/Replay, MTP chains and rows, n-gram trees, dynamic ablation and the vision window, which this model needs point for point. (b) duplicates ~15-20K of `src/models/qwen4/program`'s 25K lines. (c) costs ~10-14K new lines on Inkling 2's 9K-line Program structure plus the offload integration [E]. The playbook prefers a mode in an existing Program to a duplicate (§4.2) | (b); a family base class (AGENTS.md) |
| D3 | **One artifact; the weights' precision chosen at load** (R4-R6). The artifact keeps the checkpoint's bytes: BF16 dense weights, their 1×32 power-of-two scales as exact BF16 words (each Use's `weight_scale`), MXFP4 experts unchanged, BF16 head, embedding and vision. `--weights default\|served\|exact` (name: O2b) selects one of three weight sets (§6.1). `default` is Infernix's 8-bit set (D4). `served` is what Mistral's reference serves: MXFP8 for the 1.23B checkpoint-scaled trunk parameters, BF16 for the rest. `exact` is every weight as stored. The 8-bit conversion runs on the GPU at load and frees the BF16 copies before any KV or expert frame is sized, so steady-state VRAM and RAM equal a stored 8-bit artifact's. The load log discloses the conversion at Info level (§6.4). `--lossless` always binds `exact` (§6.3) | The 8-bit bytes are an exact function of stored data: 1.23B trunk parameters take the checkpoint's own scales, and 2.10B plus the 0.81B head take the canonical `grouped_absmax` encoder. Deferring them to load loses nothing. One 63 GB download serves every precision. The cost is < 1 s of a ~30 s start [E], plus ~4 GB of disk over a stored Dense8. Infernix already converts at load (`--q8-weights` on Inkling 2, the Qwen4 parent Q8 copies) | two artifacts, Dense8 and bit-exact (§21: double the conversion, certification and publication; 16-bit becomes a second 63 GB download) |
| D4 | **The `default` weight set.** (a) The 1.23B trunk parameters the checkpoint scales become `fp8_e4m3fn_g32_e8m0` (MXFP8) with the checkpoint's scales: attention q/k/v/o, indexer `wq_b`, shared experts, dense FFNs. These are exactly the bytes the reference serves. The MTP block's matrices are not part of any weight set: they are stored in their drafting forms (§6.1, D11). (b) The BF16-only matrices become `q8_g32_fp16`: GDP q/k/v/z/o, latent down/up and the head. (c) These stay BF16: the router, GDP β/decay rows, indexer `wk` and `weights_proj`, norms, conv taps, `A_log`/`dt_bias`, the embedding (host-resident) and the vision tower. Provisional: the probe (§9.0) re-checks Q8 against MXFP8 for (a). Part (b) gets its own KLD row, because the reference keeps those tensors BF16 and `fp8_scales.py` says earlier conversions had scaled the GDP mixers. If (b) fails its gate, `served` is the fallback default | (a) reproduces the reference's own quantization of these weights (§3.3: the stored scales equal 2^⌈log₂(amax/448)⌉ in every sampled block). (b) Flash-Next chose Q8 G32 over E4M3 for its BF16 tensors because an int8 code with an FP16 scale per 32 is far finer, and the Q8 kernels are the most complete. (c) follows Flash-Next's Dense8 and the reference | E4M3 for every tensor; BF16 GDP by default (+2.1 GB read a token) |
| D5 | **Activation arithmetic per route class; provisional, decided by the probe (§9.0) and the owner (O4).** "Run the dense layers at 8 bits" (owner, 2026-12-17) has two readings. One is 8-bit weights with 16-bit activations (W8A16). The other is 8-bit arithmetic (W8A8), which is how the reference serves the scaled tensors, and how the card says the model was trained ("MXFP8 precision"). The probe measures both on every route class, decode included. L24 (8-bit dense decode lost 15-27 %) was measured on models not trained at A8. Provisional until then: decode and verify at A16; prompts take the faster of the 16-bit-class routes (`q8-dual-int8`, BF16 tensor cores on exactly widened codes) and the checkpoint's own MXFP8 A8 (with MXFP4×MXFP8 experts). The opt-ins: `--a16-activations` gives 16 bits wherever the default would quantize; `--a8-activations` the 8-bit routes; `--expert-a4-activations` W4A4 experts on MXFP4 activations (prompt calls only) | The owner's rule so far: 8-bit activations only where appreciably faster. The reference's arithmetic is a quality anchor, not a default by itself | a fixed default before measurement (bin B of the 35B record) |
| D6 | **MXFP4 experts as a new bank kind on the offloaded-MoE runtime.** It covers the format `mxfp4_e2m1_g32_e8m0`, the record layout `mxfp4_expert_rg16_v1` (3,342,336 B = 816 × 4 KiB an expert), the narrow, wide and CPU kernels, and the router's sigmoid-plus-bias score mode at 512/top-10. The record is bound unchanged in cache frames, RAM tier and SSD tier | `runtime/expert_offload` is record-size generic (`record_bytes`, `record_stride`). The block-FP8 bank is the precedent for a new bank kind. Transcoding to NVFP4 is not exact (§3.3) | an NVFP4 transcode; fully resident ~1.9-bit experts |
| D7 | **GDP on the Gated DeltaNet kernels**, templated on key dim 128, value dim 64 and three steps a token (decay on step 1, query read after step 3) | The reference itself runs GDP as GDN over a 3× interleaved step sequence (`gdp.py:122-147`) [P] | a new linear-attention family of kernels |
| D8 | **Sparse MQA and a per-token indexer on the QSA machinery**: ratio 1, weighted heads, LayerNorm keys, FP8 keys, NoPE, one KV head (group 16), top-2,048 over up to 1,048,576 keys | QSA's screen, exact radix select, staged attention and eight KV loaders carry over. The changes are concrete and listed in §9.5-9.6 | a gather into a BF16 scratch (an extra pass) |
| D9 | **Static wide residual** as one fused boundary kernel per block (write of block L + both reads of block L+1 + their RMSNorms) on the structure of `hc_prefill_norm_kernel` | No GEMM in a static mixer. The fusion boundary is the HC combine-into-next-norm precedent (`d25dba3a9`) | the dynamic HC kernels (fixed at four streams and dynamic projections) |
| D10 | **Shortcut-MoE overlap.** The routed branch (router, top-10, latent down-projection, expert dispatch and miss service) is issued from the block input before the mixer, on the expert stream. The fetches and the CPU misses of layer L overlap layer L's mixer | Routing reads the block input, never the mixer output (`model.py:447-685`) [P]. Flash-Next has to wait for the mixer before it can route | serial routing after the mixer |
| D11 | **Speculation.** The bundled MTP (one block, trained for 3 steps) drafts from re-quantized forms stored in the artifact, as small as drafting quality allows. It starts with Q8 projections and `q2_g64` experts (0.99 GB against 1.87 GB as published, VRAM-resident), and the uploaded forms are chosen by a pre-upload format trial on acceptance and end-to-end speed (§9.12). Drafts also use the stored Q4 proposal head (`--lm-head-draft`) and the stored 2-bit head screens (§6.1). Also calibrated lengths, `mtp-rows`, n-gram copies and trees, and `--spec auto` = MTP. No DFlash2, DSpark or DSpine drafter exists for this model (searched 2026-12-17); one released later loads separately through `--draft-model` (O10) | Bundled in the checkpoint; L21; the owner's rule that drafters run as low-bit as is fastest end to end | – |
| D12 | **Reference on this machine** (R7), verified by the spike (§14.4). R1: in WSL Ubuntu, the fork's own engine runs checkpoints cut down from the real one on the RTX 5090, with two runtime patches that route SM120 down paths the fork already has. Forward hooks copy each block's output. R2 (vendored functions on Windows PyTorch) is no longer needed except as a fallback. R1 checks `--reference --weights served --reference-experts bf16` block by block on matched slices. Once that holds, corpus-scale reference logits come from Infernix's exact routes (`--reference --weights served`, and `--lossless`, which shares every kernel except the codec and activation steps), as on the 35B. What R1 does and does not cover is listed in §14.4 | No Transformers model and no GGUF exist. The reference engine needs compute capability 9 or 10 for sparse MQA (`sparse_mqa.py:226-228`) and cannot run on SM120 [P]. Driving the fork's own layer classes keeps block order, ports and name mapping out of my hands; a function-level driver would not | a reference rewritten from my reading (not independent); a rented GPU (R7) |
| D13 | **Frontend**: tekken v15 through a rank-based mode of the BPE encoder (joined-byte ranks with `token_bytes` authoritative, §15, plus a hand-coded tekken pre-tokenizer pipeline), and a native port of mistral-common's v15 instruct encoder with goldens against mistral-common. The Mistral output parser covers `[THINK]` and `[TOOL_CALLS]name[ARGS]{json}`. `reasoning_effort` low/high/max goes through `[MODEL_SETTINGS]` | The fork does not vendor the encoder. mistral-common ≥ 2.0.0rc1 is the authority [P] | rendering a Jinja approximation |
| D14 | **Vision**: a Pixtral tower on existing Ops: packed dense attention instantiated at head dim 128, a table-driven 2-D RoPE, RMSNorm, SwiGLU, the 2×2 merger and a GELU-tanh adapter. Offloaded by default (`--vision-offload auto`), with the encode window lent by the expert cache as on Flash-Next | 1.67B BF16 parameters [M]; the reuse path is in §9.10 | a new attention kernel |
| D15 | **KV.** Eight existing D256 profiles and the ninth `fp8-blocked` profile required by SQ3/O14. One Program KV store with independent trunk and MTP frontiers, `--kv-capacity` and 1,048,576-token native context. INT8 is provisional pending O5 | §13 gives the per-format payloads including the separate FP8 index keys. GDP and convolution state are charged per sequence | – |
| D16 | **Numerics** follow the reference's boundaries: BF16 residual streams (Nano: `residual_in_fp32` false [P]), FP32 router logits and head logits, FP32 GDP gates and state, one rounding per reference op on the exact routes (the native PyTorch definition, recorded per op: SQ5), and deterministic top-k ties (lower id) where the reference is nondeterministic | §14.1 | FP32 streams (Flash-Next measured them worse; the reference keeps BF16) |
| D17 | **Quality**: KLD and ΔNLL of every route and weight set against `--lossless` (stored weights). `--reference --weights served` is reported beside it: MXFP8 weights and activations on the scaled tensors, MXFP4×MXFP8 experts and `fp8-blocked` KV. O7 puts `--lossless` first regardless of the unresolved training question (SQ1). No comparator engine ran this model on SM120 on 2026-12-17; superseded 2026-12-18 by §24.1 (NInfer-all publishes 5090 rows, Basalt's draft PR and a Strata fork report runs, llama.cpp merged Nano verified on Metal). Comparator use and its owner questions: §24.3, O17-O19 | §14.4 | – |

---

## 2. Baselines, battery and predictions

- **Built (2026-12-18, Codex)** — `dd5ee0804` and `f8f27772f`. Public benchmark
  `bench/inference/{infernix_bench.cpp,infernix_bench_support.*}`,
  `bench/README.md`, `src/product/weights_options.h`,
  `tests/test_infernix_bench_support.cpp`. Select `--weight-set`
  independently of the existing artifact flag, report the resolved set
  in table, CSV and JSON (v32), and the actual eager and expert-state
  settings. HTTP cases in `tools/bench/ttft/{cases.py,profiles.py,README.md}`,
  `tools/bench/run_serve_ttft_campaign.py` and
  `tools/infernix_serve/openai_chat.py`.
  Matched public Engine and HTTP
  benchmarks. Add the weight-set selector, attest the resolved execution
  route, then collect plain baselines before comparing drafting. Keep
  cold and warm TTFT apart and retain raw times, per-repetition prefill
  and output decode rates, draft acceptance and cache statistics. Use the
  same input IDs, GPU, context, seed, sampling and warmup for each pair.
  Compare medians, tails and worst cases, plus §14.4 quality. No performance
  gate can replace a failed quality gate.
  - Windows Python 3.11.15, `python.exe -m py_compile tools/infernix_serve/openai_chat.py tools/bench/ttft/cases.py tools/bench/ttft/profiles.py tools/bench/run_serve_ttft_campaign.py`.
    `python.exe -B -` with `CASES[name].run(ctx, Corpus())` using a
    collecting context. Three identical requests per case (cold,
    warm-1, warm-2), max output 32, low effort, no disabling switch.
    Existing chat default still disables thinking. Both Nano workloads
    excluded from the Qwen full campaign. Converted all 3,000 integers
    of `tools/mistral5/reference/r1_prompt_ids.json` to
    `$base\r1-bench.ids` (§5.1 path) with
    `' '.join(map(str, json.loads(path.read_text())))`.
  - Direct staging test `_stage_weights(path, direct=True)`
    detected both files and 62,353,986,816 bytes. The Windows and Nano
    campaigns use the original path to avoid a second 62 GB RAM copy.
    On Windows RTX 5090, MSVC Release CUDA 13.4.92, shared protocol,
    §5.1 environment, build command in §16.9:
    ```powershell
    .\build-windows\tests\Release\infernix_bench_support_test.exe
    .\build-windows\bench\Release\infernix_bench.exe --weights $env:INFERNIX_TEST_MISTRAL5_FULL --corpus "$base\r1-bench.ids" --weight-set default --kv-dtype int8 --spec off --max-ctx 256 -pg 128,32 -r 3 --warmup 1 -o json --output-file "$base\initial.json"
    $env:PYTHONUTF8='1'
    E:\Infernix\.local\venv311-cuda\Scripts\python.exe -B tools/bench/run_serve_ttft_campaign.py --campaign mistral5 --samples 1 --serve build-windows/apps/Release/infernix-serve.exe --artifact $env:INFERNIX_TEST_MISTRAL5_FULL --output-dir "$base\ttft-plain-1" --startup-timeout-seconds 85 --request-timeout-seconds 165 --case-timeout-seconds 510
    ```
    Support test passed (unknown set refused). Bench passed. Default
    eager C1, INT8, seed 1, greedy, no drafts, 8,210 frames.
    `Get-Content "$base\initial.json" -Raw | ConvertFrom-Json` confirmed
    config. Initial inspection also queried a nonexistent results property.
    Read `tests[0].reps` with Python 3.11 `json.load` and divided 128 and
    32 by the corresponding phase times. Prefill 177.73 / 203.71 / 223.59
    tokens/s, decode 65.54 / 95.71 / 110.99. Arithmetic means 201.68 and
    90.75. Do not treat this rising series as steady state.
  - Both HTTP cases first failed on startup after warmup with bad
    optional access. Request logging reads resolved host and snapshot
    capacities even when disabled. Set both to zero (§12). Reran the
    same command with `ttft-plain-2`. Both constructed, six successes.
    Parsed `raw/nano-text/<case>/sample-001.json` with Python 3.11
    `json.load`, reading usage and ttft_ns. C1, INT8, greedy, no prefix
    reuse, budget 5, one fresh server per case. First client request
    **after** Serve warmup, then warm-1 and warm-2: 31 prompt tokens
    and nine outputs 424.42 / 357.64 / 311.05 ms. 7,675 prompt tokens
    and 20 outputs 23,052.29 / 15,807.57 / 15,709.31 ms. TTFT counts
    the first reasoning delta. One triplet per shape, no percentile
    or optimization claim. Full B1–B6 battery and quality pending.
    Scoped and staged whitespace and design checks passed.

On 2026-12-17 no engine ran this model on an RTX 5090 or any SM120 GPU (§4.1). §24.1 (2026-12-18) supersedes that:
NInfer-all publishes single-request 5090 rows, entered below as reported and not reproduced. The baselines are the
Infernix configurations nearest in workload, measured on this machine, plus the floors of §8. Each row's workload and metric are fixed now.
A row predicted to fail stays in the table.

**Baselines.**

| Configuration | Measurement | Value |
|---|---|---|
| Qwen3.8-Flash-Next NVFP4 Dense8: 512/top-10 experts offloaded to RAM, ~6B active, the nearest workload | [Flash-Next guide](../qwen3_8-flash-next.md), RTX 5090 [M] | tg512 plain 110-146 tok/s; MTP/DFlash2 drafted ~250-290 tok/s; pp4096 ~2.2-3.3K tok/s; long prompts 4.3-10.9K tok/s |
| Qwen4-35B-A3B FP8, experts offloaded | README [M] | ~250 tok/s drafted, sampled real text, one lane |
| The reference engine (vLLM fork) | – | stock sparse MQA refuses SM120 [P]. The patched slice (§14.4) establishes feasibility only |
| NInfer-all, Nano on an RTX 5090 with experts in RAM (added 2026-12-18) | its published single-request rows (§24.1), **reported, not reproduced**; BF16 dense arithmetic and an E4M3-rounded cache stored in BF16, unlike this design's default | 105.1→119.5 tok/s with two drafts and 3.60K pp after 4,096 prompt tokens; 103.0→108.8 tok/s and 8.27K pp after 64,000 (128 generated tokens, 65,536 context); 107.7→141.3 at 64K over 256 generated tokens |

**Battery.** All rows run the `default`, `served` and `exact` weight sets, INT8 KV unless named, and one lane
unless named.

| Row | Workload and metric | Prediction [E] | Basis |
|---|---|---|---|
| B1 | tg512 plain decode after a short prompt | 125-165 tok/s (`default`); 95-130 (`served`); 85-115 (`exact`) | per-token bytes 5.4 GB against Flash-Next Dense8's ~6.4 GB, at Flash-Next's miss behaviour (§8.2) |
| B2 | Recommended drafted decode (MTP, `--draft-tokens auto`), served corpus at C = 1 | 220-320 tok/s | Flash-Next's drafted/plain ratio 1.8-2.2 applied to B1. Since 2026-12-18 a stretch projection, not the expected offload result: the nearest reported 5090 rows run 109-141 tok/s with two drafts (§24.2 item 2). Matched greedy 128/256-token rows at draft depths 0-3 come first; depth defaults follow accepted tokens per round, expert union, cache misses and ms per emitted token at C = 1 and C = 8 |
| B3 | pp4096 and pp16384 (`--prefill-chunk 16384`) | ~3-4.5K and ~9-13K tok/s | link-bound expert streaming (§8.3) |
| B4 | Decode after 128K / 512K / 1M prompts | ~0.95 / ~0.85 / ~0.75 × B1 | the indexer scan grows linearly with context (1.1 GB a token at 1M) |
| B5 | Largest context at C = 1 and capacity at C = 8 | 1,048,576 native at C = 1 with INT8 KV (6.29 GiB of row payload including MTP, before page overhead) | §13 |
| B6 | Startup to READY, cold and warm page cache | 30-45 s cold, of which the load-time 8-bit codec is < 1 s | Flash-Next Dense8 starts in ~30-34 s (engine architecture §2.5) |

---

## 3. Model facts

### 3.1 Configuration [P: `params.json`, safetensors headers, ML5 code]

| Item | Value |
|---|---|
| Size | 95.2B total, 6.7B active (card); 63,283,851,710 bytes in 60,861 tensors [M] |
| Hidden size, vocabulary | 3,072; 262,144 (261,144 ranks + 1,000 specials); untied embedding and head |
| Sublayer pattern | 72 symbols `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`. A mixer (`M` GDP, `*` sparse MQA) starts a block; an `E` fuses into the preceding mixer's block. Tensor keys `layers.N` are pattern positions, not block numbers (`layer_pattern.py:44-52`) |
| Blocks | **40.** 32 GDP blocks: 20 with MoE, 4 with a dense FFN (pattern positions 0, 2, 68, 70), 8 alone. 8 sparse-MQA blocks, all with MoE (positions 5, 12, 21, 30, 39, 48, 57, 64). 28 MoE blocks in all |
| GDP (Gated DeltaProduct) | - 24 heads, key 128, value 64, three Householder updates a token, conv width 4<br>- `wq` [3072], `wk` [9216] and `wv` [4608] rows head-major (`h·384 + j·128 + d`; `h·192 + j·64 + d`), `w_beta` [72] (`h·3 + j`), `w_decay` [24], `wo_gate` [1536], `wo` [3072, 1536]<br>- separate q/k/v conv taps forming one depthwise conv over [q \| k \| v] (16,896 channels), SiLU<br>- `A_log`, `dt_bias` [24]; `o_norm` [1536] grouped per 64 |
| Sparse MQA | - 16 query heads, 1 KV head, head 256; NoPE; no q/k norm, sink, bias or gate<br>- scale 256^-1/2; `wq` [4096], `wk`/`wv` [256], `wo` [3072, 4096] |
| Indexer (per sparse-MQA block, own key cache) | - query: LayerNorm(+bias, eps 1e-6) of the normed input, then `wq_b` [512 = 4 × 128]<br>- key: `wk` [128] of the normed input, then LayerNorm(+bias, eps 1e-6)<br>- `weights_proj` [4]<br>- score = Σ_h w_h · ReLU(q_h · k) · 128^-1/2 · 4^-1/2 with FP8 q and k (§3.4 SQ2)<br>- top-2,048 over positions 0..t, own token included |
| Wide residual | - 3 BF16 streams, each initialised to the embedding<br>- read: x = RMSNorm(Σ_s σ(r_s) X_s)<br>- write: X_s ← γ_s X_s + 2σ(w_s) U, with γ_s = 1 − 0.1 σ(−ρ_s)<br>- final readout: RMSNorm(Σ_s σ(r̂_s) X_s) |
| MoE (28 blocks) | - router [512, 3072] FP32 logits<br>- selection top-10 of σ(l) + b (bias F32 [512], score space)<br>- weights σ(l) / Σσ(l) × 3.16 (no ε)<br>- **routed branch reads the block input** (`shortcut_moe_reader`, `shortcut_moe_pre_norm`): down-projection 3072 → 768 once a token, experts `w1` [4096, 768] → clamped ReLU² → `w2` [768, 4096] in latent space, weighted sum, RMSNorm(768), up-projection 768 → 3072<br>- shared expert 3072 → 4096 → 3072 reads after the mixer's write (`ffn_norm`)<br>- routed and shared outputs summed before one write |
| Activation | Clamped ReLU²: relu(16·tanh(x/16))² (clamp, then ReLU, then square); experts, shared experts and dense FFNs (3072 → 12288 → 3072). Two rounding points (SQ5, §9.8): the routed experts round the clamp to BF16 before squaring (`moe.py:195-199`); the shared experts and dense FFNs square in FP32 and round once (`mlp.py:33-39`); they differ on 448 of the 65,536 BF16 inputs |
| MTP | - one block reused for 3 draft steps<br>- e = RMSNorm_e(embed(token)), h = RMSNorm_h(final normed hidden); x = `mtp_linear`([e ; h]) [3072, 6144]<br>- the block: plain residual; sparse MQA with its own indexer; shortcut MoE with its own 512 MXFP4 experts; `mtp_norm`<br>- shared embedding and FP32 head |
| Vision | - Pixtral tower: 30 layers × 2,048, 16 heads of 128, SwiGLU 6,144, RMSNorm 1e-5<br>- 2-D RoPE on interleaved pairs (rows on even frequencies, columns on odd), patch 14, ≤ 1,540 px<br>- `pre_mm_projector_norm`; 2×2 merger 8,192 → 2,048 (channel-major); adapter 2,048 → 3,072 → 3,072 with GELU-tanh<br>- prompt: per merged row `ncols × [IMG]` then `[IMG_BREAK]`, the last replaced by `[IMG_END]` |
| Norm epsilons | RMSNorm 1e-5 everywhere; indexer LayerNorms 1e-6; GDP q/k L2 norm 1e-6 |
| Context | 1,048,576 (`max_position_embeddings`); NoPE, so no RoPE scaling |
| Parameters [M] | routed experts 90.19B + MTP experts 3.22B (stored as 45.10G and 1.61G packed MXFP4 bytes, two codes a byte; an earlier draft listed the byte counts as parameters); GDP projections 1.97B; vision 1.67B; embedding 0.81B; head 0.81B; shared experts 0.71B; dense FFNs 0.30B; sparse-MQA projections 0.21B; latent projections 0.13B; MTP dense 0.08B; router 0.04B; indexer 0.02B |
| Stored formats [M] | - **Experts:** MXFP4, U8 codes [rows, K/2] with the even element in the low nibble, and UE8M0 scales [rows, K/32].<br>- **Dense:** genuine BF16. Only 6 % of w/scale values lie on the E4M3 grid, so they are not FP8 values stored as BF16.<br>- **Scaled tensors:** 1.23B trunk parameters carry an F32 power-of-two `qscale_weight` per 1×32 block. These are the reference's MXFP8 weight multipliers, with max \|w/s\| = 448 exactly.<br>- **Unscaled:** 2.10B GDP and latent projection parameters plus ~0.06B small parameters have no scale. The reference serves these projections in BF16 (`fp8_scales.py`) |
| Tokenizer | tekken v15, its own split regex, 1,000 specials (`[INST]` 3, `[/INST]` 4, `[AVAILABLE_TOOLS]` 5, `[TOOL_RESULTS]` 7, `[TOOL_CALLS]` 9, `[IMG]` 10, `[IMG_BREAK]` 12, `[IMG_END]` 13, `[SYSTEM_PROMPT]` 17, `[ARGS]` 32, `[CALL_ID]` 33, `[THINK]` 34, `[/THINK]` 35, `[MODEL_SETTINGS]` 36); `reasoning_effort` ∈ {low, high, max}, default high; end of turn `</s>` |
| Sampling (card) | temperature 1.0, top_p 1.0, min_p 0.005 |
| Licence | Mistral 5 Ecosystem Open-Weight License, MIT-style with attribution; a separate licence is needed only for MaaS providers or above $1B revenue |

### 3.2 Diff against the nearest supported family (Qwen4, Flash-Next's offloaded configuration)

| Component | Flash-Next | This model | Kind of work |
|---|---|---|---|
| Linear attention | GDN 16 qk / 48 v heads, 128/128, one update a token | GDP 24/24 heads, 128/64, three updates a token | new mathematics on existing kernels (template + phases) |
| Sparse attention | QSA 24Q/2KV, RoPE, block-pooled indexer (ratio 4), unweighted heads, RMSNorm keys | 16Q/1KV, NoPE, per-token indexer, weighted heads, LayerNorm(+bias) keys, FP8 keys | new mathematics on existing kernels |
| Residual | dynamic HC, 4 streams, rank 320 | static 3 streams | new, small |
| MoE | 512/top-10, softmax, SwiGLU 2560/640 NVFP4 experts, gated shared expert | 512/top-10, sigmoid + bias × 3.16, latent 768, ReLU² 768/4096 MXFP4 experts, ungated shared expert | new format and expert kernels; route mode |
| Block order | mixer, then MoE on the mixer output | routed branch on the block input (shortcut), shared after the mixer | new overlap opportunity (D10) |
| Dense FFN | none | 4 blocks with a 12,288-wide ReLU² FFN | new Op on existing epilogues |
| PLE n-gram table | yes | none | inapplicable |
| MTP | one block, HC stem | one block × 3 steps, concat stem, plain residual, own experts | instantiate |
| Vision | Qwen3-VL tower | Pixtral tower | new composition of existing Ops |
| Frontend | Qwen segment encoder, `<tool_call>` XML | tekken, mistral-common v15, `[TOOL_CALLS]` | new |
| Context | 1M native, RoPE | 1M native, NoPE | – |

### 3.3 Checkpoint facts verified 2026-12-17 (HTTP range reads)

- **Header census.** All four shard headers were read. The per-category counts above come from them
  (`.local/nemochonk/scripts/floors.py`).
- **MXFP4 scales.**
  - On 48 expert matrices, a row's UE8M0 exponents span at most 2 binades in `w1` and 5 in `w2`.
  - A matrix's span reaches 59 binades. Whole near-dead `w1` rows (up to 482 of 4,096 per expert) sit at exponents
    63-77, i.e. about 2^-64 to 2^-50.
  - Every one of those blocks has nonzero codes. A transcode to NVFP4 (per-16 E4M3 scale and one FP32 global, about
    17 binades) would flush them, so it is **not exact**.
  - Exponents lie in 63-125, inside the `3 ≤ e ≤ 246` rule that the MXFP8 format already carries. Exact BF16 widening
    holds.
  - Per-row exact accumulation fits int64 on the sample: the row spread is ≤ 5 binades. The block-FP8 route's int128
    is not needed. A sample is no guarantee, so the converter enforces the bound the accumulator relies on and refuses
    a tensor outside it (§6.2).
  - **The full census (2026-12-17, every expert of the downloaded checkpoint) contradicts the sample's spread.**
    Every scale word in all 28 trunk layers and the MTP layer lies in 61-126, inside `3 ≤ e ≤ 246`. The per-row spread
    of live scale words (blocks with a nonzero code) is 0-2 for 99.7 % of the 72.2M rows. But `w2` reaches 13 in layer
    7 (expert 240), 8 in layer 12, and **32 in layer 5**: expert 74's 768 `w2` rows all span 24-32, 279 of them above
    26. Every `w1` stays at 3. The int64 row sums of §9.8 hold 26, so the exact route needs int128 sums for those
    rows. Census: `.local/nemochonk/scripts/mxfp4_spread_full.py`, histogram in `phase1/mxfp4_spread_full.json`.
  - The near-dead rows vary by layer: up to ~12 % of `w1` rows in layer 5 experts, a few in layers 30 and 57.
- **Dense weights.** BF16 with genuine BF16 values (only 6 % of w/s values lie on the E4M3 grid). `qscale_weight` holds
  positive F32 powers of two, one per 1×32 block. The reference quantises `clamp(w/s, ±448)` to E4M3 with round to
  nearest even (`model.py:152-207`) [P].
- **The stored scales are the standard MXFP8 scales of the BF16 weights.** On 8 scaled tensors (5.4M blocks), every
  block's max |w/s| lies in (224, 448], i.e. s = 2^⌈log₂(amax/448)⌉. 0.33-0.72 % of blocks sit exactly at 448, which is
  what BF16's spacing near the top of the range gives without clamping (~0.64 % for a 1/v density). There is no
  pile-up of clamped latents. This cannot settle SQ1: amax-derived per-block scaling never saturates, whether or not
  training ran MXFP8 forward passes (`.local/nemochonk/scripts/clampcheck.py`).
- **Shards.** Four, 63.3 GB in all. `tekken.json` is 33.5 MB, `params.json` 3.9 KB.

### 3.4 Semantic questions (each settled before its dependent code)

| # | Question | State | Deciding evidence |
|---|---|---|---|
| SQ1 | Was the trunk trained with MXFP8 weights and activations, making the MXFP8 forward (the `served` set with MXFP8 activations) the model rather than the stored BF16? | **Open.** The card says "trained … at MXFP8 precision". The fork has `qscale_act` and `*_fake_quantizer` names and `qdynamic_act`, but no statement [P]. The clamp check (§3.3) cannot tell | No measurement settles training. O7 fixes the headline independently of training. The report shows both: `--lossless` and `--reference --weights served`. KLD between them shows how much the choice matters. D4(a)'s bytes are the reference's either way |
| SQ2 | Is the FP8 indexer (q and k quantised, power-of-two scales) part of the model or a serving approximation? | **Provisional: part of the model.** `fp8_indexer: true` is in `params.json`, and the BF16 path exists only when the flag is off [P] | Top-k agreement BF16 against FP8 on reference activations (R1) over a 32K window. Infernix applies the FP8 indexer on every route, the lossless route included (its quantiser is exact and per token) |
| SQ3 | Was the trunk trained with an FP8 KV cache? | **Settled from the published sources (2026-12-17 final review): yes.** `params.json` says `dsa.fp8_kv_cache: true` for the trunk and `false` for MTP. Mistral's sparse-MQA docstring (`sparse_mqa.py:13-15`) says `fp8_ds_mla` is "for checkpoints trained with an FP8 KV cache, `dsa.fp8_kv_cache`". The fork parses the flag (`configs/mistral.py:606`) but nothing reads it: `config.py:2121-2129` defaults every DSA model to `fp8_ds_mla` whatever the flag says [P]. So FP8 KV is treated as a model property, and O14 builds `fp8-blocked` | The reference's FP8 row (E4M3 K and V with one power-of-two FP32 scale per 128 values, 528 B) is not Infernix's `fp8` storage (Hadamard-rotated keys, one scale per row). O14 requires a ninth storage reproducing that row as the default `--reference` KV step. The lossless route keeps BF16 KV either way (its contract). Owner decision O14 |
| SQ4 | Residual stream precision | **Settled:** BF16 (`residual_in_fp32` absent, so false; `T5:649-653`) [P] | – |
| SQ5 | Rounding points where the reference's fused kernels and native paths differ (wide-residual write, routed + shared sum, ReLU² clamp, native RMSNorm double rounding) | **Settled by definition, recorded per op.** The exact routes follow the native PyTorch definition, which is the model's forward as written. The fused kernels' single rounding is a fast-path candidate, qualified as one. KLD cannot decide a definition; it only qualifies the fast path | – |
| SQ6 | Top-k ties in the indexer (reference: atomic order) and the router (reference Triton: lower id) | **Settled:** lower id everywhere, deterministic (D16) | – |
| SQ7 | MTP hidden input: the target's final normed hidden at depth 1, the draft's own `mtp_norm` output afterwards [P, partly read] | Provisional | Draft acceptance on R1 against Infernix at depth 1-3 |
| SQ8 | `reasoning_effort` "none" (tekken `accepts_none: true`) and how v15 encodes `[MODEL_SETTINGS]` | **Settled 2026-12-18** (mistral-common 2.0.0rc1 source and goldens). `accepts_none` means an unset effort resolves to the default `high`; the allowed values are `low`, `high`, `max`, so "none" (and "medium") are refused. Every request carries `[MODEL_SETTINGS]{"reasoning_effort": "..."}[/MODEL_SETTINGS]` before its first `[INST]` (after `[AVAILABLE_TOOLS]`), top-level keys sorted. Infernix's other effort names map as the owner decided (2026-12-18): minimal → low, medium → high, xhigh → max; "none" and thinking off are refused (the model has no reasoning-off mode, §15) | `infernix_mistral5_chat_encoding_golden_real_test` (§15) |
| SQ9 | Image resize and normalisation constants (mistral-common `ImageEncoder`) | **Settled by source 2026-12-18** (mistral-common 2.0.0rc1 `tokens/tokenizers/image.py`; tekken.json `image`: patch 14, max side 1540, merge 2, so 28-pixel cells, at most 55 a side). RGB: other modes go through RGBA composited over white. A side past 1540 scales both by `max(h, w)/1540`, rounded half to even (Python `round`), at least 1. Grid `(side - 1) // 28 + 1` cells each way; the image is resized to exactly `cells × 28` with OpenCV `INTER_AREA` on float32 RGB (area averaging when shrinking; OpenCV's linear-style area weights when enlarging or mixed), then `/255` in float32, minus the CLIP mean `(0.48145466, 0.4578275, 0.40821073)`, over the std `(0.26862954, 0.26130258, 0.27577711)`, channel-first. Tokens: each row `[IMG]`×w then `[IMG_BREAK]`, the last replaced by `[IMG_END]` | **Built 2026-12-18, bit-exact** (`frontend/image.{h,cpp}`, §15): `infernix_mistral5_image_test`, 28 of 28 goldens (mistral-common with OpenCV 5.1.0; PNG, JPEG and WebP through the Windows decoder) bit-equal |
| SQ10 | Whether `mtp_linear`'s `qscale_weight` is applied by the reference (the mapping routes it through the MXFP8 loader) | Provisional: yes, MXFP8 | R1 |

---

## 4. Prior art: what is taken, what is not

### 4.1 Other engines (checked 2026-12-17)

| Source | Taken | Not taken, and why |
|---|---|---|
| **Mistral's vLLM fork** (`Mistral5-NemoChonk-Preview`, ML5 class) | The mathematics (§3), the block order and the shortcut overlap (`routed_moe_overlap.py`). Also its structure: fused wide-residual read/write kernels (`wide_residual.py`), GDP decode prep fused with the conv (`gdp_decode_prep.py`), per-draft-token GDP state slots, the router and down-projection sharing one input, the indexer `wk` and `weights_proj` stacked in one GEMM, FP8 indexer key rows of 132 B, MXFP4×MXFP8 experts. Its arithmetic is the `--reference` route's | Its SM100/SM90 kernels (sparse MQA needs CC 9/10; CuTe MoE configs B200/GB300 only); nondeterministic top-k ties; ReplaySSM refusal (Infernix's replay records carry per-step inputs, §9.2) |
| llama.cpp, SGLang, upstream vLLM, TokenSpeed, NInfer, Basalt, Strata | – | No support found on 2026-12-17 (web search; the card names only the fork). **Superseded 2026-12-18 by §24.1:** NInfer-all, llama.cpp (merged), Basalt (draft PR) and a Strata fork implement Nano; they are comparators and structural checks (§24.3), never semantic or numerical authorities. Re-survey at the start of Phases 4 and 6 and before release (playbook §2.3) |
| Comparison posts (orcarouter.ai, 2026-12-17) | – | specifications only |

### 4.2 What no engine has on SM120

On 2026-12-17: every component; the fork's own path refuses SM120. **Superseded 2026-12-18 (§24.1):** NInfer-all
publishes single-request 5090 rows and Basalt's draft PR reports 5090 runs, so Infernix will not be the first 5090
implementation. Not found in the reviewed sources: this design's numerical contract on SM120 (the lossless and
reproducible routes, `--reference --weights served` against Mistral's own arithmetic, one artifact with load-time
weight sets).

### 4.3 Infernix lessons that bind this design (Inkling 2 design §3.2, L1-L27, as tabulated in the [35B design §4.3](qwen4_35b_a3b-design.md#43-infernix-lessons-that-bind-this-design-inkling-2-design-32-l1-l27))

| Lesson | Consequence here |
|---|---|
| L1 kernel floor ~1.4 µs + bytes / 1.67 TB/s | §8's model; ~440 kernels a token at T = 1 makes fixed cost ~1 ms, so the fusions in §9 are part of the first version |
| L2 ≥ 32 KB of loads in flight per SM for T ≤ 8 | every decode GEMV, the boundary kernel and the expert narrow kernels are sized for it |
| L3 a partial second wave costs 25-30 % | grids fixed per (B, T) at startup; router + latent down in one launch is 1,280 rows = one wave at 8 warps a CTA (§9.7) |
| L4 `bf16_p12` 1.26× at T = 1-4 | the BF16 tensors of the `served` and `exact` sets (GDP parent, latent, head) bind as `bf16_p12` where the op bench wins |
| L5 a norm in a GEMV prologue was 2-4× slower | norms live in the boundary kernel (D9), never in a GEMV prologue |
| L6 epilogues writing consumers' layouts | GDP parent epilogue writes q/k/v/z in the recurrence's layouts plus the conv (§9.1); the attention parent writes q and k/v in theirs (the indexer query is its own GEMV: `wq_b` reads the LayerNorm of the normed input) |
| L7-L8 PDL chains; `LDG.E.CONSTANT` hoisting | every decode chain is PDL; every new kernel passes `infernix_pdl_wait_check` and the skew build |
| L9-L12 narrow expert structures (doubled codes, encode once a column, weights before the wait, padding routes nothing) | MXFP4 narrow kernels keep them; a 32-element MXFP4 block fills k32 natively (simpler than NVFP4's doubled block) |
| L13 grouped prompt pipeline (1 producer + 8 consumers, 3 stages, 2 CTAs/SM) | the wide MXFP4 expert route re-tiles it (§9.8) |
| L14 routing in one CTA, router weights before the PDL wait | the route kernel at 512/top-10 keeps it |
| L15 tensor-core decode attention pays from ~8 query rows | group 16 has no row padding: the tensor-core decode form rejected at groups 8/12 is re-measured here (§9.6) |
| L16 width-dependent routes break speculation and prefix restores | one arithmetic class per width band on the reproducible route; the sparse-MQA split count fixed up to 16 columns (§9.6) |
| L17 megakernels lost | per-kernel route first; no persistent-kernel rung in the first version |
| L19 shared memory per CTA, spills | every tile plan below states its shared bytes |
| L20 TMA fence | every TMA ring fences; `verify_repeatable` with a side stream |
| L21 calibrated draft lengths | MTP lengths calibrated per request from day one |
| L22 graphs for every (B, T) at startup | graph set fixed at startup |
| L23 prefill width invariance allows wide chunks | GDP call starts on the 16-token grid keep prefill bit-identical across chunk widths (§9.1) |
| L24 8-bit dense decode lost 15-27 % | decode stays A16 (D5) |
| L25 `bf16p` KV 1.31× the tokens at level speed | `bf16p` is one of the storages from the start |
| L26-L27 timing pitfalls; op prototype before quoting e2e | benches follow `docs/performance/methodology.md`; each fusion names its op bench |

---

## 5. Architecture

### 5.1 Family, Program and ownership (D1, D2)

- **Claimed (2026-12-19, Codex)** — EngineHost shelf for Nano.
  Key the immutable trunk by artifact parts, device, resolved
  weight set, reference arithmetic, proposal and vision bindings
  and expert storage. Credit its held memory through planning and
  release unrelated models before measuring. Verify repeated
  generation and scoring, key changes, cold recovery, retained bytes
  and release. Keep graphs, caches, tier responders and Program
  state local to each Engine. Compare startup and outputs on the
  same model and settings.

- **Built (2026-12-19, Codex)** — `078c1dcb3` (claim
  `c359bbdb7`). Nano EngineHost, common placement lease and
  credit for Qwen4 and Nano. `src/runtime/engine/{engine.cpp,
  model_shelf.{cpp,h},qwen4_instance.cpp,mistral5_instance.{cpp,h}}`,
  `src/models/mistral5/load/trunk.h`, `include/infernix/{engine,types}.h`,
  `docs/maintainer/engine-architecture.md` and
  `tests/models/mistral5/{tests.cmake,test_host_real.cpp}`.
  Keep the immutable model and tokenizer. Rebuild the frontend,
  Program, graphs, expert cache and fetch service on every start.
  Match both the stamped key and the freshly computed placement.
  The temporary Q8 probe bypasses reuse.
  - Windows RTX 5090 i9-13900K CUDA 13.4.92 MSVC Release.
    `build_native_target.bat infernix_mistral5_host_real_test
    infernix_model_shelf_test infernix_option_matrix_test infernix-certify
    infernix-serve infernix_bench infernix_mistral5_chain_real_test`
    passed. C4244 on the test's integer zero assigned to optional
    float, changed to 0.0F after this build. `infernix_option_matrix_test`
    golden matched. Python 3.11.15 `-B tests/runtime/model_shelf_interop.py
    infernix_model_shelf_test.exe` passed including lease, give-back,
    changed primary, companion and adapter config.
  - `INFERNIX_TEST_MISTRAL5_HOST=<file> infernix_mistral5_host_real_test`
    passed on M1 then the full two-part model, served A16, INT8 KV,
    128 context, state off, 6 IDs, 7 greedy successors and 5 complete
    scored rows. Constructor seconds measured once per transition
    on each (slice/full). Cold generation 2.285/12.234, retained
    0.756/1.311. Switching to scoring 0.019/0.086, changing chunk
    8→3 0.018/0.078. All full-bank hits read and uploaded zero
    weight bytes. Full served cold read 58022964254 B and uploaded
    8462872576 B. Kept memory remains charged until taken or released.
  - Mutating to default Q8 forced 1.742/13.772 s cold and changed
    logits, identical on reuse (0.018/0.081). Restoring served
    1.583/13.177 and original scores. BF16 logits 1.579/13.191,
    different, repeated at 0.019/0.075. Back to FP32 with 768 MiB
    expert RAM 1.453/5.120, repeated at 0.140/0.225. Even on a
    hit the fresh 240-slot tier read 96 records (320864256 B),
    no weight upload. Restoring automatic placement forced
    1.541/10.796 s, restored retention and scores. Release emptied
    the shelf, cold generation 2.178/11.989, same IDs.
  - No live Qwen4 reload measurement, simultaneous starts, tier
    pressure, vision or draft handover tests in this run. Not a
    steady-state throughput claim. Links, tables and
    `git diff --cached --check` passed.

- **Built (2026-12-18, Codex)** — `140242d46` native generation and `9ab91092b`
  product switches. `src/models/mistral5/{frontend/frontend.h,sources.cmake}`,
  `program/{program.h,transactions.h,generation.cpp,lanes.cpp,score.cpp}`
  (replaced score-only `score.h`), `src/runtime/engine/{engine.cpp,mistral5_instance.*}`,
  `tests/models/mistral5/{test_generation_real.cpp,tests.cmake}`,
  `apps/cli/{main.cpp,options.*}`, `apps/perplexity/main.cpp`,
  `src/product/weights_options.h`, `src/serve/{serve_options.*,generation_service.cpp}`,
  `tests/{test_cli_options.cpp,test_serve_options.cpp}`, `README.md`, `docs/{README,cli,serving}.md`.
  - Plain eager text generation on the common scheduler. One full private
    context per lane, separate GDP slots, compact batched decode, sampled
    token counts and reasoning masks. The previous token is consumed on
    decode and the new draw joins the committed ledger only after preview.
    A cancelled or failed lane releases its private state and the next
    binding resets it. Root replay retains the ledger, no cache publication.
  - Windows RTX 5090 sm_120a, MSVC Release, CUDA 13.4, shared lock protocol.
    ```powershell
    $env:INFERNIX_TEST_MISTRAL5_FULL='E:\Infernix\.local\nemochonk\out\mistral5-nano-full-20261218.infernix'
    build_native_target.bat infernix_mistral5_generation_real_test infernix_mistral5_engine_real_test
    .\build-windows\tests\Release\infernix_mistral5_generation_real_test.exe
    .\build-windows\tests\Release\infernix_mistral5_engine_real_test.exe
    ```
    Passed. The test assigned integer zero to an optional float, producing
    C4244 warnings. Now uses 0.0F. Greedy continuation (six tokens) agreed
    with the scoring Engine's top IDs, the readout within 2e-5. Concurrent
    rows, cancelling one beside another, fixed-seed top-10 with presence
    penalty, forced IDs with observations and the five scoring regressions
    passed. Scoring maximum absolute error 8.63e-7 as above.
  - Product and expanded generation checks:
    ```powershell
    build_native_target.bat infernix infernix-serve infernix-perplexity infernix_cli_options_test infernix_serve_options_test infernix_mistral5_generation_real_test
    .\build-windows\tests\Release\infernix_cli_options_test.exe
    .\build-windows\tests\Release\infernix_serve_options_test.exe
    .\build-windows\tests\Release\infernix_mistral5_generation_real_test.exe
    .\build-windows\apps\Release\infernix-serve.exe $env:INFERNIX_TEST_MISTRAL5_FULL --plan 'E:\Infernix\.local\nemochonk\codex-score-1218\serve-plan.json' --weights served --max-context 256 --kv-capacity auto --spec off
    .\build-windows\apps\Release\infernix.exe $env:INFERNIX_TEST_MISTRAL5_FULL --prompt 'Name the capital of France.' --max-context 256 --weights served --greedy --spec off --max-new 16
    ```
    Build first hit MSVC C1061 in the server argument chain. Moved the
    flag to the existing independent parser section. The next build
    exposed C1083 (missing CUDA headers) after adding the runtime fault
    injection API to the test. Linked the test to Core. Rebuilds, both options
    tests, generation and the plan then passed. Six two-row rounds.
    A 125-token prompt stopped at four new tokens in context 128.
    Injecting non-finite logits on the second call failed the request,
    subsequent reuse matched the original. Choice grammar and thinking
    budget 3 passed. The CLI ran out of tokens during reasoning (16,
    35.7 prefill and 4.3 decode tokens/s, smoke only). Free VRAM after
    startup showed an uninitialized 0 B. Added both memory readings to
    startup and changed the example to budget 5 and 64 new tokens.
    The rebuild and HTTP checks are tracked separately.
  - Scoped whitespace, staged whitespace, PowerShell local links, anchors
    and table widths passed. The private-context
    route does not yet share free KV capacity, reuse prefixes, use the
    common frame residency policy, or serve CPU/SSD misses. Actual pressure
    pause and replay, all eight lanes, speculative acceptance, HTTP traffic,
    vision, adapters, quality and performance gates remain open.

- **Built (2026-12-18, Codex)** — `9f33fb540` public text scoring, `ac4c8f4c4`
  perplexity. `include/infernix/types.h`, `src/models/registry.{h,cpp}`,
  `src/models/mistral5/{sources.cmake,load/projection.h,execution/trunk.*,program/score.*}`,
  `src/runtime/{CMakeLists.txt,engine/engine.cpp,engine/mistral5_instance.*}`,
  `tests/models/mistral5/{tests.cmake,test_engine_real.cpp}`,
  `apps/perplexity/main.cpp`, `docs/perplexity.md`. The common CausalScoreCore
  owns the worker. Tekken, one window, all pinned expert banks, staged GPU
  misses, A16 and FP32 head. Only score requested rows. Return log probabilities,
  candidates, top-k, selected full logits and optional next-mixer features.
  - Windows RTX 5090 sm_120a, MSVC Release, CUDA 13.4. Shared protocol.
    ```powershell
    build_native_target.bat infernix-perplexity infernix_mistral5_engine_real_test
    .\build-windows\apps\Release\infernix-perplexity.exe --help
    $env:INFERNIX_TEST_MISTRAL5_FULL='E:\Infernix\.local\nemochonk\out\mistral5-nano-full-20261218.infernix'
    .\build-windows\tests\Release\infernix_mistral5_engine_real_test.exe
    ```
    Build and help passed twice. Initially the API memory check failed at
    context 65. The Program omitted the page-rounded capacity, now reports
    128 tokens. After fixing, all five runs passed. FP64 recomputation over
    returned logits on four scored positions, worst absolute log-probability
    error default chunks 2 and 5 both 5.23e-7, served 8.01e-7 and exact
    8.63e-7 at 5 (BF16 KV), default FP8 KV chunk 32 at 5.73e-7. Top-three
    IDs, argmax, selected and candidate scores, 40 hidden rows, invalid
    candidate rejection, repeat after reset, chunk invariance and an FP8
    67-token window crossing the 64-token boundary passed. Two page groups
    cost 1,183,744 B BF16 or 663,552 B FP8. Measured workspace capacities
    matched plan from 70,705,664 to 139,465,984 B.
  - The regression and CLI window used the same machine and locks.
    ```powershell
    build_native_target.bat infernix-perplexity infernix_engine_plan_test infernix_engine_options_test infernix_perplexity_evaluation_test
    .\build-windows\tests\Release\infernix_engine_plan_test.exe
    .\build-windows\tests\Release\infernix_engine_options_test.exe
    .\build-windows\tests\Release\infernix_perplexity_evaluation_test.exe
    $base='E:\Infernix\.local\nemochonk\codex-score-1218'
    .\build-windows\apps\Release\infernix-perplexity.exe $env:INFERNIX_TEST_MISTRAL5_FULL --text "$base\sample.txt" --context 16 --stride 8 --weights served --kv-dtype bf16 --output "$base\served" --save-top-tokens "$base\served.top"
    ```
    All passed. PowerShell `Get-Content "$base\served\report.json"`
    and `Get-Item "$base\served.top"` confirmed served weights, 21 targets
    over two windows and a 43,227 B top-token file. The log called 7.88 GiB
    of H2D transfers GPU weights. Corrected the label in
    `src/product/logging/startup_log.cpp` and `tests/test_pretty_logging.cpp`,
    added separate residency figures to the Mistral 5 instance and reran:
    ```powershell
    build_native_target.bat infernix-perplexity infernix_pretty_logging_test
    .\build-windows\tests\Release\infernix_pretty_logging_test.exe
    .\build-windows\apps\Release\infernix-perplexity.exe $env:INFERNIX_TEST_MISTRAL5_FULL --text "$base\sample.txt" --context 16 --stride 8 --weights served --kv-dtype bf16 --output "$base\served-repeat" --kl-reference "$base\served.top"
    ```
    Passed. 6.70 GiB resident, 46.12 GiB pinned, 7.88 GiB uploaded.
    Both runs PPL 49.913777, zero measured KL, 100% top-1 agreement.
    Smoke runs logged 26.9 and 26.5 scored tokens/s respectively. This
    repeat on one short sample does not establish a performance change.
  - Scoped `git diff --check`, `git diff --cached --check`, PowerShell local
    links/anchors and table widths passed. Generation and constraints
    followed in the entry above. Adapters, vision, lossless and the R1
    arithmetic pairing remain open. No throughput or corpus-quality claim.

- **Built (2026-12-18, Codex)** — `19527294e` claim, `540ec8e92` native text trunk.
  `src/models/mistral5/{load,execution}/trunk.{h,cpp}` and
  `tests/models/mistral5/{test_trunk_real.cpp,test_prefix_real.cpp}`.
  Pinned embedding and MXFP4 banks, direct or streamed projections, GDP
  constants and activation table, native operands for all 40 blocks.
  The expert stream starts off the shortcut read and runs the dispatch and
  passes alongside the mixer and shared FFN. Independent scratch regions
  and Program-owned CUDA events join them at the final residual write.
  FP32 full head, optional pre-head features. Uses column-invariant A16.
  - All integration checks in the §5.1, §9.2–§9.4, §9.7, §9.9, §9.12 and §13
    entries for this commit used the following commands on Windows MSVC Release,
    RTX 5090, sm_120a, CUDA 13.4. The model tests are in `tests/models/mistral5`.
    `src/models/mistral5/sources.cmake` and `tests/models/mistral5/tests.cmake`
    register them. The helper `real_matrix.h` independently decodes the physical
    weight planes. Each build and run used the shared GPU protocol.
    ```powershell
    $env:INFERNIX_TEST_MISTRAL5_ARTIFACT='E:\Infernix\.local\nemochonk\out\mistral5-nano-full-20261218.infernix'
    build_native_target.bat infernix_mistral5_config_test infernix_mistral5_gdp_real_test infernix_mistral5_ffn_real_test infernix_mistral5_prefix_real_test infernix_mistral5_sparse_real_test infernix_mistral5_latent_test infernix_mistral5_trunk_real_test
    .\build-windows\tests\Release\infernix_mistral5_config_test.exe
    .\build-windows\tests\Release\infernix_mistral5_gdp_real_test.exe
    .\build-windows\tests\Release\infernix_mistral5_ffn_real_test.exe
    .\build-windows\tests\Release\infernix_mistral5_prefix_real_test.exe
    .\build-windows\tests\Release\infernix_mistral5_sparse_real_test.exe
    .\build-windows\tests\Release\infernix_mistral5_latent_test.exe
    $env:INFERNIX_TEST_MISTRAL5_FULL=$env:INFERNIX_TEST_MISTRAL5_ARTIFACT
    .\build-windows\tests\Release\infernix_mistral5_trunk_real_test.exe
    ```
  - Header cross-check via `E:\Infernix\.local\venv311-cuda\Scripts\python.exe -` with
    Python 3.11.15 and `struct` / `json`, using the same explicit artifact:
    1,084 trunk bindings and 457 trunk Uses. Independent group totals from
    the directory: 0 conversions exact, 88 MXFP8 served, 88 MXFP8 and 121 Q8
    default with 28 mixed BF16/Q8 parents, 49,526,341,632 B pinned. Confirmed
    the MTP stem input and separate Q2 expert parent ranges. Scoped
    `git diff --check`, `git diff --cached --check`, PowerShell local links,
    anchors and table widths passed.
  - The first two builds passed. Both runs passed config, GDP, prefix,
    sparse/MTP and latent. FFN failed and both runs skipped full loading.
    The first runner lost child stdout/stderr. Redirection on the second
    run captured diagnostics and metrics. The second run added Q4 and BF16
    synthetic controls alongside the checkpoint Q2 test. After the FFN fix
    `build_native_target.bat infernix_mistral5_ffn_real_test infernix_mistral5_prefix_real_test infernix_mistral5_sparse_real_test infernix_mistral5_trunk_real_test`
    and the four corresponding commands above: all passed.
  - Offline SASS audit (no CUDA execution):
    ```powershell
    $base='build-windows/src/ops/CMakeFiles/infernix_ops.dir/Release'
    $dump='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\cuobjdump.exe'
    E:\Infernix\.local\venv311-cuda\Scripts\python.exe -B tools/cuda_stack/check_pdl_wait.py check "$base/resident_moe/resident_moe.cu.obj" "$base/wide_residual/wide_residual.cu.obj" "$base/offloaded_sparse_moe/cuda/latent.cu.obj" --cuobjdump $dump --jobs 1
    ```
    18 waiting kernels, zero global loads before a wait, zero unreviewed origins.
  - Real full artifact, tokens 1 and 197, ordinary BF16 KV, all experts
    fetched from pinned memory. Staging 20 slots for two-token prefill with
    overlap, 3 for one-by-one serial decode and 7 for captured verification
    plus GDP replay. Default and served both passed bitwise equality on all
    state bytes, hidden features and all 524,288 finite logits. Against FP64
    projection of seven vocabulary rows per token the worst absolute error
    divided by sum of absolute products was 1.407e-8 and 1.194e-7 respectively.
    Main/expert scratch peak matched the plan, 1,194,240/297,472 B for two
    columns and 597,248/155,392 B for one. Device weights matched plan at
    4,472,123,392 and 7,191,212,032 B. Exact was planned at 8,385,802,240 B
    and exercised on the opening blocks only. This checks invariance across
    calls, not independent whole-model correctness.
  - Still open: Engine registration, product planning and options, sampling,
    admission and commit transactions, shared residency policy and CPU/SSD
    service, parity, R1, lossless, reference routes and end-to-end profiling.
    Kernel choices and stream overlap are unbenchmarked. No speed claim.

- **Built (2026-12-18, Codex)** — model sparse mixer, claim `43b73038b`,
  implementation `bbddc360a`. Files `src/models/mistral5/execution/sparse_mqa.{h,cpp}`,
  `src/models/mistral5/sources.cmake`, `tests/models/mistral5/{test_sparse_mqa.cpp,tests.cmake}`.
  - Borrowed Parameters and a shared planning/execution path for the normalized
    input, affine query LayerNorm, index projections (merged or separate key
    and weights), normalized index append, selection, QKV parent, KV write,
    attention and output projection. Program supplies physical slots and tables.
    VQ uses the attention Op's append. No publication of committed lengths here.
  - **Checks** on Windows RTX 5090 SM120a, MSVC Release, CUDA 13.4 in the shared
    venv under both locks. `.\build_native_target.bat infernix_mistral5_sparse_mqa_test`
    and `.\build-windows\tests\Release\infernix_mistral5_sparse_mqa_test.exe`
    passed. Two rows (positions starting at 4,094 and 62), BF16 and FP8-blocked
    caches at widths 1, 8 and 9. Full-size synthetic BF16 projections, separate
    index matrices at width 9. Every output matched the BF16-rounded FP64
    formula. Guard bytes and scope release passed. Measured and planned scratch
    both 1,108,224 / 8,864,000 / 8,915,200 B respectively. Scoped `git diff --check`,
    `git diff --cached --check` and inline PowerShell local links (55), anchors and
    table widths passed.
  - **Mutations.** Flipping the signed query factor on graph replay excluded
    the new values on the long row, preserving the short dense result in all six
    cases. No kernel source mutant.
  - **Open** — real weights, quantized drafter, other cache codecs at the
    model boundary, padded calls, Program transactions, lossless, timings and R1.

- **Built (2026-12-18, Codex)** — `f189418b2` claim, `4a85a0a2b` implementation.
  `src/models/q8_weights.{h,cpp}` plans declared load forms over complete logical
  parents, reads BF16 rows and scale parts through two bounded pinned/device slots
  and encodes into final planes. Geometry-only plans reserve addresses.
  `src/models/mistral5/load/sparse_mqa.{h,cpp}`, `sources.cmake`,
  `tests/models/mistral5/{test_sparse_real.cpp,tests.cmake}` bind and check the
  eight trunk mixers and the separately stored draft key and head weights.
  - Header inspection with `E:\Infernix\.local\venv311-cuda\Scripts\python.exe -` (Python 3.11.15,
    JSON directory of the artifact below) confirmed one [4608,3072] trunk QKV parent,
    three auxiliary scale bindings and the split draft. The system `py -3.11` was
    unavailable. The first GDP metadata lookup indexed the object list by ID,
    corrected by mapping each entry's ID first.
  - Windows MSVC Release, CUDA 13.4, RTX 5090, sm_120a.
    `build_native_target.bat infernix_mistral5_sparse_real_test infernix_mistral5_sparse_mqa_test`
    and `build-windows\tests\Release\infernix_mistral5_sparse_mqa_test.exe` passed
    (six cases, planned peak equals observed through 8,915,200 B).
    With `$env:INFERNIX_TEST_MISTRAL5_ARTIFACT='E:\Infernix\.local\nemochonk\out\mistral5-nano-full-20261218.infernix'`,
    `build-windows\tests\Release\infernix_mistral5_sparse_real_test.exe` passed.
    Default/served 24 parents, 233,570,304 B, 16,760,832 B per slot, exact zero
    conversions. Every served code and exponent matched independent CPU encoding.
    First token, basis input 37, FP64 Wo over repeated cache-cast V, relative L2
    0.001649 exact weights, 0.001661 served, 0.001672 draft. A repeat after extracting
    the shared projection binder rejected cancellation and a final scale plane
    redirected to BF16 weights, then passed a clean load and both tests with the
    same errors. One earlier preflight found a foreign build and took no lock.
  - `git diff --check`, staged whitespace and PowerShell local links/anchors
    and table widths passed. Sparse-only proof, no load-time speed, full model,
    lossless arithmetic or R1 claim. The Q8 conversion path needs the GDP check.

- **Model (`src/models/mistral5/`, new).**
  - `config` reads `params.json` (the Mistral format) and the artifact config. It refuses keys whose semantics differ
    (the reference's `adapt_config_dict` checks, `CFG:519-529`).
  - `load` and `weights.h` cover the bindings, the Uses and the load-time 8-bit plan (§6).
  - `execution/parameters`, `execution/forward` and `execution/forward_lossless` hold the block functions: boundary,
    GDP mixer, sparse-MQA mixer, shortcut MoE, dense FFN, readout, head and MTP.
  - `frontend/` holds the tekken tokenizer pipeline, the v15 encoder, the output session and the tool and reasoning
    parsers.
  - `vision` holds the Pixtral tower.
  - `lora` holds the adapter sites.
- **Program (D2): decided (c), a new `mistral5` Program on the shared offload component** (coupling review,
  2026-12-17; the rule adopted in O2).

  | Option | What it is | Size [M + E] | Outcome |
  |---|---|---|---|
  | (a) Shared | The `qwen4` Program compiled once per family as an explicit instantiation over the family's Forward, Parameters, StateImage geometry, MTP call, vision call and fast-path rows | no seam exists to extend (below): every geometry, drafter and fast-path touchpoint would become a family hook | rejected: not a small seam (O2) |
  | (b) Duplicate | A copy of `src/models/qwen4/program` (25K lines) edited for this model | ~15-20K duplicated lines | rejected (O2: never) |
  | (c) Own Program on the shared offload component | A new Program on Inkling 2's Program structure (9K lines, resident only), with offloaded experts driven through the shared residency engine as the 122B's `qwen3_5` Program does (`qwen3_5/program/offload.{h,cpp}`: 625 lines) | ~10-14K new lines [E] | **chosen** |

  - **The coupling review** traced one MoE layer, decided on the ownership and dependency trace rather than line
    counts. The target schedule is:

    route ready → request/lease expert frames → run the independent mixer → join the routed work → combine with the
    shared branch → publish the layer result.

    It has two requirements:
    - starting the mixer must not wait on the expert-transfer fence;
    - the shared branch needs only the mixer's publish, not the routed work's completion.
  - **What Qwen4 does today.**
    - **Decode, verify and tree rounds are one CUDA graph per round shape** (`program_impl.h:2265-2272`). Inside it,
      the miss service is device-driven:
      - one kernel does top-k, dispatch, the miss plan and the request publish to mapped host memory
        (`forward.cpp:3240`);
      - a CPU service thread polls that memory;
      - the stage kernels copy misses on side streams;
      - `moe_experts_cpu_wait` spins on the device for the host's answer (`forward.cpp:3253, 3272`).

      There is no host fence per layer in decode.
    - **Eager prefill chunks with a gated expert stream** do block the host per layer: the dispatch offsets are copied
      to the host and `split_ready_` is synchronized (`forward.cpp:3104-3140`). The `ahead` guess predicts the next
      layer's routes from its own norm weights.
    - **The order "router after the mixer" is fixed in Forward alone.** `layer_impl` runs mixer, inject, then MoE
      (`forward.cpp:1347-1379`), and the router reads the post-mixer `xm`. The ops already split issue from wait
      (`moe_experts(..., wait_for_cpu=false)` plus `moe_experts_cpu_wait`, used by Qwen4 and Qwen3.5). The residency
      engine (`src/runtime/expert_offload/`, `before_round`, `after_round`, landing reservations) is round-scoped and
      indifferent to layer order.
  - **Why (a) fails the rule.**
    - There is no seam between Qwen4's Forward and its Program. The Program owns a concrete
      `std::unique_ptr<execution::Forward>` (`program_impl.h:3675-3677`) and includes the Qwen4 and Qwen3.5 headers
      directly.
    - It manipulates Qwen4's state geometry throughout: the GDN replay fold in `commit_body` (`graph_set.cpp:276-320`,
      `GdnReplayFoldRow`), QSA tails and keys, PLE conv, hyper-connection streams. Its MTP, DFlash2 and n-gram-tree
      programs call Qwen4 forward functions.
    - This model's mixer state differs in every one of those places: GDP with three Householder steps, sparse MQA at
      ratio 1 with an FP8 index key, a static wide residual. So a shared Program would need a family hook at each
      point, the "family branches spread through the Program" O2 excludes.
  - **What (c) reuses.**
    - The residency engine, host tiers, drafter pool, memory plan and route tracing (`src/runtime/expert_offload/`,
      10.6K lines);
    - the offload ops and their issue/wait split;
    - Inkling 2's Program structure (lanes, rounds, pause and Replay, prefix cache, rows, trees, DSpark-style drafter
      rows);
    - the 122B's Program-side offload integration (`qwen3_5/program/offload.{h,cpp}`) as the pattern for driving
      `before_round` and `after_round`.

    Qwen4's outputs, graphs and timing are untouched by construction.
  - **The D10 reorder in (c).**
    - It lives in the new Forward's block function: in decode, route, dispatch and stage forks are issued from the
      block input; then the mixer runs; then `moe_experts_cpu_wait`; then the combine. In prefill the per-layer host
      decision runs while the mixer computes, so the host wait overlaps the mixer.
    - **Workspace.** The experts' workspace stays reserved until the wait, so the mixer's workspace is planned past it
      (Qwen4's shared-expert scoped workspace already sits "past every buffer", `forward.cpp:2978-2982`).
    - **Events.** The fork and join events are audited against the mixer's own side-stream work.
  - **Commit points** (traced on Qwen4; the new Program keeps the same contracts):
    - The expert cache changes only between rounds, and stale placement changes no bits.
    - A dropped round returns its landing reservations (`before_round`).
    - Cancellation abandons the lane's KV and GDP state with the lane.
    - Replay re-prefills from the prefix cache; pause refuses mid-transaction.
    - A capture records without executing.
    - A verify round reads the live recurrent state and commits only the accepted columns through the fold.

    A pre-mixer route writes only staging and landing frames, never KV, index keys or GDP state.
  - **Gate.** An event-trace fixture covers held, cold and already-ready frames, capture and replay, and injected
    failure, checking that every fork join is consumed before the round ends. True overlap is traced on one
    representative cold round with Nsight Systems, not inferred from asynchronous API calls.
- **Engine glue.** `src/runtime/engine/mistral5_instance.{h,cpp}`, plus `model_instance`, `model_shelf`, the registry
  entry, the option table rows, `serve_options`, CLI and the launcher's family classification.
  - Startup goes through `instance_common.h`.
  - The Program compiles against `runtime::EngineProgramContract` from the first commit (playbook §4.2).
- **Ops.** New Ops live beside the Op they extend (`src/ops/linear_attention/gated_delta_net/`, `src/ops/qsa/`,
  `src/ops/offloaded_sparse_moe/`, `src/ops/linear/`). The new elementwise ones go in a small
  `src/ops/wide_residual/`. No model-named Op directory.
- **Keyed by geometry and residency, never by architecture.** These must be keyed on geometry rather than the
  architecture: the fast-path registry rows (hidden 3,072), `call_route_fraction = top_k / experts`, screen widths,
  `--vision-offload auto`, the prefill chunk default and the launcher rules. Grep for literals at Phase 3 (playbook
  §4.1).

### 5.2 Per-token dataflow (decode, one column; prefill has T columns)

```text
embed (BF16 row, host) → 3 BF16 streams [3, 3072]
boundary kernel: (no write) → read_att → RMSNorm → x_att ; [MoE block] read_sc → RMSNorm → x_sc
block b (GDP, MoE):
  expert stream:  router+latent-down(x_sc) → top-10 → dispatch / miss service (CPU, link)        ┐ D10
  main stream:    GDP parent(x_att) → conv → 3-step recurrence → gate·norm → wo → U_mix           │
                  boundary: write(U_mix) → read_ffn → RMSNorm → x_ffn                              │
                  shared expert(x_ffn) ──┐                                                         │
                  experts w1→ReLU²→w2 (latent) → Σ → RMSNorm(768) → latent-up ┘ (joins here) ◄─────┘
                  boundary: write(shared + routed) → next block's reads → RMSNorm
block b (sparse MQA, MoE): parent(x_att) → q, k, v ; LayerNorm(x_att) → wq_b → index q ; index k|w(x_att)
                  → KV + index-key write → index score + exact top-2048 → attention (≤ 2,048 keys) → wo → U_mix
block b (GDP, dense FFN): … → x_ffn → w1 → ReLU² → w2 → write
final boundary: readout Σσ(r̂)X → RMSNorm → head (FP32 logits) → sampler; MTP drafts from the final hidden
```

---

## 6. Artifacts and recipes (D3, D4)

### 6.1 One artifact, three weight sets

**Effective selection (2026-12-19).** The table names three
explicit sets. Leaving the flag unset chooses `served` for
ordinary and reference runs, `exact` for lossless. In earlier
measurements and estimates `default` denotes D4 (MXFP8 + Q8).

- **Built (2026-12-19, Codex)** — `c8bffd1bc`. O3 fallback after
  the failed paired screen (§14.4). Omitting the set now gives
  `served` in ordinary, scoring, benchmark and reference runs,
  `exact` in lossless. D3's explicit `--weights default` still
  means the experimental MXFP8 + Q8 set. The implicit choice
  changes reproducible outputs across builds. This trades 2.53
  GiB of device memory and throughput for retaining the unscaled
  matrices in BF16. It does not certify the rest of the route.
  - Files `include/infernix/types.h`,
    `src/{runtime/engine/mistral5_instance,serve/serve_options}.cpp`,
    `apps/{cli/options,perplexity/main}.cpp`,
    `apps/launcher/{web/src/pages/configure/options.ts,assets/index.html.gz}`,
    `bench/{inference/infernix_bench_support.{cpp,h},README.md}`,
    `tests/models/mistral5/{serve_real.py,test_engine_real.cpp,
    test_generation_real.cpp,test_prefill_real.cpp}`,
    `docs/{README,cli,serving,perplexity,launcher}.md`. Select
    automatic K1 (§12) and try up to 4096 prefill for C1 INT8
    served as for D4 under the same memory check. Larger explicit
    chunks still require D4. Benchmark defaults use Engine policy.
  - Windows MSVC Release CUDA 13.4 RTX 5090, i9-13900K.
    `npm.cmd --prefix apps/launcher/web run build` passed, 877132 B
    bundle. Node module.register deprecation and missing licence
    files for some dependencies reported. `build_native_target.bat
    infernix-certify infernix-perplexity infernix-serve infernix
    infernix_bench infernix_mistral5_chain_real_test
    infernix_mistral5_prefill_real_test infernix_mistral5_generation_real_test
    infernix_mistral5_engine_real_test infernix_mistral5_logits_real_test
    infernix_option_matrix_test infernix_launcher_test
    infernix_serve_options_test` passed with the §11 fork and
    §9.9 screen Ops. Last three test executables passed.
    `INFERNIX_TEST_MISTRAL5_SLICE=m1.infernix
    infernix_mistral5_logits_real_test` passed 17 × 262144 served
    scores including the direct tie cases, 4456102 changed on
    BF16 narrowing. §11's `served-auto-1` confirmation passed
    matching plain and drafted results.
  - With `INFERNIX_TEST_MISTRAL5_FULL=<full>` for all below.
    Python 3.11 `-B -m py_compile tests/models/mistral5/serve_real.py`
    and `-B tests/models/mistral5/serve_real.py <infernix-serve.exe>`
    passed. Implicit and served plan conversions identical
    (2466250752 → 1271660544 bytes), explicit D4 8266973184 →
    4353294336, exact none. Constrained response matched eight
    streamed events. `infernix_mistral5_generation_real_test` passed
    concurrent draws and teacher forcing, page crossing, nonfinite
    recovery and cancellation. 7394 frames, 1007/2555 first and
    2221/2555 repeat hits. At 382 frames 6800 promotions, 23748
    hits, four eight-row rounds, no preemption or remaining pages.
  - `infernix_mistral5_engine_real_test` passed first-target scoring,
    plans and readouts. Implicit chunk 2/5 and served equal
    logits, hidden states and logprobs. Mutating to D4 changed
    scores. Largest score vs full-logit normalization error
    8.63e−7 across the runs. Actual weight bytes served
    7191212032, D4 4472123392, exact 8385802240. Lossless split
    and forced decode passed. Lossless FP8, D4, served and draft
    mutations refused.
  - `INFERNIX_TEST_MISTRAL5_CORPUS=r1-4096.ids
    infernix_mistral5_prefill_real_test` passed on prompts of
    2047 and 4096 tokens, three forced steps each. Zero differing
    words out of 1572864 for each chunk 128/512/1024/2048/4096
    vs 128. The automatic chunk resolved to 4096. Increasing
    headroom to force the smaller plan retained a feasible
    automatic choice and rejected fixed 4096. No source fault
    injected here. Full timing sweep, 16K served qualification,
    activation/KV controls and all 64 IQS windows still open.
    `git diff --cached --check`, tables and local links passed.

| Object | Stored | `--weights default` (8-bit) | `--weights served` (Mistral's serving set) | `--weights exact` (as stored; `--lossless` always) |
|---|---|---|---|---|
| Routed experts (trunk) | MXFP4 records, byte for byte (47.9 GB) | unchanged | unchanged | unchanged |
| Scaled dense matrices of the trunk (1.23B: attention q/k/v/o, indexer `wq_b`, shared experts, dense FFNs; the MTP's are in its drafting rows below) | BF16 + BF16 scale words (the F32 powers of two converted exactly; each Use's `weight_scale` auxiliary) | `fp8_e4m3fn_g32_e8m0` with the stored scales (the reference's bytes) | the same MXFP8 | BF16 (`bf16_p12` where the op bench wins) |
| Unscaled dense matrices (2.10B: GDP q/k/v/z/o, latent down/up) | BF16 | `q8_g32_fp16` (`grouped_absmax`, the canonical encoder, tensor-formats §7) | BF16 (`bf16_p12` where it wins) | BF16 (`bf16_p12` where it wins) |
| Head [262,144, 3,072] | BF16 | `q8_g32_fp16` (Flash-Next Dense8's 8-bit head cost ΔNLL +0.0004 ± 0.0002) | BF16 (the reference's FP32-accumulated BF16 head) | BF16 (`bf16_p12`) |
| Router, GDP β/decay rows, indexer `wk`/`weights_proj`, norms, conv taps, `A_log`, `dt_bias` | BF16 / F32 | unchanged | unchanged | unchanged |
| Embedding | BF16 (1.6 GB) | BF16 in pinned host memory (offloaded-expert artifacts always read it there); a Q8 embedding (−0.8 GB RAM) is a probe item (O11) | BF16, host | BF16, host |
| Vision tower (30 layers, merger, adapter, `pre_mm_projector_norm`) | BF16, bit-exact (3.34 GB) | BF16, offloaded to pinned RAM and streamed per encode window (`--vision-offload auto`, as Qwen4) | the same | the same |
| **Speculation and screening resources** (proposal semantics in §12, target screen qualification in §9.9) | | | | |
| MTP dense projections (79M parameters) | Starting form `q8_g32_fp16` (≈ 82 MB), re-quantized at conversion as Flash-Next's and the 35B's MTP projections are (`_flash_next_drafter`): `mtp_linear`, attention q/k/v/o, indexer `wq_b`/`wk`, shared expert w1/w2, latent down/up. The router, the 4-row indexer `weights_proj` and the norms stay BF16 (≈ 3 MB), as every Infernix drafter keeps its router. The uploaded form is the winner of the pre-upload trial (§9.12) | bound for drafting | the same | the same |
| MTP routed experts (512 × 6.29M = 3.22B parameters) | `q2_g64_fp16` with MSE-chosen group scales (`grouped_mse`), re-quantized at conversion from their exact MXFP4 values: ≈ 0.91 GB against 1.71 GB as stored. Flash-Next's FP8 and GGUF recipes store their MTP experts this way (`_flash_next_drafter(..., experts=Q2)`). Small enough to stay VRAM-resident, so drafting never waits on the link. Near-dead rows (~2⁻⁶⁰) can fall below the FP16 scale range. The trial measures any resulting acceptance loss | bound for drafting | the same | the same |
| (not stored) | The MTP block's source bytes: 158 MB BF16 and 1.71 GB MXFP4. Like every other Infernix artifact's drafter, the block is stored only in its drafting forms; another drafter precision is a component rebuild (`--rebuild-component mtp=`, §6.2) from the source checkpoint | – | – | – |
| Proposal head (`--lm-head-draft`) | `proposal/head` `q4_g64_fp16` (`grouped_absmax`) over the 131,072 most frequent tekken tokens, specials forced in (≈ 214 MB), and `proposal/token_ids` int32; written at conversion by `add_official_proposal` from a **tekken** frequency ranking (the shipped ranking counts are Qwen-vocabulary) | bound when drafting | the same | the same |
| 2-bit head screens | `screen/output_head` `q2_g64_fp16` `row_split_k128_v1` (≈ 226 MB) and `screen/proposal_head` (≈ 113 MB), written at conversion (`--screen-heads`, `tools/convert/screen.py`) | bound where `screened-lm-head` runs; `--no-head-screens` drops them | the same | the same |
| Tokenizer, settings | `tekken.json` resources, the tekken rank table (joined bytes from `token_bytes`, §15), the v15 encoder resources, `model_settings_builder` | – | – | – |

Sizes [M + E]:
- **Artifact:** ≈ 62.8 GB: the checkpoint's bytes without the MTP block's source (−1.87 GB), plus ≈ 1.5 GB of drafting
  resources.
- **Drafting VRAM:** ≈ 1.5 GB, all resident: Q8 MTP projections with the BF16 router ≈ 86 MB, Q2 MTP experts
  ≈ 906 MB, proposal head ≈ 214 MB, screens ≈ 339 MB. The MTP block is ≈ 0.99 GB, against 1.87 GB as published.
  - Compare MXFP4 MTP experts behind the drafter pool: 1.71 GB of pinned RAM plus 0.43-0.86 GB of device slots at the
    128-256 slots measured on earlier models. Every slot miss would cost ~121 µs of link time per expert during a
    draft step.
- **Dense VRAM:**

  | Weight set | Dense | Head | Total |
  |---|---:|---:|---:|
  | `default` | 3.62 GB | 0.86 GB | 4.48 GB |
  | `served` | 5.59 GB | 1.61 GB | 7.20 GB |
  | `exact` | 6.77 GB | 1.61 GB | 8.38 GB |

**Activation permissions (Uses).** The converter derives each scaled projection's `AllowA8` Use from the checkpoint's
`quantization` block (`qformat_act` E4M3, `qscheme_act` BLOCK 1×32, `qdynamic_act`, `use_ue8m0_for_qscales`).
The recipe gives the routed text banks `AllowA4` for the explicit D5 prompt trial. This permission includes MXFP8.
The design reference still uses MXFP8 expert inputs by default (§14.3). A bank declaring only `AllowA8` is sufficient
for that reference and native A8, insufficient for A4. Every other tensor is `A16Only`.

- **Built (2026-12-19, Codex)** — `dc95cfe25` (D5 claim
  `9b5022d07`). `tools/convert/{mistral5,verify_mistral5}.py`
  and `tests/convert/test_mistral5_convert.py`. Record permission
  for the explicit W4A4 trial on every text expert bank.
  Count the permitted banks separately in verification.
  No change to the MXFP4 import or MTP activation policies.
  - Windows i9-13900K, Python 3.11.15, CUDA hidden, OMP,
    MKL and OpenBLAS one thread, pytest plugin autoload off.
    `python -B -m py_compile` on the three files passed.
    `python -B -m pytest -p no:cacheprovider -q
    tests/convert/test_mistral5_convert.py --tb=short`
    first 18 passed, 36 failed in the restricted temporary
    directory (WinError 5 on the writer's hard-link test).
    Same commands with normal temporary file access passed,
    54/54 in 8.35 s. Includes checking every tiny expert
    Use, altered bank data, retained component checks, bad
    load forms and changed head inputs. No additional fault
    injections. Existing artifacts untouched. Full text
    rebuild and GPU execution still pending.
  - §9.8 assembler gate passed on the same host with release
    CUDA 13.4 `ptxas -arch=sm_120a -v expert-k64-1.ptx
    -o expert-k64-1.cubin`. Minimal PTX 8.8 global-load,
    `kind::mxf4.block_scale.scale_vec::2X.m16n8k64` E2M1
    × E2M1 with UE8M0, store. 18 registers, zero spills.
    Python 3.11 `-B -` independent packing check against
    ceil(log2(peak/6)) over 32640 finite BF16 magnitudes
    and scalar dot over 2000 seeded K64 pairs passed.
    Replacing >64 by ≥64 changed 253 scales. Swapping K32
    groups changed 998/1000 first-row sums. GPU outputs require
    a separate check. Links, tables and
    `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — Full-size check of
  `dc95cfe25`, same files as above. Windows i9-13900K
  Python 3.11.15, CUDA hidden, OMP and MKL 6, OpenBLAS 1.
  `python -B -m tools.convert --model <checkpoint> --recipe
  mistral5_nano --components text,mtp,vision --device cpu
  --rebuild-component text=<full> --out nano-a4-1.infernix`
  passed. 198.8 s reported. 904 rebuilt objects (28 MXFP4
  banks, 848 BF16, 28 FP32), readback of retained objects
  passed. Two files, 62353999104 B.
  - `python -B -m tools.convert.verify_mistral5 --model
    <checkpoint> --artifact nano-a4-1.infernix --report
    nano-a4-1-verification.json` passed in 151.4 s. Exact
    words on 1346 direct tensors and every bank, all 28
    expert Uses permit MXFP4. 104 MXFP8 scale planes, 218
    canonical Q8 Uses, 322 as stored, 1037 A16 MTP Uses.
    1035 draft matrices, largest relative L2 .0088 Q8
    and .366 Q2. No unconverted inputs. Inherited MTP
    encoding version is null on this original artifact.
    Rebuild MTP with a version record for the §9.12 trial.
    No faults injected or arithmetic acceptance here.
    Local links, tables and `git diff --cached --check` passed.

### 6.2 Converter (`tools/convert/mistral5.py`, recipe `mistral5_nano`)

- **Built (2026-12-19, Codex)** — `5ec26b9ac`,
  `tools/convert/{__main__,rebuild,verify_mistral5}.py`,
  `tests/convert/test_mistral5_convert.py`, `docs/weight-conversion.md`.
  `--rebuild-heads ARTIFACT` adds or replaces proposal and
  screen resources while copying the existing MTP and trunk.
  Compare source head bytes to the retained target before writing.
  Verify each copied tensor after writing. The independent verifier
  checks map extent, validity, specials, mapped Q4 nibbles and
  FP16 scales exactly, Q2 output rows against the checkpoint
  (relative L2 ≤ .75) and mapped Q2 screen planes byte for byte.
  - Windows i9-13900K Python 3.11.15. `-B -m py_compile
    tools/convert/__main__.py tools/convert/rebuild.py
    tools/convert/verify_mistral5.py tests/convert/test_mistral5_convert.py`
    passed. `CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1
    MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -B -m pytest -p
    no:cacheprovider -q tests/convert/test_mistral5_convert.py
    -k proposal --tb=short` initially 4 passed, 1 failed. Test
    wrote at a logical offset, missing the intended mutation.
    Added the file header length. After adding rebuild support
    the same command without `-k proposal` passed 54/54 in
    5.02 s. Duplicate ID, Q4 code flip, zeroed output screen
    row, changed proposal screen, stale source and attempted
    removal rejected. Fresh vs rebuilt tiny proposal + screens
    equal on all objects, bindings and Uses. A 16→32-row change
    retained the MTP digests. Links and `git diff --cached --check`
    passed. Full-size verification and inference still pending.

- **Built (2026-12-19, Codex)** — Full-size `5ec26b9ac`
  rebuild on Windows, i9-13900K, Python 3.11.15 with CUDA
  hidden and six CPU threads. `python -B -m tools.convert --model
  <checkpoint> --recipe mistral5_nano --components text,mtp,vision
  --device cpu --proposal --ranking tekken-rank-1/ranking.train.counts.i64
  --proposal-rows 131072 --rebuild-heads <full> --out
  nano-indexed-1.infernix` passed including kept-object readback.
  The 128.69 s in the report excludes final digest verification,
  elapsed command 223 s. Two new objects, 214433792 B total
  (Q4 G64 proposal + INT32 map). Total across both parts
  62568420608 B. Existing target and MTP bytes retained, no
  screens in this trial. Training counts and overlap exclusions
  in §9.12. No mutation of either artifact.
  - Same environment `python -B -m tools.convert.verify_mistral5
    --model <checkpoint> --artifact nano-indexed-1.infernix
    --report nano-indexed-1-verification.json` passed in 264.7 s.
    All 131072 mapped rows exact on Q4 codes and FP16 scales,
    1346 direct tensors, 28 MXFP4 banks, 1035 MTP matrices,
    104 stored MXFP8 scale planes, 218 Q8 Uses, 322 as stored
    and 1038 A16 drafter Uses. No checkpoint tensors unconverted.
    Worst relative draft errors Q8 .0088, Q2 .366. Encoding
    revision remains null as in the original legacy MTP payload.
    No inference claim. Local links, tables and
    `git diff --cached --check` passed.

- **Built (2026-12-18, Codex)** — `9e611be8d`, `tools/convert/verify_mistral5.py`
  and `tests/convert/test_mistral5_convert.py`. The independent checker reads
  one padded record at a time across artifact parts. It compares the four source
  planes for that expert and reports the exact checkpoint key. See also §25.3 item 6.
  - Windows, CPU-only Python 3.11.15, tiny synthetic safetensors.
    `$env:CUDA_VISIBLE_DEVICES='-1';$env:OMP_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1';E:\Infernix\.local\venv311-cuda\Scripts\python.exe -B -m pytest -p no:cacheprovider -q tests/convert/test_mistral5_convert.py -k "bounds_bank_reads or independent_verifier or refuses_swapped_mtp"`.
    All nine initially failed with WinError 5 creating the publication hard link
    in the sandbox. The same command outside the sandbox passed 9, deselected 44.
    Checked every read against the record stride, corrupted the last down scale,
    changed codes and scales and swapped MTP experts. All detected. Scoped
    `git diff --check`, `git diff --cached --check` and PowerShell local link,
    anchor and table checks passed.
  - No full-bank timing or peak memory measurement. This bounds the native bank
    decoder, not the verifier's separate MTP parent cache.

**Status 2026-12-18:**
- **Text, MTP and vision, converted and verified on the downloaded checkpoint** (`python -m tools.convert --model
  <checkpoint> --recipe mistral5_nano --components text,mtp,vision --device cpu`, 49.6 min on a CPU shared with a
  peer's builds, of which the 1,024 Q2 MTP expert matrices take most): 1,220 objects in 2 files, 62.4 GB. The
  independent verifier (`python -m tools.convert.verify_mistral5`, its own reader and inverse of every name, 3.5 min)
  finds, with no checkpoint tensor left unconverted:
  - 1,346 tensors bit for bit (the 1,056 text parameters, the MTP's 14 BF16 tensors, the tower's 276);
  - all 28 banks' codes and scale words exact;
  - the 1,035 MTP drafting matrices each within its format's error of its own source (largest 0.0088 for Q8,
    0.366 for Q2; none near-dead);
  - every Use as designed: 104 MXFP8 with exact scale planes, 218 Q8 (the head's text and MTP Uses among them), 322
    as stored, 1,037 A16-only MTP Uses.

  An earlier text-only conversion (2026-12-17, 58.0 GB, 5.5 min on an idle CPU) predated the O1 name fix and is
  deleted.
- **MTP component** (`--components text,mtp`): the 25 dense tensors as stored, then the owner's starting drafting
  forms: 11 projections `q8_g32_fp16` (`grouped_absmax`), the router and the indexer's head weights BF16, and the 512
  experts `q2_g64_fp16` (`grouped_mse` over their exact MXFP4 values), +0.99 GB prepared. Converted and verified on a
  tiny checkpoint; the verifier decodes each drafting matrix from its own rows against its own source (§25.2 item 6,
  `445b67a6d`).
  - **A scaled projection's words are its weights (checked 2026-12-18 on the real drafter).** The eight scaled
    projections' block maxima span 5e-19 to 5.7, nowhere in E4M3's (224, 448], and their `qscale_weight` spans 2⁻⁶⁹
    to 2⁻⁶ (words 58-121), equal to 2^⌈log₂(amax/448)⌉ of the block's words on all 2,260,992 blocks
    (`.local/nemochonk/scripts/check_mtp_qscales.py`; §3.3 found the same in the trunk): the scale is the step
    MXFP8 would quantize the words with. The drafting forms therefore quantize the words, as built. `58f85a791`
    multiplied the scales in, on the opposite reading, and is reverted; its tiny fixture's random scales could not
    tell. The BF16 control test now pins the stem's words (it fails on that commit's code). The real artifact's
    drafter and its verification stand.
- **Vision component** (`--components text,...,vision`): the Pixtral tower's 276 tensors bit for bit under
  `vision/` (q|k|v and SwiGLU gate|up grouped), the patch convolution as its [2048, 588] matrix (the same bytes), and a
  `pixtral` config carrying `params.json`'s `vision_encoder` (refused unless the patch merger, pre-projector norm,
  bias-free GELU-tanh adapter, 3 channels and 2 x 2 merge the design implements). Converted and verified on a tiny
  checkpoint.
- **Drafting resources and component operations.**
  - **Built (2026-12-18, Claude):** `--screen-heads`, `--proposal`, `--mtp-forms`, `--refresh` and
    `--rebuild-component` for this family (`tools/convert/{screen,proposal,mistral5,rebuild,__main__}.py`).
    - `--proposal` requires the `mtp` component (the head's only reader) and a `--ranking` bound to the
      checkpoint's `tekken.json` (`python -m tools.freq_corpus.bind_ranking --tokenizer tekken.json`). As in every
      family since RX-746, the converter refuses a ranking bound to another vocabulary, the default Qwen one
      included, so a real conversion waits for the measured ranking. The vocabulary fingerprint reads `tekken.json`
      as the engine spells it (special tokens by name, an unnamed rank as `<SPECIAL_rank>`); on the real file it is
      `e77ef0a2f97c2297`, which mistral-common's spelling gives too (the tokenizer golden records it). A ranking
      row spans the LM head's rows, which is `vocab_size` in every family.
    - `--screen-heads` stores both screens at width 3,072; the engine reads none until `screened_head_width` takes
      3,072 (§9.9).
    - `--mtp-forms projections=FORMAT,experts=FORMAT` sets the trial's forms in any conversion: projections `bf16`,
      `q8_g32_fp16`, `q4_g64_fp16` or `q2_g64_fp16` (`grouped_absmax`); experts `bf16` (their exact MXFP4 values)
      or Q4/Q2 with MSE scales. The artifact records its forms (provenance `mtp_forms`), and the verifier judges
      each drafter matrix in its declared form (BF16 exactly). Each form converts and verifies on the tiny
      checkpoint. Not offered yet: NVFP4 projections (the trial table's `nvfp4_mse` A16 row) need 128-row tiles,
      which the tiny drafter lacks, and an NVFP4 decoder in the verifier; the published MXFP4 codes as a bank
      would change the drafter's parameters, which a rebuild keeps.
    - `--rebuild-component mtp=ARTIFACT` (not `mtp=FORMATS`: the formats come from `--mtp-forms`, the artifact is
      the one whose other objects are kept) writes the recipe's directory with every kept object copied from
      ARTIFACT and read back after publishing, and records the forms it holds. It refuses changed component records
      or resources, kept parameters, bindings or Uses that differ (a Use whose input the drafter computes included),
      and objects that mix kept and rebuilt parameters. A Q2-to-Q4 rebuild equals a direct conversion in Q4, object
      for object. Full-size check (2026-12-18, Windows CPU): a same-forms rebuild of the real 62.4 GB artifact's
      drafter took 43 min of work (58 min wall, 15 of them suspended for another session's timed run), copied and
      read back every other object, and wrote its 25 drafter objects byte-identical to the 12-18 conversion's,
      with the same 1,220 objects, bindings and Uses; `verify_mistral5` passed with the original's figures.
    - The report hook: a conversion method may return a report its `produce` fills
      (`PreparedMethod.report`, `pipeline.method_record`), kept in its `methods` entry by convert, refresh and
      rebuild. Each MXFP4 bank records `row_exponent_spread`, every expert's up and down matrix.
  - **Still open:** the measured tekken ranking the proposal head needs, the calibrated expert order (`route_trace`),
    §6.1's tokenizer and settings resources beyond `tekken.json`, and the Linux allowlist entries for the MXFP8
    shapes.

- **Sources.** The consolidated Mistral format, with the pattern-position tensor names mapped to blocks. A later
  HF-format release ("both checkpoints" on the card; the `nemotron_shortcut` naming) gets its own source mapping when
  it exists.
- **MXFP4 import** (`tools/artifact/codecs/mxfp4_expert.py`, **built 2026-12-17**): format `mxfp4_e2m1_g32_e8m0`
  ([tensor formats §3.9](tensor-formats.md#39-mxfp4_e2m1_g32_e8m0)). It holds an exact decoder (the FP64 oracle)
  and a validator: the even element sits in the low nibble, and scale words outside `[3, 246]` are refused. The
  converter refuses a row whose live scales span more than the exact A16 route's int128 bound (90, §9.8), rather
  than trusting a sample. The `.conversion.json` report records each matrix's spread (the bank's
  `row_exponent_spread`, built 2026-12-18).
- **Expert records.** `mxfp4_expert_rg16_v1` ([storage layouts §9.2](storage-layouts.md#92-mxfp4_expert_rg16_v1),
  **built 2026-12-17**, Python and C++): the up matrix then the down matrix of an ungated expert, as 16-row groups of
  272 B units per 32-K block (256 B codes in NVFP4's quad order, 8 quads a unit, then 16 scale bytes). A record is
  3,342,336 B, already a 4 KiB multiple. Layer 5's 512 experts (1.71 GB) round-trip exactly.
- **Scales.** `qscale_weight` F32 powers of two become BF16 words exactly, bound as each Use's `weight_scale`
  auxiliary ([artifact container §8](artifact-container.md#8-use-permissions-and-auxiliary-inputs)). A byte form would
  save ~38 MB of disk but needs a new numeric format, and the words are read only at load. A non-power-of-two or an out-of-range scale
  is refused.
- **Load-time permissions.** Each 8-bit-at-load tensor gets a Use (§6.3). A tensor without one never quantizes at
  load.
- **Calibrated expert order.** It is built from a routing trace (`route_trace`), as for Flash-Next and the 35B FP8
  artifact.
- **Built (2026-12-18, Codex)** — `bc48536f3`, claim `b03a136f6`.
  `src/models/mistral5/program/{calibrated_order.h,calibrated_order.inc,experts.cpp}`,
  `src/runtime/engine/mistral5_instance.cpp`,
  `tests/models/mistral5/test_{prefix_cache,generation,prefill,chain}_real.cpp`,
  `tools/bench/mistral5_drafting.py`, `docs/{cli,serving}.md`.
  Prefer a matching saved state. Otherwise seed half the available
  frames from the trace ranking below on the full geometry. Keep
  `--expert-state off` cold including on the tests of landing from
  an empty cache. No changes to the actual expert payloads.
  - RTX 5090 sm_120a Windows CUDA 13.4.92 MSVC Release, Windows
    venv Python 3.11. With `$py` and `$model` from the next bullet
    and `$base='E:\Infernix\.local\nemochonk\codex-score-1218'`, passed
    ```powershell
    & $py -m py_compile tools/bench/mistral5_drafting.py
    & $py -B -m tools.bench.mistral5_drafting --help
    .\build_native_target.bat infernix_mistral5_prefix_cache_real_test infernix_mistral5_generation_real_test infernix_mistral5_prefill_real_test infernix_mistral5_chain_real_test infernix-serve infernix_bench infernix
    $env:INFERNIX_TEST_MISTRAL5_FULL=$model
    .\build-windows\tests\Release\infernix_mistral5_prefix_cache_real_test.exe
    .\build-windows\tests\Release\infernix_mistral5_generation_real_test.exe
    & $py -B -m tools.bench.mistral5_drafting --serve "$PWD\build-windows\apps\Release\infernix-serve.exe" --artifact $model --out "$base\seed-paired-1" --compare-seed --max-depth 1
    ```
    Saved state 6946 seeds, 3856/3905 hits on first probe (previous
    run without calibration 3905/3905). Corrupt identity rejected
    and 3952 calibrated seeds supplied 1393/3905 hits on the same
    probe. Explicit off 0/3930 with served weights, file untouched.
    SSD reuse 389 tokens, 1 promotion, 0 failures. RAM shrink and
    regrowth, trace, prefix mismatch, cancellation, constraints,
    eight lanes, odd pool, teacher forcing and readout passed.
    Cold landing 1113/2555 hits over the first request plus 1442
    landings, repeat 2555/2555.
  - Greedy C1 INT8, 1024 context, 512 chunk, no prefix reuse,
    same 8 held-out decode-4m inputs × two passes, 128 output
    tokens each (§12). One launch per arm, seeded first K0 and
    cold first K1. No change to the 64 outputs, finish reasons
    or K1 acceptance (407/595 per pass). `$py -B -` using the
    benchmark's `compare` on `{seed-,}k{0,1}.json`, mean request
    TTFT and aggregate rates as in §12. Times exclude startup here.

  | Cold→calibrated | TTFT ms | Prefill tok/s | Decode tok/s | HTTP s |
  | --- | --- | --- | --- | --- |
  | K0 first | 297.34→280.42 | 491.53→521.72 | 132.98→131.65 | 10.026→9.990 |
  | K0 repeat | 282.00→280.89 | 518.84→520.70 | 138.52→138.41 | 9.598→9.610 |
  | K1 first | 310.00→292.53 | 471.68→499.63 | 135.15→133.71 | 10.039→9.985 |
  | K1 repeat | 289.88→287.79 | 504.46→508.12 | 150.16→150.15 | 9.093→9.076 |

  K0/K1 won TTFT 12/13, prefill 11/13, decode 9/10 and wall
  7/10 of 16 apiece. Worst TTFT +9.08/+12.67%, prefill
  −8.24/−11.52%, decode −13.24/−18.71% and wall +5.42/+6.00%.
  First request after readiness 540→413 and 541→417 ms TTFT.
  Readiness cost 12.576→13.395 and 12.753→13.044 s. Including
  startup the 16 requests took 32.200→32.995 and 31.885→32.105 s.
  Retain calibration for first-prompt service latency and prefill,
  with the explicit cold control for startup-sensitive use. No
  decode win in the aggregates or claim for sampled requests.
  Only half-fill tested. More sizing work remains.
- **Built (2026-12-18, Codex)** — `77bf87768`, `3c17e0217`, claim
  `b03a136f6`. `tools/expert_cache_replay/collect_traces.py`
  `--mistral5` sends high or low effort instead of asking Nano
  to disable reasoning. Set top-k 20 explicitly for **both** arms
  so sampled MTP runs on the bounded sampler. This is separate
  from the uncovered full-domain preset (§15). Windows venv
  `python.exe -m py_compile tools/expert_cache_replay/collect_traces.py tests/test_expert_cache_calibrated_order.py`
  and `python.exe -B -m pytest -q tests/test_expert_cache_calibrated_order.py`
  passed before and after specifying top-k (20/20 twice). Preserved
  fixture contents, budgets and domains. DFlash2 arm refused.
  RTX 5090 Release using the Pixtral activation test build.
  ```powershell
  $py='E:\Infernix\.local\venv311-cuda\Scripts\python.exe'
  $data='E:\Infernix\.local\nemochonk\codex-score-1218\calibration-1'
  $model='E:\Infernix\.local\nemochonk\out\mistral5-nano-full-20261218.infernix'
  & $py -B -m tools.expert_cache_replay.collect_traces --mistral5 --serve "$PWD\build-windows\apps\Release\infernix-serve.exe" --artifact $model --out $data --max-new 256 --port 18884 --serve-flags "--kv-capacity auto --no-prefix-reuse --default-thinking-budget 48"
  & $py -B -m tools.expert_cache_replay.calibrated_order --plain "$data\plain.bin" --mtp "$data\mtp.bin" --expect 28,512,10 --max-columns 64 --weights 0.5,0.5,0 --out src/models/mistral5/program/calibrated_order.inc --json "$data\order.json"
  ```
  Passed. Each arm 18 requests + 2 excluded warmups, 7 domains,
  seed 1000+i, INT8 KV, 1 lane, expert state off. Plain 4238
  counted rounds and columns, MTP K1 2580 rounds and 5120 columns.
  Average per-layer top-quarter share 61.5% on these task-weighted
  traces. This measures concentration only.
- **Drafting resources** (§6.1), written at conversion with `--components text,vision,mtp --proposal --screen-heads`
  as the Qwen4 published conversions are:
  - the MTP block re-quantized for drafting, in the forms the pre-upload trial chooses (§9.12). The starting forms
    are `_flash_next_drafter`'s: `q8_g32_fp16` projections and `q2_g64_fp16` experts (`grouped_mse` over their exact
    MXFP4 values). The recipe takes the projection and expert formats as parameters, as `_flash_next_drafter` already
    takes `experts=`. Trial variants change formats, so they are built by a component rebuild, not by `--refresh`
    (below);
  - the proposal head (`add_official_proposal`, 131,072 rows);
  - the 2-bit screens (`tools/convert/screen.py`).

  The proposal shortlist needs a **tekken** token ranking: the frequency corpus (`tools/freq_corpus`) is re-counted
  with the tekken encoder and bound to `tekken.json`. The shipped `ranking.train.counts.i64` counts Qwen-vocabulary
  ids.
- **Vision tower.** Stored BF16, bit-exact, under the vision component.
- **`--refresh mtp=` / `vision=`.** These splice the MTP or vision objects alone, as for the 35B's refreshed MTP heads.
  `--refresh` stays a same-layout operation: `tools/convert/refresh.py:1-11, 165-199` requires every refreshed object
  to keep its id, format, layout and shape, and every parameter its binding and Uses.
- **Component rebuild for format trials (`--rebuild-component mtp=ARTIFACT --mtp-forms ...`, built 2026-12-18).**
  This is a separately named operation for the MTP trial (§9.12):
  - it reconverts one component's objects in new formats and regenerates that component's directory entries,
    bindings, Uses and metadata;
  - it independently validates that the rebuilt component is compatible with the target (hidden size, vocabulary,
    layer count, shared embedding and head);
  - it copies every other object byte for byte and verifies that the trunk, embedding and head digests are unchanged.

  Gates:
  - one cross-format rebuild (Q2 to Q4 experts);
  - one ordinary same-format `--refresh`;
  - a refusal when a shared input or a retained Use would change.
- **Report.** The `.conversion.json` report is written beside the artifact.
- **`--refresh COMPONENTS=ARTIFACT`.** It splices re-published objects; the card's "Preview" makes that likely.

### 6.3 The load-time 8-bit codec (contract change)

- **What changes.** Today `tensor-formats.md:760` says loading never requantizes, and the engine-architecture text gives
  the loader no conversion role. The code already converts in seven places (`--q8-weights`, parent Q8 copies, HC Q8
  repack, `bf16_p12` packing and others). This design makes the conversion a declared, exact contract:
  - **The recipe declares it.** Each tensor's Use may carry load-time permissions: `LoadQ8` (`q8_g32_fp16`,
    `grouped_absmax`) and/or `LoadMxfp8Stored` (`fp8_e4m3fn_g32_e8m0` with the stored scales as its UE8M0 words). In the artifact these are a
    Use's `load_forms` entries `q8_g32_canonical_v1` and `mxfp8_stored_v1` (artifact container §8, built 2026-12-17). The weight set
    (§6.1) picks among the declared permissions; the loader may apply nothing else.
  - **The codecs are exact, canonical and versioned.**
    - **`LoadQ8`** is the converter's canonical `grouped_absmax` (`tools/convert/quantization/groupwise.py:47-67`,
      tensor-formats §7.2):
      - the group maximum divided by 127 in binary64, rounded through binary32 to an FP16 scale;
      - a positive underflow clamped to the smallest FP16 subnormal (2⁻²⁴);
      - a binary32 reciprocal of that scale, then multiply, round to nearest even and clamp ±127;
      - a non-finite input refused.
    - **The existing CUDA encoder is not that codec.** `quantize_bf16_q8_g32` (`src/ops/linear/q8/q8_g32_quantize.cu`,
      lines 31-39 and 49-50) rounds the scale to FP16 without the underflow clamp and divides by the scale.
      - For a group of 32 values all equal to 2⁻³⁰, its scale rounds to zero where the converter stores 2⁻²⁴. Even
        with every code zero, the bytes differ.
      - The load-time codec is therefore a new, versioned kernel (`q8_g32_canonical_v1`) implementing the converter's
        algorithm, with non-finite inputs refused at load.
      - The existing encoder and the Qwen and Inkling routes that use it stay unchanged: no existing route is changed
        just to share code.
    - **`LoadMxfp8Stored`** is `c = e4m3_rn_satfinite(w · 2^(127−e))`, where the multiply by a power of two is exact:
      an MXFP8 form of `canon::mxfp8_group` (`src/ops/common/canonical_math.h:494-545`), versioned the same way.
    - **Checks.** Each codec is compared bit for bit, **scale plane and code plane separately**, with its independent
      Python encoder (`groupwise.py`, and the reference's `quantize_weight_to_mxfp8`):
      - on fixtures: underflow, half ties, signed zero, the largest finite inputs, and refused non-finite inputs;
      - once over every tensor of the artifact, by artifact-wide digest.
  - **The lossless contract is unchanged.**
    - `--lossless` always binds the stored weights (`exact`), as every existing load-time transform is off under it,
      so its output still depends on the request and the artifact alone (AGENTS.md).
    - The 8-bit codes are a declared lossy step of the `default` and `served` sets. `--reference` applies them exactly
      (§14.3), and a fast path's engine error is measured from there.
    - A later codec change may therefore alter `default` and reproducible bits (disclosed, as any precision change)
      but never lossless bits.
  - **Docs to update with the implementation.**
    - `tensor-formats.md` §8.3 (the rule against requantizing at load);
    - `engine-architecture.md` §1.1 (the loader's role);
    - AGENTS.md's ownership line ("the loader validates, uploads and binds the stored representation"), which needs
      the owner's amendment to name recipe-declared load-time forms;
    - `docs/cli.md` (`--weights`).
- **WS4 device encoders built 2026-12-18.** The [Op contract](../../include/infernix/ops/load_weight.h)
  and [CUDA kernels](../../src/ops/linear/load_weight.cu) cover both versioned forms. The existing
  `quantize_bf16_q8_g32` and its callers retain their own arithmetic.
  - Feed contiguous BF16 row tiles on the caller's stream. Each group of four lanes reads 32 weights.
    `q8_g32_canonical_v1` reduces magnitudes as unsigned BF16 words and writes RowSplit with zero K padding.
    `mxfp8_stored_v1` reads the row-major BF16 scale auxiliary, validates the exponent and writes
    G32ScaleRows16 with native paired E4M3 conversion. Keep MXFP8 tile boundaries on multiples of 16 rows.
    Both APIs accept separate destinations so a tile can write directly into both final planes.
  - The loader owns the 32-bit device error word. Clear it before the first tile, order the check after
    all contributing streams and reject the whole load if set. A bad later tile must invalidate the load
    even when earlier tiles succeeded. A non-finite source, invalid MXFP8 scale or Q8 scale overflow sets
    the word. Bad geometry throws before launch. No allocation, synchronization or graph dependency
    is required inside these load-only Ops.
  - **Repeat the checks** from the worktree root with the native build environment and the GPU lock.
    The [test](../../tests/ops/linear/test_load_weight.cpp) covers code and scale planes separately,
    split and unsplit tiles, padding, ties, subnormals, saturation, invalid inputs and guarded outputs.
    The optional [Python fixture](../../tests/ops/linear/load_weight_fixture.py) adds 512 × 3,072 real
    rows from GDP `layers.4.attention.wq` and the complete `layers.5.attention.indexer.wq_b`, checked
    against the converter and ML5's stored-scale expression on CPU.

    ```powershell
    $env:VIRTUAL_ENV = 'E:\Infernix\.local\venv311-cuda'
    .\build_native_target.bat infernix_ops_linear_test
    $source = 'E:\Infernix-Models\sources\NemoChonk-Nano-95B-A7B-Preview'
    $fixture = Join-Path $env:TEMP 'mistral5-load-weight.bin'
    & "$env:VIRTUAL_ENV\Scripts\python.exe" tests/ops/linear/load_weight_fixture.py $source $fixture
    .\build-windows\tests\Release\infernix_ops_linear_test.exe load_weight $fixture
    ```

  - **Passed 2026-12-18**, RTX 5090, Windows Release, CUDA 13.4, `sm_120a`. The command above ran
    the `infernix_load_weight_test` member with the Python 3.11 fixture from checkpoint `9cd610c3`.
    All code and scale bytes matched, both whole and split at row 16. This includes all finite BF16
    inputs at MXFP8 scale one, all legal stored exponents, Q8 positive underflow and rounding ties,
    a 65,537-row padded Q8 matrix and both real samples. Invalid geometry, invalid scales, non-finite
    sources, scale overflow and retaining an earlier tile's error all passed. Each kernel uses 25 registers
    per thread and zero stack, local and shared bytes (`cuobjdump --dump-resource-usage`).
  - **Open.** Loader integration, whole-artifact digests, load cancellation and retry, peak memory, disclosure
    and startup timing remain open. No Engine option or route selects these Ops yet.
- **Mechanism: bounded, per-object staging.** The shared `src/models/q8_weights.{h,cpp}` path (Inkling 2's
  `--q8-weights`) is reused for planning and repointing. It gains the canonical codecs and a bounded staging schedule
  in place of an all-at-once upload.
  - **The all-at-once schedule** would hold the BF16 and 8-bit copies of every converted tensor together: a transient
    peak of 8.27 + 4.35 GB (the converted tensors' BF16 and 8-bit forms), large enough to be tested before the
    loader schedule is fixed.
  - **The design instead streams one object (or one row tile of the head) at a time** through a bounded ring:
    - the source BF16 is read into a pinned bounce buffer;
    - it is uploaded to a device staging slot;
    - it is encoded into its final place in the 8-bit block;
    - the slot is released.

    Only completed outputs are published. A cancelled or failed load releases every slot and the block, and a retry
    starts clean.
  - **Transient peak** is about the 8-bit block plus two staging slots of the largest tile (head tiles of ~0.2 GB),
    under 5 GB, not 12.6 GB.
  - **Exact route.** `--weights exact` and `--lossless` bind the original artifact bytes and never pass through this
    path.
  - **Gates (Phase 5):**
    - peak committed and resident GPU memory measured separately under WDDM;
    - the host and pinned high-water mark;
    - startup to READY;
    - a failed load followed by a retry;
    - the largest head object;
    - a cancellation with work in flight;
    - cold and warm reloads under realistic VRAM headroom.

  The VRAM plan counts the final bytes, and `--plan` reports the transient peak as well. The two-artifact alternative
  is revisited only if a bounded implementation fails these startup or residency gates, not because an all-at-once
  schedule would be too large.
- **Cost [E].**
  - Disk and memory traffic: +3.9 GB of BF16 read (against a stored 8-bit artifact) from E:'s NVMe (+0.5-0.7 s cold, ~0.1 s from the page cache) and
    +0.14 s of upload at 27.6 GB/s.
  - GPU time: ~10-20 ms of conversion (Flash-Next's 48 packing passes took 29 ms).
  - Altogether well under 1 s of a 30-45 s start.
  - **Rejection criterion.** With the bounded staging schedule, any of these switches D3 to two artifacts:
    - more than 2 s added to READY;
    - steady-state VRAM or RAM above a stored 8-bit artifact's;
    - a load peak that fails the gates above;
    - a codec that is not bit-identical to its oracle.

    The converter writes the same bytes with the same Python encoders, so no work is lost.

### 6.4 Disclosure (owner requirement)

- **Built (2026-12-18, Codex)** — `e8ea99202`, claim `99d779b4b`.
  `include/infernix/types.h`, `src/models/mistral5/load/trunk.{h,cpp}`,
  `src/runtime/engine/mistral5_instance.cpp`, `src/serve/plan_report.cpp`,
  `tests/models/mistral5/{test_generation_real.cpp,serve_real.py}`,
  `docs/{README,cli,serving,weight-conversion}.md`. Plan and LoadSummary give the set,
  parent count, MXFP8, Q8 projections and head counts, BF16 and encoded
  bytes without unchanged rows. Added the actual load time for converted
  matrices (including reads and transfers), and the startup explanation.
  Applied the common Engine option checks before family normalization.
  - Windows CPU, `E:\Infernix\.local\venv311-cuda\Scripts\python.exe -m py_compile tests/models/mistral5/serve_real.py`
    passed. With the full model variable empty, `-B tests/models/mistral5/serve_real.py`
    returned 77. `python.exe -B -` in the same 3.11 environment with
    `json.loads(f.read(struct.unpack("<Q", header[8:16])[0]))` on the
    §5.1 artifact (569,312 bytes of JSON), summing the ranges of text
    Uses declaring load forms by unique physical parent, then
    `check_conversion(row, mode)` from `runpy.run_path("tests/models/mistral5/serve_real.py")`.
    Matched the independent dimension formulas. MXFP8 1,233,125,376,
    Q8 projections 2,095,054,848 and Q8 head 805,306,368 parameters.
    Incrementing each of matrix count, BF16 bytes, encoded bytes and
    head count separately was caught for all three sets.
  - Windows 5090 commands in §9.8. The Python smoke now runs
    `infernix-serve.exe $env:INFERNIX_TEST_MISTRAL5_FULL --max-context 256 --kv-capacity auto --max-concurrency 2 --spec off --weights SET --plan FILE`
    for served, exact and default before starting HTTP.
    All fit and passed. BF16 bytes to encoded bytes 2,466,250,752
    to 1,271,660,544 served, zero to zero exact, 8,266,973,184
    to 4,353,294,336 default. The full 5090 window measured wall time
    2.000–2.018 s default and 0.713–0.722 s served. Default misses
    §2's subsecond prediction. These timings include matrix I/O,
    transfer and encoder synchronization.
  - Scoped and staged whitespace, design links, anchors and table widths
    passed. Full-depth qualification, release card and publication pending.

- **Load log, Info.** One line at the point of conversion, for example:

  ```text
  dense weights: converted to 8 bits at load (artifact stores BF16): 1.23B parameters to MXFP8 with the
  checkpoint's own scales, 2.10B parameters and the 0.81B head to int8 with an FP16 scale per 32; 8.27 -> 4.35 GB.
  Start with --weights exact to run every weight exactly as stored (+3.9 GB VRAM), or --weights served for Mistral's serving set.
  ```

- **`LoadSummary`.** It gets `weights_converted_at_load` (counts, bytes before and after, seconds), and the instance
  summary line shows the weight forms. `--plan` JSON shows the same.
- **Documents.** The model guide and model card say it in their first section, with the `--weights exact` and
  `--weights served` commands. The launcher offers the three weight sets with their VRAM differences.

### 6.5 Downloads and inputs

| Input | Size | Destination | State |
|---|---|---|---|
| Checkpoint (4 shards, `params.json`, `tekken.json`, card, licence) | 63.3 GB | `E:\Infernix-Models\sources\NemoChonk-Nano-95B-A7B-Preview` (E: has 1.2 TB free; D: is 99 % full) | **downloaded** 2026-12-17 at revision `9cd610c3f4de49ebdaed5ca745acee74757713d6`; the shard sizes match the repository's, and the spike slices rebuilt from it reproduce their SHA-256 (`tools/mistral5/reference/README.md`) |
| Development artifact | 62.4 GB | `E:\Infernix\.local\nemochonk\out\mistral5-nano-full-20261218.infernix` and its second part | Text, MTP and vision verified (§6.2). The ≈ 62.8 GB estimate in §6.1 includes planned drafting resources |
| mistral-common ≥ 2.0.0rc1 for goldens | small | installed with the fork in WSL; the Python 3.11 test environment (`.local/venv311-cuda`) when a Windows test needs it | installed in WSL; the version is recorded with the goldens |
| The fork in WSL Ubuntu (precompiled wheel `5443de9e…`, no build) with its Python dependencies, for R1 and its spike (§14.4) | 8.4 GB | the WSL Ubuntu disk (`~/nemochonk/venv`) | **installed** 2026-12-17; the spike ran on range-read weights (§14.4) |
| Already local | `params.json`, the index, all four shard headers, `tekken.json`, the card, the licence, the fork's source (shallow clone) | `.local/nemochonk/checkpoint-meta/`, `.local/nemochonk/fork-src/` | done |

---

## 7. Memory plan (RTX 5090, 96 GB RAM)

### 7.1 VRAM (default load) [E]

| Item | GiB |
|---|---:|
| Dense weights (MXFP8 + Q8 + small BF16) | 3.37 |
| Head (Q8) | 0.80 |
| Drafting: MTP projections (≈ 86 MB), Q2 MTP experts (≈ 906 MB), Q4 proposal head (≈ 214 MB), 2-bit screens (≈ 339 MB); the MTP's KV is in the KV row | ~1.44 |
| KV and index payload at 256 Ki tokens in one lane, INT8 trunk and BF16 MTP (§13) | 1.57 |
| GDP state + conv history: 27 MiB a lane; device prefix snapshots | ~0.3-0.5 |
| Workspaces: prompt chunk 16,384 (the expert h rows at I = 4,096 dominate, §9.8), graphs, cuBLAS-free scratch | ~2.5-3.5 |
| WDDM and driver reserve | ~1.0 |
| **VRAM expert cache (target budget)** | **18–20** |

There are 28 × 512 = 14,336 trunk records of 3,342,336 B each, or 44.625 GiB in total.
At that stride, 18–20 GiB holds at most 5,782–6,425 whole records (40.3–44.8 %). This is a storage ceiling.
Report usable frames after alignment, reservations and temporary loans separately from the measured hit rate.
Relative to `default`, the unpacked weight estimates in §6.1 cost another 2.53 GiB for `served` and 3.63 GiB
for `exact`. Recompute the frame count from the resolved layouts, including any `bf16_p12` selection.

**One capacity ledger (adopted from §25.1 item 1).** Every byte is charged once. The MTP's KV and index plane (1,156 B
a token in BF16: 289 MiB at 256 Ki tokens, 1,156 MiB at 1 Mi) sits in the KV row with the trunk's, page by page, and
never in the drafting row or a snapshot copy (§13). Fixed draft weights, screens, workspaces, graph allocations and
bounded snapshots are separate lines. Resolve placement at startup from the consumers in the selected plan.

| Resource | When to reserve it |
|---|---|
| MTP weights, growing KV/index pool, draft workspace and graphs | When MTP can run. Plain-only and n-gram-only plans omit them. An adaptive MTP plan keeps them even on rounds that decode plain |
| Proposal head and token map | Only when the resolved drafter uses that head. `--no-lm-head-draft` releases this budget |
| Proposal screen | Only with a bound proposal head and its screen enabled |
| Output screen | When the target or a drafter uses the screened full head, even if MTP is off. `--no-head-screens` omits both screens |

A shared head has one allocation even when two Uses bind it. Verify these deltas against `--plan` and startup
before assigning the remaining bytes to expert frames. If the plan does not fit, refuse the load or report the revised
plan and resulting frame count. Check actual free device bytes, pinned and committed host bytes and expert
frames at C = 1 and C = 8, 256 Ki and 1 Mi aggregate tokens, with speculation and screens off and on.

### 7.2 RAM

| Item | GB |
|---|---:|
| Expert records (main trunk; the Q2 MTP experts are in VRAM), page-locked | 47.9 |
| Embedding (BF16), page-locked | 1.6 |
| Vision tower when `--vision` (offloaded) | 3.3 |
| OS and processes | ~8-10 |
| Host prefix cache (`--host-context-mib auto`) | the rest, ~25-30 |

The three rounded weight rows total about 52.8 GB with vision and a full RAM mirror. This is a weight subtotal.
Include staging slots, pinned transfer buffers and any pinned cache pages in the peak against the 76.0 GiB
Windows ceiling. Account separately for pageable commitments. Size the host prefix cache from the remaining
budget. With a full mirror, `--expert-ram-mib` below 45,696 MiB requires another tier for the uncovered records.
Only count SSD capacity once the MXFP4 miss path supports it (§9.8).

---

## 8. Performance model

### 8.1 Calibration and per-token bytes [M + E]

The floors use L1: ~1.4 µs + bytes / 1.67 TB/s a kernel.

| Load | Dense | Head | Routed experts (10 × 28) | Total a token | Bandwidth floor |
|---|---:|---:|---:|---:|---:|
| Default (8-bit) | 3.62 GB | 0.86 GB | 0.94 GB | 5.42 GB | 3.25 ms (308 tok/s) |
| `--weights served` | 5.59 GB | 1.61 GB | 0.94 GB | 8.14 GB | 4.87 ms (205 tok/s) |
| `--weights exact` | 6.77 GB | 1.61 GB | 0.94 GB | 9.32 GB | 5.58 ms (179 tok/s) |

- **Dense bytes are the first-order decode lever.** The dense weights are larger than the experts' bytes per token,
  which is why D3/D4 matter more than any expert recipe.
- **Fixed cost [E].**
  - About 6 kernels per GDP block, 7 per sparse-MQA block, 6-7 per MoE stage (part of them on the expert stream) and
    2 for the head: ~440 kernels a token.
  - At 1.5-3 µs of non-bandwidth time each that is ~0.7-1.1 ms. The boundary fusion (D9) and the router+down launch
    (§9.7) are inside this estimate.
- **Fully resident equivalent.** ~4.0-4.4 ms a token, ~230-250 tok/s. The offload misses take it below that (§8.2).

### 8.2 Plain decode with offloaded experts (B1)

- **Flash-Next's numbers.** Flash-Next Dense8 reads ~5.1 GB of dense weights and ~1.32 GB of routed experts a token
  and decodes 110-146 tok/s plain at 88-97 % hits.
- **This model's bytes.** It reads 4.48 GB of dense weights plus head and 0.94 GB of experts (3.34 MB an expert against
  Flash-Next's 2.76 MB).
- **Its advantage.** The shortcut lets the misses of layer L start before layer L's mixer (D10).
- **Prediction.** About 1.15× Flash-Next: 125-165 tok/s [E]. With `--weights exact`: 85-115 tok/s.
- **Head screen.** The head is 16 % of the default load's bytes, so `screened-lm-head` at K 3,072 is the first
  decode fast path to qualify (§14.3).

### 8.3 Prefill (B3) [E]

- **Compute.**
  - 10.3 GFLOP a token of dense and expert matrix work (3.5 of it experts), plus GDP and attention.
  - At ~200-400 TFLOP/s (BF16 or FP8 tensor cores) for dense and ≥ 160 TFLOP/s for the wide expert route (the 122B
    plan's target), a 16K chunk computes in ~0.8-1.3 s.
- **Expert streaming.** At 4K tokens every expert is touched in every layer (≈ 80 columns an expert). The uncached
  ~60 % of 47.9 GB crosses the 27.6 GB/s link in ~1.0 s a pass, which the CPU assist shortens.
  - 16K chunk: ≈ 1.2-1.6 s, i.e. 9-13K tok/s.
  - 4K chunk: ≈ 3-4.5K tok/s. Flash-Next measured 2.2-3.3K and 4.3-11K.
- **GDP chunked recurrence.** ~0.67 ms a layer per 4,096 tokens at 16-step chunks (derived from the measured
  0.87 µs a chunk iteration). That is ~86 ms per 16K over 32 layers: small.
- **Indexer at long context.** Per-token scoring is O(n²): ~6 s per sparse-MQA layer for a 1M-token prompt (§9.5),
  ~48 s over 8 layers, against ~100-200 s of total prefill at that length.

### 8.4 Long-context decode (B4)

The trunk indexer reads 8 × n × 132 B a token: 8.7 MB at 8K, 138 MB at 128K, 1.1 GB at 1M (+0.66 ms a token). Attention
itself reads ≤ 2,048 keys: 16.8 MB in BF16. The KV pool competes with expert frames (§7.1), so long contexts also
lower the hit rate.

### 8.5 Drafted decode (B2)

- **Expert union.** For T independent, uniformly routed columns selecting ten distinct experts each, a layer
  touches `512 × (1 − (502/512)^T)` distinct experts in expectation, or 38.84 at T = 4. Measure the actual union,
  resident hits, CPU jobs and bytes transferred per layer. The union alone cannot predict link traffic.
- **Draft cost.** The MTP block runs one sparse-MQA + MoE block per draft step. Its experts are VRAM-resident
  in `q2_g64` (§9.12): 10 × 1.77 MB = 17.7 MB a draft step, never a link miss.
- **Break-even.** For each workload and concurrency, divide total elapsed decode time by total emitted tokens,
  counting the verified continuation once and excluding rejected drafts. Compare with matched plain decode at
  the same cache temperature. Report per-request p95 as well as aggregate throughput. The 220–320 tok/s
  extrapolation from Flash-Next remains a stretch target (§2 B2).

---

## 9. Kernels and Ops (R2, R3)

**The rule for every Op.**
- **What it ships with.** A production kernel, a whole-wave grid per (B, T), PDL entry and exit, an independent
  FP32/FP64 or exact oracle test at this model's shapes on every route (default, reproducible, lossless), and an op
  bench.
- **Where it comes from.** It is built on the named existing kernel's structure.
- **Targets.** The target is the better of the floor and the nearest Infernix kernel's measured figure (§10, the
  census).
- **Checks.** Shared bytes stated against 101,376 B, a SASS spill check, the PDL pre-wait audit, the TMA fence, and
  route-only code in its own instance (playbook §5).

### 9.0 Precision probe (Phase 2, before integration)

- **Claimed (2026-12-19, Codex)** — Dense W8A8 projection
  kernels for the six Nano MXFP8 shapes. Reuse the existing
  E4M3 activation codec and block-scaled MMA. Keep per-32
  weight and activation exponents, fixed K order and one final
  BF16 cast. Check independently decoded FP64 products, scale
  addressing and tails, repeatability under side traffic and
  column invariance across widths. Measure the entire projection
  including encoding versus A16 at short and prompt widths.
  An explicit A8 route also needs expert math. No automatic
  switch on the strength of a dense microbenchmark.

- **Built (2026-12-19, Codex)** — `1aba53dfa`, claim `d00813c98`.
  `include/infernix/ops/mxfp8_product.h`, `src/ops/linear/{mxfp8/{mxfp8_mma.cu,sources.cmake},
  fp8/fp8_a8_pair_tma_mma.cuh}`, `tests/ops/linear/{test_mxfp8_product.cpp,tests.cmake}`.
  Native block-scaled FP8, FP32 accumulation in K32 order.
  Register fragments to 32 columns. Single-term TMA with 64×64
  tiles to 256 columns, then 128×128. One BF16 cast, no split
  K or internal allocations. Pair kernels retain both terms.
  - Windows RTX 5090, MSVC Release CUDA 13.4.92. `build_native_target.bat
    infernix-serve infernix-certify infernix_bench infernix_ops_linear_test
    infernix_option_matrix_test infernix_mistral5_host_real_test
    infernix_ops_offloaded_moe_test infernix_mistral5_prefill_real_test
    infernix_mistral5_chain_real_test infernix_ops_sampling_test`
    passed. Independent MXFP4 fixture branch-selection failure
    in this window recorded in §9.8. `infernix_ops_linear_test`
    with each member below passed.
  - `mxfp8_activation` including exact products, cancellation,
    extremes, eager and graph, both zero modes. `mxfp8_product`
    then `tma_staging mxfp8_product` on the six geometries below,
    T=1–17,31/32/33,63/64/65,127/128/129,255/256/257,512,4096,16384.
    Independently decoded scale planes and FP64 sums, sampled rows
    and columns including tails. A16 product limits, relative L2
    ≤1/256 and gross error ≤1/256 + peak/128. Worst L2 .002038,
    worst error/peak .003177. Short scale plane refused, swapping
    columns 0 and 32 failed the oracle for each shape. All prefix
    columns identical, input and guards intact, graphs and four
    poisoned repeats with concurrent traffic at 1/33/256/257/512
    identical. `fp8_a8_pair_repeat` also passed all 31 cases
    (27 at 500 eager/125 graph repeats and 4 at 4000/1000).
  - `mxfp8_product --bench` hot reused weights, CUDA graph
    event times, medians of five alternating order comparisons
    in µs. Each measurement averaged 160 iterations below 256,
    32 at 256/512, 5 above. A16/A8 includes activation encoding.
    Widths 1,2,8,16,32,64,256,512,4096,16384. N/K by row.
    - 4608/3072 11.23/18.48, 11.25/18.50, 12.47/19.29, 13.84/20.52, 14.53/24.62, 41.73/18.38, 43.22/26.78, 79.08/42.47, 508.80/280.43, 2000.98/1076.59.
    - 512/3072 8.24/18.45, 8.23/18.46, 8.27/18.49, 10.16/19.32, 10.18/19.72, 8.26/16.44, 12.30/18.54, 22.68/37.14, 78.53/61.98, 310.34/232.84.
    - 4096/3072 10.74/18.47, 10.94/18.50, 12.10/18.90, 14.09/20.57, 14.65/22.57, 41.47/17.94, 43.15/25.12, 78.60/41.15, 503.23/275.93, 1787.89/970.72.
    - 12288/3072 17.51/20.58, 17.00/20.64, 17.50/22.57, 18.65/30.62, 26.53/40.99, 43.10/22.95, 98.47/63.78, 188.46/109.86, 1362.10/706.52, 5201.34/2667.04.
    - 3072/4096 12.14/22.67, 11.65/23.84, 13.42/24.62, 10.17/25.81, 14.38/28.72, 20.55/22.55, 55.70/31.17, 101.82/53.74, 480.43/276.22, 1802.06/1019.14.
    - 3072/12288 27.59/61.80, 27.42/63.00, 30.74/65.56, 22.55/67.90, 34.91/78.34, 53.29/57.64, 155.57/86.63, 294.27/151.97, 1420.51/836.04, 5410.10/3559.08.
  - A8 faster counts out of 30 by width 0,0,0,0,0,15,25,25,30,30.
    Every small width lost (worst 3.0124× time at T16). The 512-row
    projection lost through 512 columns. At 64 only the three
    shapes with N ≥4096 won. 4096 saved 20.1–48.3% and 16384 saved
    24.7–48.8% of time across the individual measurements.
    No end-to-end or quality approval. Keep A8 experimental.
    Local links, tables, `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — `64f4468a2` connects the
  two A8 Ops (`1aba53dfa`, `c0a315713`) to Nano. Explicit
  `--a8-activations` uses the checkpoint scale planes and one
  E4M3 input term per 32 values on sparse-MQA and shared and
  dense FFN products with MXFP8 weights. Routed MXFP4 experts
  use the same activation codec at both boundaries. With exact
  BF16 weights only the expert bank uses it. Require AllowA8
  Uses. Exclude CPU compute on misses, give prefix images and
  the EngineHost model distinct keys, leave MTP weights alone.
  No automatic A8 or automatic speculation on this profile.
  - `src/models/mistral5/{load/{ffn,projection,sparse_mqa,trunk}.{h,cpp},
    execution/{ffn.h,ffn.cpp,projection.h,sparse_mqa.h,sparse_mqa.cpp,trunk.cpp},
    program/cpu_assist.cpp}`, `src/runtime/{contract/option_table.cpp,
    engine/{mistral5_instance.cpp,model_shelf.h,model_shelf.cpp}}`,
    `include/infernix/types.h`, `tests/fixtures/option_matrix.golden.txt`,
    `tests/models/mistral5/test_{host_real,pair_real,prefill_real,sparse_mqa}.cpp`,
    `docs/{cli,serving}.md`, `apps/cli/options.cpp`,
    `src/serve/serve_options.cpp`, `bench/inference/infernix_bench_support.cpp`.
  - Windows RTX 5090 CUDA 13.4 MSVC, §9.0 build above plus
    §11 rebuild as in `de5fc5c33` after help edits.
    `infernix_option_matrix_test` matched. Host command §5.1
    with M1 passed, test temperature now a float, no C4244.
    `--reproducible`, simultaneous A16 and lossless mutations
    with A8 all refused. Switching from A16 to A8 changed the
    scores and forced a fresh binding (1.569 s). Same scores
    with chunk 3 or 8 and shelf hit 0.018 s. Back to A16
    restored the original scores on a cold load (1.576 s).
    Seven-token generation cold/hit 2.301/0.742 s. Precision,
    placement and release regressions passed. §9.8 records the
    unrelated fixture branch failure and fix. Full quality,
    graph and timing checks follow separately. CLI help,
    sparse and pair tests not built in this window. No automatic
    performance or quality qualification. Local links, tables
    and `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — `f0c36a005` selects the
  measured A16 schedule (serialize at ≥16, §11), removes the
  other signal trial and `INFERNIX_TMP_MISTRAL5_MX_NOTIFY`
  from `src/core/temporary_switches.cpp` and
  `src/ops/offloaded_sparse_moe/cuda/{narrow_mxfp4.cuh,nvfp4_pass.cu}`.
  Includes tests of `c0a315713` and `64f4468a2`. Windows MSVC
  Release CUDA 13.4.92 RTX 5090. `build_native_target.bat
  infernix_bench infernix_mistral5_prefill_real_test
  infernix_ops_offloaded_moe_test infernix_mistral5_sparse_mqa_test
  infernix_mistral5_pair_real_test` passed with the pending teacher
  forcing and prefix probe edits. `infernix_mistral5_sparse_mqa_test`
  passed 18 mixer cases including blocked, dense→sparse,
  lossless and verification. No arithmetic mutation here.
  - `infernix_ops_offloaded_moe_test offloaded_moe_mxfp4
    --bench-a8 2 1 2 8 16 64 512 4096` and `--bench` in place
    of `--bench-a8`. Same resident timings as §9.8, A8, A16,
    A16, A8 order. µs per call at the seven widths in order.
    - A16 40.69,60.85,196.90,355.74,1067.42,4426.00,30509.60
      and 40.69,60.89,197.56,355.63,1067.76,4425.43,30501.22.
    - A8 65.73,72.89,159.68,277.15,722.57,1725.32,10835.65
      and 65.81,72.94,159.89,277.42,722.81,1730.45,10857.54.
      Lost at 1/2, up to +61.7%. Won at 8 and above in both.
  - `infernix_bench` as §11 `landing-pp-1`, serial staging
    (overlap unset), using `activation-pp-1`, x=A16, y=add
    `--a8-activations`. One process per arm, K0 y then x,
    K1 x then y, INT8 KV, 4096+128 prompt/output, four
    repetitions each. JSON config checked. Python summed time
    and tokens by phase. Different math, expert work and tokens
    possible. A8 includes GPU misses and 336676864 fewer
    workspace bytes. The comparison is to serial A16. The
    faster A16 staging experiments are reported separately.
  - K0 x/y load 11.31/12.57 s, seeded 3508/3559, frames
    7016/7118. Prefill 1231.28/2092.71 tok/s, 37.34–42.77%
    less time. Decode 133.48/97.60 tok/s, all four slower
    (+34.67–39.89%). Wall sum 17.188/13.119 s, 4/4 improved.
  - K1 x/y load 11.06/10.87 s, seeded 3350/3401, frames
    6700/6801. Prefill 1220.74/2061.02 tok/s, 37.67–42.10%
    less time. Decode 151.27/114.31 tok/s, all four slower
    (+30.01–36.10%). Accepted 46/81 vs 43/84 every time.
    Wall sum 16.865/12.487 s, 4/4 improved.
  - `INFERNIX_TEST_MISTRAL5_FULL=<full> INFERNIX_TEST_MISTRAL5_CORPUS=r1-4096.ids
    INFERNIX_TEST_MISTRAL5_GRAPHS=1 INFERNIX_TEST_MISTRAL5_A8=1
    infernix_mistral5_prefill_real_test` passed cold logits, IDs
    and 11/18 accepted, eager vs graphs. K1 frames 6808 vs
    6807. All steps passed. The shell exited 1 on a duplicated
    finally after GPU release at 02:18:50. Confirmed one logged
    take/release and lock absent. Removed duplicate from local
    driver, rejected nested cleanup and rechecked syntax.
    No automatic A8 given §14.4 drift and slower decode.
    Links, tables and `git diff --cached --check` passed.

| Route class | Candidates (existing kernels instantiated at the new shapes, default tiles) | Measured |
|---|---|---|
| Decode/verify dense, 1-16 columns | Q8 three-stage / stream GEMV (A16); MXFP8 W8A16 GEMV; MXFP8 W8A8 and Q8 one-limb A8 GEMVs (O4's second reading); `bf16_p12` (`--weights exact`) | op time; error against FP64 |
| Dense weight forms (D4(b)) | Q8 against BF16 for the GDP and latent projections, at the `default` and `served` sets | KLD on the short corpus against both references (§14.4) |
| Prompt dense | `q8-dual-int8` (16-bit class), Q8 one-limb A8, MXFP8 W8A16 tensor cores (exact widen), MXFP8 W8A8 (the checkpoint's arithmetic, `kind::mxf8f6f4`), `fp8-a8-pair-block32` | op time at 512/4K/16K; error; chunk-width invariance |
| Experts, decode/verify | exact A16 int8-limb narrow (MXFP4 variant), BF16 narrow tiles | op time; invariance |
| Experts, prompt | BF16 tensor cores (exact widen), MXFP8 × MXFP4 (`mxf8f6f4` e4m3 × e2m1: the reference's arithmetic), W4A4 on an MXFP4 wrapper (`scale_vec::2X`, ue8m0; ptxas probe first) | op time; error; KLD estimate on the short corpus |
| Head | Q8 tensor-core head templated on K (today `kK = 2048`), BF16 `projection_fp32` | op time at 1/8/16 columns |
| Embedding | BF16 against Q8 | KLD (O11) |
| Precision scope (adopted from §24.2 item 5) | At a fixed expert frame count, one change at a time: GDP projections and head Q8 against generated g32 MXFP8; then the latent down and up Q8 against BF16 | KLD and ΔNLL against the same official reference, expert ids and weights, recurrent drift, TPOT; survivors benchmarked with automatic cache sizing |
| KV at 256K (adopted from §24.2 item 5) | Reference-layout FP8 (`fp8-blocked`) against INT8, the same index encoding, the MTP cache's precision fixed | retrieval and quality as well as bytes and decode speed: deployment evidence, not the checkpoint's KV training policy, and no change to the lossless route |

Phase 2 covers shape-level timing and oracle checks on available kernels. Label estimates for missing arithmetic.
Rankings within ~10 % stay provisional through Phase 4 tuning. Record the competing routes and the evidence
needed to choose between them. Corpus KLD, retrieval, recurrent drift and end-to-end timings require the
integrated Engine and the corresponding §14 references. Keep those cells open until Phases 5–6.

### 9.1 GDP chunked prefill (D7)

**In progress (2026-12-18, Claude): WS1, §9.1-9.3.** The GDP recurrent transition (direct and batch-update
forms) comes first, then the parent projection, conv and gate-then-norm, `lossless_gdn`, the records, fold and tree
walk, and the chunked prefill. Files: `src/ops/linear_attention/gated_delta_net`, `src/ops/lossless`, `tests/ops`.

- **Nearest kernels.** `src/ops/linear_attention/gated_delta_net/chunked/` (`launch.h`, `prepare.cuh`,
  `recurrence.cu`):
  - 16-step chunks;
  - an FP16 q/k packet with power-of-two row scales;
  - Gram matrices on `mma_f16` via `ldmatrix`;
  - a forward-substitution solve per value-head warp;
  - the Compensated FP16-pair prediction with FP32 control products (owner-approved 2026-12-05);
  - a producer warp with a 4-stage `cp.async` + mbarrier ring;
  - fused prepare CTAs with release/acquire flags;
  - `movmatrix` accumulator reuse.
- **Changes.**
  - Split `kStateDim` into `kKeyDim = 128` and `kValueDim = 64`: state stride, value and out strides, stripes and
    `value_tile`.
  - Template the step factor to 3, with `g' = [g, 0, 0]` a token and the query read only at the last step.
  - **Chunk choice.** Option A keeps 16-step chunks (the layout is unchanged; tokens straddle chunk boundaries; two
    thirds of readout rows are wasted unless the packet gathers output rows). Option B uses a 48-step super-chunk of
    16 tokens: a 3 × 3-block solve, `solve` as 6 lower-triangular 16 × 16 blocks, `mqk` 16 × 48, Q 16 rows, K 48
    rows. Both are built as prototypes in the first week and `infernix_gated_delta_net_bench --breakdown` decides.
  - Shared memory for B: ~30-33 KB a stage, so 3 stages fit (~90-98 KB). `kStages` goes 4 → 3.
  - Register state is unchanged: the key dim is still 128.
  - Consumer split: DV ∈ {8, 16} re-swept. There are 24 heads × 64/DV stripes on 170 SMs: 192 CTAs at DV = 8.
    It stays at one CTA per SM, as the measured sweep comment advises.
- **Invariance.** Call starts on a multiple of 16 tokens give the same chunk grid as one long call (L23). The existing
  call-split bit test extends to GDP.
- **Lossless.** `src/ops/lossless/lossless_gdn.cu` loops three sub-transitions a token at `kDv = 64` (2 CTAs a head),
  with decay on the first only.

  **Built (2026-12-18, Claude): lossless GDP, its gates and the gate-first norm** (`lossless_gated_delta_product`,
  `lossless_gdp_gates`, `lossless_rmsnorm_gate_first` in `include/infernix/ops/lossless_ops.h`).
  - **Definition.** The reference runs GDP as FLA's gated delta rule over three expanded steps a token (`gdp.py`:
    q zero except on the last step, g zero except on the first, `use_qk_l2norm_in_kernel`, FLA's default scale
    128^-½). The lossless form is the existing lossless gated delta rule's operation sequence over those steps:
    - decay S = fp32(S·exp(g)) once a token (exp(0) = 1 on the other steps is exact, so skipping them changes no bit);
    - three updates with key j, value j and β j, every sum exact;
    - the readout after step 2 only (the zero-q readouts are discarded by the reference).
  - **β stays binary32**, as the reference computes it (`_gates`: `beta_logits.float().sigmoid()`), unlike Qwen's
    BF16 β. g is `lossless_gdn_gates`' g: −fp32(exp(A_log)·softplus(fp32(decay + dt_bias))).
  - **Layouts.** q, k and v are read as row ranges of the convolution's [704·24, T] output (strided columns); the
    state is `gated_delta_product`'s FP32 [128, 64, H] per slot. The gates read the [96, T] gating rows directly.
  - **The gate-first norm** is `RMSNormGated(norm_before_gate=False)`'s native definition in binary32:
    u = fp32(x·silu(z)), the mean of the rounded squares rounded once, r = rsqrt(fp32(m + ε)),
    out = bf16(fp32(fp32(u·r)·w)).
  - **Kernel.** 256 threads a CTA (32 value columns × 8 key slices), 2 CTAs a head, 16 tokens staged a pass
    (47.4 KB of shared memory, two CTAs an SM). It reuses the lossless GDN kernel's exact group sums and norms.
  - **Checks.** `infernix_lossless_ops_test` compares every output bit with `lossless_ops_oracle.py`'s integer
    oracle: gates (24 heads × 9 columns), two sequences of 3 and of 21 tokens from random states (one in place, a
    16-token pass and a partial one), and the norm (120 rows at period 24, one row of values near 2^-70). All
    145,760 outputs are correctly rounded.
  - **Mutants caught**:
    - decay on every step;
    - β rounded to BF16;
    - a head's β logits in reverse step order;
    - one weight row for every head;
    - the norm's mean not divided by 64;
    - the keys' column stride ignored.
  - **What the oracle does not check.** It and the kernels come from the same reading of the fork, so they show
    that the kernels compute this definition, not that it is the reference's. The fork confirms the hand-off into
    the norm: the GDP output is a BF16 tensor (`hidden_states.new_empty`), and `o_norm` has group 64 and the model's
    1e-5. The definition itself is checked against the reference by the R1 layer comparison (§14.4).
  - **Speed is not measured.** The kernel serves `--lossless` only.
  - **Open.**
    - The slots form serves decode and prefill alike. A verification or tree form (per-token states for acceptance)
      comes with the records (§9.2).
    - The Linux build is not checked.
- **Qualification.** `tests/ops/test_gated_delta_net.cpp` with the FP64 oracle `gdn_ref.h` generalised to K/V/steps,
  the Compensated limits (output relative L2 ~2e-3, state 3e-5) and `verify_repeatable`. Bench `--force-chunked
  --breakdown`. The reference's per-token GDP oracle (sibling `test_gdp_kernels.py:60-81`) is reproduced as an
  independent check.

### 9.2 GDP decode, verify, replay records and trees

- **Built (2026-12-19, Codex)** — `5957c4eb7` in
  `src/ops/linear_attention/gated_delta_net/product.cu`,
  `tests/ops/test_gated_delta_product.cpp` and
  `src/core/temporary_switches.cpp`. Removed the GDP block switch.
  Use eight warps per block from 4096 tokens for the 24-head direct
  recurrence to allow more simultaneous expert work. Four warps
  below that on the prompt route. Added a 4097-token direct case.
  Windows RTX 5090, MSVC Release, CUDA 13.4.92, Python 3.11.15.
  The following build passed in 326 s. Shared GPU and build locks
  were held. The guard reported 83083016 KiB free. A later sandboxed
  `Get-CimInstance Win32_OperatingSystem` query was denied, so the
  host memory peak is unknown.

  ```powershell
  .\build_native_target.bat infernix_bench infernix_ops_offloaded_moe_test infernix_ops_recurrent_test infernix_gated_delta_product_bench infernix_mistral5_prefill_real_test infernix-serve infernix infernix-perplexity infernix-certify infernix_bf16_flash_next_sweep
  & "$tests\infernix_ops_recurrent_test.exe" gated_delta_product
  & "$tests\infernix_ops_recurrent_test.exe" gated_delta_product_replay
  .\build-windows\bench\Release\infernix_gated_delta_product_bench.exe --warmup 3 --repeat 15
  ```

  Both tests passed. JS compared cold graph medians with the four-warp
  control in `52a029173`. All 15 direct output/state digests matched.
  For T=1,2,4,7,8,9,15,16,17,32,64,256,1024 the same schedule
  measured −10.98%, +3.27%, +28.32%, 0%, +0.34%, −0.28%, +0.22%,
  +3.88%, +8.35%, 0%, +0.36%, +0.04%, −0.01% in order. Worst at
  T=4 (6.78 → 8.70 µs), cause unresolved. T=4096 and 16384 both
  +11.01% (2523.97 → 2801.79 and 10087.55 → 11198.05 µs).
  Retained for the earlier overlap wins. No new arithmetic fault
  injected. See §11 for the combined results.

- **Built (2026-12-18, Codex)** — `540ec8e92`, `src/models/mistral5/execution/{gdp,trunk}.{h,cpp}`,
  `tests/models/mistral5/{test_gdp_real.cpp,test_trunk_real.cpp}`. A verification
  chain writes QKV to the replay convolution plane, runs read-only convolution
  and records all three recurrence steps. The common all-layer fold applies a
  selected prefix. Commands and machine in §5.1. GDP test passed with Q8
  and BF16 weights. Two physical rows sharing a source, no provisional state
  writes, 0–4 committed inputs versus a direct rerun, cancelled sibling unchanged.
  First and last layer records exercised in the 32-layer layout. A shifted
  acceptance would change the compared convolution history. No compiled
  mutant. Tree selection, masked tails and Engine commit ownership still open.

**Built (2026-12-18, Claude): the recurrent transition, direct and batch-update forms**
(`include/infernix/ops/gated_delta_product.h`, `src/ops/linear_attention/gated_delta_net/product.{cuh,cu}`).
- **Layout.** The kernels read the checkpoint's head-major rows: k [384,H,T], v [192,H,T], beta [3,H,T]. That is how
  the reference model reads them (the fork's `mistral_large5/nvidia/gdp.py` `_split_qkv` and `_beta_logits`, the class
  this `params.json` maps to). The kernels and the test come from the same reading, so the real layer comparison
  (§14) is what confirms it.
- **Structure.** It is built on `recurrent.cuh`'s tile helpers, which are not edited, so Qwen's kernels are untouched:
  `kDvPerWarp` 4, 4 state tiles a head, grid (24, B, 4). One step function (`apply_gdp_step`, explicit FMAs) and one
  sequence loop with per-token hooks serve every GDP form, so the records, fold and tree can reproduce verify's bits.
  Both kernels wait (PDL) before their first read.
- **Qualification** (`infernix_gated_delta_product_test`, RTX 5090, CUDA 13).
  - Against the FP64 oracle `gdn_ref.h` (step-major; the test translates the inputs), every (head, step) distinct:
    T 1-257, seven input patterns, and B 1, 3 and 8 with in-place and moved rows over a 20-slot pool.
  - Output relative L2 at most 2.12e-3 (limit 4.1e-3, the recurrent profile's); state at most 7.5e-7 (limit 1e-5).
  - Call splits (1, 5, 16, 15) and the batch-update form give one call's bits. Slots that are no destination stay
    unchanged, and repeat runs are identical.
  - Mutants caught: decay on every step, reversed steps, step-major keys, readout before the last step, step-major
    betas.
  - The existing GDN, replay-record and record-conv tests and the stack, register and PDL-wait checks pass.
- **Speed** (`infernix_gated_delta_product_bench`, cold L2, one graph a call).
  - Batch update: 5.5 µs at B = 1, 9.6 µs at B = 8. Direct: 1.08 µs a token at T = 1,024.
  - The nearest kernel, GDN's batch update at the Qwen3.5-27B shape, measures 7.4 µs and 16.1 µs; its recurrent
    route takes ~0.97 µs a token for one step.
  - Both GDP forms are latency-bound, well above the state-traffic floor (~0.9 µs a row at 1.79 TB/s).
- **Rejected.** Normalizing all three keys ahead of the steps gives the same bits but was 17 % slower on the direct
  form (T = 64: 85.2 against 73.0 µs).
- **Open.**
  - The `kDvPerWarp = 2` (192-CTA) variant.
  - Loading the state before the PDL wait, as GDN's batch update does: it needs the Program's state-slot writers.
  - The chunked prefill for long T (§9.1).
  - The Linux stack and register allowlists (checked on Windows only).

- **Claimed (2026-12-19, Codex)** — The §16.9 trace measured
  156 ms in direct GDP at 4096. Compare one and two value
  rows per warp against four at Nano's 24 heads. Keep each
  lane's FMA and shuffle order. Check state and output bits,
  direct oracle, replay and graph timings before promotion.

- **Built (2026-12-19, Codex)** — `a5b373bef` adds 1-row
  and 2-row direct GDP warp variants to
  `src/ops/linear_attention/gated_delta_net/product.cuh`
  and compares in `bench/ops/gated_delta_product_bench.cu`.
  Same RTX 5090 build as `a86a29c66` below. The baseline uses
  96 CTAs. The two alternatives launch 384 and 192 CTAs.
  `infernix_gated_delta_product_bench.exe --warmup 3 --repeat 15`
  passed. All 12 widths matched every BF16 output byte and
  every FP32 state byte after one in-place call. Cold L2,
  graph per call, initial state restored. Median/p95 µs.

  | Width | 4 rows (control) | 2 rows | 1 row |
  | --- | --- | --- | --- |
  | 1 | 4.99/5.47 | 4.74/5.47 | 4.70/5.50 |
  | 2 | 5.25/5.47 | 5.44/5.47 | 5.25/5.47 |
  | 4 | 7.26/8.80 | 6.75/7.52 | 6.94/7.52 |
  | 8 | 12.93/13.66 | 11.23/11.62 | 11.42/11.62 |
  | 16 | 21.86/21.86 | 19.14/19.81 | 19.26/19.81 |
  | 17 | 21.28/22.91 | 19.81/20.86 | 19.81/21.86 |
  | 32 | 38.24/38.27 | 34.14/35.39 | 35.55/36.16 |
  | 64 | 72.51/73.09 | 64.32/64.86 | 66.14/66.91 |
  | 256 | 279.94/281.98 | 245.09/247.01 | 247.17/249.22 |
  | 1024 | 1109.38/1113.47 | 970.05/972.16 | 975.94/981.63 |
  | 4096 | 4432.86/4436.58 | 3866.75/3872.58 | 3891.33/3894.91 |
  | 16384 | 17720.45/17726.78 | 15459.94/15466.08 | 15550.46/15562.88 |

  Two rows lost 3.6% at width two and won by 12.8% at
  4096 and 16384. One row tied the width-two median and
  increased p95 slightly at width one. Batch-update and
  gate controls ran unchanged. No performance claim outside
  this direct microbenchmark. `git diff --cached --check`
  passed. No mutation or production change yet. Next check
  fetching adjacent independent input columns together,
  then test the winner against the direct and replay oracles.

- **Built (2026-12-19, Codex)** — `801e65ced`, same two
  files, machine and test data as `a5b373bef`. Compared
  fetching groups of consecutive input columns into registers
  before the first update. State transitions still run in
  sequence. Read the final valid input for unused positions
  and suppress their updates and writes. Ran
  `build_native_target.bat infernix_gated_delta_product_bench`
  then `infernix_gated_delta_product_bench.exe --warmup 3 --repeat 15`.
  All direct outputs and states matched byte for byte.
  Checked the printed FNVs by width too. Cold graph medians
  in µs. Column labels give value rows × input columns.

  | T | Control | 2×1 | 1×1 | 1×2 | 1×4 | 2×2 | 2×4 | 2×8 |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | 1 | 5.28 | 4.74 | 4.96 | 5.02 | 4.9 | 5.47 | 4.93 | 5.47 |
  | 2 | 5.12 | 6.75 | 6.75 | 5.41 | 5.47 | 5.25 | 5.47 | 5.47 |
  | 4 | 7.52 | 8.8 | 9.38 | 7.3 | 6.88 | 7.33 | 6.78 | 7.52 |
  | 8 | 12.9 | 12.93 | 13.34 | 10.88 | 10.85 | 11.26 | 9.41 | 8.8 |
  | 16 | 21.12 | 23.36 | 23.68 | 17.76 | 16.99 | 17.63 | 15.68 | 15.52 |
  | 17 | 21.86 | 25.38 | 25.41 | 19.1 | 17.18 | 19.23 | 17.54 | 15.71 |
  | 32 | 38.02 | 44.38 | 43.62 | 32.1 | 28.22 | 33.38 | 28 | 25.41 |
  | 64 | 72.86 | 84.7 | 82.69 | 60.16 | 52.35 | 60.22 | 52 | 44.42 |
  | 256 | 279.9 | 327.01 | 316.77 | 224.61 | 191.84 | 230.21 | 195.36 | 162.62 |
  | 1024 | 1110.62 | 1296.99 | 1254.62 | 879.23 | 748.19 | 905.82 | 763.26 | 634.21 |
  | 4096 | 4433.25 | 5178.5 | 5002.37 | 3498.14 | 2969.7 | 3606.14 | 3031.17 | 2525.5 |
  | 16384 | 17736.83 | 20708.32 | 20000.93 | 13974.59 | 11849.79 | 14407.81 | 12124.8 | 10093.12 |

  One-column groups with the added boundary arithmetic
  regressed from the prior two-row trial, up to 32% slower
  than control at T=2. No attribution to a particular
  instruction. 2×8 tied at T=4, lost at T=1,2 and won
  every measured T from 8 up. At 4096/16384 its p95
  was 2529.44/10098.24 µs. Keep short calls on the original
  route. No fault mutation, full product timing or
  production promotion in this benchmark commit.
  `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — `9193d00f7` selects 2×8
  direct GDP at 24 heads and T≥8. The shorter and other
  geometries keep four rows. Replaced the trial kernels in
  `src/ops/linear_attention/gated_delta_net/product.{cu,cuh}`
  and `bench/ops/gated_delta_product_bench.cu`, and extended
  `tests/ops/test_gated_delta_product.cpp`. Same Windows 5090
  MSVC 14.52 CUDA 13.4.92. Copied the previous 102447616-byte
  benchmark beside it to `infernix_bench_basalt_mma_d237f6fde.exe`
  with Python 3.11 `shutil.copyfileobj` and verified size.
  `build_native_target.bat infernix_bench infernix_mistral5_prefill_real_test infernix_ops_recurrent_test infernix_ops_attention_test infernix_gated_delta_product_bench`
  passed, with the pending sparse selection and K3 fork trial.
  - `infernix_ops_recurrent_test.exe gated_delta_product` and
    `infernix_ops_recurrent_test.exe gated_delta_product_replay`
    passed. FP64 oracle, split 1/7/8/9/12 vs 37 and batch
    update, separate and in-place state, record, fold and
    tree. Direct cases at 7/8/9 and 15/16/17. No new source
    mutation. `git diff --cached --check` passed.
  - `infernix_gated_delta_product_bench.exe --warmup 3 --repeat 15`
    passed. All 12 common output/state digests matched
    `801e65ced`'s control. Production median µs at T=1/2/4/7
    5.47/5.31/8.67/11.04. Same short schedule, recorded
    medians higher by 3.60/3.71/15.29% at 1/2/4 in these
    separate runs, no earlier 7. T=8/9/15/16/17/32/64
    8.83/11.30/14.88/15.17/15.71/25.22/44.38,
    T=256/1024/4096/16384 162.34/633.63/2524.77/10084.99.
    All common T≥8 lower by 28.13–43.14%. Wider end-to-end
    changes measured together in §16.9.

- **Claimed (2026-12-19, Codex)** — Test eight warps per
  prompt block against four. The faster 2×8 warp kernel
  overlaps fewer expert tiles than the original direct
  recurrence. Keep update and readout order, compare digests,
  and decide from full 4K and 16K TTFT with K3.

- **Built (2026-12-19, Codex)** — `52a029173` adds the
  eight-warp GDP trial in `src/core/temporary_switches.cpp`
  and `src/ops/linear_attention/gated_delta_net/product.cu`.
  See §9.9 `7b513e7ba` for the Windows RTX 5090 build.
  `INFERNIX_TMP_MISTRAL5_GDP_WIDE_BLOCK` 0 then 1.
  `infernix_ops_recurrent_test.exe gated_delta_product`,
  `infernix_ops_recurrent_test.exe gated_delta_product_replay`
  and `infernix_gated_delta_product_bench.exe --warmup 3 --repeat 15`
  passed, 15/15 direct output and state digests identical.
  No new fault injection. Median time tied at 8 and rose
  2.25–13.27% at every tested larger width. 4096 2523.97 →
  2803.71 µs, 16384 10087.55 → 11188.35. The unchanged
  shorter route varied −10.23 to +10.91%. Paired model
  times needed to decide whether the extra overlap pays.
  `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — Whole-model check of
  `52a029173` on the §16.9 K3 workloads. Windows RTX 5090
  and §9.9 `7b513e7ba` build. `infernix_bench.exe` with
  the same arguments as `9193d00f7` in §16.9, including
  `--fast-path bf16-prompt-mma` and chunk equal to prompt.
  One warmup, three measured. Four / eight / eight / four
  warps by process pair, via
  `INFERNIX_TMP_MISTRAL5_GDP_WIDE_BLOCK` 0/1/1/0. MX
  tile override unset. Python 3.11 `-B -c` verified JSON
  switches, activation, count, cache and prompt configuration.
  Medians (control → eight warps) in order.

  | Prompt | TTFT ms forward | Reverse | Prefill tok/s forward | Reverse |
  | --- | --- | --- | --- | --- |
  | 4096 | 1476.16 → 1453.22 | 1446.39 → 1438.70 | 2782.26 → 2825.25 | 2838.04 → 2853.87 |
  | 16384 | 4025.73 → 3881.02 | 3992.16 → 3874.18 | 4074.57 → 4226.96 | 4108.91 → 4234.61 |

  TTFT fell on 12/12 matched pairs, by 0.53–4.05%.
  6553 / 5382 frames, same hits in each pair. Same
  `nsys profile` flags as §16.9 on 16K at eight warps,
  one measured. CPU switch warning again. SQLite
  interval sweep vs the previous four-warp trace shows
  GDP rising 329 → 394 ms but its overlap with the expert
  tiles increasing 8 → 241 ms. Expert tiles rose 2050 →
  2087 ms. Staging rose 1431 → 1435 ms and exposed wait
  and transfer 80 → 91 ms. Span fell 4010 → 3862 ms.
  Prefer eight warps from 4096 for the whole-model win
  despite the standalone cost. No additional fault
  injection or smaller-width model evidence.

**Built (2026-12-18, Claude): the replay records, tree walk and fold** (`gated_delta_product_replay_record`, its tree
form, and `gdn_replay_fold`'s GDP geometry).
- **Records.** `GdnReplayRecordSpec` gains `steps` (1 for GDN). A column records each step's key and value and the
  token's gates `{g, β0, β1, β2}`: 28,032 B a column and layer, plus 33,792 B of convolution input. GDN's planes and
  bytes are unchanged; the tree compaction and the row promotion move whole columns and need no change.
- **Verification record.** It runs the direct form's sequence over each row's valid columns from its initial slot and
  writes no state. Gates are evaluated with `gdp_gating`'s arithmetic before the sequence: one thread a column, staged
  in shared memory, so no token waits on them. W 2-64, B 1-8.
- **Tree walk.** `recurrent_tree_walk_kernel`'s walk (`build_tree_walk`, two shared state slots, deeper branch states
  rebuilt from the initial state) with GDP tokens. Chain rows walk their valid prefix.
- **Fold.** 32 layers × 24 heads × 4 state tiles (3,072 CTAs a row) replay the committed columns from the recorded
  inputs. They publish tail_3(history ‖ convolution records) over 16,896 channels: the 96 CTAs of a layer stride the
  channels, since one pass covers 12,288. GDN's dispatch sends three-step records here. FP32 state only.
- **One transition.** Every form now calls `apply_gdp_token`. The bench's FNV hashes are unchanged for every batch,
  direct and gating point (B 1-8, T 1-1,024, C 1-1,024), and the times are unchanged: direct T = 1,024 1,109-1,111
  µs; T = 4 7.33-7.52 µs over three runs, one of 8.64.
- **Checks** (`infernix_gated_delta_product_replay_test`, RTX 5090):
  - Every live column's output equals the direct form's bits from its row's initial slot, along its root path in a
    tree, and meets the FP64 oracle.
  - Records hold the inputs' bits and `gdp_gating`'s gates. Idle columns are zero, and the pool is unchanged.
  - Cases: W 4, 5, 16 and 64, B 1-8, valid counts 0-W and one above W. Trees: a four-child root, a nesting beyond
    the two slots, a chain row and a 16-column tree.
  - The fold over 32 layers: destination states equal the direct form's after commits 6, 1, 0 and 2. The
    convolution history is checked channel by channel, and the other slots are unchanged. `execute_device` gives
    `execute`'s bits.
  - The refusals.
  - The GDN record, fold, records-layout and promote tests and the stack, register and PDL-wait checks pass.
- **Found and fixed.** The PDL-wait check failed on the conv split profile's new instantiation
  (`causal_conv1d_snapshot_decode_kernel<CausalConvSplitOutput3<3072, 9216, 4608>>`, §9.3, commit 8a3e693ef). It
  loads the same immutable slot selectors (`p+0x18`) before its wait as the three reviewed `[2048 | 2048 | N]`
  instantiations. That commit had not run this check; its allowlist entry is added here (Windows; the Linux entry is
  open with the other Linux lists).
- **Speed is not measured.** That covers the record, tree walk and fold. The staged gates follow the direct form's
  measurement (+19-26 % for gates in the chain), which was taken on another kernel. The GDP bench does not yet
  have these forms.
- **Open.** The record-with-conv form (convolution and gates evaluated in the record kernel: GDN's
  `record_conv`), and early state loads before the PDL wait. Both need the Program's verification graph to measure.

- **Nearest kernels.** `recurrent.cuh`/`recurrent.cu` (SIMT; a warp owns 4 value rows × 128 keys; batch update B = 1-8;
  record, record-conv, fold, tree walk), `replay.cpp`, and `core/gdn_replay_records.h` (`GdnReplayRecordSpec` already
  carries key and value dims).
- **Changes.**
  - The transition applies three key/value steps, with α only on the first (α = 1 gives identical bits).
  - Value dim 64 gives 4 state tiles a head: a 96-CTA grid at B = 1. `kDvPerWarp = 2` gives 192 CTAs; both are
    measured.
  - Records hold 3 keys, 3 values and 4 gates (g, β1-3) per token and layer: 28,032 B plus 33,792 B of conv history.
  - The fold geometry hard-codes 8 state tiles (`coordinates()`, `publish_final_conv_history`). It needs a
    `FoldGeometry<L, 24, 24, 16896>` registration, and the conv publish needs its own mapping, since 96 blocks cannot
    cover 132 × 128 channels.
  - `record_conv` loops over the three key sub-slices.
  - Tree walk carries over; the closed-form tree record would be 3× deeper and already lost to the walk at 15-wide
    trees, so it is skipped.
- **Replay versus the reference.** The reference refuses ReplaySSM and keeps per-draft-token state slots instead.
  Infernix's replay records are raw per-step inputs with a closed-loop fold (`replayssm-gdn.md` §4-5), which is
  exactly valid for a product of transitions. The replay is qualified bit-exact against the verify block
  (op-development §6.1).
- **Qualification.** `test_gdn_replay_fold.cpp`, `test_gated_delta_net_replay_record*.cpp`, bench `gdn_replay_bench.cu`.

### 9.3 GDP parent projection, conv and output

- **Built (2026-12-19, Codex)** — Production check for
  `0c8c65f65`, `bench/ops/bf16_flash_next_sweep.cu`, §9.2 build
  for `5957c4eb7`. `infernix_bf16_flash_next_sweep.exe --shape S --invariant-only --t-list 17,65,4096,16383,16384 --warmup 1 --repeat 1 --csv S-invprod-1.csv`
  passed for m5index, m5gdpgate, m5gdpin, m5gdpout, m5latentdown,
  m5latentup. Each BF16 word matched the serial control for production
  and ten candidate grids including short and nearly full tails.
  No new fault injection. Single timings exercised the sweep only.

- **Claimed (2026-12-19, Codex)** — In the Basalt comparison
  (`786ab2348`), profile the served BF16 GDP and latent
  projections. Compare cold graph timings for the current
  column-invariant route and tensor-core schedules, and check
  4K, 8K and 16K prefill with equal expert-frame budgets.
  Keep the invariant route as control. Require the Op oracle,
  paired end-to-end timing, and IQS qualification for changes
  to the reduction or cast boundaries before enabling by default.

- **Built (2026-12-19, Codex)** — `a86a29c66` selects the
  four measured BF16 schedules for ordinary A16 above 16
  columns. `src/ops/linear/bf16/{bf16_dispatch.cpp,bf16_shapes.h,sources.cmake,shapes/mistral5.cu}`
  and `tests/ops/linear/test_bf16_a16.cpp`. The invariant
  policy still routes to the skinny kernel. No new workspace.
  Windows RTX 5090 MSVC Release CUDA 13.4.92. After the §16.9
  control runs, preserved the 102370304-byte
  `infernix_bench_basalt_control_5e033bef0.exe` beside the
  original with Python 3.11 `shutil.copyfileobj` and checked
  its size. Then ran
  `build_native_target.bat infernix-serve infernix infernix-perplexity infernix-certify infernix_bench infernix_ops_linear_test infernix_ops_recurrent_test infernix_gated_delta_product_bench infernix_mistral5_prefill_real_test`
  successfully.
  - `infernix_ops_linear_test.exe linear_bf16_a16 --shape N K`
    passed for (18432,3072), (3072,1536), (768,3072) and
    (3072,768). FP64 against represented inputs at up to
    32×32 sampled output coordinates, every selector seam
    and neighbours through 16385, full at 1/4/8. Graph replay
    with negated inputs, guard words, workspace and policy
    checks. No injected kernel defect. Python 3.11 `-B -c`
    mapped selected schedules back to the 11 cold graph CSV
    widths above. Within 0.84/1.09/0/1.67% of quickest,
    respectively. At 4096, 1967.68/191.104/111.2/98.944 µs.
    `git diff --cached --check` passed. The Nano program's
    opt-in and end-to-end checks follow separately.

- **Claimed (2026-12-19, Codex)** — Try a parallel grid for
  the original column-invariant BF16 route, including the
  index key parent left on that route by the MMA candidate.
  Compare fixed 16-column launches with multi-column grids
  and warp reduce-scatter in the same XOR order. Require all
  output bytes and the independent oracle, then paired model
  timing without changing the weight or arithmetic profile.

- **Built (2026-12-19, Codex)** — `8d5ac50e0`. Tried
  10 BF16 grid schedules in `src/ops/linear/bf16/bf16_invariant.cuh`,
  `bench/ops/bf16_flash_next_sweep.cu`. Keep the lane's eight
  elements per chunk and the XOR tree, reducing 32 outputs by
  trading half at each step. Vary rows, tokens, warps and the
  number of neighbouring column groups visiting the same rows.
  Final short group uses the original kernel.
  - Python 3.11 `-B -c` traced every lane and output symbol.
    First check incorrectly assumed increasing lane order.
    Recomputed the independent full butterfly at offsets
    16, 8, 4, 2, 1 and matched all symbols in order. Detected
    an extra lane bit in the 8-step ownership test. Checked
    grid bounds at 14 widths. Same Windows RTX 5090 MSVC CUDA
    13.4 build as `7b513e7ba`.
    `infernix_bf16_flash_next_sweep.exe --shape S --invariant-only --t-list 17,22,32,39,64,97,128,256,512,1024,2048,4096,8192,16384 --warmup 1 --repeat 5 --csv S-inv-1.csv`
    on each of six shapes. All 840 comparisons against
    serial 16-column launches matched every output word.
    `git diff --cached --check` passed.
  - Python 3.11 `-B -c` compared CSV medians. Candidate schedule
    uses four warps per block, strips of eight and eight
    columns × eight rows except GDP input above 64 (16×4),
    latent down through 39, gate through 1024 and index
    through 256 (4×8). Range over 14 points for this selection.
    The last column gives the largest slowdown vs the fastest
    measured grid among ten. Times in µs, serial → proposed.

  | Shape | T=4096 | T=16384 | Serial / proposed | Gap |
  | --- | --- | --- | --- | --- |
  | m5gdpin | 20493.47 → 12895.39 | 82635.58 → 52936.83 | 1.35–1.61 | 1.54% |
  | m5gdpout | 2793.63 → 1008.54 | 11067.55 → 3976.32 | 1.11–2.80 | 8.85% |
  | m5latentdown | 3389.06 → 520.80 | 13548.35 → 1988.77 | 1.36–6.81 | 0.22% |
  | m5latentup | 1764.51 → 551.55 | 7030.91 → 2133.60 | 1.17–3.30 | 9.92% |
  | m5gdpgate | 2857.02 → 76.38 | 11411.58 → 287.90 | 1.24–39.64 | 7.40% |
  | m5index | 2979.81 → 109.70 | 11896.99 → 412.22 | 1.26–28.86 | 0% |

  Some alternatives regressed, e.g. 4×8 on GDP input at
  16384 took 87444.29 µs. The invariant grid remains much
  slower on GDP input than the changed-order BF16 candidate
  at 7956.61 µs in the earlier sweep. No production claim
  from this experiment. Independent oracle and paired
  generation timings still due.

- **Built (2026-12-19, Codex)** — `0c8c65f65`. Parallel BF16
  prompt tiles for the six shapes in `8d5ac50e0`, T=17–16384.
  Handles shorter tails with the existing skinny GEMV. No
  additional storage in the workspace. No user flag. Preserves
  the order of FMAs and the XOR reduction. Files
  `src/ops/linear/bf16/{bf16_general.cu,bf16_dispatch.h,bf16_shapes.h,shapes/{mistral5,n96_k3072}.cu}`,
  `src/ops/linear/linear.cpp`, `include/infernix/ops/linear.h`,
  `tests/ops/linear/test_bf16_a16.cpp` and
  `bench/ops/bf16_flash_next_sweep.cu`. Sweep retains the old
  16-column loop as a separate control.
  - Windows RTX 5090 MSVC Release CUDA 13.4.92. Python 3.11
    `-B -c` saved the 102509568-byte benchmark built for
    `52a029173` as `infernix_bench_invariant_control_c1a12b284.exe`.
    `build_native_target.bat infernix_bench infernix_ops_linear_test infernix_mistral5_prefill_real_test infernix-serve infernix-certify infernix infernix-perplexity`
    passed. `infernix_ops_linear_test.exe linear_bf16_a16 --prompt-grids`
    passed. Per shape, all BF16 words equal one-column
    A16Only at 15 widths 16–1025 including schedule boundaries.
    Independent FP64 sampled GEMM on BF16 operands at 14 widths
    17–16385 including fallback, A16 reduction criterion,
    workspace bounds, guards and inputs passed. CUDA Graph
    replay with sign-flipped inputs passed at 65 and 4096.
    No new arithmetic fault injection. Comment changes came
    after the build. Full model checks in `29dc4b98e` below.
  - Same `infernix_bench.exe` arguments and IDs as §16.9
    `5e033bef0`, K3 served INT8, no MMA, 32768 context.
    Prompt chunks equal length for pp4096/pp16384, 4096 for
    short cases. MX and GDP experimental switches unset.
    Control then production, then production then control
    for the long prompts. Python 3.11 `-B -c` validated
    lengths, prompt fixture hashes and decode counts and
    compared repetition medians within each fresh process.
    Earlier dry run over the previous MX trial JSON failed
    on quoting a Python f-string, corrected and reproduced
    the earlier figures before reading the new reports.

    | Prompt | Median TTFT ms forward | Reverse | Prefill tok/s forward | Reverse |
    | --- | --- | --- | --- | --- |
    | 4096 | 2135.73 → 1735.42 | 2136.36 → 1734.85 | 1920.96 → 2364.76 | 1920.35 → 2365.66 |
    | 16384 | 7850.00 → 5171.57 | 7913.14 → 5326.14 | 2088.40 → 3171.03 | 2071.76 → 3078.81 |

    TTFT fell on all 12 pairs (18.67–19.85% at 4K,
    32.11–34.49% at 16K). Prefill throughput rose 23.10
    and 23.19% at 4K, 51.84 and 48.61% at 16K.
    Identical hits and routes, 6553/5382 frames and
    340023040/566613760 B peak scratch in each arm.
  - Forward short cases only (39, 97 and 22 tokens).
    Median TTFT ms / decode tok/s, control → production.
    Conv 67.89 → 56.22 / 183.90 → 181.99, struct 206.81 →
    199.33 / 223.25 → 222.82, prose 25.32 → 24.08 /
    211.89 → 210.95. Pooled decode −0.40% (200.47 →
    199.67 tok/s, 2/9 faster, worst −1.26%, best +0.56%).
    Total TTFT −3.96% and prefill −3.98%, both 8/9 shorter,
    worst +11.09/+11.20%. Total wall 6.671 → 6.657 s,
    6/9 shorter, worst +2.20%. Same acceptance and routes,
    one fewer hit on prose. No decode launch change. Check
    the reverse order to see whether the small cost recurs.
  - `nsys profile` with §16.9 flags, one measured K3 pp4096
    production repetition and one warmup. Same administrative
    warning, CPU switches unavailable. Python SQLite interval
    analysis as in §16.9. Span 1759.98 ms, busy 1752.70,
    5802 kernels. BF16 prompt grid 160 calls, 457.80 ms
    vs the earlier §16.9 40960 skinny calls. That older
    trace also predates GDP, staging and index changes.
    Expert tiles 737.74 ms, staging 846.32, transfers or waits
    with no overlap 276.81. Attention and merge 208.22,
    recurrent GDP 83.16. Sums overlap.
  - Python 3.11 `-B -c` ran `cuobjdump --dump-resource-usage`
    on `{bf16_general,product,qsa_index_select_fp8,nvfp4_pass}.cu.obj`.
    BF16 8×8/4×8/16×4 used 212/128/142 registers, no stack.
    Both GDP grids 172 registers, no stack. Index scores
    128/64 registers, 128/0 B stack, merge 39 and 0.
    §9.8 four-tile up/down 126/128 registers and 0 B stack
    vs two tiles 72 each and 0/16 B stack, original 62/56
    and 0/8 B. `python.exe -B tools/cuda_stack/check_pdl_wait.py check product.cu.obj qsa_index_select_fp8.cu.obj --cuobjdump $dump --jobs 1`
    passed 11 kernels, no early loads or unreviewed origins.
    `git diff --check` and `git diff --cached --check` passed.
    Rebuilding the modified sweep itself still due. No wider
    model or artifact claim.

- **Built (2026-12-19, Codex)** — Reverse short-request
  check for `0c8c65f65`, same two binaries, Windows RTX
  5090 and §16.9 `infernix_bench.exe` K3 commands as above,
  production first. Both temporary switches unset. Python
  3.11 `-B -c` checked the JSON as above. Control → production
  medians for first token ms / decode tok/s.

  | Case | TTFT ms | Decode tok/s |
  | --- | --- | --- |
  | conv | 63.87 → 56.66 | 182.90 → 183.28 |
  | struct | 206.66 → 199.28 | 220.24 → 221.72 |
  | prose | 25.30 → 24.34 | 209.08 → 210.93 |

  Reverse pooled decode +0.46% (198.97 → 199.89), 8/9
  faster, worst −0.64%, best +1.60%. The earlier −0.40%
  did not repeat. Both orders pooled, 2286 decode intervals
  in 11.446 → 11.443 s, +0.03%, 10/18 faster. No reliable
  decode gain. TTFT 1.750 → 1.676 s (−4.25%), prefill
  1.733 → 1.659 s (−4.23%), 17/18 shorter for each,
  worst +11.09%/+11.20%. Wall 13.381 → 13.299 s
  (−0.62%), 14/18 faster, range −2.40% to +2.20%.
  Same acceptance, routes and workspace, four fewer hits
  across both orders. No new numerical mutations. Short
  requests remain a small sample.

- **Built (2026-12-19, Codex)** — `d237f6fde` exposes
  `--fast-path bf16-prompt-mma` for served generation and
  scoring. Files `include/infernix/types.h`,
  `src/runtime/engine/mistral5_instance.cpp`,
  `src/models/mistral5/{program/{program.h,score.cpp,generation.cpp},execution/trunk.{h,cpp}}`,
  `src/models/qwen3_5/program/planning/fast_paths.{h,cpp}`,
  `src/models/qwen4/program/fast_paths.cpp`,
  `tests/models/mistral5/test_prefill_real.cpp`,
  `docs/{cli,serving,maintainer/model-quality}.md`.
  Other families do not select the candidate. Separate
  signature, no request-invariance claim. No change to
  target verification or decode scheduling from this flag.
  Build and machine as for `a86a29c66`.
  - `infernix_mistral5_prefill_real_test.exe` with
    `INFERNIX_TEST_MISTRAL5_{FULL,CORPUS,GRAPHS,BF16_MMA,K3}`
    set respectively to §16.9 `nano-screens-2.infernix`,
    `baseline-k0-1/pp4096.ids`, 1, 1, 1. Also compiled
    the pending deeper staging and explicit wide-chunk
    changes. Invalid fast paths off, default, exact and
    duplicate selections all rejected. C1 INT8 context
    4100, chunk 4096, no saved state. K0/1/3 eager and
    graphs agreed on 3 × 262144 finite logit bits on
    each of 2047 and 4096 prompt tokens and on 31 greedy
    output IDs. K1 accepted 10/19, K3 11/53 in both modes.
    Graph measured/allowance 2/8, 4/16, 10/32 MiB, frames
    7022/6608/6605. Cold 2047 first tokens 2.186–2.272 s,
    warm 4096 1.371–1.457 s. No paired timing claim.
  - `infernix-certify.exe prefill <full> --weights served --fast-path bf16-prompt-mma --kv-dtype KV --corpus eval/corpora/iqs-1/manifest.json --prefill-chunk 4096 --windows 0,4,8,12,16,20,24,28 --reference main0.ref --reference served-a.ref --out OUT`
    for `fp8-blocked` and `int8` passed execution, 34.52 and
    34.70 s. Python 3.11 `-B -c`, CUDA hidden, one thread,
    `tools.quality.iqs.load_arm` with `mask.json`, exact window
    and position comparison, `point` and per-window means.
    28626 scored and 4134 unscored. Prior A16 controls
    `paired-a16-1` and `a16-int8-a` took 41.24/48.88 s in
    different windows. All compared to the same blocked
    reference, no separate matched INT8 noise floor.

  | KV, A16 → MMA | Mean KL | Clipped KL | p99.9 / max KL | Flips | Mean ΔNLL |
  | --- | --- | --- | --- | --- | --- |
  | blocked | .068777 → .070565 | .012284 → .012353 | 8.341/17.289 → 8.402/17.691 | 1571 → 1598 | −.004124 → −.003594 |
  | INT8 | .068522 → .068776 | .012202 → .012162 | 8.755/17.964 → 7.966/15.994 | 1612 → 1595 | −.004011 → −.004437 |

  - `floor_of(twin-a-1,mask,candidate=arm)` and `decide`
    on blocked KV **failed** mean KL upper .199650 vs
    .171547 budget (control also failed at .194019).
    Upper flips .101390, p99.9 11.693, clipped .024184 and
    ΔNLL −.001910. Mean KL higher in English reference,
    Chinese and chat on both, also code and tools for
    blocked and math for INT8. Chat dominated both
    (.461773 → .475875 and .461519 → .464030). Worst
    ΔNLL movement +.004489 German on blocked and +.005671
    tools on INT8. Unscored KL .75910 → .74652 and
    .72471 → .74128, flip rates 30.04 → 29.78% and
    29.49 → 30.02%. No injected arithmetic mutation or
    64-window qualification. Remains opt-in. Staged blobs
    matched the reviewed route, `git diff --cached --check`
    passed.

- **Built (2026-12-19, Codex)** — `36a737996` extends
  `bench/ops/bf16_flash_next_sweep.cu` with served Nano
  shapes and a separate invariant baseline. §16.9 lists
  the Windows RTX 5090 build. Ran
  `infernix_bf16_flash_next_sweep.exe --shape S --t-list 17,32,64,128,256,512,1024,2048,4096,8192,16384 --warmup 1 --repeat 5 --csv S-1.csv`
  for each row. All five passed. Python 3.11 `-B -c` read
  cold-L2 graph medians from each CSV. Time in microseconds,
  invariant / fastest candidate. Last column covers all 11
  widths. The schedule generator allows 2% for fewer seams.

  | S | T=17 | T=4096 | T=16384 | Ratio range |
  | --- | --- | --- | --- | --- |
  | m5gdpin | 144/66.69 | 20527.94/1966.21 | 83110.75/7956.61 | 2.16–10.81 |
  | m5gdpout | 19.04/10.82 | 2736.26/189.06 | 10916.03/678.50 | 1.76–16.09 |
  | m5latentdown | 21.02/8.80 | 3391.62/111.20 | 13567.14/359.62 | 2.39–37.73 |
  | m5latentup | 13.44/6.75 | 1762.46/98.94 | 7049.18/367.23 | 1.99–19.20 |
  | m5gdpgate | 21.09/8.80 | 2857.09/27.23 | 11419.46/76.38 | 2.40–149.50 |

  No fault injection. These are tile timings only. Use the
  existing 96-row selector for gates. It took 99.46 µs at
  16384, slower than the fastest tile. Check numerical error
  and end-to-end impact separately.

- **Claimed (2026-12-19, Codex)** — Extend the existing served
  K0/K1 prompt staging overlap to deeper draft counts. Use
  K3 as the timing case. Compare against §16.9 with identical
  frames, and check full logits, greedy successors and draft
  acceptance across graph and eager execution. Keep the
  single-pass decode overlap limited to K0/K1.

- **Built (2026-12-19, Codex)** — `edb9b733b` reuses
  two staging buffers borrowed from the full expert cache at
  prompt widths ≥512 for deeper MTP chains on C1 served INT8
  with CPU assist. No permanent frame cost. The two-stream
  decode path is still limited to K0/K1 in this commit.
  `src/models/mistral5/program/{experts,generation}.cpp`,
  `tests/models/mistral5/test_prefill_real.cpp`. Same 5090
  build, invalid configurations, eager and graph checks as
  `d237f6fde` above, including all K3 target logits, proposal
  totals and greedy continuations. `git diff --cached --check`
  passed. See §16.9 for both timed orders, Nsight results and
  limitations. No source fault injection. K3 is the measured
  deeper chain. No K2/K4–7 speed claim.

- **Claimed (2026-12-19, Codex)** — Test verification overlap
  at K3 on served C1 INT8. Four target columns can dispatch
  40 jobs, exceeding the 32 fixed staging slots. Use otherwise
  idle prompt workspace when the planned verification scratch
  still fits. Compare against the same frames and serial passes,
  check the captured and eager paths and retain serial execution
  when workspace is tight.

- **Built (2026-12-19, Codex)** — `c1a12b284`. In
  `src/models/mistral5/program/{program.h,experts.cpp,generation.cpp}`
  try the existing fork stream for K3 verification on
  full-bank served C1 INT8 with CPU assist and chunks ≥512.
  Reserve 40 staging slots in the expert arena only for a
  call exceeding the fixed 32. Use serial passes when it
  cannot fit alongside the verification workspace.
  `tests/models/mistral5/test_prefill_real.cpp` checks the
  actual fork counters. Same Windows 5090 build as
  `9193d00f7`, temporary `INFERNIX_TMP_MISTRAL5_VERIFY_FORK`
  in `src/core/temporary_switches.cpp` guarded the
  `plan_.drafts == 3` branch for comparison. Removed after
  measurement. No runtime selection based on hit history.
  - `infernix_mistral5_prefill_real_test.exe` with
    `INFERNIX_TEST_MISTRAL5_{FULL,CORPUS,GRAPHS,K3,VERIFY_FORK}`
    set to §16.9 `nano-screens-2.infernix`,
    `baseline-k0-1/pp4096.ids`, 1, 1, 1. Switch 1. No
    BF16 MMA. All 560 eager and 56 captured four-column
    calls took the fork. All K0/1/3 logits and 31 greedy IDs
    agreed on the same histories as `d237f6fde`. K1 6/23
    and K3 7/63 accepted, identical eager vs graph.
    Graph bytes at K3 12 MiB measured / 32 MiB allowance.
  - Same §16.9 K3 `infernix_bench` command as `5e033bef0`
    on conv, struct, prose. Switch 0/1/1/0 by fresh
    process group. No BF16 MMA. Python 3.11 `-B -c` on
    JSON compared matched repetitions, confirmed arms,
    routes, frames and acceptance totals. Median decode
    tok/s (serial → fork) in each process order.

    | Case | Forward | Reverse | Accepted / drafted |
    | --- | --- | --- | --- |
    | conv | 179.09 → 183.23 | 180.65 → 180.42 | 65/184 |
    | struct | 218.54 → 222.71 | 220.85 → 222.71 | 74/159 |
    | prose | 208.16 → 212.98 | 206.07 → 212.27 | 66/183 |

  - Pooled 1143 decode intervals per order. 196.03 →
    200.06 and 197.45 → 199.67 tok/s (+2.05%, +1.13%).
    Across both, 16/18 faster, two slower by 0.13% and
    0.08%, pooled +1.59%. Total time 13.533 → 13.362 s,
    17/18 faster, worst +0.42%. TTFT 8/18 faster, sum
    1.732 → 1.741 s (+0.48%, worst +7.22%). Prefill time
    7/18 faster, +0.54% pooled, worst +7.95%. Same 6553
    frames. Hits differed by −14 to +81, +486 summed.
    Automatic link share 64/256 except 77/256 reverse
    struct control. Workspace peak 206329600 → 340023040 B
    within the existing reservation. Retained for the
    repeated decode and total-time gains. No new numerical
    mutation, pressure, multi-lane or other depth claim.
    `git diff --cached --check` passed. Rebuild after
    removing the trial guard still due.

- **Built (2026-12-19, Codex)** — Post-switch verification of
  `c1a12b284` with the §9.9 `7b513e7ba` Windows RTX 5090
  build. Same files and same
  `infernix_mistral5_prefill_real_test.exe` command and test
  variables as above. No verification trial switch. Both
  `52a029173` experimental overrides unset. Eager and graphs
  passed again, 560/560 eager and 56/56 captured calls took
  the fork with 12 MiB of graph usage for K3. K0/K1/K3 agreed
  on the 2047 and 4096 forced histories and 31 greedy tokens,
  with K1 6/23 and K3 7/63 acceptance. No new mutations.
  The tight-workspace fallback has no dedicated K3 check yet.

- **Built (2026-12-19, Codex)** — `29dc4b98e`. Added the
  small-arena K3 case to `tests/models/mistral5/test_prefill_real.cpp`.
  Windows RTX 5090 MSVC CUDA 13.4.92, production BF16
  prompt grid build in §9.3. Ran
  `infernix_mistral5_prefill_real_test.exe` with
  `INFERNIX_TEST_MISTRAL5_{GRAPHS,K3,VERIFY_FORK}=1`,
  `_FULL=$base/nano-screens-2.infernix` and
  `_CORPUS=$study/baseline-k0-1/pp4096.ids`. Served INT8.
  - Mutated K3 chunk from 4096 to 512. At 512,
    6943 frames, zero four-column forks or missed forks.
    At 4096, 6605 frames, 560/560 eager and 56/56 graph
    capture forks. Graph usage reported 0 and 12 MiB
    respectively (32 MiB allowance). At 512 the 4096-token
    prompt took 3976.54 ms to first token vs 1687.73 at
    4096 with graphs on, 48658/66888 vs 6374/11536 hits.
    Single observations in a correctness test. In all seven
    configurations the three 262144-entry FP32 logit vectors
    for each prompt (2047 and 4096) were bit-equal. Same
    31 greedy tokens, K1 6/23 and K3 7/63. No blocked-KV or
    multi-lane case. Python 3.11 `-B -c` checked the selected
    diff against HEAD. `git diff --cached --check` passed.

- **Built (2026-12-18, Codex)** — `b551fcde1`, claim
  `87d0c20d3`, benchmark `e66712fb6`. Shared split and contiguous
  BF16-output column-invariant path in
  `src/ops/linear/q8/{q8_dispatch.cpp,q8_shapes.h,shapes/n18432_k3072.cu}`,
  `tests/ops/test_gdn_input_proj.cpp`,
  `docs/maintainer/model-quality.md` §6.8. Tensor-core BF16
  decoded weights, four fixed K partitions, same FP32 reduction
  across 8/16/32 tokens and all slices. **Reproducible bits can
  change across builds.** Lossless uses its own projection.
  - Windows RTX 5090, Release MSVC CUDA 13.4.92. All passed.
    ```powershell
    .\build_native_target.bat infernix_ops_recurrent_test infernix_mistral5_gdp_real_test infernix_mistral5_chain_real_test infernix_mistral5_generation_real_test infernix_mistral5_prefill_real_test infernix-serve infernix_bench infernix-perplexity infernix_gdn_input_proj_bench
    .\build-windows\tests\Release\infernix_ops_recurrent_test.exe gdn_input_proj
    foreach ($name in 'gdp','generation','chain','prefill') {
        & ".\build-windows\tests\Release\infernix_mistral5_${name}_real_test.exe"
    }
    ```
    §2 full artifact, same variables as §9.8, owned diff check
    passed. Independent decoded Q8 oracle and exact linear vs
    split at 1/2/4/8/9/16/17/32/33/65/512. Matched nine solitary
    columns and interior 13 of 71 exactly. GDP state/output
    relative L2 Q8 9.714e−8/0.0016904, stored 9.840e−8/0.0016612,
    lossless 8.649e−8/0.0016612. Reversing taps failed all three
    (L2 >1.52). Peak 307200/454656/2505216 B, as planned. Verified
    prefixes 0–4. 8211 frames, hits 1113/2555 then 2555/2555,
    1442 landed and no promotions. 382-frame pressure 6798
    promotions, 23661 hits. Passed eight lanes, cancellation,
    penalties, constraints, 21 MTP cases and nonfinite failures
    with retries. K1 acceptance for the one-token chain fixture
    changed 5/15→4/16. All five §11 chunks 0/1572864 unequal.
  - Repeated the projection command below with `invariant` and
    `q8-parent-2-invariant.csv`. Compared all 26 points to
    `q8-parent-1-invariant.csv`. Min/median/p95 times all fell
    (ranges 5.60–80.59% / 6.47–80.41% / 6.46–80.22%).
    Cold/warm medians µs T1 37.47/20.70, T2 37.47/22.59,
    T512 623/588 and T4096 5250/5389. Zero workspace.
    Ordinary A16 at T4096 remains almost twice as fast but mixes
    reductions. No claim that every workload improves.
  - Same §9.8 profile and timing commands as `dbe8f538c`, under
    `prefill-7` and `chain-6`. Compared with 6 and 5 respectively.
    pp4096 1048.39/1496.21/1475.74 tok/s (+14.5/+22.5/+21.8%),
    same workspace, 0/7868/7604 hits of 12344 (+12 routes).
    Nsight kernel spans pp512/tg32 1587.37/317.70 ms. pp512
    sliced GDP 32 launches 20.60 ms vs the prior 64 SIMT launches
    100.64 ms including output. Same copy bytes and CPU warning.
    Early SQLite reads before export failed, retried on completion.
  - K0 pp 1546.14/1645.71/1676.35, tg 154.91/149.69/152.37,
    wall 0.912/0.936/0.920 s. K1 pp 1472.69/1597.68/1660.33,
    tg 236.68/237.60/238.66, wall 0.633/0.624/0.619 s.
    Same frames and all hits, 35840/29669 routes and 59/69
    acceptance. K0 decode +2.1/−2.0/−0.7%, **median −0.2%**.
    K1 +0.1/+1.0/+2.3%. All six wall times fell. Kept for
    prefill gains, subject to broader workload qualification.
  - Repeated §14.4 pilot's two default commands, changing only
    output to `default-2-vs-$ref`. 13.71/13.70 s scoring. PPL
    7.727727 (+0.001197). Against lossless ΔNLL +0.001769,
    top-256 KL mean/median/p99/max 0.003333/0.001623/0.026547/
    0.133575, agreement 96.56%. Against serving +0.000693,
    0.004497/0.002192/0.036406/0.127354, 96.27%. Mean KL fell
    vs both. **Agreement fell 0.47/0.24 percentage points** and
    lossless p99 KL rose. In pilot domain order ΔNLL vs lossless
    +0.000395/+0.001054/+0.002848/+0.000618, vs serving
    +0.000840/+0.001109/+0.000485/+0.000759. Worse on wikitext
    and zhwiki, better on pg19 and code, versus the prior default.
    Full standard corpus, long-context and model release gates
    remain open.

- **Built (2026-12-18, Codex)** — `e66712fb6`, claim
  `87d0c20d3`. Added `--format q8-gdp` to
  `bench/ops/gdn_input_proj_bench.cu` to measure both split
  outputs at model dimensions. Same Windows RTX 5090 and build
  as §14.4 native norm. Diff check and both commands passed.
  ```powershell
  foreach ($kind in 'invariant','a16') {
      .\build-windows\bench\Release\infernix_gdn_input_proj_bench.exe --format q8-gdp --q8-policy $kind --tokens 1,2,4,8,9,16,32,33,64,128,512,2048,4096 --cache both --execution eager --warmup 5 --repeat 21 --csv-out "$base\q8-parent-1-$kind.csv"
  }
  ```
  Zero workspace. Cold/warm median µs, invariant SIMT then
  ordinary A16. 1 column 40.06/29.31 vs 40.03/42.53, 2 columns
  41.57/30.94 in both. Same dispatch through 8, clear run
  variation at warm T1. All 18 points from T9 faster on ordinary
  A16, median ranges 90.21–24314 vs 53.66–2775. T512
  2791/2890 vs 385/383 and T4096 24171/24314 vs 2636/2775.
  A16 switches arithmetic across widths and does not meet the
  invariant contract by construction. No arithmetic mutations or
  Engine change in this benchmark. CSV retains all minima and
  p95s.

- **Built (2026-12-18, Codex)** — claim `5204ec2e0`, implementation `540ec8e92`.
  `src/models/mistral5/{load,execution}/gdp.{h,cpp}`, `load/projection.{h,cpp}`,
  `load/sparse_mqa.{h,cpp}`, `tests/models/mistral5/{real_matrix.h,test_gdp_real.cpp}`.
  Combined QKVZ projection, separate decay/β, tap-major convolution, three
  updates, gate-first norm and output. The BF16 parent needs an extra split
  and temporary. Q8 writes both destinations directly. Commands in §5.1.
  - Real block 0, four basis tokens, independent FP64 recurrence from the
    original channel-major taps. Q8/BF16 relative L2 for state
    9.72e-8/9.84e-8 and for output 0.001691/0.001662. Every Q8 scale and code
    matched CPU conversion. Sequence and two-row decode with shared source
    then in-place updates matched in output, convolution and recurrent state.
    Peak equalled planned 307,200/454,656 B.
  - Reversing tap order failed the oracle. Not profiled, no fused BF16,
    convolution epilogue or lossless composition.

**Built (2026-12-18, Claude): the conv's GDP split profile** `Rows3072x9216x4608` over C = 16,896 (q, then each
head's three keys, then each head's three values, as `gated_delta_product` reads them). It is registered in
`causal_conv1d_silu`'s split, snapshot-split and from-states-split forms. `infernix_causal_conv1d_silu_test` checks it
against the FP64 oracle across T 1-1,024, with aliased states and pair-offset destinations, and against the
contiguous form bit for bit: decode at B = 8, a masked verification batch, and the small-W and sequence kernels. On
the code before it the cases fail (an unregistered profile).

**Built (2026-12-18, Claude): gate-then-norm** (`gated_rmsnorm_gate_first`, `rmsnorm_gate_first_d64_kernel`).
- It computes u = x · SiLU(z), normalizes it over each head's 64 elements, and multiplies by that head's own
  weights: o_norm [1536] read as [64, 24].
- u stays FP32 to the output: the native RMSNormGated's product, rounded once.
- It is a kernel of its own, not an epilogue of the warp-per-row kernel as planned above. A head's weight row is
  `row mod 24`, which that kernel's signature cannot take without changing Qwen's kernels.
- `infernix_gated_rmsnorm_test` checks [64, 24, T] for T 1-257 and near-zero rows against the FP64 oracle.
  - Relative L2 is at most 1.70e-3; the limit is the other forms' 1.85e-3.
  - The gross limit is 4.0e-3 of the largest reference, because half a BF16 step reaches 2^-8 of a value just
    above a power of two. The first run's failure was a correctly rounded 8.0308 → 8; the other forms allow 2.8e-3.
  - Mutants caught: normalizing before the gate, and one weight row for every head.

**Built (2026-12-18, Claude): the GDP gates** (`gdp_gating`, `gdp_gate_values`). They follow Flash-Next's GDN split.
- **Decode.** `gated_delta_product_batch_update` evaluates the gates itself from the gating projection's BF16 rows
  (`GdpGating`: the decay rows, then the β logits h·3 + j), so decode needs no gating launch. It measures the same as
  reading stored gates: 5.47 and 9.57 µs at B = 1 and 8, against 4.93-5.47 and 9.57 (cold L2, RTX 5090).
- **Verification and prefill.** The direct form reads FP32 g [24, T] and β [3, 24, T] from `gdp_gating` (3.2-3.4 µs a
  call at C = 1-1,024). Its output bits and times are unchanged: the same FNV-1a hashes, 1,110.6 µs at T = 1,024.
- **Rejected: gates evaluated inside the direct form.** Each thread then evaluates every token's gates on the
  per-token chain.
  - It measured +19 % at T = 8 (12.9 → 15.4 µs) and +26 % at T = 1,024 (1,111 → 1,399 µs). Evaluating the next
    token's gates during the current one recovered 1.5 %.
  - Those baselines exclude producing g and β, which `gdp_gating` adds at 3.3 µs a call.
  - The diff is kept at `.local/nemochonk/rejected-gdp-inkernel-gating.diff`.
- **Same bits on both routes.** `gdp_gating` and the batch update share `gdp_gate_values` (`gdn_gating`'s
  arithmetic). A batch row's bits therefore equal the direct form's for that token with `gdp_gating`'s gates, and the
  test checks this.
- **The [96, 3072] projection** becomes a registered BF16 `linear` problem, as Flash-Next's a/b rows are
  (`n96_k2560`), not a `gdn_gating_proj` profile.
  - That family pairs one β row with each decay row in every schedule.
  - In-place evaluation removes the fused epilogue's only gain at decode.
  - **Built:** `n96_k3072` ([linear tuning §7](linear-tuning.md#7-bf16-text-problems-of-mistral-5)). It takes
    8.8 µs from T = 9 to 256, against the fallback's 72-268 µs, and 10.9-27.3 µs from T = 384 to 4,096. T ≤ 8 keeps
    the column-invariant skinny GEMV (6.8-11 µs).
  - `infernix_linear_bf16_a16_test` compares it with the FP64 oracle at every T up to 4,100, the selector's seams
    included. That test also passes on the fallback, so the registration's own evidence is the sweep: the
    registered route is within 0.88-1.06 of the best candidate at every measured T.
- **Checks.** `infernix_gated_delta_product_test` checks `gdp_gating` against FP64 gates under `gdn_gating`'s
  criterion (1e-7 absolute, 2.2e-7 relative).
  - It covers C = 1-257 plus strong decay, weak decay and unit β, at both column strides (the projection's 96, and
    separate tensors), with the same bits either way.
  - Every recurrence case now takes its gates from raw rows.
  - Mutants caught: β logits of steps 1 and 2 swapped; the batch update's decay read at the β stride; `gdp_gating`
    with the next head's `A_log`; the decay and β blocks swapped. The recurrence's five mutants are also caught,
    including stored β read step-major.

- **Parent.** One projection writes [q | k | v | z] (3072 + 9216 + 4608 + 1536 = 18,432 rows). The decay/β rows
  [24 + 72] (the converter's order) are a separate BF16 GEMV, as in the reference: a registered BF16 `linear` problem
  [96, 3072] (see the gates record above).
  - The parent becomes a registered `gdn_input_proj` problem (Q8 under `default`; BF16 or `bf16_p12` under `served` and `exact`).
  - Its epilogue writes the conv's inputs in the recurrence's layouts.
  - Two variants exist: the exact epilogue conv (bit-identical to composed) and the FP32-tap `gdn-conv-fused` fast
    path.
  - **Built (2026-12-18, Claude): the Q8 parent** (`n18432_k3072`; `gdn_input_proj`'s Q8 [18432, 3072] form).
    - One route table serves `linear` and the split (qkv [16896, T], z [1536, T]), so the split's bits equal
      `linear`'s rows. Under `A16ColumnInvariant` both take the column-invariant SIMT pair.
    - The routes are the runtime-shape schedules for now. Cold-L2 times: 40.1, 54.4, 58.0, 129.6, 383.5 and
      2,619 µs at T = 1, 8, 16, 128, 512 and 4,096 (the floor at T = 1 is 36.5).
    - `infernix_gdn_input_proj_test` checks it against the oracle and `linear`'s rows at each route's edges. It also
      checks that a column's invariant bits are the same alone and within 13 columns.
    - Mutants caught: the invariant route ignored, and the split at 16,384 rows.
    - Open: tuned routes (T = 8-128 runs at 45-62 % of DRAM bandwidth), the BF16 and `bf16_p12` parents of
      `served` and `exact`, and the two convolution-epilogue variants.
- **Conv.** `causal_conv1d` gets `Rows3072x9216x4608` in `CausalConvSplitGeometry` and its switches. The per-channel
  kernels carry over: even row counts, width 4, BF16 output of `silu(fp32 sum)`.
- **Gate-then-norm.**
  - A new `RmsEpilogue::GateFirst` value in `rmsnorm.cuh`'s warp-per-row kernel: D = 64 is one pair per lane, already
    in the fast geometry.
  - z is loaded with x before the reduction (the `Prefetch` instance hoists it).
  - The exact routes keep the reference's rounding point: the FP32 product inside the native `RMSNormGated`, one
    rounding at the output. `--lossless` uses `lossless_rmsnorm_gate_first` (§9.1's lossless record).
- **Q8 producer.** The gated-norm Q8 producer (`q8_dual_int8_encoded.cu`) gets a 64-wide row form. Its admission for
  `wo` (K = 1,536, under today's 2,048 two-limb minimum) is decided by measurement.

### 9.4 Static wide residual (D9)

- **Claimed (2026-12-19, Codex)** — Direction cuts on
  the 3072-wide attention and FFN updates. Apply the shared
  and routed sum's BF16 rounding before the FP32 cut,
  then write all three streams and form the normal reads.
  Reuse the direction sidecar, including per-lane selection
  in compact verifier calls. Check the native arithmetic
  against a host oracle and require the original bits for
  every disabled column. Bind the static adapter first,
  then the dynamic gate and fitting route (§16.8).

- **Built (2026-12-19, Codex)** — `6dee67dd6`, claim
  `e94865a42`. Added the fused direction cut to
  `include/infernix/ops/wide_residual.h`,
  `src/ops/wide_residual/wide_residual.cu` and
  `tests/ops/test_wide_residual.cpp`. Each column uses its
  compact lane's switch. The reduction is FP32 over the
  BF16 update or rounded sum. Only an enabled write
  subtracts the projection. No extra stream-sized buffer.
  - Windows RTX 5090, CUDA 13.4.92, MSVC Release. Shared
    ablation and LoRA window, 07:16:43 UK. Ran
    ```powershell
    build_native_target.bat infernix-serve infernix infernix-perplexity infernix-certify infernix_bench infernix_score_schema_test infernix_option_matrix_test infernix_ops_elementwise_test infernix_mistral5_ablate_real_test infernix_mistral5_lora_test infernix_mistral5_chain_real_test
    .\build-windows\tests\Release\infernix_ops_elementwise_test.exe wide_residual
    ```
    Both passed. C4244 converting integer zero to optional
    float in three model tests, changed to float literals.
    FP64 host oracle on BF16 inputs, H3072, T1/16/226, one
    or two reads, with and without a second update. Checked
    every stream bit for exactly representable projections
    and norm rounding bounds including relative L2 ≤0.002.
    Mutated signs, shuffled lane IDs, replayed the graph
    disabled and enabled, split T226 at 97. Disabled streams
    were identical to stock. Invalid directions and selectors
    rejected. No compiled mutation, arbitrary dense direction
    error sweep or isolated performance measurement.
    Design checks used the PowerShell link and table scan,
    `git diff --check` and `git diff --cached --check`.

- **Built (2026-12-18, Codex)** — `37e8db185`, lossless WS5 component.
  `include/infernix/ops/wide_residual.h`, `src/ops/lossless/lossless_ops.cu`,
  `tests/ops/{test_lossless_ops.cu,lossless_ops_oracle.py}`.
  Exact three-stream read, expand
  and write operations under §9.11. Preserve SQ5's BF16 coefficients,
  branch and retained products and the FP32 addcmul boundary. Round the
  exact three-term dot to BF16 once and use the exact mean of the BF16
  squares rounded to FP32. FP32 epsilon addition, correctly rounded
  rsqrt, FP32 normalization with BF16 rounding before the norm weight.
  Compare every output and stream word with a rational oracle.
  - Windows CPU, Python 3.11.15, `python.exe -m py_compile tests/ops/lossless_ops_oracle.py`
    and `python.exe -B -` importing the same module and iterating
    `wide_residual_cases()`. Eight combinations, 442,368 stream and
    readout words. Checked sizes, that the read-only case left all
    streams intact, that its cancellation example gave a nonzero read,
    that addcmul rounded to 0x3f96, and that requesting a second read
    preserved the first. CPU arithmetic mutations in the same
    interpreter: FP32 left-to-right on [2^49, 1/2, −2^49] returned
    zero versus 1/2 exact. Direct BF16 rounding of the sum at the
    addcmul midpoint returned 0x3f97 versus 0x3f96 via FP32.
  - GPU command under §9.11. All 442,368 words matched.
    No public lossless selection, performance data or verification of
    coefficient folding from logits here.

- **Built (2026-12-18, Codex)** — `19527294e` claim, `540ec8e92` implementation.
  `src/models/mistral5/{config.*,load/wide.*,execution/block.*}`,
  `tests/models/mistral5/{test_config.cpp,test_prefix_real.cpp}`. Check the
  retention limit and fold the per-stream logits once. Expand, write and read
  across dense, absent and shared FFN boundaries. See §5.1 for commands.
  - Real four-token opening M-M-M, then both reads at *E. All three
    weight sets passed split execution bit for bit on three streams,
    both reads and both GDP state planes. The normalized reads versus FP64
    over the resulting streams had relative L2 from 0.001673 to 0.001816 after the activation fix
    (0.001675 to 0.001815 before it). The fix changes some hidden bits. All 40
    blocks bound. The prefix check does not run the other 37 blocks.
  - A missing first write changed the downstream read. A retention limit
    above one was refused. Whole-model agreement with the fork remains open.

- **Built (2026-12-18, Codex)** — WS5, commit `b2b46d9d9`. Eight BF16 variants cover expansion,
  read-only access, one update or a two-branch update, each with one or two normalized reads.
  Files are [wide_residual.h](../../include/infernix/ops/wide_residual.h),
  [wide_residual.cu](../../src/ops/wide_residual/wide_residual.cu),
  [sources.cmake](../../src/ops/wide_residual/sources.cmake), [src/ops/CMakeLists.txt](../../src/ops/CMakeLists.txt),
  [test_wide_residual.cpp](../../tests/ops/test_wide_residual.cpp) and [tests/ops/tests.cmake](../../tests/ops/tests.cmake).
  The model owns coefficient folding and the Program owns the streams, outputs and cross-stream join.
  **Device tests passed after the write fix in `c00df8c7e`.** The original check record covers the shared Windows
  RTX 5090 machine, MSVC Release, CUDA 13.4, `sm_120a`, Python 3.11.
- **Call sequence.** Give `wide_residual_expand` the BF16 embedding on device and a contiguous
  `[9216, T]` BF16 destination (feature `s*3072+d`). This initializes all three streams and emits the first
  normalized input. Use `wide_residual_boundary` for each subsequent in-place write and its following
  reads. Pass the mixer's update alone for the FFN read. After a MoE, join both branches first and pass
  routed as `update` and shared as `extra`. Request two reads for the next MoE block's attention and
  shortcut. Use one for a dense block or the head. `wide_residual_read` also accepts existing streams
  without a write. Every variant emits one or two independent contiguous `[3072, T]` BF16 outputs.
- **SQ5.** Fold σ(r), γ and 2σ(w) in FP32 at load and pass their rounded BF16 words by value. With B
  denoting BF16 rounding, the native path in `wide_residual.py` forms `U = B(routed + shared)` for MoE
  and `Y_s = B(F(B(γ_s X_s) + B(2σ(w_s)) U))` via addcmul, F rounding to FP32 (the product is exact).
  Each read forms `z = B(Σ_s B(σ(r_s)) Y_s)` in stream order. The native `ir/ops/layernorm.py` then gives
  `B(weight · B(z / sqrt(mean(z²) + 1e-5)))`. The kernel uses the stored-precision streams in registers,
  FP32 dot products and a fixed FP32 tree.
- **Write rounding fixed (2026-12-18, Claude, reviewing `b2b46d9d9`).** The commit's BF16 FMA rounded the
  write once, straight to BF16. Native BF16 `addcmul` rounds to FP32 first, and the two differ where FP32
  lands on a BF16 midpoint. A CPU torch probe (`.local/nemochonk/scripts/probe_addcmul_rounding.py`)
  matched FP32-then-BF16 on all 400,000 random BF16 triples; one rounding differed on 6. The kernel now
  adds in FP32 with an FMA and casts. The original fixtures kept every sum exact in FP32, so they could
  not tell the two apart. The T=226 run now holds one midpoint write (`0.875 · 1.34375 = 150.5/128` plus
  a retained term near `2⁻⁴⁰`), which `b2b46d9d9`'s write fails. **Verified on the device (2026-12-18
  06:41, RTX 5090, CUDA 13):** `infernix_ops_elementwise_test` passes with the fix; with `b2b46d9d9`'s write
  restored it fails at `T=226 mode=2`; on CUDA, torch's `addcmul` again matched FP32-then-BF16 on all
  400,000 triples (6 differ from one rounding).
- **Device review of Codex's three ops (2026-12-18 06:41, Claude; RTX 5090, CUDA 13, MSVC Release).**
  `load_weight` (`56dfafba7`, §6.3, with the checkpoint fixture), the fixed `wide_residual` and
  `qsa_index_fp8` (`cabba8e9e`, §9.5) pass their test members on the device. A mutant of each fails on its
  own mismatch text: no underflow rule in the Q8 scale, a single-rounded read, the FP8 exponent's
  `frac > 96` widened to `>= 96`. The PDL check passes on the three objects, which use no stack (15-47
  registers). The "pending" lines in those commits' records predate this run
  (`.local/nemochonk/scripts/verify_codex_window.ps1`).
- **Launch and traffic.** One 384-thread CTA per column, eight features per thread, one CTA barrier,
  no workspace. All global loads follow `pdl::enter()`. One update and one read move 48 KiB of
  activations per column (three streams in and out, update and output). Add 6 KiB each for an extra
  branch and a second output, plus 6 KiB of norm weights per read before caching. These are logical
  bytes. The earlier 43 KiB estimate and its time projection undercounted the transfers.
- **Checks run for `b2b46d9d9`.** The build and host test passed. CTest discovery returned one test
  (`infernix_wide_residual_test`, number 550 at the time). Discovery did not execute it. To repeat, follow
  `E:\Infernix\.local\nemochonk\codex-gpu-protocol.md` before building or using the GPU, including
  the separate build lock. These commands use the design worktree root.

  ```powershell
  $env:VIRTUAL_ENV = (Resolve-Path ../../.local/venv311-cuda).Path
  $env:Path = "$env:VIRTUAL_ENV\Scripts;$env:Path"
  .\build_native_target.bat infernix_ops_elementwise_test
  .\build-windows\tests\Release\infernix_ops_elementwise_test.exe wide_residual --host-only
  ctest --test-dir build-windows -C Release -N -R '^infernix_wide_residual_test$'
  $obj = 'build-windows/src/ops/CMakeFiles/infernix_ops.dir/Release/wide_residual/wide_residual.cu.obj'
  $dump = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\cuobjdump.exe'
  & "$env:VIRTUAL_ENV\Scripts\python.exe" tools/cuda_stack/check_pdl_wait.py check $obj --cuobjdump $dump
  & $dump --dump-resource-usage $obj
  & $dump --dump-sass $obj
  ```

  - **Host and mutations.** The host test passed the FP64 oracle against the pinned CPU PyTorch
    column and refused invalid shape, dtype, alignment and column count. An inline
    `& ../../.local/venv311-cuda/Scripts/python.exe -` PyTorch probe used the eight-feature tile
    in the test repeated 384 times. Compared with `torch.addcmul(x*g, u+v, w)` and native RMSNorm,
    skipping the BF16 retained-product cast changed 1,536 stream words, skipping the branch-sum
    cast changed 384 and skipping the pre-weight norm cast changed 1,536 output words.
    These were CPU expression comparisons. No CUDA mutant was built or run.
  - **Compiled code.** The first PDL command placed the object after `--cuobjdump` and failed
    argument parsing. The order above passed for all eight kernels, zero loads before the wait.
    Initial SASS showed four strided loads per aligned pack. An explicit `uint4` fixed that.
    Final SASS has 38 global loads and 30 stores across the eight variants, all 128-bit.
    Using one in-place stream pointer raised the highest register count from 40 to 48.
    Final counts are 30–48 registers per thread, 1,072 or 1,120 bytes shared per CTA and zero
    local or stack bytes. No timing comparison was made.
  - **Source and documentation.** `git diff --check` and `git diff --cached --check` passed on
    the selected paths. An inline PowerShell scan using `Get-Content docs/maintainer/mistral5_nano-design.md`
    checked relative links, heading anchors and table widths. All 39 local links resolved and the
    tables passed.
  - **Repeat the GPU check.** Under the GPU lock, run
    `.\build-windows\tests\Release\infernix_ops_elementwise_test.exe wide_residual`.
    Require `OK wide_residual CUDA` and exit 0. Exit 77 means skipped. The test covers T = 1, 16
    and 226, exact stream words on the fixtures, an FP64 norm oracle, output guards, captured
    replay at 16 and a bitwise 97 + 129 split at 226.

  **Open.** Claude's device review above covers the corrected Op, replay and the width split.
  Timings, model wiring, optional Q8 output and the `--lossless`
  exact-sum extension of `lossless_hc_*` remain separate work.

### 9.5 Per-token sparse indexer (D8)

- **Built (2026-12-18, Codex)** — `24d606f01`, initial claim
  `f377e4898`. `src/models/mistral5/program/{chain,generation,score}.cpp`,
  `src/models/mistral5/execution/{projection.h,sparse_mqa.cpp,sparse_mqa.h}`,
  `include/infernix/ops/qsa_index_select_fp8.h`,
  `src/ops/qsa/qsa_index_select_fp8.cu`,
  `tests/{models/mistral5/test_sparse_mqa.cpp,ops/test_qsa_index_select_fp8.cpp}`.
  Use actual positions in eager calls, elide dense query scoring
  while still writing keys and process single shards up to 65,535
  columns without scratch. §9.11 covers the lossless cases.
  - Windows RTX 5090 sm_120a, CUDA 13.4.92,
    MSVC Release under the lock protocol, §2 artifact and §11 corpus.
    First build used the individual CTest names
    `infernix_qsa_index_select_fp8_test` and `infernix_linear_mxfp8_a16_test`
    in place of both family targets below and omitted the landing test.
    CMake regenerated successfully with PDFium absent, Ninja rejected
    the first unknown target. Retried with the actual family targets.
    ```powershell
    build_native_target.bat infernix_bench infernix-serve infernix infernix_ops_attention_test infernix_mistral5_sparse_mqa_test infernix_ops_linear_test infernix_mistral5_sparse_real_test infernix_mistral5_pair_real_test infernix_mistral5_prefill_real_test infernix_mistral5_chain_real_test infernix_mistral5_generation_real_test infernix_expert_landing_test
    $t='.\build-windows\tests\Release'
    $env:INFERNIX_TEST_MISTRAL5_CORPUS="$base\r1-4096.ids"
    & "$t\infernix_expert_landing_test.exe" # §9.8 negative control
    & "$t\infernix_ops_attention_test.exe" qsa_index_select_fp8
    & "$t\infernix_mistral5_sparse_mqa_test.exe"
    & "$t\infernix_ops_linear_test.exe" linear_mxfp8_a16
    & "$t\infernix_mistral5_prefill_real_test.exe"
    & "$t\infernix_mistral5_sparse_real_test.exe"
    ```
    The corrected build first failed C3861 on CUDA_CHECK. Included
    core/device.h, retried the same command after peer release and a
    new quiet interval. Build passed. Also ran §9.9's WSL probe after
    the build. Selection passed including 129 columns over the
    2,048 boundary and changed graph positions. Removing cancellation,
    ignoring key scales, taking absolute factors and reversing ties
    displaced 435/1111/1278/2048 winners respectively. The ordinary
    mixer passed 10 cases, BF16 and blocked caches, fused and separate
    index weights, including the 2,048th key changing the next query.
    See §9.9 and §11 for the other test results. Performance effects
    measured jointly, no isolated speed claim.

- **Claimed (2026-12-19, Codex)** — Group more sparse queries at
  medium contexts within the 34 MiB cap. The 16K trace in §16.9
  spends 766.85 ms on 8192 calls to `score_shards`. Preserve
  the ordered IDs, the exact path, the one-shard case and the
  workspace envelope for any tighter graph bound.

- **Built (2026-12-19, Codex)** — `4286a5be7`. In
  `src/ops/qsa/qsa_index_select_fp8.cu` reuse the same
  maximum of 2176 lists, including intermediate lists, across
  as many whole queries as fit. A single shard still needs
  no scratch. Two shards admit 1088 queries per group, up
  from 16. The maximum remains 34 MiB but at 16384 keys
  and 16384 queries the Op now asks for 34 MiB instead of
  512 KiB. Reserve unused list remainders so a tighter
  execution bound never needs more than the plan.
  - Same RTX 5090, Windows MSVC CUDA 13.4 build as
    `9193d00f7`. Extended `tests/ops/test_qsa_index_select_fp8.cpp`.
    `infernix_ops_attention_test.exe qsa_index_select_fp8`
    passed. Native and exact IDs and counts against FP64
    on independently decoded FP8, exact masks and guards,
    eager and graph replay with changed positions and page
    rows. New groups at 16384 keys × 1096 columns and
    133121 × 120 crossed the scratch boundaries. Both
    requested 35651584 B. Monotone over all 128 shard
    counts at seven column counts. One-byte-short and short
    table rejected. CPU oracle mutations to half ReLU,
    omitting scales, unsigned factors and reversed ties
    displaced 435, 1111, 1278 and 2048 winners. No device
    fault injection. `git diff --cached --check` passed.
    §16.9 measures the combined change with GDP. No isolated
    whole-model speed claim or million-token timing.

- **Built (2026-12-18, Codex)** — WS2 paged FP8 scoring, shard selection and merge.
  Claim `4553d365f`, implementation `ddde72560`. Files `include/infernix/ops/qsa_index_select_fp8.h`,
  `src/ops/qsa/qsa_index_select_fp8.cu`, `src/ops/qsa/sources.cmake`,
  `tests/ops/test_qsa_index_select_fp8.cpp` and `tests/ops/tests.cmake`.
  - `qsa_index_select_fp8` takes the signed query factors and separate index pages from
    `cabba8e9e`. Each 16-lane group computes a complete FP32 dot per head before ReLU,
    accumulates the weighted heads in order and multiplies once by the key scale.
    Four radix passes on signed score order find the cutoff. A prefix scan admits the
    earliest ties and emits ascending logical IDs. Counts follow QSA (−1 through 2,048
    visible keys, then 2,048). No decoding of masked keys or host reads of positions.
  - This implements the §25.2 item 5 candidate with **8,192** keys per shard so the
    scores occupy 32 KiB of shared memory. A 16-way merge needs at most two levels.
    `qsa_index_select_fp8_scratch_bytes` returns zero through 8,192 keys. At 1,048,576
    it reserves 128 leaf and 8 intermediate lists × 2,048 entries × 8 B = 2,228,224 B
    per column, capped at 16 columns (34 MiB reused across groups). This exceeds the
    64 Ki-key example's list space. The final IDs and counts are caller outputs.
  - **Checks** on the shared Windows RTX 5090, SM120a, MSVC Release, CUDA 13.4.
    Reproduce from the worktree root under the shared GPU and build protocol.

    ```powershell
    $env:VIRTUAL_ENV = (Resolve-Path ../../.local/venv311-cuda).Path
    $env:Path = "$env:VIRTUAL_ENV\Scripts;$env:Path"
    .\build_native_target.bat infernix_ops_attention_test
    .\build-windows\tests\Release\infernix_ops_attention_test.exe qsa_index_select_fp8
    $obj = 'build-windows/src/ops/CMakeFiles/infernix_ops.dir/Release/qsa/qsa_index_select_fp8.cu.obj'
    $dump = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\cuobjdump.exe'
    & "$env:VIRTUAL_ENV\Scripts\python.exe" tools/cuda_stack/check_pdl_wait.py check $obj --cuobjdump $dump
    & $dump --dump-resource-usage $obj
    ```

    Release build passed. It compiled the test and linked against the current CUDA object
    in the shared build (`Get-Item` on source and object showed 10:16:37 and 10:18:06).
    The first wait restarted for GDP. The logged window ran 10:22:47–10:22:52 after 200 s
    clear and both locks were released. All 18 cases passed (`OK qsa_index_select_fp8 CUDA`).
    Independent E4M3 decoding, FP64 scores and a global CPU partial sort agreed on every
    ordered ID and count. Cases cover the 2,048/2,049 transition, 8,192 and 131,072 ±1,
    512 Ki and 1 Mi keys, T = 1 through 17 at selected widths including 15/16/17, mixed
    pages and lengths, full-dot cancellation, signed zeros, equal scores, a one-ULP gap,
    scale extremes and wide-range codes with folded weights. Four fixtures also replayed
    CUDA Graphs twice, with new positions and table rows on the second replay. Untouched
    dense slots, inputs, guard bytes and rejection of invalid capacities and tables passed.
    PDL checked both kernels with zero early loads or unreviewed origins. Resource dump
    (registers per thread, shared bytes per CTA) gave (64, 37,040) for scoring and
    (39, 4,272) for merge, both with zero stack and local bytes.
  - **Mutations** in the same test's CPU oracle. Applying ReLU separately to the two
    halves displaced 435 winners, omitting key scales displaced 1,111, using absolute
    weights displaced 1,278 and preferring higher IDs displaced all 2,048 on the tie
    case. All four changed the expected sets. No CUDA mutant was compiled.
  - **Source checks** passed on the same host. `clang-format --dry-run -Werror include/infernix/ops/qsa_index_select_fp8.h src/ops/qsa/qsa_index_select_fp8.cu tests/ops/test_qsa_index_select_fp8.cpp`,
    `git diff --check` and `git diff --cached --check` on the listed paths and this document,
    plus the PowerShell local link, anchor and table-width scan of this document (54 links).
  - **Open** — Program integration, the bounded tensor-core screen, sparse MQA (§9.6),
    upstream and lossless parity, real-checkpoint testing and timing against the other
    selectors. Selection is exact for this Op's finite FP32 score order. General FP32
    rounding can change close rankings relative to FP64. No production route selected.

- **Built (2026-12-18, Codex)** — WS2 FP8 index preparation, commit `cabba8e9e`. Source and
  tests are committed. **Device tests passed in Claude's 06:41 review (§9.4, `5b832bb38`).** Files include the
  [Op contract](../../include/infernix/ops/qsa_index_fp8.h), [four CUDA variants](../../src/ops/qsa/qsa_index_fp8.cu),
  [Op registration](../../src/ops/qsa/sources.cmake), [oracle suite](../../tests/ops/test_qsa_index_fp8.cpp)
  and [CTest registration](../../tests/ops/tests.cmake).
  - **Query.** After the 3,072-wide input LayerNorm and `wq_b`, call `qsa_index_query_fp8` with
    BF16 `[128,4,T]`. Each warp writes one E4M3FN head. A null weight operand returns four raw
    FP32 scales per token. Passing the BF16 weight projection returns the signed factors
    `RN32(RN32(w_h · q_scale) · RN32(1/√512))` instead. Apply the factor to the ReLU of the
    complete unscaled head dot. The selector still needs to apply the key scale.
  - **Key.** `qsa_index_key_fp8` accepts either normalized BF16 `[128,T]` or the raw projection
    and affine LayerNorm operands. The latter rounds to BF16 after the affine transform and
    before finding the maximum. Both key and weight inputs allow slices of the merged `[132,T]`
    projection. Supply distinct physical token slots from the Program, negative for inactive
    columns. The two planes consume 128 code bytes and four scale bytes per slot on 64-token
    pages. The kernels use no workspace and do not mutate the existing pooled QSA path.
  - **Scale rule.** Neither trunk nor MTP in the checkpoint specifies a floor. The fork's
    `transformers_utils/configs/mistral.py` sets both to zero, overriding the indexer class's
    `1e-10` defaults. An all-zero row has scale zero. Otherwise use the smallest normal FP32
    power of two that covers the peak at 448. This includes the minimum normal scale when
    `amax / 448` is subnormal. At the exact 448 boundary, keep the current exponent.
  - **Checks run on the shared Windows RTX 5090 machine, CPU only.** Inline Python 3.11 probes
    (`& ../../.local/venv311-cuda/Scripts/python.exe -`, standard library) read the explicit
    `NemoChonk-Nano-95B-A7B-Preview/params.json` trunk and MTP settings. For all 32,640 finite
    BF16 magnitudes, the proposed exponent rule matched both the coverage bound and the
    reference `(bits32(amax/448) + 0x7fffff) & 0x7f800000`. The E4M3 lattice oracle matched
    an independent search over 127 values for 17,377 BF16 magnitudes through 448 and all
    126 midpoints. Review caught a zero-case error in the test oracle (magnitude 40 for zero)
    before this check. It now handles both signed zeros explicitly. All tested slot maps had
    unique active addresses.
  - **CPU mutations.** Replacing the fraction test `> 96` by `>= 96` changed 246 scales,
    a `1e-10` floor changed 11,873 and truncating the exponent changed 7,626. Omitting the
    BF16 cast after key normalization changed 126 quantized values across the 40 distinct
    fixture rows. A preliminary ±2⁻²⁰ absolute probe straddled BF16 thresholds in two rows.
    Varying FP32 reciprocal square root by up to two ULPs in either direction instead changed
    zero BF16 words on these dyadic inputs. These checks exercised formulas only. No CUDA
    mutation was compiled.
  - **Source checks passed.** `clang-format --dry-run -Werror include/infernix/ops/qsa_index_fp8.h src/ops/qsa/qsa_index_fp8.cu tests/ops/test_qsa_index_fp8.cpp`,
    `git diff --check` and `git diff --cached --check` on the selected paths. The inline PowerShell
    link, anchor and table scan of `docs/maintainer/mistral5_nano-design.md` passed.
  - **Device checks.** The initial Codex attempt stopped when the shared lock returned during
    observation. Claude subsequently built and ran the test and PDL check on the RTX 5090,
    CUDA 13, MSVC Release (`.local/nemochonk/scripts/verify_codex_window.ps1`). Both passed.
    The device test caught the `>= 96` mutant. Follow `E:\Infernix\.local\nemochonk\codex-gpu-protocol.md`
    before running the following from the worktree root. Require exit 0 and `OK qsa_index_fp8 CUDA`.
    Exit 77 means skipped.

    ```powershell
    $env:VIRTUAL_ENV = (Resolve-Path ../../.local/venv311-cuda).Path
    $env:Path = "$env:VIRTUAL_ENV\Scripts;$env:Path"
    .\build_native_target.bat infernix_ops_attention_test
    $obj = 'build-windows/src/ops/CMakeFiles/infernix_ops.dir/Release/qsa/qsa_index_fp8.cu.obj'
    $dump = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\cuobjdump.exe'
    & "$env:VIRTUAL_ENV\Scripts\python.exe" tools/cuda_stack/check_pdl_wait.py check $obj --cuobjdump $dump
    & $dump --dump-resource-usage $obj
    .\build-windows\tests\Release\infernix_ops_attention_test.exe qsa_index_fp8
    ```

    The test compares exact codes and FP32 bits, post-affine BF16 values through their encoded
    outputs, input preservation and untouched cache slots. Query T = 1, 16 and 8,160 includes
    all finite peaks and graph replay at 16. Key T = 1, 3, 4, 5, 16 and 129 includes changed
    graph slot maps across pages. Performance, R1 parity, lossless qualification,
    Program wiring, scoring, top-k selection and sparse attention remain open.

- **Nearest kernels.** `src/ops/qsa/qsa_select.cu`:
  - the tensor-core screen: 64 query rows × 64 keys, 2 stages, 32 KiB, 2 CTAs/SM, `mma_bf16`;
  - the exact FP32 score kernel;
  - the radix select: a 2,048-bin histogram, a filter, an 8-bit radix select over `(score, ~id)` keys, and a band
    re-score that keeps the ids bit-identical to the exact select;
  - `qsa_prepare.cu`, one warp a task.
- **Changes** (each concrete in the code):
  1. Ratio 1: the `ratio > 1` checks go (`qsa_select:1340`, `qsa.cu:1110`). Pool and tail kernels vanish; screen
     addressing degenerates cleanly.
  2. **Per-head weights, in the reference's reduction order.**
     - **Order.** For each head, reduce all 128 feature products to the full dot `d_h = q_h·k`; apply ReLU to `d_h`;
       multiply by the signed head weight `w_h`; then sum over the 4 heads.
     - ReLU never applies per lane or to a partial dot. A dot split into +2 and −3 gives 0, while per-lane ReLU would
       give 2 and could change the selection.
     - **Frozen points.** The placement of the positive scales (the FP8 key scale, `q_scale`, `(128·4)^-1/2`) and the
       FP32 accumulation order are frozen per route:
       - against the reference for `--reference`;
       - against the exact-route oracle for `--lossless`.

       Moving a positive power-of-two scale across the ReLU is exact in real arithmetic, but bit parity in the
       implemented dtype is shown by test, not assumed.
     - **Binning.** w_h can be negative, so the radix select bins signed scores on bits [31:21] with the sign. The
       screen's bound is in item 7.
     - **Fixtures.** Cancellation (dots of mixed-sign partials), signed zero, scale edges (the largest and smallest
       key scales), and lower-id ties. Each compares the **ordered selected ids** with the exact selector, not only
       score tolerances.
  3. **LayerNorm with bias.** For the index query, on `wq_b`'s **input**: the 3,072-wide normed hidden state, before
     the GEMV (its prologue, or one small kernel a token). `wq_b` therefore is not in the q/k/v parent
     (`mistral_large5/nvidia/indexer.py:658`, `sparse_mqa.py:801-810`). For the key, after `wk`, at write time: one
     warp a 128-wide row.
  4. **FP8 keys and queries** per the reference (SQ2): q per head and k per token rounded to E4M3 with power-of-two
     scales.
     - The screen widens FP8 keys exactly to FP16 in registers (bytes halved against BF16).
     - A true FP8×FP8 `kind::mxf8f6f4` screen is a candidate if its bound keeps the band within the candidate buffer.
  5. **1M keys.**
     - The above-bin bitmap is 128 KiB at 1M blocks and exceeds shared memory, so it moves to global scratch (or to
       per-slice compacted lists).
     - The score scratch (4 MiB a column at 1M) is replaced by a histogram fused into the screen epilogue plus a
       second pass emitting only scores at or above the threshold bin. The alternative, FP16 scores, is measured
       against it.
  6. **Decode at long context.** The SIMT score route switches to the tensor-core screen at any width when the context
     is large: keys on M, (column, head) on N.
  7. **A conservative, bounded signed screen.**
     - **Per-head interval.** For each head the screen encloses the true dot in an interval [L_h, U_h], accounting for
       FP8 conversion and scaling and the screen's arithmetic error.
     - **Score bounds.** A head's upper contribution is `w_h·max(0, U_h)` for `w_h ≥ 0` and `w_h·max(0, L_h)` for
       `w_h < 0`; the lower bound takes the other endpoint. These sum to a key's score interval.
     - **Discard threshold.** A k-th lower bound taken from eligible keys is a safe threshold only with rounding
       guards and the lower-id tie rule. Keys whose upper bound is below it are discarded; the rest go to exact
       re-scoring.
     - **Fallback.** A full candidate buffer, an inconclusive interval or an unsupported numerical case (non-finite
       scale) sends the column to the exact tiled selector. Keys above the threshold are never truncated.
     - **The exact selector stays the baseline.** The screen is registered only where it measures faster.
- **Scaling [E].**
  - Decode scan: 1M × 132 B ≈ 128 MiB a layer-token, ~80-90 µs.
  - Prefill: ~88 G pairs/s measured on the QSA screen, so a 1M prompt's last 4K chunk takes ~49 ms a layer.
  - A histogram plus re-scan can approach two sweeps of the keys while saving scratch. Phase 4 measures one-token
    decode and the final 4K of prefill at 128K, 512K and 1M for the exact selector and the screen, recording the
    survivor rate, the fallback rate and the bytes actually read.
  - **Shard top-K (a candidate from §25.2 item 5).** Each contiguous shard keeps its best 2,048 eligible keys under the
    exact route's order (FP32 score, then the lower global id), and a merge selects among the winners. A key discarded
    in its shard already has 2,048 eligible keys ahead of it, so it cannot win globally. At 1 Mi keys and 64 Ki-key
    shards the winner lists are 16 × 2,048 × 8 B = 256 KiB a query against 4 MiB of dense FP32 scores: a bound on the
    winner list, not on total scratch or time. Phase 4 measures it beside the screen and the histogram selector on the
    identical score path (128K, 512K and 1M; single, verify and mixed lane widths; all scratch and bytes), with causal
    masks, tail shards, signed zeros and equal scores. The screen stays the expected fast path unless the measurements
    reverse that.
  - Upstream's speed on SM90/100/103 is no SM120 gate: the fork's README lists those parts only.
- **Qualification.**
  - `tests/ops/test_qsa_select.cu`: FP64 oracle, screen-bound check, ties, candidate overflow, contexts to 1M.
  - Added fixtures: signed weights, FP8 keys, ratio 1, and the item 2 and item 7 cases (negative, near-zero and
    cancellation-heavy scores), each comparing ordered ids with the exact selector.
  - Bench `qsa_attention_bench --select-only --bound`.

### 9.6 Sparse MQA attention (16 heads over one KV head, d 256, NoPE)

- **Claimed (2026-12-19, Claude)** — Tensor-core INT8 sparse MQA at every width, replacing the scalar 16/1 INT8
  instance. In §11's 16,384-token trace the prompt makes 8,192 scalar calls of 16 columns: 699 ms summed, and 538 ms
  of the 3,341 ms span with nothing else running. Port `blocked_mqa_kernel`'s schedule (32 fixed splits, one merge) to
  the INT8 group-64 planes, with the query rotated into the keys' Hadamard domain and carried as two BF16 terms. A
  column's bits must not depend on its call's width. Check against the FP64 oracle at every tested width, isolated
  columns against their batch, pooled INT8 unchanged, and prompt and drafted decode against the current build in both
  orders.

- **Built (2026-12-19, Claude)** — INT8 sparse MQA on tensor cores, claim `e328ba74f`. Files
  `src/ops/qsa/{int8_mqa.cuh,qsa.cu}`, `include/infernix/ops/qsa.h`, `src/models/mistral5/execution/sparse_mqa.cpp`,
  `tests/ops/test_qsa.cpp`, `bench/ops/qsa_attention_bench.cu` (`--mqa-batch`). One CTA scores 16 heads x 64 positions
  (49 KiB, two CTAs an SM). 32 fixed splits a column at every width, so INT8 no longer slices prompts into 16 columns.
  Route bits change: INT8 output can differ from earlier builds. It stays request-invariant.
  - Windows RTX 5090, MSVC, CUDA 13.4 Release. `infernix_ops_attention_test qsa --part mqa` passed against the FP64
    oracle at all eight INT8 widths (worst max error .86 of its cap, L2 .00165–.00172), with columns 0, n/2 and n−1 alone
    equal to their batch bit for bit at every INT8 width above 1. `qsa --part int8` (pooled INT8) passed. The first run
    failed in VQ2 because the test's isolated-column check had lost its guard for VQ calls. Fixed in the test, no kernel
    change. No fault was injected into the new kernel.
  - `check_pdl_wait.py` on `qsa.cu.obj`: no load before its wait. No stack operations in the kernel's SASS.
  - Served wide K1 test (4096, 8192 and 16384 chunks, equal logits and successors) passed.
  - Op, cold L2, context 8192 / 131072, µs a call: width 1 13.4 / 15.5, 4 15.5 / 17.0, 8 19.6 / 21.1, 16 29.3 / 31.3, 256
    300 / 310. A width of 4096 took 4770 µs with 64 columns of partials held, 4497 with 128 and 5035 with 256. 64 stays:
    128 would save about 2 ms of a 4096-token prompt and take 32 MiB more scratch.
  - Engine, old / new / new / old processes of three repetitions, K3, served, INT8, equal frames. Both new runs, medians
    against the old ones:

    | Case | TTFT | Decode tok/s | Total time |
    | --- | --- | --- | --- |
    | pp16384, chunk 16384 | −10.84% / −10.55% | – | – |
    | pp4096, chunk 4096 | −2.99% / −2.64% | – | – |
    | conv, 39 + 127 tokens | −20.37% / −20.46% | +6.73% / +6.45% | −6.79% / −7.98% |

    **Corrected 2026-12-19 (later the same evening).** The new binary also held the per-unit KV, RAM pressure and prompt
    staging changes, so these rows are the build's, not the kernel's alone. On conv the kernel cannot explain the gain:
    attention was 5.7 of 837 ms in §16.9's trace, and the new bits changed the history (one round and some misses
    fewer). On pp16384 a fresh trace of the default route has `int8_mqa_kernel` at 61 ms with nothing beside it,
    against 538 for the scalar kernel in an earlier trace of the opt-in MMA route.

    Better in all 18 pairs. The smallest TTFT gain of a pair was 0.12% (conv, whose repetitions vary with the expert
    cache). The new bits changed conv's route a little: 66 of 183 drafts accepted against 65 of 184, and 32,662 routed
    records against 32,585. Not measured: other KV storages (unchanged code), more than one lane, and quality on the
    evaluation windows. The accuracy evidence is the Op oracle only.
  - Quality, added the same evening. `infernix-certify prefill <full> --weights served --kv-dtype int8 --prefill-chunk
    4096` on §14.4's eight windows and mask, against `a16-int8-a` (scalar kernel): mean KL .0685 → .0720, clipped .01220
    → .01227, flips 5.631% both, p99.9 8.75 → 8.64, mean ΔNLL −.0040 → −.0019. Lower mean KL in three windows of eight.
    Nearly all of the rise is window 24 (chat, .4615 → .4869), which dominates every arm. No noise floor at this size
    of change is established. The gate fails as it did before (upper .2041, control .1937, budget .1715).

- **Built (2026-12-18, Codex)** — direct FP8-blocked sparse MQA, claim
  `4621b899f`, implementation `2b5ef8bda`. Files `include/infernix/ops/qsa_mqa_fp8_cache.h`,
  `src/ops/qsa/{blocked_mqa.cuh,qsa.cu}`, `tests/ops/test_qsa_mqa_fp8_cache.cpp`,
  `bench/ops/qsa_attention_bench.cu` and `bench/README.md`.
  - `qsa_mqa_fp8_attention` consumes §13's 528-byte interleaved records directly.
    Eight warps score 64 positions for 16 heads. BF16 tensor cores widen E4M3
    pairs exactly. Scale K after each 128-wide dot and fold V scales into the
    probabilities. A second MMA carries the BF16 rounding residual. Use the
    FP32 split merge with the same 32 partitions for every call. At most 16
    columns of scratch (8,454,144 B), reused in order for wider prompts.
  - **Checks** on Windows RTX 5090 SM120a, MSVC Release, CUDA 13.4. With
    the venv, `$test`, `$dump` and `$base` from the sparse MQA bullet below
    (`$base` ending in `/qsa`), under the GPU and build protocol, ran

    ```powershell
    .\build_native_target.bat infernix_ops_attention_test infernix_qsa_attention_bench
    & $test qsa_mqa_fp8_cache
    & $test qsa --part mqa
    & "$env:VIRTUAL_ENV\Scripts\python.exe" tools/cuda_stack/check_pdl_wait.py check "$base/qsa.cu.obj" --cuobjdump $dump
    & $dump --dump-resource-usage "$base/qsa.cu.obj"
    .\build-windows\bench\Release\infernix_qsa_attention_bench.exe --heads 16 --kv-heads 1 --storage fp8-blocked --contexts 8192,131072 --widths 1,8,16,17,256 --warmup 3 --repeat 15
    ```

    Build, both suites and the PDL scan passed (56 waiting kernels, no early
    reads or unreviewed origins). 60 registers per thread, 47,360 B shared,
    zero stack and local bytes. Independent stored-scale decoding and FP64
    attention at (width,batch) = (1,1), (8,2), (9,2), (17,1) gave relative L2
    0.001596, 0.001342, 0.001650, 0.001642 and max errors 0.003315, 0.015603,
    0.018179, 0.006699. No over-cap values. Isolated last columns matched
    batched results bitwise. Scoped `git diff --check` and `git diff --cached --check`
    passed on the listed paths and design, as did the inline PowerShell Markdown
    scan of 55 local links, anchors and table widths.
  - **Mutations.** Substituting the first 2,048 IDs for the final sparse
    selection changed results on every fixture. Restoring IDs restored every
    bit. Rejected a workspace short by one byte. No compiled source mutant.
  - **Timings.** Preselected IDs, median µs of 15 cold-L2 graph replays. At
    widths 1/8/16/17/256, 8K took 12.90/16.99/25.18/35.42/346.75 and 128K
    took 15.01/19.04/27.23/39.39/357.50. Width 17 needs another launch pair,
    256 needs sixteen pairs. Wide throughput, other KV formats on this kernel,
    R1 parity, lossless and Engine qualification remain open.

- **Built (2026-12-18, Codex)** — WS2 selector and sparse MQA graph handoff.
  Claim `826b0a9b9`, test `11f681048` in `tests/ops/test_qsa.cpp`. Two sequences of
  width 8 or 9 cross 2,048 and 8,192 keys at totals of 16 and 18 columns. Each
  graph prepares FP8 index queries and keys, appends one-head BF16 K and FP16 V,
  selects and passes the IDs to attention. Index and KV tables differ. One
  guarded workspace is reused in stream order. Replay swaps sequence order,
  retains two and zero proposals and writes opposite-sign replacement values.
  - **Checks** on the machine and commands in the one-head append bullet below
    (`infernix_ops_attention_test.exe qsa --part mqa` and source checks).
    Passed all four graph cases and all 66 MQA cases. IDs, counts, unused
    dense slots and guards exact. Against FP64 attention the four graph cases
    had relative L2 0.001839–0.001904, max absolute error 0.21873317. All 280
    over-cap elements per graph case were nearest BF16. Worst relative L2 over
    the original 66 cases was 0.002247 (FP8 first token).
  - **Mutations.** Replacing the index table with the KV table changed both IDs
    and outputs at each width. Restoring the table recovered both bitwise.
    No Program commit, cancellation, eviction, allocator, logits or model-level
    reproducibility test. The graph uses supplied normalized index keys.

- **Built (2026-12-18, Codex)** — WS2 paged D256 one-head KV append. Claim
  `47d0d2754`, implementation `43837a009`. Files `include/infernix/ops/kv_cache_append.h`,
  `src/ops/kv_cache/append/{geometry.cuh,kv_cache_append.cpp,launch.cu,bf16p_launch.cu,k8v4_launch.cu,nvfp4_launch.cu,vq2_launch.cu}`
  and `tests/ops/{test_kv_cache_append.cpp,test_kv_cache_bf16p.cpp,test_kv_cache_vq.cu}`.
  - Direct, whole-batch and internal masked appends select the actual 1/2/4-head
    specialization. One-head batches use the existing multi-row kernels, without
    per-sequence host dispatch. No extra scratch. Prefix and cyclic Ops remain separate.
  - **Checks** for this change, the §13 reference row and the graph test above ran
    together on the shared Windows RTX 5090, SM120a, CUDA 13.4, MSVC Release.
    From the worktree root under the GPU and build locks, using the venv and
    cuobjdump settings in the sparse MQA check below, run

    ```powershell
    .\build_native_target.bat infernix_ops_attention_test
    $test = '.\build-windows\tests\Release\infernix_ops_attention_test.exe'
    foreach ($op in 'kv_cache_append','kv_cache_vq','kv_cache_bf16p','qsa_mqa_fp8_cache','qsa_index_fp8','qsa_index_select_fp8') { & $test $op }
    & $test qsa --part mqa
    $base = 'build-windows/src/ops/CMakeFiles/infernix_ops.dir/Release'
    & "$env:VIRTUAL_ENV\Scripts\python.exe" tools/cuda_stack/check_pdl_wait.py check "$base/kv_cache/append/launch.cu.obj" "$base/qsa/qsa_index_fp8.cu.obj" "$base/qsa/qsa_mqa_fp8_cache.cu.obj" --cuobjdump $dump
    ```

    The first build failed before testing (MSVC C2039, wrong namespace for
    DeviceBuffer in the new reference test). Corrected to infernix::DeviceBuffer.
    Rebuild passed. `Get-Item` confirmed the shared build already had the KV
    launch, FP8 cache and index objects from 11:23:35, 11:32:13 and 11:32:14.
    All seven test invocations passed. PDL found zero early loads or unreviewed
    origins among 21 waiting kernels in the three objects. The successful GPU
    window ran 11:40:48–11:42:24 and released both locks.
    All three append suites passed. Direct checks compare independent codec
    results, including rotated INT8 K codes and scales, BF16 packing failures,
    VQ sinks, wraps and 1,100-token writes with automatic and forced 1/2/8 splits.
    Whole and masked calls matched separate direct appends byte for byte across
    eight formats at (width,batch) = (1,1), (9,3), (129,3). The comparison includes
    shuffled tables, zero and partial lengths, untouched pages, scales and guards.
  - **Mutations.** Swapping the first two device table rows changed the K plane
    in all 16 multi-sequence cases. No kernel source mutant. No one-head append
    timings, Engine binding or allocator qualification.
  - **Source checks** for all three changes. Scoped `git diff --check` and
    `git diff --cached --check` on the listed sources and design passed. The inline
    PowerShell local-link, anchor and table-width check passed (55 local links).

- **Built (2026-12-18, Codex)** — WS2 sparse MQA. Claim `5f7812b46`, implementation
  `abdf3ce4d`. Files `include/infernix/ops/qsa.h`, `src/ops/qsa/{qsa.cu,qsa_prompt.cu}`,
  `src/ops/kv_cache/append/{geometry.cuh,vq2_launch.cu}`, `tests/ops/{test_qsa.cpp,tests.cmake}`,
  `bench/ops/qsa_attention_bench.cu` and `bench/README.md`.
  - `qsa_mqa_attention` takes the §9.5 device IDs and counts directly with a separate KV
    table. Dense through 2,048 visible tokens, then 2,048 individual positions. BF16 Q
    and result, 16/1 heads, D256, scale 1/16. The dedicated entry omits pooled keys, RoPE
    and tails. Pooled QSA retains its geometry checks. Through 16 columns the exact-size
    SIMT kernel runs 32 fixed splits, one 64-token stage per split and an FP32 merge.
    Wider calls use all 16 MMA rows. `qsa_mqa_workspace_bytes` covers narrower widths.
    Partial storage is 528,384 B per decode column, up to 8,454,144 B. Wide windowed
    VQ calls reuse this space for staging. Both VQ append and staged window commit
    previously assumed two or four KV heads and now have one-head instances.
  - **Checks** on the shared Windows RTX 5090, SM120a, CUDA 13.4, MSVC Release.
    Reproduce from the worktree root under the shared GPU and build protocol.

    ```powershell
    $env:VIRTUAL_ENV = (Resolve-Path ../../.local/venv311-cuda).Path
    $env:Path = "$env:VIRTUAL_ENV\Scripts;$env:Path"
    .\build_native_target.bat infernix_ops_attention_test infernix_qsa_attention_bench
    $test = '.\build-windows\tests\Release\infernix_ops_attention_test.exe'
    foreach ($part in 'mqa','int8','vq2') { & $test qsa --part $part }
    .\build-windows\bench\Release\infernix_qsa_attention_bench.exe --heads 16 --kv-heads 1 --storage bf16,int8 --contexts 8192 --widths 1,8,16,17,256 --warmup 3 --repeat 15
    $base = 'build-windows/src/ops/CMakeFiles/infernix_ops.dir/Release/qsa'
    $dump = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\cuobjdump.exe'
    & "$env:VIRTUAL_ENV\Scripts\python.exe" tools/cuda_stack/check_pdl_wait.py check "$base/qsa.cu.obj" "$base/qsa_prompt.cu.obj" --cuobjdump $dump
    foreach ($obj in 'qsa.cu.obj','qsa_prompt.cu.obj') { & $dump --dump-resource-usage "$base/$obj" }
    ```

    First build passed. Pooled INT8 and VQ2 passed. Four of 66 MQA cases exceeded the
    original gross cap. PDL flagged one of 55 waiting kernels, group-16 decode with reads
    from offsets 0x350 and 0x368 before the wait. Removed `__restrict__` on the kernel's
    input pointers for coherent loads. No timing or resource dump on the failed run.
    The rebuild, MQA and INT8 passed. The session lost the rest of that run's output,
    so VQ2, PDL, timings and resources were rerun under a fresh lock. VQ2 passed.
    The wait scan passed all 55 kernels in two objects. The resource dump showed 128
    registers per thread in decode, 152 B stack for BF16 and packed BF16, zero for
    NVFP4 and 176 B for the other five. The MQA prompt variants used 254–255 registers
    and zero stack except the two-stage INT8 instance (16 B). All reported LOCAL 0.
    Stack traffic and occupancy still warrant attention.
  - **Numerics.** Independent stored-KV decoding and FP64 softmax over the supplied
    masks. The MQA suite retains the finite check and relative L2 ≤ 0.0028 on raw
    outputs. The original gross cap (0.001 + 0.0027 × maximum absolute reference)
    can fall below half a BF16 step. Each element exceeding that cap must itself
    equal the nearest BF16 to the FP64 answer, ties to even. Pooled tests retain
    their original criterion. All 50 over-cap elements were correctly rounded.
    BF16 mixed verify and partial wave each had 16 (max 0.015625), NVFP4 first
    token had 16 (0.0078125), K8V4 partial wave had two (0.007773061). All 66
    cases passed across the eight formats, including 15/16/17 columns, 2,048/2,049
    visible keys, scattered pages, VQ window staging and poisoned repeats under contention.
  - **Mutations.** On six scalar formats at 16 and 17 columns, replaying the graph with
    prefix IDs in place of selected IDs failed the oracle in all 12 cases. Restoring the
    IDs restored output bits. Isolated last-column and 16-column calls agreed on these
    fixtures. Short ID lists and workspaces were rejected. No CUDA mutant compiled.
  - **Op timings.** 8,192 tokens, preselected IDs, median of 15 cold-L2 graph replays.
    Widths 1, 8, 16, 17 and 256 took 23.14, 52.35, 89.15, 111.74 and 127.58 µs
    for BF16 and 23.17, 55.90, 93.31, 81.02 and 107.68 µs for INT8. Single-column
    BF16 exceeded §10's ~12 µs estimate by 11.14 µs. BF16 slowed across the prompt
    switch at 17 while INT8 sped up. These points use different widths, so they
    cannot establish the better kernel at equal width. Use both head flags above.
  - **Source checks.** `git diff --check` and `git show --check --format=%h abdf3ce4d`
    on the listed paths, design `git diff --check` and `git diff --cached --check` passed, plus the inline PowerShell Markdown link, anchor and
    table-width scan (55 local links).
  - **Open** — Program integration, lossless and upstream parity and a same-format
    tensor-core decode comparison. The graph and FP8-blocked checks are above.
    These tests supply the token lists and scalar cache planes independently.
    No model-level performance or reproducibility qualification.

- **Nearest kernels.**
  - Decode/verify: `qsa.cu` `attention_kernel` (FP32 SIMT, 512 threads, 64-token `cp.async` stages, fixed reduction
    order, eight `KVTile<Storage>` loaders, split merge).
  - Prompt: `qsa_prompt_kernel` (tensor cores, 16 MMA rows = the KV head's query heads, per-warp online softmax).
- **Changes.**
  - An `Exact = true, Group = 16` decode instance; 256-thread 2-CTA forms spill at 12 heads, so they stay unused.
  - The `rotary_dim > 0` check is relaxed for NoPE.
  - `launch_storage` gets a group-16 branch.
  - The split count is fixed independent of width up to 16 columns (today 9-85 columns pick a width-dependent split).
    This is needed for column invariance.
  - Shared memory [E]: BF16 one stage ~85 KiB, INT8 two stages ~88 KiB.
  - The prompt kernel's 16 rows are exactly 16 heads: no padding, unlike Qwen3.8's 12.
- **Candidate.** A tensor-core decode form. It was rejected at padded groups 8 and 12 (Flash-Next §19.3.14). At group
  16 there is no padding (L15), so it is re-measured as a fast path or default.
- **Qualification.** `tests/ops/test_qsa.cpp` (FP64 attention for all eight storages) plus the 16/1 geometry; bench
  `qsa_attention_bench --heads 16`.

### 9.7 Router and latent projections

- **Built (2026-12-18, Codex)** — `a47967811`, claim `8d8157cec`.
  `include/infernix/ops/latent_moe.h`,
  `src/ops/{offloaded_sparse_moe/cuda/latent.cu,lossless/lossless_ops.cu}`,
  `tests/ops/{test_lossless_ops.cu,lossless_ops_oracle.py}`. Correct
  sigmoid rounding with bias only in ranking and exact top-ten
  denominator. Exact sum of rounded FP32 products, BF16 boundary,
  exact RMS reduction and BF16 gain.
  - §9.11 commands and setup. `python.exe -B -` importing
    `lossless_ops_oracle.latent_cases` from tests/ops verified
    351,383,415,447,479,511,0,1,2,3 for the tied first column and
    1,536 masked zeros. Sequential FP32 lost the term
    0.3160000145435333 between the large opposite products,
    returning zero. GPU exact oracle matched 4,734/4,734 outputs
    including IDs, gates, weights and six 768-wide rows. The
    ordinary latent regression at T=1/8/17/256 had max weight error
    7.39e-8, relative L2 0.001526–0.001663. Real mixed, BF16
    and draft L2 0.001644/0.001648/0.001625, largest absolute
    error 0.09866 on draft (reference peak 63.07). The direct
    exact reduction checks do not qualify a model route.

- **Built (2026-12-18, Codex)** — `19527294e` claim, `9b3c22b21` Ops and
  `e232d91ef` load-form split and `540ec8e92` integration. `include/infernix/ops/latent_moe.h`,
  `src/ops/offloaded_sparse_moe/{cuda/latent.cu,sources.cmake}`,
  `src/models/q8_weights.{h,cpp}`, `src/models/mistral5/{load,execution}/latent.{h,cpp}`,
  `tests/models/mistral5/test_latent.cpp`. Rank by canonical sigmoid plus
  bias, break ties by lower id and weight from the unbiased top ten. Combine
  in slot order, BF16 boundary, RMSNorm and latent up. Default preserves the
  router prefix of the combined parent and converts only the suffix.
  - §5.1 commands. T=1/8/17/256, exact top-ten IDs, maximum weight
    error 7.39e-8 and latent relative L2 at most 0.001663 versus FP64.
    Masked rows zero. Real block 3 default/served and MTP, unchanged router
    bytes, exact Q8 conversion, basis feature 73 with supplied expert outputs,
    relative L2 0.001645/0.001648/0.001625. The mixed pair plus up takes
    8,159,232 B.
  - Equal logits with six biased winners distinguish ignoring bias and using
    it in the weights. No source mutation. The fused projection candidate
    and schedule comparison remain open.

- **Router + latent down: one launch.**
  - `projection_fp32` with two weight segments: 512 router rows with FP32 output, and 768 down rows with BF16 output
    for the experts' encoder.
  - 1,280 rows at 8 warps a CTA = 160 CTAs, one wave. Router weights are in registers before the PDL wait.
  - Prior results leave this fusion open (Flash-Next §19.3.33, 35B §21). Compare it against separate GEMVs
    using the §10 chain.
  - **Inputs checked in the fork (2026-12-17).** The router and the latent down read the same normed shortcut
    (`moe.py:383-402`), GDP q|k|v|`wo_gate` one input (`gdp.py:732`, `wqkv_gate`) and decay|beta the mixer input in
    that order (`w_decay_beta`); the indexer's `wq_b` alone reads its own LayerNorm (§9.5). **Settled (served set,
    §14.3):** the block boundary hands the latent down an MXFP8 `QuantizedActivation` only when that linear declares
    an MXFP8 input (`wide_residual.py:529-535`). On this checkpoint it does not: the config hook
    (`MistralLarge5ForCausalLMConfig`, `fp8_scales.py`) adds every module stored without `qscale_weight` (the whole
    GDP mixer and both latent projections) to the MXFP8 config's `exclude_modules`, so they are BF16 linears that read
    the BF16 normed shortcut, as the router does. The latent projections' A16-only Uses and the router|latent down
    group stand. R1's log should show the hook's "Serving ... in BF16" line. The
    config class was traced as well: with `qscale_weight` tensors present, `drop_trunk_quantization_without_scales`
    keeps the MXFP8 block (`transformers_utils/config.py:634-642`, `configs/mistral.py:285-313`), and
    `packed_mxfp4_routed_experts` selects `MistralModelOptMxfp4Mxfp8RoutedExpertsConfig`
    (`mxfp4_routed_experts.py:449-510`). That is a `ModelOptMxFp8Config`, not the BF16-trunk subclass the hook skips,
    and its linears honour `exclude_modules` through the base `get_quant_method`.
  - **The fusion and D4(b) conflict.** The fused launch reads BF16 weights, so it keeps the latent down-projection in
    BF16 (4.72 MB a layer read against Q8's 2.51 MB: +2.2 MB, 62 MB a token over 28 layers). D4(b) instead stores that projection in Q8
    for a separate Q8 GEMV. First compare fused and separate BF16 at fixed arithmetic to isolate fusion.
    Then compare the qualified mixed-format options at fixed frames and again under automatic sizing.
    Phase 1 single-call times are diagnostic (§10). Decide on the in-graph critical path and end-to-end
    results after the §14.4 quality check. Record the selected latent form in the weight set and §7 ledger.
- **Selection.**
  - Flash-Next's `route_column` (512 experts, top-10, `redux.sync` lower-id ties) gains a score mode: key σ(l) + b,
    weights σ(l) / Σ × 3.16 with a fixed 10-term sum order.
  - Inkling 2's `select_column` is the rule's precedent.
  - The exact routes use `canon::sigmoid_c`.
- **Latent combine.** A new kernel, `latent_combine_norm`, on `combine_inject_kernel`'s structure: one CTA a column,
  768 threads, the weighted sum in FP32 then BF16 (the reference's boundary), RMSNorm(768), then the up-projection's
  input (BF16 or Q8 planes).
- **Up-projection.** [3072, 768] at K = 768. Q8 by default; the stream route for decode, `q8_int8_tma` / dual-int8 for
  prompts. Q8 and BF16 are measured, since small latency-bound matrices lost when repacked (Flash-Next §19.3.46).
- **Shared expert.** Its output is added in hidden space after the up-projection, inside the boundary kernel.

### 9.8 MXFP4 routed experts (D6): the largest item

- **Built (2026-12-19, Codex)** — `5957c4eb7`, following the
  crossover in `fc75011d1`. Consolidated the trials in
  `src/ops/offloaded_sparse_moe/cuda/{mxfp4_a16_mma.cuh,nvfp4_pass.cu}`
  and removed the MX tile switch in `src/core/temporary_switches.cpp`.
  Reuse one weight fragment across two 8-column tiles per warp
  from 8192 and four from 16384. One tile below 8192. The 128-bit
  rows keep one product per inner call. Same workspace layout.
  `tests/ops/test_offloaded_moe_mxfp4.cu` exercises top 10 at
  4096, 8191, 8192, 8193, 16383 and 16384 with period 251 in both
  activations and logits. It checks repeated routing and every
  output word against exact results from the first period.
  - Python 3.11 `-B -c` checked 756 column allocation cases,
    10000 signed limb recombinations and extreme shifts. Changing
    a low exponent bit broke the expected equality. No GPU fault
    injected. Windows 5090 build in §9.2. Set
    `INFERNIX_MXFP4_EXPERT_FIXTURE` to the semicolon-separated
    `l5e74` and `l30e1` folders under `E:\Infernix\.local\nemochonk\fixtures`.
    `infernix_ops_offloaded_moe_test.exe offloaded_moe_mxfp4`
    passed in 30 s, 78 random and two checkpoint experts,
    serialized and overlapped transfers including repeats.
    A16 bit-equal. MXFP8 relative L2/error over peak
    .00183239/.00383028, MXFP4 .00183825/.00376205.
  - Same command with `--bench 2 128 256 512 1024 2048 4096 8192 16384`,
    resident top 10 of 512. One process, µs per layer in order
    1583.38, 1856.93, 3073.86, 5284.57, 9737.60, 19131.78,
    26740.98, 41474.36. JS comparison to both original runs
    from `52a029173`. Through 4096, times fell 0.71–3.42%.
    At 8192 they fell 29.15/30.45% and at 16384 47.51/45.60%.
    Different sessions. Use the paired controls below for selection.

- **Claimed (2026-12-19, Codex)** — Reduce inter-kernel
  synchronization in the exact A16 MXFP4 expert pair. Test one
  release after all up stores of a CTA, and serialized wide passes
  without job counters. Preserve overlap for short calls where it
  pays. Compare against the current per-pair release at fixed shapes
  and spread, including highly reused prompt experts. Verify every
  output against the exact oracle across placements, eager and
  captured integration and compare prompt and decode timing.
  No change to the encoding, accumulator or clamp.

- **Built (2026-12-19, Codex)** — Synchronization trial
  `c257ee1ad` (claim `ec25aaefa`). `src/core/temporary_switches.cpp`
  and `src/ops/offloaded_sparse_moe/cuda/{nvfp4_pass.cu,narrow_mxfp4.cuh}`.
  Windows RTX 5090 CUDA 13.4 MSVC Release, same build command
  as §11 `de5fc5c33` with `1b5318cf4` present. Set
  `INFERNIX_TMP_MISTRAL5_MX_NOTIFY` to 0 (baseline release per
  pair), 1 (one release per CTA after its last column), 2
  (serialized up/down without counter updates). All three
  `infernix_ops_offloaded_moe_test offloaded_moe_mxfp4` passed
  bitwise oracle and repeatability including the landing cases,
  `INFERNIX_MXFP4_EXPERT_FIXTURE=.../fixtures/l5e74;.../fixtures/l30e1`
  plus 38 generated expert records. No injected faults.
  - Same executable and member `--bench 2 1 2 8 16 64 512 4096`
    order 0,1,2,2,1,0 then `--bench 32 1 2 8 16 64 512` order
    2,0,1. CUDA Graph event means in µs for resident top-10 of
    512 with 16 routes × 20 repeats. Two spread-2 runs and
    one spread-32 run per mode, increasing widths as in commands.
    - 0 spread 2. 40.51,60.64,196.37,362.47,1087.37,4667.02,32541.25
      and 40.54,60.67,196.91,362.71,1088.35,4663.54,32526.82.
    - 1 spread 2. 40.55,60.95,199.73,366.97,1083.89,4448.90,30500.99
      and 40.57,60.93,199.34,366.94,1084.23,4448.10,30510.33.
    - 2 spread 2. 42.92,66.69,195.33,354.31,1060.93,4426.86,30512.42
      and 42.93,66.70,195.92,354.63,1061.83,4426.69,30524.88.
    - 0/1/2 spread 32. 41.82,63.08,204.70,379.28,1144.86,5186.91
      / 41.95,63.36,208.47,384.92,1148.26,5000.54
      / 44.23,69.28,206.19,373.29,1116.85,4979.91.
  - Mode 2 lost up to 10% on the two shortest calls and
    regressed at eight columns on spread 32. It won both spreads
    at 16/64/512, with mode 1 slightly ahead at 4096 only.
    Try 2 from 16 columns, 0 below, then measure the model.
    No performance evidence for streamed weights from this bench.
    Local links, tables, `git diff --cached --check` passed.

- **Claimed (2026-12-19, Codex)** — MXFP4 × MXFP8 experts,
  including a grouped MMA path, reference activation quantization
  and the routed expert clamped ReLU² rounding boundary. Exercise
  narrow and prompt jobs, mixtures of hot and cold records,
  partial tiles, exact group-scale addressing and graph repeatability.
  Compare represented inputs against independent FP64 and the design
  reference on both sides of the nonlinear boundary. Size the actual
  code planes. Do not feed a quantized GPU job to an A16 CPU miss
  worker. Measure end-to-end before selecting any automatic route.

- **Built (2026-12-19, Codex)** — `c0a315713` (claim
  `6bd01cf95`). `include/infernix/ops/offloaded_sparse_moe.h`,
  `src/ops/offloaded_sparse_moe/cuda/{wide_expert.h,wide_expert.cu,
  moe_layer.cu,nvfp4_pass.cu,narrow_mxfp4.cuh,mxfp4_a8.cuh}`
  and `tests/ops/test_offloaded_moe_mxfp4.cu`. GPU-only
  MXFP4 × MXFP8, all widths. LUT expands E2M1 to E4M3,
  K32 block-scaled FP32 MMA, BF16 up, routed ReLU² table,
  fused re-encoding of 32 hidden channels per warp, down to
  BF16. Activation storage 792 B per token and 4224 B per entry,
  vs 2304 and 12288 before the A16 counters and exponents.
  Refuse A16 CPU dispatch on this path.
  - Windows RTX 5090 MSVC Release CUDA 13.4.92. Build command
    §9.0 `1aba53dfa` passed. Rebuild with §11 `de5fc5c33`
    targets passed. Both ran `INFERNIX_TMP_MISTRAL5_MX_NOTIFY=3
    INFERNIX_MXFP4_EXPERT_FIXTURE=.../fixtures/l5e74;.../fixtures/l30e1
    infernix_ops_offloaded_moe_test offloaded_moe_mxfp4`.
    Initial exit 1 from eight A16 path assertions. `4b070d096`
    increased the bank to 80 for the larger transfer groups.
    At 9 and 16 columns the four fork cases still provisioned 64
    slots for 72 and 80 possible jobs, so the Op correctly chose
    serial execution. Give fork controls room for every job.
    Rerun passed with those same assertions. A16 exact, repeatable
    across mixed placements, including 64-job halves and the
    large buffer with a partial pass and a 35-entry log.
  - Both runs passed A8 per-entry oracle. Two fixture and ten
    generated experts, top-10, 17 distinct inputs, widths
    1/2/7/8/9/16/17/65/513, odd experts staged three per
    pass, direct control at 17. Independent E2M1 and UE8M0
    decoding, nearest MXFP8 via distances, FP64 sums with
    BF16 rounds for up, clamp and square, second MXFP8
    quantization. Compared the down result with the unrounded
    FP64 sum. Worst relative L2 .0018324, max error/peak .003831
    within .04 and 1/256 + .06 × peak. Swapped row halves failed
    the oracle. Invalid CPU channel rejected. All repeated prefix
    columns bit-equal, guards intact, graph and three poisoned
    repeats at 1/17/513 under side traffic matched eager.
    No direct intermediate h readback, A8 disk fixture or model
    accuracy result here. Links, tables, `git diff --cached --check`
    passed.

- **Claimed (2026-12-19, Codex)** — Exact W4A16 integer
  tensor-core prompt passes. Evaluate three K32 integer MMAs
  on the encoded A16 limbs and doubled E2M1 values, with
  scale-relative exact accumulation and a wide fallback.
  Re-encode h once per routed entry. Reuse the existing
  workspace. Compare with the per-column kernels for identical
  weights and dispatches. Require zero bit differences against
  the scalar oracle including wide exponents, partial tiles,
  mixed records, landing logs and concurrent traffic. Test
  the full model with staging and the new arithmetic separately
  and together before selecting widths.

- **Claimed (2026-12-19, Codex)** — The §16.9 16K trace
  accumulated 1.99 s of MXFP4 tile time. Try reusing one
  16-row weight fragment across two and four 8-column tiles
  of an expert. Preserve exact integer accumulation, dead
  block handling, wide fallback and the per-entry output.
  Compare against `020539117`'s current 16×8 schedule on
  resident top-10 and on the whole model with host staging.

- **Built (2026-12-19, Codex)** — `52a029173` trial in
  `src/core/temporary_switches.cpp` and
  `src/ops/offloaded_sparse_moe/cuda/{mxfp4_a16_mma.cuh,nvfp4_pass.cu}`.
  Share the same decoded A fragment and two row scale
  offsets across multiple columns. Keep 128-bit fallback
  for wide exponent ranges. Same Windows 5090, CUDA 13.4,
  MSVC Release build as §9.9 `7b513e7ba`. Python 3.11
  `-B -c` checked 399 indexing cases (slice pitch, partial
  and empty) and 10000 random signed 24-bit reconstructions
  with shifts through 26, passed.
  - Set `INFERNIX_MXFP4_EXPERT_FIXTURE` to the usual
    `E:\Infernix\.local\nemochonk\fixtures\l5e74;E:\Infernix\.local\nemochonk\fixtures\l30e1`.
    For `INFERNIX_TMP_MISTRAL5_MX_TILES` 0/1/2/4,
    `infernix_ops_offloaded_moe_test.exe offloaded_moe_mxfp4`
    passed on two checkpoint and 78 random experts through
    300 columns, including 128. A16 matched the exact
    per-entry oracle and repeated at every setting.
    MXFP8 control max relative L2 .00183239 and error/peak
    .00383028. MXFP4 input .00183825 and .00376205.
    No new device fault mutation. `git diff --cached --check`
    passed. These builds force each tile count above 127
    columns. Post-selection thresholds need their own test.
  - Same command with `--bench 2 128 256 512 1024 2048 4096 8192 16384`
    in order 0/1/2/4/4/2/1/0. Top 10 of 512 resident
    experts, 16 synthetic routings × 20 graph replays.
    Per-layer µs forward / reverse. 0 is the original,
    1 changes the scale multiply with no tile reuse.

  | T | 0 | 1 | 2 | 4 |
  | --- | --- | --- | --- | --- |
  | 128 | 1594.68 / 1628.82 | 1592.83 / 1598.44 | 1684.87 / 1688.76 | 2008.14 / 2013.53 |
  | 256 | 1877.41 / 1887.03 | 1870.44 / 1880.18 | 1947.59 / 1951.94 | 2342.92 / 2349.56 |
  | 512 | 3163.42 / 3138.89 | 3159.63 / 3142.21 | 2230.48 / 2236.26 | 2599.02 / 2605.15 |
  | 1024 | 5471.77 / 5459.30 | 5468.46 / 5467.20 | 4106.26 / 4118.41 | 3231.85 / 3237.03 |
  | 2048 | 9988.80 / 10028.12 | 9998.52 / 10028.78 | 7260.80 / 7290.25 | 6369.47 / 6381.14 |
  | 4096 | 19723.89 / 19790.16 | 19763.24 / 19806.95 | 13647.77 / 13700.98 | 11195.35 / 11201.55 |
  | 8192 | 37744.60 / 38449.38 | 37771.69 / 38844.24 | 26876.93 / 26947.96 | 21194.47 / 21176.10 |
  | 16384 | 79012.43 / 76242.34 | 78023.16 / 74055.74 | 50734.40 / 50953.63 | 41737.66 / 41754.45 |

  One tile varied −2.87 to +1.03%. At 128/256 both wider
  arms regressed (two tiles +3.44 to +5.66%, four +23.62
  to +25.93%). At 512 two tiles won (−29.49/−28.76%).
  Four won from 1024, −36.23 to −47.18% vs the original.
  No staged-model timing claim here.

- **Claimed (2026-12-19, Codex)** — Locate the expert-tile
  crossover with the eight-warp GDP schedule and invariant
  index projection active. Same §16.9 K3 workload and
  precision. Compare original against two tiles at 512–8192
  tokens, and against four at 4096/8192/16384. Match capacity
  within each width. Require lower median TTFT in both
  process orders, check hits and individual regressions,
  and leave shorter calls unchanged.

- **Built (2026-12-19, Codex)** — Whole-model crossover
  for `52a029173` with `0c8c65f65`, claim `cc0109e14`.
  Windows MSVC CUDA 13.4.92 RTX 5090, §9.3 production build.
  Repeated §16.9 `infernix_bench.exe` K3 command with
  `--fast-path bf16-prompt-mma` and
  `INFERNIX_TMP_MISTRAL5_GDP_WIDE_BLOCK=1`. One warmup
  and three repetitions per fresh process. Used pp4096
  and pp16384 IDs, taking shorter prefixes from the first
  for T≤4096 and the second for 8192. Chunk max(4096,T).
  Mutated `INFERNIX_TMP_MISTRAL5_MX_TILES` as below in
  ascending and descending order. Python 3.11 `-B -c`
  verified mode, settings, counts and compared medians.
  Columns show forward/reverse, ms to first token and
  prefill tok/s. Same frame counts within a width.
  Parentheses denote worst and best paired changes in TTFT.

  | T | Frames | Tiles | TTFT ms | Prefill tok/s | Paired TTFT vs 0 |
  | --- | --- | --- | --- | --- | --- |
  | 512 | 6553 | 0 | 526.47 / 514.41 | 974.09 / 996.73 | — |
  | 512 | 6553 | 2 | 538.92 / 528.17 | 952.71 / 971.02 | (+5.99%, +2.37%) |
  | 1024 | 6553 | 0 | 729.70 / 711.35 | 1406.02 / 1443.65 | — |
  | 1024 | 6553 | 2 | 724.95 / 736.64 | 1414.62 / 1392.81 | (+3.56%, −0.65%) |
  | 2048 | 6553 | 0 | 1021.97 / 1020.45 | 2009.83 / 2012.90 | — |
  | 2048 | 6553 | 2 | 1059.25 / 1051.20 | 1939.17 / 1955.65 | (+4.33%, +2.97%) |
  | 4096 | 6553 | 0 | 1357.58 / 1352.90 | 3024.72 / 3035.80 | — |
  | 4096 | 6553 | 2 | 1373.84 / 1378.19 | 2988.51 / 2979.27 | (+2.30%, +1.20%) |
  | 4096 | 6553 | 4 | 1378.30 / 1373.94 | 2981.02 / 2988.60 | (+2.87%, +1.29%) |
  | 8192 | 6163 | 0 | 2089.22 / 2099.67 | 3928.23 / 3908.60 | — |
  | 8192 | 6163 | 2 | 2047.29 / 2050.40 | 4008.96 / 4003.14 | (−1.78%, −2.36%) |
  | 8192 | 6163 | 4 | 2046.18 / 2075.81 | 4011.13 / 3954.21 | (−0.61%, −2.06%) |
  | 16384 | 5382 | 0 | 3700.70 / 3683.80 | 4432.81 / 4453.06 | — |
  | 16384 | 5382 | 4 | 3337.14 / 3345.39 | 4916.41 / 4904.57 | (−8.84%, −10.31%) |

  All hits and routed counts matched at each length. Reject
  extra tiles at 512, 2048 and 4096 (all pairs slower)
  and 1024 (one forward pair faster, reverse median
  3.56% worse). Both candidates won all six pairs vs
  control at 8192. Two tiles gave up 1.11 ms in the
  forward medians but saved 25.41 ms in reverse vs four.
  Select two at 8192, four at 16384 (6/6 faster there).
  No two-tile measurement at 16384. Other widths between
  these knots remain interpolations. No source mutation
  beyond the switches. Production dispatch still due.
  - Two `nsys profile` runs with §16.9 flags, warmup 1,
    repeat 1, at 4096 for 0/4. CPU context switches unavailable.
    Python 3.11 SQLite event interval unions. Span 1380.85 →
    1389.72 ms. Expert tiles and hidden encoding 810.95 →
    833.53 ms, non-overlapped portion 134.16 → 161.15.
    Staging 881.39 → 861.46 ms, overlap with expert work
    542.67 → 523.87. GDP 98.43 → 99.32 and attention with
    merge 207.18 → 196.42 ms. Concurrent components do not
    add. No evidence here of an expert compute saving at 4K
    under concurrent access. The 4K resident microbenchmark
    ranks the schedules differently. No individual kernel
    attribution beyond these intervals.

- **Built (2026-12-19, Codex)** — Whole-model MXFP4
  comparison of `52a029173`. Same Windows RTX 5090 build
  and K3 `infernix_bench.exe` commands as the GDP comparison
  in §9.2, 4K/16K exact prompt IDs, matching chunk and
  `--fast-path bf16-prompt-mma`. GDP block trial unset.
  Mutated `INFERNIX_TMP_MISTRAL5_MX_TILES` 0/4/4/0, one
  warmup and three repetitions per process. Python 3.11
  `-B -c` compared JSON profile metadata, matching hits
  and routing counts. Medians (control → four tiles).

  | Prompt | TTFT ms forward | Reverse | Prefill tok/s forward | Reverse |
  | --- | --- | --- | --- | --- |
  | 4096 | 1433.25 → 1496.16 | 1440.50 → 1468.44 | 2864.48 → 2744.15 | 2851.05 → 2795.73 |
  | 16384 | 4008.86 → 3726.46 | 3975.54 → 3705.49 | 4091.68 → 4402.19 | 4126.47 → 4427.12 |

  TTFT higher in all six 4096 pairs (+0.99–4.39%).
  Lower at 16384 on all six (−6.43 to −7.84%). No
  automatic selection from resident timings. No new
  fault injection. At 16384 repeated `nsys profile` with
  §16.9 flags and Python SQLite analysis, same warning
  about CPU switches. Against §16.9's prior four-warp
  trace, span 4010.08 → 3676.94 ms. Expert tiles 2050.30
  → 1604.91, staging 1430.84 → 1330.25, overlap of
  the two 1265 → 1054. Exposed transfers/waits increased
  80.16 → 161.32 ms. No claim that this explains the
  4096 regression. Check those traces separately.

- **Built (2026-12-19, Codex)** — `020539117`, claim
  `833855f5f`, `src/core/temporary_switches.cpp` and
  `src/ops/offloaded_sparse_moe/cuda/{nvfp4_pass.cu,
  narrow_mxfp4.cuh,mxfp4_a16_mma.cuh}`. One 16×8 warp
  per row group and column tile. Two signed × unsigned
  and one signed × signed K32 MMAs recover every block's
  exact dot. Use 64-bit sums for exponent spreads ≤26,
  rescan live words if necessary and use 128 bits for
  wider rows. Reuse the existing h row in place after
  rounding up and applying the ReLU² table. Split streams
  keep the per-column implementation. Trial control
  `INFERNIX_TMP_MISTRAL5_MX_INTEGER` sets the minimum
  width, zero disables. No artifact change or repack.
  - Windows RTX 5090 CUDA 13.4.92 MSVC Release, build
    §12 `658b00df6` rerun. `INFERNIX_MXFP4_EXPERT_FIXTURE=.../fixtures/l5e74;.../fixtures/l30e1
    infernix_ops_offloaded_moe_test offloaded_moe_mxfp4`
    passed at 0 and 1. A16 exact per entry, mixed frames,
    CPU, fetch and fork controls, landing logs, overlap and
    repeats under traffic. 2 checkpoint + 78 random experts,
    1/3/9/16/40/300 columns, dead blocks, spread through
    88. MXFP8 control worst relative L2 .00183239 and
    error/peak .00383028 both times. Its swapped row halves
    caught. No additional fault injections.
  - Same command plus `--bench 2 1 2 8 16 32 64 128 256
    512 1024 4096`, order 0/1/1/0. Mean of the two runs
    in µs per whole resident layer call, top-10 of 512,
    16 routings × 20 CUDA Graph replays. Direction same
    in both pairs at each width. T counts input columns.

  | T | Per column µs | Integer MMA µs | Change |
  |---:|---:|---:|---:|
  | 1 | 40.55 | 63.98 | +57.78% |
  | 2 | 60.47 | 86.71 | +43.41% |
  | 8 | 197.46 | 251.41 | +27.32% |
  | 16 | 354.65 | 495.83 | +39.81% |
  | 32 | 634.71 | 811.77 | +27.90% |
  | 64 | 1063.26 | 1225.59 | +15.27% |
  | 128 | 1643.72 | 1589.47 | −3.30% |
  | 256 | 2588.87 | 1872.93 | −27.65% |
  | 512 | 4430.30 | 3142.93 | −29.06% |
  | 1024 | 8124.04 | 5456.85 | −32.83% |
  | 4096 | 30535.22 | 19705.54 | −35.47% |

  - `--bench 32 16 64 512 4096` reverse order 1/0,
    all-wide groups. Baseline → integer µs 373.33 → 606.62,
    1119.44 → 1351.96, 4981.37 → 3458.93 and
    34813.63 → 21225.97. Both narrow widths lost again.
    Test 128 as the minimum on the model.
  - `infernix_bench --weights <full> --weight-set served
    --corpus mixed-16k.ids --kv-dtype int8 --max-ctx 8192
    -o json --prefill-chunk 4096 -pg 4096,128 -r 4 --warmup 0
    --output-file integer-pp-1/<arm>-k<K>.json` with
    `--spec off` then `--spec mtp --draft-tokens 1`, one
    fresh process per arm, calibrated C1. K0 order a→d,
    K1 d→a. `INFERNIX_TMP_MISTRAL5_LANDING_OVERLAP`
    0/0/4/4 (32 slots serial or 2×128 overlap) and
    `INFERNIX_TMP_MISTRAL5_MX_INTEGER` 0/128/0/128.
    Python 3.11 json, 16384/prefill and 512/decode
    summed seconds, wall excludes startup. Same K1
    acceptance 46/81 on all 16 requests.

  | K | Arm | Load s | Frames | Workspace B | Prefill s in order | Prompt tok/s | Decode tok/s | Total s |
  |---|---|---:|---:|---:|---|---:|---:|---:|
  | 0 | a | 10.73 | 7016 | 1365108992 | 3.754,3.147,3.149,3.152 | 1240.99 | 134.50 | 17.056 |
  | 0 | b | 10.63 | 7016 | 1365108992 | 2.579,2.008,2.002,2.008 | 1905.80 | 135.10 | 12.431 |
  | 0 | c | 10.67 | 6792 | 2113792256 | 2.733,2.317,2.369,2.368 | 1674.24 | 133.44 | 13.669 |
  | 0 | d | 10.66 | 6792 | 2113792256 | 2.438,1.868,1.857,1.851 | 2044.39 | 134.82 | 11.860 |
  | 1 | a | 10.88 | 6700 | 1421513728 | 3.755,3.199,3.198,3.186 | 1228.34 | 152.37 | 16.754 |
  | 1 | b | 10.79 | 6700 | 1421513728 | 2.592,2.063,2.048,2.048 | 1872.19 | 151.39 | 12.188 |
  | 1 | c | 10.83 | 6476 | 2170196992 | 2.759,2.350,2.391,2.403 | 1654.53 | 152.72 | 13.316 |
  | 1 | d | 10.84 | 6476 | 2170196992 | 2.480,1.936,1.929,1.923 | 1981.47 | 152.81 | 11.678 |

  - Per-column → integer saved prefill and total time in
    all 16 matched pairs. Serial K0/K1 prefill −34.88/−34.39%,
    total −27.12/−27.25%. Overlap prefill −18.11/−16.50%,
    total −13.24/−12.30%. Decode time changed −.45/+.65%
    serial (three K1 losses, worst +1.79%) and −1.02/−.06%
    overlapped (two K1 losses, worst +.54%). Serial K1 gained
    3/3/1/1 hits, other integer pairs had equal hit counts.
    Giving the integer path permanent overlap space cost
    224 frames and saved 6.78/5.51% prefill. Decode time
    +.21/−.93%, five individual losses through +.98%.
    Combined d vs a saved 30.47/30.29% total time. Decode
    −.24/−.29%, five individual losses through +1.06%.
    This does not establish better decode. Short-prompt
    losses from permanent capacity still apply (§11).
  - `INFERNIX_TEST_MISTRAL5_FULL=<full>
    INFERNIX_TEST_MISTRAL5_CORPUS=r1-4096.ids
    INFERNIX_TEST_MISTRAL5_GRAPHS=1
    infernix_mistral5_prefill_real_test` at d passed cold
    K0/K1, eager and captured. Equal logits at prompts
    2047 and 4096, same 31 greedy IDs and 12/18 accepted
    on both K1 runs. K0/K1 frames 6798/6482. No direct
    external quality comparison in this run. Verify both
    sides of the width boundary again after removing the
    control. Local links, tables and `git diff --cached --check`
    passed.

- **Built (2026-12-19, Codex)** — `a80315a65` lands the
  128-column minimum measured in `020539117`. Removed the
  control from `src/core/temporary_switches.cpp` and
  `src/ops/offloaded_sparse_moe/cuda/{nvfp4_pass.cu,
  narrow_mxfp4.cuh}`. Added 127 and 128 to
  `tests/ops/test_offloaded_moe_mxfp4.cu`.
  - Windows RTX 5090 MSVC Release CUDA 13.4,
    `build_native_target.bat infernix-serve infernix-certify
    infernix_bench infernix_bench_support_test
    infernix_ops_offloaded_moe_test infernix_mistral5_prefill_real_test
    infernix_mistral5_chain_real_test infernix_mistral5_logits_real_test
    infernix_mistral5_pair_real_test infernix_ops_sampling_test`
    passed. Same fixture pair and `infernix_ops_offloaded_moe_test
    offloaded_moe_mxfp4` as above, without the integer override.
    Passed including both new widths. A16 exact, MXFP8 control
    worst relative L2 .00183239. No new fault injections.
    No precision relaxation or dependence on frame placement.
    The next §11 measurements use this build, with a separate
    transfer policy trial. Links, tables and
    `git diff --cached --check` passed.

- **Claimed (2026-12-19, Codex)** — D5 prompt-only W4A4
  experts. Check native K64 MXFP4 × MXFP4, two UE8M0 scales
  per operand, with the release assembler. If supported, add
  the Op, a separate decoded oracle and an explicit opt-in.
  Keep verification and decode on the selected higher precision
  route. Compare prompt throughput, matched-history KL and
  subsequent decode before considering any change of defaults.

- **Built (2026-12-19, Codex)** — `6e7d2daa2` (claim
  `9b5022d07`). `include/infernix/ops/offloaded_sparse_moe.h`,
  `src/ops/common/mma.cuh`, `src/ops/offloaded_sparse_moe/cuda/
  {moe_layer.cu,narrow_mxfp4.cuh,nvfp4_pass.cu,passes.h,
  wide_expert.h,wide_expert.cu}`, `mxfp4_a8.cuh` generalized
  to `mxfp4_mx.cuh`, `tests/ops/test_offloaded_moe_mxfp4.cu`.
  Two K32 UE8M0 scales per K64 MMA. Encode adjacent groups
  independently with the smallest exponent covering peak/6.
  Code zero flushes the group. FP32 accumulation, BF16 up
  boundary, table ReLU², then the same MXFP4 codec for h.
  Encoded x 408 B per token, h 2176 B per routed entry.
  No A16 CPU substitution. Assembler check in §6.1.
  - Windows RTX 5090 MSVC Release CUDA 13.4.92
    `build_native_target.bat infernix_ops_offloaded_moe_test
    infernix_ops_sampling_test infernix_launcher_test
    infernix_mistral5_constraints_real_test
    infernix_mistral5_reply_parser_test infernix_mistral5_output_session_test
    infernix_mistral5_frontend_real_test infernix_option_matrix_test
    infernix_mistral5_cpu_assist_real_test infernix_mistral5_prefill_real_test`
    passed. With `INFERNIX_MXFP4_EXPERT_FIXTURE=.../fixtures/l5e74;.../fixtures/l30e1`,
    `infernix_ops_offloaded_moe_test offloaded_moe_mxfp4`
    passed. A16 exact. FP64 over unpacked E2M1 and scales
    with independent nearest-even activation encoding and
    BF16 boundaries. Per-entry limits .04 relative L2 and
    1/256 + .06 × peak absolute error. A4 worst
    .00183825 L2, .00376205 error/peak, A8 .00183239,
    .00383028. Widths 1,2,7,8,9,16,17,65,513. Includes
    BF16 peak at 6 and next value, ties, signs, tiny groups,
    nonuniform scales, guard zones, direct vs staged and
    graph repeats. Swapped output halves caught, CPU
    channel rejected.
  - Same test plus `--bench-a4`, `--bench-a8`, `--bench`,
    each followed by `2 1 8 16 64 128 512 4096`, that order.
    Same spread-2 top-10 resident fixture and graph
    aggregation as `020539117`. Layer call µs below.

  | Columns | A16 | A8 | A4 |
  |---:|---:|---:|---:|
  | 1 | 40.45 | 61.54 | 48.26 |
  | 8 | 197.00 | 157.00 | 155.96 |
  | 16 | 355.25 | 275.46 | 273.99 |
  | 64 | 1060.81 | 716.41 | 708.49 |
  | 128 | 1594.82 | 922.51 | 899.19 |
  | 512 | 3160.45 | 1739.07 | 1672.79 |
  | 4096 | 19732.89 | 10824.21 | 10250.94 |

  - A4 lost 19.3% at T1 vs A16 and won at the six larger
    tested widths. 4096 took 48.05% less time than A16,
    5.30% less than A8. One run per arm. No claim of
    deployment benefit, model quality or default eligibility.
    Local links, tables and `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — `e6f711fec`, controls
  for `6e7d2daa2` and §11 tail skip. `src/models/mistral5/
  {load/trunk.h,load/trunk.cpp,execution/trunk.h,execution/trunk.cpp,
  program/program.h,program/generation.cpp,program/score.cpp}`,
  `src/runtime/{engine/mistral5_instance.cpp,contract/option_table.cpp}`,
  `include/infernix/types.h`, `apps/cli/options.cpp`,
  `src/serve/serve_options.cpp`, `bench/inference/infernix_bench_support.cpp`,
  `docs/{cli,serving}.md`, `src/launcher/{artifact_scan.h,
  artifact_scan.cpp,option_support.cpp}`,
  `apps/launcher/web/src/pages/configure/options.ts`,
  `tests/{test_launcher.cpp,fixtures/option_matrix.golden.txt,
  models/mistral5/test_cpu_assist_real.cpp,
  models/mistral5/test_prefill_real.cpp}`. Also expose the
  §15 declared-name policy. Allow A4 on declared prompt
  expert Uses only. Plan A16 decode and verification
  separately, preserve CPU assistance there. Scoring takes
  the prompt path. Isolate prefix images by precision,
  report non-invariance and keep both approximations off
  by default. No new mutable Model state.
  - Same build above, `npm --prefix apps/launcher/web run
    typecheck`, `infernix_launcher_test` (including the
    expected corrupt test store and backup recovery),
    `infernix_option_matrix_test` passed. Launcher checks
    missing Use, AllowA8 and AllowA4. Golden includes
    Nano rank 1. CPU and parser results in §§11 and 15.
    Full-model A4 still to test, including incompatible
    settings and missing permissions. No quality or speed
    claim. Links, tables and `git diff --cached --check`
    passed.

- **Built (2026-12-19, Codex)** — Device checks on
  `e6f711fec`, `6e7d2daa2` and `cf9d87317`. Same files
  as above and `tests/models/mistral5/test_prefill_real.cpp`.
  Windows RTX 5090, MSVC CUDA 13.4 Release, build at
  `63dbc9178` in §11. Run `infernix_mistral5_prefill_real_test`
  with `INFERNIX_TEST_MISTRAL5_` variables
  `CORPUS=r1-4096.ids GRAPHS=1 FULL=<full>`, then
  `FULL=nano-a4-1.infernix A4=1 A8_ONLY=<full>` with the
  same corpus and graph flag. Served INT8, 4100 context,
  full head. The legacy A8-only artifact failed the A4
  permission check as required. A4 also rejected disabled
  fast paths, A8 and explicit A16.
  - Both passed. Per profile, three forced FP32 distributions
    after 2047 and 4096 prompt tokens and a 31-token greedy
    continuation after 2047 matched across eager and captured
    K0/K1. Graph memory measured/planned MiB 2/8 at K0,
    4/16 at K1. K1 accepted 12/18 A16 and 13/16 A4 in
    both execution modes. 2047 cold, then 4096 retaining
    experts. One observation each. First-token seconds and
    prefill tok/s, no warmup or timing selection.

  | Profile | K | Graph | Frames | 2047 s | tok/s | 4096 s | tok/s |
  |---|---:|---|---:|---:|---:|---:|---:|
  | A16 | 0 | off | 7022 | 3.05210 | 671.05 | 2.38926 | 1716.12 |
  | A16 | 0 | on | 7022 | 2.86480 | 714.85 | 2.31720 | 1769.15 |
  | A16 | 1 | off | 6706 | 2.81007 | 728.80 | 2.34259 | 1750.02 |
  | A16 | 1 | on | 6706 | 2.79673 | 732.40 | 2.35599 | 1740.06 |
  | A4 | 0 | off | 7148 | 2.75544 | 743.25 | 2.17586 | 1884.20 |
  | A4 | 0 | on | 7148 | 2.64304 | 774.92 | 2.09725 | 1955.11 |
  | A4 | 1 | off | 6832 | 2.46686 | 830.24 | 2.12090 | 1933.15 |
  | A4 | 1 | on | 6832 | 2.35291 | 870.65 | 2.09453 | 1957.47 |

  - A16 K1 graph was slower than eager on the second
    prompt. The profiles also differ in routing (11403
    versus 11398 cold jobs, 12324 versus 12327 on the
    second prompt) and cache capacity. No cross-precision
    equivalence, IQS or speed approval.
  - With `FULL=<full>`, same corpus and the three
    graph/A4 variables unset, the served A16 K0 eager
    chunk and pressure test passed. Pinning headroom
    512 MiB past available workspace forced automatic
    narrowing and refused explicit 4096. Normal startup
    at 128/512/1024/2048/automatic 4096 had exactly
    7386/7350/7303/7209/7022 planned and actual
    frames. At each width, 0 of 1572864 FP32 words
    differed from 128, across both prompts. No A4
    chunk-invariance claim. Links, tables and
    `git diff --cached --check` passed.

- **Built (2026-12-18, Codex)** — `e8e7897aa` in
  `src/runtime/expert_offload/expert_residency.cpp`. Compute the
  contiguous bank pointer only for full RAM banks. The streamed
  branch could form a pointer from a null base before discarding it.
  Same 5090 Windows Release CUDA 13.4, `build_native_target.bat
  infernix_expert_landing_test infernix_mistral5_tier_real_test`
  in the §12 confidence build passed. `infernix_expert_landing_test`
  passed abandoned, rejected, shared and accepted cases.
  `INFERNIX_TEST_MISTRAL5_TIER=m1.infernix
  INFERNIX_TEST_MISTRAL5_STRIPE=m1-native.stripe
  infernix_mistral5_tier_real_test` passed 21 × 4 full vocabulary
  rows, 63 hits, 12 landed, 345 CPU. Same pin and trace mutations
  rejected. No sanitizer or full model rerun of this fix.
  `git diff --cached --check`, local links and table widths passed.

- **Built (2026-12-18, Codex)** — `1cb909798` in
  `src/models/mistral5/program/experts.cpp`, CLI and server docs
  with the §12 gate. Same hardware, prompts, flags and baseline
  as the layout trial below. Candidate built on `3ac7c31e1` with
  `build_native_target.bat infernix-certify infernix-serve
  infernix_ops_offloaded_moe_test`. Python 3.11
  `tools.bench.mistral5_drafting.measure(serve,full,cpu-seed-all-1,k,
  seeded=True,sampled=True,layout="full")` K1 then K0.
  `compare(half,full,same_depth=True)` passed IDs, finishes and
  K1 counts (403/593 per pass). Mutate the initial calibrated fill
  from half to all frames in full RAM layout, fresh state.
  - K0 ready 13.73 → 14.07 s, first TTFT 443.05 → 346.34 ms,
    first/repeat mean TTFT 292.54/287.16 → 279.28/288.19 ms,
    aggregate prefill 500.27/509.40 → 524.74/508.42 tok/s, decode
    159.30/164.85 → 158.59/164.24 (combined 162.03 → 161.37),
    ready plus wall 31.04 → 31.28 s. Faster 9/16 TTFT, 9/16
    prefill, 5/16 decode, 6/16 wall. Worst TTFT +2.00%, prefill
    −1.21%, decode −3.85%, wall +2.50%. Retain half.
  - K1 ready 13.83 → 14.70 s, first TTFT 463.00 → 366.29 ms,
    means 309.41/294.83 → 297.11/294.34 ms, prefill
    472.49/495.89 → 493.50/496.86, decode 175.20/190.72 →
    175.78/190.39 (combined 182.63 → 182.80), ready plus wall
    29.91 → 30.63 s. Faster 10/16 TTFT, 10/16 prefill, 5/16
    decode, 8/16 wall. Worst TTFT +2.11%, prefill −.77%, decode
    −1.64%, wall +2.19%. Retain full for first TTFT on this
    single-lane INT8 D4 K1 route only. Additional startup cost.
    No sustained decode gain established. Exclusive remains full.
    No change to off or saved ranking precedence. Final dispatch
    compiled in §12, no separate larger-context timing or served
    validation yet. `git diff --cached --check`, links and table
    widths passed.

- **Built (2026-12-18, Codex)** — `7633b3c76` layout timing
  follow-up. Same Windows i9-13900K and RTX 5090, CUDA 13.4
  Release. `build_native_target.bat infernix-certify infernix-serve`
  passed, then `python -B -m tools.bench.mistral5_drafting --sample
  --serve <Release/infernix-serve.exe> --artifact <full> --out
  cpu-layout-1 --max-depth 1 --compare-layout` and Python 3.11
  `compare(..., same_depth=True)` on the JSON. C1 INT8 graph,
  context 1024, chunk 512, fresh state, no prefix reuse, eight
  prompts twice × 128 tokens (seed 9017). Order exclusive/full
  K0 then full/exclusive K1. All 64 responses matched IDs. K1
  accepted 403/593 each pass. No source mutation. Exclusive starts
  read all 14336 records and seeded 8175/7874 frames vs half
  (4088/3938) for full. 8349/8575 pinned expert slots instead
  of 14336. Changing both the layout and seed count confounds
  attribution. Follow up with the same layout at both counts.
  - Full → exclusive, first/repeat mean TTFT ms, aggregate prefill
    and decode tok/s (1016 decode intervals per pass)
    - K0 292.54/287.16 → 282.80/288.60, 500.27/509.40 →
      518.08/506.31, 159.30/164.85 → 158.63/164.17 (combined
      162.03 → 161.35). Ready 13.73 → 15.56 s, first request
      TTFT 443.05 → 345.55 ms, ready plus requests 31.04 → 32.81 s.
    - K1 309.41/294.83 → 298.64/294.67, 472.49/495.89 →
      489.83/495.86, 175.20/190.72 → 170.88/186.97 (combined
      182.63 → 178.57). Ready 13.83 → 16.09 s, first request
      TTFT 463.00 → 365.17 ms, ready plus requests 29.90 → 32.37 s.
    - Exclusive won 15/32 TTFT, 14/32 prefill, 12/32 decode,
      13/32 wall. Worst +6.34%, −5.91%, −6.56%, +6.99%
      respectively. Retain full by default. No two-drive claim.

- **Built (2026-12-18, Codex)** — `7633b3c76` (claim `277235955`).
  Engine storage and execution for streamed native RG16 banks. Plan
  slots and ring with the shared RAM ledger. Generation uses the same
  cache controller and keeps addresses live for graph replay. Scoring
  without frames retires the fetch ring at each chunk. Account for
  the device pointer table, staging words, pinned and pageable slots.
  CLI, server and launcher accept RAM and pin limits, exclusive layout
  and stripe. NVFP4 CSF still refused.
  - Files `src/models/mistral5/{sources.cmake,load/trunk.{cpp,h},
    program/{cpu_assist,expert_tier,experts,lanes,score}.cpp,program/program.h}`,
    `src/runtime/{engine/mistral5_instance,contract/option_table}.cpp`,
    `src/serve/serve_options.cpp`, `apps/cli/options.cpp`, `include/infernix/types.h`,
    `apps/launcher/{web/src/pages/configure/options.ts,assets/index.html.gz}`,
    `tests/{test_launcher.cpp,fixtures/option_matrix.golden.txt,
    models/mistral5/{tests.cmake,test_tier_real.cpp}}`,
    `tools/bench/mistral5_drafting.py`, `docs/{cli,serving}.md`.
  - Windows i9-13900K, RTX 5090, CUDA 13.4 MSVC Release,
    `npm.cmd --prefix apps/launcher/web run build` passed with the
    same Node deprecation and package licence-file warnings (877106 B
    compressed). `build_native_target.bat infernix_mistral5_tier_real_test
    infernix_mistral5_generation_real_test infernix-serve infernix
    infernix-perplexity infernix_option_matrix_test infernix_launcher_test
    infernix_serve_options_test infernix_mistral5_cpu_assist_real_test
    infernix_ops_offloaded_moe_test` passed. Ran option matrix, serve
    options and launcher tests in tests/Release, all passed (launcher
    backup recovery exercised). `python -B -m tools.bench.mistral5_drafting
    --help` showed the new layout comparison.
  - `INFERNIX_TEST_MISTRAL5_TIER=<artifact>
    infernix_mistral5_tier_real_test.exe` on M1, again with
    `INFERNIX_TEST_MISTRAL5_STRIPE=m1-native.stripe`, and full Nano
    unstriped all passed. Each compared 21 × 262144 logits twice on
    three-chunk scoring and twice on forced CUDA Graph generation
    with the full-bank staged control. Every float and forced ID exact.
    Pin cap mutated to 32 MiB refused, trace targeting stripe refused.
    INT8 KV, chunk 8, state off. Expert RAM 802160640 B (240 pinned
    slots, 96 records initially loaded, no frames) scoring, 1069547520 B
    generation (also 80 pageable, 144 initially loaded). M1 both
    491 frames, 63 hits/12 adopted/345 CPU. Full 8215 frames,
    4064 hits/304 adopted/7390 CPU, out of 14336 distinct experts.
    Test overhead included, no inference timing claim.
  - `infernix_ops_offloaded_moe_test.exe offloaded_moe_layer --idle-only`
    exceeded the 246 s bound after passing the earlier configurations.
    The non-idle member passed above. Actual two-drive speed,
    automatic sizing on a smaller host, RAM resizing of the expert
    tier and broad mixed traffic remain unqualified. `git diff
    --cached --check`, local links and table widths passed.

- **Built (2026-12-18, Codex)** — `071412bfa`, Op part of `277235955`.
  `src/ops/offloaded_sparse_moe/{cpu/miss_service.cpp,cuda/moe_layer.cu}`,
  `tests/ops/test_offloaded_moe_mxfp4.cu`. Tiered CPU jobs can
  read native RG16 MXFP4 records from the slot table or through
  RecordProvider. GPU passes can fetch the rest, including exact
  MXFP8-activation reference calls. Reuse the existing device plan
  and channel layout. No CSF or CPU A8 change.
  - Windows i9-13900K, RTX 5090, CUDA 13.4, MSVC Release,
    `build_native_target.bat infernix_ops_offloaded_moe_test
    infernix_mistral5_chain_real_test infernix-serve` before,
    same with `infernix_mistral5_{cpu_assist,generation}_real_test`
    replacing chain afterwards. Both passed. Run
    `infernix_ops_offloaded_moe_test.exe <case>` from tests/Release.
    First `offloaded_moe_mxfp4` and `offloaded_moe_mxfp4_cpu`
    passed (40 random GPU records, CPU spans 2/26/27/32/88).
    `offloaded_moe_layer` exceeded my 191 s bound. Reran the
    registered `offloaded_moe_layer --no-idle` member under 610 s
    after the changes, passed in 313 s including stalled and silent
    hosts (1/2 s 0x7ff02, 6 s 0x7ff05), unserved records, EIO,
    failed-call waits and zero down-wait (15 stall configurations
    over 225 calls). The separate idle member remains unchecked here.
  - Repeated both MXFP4 members with
    `INFERNIX_MXFP4_EXPERT_FIXTURE=<fixtures>/l5e74;<fixtures>/l30e1`.
    GPU 2 checkpoint plus 38 random records, widths 1/3/9/16/40/300,
    all placements exact and repeat controls passed. Tests include
    mixed host and absent slots, reverse-order fetch, tiered partial
    landing across three-job passes and CPU demand tickets. Mutated
    responder to EIO, dropped one CPU request on each stream layout
    (silent bank 7) and removed activation LUT. All caught. CPU
    exact on three ISAs at widths 1–8, teams 1/3/16 matched.
    FP64 worst U/Y fractions 0.999/0.999 across random and real,
    worst chain relative L2 0.00168, real 0.00163/0.00161.
    `git diff --cached --check`, links and tables passed.
  - Synthetic responder, no real disk latency measured. The same
    window's full assisted generation test failed on duplicate
    landing accounting, GPU-only passed. See the CPU follow-up.
    Engine tier planning, real I/O and integration checks remain.

- **Built (2026-12-18, Codex)** — `44dbdfa07`, part of `277235955`.
  `tools/flash_next/expert_stripe.py`, `tests/test_expert_stripe.py`.
  Emit the existing stripe v1 with the routed blocks of the Nano
  hybrid pattern in MoE ordinal order. Use the native MXFP4 record
  stride and exclude the separate drafter.
  - Windows i9-13900K CPU, 3.11 CUDA environment, `python -m py_compile`
    on both files passed. `python -B -m pytest -p no:cacheprovider -q
    tests/test_expert_stripe.py` first hit eight sandbox temporary
    rename denials. Same command outside the sandbox with
    `--tb=short` passed 8/8 twice, including after handling missing
    config. Reversed binding order produced the correct bytes.
    Moving the second MoE from block 3 to block 2 was rejected.
    Damaged tail and wrong identity controls passed.
  - `python -B` with `Artifact(file)` and `plan(artifact, .5)`
    on M1 and the full two-part file found 1 and 28 banks, all
    4 KiB aligned, 512 × 3,342,336 B per bank. Predicted tail
    bytes 855,638,016 and 23,957,864,448. Header-only check.
    `git diff --cached --check`, local links and table widths passed.
    Runtime demand reads and two-drive speed remain unverified.

- **Built (2026-12-18, Codex)** — `c5893de2d`, CPU-assisted decode
  default for ordinary generation with frames, building on `657f98049`.
  `INFERNIX_TMP_LINK_SHARE=1` keeps the GPU-only control. State off
  disables persistence. Saved mode takes consecutive throughput
  readings on first use. Explicit measure retains settling waits.
  Device summary excludes mapped host memory and prices the service
  sequence. Live staged copies of keys already loading or resident
  are now counted separately from adopted landings and rejected
  speculative rows.
  - Files `src/models/mistral5/program/{cpu_assist,score,experts}.cpp`,
    `tests/models/mistral5/test_{generation,cpu_assist}_real.cpp`,
    `src/runtime/{engine/mistral5_instance.cpp,contract/option_table.cpp,
    expert_offload/{expert_residency.h,expert_residency.cpp,expert_offload.cpp}}`,
    `src/models/qwen4/program/program_impl.h`, `include/infernix/types.h`,
    `src/serve/{metrics.cpp,serve_options.cpp,serve_options.h}`,
    `tests/{test_metrics.cpp,test_launcher.cpp,test_serve_options.cpp,fixtures/option_matrix.golden.txt}`,
    `apps/launcher/{web/src/pages/configure/options.ts,assets/index.html.gz}`,
    `docs/{cli,serving}.md`.
  - Same Windows i9-13900K, RTX 5090, MSVC Release, CUDA 13.4.
    After §9's first tier Op build, `INFERNIX_TMP_LINK_SHARE=auto
    infernix_mistral5_chain_real_test.exe` on the full artifact
    passed greedy, sampled, stops, penalties, verification fault,
    reuse, compaction, cancellation and automatic depth. Eight-row
    K1/K3/K7 accepted 102/147, 145/283, 149/507 at 7828/7800/422
    frames. This arm still had the settling waits.
  - `build_native_target.bat infernix_mistral5_{cpu_assist,generation,chain}_real_test
    infernix-serve infernix_{serve_options,option_matrix,launcher,cpu_topology}_test`
    passed. Run the latter four and CPU assist from tests/Release
    with the same slice, fresh CPU_DIR as above and default settings.
    Passed, CPU 220/320 eager and graph, full logits equal and rates
    12,400 experts/s, 25,985 columns/s reloaded. Launcher intentionally
    exercised corrupt JSON and backup restoration. The option matrix
    had already accepted Nano by omission. Updated applicability for
    launcher and the refusal wording for other families.
  - `npm.cmd --prefix apps/launcher/web run build` passed, Node DEP0205
    deprecation and package licence-file warnings, no tracked licence
    change, bundled gzip 877,118 → 877,069 bytes.
    `infernix_mistral5_generation_real_test.exe` initially failed on
    the GPU-only expectation of zero promotions. Replaced it with
    a bound by CPU jobs, then failed again. Cold/repeat cumulative
    traffic 2555/5110 routed, 1003/3213 hits, 1079/1115 adopted,
    472/780 CPU, 63/146 promotions left 1/2 unexplained. Under
    `INFERNIX_TMP_LINK_SHARE=1` passed all checks including
    eight lanes and staged scoring (1113/3668 hits, 1442/1442
    adopted, 0 promotions). Added a counter at CacheController
    adoption refusal to test the competing promotion explanation.
  - Full matched server run with the same flags and methods as
    `657f98049` above except `--out cpu-fast-1 --max-depth 2 --compare-seed`,
    no environment override. All 96 responses match IDs across
    depths and seeding. K1 accepted 403/593 and K2 506/980 per pass.
    Mean TTFT ms, aggregate prefill and decode tok/s first/repeat
    plus combined decode
    - K0 cold 315.11/288.45, 463.76/506.85, 159.43/164.01 (161.69).
      Seed 291.86/286.48, 501.30/510.58, 159.44/165.03 (162.19).
    - K1 cold 331.56/298.82, 440.62/490.27, 175.01/189.49 (181.96).
      Seed 308.91/294.97, 473.26/495.71, 175.02/189.90 (182.15).
    - K2 cold 328.80/288.96, 444.50/506.16, 166.28/186.04 (175.61).
      Seed 305.64/285.94, 478.33/511.43, 167.97/186.20 (176.62).
    - Against the earlier cold GPU-only K0/K1, unseeded decode
      won 32/32, wall 30/32 (worst +3.12%), TTFT and prompt 8/32
      each (worst +14.74%, −13.03%). Ready time 12.95/12.98 →
      13.25/13.56 s. Ready plus summed wall 32.59/32.26 →
      30.74/29.93 s. Within the new cold arms K1/K2 beat K0 in
      decode 15/13 times of 16 (worst −1.19/−6.39%), wall 14/11
      (worst +0.47/+8.30%), TTFT and prompt 0/2 (worst +11.01%,
      −10.07%). K1 remains preferred on this workload.
    - Fresh calibrated order cut first-request TTFT 608/621/624 →
      443/461/463 ms for K0/K1/K2. Ready plus summed wall
      30.74/29.93/30.32 → 31.15/29.82/30.06 s. Across 48 pairs,
      seeded TTFT won 39, prompt 37, decode 29 and wall 35.
      Worst changes +9.47%, −8.41%, −5.86% and +6.94% respectively.
      Single campaign, sequential launches. No claim for other
      hardware, production mixes, power, or long contexts.
  - Counter check `build_native_target.bat infernix_metrics_test
    infernix_expert_landing_test infernix_mistral5_cpu_assist_real_test
    infernix_mistral5_generation_real_test infernix-serve
    infernix_launcher_test infernix_option_matrix_test infernix_serve_options_test`.
    Built and ran all listed tests in tests/Release. Passed including
    golden, metrics baseline, abandoned and rejected rows. Same
    counts as the failing run plus exactly 1 and 2 live duplicate
    landings. Enforced exact totals with these included. Eight lanes
    under pressure, 382 frames, 6798 promotions, 23661 hits, four
    eight-row rounds, no preemptions or leaked pages. Teacher forcing,
    forced logits, greedy, sampling, concurrency, recovery and slot reuse
    passed. No Qwen throughput test. M1 `python -B -m
    tools.flash_next.expert_stripe m1.infernix m1-native.stripe --tail-fraction
    0.0625` and same command with `--verify` instead, 512 × 208896 B
    tails, zero mismatches. `git diff --cached --check`, design links
    and table widths passed.

- **Built (2026-12-18, Codex)** — CPU-assisted MXFP4 decode trial `657f98049`
  (claim `9a83df4af`). In `src/models/mistral5/{sources.cmake,program/{program.h,
  cpu_assist.cpp,experts.cpp,generation.cpp,lanes.cpp,score.cpp}}`,
  `src/runtime/engine/mistral5_instance.cpp`, `src/ops/offloaded_sparse_moe/cpu/miss_service.h`
  and `tests/models/mistral5/{tests.cmake,test_cpu_assist_real.cpp}`.
  Six workers, 16 jobs, measured host-link split, saved quiet rates and
  mapped failure word. Charge pinned request, BF16 staging, completion,
  error and device sequence. A failed channel poisons that instance.
  Only decode and verification can use CPU. The trial opts in through
  `INFERNIX_TMP_LINK_SHARE=auto` (or a fixed share below 1).
  - Windows i9-13900K, RTX 5090, CUDA 13.4, MSVC Release, guarded
    `build_native_target.bat infernix_mistral5_{cpu_assist,pair,chain,generation,prefix_cache,multimodal}_real_test
    infernix-serve infernix infernix_bench infernix-perplexity` twice
    (expand braces), both passed. Pair control recorded at §14.
    `INFERNIX_TEST_MISTRAL5_SLICE=m1.infernix INFERNIX_TEST_MISTRAL5_CPU_DIR=<fresh>
    INFERNIX_TMP_LINK_SHARE=auto infernix_mistral5_cpu_assist_real_test.exe`
    (4,5 exact slice, real routed weights). First eager 220/320 CPU,
    logits exact, then failed observing the file before the Engine
    destructor. Scoped the test Engine before reading. Eager and graphs
    now pass, each 204/320 CPU, pinned staging 6,521,477 B, 32 × 262144
    forced logits bit-equal to staged scoring, no retained pages.
    Measured 11,309 experts/s, 24,130 columns/s, 27.6 GB/s and share
    77/256. Graph reused the saved rates. Trace destination mutated to
    the rate file refused at plan time. Scoring wrote no state.
  - Full two-weight artifact, `INFERNIX_TMP_LINK_SHARE={1,auto}
    py -3.11 -B -m tools.bench.mistral5_drafting --sample --serve <Release/infernix-serve.exe>
    --artifact <full> --out cpu-{gpu,auto}-1 --max-depth 1` (3.11 CUDA
    environment, same-depth `compare` on JSON). C1 INT8 graphs, context
    1024, chunk 512, state off, eight prompts twice, 128 sampled
    tokens, seed 9017. All 64 responses paired by prompt agree on IDs.
    K1 accepted 403/593 each pass. K0/K1 measured 11,465/11,780
    experts/s, 24,494/25,187 columns/s and link shares 77/64 of 256.
    For first/repeat, mean TTFT ms, aggregate prompt and decode tok/s
    (1,016 intervals per pass), baseline → assisted
    - K0 304.02/288.38 → 313.94/288.98, 480.82/507.01 → 465.52/506.26,
      134.21/139.99 → 158.21/165.07 (combined 137.04 → 161.57).
    - K1 316.81/297.58 → 333.11/297.55, 461.25/491.24 → 438.75/491.50,
      135.96/148.65 → 175.94/190.59 (combined 142.02 → 182.97).
    - Decode faster 32/32 (1.029–1.615×), wall faster 30/32. Worst
      K0/K1 TTFT +11.34/+17.20%, prompt −10.30/−15.10%, wall
      +2.66/+2.15%. TTFT won 6/16 and 4/16, prompt 6/16 and 6/16.
      Ready plus summed wall **worse**, 32.588 → 34.705 and 32.263 →
      33.487 s. Cold calibration added ~4.2 s without persisted rates.
      Within assisted runs K1 beat K0 decode 16/16, wall 15/16
      (worst +0.66%), TTFT and prompt 0/16.
  - One host, one seed. Worker failure, greedy and higher widths,
    saved-start timing, startup cost and enabling by default remain
    to check. No separate model quality or cross-machine claim.
    `git diff --cached --check`, design links and table widths passed.

- **Built (2026-12-18, Codex)** — `71821410a`, claim `4ed78b562`.
  Expert sidecars and routing records use the existing residency,
  state and route trace components. Files
  `src/models/mistral5/program/{program.h,experts.cpp,generation.cpp,lanes.cpp,prefix.cpp}`,
  `src/runtime/{engine/mistral5_instance.cpp,contract/option_table.cpp}`,
  `bench/{inference/infernix_bench.cpp,README.md}`,
  `tests/models/mistral5/test_prefix_cache_real.cpp`,
  `tests/fixtures/option_matrix.golden.txt`, `docs/{cli,serving}.md`.
  Cache counts are capped at 16 when seeding and ranked IDs map to
  this artifact's actual MXFP4 records. The identity includes the
  artifact ID and bank format. Respect `off`, skip clean saves, use
  absolute file paths, save after 10 minutes at an idle boundary
  and on orderly shutdown. Trace physical rows and the live subset
  of each committed round. The bench reports an unseeded run as off.
  - §13 prefix suite, same RTX 5090 and commands. Wrote and parsed a
    full trace, 390 prompt columns, 407 committed, eight K1 verify
    rounds. Checked header, layer-local top-10 range and uniqueness,
    mask ordering, lanes, frames and frontier. Restart seeded 5007
    experts. First 128-token request without prefix reuse hit
    3905/3905. Mutated the identity at byte 16. `off` on served weights
    got 0/3930 and left the file timestamp alone. Re-enabling with
    default weights ignored the stale identity, 0/3905 and identical
    first draw. Full warm continuation matched cold. Refused aliases
    with model, expert state or prefix file. The same run failed
    later on SSD prefix promotion. No 10-minute wait, built-in
    calibrated seed, SSD expert store or startup timing claim.

- **Built (2026-12-18, Codex)** — `dbe8f538c`, claim `b89fc22c3`.
  Multi-pass prefill on Mistral 5. Each pass uses a disjoint
  slice of the free frame table and leaves holes for resident
  jobs. Reuse the existing fence, live mask and LFRU admission.
  Reserve up to 512 entries per bank in this model only, keep 16
  for decode reservations. At 28 banks this adds 111104 bytes
  each of device and pinned tables. Files
  `src/runtime/expert_offload/expert_residency.{h,cpp}`,
  `src/runtime/engine/mistral5_instance.cpp`,
  `src/models/mistral5/program/{generation.cpp,experts.cpp,program.h}`,
  `include/infernix/ops/offloaded_sparse_moe.h`,
  `src/ops/offloaded_sparse_moe/cuda/moe_layer.cu`,
  `tests/{ops/test_offloaded_moe_mxfp4.cu,models/mistral5/test_generation_real.cpp}`.
  - Windows RTX 5090, MSVC Release CUDA 13.4.92, same artifact
    and corpus variables. `git diff --check`, build and tests passed.
    ```powershell
    .\build_native_target.bat infernix_bench infernix-serve infernix_mistral5_generation_real_test infernix_mistral5_chain_real_test infernix_ops_offloaded_moe_test infernix_qwen4_expert_cache_test infernix_qwen4_expert_residency_shrink_test infernix_mistral5_prefill_real_test infernix_mistral5_pair_real_test
    .\build-windows\tests\Release\infernix_qwen4_expert_cache_test.exe
    .\build-windows\tests\Release\infernix_qwen4_expert_residency_shrink_test.exe
    .\build-windows\tests\Release\infernix_ops_offloaded_moe_test.exe offloaded_moe_mxfp4
    foreach ($name in 'generation','chain','prefill') {
        & ".\build-windows\tests\Release\infernix_mistral5_${name}_real_test.exe"
    }
    ```
    Synthetic Qwen4 grow/shrink included 1072→762 frames.
    40 random experts, exact oracle all placements and repeat,
    reversed reservations in 35 slots over three-job passes,
    partial tail, mixed resident holes, out-of-range guard and
    every logged payload checked. No deliberate bad kernel.
    8211 frames, short first/repeat 1111/2561 hits each out of
    2561 routes. 1450 landed, **zero** promotion copies. 382
    frames under pressure 6818 promotions, 23600 hits. Same
    concurrency, abort, fault and 21 chain checks passed. The
    cumulative chain landing counter now includes prefill and
    alone cannot establish verification landings. §11 prefill
    gate still 0/1572864 different at every width.
  - Same §11 pp4096 and Nsight commands as `9ba3165e3` below,
    `prefill-6`. 915.56/1221.03/1211.26 tok/s (+0.2/+32.2/+30.1%),
    0/7868/7604 hits per 12332. Third hit count **fell 264**
    against second, no steady-state claim. Same workspace. SQLite
    spans pp512 1648.28 ms, tg32 K1 322.68 ms, stage kernels
    1278.51/125.92 ms. H2D explicit copy bytes 935854080 and
    90243072→0, mapped reads still required. D2H **rose**
    573452→630796 and 101200→1547344 from wider logs.
    CPU context switches disabled as before.
  - Same §12 pp128+tg128, `chain-5` vs `chain-4`, identical
    frames, all decode routes hit, same K1 59/69. Prompt K0
    1272.20/1341.50/1361.37, decode 151.79/152.67/153.47 tok/s,
    wall 0.947/0.937/0.931 s. K1 1227.94/1311.76/1355.32,
    236.54/235.28/233.29, 0.651/0.648/0.649. All faster,
    median decode +6.5/+6.6%, but K1 decreased across repeats.
    No attribution of that decode gain to a single kernel.
  - §11 TTFT campaign repeated with both 4096 profiles under
    `ttft-cache-2`, same 31/7675 prompts, prefix off. Comparator
    `ttft-cache-1` was the forked schedule `583d94939`, so this
    includes the serial change. All 12 requests passed, same IDs
    via Python JSONL `result.generated_token_ids`. TTFT then
    terminal milliseconds, first/repeat/repeat in each process.
    K0 short 200/48/40 and 262/92/86, long 7148/6514/6380 and
    7366/6672/6547. K1 short 203/51/43 and 259/91/83, long
    7222/6575/6503 and 7398/6681/6614. TTFT −7.8% to −82.1%,
    terminal −8.4% to −71.5% vs corresponding prior runs.
    K1 had higher TTFT than K0 on every request and slower
    long terminal times. One ordered sample per profile.
    Unverified on SSD or a sustained mixed workload.

- **Built (2026-12-18, Codex)** — `9ba3165e3`, supersedes the
  forked schedule in `583d94939` below. Direct landing on the
  existing expert stream, no separate miss stream or join events.
  `src/models/mistral5/program/{experts.cpp,program.h}`,
  `include/infernix/ops/offloaded_sparse_moe.h` and
  `src/ops/offloaded_sparse_moe/cuda/moe_layer.cu`.
  - Windows RTX 5090, MSVC Release, CUDA 13.4.92. §14.4 M1 build,
    same full artifact and both real test commands immediately
    below. Both passed including nonfinite failure injection,
    cancellation, exact forced draws, 21 greedy/sampled chain
    cases and concurrent rows. Same cold/repeat hits, promotions,
    landed and frames as forked. 382-frame pressure 6934
    promotions, 23537 hits (+6), serial comparison passed.
  - Same §11 pp4096 width 4096 and pp512/tg32 Nsight commands under
    `prefill-5`, §12 pp128+tg128 K0/K1 under `chain-4`. Compare
    `prefill-4` and `chain-3` below. Three pp4096 runs slightly
    slower, 913.56/923.70/931.04 tok/s (−0.05 to −0.19%), same
    1207818240 B workspace and 0/0/280 hits per 12332. SQLite
    kernel span 1651.72 ms pp512, 340.19 ms tg32, 19465 tg32
    launches. Staging 143.61 ms on 14, 23.82 ms simultaneous
    with stream 13, none with resident experts. Same copy bytes
    and CPU context-switch warning. Tracing overhead included.
  - K0 prompt 384.24/432.62/499.99, decode 143.40/143.77/142.30
    tok/s, wall 1.229/1.189/1.158 s. K1 prompt 383.72/432.71/500.92,
    decode 220.60/220.77/221.01, wall 0.919/0.881/0.841 s. Same
    frames and 100% decode hits, 59/69 accepted. Prompt rates mixed
    (worst −0.37%), every decode and total time better than the
    fork, median decode +11.1%/+6.6%. Against `chain-2`, K0
    third decode still −1.9%. Kept serial for both. One repeated
    prompt, one warmup. Miss-heavy and varied-prompt acceptance,
    multi-lane performance and broader quality still open.

- **Built (2026-12-18, Codex)** — `583d94939`, claim `b27757758`,
  shared settlement `0ff596c98`.
  `src/models/mistral5/program/{program.h,experts.cpp,generation.cpp}`
  and `tests/models/mistral5/{test_generation_real.cpp,test_chain_real.cpp}`.
  For ordinary single-pass MXFP4 decode and verification with up to
  32 jobs, reserve free expert frames at the round boundary. Fork
  the misses, adopting committed records after the existing fence.
  A new stream and two events per cached Program. Wider calls and
  lossless use serial passes. No saved state or warm-start file.
  - Same build as the landing regression, Windows RTX 5090,
    MSVC Release, CUDA 13.4.92, full §2 artifact.
    ```powershell
    .\build-windows\tests\Release\infernix_mistral5_generation_real_test.exe
    .\build-windows\tests\Release\infernix_mistral5_chain_real_test.exe
    ```
    Both passed, including injected nonfinite rows, cancellation,
    21 greedy and seeded trials, retries and exact public logits.
    K1 landed records. Same 8211 frames as `a160285f8`, first/repeat
    637/1977 hits per 2561 (formerly 212/1173), 273 promotions,
    744 landed. Pressure 382 frames, 6934 promotions, 23531 hits,
    versus 6960/23300. Eight-lane output still matched serial.
  - Repeated §11 pp4096 widths 128 and 4096 and both profiling
    commands under `prefill-4`. Repeated §12 pp128+tg128 K0/K1
    with `chain-3-k$depth.json`. Versus `prefill-3`, same cache
    counts and workspace, pp128 chunks 232.47/597.22/631.70 and
    pp4096 chunks 913.98/924.66/932.84 tok/s. pp512 profile span
    1654.89 vs 1652.82 ms. K1 tg32 span 358.36 vs 612.71 ms.
    SQLite kernel interval unions showed 144.13 ms staging on
    stream 16 including 21.81 ms simultaneous with resident
    MXFP4 on 14 and 19.38 ms with main on 13. H2D copy bytes
    1504051200→90243072, D2H 56400→101200, mapped reads excluded.
    GPU launch count in the range rose 19463→20921. Same context
    switch warning. Profiles include tracing overhead.
  - Matched §12 `chain-2` baseline, 8209/7910 frames K0/K1.
    K0 prompt 385.66/433.87/500.43, decode 126.91/129.26/129.04,
    wall 1.343/1.288/1.251 s. K1 prompt 384.07/432.70/499.47,
    decode 205.72/207.09/207.35, wall 0.961/0.919/0.879 s.
    All measured decode routes hit (35840/29682 per K0/K1
    repetition) on this repeated history. K1 still 59/69.
    K1 median decode +29.9%. **K0 median −3.7%** despite more
    hits. Its first repetition was 16.9% faster and the other two
    3.6% and 11.0% slower. K1 prefill remained slightly below K0.
    Test serial landing before choosing. No steady-state claim.

- **Built (2026-12-18, Codex)** — `0ff596c98` fixes the shared
  controller's live mask when admitting staged records. Files
  `src/runtime/expert_offload/expert_residency.cpp`,
  `tests/{cmake/RuntimeTests.cmake,runtime/test_expert_landing.cpp}`.
  Staging can finish before verification. Discard records used only
  by rejected rows. Keep a record if any accepted row used it.
  This affects placement for any shared-controller user with
  landings and rejected rows, including Qwen4. Other families'
  end-to-end performance has not been measured.
  - Windows RTX 5090, CUDA 13.4.92, MSVC Release. The §9.5 pre-fix
    build and `infernix_expert_landing_test.exe` reproduced the
    failure (discarded rows admitted experts). Rebuilt with the
    filter. This build is also used by the lossless and cache checks.
    ```powershell
    build_native_target.bat infernix infernix-serve infernix-launcher infernix-perplexity infernix_bench infernix_ops_linear_test infernix_ops_lossless_test infernix_ops_offloaded_moe_test infernix_mistral5_gdp_real_test infernix_mistral5_ffn_real_test infernix_mistral5_latent_test infernix_mistral5_engine_real_test infernix_mistral5_pair_real_test infernix_mistral5_generation_real_test infernix_mistral5_chain_real_test infernix_mistral5_prefill_real_test infernix_expert_landing_test infernix_cli_options_test infernix_serve_options_test infernix_engine_options_test infernix_bench_support_test infernix_option_matrix_test infernix_launcher_test infernix_plan_report_test
    $t='.\build-windows\tests\Release'
    foreach($name in 'cli_options','serve_options','engine_options','bench_support','option_matrix','launcher','plan_report','expert_landing') {
        & "$t\infernix_${name}_test.exe"
    }
    ```
    Build passed. Abandoned, all rejected, partly accepted and
    shared-key cases passed. Before/after is the missing-filter
    mutation. Matrix matched its golden. All other supporting checks
    passed except one launcher test whose old assertion required
    stripping lossless. Split the MTP and lossless settings into
    separate legal cases and retest with the lossless changes.

- **Built (2026-12-18, Codex)** — `889f99d96`, claim
  `b27757758`. `include/infernix/ops/{lossless_linear,offloaded_sparse_moe}.h`,
  `src/ops/lossless/{linear_impl.cuh,lossless_linear.cu}`,
  `src/ops/offloaded_sparse_moe/cuda/{lossless_expert.cuh,moe_layer.cu,wide_expert.h}`,
  `tests/ops/{test_lossless_linear.cpp,test_offloaded_moe_mxfp4.cu}`.
  Directly decode E2M1 nibbles and UE8M0 exponents from 272-byte
  units in both tiled and wide fallback sums. Full BF16 activations,
  one BF16 rounding per dot. Correctly rounded binary32 tanh then
  BF16 cap before the routed square. Reuse existing staged record
  resolution and lossless tiles, with no unused gated planes on MXFP4.
  - Windows RTX 5090, MSVC Release CUDA 13.4.92. Shared build below.
    `.\build-windows\tests\Release\infernix_ops_lossless_test.exe lossless_linear`
    passed all formats. Independent integer oracle at K=768 and
    K=4096, 4,544 narrow BF16 and 12,736 each wide BF16 and wide
    FP32 words per K, 60,032 total including padding and mapped
    output slots. Swapped nibbles and scale placement are exercised
    through independent physical packing, 90-binade rows and the
    1,671,168-byte down offset. No separate mutated build.
    `.\build-windows\tests\Release\infernix_ops_offloaded_moe_test.exe offloaded_moe_mxfp4`
    passed. Two-token, ten-expert reversed dispatch at full shape,
    four passes of up to three jobs. Checked 15,360 BF16 words
    including 1 vs the dense rounding point and 2^-27 surviving
    the square beside 1 (the A16 encoding drops it). Staging
    fixture used device-addressable test storage. Existing A16
    CPU and GPU placement and repeat tests passed with 24 random
    experts, zero checkpoint fixtures. No real quality claim.

- **Built (2026-12-18, Codex)** — `a160285f8`, claim `312a5b040`.
  `src/models/mistral5/{sources.cmake,execution/trunk.*,program/{experts.cpp,generation.cpp,lanes.cpp,program.h,score.cpp}}`,
  `src/runtime/engine/mistral5_instance.cpp`, `include/infernix/types.h`,
  `tests/models/mistral5/test_generation_real.cpp`, `docs/cli.md`.
  Plain generation uses the common ExpertResidency controller, one
  fixed pool of 3,342,336-byte frames. Price route, landing and frame
  tables (and pinned mirrors), VRAM slack, chunk rounding and OS budget.
  All MXFP4 banks remain pinned. Scoring stays on staging. On generation
  download selected IDs after the join, reuse the sampling fence, exclude
  failed and cancelled decode rows from admission. Bounded LFRU promotions,
  one per bank for decode and min(columns,10) for prefill, untuned.
  - Windows RTX 5090 sm_120a, CUDA 13.4.92, MSVC Release, shared locks.
    Same full artifact and environment as §5.1.
    ```powershell
    build_native_target.bat infernix-launcher infernix infernix-serve infernix_bench infernix_mistral5_trunk_real_test infernix_mistral5_generation_real_test infernix_ops_lossless_test infernix_mistral5_engine_real_test infernix_launcher_test infernix_option_matrix_test infernix_plan_report_test infernix_serve_options_test infernix_engine_options_test infernix_bench_support_test
    .\build-windows\tests\Release\infernix_mistral5_trunk_real_test.exe
    .\build-windows\tests\Release\infernix_mistral5_generation_real_test.exe
    .\build-windows\apps\Release\infernix.exe $env:INFERNIX_TEST_MISTRAL5_FULL --prompt 'Name the capital of France.' --max-context 256 --weights served --greedy --spec off --reasoning-effort low --thinking-budget 5 --max-new 64
    E:\Infernix\.local\venv311-cuda\Scripts\python.exe -B tests/models/mistral5/serve_real.py build-windows/apps/Release/infernix-serve.exe
    ```
    The first monitor timed out after 40 min waiting for the other
    sessions, without building or using the GPU. A second monitor
    observed all locks clear for 180.16 s, took 14:41:58 to 14:50:27
    including §16.9 builds, §9.11, §2 and §6.4 checks. All passed.
    The uncached trunk again matched split and graph runs on default
    and served. Worst normalized head errors 1.41e-8 and 1.20e-7.
    Default, 8,211 frames: first six-token request 212/2,561 hits,
    repeat 1,173/2,561, 558 promotions. Identical readout and token
    IDs, then six forced steps exactly matched all 1,572,864 FP32
    scoring logits. Six two-row rounds, cancellation, failed-row
    injection and recovery passed. Eight lanes, nine FP8 pages and
    restricted VRAM: 382 frames, 6,960 promotions, 23,300 hits, four
    eight-row rounds. Outputs matched serial and no page remained.
    Served CLI: 7,395/7,395 planned, 23.0 GiB in frames, 531 MiB
    free. Paris after five thinking tokens, 48.4 prefill and 23.5
    decode tokens/s (single smoke). HTTP Paris matched in both modes,
    eight events. Cold/warm and forced-replacement checks are coverage,
    not an independent model oracle.
  - Scoped and staged whitespace and design links, anchors and table
    widths passed. No saved state, driver spill test,
    runtime resize, SSD service, CPU misses or speculative settlement.
    No matched speed comparison or corpus-quality result.

- **Format and records.** §6.2. Frames, RAM tier, SSD tier, miss planner and drafter pool use `record_stride` and
  carry over. CSF is NVFP4-only and stays off.
- **Bank kind.** It follows the block-FP8 bank precedent (`MoeGgmlBank::gate_up_format` selects the record kind;
  `fp8_expert.cuh`, `cpu/fp8_expert.cpp`, `fp8_shape`). It does not use the NVFP4 `ExpertGeometry` template, whose
  `kUnitBytes = 144` and gate/up interleave appear in 29 files.
- **Geometry.** `w1` is 4,096 rows at K 768 with no gate/up pairing: a warp's 32 rows are 32 consecutive intermediates,
  one A8/A4 block of h. `w2` is 768 rows at K 4,096, so it needs a K split (6.4× Flash-Next's down K).
- **Activation.** The clamped ReLU² as a 65,536-entry BF16-indexed table (Inkling's `Workspace::swiglu` lesson: the
  branchy form cost 43 % of a gate/up kernel), or branch-free `tanh_fast`; the op bench decides.
  - **Definition (2026-12-18, `src/ops/mxfp4/mxfp4_exact.h` `expert_relu2_bf16`).** The reference's routed experts
    (`moe.py:195-199` `clamped_relu2`, "with its BF16 rounding point") compute c = bf16(16·tanh(u/16)) in binary32,
    then h = bf16(relu(c)²); the square of a BF16 value is exact in binary32, so h is rounded once from it. The exact
    routes use `canon::softcap_c` for the clamp. NaN stays the canonical NaN, -inf, zeros and negatives give +0, +inf
    gives 256.
  - **Evidence.** Over all 65,536 BF16 inputs the table equals the fork's own function on torch CPU and a correctly
    rounded clamp; the shared experts' single-rounding form (`mlp.py`) differs on 448 inputs, so §9.9's `linear_relu2`
    keeps its own function (`.local/nemochonk/scripts/relu2_compare.py`).
- **Exact arithmetic (2026-12-18, `mxfp4_exact.h`).** A weight is c2·2^(e−128) (c2 the doubled E2M1 code, |c2| ≤ 12;
  e the UE8M0 word) and an A16 column value X·2^(emax−147). A 32-element block's P_b = Σ c2·X is exact in int32
  (|P_b| < 2^30); a row's R = Σ over live blocks of P_b·2^(e_b − e_ref), e_ref the smallest live scale word, is exact in
  int128 for spreads ≤ 90 at K ≤ 4,096; y = bf16(fl32(R·2^(e_ref + emax − 275))). Every implementation of this
  encoded W4A16 operation must return these bits, including CPU misses and GPU hits. The width of the
  accumulator and the reference exponent may vary within the proved bounds. The column encoder and FP32
  rounding are specific to this operation. For `--lossless`, take the original BF16 inputs and round the
  exact dot product directly to its declared result type (§9.11). Test cancellation across a wide exponent
  range and BF16 halfway cases that expose double rounding through FP32.
  For the encoded A16 operation, `infernix_mxfp4_exact_test` checks every output against a bignum sum of table-decoded weights (spreads 0-90, rows
  whose top blocks cancel through int128, dead blocks at scale words 3 and 246, wide-range, zero and non-finite
  columns) and, with `INFERNIX_MXFP4_MATRIX_FIXTURE`, layer 5's expert 74 (all 768 down rows, 279 above spread 26, and
  its 4,096 up rows).
- **(a) Narrow decode/verify, exact A16.**
  - Mainly the register-resident row kernel (`narrow_rows_a16.cuh`) re-derived for 24 K32-units per row group
    (gate/up) and 128 (down). Its warp ratios change, and down uses 1-2 row groups a CTA to fill 170 SMs.
  - From 5 columns, the int8-limb tensor-core form (`narrow_a16_mma.cuh`). Its A operand `[8c | c]` against
    `[H1 | H0]` spends a k32 MMA's K on one 16-element run twice, so a 32-element MXFP4 block takes **four** MMAs
    (two for the high limbs, two for the low), and `P = 2048·hi + lo` is exact in int32.
  - Accumulation relative to the row's smallest live exponent. **Bound (provisional until WS3 fixes the limb form):**
    - The x limbs are the shared ones (`a16_limbs.cuh`): X = 2¹⁴·H1 + 2¹¹·H0 + 8·L1 + L0, with H1 a signed byte, so
      |X| ≤ 2²¹. With doubled codes |c| ≤ 12, a 32-element block's P_b = Σ c·X has |P_b| ≤ 32 · 12 · 2²¹ = 3·2²⁸,
      exact in int32.
    - A row of B blocks, each shifted left by its exponent minus the row's smallest live one (at most the spread S),
      sums to at most B · 3·2²⁸ · 2^S. For `w2` (B = 128) that stays below 2⁶³ for S ≤ 26; for `w1` (B = 24), for
      S ≤ 28.
    - In int128 the same arithmetic holds S ≤ 90. The checkpoint reaches **32** (§3.3: layer 5, expert 74's `w2`), so
      int64 alone does not suffice. `MXFP4_INT64_ROW_SPREAD = 26` and `MXFP4_MAX_ROW_SPREAD = 90`
      (`tools/artifact/codecs/mxfp4_expert.py`); the converter refuses only spreads above 90. A kernel with other x
      limbs must re-derive both.
    - **WS3 decision (built as option (2) on 2026-12-18; the bench below measured the int128 sums 3.0-5.2 % slower
      than int64, one run each, which is the per-row cost option (1) would add everywhere):**
      how rows above 26 reach int128 sums, exactly and fast. Options: (1) int128 for every
      row, as the block-FP8 route accumulates; (2) per row, chosen in the kernel from the row's scale words (the
      all-blocks range is a safe selector, but it may flag more rows than the live range does); (3) per expert,
      flagged at conversion. The op bench measures (1) against (2) on layer 5, whose expert 74 is the test case.
  - **Built (2026-12-18, `cuda/narrow_mxfp4.cuh` in `nvfp4_pass.cu`; passed and benched on the RTX 5090).** Option
    (2), the same rule as the CPU kernels (c):
    - Reference: a row takes its smallest scale word when all its words span ≤ 26, else its smallest live one.
    - Width: the row sums in int64 with dead blocks skipped when its live words span ≤ 26, else in int128.
    - The kernels use the row-pair kernels' A16Act blocks (three dp4a chains a unit row, wrapping to the exact P_b),
      not the limb form above.
    - The launch is a per-call x encode, an up grid (a warp per row group, 8 a CTA) and a down grid (a CTA per row
      group).
    - Each h element goes through the bank's ReLU² table (`MoeGgmlBank::relu2`) and is counted for the down CTAs.
      Every job takes these kernels at every width: there is no tensor-core form and no wide route yet. Calls of up
      to 16 columns keep the fork route (`moe_narrow_call_columns`, as for block-FP8 banks).
    - Refused for now: the SSD fetch channel and in-place phases. Misses may be CPU-served through an MXFP4 miss
      service (c).
  - **Evidence:** `infernix_offloaded_moe_mxfp4_test` checks bit-equality with the scalar exact expert
    (`mxfp4_exact.h`) at widths 1, 3, 9, 16, 40 and 300, with experts zero-copy, staged, resident, forked, split
    and CPU-served (forked or not). Repeated calls must give the same bits. Its random experts cycle spreads 2, 26, 27
    and 88, and every call routes spread-88 experts both resident and staged: their sums reach ~2^112, past int64.
    Spreads 27-32 alone would not prove the int128 path, because this data's sums there still fit int64 (|P_b| ~2^24).
    It takes checkpoint experts with `INFERNIX_MXFP4_EXPERT_FIXTURE` and prints the bank it used.
  - **Results (RTX 5090, CUDA 13, Windows, 2026-12-18).** The test passes with both checkpoint experts (l5e74, l30e1)
    and 22 random ones. A mutant that forces int64 sums on every row fails it: the spread-88 experts differ in every
    placement (zero-copy, staged, forked, split, CPU-served). The offloaded-MoE family's 14 GPU members and the layer
    test pass with `MoeExpertSource` 8 bytes larger.
  - **int64 versus int128 (`--bench`, resident, top-10 of 512).** Every row on int64 (spread 2): 40.3 µs a layer call
    at 1 column (829 GB/s of records), 1.25 TB/s at 8-16 columns, 1,089 µs at 64. Every row on int128 (spread 32):
    3.0-5.2 % slower over 1-64 columns (41.7 µs at 1 column). The checkpoint has 279 rows past 26, all in L5 e74, so
    option (2) costs it nothing measurable; option (1) would cost every row 3-5 %.
  - **Open:** speed against the NVFP4 row-pair kernels; the tensor-core form from 5 columns.
- **(b) Wide prompt.**
  - BF16 tensor cores on exactly widened weights: the `wide_expert_b16.cu` shapes; UE8M0 widening is an exponent-field
    splat with no table. This is the reproducible and `--a16-activations` route.
  - MXFP8 × MXFP4 on `kind::mxf8f6f4` (the existing block-scaled wrapper with an e2m1 B operand, or E2M1 widened to
    E4M3 by `prmt`). This is the reference's arithmetic and the A8 candidate.
  - W4A4 on a new `mma_mxfp4_ue8m0` (`scale_vec::2X`) wrapper, gated on a ptxas probe. This is the
    `--expert-a4-activations` candidate.
  - Tiles come from `wide_expert.cuh` (128 × 64, 3 stages, 1 producer + 8 consumers, 2 CTAs/SM; ~41.5 KB a stage set
    for MXFP4 [E]).
- **Workspace.** At I = 4,096 the h rows are 8 KiB an entry in BF16 (335 MB at a 4K-token call). Prompt calls are
  column-chunked as `kLosslessChunkColumns` does, or the A8 planes (~4.6 KB) are used. `experts_workspace_bytes` is
  re-derived.
- **(c) CPU miss kernels.** `cpu/w4a16_expert.cpp` (exact A16, narrow and three-limb blocks, AVX2/AVX-VNNI on the
  13900K, AVX-512 under SDE) and `cpu/w4a8_expert.cpp` (A8). The decode is a `vpshufb` LUT of doubled codes, 8 quads a
  unit. Estimated rate ~0.83× Flash-Next's experts a second.
  - **Built (2026-12-18, `cpu/mxfp4_expert.{h,cpp}`; the expert team's `Options::mxfp4` and the miss service's
    `Options::mxfp4`, pinned records only: no SSD tier, CSF records or 8-bit requests).** The exact A16 route of one
    expert (`mxfp4_up` through the bank's 65,536-entry activation table, `mxfp4_down`) on the
    W4A16 CPU encoding: an MXFP4 block is two `A16CpuBlock`s, each in its narrow or wide form.
  - **Per-row sums.** A row group's plan takes a row's smallest scale word as its reference when all its words span at
    most 26 binades (no liveness test), else its smallest live word; the vector kernels (AVX2, AVX-VNNI, AVX-512 VNNI)
    sum P_b·2^(e_b − e_ref) in int64 with the shift saturated to [0, 26] (outside it a block is dead), and rows whose
    live words span more are recomputed in int128 by the scalar reference. On the checkpoint that is 279 of layer 5's
    expert 74's down rows and no other row (the census of §6.2).
  - **Evidence.** `infernix_offloaded_moe_mxfp4_cpu_test`: every ISA of the i9-13900K (scalar, AVX2, AVX-VNNI) at
    widths 1-8 bit-equal to `mxfp4_exact.h` on random experts (spreads 2, 26, 27, 32, dead and all-dead rows,
    narrow and wide column blocks, a NaN column) and on layer 5's expert 74 and layer 30's expert 1 (fixtures from
    `python -m tools.mistral5.expert_fixture`, whose converter-encoded record equals the test's own packing). Against
    FP64 (independently decoded weights over the BF16 inputs), every up output and every output lies within half a
    BF16 ulp + 2^−24|v| + 2^(emax−148)·Σ|w| (worst 0.999 of the bound, from BF16 rounding); outputs whose bound is
    mostly the A16 term reach at most 0.50 of it, and the outputs' relative L2 error against the FP64 chain is 0.0016
    to 0.0017, a BF16 rounding's. So A16's 21-bit columns hold ReLU²'s h without visible loss, and the limb form
    stands for the GPU kernels.
  - **Not yet measured or run:** AVX-512 (SDE), the Linux build, and the speed against the NVFP4 CPU kernels.
- **(d) Lossless.** `Mxfp4Rg16Format` in `lossless/linear_impl.cuh` (weight `2c × 2^(e−128)`, group 32) and
  `Route::Mxfp4Rg16`, reached through `lossless_expert.cuh`.
- **Candidate.** Dead-row skipping. Up to ~12 % of `w1` rows sit near 2^-60 in the worst sampled layer (layer 5),
  but almost none do in layers 30 and 57. The gain is layer-dependent and probably small overall. It is not exact, so
  it would be a fast path only, measured first.
- **Qualification.**
  - Tests: `test_offloaded_moe_b16.cu` (criteria H/Y/E/R/I/F against an independent FP64 decode),
    `test_offloaded_moe_fp8.cu` (new bank kind), `test_offloaded_moe_a16_cpu.cpp`, the codec test beside
    `tests/artifact/test_mxfp8_expert.py`, and `test_lossless_linear.cpp`. Widths 1-8, 9, 16, 24, 65, 160, 1,024,
    4,096, 16,384; skewed popularity; Inf/NaN columns.
  - Bench: `offloaded_moe_wide_bench.cu`.

### 9.9 Dense projections, ReLU², head

- **Built (2026-12-19, Codex)** — `ad02f5b4a`, claim
  `1839608af`. Added `--nano` to `bench/ops/bf16_p12_sweep.cu`.
  This benchmark checks exact unpacking, compares cold graph medians
  in both orders, checks projection words and samples FP32 head
  outputs against FP64. No change to runtime packing. On Windows
  Python 3.11 `-B -c` checked dimensions, layer pattern and
  safetensors header offsets for the five matrices. Dropping the
  gate rows failed the expected row count. No build or GPU run yet.
  - Next, in a guarded window, extract contiguous BF16 bytes from
    `output.weight` and `layers.7` of the checkpoint. GDP input is
    `attention.{wq,wk,wv,wo_gate}.weight` in that order, GDP output
    is `attention.wo.weight`, latent matrices are
    `routed_expert_{down,up}_proj.weight`. Use a new directory of
    `bf16_NxK.bin` files. Build `infernix_bf16_p12_sweep` and
    `infernix_ops_linear_test`. Run `infernix_ops_linear_test.exe linear_bf16_p12`
    and `infernix_bf16_p12_sweep.exe --nano --real DIR --shape NxK --t-list 1,2,4,8,16,17,128,512,4096 --warmup 3 --repeat 15`
    for 18432x3072, 3072x1536, 768x3072 and 3072x768.
    For 262144x3072 use `--t-list 1,2,3,4,5,6,7,8,9,16,17,32,33,64,65`.
    Measure load peak, cache capacity, scoring and generation if
    a packed route wins. Preserve the separate screened head path.

- **Claimed (2026-12-19, Codex)** — Measure the §6.1 lossless
  BF16 packing option on the actual vocabulary head, GDP and
  latent shapes. §16.9 found 137.66 ms of GDP input projection
  and 56.25 ms of head work in a drafted conversation. Compare
  the current invariant BF16 and P12 Ops on the same values
  with cold L2 graph medians in both orders. Check unpacked
  words, escapes and output changes, including long prompt
  costs. An exact storage transform need not preserve a GEMM's
  summation order. Require direct numerical checks and a
  generation win before enabling any route. Leave lossless,
  screened targets and explicit Q8 weights alone.

- **Claimed (2026-12-19, Codex)** — Extend both 2-bit head
  screens to K=3072. At 9–16 columns fit the 5090 shared
  memory limit with a three-stage ring and reuse a retired stage
  for partial sums. Exercise Q4 shortlist and BF16/Q8 target
  heads against the screen and exact-row oracles. Measure the
  proposal separately. Keep target screening out of ordinary
  execution pending its own quality and performance gates.

- **Built (2026-12-19, Codex)** — `7f45e51aa`,
  `include/infernix/ops/screened_head.h`,
  `src/ops/screened_head/{screened_head,screened_head_wide}.cu`,
  `tests/ops/{test_screened_head,test_screened_head_topk}.cpp`,
  `tools/convert/screen.py`. At width 3072 and 9–16
  columns, three stages with separate partials would need
  102656 B. Synchronize and reuse a retired stage, fitting
  98560 B. Four stages at 1–8 columns.
  - Windows RTX 5090 MSVC CUDA 13.4 Release. Build
    in §14.4 at `b27a85bc0` after the earlier
    `build_native_target.bat infernix-serve infernix-certify
    infernix_bench infernix_bench_support_test infernix_ops_offloaded_moe_test
    infernix_mistral5_prefill_real_test infernix_mistral5_chain_real_test
    infernix_mistral5_logits_real_test infernix_mistral5_pair_real_test
    infernix_ops_sampling_test`. `infernix_ops_sampling_test screened_head_topk`
    passed. Unplanted top-16 recall on eight columns
    FP8 .992, Q8 .648, NVFP4 1.000 in both scale forms
    (5120-wide regression). `infernix_ops_sampling_test
    screened_head` passed. Projection times below in µs
    from the synthetic Op test. Q4 compares the top form
    with the full projection alone. BF16 and Q8 compare
    the logits forms. Full head → screened.

  | K | Q4 T1 | BF16 T1 / T8 | Q8 T1 / T8 |
  |---|---|---|---|
  | 3072 | 145.997 → 137.229 | 887.789 → 180.994 / 889.006 → 191.813 | 458.269 → 171.674 / 924.842 → 215.706 |
  | 2560 | 124.392 → 125.138 | 701.930 → 156.930 / 702.230 → 167.648 | 359.670 → 144.026 / 731.427 → 158.157 |
  | 2048 | 101.944 → 107.333 | 564.411 → 134.605 / 565.018 → 150.238 | 307.384 → 128.971 / 307.782 → 145.870 |

  - In table order, Q4 draft differences 0/28 structured
    for each, 1/0/0 of 16 flat. Rank differences
    11/14/1 of 112 structured and 12/7/4 of 64 flat,
    all explained by selection. Worst normalizer errors
    .197626/.186066/.217073 nats. Mutating margin to zero
    changed 3/0/4 of 8 winners, to 1000 changed none
    and 2/3/0 ranks. Q4 screening cost more than projection
    alone at the two smaller widths. BF16/Q8 structured
    argmax 0/39 differences throughout. Flat argmax
    differences 0/1/0 and 0/1/1 of 16 respectively.
    T=1/5/8/9/16, flat 16 and margin 1000 T4 had no
    rescore-set or FP64 screen score bound violations.
    Worst fractions of bound .034476/.036914/.043132.
    No fault injection, inference timing or target-screen
    approval. Links, table widths and `git diff --cached --check`
    passed.

- **Built (2026-12-19, Codex)** — `7865d2071`.
  Screen the indexed proposal only when allowed and no
  confidence cutoff is requested. Use the complete target
  head for verification. Account for the stored copy in
  planning and execution and share the sample workspace.
  `src/models/mistral5/{load/mtp.h,load/mtp.cpp,
  execution/mtp.h,load/trunk.h,load/trunk.cpp,
  program/chain.cpp,program/score.cpp}`,
  `src/runtime/{engine/mistral5_instance.cpp,contract/option_table.cpp}`,
  `tests/models/mistral5/test_chain_real.cpp`,
  `tools/bench/mistral5_drafting.py`, `bench/README.md`,
  `docs/{cli,serving}.md`. Additional expert bindings and
  acceptance controls in §9.12.
  - Same machine and builds as above and §11 at `63dbc9178`.
    Python 3.11.15 `python -B -m py_compile
    tools/bench/mistral5_drafting.py` and `python -B -m
    tools.bench.mistral5_drafting --help` passed.
    `--serve missing --artifact missing --out missing
    --compare-screens --spec-min-p 0.5` refused before load.
  - `INFERNIX_TEST_MISTRAL5_INDEXED=nano-screens-2.infernix
    INFERNIX_TEST_MISTRAL5_SCREENED=1
    infernix_mistral5_chain_real_test --indexed` passed.
    Plan delta 113246208 bytes, zero under the cutoff.
    Forced target rows matched on 16-token histories,
    7/7 and 4/10 accepted for both heads. Gate 0 captured
    60/254, 4 ordinary. Gate .5 eager and captured 51/123,
    41 ordinary. Gate 1 eager 0/0, 154 ordinary.
    C8 K2 6 full batches, 137/233 accepted, 6908 frames.
    24 graphs measured 74 MiB under 96 MiB allowance.
    Tested single and concurrent token IDs. No approval for
    target screening. Free generation comparison pending.
    Links, table widths and `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — Deployment check for
  `7865d2071` and `7f45e51aa` with the new NVFP4 registrations
  under test (inactive on this Q8/Q2 artifact). Same files as
  above. Windows RTX 5090 CUDA 13.4.92 MSVC Release.
  `python -B -m tools.bench.mistral5_drafting --artifact
  nano-screens-2.infernix --serve <infernix-serve> --out
  screened-paired-1 --compare-screens --weights served
  --sample --max-depth 3` using Python 3.11.15.
  C1 INT8, graph, calibrated cold start per arm.
  8 decode-4m excerpts twice in order, preset sampling
  seed 9017, five thinking tokens, up to 128 output tokens.
  Indexed Q4 (I), same with Q2 proposal screen (S).
  K0 neither head active. SI/IS/SI/IS order for K0–3.
  All 128 responses checked for identical IDs, termination
  and prompt count per matched request. Full target projection.
  - `python -B -c` reading completed arm JSON and startup
    logs, first K0/1, then adding K2 and K3. Each arm
    2328 prompt tokens and 1920 decode intervals. First,
    repeat and pooled across 16 requests. Mean TTFT,
    throughput as total tokens over summed corresponding
    seconds, summed HTTP wall and total accepted/offered.
    Verified planned and actual cache frames per startup.

  | K/head | Frames | TTFT ms | Prefill tok/s | Decode tok/s | Wall s | Drafts |
  |---|---:|---|---|---|---|---:|
  | 0I | 7356 | 427.00/441.49/434.24 | 341.81/330.68/336.15 | 126.44/131.20/128.78 | 11.030/10.936/21.966 | 0/0 |
  | 0S | 7356 | 428.09/444.41/436.25 | 340.97/328.46/334.60 | 126.93/131.24/129.05 | 11.017/10.916/21.933 | 0/0 |
  | 1I | 6991 | 452.30/456.73/454.51 | 322.71/319.69/321.19 | 145.51/158.43/151.70 | 10.283/9.796/20.079 | 754/1128 |
  | 1S | 6957 | 455.46/457.74/456.60 | 320.47/318.89/319.68 | 145.89/158.04/151.72 | 10.270/9.786/20.056 | 752/1130 |
  | 2I | 6990 | 445.98/442.41/444.19 | 327.40/329.99/328.69 | 138.47/155.50/146.49 | 10.570/9.739/20.309 | 946/1876 |
  | 2S | 6956 | 451.96/449.09/450.53 | 322.96/325.13/324.04 | 139.28/155.66/147.02 | 10.551/9.818/20.369 | 944/1876 |
  | 3I | 6989 | 444.61/439.53/442.07 | 328.32/332.15/330.22 | 128.18/145.69/136.38 | 11.075/10.114/21.188 | 1006/2604 |
  | 3S | 6956 | 445.16/440.05/442.60 | 327.88/331.86/329.86 | 131.07/147.92/138.99 | 10.909/10.033/20.942 | 1004/2606 |

  - Faster pairs of 16, minimum to maximum percent change
    in parentheses. Lower times and higher rates win.

  | Comparison | TTFT | Prefill | Decode | HTTP wall |
  |---|---|---|---|---|
  | 0 S vs I | 6 (-0.53 to 2.05) | 7 (-2.06 to 0.56) | 7 (-1.09 to 1.16) | 9 (-1.96 to 1.80) |
  | 1 S vs I | 5 (-0.64 to 2.16) | 5 (-2.11 to 0.54) | 10 (-2.32 to 1.27) | 7 (-2.19 to 2.10) |
  | 1 I vs 0I | 0 (0.96 to 10.19) | 0 (-9.28 to -0.91) | 16 (0.84 to 40.96) | 15 (-17.32 to 0.75) |
  | 1 S vs 0S | 0 (0.42 to 12.27) | 0 (-11.14 to -0.49) | 16 (0.01 to 41.93) | 15 (-17.14 to 1.38) |
  | 2 S vs I | 1 (-1.36 to 2.50) | 1 (-2.27 to 1.38) | 12 (-2.17 to 2.53) | 5 (-1.81 to 3.14) |
  | 2 I vs 0I | 4 (-4.84 to 10.63) | 4 (-9.71 to 5.13) | 13 (-13.79 to 50.10) | 13 (-21.12 to 11.42) |
  | 2 S vs 0S | 3 (-3.82 to 9.78) | 2 (-9.12 to 3.89) | 13 (-13.06 to 51.40) | 12 (-20.07 to 11.36) |
  | 3 S vs I | 7 (-1.40 to 1.41) | 8 (-1.38 to 1.32) | 15 (-0.18 to 3.81) | 15 (-2.78 to 0.95) |
  | 3 I vs 0I | 5 (-6.21 to 9.99) | 5 (-9.11 to 6.61) | 12 (-23.73 to 39.54) | 11 (-18.18 to 21.85) |
  | 3 S vs 0S | 7 (-6.74 to 10.05) | 7 (-9.33 to 7.31) | 12 (-20.78 to 44.68) | 11 (-19.08 to 18.62) |

  - At K1, best aggregate wall and decode with either head,
    at the cost of slower prefill and TTFT on every pair.
    Screening cost 34 frames at K1 and K2, 33 at K3.
    Two fewer accepts per depth with the screen. K1 S
    gained .0255 tok/s pooled, lost on repeat and lost
    wall on 9/16 pairs. K2 gained .53 tok/s but lost
    .060 s aggregate wall. K3 S gained 2.61 tok/s
    with 15/16 decode wins. Single order per depth. No
    resolved K1 advantage from screening, no change of
    automatic depth. Further ABBA and C8 timing pending.
    No token mutation, alternate target or quality threshold
    change. Links, tables and `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — `7b513e7ba`. Shared screen
  regression test and scope comment in
  `tests/models/qwen4/test_fast_paths.cpp` and
  `src/models/qwen4/program/fast_paths.cpp`. Windows
  RTX 5090, CUDA 13.4.92 MSVC Release.
  `build_native_target.bat infernix_bench infernix_ops_offloaded_moe_test infernix_bf16_flash_next_sweep infernix_ops_recurrent_test infernix_gated_delta_product_bench infernix_mistral5_prefill_real_test infernix_option_matrix_test infernix_cli_options_test infernix_serve_options_test infernix_qwen3_5_fast_paths_test infernix_qwen4_fast_paths_test`
  passed. `ctest --test-dir build-windows -C Release --output-on-failure --no-tests=error -R "^infernix_(option_matrix|cli_options|serve_options|qwen3_5_fast_paths|qwen4_fast_paths)_test$"`
  failed the Qwen4 case only, so the first window stopped
  before timing. The old negative fixture used width 3072,
  now supported by the shared screen. Test synthetic 3072
  as applicable for the screen, still refused for Nano's
  BF16 candidate, and use 4096 for the unsupported width.
  No new Qwen4 runtime registration or model support.
  Repeated build and CTest after that correction, passed
  all five including the negative Nano-on-Qwen check.
  `git diff --cached --check` passed. No numerical change.
  A PowerShell command preparation failed syntax validation
  on the test-name regex. Fixed quoting and checked with
  `[Management.Automation.Language.Parser]::ParseInput`
  before running either command.

- **Claimed (2026-12-19, Codex)** — Trial `screened-lm-head`
  on Nano target logits as an explicit fast-path candidate.
  Limit it to short greedy generation and verification calls.
  Preserve full projection for sampling, constrained draws,
  readout and scoring. Require a stored screen and report its
  allocation. Compare against the same unscreened controls on
  fixed and free histories, recording token changes, regret,
  time and expert frames. No automatic use before the gates.

- **Built (2026-12-19, Codex)** — `553189cfb`, claim `9b3cb2aa5`.
  `src/models/mistral5/{load/trunk.{h,cpp},program/{program.h,score.cpp,generation.cpp,lanes.cpp,chain.cpp}}`,
  `src/runtime/{contract/option_table.cpp,engine/mistral5_instance.cpp}`,
  `tests/models/mistral5/test_chain_real.cpp`, `docs/{cli,serving}.md`.
  Explicit `--fast-path screened-lm-head` binds the stored full
  vocabulary Q2 plane. The candidate selects the projection outside
  the captured trunk per compact batch. One ineligible row keeps
  the entire call on full logits. Candidate marked request-variant.
  - RTX 5090, Windows Release MSVC 14.52, CUDA 13.
    `build_native_target.bat infernix infernix-serve infernix-certify infernix_bench infernix_cli_options_test infernix_serve_options_test infernix_option_matrix_test infernix_mistral5_chain_real_test infernix_decode_quality_gen infernix_decode_quality_judge`
    passed with C4244 conversions. Ran the first three tests by
    name without arguments, all passed including matrix golden.
    `INFERNIX_TEST_MISTRAL5_INDEXED=<base>/nano-screens-2.infernix infernix_mistral5_chain_real_test --target`
    passed. Plan charged 226,492,416 bytes for the plane. Mutations
    disabling fast paths, disabling screens, selecting scoring and
    duplicating the candidate all refused. No kernel fault injection.
    Served and Default, INT8, K0 and K1. First prefill token and
    complete observed histories matched controls (32 × 262144
    logits), sampled and penalty outputs matched, both depths
    agreed. On the Python merge prompt no disagreements with full
    greedy on the candidate history, mean and worst regret zero in
    each of four runs of 32. General mask mixtures not exercised.
  - Under `.local/nemochonk/codex-score-1218/target-greedy-1`,
    Python 3.11 `tools.bench.mistral5_drafting.prompts()` to
    `prompts.txt` with one `<<<END>>>` line per record.
    `infernix_decode_quality_gen ../nano-screens-2.infernix prompts.txt <arm>-k<K>.txt 8 512 128 prompts kv=int8 debug {plain|mtp drafts=1} [path=screened-lm-head]`.
    ABBA by process (base1, trial1, trial2, base2) for each depth.
    Served A16 C1, 89–228 prompt tokens. `Get-FileHash` identical
    for all eight files (1,024 generated tokens each). Every K1
    run accepted 408/602, with six plain steps. Seconds below
    exclude model load. Rates pool 2 × 1,016 decode tokens over
    both repeats. No separate TTFT measurement here.

  | K | Head | Frames | Wall s | Prefill s | Decode s | Decode tok/s |
  |---|---|---|---|---|---|---|
  | 0 | Full | 7333 | 11.047 / 11.001 | 3.294 / 3.244 | 7.630 / 7.631 | 133.15 |
  | 0 | Screen | 7265 | 10.396 / 10.337 | 3.338 / 3.308 | 6.938 / 6.914 | 146.70 |
  | 1 | Full | 6933 | 10.015 / 9.956 | 3.434 / 3.395 | 6.447 / 6.426 | 157.85 |
  | 1 | Screen | 6866 | 9.740 / 9.648 | 3.464 / 3.460 | 6.151 / 6.061 | 166.39 |

  - Pairing by repeat at K0 then K1, screen wall time fell
    5.90/6.04% and 2.75/3.10%, decode fell 9.07/9.41%
    and 4.60/5.67%. Prefill worsened 1.32/1.96% and
    .87/1.92%. Equal outputs here cannot establish a general
    recall bound. No automatic selection, full qualification
    and absolute lossless comparisons open. Links, table widths
    and `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — Absolute check of
  `553189cfb`. Same host and generator files above.
  Python 3.11 `Path.read_bytes()` comparison found one
  distinct file, then `infernix_decode_quality_judge --prompts
  --report judge.json ../nano-screens-2.infernix prompts.txt
  base1-k0.txt` passed on Windows RTX 5090 Release CUDA 13.4.
  Exact weights and BF16 KV, lossless on each continuation's
  actual history. `Get-Content -Raw judge.json | ConvertFrom-Json`
  gave 124,125,121,124,128,126,127,126 agreements out of
  128 each. Pooled 1001/1024, mean logprob −.3581, mean
  regret .0045 nats, median first disagreement 31. One
  above 1 nat, segment 2 token 113 (26806 versus 6804,
  1.12667). The same miss occurs without the candidate.
  No changed token or injected mutation, no long-context
  or distribution claim. Links, table widths and
  `git diff --cached --check` passed.

- **Built (2026-12-18, Codex)** — `c8fe0ac0f`, claim `f377e4898`.
  `include/infernix/ops/linear.h`, `src/ops/linear/{linear.cpp,mxfp8/mxfp8_dispatch.{h,cpp}}`,
  `tests/ops/linear/test_mxfp8_a16.cpp`. Reuse the registered MXFP8
  matrix schedules at all widths under A16ColumnInvariant. Previously
  this policy entered the generic per-column fallback. Mask activation
  flags. Shared implementation includes the five Flash-Next shapes.
  - Build and commands in §9.5. MXFP8 A16 Linear passed all eleven
    shapes including sampled FP64, graph T=257, repeated and dirty
    shared memory cases. With F16Accumulate and Fp8A8PairBlock32
    both requested, invariant columns matched standalone output bits
    through each shape's schedule seams. Checked rejection of a
    nonregistered shape. No additional mutation or performance claim
    for Flash-Next. Real sparse test passed, relative L2 BF16
    0.001649, served 0.001661, draft 0.001672, Q2 expert 0.001819,
    MTP stem 0.001378. Q4, BF16, K/V split history and replacement
    checks passed. Full Engine width check in §11.

- **Built (2026-12-18, Codex)** — `a1d5657f5`, claim `0086a85c8`.
  `src/ops/linear/mxfp8/mxfp8_product.cu`,
  `tests/ops/linear/test_mxfp8_activation.cpp`. Exact signed 64-bit
  reduction when the combined scale span is at most 13 (E4M3FN ×
  E4M3FN, K ≤ 12288) or 29 (E4M3FN × E2M1, K ≤ 4096). Otherwise
  retain 19 limbs. Both finish with one exact BF16 rounding.
  - §11's combined build and machine. Ran
    `build-windows\tests\Release\infernix_ops_linear_test.exe mxfp8_activation`
    and `build-windows\tests\Release\infernix_ops_offloaded_moe_test.exe offloaded_moe_mxfp4`.
    Passed. Extreme cancellation and the two adjacent spans at
    K 3072/4096/12288 dense and 768/4096 expert against exact FP64
    values for both signs, eight eager/graph cases for both zero
    modes. All widths and placements agreed with the exact expert
    on 40 random records, zero checkpoint records in this Op test.
  - Mutated the cutoff arithmetic in Python 3.11.15 (no compiled
    mutant). Both one-bit increases changed the sign bit for the
    max-code cases. Unshifted first group included. Command passed.
    ```powershell
    & 'E:\Infernix\.local\venv311-cuda\Scripts\python.exe' -B -c 'import sys
    assert sys.version_info[:2] == (3,11)
    for k,b,d in [(12288,448*512,13),(4096,12,29)]:
     for shift in (d,d+1):
      v=448*512*b*(32+((k-32)<<shift))
      print(k,shift,v, v>=1<<63)
      assert (v>=1<<63)==(shift>d) and v<1<<64'
    ```
  - **Built (2026-12-18, Codex)** — `a1d5657f5` full-model
    repeat, same files and GPU as above. Windows Python 3.11.15 and
    MSVC Release. Both model checks passed in the window where the
    separate prefix restart fixture failed (§13).
    ```powershell
    build_native_target.bat infernix_mistral5_prefix_cache_real_test infernix_mistral5_chain_real_test infernix_mistral5_pair_real_test infernix-perplexity
    $slice='E:\Infernix\.local\nemochonk\slices\codex-m1-1218'
    $env:INFERNIX_TEST_MISTRAL5_SLICE="$slice\m1.infernix"
    $env:INFERNIX_TEST_MISTRAL5_REFERENCE='1'
    $env:INFERNIX_TEST_MISTRAL5_R1="$slice\R1-SB"
    $env:INFERNIX_TEST_MISTRAL5_TRACE="$slice\engine-SB-i64"
    .\build-windows\tests\Release\infernix_mistral5_pair_real_test.exe
    $folder='E:\Infernix\.local\nemochonk\codex-score-1218\pilot-2048'
    .\build-windows\apps\Release\infernix-perplexity.exe 'E:\Infernix\.local\nemochonk\out\mistral5-nano-full-20261218.infernix' --corpus "$folder\manifest.json" --context 1024 --stride 512 --prefill-chunk 512 --kv-dtype bf16 --reference --weights served --kl-reference "$folder\lossless.top" --save-top-tokens "$folder\reference-i64.top" --output "$folder\reference-i64"
    ```
    Python `-B -c` with `Path.read_bytes()` equality on
    `{streams.bf16,logits.f32,decode-streams.bf16,decode.f32}` against
    `engine-R1-SB-m1` passed (71 inputs, nine logits rows, eight forced
    steps). Same byte check on `reference{,-i64}.top` passed, 6985268
    bytes. Python `-B -` with `json.loads` of both `report.json` files
    matched overall and KL. The initial per-stream assertion still
    included window durations and failed. Printed differing keys,
    removed only `seconds` from each stream and nested window, and
    all other fields matched. PPL 7.7223722864483015, mean NLL
    2.044121607823191, 3404 targets. Wikitext, PG19, Chinese Wikipedia
    and NInfer scoring seconds 17.30→7.10, 20.20→8.71, 104.44→41.64
    and 22.68→8.85. All six windows faster (2.32–2.56×), total
    164.622→66.304 s (2.48×). One run per build. No additional
    mutant or inference speed claim. Same R1 numerical gaps as §14.4.

- **Built (2026-12-18, Codex)** — `79c9d94f3`, claim
  `ae82d587e`. `include/infernix/ops/{mxfp8_activation,mxfp8_product}.h`,
  `src/ops/linear/mxfp8/{mxfp8_activation.cu,mxfp8_product.cu,sources.cmake}`,
  `tests/ops/linear/test_mxfp8_activation.cpp` and
  `tools/mistral5/reference/probe_mxfp8.py`. Group-scaled
  MXFP8×MXFP8 and MXFP4×MXFP8 exact products. Keep integer codes
  and exponent bytes through a 608-bit sum with one BF16 rounding.
  Explicitly select the mathematical or SM120 zero-scale convention.
  - Windows RTX 5090, MSVC Release, CUDA 13.4.92. §9.8 build.
    `.\build-windows\tests\Release\infernix_ops_linear_test.exe mxfp8_activation`
    passed both activation conventions at the four shapes below.
    Exact cancellation of products too large for binary32 left the
    expected small signed result for all 32 rows K=3072/4096/12288
    and both full expert shapes with padded gather/scatter. This
    detects rounding the first product or either huge partial to
    FP32. No separate mutated build or speed claim.
    ```powershell
    $obj='build-windows/src/ops/CMakeFiles/infernix_ops.dir/Release'
    $dump='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\cuobjdump.exe'
    E:\Infernix\.local\venv311-cuda\Scripts\python.exe -B tools/cuda_stack/check_pdl_wait.py check "$obj/offloaded_sparse_moe/cuda/latent.cu.obj" "$obj/linear/mxfp8/mxfp8_activation.cu.obj" "$obj/qsa/qsa_index_select_fp8.cu.obj" --cuobjdump $dump --jobs 1
    E:\Infernix\.local\venv311-cuda\Scripts\python.exe -m py_compile tools/mistral5/reference/probe_mxfp8.py
    ```
    Both passed. Eight waiting kernels, zero premature loads or
    unknown origins. The exact product uses ordinary stream order.
    No comparison to SM100 hardware. The fork's default mathematical
    comparison still fails for scale byte zero as detailed below.

- **Built (2026-12-18, Codex)** — `0aa3647e0`, claim `b27757758`.
  `include/infernix/ops/mxfp8_activation.h`, `src/ops/linear/mxfp8/{mxfp8_activation.cu,sources.cmake}`,
  `tests/ops/linear/{test_mxfp8_activation.cpp,tests.cmake}`,
  `tools/mistral5/reference/probe_mxfp8.py`. Dynamic activation
  encoder, one UE8M0 scale per 32 BF16 values, E4M3FN nearest even.
  - Windows Python 3.11.15 `python.exe -m py_compile tools/mistral5/reference/probe_mxfp8.py`
    and `python.exe -B -` calling its `oracle` on 5 groups. Passed
    finite endpoint, signed zeros, subnormal, midpoint, carry and
    exponent boundaries. `inputs(4096)` first 128 and 1121 groups
    had 1,583 and 22,369 nonzero codes, all scale byte zero, with
    the next peak at byte one.
  - Built as in §9.5. Windows RTX 5090, CUDA 13.4.92, MSVC Release.
    `.\build-windows\tests\Release\infernix_ops_linear_test.exe mxfp8_activation`
    passed eager and graph at [K,T] = [768,17], [3072,340],
    [4096,1], [12288,129]. Each pass checked 408/32640/128/49536
    groups against independent FP64 distances to the E4M3 lattice,
    with every finite BF16 peak, opposite signs and changed inputs.
    No guard or input change.
  - Pinned vLLM `16916ca`, FlashInfer CUTLASS on all five scaled
    R1-SB linears per `R1-SB/log.txt`. WSL command under GPU and
    build locks, twice, the second with the flush diagnostic.
    ```bash
    source "$HOME/nemochonk/venv/bin/activate"
    python -B /mnt/e/Infernix/.local/wt-mistral5-design/tools/mistral5/reference/probe_mxfp8.py
    ```
    **Both failed mathematical parity.** K=3072/4096/12288, zero
    scale-byte mismatches in 36864/32768/49152 groups but
    44738/23952/44738 unequal codes in 2240/1247/2240 groups.
    Applying the signed-zero mutation only to groups of scale byte
    zero accounts for every difference, zero other mismatches. Keep
    this distinct from the mathematical minimum-power rule. Real
    activation frequencies and the Blackwell expert path remain
    unverified. No model speed or quality conclusion.

- **Built (2026-12-18, Codex)** — `5204ec2e0` claim, `540ec8e92` implementation.
  `include/infernix/ops/clamped_relu2.h`, `src/ops/{CMakeLists.txt,clamped_relu2/}`,
  `src/models/mistral5/{load,execution}/ffn.{h,cpp}`,
  `tests/models/mistral5/test_ffn_real.cpp`. Separate in-place activation on
  4,096 and 12,288 rows between two linears. Commands in §5.1.
  - The exhaustive oracle caught CUDA tanhf at BF16 0x40b1 (5.53125).
    One word differed, 0x41e2 instead of 0x41e3 at width 4,096, despite
    relative L2 0.000164. CPU diagnosis with `E:\Infernix\.local\venv311-cuda\Scripts\python.exe -`
    (NumPy BF16 sweep, perturb the FP32 clamp by ±1 and ±2 ulps) reproduced
    the downward crossing. The small-input canonical polynomial in the same
    harness gave a square of 0x41e28002, just above the midpoint. Switched
    to `canon::tanh_c` without relaxing the test. Both widths now match all
    65,536 input patterns (NaNs by class), relative L2 0.000164. Moving
    the clamp round before the square changed 448 words, previously 447.
    Real FFN basis inputs 31/1224/3071, relative L2 0.001621–0.001681 across
    BF16 and MXFP8 dense and shared branches and Q8 drafter. Scratch matched
    the plan at 73,728/24,576 B for dense/shared. Offline audit with §5.1
    variables, `E:\Infernix\.local\venv311-cuda\Scripts\python.exe -B tools/cuda_stack/check_pdl_wait.py check "$base/clamped_relu2/clamped_relu2.cu.obj" --cuobjdump $dump --jobs 1`
    passed one waiting kernel, zero early loads.
  - No fused epilogue or speed/quality comparison against it.

- **MXFP8 W8A16.** Six shapes are registered: (4096, 3072), (256, 3072), (3072, 4096), (512, 3072), (12288, 3072),
  (3072, 12288). The MTP stem `mtp_linear` [3072, 6144] runs in its drafting form (§9.12).
  - Each is a `Mxfp8LinearShape` with `launch_a16` / `f16` / `pair_block32` on `mxfp8_linear_a16_tma`.
  - **A generic fallback is added first**: today an unregistered MXFP8 shape throws.
  - The schedule `Fp8A16RingMmaSchedule<64,64,2,4,2,2>` is ~49.7 KB, so 2 CTAs/SM. Every schedule keeps one FP32 chain
    per column in ascending K, so it is column-invariant.
- **Q8.**
  - `Q8LinearGeometry` entries for GDP q/k/v/z ([18432, 3072] as the parent), wo [3072, 1536] and latent up
    [3072, 768].
  - Generic routes first, tuned entries for the largest.
  - `q8-dual-int8` (TMA-fed, tail tile) for prompts.
- **ReLU².** A new `linear_relu2` Op mirroring `linear_add`'s epilogue functor (`LinearIdentityEpilogue::apply` on the
  reduced FP32 accumulator). Profiles are MXFP8 [12288, 3072] and [4096, 3072] (and BF16 under exact weights). Fused
  is measured against `linear` + a separate ReLU² encode (the 35B's shared-expert caution).
- **Head.**
  - FP32 logits via `projection_fp32`: the BF16 tensor-core route for `served` and `exact`, and the Q8 tensor-core head
    (`projection_fp32_q8_mma.cu`) templated on K (`kK = 2048` today) for the default.
  - `screened-lm-head` and the Q4 proposal head need `screened_head_width` 3,072.
  - **Screen policy.**
    - **Storage.** Both 2-bit screens are stored at conversion (§6.1); none is fitted at load. Each screen is keyed to
      the projection it screens and its width: the stored screen of the BF16 head, used against whichever head form
      the weight set binds.
    - **The proposal screen** changes the proposal distribution. Verification must use the actual screened distribution (§12).
    - **The target screen (`screened-lm-head`)** shortlists the verify head and can drop the winning logit. It is a
      fast path, qualified under the fast-path policy, and kept out of `--lossless`, `--reference` and every other
      bit-exact admission. The exception is a screen that proves a conservative bound with an exact fallback.
    - **Checks.** An adversarial fixture in which the screen omits the winner; full-logit comparisons; plain-versus-
      speculative invariance.

### 9.10 Vision tower (D14)

- **Built (2026-12-18, Codex)** — `9f2af3c74`,
  `tools/mistral5/reference/vision_capture.py` measures first-block
  SwiGLU on the actual gate and up outputs, before down projection.
  **Rejected** a separate BF16 SiLU cast after a local trial in
  `src/ops/vision_patches/pixtral.cu`, `include/infernix/ops/vision_patches.h`,
  `src/models/mistral5/execution/vision.cpp` and `tests/ops/test_pixtral_layout.cpp`.
  Removed only those trial hunks after validating their hashes.
  Retain the original single cast in `964c6f113`. RTX 5090,
  Windows CUDA 13.4.92 MSVC Release, pinned WSL fork as below.
  - `build_native_target.bat infernix_mistral5_multimodal_real_test infernix_mistral5_vision_real_test infernix_ops_elementwise_test infernix-serve infernix infernix_bench infernix-perplexity`
    passed. Under `build-windows\tests\Release`,
    `infernix_ops_elementwise_test.exe pixtral_layout` passed,
    including the trial two-cast FP64 oracle. Omitting the first
    rounding in this oracle changed 5904/648629/17837757 of 6144
    outputs × 4/440/12100 patches. The mixed Engine test below
    passed again with the trial (`infernix_mistral5_multimodal_real_test.exe`,
    same full model), same token counts and reuse, cold/encode/
    warm ms resident 304.0/46.9/11.0, streamed 578.0/264.9/12.4.
  - Repeated `0ef1be6f0`'s native and WSL commands with
    `pixtral-device-4` and `pixtral-chart-2`. Both placements
    and all repeats agreed. New per-grid relative L2 synthetic
    .01526/.02045/.03999/.04837/.09969 and chart
    .04033/.03385/.07828/.06497/.09968. Three improvements in ten,
    both 55×55 cases worse overall. Their worst cell relative L2
    decreased to 1.5921 and 2.4049. No new parity claim.
    Windows venv `python.exe -m py_compile tools/mistral5/reference/vision_capture.py`
    passed. Repeated only the chart WSL command with
    `--out "$p/fork-swiglu.json"`, same optional decoder warning.
    Against the fork's actual BF16 activation words at four smaller
    grids, FP64 calculations casting only the product differed by
    0/1/16/14 words vs 6427/134772/705984/708372 for the extra cast
    (31 vs 1555555 of 5947392). The fork's available CUDA source
    had suggested the extra cast, but the observed path disagrees.
- **Built (2026-12-18, Codex)** — `964c6f113`, claim `bbe2c6a8f`.
  Experimental image inputs for text generation via `--vision`. Under
  `src/models/mistral5` changed `{load,execution}/trunk.{h,cpp}`,
  `frontend/frontend.{h,cpp}`, `program/{transactions.h,program.h,score.cpp,generation.cpp,chain.cpp,lanes.cpp,prefix.cpp,experts.cpp}`.
  Also `src/runtime/{engine/{engine,mistral5_instance},contract/option_table}.cpp`,
  `tests/{fixtures/option_matrix.golden.txt,test_launcher.cpp,models/mistral5/{tests.cmake,test_multimodal_real.cpp}}`
  and `docs/{cli,serving,launcher}.md`. Default off, streamed on
  auto. The encoder shares idle text scratch or borrows frames
  between rounds. A small cache can take a fixed extension instead.
  Reject an actual frame shortfall at startup. Hold one projected
  image per lane across chunks and re-encode after Replay. Keep
  break/end word embeddings, use the same projected successors for
  MTP. Key complete pages including draft successors by cumulative
  processed pixel content, exclude restores inside media or unkeyed
  partial pages, including shifted MTP taps.
  - Same machine and build commands as `0ef1be6f0` below. From
    `build-windows\tests\Release`, `infernix_{option_matrix,launcher,mistral5_frontend_images_real,mistral5_multimodal_real}_test.exe`
    individually, no arguments, passed with
    `INFERNIX_TEST_MISTRAL5_TEKKEN=E:\Infernix-Models\sources\NemoChonk-Nano-95B-A7B-Preview\tekken.json`,
    `INFERNIX_TEST_MISTRAL5_FULL=E:\Infernix\.local\nemochonk\out\mistral5-nano-full-20261218.infernix`.
    In-memory JavaScript copy arithmetic vs per-token indexing
    over 7 grids, 5 offsets and 17 widths matched 326655 positions
    across 45711 chunks. Real test placed 7×3 and 2×5 images
    at tokens 64 and 90. Same IDs with no pixels, original image
    and changed colors all had different logits. A→A restored
    161/162 tokens, no encode. Text→A and A→B restored zero.
    Three full 262144-way rows for both images, with and without
    reuse, and 16 greedy tokens matched across placements/chunks.
    A single resident plain call (512 chunk, 7178 frames, 7.27 GiB
    GPU, 46.12 GiB pinned) had 297.3 ms cold TTFT including 47.2 ms
    encode and 9.7 ms reused. Streamed K1 (13 chunk, 7916 frames,
    5.09 GiB GPU, 49.23 GiB pinned) had 577.7/261.0/12.7 ms.
    Configurations differ, no isolated speed attribution.
    The final shortfall guard and last-delimiter accounting change
    rebuilt cleanly after this test. No forced allocation shortfall,
    image preemption, public media HTTP or R1 language-quality pass
    yet. **The independent tower discrepancy below is still open.**
- **Built (2026-12-18, Codex)** — `0ef1be6f0` adds optional BF16
  boundary traces to `src/models/mistral5/execution/vision.{cpp,h}`,
  `tests/models/mistral5/test_vision_real.cpp` and reset controls
  to `tools/mistral5/reference/vision_capture.py`. Same hardware,
  tools, source and environments as `973e21a13` and `88ff7c327`
  below. Passed
  `build_native_target.bat infernix_option_matrix_test infernix_launcher_test infernix_mistral5_frontend_images_real_test infernix_mistral5_multimodal_real_test infernix_mistral5_vision_real_test infernix_mistral5_prefix_cache_real_test infernix_mistral5_chain_real_test infernix infernix-serve infernix_bench infernix-perplexity infernix-launcher`.
  Test-only C4244 on setting the mixed case's temperature as an
  integer, fixed with 0.0F and rechecked by
  `build_native_target.bat infernix_mistral5_multimodal_real_test`.
  Windows venv `python.exe -m py_compile tools/mistral5/reference/vision_capture.py`
  passed. Ran `infernix_mistral5_vision_real_test.exe` under
  `build-windows\tests\Release` with the full artifact and fresh
  `INFERNIX_TEST_MISTRAL5_VISION_TRACE` directories under the same
  base. `pixtral-device-3` used the previous synthetic inputs,
  `pixtral-chart-1` set `INFERNIX_TEST_MISTRAL5_CHART=1` for an RGB
  chart through native preprocessing. Both placements matched
  bit-for-bit on both sets of five grids. For each, repeated
  `88ff7c327`'s pinned WSL command with the corresponding `p` and
  `--out "$p/fork-layers.json"`. Both first probes failed the
  completeness/unchanged-output check. The compile decorator can
  bypass ordinary module hooks. Scoped forward wrappers passed
  both reruns, confirming every tap and bit equality of the
  observed and unmodified fork outputs. Same decoder warning.
  - Venv `python.exe -B -` read each report's `cells`, grouped by
    grid and mode. Synthetic final errors reproduced `973e21a13`.
    Chart relative L2 / worst cell L2 / minimum cosine, same order,
    .03744/.03744/.99937, .06269/.35553/.98737,
    .06947/.48720/.91316, .06722/.66438/.79759,
    .08866/3.47073/.39843. Repeat differences zero. **Not qualified.**
    On the eight smaller inputs, substituting native tensors after
    each measured boundary yielded zero unfold differences. Patch
    projection already differed (relative L2 .000006–.000069).
    With native operands the first attention result differed
    .000797–.001225, largest local block error .004492. Natural
    drift reached .085927 at block 29, 55×2 chart. Native unfold
    into the fork merger and adapter reduced final error to
    .000698–.003013. No intermediate capture at 55×55, no claim
    of isolated single-op attribution for whole blocks.
- **Built (2026-12-18, Codex)** — `973e21a13`,
  `include/infernix/ops/vision_patches.h`, `src/ops/{kernel/rmsnorm.cuh,vision_patches/pixtral.cu}`,
  `src/models/mistral5/execution/vision.cpp`, `tests/ops/test_pixtral_layout.cpp`.
  Use the fork's BF16 intermediate before RMSNorm gain throughout
  the tower. Existing 2048-wide kernel with a separate epilogue.
  RTX 5090, sm_120a, CUDA 13.4.92 MSVC Release. Built with
  `build_native_target.bat infernix_option_matrix_test infernix_launcher_test infernix_bench_support_test infernix_cli_options_test infernix_engine_options_test infernix_serve_options_test infernix_ops_attention_test infernix_mistral5_sparse_mqa_test infernix_mistral5_prefix_real_test infernix_mistral5_pair_real_test infernix_mistral5_chain_real_test infernix_mistral5_generation_real_test infernix_mistral5_prefix_cache_real_test infernix_mistral5_prefill_real_test infernix-serve infernix infernix_bench infernix-launcher infernix-perplexity infernix_mistral5_vision_real_test infernix_ops_elementwise_test`.
  `build-windows\tests\Release\infernix_ops_elementwise_test.exe pixtral_layout`
  passed the grids below and all BF16 outputs for the FP64 RMS
  oracle over 4/84/12100 rows at epsilon 1e−5. Omitting the first
  rounding in the control changed 1843/39055/5610608 words.
  Zero epsilon and a short gain rejected. Spatial swap detected.
  Repeated `cfc57b02c`'s full native vision command and `88ff7c327`'s
  fork comparison below with only `pixtral-device-1` changed to
  `pixtral-device-2`. Each command passed. Same peak bytes, both
  placements bitwise equal, fork repeats exact, same optional decoder
  warning. **Still fails to demonstrate parity**. New relative L2 /
  worst cell relative L2 / minimum cosine in the same order
  .01448/.01448/.99990, .02887/.06052/.99852,
  .03214/.15305/.98917, .04710/.41999/.95872,
  .08881/2.17410/.72693. Overall L2 worse on 7×3 and 2×55,
  worst cell worse on 2×55 and 55×55. Maximum absolute errors
  .00537/.03906/.05859/.11914/.41211. Keep the reference cast,
  isolate the remaining numerical drift. No latency comparison.
- **Built (2026-12-18, Codex)** — `88ff7c327`,
  `tools/mistral5/reference/vision_capture.py` loads the 276 original
  BF16 tensors into the pinned fork's own Pixtral modules and calls
  its image processing entry point with Nano's projector settings.
  RTX 5090, WSL Python 3.11 R1 venv, fork `16916ca8d880553d3fa46e40715654c1b6d2f2c3`.
  Windows `E:\Infernix\.local\venv311-cuda\Scripts\python.exe -m py_compile tools/mistral5/reference/vision_capture.py`
  passed. Compared the native `cfc57b02c` traces below via
  ```bash
  source "$HOME/nemochonk/venv/bin/activate"
  cd /mnt/e/Infernix/.local/wt-mistral5-design
  p=/mnt/e/Infernix/.local/nemochonk/codex-score-1218/pixtral-device-1
  python -B tools/mistral5/reference/vision_capture.py --source /mnt/e/Infernix-Models/sources/NemoChonk-Nano-95B-A7B-Preview --trace "$p" --out "$p/fork.json"
  ```
  Execution passed, **parity unresolved**. Fork repeats had zero
  different BF16 words on all five grids. Native relative L2 /
  worst cell relative L2 / minimum cosine against fork, in grid order
  1×1 .01853/.01853/.99983, 7×3 .02465/.09666/.99730,
  2×55 .03133/.14629/.99014, 55×2 .11365/.76180/.65038,
  55×55 .11223/1.14038/.47765. The last grid had 8,990,565
  differing words, max absolute .621094. Fork used native RMSNorm
  and warned of unavailable optional torchcodec (raw planes supplied).
  No mutation in this run. Synthetic pixels only, no language logits
  or image-conditioned task quality measured.

- **Built (2026-12-18, Codex)** — `cfc57b02c`, claim `bbe2c6a8f`.
  `src/models/mistral5/{sources.cmake,load/vision.{h,cpp},execution/vision.{h,cpp}}`
  and `tests/models/mistral5/{tests.cmake,test_vision_real.cpp}`.
  Validated all 276 logical parameters on 186 BF16 parents. Thirty
  layers with two alternating staging slots for the pinned route,
  separate ready and reuse events. Used the fork's
  `pixtral.py` and `mistral_large5/nvidia/model.py` (projector
  epsilon from the text config and GELU-tanh). Checked the full
  directory via Python 3.11.15 `tools.artifact.reader.Artifact`
  on the §5.1 path, including 2048×588 patch, 6144×2048 QKV,
  12288×2048 gate/up and 2048×8192 merger. The released checkpoint
  index listed 276 vision tensors.
  - Windows, RTX 5090 sm_120a, MSVC Release, CUDA 13.4.92. Compiled
    in the §9.10 layout build. After the WSL captures the Windows
    full-model checks were deferred at the predeclared 62 GiB RAM
    check. `Get-CimInstance Win32_OperatingSystem` was denied by
    the sandbox and then returned 65408784 KiB free on the host.
    The next separate window started with 82901424 KiB, preserving
    the Engine's pin and reserve checks and a 59000000 KiB
    full-model preflight. The protocol's 16 GiB minimum always
    applies as well.
    ```powershell
    build_native_target.bat infernix_mistral5_vision_real_test infernix_mistral5_prefix_cache_real_test infernix_mistral5_generation_real_test
    $env:INFERNIX_TEST_MISTRAL5_FULL='E:\Infernix\.local\nemochonk\out\mistral5-nano-full-20261218.infernix'
    $env:INFERNIX_TEST_MISTRAL5_VISION_TRACE='E:\Infernix\.local\nemochonk\codex-score-1218\pixtral-device-1'
    foreach($t in 'vision','prefix_cache','generation'){
        & ".\build-windows\tests\Release\infernix_mistral5_$($t)_real_test.exe"
    }
    ```
    All passed. Scoped diff and staged checks passed. 3339231232
    weight bytes, host-staged/resident scratch 812956416/594836224
    bytes at maximum. Changed placement on identical normalized
    CHW pixels. Exact final feature agreement at grids 1×1, 7×3,
    2×55, 55×2, 55×55 (3072, 64512, 337920, 337920, 9292800 words).
    Finite, nonempty, guards and scratch lifetime passed. No compiled
    mutant. Isolated tower, pending comparison to R1, prompt binding,
    pressure, cancellation, full image requests and performance.

- **Built (2026-12-18, Codex)** — `0dc0ceef5`, claim `bbe2c6a8f`.
  `include/infernix/ops/vision_patches.h`,
  `src/ops/vision_patches/{pixtral.cu,sources.cmake}` and
  `tests/ops/{test_pixtral_layout.cpp,tests.cmake}`. GPU pack
  normalized planar pixels into 14×14 BF16 patches with K=640,
  including 52 zero pads per row and local positions. Unfold
  2×2 groups in channel-major order. No internal workspace.
  - Windows RTX 5090, MSVC Release CUDA 13.4.92. First build
    mistakenly named the CTest case `infernix_pixtral_layout_test`
    as a Ninja target, failed before compilation. Corrected from
    `build-windows/tests/CTestTestfile.cmake`.
    ```powershell
    build_native_target.bat infernix_ops_elementwise_test infernix_mistral5_prefix_cache_real_test infernix_mistral5_pair_real_test infernix_mistral5_generation_real_test
    .\build-windows\tests\Release\infernix_ops_elementwise_test.exe pixtral_layout
    ```
    Passed at 1×1, 2×7, 55×1, 1×55 and 55×55 cells. Two graph
    replays each. Checked every word against scalar pixel and
    channel indexing, midpoint ties, subnormal edge, negative
    zero, arbitrary BF16 bits, guards and the position table.
    Swapped two spatial neighbors and saw the exact output change.
    Refused cropped and malformed shapes. No speed claim or tower
    qualification from these layout tests.

- **Built (2026-12-18, Codex)** — WS7 vision Ops, claim `3b5156a41`, implementation `a75f84427`.
  - **D128 attention.** Use `softmax_attention` for one image, `packed_softmax_attention`
    with equal segment lengths or a device prefix sum for several. Segments count raw patches.
    All three accept contiguous or packed QKV views with 16-byte aligned bases and token strides.
    D128 uses the existing tiled BF16 kernel with eight QK steps and sixteen PV tiles.
    The descriptor path uses 64 × 64 tiles, 128 threads and 48 KiB dynamic shared memory per CTA.
    Uniform calls use the existing 16, 32 or 64 tile policy. Files are
    [softmax_attention.h](../../include/infernix/ops/softmax_attention.h),
    [kernel.cuh](../../src/ops/softmax_attention/dense/packed/kernel.cuh),
    [launch.cu](../../src/ops/softmax_attention/dense/packed/launch.cu),
    [packed_softmax_attention.cpp](../../src/ops/softmax_attention/dense/packed/packed_softmax_attention.cpp)
    and [plain_and_packed.cpp](../../tests/ops/softmax_attention/plain_and_packed.cpp).
  - **Vision RoPE.** Upload `prepare_vision_rope()` once as immutable FP32 `[2,64,110]` (55 KiB).
    Give `vision_rope` image-local I32 `[2,T]` coordinates in patch order, row then column.
    The fork's `pixtral.py:964-1019` concatenates the even then odd frequency slices.
    Within each 128-feature head, adjacent real/imaginary pairs 0–31 use row frequencies 0,2,…,62
    and pairs 32–63 use column frequencies 1,3,…,63. One CTA rotates Q and K in place per patch.
    V is untouched. Files are [vision_rope.h](../../include/infernix/ops/vision_rope.h),
    [vision_rope.cu](../../src/ops/vision_patches/vision_rope.cu),
    [sources.cmake](../../src/ops/vision_patches/sources.cmake),
    [test_vision_rope.cpp](../../tests/ops/test_vision_rope.cpp) and [tests.cmake](../../tests/ops/tests.cmake).
  - **CPU checks.** On the shared Windows machine, an inline Python 3.11 probe
    (`& ../../.local/venv311-cuda/Scripts/python.exe -`) verified the checkpoint geometry,
    the rounded attention scale and the uniform tile choices. All 7,040 pair locations on
    `(r, (37r+13) mod 110)` matched the concatenated frequency formula. Swapping axes changed
    7,040, leaving frequencies unsliced changed 6,758 and alternating axes changed 6,790.
    These were CPU formula mutations. No production CUDA source was mutated.
  - **Reproduce under the shared GPU and build protocol.** From the worktree root, use the native
    Windows CUDA 13.4 environment and Python 3.11.

    ```powershell
    $env:VIRTUAL_ENV = (Resolve-Path ../../.local/venv311-cuda).Path
    $env:Path = "$env:VIRTUAL_ENV\Scripts;$env:Path"
    .\build_native_target.bat infernix_ops_attention_test
    .\build-windows\tests\Release\infernix_ops_attention_test.exe vision_rope
    .\build-windows\tests\Release\infernix_ops_attention_test.exe softmax_attention --non-causal-only
    $base = 'build-windows/src/ops/CMakeFiles/infernix_ops.dir/Release'
    $rope = "$base/vision_patches/vision_rope.cu.obj"
    $attn = "$base/softmax_attention/dense/packed/launch.cu.obj"
    $dump = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\cuobjdump.exe'
    & "$env:VIRTUAL_ENV\Scripts\python.exe" tools/cuda_stack/check_pdl_wait.py check $rope $attn --cuobjdump $dump
    & $dump --dump-resource-usage $rope
    & $dump --dump-resource-usage $attn
    ```
  - **Results on the shared RTX 5090, MSVC Release, CUDA 13.4, sm_120a.** Both builds passed.
    At 10:05 the RoPE test passed against FP64 at T = 1, 224 and 12,100, including all 110 × 110
    coordinates, graph replay with axes swapped, packed V preservation, guards and pitch rejection.
    The initial attention test failed three of eight D128 cases. At segment lengths 16 and 24
    it returned −1.01562 and −1.02344 at the reported indices (FP64 −1.02022 and −1.01892).
    The 512-token flat case gave 1.5078125 instead of 1.5.
    A second inline `& ../../.local/venv311-cuda/Scripts/python.exe -` probe reproduced this at
    score `128 × 108²`. The numerator used a BF16 probability of 1.0078125 against the denominator's
    FP32 1.00402725. Adding the BF16 rounding remainder restored 1.5.
  - **Fix and cost.** D128 now accumulates a second BF16 probability fragment times the same V
    into FP32. This doubles PV MMA instructions for D128. At 10:08 the same attention command
    passed all eight D128 cases, D64, D72 and context attention. The existing relative L2 limit
    (0.0025) and absolute cap (0.001 + 0.0028 × peak reference magnitude) were unchanged.
    The D128 suite covers FP64 comparison, two poisoned-output repeats under copy traffic, all
    three tile sizes, ragged tails, segment isolation, a 24 × 24 grid and invalid scale and pitch.
    Both PDL checks passed (one waiting kernel, zero early loads). RoPE used 32 registers.
    D128 tiles 16/32/64 went from 158/176/188 to 162/180/192 registers per thread.
    All reported zero stack and local bytes.
  - **Source checks passed.** `clang-format --dry-run -Werror include/infernix/ops/vision_rope.h src/ops/vision_patches/vision_rope.cu tests/ops/test_vision_rope.cpp`,
    `git diff --check` and `git diff --cached --check` on the selected paths, plus an inline PowerShell
    link and table scan of this document. **Open** work includes model and frontend wiring,
    a tower golden against R1, lossless qualification, Linux checks and timing. The FP32 table
    comes from host double-precision trigonometry. Bit parity with PyTorch's FP32 table is unverified.

- **Attention.** Packed dense attention (`softmax_attention/dense/packed/kernel.cuh`, templated on D) gets
  `PackedAttentionDim<128>`, its dispatch and its contract: Br = Bc = 64, 128 threads, 2 CTAs/SM. PV is 16 n-tiles,
  so the spill check matters.
- **RoPE.** A table-driven interleaved-pair kernel (the `dflash_rope_table.h` pattern): rows on even frequencies,
  columns on odd, θ 10,000. Neither the Qwen nor the Inkling layout matches.
- **The rest composes existing Ops.** RMSNorm; BF16 `linear` with `silu_mul` for SwiGLU; `gelu(Tanh)`; the 2×2 merger
  in the frontend's patch order (channel-major 8,192).
- **Patch embedding.** K = 588, padded to 640. The frontend builds patches at 14 × 14.
- **Offload.** The encode window is lent by the expert cache, as on Flash-Next.
- **Qualification.** A vision golden against R1's tower outputs, plus the attention and RoPE op oracles.

### 9.11 Lossless and reproducible counterparts (every Op)

- **Built (2026-12-18, Codex)** — `a47967811`, claim `b27757758`.
  `include/infernix/ops/clamped_relu2.h`, `src/ops/lossless/lossless_ops.cu`,
  `tests/ops/{lossless_ops_oracle.py,test_lossless_ops.cu}`. Shared
  and dense ReLU² with correctly rounded binary32 tanh and square,
  followed by BF16. Separate routed cast in §9.8.
  - Windows Python 3.11.15 `-m py_compile tests/ops/lossless_ops_oracle.py`
    passed twice, before and after adding §9.7. `python.exe -B -`
    importing the oracle, testing ±0, least subnormal and both
    extremes, then trying both a BF16 clamp cast and omitting tanh
    from 0x3f80 upwards. Both mutants give 0x3f80 instead of
    0x3f7f on the first word. Endpoint checks passed.
  - Windows 5090, CUDA 13.4.92, MSVC Release. Built and ran the
    commands in §9.8, then the following in a fresh window.
    ```powershell
    build_native_target.bat infernix_launcher_test
    $t='.\build-windows\tests\Release'
    & "$t\infernix_launcher_test.exe"
    # §9.9 PDL audit and mxfp8_activation, §9.8 offloaded_moe_mxfp4 and lossless_linear
    E:\Infernix\.local\venv311-cuda\Scripts\python.exe -B tests/ops/lossless_ops_oracle.py "$t\infernix_ops_lossless_test.exe" lossless_ops build-windows/tests/oracle-cache
    & "$t\infernix_mistral5_gdp_real_test.exe"
    & "$t\infernix_mistral5_ffn_real_test.exe"
    & "$t\infernix_mistral5_latent_test.exe"
    ```
    All passed. Launcher now tests legal MTP and lossless saved
    settings separately. Lossless 85 cases passed, including 65,536
    and 12,288 activation words against the rational and decimal
    oracle. Includes all finite BF16 values. See §9.7 for routing.
    No throughput claim.

- **Built (2026-12-18, Codex)** — `24d606f01`, same files and GPU
  commands as §9.5. Lossless FP8 selection rounds a complete dot
  once to FP32 (every partial fits binary64), then each rectified
  weighted product, the exact four-head sum and the scaled score.
  Pack a per-column bitmap into the paged attention Op with ratio 1.
  Lossless projection, LayerNorm, strictly BF16 K and V and exact
  selected attention are composed in the native mixer.
  - Windows Python 3.11.15 `python.exe -B -`, Fraction, binary32
    pack and unpack. Four cutoff probes passed. The ordinary lane
    sum loses 2^-18 between ±448², and serial addition loses 1
    between ±2^80 even in binary64. Exact selection includes those
    two final keys. Dot RN(64 + 2^-18) = 64 and head product
    RN((1 + 2^-12)²) = 1 + 2^-11 tie, excluding both final keys.
    Decimal exp(-8), 65 digits, within half an FP32 ULP of
    0x1.5fc21p-12. Compared exact ratios to BF16 midpoints.
  - GPU passed the four probes, including the ordinary path losing
    the first two, plus ordered IDs, masks and guards through 1M keys
    (2,228,224 scratch bytes), signed zeros, 2,047–2,049 keys and
    changed graph positions. All four lossless mixer cases passed
    graph replay, both query signs, packed/separate weights, 1 and
    9 columns × 2 rows and the first sparse decision from two
    successive singletons. Peak/plan at 18 columns 38384128/51590912
    bytes. Still internal. No codec-cache or long full-model
    lossless qualification.

- **Built (2026-12-18, Codex)** — `a47967811`, claim `b27757758`.
  `src/models/mistral5/execution/{gdp,ffn}.{h,cpp}`,
  `tests/models/mistral5/{test_gdp_real.cpp,test_ffn_real.cpp}`.
  Lossless linears, convolution, GDP gates and recurrence,
  gate-first normalization, shared and dense feed-forward layers.
  §9.11 commands with the §2 full artifact.
  - Real GDP vs FP64, state/output relative L2 Q8
    9.71e-8/0.001690, ordinary BF16 9.84e-8/0.001661, lossless
    8.65e-8/0.001661. Reversing taps failed as intended
    (1.523–1.525). Source state survived fan-out and the
    out-of-place run. Two-row split decode matched sequence
    outputs, history and final state. Ordinary replay prefixes
    0–4 passed. Peak/planned 307200/454656/2505216 bytes for
    Q8/BF16/lossless respectively. Lossless replay not offered.
  - FFN relative L2 at block 0 ordinary BF16/served/lossless
    0.001681/0.001621/0.001681, block 3
    0.001657/0.001652/0.001657, draft 0.001662.
    Both exact split-column cases passed. Workspace 73728→1918976
    and 24576→945920 bytes from ordinary to lossless. Both
    ordinary activation fixtures had zero wrong words and caught
    448 early-cast differences. The FP64 projection checks cover
    composition, exact Op evidence is separate.

- **Built (2026-12-18, Codex)** — `583d94939`, claim
  `8d8157cec`. Added experimental `--lossless` text scoring and
  plain generation with stored weights, BF16 K and V and FP32
  logits. Omitted weight choice now resolves in the Engine. This
  allows refusing an explicit conflicting choice. No claim of
  full model parity or complete qualification.
  - Files `src/models/mistral5/{execution/{latent,block,trunk}.{h,cpp},load/{latent.cpp,trunk.h,trunk.cpp},program/{state.h,state.cpp,score.cpp,chain.cpp}}`,
    Program cache files in §9.8, `tests/models/mistral5/{test_engine_real.cpp,test_latent.cpp}`,
    §14.4 capture files, `include/infernix/types.h`,
    `src/runtime/{engine/{engine,mistral5_instance}.cpp,contract/option_table.cpp}`,
    `apps/{cli/options.{cpp,h},perplexity/main.cpp}`,
    `src/serve/serve_options.{cpp,h}`, `tests/test_{cli_options,serve_options,launcher}.cpp`,
    `docs/{cli,perplexity,serving,maintainer/lossless-route}.md`.
  - Build and supporting checks in §9.8 and §9.11. Windows RTX 5090,
    MSVC Release CUDA 13.4.92. Launcher retest passed after splitting
    incompatible inputs. `git diff --check`, staged whitespace and
    three added doc anchors passed. GPU under shared locks,
    `$env:INFERNIX_TEST_MISTRAL5_FULL` as in §2,
    `.\build-windows\tests\Release\infernix_mistral5_engine_real_test.exe`
    passed on all 40 blocks. Full vocabulary four positions.
    - Default chunks 2 and 5 matched, logprob max abs vs FP64 from
      the returned logits 5.22e-7, served 8.01e-7, stored A16
      8.63e-7, FP8 KV 5.73e-7 including a separate page boundary
      exercise. Lossless chunks 5 and 2 matched each other and
      1,048,576 forced generation logits, logprob error 5.95e-7.
      Plan and actual capacities agreed. Lossless weights
      8,385,802,240 bytes and 1,183,744 KV payload at 128-token
      capacity. Workspace 191,913,216 (T5) and 148,481,536
      (T2), versus stored A16 116,207,872 at T5. Generation
      6,935 frames. Pinned bank and embedding still 46.12 GiB.
    - Rejected FP8 KV, default and served overrides, MTP and the
      common hidden-state request on lossless. Automatic and explicit
      exact accepted. Capture pair results and adverse findings in
      §14.4. No lossless drafts, noise twin, vision, saved expert
      state, long-context qualification or standard quality run.

- **Built (2026-12-18, Codex)** — `37e8db185`, claim `99d779b4b`.
  `include/infernix/ops/layer_norm.h`, `src/ops/lossless/lossless_ops.cu`,
  `tests/ops/{test_lossless_ops.cu,lossless_ops_oracle.py}`. Exact affine indexer LayerNorm with
  bias for 3,072-wide queries and 128-wide keys, including pitch 132.
  BF16 inputs. Round the exact mean once to FP32. Round the centered
  difference and its square individually to FP32, then the exact mean
  of those squares once to FP32. Add FP32 1e-6 and take the correctly
  rounded reciprocal square root. Separate FP32 rounds at normalization,
  gain and bias. One BF16 output cast. Require identical output bits
  against the rational and correctly rounded rsqrt oracle. This is a
  component contract pending the complete lossless model route.
  - Windows CPU, Python 3.11.15. `python.exe -m py_compile tests/ops/lossless_ops_oracle.py`
    and `python.exe -B -` importing `lossless_ops_oracle` from `tests/ops`
    and iterating `index_norm_cases()`. The initial constant-row check
    incorrectly expected both negative-zero biases to stay negative.
    At indices 541 and 2,028 the positive-zero product adds to -0
    giving +0. Track signed zeros explicitly in the oracle and check
    both signs with a deterministic gain and bias pair. Passed lengths
    and constant-row checks (128, 1,152 and 9,216 outputs). A rational
    search over gains from 0x3f81 found an affine FMA mutation on
    alternating ±1 (0xb501 vs 0xb500). On 127 × −4096 and one −4128
    the uncentered FP32 second moment minus squared mean gave 8
    instead of 127/16. Both differences reproduced in CPU checks.
  - Windows RTX 5090, CUDA 13.4.92, MSVC Release. Build as in §16.9.
    `E:\Infernix\.local\venv311-cuda\Scripts\python.exe -B tests/ops/lossless_ops_oracle.py build-windows/tests/Release/infernix_ops_lossless_test.exe lossless_ops build-windows/tests/oracle-cache`.
    All 82 cases passed. Exact index norm matched 10,496/10,496
    words including poisoned padding. See §9.4 for the residuals.
  - Scoped and staged whitespace, design links, anchors and table widths
    passed. No performance measurement or public lossless integration.

- **Reproducible.** Column-invariant schedules: the fixed sparse-MQA split count, MXFP8 FP32 chains in K order, the Q8
  SIMT pair, the exact A16 expert routes, GDP on the 16-token call grid. No value atomics; deterministic top-k.
- **Lossless.** New exact kernels:
  - lossless GDP (§9.1; **built** 2026-12-18 with its gates and the gate-first norm);
  - per-token indexer scoring with an exact select (extending `lossless_flash.cu`'s QSA select);
  - attention over the selected set (`lossless_attention.cu`);
  - the wide residual (exact sums);
  - LayerNorm with bias;
  - clamped ReLU²: correctly rounded binary32 tanh, as the lossless route's other transcendentals;
  - MXFP4 and MXFP8 formats in `lossless_linear`.

  Each has an exact oracle. Bits are fixed from the first commit that ships them.

### 9.12 MTP block

- **Claimed (2026-12-19, Codex)** — Nano proposal head and Tekken
  ranking, including the direct winner-only scoring route. Match
  every ranking ID to an independent scan of the logit row including
  BF16 ties. Keep ranking data disjoint from evaluation prompts.
  Check the artifact's rank map and packed Q4 head, use mapped
  IDs for MTP and retain full-vocabulary target selection. Test
  shortlist omissions, ties, confidence cuts and invalid maps.
  Evaluate paired acceptance, TTFT and throughput with the same
  target, state and requests as full-head drafting. No automatic
  selection before measurements.

- **Built (2026-12-19, Codex)** — `5dd020eac` in
  `src/runtime/engine/engine.cpp` and
  `src/models/mistral5/program/score.cpp`, test in `f67f30f8f`
  (`tests/models/mistral5/test_logits_real.cpp`). Winner-only
  scoring retains nonfinite checks, computes argmax directly in
  the existing top-ID tile, skips normalization and transfers only
  the selected IDs. Same §14.1 build and `infernix_mistral5_logits_real_test`
  command on M1, 5090 Windows CUDA 13.4 Release passed. All 17
  positions across the 16-row tile boundary matched the lowest
  maximizing ID in the 262144 scores for each of ordinary FP32,
  ordinary BF16, lossless BF16 and design BF16. No extra result
  buffers. No injected mutation, full ranking or timing claim.
  `git diff --cached --check`, links and table widths passed.

- **Built (2026-12-19, Codex)** — `779c2d488` (claim
  `30d5715bb`). `tools/freq_corpus/{tekken_counts.py,README.md}`,
  `tests/convert/test_tekken_counts.py`. Windows i9-13900K,
  Python 3.11.15 CPU. `-B -m py_compile tools/freq_corpus/tekken_counts.py
  tests/convert/test_tekken_counts.py` and `-B -m pytest -q -p
  no:cacheprovider tests/convert/test_tekken_counts.py --tb=short`
  passed. Duplicate held-out prompt and negative ID mutations
  rejected, preserving previous counts. Links and
  `git diff --cached --check` passed.
  - Reused the **text only** from
    `E:\Infernix\.local\inkling2\corpus\prepared_full`.
    Python json/hashlib over train then heldout, grouped by SHA256
    of first user text (first eight bytes LE mod 10 zero held out).
    Excluded 23 exact first-prompt matches with the 493 unique
    IQS chat/tool user strings and drafting benchmark prompts,
    dropped 180 duplicate IDs. Local output `tekken-rank-1`.
    No semantic or near-duplicate filter. `python -B -m
    tools.freq_corpus.tekken_counts --corpus tekken-rank-1
    --out tekken-rank-1 --tokenizer <checkpoint>/tekken.json`
    (mistral-common 2.0.0rc1) passed. Train 85687 conversations,
    43687757 assistant tokens, 189088 distinct. Held out 9533,
    4842021 tokens, 116233 distinct. `python -B -m
    tools.freq_corpus.bind_ranking --manifest
    tekken-rank-1/ranking.train.manifest.json --tokenizer
    <checkpoint>/tekken.json` passed, fingerprint
    `e77ef0a2f97c2297`.
  - Python NumPy counts and `tools.convert.proposal.select_shortlist`
    checked six-row totals, train vocabulary binding, lengths,
    uniqueness, forced specials. Held-out text coverage using
    only train counts at 32768/65536/131072/196608 rows
    92.0946/96.9043/99.4201/99.9205%. At 131072, English 99.7432%,
    Chinese 99.8686%, other chat 97.3000%, code 99.9441%, math
    99.9686%. This is the observed text trial. Model-winner
    frequencies, proposal acceptance and speed remain separate.

- **Claimed (2026-12-19, Codex)** — Basalt §16.9 motivates a
  proposal-screen width trial. Keep all 131072 ranked Q4 and
  2-bit rows resident for equal memory. Time 32768/65536/all
  valid rows, rank order unchanged, full target verification,
  and check generated IDs and acceptance with K1 and K3. A
  prefix can omit forced specials. This isolates screen work
  and omits Basalt's context rows. Use the converter for a
  physical size change only if acceptance and timing warrant it.
  Done on 2026-12-20 with 65,536 rows: 1.6 % slower (§16.11).

- **Built (2026-12-19, Codex)** — `416d985de` (claim
  `30d5715bb`). Indexed Q4 MTP with the full verifier.
  `src/models/mistral5/{execution/mtp.h,load/{mtp,trunk}.{cpp,h},program/{chain,score}.cpp}`,
  `src/runtime/engine/mistral5_instance.cpp`,
  `tests/{models/mistral5/{test_chain_real.cpp,tests.cmake},ops/linear/test_projection_fp32.cpp}`,
  `tools/bench/mistral5_drafting.py`, `docs/{cli,serving}.md`.
  Require distinct in-range IDs. Map the winner before feeding
  the next step, including after a shortlist probability cut.
  Reuse the target logit tile. Targets retain all 262144 entries.
  - Windows RTX 5090, CUDA 13.4.92 MSVC Release. `build_native_target.bat
    infernix-serve infernix-certify infernix_bench infernix_mistral5_chain_real_test
    infernix_ops_sampling_test infernix_option_matrix_test infernix_ops_linear_test`
    passed. `infernix_option_matrix_test` golden matched.
    `infernix_ops_linear_test projection_fp32` passed. Q4
    [131072,3072] T=1/3/8/9/16/17, FP64 from stored codes and
    FP16 scales at stride 977 plus last, worst 5.464e-5 of bound,
    first column bit invariant. T=1/8/16 146.624/472.594/914.626 µs.
    `infernix_ops_sampling_test argmax` passed including both
    vocabulary sizes. `INFERNIX_TEST_MISTRAL5_INDEXED=nano-indexed-1.infernix
    infernix_mistral5_chain_real_test --indexed` passed plan cost,
    single and eight lanes, cancellation and reuse. K3 cuts 0/.5/1
    offered 254/123/0, accepted 60/51/0, ordinary 4/41/154, .5
    eager and graphs equal. IDs and stops matched plain. Rejected
    −.1, 1.01 and NaN. Double penalty would choose 1436 instead
    of observed 2. Map corruption covered at conversion (§6.2),
    no new corrupt-file trial.
  - Windows Python 3.11.15 `-B -m py_compile tools/bench/mistral5_drafting.py`
    and `-B -m tools.bench.mistral5_drafting --artifact nano-indexed-1.infernix
    --serve infernix-serve.exe --out indexed-serve-1 --max-depth 3
    --compare-heads --weights served --sample` passed. As in the
    served sweep, C1 INT8 graphs, 1024 context, 512 chunk, no prefix,
    fresh calibrated servers, alternating arm order, eight prompts
    twice, 960 decode intervals per pass. All IDs and stops paired
    to plain and across heads. Python sums over JSON as above.
    Added 214433792 device bytes and dropped 7055 to 6991 frames
    for K1. K0 repeats plain twice. Pairs below are **full/indexed**.
  - K0/1/2/3 ready 13.46/14.14, 13.70/13.51, 13.56/13.59,
    13.74/13.86 s. Ready plus wall 35.52/36.25, 34.31/33.61,
    34.77/34.01, 36.40/34.90 s. First TTFT 572.67/566.07,
    585.03/585.84, 574.72/586.59, 580.52/577.99 ms. Mean TTFT
    441.98/441.78, 453.32/457.52, 439.98/452.43, 438.29/440.56 ms.
    Pooled prefill 330.25/330.37, 321.99/319.05, 331.81/322.77,
    333.11/331.40 tok/s. Pooled decode 128.28/128.55,
    **144.17/150.94**, 136.74/146.93, 123.19/137.75 tok/s.
    First pass 125.86/126.21, 138.62/144.40, 130.46/138.72,
    116.85/129.77. Repeat 130.79/130.98, 150.19/158.10,
    143.66/156.16, 130.25/146.79. K1/2/3 per pass accepted
    full 376/565, 475/933, 504/1298 and indexed 377/564,
    473/938, 503/1302.
  - Indexed faster of 16 (worst change) K0/1/2/3. TTFT
    9 (+1.23%), 1 (+1.97%), 0 (+4.98%), 5 (+1.55%).
    Prefill 10 (−1.20%), 2 (−1.93%), 0 (−4.85%), 5 (−1.70%).
    Decode 10 (−1.56%), 16 (+2.00%), 16 (+2.59%), 16 (+6.23%).
    Wall 6 (+1.91%), 16 (−0.50%), 14 (+0.32%), 16 (−4.37%).
    Against its plain run, indexed K1 won decode and wall 15/16
    (worst −1.77%, +3.28%), TTFT and prefill 2/16 (+9.87%,
    −9.04%). Choose indexed K1 for this profile. The plain TTFT
    also rose vs the earlier run, so use only paired comparisons.
    No automatic dispatch in this commit, no other KV, profile,
    long context, screen, alternate ranking or model-quality claim.

- **Built (2026-12-19, Codex)** — `4a860a415` in
  `src/runtime/engine/{engine.cpp,mistral5_instance.{cpp,h}}`,
  `tests/models/mistral5/test_chain_real.cpp` and
  `docs/{cli,serving}.md`. Use the 131072-row indexed head
  when present on the measured C1 served A16 INT8 FP32 K1 Q2
  profile without a confidence cut. An explicit full-head
  request wins. An implicit shortlist cannot change the
  denominator of a requested cut.
  - §9.0 `1aba53dfa` build, Windows RTX 5090 CUDA 13.4 MSVC.
    `infernix_option_matrix_test` matched golden.
    `INFERNIX_TEST_MISTRAL5_INDEXED=nano-indexed-1.infernix
    infernix_mistral5_chain_real_test --indexed` passed. Actual
    automatic start reported indexed Q4, 1.123 GiB of draft
    weights and one draft. Plan and graph allowance matched.
    Plain and graph automatic IDs equal across greedy and sampled
    cases with nonzero acceptance. Switching to full or adding a
    cut removed the extra weight allocation. Mutations to fixed
    depth under auto backend and invalid thresholds rejected.
    Explicit K3 cutoff totals matched `416d985de` above, including
    eager vs graph. Eight-lane K2 cancellation and reuse passed.
    BF16 automatic head and other ranking sizes not exercised
    here. No benchmark extrapolation from the explicit arms.
    Links, tables and `git diff --cached --check` passed.

- **Built (2026-12-18, Codex)** — `9b3c22b21` and `540ec8e92`.
  `include/infernix/ops/{resident_moe,wide_residual}.h`,
  `src/ops/{resident_moe/resident_moe,wide_residual/wide_residual}.cu`,
  `src/models/mistral5/{load,execution}/mtp.{h,cpp}`,
  `tests/models/mistral5/test_sparse_real.cpp`. Fused normalization and
  concatenation of next embedding and prior hidden. The history path projects
  K/V rows and the index key alone. Draft computation adds full sparse
  attention, both latent and shared branches, and final normalization.
  - §5.1 sparse test. The Q2 checkpoint's ten selected experts including
    0 and 511 passed exact intermediate table checks and independent
    FP64 down dots (relative L2 0.001820). Synthetic full-shape Q4 and BF16
    banks with ten initialized experts matched exact results. Real stem on
    five pairs, relative L2 0.001378. Every prefix followed by singletons,
    a 2+2+1 split and four history rows followed by a proposal matched full
    draft cache bytes. The final attention and proposal features matched.
    History scratch 122,880 B.
  - Mutating the last successor embedding changed the cache and rewriting
    its pair matched clean replay. No acceptance trial, proposal sampling,
    prefix restore, vision, or timing. Q4 and BF16 used synthetic GPU checks.
    No full Q4 or BF16 trial artifact was loaded.

- **Built (2026-12-18, Codex)** — `ff4a1df81`, `tools/convert/{__main__,mistral5,verify_mistral5}.py`
  and `tests/convert/test_mistral5_convert.py`. Initial builds and component
  rebuilds record the MTP recipe revision and per-method revision. The verifier
  emits `mtp_trial` with the declared forms, encoding record, SHA-256 over
  the named source tensors (including unused scales) and per-format digests of
  the bound payload planes in logical name order. File offsets and gaps are excluded.
  Artifacts without the revision record report a null encoding.
  - Same CPU environment as §6.2's record check. `$env:CUDA_VISIBLE_DEVICES='-1';$env:OMP_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1';E:\Infernix\.local\venv311-cuda\Scripts\python.exe -B -m pytest -p no:cacheprovider -q tests/convert/test_mistral5_convert.py -k "component_rebuild_changes or the_mtp_converts or bf16_mtp or refuses_swapped_mtp or changed_mtp_router"`
    passed 5, deselected 48. Rebuilding Q8/Q2 to Q4/Q4 matched direct Q4/Q4,
    with unchanged input identity, and the wrong router and swapped experts failed.
    `$env:CUDA_VISIBLE_DEVICES='-1';$env:OMP_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1';E:\Infernix\.local\venv311-cuda\Scripts\python.exe -B -m pytest -p no:cacheprovider -q tests/convert/test_mistral5_convert.py -k "every_offered_mtp_form or bf16_mtp"`
    passed 5, deselected 48. Changing only an unused source scale changed
    the source digest alone. Changing a retained BF16 word changed the BF16
    digest on rebuild and preserved the FP32 digest. Scoped `git diff --check`,
    `git diff --cached --check` and PowerShell link, anchor and table checks passed.
  - No full-checkpoint trial, acceptance statistics or release digest yet.

- **Reuse.** `mtp_program.cpp`'s chained draft steps and per-(lanes, steps) graphs, and `mtp-rows`. The MTP experts
  are VRAM-resident, as on Flash-Next, so the `DrafterExpertPool` is not needed.
- **History rows are K/V-only (adopted from §24.2 item 3; the dependency read on the fork's graph 2026-12-18).**
  - The MTP has one layer (`mtp.n_layers` 1). Its K/V and index keys at a position depend only on `input_layernorm`
    of the stem output `mtp_linear(cat(norm_e(embedding of the next token), norm_h(trunk hidden row)))` (`mtp.py:115`,
    `283-288`, and the decoder layer's `forward`).
  - A history row therefore stops after the stem, that norm and the K/V and index-key writes: no attention readout,
    experts or head. Proposals keep the full computation. Flash-Next's kv-only MTP cell (its MR3 flush) is the
    precedent.
  - Checks: draft-state writes and first draft logits for one call against ragged chunks and singletons, beside
    vision embeddings, after a prefix restore and at rejection and rewind; a case per accepted length; a
    snapshot/rerun oracle for GDP against the ReplaySSM fold. NInfer-all's bounded trail fallback is a comparison,
    not a replacement for the fold.
  - The draft frontier may trail the trunk by the pair a history row needs (§13's commit rule).
- **Weights for drafting: as small as drafting quality allows**, chosen by measurement (owner, 2026-12-17; the
  standing rule of 2026-12-13 says drafters run as low-bit as is fastest end to end).
  - **Precedents.**
    - Flash-Next and the 35B store MTP projections `q8_g32_fp16` and MTP experts `q4_g64_fp16`.
    - Flash-Next's FP8 and GGUF recipes store the experts `q2_g64_fp16`. Against Q4 experts that measured 201.4-203.1
      against 196.1-196.7 tok/s (MTP 4 + n-gram 7, 2026-10-16) and freed 0.63 GB for expert-cache frames.
    - The DFlash2 drafters store their MLPs as NVFP4 with 16-bit activations.
  - **Starting forms (owner, 2026-12-17): Q8 projections and Q2 experts** (§6.1): ≈ 0.99 GB in all, against 1.87 GB
    as published. The kernels are:
    - the existing Q8 decode GEMVs at these shapes (the stem `mtp_linear` is one [3072, 6144] GEMV);
    - for the Q2 experts, the kernels Flash-Next's MTP runs for its `q2_g64_fp16` experts, re-instantiated for the
      ungated clamped ReLU² and the 768/4096 latent shapes.

    The first drafting tests use these forms. M1 runs without a drafter.
  - **Activations.** Draft calls are decode-class with 16-bit activations.
  - **Output.** The target makes the final decision. Check equality or sampling distribution according to §12.
- **Claimed (2026-12-19, Codex)** — Native checkpoint
  MXFP4 MTP expert control for the §9.12 format trial. Bind
  a single resident expert bank in the existing RG16 record
  layout. Preserve both code and scale bytes and verify each
  against the source, including after rebuilding just MTP.
  Use A16 draft activations and check routed up and down
  outputs against independently decoded FP64 dots and the
  BF16-expanded control. Include reordered and repeated
  experts and both first and last IDs. Keep the Q2 default
  pending the acceptance and deployment comparisons.

- **Built (2026-12-19, Codex)** — `2a81f2bfa` (claim
  `b74705476`). `tools/convert/{__main__,mistral5,
  official_recipes,rebuild,verify_mistral5}.py` and
  `tests/convert/test_mistral5_convert.py`. Added
  `--mtp-forms experts=mxfp4_e2m1_g32_e8m0`. The original
  paired up/down codes occupy one `mtp/moe/experts` bank.
  Treat this as the complete set of numbered up and down
  parameters when checking a component rebuild. Kept
  parameters and Uses still undergo the full comparison.
  Stream verification record by record against the original
  MTP tensor bytes, including each record in the payload
  digest. A16Only inputs. Q2 remains the default.
  - Windows i9-13900K Python 3.11.15, CUDA hidden, OMP,
    MKL and OpenBLAS one thread, pytest plugin autoload off.
    `python -B -m py_compile` on these files and `python -B
    -m pytest -p no:cacheprovider -q tests/convert/test_mistral5_convert.py
    --tb=short` passed 55/55 in 5.37 s. Tiny direct and
    rebuilt BF16/MXFP4 records verified identically, round
    trip to Q8/Q2 restored source and payload digests.
    Added last-expert down mutations. Repeated syntax
    check and pytest with `-k mtp_packed_bank` passed
    1/1, 54 deselected. Both a changed code and changed
    scale in the source were detected. Full-size rebuild,
    GPU tests, acceptance and timings pending. Local links,
    tables and `git diff --cached --check` passed.

- **Claimed (2026-12-19, Codex)** — §9.12 stage 1 fixed
  frame acceptance harness. Cap the same physical trunk
  frame count on all variants and attest every verification
  round via the existing route trace. Count the reached
  denominators from committed columns and actual draft widths.
  Compare greedy and seeded K1–7 to the same K0 generations,
  including early termination and changes of depth at the
  output limit. Keep these trace runs separate from stage 2
  deployment timings.

- **Built (2026-12-19, Codex)** — `7865d2071`, claim
  `b74705476`. `include/infernix/ops/resident_moe.h`,
  `src/ops/resident_moe/resident_moe.cu`,
  `src/models/mistral5/{load,execution}/mtp.{cpp,h}`,
  `src/runtime/engine/mistral5_instance.cpp`,
  `tests/models/mistral5/test_sparse_real.cpp`.
  Bind a resident RG16 record bank or the alternative pair
  of row matrices. Check the shape, A16 Use, complete bank
  and unique representation. Read one code byte per thread
  per 272-byte unit, accumulate the paired rows in FP32
  and reduce in the BF16 control's order. Keep the BF16
  capped activation table. No expert repacking on load.
  - Windows RTX 5090 MSVC CUDA 13.4 Release, build at
    `63dbc9178` in §11. `INFERNIX_TEST_MISTRAL5_ARTIFACT=<full>
    infernix_mistral5_sparse_real_test` passed. 24 conversions,
    233570304 B, peak slot 16760832 B. Cancellation and
    redirecting the last scale source to BF16 were detected.
    First-token relative L2 exact weights .001649, served
    .001661, draft .001672. Real Q2 expert .001819.
    Q4 and BF16 controls passed, draft stem .001378 and
    122880 history bytes. History splits, next attention
    and replacement matched.
  - On synthetic 512-expert packed banks with ten selected
    IDs including 0 and 511, reordered across 1, 2, 7 and
    8 columns, decode E2M1 and UE8M0 on CPU and accumulate
    both projections in FP64. Rounded intermediate matched
    the table exactly. Worst entry relative L2 .001799
    (limit .0028), gross within .001 + .004 × peak.
    Packed and expanded BF16 outputs matched bitwise.
    Moving the record boundary by one unit was refused.
    Real MXFP4 MTP acceptance and throughput pending.
    Links, table widths and `git diff --cached --check`
    passed.

- **Built (2026-12-19, Codex)** — Full control at
  `2a81f2bfa`, `33f137de3`, `7865d2071`. Same converter,
  verifier and native paths as above. Windows i9-13900K
  Python 3.11.15 CUDA hidden, OMP/MKL six threads, OpenBLAS
  one. `python -B -m tools.convert --model <checkpoint>
  --recipe mistral5_nano --components text,mtp,vision
  --device cpu --proposal --ranking
  tekken-rank-1/ranking.train.counts.i64 --proposal-rows
  131072 --screen-heads --mtp-forms
  projections=bf16,experts=mxfp4_e2m1_g32_e8m0
  --rebuild-component mtp=nano-screens-2.infernix
  --out nano-mtp-ceiling-1.infernix` passed. 22 objects,
  one paired bank, 20 BF16 matrices or vectors and one
  FP32 object. Reported 102.8 s, 187 s including startup
  and the retained-object comparison.
  - `python -B -m tools.convert.verify_mistral5 --model
    <checkpoint> --artifact nano-mtp-ceiling-1.infernix
    --report nano-mtp-ceiling-1-verification.json` passed
    in 140.5 s. ID `fc81d6c6233f4cbcb1c2ef18b6d0b774`.
    All 512 MTP records checked, BF16 projection error
    zero. 28 trunk banks, 1346 direct tensors, 104 stored
    MXFP8 scales, 131072 proposal IDs, maximum screen
    relative row L2 .438652, no unused checkpoint tensors.
    Recipe 1, cast_direct 1 and import_mxfp4_bank 1.
    Source SHA-256
    `396ce7ae3180517b543f5b5c3b666ef63d23bafcc88060e97d981de2b63cc309`.
    Packed payload SHA-256
    `3c24da4af15e26e94366cb8eff4b61382f7d62276a9f7deda7968512e8762228`.
  - Python 3.11.15 `-B -c` calling
    `tools.bench.mistral5_acceptance.qualify` accepted
    that ID with the common parent
    `b2fd56c1660d4e8d80f8a7f241e2023f`. Substituting the
    parent and its report correctly refused the unversioned
    MTP encoder. No byte mutation on the full copy.
    Acceptance and deployment comparisons still pending.
    Links, tables and `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — `28983c488` for the
  `7865d2071` acceptance trial. `src/runtime/expert_offload/route_trace.{h,cpp}`,
  `src/models/mistral5/program/lanes.cpp` and
  `tests/models/mistral5/test_prefix_cache_real.cpp`.
  Flush the buffered route records at terminal commit, before
  returning a result. Only when tracing. No timing use of
  this diagnostic path.
  - RTX 5090 Windows CUDA 13.4. With
    `INFERNIX_TEST_MISTRAL5_ARTIFACT=nano-mtp-ceiling-1.infernix`,
    `infernix_mistral5_sparse_real_test` passed. BF16,
    served and draft L2 .001649, .001661, .001686, MTP
    expert L2 .001530, worst resident per-entry .001799,
    stem .001383. Q4 and BF16 controls, split history
    (122880 bytes), next attention, replacement, cancellation
    and wrong scale tests passed.
  - `python -B -m tools.bench.mistral5_acceptance --artifact
    nano-mtp-ceiling-1.infernix --serve infernix-serve.exe
    --out accept-indexed-ceiling-1-1 --report
    nano-mtp-ceiling-1-verification.json --frames 4096
    --head indexed` failed at K0. `Get-ChildItem` found
    exactly 4194304 bytes. Parser detected a truncated round
    at 3948720. Header read via `IO.BinaryReader.ReadUInt32()`
    confirmed the expected 4096 frames. Windows process
    termination by the harness bypassed the buffered close.
    Keep the failed run separate. No acceptance result from it.
  - Rebuilt with the `51739a81d` command in §12. With
    `INFERNIX_TEST_MISTRAL5_FULL=mistral5-nano-full-20261218.infernix`,
    `infernix_mistral5_prefix_cache_real_test` passed. Same
    trace before and after stop (390 prompt, 407 committed,
    eight verify rounds). Prefix reuse 2122 plain, 2314 K1.
    RAM 402526208 → 67018752 → 402526208 bytes. Restart
    reused 389/390 or zero as expected after changing weights.
    Seed hits 3327/3905, mismatch 0/3930, calibrated 2490/3905.
    Four SSD images, 112525312 written, 28131328 read,
    one promotion, zero failures. Overlapping model and
    sidecar paths refused. No injected I/O fault, server
    retry pending. Links, tables and `git diff --cached --check`
    passed.

- **Built (2026-12-19, Codex)** — `dd2d6cd35` in
  `tools/bench/mistral5_acceptance.py` and
  `tests/models/mistral5/test_acceptance.py`.
  - RTX 5090 Windows Release CUDA 13.4, same Python 3.11
    acceptance command as `28983c488`, changing only the
    output to `accept-indexed-ceiling-1-2`. Complete 5710608
    byte K0 trace, failed the request-count check. With
    `python -B -c`, read little-endian `<8I` record headers
    and skip route payloads. 22 prefill starts against 20
    measured rows. Found two initial 16-token requests,
    corresponding to the two C1 startup generations in
    `GenerationService::warmup`. Also 21 forced rounds,
    2491 decode rounds and one graph record.
  - Validate both warmups and the exact contiguous prompt
    lengths from the request records before collecting
    measured verification counts. CPU, CUDA hidden, one thread.
    `python -B -m py_compile` on both files and
    `python -B -m pytest -q -p no:cacheprovider
    tests/models/mistral5/test_acceptance.py --tb=short`
    passed, two tests and 13 subtests. Missing or extra warmup,
    wrong measured length and prompt gap all caught. Existing
    mismatches in depth, pool, per-round frames, mask holes,
    truncation, match counts, n-gram activity, offers and live
    counts still caught. `python -B -c` using `read_trace`
    and `pair_rounds(...,4096,0)` on the actual trace passed,
    2534 rounds, 20 matched records and no verification rounds.
    Nonzero depths still pending. Links, table widths and
    `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — Stage 1 control on
  `dd2d6cd35` and `28983c488`. Same files and command as
  above, `--out accept-indexed-ceiling-1-3`, rebuilt
  `infernix-serve` from the `026d54872` test window in §12.
  RTX 5090 Windows Release CUDA 13.4. Completed in 465 s.
  Verified BF16/MXFP4 control `fc81d6c6233f4cbcb1c2ef18b6d0b774`
  and source, encoder, payload as recorded above. 4096 frames
  checked on all rounds, C1 served INT8, Q4 indexed without
  screens. Eight excerpts plus two chat questions, 128-token
  limit, greedy then seed 9017, K0–7. All 140 drafted responses
  matched the 20 plain controls including termination.
  Sampled here means the target, with greedy drafts.
  - Ratio of totals over ten requests per row. Offered includes
    later drafts made before an earlier rejection. Each depth
    cell gives matches/reached (reach % of rounds, conditional
    acceptance %). Count emitted tokens only from verified
    columns, including published corrections and bonuses.

  | K | Target | Rounds | Offered | Accepted/round | Emitted/round | By position |
  |---|---|---|---|---|---|---|
  | 1 | greedy | 741 | 741 | 0.683 | 1.682 | 506/741 (100.0, 68.3) |
  | 1 | sampled | 715 | 715 | 0.666 | 1.666 | 476/715 (100.0, 66.6) |
  | 2 | greedy | 607 | 1203 | 1.056 | 2.056 | 413/607 (100.0, 68.0), 228/403 (66.4, 56.6) |
  | 2 | sampled | 588 | 1165 | 1.034 | 2.032 | 391/588 (100.0, 66.5), 217/382 (65.0, 56.8) |
  | 3 | greedy | 563 | 1650 | 1.220 | 2.218 | 368/563 (100.0, 65.4), 213/357 (63.4, 59.7), 106/210 (37.3, 50.5) |
  | 3 | sampled | 557 | 1644 | 1.142 | 2.140 | 358/557 (100.0, 64.3), 186/353 (63.4, 52.7), 92/183 (32.9, 50.3) |
  | 4 | greedy | 541 | 2098 | 1.309 | 2.307 | 353/541 (100.0, 65.2), 201/343 (63.4, 58.6), 96/198 (36.6, 48.5), 58/95 (17.6, 61.1) |
  | 4 | sampled | 537 | 2099 | 1.225 | 2.223 | 340/537 (100.0, 63.3), 183/335 (62.4, 54.6), 86/181 (33.7, 47.5), 49/86 (16.0, 57.0) |
  | 5 | greedy | 539 | 2586 | 1.317 | 2.315 | 352/539 (100.0, 65.3), 201/342 (63.5, 58.8), 91/198 (36.7, 46.0), 52/90 (16.7, 57.8), 14/52 (9.6, 26.9) |
  | 5 | sampled | 531 | 2567 | 1.250 | 2.249 | 339/531 (100.0, 63.8), 180/334 (62.9, 53.9), 85/178 (33.5, 47.8), 45/84 (15.8, 53.6), 15/43 (8.1, 34.9) |
  | 6 | greedy | 538 | 3073 | 1.322 | 2.320 | 350/538 (100.0, 65.1), 200/340 (63.2, 58.8), 91/197 (36.6, 46.2), 50/90 (16.7, 55.6), 14/50 (9.3, 28.0), 6/14 (2.6, 42.9) |
  | 6 | sampled | 530 | 3047 | 1.255 | 2.253 | 337/530 (100.0, 63.6), 180/332 (62.6, 54.2), 85/178 (33.6, 47.8), 45/84 (15.8, 53.6), 14/43 (8.1, 32.6), 4/14 (2.6, 28.6) |
  | 7 | greedy | 538 | 3561 | 1.322 | 2.320 | 350/538 (100.0, 65.1), 201/340 (63.2, 59.1), 90/198 (36.8, 45.5), 50/89 (16.5, 56.2), 13/50 (9.3, 26.0), 5/13 (2.4, 38.5), 2/5 (0.9, 40.0) |
  | 7 | sampled | 528 | 3518 | 1.263 | 2.261 | 337/528 (100.0, 63.8), 179/332 (62.9, 53.9), 85/177 (33.5, 48.0), 45/84 (15.9, 53.6), 14/43 (8.1, 32.6), 4/14 (2.7, 28.6), 3/4 (0.8, 75.0) |

  - Greedy K6 and K7 emitted the same average, sampled K7
    added .008 over K6. Only five and four rounds respectively
    reached the last proposal at K7. No new injected mutation,
    no speed or deployment conclusion. The single-part and
    joint trials remain open. Links, tables and
    `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — Joint starting form
  `4afe1dd60279487b91e38c3e87a9f73e` using the `7865d2071`
  conversion and verification paths and `dd2d6cd35` trial.
  Windows RTX 5090 Python 3.11.15, OMP/MKL six threads,
  OpenBLAS one. `python -B -m tools.convert --model <checkpoint>
  --recipe mistral5_nano --components text,mtp,vision --device cuda
  --proposal --ranking tekken-rank-1/ranking.train.counts.i64
  --proposal-rows 131072 --screen-heads --mtp-forms
  projections=q8_g32_fp16,experts=q2_g64_fp16 --rebuild-component
  mtp=nano-screens-2.infernix --out nano-mtp-q8q2-1.infernix`
  passed, 225.7 s reported (311 s through retained checks).
  25 objects, nine Q8, two Q2, 13 BF16 and one FP32.
  - `python -B -m tools.convert.verify_mistral5 --model
    <checkpoint> --artifact nano-mtp-q8q2-1.infernix
    --report nano-mtp-q8q2-1-verification.json` passed in
    166.3 s. 1035 drafted tensors, 28 trunk banks, 1346
    direct tensors, 104 MXFP8 planes, 218 canonical Q8,
    131072 indexed proposal rows. Maximum relative RMS errors
    Q8 .0088, Q2 .3660. Worst screen row L2 .438652.
    No unused checkpoint tensor. Recipe 1, grouped_absmax 1,
    grouped_mse 1. `python -B -c` with
    `tools.bench.mistral5_acceptance.qualify` and assertions
    on the original control's acceptance JSON matched the parent
    `b2fd56c1660d4e8d80f8a7f241e2023f` and source SHA-256
    `396ce7ae3180517b543f5b5c3b666ef63d23bafcc88060e97d981de2b63cc309`.
    Packed payload SHA-256 by format follows. No byte mutation,
    acceptance or timing conclusion from the rebuild.
    Links, tables and `git diff --cached --check` passed.
    - `bf16` `2934b03f13e4642fef0ddcc093642b011415eb14f47a1ad24fbd012665a99fa8`
    - `fp32` `2d3430082ae3545d42817edc17a7fa4011a152ccc35e99d2978773ba055ba7d7`
    - `q2_g64_fp16` `5cc0e05a4feedf6c0db4819206d6ec678ebe7f9b60807d7ec25a7b8c3944c642`
    - `q8_g32_fp16` `ae08e298c3282ff096c05aaad0f0c6b57ef22ec1fe621cc4b548cb9faeaf9363`

- **Built (2026-12-19, Codex)** — Joint Q8/Q2 Stage 1
  check on the same executable as the BF16/MXFP4 control
  (`dd2d6cd35`, `28983c488`, build in §12, inputs and
  scripts under `16c184875` and `d4d5f0ca7` above).
  - Windows Release RTX 5090 CUDA 13.4. With
    `INFERNIX_TEST_MISTRAL5_ARTIFACT=nano-mtp-q8q2-1.infernix`,
    `infernix_mistral5_sparse_real_test` passed. BF16, served,
    draft and Q2 expert L2 .001649, .001661, .001672,
    .001819. Resident MXFP4 worst .001799, stem .001378,
    history 122880 bytes. Q4 and BF16 controls, cancellation,
    wrong scale, split, next attention and replacement passed.
  - Same Python acceptance command as control, setting
    `--artifact nano-mtp-q8q2-1.infernix --report
    nano-mtp-q8q2-1-verification.json --out accept-indexed-q8q2-1-1
    --control accept-indexed-ceiling-1-3/acceptance.json`.
    Passed in 513 s, all 140 results matched IDs and termination,
    4096 frames. Same denominators and position notation as above.

  | K | Target | Rounds | Offered | Accepted/round | Emitted/round | By position |
  |---|---|---|---|---|---|---|
  | 1 | greedy | 745 | 745 | 0.672 | 1.671 | 501/745 (100.0, 67.2) |
  | 1 | sampled | 717 | 717 | 0.660 | 1.660 | 473/717 (100.0, 66.0) |
  | 2 | greedy | 617 | 1223 | 1.026 | 2.026 | 402/617 (100.0, 65.2), 231/392 (63.5, 58.9) |
  | 2 | sampled | 599 | 1189 | 0.997 | 1.995 | 390/599 (100.0, 65.1), 207/382 (63.8, 54.2) |
  | 3 | greedy | 578 | 1696 | 1.164 | 2.163 | 369/578 (100.0, 63.8), 209/358 (61.9, 58.4), 95/205 (35.5, 46.3) |
  | 3 | sampled | 559 | 1654 | 1.134 | 2.132 | 353/559 (100.0, 63.1), 185/349 (62.4, 53.0), 96/182 (32.6, 52.7) |
  | 4 | greedy | 558 | 2162 | 1.242 | 2.240 | 355/558 (100.0, 63.6), 199/345 (61.8, 57.7), 88/194 (34.8, 45.4), 51/87 (15.6, 58.6) |
  | 4 | sampled | 545 | 2132 | 1.193 | 2.191 | 339/545 (100.0, 62.2), 177/335 (61.5, 52.8), 86/173 (31.7, 49.7), 48/86 (15.8, 55.8) |
  | 5 | greedy | 555 | 2663 | 1.254 | 2.252 | 350/555 (100.0, 63.1), 196/340 (61.3, 57.6), 86/191 (34.4, 45.0), 50/85 (15.3, 58.8), 14/50 (9.0, 28.0) |
  | 5 | sampled | 538 | 2604 | 1.221 | 2.219 | 337/538 (100.0, 62.6), 172/333 (61.9, 51.7), 85/168 (31.2, 50.6), 47/85 (15.8, 55.3), 16/45 (8.4, 35.6) |
  | 6 | greedy | 553 | 3158 | 1.262 | 2.260 | 348/553 (100.0, 62.9), 196/338 (61.1, 58.0), 87/191 (34.5, 45.5), 49/86 (15.6, 57.0), 14/49 (8.9, 28.6), 4/14 (2.5, 28.6) |
  | 6 | sampled | 537 | 3091 | 1.225 | 2.223 | 335/537 (100.0, 62.4), 172/331 (61.6, 52.0), 85/168 (31.3, 50.6), 48/85 (15.8, 56.5), 15/46 (8.6, 32.6), 3/15 (2.8, 20.0) |
  | 7 | greedy | 553 | 3660 | 1.262 | 2.260 | 348/553 (100.0, 62.9), 196/338 (61.1, 58.0), 87/191 (34.5, 45.5), 49/86 (15.6, 57.0), 14/49 (8.9, 28.6), 4/14 (2.5, 28.6), 0/4 (0.7, 0.0) |
  | 7 | sampled | 536 | 3575 | 1.229 | 2.228 | 335/536 (100.0, 62.5), 172/331 (61.8, 52.0), 85/168 (31.3, 50.6), 48/85 (15.9, 56.5), 15/46 (8.6, 32.6), 3/15 (2.8, 20.0), 1/3 (0.6, 33.3) |

  - Relative change of emitted tokens per verification round,
    K1 through K7. Greedy −.62%, −1.46%, −2.52%, −2.89%,
    −2.73%, −2.56%, −2.56%. Sampled −.36%, −1.84%, −.36%,
    −1.47%, −1.30%, −1.30%, −1.49%. Every first-position
    acceptance was lower. Later changes ranged from +2.90
    points to −41.67 points (last sampled position K7, only
    three reached versus four). `python -B -c` paired the
    JSON details by name and depth, confirmed equal targets
    and compared emitted/round per request. Of 70 greedy pairs,
    11 higher, 14 equal, 45 lower, range −12.07% (K5 chat-plan)
    to +4.65% (K7 zhwiki-00-0). Of 70 sampled pairs, 10 higher,
    22 equal, 38 lower, −7.81% (K2 chat-plan) to +6.98%
    (K7 sglang-00-0). No extra mutation. Retain for speed
    comparison, especially K1. No speed verdict, separate-part
    results or selected format yet. Links, tables and
    `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — `7865d2071`, claim
  `d8871523c`. `src/core/temporary_switches.cpp`,
  `src/runtime/engine/mistral5_instance.cpp`,
  `tools/bench/{mistral5_acceptance,mistral5_drafting}.py`,
  `tests/models/mistral5/test_acceptance.py` and
  `bench/README.md`. Temporary
  `INFERNIX_TMP_MISTRAL5_DRAFT_FRAMES` caps the resolved
  count only for trials. Default zero leaves auto sizing
  active. Match the verified ID, encoder and sources to the
  comparison. Capture a route trace on the greedy then seeded
  sequence to count actual verified prefixes and distinguish
  emitted tokens from accepted drafts.
  - Build at `63dbc9178` in §11. Windows Python 3.11.15
    `python -B -m py_compile` on the three Python files,
    `python -B -m tools.bench.mistral5_acceptance --help`
    and `python -B -m unittest tests.models.mistral5.test_acceptance`
    passed 2/2. Correction, bonus and stop-short examples
    counted, altered frame pool and header, hole or empty
    live prefix, wrong counters and n-gram/tree rounds
    rejected. Actual stage 1 and removal of the temporary
    switch after testing pending. Links, table widths and
    `git diff --cached --check` passed.

- **Claimed (2026-12-19, Codex)** — Complete the NVFP4
  projection arm of the §9.12 drafting trial. Keep the
  router and four index weights BF16. Store grouped NVFP4
  projections with MSE scales and a parent divisor, qualify
  A16 execution including sliced history projections, and
  check the encoded payload and candidate odds against
  the same controls. No change to target weights.

- **Built (2026-12-19, Codex)** — `d40091cc5`, claim
  `de1c4423a`. `include/infernix/ops/linear.h`,
  `src/ops/linear/nvfp4/{sources.cmake,nvfp4_shapes.h,
  nvfp4_dispatch.cpp,nvfp4_format.cpp,shapes/mtp_3072.cu}`,
  `src/core/weight_view.{cpp,h}`,
  `src/models/mistral5/load/{mtp,projection,latent}.cpp`,
  `tests/artifact/test_reader.cpp`,
  `tests/ops/linear/test_nvfp4_a16.cpp` and
  `tests/models/mistral5/{real_matrix.h,test_sparse_real.cpp}`.
  Keep one K partition across widths (eight warps, four for
  K=768), with A16 inputs. Preserve the parent coefficient
  and rebase both planes for aligned 128-row tiles. Extend
  the real test decoder for NVFP4, Q4 and Q2 trials.
  - Windows RTX 5090 MSVC CUDA 13.4 Release.
    `build_native_target.bat infernix_artifact_reader_test
    infernix_ops_linear_test infernix_mistral5_sparse_real_test
    infernix_mistral5_chain_real_test infernix-serve
    infernix_bench infernix-certify` passed.
    `infernix_artifact_reader_test` passed including
    mismatched start/end alignment. `infernix_ops_linear_test
    linear_nvfp4_a16 --mistral5` **failed** on NVFP4 plane
    geometry. The validator required origins for a complete
    matrix even for the legal K/V slice. Derive exact parent
    rows from the payload and check the two offsets together.
    Same build and linear command passed after the fix,
    including changed scale base, truncated length and
    paired offsets shifted by −64 or +128 rows (all refused).
  - All eight shapes, T=1/2/7/8/9/16/17/32/33/64/65/512/4096,
    existing A16 sampled FP64 criterion (relative L2 ≤ 1/256
    and gross guard), input preservation, workspace and
    graph replays at 7 and 65. Also checked every output
    word at T=1/7/8/9/16/17/31/32/33/64/65/128 against
    the suffix of T=129. At N=4608 compare the sliced
    512 K/V rows with the complete parent's last 512.
    Real NVFP4 conversion, acceptance and performance
    still pending. Links, tables and
    `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — `33f137de3`, claims
  `de1c4423a` and `d8871523c`. `tools/convert/{__main__,
  mistral5,verify_mistral5}.py` and
  `tests/convert/test_mistral5_convert.py`. Together with
  `2a81f2bfa` this adds the two trial formats missing from
  the earlier §6.2 conversion work. Use `--mtp-forms
  projections=nvfp4,experts=mxfp4_e2m1_g32_e8m0` for
  NVFP4 MSE with original expert codes. Keep router and
  index weights BF16. Verify whole 128-row tiles, row
  direction and ranges, decoded E2M1 × E4M3 divided by
  the parent coefficient against each original matrix
  (relative Frobenius error limit .25). Hash each part's
  natural scales, codes and divisor. Reports now include
  the artifact ID for checking the trial input.
  - Windows i9-13900K Python 3.11.15 CUDA hidden,
    OMP, MKL, OpenBLAS one thread, pytest autoload off.
    `python -B -m py_compile` on the six converter files
    at `2a81f2bfa` and `python -B -m pytest -p no:cacheprovider
    -q tests/convert/test_mistral5_convert.py --tb=short
    -k "mtp_packed_bank or component_rebuild_changes or
    rebuild_heads_without_reencoding_mtp"` passed 3/3,
    52 deselected including verified ID. On the four
    files above syntax passed. Same pytest command with
    `-k nvfp4_draft` first failed KeyError object. The test
    read each grouped QKV member like a standalone object.
    Now require one part per member, same parent and exact
    Q/K/V extents. Rerun passed, 55 deselected. Flipping
    the source V sign was detected. Without `-k` all
    56 passed in 5.53 s. No full NVFP4 conversion,
    arithmetic or acceptance measurement yet. Links, tables
    and `git diff --cached --check` passed.

- **Claimed (2026-12-19, Codex)** — Bound Q2/Q4 G64
  conversion time for the §9.12 trial. The current exact
  candidate loop runs in NumPy even on CUDA and the original
  full Q2 conversion exceeded a shared window. Move only
  candidate scoring to batched CUDA operations on requests
  for that device. Require identical binary16 scales and
  codes to the original CPU encoder, including first-minimum
  ties, tail padding, subnormal scales and screen stretching.
  Retain host rounding for reciprocals. Measure both speed
  and device workspace before selecting the path.

- **Built (2026-12-19, Codex)** — `4ea550a8c`, claim
  `15de1c4ca`. `tools/convert/quantization/groupwise.py`,
  `tests/convert/quantization/test_groupwise_mse.py`.
  Keep scale rounding, reciprocal rounding and final
  encoding on the host. Batch up to 2²³ candidate elements
  on CUDA, accumulate FP64 errors in eight lanes and reduce
  in NumPy order. First minimum wins.
  - Windows i9-13900K, Python 3.11.15. With CUDA hidden,
    OMP/MKL/OpenBLAS one thread, pytest autoload off,
    `python -B -m py_compile` on both paths and
    `python -B -m pytest -p no:cacheprovider -q
    tests/convert/quantization/test_groupwise_mse.py
    -k g64_ordered_candidate_errors --tb=short` passed 2/2,
    12 deselected. With 5090, Torch 2.14.1+cu130 and
    OMP/MKL six threads, omit `-k`. Passed 14/14 in
    7.34 s with four overflow warnings for deliberately
    unrepresentable positive scales. Duplicate and negative
    candidates, invalid entries, all zeros, halfway values,
    2⁻²⁴, 70000 and a 3073-wide tail exercised. CPU and
    CUDA agreed exactly on all code and scale words.
  - `python -B -c`, time `quantize_matrix_mse_norm`
    for the screen and `quantize_matrix_mse` otherwise.
    512 rows each, Torch generator 1997, BF16 Gaussian
    σ=.025 for screen. For expert shapes use those signs
    with random E2M1 magnitudes times 2ⁿ, uniform n from
    −12 through −6 shared per 32 elements. Warm CPU and
    CUDA once apiece. Include copy back, synchronize,
    compare every word with CPU. Times seconds in order,
    peak allocated device bytes from Torch after resetting
    counters per measurement. CPU allocated no GPU memory.

  | Input | K | CPU | CUDA | CUDA | CPU | Both CUDA peaks |
  |---|---:|---:|---:|---:|---:|---:|
  | Q2 screen | 3072 | 1.047524 | .057810 | .057817 | 1.051536 | 129790464 |
  | Q2 expert | 768 | .244990 | .013607 | .013099 | .243142 | 120132096 |
  | Q2 expert | 4096 | 1.358690 | .067116 | .065784 | 1.437878 | 134084096 |
  | Q4 expert | 4096 | .272639 | .029946 | .029442 | .274781 | 134085632 |

  - CUDA won all eight paired calls with identical output.
    This measures conversion chunks only. No injected code
    fault or inference performance claim.
  - Full `python -B -m tools.convert --model <checkpoint>
    --recipe mistral5_nano --components text,mtp,vision
    --device <device> --proposal --ranking
    tekken-rank-1/ranking.train.counts.i64 --proposal-rows
    131072 --screen-heads --rebuild-heads nano-a4-1.infernix
    --out nano-screens-<N>.infernix`. CPU, N=1, six threads
    reached the second screen and timed out at 935 s.
    No artifact published. Under the next conversion lock
    removed the two temporary parts after checking their
    exact paths, sizes, creation stamps, lack of links and
    absence of a published model. CUDA, N=2, same thread
    limits and original input. Passed the four-object
    rebuild (Q4 proposal, IDs and both Q2 screens).
    Reported 168.2 s before final comparison of retained
    bytes. 253 s command wall including the readback.
    This does not establish a full conversion speed ratio
    because the CPU run was censored.
  - `python -B -m tools.convert.verify_mistral5 --model
    <checkpoint> --artifact nano-screens-2.infernix
    --report nano-screens-2-verification.json` passed in
    158.1 s. ID `b2fd56c1660d4e8d80f8a7f241e2023f`.
    1346 direct tensors, 28 MXFP4 banks with A4 permitted,
    1035 draft tensors, no unconverted source. All 131072
    proposal IDs and rows verified. Both screen code and
    scale planes matched the mapped rows, maximum full-screen
    relative row L2 .438652. Existing Q8/Q2 draft errors
    .0088/.366. Its original MTP encoding metadata is null.
    Use this artifact for the screen check and as the common
    parent of versioned MTP rebuilds. Separate acceptance,
    target qualification and speed tests pending. Links,
    table widths and `git diff --cached --check` passed.

- **Claimed (2026-12-19, Codex)** — §9.12 stage 2 measurements.
  Add automatic MTP depth to the concurrency runner. Use the
  deployed indexed head and verify the effective backend, depth
  and head at startup. Preserve the fixed workload, seeds and
  ordering. Keep the actual draft window in point reports and
  serial records. Compare at one and eight lanes. Keep bounded
  diagnostics separate from full-corpus makespan.

- **Built (2026-12-19, Codex)** — `af71eae1f`, claim
  `0f500e254`. `tools/bench/{run_serve_concurrency,
  run_serve_corpus}.py`, `tests/test_serve_corpus.py`,
  `docs/performance/methodology.md`. Add `--mode mtp-auto`
  to fresh concurrency points. Capture the server's actual
  draft window before generating the request records and
  summaries. The indexed head and MTP backend remain required.
  Preserve the fixed-depth defaults for resumable serial runs.
  - Windows i9-13900K Python 3.11.15, CUDA hidden.
    `python -B -m py_compile` on the three Python files,
    `python -B -m pytest -p no:cacheprovider -q
    tests/test_serve_corpus.py --tb=short`, passed 32/32
    both before and after adding the summary column. K1 and
    K3 startup records accepted. Missing, boolean, nonpositive
    or string depths, changed K, backend and head were refused.
    `python -B -m tools.bench.run_serve_concurrency --dry-run
    --serve build-windows/apps/Release/infernix-serve.exe
    --artifact nano=<full> --output corpus-dry --mode mtp-auto
    --suite corpus-makespan --concurrency 1 --concurrency 8
    --max-context 131072 --kv-capacity auto --prefill-chunk
    4096` produced two points of 75 requests each, fixed
    shuffle 20260811 and the requested automatic MTP arguments.
    Command generation only. No load or timing on this
    unscreened fixture. Stage 2 requires the indexed variants.
    Links, table widths and `git diff --cached --check` passed.

- **Pre-upload format trial (Phase 6, before the Hugging Face upload).** The artifact is not finalised for upload until
  this trial has chosen the MTP block's formats.
  - **Candidates.**

    | Part | Formats tried | Notes |
    |---|---|---|
    | MTP projections | BF16, Q8 (start), NVFP4 (`nvfp4_mse`, A16), Q4 (`q4_g64_fp16`), Q2 (`q2_g64_fp16`) | BF16 is the acceptance ceiling only |
    | MTP experts | MXFP4 (the published codes, exact), Q4 (`q4_g64_fp16`), Q2 (start) | each with MSE-chosen group scales where re-quantized |

    The router stays BF16 throughout.
  - **Stage 1, acceptance.**
    - One part is varied at a time, the other held at its ceiling (BF16 projections or MXFP4 experts).
    - Measured: per-depth acceptance and mean accepted length at fixed draft lengths 1-7, greedy and sampled, on the
      served corpus (code, documents, chat).
    - This narrows each part to the formats whose acceptance loss could still be repaid by their smaller reads.
    - Pin one feasible trunk frame count in the harness and verify the resolved count for every variant.
      Keep the same trunk digest, prompts, seeds, target arithmetic, proposal head and screen policy. Disable
      n-gram substitution and adaptive depth here. Record the source digest, recipe, encoder version and
      payload verification for each MTP rebuild (§25.3).
    - For depth j, divide accepted proposals by rounds that actually verified proposal j after accepting
      its predecessors. Report both counts and the fraction of rounds reaching j. Report accepted drafts
      and emitted tokens per round separately. Exclude padding and proposals beyond a stop or length limit.
    - Include the starting Q8/Q2 combination and the BF16/MXFP4 control in the joint check. Recheck acceptance
      for each surviving pair before timing it. Single-part results cannot establish the combined loss.
  - **Stage 2, speed.**
    - The surviving combinations (2-4 expected) are measured as whole-model decode tok/s on the recommended
      configuration: `--spec mtp --draft-tokens auto`, the drafting head the screens rule picks, and n-gram copies as
      recommended.
    - At C = 1 and C = 8, on the served corpus.
    - Under `docs/performance/methodology.md`: ABBA order, one build, a quiet machine under the GPU lock.
    - Variants differ only in their MTP objects (`--rebuild-component mtp=`, §6.2).
    - Stage 2 is the deployment benchmark. The expert cache takes what each form leaves (auto sizing), so a smaller
      drafter's freed frames count.
    - The run also records draft-step time and the frame count each form leaves, so a win can be attributed to
      acceptance, draft cost or frames.
  - **Decision.**
    - The fastest end to end at C = 1 wins, unless it is slower at C = 8 by more than the measured noise. A smaller
      form wins any difference within the noise.
    - The chosen forms go into the recipe, and the published artifact and its `.conversion.json` carry them.
    - The model card reports each candidate's acceptance and tok/s, including the losers.
  - **Cost [E].**
    - About ten `--rebuild-component mtp=` conversions of ≈ 1-2 GB each.
    - Stage 1 is about one GPU hour; stage 2 about two, batched into one GPU window.
- **Proposal head and screens.** Drafts score the proposal head (`--lm-head-draft`) or the screened full head, as
  Flash-Next does. Both screens are stored at conversion, fitted from the BF16 head; none is fitted at load (§9.9).
- **Depth.** Trained for 3 steps; `--draft-tokens auto` is free to calibrate 1-7 (measured).

---

- **Claimed (2026-12-19, Claude)** — Tensor-core prompt arithmetic
  for the two largest kernels of §11's fresh default-route traces.
  `mxfp4-bf16-prompt` runs every routed expert of a prompt call on
  BF16 tensor cores: exact weights, BF16 inputs (not MXFP8), one
  FP32 chain over K, BF16 outputs. `bf16-prompt-mma` (§9.3) keeps
  one such chain at every width, so neither path depends on chunk
  boundaries. Decode, verification and replayed output tokens stay
  on the exact route. Criteria, fixed before any result:
  - Op. The dense A16 limits against FP64 (relative L2 and gross
    error 1/256, 1/128 of the peak), and identical bits at every
    width and chunk and under concurrent traffic.
  - Model, §14.4's eight windows and mask on INT8 KV, paired with
    the same build without the paths (`int8-mma`, §9.6): flip rate
    at most +0.15 points, clipped KL at most +2%, mean KL over the
    seven windows other than 24 at most +3%. Window 24 is reported
    beside them. It moves by 5% between numerically equal routes
    (§9.6), so it cannot decide. The gate of §14.4 stays open for
    every arm, the control included, and this does not close it.
  - Against llama.cpp, the one major engine with Nano captures here
    (SGLang has no Nano support in §24.1's survey). Exact weights,
    BF16 KV, the four 129-token histories of `b8ff07a2b`: mean KL
    from the lossless logits at most llama.cpp's own (.009425
    batched, .013333 one token at a time).
  - Speed. Both process orders at K3 on pp4096, pp16384, conv and
    struct, better prompts in both orders and no repeatable loss in
    total time on the short ones.

- **Built (2026-12-19, Claude)** — Both paths, claim `d7a48f3a4`,
  **opt-in** until the open items below close. Files
  `src/ops/offloaded_sparse_moe/cuda/{mxfp4_b16.cu,moe_layer.cu,
  passes.h,wide_expert.h}`, `src/ops/linear/bf16/{bf16_dispatch.
  {cpp,h},shapes/{mistral5,n96_k3072}.cu}`, `src/models/mistral5/
  {execution/trunk.{h,cpp},program/{generation,lanes,score}.cpp,
  program/program.h}`, `include/infernix/types.h`,
  `src/runtime/engine/mistral5_instance.cpp` and the tests below.
  The expert kernel shares each 64 × 256 tile's inputs through
  shared memory, where the integer tiles read them again for every
  16 rows. The dense path drops the sliced-K and skinny schedules,
  the only ones with another reduction order.
  - Windows RTX 5090, MSVC, CUDA 13.4 Release. First attempts
    failed: two compile errors, then the expert oracle, because
    weight scales were capped at 2^11 and the random bank exceeds
    that. The range is now 2^-86 to 2^41.
  - Op. `offloaded_moe_mxfp4` on 80 random experts at T = 1–513:
    worst relative L2 .00187 (limit .00391), worst error .0037 of
    the peak, identical bits at every width, in graphs and under
    traffic, staged and resident. No checkpoint expert was in that
    run. `linear_bf16_a16 --prompt-grids`: 28 widths from 1 to
    16383 identical to a 16384-column call on all five shapes.
  - Expert Op, 512 resident experts, µs a call, exact A16 → BF16:
    T=2 61 → 52, 8 200 → 164, 39 755 → 566, 128 1580 → 985, 512
    3064 → 1227, 4096 19140 → 4114, 16384 41462 → 12566.
  - Pause and Replay with both paths: every output equal to the
    same request alone (3, 2 and 3 pauses).
  - Engine, K3, INT8, served, lent 4096 chunk (16384 for pp16384),
    equal frames. Change against neither path, per process order:

    | Case | Experts only | Both |
    | --- | --- | --- |
    | pp16384 TTFT, from 4.27 s | −14.0% / −13.7% | −48.2% / −48.1% (2.22 s) |
    | pp4096 TTFT, from 1.69 s | −16.7% / −17.0% | −37.6% / −38.2% (1.05 s) |
    | conv TTFT | – | −26.2% / −26.1% |
    | conv total | – | **+7.4% / +6.9%** |
    | struct TTFT | – | −20.1% / −20.4% |
    | struct total | – | −9.3% / −8.9% |

    TTFT was better in 24 of 24 pairs. The short totals follow the
    changed text: conv accepted 59 of 200 drafts against 66 of 183
    (67 rounds, not 61), struct 75 of 156 against 72 of 165. Time a
    round did not change. Two prompts cannot show which way
    acceptance moves on average.
  - Evaluation windows, against `int8-mma`. Experts: flips 5.631 → 5.544%,
    clipped KL .01227 → .01220, mean KL without window 24 −2.9%,
    with it .0720 → .0686. Both: 5.533%, .01227, −1.1%, .0718. Both
    arms meet the three limits. Every arm still fails §14.4's gate
    (upper mean KL .194 and .204, budget .1715).
  - llama.cpp histories, exact weights, mean KL from lossless:
    experts path .009981, the default A16 route .013040, llama.cpp
    .009425 batched and .013333 singly. The path is closer than the
    default and than llama.cpp token by token, and **misses its
    batched figure by 6%**. Top-1 502 of 512 against 497 and 499.
    Target NLL is .0195 higher than lossless (.0178 on the default
    route), llama.cpp's 0 to .007 lower. Chat makes up most of
    every mean.
  - Open before a default: the chunk test stopped at its memory
    plan, whose expectation predates lent scratch (`0dd3cafbd`), so
    full-model chunk independence is unproven. Draft acceptance and
    total time need more short prompts.

- **Measured (2026-12-19, Claude)** — The open items of the record
  above, and corrections to it. Same machine and toolchain.
  - Chunk independence, full model, served weights, both paths:
    1,572,864 logits after 2047 and 4096 tokens are identical at
    chunks 128, 512, 1024, 2048 and 4096. Leaving the expert cache
    512 MiB, automatic takes 2048 and an explicit 4096 is refused.
  - Prefix cache, both paths, BF16 KV and INT8 KV with K3: every
    restored prompt equals its cold run, also for a next turn that
    repeats the generated tokens as prompt (reuse ends at 193, the
    last prompt position; only prompt state is ever stored). The
    restart half stopped on the test's own assumption of a weight
    change and is corrected, not yet rerun.
  - Static checks of `mxfp4_b16.cu`: no stack access in six
    functions, no programmatic dependent launch. The checkpoint's
    expert scale bytes span 61 to 126 over all 29 layers, inside
    the kernel's exact 41 to 168 (`phase1/mxfp4_spread_full.json`).
  - Seven short prompts, K3, 127 outputs, one process an arm and
    three repeats, the arm order reversed on every other prompt.
    Total time against neither path:

    | Prompt | Experts only | Both | Accepted drafts, neither / both |
    | --- | --- | --- | --- |
    | conv | +7.6% | **+8.2%** | 66 / 59 |
    | struct | −7.3% | −8.1% | 72 / 75 |
    | prose | +4.0% | −9.0% | 66 / 69 |
    | chat | −4.3% | −6.0% | 61 / 60 |
    | code | −5.7% | −8.5% | 81 / 82 |
    | en-ref | −5.7% | −5.7% | 85 / 84 |
    | zh | −3.8% | −9.8% | 32 / 38 |

    TTFT was 19 to 39% lower with both. Summed totals 5.13 → 4.83 s
    (−6.0%), accepted drafts 463 of 1272 → 467 of 1249. Conv loses
    in every repeat of both sessions, so **the speed criterion fails
    as written**. Its loss is a text with fewer accepted drafts, and
    the seven together show no such trend.
  - llama.cpp histories, 512 positions, mean KL from lossless and
    top-1, every row on this build:

    | Route | Mean KL | Top-1 |
    | --- | --- | --- |
    | llama.cpp, batched / one token at a time | .009425 / .013333 | 497 / 499 |
    | exact weights, BF16 KV | .013040 | 501 |
    | exact weights, INT8 KV | .013106 | 495 |
    | served weights, INT8 KV | .035855 | 478 |
    | served weights, BF16 KV | .037632 | 480 |
    | served, INT8 KV, experts path | .031566 | 482 |
    | served, INT8 KV, dense path | .033512 | 485 |
    | served, INT8 KV, both | .027963 | 483 |

    The record above left the served rows out. With both paths the
    code window rises from .00599 to .01377, where either path alone
    gives .0066, while the mean falls.
  - **Cause of the gap.** The MXFP8 rounding of the dense weights.
    It moves the mean from .013 to .036. INT8 KV moves it by .0001
    and neither prompt path raises it. On stored weights Nano is
    within llama.cpp's own range, with the served set it is not.
    These weights are the ones Mistral's server runs.
    **Corrected the same evening:** this paragraph first said that
    §14.4's 28,626 positions put their target NLL .002 below
    lossless. Those positions are scored against `main0.ref` and
    `served-a.ref`, which are Mistral's own 8-bit setup (MXFP8
    weights, activations and expert inputs). They say nothing about
    the exact model. An exact reference on the same windows is the
    next run.
  - Noise. One-ULP noise on the operations of a single group of
    that 8-bit reference, window 24, mean KL from it: experts .489,
    attention .504, recurrence .504, linear .506, elementwise .528,
    all groups with another seed .543. The INT8 default route is at
    .487 there. The window which fails §14.4's gate is at its noise
    floor, so no kernel's precision can lower it.

- **Built (2026-12-19, Claude)** — GDP input matrices in `bf16_p12`,
  §12's fourth trial and §9.9's claim. With `served` and `exact`
  weights on the native routes, the 32 parents [18432, 3072] are
  packed at load and their BF16 rows freed before KV and expert
  frames are sized. Calls up to 48 columns read the packed rows.
  Wider ones, and every call of `bf16-prompt-mma`, decode the matrix
  into workspace and run the BF16 routes. Files
  `src/models/mistral5/{load/trunk.{h,cpp},execution/{projection.h,
  gdp.cpp},program/score.cpp}`, `include/infernix/ops/bf16_p12.h`,
  `src/ops/linear/bf16_p12/bf16_p12_linear.cu`,
  `src/runtime/engine/mistral5_instance.cpp`.
  `INFERNIX_TMP_MISTRAL5_P12=0` keeps the stored rows for an A/B.
  - Sweep on the real matrices (`infernix_bf16_p12_sweep --nano`,
    cold L2 graph medians, µs, stored / packed). GDP input: T=1–3
    66.1 / 51.8, 4 66.7 / 53.7, 5 68.2 / 62.1, 7 68.2 / 64.1, 8 68.2 /
    74.9, 9 70.2 / 76.5, 16 78.5 / 86.7, 17 98.9 / 137.8, 128 408 /
    677, 4096 11942 / 22461. No output bit changes at any width.
    12.015 bits a weight, 133 escapes a million. Vocabulary head:
    T=1–8 889 / 679, 17 1783 / 699, 65 4455 / 1682, outputs differ by
    up to 1.1e-6 (another reduction order). GDP output and latent
    matrices are level or slower packed and stay as stored.
  - Bits, full model, served. Packed and stored rows give the same
    logits on four histories of 128. Packed K0 and K1 generation
    equals scoring on all of them. With both prompt paths, chunks
    128 to 4096 agree on 1,572,864 logits.
  - Engine, K3, INT8, two processes a side, the same tokens and
    accepted drafts. 6866 → 7107 frames, workspace +86.5 MiB.
    Change against stored rows with 6 CPU workers, per process:

    | Case | Packed, TTFT | Packed, total | Packed and 16 workers, total |
    | --- | --- | --- | --- |
    | conv | **+4.5% / +3.8%** | −4.1% / −5.4% | −4.3% / −4.7% |
    | struct | −19.8% / −19.1% | −6.8% / −7.6% | −10.9% / −10.7% |
    | code | −13.5% / −11.4% | −7.0% / −8.3% | −8.6% / −7.2% |
    | zh | −0.5% / −6.0% | −4.0% / −3.5% | −4.4% / −5.2% |
    | pp4096 | −2.3% / −2.2% | −2.3% / −2.1% | −2.4% / −2.1% |

    Total time was lower in 30 of 30 repeats, decode 3.4 to 7.0%
    faster. The conv first token is 1.6 ms later, the cost of the
    packed rows at 39 columns.
  - CPU team, stored rows, against 8 workers: 6 workers +1.9% total on
    struct in both orders and level on conv, 12 level, 16 −1.2% on
    struct and level on conv. Six is the present default.
  - **Head (Built the same evening).** The vocabulary head is packed
    too, unless `screened-lm-head` needs its stored rows. Its reader is
    `ops::projection_fp32`'s packed form, one reduction order at every
    width. Reproducible logits differ from earlier builds in the last
    bits (up to 1.1e-6 in the sweep). K0 and K1 generation equals
    scoring on four histories of 128.
    `INFERNIX_TMP_MISTRAL5_P12=1` packs the GDP inputs alone.
    Against that, K3, two processes a side, 7107 → 7226 frames, the
    same tokens and accepted drafts, total time per process: conv
    −1.9% / −1.9%, struct −2.9% / −3.7%, code −6.0% / −6.1%, zh −2.0% /
    −2.2%, pp4096 −1.3% / −1.0%. Lower in 30 of 30 repeats.
  - With both packed, the two prompt paths of claim `d7a48f3a4`
    against the packed GDP arm: TTFT −24 to −40% on the chats and −39%
    on pp4096 (1.62 → .99 s). Total −12 to −13% on code, −12% struct,
    −11 to −12% zh, −38% pp4096, and conv **+5.1% / +7.2%** again.

- **Measured (2026-12-19, Claude)** — Every weight set against the
  **exact model** (`infernix-certify reference --weights exact`,
  lossless, stored BF16 weights, BF16 KV), windows 0, 4, …, 28 of
  `iqs-1` main, 28,626 masked positions, INT8 KV, chunk 4096. These
  are the first corpus numbers against it. §14.4's own references
  are Mistral's 8-bit setup.

  | Weights and route | Mean KL | Without window 24 | Flips | Clipped KL | Target NLL |
  | --- | --- | --- | --- | --- | --- |
  | exact | .0290 | .0018 | 2.99% | .0059 | +.0041 |
  | served | .0514 | .0049 | 4.82% | .0101 | **+.0172** |
  | served, both prompt paths | .0528 | .0050 | 4.69% | .0102 | +.0151 |
  | served with Q8 for MXFP8 | .0331 | .0019 | 3.06% | .0062 | +.0014 |
  | the same, experts path | .0302 | .0018 | 3.14% | .0061 | +.0007 |

  - The served set is further from the exact model in all eight
    windows, by KL and by clipped KL, and predicts the text slightly
    worse. MXFP8 rounds these matrices by 2.7 to 3.4% of their RMS
    (nine matrices of layers 3 and 39), `q8_g32_fp16` by .54 to
    .56%, at 8.5 bits a weight for 8.25 (38 MB in all).
  - Trial `INFERNIX_TMP_MISTRAL5_SCALED_Q8=1` converts the trunk's
    checkpoint-scaled matrices to Q8 at load. On the llama.cpp
    histories the mean KL goes .0359 → .0156 and top-1 478 → 495 of
    512 (llama.cpp .0094 and .0133, 497 and 499). With the experts
    path it is .0227 and 491.
  - Against Mistral's 8-bit reference the same trial looks worse
    (mean KL .0720 → .0777, flips 5.63 → 6.35%), as any set must that
    does not repeat its rounding. Which of the two is the model is
    SQ1. The exact model predicts the text better than the MXFP8 one.

- **Built (2026-12-19, Claude)** — The native `served` and `default`
  sets convert the checkpoint-scaled matrices to `q8_g32_fp16`.
  `--reference` and `--a8-activations` keep `mxfp8_stored_v1`, which
  their 8-bit inputs need. `src/models/mistral5/load/projection.cpp`,
  `src/ops/linear/q8/{q8_dispatch.cpp,shapes/mistral5.cu}`,
  `tools/convert/{mistral5,verify_mistral5}.py`. The trial switch is
  gone. Each scaled Use declares both load forms, so an artifact
  converted earlier is refused until its directory declares
  `q8_g32_canonical_v1` too (no weight changes).
  - Decode takes sliced-K tiles, prompts and scoring MMA tiles. Each
    has one reduction order at every width, and they differ from each
    other, so Replay runs generated tokens apart from prompt tokens.
    FP64 oracle at 20 widths on all six shapes under both policies,
    and each column equal to the same column of a 1,040-column call
    at 14 widths. Full model with both prompt paths, chunks 128 to
    4096, 0 of 1,572,864 logit words differ. Three preemption
    profiles passed.
  - Op times, µs, MXFP8 / Q8 decode tiles. [4608, 3072] T = 1
    9.3/6.5, T = 4 9.3/7.5, T = 16 10.8/10.1. [12288, 3072] 16.5/12.6,
    16.5/13.6, 17.0/19.8. [3072, 12288] 25.7/18.3, 24.7/19.5,
    21.6/28.0. Slower from 16 to 32 columns on the wide shapes.
    Prompt tiles at 4096 columns 508/715, 1355/1804, 1413/1788.
  - Quality against the exact model with the prompt tiles, same
    28,626 positions. Mean KL .0514 → .0314, flips 4.82 → 2.92%,
    clipped KL .0101 → .0062, target NLL +.0172 → +.0006. Lower KL in
    8 of 8 windows. With both prompt paths .0311, 3.10%, +.0004.
  - K3, two processes a side, total time against MXFP8. Code **+4.8%
    / +3.8%**, zh **+1.6% / +1.5%**, struct −1.9% / −1.3%, pp4096
    +.2% / +.1%. 11 fewer expert frames. Kernel traces of code and zh
    show no more dense time (code 705 → 701 ms of kernels, zh 1218 →
    1227). The zh loss is CPU waits and staging for other misses
    (+15.7 ms). Code's span grew .6% in its trace, so most of its
    timed loss is unexplained.
  - Decode's own distributions on the four llama.cpp histories. Mean
    KL .0168, top-1 499 of 512 (exact weights .0130 and 501, llama.cpp
    .0094 and 497 batched, .0133 and 499 single). Plain and one-draft
    decode gave the same 512 distributions.
  - `cpu_assist` and `tier` failed at first because they took decode's
    reference from scoring. `generation` failed on its MXFP8 count. It
    and `pair --native` made the same comparison and were corrected too.
    The prompt's row must still equal scoring. Decode is now compared
    bit for bit with a GPU-only replay (`cpu_assist`, 262 CPU-served
    experts), the full bank's decode (`tier`), a cold engine
    (`generation`) and plain decode (`pair --native`). All pass, as do
    prefix cache, images, lent memory, captured graphs and 100
    converter and container tests.
  - Accepted for quality. It is not a speed change.

- **Built (2026-12-19, Claude)** — Automatic prompt chunk up to 16384
  for one INT8 lane, and 48 MiB of next-layer cache warming.
  `src/runtime/engine/mistral5_instance.cpp`,
  `src/models/mistral5/program/experts.cpp`. RTX 5090, K3, INT8 KV,
  32K context, two processes a side in both orders, three repeats
  each. Same tokens and accepted drafts in every comparison.
  - **Chunk.** 16,384 prompt tokens plus 128, MXFP8 weights. Total
    6.69/6.72 s at 4096, 5.36/5.38 s at 8192, **4.65/4.66 s** at 16384
    (−30%). TTFT 6.13 → 4.15 s. The wider plan costs 216 MiB, 72 expert
    frames. On short prompts (Q8 weights) conv −.6% / −1.7% total and
    struct **+1.9% / +.8%**, with struct's TTFT **+5%**.
  - Several lanes stay at 4096 so that one prompt call does not hold
    the other lanes' decode for seconds. Scheduling with a 16K call
    was not measured. Calls of 4096 and 8192 tokens and the automatic
    one give the same logits and successors (`prefill` wide test), and
    the pressure test still steps down.
  - **Warming.** While an expert merge waits for the CPU, the GPU reads
    the next layer's router, down projection and first mixer matrix
    into L2. No arithmetic changes. Total against none, MXFP8 weights,
    conv 8 MiB −.9% / −2.3%, 24 MiB −3.4% / −2.3%, 48 MiB −3.4% /
    −1.9%. Struct +.8% / −.7%, +.7% / −1.2%, −.5% / −.9%. Q8 weights,
    48 MiB, prose −3.1% / −3.4%, zh −1.3% / −.7%. 48 MiB was lower in
    23 of 24 repeats. Switch `INFERNIX_TMP_MISTRAL5_L2_MIB` removed.

- **Rejected (2026-12-19, Claude)** — §26 trial 3, a cap on the
  background expert copies a decode round may start over all banks,
  banks taking turns. Today's rule is one a bank. Total time with 0, 1
  and 2 copies a round, code +9.7/+8.8%, +8.7/+6.5%, +6.6/+5.5%, struct
  +10.7/+11.8%, +4.2/+6.0%, +2.0/+2.3%. Decode was slower in 34 of 36
  repeats. The copies overlap other work and pay back within the
  answer. Code not kept.
  - The other direction is rejected too. 2, 4 and 10 copies a bank and
    round instead of one, total time, conv −4.2/−3.9%, −4.3/−5.7%,
    −5.5/−6.3%, code +2.0/+3.4%, +.9/+4.2%, +2.5/+4.1%, struct
    +5.9/+6.7%, +7.1/+9.2%, +8.1/+8.9%. Decode gains in 40 of 54
    repeats, but struct's next prompt waits 34 to 59% longer for its
    first token. Probably the extra copies evict experts the prompt
    uses (not traced).

- **Built (2026-12-20, Claude)** — `mxfp4-bf16-prompt` and
  `bf16-prompt-mma` are the default route with served weights, INT8 KV
  and A16 activations. `--reproducible` runs neither and
  `--no-fast-path` leaves one out. `src/runtime/engine/mistral5_instance.cpp`.
  Judged by claim `d7a48f3a4`'s criteria, fixed before any result, on
  the Q8 served weights. On the MXFP8 ones the speed criterion failed
  (conv +5 to +8%, fewer accepted drafts) and they stayed opt-in.
  - Quality on §14.4's references, 28,626 positions, change from the
    same build without the paths.

    | Arm | Flips (limit +.15) | Clipped KL (+2%) | KL, 7 windows (+3%) |
    | --- | --- | --- | --- |
    | experts | +.10 | +.4% | +1.4% |
    | projections | +.02 | +.3% | 0% |
    | both | +.06 | +.3% | +1.6% |

  - **Against the exact model**, which the claim did not name, both
    paths are outside two of those limits. Flips +.19 points (2.92 →
    3.10%), clipped KL +.2%, seven-window KL +3.5%. Experts +.16 and
    +3.4%, projections +.17 and +1.9%. Two equal-precision Q8 tile sets
    differ by .14 points of flips there. Mean KL over all eight windows
    is lower with the paths (.0314 → .0311). MXFP8 weights without any
    path had 4.82% flips.
  - Speed, K3, 127 or 128 generated tokens, two processes a side in
    both orders, three repeats each, change in total time. Claimed
    cases pp16384 **−45.6% / −45.7%** (TTFT 4.21 → 2.03 s), pp4096
    −24.5% / −24.6% (TTFT 1.52 → .94 s, decode −7 to −10% for ten more
    rounds), struct −4.8% / −4.6%, conv −2.9% / −.9%. Also chat −25% /
    −25% (mostly 19 more accepted drafts), en-ref +.2% / −3.3%, prose
    −1.3% / +.1%, and against MXFP8 without the paths code −4.0% /
    −6.1%, zh −2.0% / −3.1%. Experts alone gave pp16384 −15%, pp4096
    −12%, conv −2%, struct −1 to −3%.
  - Other KV formats and weight sets are not qualified. Several lanes
    use the same calls and were tested, not timed.
  - Testing it as a default found a planning fault. The workspace plan
    did not know of `bf16-prompt-mma`, which unpacks the 108 MiB GDP
    input matrix at every width, so an explicit prompt chunk of at most
    48 tokens failed its first prompt. Plans of 128 columns and more
    had the room already. Fixed in `trunk_workspace_bytes`. SSD tier,
    images, LoRA (two adapters), ablation, prefix cache, sampled drafts
    and chunks 128 to 4096 pass with both paths.
  - The packed head (`2cf2363f4`) had outdated the `--target` trial of
    `chain_real`, which was not rerun then. `screened-lm-head` keeps
    the served head unpacked, 380 MiB more than the default route, and
    its full logits differ from the default's in their last bits.

- **Rejected (2026-12-20, Claude)** — Stopping the L2 warming once the
  CPU has answered. With the 48 MiB warm no expert wait is shorter than
  34 µs, where 371 of 1,238 were 5 to 20 µs without it. Warming in 2 MiB
  steps that poll the answer, total time, both process orders, conv
  +3.6/+.9%, struct +2.1/+1.9%, zh +.9/+1.4%, prose +1.1/+1.1%, code
  +.2/−.2%. Slower in 24 of 30 repeats, same tokens. The rest of the
  warm pays for itself. Code not kept.

- **Built (2026-12-20, Claude)** — A wide prompt call keeps its trunk
  output, history predecessors and text embeddings in its loan from the
  expert cache (`Program::prompt_rows`). With vision the embeddings stay
  resident, because image input is written before the loan. The 16,384
  chunk then costs 286 MiB less at rest, 7143 → 7233 frames at 32K INT8
  K3. Total time, both process orders, conv −.2/−1.2%, struct
  −1.7/−2.0% (TTFT −10%), code −3.4/−2.1%, pp16384 −.4/0%. Faster in 18
  of 24 repeats, same tokens. Chunks 1024 to 4096 give equal logits and
  images pass.

- **Rejected (2026-12-20, Claude)** — A 30% PCIe share for the CPU/PCIe
  split of decode misses, against the automatic 20%. Total time, both
  process orders, conv −2.7/−2.1%, struct −1.1/−.3%, prose −2.3/−.2%,
  zh −.1/+.2%, conv K0 +2.2/−.9%, code +1.5/+2.3% and, repeated,
  +1.0/−.8%. The wider set was faster in 23 of 40 repeats. 12% was
  slower on conv, 40% like 30%. The automatic share stays.

- **Built (2026-12-20, Claude)** — `screened-lm-head` is on by default for
  generation with one lane, served weights, INT8 KV and A16, where the
  artifact stores the screen. `--reproducible`, `--no-head-screens` or
  `--no-fast-path` turn it off. `--no-head-screens` also drops the MTP
  proposal screen.
  - The screen now rescores a packed head. It gathers the listed rows
    through `ops::embedding` into the call's workspace, with the BF16
    rows' bits at T=1 to 16. The trial of `553189cfb` kept the head
    unpacked beside it, 380 MiB. Now only the 216 MiB plane is extra,
    7233 → 7165 frames. Head at K3 690 → 203 µs.
  - Greedy total time, K3, both process orders, conv −5.7/−5.3%, zh
    −5.5/−5.3%, struct −3.4/−2.8%, code −2.3/−2.5%, faster in 32 of 32
    repeats with the same tokens. TTFT of struct and code +7 to +9%
    (7 ms) from the displaced frames.
  - Gate, `infernix_decode_quality_gen` 16 × (512 + 256). The token files
    are identical with and without the screen at K3, K0 and K3 with four
    lanes. Wall −2.7/−3.2%, −6.7% and +.5%.
  - Sampled requests (temperature .7) use the full head and only pay for
    the frames. Conv −.4/+1.6%, struct +1.5/+1.0%.
  - Other KV formats and weight sets stay opt-in, and so do several
    lanes. Four lanes gained nothing (one pair), and one sampled row
    there sends a greedy row's call to the full head. With one lane
    the route stays request-invariant.

- **Built (2026-12-20, Claude)** — A prompt call copies each bank's
  likeliest missing records two banks ahead, with the copy engine,
  through Flash-Next's `runtime::expert_offload::ExpertStream`
  (`Program::copy_ahead`). Nano had staged every miss after its router
  ran. The omission was not a decision. Full pinned bank only.
  - Bound, 16K trace. 7,226 misses, 24 GB. Staging ran at 22.6 GB/s on
    a 27.7 GB/s link, idle 778 of 1848 ms.
  - The ring is lent for the call. The expert cache's LFRU score picks
    the records (`ExpertResidency::score`). The rest is staged as
    before. Results do not depend on the choice. Chunks 1024 to 4096
    give equal logits, prefix cache and images pass.
  - Slots a bank by call width, 64 from 1536, 96 from 2048, 160 from
    4096, 384 from 16384, none below. The ring shrinks to the room left.
  - Change against no copies, one trial build, K3, 127 generated tokens,
    two processes a side in both orders, three repeats, same tokens.

    | Prompt | Slots | TTFT | Total |
    | --- | --- | --- | --- |
    | 1024 | 96 | +2.7/+2.3% | +.3/+.8% |
    | 1024 | 160 | +14/+15% | +5.5/+6.3% |
    | 1536 | 64 | −4.1/−4.3% | −3.6/−3.2% |
    | 1536 | 96 | −4.7/−4.6% | −2.6/−1.6% |
    | 2048 | 96 | −9.0/−9.1% | −5.5/−5.6% |
    | 2048 | 256 | +16/+14% | +11/+10% |
    | 4096 | 96 | −11/−12% | −6.9/−6.7% |
    | 4096 | 160 | −17/−18% | −9.1/−8.8% |
    | 4096 | 256 | −3.5/−3.7% | −.4/−.6% |
    | 8192 | 160 | −18/−17% | −9.0/−8.8% |
    | 8192 | 256 | −19/−19% | −8.5/−8.7% |
    | 16384 | 160 | −9.7/−9.8% | −6.9/−7.4% |
    | 16384 | 256 | −15/−15% | −11/−12% |

    At 3072, 160 slots were 3.0/3.6% slower in total than 96. At 16384,
    384 were 2.6/2.6% faster than 256. 64K tokens (the 16K prompt four
    times, two repeats, 256 slots) 8.92 → 7.63 s TTFT, total −14/−14%.
  - Final build against the trial build with no copies, two processes a
    side. 4096, TTFT 932/931 → 775/771 ms, total −8.5/−8.8%, with one
    repeat in three slower on either pair. 16384, TTFT 2045/2050 →
    1684/1664 ms, total −13/−14%, every repeat faster.
  - Cost. The ring displaces cached experts, so decode after the prompt
    is slower, −1.9/−1.8% at 4096, −3.3/−2.7% at 8192 and −5.5/−4.9% at
    16384 with the final slots. Single repeats lost up to 8% with 160
    slots and 13% with 256. The totals include it.

- **Built (2026-12-20, Claude)** — `q8-dual-int8` joins the default
  prompt paths. Nano's wide Q8 matrices (QKV, attention output, FFN
  up and down) run on the TMA-fed int8 kernels Qwen4-35B-A3B uses,
  in prompts and scoring only. Each activation is two int8 limbs per
  32 values. No new kernel. Narrower matrices keep their tiles.
  `TrunkCall::q8_dual_int8`, `ops::LinearRoutes::Q8DualInt8`.
  - Quality, claim `d7a48f3a4`'s criteria, 28,626 positions, change
    from no prompt path at all. The other two rows are the paths
    before this one.

    | Reference, paths | Flips (limit +.15) | Clipped KL (+2%) | KL, 7 windows (+3%) |
    | --- | --- | --- | --- |
    | §14.4's, two | +.06 | +.3% | +1.6% |
    | §14.4's, three | +.08 | −.5% | −.4% |
    | exact model, two | +.19 | +.2% | +3.5% |
    | exact model, three | +.12 | −2.6% | −3.8% |

    With the third path all limits hold against both references.
    Against two paths, p99.9 KL moved 8.52 → 9.04 on §14.4's and
    5.95 → 5.39 on the exact model, and mean KL over all eight windows
    rose 2.4% and .7%, all of it in window 24.
  - Speed, prompt alone with 4 generated tokens, two processes a side
    in both orders, three repeats, equal expert misses. 16384 tokens
    1764–1863 → 1708–1804 ms, −3 to −4%, every repeat faster. 4096
    tokens −1.6 to +.5%, level. 1024 tokens −1.2
    to −.1% and a 39-token chat −.3 to +.1%, level.
  - With 127 generated tokens after it the totals moved −20 to +30%
    because the sampled continuations differ, so they do not rate
    the kernel.
  - Chunks 1024, 2048 and 4096 give equal logits. Prefix,
    chain and LoRA tests passed. The CPU assist test still has to run
    with the new default.

## 10. Census (provisional, decode T = 1 unless noted) and per-op targets

Floors are L1's model at the default 8-bit load. Targets are the better of the floor and the nearest kernel's measured
figure. The nearest-kernel times at these exact shapes are Phase 1's first bench run. "Status" is the work kind.

| Op | Shape | Calls a token | Default kernel → tuned entry | Floor 8-bit (µs) | Status |
|---|---|---:|---|---:|---|
| GDP parent q\|k\|v\|z | [18432, 3072] Q8 | 32 | Q8 stream / three-stage GEMV → new `gdn_input_proj` problem with conv epilogue | 36.5 | instantiate + register (Q8 form **done** on the runtime-shape routes, 40.1 µs; tuning and conv epilogue open) |
| GDP decay\|β | [96, 3072] BF16 | 32 | BF16 `linear` → new `n96_k3072` shape; gates evaluated in the batch update | ~1.8 | register (**done**: 6.8 µs at T = 1) |
| GDP recurrence (3 steps) | 24 heads, 128 × 64 | 32 | `recurrent_batch_update` → template K/V/steps | ~3-4 | **done** (§9.2): batch update 5.3 µs at B = 1; direct, record, tree walk and fold built; chunked prefill open |
| GDP gate-norm + wo | 1536 → [3072, 1536] Q8 | 32 | rmsnorm GateFirst + Q8 GEMV | 4.3 + ~1.5 | new epilogue + register |
| Sparse-MQA parent q\|k\|v | [4608, 3072] MXFP8 | 8 | MXFP8 W8A16 GEMV → new shape | ~9.9 | register (**done**, exact route) |
| Index query: LayerNorm(+bias) of the normed input, then `wq_b` | 3,072 → [512, 3072] MXFP8 | 8 | LayerNorm + MXFP8 W8A16 GEMV → new shape | ~1.1 + LayerNorm | register (**done**, exact route) + LayerNorm prologue |
| Index k\|w | [132, 3072] BF16 | 8 | BF16 GEMV | 1.7 | reuse |
| Index score + top-2048 | n keys × 4 heads | 8 | QSA screen + radix select → ratio 1, weighted, FP8 | 2.5 + n × 132 B / 1.67 TB/s | new on same structure |
| Sparse-MQA attention | 16 heads, ≤ 2,048 keys | 8 | `attention_kernel` Group 16 Exact | ~12 (BF16 KV) | instantiate |
| Attention wo | [3072, 4096] MXFP8 | 8 | MXFP8 GEMV | 9.2 | register |
| Router + latent down | [512 + 768, 3072] BF16 | 28 | `projection_fp32` two segments | ~5.3 | new launch form |
| Route select | 512 / top-10 | 28 | `route_column` + score mode | ~2 | template |
| Experts w1 → ReLU² → w2 | 10 × MXFP4 [4096, 768] + [768, 4096] | 28 | new narrow A16 MXFP4 (`narrow_rows_a16` structure) | 21.4 | new on same structure |
| Latent combine + norm | 768 | 28 | new (`combine_inject` structure) | ~2 | new |
| Latent up | [3072, 768] Q8 | 28 | Q8 stream GEMV | 2.9 | register |
| Shared expert w1 → ReLU² → w2 | [4096, 3072] + [3072, 4096] MXFP8 | 28 | MXFP8 GEMV + `linear_relu2` | 9.2 + 9.2 | register + new epilogue |
| Dense FFN | [12288, 3072] + [3072, 12288] MXFP8 | 4 | MXFP8 GEMV + `linear_relu2` | 24.7 + 24.7 | register |
| Boundary (write + reads + norms) | 3 × 3072 streams | 40 + 28 | `wide_residual_boundary` | ~2 | BF16 device tests passed after write fix (§9.4) |
| Head | [262144, 3072] Q8 → FP32 | 1 | Q8 TC head templated on K | 498.7 | template |
| MTP stem | [3072, 6144] Q8 (starting form) | per draft | Q8 GEMV | ~13 | register |
| Vision attention | 16 × d128 | per image | packed dense D128 | – | instantiate |
| Prompt rows (4K / 16K) | every Op above at T = 4,096 / 16,384 | – | tensor-core routes per §9.0 | per §8.3 | per probe |

**Phase 4 benchmark method (adopted from §25.2 item 4 and §24.2 item 7).** The Phase 1 cold single calls below bound
only the large matrices (their 6.75 µs floor hides the small ones), and a requested A8 route may resolve to A16.
- Phase 4 decisions use one captured chain with distinct, correctly sized layer weights and the real producer and
  consumer edges (shortcut fork and join, mixer and shared work), cycling through a footprint larger than L2.
  Identical-weight repeats stay only as a labelled hot control.
- Each row records the resolved kernel and schedule ids, formats, fallback reasons, launch count, and cold and warm
  wall time per width, swept over 1/2/4/8/9/12/16 columns so a width cliff (the BF16 router's ~11 → 74 µs at 8 → 16)
  separates from launch overhead. Two narrower calls, or a registered wide microkernel with exact same-row outputs,
  are the candidates for the cliff.
- Grouped against solo launches are compared only where formats and accumulation match (heterogeneous grouped
  descriptors otherwise, never a second weight copy), with occupancy, bus and SM contention, and critical-path time
  with the shortcut overlap on and off at T = 1/2/4/8/16. Stable mixer and projection slices are captured; dynamic
  expert delivery binds separately unless its event and slot lifetimes are proven.
- A winner is kept only if it improves end-to-end ms per emitted token at C = 1 or C = 8 with the other within the
  established noise band.

**Phase 1 nearest-kernel benches (2026-12-17, RTX 5090, worktree build).**
- **Method.** `infernix_linear_bench --execution graph`, one call a sample after a 256 MiB L2 flush (median of 20).
  Commands are in `.local/nemochonk/phase1/run_phase1_linear.sh`, results in `phase1/linear-summary.txt`.
  - A single cold graph launch reads in steps of ~2.05 µs, and no call measured under 6.75 µs. Matrices under ~5 MB
    therefore show launch latency, not their in-graph cost.
  - A first run with `--graph-calls 16` was void: it replays one matrix 16 times, so matrices up to the 5090's L2 stay
    resident. The GDP parent read 2,653 GB/s, above DRAM.
- **MXFP8 needed registration.** The route serves registered shapes only, and none of Mistral 5's was registered.
  Six shapes are now registered. The first registration had a [5120, 3072] parent of q|k|v and the indexer's `wq_b`,
  copied from §10's earlier row; the fork applies the indexer's LayerNorm to `wq_b`'s input, so that parent does not
  exist. Its first benched row was void; the table gives the two real shapes, timed at 21:13 with a peer's CPU tests
  running (GPU-bound single calls). They are now registered on Flash-Next's measured selections: wide outputs take [16384, 2560]'s and
  N 3,072 takes [2560, 6144]'s (`src/ops/linear/mxfp8/shapes/mistral5_schedules.cuh`). The Phase 4 sweep replaces
  these selections. `infernix_linear_mxfp8_a16_test` now covers all five shapes and passes: the FP64 oracle at decode,
  verify and prefill widths, column invariance across every schedule seam, repeatability, back-to-back graphs and
  dirty shared memory. The other MXFP8 dispatch tests (f16-accumulate, block32 pair, MoE overlap) still pass. The
  first pass ran with the void [5120, 3072]; the rerun on the six shapes ([4608, 3072] and [512, 3072] in its place)
  passes too.
  - The `f16` and `block32` prompt routes refuse K 3,072 / 4,096 / 12,288: their activation encoders list their K
    values. The five shapes therefore register the exact route only, so either route's flag falls back to it rather
    than failing. Registering those K values is WS4 work, and the prompt-route comparison of §9.0 is still open.

| Op (nearest kernel) | Shape | T = 1 (µs) | T = 16 (µs) | T = 4,096 (µs) | Floor (µs) |
|---|---|---:|---:|---:|---:|
| GDP parent, Q8 generic | [18432, 3072] | 39.5 (85 % DRAM) | 58.0 | 2,619 | 36.5 |
| GDP wo, Q8 | [3072, 1536] | 8.8 | 17.0 | 248 | 4.3 + ~1.5 with the gate-norm (§10) |
| Sparse-MQA q\|k\|v, MXFP8 W8A16 | [4608, 3072] | 12.9 (63 % DRAM) | 15.5 | 521 | ~9.9 |
| Indexer query `wq_b`, MXFP8 W8A16 (without its LayerNorm) | [512, 3072] | 8.8 | 8.9 | 78.5 | ~1.1 |
| Attention wo / shared w2, MXFP8 | [3072, 4096] | 12.9 | 12.9 | 490 | 9.2 |
| Shared w1, MXFP8 | [4096, 3072] | 12.9 | 14.9 | 511 | 9.2 |
| Dense FFN w1, MXFP8 | [12288, 3072] | 27.2 | 27.2 | 1,365 | 24.7 |
| Dense FFN w2, MXFP8 | [3072, 12288] | 31.4 | 31.3 | 1,424 | 24.7 |
| Router + latent down fused, BF16 | [1280, 3072] | 8.8 | 74.3 | 1,324 | ~5.3 |
| Router alone, BF16 / latent down alone, Q8 | [512, 3072] / [768, 3072] | 6.75 / 6.75 | 74.3 / 31.3 | 689 / 134 | – |
| Latent up, Q8 | [3072, 768] | 6.75 | 10.9 | 124 | 2.9 |
| MTP stem, Q8 | [3072, 6144] | 21.1 | 60.0 | 939 | ~13 |
| Head, Q8 / BF16 | [262144, 3072] | 478 / 889 | 716 / 3,852 | – | 498.7 |
| Index selection (QSA screen + radix, 16 heads), 128K / 512K / 1M keys | – | 27.2 / 62.1 / 105.1 | – | – | 12.9 / 43.9 / 85.4 |
| GDN batch update, 24 heads, 128 × 128, one step | – | 5.5 | – | – | ~3-4 for GDP's 3 steps on 128 × 64 |
| GDN chunked prefill, 24 heads, one step | 4,096 tokens | – | – | 191 | – |

- **Read-outs.**
  - The large matrices sit within 8-27 % of their floors at one column. MXFP8's W8A16 route stays flat to 16 columns,
    so verify widths cost no more than decode.
  - **§9.7's conflict is undecided.** A fused BF16 launch (8.8 µs) against a BF16 router plus a Q8 latent down
    (6.75 + 6.75 µs) compares launches: all three sit at the cold-launch floor, the timer moves in 2.05 µs steps, and
    the bench ran generic BF16 Linear, not the two-segment `projection_fp32`. In-graph timing in Phase 4 decides, by the
    route-attested chain below (§24.2 item 7, §25.2 item 4). The
    artifact stores the latent down in BF16 either way and the recipe keeps its Q8-at-load permission, so nothing
    ships committed to either form.
  - The BF16 small-matrix route jumps from ~11 µs at 8 columns to ~74 µs at 16 (router, gating, indexer `wk`). That
    is a fallback cliff for verify widths, a WS4 item.
  - Q8 `a8` and `fast` time the same as `a16` at every shape: the one-limb A8 route (O4's second reading) is not
    registered at these shapes, so it is not yet measured.
  - Head: Q8 at one column is at the floor. Q8 at 8 columns (767 µs) is slower than at 16 (716 µs), which points to a
    tile-selection gap. The BF16 head's 3.85 ms at 16 columns is the generic route.
  - The selection's measured time is 1.2-2.1 times the floor computed from 132 B a key. QSA's screen reads its own
    key form, not the FP8 indexer rows, so this only bounds the new kernel.

**Grep list for Phase 3** (literals keyed on another model's geometry):
- `kStateDim`, `kKeyDim` and `value_tile` thresholds; `replay.cpp:107-108`;
- `CausalConvSplitGeometry`;
- `qsa_select` ratio and bitmap; `qsa.cu` `require_geometry` and `launch_storage`;
- `kSelectExperts = 256`; `ExpertShape` registry; `kUnitBytes`;
- `mxfp8_shapes.h`; `screened_head_width`; `projection_fp32_q8_mma.cu kK`;
- `kQwen4MoeHidden` fast-path rows; `call_route_fraction`; `PackedAttentionDim`;
- the launcher's `artifact_scan.cpp` classification.

---

## 11. Decode pipeline and prefill

- **Claimed (2026-12-19, Claude)** — Put the scratch of prompt calls
  wider than 128 columns on loan from the expert cache, so a wide
  chunk no longer costs frames outside its own calls. Let prompts of
  every lane count and KV storage use the double-buffered staging.
  Measure 128, 4096 and lent 4096 on short and long prompts at K3,
  and two BF16 lanes, before changing the automatic chunk.

- **Built (2026-12-19, Claude)** — Scratch of prompt calls wider
  than 128 columns on loan from the expert cache, and double-buffered
  prompt staging for every lane count and KV storage. Files
  `src/models/mistral5/program/{experts.cpp,generation.cpp,lanes.cpp,
  program.h,score.cpp}`, `src/runtime/engine/mistral5_instance.cpp`.
  The plan keeps the resident scratch where the cache could not
  lend it, and on an SSD tier. `prompt_limit` falls back to 128
  columns while the cache cannot lend (an image window out).
  - Windows RTX 5090, MSVC, CUDA 13.4 Release. K3 graph test with
    the verification fork and the served wide K1 test passed.
    Cancellation, a refused loan and image windows on this path are
    not covered yet.
  - K3, INT8 KV, served, one lane, processes in both orders, three
    repetitions each. "Lent" and "resident" are chunk 4096. Change
    against the implicit chunk of 128, per order:

    | Case | Resident | Lent |
    | --- | --- | --- |
    | pp4096 TTFT | −74.5% / −73.5% | −74.5% / −73.6% |
    | conv TTFT | +19.8% / +16.7% | +0.3% / −0.6% |
    | conv total | +13.7% / +12.5% | +0.5% / −0.2% |
    | struct TTFT | +32.7% / +33.5% | +7.2% / +8.0% |
    | struct total | +6.9% / +6.6% | +0.8% / −0.8% |
    | frames (128: 6,924) | 6,553 | 6,866 |

    Worst lent pairs: conv TTFT +25.8%, struct TTFT +13.0%, total
    +2.8%. Both arms ran 4096 at equal bits. A 4096-token prompt at
    128 takes 6.4–6.8 s, 1.7 s at 4096.
  - Two lanes, BF16 KV, plain decode, two requests at once. pp4096
    TTFT 8.64 and 8.66 s at 128, 2.75 and 2.74 s at 4096 with
    serial staging and resident scratch (older build), 2.50 and
    2.52 s lent with double buffering. prose total within 0.7% in
    every arm. Frames 7,202 / 6,839 / 7,194.
  - Fresh traces of this build at K3 (`nsys`, one repetition). Time
    with nothing else running: conv 730 ms, CPU wait 104, BF16 GEMV
    74, expert up 59 and down 54, head 55, copies 25. pp4096 at its
    own chunk 1,704 ms, BF16 prompt grid 442, staging 292, expert
    tiles 146. pp16384 at its own chunk 4,332 ms, BF16 prompt grid
    1,767, expert tiles 290, GDP 134, staging 74.
  - Decision: the lent 4096 chunk becomes the automatic one at K3 and
    two lanes once the uncovered paths above pass.

- **Built (2026-12-19, Claude)** — Checks of the handed-over build, no
  code change. Windows RTX 5090, binaries of `4e16b782d`, artifact
  `nano-screens-2`, one process at a time. The commands below ran
  to completion. The K3 graph test with the verification fork
  passed in 153.5 s, served wide K0 in 75.2 s and K1 in 96.1 s
  (matched frames, invalid width, exact and two-lane rejection).
  - Implicit chunk (128) against explicit 4096 at K3, C1, INT8 KV,
    served weights, context 32768, `--expert-state off`, 127 output
    tokens, three repetitions a process, both process orders.
    Equal drafts and acceptance in every pair. 4096 reserves
    1201 MiB more workspace: 6553 frames against 6931. Medians,
    first / second order, 4096 relative to 128.

    | Prompt | TTFT | Decode tok/s | Total time |
    | --- | --- | --- | --- |
    | conv, 39 tokens | +48.98% / +48.55% | −9.18% / −7.40% | +12.75% / +11.03% |
    | struct, 97 tokens | +38.24% / +38.07% | +0.48% / +1.37% | +6.92% / +6.37% |
    | prose, 22 tokens | −1.12% / −1.45% | +2.47% / +0.83% | −2.16% / −0.81% |

    Over the 18 repetition pairs 4096 was better in TTFT 4 times, in
    decode 13 and in total time 7. The worst TTFT pair was
    +90.58%. K3 keeps the implicit 128. The frames are the
    probable cause, not a proven one. Long prompts were not part
    of this comparison: they gain from the wide call (below).

- **Built (2026-12-19, Codex)** — `819e56127` extends explicit
  single-lane INT8 KV prefill through 16384 to served weights.
  `src/runtime/engine/mistral5_instance.cpp`,
  `tests/models/mistral5/test_prefill_real.cpp`, `docs/cli.md`.
  Added a served test selector and rejection of exact weights
  above 4096. This does not change implicit chunk selection.
  Windows RTX 5090 build in §9.2 for `5957c4eb7` passed.
  Real served K3 ran at 8192 and 16384. The matched-frame
  K0/K1 tests, invalid width, exact and multiple-lane rejection
  cases in that test are still due. No new numerical mutation.
  - The graph check below passed on 2026-12-19 (Claude, above). Its
    earlier invocation was scheduled after the trace, and its
    final test output and exit code were not retained.
    The previous graph test passed (`29dc4b98e`, §9.3).
    Use a fresh shell, the handover variables and a bounded
    protocol window. Split runs across windows if needed.

    ```powershell
    $env:INFERNIX_TEST_MISTRAL5_FULL = $model
    $env:INFERNIX_TEST_MISTRAL5_CORPUS = "$ids\pp4096.ids"
    $env:INFERNIX_TEST_MISTRAL5_GRAPHS = '1'
    $env:INFERNIX_TEST_MISTRAL5_K3 = '1'
    $env:INFERNIX_TEST_MISTRAL5_VERIFY_FORK = '1'
    & "$tests\infernix_mistral5_prefill_real_test.exe"
    if ($LASTEXITCODE) { throw 'graph verification failed' }
    $env:INFERNIX_TEST_MISTRAL5_GRAPHS = $null
    $env:INFERNIX_TEST_MISTRAL5_K3 = $null
    $env:INFERNIX_TEST_MISTRAL5_VERIFY_FORK = $null
    $env:INFERNIX_TEST_MISTRAL5_CORPUS = "$ids\pp16384.ids"
    $env:INFERNIX_TEST_MISTRAL5_WIDE_SERVED = '1'
    foreach ($k in '0','1') {
        $env:INFERNIX_TEST_MISTRAL5_WIDE = $k
        & "$tests\infernix_mistral5_prefill_real_test.exe"
        if ($LASTEXITCODE) { throw "wide check K$k failed" }
    }
    ```

- **Built (2026-12-19, Codex)** — Combined measurements of
  `5957c4eb7` and `819e56127`. Source and build in §§9.2, 9.8
  and above. No L2 warming. K3, C1, Windows RTX 5090. One
  fresh process per measurement with one warmup and three
  repetitions. Stage uses ordinary invariant BF16. MMA adds
  `--fast-path bf16-prompt-mma`. Repeat both in reverse mode
  order. Set N equal to the chunk, using pp16384 IDs for 8192.
  Choose a new JSON path per process.

  ```powershell
  & $bench --weights $model --weight-set served --max-ctx 32768 --prefill-chunk $N --kv-dtype int8 --warmup 1 --seed 1 --stop-at-eos --expert-state off -o json --spec mtp --draft-tokens 3 --lm-head-draft --corpus $corpus -p $N -r 3 --output-file $out
  ```

  Python 3.11 `-B -c` parsed the JSON, checked workload, mode,
  frames and matching routed and hit counts. Rechecked all ten
  medians at handover. Forward / reverse. TTFT changes use
  the previous production grid runs (`igrid-prod`) for Stage,
  and the eight-warp reference without reuse (`tune-mma-0`)
  for MMA. Those controls ran earlier, so differences include
  session variation. No Stage measurement at 8192.

  | T | Mode | Frames | TTFT ms | Prefill tok/s | Median TTFT change | Pair range |
  | --- | --- | --- | --- | --- | --- | --- |
  | 4096 | Stage | 6553 | 1744.24 / 1718.43 | 2352.84 / 2389.41 | +0.51% / −0.95% | −0.95% to +1.82% |
  | 4096 | MMA | 6553 | 1363.58 / 1364.03 | 3011.10 / 3010.37 | +0.44% / +0.82% | −0.16% to +2.17% |
  | 8192 | MMA | 6163 | 2042.60 / 2033.70 | 4019.44 / 4036.84 | −2.23% / −3.14% | −3.46% to −1.50% |
  | 16384 | Stage | 5382 | 4807.40 / 4797.86 | 3412.96 / 3418.09 | −7.04% / −9.92% | −9.93% to −6.29% |
  | 16384 | MMA | 5382 | 3347.49 / 3339.64 | 4901.27 / 4912.63 | −9.54% / −9.34% | −9.94% to −9.09% |

  - At 4096, Stage improved in 2/6 pairs and MMA in 1/6.
    No reliable gain at that width. At 8192 and 16384 every
    pair improved vs those controls. Against the selected
    experimental schedules MMA median TTFT changed −0.23/−0.82%
    at 8192 and +0.31/−0.17% at 16384. The widest chunk costs
    1171 frames vs 4096. Recheck a four-warp control at 4096
    with everything else fixed before attributing the regressions.
    Basalt K3 recorded 3453.63 and 11229.61 tok/s at 4K and
    16K. Both Infernix modes still trail it. See §16.9 for
    differences in precision, history, reuse and timing boundaries.
  - `nsys profile` with §16.9 flags, 16384 MMA,
    `-r 1 --profile-measured`. Python 3.11 read-only SQLite
    query on `CUPTI_ACTIVITY_KIND_KERNEL` and `StringIds`
    found 18338 kernels spanning 3306.69 ms. Summed durations
    in ms include expert tiles 1661.91, staging 1304.43,
    attention 699.38, GDP 399.53, BF16 MMA 296.08, MXFP8 MMA
    184.11, hidden encoding 176.90, score shards 100.13 and
    attention merge 51.41. They overlap. No decode inference
    or quality conclusion from these prefill numbers.

- **Claimed (2026-12-18, Codex)** — Time shared MXFP4 staging
  against the current serial inner passes. Overlap non-landing
  prefill copies with work on the previous half of the buffer.
  For one-pass decode and verification compare parallel resident
  and missed jobs, and splitting up and down transfers. Preserve
  the mixer's existing overlap, fixed workspace, graph joins and
  exact weights. Check the exact Op oracle and paired generated IDs.
  Compare cold and repeated prompt, TTFT, decode, startup and wall
  time on fixed inputs before adopting a route.

- **Built (2026-12-19, Codex)** — `4d3d571b7` and
  `10162b907` (claim `cdb305ed4`). `tests/ops/test_offloaded_moe_mxfp4.cu`,
  `src/core/temporary_switches.cpp`, `src/models/mistral5/program/
  {program.h,experts.cpp,generation.cpp,lanes.cpp}`. Fork and
  split variants for one-pass resident and missed experts inside
  the existing mixer overlap, prompt double buffering without
  landings. No increase in staging storage. Drain extra streams
  on recovery. Trial server also included the pending served
  selection and prefill planner, with set and chunk explicit here.
  - Windows MSVC CUDA 13.4 Release, i9-13900K, RTX 5090,
    `build_native_target.bat infernix-serve infernix-certify
    infernix_bench infernix_ops_offloaded_moe_test
    infernix_mistral5_prefill_real_test infernix_mistral5_chain_real_test
    infernix_mistral5_logits_real_test` passed.
    `infernix_ops_offloaded_moe_test offloaded_moe_mxfp4` passed
    exact and repeatable, 40 random experts (no checkpoint fixture),
    widths 1/3/9/16/40/300, including new 6 and 32 slot overlap,
    old zero-copy, CPU, partial landings, tier and split cases.
  - Python 3.11 `tools.bench.mistral5_drafting.measure(serve,full,
    folder,k,seeded=True,sampled=True,weights="served")`,
    `compare` vs plain and `compare(...,same_depth=True)` vs
    serial. Mutate `INFERNIX_TMP_MISTRAL5_STAGE` in order
    serial/prefill/fork/split for K0 and reverse for K1.
    Same §12 sample, 1920 intervals per trial. All 128 responses
    matched their baseline IDs and finishes, all K1 arms accepted
    376/565 on each pass. No source fault injected.
  - K0 serial/prefill/fork/split, ready 13.48/13.26/13.27/13.09 s,
    ready plus walls 34.37/34.11/33.77/33.72 s, first TTFT
    469/470/472/472 ms, mean 358.56/361.62/358.83/359.20 ms.
    Pooled prefill 407.47/404.03/407.14/406.78 tok/s,
    decode 127.91/127.67/130.54/129.96. Faster requests of
    16 (worst regression) prefill/fork/split vs serial for TTFT
    4 (+7.61%), 7 (+.72%), 6 (+.88%), prefill rate 5 (−7.04%),
    7 (−.76%), 6 (−.85%), decode rate 5 (−1.93%), 16 (all
    improved ≥.35%), 14 (−.40%), walls 8 (+2.36%), 16 (all
    improved ≥.40%), 13 (+1.99%).
  - K1 same order. Ready 13.20/13.41/13.56/13.08 s, ready plus
    walls 32.55/32.89/32.77/32.27 s, first TTFT 498/490/494/493
    ms, mean 372.50/378.11/372.07/371.74 ms. Prefill
    392.21/386.42/392.63/392.98, decode 144.06/143.36/146.01/
    146.19 tok/s. Faster TTFT 5 (+9.28%), 8 (+.69%), 10
    (+.47%), prefill 5 (−8.53%), 8 (−.69%), 10 (−.50%),
    decode 6 (−2.35%), 14 (−.28%), 12 (−1.56%), walls 4
    (+3.68%), 12 (+2.36%), 10 (+1.16%). Fork won decode on
    30/32 vs serial. Split vs fork won 4/16 K0 and 8/16 K1
    (worst −1.52/−2.59%). Prefer fork at both depths, one
    helper stream and two events, acknowledging split's small
    K1 pooled lead and fork's slower K1 startup. Leave prompts
    serial. No wider lane, long context or other tier conclusion.
  - `infernix_bench --weights <full> --weight-set served --corpus
    r1-bench.ids --kv-dtype int8 --max-ctx 4096 -o json
    --prefill-chunk 128 --spec off -p 4096 -r 3 --warmup 0
    --output-file served-pp-1/pp128.json` rejected the 3000-ID
    file. Retry the sweep with the checked 4096-ID file. No
    long-prompt result from this attempt. `git diff --cached
    --check`, links and table widths passed.

- **Built (2026-12-19, Codex)** — `dc565f913` removes the
  `10162b907` switch, split stream and prompt overlap from
  `src/core/temporary_switches.cpp`, `src/models/mistral5/program/
  {program.h,experts.cpp,generation.cpp}`. Keep the single helper
  stream for served weights with CPU assist and full RAM banks at
  C1 INT8 K0/1. Release resources after graph destruction. Other
  profiles keep serial staging.
  - §6.1 fallback build on the same RTX 5090 Windows MSVC CUDA
    13.4 machine. Rerun §11's Python 3.11 `measure(serve,full,
    folder,k,seeded=True,sampled=True)` for K1 then K0, no
    explicit weights. `compare(serial,rows,same_depth=True)`
    vs explicit served `stage-01/serial` passed all 32 token
    sequences and finishes, K1 376/565 per pass. Same 1920
    intervals and options per depth. Same CPU team size. Rerun
    had OMP, MKL and OpenBLAS thread limits set to 1 after the
    converter test. Startups and one-time calibration included.
  - K0/K1 server ready 13.82/14.43 s, ready plus request
    walls 34.43/33.75 s (+.07/+1.20 s), first TTFT
    471.44/504.08 ms. Mean TTFT 359.10/378.93 ms, prefill
    406.88/385.56 tok/s, decode 129.76/145.37 vs serial
    127.91/144.06. Faster counts of 16 (worst change) TTFT
    4/0 (+1.08/+2.93%), prefill 5/0 (−1.06/−2.85%),
    decode 15/14 (−3.43/−3.01%), request wall 14/9
    (+2.12/+1.64%). Retain for warm decode. The separate
    startup and prompt regressions are unresolved. No causal
    attribution to the decode-only change. No new source
    mutation or other traffic claims. Links, table widths and
    `git diff --cached --check` passed.

- **Claimed (2026-12-19, Codex)** — Test overlapped staging
  for **long** Nano prefill including reserved expert frames.
  The short prompt variant in §11 skipped calls with landings.
  Compare serial 32-slot passes against two 16-slot halves at the
  same frame count, then two 32-slot halves if a larger pass can
  justify the extra memory. Include partial final passes, reserved
  holes and resident records in the exact oracle. Measure cold
  and repeated 4096-token prefill time, memory and follow-on
  generation. Adopt only after measuring the actual workload.

- **Built (2026-12-19, Codex)** — Trial `de5fc5c33` (claim
  `53d12ee64`), `include/infernix/ops/offloaded_sparse_moe.h`,
  `src/ops/offloaded_sparse_moe/cuda/moe_layer.cu`,
  `tests/ops/test_offloaded_moe_mxfp4.cu`,
  `src/core/temporary_switches.cpp`, `src/models/mistral5/program/{program.h,experts.cpp,generation.cpp}`.
  The staged expert passes alternate buffers. Reservation lists
  remain disjoint by absolute job range. Events protect consumption
  of a half before reuse. `39331fc2d` fixes the calibrated-state
  label above in `bench/inference/{infernix_bench,infernix_bench_support}.cpp`
  and documents it and the §9.12 head trial in `bench/README.md`.
  - Windows RTX 5090 i9-13900K MSVC Release CUDA 13.4.
    `build_native_target.bat infernix-serve infernix-certify
    infernix_bench infernix_bench_support_test infernix_ops_offloaded_moe_test
    infernix_mistral5_prefill_real_test infernix_mistral5_chain_real_test
    infernix_mistral5_logits_real_test` passed. `infernix_ops_offloaded_moe_test
    offloaded_moe_mxfp4` passed, 40 random experts, no checkpoint
    fixture in this trial. Exact and repeatable, including alternating
    halves of 3/16/32, 35 reservations with every seventh a hole,
    partial passes, resident and staged, expected log and guard.
    `infernix_bench_support_test` passed. `infernix_bench --weights
    <full> --corpus r1-4096.ids --kv-dtype int8 --max-ctx 4096
    -o json --prefill-chunk 4096 --expert-state off --spec off
    -p 128 -r 1 --warmup 0 --output-file landing-pp-1/cold.json`
    correctly reported served and off (0.977 s prefill).
  - `INFERNIX_TMP_MISTRAL5_LANDING_OVERLAP=0|1 infernix_bench
    --weights <full> --weight-set served --corpus mixed-16k.ids
    --kv-dtype int8 --max-ctx 8192 -o json --prefill-chunk 4096
    -pg 4096,128 -r 4 --warmup 0 --output-file landing-pp-1/<arm>-k<K>.json`
    with `--spec off` (a then b), `--spec mtp --draft-tokens 1`
    (b then a). a=0 serial, b=1 two halves of 16. Four calibrated
    labels correct. JSON via Python 3.11, summed tokens over phase
    seconds, wall sums exclude startup. Single process per arm.
    First repetition seeded, remaining three same prompt. K0
    3508/7016 frames and 1365108992 B workspace. K1 3350/6700
    and 1421513728 B. 46 of 81 drafts accepted each repetition.
  - K0 a/b load 10.77/10.87 s. Prefill seconds 4.068, 3.340,
    3.326, 3.336 vs 3.667, 3.303, 3.307, 3.297. Pooled prefill
    1164.44/1207.05 tok/s, decode 134.10/133.90. Decode time
    −0.44% to +0.65%, pooled +0.15%. Total request time improved
    4/4 (0.47–7.59%). Wall 17.934/17.441 s. First decode hits
    31202/31046 of 35840, last 35814 both.
  - K1 a/b load 10.93/10.91 s. Prefill seconds 4.087, 3.400,
    3.396, 3.393 vs 3.685, 3.351, 3.345, 3.324. Pooled prefill
    1147.74/1195.45 tok/s, decode 151.96/151.51. Decode time
    −0.09% to +0.83%, pooled +0.30%. Total request time improved
    4/4 (1.16–7.62%). Wall 17.700/17.144 s. Decode hits matched
    on all four. No direct TTFT or token comparison in this bench.
  - `INFERNIX_TEST_MISTRAL5_FULL=<full> INFERNIX_TEST_MISTRAL5_CORPUS=r1-4096.ids
    INFERNIX_TEST_MISTRAL5_GRAPHS=1 INFERNIX_TMP_MISTRAL5_LANDING_OVERLAP=1
    infernix_mistral5_prefill_real_test` passed cold K0/K1 eager
    vs captured INT8 logits after 2047 and 4096, 31 greedy IDs,
    K1 accepted 12/18 both. No deliberate arithmetic corruption.
    This compares execution modes within b. The exact Op covers
    a vs b. No evidence yet for the larger staging footprint,
    short prompts, SSD tier, other profiles or sampled behaviour.
    Links, tables, `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — `1b5318cf4`, 64 allocated
  slots for two 32-job prompt passes. `src/models/mistral5/program/{score,experts,generation}.cpp`.
  Same Windows GPU, compiler, build, `infernix_bench` and Python
  JSON commands as `de5fc5c33` above. `c257ee1ad` notification
  baseline. `landing-pp-2`, c=2, b=1. K0 order c,b and K1 b,c.
  106954752 B additional workspace, 32 fewer frames. K0 started
  with 3492/6984 and K1 3334/6668 in c. Both arms calibrated.
  Exact Op results including this staging geometry in §9.8.
  - K0 b/c load 10.76/10.72 s. Prefill seconds 3.652, 3.301,
    3.311, 3.293 vs 3.260, 2.843, 2.876, 2.854. Pooled
    1208.54/1384.67 tok/s, decode 133.93/134.16. Decode time
    −0.54% to +0.56%, pooled −0.17%. Total time fell in
    4/4 by 8.19–10.74%. Wall 17.425/15.695 s.
  - K1 b/c load 10.89/10.85 s. Prefill seconds 3.643, 3.344,
    3.337, 3.329 vs 3.261, 2.877, 2.873, 2.878. Pooled
    1200.04/1378.15 tok/s, decode 152.53/152.51. Decode time
    −1.15% to +1.40%, pooled +0.018%. Total time fell in
    4/4 by 7.74–11.41%. Wall 17.066/15.301 s. Accepted
    46/81 every time. Decode hits fell on all four by 2 to
    37 of 30090. This is a deployment comparison including
    the reduced cache. No isolated KV or CPU-rate claim.
  - Same `infernix_mistral5_prefill_real_test` graph command with
    overlap=2 passed K0/K1 logits, continuation IDs and 12/18
    acceptance, cold, 6990 and 6674 frames. No new source mutations.
    The consistent gain warrants testing groups above 32 with
    explicit staging and cache costs. Automatic selection open.
    Links, tables, `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — `4b070d096` in
  `src/ops/offloaded_sparse_moe/cuda/{moe_layer.cu,narrow_mxfp4.cuh,passes.h}`,
  `include/infernix/ops/offloaded_sparse_moe.h`,
  `tests/ops/test_offloaded_moe_mxfp4.cu`,
  `src/models/mistral5/program/{score,experts}.cpp`. A sliced
  pass with room for all its jobs can index staging by miss
  number even with a reservation log longer than 32. Keep
  the fixed-size prefix list for compacted slots. The geometry
  check excludes the longer list for oversubscribed calls.
  - §11 `de5fc5c33` Windows build passed with §9.8 `c0a315713`
    (fixture fault and retest there). Same full model, RTX 5090,
    CUDA 13.4 MSVC Release. Same `infernix_bench` command and
    Python sums as `landing-pp-1`, now `landing-pp-3`, no A8.
    K0 order c,d,e,f and K1 f,e,d,c. `INFERNIX_TMP_MISTRAL5_MX_NOTIFY`
    0 for c, 3 for others (serialize at ≥16 columns, per-pair
    signal below). `INFERNIX_TMP_MISTRAL5_LANDING_OVERLAP`
    2,2,3,4 (32/32/64/128 jobs per pass, two halves).
    All began half seeded. Four fresh 4096+128 requests per
    process, K1 accepted 46/81 on each. Totals exclude startup.

  | K | Arm | Load s | Frames | Workspace B | Prefill s in order | Pooled prompt tok/s | Pooled decode tok/s | Total s |
  |---|---|---:|---:|---:|---|---:|---:|---:|
  | 0 | c | 10.71 | 6984 | 1472063744 | 3.206,2.851,2.875,2.852 | 1390.54 | 133.87 | 15.654 |
  | 0 | d | 10.76 | 6984 | 1472063744 | 3.025,2.735,2.753,2.735 | 1456.68 | 134.93 | 15.086 |
  | 0 | e | 10.77 | 6920 | 1685973248 | 2.853,2.441,2.484,2.483 | 1596.62 | 134.18 | 14.123 |
  | 0 | f | 10.71 | 6792 | 2113792256 | 2.867,2.324,2.374,2.385 | 1646.58 | 133.95 | 13.819 |
  | 1 | c | 10.86 | 6668 | 1528468480 | 3.214,2.862,2.898,2.889 | 1381.12 | 152.95 | 15.265 |
  | 1 | d | 10.86 | 6668 | 1528468480 | 3.022,2.758,2.786,2.772 | 1445.03 | 151.85 | 14.766 |
  | 1 | e | 10.91 | 6604 | 1742377984 | 2.863,2.462,2.504,2.512 | 1584.47 | 153.23 | 13.741 |
  | 1 | f | 10.85 | 6476 | 2170196992 | 2.834,2.346,2.407,2.423 | 1636.84 | 152.36 | 13.432 |

  - Changes in time vs previous arm, K0/K1. d saved 4.54/4.42%
    prefill, e 8.76/8.80%, f 3.03/3.20%. Total time improved
    23/24 pairs. First K0 f prefill +0.49%, total +0.25%.
    Decode changes d −0.79/+0.73%, e +0.56/−0.90%, f +0.17/+0.57%.
    Individual worst d +1.13%, e +1.73%, f +1.52%. K1 d lost all
    four decode comparisons despite the same hits as c. K1 f
    lost 6/33/20/12 decode hits to e, 30090 routed per request.
    The 128-job pass displaced 128 more frames than e (+408 MiB).
    Choose the serialized wide pass. Test short prompts and
    preserve a smaller plan before settling buffer capacity.
  - Same `infernix_mistral5_prefill_real_test` graph command
    with f and notify 3 passed K0/K1 cold, 6798/6482 frames,
    logits, 31 IDs and 12/18 accepted on both K1 arms. No new
    arithmetic mutations. No matched external quality or timing
    claim here. Local links, tables and `git diff --cached --check`
    passed.

- **Built (2026-12-19, Codex)** — Short chat cost of the
  `4b070d096` staging allocation with `f0c36a005` and
  `4a860a415`, same files as the prior staging and head trials.
  Windows RTX 5090 MSVC Release CUDA 13.4.92, pending observed
  history edits (these prompts are unconstrained).
  `build_native_target.bat infernix-serve infernix-certify
  infernix infernix_bench infernix_mistral5_chain_real_test
  infernix_mistral5_generation_real_test` passed. Python 3.11
  `-B -m tools.bench.mistral5_drafting --artifact nano-indexed-1.infernix
  --serve infernix-serve.exe --out staging-chat-1-<level>
  --max-depth 1 --seeded --weights served --sample` passed.
  `INFERNIX_TMP_MISTRAL5_LANDING_OVERLAP` 0,4,3 in that order.
  Layouts below **0/3/4** (32,128,256 slots). Same §9.12
  workload and sums. None reaches 512 tokens to use the
  additional staging. Python `compare(..., same_depth=True)`
  passed all 16 requests per depth across all levels. K1
  accepted 377/564 each pass. No injected mutations.
  - K0 ready s 13.691/13.408/13.378. Ready plus wall s
    34.328/34.268/34.439. Frames 7356/7260/7132, half seeded.
    First TTFT 474.67/471.49/478.90 ms, mean 361.58/363.89/376.53.
    Pooled prefill 404.04/401.39/387.90, decode 129.93/128.89/128.53
    tok/s. Levels 3/4 faster than 0 (worst) out of 16. TTFT
    3/0 (+4.11/+10.44%), prompt rate 3/0 (−3.98/−9.47%),
    decode 5/2 (−2.97/−2.28%), wall 4/1 (+4.04/+4.84%).
  - Indexed K1 ready s 13.463/13.159/13.600, ready plus wall
    s 32.180/31.955/32.813. Frames 6991/6895/6767, seeded
    3496/3448/3384. First TTFT 503.24/496.59/494.99 ms,
    mean 379.22/381.33/392.04. Prefill 385.23/383.11/372.67,
    decode 153.14/152.20/149.83 tok/s. Same counts for 3/4.
    TTFT 3/2 (+3.12/+9.11%), prompt rate 3/2 (−2.86/−8.45%),
    decode 6/1 (−2.44/−4.84%), wall 5/1 (+2.84/+5.48%).
  - Level 3 started sooner but lost pooled prompt and decode
    rates. Level 4 lost more. Avoid permanent expansion.
    No direct cache-hit attribution. Links, tables and
    `git diff --cached --check` passed.

- **Claimed (2026-12-19, Codex)** — Test temporary lending
  of contiguous expert frames for staging long Nano prompts.
  Keep short and graph execution on their original buffer.
  Use the existing lease mechanism with stream ordering,
  return before the next round and fall back within available
  capacity. Check placement, logits, continuation, hot/cold
  throughput and memory against dedicated staging. Include the
  §9.8 integer MMA candidate in this decision.

- **Built (2026-12-19, Codex)** — `255e637a8`, claim
  `c76f832e6`. `src/models/mistral5/program/{program.h,
  experts.cpp,generation.cpp,score.cpp}`. In the §11 C1
  served INT8 K0/K1 pinned-bank route, borrow a contiguous
  run of frames on prefill ≥512. Lend after an image encode
  and before landing reservations, order both expert streams
  after any relocation, then give back after the trunk joins
  compute. Fall back within available capacity. Retire the
  writers before unwinding a partially submitted pass. Graphs
  and short calls keep their fixed 32-slot buffer.
  - Windows RTX 5090 MSVC CUDA 13.4 Release, §9.8
    `a80315a65` build and threshold checks. Same
    `infernix_bench` arguments and aggregation as
    `020539117` including `--output-file
    loan-pp-1/<arm>-k<K>.json`, K0 a/e/f/g/h then
    K1 reverse. `INFERNIX_TMP_MISTRAL5_LANDING_OVERLAP`
    0/4/5/6/7 in table order. Serial 32, permanent
    2×128, then loans 2×64, 2×128, 2×256. Use this
    window's controls because the absolute timings moved
    across windows. The two-control comparison to the
    previous build is included below.

  | K | Arm | Load s | Frames | Workspace B | Prefill s in order | Prompt tok/s | Decode tok/s | Total s |
  |---|---|---:|---:|---:|---|---:|---:|---:|
  | 0 | a | 11.10 | 7016 | 1365108992 | 2.945,2.151,2.165,2.149 | 1741.09 | 133.89 | 13.281 |
  | 0 | e | 10.78 | 6792 | 2113792256 | 2.645,1.946,1.925,1.934 | 1938.67 | 133.78 | 12.325 |
  | 0 | f | 10.98 | 7016 | 1365108992 | 2.539,1.912,1.907,1.903 | 1983.23 | 134.37 | 12.115 |
  | 0 | g | 10.78 | 7016 | 1365108992 | 2.606,1.922,1.927,1.941 | 1951.39 | 134.78 | 12.237 |
  | 0 | h | 10.79 | 7016 | 1365108992 | 2.653,2.009,2.044,2.037 | 1873.93 | 133.13 | 12.621 |
  | 1 | a | 10.94 | 6700 | 1421513728 | 2.781,2.155,2.136,2.138 | 1778.92 | 151.96 | 12.636 |
  | 1 | e | 10.89 | 6476 | 2170196992 | 2.643,1.987,1.959,1.961 | 1916.48 | 152.95 | 11.958 |
  | 1 | f | 10.89 | 6700 | 1421513728 | 2.532,1.948,1.944,1.936 | 1959.72 | 153.40 | 11.752 |
  | 1 | g | 10.91 | 6700 | 1421513728 | 2.620,1.993,1.975,1.982 | 1911.73 | 153.11 | 11.969 |
  | 1 | h | 10.93 | 6700 | 1421513728 | 2.658,2.077,2.091,2.089 | 1837.86 | 152.37 | 12.320 |

  - Python 3.11 json sums as above. Compared with §9.8's
    previous controls b and d, serial prompt rates here
    fell 8.64/4.98% (K0/K1) and fixed overlap fell
    5.17/3.28%. No isolated cause. All 20 K1 requests
    accepted 46/81.
  - Within this run every staged arm beat serial prefill
    and total on every request (32 pairs). Decode time vs
    serial, K0/K1, e +.09/−.64%, f −.35/−.93%, g
    −.66/−.75%, h +.57/−.26%. Slower decode pairs of 8
    (largest loss) e 6 (+.59%), f 3 (+.32%), g 2
    (+.46%), h 4 (+2.43%). K0 g had the best pooled
    decode despite taking longer to prefill than f.
  - f saved 12.21/9.23% prefill and 8.78/6.99% total vs
    a. It beat the permanent buffer e on prefill and total
    in 8/8 pairs, pooled prefill times −2.25/−2.21%,
    totals −1.70/−1.72%. Decode −.44/−.29%, three
    losses through +.71%. K1 f vs e gained 43/51/33/18
    decode hits. Retained 224 frames, avoided 748683264 B
    of extra workspace. Doubling the loan f→g then g→h
    slowed prefill and total in all pairs. Largest increase
    +6.08% prefill, +4.85% total on the second doubling.
    f is the 4K candidate. Check across shorter widths.
  - With g, `INFERNIX_TEST_MISTRAL5_FULL=<full>
    INFERNIX_TEST_MISTRAL5_CORPUS=r1-4096.ids
    INFERNIX_TEST_MISTRAL5_GRAPHS=1
    infernix_mistral5_prefill_real_test` passed. Eager
    vs graphs matched dense and sparse logits, 31 greedy
    IDs and K1 12/18 acceptance. K0/K1 7022/6706 frames
    and 6766/6450 warm prompt hits. Same command without
    GRAPHS passed automatic planning under pressure and
    chunk comparisons at 128/512/1024/2048/4096. Each
    0/1572864 differing raw logits against 128 on two
    histories, including the serial→overlap change.
    No new fault injection, no proof of short-width gains,
    no isolated relocation timing. Links, tables and
    `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — `cf9d87317` selects
  two 128-job buffers at 512–2047 prompt columns and
  two 64-job buffers from 2048. Use a smaller grant if
  possible under pressure, then fall back to the fixed
  serial buffer. Same files as `255e637a8` plus
  `src/core/temporary_switches.cpp`. Removed the trial
  control and permanent buffer variants. The 2048 boundary
  is the first measured win at a larger width. Intervening
  widths were not measured.
  - Windows RTX 5090 MSVC Release CUDA 13.4. Same
    `infernix_bench` binary as `255e637a8`. Ran in the
    §9.8 `6e7d2daa2` window. `--weights <full> --weight-set
    served --corpus mixed-16k.ids --kv-dtype int8 --max-ctx
    8192 -o json --prefill-chunk 4096 -pg
    '512,32;1024,32;2048,32;4096,32' -r 3 --warmup 0
    --output-file loan-width-1/up-<level>.json --spec mtp
    --draft-tokens 1`, `INFERNIX_TMP_MISTRAL5_LANDING_OVERLAP`
    0/5/6. Then down in reverse order of both arms and
    workloads. Calibrated C1, 6700 frames throughout.
    Python 3.11 json sums. Loads in order 10.977, 10.993,
    10.863, 10.944, 10.910, 10.875 s. No new fault injections.

  | Order | Prompt | Serial prefill ms, three runs | Prefill time % vs serial, 5/6 | Decode time % vs serial, 5/6 | Total time % vs serial, 5/6 |
  |---|---:|---|---|---|---|
  | up | 512 | 1099.9,674.3,605.8 | −7.63/−10.43 | +.67/−2.15 | −5.46/−8.28 |
  | up | 1024 | 866.4,796.5,745.0 | −9.34/−14.31 | +.55/+.10 | −7.26/−11.35 |
  | up | 2048 | 1324.7,1327.6,1321.9 | −11.85/−10.76 | −.59/−.57 | −10.03/−9.20 |
  | up | 4096 | 2169.5,2152.8,2131.9 | −11.01/−9.08 | −.69/−.74 | −10.01/−8.31 |
  | down | 4096 | 2710.3,2267.1,2182.6 | −9.47/−8.25 | +.31/−.79 | −8.40/−7.42 |
  | down | 2048 | 1361.0,1300.1,1306.2 | −9.84/−8.95 | +2.05/+2.18 | −7.93/−7.27 |
  | down | 1024 | 851.6,780.8,737.1 | −8.93/−11.45 | +.42/+1.22 | −6.98/−8.80 |
  | down | 512 | 489.7,438.6,406.3 | −8.12/−10.47 | −1.35/−3.27 | −5.83/−8.36 |

  - Both arms saved prefill and total time on every
    paired request. Decode time individually up as much
    as 3.45% at 5 and 3.16% at 6. Same acceptance on
    each repeat, 9/22 at 512 and 2048, 11/21 at 1024
    and 4096. Applying the selected arms to the measured
    pairs gives prefill 30.048 → 26.794 s (−10.83%),
    total 36.029 → 32.734 s (−9.14%). Decode 5.823 →
    5.801 s (−.37%), 11/24 slower through +3.45%.
    Each trial process used a fixed level. Switching levels
    within one process could change which experts are
    cached next. Rebuild and mixed-width checks still
    pending. Links, tables and `git diff --cached --check`
    passed.

- **Claimed (2026-12-19, Codex)** — §16 explicit
  `--expert-tail-skip` on Nano. Reuse the rank-based
  offload planner in decode and verification, including
  CPU-assisted misses. Keep scoring and prefill out of
  the approximation. Require default-off, refusal with
  lossless and reproducible execution, accurate reporting of
  request dependence and a distinct cache identity. Check
  skipped, mixed and resident jobs against the scalar expert
  and measure the effect on the served drafting profile.

- **Built (2026-12-19, Codex)** — `e6f711fec`, files
  and build in §9.8. Pass the requested rank to the
  offload planner in CPU-assisted A16 decode and
  verification. Only nonresident jobs of at most eight
  entries used exclusively at that rank or lower can drop.
  Keep the original weights on retained entries.
  - Windows RTX 5090 MSVC Release CUDA 13.4
    `INFERNIX_TEST_MISTRAL5_SLICE=m1.infernix
    INFERNIX_TEST_MISTRAL5_CPU_DIR=<fresh>/cpu-tail-1
    INFERNIX_TMP_LINK_SHARE=auto
    infernix_mistral5_cpu_assist_real_test` passed.
    Off, both eager and captured matched every logit,
    220/320 routed jobs served on CPU, 6521477 B host
    staging. At rank 1 both matched the first prompt
    distribution, then differed in all 31 forced decode
    distributions. IDs still forced. Reproducible, lossless,
    score, A8 and rank 10 mutations rejected. This
    demonstrates the approximation. The Op and deployment
    comparisons at other ranks remain open. Links, tables
    and `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — `63dbc9178`,
  `tests/ops/test_offloaded_moe_mxfp4.cu`. Use the routed IDs,
  best rank across each job, its multiplicity and original
  residency to predict every kept and dropped entry.
  Windows RTX 5090 CUDA 13.4.92 MSVC Release. Shared build
  for this test, packed drafting, the precision switches and
  seeded scoring passed. The changed GDP unit took 139 s.

  ```bat
  build_native_target.bat infernix infernix-serve infernix-certify infernix_bench infernix_bench_support_test infernix_cli_options_test infernix_serve_options_test infernix_option_matrix_test infernix_ops_offloaded_moe_test infernix_mistral5_sparse_real_test infernix_mistral5_prefill_real_test infernix_mistral5_chain_real_test
  ```

  - `infernix_bench_support_test`, `infernix_cli_options_test`,
    `infernix_serve_options_test` and `infernix_option_matrix_test`
    passed including the option golden.
    `INFERNIX_MXFP4_EXPERT_FIXTURE=<fixtures>/l5e74;<fixtures>/l30e1`
    with `infernix_ops_offloaded_moe_test offloaded_moe_mxfp4`
    passed on those checkpoint records and 78 random records.
    At 1, 3, 9 and 16 columns, mutate no skip to ranks 1, 5, 9
    with CPU misses. Poison output before each call. The expected
    change from retaining everything was observed and each
    output matched bitwise. Full A16 exact, A8/A4 worst per-entry
    relative L2 .00183239/.00183825, max error/peak
    .00383028/.00376205. No injected kernel fault or timing
    claim. Tail-skip model quality and deployment speed remain
    open. Links, table widths and `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — Served prefill timing for
  `c8bffd1bc` and `dc565f913`. Retry after the short input
  above. Windows i9-13900K RTX 5090, MSVC Release CUDA 13.4,
  `infernix_bench --weights <full> --weight-set served
  --corpus r1-4096.ids --kv-dtype int8 --max-ctx 4096 -o json
  --prefill-chunk N --spec off -p 4096 -r 3 --warmup 0
  --output-file served-pp-2/ppN.json` passed, N in ascending
  order, fresh process for each N. Python 3.11 JSON, pooled
  rate = 12288 over summed prefill seconds. Startup separate.
  **Calibrated**, confirmed by all five startup logs, despite
  `config.expert_state=off` in these files. No state file.
  The benchmark overwrote the parsed policy on seeing an empty
  file path. The first repetition is seeded, not empty-cache.
  OMP/MKL thread limits 6, OpenBLAS 1.

  | Chunk | Load s | Seeded / frames | Workspace bytes | Prefill tok/s, each repetition | Pooled tok/s | Hits / routed per repetition |
  |---:|---:|---|---:|---|---:|---|
  | 128 | 14.30 | 3693 / 7386 | 154545408 | 297.99, 397.27, 403.06 | 359.11 | 135424, 150908, 151430 / 182562 |
  | 512 | 11.79 | 3676 / 7351 | 271693568 | 444.58, 580.52, 616.82 | 536.37 | 38306, 49727, 52004 / 70962 |
  | 1024 | 10.75 | 3652 / 7304 | 427890944 | 579.21, 684.38, 744.88 | 662.23 | 18824, 24454, 26957 / 41455 |
  | 2048 | 10.85 | 3606 / 7211 | 740285952 | 745.78, 830.13, 865.22 | 810.53 | 8700, 11603, 12621 / 23257 |
  | 4096 | 10.74 | 3512 / 7023 | 1365075968 | 920.33, 1048.00, 1047.25 | 1001.45 | 3144, 5837, 5837 / 12324 |

  - 4096 led in each repetition. It costs 1210530560 more workspace
    bytes and 363 frames vs 128. Retain automatic 4096 for the
    tested profile. No decoding measured here. No code mutation.
    SQLite sum of CUDA kernel durations by name on the earlier
    `prefill-7/trace-pp.sqlite` D4 diagnostic gave 1278.62 ms
    staging, 119.70 down and 84.86 up. Different weights and width,
    profiler overhead and overlapping intervals. Use as motivation
    for the long landing trial only. Links, tables and
    `git diff --cached --check` passed.

- **Built (2026-12-18, Codex)** — `71821410a`, `26324e699`, claim `728008222`.
  Startup target CUDA Graphs in
  `src/models/mistral5/{sources.cmake,program/{graphs.cpp,program.h,generation.cpp,score.cpp,lanes.cpp}}`,
  `src/runtime/{engine/mistral5_instance.cpp,contract/option_table.cpp}`,
  `tests/models/mistral5/test_{chain,prefill,prefix_cache}_real.cpp` and
  `docs/cli.md`. Capture every legal batch and target width at startup,
  using fixed table/position addresses and the complete sentinel-filled
  landing table. Context above 2048 adds sparse shapes. Planning charges
  4 MiB per graph against the fixed expert pool, measures the startup
  rise, checks for shared-memory spill and charges any excess to spare
  VRAM. Prompt, draft proposal, sampling and commit remain eager, as
  do scoring, reference and lossless.
  - §13's `e2d9e0a59` build and machine. Option matrix passed.
    C8 K1/K7 16/64 executables, 40/218 MiB measured against 64/256
    allowed. C2 K3 8 executables 16/32 MiB. C1 K1 2 executables
    2/8 MiB. §12 reports the whole chain test. Ran
    ```powershell
    $base='E:\Infernix\.local\nemochonk\codex-score-1218'
    $env:INFERNIX_TEST_MISTRAL5_FULL='E:\Infernix\.local\nemochonk\out\mistral5-nano-full-20261218.infernix'
    $env:INFERNIX_TEST_MISTRAL5_CORPUS="$base\mixed-16k.ids"
    $env:INFERNIX_TEST_MISTRAL5_GRAPHS='1'
    .\build-windows\tests\Release\infernix_mistral5_prefill_real_test.exe
    & 'E:\Infernix\.local\venv311-cuda\Scripts\python.exe' -B -m tools.bench.mistral5_drafting --artifact $env:INFERNIX_TEST_MISTRAL5_FULL --serve "$PWD\build-windows\apps\Release\infernix-serve.exe" --out "$base\graph-paired-1" --compare-graphs
    ```
    Both passed. The window returned failure for the separate SSD
    admission timeout (§13). At 2047 and 4096 input tokens, 3×262144
    logits per prompt bit-identical at the dense/sparse crossover and
    beyond, 31 same greedy IDs from 2047, K1 accepted 9/20 each.
    Eager→graph, one run in order, TTFT s and prefill tokens/s.
    K0 7884→7883 frames, 2 MiB for two graphs. 2047 cold
    2.54891/803.63→2.49921/819.45 and 4096 retained experts
    2.61523/1568.81→2.59256/1581.95. K1 7567 frames both, four
    graphs 4 MiB. 2.49953/819.35→2.49446/821.01 and
    2.63922/1554.92→2.64038/1554.06. Each mode had zero cold hits
    of 9958, then 7785 (K0) or 7527 (K1) of 10592.
  - Same §12 four-stream HTTP sample, eight inputs × two passes
    without prefix reuse, greedy 128-token cap, fresh servers with
    expert state off, alternating run order. All 128 responses matched
    plain IDs and finish reasons. At fixed depth draft counts and
    acceptances also matched. The logs confirmed 1–4 target graphs
    taking 2–8 MiB, no captures in eager, equal frames per pair.
    The script's `compare` and Python `-B -` over
    `{eager-,}k{0,1,2,3}.json` (strict zip, ratios per matching request)
    gave the following. TTFT is a request mean in ms, rates are
    aggregate tokens/s including only post-first intervals for
    decode, wall time is summed HTTP seconds excluding model start.

  | K / pass | Frames | TTFT eager→graph | Prefill eager→graph | Decode eager→graph | Wall eager→graph | Accepted |
  | --- | ---: | --- | --- | --- | --- | --- |
  | 0 first | 8178 | 297.635→297.527 | 490.97→491.33 | 103.57→132.85 | 12.198→10.053 | – |
  | 0 repeat | 8178 | 282.228→282.088 | 518.58→518.38 | 107.01→138.29 | 11.815→9.611 | – |
  | 1 first | 7877 | 310.424→309.756 | 470.71→471.98 | 115.24→132.70 | 11.321→10.164 | 407/595 |
  | 1 repeat | 7877 | 289.015→288.886 | 506.11→506.58 | 125.66→146.68 | 10.458→9.262 | 407/595 |
  | 2 first | 7876 | 305.657→306.018 | 478.03→477.92 | 109.17→121.12 | 11.796→10.876 | 507/980 |
  | 2 repeat | 7876 | 283.153→283.118 | 516.38→516.91 | 120.52→135.07 | 10.735→9.808 | 507/980 |
  | 3 first | 7875 | 307.827→308.188 | 475.02→474.10 | 94.87→106.01 | 13.190→12.057 | 541/1351 |
  | 3 repeat | 7875 | 282.863→282.790 | 517.48→517.04 | 106.45→119.99 | 11.815→10.796 | 541/1351 |

  Graphs won decode and wall time on 64/64 pairs. Individual decode
  rate ratios 1.061–1.388. TTFT faster 29/64, worst +0.63%, prefill
  faster 29/64, worst −0.65%. Within graphs, K1 beat plain decode
  10/16, wall 9/16. Across both passes plain/K1/K2/K3 ran at
  135.52/139.34/127.71/112.57 tok/s in 19.664/19.426/20.685/22.852 s.
  K1 had lower first-pass aggregate decode, higher mean TTFT in both
  passes, and up to 9.23% higher wall time for one input. K2 and K3
  won wall on only 5/16 and 4/16, worst +18.24% and +35.58%.
  Keep graphs for the tested routes and revisit the depth policy.
  No endpoint latency guarantee or distributional qualification here.

- **Built (2026-12-18, Codex)** — `358b687ca`, claim `728008222`.
  `tools/bench/{mistral5_drafting.py,ttft/profiles.py}`. Both Nano
  HTTP campaigns explicitly disable persisted expert seeds. Added
  `--compare-graphs` and `--max-depth` with alternating graph/eager
  order, token/finish/acceptance matching, server TTFT, prefill
  tokens/s, aggregate decode intervals/s and individual regressions.
  - Windows Python 3.11.15 CPU, `python -m py_compile
    tools/bench/mistral5_drafting.py tools/bench/ttft/profiles.py` passed.
    `python -B -` with the following checks on §12's `varied-2` passed.
    ```python
    import json,math
    from pathlib import Path
    from tools.bench.mistral5_drafting import compare,prompts
    from tools.bench.ttft.profiles import NANO_COMMON_ARGS
    assert NANO_COMMON_ARGS[NANO_COMMON_ARGS.index("--expert-state")+1]=="off"
    p=Path(r'E:\Infernix\.local\nemochonk\codex-score-1218\varied-2')
    def read(k):
     rows=json.loads((p/f"k{k}.json").read_text())
     for r,m in zip(rows,[m for m in map(json.loads,(p/f"k{k}.jsonl").open(encoding="utf8")) if "result" in m],strict=True):
      r.update({k:m["timings_seconds"][k] for k in ("ttft","prefill")})
     assert [r['name'] for r in rows]==[k for k,_ in prompts()]*2
     return rows
    control=read(0)
    for k in range(4):
     rows=read(k)
     for i,res in enumerate(compare(control,rows)):
      phase=rows[i*8:i*8+8]
      assert res['requests']==8 and math.isclose(res['ttft_ms'],sum(r['ttft']*125 for r in phase))
      assert math.isclose(res['prefill_tps']*sum(r['prefill'] for r in phase),sum(r['timings']['prompt_n'] for r in phase))
      print(k,i,round(res["ttft_ms"],2),round(res["prefill_tps"],2),round(res["decode_tps"],2))
     assert len(list(compare(rows,rows,same_depth=True)))==2
     for change in ({'ids':[]},{'phase':'stale'},{'accepted':-1},{'drafted':-1}):
      try:list(compare(rows,[rows[0]|change,*rows[1:]],same_depth=True))
      except ValueError:pass
      else:raise AssertionError(change)
    print('64 observed samples, 16 mutations passed')
    ```
    K0/1/2/3 mean TTFT in ms for first/repeat was 297.32/281.47,
    309.94/289.37, 306.02/282.68, 307.35/282.36. Prefill tokens/s
    491.50/519.44, 471.43/505.39, 477.82/517.39, 475.69/517.84.
    The 16 mismatched IDs, phase, acceptance and draft-count cases
    were all refused. These are earlier eager measurements, with
    the graph trial pending.

- **Built (2026-12-18, Codex)** — `5ae324d70`, claim `2bae50d9c`.
  `src/models/mistral5/program/program.h`,
  `src/runtime/engine/mistral5_instance.cpp`,
  `tests/models/mistral5/test_prefill_real.cpp`, `docs/cli.md`.
  Explicit chunks through 16384 for one-lane default-weight INT8 generation.
  Automatic stays at most 4096 pending the natural frame trade-off
  (since 2026-12-19 up to 16384, §16.9).
  - Shared RTX 5090, MSVC Release, CUDA 13.4.92, §5.1 full artifact.
    Extracted a fixed mixed stream in WSL under the build lock with
    `source "$HOME/nemochonk/venv/bin/activate" && python -B -c "$1"`,
    passing this program (16384 ids, 4039 distinct).
    ```python
    from pathlib import Path; from mistral_common.tokens.tokenizers.tekken import Tekkenizer; t=Tekkenizer.from_file("/mnt/e/Infernix/.local/nemochonk/slices/codex-m1-1218/served/tekken.json"); src=Path("/mnt/e/Infernix/.local/wt-mistral5-design/eval/corpora/perplexity-1m/data"); ids=sum([t.encode((src/d/"00.txt").read_text(encoding="utf8"),bos=(d=="wikitext"),eos=False)[:4096] for d in ("wikitext","pg19","zhwiki","ninfer")],[]); assert len(ids)==16384 and 0<=min(ids)<=max(ids)<262144; print(len(ids),len(set(ids))); open("/mnt/e/Infernix/.local/nemochonk/codex-score-1218/mixed-16k.ids","x").write(" ".join(map(str,ids)))
    ```
    ```powershell
    $t = 'infernix_mistral5_prefill_real_test','infernix_mistral5_chain_real_test','infernix-serve','infernix','infernix_bench','infernix-perplexity'
    build_native_target.bat @t
    build_native_target.bat infernix_ops_linear_test infernix_ops_offloaded_moe_test @t
    $env:INFERNIX_TEST_MISTRAL5_FULL='E:\Infernix\.local\nemochonk\out\mistral5-nano-full-20261218.infernix'
    $env:INFERNIX_TEST_MISTRAL5_CORPUS='E:\Infernix\.local\nemochonk\codex-score-1218\mixed-16k.ids'
    foreach($mode in '0','1'){
        $env:INFERNIX_TEST_MISTRAL5_WIDE=$mode
        .\build-windows\tests\Release\infernix_mistral5_prefill_real_test.exe
    }
    ```
    First build failed C2440/C4473 (optional workspace bytes in printf).
    Unwrapped the value, rebuilt with C4244 and failed mode 0 with
    bad optional access before the first request. Read frames from the
    startup memory summary instead of first-request statistics, checked
    hit-counter presence, used float zero for temperature. Combined build
    passed without those warnings, including the pending C8 / cache work.
    Both modes passed. Mutations 16385 and C2 at 8192 refused. Within
    each mode all three 262144-logit FP32 draws at both lengths matched
    4096 bit for bit across widths. K1 also matched seven greedy IDs at
    16377 tokens with verification active. Load conversion 2.000–2.017 s.
  - Once in order per process, cold 16384 then 8193 with retained
    expert cache, no prefix reuse, context 16388. Adjusted headroom by
    the non-frame byte delta. Plans and actuals agreed. Free VRAM varied,
    leaving one or two extra frames at 4096, so this is approximate matching.
    TTFT in seconds, prefill in tokens/s, distinct hits / routed records
    summed across prompt calls and layers. Natural frames from planning only.

  | Draft | Chunk | Natural / actual frames | Workspace bytes | 16384 TTFT / rate / hits | 8193 TTFT / rate / hits |
  | --- | ---: | ---: | ---: | --- | --- |
  | Off | 4096 | 7865 / 6875 | 1207918080 | 13.15021 / 1246.38 / 17296 of 43122 | 5.72573 / 1431.12 / 13335 of 21107 |
  | Off | 8192 | 7534 / 6873 | 2306503168 | 11.42031 / 1435.49 / 6564 of 24816 | 5.11155 / 1603.30 / 7057 of 11806 |
  | Off | 16384 | 6873 / 6873 | 4503673344 | 10.48186 / 1563.81 / 0 of 13771 | 5.39773 / 1519.42 / 5723 of 11527 |
  | K1 | 4096 | 7545 / 6510 | 1264408064 | 13.29711 / 1232.65 / 16356 of 43122 | 5.83795 / 1403.63 / 12649 of 21107 |
  | K1 | 8192 | 7199 / 6509 | 2413324800 | 11.52478 / 1422.42 / 6215 of 24816 | 5.20374 / 1574.65 / 6659 of 11806 |
  | K1 | 16384 | 6509 / 6509 | 4711158272 | 10.54574 / 1554.14 / 0 of 13771 | 5.40103 / 1518.73 / 5437 of 11527 |

  The 16K chunk won cold (20.3–20.7% less TTFT vs 4096) but cost
  0.197–0.286 s more than 8192 on the shorter repeat. K1 raised
  TTFT on all six inputs. No decode throughput, multi-lane latency,
  CPU assist or tiled span claim. The strict matched-frame and larger
  context gates below remain open.

- **Claimed (2026-12-19, Codex)** — Compare the existing
  implicit 128-token chunk to 4096 at served C1 INT8 K3,
  using the §16.9 cases conv, struct, prose and pp4096
  without the BF16 candidate, with natural frame counts
  and both process orders. Check warm-up, TTFT, prefill,
  decode and completion costs before choosing the implicit
  profile. Test the pressure fallback and explicit override.

- **Built (2026-12-18, Codex)** — `9ba3165e3`,
  `src/runtime/engine/mistral5_instance.{h,cpp}`,
  `tests/models/mistral5/test_prefill_real.cpp`,
  `docs/{cli,serving}.md`. For one-lane default weight INT8 KV
  generation, context ≥4096 with plain or K1, choose the largest
  of 4096/2048/1024/512 that leaves table and one cache chunk
  after one sequence's pages, else 128. Explicit widths win.
  See measured workspace, lost frames and TTFT below.
  - Same Windows RTX 5090 setup as §14.4, full artifact and
    `r1-4096.ids` in the two prefill test environment variables
    below. Built with the GDP diagnostic present but inactive.
    ```powershell
    .\build_native_target.bat infernix_mistral5_prefill_real_test infernix_mistral5_engine_real_test infernix infernix-perplexity infernix-serve infernix_bench infernix_launcher_test infernix_serve_options_test infernix_engine_options_test infernix_bench_support_test
    foreach ($name in 'launcher','serve_options','engine_options','bench_support','mistral5_prefill_real') {
        & ".\build-windows\tests\Release\infernix_${name}_test.exe"
    }
    ```
    All passed including launcher corrupt-store recovery. Removing
    512 MiB beyond cache and slack forced a smaller fitting plan,
    fixed 4096 reported no fit. Normal auto resolved to 4096 on
    plan and load. At 2047 and 4096 input tokens, three forced
    draws each, zero differences in 1572864 FP32 words per width
    against 128 for 512/1024/2048/auto. No constrained-budget
    generation or recommendation for longer chunks from this.
    Pressure changes the workspace, no model arithmetic changes.

- **Built (2026-12-18, Codex)** — `583d94939`, TTFT plan
  `8d8157cec`. Reused §2's TTFT campaign with four temporary
  profile files. Windows 5090, CUDA 13.4.92, MSVC Release.
  ```powershell
  $dir="$base\ttft-cache-1"
  foreach ($point in '128-off','4096-off','4096-mtp','128-mtp') {
      $w,$backend=$point.Split('-')
      $common=@('--kv-dtype','int8','--greedy','--default-thinking-budget','5','--weights','default','--no-prefix-reuse','--prefill-chunk',$w,'--spec',$backend)
      if ($backend -eq 'mtp') { $common+=@('--draft-tokens','1') }
      @{common_args=$common;profiles=@{'nano-text'=@('--max-context','16384','--kv-capacity','auto','--max-concurrency','1')}} | ConvertTo-Json -Depth 5 | Set-Content "$dir\$point.json" -Encoding utf8
      & $py -B tools/bench/run_serve_ttft_campaign.py --campaign mistral5 --samples 1 --serve .\build-windows\apps\Release\infernix-serve.exe --artifact $env:INFERNIX_TEST_MISTRAL5_FULL --output-dir "$dir\$point" --startup-timeout-seconds 85 --request-timeout-seconds 165 --case-timeout-seconds 510 --profile-config "$dir\$point.json"
  }
  ```
  All 24 requests passed, 31 input and 9 output or 7,675 input
  and 20 output tokens throughout. Serve ready in 12.84–13.03 s,
  outside request timings. TTFT / terminal ms from the raw request
  JSON, each case a fresh process, cold then warm-1 and warm-2.

  | Width, K | Case | Cold | Warm-1 | Warm-2 |
  |---|---|---|---|---|
  | 128, 0 | short | 345.1 / 445.4 | 262.8 / 315.5 | 223.6 / 274.9 |
  | 4096, 0 | short | 344.2 / 444.4 | 263.1 / 317.8 | 223.2 / 275.9 |
  | 128, 1 | short | 348.4 / 449.1 | 263.7 / 317.5 | 225.1 / 277.2 |
  | 4096, 1 | short | 348.1 / 447.9 | 264.5 / 319.2 | 224.2 / 275.4 |
  | 128, 0 | long | 15153 / 15420 | 9321 / 9567 | 9281 / 9527 |
  | 4096, 0 | long | 7790 / 8082 | 7299 / 7461 | 7142 / 7301 |
  | 128, 1 | long | 15631 / 15832 | 10051 / 10248 | 10008 / 10208 |
  | 4096, 1 | long | 7837 / 8073 | 7336 / 7440 | 7161 / 7267 |

  At 4096 the cold long TTFT fell 48.6% plain and 49.9% drafting.
  Warm long TTFT fell 21.7–28.5%. For short inputs the wider
  setting raised both warm-1 TTFTs, up to 0.87 ms, and three
  terminal times, worst +2.25 ms. K1 at 4096 cost 19–47 ms
  TTFT on the long prompt but finished 9–34 ms sooner. At 128,
  K1 lost on long TTFT and completion in every repetition.
  Single ordered triplets, no mutation, concurrency, steady-state
  or statistical significance claim.

- **Built (2026-12-18, Codex)** — Remeasured `24d606f01` and
  `c8fe0ac0f` together, registrations and commands in §9.5.
  Same Windows 5090 and toolchain as the `7abc3f114` baseline below.
  Reused those binaries from the successful §9.5 build with
  pre-landing residency and 128 default. Repeated the §11
  `prefill-2` sweep and `prefill-1` profiles, output directory
  `prefill-3`. All passed, with the same profiler CPU warning.
  - All frames, workspace peaks, hit counts and routes exactly as
    in the baseline table. Prompt tok/s in run order and percentage
    change against the same width and repetition, one fresh load
    per width. Positive at all 15 points. No causal split between
    the two changes.

    | Chunk | Prompt tok/s | Change (%) |
    |---:|---|---|
    | 128 | 232.24, 597.17, 631.11 | +14.1, +48.5, +53.6 |
    | 512 | 335.92, 421.20, 551.77 | +22.4, +27.5, +39.4 |
    | 1024 | 484.68, 522.79, 567.95 | +34.3, +37.7, +42.6 |
    | 2048 | 682.24, 705.61, 722.73 | +56.2, +58.6, +60.2 |
    | 4096 | 913.76, 924.65, 931.13 | +85.1, +86.4, +87.4 |

  - Same SQLite query and union method as below. For pp512 and K1
    tg32, respectively, MXFP8 launches 80/2080, 9.46/42.52 ms.
    Total kernel spans 1652.82/612.71 ms, main 165.03/137.69,
    expert 1497.62/459.69. Overlap fell to 57.22/51.12 ms
    as the main work shortened. Staging took 1280.68/397.81 ms,
    only 55.97/38.73 overlapped main. Same H2D byte counts,
    D2H pp512 increased 573448→573452 bytes. One additional
    parameter alignment probe on stream 16. Q8 SIMT remains
    100.75 ms in pp512. Profiles include tracing overhead.
  - §14.4 R1-SB and native commands with `$v='v4'`, both passed
    internal equality. Python 3.11.15 `-B -` with
    `filecmp.cmp(..., shallow=False)` on both stream and both logit
    files confirmed identical v3 and v4 binaries for both references.
    JSON diagnostic metrics identical, artifact verification timing
    separate. Same external disagreements. See §12 for speculative
    measurements. No new mutation or production width change.

- **Built (2026-12-18, Codex)** — `00649295e`,
  `tests/models/mistral5/{test_prefill_real.cpp,tests.cmake}`.
  Full-model width gate for `24d606f01` and `c8fe0ac0f`.
  §9.5 commands and machine. Default load, INT8 KV, one lane,
  4,100-token capacity. First 2,047 then all 4,096 IDs from the
  wrapped file below. Three forced draws each, full vocabulary.
  Chunks 128/512/1024/2048/4096 had 8204/8172/8131/8048/7883
  expert frames and zero differing FP32 words per 1,572,864
  compared to 128 including both sides of the selection boundary.
  Nonfinite and short rows fail. No injected fault or external
  accuracy claim.

- **Built (2026-12-18, Codex)** — Claim `473123fb2`, measurements
  on `7abc3f114` using §2's `infernix_bench` (schema 32, §12 MTP).
  RTX 5090 sm_120a, Windows MSVC Release, CUDA 13.4.92, lock protocol.
  Same §2 full artifact, default weights, INT8 KV, one lane, greedy
  seed 1, fresh load per width, no warmup. Corpus starts at ID zero
  in the file. The first sweep failed before load at all widths
  because the benchmark rotates the file but requires a whole prompt.
  Explicitly wrapped at 3,000 as planned, no workload change.
  ```powershell
  $base='E:\Infernix\.local\nemochonk\codex-score-1218'
  $exe='.\build-windows\bench\Release\infernix_bench.exe'
  $ids=(Get-Content -Raw "$base\r1-bench.ids").Trim() -split '\s+'
  ($ids+$ids[0..1095]) -join ' ' | Set-Content -Encoding ascii "$base\r1-4096.ids"
  $argsBench=@('--weights',$env:INFERNIX_TEST_MISTRAL5_FULL,'--weight-set','default','--kv-dtype','int8','--max-ctx','4096','-o','json')
  # prefill-1 used r1-bench.ids, prefill-2 used r1-4096.ids
  foreach ($w in 128,512,1024,2048,4096) {
      & $exe @argsBench --corpus "$base\r1-4096.ids" --prefill-chunk $w --spec off -p 4096 -r 3 --warmup 0 --output-file "$base\prefill-2\pp$w.json"
  }
  $nsys='C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe'
  foreach ($name in 'pp','mtp') {
      $params=if($name -eq 'pp'){@('-p','512','--spec','off','--prefill-chunk','512','--warmup','0')}else{@('-n','32','--spec','mtp','--draft-tokens','1','--prefill-chunk','128','--warmup','2')}
      & $nsys profile --sample=none --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite --output "$base\prefill-1\trace-$name" $exe @argsBench --corpus "$base\r1-bench.ids" @params -r 1 --profile-measured --output-file "$base\prefill-1\trace-$name.json"
  }
  ```
  - Both profiles completed. CPU context switches disabled without
    admin rights. Windows Python 3.11.15 `-B -`, SQLite read-only,
    `SELECT start,end,streamId,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id ORDER BY start`.
    Interval unions on streams 13 and 14 show real overlap. For pp512
    then tg32 with K1, respectively, kernel spans 2058.94/660.51 ms,
    main 1015.96/189.08, expert 1689.36/493.34, simultaneous
    737.36/91.40. Of 1463.78/431.36 ms staging misses,
    664.01/76.18 overlapped main. MXFP8 45056/4400 calls,
    854.78/85.11 ms. Attention plus merge 13.87/4.86 ms. Times
    include profiling overhead. CUDA H2D copies 935854080/1504051200
    bytes exclude mapped-host reads by the staging kernel.
  - JSON `tests[0].reps`, 4096/prefill_seconds, full interval hits
    over distinct routed experts per layer per chunk. Workspace peak
    bytes from the same benchmark. All five retries passed.

    | Chunk | Prompt tok/s in run order | Hits in run order / routed per run | Workspace | Frames |
    |---:|---|---|---:|---:|
    | 128 | 203.53, 402.14, 410.79 | 86746, 158827, 160627 / 182480 | 145465088 | 8204 |
    | 512 | 274.40, 330.35, 395.74 | 5156, 22500, 38784 / 70966 | 246556416 | 8173 |
    | 1024 | 360.89, 379.75, 398.22 | 782, 4912, 9392 / 41483 | 383879424 | 8132 |
    | 2048 | 436.82, 444.93, 451.12 | 0, 831, 1951 / 23275 | 658525696 | 8049 |
    | 4096 | 493.74, 496.04, 496.86 | 0, 0, 280 / 12332 | 1207818240 | 7884 |

    4096 led each repetition, 2.43× cold, 1.23× median, 1.21×
    last vs 128, while losing 320 frames. At 512 and 1024 repeats
    lagged 128. Workspace and frame budgets varied with width. No
    steady-state or concurrency conclusion. No mutation, speed-only
    experiment. Keep the default pending full-model split equality,
    quality, decode and end-to-end TTFT on the optimized route.

- **Decode.** Every per-(B, T) shape is captured as a graph at startup (L22). Each chain is PDL. The expert stream runs
  the routed branch from the block input (D10). Miss service follows Flash-Next's multiplicity planner with its
  link-price floor. Calibrated expert order and `.expert-state` give the warm start.
- **Prefill.**
  - Default chunk 16,384 on the offloaded configuration (the `qwen4` offloaded default), fitted to the expert-cache
    lend.
  - At most two prompt calls in flight with no sync between chunks (the 35B's `9a054c32c` lesson).
  - Prefill groups for prompts admitted together.
  - The wide expert route streams uncached experts with CPU assist under the link-price rule.
  - The GDP chunked route keeps call starts on the 16-token grid.
  - **Span and tile (adopted from §24.2 item 1 and §25.1 item 3; the wide call stays the incumbent until measured).**
    - A memory-bounded logical span (4K-16K) is walked layer by layer in 2K kernel tiles, reusing each layer's missing
      experts across the span and overlapping transfers under bounded bank leases. The span's saved residuals, offset
      tables, in-flight copies and the decode cache frames it takes are charged to the one planner (§7.1), and the span
      shrinks under memory pressure.
    - A tile is not a commit point. Residual backing, expert slots and candidate KV and index pages are leased to the
      span until all its producer fences complete.
    - An admitted decode is served within a declared quantum: the span finishes a bounded step, or abandons to the last
      all-layer frontier with its in-flight writes quarantined until drained. A prefix whose upper layers are
      unfinished is never published.
    - Span size is capped by concurrent decode p95 as well as by VRAM and transfer reuse; a smaller-span fallback stays
      even where the large span wins average prompt throughput.
    - Before timing, fix the decode service budget and compare 4K, 8K and 16K spans with the existing wide
      call at matched frame counts. Measure H2D bytes per layer, bank reuse, peak VRAM, pp4K/16K/64K,
      concurrent decode p95/p99 stalls, admission latency and rolled-back work. Include a decode arriving
      just after a span starts. Check whole against split outputs and state, a partial tile, image boundaries,
      cancellation before and after each fence, and a stalled CPU expert job.
    - This separates the chunk-versus-frames trade-off Flash-Next measured (its design, "Prefill chunk versus
      decode"). NInfer-all's executor is the reference design, not its residual type, size or bank count.

---

## 12. Speculation (D11)

- **Claimed (2026-12-19, Codex)** — Sampled MTP proposals.
  Extend sparse rejection verification to the unpadded
  262,144-token target. Draw a short ranked law and preserve
  its mass on global token IDs through verification. Start
  with bounded top-k and cover full support separately.
  Keep reproducible, masked and observation routes on the
  existing target sampler. Test accepted and rejected drafts,
  varying support including target-only IDs, penalty counts
  and position keys. Measure real acceptance, cost and
  distribution before considering automatic use.

- **Built (2026-12-19, Codex)** — `29424205a`, claim
  `e2c3c8f12`. `include/infernix/ops/speculative_round.h`,
  `src/ops/wrapper/speculative_round.cpp` and
  `tests/ops/test_speculative_round.cpp`. Registered the
  existing chain verifier for an unpadded 262144-token target,
  including workspace queries. Kept the separate tree domain.
  - RTX 5090, Windows Release, CUDA 13.4. First
    `build_native_target.bat infernix_speculative_round_test`
    failed before compilation (CTest name). Read
    `build-windows/tests/CTestTestfile.cmake` and ran
    `build_native_target.bat infernix_ops_sampling_test`, pass.
    `infernix_ops_sampling_test speculative_round --unpadded`
    and `infernix_ops_sampling_test speculative_round --fp32-logits --unpadded`
    passed, zero failures on each including normalized FP32
    proposal mass, mapped and unmapped draws, fillers, tiny
    temperatures, underflow and frequency checks. Independent
    host oracle for greedy, sampled token and block verification
    at (K,B) = (1,8), (2,5), (3,4), (7,2), (7,1), (15,1),
    (63,1). Included corrections outside the proposal, masks
    reaching the final two token IDs and repeated history.
    Changed the query domain to 262143, correctly refused.
    `infernix_ops_sampling_test speculative_round --raw-winners`
    passed ten padded regression and poison/control cases.
    No source mutation, model trial or distribution verdict from
    this check. Links, table widths and `git diff --cached --check`
    passed.

- **Built (2026-12-19, Codex)** — `51739a81d` with
  `29424205a`. `src/models/mistral5/program/{chain.cpp,score.cpp,program.h}`,
  `src/runtime/engine/mistral5_instance.cpp`, `include/infernix/types.h`,
  `tests/models/mistral5/test_chain_real.cpp`, `docs/{cli,serving}.md`.
  Explicit `--fast-path sampled-mtp-drafts` samples the four
  leading proposal rows, carrying their actual truncated law as
  16-slot sparse support with zero fillers. Remap before acceptance,
  pack by lane and step, apply penalties to target history and
  verify by rejection. Two 16-word planes per target column,
  including scratch for strided output. Top-k 1–20 at this commit.
  - Windows Release RTX 5090 CUDA 13.4. `build_native_target.bat
    infernix-serve infernix_mistral5_chain_real_test
    infernix_mistral5_prefix_cache_real_test infernix_decode_quality_gen
    infernix_decode_quality_judge infernix-certify infernix_bench
    infernix` passed with C4244 warnings.
    `INFERNIX_TEST_MISTRAL5_INDEXED=<base>/nano-screens-2.infernix
    infernix_mistral5_chain_real_test --sampled` passed on served
    INT8 K2. Checked eight rows per head (17–24 tokens each).
    Penalized greedy and unlimited top-k fallback matched plain.
    Prefill matched, all six bounded sampled histories changed
    per head. Every generated choice was within the independently
    recomputed top nine on the replayed full target including
    the .625 presence and .25 frequency penalties on odd rows.
    Plain planned 7393 frames. Full graph C1 52/128 accepted
    (7091 frames, 4 of 12 MiB graph allowance), indexed eager
    C1 61/115 (7026 frames), screened indexed graph C8 44/91
    (6907 frames, 24 graphs, 76 of 96 MiB). Different histories
    and batching, no head ranking. Disabling MTP or fast paths,
    adding a confidence cut or repeating the flag all refused.
    No injected kernel mutation. Distribution and timing gates
    remain open. Links, tables and `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — `026d54872`,
  `b76fb7f2c`, `105d045a9`. `include/infernix/{types.h,ops/vocabulary_rejection.h}`,
  `src/ops/{basic_sources.cmake,launcher/vocabulary_rejection.cu}`,
  `tests/ops/{tests.cmake,test_vocabulary_rejection.cpp}`,
  `src/models/mistral5/program/{chain,score}.cpp`,
  `tests/models/mistral5/test_chain_real.cpp`, `docs/{cli,serving}.md`,
  `bench/{ops/sampling_select_bench.cu,README.md}`.
  Extend the candidate to top-k zero. Same filtering and
  committed-prefix penalties as plain. Like vocabulary_filter,
  256 threads × four FP32 scores each, FP64 masses. Keep
  off-list mass separate to avoid cancellation, select a tile
  then a token in ID order. Two kernels per unlimited row,
  at most 32768 transient bytes shared with the sampler.
  Raw verification reads the chosen IDs and checks reached
  faults. Plain and reproducible retain Gumbel.
  - Windows RTX 5090 CUDA 13.4 MSVC 14.52 Release.
    `build_native_target.bat infernix-serve infernix_ops_sampling_test
    infernix_sampling_select_bench infernix_mistral5_chain_real_test
    infernix_decode_quality_gen infernix_decode_quality_judge
    infernix-certify infernix_bench infernix` passed with C4244
    conversions. Build stamped `windows-2026.12.15-458-gec20be832-dirty`.
    `infernix_ops_sampling_test vocabulary_rejection` passed every
    draw against an independent dense FP64 host CDF, 8400 IDs.
    First column accepted/rejected/off-list corrections at
    V=1025 K7 202/822/590 and V=262144 K1 0/24/22,
    K3 0/24/16 and K7 0/8/6. Included permuted IDs,
    equal and disjoint laws, removing all candidates or all
    targets, positive infinity, zero proposal mass, 1e−9
    temperature and a tiny off-list residual. Zero temperature
    correctly refused. Input and workspace guards intact.
    `infernix_ops_sampling_test vocabulary_filter` passed
    including ties, nonfinite and nucleus cases.
  - `INFERNIX_TEST_MISTRAL5_INDEXED=<base>/nano-screens-2.infernix
    infernix_mistral5_chain_real_test --sampled` passed. Same K2
    fixture as `51739a81d`, now four bounded and three
    unlimited sampled requests, one greedy. Every prefill
    and greedy control matched. All seven sampled responses
    changed per proposal head. Full target replay checked
    probabilities against the top nine, .005 min-p and .84
    top-p as applicable, plus one untruncated case. Accepted
    bounded and unlimited respectively, C1 full 33/83 and
    26/62, C1 indexed 39/74 and 27/60, C8 screened indexed
    30/64 and 27/51. Same frame counts as the previous test,
    C8 measured graph storage 78 of 96 MiB, previously 76.
  - `infernix_sampling_select_bench --vocabulary-rejection`,
    warmup 20, at least 100 measurements and 500 ms.
    One sequence, K+1 identical filtered target columns
    between methods, T=1. Times in µs (median / minimum / p95).
    Synthetic, excludes filtering, proposal generation and
    final chain acceptance. Rejection slower on all eight
    medians and tails, especially the dense case.

  | Live IDs | K | Gumbel | Rejection | Δ median |
  |---|---|---|---|---|
  | 128 | 1 | 14.59 / 10.94 / 16.15 | 17.44 / 16.27 / 20.16 | +2.85 |
  | 128 | 2 | 14.93 / 11.10 / 16.58 | 17.80 / 16.53 / 20.83 | +2.87 |
  | 128 | 3 | 17.53 / 12.45 / 19.16 | 19.44 / 18.49 / 22.91 | +1.91 |
  | 128 | 7 | 16.60 / 16.51 / 18.22 | 21.70 / 20.70 / 23.58 | +5.10 |
  | 262144 | 1 | 14.46 / 10.64 / 17.40 | 39.48 / 39.11 / 40.63 | +25.02 |
  | 262144 | 2 | 14.85 / 10.80 / 18.94 | 45.68 / 45.29 / 46.72 | +30.83 |
  | 262144 | 3 | 16.12 / 11.87 / 20.46 | 55.90 / 55.52 / 56.62 | +39.78 |
  | 262144 | 7 | 18.19 / 14.81 / 22.13 | 88.98 / 88.37 / 91.97 | +70.79 |

  - No injected source mutation. No automatic selection.
    Distribution, net speed, register use and spill checks
    pending. Links, table widths and `git diff --cached --check`
    passed.

- **Built (2026-12-19, Codex)** — `c83cadb4c`.
  `tools/bench/mistral5_drafting.py`,
  `tests/models/mistral5/test_acceptance.py`, `bench/README.md`.
  Added `--sampled-abba K` to compare screened greedy and
  sampled proposals under the same sampled target and fresh
  calibrated starts. Verify the selected head and sampler.
  Pair by prompt, phase and input length. Report changed IDs
  and finish reasons. Use per-interval costs for pairwise
  decode comparisons and total intervals over total seconds
  for pooled rates.
  - Windows Python 3.11.15 CPU, GPU hidden. `python -B -m
    py_compile` on both Python files, `python -B -m
    tools.bench.mistral5_drafting --help` and `python -B -m
    pytest -p no:cacheprovider -q tests/models/mistral5/test_acceptance.py
    --tb=short` passed (three tests, 13 subtests). Shortening
    a response improved wall time but correctly worsened its
    decode cost in the fixture. A changed input length was
    rejected. Updated three §16 rows. Live timing and IQS
    checks pending. Links, tables and `git diff --cached --check`
    passed.

- **Built (2026-12-19, Codex)** — Unlimited K1 distribution
  check of `026d54872` and `b76fb7f2c` with `ed4e0326a`.
  Windows RTX 5090 CUDA 13.4 Release, server binary from the
  `ae1ff5603` build. Python 3.11.15, OpenBLAS one thread.
  `python -B -m tools.quality.iqs_e2e specdist --serve
  infernix-serve.exe --artifact nano-screens-2.infernix
  --mistral5 --out quality-01/iqs-specdist-top0-k1-1.json
  --samples 400` with each of `--max-context 1024 --kv-capacity
  auto --prefill-chunk 512 --weights served --kv-dtype int8
  --expert-state off --top-k 0` as individual `--server-arg=...`
  tokens and `--spec mtp --draft-tokens 1 --lm-head-draft
  --fast-path sampled-mtp-drafts` as individual `--spec-arg=...`
  tokens. Control `--spec off`.
  - Passed in 158.4 s. C8, independent seeds, four prompts ×
    400 four-token draws per arm. Recorded 1611 proposals on
    the trial and zero on the control. Reasoning plus answer
    permutation p-values .679432, .018998, .896310, .859614
    for 7,7,8,6 degrees of freedom. All above .00025, none
    inconclusive. No mutation of the distributions or pass
    thresholds. This does not test bounded top-k, other
    depths, long histories, model drift or whole-model speed.
    No registration. Links, tables and `git diff --cached --check`
    passed.

- **Claimed (2026-12-19, Codex)** — Real MTP verification
  for IQS teacher-forced decode. A single allowed token with
  requested logit observations is a known draw. Compare these
  targets to the actual proposals. Record only the reached,
  committed observations, including the first correction or bonus.
  Retain ordinary sampling for general masks. Check every logit
  against plain on the same history and require actual speculative
  rounds and a nonzero acceptance count on a predictable suffix.
  Make the certification tool record which proposal head ran,
  including a full-head control for artifacts without a shortlist.

- **Built (2026-12-19, Codex)** — `658b00df6` (claim
  `854bce517`). `src/models/mistral5/program/{program.h,
  lanes.cpp,generation.cpp,chain.cpp}` and
  `tests/models/mistral5/test_chain_real.cpp`,
  `apps/certify/main.cpp`, `tools/quality/iqs.py`,
  `tests/quality/test_iqs.py`, `docs/maintainer/model-quality.md`.
  Verify singleton observed targets against real drafts. Publish
  the reached observations in commit order. Use plain decode
  for general constraints and masks. Preserve the target logits
  before applying the singleton. IQS records the resolved draft
  head and screen and refuses to combine different arms. Full
  head available via `--no-lm-head-draft`.
  - Windows Python 3.11 `-B -m py_compile tools/quality/iqs.py
    tests/quality/test_iqs.py` and `-B -m pytest -q -p no:cacheprovider
    tests/quality/test_iqs.py -k 'test_parts_that_ran_another_execution_path_are_not_one_arm
    or test_nano_parts_require_matching_weights_and_expert_inputs'
    --tb=short` passed, 2 tests, 39 deselected. Includes
    mismatched effective head, screen and weight metadata.
  - Windows RTX 5090 MSVC CUDA 13.4 Release, build as in
    §11 staging-chat-1. `INFERNIX_TEST_MISTRAL5_FULL=<full>
    infernix_mistral5_generation_real_test` passed, including
    slot reuse, failed rows, grammar, cancellation, concurrent
    sampling, constrained draws, eight-lane FP8, forcing and
    readout. `infernix-certify decode <file> --corpus
    eval/corpora/iqs-1/manifest.json --windows 0 --reference
    main0.ref --weights served --kv-dtype int8 --prefill-chunk
    512 --out forced-<arm>-1`. Plain <full>, then `--spec mtp
    --draft-tokens 1` on <full>, same with `--concurrency 2
    --no-lm-head-draft`, and C1 auto head on nano-indexed-1.infernix.
    All passed, 0 nonfinite. 0/0, 73/176, 73/175, 72/177
    accepted/offered with no screen. Reported seconds including
    load 23.378/23.774/23.732/23.985. PowerShell Get-FileHash
    SHA256 on plain and MTP, Get-Content and SequenceEqual on
    all four positions CSVs identical, 256 rows each. C2 is
    the lane limit. No paired throughput claim.
  - `INFERNIX_TEST_MISTRAL5_INDEXED=nano-indexed-1.infernix
    infernix_mistral5_chain_real_test --indexed` initially
    failed the combined verification and count assertion on
    the observed 16-ID continuation with ID 10 incremented.
    Keep that history. Also increment positions 9 through 12
    to include a non-bonus position. Require actual rounds and
    exact observations on both, both matches and corrections
    on at least one. Rebuilt with `build_native_target.bat infernix-serve
    infernix-certify infernix_bench infernix_bench_support_test
    infernix_ops_offloaded_moe_test infernix_mistral5_prefill_real_test
    infernix_mistral5_chain_real_test infernix_mistral5_logits_real_test`.
    Rerun passed. The first history actually accepted 7/7
    (no correction). The second accepted 4/10. Same counts
    with and without full capture. All 16 rows equal to plain
    per history for token, mass, log mass, probabilities, top
    and four observed log probabilities, plus all 262144 logits
    when requested. K3 confidence and eight-lane K2 tests also
    passed. No new injected faults or full-corpus qualification.
    Links, tables and `git diff --cached --check` passed.

- **Claimed (2026-12-18, Codex)** — Implement the explicit
  `--spec-min-p` cut for one-request greedy MTP proposals.
  Stop before the first draft below the threshold and use the actual
  reduced width for verification and state replay. Check all-cut,
  no-cut and partial cases with eager and captured targets. Keep the
  existing combined graph when the cut is disabled.

- **Built (2026-12-18, Codex)** — `a0455af36`. Explicit single
  request MTP min-p with a greedy proposal and independent target
  sampling. One FP32 probability, reduction workspace and one host
  synchronization per attempted proposal when enabled. Cut before
  the first failure. Verify only the remaining width, or call plain
  decode when empty. Zero retains the combined graph. Multi-row
  calls retain the fixed depth. No automatic confidence policy.
  - Files `src/models/mistral5/program/{program.h,chain.cpp,
    generation.cpp,score.cpp}`, `src/runtime/{contract/option_table,
    engine/mistral5_instance}.cpp`, `tests/{fixtures/option_matrix.golden.txt,
    test_launcher.cpp,ops/test_argmax.cpp,models/mistral5/{tests.cmake,
    test_chain_real.cpp}}`, `docs/{cli,serving}.md` including §9.8
    calibrated fill. RTX 5090 i9-13900K, Windows MSVC Release
    CUDA 13.4, `build_native_target.bat infernix-certify infernix-serve
    infernix_mistral5_chain_real_test infernix_ops_sampling_test
    infernix_mistral5_tier_real_test infernix_expert_landing_test
    infernix_option_matrix_test infernix_launcher_test
    infernix_serve_options_test` passed. `infernix_option_matrix_test`,
    `infernix_launcher_test`, `infernix_serve_options_test`,
    `infernix_ops_sampling_test argmax` passed, including 262144
    logits against the probability oracle. Tier tests in §9.8.
  - `INFERNIX_TEST_MISTRAL5_FULL=<full> INFERNIX_TEST_MISTRAL5_GATE=1
    infernix_mistral5_chain_real_test` passed. K3 D4 FP32, context
    128, chunk 13. Graph p0 offered 268, accepted 56, ordinary 3.
    Graph and eager p.5 both 143/46/47. Eager p1 0/0/154. Ten
    requests per profile matched plain IDs and stops (greedy, preset,
    top-k, full, penalties, context ends, token stops, constrained).
    No occupied KV left. Negative, >1 and NaN thresholds refused.
    No injected source mutation. No speed claim, sampled proposals,
    screens or trees here. `git diff --cached --check`, links and
    table widths passed.

- **Built (2026-12-19, Codex)** — `2311d8448`,
  `tools/bench/mistral5_drafting.py`. Add explicit weights, fresh
  calibrated starts across depths and an optional min-p cut. Validate
  the effective draft backend and window. Windows Python 3.11.15
  `-B -m py_compile tools/bench/mistral5_drafting.py` and `-B -m
  tools.bench.mistral5_drafting --help` passed. Adding
  `--artifact x --serve y --out z --spec-min-p nan` without help
  returned exit 2 as expected. `git diff --cached --check`, links
  and table widths passed.
  - §14.1's `f67f30f8f` Release server, RTX 5090, i9-13900K,
    CUDA 13.4. Python 3.11 `-B -m tools.bench.mistral5_drafting
    --artifact <full> --serve <Release/infernix-serve.exe>
    --out served-depth-1 --max-depth 3 --seeded --weights served
    --sample`, then `compare` and pooled timings on the JSON. C1
    context 1024, INT8 KV, chunk 512, FP32 logits, graphs, no
    prefix reuse, seed 9017, top-k 0, min-p .005, 128 output limit.
    Eight decode-4m chat prompts twice. Sequential fresh servers
    K0/1/2/3. All 48 drafted token sequences and stops matched their
    controls, 960 decode intervals per pass. GPU weights K0
    6.70 GiB then 7.62 GiB, host 46.12 GiB, frames
    7356/7055/7054/7053 seeded 3678/3528/3527/3527.
  - K0/1/2/3 ready 13.42/13.20/13.29/13.23 s, ready plus
    request walls 34.30/32.60/33.06/34.53 s, first TTFT
    474.18/489.21/497.03/501.32 ms. Combined mean TTFT
    359.55/371.77/368.09/366.84 ms, prefill 406.33/392.84/
    396.83/398.23 tok/s, decode **127.66/143.34/138.88/124.52**
    tok/s. First/repeat decode 125.54/129.85, 137.43/149.79,
    132.33/146.11, 118.12/131.65. Accepted each pass
    376/565, 475/933, 504/1298 for K1/2/3.
  - Faster pairs out of 16 vs K0 (worst change) K1/2/3. TTFT
    1 (+8.93%), 3 (+9.89%), 5 (+11.22%). Prefill 1 (−8.15%),
    3 (−9.04%), 5 (−10.10%). Decode 15 (−2.10%), 12 (−16.44%),
    7 (−29.65%). Wall 14 (+2.46%), 12 (+15.10%), 8 (+30.92%).
    Pick K1 for this single-lane served profile. It traded prompt
    latency for decode and total time. This run does not compare
    quality, a different head, a confidence cut, longer prompts,
    other lanes or K4–7.

- **Built (2026-12-18, Codex)** — Trial `7b691390c` on
  `08de01cc9`, **rejected**. No retained production change.
  `src/models/mistral5/program/{generation.cpp,chain.cpp,score.cpp}`.
  Added draft-draw positions beside predecessor slots and captured
  Gumbel draws on the proposal logits with the target's seed,
  temperature and produced position. Untruncated on full-domain
  requests. Target retained all filters, exclusions and penalties.
  Removed the trial hunks after hash checks. Windows RTX 5090
  CUDA 13.4.92 MSVC Release. Build as at `8826ab9f9` in §14.4.
  With the full model and variables from `08de01cc9` in §15,
  passed
  ```powershell
  .\build-windows\tests\Release\infernix_mistral5_chain_real_test.exe
  & $py -B -m tools.bench.mistral5_drafting --sample --serve "$PWD\build-windows\apps\Release\infernix-serve.exe" --artifact $env:INFERNIX_TEST_MISTRAL5_FULL --out "$base\sampler-2" --max-depth 2
  & $py -B -m tools.bench.mistral5_drafting --serve "$PWD\build-windows\apps\Release\infernix-serve.exe" --artifact $env:INFERNIX_TEST_MISTRAL5_FULL --out "$base\coupled-greedy-1" --max-depth 1
  ```
  C8 K1/3/7 102/147, 146/280, 147/503 accepted. K7 captured
  244 MiB vs 242 earlier (256 reserved). Same ID, termination,
  forced fallback, injected nonfinite, retry and cancellation
  checks passed. Venv `python.exe -B -` with the benchmark's
  `compare` on paired JSON reports, all IDs and finish reasons
  unchanged. Same §15 sample. Aggregates first/repeat, old→trial.

  | K | Accepted per pass | TTFT ms | Prefill tok/s | Decode tok/s | HTTP seconds |
  | --- | --- | --- | --- | --- | --- |
  | 0 | – | 302.39/289.11→302.48/288.60 | 483.48/506.29→483.34/506.86 | 133.41/138.94→134.16/139.09 | 10.067/9.642→10.017/9.620 |
  | 1 | 403/593→399/598 | 316.42/297.25→322.12/298.68 | 461.86/491.90→453.68/489.68 | 136.24/149.57→133.63/147.07 | 10.031/9.178→10.199/9.326 |
  | 2 | 506/980→501/991 | 314.70/289.43→313.95/290.86 | 464.35/505.67→466.66/502.87 | 124.38/139.43→122.04/136.35 | 10.709/9.629→10.862/9.786 |

  K0/1/2 won decode 11/1/3 of 16, worst −0.30/−3.57/−5.06%.
  Wall wins 11/2/4, worst +0.93/+4.73/+5.86%. TTFT wins 9/1/8,
  worst +1.27/+6.06/+1.19%. Prefill wins 9/1/8, worst
  −1.24/−5.73/−1.49%. Combined K1 142.60→140.03, K2
  131.48→128.80. The separate greedy control vs cold
  `seed-paired-1` predates the extra sampler scratch in the baseline.
  K0 decode first/repeat 132.98/138.52→133.59/139.35, K1
  135.15/150.16→135.01/149.80. K1 won decode 4/16 (worst
  −0.83%) and wall 5/16 (worst +2.69%), TTFT and prefill each
  8/16 (worst +0.85% and −0.94%). Same 407/595 accepted.
  No speed gain to justify this proposal rule. Retain greedy
  proposals with the full-domain sampled target.
- **Built (2026-12-18, Codex)** — `b0eb7ab98`, claim `b3cc3012f`.
  `src/models/mistral5/program/{program.h,score.cpp,generation.cpp,chain.cpp}`,
  `src/runtime/engine/mistral5_instance.cpp`, `docs/cli.md`. Capture
  proposals through target verification together. Append fixed-address
  proposal slots and positions after the target entries, retaining
  the C1 identity table only without prefix sharing. Batched carry
  gather, route landing, sampling and commit remain outside the graph.
  - Windows RTX 5090 sm_120a CUDA 13.4.92 MSVC Release. Same full
    artifact and environment as `71821410a` below. Passed
    `build_native_target.bat infernix_mistral5_chain_real_test infernix_mistral5_prefix_cache_real_test infernix_mistral5_prefill_real_test infernix-serve infernix infernix_bench`,
    then each named test executable under `build-windows\tests\Release`
    without arguments. C8 K1/K3/K7 had 9/5/4 eight-lane rounds,
    99/149, 140/280 and 141/453 accepted, 7830/7803/422 frames,
    40/0/242 MiB measured versus 64/0/256 reserved (K3 eager).
    K7 up 24 MiB from target-only capture. Greedy and penalized
    sampling matched plain, forced tokens fell back, nonfinite fault
    caught and retry clean, cancellation and sibling isolation passed.
    C2 K3 16/32 MiB. Prefix tests reused 2122/2314 tokens plain/MTP,
    refused wrong weights, shrank and regrew RAM, restored 389 from
    SSD with one promotion and zero failures, seeded hits 3905/3905
    vs 0/3905 after invalidation. No source mutation.
  - Eager→captured prefill, TTFT s / tok/s at cold 2047 then 4096
    with expert reuse, K0 2.53618/807.53→2.49755/820.00 and
    2.62108/1565.09→2.59729/1579.36, K1 2.49885/819.55→2.49472/820.92
    and 2.63867/1555.14→2.64315/1552.25. Same frames, graph
    bytes and hits as below. All compared logits and 31 continuation
    IDs identical through sparse activation, K1 accepted 9/20 each.
  - Repeated the `tools.bench.mistral5_drafting --compare-graphs`
    command below changing only `graph-paired-1` to `graph-paired-2`.
    Same 8 inputs × 2 passes × 4 depths × eager/graph. Passed all
    IDs and finish reasons (128 responses), same-depth draft and
    accept counts. Windows venv `python.exe -B -` using the module's
    `compare` over both directories' `{eager-,}k{0,1,2,3}.json`,
    same metrics as below. First summary attempt exhausted the
    generator before min/max, corrected by materializing both rows.
    Same graph frame counts as before, 2/4/6/8 MiB measured.

  | K / pass | Mean TTFT ms eager→graph | Prefill tok/s eager→graph | Decode tok/s eager→graph | HTTP s eager→graph | Accepted |
  | --- | --- | --- | --- | --- | --- |
  | 0 first | 298.60→298.09 | 489.75→490.36 | 102.53→133.21 | 12.330→10.019 | – |
  | 0 repeat | 282.53→282.76 | 517.58→517.30 | 106.64→138.36 | 11.809→9.649 | – |
  | 1 first | 310.06→310.76 | 471.79→470.64 | 114.23→135.21 | 11.403→10.024 | 407/595 |
  | 1 repeat | 289.74→289.15 | 504.92→505.60 | 124.75→150.53 | 10.485→9.137 | 407/595 |
  | 2 first | 306.31→305.75 | 477.50→478.04 | 108.54→124.21 | 11.819→10.650 | 507/980 |
  | 2 repeat | 282.74→284.37 | 517.28→514.43 | 120.15→139.80 | 10.740→9.563 | 507/980 |
  | 3 first | 308.38→308.16 | 473.86→474.28 | 94.93→109.30 | 13.191→11.804 | 541/1351 |
  | 3 repeat | 283.07→283.21 | 516.49→516.84 | 105.80→123.65 | 11.875→10.491 | 541/1351 |

  Graphs beat eager on 64/64 decode and wall pairs (decode
  1.073–1.390×). TTFT won 32/64, worst +1.71%, prefill 31/64,
  worst −1.67%. Compared to the previous **target-only** graphs,
  K1/K2/K3 aggregate decode 139.34→142.46, 127.71→131.55 and
  112.57→116.03, all 48 pairs faster (+0.52–4.55%). HTTP seconds
  19.426→19.161, 20.685→20.213 and 22.852→22.294. Wall wins
  15/16, 16/16 and 15/16, losses up to 0.67%. TTFT and prefill
  each won 19/48 (worst +1.43%, −1.38%). K0 control 135.52→135.73
  and 19.664→19.668, 10/16 decode and 9/16 wall wins, worst
  −0.65% and +2.18%. Separate runs, no causal claim for small shifts.
  Against this build's K0, K1/K2/K3 won decode 11/5/4 and wall
  10/5/5 of 16, worst decode losses 8.01/19.79/35.87%, wall
  increases 7.78/16.31/36.44%. K1 won TTFT and prefill only 2/16,
  worst +7.97% and −7.24%. Retain K1 in the measured auto profile.
  No multi-user speed, long generation or quality extrapolation.

- **Built (2026-12-18, Codex)** — `71821410a`, claim `568c0f3e9`.
  `src/models/mistral5/program/{program.h,transactions.h,score.cpp,lanes.cpp,generation.cpp,chain.cpp,state.h,state.cpp}`,
  `src/models/mistral5/execution/sparse_mqa.cpp`,
  `src/runtime/engine/mistral5_instance.cpp`,
  `tests/models/mistral5/test_chain_real.cpp`,
  `tests/fixtures/option_matrix.golden.txt` and `docs/{cli,serving}.md`.
  Explicit chain MTP on up to eight lanes. Each lane owns its quota,
  logical page frontier, predecessor hidden, penalty counts and replay
  destination. Compact proposal columns are transposed for verification.
  Eligibility and available depth are batch-wide. The sparse mixer
  partitions wide verification calls by complete rows. Rejected history
  is overwritten before reuse, failed rows fold zero. Automatic MTP
  still restricted to C1 Q2 default INT8.
  - Shared Windows RTX 5090 sm_120a, CUDA 13.4.92, MSVC Release, full
    Nano artifact. First §13 suite failed both multi-lane tests with
    a slice out of bounds. The packed draft buffer had shape [K,B]
    but its first dimension was sliced to K×B. Made it a contiguous
    vector with the same byte count, viewed at the active shape.
    Rebuilt with §9.9's MX repeat command and reran
    `build-windows\tests\Release\infernix_mistral5_chain_real_test.exe`
    with `INFERNIX_TEST_MISTRAL5_FULL` as in §11. Passed, including
    automatic INT8 K1 and one-lane depths 1,3,7. Prompt lengths
    1/61/125/15 sampled/15 penalized/15 forced/61 stopped gave
    4/16,10/10,1/1,7/14,4/16,0/0,2/2 accepted/drafted for K1,
    5/42,14/19,2/2,8/37,4/47,0/0,3/3 for K3 and
    5/89,14/38,2/2,8/81,4/100,0/0,3/7 for K7.
  - Nine jobs competing for nine paired pages, lengths 6–67, eight
    rows active together. Greedy and sampled IDs and finish reasons
    matched plain serial controls. BF16 K1 captured 9 eight-row
    batches, 99/149 proposals accepted and 7830 frames. INT8 K3 eager
    5 batches, 140/280, 7803 frames. FP8 K7 captured 4 batches,
    141/453, 422 frames under headroom pressure, with replacement.
    Shortened one row at a stop, forced a sibling, cancelled another
    and reused its slot. Nonfinite injection, seeded penalties and
    context clipping passed. Released every page. No direct rejected
    page poisoning, statistical distribution or C8 speed claim.
    Variable per-row depths and trees remain open.

- **Built (2026-12-18, Codex)** — `6bac1afda`, claim
  `3b5ec36ea`. Resolve auto to one draft with a bundled Q2
  MTP, default weights, one lane and INT8 KV. Other automatic
  profiles stay plain. Explicit MTP still supports 1–7. Caps
  respected, depth static, no per-request adaptation yet.
  `src/models/mistral5/load/mtp.{cpp,h}`,
  `src/runtime/engine/{engine.cpp,mistral5_instance.h,mistral5_instance.cpp}`,
  `tests/models/mistral5/{test_chain_real.cpp,test_pair_real.cpp}`,
  `docs/{cli,serving}.md`.
  - Windows RTX 5090, CUDA 13.4.92, MSVC Release, Python 3.11.15.
    §2 full artifact and two-block no-draft pair (§14.4).
    ```powershell
    .\build_native_target.bat infernix_mistral5_pair_real_test infernix_mistral5_chain_real_test infernix infernix-serve infernix_option_matrix_test infernix_engine_options_test infernix_cli_options_test infernix_serve_options_test infernix_bench infernix-perplexity
    foreach ($test in 'option_matrix','engine_options','cli_options','serve_options','mistral5_chain_real') {
        & ".\build-windows\tests\Release\infernix_${test}_test.exe"
    }
    .\build-windows\apps\Release\infernix.exe $env:INFERNIX_TEST_MISTRAL5_FULL --prompt 'Name the capital of France.' --max-context 512 --weights default --kv-dtype int8 --greedy --max-new 32 --reasoning-effort low --thinking-budget 5
    ```
    All passed including golden matrix, fixed-depth conflict
    refusal, two-lane and scoring plain plans, fixed K3 vs
    capped and implicit K1, exact sampled and greedy automatic
    vs off and nonfinite recovery. CLI without --spec selected
    K1 and accepted 6/8 proposals. Owned diff checks passed.
  - Repeated the paired chat command below under `varied-2`
    after Q8 `b551fcde1`. 64/64 matched within build. The
    four explicit settings test the depth choice independently
    of the automatic selector. Same order, prompts and units.

  | Phase, source, offset, prompt tokens | Plain | K1 | K2 | K3 |
  |---|---:|---:|---:|---:|
  | first pg19-00-0 112 | 540.5 / 1089.6 | 540.4 / 1076.3 | 541.4 / 1220.8 | 545.5 / 1532.8 |
  | first pg19-00-4096 115 | 164.4 / 970.7 | 169.6 / 735.5 | 170.4 / 719.9 | 171.8 / 803.2 |
  | first wikitext-00-0 117 | 200.2 / 1155.9 | 210.3 / 1026.6 | 210.1 / 1117.8 | 212.9 / 1302.7 |
  | first wikitext-00-4096 104 | 147.6 / 1022.5 | 160.7 / 919.0 | 158.1 / 982.5 | 157.7 / 1121.2 |
  | first zhwiki-00-0 243 | 387.5 / 1268.3 | 407.7 / 1116.6 | 406.2 / 1159.1 | 406.0 / 1345.4 |
  | first zhwiki-00-4096 238 | 302.5 / 986.5 | 325.1 / 739.4 | 313.8 / 737.8 | 316.6 / 804.5 |
  | first sglang-00-0 114 | 305.5 / 1711.0 | 318.9 / 1705.2 | 309.6 / 1804.9 | 312.8 / 2034.2 |
  | first sglang-00-4096 121 | 329.6 / 1389.7 | 346.1 / 1394.4 | 337.9 / 1466.8 | 334.5 / 1606.7 |
  | repeat pg19-00-0 112 | 283.5 / 1171.1 | 282.7 / 1113.8 | 266.6 / 1227.7 | 260.4 / 1455.5 |
  | repeat pg19-00-4096 115 | 214.1 / 1007.2 | 210.8 / 740.1 | 209.0 / 728.4 | 207.8 / 803.8 |
  | repeat wikitext-00-0 117 | 244.5 / 1131.3 | 248.3 / 999.4 | 243.9 / 1058.8 | 245.3 / 1231.1 |
  | repeat wikitext-00-4096 104 | 174.9 / 1018.3 | 186.8 / 874.5 | 180.6 / 942.4 | 181.8 / 1078.3 |
  | repeat zhwiki-00-0 243 | 391.9 / 1115.7 | 407.2 / 894.2 | 396.2 / 877.1 | 399.3 / 1017.9 |
  | repeat zhwiki-00-4096 238 | 310.7 / 977.5 | 327.0 / 716.3 | 320.1 / 716.4 | 322.8 / 772.4 |
  | repeat sglang-00-0 114 | 305.8 / 1533.5 | 318.2 / 1449.5 | 311.6 / 1502.2 | 310.6 / 1690.5 |
  | repeat sglang-00-4096 121 | 325.6 / 1311.7 | 333.2 / 1211.4 | 332.8 / 1264.7 | 330.2 / 1387.8 |

  - First and repeated decode tok/s, wall s. K0 105.90/109.65,
    12.043/11.526. K1 116.61/127.01, 11.220/10.358, accepted
    407/595. K2 110.32/122.15, 11.686/10.598, 507/980. K3
    96.30/107.66, 13.069/11.704, 541/1351. K1/K2/K3 slower
    than K0 on 1/4/11 requests by wall and by decode time,
    worst wall +1.25/+7.05/+26.24%, worst decode time
    +0.34/+12.04/+40.68%. Prompt slower on 13/13/14, worst
    +8.84/+7.10/+6.80%. K1 traded mean prompt 297→310 ms
    and 281→289 ms for the best pooled decode and wall.
  - Python JSON comparison by phase and prompt against
    `varied-1`. **Six of eight completions changed across
    builds**, first different zero-based indices 30/86/16/53/
    same/same/16/20 in table order. Each build repeated exactly.
    All 64 prompt times fell 1.95–14.11%. Pooled decode times
    fell 2.05–3.48%, but 1/4/6/8 requests by depth slowed,
    worst +0.09/8.17/12.56/15.01%. Wall slower on 0/2/3/3
    requests, worst +9.88%. These cross-build times include
    changed output histories and acceptance. They do not isolate
    Q8 time. No semantic judgement of changed responses, sampled
    speed or guarantee that drafting wins on short outputs.

- **Built (2026-12-18, Codex)** — `15b6f1bba`, claim
  `135bec851`, verification landing check `7f255be83`.
  `tools/bench/mistral5_drafting.py`, `bench/README.md`,
  `tests/models/mistral5/test_chain_real.cpp`. The first K1
  request must adopt more records than all its prefill lookups
  combined. This guards against crediting prefill work when no
  verification records landed.
  - Windows RTX 5090, CUDA 13.4.92, Release MSVC, Python 3.11.15,
    after `dbe8f538c`, before any Q8 reduction change. §2 full
    artifact. Passed owned diff checks and these commands.
    ```powershell
    .\build_native_target.bat infernix_mistral5_chain_real_test infernix-serve infernix-perplexity
    .\build-windows\tests\Release\infernix_mistral5_chain_real_test.exe
    & $py -m py_compile tools/bench/mistral5_drafting.py
    & $py -B -m tools.bench.mistral5_drafting --serve .\build-windows\apps\Release\infernix-serve.exe --artifact $env:INFERNIX_TEST_MISTRAL5_FULL --out "$base\varied-1"
    ```
    All 21 greedy and sampled cases passed including the stronger
    assertion, injection and recovery. Python `-B -` calling
    `prompts` and `compare` checked eight distinct excerpts, 3
    intervals / 30 ms = 100 tok/s and 150 ms mean prompt. Removing,
    swapping, changing one ID or changing termination was rejected.
  - Four fresh single-lane servers, depths 0 through 3 in order.
    Default weights, Q2 draft, full head, INT8 KV, context 1024,
    chunk 512, no prefix reuse, low reasoning budget 5. Two
    320-character excerpts per decode-4m domain at offsets 0 and
    4096. Only the initial request of each server starts cold.
    64/64 requests agreed in IDs and finish, 128 outputs each.
    Prompt including first token / 127 decode intervals in ms,
    from JSON timings. One observation per cell.

  | Phase, source, offset, prompt tokens | Plain | K1 | K2 | K3 |
  |---|---:|---:|---:|---:|
  | first pg19-00-0 112 | 552.0 / 1108.9 | 551.8 / 995.0 | 552.2 / 1084.6 | 558.6 / 1332.8 |
  | first pg19-00-4096 115 | 189.3 / 1005.0 | 195.9 / 796.8 | 195.9 / 791.2 | 200.1 / 878.1 |
  | first wikitext-00-0 117 | 219.9 / 1192.2 | 231.6 / 1100.5 | 231.2 / 1198.2 | 233.2 / 1407.9 |
  | first wikitext-00-4096 104 | 171.4 / 1077.5 | 185.5 / 924.3 | 181.8 / 947.3 | 181.8 / 1093.1 |
  | first zhwiki-00-0 243 | 421.7 / 1278.7 | 442.7 / 1102.2 | 440.2 / 1172.5 | 439.7 / 1341.5 |
  | first zhwiki-00-4096 238 | 340.5 / 1007.0 | 360.8 / 740.5 | 348.9 / 716.3 | 354.8 / 810.3 |
  | first sglang-00-0 114 | 322.1 / 1709.5 | 335.4 / 1735.0 | 326.3 / 1811.3 | 328.9 / 2031.5 |
  | first sglang-00-4096 121 | 349.6 / 1446.7 | 361.3 / 1501.1 | 353.2 / 1686.8 | 353.6 / 2012.1 |
  | repeat pg19-00-0 112 | 308.0 / 1204.4 | 304.4 / 1040.8 | 294.0 / 1098.5 | 293.0 / 1277.3 |
  | repeat pg19-00-4096 115 | 245.0 / 1055.0 | 241.0 / 817.1 | 235.3 / 812.6 | 234.5 / 882.1 |
  | repeat wikitext-00-0 117 | 262.2 / 1181.2 | 269.1 / 1074.5 | 262.2 / 1151.9 | 261.5 / 1356.6 |
  | repeat wikitext-00-4096 104 | 193.6 / 1081.5 | 205.8 / 900.1 | 202.3 / 936.7 | 203.3 / 1067.1 |
  | repeat zhwiki-00-0 243 | 426.8 / 1139.2 | 439.8 / 891.9 | 434.0 / 912.0 | 434.0 / 1024.7 |
  | repeat zhwiki-00-4096 238 | 349.7 / 990.1 | 363.6 / 719.5 | 359.9 / 700.7 | 360.4 / 767.7 |
  | repeat sglang-00-0 114 | 323.4 / 1570.4 | 336.2 / 1499.9 | 326.5 / 1519.5 | 326.8 / 1686.9 |
  | repeat sglang-00-4096 121 | 345.3 / 1375.5 | 356.6 / 1319.5 | 350.2 / 1480.7 | 347.4 / 1714.8 |

  - Total intervals / summed decode seconds, first and repeat
    tok/s, then sequential client seconds including prompt.
    K0 103.41/105.86 and 12.412/12.071, K1 114.22/122.95 and
    11.606/10.831, K2 107.99/117.97 and 12.077/11.142, K3
    93.15/103.91 and 13.602/12.273. Accepted per pass 411/593,
    510/979, 542/1353. K1 won on aggregate. Relative to K0 its
    decode rate ranged −3.6 to +37.6%, K2 −14.2 to +41.3%,
    K3 −28.1 to +29.0%. Slower decode on 2/4/10 of 16 requests
    respectively. Wall slower on 2/4/11, worst +4.71/13.57/32.75%.
    Prompt slower on 13/14/13, worst +8.23/6.09/6.06%.
    Mean prompt ms K0 320.81/306.75 vs K1 333.12/314.56,
    K2 328.71/308.04, K3 331.32/307.63. No sampled throughput,
    high concurrency or statistically independent repeats.

- **Built (2026-12-18, Codex)** — Reran the §12 chain gate and
  K0/K1 pilot after `24d606f01` and `c8fe0ac0f`, before landing.
  Same 5090 and §9.5 build, `infernix_mistral5_chain_real_test.exe`
  with §2 full artifact, then the depth sweep command below for
  0,1 with output `chain-2-k$depth.json`. All passed, including
  the three deliberately nonfinite requests and clean retries.
  Acceptance 59/69 for every K1 timing repetition. Same interval
  hits, routes and frame counts as before. Prompt/decode tok/s
  and wall seconds on the same pp128+tg128 history, run order.
  - K0 272.69/353.37/414.68 prompt, 108.58/134.04/145.05 decode,
    1.654/1.322/1.195 s. K1 225.59/299.20/360.37 prompt,
    109.68/159.42/192.81 decode, 1.743/1.238/1.026 s.
    Both improved each rate vs their own §12 baselines. K1 vs K0
    here improved median decode 18.9% but cost 15.3% median prompt,
    with the first complete request 5.4% slower. No steady-state
    inference or auto selection. No mutation beyond fault coverage.

- **Built (2026-12-18, Codex)** — `be0076926`, benchmark counters `c8904c07c` in `bench/inference/infernix_bench{.cpp,_support.*}`, `bench/README.md`, `tests/test_infernix_bench_support.cpp`. `src/models/mistral5/{sources.cmake,load/trunk.*,program/{chain.cpp,experts.cpp,generation.cpp,lanes.cpp,score.cpp,transactions.h,program.h}}`,
  `src/runtime/{engine/mistral5_instance.cpp,contract/option_table.cpp}`,
  `src/launcher/option_support.cpp`, `tests/{test_launcher.cpp,fixtures/option_matrix.golden.txt,models/mistral5/{tests.cmake,test_chain_real.cpp,test_generation_real.cpp}}`,
  `README.md` and `docs/{cli,launcher,serving}.md`. Single lane,
  fixed K up to seven, device-resident Q2 draft experts and full head.
  History trails trunk by one. Write K/V and FP8 index from the successor
  embedding and verified hidden, carrying the last hidden across chunks.
  Keep only proposal zero's predecessor pair. Recompute accepted later
  pairs with target hiddens. Replay the true GDP prefix, count live
  accesses and settle until the Engine's actual cut. The reusable private
  tail is overwritten before a read. Unbounded sampling and grammar or
  token constraints use plain steps. Ordinary top-k sampling now uses
  Gumbel keys by position, which can change bits across builds.
  - Windows RTX 5090 sm_120a CUDA 13.4.92 MSVC Release under the shared
    protocol. Python 3.11.15 `-B tests/test_launcher_option_coverage.py`
    passed all five. Full artifact as §5.1.
    ```powershell
    build_native_target.bat infernix-launcher infernix infernix-serve infernix_bench infernix_mistral5_generation_real_test infernix_mistral5_chain_real_test infernix_mistral5_pair_real_test infernix_launcher_test infernix_option_matrix_test infernix_bench_support_test
    .\build-windows\tests\Release\infernix_launcher_test.exe
    $env:INFERNIX_UPDATE_GOLDEN='1'
    .\build-windows\tests\Release\infernix_option_matrix_test.exe
    $env:INFERNIX_UPDATE_GOLDEN='0'
    .\build-windows\tests\Release\infernix_option_matrix_test.exe
    .\build-windows\tests\Release\infernix_bench_support_test.exe
    .\build-windows\tests\Release\infernix_mistral5_generation_real_test.exe
    .\build-windows\tests\Release\infernix_mistral5_chain_real_test.exe
    ```
    Initial build, CPU checks and plain test passed. Nine Nano refusal
    messages changed, verified by scoped git diff. This also includes
    the zero cache capacities needed by Serve request logs (§2).
    The chain matched greedy at depth 1, including a boundary, then
    failed seeded sampling with penalties (6/15 drafts accepted).
    Found the plain sampler already increments token counts. Removed
    the duplicate increment in plain commit. Chain acceptance works
    in a copy, so commit still counts its actual prefix. Added a
    host penalty oracle over captured logits and the 2× mutation.
    Rebuilt and ran the same suite with no golden update. Plain
    tests passed, but the extra 2× probe on 22 raw distributions
    could not distinguish the two counts. Kept every plain logit
    check and added a two-choice probe whose threshold lies between
    one and two uses. Rebuilt and reran without rewriting the golden
    (also includes §14.4's trial of 16-column MQA tiles). Passed.
    A penalty of −1.297785 gave token 2. Doubling it would choose 1436.
    All 21 cases matched plain IDs and finish reasons. For the one-token,
    61-token and 125-token prompts, sampled and penalized continuations,
    forced steps and short stop respectively, accepted / proposed:
    - Depth 1: 5/15, 10/10, 1/1, 6/15, 5/15, 0/0, 2/2.
    - Depth 3: 6/39, 15/16, 2/2, 8/37, 7/38, 0/0, 3/3.
    - Depth 7: 6/82, 15/32, 2/2, 8/81, 7/84, 0/0, 4/7.
    - Forced constraints used plain fallback. Injected a non-finite
      second draw at each depth. Request failure and subsequent slot
      reuse passed. Q2 draft 0.923 GiB. Benchmark below.
  - Matched pilot using §2's 3,000-ID Tekken file. From a fresh load per
    K, temperature zero, seed 1, C1, 128 input and 128 decode tokens,
    one warmup then three measured in order. All six passed.
    ```powershell
    foreach ($k in 0,1,2,3,4,7) {
      $spec=if ($k) { @('--spec','mtp','--draft-tokens',"$k") } else { @('--spec','off') }
      .\build-windows\bench\Release\infernix_bench.exe --weights $env:INFERNIX_TEST_MISTRAL5_FULL --corpus "$base\r1-bench.ids" --weight-set default --kv-dtype int8 --max-ctx 512 -pg 128,128 -r 3 --warmup 1 -o json --output-file "$base\chain-1-k$k.json" @spec
    }
    ```
    Python 3.11 `json.loads` and `statistics.median` on
    `128 / rep["timings"][phase + "_seconds"]`. Rates in tokens/s.
    Acceptance counts are identical in all three repetitions.
    The last column shows the range of decode hits over the same
    number of committed expert lookups per repetition.

    | Drafts | Frames | Prefill 1 / 2 / 3 | Decode 1 / 2 / 3 | Accepted | Rounds | Decode hits |
    |---|---|---|---|---|---|---|
    | Off | 8,209 | 229.76 / 285.45 / 323.34 | 104.33 / 128.43 / 136.68 | – | – | 34,065–35,747 of 35,840 |
    | 1 | 7,910 | 193.46 / 248.95 / 289.31 | 103.28 / 146.45 / 173.20 | 59/69 | 69 | 26,066–29,159 of 29,682 |
    | 2 | 7,909 | 182.57 / 230.01 / 271.83 | 87.46 / 127.89 / 156.69 | 75/106 | 53 | 22,218–25,988 of 26,886 |
    | 3 | 7,908 | 179.18 / 224.67 / 265.03 | 72.96 / 107.23 / 132.28 | 79/145 | 49 | 20,873–24,862 of 25,935 |
    | 4 | 7,907 | 177.05 / 220.77 / 261.07 | 61.06 / 88.06 / 108.03 | 81/184 | 46 | 20,172–24,215 of 25,370 |
    | 7 | 7,904 | 176.12 / 217.61 / 259.62 | 41.28 / 57.08 / 69.55 | 83/313 | 45 | 19,548–23,657 of 24,893 |

    K=1 won median decode (+14.0%) but lost on the first measured
    repetition and on every prefill (median −12.8%). K=7 lost 55.6%
    on median decode. K=2 trailed plain at the median and beat it on
    the third repetition. All series are warming. This includes the
    VRAM cost of the drafter and the smaller expert cache. No conclusion
    about other prompts or steady state, auto still off.
  - Scoped and staged whitespace, design links, anchors and table widths
    passed. No automatic performance choice, sparse proposal head, trees,
    multi-lane chain, coupled grammar acceptance or sampled proposal
    rejection yet. This is separate from R1 arithmetic qualification.

| Item | Plan |
|---|---|
| MTP | Bundled, one block reused per step, calibrated per-request lengths (L21), `--draft-tokens auto` 1-7 measured (trained depth 3). Experts VRAM-resident in `q2_g64`. `sampled-mtp-drafts`, `adaptive-speculation` |
| `mtp-rows` | Up to 8 rows (16 columns on offloaded experts), registered at hidden 3,072 after qualification |
| MTP trees | Planned GDP tree walk (§9.2) plus sparse-MQA verify over path rows. Enable in `auto` only where qualified and faster |
| N-gram copies and trees | Reuse (path rows, ≤ 3 paths, ≤ 32 nodes) |
| Proposal head and screens | Stored in the artifact (§6.1): Q4 proposal head over the 131,072 most frequent tekken tokens and 2-bit screens of the output and proposal heads, low-bit by default (owner rule 2026-12-13); `--no-head-screens` / `--no-lm-head-draft` |
| MTP drafting weights | Stored re-quantized, as small as drafting quality allows. Starting forms: Q8 projections and `q2_g64` experts. The pre-upload trial (projections BF16/Q8/NVFP4/Q4/Q2 × experts MXFP4/Q4/Q2; acceptance first, then end-to-end tok/s) picks the uploaded forms (§9.12) |
| `--spec auto` | MTP with a length for every round and history copies, on up to four lanes of the measured profile (§16.11) |
| DFlash, DFlash2, DSpark, DSpine | No drafter for this model was found anywhere on 2026-12-17: no Hugging Face repo or release note, no mention in the card or the fork, and NVIDIA's DFlash2 training recipe lists Qwen targets only. Mistral's format reserves a DSpark slot (`params.json` `mtp.dspark`, `null` in this checkpoint); the fork builds DSpark drafters for Mistral Large 4 only. MTP is the drafter for now. If a DFlash2 or DSpark drafter is released, it loads separately as a companion through `--draft-model`, as Flash-Next's DFlash2 companion does, and `--spec auto` picks it where measured faster (O10) |
| Reproducible route | Verification width-invariant (fixed splits, column-invariant routes), so drafted output equals plain output under Gumbel-max |
| Envelope (playbook §3.4) | Columns per call ≤ 16 (decode, verify, `mtp-rows`), trees ≤ 8 columns on offloaded experts; lanes 1-8; prompt chunks up to 16,384; prefill groups; n-gram copies 1-15; measure pool slots only for a nonresident draft variant (§16.2) |

**Verification contract.** Keep the two sampling tests separate.

- With fixed target logits, greedy verification must reproduce the target argmax, including tie breaks.
  On `--reproducible`, use the same target Gumbel keys by seed, absolute position and token id as plain
  decode. Require identical output across depths, lane mixes, cache restores and rejected branches.
- On the sampled rejection path, let p be the target law and q the law actually sampled after proposal
  screening, truncation and normalization. Map q to target ids through `proposal/token_ids`, with zero
  mass outside the shortlist. For a proposed x, accept with probability `min(1, p(x)/q(x))`. On rejection
  draw from normalized `max(p − q, 0)` over the **full** target vocabulary. If p equals q there is no
  rejection. If masking leaves the proposal empty, draw from p directly. An empty target follows the
  Engine's failed-row rule.
- Test a permuted shortlist, a legal winner outside it, disjoint support, equal laws and a constraint that
  removes every proposal. Check the sampled distribution with `iqs_e2e.py specdist` per
  [model quality §6](model-quality.md#6-numerical-acceptance-policy-and-fast-paths). Rejection sampling
  can change the sequence for a fixed seed while preserving the target law. Qualify any target-logit
  approximation separately (§9.9).

---

## 13. KV formats, capacity and context

- **Claimed (2026-12-19, Codex)** — Extend chain MTP to the five
  remaining Nano target KV formats. Exercise compact verification,
  window wrap and rollback on VQ2 and Q4/VQ2, NVFP4 and FP8/NVFP4
  pages, and reached versus rejected packed BF16 failures. Keep
  the draft KV pool BF16 and qualify against plain generation with
  the same target format.

- **Built (2026-12-19, Codex)** — `87d9de1ba` supplies a
  per-column device failure plane for packed BF16 verification,
  checks the reached prefix on commit, and admits the remaining
  five target formats. Draft KV stays BF16.
  `include/infernix/ops/kv_cache_append.h`,
  `src/ops/kv_cache/append/{kv_cache_append.cpp,launch.h,bf16p_launch.cu}`,
  `src/models/mistral5/{execution/sparse_mqa.{h,cpp},program/{program.h,score.cpp,generation.cpp,transactions.h,chain.cpp}}`,
  `src/runtime/engine/mistral5_instance.cpp`, `docs/{cli,serving}.md`,
  `tests/ops/test_kv_cache_bf16p.cpp`,
  `tests/models/mistral5/{test_chain_real.cpp,tests.cmake}`.
  Windows RTX 5090 MSVC CUDA 13.4.92. §16.9's
  `build_native_target.bat infernix_bench infernix_bench_support_test infernix_bf16_flash_next_sweep`
  compiled the implementation. `git diff --cached --check`
  passed. Added failure and rollback cases. Dedicated test
  builds, mutations and runs still due. The INT8 benchmark
  cannot verify the other codecs.

- **Claimed (2026-12-18, Codex)** — Share the host prefix
  tier's existing RAM pressure controller with Nano. Support
  automatic working-set growth, initial trimming and explicit
  tier release and regrowth. Verify with pressure readouts and
  exact continuations after moves.

- **Built (2026-12-18, Codex)** — `e2d9e0a59`, claim `6ce942fa8`.
  Extracted Inkling 2's host-tier resize controller, including its
  injectable RAM reading, into
  `src/runtime/expert_offload/{prefix_pressure.cpp,prefix_pressure.h,sources.cmake}`.
  Replaced `src/models/inkling2/program/ram_pressure.cpp`, adjusted
  `src/models/inkling2/{sources.cmake,program/{program_impl.h,test_taps.cpp,test_taps.h}}`
  and `tests/models/inkling2/test_prefix_cache_real.cpp`. Each Program
  owns its monitor and joins the worker before destroying its cache.
  - Windows RTX 5090, CUDA 13.4.92, MSVC Release. §13's artifact
    paths as for `8456c66f6`. First built with §9.9's MX repeat
    command, then the graph regression window used
    ```powershell
    build_native_target.bat infernix_ops_attention_test infernix_option_matrix_test infernix_mistral5_prefix_cache_real_test infernix_mistral5_prefill_real_test infernix_inkling2_prefix_cache_real_test infernix-serve infernix infernix_bench
    .\build-windows\tests\Release\infernix_inkling2_prefix_cache_real_test.exe
    ```
    Both builds and Inkling 2 passed. Mutated reported available
    RAM, shrank 4096→1024 MiB, reused 3499 tokens across the move,
    grew to 4096 MiB. SSD 3899 reused, one promotion, zero failures,
    1258.29 MB written and 314.573 MB read. Restart reused 2299.
    In both windows the Nano MTP pressure case also passed,
    402526208→67018752→402526208 bytes with 193-token reuse and
    full-vocabulary equality. The separate Nano restart and SSD
    test failures in these windows are tracked below. No compiled
    mutant or system-wide pressure claim.

- **Built (2026-12-18, Codex)** — `f19830f40` embeds the `aafe0c8da`
  controls in `apps/launcher/assets/index.html.gz`. Windows, existing
  node_modules, Vite 6.3.5. `npm.cmd --prefix apps/launcher/web run build`
  passed in the `--vision` window, 877054→877118 compressed bytes.
  Node warned about deprecated module registration. The licence
  script reported 18 packages without licence files, with no diff
  to THIRD_PARTY_LICENSES.txt. `python.exe -B -` (Windows venv 3.11,
  gzip vs dist/index.html) matched all 2488086 bytes and found the
  value, support flag and label absent from HEAD. The native launcher
  rebuild and launcher test passed. No UI interaction or source
  mutation in this check.

- **Built (2026-12-18, Codex)** — `aafe0c8da`, claim `73b85d5f0`.
  O14 FP8-blocked, 528 bytes per K/V plus separate index. The CLI
  and perplexity evaluator select it for Nano `--reference` without
  a KV override. Plain `--lossless` stays BF16. Exact attention
  reuses one sequence of expanded BF16 pages. Ordinary MTP keeps
  separate BF16 draft storage. Launcher defaults to C1 INT8 with
  prefix reuse and auto depth for bundled MTP (§12 measurements,
  including the K1 TTFT cost). Files
  `include/infernix/{kv_format,types}.h`, `src/core/paged_kv_storage.h`,
  `src/models/mistral5/{program/{state.h,state.cpp,score.cpp,generation.cpp},execution/sparse_mqa.{h,cpp}}`,
  `src/runtime/engine/{engine.cpp,model_instance.{h,cpp},mistral5_instance.cpp}`,
  `apps/{cli/{main,options},perplexity/main}.cpp`, `src/serve/serve_options.cpp`,
  `bench/inference/infernix_bench_support.cpp`, `src/launcher/{model_defaults.cpp,option_support.{h,cpp}}`,
  `apps/launcher/web/src/{lib/api-types.ts,pages/{ModelConfigure.tsx,configure/options.ts}}`,
  `tests/{test_{cli_options,option_matrix,launcher}.cpp,fixtures/option_matrix.golden.txt}`,
  `tests/models/mistral5/test_{prefix_real,sparse_mqa,pair_real,chain_real,prefill_real}.cpp`,
  `docs/{perplexity,cli,serving,launcher,maintainer/lossless-route}.md`.
  - Windows RTX 5090 CUDA 13.4.92 MSVC Release, full build command
    at `973e21a13` (§9.10). Venv 3.11 `python.exe -B tests/test_launcher_option_coverage.py`
    5/5. `npm.cmd --prefix apps/launcher/web run typecheck` and
    `npm.cmd --prefix apps/launcher/web test` passed (4 files, Node
    DEP0205 registration warning). UI asset rebuild tracked separately.
    Passed under `build-windows\tests\Release` with
    `INFERNIX_TEST_MISTRAL5_ARTIFACT` set to the full model below,
    `INFERNIX_UPDATE_GOLDEN=0`, `INFERNIX_INKLING2_ARTIFACT=D:\Infernix-models\Inkling-2-Mini-Infernix.infernix`:
    `infernix_{option_matrix,launcher,bench_support,cli_options,engine_options,serve_options,mistral5_sparse_mqa,mistral5_prefix_real}_test.exe`
    individually and `infernix_ops_attention_test.exe qsa_mqa_fp8_cache`.
    Six other profiles refused FP8-blocked. Layout checks passed all
    nine formats, draft and truncated plane. 40-block fixture, three
    weight modes, split state and reads exact, removing the first
    write changed output. Read relative L2 .00167–.00182, worst
    absolute .02832. Shuffled pages, sign change, width 1/8/9
    ordinary and 1/9 reference plus 2047→2048 transition passed
    exact mixer fixtures. Peak scratch for width 9, B2 reference
    42,775,552 B blocked vs 38,384,128 BF16.
  - Full `R1-S8-64` from §14.4, 262144 vocabulary, blocks 4 and 5.
    Ran in the worktree
    ```powershell
    $slice='E:\Infernix\.local\nemochonk\slices\codex-m1-1218'
    $tag='R1-S8-64'
    $env:INFERNIX_TEST_MISTRAL5_SLICE="$slice\m1.infernix"
    $env:INFERNIX_TEST_MISTRAL5_REFERENCE='1'
    $env:INFERNIX_TEST_MISTRAL5_R1="$slice\$tag"
    $env:INFERNIX_TEST_MISTRAL5_TRACE="$slice\engine-$tag"
    .\build-windows\tests\Release\infernix_mistral5_pair_real_test.exe
    & 'E:\Infernix\.local\venv311-cuda\Scripts\python.exe' -B -m tools.mistral5.upstream_check --source "$slice\served" --r1 "$slice\$tag" --engine "$slice\engine-$tag" --out "$slice\compare-$tag.json"
    ```
    Both passed as diagnostics. 71 inputs, all internal stream words
    and eight forced logit rows identical. Switching expert inputs
    to MXFP8 changed logits, widths 128/17 equal. Against R1, greedy
    continuation identical, prefill/decode top-1 9/9 and 8/8, mean
    KL .00016018/.00017348, peak .00093383/.00094668 at 70, max
    absolute .23669/.22724. **Hidden drift remains**. Six maximum
    relative L2s against prefill .00639/.00470/.00240 and
    .01225/.21512/.02995. All exceed repeat, five exceed fork
    decode-vs-prefill (the .21512 at 70 is within .24238).
    Worst against decode .24251 at 60. No sparse probe for this
    format. No full-model R1 quality claim.
  - Separate full-model window, same machine. Ran
    ```powershell
    $env:INFERNIX_TEST_MISTRAL5_FULL='E:\Infernix\.local\nemochonk\out\mistral5-nano-full-20261218.infernix'
    $env:INFERNIX_TEST_MISTRAL5_CORPUS='E:\Infernix\.local\nemochonk\codex-score-1218\mixed-16k.ids'
    $env:INFERNIX_TEST_MISTRAL5_BLOCKED='1'
    $env:INFERNIX_TEST_MISTRAL5_GRAPHS='1'
    .\build-windows\tests\Release\infernix_mistral5_chain_real_test.exe
    .\build-windows\tests\Release\infernix_mistral5_prefill_real_test.exe
    ```
    Passed C8 K2 against plain, 6 eight-row batches, accepted
    133/230, 7824 frames, 24 graphs 72/96 MiB. All checked logits,
    31 sparse continuation IDs and K1 acceptance (8/21) identical
    across eager and graphs. One run each, first 2047 tokens cold
    then 4096 with retained experts. Eager→graph TTFT s / prefill
    tok/s K0 2.51952/813.04→2.48314/824.78 and
    2.58012/1589.61→2.57006/1595.92 (7884→7883 frames),
    K1 2.49097/822.18→2.48676/823.55 and
    2.61572/1568.54→2.61914/1566.49 (7567 frames). No performance
    conclusion from these single controls. Long R1-S8, full artifact
    perplexity and performance tuning of the blocked codec remain open.

- **Built (2026-12-18, Codex)** — `0a6a13825`, claim `73b85d5f0`.
  `include/infernix/ops/qsa_mqa_fp8_cache.h`,
  `src/ops/qsa/qsa_mqa_fp8_cache.cu` and
  `tests/ops/test_qsa_mqa_fp8_cache.cpp`. The design reference can
  expand one sequence's visible 528-byte rows into logical BF16
  K and V pages and an identity map for exact attention. The Op
  allocates nothing. The caller supplies 1024 bytes per token rounded
  to whole pages plus four bytes per page. Production FP8 attention
  still reads packed rows directly.
  - RTX 5090 sm_120a, CUDA 13.4.92, MSVC Release. §13's graph
    regression build and `build-windows\tests\Release\infernix_ops_attention_test.exe qsa_mqa_fp8_cache`
    passed. Two graph replays with shuffled physical pages, swapped
    lane selectors and changed terminal positions. Every expanded
    BF16 word, untouched suffix, identity entry and guard matched
    independent code/scale decoding for W/B 1/1, 8/2, 9/2 and 17/1
    through position 8191. Refused invalid output layout. Existing
    V1-scale and prefix replacement mutations passed. Direct attention
    relative L2 0.001596/0.001342/0.001650/0.001642, maximum errors
    0.003314/0.015602/0.018179/0.006698. No compiled mutant or
    speed claim. Engine integration and R1-S8 comparison pending.

- **Built (2026-12-18, Codex)** — `865f13b23`, claim `73b85d5f0`.
  `tools/mistral5/upstream_check.py`,
  `tests/models/mistral5/test_r1_captures.py`. R1-S8 accepts only
  served BF16-expert reference traces with blocked FP8 against the
  fork's `fp8_ds_mla`. The original BF16 controls remain distinct.
  Windows Python 3.11.15, CPU (one BLAS/OMP thread), `python -m
  py_compile tools/mistral5/upstream_check.py tests/models/mistral5/test_r1_captures.py`
  and `python -B -m unittest tests.models.mistral5.test_r1_captures`
  passed, eight tests. Rejected both KV swaps, ordinary A16 and
  MXFP8 expert mismatches. Full Engine pair still pending.

- **Built (2026-12-18, Codex)** — `71821410a`, claim `568c0f3e9`,
  shared cache `8456c66f6`, host controller `e2d9e0a59`.
  `src/models/mistral5/{sources.cmake,program/{state.h,state.cpp,transactions.h,program.h,score.cpp,generation.cpp,chain.cpp,lanes.cpp,prefix.cpp}}`,
  `src/runtime/{engine/{engine,mistral5_instance}.cpp,contract/option_table.cpp}`,
  `tests/models/mistral5/{tests.cmake,test_prefix_cache_real.cpp}`,
  `tests/fixtures/option_matrix.golden.txt` and `docs/{cli,serving}.md`.
  One physical lease covers every trunk KV and index plane, plus
  the drafter if present. Hold immutable full pages and copy partial
  tails privately. Host images include conv, FP32 GDP, exact KV
  windows and draft carry. An MTP block also keys its successor
  token, a full-page snapshot moves back one so the last draft row
  can be written privately. Holds follow queued source costs. Host
  sizing follows the pinned expert banks. Added RAM resizing,
  SSD promotion and file persistence with artifact, arithmetic, KV
  and draft identities. Scoring stays uncached.
  - §13's two builds and §9.9's MX repeat, Windows RTX 5090. Used
    `INFERNIX_TEST_MISTRAL5_FULL` as above and
    `build-windows\tests\Release\infernix_mistral5_prefix_cache_real_test.exe`.
    First fixed a test filename collision before building (restored
    the existing `test_prefix_real.cpp` to its prior Git blob and
    gave this test a separate target). Plain passed before the
    multi-lane proposal failure (§12). After fixing the vector both
    BF16 plain and INT8 K3 passed, 2122/2314 reused tokens and
    91463680/90185728 bytes used. Checked all 262144 FP32 logits
    for each of three forced draws at every boundary, same greedy
    IDs, two continuations, divergent successor at 64, an active
    cancellation and reuse bypass. Repeated 194-token prompts reused
    193, 193-token prompts reused 192/191 respectively. Occupying
    all eight pages forced at least three full host restores plus
    the image. Simulated RAM pressure as above.
  - The restart case initially inherited a 2048-token pool for a
    512-token context, failing before it exercised file handling.
    Used automatic capacity and required the specific collision
    refusal. Restart then reused 389 of 390, with identical MTP
    outputs and logits. A change to served weights refused the
    previous file. The final 68 MiB host, 512 MiB SSD case timed
    out in admission. Busy maintenance could consume a completed
    promotion before the scheduler's poll. Removed that poll and
    the redundant SSD poll inside candidate selection.
    Reran with §9.10's tower command. Both deferred tests passed,
    including four SSD images, 112525312 bytes written, 28131328
    read, one promotion, zero failures and identical logits at
    389 reused tokens. Generation passed FP8 shared pool, grammar,
    cancellation, scoring and readout. No forced file I/O failure,
    periodic save timing, concurrent SSD stress or launch-to-launch
    numerical claim outside the tested profiles.

- **Built (2026-12-18, Codex)** — `8456c66f6`, claim `568c0f3e9`.
  Moved `src/models/inkling2/program/prefix_cache.{cpp,h}` to
  `src/runtime/prefix_cache/paged_cache.{cpp,h}`. Program still owns
  image composition, the single paged pool, file magic and fingerprint.
  Shared code owns moves, leases, transfers, snapshot publication and
  SSD/persistence binding. Kept Inkling 2's test taps in that model.
  Other files `src/models/inkling2/{sources.cmake,program/{test_taps.cpp,program_impl.h,program.cpp,prefix_program.cpp,program_setup.cpp}}`,
  `src/runtime/{CMakeLists.txt,engine/inkling2_instance.cpp}` and
  `tests/models/inkling2/test_prefix_cache_real.cpp`.
  - Windows, RTX 5090 sm_120a, MSVC Release and CUDA 13.4.92. Compared
    the moved bodies line by line to the intended namespace, label,
    identity and tap split, then made the functional include explicit.
    Scoped `git diff --check` and `git diff --cached --check` passed.
    Protocol run with the pending Mistral changes, targets in order.
    ```powershell
    $env:INFERNIX_INKLING2_ARTIFACT='D:\Infernix-models\Inkling-2-Mini-Infernix.infernix'
    $env:INFERNIX_TEST_MISTRAL5_FULL='E:\Infernix\.local\nemochonk\out\mistral5-nano-full-20261218.infernix'
    $env:INFERNIX_UPDATE_GOLDEN='0'
    $s='option_matrix','engine_options','serve_options','inkling2_options','prefix_cache_index','hybrid_cache_defaults','ssd_tier','mistral5_prefix_cache_real','mistral5_chain_real','mistral5_generation_real','mistral5_engine_real','inkling2_prefix_cache_real'
    $targets=@($s | ForEach-Object { "infernix_$($_)_test" })
    build_native_target.bat @targets
    foreach($t in $targets){ & ".\build-windows\tests\Release\$t.exe" }
    ```
    Build and ten tests passed. Two new multi-lane MTP tests failed
    with a slice range error (see §§12–13, rerun required). The
    other models' option matrix, options and defaults passed. Index
    stress 89 write-backs, 94 promotions, 286 demotions, 38 SSD
    evictions. SSD tier 851968 bytes written, 393216 read.
  - Inkling 2 passed. DSpark reused 2299, accepted 73/114 in 22
    rounds both cold and resumed. A16 reproducible and Q8 mean
    absolute log-probability differences zero. Restart reused 2299.
    SSD reused 3899, 1258.29 MB written, 314.573 MB read in one
    promotion with zero failures. Changed the host budget from 4096
    to 1024 MiB, reused 3499 then regrew to 4096 MiB. Next turn
    reused 209/219 across default, DSpark and reproducible. A long
    pass yielded after 1024 tokens and reused 0/3173 on the arriving
    request with the same IDs as cold. No source mutant, no comparison
    to the prior build's speed or prior persisted files.
  - Mistral generation and Engine regressions passed. Eight lanes,
    shared FP8 and odd pool, faults, cancellation, choice grammar,
    teacher forcing, split and forced lossless generation. Seven
    public score checks, max absolute log-probability errors
    5.95e-7 to 8.63e-7. These ran with cross-request reuse disabled.

- **Built (2026-12-18, Codex)** — `395752de3`, claim `41d3f69b7`.
  `src/models/mistral5/program/{program.h,transactions.h,score.cpp,generation.cpp,lanes.cpp}`,
  `src/runtime/engine/mistral5_instance.cpp`, `docs/serving.md`,
  `tests/models/mistral5/test_generation_real.cpp`. Generation reserves
  the complete input extent (the final output draw needs no page).
  The shared Core pool materializes KV and index leases together as
  tokens arrive. Noncontiguous pages use a common table for both.
  Admission waits if capacity is short. Every finish, failure or
  cancellation returns leases and unused reservation. Automatic sizing
  checks full layouts including odd counts of 128-byte scale planes.
  - Windows RTX 5090 sm_120a, CUDA 13.4.92, MSVC Release, shared locks.
    CLI and HTTP passed as in §15. With the §5.1 full artifact:
    ```powershell
    build_native_target.bat infernix_mistral5_generation_real_test infernix_mistral5_engine_real_test
    .\build-windows\tests\Release\infernix_mistral5_generation_real_test.exe
    .\build-windows\tests\Release\infernix_mistral5_engine_real_test.exe
    ```
    Passed. Two lanes, two BF16 pages, six paired rounds. One long
    prompt consuming the entire pool ran separately from the second
    request. Repeated the non-finite fault and recovery. Eight lanes,
    FP8, 128-token context, automatic plan 16 pages, explicit 513
    rounded to nine. Refused 64 and 1,025 tokens. Nine requests,
    12 outputs each, four eight-row rounds, no preemptions, zero occupied
    pages after completion. Every token matched solo, including 60-token
    and 67-token prompts crossing a page in decode and prefill respectively.
    Scoring passed all five cases, same 8.63e-7 worst error as §5.1.
    `rg -n mistral5_serve_real_test build-windows/tests/CTestTestfile.cmake`
    confirmed §15 registration with the selected Python 3.11 environment.
  - Scoped and staged whitespace checks, design links, anchors and
    table widths passed. No shared prefixes, shared-tail copy-on-write,
    elastic backing, draft permits or forced pressure replay yet.

- **Built (2026-12-18, Codex)** — `0e6a80187` claim, `540ec8e92`.
  `src/models/mistral5/program/state.{h,cpp}`,
  `tests/models/mistral5/{test_prefix_real.cpp,test_gdp_real.cpp,test_trunk_real.cpp}`.
  Common linear-attention state pool, per-layer KV and index planes grouped
  by the same physical page lease, independent optional BF16 draft allocation.
  - §5.1 commands. Prefix test passed nine layouts, two slots, three trunk
    pages and one draft page. Independent byte formula including VQ windows
    and BF16 packed flags. Truncating the final plane was refused every time.
    Allocation geometry only for compressed storage. Live lease accounting,
    independent frontier trim, shared-tail COW and pressure recovery remain open.

- **Built (2026-12-18, Codex)** — O14 / WS2 reference FP8-blocked writer and
  BF16 gather. Claim `d72aa36ea`, implementation `225fd065f`. Files
  `include/infernix/ops/qsa_mqa_fp8_cache.h`, `src/ops/qsa/{qsa_mqa_fp8_cache.cu,fp8_group.cuh,qsa_index_fp8.cu,sources.cmake}`,
  `tests/ops/{test_qsa_mqa_fp8_cache.cpp,tests.cmake}`.
  - Matched the layout in the local fork's `mistral_large5/nvidia/sparse_mqa_fp8_cache.py`
    and the prefill gather in `sparse_mqa_triton.py`. Each unrotated token stores
    K then V then four FP32 scales, in K0, K1, V0, V1 order. The two Ops take
    device slot maps with negative entries skipped. Each CTA handles one row,
    four warps of 128 values. The encoder is shared with the FP8 indexer.
    Gather reads repeated slots into caller-provided BF16 [512,T] (1,024 B per
    row). No internal scratch. This is an explicit gather for reference checks.
  - **Checks** on the shared RTX 5090, CUDA 13.4, Windows MSVC Release. See the
    §9.6 one-head append bullet for the complete build, test, PDL and source
    commands. `infernix_ops_attention_test.exe qsa_mqa_fp8_cache` passed.
    Two graph replays at each of T = 1, 16, 129, 8,160 (floor zero), 17 (0.125)
    and 65 (0.126). The first 8,160-row pass covers all 32,640 finite BF16
    absolute maxima. Independent FP64 lattice search and stored-scale decoding
    check every cache byte and BF16 word, including skipped slots and guards.
    Indexer regression tests `qsa_index_fp8` and `qsa_index_select_fp8` passed.
  - **Mutations.** Replacing V1's scale with K0's zero changed exactly the
    predicted gather values. Rejected negative and nonfinite floors, short
    output and a 516-byte cache. No compiled source mutant.
  - **Open** — §9.6 now reads these rows directly. Program storage, CLI binding,
    writer and gather timings and head-to-head R1 comparison remain open.

- **Sparse-MQA KV.** All eight storages through QSA's `KVTile` loaders (K and V 256, one KV head). Hadamard-rotated keys
  for INT8/FP8/NVFP4/K8V4/VQ carry over unchanged (they do not depend on RoPE). `bf16` V is FP16 except under
  `--lossless`. The BF16 R1 comparison accounts for that conversion explicitly (§14.4).
- **Index keys.** FP8 rows of 132 B a token per layer (E4M3 + power-of-two scale), one pool per sparse-MQA layer.
- **StateImage.** GDP state 24 × 64 × 128 FP32 (768 KiB a layer, 24 MiB a sequence) plus conv history (16,896 channels
  × 3 BF16, 3.1 MiB a sequence); references (not copies) to the trunk's and the MTP block's paged KV and index keys, a shared page charged once
  (§7.1's ledger); the prefix cache's device/host/SSD tiers hold it as for Qwen4.
- **One commit for every state plane (adopted from §25.1 item 2).**
  - Consume each [PendingBatch](engine-architecture.md#52-model-unit-transactions) once. The Engine decides
    accepted output after frontend preview. The Program uses each row's accepted-prefix metadata to derive
    consumed inputs. A sampled continuation can still await its first forward pass, so emitted token count
    alone cannot set a KV frontier. Commit the corresponding RNG and speculative state with the lane.
  - At an accepted-token boundary a lane publishes together: GDP after all three ordered Householder updates, the
    convolution history, the trunk K/V and index validity, and the exact draft-valid frontier.
  - The MTP frontier may trail the trunk (a history row needs the next token's embedding) but never passes its proven
    valid predecessor pair. For example, a committed prefix of three consumed inputs A, B, C proves
    (hidden A, embed B) and (hidden B, embed C). If proposed D is rejected in favor of E, discard
    (hidden C, embed D) even if its page stays mapped. Build (hidden C, embed E) before using that row.
    Trim Main and MTP independently under [the paged KV rules](paged-kv-cache.md#91-independent-pool-frontiers).
  - A terminal row may accept a shorter prefix than verification produced. Cancelled and failed rows accept
    zero, exposing no provisional writes. Test a stop within the accepted chain and a failed grammar row
    beside a continuing sibling. Abort of the entire batch must leave no pending ownership.
  - A host or SSD restore covers every required plane at the declared frontier before publication, or restores the
    trunk alone with an explicitly invalid draft frontier, rebuilt from proven predecessor hidden rows, otherwise
    recomputed or decoded plainly until valid.
  - Checks: concurrent lanes with different accepted lengths and a cancelled sibling; copy-on-write on shared prefix
    pages with K/V and index pages addressed separately; page boundaries and the 2,048 → 2,049 sparse transition.
    Rejected positions are poisoned in the test, and the ordered selected ids, logits and state at the next committed
    token match a serial oracle.
- **Capacity.** For a [D256 profile](paged-kv-cache.md) with K+V payload `P` bytes per token and head,
  the eight single-head trunk layers cost `8 × (P + 132)` bytes per token including their index keys.
  The single MTP layer adds `1,024 + 132 = 1,156` bytes for each allocated draft position (BF16 K/V,
  `fp8_kv_cache: false`). The two GiB columns assume equally long trunk and draft pools. They exclude
  page rounding, plane alignment, metadata, fixed windows and the recurrent snapshots above.

  | Trunk format | P (B) | Trunk B/token | With MTP B/token | 256 Ki tokens (GiB) | 1 Mi tokens (GiB) |
  |---|---:|---:|---:|---:|---:|
  | `bf16` | 1,024 | 9,248 | 10,404 | 2.54 | 10.16 |
  | `bf16p` | 784 | 7,328 | 8,484 | 2.07 | 8.29 |
  | `int8` | 528 | 5,280 | 6,436 | 1.57 | 6.29 |
  | `fp8` | 516 | 5,184 | 6,340 | 1.55 | 6.19 |
  | `fp8-blocked` | 528 | 5,280 | 6,436 | 1.57 | 6.29 |
  | `nvfp4` | 288 | 3,360 | 4,516 | 1.10 | 4.41 |
  | `k8v4` | 402 | 4,272 | 5,428 | 1.33 | 5.30 |
  | `k4v2` | 196 | 2,624 | 3,780 | 0.92 | 3.69 |
  | `vq2` | 132 | 2,112 | 3,268 | 0.80 | 3.19 |

  Use physical page counts independently for Main and MTP (§7.1). Charge a shared page once, include private
  tails and speculative reservations, and use the aligned plane spans for the actual allocation. At C = 8,
  1 Mi aggregate tokens means eight 128 Ki sequences in the balanced case. Also test a skewed split with
  partial tails. At equal coverage, switching from INT8 to ordinary FP8 saves 96 MiB per Mi tokens.
  Switching to `fp8-blocked` saves zero payload bytes, so compare quality and speed at equal frame counts.

- **The reference's FP8 row (SQ3).**
  - The fork's FP8 cache row is E4M3 K and V with one FP32 power-of-two scale per 128 values: 528 B for K+V of one token
    at head 256.
  - Infernix's `fp8` storage (FP8-E4M3FN-row256, [paged KV](paged-kv-cache.md)) keeps one FP16 scale per 256-value row
    (516 B for K+V). On QSA, quantized storages rotate keys by the normalized D256 Hadamard first
    (`src/ops/qsa/qsa_prepare.cu:265-267`).
  - These are different numerics. SQ3 makes FP8 KV a model property, so (O14) a ninth storage `fp8-blocked`
    reproduces the reference row exactly. It is built on the `fp8` `KVTile` loader with a per-128 scale, and is the default KV step of
    `--reference`. An explicit KV choice overrides that default for the paired checks in §14.4.
- **Default storage.** Provisional: INT8, the offloaded family's default, against BF16 (the stored model's semantics)
  and `fp8-blocked` (the reference layout). Include ordinary `fp8` as a separate candidate. The KV-quality delta per storage and the expert-cache cost per
  token of context decide (O5).
- **Context.** `--max-context` explicit up to 1,048,576. `--max-context auto` and `--kv-capacity auto` follow the
  offloaded family's rule (KV vs expert frames, elastic KV growing into frames, as on Flash-Next); a refusal is kept
  only if the offloaded rule still applies to the new Program (D2).
- **Persisted state is keyed by its effective execution identity.**
  - One artifact runs several modes, and these can produce different GDP recurrences, KV rows and index keys. The
    prefix cache (device, host and SSD tiers, persistence files, `--prefix-cache-file`) therefore keys every
    StateImage on:
    - the effective weight set and its codec versions (`q8_g32_canonical_v1` and so on);
    - the resolved arithmetic that writes state, including dense and expert activation precision, GDP
      state precision and any fast path that changes a cached value. Version the numerical semantics
      when a build changes those bits (§14.3).
    - the active adapters and the routes they select;
    - the trunk's and the MTP's actual KV and index-key encodings;
    - the recurrence geometry and the StateImage schema version;
    - the artifact's content id.

    The artifact path or the requested flag strings are not enough.
  - Optional drafter state (MTP KV and index keys) is either matched and restored with the rest or explicitly
    rebuilt. A previous draft cache is never reinterpreted.
  - **Persistence checks**
    - A→A disk restore;
    - A→B refusal with a cold fallback, including a pair with identical artifact, weight set and KV
      but different `--reference-experts` arithmetic.
    - the same path after a checkpoint or component refresh or rebuild (a new content id, so a refusal);
    - cancellation and resume at a page boundary and at a recurrent-state boundary;
    - a correct cold start after any mismatch.

---

## 14. Numerics and quality (D12, D16, D17)

### 14.1 Precision boundaries

- **Claimed (2026-12-18, Codex)** — `--logits-dtype bf16` across
  Nano prefill, decode, MTP, scoring, lossless and design reference.
  Keep the public FP32 logit buffers. Round each ordinary head sum
  once and widen. On exact routes round the exact sum directly to
  BF16, avoiding a second rounding at an FP32 tie. Verify bit
  patterns, the complete vocabulary, ties, forced steps and request
  invariance. FP32 remains the default.

- **Built (2026-12-19, Codex)** — `c6c28d0c0`, `f67f30f8f`
  (`3acb00f5d` claim). Ordinary FP32 head scores optionally
  rounded in place. Exact routes write BF16 sums directly and widen
  to FP32, using up to 8 MiB temporary head space in the planned
  arena. Includes the draft and verification scores. FP32 default.
  - Files `include/infernix/ops/cast.h`,
    `src/ops/{wrapper/cast.cpp,launcher/cast.{h,cu},kernel/cast.cuh}`,
    `src/models/mistral5/{load/trunk.{h,cpp},execution/trunk.cpp}`,
    `src/runtime/{engine/mistral5_instance,contract/option_table}.cpp`,
    `apps/perplexity/main.cpp`, `docs/{cli,serving,perplexity,maintainer/lossless-route}.md`,
    `tests/{ops/test_cast.cpp,test_launcher.cpp,fixtures/option_matrix.golden.txt,
    models/mistral5/{tests.cmake,test_chain_real.cpp,test_logits_real.cpp}}`.
  - Windows MSVC Release, CUDA 13.4, RTX 5090,
    `build_native_target.bat infernix-certify infernix-perplexity
    infernix-serve infernix infernix_mistral5_chain_real_test
    infernix_ops_elementwise_test infernix_mistral5_logits_real_test
    infernix_option_matrix_test infernix_launcher_test
    infernix_serve_options_test` passed. The last three tests passed.
    `infernix_ops_elementwise_test cast` passed all BF16 encodings
    and four low-word tails, both vector (262144) and scalar
    (262143) lengths, bitwise with NaN classification on narrowing.
    `INFERNIX_TEST_MISTRAL5_SLICE=m1.infernix
    infernix_mistral5_logits_real_test` passed 17 × 262144 ordinary
    D4 logit words against integer ties-to-even (4456091 changed).
    Exact forced-step graph scores, greedy winner, exact and design
    representation checks. Midpoint sums ±(1 + 2⁻⁸ + ε) with
    ε zero or ±2⁻²⁶ selected the correct result directly, including
    cases where rounding through FP32 would give the wrong bit.
  - `infernix-certify prefill m1.infernix --lossless --design
    --weights served --logits-dtype bf16 --reference-experts bf16
    --corpus mini.json --reference pilot.ref --out bf16-logits`
    passed 127 finite positions (comparison to FP32, no quality claim).
    `INFERNIX_TEST_MISTRAL5_FULL=<full> INFERNIX_TEST_MISTRAL5_GATE=1
    INFERNIX_TEST_MISTRAL5_BF16=1 infernix_mistral5_chain_real_test`
    passed all ten cases per §12 against plain BF16. Offered/accepted/
    ordinary at p0 271/55/3, p.5 graph and eager both 139/46/48,
    p1 0/0/154. Negative, NaN and >1 threshold mutations rejected.
    No source mutation, multi-lane BF16 or comparison engine timing
    here. `git diff --cached --check`, links and table widths passed.

- **Residuals.** BF16 residual streams.
- **Router.** FP32 router logits and sigmoid.
- **GDP.** FP32 GDP gates (g, β) and state; L2 norms with eps 1e-6.
- **Head.** FP32 head logits from BF16 inputs (`head_dtype=float32`).
- **Norms and sums.** Preserve the native BF16 cast before the RMSNorm weight multiply and the BF16
  result cast where the native definition uses both. §9.4 gives the wide-residual write, branch sum,
  read and norm rounding points (SQ5).
- **Indexer.** FP32 indexer scores from FP8 q and k (SQ2).

### 14.2 Op qualification

Per [op development](op-development.md):
- Every new instantiation runs against its naive FP32/FP64 oracle at these shapes on every route.
- Packed inputs (MXFP4, MXFP8, Q8, FP8 keys) are decoded independently from their stored scales.
- Exact codecs (MXFP4 import, the load-time Q8 and MXFP8 codecs, UE8M0 scale conversion) use exact oracles.

Tests taken from bugs other engines found on related Ops:
- the QSA verify-width ring (SGLang #54413);
- padded rows on MTP steps (vLLM #71919);
- the multi-segment index-key append (Basalt f16feaf7);
- the root-boundary rule against the v15 encoder's own system segments (Basalt c97d9d66).

### 14.3 Routes and fast paths

- **Default.** The decided arithmetic per route class (D5), the chosen weight set (D3), and the qualified fast paths.
- **Reproducible.** Deterministic and request-invariant on every weight set (§9.11).
- **Lossless.** The reference forward (the ML5 native definition) correctly rounded:
  - the stored weights (`--weights exact`, forced: any other `--weights` value is refused with `--lossless`);
  - 16-bit activations;
  - the FP8 indexer quantisers (SQ2);
  - BF16 KV.

  The output depends on the request and the artifact alone (AGENTS.md).
- **`--reference`.** Lossless plus the declared lossy steps, each applied exactly:
  - the chosen weight set's load-time codes (`default` or `served`);
  - MXFP8 activation quantisation where the Uses allow it (§6.1) on the checkpoint's scaled dense tensors, the
    reference's serving arithmetic (`qdynamic_act`);
  - the routed experts' activation step, selected separately by `--reference-experts mxfp8|bf16`:
    - `mxfp8` (the default) is the fork's Blackwell path (MXFP4 × MXFP8, SM100/SM103), the checkpoint's declared
      serving arithmetic;
    - `bf16` is the fork's Hopper path (MXFP4 × BF16), which R1 runs on this machine (rows R1-S8 and R1-SB, §14.4);
  - the chosen KV format.

  `--reference --weights served` with `fp8-blocked` KV (SQ3) and `mxfp8` experts is the reference engine's served
  numerics on Blackwell, and it is what O7 quotes. The `bf16` experts variant exists to be checked against R1; the
  `mxfp8` expert step is checked against its exact oracle (row R1-BW). Fast-path engine error is measured from
  `--reference` at the same settings.
- **Fast-path candidates.** Each is qualified on every KV storage and registered only where measured faster. Each
  registry key gains hidden 3,072.
  - `screened-lm-head`, `router-mma` (score mode), `mtp-rows`, `adaptive-speculation`, `free-cache-resume`,
    `preemption`, `prefill-groups`, `sampled-mtp-drafts`;
  - `gdn-f16-accumulate` / `fp16-gdn-state` / `gdn-conv-fused` (GDP forms), `q8-dual-int8`, `fp8-a8-pair-block32`;
  - the expert A8 and A4 prompt routes, `prompt-pv8`, `prompt-int8-scores`;
  - tensor-core sparse-MQA decode, fused single-rounding wide-residual write, dead-row skipping.

### 14.4 Model-level quality

- **Claimed (2026-12-19, Codex)** — Nano scoring noise twin for IQS.
  Extend the existing seeded rounding to the Nano-only GDP, residual,
  index, latent and expert operations. Check seed-zero exact oracles,
  attribution, thinning, repeatability and a paired design-reference
  capture on the same history. Retain all quantizer rules and the
  earlier O3 rejection. This measures sensitivity and grants no gate
  exception.

- **Built (2026-12-19, Codex)** — `b27a85bc0` and
  `1e519e1be`, claim `f911b727f`. Files
  `src/ops/lossless/{lossless_gdn,lossless_ops}.cu`,
  `src/ops/offloaded_sparse_moe/cuda/{latent.cu,
  lossless_expert.cuh,passes.h}`,
  `src/ops/qsa/qsa_index_select_fp8.cu`,
  `src/runtime/engine/mistral5_instance.cpp`,
  `tests/ops/{test_lossless_ops.cu,test_qsa_index_select_fp8.cpp}`,
  `apps/certify/main.cpp`, `tools/quality/iqs.py`,
  `tests/quality/test_iqs.py` and
  `docs/maintainer/{lossless-route,model-quality}.md`.
  Use the existing seeded rounding units and exact binary64
  residuals for the BF16 product and FP32 fused update.
  Move the routed softcap into the latent unit so the MoE
  seed reaches it without changing unrelated expert kernels.
  Require unperturbed reference identity at capture and
  evaluation. Only full-strength runs set a floor.
  - Windows Python 3.11.15, CUDA hidden, single threaded
    OMP/OpenBLAS, pytest plugin autoload off.
    `python -B -m py_compile tools/quality/iqs.py
    tests/quality/test_iqs.py` and `python -B -m pytest
    -p no:cacheprovider -q tests/quality/test_iqs.py --tb=short`
    passed 42/42 twice, including after persisting the baseline.
    Rejected wrong artifact stamp, KV, logits, weights, expert
    arithmetic, signature or arm, missing identity or metadata,
    zero seed, noisy baseline, thinning and partial groups.
  - RTX 5090 MSVC CUDA 13.4.92 Release, build at
    `63dbc9178` (§11) then `build_native_target.bat
    infernix_ops_lossless_test infernix_ops_attention_test
    infernix_ops_sampling_test infernix-certify
    infernix_mistral5_chain_real_test`. Passed.
    `python -B tests/test_certify_reference_args.py
    <infernix-certify>` passed. `python -B
    tests/ops/lossless_ops_oracle.py <infernix_ops_lossless_test>
    lossless_ops build-windows/tests/oracle-cache` passed
    all 85 cases, 1877672 outputs exact. For 18432 distinct
    BF16 retention products, only admissible neighbors,
    4593 moves vs 4585.50 expected, 1144 vs 1146.38
    at quarter scale and zero unseeded. Same seed replay,
    changed seed, isolation, router vs latent norm and
    reset checks passed.
  - `infernix_ops_attention_test qsa_index_select_fp8`
    passed to 1048576 positions with paged rows, graph replay,
    packed mask and 2228224 B scratch at maximum. Independent
    JS BigInt evaluation of the documented keyed draws at
    64 + 2⁻¹⁸ and (1 + 2⁻¹²)², seeds 1–13, supplied
    directed tie cases. Seeds 2, 4 and 5 changed the two
    cutoff decisions as predicted, including half strength
    at seed 2 and no change with attention excluded.
    No injected kernel fault. Full-model twin and qualification
    pending. Links, table widths and `git diff --cached --check`
    passed.

- **Built (2026-12-19, Codex)** — First matched noise
  measurement on `b27a85bc0`, `1e519e1be`, same files and
  build above. Same Windows 5090, FP32 logits and full model.
  `infernix-certify verify <full> --reference main0.ref
  --windows 0` returned IDENTICAL. Then
  `infernix-certify prefill <full> --corpus
  eval/corpora/iqs-1/manifest.json --weights served --kv-dtype
  fp8-blocked --reference main0.ref --reference served-a.ref
  --windows 0,4,8,12,16,20,24,28 --out <prefix>` with
  `--prefill-chunk 4096` for `paired-a16-1` and
  `--lossless --design --noise-seed 20261022` for
  `twin-a-1`. Adding `--reference-experts bf16` to the
  latter on window 0 was refused as a mismatched baseline.
  No speculation. Reported times including startup
  41.24 and 474.82 s.
  - Windows Python 3.11.15 single-threaded `python -B -c`
    using `tools.quality.iqs.load_part` (all 32760 native
    rows identical to `a16-block-a`), `load_arm` on both
    with `mask.json`, `floor_of(twin,mask,candidate=arm)`
    and `decide(arm,floor=floor)`. Also NumPy means by
    window and maximum KL. Matched window and position
    lists, 28626 scored and 4134 unscored. All finite.
    Point estimates pooled over scored positions. Upper
    bounds use the unchanged 10000-resample IQS bootstrap.

  | Criterion | Twin | Native | Native upper | Budget | Result |
  |---|---:|---:|---:|---:|---|
  | Mean KL | .085773 | .068777 | .194019 | .171547 | **Fail** |
  | Flips | .065570 | .054880 | .100860 | .131140 | Pass |
  | p99.9 KL | 9.39220 | 8.34116 | 11.35296 | 18.78439 | Pass |
  | Clipped KL | .015005 | .012284 | .024030 | .030010 | Pass |

  - Twin → native mean KL by window 0 .007438 → .005031,
    4 .007262 → .004630, 8 .010423 → .006413,
    12 .028552 → .021036, 16 .005891 → .003972,
    20 .010180 → .010352, 24 .569844 → .461773,
    28 .001399 → .000872. Math higher, chat dominates
    both. Twin → native 1877 → 1571 flips, max KL
    17.0064 → 17.2887 and mean ΔNLL +.003109 →
    −.004124. Native ΔNLL worse than twin in Chinese
    (−.003175 vs −.004375). Unscored KL .846204 →
    .759102, flips 32.27% → 30.04%, p99.9 KL 13.235 →
    13.557. No change to masks, budgets, O3 or default.
    Eight documents do not certify the 64-window corpus.
    Remaining windows, deployed KV and decode still open.
    Links, table widths and `git diff --cached --check` passed.

- **Claimed (2026-12-19, Codex)** — IQS-2 planning and
  conformance for LOCAL key `mistral5`. Include lossless
  capture, exact replay, served BF16 and FP8-blocked design
  references, matched twins, default and stressed MTP arms,
  and the deployed INT8 comparison. Measure blocked KV against
  the same served BF16 arithmetic separately from total error.
  Require independent whole-capture G1 evidence. Keep plans
  and diagnostics distinct from release certification.

- **Built (2026-12-19, Codex)** — `df93a10fc`, claim
  `505463bc2`. `tools/quality/certify.py`,
  `tests/quality/test_certify_plan.py`,
  `docs/maintainer/model-quality.md`. LOCAL key
  `mistral5` selects separate served, exact and experimental
  Q8 configurations sharing a lossless reference. Use
  `--reference-windows 8` to divide the main references
  and twins without changing coverage or scoring positions.
  Served INT8 is judged against the blocked design and its
  own twin. No exact Nano INT8 reference is claimed.
  - Windows i9-13900K Python 3.11.15 CUDA hidden, single
    thread OMP/OpenBLAS, plugin autoload off. `python -B
    -m py_compile tools/quality/certify.py
    tests/quality/test_certify_plan.py` passed. For CPU-only
    planning replace `certify.provenance` with a build and
    mode stub in the test process to avoid the GPU query.
    `python -B -c` calling `pytest.main` with
    `-p no:cacheprovider -q tests/quality/test_certify_plan.py
    --tb=short -k "mistral5 or every_input_is_made or
    declared_designs_use or stored_items_are_made or
    a_kv_format_is_judged"` passed 5/5, 21 deselected.
    Extended the test to individual `--only` keys. First
    rerun failed IndexError on a standalone executable with
    no arguments. Check for a subcommand before reading it.
    Rerun passed 5/5. With `-k "not a_step_finds and not
    interrupted_step and not waits_for_it and not another_build
    and not watchdog and not refused"` passed 20/20,
    six deselected. Release plan 91 steps, 14 decisions,
    five disclosures, ten checks. NVFP4 KV and blocked KV
    on the lossless-only choice refused. G1 is mandatory
    even for isolated exact or Q8 selections. No whole
    certificate, independent G1 result or live planner
    hardware probe from these tests. Links, table widths
    and `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — `9f9ec431e`, claim
  `505463bc2`. `tools/quality/shadow/{__main__,mistral5}.py`,
  `tests/quality/test_mistral5_shadow.py`,
  `docs/maintainer/lossless-route.md`. Resolve
  `--mistral-fork` against the pinned R1 source. Verify
  normalized source digests before extracting the trunk,
  decoder layer and its input reads, dense and latent
  forward methods and Householder expansion. Single rank,
  CPU, separate reads and writes. Supply the fused operations
  from §2d of the lossless definition, read packed E2M1 and
  UE8M0 directly, and compare every requested vocabulary
  element. The 512-token protocol fits entirely below the
  index budget. Refuse more than 2048 tokens.
  - Windows i9-13900K Python 3.11.15 with CUDA hidden,
    `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`,
    pytest plugin autoload off and
    `INFERNIX_MISTRAL5_FORK=<fork-src>`. `git -C <fork-src>
    rev-parse HEAD` returned
    `16916ca8d880553d3fa46e40715654c1b6d2f2c3`. Python
    `-B -c` reading UTF-8 with universal newlines and
    hashing `model.py`, `mlp.py`, `moe.py`, `gdp.py`
    under `vllm/models/mistral/mistral_large5/nvidia`,
    then `publisher(Path(...))` resolved all six callables.
    `python -B -m py_compile` on all three Python files
    and `python -B -m pytest -p no:cacheprovider -q
    tests/quality/test_mistral5_shadow.py --tb=short`
    passed 6/6. Adding `tests/quality/test_shadow.py` and
    the causal MQA case passed 42/42. Adding the integer
    GDP state and readout oracle passed 43/43.
    Tests include low/high nibble signs and exponent offsets,
    a bias that changes routing, zeroing a Householder key,
    pre-mixer shortcut order, output regression and a changed
    publisher file refused before execution.
  - Same CPU, six threads for OMP and MKL, OpenBLAS
    one thread. `python -B -c` reading
    `ll-full-1/exact.{json,f32}`, checking artifact identity
    and lossless route, calling
    `mistral5.run(Weights(full),[tokens[:4]],[[0,1,2,3]],log,fork)`
    and `shadow.__main__.compare` with the corresponding
    unmasked rows of en-ref-0. First 40-block CPU replay
    reached the head in 63.0 s. Zero differing rows, zero
    differing words in 1048576 FP32 values, four matching
    maxima. Four positions of one history only. The full
    four-sequence 512-token G1 comparison and long-context
    index selection are still open. Links, table widths and
    `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — `b5b9484bb`, same
  four files as `9f9ec431e` above. Group equal-length
  inputs to reuse each selected expert matrix, separating
  all convolution, recurrence and attention histories.
  `--mistral-checkpoint FILE.npz` uses the publisher's
  pipeline handover after each layer. Verify identity,
  shape and contents before resuming. Require lossless
  BF16 storage of all three residual streams. This trades
  checkpoint writes and a larger CPU working set for
  resumability under bounded windows.
  - Same Windows CPU environment, pinned fork and syntax
    command as above. `python -B -m pytest -p no:cacheprovider
    -q tests/quality/test_mistral5_shadow.py
    tests/quality/test_shadow.py --tb=short`, 44/44 passed.
    Checked independent GDP and attention histories, resume
    at the next layer with no repeated earlier layer and
    equal final outputs. Changing the identity or flipping a
    saved residual bit failed restore. Real multi-sequence
    conformance, memory and speed remain unverified.
    Links, tables and `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — `ed4e0326a`.
  `tools/quality/{iqs_e2e,certify}.py`,
  `tests/quality/{test_iqs_e2e,test_certify_plan}.py`,
  `docs/maintainer/model-quality.md`. The former harness sent
  thinking off to a frontend that refuses that setting. Nano
  identity, tasks and specdist use low effort. Count reasoning
  and answer as separate fields in a single category for short
  outputs. Preserve the task limits and reserve answer space
  by capping thinking at 256 for arithmetic and one for choice.
  Long generation retains the default effort. Bind the profile
  to the planner reuse key and the effort to the identity digest.
  - Windows CPU, Python 3.11.15, GPU hidden, one BLAS thread.
    `python -B -m py_compile` on the four files passed.
    `python -B -c` with the same planner provenance stub as
    `df93a10fc` and `pytest.main` equivalent to
    `pytest -p no:cacheprovider -q tests/quality/test_certify_plan.py
    tests/quality/test_iqs_e2e.py --tb=short -k "not a_step_finds
    and not interrupted_step and not waits_for_it and not
    another_build and not watchdog and not refused"`
    passed 49, deselected six. Moving one character across
    the boundary correctly gave two categories despite the same
    concatenated text. Checked an empty answer and the other
    model request shape. No source mutation. Live Nano task,
    identity, long generation and distribution trials pending.
    Links, table widths and `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — Full G1 capture for `b5b9484bb`.
  Windows Release CUDA 13 RTX 5090. `infernix-certify capture
  mistral5-nano-full-20261218.infernix --corpus
  eval/corpora/iqs-1/manifest.json --set main --out
  quality-01/g1-nano-1 --windows 0,8,16,24 --tokens 512 --every 16`
  passed in 40 s. `Get-Content -Raw ...json | ConvertFrom-Json`
  checked lossless and four 512-token sequences, 31 positions
  each. `Get-ChildItem` measured 130,023,424 bytes of FP32
  outputs. No mutation. Independent full replay pending.
  This capture ran after the separate truncated trace trial
  and completed before that wrapper reported the earlier error.

- **Claimed (2026-12-18, Codex)** — O3/D4(b) weight decision.
  Predeclared criterion before the matched trial. Use the existing
  8-bit mean KL ceiling, 0.00136 nats, on the upper 97.5% bootstrap
  bound across the IQS main windows. Compare the exact design
  arithmetic with served vs default weights, matching FP8-blocked KV,
  activation rules, tokens and FP32 logits. No draft, no frame
  cache or screening. Measure top-1 flips, ΔNLL and tails as well.
  Separate GDP, latent up, latent down, all projections and head
  controls on the first document of each of eight domains.
  Preserve the combined result directly. Screen on those domains
  before the complete main run. Use the assistant mask for chats.
  The earlier 3404-token diagnostic mixed the weight and activation
  changes and cannot make this decision. Keep checkpoint-vs-lossless
  differences and any arithmetic or KV qualification separate.

- **Built (2026-12-18, Codex)** — O3 eight-domain screen on
  `3ac7c31e1` with the full-seed trial (no frame cache in these
  scoring runs). No source changes. RTX 5090, Windows MSVC Release,
  CUDA 13.4, full Nano. `infernix-certify mask <full> --corpus
  eval/corpora/iqs-1/manifest.json --out mask.json` passed, all 64
  windows. With the same corpus `infernix-certify reference <full>
  --design --weights served --windows 4,8,12,16,20,24,28 --out
  served-a.ref` passed (347 s). `infernix-certify prefill <full>
  --lossless --design --weights default --windows 0,4,8,12,16,20,24,28
  --reference main0.ref --reference served-a.ref --out q8-a`
  passed (385 s), 32760 positions. Input hashes, target alignment
  and vocabulary checked. Both sides MXFP8 expert inputs,
  FP8-blocked KV and FP32 logits. No screening, MTP or context reuse.
  - Python 3.11 `tools.quality.iqs.load_arm([q8-a],mask.json)`,
    `point`, `bootstrap_bounds(arm,POLICY)` on 28626 scored rows
    (4134 excluded, no nonfinites). **Fails**. Mean KL .0878111
    (upper .2456804), 1896 flips (6.623%, upper 11.876%), p99.9
    9.74228, max 17.594, clipped mean .015066, mean ΔNLL −.003713
    (upper +.000651). Means and flips in order English reference
    .007023/169, long .006614/186, Chinese .009173/207, German
    .030752/349, code .005333/63, math .013104/78, chat .582750/843
    (3807 scored), tool .001274/1 (249 scored). Python CSV grouped
    by 512 positions showed chat outliers before and after the
    2048 sparse transition. No code mutation. Cause still open.
  - Optimistic sensitivity check via `iqs.resample(np.arange(64),
    "main",iqs.POLICY)` with measured sums, zero elsewhere, divided
    by the maximum 64 × 4095 positions in every draw gives .009591
    mean and .027106 at 97.5% (10000 draws). Even this exceeds
    .00136. Proceed with O3 fallback, implicit weights `served`,
    explicit `--weights default` still selects D4 per D3. Complete
    the actual 64-window measurement and the separate probe rows.
    This does not establish arithmetic accuracy or comparator parity.

- **Built (2026-12-18, Codex)** — `f4cf7cf68` temporary Q8
  attribution switch. `src/core/temporary_switches.{h,cpp}`,
  `src/runtime/engine/{engine,mistral5_instance}.cpp`,
  `src/models/mistral5/load/{trunk,latent}.{cpp,h}`,
  `apps/certify/main.cpp`. This lets one group change while all
  other projections and the head stay at served precision.
  `build_native_target.bat infernix-certify` in §12's confidence
  build passed on RTX 5090 Windows MSVC Release CUDA 13.4.
  `INFERNIX_TMP_MISTRAL5_Q8_GROUP=G infernix-certify prefill
  m1.infernix --lossless --design --weights served --reference-experts
  bf16 --corpus mini.json --reference pilot.ref --out pilot-G`
  passed. Mutating G to invalid without the expert flag returned
  exit 2 naming all five choices. Python 3.11 csv/json checked
  `served+q8-G`, 127 finite positions each. Mean/max KL and flips
  GDP .00002278/.00046536/1, down .00000064/.00000174/0, up
  .00000063/.00000217/0, head .00000799/.00004065/3, all
  projections .00002298/.00047766/1. These slice checks exercise
  the selector. They cannot predict the full model's sensitivity.
  `git diff --cached --check`, links and table widths passed.
  - Full model, same `prefill` and Python commands as the eight-domain
    screen, substituting `--weights served` and `G=head`, `--out head-a`
    (MXFP8 expert inputs). Passed in 388 s with 28626 scored rows,
    no nonfinite. Mean KL .00003129 (upper .00004112), max .00052808,
    p99.9 .00029197, 88 flips (upper .436%), mean ΔNLL +.0000993
    (upper +.0002235). Mean KL × 10⁶ / flips by domain in the
    same order 43.95/20, 44.72/8, 34.44/18, 46.42/20, 13.21/2,
    10.14/3, 27.32/17, 7.90/0. Head alone does not reproduce the
    large chat discrepancy. Projection controls still running. No
    standalone public head quantization setting or acceptance claim.

- **Built (2026-12-19, Codex)** — `f4cf7cf68` control follow-up.
  Full Nano, §14.1 BF16 build with `f67f30f8f` and `5dd020eac`,
  Windows MSVC CUDA 13.4 RTX 5090. FP32 logits here. Same full
  `infernix-certify prefill` and `tools.quality.iqs` calls and
  references as `head-a` above with the switch mutated to
  `INFERNIX_TMP_MISTRAL5_Q8_GROUP=gdp`, output `gdp-a`, 391 s.
  Passed alignment and finiteness checks on 28626 scored rows.
  **GDP alone reproduces the large KL shift**. Mean .087831
  (upper .247347), p99.9 9.6133, max 17.7352, clipped .014693,
  1820 flips (6.358%, upper 11.487%), mean ΔNLL +.002432
  (upper +.010388). Mean KL and flips by domain in the same order
  .007286/163, .006655/181, .009328/195, .027904/311,
  .005049/59, .010662/80, .588407/828, .001122/3.
  Keep the BF16 GDP of the served fallback. This probe does
  not isolate the individual GDP projections or recurrent steps.
  Latent and combined projection controls remain open.
  Table widths, links and `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — Matched controls follow-up,
  `f4cf7cf68` selector, §11 staging build (`10162b907`, served
  fallback pending, staging switch unset). RTX 5090 Windows MSVC
  CUDA 13.4. Same full `infernix-certify prefill` commands and
  `tools.quality.iqs` analysis as `gdp-a`, switch changed to
  `up` and output `up-a`, 396.76 s. Passed input and finiteness
  checks. 28626 scored, 4134 excluded.
  - Latent up alone mean KL .078286 (upper .217940), p99.9
    8.3335, max 15.1576, clipped .014560, 1826 flips
    (6.379%, upper 11.430%), mean ΔNLL +.003163 (upper
    +.014092). Mean KL/flips by domain .007248/170, .006630/174,
    .008409/202, .028658/316, .004698/65, .011901/80,
    .515903/815, .001480/4. **GDP is not the only sensitive
    projection.** No additive attribution. Down and aggregate
    projection controls pending.
  - Ordinary served weights with INT8 KV. Same input and
    references, no selector, omit `--lossless --design`, add
    `--kv-dtype int8 --prefill-chunk 4096 --out a16-int8-a`.
    48.88 s. Mean KL .068522 (upper .193686), p99.9 8.75456,
    max 17.9638, clipped .012202, 1612 flips (5.631%, upper
    10.264%), mean ΔNLL −.004011 (upper −.002290). Domain
    means/flips .004819/129, .004590/166, .006554/182,
    .021284/276, .003853/53, .008778/62, .461519/743,
    .001005/1. All eight ΔNLL means negative. Still large KL.
    Mixes activation, reduction and KV changes. Not O3 evidence.
  - Python NumPy CSV and binary `served-a.ref` probe on whole
    windows including unscored positions. In chat, 509/506/473
    rows above 1 nat for GDP/combined/up. KL correlations .688
    GDP vs combined, .618 up vs combined. Among the combined
    outliers the reference chose ID 34 (`[THINK]` per Tekken)
    60 times, 77 of 813 in the tool window. Mean reference target
    NLL in those rows 8.44/10.51. This does not establish cause.
    No scoring mask or criterion changes. No new code or injected
    source mutation. Links, tables and `git diff --cached --check`
    passed. Reference alignment, activation and KV isolation,
    matched-engine and full-corpus checks remain necessary.

- **Built (2026-12-19, Codex)** — Completed the targeted
  D4(b) projection controls with `f4cf7cf68`, then removed
  `INFERNIX_TMP_MISTRAL5_Q8_GROUP` in `ffc6297e7`.
  `src/core/temporary_switches.cpp`, `src/models/mistral5/load/{latent,trunk}.{h,cpp}`,
  `src/runtime/engine/mistral5_instance.cpp` and `apps/certify/main.cpp`.
  The per-group builds are reproducible at `1b5318cf4` with
  `4a860a415` (ordinary A16, no A8 changes). Windows MSVC
  CUDA 13.4.92, RTX 5090. Same build targets as §11
  `de5fc5c33`. Set the switch to `down` then `projections`
  (all Q8 except the head). Full
  `infernix-certify prefill <full> --lossless --design --weights
  served --corpus eval/corpora/iqs-1/manifest.json --windows
  0,4,8,12,16,20,24,28 --reference main0.ref --reference
  served-a.ref --out <switch>-a`. FP8-blocked, MXFP8 expert
  inputs and FP32 logits. Same Python 3.11 IQS checks as above.
  - Down alone (408 s) 66,060,288 parameters, KL mean
    .079660 (upper .222079), p99.9 9.1104, max 18.4544,
    clipped .014741. 1788 flips (6.246%, upper 11.223%).
    Mean ΔNLL −.003656 (upper −.000780), worse in English
    reference and code. Mean KL and flips by domain
    .007004/160, .006548/170, .009373/203, .028697/318,
    .005078/64, .011042/69, .526043/800, .001200/4.
  - Combined projections (397 s) 2,095,054,848 parameters.
    Mean KL .087770 (upper .245620), p99.9 9.7351, max 17.6113,
    clipped .015036. 1873 flips (6.543%, upper 11.786%). Mean
    ΔNLL −.003813 (upper +.000614), worse in English reference,
    German and code. Mean KL/flips .006979/166, .006559/185,
    .009136/200, .030700/342, .005327/62, .013096/77,
    .582657/840, .001269/1. The .087811 including the Q8
    head was close. Keeping the BF16 head alone does not fix
    the problem.
  - Each ran to completion, finite, 28626 scored, 4134 masked,
    matching resolved metadata and window IDs. Both missed
    the .00136 upper bound. Keep served automatic. No changes
    to criteria or prompt mask, no source faults injected. The
    `projections` arm ran the original binary through completion
    while removing the selector from source. Post-removal build,
    full 64-window and activation comparisons still pending here.
    Links, tables, `git diff --cached --check` passed.

- **Built (2026-12-19, Codex)** — Matched activation and KV
  controls on `64f4468a2`, `1aba53dfa`, `c0a315713` after
  `ffc6297e7`. Files in §9.0 and §9.8. Windows MSVC CUDA
  13.4.92 RTX 5090, §11 `4b070d096` build. Measures A8 at
  every supported width, with both staging switches unset.
  No speculative work. Same inputs as the targeted controls.
  - `infernix-certify verify <full> --reference served-a.ref
    --windows 24` passed IDENTICAL chat-0, 63 s. Then
    `infernix-certify prefill <full> --weights served --kv-dtype
    <kv> --corpus eval/corpora/iqs-1/manifest.json --prefill-chunk
    4096 --windows 0,4,8,12,16,20,24,28 --reference main0.ref
    --reference served-a.ref --out <arm>-a` with
    `--a8-activations` only on the last two arms. Same Python
    3.11 IQS analysis as above. Effective prefill signatures
    mistral5-a16, mistral5-mxfp8, with -fp8-blocked for the
    blocked cases. Finite, 28626 scored, 4134 excluded in each.
    s is reported certify time, including load. Not an isolated
    throughput measurement. Parentheses give 97.5% upper bounds.

  | Arm | KV | s | Mean KL | Clipped | p99.9 / max KL | Flips | ΔNLL |
  |---|---|---:|---|---:|---|---|---|
  | a16-block | fp8-blocked | 49.37 | .068777 (.194019) | .012284 | 8.341 / 17.289 | 1571, 5.488% (10.086%) | −.004124 (−.001887) |
  | a16-bf16 | bf16 | 49.54 | .071182 (.201860) | .012158 | 8.675 / 18.583 | 1610, 5.624% (10.253%) | −.003503 (−.001028) |
  | a8-block | fp8-blocked | 36.87 | .080699 (.224085) | .014760 | 8.387 / 16.706 | 1852, 6.470% (11.402%) | +.000708 (+.005080) |
  | a8-int8 | int8 | 36.93 | .079506 (.222161) | .014645 | 8.661 / 15.453 | 1802, 6.295% (11.362%) | −.000685 (+.002640) |

  - Reference is served with exact products on MXFP8 inputs,
    FP8-blocked cache and FP32 logits. Mean KL by domain in
    the same order as the controls above.
    - A16 blocked .005031, .004630, .006413, .021036, .003972,
      .010352, .461773, .000872. ΔNLL improved in all eight.
    - A16 BF16 .004856, .004517, .006299, .020352, .003905,
      .009959, .481520, .000898. Chat ΔNLL +.002198.
    - A8 blocked .007164, .006699, .010754, .029647, .005560,
      .011865, .529586, .001600. English reference, code and
      chat ΔNLL worse, worst chat +.014009.
    - A8 INT8 .006898, .006829, .009186, .027689, .005112,
      .010138, .526909, .001351. Same three ΔNLL regressions,
      worst chat +.008088. Earlier A16 INT8 mean .068520.
  - Python NumPy on IQS positions (A16 and A8 blocked, combined
    Q8) shows chat divergence already before sparse selection.
    First scored KL above 1 nat at 97/82/38. Peak at
    2520/2520/2085. All eight consecutive blocks of 512
    positions have mean chat KL above .38. Switching just KV
    did not resolve it. Native A8 increased mean KL vs A16
    in all eight blocked domains. Keep A8 opt-in. No fault
    injection, scoring change, automatic promotion, noise
    floor determination or external quality approval. Links,
    tables and `git diff --cached --check` passed.

- **Claimed (2026-12-19, Codex)** — Locate the early chat
  drift above on a complete 40-block prefix. Use the forced IQS
  history at window 24, beginning with positions 0–127. Compare
  both native activation profiles to served, FP8-blocked, MXFP8
  design arithmetic at matched weights. Require the tapped logits
  to agree with public scoring. Track the first differing residual,
  relative error by layer and token, top-10 expert membership changes
  and logits at the same positions. Check the exact and independent
  comparator where available. No change to the gate or its masks.

- **Built (2026-12-19, Codex)** — `ff43682f0` (claims
  `a5c886380`, `1ba0fe435`). `tests/models/mistral5/
  {test_pair_real.cpp,check_prefix_trace.py,test_prefix_trace.py}`.
  Capture 40 post-block 3×3072 BF16 residuals, 28 top-10
  route lists and all 262144 FP32 logits over 128 positions.
  - Windows Python 3.11 `-B -m py_compile` on the two trace
    scripts and `-B -m unittest tests.models.mistral5.test_prefix_trace`
    passed 2/2 including swapped memberships, rank-only changes,
    corrupt capture, nonfinite, changed stream and logit.
    Windows RTX 5090 CUDA 13.4.92 MSVC Release, build §9.8
    `a80315a65` (earlier compilation in §9.0's native A8
    build). `infernix_mistral5_pair_real_test --prefix <full>
    ll-full-1/exact.json chat-prefix-1/<mode> <mode>` passed
    reference, a16, a8, hopper and exact. Each instrumented
    pass reproduced the public Engine's scores. No speculation.
  - `python -B -m tests.models.mistral5.check_prefix_trace
    <checkpoint> <full> ll-full-1 chat-prefix-1 --other a16 a8
    hopper exact`, then replace the final options with
    `--base exact --other reference --llama`. Both passed
    structural checks. Exact logits equal the earlier certified
    capture and reproduce all three chat rows at `b8ff07a2b`.
    Reference is the served design with MXFP8 expert inputs.
    Hopper changes only those inputs to BF16. Native A16
    and A8 use served weights. All four use FP8-blocked KV.
    Exact uses lossless BF16 weights and KV. Unmasked,
    diagnostic KL from left to right. First is zero-based
    block of the first residual and first route difference.

  | Pair | First | RMS relative L2 at blocks 0 / 3 / 39 | Peak L2 | Changed sets / replacements | Top-1 of 128 | Mean / max KL @ token | Peak logit Δ |
  |---|---|---|---:|---|---:|---|---:|
  | reference → a16 | 0/3 | 0.01212 / 0.02722 / 0.18738 | 0.8364 | 1270/1533 | 113 | 0.132314 / 4.8694 @ 96 | 8.2192 |
  | reference → a8 | 0/3 | 0.00194 / 0.01881 / 0.24646 | 1.5794 | 1360/1797 | 112 | 0.247058 / 8.9845 @ 96 | 11.7425 |
  | reference → hopper | 3/4 | 0.00000 / 0.01080 / 0.22967 | 1.5681 | 1300/1695 | 113 | 0.206687 / 6.1982 @ 96 | 11.0624 |
  | reference → exact | 0/3 | 0.01686 / 0.03328 / 0.20559 | 0.9364 | 1440/1789 | 114 | 0.150164 / 3.6377 @ 101 | 9.1864 |
  | exact → reference | 0/3 | 0.01677 / 0.03319 / 0.20370 | 0.9910 | 1440/1789 | 114 | 0.137403 / 1.9193 @ 115 | 9.1864 |

  - Of 3584 sets, block 37 changed most for all four
    comparisons to reference, respectively 74/83/79/80 of
    128. Replacements at tokens 0,31,82,97,102,127 in
    those comparisons were 4/15/12/7/6/17, 2/17/16/8/10/24,
    3/14/12/8/9/16 and 7/12/18/7/8/18. Rank changes alone
    do not count. Native A8 was closer at the first block
    and further away at the end. Changing just the expert
    input convention first affected block 3, the first MoE.
    Drift appears before sparse pruning. No single faulty
    layer or quality acceptance follows from this trace.
  - Native replay on the same build.
    `INFERNIX_TEST_MISTRAL5_ARTIFACT=<full>
    infernix_mistral5_pair_real_test --native <full>
    ll-full-1/exact.json native-iqs-1/<profile> <profile>`.
    Profile exact uses BF16 weights and KV. Profile served
    uses serving weight scales and INT8 KV. Both A16
    reproducible execution and FP32 logits. Causal scoring,
    then cold captured generation forced to the same IDs
    from one input token, K0 then K1, batch 1. Each mode
    runs windows 0/8/16/24, all 128 observations per
    history. No exclusions. No timing claim.
  - `tools/mistral5/reference/{llama_check.py,README.md}`
    and `tests/models/mistral5/test_r1_captures.py`.
    Python 3.11 `-B -m py_compile` on both Python files
    and `-B -m unittest tests.models.mistral5.test_r1_captures`
    passed 11/11 including native shape truncation,
    NaN and the ΔNLL sign check. `python -B -c` calling
    `compare_native` via README Native generation commands
    after each replay. Same unmasked measures as
    `b8ff07a2b` with reference→native KL, positive ΔNLL
    means native assigned the target less probability.
    Lossless denotes exact Engine, batch and single are
    the two pinned CPU llama.cpp captures. These anchors
    match weight and KV formats only for the exact profile.
  - Passed both profiles. All 134217728 target logits
    per profile matched bit for bit between scoring and
    generation, with and without drafting. K1 accepted
    exact 29/97, 13/113, 31/95, 22/104. Served 29/97,
    14/112, 32/94, 24/102. These forced outcomes do
    not measure unconstrained sampling acceptance.

  | Native | Window | Reference | Matches | Mean KL | Peak KL @ position | Mean ΔNLL | Peak abs ΔNLL | Peak abs logit Δ |
  |---|---|---|---:|---:|---|---:|---:|---:|
  | exact | en-ref-0 | lossless | 127 | 0.00092952 | 0.011575 @ 24 | -0.0056886 | 0.30126 | 1.0645 |
  | exact | zh-0 | lossless | 124 | 0.0027417 | 0.035577 @ 31 | 0.0079257 | 0.39023 | 1.0436 |
  | exact | code-0 | lossless | 126 | 0.0025916 | 0.040232 @ 44 | 0.014353 | 0.37017 | 1.3425 |
  | exact | chat-0 | lossless | 124 | 0.045896 | 0.86701 @ 96 | 0.054413 | 3.8843 | 8.0441 |
  | exact | en-ref-0 | batch | 128 | 0.0015147 | 0.013315 @ 26 | 0.0033720 | 0.40590 | 1.3335 |
  | exact | zh-0 | batch | 122 | 0.0037914 | 0.079321 @ 97 | 0.0018917 | 0.40676 | 5.5250 |
  | exact | code-0 | batch | 127 | 0.0028752 | 0.052761 @ 17 | 0.016886 | 0.55248 | 2.3053 |
  | exact | chat-0 | batch | 118 | 0.035754 | 0.77764 @ 52 | 0.048947 | 3.8195 | 6.1050 |
  | exact | en-ref-0 | single | 126 | 0.0015392 | 0.011261 @ 54 | 0.000061645 | 0.32849 | 1.0486 |
  | exact | zh-0 | single | 122 | 0.0027593 | 0.040060 @ 31 | 0.0035175 | 0.38183 | 2.8138 |
  | exact | code-0 | single | 126 | 0.0031146 | 0.043896 @ 44 | 0.012650 | 0.53308 | 1.5477 |
  | exact | chat-0 | single | 120 | 0.056227 | 1.6724 @ 96 | 0.082279 | 4.5996 | 7.4563 |
  | served | en-ref-0 | lossless | 124 | 0.0034752 | 0.027755 @ 54 | -0.014034 | 0.55174 | 1.2113 |
  | served | zh-0 | lossless | 120 | 0.0070241 | 0.11141 @ 31 | 0.0074361 | 0.58652 | 6.7602 |
  | served | code-0 | lossless | 124 | 0.0059171 | 0.059018 @ 0 | -0.0063488 | 0.45306 | 2.1158 |
  | served | chat-0 | lossless | 114 | 0.13482 | 2.5556 @ 96 | 0.12794 | 3.2252 | 9.4452 |
  | served | en-ref-0 | batch | 125 | 0.0030612 | 0.019663 @ 1 | -0.0049733 | 0.37993 | 1.0158 |
  | served | zh-0 | batch | 121 | 0.0069398 | 0.079696 @ 97 | 0.0014020 | 0.74052 | 6.4129 |
  | served | code-0 | batch | 123 | 0.0066179 | 0.068819 @ 19 | -0.0038161 | 0.91573 | 1.9476 |
  | served | chat-0 | batch | 114 | 0.13256 | 2.5015 @ 56 | 0.12247 | 2.6554 | 9.3703 |
  | served | en-ref-0 | single | 123 | 0.0031972 | 0.018120 @ 10 | -0.0082837 | 0.30258 | 1.0729 |
  | served | zh-0 | single | 118 | 0.0068064 | 0.075577 @ 31 | 0.0030278 | 0.61715 | 6.8374 |
  | served | code-0 | single | 123 | 0.0064889 | 0.048726 @ 0 | -0.0080521 | 0.89633 | 1.7850 |
  | served | chat-0 | single | 112 | 0.14669 | 2.2463 @ 96 | 0.15580 | 3.4107 | 9.3663 |

  - Equal-length means across all 512 observations.
    Matches, KL, ΔNLL in reference order lossless, batch,
    single for exact 501/.013040/+.017751,
    495/.010984/+.017774, 494/.015910/+.024627.
    Served 482/.037810/+.028748, 483/.037294/+.028771,
    476/.040796/+.035624. The matched exact profile lost
    target NLL to both llama.cpp modes in each window.
    Served improved English and code but lost more on chat,
    including +.15580 vs single in that window. No change
    to thresholds, no approval for wider histories or
    product quality. Links, tables and
    `git diff --cached --check` passed.

- **Built (2026-12-18, Codex)** — `49fdbfb6a` after `98cf252fd`.
  In `tools/quality/iqs.py`, `tests/quality/test_iqs.py` and
  `docs/maintainer/model-quality.md`, require the same identified
  baseline across separately evaluated parts of a Nano arm.
  Python 3.11 `python -m py_compile tools/quality/iqs.py
  tests/quality/test_iqs.py tests/test_certify_reference_args.py
  tools/bench/mistral5_drafting.py` passed. `python -B -m pytest
  -p no:cacheprovider -q tests/quality/test_iqs.py --tb=short`
  41/41 passed. Mixed reference KV and missing metadata mutations
  caught. Links, table widths and `git diff --cached --check` passed.
  - Full Nano, same 5090, Windows MSVC CUDA 13.4 Release,
    `build_native_target.bat infernix-certify infernix-serve
    infernix_ops_offloaded_moe_test` passed on `3ac7c31e1` with the
    full-seed trial. `infernix-certify verify <full> --reference
    main0.ref --windows 0` **IDENTICAL**. Both
    `infernix-certify {prefill,decode} <full> --corpus
    eval/corpora/iqs-1/manifest.json --reference main0.ref --weights
    default --kv-dtype int8 --windows 0 --prefill-chunk 4096
    --out default-<arm>-0` passed. Python csv all positions mean/max
    KL, flips and mean ΔNLL prefill .00484657/.350218, 139/4095,
    −.00245970, decode .00306623/.045578, 7/256, −.00659639.
    One English document, mixed weight, activation and KV changes.
    No claim of meeting IQS, no speculative verification in these arms.
  - Same build `infernix_ops_offloaded_moe_test.exe offloaded_moe_layer
    --idle-only` passed in 257 s with a 595 s bound after the 246 s
    timeout in §9.8. This broader shared-service check includes
    non-Nano banks. Largest post-wake idle excess 16.12 ms (12
    experts, one column, top ten, 60 ms idle, median +.97 ms).
    Trailing rows tested with wide routing agreed. Diagnostic
    changes of routing are not required to match (last 8/512
    example, 89905/204800 changed when routed alone).

- **Built (2026-12-18, Codex)** — `98cf252fd`, claim `367c142b1`.
  `apps/certify/{main,iqs_corpus}.cpp`, `tools/quality/iqs.py`,
  `tests/{test_certify_reference_args,quality/test_iqs}.py`,
  `docs/maintainer/model-quality.md`. IQS records effective Nano
  weights and reference expert arithmetic. Verify restores both,
  including explicit BF16 KV vs automatic FP8-blocked. The latter
  uses 8-bit ceilings for KV-only disclosure. Native IQS chat
  encoding maps unsupported thinking-off to low effort and adds
  non-rendered IDs in order to anonymous calls and results. The
  orphan results in tools-5 occur after the scored prefix. Its
  preceding assistant already supplies the required 4096 tokens.
  No input padding. These choices affect token identities.
  - Windows i9-13900K, RTX 5090 CUDA 13.4 MSVC Release,
    `build_native_target.bat infernix-certify infernix-serve` passed.
    Python 3.11 `python -B tests/test_certify_{capture,reference,corpus}_args.py
    <exe>` (expand separately) all passed. `python -m py_compile`
    on the three Python files and `tools/bench/mistral5_drafting.py`,
    `python -B -m pytest -p no:cacheprovider -q tests/quality/test_iqs.py`
    passed 41/41. Mutated weight set, expert type, recorded
    identity, override on verify and missing KV class all caught.
  - `<exe>` = Release infernix-certify. Windows under
    `codex-score-1218/quality-01`, `mini.json` = IQS en-ref-0,
    128 tokens, eight forced tokens at 32 and 96. Ran
    `<exe> reference <M1> --corpus mini.json --design --weights served
    --reference-experts bf16 --out pilot.ref` and
    `<exe> verify <M1> --reference pilot.ref` identical. Both
    `<exe> {prefill,decode} <M1> --corpus mini.json --reference
    pilot.ref --weights default --kv-dtype int8 --out <arm>` passed.
    Python csv mean/max KL, flips and mean ΔNLL on all rows
    prefill 3.1433e-5/4.4949e-4, 2/127, +.0011904,
    decode 1.8728e-5/2.8321e-5, 0/16, −.0032643.
    `<exe> reference <full> --corpus eval/corpora/iqs-1/manifest.json
    --windows 0 --design --weights served --out main0.ref` passed.
    All 64 main windows rendered to length. Only en-ref-0 scored,
    49.984 s (60.884 s overall), MXFP8 experts and FP8-blocked
    KV recorded. No broad quality verdict from this pilot.
    `git diff --cached --check`, design links and tables passed.

- **Built (2026-12-18, Codex)** — `ffd726964` (claim `7905bfe0a`).
  O17 exact 4,5 pilot, independent CPU engine, fixed inputs.
  Files `tools/mistral5/reference/{llama_capture.cpp,llama_check.py,README.md}`
  and `tests/models/mistral5/test_r1_captures.py`.
  - Windows i9-13900K, MSVC 18 Release. `git -C <comparison-src> rev-parse HEAD`
    initially refused network ownership. Read the two shallow pins and
    used command-scoped `-c safe.directory=<UNC checkout>` for that
    command and `git archive --format=tar --prefix=llama-80ca635e/ -o <tar>
    80ca635e13fe0baadbb82861e5937b0400ce7ba2`, then
    `tar.exe -xf <tar> -C <work>`. NInfer-all HEAD
    `8c6106bb0d9ae8120a1aba95e21dcc16fb6b6b2c` checked only.
    No shared checkout changes. WSL R1 Python 3.11,
    `OMP_NUM_THREADS=6 python -B convert_hf_to_gguf.py <M1>/exact
    --mistral-format --outtype bf16 --outfile m1-llama-bf16.gguf`
    passed (5,198,847,104 B). Community template warning, no rendering used.
  - `cmake -S llama-80ca635e -B llama-cpu-build -G Ninja
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON
    -DGGML_CUDA=OFF -DGGML_OPENMP=OFF -DGGML_CCACHE=OFF -DLLAMA_BUILD_TESTS=OFF
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF
    -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_UI=OFF`
    and `cmake --build llama-cpu-build -j --target llama-perplexity llama-completion`
    passed. Pthread and AVX512 probes negative, CMake policy and archive
    version warnings. `cl /EHsc /MD /std:c++20 /O2 /Iinclude /Iggml/include
    llama_capture.cpp <build>/src/llama.lib /Fe:<build>/bin/nano-llama-capture.exe`
    passed (paths relative to checkout). README history command with
    `nano-llama-capture <gguf> <history> <capture>` succeeded, CPU fallback
    from CPU_REPACK for 47 tensors. Eight threads, BF16 KV, no flash,
    71 IDs as batch and singletons, R1-EB and exact-lossless controls.
  - Python 3.11 Windows, `python -m py_compile` on the checker and test,
    `python -B -m unittest tests.models.mistral5.test_r1_captures`
    9/9 including scale and both code mutations, GDP step indexing
    and switched winner. `PYTHONPATH=<checkout>/gguf-py OMP_NUM_THREADS=4
    python -B -m tools.mistral5.reference.llama_check <M1> <gguf> <capture>`
    initially failed at hc_head_read. The checker applied sigmoid in
    BF16 before expansion. Pinned conversion/base.py:1647 promotes
    before transforming. Fixed the checker. Repeated with exact
    equality, passed all 2,097 source → 49 stored tensors, 1,024
    expert matrices including every code and E8M0 byte. All 262,144
    rendered token byte strings identical. Both runs gave the same
    logit report. `git diff --cached --check`, links and table widths passed.
  - Reference → llama.cpp over 262,144 logits per position. Top-1
    matches, mean/max KL in nats, max absolute difference
    - Fork batch 70/71 (different at 44), 7.32e-5/0.001289, 0.31547.
      Fork suffix 8/8, 1.38e-4/0.000911, 0.21040.
    - Engine batch 9/9, 3.87e-5/4.94e-5, 0.06150.
      Engine suffix 8/8, 3.99e-5/4.95e-5, 0.06115.
    - llama.cpp batch → singleton 71/71, 9.41e-7/2.55e-6, 0.01351.
      Singleton includes prompt, whereas the other two decode after
      batched prompts. No served scale handling in this slice,
      full-trunk quality, MTP, vision, template or timing approval.

- **Claimed (2026-12-19, Codex)** — Extend the O17 llama.cpp
  check to the complete text trunk on the pinned BF16 conversion.
  Account for all 40 blocks and the original checkpoint's per-group
  scales. This converter drops the scaled BF16 matrices' scale
  metadata, so compare that artifact to **exact weights**. Check
  all vocabulary bytes, routed weights and GDP order before
  interpreting logits. Start with the same frozen IQS English,
  Chinese, code and chat histories through both engines. Report
  batch and singleton top-1 changes, KL and target ΔNLL. Keep
  the converter and comparator separate from product inference.

- **Built (2026-12-19, Codex)** — `b8ff07a2b` (claim
  `1f93b0426`). `tools/mistral5/reference/{llama_check.py,
  README.md}` and `tests/models/mistral5/test_r1_captures.py`.
  O17 extends the exact pilot `ffd726964` to every text
  block of the pinned llama.cpp `80ca635e`. Check direct
  and reshaped tensors, discarded scale planes, every
  routed matrix, vocabulary and exact histories before
  summarizing logits.
  - Windows i9-13900K, Python 3.11.15. `python -B -m py_compile`
    on those two Python files and `python -B -m unittest
    tests.models.mistral5.test_r1_captures` passed, 11 tests.
    Includes swapped codes, changed scale, bad mixed pattern,
    changed history, invalid position, NaN and altered singleton
    logits. Python `-B -` source-key check using block_positions,
    tensors and the checkpoint index accounted for all 58504 text
    tensors, 960 direct, 104 scale planes, no missing or extra
    keys. Conversion log check found 992 individual names and
    no individual lines for the 56 grouped expert banks.
  - WSL R1 Python 3.11, CUDA hidden, OMP 6,
    `python -B convert_hf_to_gguf.py <checkpoint> --mistral-format
    --outtype bf16 --outfile ll-full-1/trunk.gguf`, passed,
    58024733888 B (394 BF16, 598 FP32, 56 MXFP4).
    Windows RTX 5090 MSVC Release CUDA 13.4
    `infernix-certify capture <full> --corpus
    eval/corpora/iqs-1/manifest.json --out ll-full-1/exact
    --windows 0,8,16,24 --tokens 129 --every 1` passed.
    BF16 KV lossless, exact weights, FP32 logits, 536870912 B.
    PowerShell ConvertFrom-Json checked IDs and row counts,
    Get-ChildItem sizes and Get-Content conversion log. Windows
    MSVC CPU Release `nano-llama-capture.exe trunk.gguf <id>.ids
    <id>` passed for en-ref-0, zh-0, code-0, chat-0. Eight
    threads, flash off, BF16 KV, 129 input tokens in one batch
    or one at a time. No cache sharing. No speed comparison.
  - Windows Python 3.11, `PYTHONPATH=<checkout>/gguf-py
    CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4 python -B -m
    tools.mistral5.reference.llama_check --full <checkpoint>
    ll-full-1/trunk.gguf ll-full-1`. Passed audit, all 1048
    GGUF tensors and 28672 expert matrices, exact scales and
    codes. Confirmed 104 uncarried projection scale planes.
    All 262144 token byte strings matched in all four captures.
    Same command without `--full`, with `<M1> m1-llama-bf16.gguf
    llama-m1-1` passed, reproducing the 2097→49 pilot, all
    1024 expert matrices and vocabulary, including the same
    batch top-1 difference at 44 against the fork.
  - Each row covers all positions 0–127, no IQS exclusion
    mask or truncation to top logits. Exact is Infernix
    lossless, batch/single are llama.cpp. For X vs Y report
    top-1 matches, KL(X∥Y) in nats, target NLL(Y) − NLL(X),
    and largest absolute logit delta over the full vocabulary.

  | Window | X vs Y | Matches | Mean KL | Peak KL @ position | Mean ΔNLL | Peak abs ΔNLL | Peak abs logit Δ |
  |---|---|---:|---:|---:|---:|---:|---:|
  | en-ref-0 | exact vs batch | 127 | 0.0012894 | 0.014549 @ 40 | -0.0090607 | 0.70716 | 0.97877 |
  | zh-0 | exact vs batch | 123 | 0.0041134 | 0.084931 @ 97 | 0.0060340 | 0.46760 | 5.9340 |
  | code-0 | exact vs batch | 127 | 0.0027950 | 0.031847 @ 17 | -0.0025327 | 0.46267 | 1.8148 |
  | chat-0 | exact vs batch | 120 | 0.029503 | 0.67193 @ 60 | 0.0054657 | 2.6228 | 6.4210 |
  | en-ref-0 | exact vs single | 127 | 0.0014169 | 0.012208 @ 54 | -0.0057503 | 0.49031 | 0.88962 |
  | zh-0 | exact vs single | 123 | 0.0028243 | 0.028330 @ 31 | 0.0044082 | 0.46513 | 2.8192 |
  | code-0 | exact vs single | 126 | 0.0021727 | 0.025658 @ 0 | 0.0017033 | 0.44327 | 1.4897 |
  | chat-0 | exact vs single | 123 | 0.046919 | 1.9425 @ 96 | -0.027866 | 3.0690 | 7.2995 |
  | en-ref-0 | batch vs single | 126 | 0.00085086 | 0.014355 @ 10 | 0.0033104 | 0.26019 | 0.81958 |
  | zh-0 | batch vs single | 124 | 0.0031585 | 0.079470 @ 97 | -0.0016258 | 0.33978 | 5.1801 |
  | code-0 | batch vs single | 127 | 0.0028139 | 0.042003 @ 17 | 0.0042360 | 0.25738 | 1.7067 |
  | chat-0 | batch vs single | 122 | 0.036401 | 1.5204 @ 96 | -0.033332 | 3.2069 | 6.2472 |

  - Equal-length pooled summaries (512 rows, arithmetic mean
    of per-window means). Exact vs batch 497 matches, KL
    .009425, ΔNLL −.000023. Exact vs single 499 matches,
    KL .013333, ΔNLL −.006876. Batch vs single 499 matches,
    KL .010806, ΔNLL −.006853. Largest KL and NLL deviations
    all in chat. Within-llama.cpp differences give context,
    no threshold change. This is a limited exact-weight
    cross-engine check. No equivalence claim, served-weight
    or fast-route qualification, sparse selection at long
    context, MTP or vision check. Links, tables and
    `git diff --cached --check` passed.

- **Claimed (2026-12-19, Codex)** — Extend O17 to the
  native Engine and the actual MTP verification path. Replay
  the four pinned 129-token histories on exact BF16 and served
  INT8 KV profiles. Compare every target logit across plain
  generation, K1 and scoring on each invariant profile. Require
  real acceptance and corrections. Report full-vocabulary
  KL, flips, target NLL and extremes against lossless and
  both llama.cpp modes. Only the exact-weight arm matches
  the GGUF weight representation. Treat the served comparison
  as an end-to-end diagnostic, separate from the O3 gate.

- **Built (2026-12-18, Codex)** — Full-depth blocked-reference
  pilot for `aafe0c8da` using `apps/perplexity/main.cpp` on
  `08de01cc9` (proposal trial in this binary unused by scoring).
  Same §14.4 four streams, first 2048 characters, 3404 targets
  across 6 windows, RTX 5090 CUDA 13.4.92 Release. Build and
  hardware at `8826ab9f9`, full model and base at `08de01cc9`.
  ```powershell
  $folder="$base\pilot-2048"
  $exe='.\build-windows\apps\Release\infernix-perplexity.exe'
  $p=@($env:INFERNIX_TEST_MISTRAL5_FULL,'--corpus',"$folder\manifest.json",'--context','1024','--stride','512','--prefill-chunk','512')
  & $exe @p --reference --weights served --kl-reference "$folder\lossless.top" --save-top-tokens "$folder\reference-blocked.top" --output "$folder\reference-blocked"
  foreach ($cache in 'int8','fp8-blocked') {
      & $exe @p --weights default --kv-dtype $cache --kl-reference "$folder\reference-blocked.top" --output "$folder\default-$cache-vs-blocked"
  }
  ```
  All passed. Windows venv `python.exe -B -` read the report JSONs,
  weighted by scored positions. CLI selected fp8-blocked with
  MXFP8 experts for the served reference. Top-256 KL, agreement
  over the same histories. Scoring time excludes startup.

  | Run vs reference | PPL | ΔNLL | KL mean / median / p99 / max | Top-1 | Seconds |
  | --- | ---: | ---: | --- | ---: | ---: |
  | Served blocked vs lossless | 7.744315 | +.003913 | .006430 / .003215 / .049169 / .242557 | 95.24% | 65.70 |
  | Default INT8 vs served blocked | 7.720721 | −.003051 | .004975 / .002142 / .039583 / .194253 | 96.36% | 13.72 |
  | Default blocked vs served blocked | 7.733032 | −.001458 | .005087 / .002273 / .041292 / .281478 | 96.42% | 13.71 |

  Domain ΔNLL in Chinese reference / English long form / English
  reference / code order. Served blocked vs lossless
  +.007427/+.006065/−.001822/−.002857, vs previous served BF16 KV
  +.005064/+.006121/−.001377/−.002717. Default INT8 and blocked vs
  served blocked respectively −.006002/−.005644/+.001656/+.003423
  and −.003632/−.003182/+.002234/+.002969. The lossless baseline
  was 7.714073. Codec and weight controls only, no source mutation.
  Neither standard corpus mode nor external full-depth parity
  established by this short pilot.

- **Built (2026-12-18, Codex)** — Native residual control for
  `8826ab9f9` on the same full-vocabulary, two-block R1-E8 slice.
  Same files, artifact, hardware and tools as that record.
  Repeated its WSL, paired Engine and upstream checker commands
  with `$tag='R1-E8-64-native-norm'` and added
  `--native-wide-reads --native-wide-norm` to `run_r1.sh`.
  Passed, 40 native branch checks and 50 native norm calls.
  Control only. The unmodified fork remains the baseline.
  - Changing just these fork choices moved its sixth free token
    from 10087 to 96721. The two free continuations now match,
    8/8 forced decode winners but only 8/9 prefill winners.
    Mean KL vs prefill/decode .00001695/.00001624 and peaks
    .00002028/.00002012. Histories differ from the original
    comparison after the changed token, so these aggregates
    cannot isolate its cost. Worst prefill stream relative L2
    .24151 at 60. One stream now exact, the other five still
    exceed the fork's own variation. Engine scoring and forced
    generation matched. No full-depth external qualification.

- **Built (2026-12-18, Codex)** — `8826ab9f9`,
  `tests/models/mistral5/{test_pair_real.cpp,test_r1_captures.py}`
  and `tools/mistral5/{upstream_check.py,reference/README.md}`.
  R1-E8 control. Exact dense weights, explicit BF16 expert inputs,
  blocked FP8 KV. Full-vocabulary 4,5 slice, same Windows RTX 5090
  sm_120a, MSVC Release CUDA 13.4.92, pinned WSL R1 and paths as
  the long check below. `$py` is the Windows venv Python 3.11.
  ```powershell
  & $py -m py_compile tools/mistral5/upstream_check.py tests/models/mistral5/test_r1_captures.py
  & $py -B -m pytest -q tests/models/mistral5/test_r1_captures.py
  .\build_native_target.bat infernix_mistral5_pair_real_test infernix_mistral5_chain_real_test infernix_mistral5_prefill_real_test infernix_mistral5_multimodal_real_test infernix-serve infernix infernix_bench infernix-perplexity
  $tag='R1-E8-64'
  wsl.exe --exec timeout -k 10s 315s bash "$code/run_r1.sh" "$linux/exact" "$linux/$tag" --ids "$code/r1_prompt_ids.json" --prompt-tokens 64 --kv-cache-dtype fp8_ds_mla --repeat
  $env:INFERNIX_TEST_MISTRAL5_SLICE="$slice\m1.infernix"
  $env:INFERNIX_TEST_MISTRAL5_REFERENCE='1'
  $env:INFERNIX_TEST_MISTRAL5_R1="$slice\$tag"
  $env:INFERNIX_TEST_MISTRAL5_TRACE="$slice\engine-$tag"
  .\build-windows\tests\Release\infernix_mistral5_pair_real_test.exe
  & $py -B -m tools.mistral5.upstream_check --source "$slice\served" --r1 "$slice\$tag" --engine "$slice\engine-$tag" --out "$slice\compare-$tag.json"
  ```
  All commands passed, 8 unit tests and 15 subtests. Wrong weight
  layout, cache or expert mode rejected. Auto KV picked blocked,
  replacing BF16 expert inputs by MXFP8 changed logits consistently
  across widths. R1 reported unquantized BF16 QKV, GDP, indexer
  and shared expert projections and the SM90 MXFP4 × BF16 branch.
  Engine converted zero matrices. Matching internal blocks and all
  forced rows. **Greedy mismatch** at position 68, output index 5,
  fork 10087 vs Engine 96721. Prefill/decode agreement 8/9 and 7/8,
  mean KL .00014517/.00015958, max .00090589/.00092253 at 70.
  Max stream relative L2 .21291 at 70 vs prefill, .24131 at 60
  vs decode. All six exceeded repeat and five exceeded the fork's
  own decode-vs-prefill variation. `$py -B -` memmapped the Engine
  `logits.f32` at position 68 in the EB-lossless, E8-64 and S8-64
  reports. On the same history, score(10087) − score(96721) was
  +.012172, −.001492 and +.001938. The exact-weight Engine
  decision changes with cache storage. Further upstream controls
  needed. No release or full-depth match claimed.

- **Built (2026-12-18, Codex)** — `393688c68`,
  `tools/mistral5/reference/{r1_capture.py,README.md}` and
  `tests/models/mistral5/check_sparse_trace.py`. Extended
  `--probe-sparse` with the fork's BF16 gate inputs and actual
  512 FP32 routing logits. Machine, source, tools and variables
  as in the original 2048-token run below. Ran
  ```powershell
  $py='E:\Infernix\.local\venv311-cuda\Scripts\python.exe'
  & $py -m py_compile tests/models/mistral5/check_sparse_trace.py tools/mistral5/reference/r1_capture.py
  $tag='R1-SB-2048-gate'
  wsl.exe --exec timeout -k 10s 315s bash "$code/run_r1.sh" "$linux/served" "$linux/$tag" --ids "$linux/prompt-2048.json" --prompt-tokens 2048 --kv-cache-dtype bfloat16 --repeat --probe-sparse
  $engine="$slice\engine-R1-SB-2048"
  $env:OMP_NUM_THREADS='2'
  & $py -B -m tools.mistral5.upstream_check --source "$slice\served" --r1 "$slice\$tag" --engine $engine --out "$slice\compare-$tag.json"
  & $py -B tests/models/mistral5/check_sparse_trace.py --source "$slice\served" --r1 "$slice\$tag" --engine $engine
  ```
  Passed. Same prompt, generated history and Engine trace. Compared
  JSON rows in order against `d8f6e8306` below, zero changes to
  the 114 exchanges, control and either original oracle's IDs.
  R1 prefill/decode winners 9/9 and 8/8, mean KL .00007126/.00007343
  (changed slightly), max .00013857 at 2047. Worst stream relative
  L2 still .30450 at 1368. Replay on the fork's recorded gate inputs
  and separately on its logits reproduced all 115 ordered top tens.
  Exact dot vs recorded logits max absolute 1.91e−6.
  - Substituting **only** a single post-gain BF16 cast on the fork
    streams reproduced all 353280 observed gate words and all 115
    ordered top tens. Native double rounding on these same streams
    differed in 93529 words across 115/115 rows (567–1247 per row)
    and 37 expert sets. Thus the upstream streams plus this local
    rounding difference suffice to reproduce the observed choices.
    This is a diagnostic of the fused Triton implementation. Retain
    the native SQ5 rounding contract (§9.4, §14.1 and lossless-route
    §2d) for Engine execution. It does not explain all GDP drift or
    qualify the complete model. No production arithmetic changed.

- **Built (2026-12-18, Codex)** — Extended the `8f1e73860` check
  using `tests/models/mistral5/check_sparse_trace.py` from
  `ca69e0fa3` and the original R1-SB-2048 capture below. No new
  production change. Windows CPU, venv 3.11, OMP_NUM_THREADS=2,
  `$slice` as below, ran
  ```powershell
  & 'E:\Infernix\.local\venv311-cuda\Scripts\python.exe' -B tests/models/mistral5/check_sparse_trace.py --source "$slice\served" --r1 "$slice\R1-SB-2048" --engine "$slice\engine-R1-SB-2048"
  ```
  All 115 ordered top tens reproduced on Engine operands, including
  token 0 as a control. On the 114 disputed tokens, substituting
  the fork's post-GDP streams into the same exact read, projection
  and routing oracle gave the fork's set on 77 (66 in order), the
  Engine's on 32 and a third set on five. No exact ties between
  tenth and eleventh. At 1368, the largest residual error, this
  substitution alone changes 230 to 397, gap .00003141→.00062919.
  Grouped JSON rows by ordered and set equality, then min/max
  gaps. **37 exchanges still need attribution** beyond changing
  streams. No source mutation.

- **Built (2026-12-18, Codex)** — Long paired sparse check, claim
  `568c0f3e9`. Used the existing pair runner
  `tests/models/mistral5/test_pair_real.cpp`, `tools/mistral5/{reference/{run_r1.sh,r1_capture.py},upstream_check.py}`
  (checker `865f13b23`, exact products `a1d5657f5`). Windows
  RTX 5090 sm_120a, CUDA 13.4.92, MSVC Release, WSL pinned fork
  `16916ca8d880553d3fa46e40715654c1b6d2f2c3`. Full 262144 vocabulary
  of the 4,5 slice. M1 unmodified residual read, served MXFP8
  matrices, BF16 expert inputs, BF16 KV. Used the §9.10 elementwise
  build. Commands (Windows Python 3.11.15).
  ```powershell
  $slice='E:\Infernix\.local\nemochonk\slices\codex-m1-1218'
  $linux='/mnt/e/Infernix/.local/nemochonk/slices/codex-m1-1218'
  $code='/mnt/e/Infernix/.local/wt-mistral5-design/tools/mistral5/reference'
  $tag='R1-SB-2048'
  wsl --exec timeout -k 10s 315s bash "$code/run_r1.sh" "$linux/served" "$linux/$tag" --ids "$linux/prompt-2048.json" --prompt-tokens 2048 --kv-cache-dtype bfloat16 --repeat --probe-sparse
  wsl --exec timeout -k 10s 225s bash "$code/run_r1.sh" "$linux/served" "$linux/R1-S8-64" --ids "$code/r1_prompt_ids.json" --prompt-tokens 64 --kv-cache-dtype fp8_ds_mla --repeat
  $env:INFERNIX_TEST_MISTRAL5_SLICE="$slice\m1.infernix"
  $env:INFERNIX_TEST_MISTRAL5_REFERENCE='1'
  $env:INFERNIX_TEST_MISTRAL5_R1="$slice\$tag"
  $env:INFERNIX_TEST_MISTRAL5_TRACE="$slice\engine-$tag"
  .\build-windows\tests\Release\infernix_mistral5_pair_real_test.exe
  & 'E:\Infernix\.local\venv311-cuda\Scripts\python.exe' -B -m tools.mistral5.upstream_check --source "$slice\served" --r1 "$slice\$tag" --engine "$slice\engine-$tag" --out "$slice\compare-$tag.json"
  ```
  - Both captures finite. S8 is capture only. SB pair passed
    internal identity and history checks. 2055 inputs, both blocks'
    six BF16 streams unchanged between Engine passes, all eight
    forced FP32 vocabulary rows identical. Across engines free IDs
    identical, 9/9 winners at 0 and 2047–2054 vs full prefill,
    8/8 vs decode. Mean/max KL 7.179e-5/1.386e-4 and
    7.296e-5/1.386e-4 respectively, max absolute logit differences
    0.08517/0.08517 at 2047. The fork's own decode versus prefill
    mean/max KL 2.265e-5/2.883e-5. Repeat versus prefill all 2055
    winners unchanged, mean/max KL 1.586e-7/8.709e-6.
  - **External stream gate failed** despite winner agreement. Max
    relative L2 by stream 0.01048/0.00556/0.00256 after GDP and
    0.01278/0.30450/0.04093 after sparse, all six over both fork
    spreads. The worst was at 1368 (fork decode/prefill maximum
    0.01957, repeat maximum 0.01103). One expert swapped on each
    of 114 rows, including 230 vs 397 there. The other 1941 rows
    reached 0.06392 on that stream. No swaps at or beyond 2045.
    V differed in 471385 values, but rounding V through FP16 would
    change zero fork and one Engine value. No fork repeat V or
    expert changes. Read `compare-R1-SB-2048.json` by stream,
    position and exchange count. No new source mutation. This does
    not establish sparse ID equality, attribute all 114 exchanges
    or qualify full Nano. The two full-model tests deferred after
    WSL exceeded the window's conservative RAM threshold.

- **Built (2026-12-18, Codex)** — `6bac1afda`, oracle
  `ca69e0fa3`, claim `5ab3e4bd4`. Sparse projected V and
  actual router IDs on both implementations. Files
  `tools/mistral5/{upstream_check.py,reference/{README.md,r1_capture.py}}`,
  `tests/models/mistral5/{test_pair_real.cpp,test_r1_captures.py,check_gdp_trace.py,check_sparse_trace.py}`.
  - Same §12 automatic MTP build, RTX 5090 and pinned WSL fork.
    Repeated both native norm commands below in fresh
    `$case-routes` directories replacing `--probe-gdp` with
    `--probe-sparse`. Same paired test and upstream_check. Both
    passed pairing and internal equality. 50 norm calls and 40
    gate checks each. Repeated the unittest and py_compile steps
    below plus `-m py_compile tests/models/mistral5/check_sparse_trace.py`,
    its `--help` and owned diff checks. All eight CPU tests
    passed including order permutation, ID replacement, duplicate,
    negative, 512 and FP16 underflow. Repeated the SB-native-norm
    GDP oracle after factoring its norm and dot helpers, identical.
  - **Physical V clarification for M1 below.** Both current
    reference modes use the lossless BF16 K and V planes.
    Counterfactual NumPy FP16 round trip changed 0/18176 V values
    on each side in both runs. V across engines differed in
    11114 (EB) and 15021 (SB) words, including inherited errors.
    Repeated V and expert sets within R1 were identical.
  - 69/71 expert sets matched per run. At token 21 Infernix
    selected 199 vs 318, at 60 selected 73 vs 402. Second
    stream worst relative L2 on matching vs changed sets
    0.00881/0.24128 (EB) and 0.02989/0.24253 (SB).
    ```powershell
    & $py -B tests/models/mistral5/check_sparse_trace.py --source "$slice\served" --r1 "$slice\$case-routes" --engine "$slice\engine-$case-routes"
    ```
    Passed on both. At 0,21,60 every ordered ID matched an
    exact CPU evaluation of the shortcut mix, RMSNorm, 512
    projections and biased sigmoid. Substituting the fork's
    post-GDP streams reproduced its ten IDs in order. Gaps at
    ranks 10/11 Engine vs fork inputs 0.000353/0.002252 and
    0.0000753/0.000425 at the two exchanges. This explains
    membership, not the full sparse error.
  - Fresh EB **fork generation itself changed** at zero-based
    output 5 (96721 vs prior 10087), before probe installation.
    Infernix chose 10087, 7/8 forced winners and 9/9 prefill
    on the new history. SB 8/8 and 9/9, same history and
    bit-identical Engine captures to its prior run. Max KL
    prefill/decode EB 0.00001729/0.00001743, SB 0.00003392/
    0.00003428. No transfer of one envelope to another or
    full-depth pass.

- **Built (2026-12-18, Codex)** — Paired four-domain pilot before
  the GDP MMA trial. Lossless `583d94939`, serving reference
  `9ba3165e3`, build after `dbe8f538c`. Same §12 varied-chat
  build, machine, artifact and `apps/perplexity/main.cpp`.
  Python 3.11 `-B -` read the first 2048 Unicode characters of
  each quick stream from `eval/corpora/perplexity-1m/manifest.json`
  (wikitext, pg19, zhwiki, ninfer in that order), wrote these
  under `$base\pilot-2048` preserving relative paths, and limited
  both modes to those IDs, corpus ID `nano-projection-screen-2048chars`.
  No filtering on results, no arithmetic mutations. The quick and full standard evaluations are still pending.
  ```powershell
  $folder="$base\pilot-2048"
  $exe='.\build-windows\apps\Release\infernix-perplexity.exe'
  $p=@($env:INFERNIX_TEST_MISTRAL5_FULL,'--corpus',"$folder\manifest.json",'--context','1024','--stride','512','--prefill-chunk','512','--kv-dtype','bf16')
  & $exe @p --lossless --save-top-tokens "$folder\lossless.top" --output "$folder\lossless"
  & $exe @p --reference --weights served --kl-reference "$folder\lossless.top" --save-top-tokens "$folder\reference.top" --output "$folder\reference"
  foreach ($ref in 'lossless','reference') {
      & $exe @p --weights default --kl-reference "$folder\$ref.top" --output "$folder\default-1-vs-$ref"
  }
  ```
  - All four passed, 3404 scored positions across six windows.
    Lossless 7.714073 PPL, serving MXFP8 7.722372, default
    7.726530 both times. Scoring only 50.27/164.62/14.35/14.35 s.
    Against lossless, serving ΔNLL +0.001075 and reported
    top-256 KL mean/median/p99/max 0.006201/0.003007/0.050090/
    0.234801, top-1 agreement 95.86%. Domain ΔNLL −0.000445,
    −0.000056, +0.002363, −0.000141.
  - Default vs lossless +0.001614, KL 0.003398/0.001606/0.024785/
    0.233023, agreement 97.03%. Default vs serving +0.000538,
    KL 0.004534/0.002210/0.038869/0.138842, agreement 96.50%.
    Domain ΔNLL vs lossless −0.000409/+0.001277/+0.002543/
    +0.001032. Against serving +0.000036/+0.001333/+0.000180/
    +0.001173. These two references are internal. No full-depth
    independent engine check or release qualification here.

- **Built (2026-12-18, Codex)** — `71f2c8044`, claim
  `87d0c20d3`. Fork-native IR RMSNorm selected only inside
  native wide reads, counted after warmup, separately identified
  end to end. `tools/mistral5/{reference/{r1_capture.py,README.md},upstream_check.py}`,
  `tests/models/mistral5/{test_pair_real.cpp,test_r1_captures.py,check_gdp_trace.py}`.
  - Same machine, fork, commands, fixed IDs and environments as
    the GDP probe below. Build
    `build_native_target.bat infernix_mistral5_pair_real_test infernix_gdn_input_proj_bench infernix_bench infernix-perplexity`.
    Repeated the unittest, py_compile and owned diff checks. All
    seven passed including rejection of inactive and mismatched
    controls. Added `--native-wide-norm` to the
    `--native-wide-reads --probe-gdp --repeat` commands in fresh
    R1-EB-native-norm and R1-SB-native-norm directories. Ran the
    paired test, upstream_check and CPU trace check below for
    both and repeated the CPU check with exhaustive differing
    parent and gate dots. All structural and exact checks passed.
    Both fork runs counted 40 gate checks, 50 norm calls and gave
    the same IDs as their earlier native controls.
  - All 218112 inputs agree. Moving the cast after the weight now
    gives 56391 differences. Next divergence 2123/1308672 QKVZ
    values from token 0, 1/6816 gate logits at token 67. On each
    history **all differing dots match the exact oracle in
    Infernix** (2132 and 6 tested including controls, up from
    11 and 6). No Engine mismatch in 64 readout, 192 normalized
    and 4 output samples, vs 25/95/3 differences from the fork.
    Readout, gated norm and output worst relative L2 0.0050274,
    0.0069476 and 0.007460. No internal repeat drift at the six
    taps. No production casts changed.
  - Both 9/9 prefill and 8/8 forced and free winners. Max/mean
    KL vs prefill and decode for EB 0.00001958/0.00001508 and
    0.00001724/0.00001469, for SB 0.00003392/0.00002730 and
    0.00003317/0.00002720. Max absolute logit differences
    0.03728/0.03985 and 0.04360/0.04468. **Five of six** stream
    maxima still exceed both separate envelopes on each row.
    Sparse stream 2 at token 60 reaches 0.24128 and 0.24253
    relative L2. This control explains the first difference.
    Original R1 gates, downstream arithmetic and long input remain
    open.

- **Built (2026-12-18, Codex)** — `da9b48c78`, claim `b89fc22c3`.
  Optional first-GDP taps on extended prefill and repeat, paired
  with exact checkpoint oracles. Files
  `src/models/mistral5/execution/{gdp,trunk}.{h,cpp}`,
  `tests/models/mistral5/{test_pair_real.cpp,test_r1_captures.py,check_gdp_trace.py}`,
  `tools/mistral5/{upstream_check.py,reference/{r1_capture.py,README.md}}`.
  - Windows RTX 5090, CUDA 13.4.92, MSVC Release (serial multi-pass
    experiment also in tree, inactive on reference routes).
    WSL pinned fork, Python 3.11.15 for host comparisons.
    ```powershell
    .\build_native_target.bat infernix_mistral5_pair_real_test infernix_mistral5_engine_real_test infernix_bench infernix-perplexity
    & $py -B -m unittest discover -s tests/models/mistral5 -p test_r1_captures.py -v
    & $py -m py_compile tools/mistral5/reference/r1_capture.py tools/mistral5/upstream_check.py tests/models/mistral5/test_r1_captures.py tests/models/mistral5/check_gdp_trace.py
    & $py -B tests/models/mistral5/check_gdp_trace.py --help
    ```
    Build, seven CPU tests, syntax (two explicit test filenames
    above), help, 55 local links, table shapes and owned
    `git diff --check` passed. The test found a changed word and
    rejected truncation, infinity and a duplicate boundary.
  - Repeated the R1-SB and R1-EB plain/native commands below
    with `--probe-gdp --repeat` on the same 64 IDs, using fresh
    `$case-g1` captures and `engine-$case-g1` traces. Same paired
    executable and `-m tools.mistral5.upstream_check` commands,
    REFERENCE=1 for SB and LOSSLESS=1 for EB only. All passed
    structural checks. Python `torch.load(..., map_location="cpu",
    weights_only=True, mmap=True)` compared block words and IDs
    with frozen runs, `Path.read_bytes()` compared four Engine
    binaries per row (prefill and forced streams and logits).
    Engine identical, all histories identical, fork GDP streams
    identical. **Fork sparse streams varied** against those runs.
    EB-native/SB-native/SB/EB changed 2098/0/4423/6274 words on
    extended prefill and 2058/2339/0/2234 on repeat. Even before
    attaching hooks, changed 23551/25057/27321/28077 words on the
    first prompt and 1521–1991 per one-token step.
  - Identical GDP inputs and all six boundaries across the four
    captures within each implementation (CPU `torch.equal` and
    `read_bytes`). No repeat variation. Engine vs fork differs
    from position 0. Input/parent/gates/readout/gated norm/output
    differing values 56391/673297/3726/81694/87110/165660, worst
    relative L2 0.003530/0.003838/0.005238/0.010721/0.010338/0.010956.
    ```powershell
    & $py -B tests/models/mistral5/check_gdp_trace.py --source "$slice\served" --r1 "$slice\$case-g1" --engine "$slice\engine-$case-g1"
    ```
    All four on rows 0 and 70 plus sampled later ops, then all
    input rows for SB-native. First 6144 words 1310 differences,
    full 218112 words 56391. **Zero Engine errors** against SQ5.
    Mutating the oracle to defer the BF16 cast until after the
    norm weight matched every fork input word, including native
    wide reads. Selecting that branch alone does not force the
    norm Op's own native implementation. Later exact checks on
    Engine operands passed 11 parent and 7 gate dots, all 64
    readouts of head 0 at position 0, 192 gated norm words and 4
    output dots. Corresponding fork differences 5/3/36/131/4.
    Those samples include inherited error. This attributes the
    first mismatch only. Full GDP trajectories and sparse-block
    discrepancies remain open.

- **Built (2026-12-18, Codex)** — `9ba3165e3`. Public M1 route for
  generation and scoring with BF16 KV and BF16 expert inputs.
  MXFP8 expert inputs are the separate default reference. Files
  `include/infernix/types.h`, `src/product/weights_options.h`,
  `apps/{cli/{main.cpp,options.cpp,options.h},perplexity/main.cpp}`,
  `src/runtime/engine/{engine.cpp,model_instance.*,mistral5_instance.*}`,
  `src/models/mistral5/{load,execution}/{projection,ffn,sparse_mqa,trunk}.*`,
  `src/ops/offloaded_sparse_moe/{cpu/w4a4_expert.h,cuda/{moe_layer.cu,wide_expert.*,lossless_expert.cuh}}`,
  `tests/{test_cli_options.cpp,ops/test_offloaded_moe_mxfp4.cu,models/mistral5/{test_pair_real.cpp,test_r1_captures.py}}`,
  `tools/mistral5/{upstream_check.py,reference/README.md}`,
  `docs/{cli,perplexity,maintainer/lossless-route}.md`.
  - Windows RTX 5090, CUDA 13.4.92, MSVC Release, Python 3.11.15.
    Variables as in R1-SB below. All passed, including the CLI
    and option matrix, 24 expert cases plus analytic 10-expert
    two-column signed powers with a sub-quantum input, and six
    CPU tests including bad arithmetic labels. Also passed
    `git diff --check` on owned paths.
    ```powershell
    .\build_native_target.bat infernix_bench infernix-serve infernix_mistral5_generation_real_test infernix_mistral5_chain_real_test infernix_ops_offloaded_moe_test infernix infernix-perplexity infernix_cli_options_test infernix_mistral5_pair_real_test infernix_mistral5_engine_real_test infernix_option_matrix_test
    .\build-windows\tests\Release\infernix_cli_options_test.exe
    .\build-windows\tests\Release\infernix_option_matrix_test.exe
    .\build-windows\tests\Release\infernix_ops_offloaded_moe_test.exe offloaded_moe_mxfp4
    & $py -B -m unittest discover -s tests/models/mistral5 -p test_r1_captures.py -v
    & $py -m py_compile tools/mistral5/reference/build_slices.py tools/mistral5/upstream_check.py tests/models/mistral5/test_r1_captures.py
    $env:INFERNIX_TEST_MISTRAL5_REFERENCE='1'
    foreach ($case in 'R1-SB','R1-SB-native') {
        $env:INFERNIX_TEST_MISTRAL5_R1="$slice\$case"
        $env:INFERNIX_TEST_MISTRAL5_TRACE="$slice\engine-$case-m1"
        .\build-windows\tests\Release\infernix_mistral5_pair_real_test.exe
        & $py -B -m tools.mistral5.upstream_check --source "$slice\served" --r1 "$slice\$case" --engine "$slice\engine-$case-m1" --out "$slice\compare-$case-m1.json"
    }
    ```
    On both 71-input histories, two tapped blocks and full 262144
    logits, no internal differences (prefill vs forced, tapped vs
    public). Omitted expert override selected MXFP8, changed
    logits and repeated exactly at chunks 128 and 17. Expert
    override outside reference rejected.
  - **External gate open.** Free and forced winners 8/8 vs fork
    decode in each. Prefill 8/9 original and 9/9 native. Prefill
    KL max/mean and max absolute logit difference 0.00090410/
    0.00015377/0.23772 and 0.00089550/0.00014077/0.23404.
    Decode 0.00092041/0.00016642/0.21490 and 0.00092367/
    0.00015537/0.21301. Maxima at position 70. Worst GDP stream
    relative L2 0.006389/0.006315, sparse 0.214382/0.242524
    vs prefill. 6/6 and 5/6 streams exceed their repeat maxima,
    5/6 and 4/6 exceed decode vs prefill. Native GDP third stream
    matches exactly. No full-depth R1, FP8 KV reference, HTTP
    reference or model-level qualification from these comparisons.
  - Same machine, §11 auto build plus inactive GDP hooks.
    Both fresh CLI processes resolved the named expert route on
    the slice. Five full 40-block PPL smoke runs on the same
    21 targets passed. The slice CLI check only verifies dispatch.
    ```powershell
    foreach ($mode in 'bf16','mxfp8') {
        .\build-windows\apps\Release\infernix.exe "$slice\m1.infernix" --prompt 'Name the capital of France.' --max-context 128 --reference --weights served --reference-experts $mode --spec off --kv-dtype bf16 --greedy --max-new 8 --reasoning-effort low --thinking-budget 5
    }
    $exe='.\build-windows\apps\Release\infernix-perplexity.exe'
    $folder="$base\reference-ppl-1"
    $arg=@($env:INFERNIX_TEST_MISTRAL5_FULL,'--text',"$base\sample.txt",'--context','16','--stride','8','--kv-dtype','bf16')
    & $exe @arg --lossless --save-top-tokens "$folder\exact.top" --output "$folder\lossless"
    $arg+=@('--kl-reference',"$folder\exact.top")
    & $exe @arg --weights served --reference --reference-experts bf16 --output "$folder\served-bf16"
    & $exe @arg --weights served --reference --output "$folder\served-mxfp8"
    & $exe @arg --weights default --output "$folder\default"
    & $exe @arg --weights served --output "$folder\served"
    ```
    `$base` is `E:\Infernix\.local\nemochonk\codex-score-1218`.
    PPL in command order 49.59763, 49.20146, 48.32977, 50.57622,
    49.91378. Signed mean ΔNLL vs lossless −0.00802, −0.02590,
    +0.01954 and +0.00635. Mean reported top-token KL 0.011045,
    0.010160, 0.0064122, 0.0067580. Each variant agreed on
    20/21 winners. Scoring 19.4/17.1/13.6/32.9/33.1 tok/s.
    Two tiny windows, no estimate of corpus quality or sustained
    throughput.

- **Built (2026-12-18, Codex)** — `583d94939`, harness `f1bb68a19`.
  `tests/models/mistral5/{test_pair_real.cpp,test_r1_captures.py}`,
  `tools/mistral5/{upstream_check.py,reference/README.md}`. Compare
  both exact-weights A16 and lossless with R1-EB and its native
  wide-read control. The latter is a separate envelope. Use the
  same served artifact for Infernix and verify the exact source
  digest by removing only the declared scales.
  - Windows RTX 5090, CUDA 13.4.92, MSVC Release, WSL fork
    `16916ca`, same build as §9.8. Python checks as below.
    Variables from the R1-SB recipe. New WSL window first reran
    the §9.9 probe with `--expect-flush`, zero residual differences
    with signed zero for scale byte zero, original mathematical
    differences unchanged. No hardware comparison on SM100.
    ```powershell
    foreach ($case in 'R1-EB','R1-EB-native') {
        $extra=@()
        if($case.EndsWith('-native')){$extra+='--native-wide-reads'}
        wsl.exe --exec timeout -k 10s 220s bash "$code/run_r1.sh" "$linux/exact" "$linux/$case" --ids "$code/r1_prompt_ids.json" --prompt-tokens 64 --kv-cache-dtype bfloat16 --repeat @extra
    }
    foreach ($suffix in '','-lossless') {
        if ($suffix) { $env:INFERNIX_TEST_MISTRAL5_LOSSLESS='1' }
        foreach ($case in 'R1-EB','R1-EB-native') {
            $env:INFERNIX_TEST_MISTRAL5_R1="$slice\$case"
            $env:INFERNIX_TEST_MISTRAL5_TRACE="$slice\engine-$case$suffix"
            .\build-windows\tests\Release\infernix_mistral5_pair_real_test.exe
            & $py -B -m tools.mistral5.upstream_check --source "$slice\served" --r1 "$slice\$case" --engine "$slice\engine-$case$suffix" --out "$slice\compare-$case$suffix.json"
        }
    }
    ```
    Both fork runs passed (0 and 40 native gate checks).
    All four pairs matched internal forced vs scored logits and all
    captured BF16 post-block words exactly. All free runs matched
    all eight tokens. Against fork prefill 9/9 and decode 8/8 winners.
    Worst logit and KL differences at position 70. KL max/mean,
    max absolute logit difference and worst per-stream relative L2
    with position in parentheses.

    | Control and arithmetic | Prefill KL, abs | Decode KL, abs | Prefill / decode worst L2 |
    |---|---|---|---|
    | EB A16 | .00089875/.00014283, .23074 | .00093308/.00015958, .21610 | .213117 (70) / .241302 (60) |
    | EB lossless | .00089268/.00014221, .22986 | .00093438/.00015950, .21737 | .213119 (70) / .241283 (60) |
    | Native A16 | .00089081/.00012902, .23192 | .00092633/.00014605, .21769 | .241196 (60) / .231818 (2) |
    | Native lossless | .00088594/.00012800, .23105 | .00092795/.00014572, .21564 | .241173 (60) / .231746 (2) |

    **External quality remains open.** Fork decode vs prefill
    EB/native respectively 8/8, max KL .00103398/.00104774 and
    mean .00014051/.00014354. Lower peak KL but higher mean in all
    four comparisons. Both modes exceeded 6/6 and 5/6 repeat
    bounds, 5/6 and 3/6 decode-vs-prefill bounds. The first GDP
    stream reaches .006389/.006315 at position 22 vs self
    .003560/.003544 and repeat zero. Only native's third GDP
    stream matches exactly. Removing dense quantization resolved
    the earlier greedy difference on this sample but left internal
    discrepancies with the fork. Localize the first divergent Op.
    This does not qualify full-depth accuracy or M1.

- **Built (2026-12-18, Codex)** — `f1bb68a19` BF16 control harness,
  claim `b27757758`. Files `tests/models/mistral5/{test_pair_real.cpp,test_r1_captures.py}`,
  `tools/mistral5/{upstream_check.py,reference/{build_slices.py,README.md}}`.
  Use the existing served artifact with exact weights for R1-EB.
  Hash the would-be scale-stripped tensor file from the original
  payloads, checking the fork's digest without writing another copy.
  - Windows CPU, Python 3.11.15. C++ built in the final successful
    §9.5 window. The separate lossless integration follows this
    diagnostic. Both before and after adding the lossless reader label
    the first two commands passed, six tests. Wrong layout, weight
    choice, a one-byte weight mutation and using an already stripped
    source were caught. Four reduced CPU checkpoint cases passed
    after the writer refactor, including tensor identity, complete
    block renumbering and vocabulary limits.
    ```powershell
    $py='E:\Infernix\.local\venv311-cuda\Scripts\python.exe'
    $env:OPENBLAS_NUM_THREADS='1'
    & $py -B -m unittest discover -s tests/models/mistral5 -p test_r1_captures.py -v
    & $py -m py_compile tools/mistral5/reference/build_slices.py tools/mistral5/upstream_check.py tests/models/mistral5/test_r1_captures.py
    $env:CUDA_VISIBLE_DEVICES='-1'
    $env:OMP_NUM_THREADS='1'
    & $py -B -m pytest -q -p no:cacheprovider tests/convert/test_mistral5_convert.py -k test_reference_ --basetemp "$base\fixture-r1eb"
    ```
    CPU-only environment in its own process, fresh test directory.
    GPU results and the model-quality decision remain open.

- **Built (2026-12-18, Codex)** — `c82f9cf34`, registration `be0076926`,
  invariant sparse mixer `7abc3f114`, tests registered alongside §12.
  `src/models/mistral5/execution/trunk.{h,cpp}`,
  `tests/models/mistral5/{test_pair_real.cpp,tests.cmake,test_r1_captures.py}`,
  `tools/mistral5/{upstream_check.py,reference/{r1_capture.py,README.md}}`.
  Capture complete BF16 post-write streams. Check tapped scoring and
  forced decoding against the corresponding public Engine logits, keep
  the first free divergence, then compare the same forced histories.
  - Windows Python 3.11.15:
    ```powershell
    $env:OPENBLAS_NUM_THREADS='1'
    E:\Infernix\.local\venv311-cuda\Scripts\python.exe -B -m unittest discover -s tests/models/mistral5 -p test_r1_captures.py -v
    E:\Infernix\.local\venv311-cuda\Scripts\python.exe -m py_compile tools/mistral5/reference/r1_capture.py tools/mistral5/reference/capture_checks.py tests/models/mistral5/test_r1_captures.py tools/mistral5/upstream_check.py
    ```
    Five CPU tests passed, including the follow-up separate decode
    traces. Caught changes to the prompt, suffix, positions, arithmetic,
    manifest, residual control and the internal equality marker. The
    synthetic greedy divergence was correctly recorded at output zero
    while logit comparison still included the last forced row.
  - Windows RTX 5090, MSVC Release, CUDA 13.4.92, WSL R1 at `16916ca`,
    same locks as §12. First used the binaries from §12's first build.
    ```powershell
    $source='E:\Infernix-Models\sources\NemoChonk-Nano-95B-A7B-Preview'
    $slice='E:\Infernix\.local\nemochonk\slices\codex-m1-1218'
    $py='E:\Infernix\.local\venv311-cuda\Scripts\python.exe'
    & $py -I tools/mistral5/reference/build_slices.py $source $slice --source $source
    & $py -B -m tools.convert --model "$slice\served" --recipe mistral5_nano --components text --device cpu --out "$slice\m1.infernix"
    $linux='/mnt/e/Infernix/.local/nemochonk/slices/codex-m1-1218'
    $code='/mnt/e/Infernix/.local/wt-mistral5-design/tools/mistral5/reference'
    wsl.exe --exec timeout -k 10s 220s bash "$code/run_r1.sh" "$linux/served" "$linux/R1-SB" --ids "$code/r1_prompt_ids.json" --prompt-tokens 64 --kv-cache-dtype bfloat16 --repeat
    wsl.exe --exec timeout -k 10s 220s bash "$code/run_r1.sh" "$linux/served" "$linux/R1-SB-native" --ids "$code/r1_prompt_ids.json" --prompt-tokens 64 --kv-cache-dtype bfloat16 --repeat --native-wide-reads
    $env:INFERNIX_TEST_MISTRAL5_SLICE="$slice\m1.infernix"
    $env:INFERNIX_TEST_MISTRAL5_R1="$slice\R1-SB"
    $env:INFERNIX_TEST_MISTRAL5_TRACE="$slice\engine-R1-SB"
    .\build-windows\tests\Release\infernix_mistral5_pair_real_test.exe
    ```
    Full vocabulary, M*E, 2,104/2,097 tensors, 50 artifact objects.
    Both fork runs passed, 40 native gate evaluations for the control.
    Optional torchcodec missing, text unaffected. Initial Engine pairing
    failed forced decode vs scoring. Retried before (v2) and after
    (v3, binaries from §12 depth sweep) changing
    `src/models/mistral5/execution/sparse_mqa.cpp`. Use the following
    commands once per version with fresh directories.
    ```powershell
    $v='v3' # v2 for the failing control
    foreach ($case in @('R1-SB','R1-SB-native')) {
        $env:INFERNIX_TEST_MISTRAL5_R1="$slice\$case"
        $env:INFERNIX_TEST_MISTRAL5_TRACE="$slice\engine-$case-$v"
        .\build-windows\tests\Release\infernix_mistral5_pair_real_test.exe
        & $py -B -m tools.mistral5.upstream_check --source "$slice\served" --r1 "$slice\$case" --engine "$slice\engine-$case-$v" --out "$slice\compare-$case-$v.json"
    }
    ```
    Both v2 controls failed. Comparing little-endian BF16 words of
    `streams.bf16` and `decode-streams.bf16` reshaped [2,71,9216]
    isolated 5,893 unequal words in the sparse block at positions
    64–70, zero in GDP. Internal max logit delta 0.00901222, KL
    1.57e-6 despite 8/8 top-1. Prompt MMA above 16 columns changed
    rounding. The single-row A16ColumnInvariant path now tiles the
    same fixed-split attention as verification. Prefill bits can
    change. Both v3 tests passed the strict check with zero unequal
    words in all streams, zero logit difference and zero KL. Tapped
    and public paths agree. No further synthetic mutation.
  - **External quality still open.** Served weights, BF16 KV, A16
    engine versus the fork with its own activation rounding. SB and
    native respectively, max KL and top-1.
    * Against fork decode, 0.00093924 and 0.00094098, both 7/8
      before and after. Free greedy first disagrees at output index
      5 (position 68), 96721 versus 10087. Against fork prefill,
      0.00091599 and 0.00090080 before, slightly worse 0.00091611
      and 0.00090336 after, 9/9 and 8/9 throughout.
    * Fork decode versus its own prefill is 0.00102669 and
      0.00106052, 7/8 and 8/8. The engine loses one native winner
      and both mean decode KLs (0.00017213 and 0.00016125) exceed
      these self comparisons (0.00015043 and 0.00015550).
    * Worst v3 stream relative L2 in GDP is 0.639%, native third
      stream exact. Sparse block reaches 24.308% and 23.315% vs
      decode, 21.454% and 24.292% vs prefill. Investigate activation
      rounding and route changes before any parity claim. This is
      neither the exact M1 gate nor a full-model quality evaluation.
  - Repeated the §2 plain `infernix_bench -pg 128,32` and
    `run_serve_ttft_campaign.py --campaign mistral5` commands with
    only output names changed to `tile-1.json` and `ttft-tile-1`.
    Both passed. Tok/s in order, prefill 159.55/183.93/202.47,
    decode 63.96/95.07/109.57. All lower than the initial runs.
    Short TTFT ms 472.22/404.95/342.56, long
    24462.75/16572.31/16518.09, all higher (worst relative increase
    13.2% short warm-1). Same token counts. Single triplets across
    builds with the §12 changes too, no isolated causal claim.
    Keep the equality fix, investigate the extra launches.

- **Built (2026-12-18, Codex)** — `f9e25a702`, isolated native residual
  control and capture validation. `tools/mistral5/reference/{README.md,r1_capture.py,capture_checks.py,run_r1.sh}`
  and `tests/models/mistral5/test_r1_captures.py`. The optional switch only
  intercepts the pinned wide-residual module's local environment lookup.
  Reject a globally enabled invariant mode and an unused control.
  Separate decode vs extended prefill from repeat spread, by stream.
  Keep the final-position sample separate from the prompt logit chunks.
  - Windows CPU, Python 3.11.15, NumPy 2.4.6, four tests and syntax passed.
    ```powershell
    $env:OPENBLAS_NUM_THREADS='1'
    E:\Infernix\.local\venv311-cuda\Scripts\python.exe -B -m unittest discover -s tests/models/mistral5 -p test_r1_captures.py -v
    E:\Infernix\.local\venv311-cuda\Scripts\python.exe -m py_compile tools/mistral5/reference/r1_capture.py tools/mistral5/reference/capture_checks.py tests/models/mistral5/test_r1_captures.py
    & 'C:\Program Files\Git\bin\bash.exe' -n tools/mistral5/reference/run_r1.sh
    ```
    Bash initially failed to launch in the sandbox (-1073741502), then
    passed outside. Scoped whitespace and staged checks passed. Detected
    a missing block, swapped layers, missing decode logit, short prompt
    capture, wrong vocabulary, Inf and NaN. A 50% change in stream 1
    peaked at the expected position 3. Decode and repeat mutations peaked
    at 2 and 1 respectively. Early EOS with one draw passed.
  - Metadata only, `E:\Infernix\.local\venv311-cuda\Scripts\python.exe -B -` with
    `zipfile.ZipFile(...).infolist()` and `pickletools.genops(data.pkl)`
    on `E:\Infernix\.local\nemochonk\spike\served-bfloat16\captures.pt`.
    The old 32,768-row spike stores eight decode logits and one extra
    sample before 1,024 + 1,024 + 959 prompt rows.
  - Follow-up CPU spot check on that historical R1-SB spike, same Python
    `-B -`, `zipfile.ZipFile.getinfo` and `numpy.frombuffer(dtype="<f4")`
    on only the last rows of uncompressed storages. Called
    `_logits(zip(prompt, first, strict=True), 2999)` on storage 29's
    last eight rows vs 16–23. KL (prefill to decode) mean 3.32564e-5,
    max 5.02552e-5 at 3,004, slightly over the rounded 5e-5 in the spike
    table. Max absolute logit change 0.040773 at 3,002, top-1 8/8.
    The last sample (26) vs prompt at 3,006 differed by up to 3.00407e-5,
    so keep it separate. `_spread(steps, prefill, 3, 2999)` on each
    block's rows from 0–15 vs the last eight of 24–25 gave worst
    per-stream relative L2 0.004136 and 0.018067, respectively, the
    latter at 3,006 (distinct from the earlier joint-stream metric).
    New WSL hook shapes, native branch and full-vocabulary R1 runs
    remain unverified. No M1 or model quality claim.

- **Same-weights correctness (the Phase 5 exit).**
  - Per-block checks of Infernix against R1 (`tools/mistral5/upstream_check.py`, as `tools/flash_next/upstream_check.py`)
    on 3-8 short sequences, block by block.
  - Infernix's `--reference --weights served --reference-experts bf16` against R1-SB (BF16 KV, the M1 row) and R1-S8
    (`fp8-blocked` KV). R1 runs the fork's own load-time MXFP8 weights, so this is the same-weights comparison.
  - **Comparison protocol.** Run [R1](../../tools/mistral5/reference/r1_capture.py) with fixed ids and
    `--repeat` for each paired row. Freeze the slice, resolved arithmetic and positions before the Engine run.
    Compare only equal token histories. Given N prompt ids and G generated ids, score the prompt plus the first
    G−1 generated ids. Row N−1 predicts the first generated id, and rows N through N+G−2 predict the rest.
    Use the actual G on early EOS. Include the 2,048th and 2,049th visible keys on the long input.
    - Match captures by block, stream, absolute position and vocabulary extent. Require complete, finite
      captures from decode, prefill and repeat. After a free-running token disagreement, record the first
      divergence and continue teacher-forced comparisons on the frozen suffix.
    - Check the physical V representation. The fork's BF16 cache and Infernix's [`bf16` design reference](lossless-route.md#3b-the-design-reference---reference)
      can differ because the latter rounds V to FP16. Count changed V values on identical projected inputs.
      If any change, isolate the storage effect with an independent FP16 round-trip at the reference append
      boundary. Retain the unmodified R1-SB comparison and label the additional control separately.
    - Check the wide-residual path the fork runs (open, found 2026-12-18 reviewing `b2b46d9d9`).
      - **The mismatch.** On CUDA with BF16 streams and weights, and without `VLLM_BATCH_INVARIANT`, the fork's
        `wide_reads` runs its fused Triton kernel. That kernel keeps the write and retention coefficients, the
        retained product and the branch sum in FP32, and rounds to BF16 once, after the norm weight. Infernix's
        exact routes follow the native definition (SQ5): BF16 coefficients, retained product, branch sum and
        pre-weight cast. R1-SB as the scripts build it therefore differs from Infernix at every residual update.
      - **Before M1**, do one of two things. Either force the fork's native `wide_reads` branch in R1 (a third
        runtime patch touching nothing else; `VLLM_BATCH_INVARIANT` also swaps other kernels, so it is not that
        switch) and capture R1-SB-native beside R1-SB. Or attribute the difference with an Infernix variant that
        uses the fused rounding. Without either, an M1 exceedance at the residual cannot be told from a defect.
  - **Criterion.** Each Op must pass §14.2 independently. For each paired row, freeze R1's per-block relative
    L2 envelope from its own same-position repeats and decode versus prefill before inspecting Infernix.
    Keep the two sources of spread separate. Compare the same streams and positions, report the worst position,
    logits KL and top-1 agreement. A missing baseline leaves the check open. A zero spread gives no allowance.
    Investigate an exceedance at the first divergent operation against its oracle and keep the failure visible.
    Never borrow another row's spread or use it as an Op tolerance.
  - `--lossless` is checked against R1-EB too: the spike showed the fork serves the trunk in BF16 when the checkpoint
    holds no `qscale_weight` tensors (`drop_trunk_quantization_without_scales`). So a scale-free copy of the same
    tensors gives R1 on the `exact` weights.
  - The default route against `--reference` at the same weight set, within the existing bounds.
  - Plausible text is no evidence.
- **Checkpoint quality reporting.** Keep the headline comparisons separate from the O3 default-selection test.
  - KLD and paired ΔNLL on the standard corpus (code, documents, chat, `perplexity-1m` windows) against **two
    references**:
    - `--lossless` (the stored BF16 weights computed exactly);
    - `--reference --weights served` (Mistral's serving numerics computed exactly).

    Each is measured for:
    - every weight set and every opt-in route;
    - every KV storage;
    - the KLD between the two references themselves, which shows how much SQ1 matters.
- **D4(b) decision.** O7 fixes the two reporting references above. For O3, compare the candidate with
  `served` at identical KV, activation steps, logits dtype, corpus positions and expert frame count.
  The full change also quantizes the head. To attribute it, run projection-only, head-only and combined
  substitutions from the same baseline in the probe, with screens and speculation off. Split GDP and
  latent up/down as in §9.0. Report the combined result directly because the deltas need not add.
  These are probe configurations, with no additional public weight sets. Record the KLD acceptance
  bound before the trial. O3 specifies the fallback to `served` but supplies no numerical cutoff here.
- **Comparators.** None ran on SM120 on 2026-12-17; §24.1 (2026-12-18) lists NInfer-all, llama.cpp, Basalt's draft
  PR and a Strata fork. A comparator's quality row is measured against the same references, and none is a semantic
  authority. llama.cpp's GDP and sparse graphs are structural checks (§24.2 item 4: per-step GDP outputs and state
  across the 16-step boundary, the K/V/β and conv-row reorder, the 2,048 → 2,049 selection transition after chunked
  or restored history), not speed baselines or rounding oracles. A GGUF serves as a quality comparator only after
  O17's gate. Mistral's hosted API, if it serves this model with logprobs, would give an
  end-to-end cross-check on public prompts (O15).
- **The reference set-up (R7, D12): verified by the spike on 2026-12-17 (below).**
  - **R1.**
    - In WSL Ubuntu, the fork from its precompiled wheel (no build) in a venv.
    - The fork's own engine (`vllm.LLM`, in process, eager, no torch.compile) runs a checkpoint cut down from the real
      one. It does all the work itself: config adaptation, name mapping, weight quantisation, layer classes, attention
      and GDP metadata, KV cache, kernels. This is more independent than driving layer classes from my own glue. With
      `qscale_weight` tensors present it runs the `served` weights; without them, the `exact` trunk.
    - Forward hooks on the decoder layers copy each block's output streams. `compute_logits` is wrapped to copy the
      full-vocabulary logits before any logprob or top-k step. Prompt logprobs only make the engine compute logits at
      every prompt position; the comparison uses the wrapped copy, never the returned logprobs.
    - **Two runtime patches for SM120**, both choosing a path the fork already has:
      1. the sparse-MQA backend's capability gate accepts major 12 (its Triton kernels and indexer then run);
      2. the MXFP4 routed experts take the fork's SM90 branch (`Mxfp4MoEMethod`, Humming), because its CuTe-DSL
         MXFP4 × MXFP8 experts run on SM100/SM103 only.

      Everything else ran unpatched, including the MXFP8 linears (FlashInfer's CUTLASS MXFP8 GEMM, JIT-built for
      sm120) and the `fp8_ds_mla` FP8 KV cache.
    - **Matched slices for M1 and deeper checks.** Follow the [R1 commands](../../tools/mistral5/reference/README.md#full-vocabulary-comparison).
      The [builder](../../tools/mistral5/reference/build_slices.py) defaults to `--positions 4,5` (`M*E`)
      with all 262,144 vocabulary rows. It copies `tekken.json`, retains the MTP settings required by the text
      config and omits vision and MTP tensors. An explicit `--vocab 32768` reproduces the historical spike
      weights for the fork alone. Truncation changes the softmax denominator even on identical input ids.
      - Convert `served/` with `--components text`. Use the resulting artifact for both Infernix weight sets
        in this comparison. The scale-stripped `exact/` directory is for the fork alone.
      - For `--positions 0,4,5` → `M-M*E`, tensor positions 0, 1, 4 and 5 map to 0, 1, 2 and 3. Dense FFNs
        own the following `-` slot. Shortcut MoEs share their mixer's namespace. Both suffixes occupy
        pattern and DSA sharing slots.
      - **Verified 2026-12-18** on revision `9cd610c3`, Python 3.11, CPU. Both patterns matched the source
        names after renumbering, shapes, dtypes and bytes in both layouts (served/exact tensor counts
        2,104/2,097 and 2,129/2,120). Both served slices converted and passed the independent verifier
        with no unused tensors. Full-vocabulary R1 execution and Engine comparisons remain open.
    - **Full depth** (40 blocks, 48 GB of experts) does not fit in 32 GB. It is planned through the fork's own
      `cpu_offload_gb` [U, Phase 5], and otherwise through growing prefixes up to the VRAM limit, with the deepest
      blocks checked through their own oracles.
  - **R2.**
    - If R1 cannot run, the fork's functions are vendored under `tools/mistral5/reference/` (Apache-2.0, with notice)
      on Windows PyTorch 2.14 cu130 (`.local/venv311-cuda`).
    - GDP uses the reference's per-token oracle in place of the Triton kernels.
    - R2's glue is mine, so it is less independent than R1. Its block order is reviewed line by line against
      `model.py`.
  - **R1 coverage matrix.** Each row is a separate reference.
    - **Pinned for every row:** the fork commit (`16916ca`) and the patch set (the two patches above, saved with the
      driver); the checkpoint slice's digest; the effective weight and activation forms, dense and experts separately;
      the KV format; the input ids; and the comparison expected of Infernix.
    - **Commands.** The slice builder and the R1 driver live in `tools/mistral5/reference/` (`build_slices.py`,
      `r1_capture.py`, `run_r1.sh`), moved there from the spike's working copies as the first Phase 1 step. Each row's
      command line, patch set and slice digests are saved beside its results.

    | Row | Weights (dense / experts) | Activations (dense / experts) | KV | Infernix route compared | State |
    |---|---|---|---|---|---|
    | R1-S8 | MXFP8 / MXFP4 | MXFP8 / BF16 (Hopper arithmetic, patch 2) | FP8 `fp8_ds_mla` | `--reference --weights served --reference-experts bf16 --kv-dtype fp8-blocked` | Spike ran at 32,768 vocabulary rows. Full vocabulary 64+8 executed, greedy agrees, hidden drift unresolved (§13, `aafe0c8da`) |
    | R1-SB (**M1 row, frozen**) | MXFP8 / MXFP4 | MXFP8 / BF16 | BF16 | `--reference --weights served --reference-experts bf16 --kv-dtype bf16` | Spike ran at 32,768 vocabulary rows. Full vocabulary through 2048+8 executed, greedy agrees, hidden and routing drift unresolved (§14.4, `8f1e73860`) |
    | R1-E8 | BF16 / MXFP4 | BF16 / BF16 | FP8 `fp8_ds_mla` | `--reference --weights exact --reference-experts bf16 --kv-dtype fp8-blocked` | Spike and 2-block full vocabulary 64+8. First mismatch at 68 (`8826ab9f9`) |
    | R1-EB (**the `--lossless` pairing**) | BF16 / MXFP4 | BF16 / BF16 | BF16 | `--lossless` | Pending after M1 in Phase 5 |
    | R1-EB-short | BF16 / MXFP4 | BF16 / BF16 | BF16 | `--lossless` on a prompt under 2,048 tokens (top-2,048 then selects every key, so the indexer drops out of the comparison) | **not yet run**; with R1-EB |
    | R1-EB-repeat | BF16 / MXFP4 | BF16 / BF16 | BF16 | R1-EB's prefill run twice: R1's own run-to-run spread, which bounds the per-block criterion | **not yet run**; with R1-EB |
    | R1-BW | MXFP8 / MXFP4 | MXFP8 / **MXFP8** (Blackwell's native path) | – | `--reference`'s MXFP8 expert-activation step | **cannot run here** (CuTe-DSL is SM100/SM103 only); checked against an independent exact oracle written from the fork's quantiser, never treated as equal to R1-SB |

    Coverage gates kept separate from these rows, each with its own check:
    - full depth (`cpu_offload_gb` [U], or growing prefixes);
    - the full-vocabulary head (required for M1, absent from the spike)
    - the real MTP block;
    - long-context paging (beyond the spike's 3,007 tokens);
    - the vision tower.

    Batching, speculation and serving are Infernix-only behaviour, checked by the engine's own invariance tests.
  - **Tolerances.** The spike's decode-against-prefill differences (below) diagnose the reference's own noise. They are
    not a per-Op tolerance and never waive Infernix's deterministic route-invariance tests. Per-block criteria for
    Infernix against R1 are set per row from the reference's arithmetic and Infernix's oracles.

  - **Spike results (2026-12-17, RTX 5090).**
    - **Install.**
      - The fork installs in WSL Ubuntu from its precompiled wheel: torch 2.14.0+cu130, an 8.4 GB environment.
      - Four install fixes were needed: build requirements before the editable install; the audio and video extras
        left out (the CUDA 13.0 index lacks the pinned torchaudio); torchvision 0.29.1 (the pinned 0.29.2 is absent
        there); `runai-model-streamer`, which the fork uses to list checkpoint files.
      - `dtype` is pinned to bfloat16, because the fork infers the dtype from the first tensor in the file.
    - **Checkpoint.** A cut-down checkpoint with pattern `M*E`: the trunk's GDP-only block (pattern position 4) and its
      first sparse-MQA block with the latent MoE (positions 5-6). Vocabulary cut to the first 32,768 embedding and head
      rows, MTP and vision dropped. 2.36 GB of range reads; the 512 experts are 1.71 GB of it.
      (The spike used working copies of the scripts now in `tools/mistral5/reference/`.)
    - **Runs.** Three variants, each a 3,000-token prefill of tekken-encoded text plus 8 greedy decode steps, then the
      prompt extended by 7 generated tokens as one prefill:
      - `served` weights with FP8 KV;
      - `exact` weights with FP8 KV;
      - `served` weights with BF16 KV.

      Every block output is finite, and all three produce the same 8 tokens. Load takes 22.6 s, including JIT builds.
    - **The fork's own disagreement with itself** (decode step against prefill at the same positions):

      | Variant | Block-1 streams, rel L2 | Logits KL | Top token |
      |---|---|---|---|
      | `served` | 1.0-1.4 % | ≤ 5 × 10⁻⁵ | 8/8 |
      | `exact` | 0.5-0.6 % | – | – |

      This is a diagnostic of the reference's own noise, not a tolerance (see Tolerances above).
    - **Between variants, after only 2 of 40 blocks** (prefill, 3,007 positions):

      | Comparison | Stream rel L2, median (max) | Logits KL, mean (max) | Top-1 agreement |
      |---|---|---|---|
      | `served` vs `exact` | 1.9 % (5.0 %) | 6.5 × 10⁻⁵ (5.4 × 10⁻⁴) | 98.8 % |
      | FP8 vs BF16 KV | 1.2 % (5.5 %) | 3.0 × 10⁻⁵ (3.9 × 10⁻⁴) | 99.0 % |

      Five MXFP8 W8A8 linears in one block already move 1.2 % of top-1 tokens. That is a first measure of how much SQ1
      (O7) and SQ3 (O14) matter. Full-depth sensitivity remains unmeasured.
    - **Other observations.**
      - The fork holds the router weight in FP32.
      - Its trunk-level forward hook does not fire under the compile wrapper; the block hooks and logits suffice.

---

## 15. Frontend, tools, APIs

- **Claimed (2026-12-19, Codex)** — Enforce
  `--tool-parameter-names declared` on Nano's constrained
  non-strict JSON calls. The option currently reaches the
  prompt but the model drops it. Keep values unrestricted
  and keys optional, limit each top-level key to one use in
  any order, preserve parallel calls and transactional masks.
  Check strict, open, unknown, repeated, nested and split keys
  without changing the encoded prompt.

- **Built (2026-12-19, Codex)** — `0370ec43c` and
  option exposure in `e6f711fec`. `src/models/mistral5/
  frontend/{constraints.h,constraints.cpp,frontend.cpp}`,
  `tests/models/mistral5/test_constraints_real.cpp` and
  §9.8 option table, serving and launcher files. XGrammar
  any-order properties keep non-strict values open. Its
  any-order rule limits counts but can reuse a key. A
  per-session reader excludes used prefixes, handles nested
  JSON and restores its state on discard. Vocabulary comma
  masks are shared. Cache identity includes the key list.
  No prompt change or change to strict schemas.
  - Windows MSVC Release, build and option tests §9.8
    `6e7d2daa2`, `e6f711fec`. Passed
    `infernix_mistral5_reply_parser_test` whole and byte
    split, `infernix_mistral5_output_session_test` including
    previews, bans, calls and budgets, and with
    `INFERNIX_TEST_MISTRAL5_TEKKEN=<checkpoint>/tekken.json`,
    `infernix_mistral5_frontend_real_test` and
    `infernix_mistral5_constraints_real_test`.
    Natural and single-byte tokenizations accepted reversed,
    optional and parallel arguments, arbitrary nested values,
    shared prefixes and escaped quotes. Open and no-name
    controls accepted other keys. Unknown and repeated
    names, a comma after exhausting the names and a wrong
    strict value rejected, including tentative accept and
    discard. Prompt IDs identical. Random walks to EOS out
    of six in test order 5,6,6,3,6,6,5,3,5,6. All completed
    walks valid, others reached the token limit. No
    end-to-end server or throughput claim here. Links,
    tables and `git diff --cached --check` passed.

- **Built (2026-12-18, Codex)** — `b53efb8c6`, authenticated HTTP smoke
  test in `tests/models/mistral5/{serve_real.py,tests.cmake}`. Uses loopback,
  an ephemeral port and key, and a child server with a bounded lifetime.
  - Windows RTX 5090 sm_120a, CUDA 13.4.92, MSVC Release. Same full
    artifact and environment as §5.1. Shared locks, build includes §13
    pool changes and the free-memory queries from `140242d46`.
    ```powershell
    build_native_target.bat infernix infernix-serve
    .\build-windows\apps\Release\infernix.exe $env:INFERNIX_TEST_MISTRAL5_FULL --prompt 'Name the capital of France.' --max-context 256 --weights served --greedy --spec off --reasoning-effort low --thinking-budget 5 --max-new 64
    E:\Infernix\.local\venv311-cuda\Scripts\python.exe -B tests/models/mistral5/serve_real.py build-windows/apps/Release/infernix-serve.exe
    ```
    Passed. CLI answered Paris and stopped after 16 generated tokens
    including five thinking tokens and one control. Free memory after
    weights and startup 23.8 and 23.6 GiB. Prefill 41.4 and decode
    18.4 tokens/s, different options and free memory from the earlier
    smoke, no speed comparison. Server with default weights and two
    lanes returned Paris as a choice, equal in aggregate and streamed
    modes (eight events and final terminator). Python 3.11
    `-B -c "import ast,pathlib; ast.parse(pathlib.Path('tests/models/mistral5/serve_real.py').read_text())"`
    passed. Added CTest registration and skip after this direct run.
    With the environment variable empty, the same Python script
    returned 77 as intended. Scoped and staged whitespace passed.
  - No injected transport failures or protocol mutations. This covers
    one constrained OpenAI chat and streaming, not the full API matrix.

- **Tokenizer: the tekken byte/rank contract.**
  - **Source of truth.**
    - The converter imports each piece's decoded `token_bytes` as authoritative. `token_str` is null for some ordinary
      pieces, including single bytes that are invalid UTF-8 on their own.
    - It validates the 1,000 reserved ids, and the ordinary ranks 0-261,143 shifted by 1,000.
  - **Merge rule: tiktoken's, read from mistral-common 2.0.0rc1.**
    - Tekken is a tiktoken `Encoding` whose `mergeable_ranks` are the joined bytes (ranks 0-255 the single bytes).
      Ordinary encoding never produces a special token. A regex piece that is itself a token is emitted whole before
      any merging.
    - Otherwise the adjacent parts whose joined bytes have the lowest rank merge, the leftmost on equal ranks.
  - **Implemented (2026-12-17): the `Tekken` pipeline of `text/tokenizer`.** It loads `tekken.json` itself
    (`Tokenizer::load_tekken`).
    - **Why the existing merge loop is exact.** Every part is always a token: parts start as bytes and merge only into
      tokens. So the candidates are exactly the adjacent token pairs whose joined bytes are a token. The pair table
      holds every split of each token into two tokens, and each split carries the joined token's own rank (shared
      ranks, not list positions). With the encoder's (rank, leftmost) order this is tiktoken's merge.
    - Whole pieces go through the existing whole-word table.
    - No added-token recognition is registered, so `[INST]` in text encodes as text.
  - **Split pattern.** The `Tekken` split is hand-coded and must equal `tekken.json`'s `config.pattern` verbatim. It
    is Inkling's split without the contraction suffix, with numbers grouped in threes from the right. A run of n
    numbers opens with ((n − 1) mod 3) + 1 of them. Later groups take three without rescanning, so long digit runs
    stay linear.
  - **Results.** `infernix_mistral5_tokenizer_golden_real_test`, on `tekken.json` from revision `9cd610c3`:
    - The committed golden of 3,554 strings and the `--sweep` of 345,556 strings: 0 differences from
      mistral-common, round trips included. The sweep re-encodes every ordinary token whose bytes are valid UTF-8 and
      every codepoint in blocks.
    - Every one of the 262,144 tokens decodes to its bytes, checked by an independent base64 decode. The special
      tokens decode to their names and are skipped on request, and EOS is the default stop.
    - Loading takes 0.50 s.
    - The golden caught a left-aligned digit grouping (134 cases). It cannot catch splits given distinct ranks in
      place of shared ones: a search of 800,000 random and periodic words found no word where the two differ for
      this vocabulary. The shared rank is kept because it is tiktoken's rule.
    - Qwen3.5's, Qwen4's and Inkling's tokenizer goldens still pass.
  - **Gates:**
    - every single byte;
    - decoding every rank;
    - re-encoding every rank's bytes canonically;
    - differential split boundaries against mistral-common over the tokenizer corpus;
    - typed control markers kept separate from regular user text, so a literal `[INST]` in user text encodes as text.
- **Chat encoding.**
  - A native port of mistral-common's v15 instruct tokenizer: BOS; `[SYSTEM_PROMPT]`; `[AVAILABLE_TOOLS]`;
    `[INST]…[/INST]`; assistant turns ending `</s>`; `[TOOL_CALLS]name[ARGS]{json}`; `[TOOL_RESULTS]`; `[THINK]` history
    rules; `[MODEL_SETTINGS]` for `reasoning_effort` and `json_schema`; images.
  - Goldens per message shape (SQ8). Control tokens come only from the encoder, never from data (the 35B's D14 rule).
  - **Built (2026-12-18, `src/models/mistral5/frontend/chat_encoding.{h,cpp}`, `python_json.{h,cpp}`; the frontend
    does not call it yet).** The port of `encode_chat_completion` in serving mode: the V15 normalizer (consecutive
    user and assistant messages merged with "\n\n", system and tool messages kept one by one, a turn's tool results
    ordered by its calls, tool-call arguments re-rendered by Python's `json`), the V15 validator (role order, call and
    result ids paired, names, a trailing assistant only when continued) and the V15 encoder. Infernix's messages map
    on as the header states: reasoning is a closed `[THINK]` chunk, left open when a continued final message has
    reasoning alone.
  - **Evidence.** `infernix_mistral5_chat_encoding_golden_real_test` against `generate_chat_golden.py`'s 43
    conversations (35 encoded, 8 refused, both as mistral-common 2.0.0rc1 does) and 679 JSON texts against Python's
    `json.loads`/`dumps` (tricky literals, 300 random binary64 values, 300 random decimal literals; 29 refused):
    0 differences. Mutations caught: repr's fixed-notation bound (5 texts), unsorted tool results (1 conversation).
  - **The `json_schema` model setting (2026-12-18).** `ChatRequest::json_schema` renders before `reasoning_effort`
    by Python's `json`: a json_schema response format's own schema (strict or not), `kJsonObjectSchema` (any object
    or array) for json_object, nothing for text. A schema that is not a JSON object is refused. Golden: 6 response
    format cases (key order, Python number spellings, with tools, a refused array); mutation caught (the setting's
    key order).
  - **Whole chats (2026-12-18).** `ChatRequest::whole_chat` (tokenize_chat's chats, for scoring) validates as the
    reference's agnostic mode: no rule for the last message's role, no unanswered-call rule at the end. Golden: 4
    whole-chat cases; mutation caught.
  - **Not ported:** the Draft 7 validation of tool parameter and response schemas (an invalid schema is rendered,
    not refused), images, and nesting between 990 levels and CPython's recursion limit. A tool declaration without
    `parameters` renders `{}`, which mistral-common's `Function` cannot express. A mid-conversation system message
    after an assistant turn is refused, as the reference refuses it.
- **Frontend: first slice built (2026-12-18, `src/models/mistral5/frontend/frontend.{h,cpp}`; no Program constructs it
  yet).**
  - Prepares text conversations for a new turn, a continued final message (an open `[THINK]` starts the turn in
    reasoning) and the next turn's history (probe messages, cut after the next `[INST]` or `[TOOL_RESULTS]`). Applies
    the effort mapping below, also from `chat_template_kwargs` (`reasoning_effort`, `enable_thinking`; other keys
    refused: there is no template). Marks what the model writes (each assistant message, `[THINK]` through `</s>`).
    Tap hints: message starts, the leading system block, the model settings' start. Tool names: listed minus
    withdrawn, then deferred, or open. Stops: `</s>`. Sampling: the card's preset for every effort, top-k unlimited.
  - **Refused until later slices:** images in prompts without `FrontendOptions::vision`, which nothing sets until
    the tower and the Engine's image spans are built; the frontend's images are built (below).
  - **Images in the chat encoding (2026-12-18).** User and tool media parts are image chunks (`ChatRequest::images`
    gives their grids): aggregated as the reference aggregates non-text chunks, each chunk encoded on its own, a
    content of text chunks then one image putting the image first (`force_img_first`); system and assistant images
    refused, as the reference refuses them. Chat golden: 9 image conversations (text then image, image then text,
    text-image-text, two images, consecutive users, a later turn, a capped image, a tool result with an image) and 2
    refusals, all as mistral-common; mutations caught (no image-first rule: 3 cases; images aggregated as text: 9).
  - **Image encoder built (2026-12-18, `frontend/image.{h,cpp}`; SQ9).** The grid and tokens, Pillow's compositing over
    white (its DIV255 rounding), OpenCV 5.1's `INTER_AREA` on float32 ported as its CPU code computes it (area tables
    when both sides shrink, whole-factor sums, the area mode's linear weights otherwise; separate multiplies and adds,
    as its SIMD and scalar code both do, and `-ffp-contract=off` on GCC/Clang), and the normalisation, each in float32.
    Evidence: `infernix_mistral5_image_test` against `generate_image_golden.py`'s goldens (mistral-common 2.0.0rc1,
    opencv-python-headless 5.1.0): 28 images (every resize regime, the cap with a half-to-even tie that decides 18 or
    19 rows, whole factors 2 and 3, extreme aspects, RGBA, L, LA, a palette with a transparent index; JPEG 4:2:0,
    4:4:4 and gray, WebP lossless with alpha and lossy, each decoded by Pillow there and by the Windows media decoder
    here) bit-equal by a weighted checksum of every value and by stored values or samples. Not checked: the Linux
    decoder path (FFmpeg), other JPEG and WebP encoders' files. Five mutations caught (half away from zero at
    the cap; a fused multiply-add in the linear and in the area paths; no compositing rounding; division in the
    whole-factor path). Departures, open: the media decoder applies EXIF orientation (mistral-common's `Image.open`
    does not); an RGB PNG's tRNS colour becomes transparency (Pillow leaves an RGB image as it is); 16-bit and CMYK
    sources follow the decoder.
  - **Frontend images (2026-12-18, `frontend.{h,cpp}`, `image.{h,cpp}`).** With `FrontendOptions::vision`, each
    user or tool image takes its grid from the decoder's geometry probe. No pixel is decoded for the context
    check, `count_tokens` or `tokenize_chat`. `prepare` then decodes and processes each image in encoded order,
    which differs from request order when a turn's tool results are reordered. `ImageSpan::source` names the
    image, and `PreparedPromptData::images` holds the first token, the token count and the float32 pixels. A
    decoded grid that differs from its probe's is a logic error.
    - Prefix keys: each full block carries the cumulative key of the images begun before its end (placement,
      grid and every pixel's bits), as Inkling 2's do. Same-grid images give the same ids.
    - Departures (none applies unless a request or the operator sets it): `OwnedMedia::image_max_long_side` lowers
      the max side the reference's rule scales to, and `--vision-max-merged` (cells, default 32,768) shrinks an
      image to the largest max side whose grid fits, keeping the aspect by the same rule. An image whose request
      refuses downsizing is refused (`MediaBudgetExceeded`). Video is refused. `vision_image_budget` reports
      28-pixel cells and an area of the max side's cells squared; an area cannot express the side cap.
    - Evidence (Windows, MSVC Release): `infernix_mistral5_frontend_images_real_test` on the checkpoint's
      `tekken.json` (text then image, reversed tool results, same-grid images with different pixels, the 512 cap,
      a 20-cell budget downsized and refused, history, the refusals) and `infernix_mistral5_image_test`'s fit
      against a brute-force search; all nine Mistral 5 CTests pass. Mutations caught: images attached in
      encounter order; image blocks keyed without their pixels.
  - **Response formats (2026-12-18).** `PromptOptions::response_format` carries a JSON object or JSON schema format
    (serving's `translate.cpp` copies it from the request's constraint; other constraints leave it unset), and the
    frontend renders it as the `json_schema` setting. Other families' prompts do not change. The constraint itself is
    refused until the constrained route. Mutation caught: the format ignored.
  - **Open:** a system message after an assistant turn (refused as the reference does;
    lowering it to a user turn would serve Anthropic's mid-conversation system messages); the Program's sampler must
    apply min_p 0.005 over the whole vocabulary at top-k 0 (Inkling's whole-vocabulary path requires min_p 0).
  - **Evidence:** `infernix_mistral5_frontend_real_test` on the checkpoint's tekken.json (every effort's ids against
    the encoder's at its mapped setting, the refusals, model-written spans, both history probes against the next
    request's ids, continued reasoning, taps, tool names, defaults, a session reading a call). Mutations caught:
    medium mapped to low; the history cut before its opener.
- **Output session.**
  - `[THINK]…[/THINK]` reasoning channel. A stray `[/THINK]` is absorbed. `[TOOL_CALLS]` from reasoning ends it.
  - Tool calls `[TOOL_CALLS]name[ARGS]{json}`, repeated for parallel calls. The arguments must be one JSON object;
    `--tolerant-tool-calls` keeps the first complete JSON value, as the reference does (table below).
  - Call ids are serving's own (the reference's server makes 9-character ones). The model never sees an id: v15
    renders none, and v13+ validation takes any non-empty id but `"null"` (2026-12-18, golden below).
  - **The reference's parser (fork `vllm/parser/mistral.py` on the `parser/engine` state machine, read 2026-12-18;
    behaviour distilled with line references in the session's working notes).** Four states: content, reasoning,
    call name, call arguments; the start is content. Markers count by token id: `[THINK]`, `[/THINK]`, `[TOOL_CALLS]`
    and `[ARGS]`; their spellings in ordinary tokens are text. Every other special token is dropped. `[THINK]` opens
    reasoning anywhere in content (several blocks join without a separator); `[THINK]` inside reasoning and
    `[/THINK]` in content are absorbed; `[TOOL_CALLS]` ends reasoning or content and opens a call; a name runs to
    `[ARGS]` or the first `{` of its text (the `{` starts the arguments); the arguments run to the next `[TOOL_CALLS]`
    or the end, and nothing returns to content after the first call. A marker with no transition (`[TOOL_CALLS]`
    twice, `[/THINK]` in a call) adds its spelling to the name or arguments. Finalised (non-streamed) arguments are
    the first JSON value of the stripped text, `{}` when empty, the raw text when not JSON, any value kind accepted;
    names are stripped, not checked against the tools; a call with empty name and arguments is skipped. Reasoning's
    trailing whitespace is dropped. Content is stripped when calls follow, and whitespace-only content before a call is
    dropped. Its streamed path differs from its finalised one in five places (trailing argument text is streamed,
    content not stripped, no name strip, no schema coercion, empty calls kept).
  - **Infernix's rules and their departures** (one rule for streamed and final output, which must agree):

    | Case | Reference | Infernix | Why |
    |---|---|---|---|
    | The prompt left `[THINK]` open (a continued final message holding reasoning alone) | starts in content | starts in reasoning | the encoder opened the block; its continuation is reasoning |
    | Arguments not one JSON object (invalid, truncated, another value kind) | published as the raw text | the call is text (`MalformedStructure`) | `types.h`: malformed free-generation markup returns as text; serving requires one object (`anthropic_messages_response.cpp` `tool_input_text`) |
    | Empty name; a name the turn does not declare | published | text (`InvalidToolName`, `UndeclaredTool`), unless the client keeps its own tools | as Qwen's and Inkling's sessions |
    | `name{json}` without `[ARGS]`; text after the first JSON value | accepted; trailing text dropped (finalised) or streamed | `--tolerant-tool-calls` only (counted recoveries); otherwise the call is text | the strict default publishes only well-formed calls, as Qwen's (`tolerant_tool_calls` off) |
    | A marker inside a name or arguments; `[TOOL_CALLS]` twice | its spelling joins the call | that call is text (the second `[TOOL_CALLS]` opens the next call) | a control token is never call data |
    | `[TOOL_CALLS]` in a turn without callable tools | parsed as a call (`tool_choice` none: discarded) | the rest of the turn is text | as Inkling: without tools a call is text; the grammar keeps a `none` turn from opening one |
    | Whitespace | finalised and streamed rules differ | reasoning's trailing whitespace dropped at its end; content's trailing whitespace held and dropped when a call opens; whitespace-only content before a call dropped | the reference's finalised result, except leading whitespace of non-empty content before a call (kept: content streams before the call is known) |
    | Call ids | 9 characters `[A-Za-z0-9]`, unseeded | not the session's: serving's own ids, used as they are | `GeneratedToolCall` carries none; v15 renders no id |
- **Thinking controls.**
  - `reasoning_effort`: Infernix's vocabulary maps onto low/high/max (owner, 2026-12-18): minimal → low, low → low,
    medium → high, high → high, xhigh → max, max → max; unset is the model's default, high.
  - **No reasoning-off mode.** The card offers three efforts (low, high, max; default high) with one sampling
    recommendation for all (temperature 1.0, top_p 1.0, min_p 0.005), and the v15 settings refuse "none". "none" and
    thinking off (`enable_thinking` false) are refused with a message naming `low`, the fastest supported effort.
    A prompt that opens and closes an empty `[THINK]` block skips reasoning by construction, but the model was not
    trained or evaluated that way, so chat requests do not get it (owner, 2026-12-18). A thinking budget (below) bounds
    reasoning length within a supported effort.
  - **`/v1/decide` uses the empty-`[THINK]` prefill (owner decision 2026-12-18).** A decision needs the prompt to end
    inside the answer (`PromptOptions::open_answer`), and the model writes its reasoning first, so the answer opener
    is `[THINK][/THINK]` after `[/INST]`: the reply's next token is the answer's first. The decision's quality row
    measures the decisions it gives against the same labels read after the model's own reasoning, and the result is
    disclosed.
  - **Built (2026-12-18, frontend).** `open_answer` appends `[THINK][/THINK]` to a new turn's prompt (prompt text, not
    model-written); `/v1/decide`'s thinking off (`enable_thinking` false, or "none") is accepted there at the setting
    `low`, an explicit effort kept; the summary's reasoning is over (no thinking controls); the session bans
    `[THINK]` for the turn; an output constraint or tool policy beside it is refused (as Inkling 2); a continued
    message is refused. Frontend test: the opener's ids at low and at an explicit max, the ban, a session reading
    an answer, the refusals; mutations caught (no opener: 2 checks; no ban). Not yet: `/v1/decide` through the
    Engine and its quality row (no Program).
  - Budgets with `--thinking-budget-message`, end-in-thinking, the reasoning-loop guard, restore and preserve
    thinking, all per the serving docs.
- **Tools and constraints.**
  - Every `tool_choice` form, parallel, strict, custom and deferred tools; GBNF, JSON object and schema, regex and
    choice over the tekken vocabulary.
  - `--tolerant-tool-calls` gets Mistral-format recoveries taken from the reference parser's behaviour (the first JSON
    value; the `{` separator).
  - **Constrained route built (2026-12-18, `src/models/mistral5/frontend/constraints.{h,cpp}`, Inkling 2's
    structure).** A turn is reasoning (`[THINK]` blocks; a prompt-opened one starts inside), then the content
    constraint's text, or free text and then calls, each `[TOOL_CALLS]NAME[ARGS]ARGS` (ARGS a strict tool's schema,
    else any object; whitespace runs of at most 32), then `</s>`. The four markers are spelled 0xFF in the compiler's
    vocabulary, so only token rules write them. Tool policies as Qwen's and Inkling's contract (auto, required,
    named, none, parallel false; a JSON answer or calls); `ToolConstraintMode::Basic`, the default, protects every
    call; Automatic leaves non-strict auto calls free. Custom stops, raw output and a non-JSON answer beside tools are
    refused. Strict tool schemas keep their property order (the frontend's JSON is ordered).
  - **Evidence:** `infernix_mistral5_constraints_real_test` on the checkpoint's tekken.json: seeded mask walks of ten
    constrained turns (schema, regex, choice, required, named strict with parallel false, none, auto, a JSON answer
    or calls, JSON under a thinking budget, a prompt-opened `[THINK]`), 3-6 of 6 walks a case reaching `</s>`, every
    finished walk's output valid; first masks (only `[THINK]` of the markers before an answer, only `[/THINK]` inside
    an opened block); out-of-mask tokens refused; four refusals. Mutations caught: parallel ignored (4 walks with 2-3
    calls), the opened block ignored (first mask and 4 walks). The test's JSON oracle is Python's json (a number past
    binary64's range is valid JSON, which nlohmann's parser refused: found under a mutation's other seeds).
    Not yet: mask cost measurements, an Engine-level constrained run (no Program yet).
- **APIs.** OpenAI chat and responses, Anthropic messages, `/v1/decide` (single-token labels in tekken), score,
  `/v1/models`, metrics, slots and monitor. These are generic.
- **Frontend exit gate: protocol and replay parity.**
  - **Tool-call ids: no mapping needed (settled 2026-12-18).** v15 writes no id into the prompt: it pairs each result
    with its call by id (v13+ validation takes any non-empty id but `"null"`) and orders a turn's results by its calls.
    The public API ids (OpenAI `call_…`, Anthropic `toolu_…`) are used as they are, so a re-render cannot change
    which result belongs to which call. Golden: the same parallel calls with 9-character and with public ids, results
    in reverse order, encode to the same 125 ids in mistral-common and in Infernix; `"null"` is refused (mutation
    caught).
  - **Goldens.**
    - Pinned to one mistral-common version, recorded with the goldens.
    - Each golden holds the raw text bytes, the token ids, the native model settings and the incremental output
      events.
    - Built from both the installed checkpoint's `tekken.json` and the pinned upstream goldens.
  - **Cases:**
    - two parallel calls with their results returned in reverse order;
    - a custom tool call;
    - stored against stateless replay, including after a server restart;
    - literal special-marker text in user content;
    - a marker or JSON value split across stream chunks.
  - **Decide and schedules.**
    - The same gate covers real `/v1/decide` label sequences and generated schedule sequences: digits, signs,
      separators and EOS, not just the schema.
    - The decide alphabet is built from the tokenizer when the engine attaches (`src/serve/http_server.cpp:769`). A
      label without a native token sequence gets a clear capability result, never a silent remapping.
- **Sampling preset.** temperature 1.0, top_p 1.0, min_p 0.005 (the card).
- **Built (2026-12-18, Codex)** — `08de01cc9`, claim `1d38399a6`.
  Closes the full-domain sampler gap noted above. Files
  `include/infernix/{ops/vocabulary_filter.h,types.h}`,
  `src/ops/{basic_sources.cmake,launcher/vocabulary_filter.cu}`,
  `tests/ops/{tests.cmake,test_vocabulary_filter.cpp}`,
  `src/models/mistral5/program/{score,generation,lanes,chain}.cpp`,
  `tests/models/mistral5/test_chain_real.cpp`,
  `tools/bench/mistral5_drafting.py`, `docs/{cli,serving}.md`.
  Top-k 0 with active filters previously reached a top-20 cap,
  and temperature > 0 with no rank limit skipped MTP. Min-p now
  compares against the upward-rounded logit threshold over the
  whole allowed vocabulary. Top-p < 1 uses an ordered radix sort
  and deterministic FP64 mass reductions, before min-p clipping.
  Reuse the full-domain Gumbel sampler at the produced position.
  Verify each column with its draft history, then accept through
  the first mismatch. Keep constraints on the plain path. This
  **can change sampled text** wherever the old cap was active.
  No model arithmetic or other family's draws changed in the code.
  - Windows RTX 5090 sm_120a, MSVC Release CUDA 13.4.92, venv
    Python 3.11. Passed
    ```powershell
    $base='E:\Infernix\.local\nemochonk\codex-score-1218'
    $env:INFERNIX_TEST_MISTRAL5_FULL='E:\Infernix\.local\nemochonk\out\mistral5-nano-full-20261218.infernix'
    $py='E:\Infernix\.local\venv311-cuda\Scripts\python.exe'
    & $py -m py_compile tools/bench/mistral5_drafting.py
    .\build_native_target.bat infernix_ops_sampling_test infernix_mistral5_chain_real_test infernix_mistral5_generation_real_test infernix_mistral5_multimodal_real_test infernix_mistral5_pair_real_test infernix_mistral5_vision_real_test infernix_ops_elementwise_test infernix-serve infernix_bench infernix infernix-perplexity
    .\build-windows\tests\Release\infernix_ops_sampling_test.exe vocabulary_filter
    .\build-windows\tests\Release\infernix_mistral5_chain_real_test.exe
    .\build-windows\tests\Release\infernix_mistral5_generation_real_test.exe
    .\build-windows\tests\Release\infernix_mistral5_multimodal_real_test.exe
    & $py -B -m tools.bench.mistral5_drafting --sample --serve "$PWD\build-windows\apps\Release\infernix-serve.exe" --artifact $env:INFERNIX_TEST_MISTRAL5_FULL --out "$base\sampler-1" --max-depth 2
    ```
    Filter output matched a complete CPU sort and FP64 weights,
    every adjusted or excluded logit, widths 1/3/4/8, domains
    31/1025/262144, masks, penalties, reasoning-close and withheld
    IDs. At T=1e−9 with ties and p=.625 kept 163840. At p=0 kept
    one. At card settings, minimum support 27938. Hit tokens beyond
    rank 20. Nonfinite failures preserved, missing history refused,
    count buffers unchanged. Filter scratch at card width 8 was
    8192 B, nucleus peak 6349567 B and the plan must reserve it.
    The generation test had 8208 frames vs 8211 before. Explicit
    top-20 control diverged from card sampling as required.
  - K1/3/7 and auto matched plain greedy and sampled continuations
    including top-p .89, min-p .003, unlimited and penalized runs.
    C8 mixed, accepted 102/147, 145/283 and 149/507. K7 used
    422 frames and 242/256 MiB graph allowance. Fault and retry,
    cancellation, grammar, FP8 odd pool and readout passed. After
    removing the separate SiLU cast, mixed inputs again passed,
    161/162 restored. Resident plain vs streamed K1 cold/encode/
    reuse ms 285.0/47.1/9.8 vs 554.5/245.4/9.7 (different chunks).
  - Venv `python.exe -B -` over `sampler-1/k{0,1,2}.json` with
    `compare` in the benchmark. §12's eight inputs twice, greedy
    **proposals**, target preset with seed 9017 and thinking budget
    5, 128 generated tokens, expert state and prefix off.
    Identical IDs and finish reasons on all 48 responses. Mean TTFT
    ms, aggregate rates in tokens/s, summed HTTP seconds.

  | K / pass | TTFT | Prefill | Decode | Wall | Accepted |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | 0 first | 302.39 | 483.48 | 133.41 | 10.067 | – |
  | 0 repeat | 289.11 | 506.29 | 138.94 | 9.642 | – |
  | 1 first | 316.42 | 461.86 | 136.24 | 10.031 | 403/593 |
  | 1 repeat | 297.25 | 491.90 | 149.57 | 9.178 | 403/593 |
  | 2 first | 314.70 | 464.35 | 124.38 | 10.709 | 506/980 |
  | 2 repeat | 289.43 | 505.67 | 139.43 | 9.629 | 506/980 |

  Combined K0/1/2 136.12/142.60/131.48 tok/s. Against plain, K1/K2
  decode wins 12/5 of 16, worst −8.56/−14.31%, wall wins 10/5,
  worst +8.44/+15.00%. TTFT wins 0/2 of 16, worst +8.13/+9.18%,
  prefill wins 0/3, worst −7.54/−8.61%. Compare sampled proposals
  separately. No claim of optimal depth or complete sampler
  distribution qualification across weights or contexts.

---

## 16. Feature parity table (playbook §2.4, from the whole engine)

- **Columns.**
  - "Work" is Reuse, Instantiate (this model's shapes and registrations), Build (new), or N/A with its reason.
  - "Check" names the evidence.
  - "Result" is Pending on every row until its check runs.
- **Weight sets.** Rows apply to all three weight sets (`default`, `served`, `exact`) unless the row names one. The
  real-test matrix runs each speed-affecting row on `default` and `exact`, and the quality rows on all three.
- **Source.** The inventory was taken 2026-12-17 from `option_table.cpp`, `docs/cli.md`, `docs/serving.md`, the model
  guides, the launcher and the test registrations.

### 16.1 Artifacts, conversion, stored resources

| Feature | Applicability | Expected behaviour | Work | Check | Result |
|---|---|---|---|---|---|
| Recipe `mistral5_nano` | one artifact (D3) | converter writes the checkpoint's bytes, UE8M0 scales, MXFP4 records, Uses | Build | conversion + artifact contract tests; real conversion | Text, MTP and vision converted and independently verified (§6.2). Remaining resources tracked below |
| MXFP4 import and record codec | yes | exact; refuses out-of-range exponents and row spreads | Built 2026-12-17: `mxfp4_e2m1_g32_e8m0` + `mxfp4_expert_rg16_v1` (Python codec, C++ geometry and registry, docs) | `tests/artifact/test_mxfp4_expert.py`, `test_reader.cpp`; the checkpoint census (every expert's scales; layer 5 round trip) | Codec **passed**. Import enforces the live spread limit of 90 (`test_mistral5_experts.py`), all 28 real banks verified (§6.2) |
| Load-time codec, `--weights default` | yes (explicit D4) | canonical versioned codecs (`q8_g32_canonical_v1`, MXFP8 stored-scale), scale and code planes bit-identical to the Python encoders; bounded per-object staging; Info disclosure | Device encoders built (§6.3). Integrate with `q8_weights` | edge fixtures; artifact-wide digest; peak-memory, failure-retry and cancellation gates (§6.3); log line; `--plan` | Both CUDA encoders passed Op and sampled checkpoint checks (§6.3). Explicit Q8 works but failed O3 (§14.4). Artifact-wide digest and failure gates open |
| `--rebuild-component mtp=` | for the MTP format trial | cross-format rebuild with regenerated metadata; trunk, embedding and head digests unchanged | Build | cross-format rebuild; same-format `--refresh`; refusal on a changed shared input or Use | Small cross-format and refusal tests passed (§6.2). Full BF16/MXFP4 MTP rebuild and retained digests verified (§9.12). Format choice open |
| `--weights served` | yes | MXFP8 on scaled tensors, BF16 elsewhere; disclosure | Build | same tests | Implicit for ordinary and reference runs after O3. Plan, full generation and scoring passed (§6.1). Fork drift remains (§14.4) |
| `--weights exact` | yes | stored bytes bound; no conversion | Build | binding test; `--plan` | Full scoring with zero conversions and lossless split vs forced generation passed (§6.1). Full qualification pending |
| `--lossless` with `--weights default` or `served` | refused | error naming `--weights exact` | Build | refusal test | Passed both refusals and accepted exact (§6.1) |
| `--refresh` splice | Preview re-publication | re-published objects spliced | Reuse | refresh test on a changed object | Splice of a changed component tested (§16.10) |
| `.conversion.json` report | yes | as other families | Reuse | conversion test | Report and retained method checks passed (§6.2) |
| MTP block, re-quantized for drafting | yes | starting forms `q8_g32_fp16` projections and `q2_g64_fp16` experts (`grouped_mse` over the exact MXFP4 values), written at conversion; formats as recipe parameters for the trial; source bytes not stored | Build recipe rows on `_flash_next_drafter` | conversion test; independent decode oracles; pre-upload trial (§9.12) | Starting forms verified (§6.2). Q8/Q2 averaged fewer emissions per verification round at all depths vs BF16/MXFP4 (§9.12). Format choice open |
| Proposal head and `proposal/token_ids` | yes | Q4 head over 131,072 tekken tokens from a tekken frequency ranking | Instantiate `add_official_proposal`; Build the tekken ranking | proposal test; `head_screen` | All 131072 Q4 rows, scales and IDs verified on the full artifact (§6.2), paired drafting passed (§9.12) |
| 2-bit head screens | yes | `screen/output_head` and `screen/proposal_head` written at conversion | Instantiate `--screen-heads` at H 3,072 | screen test; `screened-lm-head` qualification | Both stored and verified on tiny and full artifacts. Proposal screen, synthetic target kernels and paired trials in §§9.9, 9.12. Target qualification open |
| Vision tower | yes | BF16, bit-exact, vision component | Build mapping | vision golden against R1 | All 276 tensors verified (§6.2). Projector comparison outside target (§9.10), image parity pending |
| `.cpu-rates` sidecar | yes (CPU miss service) | measured once, reused | Instantiate | real test | CPU team and saved-rate reuse tested (§9.8). Other hosts pending |
| `.expert-state` warm start | yes | warm start restores the cache | Instantiate | warm-start real test | State restore, cold and calibrated paths tested (§9.8). See seed and startup costs there |
| Ablation sidecar | yes | as other families | Instantiate | `dynamic_ablation` | Native static and gated tests passed (§16.8). Trained fit open |
| LoRA PEFT folders | yes | read beside the artifact | Instantiate | `lora` | Synthetic binding, planning, lossless and draft tests passed (§16.8). Trained adapters open |
| Loop adapter | none published for this model | refused | N/A (input) | refusal | Refused at startup |
| PLE n-gram table and volumes | the model has none | – | N/A (architecture) | – | – |
| GGUF import | feasibility pending (§24.2 item 4): llama.cpp has the architecture and community Nano GGUFs exist, unverified | comparator gate first; no product import planned | O17 | O17's mapping and logit checks | – |
| Publication (HF, card, deploy `.bat`) | owner approval | – | Phase 7 | – | Pending |

### 16.2 Offloaded experts

- **Claimed (2026-12-19, Codex; taken over by Claude)** — Coordinate RAM pressure
  across the Nano prefix cache and the SSD expert tier. Release
  prefix slabs first, refill experts first, preserve the pinned
  minimum and test against a fixed expert placement with a
  simulated RAM reading, including with prefix reuse disabled.

- **Built (2026-12-19, Claude)** — `HostPressure` also resizes an
  SSD expert tier. Files
  `src/runtime/expert_offload/prefix_pressure.{h,cpp}`,
  `src/models/mistral5/program/{prefix.cpp,program.h}`,
  `src/models/inkling2/program/program_impl.h` (call site only),
  `tests/models/mistral5/test_tier_real.cpp`. Flash-Next's order:
  prefix slabs are released first and experts refilled first. The
  tier keeps its pinned minimum. It resizes only with no round,
  binding or expert copy open.
  - Windows RTX 5090, MSVC, CUDA 13.4 Release. The M1 tier test
    with prefix reuse off and a simulated reading of 1 GiB then
    64 GiB took the tier from 1,069,547,520 to 802,160,640 bytes
    and back. All 21 full-vocabulary rows were exact before,
    during and after. `infernix_mistral5_prefix_cache_real_test`
    (prefix-only shrink and growth) passed.
  - Open: both tiers shrinking together, a pinned chunk retired
    (this tier has one chunk, so only unpinned records left), a
    resize between rounds of a running request, and the full
    artifact. Inkling 2 compiled and was not rerun.

| Feature | Applicability | Expected behaviour | Work | Check | Result |
|---|---|---|---|---|---|
| VRAM expert cache, frames, calibrated order | yes | as Flash-Next | Reuse runtime; MXFP4 bank kind Build | banks real tests; miss-path oracle | Real frame replacement, landings, CPU assist and calibrated starts passed (§§6.1, 9.8, 11) |
| RAM tier, `--expert-ram-mib`, `--expert-ram-layout`, `--expert-pin-mib` | yes | 47.9 GB page-locked by default | Reuse | RAM-tier real test | Full, exclusive, limited RAM and undersized pin rejection tested (§9.8). Dynamic expert tier resizing open |
| SSD tier, `--expert-stripe` | yes | as Flash-Next | Reuse | SSD-tier real test | Same-device stripe correctness passed on M1 and full (§9.8). Two-drive timing open |
| CPU miss service (A16 exact, A8) | yes | AVX2/VNNI kernels; matches GPU bits on exact routes | Build | CPU oracle test; miss real test | A16 GPU and CPU bit checks passed, including forced logits (§9.8). MXFP8 inputs built (§16.10) |
| Multiplicity planner, link price | yes | as Flash-Next | Reuse | `wide_plan` style test | A16 CPU/link split used on full model (§9.8). Further calibration open |
| `--route-trace` | yes | trace of 512/top-10 routes | Reuse | trace test | Real trace and calibrated order (§9.8). Stripe collision rejected |
| MTP drafter expert pool | not needed while the MTP experts are VRAM-resident in `q2_g64`; used only if the sweep picks MXFP4 MTP experts | slots behind the pool | Reuse if chosen | n-pass identity at slot counts | Pending |
| `--expert-tail-skip` | yes (approximate) | refused with `--reproducible` and `--lossless` | Instantiate | real test; refusal | Pending |
| `--expert-csf` | NVFP4 scale compression only | refused | N/A as defined (a UE8M0 analogue is a later candidate) | refusal | Refused for MXFP4 (§9.8) |

### 16.3 Execution, memory, scheduling

- **Claimed (2026-12-19, Codex; taken over by Claude)** — Replace Nano's full-output
  page reservation with per-unit coverage on the shared pool.
  Retain the recovery permit through Replay until new progress.
  Force contention and check exact plain and drafted outputs,
  penalties, reclaimed pages, and priority work on the public
  Engine. Keep the no-pressure controls.

- **Built (2026-12-19, Claude)** — Per-unit KV pages, pause, Replay
  and cached resume. Files `src/models/mistral5/program/{lanes.cpp,
  prefix.cpp,program.h,transactions.h}`,
  `tests/models/mistral5/{test_preemption_real.cpp,tests.cmake}`.
  A request binds with the pages of its first prompt call and
  reserves each later unit. A resumed one holds its whole replay
  and one round, so it makes new progress before it can be short
  again. It restores the deepest cached prompt prefix below its
  paused frontier and replays the rest. Generated tokens are not
  cached at a pause.
  - Windows RTX 5090, MSVC, CUDA 13.4 Release, full artifact,
    512-token pool and context, four requests of 320–420 tokens
    (greedy, sampled, presence penalty). Every output equalled
    the same request alone in the same Engine.

    | Case | Pauses | Replayed tokens | Paused |
    | --- | --- | --- | --- |
    | plain, INT8, two lanes | 3 | 628 | 1.80 s |
    | K3, INT8, prefix cache, three lanes | 2 | 162 | 0.66 s |
    | K1, BF16, three lanes | 3 | 597 | 2.26 s |

    No pages were left allocated. The earlier Program reserved the
    full output and could not pause, so the test's pause
    requirement fails there by construction (not rerun on it).
    `infernix_mistral5_generation_real_test` (eight lanes, no
    pause) and the prefix cache test passed.
  - Open: priority decisions under pressure, images and LoRA across
    a pause, long prompts, and the cost of pauses against queueing
    under load.

| Feature | Applicability | Expected behaviour | Work | Check | Result |
|---|---|---|---|---|---|
| Lanes 1-8 | yes | as `qwen4` | Build in the new Program on Inkling 2's lanes (D2) | lanes real test | Two and eight lanes tested concurrently, outputs matched solo (§13). Wider workload coverage pending |
| Decision lanes (`/v1/decide` priority) | yes | as `qwen4` | Reuse | `decide` | Answered beside two generations through the server (§16.10) |
| FIFO with bypass | yes | as `qwen4` | Reuse | scheduler tests | Shared scheduler, no Nano-specific test |
| Preemption + Replay | yes (GDP replay records, §9.2) | bit-identical resume | Instantiate | `preemption` | Passed, plain and drafted, INT8 and BF16 (above). Decisions, images and load open |
| Free-cache resume | yes | as `qwen4` | Instantiate | `resume_cold` (exact model) | Resume from the cached prompt prefix passed (above). Generated state is replayed. `resume_cold` open |
| Prefill groups | yes | as `qwen4` | Instantiate | `prefill_group` | Built, every logit equal to the solo prompt's. Opt-in, short prompts waited longer (§16.10) |
| `--prefill-chunk` | yes, default 16,384 | width-invariant on reproducible | Instantiate | call-split bit test | Full INT8 served C1 passes 128 through 4096 (§6.1). Explicit D4 wide checks in §11. Other profiles and automatic 16K open |
| CUDA Graphs at startup | yes | every (B, T) captured | Reuse | `startup_capture` | Captured target and combined proposal/verify widths tested (§§11–12). Additional profiles open |
| `--no-cuda-graph` | refused except with `--lossless` (the `qwen4` rule) | refusal | Reuse | refusal | Current engine allows eager controls. Eager vs graph tests passed (§§11–12). The proposed refusal remains open |
| KV storages ×8 | yes | all eight through `KVTile` | Instantiate (group 16, NoPE, index keys) | `kv-*` | BF16, INT8, FP8 and blocked FP8 exercised (§13). Remaining codecs pending |
| `fp8-blocked` KV (the reference row) | yes (SQ3 settled, O14) | exact reference row | Build | KV oracle | Codec oracle and Engine checks passed (§13, `0a6a13825`, `aafe0c8da`). See R1-S8 for the remaining model gap |
| `--kv-capacity`, elastic KV | yes | as Flash-Next | Instantiate | capacity test | Automatic and explicit shared pools tested (§6.1). Elastic growth built (§16.10) |
| `--max-context` to 1,048,576 | yes | native 1M | Instantiate | `long` | Starts and replies at 1M, no long prompt run (§16.10) |
| `--plan`, `--vram-headroom-mib`, `--vram-past-budget` | yes | plan matches startup | Instantiate plan inputs (playbook §4.3) | plan vs startup | Scoring plans matched KV and workspace (§5.1). Explicit and automatic generation pools tested (§13). Budget overrides not fully verified |
| RAM plan, `--ram-free-mib`, `--ram-resize` | yes | as Flash-Next | Instantiate | RAM plan test | Pending |
| Prefix cache: device/host/SSD tiers, persistence, taps, holds, next-turn | yes | as `qwen4`, keyed by effective execution identity (§13) | Reuse; StateImage geometry and identity key Build | `prefix_cache`, `fork_route`; A→A restore, A→B refusal, refresh/rebuild refusal, boundary resume, cold fallback | Host and SSD reuse and persistence exercised (§13). Device snapshots and holds still open |
| `--host-context-mib`, `--ssd-context-*` | yes | as `qwen4` | Reuse | prefix tests | Host budget and SSD tests in §13. Further pressure tests pending |
| `--cache-host-state`, `--device-snapshot-slots`, `--cache-tool-hold-secs` | Qwen3.5-only today | refused (the new Program follows Inkling 2's prefix cache, D2) | N/A | refusal | Snapshot slots refused. Tool hold built under `free-cache-resume` (§16.10) |
| `--embedding-host` | always on for offloaded experts | – | Reuse | – | Pending |
| EngineHost model shelf | yes, keyed by weight set | as other families | Instantiate | `engine_host` | Full and partial-tier handovers, scoring, generation, precision changes and release passed (§5.1). Concurrent starts and multimodal handovers open |

### 16.4 Vision

| Feature | Applicability | Expected behaviour | Work | Check | Result |
|---|---|---|---|---|---|
| `--vision` images | yes | matches R1's tower outputs | Build tower | vision golden | Experimental image prefill through public route. R1 projector drift unresolved (§9.10) |
| `--vision-offload auto/on/off` | yes | encode window lent by the expert cache | Reuse | `vision_lend` | Tower placement and expert-frame loans tested (§9.10). Numerical gate still open |
| `--vision-max-merged`, media caches | yes | as Flash-Next | Reuse | `media_reask` | Pending |
| Video input | the model is image-only | refused | N/A (architecture) | refusal | Refused in the frontend |

### 16.5 Numerical routes and precision options

| Feature | Applicability | Expected behaviour | Work | Check | Result |
|---|---|---|---|---|---|
| Default route | yes | per D3-D5 | Build | battery §2 | Served fallback (§6.1). Short paired timing in §12. Substantial KL drift remains (§14.4) |
| `--reproducible` | yes, every weight set | deterministic, request-invariant | Build invariant schedules (§9.11) | `invariance`, `reproducible`, verify-equals-decode | Split, concurrency and MTP identity cases passed (§§6.1, 11–13). Full matrix open |
| `--lossless` | yes (`exact` only) | correctly rounded; bits fixed | Build exact kernels | `lossless`, `lossless_generation` | Full text split and forced generation passed (§6.1). Final qualification open |
| `--reference` | yes, every weight set | lossless plus declared steps | Build | `lossless` | Full design scoring used for O3. Fork comparisons and open quality gates in §14.4 |
| `--reference-experts mxfp8\|bf16` | with `--reference` | `mxfp8`: the Blackwell expert arithmetic (default); `bf16`: the Hopper arithmetic R1 runs (§14.3) | Build | the R1-SB and R1-S8 rows (`bf16`); the R1-BW oracle (`mxfp8`) | Both arithmetic profiles implemented. See R1 and IQS findings in §14.4 |
| `--a16-activations` | yes | 16 bits wherever the default quantizes | Build per §9.0 | KLD; real test | Default A16, explicit restore tested on slice (§9.0). Full A16 controls and quality gaps in §14.4 |
| `--a8-activations` | yes (the checkpoint specifies A8) | 8-bit routes | Build per §9.0 | `a8`; KLD | Opt-in MXFP8 on checkpoint-scaled projections and routed experts, GPU misses. Faster long prefill, slower decode and higher mean KL on the screen (§§9.0, 14.4). No default promotion |
| `--expert-a4-activations` | if the MXFP4 wrapper passes ptxas | W4A4 prompt experts | Build | KLD; real test | Explicit prompt path built. Op and eager/captured full-model checks passed (§9.8). Approximate, quality and timing trials open |
| `--q8-weights` (Inkling's opt-in) | superseded by `--weights` | refused with a message naming `--weights` | N/A | refusal | Refused by option matrix (§14.1) |
| `--fast-path` / `--no-fast-path` | yes | registry rows at hidden 3,072 | Instantiate | `fast_paths` CPU test | Explicit target screen and sampled MTP candidates (§§9.9, 12). Exclusions and automatic qualification still open |
| `--logits-dtype` | yes | as other families | Instantiate | real test | FP32 and BF16 including exact head ties and drafted generation tested (§14.1) |
| `--no-head-screens` | yes | as other families | Instantiate | `head_screen` | Disables the proposal copy. Verified planned bytes, confidence-cut bypass and sampled output IDs (§9.9). Target candidate open |
| `--rope-yarn-factor` | NoPE | refused | N/A (architecture) | refusal | Refused at startup |

### 16.6 Speculation

| Feature | Applicability | Expected behaviour | Work | Check | Result |
|---|---|---|---|---|---|
| MTP chains, calibrated lengths | yes | drafted output equals plain output under Gumbel-max | Instantiate | `mtp` | Plain token and finish equivalence across sampled and greedy cases (§12). Wider qualification pending |
| `--draft-tokens auto` | yes, 1-7 measured | calibrated | Instantiate | timing | Built for MTP and DFlash2, up to three and seven drafts a round (§16.11) |
| `--spec-min-p`, sampled drafts | yes | verify the actual proposal law on target ids (§12) | Instantiate | `speculative_sampling`, `specdist` and shortlist edge cases | Single-row confidence cut and rejection oracles passed. Full-target K1 specdist passed. Bounded distribution and speed trials open (§12) |
| `mtp-rows` | yes | rows identity | Instantiate | rows identity, timing | Pending |
| MTP trees | yes (engine has them on Qwen3.5) | greedy identity | Build | tree greedy identity | Pending |
| N-gram copies, `--ngram-tree-nodes` | yes | as other families | Reuse | `ngram_tree` | Built. `--spec auto` copies on its measured profile, trees opt-in (§16.10) |
| Proposal head, 2-bit screens, `--lm-head-draft` | yes, stored in the artifact | low-bit by default | Instantiate at 3,072 | `head_screen` | Indexed Q4 explicit and automatic K1 checked (§9.12). Stored proposal screen checked through C8, sampled C1 timings in §9.9. Target gate open |
| MTP drafting weights (Q8 projections and Q2 experts to start) | yes | the fastest end to end in the pre-upload trial; a smaller form wins within noise | Instantiate the Q8 GEMVs and Q2 expert kernels at the MTP shapes (ReLU², latent 768/4096), and the trial's other candidate kernels (NVFP4 and Q4 linear, Q4 and MXFP4 experts) | Stage 1 acceptance and Stage 2 tok/s (§9.12), equality and distribution checks (§12) | Matched K1–7, 4096 frames. Q8/Q2 emitted 0.36–2.89% fewer tokens per round than BF16/MXFP4 by depth and sampling mode. Other formats and Stage 2 open (§9.12) |
| `--spec auto` | MTP | picks MTP | Instantiate | – | Automatic lengths and 7-draft copies on up to four lanes of the measured INT8 profile (§16.11), plain elsewhere (§6.1) |
| DFlash, DFlash2, DSpark, DSpine | no drafter published (searched 2026-12-17) | refused until one is released; then a `--draft-model` companion | N/A now (input; O10) | refusal | Pending |
| `--draft-model` companion loading | for a drafter released later | the companion path Flash-Next uses | Build when a drafter exists | companion test | – |

### 16.7 Frontend, serving, tools

| Feature | Applicability | Expected behaviour | Work | Check | Result |
|---|---|---|---|---|---|
| Chat, responses, messages endpoints | yes | schema-conformant | Reuse | schema tests + real requests | Local streamed and non-streamed chat checked (§6.1). Full schema and endpoints pending |
| `/v1/decide`, `/v1/score`, models, metrics, slots, monitor | yes | as other families; `/v1/decide`'s answer opener is the empty `[THINK][/THINK]` (owner 2026-12-18, §15) | Reuse; Build the opener | schema tests; decide quality row | Opener built 2026-12-18 (frontend test); Engine-level and quality row pending |
| Tekken tokenizer (`TokenizerPipeline::Tekken`, `token_bytes` authoritative) | yes | identical ids to mistral-common | Built 2026-12-17 | `infernix_mistral5_tokenizer_golden_real_test`: golden 3,554 and sweep 345,556 strings, every token decode, specials, bytes, EOS (§15) | **Passed** (0 differences) |
| v15 chat encoding | yes | identical to mistral-common | Build | goldens per message shape; the frontend exit gate (§15): tool ids (no mapping: v15 renders none), parallel/reversed results, custom call, stored vs stateless replay, split chunks, decide and schedule sequences | Encoder, tool ids and parallel/reversed results built (goldens); the rest pending |
| Tool calls (all `tool_choice` forms, parallel, strict, custom, deferred, `tool_constraints`) | yes | Mistral `[TOOL_CALLS]` format | Build Mistral parser | `tools` | Parser, session and policies built 2026-12-18 (§15); custom tools and the Engine-level `tools` test pending |
| `--tolerant-tool-calls`, `--tool-parameter-names declared` | yes (Mistral form) | recoveries per the reference parser | Build | parser fixtures | Pending |
| Constrained decoding (GBNF, JSON, schema, regex, choice) | yes | over the tekken vocabulary | Reuse | `grammar`, `constraint` | Frontend route built 2026-12-18 (mask walks, §15); Engine and loopback choice passed (§5.1, §15). Other Engine grammar forms pending |
| `reasoning_effort` mapping | yes | low/high/max; none and thinking off refused (SQ8, owner 2026-12-18) | Build | goldens | Built 2026-12-18 (encoder goldens; frontend test: each effort's ids at its mapped setting) |
| Thinking budgets, `--thinking-budget-message`, answer room, end-in-thinking | yes | as other families | Build mapping | `thinking_budget` | Short budgets applied in Engine and CLI (§5.1, §15). Remaining controls pending |
| Reasoning-loop guard, restore/preserve thinking, tool-loop guard | yes | as other families | Instantiate | real tests | Pending |
| Assistant prefill/continuation, role lowering | yes | as other families | Build | frontend goldens | Built, encoding goldens passed |
| `--chat-template` override | the override is Jinja; the native encoder needs an equivalent path | override applied | Build | frontend goldens | Built (§16.10) |
| `--claude-code-prompt` | yes | as other families | Instantiate | real test | Shared serving code, no Nano-specific test |
| `--causal-scoring`, `infernix-perplexity` | yes | teacher-forced scoring | Instantiate | `score` | All three weight sets through Engine, short served CLI sample and KL repeat passed (§5.1). Corpus quality pending |
| `infernix-certify` | yes | certify config row | Instantiate | certify plan | Reference and paired prefill/decode arms, Tekken masks and mixed-arm checks in §14.4. Plan built. Eight-window seeded comparison missed mean KL, all four metrics and unscored rows reported there. Full certificate pending |
| Sampling presets | card values | temperature 1, top_p 1, min_p 0.005 | Instantiate | full-support oracle and seeded MTP | Seeded sampled verification on D4 and served (§§12, 15). Exact weights pending |

### 16.8 Adapters and steering

- **Claimed (2026-12-19, Codex)** — Nano text LoRA.
  Bind the checkpoint's mixer and feed-forward projection
  names to PEFT factors. Keep routers and routed expert banks
  outside the adapter. Cover served, exact and Q8 projections,
  including verification with the separate MTP block. Account
  for adapter storage, identity, workspace, graph calls, scoring
  and loading via the model shelf. Check invalid targets, rank
  and dimension mismatches, zero updates and nonzero terms
  against independent arithmetic.

- **Built (2026-12-19, Codex)** — `ae1ff5603`, claim
  `ec20be832`. PEFT projection binding per checkpoint position.
  Track a separate allocation for the factors, using BF16 natively
  and the exact split on lossless and reference arithmetic. Shrink
  once per adapted parent, update the already rounded projection
  before its consumers, including the split Q8 GDP gate. No LoRA
  kernels launched without an adapter. Drafters stay unmodified.
  - `src/models/mistral5/{sources.cmake,load/{trunk,lora}.{h,cpp},
    execution/{lora,ffn,gdp,latent,sparse_mqa}.{h,cpp},
    execution/projection.h,program/{lanes,score}.cpp}`,
    `src/runtime/{contract/option_table.cpp,engine/{model_shelf.{h,cpp},
    mistral5_instance.cpp,model_instance.cpp}}`, `include/infernix/types.h`,
    `apps/{cli/options.cpp,perplexity/main.cpp}`, `src/serve/serve_options.cpp`,
    `tests/{models/mistral5/{test_lora.cpp,tests.cmake},fixtures/option_matrix.golden.txt}`,
    `docs/{lora,cli,serving,maintainer/engine-architecture}.md`.
  - RTX 5090 Windows Release CUDA 13.4 MSVC 14.52.
    `build_native_target.bat infernix infernix-serve infernix-perplexity
    infernix-certify infernix_bench infernix_cli_options_test
    infernix_serve_options_test infernix_option_matrix_test
    infernix_mistral5_lora_test infernix_mistral5_chain_real_test
    infernix_decode_quality_gen infernix_model_shelf_test`
    first failed C2061 on cudaStream_t. Added the explicit
    CUDA header. Same build passed with C4244 warnings.
    All three option tests passed by name, including golden.
  - `infernix_mistral5_lora_test` without arguments passed
    all 20 modules with dyadic synthetic PEFT factors and exact
    expected values for nine columns. Native 7446528 bytes,
    lossless 13809664. Tested ranks 2 through 128 including
    mixed ranks, packed parents, split Z and the four-row head.
    Router, routed expert, wrong pattern position, shape
    substitution and rank 129 all rejected by name.
  - Same test with `--slice`, `INFERNIX_TEST_MISTRAL5_ARTIFACT=m1.infernix`
    (M*E), passed Default, Served, exact lossless and served
    reference scoring. Each compared 3 × 262144 logits.
    Setting B to zero preserved all logits. Nonzero terms changed
    scores, repeated loads reused weights and matched exactly.
    Plan and startup agreed. Changing alpha 8 to 4 with unchanged
    config size and timestamp correctly invalidated file-form
    reuse and changed scores. Trace paths colliding with the
    config or weights were refused.
  - `INFERNIX_TEST_MISTRAL5_FULL=mistral5-nano-full-20261218.infernix
    infernix_mistral5_lora_test --full` matched 28/28 greedy
    IDs with K2 against plain, served INT8, synthetic 3.82 MiB
    adapter, 7401/7101 frames. **Zero of 51 proposals accepted**.
    This verifies correction, not the accepted prefix. Keep the
    case and add a smaller update. `ctest --test-dir build-windows
    -C Release -R ^infernix_model_shelf_interop_test$ --output-on-failure
    --no-tests=error` passed 1/1. No trained adapter, per-site
    speed, tier, long-context indexer or quality verdict. Checked
    links, table widths and `git diff --cached --check`.

- **Built (2026-12-19, Codex)** — `437825b26`, additional
  LoRA verification in `tests/models/mistral5/test_lora.cpp`.
  Same build and machine as `6dee67dd6` and full artifact as
  `ae1ff5603`. Ran `infernix_mistral5_lora_test --mild`.
  Passed 28/28 greedy target tokens vs plain, K2 accepted
  13/26 proposals, 7401/7101 expert frames, 3.82 MiB factors.
  Mutated alpha to 0.03125 and changed the raw prompt to a
  Python merge function. This covers accepted and corrected
  steps, with both inputs changed since the prior 0/51 case.
  No isolated alpha effect or throughput comparison. Same
  design checks as §9.4.

- **Built (2026-12-19, Codex)** — `7a69af1a8`, claim
  `e94865a42`, Op `6dee67dd6`. Static and per-request cuts,
  lane switches in captured calls and a stock prefill probe
  at the user boundary. Separate stock and cut namespaces,
  persistent turn decisions, no provisional prefix sharing.
  Added the native answer opener for scoring and taught the
  fitting tools the absent FFNs and user boundary.
  - Files under `src/models/mistral5` comprise
    `execution/{block,trunk}.{h,cpp}`, `load/trunk.{h,cpp}`,
    `frontend/frontend.{h,cpp}`, `program/{program,transactions}.h`
    and `program/{generation,lanes,prefix,score}.cpp`.
    Also `src/runtime/{contract/option_table,engine/engine,engine/mistral5_instance}.cpp`,
    `src/serve/{score,serve_options}.cpp`, `apps/cli/options.cpp`,
    `include/infernix/types.h`, `docs/{ablate,cli,serving}.md`,
    `tests/{test_score_schema.cpp,fixtures/option_matrix.golden.txt}`,
    `tests/models/mistral5/{tests.cmake,test_ablate_real.cpp}`,
    `tools/ablate/ablatelib/{engine,serve_flags,candidates,run,fit}.py`
    and `tests/test_ablate_fixes.py`.
  - §9.4 build, hardware and design checks. Release
    `infernix_score_schema_test` and `infernix_option_matrix_test`
    passed, including opener plus thinking, raw template and
    wrong type refusals. `infernix_mistral5_ablate_real_test`
    on `INFERNIX_TEST_MISTRAL5_ARTIFACT=m1.infernix` and
    `infernix_mistral5_ablate_real_test --full` on
    `INFERNIX_TEST_MISTRAL5_FULL=mistral5-nano-full-20261218.infernix`
    passed. Served INT8, C2, chunk 64, synthetic direction
    e₂ with attention strength 3 and MLP strength 2, low/high
    thresholds −1e20/+1e20. Each checked 5 × 262144 logits
    against static or stock, mixed requests, raw stock,
    warm and restored cache. Full model used K2. Scores
    0.128479004 and 0.264160156, each replayed 195 then
    reused 194 tokens. Absent FFN mutation rejected. Literal
    closing marker and truncated user turn checked on M1.
  - Windows maintainer Python 3.11.15, CUDA hidden,
    `python.exe -B -m py_compile` on the six Python files above,
    `python.exe -B -m pytest -p no:cacheprovider -q tests/test_ablate_fixes.py -k "nano_fit or score_checks or hidden_states or capture_records" --tb=short`
    passed 4, deselected 5, expected overflow warning on
    the invalid hidden state. `python.exe -B -c` calling
    `missing_ffns(Path(full),40)` found 2/6/11/16/21/26/31/35.
    No Optuna in this environment. No complete fit, trained
    gate, vision gate, end-to-end HTTP or speed claim here.

| Feature | Applicability | Expected behaviour | Work | Check | Result |
|---|---|---|---|---|---|
| `--lora` (PEFT, rank ≤ 128, every route, with drafting) | yes: projection epilogues take LoRA terms from the first version (playbook §5 item 6); not the router or routed experts | as other families | Build hooks | `lora` | Projection oracle, M1 scoring, synthetic K2 accepted and rejected drafts passed. See ae1ff5603 and 437825b26 above |
| `--ablate` | yes: cut-inject on U before the wide write | as other families | Build | `ablate` | Op oracle (§9.4) and static controls on slice and full passed |
| `--dynamic-ablation`, `tools/ablate` fitting, sidecar with gate | yes | as other families | Build port | `dynamic_ablation`; launcher Ablation page | Lane selection, gate probe, cached decisions and scoring passed (7a69af1a8). End-to-end fit and launcher checks pending |
| `--loop-adapter` | none published | refused | N/A (input) | refusal | Refused at startup |

### 16.9 Launcher, docs, comparison

- **Built (2026-12-19, Codex)** — `5bcc10a1c`. Nano PEFT
  checkpoint matching, steering controls and gate guidance in
  `src/launcher/artifact_scan.{cpp,h}`,
  `apps/launcher/web/src/pages/{Ablation.tsx,configure/options.ts}`,
  `tools/ablate/ablatelib/{auto,gate}.py`,
  `tests/{test_launcher.cpp,test_ablate_tools.py}` and
  `docs/{launcher,ablate-fitting}.md`. The weight picker distinguishes
  all three load modes on the same artifact and excludes draft
  weights from the footprint estimates.
  - Windows Python 3.11.15, CUDA hidden.
    `python.exe -B -m py_compile tools/ablate/ablatelib/auto.py tools/ablate/ablatelib/gate.py tests/test_ablate_tools.py`
    passed. `python.exe -B -m pytest -q -p no:cacheprovider tests/test_launcher_option_coverage.py --tb=short`
    initially caught missing default descriptions. Fixed the help.
    All five passed again at handover. Added wrong base, missing
    base, repackaged base and wrong sidecar row count cases in C++.
    Their native run is pending. No new model quality claim.
  - **Pending packaging.** The checked-in compressed launcher asset
    still predates these edits. With locks, run
    `npm.cmd --prefix apps/launcher/web test`,
    `npm.cmd --prefix apps/launcher/web run build`,
    `build_native_target.bat infernix-launcher infernix_launcher_test`,
    `infernix_launcher_test.exe` and, with the dependencies in
    `tools/ablate/requirements.txt`, `python.exe -B -m pytest -q tests/test_ablate_tools.py tests/test_ablate_fixes.py`.
    Check the generated asset, run the loopback and fit checks and
    commit only the resulting owned changes.
  - Handover checks across `5957c4eb7`, `819e56127`,
    `5bcc10a1c` and `ad02f5b4a` used `git diff --check` and
    `git diff --cached --check` by path. Both passed. Python
    3.11 `-B -c` checked local file links, table widths and
    the referenced implementation commits in this handover.
    No new GPU or build window for the handover.

- **Built (2026-12-19, Codex)** — `5957c4eb7` includes a
  disabled next-layer cache warming trial in
  `src/models/mistral5/program/experts.cpp` and
  `src/core/temporary_switches.cpp`. The §9.2 build and
  §11 comparisons used the default zero budget. No active
  budget tested or promoted. For the claimed trial set
  `INFERNIX_TMP_MISTRAL5_L2_MIB` to 0, 8, 24 and 48 in
  fresh processes. Use the §11 command with chunk 4096,
  K1 and K3, replacing the corpus and length with
  `--prompt-ids $ids\CASE.ids -n 127` for conv, struct and
  prose. Repeat promising results in reverse order. Verify
  generated IDs on the same histories. No fault injection.
  Remove the trial switch once decided.

- **Claimed (2026-12-19, Codex)** — Verify the Nano adapter
  controls against the launcher's model scan and bring the
  embedded Ablation page, gate help and fitting guide in line
  with the native user boundary and answer opener.

- **Claimed (2026-12-19, Codex)** — Local Basalt comparison,
  downloads and profiling authorized by the owner. Pin the
  [upstream source](https://github.com/jesdga95/basalt/tree/6e8f36f1d369f005c683841d57bb78e7a9bbfe27)
  and distinguish it from v0.9.0. Use the same consolidated
  checkpoint and token fixtures on the shared RTX 5090. Collect
  unprofiled context, first-token and decode timings separately
  from Nsight Systems attribution. Compare single-lane INT8,
  plain and drafted, with cache and warmup stated. Report
  medians, ranges, actual work and gaps in weight, sampling or
  KV parity. Use the results to choose Infernix experiments.
  No quality or speed promotion from an unmatched engine pair.

- **Built (2026-12-19, Codex)** — `a1b7ff7d6`, claim `786ab2348`.
  Local Windows x64 build of [Basalt main at 07:38 UTC](https://github.com/jesdga95/basalt/tree/6e8f36f1d369f005c683841d57bb78e7a9bbfe27),
  newer than [v0.9.0](https://github.com/jesdga95/basalt/releases/tag/v0.9.0).
  Source, build and text pack live under
  `E:\Infernix\.local\nemochonk\codex-score-1218\basalt-019` outside Git.
  `Invoke-RestMethod` on GitHub's releases/latest, commits/main
  and commits for src/models/mistral5 identified the release,
  revision and changes. Downloaded with
  `curl.exe --fail --silent --show-error --location --proto =https --max-time 90 https://codeload.github.com/jesdga95/basalt/tar.gz/6e8f36f1d369f005c683841d57bb78e7a9bbfe27 -o basalt.tar.gz`,
  `tar.exe -xzf basalt.tar.gz --strip-components 1 -C src`.
  `Get-FileHash -Algorithm SHA256` gave
  `2e2f7375224a0118620e25ca08af701112bec09c84ddc0391dfe398215329a52`.
  - RTX 5090, Windows, MSVC 14.52 and CUDA 13.4 via
    `build-nano.cmd` after `vcvars64.bat`.
    `cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
    -DBASALT_MODELS=mistral5 -DBASALT_PYTHON_ENV=OFF
    -DBUILD_TESTING=OFF -DBASALT_NVTX=ON` and
    `cmake --build build -j --target basalt-bench` passed,
    285 steps. No upstream test-suite claim.
  - First conversion using the command below failed importing
    `regex`. A sandboxed uv cache write failed. Retried
    `uv pip install --python $py --target converter-deps
    --only-binary :all: --no-deps regex==2026.9.10` with a
    writable cache, copied the wheel instead of hardlinking.
    Set `PYTHONPATH` to that folder. `python.exe -B -c`
    importing tokenizer reported 2026.9.10. The converter ran
    with the maintainer Python 3.11.15. Basalt's server
    environment requires 3.12+, and this trial uses the
    native token protocol directly.
  - Pinned [prompt execution](https://github.com/jesdga95/basalt/blob/6e8f36f1d369f005c683841d57bb78e7a9bbfe27/src/models/mistral5/session_prompt.cpp)
    can share staging across three chunks. [Forward](https://github.com/jesdga95/basalt/blob/6e8f36f1d369f005c683841d57bb78e7a9bbfe27/src/models/mistral5/session_forward.cpp)
    submits CPU jobs ahead of the mixer on the main stream
    and prefetches the next matrix during the wait.
    Infernix already overlaps the routed branch but launches
    the router on a separate stream. Both implementations
    already merge sparse candidates in stages.
    [MTP](https://github.com/jesdga95/basalt/blob/6e8f36f1d369f005c683841d57bb78e7a9bbfe27/src/models/mistral5/session_mtp.cpp)
    uses a two-bit head screen and skips off-card CPU experts
    when drafting. [Packing](https://github.com/jesdga95/basalt/blob/6e8f36f1d369f005c683841d57bb78e7a9bbfe27/tools/convert/checkpoint_mistral5.py)
    uses MXFP8 for GDP and the head where served Infernix
    keeps BF16. No equality assumption for either INT8 cache,
    draft probabilities, or generated histories.
  - `tools/bench/mistral5_basalt.py` and
    `tests/test_mistral5_basalt.py`. From the Infernix worktree
    with `$s` set to the study folder, `$py` the maintainer
    interpreter, `$ref` the SHA above, and `$checkpoint` the
    source directory `E:\Infernix-Models\sources\NemoChonk-Nano-95B-A7B-Preview`. The text-only conversion passed
    in 87.0 s, eight sections, 55,873,334,870 bytes.
    ```powershell
    $pack="$s\Nano-MXFP4.basalt"
    & $py -B "$s\src\tools\convert\convert.py" --checkpoint $checkpoint --out $pack --workers 12 --no-vision
    $run=@('-B','-m','tools.bench.mistral5_basalt','--engine',"$s\src\bin\basalt.exe",'--model',$pack,'--fixtures',"$s\src\data\bench\mistral5",'--revision',$ref)
    foreach($k in 0,3,1){ & $py @run --drafts $k --out "$s\baseline-k$k-1" }
    & $nsys profile --sample=none --trace=cuda,nvtx --cuda-graph-trace=node --export=sqlite --output "$s\profile-k3-1" $py @run --drafts 3 --out "$s\profile-k3-1" --case conv --case pp4096 --repetitions 1 --profile
    ```
    All completed. Compiled sm_120 with 13.4 nvcc, engine
    reported driver and runtime 13.5. One slot, 32K context,
    INT8, 23 CPU workers, no file spill. Greedy seed 1.
    One new engine per depth, startup 32.74/29.29/29.62 s.
    7896/7830/7830 frames, with RAM backing. The MTP head
    uses 32768 fixed IDs and 512 contextual slots, a 30 MiB
    two-bit screen. Prompt cache off. Each case had one
    discarded warmup then three runs in order. No prompt
    reuse. 128 outputs on the three short prompts, one
    on long prompts. Min/median/max per case below. First
    token includes the pipe and parsing. Phase rates use
    prompt tokens / prompt time and (outputs − 1) / decode
    time. The latter removes the first token from Basalt's
    usual numerator. Acceptance counts pooled. Variants
    count distinct generated sequences, positions one-based.

  | Drafts | Case | Prompt | First ms | Prompt tok/s | Decode tok/s | Accepted / offered | Variants, first difference |
  |---:|---|---:|---|---|---|---:|---|
  | 0 | conv | 39 | 45.94/49.17/52.30 | 886.36/975.00/1054.05 | 213.73/215.25/217.17 | – | 3, 3 |
  | 0 | struct | 97 | 74.59/77.71/80.23 | 1385.71/1426.47/1469.70 | 216.21/217.76/221.60 | – | 2, 14 |
  | 0 | prose | 22 | 28.49/28.72/33.06 | 916.67/1100.00/1100.00 | 217.61/223.39/225.74 | – | 2, 95 |
  | 0 | pp4096 | 4096 | 1182.24/1187.58/1188.58 | 3602.46/3615.18/3634.43 | - | – | 1, – |
  | 0 | pp16384 | 16384 | 1476.75/1492.73/1496.76 | 11778.58/11787.05/11855.28 | - | – | 1, – |
  | 3 | conv | 39 | 47.61/50.98/54.30 | 847.83/951.22/1026.32 | 263.87/281.41/286.04 | 191 / 503 | 3, 3 |
  | 3 | struct | 97 | 80.17/84.37/101.75 | 1065.93/1293.33/1366.20 | 357.65/362.24/370.80 | 233 / 438 | 2, 104 |
  | 3 | prose | 22 | 30.86/31.27/35.09 | 846.15/1000.00/1000.00 | 327.83/331.77/332.55 | 214 / 430 | 3, 79 |
  | 3 | pp4096 | 4096 | 1237.01/1246.62/1249.00 | 3433.36/3453.63/3465.31 | - | – | 1, – |
  | 3 | pp16384 | 16384 | 1547.78/1558.53/1559.60 | 11229.61/11229.61/11322.74 | - | – | 1, – |
  | 1 | conv | 39 | 46.76/47.11/56.39 | 829.79/1026.32/1026.32 | 255.58/283.29/291.75 | 146 / 231 | 3, 3 |
  | 1 | struct | 97 | 77.70/79.21/92.33 | 1182.93/1405.80/1426.47 | 293.03/303.17/310.13 | 162 / 219 | 1, – |
  | 1 | prose | 22 | 29.29/29.31/32.09 | 956.52/1100.00/1100.00 | 299.74/309.08/310.21 | 161 / 220 | 3, 95 |
  | 1 | pp4096 | 4096 | 1236.65/1239.61/1243.97 | 3450.72/3453.63/3456.54 | - | – | 1, – |
  | 1 | pp16384 | 16384 | 1551.40/1555.65/1560.57 | 11237.31/11260.48/11291.52 | - | – | 1, – |

  - K3 beat K1 on structured and prose medians and trailed
    K1 on conversation. All drafted cases had higher median
    decode than K0. All five K3 first-token medians were worse
    than K0. Eight of nine short cases produced different IDs
    across identical requests. No conclusion on the cause.
    These are workload comparisons, with different generated
    histories, and cannot establish model quality.
  - Windows Nsight Systems 2026.5.2. CPU context switches
    disabled for lack of administrative privileges. Python
    3.11 `-B -c` read the SQLite export, ordered intervals from
    `CUPTI_ACTIVITY_KIND_{KERNEL,MEMCPY,MEMSET}` by start,
    split GPU activity at gaps over 500 ms (driver inserted
    800 ms), measured the second of each pair, and computed
    interval unions. Conversation including prefill 580.20 ms,
    63764 kernels, 60414 in graphs. Kernel union 460.30 ms.
    Summed MX projection kernels 198.73 ms, staged expert
    products 118.48 ms, expert merges 60.24 ms. K3 pp4096
    span 1259.00 ms, 2007 kernels, kernel union 261.42 ms.
    H2D 24984 MiB, union 1124.78 ms of which 905.29 ms
    overlapped no other recorded GPU activity. Summed GEMMs
    136.59 ms and GDP scans 34.14 ms. Sums can overlap.
    No claim that eliminating copies saves that entire time.
  - CPU `python.exe -B -m py_compile tools/bench/mistral5_basalt.py tests/test_mistral5_basalt.py`
    and `python.exe -B -m pytest -q -p no:cacheprovider tests/test_mistral5_basalt.py --tb=short`
    passed before and after correcting the replay command
    and after adding multi-token parsing, 4/4 each time.
    Mutations included short replies, changed prompt lengths,
    cache reuse and a truncated token batch. An initial
    `python.exe -B -c` analysis counted one token per line
    and failed on drafted rounds. Flattened every BT line
    and verified all 4890 IDs in 64 saved replies including
    warmups and profiles. Added the decoded IDs to future
    reports. No need to rerun for the unchanged timers.
    Design links, tables and `git diff --cached --check`
    checked. Infernix comparisons and kernel trials follow.

- **Built (2026-12-19, Codex)** — `5e033bef0` adds first-token
  and generation wall times in benchmark schema 33. Files
  `bench/inference/infernix_bench_support.{h,cpp}`,
  `tests/test_infernix_bench_support.cpp`, `bench/README.md`,
  `tools/bench/run_infernix_bench_matrix.py` and
  `tests/test_bench_matrix.py`. Same Windows 5090 as above.
  `python.exe -B -m pytest -q -p no:cacheprovider tests/test_bench_matrix.py -k schema --tb=short`
  initially failed 1/5 (reader still at 31 versus writer
  32), then 7/7 passed including stale schema rejection.
  Without `-k schema` passed 14/14. Python 3.11
  `-m py_compile` on both Python files passed.
  `build_native_target.bat infernix_bench infernix_bench_support_test infernix_bf16_flash_next_sweep`
  and `infernix_bench_support_test.exe` passed. Included the
  packed-KV work in `87d9de1ba`, inactive on INT8.

  - `infernix_bench.exe --weights $base/nano-screens-2.infernix --weight-set served --max-ctx 32768 --prefill-chunk 4096 --kv-dtype int8 --warmup 1 --seed 1 --stop-at-eos --expert-state off -o json --spec mtp --draft-tokens 3 --lm-head-draft -r 3 --output-file OUT.json`
    plus `--prompt-ids CASE.ids -n 127` for short prompts or
    `--corpus CASE.ids -p N` for prefill. One fresh process per
    case, 6553 expert frames. Python 3.11 `-B -c` checked saved
    JSON prompt lengths, hashes and output budgets against
    Basalt and sorted three samples. Ranges show min/median/max.
    Phase decode counts 127 successors. The wall column divides
    those successors by generation wall time.

    | Input | First token ms | Decode tok/s | Wall tok/s | Prefill tok/s |
    | --- | --- | --- | --- | --- |
    | conv | 45.04/56.28/83.64 | 166.73/176.92/181.88 | 164.13/173.86/178.85 | 471/706/875 |
    | struct | 171.13/224.79/268.12 | 197.85/218.81/223.36 | 194.57/214.85/219.74 | 364/434/571 |
    | prose | 25.18/25.27/25.65 | 174.04/207.21/223.39 | 171.91/204.28/220.83 | 869/906/915 |
    | pp4096 | 2461.18/2498.53/2500.12 | — | — | 1641.53/1642.94/1668.18 |
    | pp16384 | 10285.27/10307.36/10310.38 | — | — | 1589.98/1590.48/1593.78 |

  - Same commands with `-r 1 --profile-measured` under
    `nsys profile --sample=none --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite --output OUT`
    for conv and pp4096 passed. CPU context switches unavailable.
    Python 3.11 `-B -c` SQLite activity interval union and kernel
    groups. Conv spans 837.45 ms, 63222 kernels (59934 graph),
    65/184 drafts accepted in 62 rounds. Skinny BF16 191 ms
    including 137.66 GDP input, expert up/down 188.89, MXFP8
    77.96, head 56.25, projection 49.89, sigmoid 33.31 and
    screening 20.16. CPU wait kernel 139.60, stage 109.58,
    H2D 2750 MiB in 122.87 ms. Combined transfer and wait
    exposed 238.4 ms. pp4096 spans 2576.14 ms, GPU union
    2505.57. 40960 skinny BF16 calls cost 1116.49 ms, 448
    stage calls 1020.58, exposed transfer and wait 751.07,
    MXFP4 tiles 478, attention and merge 206, direct GDP
    recurrence 156. Kernel sums include concurrent work.
  - Infernix trailed Basalt K3 on all three decode and both
    long prefill medians. First token was faster on prose only.
    Different weights, KV scales, expert histories, proposal
    rows, output histories, process reuse and timing boundaries
    prevent attributing that gap to individual code changes.
    No trace mutations or cross-engine quality conclusion.
    Keep these timings as context for within-engine trials.

- **Built (2026-12-19, Codex)** — Served prompt staging in
  `edb9b733b` and BF16 prompt projections `a86a29c66`,
  `d237f6fde` (§9.3). Same Windows RTX 5090 executable,
  build, inputs, timing definitions and command as
  `5e033bef0` above. Baseline preserved beside the rebuilt
  executable. The new one includes the inactive L2 experiment,
  explicit wide-chunk support, and no production GDP or index
  change yet. Stage runs without extra flags. MMA adds
  `--fast-path bf16-prompt-mma` to Stage. For each case run 1
  in control, Stage, MMA order and run 2 reversed. One fresh
  load per process, automatic CPU/link split, one warmup and
  three measured repetitions per process, same 6553 frames,
  workspace 1361.62 MiB. Python 3.11 `-B -c` checked JSON
  schema, counts, SHA256 of input files against saved Basalt
  prompts, greedy mode, seed, depth, chunk, weights, KV and
  signature. Corrected the analysis to read the emitted
  `int8-group64` label and nested workspace capacity.
  Compare medians between processes in each order.

  | Prompt / order | Control TTFT ms / tok/s | Stage ms / tok/s | MMA ms / tok/s | Stage rate gain | MMA rate gain vs control |
  | --- | --- | --- | --- | --- | --- |
  | 4096 forward | 2498.53 / 1642.94 | 2273.41 / 1804.38 | 1475.15 / 2782.99 | 9.83% | 69.39% |
  | 4096 reverse | 2410.78 / 1702.53 | 2240.89 / 1831.35 | 1440.80 / 2849.60 | 7.57% | 67.37% |
  | 16384 forward | 10307.36 / 1590.48 | 9402.23 / 1743.28 | 6337.22 / 2586.91 | 9.61% | 62.65% |
  | 16384 reverse | 10054.47 / 1630.37 | 9342.25 / 1754.58 | 6288.48 / 2607.05 | 7.62% | 59.91% |

  - All four comparisons used 4096-token chunks. Control and
    Stage each routed 11536/46679 records. Hits on 4096
    moved from 6552/6273/6283 to 6412/6425/6425 (first
    repeat lower), on 16384 from 25112/25132/25132 to
    25700/25700/25623. MMA routed 11555/46684 records.
    All four TTFT medians improved, by 7.05–9.01% for
    Stage and 37.46–40.96% for MMA.

  - Also ran MMA on the same short K3 cases once each,
    against the original first run. Conversation, structured,
    prose median first token 33.80/199.23/21.70 ms (−39.93%,
    −11.37%, −14.12%). Decode median 208.68/211.63/221.58
    tok/s (+17.95%, **−3.28%**, +6.93%). Respective ranges
    186.80–210.86, 190.39–216.91, 187.15–236.15. Wall decode
    medians 205.05/207.97/218.88. This does not isolate decode
    speed. Acceptance changed from 65/184, 74/159, 66/183
    to 67/178, 71/168, 68/173 on every repeat.
  - Same MMA command over pp16384 changing only
    `--prefill-chunk`. In descending chunk order, one process
    each. Natural frame counts. No assumption of equal
    arithmetic when the prompt chunk changes.

    | Chunk | Workspace MiB | Frames | TTFT ms min/median/max | Prefill tok/s min/median/max |
    | --- | --- | --- | --- | --- |
    | 16384 | 5080.70 | 5382 | 4567/4595/4620 | 3550/3570/3591 |
    | 8192 | 2601.32 | 6163 | 4988/5000/5004 | 3277/3280/3287 |
    | 4096 | 1361.62 | 6553 | 6298/6333/6337 | 2587/2589/2603 |

  - `nsys profile` and read-only SQLite interval analysis as
    above over MMA with chunk equal to input, one warmup
    and one measured repetition. CPU switches unavailable.
    At 4096, 1489.46 ms span, 1479.27 busy, 7842 kernels.
    Skinny BF16 fell to 2048 calls and 37.95 ms, BF16 TMA
    78.15 ms. Staging 1000.95, exposed transfer/wait
    349.58, MXFP4 tiles 761.57 (higher), direct GDP
    179.04 (higher), attention and merge 213.91 (higher).
    At 16384, 4612.25 ms span, 4533.54 busy, 42650 kernels.
    Staging 1512.27, exposed transfer/wait 75.19, MXFP4
    tiles 1992.69, direct GDP 724.42, attention and merge
    719.20, 8192 score calls and 8192 list merges taking
    766.85 and 39.14 ms. Sums overlap. No fault mutation.
    §9.3 records the IQS miss and the reason for opt-in.
    The widest case remains well behind Basalt on pp16384.
    Matched-frame, longer decode and other depth checks
    remain separate.

- **Built (2026-12-19, Codex)** — `9193d00f7` production
  GDP in §9.2 and `4286a5be7` sparse query batching in §9.5.
  Same §16.9 Windows RTX 5090 K3 command with
  `--fast-path bf16-prompt-mma`, chunk matching prompt,
  one warmup, three measured, no prefix reuse. Compared
  the last measurements above, then two loads of the new
  binary and one of its preserved control. Verification
  fork trial unset, no decode. Python 3.11 JSON checks as
  above. Identical per-repeat frame hits and routing totals,
  workspace capacity and cache size across builds. Results
  give median first-token ms / prefill tok/s per process.

  | Input | Prior | New 1 | New 2 | Rerun prior |
  | --- | --- | --- | --- | --- |
  | 4096 | 1440.80 / 2849.60 | 1436.32 / 2858.75 | 1446.35 / 2840.45 | 1421.00 / 2889.26 |
  | 16384 | 4594.97 / 3569.59 | 3996.09 / 4105.65 | 3979.43 / 4123.55 | 4532.12 / 3618.79 |

  - 4K +0.32% then −1.69% paired rate, no consistent
    improvement. At 16K +15.02% and +13.95%. Only the
    16K case takes the new query grouping. Per-repetition
    rates on the two new runs ranged from 2804.90 to
    2935.86 and 4092.85 to 4129.86.
  - Same `nsys profile` flags on 16K, one measured,
    same CPU switch warning. Python 3.11 `-B -c` SQLite
    interval unions, per-layer sums and intersections
    by kernel name over this trace and the previous two.
    4612.25 → 4010.08 ms span, GPU busy 4533.54 → 3960.14.
    Kernel count 42650 → 26522. Score and merge calls
    8192 → 128 each. Score time 766.85 → 96.08 and merge
    39.14 → 10.23 ms. Direct GDP 724.42 → 329.03 ms.
    Overlap with MXFP4 tiles changed from 456 to 8 ms for
    GDP and 61 to 66 ms for sparse scoring. Tiles rose from
    1992.69 to 2050.30 ms and hidden encoding from 173.06
    to 176.91. Staging 1512.27 → 1430.84, exposed transfer
    and waits 75.19 → 80.16 ms. Attention 690.93 → 669.00,
    merge 28.26 → 29.98. These sums overlap. No inference
    of accuracy from timing. Arithmetic changes, mutations,
    oracle and replay coverage are recorded by Op.

- **Claimed (2026-12-19, Codex)** — Test next-layer L2 prefetch
  in existing CPU wait CTAs. Start with served C1 greedy K1 and
  K3, cold expert state with one warmup, at 0/8/24/48 MiB.
  Compare per-case medians, hits and acceptance on the three
  short prompts. Repeat promising caps in reverse order. No
  promotion without a repeatable decode gain and a same-history
  output check.

- **Built (2026-12-18, Codex)** — `07dc271ef`, claim `99d779b4b`.
  `include/infernix/option_table.h`, `src/runtime/{contract/option_table.cpp,engine/model_instance.cpp}`,
  `src/serve/serve_options.cpp`, `src/launcher/{artifact_scan.cpp,model_defaults.cpp,option_support.*}`,
  `apps/launcher/web/src/{lib/api-types.ts,lib/format.ts,pages/configure/options.ts}`,
  `apps/launcher/assets/index.html.gz`, `tests/{test_launcher.cpp,test_option_matrix.cpp,fixtures/option_matrix.golden.txt}`,
  `docs/launcher.md`. Reads Nano's nested params, counts mixer positions,
  recognizes MXFP4 and offers the three sets with footprint guidance.
  Defaults chosen for plain text: 8,192 tokens, two lanes, automatic
  BF16 pool, drafting and prefix reuse off. No unsupported MTP or
  vision launch even if components are present.
  - Windows CPU, `E:\Infernix\.local\venv311-cuda\Scripts\python.exe -B tests/test_launcher_option_coverage.py`.
    Initially failed for missing `--weights` in the form. All five
    checks passed after adding it and again after updating the rules.
    Shared GPU/build protocol. Commands from the worktree root:
    ```powershell
    npm --prefix apps/launcher/web ci --no-audit --no-fund --prefer-offline
    npm --prefix apps/launcher/web test
    npm --prefix apps/launcher/web run build
    build_native_target.bat infernix-launcher infernix infernix-serve infernix_bench infernix_mistral5_trunk_real_test infernix_mistral5_generation_real_test infernix_ops_lossless_test infernix_mistral5_engine_real_test infernix_launcher_test infernix_option_matrix_test infernix_plan_report_test infernix_serve_options_test infernix_engine_options_test infernix_bench_support_test
    .\build-windows\tests\Release\infernix_launcher_test.exe
    $env:INFERNIX_UPDATE_GOLDEN='1'
    .\build-windows\tests\Release\infernix_option_matrix_test.exe
    $env:INFERNIX_UPDATE_GOLDEN='0'
    .\build-windows\tests\Release\infernix_option_matrix_test.exe
    .\build-windows\tests\Release\infernix_plan_report_test.exe
    .\build-windows\tests\Release\infernix_serve_options_test.exe
    .\build-windows\tests\Release\infernix_engine_options_test.exe
    .\build-windows\tests\Release\infernix_mistral5_engine_real_test.exe
    ```
    Passed. Five web suites and TypeScript and Vite bundle,
    877,054 B gzip. npm warned about deprecated Recharts and Node
    module.register; esbuild and Tailwind install scripts were blocked,
    but packaging worked. The licence script reported 18 packages
    without a standalone licence file; generated notices were identical
    by Git blob hash. Native tests passed. Verified with
    `git diff --numstat -- tests/fixtures/option_matrix.golden.txt`
    and scoped diff: 79 additions (67 Nano rows plus 12 weight
    refusals on other families), zero deletions. All five real scoring
    checks passed again. Worst absolute log probability error 8.63e-7.
  - Scoped and staged whitespace, links, anchors and table widths passed.
    Synthetic scanner config includes an MTP and vision component,
    attempts to restore unsupported options, and a pattern with FFN
    suffixes. No published catalog entry, download or graphical launch test.

| Feature | Applicability | Expected behaviour | Work | Check | Result |
|---|---|---|---|---|---|
| Family classification (geometry/residency), catalog | yes | listed and launchable | Instantiate | launcher tests | Built, launcher tests passed |
| Option rules and defaults, weight-set choice, native context | yes | three weight sets offered with VRAM differences | Instantiate | launcher tests | Launcher tests and option coverage passed, bundle rebuilt (§16.10) |
| "Will it fit?", Ablation page, adapter matching, downloads | yes | as other families | Instantiate | launcher tests | Pending |
| Model guide, CLI/serving rows, README, performance and quality pages, deploy `.bat`, card | yes | disclosure of the load-time conversion | Phase 7 | links, `git diff --check` | Pending |
| Engine comparison tables | yes since 2026-12-18 (§24.1): NInfer-all on a 5090; llama.cpp and Basalt as they land | matched rows only: same prompts, lengths, cache and quantization class, warm and cold apart (§24.2 item 2) | Phase 6, downloads on approval (O19) | `docs/performance` methodology | Pending |
| Certify `Config` row, `CONFORMANCE` and `KV_REPRESENTATIVES` membership, `LOCAL.json` key | yes | as other families | Instantiate | certify plan | Plan and split-window tests passed (§14.4). Four-position CPU replay matched. Full G1 and release checks open |

---

### 16.10 Features built on December 20

- **Built (2026-12-20, Claude)** — the remaining features of §16 and
  the Phase 6 plan. Windows RTX 5090, MSVC Release, CUDA 13.4.92,
  `nano-screens-2.infernix`, served weights, INT8 KV unless stated.
  The GPU tests compare token IDs or logits with the plain route.
  - **Reasoning-loop guard.** `src/models/reasoning_loop` is shared with
    the Qwen models. `stop` and `conclude` act on committed thinking.
    Discarded drafts roll the detector back.
  - **Images.** `src/models/media_cache` is shared with the Qwen models.
    `--media-cache-mib`, `--media-live-mib` and
    `--media-preprocess-threads` now apply. A key is the image's
    content and grid. The frontend test failed twice on its own
    set-up (a live limit below its images, and reading the bytes
    before the worker had let go of them).
  - **Prefix cache.** Host blocks load into spare pages while a request
    is queued (3 blocks in `infernix_mistral5_prefix_cache_real_test`).
    Generated endpoints and the tool-call hold run only under
    `--fast-path free-cache-resume`, since decode rows and prompt rows
    round differently. That path has no quality gate yet and is off.
    `--cache-next-turn-ms` resolves to 0. At 150 a 1,124-token next
    turn found 1,116 tokens cached and took 28 ms to its first token.
  - **Copies.** `--ngram-draft-tokens 1-7` copies from the request's own
    history in rounds of one request. `runtime/speculative/copy_policy.h`
    picks the length from measured acceptance and round time. The test
    accepted 112 of 112 drafts beside MTP and 121 of 121 alone. With
    `--spec auto` greedy and sampled tokens equalled plain decoding's
    (`infernix_mistral5_chain_real_test --indexed`).
  - **Trees.** `--ngram-tree-nodes` and `--draft-tree-nodes`, 4-32
    columns, at most three paths. Each path is a row of the same lane
    over its recurrent state, with its own copy of the pages it writes.
    The winner's state record moves to the first row and the round
    commits as a chain. Sparse MQA needs no tree form this way.
    On one and two lanes every token equalled plain
    decoding's with trees forced: 24 MTP rounds, 4 won by a side path,
    and 17 copy rounds, 4 won by a side path. An MTP tree waits for a
    timed ordinary round, as its choice needs that round's cost. No MTP
    tree runs with min-p or `sampled-mtp-drafts`.
  - **Rows.** Each row of a round has its own draft depth, and grammar
    rows draft. Their masks follow the proposals.
  - **Prefill groups.** Short last prompt calls of waiting requests run
    as one, up to 128 columns, outside dynamic ablation, lossless and A4
    experts. Every logit of the first three tokens equals the solo
    prompt's, with 4 and 6 prompts in a call. Four 30-token prompts
    waited 103 ms for a first token on average against 84 ms one after
    another, with total time unchanged (-2 and +2.5 %). Opt-in therefore,
    as `--fast-path prefill-groups`.
  - **Elastic memory.** `runtime/expert_offload/elastic_frames` and
    `elastic_kv` hold the control the offloaded Qwen3.5 had, and both
    models use them. Flash-Next keeps its own copy. Nano's frames keep
    512 MiB free with a display, 1 GiB before. Under an outside
    allocation the cache went from 7,296 to 6,706 frames and back to
    7,308 with the same tokens, and the KV grew from 64 to 128 of 512
    pages. With several lanes one full context stays backed and the rest
    comes from the frames. The capacity promised at startup is unchanged.
    **Not run:** the offloaded Qwen3.5's real test. Its artifact is on
    no local drive. Inkling 2's prefix-cache and withdrawal tests passed
    with the shared paged cache, as did the Qwen media-cache and
    reasoning-loop tests.
  - **MXFP8 misses on the CPU.** `mxfp8_round` gives the E4M3 codes of
    `ops::mxfp8_activation`, checked against a search of every code over
    96,000 values. The sums after it are the exact A16 route's. The
    GPU's tensor cores round theirs, so a token can depend on where an
    expert is. `--a8-activations` refuses `--reproducible` already.
    On a four-block slice CPU-served logits were 0.00001
    from the GPU's (mean relative L2), and the 16-bit logits 0.00679.
    Against GPU misses decode gained 0.5-1.1 %. A repeated 512-token
    prompt took 11 % longer to its first token, since a CPU-served miss
    leaves no expert in a frame.
  - **`--chat-template FILE`** renders a local Jinja template in place of
    the native encoder, with the Hugging Face context.
  - **Server.** One server passed `tools/smoke/serve_contract.py`, three
    decisions answered in 0.14 s beside two generations, tool calls over
    the three APIs and streamed, restored thinking (32 to 47 prompt
    tokens), the tool-loop guard at its third repeat and a clean stop.
    It ran MTP, copies, trees, a decision lane and INT8 KV together.
  - **Tools.** `tests/test_ablate_tools.py`, `test_ablate_fixes.py`,
    `test_launcher_option_coverage.py` and
    `tests/convert/test_mistral5_convert.py` (its `--refresh` of a
    changed component included) gave 70 passed and 1 skipped. Web tests
    passed and the launcher bundle is rebuilt.
  - **Timings.** `infernix_bench`, greedy unless stated, 384 tokens or
    the model's end, 8K context, two or three processes an arm in
    alternating order, two or three repetitions each. Ranges are
    process medians against `--spec mtp --draft-tokens 1`.
    | Copies of 7 drafts | Decode | Total time |
    |---|---|---|
    | rename in a file, reprinted | +50.5 to +55.3 % | -22.0 to -23.0 % |
    | comments added, reprinted, temperature 0.7 | +73.2 to +87.7 % | -28.4 to -31.7 % |
    | new C++ class | +2.4 to +2.7 % | -1.3 to -1.6 % |
    | list to JSON | -1.4 to -0.1 % | +0.9 to +1.8 % |
    | summary of a guide | -1.7 to +1.1 % | -0.3 to +1.5 % |
    | explanation with thinking | -0.3 to +0.1 % | +0.2 to +0.5 % |
    | essay | -1.1 to -0.7 % | +1.0 to +1.8 % |

    The worst single repetition took 2.4 % longer. Copies hold 23 fewer
    frames (7,264 against 7,287), so a short prompt sent again finds
    fewer of its experts: the essay's 18 tokens took 28 ms to the first
    token against 21 (worst 56 % longer), the class's 36 tokens 11 %
    longer (worst 36 %). Prompts over 1,000 tokens: -0.7 to +1.4 %.
    The total times above include it. `--spec auto` now
    adds copies on its measured profile (one lane, INT8 KV, bundled Q2
    drafter) unless `--ngram-draft-tokens` is given. Copy trees of 16
    columns gave no more than copies alone (decode -2.7 to +0.1 %) and
    cost 51 frames. MTP trees of 8 columns with 3 drafts gave +13 to
    +14 % on the rename and -22 % on the essay. Both stay opt-in.
  - **Results before the wait.** A round's token IDs, counts and faults
    go to one pinned buffer queued before its only wait. Same work,
    decode +0.9 to +1.8 % plain and +0.2 to +1.3 % with MTP, 15 of 18
    paired repetitions faster.
  - **One launch for a round's inputs.** `upload_pinned_group` sends up
    to four small uploads as one kernel. Over 18 + 384 tokens decode
    time fell by 0.1 to 1.1 % with one MTP draft (9 of 9 paired
    repetitions faster) and moved by -0.7 to +0.1 % plain (7 of 9). The
    plain runs' first token came up to 2.9 % later, under 1 ms.
  - **Rejected: one-shard sparse graphs.** An 8,192-key bound for one
    lane's plain and verification graphs, at a 32K context. With prompts
    of 3,000 and 6,000 tokens total time moved by -1.2 to +1.5 %, and
    the unchanged 14,000-token control by -0.6 to +0.7 %. The invisible
    shards already end early. Removed.
  - **Several requests with MTP (`mtp-rows`), not built.** One draft
    against plain, served, INT8 KV, 512 + 256 tokens a request. Mean
    request time -3.2 % at two requests, -3.6 % at four and +7.8 % at
    eight. First tokens came 8 to 11 % later, and the last of four
    requests finished 2 to 3 % later. §16.11 supersedes this: up to
    four lanes now draft automatically.
  - **Not tried: GDP row slabs.** Wide prompt scratch is now borrowed
    from the expert cache for the prompt alone, so the 108 MiB they
    would shrink costs no frames between prompts.
  - **1M context.** `--max-context 1048576` starts and replies. It holds
    5,278 frames against 7,287, so decode was about 6 % slower and a
    repeated 18-token prompt took 127 ms against 21. No long prompt was
    run at that size.
  - **Open.** An end-to-end ablation fit, a prompt near 1M tokens, and the
    quality gate of `free-cache-resume`.

### 16.11 Drafting and DFlash2, December 20

- **Built (2026-12-20, Claude)** — TensorFold's DFlash2 drafter, a length
  for every round, and drafting on up to four lanes. Windows RTX 5090,
  CUDA 13.4.92, MSVC Release, `nano-dflash2-1.infernix`, served weights,
  INT8 KV. One request, 384 tokens or the model's end, 8K context, five
  prompts (new code, list to JSON, explanation with thinking, summary,
  code sampled at 0.7) unless stated. "All prompts" is the harmonic mean
  of decode tok/s at equal tokens. Drafts are kept only when they equal the
  target's own draw, so no length or drafter changes a token.
  - **DFlash2.** `--spec dflash2`, bundled as the `dflash2` component at the
    owner's request of December 20. That settles O10's packaging for
    this model. [The drafter](dflash.md#mistral-5-nano) shares its code with
    the other families (`src/models/dflash2`). Two published drafters were
    compared, and TensorFold's was the better: 2.269 against 1.569 tokens a
    round greedy, 2.155 against 1.534 at temperature 1. Its first draft was
    accepted 68.0 % of the time against its card's 68.2 %, the fifth 24.1 %
    against 27.6 %, on other prompts than the card's. A line-by-line
    comparison with TensorFold's code found no mistake.
  - **A length for every round** (`runtime/speculative/draft_depth.h`,
    `--draft-tokens auto`). The round reads each draft's confidence and
    verifies the prefix with the most expected tokens per fitted
    millisecond. MTP makes two drafts, and a third only if those make it
    look worthwhile. DFlash2 makes up to seven at once. With copies on and
    two more prompts (an edit, an essay), chains that could go on to 3, 5
    and 7 drafts gave 369.9, 366.3 and 368.5 tok/s. The longer two also cost
    22 and 42 expert frames and were removed. Always making three gave 364.2,
    with the explanation 4.0 % and the essay 3.3 % slower.
  - **Results.** All prompts: plain 200.9 tok/s, MTP 344.9 (three drafts made at once, +71.7 %, the
    worst prompt +27 %), DFlash2 277.9 (+38 %). DFlash2 won only on JSON,
    559 against 484. A block costs 1.1 ms before any draft is verified, and
    MTP accepts more elsewhere. `--spec auto` therefore uses MTP. The
    new default against the old one (one draft a round, both with copies):
    seven prompts 369.9 against 335.9 tok/s (+10.1 %). By prompt: JSON +45 %,
    new code +20 %, summary +8 %, sampled code +7 %, explanation and edit
    +2 %, essay -1.3 %. A second run of five prompts gave +11.0 %, the essay
    -2.7 %. Total time changed by -27.6 % (JSON) to +1.7 % (essay), first
    tokens stayed level, and the cache has 40 fewer of 7,265 frames.
  - **The policy's limit.** Replayed on 1,715 recorded rounds, two stages up to
    three drafts gave 333 tok/s, the best of 24 stagings 334, and three
    drafts made at once 327.
    Always verifying three gave 315, one 283. Knowing the acceptances in
    advance would give 406, so better confidences could gain more and other
    stagings cannot.
  - **Several requests.** 512 + 256 tokens a request, mean request time
    against plain with one draft a round: -4.8 % at two requests and -1.9 %
    at four (6 of 8 requests faster, the worst 6.5 % slower). First tokens
    came 11 to 12 % later. At eight the rounds run plain, and time still
    rose 12.8 %, because the drafter takes 502 of 7,669 expert frames.
    `--spec auto` therefore drafts with up to four lanes.
  - **Smaller gains.** Latents combined with three loads a thread, and a
    resident row of key counts in place of a memset a layer: 2.2 % together
    (5 of 5 prompts). CPU workers that spin longer between layers: 2.3 %
    (5 of 5). The fault words travel with the round's inputs.
    GDP's prompt projection writes its two outputs itself instead of a
    576 MiB parent: first tokens 1.4 % sooner at 16K (8 of 8 runs) and
    0 to 0.9 % at 4K.
  - **Tried and removed.** The proposal-screen width trial of 2026-12-19: 65,536
    rows gave 328.8 tok/s against 334.3. Splitting misses between CPU and
    link by measured cost, as Flash-Next does: 332.4, plain -0.4 %. A
    DFlash2 block of 8 positions: 277.5 against 277.9, and 17 to 32
    candidates added no tokens.
  - **Estimated, not built.** Salvaging expert records that a prompt's loan
    evicts helps only the first two banks' demand. About 50 of their 1,024
    records would qualify, 6 ms of a 1,542 ms 16K prompt (0.4 %).
  - **Cost of copies.** Beside automatic lengths they take 14 frames (7,239 to
    7,225), since both use the same verification graphs up to four tokens.
  - **Checks.** On the branch merged with main `8b92fb285`: the MTP chain (indexed
    head, rows), DFlash2 chain, prefix cache, preemption and VRAM pressure
    real tests, the latent, projection, screened-head and DSpine2 linear Op
    tests, Flash-Next's DFlash2 `resume_cold`, 651 converter tests. After
    the last change to the stages, the indexed MTP chain and the policy test
    passed again. 138 early PDL loads were reviewed and recorded.
  - **Open.** DFlash2's context update as a graph, its acceptance past 16K of
    context, and the offloaded Qwen3.5's real test, whose artifact is on no
    local drive. The Linux kernel lists lack Nano's kernels.
- **Studied (2026-12-20, Claude)** — whether DFlash2 can pass MTP on this
  model. It cannot with the published drafters. The owner decided that
  the published artifact carries DFlash2 only if it is faster than MTP, so
  it stays out. [The figures](dflash.md#mistral-5-nano) are in the guide.
  - **The port is sound.** The reference drafter in BF16 hits the same
    positions on the same prompts as the engine.
  - **Bounds.** Perfect knowledge of every round's best length gives
    358 tok/s, and 411 with a free block, against 344.9 for MTP and 277.9
    measured. Trees add 0.7 % at our costs.
  - **TensorFold's speedup** comes from cheap extra columns on a machine
    that holds every expert in memory, and from a slower MTP. Its acceptance
    is like ours. With its column costs in proportion DFlash2 would still
    reach only 335.5 tok/s here.
  - **Other drafters.** Of 3,516 repositories searched on Hugging Face only
    TensorFold's and DominicVonk's hold a trained DFlash2 for Nano. The
    others found are 4-bit copies of the first.
  - **A retrained MTP** (`abliter8-ai`, published as 74.75 % against
    69.76 % accepted on its own quantized target) gave 1,852 rounds against
    1,848 over five prompts here. Not adopted.
- **Built (2026-12-20, Claude)** — sampled requests draft with the noise of
  the target's draws at half their temperature, with both drafters
  (`speculative_couple_sparse_drafts`). Windows RTX 5090, served weights, INT8
  KV, 8K context, `--spec auto`, temperature 1, min_p 0.005, one request, 384
  tokens or the model's end.
  - **MTP.** Three prompts and eight seeds each, A B B A against the build
    before it: decode time -0.9 %. Five of six pairs were faster (+0.2 to
    +1.9 %), one slower (-0.5 %). All 24 replies are identical.
  - **Greedy cost.** One prompt, four pairs over two runs: 0.2 to 0.7 % slower
    each time, cause not found. Captured stages with one candidate for
    greedy requests did not recover it and cost five expert frames, so they
    were removed.
  - **DFlash2.** Half against full temperature, two prompts: 924 rounds
    against 964 (-4.1 %).
  - **Checks.** The Op against an FP64 oracle and plain sampling, the MTP chain
    (indexed head) and DFlash2 chain real tests.

## 17. Milestones and schedule

These are working days on a shared GPU, calibrated on Inkling 2 (a new family) and the 35B, not on the playbook §9.5
figure, which is unvalidated for new mathematics. Independent workstreams run in parallel worktrees; GPU windows go
through the GPU lock and are batched.

**Confidence: low.** The total is the feasibility note's, made before this design added the third weight set, the
`fp8-blocked` KV candidate, the expanded parity rows and the D2 options. Both unknowns that could move it by days are
now settled: the reference spike passed (R1, no R2), and the coupling review chose option (c), which adds ~3-5 days
(Phase 5 below). SQ3 also added the `fp8-blocked` KV storage to scope.

| Phase | Deliverable | Estimate |
|---|---|---|
| 0 | This design and the owner decisions (**done 2026-12-17**); the reference installed and the spike passed (**done 2026-12-17**, §14.4); the D2 coupling review (**done 2026-12-17**, option (c)); the checkpoint download (**done 2026-12-17**) | **done** |
| 1-2 | Floors and nearest-kernel benches at these shapes (§10); probe matrix (§9.0); register | 1 day |
| 3 | Census final, literal grep list, plan inputs (§4.3) | 0.5 day (beside 1-2) |
| 4 | Ops at target in workstreams. **WS1** GDP (§9.1-9.3). **WS2** indexer + sparse MQA (§9.5-9.6). **WS3** MXFP4 experts (§9.8). **WS4** dense, router, latent, ReLU², head, load codec (§9.7, §9.9, §6.3). **WS5** wide residual (§9.4). **WS6** frontend (§15). **WS7** vision (§9.10). **WS8** converter, reference tooling. WS3 is the critical path | 4-6 days |
| 5 | The `mistral5` Program (D2 option (c): Inkling 2's structure plus the shared residency engine) and integration through the public Engine: first scored tokens against R1 (milestone M1), then routes, plan, state and recovery, first whole-model profiles | 5-8 days |
| 6 | Parity rows (§16), speculation shapes, fast-path qualification, whole-model gate (playbook §7.3), and the **pre-upload MTP format trial** (§9.12: about ten `--rebuild-component mtp=` conversions and ~3 GPU hours in one window) | 3.5-4.5 days |
| 7 | Quality runs, docs, card, deploy `.bat`, publication on approval. The uploaded artifact carries the trial's MTP forms; it is not produced before the trial ends | 1-2 days |
| **Total** | release-ready with full parity | **~15-23 working days (low confidence)**, then a speed tail as on every family |

**The 2026-12-18 reviews (§24.3, §25.3)** add work the estimates above do not hold: the span/tile prefill with its
latency rule (~1.5-2.5 days, Phases 4-5), the state-plane commit and capacity-ledger tests (~1-1.5 days, Phase 5),
K/V-only MTP history (~0.5 day), the route-attested chain bench (~0.5-1 day), the shard top-K candidate (~1 day) and the
precision and KV ablations (GPU windows, ~0.5-1 day). Unmeasured estimate: **+5-7.5 days, ~20-30 working days in
all**. Comparator reproduction (O19) is extra and waits on approval.

**M1 (first correct scored tokens, estimated day 6–9).** Use the full-vocabulary, text-only `M*E` fixture
and comparison protocol in §14.4. Through the public Engine, run plain decode and teacher-forced scoring
with `--reference --weights served --reference-experts bf16 --kv-dtype bf16 --spec off` (R1-SB).
Record the actual resolved routes. Omitting the expert override selects MXFP8 and invalidates the pairing.
Then check R1-EB with `--lossless`. Full-depth, MTP, vision and long-context checks remain separate.

---

## 18. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| R1 cannot be installed in WSL, or its leaf patches do not suffice on SM120 | **Retired 2026-12-17**: installed, two patches sufficed, both blocks ran (§14.4) | – |
| Full-depth R1 does not fit 32 GB | full-model and MTP reference logits | the fork's `cpu_offload_gb` [U]; growing prefixes; per-block oracles (§14.4) |
| The model is the MXFP8 forward, not the stored BF16 (SQ1) | the `exact` set and `--lossless` would not be "the model" | both references reported; O7 chooses the headline; `served` exists for this case |
| FP8 KV is a model property (SQ3) | a ninth storage and a different `--reference` KV | `fp8-blocked` storage on the `fp8` loader (§13); O14 |
| MXFP4 `scale_vec::2X` form rejected by ptxas on sm_120a | no W4A4 opt-in | A8 (`mxf8f6f4`) and A16 routes do not depend on it; the probe runs first |
| Preview re-publication (weights, config, names) | rework | names fixed late enough; `--refresh`; converter keyed on `params.json` checks |
| D2 option (c) costs more than estimated | schedule | decided in Phase 0 (§5.1); the Program follows Inkling 2's structure, so its cost is bounded by that Program's 9K lines plus the 625-line offload integration |
| GPU windows behind Qwen4 work (standing priority, 2026-12-04) | elapsed time | batch windows; CPU work and builds proceed meanwhile |
| Link-bound speed (PCIe x8, fixed) | B1-B3 bounded by misses | shortcut overlap (D10), CPU assist, calibrated order, KV/frames balance |
| Indexer cost at 1M | long-context prefill and decode | tensor-core screen at any width; fused histogram; measured in B4 |
| The 8-bit GDP projections cost quality (they were BF16 in training) | KLD | their own KLD row (§14.4); `served` as the fallback default; `--weights exact` |
| Unlike-for-like comparison | NInfer-all's published 5090 rows (§24.1) use other arithmetic, cache and output lengths; a pooled or mismatched comparison would mislead either way | matched rows only (§24.2 item 2); the floors stay the targets |

---

## 19. Owner decisions

On 2026-12-17 the owner adopted every recommendation in O1-O16 ("adopt your recommendations for all those owner
decisions"), and had already decided O10 that day. O17-O19 are open (2026-12-18). A decision that names measurements is adopted as a rule; the
measurement then picks the value.

| # | Decision | Adopted (2026-12-17) | Still open |
|---|---|---|---|
| O1 | Stored names | Architecture `MistralLarge5ForCausalLM`, model type `mistral_large5`, vision `pixtral`, drafter `MistralLarge5MTP`, internal family `mistral5`, artifact `Mistral-5-Nano-NemoChonk-95B-A7B-Preview-Infernix` (the reference's own names) | – |
| O2 | Program (§5.1) | (a): share the `qwen4` Program by explicit instantiation, if the coupling review shows a small seam and Flash-Next's and the 35B's real-test outputs stay identical; otherwise (c): a new Program on the shared offload component. Never (b), a duplicate. **The review (2026-12-17) found no seam, so (c)** | – |
| O2b | Artifact form | One artifact. The weight set is chosen at load: `--weights default\|served\|exact`, with `default` = 8 bits at load, disclosed at Info level (§6) | – |
| O3 | Formats of the `default` set | MXFP8 with the checkpoint's own scales where it has them; Q8 for the GDP and latent projections and the head; small tensors BF16. If D4(b)'s own KLD row fails, `served` becomes the default | the probe and D4(b)'s KLD row |
| O4 | What "dense layers at 8 bits" means | 8-bit weights with 16-bit activations for decode and verify; 8-bit arithmetic (W8A8, the checkpoint's MXFP8) only where measured appreciably faster, prompts included | the probe's speed and KLD (§9.0) |
| O5 | Default KV storage | Decided on the KV quality table and the capacity curve; INT8 provisional (§13) | measurement |
| O6 | Downloads and installs | The fork's WSL install: done 2026-12-17 (8.4 GB environment). The 63.3 GB checkpoint was downloaded to `E:\Infernix-Models\sources\NemoChonk-Nano-95B-A7B-Preview` on 2026-12-17 after the spike passed (revision `9cd610c3`) | – |
| O7 | Quality headline | `--lossless` (stored BF16 computed exactly) first, with `--reference --weights served` (Mistral's serving numerics) beside it in every table. R1 checks the BF16-expert variants. The Blackwell expert step requires an independent oracle (§14.4) | – |
| O8 | GPU priority | This work batches its GPU windows and gives way to the Qwen4 work and to peers' timed runs (the standing rule of 2026-12-04) | – |
| O9 | Preview re-publication | The artifact is refreshed in place (`--refresh`), and the refresh is disclosed | – |
| O10 | DFlash2 drafter | None exists (searched 2026-12-17). MTP only for now; a drafter released later loads separately through `--draft-model`. Training one is out of scope | – |
| O11 | Embedding in Q8 (−0.8 GB RAM) | Stays BF16 unless the measured KLD is negligible | measurement |
| O12 | Vision tower precision | BF16, bit-exact, offloaded to pinned RAM | – |
| O13 | AGENTS.md's loader line | Amended to allow exact, recipe-declared load-time forms. The edit lands with the implementation, together with `tensor-formats.md` §8.3 and `engine-architecture.md` §1.1 | – |
| O14 | Mistral's FP8 KV row | If SQ3 makes FP8 KV a model property, the `fp8-blocked` storage (the reference's exact row) is built and becomes `--reference`'s KV. On two blocks, FP8 against BF16 KV already moved 1 % of top-1 tokens (§14.4). SQ3 was settled yes from the published sources in the final review, so `fp8-blocked` is built | – |
| O15 | Hosted-API cross-check | Used if Mistral's API serves this model with logprobs, with public prompts only | whether the API offers logprobs |
| O16 | MTP drafter formats | Owner 2026-12-17: Q8 dense layers and Q2 experts to start, with trials of the formats on acceptance and drafting speed before the artifact is finalised for the Hugging Face upload (§9.12) | the trial's result |
| O17 | GGUF comparator gate (§24.2 item 4) | **Open (2026-12-18).** Recommendation: convert one pinned trunk with llama.cpp's own converter from the downloaded checkpoint (not a community GGUF) and check tensor and scale mapping, the handling of BF16 weight scales, tokenizer bytes, GDP ordering and known-token full logits before any use as a quality comparator; the draft GGUF and vision are validated separately; no product import and no change to the native artifact. Needs a llama.cpp checkout and build in `Y:\Engine-Comparisons` | owner |
| O18 | Static no-mirror expert residency (§24.2 item 6) | **Open (2026-12-18).** Recommendation: not now. Only if the memory plan (§7) blocks a target, as an explicit non-evictable subset with the artifact as reload authority, measured against the same static map with host mirrors and against adaptive placement | owner |
| O19 | Reproducing comparator rows (§24.2 item 2) | **Open (2026-12-18).** Recommendation: in Phase 6, download NInfer-all and its Nano artifact to `Y:\Engine-Comparisons` (over 1 GB, so it needs approval) and reproduce matched greedy 128/256-token rows at draft depths 0-3, warm and cold apart | owner |

---

## 20. Advisor review

The advisor reviewed the full draft on 2026-12-17 (R8). Findings and their disposition:

| # | Finding | Disposition |
|---|---|---|
| A1 | SQ3 ("the model's KV is BF16") contradicted the evidence: `params.json` says `fp8_kv_cache: true` for the trunk and `false` for MTP, and the docstring ties FP8 KV to training; "never read" is no proof, and SQ2 reads the same kind of flag the other way. The reference's FP8 row also differs from Infernix's `fp8` storage | SQ3 reopened; the reference row is described in §13; `fp8-blocked` storage added as a conditional parity row; O14 |
| A2 | `--weights exact` may not be the model if training used MXFP8 weights; check the scaled weights for a pile-up at ±448·scale; define three weight sets; make O7 conditional on SQ1; say which set R1 runs; give D4(b) its own KLD row | Checked: no pile-up (0.33-0.72 % of blocks at exactly 448, as BF16 spacing predicts; every block's max in (224, 448]), so the scales are amax-derived and cannot settle SQ1 (§3.3). Three weight sets added (D3, §6.1). Two references in §14.4, O7 rewritten. R1 runs `served`. D4(b) has its own KLD row and `served` is its fallback |
| A3 | Binding 8-bit codes under `--lossless` would change the lossless contract (output depends on request and artifact only); every existing load-time transform is off under `--lossless` | `--lossless` binds stored weights and refuses other weight sets; the codes are `--reference` steps; codec changes may alter default bits but never lossless bits (§6.3, §14.3) |
| A4 | The owner's "run dense layers at 8 bits" may mean W8A8, not just 8-bit weights; L24 was measured on models not trained at A8 | Both readings put to the owner (D5, O4), decode included; the probe measures both |
| A5 | A function-level reference driver shares my reading of block order and ports; drive the fork's layer classes, patch only SM120-refusing leaf kernels, spike it before the download; mark D12 [U] | D12 and §14.4 rewritten this way. The spike ran on 2026-12-17 after the owner approved the install. It went further than proposed: the fork's own engine runs cut-down checkpoints, so no glue of mine sits in the reference (§14.4) |
| A6 | D2 is not binary: the 122B runs its own Program on the shared offload component; D10 reorders Program calls; move the coupling review to the start | Option (c) added with its line count (§5.1); the D10 reorder named; the review moved into Phase 0 (§17) |
| A7 | The converter must enforce the row-spread bound the int64 accumulator relies on | Added (§6.2) |
| A8 | §6.2 lacked the `AllowA8` Uses from the `quantization` block | Added (§6.1) |
| A9 | §13 left out the MTP block's KV and index keys | Capacity table and B5 corrected (+1.1 KiB a token) |
| A10 | Number slips: +3.3 vs ~3.9 GB, 2.16B vs 2.10B, "~10 % dead rows" | Corrected (2.10B in the unscaled matrices plus the 0.06B small BF16 tensors; dead rows per layer) |
| A11 | SQ5's rounding points are a definition, not a KLD question | SQ5 settled by definition; KLD only qualifies the fused fast path |
| A12 | The parity table dropped columns and lumped rows | §16 rebuilt with expected behaviour and result columns, rows split, each refusal listed |
| A13 | The schedule total was unchanged although scope grew | Labelled low confidence, +1 day, re-quoted after the review and the spike (§17) |
| A14 | An unescaped pipe broke a §4.1 table row | Fixed |
| A15 | AGENTS.md's loader line also changes | O13 |
| A16 | The doc sat in the shared checkout | Moved to its own worktree (`docs/mistral5-nano-design`) |

A second review of the revised draft found no decision to change and these fixes, all applied:

| # | Finding | Disposition |
|---|---|---|
| B1 | What R1 validates was stated three ways (D12, §14.4, M1); "the fork's quantisers switched off" was unverified; R1 cannot check the FP8 KV row it patches out | R1 validates `--reference --weights served`; the `--lossless` check is [U] and a spike question; a covers / does-not-cover list in §14.4; M1 reworded; the asymmetry is noted beside O7. **Superseded by the spike and the review (§23, item 3):** the fork's FP8 KV row ran unpatched, `exact` weights load without the quantisers, and the coverage list became a per-row matrix in which the `--lossless` pairing (R1-EB) is a row still to run |
| B2 | The documentation map row still said `--exact-weights` | Renamed |
| B3 | The whitespace and link checks never saw the untracked doc | Run on the file itself (below) |
| B4 | The `fp8` KV description needed a source | Read from `paged-kv-cache.md` (FP8-E4M3FN-row256: one FP16 scale per 256 values, 516 B) and `qsa_prepare.cu:265-267` (QSA rotates quantized keys by H256); the formats differ, so O14 stands |
| B5 | §6.3's cost and peak omitted the head; a wrong script path; §6.5's "done" pointed at scratch files; `served` gaps in L4, §9.3, §9.9 and the battery; R4 lacked D5/O4 | All corrected (+3.9 GB read, +0.14 s upload, peak 8.39 + 4.48 GB; inputs copied into `.local/nemochonk/`) |

---

## 21. Rejected alternatives

| Alternative | Why rejected | Criterion to reopen |
|---|---|---|
| Two artifacts (Dense8 + bit-exact) | Twice the conversion, certification, publication and card work. 16-bit means a second 63 GB download. Saves only ~4 GB of disk against D3. Steady-state VRAM and RAM are identical | D3's rejection criterion (§6.3) |
| NVFP4 transcode of the MXFP4 experts | Not exact: whole rows at ~2^-60 fall outside NVFP4's range (§3.3) | – |
| Fully resident experts at ~1.9 bits | Large quality loss; an output-changing quantization the owner has not asked for | owner request |
| A duplicate Program for `mistral5` (D2 option (b)) | ~15-20K duplicated lines; option (c) costs less and duplicates nothing | – |
| 8-bit weights under `--lossless` | Would make lossless output depend on a codec, against the contract (A3) | – |
| Joining the `qwen4` family | Different mathematics, config and frontend | – |
| A reference rewritten from my reading only | Not independent | – |
| A rented GPU for the reference | R7 | – |
| FP32 residual streams | The reference keeps BF16 for Nano | – |
| E4M3 for the BF16-only tensors | Q8 G32 is finer and its kernels are complete | probe numbers |
| Q8 for the checkpoint-scaled tensors | Not the reference's bytes for the trained weights | probe numbers (KLD and speed) |
| BF16 indexer by default | The reference's indexer is FP8 (SQ2) | SQ2 evidence |
| The GDP closed-form tree record | 3× deeper; lost to the walk at 15-wide trees on GDN | – |

---

## 22. Sources

- Checkpoint: `https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview` (card, `params.json`,
  `consolidated.safetensors.index.json`, shard headers, `tekken.json`, `LICENSE.md`), read 2026-12-17.
- Reference: `https://github.com/mistral/Mistral5-NemoChonk-Preview` @ main (2026-12-17):
  - `vllm/models/mistral/mistral_large5/nvidia/` (model, gdp, indexer, sparse_mqa, moe, mtp, wide_residual,
    fp8_scales, mxfp4_routed_experts);
  - `vllm/transformers_utils/configs/mistral.py`;
  - `vllm/models/mistral/common/layer_pattern.py`;
  - `vllm/model_executor/models/pixtral.py`;
  - `vllm/parser/mistral.py`;
  - `tests/models/mistral/test_mistral_large5.py`;
  - sibling `vllm/models/nemotron_shortcut/`.
- Infernix:
  - [playbook](model-bring-up-playbook.md), [engine architecture](engine-architecture.md),
    [op development](op-development.md), [tensor formats](tensor-formats.md), [lossless route](lossless-route.md);
  - the [35B design](qwen4_35b_a3b-design.md), the [Flash-Next design](qwen3_8-flash-next-design.md), the
    [Inkling 2 design](inkling2_mini-design.md), [ReplaySSM GDN](replayssm-gdn.md);
  - `src/runtime/contract/option_table.cpp`.
- Working files: `.local/nemochonk/` (census, floors, scale scans, feasibility note).

---

## 23. Independent implementation review (2026-12-17) and its disposition

An independent agent reviewed the draft against the existing Infernix code and Mistral's published reference. Every
finding below is folded into the section named, so that section is the one authority. This table records each finding
and where it went.

**What I checked before acting.** Each of these held:
- `q8_g32_quantize.cu:31-50`, `groupwise.py:47-67`, `refresh.py:1-11` and `165-199`, `tokenizer.cpp:410-460` and
  `http_server.cpp:769`, read in full.
- `forward.cpp`'s two ranges, read only at their starts (3036-3045 and 3239-3245). The coupling claim is for the D2
  trace to establish, not taken as read.
- The fork's indexer forward and its DeepGEMM logits wrapper (`deep_gemm.py:714-740`). The reference folds each
  head's power-of-two Q scale into the head weight, relying on ReLU commuting with a positive scale; this confirms
  finding 1's reduction order.
- `tekken.json`: 2,468 ordinary pieces have a null `token_str`, 128 of them single bytes (ranks 128-255). The ranks
  run contiguously from 0 to 261,143, with no duplicate byte strings.

| # | Finding (short) | Disposition |
|---|---|---|
| 1 | The indexer's two reductions were ambiguous: ReLU applies to each head's full 128-feature dot, then the signed head weight, then the sum over heads. Freeze scale placement and accumulation order per route; fixtures compare ordered ids | §9.5 item 2 rewritten (order, frozen points, cancellation, signed-zero, scale-edge and tie fixtures on ordered ids) |
| 2 | Decide D2 by an ownership/dependency trace, not line counts; Qwen4 couples route delivery to CPU fences and expert issuance (`forward.cpp:3036-3136, 3239-3276`); define commit points; an event-trace fixture | §5.1 coupling review rewritten (the trace, commit points at cancellation, Replay and capture failure, the fixture, the choice rule) |
| 3 | Replace the broad R1 pass with a route-by-route coverage matrix; `exact`+FP8 KV is not the `--lossless` pairing; keep Hopper expert arithmetic distinct from Blackwell's MXFP8 path; prove the full-vocabulary logits path; freeze M1's row; the spike's decode-prefill noise is no tolerance; the §20 B1 record conflicted with §14.4 | §14.4: the R1 coverage matrix (R1-S8, R1-SB = M1, R1-E8, R1-EB still to run, R1-BW by oracle), pinned commit, patch set and digests, separate coverage gates, tolerances; the logits capture stated (the `compute_logits` wrapper, before logprobs); §17 M1 on R1-SB; §20 B1 marked superseded |
| 4 | The existing CUDA Q8 encoder differs from the converter's (no underflow clamp; divide rather than reciprocal-multiply): qualify a canonical versioned encoder; do not change existing routes | §6.3: `q8_g32_canonical_v1` and the MXFP8 stored-scale codec, scale and code planes checked separately on edge fixtures and by artifact-wide digest; the existing encoder unchanged |
| 5 | `--refresh` requires an unchanged format and layout (`refresh.py:1-11, 165-199`), so the MTP format trial needs a separately named component rebuild; separate the acceptance measurement (fixed cache) from the deployment benchmark | §6.2 `--rebuild-component mtp=` with its gates; §9.12 Stage 1 at fixed cache frames and Stage 2 as the deployment benchmark; §16.1 row |
| 6 | Key persisted state by effective execution identity (weight set and codec version, adapters, KV and index encodings, recurrence geometry, StateImage schema), with restore, refusal, refresh, boundary-resume and cold-fallback checks | §13 persisted-state identity; §16.3 prefix-cache row |
| 7 | Make tekken protocol and replay parity a frontend exit gate: tool-id mapping, pinned goldens, parallel and reversed results, replay after restart, split chunks, decide and schedule sequences (`http_server.cpp:769`) | §15 frontend exit gate; §16.7 rows |
| 8 | Define the tekken byte/rank contract (`token_bytes` authoritative; the BPE loader takes merge pairs, `tokenizer.cpp:416-457`) and resolve the screen-storage contradiction between §6.1 and §9.9; keep the target screen out of bit-exact routes | §15 tokenizer contract with a rank-based mode (joined-byte ranks, leftmost ties); §9.9 screen policy: both screens stored at conversion, keyed to their projection and width, the target screen a fast path outside exact routes, with an omitted-winner fixture |
| 9 | Make the signed screen provably conservative and bounded, with an exact fallback; measure survivors, fallbacks and bytes at 128K, 512K and 1M; upstream speed is no SM120 gate | §9.5 item 7 and the scaling notes |
| 10 | Prove the single artifact fits at the load peak, not only after READY: bounded staging, peak memory under WDDM, failure and retry, cancellation | §6.3 bounded per-object staging (transient peak under 5 GB in place of 12.9 GB) and its Phase 5 gates; the two-artifact alternative revisited only if these gates fail |

---

## 24. Cross-engine review and proposed design changes (2026-12-18)

This is a source review, not a new benchmark or certification run. It supersedes the dated availability statements in D12/D17, §§2, 4.1–4.2 and 14.4, and the “no GGUF exists” basis for §16.1. The official checkpoint and Mistral's pinned reference remain the authorities for model semantics and numerical qualification. Keep Infernix's single native artifact and the existing exact, served and default weight-set contracts.

### 24.1 What is actually available

| Engine | Verified status and useful evidence |
|---|---|
| **NInfer-all** | [Exact Nano implementation and published artifact](https://github.com/iamwavecut/ninfer-all/blob/8c6106bb0d9ae8120a1aba95e21dcc16fb6b6b2c/docs/mistral5.md). One-GPU CUDA engine with text, images, host/disk/device experts, prefix checkpoints and MTP. Tools are explicitly unavailable. Its dense BF16 arithmetic and E4M3-rounded cache stored in BF16 differ from Infernix's proposed default. |
| **llama.cpp** | [Merged Nano and Flash port, PR #35028](https://github.com/ggml-org/llama.cpp/pull/35028), [runtime](https://github.com/ggml-org/llama.cpp/blob/80ca635e13fe0baadbb82861e5937b0400ce7ba2/src/models/nemochonk.cpp) and [GGUF converter](https://github.com/ggml-org/llama.cpp/blob/80ca635e13fe0baadbb82861e5937b0400ce7ba2/conversion/nemochonk.py). PR verification covers Nano on Metal (including tool cases, vision and reported 128K plain / 64K MTP retrieval); its CUDA test column is **Flash**, not Nano. The runtime loads a separate draft GGUF. [Community Nano GGUF files exist](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/33135485d074dfb14ae97e65f0c42b35b320fa89); their existence does not establish checkpoint fidelity. |
| **Basalt** | [Exact-model draft PR #3023](https://github.com/jesdga95/basalt/pull/3023), not present on [checked main](https://github.com/jesdga95/basalt/tree/b41b186fd95e1e08201f1944f14c16c50042b9e3). [Pinned draft guide](https://github.com/jesdga95/basalt/blob/d2028fcb863f09a668ece90dad193a2fd0f1f2c4/docs/models/mistral5.md) and [float reference source](https://github.com/jesdga95/basalt/blob/d2028fcb863f09a668ece90dad193a2fd0f1f2c4/tools/mistral5_reference.py). Author reports 5090 text/tools, MTP and 256K FP8/INT8 KV; vision parity and reference-quality suite were still pending in the PR. Do not use the draft's license summary in place of the official weights license. |
| **Strata** | [Upstream scope issue #10114](https://github.com/Niko1221/Strata/issues/10114); no exact port found in the [checked upstream tree](https://github.com/Niko1221/Strata/tree/4f07a6b1821ddb9f367ed113d68341d7761b1ceb). The issue links to a [real, unofficial fork port](https://github.com/RubenTorney/Strata/blob/54342299a8a30ce4f92e44adfce8388af33545b3/docs/NEMOCHONK.md) with safetensors/GGUF loading, GDP, DSA, native MXFP4 and MTP. Author reports runs on one and two 3090s, and partial first-five-block FP32 parity (relative error about 0.37–0.39%); an SM120 fatbin is not a 5090 run. |
| **Original NInfer** | No exact Nano graph or converter found in the checked [master](https://github.com/Neroued/ninfer/tree/06013e643f84b02ed73b3b01a21ff26dfb3aa224) or [dev](https://github.com/Neroued/ninfer/tree/dc60e8e94c3562386389b3ded024223e7000ffd1) source trees. Dev's [GDN ops](https://github.com/Neroued/ninfer/tree/dc60e8e94c3562386389b3ded024223e7000ffd1/src/ops/linear_attention/gated_delta_net) and [shared offload schedule](https://github.com/Neroued/ninfer/blob/dc60e8e94c3562386389b3ded024223e7000ffd1/src/models/common/moe/offload/schedule.cpp#L74-L142) are adjacent prior art, not evidence for Nano GDP/DSA semantics or performance. |

### 24.2 What to change

1. **Highest payoff: split prefill span from kernel tile (§§7–8, 11).** [NInfer-all](https://github.com/iamwavecut/ninfer-all/blob/8c6106bb0d9ae8120a1aba95e21dcc16fb6b6b2c/src/models/mistral5/executor.cpp#L267-L296) chooses a memory-bounded span, then [walks chunks inside each layer](https://github.com/iamwavecut/ninfer-all/blob/8c6106bb0d9ae8120a1aba95e21dcc16fb6b6b2c/src/models/mistral5/executor.cpp#L710-L771). Prototype a 2K working tile and 4K–16K logical span against the proposed wide call. Reuse a layer's missing experts across the span and overlap transfer using bounded bank leases. Charge saved residuals, offset tables, in-flight copies, and lost decode cache frames to the same planner; shrink the span on memory pressure. Record H2D bytes per layer, bank reuse, peak VRAM, pp4K/16K/64K, and concurrent decode p95. Compare whole-vs-split outputs/state, including a partial tile, image boundaries and cancellation. Do not copy the peer's residual type/size or fixed bank count.

2. **Reset the 5090 baseline and let short MTP win (§§2, 8.5, 9.12, 12).** NInfer-all's [published single-request 5090 RAM rows](https://github.com/iamwavecut/ninfer-all/blob/8c6106bb0d9ae8120a1aba95e21dcc16fb6b6b2c/docs/mistral5.md#L80-L119) report 105.1→119.5 tok/s and 3.60K pp after 4,096 prompt tokens, and 103.0→108.8 tok/s and 8.27K pp after 64,000, with two drafts, 128 generated tokens and 65,536 configured context. The longer 256-token 64K run reports 107.7→141.3, so report warmup/output length rather than pooling those rows. The draft Basalt numbers are another provisional comparison, not a reproduction. Keep 220–320 tok/s as a stretch projection, not the expected offload result. First reproduce matched greedy 128/256-token rows at depths 0/1/2/3, then decide sampled/longer-depth defaults by actual accepted tokens per round, verify expert union, cache misses, ms per emitted token and C=1/C=8 p95. Compare warm and cold separately; do not compare unlike caches, quantizations, prompt token counts or output lengths as though equivalent.

3. **Make historical draft fill a separate K/V-only operation (§§9.12, 12).** Basalt [builds history rows](https://github.com/jesdga95/basalt/blob/d2028fcb863f09a668ece90dad193a2fd0f1f2c4/src/models/mistral5/session_mtp.cpp#L18-L38) from the **next token embedding and the preceding trunk hidden row**, stopping after K/V/index-key writes. Strata explicitly [handles the previous-chunk boundary pair](https://github.com/RubenTorney/Strata/blob/54342299a8a30ce4f92e44adfce8388af33545b3/engine/src/nemochonk/nc_engine.cu#L2436-L2459). Prove the dependency on the official graph, then omit attention readout, expert work and head scoring for history-only rows. Keep full computation for actual proposals. Compare draft-state writes and first draft logits for one call vs ragged chunks/singletons, beside vision embeddings, after prefix restore and at rejection/rewind. Keep a test for each accepted length and a snapshot/rerun oracle for GDP against the planned ReplaySSM fold. [NInfer-all's bounded trail fallback](https://github.com/iamwavecut/ninfer-all/blob/8c6106bb0d9ae8120a1aba95e21dcc16fb6b6b2c/src/models/mistral5/executor.cpp#L1093-L1122) is a correctness/latency comparison, not a reason to replace the fold.

4. **Add independent intermediate fixtures and a narrow GGUF feasibility gate (§§9.1, 9.5, 14, 16.1).** llama.cpp's [GDP graph](https://github.com/ggml-org/llama.cpp/blob/80ca635e13fe0baadbb82861e5937b0400ce7ba2/src/models/nemochonk.cpp#L352-L402) reuses a square-state GDN by unfolding tokens to three steps and padding V. Use it as a structural check for the native rectangular implementation, not as its speed baseline or rounding oracle. Trace the K/V/β and conv-row reorder through conversion, then compare per-step outputs/state including a token straddling the 16-step boundary. Its [sparse graph](https://github.com/ggml-org/llama.cpp/blob/80ca635e13fe0baadbb82861e5937b0400ce7ba2/src/models/nemochonk.cpp#L319-L349) still writes index keys on the no-scoring path. Explicitly assert the 2048→2049 transition after chunked/prefix-restored history, mixed live lengths, causal masks, and signed or tied scores. For GGUF, change “N/A” to “feasibility pending”: test one pinned self-converted high-fidelity trunk and treat draft GGUF and vision as separately validated components. Check tensor/scale mapping, tokenizer bytes, GDP ordering, known-token full logits and the converter's handling of BF16 weight scales before using GGUF as a quality comparator. Do not change the native artifact or import lower-bit variants by default.

5. **Ablate precision scope separately from codec (§§6.3, 9.0, 13–14).** [Basalt's draft pack](https://github.com/jesdga95/basalt/blob/d2028fcb863f09a668ece90dad193a2fd0f1f2c4/docs/models/mistral5.md#L19-L28) uses generated group-32 MXFP8 for GDP/head and keeps latent down/up BF16. At a fixed expert frame count, change only GDP/head Q8 vs generated MXFP8, then only latent Q8 vs BF16; compare each to the same official reference and benchmark surviving combinations with automatic cache sizing. Include expert IDs/weights and recurrent drift alongside full-logit KLD, ΔNLL and TPOT. Add a matched 256K reference-layout FP8 vs INT8 KV row (same index encoding, explicitly fixed MTP cache/precision); run retrieval and quality as well as bytes and decode speed. Treat this as deployment evidence, not proof of the checkpoint's KV training policy or cause to change the lossless route.

6. **Prototype optional static no-mirror residency only if memory is the blocker (§§7, 9.8).** The Strata fork [loads permanently resident experts through bounded staging](https://github.com/RubenTorney/Strata/blob/54342299a8a30ce4f92e44adfce8388af33545b3/engine/src/nemochonk/nc_engine.cu#L936-L975) without keeping a host copy. Consider an explicit non-evictable subset with the artifact as reload authority, not a change to adaptive ownership. Exclude frames that can be lent to vision/prompt scratch; never route a CPU row to an absent host copy. Compare against the same static expert map with host mirrors and separately against adaptive placement; measure startup, pinned RAM and committed RSS, TTFT/p95, device-failure recovery and exact identity. Do not infer that a no-mirror split will be faster from the fork's two-GPU rates.

7. **Qualify grouped projections by precision and critical path, not launch count (§§9.3, 9.5, 9.7, 11).** The [Strata fork stacks six GDP inputs with a fallback](https://github.com/RubenTorney/Strata/blob/54342299a8a30ce4f92e44adfce8388af33545b3/engine/src/nemochonk/nc_engine.cu#L1995-L2019); use that as a test of the existing grouping plan, not a mandate to promote small BF16 control rows to A8. Compare single/stacked launches when formats and accumulation match and heterogeneous grouped launch descriptors when they don't; no second full weight copy. For shortcut overlap, borrow the discipline of original NInfer dev's capture/submission split: capture stable mixer/projection slices and bind dynamic expert delivery separately unless their event/slot lifetimes are proven. Measure T=1/2/4/8/16, grouped and solo parity, occupancy, bus/SM contention and critical-path time with overlap on/off. [NInfer-all's own read-ahead note](https://github.com/iamwavecut/ninfer-all/blob/8c6106bb0d9ae8120a1aba95e21dcc16fb6b6b2c/src/models/mistral5/executor.cpp#L728-L746) is a counterexample to assuming wider verifies benefit from more prefetch.

**Implementation order:** Phase 0: freeze dimensions, conversion and reference fixtures, plus GGUF eligibility. Phases 3–4: separate span from tile and prove K/V-only draft fill and rollback. Phases 5–6: run matched 5090 comparisons before promoting any numeric or residency route. The other engines supply comparisons, not exceptions to the existing correctness gates.

### 24.3 Disposition (2026-12-18)

| Item | Disposition | Where |
|---|---|---|
| 24.1 availability | Adopted. The dated statements stay, marked superseded | D17, §2, §4.1, §4.2, §14.4, §16.1, §16.9, §18 |
| 1 Span and tile | Adopted as a Phase 4-5 gate with §25.1 item 3's latency rule; the wide call stays until measured. Not a retried idea: Flash-Next measured the chunk-versus-frames trade-off this separates | §11, §7.1 |
| 2 Baseline reset | Adopted. NInfer-all's rows are entered as reported, not reproduced; B2 stays as the original prediction, labelled a stretch; reproduction is O19 | §2, §16.9, §18, §19 |
| 3 K/V-only history | Adopted. The dependency holds on the fork's graph (one MTP layer; its K/V and index keys depend only on the normed stem output) and follows Flash-Next's kv-only MTP cell | §9.12, §13 |
| 4 Fixtures and GGUF gate | The structural checks are adopted; the GGUF gate is owner question O17 | §14.4, §16.1, §19 |
| 5 Precision scope | Adopted into the probe | §9.0 |
| 6 No-mirror residency | Deferred to O18: only if memory blocks a target | §19 |
| 7 Grouped projections | Adopted with §25.2 item 4's method; it decides §9.7's conflict | §9.7, §10 |

The implementation order above puts GGUF eligibility in Phase 0, which closed on 2026-12-17; it moves to Phases 1-2
behind O17. The schedule effect of the adopted items is in §17.

---

## 25. Follow-up review: memory, commit boundaries and measured routes (2026-12-18)

Reviewed the live design and the Phase 1 worktree through commit 9788dff03. The changes below refine §§7, 9–14 and 17 and complement §24; they do not change the owner’s format or quality decisions. No new GPU timing is claimed.

### 25.1 Fix before integrating the Program

1. **Use one capacity ledger, with MTP paged rather than copied into each snapshot.** §7.1 puts MTP KV in both the drafting line and the KV line. The four non-KV draft entries there already sum to 1,545 MB (about 1.44 GiB). With BF16 MTP K/V at D256 and a 132-byte index row, the draft plane alone costs 1,156 B/token: 289 MiB per 256 Ki tokens or 1,156 MiB per 1 Mi tokens, before allocator rounding. Charge it once, per allocated page, and separately account for fixed draft weights, screens, workspace, graph allocations, and bounded snapshots. In §13, let the StateImage reference immutable paged trunk and draft KV/index data; do not copy the full draft prefix into the StateImage blob. Charge a shared physical page once and unshared tails/copies when actually allocated. Define whether each off-switch unloads weights/pages or merely disables execution, and have plan and load report the same placement classes. Gate on actual free bytes, pinned/committed host bytes and expert frame count at C=1/C=8, 256 Ki/1 Mi aggregate tokens, spec off/on and screens off/on. A failure to fit must produce a capacity refusal or explicit replan, not silent expert-cache erosion.

2. **Publish all state planes for a lane in one transaction.** At an accepted-token boundary, commit GDP after all **three** ordered updates (correct §5.1’s “two”), convolution history, trunk K/V and index validity, and the exact draft-valid frontier together. The MTP frontier can trail the trunk because a history row needs the next token embedding; it must never silently advance past its proven valid predecessor pair. A Host/SSD restore must cover every required plane at the declared frontier before publication, or restore trunk only with an explicitly invalid draft frontier: rebuild from proven predecessor hidden rows, otherwise recompute or use plain decode until valid. Test concurrent lanes with different accepted lengths and a cancelled sibling, COW on shared prefix pages with separately addressed K/V and index, page boundaries and the 2,048→2,049 sparse transition. Poison rejected positions in the test and verify that ordered selected IDs, logits and state at the next committed token match a serial oracle. This tests what the next request can see, not only a match immediately after verify.

3. **Give layer-major prefill a latency budget and rollback rule, not just a memory budget.** A kernel tile inside §24’s span is not an all-layer commit point. Lease residual backing, expert slots and candidate KV/index pages to an explicit span owner until all producer fences complete. Let an admitted decode get service by a declared quantum: finish a bounded span, or abandon to the last all-layer frontier and quarantine any in-flight writes until drained. Never yield by displaying a prefix whose upper layers are unfinished. Start with 2K tiles and cap span size by concurrent decode p95 as well as VRAM and transfer reuse. Fault-inject cancellation before/after each fence, a stalled CPU expert job, and a competing decode during 64K prefill; measure p95/p99 inter-token stalls, admission latency, actual H2D bytes and rolled-back work. Keep a smaller-span fallback even when the large span wins average prompt throughput.

### 25.2 Optimize only after the route is proved

4. **Use a representative in-graph benchmark with route attestation.** The current §10 cold single-call test has a 6.75 µs floor; 16 identical calls kept weights in L2 and invalidated the first run. The BF16 router of shape [512,3072] jumps from about 11 µs at width 8 to 74.3 µs at width 16 in that setup, and requested A8 runs can actually take A16. Use one captured chain with distinct, correctly sized layer weights and actual producer/consumer edges (shortcut fork/join, mixer and shared work), cycling through a footprint larger than L2; keep identical-weight repeats only as a labelled hot control. Record resolved kernel/schedule IDs, formats, fallback reasons, launch count and cold/warm wall time per width. Sweep 1/2/4/8/9/12/16 so the width cliff can be separated from launch overhead, then try two narrower calls or a registered wide microkernel with exact same-row outputs. Do not choose fused BF16 vs mixed-format router/latent down from the old single-call readings. Keep the winning comparison only if it improves end-to-end ms per emitted token on C=1 or C=8 with the other held within the established noise band.

5. **Prototype threshold-free shard top-K as the exact long-context fallback.** Independently select the best 2,048 eligible keys per contiguous shard and merge those winners using the same FP32 score and lower-global-ID ordering as the exact route. A discarded key already has 2,048 eligible keys ahead of it in its own shard, so it cannot win globally. At 1,048,576 keys and 64 Ki keys/shard, the materialized winners are 16 × 2,048 × 8 B = 256 KiB per query before local scratch, versus 4 MiB of dense FP32 scores. This is a bound on the winner list, **not** a claim about total workspace or speed. A shard implementation that retains winners as it scores can avoid a mandatory full re-scan, but the local selector and merge may cost more than §9.5’s screen/radix. Compare both, using the identical score path, for 128K/512K/1M and single/verify/mixed lane widths; report all scratch, bytes and time, with causal masks, tail shards, signed-zero and equal-score tests. Leave §9.5’s screen as the likely fast path unless measurements reverse that.

6. **Verify what the MTP trial actually stored before comparing acceptance.** The independent artifact verifier at tools/convert/verify_mistral5.py:224–238 checks draft format and logical shape, then marks source names used; unlike its trunk-bank check at lines 209–221, it never compares the lossy payload with the intended source transformation. This is valid as a structural check, not sufficient to catch a same-shape expert swap, transposed grouping or wrong source object in a rebuild. For each trial format, pin the source component digest, recipe and encoder version; independently identify source rows by layer/expert/projection and compare decoded/digest results against CPU conversion for deterministic disjoint samples, including first/last group and semantic row boundaries. Use full streaming component digests for the selected release format and a fixture that swaps two same-shape expert objects and must fail. Stream native MXFP4 verification by record or small batches as well: the current verifier reads and decodes one full bank and stacks each checkpoint plane for comparison. Surface “format/shape checked” separately from “draft payload independently checked”, and hold trunk digest and cache frames constant for the acceptance-only comparison.

**Order:** Fix the capacity/commit contracts before the first multi-lane Program run. Put route attestation and the MTP payload check ahead of performance and acceptance decisions. Trial the shard selector against the incumbent; keep it only if its bounded workspace or latency pays off.

### 25.3 Disposition (2026-12-18)

| Item | Disposition | Where |
|---|---|---|
| 1 Capacity ledger | Adopted. §7.1's drafting row named the MTP KV that its KV row already charged; it now names it once | §7.1, §13 |
| 2 One commit for every state plane | Adopted; §5.1's "two Householder steps" is corrected to three | §5.1, §13 |
| 3 Prefill latency budget | Adopted with §24.2 item 1 | §11 |
| 4 Route-attested in-graph benchmark | Adopted for every Phase 4 decision | §10, §9.7 |
| 5 Shard top-K | Adopted as a candidate against the screen | §9.5 |
| 6 MTP payload check | Done in `445b67a6d`: each drafting matrix decodes from its own rows against its own source (Q8 within 2 %, Q2 within 75 %; another matrix's values give ~1.4), and a swapped-expert fixture fails. Still open: per-format digests and the recipe/encoder version for each trial build, and streaming the MXFP4 bank check by record | §6.2, §9.12 |
