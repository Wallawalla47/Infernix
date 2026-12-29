# Qwen3.8-Flash-Next (`Qwen4ExpForCausalLM`)

Infernix runs NVIDIA's NVFP4 checkpoint of Qwen3.8-Flash-Next
([nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4)) on one
RTX 5090 (32 GB), and ISTA-DASLab's GSQ-RCO IQ3_S GGUF bit-exactly
([GGUF import](#gguf-import-ista-daslab-gsq-rco-iq3_s)). The 24,576
routed experts (63 GiB) live in pinned host RAM. A VRAM expert cache holds the hot ones, and the
CPU computes part of each layer's misses. The 52 GB PLE n-gram table lives on an NVMe volume. The
design, measurements and open work are in the
[design document](maintainer/qwen3_8-flash-next-design.md) (§16.5, §19.2).

Generation works through `infernix`, `infernix-serve` and `infernix_bench`, with Inco AI's DFlash2
drafter (`--spec dflash2 --draft-model FILE`, [recommended](#run)) or the model's MTP drafter
(`--spec mtp`), n-gram copy proposals, images and video (`--vision`), and in
`infernix-serve` the hybrid prefix cache. Causal scoring (`infernix-perplexity`, the
decode-quality judge) runs teacher-forced through the generation path; `--lossless` scores with
every operation of the model correctly rounded (on the GPU, one pass per window): the
[quality reference](maintainer/model-quality.md#6-numerical-acceptance-policy-and-fast-paths)
([definition](maintainer/lossless-route.md)).
Pass the n-gram volume with `--ngram-volume` when it is not `<artifact>.ngram`, and an expert stripe
with `--expert-stripe` in the SSD tier.

## Requirements

- **GPU.** An RTX 5090 (sm_120a). A **PCIe x16** link matters: expert misses cross PCIe, and an
  x8 link halves their bandwidth. Check with
  `nvidia-smi --query-gpu=pcie.link.width.current --format=csv`.
- **RAM.** About 96 GB for full speed. A run pins ~64.5 GiB. At startup a RAM ledger plans every
  allocation (experts, n-gram table, prefix cache) and keeps `--ram-free-mib` (default 4096 since
  2026-11-13, when the ledger started counting the CUDA kernel code Infernix reads at startup, which
  had left less free than planned: 1.5 GiB since 2026-11-15, 4.5 GiB before, when the build carried
  profiling line information; 8192 from 2026-10-26; 2048 before, when a desktop
  paged once the experts and the n-gram table took the rest) free for other programs; with the
  defaults about 73.6 GiB must be available when it starts, the kernel code included, with the
  smallest prefix cache, which takes whatever the experts leave beyond the reserve (see
  [Prefix cache](#prefix-cache)). With less, the [SSD expert tier](#ssd-expert-tier) keeps the
  experts that fit in RAM and reads the others from the artifact; the ledger line names every term.
  Windows lets the GPU page-lock RAM only up to its *shared GPU memory* (Task Manager → Performance
  → GPU; often half of RAM). Experts past that limit stay in RAM unpinned and the CPU serves them
  (see [Page-locking limit](#page-locking-limit)), so the limit costs some speed, not RAM.
  An artifact whose experts exceed RAM (the FP8 conversion's 112.6 GiB) takes everything the
  ledger allows, so only about `--ram-free-mib` stays available while it runs. A smaller
  `--ram-free-mib` keeps more experts in RAM and leaves less for other programs (below a few GiB
  they page, and Windows may stall Infernix's own threads for a moment: rounds wait up to 10 s for
  its CPU expert service and SSD reads before they fail): with the FP8 artifact on a 96 GB machine
  (2026-10-17, one run each), plain tg512 measured 43.8 tok/s at 2048, 38.3 at 5120 and 35.6 at
  8192, the default from 2026-10-26 to 2026-11-13; MTP 4 at 4K + 512 measured 36.3-43.5, 40.4-40.9 and 39.6-39.7 (two runs
  each; how much RAM is free at startup moves it as much as the setting does). On a machine that
  runs little else, `--ram-free-mib 2048` gives that artifact its speed back. When other programs
  later take the RAM (less than half the reserve available, at least 2 GiB), `--ram-resize auto`
  (the default) gives some back, while requests run as well as between them, the prefix cache's
  Host tier first and then the SSD tier's expert copies (those experts are read from the artifact
  meanwhile), and takes it back once the reserve plus 1 GiB is free again
  ([serving](serving.md#server-options)); `--ram-resize off` keeps every startup size.
- **VRAM.** All of it: the expert cache takes what the dense weights, the KV cache, the
  workspaces and a reserve for CUDA graphs leave, less a headroom for the display and other
  programs (see [VRAM](#vram)).
- **Disk.** ~80 GB for the artifact, plus a 52 GB n-gram volume on an NVMe drive.
  - The volume is read in random 4 KiB blocks: about 1.1M reads in a 128K-token prompt, a few
    per decode round.
  - A fast consumer drive is enough. On an RTX 5090 machine, a Samsung 990 PRO and an Intel Optane
    P5800X gave the same prefill (5,766 against 5,768 tok/s at 128K) and decode (111.3 tok/s).
  - Per-read latency was ~200 µs on the 990 PRO against ~60 µs on the Optane, a few milliseconds
    over a whole generation.
  - A SATA SSD or a hard disk would be far slower.

## Convert

Two recipes convert NVIDIA's checkpoint. Both import the NVFP4 routed experts (codes, block scales,
per-matrix multipliers and input scales) and the FP8 n-gram table bit-exactly, and both store the
MTP drafter in `q8_g32_fp16` with `q4_g64_fp16` routed experts: the drafter only proposes tokens
that the full model verifies, so its precision changes speed, never output.

| | Recipe A, `qwen3_8_flash_next_nvfp4` | Recipe B, `qwen3_8_flash_next_nvfp4_dense8` |
|---|---|---|
| Published as | `Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix` | `Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix` |
| Main model and vision | **bit-exact**: every tensor as NVIDIA stores it (BF16 stays BF16) | dense projections and `lm_head` (629 tensors, 97 % of the dense bytes) in `q8_g32_fp16`; everything else bit-exact |
| Model files | 80.4 GB | 76.9 GB |
| Dense weights read per token | ~8.6 GB (BF16) | ~5.1 GB |

The two measured level on quality (teacher-forced perplexity 4.666 and 4.654 on the frozen texts
below, both 0.037-0.040 nats per token better than Strata's). Recipe B leaves more VRAM for the
expert cache and reads fewer bytes per token, so it decodes faster; see
[Performance](#performance). Use recipe A where outputs must come from NVIDIA's weights unchanged.
`--proposal` adds the smaller draft head that `--lm-head-draft` uses, to either.

```text
python -m tools.convert --model <nvidia/Qwen3.8-Flash-Next-NVFP4 dir> --recipe qwen3_8_flash_next_nvfp4_dense8 \
  --components text,vision,mtp --proposal --device cpu --name Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --out <dir>/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix.infernix --ngram-out <nvme>/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram
python -m tools.artifact.rename <dir>/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix.infernix Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix.infernix --numbered
```

The second command names the three files as numbered parts
(`Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix-00001-of-00003.infernix` and so on); Infernix
opens part 1. `--resource` stores the maintained Qwen3.8 template, as for Qwen3.8-27B (see
[Chat template](#chat-template)); keep it in every recipe below.

- **Recipe A.** Use `--recipe qwen3_8_flash_next_nvfp4` and the name without `-Dense8`.
- **Recipe C, weight-only exports.** `--recipe qwen3_8_flash_next_nvfp4_orcarouter` converts
  [orcarouter/Qwen3.8-Flash-Next-Uncensored-NVFP4](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-NVFP4)
  (published as `Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix`): its NVFP4 experts and FP8 dense
  projections, stored without activation scales, are imported bit-exactly and run with BF16
  activations in an exact integer arithmetic (W4A16 experts, W8A16 dense); its BF16 classes follow
  recipe B. Its n-gram table (BF16 in the checkpoint) quantizes to NVIDIA's FP8 table byte for
  byte, so pass `--ngram-reuse` with the NVIDIA volume. The arithmetic and its trade-offs are in
  the [design notes](maintainer/qwen3_8-flash-next-design.md) (§6.1.1, §16.2.1).
- **Verification.** `python -m tools.flash_next.verify_artifact --model <checkpoint> --artifact
  <part 1> --ngram <volume>` compares every stored tensor, expert and n-gram row with the
  checkpoint and lists the re-quantized parameters per component. The volume is required; `--no-ngram`
  skips it explicitly, and the report then says the volume was not checked.
- **Second artifact of the same checkpoint.** It can share an existing n-gram volume: pass
  `--ngram-reuse <volume>` instead of `--ngram-out`. The converter checks the volume's geometry and
  512 of its rows against the checkpoint, so a volume of another checkpoint is refused. Its header's
  row format must also be the table's (IQ4_NL and NVFP4 rows have the same size); only a volume written
  before the format tag, which holds FP8, BF16 or IQ4_NL rows, is read by its row size.
- **Duration.** A conversion takes ~11 minutes from a warm disk cache; the MTP experts' MSE
  scale search accounts for several of them.

### GGUF import: ISTA-DASLab GSQ-RCO IQ3_S

Recipe `qwen3_8_flash_next_gsq_rco_iq3s` imports
[ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
`IQ3_S` bit-exactly into one artifact, `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix`:

- Every quantized GGUF tensor is stored as its own GGUF blocks, byte for byte. That covers the
  imatrix mix of `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS` and `IQ4_NL` gate/up experts, `IQ4_NL` and
  `Q2_0` down experts, and `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` and `IQ4_NL` dense projections. The one
  `Q8_0` tensor is stored as the identical `q8_g32_fp16` words, and BF16/F32 tensors keep their
  values.
- The `Q4_K`, `Q5_K`, `Q6_K` and `IQ4_XS` dense projections keep the same blocks in tiles of 16 rows
  (`ggml_tiles16_v1`), which the decode and verification kernels read in 16-byte runs. The outputs
  are bit-identical; MTP with n-gram drafts decodes about 3.7 % faster than from GGUF row order.
- The converter undoes llama.cpp's layout transforms exactly, and checks every one: norms stored
  as 1 + g, the GDN value-head order, `ssm_a` = −exp(A_log) and the concatenated indexer
  projections.
- The imatrix only shaped the quantization, so it needs nothing at run time.
- The PLE n-gram table is the GGUF's `IQ4_NL` table, a 29.1 GB volume (27.1 GiB).
- The GGUF has no MTP head, so `--model` names a Qwen checkpoint directory that supplies it: the
  `mtp.*` tensors, `config.json` and the tokenizer files. `tools/convert/fetch_tensors.py` range-reads
  just those from
  [Qwen/Qwen3.8-Flash-Next-FP8](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) at a pinned
  revision (~2.7 GB instead of the whole checkpoint; `--out` must not exist yet, and every file is staged
  and moved into place only when the fetch is complete). The drafter is re-quantized as in recipes
  A-C, except that its routed experts are `q2_g64_fp16` instead of `q4_g64_fp16`. It only proposes
  tokens, so the outputs are unchanged, and MTP with n-gram drafts decodes about 3 % faster.
- The vision tower comes from the repository's `mmproj` (BF16; unsloth's `mmproj-BF16.gguf` is the
  same file content): `--components text,vision,mtp --mmproj <mmproj-BF16.gguf>`. Every value must
  be exact in BF16, and the 441 tensors equal the tower recipes A-C import from Qwen's checkpoint
  bit for bit (`verify_gguf_artifact --mmproj ... --vision-reference <recipe B artifact>`).

Every weight is computed with BF16 activations in an exact integer arithmetic. Each output is the
exact sum, rounded once, so the GPU's result has the same bits wherever an expert is computed and
at any batch width. The arithmetic is described in
[the design](maintainer/qwen3_8-flash-next-design.md#1622-exact-arithmetic-over-gguf-blocks-and-block-fp8-2026-10-10)
§16.2.2. llama.cpp quantizes activations to
Q8_1 instead, so its logits differ slightly from these.

```text
python -m tools.convert.fetch_tensors --repo Qwen/Qwen3.8-Flash-Next-FP8 --revision 236dfdf285828023ca3bcd3f37366c58a3469b13 \
  --out <dir>/Qwen3.8-Flash-Next-FP8-partial --pattern "mtp.*"
python -m tools.convert --model <dir>/Qwen3.8-Flash-Next-FP8-partial --gguf <IQ3_S-00001-of-00002.gguf> \
  --gguf <IQ3_S-00002-of-00002.gguf> --mmproj <mmproj-BF16.gguf> --recipe qwen3_8_flash_next_gsq_rco_iq3s \
  --components text,vision,mtp --proposal --device cpu \
  --name Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix --out <dir>/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix.infernix \
  --ngram-out <nvme>/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix.ngram
python -m tools.artifact.rename <dir>/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix.infernix Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix.infernix --numbered
python -m tools.flash_next.verify_gguf_artifact --model <dir>/Qwen3.8-Flash-Next-FP8-partial \
  --gguf <shard 1> --gguf <shard 2> --mmproj <mmproj-BF16.gguf> \
  --artifact <dir>/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix-00001-of-00002.infernix --ngram <volume> --ngram-rows all
```

The rename names the two files as numbered parts, as for recipe B; open part 1. The conversion took
11-14 minutes. The verification compares every expert record, GGUF row, tensor
and n-gram row with the GGUF (a tiled matrix after untiling) and found no difference. The artifact
is 56.8 GB, of which the routed experts are 46.9 GiB.

- **Vision** (`--vision`) runs the same tower and kernels as recipe B. A 1024 x 1024 image encoded
  in 1.9-2.0 s against recipe B's 1.4 s (1.7-1.8 s before the expert cache's size classes; the
  difference is not attributed); the IQ3_S model read the image's label and described it as
  recipe B did.
- **Experts beyond RAM.** The SSD tier serves this artifact as it serves recipe B: with
  `--expert-ram-mib 24576` (24 of 46.9 GiB in RAM) tg512 measured 107.4 tok/s and pp4096 821 tok/s,
  against 109.6 and ~2,215 with every expert in RAM. Greedy output is the same with every expert in
  RAM, with 24 GiB and with 8 GiB (400 tokens).
- **Expert cache.** The records come in five sizes (mean 1.95 MiB, largest 2.54 MiB). The cache
  keeps one frame pool per size, each with its own frames and LFRU counters, so it holds 13,008
  experts where frames of the largest size held about 10,200. A GGUF import's cache uses the adaptive
  policy (Basalt's: per-window decayed route counts, decay 0.85, a 1.5x margin, at most 96 swaps a
  round, planned off the decode path) instead of LFRU: DFlash2 decode after an 8K prompt 1.070-1.076x
  at the median in three A/Bs (2026-10-27, ABBA 3 pairs each; pooled 1.051-1.052x, worst pair
  1.002-1.005x, the first block's cold cache). Its candidate floor is 1 where Basalt's is 2, so any
  expert a round routes may be promoted: decode +1.5 % after a 16K prompt, +5.4 % on the community
  struct fixture and +2.7-4.2 % on its conv and prose fixtures (2026-10-29), for about 70 % more
  promotions. Its margin is 1 where Basalt's is 1.5: a candidate replaces a resident once its count
  leads by one route, struct +2.2 % (hits 96.2 -> 97.6 %) and +1.2 % after a 16K prompt, while
  margins of 2 and 3 lost 6 % and 17.5 % on struct (2026-11-05). A round's swaps pair candidates with residents across all the layers of a frame pool,
  not only within each layer, so a layer that routes more takes frames from one that routes fewer:
  struct +1.1 % (494 -> 499 tok/s, hits 96.6 -> 96.9 %, about 7 % fewer CPU-served misses), 16K
  unchanged (2026-10-30). The NVFP4 conversions keep LFRU, where the adaptive policy decoded 0.970x
  (Dense8, MTP) and, with the floor of 1, 0.979x after a 16K prompt and 0.993x on the struct fixture
  (NVIDIA FP4-Local, DFlash2 auto, exclusive layout, 3 interleaved runs, every pair slower, hits 88.9
  against 89.4 %; 2026-10-30). Same bits either way. The decay (0.85) and the swaps a round (96) stay
  at Basalt's values: on IQ3_S (2026-11-12, every run starting from the same expert state) 12 swaps a
  round decoded 768 tokens after a 117K-token prompt 2.1 % faster, a one-off of about 0.3 s, but the
  conv and struct fixtures about 0.9 % and 0.7 % slower; bounding the promotion copies in flight
  traded the same way (48: fixtures 0.6-1.6 % slower; 192: level there, +0.8 % after the long
  prompt). Basalt's gain from fewer swaps was measured on a 16 GB card, where the cache holds far
  fewer experts.

**Speed and quality** (RTX 5090 on PCIe 5.0 x8, i9-13900K, INT8 KV, one request, against recipe B
in the same session on 2026-10-16; the n-gram table in RAM, `auto`; one run of `-r 3`, or `-r 1`
at 128K):

| `infernix_bench` | GSQ-RCO IQ3_S | Recipe B |
|---|---:|---:|
| tg512, plain | 145.6 tok/s | 110.3 tok/s |
| tg512, `--spec mtp --draft-tokens 4 --lm-head-draft` (then a per-round length up to 4, now `auto`) | 259.9 tok/s (75 % of drafts accepted) | 143.1 tok/s |
| pp4096, `--prefill-chunk 4096` | 2,228 tok/s | 1,662 tok/s |
| pp131072, `--prefill-chunk 4096`, code and docs | 4,324 tok/s | 10,933 tok/s |

Earlier the IQ3_S column measured 109.6, 187.4, 2,215 and 2,836 tok/s. Between the two, the
narrow-width IQ3_S kernels, the tiled dense layout, the Q2 drafter and plain decode's divisor by
context landed, each measured on its own in the [design](maintainer/qwen3_8-flash-next-design.md) §19.3.25;
this table does not split the gain between them. Recipe B's column measured
120.5 and 176.3 tok/s for decode before; its lower decode here (84.5 % of routed experts hit the
cache in tg512) is not attributed.

- **Decode** is faster than recipe B's: the IQ3_S experts are smaller (the cache holds 13,008 of
  them, and 98.6 % of routed experts hit it in tg512), and the CPU expert engine computes part of
  the misses with the same bits as the GPU.
- **Prefill** of 4K tokens is faster: the smaller experts cross PCIe sooner, and dense and expert
  projections run as exact integer tensor-core tiles. At 128K the tiles' integer arithmetic is the
  limit against recipe B's FP4 tensor cores, so recipe B is 2.5× faster.
- **Quality.** Teacher-forced perplexity over the three frozen texts below (2,557 positions, INT8
  KV) is 4.794, against 4.653 for recipe B (+0.030 ± 0.011 nats per token, mostly on chat:
  +0.058 ± 0.019). Against Strata's UD-Q4_K_XL (4.864) it is −0.015 ± 0.012 nats, level within
  the error. The mean KL divergence from recipe B's distribution is 0.10.

### Official FP8 checkpoint

Recipe `qwen3_8_flash_next_fp8` imports
[Qwen/Qwen3.8-Flash-Next-FP8](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) bit-exactly into
one artifact, `Qwen3.8-Flash-Next-FP8-Infernix`:

- Each routed expert's E4M3FN codes and BF16 128×128 tile scales are stored unchanged
  (`fp8_e4m3fn_b128`, a 4.69 MiB record). They are computed with BF16 activations in exact integer
  arithmetic, rounded once, so every placement (VRAM, PCIe, CPU, SSD) gives the same bits.
- Every other tensor of the checkpoint keeps its values (its dense layers are BF16).
- The n-gram table is the [BF16 n-gram table](#bf16-n-gram-table): the checkpoint's FP8 table is
  that table quantized, so `--ngram-reuse` with the BF16 volume checks that sampled rows quantize to
  the checkpoint's FP8 codes and records the volume as the artifact's own
  (`verify_artifact --ngram ... --ngram-rows all` checks every row).
- The MTP drafter is re-quantized as for the IQ3_S import: projections in `q8_g32_fp16`, routed
  experts in `q2_g64_fp16`. With `q4_g64_fp16` drafter experts instead, the outputs were identical
  (24 teacher-forced MTP segments) and decode measured the same within run-to-run spread (MTP 4 at
  4K + 512, four alternating pairs: the 2-bit drafter ahead in two by 1.0-2.0 tok/s and behind in
  two by 0.6-1.2), so the smaller drafter leaves its 0.63 GB of VRAM to the expert cache.

```text
python -m tools.convert --model <dir>/Qwen3.8-Flash-Next-FP8 --recipe qwen3_8_flash_next_fp8 \
  --components text,vision,mtp --proposal --device cpu --name Qwen3.8-Flash-Next-FP8-Infernix \
  --out <dir>/Qwen3.8-Flash-Next-FP8-Infernix.infernix --ngram-reuse <fast drive>/Qwen3.8-Flash-Next-BF16.ngram
python -m tools.artifact.rename <dir>/Qwen3.8-Flash-Next-FP8-Infernix.infernix Qwen3.8-Flash-Next-FP8-Infernix.infernix --numbered
python -m tools.flash_next.verify_artifact --model <dir>/Qwen3.8-Flash-Next-FP8 \
  --artifact <dir>/Qwen3.8-Flash-Next-FP8-Infernix-00001-of-0000N.infernix \
  --ngram <fast drive>/Qwen3.8-Flash-Next-BF16.ngram --ngram-rows all
```

The artifact is 132.7 GB in five numbered parts, of which the routed experts are 112.6 GiB: more
than a 96 GB machine can hold, so it always runs in the [SSD expert tier](#ssd-expert-tier) (on
this machine 74.1 GiB of experts page-locked plus up to 8 GiB of unpinned records, by the RAM free
at startup). The verification found every expert, all 1,615 imported tensors and all 320,001,536
n-gram rows equal to the checkpoint (2026-10-17).

Measured with default options (INT8 KV, one request, the BF16 n-gram table; 2026-10-16/17):

| `infernix_bench` | FP8 |
|---|---:|
| tg512, plain | 43.8-44.4 tok/s |
| pp4096 + tg512, `--spec mtp --draft-tokens 4 --lm-head-draft` (then a per-round length up to 4, now `auto`) (decode) | 43.5-49.3 tok/s |
| the same with `--ngram-draft-tokens 7 --ngram-min-match 4` | 53.8-54.2 tok/s |
| pp4096, `--prefill-chunk 4096` | 690 tok/s |

Decode is bound by the CPU expert engine serving about a third of routed experts (50-60 % hit the
VRAM cache), and prefill by reading ~38 GiB of experts per 4K-token prompt from one drive; the
MTP range follows the unpinned records the RAM free at startup allows (4.2 to 7.4 GiB in those
runs, rising run by run). On 2026-10-12, before the FP8 route work and the unpinned records, the
4-bit-drafter conversion measured tg512 26.4, tg512 with MTP 39.0 and pp4096 449 tok/s.

On the 1M-token perplexity corpus (quick, 4K context, INT8 KV) it scores 3.487 against recipe B's
3.508, with a mean KL divergence of 0.050 from recipe B's distribution (the exact route, which the
drafter does not change).

### NVIDIA FP4-Local checkpoint

Recipe `qwen3_8_flash_next_fp4_local` imports
[nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local),
NVIDIA's quantization-aware distillation of the model, bit-exactly
([design §6.1.2](maintainer/qwen3_8-flash-next-design.md#612-recipe-qwen3_8_flash_next_fp4_local-d)):

- The routed experts keep their NVFP4 codes, their block scales (stored by the checkpoint in a
  lossless compressed encoding, NVFP4-CSF, which the converter restores), their FP32 multipliers
  and their activation scales. By default they run with BF16 activations (W4A16), as NVIDIA serves
  the checkpoint (its serving command sets `VLLM_B12X_MOE_FP4_FORCE_A16=1`);
  `--expert-a4-activations` runs them with 4-bit NVFP4 activations (W4A4) at the activation scales
  NVIDIA calibrated, which changes the output. Only this artifact takes the option: the other
  Flash-Next artifacts refuse it (NVIDIA's W4A4 artifacts choose their precision with
  [`--a16-activations`](#a16-activations) and [`--a8-activations`](#a8-activations)).
- The GDN, attention (indexer included) and shared-expert projections keep their MXFP8 words (E4M3
  codes, one power-of-two scale per 32 weights) and run with BF16 activations (W8A16) on one
  tensor-core route at every width, so the exact route stays request-invariant; the GDN a/b
  projections and the vision attention become their exact BF16 values.
- The vision MLPs and merger keep their NVFP4 words (codes, block scales and multiplier: 0.17 GB
  instead of 0.6 GB of BF16) and run with BF16 activations by the exact W4A16 projection, the
  arithmetic of the experts' default.
- The trained FP32 norms stay FP32; every other tensor keeps its dtype.
- The n-gram table is the checkpoint's NVFP4 table, written to its own 29.1 GB volume (any of the
  [other tables](#n-gram-table-formats) also runs the model).
- The MTP drafter is re-quantized as for the other imports (`q8_g32_fp16` projections, `q4_g64_fp16`
  experts from the experts' exact values), the only weights not held exactly.
- `--screen-heads` adds 2-bit copies of `lm_head` (178.8 MB) and of the proposal head (94.4 MB),
  after every other object; every other tensor is unchanged. Only drafters read them: the
  MTP drafter's draft head with `--lm-head-draft` (decode +1.6 % at MTP 3), and a DSpine2 drafter without a shortlist
  ([design §19.3.30](maintainer/qwen3_8-flash-next-design.md#19330-screened-heads-a-2-bit-screen-of-the-draft-and-lm-heads-2026-10-23-measured-2026-10-25)).
  Replies compute the whole LM head. NVIDIA's NVFP4 Dense8, converted without the screens, gets the LM head's screen fitted at load from its
  8-bit head (178.8 MB) where a DSpine2 drafter reads it.

```text
python -m tools.convert --model <dir>/Qwen3.8-Flash-Next-FP4-Local --recipe qwen3_8_flash_next_fp4_local \
  --components text,vision,mtp --proposal --screen-heads --device cpu --name Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --out <dir>/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.infernix \
  --ngram-out <fast drive>/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram
python -m tools.artifact.rename <dir>/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.infernix \
  Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.infernix --numbered
python -m tools.flash_next.verify_artifact --model <dir>/Qwen3.8-Flash-Next-FP4-Local \
  --artifact <dir>/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-00001-of-0000N.infernix \
  --ngram <fast drive>/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram --ngram-rows all
```

On the 1M-token perplexity corpus (quick, 4K context, BF16 KV, exact route; 2026-10-20) it scores
3.4865 with its default 16-bit expert activations and 3.5024 with `--expert-a4-activations`,
against 3.4854 for the official FP8 artifact and 3.5114 for NVIDIA's NVFP4 Dense8. Its mean KL
divergence from the FP8 artifact's distribution is 0.042 (4-bit activations 0.057, Dense8 0.049).
Speed on the same day (RTX 5090, INT8 KV, n-gram rows read from the volume, one request, three
repetitions): pp8192 3,352 and pp32768 11,299 tok/s (8,387 on the exact route; the
`expert-a4-residual` fast path), tg256 110 plain and 150-162 with MTP; with
`--expert-a4-activations` pp32768 11,985, tg256 135 plain and 216 with MTP. Since 2026-11-02, wide verification rounds give the CPU more of their misses and the
4-bit route's CPU experts quantize and apply SwiGLU in AVX2 (the same bits); with DFlash2 auto and INT8 KV each step
measured faster on its own: the 4-bit route's struct fixture +3.6 % and then +4.2 %, short context +0.3 % and +2.7 %,
after a 16K prompt +0.7 % and +1.9 %, the default route's struct fixture +2.5 % and short context +0.7 %
(Dense8's struct fixture +4.3 %)
([design §19.3.47](maintainer/qwen3_8-flash-next-design.md#19347-fp4-locals-4-bit-route-wide-call-split-vector-cpu-kernels-2026-11-02-same-bits-default)).

**Against NVIDIA's NVFP4 Dense8** (29 December 2026, `1a362f0a2`, RTX 5090 at the stock memory clock). Both ran `infernix-serve` with the [recommended options](#run), DFlash2 and
FP4-Local's n-gram volume, FP4-Local with its default 16-bit expert activations. Seven prompts, four short ones and three agent conversations of 32,000 to 43,000 tokens, sampled replies of up to 500 tokens, the
same seeds, two starts each in mirrored order, `--expert-state off`:

| | NVFP4 Dense8 | FP4-Local |
|---|---:|---:|
| One request, a reply | 173.4 tok/s (172.2, 174.5) | 167.8 (168.9, 166.7) |
| One request, a round | 14.8 ms | 15.5 |
| Two at once, each reply | 100.9 tok/s (101.7, 100.1) | 99.6 (103.1, 95.9) |
| New long prompts | 8,446 and 8,544 tok/s | 8,666 and 8,536 |

FP4-Local is 3 % slower for one request, on short prompts and in the agent conversations alike; two at once and prompts are level. It is a short test: 42 replies for one request and 28 for two in each column, and
the expert cache starts empty, so both are faster in longer use.

Its qualified fast paths (2026-10-21; on by default, `--reproducible` turns them off) are the
request-coupling paths (two-row MTP rounds: two concurrent requests decode 84 -> 126 tok/s with
16-bit and 125 -> 162 with 4-bit expert activations; since 2026-12-08 `mtp-rows`, MTP rounds of two
or more requests, +8-12 % at four on the QAD Dense8 artifact, level at six, at eight 3 % slower
greedy and 3 % faster sampled; free cache resume; preemption), sampled MTP drafts, and
`expert-a4-residual` for long prefills with 16-bit expert activations, on every KV format ([model
quality §6.7](maintainer/model-quality.md#67-fast-path-registry)).
`--fast-path expert-a4-residual-decode` (a candidate, not qualified; timed slower than the default route:
FP4-Local decode -10.8 % in the 2026-10-25 fast-path pass, Dense8 -9 to -10 % in an earlier run) takes the same two
NVFP4 terms in decode and verification calls with 16-bit expert activations, on the GPU and for
CPU-served misses alike (exact sums, so where an expert runs changes no bit). Its exact route is
deterministic and gives each request the same bits alone and with up to eight concurrent requests.

Derivatives that keep FP4-Local's formats and n-gram table convert with the same recipe and bind
FP4-Local's volume with `--ngram-reuse` instead of `--ngram-out`. edp1096's
[Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local](https://huggingface.co/edp1096/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local)
(Huihui's abliteration transferred into 96 MXFP8 projections: each layer's attention or GDN output
projection and its shared expert's down projection) is one: its artifact differs from FP4-Local's in
those 96 objects only, verifies with no mismatch against its checkpoint, and scores 3.4939 on the
quick corpus against FP4-Local's 3.4865 on the same build (BF16 KV, reproducible route; mean KL
from FP4-Local 0.018, top-1 agreement 95.2 %).

### NVIDIA NVFP4-QAD checkpoint

Recipes `qwen3_8_flash_next_nvfp4_qad` (exact) and `qwen3_8_flash_next_nvfp4_qad_dense8` import
nvidia/Qwen3.8-Flash-Next-NVFP4-QAD (on 28 December 2026 its repository was no longer public; I do not know why), NVIDIA's
quantization-aware distillation of its NVFP4 release (100 updates), bit-exactly
([design §6.1.3](maintainer/qwen3_8-flash-next-design.md#613-recipes-qwen3_8_flash_next_nvfp4_qad-e-and-qwen3_8_flash_next_nvfp4_qad_dense8)):

- The routed experts keep their NVFP4 codes, block scales, multipliers and activation scales and run **W4A4**, as
  recipe A's do and as NVIDIA serves this checkpoint.
- The shared experts are NVFP4 too (the earlier Flash-Next checkpoints store them BF16, FP8 or MXFP8). Each is
  stored as one more expert record with its own activation scales, held in VRAM, and runs in the same exact W4A4
  arithmetic inside the routed experts' call.
- The GDN, attention and indexer projections keep their MXFP8 words and run with BF16 activations (W8A16), as
  FP4-Local's; the GDN a/b projections become their exact BF16 values.
- Everything else keeps NVIDIA's BF16. The Dense8 recipe stores the hyper-connection mixers, the PLE projections, the
  final mixer and `lm_head` in `q8_g32_fp16` instead, as recipe B does; the experts and MXFP8 projections are
  unchanged there.
- The n-gram table is recipe A's FP8 table (NVIDIA froze it): bind NVIDIA's FP8 volume with `--ngram-reuse`.
- The MTP drafter is re-quantized as for recipes A and B. NVIDIA did not evaluate MTP on these weights.

```text
python -m tools.convert --model <dir>/Qwen3.8-Flash-Next-NVFP4-QAD --recipe qwen3_8_flash_next_nvfp4_qad \
  --components text,vision,mtp --proposal --screen-heads --device cpu --name Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Infernix \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --out <dir>/Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Infernix.infernix --ngram-reuse <nvme>/qwen3_8_flash_next_nvfp4.ninfer.ngram
python -m tools.artifact.rename <dir>/Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Infernix.infernix \
  Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Infernix.infernix --numbered
python -m tools.flash_next.verify_artifact --model <dir>/Qwen3.8-Flash-Next-NVFP4-QAD \
  --artifact <dir>/Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Infernix-00001-of-0000N.infernix \
  --ngram <nvme>/qwen3_8_flash_next_nvfp4.ninfer.ngram --ngram-rows all
```

The Dense8 artifact takes `--recipe qwen3_8_flash_next_nvfp4_qad_dense8` and the name
`Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Dense8-Infernix`.

Both are published:
[Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Infernix)
and [Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Dense8-Infernix).
Neither repository carries an n-gram volume: run them with NVIDIA's FP8 volume
[`Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram`](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix/blob/main/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram),
whose SHA-256 equals the volume they were converted against.

The exact artifact is 77.7 GB and the Dense8 one 76.5 GB, three parts each; each conversion took 25-33 minutes
(beside a build). `verify_artifact` found all 24,624 expert records (the 48 shared experts among them) and every
imported tensor equal to the checkpoint, only the drafter re-quantized (and Dense8's 293 BF16-class parameters), and
all 320,001,536 n-gram rows equal to NVIDIA's FP8 volume (2026-11-17).

Builds before `eac2b3d8` refuse both artifacts at load ("missing logical parameter text/layers/0/moe/shared/gate",
checked with a build of `main` at `49893d9c`, `windows-2026.11.07-120-g49893d9c`).

**Quality.** On the 1M-token corpus (quick, 4K context, BF16 KV, `--reproducible`; 2026-11-17) the exact artifact
scores 3.4422 and Dense8 3.4385, against 3.5095 for NVIDIA's NVFP4 Dense8 on the same build and 3.5066 for FP4-Local
with `--expert-a4-activations` (the same 4-bit expert arithmetic), lower than both in every domain. With
`--a16-activations` the exact artifact scores 3.4138 (3.4122 on the default route, where `expert-a4-residual` takes its
prefill experts); with `--a8-activations`, which runs on the default route only, 3.4139 (its 8-bit routes and the
`expert-a4-residual` fast path its 16-bit-bank configuration registers; the default arithmetic scores 3.4422 there
too).

Lower perplexity does not make it closer to Qwen's model. In [Basalt's test](https://github.com/jesdga95/basalt/pull/406) against the BF16 release (100 chunks of WikiText-2, in
Basalt) this checkpoint is at a mean KL divergence of 0.083 and NVIDIA's NVFP4 release at 0.062, while its perplexity is below the BF16 model's own (3.15 against 3.27): the
distillation moved it. That is why NVIDIA's NVFP4 Dense8 is the recommended conversion again since 28 December 2026; it also decoded 3 % faster with DFlash2 (below). [FP4-Local](#nvidia-fp4-local-checkpoint) is the one recommended for
quality: measured in Infernix, it is closer to Qwen's FP8 model than Dense8. The distance was
not measured in Infernix. NVIDIA reported task scores level with the BF16 model's.

**Speed** (RTX 5090 on PCIe 5.0 x8, INT8 KV, one request, `infernix_bench --expert-state off`, two interleaved runs
each against FP4-Local in the matching mode, 2026-11-17): MTP auto decode after a 4K prompt 250.8 / 249.4 tok/s
against 253.6 / 253.0 (FP4-Local with `--expert-a4-activations`), 248.4 / 249.0 with `--a16-activations` against
249.0 / 255.9 (FP4-Local's default) and 253.2 / 250.6 with `--a8-activations` against 255.5 / 259.3; Dense8 269.4 /
254.0. DFlash2 auto decode 264.0 / 263.8 against 270.3 / 269.7: QAD's routing sends about 3 % more misses to the CPU in
the same rounds. Prefill is level (pp1024-16384 within 0.5 %, pp8192 3,306-3,334 tok/s on both). Both runs left part of
the experts on the artifact (the exclusive layout with no saved expert state).

Re-measured on `b5242057` (the same settings, three interleaved runs, every n-gram volume on one drive, 2026-11-17
evening). Runs that measured an 8,192-token prefill before the decode test decode about 7 % slower than runs that
did not (the exact artifact's DFlash2: 259.5 against 280.2 tok/s), so compare rows of the same kind only:
- **Drive check** (with the prefill test first): the exact artifact's DFlash2 decode was 259.5 tok/s mean with its FP8
  volume on either drive, since 99 % of its rows came from the host cache. The drive was not behind the gaps above.
- **Exact artifact against FP4-Local** (decode test only): DFlash2 decode 279.8-280.7 against FP4-Local's
  288.0-289.2 tok/s (`--expert-a4-activations`), 2.9 % slower with the same acceptance. Plain decode 118.7 and 118.9
  against 120.0-120.5; a third run at 127.8 took another expert-cache course (475 landings against 671).
- **Dense8 against NVIDIA's NVFP4 Dense8** (with the prefill test first): DFlash2 decode 271.0-272.8 against
  280.1-281.3 tok/s, 3.1 % slower in every run; acceptance 7.53 against 7.63 tokens a round explains part of that.
  The bit-exact artifact's 259.5 under the same workload puts Dense8 4.9 % ahead of it. MTP decode 244.3-258.8 against
  242.8-250.8, 3.5 % faster on average. pp8192 level (3,345-3,373 against 3,368-3,383).

## Run

```text
infernix <artifact>.infernix --ngram-volume <volume>.ngram --kv-dtype int8 --max-context 16384 \
  --prompt "..."
infernix-serve <artifact>.infernix --ngram-volume <volume>.ngram --kv-dtype int8 --max-context 16384
```

- `--kv-dtype` accepts every Infernix KV format: `int8` (recommended), `bf16`, `bf16p`, `fp8`, `nvfp4`,
  `k8v4` and `k4v2`.
  - `bf16p` holds `bf16`'s values exactly in 23 % less KV memory, with `bf16`'s output; a request
    whose KV holds a row it cannot pack fails with an error (the Engine keeps serving).
  - `fp8`, `nvfp4` and `k8v4` measured within noise of `int8` in teacher-forced quality. `nvfp4`
    holds a context in 55 % of `int8`'s KV memory, which leaves more VRAM to the expert cache.
  - `nvfp4`, `k8v4` and `k4v2` keep each sequence's recent and first tokens in INT8; `k4v2` quantizes the older ones
    harder (design §19.3.15).
- **Context.** The model's native context is 262,144 tokens. Long contexts work the same way, but
  their KV cache takes VRAM from the expert cache.
  - Measured on an RTX 5090 at `--max-context 262144`, INT8 KV, with a 245,760-token prompt of code
    and docs:
    - prefill ran at 8.2K tok/s (30 s);
    - decode ran at 73.7 tok/s plain and 87.9 tok/s with MTP, against ~102 and ~132 at 8K;
    - the KV took 3.2 GB, which cut the expert cache from 9,541 to 8,469 frames.
  - At that length `nvfp4` KV decoded 74.2 tok/s, because its smaller KV leaves more frames.
- **Beyond 262,144 tokens: `--rope-yarn-factor F`** (1-4). It enables YaRN on every rotation of
  the model and raises the context ceiling to 262,144 × F (1,048,576 at 4). It does not raise
  `--max-context` itself: set both. Without a factor, a `--max-context` above 262,144 is refused.
  YaRN also changes shorter contexts slightly (design §19.3.18), so use it only when you need the
  length. Retrieval holds up less far than the ceiling. A catalog test asked for the first, middle
  and last of thousands of code records (greedy, INT8 KV). At 470K tokens, all three were right at
  factor 2 and at 4. At 970K tokens and factor 4, the middle one came from a neighbouring record,
  while the engine's block selection and rotations matched their oracles at that length
  (GitHub #22).
- The prefill chunk defaults to 16,384 tokens. The exact route's output measured identical at
  chunks of 1,024, 4,096 and 12,288, and wide chunks prefill long prompts faster at no decode cost
  (Dense8, INT8 KV, RTX 5090, 2026-10-16: 32K prompts 5,570 / 9,640 / 11,210 tok/s at chunks
  1,024 / 4,096 / 16,384, 64K prompts 5,700 / 9,890 / 11,270; tg512 unchanged; 26 fewer expert
  frames of ~8,560). A smaller `--prefill-chunk` only shrinks the prefill workspace. A long
  prompt's prefill workspace is lent from the expert cache (at most three quarters of the frames of
  its largest frame pool; a GGUF import keeps a pool per record size), which also gives its frames to
  the KV pool as contexts grow. Each call borrows what the forward's own plan of that call needs: on
  an RTX 5090 with INT8 KV a 16,384-token FP4-Local call borrows 3.9 GiB (7.6 GiB before
  2026-11-17), and the IQ3_S import's 16,384, cut to 13,440 before, fits. A chunk whose workspace
  the cache cannot lend is cut at startup to the widest one it can (a multiple of 128 tokens), with
  a warning. A prompt whose
  contexts have grown since runs its calls at the widest chunk the cache lends then. Calls of
  different widths can round differently, so the chunk can change a near-tie token.
  `--reproducible` keeps one chunk: the one the cache lends with every lane's context full (a lower
  `--max-context` or `--max-concurrency` leaves it wider), sized as if 3 GiB of VRAM were in use
  before loading, so the same options on the same GPU always get the same chunk. If other programs
  hold more and the cache cannot lend that chunk, a warning names the narrower one this launch uses;
  `--prefill-chunk` at that value pins it on every launch.
- **`--spec dflash2 --draft-model Qwen3.8-Flash-Next-DFlash2-Infernix.infernix --draft-tokens auto`
  (recommended)** drafts with Inco AI's DFlash2 drafter, a separate 776 MB
  companion artifact ([Qwen3.8-Flash-Next-DFlash2-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-DFlash2-Infernix)) that runs beside any Flash-Next
  conversion.
  - Each round drafts a block of seven tokens in one pass. With `auto` it verifies the number of
    them that pays for its verification columns: each draft's acceptance is read from the
    drafter's own probability for it, calibrated per request.
  - One request, 384-token continuations of code and Markdown docs on an RTX 5090 (INT8 KV,
    2026-10-20): Dense8 213 / 204 / 179 / 161 tok/s (code / code sampled at temperature 1 / docs /
    docs sampled) against MTP's 198 / 162 / 164 / 145; IQ3_S 258 / 210 / 183 (code / docs / docs
    sampled) against 233 / 192 / 167.
  - `--draft-tokens N` (1-7) verifies N every round, which on this offloaded model was slower than
    MTP: a verified column costs about a third of a plain round in expert-cache misses.
    `--spec-min-p P` then verifies only the drafts up to the first whose probability is below P
    (0.6 was the best fixed cut, still below `auto` on docs).
  - The drafter takes less VRAM than MTP's: 9,070 cached experts against 8,740 on Dense8 (IQ3_S:
    12,432 against 12,288), plus its 40 MiB context ring per lane.
  - `--lm-head-draft` (the 178 MB proposal head) decodes faster than the full head on every
    conversion measured (2026-10-25, the same workload, one request; two on Dense8 docs): Dense8
    (8-bit head) 1.5 %, FP4-Local (BF16 head, as FP8's and the bit-exact conversion's) 3.0 %, IQ3_S
    1.5 %, each better in every setting. On chat prompts it was not: on 2026-12-13 (the merged lean build, three chat
    prompts, a word problem, Python code and a quadratic, greedy to 512 tokens, A B B A, five repetitions a run) the
    proposal head against the full head decoded 0.8 % slower on Dense8 (+0.2 / -1.4 / -1.3 %), level on FP4-Local
    (-0.01 %: -5.1 / +3.0 / +2.3 %) and 0.6 % slower on IQ3_S (-0.3 / -2.6 / +1.0 %). By the rule fixed before those
    runs (the proposal head only where it is at least level and neither half below 0.995), a start without the option
    drafts DFlash2 from the full head on every conversion, and MTP from the proposal head (+1.6 % at MTP 3);
    `--lm-head-draft` and `--no-lm-head-draft` force one head.
  - Greedy output is the same as without it when one request runs at a time; sampling keeps the
    sampler's distribution. With two or more requests decoding together, rounds decode without
    drafts (as MTP's do without `adaptive-speculation`), except under the default fast path
    `dflash2-pairs`: rounds of two requests share one proposal and verify up to two drafts each (with
    `auto`, the number both requests' calibrated drafts make fastest). It is on by the owner's decision
    ahead of its quality gate; `--no-fast-path dflash2-pairs` or `--reproducible` turns it off.
- `--spec mtp --draft-tokens auto --lm-head-draft` drafts with the model's MTP layer.
  - `auto`: each round drafts the number of tokens, 0 to 7, the request's recent acceptance makes
    worthwhile (down to none on text it predicts poorly). A one-request round of argmax drafts
    (every greedy request; a sampled one unless `sampled-mtp-drafts` draws its drafts) verifies them
    up to the first whose product of binned acceptance rates (the drafter's probabilities, binned)
    falls below the request's threshold, 0.35 falling toward 0.25 as its drafts are accepted more
    often than the table predicts: on Dense8 1.05x on conversational text and flat on structured
    output against the earlier 0.5 probability cut. `--spec-min-p` does not apply here (startup
    refuses it with `auto`).
  - `--draft-tokens N` (1-7): every round drafts N tokens (fewer only near the output limit),
    whatever the acceptance, and verifies every one unless `--spec-min-p P` cuts a one-request
    round of argmax drafts at the first whose probability is below P. (The cumulative cut at MTP-3
    measured 1.04x on conversational text but 0.99x on structured output, every pair worse, so a
    fixed length keeps verifying its drafts.)
  - The drafter's 512 experts (1.34 GB), its workspace and the proposal head (178 MB) stay in
    VRAM, so the expert cache gets about 710 fewer frames.
  - Greedy output is the same as without it when one request runs at a time. For several lanes,
    see `--max-concurrency` below.
- `--spec auto --draft-tokens auto`, the default without `--spec`, chooses between the two: DFlash2 when
  `--draft-model` names its drafter or the drafter's companion artifact is the only one in the model's
  folder, else MTP (startup reports which). `--spec off` decodes plain.
- `--ngram-draft-tokens 7` verifies copy proposals. It works alone or beside MTP; a longer copy
  proposal replaces a round's MTP drafts. On code-editing prompts it accepts most drafts; on prose
  it finds none and costs nothing. In the agentic replay (`bench/agentic_ab`, greedy, seed 42, two
  lanes, 2026-10-18) copy drafts came to under 3 % of the output tokens, and 7/12, 7/4 and 15/12 (drafts /
  minimum match) were level with none on IQ3_S (within 1 %) and no faster on Dense8 or FP8, so the
  recommended commands leave it off. See [ngram copy proposals](ngram.md).
- `--max-concurrency N` (1-8) runs up to N requests at once. Its main gain is a shorter wait for
  requests that would otherwise queue (time to first token): requests that decode together share
  each round's dense weight reads, but their routed experts barely overlap.
  - Speculation (`--spec mtp`, `--ngram-draft-tokens`) depends on how many requests decode
    together:
    - one: with `auto`, the request picks its own draft length, and verifies its drafts only up
      to the first the drafter gives less than 0.5 probability (C = 1 sampled MTP on an RTX 5090:
      138.8 -> 147.2 tok/s, 75.6 -> 81.8 % of drafts accepted; output unchanged, since every draft
      is still verified); with N, it drafts and verifies N;
    - two: both draft the same number of tokens (`auto`: 0-2 chosen from their acceptance; N:
      min(N, 2)), so neither is
      padded to the other's draft. Such a round has at most 6 columns, where concurrent requests
      give the same greedy output as each alone (design §19.3.5). Measured on an RTX 5090 with
      sampled AIME answers: 164.9 tok/s for the pair against 143.8 without drafts (+14.7 %);
    - three or more: by default they draft too (the fast path `mtp-rows`, under its qualified
      fast paths above); without it, as with `--reproducible`, one token per request per round
      without drafts.
  - Each lane takes VRAM from the expert cache: its KV extent (14.6 KB per token of
    `--max-context` with INT8 KV, unless `--kv-capacity` fixes one pool for all lanes) and its
    recurrent state (113 MB), records and workspace. At startup the engine prints the cost per
    lane, as `expert cache: <F> frames of 2.64 MiB at <N> lanes; each lane holds <n> frames (...)`.
    With INT8 KV a lane holds about 130 frames at a 16K context and about 390 at 64K, of roughly
    9,000.
  - A request running alone at `--max-concurrency 2` therefore has a slightly smaller expert
    cache than at 1 (estimated ~0.5 % slower decode at 16K and ~1.5 % at 64K).
  - Prompts that arrive together can prefill their last calls in one call (a prefill group, up to 512 tokens in all,
    without MTP): each prompt's own steps run on its own tokens and each layer's routed experts are served once for
    the group, so the group finishes sooner than its calls one after another (with 128 tokens generated a request,
    2-8 % sooner on QAD Dense8 with the fast path below, 1-3 % on FP4-Local's reproducible route) and the last
    prompt's first token comes earlier, while the
    first prompts' come later than alone
    ([design §19.3.57](maintainer/qwen3_8-flash-next-design.md#19357-prefill-groups-prompts-admitted-together-in-one-call-2026-11-29-candidates-kj-02)).
    Groups form by default only where every prompt keeps its bits (16-bit expert activations on their exact routes:
    the FP8 import, the GGUF imports, FP4-Local and recipe C under `--reproducible`). On the 4-bit-activation
    artifacts (NVIDIA's Dense8 and QAD, recipe A) and under `expert-a4-residual` a group is the `prefill-groups` fast
    path, which couples the grouped prompts: on by default on NVIDIA's QAD Dense8 (and FP4-Local with
    `--expert-a4-activations`, the same kernels), where it was timed faster; elsewhere `--fast-path prefill-groups`
    tries it. `--prefill-groups off` turns groups off on every artifact.
- The engine starts six CPU worker threads for missed experts (up to 16 per layer call). They
  spin while decoding. More
  workers measured slower: the CPU and the PCIe stage share the host's memory bandwidth.
  The GSQ-RCO IQ3_S artifact's CPU route decodes its GGUF blocks before multiplying, so it is
  compute-bound and starts 16 workers instead (decode 98.4 tok/s with six, 103.7 with 16).
  Either way the team leaves four of the process's logical CPUs to the engine, the CUDA runtime
  and the OS: a 16-vCPU host runs 12 workers. With 16 workers on 16 logical CPUs the spinning
  threads starved each other and the IQ3_S decoded 61-87 tok/s, against 189-217 with 8 (the
  startup log notes a reduced team). In a container a CPU limit (`docker run --cpus`, with cgroup v2)
  counts where it is lower: `--cpus 8` runs four workers.
- On Windows the engine opts its process out of power throttling. Windows otherwise slows a
  process it considers in the background (a server whose console is not in front, a job without a
  window) and moves its threads to efficiency cores; a hidden run decoded 37.6 tok/s at 8K throttled
  and 98.7 exempt (design §19.3.19).
- `--vision` enables images and video. The vision tower stays in pinned RAM and borrows expert
  frames only while it encodes (`--vision-offload auto`). A request whose encode the expert cache
  cannot lend frames for while other requests hold them (a long prompt's prefill, a long context's
  KV) waits in the queue; one it cannot lend for even when nothing else runs (many large images
  beside a very long conversation) returns HTTP 400 `media_budget_exceeded`. The server keeps
  serving either way.
- The expert cache fills the VRAM that remains; see [VRAM](#vram).
- **Warm start.** The engine saves the expert cache's state (which experts it holds and how often each
  was used) to `<artifact>.expert-state` when it stops and every 10 minutes between requests. The
  next start loads the highest-ranked experts into half of the expert cache before the first
  request (under a second), so the first few hundred tokens decode faster when the work resembles
  the last session's (measured +24 % plain and +30 % with MTP on a repeated coding prompt), and
  about as fast as a cold start when it does not; the other half stays free to fill quickly. With
  no saved state (a first start, a file of another artifact, or a tool that keeps none:
  `infernix_bench` without `--expert-state`, the scoring tools), the engine seeds the same way from
  a built-in calibrated expert order (NInfer's, ranked over 128 tasks in nine domains), which every
  Qwen3.8-Flash-Next artifact uses (measured against an empty cache on the first request, MTP
  decode: +9 % on a coding prompt, +15 % on a math problem, +56 % with the SSD tier); with a saved
  state, the SSD tier's RAM takes the experts that session never used in the calibrated order too.
  `--expert-state FILE` moves the file; only `--expert-state off` starts with an empty cache and no
  seed, as cold benchmarks need (`infernix_bench --expert-state off` likewise). Output is the same
  either way: where an expert is computed never changes a bit.
- The `infernix-serve` statistics panel's `experts` column shows the expert cache's hit rate over
  the session and the last ten requests. Each Chat Completions and Anthropic response's `timings`
  carries the request's `expert_routed_n` and `expert_hit_n`, and `/metrics` exports the cache's
  frames and its cumulative routed, hit, promotion, landing and CPU-served counts
  ([serving](serving.md#live-metrics)).
- After each request the engine logs two Debug lines (`--log-level debug`): the expert cache's
  hit rate, and the request's n-gram row traffic (`n-gram rows: N requested, H% host-cache hits,
  R NVMe reads, T ms of reads`, and for gated rounds even with `--spec off` `; G gated rounds: R NVMe reads (T ms) behind the gate, the GPU
  waited in W (mean X us)`). The row cache outlives requests, so repeated text hits it, while new
  text reads most of its rows from the volume. Rows missing from that cache are read while the
  GPU starts the round (draft tokens' rows while the verification round starts), so most of that
  read time is hidden.

### Diagnosing slow n-gram reads

For Flash-Next and Qwen4-35B-A3B, run `infernix-serve` with `--log-level debug --log-file infernix.log`.
In plain decode and verification, a warning after a publication taking over 100 ms shows both the
host time to publish the rows and the time spent reading the volume. Those intervals can overlap
GPU work. The request summary reports GPU waits separately.

During gated prefill, plain decode and verification the GPU stops polling for rows after 1 s on
Windows and WSL2 (on Windows half of `TdrDelay`, if the registry sets one), or 120 s elsewhere. The host still waits for the read to return. A GPU timeout reports
`GPU timed out waiting for n-gram rows`, fails the affected requests and clears the prefix cache.
The Engine can serve subsequent requests. If this recurs, try `--ngram-residency ram` when the table
fits alongside the experts. A CUDA error after a driver reset alone cannot identify a slow read.

A long prompt on a drive that is merely slow should not lead there: a prompt call whose reads would take
more than half of that wait at the rate probed at startup (an eighth with part of the experts on the SSD)
reads its rows before the GPU starts it. On Windows that is a 16,384-token call below about 655,000 reads per second
and a 4,096-token call below about 164,000. Such a prompt runs a little slower; its output is the same.

## N-gram table in RAM

`--ngram-residency auto|ram|volume` chooses where the PLE n-gram table lives:

- `volume` reads rows from the NVMe volume on demand, through a host cache of 2^20 rows.
- `ram` reads the whole volume into RAM at startup and never touches the drive again. The GGUF
  import's `IQ4_NL` table takes 27.1 GiB; NVIDIA's FP8 table takes 48.8 GiB. The read uses
  unbuffered 1 GiB requests. Only the CPU reads the table (it copies each round's rows), so it is
  locked in the process's working set rather than page-locked for the GPU: it takes physical RAM but
  none of the page-locking limit Windows sets (about 80 % of RAM), which the experts need. The RAM
  ledger counts it, and startup stops if it does not fit.
- `auto`, the default, takes RAM only when the ledger still holds every routed expert in RAM
  beside the table with 8 GiB of RAM to spare beyond its plan, and the volume otherwise. On a 96 GB
  desktop that means the volume for every import today: the GGUF import's experts and table (46.9 +
  27.1 GiB) would leave too little for the other programs, and recipes A and B (64.5 + 48.8 GiB) do
  not fit.

The startup `RAM plan:` line names the choice (`n-gram table N GiB` in RAM, or `n-gram table read from its
volume`); `--log-level debug` adds `n-gram table: in RAM (N MiB, locked for the CPU)`, or `n-gram table:
read from its volume`, which `auto` follows with `(the RAM ledger keeps the experts resident first)`.
If Windows will not lock the table, a warning says so: it still serves rows, but under memory
pressure part of it may be paged out.
The rows are the same bytes either way, so outputs do not change.

A table read from its volume is timed at startup with up to 16,384 random 4 KiB reads, issued the way
a prompt chunk reads its rows (8 threads with 16 reads in flight each; milliseconds on a fast drive, a
few seconds at most on a slow one), and logged
at debug as `n-gram volume read probe: N reads/s`. A 128K-token prompt reads about 1.27M blocks; a
Samsung 990 PRO and an Optane P5800X both read about 1.1M a second this way and prefilled at the same
speed. Below 200,000 reads per second, where a 100K-token prompt spends 5 s or more reading rows, the
line becomes a warning with that estimate; `--ngram-residency ram` (when the experts fit beside the
table) or a faster drive fixes it. Reads one at a time measure the drive's latency, which the engine
never waits on alone: they put a 990 PRO at 12,000-17,000 a second, which is why earlier builds warned
about healthy drives. The probe never changes where the table lives; its rate also decides which prompt
calls read their rows while the GPU already runs ([diagnosing slow n-gram reads](#diagnosing-slow-n-gram-reads)).

## N-gram table formats

The PLE n-gram table has six volume formats. Five can be an artifact's own table: NVIDIA's FP8 rows
with one scale for the whole table (recipes A-C bind it), the GGUF import's IQ4_NL rows (4.5 bits
per value), the Q8_0 rows of a Q8_0 GGUF or a .basalt pack (8.5 bits per value), the BF16 rows of
Qwen's checkpoint (the FP8 checkpoint's exact artifact binds it) and NVIDIA FP4-Local's NVFP4 rows
(4.5 bits per value: E2M1 codes, an E4M3 scale per 16 values and one FP32 multiplier; the FP4-Local
artifact binds it). The sixth, [BF16 P12](#bf16-p12-n-gram-table), stores the BF16 rows losslessly in
less space and serves only at run time. **Any Qwen3.8-Flash-Next artifact runs with a volume of any
of the six formats**: pass it with `--ngram-volume`. The engine reads the row format from the
volume's header and logs
`n-gram table: <format> rows from <volume> in place of the artifact's <format> table`; the PLE
decodes the FP8, IQ4_NL, Q8_0, NVFP4 or BF16 P12 rows (or takes the BF16 rows as its embedding) as it
does for the artifact's own table. The volumes hold the same table row for row: on 3,002 sampled rows,
the FP8 rows' relative L2 error against the BF16 rows was 2.7 % (median; 3.1 % at the 99th
percentile) and the IQ4_NL rows' 7.6 % (8.7 %), against 142 % for rows shifted by one; on 65,536
sampled rows the NVFP4 rows' was 9.5 % (median; 11.3 % at most), an NVFP4 quantization of Qwen's
table (QAD's joint refinement left no row beyond quantization noise). With the
NVIDIA NVFP4 Dense8 artifact (the 1M-token corpus's quick subset, 4,096-token windows at stride
2,048, INT8 KV; 2026-10-18) the perplexity was 3.5102 with its own FP8 table, 3.5101 with the BF16
table and 3.5140 with the IQ4_NL table.

FP8 rows need the table's scale. An FP8 artifact stores it (`ngram_scale`), so its own volume always
works. For any other artifact the engine reads it from the volume's header, which FP8 volumes record
since 2026-10-18, or, for NVIDIA's published FP8 volume (written before), recognises that file by
the volume id in its header and uses its known scale, so the downloaded file works unchanged. An
FP8 volume with neither serves only its own artifact. NVFP4 rows need the table's FP32 multiplier,
which the NVFP4 volume's header records, so it serves any artifact. Volumes written since 2026-10-19
record their row format in the header (NVFP4 rows have IQ4_NL's 90 bytes); older volumes are read by
their row size.

The FP8 checkpoint's artifact, converted with the BF16 table, is bit-exact to Qwen's checkpoint
only with its own BF16 volume or a BF16 P12 volume packed from it; another table rounds the PLE's
values as that table's artifacts do.

### BF16 n-gram table

A BF16 volume holds the table as Qwen's BF16 checkpoint stores it:

```text
python -m tools.convert.fetch_tensors --repo Qwen/Qwen3.8-Flash-Next --revision <sha> --out <dir> \
  --pattern "model.language_model.layers.*.ple.ple_embedding.*"
python -m tools.flash_next.ngram_bf16 --model <dir> --out <fast drive>/Qwen3.8-Flash-Next-BF16.ngram
python -m tools.flash_next.ngram_bf16 --model <dir> --out <fast drive>/Qwen3.8-Flash-Next-BF16.ngram --verify
infernix-serve <artifact part 1> --ngram-volume <fast drive>/Qwen3.8-Flash-Next-BF16.ngram ...
```

Any checkpoint that carries Qwen's BF16 table unchanged serves as `--model`: UkisAI's Swift 1.5
NVFP4 export keeps it in its `embedding-*.safetensors` files, and all 128 shards are byte-identical to
Qwen/Qwen3.8-Flash-Next's (31 files by SHA256, the other 4 tensors compared byte for byte). Writing
the volume from local shards took 205 s; `--verify` of 1,000,000 sampled rows 215 s.

The table is ~102 GB in the checkpoint and the volume ~109 GB (rows of 320 bytes, 12 per 4 KiB
block, against 52 GB for FP8). A token reads as many 4 KiB blocks as with the FP8 volume, so a drive
with fast random reads serves it as fast; it does not fit in RAM (`--ngram-residency auto` keeps it
on the volume). A persistent prefix cache saved with one table is not restored with the other.
Against the FP8 table the perplexity differs in the fourth decimal (3.5101 against 3.5102, above).

### BF16 P12 n-gram table

A BF16 P12 volume holds the same BF16 values as the BF16 volume, bit for bit, in 256-byte rows instead
of 320 (16 per 4 KiB block instead of 12). Each value keeps its sign and 7 mantissa bits in a byte
and its exponent as a 4-bit offset from the row's base; a value whose exponent lies outside the row's
15-exponent window is stored whole in one of up to four escapes in the row's 16-byte tail. Every row
of Qwen's table fits: 98.4 % need no escape and the rest at most three. The PLE decodes the rows to
their exact BF16 values, so an artifact gives the same output with the BF16 P12 volume as with the
BF16 volume, on every route (NVIDIA NVFP4 Dense8 gave the same tokens with either volume on the
reproducible, default and lossless routes). The volume packed from Qwen's table is published beside
the BF16 volume:

```text
hf download Wallawalla47/Qwen3.8-Flash-Next-FP8-Infernix Qwen3.8-Flash-Next-BF16-P12.ngram --local-dir <fast drive>
```

Its SHA-256 is `70d19c5666a74f44604143aa947c7ac4b6f6fda7ae275463dea31cbbb9ce5abb`. To make it from a
BF16 volume instead and check every row:

```text
python -m tools.flash_next.ngram_p12 --source <fast drive>/Qwen3.8-Flash-Next-BF16.ngram --source-width 160 --census
python -m tools.flash_next.ngram_p12 --source <fast drive>/Qwen3.8-Flash-Next-BF16.ngram --source-width 160 --out <fast drive>/Qwen3.8-Flash-Next-BF16-P12.ngram
python -m tools.flash_next.ngram_p12 --source <fast drive>/Qwen3.8-Flash-Next-BF16.ngram --source-width 160 --out <fast drive>/Qwen3.8-Flash-Next-BF16-P12.ngram --verify --rows all
infernix-serve <artifact part 1> --ngram-volume <fast drive>/Qwen3.8-Flash-Next-BF16-P12.ngram ...
```

`--census` counts the escapes each row needs (the packer refuses a row that needs more than four).
The packed volume's id follows from its source's, so packing one BF16 volume always gives the same
file. From and to Samsung 990 PRO drives, with other jobs running, packing took 29 minutes and
`--verify --rows all` 39. The
volume is 81.9 GB against the BF16 volume's 109.2 GB (FP8: 52.4 GB). A missed row costs one 4 KiB
read whatever the format, so a token reads as many blocks as with the BF16 or FP8 volume (a
7,578-token prompt: 73,289 reads from the BF16 volume, 73,263 from the BF16 P12 one). What changes
is the space: on disk, and in RAM when the whole table is held there (`--ngram-residency`). Decoding
the rows costs the PLE one more kernel launch per call, which did not measurably change speed: NVIDIA
NVFP4 Dense8 with 8,192-token prompts and 256 generated tokens (INT8 KV, rows in the host cache, four
interleaved runs on an RTX 5090, 2026-11-21) decoded 127.0 tok/s with the BF16 P12 volume and 126.7
with the BF16 one and read prompts at 4,856 and 4,807 tok/s; the BF16 volume against itself varied
as much (decode down to 0.973 of itself in one pair). No artifact binds a BF16 P12 table as its own (`--ngram-reuse` refuses one);
pass it at run time.

## Chat template

The conversion above stores [qwen3_8.jinja](../tools/chat_templates/qwen3_8.jinja), the template
Qwen3.8-27B uses; Flash-Next's own template is Qwen3.8-27B's. Among its Infernix changes, it keeps
a System or developer message after the first turn in place, as serving documents (Claude Code's
normal mode sends them), and opens the conversation under either role. Artifacts converted without
it, including the published Flash-Next artifacts, store the checkpoint's template, which raises
"System message must be at the beginning" for a System message after the first turn and
"Unexpected message role." for a developer message at any position.

While it loads a template, Infernix measures what that template actually renders: small probe
conversations decide, separately, whether it accepts a System message after the first turn, a
developer message after the first turn, and a leading developer message. A template that renders
all three keeps every role, and a template that cannot render its own probes is treated as keeping
every role. Detection reads the rendered result rather than the template source, so a reworded or
commented guard changes nothing. One rule is deliberate: `system` is the role these templates use
for instructions themselves, so a template that refuses a system turn at every position is stating
its own rule, and such a request fails as that template asks instead of being rewritten around it.

Where a probe says the active template cannot render a role at its position, `infernix-serve` and
`infernix` lower that turn's role instead of failing: a System or developer message after the
first turn becomes a User message, a leading developer message becomes a System message, and a
leading System message is never touched (so the ordinary single leading System block, the
conversation's prefix-cache anchor, stays byte-identical). The text, the number of turns and their
positions stay as they arrived, only the role changes, so such a request never fails on the
template. Each generation request shows its lowered turns as `instruction_role_lowerings` in the
preparation block of `--request-log-jsonl`; `infernix-serve` says so at info the first time a request
has such a turn (most clients send one leading System message and never do), and both programs list
the roles the loaded template lowers at startup with `--log-level debug`. One consequence to know: a lowered turn counts as a user query for a
template that takes its thinking history from the last user turn, so `preserve_thinking: false` can
then drop earlier `<think>` blocks that `qwen3_8.jinja` keeps. Passing
`--chat-template tools/chat_templates/qwen3_8.jinja` (the file is also in the Windows release
zip's `chat_templates` folder) stays the quality-preferred way to run: it renders every turn under
its real role.

### Claude Code auto mode

Claude Code's auto mode adds requests of its own beside the conversation. Its server-side review
sends a `safeguards` object, which Infernix ignores like any field it does not implement; a
reviewed response that carries no `safeguard_results`, which Infernix never sends, makes Claude
Code classify locally for the rest of that session, so the review costs at most one request per
session and `CLAUDE_CODE_AUTO_MODE_SERVER=0` skips it. Auto mode also puts System turns into the
middle of the conversation, which the role lowering above accepts: Infernix answers those requests
with the turn rendered under the User role instead of refusing them, so the client has no reason
to stop sending them. The classifier works with `--no-thinking`; give it a model with
`CLAUDE_CODE_AUTO_MODE_MODEL`.

## Loop adapter

`--loop-adapter` runs the Looped Qwen3.8-Flash-Next recurrent-depth adapter at runtime (sliderforthewin's merged
release or alesha-pro's, MIT): layers 16-31 run `--loop-passes` times a token (2 by default) through its workspace
entry and cross-pass mixers, with its rank-16 updates of the core's and coda's projections, routers and shared
experts. On the QAD artifacts, whose shared expert lives in the routed expert bank, the adapted visits run it as dense
16-bit-activation projections of the same stored weights. What it computes,
the checks and the measurements are in [Looped Qwen3.8-Flash-Next](looped-qwen.md#looped-qwen38-flash-next).

## LoRA adapters

`--lora FOLDER` applies a Hugging Face PEFT adapter at runtime. It may change the routed experts too, and an expert gives the same
result from VRAM, RAM or the CPU. The modules are [Qwen4-35B-A3B's](lora.md#qwen4-35b-a3b) at this model's sizes, with the
[mixture parts, the head and the embedding](lora.md#mixtures-the-output-head-and-the-embedding). An adapter against refusals is best
used with a gate ([dynamic LoRA](../README.md#dynamic-ablation)).

## Prefix cache

`infernix-serve` reuses prompt prefixes with the hybrid prefix cache (its default;
[spec](maintainer/hybrid-prefix-cache-spec.md#17-qwen4-binding-qwen38-flash-next)). A
conversation's next turn resumes from a snapshot of the model state and prefills only the new
tokens; KV blocks are shared across requests. `infernix` (one request) runs without it.

- **Host RAM.** Snapshots (116 MB each) and KV blocks live in one pinned Host pool,
  `--host-context-mib` (default `auto`: all the RAM the experts, the n-gram table and the rest of the plan
  leave beyond `--ram-free-mib`, at least 1 GiB; a number must be positive and is set aside before the
  experts, which then take what the automatic `--expert-ram-mib` and `--expert-pin-mib` leave). It is pinned at startup and counted in the
  RAM ledger (`prefix cache` in the ledger line that `--log-level debug` prints). `--no-prefix-reuse` turns the cache off and frees
  that RAM for the experts.
- **Snapshots.** Each turn leaves one at the generation opener (the assistant turn's start) and one
  at its end; shared prefixes (the system and tools block, client breakpoints) get one where they
  end. Copying a snapshot to the Host overlaps the next call. The opener costs one small extra
  call per turn (estimated 25-40 ms); a system-block or breakpoint snapshot inside a prefill chunk
  costs one extra chunk call (estimated ~1.3 s), once per distinct prefix.
- **Queue holds.** What each waiting request would resume from is evicted after every other cache
  entry, the request furthest back in the queue first, so parallel agents whose contexts together
  exceed the cache lose whole conversations at the back of the queue instead of every waiting
  request losing part of its own ([spec §9.6](maintainer/hybrid-prefix-cache-spec.md#96-queue-holds)).
  `--no-queue-holds` turns this off.
- **SSD tier (opt-in).** `--ssd-context-gib N --ssd-context-dir DIR` keeps what the Host pool gives up
  (snapshots and their blocks) in an N GiB scratch file on a local SSD and reads it back when a
  conversation returns, instead of recomputing it: with the default 4 GiB-class Host pool a long
  agent conversation (~2.4 GB at 160K tokens) is otherwise pushed out by the next one. It takes no
  RAM beyond the cache's index (and one staging buffer of an image, ~118 MB, for its lossless image
  codec), writes only when the Host pool fills, at most `--ssd-context-gib-per-hour` (default 8 GiB an
  hour), and is removed at exit. Its copies leave out the DFlash2 drafter's context (it refills after
  a restore) ([serving options](serving.md),
  [spec §5.7](maintainer/hybrid-prefix-cache-spec.md#57-ssd-tier-opt-in)).
- **Exactness.** A resumed request computes what the request that left the snapshot computed; it
  may differ from an uncached run where two tokens are near ties. `--no-prefix-reuse` gives
  uncached runs.
- `--prefix-cache-file PATH` saves the Host tier when the server stops and restores it at the next
  start, as for Qwen3.5 ([serving](serving.md)); a file from another artifact, KV format, drafter
  or `infernix-serve` build is ignored and replaced. `--prefix-cache-save-mins N` also saves it
  every N minutes while serving (only when it changed; requests wait while the file is written, a
  few seconds for several GB; the file is replaced only once the new one is complete). Each save
  rewrites the whole file, so a short interval adds a lot of SSD wear: prefer 15-60 minutes.
- Not available for this model: `--device-snapshot-slots`.

## SSD expert tier

When the routed experts do not all fit in RAM, or `--expert-ram-mib N` caps them below the ~64.5 GiB
they need, or Windows cannot page-lock all of them (see [Page-locking limit](#page-locking-limit)),
the experts stay in the artifact: startup pins N MiB (or what the ledger leaves, up to the
page-locking limit) of expert slots and fills all but ~430 of them (kept free for reads and
demotions) before the first request; RAM past the limit holds unpinned records. RAM and VRAM hold different experts: the VRAM warm start takes the top of the saved
ranking of `--expert-state`, and RAM the next ones, then the experts the last session used most,
then the rest spread evenly across the layers. With no saved state, both take the calibrated
order instead (with `--expert-state off`, RAM takes the even spread). The tier's
usage ranking starts from the saved counts, so the best-ranked RAM experts are not the first to
be replaced. A VRAM eviction of an expert worth keeping copies it back into RAM.
A round that routes an expert in neither VRAM nor RAM reads it from the artifact while the layer's
other experts compute: decode and verification hand it to the CPU expert engine, prefill copies it
from the read as soon as it lands. Read experts that rank above the coldest RAM expert replace it.
Records that follow each other in the artifact are read as one request (the startup fill up to
32 MiB, a prefill's fetched experts up to 12 MiB), which the drive serves faster than one request
per expert. Outputs are the same bits as with every expert in RAM; only speed changes, with the share of routed
experts read from disk. The tier needs at least 2.6 GiB (1,024 slots). A read that fails fails the
requests running in that round with an error and the server keeps serving; queued requests wait as
usual, and the prefix cache is emptied (the failed round may have published state it never
computed). If the tier's read thread or the CPU expert service itself stops, every later round
would fail too, so the server stops with that cause. A round waits for either while it shows signs
of life, and fails only when one has been silent for 10 s ("the CPU expert service stopped
answering" or "the SSD expert tier's read agent stopped answering"); until 2026-10-17 that was 1 s,
which RAM pressure alone could exceed (FP8 runs at the default headroom failed 8 times in 34).

**Compressed expert scales (`--expert-csf`, default off).** The RAM copies of the NVFP4 routed experts keep their block scales as CSF records: per row group, 16 row bases and a 4-bit offset per block scale, with the rare scales outside a base's window stored apart. Records shrink to 0.947-0.949 of their bytes (about 3 GiB less on Dense8 and FP4-Local), every copy to VRAM and the prefill stream move the compressed bytes and expand them on the GPU, and the CPU computes on them directly; the output bits are the same. On an RTX 5090 (2026-11-09, default RAM layout): prompts of 1,024-4,096 tokens 0.8-4.3 % faster, decode 1.4-2.1 % slower on Dense8 and FP4-Local, because the CPU decodes the scales of the experts it serves. With the SSD tier it does not fit more experts into RAM (Dense8 at `--expert-ram-mib 32870` holds 12,003 with or without it), and the turns described under the stripe below were level (prefill 0.997-1.005x).

**Expert RAM layout (`--expert-ram-layout exclusive|full`, default `exclusive`).** When VRAM cannot hold
every routed expert, `exclusive` keeps in RAM only the experts VRAM does not hold, plus copies of the ones a
prefill borrows from VRAM and the KV cache's growth may take, and the tier serves them; `full` keeps a RAM
copy of every expert whenever RAM allows it (the banks above). On an RTX 5090 at 16K the experts' RAM plan
is 42.4 against 48.0 GiB on the IQ3_S import and 60.3 against 64.4 GiB on Dense8 (resident 47.4 against
51.9 and 67.2 against 70.3 GiB). A VRAM eviction of an expert without a RAM copy reads its record back
from the artifact into RAM (it stays readable in VRAM until the read lands), or copies it over the link
when that read would land more than 4 ms late (a slower drive); RAM drops the copies of the most-used
VRAM experts first, so such evictions are few. Outputs are the same bits in both layouts. Speed
(2026-10-29): decode within run-to-run spread of `full` on IQ3_S and Dense8 (16K steady state, the struct
fixture, also with the artifact read at 800 MB/s), the community suite 0.993x; a 16K prefill equal on
IQ3_S (6,832-6,833 against 6,787-6,809 tok/s) and on Dense8.
`--expert-ram-mib N` overrides either with an explicit cap.

**A second drive (`--expert-stripe FILE`).** One drive bounds the tier's reads, most of all in
prefill, which reads every expert missing from RAM (about 38 GiB for a 4K-token prompt with the FP8
artifact). An expert stripe holds the tail of every expert record on another drive; the tier then
reads each record's head from the artifact and its tail from the stripe at the same time, at the
same queue depth on each drive. The artifact is unchanged and keeps every record whole, so the
stripe costs a copy of the tails only (by default half the experts: 56 GiB for the FP8 artifact).
The stripe names its artifact, which refuses any other. Write it once, on a drive other than the
artifact's (and the n-gram volume's), and check it against the artifact:

```text
python -m tools.flash_next.expert_stripe <artifact part 1> D:\stripes\<model>.stripe
python -m tools.flash_next.expert_stripe <artifact part 1> D:\stripes\<model>.stripe --verify
infernix-serve <artifact part 1> --expert-stripe D:\stripes\<model>.stripe ...
```

`--tail-fraction F` (default 0.5) moves more of each record to a faster second drive. Records then
are read in two parts each, never as runs of neighbouring records. With every expert in RAM the
stripe is not used. Outputs are the same bits with or without it. On an RTX 5090 (2026-12-03,
`--expert-ram-mib 32870`, a 1 GiB Host tier, the artifact on one Samsung 990 PRO and the stripe on
another; one conversation from 30K tokens, turns of 3,100-4,400 new tokens, two runs an arm), the
stripe prefilled the turns 19-26 % faster on Dense8 (2.99-3.07 to 2.22-2.48 s) and 20-27 % faster on
FP4-Local (3.12-3.25 to 2.33-2.50 s), with the same SSD reads; the 30K opening prompt was 3-5 % faster.

**Expert RAM against the Host tier.** When the experts do not all fit, an explicit
`--host-context-mib` is set aside before the experts, while `auto` takes what they leave (at least
1 GiB). In the same setup, 4 GiB more of expert RAM (32 to 36 GiB, 1,549 more experts in RAM)
prefilled the turns 9-17 % faster, about 0.11 s a turn for each GiB. A larger Host tier instead keeps
more conversations and longer ones resumable (one conversation of about 65K tokens fills 1 GiB), so
weigh the two by how many conversations you return to; only the expert side was measured here.

The tier and the n-gram volume read with unbuffered, 4 KiB-aligned I/O. On ZFS (NInfer #404) a
dataset's `recordsize` (128 KiB by default) is the unit the filesystem reads, so each small read
can cost a whole record; keeping the artifact and the `.ngram` volume on a dataset with
`recordsize=16K` or less avoids that (not measured here; Windows NTFS is unaffected).

### Page-locking limit

The GPU reads RAM experts only from page-locked (pinned) memory, and Windows page-locks at most
the adapter's shared system memory for it: on an RTX 5090 with 95.8 GiB of RAM page-locking stopped
at 76.0 GiB of a reported 76.6 GiB (80 % of RAM there; many machines report half of RAM). WSL2
inherits the limit from the Windows driver. The RAM ledger reads that size and its current use at
startup (through DXGI on Windows, DXCore under WSL2) and keeps 1 GiB below it. Every other pin
comes first (the embedding, the prefix cache's Host tier, the Program's buffers); the experts pin
what is left, and their RAM beyond it holds **unpinned records**:

- The RAM the experts get does not change: a 96 GB machine with a half-of-RAM limit still holds
  every expert in RAM (the SSD tier with nothing on disk), a 64 GB machine the same experts as
  without the limit.
- Unpinned records are ordinary memory kept resident (a raised minimum working set and
  `VirtualLock`), filled at startup with the experts ranked after the slots' (none of them in VRAM)
  and never replaced; the slots keep adapting.
- Decode and verification hand an unpinned expert to the CPU expert engine, which reads it in
  place (as fast as from pinned memory). A prefill streams it two layers ahead like a pinned one,
  through pinned bounce slots that the CPU fills first (four parts, each a layer's unpinned share of its 512 experts, 64-256 records: 2.2 GiB with 40 % of the experts unpinned); past that
  a layer's call copies it into a pinned ring slot instead of reading it from disk. A VRAM
  promotion stages it through 32 more bounce slots. The bounce slots come out of the pinned
  share. Each bounced copy crosses RAM three times, so these paths reach about a third of the RAM
  bandwidth (~25-30 GB/s with two DDR5 channels), below a PCIe 5.0 x16 link: pinned experts stay
  faster for prefill, which is why the coldest experts are the unpinned ones. Outputs are the same
  bits.
- If Windows refuses a slot chunk anyway (another program pinned memory meanwhile), the tier gives
  back enough for the prefix cache and the Program's buffers, and the slots it lost become unpinned
  records; a warning says so.
- `--expert-pin-mib N` page-locks at most N MiB of the experts' RAM (the rest unpinned), for
  example to leave shared GPU memory to other programs.

The info line at startup names the split (`… page-locked for the GPU and … kept in RAM for the
CPU`), and the tier's line counts the unpinned records.

## VRAM

At startup the engine reads the GPU's free memory, the Windows video-memory budget of the process
and whether the GPU drives a display (DXGI outputs, then NVML). The expert cache takes

`min(free - fixed - headroom, budget - fixed - 64 MiB) - reserve`

where `fixed` is the dense weights plus the KV cache, workspaces and staging, `reserve` is 128 MiB
for the CUDA graphs the engine captures later (the elastic KV cache below gives frames back when they
take more), and `headroom` is `--vram-headroom-mib`: by default 512 MiB when the GPU drives a display
(or cannot tell) and 256 MiB when it does not. The frames are mapped in 64 MiB chunks, so the count leaves out
one chunk's worth per frame size. The console shows a one-line summary (`VRAM: model …, KV cache …, expert
cache …`); `--log-level debug` adds the full ledger, for example (FP4-Local with `--vram-headroom-mib 128`
and `--vram-past-budget`):

```text
VRAM ledger: 32579 MiB card, no display, 758 in use before loading (640 MiB past the OS budget); dense weights
6302 MiB, KV 168 (grows to 6721 from the expert cache), workspace 324, expert staging 168, state and io 395,
expert tables 30; reserve 128 (70 graphs); headroom 128 (set); expert frames 9124 (23.49 GiB); 203 free after
startup
```

- **Before reading the weights**, the engine checks that the fixed allocations fit; if they do not,
  it stops with the largest terms and what to lower (`--max-context`, `--max-concurrency`,
  `--prefill-chunk`, `--kv-dtype int8`). Below 2,048 expert frames it warns that decode will be slow.
- **No silent spill.** On Windows the driver can place an allocation that does not fit in shared
  system memory without an error, which slows everything down. The engine checks every startup
  allocation: dense weights or fixed buffers that spilled stop startup; expert frames that spilled
  are given back once and the cache starts smaller. On Windows and under WSL2 an expert-frame chunk
  counts as spilled only when this process's own device-memory use did not rise by it, so a budget
  Windows moves during the step (as on a GPU that drives a display) is not taken for a spill;
  elsewhere the drop in free VRAM decides. The error prints the readings it
  compared, and with `--log-level debug` the expert frames' warning is followed by them: free VRAM,
  the OS budget, this process's device and shared system memory use, and NVML's free memory. Setting the
  NVIDIA Control Panel's *CUDA - Sysmem Fallback Policy* to *Prefer No Sysmem Fallback* for the
  Infernix executables makes such an allocation fail instead (optional).
- **Other programs' VRAM.** On Windows the per-process budget and free VRAM can leave out memory
  another program holds (on an RTX 5090 they ignored another process's 3 GiB), so the cache can be
  sized as if the card were empty. As it grows into that memory,
  Windows lowers the budget; the engine reads free VRAM before each 64 MiB chunk and stops once the next
  chunk would not leave the headroom and reserve, logging `free VRAM went while the expert cache grew
  … starts with N of M frames`. With another process holding 3 GiB on an RTX 5090 the cache started
  about 3 GiB short of its plan, as it should; before the check, the grow mapped past the lowered budget
  and warned that a chunk was placed in system memory. With `--log-level debug` the sizing and ledger
  lines also give NVML's figures for the whole card, which do count other programs.
- **At runtime** the cache follows free VRAM. When another program (a browser, a game, the
  desktop) takes memory and free VRAM falls below half the headroom, the cache gives back the
  least valuable experts at the next round boundary, or at once when idle, and logs it; it grows
  back 30 s after the memory is released. Decode is slower while the cache is smaller, and a
  warning is logged if it falls below a quarter of its startup size.
- **The KV cache is elastic.**
  - Startup backs only its first 4,096 tokens; the ledger shows `KV 168 (grows to 6721 from the
    expert cache)`.
  - A request that needs more KV takes the memory from the expert cache when it is admitted, and
    gives it back when it ends.
  - Cached prefix blocks that also have a host copy return their memory after 60 s with no request
    running; a later match restores them from host RAM.
  - A long `--max-context` therefore costs expert frames only while long contexts are in use. On
    an RTX 5090 at `--max-context 262144`: 9,299 frames instead of 8,197, and plain decode 109.6
    instead of 103.5 tok/s.
- **`--vram-past-budget`** (Windows) also sizes the expert cache into VRAM that the Windows
  per-process budget withholds.
  - On an RTX 5090 the budget is 31,419 MiB against 32,187 MiB of physical memory less the driver's
    reserve. A further 640 MiB allocates and runs at full VRAM speed: about 240 more expert frames.
  - The engine measures this allowance at startup: physical memory less the reserve, less the
    budget, less a 128 MiB margin. It reports it in the ledger (`… in use before loading (640 MiB
    past the OS budget)`).
  - It never takes other programs' memory: free VRAM is at most what NVML finds free over every
    process, at startup and later (until 2026-11-20 the allowance could count the desktop's and other
    programs' VRAM as free, about 70-170 MiB on a headless RTX 5090).
  - If Windows lowers the budget later, or another program takes VRAM, the cache shrinks by the same
    amount.
  - The cost: memory past the budget may be moved to system memory if another program needs VRAM,
    which slows decode until the cache shrinks. It is off by default.
  - Measured on an RTX 5090 (2026-10-30, greedy 500-token decodes, three runs a side,
    `--vram-headroom-mib 128`): FP4-Local 9,023 frames against 8,780, single-lane decode 142.7
    against 139.4 tok/s and two-lane 204.4 against 197.4 tok/s; Ornith-1.5-122B 4,924 experts
    against 4,797, 73.4 against 71.4 and 84.4 against 82.0 tok/s.
- With more than one CUDA device visible (Windows), free VRAM is read as the Windows budget less this
  process's usage: there CUDA's own free figure stopped following allocations, so the cache would size
  to almost nothing. `CUDA_VISIBLE_DEVICES` naming one device restores the single-device reading.
- <a id="expert-tail-skip"></a>**`--expert-tail-skip R`** (approximate, off by default) trades
  quality for decode speed. Each token routes 10 experts, ranked by router weight (rank 0 the
  largest). In a decode or verification round, an expert missing from VRAM that every token of the
  round routes at rank `R` or lower (`1..9`) is neither copied nor computed: it adds zero, and the
  other experts keep the weights the router gave them (no renormalisation).
  - It saves the PCIe copies and CPU work of those misses, so it helps most when many experts miss
    VRAM (the SSD tier, small cards); with every expert in VRAM it changes nothing.
  - The output changes and is slightly worse, and it depends on which experts the cache holds at
    the time, so it is neither the exact route nor request-invariant (`--reproducible` refuses
    it, and the load summary reports the Engine as not request-invariant). Prefill, forced and scored
    tokens are unchanged, and a skipped expert still counts as routed for the cache, so it can be
    promoted.
  - Experts that a round routes from more than 8 tokens are always computed.
  - Measured (2026-10-18, RTX 5090 on PCIe 5.0 x8, INT8 KV, `infernix_bench` pp2048 + tg512, MTP
    `auto`, two runs per arm alternating; each arm decodes its own text): rank 7 took Dense8 from
    155 to 207 tok/s (+33 %), FP8 from 47 to 61 (+28 %) and IQ3_S from 210 to 234 (+12 %), every run
    ahead; rank 9 on FP8 changed nothing beyond spread (+0.4 %). Rank 7 was gated before the
    option was built, on an IQ3_S prototype (INT8 KV, MTP decode, 256 segments, 2026-10-16): TV
    excess bound 4.26e-3 against 4e-3, top-1 0.75 against 0.5 points, p99.9 KL ratio 1.41 against
    1.25. The option as built has not been gated again.
  - Strata turns the same rule on by default at rank 7 (`STRATA_ROUTE_TAIL_SKIP=7`, single-request
    windows; it reports KL 0.003-0.006 and +10-20 % decode on 12-16 GB cards). Rank 7 failed
    Infernix's fast-path decode gate (model-quality §6; [design §19.3](maintainer/qwen3_8-flash-next-design.md)),
    which is why it is an option rather than a fast path. 9 skips least, 1 most.
- <a id="a8-activations"></a>**`--a8-activations`** (approximate, off by default) runs calls with 8-bit
  activations where that is faster, as llama.cpp, Strata and Basalt do.
  - Decode and verification calls: each 32 values of an activation become int8 codes with one FP32
    scale, and each slice's dot is one 8-bit sum instead of the exact route's 16-bit arithmetic. It
    covers a GGUF import's dense projections in calls of up to 31 columns, and the routed experts (GGUF
    blocks, and the NVFP4 W4A16 experts of the uncensored and FP4-Local artifacts) in calls of up to 128
    columns with the misses the CPU computes for them (bit for bit the GPU's, so where an expert is
    computed still changes nothing).
  - Prefill calls: a GGUF import's dense projections in calls of 32 or more columns and the same routed
    experts in calls of more than 128 columns take the same codes and slice scales on 8-bit tensor cores
    (ahead of `ggml-bf16-prefill`'s BF16 tiles and of `expert-a4-residual`'s A4 terms), and FP4-Local's
    MXFP8 dense projections take two E4M3 terms per 32 activation values (`fp8-a8-pair-block32`'s route,
    in place of `f16-accumulate-prefill`). Recipe C's FP8 dense projections take those two terms in
    prefill by default already.
  - Recipes A and B (Dense8) and the NVFP4-QAD artifacts: NVIDIA's W4A4 experts load as 16-bit banks (as with
    `--a16-activations`) and take the 8-bit route in place of their 4-bit one, and the engine warns at launch that
    the default follows NVIDIA's specification. The NVFP4-QAD artifacts' shared experts take the same route as their
    routed experts (they run as the routed call's last job), and their MXFP8 projections take the prefill pair above.
  - On a GGUF import (IQ3_S) it also changes weights at load and scheduling (2026-11-01): the BF16
    hyper-connection matrices become 8-bit (`q8_g32_fp16`), the hyper-connection mix and the GDN gated norm write
    the next projection's 8-bit codes themselves, the CPU team takes 24 workers, the side streams yield to the
    resident expert pass, and the shared expert runs beside the router. No weight goes below 8 bits. Measured
    2026-11-01 (RTX 5090, IQ3_S, DFlash2 auto, INT8 KV, one request, 8,448 context; Basalt's own bench prompts as
    token ids: `conv`, 1,200 tokens at temperature 0.6, and `struct`, greedy to EOS; against the 2026-10-31 build
    in the same block): `conv` 11.37 → 10.08 ms a round, 236.7 → 263.7 tok/s; `struct` 15.33 → 14.05 ms,
    507.3 → 557.7 tok/s. Basalt measured 7.9-9.0 and 12.0 ms a window on the same prompts (288-334 and 618-622
    tok/s), so it is still faster. The default route's output and speed are unchanged.
  - Every other call keeps its route: the Q8, FP8 and BF16 dense projections (a GGUF import's as above) and heads
    in decode (their 8-bit routes were slower than the exact ones and were removed), the MTP drafter's experts, FP4-Local's
    experts under `--expert-a4-activations`, and block-FP8 experts (with expert-a4-residual-decode on, the
    W4A16 experts keep its two A4 terms in decode and their exact or A4 wide routes in prefill).
  - The output changes; `--reproducible` and `--lossless` refuse it, as does an artifact with none of
    these routes (the official FP8 artifact).
  - Measured 2026-10-27 (decode, RTX 5090): IQ3_S +15.8 % after a 16K prompt and +14.1 % in the A/B;
    FP4-Local +2.5 % and the uncensored NVFP4 +1.5 % with the since-removed dense routes still on. None
    is quality-tested yet ([design §19.3.31](maintainer/qwen3_8-flash-next-design.md)).
  - Measured 2026-10-31 (RTX 5090, INT8 KV, DFlash2 auto, one request, 1,024 output tokens; the README
    benchmark's prompts): IQ3_S reaches the first token 7 % sooner at 8K, 23 % at 128K and 22 % at
    250K (13.99 against 18.10 s at 128K) and decodes level at 8K, 5 % faster at 128K and 11 % at 250K.
    Dense8 runs 4 %, 7 % and 1 % more decode rounds a second at 8K, 128K and 250K (output 9 %, 13 % and
    36 % faster, partly from different text), but its 16-bit-bank prefill reads 128K and 250K prompts
    28 % slower than its 4-bit route (15.53 against 12.16 s at 128K). In the agentic replay (three seeds)
    it decodes 5.8 % faster and reads uncached prompts 15.7 % slower, the same wall time.
  - Plain decode, measured 2026-12-03 (QAD Dense8, `infernix_bench --spec off`, INT8 KV, 256 tokens after
    2K / 32K / 128K-token prompts, A B B A): 4-bit default 151.8-152.5 / 138.4-138.6 / 124.1-125.6 tok/s,
    `--a8-activations` 140.2-144.9 / 121.0-133.8 / 119.2-127.5 (0.94x / 0.92x / 0.99x, with a run-to-run spread of
    3-11 % against the default's 0.1-1.2 %), prefill 0.69-0.88x. The rounds-a-second lead above comes from
    drafted rounds; a plain decode step is not faster with 8-bit activations.
- <a id="a16-activations"></a>**`--a16-activations`** (off by default) runs NVIDIA's W4A4 experts
  (recipes A and B, Dense8, and the NVFP4-QAD artifacts, whose shared experts follow) with 16-bit activations: the
  stored NVFP4 codes, block scales and multipliers on the weight-only banks' exact arithmetic (design §16.2.1), the
  activation scales left unread. On the NVFP4-QAD artifacts, FP4-Local and the
  weight-only exports prompts then take the experts' inputs as three 4-bit terms (`expert-a4-residual-3`, 16-bit class) where the default of the latter two takes two. The output changes, and the engine warns at launch. Measured 2026-10-31 on Dense8 (as above):
  5 %, 6 % and 2 % more decode rounds a second than the 4-bit route at 8K, 128K and 250K (the 16-bit
  banks' tensor-core narrow kernels), the first token level at 8K but 38 % and 37 % later at 128K and
  250K (16.73 against 12.16 s at 128K), since only the 4-bit route reads the prompt on FP4 tensor cores.   `--expert-a4-activations`, `--a8-activations` and `--lossless` refuse it.
- On a system without CUDA virtual memory management the cache cannot resize: the headroom with a
  display is then 1 GiB, and a warning names the headroom to set when free VRAM runs short.
- `--kv-capacity auto` means `--max-context` x `--max-concurrency`, the same as omitting it.

## Performance

RTX 5090 on PCIe Gen5 x8, i9-13900K, DDR5-5800, recipe B, INT8 KV, one request. The expert cache
warms up over the first few hundred tokens of a session.

The speed figures in this guide were measured before 2026-10-07 on an artifact converted from
`RadixArk/Qwen3.8-Flash-Next-NVFP4` instead of NVIDIA's checkpoint. Re-measured on NVIDIA's, the
README's context-length decode came out 1.6-4.1 % lower and the agentic replay level; the
[engine comparisons](performance/engine-comparison.md#qwen38-flash-next-nvfp4-infernix-vs-strata-and-basalt) are the current figures.
Recipe A (bit-exact) decodes about 18 % slower than recipe B and reaches the first token 6-8 %
later at 8K, level from 128K (the bit-exact
[model card's performance table](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix#performance)).

| Workload | tok/s |
|---|---:|
| `infernix_bench` tg512, `--spec mtp --draft-tokens 4 --lm-head-draft` (then a per-round length up to 4, now `auto`) (warm cache) | ~134 |
| `infernix_bench` tg512, plain decode (warm cache) | ~87 |
| Single CLI request, cold cache, plain: code rewrite / prose story | ~66 / ~65 |
| Single CLI request, cold cache, MTP: code rewrite / prose story | ~84 / ~67 |
| Prompt, 4,096 tokens, `--prefill-chunk 4096` | ~670-690 |
| Prompt, 4,096 tokens, `--prefill-chunk 1024` (the default then) | ~410 |

tg512 generates its own greedy text, so it moves with any change in rounding. Its current text
has a lower expert hit rate (88 % against 93 %) than before the last kernel change, which is
why it reads ~139 / ~90 in earlier notes. On a prompt whose text stayed identical, that change
was faster (design §19.2).

MTP accepts most drafts on code and other predictable text, and fewer on free prose. The draft
length follows the measured acceptance, so prose mostly drafts one token and stays at least as
fast as plain decode (design §19.2).

**Quality.** Teacher-forced perplexity over three frozen texts (2,557 positions, INT8 KV): recipe
B 4.654 and recipe A 4.666 (2026-10-08 kernels; recipe B measured 4.664 before them). For comparison, Strata 0.1.40 with UD-Q4_K_XL and INT8 KV gives 4.844 on the same token ids
(−0.038 ± 0.011 nats for Infernix; level on code and documents, better on chat).
