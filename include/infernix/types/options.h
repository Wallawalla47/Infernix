#pragma once

// EngineOptions and the option groups in it. A part of infernix/types.h.

#include "infernix/kv_format.h"
#include "infernix/types/basic.h"
#include "infernix/types/cancellation.h"
#include "infernix/types/choices.h"
#include "infernix/types/diagnostics.h"
#include "infernix/types/fast_path.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace infernix {

struct SpeculativeOptions {
    SpeculativeBackend backend = SpeculativeBackend::None;
    // --spec auto (backend None until the Engine resolves it; requires draft_tokens_auto and no
    // draft_min_p): startup chooses, among the drafters the artifact can run, the one measured fastest
    // overall: Qwen3.8-Flash-Next DFlash2 with a draft_model, else MTP; Inkling 2 DFlash2 with a
    // draft_model, else its bundled DSpark, else the one DFlash2 companion beside the artifact; a
    // Qwen3.5-family artifact with offloaded experts MTP; any other Qwen3.5-family artifact DFlash2,
    // then MTP, then DFlash, as bundled. Without one the Engine decodes plain. Engine::options() then
    // reports false and the chosen backend.
    bool backend_auto = false;
    // Startup-fixed K: MTP 1..7 (Qwen3.5/3.6 1..5); DFlash and DFlash2 1..15 (query width K+1).
    // With draft_tokens_auto it is the most a round may draft; 0 there takes the model's most
    // (Qwen3.8-Flash-Next 7, Qwen3.5/3.6 5), which Engine::options() reports.
    std::uint32_t draft_tokens = 0;
    // MTP (--draft-tokens auto): each round chooses its draft length, 0..draft_tokens, from the
    // request's learned acceptance; Qwen3.8-Flash-Next's one-row rounds also verify only the drafts
    // before their cumulative acceptance cut. DFlash and DFlash2: each all-neural round proposes the whole
    // block of draft_tokens and verifies as many as the drafts' calibrated probabilities make
    // fastest. On Qwen3.5/3.6 these are the adaptive-mtp and adaptive-dflash fast paths; where
    // they do not run, startup makes it the configuration's fastest fixed length (Engine::options()
    // then reports false and that length). False: every round drafts and verifies draft_tokens
    // (fewer only near the output limit; draft_min_p defaults to 0).
    bool draft_tokens_auto = false;
    ProposalHead proposal_head = ProposalHead::Auto;
    // Qwen3.8-Flash-Next and Inkling 2 DFlash2 (--draft-model): the companion artifact holding the
    // drafter (tools.convert --components dflash2), loaded beside the main artifact (Inkling 2 then
    // loads no DSpark). Qwen3.5/3.6 artifacts bundle their DFlash and DFlash2 drafters and refuse it
    // for those. DSpine (Qwen3.5 family): the standalone drafter artifact (component dspine), which
    // --spec dspine requires.
    std::filesystem::path draft_model;
    // Optional target-verified copy proposals with MTP, DFlash or DFlash2.
    // Zero disables the proposer; enabled draft width is 1..63 (Muse Glimmer 1.5: 1..127) and minimum match 4..64.
    std::uint32_t ngram_draft_tokens = 0;
    std::uint32_t ngram_min_match    = 12;
    // Copy proposals of rounds of several requests hold at most this many drafts (0: up to
    // ngram_draft_tokens); --ngram-draft-tokens auto sets it where a wide copy costs a batch's other
    // rows more than it saves. Qwen3.5 family only.
    std::uint32_t ngram_batch_draft_tokens = 0;
    // --ngram-draft-tokens was given, 0 included. Without it --spec auto chooses a window as auto does, beside
    // DFlash2 and Mistral 5 Nano's MTP (Muse Glimmer: on one to four lanes).
    bool ngram_draft_tokens_set = false;
    // --ngram-draft-tokens auto (every family but Inkling 2): startup sets ngram_draft_tokens,
    // and ngram_min_match where it holds the default, to the configuration's measured copy window and minimum match for its
    // drafter, or 0 (no copies) where none was measured faster, including wherever speculation is
    // fixed (every round would verify the n-gram window). Engine::options() then reports false and
    // the resolved values.
    bool ngram_draft_tokens_auto = false;
    // --spec-min-p (MTP, Qwen3.8-Flash-Next DFlash2): a one-row round verifies its drafts up to the
    // first whose drafter probability is below this value; 0 verifies every draft. In [0, 1]; unset
    // is 0. Qwen3.8-Flash-Next MTP takes it with a fixed draft length only (with draft_tokens_auto its
    // argmax chains stop at a cumulative acceptance cut, and startup refuses it); other backends
    // refuse it.
    std::optional<float> draft_min_p;
    // DFlash2, DFlash or MTP tree verification by batch size: entry c-1 is the column count (anchor
    // included, draft_tokens+2..32) a neural round of c rows verifies per row as a draft tree built
    // from the drafter's candidates (DFlash2's lattice, DFlash's most probable tokens per
    // position, leaves beside MTP's sampled drafts); zero keeps that batch size on chain
    // verification. All zero disables trees.
    std::array<std::uint32_t, kMaximumConcurrency> draft_tree_nodes{};
    // Automatic tree verification (draft_tree_nodes all zero): each all-neural round
    // verifies a chain or one of draft_tree_auto_widths, whichever measured round time and
    // same-text acceptance favour at its batch size and context length. A target whose GDN input
    // projections cannot verify trees resolves this to false (chain verification).
    bool draft_tree_auto = false;
    // Chains also where automatic draft lengths would verify trees by themselves (Qwen3.8-27B NVFP4 with DFlash2): a table of
    // zeros asked for by name.
    bool draft_trees_off = false;
    // Most root-to-leaf paths a tree row may hold, 2..8 (neural and n-gram trees alike).
    std::uint32_t draft_tree_paths = 8;
    // N-gram trees (docs/maintainer/tree-verification.md, "N-gram trees"): the columns, anchor
    // included, of a copy round whose copy sources continue differently within the tree's depth. Such a
    // row verifies the best source's copy as its main chain (at most min(15, N-2) drafts deep) and the
    // other sources' continuations as branches of one tree; every draft is a deterministic proposal, so
    // greedy rows emit the target's argmax continuation and sampled rows its processed distribution.
    // 0 (the default) keeps copy rounds on chain verification; enabled 4..32 (Qwen3.8-Flash-Next 4..16).
    // Requires ngram drafting.
    std::uint32_t ngram_tree_nodes = 0;
    // CPU-only retention, separate from KV. Zero keeps request-local drafting.
    std::size_t ngram_archive_bytes = 0;
    std::size_t ngram_session_bytes = 128ULL << 20;
};

// Prefix-cache tuning. Every field is optional: Engine construction derives the unset ones from
// max_concurrency, prefill_chunk and whether a Host tier exists (ContextCacheOptions::host_capacity_bytes,
// sized automatically when unset, 0 disables it), and Engine::options() reports the effective values.
struct HybridPrefixCacheOptions {
    // Device StateImage slots holding inactive snapshots (and tap/endpoint staging). Total Device
    // StateImage capacity is max_concurrency + device_snapshot_slots. Default: one per request
    // lane plus one staging slot with a Host tier, plus two without one (Device slots are then
    // the only snapshot storage).
    std::optional<std::uint32_t> device_snapshot_slots;
    // New prefill state snapshots one request may create. Default 8 with a Host tier, 2 without.
    std::optional<std::uint32_t> max_new_taps;
    // Geometric ladder base G: ladder taps target prompt_tokens - G * 2^k. Default
    // max(4096, 2 * prefill_chunk): ladder taps land on prefill chunk boundaries.
    std::optional<std::uint32_t> tap_ladder_tokens;
    // Ladder taps closer than this to another snapshot on the same path are skipped. Default
    // max(1024, prefill_chunk).
    std::optional<std::uint32_t> tap_min_gap_tokens;
    // Opt-in persistence of the Host tier: saved to this file when the Engine shuts down cleanly
    // and restored from it at startup, but only when it was written for the same artifact, KV and
    // state formats and `persistent_identity` (the product binary's build). Empty disables it.
    std::filesystem::path persistent_file;
    // Empty: the running executable's path, size and time stand for the build.
    std::string persistent_identity;
    // Lets the product abandon the save at shutdown (infernix-serve: Ctrl+C during the stop).
    PrefixCacheSaveControl persistent_save;
    // With `persistent_file`: also save the Host tier this often while the Engine runs (zero: only
    // at shutdown). A save runs at the first worker boundary once the interval has passed, also
    // while requests run (it pauses generation for its duration), and only when the Host tier has
    // been written since the last save. Like the shutdown save it writes `<file>.tmp` and replaces
    // the file only once complete; stopping the Engine abandons a periodic save in progress.
    std::chrono::seconds persistent_save_interval{0};
    // Queue holds: the snapshot each queued request would resume from, and its path, are evicted
    // after every other cache entry, the request furthest back in the queue first; new snapshots
    // and Host block writes that would need a held snapshot's slabs are skipped instead. False
    // restores plain LRU/GDSF eviction.
    bool queue_holds = true;
    // Tool-call holds: after a request ends with a tool call, the snapshot its next turn resumes
    // from and its path are held like a queued request's (after every queued one) for this long,
    // since the client usually returns within the tool's run time. Zero disables them. Default
    // kDefaultToolCallHold.
    std::optional<std::chrono::milliseconds> tool_call_hold;
    // Idle-time prefill of a finished turn (hybrid-prefix-cache-spec §7.9): once the Engine has had
    // nothing to run for this long after Engine::prefill_next_turn, it prefills that conversation's
    // history as the next request will render it, as an internal request that yields to any real one
    // at its next unit boundary. Zero disables it. Default kDefaultNextTurnPrefillQuiet with the cache.
    std::optional<std::chrono::milliseconds> next_turn_prefill_quiet;
    // Host form of snapshot recurrent state (Qwen3.5). Changing it changes the Host image size.
    HybridHostStatePrecision host_state_precision = HybridHostStatePrecision::Fp32;
};

// The prefix cache: a content-addressed block tree with sparse state snapshots
// (docs/maintainer/hybrid-prefix-cache-spec.md).
struct ContextCacheOptions {
    // Controls cross-request history reads and writes. Disabled, every request starts from the
    // root and a preempted request recovers by Replay, as it does with the cache on.
    bool enabled = true;
    HybridPrefixCacheOptions hybrid;
    // The pinned Host slab pool that cached KV blocks and state snapshots share (0 disables the Host tier;
    // 0 when the cache is disabled). This does not bound total process RAM. Unset (the default,
    // --host-context-mib auto): the Engine gives it all the RAM the model's own plan (the experts and the n-gram
    // table first) leaves beyond ram_free_bytes, within what the process may still page-lock, in 256 MiB steps
    // and at least 1 GiB (runtime/engine/expert_memory.h). Engine::options() reports the resolved size.
    std::optional<std::size_t> host_capacity_bytes;
    // Resolved by the Engine, a caller's value ignored: an automatic Host tier with ram_resize page-locks
    // host_capacity_bytes at the start and may grow to this once other programs free RAM (the RAM other programs
    // held at the start, within what the process may page-lock; expert_memory.h). Empty: the start's size is the most.
    std::optional<std::size_t> host_growth_capacity_bytes;
    // The SSD tier below the Host tier (docs/maintainer/hybrid-prefix-cache-spec.md §5.7): a scratch
    // file of ssd_capacity_bytes (rounded down to whole Host slabs) created in ssd_directory at startup,
    // read and written unbuffered, and removed when the process ends. 0 (the default) disables it; it
    // needs the cache and a Host tier. Every model's prefix cache supports it.
    std::uint64_t ssd_capacity_bytes = 0;
    std::filesystem::path ssd_directory;
    // The SSD tier's write budget: this many bytes written an hour on average, as a bucket of one hour's bytes
    // that refills continuously at that rate (so a full bucket can pass up to twice it within one hour, and a
    // snapshot larger than the bucket is written only from full) and keeps its level across restarts in
    // ssd_directory (saved every minute and at exit). While it is
    // more than half full every snapshot the Host tier gives up is written; below that only those
    // expected to save the most prefill. 0 (the default) resolves to kDefaultSsdWriteBytesPerHour;
    // kSsdWritesUnlimited writes everything.
    static constexpr std::uint64_t kSsdWritesUnlimited          = ~std::uint64_t{0};
    static constexpr std::uint64_t kDefaultSsdWriteBytesPerHour = 8ULL << 30U;
    std::uint64_t ssd_write_bytes_per_hour = 0;
};

struct ContextCostOptions {
    // Empty selects generic defaults plus any matching values compiled into the binary. A
    // nonempty runtime preset independently overrides its matching machine transfer and
    // artifact-prefill components; absent entries retain the preceding numerical layer.
    std::filesystem::path preset_path;
};

struct EngineOptions {
    std::filesystem::path artifact_path;
    // A LoRA adapter applied at runtime (--lora): a Hugging Face PEFT adapter's directory, or its
    // adapter_model.safetensors with adapter_config.json beside it. Every projection it targets computes
    // W x + s B (A x) under the route's rounding rules (docs/lora.md). Qwen3.5 dense models,
    // Qwen4-35B-A3B, Inkling 2 and Mistral 5 Nano.
    std::filesystem::path lora_path;
    // A recurrent-depth loop adapter applied at runtime (--loop-adapter, docs/looped-qwen.md): the directory of a
    // Looped Qwen adapter's ckpt_*.safetensors and ckpt_*.json, or that .safetensors. The core layers run loop_passes
    // times (0: the adapter's own num_passes; 1: the base model). Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen4-35B-A3B.
    std::filesystem::path loop_adapter_path;
    std::uint32_t loop_passes = 0;
    // Prompt split (--loop-prompt-split): prompt calls run the core once and give the later passes that pass's state;
    // decode and verification run every pass. Prompts then cost about the base model's; the output changes (an opt-in).
    // Qwen4 loop adapters without low-rank updates (Qwen4-35B-A3B).
    bool loop_prompt_split = false;
    // LoopCD-Hidden (--loop-cd-omega): with a loop adapter of two or more passes, the last pass's output moves away from
    // the previous pass's by this weight (RMS-matched) for requests that think; 0 is off. The release uses 0.15.
    float loop_cd_omega = 0;
    // Per-request depth: loop_passes is the deepest a request may run (the visits are allocated for it); a request that
    // names no depth (its loop_passes field) runs loop_default_passes (0: loop_passes). Reasoning effort never picks
    // the depth: only loop_passes does.
    std::uint32_t loop_default_passes = 0;
    std::filesystem::path chat_template_path;
    // Qwen3.8-Flash-Next's per-layer n-gram embedding volume. Empty uses `<artifact>.ngram`.
    std::filesystem::path ngram_volume_path;
    // Ablation sidecar, every model (docs/ablate.md): one .safetensors file of a direction and its
    // per-layer alpha tables. Empty (no --ablate): nothing loads, nothing hooks, behavior
    // byte-identical to the standard engine.
    std::filesystem::path ablate_sidecar_path;
    // --dynamic-ablation on (with a gated sidecar, docs/ablate.md): each request runs on the stock model
    // unless the sidecar's gate, read at the end of each of its prompt's user messages, sends it to the cut
    // (GenerationResult::ablation_gate), which the conversation then keeps. Off: --ablate cuts every request.
    bool dynamic_ablation = false;
    // --dynamic-lora: with dynamic_ablation, a second LoRA adapter that only the selected requests run, beside lora_path's if there is one;
    // ablate_sidecar_path then supplies the detector alone (a standalone gate or a gated direction sidecar). Empty: none.
    std::filesystem::path dynamic_lora_path;
    [[nodiscard]] bool dynamic_lora() const noexcept { return !dynamic_lora_path.empty(); }
    NgramResidency ngram_residency = NgramResidency::Auto;
    // Offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B): the saved expert-cache state, read at
    // startup to fill the VRAM expert cache before the first request (warm start), written at stop and
    // every 10 minutes between requests. Without a usable file (none given, a first start, another
    // artifact's) the cache is seeded from the model's built-in calibrated expert order instead (half the
    // frames on the 122B), and only a given file is saved.
    std::filesystem::path expert_state_path;
    // --expert-state off: no file and no seed, so the expert cache starts empty (cold benchmarks); it wins over
    // expert_state_path, which is then neither read nor written.
    bool expert_state_off = false;
    // Offloaded experts' stripe (tools/flash_next/expert_stripe.py): the tail of every routed
    // expert record on a second drive, read beside each record's head in the artifact when the SSD
    // expert tier serves the experts. Empty: whole records from the artifact.
    std::filesystem::path expert_stripe_path;
    // Offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B): writes the internal per-round route
    // trace (runtime/expert_offload/route_trace.h) to this file, truncating it at startup. Empty
    // (default): no trace is written and the run is numerically unchanged. Programs without
    // offloaded experts ignore it. Engine::mark_route_trace_phase marks a benchmark's phases in it.
    std::filesystem::path route_trace_path;
    std::size_t grammar_cache_bytes    = 256ULL * 1024 * 1024;
    // Message the model receives when it hits its thinking budget, closed as the chat template
    // closes thinking (a close the message already ends with gives way to the template's).
    // Empty preserves the model's built-in end-of-thinking control suffix.
    std::string thinking_budget_message;
    EnginePurpose purpose              = EnginePurpose::Generation;
    int device                         = 0;
    std::uint32_t max_context          = 2048; // Logical ceiling of one request or score window.
    // --max-context auto: the Engine raises max_context at startup to the largest context whose smallest
    // reservation resolves beside the weights (as Engine::plan reports it), bounded by the model's positions,
    // so one request may fill the KV pool. Qwen3.5-family generation whose experts stay in VRAM (offloaded
    // experts and Qwen3.8-Flash-Next share the VRAM with their expert cache, which it would starve).
    // max_context is the search's starting point; options() then report the resolved value.
    bool max_context_auto              = false;
    // Startup-fixed runtime YaRN override, finite [1,4]; 1 preserves native RoPE.
    // Extends only the allowed ceiling, never max_context itself or artifact metadata.
    float rope_yarn_factor             = 1.0F;
    KvCapacityPolicy kv_capacity       = KvCapacityPolicy::explicit_capacity(2048);
    // Device memory startup sizing leaves free for the display and other programs; empty selects the
    // automatic value, 1 GiB with a display attached (or unknown) and 256 MiB headless
    // (expert_offload::display_headroom). Qwen3.5: what --kv-capacity auto leaves after the KV cache
    // (requires it). Offloaded experts: what the expert cache leaves once every fixed allocation is made.
    std::optional<std::size_t> vram_headroom_bytes;
    // Windows: also size into the physical VRAM the OS budget withholds (~0.6 GiB on an RTX 5090),
    // measured at startup (--vram-past-budget): the expert cache with offloaded experts, else the KV
    // pool of --kv-capacity auto (every startup reading, the Program's spill check and the reported
    // free VRAM count it). That memory may be moved to system memory when another program needs
    // VRAM: an expert cache shrinks then, a KV pool stays (slower until the VRAM frees).
    bool vram_past_budget = false;
    // Diagnosis (--gpu-step-trace): the GPU notes every finished step in host memory, and a warning names the steps that
    // stand still once nothing has finished for a second. It costs a little speed and some VRAM and leaves the model's
    // kernels as they are. For the whole process, from the first Engine or plan that asks for it.
    bool gpu_step_trace = false;
    // Generation (--gpu-awake-seconds; 0: off): so long after the Engine's last work the GPU's clocks are held up, by one SM kept busy
    // half of the time (core/clock_hold.h). The driver lowers them after about five seconds without work, and the next request's first
    // token waits for them. Changes no output. It draws about 75 W more than an idle RTX 5090 meanwhile.
    std::uint32_t gpu_awake_seconds = 0;
    // Qwen3.8-Flash-Next and Mistral 5 Nano, approximate (--expert-tail-skip R, 1..9, 0 off).
    // Nano needs CPU assistance and limits skips to jobs of at most eight entries. In decode and verification
    // rounds, a routed expert not resident in VRAM that every token of the round routes at top-10
    // rank R or lower (0-based, the smallest router weights) is neither copied nor computed; it adds
    // zero and the other experts keep their weights. Faster decode when experts miss VRAM, at the
    // cost of changed and slightly worse output that depends on the expert cache's contents. Strata
    // does the same by default at rank 7 (STRATA_ROUTE_TAIL_SKIP=7).
    std::uint32_t expert_tail_skip = 0;
    std::uint32_t max_concurrency      = 1;
    // Decision lanes: the last `decision_lanes` of the max_concurrency lanes admit only decision
    // requests (ExecutionOptions::decision), so a decision never waits for a generating request to
    // finish. Less than max_concurrency; 0 reserves none. Decisions are queued first and get the
    // next prefill turn whether or not lanes are reserved (resource-scheduling §5.4).
    std::uint32_t decision_lanes       = 0;
    // Prefill groups (--prefill-groups on|off): prompts admitted together prefill their last units in one prompt call
    // where the Program admits them (engine-architecture "Prefill groups": Inkling 2, Qwen3.8-Flash-Next). Off: one
    // prompt per call, each request's first token as it would come alone after the requests before it.
    bool prefill_groups                = true;
    std::uint32_t max_pending_requests = 16;
    std::uint32_t pending_timeout_ms   = 30000;
    // Prompt tokens per prefill call, a multiple of 128; 0 takes the model's default: 16,384 for
    // Qwen3.8-Flash-Next (its exact-route prefill measured identical across chunks), 1,024
    // otherwise.
    std::uint32_t prefill_chunk        = 0;
    // INT8 KV prefills with the fast prompt-attention kernel and rounds prefill_chunk down to whole
    // prompt-attention waves. True selects the original INT8 prompt kernel at the requested chunk;
    // it requires the INT8 KV cache.
    bool original_int8_prefill_kernel  = false;
    // Workspace (MiB, [0,16384]) the FP32 partials of one prompt-attention launch may take when
    // it splits its keys across SMs (the INT8 and NVFP4 fast prompt kernels, FP8 and K8V4).
    // Larger budgets speed up prompt chunks of about 1-2K tokens over long cached context and take
    // device memory from the KV cache; BF16 KV and the original INT8/NVFP4 kernels ignore it.
    std::uint32_t prefill_split_workspace_mib = kDefaultPrefillSplitWorkspaceMiB;
    // NVFP4 KV prefills over more than 768 visible keys with the fast prompt-attention kernel
    // (block-scaled FP4 QK). True selects the tiled NVFP4 prompt kernel; it requires the NVFP4
    // KV cache.
    bool original_nvfp4_prefill_kernel = false;
    // The lossless route (--lossless; docs/maintainer/lossless-route.md), the quality gates'
    // reference on Qwen3.5/3.6/3.8 (Qwen3_5ForCausalLM and Qwen3_5MoeForCausalLM): the model's
    // Hugging Face forward operation by operation, each correctly rounded to the dtype it has
    // there (weights decoded exactly, sums exact, transcendental functions correctly rounded), so
    // every output is a function of the request and the artifact alone; logits in logits_dtype (each
    // exact sum correctly rounded to it), no fast path.
    // CausalScoring scores each window in one pass (prefill_chunk covering max_context); Generation
    // (Qwen3.5/3.6/3.8 and Qwen3.8-Flash-Next) takes text requests with bf16 KV (V stored as BF16) and
    // no speculation. Mistral 5 accepts split text windows and plain generation with
    // exact weights, BF16 K and V and FP32 logits.
    bool lossless                      = false;
    // The design reference (--reference; docs/maintainer/lossless-route.md §3b), the quality gate's second
    // reference: the lossless route (it requires `lossless`) with the configuration's declared lossy steps
    // applied exactly: each projection input's activation quantization that its artifact's Use permits (and
    // a routed-expert bank's W4A4, FP4-Local's with expert_a4_activations), and the KV format's codec.
    // CausalScoring only; its output is a function of the request, the artifact and those steps.
    bool reference                     = false;
    // The noise twin (IQS-2's noise floor, docs/maintainer/model-quality.md §6): nonzero makes every
    // rounding of the lossless route (or the design reference) a stochastic rounding of the same exact value,
    // seeded by this value: an ideal BF16 implementation off by at most one unit in the last place at each
    // rounding. CausalScoring with `lossless` only; 0 (the default) is the lossless route itself. The seed,
    // groups and scale are device state shared by the process's lossless Engines on that device: while one
    // holds a setting (until it and every handle of it ends), a lossless Engine with another is refused with
    // std::invalid_argument before it changes anything; Engines of the same setting share it.
    std::uint64_t lossless_noise_seed  = 0;
    // The attribution of the noise (ops::LosslessNoiseUnit): the bit mask of the operation groups the noise
    // applies to (default all) and its strength in (0, 1] (default full), both with a nonzero seed only.
    std::uint32_t lossless_noise_units = 0x1FFU; // every group (ops::kAllLosslessNoiseUnits)
    float lossless_noise_scale         = 1.0F;
    // Qwen4-family artifacts whose routed experts offer 4-bit activations as an option
    // (nvidia/Qwen3.8-Flash-Next-FP4-Local, and Qwen4-35B-A3B on resident experts, both with calibrated static input
    // scales): run the routed experts W4A4 with their stored activation scales (--expert-a4-activations) instead of
    // the default expert route. Mistral 5 Nano uses dynamic MXFP4 in prompt and scoring calls when its banks
    // permit it. Only FP4-Local offers this option in the design reference. Lossless execution refuses it.
    bool expert_a4_activations         = false;
    // 16-bit activations where the checkpoint specifies fewer bits (--a16-activations): Qwen3.8-Flash-Next routed
    // experts that are W4A4 by their checkpoint (NVIDIA's NVFP4 recipes A and B, Dense8, NVFP4-QAD) run the
    // arithmetic of the weight-only banks (design §16.2.1); on a Qwen3.5-family artifact every text projection
    // binds A16Only (NVIDIA's NVFP4 27B layers instead of 4-bit, its FP8 layers instead of 8-bit activations); on an
    // Inkling 2 artifact the routed experts' NVFP4 and MXFP8 layers take 16-bit activations (w4a4_sparse_moe.h's
    // ExpertActivation::A16), deterministic and request-invariant, which the reproducible route accepts.
    // Changes the output; the engine warns at launch that the default follows the checkpoint's specification and is
    // recommended. On Qwen4-35B-A3B it keeps the 16-bit class (owner, 2026-12-12): the prompt experts' three A4 terms
    // (expert-a4-residual-3, whose error measured that of 16-bit activations at less time; --no-fast-path
    // expert-a4-residual-3 gives them 16-bit activations), q8-dual-int8's two limbs in the dense projections and 16-bit
    // operands in the hyper-connection mixers, in place of Dense8's default 8-bit routes (a8_activations); the
    // bit-exact artifact's default is that route already. Artifacts that already run 16-bit activations accept it
    // unchanged; --expert-a4-activations, --a8-activations and the lossless route refuse it.
    bool expert_a16_activations        = false;
    // The 8-bit activation routes (--a8-activations; approximate), each where it measured faster than the route it
    // replaces (or is being measured; docs/maintainer/qwen3_8-flash-next-design.md §19.3.31). Opt-in on every artifact
    // but Qwen4-35B-A3B's Dense8, whose default route takes them (owner, 2026-12-12: prompts +23-28 %, KL from Qwen's
    // FP8 model still below SGLang's) unless --a16-activations, --expert-a4-activations or the reproducible, lossless or
    // reference route; the Engine's resolved options (Engine::options()) then hold true. Decode and verification
    // calls: int8 codes with an FP32 scale per 32 values (llama.cpp's Q8_1 form) in a GGUF import's dense projections
    // (calls of 1-31 columns) and in routed experts (GGUF and NVFP4 W4A16 banks, calls of at most 128 columns) with
    // their CPU-served misses (the CPU returns the GPU's bits).
    // Prefill calls: on the same codec, a GGUF import's dense projections (calls of 32 or more columns) and the
    // same routed experts (calls of more than 128 columns, in place of expert-a4-residual's A4 terms where that
    // runs); a groupwise Q4 MLP gate/up's int8 activations per token (q4-w4a8's route, calls of 256 or more
    // columns); MXFP8 dense projections' two E4M3 terms per 32 values (fp8-a8-pair-block32's route, in place of
    // f16-accumulate-prefill). Flash-Next routed experts that are W4A4 by their checkpoint (Dense8, recipe A) take
    // the 8-bit route in place of their 4-bit one (the engine warns at launch, as for expert_a16_activations).
    // Qwen4-35B-A3B (prompt calls alone): the NVFP4 experts on two A4 terms, Dense8's wide Q8 dense projections and
    // hyper-connection mixers on one int8 code per value (int8 tensor cores), and FP8 experts' wide jobs on one MXFP8
    // term; Dense8's BF16 attention parents through 8-bit copies made at load, which its decode and verification calls
    // read too (on 16-bit activations). Every other call keeps its route. An artifact with none of these (the Qwen3.6-35B-A3B and the official
    // Qwen3.8-Flash-Next FP8 import), the reproducible route and the lossless route refuse it.
    // Nano uses one MXFP8 term per group of 32 on checkpoint-scaled dense and routed
    // expert products, including decode. The expert misses on this route run on the GPU.
    bool a8_activations                = false;
    // 8-bit weights (--q8-weights; approximate, opt-in, never a default): BF16 projections converted at load to Q8
    // (int8 codes, an FP16 scale per 32 values; include/infernix/ops/q8_g32.h) where that measured faster, and their
    // BF16 copies freed. Inkling 2: each attention's fused input projections (query, relative, gate, key, value, sink
    // and the dynamic-conv taps) and the head (in place of its lossless bf16_p12 packing); the activations stay 16-bit.
    // Every route stays column- and request-invariant. Other artifacts, the reproducible route and the lossless route
    // refuse it.
    bool q8_weights                    = false;
    // --weights (Mistral 5, Qwen4-35B-A3B): which dense matrices the load converts to Q8 (DenseWeights). On Qwen4-35B-A3B
    // Dense8 is approximate and opt-in: the matrices a Dense8 artifact stores in Q8 and the attention input projections
    // (models/qwen4/load.cpp dense8_objects), for artifacts whose dense layers are BF16. The lossless route refuses it.
    DenseWeights dense_weights         = DenseWeights::Automatic;
    // Explicit only with reference. The pinned SM120 fork uses BF16
    // expert inputs. The declared Blackwell arithmetic uses MXFP8.
    std::optional<Mistral5ReferenceExperts> mistral5_reference_experts;
    // Qwen3.5-family artifacts (--embedding-host): keep the token embedding in pinned host memory and
    // gather its rows zero-copy, as artifacts with offloaded experts already do, so its VRAM (1.18 GiB on
    // the 27B) goes to the KV and prefix caches. Same bits; a prefill chunk reads its rows over the link.
    bool embedding_host                = false;
    // The low-bit copies of a head (--no-head-screens: false), by which it computes only some of its rows. False: every head is computed whole.
    // For drafts, 2-bit screens: a head ranks the vocabulary from its copy and computes the near-best rows exactly. The Qwen3.8-27B drafter's
    // screened full head (FP8, NVFP4 and row-split Q8 heads under DFlash2 and DSpine, fitted at load), Muse Glimmer 1.5's likewise under
    // DFlash2, Qwen4's MTP proposal head, its LM head for a DSpine2 drafter without a shortlist, Mistral 5's indexed proposals without a
    // confidence cut, and Inkling 2's LM head for a DFlash2 drafter without a shortlist. They change drafts, never the output (verification decides).
    // For replies, a 5-bit copy of the output head, or Mistral 5's 8-bit one stored by bits, with a bound of every logit (ops/certified_head.h;
    // LoadSummary::certified_head_bytes): a round
    // computes every row that its draws can read, with the head itself, so the tokens are the whole head's.
    bool head_screens                  = true;
    // Run every fast path qualified for this configuration (model geometry, activation precision
    // and KV format): routes whose arithmetic differs from the reproducible route but whose measured cost
    // stays within Infernix's numerical acceptance policy (docs/maintainer/model-quality.md
    // section 6; the registry is 6.7). LoadSummary::fast_paths reports the selection. False
    // (--reproducible) runs the reproducible route: on a given engine build and GPU a request's output
    // depends only on the request (with its seed), the artifact and these options, not on other requests,
    // concurrency, cache state or resource pressure; other engine versions may give other bits. The
    // lossless route (`lossless`), whose bits never change, requires it.
    bool fast_paths                    = true;
    // Qualification only (the quality tools, never a product route): also run these fast paths
    // whether or not they are qualified for this configuration, so their cost can be measured.
    // Each must apply to the configuration (its kernel must run in it).
    std::vector<FastPath> fast_path_candidates;
    // Measurement only (leave-one-out arms on the default route): leave these out of the fast paths `fast_paths`
    // selects. Each must be one the configuration selects (not a candidate as well); the reproducible route refuses
    // them.
    std::vector<FastPath> fast_path_exclusions;
    KvCacheStorage kv_cache            = KvCacheStorage::BFloat16;
    // No --kv-dtype: the model's own default replaces kv_cache (Muse Glimmer 1.5: Int8Group64, BFloat16 on the lossless
    // route and the design reference; Mistral 5 Nano's design reference: Fp8Blocked; every other start keeps
    // kv_cache). Engine::options() then holds the format.
    bool kv_cache_auto                 = false;
    // Inkling 2's sliding-window rings (--kv-window-dtype): BFloat16, Bf16Packed or Int8Group64. Empty (auto): BFloat16
    // under kv_cache BFloat16, Bf16Packed under Bf16Packed, Int8Group64 under every other format. Other artifacts
    // refuse a value.
    std::optional<KvCacheStorage> kv_window_cache;
    // The head's logits on every route (--logits-dtype): FP32, or BF16 for comparisons with engines and
    // references that round them; a startup choice (the round buffers and CUDA Graphs are planned for it).
    LogitsDtype logits_dtype           = LogitsDtype::FP32;
    SpeculativeOptions speculative;
    std::size_t media_cache_bytes = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes  = kDefaultMediaLiveBytes;
    // --ram-free-mib: physical Host memory everything Infernix plans in RAM (weights, experts, the n-gram table,
    // the prefix cache's Host tier, buffers) leaves free for the OS and other programs; startup refuses a lock
    // that would take it, the n-gram table goes to RAM only beside it, and an automatic Host tier sizes from
    // what is left beyond it.
    std::uint64_t ram_free_bytes = kDefaultRamFreeBytes;
    // --ram-resize auto|off: the RAM tiers (the prefix cache's Host tier; the expert tier's slots and records) give
    // memory back, while requests run as well as between them, once less than max(ram_free_bytes / 2, 2 GiB) of
    // physical memory is available, until ram_free_bytes (at least a GiB more) is again, and take it back in pieces,
    // up to their startup sizes (an automatic Host tier up to ContextCacheOptions::host_growth_capacity_bytes), once
    // more than that plus 1 GiB has stayed available for 10 s (runtime::expert_offload::RamMonitor). Off: every tier
    // keeps its startup size.
    bool ram_resize = true;
    // Offloaded experts (--cpu-rates saved|measure): the CPU expert team's rates come from the saved quiet settle of
    // this machine and configuration beside the expert state (<expert state>.cpu-rates) when it exists, with no
    // readings at startup (true, the default); false takes the readings at every start, confirmed against the saved
    // ones (each waits up to 20 s for a quiet CPU).
    bool cpu_rates_saved = true;
    // Qwen3.8-Flash-Next (--expert-ram-mib): at most this much Host RAM for the routed experts.
    // Less than every expert needs selects the SSD tier: the experts not in RAM are read from the
    // artifact when used. Empty: what the RAM ledger leaves after the reserve and every other pin.
    std::optional<std::uint64_t> expert_ram_bytes;
    // Offloaded experts (--expert-ram-layout), without expert_ram_bytes: Exclusive keeps in RAM only the experts VRAM
    // does not hold (plus shadows for a prefill's loan and the KV growth), Full a copy of every expert. Empty: the
    // model's default (kExpertRamLayoutDefaults).
    std::optional<ExpertRamLayout> expert_ram_layout;
    // Offloaded NVFP4 experts (--expert-csf; Qwen3.8-Flash-Next, Qwen3.5-122B-A10B): the experts' host copies (the
    // pinned banks, or the SSD tier's RAM slots) hold their block scales as CSF records, ~5 % fewer bytes for each
    // promotion, staged miss, prefill stream copy and CPU walk; every output is the same. Prompts are faster (2-5 %,
    // 2026-11-09), decode 0.6-2 % slower (the CPU-served misses decode the scales). Off: the records as stored.
    bool expert_csf = false;
    // Qwen3.8-Flash-Next (--expert-pin-mib): at most this much of the experts' RAM page-locked for
    // the GPU; the rest stays in RAM unpinned and the CPU serves it. Empty: what Windows lets the
    // process page-lock (the GPU's shared memory) after every other pin; no limit elsewhere.
    std::optional<std::uint64_t> expert_pin_bytes;
    // Zero selects a bounded worker count from the detected host concurrency.
    std::uint32_t media_preprocess_threads = 0;
    bool enable_vision                     = false;
    // Vision offload keeps the vision tower in pinned system RAM instead of device memory and
    // streams it through borrowed device memory per encode window. Auto: on with offloaded experts
    // (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B: the expert cache lends the window's memory), off for
    // the other Qwen3.5 artifacts.
    VisionOffload vision_offload = VisionOffload::Auto;
    // Upper bound on merged tokens per vision item; zero leaves the compiled limit.
    std::uint32_t vision_max_merged_tokens = 32768;
    bool use_cuda_graph                    = true;
    ContextCacheOptions context_cache;
    ContextCostOptions context_cost;
    StartupObserver startup_observer;
    DiagnosticObserver diagnostic_observer;
};

} // namespace infernix
