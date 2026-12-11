#include "runtime/engine/inkling2_instance.h"

#include "core/device.h"
#include "core/host_memory.h"
#include "core/vram_budget.h"
#include "infernix/ops/kernel_images.h"
#include "models/inkling2/config.h"
#include "models/inkling2/execution/forward.h"
#include "models/inkling2/load.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/engine_plan.h"
#include "runtime/engine/expert_memory.h"
#include "runtime/engine/model_instance.h"
#include "runtime/expert_offload/memory_plan.h"
#include "runtime/prefix_cache/persist_file.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

namespace infernix::runtime {
namespace {

void refuse(bool condition, const char* what) {
    if (condition) { throw std::invalid_argument(std::string("Inkling 2: ") + what); }
}

// An option another family applies and nothing on Inkling 2's path reads: refused by its flag, so a start never runs
// without what it asked for.
void refuse_option(bool given, const char* flag, const char* why) {
    if (given) { throw std::invalid_argument(std::string("Inkling 2: ") + flag + " " + why); }
}

constexpr const char* kResidentExperts = "applies to models with offloaded experts; Inkling 2 keeps its experts in VRAM";
constexpr const char* kQwenPromptKernel =
    "selects a Qwen3.5 prompt-attention kernel; Inkling 2 has its own prompt route for every KV format";
constexpr const char* kQwenMedia =
    "sizes the Qwen models' media pipeline; Inkling 2's frontend decodes each image without it";
constexpr const char* kNgramVolume = "configures Qwen3.8-Flash-Next's n-gram embedding volume";
constexpr const char* kNoNgramArchive =
    "sizes the cross-request n-gram archive, which Inkling 2 does not have (its copies come from the request's own "
    "history: --ngram-draft-tokens)";
// The idle next-turn prefill's default quiet period (--cache-next-turn-ms; see normalize's note).
constexpr std::chrono::milliseconds kInkling2NextTurnPrefillQuiet{1000};

void report(const EngineOptions& options, const std::string& text) {
    publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info, "%s", text.c_str());
}

// --vision-max-merged: image tokens (cells) an image may take; zero is the compiled default.
std::uint32_t vision_max_cells(const EngineOptions& options) {
    return options.vision_max_merged_tokens == 0 ? 32768U : options.vision_max_merged_tokens;
}

models::inkling2::FrontendOptions frontend_options(const models::inkling2::Model& model, const EngineOptions& options) {
    return {.max_context             = options.max_context,
            .thinking_budget_message = options.thinking_budget_message,
            .vision                  = model.config().vision,
            .vision_max_cells        = vision_max_cells(options),
            .grammar_cache_bytes     = options.grammar_cache_bytes};
}

// The fast paths registered for this configuration (docs/maintainer/model-quality.md 6.7): prompt-int8-scores on the default route
// over INT8 KV (2026-12-02: paired mean KLD -1.3e-4 [-3.6e-4, +7.3e-5], 32K-context perplexity +0.015 % [-0.034, +0.065]; a 32K prompt
// call -7 %); expert-a4-residual-3 on the 16-bit route (--a16-activations without --q8-weights; 2026-12-08: paired mean KLD against
// the A16 prompt experts -1.39e-4 [-2.26e-4, -5.8e-5], perplexity and same-top not distinguishable; prompt calls 17-22 % faster). The
// 8-bit and Q8-weight routes and the lossless and reference routes register none.
bool registered(const EngineOptions& options, FastPath path) {
    if (options.lossless || options.reference || options.a8_activations || options.q8_weights) { return false; }
    if (path == FastPath::ExpertA4Residual3) { return options.expert_a16_activations; }
    return path == FastPath::PromptInt8Scores && options.kv_cache == KvCacheStorage::Int8Group64 && !options.expert_a16_activations;
}

bool listed(const std::vector<FastPath>& paths, FastPath path) {
    return std::find(paths.begin(), paths.end(), path) != paths.end();
}

// A fast path this engine runs: a candidate (--fast-path), or one registered for the configuration while the fast paths are on
// and --no-fast-path does not leave it out.
bool selects(const EngineOptions& options, FastPath path) {
    return listed(options.fast_path_candidates, path) ||
           (options.fast_paths && registered(options, path) && !listed(options.fast_path_exclusions, path));
}

// The sliding windows' storage: --kv-window-dtype's, or --kv-dtype's default (normalize_inkling2_options refuses a
// format the windows do not take).
ops::inkling2::KvCodec window_codec(const EngineOptions& options) {
    return models::inkling2::window_codec(
               models::inkling2::kv_codec(options.kv_cache).value_or(ops::inkling2::KvCodec::Bf16),
               options.kv_window_cache)
        .value_or(ops::inkling2::KvCodec::Bf16);
}

const char* window_name(ops::inkling2::KvCodec codec) {
    switch (codec) {
    case ops::inkling2::KvCodec::Bf16Packed: return "bf16p (packed losslessly to 12 bits)";
    case ops::inkling2::KvCodec::Int8G64: return "int8";
    default: return "bf16 (BF16 keys, FP16 values)";
    }
}

// --draft-tree-nodes auto's DFlash2 trees (SpeculativeOptions::draft_tree_auto): 16 columns, the size measured
// (docs/inkling2-mini.md "Trees": the companion's 7-draft block, 3 paths, 2026-12-08). Three full-depth paths would
// hold 22; that tree is unmeasured.
constexpr std::uint32_t kAutoTreeNodes = 16;

// A one-row DFlash2 round's tree columns (ProgramOptions::draft_tree_nodes): the first --draft-tree-nodes entry, or
// kAutoTreeNodes under auto.
std::uint32_t dflash2_tree_nodes(const SpeculativeOptions& speculative) {
    return speculative.draft_tree_auto ? kAutoTreeNodes : speculative.draft_tree_nodes[0];
}

// A tree round's paths (ProgramOptions::tree_paths): --draft-tree-paths, at most kMaxTreePaths and the lanes
// --max-concurrency leaves free (each side path verifies on a shadow lane of its own).
std::uint32_t tree_paths(const EngineOptions& options) {
    const auto lanes = static_cast<std::uint32_t>(models::inkling2::kMaximumConcurrency);
    const std::uint32_t free = lanes + 1U - std::min(std::max(options.max_concurrency, 1U), lanes);
    return std::min({options.speculative.draft_tree_paths, models::inkling2::kMaxTreePaths, free});
}

models::inkling2::ProgramOptions program_options(const EngineOptions& options, std::uint32_t lora_rank) {
    return {.max_context     = options.max_context,
            .max_concurrency = options.max_concurrency,
            .causal_scoring  = options.purpose == EnginePurpose::CausalScoring,
            .lossless        = options.lossless,
            .reference       = options.reference,
            .bf16_logits     = options.logits_dtype == LogitsDtype::BF16,
            .prefill_chunk   = options.prefill_chunk,
            .use_cuda_graph  = options.use_cuda_graph,
            .dspark            = options.speculative.backend == SpeculativeBackend::DSpark &&
                      options.purpose == EnginePurpose::Generation,
            .dflash2           = options.speculative.backend == SpeculativeBackend::DFlash2 &&
                       options.purpose == EnginePurpose::Generation,
            .draft_tokens      = options.speculative.draft_tokens == 0 ? 7U : options.speculative.draft_tokens,
            .draft_tokens_auto = options.speculative.draft_tokens_auto,
            .ngram_draft_tokens = options.purpose == EnginePurpose::Generation ? options.speculative.ngram_draft_tokens : 0U,
            .ngram_min_match    = options.speculative.ngram_min_match,
            .ngram_tree_nodes   = options.purpose == EnginePurpose::Generation ? options.speculative.ngram_tree_nodes : 0U,
            .draft_tree_nodes   = options.speculative.backend == SpeculativeBackend::DFlash2 &&
                                        options.purpose == EnginePurpose::Generation
                                    ? dflash2_tree_nodes(options.speculative)
                                    : 0U,
            .tree_paths         = tree_paths(options),
            .shortlist_head    = options.speculative.proposal_head == ProposalHead::Optimized,
            .expert_a16        = options.expert_a16_activations,
            .prompt_a4r3       = selects(options, FastPath::ExpertA4Residual3),
            .a8                = options.a8_activations,
            .prompt_pv16        = selects(options, FastPath::PromptPv16),
            .prompt_int8_scores = selects(options, FastPath::PromptInt8Scores),
            .lora_rank         = lora_rank,
            .dynamic_ablation  = options.dynamic_ablation,
            .vision            = options.enable_vision,
            .vision_max_cells  = options.enable_vision ? vision_max_cells(options) : 0U,
            .kv_codec          = models::inkling2::kv_codec(options.kv_cache).value_or(ops::inkling2::KvCodec::Bf16),
            .window_codec      = window_codec(options),
            .prefix_cache      = options.context_cache.enabled && options.purpose == EnginePurpose::Generation,
            .prefix_host_bytes = options.context_cache.host_capacity_bytes.value_or(0U),
            .prefix_max_new_taps   = options.context_cache.hybrid.max_new_taps.value_or(8U),
            .prefix_ladder_tokens  = options.context_cache.hybrid.tap_ladder_tokens.value_or(4096U),
            .prefix_min_gap_tokens = options.context_cache.hybrid.tap_min_gap_tokens.value_or(1024U),
            // A request waiting for a sibling's snapshot stays in the FIFO, so the predicted wait is kept well inside
            // its queue timeout (as the Qwen families keep it).
            .prefix_coalesce_wait_seconds = static_cast<double>(options.pending_timeout_ms) / 1000.0 / 2.0,
            .prefix_save           = options.context_cache.hybrid.persistent_save,
            .prefix_ssd_bytes      = options.context_cache.ssd_capacity_bytes,
            .prefix_ssd_directory  = options.context_cache.ssd_directory,
            .prefix_ssd_write_bytes_per_hour =
                options.context_cache.ssd_write_bytes_per_hour == ContextCacheOptions::kSsdWritesUnlimited
                    ? 0U
                    : (options.context_cache.ssd_write_bytes_per_hour == 0 ? ContextCacheOptions::kDefaultSsdWriteBytesPerHour
                                                                           : options.context_cache.ssd_write_bytes_per_hour),
            // With a prefix cache file the SSD tier's file is kept beside it across restarts.
            .prefix_ssd_kept_file = options.context_cache.ssd_capacity_bytes != 0 &&
                                            !options.context_cache.hybrid.persistent_file.empty()
                                        ? runtime::prefix_cache::kept_ssd_file(options.context_cache.ssd_directory,
                                                                               options.context_cache.hybrid.persistent_file)
                                        : std::filesystem::path{},
            .diagnostics       = options.diagnostic_observer};
}

// The KV pool the lanes share (--kv-capacity): with auto every page `sizing_bytes` (kv_sizing_bytes, the Qwen3.5
// family's reading: the display headroom off free device memory, the budget margin off the OS budget, not stacked)
// holds beside the Program's other buffers and the headroom (pages no lane holds are the prefix cache's blocks), else
// the explicit capacity; never less than one lane's whole context, so a request alone always completes.
std::uint32_t pool_pages(const EngineOptions& options, models::inkling2::ProgramOptions program,
                         const models::inkling2::Config& config, std::uint64_t sizing_bytes, std::uint64_t headroom) {
    const std::uint64_t lane = models::inkling2::pages_per_lane(options.max_context);
    if (options.kv_capacity.mode != KvCapacityMode::Automatic) {
        const std::uint64_t asked =
            (std::uint64_t{options.kv_capacity.explicit_tokens} + ops::inkling2::kKeyUnit - 1) / ops::inkling2::kKeyUnit;
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(std::max(asked, lane), 0x7FFFFFF0U));
    }
    program.kv_pages                                = 0;
    const models::inkling2::ProgramDevicePlan plan = models::inkling2::Program::plan_device(program, config);
    const std::uint64_t used  = plan.fixed_bytes() + headroom;
    const std::uint64_t extra = sizing_bytes > used && plan.page_bytes != 0 ? (sizing_bytes - used) / plan.page_bytes : 0U;
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(lane + extra, 0x7FFFFFF0U));
}

// The tokens a pool of `pages` (its scratch page included) holds.
std::uint64_t pool_tokens(std::uint32_t pages) {
    return std::uint64_t{pages > 0 ? pages - 1U : 0U} * static_cast<std::uint64_t>(ops::inkling2::kKeyUnit);
}

// --host-context-mib auto: the Host tier takes the RAM the plan (its pinned weights) leaves beyond --ram-free-mib, as
// the other models' tiers do (expert_memory.h); with --ram-resize auto, its growth room too
// (auto_host_context_ceiling_bytes: what the plan would give it with the RAM other programs hold now free, within what
// Windows lets the process page-lock). `report`: the start's line naming the tier's size and the bound that set it.
struct HostTier {
    std::uint64_t bytes   = 0;
    std::uint64_t ceiling = 0; // 0: no growth room
};
HostTier cache_host_tier(const EngineOptions& options, std::uint64_t pinned_bytes, const VramSnapshot& vram, bool report) {
    if (options.context_cache.host_capacity_bytes) { return {*options.context_cache.host_capacity_bytes, 0}; }
    const expert_offload::HostMemoryDemand demand =
        expert_ram_demand(options, {.expert_banks = 0, .other_pinned = pinned_bytes}, 0, vram);
    const HostMemorySnapshot snapshot              = host_memory_snapshot();
    const expert_offload::HostMemoryLedger ledger = expert_offload::plan_host_memory(snapshot, demand);
    HostTier out;
    out.bytes = auto_host_context_bytes(ledger);
    if (options.ram_resize) { out.ceiling = auto_host_context_ceiling_bytes(snapshot, demand, out.bytes); }
    if (report) {
        // Which bound set it: the RAM left beyond the reserve and the plan, the commit left, or the page-lock room.
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        const std::uint64_t used        = demand.reserve + ledger.planned + ledger.expert_ram;
        const std::uint64_t physical    = ledger_left_bytes(ledger);
        const std::uint64_t commit      = snapshot.available_commit > used ? snapshot.available_commit - used : 0U;
        const std::optional<std::uint64_t> pins = ledger_pin_left_bytes(ledger);
        const char* bound = pins && *pins <= std::min(physical, commit) ? "the room Windows lets the GPU page-lock"
                            : commit < physical                         ? "the commit limit (the page file)"
                                                                        : "the RAM available beyond --ram-free-mib";
        char ceiling[96] = "";
        if (out.ceiling > out.bytes) {
            std::snprintf(ceiling, sizeof(ceiling), "; up to %.1f GiB as RAM frees", static_cast<double>(out.ceiling) / kGiB);
        }
        char room[48] = "unlimited";
        if (pins) { std::snprintf(room, sizeof(room), "%.1f GiB left", static_cast<double>(*pins) / kGiB); }
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Inkling 2: Host tier auto: %.1f GiB, set by %s (RAM %.1f of %.1f GiB available, reserve "
                           "%.1f, the plan %.1f; commit left %.1f GiB; page-lock room %s)%s",
                           static_cast<double>(out.bytes) / kGiB, bound,
                           static_cast<double>(snapshot.available_physical) / kGiB,
                           static_cast<double>(snapshot.total_physical) / kGiB, static_cast<double>(demand.reserve) / kGiB,
                           static_cast<double>(ledger.planned) / kGiB, static_cast<double>(commit) / kGiB, room, ceiling);
        report_engine(options, DiagnosticLevel::Debug, ledger.describe());
    }
    return out;
}

std::string read_text(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::invalid_argument("cannot read the chat template " + path.string()); }
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

} // namespace

std::uint64_t inkling2_kv_fit_bytes(const VramSnapshot& vram, bool automatic, std::uint64_t headroom, std::uint64_t retry,
                                    std::uint64_t adapter_bytes) {
    const std::uint64_t bytes =
        kv_sizing_bytes(vram, automatic, static_cast<std::size_t>(headroom + retry), static_cast<std::size_t>(retry));
    return bytes > adapter_bytes ? bytes - adapter_bytes : 0U;
}

bool artifact_is_inkling2(const artifact::Reader& reader) { return models::inkling2::is_inkling2(reader); }

bool artifact_has_inkling2_drafter(const artifact::Reader& reader) {
    return reader.directory().components.contains("dspark");
}

std::vector<std::filesystem::path> inkling2_dflash2_companions_beside(const std::filesystem::path& artifact_path,
                                                                      const artifact::Directory& target) {
    std::vector<std::filesystem::path> out;
    const std::filesystem::path folder =
        artifact_path.has_parent_path() ? artifact_path.parent_path() : std::filesystem::path(".");
    std::error_code error;
    for (std::filesystem::directory_iterator it(folder, error), end; !error && it != end; it.increment(error)) {
        const std::filesystem::path& path = it->path();
        std::string extension             = path.extension().string();
        std::transform(extension.begin(), extension.end(), extension.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        std::error_code ignored;
        if ((extension != ".infernix" && extension != ".ninfer") || !it->is_regular_file(ignored) ||
            std::filesystem::equivalent(path, artifact_path, ignored)) {
            continue;
        }
        try {
            const artifact::Reader reader(path); // a continuation part or an unreadable file throws
            if (models::inkling2::dflash2_companion_of(reader.directory(), target)) { out.push_back(path); }
        } catch (const std::exception&) {}
    }
    std::sort(out.begin(), out.end());
    return out;
}

EngineOptions normalize_inkling2_options(EngineOptions options, bool bundled_drafter,
                                         const std::vector<std::filesystem::path>& dflash2_companions) {
    refuse(options.reference && !options.lossless, "--reference implies --lossless");
    refuse(options.reference && options.kv_cache != KvCacheStorage::BFloat16,
           "the design reference is built for --kv-dtype bf16 only (V stored as FP16); the coded formats are not yet");
    if (options.lossless) {
        // The lossless route (docs/maintainer/lossless-route.md §2b, §3a): a scored window in one pass, or generation
        // in the cache form (eager calls, a lane at a time), text only.
        refuse(options.enable_vision, "--lossless takes text (no --vision)");
        refuse(options.expert_a16_activations, "--lossless runs the experts' declared arithmetic (no --a16-activations)");
        refuse(options.q8_weights, "--lossless takes the artifact's exact weights (no --q8-weights)");
        refuse(options.kv_cache != KvCacheStorage::BFloat16,
               "--lossless keeps K and V exactly (--kv-dtype bf16; V stored as BF16 on this route)");
        refuse(options.kv_window_cache.has_value() && *options.kv_window_cache != KvCacheStorage::BFloat16,
               "--lossless keeps the sliding windows' K and V exactly (--kv-window-dtype bf16 or auto)");
        refuse(options.fast_paths, "--lossless has no fast paths");
        refuse(!options.fast_path_candidates.empty(), "--lossless runs no fast path (no --fast-path)");
    }
    refuse(options.expert_a4_activations,
           "--expert-a4-activations belongs to Qwen3.8-Flash-Next's FP4-Local artifact and Qwen4-35B-A3B");
    // As every model (validate_engine_options, which this family's start does not run): the lossless route computes
    // the model's own forward correctly rounded, and a cut is not part of it.
    refuse(!options.ablate_sidecar_path.empty() && options.lossless, "--ablate does not combine with --lossless (docs/ablate.md)");
    refuse(options.dynamic_ablation && options.ablate_sidecar_path.empty(),
           "--dynamic-ablation on needs --ablate with a gated sidecar (docs/ablate.md)");
    // As every model (validate_engine_options): the design reference and the noise twin are the lossless route's
    // causal scoring.
    refuse(options.reference && options.purpose != EnginePurpose::CausalScoring,
           "the design reference (--reference) is the lossless route's causal scoring");
    refuse(options.lossless_noise_seed != 0 && (!options.lossless || options.purpose != EnginePurpose::CausalScoring),
           "the noise twin (lossless_noise_seed) is the lossless route's causal scoring");
    refuse(!(options.lossless_noise_scale > 0.0F && options.lossless_noise_scale <= 1.0F),
           "lossless_noise_scale must be in (0, 1]");
    // The other families' options, which nothing on Inkling 2's path reads (docs/inkling2-mini.md, "Not supported").
    // Options that take a default are refused when they differ from it: a default given explicitly asks for nothing.
    // The loop adapter is the Qwen3.8-27B's (docs/looped-qwen.md); its options ask for nothing here.
    constexpr const char* kQwenLoop = "applies the Looped Qwen3.8-27B adapter to the dense Qwen3.5-family models only";
    refuse_option(!options.loop_adapter_path.empty(), "--loop-adapter", kQwenLoop);
    refuse_option(options.loop_passes != 0, "--loop-passes", kQwenLoop);
    refuse_option(options.loop_default_passes != 0, "--loop-default-passes", kQwenLoop);
    refuse_option(options.loop_cd_omega != 0.0F, "--loop-cd-omega", kQwenLoop);
    refuse_option(options.loop_prompt_split, "--loop-prompt-split", kQwenLoop);
    refuse_option(options.original_int8_prefill_kernel, "--use-original-int8-prefill-kernel", kQwenPromptKernel);
    refuse_option(options.original_nvfp4_prefill_kernel, "--use-original-nvfp4-prefill-kernel", kQwenPromptKernel);
    refuse_option(options.prefill_split_workspace_mib != kDefaultPrefillSplitWorkspaceMiB, "--prefill-split-workspace-mib",
                  "sizes the Qwen3.5 prompt-attention split; Inkling 2's prompt attention takes no split workspace");
    for (const FastPath path : options.fast_path_candidates) {
        refuse_option(path != FastPath::PromptPv16 && path != FastPath::PromptInt8Scores && path != FastPath::ExpertA4Residual3,
                      "--fast-path",
                      "names a path of another model; Inkling 2's are prompt-pv16, prompt-int8-scores and (with --a16-activations) "
                      "expert-a4-residual-3 (and its approximate routes --q8-weights and --a8-activations)");
        if (path == FastPath::PromptInt8Scores && options.kv_cache != KvCacheStorage::Int8Group64) {
            throw std::invalid_argument("--fast-path prompt-int8-scores needs --kv-dtype int8: its scores read the pool's key codes");
        }
        if (path == FastPath::ExpertA4Residual3 && !options.expert_a16_activations) {
            throw std::invalid_argument("--fast-path expert-a4-residual-3 is the 16-bit prompt experts' faster form: it needs "
                                        "--a16-activations");
        }
        report(options, path == FastPath::PromptPv16
                            ? "Inkling 2: --fast-path prompt-pv16: prompts accumulate attention's P x V in FP16 over each 64-key unit "
                              "(changes the output; perplexity +0.06 % [+0.02, +0.11] at 32K contexts measured with it alone)"
                        : path == FastPath::PromptInt8Scores
                            ? "Inkling 2: --fast-path prompt-int8-scores: prompts compute full attention's scores on the INT8 KV pool's "
                              "own key codes with the queries rounded to 8 bits (changes the output; no measurable quality change)"
                            : "Inkling 2: --fast-path expert-a4-residual-3: the NVFP4 layers' prompt experts take their BF16 x and h "
                              "as three 4-bit terms each (a value's error about 0.08 % rms, under BF16 rounding's 0.17 %) on the FP4 "
                              "tensor cores instead of BF16 ones; the MXFP8 layers keep --a16-activations' W8A16 (changes the output)");
    }
    for (const FastPath path : options.fast_path_exclusions) {
        refuse_option(!options.fast_paths || !registered(options, path) || listed(options.fast_path_candidates, path), "--no-fast-path",
                      "leaves out a fast path this configuration registers; Inkling 2 registers prompt-int8-scores on the default route "
                      "with --kv-dtype int8 and expert-a4-residual-3 with --a16-activations");
    }
    if (selects(options, FastPath::PromptInt8Scores) && !listed(options.fast_path_candidates, FastPath::PromptInt8Scores)) {
        report(options, "Inkling 2: prompt-int8-scores (registered for --kv-dtype int8): prompts compute full attention's scores on the "
                        "INT8 KV pool's own key codes with the queries rounded to 8 bits (no measurable quality change; --reproducible or "
                        "--no-fast-path prompt-int8-scores leave it out)");
    }
    if (selects(options, FastPath::ExpertA4Residual3) && !listed(options.fast_path_candidates, FastPath::ExpertA4Residual3)) {
        report(options, "Inkling 2: expert-a4-residual-3 (registered for --a16-activations): the NVFP4 layers' prompt experts take "
                        "their BF16 x and h as three 4-bit terms each on the FP4 tensor cores (KLD slightly below the BF16 A16 "
                        "experts'; --reproducible or --no-fast-path expert-a4-residual-3 leave it out)");
    }
    refuse_option(options.expert_tail_skip != 0, "--expert-tail-skip", kResidentExperts);
    refuse_option(options.expert_ram_bytes.has_value(), "--expert-ram-mib", kResidentExperts);
    refuse_option(options.expert_ram_layout.has_value(), "--expert-ram-layout", kResidentExperts);
    refuse_option(options.expert_csf, "--expert-csf", kResidentExperts);
    refuse_option(options.expert_pin_bytes.has_value(), "--expert-pin-mib", kResidentExperts);
    // --expert-state FILE cannot be told from infernix-serve's and the CLI's default path here: they refuse it
    // (serve::refuse_unsupported_options, the CLI's start).
    refuse_option(options.expert_state_off, "--expert-state", kResidentExperts);
    refuse_option(!options.expert_stripe_path.empty(), "--expert-stripe", kResidentExperts);
    refuse_option(!options.route_trace_path.empty(), "--route-trace", kResidentExperts);
    refuse_option(!options.context_cost.preset_path.empty(), "--context-cost-presets",
                  "calibrates the Qwen prefix caches' measured cost model; Inkling 2's prefix cache weighs a read "
                  "against a re-prefill with a fixed fit of its own rates");
    refuse_option(options.media_cache_bytes != kDefaultMediaCacheBytes, "--media-cache-mib", kQwenMedia);
    refuse_option(options.media_live_bytes != kDefaultMediaLiveBytes, "--media-live-mib", kQwenMedia);
    refuse_option(options.media_preprocess_threads != 0, "--media-preprocess-threads", kQwenMedia);
    refuse_option(!options.enable_vision && options.vision_max_merged_tokens != 0 &&
                      options.vision_max_merged_tokens != 32768U,
                  "--vision-max-merged", "bounds an image's tokens: it needs --vision");
    if (options.a8_activations) {
        // The 8-bit route (Forward's a8): the --q8-weights matrices, whose attention input and output projections take
        // 8-bit activations in prompt calls.
        refuse(!options.fast_paths, "--a8-activations is approximate; the reproducible route (--reproducible) refuses it");
        refuse(options.expert_a16_activations,
               "--a16-activations runs with 16-bit activations: it excludes --a8-activations");
        options.q8_weights = true;
        report(options, "Inkling 2: --a8-activations: 8-bit activations (int8 codes with an FP32 scale per 32 values, as "
                        "llama.cpp's Q8_1) in prompt calls: the attention input and output projections and the head (on "
                        "8-bit weights, --q8-weights) and the NVFP4 layers' routed experts (two 4-bit terms a value "
                        "instead of the checkpoint's 4-bit activations); the MXFP8 experts keep their 8-bit arithmetic, "
                        "the message gates and the router 16-bit activations, as Basalt runs them. Decode and "
                        "verification keep 16-bit activations, as by default (approximate: changes the output)");
    }
    if (options.expert_a16_activations) {
        report(options, "Inkling 2: --a16-activations: the routed experts' prompt calls take 16-bit activations instead "
                        "of the checkpoint's four-over-six NVFP4 and MXFP8 ones, as decode and verification do by "
                        "default (changes the output; the default prompts follow the trained arithmetic)");
    }
    if (options.q8_weights && !options.fast_paths) {
        throw std::invalid_argument("--q8-weights is approximate; the reproducible route (--reproducible) refuses it");
    }
    if (options.q8_weights && !options.a8_activations) {
        report(options, "Inkling 2: --q8-weights: the attention input and output projections and the head run as 8-bit "
                        "weights (approximate: the output differs from the artifact's BF16 weights)");
    }
    refuse(!models::inkling2::kv_codec(options.kv_cache).has_value(),
           "--kv-dtype: bf16 (BF16 keys, FP16 values), bf16p, int8, fp8, nvfp4, k8v4, vq2 or k4v2");
    refuse(!models::inkling2::window_codec(ops::inkling2::KvCodec::Bf16, options.kv_window_cache).has_value(),
           "--kv-window-dtype: auto (the --kv-dtype's default), bf16 (BF16 keys, FP16 values), bf16p or int8");
    {
        using ops::inkling2::KvCodec;
        const KvCodec pool   = models::inkling2::kv_codec(options.kv_cache).value_or(KvCodec::Bf16);
        const KvCodec window = window_codec(options);
        if (pool != KvCodec::Bf16 || window != KvCodec::Bf16) {
            // Both lossless forms give bf16's output; int8 windows or a quantized pool change it.
            const bool exact  = (pool == KvCodec::Bf16 || pool == KvCodec::Bf16Packed) && window != KvCodec::Int8G64;
            const bool packed = pool == KvCodec::Bf16Packed || window == KvCodec::Bf16Packed;
            const char* full  = pool == KvCodec::Bf16         ? "as BF16 keys and FP16 values"
                                : pool == KvCodec::Bf16Packed ? "packed losslessly to 12 bits"
                                : pool == KvCodec::Vq2 || pool == KvCodec::Q4KeyVq2V
                                    ? "as Hadamard-rotated vector codes (2-4 bits a value, no exact recent window)"
                                    : "quantized";
            report(options, std::string("Inkling 2: --kv-dtype ") + kv_cache_cli_name(options.kv_cache) +
                                " stores the full visits' keys and values " + full + ", and the sliding windows' as " +
                                window_name(window) + (options.kv_window_cache ? " (--kv-window-dtype)" : "") +
                                (exact ? "; the output is bf16's" : "; the output differs from bf16's") +
                                (packed ? "; a request with a row that has no packed form fails" : ""));
        }
    }
    refuse(options.rope_yarn_factor != 1.0F, "--rope-yarn does not apply: the model has no RoPE (its relative attention "
                                             "and log-scaled scores reach 1,048,576 positions natively)");
    if (options.embedding_host) {
        report(options, "Inkling 2: --embedding-host: the token embedding (0.86 GiB) stays in pinned host memory, its "
                        "rows read over the link");
    }
    refuse(!options.enable_vision && options.vision_offload == VisionOffload::On, "--vision-offload on needs --vision");
    if (options.enable_vision && options.vision_offload == VisionOffload::On) {
        report(options, "Inkling 2: --vision-offload on: the vision tower's weights (~0.6 GiB) stay in pinned host memory "
                        "and stream through ~0.1 GiB of device slots per image (the same rows; each image's encode "
                        "waits on the PCIe link)");
    }
    if (options.enable_vision && (options.vision_max_merged_tokens > 32768U ||
                                  (options.vision_max_merged_tokens != 0 && options.vision_max_merged_tokens < 64U))) {
        throw std::invalid_argument("--vision-max-merged must be 64-32768 image tokens");
    }
    const SpeculativeOptions defaults;
    const SpeculativeOptions& asked = options.speculative;
    refuse_option(!options.ngram_volume_path.empty(), "--ngram-volume", kNgramVolume);
    refuse_option(options.ngram_residency != NgramResidency::Auto, "--ngram-residency", kNgramVolume);
    // N-gram copies (--ngram-draft-tokens N, ProgramOptions::ngram_draft_tokens): proposals from the request's own
    // history, verified as a drafter's are. No measured configuration enables them, so auto is refused.
    refuse_option(asked.ngram_draft_tokens_auto, "--ngram-draft-tokens auto",
                  "applies to Qwen3.8-27B / Qwen3.6-35B-A3B; name a copy window of 1-15 drafts");
    refuse(asked.ngram_draft_tokens > models::inkling2::kMaxCopyDrafts, "--ngram-draft-tokens copies 1-15 drafts a round");
    refuse(asked.ngram_draft_tokens != 0 && (asked.ngram_min_match < 4 || asked.ngram_min_match > 64),
           "--ngram-min-match must be 4-64 tokens");
    refuse_option(asked.ngram_draft_tokens == 0 && asked.ngram_min_match != defaults.ngram_min_match, "--ngram-min-match",
                  "tunes --ngram-draft-tokens' copies, which this start does not draft");
    refuse(asked.ngram_draft_tokens != 0 && options.purpose != EnginePurpose::Generation,
           "--ngram-draft-tokens: the n-gram copies draft for generation only");
    refuse(asked.ngram_draft_tokens != 0 && options.lossless, "--lossless has no speculation (no --ngram-draft-tokens)");
    // N-gram trees (--ngram-tree-nodes N, ProgramOptions::ngram_tree_nodes): a copy round whose history holds other
    // sources may verify them as one tree (each path on a lane of its own: checked below with DFlash2's trees).
    refuse(asked.ngram_tree_nodes != 0 && asked.ngram_draft_tokens == 0,
           "--ngram-tree-nodes needs n-gram copies (--ngram-draft-tokens)");
    refuse(asked.ngram_tree_nodes != 0 && (asked.ngram_tree_nodes < 4 || asked.ngram_tree_nodes > 32),
           "--ngram-tree-nodes must be 0 or in [4,32]");
    refuse_option(asked.ngram_batch_draft_tokens != 0, "ngram_batch_draft_tokens",
                  "is --ngram-draft-tokens auto's batch window, which Inkling 2 does not have");
    refuse_option(asked.ngram_archive_bytes != 0, "--ngram-archive-mib", kNoNgramArchive);
    // The resolved options carry 0 (below), and a start from them is the same start.
    refuse_option(asked.ngram_session_bytes != defaults.ngram_session_bytes && asked.ngram_session_bytes != 0,
                  "--ngram-session-mib", kNoNgramArchive);
    refuse_option(!asked.draft_model.empty() && asked.backend != SpeculativeBackend::DFlash2 && !asked.backend_auto,
                  "--draft-model", "names the DFlash2 drafter's companion artifact (--spec dflash2 or --spec auto)");
    refuse_option(asked.draft_min_p.has_value(), "--spec-min-p",
                  "tunes the Qwen families' rounds; Inkling 2's drafters draft --draft-tokens");
    // DFlash2 trees (--draft-tree-nodes, ProgramOptions::draft_tree_nodes): a one-row DFlash2 round may verify its
    // lattice's tree; the first entry sizes it (rounds of several rows verify chains), and auto takes kAutoTreeNodes
    // where trees run. Checked with the drafter below.
    const bool tree_table = std::any_of(asked.draft_tree_nodes.begin(), asked.draft_tree_nodes.end(),
                                        [](std::uint32_t nodes) { return nodes != 0; });
    refuse(tree_table && asked.draft_tree_auto, "--draft-tree-nodes auto takes no column table");
    refuse(tree_table && asked.draft_tree_nodes[0] == 0,
           "Inkling 2 verifies DFlash2 trees in one-row rounds only: the first --draft-tree-nodes entry sizes them");
    refuse_option(!tree_table && !asked.draft_tree_auto && asked.ngram_tree_nodes == 0 &&
                      asked.draft_tree_paths != defaults.draft_tree_paths,
                  "--draft-tree-paths", "bounds the paths of --draft-tree-nodes' and --ngram-tree-nodes' trees, which this "
                  "start verifies none of");
    refuse(options.max_context_auto && options.purpose != EnginePurpose::Generation,
           "--max-context auto sizes a generation server: causal scoring takes N");
    refuse(options.max_concurrency == 0 || options.max_concurrency > models::inkling2::kMaximumConcurrency,
           "max_concurrency must be 1-8");
    // 4,096: the fastest chunk measured on the prompt route (2026-11-21, infernix_bench C = 1, pp2048 / pp10000 tok/s:
    // 9,514 / 8,514 at 512, 13,827 / 12,851 at 1,024, 16,400 / 14,926 at 2,048, 16,387 / 16,312 at 4,096); every
    // chunk gives the same bits.
    if (options.prefill_chunk == 0) { options.prefill_chunk = models::inkling2::kDefaultPrefillChunk; }
    refuse(options.prefill_chunk > static_cast<std::uint32_t>(models::inkling2::kMaxPrefillChunk),
           "prefill chunks are at most 8191 columns");
    // The prefix cache (models/inkling2/program/prefix_cache.h): generation only, its snapshots born in the Host tier.
    // What it does not have is refused on every purpose.
    ContextCacheOptions& cache = options.context_cache;
    {
        const HybridPrefixCacheOptions& hybrid = cache.hybrid;
        refuse(hybrid.device_snapshot_slots.value_or(0U) != 0, "the prefix cache has no Device snapshot slots");
        refuse(hybrid.host_state_precision != HybridHostStatePrecision::Fp32,
               "the prefix cache keeps snapshot state exact (--cache-host-state fp32)");
        refuse(hybrid.tool_call_hold.value_or(std::chrono::milliseconds{0}).count() != 0,
               "the prefix cache has no tool-call holds");
    }
    if (options.purpose == EnginePurpose::Generation) {
        // The VRAM and RAM figures size --max-context auto, --kv-capacity auto (the KV pool the lanes share) and the
        // automatic Host tier (--host-context-mib auto); a start that sizes none of them would leave them unread.
        const bool sizes_vram = options.max_context_auto || options.kv_capacity.mode == KvCapacityMode::Automatic;
        refuse_option(options.vram_headroom_bytes.has_value() && !sizes_vram, "--vram-headroom-mib",
                      "sizes --max-context auto and --kv-capacity auto; this start sizes neither");
        refuse_option(options.vram_past_budget && !sizes_vram, "--vram-past-budget",
                      "widens the VRAM --max-context auto and --kv-capacity auto size from; this start sizes neither");
        // The reserve sizes an automatic Host tier and, under --ram-resize auto, is what any Host tier keeps free.
        refuse_option(options.ram_free_bytes != kDefaultRamFreeBytes &&
                          !(cache.enabled && (!cache.host_capacity_bytes.has_value() || options.ram_resize)),
                      "--ram-free-mib", "sizes the prefix cache's automatic Host tier (--host-context-mib auto) and the "
                      "RAM it keeps free under --ram-resize auto; this start has neither");
        // The lanes share the pool, which holds at least one request's whole context (a smaller one would be raised).
        refuse_option(options.kv_capacity.mode == KvCapacityMode::Explicit && !options.max_context_auto &&
                          options.kv_capacity.explicit_tokens < options.max_context,
                      "--kv-capacity N", "must hold one request's whole context (--max-context)");
    } else {
        // Causal scoring runs without the prefix cache, the drafter or the automatic sizings: as the other models
        // (normalize_engine_options), a scoring start with a generation configuration says what it leaves unused.
        std::string unused;
        const auto note = [&unused](const char* what) { unused += (unused.empty() ? "" : ", ") + std::string(what); };
        if (!cache.hybrid.persistent_file.empty()) { note("--prefix-cache-file"); }
        if (cache.host_capacity_bytes.value_or(0U) != 0) { note("--host-context-mib"); }
        if (cache.ssd_capacity_bytes != 0) { note("--ssd-context-gib"); }
        if (options.speculative.proposal_head == ProposalHead::Optimized) { note("--lm-head-draft"); }
        if (options.vram_headroom_bytes) { note("--vram-headroom-mib"); }
        if (options.vram_past_budget) { note("--vram-past-budget"); }
        if (options.ram_free_bytes != kDefaultRamFreeBytes) { note("--ram-free-mib"); }
        if (!unused.empty()) {
            report(options, "Inkling 2: causal scoring runs without the prefix cache, the drafter and the automatic "
                            "memory sizing: " + unused + " unused");
        }
        cache.enabled = false;
    }
    if (cache.enabled) {
        HybridPrefixCacheOptions& hybrid = cache.hybrid;
        refuse(cache.host_capacity_bytes && *cache.host_capacity_bytes == 0,
               "the prefix cache keeps its snapshots in the Host tier: --host-context-mib must be positive");
        hybrid.device_snapshot_slots   = 0U;
        hybrid.tool_call_hold          = std::chrono::milliseconds{0};
        // Idle-time prefill of finished turns (hybrid-prefix-cache-spec §7.9): the cache keeps prompt-computed state
        // only, so a next turn would otherwise prefill the previous reply again; the pass prefills it on the prompt
        // route, whose bits do not depend on where a call starts, so a turn resumed from it equals an uncached run. The
        // default quiet is 1 s, not Qwen3.5's 150 ms: a turn that arrives while the pass runs waits for its unit (the
        // whole reply) and then resumes in a narrow call, which costs ~125 ms at 122K (2026-11-26, a ~1.2K-token reply
        // on a 122K document: 258-288 ms to the first token against 201-221 ms without the pass at a 0.2 s pause, 159
        // against 200-221 ms at 3 s). Off by default on --lossless: the pass yields at a prefill unit, which that route
        // (340-450 tokens a second) takes seconds to finish.
        hybrid.next_turn_prefill_quiet = hybrid.next_turn_prefill_quiet.value_or(
            options.lossless ? std::chrono::milliseconds{0} : kInkling2NextTurnPrefillQuiet);
        refuse(hybrid.next_turn_prefill_quiet->count() < 0 ||
                   *hybrid.next_turn_prefill_quiet > std::chrono::milliseconds{3'600'000},
               "idle prefill quiet period must be in [0,3600000] ms");
        hybrid.max_new_taps            = hybrid.max_new_taps.value_or(8U);
        hybrid.tap_ladder_tokens = hybrid.tap_ladder_tokens.value_or(std::max<std::uint32_t>(4096U, 2U * options.prefill_chunk));
        hybrid.tap_min_gap_tokens = hybrid.tap_min_gap_tokens.value_or(std::max<std::uint32_t>(1024U, options.prefill_chunk));
    } else {
        cache.host_capacity_bytes = 0U;
    }
    SpeculativeOptions& spec = options.speculative;
    if (spec.backend_auto) {
        // As the Qwen families' --spec auto: the choice follows the drafter's --draft-tokens auto calibration.
        if (!spec.draft_tokens_auto) { throw std::invalid_argument("--spec auto chooses the drafter: it takes --draft-tokens auto"); }
        spec.backend_auto = false;
        if (options.purpose != EnginePurpose::Generation) {
            spec.backend = SpeculativeBackend::None;
        } else if (options.lossless || options.reference) {
            spec.backend = SpeculativeBackend::None;
            report(options, "Inkling 2: --spec auto: no speculation on the lossless and reference routes");
        } else if (!spec.draft_model.empty()) {
            // The DFlash2 companion --draft-model names: the drafter asked for.
            spec.backend = SpeculativeBackend::DFlash2;
            report(options, "Inkling 2: --spec auto drafts with the DFlash2 companion " +
                                spec.draft_model.filename().string() + " (--draft-model, --draft-tokens auto)");
        } else if (bundled_drafter) {
            // The bundled DSpark drafter before a companion beside the artifact: DFlash2 drafts faster on short contexts
            // but lost the agentic replay to DSpark (wall +2.4 % over three seeds, 2026-11-27; docs/inkling2-mini.md).
            spec.backend = SpeculativeBackend::DSpark;
            report(options, std::string("Inkling 2: --spec auto drafts with the bundled DSpark drafter (--draft-tokens "
                                        "auto)") +
                                (dflash2_companions.empty() ? ""
                                                            : "; a DFlash2 companion beside the artifact drafts with "
                                                              "--draft-model FILE"));
        } else if (dflash2_companions.size() == 1) {
            // No bundled drafter: the one DFlash2 companion beside the artifact (faster than plain decoding).
            spec.backend      = SpeculativeBackend::DFlash2;
            spec.draft_model  = dflash2_companions.front();
            report(options, "Inkling 2: --spec auto drafts with the DFlash2 companion " +
                                spec.draft_model.filename().string() + " beside the artifact (--draft-tokens auto)");
        } else if (dflash2_companions.size() > 1) {
            spec.backend = SpeculativeBackend::None;
            report(options, "Inkling 2: --spec auto: no drafter (the artifact bundles none and several DFlash2 "
                            "companions lie beside it: name one with --draft-model)");
        } else {
            spec.backend = SpeculativeBackend::None;
            report(options, "Inkling 2: --spec auto: no drafter (the artifact bundles none and no DFlash2 companion lies "
                            "beside it; convert with --components text,dspark, or --components dflash2)");
        }
    }
    if (spec.backend == SpeculativeBackend::DSpark || spec.backend == SpeculativeBackend::DFlash2) {
        const bool dflash2 = spec.backend == SpeculativeBackend::DFlash2;
        refuse(options.purpose != EnginePurpose::Generation, "Inkling 2's drafters draft for generation only");
        refuse(options.lossless, "--lossless has no speculation (no --spec dspark or dflash2)");
        refuse(dflash2 && spec.draft_model.empty(), "--spec dflash2 needs the drafter's companion (--draft-model FILE)");
        if (spec.draft_tokens_auto) {
            if (spec.draft_tokens == 0 || spec.draft_tokens > 7) { spec.draft_tokens = 7; } // the block less its anchor
        } else {
            refuse(spec.draft_tokens == 0 || spec.draft_tokens > 7, "Inkling 2's drafters draft 1-7 tokens a round");
        }
    } else if (spec.backend != SpeculativeBackend::None) {
        refuse(true, "--spec drafts with DSpark (--spec dspark) or a DFlash2 companion (--spec dflash2 --draft-model FILE)");
    } else {
        spec.draft_model.clear();
    }
    refuse_option(options.purpose == EnginePurpose::Generation && spec.proposal_head == ProposalHead::Optimized &&
                      spec.backend != SpeculativeBackend::DSpark && spec.backend != SpeculativeBackend::DFlash2,
                  "--lm-head-draft", "shortlists the drafts: this start runs no drafter (--spec auto finds none, or the "
                  "route has no speculation)");
    // Trees: each path of a one-row round's tree verifies on a lane of its own (the row's, or a shadow lane past
    // --max-concurrency), so a tree holds 2 .. min(--draft-tree-paths, 3, 9 - --max-concurrency) paths. The shadow lanes
    // copy the row's conv rings, windows and last pages, which the packed and vector-quantized storages' per-row flags
    // and windows do not follow. Whichever path a round keeps, its tokens are plain decoding's.
    using ops::inkling2::KvCodec;
    const KvCodec pool = models::inkling2::kv_codec(options.kv_cache).value_or(KvCodec::Bf16);
    const bool tree_storage = !(pool == KvCodec::Bf16Packed || pool == KvCodec::Vq2 || pool == KvCodec::Q4KeyVq2V ||
                                window_codec(options) == KvCodec::Bf16Packed);
    // --draft-tree-nodes auto (SpeculativeOptions::draft_tree_auto): DFlash2 trees of kAutoTreeNodes columns where a
    // start can verify them; elsewhere its rounds verify chains (a warning says why), and the resolved options carry
    // neither auto nor the paths it would have bounded, so a start from them is the same start.
    if (spec.draft_tree_auto) {
        const char* why = nullptr;
        if (options.purpose != EnginePurpose::Generation) {
            why = "causal scoring runs no speculation";
        } else if (spec.backend != SpeculativeBackend::DFlash2) {
            why = "trees verify a DFlash2 companion's drafts only (--spec dflash2 --draft-model FILE); DSpark's drafts "
                  "and plain decoding verify chains";
        } else if (tree_paths(options) < 2) {
            why = "a tree's side paths take lanes past --max-concurrency, and 8 leaves none";
        } else if (options.dynamic_ablation) {
            why = "--dynamic-ablation takes no trees";
        } else if (!tree_storage) {
            why = "trees need a KV storage without packed rows or vector codes (--kv-dtype bf16, int8, fp8, nvfp4 or "
                  "k8v4; --kv-window-dtype bf16 or int8)";
        }
        if (why != nullptr) {
            spec.draft_tree_auto = false;
            if (spec.ngram_tree_nodes == 0) { spec.draft_tree_paths = defaults.draft_tree_paths; }
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                               "Inkling 2: --draft-tree-nodes auto: rounds verify chains here (%s)", why);
        }
    }
    const bool draft_trees = tree_table || spec.draft_tree_auto;
    if (draft_trees || spec.ngram_tree_nodes != 0) {
        refuse(draft_trees && spec.backend != SpeculativeBackend::DFlash2,
               "--draft-tree-nodes verifies trees of DFlash2 drafts only (--spec dflash2): DSpark's drafts verify as "
               "chains");
        if (tree_table && (spec.draft_tree_nodes[0] < spec.draft_tokens + 2U || spec.draft_tree_nodes[0] > 32U)) {
            throw std::invalid_argument("Inkling 2: --draft-tree-nodes must be --draft-tokens + 2 (" +
                                        std::to_string(spec.draft_tokens + 2U) + ") to 32");
        }
        refuse(spec.draft_tree_paths < 2 || spec.draft_tree_paths > 8, "--draft-tree-paths must be 2..8");
        refuse(tree_paths(options) < 2, "a tree's side paths take lanes past --max-concurrency: trees need "
                                        "--max-concurrency 7 or less");
        refuse(options.dynamic_ablation, "--dynamic-ablation takes no trees (--draft-tree-nodes, --ngram-tree-nodes)");
        refuse(!tree_storage, "trees need a KV storage without packed rows or vector codes (--kv-dtype bf16, int8, fp8, "
                              "nvfp4 or k8v4; --kv-window-dtype bf16 or int8)");
        const std::uint32_t paths = tree_paths(options);
        spec.draft_tree_paths     = paths; // resolved (Engine::options(), the server's log); a start from it is the same
        std::string what;
        if (spec.ngram_tree_nodes != 0) { what = "n-gram trees of up to " + std::to_string(spec.ngram_tree_nodes); }
        if (draft_trees) {
            what += (what.empty() ? "DFlash2 trees of up to " : " and DFlash2 trees of up to ") +
                    std::to_string(dflash2_tree_nodes(spec));
        }
        report(options, "Inkling 2: a one-row round may verify " + what + " columns (" + std::to_string(paths) +
                            " paths at most, each on a lane of its own: " + std::to_string(paths - 1U) +
                            " shadow lane" + (paths == 2U ? "" : "s") + " past --max-concurrency) when its measured "
                            "cost per expected token is lower; the output is plain decoding's" +
                            (spec.draft_tree_auto ? "; --draft-tree-nodes auto: 16 columns, the size measured" : ""));
    }
    if (spec.ngram_draft_tokens != 0) {
        report(options, "Inkling 2: --ngram-draft-tokens " + std::to_string(spec.ngram_draft_tokens) +
                            ": a one-row round may verify a copy of up to that many drafts from the request's own "
                            "history (minimum match " + std::to_string(spec.ngram_min_match) + " tokens) " +
                            (spec.backend == SpeculativeBackend::None ? "instead of a plain round"
                                                                      : "instead of the drafter's block") +
                            ", when its measured cost per expected token is lower");
    }
    options.speculative.ngram_session_bytes = 0;
    return options;
}

Inkling2Instance::Inkling2Instance(std::unique_ptr<models::inkling2::Model> source, const EngineOptions& options)
    : model(std::move(source)), parameters(*model), frontend(model->resources(), frontend_options(*model, options)),
      capacity(options.max_context) {}

Inkling2Instance::~Inkling2Instance() {
    // The Program first (it reads the Model's weights until it ends), then the Model back to the host's shelf.
    program.reset();
    if (shelf && shelf_key && model) { shelf->keep(std::move(*shelf_key), std::move(model)); }
}

namespace {

// The largest context one request may hold: the KV pool of that one context (an explicit --kv-capacity's pool, which
// the start allocates whatever the context: pool_pages) fits beside the weights in `free_bytes` less the display
// headroom (the --max-concurrency lanes share the pool, so a lone request may fill it), up to the model's positions
// and an explicit --kv-capacity, on the 64-position page grid; empty when none fits. `vision_host`: the tower's pinned
// groups, as the Program plans them.
std::optional<std::uint32_t> largest_context(const EngineOptions& options, const models::inkling2::Config& config,
                                             const models::inkling2::VisionHostWeights* vision_host,
                                             std::uint32_t lora_rank, std::uint64_t free_bytes, std::uint64_t headroom) {
    const auto fits = [&](std::uint32_t context) {
        EngineOptions trial                      = options;
        trial.max_context                        = context;
        models::inkling2::ProgramOptions program = program_options(trial, lora_rank);
        program.vision_host                      = vision_host;
        if (options.kv_capacity.mode == KvCapacityMode::Explicit && !program.causal_scoring) {
            program.kv_pages = pool_pages(trial, program, config, free_bytes, headroom);
        }
        return models::inkling2::Program::plan_device(program, config).fixed_bytes() + headroom <= free_bytes;
    };
    std::uint32_t upper = config.text.max_position_embeddings;
    if (options.kv_capacity.mode == KvCapacityMode::Explicit) { upper = std::min(upper, options.kv_capacity.explicit_tokens); }
    const auto found = largest_fitting_context(upper, std::min(options.max_context, upper), fits);
    if (!found) { return std::nullopt; }
    const std::uint32_t unit = static_cast<std::uint32_t>(ops::inkling2::kKeyUnit);
    return *found >= unit ? *found / unit * unit : *found;
}

} // namespace

ConstructedInkling2 construct_inkling2(const EngineOptions& requested, DeviceContext& device, EnginePlan* planned,
                                       const std::shared_ptr<ModelShelf>& shelf) {
    const auto start = std::chrono::steady_clock::now();
    const artifact::Reader reader(requested.artifact_path);
    if (!models::inkling2::is_inkling2(reader)) { throw std::invalid_argument("artifact is not Inkling2LoopForCausalLM"); }
    EngineOptions options    = requested; // --max-context auto resolves below
    models::LoadOptions load = models::load_options(options, models::Architecture::Inkling2Loop);
    // A start on an EngineHost takes the Model the host kept for these weights (model_shelf.h), before the free memory
    // is read (a kept Model of other weights is freed there), and binds its own --lora and --ablate to it. A start that
    // fails before its instance holds the Model gives it back.
    std::optional<ModelKey> key;
    std::unique_ptr<models::inkling2::Model> kept;
    if (shelf && planned == nullptr) {
        key  = model_key(models::Architecture::Inkling2Loop, options, load, reader);
        kept = shelf->take_inkling2(*key);
    }
    struct GiveBack {
        const std::shared_ptr<ModelShelf>& shelf;
        std::optional<ModelKey>& key;
        std::unique_ptr<models::inkling2::Model>& model;
        ~GiveBack() {
            if (model && shelf && key) { shelf->keep(*key, std::move(model)); }
        }
    } give_back{shelf, key, kept};
    if (kept) { models::inkling2::adopt_options(*kept, load); }
    const bool reused = kept != nullptr;
    std::optional<models::inkling2::LoadPlan> load_plan;
    if (!reused) { load_plan.emplace(models::inkling2::plan_load(reader, load)); }
    const VramSnapshot vram  = open_vram_budget_source(device.device, options.vram_past_budget)->query();
    const std::uint64_t headroom =
        expert_offload::display_headroom(vram.display, false, options.vram_headroom_bytes);
    // --lora's factors and --ablate's direction, allocated with the Parameters after the free memory is read below.
    const models::inkling2::LoraBinding* lora_binding = reused ? kept->lora() : load_plan->lora();
    const models::AblateSidecarBinding* ablate_binding = reused ? kept->ablate() : load_plan->ablate();
    const std::uint32_t lora_rank = lora_binding != nullptr ? lora_binding->padded_rank : 0;
    const std::uint64_t adapter_bytes = (lora_binding != nullptr ? lora_binding->device_bytes(options.lossless) : 0) +
                                        (ablate_binding != nullptr ? ablate_binding->device_bytes() : 0);
    // What the pool and --max-context auto size in, as the Qwen3.5 family's start reads it (kv_sizing_bytes): an
    // automatic capacity's headroom off free device memory and the budget margin off the OS budget, not stacked; less
    // the adapters, allocated with the Parameters. `retry`: the startup retry's extra headroom.
    const bool automatic = options.kv_capacity.mode == KvCapacityMode::Automatic;
    const auto sizing_of = [&](const VramSnapshot& s, std::uint64_t retry) -> std::uint64_t {
        return inkling2_kv_fit_bytes(s, automatic, headroom, retry, adapter_bytes);
    };
    if (planned != nullptr) {
        const models::inkling2::LoadPlan& plan = *load_plan;
        // Engine::plan: the memory a start reads after its weights (their allocations in whole pages, and the kernel
        // images), so the largest context and the pool are the start's.
        const std::vector<std::uint64_t> allocations = plan.device_allocations();
        const std::uint64_t sizing_after =
            planned_free_after_weights(kv_sizing_bytes(vram, automatic, static_cast<std::size_t>(headroom), 0),
                                       planned_start_device_bytes(allocations), adapter_bytes);
        const auto* vision_host        = plan.vision_host() ? &*plan.vision_host() : nullptr;
        planned->max_context = largest_context(options, plan.config(), vision_host, lora_rank, sizing_after, headroom);
        if (options.max_context_auto) {
            if (!planned->max_context) {
                plan_refuse(*planned, "--max-context auto: no context fits beside the weights in the free VRAM");
            } else {
                options.max_context = *planned->max_context;
            }
        }
        models::inkling2::ProgramOptions program = program_options(options, lora_rank);
        program.vision_host                      = vision_host;
        if (!program.causal_scoring) { program.kv_pages = pool_pages(options, program, plan.config(), sizing_after, headroom); }
        const models::inkling2::ProgramDevicePlan device_plan = models::inkling2::Program::plan_device(program, plan.config());
        planned->architecture                   = std::string(models::architecture_name(models::Architecture::Inkling2Loop));
        planned->vram.weights_bytes             = plan.device_bytes();
        if (adapter_bytes != 0) { planned->vram.adapter_bytes = adapter_bytes; }
        planned->vram.kv_bytes                  = device_plan.kv;
        planned->vram.kv_tokens                 = static_cast<std::uint32_t>(pool_tokens(device_plan.kv_pages));
        planned->vram.minimum_reservation_bytes = device_plan.fixed_bytes();
        planned->vram.workspace_bytes           = device_plan.workspace;
        planned->vram.planned_bytes =
            planned->vram.weights_bytes + planned_beside_weights_bytes(planned->vram) + device_plan.fixed_bytes();
        planned->vram.headroom_bytes = headroom;
        // The readings the plan was made against, and whether the start fits them (an explicit --max-context,
        // --kv-capacity or --max-concurrency that does not fit is refused here, as its start would fail).
        const HostMemorySnapshot host = host_memory_snapshot();
        plan_readings(*planned, device.props.name, vram, host, options);
        // Against what the pool was sized in, as the start checks it: the memory after the weights' pages and the
        // adapters (checked against the weights' bytes alone, a plan passed a context the start then refused).
        const std::uint64_t needed = device_plan.fixed_bytes() + headroom;
        planned->vram.left_bytes   = sizing_after > needed ? sizing_after - needed : 0;
        if (needed > sizing_after) {
            // Needed rounded up and free rounded down, so a shortfall under 1 MiB still reads as one.
            plan_refuse(*planned, "the KV pool, the lanes' state and the workspaces need " +
                                      std::to_string((needed + (1ULL << 20U) - 1) >> 20U) + " MiB with the display "
                                      "headroom beside the weights, and " + std::to_string(sizing_after >> 20U) +
                                      " MiB of VRAM is free");
        }
        // RAM: the weights the load pins (the vision tower offloaded with --vision-offload on) and the Host tier.
        const std::uint64_t pinned = plan.materialization().pinned_capacity_bytes;
        if (pinned != 0) { planned->ram.pinned_bytes = pinned; }
        std::uint64_t host_tier = 0;
        if (program.prefix_cache) {
            host_tier                       = cache_host_tier(options, pinned, vram, false).bytes;
            planned->ram.host_context_bytes = host_tier;
        }
        planned->ram.planned_bytes      = pinned + host_tier;
        const std::uint64_t spare       = host.available_physical > options.ram_free_bytes
                                              ? host.available_physical - options.ram_free_bytes
                                              : 0U;
        planned->ram.left_bytes         = spare > planned->ram.planned_bytes ? spare - planned->ram.planned_bytes : 0U;
        if (planned->ram.planned_bytes > spare) {
            plan_refuse(*planned, "the pinned weights and the Host tier need " +
                                      std::to_string(planned->ram.planned_bytes >> 20U) + " MiB of RAM, and " +
                                      std::to_string(spare >> 20U) + " MiB is available beyond --ram-free-mib");
        }
        return {};
    }
    // --chat-template is read before the weights load, so a file that cannot be read fails the start at once (a
    // template that does not parse still fails when the frontend is built, after the load).
    std::string template_override;
    if (!options.chat_template_path.empty()) { template_override = read_text(options.chat_template_path); }
    const std::uint64_t pinned_bytes =
        reused ? kept->storage_stats().pinned_bytes : load_plan->materialization().pinned_capacity_bytes;
    // The kernel images load beside the weights: the RAM plan above counted them as the process's growth.
    ops::KernelImagesLoad kernel_images(device.device);
    std::unique_ptr<models::inkling2::Model> model;
    if (reused) {
        model = std::move(kept);
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Debug,
                           "Inkling 2: weights kept on the EngineHost by an earlier Engine (%.1f GiB), not read again",
                           static_cast<double>(model->device_weight_bytes()) / (1024.0 * 1024.0 * 1024.0));
    } else {
        model = models::inkling2::materialize_model(std::move(*load_plan), device, &options.startup_observer);
    }
    struct GiveBackLoaded { // a Model loaded on the host goes to its shelf too if the start fails from here
        const std::shared_ptr<ModelShelf>& shelf;
        std::optional<ModelKey>& key;
        std::unique_ptr<models::inkling2::Model>& model;
        ~GiveBackLoaded() {
            if (model && shelf && key) { shelf->keep(*key, std::move(model)); }
        }
    } give_back_loaded{shelf, key, model};
    device.synchronize();
    report_kernel_images(options, kernel_images.finish());
    const auto* vision_host = model->vision_host() ? &*model->vision_host() : nullptr;
    if (options.max_context_auto) {
        const VramSnapshot after = open_vram_budget_source(device.device, options.vram_past_budget)->query();
        const auto context = largest_context(options, model->config(), vision_host, lora_rank, sizing_of(after, 0), headroom);
        if (!context) { throw std::runtime_error("--max-context auto: no context fits beside the weights in the free VRAM"); }
        options.max_context = *context;
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "--max-context auto: %u tokens, the largest context one request holds here (the %u lanes "
                           "share the KV pool)",
                           options.max_context, options.max_concurrency);
    }
    models::inkling2::ProgramOptions program = program_options(options, lora_rank);
    program.vision_host                      = vision_host;
    // An automatic Host tier (sized below from the RAM free now): trimmed after the start and grown as RAM frees under
    // --ram-resize auto.
    const bool host_auto = program.prefix_cache && !options.context_cache.host_capacity_bytes;
    // What the pool was sized from and the headroom it kept (a startup retry adds to it), for the KV capacity's
    // resolution below.
    std::uint64_t pool_sizing_bytes = 0, pool_headroom = headroom;
    if (!program.causal_scoring) {
        const VramSnapshot now = open_vram_budget_source(device.device, options.vram_past_budget)->query();
        if (program.prefix_cache) {
            const HostTier tier                       = cache_host_tier(options, pinned_bytes, now, true);
            options.context_cache.host_capacity_bytes = tier.bytes;
            program.prefix_host_bytes                 = tier.bytes;
            program.prefix_host_ceiling_bytes         = tier.ceiling;
            // The resolved options name the growth room as the Qwen families' do (the server's startup line).
            options.context_cache.host_growth_capacity_bytes.reset();
            if (tier.ceiling > tier.bytes) { options.context_cache.host_growth_capacity_bytes = tier.ceiling; }
        }
        pool_sizing_bytes = sizing_of(now, 0);
        program.kv_pages  = pool_pages(options, program, model->config(), pool_sizing_bytes, headroom);
        const models::inkling2::ProgramDevicePlan sized = models::inkling2::Program::plan_device(program, model->config());
        // An explicit context or capacity that does not fit is refused here, with its figures, before any allocation:
        // checked against what the pool was sized in (an automatic pool always fits it, unless one lane's context
        // alone does not).
        const std::uint64_t free_now = pool_sizing_bytes;
        if (sized.fixed_bytes() + headroom > free_now) {
            const std::uint64_t mib = 1ULL << 20U;
            throw std::runtime_error(
                "Inkling 2: the KV pool (" + std::to_string(pool_tokens(sized.kv_pages)) + " tokens, " +
                std::to_string(sized.kv / mib) + " MiB), the lanes' state and the workspaces need " +
                std::to_string((sized.fixed_bytes() + headroom + mib - 1) / mib) + " MiB with the display headroom beside the " +
                "weights, and " + std::to_string(free_now / mib) + " MiB of VRAM is free: lower --max-context or " +
                "--kv-capacity (--max-context auto takes the largest that fits)");
        }
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        const std::uint64_t cached = sized.kv_pages - 1U > models::inkling2::pages_per_lane(options.max_context)
                                         ? sized.kv_pages - 1U - models::inkling2::pages_per_lane(options.max_context)
                                         : 0U;
        if (program.prefix_cache) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "Inkling 2: KV pool: %llu tokens (%.1f GiB) the %u lanes share, one request's context "
                               "and %llu pages more for cached blocks; Host tier %.1f GiB",
                               static_cast<unsigned long long>(pool_tokens(sized.kv_pages)),
                               static_cast<double>(sized.kv) / kGiB, options.max_concurrency,
                               static_cast<unsigned long long>(cached), static_cast<double>(program.prefix_host_bytes) / kGiB);
        } else {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "Inkling 2: KV pool: %llu tokens (%.1f GiB) the %u lanes share (no prefix cache: a paused "
                               "request replays its whole ledger)",
                               static_cast<unsigned long long>(pool_tokens(sized.kv_pages)),
                               static_cast<double>(sized.kv) / kGiB, options.max_concurrency);
        }
    }
    const auto& packed = model->packed();
    if (packed.source_bytes != 0) {
        constexpr double kMiB = 1024.0 * 1024.0;
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Debug,
                           "packed BF16 weights: %zu matrices, %.0f MiB -> %.0f MiB (bf16_p12, %llu escapes) in %.0f ms",
                           packed.parents.size(), packed.source_bytes / kMiB, packed.storage.bytes / kMiB,
                           static_cast<unsigned long long>(packed.escapes), packed.seconds * 1000.0);
    }
    if (const auto& q8 = model->q8(); q8.source_bytes != 0) {
        constexpr double kMiB = 1024.0 * 1024.0;
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Debug,
                           "8-bit weights: %zu matrices, %.0f MiB -> %.0f MiB (q8_g32_fp16) in %.0f ms",
                           q8.parents.size(), q8.source_bytes / kMiB, q8.storage.bytes / kMiB, q8.seconds * 1000.0);
    }
    EngineOptions resolved = options;
    auto instance          = std::make_unique<Inkling2Instance>(std::move(model), resolved);
    if (key) {
        instance->shelf     = shelf;
        instance->shelf_key = key;
    }
    // --lora / --ablate: what the start applied (the factors and the direction were allocated with the Parameters).
    if (const auto* lora = instance->model->lora()) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info, "LoRA adapter %s: %s; %llu MiB of VRAM",
                           lora->adapter->weights_path().parent_path().string().c_str(), lora->describe().c_str(),
                           static_cast<unsigned long long>((instance->parameters.lora->factors.bytes + (1U << 20) - 1) >> 20));
    }
    if (const auto* ablate = instance->model->ablate()) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info, "ablation sidecar %s: %s",
                           ablate->path.string().c_str(), ablate->describe().c_str());
        if (const std::string warning = ablate->artifact_mismatch(instance->model->info().artifact_id); !warning.empty()) {
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning, "%s", warning.c_str());
        }
    }
    if (!options.chat_template_path.empty()) {
        models::inkling2::FrontendResources resources = instance->model->resources();
        resources.chat_template_jinja                 = template_override;
        instance->frontend = models::inkling2::Frontend(resources, frontend_options(*instance->model, options));
    }
    // --dynamic-ablation on: the sidecar's gate, and the token that ends a message (a gated prompt's probe reads its
    // last one).
    if (program.dynamic_ablation) {
        const auto* ablate = instance->model->ablate();
        if (ablate == nullptr || !ablate->sidecar.gate) {
            throw std::invalid_argument("--dynamic-ablation on needs a sidecar with a gate (" +
                                        options.ablate_sidecar_path.string() +
                                        " has none; tools/ablate's gate command adds one, docs/ablate.md)");
        }
        const auto& tokenizer = instance->model->resources().tokenizer;
        const auto* user        = tokenizer->find_added_token("<|message_user|>");
        const auto* end_message = tokenizer->find_added_token("<|end_message|>");
        if (user == nullptr || end_message == nullptr) {
            throw std::invalid_argument("--dynamic-ablation: the tokenizer lacks <|message_user|> or <|end_message|>");
        }
        program.gate_user_token = static_cast<TokenId>(user->id);
        program.gate_end_token  = static_cast<TokenId>(end_message->id);
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "--dynamic-ablation on: each request runs on the stock model unless its gate score (%zu "
                           "layer(s), at the end of one of its user messages) reaches %.6g with thinking off or %.6g on, "
                           "and then with the sidecar's cut (its conversation's later requests too)",
                           ablate->sidecar.gate->layers.size(), ablate->sidecar.gate->threshold_off,
                           ablate->sidecar.gate->threshold_on);
    }
    // This process's device memory (DXGI's local usage where the OS reports it, else the drop in free memory): under
    // --vram-past-budget cudaMemGetInfo stops at the OS budget, so what the Program took read short there.
    const std::unique_ptr<VramBudgetSource> usage_source = open_vram_budget_source(device.device);
    const auto device_use = [&]() -> std::uint64_t {
        const VramSnapshot s = usage_source->query();
        if (s.has_local_usage) { return s.local_usage; }
        std::size_t free = 0, total = 0;
        (void)cudaMemGetInfo(&free, &total);
        return total - free;
    };
    std::uint64_t used_before_program = device_use();
    try {
        instance->program = std::make_unique<models::inkling2::Program>(instance->parameters, device, program);
    } catch (const DeviceMemoryExhausted& error) {
        // An automatic pool that met device memory the plan does not count (the driver's own, a graph's) starts once
        // more with 1 GiB more headroom, so fewer KV pages, as the Qwen families' startup retries; an explicit size
        // cannot shrink. Caught by type (GraphMemoryExhausted is one): every device allocation's and every graph
        // instantiation's shortage throws it, and its message names no CUDA error.
        const std::string what = error.what();
        if (program.causal_scoring || options.kv_capacity.mode != KvCapacityMode::Automatic) { throw; }
        (void)cudaGetLastError(); // an allocation failure is not sticky; clear its record
        constexpr std::uint64_t kRetryHeadroom = 1ULL << 30U;
        const VramSnapshot now       = open_vram_budget_source(device.device, options.vram_past_budget)->query();
        pool_sizing_bytes = sizing_of(now, kRetryHeadroom);
        pool_headroom     = headroom + kRetryHeadroom;
        program.kv_pages  = pool_pages(options, program, instance->model->config(), pool_sizing_bytes, pool_headroom);
        const models::inkling2::ProgramDevicePlan retried =
            models::inkling2::Program::plan_device(program, instance->model->config());
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                           "Inkling 2: %s at startup; retrying with %llu MiB more VRAM headroom (a smaller automatic KV "
                           "pool: %llu tokens)",
                           what.c_str(), static_cast<unsigned long long>(kRetryHeadroom >> 20U),
                           static_cast<unsigned long long>(pool_tokens(retried.kv_pages)));
        used_before_program = device_use();
        instance->program = std::make_unique<models::inkling2::Program>(instance->parameters, device, program);
    }
    {
        // What the Program took (its buffers, the KV pool and the startup graphs) against what its plan counts.
        const std::uint64_t used_after_program = device_use();
        const models::inkling2::ProgramDevicePlan& planned_device = instance->program->device_plan();
        constexpr double kMiB = 1024.0 * 1024.0;
        const std::uint64_t taken = used_after_program > used_before_program ? used_after_program - used_before_program : 0U;
        // The plan's share the Program did not take is kept for its later allocations (the graphs instantiated as
        // rounds first need them, the driver's own): the memory map shows it apart from the free memory.
        instance->program->set_reserved_bytes(planned_device.fixed_bytes() > taken ? planned_device.fixed_bytes() - taken : 0U);
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Debug,
                           "Inkling 2: the Program took %.0f MiB of device memory; its plan counts %.0f MiB (%.0f MiB of "
                           "it the CUDA graphs' allowance)",
                           static_cast<double>(taken) / kMiB, static_cast<double>(planned_device.fixed_bytes()) / kMiB,
                           static_cast<double>(planned_device.graphs) / kMiB);
        // The KV capacity's resolution, which the Engine lays over the Program's memory summary (with_kv_capacity) for
        // the metrics, the request log and the startup lines, as the Qwen families fill theirs: the requested mode
        // (auto stays auto), the pool's pages in the occupied-pages gauge's unit (the scratch page holds nothing; fixed
        // at startup, so its maximum too), the bytes the plan counted and what the pool was sized from; the automatic
        // headroom is set below; the planned slack is what the pool was sized from less the plan's bytes, as Flash-Next
        // reports it. The minimum reservation has no Inkling counterpart: left 0.
        KvCapacityResolution& resolution = instance->kv_capacity_resolution;
        resolution.mode                  = options.kv_capacity.mode;
        resolution.main_page_groups      = planned_device.kv_pages > 0 ? planned_device.kv_pages - 1U : 0U;
        resolution.maximum_main_page_groups             = resolution.main_page_groups;
        resolution.resolved_tokens                      = static_cast<std::uint32_t>(pool_tokens(planned_device.kv_pages));
        resolution.bytes_per_additional_main_page_group = static_cast<std::size_t>(planned_device.page_bytes);
        resolution.runtime_reservation_bytes            = static_cast<std::size_t>(planned_device.fixed_bytes());
        resolution.available_after_weights_bytes        = static_cast<std::size_t>(pool_sizing_bytes);
        resolution.planned_slack_bytes                  = pool_sizing_bytes > planned_device.fixed_bytes()
                                                              ? static_cast<std::size_t>(pool_sizing_bytes - planned_device.fixed_bytes())
                                                              : 0U;
        resolution.available_after_startup_bytes =
            free_device_bytes(open_vram_budget_source(device.device, options.vram_past_budget)->query());
    }
    // The headroom an automatic pool kept free, which the memory map shows (EngineCore's metrics read it here): a
    // startup retry's included, as the Qwen families report theirs.
    if (automatic && !program.causal_scoring) {
        instance->kv_capacity_resolution.automatic_headroom_bytes = static_cast<std::size_t>(pool_headroom);
    }
    // --prefix-cache-file: the Host tier restored from a file written for this artifact and these options (the KV
    // format, the drafter, the 8-bit weights and the experts' prompt activations change what the cache holds).
    LoadSummary::PrefixCacheRestore restore;
    if (program.prefix_cache && !options.context_cache.hybrid.persistent_file.empty()) {
        std::string signature = "inkling2";
        signature += ";q8=" + std::to_string(options.q8_weights ? 1 : 0);
        // The experts' prompt arithmetic, and since 2026-12-05 decode and verification's A16 under every option (states
        // saved before it, when decode followed the checkpoint, read as another configuration).
        signature += options.a8_activations                                ? ";experts=a8"
                     : options.expert_a16_activations && program.prompt_a4r3 ? ";experts=a4r3"
                     : options.expert_a16_activations                        ? ";experts=a16"
                                                                             : ";experts=checkpoint";
        signature += ";decode_experts=a16";
        signature += ";vision=" + std::to_string(options.enable_vision ? 1 : 0);
        // The prompt attention's paths change the KV and state that prompts write.
        signature += ";prompt=" + std::to_string(program.prompt_pv16 ? 1 : 0) + std::to_string(program.prompt_int8_scores ? 1 : 0);
        signature += ";window=" + std::to_string(static_cast<int>(program.window_codec)); // the windows' storage
        // A DFlash2 drafter's rings ride in every snapshot: they belong to that companion artifact.
        if (const auto& draft = instance->model->info().draft_artifact_id) {
            signature += ";draft=";
            for (const std::byte byte : *draft) {
                constexpr char kHex[] = "0123456789abcdef";
                signature += kHex[std::to_integer<unsigned>(byte) >> 4U];
                signature += kHex[std::to_integer<unsigned>(byte) & 15U];
            }
        }
        const runtime::prefix_cache::PersistResult loaded = instance->program->attach_prefix_cache_file(
            options.context_cache.hybrid.persistent_file, hybrid_cache_fingerprint(options, signature, device.props),
            options.startup_observer);
        restore = LoadSummary::PrefixCacheRestore{
            .attempted           = true,
            .restored            = loaded.ok,
            .message             = loaded.message,
            .blocks              = loaded.blocks,
            .snapshots           = loaded.snapshots,
            .bytes               = loaded.bytes,
            .seconds             = loaded.seconds,
            .saved_blocks        = loaded.saved_blocks,
            .saved_snapshots     = loaded.saved_snapshots,
            .required_host_bytes = loaded.required_host_bytes,
            .host_bytes          = loaded.host_bytes,
        };
    }
    // --ram-resize auto: the Host tier follows the RAM other programs need (an automatic tier also trims to the reserve
    // after the start and grows into its room as RAM frees), as the Qwen families' do.
    if (options.ram_resize && program.prefix_cache && !program.causal_scoring) {
        instance->program->start_ram_resize(options.ram_free_bytes, host_auto);
    }

    const auto& stats = instance->model->storage_stats();
    const auto& text  = instance->model->config().text;
    LoadSummary summary;
    summary.architecture         = std::string(models::architecture_name(models::Architecture::Inkling2Loop));
    summary.model_name           = instance->model->info().name;
    summary.load_seconds         = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    // A start that took a kept Model read and uploaded nothing.
    summary.weights_reused       = reused;
    summary.upload_seconds       = reused ? 0.0 : stats.upload_seconds;
    summary.artifact_bytes_read  = reused ? 0U : stats.read_bytes;
    summary.host_to_device_bytes = reused ? 0U : stats.h2d_bytes;
    summary.peak_staging_bytes   = reused ? 0U : stats.peak_staging_bytes;
    summary.device_object_count  = stats.device_object_count;
    summary.host_object_count    = stats.host_object_count;
    summary.weight_formats       = {"bf16", "fp32", "nvfp4_mul", "fp8_e4m3fn_g32_e8m0"};
    if (instance->model->packed().source_bytes != 0) { summary.weight_formats.push_back("bf16_p12"); }
    if (instance->model->q8().source_bytes != 0) { summary.weight_formats.push_back("q8_g32_fp16"); }
    summary.fast_paths_disabled  = !options.fast_paths;
    for (const FastPath path : kFastPaths) {
        if (selects(options, path)) { summary.fast_paths.push_back(fast_path_name(path)); }
        if (registered(options, path)) { summary.fast_paths_applicable.push_back(fast_path_name(path)); }
    }
    summary.request_invariant    = true; // every route is column-invariant and the decode rows independent
    summary.prefix_cache         = std::move(restore);
    if (const auto* lora = instance->model->lora()) {
        summary.lora_adapter = lora->adapter->weights_path().parent_path().string() + ": " + lora->describe();
    }
    if (const auto* ablate = instance->model->ablate()) {
        summary.ablate_sidecar = ablate->path.string() + ": " + ablate->describe();
    }
    summary.dynamic_ablation = options.dynamic_ablation;

    ModelMetadata metadata;
    metadata.model_id       = instance->model->info().name;
    metadata.vocab_size     = text.vocab_size;
    metadata.embedding_size = text.hidden_size;
    metadata.native_context = text.max_position_embeddings;
    metadata.weights_id     = "nvfp4_mul";
    metadata.weight_bytes   = instance->model->device_weight_bytes();
    return {std::move(instance), std::move(summary), std::move(metadata), std::move(resolved)};
}

} // namespace infernix::runtime
