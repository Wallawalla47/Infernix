#include "runtime/engine/muse_glimmer_instance.h"

#include "core/device.h"
#include "core/host_memory.h"
#include "core/startup.h"
#include "models/muse_glimmer/vision/tower.h"
#include "core/vram_budget.h"
#include "models/muse_glimmer/execution/dflash2_drafter.h"
#include "models/muse_glimmer/execution/dflash2_parameters.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/engine_plan.h"
#include "runtime/engine/expert_memory.h"
#include "runtime/engine/instance_common.h"
#include "runtime/engine/kv_capacity.h"
#include "runtime/engine/model_instance.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::runtime {
namespace {

using namespace models::muse_glimmer;

// A prompt call's columns: the trunk's widest (residual_rms_fused.h) is the window.
constexpr std::uint32_t kDefaultChunk = 2048, kSharedChunk = 1024; // a request alone, and one beside others
constexpr std::uint32_t kMaximumChunk = kTargetWindow;
constexpr std::uint32_t kLosslessChunk = 256; // a call's exact attention over a long context stays well below a second
constexpr std::uint32_t kScoreRows    = 64;
constexpr std::uint32_t kAutoTreeNodes = 16; // --draft-tree-nodes auto: a main chain of 7 drafts and 8 columns beside it
// What the kernels' images take as they load, beyond the pages planned_start_device_bytes counts.
constexpr std::uint64_t kKernelAllowance = 16ULL << 20, kLosslessKernelAllowance = 64ULL << 20;
// A captured graph's executable: an estimate until the start measures them (MemorySummary names both).
constexpr std::uint64_t kGraphAllowance = 3ULL << 20;

void refuse(bool condition, const char* what) {
    if (condition) { throw std::invalid_argument(std::string("Muse Glimmer 1.5: ") + what); }
}

// The fast paths, all of prompt calls: the two over an INT8 history need one.
constexpr std::array kPaths{FastPath::PromptA4Residual, FastPath::PromptInt8Scores, FastPath::PromptPv8};
bool applies(FastPath path, const EngineOptions& o) {
    return !o.lossless && (path == FastPath::PromptA4Residual || o.kv_cache == KvCacheStorage::Int8Group64);
}
bool listed(const std::vector<FastPath>& paths, FastPath path) { return std::ranges::find(paths, path) != paths.end(); }

// A path runs on the default route and where --fast-path names it.
bool runs(FastPath path, const EngineOptions& o) {
    return applies(path, o) && (listed(o.fast_path_candidates, path) || (o.fast_paths && !listed(o.fast_path_exclusions, path)));
}
std::vector<std::string> names(const EngineOptions& o, bool (*chosen)(FastPath, const EngineOptions&)) {
    std::vector<std::string> out;
    for (const FastPath path : kPaths) {
        if (chosen(path, o)) { out.emplace_back(fast_path_name(path)); }
    }
    return out;
}

std::string resource(const artifact::MaterializedArtifact& backing, artifact::ObjectHandle handle) {
    const auto bytes = backing.host_bytes(handle);
    return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

FrontendResources frontend_resources(const artifact::MaterializedArtifact& backing, const TextResources& refs, std::string chat_template) {
    return {resource(backing, refs.tokenizer), resource(backing, refs.tokenizer_config), resource(backing, refs.generation_config),
            chat_template.empty() ? resource(backing, refs.chat_template) : std::move(chat_template)};
}

constexpr std::uint64_t text_parameters() noexcept {
    constexpr std::uint64_t hidden = kTargetHiddenSize;
    constexpr std::uint64_t q = kTargetQueryHeads * kTargetHeadDim, kv = kTargetKvHeads * kTargetHeadDim;
    constexpr std::uint64_t block = hidden * (4 + 3 * q + 2 * kv + 3 * kTargetIntermediate);
    return 2 * hidden * kTargetVocabSize + hidden + kTargetLayers * block;
}

std::string hex_id(const artifact::Reader& reader) {
    std::string out;
    append_hex(out, reader.artifact_id());
    return out;
}

} // namespace

bool artifact_is_muse_glimmer(const artifact::Reader& reader) noexcept {
    try {
        const auto& components = reader.directory().components;
        const auto text        = components.find("text");
        if (text == components.end()) { return false; }
        const auto& config = text->second.config;
        const auto kind    = config.find("model_type");
        return kind != config.end() && kind->is_string() && kind->get_ref<const std::string&>() == kTextModelType;
    } catch (...) { return false; }
}

bool artifact_has_muse_glimmer_drafter(const artifact::Reader& reader) noexcept {
    return artifact_is_muse_glimmer(reader) && reader.directory().components.contains("dflash2");
}

EngineOptions normalize_muse_glimmer_options(EngineOptions o, bool bundled) {
    const bool scoring = o.purpose == EnginePurpose::CausalScoring;
    if (o.kv_cache_auto) { o.kv_cache = o.lossless || o.reference ? KvCacheStorage::BFloat16 : KvCacheStorage::Int8Group64; }
    o.kv_cache_auto = false;
    refuse(o.artifact_path.empty(), "an artifact is required");
    refuse(o.max_concurrency == 0 || o.max_concurrency > kMaxLanes, "--max-concurrency must be in [1,8]");
    refuse(o.decision_lanes >= o.max_concurrency && o.decision_lanes != 0, "--decision-lanes must leave a lane for other requests");
    refuse(o.vision_offload == VisionOffload::On && !o.enable_vision, "--vision-offload on needs --vision");
    refuse(o.vision_max_merged_tokens != 32768 && o.vision_max_merged_tokens != 0,
           "its processor fixes an image's tokens at 4096 (no --vision-max-merged)");
    refuse(o.enable_vision && o.media_live_bytes == 0, "--vision needs a positive --media-live-mib");
    refuse(!o.loop_adapter_path.empty() || o.loop_passes || o.loop_default_passes ||
               o.loop_prompt_split || o.loop_cd_omega,
           "loop adapters are not supported");
    refuse(o.dynamic_lora && (!o.dynamic_ablation || o.lora_path.empty() || o.ablate_sidecar_path.empty() || o.lossless),
           "--dynamic-lora needs an adapter and --ablation-gate without --lossless");
    refuse(o.dynamic_ablation && o.ablate_sidecar_path.empty(), "--dynamic-ablation on needs --ablate with a gated sidecar");
    refuse((o.kv_window_cache && *o.kv_window_cache != KvCacheStorage::BFloat16) || o.original_int8_prefill_kernel ||
               o.original_nvfp4_prefill_kernel,
           "--kv-dtype stores the global layers; the sliding windows stay bf16");
    refuse(o.rope_yarn_factor != 1.0F || o.max_context == 0 || o.max_context > kTargetMaxContext,
           "--max-context must be in [1,1048576], without a RoPE override");
    if (o.lossless) {
        refuse(o.enable_vision, "--lossless takes text (no --vision)");
        refuse(o.kv_cache != KvCacheStorage::BFloat16, "--lossless keeps K and V exactly (--kv-dtype bf16; V stored as BF16 on this route)");
        refuse(!o.ablate_sidecar_path.empty(), "--lossless computes the model's own forward (no --ablate)");
        refuse(!o.fast_path_candidates.empty(), "--lossless runs no fast path (no --fast-path)");
        refuse(!o.speculative.draft_model.empty() || (o.speculative.backend == SpeculativeBackend::DFlash2 && !o.speculative.backend_auto) ||
                   o.speculative.ngram_draft_tokens != 0 || o.speculative.ngram_draft_tokens_auto,
               "--lossless has no speculation (no --draft-model or --ngram-draft-tokens)");
    }
    refuse(o.expert_a4_activations || o.expert_a16_activations || o.a8_activations || o.q8_weights,
           "the checkpoint fixes its arithmetic: 4-bit activations in the MLP, 16-bit ones in the attention and the head");
    for (const auto* paths : {&o.fast_path_candidates, &o.fast_path_exclusions}) {
        for (const FastPath path : *paths) {
            refuse(std::ranges::find(kPaths, path) == kPaths.end(),
                   "its fast paths are prompt-a4-residual and, with --kv-dtype int8, prompt-int8-scores and prompt-pv8");
            refuse(!applies(path, o), "--fast-path and --no-fast-path take prompt-int8-scores and prompt-pv8 with --kv-dtype int8 only");
        }
    }
    refuse(!o.fast_path_exclusions.empty() && !o.fast_paths, "--no-fast-path leaves a path out of the default route");
    refuse(std::ranges::any_of(o.fast_path_exclusions, [&](FastPath path) { return listed(o.fast_path_candidates, path); }),
           "--fast-path and --no-fast-path name the same path");
    refuse(!o.context_cost.preset_path.empty(), "context cost presets are not supported");
    refuse(!o.ngram_volume_path.empty() || o.ngram_residency != NgramResidency::Auto || !o.expert_state_path.empty() ||
               !o.expert_stripe_path.empty() || !o.route_trace_path.empty() || o.expert_ram_bytes || o.expert_ram_layout ||
               o.expert_pin_bytes || o.expert_tail_skip || o.expert_csf,
           "expert and n-gram table options belong to other models");
    auto& spec            = o.speculative;
    const bool companion  = !spec.draft_model.empty();
    // --draft-model's, else the artifact's own, which --spec auto takes too.
    const bool drafter = companion || (bundled && !o.lossless && (spec.backend_auto || spec.backend == SpeculativeBackend::DFlash2));
    refuse((spec.backend != SpeculativeBackend::None && spec.backend != SpeculativeBackend::DFlash2) ||
               spec.proposal_head == ProposalHead::Optimized || spec.draft_min_p,
           "the drafter is DFlash2 (--spec dflash2)");
    const SpeculativeOptions defaults;
    refuse(spec.ngram_batch_draft_tokens != 0, "a round of several requests copies as one of one does (no --ngram-batch-draft-tokens)");
    const std::size_t archive_bytes = spec.ngram_archive_bytes, session_bytes = spec.ngram_session_bytes;
    const std::uint32_t copies     = spec.ngram_draft_tokens_auto ? kMaxCopies : spec.ngram_draft_tokens;
    const std::uint32_t copy_match = spec.ngram_min_match;
    refuse(copies > kMaxCopies, "--ngram-draft-tokens must be in [1,63]");
    refuse(archive_bytes != 0 && copies == 0, "--ngram-archive-mib needs --ngram-draft-tokens");
    refuse(archive_bytes != 0 && (session_bytes < (1ULL << 20) || session_bytes > archive_bytes),
           "--ngram-session-mib must be at least 1 and at most --ngram-archive-mib");
    refuse(archive_bytes == 0 && session_bytes != defaults.ngram_session_bytes && session_bytes != 0, "--ngram-session-mib needs --ngram-archive-mib");
    refuse(copies != 0 && (copy_match < 4 || copy_match > 64), "--ngram-min-match must be in [4,64]");
    refuse(copies == 0 && copy_match != defaults.ngram_min_match, "--ngram-min-match needs --ngram-draft-tokens");
    refuse(copies != 0 && spec.draft_tokens != 0 && !spec.draft_tokens_auto,
           "--ngram-draft-tokens needs --draft-tokens auto: each round chooses between a copy and the drafter");
    refuse(spec.backend == SpeculativeBackend::DFlash2 && !drafter, "--spec dflash2 needs an artifact with the drafter, or --draft-model");
    refuse(companion && !spec.backend_auto && spec.backend != SpeculativeBackend::DFlash2, "--draft-model needs --spec dflash2 or auto");
    refuse(spec.draft_tokens > kDraftBlock - 1, "--draft-tokens must be in [1,15]");
    refuse(!drafter && !spec.backend_auto && (spec.draft_tokens != 0 || spec.draft_tokens_auto),
           "--draft-tokens needs the DFlash2 drafter");
    // Trees: a round of one request verifies several paths of drafts or of copies.
    const auto& table = spec.draft_tree_nodes;
    refuse(std::any_of(table.begin() + 1, table.end(), [](auto n) { return n != 0; }) || (spec.draft_tree_auto && table[0] != 0),
           "a round of one request verifies draft trees: --draft-tree-nodes takes one number or auto");
    refuse(table[0] != 0 && (table[0] < 9 || table[0] > 32), "--draft-tree-nodes must be in [9,32]");
    const std::uint32_t copy_trees = spec.ngram_tree_nodes;
    refuse(copy_trees != 0 && (copy_trees < 4 || copy_trees > 32), "--ngram-tree-nodes must be 0 or in [4,32]");
    refuse(copy_trees != 0 && copies == 0, "--ngram-tree-nodes needs --ngram-draft-tokens");
    std::uint32_t draft_trees  = spec.draft_tree_auto ? kAutoTreeNodes : table[0];
    const bool adaptive_drafts = drafter && (spec.draft_tokens == 0 || spec.draft_tokens_auto);
    if (const char* why = !drafter             ? "they are the DFlash2 drafter's"
                          : !adaptive_drafts   ? "they need --draft-tokens auto"
                          : o.kv_cache == KvCacheStorage::Bf16Packed ? "--kv-dtype bf16p keeps one list of packed rows a lane"
                                                                     : nullptr;
        draft_trees != 0 && why != nullptr) {
        refuse(!spec.draft_tree_auto, (std::string("no draft trees here: ") + why).c_str());
        publish_diagnostic(o.diagnostic_observer, DiagnosticLevel::Warning, "Muse Glimmer 1.5: --draft-tree-nodes auto: rounds verify chains here (%s)", why);
        draft_trees = 0;
    }
    refuse(copy_trees != 0 && o.kv_cache == KvCacheStorage::Bf16Packed, "--ngram-tree-nodes: --kv-dtype bf16p keeps one list of packed rows a lane");
    const bool trees = draft_trees != 0 || copy_trees != 0;
    refuse(trees && (spec.draft_tree_paths < 2 || spec.draft_tree_paths > 8), "--draft-tree-paths must be in [2,8]");
    refuse(!trees && !spec.draft_tree_auto && spec.draft_tree_paths != defaults.draft_tree_paths,
           "--draft-tree-paths bounds the paths of --draft-tree-nodes' and --ngram-tree-nodes' trees");
    const std::uint32_t tree_paths = trees ? std::min(spec.draft_tree_paths, kMaxTreePaths) : defaults.draft_tree_paths;
    refuse(o.prefill_chunk > kMaximumChunk, "--prefill-chunk must be at most 2048");
    refuse(o.max_pending_requests == 0, "at least one pending request must be allowed");
    if (!scoring) { validate_fixed_kv_pool(o); }

    o.kv_window_cache = KvCacheStorage::BFloat16;
    o.head_screens    = o.head_screens && drafter && !scoring; // the drafter's
    if (o.vision_offload == VisionOffload::Auto) { o.vision_offload = VisionOffload::Off; }
    if (o.prefill_chunk == 0) { o.prefill_chunk = o.lossless ? kLosslessChunk : kDefaultChunk; }
    auto& cache = o.context_cache;
    if (scoring || !cache.enabled || cache.host_capacity_bytes == 0) {
        refuse(cache.ssd_capacity_bytes != 0 || !cache.hybrid.persistent_file.empty(),
               "the SSD tier and the prefix cache file need the prefix cache and its Host tier");
        cache                     = {};
        cache.enabled             = false;
        cache.host_capacity_bytes = 0;
    }
    refuse(cache.hybrid.device_snapshot_slots.value_or(0U) != 0, "the prefix cache has no Device snapshot slots");
    cache.hybrid.device_snapshot_slots = 0U; // resolved: the metrics and the request log read it
    if (scoring) {
        o.max_concurrency = 1;
        o.decision_lanes  = 0;
        o.kv_capacity     = KvCapacityPolicy::explicit_capacity(o.max_context);
        spec              = {};
    } else if (drafter) {
        spec.backend           = SpeculativeBackend::DFlash2;
        spec.backend_auto      = false;
        // Without a length, or with auto, each round chooses; a length beside auto is the most it may verify.
        spec.draft_tokens_auto = spec.draft_tokens_auto || spec.draft_tokens == 0;
        spec.draft_tokens      = spec.draft_tokens != 0 ? spec.draft_tokens : kDraftBlock - 1;
    } else {
        spec = {};
    }
    if (!scoring) {
        spec.ngram_draft_tokens      = copies;
        spec.ngram_min_match         = copy_match;
        spec.ngram_draft_tokens_auto = false;
        spec.draft_tree_nodes        = {};
        spec.draft_tree_nodes[0]     = draft_trees;
        spec.draft_tree_auto         = false;
        spec.ngram_tree_nodes        = copy_trees;
        spec.ngram_archive_bytes     = archive_bytes;
        spec.ngram_session_bytes     = session_bytes;
        spec.draft_tree_paths        = tree_paths;
    }
    return o;
}

MuseGlimmerInstance::MuseGlimmerInstance(artifact::MaterializedArtifact&& target,
                                         std::optional<artifact::MaterializedArtifact>&& draft, const TextBindings& bindings,
                                         const EngineOptions& options, const LoraBinding* lora,
                                         const models::AblateSidecarBinding* ablate, std::string chat_template)
    : backing(std::move(target)), draft_backing(std::move(draft)), trunk(bindings, backing, lora, ablate, {options.lossless, options.reference, options.logits_dtype == LogitsDtype::BF16}),
      frontend(frontend_resources(backing, bindings.parameters.resources, std::move(chat_template)),
               FrontendOptions{.max_context             = options.max_context,
                               .thinking_budget_message = options.thinking_budget_message,
                               .grammar_cache_bytes     = options.grammar_cache_bytes,
                               .vision                  = options.enable_vision,
                               .media_live_bytes        = options.media_live_bytes,
                               .ngram_archive           = options.speculative.ngram_archive_bytes != 0}),
      capacity(options.max_context) {}

ConstructedMuseGlimmer construct_muse_glimmer(const EngineOptions& requested, DeviceContext& device, EnginePlan* output) {
    const auto began   = std::chrono::steady_clock::now();
    const artifact::Reader reader(requested.artifact_path);
    auto options       = normalize_muse_glimmer_options(requested, artifact_has_muse_glimmer_drafter(reader));
    // Before the weights load, so a file that cannot be read fails the start, and a plan, at once.
    std::string chat_template = options.chat_template_path.empty() ? std::string() : read_chat_template(options.chat_template_path);
    const bool scoring = options.purpose == EnginePurpose::CausalScoring;
    const bool chosen  = requested.prefill_chunk != 0; // --prefill-chunk: every call's
    const bool drafted = options.speculative.backend == SpeculativeBackend::DFlash2;
    const bool graphs  = options.use_cuda_graph && !scoring && !options.lossless;
    const bool automatic = options.kv_capacity.mode != KvCapacityMode::Explicit;
    auto& cache          = options.context_cache;

    const auto config = parse_text_config(reader.directory());
    refuse(config.weight_precision != WeightPrecision::Nvfp4ModelOpt, "only the NVFP4 release runs");
    artifact::Binder binder(reader);
    const auto embedding = options.embedding_host ? artifact::Residency::HostPinned : artifact::Residency::Device;
    const TextBindings bindings = bind_nvfp4_text(binder, embedding);
    std::optional<LoraBinding> lora;
    if (!options.lora_path.empty()) { lora.emplace(bind_lora(options.lora_path)); }
    const std::size_t lora_bytes = !lora ? 0 : options.lossless ? lora->lossless_device_bytes() : lora->device_bytes();
    std::optional<models::AblateSidecarBinding> ablate;
    if (!options.ablate_sidecar_path.empty()) {
        if (options.dynamic_lora) {
            ablate.emplace(models::bind_gate(options.ablate_sidecar_path, kTargetLayers, kTargetHiddenSize));
        } else {
            ablate.emplace(models::bind_ablate(options.ablate_sidecar_path, kTargetLayers, kTargetHiddenSize));
        }
        refuse(options.dynamic_ablation && !ablate->sidecar.gate,
               "--dynamic-ablation on needs a sidecar with a refusal gate (docs/ablate.md): this one has none");
    }
    const std::size_t adapter_bytes = lora_bytes + (ablate ? ablate->device_bytes() : 0);
    refuse(options.enable_vision && !reader.directory().components.contains("vision"),
           "--vision needs an artifact with the vision component");
    std::optional<vision::TowerBindings> tower;
    const bool streamed_tower = options.vision_offload == VisionOffload::On;
    if (options.enable_vision) {
        tower.emplace(vision::request_tower_device(binder, streamed_tower ? artifact::Residency::HostPinned : artifact::Residency::Device));
    }
    const std::size_t tower_bytes = (tower ? VisionTower::device_bytes(kVisionPatchRows) : 0) +
                                    (streamed_tower ? VisionTower::streamed_bytes(*tower, reader) : 0);
    std::unique_ptr<artifact::Reader> draft_reader;
    std::optional<artifact::MaterializationPlan> draft_loads;
    std::optional<DraftParameters> draft_parameters;
    if (drafted) {
        draft_reader = std::make_unique<artifact::Reader>(options.speculative.draft_model.empty() ? options.artifact_path : options.speculative.draft_model);
        artifact::Binder draft_binder(*draft_reader);
        draft_parameters.emplace(bind_dflash2(draft_binder, binder, embedding));
        draft_loads.emplace(std::move(draft_binder).finish());
        draft_loads->host_reserve_bytes = options.ram_free_bytes;
    }
    auto loads               = std::move(binder).finish();
    loads.host_reserve_bytes = options.ram_free_bytes;
    const std::uint64_t pinned = loads.pinned_capacity_bytes; // a streamed vision tower, a host embedding

    const auto budget   = open_vram_budget_source(device.device, options.vram_past_budget);
    const auto before   = budget->query();
    const auto host     = host_memory_snapshot();
    const auto weights  = loads.device_capacity_bytes;
    const auto draft_weights = draft_loads ? draft_loads->device_capacity_bytes : 0;
    const std::uint64_t allocations[] = {weights, draft_weights};
    const std::uint64_t loaded        = planned_start_device_bytes(allocations);
    const auto headroom = options.vram_headroom_bytes.value_or((before.display == DisplayState::Headless ? 256ULL : 1024ULL) << 20);

    const auto spec_at = [&](std::uint32_t context) {
        ProgramSpec spec{.lanes      = options.max_concurrency,
                         .context    = context,
                         .chunk      = std::min(options.prefill_chunk, context),
                         .shared_chunk = chosen || options.lossless ? 0 : kSharedChunk,
                         .drafts     = drafted ? options.speculative.draft_tokens : 0,
                         .adaptive   = drafted && options.speculative.draft_tokens_auto,
                         .copies     = options.speculative.ngram_draft_tokens,
                         .copy_match = options.speculative.ngram_min_match,
                         .score_rows = scoring ? kScoreRows : 0,
                         .prompt_terms = runs(FastPath::PromptA4Residual, options),
                         .int8_scores  = runs(FastPath::PromptInt8Scores, options),
                         .pv8          = runs(FastPath::PromptPv8, options),
                         .lossless     = options.lossless,
                         .kv           = options.kv_cache,
                         .lora         = lora ? lora->rank : 0,
                         .bf16_logits  = options.logits_dtype == LogitsDtype::BF16,
                         .dynamic_lora = options.dynamic_lora,
                         .gated        = options.dynamic_ablation,
                         .draft_tree_nodes = options.speculative.draft_tree_nodes[0],
                         .copy_tree_nodes  = options.speculative.ngram_tree_nodes};
        if (spec.draft_tree_nodes != 0 || spec.copy_tree_nodes != 0) { spec.tree_paths = options.speculative.draft_tree_paths; }
        spec.pages = minimum_pages(spec);
        return spec;
    };
    const std::size_t page_bytes = page_group_bytes(options.kv_cache);
    const auto drafter_bytes = [&](const ProgramSpec& spec) -> std::size_t {
        return drafted ? DFlash2Drafter::device_bytes(spec.context, spec.lanes, spec.chunk, call_widths(spec).back(), options.head_screens, spec.draft_tree_nodes != 0) : 0;
    };
    const auto graph_bytes = [&](const ProgramSpec& spec) -> std::uint64_t {
        return graphs ? kGraphAllowance * graph_count(spec) : 0;
    };
    // Everything beside the weights with the smallest pool.
    const auto floor_bytes = [&](const ProgramSpec& spec) -> std::uint64_t {
        return plan_program(spec).bytes + drafter_bytes(spec) + graph_bytes(spec) + tower_bytes + adapter_bytes +
               (options.lossless ? kLosslessKernelAllowance : kKernelAllowance);
    };
    const auto room = [&](const VramSnapshot& s, std::uint64_t taken) -> std::uint64_t {
        const std::uint64_t free = kv_sizing_bytes(s, automatic, headroom, 0);
        return free > taken ? free - taken : 0;
    };
    const auto fits = [&](std::uint32_t context) {
        return floor_bytes(spec_at(context)) + (automatic ? headroom : 0) <= room(before, loaded);
    };
    const std::uint32_t upper = automatic ? kTargetMaxContext : std::min(kTargetMaxContext, options.kv_capacity.explicit_tokens);
    std::optional<std::uint32_t> largest;
    if (options.max_context_auto || output != nullptr) {
        largest = largest_fitting_context(upper, std::min(upper, options.max_context), fits);
    }
    if (options.max_context_auto && largest) { options.max_context = *largest; }
    options.prefill_chunk = std::min(options.prefill_chunk, options.max_context);

    ProgramSpec spec = spec_at(options.max_context);
    const SequenceCapacityCurve curve{
        .main_page_tokens                     = kPageTokens,
        .minimum_main_page_groups             = spec.pages,
        // Beyond every lane's whole context the pool holds cached prefixes.
        .maximum_main_page_groups             = std::max(spec.pages, pages_through(kTargetMaxContext)) * spec.lanes,
        .minimum_device_reservation_bytes     = floor_bytes(spec),
        .bytes_per_additional_main_page_group = page_bytes};
    const auto resolve = [&](std::uint64_t available) {
        // A verification round overhangs the context: an explicit capacity of one context holds it too.
        KvCapacityPolicy policy = options.kv_capacity;
        if (!automatic) { policy.explicit_tokens = std::max(policy.explicit_tokens, spec.pages * kPageTokens); }
        return resolve_kv_capacity(policy, curve, available, headroom);
    };

    std::string error;
    if (device.compute_capability() != 120) { error = "Muse Glimmer 1.5 NVFP4 needs an SM120 device (an RTX 5090)"; }
    const auto host_tier = [&](const VramSnapshot& vram, bool start) -> HostTierSize {
        if (!cache.enabled) { return {}; }
        if (cache.host_capacity_bytes) { return {*cache.host_capacity_bytes, 0}; }
        const auto demand = resident_weights_ram_demand(options, pinned, start, vram);
        const auto size   = auto_host_tier(options, host_memory_snapshot(), demand, start);
        if (start) { reserve_expert_working_set(options, demand); }
        return size;
    };

    if (output != nullptr) {
        EnginePlan& plan  = *output;
        plan.architecture = kTextArchitecture;
        plan_readings(plan, device.props.name, before, host, options);
        plan.vram.weights_bytes             = weights + draft_weights;
        plan.vram.headroom_bytes            = headroom;
        plan.vram.page_group_tokens         = kPageTokens;
        plan.vram.bytes_per_page_group      = page_bytes;
        plan.vram.minimum_reservation_bytes = curve.minimum_device_reservation_bytes;
        plan.vram.graph_allowance_bytes     = graph_bytes(spec);
        plan.vram.workspace_bytes           = curve.minimum_device_reservation_bytes - graph_bytes(spec) -
                                              static_cast<std::uint64_t>(spec.pages) * page_bytes;
        plan.vram.planned_bytes             = loaded + curve.minimum_device_reservation_bytes;
        plan.max_context                    = largest;
        const std::uint64_t available       = room(before, loaded);
        try {
            const auto resolution    = resolve(available);
            plan.vram.kv_tokens      = resolution.resolved_tokens;
            plan.vram.kv_bytes       = static_cast<std::uint64_t>(resolution.main_page_groups) * page_bytes;
            plan.vram.planned_bytes  = loaded + resolution.runtime_reservation_bytes;
            const std::uint64_t used = resolution.runtime_reservation_bytes + (automatic ? headroom : 0);
            plan.vram.left_bytes     = available > used ? available - used : 0;
        } catch (const KvCapacityShortfall& shortfall) {
            plan.vram.shortfall = shortfall.figures();
            plan_refuse(plan, shortfall.what());
        }
        const auto tier = host_tier(before, false);
        if (cache.enabled) { plan.ram.host_context_bytes = tier.bytes; }
        if (pinned != 0) { plan.ram.pinned_bytes = pinned; }
        plan_ram_totals(plan, pinned + tier.bytes);
        if (!error.empty()) { plan_refuse(plan, error); }
        return {};
    }
    if (!error.empty()) { throw std::invalid_argument(error); }
    refuse(options.max_context_auto && !largest, "no context fits the free device memory");
    (void)resolve(room(before, loaded)); // refused before the weights are read

    StartupPhaseScope materialize(options.startup_observer, StartupPhase::WeightsMaterialize);
    auto backing = artifact::materialize(reader, std::move(loads), device, &options.startup_observer);
    std::optional<artifact::MaterializedArtifact> draft_backing;
    if (draft_loads) {
        draft_backing.emplace(artifact::materialize(*draft_reader, std::move(*draft_loads), device, &options.startup_observer));
    }
    materialize.complete();

    const auto after_weights = budget->query();
    auto resolution          = resolve(room(after_weights, 0));
    resolution.automatic_headroom_bytes      = headroom;
    resolution.available_after_weights_bytes = free_device_bytes(after_weights);
    spec.pages                               = resolution.main_page_groups;
    const bool automatic_host                = cache.enabled && !cache.host_capacity_bytes;
    const auto tier                          = host_tier(after_weights, true);
    if (cache.enabled) {
        cache.host_capacity_bytes = tier.bytes;
        cache.host_growth_capacity_bytes.reset();
        if (tier.ceiling > tier.bytes) { cache.host_growth_capacity_bytes = tier.ceiling; }
    }

    ConstructedMuseGlimmer out;
    out.instance = std::make_unique<MuseGlimmerInstance>(std::move(backing), std::move(draft_backing), bindings,
                                                         options, lora ? &*lora : nullptr, ablate ? &*ablate : nullptr, std::move(chat_template));
    auto& instance = *out.instance;
    StartupPhaseScope initialize(options.startup_observer, StartupPhase::ProgramInitialize);
    std::unique_ptr<DFlash2Drafter> drafter;
    if (drafted) {
        drafter = std::make_unique<DFlash2Drafter>(*draft_parameters, *instance.draft_backing, instance.backing, spec.context,
                                                   spec.lanes, spec.chunk, call_widths(spec).back(), options.head_screens,
                                                   spec.draft_tree_nodes != 0, device.stream);
    }
    std::unique_ptr<VisionTower> encoder;
    if (tower) { encoder = std::make_unique<VisionTower>(*tower, instance.backing, kVisionPatchRows, device.transfer_stream); }
    instance.program = std::make_unique<Program>(instance.trunk, plan_program(spec), device, std::move(drafter), std::move(encoder));
    Program& program = *instance.program;
    program.set_weight_bytes(weights, draft_weights);
    const std::vector<TokenId> user = instance.frontend.tokenize_text("user");
    if (user.size() != 1) { throw std::runtime_error("Muse Glimmer 1.5: the tokenizer has no token for a user message's header"); }
    program.set_turn_tokens({.open = kMessageStart, .user = user.front(), .end = kEndTurn});
    if (options.dynamic_ablation && !scoring) { program.start_gate(*ablate->sidecar.gate); } // a score is the stock model's

    LoadSummary& load = out.load;
    load.prefill_signature = spec.lossless ? "muse-lossless-1" : spec.prompt_terms ? "muse-a4-terms-2" : "muse-a16-invariant";
    if (spec.int8_scores) { load.prefill_signature += "+int8-scores"; }
    if (spec.pv8) { load.prefill_signature += "+pv8"; }
    if (options.reference) { load.prefill_signature += "+reference"; }
    if (cache.enabled) {
        program.start_prefix(cache);
        if (options.ram_resize) { program.start_pressure(options.ram_free_bytes, automatic_host, options.diagnostic_observer); }
        if (const auto& file = cache.hybrid.persistent_file; !file.empty()) {
            std::string signature = "muse-ring2112-1;route=" + load.prefill_signature + ";artifact=" + hex_id(reader);
            if (draft_reader) { signature += ";draft=" + hex_id(*draft_reader); }
            load.prefix_cache = restore_summary(
                program.attach_prefix_file(file, hybrid_cache_fingerprint(options, signature, device.props), options.startup_observer));
        }
    }
    if (graphs) {
        const std::uint64_t allowance = graph_bytes(spec);
        program.start_graphs(*budget, allowance);
        const std::uint64_t measured = program.memory_summary().cuda_graph_measured_bytes;
        if (measured > allowance) {
            const std::uint64_t extra = measured - allowance;
            if (extra > resolution.planned_slack_bytes + (automatic ? headroom : 0)) {
                throw GraphMemoryExhausted("Muse Glimmer 1.5: the CUDA graphs took more than the planned memory");
            }
            resolution.runtime_reservation_bytes += extra;
            resolution.planned_slack_bytes -= std::min<std::uint64_t>(resolution.planned_slack_bytes, extra);
        }
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Debug,
                           "Muse Glimmer 1.5: %u call graphs, %.1f MiB measured of %.1f MiB planned", graph_count(spec),
                           static_cast<double>(measured) / 1048576.0, static_cast<double>(allowance) / 1048576.0);
    }
    const auto after = budget->query();
    resolution.available_after_startup_bytes = free_device_bytes(after);
    if (before.has_budget && after.has_budget &&
        spill_rise(after_weights.nonlocal_usage, after.nonlocal_usage, resolution.runtime_reservation_bytes,
                   cache.enabled ? tier.bytes + (256ULL << 20) : 0) != 0) {
        throw std::runtime_error("Muse Glimmer 1.5: the driver placed device memory in system RAM");
    }
    instance.kv_capacity_resolution = resolution;
    initialize.complete();

    load.architecture      = kTextArchitecture;
    load.model_name        = "Muse Glimmer 1.5 30B NVFP4";
    if (lora) {
        const std::string source = lora->adapter->weights_path().parent_path().string(), what = lora->describe();
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info, "LoRA adapter %s: %s; %llu MiB of VRAM",
                           source.c_str(), what.c_str(), static_cast<unsigned long long>((lora_bytes + (1U << 20) - 1) >> 20));
        load.lora_adapter = source + ": " + what;
    }
    if (ablate) {
        report_ablate_sidecar(options, &*ablate, reader.artifact_id());
        load.ablate_sidecar   = ablate->path.string() + ": " + ablate->describe();
        load.dynamic_ablation = options.dynamic_ablation;
        if (options.dynamic_ablation && !scoring) { report_ablation_gate(options, *ablate->sidecar.gate); }
    }
    load.cuda_sync_mode    = device.sync_mode();
    load.weight_formats    = {"bf16", "fp32", "nvfp4_mul"};
    load.prefill_chunk     = spec.chunk;
    load.draft_head_screen = drafted && options.head_screens;
    // With a fast path a cached turn's generated tokens hold the decode route's bits and a prompt's its own: what a
    // later request reuses decides which of the two a token has.
    load.request_invariant   = !(spec.prompt_terms || spec.int8_scores || spec.pv8);
    load.fast_paths_disabled = !options.fast_paths;
    load.fast_paths_applicable = names(options, applies);
    load.fast_paths            = names(options, runs);
    fill_load_stats(load, instance.backing.stats(), false, began,
                    instance.draft_backing ? &instance.draft_backing->stats() : nullptr);
    out.model_metadata            = base_metadata("muse-glimmer-1.5-30b-nvfp4", kTargetVocabSize, kTargetHiddenSize, kTargetMaxContext);
    out.model_metadata.weights_id = "nvfp4_mul";
    out.model_metadata.parameters = text_parameters();
    out.model_metadata.weight_bytes = weights;
    out.options                     = std::move(options);
    return out;
}

} // namespace infernix::runtime
