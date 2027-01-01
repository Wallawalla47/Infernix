#include "runtime/engine/muse_glimmer_instance.h"

#include "core/device.h"
#include "core/gpu_steps.h"
#include "core/host_memory.h"
#include "core/startup.h"
#include "models/lora_pair.h"
#include "models/muse_glimmer/vision/tower.h"
#include "core/vram_budget.h"
#include "models/muse_glimmer/execution/dflash2_drafter.h"
#include "models/muse_glimmer/execution/dflash2_parameters.h"
#include "models/precision_class.h"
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
constexpr std::uint32_t kCopyLanes    = 4;                         // --spec auto copies repeated text on so many lanes at most
constexpr std::uint32_t kMaximumChunk = kTargetWindow;
constexpr std::uint32_t kLosslessChunk = 256; // a call's exact attention over a long context stays well below a second
constexpr std::uint32_t kScoreRows    = 64;
// What the kernels' images take as they load, beyond the pages planned_start_device_bytes counts.
constexpr std::uint64_t kKernelAllowance = 16ULL << 20, kLosslessKernelAllowance = 64ULL << 20;

void refuse(bool condition, const char* what) {
    if (condition) { throw std::invalid_argument(std::string("Muse Glimmer 1.5: ") + what); }
}

// The fast paths: with the NVFP4 weights the attention projections' and the head's, of every call, and the MLP's of replies; two of prompt calls over an INT8
// history, which need one; where one of the last three or, with 8-bit weights, --a8-activations runs, free-cache-resume (2026-12-23, ahead of its gate; a next turn's first token 47 -> 18 ms): a cached reply then
// holds the bits of decoding, not those of a prompt that repeats it; and, with the NVFP4 weights, prompt-headers, the reply's header in the prompt's last call (2026-12-30).
constexpr std::array kPaths{FastPath::AttentionA4Residual, FastPath::HeadA4Residual3, FastPath::ReplyMlpA4Residual, FastPath::ReplyMlpBf16, FastPath::PromptInt8Scores,
                            FastPath::PromptPv8,
                            FastPath::FreeCacheResume, FastPath::PromptHeaders};
bool runs(FastPath path, const EngineOptions& o, bool eight_bit);
// ProgramSpec::mlp_terms and reply_terms.
std::uint32_t prompt_terms(const EngineOptions& o, bool eight_bit) {
    return eight_bit ? 0U : o.expert_a16_activations ? 3U : o.a8_activations ? 2U : 0U;
}
std::uint32_t reply_terms(const EngineOptions& o, bool eight_bit) { // with reply-mlp-bf16 the attention projections' alone: two, and three under --a16-activations
    const std::uint32_t prompts = prompt_terms(o, eight_bit);
    return runs(FastPath::ReplyMlpBf16, o, eight_bit) ? std::max(2U, prompts) : runs(FastPath::ReplyMlpA4Residual, o, eight_bit) ? 2U : prompts;
}
// Whether a token has other bits in a prompt than in a reply. Two terms in replies are enough, also beside two in prompts: their tiles sum in another order.
bool prompts_differ(const EngineOptions& o, bool eight_bit) {
    return (o.a8_activations && eight_bit) || reply_terms(o, eight_bit) == 2 || runs(FastPath::ReplyMlpBf16, o, eight_bit) ||
           runs(FastPath::PromptInt8Scores, o, eight_bit) || runs(FastPath::PromptPv8, o, eight_bit);
}
bool applies(FastPath path, const EngineOptions& o, bool eight_bit) {
    if (models::below_asked_precision(path, o)) { return false; }
    if (path == FastPath::FreeCacheResume) { return o.purpose == EnginePurpose::Generation && o.context_cache.enabled && prompts_differ(o, eight_bit); }
    // --a8-activations and --a16-activations set the MLP's inputs in replies too.
    if (path == FastPath::ReplyMlpA4Residual) { return !eight_bit && !o.lossless && o.purpose == EnginePurpose::Generation && prompt_terms(o, eight_bit) == 0; }
    if (path == FastPath::ReplyMlpBf16) { return !eight_bit && !o.lossless && o.purpose == EnginePurpose::Generation; }
    if (path == FastPath::PromptHeaders) { return !o.lossless && o.purpose == EnginePurpose::Generation; }
    const bool terms = path == FastPath::AttentionA4Residual || path == FastPath::HeadA4Residual3; // of 4-bit weights
    return !o.lossless && (terms ? !eight_bit : o.kv_cache == KvCacheStorage::Int8Group64);
}
bool listed(const std::vector<FastPath>& paths, FastPath path) { return std::ranges::find(paths, path) != paths.end(); }

// A path runs on the default route and where --fast-path names it; reply-mlp-bf16 by itself only under --a16-activations, prompt-headers only with the NVFP4 weights.
bool runs(FastPath path, const EngineOptions& o, bool eight_bit) {
    // reply-mlp-bf16 beside other prompts is a choice: no closer, 11 % more power (27 December 2026). So is prompt-headers with 8-bit weights: it missed a limit of its quality rule (30 December).
    const bool by_itself = path == FastPath::PromptHeaders ? !eight_bit : path != FastPath::ReplyMlpBf16 || o.expert_a16_activations;
    return applies(path, o, eight_bit) && (listed(o.fast_path_candidates, path) || (by_itself && o.fast_paths && !listed(o.fast_path_exclusions, path)));
}
// The cache keeps replies on every route: everywhere else a token has the same bits in a prompt and in a reply.
bool keeps_replies(const EngineOptions& o, bool eight_bit) {
    return o.context_cache.enabled && (!prompts_differ(o, eight_bit) || runs(FastPath::FreeCacheResume, o, eight_bit));
}

std::vector<std::string> names(const EngineOptions& o, bool eight_bit, bool (*chosen)(FastPath, const EngineOptions&, bool)) {
    std::vector<std::string> out;
    for (const FastPath path : kPaths) {
        if (path == FastPath::PromptHeaders && std::min(o.max_context, o.prefill_chunk) <= 2 * models::muse_glimmer::kMostReplyHeader) { continue; }
        if (chosen(path, o, eight_bit)) { out.emplace_back(fast_path_name(path)); }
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

bool artifact_has_eight_bit_muse_glimmer(const artifact::Reader& reader) noexcept {
    if (!artifact_is_muse_glimmer(reader)) { return false; }
    try {
        return parse_text_config(reader.directory()).weight_precision == WeightPrecision::Q8G128;
    } catch (...) { return false; } // the start says what is wrong
}

EngineOptions normalize_muse_glimmer_options(EngineOptions o, bool bundled, bool eight_bit) {
    const bool scoring = o.purpose == EnginePurpose::CausalScoring;
    if (o.kv_cache_auto) { o.kv_cache = o.lossless || o.reference ? KvCacheStorage::BFloat16 : KvCacheStorage::Int8Group64; }
    o.kv_cache_auto = false;
    // Every model's checks, then the other families' options, as the option table states them.
    validate_common_engine_options(o);
    refuse_inapplicable_options(o, option_models(OptionModel::MuseGlimmer), model_kind(OptionModel::MuseGlimmer).refusal_prefix);
    static_assert(kMaxLanes == kMaximumConcurrency, "Muse Glimmer's lane bound is every model's (validate_common_engine_options)");
    refuse(o.vision_offload == VisionOffload::On && !o.enable_vision, "--vision-offload on needs --vision");
    refuse(o.dynamic_lora() && (!o.dynamic_ablation || o.ablate_sidecar_path.empty()), "--dynamic-lora needs --ablation-gate");
    refuse(o.kv_window_cache && *o.kv_window_cache != KvCacheStorage::BFloat16,
           "--kv-dtype stores the global layers; the sliding windows stay bf16");
    refuse(o.max_context > kTargetMaxContext, "--max-context must be in [1,1048576]");
    refuse(scoring && o.max_context_auto, kMaxContextAutoScoring);
    if (o.lossless) {
        refuse(o.enable_vision, "--lossless takes text (no --vision)");
        refuse(o.kv_cache != KvCacheStorage::BFloat16, "--lossless keeps K and V exactly (--kv-dtype bf16; V stored as BF16 on this route)");
        refuse(!o.fast_path_candidates.empty(), "--lossless runs no fast path (no --fast-path)");
        refuse(!o.speculative.draft_model.empty() || (o.speculative.backend == SpeculativeBackend::DFlash2 && !o.speculative.backend_auto) ||
                   o.speculative.ngram_draft_tokens != 0 || o.speculative.ngram_draft_tokens_auto,
               "--lossless has no speculation (no --draft-model or --ngram-draft-tokens)");
    }
    // The NVFP4 release takes 4-bit inputs in the MLP; replies take two terms by default. The options give it two or three, and --a16-activations gives the
    // attention projections three as well; its replies take BF16 values in the MLP and two terms there (reply-mlp-bf16). Without that path a token keeps its bits wherever it
    // is computed.
    refuse(eight_bit && (o.expert_a4_activations || o.expert_a16_activations),
           "8-bit weights take 16-bit activations, or in prompts 8-bit ones with --a8-activations");
    refuse(o.expert_a4_activations, "the MLP takes 4-bit activations by itself; --a8-activations and --a16-activations give it more");
    refuse(o.a8_activations && o.expert_a16_activations, "--a8-activations and --a16-activations exclude each other");
    refuse(o.a8_activations && (o.lossless || !o.fast_paths), "--a8-activations is approximate: not with --reproducible or --lossless");
    refuse(o.expert_a16_activations && o.lossless, "the lossless route sets its own activations: it refuses --a16-activations");
    // Its rows are 2.7 GB in BF16, of which a call reads 13 KB a token.
    o.embedding_host = o.embedding_host || eight_bit;
    models::refuse_below_asked_precision(o);
    for (const auto* paths : {&o.fast_path_candidates, &o.fast_path_exclusions}) {
        for (const FastPath path : *paths) {
            refuse(std::ranges::find(kPaths, path) == kPaths.end(),
                   "its fast paths are attention-a4-residual, head-a4-residual-3, reply-mlp-a4-residual, reply-mlp-bf16 and, with --kv-dtype int8, "
                   "prompt-int8-scores and prompt-pv8, and free-cache-resume and prompt-headers");
            refuse(eight_bit && (path == FastPath::AttentionA4Residual || path == FastPath::HeadA4Residual3 || path == FastPath::ReplyMlpA4Residual || path == FastPath::ReplyMlpBf16),
                   "attention-a4-residual, head-a4-residual-3, reply-mlp-a4-residual and reply-mlp-bf16 are for the NVFP4 weights; this artifact's are 8-bit");
            refuse(eight_bit && path == FastPath::PromptHeaders && paths == &o.fast_path_exclusions,
                   "--no-fast-path prompt-headers is a choice only with the NVFP4 weights: with 8-bit weights the path runs only where --fast-path names it");
            refuse(path == FastPath::ReplyMlpBf16 && paths == &o.fast_path_exclusions && !o.expert_a16_activations,
                   "--no-fast-path reply-mlp-bf16 is a choice only with --a16-activations: elsewhere the path runs only where --fast-path names it");
            refuse(path == FastPath::ReplyMlpA4Residual && (o.a8_activations || o.expert_a16_activations),
                   "reply-mlp-a4-residual is a choice only without --a8-activations and --a16-activations, which set the MLP's inputs in replies too");
            refuse(path == FastPath::FreeCacheResume && !applies(path, o, eight_bit),
                   "free-cache-resume is a choice only beside reply-mlp-a4-residual, reply-mlp-bf16, prompt-int8-scores, prompt-pv8 or --a8-activations: without them a cached reply changes no output, and "
                   "the prefix cache always keeps it");
            refuse(!applies(path, o, eight_bit), "--no-fast-path leaves out prompt-int8-scores and prompt-pv8 where they run: with --kv-dtype int8 and without --a16-activations");
        }
    }
    refuse(!o.fast_path_exclusions.empty() && !o.fast_paths, "--no-fast-path leaves a path out of the default route");
    refuse(std::ranges::any_of(o.fast_path_exclusions, [&](FastPath path) { return listed(o.fast_path_candidates, path); }),
           "--fast-path and --no-fast-path name the same path");
    refuse(!o.expert_state_path.empty(), "it has no offloaded experts (no --expert-state)");
    auto& spec            = o.speculative;
    const bool companion  = !spec.draft_model.empty();
    // --draft-model's, else the artifact's own, which --spec auto takes too.
    const bool drafter = companion || (bundled && !o.lossless && (spec.backend_auto || spec.backend == SpeculativeBackend::DFlash2));
    refuse(o.vram_headroom_bytes && o.kv_capacity.mode == KvCapacityMode::Explicit, "--vram-headroom-mib applies only with --kv-capacity auto");
    refuse((spec.backend != SpeculativeBackend::None && spec.backend != SpeculativeBackend::DFlash2) ||
               spec.proposal_head == ProposalHead::Optimized,
           "the drafter is DFlash2 (--spec dflash2)");
    const SpeculativeOptions defaults;
    refuse(spec.ngram_batch_draft_tokens != 0, "a round of several requests copies as one of one does (ngram_batch_draft_tokens must be 0)");
    const std::size_t archive_bytes = spec.ngram_archive_bytes, session_bytes = spec.ngram_session_bytes;
    // --spec auto copies repeated text as well, unless --ngram-draft-tokens says otherwise (0: none), on one to four lanes: an edit of
    // a file the request holds decodes 1.2 to 4.7 times as fast and other text alike (2026-12-22), but with eight requests other text
    // loses 2.2 %.
    // Decision lanes do not count: a decision decodes a token or two.
    const bool own_copies = drafter && !scoring && !o.lossless && spec.backend_auto && !spec.ngram_draft_tokens_set &&
                            spec.ngram_draft_tokens == 0 &&
                            o.max_concurrency - std::min(o.decision_lanes, o.max_concurrency) <= kCopyLanes &&
                            (spec.draft_tokens == 0 || spec.draft_tokens_auto);
    const std::uint32_t copies = own_copies || spec.ngram_draft_tokens_auto ? kMaxCopies : spec.ngram_draft_tokens;
    const std::uint32_t copy_match = spec.ngram_min_match;
    refuse(copies > kMaxCopies, "--ngram-draft-tokens must be in [1,127]");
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
    // A round that chooses verifies a tree a request, of the drafter's candidates and of copies together.
    const auto& table = spec.draft_tree_nodes;
    refuse(spec.draft_trees_off, "--draft-tree-nodes 0 has no meaning here: --draft-tokens N verifies chains of N drafts instead of trees");
    refuse(std::ranges::any_of(table, [&](auto n) { return n != table[0]; }) || (spec.draft_tree_auto && table[0] != 0),
           "--draft-tree-nodes takes one number, the most columns a request takes of a round, or auto");
    refuse(table[0] != 0 && (table[0] < 2 * kRowColumns || table[0] > kMaxLaneColumns || table[0] % kRowColumns != 0),
           "--draft-tree-nodes must be a multiple of 4 in [8,128]");
    const bool adaptive_drafts = drafter && (spec.draft_tokens == 0 || spec.draft_tokens_auto);
    refuse(table[0] != 0 && !adaptive_drafts && copies == 0, "--draft-tree-nodes needs --draft-tokens auto or --ngram-draft-tokens");
    const auto limit = table; // zeros: kMaxLaneColumns
    refuse(o.prefill_chunk > kMaximumChunk, "--prefill-chunk must be at most 2048");
    if (!scoring) { validate_fixed_kv_pool(o); }

    o.kv_window_cache = KvCacheStorage::BFloat16;
    o.head_screens    = o.head_screens && drafter && !scoring; // the drafter's
    // Beside 8-bit weights the tower's 1.6 GiB are most of what is left for the context, and streaming it costs an image 5 ms.
    if (o.vision_offload == VisionOffload::Auto) { o.vision_offload = eight_bit && o.enable_vision ? VisionOffload::On : VisionOffload::Off; }
    if (o.prefill_chunk == 0) { o.prefill_chunk = o.lossless ? kLosslessChunk : kDefaultChunk; }
    auto& cache = o.context_cache;
    refuse(!scoring && cache.enabled && cache.host_capacity_bytes == 0, kPrefixCacheNeedsHostTier);
    refuse(!scoring && !cache.enabled && (cache.ssd_capacity_bytes != 0 || !cache.hybrid.persistent_file.empty()),
           "the SSD tier and the prefix cache file need the prefix cache and its Host tier");
    if (scoring) {
        // As the other families: a scoring start with a generation server's options names the ones it leaves unused.
        std::string unused;
        const auto note = [&unused](bool given, const char* what) {
            if (given) { unused += (unused.empty() ? "" : ", ") + std::string(what); }
        };
        note(o.max_concurrency > 1, "--max-concurrency");
        note(drafter || copies != 0, "speculative decoding (--spec, --draft-model, --ngram-draft-tokens)");
        note(!cache.hybrid.persistent_file.empty(), "--prefix-cache-file");
        note(cache.host_capacity_bytes.value_or(0) != 0, "--host-context-mib");
        note(cache.ssd_capacity_bytes != 0, "--ssd-context-gib");
        if (!unused.empty()) {
            publish_diagnostic(o.diagnostic_observer, DiagnosticLevel::Info,
                               "Muse Glimmer 1.5: causal scoring runs one request at a time without speculation or the prefix cache: %s unused",
                               unused.c_str());
        }
    }
    if (scoring || !cache.enabled) {
        cache                     = {};
        cache.enabled             = false;
        cache.host_capacity_bytes = 0;
    }
    cache.hybrid.device_snapshot_slots = 0U; // resolved: the metrics and the request log read it
    auto& hold = cache.hybrid.tool_call_hold;
    hold       = cache.enabled ? hold.value_or(kDefaultToolCallHold) : std::chrono::milliseconds{0};
    refuse(hold->count() < 0, "--cache-tool-hold-secs must not be negative");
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
        spec.draft_tree_nodes        = limit;
        spec.draft_tree_auto         = false;
        spec.draft_tree_paths        = 0; // no limit
        spec.ngram_archive_bytes     = archive_bytes;
        spec.ngram_session_bytes     = session_bytes;
    }
    return o;
}

MuseGlimmerInstance::MuseGlimmerInstance(artifact::MaterializedArtifact&& target,
                                         std::optional<artifact::MaterializedArtifact>&& draft, const TextBindings& bindings,
                                         const EngineOptions& options, const LoraBinding* lora, const LoraBinding* always_lora,
                                         const models::AblateSidecarBinding* ablate, std::string chat_template)
    : backing(std::move(target)), draft_backing(std::move(draft)), trunk(bindings, backing, lora, ablate, {options.lossless, options.reference, options.logits_dtype == LogitsDtype::BF16}, always_lora),
      frontend(frontend_resources(backing, bindings.parameters.resources, std::move(chat_template)),
               FrontendOptions{.max_context             = options.max_context,
                               .thinking_budget_message = options.thinking_budget_message,
                               .grammar_cache_bytes     = options.grammar_cache_bytes,
                               .vision                  = options.enable_vision,
                               .media_cache_bytes       = options.media_cache_bytes,
                               .media_live_bytes        = options.media_live_bytes,
                               .media_preprocess_threads = options.media_preprocess_threads,
                               .ngram_archive           = options.speculative.ngram_archive_bytes != 0,
                               .exact_budget            = !options.fast_paths,
                               .listings                = options.speculative.ngram_draft_tokens != 0}),
      capacity(options.max_context) {}

ConstructedMuseGlimmer construct_muse_glimmer(const EngineOptions& requested, DeviceContext& device, EnginePlan* output) {
    const auto began   = std::chrono::steady_clock::now();
    const artifact::Reader reader(requested.artifact_path);
    const bool eight_bit = artifact_has_eight_bit_muse_glimmer(reader);
    auto options       = normalize_muse_glimmer_options(requested, artifact_has_muse_glimmer_drafter(reader), eight_bit);
    // Before the weights load, so a file that cannot be read fails the start, and a plan, at once.
    std::string chat_template = options.chat_template_path.empty() ? std::string() : read_chat_template(options.chat_template_path);
    const bool scoring = options.purpose == EnginePurpose::CausalScoring;
    const bool chosen  = requested.prefill_chunk != 0; // --prefill-chunk: every call's
    const bool drafted = options.speculative.backend == SpeculativeBackend::DFlash2;
    const bool graphs  = options.use_cuda_graph && !scoring && !options.lossless;
    const bool automatic = options.kv_capacity.mode != KvCapacityMode::Explicit;
    auto& cache          = options.context_cache;

    artifact::Binder binder(reader);
    const auto embedding = options.embedding_host ? artifact::Residency::HostPinned : artifact::Residency::Device;
    const TextBindings bindings = bind_text(binder, embedding);
    const auto loras = models::bind_loras(options.lora_path, options.dynamic_lora_path, models::muse_glimmer::lora_parts(options.lossless), models::lora_module_key,
                                          [&](auto adapter) { return bind_lora(std::move(adapter), options.lossless); });
    const auto& lora             = loras.lora;
    const std::size_t lora_bytes = (!lora ? 0 : options.lossless ? lora->lossless_device_bytes() : lora->device_bytes()) + (loras.always ? loras.always->device_bytes() : 0);
    std::optional<models::AblateSidecarBinding> ablate;
    if (!options.ablate_sidecar_path.empty()) {
        if (options.dynamic_lora()) {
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
        const auto chunk = std::min(options.prefill_chunk, context);
        ProgramSpec spec{.lanes      = options.max_concurrency,
                         .context    = context,
                         .chunk      = chunk,
                         .shared_chunk = chosen || options.lossless ? 0 : kSharedChunk,
                         .drafts     = drafted ? options.speculative.draft_tokens : 0,
                         .snapshots  = !scoring && options.context_cache.enabled,
                         .replies    = !scoring && keeps_replies(options, eight_bit),
                         .adaptive   = drafted && options.speculative.draft_tokens_auto,
                         .copies     = options.speculative.ngram_draft_tokens,
                         .copy_match = options.speculative.ngram_min_match,
                         .score_rows = scoring ? kScoreRows : 0,
                         .header     = chunk > 2 * models::muse_glimmer::kMostReplyHeader && runs(FastPath::PromptHeaders, options, eight_bit) ? models::muse_glimmer::kMostReplyHeader : 0,
                         .terms = runs(FastPath::AttentionA4Residual, options, eight_bit),
                         .head_terms = runs(FastPath::HeadA4Residual3, options, eight_bit),
                         .int8_scores  = runs(FastPath::PromptInt8Scores, options, eight_bit),
                         .pv8          = runs(FastPath::PromptPv8, options, eight_bit),
                         .weights      = bindings.config.weight_precision,
                         .a8           = options.a8_activations && eight_bit,
                         .mlp_terms    = prompt_terms(options, eight_bit),
                         .reply_terms  = reply_terms(options, eight_bit),
                         .bf16_replies = runs(FastPath::ReplyMlpBf16, options, eight_bit),
                         .lossless     = options.lossless,
                         .kv           = options.kv_cache,
                         .lora         = lora ? lora->rank : 0,
                         .bf16_logits  = options.logits_dtype == LogitsDtype::BF16,
                         .dynamic_lora = options.dynamic_lora(),
                         .gated        = options.dynamic_ablation};
        if (const auto columns = options.speculative.draft_tree_nodes[0]; columns != 0) { spec.lane_columns = columns; }
        spec.pages = minimum_pages(spec);
        return spec;
    };
    const std::size_t page_bytes = page_group_bytes(options.kv_cache);
    const auto drafter_bytes = [&](const ProgramSpec& spec) -> std::size_t {
        return drafted ? DFlash2Drafter::device_bytes(spec.context, spec.lanes, spec.chunk, call_widths(spec).back(), options.head_screens, spec.trees()) : 0;
    };
    const auto graph_bytes = [&](const ProgramSpec& spec) -> std::uint64_t {
        return graphs ? models::muse_glimmer::graph_bytes(spec, gpu_steps::graph_memory_share()) : 0; // an estimate until the start measures them (MemorySummary names both)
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
    if (device.compute_capability() != 120) { error = "Muse Glimmer 1.5 needs an SM120 device (an RTX 5090)"; }
    const auto host_tier = [&](const VramSnapshot& vram, bool start) -> HostTierSize {
        if (!cache.enabled) { return {}; }
        if (cache.host_capacity_bytes) { return {*cache.host_capacity_bytes, 0}; }
        const auto demand = resident_weights_ram_demand(options, pinned, start, vram);
        const auto size   = auto_host_tier(options, host_memory_snapshot(), demand, start);
        if (start) { reserve_expert_working_set(options, demand); }
        return size;
    };

    const auto estimated_tier = host_tier(before, false);
    if (cache.enabled) {
        try {
            const auto program = plan_program(spec);
            const auto layout = runtime::paged_prefix::plan_prefix_host_layout(
                program.state.pool.spec.geometry, program.capture_stage.bytes, std::max(estimated_tier.bytes, estimated_tier.ceiling));
            runtime::paged_prefix::validate_prefix_tiers(layout, estimated_tier.bytes, cache.ssd_capacity_bytes, "Muse Glimmer 1.5");
            const auto available = std::min(host.available_physical, host.available_commit);
            if (options.ram_free_bytes > available || pinned > available - options.ram_free_bytes ||
                estimated_tier.bytes > available - options.ram_free_bytes - pinned) {
                error = "Muse Glimmer 1.5 pinned weights, Host cache and RAM reserve exceed available physical or commit memory";
            }
        } catch (const std::invalid_argument& e) { error = e.what(); }
    }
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
        if (adapter_bytes != 0) { plan.vram.adapter_bytes = adapter_bytes; }
        plan.vram.workspace_bytes           = curve.minimum_device_reservation_bytes - graph_bytes(spec) - adapter_bytes -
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
        if (std::string shortfall = artifact::pinned_shortfall(loads, host.available_physical); !shortfall.empty()) { plan_refuse(plan, std::move(shortfall)); }
        const auto tier = estimated_tier;
        if (cache.enabled) { plan.ram.host_context_bytes = tier.bytes; }
        if (pinned != 0) { plan.ram.pinned_bytes = pinned; }
        plan_ram_totals(plan, tier.bytes > UINT64_MAX - pinned ? UINT64_MAX : pinned + tier.bytes);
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
                                                         options, lora ? &*lora : nullptr, loras.always ? &*loras.always : nullptr, ablate ? &*ablate : nullptr, std::move(chat_template));
    auto& instance = *out.instance;
    if (options.purpose == EnginePurpose::Generation) { report_unused_kept_ssd_files(options); }
    StartupPhaseScope initialize(options.startup_observer, StartupPhase::ProgramInitialize);
    std::unique_ptr<DFlash2Drafter> drafter;
    if (drafted) {
        drafter = std::make_unique<DFlash2Drafter>(*draft_parameters, *instance.draft_backing, instance.backing, spec.context,
                                                   spec.lanes, spec.chunk, call_widths(spec).back(), options.head_screens,
                                                   spec.trees(), device.stream);
    }
    std::unique_ptr<VisionTower> encoder;
    if (tower) { encoder = std::make_unique<VisionTower>(*tower, instance.backing, kVisionPatchRows, device.transfer_stream); }
    instance.program = std::make_unique<Program>(instance.trunk, plan_program(spec), device, std::move(drafter), std::move(encoder));
    Program& program = *instance.program;
    const auto& storage = instance.backing.stats();
    const auto* draft_storage = instance.draft_backing ? &instance.draft_backing->stats() : nullptr;
    program.set_weight_bytes(storage.device_capacity_bytes, draft_storage ? draft_storage->device_capacity_bytes : 0,
                             storage.pinned_bytes + storage.retained_host_bytes +
                             (draft_storage ? draft_storage->pinned_bytes + draft_storage->retained_host_bytes : 0));
    program.set_diagnostics(options.diagnostic_observer);
    const std::vector<TokenId> user = instance.frontend.tokenize_text("user");
    if (user.size() != 1) { throw std::runtime_error("Muse Glimmer 1.5: the tokenizer has no token for a user message's header"); }
    program.set_turn_tokens({.open = kMessageStart, .user = user.front(), .end = kEndTurn});
    if (options.dynamic_ablation && !scoring) { program.start_gate(*ablate->sidecar.gate); } // a score is the stock model's

    LoadSummary& load = out.load;
    load.prefill_signature = spec.lossless ? "muse-lossless-1" : eight_bit ? "muse-q8-g128-1" : spec.terms ? "muse-a4-terms-3" : "muse-a16-invariant";
    if (spec.int8_scores) { load.prefill_signature += "+int8-scores"; }
    if (spec.pv8) { load.prefill_signature += "+pv8"; }
    if (spec.header != 0) { load.prefill_signature += "+headers"; }
    if (spec.a8) { load.prefill_signature += "+a8"; }
    if (spec.mlp_terms != 0) { load.prefill_signature += spec.mlp_terms == 2 ? "+mlp-a4r2" : "+a4r3"; }
    if (spec.bf16_replies) { load.prefill_signature += spec.reply_terms == 3 ? "+replies-bf16-a4r3" : "+replies-bf16"; }
    if (spec.reply_tiles() == ReplyTiles::Terms) { load.prefill_signature += "+replies-a4r2-tiles"; }
    if (spec.replies && prompts_differ(options, eight_bit)) { load.prefill_signature += "+free-cache-resume"; }
    if (options.reference) { load.prefill_signature += "+reference"; }
    if (cache.enabled) {
        program.start_prefix(cache);
        program.set_coalesce_wait(prefix_coalesce_wait_seconds(options));
        if (options.ram_resize) { program.start_pressure(options.ram_free_bytes, automatic_host, options.diagnostic_observer); }
        if (const auto& file = cache.hybrid.persistent_file; !file.empty()) {
            std::string signature = "muse-ring" + std::to_string(kTargetRingSlots) + "-1;route=" + load.prefill_signature + ";artifact=" + hex_id(reader);
            if (draft_reader) { signature += ";draft=" + hex_id(*draft_reader); }
            load.prefix_cache = restore_summary(
                program.attach_prefix_file(file, hybrid_cache_fingerprint(options, signature, device.props, ablation_identity(ablate ? &*ablate : nullptr)), options.startup_observer));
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
    load.model_name        = eight_bit ? "Muse Glimmer 1.5 30B INT8" : "Muse Glimmer 1.5 30B NVFP4";
    if (lora) {
        const auto named = [](const std::optional<LoraBinding>& of) { return !of ? std::string{} : of->adapter->weights_path().parent_path().string() + ": " + of->describe(); };
        name_adapters(options, named(loras.always), named(lora), load);
        report_adapters(options, named(loras.always), named(lora), lora_bytes);
    }
    if (ablate) {
        report_ablate_sidecar(options, &*ablate, reader.artifact_id());
        load.ablate_sidecar   = ablate->path.string() + ": " + ablate->describe();
        load.dynamic_ablation = options.dynamic_ablation;
        if (options.dynamic_ablation && !scoring) { report_ablation_gate(options, *ablate->sidecar.gate); }
    }
    load.cuda_sync_mode    = device.sync_mode();
    load.weight_formats    = eight_bit ? std::vector<std::string>{"bf16", "q8_g128_fp16"} : std::vector<std::string>{"bf16", "fp32", "nvfp4_mul"};
    load.prefill_chunk     = spec.chunk;
    load.draft_head_screen = drafted && options.head_screens;
    // With a prompt's own attention arithmetic a cached turn's generated tokens hold the decode route's bits and a prompt's its own:
    // what a later request reuses decides which of the two a token has.
    load.request_invariant   = !(spec.replies && prompts_differ(options, eight_bit));
    load.fast_paths_disabled = !options.fast_paths;
    load.fast_paths_applicable = names(options, eight_bit, applies);
    load.fast_paths            = names(options, eight_bit, runs);
    fill_load_stats(load, instance.backing.stats(), false, began,
                    instance.draft_backing ? &instance.draft_backing->stats() : nullptr);
    out.model_metadata            = base_metadata(eight_bit ? "muse-glimmer-1.5-30b-int8" : "muse-glimmer-1.5-30b-nvfp4", kTargetVocabSize, kTargetHiddenSize, kTargetMaxContext);
    out.model_metadata.weights_id = eight_bit ? "q8_g128_fp16" : "nvfp4_mul";
    out.model_metadata.parameters = text_parameters();
    out.model_metadata.weight_bytes = weights + pinned; // the model, wherever its weights lie
    out.options                     = std::move(options);
    return out;
}

} // namespace infernix::runtime
