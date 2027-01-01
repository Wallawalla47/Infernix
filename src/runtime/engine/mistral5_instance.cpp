#include "runtime/engine/mistral5_instance.h"

#include "core/paged_kv_storage.h"
#include "core/startup.h"
#include "core/temporary_switches.h"
#include "artifact/formats.h"
#include "models/registry.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/engine_plan.h"
#include "runtime/engine/expert_memory.h"
#include "runtime/engine/instance_common.h"
#include "runtime/engine/kv_capacity.h"
#include "runtime/engine/model_instance.h"
#include "core/vmm_arena.h"
#include "runtime/expert_offload/memory_plan.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cwchar>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>

namespace infernix::runtime {
namespace m = models::mistral5;
namespace {

bool candidate(const EngineOptions& options, FastPath path) {
    const auto& paths = options.fast_path_candidates;
    return std::find(paths.begin(), paths.end(), path) != paths.end();
}

constexpr FastPath kPromptPaths[] = {FastPath::Mxfp4Bf16Prompt, FastPath::Bf16PromptMma, FastPath::Q8DualInt8};

// The configuration the prompt paths are qualified for (design §16.1), in every weight set.
bool prompt_paths_registered(const EngineOptions& o) {
    return o.fast_paths && !o.lossless && o.kv_cache == KvCacheStorage::Int8Group64 && !o.a8_activations && !o.expert_a4_activations &&
           !o.expert_a16_activations;
}

// The exact set holds no Q8 matrix.
bool prompt_path_applies(const EngineOptions& o, FastPath path) {
    return path != FastPath::Q8DualInt8 || o.dense_weights != DenseWeights::Exact;
}

// free-cache-resume, on every weight set and KV format (design §16.2), ahead
// of its gate: the next turn resumes from its reply as it was decoded, its
// first token after 32 ms in place of 234.
bool replies_registered(const EngineOptions& o) {
    return o.fast_paths && !o.lossless && !o.reference && o.purpose == EnginePurpose::Generation && o.context_cache.enabled &&
           o.context_cache.host_capacity_bytes != 0;
}

bool groups_registered(const EngineOptions& o) {
    return prompt_paths_registered(o) && o.dense_weights == DenseWeights::Dense8 &&
           o.purpose == EnginePurpose::Generation && o.max_concurrency > 1 && o.prefill_groups && !o.dynamic_ablation;
}

// The default route's selection joins the named candidates, so every
// later reader sees one list.
void select_default_paths(EngineOptions& o) {
    const bool registered = prompt_paths_registered(o);
    const auto& out = o.fast_path_exclusions;
    for (const auto path : out) {
        const bool prompt = prompt_path_applies(o, path) &&
                            std::find(std::begin(kPromptPaths), std::end(kPromptPaths), path) != std::end(kPromptPaths);
        const bool replies = path == FastPath::FreeCacheResume && replies_registered(o);
        const bool groups = path == FastPath::PrefillGroups && groups_registered(o);
        if (candidate(o, path) || !(replies || groups || (registered && prompt))) {
            throw std::invalid_argument(std::string("Mistral 5 --no-fast-path ") + fast_path_name(path) +
                                        ": the default route of this configuration does not select it");
        }
    }
    const auto excluded = [&](FastPath path) { return std::find(out.begin(), out.end(), path) != out.end(); };
    if (replies_registered(o) && !candidate(o, FastPath::FreeCacheResume) && !excluded(FastPath::FreeCacheResume)) {
        o.fast_path_candidates.push_back(FastPath::FreeCacheResume);
    }
    if (!registered) { return; }
    if (groups_registered(o) && !candidate(o, FastPath::PrefillGroups) && !excluded(FastPath::PrefillGroups)) {
        o.fast_path_candidates.push_back(FastPath::PrefillGroups);
    }
    for (const auto path : kPromptPaths) {
        if (prompt_path_applies(o, path) && !candidate(o, path) && !excluded(path)) {
            o.fast_path_candidates.push_back(path);
        }
    }
}

// The --chat-template file's text, empty without one.
std::string read_chat_template(const EngineOptions& o) {
    if (o.chat_template_path.empty()) { return {}; }
    std::ifstream file(o.chat_template_path, std::ios::binary);
    std::string text{std::istreambuf_iterator<char>(file), {}};
    if (!file || text.empty()) {
        throw std::invalid_argument("cannot read the chat template " + o.chat_template_path.string());
    }
    return text;
}

void check_outputs(const EngineOptions& o, const artifact::Reader& reader, const artifact::PeftLoraAdapter* adapter) {
    const auto same = [](const std::filesystem::path& a, const std::filesystem::path& b) {
        std::error_code error;
        if (std::filesystem::equivalent(a, b, error)) { return true; }
#ifdef _WIN32
        return _wcsicmp(a.c_str(), b.c_str()) == 0;
#else
        return a == b;
#endif
    };
    const std::array outputs{o.expert_state_path, o.route_trace_path, o.context_cache.hybrid.persistent_file,
                             m::cpu_rate_path(o)};
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        if (outputs[i].empty()) { continue; }
        if (!o.ablate_sidecar_path.empty() && same(outputs[i], o.ablate_sidecar_path)) {
            throw std::invalid_argument("Mistral 5 output path overlaps the ablation sidecar");
        }
        if (adapter && (same(outputs[i], adapter->weights_path()) || same(outputs[i], adapter->config_path()))) {
            throw std::invalid_argument("Mistral 5 output path overlaps the LoRA adapter");
        }
        if (!o.expert_stripe_path.empty() && same(outputs[i], o.expert_stripe_path)) {
            throw std::invalid_argument("Mistral 5 output path overlaps the expert stripe");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (!outputs[j].empty() && same(outputs[i], outputs[j])) {
                throw std::invalid_argument("Mistral 5 trace, expert state and prefix files must be distinct");
            }
        }
        for (std::size_t k = 0; k < reader.directory().files.size(); ++k) {
            if (same(outputs[i], reader.file_path(k))) {
                throw std::invalid_argument("Mistral 5 output path overlaps a model part");
            }
        }
    }
}

} // namespace

EngineOptions normalize_mistral5_options(EngineOptions o, bool q2_draft, bool indexed) {
    validate_common_engine_options(o, /*mistral5=*/true);
    refuse_inapplicable_options(o, option_models(OptionModel::Mistral5), model_kind(OptionModel::Mistral5).refusal_prefix);
    if (o.dynamic_lora() && (!o.dynamic_ablation || o.ablate_sidecar_path.empty())) {
        throw std::invalid_argument("--dynamic-lora requires --ablation-gate");
    }
    const bool scoring = o.purpose == EnginePurpose::CausalScoring;
    if (o.max_context_auto) { throw std::invalid_argument(scoring ? kMaxContextAutoScoring : kMaxContextAutoOffloaded); }
    if (o.max_context < 2 || o.max_context > 1048576 || o.rope_yarn_factor != 1.0F) {
        throw std::invalid_argument("Mistral 5 requires a native context in [2,1048576] and no YaRN override");
    }
    if (o.dense_weights == DenseWeights::Automatic) {
        // The design reference and 8-bit activations read the
        // checkpoint's own scales, which leave its other matrices in BF16.
        o.dense_weights = o.reference || o.a8_activations ? DenseWeights::Mixed8
                           : o.lossless ? DenseWeights::Exact : DenseWeights::Dense8;
    }
    // The profile the bundled Q2 drafter was timed on (design §16.3).
    const bool measured = !scoring && !o.lossless && !o.a8_activations && !o.expert_a4_activations && q2_draft &&
                          o.kv_cache == KvCacheStorage::Int8Group64;
    const bool single_draft = measured && o.max_concurrency == 1;
    // Automatic drafting. Beyond four lanes the drafter's memory
    // costs more expert hits than its drafts return. A decision lane decodes a token or two and is not one of the four.
    const bool drafted = measured && o.max_concurrency - std::min(o.decision_lanes, o.max_concurrency) <= 4;
    const bool auto_copies = !scoring && (o.speculative.ngram_draft_tokens_auto ||
                                          (o.speculative.backend_auto && !o.speculative.ngram_draft_tokens_set));
    if (!scoring && o.speculative.backend_auto) {
        if (!o.speculative.draft_tokens_auto || o.speculative.draft_min_p ||
            o.speculative.backend != SpeculativeBackend::None) {
            throw std::invalid_argument("Mistral 5 --spec auto requires automatic depth and no min-p cut");
        }
        o.speculative.backend = drafted ? SpeculativeBackend::Mtp : SpeculativeBackend::None;
    }
    const bool mtp = !scoring && o.speculative.backend == SpeculativeBackend::Mtp;
    if (auto_copies && !o.speculative.ngram_draft_tokens) {
        // The tokens are plain decoding's either way. Copies of up to m::kMaxCopies on request only: on three edits of files they were -5 to
        // +8 % faster over three pairs of servers and the answers behind them 0.7 % slower (2026-12-22), for 27 fewer expert frames.
        o.speculative.ngram_draft_tokens = drafted && mtp ? std::min<std::uint32_t>(m::kMaxDrafts, o.max_context - 2) : 0;
        o.speculative.ngram_draft_tokens_auto = false;
    }
    if (!scoring && !mtp && o.speculative.draft_min_p) {
        throw std::invalid_argument("Mistral 5 --spec-min-p requires --spec mtp");
    }
    if (const auto p = o.speculative.draft_min_p; p && !scoring && mtp && !(*p >= 0.0F && *p <= 1.0F)) {
        throw std::invalid_argument("Mistral 5 --spec-min-p must be in [0,1]");
    }
    if (o.reference) {
        if (!o.mistral5_reference_experts) { o.mistral5_reference_experts = Mistral5ReferenceExperts::Mxfp8; }
        if (o.mistral5_reference_experts != Mistral5ReferenceExperts::Mxfp8 &&
            o.mistral5_reference_experts != Mistral5ReferenceExperts::Bf16) {
            throw std::invalid_argument("invalid Mistral 5 reference expert arithmetic");
        }
    } else if (o.mistral5_reference_experts) {
        throw std::invalid_argument("--reference-experts requires --reference");
    }
    if (o.lossless && !o.reference && o.dense_weights != DenseWeights::Exact) {
        throw std::invalid_argument("Mistral 5 --lossless requires exact weights");
    }
    const bool reference_cache = o.reference && o.kv_cache == KvCacheStorage::Fp8Blocked;
    if (o.lossless && ((o.kv_cache != KvCacheStorage::BFloat16 && !reference_cache) || mtp || o.expert_a16_activations)) {
        // infernix-serve has no --reference: a start names the route it was given.
        throw std::invalid_argument(std::string("Mistral 5 ") + (o.reference ? "--reference requires bf16 or fp8-blocked KV" : "--lossless requires bf16 KV") +
                                    ", no --a16-activations and no speculation");
    }
    if (o.logits_dtype != LogitsDtype::FP32 && o.logits_dtype != LogitsDtype::BF16) {
        throw std::invalid_argument("Mistral 5 requires fp32 or bf16 logits");
    }
    if (o.a8_activations && (o.lossless || !o.fast_paths || o.expert_a16_activations || o.expert_a4_activations)) {
        throw std::invalid_argument("Mistral 5 --a8-activations excludes lossless, reproducible and other activation overrides");
    }
    if (o.expert_a4_activations && (o.lossless || !o.fast_paths || o.expert_a16_activations)) {
        throw std::invalid_argument("Mistral 5 --expert-a4-activations excludes lossless, reproducible and A16");
    }
    select_default_paths(o);
    const bool sampled = candidate(o, FastPath::SampledMtpDrafts);
    const bool prompt_mma = candidate(o, FastPath::Bf16PromptMma);
    const bool prompt_q8 = candidate(o, FastPath::Q8DualInt8);
    const bool prompt_experts = candidate(o, FastPath::Mxfp4Bf16Prompt);
    const bool short_prompts = candidate(o, FastPath::Mxfp4Bf16ShortPrompt);
    const bool free_resume = candidate(o, FastPath::FreeCacheResume);
    const bool groups = candidate(o, FastPath::PrefillGroups);
    if (o.fast_path_candidates.size() != std::size_t(sampled) + std::size_t(prompt_mma) +
                                             std::size_t(prompt_experts) + std::size_t(prompt_q8) +
                                             std::size_t(short_prompts) + std::size_t(free_resume) + std::size_t(groups) ||
        ((sampled || free_resume || groups) && scoring) ||
        (!o.fast_path_candidates.empty() && (!o.fast_paths || o.lossless))) {
        throw std::invalid_argument("Mistral 5 requires distinct native candidates with fast paths enabled. "
                                    "Only bf16-prompt-mma, mxfp4-bf16-prompt, mxfp4-bf16-short-prompt and q8-dual-int8 support scoring");
    }
    if (groups) {
        const char* const blocker = o.max_concurrency <= 1     ? "one lane (--max-concurrency 1)"
                                    : !o.prefill_groups        ? "--prefill-groups off"
                                    : o.dynamic_ablation       ? "a gate (--dynamic-ablation, --dynamic-lora)"
                                    : o.expert_a4_activations  ? "--expert-a4-activations"
                                    : o.a8_activations         ? "--a8-activations"
                                                               : nullptr;
        if (blocker != nullptr) { throw std::invalid_argument(std::string("Mistral 5 --fast-path prefill-groups has no groups with ") + blocker); }
    }
    if (prompt_experts && (o.a8_activations || o.expert_a4_activations || o.expert_a16_activations)) {
        throw std::invalid_argument("Mistral 5 mxfp4-bf16-prompt excludes the activation overrides");
    }
    if (short_prompts && !prompt_experts) {
        throw std::invalid_argument("Mistral 5 mxfp4-bf16-short-prompt requires mxfp4-bf16-prompt");
    }
    if (prompt_q8 && (!prompt_path_applies(o, FastPath::Q8DualInt8) || o.a8_activations)) {
        throw std::invalid_argument("Mistral 5 q8-dual-int8 requires dense8 or mixed8 weights and 16-bit activations");
    }
    if (sampled && (!mtp || o.speculative.draft_min_p)) {
        throw std::invalid_argument("Mistral 5 sampled-mtp-drafts requires MTP without --spec-min-p");
    }
    if (o.expert_tail_skip && (o.expert_tail_skip >= 10 || scoring || !o.fast_paths || o.a8_activations ||
                               !m::cpu_assist_requested(o))) {
        throw std::invalid_argument("Mistral 5 --expert-tail-skip needs rank 1..9, generation with CPU-assisted "
                                    "A16 decode, and excludes --reproducible and --lossless");
    }
    if (scoring || o.expert_state_off) { o.expert_state_path.clear(); }
    if (scoring && !o.route_trace_path.empty()) {
        throw std::invalid_argument("Mistral 5 route tracing requires generation");
    }
    if (!scoring && o.route_trace_path.empty()) { o.route_trace_path = expert_offload::testing::route_trace(); }
    if (o.expert_ram_layout && o.expert_ram_layout != ExpertRamLayout::Full &&
        o.expert_ram_layout != ExpertRamLayout::Exclusive) {
        throw std::invalid_argument("invalid Mistral 5 expert RAM layout");
    }
    if (o.dense_weights != DenseWeights::Dense8 && o.dense_weights != DenseWeights::Mixed8 &&
        o.dense_weights != DenseWeights::Exact) {
        throw std::invalid_argument("invalid Mistral 5 weights");
    }
    if (o.prefill_chunk > m::kMaxPrefillChunk) { throw std::invalid_argument("Mistral 5 chunk exceeds 16384"); }
    if (o.prefill_chunk > 4096 && (scoring || o.lossless || o.kv_cache != KvCacheStorage::Int8Group64)) {
        throw std::invalid_argument("Mistral 5 chunks above 4096 require INT8 KV");
    }
    o.prefill_chunk = std::min(o.max_context, o.prefill_chunk);
    if (scoring && (o.max_concurrency > 1 || o.enable_vision || !o.context_cache.hybrid.persistent_file.empty() ||
        o.speculative.backend != SpeculativeBackend::None || o.speculative.backend_auto ||
        !o.speculative.draft_model.empty() || o.speculative.ngram_draft_tokens)) {
        publish_diagnostic(o.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5 scoring uses one window without vision, speculation or prefix reuse");
    }
    if (scoring) {
        o.max_concurrency = 1;
        o.max_pending_requests = 1;
        o.decision_lanes = 0;
        o.kv_capacity = KvCapacityPolicy::explicit_capacity(o.max_context);
    } else {
        if (o.enable_vision && o.lossless) {
            throw std::invalid_argument(std::string("Mistral 5 ") + (o.reference ? "--reference" : "--lossless") + " takes text only (no --vision)");
        }
        if (!o.enable_vision && o.vision_offload == VisionOffload::On) {
            throw std::invalid_argument("Mistral 5 --vision-offload on needs --vision");
        }
        if (o.enable_vision) {
            if (o.vision_offload == VisionOffload::Auto) { o.vision_offload = VisionOffload::On; }
            const auto limit = o.vision_max_merged_tokens;
            o.vision_max_merged_tokens = limit ? std::min(limit, 3025U) : 3025U;
        }
        if ((!mtp && o.speculative.backend != SpeculativeBackend::None) || !o.speculative.draft_model.empty()) {
            throw std::invalid_argument("Mistral 5 drafts with its bundled MTP (--spec mtp)");
        }
        const SpeculativeOptions defaults;
        if (const auto& copies = o.speculative; copies.ngram_draft_tokens) {
            if (o.lossless || copies.ngram_draft_tokens_auto || copies.ngram_draft_tokens > m::kMaxCopies ||
                copies.ngram_min_match < 4 || copies.ngram_min_match > 64) {
                throw std::invalid_argument("Mistral 5 --ngram-draft-tokens copies 1-15 drafts with a minimum match "
                                            "of 4-64 tokens, without --lossless");
            }
        } else if (copies.ngram_draft_tokens_auto || copies.ngram_min_match != defaults.ngram_min_match) {
            throw std::invalid_argument("Mistral 5 --ngram-min-match and --ngram-draft-tokens need a copy window of "
                                        "1-15 drafts");
        }
        if (o.speculative.ngram_batch_draft_tokens) {
            throw std::invalid_argument("Mistral 5 copies with one window at every lane count (ngram_batch_draft_tokens must be 0)");
        }
        const auto& trees = o.speculative;
        const auto nodes = trees.draft_tree_nodes[0];
        if (trees.draft_tree_auto) {
            throw std::invalid_argument("Mistral 5 --draft-tree-nodes takes a size of 4-32, not auto");
        }
        if (!nodes && std::any_of(trees.draft_tree_nodes.begin(), trees.draft_tree_nodes.end(), [](auto n) { return n != 0; })) {
            throw std::invalid_argument("Mistral 5 --draft-tree-nodes needs a size for one request, the only rounds with trees");
        }
        if (trees.ngram_tree_nodes || nodes) {
            if (trees.ngram_tree_nodes && (trees.ngram_tree_nodes < 4 || trees.ngram_tree_nodes > 32 || trees.ngram_draft_tokens < 2)) {
                throw std::invalid_argument("Mistral 5 --ngram-tree-nodes is 4-32 with --ngram-draft-tokens 2-15");
            }
            if (nodes && (!mtp || nodes < 4 || nodes > 32)) {
                throw std::invalid_argument("Mistral 5 --draft-tree-nodes is 4-32 with --spec mtp");
            }
            if (o.lossless || o.dynamic_ablation || o.kv_cache == KvCacheStorage::Bf16Packed || (nodes && (trees.draft_min_p || candidate(o, FastPath::SampledMtpDrafts)))) {
                throw std::invalid_argument("Mistral 5 trees take no --lossless, --dynamic-ablation or packed KV, "
                                            "and MTP trees no --spec-min-p or sampled-mtp-drafts");
            }
        }
        if (mtp) {
            auto& spec = o.speculative;
            if (spec.draft_tokens > m::kMaxDrafts ||
                (spec.proposal_head != ProposalHead::Auto && spec.proposal_head != ProposalHead::Full &&
                 spec.proposal_head != ProposalHead::Optimized)) {
                throw std::invalid_argument("Mistral 5 drafters take 1-7 drafts and a full or indexed head");
            }
            // An automatic length is chosen each round, up to this many. A
            // cut, a tree or four-rank sampling fixes it.
            const bool paced = spec.draft_tokens_auto && !spec.draft_min_p && !nodes && !sampled;
            if (!spec.draft_tokens || spec.draft_tokens_auto) {
                // MTP's are made one by one, and up to 5 or 7 measured
                // level with 3.
                const auto depth = !paced && single_draft ? 1U : 3U;
                spec.draft_tokens = std::min(spec.draft_tokens ? std::min(spec.draft_tokens, depth) : depth, o.max_context - 1);
            }
            spec.backend_auto = false;
            spec.draft_tokens_auto = paced;
            if (spec.proposal_head == ProposalHead::Auto) {
                // Indexed proposals change the distribution used by the confidence cut.
                // Keep the full denominator unless that combination was requested.
                const bool calibrated = (paced || (single_draft && spec.draft_tokens == 1)) && indexed && !spec.draft_min_p &&
                                        o.logits_dtype == LogitsDtype::FP32;
                spec.proposal_head = calibrated ? ProposalHead::Optimized : ProposalHead::Full;
            }
        } else if (o.speculative.proposal_head == ProposalHead::Optimized) {
            throw std::invalid_argument("Nano --lm-head-draft requires a drafter");
        }
        const auto lane_pages = (o.max_context + 63) / 64;
        const auto pages = (o.kv_capacity.explicit_tokens + 63ULL) / 64;
        if (o.kv_capacity.mode == KvCapacityMode::Explicit &&
            (pages < lane_pages || pages > lane_pages * o.max_concurrency)) {
            throw std::invalid_argument("Mistral 5 KV capacity must cover one to max-concurrency contexts in pages");
        }
        publish_diagnostic(o.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5 %s generation, shared KV pool, %s",
                           mtp && o.speculative.ngram_draft_tokens ? "chain MTP and history copies"
                           : mtp ? "chain MTP" : o.speculative.ngram_draft_tokens ? "history copies" : "plain",
                           o.use_cuda_graph && !o.lossless ? "captured target decode" : "eager execution");
    }
    auto& cache = o.context_cache;
    if (!scoring && cache.enabled && cache.host_capacity_bytes == 0) {
        throw std::invalid_argument(std::string("Mistral 5: ") + kPrefixCacheNeedsHostTier);
    }
    if (!scoring && !cache.enabled && (!cache.hybrid.persistent_file.empty() || cache.ssd_capacity_bytes)) {
        throw std::invalid_argument("Mistral 5 prefix storage requires a host cache");
    }
    if (scoring || !cache.enabled) {
        cache = ContextCacheOptions{.enabled = false};
        cache.host_capacity_bytes = 0;
    } else if (cache.hybrid.tool_call_hold.value_or(std::chrono::milliseconds{0}).count() < 0) {
        throw std::invalid_argument("Mistral 5 --cache-tool-hold-secs must not be negative");
    }
    cache.hybrid.device_snapshot_slots = 0;
    cache.hybrid.tool_call_hold = cache.enabled ? cache.hybrid.tool_call_hold.value_or(kDefaultToolCallHold) : std::chrono::milliseconds{0};
    // Off until the idle pass is measured to shorten the next turn.
    auto& quiet = cache.hybrid.next_turn_prefill_quiet;
    if (!quiet || !cache.enabled) { quiet = std::chrono::milliseconds{0}; }
    if (quiet->count() < 0 || *quiet > std::chrono::milliseconds{3'600'000}) {
        throw std::invalid_argument("Mistral 5 --cache-next-turn-ms must be 0 to 3600000");
    }
    cache.host_growth_capacity_bytes.reset();
    // A later change of working directory must not redirect shutdown saves.
    for (auto* path : {&cache.hybrid.persistent_file, &cache.ssd_directory, &o.expert_state_path,
                       &o.route_trace_path, &o.expert_stripe_path}) {
        if (!path->empty()) { *path = std::filesystem::absolute(*path).lexically_normal(); }
    }
    if (scoring) { o.enable_vision = false; }
    if (!mtp) {
        SpeculativeOptions copies;
        if (!scoring) {
            copies.ngram_draft_tokens = o.speculative.ngram_draft_tokens;
            copies.ngram_min_match = o.speculative.ngram_min_match;
            copies.ngram_tree_nodes = o.speculative.ngram_tree_nodes;
            copies.draft_tree_paths = o.speculative.draft_tree_paths;
        }
        o.speculative = std::move(copies);
    }
    o.fast_paths = sampled || free_resume || groups || prompt_mma || prompt_experts || prompt_q8 ||
                   o.a8_activations ||
                   o.expert_a4_activations || o.expert_tail_skip != 0;
    o.embedding_host = true;
    if (scoring || o.lossless) { o.use_cuda_graph = false; }
    return o;
}

Mistral5Instance::~Mistral5Instance() {
    program.reset();
    if (shelf && key && model) { shelf->keep(std::move(*key), std::move(model)); }
}

ConstructedMistral5 construct_mistral5(EngineOptions& o, DeviceContext& device, EnginePlan* planned,
                                       const std::shared_ptr<ModelShelf>& shelf) {
    const auto start = std::chrono::steady_clock::now();
    // The mixer's stream runs above the routed experts' beside it, which waits on CPU and link work anyway
    // (design §16.6).
    if (!planned) { device.raise_stream_priority(); }
    artifact::Reader reader(o.artifact_path);
    StartupPhaseScope planning(o.startup_observer, StartupPhase::TargetPlan);
    artifact::Binder resources(reader);
    const auto token = resources.resource("text", "tekken.json");
    const auto bind = [&](bool streamed) {
        auto p = m::plan_trunk(reader, o.dense_weights, {
            .lossless = o.lossless, .reference = o.mistral5_reference_experts, .a8 = o.a8_activations,
            .a4_prompt = o.expert_a4_activations,
            .vision = o.enable_vision ? std::optional(o.vision_offload) : std::nullopt,
            .stream_experts = streamed, .draft = o.speculative.backend == SpeculativeBackend::Mtp,
            .indexed_head = o.speculative.proposal_head == ProposalHead::Optimized,
            .screen = o.head_screens && !o.speculative.draft_min_p, .split_head = o.head_screens && o.purpose == EnginePurpose::Generation,
            .lora_path = streamed ? std::filesystem::path{} : o.lora_path,
            .ablate_path = streamed ? std::filesystem::path{} : o.ablate_sidecar_path,
            .gated_lora_path = streamed ? std::filesystem::path{} : o.dynamic_lora_path});
        p.direct.host_reserve_bytes = o.ram_free_bytes;
        p.bf16_logits = o.logits_dtype == LogitsDtype::BF16;
        if (streamed) { p.expert_stripe = o.expert_stripe_path; }
        return p;
    };
    auto plan = bind(false);
    check_outputs(o, reader, plan.lora.adapter.get());
    if (o.dynamic_ablation && (!plan.ablate || !plan.ablate->sidecar.gate)) {
        throw std::invalid_argument("--dynamic-ablation on needs a Mistral 5 sidecar with a gate");
    }
    const auto adapters = plan.lora_bytes() + plan.cut_bytes();
    const auto weights = plan.device_bytes() - adapters;
    WeightConversionSummary conversion;
    conversion.weight_set = o.dense_weights == DenseWeights::Dense8 ? "dense8"
                          : o.dense_weights == DenseWeights::Mixed8 ? "mixed8" : "exact";
    conversion.matrices = plan.converted.matrices.size() + plan.head_source.matrices.size();
    auto matrices = plan.converted.matrices;
    matrices.insert(matrices.end(), plan.head_source.matrices.begin(), plan.head_source.matrices.end());
    for (const auto& item : matrices) {
        const auto count = item.geometry.elements;
        conversion.bf16_bytes += 2 * count;
        conversion.encoded_bytes += item.geometry.bytes;
        if (item.geometry.format == QType::FP8_E4M3FN_G32_E8M0) {
            conversion.mxfp8_parameters += count;
        } else if (item.object == plan.head) {
            conversion.q8_head_parameters += count;
        } else {
            conversion.q8_projection_parameters += count;
        }
    }
    // Placement depends on the host budget. Hold a matching model
    // through that reading, then require the chosen placement too.
    const auto ablation = ablation_identity(plan.ablate ? &*plan.ablate : nullptr);
    std::optional<ModelKey> shelf_key;
    ModelShelf::Lease lease;
    if (shelf && !planned) {
        models::LoadOptions load;
        load.ablate = o.ablate_sidecar_path;
        load.certified_head = plan.split_head_bytes != 0;
        load.dynamic_lora = o.dynamic_lora();
        load.vision = o.enable_vision;
        load.vision_offload = o.enable_vision && o.vision_offload != VisionOffload::Off;
        if (plan.draft) {
            load.speculative = o.speculative.backend;
            load.proposal_head = o.speculative.proposal_head;
            load.proposal_head_screen = plan.proposal() && plan.proposal()->screen.has_value();
        }
        load.lossless = o.lossless;
        load.reference = o.reference;
        LoraFiles files;
        if (const auto& a = plan.lora.adapter) {
            files = LoraFiles(*a);
        }
        shelf_key = model_key(models::Architecture::Mistral5, o, load, reader, files);
        shelf_key->ablate_sha256 = ablation;
        lease = shelf->lease_offloaded(*shelf_key);
    }
    auto host = host_memory_snapshot();
    host.available_physical += lease.memory().host_bytes;
    host.available_commit += lease.memory().host_bytes;
    auto readings = open_vram_budget_source(device.device, o.vram_past_budget);
    const auto vram = lease.memory().credit(readings->query());
    auto& cache = o.context_cache;
    const auto stride = ops::offloaded_moe::mxfp4_record_bytes(ops::offloaded_moe::kMistral5Shape);
    const auto keys = static_cast<std::uint64_t>(plan.config.ffns_of(m::Ffn::Moe)) * 512;
    const bool assist = m::cpu_assist_requested(o) && keys;
    const bool exclusive = keys && o.purpose == EnginePurpose::Generation &&
                           o.expert_ram_layout == ExpertRamLayout::Exclusive && !o.expert_ram_bytes;
    const auto bank_bytes = keys * stride;
    auto demand = expert_ram_demand(o, {.expert_banks = bank_bytes,
        .other_pinned = plan.direct.pinned_capacity_bytes - bank_bytes, .experts_in_ram = keys != 0},
        cache.enabled ? cache.host_capacity_bytes.value_or(0) : 0, vram);
    demand.load_staging += plan.direct.later_pinned_bytes;
    const bool automatic_host = !cache.host_capacity_bytes;
    if (cache.enabled && automatic_host) {
        const auto host_tier = auto_host_tier(o, host, demand, !planned);
        demand.prefix_cache = host_tier.bytes;
        cache.host_capacity_bytes = host_tier.bytes;
        if (host_tier.ceiling > host_tier.bytes) { cache.host_growth_capacity_bytes = host_tier.ceiling; }
    }
    const auto ledger = expert_offload::plan_host_memory(host, demand);
    const bool streamed = keys && (exclusive || !o.expert_stripe_path.empty() ||
                                    ledger.placement == expert_offload::ExpertPlacement::Tier);
    if (streamed) {
        // Tier placement changes only the expert banks. Retain the
        // same parsed PEFT files and scales that named the lease.
        auto tier = bind(true);
        tier.lora = std::move(plan.lora);
        tier.always_lora = std::move(plan.always_lora);
        tier.ablate = std::move(plan.ablate);
        plan = std::move(tier);
    }
    const auto pinned = plan.direct.pinned_capacity_bytes;
    const auto channel = (assist ? m::cpu_channel_bytes() : streamed ? sizeof(std::uint32_t) : 0) +
                         (streamed ? m::fetch_channel_bytes() : 0);
    plan.direct.later_pinned_bytes += channel;
    const auto headroom = expert_offload::display_headroom(vram.display, false, o.vram_headroom_bytes);
    const auto arch = std::string(models::architecture_name(models::Architecture::Mistral5));
    const auto allocations = std::array<std::uint64_t, 9>{plan.direct.device_capacity_bytes, plan.converted.bytes,
        plan.packed_bytes, plan.constant_bytes(), plan.split_head_bytes, plan.lora_bytes(), plan.cut_bytes(), assist ? sizeof(std::uint32_t) : 0,
        streamed ? sizeof(std::uint32_t) : 0};
    const auto required = planned_start_device_bytes(allocations);
    const auto free = free_device_bytes(vram);
    const auto after = planned_free_after_weights(free, required);
    const int stages = o.speculative.draft_tokens_auto && plan.draft
        ? m::proposal_stages(static_cast<int>(o.speculative.draft_tokens)) : 0;
    const bool close = m::close_graph(stages != 0, o.dynamic_ablation, static_cast<int>(o.max_context),
                                      static_cast<int>(o.prefill_chunk));
    // Same eligibility as plan_program's separate state for tail_tap.
    const int taps = close && candidate(o, FastPath::FreeCacheResume) && o.context_cache.enabled &&
                     !o.expert_a4_activations && !kv_storage_has_exact_window(o.kv_cache) &&
                     m::tap_graphs(static_cast<int>(o.max_context), static_cast<int>(o.prefill_chunk)) ? m::kTapGraphs : 0;
    const int prompts = close && m::prompt_graphs(static_cast<int>(o.max_context), static_cast<int>(o.prefill_chunk))
                            ? m::kPromptGraphs : 0;
    const auto graphs = o.use_cuda_graph ? static_cast<unsigned>(m::decode_graph_count(
        static_cast<int>(o.max_concurrency), plan.draft
            ? static_cast<int>(o.speculative.draft_tokens) : 0,
        static_cast<int>(o.speculative.ngram_draft_tokens), static_cast<int>(o.max_context),
        o.speculative.ngram_tree_nodes || o.speculative.draft_tree_nodes[0]
            ? std::clamp(static_cast<int>(o.speculative.draft_tree_paths), 2, m::kMaxPaths) : 0,
        static_cast<int>(std::max(o.speculative.ngram_tree_nodes
                                      ? std::min(o.speculative.ngram_draft_tokens, static_cast<std::uint32_t>(m::kMaxDrafts)) : 0U,
                                  o.speculative.draft_tree_nodes[0] ? o.speculative.draft_tokens : 0U)),
        stages, o.dynamic_lora(),
        m::pair_copy_depths(static_cast<int>(o.max_concurrency), static_cast<int>(o.speculative.ngram_draft_tokens),
                            static_cast<int>(o.max_context))) + close + prompts + taps) : 0U;
    // With --gpu-step-trace 26 graphs took 366 MiB, 14 each (two lanes, --spec auto; RTX 5090, 2026-12-26): 20 a graph then.
    // The two-segment snapshot calls add about 100 MiB for 16 graphs
    // (234 MiB total). Price each as one and a half ordinary captures
    // in both the fixed-pool and elastic planners.
    const unsigned histories = stages && o.max_concurrency == 2 && o.max_context > 2 ? 2U : 0U;
    const auto graph_units = graphs ? graphs + (taps + 1) / 2 + histories : 0U;
    const auto graph_allowance = graph_units * expert_offload::graph_executable_bytes(5);
    const auto fixed_room = after > headroom ? after - headroom : 0;
    const auto budget = fixed_room > graph_allowance ? fixed_room - graph_allowance : 0;
    const auto ram = pinned + plan.direct.later_pinned_bytes;
    auto reason = artifact::pinned_shortfall(plan.direct, host.available_physical);
    if (reason.empty() && host.available_commit < ram) { reason = "Mistral 5 execution exceeds available host commit"; }
    // Prepare native views at the same offsets as a load. Planning only
    // reads the small binding constants and never allocates the payloads.
    auto geometry = m::load_trunk(reader, m::TrunkPlan(plan), nullptr);
    const auto minimum = (o.max_context + 63) / 64;
    const auto maximum = minimum * o.max_concurrency;
    using Cache = expert_offload::ExpertResidency;
    // KV and workspace never shrink, so their fit keeps the larger headroom
    // of a fixed pool. Frames that follow free VRAM leave the smaller one.
    const bool elastic = o.purpose == EnginePurpose::Generation && VmmArena::supported(device.device);
    const auto frame_headroom = expert_offload::display_headroom(vram.display, elastic, o.vram_headroom_bytes);
    const auto frame_room = headroom > frame_headroom && after > headroom ? headroom - frame_headroom : 0;
    const auto shape = m::expert_layout(static_cast<std::uint32_t>(geometry.config.ffns_of(m::Ffn::Moe)), o.lossless);
    if (!o.prefill_chunk) {
        // A wider prompt shares each expert transfer across more
        // tokens but consumes more workspace. Use it only if the
        // requested context still fits with room for the expert
        // tables and one cache allocation.
        o.prefill_chunk = std::min(o.max_context, 128U);
        // The blocked FP8 rows are the reference's.
        const bool wide_kv = o.kv_cache != KvCacheStorage::Fp8Blocked;
        if (!o.lossless && o.max_context >= 4096 && wide_kv) {
            // INT8 KV may take a whole 16K prompt at once. Several lanes
            // take such calls only where the expert cache lends their
            // scratch with every lane's KV mapped: resident, it would
            // cost all of them their frames. Scoring's calls end at 4096.
            const bool widest = o.purpose == EnginePurpose::Generation && o.kv_cache == KvCacheStorage::Int8Group64 &&
                                (o.max_concurrency == 1 || (shape.layers && !streamed));
            // The pages a start with this capacity maps: an explicit one's own, which may be several contexts.
            const auto requested = o.kv_capacity.mode == KvCapacityMode::Explicit
                                       ? std::max(minimum, (o.kv_capacity.explicit_tokens + 63) / 64) : minimum;
            const bool lends = o.purpose == EnginePurpose::Generation && shape.layers && !streamed;
            const auto lendable = [&] {
                const auto kv = o.kv_capacity.mode == KvCapacityMode::Explicit ? requested : maximum;
                const auto wide = m::plan_program(geometry, o, kv, {.vision = false, .prompt = true});
                const auto used = wide.device_bytes() + Cache::table_bytes(shape, wide.columns());
                if (used >= budget) { return false; }
                const auto held = std::min<std::uint64_t>((budget - used) / stride, Cache::max_frames(shape));
                const std::vector<std::uint64_t> pitches(shape.layers, stride);
                return expert_offload::lend_capacity(pitches, 512, static_cast<std::uint32_t>(held)).lends(wide.prompt_required);
            };
            for (const auto size : {16384U, 8192U, 4096U, 2048U, 1024U, 512U}) {
                if (size > o.max_context || (size > 4096 && !widest)) { continue; }
                o.prefill_chunk = size;
                if (size > 4096 && o.max_concurrency > 1 && !lendable()) { continue; }
                const auto wide = m::plan_program(geometry, o, minimum);
                // Beside an explicit capacity above one context the scratch must fit as well, or be lent by the expert cache:
                // otherwise a narrower chunk starts where this one would be refused.
                if (wide.device_bytes() + Cache::table_bytes(shape, wide.columns()) + Cache::kChunkBytes < budget &&
                    (requested == minimum || m::plan_program(geometry, o, requested).device_bytes() <= budget || (lends && lendable()))) {
                    break;
                }
                o.prefill_chunk = 128;
            }
        }
    }
    auto layout = m::plan_program(geometry, o, minimum);
    auto minimum_bytes = layout.device_bytes();
    if (o.kv_capacity.mode == KvCapacityMode::Explicit) {
        const auto requested = (o.kv_capacity.explicit_tokens + 63) / 64;
        if (requested != minimum) { layout = m::plan_program(geometry, o, requested); }
    } else if (minimum < maximum && minimum_bytes <= budget) {
        // A 64-token FP16 scale plane occupies 128 B, aligned to 256 B.
        // Price the actual layouts rather than assuming a constant stride.
        auto upper = maximum;
        while (layout.kv_pages() < upper) {
            const auto mid = (layout.kv_pages() + upper + 1) / 2;
            auto candidate = m::plan_program(geometry, o, mid);
            if (candidate.device_bytes() <= budget) { layout = std::move(candidate); }
            else { upper = mid - 1; }
        }
    }
    const auto pages = layout.kv_pages();
    const auto payload = layout.state.main.payload_bytes();
    std::uint32_t frames = 0;
    std::uint64_t tables = 0, frame_bytes = 0;
    expert_offload::GrowthLimit limit{};
    const auto trial_frames = temporary_switches::integer("INFERNIX_TMP_MISTRAL5_DRAFT_FRAMES", 0, 0, 14336);
    const auto size_cache = [&] {
        if (!layout.generation || !shape.layers || layout.device_bytes() >= budget) { return; }
        // Size after the requested KV pool. One uniform-pitch pool with
        // full host mirrors, fixed until shutdown. No dependence on hits.
        const auto bytes = Cache::table_bytes(shape, layout.columns()) +
                           (streamed ? keys * sizeof(const std::uint8_t*) : 0);
        const auto sizing = expert_offload::size_expert_frames(vram, {
            .headroom = frame_headroom, .elastic = elastic, .graphs = graph_units,
            .fixed = required + layout.device_bytes() + bytes + (elastic ? graph_allowance : 0),
            .frame_bytes = stride, .max_frames = Cache::max_frames(shape)});
        const auto slack = expert_offload::pool_slack_frames(1, Cache::kChunkBytes, stride);
        const auto room = budget + frame_room - layout.device_bytes();
        if (sizing.frames > slack && room > bytes + Cache::kChunkBytes &&
            host.available_commit >= ram + bytes && host.available_physical >= ram + bytes + o.ram_free_bytes) {
            const auto chunks = (room - bytes) / Cache::kChunkBytes;
            frames = static_cast<std::uint32_t>(std::min<std::uint64_t>(
                sizing.frames - slack, chunks * Cache::kChunkBytes / stride));
            if (trial_frames) { frames = std::min(frames, static_cast<std::uint32_t>(trial_frames)); }
            tables = bytes;
            frame_bytes = (frames * stride + Cache::kChunkBytes - 1) / Cache::kChunkBytes * Cache::kChunkBytes;
            // The graphs are captured after the frames are mapped.
            limit = {sizing.headroom, sizing.reserve + (elastic ? graph_allowance : 0)};
        }
    };
    // Avoid permanently reserving scratch that a call can borrow from the
    // expert cache: the image encoder's and a wide prompt's. With a small
    // cache retain the fixed scratch already priced in the KV fit. This
    // also covers cacheless slices. An SSD tier keeps its prompt scratch:
    // every lent frame would be read from the artifact again.
    m::WorkspaceLoans chosen{};
    if (shape.layers) {
        const bool vision = geometry.vision && geometry.vision->offload;
        const bool prompt = layout.generation && !o.lossless && !streamed && layout.chunk > m::kResidentPromptColumns;
        for (const m::WorkspaceLoans loans : {m::WorkspaceLoans{vision, prompt}, m::WorkspaceLoans{false, prompt},
                                              m::WorkspaceLoans{vision, false}}) {
            if (!loans.vision && !loans.prompt) { continue; }
            auto alternate = m::plan_program(geometry, o, pages, loans);
            if (alternate.device_bytes() >= layout.device_bytes()) { continue; }
            std::swap(layout, alternate);
            size_cache();
            const std::vector<std::uint64_t> pitches(shape.layers, stride);
            const auto loaned = std::max(loans.vision ? layout.vision_required : std::size_t{0}, layout.prompt_required);
            if (frames && expert_offload::lend_capacity(pitches, 512, frames).lends(loaned)) {
                chosen = loans;
                minimum_bytes = m::plan_program(geometry, o, minimum, loans).bytes;
                break;
            }
            layout = std::move(alternate);
            frames = 0;
            tables = frame_bytes = 0;
        }
    }
    if (!frames) { size_cache(); }
    // Several lanes' KV beyond one context starts out as expert frames and
    // grows back out of them, and a lone lane's beyond 16K tokens.
    // The capacity stays what the fixed plan fitted.
    if (elastic && frames && (pages > minimum || o.max_concurrency == 1)) {
        auto grown = m::plan_program(geometry, o, pages, chosen, true);
        // Every plane rounds to whole 2 MiB chunks, so a small pool has
        // nothing to lend.
        if (grown.device_bytes() + (64ULL << 20) <= layout.device_bytes()) {
            layout = std::move(grown);
            size_cache();
        }
    }
    if (o.expert_tail_skip && !frames && !streamed && reason.empty()) {
        reason = "Mistral 5 --expert-tail-skip needs a decode miss planner";
    }
    if (!frames && !o.route_trace_path.empty() && reason.empty()) {
        reason = "Mistral 5 route tracing needs expert frames";
    }
    std::optional<m::ExpertTierPlan> tier;
    std::uint64_t tier_pins = 0, tier_pageable = 0;
    if (streamed && reason.empty()) {
        // A frameless scorer still needs per-layer addresses and
        // a round boundary for the fetch ring at every chunk.
        if (!frames) { tables = Cache::table_bytes(shape, layout.columns()) + keys * sizeof(const std::uint8_t*); }
        if (layout.device_bytes() + tables > budget) { reason = "Mistral 5 SSD expert tables exceed available VRAM"; }
        if (reason.empty()) { reason = expert_ram_refusal(o, ledger); }
        if (reason.empty()) {
            const auto memory = plan_expert_ram(o, demand, host, true);
            if (!automatic_host && !exclusive) { warn_host_context_displaces_experts(o, host, demand); }
            auto room = memory.expert_ram_bytes;
            if (exclusive && frames) {
                // Leave a quarter of the frames' worth of RAM as
                // shadows for loans and unseeded frames. Always
                // allow the initial fill to seed the planned VRAM.
                const auto slots = std::max<std::uint64_t>(frames, keys - frames + (frames + 3) / 4);
                const auto lists = m::tier_list_slots();
                room = std::min<std::uint64_t>(room, (slots + lists) * stride);
            }
            try {
                tier = m::plan_expert_tier(*geometry.expert_store, room, memory.expert_unpinned_bytes,
                                           memory.later_pinned_bytes, exclusive);
                tier_pins = tier->options.slots * stride;
                tier_pageable = tier->options.unpinned * stride;
            } catch (const std::invalid_argument& e) { reason = e.what(); }
        }
    }
    if (!planned && (streamed || (cache.enabled && automatic_host))) { reserve_expert_working_set(o, demand); }
    std::uint64_t context_bytes = 0;
    if (cache.enabled && reason.empty()) {
        const auto host_layout = runtime::paged_prefix::plan_prefix_host_layout(
            layout.state.page_bundle().spec.geometry, layout.prefix_image_bytes(), *cache.host_capacity_bytes);
        context_bytes = std::uint64_t(host_layout.slabs) * host_layout.slab_bytes;
        if (host_layout.slabs < host_layout.image_slabs + 2) {
            reason = "Mistral 5 host context is too small for one prefix image and two page records";
        } else if (cache.ssd_capacity_bytes &&
                   cache.ssd_capacity_bytes / host_layout.slab_bytes < host_layout.image_slabs + 2) {
            reason = "Mistral 5 SSD context is too small for one prefix image and two page records";
        } else if (host.available_commit < ram + tables + context_bytes ||
                   host.available_physical < ram + tables + context_bytes + o.ram_free_bytes) {
            reason = "Mistral 5 weights and host context exceed available RAM";
        }
        cache.host_capacity_bytes = context_bytes;
    }
    if (planned) {
        planned->architecture = arch;
        planned->weights_converted_at_load = conversion;
        plan_readings(*planned, device.props.name, vram, host, o);
        auto& v = planned->vram;
        v.weights_bytes = weights;
        if (adapters) { v.adapter_bytes = adapters; }
        v.kv_bytes = payload;
        v.kv_tokens = pages * 64;
        v.page_group_tokens = 64;
        v.bytes_per_page_group = payload / pages;
        v.workspace_bytes = layout.bytes - layout.state.bytes;
        v.minimum_reservation_bytes = minimum_bytes + graph_allowance;
        v.graph_allowance_bytes = graph_allowance;
        v.planned_bytes = required + layout.device_bytes() + graph_allowance + tables + frame_bytes;
        if (layout.generation) {
            v.expert_frames = frames;
            v.expert_cache_bytes = frame_bytes;
        }
        v.headroom_bytes = frames ? frame_headroom : headroom;
        const auto occupied = layout.device_bytes() + tables + frame_bytes;
        const auto total = budget + (frames ? frame_room : 0);
        v.left_bytes = total > occupied ? total - occupied : 0;
        planned->ram.pinned_bytes = pinned + tables + context_bytes + channel + tier_pins;
        if (cache.enabled) { planned->ram.host_context_bytes = context_bytes; }
        planned->ram.experts_bytes = streamed ? tier_pins + tier_pageable : pinned - geometry.pinned_weights();
        planned->ram.tier = streamed ? EnginePlanExpertTier::Ssd : EnginePlanExpertTier::Full;
        planned->ram.expert_ram_layout = exclusive ? ExpertRamLayout::Exclusive : ExpertRamLayout::Full;
        plan_ram_totals(*planned, ram + tables + context_bytes + tier_pins + tier_pageable);
        if (!reason.empty()) { plan_refuse(*planned, reason); }
        if (layout.device_bytes() > budget) { plan_refuse(*planned, "Mistral 5 execution exceeds available VRAM"); }
        if (o.purpose == EnginePurpose::Generation) {
            // The largest --max-context whose pool of one request fits, by the check above (kMaxContextAutoOffloaded sends here).
            planned->max_context = largest_fitting_context(1048576U, o.max_context, [&](std::uint32_t context) {
                EngineOptions trial = o;
                trial.max_context   = context;
                trial.prefill_chunk = std::min(o.prefill_chunk, context);
                return m::plan_program(geometry, trial, (context + 63) / 64, chosen).device_bytes() <= budget;
            }, 2);
        }
        try {
            (void)read_chat_template(o);
        } catch (const std::exception& unreadable) { plan_refuse(*planned, unreadable.what()); }
        planning.complete();
        return {};
    }
    if (!reason.empty()) { throw std::runtime_error(reason); }
    if (layout.device_bytes() > budget) { throw std::runtime_error("Mistral 5 execution exceeds available VRAM"); }
    const SequenceCapacityCurve curve{64, pages, pages, layout.device_bytes() + graph_allowance, payload / pages};
    auto resolution = resolve_kv_capacity(o.kv_capacity, curve, fixed_room + (frames ? frame_room : 0), 0);
    resolution.maximum_main_page_groups = maximum;
    resolution.minimum_runtime_reservation_bytes = minimum_bytes + graph_allowance;
    resolution.automatic_headroom_bytes = frames ? frame_headroom : headroom;
    planning.complete();
    ConstructedMistral5 out;
    auto& summary = out.load;
    summary.model_name = o.artifact_path.stem().string();
    summary.architecture = arch;
    summary.weight_formats = {"bf16", "fp32", "mxfp4_e2m1_g32_e8m0"};
    if (conversion.mxfp8_parameters) { summary.weight_formats.push_back("fp8_e4m3fn_g32_e8m0"); }
    if (conversion.q8_head_parameters || conversion.q8_projection_parameters) {
        summary.weight_formats.push_back("q8_g32_fp16");
    }
    if (plan.draft) {
        const auto* head = plan.proposal();
        const auto matrices = artifact::format_name(reader.geometry(plan.draft->up_or_bank).format);
        for (const auto& item : plan.direct.device_objects) {
            const auto format = artifact::format_name(reader.geometry(item.object).format);
            if (std::find(summary.weight_formats.begin(), summary.weight_formats.end(), format) ==
                summary.weight_formats.end()) { summary.weight_formats.emplace_back(format); }
        }
        publish_diagnostic(o.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5 MTP, %s%u drafts, %s head (%u rows), %.*s experts, %.3f GiB device weights",
                           o.speculative.draft_tokens_auto ? "up to " : "",
                           o.speculative.draft_tokens,
                           !head ? "full" : head->screen ? "screened indexed Q4" : "indexed Q4",
                           head ? static_cast<unsigned>(head->rows) : plan.config.vocab_size,
                           static_cast<int>(matrices.size()), matrices.data(),
                           plan.draft_weight_bytes / 1073741824.0);
    }
    const bool bf16_experts = o.mistral5_reference_experts == Mistral5ReferenceExperts::Bf16;
    summary.prefill_signature = o.reference
        ? (bf16_experts ? "mistral5-reference-bf16" : "mistral5-reference-mxfp8")
        : o.lossless ? "mistral5-lossless" : o.a8_activations ? "mistral5-mxfp8"
        : o.expert_a4_activations ? "mistral5-mxfp4-prompt" : "mistral5-a16";
    summary.prefill_chunk = o.prefill_chunk;
    summary.draft_head_screen = plan.proposal() && plan.proposal()->screen.has_value();
    if (o.kv_cache == KvCacheStorage::Fp8Blocked) { summary.prefill_signature += "-fp8-blocked"; }
    if (plan.bf16_logits) { summary.prefill_signature += "-bf16-logits"; }
    summary.fast_paths_disabled = !o.fast_paths;
    summary.dynamic_ablation = o.dynamic_ablation;
    if (const auto& cut = plan.ablate) {
        if (o.dynamic_ablation) { report_ablation_gate(o, *cut->sidecar.gate); }
        summary.ablate_sidecar = cut->path.string() + ": " + cut->describe();
        report_ablate_sidecar(o, &*cut, reader.artifact_id());
    }
    const auto label_of = [](const m::LoraBinding& lora) {
        std::ostringstream label;
        const auto& a = lora.adapter;
        if (!a) { return label.str(); }
        const auto& modules = a->modules();
        label << a->weights_path().parent_path().string() << ": ";
        if (!modules.empty()) {
            const auto [lo, hi] = std::minmax_element(modules.begin(), modules.end(),
                [](const auto& x, const auto& y) { return x.rank < y.rank; });
            const auto [small, large] = std::minmax_element(modules.begin(), modules.end(),
                [](const auto& x, const auto& y) { return x.scale < y.scale; });
            label << modules.size() << " projections, rank " << lo->rank;
            if (lo->rank != hi->rank) { label << ".." << hi->rank; }
            label << ", scale " << small->scale;
            if (small->scale != large->scale) { label << ".." << large->scale; }
        }
        if (lora.experts) { label << (modules.empty() ? "" : "; ") << lora.experts->describe(); }
        if (lora.tokens) { label << (modules.empty() && !lora.experts ? "" : "; ") << lora.tokens->describe(); }
        label << ", " << a->dtype() << " factors, base " << (a->base_model().empty() ? "unnamed" : a->base_model());
        return label.str();
    };
    if (plan.lora.adapter) {
        const std::string always = label_of(plan.always_lora), lora = label_of(plan.lora);
        name_adapters(o, always, lora, summary);
        report_adapters(o, always, lora, plan.lora_bytes());
    }
    // The prompt paths and 8-bit activations go by a call's width, and bf16-prompt-mma and q8-dual-int8 by where it starts, modulo
    // 16 tokens: a cached beginning or a smaller loan moves both (IC-D231).
    const bool by_call = o.a8_activations || candidate(o, FastPath::Mxfp4Bf16Prompt) || candidate(o, FastPath::Bf16PromptMma) ||
                         candidate(o, FastPath::Q8DualInt8);
    summary.request_invariant = !by_call && !o.expert_a4_activations && o.expert_tail_skip == 0;
    // What the form by bits takes beyond the head's rows.
    summary.certified_head_bytes = plan.split_head_bytes ? plan.split_head_bytes - plan.head_source.matrices.front().geometry.bytes : 0;
    if (!o.lossless) {
        summary.fast_paths_applicable.emplace_back("bf16-prompt-mma");
        summary.fast_paths_applicable.emplace_back("mxfp4-bf16-prompt");
    }
    if (candidate(o, FastPath::Mxfp4Bf16Prompt)) {
        summary.fast_paths_applicable.emplace_back("mxfp4-bf16-short-prompt");
    }
    if (candidate(o, FastPath::Mxfp4Bf16ShortPrompt)) {
        summary.fast_paths.emplace_back("mxfp4-bf16-short-prompt");
        summary.prefill_signature += "-mxfp4-bf16-short-prompt";
    }
    if (candidate(o, FastPath::Mxfp4Bf16Prompt)) {
        summary.fast_paths.emplace_back("mxfp4-bf16-prompt");
        summary.prefill_signature += "-mxfp4-bf16-prompt";
        publish_diagnostic(o.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5 BF16 tensor-core prompt experts");
    }
    if (candidate(o, FastPath::Bf16PromptMma)) {
        summary.fast_paths.emplace_back("bf16-prompt-mma");
        summary.prefill_signature += "-bf16-prompt-mma";
        publish_diagnostic(o.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5 BF16 tensor-core prompt projections (GDP and latent experts)");
    }
    if (!o.lossless && prompt_path_applies(o, FastPath::Q8DualInt8) && !o.a8_activations) {
        summary.fast_paths_applicable.emplace_back("q8-dual-int8");
    }
    if (candidate(o, FastPath::Q8DualInt8)) {
        summary.fast_paths.emplace_back("q8-dual-int8");
        summary.prefill_signature += "-q8-dual-int8";
        publish_diagnostic(o.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5 Q8 prompt projections on two int8 limbs");
    }
    if (plan.draft && !o.speculative.draft_min_p) {
        summary.fast_paths_applicable.emplace_back("sampled-mtp-drafts");
    }
    if (o.context_cache.enabled && !o.lossless) { summary.fast_paths_applicable.emplace_back("free-cache-resume"); }
    if (o.max_concurrency > 1 && o.prefill_groups && !o.lossless && !o.dynamic_ablation && !o.expert_a4_activations && !o.a8_activations &&
        o.purpose == EnginePurpose::Generation) {
        summary.fast_paths_applicable.emplace_back("prefill-groups");
        if (candidate(o, FastPath::PrefillGroups)) { summary.fast_paths.emplace_back("prefill-groups"); }
    }
    if (candidate(o, FastPath::FreeCacheResume)) {
        // A turn resumed from decoded state differs from its own prompt.
        summary.request_invariant = false;
        summary.fast_paths.emplace_back("free-cache-resume");
        summary.prefill_signature += "-free-cache-resume";
        publish_diagnostic(o.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5 free-cache-resume: replies and pauses resume from their decoded state");
    }
    if (candidate(o, FastPath::SampledMtpDrafts)) {
        summary.request_invariant = false;
        summary.fast_paths.emplace_back("sampled-mtp-drafts");
        summary.prefill_signature += "-sampled-mtp";
        publish_diagnostic(o.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5 sampled-mtp-drafts candidate with four-rank rejection sampling");
    }
    if (o.expert_tail_skip) {
        // Prefix images can include state produced by decoding a
        // previous answer, including the effects of skipped jobs.
        summary.prefill_signature += "-tail-" + std::to_string(o.expert_tail_skip);
        publish_diagnostic(o.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5 approximate decode skips cold experts used only at ranks %u..9 "
                           "in jobs of at most eight entries. Results depend on cache contents.",
                           o.expert_tail_skip);
    }
    // Part of the saved prefix identity, so it names the actual forms.
    const bool mxfp8 = conversion.mxfp8_parameters != 0;
    const char* set = o.dense_weights == DenseWeights::Dense8
                          ? (mxfp8 ? "dense8 (MXFP8 + Q8)" : "dense8 (Q8)")
                    : o.dense_weights == DenseWeights::Mixed8
                          ? (mxfp8 ? "mixed8 (MXFP8 + BF16)" : "mixed8 (Q8 + BF16)") : "exact (BF16)";
    publish_diagnostic(o.diagnostic_observer, DiagnosticLevel::Info,
                       "Mistral 5 weights %s, %zu converted matrices, %.2f GiB resident on GPU, "
                       "%.2f GiB pinned, %s, %s logits",
                       set, plan.converted.matrices.size(), weights / 1073741824.0, pinned / 1073741824.0,
                       o.reference ? (o.kv_cache == KvCacheStorage::Fp8Blocked
                                         ? (bf16_experts ? "reference, BF16 expert inputs and FP8-blocked KV"
                                                         : "reference, MXFP8 expert inputs and FP8-blocked KV")
                                         : (bf16_experts ? "reference, BF16 expert inputs and KV"
                                                         : "reference, MXFP8 expert inputs and BF16 KV"))
                                   : o.lossless ? "lossless, BF16 K and V"
                                   : o.a8_activations ? "MXFP8 activations"
                                   : o.expert_a4_activations ? "MXFP4 prompt experts, A16 decode" : "A16",
                       plan.bf16_logits ? "BF16" : "FP32");
    std::uint64_t upload = 0;
    for (const auto& item : plan.converted.matrices) {
        upload += reader.geometry(item.object).bytes + (item.scales.empty() ? 0 : item.geometry.elements / 16);
    }
    std::unique_ptr<m::TextTrunk> model;
    if (shelf_key) {
        shelf_key->load.stream_experts = streamed;
        shelf_key->load.tall_experts   = plan.tall_experts;
        model = shelf->take_mistral5(lease, *shelf_key);
    }
    const bool reused = model != nullptr;
    const ShelfGiveBack<m::TextTrunk> give_back{shelf, shelf_key, model};
    StartupPhaseScope frontend_phase(o.startup_observer, StartupPhase::FrontendInitialize);
    auto chat_template = read_chat_template(o);
    std::uint64_t tokenizer_bytes = 0;
    auto tokenizer = reused ? model->tokenizer : nullptr;
    if (!tokenizer) {
        const auto json = resources.host_object(token);
        tokenizer_bytes = json.size();
        tokenizer = m::load_tokenizer({reinterpret_cast<const char*>(json.data()), json.size()});
    }
    if (tokenizer->vocab_size() != geometry.config.vocab_size) {
        throw artifact::ArtifactError("Mistral 5 Tekken and vocabulary sizes differ");
    }
    m::Frontend frontend({tokenizer}, {.max_context = o.max_context,
                                      .thinking_budget_message = o.thinking_budget_message,
                                      .chat_template = std::move(chat_template),
                                      .grammar_cache_bytes = o.grammar_cache_bytes,
                                      .vision = plan.vision ? std::optional(plan.vision->config) : std::nullopt,
                                      .vision_max_cells = o.vision_max_merged_tokens,
                                      .media_cache_bytes = o.media_cache_bytes,
                                      .media_live_bytes = o.media_live_bytes,
                                      .media_preprocess_threads = o.media_preprocess_threads,
                                      .listings = o.speculative.ngram_draft_tokens != 0});
    frontend_phase.complete();
    auto& metadata = out.metadata;
    metadata = base_metadata(summary.model_name, tokenizer->vocab_size(), geometry.config.hidden,
                             geometry.config.max_position_embeddings);
    metadata.weights_id = "mxfp4_e2m1_g32_e8m0";
    for (const auto& [name, binding] : reader.directory().bindings) {
        if (name.starts_with("text/")) { metadata.parameters += binding.elements; }
    }
    // Encoded weight payloads exclude arena padding and the derived activation LUT.
    for (const auto& item : plan.direct.device_objects) { metadata.weight_bytes += item.bytes; }
    for (const auto& item : plan.direct.pinned_objects) { metadata.weight_bytes += item.bytes; }
    for (const auto object : plan.direct.streamed_objects) { metadata.weight_bytes += reader.geometry(object).bytes; }
    for (const auto& item : plan.converted.matrices) { metadata.weight_bytes += item.prefix_bytes + item.geometry.bytes; }
    metadata.weight_bytes += plan.constants.size() * (4 * 16896 * 2 + 48 * 4 + 1536 * 2);
    StartupPhaseScope materialize(o.startup_observer, StartupPhase::WeightsMaterialize);
    if (reused) {
        report_weights_reused(o, "Mistral 5: ", model->device_weight_bytes());
    } else {
        model = std::make_unique<m::TextTrunk>(m::load_trunk(reader, std::move(plan), &device));
        model->tokenizer = tokenizer;
        conversion.seconds = model->conversion_seconds;
    }
    summary.weights_converted_at_load = conversion;
    if (!reused && !model->expert_refs.empty()) {
        publish_diagnostic(o.diagnostic_observer, DiagnosticLevel::Debug,
                           "Mistral 5 experts' output matrices ordered by hidden unit in %.2f s", model->raise_seconds);
    }
    if (!reused && conversion.matrices) {
        publish_diagnostic(o.diagnostic_observer, DiagnosticLevel::Info,
                           "Converted BF16 weights at load in %.3f s, %llu parameters to MXFP8 with "
                           "checkpoint scales, %llu projection and %llu head parameters to Q8 "
                           "with one FP16 scale per 32. Payload %.3f to %.3f GiB. "
                           "Use --weights exact for the stored weights or --weights mixed8 to keep the recurrent layers and head in 16 bits.",
                           model->conversion_seconds, static_cast<unsigned long long>(conversion.mxfp8_parameters),
                           static_cast<unsigned long long>(conversion.q8_projection_parameters),
                           static_cast<unsigned long long>(conversion.q8_head_parameters),
                           conversion.bf16_bytes / 1073741824.0, conversion.encoded_bytes / 1073741824.0);
    }
    resolution.available_after_weights_bytes = free_device_bytes(readings->query());
    materialize.complete();
    fill_load_stats(summary, model->backing.stats(), reused, start);
    if (!reused) {
        summary.artifact_bytes_read += upload + tokenizer_bytes;
        summary.host_to_device_bytes += upload + model->constants.bytes;
        summary.peak_staging_bytes = std::max<std::uint64_t>(summary.peak_staging_bytes, 2 * plan.converted.slot_bytes);
    }
    summary.device_object_count += plan.converted.matrices.size();
    if (o.purpose == EnginePurpose::Generation) { report_unused_kept_ssd_files(o); }
    StartupPhaseScope init(o.startup_observer, StartupPhase::ProgramInitialize);
    out.instance.reset(new Mistral5Instance{std::move(model), std::move(frontend), resolution, nullptr,
                                          shelf, std::move(shelf_key)});
    out.instance->program = std::make_unique<m::Program>(*out.instance->model, std::move(layout), device);
    if (frames || streamed) {
        auto& program = *out.instance->program;
        program.start_cache(frames, *readings, limit);
        const auto total = program.expert_cache_totals().value_or(ExpertCacheTotals{});
        if (o.expert_tail_skip && !total.frames && !streamed) {
            throw std::runtime_error("Mistral 5 --expert-tail-skip lost the planned decode miss planner");
        }
        publish_diagnostic(o.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5 MXFP4 cache %u of %u planned frames, %llu bytes per record",
                           total.frames, frames, static_cast<unsigned long long>(stride));
        const auto memory = program.memory_usage();
        const auto extra = memory.device.experts + memory.host.staging + (streamed ? keys * sizeof(const std::uint8_t*) : 0);
        auto& resolved = out.instance->kv_capacity_resolution;
        // The service sequence is device staging, precharged as a
        // separate allocation in required. Its mapped host buffers
        // never count towards the VRAM reservation.
        resolved.runtime_reservation_bytes += extra + (assist ? sizeof(std::uint32_t) : 0) +
                                             (streamed ? sizeof(std::uint32_t) : 0);
        resolved.planned_slack_bytes -= extra;
    }
    std::string artifact_identity;
    for (const auto word : reader.artifact_id()) {
        artifact_identity += std::to_string(std::to_integer<unsigned>(word)) + ".";
    }
    if (cache.enabled) {
        out.instance->program->start_prefix(cache);
        out.instance->program->set_coalesce_wait(prefix_coalesce_wait_seconds(o));
        if (!cache.hybrid.persistent_file.empty()) {
            // Weight selection and the effective arithmetic matter even
            // when two starts read the same checkpoint payloads.
            auto signature = std::string("mistral5-image-1;gdp=3x128x64;index=e4m3-f32;weights=") + set +
                             ";q8=g32-split4;mx=e8m0-sm120;route=" + summary.prefill_signature +
                             ";mtp=successor-v1;artifact=" + artifact_identity;
            if (o.enable_vision) { signature += ";pixtral=bf16-v1"; }
            const auto restored = out.instance->program->attach_prefix_file(
                cache.hybrid.persistent_file, hybrid_cache_fingerprint(o, signature, device.props, ablation), o.startup_observer);
            summary.prefix_cache = restore_summary(restored);
        }
        publish_diagnostic(o.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5 prefix cache, %.2f GiB host storage, exact lane state",
                           context_bytes / 1073741824.0);
    }
    if (streamed || (frames && (assist || !o.expert_state_off || !o.route_trace_path.empty()))) {
        // The sidecar contains only popularity and rank, never payloads.
        // The actual MXFP4 records always come from this artifact's banks.
        out.instance->program->start_expert_history(o, "mistral5-mxfp4-g32-v1;" + artifact_identity,
                                                   tier ? &*tier : nullptr, &summary);
    }
    if (graphs) {
        auto& program = *out.instance->program;
        program.start_graphs(*readings, graph_allowance);
        auto& resolved = out.instance->kv_capacity_resolution;
        const auto measured = program.memory_summary().cuda_graph_measured_bytes;
        if (measured > graph_allowance) {
            const auto extra = measured - graph_allowance;
            if (extra > resolved.planned_slack_bytes) {
                throw GraphMemoryExhausted("Mistral 5 CUDA graphs exceeded startup VRAM including spare capacity");
            }
            resolved.runtime_reservation_bytes += extra;
            resolved.planned_slack_bytes -= extra;
        }
        publish_diagnostic(o.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5 captured %u decode graphs including active draft steps, %.2f MiB measured, %.2f MiB allowance",
                           graphs, measured / 1048576.0, graph_allowance / 1048576.0);
    }
    out.instance->program->start_prefix_pressure(o, automatic_host);
    out.instance->kv_capacity_resolution.available_after_startup_bytes = free_device_bytes(readings->query());
    if (elastic && frames) { out.instance->program->start_elastic(std::move(readings), o.vram_headroom_bytes); }
    init.complete();
    return out;
}

} // namespace infernix::runtime
