#include "runtime/engine/qwen4_instance.h"

#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "core/host_memory.h"
#include "core/paged_kv_cache.h"
#include "core/startup.h"
#include "core/temporary_switches.h"

#include "core/vmm_arena.h"
#include "core/vram_budget.h"
#include "models/load_options.h"
#include "models/qwen3_5/execution/vision_tower.h"
#include "models/qwen3_5/execution/vision_weight_stream.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen4/config.h"
#include "models/qwen4/load.h"
#include "models/ablate/binding.h"
#include "runtime/expert_offload/expert_residency.h"
#include "runtime/expert_offload/host_slot_pool.h"
#include "runtime/expert_offload/memory_plan.h"
#include "models/qwen4/program/fast_paths.h"
#include "models/qwen4/program/ngram_volume.h"
#include "models/qwen4/program/vision_window.h"
#include "runtime/expert_offload/route_trace.h"
#include "runtime/expert_offload/vram_monitor.h"
#include "models/registry.h"
#include "runtime/engine/engine_plan.h"
#include "runtime/engine/expert_memory.h"
#include "runtime/engine/instance_common.h"
#include "infernix/ops/kernel_images.h"
#include "runtime/engine/model_instance.h"
#include "runtime/prefix_cache/persist_file.h"
#include "runtime/prefix_cache/ssd_write_budget.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace infernix::runtime {
namespace {

unsigned long long mib(std::uint64_t bytes) { return static_cast<unsigned long long>(bytes >> 20); }

// The device's readings with a Model the EngineHost kept counted as free (ModelShelf::lease_offloaded): its device
// memory, and its page-locked host memory in the shared system memory use, until clear(). The plan a start makes with
// it is the plan of a start without the kept Model.
class CreditedVramSource final : public VramBudgetSource {
public:
    CreditedVramSource(std::unique_ptr<VramBudgetSource> source, const KeptMemory& kept)
        : source_(std::move(source)), kept_(kept) {}
    VramSnapshot query() override {
        return kept_.credit(source_->query());
    }
    void* change_event() override { return source_->change_event(); }
    void clear() noexcept { kept_ = {}; }

private:
    std::unique_ptr<VramBudgetSource> source_;
    KeptMemory kept_;
};

// The fixed device allocations, largest first in the order a user can act on them.
std::string device_contributors(std::uint64_t dense, const models::qwen4::ProgramDevicePlan& plan) {
    char kv[64];
    if (plan.kv_max > plan.kv && plan.expert_frame_bytes == 0) { // resident experts: a topped-up pool
        std::snprintf(kv, sizeof(kv), "%llu (up to %llu from the graph reserve)", mib(plan.kv), mib(plan.kv_max));
    } else if (plan.kv_max > plan.kv) {
        std::snprintf(kv, sizeof(kv), "%llu (grows to %llu from the expert cache)", mib(plan.kv), mib(plan.kv_max));
    } else {
        std::snprintf(kv, sizeof(kv), "%llu", mib(plan.kv));
    }
    char text[384];
    std::snprintf(text, sizeof(text),
                  "dense weights %llu MiB, KV %s, workspace %llu, expert staging %llu, state and io %llu, expert "
                  "tables %llu",
                  mib(dense), kv, mib(plan.workspace), mib(plan.staging), mib(plan.state + plan.io),
                  mib(plan.residency));
    std::string out = text;
    if (plan.vision_window != 0) { out += ", vision encode window " + std::to_string(mib(plan.vision_window)); }
    return out;
}

void report(const EngineOptions& options, DiagnosticLevel level, const std::string& text) {
    report_engine(options, level, text);
}

// The model a Qwen4 artifact holds, as its refusals and memory checks name it: Qwen4-35B-A3B (Qwen4MoeForCausalLM)
// or Qwen3.8-Flash-Next (Qwen4ExpForCausalLM), from an artifact is_qwen4 accepted.
std::string model_label(const artifact::Reader& reader) {
    const auto& names = reader.directory().component("text").config.at("architectures");
    return names[0] == "Qwen4MoeForCausalLM" ? "Qwen4-35B-A3B" : "Qwen3.8-Flash-Next";
}

// The fast paths and --a8-activations' routes are chosen from the stored formats the load plan records
// (TextConfig::dense_format, expert_format, ggml_projections) before any weight is read; the bound
// Parameters must agree, or a route chosen for one format would run on another.
void check_selection_formats(const models::qwen4::execution::Parameters& parameters,
                             const models::qwen4::Config& config) {
    std::optional<QType> dense;
    std::uint32_t ggml = 0;
    // A loop adapter's visits repeat the core's stored layers (Parameters::layers holds one block a visit): the load
    // plan counted each stored layer once, so count each layer's pass-0 visit only.
    const auto& loop = config.text.loop;
    for (std::size_t visit = 0; visit < parameters.layers.size(); ++visit) {
        if (loop && loop->looping() && loop->visits.at(visit).pass != 0) { continue; }
        const auto& block = parameters.layers[visit];
        if (const auto* gdn = std::get_if<models::qwen4::execution::GdnParameters>(&block.mixer)) {
            if (!dense) { dense = gdn->projection.weight.qtype; }
            ggml += std::uint32_t{gdn->projection.is_ggml()} + gdn->output.is_ggml();
        } else {
            const auto& attention = std::get<models::qwen4::execution::AttentionParameters>(block.mixer);
            ggml += std::uint32_t{attention.projection.is_ggml()} + attention.output.is_ggml();
        }
        ggml += std::uint32_t{block.moe.shared_gate_up.is_ggml()} + block.moe.shared_down.is_ggml();
    }
    const bool same = (!dense || models::qwen4::dense_kernels(*dense) ==
                                     models::qwen4::dense_kernels(config.text.dense_format)) &&
                      ggml == config.text.ggml_projections &&
                      (parameters.layers.empty() || parameters.layers.front().moe.bank == nullptr ||
                       parameters.layers.front().moe.bank->planes.gate_up_format == config.text.expert_format);
    if (!same) {
        throw std::logic_error("Qwen4: the stored formats the fast paths were chosen from differ from the bound "
                               "parameters'");
    }
}

// The frontend a start makes (Qwen4Instance), whose chat template Engine::plan compiles too.
// `loop_passes`: the depth a loop adapter runs (its own num_passes when --loop-passes is not given), 0 without one.
models::qwen3_5::FrontendOptions frontend_options(const EngineOptions& options, std::uint32_t loop_passes) {
    return {.chat_template_path       = options.chat_template_path,
            .architecture             = models::Architecture::Qwen4,
            .vision_enabled           = options.enable_vision,
            .max_context              = options.max_context,
            .media_cache_bytes        = options.media_cache_bytes,
            .media_live_bytes         = options.media_live_bytes,
            .media_preprocess_threads = options.media_preprocess_threads,
            .vision_max_merged_tokens = options.vision_max_merged_tokens,
            .ngram_sources_enabled    = options.speculative.ngram_draft_tokens != 0,
            .ngram_index_enabled      = false, // ProgramImpl::build_proposer indexes them
            .thinking_budget_message  = options.thinking_budget_message,
            .loop_max_passes          = loop_passes,
            .loop_fixed_depth         = !options.loop_adapter_path.empty()};
}

std::uint64_t resident_vision_window(const models::qwen4::LoadPlan& plan, std::uint32_t max_context,
                                     std::uint32_t vision_max_merged_tokens);

// What a start's allocations take of free VRAM before the expert frames (planned_offload_start_device_bytes): those it
// makes apart before its Program (`beside`: the weights', the 8-bit parent copies, the adapters'), the Program's block
// and its expert cache's route log, and an elastic KV pool's mapped pages. Engine::plan, the start's checks and
// --max-context auto take this, and the start compares it with its own reading.
std::uint64_t start_device_bytes(std::span<const std::uint64_t> beside, const models::qwen4::ProgramDevicePlan& program) {
    std::vector<std::uint64_t> allocations(beside.begin(), beside.end());
    allocations.push_back(program.block);
    allocations.push_back(program.residency_route);
    return planned_offload_start_device_bytes(allocations) + program.kv_mapped;
}

// Engine::plan: the device plan and the VRAM check a start makes before it reads the weights
// (check_expert_vram), into plan.vram, with the frames the Program sizes from that check less its
// pools' chunk slack, and the largest --max-context whose device plan still leaves the expert cache
// room (the check passes) with the other options as given. An explicit KV capacity equal to
// --max-context (infernix-serve's default without the prefix cache) follows the context, as does resident experts'
// automatic one (it takes what fits, at least one lane's context). `dense` and `adapter` are
// the bytes of the dense weights and of what the adapters put beside them (an --ablate sidecar's direction, a
// --loop-adapter's operands) for the report; `beside` lists those allocations as a start makes them
// (start_device_bytes). `elastic`: the expert cache's pool is elastic, so the reserve and headroom are an elastic
// pool's, as the start's check and the Program's frames take them. Resident experts have no expert cache: the plan
// reports none (null), as the start sizes none.
void plan_device_memory(EnginePlan& plan, const EngineOptions& options,
                        const models::qwen4::ProgramOptions& program_options, const models::qwen4::LoadPlan& load,
                        std::uint64_t dense, std::uint64_t adapter, std::span<const std::uint64_t> beside, bool elastic,
                        const VramSnapshot& before, const std::string& label) {
    const models::qwen4::Config& config = load.config();
    const std::uint32_t public_tokens       = load.public_token_count();
    const auto device_plan = models::qwen4::Program::plan_device(program_options, config, public_tokens);
    const ExpertVramCheck check =
        size_expert_vram(options, label, before, start_device_bytes(beside, device_plan),
                         device_plan.graph_bound, device_plan.expert_frame_bytes, device_plan.max_frames, elastic,
                         device_contributors(dense, device_plan));
    const std::uint32_t slack = expert_offload::pool_slack_frames(
        config.text.expert_pool_layers.size(), expert_offload::ExpertResidency::kChunkBytes, device_plan.expert_frame_bytes);
    EnginePlanVram& vram           = plan.vram;
    vram.weights_bytes             = dense;
    const auto pool_tokens = [](std::uint32_t pages) {
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(static_cast<std::uint64_t>(pages) * kPagedKVPageSize,
                                                                  std::numeric_limits<std::uint32_t>::max()));
    };
    // The KV at --max-context (an elastic pool starts at device_plan.kv and grows from the expert cache); a topped-up
    // pool's floor, and the most its top-up reaches.
    vram.kv_bytes  = program_options.kv_top_up ? device_plan.kv : std::max(device_plan.kv, device_plan.kv_max);
    if (!program_options.kv_top_up && vram.kv_bytes > device_plan.kv_mapped) { vram.kv_mapped_bytes = device_plan.kv_mapped; }
    vram.kv_tokens = pool_tokens(device_plan.kv_pages);
    if (program_options.kv_top_up && device_plan.kv_pages_max > device_plan.kv_pages) {
        vram.kv_tokens_max = pool_tokens(device_plan.kv_pages_max);
    }
    vram.minimum_reservation_bytes = device_plan.fixed_bytes();
    vram.workspace_bytes           = device_plan.workspace;
    vram.graph_allowance_bytes     = check.sizing.reserve; // the reserve for graph executables
    vram.headroom_bytes            = check.sizing.headroom;
    std::uint64_t expert_cache     = 0;
    if (!program_options.resident_experts) {
        // The frames its pools back of the sized less the slack (several pools back a multiple of the layers).
        vram.expert_frames      = expert_offload::backed_pool_frames(check.sizing.frames > slack ? check.sizing.frames - slack : 0U,
                                                                     config.text.expert_pool_layers, config.text.moe.experts);
        expert_cache            = static_cast<std::uint64_t>(*vram.expert_frames) * device_plan.expert_frame_bytes;
        vram.expert_cache_bytes = expert_cache;
    }
    if (adapter != 0) { vram.adapter_bytes = adapter; }
    vram.planned_bytes             = start_device_bytes(beside, device_plan) + expert_cache;
    const std::uint64_t used       = vram.planned_bytes + check.sizing.headroom + check.sizing.reserve;
    vram.left_bytes                = before.device_free > used ? before.device_free - used : 0;
    if (!check.refusal.empty()) {
        if (program_options.resident_experts) { throw ResidentExpertsRefused(check.refusal); } // as the start does
        plan_refuse(plan, check.refusal);
    }
    // --max-context auto: the start's own answer, which program_options already carries.
    if (options.max_context_auto) {
        plan.max_context = program_options.max_context;
        return;
    }
    // An automatic capacity with resident experts takes what the VRAM holds, which a context fits while one lane's
    // whole context does: the trial's pool is that context.
    const bool kv_follows = (program_options.resident_experts && options.kv_capacity.mode == KvCapacityMode::Automatic) ||
                            (program_options.kv_capacity_tokens != 0 &&
                             program_options.kv_capacity_tokens == program_options.max_context);
    const auto trial_plan = [&](std::uint32_t context) {
        models::qwen4::ProgramOptions trial = program_options;
        trial.max_context                       = context;
        if (kv_follows) { trial.kv_capacity_tokens = context; }
        // A resident Program's vision window grows with the context below 32,768 tokens, as the start sizes it.
        if (program_options.resident_experts) {
            trial.resident_vision_window_bytes = resident_vision_window(load, context, options.vision_max_merged_tokens);
        }
        return models::qwen4::Program::plan_device(trial, config, public_tokens);
    };
    const auto fits = [&](std::uint32_t context) {
        const auto trial = trial_plan(context);
        return size_expert_vram(options, label, before, start_device_bytes(beside, trial), trial.graph_bound,
                                trial.expert_frame_bytes, trial.max_frames, elastic, {})
            .refusal.empty();
    };
    const std::uint32_t upper = config.text.context_ceiling();
    plan.max_context          = largest_fitting_context(upper, program_options.max_context, fits);
    if (plan.max_context) {
        // A mapped pool's whole KV chunks: a few dozen pages past the bisection's edge may fit too.
        plan.max_context = settle_fitting_context(*plan.max_context, upper,
                                                  trial_plan(*plan.max_context).kv_settle_pages * kPagedKVPageSize,
                                                  kPagedKVPageSize, fits);
    }
}

// Why DFlash2 trees (--draft-tree-nodes) cannot run on this start, or nullptr. A tree round is chosen from measured
// round times, so the reproducible route, whose output may not depend on them, verifies chains; side rows write
// their KV into copy-on-write pages, which the packed BF16 storage's per-row flags do not follow.
const char* dflash2_tree_obstacle(const EngineOptions& options) {
    if (options.purpose != EnginePurpose::Generation) { return "causal scoring runs no speculation"; }
    if (options.speculative.backend != SpeculativeBackend::DFlash2 && options.speculative.backend != SpeculativeBackend::DSpine) {
        return "trees verify DFlash2's and DSpine2's drafts only (--spec dflash2, dspine); MTP's drafts and plain "
               "decoding verify chains";
    }
    if (options.lossless) { return "the lossless route verifies no trees"; }
    if (!options.fast_paths) {
        return "a tree round is chosen from measured round times, and the reproducible route verifies chains";
    }
    if (options.kv_cache == KvCacheStorage::Bf16Packed) {
        return "trees need a KV storage without packed rows (bf16, int8, fp8, nvfp4, k8v4 or k4v2)";
    }
    return nullptr;
}

void validate(const EngineOptions& options, const std::string& label) {
    if (options.purpose != EnginePurpose::Generation && options.purpose != EnginePurpose::CausalScoring) {
        throw std::invalid_argument(label + " serves generation and causal scoring");
    }
    validate_fixed_kv_pool(options);
    if (options.speculative.backend == SpeculativeBackend::DFlash || options.speculative.ngram_archive_bytes != 0) {
        throw std::invalid_argument("Qwen4 speculates with its MTP drafter, a DFlash2 drafter (--spec dflash2: "
                                    "the artifact's own, or --draft-model FILE), a DSpine2 drafter (--spec dspine "
                                    "--draft-model FILE) and n-gram copy proposals");
    }
    if (options.speculative.backend == SpeculativeBackend::DSpine &&
        (options.speculative.draft_tokens == 0 || options.speculative.draft_tokens > 7)) {
        throw std::invalid_argument(label + " DSpine2 drafts 1-7 tokens per round (--draft-tokens)");
    }
    if (options.speculative.backend == SpeculativeBackend::DSpine &&
        options.kv_cache == KvCacheStorage::Q4KeyVq2Value) {
        throw std::invalid_argument(label + " DSpine2 does not read the vector-quantized KV storage (--kv-dtype k4v2)");
    }
    // Verification widths up to 8 keep its dense routes column-invariant (design 11.3); its rounds
    // verify chains.
    if (options.speculative.backend == SpeculativeBackend::DFlash2 &&
        (options.speculative.draft_tokens == 0 || options.speculative.draft_tokens > 7)) {
        throw std::invalid_argument(label + " DFlash2 drafts 1-7 tokens per round (--draft-tokens)");
    }
    // DFlash2 trees (docs/maintainer/tree-verification.md, "Qwen4 DFlash2 trees"): a one-row DFlash2 round may
    // verify its drafter's tree as path rows (the n-gram trees' verification below, with the same storages); the
    // first --draft-tree-nodes entry sizes them and rounds of several rows verify chains. Where they cannot run a
    // table is refused here; --draft-tree-nodes auto verifies chains there instead (construct_qwen4).
    if (std::any_of(options.speculative.draft_tree_nodes.begin(), options.speculative.draft_tree_nodes.end(),
                    [](std::uint32_t n) { return n != 0; })) {
        const std::uint32_t nodes = options.speculative.draft_tree_nodes[0];
        if (nodes == 0) {
            throw std::invalid_argument(label + " verifies DFlash2 trees in one-row rounds only: the first "
                                        "--draft-tree-nodes entry sizes them");
        }
        if (const char* why = dflash2_tree_obstacle(options); why != nullptr) {
            throw std::invalid_argument(label + " --draft-tree-nodes: " + why);
        }
        const std::uint32_t drafts = options.speculative.draft_tokens;
        if (nodes < drafts + 2U || nodes > 32U) {
            throw std::invalid_argument(label + " --draft-tree-nodes must be draft tokens + 2 (" +
                                        std::to_string(drafts + 2U) + ") to 32");
        }
        if (options.speculative.draft_tree_paths < 2) {
            throw std::invalid_argument("--draft-tree-paths must be 2..8");
        }
    }
    if (options.speculative.draft_tree_auto && options.speculative.draft_tree_paths < 2) {
        throw std::invalid_argument("--draft-tree-paths must be 2..8");
    }
    // N-gram trees verify each root-to-leaf path as its own row over the lane's state: side rows write their KV
    // into copy-on-write pages, which the packed BF16 storage's per-row flags do not follow. K4V2 is refused as its
    // greedy answers with trees passed the real test's regret limit by one token (docs/maintainer/tree-verification.md).
    if (options.speculative.ngram_tree_nodes != 0) {
        if (options.speculative.ngram_draft_tokens == 0 && !options.speculative.ngram_draft_tokens_auto) {
            throw std::invalid_argument("--ngram-tree-nodes needs n-gram copies (--ngram-draft-tokens N)");
        }
        if (options.speculative.ngram_tree_nodes < 4 || options.speculative.ngram_tree_nodes > 32) {
            throw std::invalid_argument("--ngram-tree-nodes must be 0 or in [4,32]");
        }
        if (options.kv_cache == KvCacheStorage::Bf16Packed || options.kv_cache == KvCacheStorage::Q4KeyVq2Value) {
            throw std::invalid_argument(label + " n-gram trees take bf16, int8, fp8, nvfp4 or k8v4 KV");
        }
        if (options.lossless) { throw std::invalid_argument("the lossless route verifies no n-gram trees"); }
    }
    // The lossless route (TextConfig::lossless; docs/maintainer/lossless-route.md §2a, §3a): every
    // operation correctly rounded; causal scoring takes each window in one call (its prefill chunk),
    // generation runs text through bf16 KV (V stored as BF16) without speculation.
    if (options.lossless) {
        if (options.fast_paths || !options.fast_path_candidates.empty() ||
            (options.expert_a4_activations && !options.reference) || options.a8_activations) {
            throw std::invalid_argument("the lossless route runs no fast path: disable fast paths");
        }
        if (options.dense_weights == DenseWeights::Dense8) {
            throw std::invalid_argument("the lossless route computes the artifact's own weights: leave --weights dense8 out");
        }
        if (options.purpose == EnginePurpose::CausalScoring && options.prefill_chunk != 0 &&
            options.prefill_chunk < options.max_context) {
            throw std::invalid_argument("the lossless route scores each window in one call: --prefill-chunk must cover "
                                        "--max-context");
        }
        if (options.enable_vision || options.speculative.backend != SpeculativeBackend::None ||
            options.speculative.ngram_draft_tokens != 0 || options.speculative.ngram_draft_tokens_auto ||
            !options.speculative.draft_model.empty()) {
            throw std::invalid_argument("the lossless route takes text without speculation or the vision tower");
        }
        if (options.rope_yarn_factor != 1.0F) {
            throw std::invalid_argument("--lossless has no YaRN scaling: leave out --rope-yarn-factor");
        }
        if (options.purpose == EnginePurpose::Generation &&
            (options.kv_cache != KvCacheStorage::BFloat16 || options.expert_tail_skip != 0)) {
            throw std::invalid_argument("lossless generation takes bf16 KV and no --expert-tail-skip");
        }
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument(kMaxConcurrencyRange);
    }
    if (options.expert_tail_skip > 9) {
        throw std::invalid_argument("--expert-tail-skip takes a top-10 rank 1-9 (0: off)");
    }
    if (options.expert_tail_skip != 0 && options.purpose != EnginePurpose::Generation) {
        throw std::invalid_argument("--expert-tail-skip applies to generation (its decode rounds) only");
    }
}

} // namespace

bool artifact_is_qwen4(const artifact::Reader& reader) { return models::qwen4::is_qwen4(reader); }

std::vector<std::filesystem::path> dflash2_companions_beside(const std::filesystem::path& artifact_path,
                                                             const artifact::Directory& target) {
    return artifacts_beside(artifact_path, [&](const artifact::Directory& candidate) {
        return models::qwen4::dflash2_companion_fits(candidate, target);
    });
}

// The 8-bit copies of the attention parents (Parameters' parent_q8), for the route's Info line.
static std::string parent_q8_note(const models::qwen4::execution::Parameters& parameters, bool every_call) {
    if (parameters.parent_q8_copies == 0) { return {}; }
    return "; the " + std::to_string(parameters.parent_q8_copies) + " BF16 attention parents read through 8-bit copies (" +
           std::to_string((parameters.parent_q8_bytes + (1 << 20) - 1) >> 20) + " MiB) in " +
           (every_call ? "every call" : "prompt calls");
}

Qwen4Instance::Qwen4Instance(std::unique_ptr<models::qwen4::Model> source, const EngineOptions& options)
    // --a8-activations: a GGUF import's hyper-connection matrices repacked to Q8 at load (execution::Parameters'
    // hc_q8; the loader left them unpacked for it). --a8-activations / --expert-a4-activations: the attention
    // parents' Q8 copies on a Dense8 artifact (parent_q8).
    : model(std::move(source)),
      parameters(*model, models::load_options(options, models::Architecture::Qwen4).hc_q8_repack,
                 models::load_options(options, models::Architecture::Qwen4).parent_q8),
      frontend(models::qwen3_5::make_frontend(
          model->resources(), frontend_options(options, model->loop() != nullptr ? model->loop()->config.passes : 0))),
      capacity(options.max_context) {}

Qwen4Instance::~Qwen4Instance() {
    // The Program first (it reads the Model's weights until it ends), then the Model back to the host's shelf.
    program.reset();
    if (shelf && shelf_key && model) { shelf->keep(std::move(*shelf_key), std::move(model)); }
}

// Whether a start tries to keep a Qwen4 artifact's routed expert banks resident (LoadOptions::resident_experts): they fit the card with
// the MTP drafter's, beside the dense weights and kResidentExpertMarginBytes, and no offload option (CSF records, a stripe, an explicit RAM
// share, the tail skip) asks for the offloaded mode. The plan of the KV pool, workspace and graphs then decides (ResidentExpertsRefused);
// the margin only spares a card that could hold none of them that plan. It was 6 GiB, which kept a Qwen4-35B-A3B of 20.3 GiB off every
// card of 24 GB (IC-122).
namespace {
constexpr std::uint64_t kResidentExpertMarginBytes = 1ULL << 30;

bool resident_expert_banks(const EngineOptions& options, const models::qwen4::LoadPlan& plan,
                           const DeviceContext& device) {
    const std::uint64_t experts = plan.pinned_expert_bytes();
    if (experts == 0 || options.expert_csf || options.expert_tail_skip != 0 || !options.expert_stripe_path.empty() ||
        options.expert_ram_bytes) {
        return false;
    }
    return plan.device_bytes() + experts + plan.pinned_drafter_bytes() + kResidentExpertMarginBytes <= device.props.totalGlobalMem;
}

// A resident Program's Vision encode window at a context (design §15B): the handoff of a prompt's aggregate vision
// envelope, the pass of the largest item the frontend admits, and an offloaded tower's staging, from the vision linears
// as they will run; nothing without a tower. No item or prompt holds more visual tokens than the context.
std::uint64_t resident_vision_window(const models::qwen4::LoadPlan& plan, std::uint32_t max_context,
                                     std::uint32_t vision_max_merged_tokens) {
    const auto geometry = plan.vision_pass_geometry();
    if (!geometry) { return 0; }
    // The frontend's item cap (--vision-max-merged, 0 = the compiled limit) and aggregate envelope, each within the context.
    const std::uint64_t compiled    = models::qwen3_5::kMaximumVisionItemTokens;
    const std::uint64_t capped      = vision_max_merged_tokens == 0 ? compiled
                                                                    : std::min<std::uint64_t>(compiled, vision_max_merged_tokens);
    const std::uint64_t item_tokens = std::min<std::uint64_t>(capped, max_context);
    const std::uint64_t tokens  = std::min<std::uint64_t>(models::qwen3_5::kMaximumPromptVisionTokens, max_context);
    const std::uint64_t staging = models::qwen3_5::execution::vision_staging_align(plan.vision_staging_bytes());
    const std::uint32_t out     = plan.config().text.hidden_size;
    // What an admissible mix of items can need (candidates RX-86): every encoded item's residual and positions beside
    // the largest item's stage scratch, so a smaller --vision-max-merged reserves less (and leaves the KV the rest).
    // The single-item window stays the ceiling: at the compiled 16,384-token cap the bound is 148 MiB more on the 35B,
    // which every start (text alone included) would take from the KV for one mix, two 16,384-token items in a prompt,
    // that the window refuses cleanly instead (design §15B).
    const std::uint64_t bound =
        models::qwen4::resident_vision_window_bound(*plan.config().vision, *geometry, out, staging, item_tokens, tokens);
    const std::size_t largest[] = {static_cast<std::size_t>(std::min<std::uint64_t>(compiled, max_context) *
                                                            models::qwen3_5::kRawPatchesPerVisionToken)};
    const std::uint64_t single  = (2ULL * out * tokens + 255) / 256 * 256 + staging +
                                  models::qwen3_5::execution::plan_vision_pass(*plan.config().vision, *geometry, largest).bytes;
    return std::min(bound, single);
}
} // namespace

std::string offload_resident_options(EngineOptions& options) {
    if (!options.fast_paths && options.prefill_chunk == 0) {
        // The reproducible routes cut prompts on the chunk's grid, and a reply can depend on it (IC-D176): the grid of a start
        // that fits stays, for some prompt speed.
        options.prefill_chunk = kResidentPrefillChunk;
    }
    if (!options.max_context_auto) { return {}; }
    options.max_context_auto = false;
    options.max_context      = kOffloadedContext;
    if (options.kv_capacity.mode == KvCapacityMode::Explicit) {
        options.max_context = std::min(options.max_context, options.kv_capacity.explicit_tokens);
    }
    return ", with a context of " + std::to_string(options.max_context) + " tokens in place of --max-context auto";
}

ConstructedQwen4 construct_qwen4(const EngineOptions& requested, DeviceContext& device, EnginePlan* planned,
                                        std::shared_ptr<expert_offload::HostSlotPool> slot_pool,
                                        const std::shared_ptr<ModelShelf>& shelf, ResidentExperts experts) {
    EngineOptions options = requested; // --max-context auto resolves below (resident experts)
    const bool plan_only  = planned != nullptr;
    // An EngineHost's idle page-locked chunks are this start's to take: the plan counts them as free and pinnable.
    const std::uint64_t pooled = slot_pool && !plan_only ? slot_pool->idle_bytes() : 0;
    const auto start = std::chrono::steady_clock::now();
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    const artifact::Reader reader(options.artifact_path);
    if (!models::qwen4::is_qwen4(reader)) {
        throw std::invalid_argument("artifact is not Qwen4ExpForCausalLM or Qwen4MoeForCausalLM");
    }
    // The Qwen4 family places its embedding itself (pinned beside offloaded experts, packed on the device when it
    // fits): the switch would change nothing but the kept Model's key, starting cold for no effect (RX-1141). It is
    // refused here, before any kept Model is let go.
    if (options.embedding_host) {
        throw std::invalid_argument("--embedding-host is for the Qwen3.5 family and Inkling 2; the Qwen4 family "
                                    "(Qwen3.8-Flash-Next, Qwen4-35B-A3B) places its token embedding itself");
    }
    // Refusals and memory checks name the model the artifact holds; the options are checked before any weight is read.
    const std::string label = model_label(reader);
    validate(options, label);
    if (options.dense_weights != DenseWeights::Automatic) {
        if (label != "Qwen4-35B-A3B") {
            throw std::invalid_argument("--weights " + std::string(option_rule("--weights")->why));
        }
        if (options.dense_weights == DenseWeights::Mixed8) {
            throw std::invalid_argument("--weights mixed8 is Mistral 5's: " + label + " takes dense8 (its dense layers in 8 bits, a "
                                        "Dense8 version of the artifact) or exact (as stored)");
        }
    }
    inspect.complete();
    // The stored formats a plan binds (TextConfig::dense_format and the experts', which config.json does not say): the
    // fast paths' configuration reads them, so the LM head's fit below waits for a first plan.
    std::optional<models::qwen4::Config> stored_formats;
    const auto qwen4_load = [&](bool stream_experts, bool resident_experts = false) {
        auto load             = models::load_options(options, models::Architecture::Qwen4);
        load.stream_experts   = stream_experts;
        load.resident_experts = resident_experts;
        // --vision-offload auto keeps a resident model's tower in VRAM (no expert cache lends its window there, and the
        // encode reads no weights over PCIe); `on` streams it through the resident encode window (design §15B).
        if (resident_experts && options.vision_offload != VisionOffload::On) { load.vision_offload = false; }
        // The LM head's screen is bound only with a KV format where screened-lm-head can be selected: a bound screen
        // keeps the head from being packed (its exact rescore reads BF16 rows), so at BF16 KV, where the path is never
        // selected, FP4-Local's head packs instead (candidates IP-01). The registry is keyed by geometry too: at a
        // hidden width with no screened-lm-head entry (Qwen4-35B-A3B's 2048) the screen stays unbound unless asked for.
        if (load.lm_head_screen || load.screened_lm_head) {
            const models::qwen4::Config config =
                stored_formats ? *stored_formats : models::qwen4::parse_config(reader.directory(), load);
            if (load.lm_head_screen) {
                load.lm_head_screen =
                    models::qwen4::screened_lm_head_qualified_with(options.kv_cache, config.text.hidden_size);
            }
            // A head stored without its screen gets one fitted at load only where screened-lm-head will run: asked for,
            // or qualified in this configuration and not left out (--reproducible, --lossless and --no-head-screens
            // already clear lm_head_screen); its 178.8 MB on Flash-Next would otherwise sit unused.
            const bool excluded =
                std::find(options.fast_path_exclusions.begin(), options.fast_path_exclusions.end(),
                          FastPath::ScreenedLmHead) != options.fast_path_exclusions.end();
            load.fit_lm_head_screen =
                load.screened_lm_head ||
                (load.lm_head_screen && !excluded && stored_formats &&
                 models::qwen4::fast_path_qualified(FastPath::ScreenedLmHead,
                                                    models::qwen4::fast_path_configuration(config, options)));
        }
        return load;
    };
    const bool first_fit = qwen4_load(false).fit_lm_head_screen;
    auto plan            = models::qwen4::plan_load(reader, qwen4_load(false));
    stored_formats       = plan.config();
    if (qwen4_load(false).fit_lm_head_screen != first_fit) { plan = models::qwen4::plan_load(reader, qwen4_load(false)); }
    // Qwen4-35B-A3B Dense8's default route takes --a8-activations' routes (models::qwen4::resolve_a8_activations), read
    // from the stored formats the plan binds (config.json does not say them); the plan is redone with the load options
    // that follow (the attention parents' 8-bit copies), and the resolved options (Engine::options()) keep it.
    if (models::qwen4::resolve_a8_activations(plan.config(), options)) {
        plan = models::qwen4::plan_load(reader, qwen4_load(false));
    }
    // Resident experts (LoadOptions::resident_experts): routed banks that fit the card beside the dense weights and a
    // margin for KV, workspace and graphs (Qwen4-35B-A3B's 18 GB of NVFP4 experts on 32 GB, Flash-Next's 68 GB on 96 GB)
    // are bound in VRAM and read in place: no expert cache, RAM bank, CPU engine or SSD tier. The offload options have
    // nothing to act on there, so asking for one keeps the offloaded mode.
    const bool resident_experts = experts != ResidentExperts::Never && resident_expert_banks(options, plan, device);
    if (resident_experts) { plan = models::qwen4::plan_load(reader, qwen4_load(false, true)); }
    // --ngram-draft-tokens auto, and --spec auto without that option: copies of up to kAutoCopies tokens. Resident experts: on Dense8 (INT8 KV, RTX 5090, 2026-12-22) edits of a file the request holds decode 3 to 113 % faster than without copies
    // (28 to 35 % faster than with copies of seven) and other text as fast. Rounds of several requests copy no more than they
    // draft. Qwen4-35B-A3B's FP8 experts in RAM (2026-12-26, either RAM layout): edits of files +71 %, reprinted listings +31 %, other text -0.6 to
    // +6.6 %; not where some experts are read from the SSD (below, once the RAM plan is made). Other offloaded experts pay a wrong copy's
    // columns over the link, and no other drafter was measured: no copies there.
    bool copies_in_ram = false;
    if (options.speculative.ngram_draft_tokens_auto) {
        copies_in_ram     = !resident_experts && options.purpose == EnginePurpose::Generation && plan.config().text.hidden_size == 2048 &&
                            plan.config().text.expert_format == QType::FP8_E4M3FN_B128 && options.speculative.ngram_tree_nodes == 0 &&
                            options.speculative.backend == SpeculativeBackend::DFlash2;
        const bool copies = copies_in_ram || (resident_experts && options.purpose == EnginePurpose::Generation &&
                                              options.speculative.backend == SpeculativeBackend::DFlash2);
        if (!copies && options.speculative.ngram_tree_nodes != 0) {
            throw std::invalid_argument("--ngram-tree-nodes needs n-gram copies, and --ngram-draft-tokens auto takes none with this artifact and "
                                        "drafter: name their length (1 to 15)");
        }
        options.speculative.ngram_draft_tokens      = copies ? models::qwen4::kAutoCopies : 0U;
        options.speculative.ngram_draft_tokens_auto = false;
        if (copies) {
            report(options, DiagnosticLevel::Info,
                   "--ngram-draft-tokens auto: copy proposals of up to " + std::to_string(models::qwen4::kAutoCopies) +
                       " drafts, minimum match " + std::to_string(options.speculative.ngram_min_match));
        } else if (options.speculative.ngram_draft_tokens_set) {
            report(options, DiagnosticLevel::Info,
                   "--ngram-draft-tokens auto: no copy window was measured faster for this artifact and drafter, so copy "
                   "proposals are off");
        }
    }
    // The reproducible route: how long a copy is follows from measured round times and from the other requests, so its round must
    // give a column the same bits at every length. The attention does up to 8 columns (ops/qsa: kSmallCallColumns), one pending
    // token and seven copied.
    if (!options.fast_paths && options.speculative.ngram_draft_tokens > models::qwen4::kInvariantCopies) {
        report(options, options.speculative.ngram_draft_tokens_set ? DiagnosticLevel::Warning : DiagnosticLevel::Info,
               "--reproducible: copy proposals of up to " + std::to_string(models::qwen4::kInvariantCopies) + " drafts, not " +
                   std::to_string(options.speculative.ngram_draft_tokens) + ": longer ones would make the output depend on timing");
        options.speculative.ngram_draft_tokens = models::qwen4::kInvariantCopies;
    }
    // DFlash2 trees: with the experts resident a tree round's paths verify up to 16 columns together and replay CUDA
    // Graphs captured at startup; on offloaded banks (Flash-Next; a Qwen4-35B-A3B kept off the card) up to 8, DFlash2's
    // widest chain verification (models::qwen4::kOffloadedTreeColumns), launched eagerly, so a second path fits only
    // beside a chain of at most 3 drafts. --draft-tree-nodes auto (SpeculativeOptions::draft_tree_auto) gives each
    // tree as many nodes as its paths hold within those columns where trees run, and verifies chains elsewhere; the
    // resolved options (Engine::options()) keep auto where trees run.
    // A fixed draft length past that (no --spec-min-p cut shortens a chain) leaves no tree round room for a second
    // path: a table is refused and auto verifies chains.
    const char* const offloaded_obstacle =
        !resident_experts &&
                (options.speculative.backend == SpeculativeBackend::DFlash2 ||
                 options.speculative.backend == SpeculativeBackend::DSpine) &&
                !options.speculative.draft_tokens_auto && options.speculative.draft_min_p.value_or(0.0F) <= 0.0F &&
                options.speculative.draft_tokens > static_cast<std::uint32_t>(models::qwen4::kOffloadedTreeColumns / 2 - 1)
            ? "offloaded experts verify a tree round in at most 8 columns, so a second path fits only beside a chain of "
              "at most 3 drafts, and a fixed --draft-tokens past 3 verifies all of its drafts (--draft-tokens auto or "
              "--spec-min-p shortens them)"
            : nullptr;
    if (options.speculative.draft_tree_nodes[0] != 0 && offloaded_obstacle != nullptr) {
        throw std::invalid_argument(label + " --draft-tree-nodes: " + offloaded_obstacle);
    }
    if (options.speculative.draft_tree_auto) {
        const char* why = dflash2_tree_obstacle(options);
        if (why == nullptr) { why = offloaded_obstacle; }
        if (why != nullptr) {
            options.speculative.draft_tree_auto = false;
            report(options, DiagnosticLevel::Warning,
                   "--draft-tree-nodes auto: " + label + " verifies chains here (" + why + ")");
        }
    }
    const bool dflash2_trees = (options.speculative.backend == SpeculativeBackend::DFlash2 ||
                                options.speculative.backend == SpeculativeBackend::DSpine) &&
                               (options.speculative.draft_tree_auto || options.speculative.draft_tree_nodes[0] != 0);
    if (dflash2_trees) {
        const std::uint32_t paths = std::min<std::uint32_t>(options.speculative.draft_tree_paths,
                                                            models::qwen4::kNgramTreeMaximumPaths);
        report(options, DiagnosticLevel::Info,
               std::string("DFlash2 trees") + (options.speculative.draft_tree_auto ? " (--draft-tree-nodes auto)" : "") +
                   ": a one-row round may verify its drafter's tree, up to " + std::to_string(paths) + " paths of " +
                   (resident_experts ? "at most 16 columns together (CUDA Graphs captured at startup)"
                                     : "at most 8 columns together (offloaded experts: a second path fits beside a "
                                       "chain of at most 3 drafts)") +
                   ", when its measured cost per expected token is lower than the chain's");
    }
    // W4A4 prompt calls at Qwen4-35B-A3B's 2,048 x 512 (--expert-a4-activations) have the GPU's routes only: the CPU
    // engine that serves an offloaded bank's misses computes W4A4 at Flash-Next's 2,560 x 640 alone.
    if (const auto& moe = plan.config().text.moe; !resident_experts && moe.a4_prompts) {
        throw std::invalid_argument("--expert-a4-activations runs Qwen4-35B-A3B's prompt experts W4A4 on resident banks only: "
                                    "drop the offload option (--expert-csf, --expert-stripe, --expert-ram-mib, "
                                    "--expert-tail-skip) or free the VRAM their 18 GB need");
    }
    // Banks W4A4 by their checkpoint (activation scales that are not optional) at a hidden size other than Flash-Next's
    // need the same resident routes, whatever the options asked.
    if (const auto& moe = plan.config().text.moe;
        !resident_experts && !moe.a16_experts && plan.config().text.hidden_size != 2560) {
        throw std::invalid_argument(
            "this artifact's routed experts are W4A4 by their checkpoint (activation scales that are not optional), "
            "which run at Qwen4-35B-A3B's 2,048 x 512 on resident banks only, and they were not made resident: drop the "
            "offload option (--expert-csf, --expert-stripe, --expert-ram-mib, --expert-tail-skip) or free the VRAM "
            "the experts need, or run them on 16-bit activations (--a16-activations), which offloaded banks serve");
    }
    // The default prefill chunk (EngineOptions::prefill_chunk 0, by residency). Offloaded experts stream each call's
    // experts over the link, so wide calls pay (16,384; normalize_engine_options records the measurement). Resident
    // experts read theirs in place: on Qwen4-35B-A3B (Dense8, INT8 KV, RTX 5090, 2026-12-04, infernix_bench, two runs
    // each) 4,096 prefilled pp4096 at 12,891-12,901 tok/s and pp16384 at 12,757-12,765 against 16,384's 12,679-12,684
    // and 13,075-13,079 (+1.7 %, -2.4 %; 2,048 and 1,024 lost 6 % and 21 %), its static arena takes 1.41 GB instead of
    // 5.39 GB (the difference goes to the KV cache), and a route without free-cache-resume resumes on its 4,096-token
    // grid instead of 16,384's. With the prompt kernels of 2026-12-27 (31,000 tok/s) 16,384 reads long prompts 4 to 5 % faster: the
    // KV and prefix cache keep the 4 GB. The lossless route's scoring takes each window in one call.
    if (options.prefill_chunk == 0) {
        options.prefill_chunk = options.lossless && options.purpose == EnginePurpose::CausalScoring ? options.max_context
                                : resident_experts                                                   ? kResidentPrefillChunk
                                                                                                     : 16384U;
    }
    // A start on an EngineHost (model_shelf.h): a Model kept for these weights counts as free memory until the plan
    // has chosen the experts' placement (stream_experts), which decides below whether the start takes it; a Model of
    // other weights is freed here, before any reading. A loop adapter's Model is never kept.
    // The lease holds the kept Model allocated, and so its credit exact, until the take below (ModelShelf::Lease).
    std::optional<ModelKey> shelf_key;
    ModelShelf::Lease shelf_lease;
    if (shelf && !plan_only) {
        if (plan.loop() == nullptr) {
            const models::qwen4::LoraBinding* lora = plan.lora();
            const LoraFiles lora_files = lora != nullptr ? LoraFiles(*lora->adapter) : LoraFiles{};
            shelf_key   = model_key(models::Architecture::Qwen4, options, qwen4_load(false, resident_experts), reader, lora_files);
            shelf_lease = shelf->lease_offloaded(*shelf_key);
        } else {
            shelf->release();
        }
    }
    // The fast paths qualified for this configuration (docs/maintainer/model-quality.md section 6.7) and
    // --a8-activations' routes (LOSSY; Dense8's default route, resolved above; design §19.3.31;
    // models::qwen4::A8Routes), from the stored formats: a --fast-path candidate or an --a8-activations that does
    // not apply is refused before any weight is read, by a start and by Engine::plan alike.
    const models::qwen4::FastPathSelection fast =
        models::qwen4::select_fast_paths(plan.config(), plan.head_screen_available(), options);
    // The selection reads whether the head can be screened; the load gate above fits the screen where the path runs.
    // The two must agree: a selected path without its screen would run the screened head on nothing.
    if (fast.selected(FastPath::ScreenedLmHead) && !plan.has_output_head_screen()) {
        throw std::logic_error("Qwen4: screened-lm-head is selected but the plan neither binds nor fits the LM head's screen");
    }
    const models::qwen4::A8Routes a8 = options.a8_activations
                                               ? models::qwen4::a8_activation_routes(plan.config(), fast)
                                               : models::qwen4::A8Routes{};
    if (options.a8_activations && !a8.any()) {
        throw std::invalid_argument(
            "--a8-activations: no 8-bit activation route applies to this artifact (it covers a GGUF import's dense "
            "projections and GGUF or NVFP4 W4A16 experts in decode and prefill, and MXFP8 dense projections and "
            "Qwen4-35B-A3B's Q8 dense projections, 16-bit-activation experts and block-FP8 experts' wide jobs in "
            "prefill)");
    }
    // The RAM ledger (design §19.3.7): the experts take what the reserve and every other planned
    // allocation leave, before anything is pinned or read. It is planned below with the Program's options.
    auto credited = std::make_unique<CreditedVramSource>(open_vram_budget_source(device.device, options.vram_past_budget),
                                                         shelf_lease.memory());
    CreditedVramSource& credit             = *credited;
    std::unique_ptr<VramBudgetSource> vram = std::move(credited);
    if (options.lossless && options.max_context > std::uint64_t{65536} * plan.config().text.qsa.compress_ratio) {
        // ops::lossless_qsa_select holds that many blocks; a longer request stopped the Engine when it got there (IC-D263).
        throw std::invalid_argument("--lossless holds " + std::to_string(std::uint64_t{65536} * plan.config().text.qsa.compress_ratio) +
                                    " tokens of context on this model: lower --max-context");
    }
    // Engine::plan: the readings a start plans against, before anything is planned, and the dense weights
    // (which a refusal below still reports).
    if (plan_only) {
        planned->architecture = plan.config().text.architecture_name;
        planned->weights_converted_at_load = plan.dense8_conversion();
        plan_readings(*planned, device.props.name, vram->query(), host_memory_snapshot(), options);
        planned->vram.weights_bytes =
            plan.device_bytes() + plan.parent_q8_bytes() + plan.fitted_head_screen_bytes() + plan.dspine2_table_bytes();
        planned->vram.planned_bytes = planned->vram.weights_bytes;
    }
    // --host-context-mib auto (the size unset, the default): the prefix cache's Host tier is sized after the experts
    // and the n-gram table.
    const bool prefix_auto     = options.context_cache.enabled && !options.context_cache.host_capacity_bytes;
    std::uint64_t prefix_bytes = options.context_cache.enabled && !prefix_auto ? options.context_cache.host_capacity_bytes.value() : 0;
    // Resident experts keep no RAM bank (an MTP drafter's pooled bank at most), so the full layout's margin has nothing
    // to cover.
    auto demand = expert_ram_demand(options,
                                    {.expert_banks   = plan.pinned_expert_bytes(),
                                     .other_pinned   = plan.pinned_other_bytes(),
                                     .experts_in_ram = !resident_experts},
                                    prefix_bytes, vram->query());
    // The pool's idle chunks are this start's to take. A kept Model's page-locked memory is not added here: the credited
    // source already leaves it out of the process's use (CreditedVramSource), and counting it twice let a start plan
    // page-locked memory up to the very limit, where the driver's own allocations then fail (RTX 5090, 2026-12-11).
    if (demand.pin_room) { *demand.pin_room += pooled; }
    // The n-gram table its volume holds: the artifact's own from the sidecar beside it, or what --ngram-volume names
    // (another volume of any format in its place).
    const bool own_sidecar             = options.ngram_volume_path.empty();
    const std::filesystem::path volume = own_sidecar ? models::qwen4::default_ngram_volume(options.artifact_path)
                                                     : options.ngram_volume_path;
    const models::qwen4::NgramTableConfig table =
        own_sidecar ? models::qwen4::resolve_default_ngram_volume(volume, plan.config().text.ple)
                    : models::qwen4::resolve_ngram_volume(volume, plan.config().text.ple);
    if (const auto& own = plan.config().text.ple.table;
        table.format != own.format || table.volume_id != own.volume_id) {
        const auto name = [](models::qwen4::NgramRowFormat format) {
            return format == models::qwen4::NgramRowFormat::Bf16    ? std::string("BF16")
                   : format == models::qwen4::NgramRowFormat::Iq4Nl ? std::string("IQ4_NL")
                   : format == models::qwen4::NgramRowFormat::Nvfp4 ? std::string("NVFP4")
                   : format == models::qwen4::NgramRowFormat::Q8_0  ? std::string("Q8_0")
                   : format == models::qwen4::NgramRowFormat::Bf16P12 ? std::string("BF16_P12")
                                                                        : std::string("FP8");
        };
        // Another volume's rows are taken as the same logical table in another encoding: the file carries its own
        // id and geometry, nothing that ties it to this checkpoint's table, so that is said, not checked (RX-1142).
        const auto hex = [](const auto& id) {
            std::string text;
            for (const auto byte : id) {
                char pair[3];
                std::snprintf(pair, sizeof(pair), "%02x", static_cast<unsigned>(byte));
                text += pair;
            }
            return text;
        };
        report(options, DiagnosticLevel::Info,
               "n-gram table: " + name(table.format) + " rows of volume " + hex(table.volume_id) + " from " +
                   volume.string() + " in place of the artifact's " + name(own.format) + " table (volume " +
                   hex(own.volume_id) + "); taken as the same table in another encoding, which the file cannot prove: "
                   "a table of another checkpoint changes the output");
    }
    // The n-gram row cache (a table read from its volume) grows after planning, beside the frontend's caches.
    demand.pageable += models::qwen4::NgramVolume::cache_bytes(table);

    models::qwen4::ProgramOptions program_options;
    program_options.max_context     = options.max_context;
    program_options.max_concurrency = options.max_concurrency;
    // --dynamic-ablation on (docs/ablate.md#dynamic-ablation): the generation Program gates its requests with the
    // sidecar's gate (the load plan's here, for the device plan; the Model's once it is loaded); a causal scoring
    // Program scores every window on the stock model (its lane bytes stay 0).
    if (options.dynamic_ablation) {
        if (options.lossless) { throw std::invalid_argument("--dynamic-ablation does not combine with --lossless (docs/ablate.md)"); }
        const models::AblateSidecarBinding* ablate = plan.ablate();
        if (ablate == nullptr) {
            throw std::invalid_argument("--dynamic-ablation on needs --ablate with a gated sidecar (docs/ablate.md)");
        }
        if (!ablate->sidecar.gate) {
            throw std::invalid_argument("--dynamic-ablation on needs a sidecar with a gate (" + ablate->path.string() +
                                        " has none; tools/ablate's gate command adds one, docs/ablate.md)");
        }
        program_options.ablation_gate = &*ablate->sidecar.gate;
    }
    if (resident_experts) {
        // The resident expert mode: the experts are read in place, so no offload service runs.
        program_options.resident_experts  = true;
        program_options.expert_cache      = false;
        program_options.prefill_stream    = false;
        program_options.prefill_cpu_split = false;
        program_options.cpu_expert_jobs   = 0;
        program_options.cpu_assist_jobs   = 0;
        program_options.packed_embedding  = plan.packed_embedding();
        program_options.resident_vision_window_bytes = resident_vision_window(plan, options.max_context, options.vision_max_merged_tokens);
    }
    // The speculative rounds of several rows size the verification buffers (verify_rows, verify_columns), so the
    // device plan below sees them: two-row rounds (MTP's adaptive-speculation, DFlash2's dflash2-pairs) and rounds of
    // several rows (DFlash2's dflash2-rows, MTP's mtp-rows: up to four rows with resident experts, seven with offloaded
    // ones, or eight where the bank's 16-column narrow calls keep the fork route: DeviceLayout::fork_columns).
    program_options.pair_speculation = fast.selected(FastPath::AdaptiveSpeculation) || fast.selected(FastPath::DFlash2Pairs);
    program_options.row_speculation  = fast.selected(FastPath::DFlash2Rows) || fast.selected(FastPath::MtpRows);
    // The selected fast paths and the 8- and 4-bit prompt routes, which the device plan below sizes with the Program's
    // own rule: the routed experts' wide route sizes the workspace (wide_a16), as do the prefill routes' encoded inputs,
    // and BF16 logits, the free-cache-resume chunk grid, sampled MTP drafts' and the screened head's graphs and the
    // FP16 GDN pool size theirs. Set after the plan, these left Qwen4-35B-A3B's default A4 prompt route (Dense8, INT8
    // KV, two lanes, 2026-12-06) ~26 KB of VRAM a prefill chunk token past what --max-context auto and
    // infernix-serve --plan counted (about 445 MiB at 16,384 tokens, 136 at the default 4,096), --a8-activations ~14 KB.
    program_options.fast_paths                   = fast.forward();
    // The 16-bit experts' prompt class on BF16 tensor cores where every expert stays resident (the route computes every
    // job on the GPU; ForwardFastPaths::expert_b16_prompt), on the default route alone. The reproducible route keeps the
    // exact limbs, the bits of offloaded experts: a start falls back to those when other programs hold the VRAM, which
    // must not change a request's output. The lossless route runs its own Forward.
    program_options.fast_paths.expert_b16_prompt = resident_experts && options.fast_paths;
    program_options.fast_paths.expert_b16_decode = resident_experts && options.fast_paths;
    program_options.free_cache_resume            = fast.selected(FastPath::FreeCacheResume);
    program_options.tool_call_holds              = options.context_cache.hybrid.tool_call_hold.value_or(std::chrono::milliseconds{0}).count() > 0;
    program_options.preemption                   = fast.selected(FastPath::Preemption);
    program_options.prefill_groups               = fast.selected(FastPath::PrefillGroups);
    program_options.sampled_mtp_drafts           = fast.selected(FastPath::SampledMtpDrafts);
    program_options.screened_lm_head             = fast.selected(FastPath::ScreenedLmHead);
    program_options.fp16_gdn_state               = fast.selected(FastPath::Fp16GdnState);
    program_options.block_verification           = fast.selected(FastPath::BlockVerification);
    program_options.gumbel_sampling              = !options.fast_paths;
    program_options.reproducible                 = !options.fast_paths;
    program_options.bf16_logits                  = options.logits_dtype == LogitsDtype::BF16;
    // --a8-activations: the 8-bit activation routes, in decode and verification calls and in prefill calls.
    if (options.a8_activations) { a8.apply(program_options.fast_paths); }
    // --expert-a4-activations on Qwen4-35B-A3B (W4A4 prompt calls): its prompts' dense projections take
    // --a8-activations' 8-bit route too, so the 4-bit option is never more precise or slower than the 8-bit one in
    // prompts (owner, 2026-12-05). The default route only, as --a8-activations is: --reproducible keeps the dense
    // projections exact.
    const models::qwen4::A8Routes a4_dense = !options.a8_activations && options.fast_paths
                                                     ? models::qwen4::a4_prompt_dense_routes(plan.config(), fast.configuration)
                                                     : models::qwen4::A8Routes{};
    if (a4_dense.any()) { a4_dense.apply(program_options.fast_paths); }
    program_options.causal_scoring  = options.purpose == EnginePurpose::CausalScoring;
    program_options.prefill_chunk   = options.prefill_chunk;
    // The lossless route reads its experts through serial staging passes: no prefill stream, layer
    // walk or CPU split.
    if (options.lossless) {
        program_options.prefill_stream    = false;
        program_options.prefill_cpu_split = false;
    }
    program_options.kv_cache        = options.kv_cache;
    program_options.diagnostics     = options.diagnostic_observer;
    program_options.kv_capacity_tokens =
        options.kv_capacity.mode == KvCapacityMode::Explicit ? options.kv_capacity.explicit_tokens : 0U;
    // Resident experts under --kv-capacity auto: the pool sized below is a floor, which the graphs captured at startup
    // top up with what they left of their reserve (Program::top_up_kv, at the end of the start).
    // Not where no graph is captured at startup (the lossless route, scoring: the reserve stays theirs) or the device
    // has no virtual memory management to reserve the range with.
    program_options.kv_top_up = resident_experts && options.kv_capacity.mode == KvCapacityMode::Automatic &&
                                !options.lossless && options.purpose != EnginePurpose::CausalScoring &&
                                VmmArena::supported(device.device);
    program_options.ngram_draft_tokens = options.speculative.ngram_draft_tokens;
    program_options.ngram_min_match    = options.speculative.ngram_min_match;
    if (options.speculative.ngram_tree_nodes != 0) {
        program_options.ngram_tree_nodes = options.speculative.ngram_tree_nodes;
        program_options.ngram_tree_paths = std::min<std::uint32_t>(options.speculative.draft_tree_paths,
                                                                    models::qwen4::kNgramTreeMaximumPaths);
    }
    program_options.mtp_draft_tokens   = options.speculative.backend == SpeculativeBackend::Mtp
                                             ? options.speculative.draft_tokens
                                             : 0U;
    // DSpine2 runs in the DFlash2 rounds (models/qwen4/config.h dspine2_round_config).
    program_options.dflash2_draft_tokens = options.speculative.backend == SpeculativeBackend::DFlash2 ||
                                                   options.speculative.backend == SpeculativeBackend::DSpine
                                               ? options.speculative.draft_tokens
                                               : 0U;
    // DFlash2 trees (validate): the first --draft-tree-nodes entry, one-row rounds' trees; auto the most the option
    // takes, of which the plan keeps what its paths hold within a tree round's columns (Qwen4-35B-A3B's 7-draft block
    // in VRAM: 15, as an entry of 16; offloaded: 7).
    if (program_options.dflash2_draft_tokens != 0 && dflash2_trees) {
        program_options.draft_tree_nodes =
            options.speculative.draft_tree_auto ? 32U : options.speculative.draft_tree_nodes[0];
        program_options.draft_tree_paths = std::min<std::uint32_t>(options.speculative.draft_tree_paths,
                                                                    models::qwen4::kNgramTreeMaximumPaths);
    }
    // A fixed draft length verifies every draft unless --spec-min-p asks for the cut.
    program_options.auto_draft_length = options.speculative.draft_tokens_auto;
    // MTP's automatic length cuts by its drafts' cumulative acceptance (MtpCumulative) and DFlash2's
    // calibrated length needs no cut.
    program_options.draft_min_p = options.speculative.draft_min_p.value_or(0.0F);
    // Off is no file at all: a path the options also carry is neither read nor written (RX-1290).
    if (!options.expert_state_path.empty() && !options.expert_state_off) {
        // The state belongs to the artifact: its experts and their records, not the build or KV format.
        std::error_code error;
        const auto size = std::filesystem::file_size(options.artifact_path, error);
        const auto time = std::filesystem::last_write_time(options.artifact_path, error);
        program_options.expert_state          = options.expert_state_path;
        program_options.expert_state_identity = "artifact=" + std::filesystem::absolute(options.artifact_path).string() +
                                                ";size=" + std::to_string(error ? 0U : size) +
                                                ";mtime=" + std::to_string(error ? 0 : time.time_since_epoch().count());
    }
    program_options.expert_seed = !options.expert_state_off;
    program_options.cpu_rates_saved = options.cpu_rates_saved;
    program_options.ngram_volume = volume;
    program_options.ngram_table  = table;
    // The hybrid prefix cache (design §19.3.1). Host-born snapshots live in the pinned slab pool;
    // the cost model ranks resume sources by the measured prefill coefficients.
    const ContextCacheOptions& cache = options.context_cache;
    if (cache.enabled) {
        const std::uint32_t chunk         = options.prefill_chunk;
        program_options.prefix_cache      = true;
        // normalize_engine_options resolved every value for this architecture but an automatic Host tier's size,
        // which the RAM plan below sets (prefix_host_bytes).
        program_options.prefix_taps.max_new_taps   = cache.hybrid.max_new_taps.value();
        program_options.prefix_taps.ladder_tokens  = cache.hybrid.tap_ladder_tokens.value();
        program_options.prefix_taps.min_gap_tokens = cache.hybrid.tap_min_gap_tokens.value();
        // Fitted 2026-10-05 (RTX 5090 at PCIe 5.0 x8, INT8 KV; design §19.4): 1.67 s per layer-walk
        // span, 0.16 s per further call, 22 us per token and 1.06 ns per attention pair, within 5 %
        // from 4K to 128K. The span is one pass of the experts over the link: the Program rescales
        // it, and the restore rate, to the link it measures at startup.
        program_options.prefix_cost.chunk_seconds          = 0.1645;
        program_options.prefix_cost.chunk_tokens           = chunk;
        program_options.prefix_cost.token_seconds          = 2.23e-5;
        program_options.prefix_cost.attention_pair_seconds = 1.06e-9;
        program_options.prefix_cost.call_route_fraction    = static_cast<double>(plan.config().text.moe.top_k) /
                                                             static_cast<double>(plan.config().text.moe.experts);
        program_options.prefix_span_seconds                = 1.67;
        program_options.prefix_cost.h2d_bytes_per_second   = 27.5e9; // the reference link, until measured
        program_options.prefix_cost.transfer_batch_seconds = 20.0e-6;
        if (program_options.resident_experts) {
            // Resident experts cross no link: a cut costs little and nothing walks. Fitted to 792 recorded prompts of the
            // agentic A/B (Qwen4-35B-A3B Dense8, INT8 KV, two lanes, RTX 5090, 2026-12-18; 29 to 88,625 new tokens over
            // up to 71K cached ones): time to first output less the queue wait = 36 ms a prompt + 31 us a token within
            // 7 % (median), nothing measurable for a further call or for the context before it. The offloaded prices
            // charged the median prompt of 1,024-2,048 new tokens 241 ms where it took 73-88. A cut keeps a price, so
            // equal choices take the one without it.
            program_options.prefix_cost.chunk_seconds          = 5.0e-3;
            program_options.prefix_cost.token_seconds          = 3.1e-5;
            program_options.prefix_cost.attention_pair_seconds = 0.0;
            program_options.prefix_cost.call_route_fraction    = 0.0;
            program_options.prefix_span_seconds                = 0.0;
        }
        program_options.prefix_save                        = cache.hybrid.persistent_save;
        // A request waiting for a sibling's snapshot stays in the FIFO, so the predicted wait is
        // kept well inside its queue timeout.
        program_options.prefix_coalesce_wait_seconds = static_cast<double>(options.pending_timeout_ms) / 1000.0 / 2.0;
    }
    program_options.route_trace   = options.route_trace_path.empty()
                                        ? runtime::expert_offload::testing::route_trace()
                                        : options.route_trace_path;
    program_options.vram_grow_delay_seconds = runtime::expert_offload::testing::vram_grow_delay();
    program_options.vram_headroom = options.vram_headroom_bytes;
    program_options.vram_past_budget = options.vram_past_budget;
    program_options.expert_tail_skip = options.expert_tail_skip;

    if (options.expert_tail_skip != 0) {
        report(options, DiagnosticLevel::Warning,
               "--expert-tail-skip " + std::to_string(options.expert_tail_skip) +
                   ": decode and verification rounds skip a routed expert missing from VRAM that every token "
                   "routes at top-10 rank " + std::to_string(options.expert_tail_skip) +
                   " or lower; output changes (lower quality) for faster decode");
    }

    // The dense weights, with the attention parents' 8-bit copies the Parameters make beside them (Dense8 under
    // --a8-activations or --expert-a4-activations: 205 MiB on Qwen4-35B-A3B).
    const std::uint64_t parent_q8 = plan.parent_q8_bytes();
    // The LM head's screen the Parameters fit at load (178.8 MB on Flash-Next Dense8), beside the weights.
    const std::uint64_t fitted_screen = plan.fitted_head_screen_bytes();
    // The DSpine2 drafter's tables of the head and embedding (591 MB on Qwen4-35B-A3B), beside the weights.
    const std::uint64_t dspine2_tables = plan.dspine2_table_bytes();
    const std::uint64_t dense          = plan.device_bytes() + parent_q8 + fitted_screen + dspine2_tables;
    // --ablate: the sidecar's direction; --lora: the adapter's FP32 factors; --loop-adapter: the loop's FP32 operands; all
    // beside the dense weights (the Parameters allocate them before the frames).
    const std::uint64_t adapter = (plan.ablate() != nullptr ? plan.ablate()->device_bytes() : 0) +
                                  (plan.lora() != nullptr ? plan.lora()->device_bytes() : 0) +
                                  (plan.always_lora() != nullptr ? plan.always_lora()->device_bytes() : 0) +
                                  plan.merged_lora_bytes() + (plan.loop() != nullptr ? plan.loop()->device_bytes() : 0);
    // The same as the load and the Parameters allocate them, each apart (start_device_bytes): the weights' arena, packed
    // block and companion arena, the parent copies, the sidecar's direction, the LoRA's factors, the loop's operands and
    // its shared expert's planes.
    std::vector<std::uint64_t> beside = plan.device_allocations();
    beside.push_back(parent_q8);
    if (fitted_screen != 0) { beside.push_back(fitted_screen); }
    if (dspine2_tables != 0) { beside.push_back(dspine2_tables); }
    if (plan.ablate() != nullptr) { beside.push_back(plan.ablate()->device_bytes()); }
    for (const auto* lora : {plan.always_lora(), plan.lora()}) {
        if (lora != nullptr) { beside.push_back(lora->device_bytes()); }
    }
    if (const std::uint64_t merged = plan.merged_lora_bytes(); merged != 0) { beside.push_back(merged); }
    if (const auto* loop = plan.loop()) {
        beside.push_back(loop->device_bytes() - loop->shared_split_bytes);
        beside.push_back(loop->shared_split_bytes);
    }
    // An offloaded start's expert cache is elastic on a VMM-capable device with the VRAM monitor on (ExpertResidency's
    // arena; the Program's expert_frame_demand): its frames take the elastic pool's graph reserve and display headroom,
    // and the exclusive layout's estimate, the VRAM check and the plan take the same.
    const bool elastic_frames =
        !resident_experts && program_options.vram_monitor && VmmArena::supported(device.device);

    // ---- The RAM plan: the experts, then the n-gram table, then the prefix cache's Host tier ----
    // --expert-ram-layout full: every expert keeps a RAM copy (full mode) whenever the ledger allows; an explicit
    // --expert-ram-mib caps it. exclusive (design §19.3.7): RAM holds the experts VRAM does not plus shadows for what
    // VRAM gives back without a promotion: a prefill's loan (its wide arena and ring, measured at a quarter of the
    // frames: 2,901-3,098 of 12,576 on IQ3_S at 8K) and the KV growth that takes frames. The warm start then seeds the
    // rest of the frames, and the fill phase's landings keep their RAM copies as those shadows; the loan and the
    // shrink evict shadowed experts first (ExpertResidency::lend), so nothing leaves both tiers. What it frees stays
    // for the n-gram table (its auto rule) and the Host tier.
    auto snapshot = host_memory_snapshot();
    snapshot.available_physical += pooled + shelf_lease.memory().host_bytes;
    snapshot.available_commit += pooled + shelf_lease.memory().host_bytes;
    bool exclusive = false;
    // Decode that reads its misses where they lie (expert-fp8-decode) needs every expert in RAM: with the exclusive layout an
    // expert may be on the SSD alone, so its calls keep a fetch channel and stage. Unless a layout is named, such a start takes the full one
    // where the RAM plan holds it beside the n-gram table and the prefix cache's floor.
    bool full_for_in_place = false;
    if (program_options.fast_paths.expert_fp8_decode && !resident_experts && !options.expert_ram_layout && !options.expert_ram_bytes) {
        auto whole = demand;
        if (options.ngram_residency != NgramResidency::Volume) {
            whole.pageable = models::qwen4::NgramVolume::resident_bytes(table) + frontend_cache_bytes(options);
        }
        const auto trial  = expert_offload::plan_host_memory(snapshot, whole);
        full_for_in_place = trial.placement == expert_offload::ExpertPlacement::Full &&
                            ledger_left_bytes(trial) >= (prefix_auto ? kMinAutoHostContextBytes : 0);
    }
    if (!resident_experts && !full_for_in_place &&
        options.expert_ram_layout.value_or(ExpertRamLayout::Exclusive) == ExpertRamLayout::Exclusive && !options.expert_ram_bytes) {
        auto exclusive_options                 = program_options; // the layout decides the staging slots
        exclusive_options.expert_ram_exclusive = true;
        const auto estimate = models::qwen4::Program::plan_device(exclusive_options, plan.config(), plan.public_token_count());
        expert_offload::VramDemand frames_demand;
        frames_demand.headroom    = options.vram_headroom_bytes;
        frames_demand.elastic     = elastic_frames;
        frames_demand.graphs      = estimate.graph_bound;
        frames_demand.fixed       = start_device_bytes(beside, estimate);
        frames_demand.frame_bytes = estimate.expert_frame_bytes;
        frames_demand.max_frames  = estimate.max_frames;
        const auto sizing           = expert_offload::size_expert_frames(vram->query(), frames_demand);
        // The Program's frames: the sizing less its pools' chunk slack, as its pools back them.
        const auto& pools           = plan.config().text.expert_pool_layers;
        const std::uint32_t slack   = expert_offload::pool_slack_frames(pools.size(), expert_offload::ExpertResidency::kChunkBytes,
                                                                      estimate.expert_frame_bytes);
        const std::uint64_t frames  = expert_offload::backed_pool_frames(sizing.frames > slack ? sizing.frames - slack : 0U,
                                                                         pools, plan.config().text.moe.experts);
        const std::uint64_t keys    = static_cast<std::uint64_t>(plan.config().text.stored_layers()) * plan.config().text.moe.experts;
        // A quarter of the frames is the loan; the shadows also cover the copies decode's swaps hold at that moment
        // (a quarter alone left IQ3_S ~570 loan victims a request without a copy: 2026-10-27, x2_iq3_dec8k), so 5/16.
        const std::uint64_t kv_frames =
            estimate.kv_max > estimate.kv && estimate.expert_frame_bytes != 0
                ? (estimate.kv_max - estimate.kv + estimate.expert_frame_bytes - 1) / estimate.expert_frame_bytes
                : 0;
        const std::uint64_t reserve = frames * 5 / 16 + kv_frames;
        // The tier pools its slots by record size, each layer the same share (HostExpertTier), so the experts' slots
        // cost the layers' mean record (the average frame) and only the lists (ring, prefetch, demotion), which hold
        // no expert, cost the largest record each. A layer walk's span lends the prefill stream its slots (free ones
        // first): without room for them a span evicted that many RAM-only experts, which came back from the SSD
        // (2026-10-28, IQ3_S at 16K: 2,563 stream reads and 833 decode reads a request; 0.89x of the full layout).
        // The reserve is counted twice: until decode fills the frames the warm start left unseeded, their experts take
        // RAM slots as RAM-only residents, while the shadows a prefill's loan needs take the reserve again. With it
        // once, a cold 16K request lost ~1,000 experts to the SSD and decoded 237 tok/s; twice, 0 and 247 (0.5x: 4 and
        // 246; the full layout 254; 2026-10-28, IQ3_S).
        const std::uint64_t experts_slots =
            (keys > frames - std::min(frames, reserve) ? keys - (frames - std::min(frames, reserve)) : 0) + reserve +
            estimate.expert_tier_stream_slots;
        const std::uint64_t bytes = experts_slots * estimate.expert_frame_bytes +
                                    estimate.expert_tier_list_slots * estimate.expert_record_stride;
        // Plus 2 % for the lock overhead the tier takes off its pinned bytes (IQ3_S: 15,255 of 15,468 planned slots
        // pinned, leaving 217 experts SSD-only at the warm start).
        const std::uint64_t cap = bytes + bytes / 50;
        if (frames > reserve && cap + expert_offload::kLedgerGiB < demand.expert_banks) {
            demand.expert_cap    = cap;
            demand.exclusive_cap = true;
            exclusive         = !expert_offload::plan_host_memory(snapshot, demand).cap_too_large;
            if (exclusive) {
                // The warm start seeds the full layout's share of the frames (never the loan reserve): the free
                // frames take the fill phase's landings. Seeding every frame measured slower (IQ3_S 16K decode 223
                // against 235 tok/s); seeding all but the reserve (68 % of the frames) left fewer landings (2,878
                // against 4,281 a 16K request) and more CPU-served misses: 16K decode 258.2 / 258.8 against
                // 264.2 / 264.6 tok/s at half (full layout 266.5 / 266.4), struct 455.0 / 455.5 against 457.7 /
                // 457.4 (full 463.1 / 462.9), the same 47.4 GiB resident (2026-10-29).
                const double reserve_share          = static_cast<double>(reserve) / static_cast<double>(frames);
                program_options.expert_seed_share   = std::min(program_options.expert_seed_share, 1.0 - reserve_share);
                program_options.expert_shadow_share = reserve_share;
                program_options.expert_ram_exclusive = true;
            } else {
                demand.expert_cap.reset(); // a machine too small for it: the ledger's own share (the SSD tier)
                demand.exclusive_cap = false;
            }
        }
    }
    // The n-gram table in RAM (design §12.5): read at Program start into memory locked in the working set for the
    // CPU, which alone reads it, so it takes physical RAM but no share of the page-locking limit (pin room) the
    // experts need. Auto takes it only while the experts keep their planned RAM beside it (every expert in full mode)
    // and --ram-free-mib stays free beyond the Host tier's floor; Ram takes it whatever the experts' placement.
    bool ngram_in_ram = false;
    std::string ngram_refusal; // a forced table that cannot fit (plan: refused below)
    if (options.ngram_residency != NgramResidency::Volume) {
        auto with_table           = demand;
        with_table.pageable       = models::qwen4::NgramVolume::resident_bytes(table) + // in place of the row cache
                              frontend_cache_bytes(options);
        const auto without        = expert_offload::plan_host_memory(snapshot, demand);
        const auto trial          = expert_offload::plan_host_memory(snapshot, with_table);
        const bool experts_kept   = demand.expert_cap ? trial.expert_ram >= without.expert_ram
                                                      : trial.placement == expert_offload::ExpertPlacement::Full;
        const std::uint64_t tier_floor = prefix_auto ? kMinAutoHostContextBytes : 0;
        if (options.ngram_residency == NgramResidency::Ram ||
            (experts_kept && !trial.cap_too_large && ledger_left_bytes(trial) >= tier_floor)) {
            demand       = with_table;
            ngram_in_ram = true;
        }
        // A table forced into RAM is fixed demand: the experts' budget only saturates at zero beside it, so a table the
        // RAM or the commit limit cannot hold beside the reserve is refused here, before the weights load (RX-1309);
        // auto falls back to the volume instead.
        if (options.ngram_residency == NgramResidency::Ram) {
            const std::uint64_t fixed = with_table.reserve + trial.planned;
            const bool physical_short = fixed > snapshot.available_physical;
            if (physical_short || fixed > snapshot.available_commit) {
                ngram_refusal = "--ngram-residency ram needs " + std::to_string(fixed >> 20U) +
                                " MiB of RAM with the table, the planned memory and --ram-free-mib, and only " +
                                std::to_string((physical_short ? snapshot.available_physical : snapshot.available_commit) >> 20U) +
                                " MiB of " + (physical_short ? "physical memory" : "the commit limit (RAM and page file)") +
                                " is available; use --ngram-residency auto or volume";
                if (!plan_only) { throw std::runtime_error(ngram_refusal); }
            }
        }
    }
    report(options, DiagnosticLevel::Debug,
           std::string("n-gram table: ") +
               (ngram_in_ram ? "in RAM (" + std::to_string(models::qwen4::NgramVolume::resident_bytes(table) >> 20) +
                                   " MiB, locked for the CPU)"
                             : options.ngram_residency == NgramResidency::Volume
                                   ? "read from its volume"
                                   : "read from its volume (the RAM ledger keeps the experts resident first)"));
    // --host-context-mib auto: the Host tier takes what the experts, the table and the rest of the plan leave beyond
    // --ram-free-mib (expert_memory.h).
    // With --ram-resize auto it may grow later, into RAM other programs free.
    std::uint64_t prefix_growth = 0;
    if (prefix_auto) {
        // The exclusive layout's cap is the plan's own: where the tier no longer fits beside it, the layout gives way
        // to the plain SSD tier (plan_auto_host_tier); an --expert-ram-mib cap is the user's and stays.
        if (exclusive) {
            const AutoHostTier tier = plan_auto_host_tier(snapshot, demand);
            prefix_bytes            = tier.bytes;
            if (!tier.keeps_cap) {
                demand.expert_cap.reset();
                demand.exclusive_cap                 = false;
                exclusive                            = false;
                program_options.expert_ram_exclusive = false;
                program_options.expert_shadow_share  = 0.0;
                program_options.expert_seed_share    = models::qwen4::ProgramOptions{}.expert_seed_share;
                report(options, DiagnosticLevel::Debug,
                       "RAM plan: the exclusive expert layout does not fit beside the automatic prefix cache; using "
                       "the SSD tier's layout");
            }
        } else {
            prefix_bytes = auto_host_tier(options, snapshot, demand, !plan_only).bytes;
        }
        if (options.ram_resize) { prefix_growth = auto_host_context_ceiling_bytes(snapshot, demand, prefix_bytes); }
        demand.prefix_cache = prefix_bytes;
    }
    if (cache.enabled) {
        program_options.prefix_host_bytes    = prefix_bytes;
        program_options.prefix_host_growth_bytes = prefix_growth;
        program_options.prefix_ssd_bytes     = cache.ssd_capacity_bytes;
        program_options.prefix_ssd_directory = cache.ssd_directory;
        program_options.prefix_ssd_write_bytes_per_hour =
            runtime::prefix_cache::program_ssd_write_bytes_per_hour(cache.ssd_write_bytes_per_hour);
        // With a prefix cache file the SSD tier's content outlives the process too (spec §5.5).
        if (cache.ssd_capacity_bytes != 0 && !cache.hybrid.persistent_file.empty()) {
            program_options.prefix_ssd_kept_file =
                runtime::prefix_cache::kept_ssd_file(cache.ssd_directory, cache.hybrid.persistent_file);
            // A prefix cache file no longer used leaves its kept SSD file behind, which nothing removes: the start
            // names each (another running server's is among them, so none is deleted).
            if (!plan_only) {
                report_unused_kept_ssd_files(options, cache.ssd_directory, program_options.prefix_ssd_kept_file);
            }
        }
    }
    // The SSD tier (design §19.3.7): the banks stay in the artifact; the Program pins RAM slots for
    // the experts the ledger leaves room for (less their lock overhead) and reads the rest on use.
    if (plan_only) {
        if (!ngram_refusal.empty()) { plan_refuse(*planned, ngram_refusal); }
        // A start refuses an --expert-ram-mib the ledger cannot give (plan_expert_ram).
        const auto ledger = expert_offload::plan_host_memory(snapshot, demand);
        if (std::string refusal = expert_ram_refusal(options, ledger); !refusal.empty()) {
            plan_refuse(*planned, std::move(refusal));
            planned->ram.experts_bytes = ledger.expert_ram;
            plan_ram_totals(*planned, ledger.planned + ledger.expert_ram);
            return {};
        }
    }
    const ExpertRamPlan ram = plan_expert_ram(options, demand, snapshot);
    if (!prefix_auto && !exclusive) { warn_host_context_displaces_experts(options, snapshot, demand); }
    if (!plan_only) { reserve_expert_working_set(options, ram.demand); }
    const bool tier         = ram.tier;
    if (tier) {
        plan = models::qwen4::plan_load(reader, qwen4_load(true));
        // The gate lived in the replaced plan's sidecar: this plan's holds the same one.
        if (program_options.ablation_gate != nullptr) { program_options.ablation_gate = &*plan.ablate()->sidecar.gate; }
    }
    plan.set_host_reserve(options.ram_free_bytes, demand.later_pinned);
    program_options.ngram_in_ram = ngram_in_ram;
    if (!options.expert_stripe_path.empty()) {
        if (tier) {
            program_options.expert_stripe = options.expert_stripe_path;
        } else {
            report(options, DiagnosticLevel::Info,
                   "--expert-stripe is not used: every expert fits in RAM, so none is read from disk");
        }
    }
    if (tier) {
        program_options.expert_ram_bytes      = ram.expert_ram_bytes;
        program_options.expert_unpinned_bytes = ram.expert_unpinned_bytes;
        program_options.later_pinned_bytes    = ram.later_pinned_bytes;
        program_options.expert_slot_pool      = slot_pool;
        if (copies_in_ram && !program_options.expert_ram_exclusive) {
            options.speculative.ngram_draft_tokens = program_options.ngram_draft_tokens = 0;
            report(options, DiagnosticLevel::Info,
                   "--ngram-draft-tokens auto: no copies after all, since some experts are read from the SSD; "
                   "--ngram-draft-tokens N copies all the same");
        }
    } else if (slot_pool && !plan_only) {
        // Every expert in the model's own pinned banks: the kept chunks go before the weights are read and pinned.
        slot_pool->release_idle();
    }
    {
        // The plan in one line, and with each choice's reason at Debug (candidates §22: compare with
        // Basalt's and Strata's totals).
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        const std::uint64_t table_in_ram = ngram_in_ram ? models::qwen4::NgramVolume::resident_bytes(table) : 0U;
        const double other_gib = static_cast<double>(ram.ledger.planned - table_in_ram - demand.prefix_cache) / kGiB;
        const double free_gib = static_cast<double>(ledger_left_bytes(ram.ledger) + demand.reserve) / kGiB;
        char table_text[64] = "read from its volume";
        if (ngram_in_ram) {
            std::snprintf(table_text, sizeof(table_text), "%.1f GiB",
                          static_cast<double>(models::qwen4::NgramVolume::resident_bytes(table)) / kGiB);
        }
        char prefix_text[64] = "off";
        if (cache.enabled) {
            std::snprintf(prefix_text, sizeof(prefix_text), "%.1f GiB", static_cast<double>(prefix_bytes) / kGiB);
        }
        char experts_text[64];
        if (resident_experts) {
            std::snprintf(experts_text, sizeof(experts_text), "in VRAM");
            if (ram.ledger.expert_ram != 0) {
                std::snprintf(experts_text, sizeof(experts_text), "in VRAM (+%.1f GiB in RAM)",
                              static_cast<double>(ram.ledger.expert_ram) / kGiB);
            }
        } else {
            std::snprintf(experts_text, sizeof(experts_text), "%.1f GiB",
                          static_cast<double>(ram.ledger.expert_ram) / kGiB);
        }
        char line[512];
        std::snprintf(line, sizeof(line),
                      "RAM plan: experts %s, n-gram table %s, prefix cache %s, other %.1f GiB; %.1f GiB left free "
                      "for other programs",
                      experts_text, table_text, prefix_text, other_gib, free_gib);
        report(options, DiagnosticLevel::Info, line);
        std::snprintf(line, sizeof(line),
                      "RAM plan: experts %.1f GiB (%s), n-gram table %.1f GiB (%s), prefix cache %.1f GiB (%s), other %.1f "
                      "GiB; %.1f GiB left free for other programs (--ram-free-mib %.1f)",
                      static_cast<double>(ram.ledger.expert_ram) / kGiB,
                      resident_experts ? "the routed banks in VRAM"
                      : !tier          ? "every expert"
                      : exclusive      ? "those not in VRAM, and shadows for a prefill's loan"
                                       : "the SSD tier",
                      ngram_in_ram ? static_cast<double>(models::qwen4::NgramVolume::resident_bytes(table)) / kGiB : 0.0,
                      ngram_in_ram ? "RAM" : "volume", static_cast<double>(prefix_bytes) / kGiB,
                      !cache.enabled ? "off" : prefix_auto ? "auto" : "set", other_gib, free_gib,
                      static_cast<double>(demand.reserve) / kGiB);
        report(options, DiagnosticLevel::Debug, line);
    }

    // --max-context auto (resident experts only; design §16 row 2): the largest context whose KV pool, shared by the
    // lanes so one request may fill it, fits beside the weights, the Program's other allocations, the graph reserve and
    // the headroom, up to the model's positions (context_ceiling) and an explicit --kv-capacity. Offloaded
    // experts size their cache from what the fixed allocations leave, so they keep refusing it.
    if (options.max_context_auto) {
        if (!resident_experts) {
            throw std::invalid_argument(kMaxContextAutoOffloaded);
        }
        const bool explicit_kv = options.kv_capacity.mode == KvCapacityMode::Explicit;
        std::uint32_t upper    = plan.config().text.context_ceiling();
        if (explicit_kv) { upper = std::min(upper, options.kv_capacity.explicit_tokens); }
        const VramSnapshot reading = vram->query();
        const auto trial_plan = [&](std::uint32_t context) {
            models::qwen4::ProgramOptions trial = program_options;
            trial.max_context                       = context;
            trial.kv_capacity_tokens                = explicit_kv ? options.kv_capacity.explicit_tokens : context;
            trial.resident_vision_window_bytes      = resident_vision_window(plan, context, options.vision_max_merged_tokens);
            return models::qwen4::Program::plan_device(trial, plan.config(), plan.public_token_count());
        };
        const auto fits = [&](std::uint32_t context) {
            const auto trial = trial_plan(context);
            return size_expert_vram(options, label, reading, start_device_bytes(beside, trial), trial.graph_bound, 0, 0,
                                    false, device_contributors(dense, trial))
                .refusal.empty();
        };
        const auto edge = largest_fitting_context(upper, std::min(options.max_context == 0 ? upper : options.max_context, upper), fits);
        if (!edge) {
            // The card's size chose resident experts: what other programs hold now may leave room for the offloaded route, as below.
            throw ResidentExpertsRefused(kMaxContextNoFit);
        }
        // A topped-up pool's floor maps whole KV chunks, so a few dozen pages past the bisection's edge may fit too.
        const std::optional<std::uint32_t> found = settle_fitting_context(
            *edge, upper, trial_plan(*edge).kv_settle_pages * kPagedKVPageSize, kPagedKVPageSize, fits);
        if (experts == ResidentExperts::WithRoom && *found < std::min(upper, kResidentLeastContext)) {
            throw ResidentExpertsRefused("--max-context auto would find room for " + std::to_string(*found) + " tokens beside them", true);
        }
        options.max_context                          = *found;
        program_options.max_context                  = *found;
        program_options.kv_capacity_tokens           = explicit_kv ? options.kv_capacity.explicit_tokens : *found;
        program_options.resident_vision_window_bytes = resident_vision_window(plan, *found, options.vision_max_merged_tokens);
        // At the ceiling: the native positions (Qwen4-35B-A3B's 1,048,576 already are the engine's most, which no
        // YaRN factor raises) or the ones a YaRN factor adds to a shorter native context.
        const auto& text       = plan.config().text;
        const auto ceiling     = text.context_ceiling();
        const char* at_ceiling = text.max_position_embeddings < ceiling ? "the positions --rope-yarn-factor allows"
                                 : ceiling < 1048576 ? "the model's native context (more needs --rope-yarn-factor)"
                                                     : "the model's native context";
        report(options, DiagnosticLevel::Info,
               "--max-context auto: " + std::to_string(*found) + " tokens, " +
                   std::string(*found == ceiling ? at_ceiling : "the largest context the KV cache holds here"));
    } else if (resident_experts && options.kv_capacity.mode == KvCapacityMode::Automatic) {
        // --kv-capacity auto with resident experts: the KV pool the lanes share takes every page that fits beside the
        // weights, the Program's other allocations, the graph reserve and the headroom at startup, as on the Qwen3.5
        // family and Inkling 2, and stays that size. Pages no lane holds keep the prefix cache's blocks in VRAM; lanes
        // that together outgrow it are preempted and resumed. Never less than one lane's --max-context, so a request
        // alone always completes: when that does not fit, the check below refuses the start (and --plan reports it).
        // Offloaded experts keep --max-context x --max-concurrency (0): their elastic pool grows into the expert cache.
        const std::uint64_t lanes = std::max<std::uint32_t>(program_options.max_concurrency, 1U);
        // A finite bound for the search: every lane at the model's positions, within the 32-bit page arithmetic.
        const auto upper   = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            lanes * plan.config().text.context_ceiling(), std::uint64_t{0x7FFF0000U}));
        const VramSnapshot reading = vram->query();
        const auto fits = [&](std::uint32_t tokens) {
            models::qwen4::ProgramOptions trial = program_options;
            trial.kv_capacity_tokens            = tokens;
            const auto trial_plan = models::qwen4::Program::plan_device(trial, plan.config(), plan.public_token_count());
            return size_expert_vram(options, label, reading, start_device_bytes(beside, trial_plan),
                                    trial_plan.graph_bound, 0, 0, false, device_contributors(dense, trial_plan))
                .refusal.empty();
        };
        const std::uint32_t floor = std::min(program_options.max_context, upper);
        const auto found          = fits(floor) ? largest_fitting_context(upper, floor, fits) : std::nullopt;
        program_options.kv_capacity_tokens = found ? *found : floor;
        if (found) {
            const auto lane_tokens = static_cast<std::uint64_t>(program_options.max_context) * lanes;
            char line[256];
            std::snprintf(line, sizeof(line),
                          "--kv-capacity auto: %u tokens shared by %llu lane(s) (%.2fx --max-context %u x "
                          "--max-concurrency), the KV the free VRAM holds beside the weights and the graph reserve "
                          "(topped up from that reserve once the startup graphs are captured)",
                          *found, static_cast<unsigned long long>(lanes),
                          static_cast<double>(*found) / static_cast<double>(lane_tokens), program_options.max_context);
            report(options, DiagnosticLevel::Info, line);
        }
    }
    const auto device_plan =
        models::qwen4::Program::plan_device(program_options, plan.config(), plan.public_token_count());
    const VramSnapshot before = vram->query();
    if (plan_only) {
        EnginePlanRam& planned_ram = planned->ram;
        planned_ram.experts_bytes  = ram.ledger.expert_ram;
        planned_ram.tier = ram.ledger.placement == expert_offload::ExpertPlacement::Full || program_options.expert_ram_exclusive
                               ? EnginePlanExpertTier::Full
                               : EnginePlanExpertTier::Ssd;
        planned_ram.expert_ram_layout = exclusive ? ExpertRamLayout::Exclusive : ExpertRamLayout::Full;
        if (const std::uint64_t pinned = plan.materialization().pinned_capacity_bytes; pinned != 0) {
            planned_ram.pinned_bytes = pinned;
        }
        if (cache.enabled) { planned_ram.host_context_bytes = prefix_bytes; }
        planned_ram.ngram_bytes     = ngram_in_ram ? models::qwen4::NgramVolume::resident_bytes(table)
                                                   : models::qwen4::NgramVolume::cache_bytes(table);
        planned_ram.ngram_residency = ngram_in_ram ? NgramResidency::Ram : NgramResidency::Volume;
        plan_ram_totals(*planned, ram.ledger.planned + ram.ledger.expert_ram);
        plan_device_memory(*planned, options, program_options, plan, dense, adapter, beside, elastic_frames, before, label);
        // A start meets the pinned block's check in the load, after the VRAM check.
        if (std::string shortfall = artifact::pinned_shortfall(plan.materialization(), host_memory_snapshot().available_physical);
            !shortfall.empty()) {
            plan_refuse(*planned, std::move(shortfall));
        }
        // Then its frontend compiles the chat template (Qwen4Instance), which may refuse --chat-template.
        (void)models::qwen3_5::make_frontend(
            plan.resources(), frontend_options(options, plan.loop() != nullptr ? plan.loop()->config.passes : 0));
        return {};
    }
    if (resident_experts) {
        // Resident experts have no frames to size: the check only refuses a card the weights (the banks among them),
        // the Program's allocations, the graph reserve and the headroom do not fit.
        if (ExpertVramCheck check = size_expert_vram(options, label, before,
                                                     start_device_bytes(beside, device_plan), device_plan.graph_bound,
                                                     0, 0, false, device_contributors(dense, device_plan));
            !check.refusal.empty()) {
            // Chosen from the card's size: what other programs hold now may leave room for the offloaded route only.
            throw ResidentExpertsRefused(std::move(check.refusal));
        }
    } else {
        (void)check_expert_vram(options, label, before, start_device_bytes(beside, device_plan),
                                device_plan.graph_bound, device_plan.expert_frame_bytes, device_plan.max_frames,
                                elastic_frames, device_contributors(dense, device_plan));
    }

    // From here on nothing is refused for its size: the table is read into RAM while the weights load, usually from another drive.
    if (ngram_in_ram) { program_options.ngram_read = std::make_shared<models::qwen4::NgramTableRead>(volume, table); }

    // The Model the EngineHost kept, when the plan chose its placement too (a kept Model of another placement is freed
    // here, before the weights are read). From here the readings are the device's own: a kept Model in use holds this
    // start's weights, as a loaded one does.
    std::unique_ptr<models::qwen4::Model> model;
    if (shelf_key) {
        shelf_key->load.stream_experts = tier;
        // The plan may have been made again since the key (the placement's), reading the adapter's configuration
        // again: the key names the binding this start loads, as a kept Model's names its own (RX-1234).
        if (const models::qwen4::LoraBinding* lora = plan.lora(); lora != nullptr) {
            shelf_key->lora_config_sha256 = text_sha256(lora->adapter->config_text());
        }
        model = shelf->take_qwen4(shelf_lease, *shelf_key);
    }
    credit.clear();
    const bool reused = model != nullptr;
    // A kept Model goes back to the shelf if the start fails before its instance holds it.
    const ShelfGiveBack<models::qwen4::Model> give_back{shelf, shelf_key, model, reused};
    // The kernel images load beside the weights: the RAM plan above counted them as the process's growth.
    ops::KernelImagesLoad kernel_images(device.device);
    // The dense arena must land in device memory (WDDM can place it in system memory silently).
    SpillGuard guard(*vram);
    std::optional<WeightConversionSummary> conversion = plan.dense8_conversion();
    if (reused) {
        report_weights_reused(options, "", model->device_weight_bytes());
    } else {
        guard.begin();
        model = models::qwen4::materialize_model(std::move(plan), device, &options.startup_observer);
        if (conversion) { conversion->seconds = model->dense8().seconds; }
    }
    device.synchronize();
    report_kernel_images(options, kernel_images.finish());
    // What the weights hold once loaded: packed projections replace the estimate with their size.
    const std::uint64_t loaded = model->device_weight_bytes();
    // The load page-locks tens of GiB inside the guarded step (the pinned block with the expert banks, a packed
    // embedding's own block, the CSF tables, the upload staging of the artifact and of a DFlash2 companion), which
    // the guard takes off the shared system memory use it reads (Model::load_pinned_bytes). A kept Model was checked
    // by the start that loaded it.
    if (const std::uint64_t spilled = reused ? 0 : guard.end(loaded, model->load_pinned_bytes()); spilled != 0) {
        throw std::runtime_error(std::to_string(mib(spilled)) +
                                 " MiB of the dense weights were placed in shared system memory by the driver's "
                                 "sysmem fallback: free VRAM and start again (" + guard.readings(loaded) + ")");
    }
    if (options.dense_weights == DenseWeights::Dense8 && !conversion) {
        report(options, DiagnosticLevel::Info, "--weights dense8 changes nothing: this artifact stores its dense layers in 8 bits already");
    }
    if (conversion) {
        report(options, DiagnosticLevel::Info,
               "--weights dense8: the dense layers run in 8 bits, a Dense8 version of this artifact: " +
                   std::to_string(conversion->matrices) + " matrices, " + std::to_string(mib(conversion->bf16_bytes)) + " MiB -> " +
                   std::to_string(mib(conversion->encoded_bytes)) + " MiB; faster and slightly less exact (--weights exact, the "
                   "default, keeps them as stored)");
    }
    if (const auto& packed = model->packed(); packed.source_bytes != 0) {
        char line[384];
        std::snprintf(line, sizeof(line),
                      "packed BF16 weights: %llu MiB -> %llu MiB device + %llu MiB pinned host (bf16_p12, %llu escapes) "
                      "in %.0f ms (counts %.0f, allocation %.0f, packing %.0f, freeing the BF16 copies %.0f); %llu MiB "
                      "freed",
                      mib(packed.source_bytes), mib(packed.storage.bytes), mib(packed.host_bytes),
                      static_cast<unsigned long long>(packed.escapes), packed.seconds * 1000.0,
                      packed.phase_seconds[0] * 1000.0, packed.phase_seconds[1] * 1000.0,
                      packed.phase_seconds[2] * 1000.0, packed.phase_seconds[3] * 1000.0,
                      mib(packed.source_bytes - packed.storage.bytes - packed.host_bytes));
        report(options, DiagnosticLevel::Debug, line);
    }
    const std::uint64_t after_weights = vram->query().device_free;

    StartupPhaseScope frontend(options.startup_observer, StartupPhase::FrontendInitialize);
    // The native Parameters allocate their derived operands (the scalars' copies, the parents' 8-bit copies, the fitted
    // head screen, the adapters') after the weights' check above, on a kept Model's start too: the same guard reads their
    // step, so a placement in shared system memory fails the start by name instead of slowing every round (RX-1223).
    guard.begin();
    auto instance = std::make_unique<Qwen4Instance>(std::move(model), options);
    if (const std::uint64_t derived = instance->parameters.derived_device_bytes(); derived != 0) {
        if (const std::uint64_t spilled = guard.end(derived, 0); spilled != 0) {
            throw std::runtime_error(std::to_string(mib(spilled)) + " MiB of the derived weight operands (" +
                                     std::to_string(mib(derived)) +
                                     " MiB: scalars, parent copies, head screen, adapters) were placed in shared system "
                                     "memory by the driver's sysmem fallback: free VRAM and start again (" +
                                     guard.readings(derived) + ")");
        }
    }
    if (shelf_key) {
        instance->shelf     = shelf;
        instance->shelf_key = shelf_key;
    }
    frontend.complete();
    // The VRAM checks above counted the parent copies the plan predicted (LoadPlan::parent_q8_bytes); a difference is
    // a planning defect, which this start reports rather than hides.
    if (instance->parameters.parent_q8_bytes != parent_q8) {
        report(options, DiagnosticLevel::Warning,
               "the VRAM plan counted " + std::to_string(parent_q8) + " bytes of 8-bit parent copies, the load made " +
                   std::to_string(instance->parameters.parent_q8_bytes));
    }
    check_selection_formats(instance->parameters, instance->model->config());
    report_ablate_sidecar(options, instance->model->ablate(), instance->model->info().artifact_id);
    if (const auto* loop = instance->model->loop()) {
        report(options, DiagnosticLevel::Info,
               "loop adapter " + loop->source.string() + ": " + loop->describe() + "; " +
                   std::to_string((loop->device_bytes() + (1U << 20) - 1) >> 20) + " MiB of VRAM");
    }
    if (const auto* lora = instance->model->lora()) {
        const auto* always = instance->model->always_lora();
        report_adapters(options, always != nullptr ? always->source().string() + ": " + always->describe() : std::string{},
                        lora->source().string() + ": " + lora->describe() +
                            (instance->model->loop() != nullptr ? "; on every visit of its layers, before the loop's updates" : ""),
                        instance->parameters.lora_bytes());
    }
    // The chat template's tokens that open and end a user message, and <tool_response>, which marks Flash-Next's tool
    // results (rendered as user messages; models/ablate/turns.h): --dynamic-ablation's gate reads the user messages'
    // ends, and causal scoring offers the hidden states there (ScoreOptions::hidden_states_at_last_user_end).
    {
        const std::string model = instance->model->config().text.architecture_name == "Qwen4MoeForCausalLM"
                                      ? "Qwen4-35B-A3B"
                                      : "Qwen3.8-Flash-Next";
        const auto one = [&](std::string_view text) {
            const std::vector<TokenId> ids = instance->frontend.tokenize_text(text);
            if (ids.size() != 1) {
                throw std::invalid_argument(model + ": the tokenizer does not hold '" + std::string(text) +
                                            "' as one token");
            }
            return ids.front();
        };
        program_options.gate_open_token = one("<|im_start|>");
        program_options.gate_user_token = one("user");
        program_options.gate_end_token  = one("<|im_end|>");
        // Flash-Next's template renders tool results as user messages of <tool_response> blocks, so its tokenizer
        // must hold the token (else every tool result would read as a user turn); Qwen4-35B-A3B's renders role `tool`,
        // where the token is only a further guard.
        if (model == "Qwen3.8-Flash-Next") {
            program_options.gate_tool_token = one("<tool_response>");
        } else {
            const std::vector<TokenId> tool = instance->frontend.tokenize_text("<tool_response>");
            program_options.gate_tool_token = tool.size() == 1 ? tool.front() : TokenId{-1};
        }
    }
    // --dynamic-ablation: the Model's gate.
    if (program_options.ablation_gate != nullptr) {
        const auto& gate               = *instance->model->ablate()->sidecar.gate;
        program_options.ablation_gate  = &gate;
        if (options.purpose != EnginePurpose::Generation) {
            report(options, DiagnosticLevel::Info, "--dynamic-ablation on: causal scoring scores every window on the stock model");
        }
    }
    if (program_options.ablation_gate != nullptr && options.purpose == EnginePurpose::Generation) {
        const auto& gate = *program_options.ablation_gate;
        report_ablation_gate(options, gate);
    }

    program_options.vram_in_use_before_load = before.device_total - std::min(before.device_total, before.device_free);
    // Routed experts that are W4A4 by their checkpoint: under --a16-activations or --a8-activations they run as 16-bit
    // banks, whose decode and verification calls take 16-bit activations (--a8-activations changes prompts only:
    // owner, 2026-12-05); with neither, prompts keep NVIDIA's 4-bit specification and decode keeps it too unless
    // MoeConfig::a16_decode (candidates DP-02, opt-in until measured). The launch says which.
    if (const auto& moe = instance->model->config().text.moe; moe.a4_native && moe.a16_experts) {
        // TEMPORARY (candidates DP-02): under INFERNIX_TMP_A16_DECODE --a8-activations' 8-bit route runs in prompt
        // calls alone (ForwardFastPaths::a8_experts_prompts_only).
        const bool a8_prompts_only = options.a8_activations && temporary_switches::flag("INFERNIX_TMP_A16_DECODE");
        report(options, DiagnosticLevel::Warning,
               std::string(options.a8_activations ? "--a8-activations" : "--a16-activations") +
                   ": this artifact's routed experts are NVIDIA's W4A4 NVFP4, which the checkpoint specifies with "
                   "4-bit activations at NVIDIA's calibrated scales; they now run with " +
                   (options.a8_activations ? "8-bit" : "16-bit") +
                   (a8_prompts_only ? " activations in prompt calls (16-bit in decode and verification)" : " activations") +
                   " instead, which changes the output and reads long prompts more slowly. The default "
                   "4-bit route follows NVIDIA's specification, is faster on prompts and is the recommended "
                   "configuration");
    } else if (moe.a16_decode) {
        report(options, DiagnosticLevel::Info,
               "this artifact's routed experts are NVIDIA's W4A4 NVFP4: prompts run them with the checkpoint's 4-bit "
               "activations, decode and verification with 16-bit activations (W4A16 over the stored multipliers)");
    }
    // --a8-activations: the 8-bit activation routes (applied before the plan), in decode and verification calls and in
    // prefill calls. Every other call keeps its route.
    if (options.a8_activations) {
        // The 8-bit route's CPU-served GGUF misses take a larger team: 24 workers against 16 on the i9-13900K
        // (IQ3_S, DFlash2 auto, the hyper-connection repack on): -3.6 % conv and -3.3 % struct per decode step,
        // 28 no faster (2026-11-01). default_workers still caps it at the process's logical CPUs less four.
        if (a8.ggml_experts) { program_options.cpu_ggml_expert_workers = 24; }
        // Its resident pass is the critical leg of most layers, so the side streams (staging, shared expert, split)
        // yield to it: their least priority against the default's greatest, -1.2 % conv and -1.9 % struct per decode
        // step (IQ3_S, DFlash2 auto, 2026-11-01; the default route measured the greatest faster on 2026-10-29), and
        // the shared expert runs beside the router and the plan, a nearly idle device, rather than beside the
        // resident pass: a further -0.7 % conv and -0.5 % struct.
        if (a8.ggml_experts) {
            program_options.side_streams_least_priority = true;
            program_options.shared_expert_early         = true;
        }
        report(options, DiagnosticLevel::Info,
               std::string(requested.a8_activations
                               ? "--a8-activations (approximate): "
                               : "8-bit activations (approximate; this artifact's default, --a16-activations keeps "
                                 "the 16-bit class): ") +
                   a8.describe() +
                   (instance->parameters.hc_q8_repacked > 0
                        ? "; the " + std::to_string(instance->parameters.hc_q8_repacked) +
                              " hyper-connection matrices repacked to 8-bit weights at load"
                        : std::string()) +
                   parent_q8_note(instance->parameters, a8.qsa_parent_q8) + "; every other call keeps its route");
    }
    // --expert-a4-activations on Qwen4-35B-A3B: the dense projections' 8-bit prompt routes (applied before the plan).
    if (a4_dense.any()) {
        report(options, DiagnosticLevel::Info,
               "--expert-a4-activations (approximate): prompt calls run the routed experts W4A4 and the wide Q8 "
               "dense projections and hyper-connection mixers on 8-bit activations (int8 codes per 32 values, as "
               "--a8-activations)" + parent_q8_note(instance->parameters, false) + "; decode and verification stay 16-bit");
    }
    // Every default route forks the shared expert at the layer's input (after the routed experts' early encoding,
    // where the call has one), and the routes with NVFP4 W4A16 experts (FP4-Local, Huihui, recipe C) also put the side
    // streams at the least priority. Same bits; BF16 KV, the same rounds and tokens in every arm, every rep or pair
    // ahead. FP4-Local (candidates IN-06, three rotated reps, 2026-11-04): both, conv 129.04 -> 129.99 tok/s (+0.7 %),
    // the struct fixture 431.21 -> 437.04 (+1.4 %), after a 16K prompt 227.65 -> 230.18 (+1.1 %); the least priority
    // alone -0.2 / +0.6 / +0.4 %, the early fork alone +0.8 / +0.6 / +0.4 %. The others (candidates XB-03, 2026-11-05):
    // recipe C both conv 137.03 -> 138.46 (+1.0 %), struct 420.30 -> 423.37 (+0.7 %), the fork alone +0.4 / -0.1 %;
    // Dense8 the fork conv 127.40 -> 131.96 (+3.6 %), struct 412.51 -> 416.05 (+0.9 %), the least priority adding
    // nothing (131.87, 416.33); IQ3_S the fork conv 120.61 -> 121.27, struct 397.85 -> 399.66 (+0.5 % each, four
    // pairs); recipe A struct 299.62 -> 300.11 (+0.2 %, four pairs); the FP8 import struct 62.76 -> 63.29 (+0.8 %,
    // four pairs). The greatest priority stays where the least was not measured faster (IQ3_S's default measured the
    // greatest faster on 2026-10-29).
    // The reproducible route takes the same fork (candidates YK-11): it moves the shared expert's work to a side
    // stream and changes neither half's arithmetic, so the route's bits stay. Measured against the unforked route
    // (2026-11-08, FP4-Local --reproducible, DFlash2 and n-gram auto, BF16 KV, three ABBA blocks of fresh processes,
    // the same tokens): conv 207.2 -> 209.3 tok/s (0.7-1.4 % in each block), struct 481.5 -> 485.4 (0.7-0.9 %); the
    // reproducible ids byte-equal, DFlash2 and plain. The lossless route keeps its own kernels unforked.
    // --a8-activations forks too. Where it has no decode or verification activation route (Qwen4-35B-A3B's, whose
    // decode reads only the attention parents' 8-bit weight copies, qsa_parent_q8), unforked, Qwen4-35B-A3B Dense8
    // decoded 327.1-327.6 tok/s plain against the default's 339.6-339.7, its shared expert waiting for the route and
    // then sharing the device with the routed experts (85 -> 224 us a token; node traces, RTX 5090, 2026-12-11). Where
    // it has one (Flash-Next's 8-bit decode routes) the fork was left out by policy only (candidates MR-05); forked,
    // Flash-Next decoded faster (DFlash2 at 7 drafts, 2,048 + 128 tokens, A B B A, 2026-12-13): Dense8 114.14 ->
    // 116.21 tok/s (+1.8 %, halves +2.0 / +1.7 %), FP4-Local 137.03 -> 139.72 (+2.0 %, halves +2.5 / +1.4 %).
    if (const auto& text = instance->model->config().text; !options.lossless) {
        program_options.shared_expert_early         = true;
        program_options.side_streams_least_priority = text.moe.a16_experts && text.expert_format == QType::NVFP4_MUL;
    }

    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    instance->program =
        std::make_unique<models::qwen4::Program>(instance->parameters, device, std::move(program_options));
    // The VRAM checks, --max-context auto and Engine::plan sized the Program with device_plan; a Program that plans
    // other allocations or graphs (options set after the plan) is a planning defect, which this start reports.
    if (const auto& made = instance->program->device_plan();
        made.fixed_bytes() != device_plan.fixed_bytes() || made.graph_bound != device_plan.graph_bound) {
        report(options, DiagnosticLevel::Warning,
               "the VRAM plan counted " + std::to_string(device_plan.fixed_bytes()) + " bytes of Program allocations and " +
                   std::to_string(device_plan.graph_bound) + " graphs, the Program plans " +
                   std::to_string(made.fixed_bytes()) + " and " + std::to_string(made.graph_bound));
    }
    if (options.ram_resize) { instance->program->start_ram_resize(options.ram_free_bytes, prefix_auto); }
    // --kv-capacity auto on resident experts: every allocation of the start made and its graphs captured, the KV pool
    // takes what they left of the graph reserve.
    std::uint64_t kv_added_bytes = 0;
    if (const std::optional<models::qwen4::KvTopUp> top_up = instance->program->top_up_kv()) {
        kv_added_bytes = top_up->added_bytes;
        const MemorySummary graphs = instance->program->memory_summary();
        report(options, DiagnosticLevel::Info,
               "--kv-capacity auto: the KV pool grew from " + std::to_string(top_up->floor_pages * kPagedKVPageSize) +
                   " to " + std::to_string(top_up->pages * kPagedKVPageSize) + " tokens (+" +
                   std::to_string(mib(top_up->added_bytes)) + " MiB) after the startup CUDA graphs took " +
                   std::to_string(mib(graphs.cuda_graph_measured_bytes)) + " MiB of their " +
                   std::to_string(mib(expert_offload::internal_reserve(device_plan.graph_bound, expert_offload::graph_executable_bytes(), false))) +
                   " MiB reserve; " + std::to_string(mib(top_up->allowance)) + " MiB stay free for the graphs not yet "
                   "captured and the driver, beside the " + std::to_string(mib(top_up->headroom)) + " MiB headroom" +
                   (top_up->refused ? " (the device refused part of the growth)" : ""));
    }
    const auto& sizing = instance->program->vram_sizing();
    const std::uint64_t frames_bytes =
        static_cast<std::uint64_t>(sizing.frames) * device_plan.expert_frame_bytes;
    const VramSnapshot after          = vram->query();
    const std::uint64_t after_startup = after.device_free;
    {
        // The forecast Engine::plan and the checks above made (start_device_bytes, from the free VRAM before loading)
        // against the reading the Program sized its expert frames from (resident experts: the reading now with what
        // the startup capture of its CUDA graphs took, which the graph allowance counts): a difference is device memory
        // the forecast does not count, or another program's that came or went.
        const std::uint64_t used     = start_device_bytes(beside, device_plan);
        const std::uint64_t forecast = before.device_free > used ? before.device_free - used : 0;
        const std::uint64_t reading =
            resident_experts ? after.device_free + instance->program->memory_summary().cuda_graph_measured_bytes + kv_added_bytes
                             : sizing.snapshot.device_free;
        report(options, DiagnosticLevel::Debug,
               "VRAM forecast: " + std::to_string(forecast) + " bytes free once the Program's allocations are made, " +
                   std::to_string(reading) + " read (" +
                   (reading >= forecast ? "+" + std::to_string(reading - forecast) : "-" + std::to_string(forecast - reading)) +
                   ")");
    }
    {
        const char* display = before.display == DisplayState::Headless   ? "no display"
                              : before.display == DisplayState::Attached ? "display attached"
                                                                         : "display unknown";
        // --vram-past-budget: the allowance already counted as free.
        const std::string past = before.budget_allowance == 0
                                     ? std::string()
                                     : " (" + std::to_string(mib(before.budget_allowance)) + " MiB past the OS budget)";
        // NVML's device-wide figures, which see other processes' memory where the budget does not (issue #68).
        const std::string physical =
            before.physical_used == 0 && after.physical_free == 0
                ? std::string()
                : "; every process used " + std::to_string(mib(before.physical_used)) + " MiB before loading and " +
                      std::to_string(mib(after.physical_free)) + " MiB is free after startup (NVML)";
        char line[832];
        std::snprintf(line, sizeof(line),
                      "VRAM ledger: %llu MiB card, %s, %llu in use before loading%s; %s; reserve %llu (%u graphs); "
                      "headroom %llu (%s); expert frames %u (%.2f GiB); %llu free after startup%s",
                      mib(before.device_total), display, mib(before.device_total - before.device_free), past.c_str(),
                      device_contributors(dense, device_plan).c_str(), mib(sizing.reserve), device_plan.graph_bound,
                      mib(sizing.headroom), options.vram_headroom_bytes ? "set" : "auto", sizing.frames,
                      static_cast<double>(frames_bytes) / static_cast<double>(1ULL << 30), mib(after_startup),
                      physical.c_str());
        report(options, DiagnosticLevel::Debug, line);
        const double gib = static_cast<double>(1ULL << 30);
        char summary[320];
        if (resident_experts) {
            std::snprintf(summary, sizeof(summary),
                          "VRAM: model %.2f GiB (every routed expert resident), KV cache %.2f GiB",
                          static_cast<double>(dense) / gib, static_cast<double>(device_plan.kv + kv_added_bytes) / gib);
        } else if (device_plan.kv_max > device_plan.kv) {
            std::snprintf(summary, sizeof(summary),
                          "VRAM: model %.2f GiB, KV cache %.2f GiB (grows to %.2f GiB as contexts lengthen, taking room "
                          "from the expert cache), expert cache %u experts (%.1f GiB)",
                          static_cast<double>(dense) / gib, static_cast<double>(device_plan.kv) / gib,
                          static_cast<double>(device_plan.kv_max) / gib, sizing.frames,
                          static_cast<double>(frames_bytes) / gib);
        } else {
            std::snprintf(summary, sizeof(summary), "VRAM: model %.2f GiB, KV cache %.2f GiB, expert cache %u experts (%.1f GiB)",
                          static_cast<double>(dense) / gib, static_cast<double>(device_plan.kv) / gib, sizing.frames,
                          static_cast<double>(frames_bytes) / gib);
        }
        report(options, DiagnosticLevel::Info, summary);
    }
    const MemorySummary memory = instance->program->memory_summary();
    auto& resolution                         = instance->kv_capacity_resolution;
    resolution.mode                          = options.kv_capacity.mode;
    resolution.main_page_groups              = memory.kv_capacity_page_groups;
    resolution.maximum_main_page_groups      = memory.kv_capacity_max_page_groups;
    resolution.resolved_tokens               = memory.kv_capacity;
    resolution.runtime_reservation_bytes     = device_plan.fixed_bytes() + frames_bytes + kv_added_bytes;
    resolution.available_after_weights_bytes = after_weights;
    resolution.available_after_startup_bytes = after_startup;
    resolution.automatic_headroom_bytes      = sizing.headroom;
    resolution.planned_slack_bytes =
        after_weights > resolution.runtime_reservation_bytes ? after_weights - resolution.runtime_reservation_bytes : 0;
    LoadSummary::PrefixCacheRestore restore;
    if (const std::filesystem::path& file = options.context_cache.hybrid.persistent_file;
        options.context_cache.enabled && !file.empty()) {
        // Saved states depend on the n-gram rows (another volume's differ from the artifact's table)
        // and on the routed experts' activation precision (--expert-a4-activations).
        std::string signature = "qwen4_exp;ngram=" + std::to_string(static_cast<int>(table.format)) + ":";
        append_hex(signature, table.volume_id);
        if (table.fp8_scale) { signature += ";scale=" + std::to_string(*table.fp8_scale); }
        if (table.nvfp4_scale) { signature += ";multiplier=" + std::to_string(*table.nvfp4_scale); }
        signature += instance->model->config().text.moe.a16_experts ? ";experts=a16" : ";experts=a4";
        // W4A4 banks' decode on 16-bit activations (MoeConfig::a16_decode) changes the state decode writes.
        if (instance->model->config().text.moe.a16_decode) { signature += ";decode_experts=a16"; }
        // The 16-bit experts' prompt arithmetic (Qwen4-35B-A3B NVFP4: two A4 terms under --a8-activations, Dense8's
        // default, expert-a4-residual-3's three under --a16-activations and by default on the bit-exact artifact, the
        // BF16 prompt route without expert-a4-residual-3, the exact limbs under --reproducible; its FP8
        // import's block-FP8 experts on expert-fp8-pair's two MXFP8 terms by default, one under --a8-activations, the
        // exact limbs under --reproducible; elsewhere --a8-activations' 8-bit tiles; W4A4 under
        // --expert-a4-activations, MoeConfig::a4_prompts): prompt-computed state differs between them.
        const auto& routes = program_options.fast_paths;
        const bool a4_prompts = instance->model->config().text.moe.a4_prompts;
        signature += a4_prompts                    ? ";prompt_experts=w4a4"
                     : routes.a8_experts_wide || routes.fp8_a8_experts_wide ? ";prompt_experts=a8"
                     : routes.expert_fp8_2h1       ? ";prompt_experts=fp8pair2h1"
                     : routes.expert_fp8_pair      ? ";prompt_experts=fp8pair"
                     : routes.expert_a4_terms != 0 ? ";prompt_experts=a4r" + std::to_string(routes.expert_a4_terms) +
                                                         (routes.expert_a4_h_terms != routes.expert_a4_terms
                                                              ? "h" + std::to_string(routes.expert_a4_h_terms)
                                                              : std::string())
                     : routes.expert_b16_prompt    ? ";prompt_experts=b16"
                                                   : ";prompt_experts=a16";
        // The Q8 dense projections' prompt arithmetic (Qwen4-35B-A3B Dense8): q8-dual-int8's two int8 limbs or
        // --a8-activations' one change prompt-computed state against the exact route.
        signature += ops::has_route(routes.prefill_routes, ops::LinearRoutes::Q8Int8)       ? ";prompt_dense=q8i8"
                     : ops::has_route(routes.prefill_routes, ops::LinearRoutes::Q8DualInt8) ? ";prompt_dense=q8dual"
                                                                                             : ";prompt_dense=exact";
        if (!instance->model->dense8().parents.empty()) { signature += ";weights=dense8"; }
        // The grid this Program's resumes sit on: 1 with free cache resume, else the prefill chunk it fitted to its
        // expert cache at this launch (EngineOptions::prefill_chunk is only the request). A file saved under another
        // grid holds taps whose state came from calls of another width, which this launch's cold prefill would not
        // compute, so on the reproducible route a resume from them would make the output depend on the file.
        signature += ";grid=" + std::to_string(instance->program->hybrid_resume_grid());
        // A DFlash2 drafter's ring rides in every snapshot: it belongs to that companion artifact.
        append_draft_signature(signature, instance->model->info().draft_artifact_id);
        const runtime::prefix_cache::PersistResult loaded = instance->program->attach_prefix_cache_file(
            file, hybrid_cache_fingerprint(options, signature, device.props),
            options.startup_observer);
        restore = restore_summary(loaded);
    }
    program.complete();

    const auto& stats = instance->model->storage_stats();
    const auto& text  = instance->model->config().text;
    LoadSummary summary;
    summary.architecture         = text.architecture_name;
    summary.dynamic_ablation     = options.dynamic_ablation;
    summary.draft_head_screen    = instance->parameters.draft_head.screen.has_value();
    summary.model_name           = instance->model->info().name;
    if (const auto* ablate = instance->model->ablate()) {
        summary.ablate_sidecar = ablate->path.string() + ": " + ablate->describe();
    }
    if (const auto* loop = instance->model->loop()) {
        summary.loop_adapter = loop->source.string() + ": " + loop->describe();
    }
    if (const auto* lora = instance->model->lora()) {
        const auto* always = instance->model->always_lora();
        name_adapters(options, always != nullptr ? always->source().string() + ": " + always->describe() : std::string{}, lora->source().string() + ": " + lora->describe(), summary);
    }
    fill_load_stats(summary, stats, reused, start, instance->model->draft_storage_stats());
    summary.weight_formats       = {"bf16", "fp32", "nvfp4_mul"};
    if (conversion) {
        summary.weight_formats.push_back("q8_g32_fp16");
        summary.weights_converted_at_load = std::move(conversion);
    }
    summary.prefix_cache         = std::move(restore);
    summary.fast_path_configuration = models::qwen4::describe(fast.configuration);
    for (const FastPath path : fast.paths) { summary.fast_paths.emplace_back(fast_path_name(path)); }
    summary.fast_paths_disabled = !options.fast_paths;
    for (const FastPath path : kFastPaths) {
        if (models::qwen4::fast_path_applies(path, fast.configuration, options)) {
            summary.fast_paths_applicable.emplace_back(fast_path_name(path));
        }
    }
    // Tail skip makes the output depend on which experts the cache holds; the 8-bit routes' arithmetic
    // depends on the call's width.
    summary.request_invariant =
        fast.request_invariant() && options.expert_tail_skip == 0 && !options.a8_activations;
    const models::qwen4::ExpertRamFill fill = instance->program->expert_ram_fill();
    summary.expert_ram_records_read = fill.read;
    summary.expert_ram_records_kept = fill.kept;

    // n_vocab is the tokenizer's public domain, not the head's padded rows: the SDK and Serve guards read it (RX-1115).
    ModelMetadata metadata  = base_metadata(instance->model->info().name, instance->model->resources().public_token_count,
                                            text.hidden_size, text.max_position_embeddings);
    // Every distinct weight parent once, the routed experts included whatever their residency (RX-1118); a DFlash2
    // companion's weights are another artifact's.
    add_weight_totals(metadata, instance->model->weight_data(), instance->model->draft_storage_stats() != nullptr);

    EngineOptions resolved = options;
    if (prefix_auto) { resolved.context_cache.host_capacity_bytes = prefix_bytes; }
    resolved.context_cache.host_growth_capacity_bytes.reset();
    if (prefix_growth > prefix_bytes) { resolved.context_cache.host_growth_capacity_bytes = prefix_growth; }
    return {std::move(instance), std::move(summary), std::move(metadata), std::move(resolved)};
}

} // namespace infernix::runtime
