#pragma once

#include "artifact/reader.h"
#include "models/qwen3_5/model.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/program/planning/fast_paths.h"
#include "models/qwen3_5/program/runtime_types.h"
#include "models/registry.h"
#include "infernix/option_table.h"
#include "runtime/engine/context_cache/context_cost.h"
#include "runtime/engine/kv_capacity.h"
#include "runtime/engine/model_shelf.h"
#include "runtime/prefix_cache/cost.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <vector>

namespace infernix::runtime {

// Validates the options and resolves every default; the hybrid prefix cache's Host tier, Device
// snapshot slots and tap budget depend on the model architecture.
// Everything the bytes of a persisted hybrid Host tier depend on besides its geometry (which the
// file records itself); a different value makes a saved file meaningless. `device` is the GPU the
// Engine runs on: kernels choose their splits by its SM count.
[[nodiscard]] std::string hybrid_cache_fingerprint(const EngineOptions& options, const std::string& signature,
                                                   const cudaDeviceProp& device, std::string_view ablation = {});

// The prefix cache's cost model from the resolved machine coefficients (a fitted zero is used as a zero).
[[nodiscard]] prefix_cache::CacheCostModel hybrid_cache_cost(const ContextMachineCostModel& model);

// What the automatic drafting head (ProposalHead::Auto) reads from a Qwen-family artifact.
struct ArtifactHeads {
    bool proposal         = false; // a proposal head (tools.convert --proposal)
    bool proposal_indexed = false; // ... over the most frequent tokens' indices (Qwen4's --lm-head-draft needs it)
    bool screened_target  = false; // a 5,120-wide FP8 or NVFP4 output head, which DFlash2 screens (RV-41)
    bool flash_next       = false; // a Qwen4ExpForCausalLM artifact (Qwen3.8-Flash-Next: routed experts offloaded)
};
[[nodiscard]] ArtifactHeads artifact_heads(const artifact::Reader& reader);

// `offloaded_experts`: a Qwen3.5 artifact whose MoE layers offload their routed experts
// (artifact_offloads_experts), whose defaults follow Qwen3.8-Flash-Next's. `heads` resolves ProposalHead::Auto
// (types.h): the Engine passes the artifact's (artifact_heads); a caller without an artifact gets the full head.
[[nodiscard]] EngineOptions normalize_engine_options(
    EngineOptions options, models::Architecture architecture = models::Architecture::Qwen3_5,
    bool offloaded_experts = false, const ArtifactHeads& heads = {});

// Whether a Qwen3.5 artifact stores its routed experts as offloaded banks (Qwen3.5-122B-A10B,
// docs/maintainer/qwen3_5-122b-offload-design.md).
[[nodiscard]] bool artifact_offloads_experts(const artifact::Reader& reader);

// The drafter components an artifact bundles (Qwen3.8-Flash-Next's DFlash2 drafter is a companion
// artifact, SpeculativeOptions::draft_model).
[[nodiscard]] models::qwen3_5::BundledDrafters artifact_drafters(const artifact::Reader& reader);

// --spec auto (SpeculativeOptions::backend_auto; the CLI's and the server's default): sets the backend to the
// drafter measured fastest among those the artifact can run (Qwen3.8-Flash-Next: DFlash2 with a draft_model, or
// with the one companion in `dflash2_companions` (dflash2_companions_beside), else MTP; the Qwen3.5 family:
// models::qwen3_5::auto_speculative_backend), or turns speculation off without one and on the lossless route,
// and reports the choice. The Engine runs it before normalize_engine_options, which refuses an unresolved auto;
// a CausalScoring Engine leaves it to normalize_engine_options, which drops speculation.
void resolve_auto_speculative_backend(EngineOptions& options, models::Architecture architecture,
                                      bool offloaded_experts, const models::qwen3_5::BundledDrafters& drafters,
                                      const std::vector<std::filesystem::path>& dflash2_companions = {},
                                      bool dspine2_draft_model = false);

struct ModelInstance {
    using ModelContract = models::qwen3_5::RuntimeTypes;

    std::unique_ptr<models::qwen3_5::Model> model;
    const models::qwen3_5::execution::Parameters parameters;
    models::qwen3_5::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    std::uint32_t capacity;
    std::unique_ptr<models::qwen3_5::Program> program;
    // A start of a resident model on an EngineHost: the host's shelf, to which the instance gives its Model back when
    // it ends (after its Program), and the Model's key there.
    std::shared_ptr<ModelShelf> shelf;
    std::optional<ModelKey> shelf_key;

    ModelInstance(std::unique_ptr<models::qwen3_5::Model> model, const EngineOptions& options);
    // --max-context auto resolved its context at startup (before the Program exists): the frontend and the
    // capacity take it.
    void resize_context(const EngineOptions& options);
    ~ModelInstance();
    ModelInstance(const ModelInstance&)            = delete;
    ModelInstance& operator=(const ModelInstance&) = delete;
};

struct ConstructedModel {
    std::unique_ptr<ModelInstance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
};

// The option checks that need no artifact (shared by every architecture, and the Qwen3.5-only
// pairing of --vram-headroom-mib with automatic KV capacity unless the artifact offloads its
// experts); the Engine runs them before it opens the artifact.
// The checks every start makes whatever the model (an artifact named .infernix or .ninfer, a context, the KV capacity
// form, the lane and queue bounds, the prefix cache's periodic save, the media pipeline's bounds, and the lossless
// route's exclusions): validate_engine_options's first part, and Inkling 2's normalization's (CU-04).
void validate_common_engine_options(const EngineOptions& options, bool mistral5 = false);
// The option table's model kinds a start of `architecture` can tell (infernix/option_table.h).
[[nodiscard]] OptionModels option_models_of(models::Architecture architecture, bool offloaded_experts) noexcept;
void validate_engine_options(const EngineOptions& options, models::Architecture architecture,
                             bool offloaded_experts = false);

// With `plan` (Engine::plan) the construction stops before the Program: the weights are bound
// plan-only (models::qwen3_5::plan_model), the capacity curve is resolved against the free memory
// less the weights, and the sizing lands in *plan; the result is then empty. A start's memory
// refusals become EnginePlan::fits false; anything else throws as a start would. With `shelf` (a start on an
// EngineHost) a resident model's start (no offloaded experts, vision ladder, loop adapter or MTP expert pool) takes the
// Model the shelf kept for its weights instead of loading it, and its instance gives its Model back when it ends; any
// start frees a kept Model of other weights before it reads the free memory.
[[nodiscard]] ConstructedModel construct_model(EngineOptions& options, DeviceContext& device,
                                               EnginePlan* plan                         = nullptr,
                                               const std::shared_ptr<ModelShelf>& shelf = nullptr);

} // namespace infernix::runtime
