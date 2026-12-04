#pragma once

// The Qwen4Exp (Qwen3.8-Flash-Next) model instance behind the public Engine: its resident model,
// native parameters, the Qwen3.5 frontend it shares the tokenizer and chat template with, and its
// Program. The Engine drives it with the common EngineCore over the HybridResourceManager.

#include "artifact/reader.h"
#include "models/qwen4_exp/execution/parameters.h"
#include "models/qwen4_exp/model.h"
#include "models/qwen4_exp/program/program.h"
#include "infernix/types.h"
#include "runtime/contract/resources.h"

#include <filesystem>
#include <memory>
#include <vector>

namespace infernix {
struct DeviceContext;
}

namespace infernix::runtime::expert_offload {
class HostSlotPool;
}

namespace infernix::runtime {

struct Qwen4ExpInstance {
    using ModelContract = models::qwen4_exp::RuntimeTypes;

    std::unique_ptr<models::qwen4_exp::Model> model;
    const models::qwen4_exp::execution::Parameters parameters;
    models::qwen4_exp::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    const std::uint32_t capacity;
    std::unique_ptr<models::qwen4_exp::Program> program;

    Qwen4ExpInstance(std::unique_ptr<models::qwen4_exp::Model> model, const EngineOptions& options);
    ~Qwen4ExpInstance();
    Qwen4ExpInstance(const Qwen4ExpInstance&)            = delete;
    Qwen4ExpInstance& operator=(const Qwen4ExpInstance&) = delete;
};

struct ConstructedQwen4Exp {
    std::unique_ptr<Qwen4ExpInstance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
    EngineOptions options;
};

// True when the artifact's text component is Qwen4ExpForCausalLM or Qwen4MoeForCausalLM (one implementation).
[[nodiscard]] bool artifact_is_qwen4_exp(const artifact::Reader& reader);

// The DFlash2 companion artifacts beside a Qwen3.8-Flash-Next artifact: the .infernix and .ninfer entries in
// its folder whose one component is a DFlash2 drafter converted for it, by file name (--spec auto takes one
// found alone).
[[nodiscard]] std::vector<std::filesystem::path> dflash2_companions_beside(const std::filesystem::path& artifact_path,
                                                                           const artifact::Directory& target);

// With `plan` (Engine::plan) the construction stops at its VRAM check, before any weight is read:
// the RAM plan and the device plan land in *plan, the chat template is compiled as the start's frontend
// compiles it, and the result is empty. A start's memory refusals become EnginePlan::fits false; anything
// else throws as a start would (the fast paths' and --a8-activations' refusals among them, which both make
// from the stored formats before any weight is read).
// With `slot_pool` (an EngineHost's) the RAM plan counts its idle page-locked chunks as free and pinnable, and the
// SSD expert tier takes them and the records they hold (ProgramOptions::expert_slot_pool); a start with every
// expert in the model's own pinned banks releases them before the weights are read.
[[nodiscard]] ConstructedQwen4Exp construct_qwen4_exp(const EngineOptions& options, DeviceContext& device,
                                                      EnginePlan* plan = nullptr,
                                                      std::shared_ptr<expert_offload::HostSlotPool> slot_pool = nullptr);

} // namespace infernix::runtime
