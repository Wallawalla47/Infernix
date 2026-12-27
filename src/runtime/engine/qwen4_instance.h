#pragma once

// The Qwen4 (Qwen3.8-Flash-Next) model instance behind the public Engine: its resident model,
// native parameters, the Qwen3.5 frontend it shares the tokenizer and chat template with, and its
// Program. The Engine drives it with the common EngineCore over the HybridResourceManager.

#include "artifact/reader.h"
#include "models/qwen4/execution/parameters.h"
#include "models/qwen4/model.h"
#include "models/qwen4/program/program.h"
#include "infernix/types/memory.h"
#include "infernix/types/options.h"
#include "infernix/types/stats.h"
#include "runtime/contract/resources.h"
#include "runtime/engine/model_shelf.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace infernix {
struct DeviceContext;
}

namespace infernix::runtime::expert_offload {
class HostSlotPool;
}

namespace infernix::runtime {

struct Qwen4Instance {
    using ModelContract = models::qwen4::RuntimeTypes;

    std::unique_ptr<models::qwen4::Model> model;
    const models::qwen4::execution::Parameters parameters;
    models::qwen4::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    const std::uint32_t capacity;
    std::unique_ptr<models::qwen4::Program> program;
    // A start on an EngineHost: the host's shelf, to which the instance gives its Model back when it ends (after its
    // Program), and the key it is kept under.
    std::shared_ptr<ModelShelf> shelf;
    std::optional<ModelKey> shelf_key;

    Qwen4Instance(std::unique_ptr<models::qwen4::Model> model, const EngineOptions& options);
    ~Qwen4Instance();
    Qwen4Instance(const Qwen4Instance&)            = delete;
    Qwen4Instance& operator=(const Qwen4Instance&) = delete;
};

struct ConstructedQwen4 {
    std::unique_ptr<Qwen4Instance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
    EngineOptions options;
};

// True when the artifact's text component is Qwen4ExpForCausalLM or Qwen4MoeForCausalLM (one implementation).
[[nodiscard]] bool artifact_is_qwen4(const artifact::Reader& reader);

// The DFlash2 companion artifacts beside a Qwen3.8-Flash-Next artifact: the .infernix and .ninfer entries in
// its folder whose one component is a DFlash2 drafter converted for it, by file name (--spec auto takes one
// found alone).
[[nodiscard]] std::vector<std::filesystem::path> dflash2_companions_beside(const std::filesystem::path& artifact_path,
                                                                           const artifact::Directory& target);

// Where a start may keep the routed experts of a Qwen4 artifact.
enum class ResidentExperts : std::uint8_t {
    WithRoom,   // in VRAM where the card's size allows it, unless --max-context auto would find room for fewer than kResidentLeastContext tokens
    AnyContext, // the same however small that context: the offloaded route does not start either
    Never,      // in RAM
};

// `head_copy`: the output head gets its 5-bit copy where the experts stay in VRAM (ops/certified_head.h: speed alone); a start that does not fit with it tries
// again without. With `plan` (Engine::plan) the construction stops at its VRAM check, before any weight is read:
// the RAM plan and the device plan land in *plan, the chat template is compiled as the start's frontend
// compiles it, and the result is empty. A start's memory refusals become EnginePlan::fits false; anything
// else throws as a start would (the fast paths' and --a8-activations' refusals among them, which both make
// from the stored formats before any weight is read).
// With `slot_pool` (an EngineHost's) the RAM plan counts its idle page-locked chunks as free and pinnable, and the
// SSD expert tier takes them and the records they hold (ProgramOptions::expert_slot_pool); a start with every
// expert in the model's own pinned banks releases them before the weights are read.
// With `shelf` (an EngineHost's, model_shelf.h) the start plans with a Model the shelf kept for its weights counted as
// free memory, takes it when the plan chose its experts' placement too instead of loading the artifact, and its
// instance gives its Model back when it ends (a Model with a loop adapter is not kept); any other kept Model is freed
// before the start reads the free memory.
// A start, and a plan, whose resident route does not fit the free memory refuses with ResidentExpertsRefused before any
// weight is read; the Engine then starts or plans again with them offloaded (RX-1076), after offload_resident_options.
[[nodiscard]] ConstructedQwen4 construct_qwen4(const EngineOptions& options, DeviceContext& device,
                                                      EnginePlan* plan = nullptr,
                                                      std::shared_ptr<expert_offload::HostSlotPool> slot_pool = nullptr,
                                                      const std::shared_ptr<ModelShelf>& shelf = nullptr,
                                                      ResidentExperts experts = ResidentExperts::WithRoom, bool head_copy = true);

// The default prefill chunk with resident experts (EngineOptions::prefill_chunk 0).
inline constexpr std::uint32_t kResidentPrefillChunk = 4096;

// The least context --max-context auto takes beside resident experts: a coding agent's instructions and tools alone hold 15,000 to
// 30,000 tokens. With other programs on the card the KV cache could be left a tenth of that, and a start that answered no such
// request came up without a word (IC-122).
inline constexpr std::uint32_t kResidentLeastContext = 32768;

// The automatic resident placement chose a route the free memory does not hold (RX-1076), or with `runs` one that starts, with less
// context than kResidentLeastContext.
struct ResidentExpertsRefused : std::runtime_error {
    explicit ResidentExpertsRefused(const std::string& what, bool resident_runs = false) : std::runtime_error(what), runs(resident_runs) {}
    bool runs = false;
};

// The context --max-context auto becomes when the experts go to RAM after all: offloaded experts have no automatic one,
// as their expert cache takes what the KV cache leaves (kMaxContextAutoOffloaded). The launcher's own default for them.
inline constexpr std::uint32_t kOffloadedContext = 262144;

// Rewrites a resident start's options for the offloaded route that takes its place (ResidentExpertsRefused). What it
// changed that a user would notice, as the end of a sentence, or nothing.
[[nodiscard]] std::string offload_resident_options(EngineOptions& options);

} // namespace infernix::runtime
