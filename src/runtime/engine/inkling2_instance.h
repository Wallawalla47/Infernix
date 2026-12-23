#pragma once

// The Inkling 2 (Inkling2LoopForCausalLM) model instance behind the public Engine: its resident model, native
// parameters, its own frontend and its Program. The Engine drives it with the common EngineCore.

#include "artifact/reader.h"
#include "core/vram_budget.h"
#include "infernix/types/memory.h"
#include "infernix/types/options.h"
#include "infernix/types/stats.h"
#include "models/inkling2/execution/parameters.h"
#include "models/inkling2/frontend/frontend.h"
#include "models/inkling2/model.h"
#include "models/inkling2/program/program.h"
#include "runtime/engine/kv_capacity.h"
#include "runtime/engine/model_shelf.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <vector>

namespace infernix {
struct DeviceContext;
}

namespace infernix::runtime {

struct Inkling2Instance {
    using ModelContract = models::inkling2::RuntimeTypes;

    std::unique_ptr<models::inkling2::Model> model;
    const models::inkling2::Parameters parameters;
    models::inkling2::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    const std::uint32_t capacity;
    std::unique_ptr<models::inkling2::Program> program;
    // A start on an EngineHost: the host's shelf, to which the instance gives its Model back when it ends (after its
    // Program), and the Model's key there.
    std::shared_ptr<ModelShelf> shelf;
    std::optional<ModelKey> shelf_key;

    // `source` is taken only once the Parameters and the Frontend (built with `chat_template` when
    // options.chat_template_path names an override, else the bundled one) are made: a construction that throws leaves
    // the Model with the caller, which gives it back to its shelf (DR RX-995, RX-1011).
    Inkling2Instance(std::unique_ptr<models::inkling2::Model>& source, const EngineOptions& options,
                     const std::string& chat_template);
    ~Inkling2Instance();
    Inkling2Instance(const Inkling2Instance&)            = delete;
    Inkling2Instance& operator=(const Inkling2Instance&) = delete;
};

struct ConstructedInkling2 {
    std::unique_ptr<Inkling2Instance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
    EngineOptions options;
};

// What a start's KV pool, the Program's other buffers and the headroom must fit in, read from `vram` (`retry`: the
// startup retry's extra headroom): the value the pool is sized in, kv_sizing_bytes less the adapters. An automatic
// pool sized to it always fits; it is not free_device_bytes, against which a start whose OS budget was below free
// device memory refused its own automatic pool (the headroom comes off free device memory, the budget margin off the
// budget). For an explicit capacity the two are the same value.
[[nodiscard]] std::uint64_t inkling2_kv_fit_bytes(const VramSnapshot& vram, bool automatic, std::uint64_t headroom,
                                                  std::uint64_t retry, std::uint64_t adapter_bytes);

// True when the artifact's text component is Inkling2LoopForCausalLM.
[[nodiscard]] bool artifact_is_inkling2(const artifact::Reader& reader);
// True when the artifact bundles the DSpark drafter (its dspark component).
[[nodiscard]] bool artifact_has_inkling2_drafter(const artifact::Reader& reader);
// The DFlash2 companion artifacts of this Inkling 2 model in its folder (.infernix / .ninfer files whose dflash2
// component targets it), sorted.
[[nodiscard]] std::vector<std::filesystem::path> inkling2_dflash2_companions_beside(const std::filesystem::path& artifact_path,
                                                                                   const artifact::Directory& target);

// The options this slice runs (models/inkling2/program/program.h): the n-gram archive off; refuses what it cannot run.
// --spec auto (generation, not --lossless) drafts with the DFlash2 companion --draft-model names, else the bundled
// DSpark drafter when `bundled_drafter`, else the one of `dflash2_companions`. ProposalHead::Auto shortlists the drafts
// (the proposal head) when the artifact stores its token `ranking` and a drafter runs, else keeps the full head.
[[nodiscard]] EngineOptions normalize_inkling2_options(EngineOptions options, bool bundled_drafter,
                                                       const std::vector<std::filesystem::path>& dflash2_companions = {},
                                                       bool ranking = false);

// With `plan` (Engine::plan) the construction stops before any weight is read: the device plan lands in *plan and the
// result is empty. With `shelf` (a start on an EngineHost) the start takes the Model the shelf kept for its weights
// instead of loading it (a kept Model of other weights is freed first), and its instance gives its Model back when it
// ends.
[[nodiscard]] ConstructedInkling2 construct_inkling2(const EngineOptions& options, DeviceContext& device,
                                                     EnginePlan* plan                    = nullptr,
                                                     const std::shared_ptr<ModelShelf>& shelf = nullptr);

} // namespace infernix::runtime
