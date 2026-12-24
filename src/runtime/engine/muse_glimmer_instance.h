#pragma once

// The Muse Glimmer 1.5 model instance behind the public Engine: its resident NVFP4 weights and, with a DFlash2 companion,
// the drafter's, its frontend and its Program. The Engine drives it with the common EngineCore.

#include "artifact/binder.h"
#include "artifact/reader.h"
#include "infernix/types/memory.h"
#include "infernix/types/options.h"
#include "infernix/types/stats.h"
#include "models/muse_glimmer/execution/trunk.h"
#include "models/muse_glimmer/frontend/frontend.h"
#include "models/muse_glimmer/program/program.h"
#include "runtime/contract/resources.h"

#include <memory>
#include <optional>

namespace infernix {
struct DeviceContext;
}

namespace infernix::runtime {

struct MuseGlimmerInstance {
    using ModelContract = models::muse_glimmer::RuntimeTypes;

    // Destroyed last to first: the Program reads the trunk, whose weights are views of the backings.
    artifact::MaterializedArtifact backing;
    std::optional<artifact::MaterializedArtifact> draft_backing;
    models::muse_glimmer::TextTrunk trunk;
    models::muse_glimmer::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    const std::uint32_t capacity;
    std::unique_ptr<models::muse_glimmer::Program> program;

    MuseGlimmerInstance(artifact::MaterializedArtifact&& target, std::optional<artifact::MaterializedArtifact>&& draft,
                        const models::muse_glimmer::TextBindings& bindings, const EngineOptions& options,
                        const models::muse_glimmer::LoraBinding* lora, const models::muse_glimmer::LoraBinding* always_lora,
                        const models::AblateSidecarBinding* ablate,
                        std::string chat_template); // --chat-template's; empty: the artifact's
};

struct ConstructedMuseGlimmer {
    std::unique_ptr<MuseGlimmerInstance> instance;
    LoadSummary load;
    ModelMetadata model_metadata;
    EngineOptions options;
};

// True when the artifact's text component is Muse Glimmer's.
[[nodiscard]] bool artifact_is_muse_glimmer(const artifact::Reader&) noexcept;
// True when the artifact also holds the DFlash2 drafter.
[[nodiscard]] bool artifact_has_muse_glimmer_drafter(const artifact::Reader&) noexcept;
// True when the artifact's text has 8-bit weights (WeightPrecision::Q8G128).
[[nodiscard]] bool artifact_has_eight_bit_muse_glimmer(const artifact::Reader&) noexcept;
// The options a start runs: refuses what the model has no route for and resolves the drafter's defaults. `bundled`: the
// artifact holds the drafter; `eight_bit`: its text has 8-bit weights.
[[nodiscard]] EngineOptions normalize_muse_glimmer_options(EngineOptions, bool bundled = false, bool eight_bit = false);
// Builds the instance, or with `plan` only fills what a start would allocate.
[[nodiscard]] ConstructedMuseGlimmer construct_muse_glimmer(const EngineOptions&, DeviceContext&, EnginePlan* plan = nullptr);

} // namespace infernix::runtime
