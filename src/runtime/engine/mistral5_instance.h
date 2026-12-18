#pragma once

#include "models/mistral5/program/score.h"
#include "runtime/contract/resources.h"

namespace infernix::runtime {

struct Mistral5Instance {
    struct ModelContract {
        using PreparedPrompt = models::mistral5::PreparedPrompt;
    };

    models::mistral5::TextTrunk model;
    models::mistral5::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    std::unique_ptr<models::mistral5::ScoreProgram> program;
};

struct ConstructedMistral5 {
    std::unique_ptr<Mistral5Instance> instance;
    LoadSummary load;
    ModelMetadata metadata;
};

[[nodiscard]] EngineOptions normalize_mistral5_options(EngineOptions options);
[[nodiscard]] ConstructedMistral5 construct_mistral5(const EngineOptions& options, DeviceContext& device,
                                                     EnginePlan* plan = nullptr);

} // namespace infernix::runtime
