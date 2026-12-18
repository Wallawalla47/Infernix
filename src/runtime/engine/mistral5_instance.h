#pragma once

#include "models/mistral5/program/program.h"
#include "runtime/contract/resources.h"

namespace infernix::runtime {

struct Mistral5Instance {
    using ModelContract = models::mistral5::RuntimeTypes;

    models::mistral5::TextTrunk model;
    models::mistral5::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    std::unique_ptr<models::mistral5::Program> program;
};

struct ConstructedMistral5 {
    std::unique_ptr<Mistral5Instance> instance;
    LoadSummary load;
    ModelMetadata metadata;
};

[[nodiscard]] EngineOptions normalize_mistral5_options(EngineOptions options, bool q2_draft = false);
[[nodiscard]] ConstructedMistral5 construct_mistral5(EngineOptions& options, DeviceContext& device,
                                                     EnginePlan* plan = nullptr);

} // namespace infernix::runtime
