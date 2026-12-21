#pragma once

#include "models/mistral5/program/program.h"
#include "runtime/contract/resources.h"
#include "runtime/engine/model_shelf.h"

namespace infernix::runtime {

struct Mistral5Instance {
    using ModelContract = models::mistral5::RuntimeTypes;

    std::unique_ptr<models::mistral5::TextTrunk> model;
    models::mistral5::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    std::unique_ptr<models::mistral5::Program> program;
    std::shared_ptr<ModelShelf> shelf;
    std::optional<ModelKey> key;

    ~Mistral5Instance();
};

struct ConstructedMistral5 {
    std::unique_ptr<Mistral5Instance> instance;
    LoadSummary load;
    ModelMetadata metadata;
};

[[nodiscard]] EngineOptions normalize_mistral5_options(EngineOptions options, bool q2_draft = false,
                                                       bool indexed = false);
[[nodiscard]] ConstructedMistral5 construct_mistral5(EngineOptions& options, DeviceContext& device,
                                                     EnginePlan* plan = nullptr,
                                                     const std::shared_ptr<ModelShelf>& shelf = nullptr);

} // namespace infernix::runtime
