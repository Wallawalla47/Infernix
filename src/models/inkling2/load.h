#pragma once

#include "models/inkling2/model.h"

#include <filesystem>
#include <memory>
#include <vector>

namespace infernix::artifact {
class Reader;
}

namespace infernix::models::inkling2 {

// Cold load plan; it borrows its Reader until materialization.
class LoadPlan {
public:
    ~LoadPlan();
    LoadPlan(LoadPlan&&) noexcept;
    LoadPlan& operator=(LoadPlan&&) noexcept;
    LoadPlan(const LoadPlan&)            = delete;
    LoadPlan& operator=(const LoadPlan&) = delete;

    [[nodiscard]] const Config& config() const;
    [[nodiscard]] const FrontendResources& resources() const;
    [[nodiscard]] const artifact::MaterializationPlan& materialization() const;
    // Device bytes of the weights, and the tokenizer's public token count.
    [[nodiscard]] std::uint64_t device_bytes() const;
    // The same bytes by the device allocation a start makes for each (the artifact's arena, the packed BF16 and 8-bit
    // copies, the draft head, a companion drafter's arena; zeros left out), which take whole driver pages each.
    [[nodiscard]] std::vector<std::uint64_t> device_allocations() const;
    [[nodiscard]] std::uint32_t public_token_count() const;
    // --vision-offload on: the tower's pinned groups (their block address set at materialization); otherwise empty.
    [[nodiscard]] const std::optional<VisionHostWeights>& vision_host() const;
    // --lora / --ablate: read at planning (a broken one fails before the weights load, and a plan counts their VRAM).
    [[nodiscard]] const LoraBinding* lora() const;
    [[nodiscard]] const LoraBinding* always_lora() const; // Model::always_lora
    [[nodiscard]] const AblateSidecarBinding* ablate() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit LoadPlan(std::unique_ptr<Impl> impl);
    friend LoadPlan plan_load(const artifact::Reader&, LoadOptions);
    friend std::unique_ptr<Model> materialize_model(LoadPlan&&, DeviceContext&, const StartupObserver*);
};

// True when the artifact's text component is Inkling2Loop.
[[nodiscard]] bool is_inkling2(const artifact::Reader& reader);

[[nodiscard]] LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options = {});
[[nodiscard]] std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                                       const StartupObserver* observer = nullptr);
// A Model an EngineHost kept (runtime/engine/model_shelf.h), taken by a start that loads the same weights with
// `options`: its --lora adapter and --ablate sidecar are read again from options' files (host data; null without one),
// and its options are `options`.
void adopt_options(Model& model, const LoadOptions& options);

} // namespace infernix::models::inkling2
