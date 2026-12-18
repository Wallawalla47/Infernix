#pragma once

#include "models/qwen3_5/model.h"

#include <filesystem>
#include <memory>
#include <span>

namespace infernix::artifact {
class Reader;
struct ParameterReference;
} // namespace infernix::artifact

namespace infernix::models::qwen3_5 {

// Cold load plan borrows its Reader until materialization. Its selected Host bytes and parsed
// resources already have owners; no Program or device allocation is needed for plan_load.
class LoadPlan {
public:
    ~LoadPlan();
    LoadPlan(LoadPlan&&) noexcept;
    LoadPlan& operator=(LoadPlan&&) noexcept;
    LoadPlan(const LoadPlan&)            = delete;
    LoadPlan& operator=(const LoadPlan&) = delete;

    [[nodiscard]] const Config& config() const;
    [[nodiscard]] const ModelWeights& weights() const;
    [[nodiscard]] const FrontendResources& resources() const;
    [[nodiscard]] const artifact::MaterializationPlan& materialization() const;
    // --spec dspine: the drafter artifact's device bytes (its own materialization beside the model's); 0
    // otherwise.
    [[nodiscard]] std::uint64_t draft_device_bytes() const;
    // The Host memory the pinned block (an offloaded vision tower, offloaded experts) must leave
    // free, and the pinned bytes Infernix's later allocations need (the RAM ledger's).
    void set_host_reserve(std::uint64_t reserve_bytes, std::uint64_t later_pinned_bytes = 0);
    // An artifact with offloaded experts: the RAM ledger's pinned terms (design §11.2), the routed
    // banks' (zero with LoadOptions::stream_experts) and everything else pinned (the token
    // embedding and, with vision offload, the tower).
    [[nodiscard]] bool offloaded_experts() const;
    [[nodiscard]] std::uint64_t pinned_expert_bytes() const;
    [[nodiscard]] std::uint64_t pinned_other_bytes() const;
    [[nodiscard]] const std::optional<VisionOverlayLayout>& vision_overlay_layout() const;
    [[nodiscard]] const artifact::ParameterReference& parameter(WeightId id) const;
    [[nodiscard]] std::span<const WeightUse> uses(WeightId id) const;
    // Every bound weight (parameter() and uses() take the ids [0, weight_count())), and the stored geometry of the
    // parent each part of a weight lies in, from the artifact's directory: what the Model's views read after
    // materialization, known before anything is uploaded (fast_path_configuration(LoadPlan)). Empty for an unbound id.
    [[nodiscard]] std::size_t weight_count() const;
    [[nodiscard]] std::vector<WeightGeometry> stored_geometries(WeightId id) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit LoadPlan(std::unique_ptr<Impl> impl);
    friend LoadPlan plan_load(const artifact::Reader&, LoadOptions);
    friend std::unique_ptr<Model> materialize_model(LoadPlan&&, DeviceContext&,
                                                    const StartupObserver*);
    friend std::unique_ptr<Model> plan_model(LoadPlan&&);
};

// A resident Model an EngineHost kept (runtime/engine/model_shelf.h; no loop adapter), taken by a start that loads the
// same weights with `options`: its --lora adapter and --ablate sidecar are read again from options' files (host data;
// null without one), and its options are `options`. A LoRA adapter on a mixture-of-experts model is refused, as at load.
void adopt_options(Model& model, const LoadOptions& options);

[[nodiscard]] LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options = {});
[[nodiscard]] std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                                       const StartupObserver* observer = nullptr);
// The Model materialize_model gives, for Engine::plan's sizing only: the same configuration,
// bindings and expert banks, with every device and pinned weight bound at its planned offset in an
// address reservation (artifact::materialize_geometry), so nothing is uploaded, pinned or allocated
// and no weight byte may ever be read (an access faults). Offloaded experts must be planned with
// LoadOptions::stream_experts (their scales are read from the artifact, as the SSD tier reads them);
// overlay vision assets are not made. Its execution::Parameters serve the sequence planner; it never
// runs.
[[nodiscard]] std::unique_ptr<Model> plan_model(LoadPlan&& plan);
[[nodiscard]] std::unique_ptr<Model> load_model(const std::filesystem::path& path,
                                                LoadOptions options, DeviceContext& device,
                                                const StartupObserver* observer = nullptr);

} // namespace infernix::models::qwen3_5
