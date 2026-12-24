#pragma once

#include "artifact/framing.h"
#include "artifact/materializer.h"
#include "models/qwen3_5/config.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/ablate/binding.h"
#include "models/qwen3_5/load/lora.h"
#include "models/qwen3_5/load/loop.h"
#include "models/qwen3_5/load/vision_overlay.h"
#include "models/qwen3_5/weights.h"
#include "infernix/ops/weight_input.h"
#include "runtime/expert_offload/expert_bank.h"
#include "runtime/expert_offload/expert_store.h"

#include <memory>
#include <optional>
#include <span>
#include <string>

namespace infernix::models::qwen3_5 {

struct InstanceInfo {
    std::string name;
    std::string metadata_json;
    std::string provenance_json;
    artifact::ArtifactId artifact_id{};
    // --spec dspine: the drafter artifact's identity, which every stored image of its ring depends on.
    std::optional<artifact::ArtifactId> draft_artifact_id;
};

class LoadPlan;

class Model {
public:
    ~Model();
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&)                 = delete;
    Model& operator=(Model&&)      = delete;

    [[nodiscard]] const Config& config() const noexcept { return config_; }

    [[nodiscard]] const LoadOptions& options() const noexcept { return options_; }

    [[nodiscard]] const ModelWeights& weights() const noexcept { return weights_; }

    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return bound_.at(id.index); }

    [[nodiscard]] ops::WeightInput input(WeightUseId id) const;
    [[nodiscard]] ops::WeightInput input(WeightId id) const;

    [[nodiscard]] std::span<const BoundWeight> weight_data() const noexcept { return bound_; }

    [[nodiscard]] const FrontendResources& resources() const noexcept { return resources_; }

    [[nodiscard]] const InstanceInfo& info() const noexcept { return info_; }

    // False for a plan-only model (plan_model): its device weights are address ranges with no data.
    [[nodiscard]] bool weights_resident() const noexcept { return !backing_.geometry_only(); }

    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept {
        return backing_.stats();
    }

    // --spec dspine: the drafter artifact's device bytes (its own materialization); 0 otherwise.
    [[nodiscard]] std::uint64_t draft_artifact_device_bytes() const noexcept {
        return draft_backing_ ? draft_backing_->stats().device_capacity_bytes : 0;
    }

    // --spec dspine: the drafter artifact's own materialization (a separate artifact), or null.
    [[nodiscard]] const artifact::MaterializationStats* draft_storage_stats() const noexcept {
        return draft_backing_ ? &draft_backing_->stats() : nullptr;
    }

    // Overlay vision assets (evictable pool + pinned block + layout); present only when the
    // model was loaded with vision offload on.
    [[nodiscard]] const std::optional<VisionOverlayAssets>& overlay_vision() const noexcept {
        return overlay_vision_;
    }

    // The offloaded MoE layers (weights.h OffloadedMoeWeights), indexed by text layer: each one's
    // routed bank (pinned host memory, or with LoadOptions::stream_experts its layout over records
    // left in the artifact) and its shared expert's bank (device memory). Both are empty when no
    // layer offloads its experts; the shared banks are also empty when the shared experts are dense
    // projections (OffloadedMoeWeights::shared).
    [[nodiscard]] std::span<const runtime::expert_offload::ExpertBank> expert_banks() const noexcept {
        return expert_banks_;
    }
    [[nodiscard]] std::span<const runtime::expert_offload::ExpertBank> shared_expert_banks() const noexcept {
        return shared_expert_banks_;
    }
    [[nodiscard]] bool offloaded_experts() const noexcept { return !expert_banks_.empty(); }
    // The pinned routed banks' CSF tables (runtime::expert_offload::compress_banks; empty: the records as stored).
    [[nodiscard]] const runtime::expert_offload::CsfTables& csf_tables() const noexcept { return csf_tables_; }
    // The LoRA adapter (LoadOptions::lora) bound to the text layers, or null. Its factors are read from the adapter's
    // file by execution::Parameters, which owns their device form.
    [[nodiscard]] const LoraBinding* lora() const noexcept { return lora_ ? &*lora_ : nullptr; }
    // With --dynamic-lora beside --lora (models/lora_pair.h): lora() is what a request runs that the gate selects, the two joined, and this the --lora adapter
    // alone, which every other request runs. Beside a loop adapter both hold the loop's updates too. Null where such a request runs no update at all.
    [[nodiscard]] const LoraBinding* always_lora() const noexcept { return always_lora_ ? &*always_lora_ : nullptr; }
    // LoadOptions::ablate (--ablate, docs/ablate.md): the sidecar read at load; null without one. Its direction's device
    // copy and the per-layer cuts are execution::Parameters'.
    [[nodiscard]] const AblateSidecarBinding* ablate() const noexcept { return ablate_ ? &*ablate_ : nullptr; }
    // LoadOptions::loop_adapter (--loop-adapter, docs/looped-qwen.md): the adapter read at load, null without one. Its
    // low-rank updates are lora() (one module per visit); the entry and mixers' device copies are
    // execution::Parameters'.
    [[nodiscard]] const LoopAdapter* loop() const noexcept { return loop_ ? &*loop_ : nullptr; }
    // With LoadOptions::stream_experts: where each routed record lies in the artifact (the SSD tier
    // reads them in place); null otherwise.
    [[nodiscard]] const runtime::expert_offload::ExpertStore* expert_store() const noexcept {
        return expert_store_ ? &*expert_store_ : nullptr;
    }

private:
    friend std::unique_ptr<Model> materialize_model(LoadPlan&&, DeviceContext&,
                                                    const StartupObserver*);
    friend std::unique_ptr<Model> plan_model(LoadPlan&&);
    friend void adopt_options(Model&, const LoadOptions&);
    Model(Config config, LoadOptions options, ModelWeights weights, std::vector<BoundWeight> bound,
          FrontendResources resources, InstanceInfo info,
          std::optional<VisionOverlayAssets> overlay_vision,
          artifact::MaterializedArtifact backing,
          std::vector<runtime::expert_offload::ExpertBank> expert_banks,
          std::vector<runtime::expert_offload::ExpertBank> shared_expert_banks,
          std::vector<std::vector<float>> shared_expert_multipliers,
          std::optional<runtime::expert_offload::ExpertStore> expert_store,
          runtime::expert_offload::CsfTables csf_tables, std::optional<LoraBinding> lora,
          std::optional<artifact::MaterializedArtifact> draft_backing = std::nullopt);

    // Destroy all borrowers before backing. The caller keeps DeviceContext alive through cleanup.
    std::optional<VisionOverlayAssets> overlay_vision_;
    artifact::MaterializedArtifact backing_;
    // --spec dspine: the drafter artifact's weights (bound_ views into it from its first weight on).
    std::optional<artifact::MaterializedArtifact> draft_backing_;
    Config config_;
    LoadOptions options_;
    ModelWeights weights_;
    std::vector<BoundWeight> bound_;
    FrontendResources resources_;
    InstanceInfo info_;
    std::vector<runtime::expert_offload::ExpertBank> expert_banks_;        // views into backing_
    std::vector<runtime::expert_offload::ExpertBank> shared_expert_banks_; // views into backing_
    // The shared banks' scale tails (their records are in device memory only; their planes point here).
    std::vector<std::vector<float>> shared_expert_multipliers_;
    // Owns the streamed banks' multipliers (their planes point into it).
    std::optional<runtime::expert_offload::ExpertStore> expert_store_;
    runtime::expert_offload::CsfTables csf_tables_; // expert_banks_' CSF tables
    std::optional<LoraBinding> lora_, always_lora_;
    std::optional<AblateSidecarBinding> ablate_;
    std::optional<LoopAdapter> loop_;
};

} // namespace infernix::models::qwen3_5
