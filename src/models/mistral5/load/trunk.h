#pragma once

#include "models/mistral5/load/ffn.h"
#include "models/mistral5/load/gdp.h"
#include "models/mistral5/load/latent.h"
#include "models/mistral5/load/mtp.h"
#include "models/mistral5/load/sparse_mqa.h"
#include "models/mistral5/load/vision.h"
#include "models/mistral5/load/wide.h"
#include "runtime/expert_offload/expert_store.h"

#include <variant>

namespace infernix::text {
class Tokenizer;
}

namespace infernix::models::mistral5 {

struct LayerBinding {
    WideBlockBinding wide;
    std::variant<GdpBinding, SparseMqaBinding> mixer;
    std::optional<FfnBinding> ffn;
    std::optional<LatentBinding> latent;
    std::optional<artifact::ObjectHandle> bank;
};

struct TrunkPlan {
    bool lossless = false;
    bool bf16_logits = false;
    bool stream_experts = false;
    std::filesystem::path expert_stripe;
    std::optional<Mistral5ReferenceExperts> reference;
    TextConfig config;
    artifact::MaterializationPlan direct;
    LoadMatrixPlan converted;
    std::vector<GdpConstants> constants;
    std::vector<LayerBinding> layers;
    artifact::ParameterReference embedding;
    artifact::ObjectHandle head;
    WideReadBinding readout;
    std::optional<DraftBinding> draft;
    std::optional<VisionBinding> vision;
    std::uint64_t draft_weight_bytes = 0;

    [[nodiscard]] std::size_t constant_bytes() const;
    [[nodiscard]] std::size_t device_bytes() const;
};

struct LayerParameters {
    bool mxfp8_experts = false;
    WideBlock wide;
    std::variant<GdpOperands, SparseMqaOperands> mixer;
    std::optional<FfnOperands> ffn;
    std::optional<LatentOperands> latent;
    std::optional<ExpertBankPlanes> bank;
};

// Native operands borrow only from this instance's model allocations.
// No Program state or residency tables are shared between executions.
struct TextTrunk {
    bool lossless = false;
    bool bf16_logits = false;
    TextConfig config;
    artifact::MaterializedArtifact backing;
    std::shared_ptr<const text::Tokenizer> tokenizer;
    std::optional<runtime::expert_offload::ExpertStore> expert_store;
    LoadedMatrices converted;
    double conversion_seconds = 0;
    DeviceBuffer constants;
    std::unique_ptr<AddressReservation> reservation;
    std::vector<LayerParameters> layers;
    Weight embedding, head;
    WideRead readout;
    std::optional<DraftBlock> draft;
    std::optional<VisionTower> vision;
    Tensor vision_rope;
    std::uint64_t draft_weight_bytes = 0;
    const std::uint16_t* expert_activation = nullptr;

    [[nodiscard]] std::uint64_t device_weight_bytes() const noexcept {
        return backing.stats().device_capacity_bytes + converted.storage.bytes + constants.bytes;
    }

    [[nodiscard]] std::uint64_t pinned_weights() const {
        return std::uint64_t(embedding.n) * embedding.k * 2 + (vision && vision->offload ? vision->bytes : 0);
    }
};

// Separate substitutions for D4(b) attribution. The shipping
// default always selects all four and served selects none.
struct Q8Groups {
    bool gdp = false;
    bool down = false;
    bool up = false;
    bool head = false;
};

[[nodiscard]] TrunkPlan plan_trunk(const artifact::Reader& reader, WeightSet set, bool draft = false,
                                   bool lossless = false,
                                   std::optional<Mistral5ReferenceExperts> reference = {},
                                   std::optional<VisionOffload> vision = {}, bool stream_experts = false,
                                   std::optional<Q8Groups> probe = {}, bool indexed_head = false);

// A null device prepares the same native views without CUDA or reading
// the matrix/embedding/bank payloads. The plan belongs to reader.
[[nodiscard]] TextTrunk load_trunk(const artifact::Reader& reader, TrunkPlan&& plan, DeviceContext* device,
                                   std::stop_token stop = {});

} // namespace infernix::models::mistral5
