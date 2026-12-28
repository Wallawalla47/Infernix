#pragma once

#include "infernix/ops/certified_head.h"
#include "models/mistral5/load/ffn.h"
#include "models/mistral5/load/gdp.h"
#include "models/mistral5/load/latent.h"
#include "models/mistral5/load/lora.h"
#include "models/ablate/parameters.h"
#include "models/bf16_packing.h"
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
    bool mxfp8_inputs = false, mxfp8_experts = false;
    bool tall_experts = false; // the load rewrites the routed experts' down matrices by hidden unit
    TextConfig config;
    artifact::MaterializationPlan direct;
    LoadMatrixPlan converted;
    // BF16 matrices packed after the load, and a bound on their bytes.
    std::vector<artifact::ObjectHandle> packed_objects;
    std::uint64_t packed_bytes = 0;
    // The 8-bit output head stored by bits (ops::SplitHead): its bytes, 0 for a head as the set holds it. `head_source` is then the head's conversion alone,
    // whose rows leave the device once they are stored so.
    std::uint64_t split_head_bytes = 0;
    LoadMatrixPlan head_source;
    // What a call runs with --lora or --dynamic-lora: with both, the two adapters joined, and `always_lora` the --lora adapter alone for a call without a
    // request that the gate selected (models/lora_pair.h; empty otherwise).
    LoraBinding lora, always_lora;
    std::optional<AblateSidecarBinding> ablate;

    [[nodiscard]] std::size_t lora_bytes() const { return lora.bytes + always_lora.bytes; }
    [[nodiscard]] std::size_t cut_bytes() const { return ablate ? ablate->device_bytes() : 0; }
    std::vector<GdpConstants> constants;
    std::vector<LayerBinding> layers;
    artifact::ParameterReference embedding;
    artifact::ObjectHandle head;
    bool exact = false;
    WideReadBinding readout;
    std::optional<DraftBinding> draft;
    std::optional<VisionBinding> vision;
    std::uint64_t draft_weight_bytes = 0;

    [[nodiscard]] const ProposalBinding* proposal() const noexcept {
        const auto* p = draft ? &draft->proposal : nullptr;
        return p && *p ? &**p : nullptr;
    }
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
    bool prompt_tiles = false; // Q8 dense matrices: prompt calls have their own reduction order
    TextConfig config;
    artifact::MaterializedArtifact backing;
    std::shared_ptr<const text::Tokenizer> tokenizer;
    std::optional<runtime::expert_offload::ExpertStore> expert_store;
    LoadedMatrices converted;
    PackedWeights packed;
    LoraParameters lora, always_lora; // TrunkPlan's
    bool dynamic_lora = false;
    // The output head's and the embedding's terms of a call: `gated`, with a request that the gate selected or without a gate.
    [[nodiscard]] const LoraParameters& call_lora(bool gated) const noexcept { return gated ? lora : always_lora; }
    std::optional<AblateParameters> ablate;
    std::optional<artifact::AblateSidecar::Gate> gate;

    [[nodiscard]] std::size_t adapter_bytes() const noexcept {
        return lora.factors.bytes + always_lora.factors.bytes + (ablate ? ablate->direction.bytes : 0);
    }
    double conversion_seconds = 0;
    DeviceBuffer constants;
    std::unique_ptr<AddressReservation> reservation;
    std::vector<LayerParameters> layers;
    Weight embedding, head;
    // The head by bits: then `head` keeps its shape and format alone. Its rounds whose draws read the best rows alone compute few others
    // (Program::certified_round). Empty without one; a geometry's is never read.
    ops::SplitHead split_head;
    DeviceBuffer split_storage;
    bool exact = false; // every dense matrix as the checkpoint stores it
    WideRead readout;
    std::optional<DraftBlock> draft;
    std::optional<VisionTower> vision;
    Tensor vision_rope;
    std::uint64_t draft_weight_bytes = 0;
    const std::uint16_t* expert_activation = nullptr;
    std::vector<std::uint8_t> expert_refs; // the banks' tall_refs, when the load raised their down matrices
    double raise_seconds = 0;

    [[nodiscard]] std::uint64_t device_weight_bytes() const noexcept {
        return backing.stats().device_capacity_bytes + converted.storage.bytes + packed.storage.bytes + constants.bytes +
               split_storage.bytes + adapter_bytes();
    }

    [[nodiscard]] std::uint64_t pinned_weights() const {
        return std::uint64_t(embedding.n) * embedding.k * 2 + (vision && vision->offload ? vision->bytes : 0);
    }
};

struct TrunkOptions {
    bool lossless = false;
    std::optional<Mistral5ReferenceExperts> reference;
    bool a8 = false;
    bool a4_prompt = false;
    std::optional<VisionOffload> vision;
    bool stream_experts = false;
    bool draft = false;
    bool indexed_head = false;
    bool screen = false;
    bool split_head = false; // where the set holds the head in 8 bits and no adapter changes it
    std::filesystem::path lora_path;
    std::filesystem::path ablate_path;
    std::filesystem::path gated_lora_path; // --dynamic-lora, under ablate_path's gate
};

[[nodiscard]] TrunkPlan plan_trunk(const artifact::Reader& reader, WeightSet set, TrunkOptions options = {});

// A null device prepares the same native views without CUDA or reading
// the matrix/embedding/bank payloads. The plan belongs to reader.
[[nodiscard]] TextTrunk load_trunk(const artifact::Reader& reader, TrunkPlan&& plan, DeviceContext* device,
                                   std::stop_token stop = {});

} // namespace infernix::models::mistral5
