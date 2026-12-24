#pragma once

#include "artifact/peft_lora.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace infernix::artifact {

// A mixture of experts as an adapter for it must fit: `experts` routed experts of `hidden` -> `intermediate` -> `hidden`. A gated expert has a
// gate and an up projection of that width, an ungated one an up projection alone.
struct ExpertGeometry {
    std::uint32_t experts       = 0;
    std::uint64_t hidden        = 0;
    std::uint64_t intermediate  = 0;
    bool gated                  = true;
};

// Which rows of an expert a factor pair adapts. GateUp: the gate's rows, then the up projection's, in one pair (transformers 5's gate_up_proj).
enum class ExpertPart : std::uint8_t { GateUp, Gate, Up, Down };

// One adapted projection of every routed expert of one layer: expert e's W x becomes W x + scale * B_e (A_e x), with A_e [rank, in] and B_e
// [out, rank]. Three stored forms are read:
//   - PEFT's parameter form (target_parameters; `experts.lora_A` [experts x rank, in] and `experts.lora_B` [out, rank x experts], with a second
//     parameter's pair under `experts.base_layer.`);
//   - one module an expert (`experts.7.down_proj.lora_A` [rank, in]); an expert without its pair has zero factors;
//   - three-dimensional factors (`experts.w2.lora_A` [experts or 1, rank, in], `lora_B` [experts or 1, out, rank]), where a leading 1 is one
//     factor that every expert shares.
struct PeftExpertModule {
    std::string module; // the experts' path without PEFT's prefix, e.g. "model.language_model.layers.3.mlp.experts"
    ExpertPart part     = ExpertPart::Down;
    std::uint32_t experts = 0;
    std::uint32_t rank  = 0; // of one expert
    std::uint64_t in    = 0;
    std::uint64_t out   = 0;
    double alpha        = 0;
    float scale         = 0;
    bool shared_a       = false; // one A (B) for every expert
    bool shared_b       = false;

    enum class Form : std::uint8_t { Fused, Each, Stacked };
    Form form = Form::Fused;
    // Fused and Stacked: one tensor each. Each: expert e's tensors, empty where the adapter leaves the expert out.
    std::vector<std::string> a_tensors, b_tensors;
};

// The factors as the engine lays them out, FP32, row-major: a [experts or 1, rank, in], b [experts or 1, out, rank].
struct ExpertFactors {
    std::vector<float> a, b;
};

// The order of a fused lora_B's columns. PEFT writes and reads [rank, experts] (column j x experts + e); adapters trained with Unsloth hold
// [experts, rank] (column e x rank + j). Both are on the Hugging Face Hub in files whose configuration does not tell them apart.
enum class FusedOrder : std::uint8_t { RankExpert, ExpertRank };

// What the values say about the order, or `decided` false: B [out, rank x experts], rank > 1. A reading under which most experts' own columns
// are copies of each other is wrong (a refusal direction written once per rank gives every expert the same column). Otherwise the right reading
// is the one whose column norms follow the expert, as experts are trained unequally: `explained` is the share of the log norms' variance that the
// expert explains, about 1 / rank for a wrong reading.
struct FusedOrderEvidence {
    bool decided     = false;
    FusedOrder order = FusedOrder::RankExpert;
    double explained[2]{}, alike[2]{}; // by FusedOrder
};
[[nodiscard]] FusedOrderEvidence fused_order(std::span<const float> b, std::uint64_t out, std::uint32_t experts, std::uint32_t rank);

// The adapter's routed-expert modules for a model of this geometry, layer by layer as the paths sort. Refuses (ArtifactError, naming the adapter and
// the module) factors of another geometry, a rank that differs between an expert module's experts, and a scale FP32 cannot hold.
class PeftExperts {
public:
    PeftExperts(const PeftLoraAdapter& adapter, const ExpertGeometry& geometry);

    [[nodiscard]] const std::vector<PeftExpertModule>& modules() const noexcept { return modules_; }
    [[nodiscard]] bool empty() const noexcept { return modules_.empty(); }
    // The order of the fused pairs (one for the adapter), and whether the values decided it.
    [[nodiscard]] FusedOrder order() const noexcept { return order_; }
    [[nodiscard]] bool order_decided() const noexcept { return decided_; }
    [[nodiscard]] ExpertFactors load(const PeftExpertModule& module) const;

private:
    const PeftLoraAdapter& adapter_;
    std::vector<PeftExpertModule> modules_;
    FusedOrder order_ = FusedOrder::RankExpert;
    bool decided_     = false;
};

} // namespace infernix::artifact
