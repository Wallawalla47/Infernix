#pragma once

// --lora (docs/lora.md): a PEFT adapter bound to the target's projections, and its terms. An adapted projection y = W x
// becomes y + s B (A x), added after the projection's own rounding as PEFT adds it. Both Ops give a column the same bits at
// every width, so an adapted model keeps the trunk's column invariance, and B = 0 gives the unadapted model's outputs.

#include "artifact/peft_lora.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "infernix/ops/lora.h"
#include "infernix/ops/lora_term_add.h"
#include "infernix/ops/lossless_lora.h"
#include "models/muse_glimmer/geometry.h"
#include "models/token_lora.h"

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>

namespace infernix::models::muse_glimmer {

// The places of a layer that take terms. A site's modules read one input and write rows of one output plane.
enum class LoraSite : std::uint8_t { AttentionInput, AttentionOutput, MlpInput, MlpOutput };
inline constexpr std::size_t kLoraSites = 4;

// An adapted projection: its path in a layer, its site and its rows of the site's output.
struct LoraProjection {
    const char* path;
    LoraSite site;
    std::uint32_t first_row, in, out;
};
inline constexpr std::array<LoraProjection, 8> kLoraProjections{{
    {"self_attn.q_proj", LoraSite::AttentionInput, 0, kTargetHiddenSize, kTargetQueryHeads * kTargetHeadDim},
    {"self_attn.k_proj", LoraSite::AttentionInput, kTargetQueryHeads * kTargetHeadDim, kTargetHiddenSize, kTargetKvHeads * kTargetHeadDim},
    {"self_attn.v_proj", LoraSite::AttentionInput, (kTargetQueryHeads + kTargetKvHeads) * kTargetHeadDim, kTargetHiddenSize,
     kTargetKvHeads * kTargetHeadDim},
    {"self_attn.gate_proj", LoraSite::AttentionInput, (kTargetQueryHeads + 2 * kTargetKvHeads) * kTargetHeadDim, kTargetHiddenSize,
     kTargetQueryHeads * kTargetHeadDim},
    {"self_attn.o_proj", LoraSite::AttentionOutput, 0, kTargetQueryHeads * kTargetHeadDim, kTargetHiddenSize},
    {"mlp.gate_proj", LoraSite::MlpInput, 0, kTargetHiddenSize, kTargetIntermediate},
    {"mlp.up_proj", LoraSite::MlpInput, kTargetIntermediate, kTargetHiddenSize, kTargetIntermediate},
    {"mlp.down_proj", LoraSite::MlpOutput, 0, kTargetIntermediate, kTargetHiddenSize},
}};

[[nodiscard]] constexpr artifact::PeftParts lora_parts(bool lossless) noexcept { return {.embedding = !lossless}; }

struct LoraBinding {
    std::shared_ptr<const artifact::PeftLoraAdapter> adapter;
    // [layer][projection]: its module in the adapter.
    std::array<std::array<std::optional<std::size_t>, kLoraProjections.size()>, kTargetLayers> layers;
    std::uint32_t rank = 0; // the largest, padded to a multiple of 16
    std::shared_ptr<const TokenLora> tokens; // the output head's and the token embedding's. Null: none.

    [[nodiscard]] std::uint32_t site_rank(std::uint32_t layer, LoraSite site) const; // its modules' largest, padded; 0: none
    // Of a joined adapter (models/lora_pair.h): whether the --lora adapter alone adapts the site, whose factors its own LoraTerms then hold.
    [[nodiscard]] bool always_alone(std::uint32_t layer, LoraSite site) const;
    [[nodiscard]] std::size_t device_bytes() const;                                  // LoraTerms' factors and workspace
    [[nodiscard]] std::size_t lossless_device_bytes() const;                         // LosslessLoraTerms' factors
    [[nodiscard]] std::string describe() const;
};

// Reads the adapter's configuration and shapes; refuses, naming it, every module that is not one of the projections above in
// a layer of the target, with its shape, the output head or the token embedding (which a lossless route does not take).
[[nodiscard]] LoraBinding bind_lora(std::shared_ptr<const artifact::PeftLoraAdapter> adapter, bool lossless = false);
[[nodiscard]] LoraBinding bind_lora(const std::filesystem::path& path, bool lossless = false);

// The most the adapter's term adds to a value of layer `layer`'s v_proj, for the inputs kernels::projection_bound takes:
// |s| max_i |B_i| |A (1 + gain)| sqrt(K), in Euclidean and Frobenius norms. 0 where the adapter leaves the values alone.
[[nodiscard]] float lora_value_bound(const LoraBinding& binding, std::uint32_t layer, std::span<const float> gain);

// The device factors, and the terms of a call of up to kColumns columns.
class LoraTerms {
public:
    static constexpr std::int32_t kColumns = 2048;

    // `always`: for a joined adapter's binding, the --lora adapter's terms, which outlive these.
    explicit LoraTerms(const LoraBinding& binding, const LoraTerms* always = nullptr);
    LoraTerms(const LoraTerms&)            = delete;
    LoraTerms& operator=(const LoraTerms&) = delete;

    // y [site rows, T] BF16 += the site's terms of x [site input, T] BF16; nothing where the adapter has none there.
    void add(std::uint32_t layer, LoraSite site, const Tensor& x, Tensor& y, cudaStream_t stream,
             ops::LoraLaneMask lanes = {}) const;
    // Whether the layer has terms between or after the MLP's projections, which its fused launches do not make.
    [[nodiscard]] bool adapts_mlp(std::uint32_t layer) const noexcept {
        const auto& of = sites_[layer];
        return of[static_cast<std::size_t>(LoraSite::MlpInput)].terms.count != 0 || of[static_cast<std::size_t>(LoraSite::MlpOutput)].terms.count != 0;
    }
    [[nodiscard]] const HeadLora& head() const noexcept { return head_; }
    [[nodiscard]] const EmbeddingLora& embedding() const noexcept { return embedding_; }
    [[nodiscard]] std::size_t allocated_bytes() const noexcept { return memory_.bytes; }

private:
    struct Site {
        ops::LoraShrinkWeight a;
        ops::LoraTermArgs terms; // add() sets the columns and `y`
        std::array<std::uint32_t, ops::kMaxLoraTermTargets> first_row{};
    };
    DeviceBuffer memory_;
    std::uint16_t* shrunk_ = nullptr; // U: [4 ranks, kColumns]
    std::array<std::array<Site, kLoraSites>, kTargetLayers> sites_{};
    HeadLora head_;
    EmbeddingLora embedding_;
};

// The terms of --lossless (docs/maintainer/lossless-route.md): y <- bf16(fp32(y + fp32(fp32(B fp32(A x)) s))), each sum exact before
// its one rounding, as PEFT computes them with its factors in FP32.
class LosslessLoraTerms {
public:
    explicit LosslessLoraTerms(const LoraBinding& binding);
    LosslessLoraTerms(const LosslessLoraTerms&)            = delete;
    LosslessLoraTerms& operator=(const LosslessLoraTerms&) = delete;

    // y [its rows, T] BF16 takes projection `at` (of kLoraProjections)'s term of x [its input, T] BF16, if the adapter has one.
    void add(std::uint32_t layer, std::size_t at, const Tensor& x, Tensor& y, WorkspaceArena& workspace, cudaStream_t stream) const;
    [[nodiscard]] static std::size_t workspace_bytes(std::uint32_t rank, std::int32_t columns);
    [[nodiscard]] std::uint32_t rank() const noexcept { return rank_; } // the largest, padded
    [[nodiscard]] std::size_t allocated_bytes() const noexcept { return memory_.bytes; }

private:
    struct Term {
        const void* a3 = nullptr; // A's exact planes [rank, 3 in]
        const float* b = nullptr; // [out, rank]
        float scale    = 0.F;
        std::int32_t rank = 0;
    };
    std::uint32_t rank_ = 0;
    DeviceBuffer memory_;
    std::array<std::array<Term, kLoraProjections.size()>, kTargetLayers> terms_{};
};

} // namespace infernix::models::muse_glimmer
