#pragma once

// The routed experts' part of a --lora adapter, for every model family (docs/lora.md): each adapted layer's factors as the engine reads them
// (infernix/ops/expert_lora_factors.h), packed once in host memory, uploaded as they are and read there by the CPU expert engine.

#include "artifact/peft_experts.h"
#include "infernix/ops/expert_lora_factors.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace infernix::models {

// The adapter's modules, by index into PeftLoraAdapter::modules(), on a shared expert that the artifact stores in the routed experts' bank: it runs as their call's
// last job, so its terms run with theirs (ops::ExpertLoraForm::shared).
struct SharedExpertModules {
    std::optional<std::size_t> gate, up, down;
    [[nodiscard]] bool any() const noexcept { return gate || up || down; }
};

class ExpertLoraBank {
public:
    // Reads, scales and rounds every expert factor of the adapter. `layer_of` gives a module path's stored layer (it throws for a path the model does not have);
    // a layer's modules must adapt different rows. Factors every expert has in common are stored once, also those that are one direction times a number of the
    // expert's own (what a refusal direction gives), the number then in the other factor. The adapter's refusals are ArtifactErrors that name it. `shared`: each
    // layer's modules of a shared expert in the bank (empty: none), their shapes checked. Of a joined adapter (PeftLoraAdapter::always_on) each adapter's factors are
    // brought into this form alone, so the always-on one's keep the values they have without the other, and stand first (ops::ExpertLoraFactors::Rows::always).
    ExpertLoraBank(std::shared_ptr<const artifact::PeftLoraAdapter> adapter, const artifact::ExpertGeometry& geometry, std::size_t layers,
                   const std::function<std::size_t(const std::string&)>& layer_of, std::span<const SharedExpertModules> shared = {});

    [[nodiscard]] bool empty() const noexcept { return bytes_ == 0; }
    [[nodiscard]] bool adapts(std::size_t layer) const { return !layers_.at(layer).data.empty(); }
    // Bytes of a device copy, whose layers start on 256-byte boundaries.
    [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; }
    // Any gate or up rows, any down rows, any of them a shared expert's, and the largest number of ranks over one input among the layers.
    [[nodiscard]] bool gate_up() const noexcept { return gate_up_; }
    [[nodiscard]] bool down() const noexcept { return down_; }
    [[nodiscard]] bool shared() const noexcept { return shared_; }
    [[nodiscard]] int max_rank() const noexcept { return max_rank_; }

    // Copies layer after layer through `write(offset, data, bytes)`.
    void upload(const std::function<void(std::uint64_t, const void*, std::size_t)>& write) const;
    // The layer's factors in a device copy at `base`: the routed experts', and the shared expert's.
    [[nodiscard]] ops::ExpertLoraFactors device(std::size_t layer, const void* base) const;
    [[nodiscard]] ops::ExpertLoraFactors device_shared(std::size_t layer, const void* base) const;
    // The routed experts' factors of the layer in this bank's own memory, for the CPU expert engine; null for a layer without any. Valid as long as the bank.
    [[nodiscard]] const ops::ExpertLoraFactors* host(std::size_t layer) const { return adapts(layer) && host_.at(layer).present() ? &host_.at(layer) : nullptr; }
    // For the startup log: "experts gate, up, down x40, rank 16".
    [[nodiscard]] std::string describe() const;

private:
    struct Rows {
        std::size_t at = 0; // values from the layer's start
        std::int32_t first = 0, rank = 0;
        bool shared = false;
        std::int32_t always = 0;
    };
    struct Factors {
        std::optional<Rows> gate, up;
        std::size_t in_a = 0, down_a = 0, down_b = 0;
        std::int32_t in_rank = 0, down_rank = 0, down_always = 0;
        bool in_shared = false, down_a_shared = false, down_b_shared = false;
    };
    struct Layer {
        std::vector<std::uint16_t> data;
        std::uint64_t offset = 0; // bytes, in a device copy
        std::size_t size     = 0; // values
        Factors experts, shared;
    };
    [[nodiscard]] ops::ExpertLoraFactors factors(const Factors& of, const std::uint16_t* base) const;

    std::vector<Layer> layers_;
    std::vector<ops::ExpertLoraFactors> host_;
    std::uint64_t bytes_ = 0;
    bool gated_ = true, gate_up_ = false, down_ = false, shared_ = false;
    int max_rank_ = 0;
    std::string order_; // how a fused lora_B was read, empty without one (a joined adapter: the gated one's)
};

} // namespace infernix::models
