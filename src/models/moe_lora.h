#pragma once

// A --lora adapter's part of a mixture layer beside its routed experts (docs/lora.md): the router, the shared expert's gate_proj, up_proj and down_proj, and the
// shared expert's own score. Packed once in host memory in the forms the projection Ops read (ops::LoraShrinkWeight, ops::LoraAddend) and uploaded as it is.

#include "artifact/peft_lora.h"
#include "infernix/ops/moe_lora.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace infernix::models {

// The adapter's modules of one mixture layer, by index into PeftLoraAdapter::modules().
struct MoeLoraModules {
    std::optional<std::size_t> gate, up, down; // the shared expert's
    std::optional<std::size_t> router, score;
    [[nodiscard]] bool any() const noexcept { return gate || up || down || router || score; }
};

class MoeLora {
public:
    // `layers`: each stored layer's modules, their shapes checked. `experts` is the router's row count, `shared` the shared expert's intermediate width.
    MoeLora(const artifact::PeftLoraAdapter& adapter, std::span<const MoeLoraModules> layers, std::uint32_t experts, std::uint32_t shared);

    [[nodiscard]] bool empty() const noexcept { return bytes_ == 0; }
    [[nodiscard]] bool adapts(std::size_t layer) const { return !layers_.at(layer).data.empty(); }
    [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; } // of a device copy
    void upload(const std::function<void(std::uint64_t, const void*, std::size_t)>& write) const;
    // The layer's operands (without the routed experts') in a device copy at `base`.
    [[nodiscard]] ops::MoeLoraTerms device(std::size_t layer, const void* base) const;
    // "router x40, shared expert's gate_proj x40", empty without modules.
    [[nodiscard]] std::string describe() const;

private:
    struct Parent {
        std::size_t at = 0; // values
        std::int32_t rows = 0, segments = 0;
        std::array<ops::LoraSegment, 4> segment{};
    };
    struct Site {
        std::size_t a = 0;
        std::int32_t rows = 0, k = 0, rank = 0;
        ops::LoraAlwaysRows always{};
    };
    struct Layer {
        std::vector<std::uint16_t> data;
        std::uint64_t offset = 0;
        std::optional<Site> input, product;
        std::optional<Parent> gate_up, routing, down;
        MoeLoraModules modules;
    };
    std::vector<Layer> layers_;
    std::uint64_t bytes_ = 0;
};

} // namespace infernix::models
