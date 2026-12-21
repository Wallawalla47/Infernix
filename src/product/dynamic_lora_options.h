#pragma once

#include <stdexcept>
#include <string>

namespace infernix::product {

// Keep the two conditional inputs separate until all flags (including explicit "off") have been read.
struct DynamicLoraOptions {
    std::string adapter;
    std::string gate;
    bool explicit_cut_mode = false;

    template <class Options>
    void resolve(Options& options) const {
        if (adapter.empty() && gate.empty()) { return; }
        if (adapter.empty() || gate.empty()) {
            throw std::invalid_argument("--dynamic-lora PATH and --ablation-gate FILE must be given together");
        }
        if (!options.lora_path.empty() || !options.ablate_sidecar_path.empty() || explicit_cut_mode ||
            !options.loop_adapter_path.empty()) {
            throw std::invalid_argument("--dynamic-lora conflicts with --lora, --ablate, --dynamic-ablation, "
                                        "--loop-adapter");
        }
        options.lora_path = adapter;
        options.ablate_sidecar_path = gate;
        options.dynamic_ablation = true;
        options.dynamic_lora = true;
    }
};

} // namespace infernix::product
