#pragma once

#include <stdexcept>
#include <string>

namespace infernix::product {

// --dynamic-lora PATH with --ablation-gate FILE, kept apart until every flag (an explicit "off" included) has been read. --lora may stand beside them: its adapter
// runs in every request; so may a loop adapter.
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
        if (!options.ablate_sidecar_path.empty() || explicit_cut_mode) {
            throw std::invalid_argument("--dynamic-lora conflicts with --ablate and --dynamic-ablation");
        }
        options.dynamic_lora_path = adapter;
        options.ablate_sidecar_path = gate;
        options.dynamic_ablation = true;
    }
};

} // namespace infernix::product
