#pragma once

// --a16-activations means 16-bit class arithmetic in every call of every model: no path of the 8-bit class (eight_bit_class,
// infernix/types/fast_path.h) runs beside it, by default or by name.

#include "infernix/types.h"

#include <stdexcept>
#include <string>

namespace infernix::models {

[[nodiscard]] inline bool below_asked_precision(FastPath path, const EngineOptions& options) noexcept {
    return options.expert_a16_activations && eight_bit_class(path);
}

inline void refuse_below_asked_precision(const EngineOptions& options) {
    for (const FastPath path : options.fast_path_candidates) {
        if (below_asked_precision(path, options)) {
            throw std::invalid_argument(std::string("--fast-path ") + fast_path_name(path) +
                                        " computes in the 8-bit class, and --a16-activations runs 16-bit class arithmetic alone: give one of the two");
        }
    }
}

} // namespace infernix::models
