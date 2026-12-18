#pragma once

#include "infernix/types.h"

#include <stdexcept>
#include <string>
#include <string_view>

namespace infernix::product {

inline Mistral5Weights parse_mistral5_weights(std::string_view text, std::string_view flag = "--weights") {
    if (text == "default") { return Mistral5Weights::Default; }
    if (text == "served") { return Mistral5Weights::Served; }
    if (text == "exact") { return Mistral5Weights::Exact; }
    throw std::invalid_argument(std::string(flag) + " expects default, served or exact");
}

inline Mistral5ReferenceExperts parse_mistral5_reference_experts(std::string_view text) {
    if (text == "bf16") { return Mistral5ReferenceExperts::Bf16; }
    if (text == "mxfp8") { return Mistral5ReferenceExperts::Mxfp8; }
    throw std::invalid_argument("--reference-experts expects mxfp8 or bf16");
}

} // namespace infernix::product
