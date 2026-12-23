#pragma once

#include "infernix/types/choices.h"

#include <stdexcept>
#include <string>
#include <string_view>

namespace infernix::product {

inline Mistral5Weights parse_mistral5_weights(std::string_view text, std::string_view flag = "--weights") {
    if (text == "dense8") { return Mistral5Weights::Dense8; }
    if (text == "mixed8") { return Mistral5Weights::Mixed8; }
    if (text == "exact") { return Mistral5Weights::Exact; }
    throw std::invalid_argument(std::string(flag) + " expects dense8, mixed8 or exact");
}

inline Mistral5ReferenceExperts parse_mistral5_reference_experts(std::string_view text) {
    if (text == "bf16") { return Mistral5ReferenceExperts::Bf16; }
    if (text == "mxfp8") { return Mistral5ReferenceExperts::Mxfp8; }
    throw std::invalid_argument("--reference-experts expects mxfp8 or bf16");
}

} // namespace infernix::product
