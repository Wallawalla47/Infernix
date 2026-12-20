#include "models/registry.h"

#include <stdexcept>
#include <string>

namespace infernix::models {

Architecture resolve_architecture(std::string_view architecture, std::string_view model_type) {
    if (architecture == "Qwen3_5ForCausalLM" && model_type == "qwen3_5_text") {
        return Architecture::Qwen3_5;
    }
    if (architecture == "Qwen3_5MoeForCausalLM" && model_type == "qwen3_5_moe_text") {
        return Architecture::Qwen3_5Moe;
    }
    // One implementation for Qwen3.8-Flash-Next's experimental architecture and Qwen4's official MoE (Qwen4-35B-A3B):
    // the same mathematics at other widths (Transformers' qwen4_moe subclasses qwen4_exp).
    if ((architecture == "Qwen4ExpForCausalLM" && model_type == "qwen4_exp_text") ||
        (architecture == "Qwen4MoeForCausalLM" && model_type == "qwen4_moe_text")) {
        return Architecture::Qwen4;
    }
    if (architecture == "Inkling2LoopForCausalLM" && model_type == "inkling2_loop_text") {
        return Architecture::Inkling2Loop;
    }
    if (architecture == "MistralLarge5ForCausalLM" && model_type == "mistral_large5") {
        return Architecture::Mistral5;
    }
    if (architecture == "MuseGlimmerForConditionalGeneration" && model_type == "muse_glimmer_text") {
        return Architecture::MuseGlimmer;
    }
    throw std::invalid_argument("unsupported architecture/config pair " +
                                std::string(architecture) + "/" + std::string(model_type));
}

std::string_view architecture_name(Architecture architecture) noexcept {
    switch (architecture) {
    case Architecture::Qwen3_5:
        return "Qwen3_5ForCausalLM";
    case Architecture::Qwen3_5Moe:
        return "Qwen3_5MoeForCausalLM";
    case Architecture::Qwen4:
        return "Qwen4ExpForCausalLM";
    case Architecture::MuseGlimmer:
        return "MuseGlimmerForConditionalGeneration";
    case Architecture::Inkling2Loop:
        return "Inkling2LoopForCausalLM";
    case Architecture::Mistral5:
        return "MistralLarge5ForCausalLM";
    }
    return {};
}

} // namespace infernix::models
