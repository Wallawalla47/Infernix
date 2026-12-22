#pragma once

// The model kinds Infernix runs, and what the front ends need to know of each before its Engine starts: the one
// statement of these facts for the option table (option_table.h), the command lines, infernix-serve and, through
// `infernix-serve --option-table`, the launcher. A new model kind is one enumerator and one row here.
//
// Only facts of the kind belong here. What one artifact holds or was trained with (its native context, a drafter,
// vision, its formats) is read from the artifact.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace infernix {

// By the architecture and the expert placement a start can tell.
enum class OptionModel : std::uint8_t {
    Qwen35Dense,        // the 27Bs
    Qwen35Moe,          // experts resident: the 35B-A3B
    Qwen35MoeOffloaded, // experts offloaded: the 122B-A10B
    FlashNext,          // Qwen3.8-Flash-Next
    Qwen4Moe,           // Qwen4-35B-A3B (experts resident, or offloaded by option)
    Inkling2,
    Mistral5,    // Mistral 5 Nano
    MuseGlimmer, // Muse Glimmer 1.5 30B
};
inline constexpr std::size_t kOptionModels = 8;

using OptionModels = std::uint32_t;
[[nodiscard]] constexpr OptionModels option_models(OptionModel model) noexcept {
    return OptionModels{1} << static_cast<unsigned>(model);
}

struct ModelKind {
    OptionModel model;
    std::string_view name;           // in the option table's JSON and the launcher
    std::string_view model_type;     // the artifact's text component's
    std::string_view architecture;   // the artifact's text component's one name
    bool offloaded_experts = false;  // tells apart the two kinds one model_type has
    std::string_view refusal_prefix; // before a refused option in the family's start; empty: none
    // Sampling and prompt bounds the command lines check before the artifact is opened.
    std::int32_t maximum_top_k          = 20;
    std::uint32_t prefill_multiple      = 128; // --prefill-chunk N is a multiple of it
    std::uint32_t maximum_prefill_chunk = 0;   // 0: the start's own bound
    // Whether the CLI and the server name an expert cache state beside the artifact when none is given.
    bool default_expert_state = true;
    // Whether the server reports the options the Engine settled in place of the ones it was given.
    bool server_reports_settled_options = false;
};

inline constexpr std::array<ModelKind, kOptionModels> kModelKinds = {{
    {OptionModel::Qwen35Dense, "qwen35-dense", "qwen3_5_text", "Qwen3_5ForCausalLM"},
    {OptionModel::Qwen35Moe, "qwen35-moe", "qwen3_5_moe_text", "Qwen3_5MoeForCausalLM"},
    {OptionModel::Qwen35MoeOffloaded, "qwen35-moe-offloaded", "qwen3_5_moe_text", "Qwen3_5MoeForCausalLM", true},
    {OptionModel::FlashNext, "flash-next", "qwen4_exp_text", "Qwen4ExpForCausalLM"},
    {OptionModel::Qwen4Moe, "qwen4-moe", "qwen4_moe_text", "Qwen4MoeForCausalLM"},
    {OptionModel::Inkling2, "inkling2", "inkling2_loop_text", "Inkling2LoopForCausalLM", false, "Inkling 2: "},
    {OptionModel::Mistral5, "mistral5", "mistral_large5", "MistralLarge5ForCausalLM", false, "Mistral 5: "},
    {.model                          = OptionModel::MuseGlimmer,
     .name                           = "muse-glimmer",
     .model_type                     = "muse_glimmer_text",
     .architecture                   = "MuseGlimmerForConditionalGeneration",
     .refusal_prefix                 = "Muse Glimmer 1.5: ",
     .maximum_top_k                  = 64, // its published sampling
     .prefill_multiple               = 1,
     .maximum_prefill_chunk          = 2048,
     .default_expert_state           = false,
     .server_reports_settled_options = true},
}};
static_assert([] {
    for (std::size_t i = 0; i < kModelKinds.size(); ++i) {
        const ModelKind& kind = kModelKinds[i];
        if (static_cast<std::size_t>(kind.model) != i || kind.name.empty() || kind.model_type.empty() || kind.architecture.empty()) {
            return false;
        }
    }
    return true;
}(), "kModelKinds holds one named row a kind, in the enumerators' order");

[[nodiscard]] constexpr const ModelKind& model_kind(OptionModel model) noexcept {
    return kModelKinds[static_cast<std::size_t>(model)];
}

// The kinds of an artifact whose text component names `architecture`; 0 for an unknown one.
[[nodiscard]] constexpr OptionModels option_models_of_architecture(std::string_view architecture) noexcept {
    OptionModels out = 0;
    for (const ModelKind& kind : kModelKinds) {
        if (kind.architecture == architecture) { out |= option_models(kind.model); }
    }
    return out;
}

// The first kind of `architecture`, whose command-line bounds every kind of it shares; null for an unknown one.
[[nodiscard]] constexpr const ModelKind* model_kind_of_architecture(std::string_view architecture) noexcept {
    for (const ModelKind& kind : kModelKinds) {
        if (kind.architecture == architecture) { return &kind; }
    }
    return nullptr;
}

} // namespace infernix
