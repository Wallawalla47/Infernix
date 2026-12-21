#pragma once

// Which model kinds each launch option applies to (CU-04): the one table the Engine's starts, infernix-serve and
// the launcher read. An option the table does not name applies to every model. A row's `enforced` kinds are those
// whose start refuses the option, when given, through this table (refuse_inapplicable_options; Inkling 2 refuses
// every option it has nothing to apply to); elsewhere an inapplicable option is refused where its family checks it
// (a LoRA on a MoE model at its binding, --no-cuda-graph on the Qwen4 family) or, as on the Qwen families, accepted
// and unused. The launcher reads the table from `infernix-serve --option-table` (option_table_json), so it never
// keeps a copy; what an artifact holds (vision, a proposal head, a drafter) stays the launcher's own question.

#include "infernix/types.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace infernix {

// The model kinds, by the architecture and expert placement a start can tell.
enum class OptionModel : std::uint8_t {
    Qwen35Dense,        // qwen3_5_text: the 27Bs
    Qwen35Moe,          // qwen3_5_moe_text, experts resident: the 35B-A3B
    Qwen35MoeOffloaded, // qwen3_5_moe_text, experts offloaded: the 122B-A10B
    FlashNext,          // qwen4_exp_text: Qwen3.8-Flash-Next
    Qwen4Moe,           // qwen4_moe_text: Qwen4-35B-A3B (experts resident, or offloaded by option)
    Inkling2,           // inkling2_loop_text
    Mistral5,           // mistral_large5
    MuseGlimmer,        // muse_glimmer_text: Muse Glimmer 1.5 30B
};
inline constexpr std::size_t kOptionModels = 8;

using OptionModels = std::uint32_t;
[[nodiscard]] constexpr OptionModels option_models(OptionModel model) noexcept {
    return OptionModels{1} << static_cast<unsigned>(model);
}
inline constexpr OptionModels kQwen35Models = option_models(OptionModel::Qwen35Dense) |
                                              option_models(OptionModel::Qwen35Moe) |
                                              option_models(OptionModel::Qwen35MoeOffloaded);
inline constexpr OptionModels kQwen4Models = option_models(OptionModel::FlashNext) | option_models(OptionModel::Qwen4Moe);
inline constexpr OptionModels kQwenModels  = kQwen35Models | kQwen4Models;

[[nodiscard]] std::string_view option_model_name(OptionModel model) noexcept;

struct OptionRule {
    std::string_view flag;
    OptionModels applies  = 0; // the kinds the option applies to
    OptionModels enforced = 0; // the kinds whose start refuses it through this table (none of `applies`)
    // Why the option does not apply, after its flag in a refusal ("--expert-csf applies to models with offloaded
    // experts; ...").
    std::string_view why;
    // Whether Engine options ask for it (a value other than the default); null: the option is infernix-serve's own,
    // which the server checks (serve::refuse_unsupported_options).
    bool (*given)(const EngineOptions&) = nullptr;
};

[[nodiscard]] std::span<const OptionRule> option_rules() noexcept;
// The rule naming `flag`, or null (it applies to every model).
[[nodiscard]] const OptionRule* option_rule(std::string_view flag) noexcept;
[[nodiscard]] bool option_applies(std::string_view flag, OptionModel model) noexcept;

// Refuses (std::invalid_argument) the first option of `options` given to a model the table says it does not apply to
// and whose start enforces it there: a start that can only narrow the model to `possible` kinds refuses an option
// only when it applies to none of them and every one of them enforces it. The message is `prefix` + flag + " " + why.
void refuse_inapplicable_options(const EngineOptions& options, OptionModels possible, std::string_view prefix);

// A front end's own option (infernix-serve's, the CLI's; a row without `given`), and whether it was asked for.
struct GivenOption {
    std::string_view flag;
    bool given = false;
};
// As refuse_inapplicable_options, for options Engine options cannot express.
void refuse_given_options(std::span<const GivenOption> options, OptionModels possible, std::string_view prefix);

// {"models": [names in OptionModel order], "options": [{"flag", "applies": [names], "why"}]}: infernix-serve
// --option-table's output, which the launcher reads.
[[nodiscard]] std::string option_table_json();

} // namespace infernix
