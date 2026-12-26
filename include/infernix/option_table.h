#pragma once

// Which model kinds each launch option applies to (CU-04): the one table the Engine's starts, infernix-serve and
// the launcher read. An option the table does not name applies to every model. A row's `enforced` kinds are those
// whose start refuses the option, when given, through this table (refuse_inapplicable_options); its `passes` kinds are
// those whose start takes it although it does nothing there or only the load refuses it. Every other kind it does not
// apply to refuses it in its own words (--no-cuda-graph on the Qwen4 family). Only the Qwen families pass options
// beyond a stated exception: a new model's start enforces what does not apply to it (test_option_matrix). The launcher
// reads the table from `infernix-serve --option-table` (option_table_json), so it never keeps a copy; what an artifact
// holds (vision, a proposal head, a drafter) stays the launcher's own question. The kinds: model_kinds.h.

#include "infernix/model_kinds.h"
#include "infernix/types/options.h"

#include <vector>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace infernix {

inline constexpr OptionModels kQwen35Models = option_models(OptionModel::Qwen35Dense) |
                                              option_models(OptionModel::Qwen35Moe) |
                                              option_models(OptionModel::Qwen35MoeOffloaded);
inline constexpr OptionModels kQwen4Models = option_models(OptionModel::FlashNext) | option_models(OptionModel::Qwen4Moe);
inline constexpr OptionModels kQwenModels  = kQwen35Models | kQwen4Models;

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
    // The kinds it does not apply to whose option checks take it all the same: unused there, or refused by the load.
    OptionModels passes = 0;
};

[[nodiscard]] std::span<const OptionRule> option_rules() noexcept;
// The rule naming `flag`, or null (it applies to every model).
[[nodiscard]] const OptionRule* option_rule(std::string_view flag) noexcept;
[[nodiscard]] bool option_applies(std::string_view flag, OptionModel model) noexcept;

// Refuses (std::invalid_argument) the first option of `options` given to a model the table says it does not apply to
// and whose start enforces it there: a start that can only narrow the model to `possible` kinds refuses an option
// only when it applies to none of them and every one of them enforces it. The message is `prefix` + flag + " " + why.
void refuse_inapplicable_options(const EngineOptions& options, OptionModels possible, std::string_view prefix);

// The options of `options` given to a model whose start takes them although they do nothing there (`passes`), as sentences for a
// warning: "--ngram-volume has no effect on this model: it configures ...".
[[nodiscard]] std::vector<std::string> options_without_effect(const EngineOptions& options, OptionModels possible);

// A front end's own option (infernix-serve's, the CLI's; a row without `given`), and whether it was asked for.
struct GivenOption {
    std::string_view flag;
    bool given = false;
};
// As refuse_inapplicable_options, for options Engine options cannot express.
void refuse_given_options(std::span<const GivenOption> options, OptionModels possible, std::string_view prefix);

// {"models": [names in OptionModel order], "kinds": [{"name", "model_type", "architecture", "offloaded_experts"}],
// "options": [{"flag", "applies": [names], "why"}]}: infernix-serve --option-table's output, which the launcher reads.
[[nodiscard]] std::string option_table_json();

} // namespace infernix
