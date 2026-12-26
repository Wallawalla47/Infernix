#pragma once

// Which infernix-serve options each model takes: the one owner of that question in the launcher. The Configure form
// reads it through the library's `option_support`, and the default arguments, the launch, the preview and the fit plan
// apply it, so they cannot disagree. Which model kinds an option applies to is the Engine's option table
// (include/infernix/option_table.h), read from the infernix-serve the launcher runs (`--option-table`, ServeOptions);
// what the artifact holds (vision, a proposal head, a drafter, its expert formats) is decided here. A model type the
// launcher does not know is not restricted: infernix-serve is the one to say. A server that gives no table is an error
// (ServeOptions::error), and the launcher loads nothing with it.

#include "launcher/args.h"
#include "launcher/artifact_scan.h"
#include "launcher/serve_help.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::launcher {

// The most positions infernix-serve serves (a context past it is refused, YaRN or not).
inline constexpr std::uint64_t kMaxContextPositions = 1048576;

enum class ModelKind {
    Qwen35Dense,        // qwen3_5_text: the 27Bs
    Qwen35Moe,          // qwen3_5_moe_text with resident experts: the 35B-A3B
    Qwen35MoeOffloaded, // qwen3_5_moe_text with offloaded experts: the 122B-A10B
    FlashNext,          // the Qwen4 implementation: qwen4_exp_text (Qwen3.8-Flash-Next, offloaded experts) and
                        // qwen4_moe_text (Qwen4-35B-A3B, resident experts)
    Inkling2,           // inkling2_loop_text
    Mistral5,           // mistral_large5
    MuseGlimmer,        // muse_glimmer_text
    Unknown,
};

// The launcher's own rules by kind (what an artifact's formats, drafters and experts let it take). A kind the server's
// table names and this does not is a failed launcher check, not a model without rules.
[[nodiscard]] ModelKind model_kind(const ScannedModel& model);

// Whether this model takes the option at all (its kind, by `table`, and what the artifact holds: vision, a proposal
// head, ...).
[[nodiscard]] bool supports_option(const OptionTable& table, const ScannedModel& model, std::string_view flag);

// The --spec values this model takes (off and auto always; each drafter it bundles or, on Flash-Next, can be given).
[[nodiscard]] std::vector<std::string> spec_values(const ScannedModel& model);

// The --weights sets this model takes, its default first: Mistral 5's three; a Qwen4-35B-A3B artifact with 16-bit dense
// layers runs as stored or as a Dense8 version of it. Empty where it takes none (a Dense8 artifact, any other model).
[[nodiscard]] std::vector<std::string> weight_sets(const ScannedModel& model);

// Whether an option keeps a model's routed experts offloaded where they would otherwise stay resident (Qwen4-35B-A3B's
// NVFP4 artifacts): --expert-csf, a non-zero --expert-tail-skip, --expert-stripe or an --expert-ram-mib size.
[[nodiscard]] bool keeps_experts_offloaded(const Args& args);

// Whether these launch parameters leave a prefix cache that --prefix-cache-file can save: infernix-serve refuses that
// option without prefix reuse (--no-prefix-reuse) and without the Host tier it saves (--host-context-mib 0), and a
// scoring server (--causal-scoring) has no prefix cache.
[[nodiscard]] bool saves_prefix_cache(const Args& args);

// Whether infernix-serve refuses these launch parameters for their --host-context-mib 0: every family but Qwen3.5's keeps
// the prefix cache's snapshots in RAM alone.
[[nodiscard]] bool refuses_zero_host_tier(const ScannedModel& model, const Args& args);

// Whether this model, with these launch parameters, takes --max-context auto: offloaded experts (an offloaded model, or
// keeps_experts_offloaded) share the VRAM the KV pool would take, so infernix-serve refuses it there.
[[nodiscard]] bool supports_context_auto(const ScannedModel& model, const Args& args = {});

// Removes every option this model does not take, and a --spec, --kv-dtype or --max-context value it refuses (the server's default
// then applies). Returns the removed options, each once and in order.
std::vector<std::string> strip_unsupported_options(const OptionTable& table, Args& args, const ScannedModel& model,
                                                   const TakesValue& takes_value = {});

// The form's view of unsupported flags, speculative backends, FP8-blocked KV and automatic context support.
[[nodiscard]] nlohmann::json option_support_json(const OptionTable& table, const ScannedModel& model);

} // namespace infernix::launcher
