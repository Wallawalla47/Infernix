#pragma once

#include "infernix/types/basic.h"
#include "infernix/types/cancellation.h"
#include "infernix/types/prompt.h"
#include "infernix/types/request.h"
#include "runtime/speculative/ngram.h"
#include "models/qwen3_5/frontend/output_session.h"
#include "models/registry.h"
#include "runtime/contract/request.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::models::qwen3_5 {

[[nodiscard]] ModelSamplingDefaults default_sampling(Architecture architecture);
// The presets of a text resource sampling.json: {"thinking": {...}, "non_thinking": {...}, "source": "..."}
// with temperature, top_k, top_p, min_p, presence_penalty and frequency_penalty each (repetition_penalty 1
// accepted). Throws std::invalid_argument on a missing, unknown or out-of-domain value.
[[nodiscard]] ModelSamplingDefaults sampling_presets(std::string_view json);

struct FrontendOptions {
    std::filesystem::path chat_template_path;
    std::size_t grammar_cache_bytes        = 256ULL * 1024 * 1024;
    Architecture architecture              = Architecture::Qwen3_5;
    bool vision_enabled                    = true;
    std::uint32_t max_context              = 2'048;
    std::size_t media_cache_bytes          = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes           = kDefaultMediaLiveBytes;
    std::uint32_t media_preprocess_threads = 0;
    // Cap on merged tokens a single image/video item may contribute; 0 leaves the
    // processor defaults untouched.
    std::uint32_t vision_max_merged_tokens = 32768;
    // Copy drafting reads the prompt: its numbered tool listings are prepared as sources of their own.
    bool ngram_sources_enabled             = false;
    // And preparation builds the request's index over the prompt and them (Qwen4's Program builds its own).
    bool ngram_index_enabled               = true;
    bool ngram_archive_enabled             = false;
    // End-of-thinking message injected when a request hits its thinking budget. Empty
    // preserves the built-in canonical control suffix; at startup the message is closed as
    // the chat template closes thinking (ReasoningFormat::close), a close it already ends
    // with, in any spelling, giving way to the template's.
    std::string thinking_budget_message;
    // The model runs LoopCD-Hidden (a loop adapter with --loop-cd-omega): a chat prompt that does not open in reasoning
    // is marked to run without it (PreparedPromptData::loop_cd_off).
    bool loop_cd = false;
    // A loop adapter's depths (0 without one): the deepest a prompt may name and the default.
    std::uint32_t loop_max_passes     = 0;
    std::uint32_t loop_default_passes = 0;
    // A loop adapter that runs every request at the server's depth (Qwen4): a request may name only loop_max_passes
    // (0: the adapter's own, so none), and no prompt carries a depth.
    bool loop_fixed_depth = false;
};

struct FrontendResources;
struct PreparedPromptData;
class Frontend;
class FrontendTestAccess;
class PreparedPromptAccess;

class PreparedPrompt {
public:
    PreparedPrompt() noexcept;
    ~PreparedPrompt();
    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;

    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] PromptSummary summary() const;
    [[nodiscard]] PromptPreparationStats preparation_stats() const noexcept;
    // The prompt's target token ids, as the Engine will process them; empty for an empty prompt.
    [[nodiscard]] std::span<const TokenId> token_ids() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept;
    [[nodiscard]] std::unique_ptr<runtime::speculative::NgramArchive::Request> bind_ngram(runtime::speculative::NgramArchive& archive,
                                                                    const NgramSessionHints& hints);

private:
    explicit PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept;
    std::unique_ptr<PreparedPromptData> data_;

    friend class Frontend;
    friend class FrontendTestAccess;
    friend class PreparedPromptAccess;
};

class Frontend {
public:
    Frontend(const Frontend&);
    Frontend& operator=(const Frontend&);
    Frontend(Frontend&&) noexcept;
    Frontend& operator=(Frontend&&) noexcept;
    ~Frontend();

    [[nodiscard]] PreparedPrompt prepare(PromptInput input,
                                         const PreparationControl& control = {}) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control = {}) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity = true) const;
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;
    [[nodiscard]] std::string detokenize(std::span<const TokenId> token_ids) const;
    // The same ids decoded without the UTF-8 validation a cut window can fail.
    [[nodiscard]] std::string detokenize_bytes(std::span<const TokenId> token_ids) const;
    // The output positions a thinking budget needs past itself with this frontend's control (PromptSummary::
    // thinking_close_tokens; the same count validate_generation_capacity checks).
    [[nodiscard]] std::uint32_t thinking_close_tokens() const;
    [[nodiscard]] ChatTokens tokenize_chat(PromptInput input) const;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const;
    [[nodiscard]] OutputSession
    make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
                        const OutputOptions& output                       = {},
                        const ThinkingControlOptions& thinking            = {},
                        const std::optional<OutputConstraint>& constraint = {},
                        const ToolChoice& tool_choice                     = {}) const;
    // Builds the constraint compiler's vocabulary index now instead of at the first constrained
    // request, which otherwise pays it before its prefill starts. Callable from any thread and
    // more than once; a constrained request that arrives while it runs waits for it.
    void warm_constraints() const;
    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept;
    [[nodiscard]] const ModelSamplingDefaults& sampling_defaults() const noexcept;
    // Which instruction positions the active chat template renders. prepare() and count_tokens()
    // lower an instruction turn that arrived in an unsupported position to a role the template does
    // render, keeping text and position, instead of failing the request.
    [[nodiscard]] ChatTemplateRoleSupport chat_template_role_support() const noexcept;
    // The processor's image sizing (all zero without vision).
    [[nodiscard]] VisionImageBudget vision_image_budget() const noexcept;

private:
    class Impl;
    explicit Frontend(std::shared_ptr<const Impl> impl) noexcept;
    std::shared_ptr<const Impl> impl_;

    friend class FrontendTestAccess;
    friend Frontend make_frontend(const FrontendResources& resources, FrontendOptions options);
};

[[nodiscard]] Frontend make_frontend(const FrontendResources& resources, FrontendOptions options);

} // namespace infernix::models::qwen3_5
