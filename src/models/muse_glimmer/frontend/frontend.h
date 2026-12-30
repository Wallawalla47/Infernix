#pragma once

#include "infernix/types/basic.h"
#include "infernix/types/cancellation.h"
#include "infernix/types/prompt.h"
#include "infernix/types/request.h"
#include "models/muse_glimmer/vision/prompt_media.h"
#include "models/muse_glimmer/frontend/output_session.h"
#include "runtime/prefix_cache/tap_planner.h"
#include "runtime/speculative/ngram.h"
#include "runtime/speculative/record_predictor.h"

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace infernix::models::muse_glimmer {

struct FrontendResources {
    std::string tokenizer_json;
    std::string tokenizer_config_json;
    std::string generation_config_json;
    std::string chat_template;
};

struct FrontendOptions {
    std::uint32_t max_context = 2048;
    std::string thinking_budget_message; // what a used-up thinking budget writes before it closes the reasoning
    std::size_t grammar_cache_bytes = 256ULL << 20;
    bool vision                  = false; // images and videos are accepted
    std::size_t media_cache_bytes = kDefaultMediaCacheBytes; // processed images and videos kept for later prompts
    std::size_t media_live_bytes  = kDefaultMediaLiveBytes;  // those and every request's together; one prompt's fit in it
    std::uint32_t media_preprocess_threads = 0;              // 0: automatic
    bool ngram_archive           = false; // prompts name their messages for the session's copy archive
    bool exact_budget            = false; // OutputSession::Settings::exact_budget
    bool listings                = false; // prompts carry extra copy sources from messages
};

// The most tokens of PreparedPromptData::reply_header.
inline constexpr std::uint32_t kMostReplyHeader = 4;

struct PreparedPromptData {
    std::vector<TokenId> token_ids;
    // What the reply is likeliest to begin with after the generation opener `<|start|>assistant`: ` to=self<|message|>`, at every
    // effort. Empty where the prompt has opened the message, or is raw.
    std::vector<TokenId> reply_header;
    std::vector<TokenId> answer_header; // likely recipient after a budget closes the reasoning
    std::shared_ptr<const ToolDeclarations> tools;
    PromptPreparationStats stats;
    bool raw_prompt    = false;
    bool answer_opened = false; // the prompt ends inside the answer
    // The prefix cache's view of the prompt (runtime/prefix_cache): a lookup key and, with media, an extra key a full block,
    // the positions later prompts are likely to diverge at, and the spans no snapshot may end in (an item, and the rest of the
    // block it begins in: a snapshot there would be known by its tokens, which are every image's of that size).
    bool reusable = true;
    std::vector<std::uint64_t> block_hashes, block_extras;
    std::shared_ptr<const std::vector<PromptMedia>> media; // in prompt order; null without any
    std::vector<std::uint64_t> media_keys;                 // the key of the items through each one
    std::vector<runtime::prefix_cache::TapHint> shared_ends; // where prompts that share a beginning are likely to part
    std::vector<runtime::prefix_cache::TapHint> tap_hints;
    std::vector<runtime::prefix_cache::TapExclusion> media_exclusions;
    // The messages later requests of the session may copy from, and what this one may copy of the earlier ones' (bind_ngram).
    struct CopySource {
        std::uint32_t begin = 0, end = 0;
        runtime::speculative::NgramSourceKind kind{};
    };
    std::vector<CopySource> copy_sources;
    std::vector<std::vector<TokenId>> listings; // extra copy sources from messages (ngram_listings.h)
    std::shared_ptr<const runtime::speculative::RecordSources> records; // for the reply's lists (record_predictor.h); null: none
    std::shared_ptr<const runtime::speculative::NgramSnapshot> copy_snapshot;
    [[nodiscard]] bool can_restore(std::uint32_t frontier) const noexcept {
        for (const auto& span : media_exclusions) {
            if (span.begin < frontier && frontier < span.end) { return false; }
        }
        return true;
    }
    // Fills the keys and hints from token_ids and shared_ends: every message start is a boundary, and the last one the generation opener.
    void identify();
};

class PreparedPrompt {
public:
    PreparedPrompt() noexcept = default;
    explicit PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept : data_(std::move(data)) {}
    [[nodiscard]] PromptSummary summary() const;
    [[nodiscard]] PromptPreparationStats preparation_stats() const noexcept;
    [[nodiscard]] std::span<const TokenId> token_ids() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return bool(data_); }
    [[nodiscard]] const PreparedPromptData& data() const { return *data_; }
    [[nodiscard]] std::unique_ptr<PreparedPromptData> take() && noexcept { return std::move(data_); }
    // Fixes what the request may copy of its session's, and stages its own messages. Null without a session key.
    [[nodiscard]] std::unique_ptr<runtime::speculative::NgramArchive::Request> bind_ngram(
        runtime::speculative::NgramArchive& archive, const NgramSessionHints& hints);

private:
    std::unique_ptr<PreparedPromptData> data_;
};

class Frontend {
public:
    explicit Frontend(const FrontendResources& resources, FrontendOptions options = {});

    [[nodiscard]] PreparedPrompt prepare(PromptInput input, const PreparationControl& control = {}) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input, const PreparationControl& control = {}) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids, bool allow_prefix_identity = true) const;
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;
    [[nodiscard]] std::string detokenize(std::span<const TokenId> token_ids) const;
    [[nodiscard]] std::string detokenize_bytes(std::span<const TokenId> token_ids) const;
    [[nodiscard]] ChatTokens tokenize_chat(PromptInput input) const;
    [[nodiscard]] OutputSession make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
        const OutputOptions& output = {}, const ThinkingControlOptions& thinking = {},
        const std::optional<OutputConstraint>& constraint = {}, const ToolChoice& tool_choice = {}) const;

    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept;
    [[nodiscard]] const ModelSamplingDefaults& sampling_defaults() const noexcept;
    [[nodiscard]] ChatTemplateRoleSupport chat_template_role_support() const noexcept { return {}; }
    [[nodiscard]] VisionImageBudget vision_image_budget() const noexcept;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const;
    // The output positions a thinking budget needs past itself: the reasoning's opener, the control and one model token.
    [[nodiscard]] std::uint32_t thinking_close_tokens() const noexcept;
    void warm_constraints() const;

    struct Rendered {
        std::string text;
        std::vector<TokenId> ids;
        // Each cache marker's place: the tokens before it that no text after it can change, its media items as one token each.
        std::vector<std::optional<std::size_t>> marks;
    };
    [[nodiscard]] Rendered render(const PromptInput& input, bool add_generation_prompt = true,
                                  const PreparationControl& control = {}) const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

} // namespace infernix::models::muse_glimmer
