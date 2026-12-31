#pragma once

// Mistral 5's frontend (design docs/maintainer/mistral5_nano-design.md §15): chat requests encoded by the native port
// of mistral-common's v15 encoding (chat_encoding.h), the reasoning-effort mapping, and each turn's output session
// (output_session.h).
//
// This slice prepares conversations (system/developer, user, assistant with reasoning and tool calls, tool results)
// for a new assistant turn, a continued final assistant message, or the next turn's history (the Engine's idle
// prefill), with listed, deferred, withdrawn and client-kept tool names; tool calls free or under a tool policy, and
// output under a content constraint (constraints.h); and the answer opener of /v1/decide (PromptOptions::open_answer:
// the prompt ends with an empty [THINK][/THINK], owner decision 2026-12-18, so the reply's next token is the answer's).
// A JSON response format (PromptOptions::response_format) also becomes the prompt's json_schema model setting
// (chat_encoding.h). preserve_thinking and loop_passes select nothing here: the encoding renders the reasoning the
// history carries, and the model has no loop adapter.
//
// Images (FrontendOptions::vision; refused without it, and video always): user and tool images take their grids from
// their geometry before any pixel is decoded (the context check, count_tokens and tokenize_chat decode nothing), under
// each request's long-side cap and the image budget (image.h's request_grid). prepare then decodes each in encoded
// order, which is not the request's when a turn's tool results are reordered, and keys the prefix cache by its pixels.

#include "infernix/types/basic.h"
#include "infernix/types/cancellation.h"
#include "infernix/types/prompt.h"
#include "infernix/types/request.h"
#include "models/mistral5/frontend/chat_encoding.h"
#include "models/mistral5/frontend/constraints.h"
#include "models/mistral5/frontend/output_session.h"
#include "runtime/prefix_cache/tap_planner.h"
#include "runtime/speculative/ngram.h"
#include "runtime/speculative/record_predictor.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace infernix::models::mistral5 {

struct FrontendResources {
    std::shared_ptr<const text::Tokenizer> tokenizer; // tekken v15 (TokenizerPipeline::Tekken)
};

// The tokenizer of an artifact's tekken.json.
[[nodiscard]] std::shared_ptr<const text::Tokenizer> load_tokenizer(std::string_view tekken_json);

struct FrontendOptions {
    std::uint32_t max_context = 2'048;
    // Thinking text injected before [/THINK] when a request reaches its thinking budget; empty injects [/THINK] alone.
    std::string thinking_budget_message;
    // --chat-template: the Jinja source that replaces the native encoding (chat_template.h); empty: none.
    std::string chat_template;
    // The constraint compiler's cache of compiled grammars (EngineOptions::grammar_cache_bytes).
    std::size_t grammar_cache_bytes = 0;
    // --vision: the tower's config (images accepted) and an image's budget of cells (--vision-max-merged, positive;
    // image.h's fit_image). The reference's own cap holds an image to 55 x 55 cells.
    std::optional<VisionConfig> vision;
    std::uint32_t vision_max_cells = 32768;
    // The processed images kept for later requests, the bytes all requests and the cache may hold, and the threads
    // that prepare them, 0 for the host's share (--media-cache-mib, --media-live-mib, --media-preprocess-threads).
    std::size_t media_cache_bytes          = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes           = kDefaultMediaLiveBytes;
    std::uint32_t media_preprocess_threads = 0;
    bool listings                          = false; // prompts carry extra copy sources from messages
};

// One image of a prompt: its tokens [first_token, first_token + tokens) and its processed pixels, which the media
// cache and other requests may share.
struct PromptImage {
    std::uint32_t first_token = 0;
    std::uint32_t tokens      = 0;
    std::shared_ptr<const ProcessedImage> image;
    std::uint64_t cumulative_key = 0;
};

// The model setting of a request's thinking options (owner decision 2026-12-18): reasoning_effort minimal and low ->
// low, medium and high -> high, xhigh and max -> max; unset -> high, the model's default. The same names are taken
// from chat_template_kwargs (reasoning_effort, a string; the typed field wins), whose only other key is
// enable_thinking (with --chat-template too). "none" and thinking off (enable_thinking false) throw std::invalid_argument: the model has no
// reasoning-off mode, and the message names low, its fastest effort. With an opened answer (open_answer, /v1/decide,
// whose empty [THINK] block is how its reasoning is off) they take the setting low.
[[nodiscard]] Effort resolve_effort(const PromptOptions& options);

// The tools a prompt makes callable: the listed ones the conversation did not withdraw, then the deferred ones.
struct PromptTools {
    std::unordered_set<std::string> names;
    std::unordered_map<std::string, std::vector<std::string>> required; // of each name, the properties its schema requires
    std::vector<DeclaredTool> tools; // in declaration order (the constrained route's)
    bool open = false;               // the client keeps its own tools: any well-formed name is a call
};

// What the client sent back before a new text question. A first question or
// one with tools may be followed by either a complete or a shortened reply.
enum class ReplyHistory : std::uint8_t { None, Unknown, Answer, WithReasoning };

struct PreparedPromptData {
    std::vector<TokenId> token_ids;
    TokenId inst = -1, inst_end = -1;
    bool gateable = false, gate_thinking = true;
    ReplyHistory history = ReplyHistory::None;
    // Nonzero for a structured call proposal in listings.front(). The
    // marker, name and argument marker must already have been emitted.
    std::uint16_t call_header = 0;
    // Control IDs occur only at actual message boundaries in v15.
    // Stop at the scoring boundary even if the continuation has turns.
    [[nodiscard]] std::vector<std::uint32_t> user_ends(std::size_t limit) const;
    std::shared_ptr<const PromptTools> tools; // null: nothing is callable
    std::vector<PromptImage> images;          // in prompt order
    // Prefix-cache lookup keys over token_ids (runtime/prefix_cache/block_hash.h), one per full block, and with images
    // one extra key per full block: the cumulative key of every image that begins before the block's end (its tokens
    // are the same for every image of its grid).
    std::vector<std::uint64_t> block_hashes;
    std::vector<std::uint64_t> block_extras;
    // Message starts, the leading system block's last message and end, the model settings' start (they differ between
    // requests that share the system prompt and tools), and a continued message's start (tap_planner.h).
    std::vector<runtime::prefix_cache::TapHint> tap_hints;
    std::vector<runtime::prefix_cache::TapExclusion> media_exclusions;
    // Extra copy sources from messages, including the JSON spelling of tool arguments (ngram_listings.h).
    std::vector<std::vector<TokenId>> listings;
    std::shared_ptr<const runtime::speculative::RecordSources> records; // for the reply's lists (record_predictor.h); null: none
    [[nodiscard]] bool can_restore(std::uint32_t frontier) const noexcept;
    void include_draft_successors();
    // The block extras of this prompt followed by generated tokens, as the
    // prompt of a later turn that repeats them has (with drafts: after
    // include_draft_successors).
    [[nodiscard]] std::vector<std::uint64_t> ledger_extras(std::span<const TokenId> tokens, bool drafts) const;
    bool reusable = true; // false: neither reuses nor publishes cached state (prepare_tokens without identity)
    // The prompt ends inside an open [THINK] (a continued final message holding reasoning alone): the turn starts in
    // reasoning.
    bool reasoning_opened = false;
    // The prompt ends with the empty [THINK][/THINK] (PromptOptions::open_answer): the reply is its answer.
    bool answer_opened = false;
    TokenId turn_end = -1; // predicted stop for a chat turn, absent for raw tokens
    PromptPreparationStats stats;
};

class PreparedPrompt {
public:
    PreparedPrompt() noexcept = default;
    explicit PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept : data_(std::move(data)) {}

    [[nodiscard]] PromptSummary summary() const;
    [[nodiscard]] PromptPreparationStats preparation_stats() const noexcept;
    [[nodiscard]] std::span<const TokenId> token_ids() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return data_ != nullptr; }
    [[nodiscard]] const PreparedPromptData& data() const { return *data_; }
    [[nodiscard]] std::unique_ptr<PreparedPromptData> take() && noexcept { return std::move(data_); }
    [[nodiscard]] std::unique_ptr<runtime::speculative::NgramArchive::Request>
    bind_ngram(runtime::speculative::NgramArchive& archive, const NgramSessionHints& hints) const {
        if (hints.reset) { archive.clear(hints.key); }
        const runtime::speculative::NgramSourceView source{token_ids()};
        return archive.begin(hints.key, {&source, 1}, {}, hints.parent, hints.parent_generation);
    }

private:
    std::unique_ptr<PreparedPromptData> data_;
};

class Frontend {
public:
    Frontend(const FrontendResources& resources, FrontendOptions options);

    [[nodiscard]] PreparedPrompt prepare(PromptInput input, const PreparationControl& control = {}) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input, const PreparationControl& control = {}) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids, bool allow_prefix_identity = true) const;
    // Ordinary text: a control token's spelling stays text (the tekken pipeline never recognises them in text).
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;
    [[nodiscard]] std::string detokenize(std::span<const TokenId> token_ids) const;
    [[nodiscard]] std::string detokenize_bytes(std::span<const TokenId> token_ids) const;
    [[nodiscard]] std::uint32_t thinking_close_tokens() const noexcept;
    // The chat's ids and which of them the model writes: each assistant message, its [THINK] block through its </s>.
    [[nodiscard]] infernix::ChatTokens tokenize_chat(PromptInput input) const;
    [[nodiscard]] OutputSession make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
                                                    const OutputOptions& output                       = {},
                                                    const ThinkingControlOptions& thinking            = {},
                                                    const std::optional<OutputConstraint>& constraint = {},
                                                    const ToolChoice& tool_choice                     = {}) const;
    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept;
    [[nodiscard]] const ModelSamplingDefaults& sampling_defaults() const noexcept;
    // The encoding renders a system message at any position the reference's validator accepts (developer messages
    // render as system messages); it refuses one after an assistant turn, as the reference does.
    [[nodiscard]] ChatTemplateRoleSupport chat_template_role_support() const noexcept { return {}; }
    [[nodiscard]] VisionImageBudget vision_image_budget() const noexcept;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const;
    // Builds the constraint compiler's vocabulary index (the Engine runs it beside startup).
    void warm_constraints() const;

    // The encoded ids, which of them the model writes, and the images' spans in encoded order (tests and tools).
    struct Encoded {
        Effort effort = Effort::High;
        std::vector<TokenId> ids;
        std::vector<std::uint8_t> generated;
        std::vector<ImageSpan> images;
    };
    [[nodiscard]] Encoded encode(const PromptInput& input) const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

} // namespace infernix::models::mistral5
