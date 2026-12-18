#include "models/mistral5/frontend/frontend.h"

#include "runtime/prefix_cache/block_hash.h"
#include "text/grammar.h"
#include "text/tokenizer.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::models::mistral5 {
namespace {

using Json  = nlohmann::ordered_json; // a tool's parameter schema keeps its order (the constrained route's)
using Clock = std::chrono::steady_clock;

[[noreturn]] void refuse_reasoning_off() {
    throw std::invalid_argument("Mistral 5 has no reasoning-off mode: reasoning_effort \"none\" and thinking off are "
                                "refused; use reasoning_effort \"low\", its fastest effort");
}

Effort model_effort(ReasoningEffort effort) {
    switch (effort) {
    case ReasoningEffort::None:
        refuse_reasoning_off();
    case ReasoningEffort::Minimal:
    case ReasoningEffort::Low:
        return Effort::Low;
    case ReasoningEffort::Medium:
    case ReasoningEffort::High:
        return Effort::High;
    case ReasoningEffort::XHigh:
    case ReasoningEffort::Max:
        return Effort::Max;
    }
    throw std::invalid_argument("unknown reasoning effort");
}

std::optional<ReasoningEffort> effort_named(std::string_view name) {
    for (const ReasoningEffort effort : {ReasoningEffort::None, ReasoningEffort::Minimal, ReasoningEffort::Low,
                                         ReasoningEffort::Medium, ReasoningEffort::High, ReasoningEffort::XHigh,
                                         ReasoningEffort::Max}) {
        if (reasoning_effort_name(effort) == name) { return effort; }
    }
    return std::nullopt;
}

Json parse_object(std::string_view json, std::string_view what) {
    Json value;
    try {
        value = Json::parse(json);
    } catch (const nlohmann::json::exception& error) {
        throw std::invalid_argument(std::string(what) + " is not valid JSON: " + error.what());
    }
    if (!value.is_object()) { throw std::invalid_argument(std::string(what) + " must be a JSON object"); }
    return value;
}

// A cancelled or expired request stops at the next stage boundary (as the other frontends).
void check_control(const PreparationControl* control, std::string_view stage) {
    if (control == nullptr) { return; }
    if (control->cancellation.requested()) {
        throw RequestError(RequestErrorKind::Cancelled, "inference request was cancelled during " + std::string(stage));
    }
    if (control->deadline != Clock::time_point{} && Clock::now() >= control->deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout, "inference request expired during " + std::string(stage));
    }
}

[[noreturn]] void context_exceeded(std::size_t tokens, std::uint32_t max_context) {
    throw RequestError(ContextLengthDetails{.prompt_tokens = tokens, .max_context = max_context, .exact = true});
}

} // namespace

Effort resolve_effort(const PromptOptions& options) {
    std::optional<ReasoningEffort> effort = options.reasoning_effort;
    std::optional<bool> thinking          = options.enable_thinking;
    if (!options.chat_template_kwargs_json.empty()) {
        // Mistral 5 has no chat template: the kwargs a client sends for a template's thinking switch are read here.
        const Json kwargs = parse_object(options.chat_template_kwargs_json, "chat_template_kwargs");
        for (const auto& [key, value] : kwargs.items()) {
            if (key == "reasoning_effort") {
                if (!value.is_string()) {
                    throw std::invalid_argument("chat_template_kwargs reasoning_effort must be an effort name");
                }
                const auto named = effort_named(value.get<std::string>());
                if (!named) {
                    throw std::invalid_argument("chat_template_kwargs reasoning_effort is not an effort name: " +
                                                value.get<std::string>());
                }
                if (!effort) { effort = named; }
            } else if (key == "enable_thinking") {
                if (!value.is_boolean()) { throw std::invalid_argument("chat_template_kwargs enable_thinking must be a boolean"); }
                if (!thinking) { thinking = value.get<bool>(); }
            } else {
                throw std::invalid_argument("Mistral 5 has no chat template: chat_template_kwargs takes reasoning_effort "
                                            "and enable_thinking only, not " +
                                            key);
            }
        }
    }
    // An opened answer's empty [THINK] block is how /v1/decide turns reasoning off (owner decision 2026-12-18): its
    // setting is then low, the fastest effort.
    const bool off = thinking == false || effort == ReasoningEffort::None;
    if (options.open_answer && off) { return Effort::Low; }
    if (thinking == false) { refuse_reasoning_off(); }
    return effort ? model_effort(*effort) : Effort::High;
}

struct Frontend::Impl {
    std::shared_ptr<const text::Tokenizer> tokenizer;
    mistral5::ChatTokens tokens;
    OutputMarkers markers;
    StopPolicy defaults;
    ModelSamplingDefaults sampling;
    std::shared_ptr<const std::vector<TokenId>> thinking_control;
    std::uint32_t max_context = 0;

    Impl(const FrontendResources& resources, const FrontendOptions& options)
        : tokenizer(resources.tokenizer), max_context(options.max_context),
          grammar_cache_bytes(options.grammar_cache_bytes) {
        if (tokenizer == nullptr) { throw std::invalid_argument("mistral5 frontend: no tokenizer"); }
        if (max_context == 0) { throw std::invalid_argument("frontend max_context must be nonzero"); }
        tokens  = mistral5::ChatTokens::of(*tokenizer);
        markers = {.think      = tokens.think,
                   .think_end  = tokens.think_end,
                   .tool_calls = tokens.tool_calls,
                   .args       = tokens.args,
                   .eos        = tokens.eos};
        defaults.token_ids = {tokens.eos};
        // The model card's one recommendation, for every effort: temperature 1, top_p 1, min_p 0.005, no top-k limit.
        const SamplingPreset preset{.temperature = 1.0F, .top_k = 0, .top_p = 1.0F, .min_p = 0.005F};
        sampling = {.thinking = preset, .non_thinking = preset, .full_vocabulary = true};
        std::vector<TokenId> control;
        if (!options.thinking_budget_message.empty()) {
            for (const int token : tokenizer->encode(options.thinking_budget_message, {.parse_added_tokens = false})) {
                control.push_back(token);
            }
        }
        control.push_back(tokens.think_end);
        thinking_control = std::make_shared<const std::vector<TokenId>>(std::move(control));
    }

    // The request's ids and generated flags. Next-turn history (the Engine's idle prefill of a finished turn): the
    // messages end with the reply, and probe messages follow it as the next request will (one empty tool result per call
    // when the reply calls tools, else an empty user message); the ids are cut after the probe's opener, [TOOL_RESULTS]
    // or [INST], the reply's last state then being where the next request departs.
    // `whole_chat`: tokenize_chat's chat, validated as a whole (chat_encoding.h).
    [[nodiscard]] Encoded encode(const PromptInput& input, const PreparationControl* control,
                                 bool whole_chat = false) const {
        check_control(control, "prompt preparation");
        const PromptOptions& options = input.options;
        if (options.open_answer && options.continuation != PromptContinuationMode::NewAssistantTurn) {
            throw std::invalid_argument("Mistral 5 opens the answer of a new assistant turn only");
        }
        for (const ChatMessage& message : input.messages) {
            for (const MessagePart& part : message.parts) {
                if (part.kind == MessagePartKind::Media) {
                    throw RequestError(RequestErrorKind::InvalidMedia,
                                       "Mistral 5 takes images with its vision frontend, which is not built yet");
                }
            }
        }
        ChatRequest request{.messages   = input.messages,
                            .tool_jsons = options.tool_jsons,
                            .effort     = resolve_effort(options),
                            .whole_chat = whole_chat};
        // The json_schema model setting: a JSON schema format's own schema, or any object or array for a JSON object.
        if (const auto& format = options.response_format) {
            if (format->kind == OutputConstraintKind::JsonSchema) {
                request.json_schema = format->source;
            } else if (format->kind == OutputConstraintKind::JsonObject) {
                request.json_schema = std::string(kJsonObjectSchema);
            } else {
                throw std::invalid_argument("a response format is a JSON object or a JSON schema");
            }
        }
        std::vector<ChatMessage> probed;
        const bool history = options.continuation == PromptContinuationMode::NextTurnHistory;
        if (options.continuation == PromptContinuationMode::ContinueFinalAssistant) {
            request.continue_final = true;
        } else if (history) {
            if (input.messages.empty() || input.messages.back().role != ChatRole::Assistant) {
                throw std::invalid_argument("next-turn history requires messages ending with an assistant reply");
            }
            probed = input.messages;
            const ChatMessage reply = probed.back();
            if (reply.tool_calls.empty()) {
                probed.push_back(ChatMessage{.role = ChatRole::User, .parts = {MessagePart{.text = {}}}});
            } else {
                for (const ToolCall& call : reply.tool_calls) {
                    probed.push_back(
                        ChatMessage{.role = ChatRole::Tool, .parts = {MessagePart{.text = {}}}, .tool_call_id = call.id});
                }
            }
            request.messages = probed;
        }
        Encoded out;
        const std::vector<int> ids = encode_chat(*tokenizer, tokens, request, &out.generated);
        out.ids.assign(ids.begin(), ids.end());
        if (history) {
            // The reply is the last assistant span: its end is the probe's opener.
            const auto last = std::find(out.generated.rbegin(), out.generated.rend(), std::uint8_t{1});
            const auto end  = static_cast<std::size_t>(out.generated.rend() - last);
            const TokenId opener = input.messages.back().tool_calls.empty() ? tokens.inst : tokens.tool_results;
            if (last == out.generated.rend() || end >= out.ids.size() || out.ids[end] != opener) {
                throw std::logic_error("mistral5 frontend: the next turn does not open after the reply");
            }
            out.ids.resize(end + 1);
            out.generated.resize(end + 1);
        }
        if (options.open_answer) {
            // The answer's opener (owner decision 2026-12-18): the reply's reasoning, empty and closed, is prompt text,
            // so the next token is the answer's first.
            out.ids.insert(out.ids.end(), {tokens.think, tokens.think_end});
            out.generated.insert(out.generated.end(), 2, std::uint8_t{0});
        }
        return out;
    }

    // The prompt's tap hints: every message's start (an assistant message's first token included); the leading system
    // block's last message and its end; the model settings' start (the effort and response schema differ between
    // requests that share the system prompt and tools); and, when the prompt continues its final assistant message, that
    // message's start (where the next turn's history departs when its client re-renders the reply).
    [[nodiscard]] std::vector<runtime::prefix_cache::TapHint> tap_hints(std::span<const TokenId> ids,
                                                                        std::span<const std::uint8_t> generated,
                                                                        bool continued) const {
        using runtime::prefix_cache::TapHint;
        using runtime::prefix_cache::TapHintKind;
        std::vector<TapHint> out;
        std::vector<std::uint32_t> starts;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const bool opener = ids[i] == tokens.system || ids[i] == tokens.inst || ids[i] == tokens.tool_results ||
                                ids[i] == tokens.tools || ids[i] == tokens.settings;
            const bool reply  = !generated.empty() && generated[i] != 0 && (i == 0 || generated[i - 1] == 0);
            if (opener || reply) { starts.push_back(static_cast<std::uint32_t>(i)); }
        }
        for (const std::uint32_t s : starts) {
            if (s > 1) { out.push_back(TapHint{s, TapHintKind::MessageBoundary}); }
        }
        std::size_t leading = 0; // the leading system messages
        while (leading < starts.size() && ids[starts[leading]] == tokens.system) { ++leading; }
        if (leading > 0 && leading < starts.size()) {
            if (starts[leading - 1] > 1) { out.push_back(TapHint{starts[leading - 1], TapHintKind::Structural}); }
            out.push_back(TapHint{starts[leading], TapHintKind::Structural});
        }
        const auto settings = std::find(ids.begin(), ids.end(), tokens.settings);
        if (settings != ids.end() && settings - ids.begin() > 1) {
            out.push_back(TapHint{static_cast<std::uint32_t>(settings - ids.begin()), TapHintKind::Structural});
        }
        if (continued && !starts.empty() && generated[starts.back()] != 0 && starts.back() > 1) {
            out.push_back(TapHint{starts.back(), TapHintKind::GenerationOpener});
        }
        std::sort(out.begin(), out.end(), [](const TapHint& a, const TapHint& b) {
            return a.position != b.position ? a.position < b.position : a.kind < b.kind;
        });
        out.erase(std::unique(out.begin(), out.end(),
                              [](const TapHint& a, const TapHint& b) { return a.position == b.position && a.kind == b.kind; }),
                  out.end());
        return out;
    }

    // The calls a turn may make: the listed tools the conversation did not withdraw, then the deferred ones; any name
    // when the client keeps its own (as the other families' tool contract).
    [[nodiscard]] static std::shared_ptr<const PromptTools> tool_names(const PromptOptions& options) {
        auto tools  = std::make_shared<PromptTools>();
        tools->open = options.open_tool_names;
        std::size_t index = 0; // among every declaration, the deferred ones after the listed ones (error pointers)
        for (const auto* list : {&options.tool_jsons, &options.deferred_tool_jsons}) {
            const bool listed = list == &options.tool_jsons;
            for (const std::string& text : *list) {
                const Json tool = parse_object(text, "a tool declaration");
                const Json& fn  = tool.contains("function") ? tool.at("function") : tool;
                if (!fn.is_object() || !fn.contains("name") || !fn.at("name").is_string()) {
                    throw std::invalid_argument("a tool declaration needs a string name");
                }
                const std::string name = fn.at("name").get<std::string>();
                const std::size_t declaration = index++;
                if (listed && std::find(options.withdrawn_tool_names.begin(), options.withdrawn_tool_names.end(), name) !=
                                  options.withdrawn_tool_names.end()) {
                    continue;
                }
                tools->names.insert(name);
                DeclaredTool declared{.name = name, .declaration_index = declaration};
                if (fn.contains("parameters") && !fn.at("parameters").is_null()) { declared.parameters = fn.at("parameters").dump(); }
                declared.strict = fn.contains("strict") && fn.at("strict").is_boolean() && fn.at("strict").get<bool>();
                tools->tools.push_back(std::move(declared));
            }
        }
        if (tools->names.empty() && !tools->open) { return nullptr; }
        return tools;
    }

    // The constraint compiler, built at its first use (warm_constraints builds it beside the Engine's startup).
    [[nodiscard]] text::GrammarCompiler& grammars() const {
        std::call_once(grammar_once, [&] {
            grammar_compiler = make_grammar_compiler(*tokenizer, markers, defaults.token_ids, grammar_cache_bytes);
        });
        return *grammar_compiler;
    }
    std::size_t grammar_cache_bytes = 0;
    mutable std::once_flag grammar_once;
    mutable std::unique_ptr<text::GrammarCompiler> grammar_compiler;

    [[nodiscard]] StopPolicy merge(const StopPolicy& caller) const {
        StopPolicy result;
        result.publish_stop_token = caller.publish_stop_token;
        const auto append_token   = [&](TokenId token) {
            if (!tokenizer->is_valid_token(token)) {
                throw std::invalid_argument("stop token id is outside the checkpoint vocabulary: " + std::to_string(token));
            }
            if (std::find(result.token_ids.begin(), result.token_ids.end(), token) == result.token_ids.end()) {
                result.token_ids.push_back(token);
            }
        };
        if (caller.include_model_defaults) {
            for (const TokenId token : defaults.token_ids) { append_token(token); }
        }
        for (const TokenId token : caller.token_ids) { append_token(token); }
        for (const StopString& stop : caller.strings) {
            if (stop.text.empty()) { throw std::invalid_argument("stop string must not be empty"); }
            (void)text::unicode_internal::utf8_codepoints(stop.text, "stop string");
            const auto duplicate = std::find_if(result.strings.begin(), result.strings.end(), [&](const StopString& s) {
                return s.text == stop.text && s.channel == stop.channel && s.include_in_output == stop.include_in_output;
            });
            if (duplicate == result.strings.end()) { result.strings.push_back(stop); }
        }
        return result;
    }
};

PromptSummary PreparedPrompt::summary() const {
    if (!data_) { throw std::logic_error("prepared prompt is empty"); }
    // The model writes its own [THINK] at every effort; a continued message holding reasoning alone starts in it.
    // An opened answer's reasoning is over: the turn's thinking controls have nothing to bound.
    return PromptSummary{.starts_in_reasoning = data_->reasoning_opened,
                         .opens_reasoning     = !data_->answer_opened,
                         .prompt_tokens       = static_cast<std::uint32_t>(data_->token_ids.size())};
}

PromptPreparationStats PreparedPrompt::preparation_stats() const noexcept {
    return data_ ? data_->stats : PromptPreparationStats{};
}

std::span<const TokenId> PreparedPrompt::token_ids() const noexcept {
    return data_ ? std::span<const TokenId>(data_->token_ids) : std::span<const TokenId>{};
}

Frontend::Frontend(const FrontendResources& resources, FrontendOptions options)
    : impl_(std::make_shared<const Impl>(resources, options)) {}

Frontend::Encoded Frontend::encode(const PromptInput& input) const { return impl_->encode(input, nullptr); }

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    const auto start      = Clock::now();
    Encoded encoded       = impl_->encode(input, &control);
    const auto tokenized  = Clock::now();
    check_control(&control, "prompt preparation");
    if (encoded.ids.size() > impl_->max_context) { context_exceeded(encoded.ids.size(), impl_->max_context); }
    auto data = std::make_unique<PreparedPromptData>();
    data->tools         = impl_->tool_names(input.options);
    data->answer_opened = input.options.open_answer;
    const bool continued = input.options.continuation == PromptContinuationMode::ContinueFinalAssistant;
    if (continued) {
        // The continued message's reasoning is open when its last [THINK] has no [/THINK] after it.
        const auto think = std::find(encoded.ids.rbegin(), encoded.ids.rend(), impl_->tokens.think);
        const auto close = std::find(encoded.ids.rbegin(), encoded.ids.rend(), impl_->tokens.think_end);
        data->reasoning_opened = think != encoded.ids.rend() && think < close && encoded.generated.back() != 0;
    }
    check_control(&control, "prefix preparation");
    data->tap_hints    = impl_->tap_hints(encoded.ids, encoded.generated, continued);
    data->token_ids    = std::move(encoded.ids);
    data->block_hashes = runtime::prefix_cache::block_lookup_hashes(data->token_ids, {});
    data->stats.seconds          = std::chrono::duration<double>(Clock::now() - start).count();
    data->stats.tokenize_seconds = std::chrono::duration<double>(tokenized - start).count();
    return PreparedPrompt(std::move(data));
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    const Encoded encoded = impl_->encode(input, &control);
    return static_cast<std::uint32_t>(std::min<std::size_t>(encoded.ids.size(), std::numeric_limits<std::uint32_t>::max()));
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids, bool allow_prefix_identity) const {
    const auto start = Clock::now();
    if (token_ids.size() > impl_->max_context) { context_exceeded(token_ids.size(), impl_->max_context); }
    for (const TokenId token : token_ids) {
        if (!impl_->tokenizer->is_valid_token(token)) {
            throw std::out_of_range("prompt token is outside the checkpoint vocabulary: " + std::to_string(token));
        }
    }
    auto data       = std::make_unique<PreparedPromptData>();
    data->token_ids = std::move(token_ids);
    data->reusable  = allow_prefix_identity;
    if (allow_prefix_identity) {
        data->block_hashes = runtime::prefix_cache::block_lookup_hashes(data->token_ids, {});
        data->tap_hints    = impl_->tap_hints(data->token_ids, {}, false);
    }
    data->stats.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(data));
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    const std::vector<int> ids = impl_->tokenizer->encode(text);
    return {ids.begin(), ids.end()};
}

std::string Frontend::detokenize(std::span<const TokenId> token_ids) const { return impl_->tokenizer->decode(token_ids); }

std::string Frontend::detokenize_bytes(std::span<const TokenId> token_ids) const {
    return impl_->tokenizer->decode_bytes(token_ids);
}

std::uint32_t Frontend::thinking_close_tokens() const noexcept {
    return mistral5::thinking_close_tokens(impl_->thinking_control->size());
}

infernix::ChatTokens Frontend::tokenize_chat(PromptInput input) const {
    // A whole chat: it may end with the model's finished reply (the reference's agnostic validation).
    Encoded encoded = impl_->encode(input, nullptr, true);
    return infernix::ChatTokens{.ids = std::move(encoded.ids), .generated = std::move(encoded.generated)};
}

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
                                            const OutputOptions& output, const ThinkingControlOptions& thinking,
                                            const std::optional<OutputConstraint>& constraint,
                                            const ToolChoice& tool_choice) const {
    if (!prompt) { throw std::invalid_argument("output session needs a prepared prompt"); }
    const std::shared_ptr<const PromptTools>& tools = prompt.data().tools;
    // The constrained route (constraints.h): a content constraint, a tool policy, or both.
    const std::vector<DeclaredTool> none;
    const std::optional<ToolPolicy> policy = select_tool_policy(tools != nullptr ? tools->tools : none, tool_choice);
    std::shared_ptr<text::GrammarSession> matcher;
    if ((constraint || policy) && prompt.data().answer_opened) {
        // The grammars frame a whole turn, reasoning first; an opened answer (/v1/decide) takes token constraints only.
        throw std::invalid_argument("a prompt that opens the answer takes no output constraint or tool policy");
    }
    if (constraint || policy) {
        const RequestErrorKind kind =
            policy ? RequestErrorKind::InvalidToolConstraint : text::constraint_error_kind(constraint->kind);
        const RequestErrorSource source = policy ? RequestErrorSource::Tools : RequestErrorSource::OutputConstraint;
        // The grammar's end is the model's stop token, and its language the decoded text.
        if (!caller_stop.token_ids.empty() || !caller_stop.strings.empty() || !caller_stop.include_model_defaults ||
            caller_stop.publish_stop_token || output.raw || output.preserve_special_tokens) {
            throw RequestError(kind, "constraints require default EOS, text output, no custom stops, and one output language",
                               {}, source);
        }
        try {
            // A new grammar's token-mask compile runs beside the prefill (GrammarCompiler::Compile::Deferred).
            matcher = compile_turn_grammar(impl_->grammars(), impl_->markers, constraint, policy ? &*policy : nullptr,
                                           prompt.data().reasoning_opened, text::GrammarCompiler::Compile::Deferred);
        } catch (const RequestError&) {
            throw;
        } catch (const std::invalid_argument& error) {
            throw RequestError(kind, error.what(), {}, source);
        }
    }
    auto rules              = std::make_shared<ReplyRules>();
    // tool_choice none: the turn makes no call (its grammar has none, or, free, a call is text).
    rules->calls            = tools != nullptr && tool_choice.mode != ToolChoiceMode::None && !output.raw;
    rules->any_name         = tools != nullptr && tools->open;
    rules->tolerant         = output.tolerant_tool_calls;
    rules->reasoning_opened = prompt.data().reasoning_opened;
    if (tools != nullptr) { rules->names = tools->names; }
    OutputSession::Settings settings;
    settings.tokenizer        = impl_->tokenizer;
    settings.markers          = impl_->markers;
    settings.policy           = impl_->merge(caller_stop);
    settings.output           = output;
    settings.thinking         = thinking;
    settings.thinking_control = impl_->thinking_control;
    settings.rules            = std::move(rules);
    settings.grammar          = std::move(matcher);
    settings.answer_opened    = prompt.data().answer_opened;
    return OutputSession(std::move(settings));
}

void Frontend::warm_constraints() const { (void)impl_->grammars(); }

const StopPolicy& Frontend::default_stop_policy() const noexcept { return impl_->defaults; }

const ModelSamplingDefaults& Frontend::sampling_defaults() const noexcept { return impl_->sampling; }

} // namespace infernix::models::mistral5
