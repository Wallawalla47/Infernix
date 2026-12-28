#include "serve/translate.h"
#include "serve/request_json.h"
#include "text/json_input.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infernix::serve {
namespace {

std::uint64_t random_seed() {
    static thread_local std::mt19937_64 rng(std::random_device{}());
    return rng();
}

[[noreturn]] void invalid_sampling(std::string message, std::string param) {
    ApiError error;
    error.message = std::move(message);
    error.param   = std::move(param);
    throw ApiException(std::move(error));
}

[[noreturn]] void invalid_prompt_option(std::string message, std::string param, std::string code) {
    ApiError error;
    error.message = std::move(message);
    error.param   = std::move(param);
    error.code    = std::move(code);
    throw ApiException(std::move(error));
}

infernix::SamplingOverrides resolve_sampling_overrides(const SamplingParams& request,
                                                     const ServeOptions& server) {
    // The client's numbers against the wire contract before they are narrowed to the sampler's floats (candidates
    // RX-172: a value just outside a range rounded onto its endpoint and was accepted, and a positive temperature
    // below FP32's range became 0, greedy decoding).
    const auto wire = [](const std::optional<double>& value, double low, double high, const char* message,
                         const char* param) {
        if (!value) { return; }
        if (!std::isfinite(*value)) { invalid_sampling("sampling parameters must be finite", "sampling"); }
        if (*value < low || *value > high) { invalid_sampling(message, param); }
    };
    wire(request.temperature, 0.0, 2.0, "temperature must be in [0,2]", "temperature");
    wire(request.top_p, 0.0, 1.0, "top_p must be in [0,1]", "top_p");
    wire(request.min_p, 0.0, 1.0, "min_p must be in [0,1]", "min_p");
    wire(request.presence_penalty, -2.0, 2.0, "presence_penalty must be in [-2,2]", "presence_penalty");
    wire(request.frequency_penalty, -2.0, 2.0, "frequency_penalty must be in [-2,2]", "frequency_penalty");
    if (request.temperature && *request.temperature > 0.0 && static_cast<float>(*request.temperature) == 0.0F) {
        invalid_sampling("temperature must be 0 (greedy) or at least 1.4e-45, the smallest the sampler represents",
                         "temperature");
    }
    const int top_k_limit = product::launch_model_limits(server.artifact_architecture).maximum_top_k();
    infernix::SamplingOverrides sampling = server.sampling_overrides;
    if (request.temperature) { sampling.temperature = static_cast<float>(*request.temperature); }
    if (request.top_p) { sampling.top_p = static_cast<float>(*request.top_p); }
    if (request.min_p) { sampling.min_p = static_cast<float>(*request.min_p); }
    if (request.top_k) {
        // -1 is the "no limit" spelling of vLLM, SGLang and Transformers: the Engine's 0.
        sampling.top_k = static_cast<std::int32_t>(*request.top_k == -1 ? 0 : std::min(*request.top_k, top_k_limit));
    }
    if (request.presence_penalty) {
        sampling.presence_penalty = static_cast<float>(*request.presence_penalty);
    }
    if (request.frequency_penalty) {
        sampling.frequency_penalty = static_cast<float>(*request.frequency_penalty);
    }
    if (request.seed) {
        sampling.seed = *request.seed;
    } else if (server.sampling_overrides.seed) {
        sampling.seed = *server.sampling_overrides.seed;
    } else {
        sampling.seed = random_seed();
    }

    const auto finite = [](const std::optional<float>& value) {
        return !value || std::isfinite(*value);
    };
    if (!finite(sampling.temperature) || !finite(sampling.top_p) || !finite(sampling.min_p) ||
        !finite(sampling.presence_penalty) || !finite(sampling.frequency_penalty)) {
        invalid_sampling("sampling parameters must be finite", "sampling");
    }
    if (sampling.temperature && (*sampling.temperature < 0.0F || *sampling.temperature > 2.0F)) {
        invalid_sampling("temperature must be in [0,2]", "temperature");
    }
    if (sampling.top_p && (*sampling.top_p < 0.0F || *sampling.top_p > 1.0F)) {
        invalid_sampling("top_p must be in [0,1]", "top_p");
    }
    if (sampling.top_k && (*sampling.top_k < 0 || *sampling.top_k > top_k_limit)) {
        invalid_sampling("top_k must be nonnegative, or -1 for no limit", "top_k");
    }
    if (sampling.min_p && (*sampling.min_p < 0.0F || *sampling.min_p > 1.0F)) {
        invalid_sampling("min_p must be in [0,1]", "min_p");
    }
    if (sampling.presence_penalty &&
        (*sampling.presence_penalty < -2.0F || *sampling.presence_penalty > 2.0F)) {
        invalid_sampling("presence_penalty must be in [-2,2]", "presence_penalty");
    }
    if (sampling.frequency_penalty &&
        (*sampling.frequency_penalty < -2.0F || *sampling.frequency_penalty > 2.0F)) {
        invalid_sampling("frequency_penalty must be in [-2,2]", "frequency_penalty");
    }
    if (server.greedy) { sampling.temperature = 0.0F; }
    return sampling;
}

// A tool as the chat template reads it, which is what the reference rendering gives it (MN-01): an OpenAI Chat
// function tool is the client's own object (every member, in its order); the other protocols' tools take the reference
// form and order, name, description and parameters, with strict and input_examples only where the client sent them.
// (A rebuilt {name, parameters, strict} with the description last and `"strict":false` always written put a different
// tool block in front of the model than the reference template's.)
std::string render_tool_definition(const ToolDefinition& tool) {
    using Json = RequestJson;
    if (tool.prompt_json) { return *tool.prompt_json; }
    Json function{{"name", tool.name}};
    if (!tool.description.empty()) { function["description"] = tool.description; }
    function["parameters"] = text::parse_ordered_json(tool.input_schema_json);
    if (tool.strict_given) { function["strict"] = tool.strict; }
    if (tool.input_examples_json) {
        function["input_examples"] = text::parse_ordered_json(*tool.input_examples_json);
    }
    return Json{{"type", "function"}, {"function", std::move(function)}}.dump();
}

} // namespace

infernix::MessagePart loaded_tools_part(std::span<const ToolDefinition> tools) {
    // The declarations in the function form the listed tools are rendered from; the model's frontend words them.
    infernix::MessagePart part;
    part.kind = infernix::MessagePartKind::LoadedTools;
    part.tool_jsons.reserve(tools.size());
    for (const ToolDefinition& tool : tools) { part.tool_jsons.push_back(render_tool_definition(tool)); }
    return part;
}

ContractDeclarations contract_declarations(const GenerationRequest& request) {
    const auto change = [&](const std::string& name) -> const ToolContractChange* {
        for (const ToolContractChange& item : request.tool_contract_changes) {
            if (item.name == name) { return &item; }
        }
        return nullptr;
    };
    ContractDeclarations out;
    out.listed.reserve(request.tools.size());
    out.deferred.reserve(request.tools.size());
    std::vector<const ToolDefinition*> redefined_listed;
    for (const ToolDefinition& tool : request.tools) {
        const ToolContractChange* changed = change(tool.name);
        if (!tool.deferred) {
            out.listed.push_back(&tool);
            if (changed != nullptr) {
                out.withdrawn.push_back(tool.name);
                if (changed->definition) { redefined_listed.push_back(&*changed->definition); }
            }
        } else if (changed == nullptr) {
            out.deferred.push_back(&tool);
        } else if (changed->definition) {
            out.deferred.push_back(&*changed->definition);
        }
    }
    out.deferred.insert(out.deferred.end(), redefined_listed.begin(), redefined_listed.end());
    return out;
}

std::vector<std::string> tool_declaration_params(const GenerationRequest& request) {
    const ContractDeclarations declarations = contract_declarations(request);
    std::vector<std::string> params;
    params.reserve(declarations.listed.size() + declarations.deferred.size());
    for (const ToolDefinition* tool : declarations.listed) { params.push_back(tool->schema_param); }
    for (const ToolDefinition* tool : declarations.deferred) { params.push_back(tool->schema_param); }
    return params;
}

ResolvedPromptSemantics resolve_prompt_semantics(const GenerationRequest& request,
                                                 const ServeOptions& server) {
    using Json  = RequestJson;
    Json kwargs = request.chat_template_kwargs_json.empty()
                      ? Json::object()
                      : text::parse_ordered_json(request.chat_template_kwargs_json);
    if (!kwargs.is_object())
        invalid_prompt_option("chat_template_kwargs must be an object", "chat_template_kwargs",
                              "invalid_template_option");
    auto merge_boolean = [&](const char* key, std::optional<bool> typed) {
        if (!kwargs.contains(key) || kwargs[key].is_null()) {
            kwargs.erase(key);
            return typed;
        }
        if (!kwargs[key].is_boolean())
            invalid_prompt_option(std::string(key) + " must be a boolean", key,
                                  "invalid_template_option");
        const bool nested = kwargs[key].get<bool>();
        if (typed && *typed != nested)
            invalid_prompt_option(std::string("conflicting ") + key + " values", key,
                                  "conflicting_template_option");
        kwargs.erase(key);
        return std::optional<bool>(nested);
    };
    auto thinking = merge_boolean("enable_thinking", request.enable_thinking);
    auto preserve = merge_boolean("preserve_thinking", request.preserve_thinking);
    auto effort   = request.reasoning_effort;
    // A number is a template's own scale (Inkling 2's): it goes to the frontend as it is, 0 as `none`; the others refuse it there.
    std::optional<Json> scaled;
    if (kwargs.contains("reasoning_effort") && kwargs["reasoning_effort"].is_number()) {
        const double value = kwargs["reasoning_effort"].get<double>();
        if (!(value >= 0.0 && value <= 1.0))
            invalid_prompt_option("a numeric reasoning_effort must be between 0 and 1", "reasoning_effort",
                                  "invalid_template_option");
        if (effort)
            invalid_prompt_option("conflicting reasoning_effort values", "reasoning_effort",
                                  "conflicting_template_option");
        if (value == 0.0) {
            effort = RequestedReasoningEffort::None;
        } else {
            scaled = kwargs["reasoning_effort"];
        }
    } else if (kwargs.contains("reasoning_effort") && !kwargs["reasoning_effort"].is_null()) {
        if (!kwargs["reasoning_effort"].is_string())
            invalid_prompt_option("reasoning_effort must be a string", "reasoning_effort",
                                  "invalid_template_option");
        const auto nested =
            parse_requested_reasoning_effort(kwargs["reasoning_effort"].get<std::string>());
        if (!nested)
            invalid_prompt_option("invalid reasoning_effort", "reasoning_effort",
                                  "invalid_template_option");
        if (effort && effort != nested)
            invalid_prompt_option("conflicting reasoning_effort values", "reasoning_effort",
                                  "conflicting_template_option");
        effort = nested;
    }
    kwargs.erase("reasoning_effort");
    if (scaled) {
        if (thinking == false)
            invalid_prompt_option("reasoning effort conflicts with enable_thinking", "reasoning_effort",
                                  "conflicting_template_option");
        kwargs["reasoning_effort"] = *scaled;
        thinking                   = true;
    }
    // Thinking resolves to enabled when neither the request nor the server says otherwise:
    // to_request_options already budgets thinking for any value that is not explicitly false,
    // and the family's chat template treats an absent enable_thinking as enabled. Keeping the
    // resolution concrete is what makes the assistant-continuation guard in the template layer
    // authoritative: a trailing-assistant request that would open a new thinking turn is
    // refused as invalid_prompt instead of being rendered as a mid-turn continuation.
    ResolvedPromptSemantics result{
        .enable_thinking           = thinking ? thinking : server.enable_thinking.value_or(true),
        .preserve_thinking         = preserve ? preserve : server.preserve_thinking,
        .chat_template_kwargs_json = kwargs.dump(),
        .declared_parameter_names  = server.tool_parameter_names == ToolParameterNames::Declared,
    };
    if (effort) {
        const bool enables = *effort != RequestedReasoningEffort::None;
        if (thinking && *thinking != enables)
            invalid_prompt_option("reasoning effort conflicts with enable_thinking",
                                  "reasoning_effort", "conflicting_template_option");
        // A request effort overrides the server's thinking default.
        result.enable_thinking  = enables;
        result.reasoning_effort = engine_reasoning_effort(*effort);
    } else if (server.reasoning_effort && result.enable_thinking != false && !scaled) {
        result.reasoning_effort = server.reasoning_effort; // --reasoning-effort, for a request that thinks and names none
        result.server_effort    = true;
    }
    return result;
}

infernix::PromptInput to_prompt_input(const GenerationRequest& request,
                                    const ResolvedPromptSemantics& semantics,
                                    const MediaAcquirer& acquire_media) {
    infernix::PromptInput input;
    input.messages.reserve(request.messages.size());
    for (std::size_t turn_index = 0; turn_index < request.messages.size(); ++turn_index) {
        const ChatTurn& turn = request.messages[turn_index];
        infernix::ChatMessage message;
        message.role              = turn.role;
        message.reasoning_content = turn.reasoning_content;
        message.tool_call_id      = turn.tool_call_id;
        message.tool_calls.reserve(turn.tool_calls.size());
        for (const ToolCall& call : turn.tool_calls) {
            message.tool_calls.push_back(infernix::ToolCall{call.id, call.name, call.arguments_json});
        }

        if (turn.role == ChatRole::Tool && turn.tool_result_is_error) {
            infernix::MessagePart error;
            error.text = "[tool_error]\n";
            message.parts.push_back(std::move(error));
        }

        std::uint64_t text_bytes = 0;
        for (std::size_t part_index = 0; part_index < turn.content.size(); ++part_index) {
            const ContentPart& part = turn.content[part_index];
            if (part.kind == ContentKind::Text) {
                infernix::MessagePart text;
                text.text = part.text;
                message.parts.push_back(std::move(text));
                if (part.text.size() > std::numeric_limits<std::uint32_t>::max() - text_bytes) {
                    throw std::invalid_argument("cacheable instruction text exceeds uint32");
                }
                text_bytes += part.text.size();
            } else if (part.kind == ContentKind::Image || part.kind == ContentKind::Video) {
                if (!acquire_media) {
                    throw std::logic_error("media acquisition callback is not configured");
                }
                infernix::MessagePart media;
                media.kind  = infernix::MessagePartKind::Media;
                media.media = acquire_media(part);
                message.parts.push_back(std::move(media));
            } else if (part.kind == ContentKind::Document) {
                throw std::logic_error("a document part reached translation unresolved (resolve_documents)");
            } else {
                ApiError error;
                error.message = "content type '" + part.type_raw + "' is not supported";
                error.param   = "messages";
                error.code    = "modality_not_supported";
                throw ApiException(std::move(error));
            }
            if (part.cache_boundary_after) {
                if (turn_index >= std::numeric_limits<std::uint32_t>::max() ||
                    part_index >= std::numeric_limits<std::uint32_t>::max()) {
                    throw std::overflow_error("conversation cache boundary exceeds uint32");
                }
                const bool leading_instruction =
                    turn_index == 0 &&
                    (turn.role == ChatRole::System || turn.role == ChatRole::Developer) &&
                    part.kind == ContentKind::Text;
                if (leading_instruction && text_bytes == 0) {
                    // A boundary before any instruction text (an empty first block, which the Anthropic API
                    // refuses to mark) has no frontier: ignored, as an unrepresentable advisory boundary is
                    // (an empty message part's boundary, below, stays a message-part marker).
                } else if (leading_instruction) {
                    input.context_cache.markers.push_back(infernix::PromptCacheMarker{
                        .kind     = part.cache_boundary_after->kind,
                        .evidence = part.cache_boundary_after->evidence,
                        .location = infernix::PromptCacheMarkerLocation::LeadingInstructionBoundary,
                        .leading_instruction_bytes = static_cast<std::uint32_t>(text_bytes),
                    });
                } else {
                    input.context_cache.markers.push_back(infernix::PromptCacheMarker{
                        .after_message_count = static_cast<std::uint32_t>(turn_index + 1U),
                        .kind                = part.cache_boundary_after->kind,
                        .evidence            = part.cache_boundary_after->evidence,
                        .location = infernix::PromptCacheMarkerLocation::MessagePartBoundary,
                        .after_message_part_count =
                            static_cast<std::uint32_t>(message.parts.size()),
                    });
                }
            }
        }
        if (!turn.loaded_tools.empty()) { message.parts.push_back(loaded_tools_part(turn.loaded_tools)); }
        input.messages.push_back(std::move(message));
        if (turn.cache_boundary_after) {
            if (input.messages.size() > std::numeric_limits<std::uint32_t>::max()) {
                throw std::overflow_error("conversation cache boundary exceeds uint32");
            }
            input.context_cache.markers.push_back(infernix::PromptCacheMarker{
                .after_message_count = static_cast<std::uint32_t>(input.messages.size()),
                .kind                = turn.cache_boundary_after->kind,
                .evidence            = turn.cache_boundary_after->evidence,
                .location            = infernix::PromptCacheMarkerLocation::MessageBoundary,
            });
        }
    }

    input.options.continuation              = request.continuation;
    input.options.enable_thinking           = semantics.enable_thinking;
    input.options.reasoning_effort          = semantics.reasoning_effort;
    input.options.loop_passes               = request.loop_passes;
    input.options.preserve_thinking         = semantics.preserve_thinking;
    input.options.chat_template_kwargs_json = semantics.chat_template_kwargs_json;
    input.options.add_vision_id             = false;
    input.options.open_tool_names           = request.open_tool_names;
    input.options.declared_parameter_names  = semantics.declared_parameter_names;
    input.options.open_answer               = request.open_answer;
    input.options.one_token                 = request.max_tokens == 1 && !request.readout_tokens.empty();
    if (request.constraint && (request.constraint->kind == infernix::OutputConstraintKind::JsonObject ||
                               request.constraint->kind == infernix::OutputConstraintKind::JsonSchema)) {
        input.options.response_format = request.constraint; // a prompt that states the format (Mistral 5)
    }
    // Listed tools render in the prompt's tool section in request order; deferred ones only join
    // the output contract, so declaring one never changes the prompt. So do a conversation's later changes to a
    // listed tool (withdrawn_tool_names, and a redefinition among the deferred declarations).
    const ContractDeclarations declarations = contract_declarations(request);
    for (const ToolDefinition* tool : declarations.deferred) {
        input.options.deferred_tool_jsons.push_back(render_tool_definition(*tool));
    }
    input.options.withdrawn_tool_names = declarations.withdrawn;
    for (const ToolDefinition* listed : declarations.listed) {
        const ToolDefinition& tool = *listed;
        input.options.tool_jsons.push_back(render_tool_definition(tool));
        if (tool.cache_boundary_after) {
            input.context_cache.markers.push_back(infernix::PromptCacheMarker{
                .kind             = tool.cache_boundary_after->kind,
                .evidence         = tool.cache_boundary_after->evidence,
                .location         = infernix::PromptCacheMarkerLocation::ToolBoundary,
                .after_tool_count = static_cast<std::uint32_t>(input.options.tool_jsons.size()),
            });
        }
    }
    input.context_cache.allow_engine_automatic_shared_prefixes =
        request.allow_engine_automatic_shared_prefixes;
    return input;
}

infernix::RequestOptions to_request_options(const GenerationRequest& request,
                                          const ServeOptions& server,
                                          const ResolvedPromptSemantics& semantics,
                                          bool allow_prefix_reuse) {
    infernix::RequestOptions options;
    options.constraint                        = request.constraint;
    options.tool_choice                       = request.tool_choice;
    options.execution.requested_output_tokens = static_cast<std::uint32_t>(request.max_tokens);
    options.execution.allow_prefix_reuse      = allow_prefix_reuse;
    options.execution.readout_tokens          = request.readout_tokens;
    options.execution.constraint              = request.token_constraint;
    options.execution.decision = request.decision;
    // The budget as set; GenerationService settles it against the answer room (settle_thinking) once the prompt
    // length, and so the room the context leaves, is known.
    if (semantics.enable_thinking != false) { options.execution.thinking = thinking_controls(request, server); }
    options.execution.sampling             = resolve_sampling_overrides(request.sampling, server);
    options.output.raw                     = false;
    options.output.preserve_special_tokens = !request.constraint && !request.constrains_tools() &&
                                             (request.uses_tools() || request.has_tool_history());
    options.output.tool_name_max_length = static_cast<std::uint32_t>(request.tool_name_max_length);
    options.output.tolerant_tool_calls  = server.tolerant_tool_calls.value_or(false); // resolved at load
                                                                                      // (resolve_model_defaults)
    options.stop.include_model_defaults = !request.ignore_eos;
    options.stop.token_ids              = request.stop_token_ids;
    // Client stop strings end the answer only: reasoning is the model's working, and a tool call's
    // arguments are the tool's data (the output session does not match inside a call).
    options.stop.strings.reserve(request.stop_strings.size());
    for (const std::string& stop : request.stop_strings) {
        if (!stop.empty()) {
            options.stop.strings.push_back(
                infernix::StopString{.text              = stop,
                                   .channel           = infernix::OutputChannel::Content,
                                   .include_in_output = request.include_stop_strings});
        }
    }
    return options;
}

std::uint32_t effective_output_limit(std::uint32_t requested_output_tokens,
                                     std::uint32_t max_context, std::uint32_t prompt_tokens) {
    // The last output token needs no context position.
    if (prompt_tokens > max_context) { return 0; }
    const std::uint64_t room = static_cast<std::uint64_t>(max_context) - prompt_tokens + 1U;
    return static_cast<std::uint32_t>(
        std::min<std::uint64_t>(requested_output_tokens, room));
}

std::optional<std::uint32_t> thinking_answer_room_budget(const ServeOptions& server,
                                                         std::uint32_t output_limit) {
    // The limit counts the thinking: leave the answer a quarter (at least the minimum reserve, at
    // most half) of what the request can actually emit.
    if (!server.thinking_answer_room ||
        output_limit < static_cast<std::uint32_t>(kThinkingAnswerRoomMinTokens)) {
        return std::nullopt;
    }
    const std::uint32_t reserve =
        std::min(std::max(static_cast<std::uint32_t>(kThinkingAnswerRoomMinReserve), output_limit / 4U),
                 output_limit / 2U);
    return output_limit - reserve;
}

std::optional<std::uint32_t> settle_thinking_budget(const ServeOptions& server,
                                                    std::optional<std::uint32_t> request_budget,
                                                    std::uint32_t output_limit, std::uint32_t close_tokens) {
    // A budget below the limit that leaves fewer positions than closing the thinking takes: the request could not
    // close its thinking there (OutputSession::validate_generation_capacity refuses it).
    const auto cannot_close = [&](std::uint32_t value) {
        return value < output_limit && output_limit - value < close_tokens;
    };
    const std::optional<std::uint32_t> room = thinking_answer_room_budget(server, output_limit);
    std::optional<std::uint32_t> budget;
    if (request_budget) {
        // The client's own budget stands unless the limit would end thinking before it, or before thinking could close
        // at it: the Anthropic API takes any budget below max_tokens (Qwen Code's compaction sends max_tokens - 1).
        const bool reaches_limit = *request_budget >= output_limit || cannot_close(*request_budget);
        budget                   = room && reaches_limit ? room : request_budget;
    } else if (server.default_thinking_budget) {
        // The server's default serves every max_tokens a client sends: it never takes the answer's room.
        budget = room ? std::min(*server.default_thinking_budget, *room) : server.default_thinking_budget;
    } else {
        budget = room;
    }
    // --max-thinking-budget: the server's ceiling on every budget, a client's own included.
    if (server.max_thinking_budget) {
        budget = budget ? std::min(*budget, *server.max_thinking_budget) : server.max_thinking_budget;
    }
    // Where no answer room took its place (--no-thinking-answer-room, an output limit below its threshold) or a ceiling
    // or default landed there, a budget that cannot close comes down to the last one that can: never up, past what the
    // client or the ceiling allowed. A limit too short for any close keeps the budget, and the request's output stops
    // there (thinking_output_cap): raising it to the limit lifted the ceiling (candidates RX-173).
    if (budget && cannot_close(*budget) && output_limit > close_tokens) { budget = output_limit - close_tokens; }
    return budget;
}

std::optional<std::uint32_t> thinking_output_cap(std::optional<std::uint32_t> budget, std::uint32_t output_limit,
                                                 std::uint32_t close_tokens) {
    if (budget && *budget < output_limit && output_limit - *budget < close_tokens) { return budget; }
    return std::nullopt;
}

infernix::ThinkingControlOptions thinking_controls(const GenerationRequest& request, const ServeOptions& server) {
    infernix::ThinkingControlOptions thinking;
    thinking.budget = request.thinking_budget ? request.thinking_budget : server.default_thinking_budget;
    // A token constraint owns every output step, so the guard's injected close has no room.
    if (request.token_constraint.empty()) { thinking.loop = server.reasoning_loop; }
    // A token constraint chooses every output step itself, the end of the turn included.
    thinking.end_turn_in_thinking = server.end_turn_in_thinking || !request.token_constraint.empty();
    return thinking;
}

SettledThinking settle_thinking(const GenerationRequest& request, const ServeOptions& server,
                                const ResolvedPromptSemantics& semantics, const infernix::PromptSummary& prompt,
                                infernix::ThinkingControlOptions requested, std::uint32_t requested_output_tokens,
                                std::uint32_t max_context) {
    SettledThinking out{.enabled = prompt.starts_in_reasoning || prompt.opens_reasoning,
                        .controls = requested,
                        .effort   = semantics.requested_effort()};
    if (!out.enabled) {
        // A prompt that cannot think, or one that opened the answer (/v1/decide's token constraints own every output
        // step): no budget.
        out.controls.budget.reset();
        return out;
    }
    if (semantics.enable_thinking == false) {
        // Thinking off, yet the turn can think: a model that opens reasoning in its output (its lowest effort, which
        // the frontend renders `none`, may still think), or a template that opened the thinking block in the prompt
        // itself (a custom template that ignores the switch). Either way the turn takes a thinking request's controls
        // and the same ceiling and answer room (RX-465); the effort is only named for the first.
        if (!prompt.opens_reasoning && !prompt.starts_in_reasoning) { return out; }
        out.controls = thinking_controls(request, server);
        if (prompt.opens_reasoning && !out.effort) { out.effort = infernix::ReasoningEffort::None; }
    }
    // The answer room follows the limit the request actually has: a prompt that leaves less context than max_tokens
    // would otherwise think to the end of the context.
    const std::uint32_t limit = effective_output_limit(requested_output_tokens, max_context, prompt.prompt_tokens);
    out.controls.budget = settle_thinking_budget(server, request.thinking_budget, limit, prompt.thinking_close_tokens);
    out.output_cap      = thinking_output_cap(out.controls.budget, limit, prompt.thinking_close_tokens);
    return out;
}

std::optional<GenerationRequest> omit_tool_result_media(const GenerationRequest& req) {
    std::optional<GenerationRequest> out;
    for (std::size_t m = 0; m < req.messages.size(); ++m) {
        if (req.messages[m].role != ChatRole::Tool) { continue; }
        for (std::size_t p = 0; p < req.messages[m].content.size(); ++p) {
            const ContentKind kind = req.messages[m].content[p].kind;
            if (kind != ContentKind::Image && kind != ContentKind::Video) { continue; }
            if (!out) { out = req; }
            ContentPart& part = out->messages[m].content[p];
            part.kind         = ContentKind::Text;
            part.text = std::string(kind == ContentKind::Image ? kToolImageOmittedNote : kToolVideoOmittedNote);
            part.type_raw = "text";
            part.source   = {};
            part.omitted_media = true;
        }
    }
    return out;
}

} // namespace infernix::serve
