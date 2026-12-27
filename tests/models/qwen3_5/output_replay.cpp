// Output replay: recorded generations (a request body and the token ids the server generated for it) through the
// Qwen output session, CPU only, as the server prepares the request and as the Engine drives the session round by
// round. Each case runs under one or more partitions (the whole stream as one round, one token a round, seeded
// rounds of 1-16 tokens, those rounds each previewed, discarded and previewed again, and prefix cuts: the stream cut
// at every position within 40 tokens after each `<tool_call>` or `</think>` token and at 23 evenly spaced ones,
// ended once by the output budget and once by a cancellation) and optionally under another tool route; each run
// writes its stream events (every
// commit's text deltas and tool-call deltas, the reasoning ban before each round, the decision) and its final parse
// (the calls, the parse diagnostics, the constraint observation, the thinking stats). Used to compare readers of the
// output protocol on a recorded corpus (two builds' outputs compared byte for byte), not as a registered test.
//
// usage: infernix_output_replay --resources DIR --architecture qwen3_5|qwen3_5_moe|qwen4 --cases FILE --out FILE
//                               [--partitions whole,single,rounds,discard,cuts]
//                               [--routes recorded,constrained,free,tolerant]
//                               [--masks]
// DIR holds the artifact's text resources (tokenizer.json, tokenizer_config.json, chat_template.jinja,
// generation_config.json, sampling.json when present). Each line of the cases file:
//   {"id": "...", "serve_argv": [...], "protocol": "openai_chat_completions" | "anthropic_messages",
//    "body": {...}, "generated_token_ids": [...]}
// The routes override the request's tool protection: constrained (Basic), free (Automatic, strict parser) and
// tolerant (Automatic, --tolerant-tool-calls); recorded keeps what the request and the server flags chose.
// --masks also writes, for the single and rounds partitions of a constrained run, a digest of each position's token
// mask (asked before each preview with the round's tokens as drafts, as the Engine asks) and counts the masks that
// refuse their recorded token. A thinking control (a budget's or the loop guard's) is applied as the Engine applies
// it: its tokens previewed and committed after the round that asked for it, taken from the recorded ids when they
// hold them and inserted otherwise.

#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/resources.h"
#include "serve/anthropic_messages.h"
#include "serve/openai_chat.h"
#include "serve/request_json.h"
#include "serve/serve_options.h"
#include "serve/translate.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::ordered_json;
namespace q  = infernix::models::qwen3_5;
namespace sv = infernix::serve;
using infernix::FinishReason;
using infernix::TokenId;

// The time spent in GrammarSession::masks and the positions it filled, over the whole run.
std::chrono::steady_clock::duration g_mask_time{};
std::uint64_t g_mask_written   = 0; // the positions a fill wrote (the rest kept the fixed mask their slot held)
std::uint64_t g_mask_positions = 0;

std::string read_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("cannot open " + path); }
    std::ostringstream contents;
    contents << file.rdbuf();
    return contents.str();
}

std::string read_optional(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { return {}; }
    std::ostringstream contents;
    contents << file.rdbuf();
    return contents.str();
}

const char* finish_name(FinishReason reason) {
    switch (reason) {
    case FinishReason::None: return "none";
    case FinishReason::OutputLimit: return "output_limit";
    case FinishReason::ContextCapacity: return "context_capacity";
    case FinishReason::StopToken: return "stop_token";
    case FinishReason::StopString: return "stop_string";
    case FinishReason::Cancelled: return "cancelled";
    }
    return "?";
}

const char* branch_name(infernix::ConstraintOutputBranch branch) {
    switch (branch) {
    case infernix::ConstraintOutputBranch::Undecided: return "undecided";
    case infernix::ConstraintOutputBranch::Content: return "content";
    case infernix::ConstraintOutputBranch::Tools: return "tools";
    }
    return "?";
}

Json diagnostics_json(const infernix::ToolCallParseDiagnostics& d) {
    return Json{{"marker_seen", d.marker_seen},
                {"structured_call_count", d.structured_call_count},
                {"empty_arguments_omitted", d.empty_arguments_omitted},
                {"schema_mismatch_arguments", d.schema_mismatch_arguments},
                {"duplicate_parameters_repaired", d.duplicate_parameters_repaired},
                {"arguments_unwrapped", d.arguments_unwrapped},
                {"required_arguments_missing", d.required_arguments_missing},
                {"notation_calls", d.notation_calls},
                {"fallback_reason", infernix::tool_call_parse_fallback_reason_name(d.fallback_reason)},
                {"repeated_call_text", d.repeated_call_text},
                {"repeated_answer_text", d.repeated_answer_text},
                {"tolerant_recovered", d.tolerant_recovered},
                {"recovered_from_reasoning", d.recovered_from_reasoning}};
}

// FNV-1a over a mask's words.
std::string digest(std::span<const std::uint32_t> words) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const std::uint32_t word : words) {
        for (int shift = 0; shift < 32; shift += 8) {
            hash ^= (word >> shift) & 0xFFU;
            hash *= 1099511628211ULL;
        }
    }
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(hash));
    return text;
}

struct Resources {
    std::string tokenizer_json, tokenizer_config_json, chat_template, generation_config_json, sampling_json;
    std::shared_ptr<const infernix::text::Tokenizer> tokenizer;
};

q::Frontend make_frontend(const Resources& source, infernix::models::Architecture architecture,
                          const sv::ServeOptions& options) {
    q::FrontendResources resources{.tokenizer_json         = source.tokenizer_json,
                                   .tokenizer_config_json  = source.tokenizer_config_json,
                                   .chat_template_jinja    = source.chat_template,
                                   .generation_config_json = source.generation_config_json,
                                   .sampling_json          = source.sampling_json};
    resources.tokenizer          = source.tokenizer;
    resources.public_token_count = static_cast<std::uint32_t>(source.tokenizer->vocab_size());
    q::FrontendOptions frontend;
    frontend.chat_template_path = options.chat_template_path;
    frontend.architecture       = architecture;
    frontend.vision_enabled     = false;
    frontend.max_context        = options.max_context;
    // Only Flash-Next's instance passes the message (qwen4_instance.cpp frontend_options).
    if (architecture == infernix::models::Architecture::Qwen4) {
        frontend.thinking_budget_message = options.thinking_budget_message;
    }
    return q::make_frontend(resources, frontend);
}

struct Prepared {
    infernix::RequestOptions options;
    q::PreparedPrompt prompt;
    std::uint32_t prompt_tokens = 0;
};

enum class Route { Recorded, Constrained, Free, Tolerant };

const char* route_name(Route route) {
    switch (route) {
    case Route::Recorded: return "recorded";
    case Route::Constrained: return "constrained";
    case Route::Free: return "free";
    case Route::Tolerant: return "tolerant";
    }
    return "?";
}

Prepared prepare(const q::Frontend& frontend, sv::ServeOptions server, const std::string& protocol,
                 const Json& body, Route route) {
    sv::GenerationRequest request;
    sv::RequestLimits limits;
    limits.default_max_tokens = server.default_max_tokens;
    if (protocol == "openai_chat_completions") {
        request = sv::parse_chat_completion_request(body, limits).generation;
    } else if (protocol == "anthropic_messages") {
        limits.claude_code_prompt = server.claude_code_prompt;
        request                   = sv::parse_anthropic_messages_request(body, limits).generation;
    } else {
        throw std::invalid_argument("unknown protocol " + protocol);
    }
    switch (route) {
    case Route::Recorded: break;
    case Route::Constrained: request.tool_choice.constraints = infernix::ToolConstraintMode::Basic; break;
    case Route::Free:
        request.tool_choice.constraints = infernix::ToolConstraintMode::Automatic;
        server.tolerant_tool_calls      = false;
        break;
    case Route::Tolerant:
        request.tool_choice.constraints = infernix::ToolConstraintMode::Automatic;
        server.tolerant_tool_calls      = true;
        break;
    }
    if (std::optional<sv::GenerationRequest> noted = sv::omit_tool_result_media(request)) { request = *noted; }
    const sv::ResolvedPromptSemantics semantics = sv::resolve_prompt_semantics(request, server);
    Prepared out;
    out.options = sv::to_request_options(request, server, semantics, false);
    infernix::PromptInput input = sv::to_prompt_input(request, semantics, [](const sv::ContentPart&) -> infernix::OwnedMedia {
        throw std::invalid_argument("the replay has no media");
    });
    out.prompt                = frontend.prepare(std::move(input));
    const auto summary        = out.prompt.summary();
    out.prompt_tokens         = summary.prompt_tokens;
    const sv::SettledThinking thinking =
        sv::settle_thinking(request, server, semantics, summary, out.options.execution.thinking,
                            out.options.execution.requested_output_tokens, server.max_context);
    out.options.execution.thinking = thinking.controls;
    return out;
}

// Single: one token a round. Rounds: seeded rounds of 1-16 tokens. Discard: those rounds, each previewed, discarded
// and previewed again before its commit (the Engine's rolled-back speculation). Cut: the whole stream up to `cut`
// tokens as one round, then ended by the output budget (CutBudget) or a cancellation (CutCancel).
enum class Partition { Whole, Single, Rounds, Discard, CutBudget, CutCancel };

const char* partition_name(Partition partition) {
    switch (partition) {
    case Partition::Whole: return "whole";
    case Partition::Single: return "single";
    case Partition::Rounds: return "rounds";
    case Partition::Discard: return "discard";
    case Partition::CutBudget: return "cut-budget";
    case Partition::CutCancel: return "cut-cancel";
    }
    return "?";
}

Json published(q::PublishedOutput& output) {
    Json deltas = Json::array();
    for (const infernix::OutputDelta& delta : output) {
        deltas.push_back(Json::array({delta.channel == infernix::OutputChannel::Reasoning ? "r" : "c", delta.text}));
    }
    Json calls = Json::array();
    for (const infernix::ToolCallDelta& delta : output.tool_calls()) {
        calls.push_back(Json::array({delta.index, delta.name, delta.arguments, delta.complete}));
    }
    Json out{{"out", std::move(deltas)}};
    if (!calls.empty()) { out["calls"] = std::move(calls); }
    return out;
}

bool mask_allows(std::span<const std::uint32_t> mask, TokenId token) {
    return token >= 0 && static_cast<std::size_t>(token) / 32 < mask.size() &&
           ((mask[static_cast<std::size_t>(token) / 32] >> (static_cast<std::uint32_t>(token) % 32)) & 1U) != 0;
}

Json run(const q::Frontend& frontend, const Prepared& prepared, const std::vector<TokenId>& all_ids,
         std::uint32_t max_context, Partition partition, std::size_t cut, std::uint64_t seed, bool masks,
         std::size_t mask_words) {
    const infernix::RequestOptions& options = prepared.options;
    q::OutputSession session = frontend.make_output_session(prepared.prompt, options.stop, options.output,
                                                             options.execution.thinking, options.constraint,
                                                             options.tool_choice);
    const bool cutting = partition == Partition::CutBudget || partition == Partition::CutCancel;
    const std::vector<TokenId> ids(all_ids.begin(), all_ids.begin() + static_cast<std::ptrdiff_t>(
                                                         cutting ? std::min(cut, all_ids.size()) : all_ids.size()));
    // The Engine's budget: the requested output tokens, or the room the prompt leaves in the context.
    const std::uint32_t requested = options.execution.requested_output_tokens;
    const std::uint32_t capacity  = max_context - prepared.prompt_tokens + 1U;
    std::uint32_t remaining       = std::min(requested, capacity);
    FinishReason limit            = requested <= capacity ? FinishReason::OutputLimit : FinishReason::ContextCapacity;
    if (partition == Partition::CutBudget) {
        remaining = static_cast<std::uint32_t>(ids.size());
        limit     = FinishReason::OutputLimit;
    }
    // The Engine's admission: a thinking budget must leave room for its control and one model token after it.
    session.validate_generation_capacity(remaining);
    const bool with_masks = masks && session.constrained() &&
                            (partition == Partition::Single || partition == Partition::Rounds);

    Json rounds = Json::array();
    std::mt19937_64 random(seed);
    std::size_t at        = 0;
    FinishReason finished = FinishReason::None;
    std::uint64_t masks_written = 0, masks_refusing = 0;
    // The row's mask slots (17: a round's at most 16 tokens and the position after them) and the fixed mask each
    // holds (runtime::TokenMaskProvider::fill).
    std::vector<std::uint32_t> slots(with_masks ? 17 * mask_words : 0);
    std::vector<const std::uint32_t*> held(17, nullptr);
    while (at < ids.size() && finished == FinishReason::None) {
        std::size_t size = ids.size() - at;
        if (partition == Partition::Single) { size = 1; }
        if (partition == Partition::Rounds || partition == Partition::Discard) {
            size = std::min<std::size_t>(size, 1 + random() % 16);
        }
        const std::uint32_t model_room = session.model_token_budget_remaining(remaining);
        if (model_room == 0) { throw std::runtime_error("no licensed model tokens outside a thinking control"); }
        size = std::min<std::size_t>(size, std::min(model_room, remaining));
        Json round{{"n", size}};
        const infernix::runtime::ReasoningBan ban = session.reasoning_ban();
        round["ban"] = Json::array({ban.close, ban.ends[0], ban.ends[1], ban.withheld});
        const std::span<const TokenId> tokens(ids.data() + at, size);
        if (with_masks) {
            // Before the preview, as the Engine asks: the round's tokens as drafts, one mask per position (the
            // position after the last token too). Each recorded token must be allowed at its position.
            // As a program's row: the fill writes only the positions whose slot does not hold their mask already, and
            // each recorded mask is what the slot holds after the round's upload.
            if (size + 1 > held.size()) { throw std::logic_error("a round has more positions than the row's slots"); }
            std::vector<std::uint32_t> words((size + 1) * mask_words);
            const auto started              = std::chrono::steady_clock::now();
            const infernix::runtime::MaskFill fill =
                session.grammar_masks(tokens, words, std::span(held.data(), size + 1));
            g_mask_time += std::chrono::steady_clock::now() - started;
            g_mask_positions += size + 1;
            g_mask_written += static_cast<std::uint64_t>(std::popcount(fill.written));
            for (std::size_t position = 0; position <= size; ++position) {
                if (((fill.written >> position) & 1U) != 0) {
                    std::copy_n(words.data() + position * mask_words, mask_words, slots.data() + position * mask_words);
                }
            }
            const std::uint64_t dead = fill.dead;
            Json digests             = Json::array();
            for (std::size_t position = 0; position < size; ++position) {
                const std::span<const std::uint32_t> mask(slots.data() + position * mask_words, mask_words);
                ++masks_written;
                if (((dead >> position) & 1U) != 0) {
                    digests.push_back("dead");
                    ++masks_refusing;
                    continue;
                }
                if (!mask_allows(mask, tokens[position])) { ++masks_refusing; }
                digests.push_back(digest(mask));
            }
            round["masks"] = std::move(digests);
        }
        if (partition == Partition::Discard) {
            (void)session.preview_model(tokens, remaining, limit);
            session.discard_preview();
        }
        const infernix::runtime::OutputDecision decision = session.preview_model(tokens, remaining, limit);
        round["a"] = decision.accepted_tokens;
        round["f"] = finish_name(decision.finish_reason);
        if (decision.continuation != infernix::runtime::ContinuationAction::Decode) {
            round["k"] = static_cast<int>(decision.continuation);
        }
        if (decision.prefix_execution_split_after) { round["split"] = *decision.prefix_execution_split_after; }
        q::PublishedOutput output = session.commit_preview();
        round.update(published(output));
        rounds.push_back(std::move(round));
        at += decision.accepted_tokens;
        remaining -= decision.accepted_tokens;
        finished = decision.finish_reason;
        if (finished == FinishReason::None && decision.accepted_tokens != size) {
            throw std::runtime_error("a round accepted part of its tokens without finishing");
        }
        if (decision.continuation == infernix::runtime::ContinuationAction::ApplyTargetControl) {
            // The Engine's next step: the pending control tokens (a thinking budget's or the loop guard's), previewed
            // and committed as forced tokens. The recorded ids hold them where the server applied the control;
            // elsewhere (a crafted output) they are inserted, and the ids after them continue the output.
            const std::span<const TokenId> pending = session.pending_control_tokens();
            const std::vector<TokenId> control(pending.begin(), pending.end());
            if (control.empty() || control.size() > remaining) {
                throw std::runtime_error("thinking control does not fit the budget");
            }
            const bool recorded = ids.size() - at >= control.size() &&
                                  std::equal(control.begin(), control.end(), ids.begin() + static_cast<std::ptrdiff_t>(at));
            Json applied_round{{"control", control.size()}, {"recorded", recorded}};
            const infernix::runtime::ReasoningBan control_ban = session.reasoning_ban();
            applied_round["ban"] =
                Json::array({control_ban.close, control_ban.ends[0], control_ban.ends[1], control_ban.withheld});
            const infernix::runtime::OutputDecision applied = session.preview_control(control, remaining);
            applied_round["a"] = applied.accepted_tokens;
            if (applied.prefix_execution_split_after) { applied_round["split"] = *applied.prefix_execution_split_after; }
            q::PublishedOutput control_output = session.commit_preview();
            applied_round.update(published(control_output));
            rounds.push_back(std::move(applied_round));
            if (recorded) { at += control.size(); }
            remaining -= static_cast<std::uint32_t>(control.size());
        }
    }
    Json result{{"rounds", std::move(rounds)}};
    if (finished == FinishReason::None) {
        // The stream ended between rounds (a cancellation or a deadline): the Engine's terminal preview.
        (void)session.preview_terminal(FinishReason::Cancelled);
        q::PublishedOutput output = session.commit_preview();
        result["terminal"]        = published(output);
        finished                  = FinishReason::Cancelled;
    }
    if (with_masks) {
        result["masks_written"]  = masks_written;
        result["masks_refusing"] = masks_refusing;
    }
    result["consumed"] = at;
    result["finish"]   = finish_name(finished);
    Json tool_calls    = Json::array();
    for (const infernix::GeneratedToolCall& call : session.take_tool_calls()) {
        tool_calls.push_back(Json::array({call.name, call.arguments_json}));
    }
    result["tool_calls"]       = std::move(tool_calls);
    result["diagnostics"]      = diagnostics_json(session.tool_call_parse_diagnostics());
    result["reasoning_tokens"] = session.reasoning_tokens();
    const infernix::ThinkingBudgetStats thinking = session.thinking_stats();
    result["thinking"] = Json{{"model_thinking_tokens", thinking.model_thinking_tokens},
                              {"injected_tokens", thinking.injected_tokens},
                              {"applied", thinking.applied},
                              {"loop_detected", thinking.loop_detected}};
    result["constrained"] = session.constrained();
    if (const auto observation = session.constraint_observation()) {
        result["observation"] = Json{{"branch", branch_name(observation->branch)},
                                     {"complete", observation->complete},
                                     {"terminated", observation->terminated}};
    }
    if (const auto stop = session.matched_stop_string()) { result["stop"] = *stop; }
    return result;
}

// The cut points of a stream of `size` tokens: every position within 40 tokens after each marker (a `<tool_call>`
// or `</think>` token), and 23 evenly spaced ones; each short of the recorded end.
std::vector<std::size_t> cut_points(const std::vector<TokenId>& ids, const std::vector<TokenId>& markers) {
    std::vector<std::size_t> cuts;
    for (std::size_t at = 0; at < ids.size(); ++at) {
        if (std::find(markers.begin(), markers.end(), ids[at]) == markers.end()) { continue; }
        for (std::size_t k = at; k <= at + 40 && k < ids.size(); ++k) {
            if (k > 0) { cuts.push_back(k); }
        }
    }
    const std::size_t stride = std::max<std::size_t>(1, ids.size() / 24);
    for (std::size_t k = stride; k < ids.size(); k += stride) { cuts.push_back(k); }
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    return cuts;
}

std::vector<std::string> split(const std::string& text) {
    std::vector<std::string> parts;
    std::stringstream stream(text);
    for (std::string part; std::getline(stream, part, ',');) {
        if (!part.empty()) { parts.push_back(part); }
    }
    return parts;
}

} // namespace

int replay(int argc, char** argv) {
    std::string resources_dir, cases_path, out_path, architecture_name = "qwen3_5";
    std::string partitions_arg = "whole,single,rounds", routes_arg = "recorded";
    bool masks = false;
    for (int index = 1; index < argc; ++index) {
        const std::string arg = argv[index];
        const auto value      = [&]() -> std::string {
            if (index + 1 >= argc) { throw std::invalid_argument(arg + " needs a value"); }
            return argv[++index];
        };
        if (arg == "--resources") { resources_dir = value(); }
        else if (arg == "--cases") { cases_path = value(); }
        else if (arg == "--out") { out_path = value(); }
        else if (arg == "--architecture") { architecture_name = value(); }
        else if (arg == "--partitions") { partitions_arg = value(); }
        else if (arg == "--routes") { routes_arg = value(); }
        else if (arg == "--masks") { masks = true; }
        else {
            std::cerr << "unknown argument " << arg << '\n';
            return 2;
        }
    }
    if (resources_dir.empty() || cases_path.empty() || out_path.empty()) {
        std::cerr << "usage: infernix_output_replay --resources DIR --architecture NAME --cases FILE --out FILE\n";
        return 2;
    }
    const infernix::models::Architecture architecture =
        architecture_name == "qwen4"     ? infernix::models::Architecture::Qwen4
        : architecture_name == "qwen3_5_moe" ? infernix::models::Architecture::Qwen3_5Moe
                                             : infernix::models::Architecture::Qwen3_5;
    std::vector<Partition> partitions;
    for (const std::string& name : split(partitions_arg)) {
        partitions.push_back(name == "whole"     ? Partition::Whole
                             : name == "single"  ? Partition::Single
                             : name == "discard" ? Partition::Discard
                             : name == "cuts"    ? Partition::CutBudget
                                                 : Partition::Rounds);
    }
    std::vector<Route> routes;
    for (const std::string& name : split(routes_arg)) {
        routes.push_back(name == "constrained" ? Route::Constrained
                         : name == "free"      ? Route::Free
                         : name == "tolerant"  ? Route::Tolerant
                                               : Route::Recorded);
    }

    Resources resources;
    resources.tokenizer_json         = read_file(resources_dir + "/tokenizer.json");
    resources.tokenizer_config_json  = read_file(resources_dir + "/tokenizer_config.json");
    resources.chat_template          = read_file(resources_dir + "/chat_template.jinja");
    resources.generation_config_json = read_file(resources_dir + "/generation_config.json");
    resources.sampling_json          = read_optional(resources_dir + "/sampling.json");
    resources.tokenizer = std::make_shared<const infernix::text::Tokenizer>(infernix::text::TokenizerResources{
        .tokenizer_json         = resources.tokenizer_json,
        .tokenizer_config_json  = resources.tokenizer_config_json,
        .generation_config_json = resources.generation_config_json,
        .pipeline               = infernix::text::qwen_tokenizer_pipeline(resources.tokenizer_json)});

    std::ifstream cases(cases_path, std::ios::binary);
    if (!cases) {
        std::cerr << "cannot open " << cases_path << '\n';
        return 2;
    }
    std::ofstream out(out_path, std::ios::binary);
    std::map<std::string, std::pair<sv::ServeOptions, std::unique_ptr<q::Frontend>>> servers;
    std::size_t lines = 0, failures = 0;
    for (std::string line; std::getline(cases, line);) {
        if (line.empty()) { continue; }
        ++lines;
        const Json item        = Json::parse(line);
        const std::string id   = item.at("id").get<std::string>();
        const Json& serve_argv = item.at("serve_argv");
        const std::string key  = serve_argv.dump();
        if (!servers.contains(key)) {
            std::vector<std::string> args;
            for (const auto& arg : serve_argv) { args.push_back(arg.get<std::string>()); }
            std::vector<char*> pointers;
            for (std::string& arg : args) { pointers.push_back(arg.data()); }
            sv::ServeOptions options;
            try {
                options = sv::parse_serve_options(static_cast<int>(pointers.size()), pointers.data());
            } catch (const std::exception& error) {
                std::cerr << cases_path << ": case " << id << ": its serve_argv does not parse: " << error.what() << '\n';
                return 2;
            }
            auto frontend = std::make_unique<q::Frontend>(make_frontend(resources, architecture, options));
            servers.emplace(key, std::make_pair(std::move(options), std::move(frontend)));
        }
        const auto& [server, frontend] = servers.at(key);
        // The marker tokens the cut points follow: the model's own `<tool_call>` and `</think>`.
        std::vector<TokenId> markers;
        for (const char* spelling : {"<tool_call>", "</think>"}) {
            const std::vector<TokenId> marker = frontend->tokenize_text(spelling);
            if (marker.size() == 1) { markers.push_back(marker.front()); }
        }
        std::vector<TokenId> ids;
        for (const auto& token : item.at("generated_token_ids")) { ids.push_back(token.get<TokenId>()); }
        for (const Route route : routes) {
            std::optional<Prepared> prepared;
            std::string prepare_error;
            try {
                prepared.emplace(prepare(*frontend, server, item.at("protocol").get<std::string>(), item.at("body"), route));
            } catch (const std::exception& error) {
                prepare_error = error.what();
            }
            // "cuts" expands to both cut endings at every cut point.
            std::vector<std::pair<Partition, std::size_t>> runs;
            for (const Partition partition : partitions) {
                if (partition != Partition::CutBudget) {
                    runs.emplace_back(partition, 0);
                    continue;
                }
                for (const std::size_t cut : cut_points(ids, markers)) {
                    runs.emplace_back(Partition::CutBudget, cut);
                    runs.emplace_back(Partition::CutCancel, cut);
                }
            }
            for (const auto& [partition, cut] : runs) {
                Json record{{"id", id}, {"route", route_name(route)}, {"partition", partition_name(partition)}};
                if (partition == Partition::CutBudget || partition == Partition::CutCancel) { record["cut"] = cut; }
                if (!prepared) {
                    record["error"] = "prepare: " + prepare_error;
                    ++failures;
                } else {
                    try {
                        record["prompt_tokens"] = prepared->prompt_tokens;
                        Json result = run(*frontend, *prepared, ids, server.max_context, partition, cut,
                                          std::hash<std::string>{}(id), masks,
                                          (resources.tokenizer->vocab_size() + 31) / 32);
                        record.update(result);
                    } catch (const std::exception& error) {
                        record["error"] = std::string("run: ") + error.what();
                        ++failures;
                    }
                }
                out << record.dump(-1, ' ', false, Json::error_handler_t::replace) << '\n';
            }
        }
    }
    std::cerr << lines << " cases, " << failures << " runs failed\n";
    if (g_mask_positions != 0) {
        // The CPU cost of the masks (matcher and companion), the Engine's per-round grammar work: not in the records.
        // The positions whose words a program would upload (its slots keep fixed masks across a row's rounds).
        std::cerr << "slots: " << g_mask_written << " of " << g_mask_positions << " positions written\n";
        std::cerr << "masks: " << g_mask_positions << " positions, "
                  << std::chrono::duration<double, std::milli>(g_mask_time).count() << " ms\n";
    }
    return 0;
}

// An error outside a case's own handling (an argument, the resources, a frontend that cannot be made) names itself
// instead of ending the process with no output.
int main(int argc, char** argv) {
    try {
        return replay(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "infernix_output_replay: " << error.what() << '\n';
        return 1;
    }
}
