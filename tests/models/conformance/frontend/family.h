#pragma once

// What the frontend contract test (test_frontend_contract.cpp) needs to know of a model family: how its frontend is made
// on the CPU, how its model spells a reply, which rules do not apply to it and where it is known to differ, each with its
// reason. A new family adds a traits struct here and nothing else.

#include "infernix/types/prompt.h"
#include "infernix/types/request.h"
#include "models/inkling2/frontend/frontend.h"
#include "models/mistral5/frontend/frontend.h"
#include "models/muse_glimmer/frontend/frontend.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/resources.h"
#include "real_test_env.h"
#include "text/tokenizer.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::test::frontend_contract {

using Tokens = std::vector<TokenId>;

struct Note {
    std::string_view rule;
    std::string_view reason; // one sentence and, for a difference, the source line
};

struct Call {
    std::string name;
    std::vector<std::pair<std::string, std::string>> arguments; // the value as JSON text
};

// A reply in the family's own syntax, built up in the order the model writes it. `said` tracks what a spelling must
// know of the text before it (Muse opens a new message between two).
class Reply {
public:
    Tokens ids;
    bool said = false;
    Reply& add(const Tokens& more) {
        ids.insert(ids.end(), more.begin(), more.end());
        return *this;
    }
};

inline std::string read_file(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error("cannot read " + path.string()); }
    return {std::istreambuf_iterator<char>(stream), {}};
}

// The families' resources are views: their texts live as long as the program.
inline std::string_view kept(std::string text) {
    static std::deque<std::string> texts;
    return texts.emplace_back(std::move(text));
}

// The arguments as one JSON object, spelled by hand so that a repeated key stays repeated.
inline std::string json_arguments(const Call& call) {
    std::string out = "{";
    for (const auto& [key, value] : call.arguments) { out += (out.size() > 1 ? "," : "") + ('"' + key + "\":") + value; }
    return out + "}";
}

// A string argument as its text (the tag formats write values without quotes).
inline std::string plain(const std::string& value) {
    return value.starts_with('"') ? nlohmann::json::parse(value).get<std::string>() : value;
}

inline Tokens join(std::initializer_list<Tokens> parts) {
    Tokens out;
    for (const Tokens& part : parts) { out.insert(out.end(), part.begin(), part.end()); }
    return out;
}

constexpr std::uint32_t kContext          = 65536;
constexpr std::size_t kGrammarCacheBytes  = std::size_t{64} << 20U;

// ---- qwen3_5 (qwen4 uses the same frontend) --------------------------------------------------------------------------
// The maintained chat template over a byte tokenizer built here, so it needs no model's files.
struct Qwen {
    using Frontend = models::qwen3_5::Frontend;
    static constexpr std::string_view name = "qwen3_5";
    static constexpr TokenId kEnd = 6, kThinkClose = 248069, kToolOpen = 248058, kToolClose = 248059;

    static constexpr Note absent[] = {{"", ""}};
    static constexpr Note differs[] = {
        {"raw/thinking-budget", "raw output counts and caps the thinking here (qwen3_5/frontend/output_session.cpp:417)"},
        {"raw/stop-token", "raw output always publishes the stop token (qwen3_5/frontend/frontend.cpp:1406)"},
        {"history/result-without-call", "no check pairs a result with a call (tools/chat_templates/qwen3_6.jinja renders it)"}};

    static std::string byte_symbol(std::uint8_t byte) {
        const auto printable = [](std::uint32_t b) { return (b >= 0x21 && b <= 0x7e) || (b >= 0xa1 && b <= 0xac) || b >= 0xae; };
        std::uint32_t mapped = 0;
        for (std::uint32_t candidate = 0; candidate < 256; ++candidate) {
            if (printable(candidate)) {
                if (candidate == byte) { return text::unicode_internal::codepoint_to_utf8(static_cast<std::int32_t>(byte)); }
            } else if (candidate == byte) {
                return text::unicode_internal::codepoint_to_utf8(static_cast<std::int32_t>(256 + mapped));
            } else {
                ++mapped;
            }
        }
        throw std::logic_error("no symbol for a byte");
    }

    static std::optional<Frontend> make(const std::filesystem::path& source) {
        using Json = nlohmann::json;
        Json vocab = Json::object(), added = Json::array(), decoder = Json::object();
        for (int byte = 0; byte < 256; ++byte) { vocab[byte_symbol(static_cast<std::uint8_t>(byte))] = 1000 + byte; }
        const std::pair<int, const char*> marks[] = {{6, "<eos>"},
                                                     {248045, "<|im_start|>"},
                                                     {248046, "<|im_end|>"},
                                                     {248053, "<|vision_start|>"},
                                                     {248054, "<|vision_end|>"},
                                                     {248056, "<|image_pad|>"},
                                                     {248057, "<|video_pad|>"},
                                                     {248058, "<tool_call>"},
                                                     {248059, "</tool_call>"},
                                                     {248068, "<think>"},
                                                     {248069, "</think>"}};
        for (const auto& [id, content] : marks) {
            Json entry{{"content", content}, {"single_word", false}, {"lstrip", false}, {"rstrip", false},
                       {"normalized", false}, {"special", content[1] == '|' || id == 6}};
            decoder[std::to_string(id)] = entry;
            entry["id"]                 = id;
            added.push_back(std::move(entry));
        }
        models::qwen3_5::FrontendResources resources;
        resources.tokenizer_json      = kept(Json{{"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}}, {"added_tokens", added}}.dump());
        resources.chat_template_jinja = kept(read_file(source / "tools" / "chat_templates" / "qwen3_6.jinja"));
        resources.tokenizer_config_json = kept(Json{{"add_bos_token", false},
                                                    {"add_prefix_space", false},
                                                    {"pad_token", "<|endoftext|>"},
                                                    {"chat_template", resources.chat_template_jinja},
                                                    {"added_tokens_decoder", decoder}}
                                                   .dump());
        resources.generation_config_json = R"({"eos_token_id":[6]})";
        resources.tokenizer = std::make_shared<const text::Tokenizer>(text::TokenizerResources{
            resources.tokenizer_json, resources.tokenizer_config_json, resources.generation_config_json});
        resources.public_token_count = static_cast<std::uint32_t>(resources.tokenizer->vocab_size());
        models::qwen3_5::FrontendOptions options;
        options.vision_enabled      = false;
        options.max_context         = kContext;
        options.grammar_cache_bytes = kGrammarCacheBytes;
        return models::qwen3_5::make_frontend(resources, options);
    }

    // The prompt opens the thinking, so a reply is the thinking's text, its close, then the answer.
    static void think(Reply&, const Frontend&) {}
    static void close(Reply& r, const Frontend& f) { r.add({kThinkClose}).add(f.tokenize_text("\n\n")); }
    static void answer(Reply&, const Frontend&) {}
    static void call(Reply& r, const Frontend& f, const Call& c) {
        std::string body = "\n<function=" + c.name + ">\n";
        for (const auto& [key, value] : c.arguments) { body += "<parameter=" + key + ">\n" + plain(value) + "\n</parameter>\n"; }
        r.add({kToolOpen}).add(f.tokenize_text(body + "</function>\n")).add({kToolClose});
    }
    static void seal(Reply&, const Frontend&) {} // what closes the last block before the end of the turn
    static TokenId end(const Frontend&) { return kEnd; }
};

// ---- inkling2 ------------------------------------------------------------------------------------------------------
struct Inkling {
    using Frontend = models::inkling2::Frontend;
    static constexpr std::string_view name = "inkling2";

    static constexpr Note absent[] = {
        {"cuts/loop-guard-stop", "no reasoning-loop guard yet (inkling2/frontend/output_session.cpp:427)"},
        {"cuts/loop-guard-conclude", "no reasoning-loop guard yet (inkling2/frontend/output_session.cpp:427)"}};
    static constexpr Note differs[] = {
        {"raw/stop-token", "raw output always publishes the stop token (inkling2/frontend/output_session.cpp)"},
        {"history/result-without-call", "no check pairs a result with a call (tools/chat_templates/inkling2.jinja:54)"},
        {"calls/repeated-key", "a call's JSON goes out as the model wrote it; readers take a key's last value"}};

    static inline std::shared_ptr<const text::Tokenizer> tokenizer;

    static std::optional<Frontend> make(const std::filesystem::path& source) {
        const char* directory = ::infernix::test::test_env("INFERNIX_TEST_INKLING_TOKENIZER_DIR");
        if (directory == nullptr || *directory == '\0') { return std::nullopt; }
        const std::filesystem::path root(directory);
        models::inkling2::FrontendResources resources;
        resources.tokenizer_json         = kept(read_file(root / "tokenizer.json"));
        resources.tokenizer_config_json  = kept(read_file(root / "tokenizer_config.json"));
        resources.generation_config_json = kept(read_file(root / "generation_config.json"));
        resources.chat_template_jinja    = kept(read_file(source / "tools" / "chat_templates" / "inkling2.jinja"));
        tokenizer = std::make_shared<const text::Tokenizer>(text::TokenizerResources{
            .tokenizer_json         = resources.tokenizer_json,
            .tokenizer_config_json  = resources.tokenizer_config_json,
            .generation_config_json = resources.generation_config_json,
            .pipeline               = text::TokenizerPipeline::Inkling});
        resources.tokenizer = tokenizer;
        return std::optional<Frontend>(std::in_place, resources,
                                       models::inkling2::FrontendOptions{.max_context         = kContext,
                                                                         .grammar_cache_bytes = kGrammarCacheBytes});
    }

    static TokenId mark(const char* spelling) { return tokenizer->find_added_token(spelling)->id; }
    static Tokens header(const char* kind) { return {mark("<|message_model|>"), mark(kind)}; }
    static void think(Reply& r, const Frontend&) { r.add(header("<|content_thinking|>")); }
    static void close(Reply& r, const Frontend&) { r.add({mark("<|end_message|>")}); }
    // A visible block needs its close before the next block; `call` and the reply's end write it.
    static void answer(Reply& r, const Frontend&) {
        r.add(header("<|content_text|>"));
        r.said = true;
    }
    static void call(Reply& r, const Frontend& f, const Call& c) {
        if (r.said) { close(r, f); }
        r.said = false;
        r.add(header("<|content_invoke_tool_json|>"))
            .add(f.tokenize_text(R"({"name":")" + c.name + R"(","args":)" + json_arguments(c) + "}"))
            .add({mark("<|end_message|>")});
    }
    static void seal(Reply& r, const Frontend& f) {
        if (r.said) { close(r, f); }
    }
    static TokenId end(const Frontend&) { return mark("<|content_model_end_sampling|>"); }
};

// ---- mistral5 ------------------------------------------------------------------------------------------------------
struct Mistral {
    using Frontend = models::mistral5::Frontend;
    static constexpr std::string_view name = "mistral5";

    static constexpr Note absent[] = {{"", ""}};
    static constexpr Note differs[] = {
        {"calls/repeated-key", "a call's JSON goes out as the model wrote it; readers take a key's last value"}};

    static inline models::mistral5::ChatTokens marks;

    static std::optional<Frontend> make(const std::filesystem::path&) {
        const char* path = ::infernix::test::test_env("INFERNIX_TEST_MISTRAL5_TEKKEN");
        if (path == nullptr || *path == '\0') { return std::nullopt; }
        const std::string_view tekken = kept(read_file(path));
        const auto tokenizer     = std::make_shared<const text::Tokenizer>(
            text::TokenizerResources{.tokenizer_json = tekken, .pipeline = text::TokenizerPipeline::Tekken});
        marks = models::mistral5::ChatTokens::of(*tokenizer);
        return std::optional<Frontend>(
            std::in_place, models::mistral5::FrontendResources{.tokenizer = tokenizer},
            models::mistral5::FrontendOptions{.max_context = kContext, .grammar_cache_bytes = kGrammarCacheBytes});
    }

    static void think(Reply& r, const Frontend&) { r.add({marks.think}); }
    static void close(Reply& r, const Frontend&) { r.add({marks.think_end}); }
    static void answer(Reply&, const Frontend&) {}
    static void call(Reply& r, const Frontend& f, const Call& c) {
        r.add({marks.tool_calls}).add(f.tokenize_text(c.name)).add({marks.args}).add(f.tokenize_text(json_arguments(c)));
    }
    static void seal(Reply&, const Frontend&) {}
    static TokenId end(const Frontend&) { return marks.eos; }
};

// ---- muse_glimmer --------------------------------------------------------------------------------------------------
struct Muse {
    using Frontend = models::muse_glimmer::Frontend;
    static constexpr std::string_view name = "muse_glimmer";

    static constexpr Note absent[] = {{"", ""}};
    static constexpr Note differs[] = {
        {"length/tokenize-chat", "tokenize_chat renders without the generation opener (muse_glimmer/frontend/frontend.cpp:1102)"}};

    static std::optional<Frontend> make(const std::filesystem::path&) {
        const char* directory = ::infernix::test::test_env("INFERNIX_TEST_MUSE_RELEASE_METADATA");
        if (directory == nullptr || *directory == '\0') { return std::nullopt; }
        const std::filesystem::path root(directory);
        return std::optional<Frontend>(
            std::in_place,
            models::muse_glimmer::FrontendResources{read_file(root / "tokenizer.json"), read_file(root / "tokenizer_config.json"),
                                                    read_file(root / "generation_config.json"), read_file(root / "chat_template.jinja")},
            models::muse_glimmer::FrontendOptions{.max_context = kContext, .grammar_cache_bytes = kGrammarCacheBytes});
    }

    // The prompt ends after `<|start|>assistant`: a reply names its recipient and its body; a further message starts anew.
    static void message(Reply& r, const Frontend& f, const std::string& recipient) {
        namespace muse = models::muse_glimmer;
        if (r.said) {
            r.add({muse::kEndMessage, muse::kMessageStart}).add(f.tokenize_text("assistant"));
        }
        r.said = false;
        r.add(f.tokenize_text(" to=" + recipient)).add({muse::kMessageBody});
    }
    static void think(Reply& r, const Frontend& f) { message(r, f, "self"); }
    static void close(Reply& r, const Frontend& f) {
        namespace muse = models::muse_glimmer;
        r.add({muse::kEndMessage, muse::kMessageStart}).add(f.tokenize_text("assistant"));
    }
    static void answer(Reply& r, const Frontend& f) {
        message(r, f, "user");
        r.said = true;
    }
    static void call(Reply& r, const Frontend& f, const Call& c) {
        message(r, f, c.name);
        std::string body = "<atem:function_calls>\n<atem:invoke name=\"" + c.name + "\">\n";
        for (const auto& [key, value] : c.arguments) {
            body += "<atem:parameter name=\"" + key + "\">" + plain(value) + "</atem:parameter>\n";
        }
        r.add(f.tokenize_text(body + "</atem:invoke>\n</atem:function_calls>"));
        r.said = true;
    }
    static void seal(Reply&, const Frontend&) {}
    static TokenId end(const Frontend&) { return models::muse_glimmer::kEndTurn; }
};

} // namespace infernix::test::frontend_contract
