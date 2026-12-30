// The constrained tool route's companion (tool_call_rules.cpp) and its token table (call_framing_table.h) against
// CallFraming's reading of each token's bytes:
// - the table: at every framing state canonical bytes reach (with each answer to the reader's questions that are not
//   about names), every vocabulary token reads as its entry says, listed or not, from the state's own JSON depth;
// - the companion: at every token of canonical outputs for several contracts, filtering an all-ones mask leaves
//   exactly the tokens it accepts there, over the whole vocabulary; its decisions on names refuse what the decoder
//   refuses (an unknown tool, a repeated parameter, a strict tool's undeclared or out-of-order one); and it keeps the
//   grammar's rules on what the decoder reads anyway (names, required parameters, UTF-8, the next call's token,
//   constrained values after closing lines, tokens without bytes).
// Both run on a synthetic vocabulary (every byte, and edge tokens across the framing); with
// INFERNIX_TEST_TOKENIZER_DIR (tokenizer.json, tokenizer_config.json, generation_config.json), on that tokenizer's
// vocabulary as well.

#include "models/qwen3_5/frontend/call_framing.h"
#include "models/qwen3_5/frontend/call_framing_table.h"
#include "models/qwen3_5/frontend/reasoning_framing.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "models/qwen3_5/frontend/tool_call_rules.h"
#include "models/qwen3_5/frontend/tool_contract.h"
#include "models/qwen3_5/frontend/tool_grammar.h"
#include "text/grammar.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {
namespace frontend = infernix::models::qwen3_5::frontend;
namespace fs       = std::filesystem;
using frontend::CallFraming;
using frontend::CallFramingTable;
using Json    = nlohmann::ordered_json;
using Reading = CallFramingTable::Reading;

void require(bool value, const std::string& message) {
    if (!value) { throw std::runtime_error(message); }
}

std::string escaped(std::string_view bytes) {
    std::string out;
    for (const char byte : bytes) {
        const auto code = static_cast<unsigned char>(byte);
        if (byte == '\n') {
            out += "\\n";
        } else if (code >= 0x20 && code < 0x7f && byte != '\\') {
            out.push_back(byte);
        } else {
            char hex[8];
            std::snprintf(hex, sizeof hex, "\\x%02x", code);
            out += hex;
        }
    }
    return out;
}

// A vocabulary as the grammar compiler holds it (no bytes for special tokens), and the protocol's tokens.
struct Vocabulary {
    std::string name;
    std::vector<std::string> tokens;
    std::vector<std::int32_t> eos;
    std::int32_t tool_call = -1;
    std::int32_t think_end = -1;
    std::array<std::int32_t, 256> bytes{}; // each byte's token
    int longest = 0;                       // the longest token's bytes, the `<tool_call>` token aside

    [[nodiscard]] std::int32_t id(std::string_view text) const {
        const auto found = std::find(tokens.begin(), tokens.end(), text);
        require(found != tokens.end(), "no token " + escaped(text));
        return static_cast<std::int32_t>(found - tokens.begin());
    }
    void measure() {
        for (std::size_t id = 0; id < tokens.size(); ++id) {
            if (static_cast<std::int32_t>(id) != tool_call) {
                longest = std::max(longest, static_cast<int>(tokens[id].size()));
            }
        }
    }
};

Vocabulary synthetic() {
    Vocabulary vocabulary{.name = "synthetic"};
    auto& tokens = vocabulary.tokens;
    for (int byte = 0; byte < 256; ++byte) {
        vocabulary.bytes[static_cast<std::size_t>(byte)] = byte;
        tokens.emplace_back(1, static_cast<char>(byte));
    }
    vocabulary.eos       = {static_cast<std::int32_t>(tokens.size())};
    tokens.emplace_back(); // the turn's end
    vocabulary.tool_call = static_cast<std::int32_t>(tokens.size());
    tokens.emplace_back(frontend::kToolCallOpen);
    vocabulary.think_end = static_cast<std::int32_t>(tokens.size());
    tokens.emplace_back("</think>");
    tokens.emplace_back(); // another special token
    // Tokens across the framing's boundaries: terminators, closing lines, names with their `>`, JSON closers and line
    // breaks, an escaped quote, the opener spelled in ordinary tokens, and a run of closers longer than any other.
    for (const char* edge : {"\n<", ">\n", "\n</parameter>", "</parameter>\n", "\n</parameter>\n",
                             "\n</parameter>\n<parameter=", "\n</parameter>\n</function>\n</tool_call>",
                             "\n</parameter>\n</function>\n</tool_call>\n", "</function>\n</tool_call>",
                             "\n<function=", "<function=", "<parameter=", "parameter>", "call>\n", "call>", "note>\n",
                             "x>\n", "y>\n", "a>", "b>\nB", "ab>", ">x", "x\n", "\nfoo", "\r\n", "\"}", "\\\"", "\"\\",
                             "}\n", "]}\n", "}]", "}}}}}}}}}}}}", "{{{{", "{\"a\":", "\n\n", "``", "```", "<tool",
                             "_call>", "_call>\n<function=", "\n<tool", "</think>\n\n"}) {
        tokens.emplace_back(edge);
    }
    vocabulary.measure();
    return vocabulary;
}

std::string read_file(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    require(static_cast<bool>(file), "cannot read " + path.string());
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

std::optional<Vocabulary> real() {
    const char* directory = std::getenv("INFERNIX_TEST_TOKENIZER_DIR");
    if (directory == nullptr || *directory == '\0') { return std::nullopt; }
    const fs::path root(directory);
    const std::string tokenizer_json    = read_file(root / "tokenizer.json");
    const std::string tokenizer_config  = read_file(root / "tokenizer_config.json");
    const std::string generation_config = read_file(root / "generation_config.json");
    // As the frontend loads it (resources.cpp): the pipeline the tokenizer.json selects (Qwen3.5's or Qwen4's).
    const infernix::text::Tokenizer tokenizer(
        infernix::text::TokenizerResources{.tokenizer_json         = tokenizer_json,
                                           .tokenizer_config_json  = tokenizer_config,
                                           .generation_config_json = generation_config,
                                           .pipeline = infernix::text::qwen_tokenizer_pipeline(tokenizer_json)});
    Vocabulary vocabulary{.name = "tokenizer " + root.string()};
    vocabulary.tokens.resize(tokenizer.vocab_size());
    for (std::size_t id = 0; id < vocabulary.tokens.size(); ++id) {
        if (!tokenizer.is_valid_token(static_cast<int>(id))) { continue; }
        const auto decoded = tokenizer.decoded_token(static_cast<int>(id));
        if (!decoded.special) { vocabulary.tokens[id] = decoded.bytes; }
    }
    for (const int id : tokenizer.default_stop_token_ids()) { vocabulary.eos.push_back(id); }
    const auto* tool_call = tokenizer.find_added_token(frontend::kToolCallOpen);
    const auto* think_end = tokenizer.find_added_token("</think>");
    require(tool_call != nullptr && think_end != nullptr, "the tokenizer has no <tool_call> or </think> token");
    vocabulary.tool_call = tool_call->id;
    vocabulary.think_end = think_end->id;
    for (int byte = 0; byte < 256; ++byte) {
        const int id = tokenizer.byte_token_id(static_cast<std::uint8_t>(byte));
        require(id >= 0, "the tokenizer has no token for byte " + std::to_string(byte));
        vocabulary.bytes[static_cast<std::size_t>(byte)] = id;
    }
    vocabulary.measure();
    return vocabulary;
}

// --- The table ----------------------------------------------------------------------------------------------------

// The reader's answers that do not depend on the request's names, as one table key carries them.
struct Flags {
    bool parallel = false;
    bool declared = false;
    bool json     = false;
    bool plain    = false;
    bool open     = false;
    bool joined   = false; // the exploration's framing joins calls directly (in the framing's key, not the flags')

    [[nodiscard]] CallFramingTable::Key key(const CallFraming::Key& framing) const {
        return {framing, parallel, declared, json, plain, open};
    }
};

std::string describe(const CallFraming::Key& key, Flags flags) {
    std::ostringstream out;
    out << "phase " << static_cast<int>(key.phase) << " matched " << key.matched << " held " << key.held << " called "
        << key.called << " closing " << key.closing << " deferred " << key.deferred << " json " << key.json
        << " quoted " << key.quoted << " escaped " << key.escaped << " depth " << key.depth << " utf8 "
        << static_cast<int>(key.utf8) << " spelled " << static_cast<int>(key.spelled) << " opener "
        << static_cast<int>(key.opener) << " quote " << key.quote << " quoted parameter " << key.quoted_parameter
        << " parameter tag " << static_cast<int>(key.parameter_tag) << " parameter close "
        << static_cast<int>(key.parameter_close) << " tool close " << static_cast<int>(key.tool_close) << " joined "
        << key.joined << " (parallel "
        << flags.parallel << ", declared " << flags.declared << ", json " << flags.json << ", plain " << flags.plain
        << ", open " << flags.open << ")";
    return out.str();
}

// CallFraming's sink while exploring the states: every name is taken, `take` answers a deferred parameter line, and
// the companion's rules that do not depend on names hold (UTF-8 text, the model's token for the next call).
struct Explorer {
    Flags flags;
    bool take = false;

    [[nodiscard]] bool next_call() const noexcept { return flags.parallel; }
    [[nodiscard]] static bool name(bool, const std::string&) noexcept { return true; }
    bool function(std::string&) noexcept { return true; }
    [[nodiscard]] bool defers() const noexcept { return flags.declared; }
    [[nodiscard]] bool takes(const std::string&) const noexcept { return take; }
    [[nodiscard]] static bool line_text(const std::string&) noexcept { return true; }
    [[nodiscard]] static bool may_open() noexcept { return true; }
    [[nodiscard]] static bool may_close() noexcept { return true; }
    bool parameter(std::string&) noexcept { return true; }
    [[nodiscard]] bool json_value() const noexcept { return flags.json; }
    [[nodiscard]] bool continues() const noexcept { return flags.plain; }
    [[nodiscard]] bool quotes() const noexcept { return flags.plain; }
    [[nodiscard]] static bool utf8() noexcept { return true; }
    [[nodiscard]] static bool opener_bytes() noexcept { return false; }
    [[nodiscard]] static bool spelled_opener() noexcept { return false; }
    void value_text(std::string_view) const noexcept {}
    void json_text(char) const noexcept {}
    void json_depth(int) const noexcept {}
    [[nodiscard]] bool json_end() const noexcept { return true; }
    void value_end(bool) const noexcept {}
    void call_end() const noexcept {}
};

// CallFraming's sink for one token's reading under one assignment of the reader's answers that depend on the request:
// the decisions on names and parameters, and once one of them chose the call's tool or a parameter, the answers the
// flags gave for the state before it (open names, a deferred line, a JSON or free-text value). They come from
// `script` in order, every one past its end answered yes and appended; the rest answer as the companion does.
struct Brancher {
    Flags flags;
    std::vector<bool>& script;
    std::size_t next = 0;
    bool decided     = false; // an answer came from the script
    bool chose       = false; // a yes chose the call's tool or a parameter

    bool answer() {
        decided = true;
        if (next == script.size()) { script.push_back(true); }
        return script[next++];
    }
    bool choice() {
        const bool yes = answer();
        chose          = chose || yes;
        return yes;
    }
    [[nodiscard]] bool next_call() const noexcept { return flags.parallel; }
    bool name(bool function, const std::string&) { return function || !flags.open || chose ? answer() : true; }
    bool function(std::string&) { return choice(); }
    bool defers() { return chose ? answer() : flags.declared; }
    bool takes(const std::string&) { return choice(); }
    [[nodiscard]] static bool line_text(const std::string& name) noexcept { return !name.empty(); }
    bool may_open() { return answer(); }
    bool may_close() { return answer(); }
    bool parameter(std::string&) { return choice(); }
    bool json_value() { return chose ? answer() : flags.json; }
    bool continues() { return chose ? answer() : flags.plain; }
    bool quotes() { return chose ? answer() : flags.plain; }
    [[nodiscard]] static bool utf8() noexcept { return true; }
    [[nodiscard]] static bool opener_bytes() noexcept { return false; }
    [[nodiscard]] static bool spelled_opener() noexcept { return false; }
    void value_text(std::string_view) const noexcept {}
    void json_text(char) const noexcept {}
    void json_depth(int) const noexcept {}
    [[nodiscard]] bool json_end() const noexcept { return true; }
    void value_end(bool) const noexcept {}
    void call_end() const noexcept {}
};

// How the companion may read `bytes` from `state`, over every assignment of the answers that depend on the request:
// Allowed when the reading asks none (every request reads it alike), Refused when every assignment refuses it, and
// Uncertain otherwise; `decided`: the reading asks one.
struct Simulated {
    Reading reading;
    bool decided;
};

Simulated simulate(const CallFraming& state, Flags flags, std::string_view bytes) {
    std::vector<bool> script;
    for (bool first = true;; first = false) {
        CallFraming framing = state;
        Brancher brancher{flags, script};
        for (const char byte : bytes) {
            framing.step(byte, false, brancher);
            if (framing.invalid()) { break; }
        }
        if (first && !brancher.decided) { return {framing.invalid() ? Reading::Refused : Reading::Allowed, false}; }
        if (!framing.invalid()) { return {Reading::Uncertain, true}; }
        // The next assignment: the last yes this reading asked turns no, the answers after it are asked again.
        script.resize(brancher.next);
        while (!script.empty() && !script.back()) { script.pop_back(); }
        if (script.empty()) { return {Reading::Refused, true}; }
        script.back() = false;
    }
}

// Every framing state the canonical bytes reach from a call's start, one per key, up to a JSON depth of `max_depth`.
// The `<tool_call>` token is explored at its first byte, `<`.
std::vector<CallFraming> explore(Flags flags, int max_depth) {
    std::vector<CallFraming> states{CallFraming(flags.joined)};
    std::unordered_set<CallFramingTable::Key, CallFramingTable::KeyHash> seen{flags.key(states.front().key())};
    for (std::size_t at = 0; at < states.size(); ++at) {
        for (int byte = 0; byte < 256; ++byte) {
            for (const bool token : {false, true}) {
                if (token && byte != '<') { continue; }
                for (const bool take : {false, true}) {
                    CallFraming next = states[at];
                    Explorer explorer{flags, take};
                    next.step(static_cast<char>(byte), token, explorer);
                    if (next.invalid() || next.key().depth > max_depth) { continue; }
                    if (seen.insert(flags.key(next.key())).second) {
                        states.push_back(std::move(next));
                    }
                }
            }
        }
    }
    return states;
}

struct TableCheck {
    std::size_t states  = 0;
    std::size_t decided = 0; // tokens asking a request's answer that the table refuses
};

// The table's reading of every token at every explored state against CallFraming's from the state itself over every
// assignment of the request's answers: the table allows exactly the tokens every request reads alike, refuses only
// tokens every assignment refuses, and leaves to the companion only tokens whose reading asks an answer. With
// `every_depth` false, JSON depths from 4 to 3 below the longest token's are explored but not checked (a token cannot
// tell them apart from their neighbours; the depths that bound the table's clamp are all checked).
TableCheck check_table(const Vocabulary& vocabulary, const CallFramingTable& table, Flags flags, bool every_depth) {
    TableCheck checked;
    for (const CallFraming& state : explore(flags, vocabulary.longest + 3)) {
        const CallFraming::Key framing = state.key();
        if (!every_depth && framing.depth > 3 && framing.depth < vocabulary.longest - 2) { continue; }
        // A function name, or a parameter name from a finite set, is the companion's name index's (the walks check it).
        const CallFramingTable::Key key = table.normalized(flags.key(framing));
        if (!CallFramingTable::tabled(key)) { continue; }
        const CallFramingTable::Entry& entry = table.entry(key);
        for (std::size_t id = 0; id < vocabulary.tokens.size(); ++id) {
            const auto token = static_cast<std::int32_t>(id);
            if (token == vocabulary.tool_call) { continue; }
            const std::string& bytes = vocabulary.tokens[id];
            const bool uncertain     = std::binary_search(entry.uncertain.begin(), entry.uncertain.end(), token);
            const bool listed        = std::binary_search(entry.tokens.begin(), entry.tokens.end(), token);
            if (bytes.empty()) {
                // A token with no bytes reads as nothing; the companion keeps it (the companion check below).
                require(!uncertain && !listed, vocabulary.name + ": a token with no bytes is listed at " +
                                                   describe(framing, flags));
                continue;
            }
            const Reading listed_reading = uncertain                       ? Reading::Uncertain
                                           : entry.allowed_list == listed ? Reading::Allowed
                                                                           : Reading::Refused;
            const Simulated expected = simulate(state, flags, bytes);
            const bool sound         = listed_reading == Reading::Uncertain ? expected.decided
                                       : listed_reading == Reading::Allowed ? expected.reading == Reading::Allowed
                                                                            : expected.reading == Reading::Refused;
            if (!sound) {
                throw std::runtime_error(vocabulary.name + ": token " + std::to_string(id) + " '" + escaped(bytes) +
                                         "' reads " + std::to_string(static_cast<int>(expected.reading)) +
                                         (expected.decided ? " (asking)" : "") + " but the table says " +
                                         std::to_string(static_cast<int>(listed_reading)) + " at " +
                                         describe(framing, flags));
            }
            if (listed_reading == Reading::Refused && expected.decided) { ++checked.decided; }
        }
        ++checked.states;
    }
    return checked;
}

void check_tables(const Vocabulary& vocabulary, const infernix::text::GrammarCompiler& compiler, bool every_depth) {
    const CallFramingTable table(compiler, vocabulary.tool_call);
    std::vector<std::int32_t> empty;
    for (std::size_t id = 0; id < vocabulary.tokens.size(); ++id) {
        if (vocabulary.tokens[id].empty() && static_cast<std::int32_t>(id) != vocabulary.tool_call) {
            empty.push_back(static_cast<std::int32_t>(id));
        }
    }
    require(table.empty_tokens() == empty, vocabulary.name + ": the table's tokens with no bytes differ");
    std::vector<std::future<TableCheck>> runs;
    for (int bits = 0; bits < 64; ++bits) {
        const Flags flags{(bits & 1) != 0, (bits & 2) != 0, (bits & 4) != 0, (bits & 8) != 0, (bits & 16) != 0,
                          (bits & 32) != 0};
        runs.push_back(std::async(std::launch::async,
                                  [&, flags] { return check_table(vocabulary, table, flags, every_depth); }));
    }
    std::size_t states  = 0;
    std::size_t decided = 0;
    for (auto& run : runs) {
        const TableCheck checked = run.get();
        states += checked.states;
        decided += checked.decided;
    }
    require(states > 64 * 40, vocabulary.name + ": too few framing states explored");
    // A token refused after a decision whatever its answer (`</div>` where a call's `</function>` may come) is the
    // table's, not left to the companion.
    require(decided > 0, vocabulary.name + ": the table refuses no token after a decision");
    std::cout << vocabulary.name << ": table checked at " << states << " states over " << vocabulary.tokens.size()
              << " tokens (" << decided << " refused after a decision)\n";
}

// --- The companion ------------------------------------------------------------------------------------------------

// `joined`: the chat template joins calls directly (Qwen4's), as ToolCallOutputContract::joined_calls.
// `open`: the client keeps tools the request does not declare (PromptOptions::open_tool_names).
std::shared_ptr<const frontend::ToolCallOutputContract> contract(bool declared_names, infernix::ToolChoice choice,
                                                                 bool joined = false, bool open = false) {
    const std::vector<std::string> definitions{
        Json{{"type", "function"},
             {"function",
              {{"name", "call"},
               {"strict", true},
               {"parameters",
                {{"type", "object"},
                 {"properties", {{"x", {{"type", "string"}}}, {"y", {{"type", "integer"}}}, {"z", {{"type", "object"}}}}},
                 {"required", {"x", "y", "z"}},
                 {"additionalProperties", false}}}}}}
            .dump(),
        Json{{"type", "function"},
             {"function",
              {{"name", "note"},
               {"parameters",
                {{"type", "object"}, {"properties", {{"a", {{"type", "string"}}}, {"b", {{"type", "string"}}}}}}}}}}
            .dump()};
    return frontend::select_tool_call_contract(
        frontend::build_tool_call_output_contract(definitions, {}, open, declared_names, {}, joined), choice);
}

// MN-01: serve passes an OpenAI Chat tool through as the client sent it, so `strict` may be null or not a boolean; only
// a boolean true makes a tool strict (a null used to throw where the value was read as a boolean).
void client_strict_values() {
    const auto tool = [](std::string_view name, Json strict) {
        Json function{{"name", std::string(name)}, {"parameters", {{"type", "object"}}}};
        if (!strict.is_discarded()) { function["strict"] = std::move(strict); }
        return Json{{"type", "function"}, {"function", std::move(function)}}.dump();
    };
    const std::vector<std::string> definitions{tool("absent", Json(Json::value_t::discarded)), tool("null", nullptr),
                                               tool("text", "yes"), tool("off", false), tool("on", true)};
    const auto built = frontend::build_tool_call_output_contract(definitions, {}, false, false, {}, false);
    require(built->tools.size() == 5 && !built->tools[0].strict && !built->tools[1].strict && !built->tools[2].strict &&
                !built->tools[3].strict && built->tools[4].strict,
            "a client's strict value other than a boolean true made a tool strict, or failed to parse");
}

infernix::ToolChoice required_single() {
    infernix::ToolChoice choice;
    choice.mode     = infernix::ToolChoiceMode::Required;
    choice.parallel = false;
    return choice;
}

struct Walk {
    std::string what;
    std::shared_ptr<const frontend::ToolCallOutputContract> contract;
    bool json_answer = false;
    bool reasoning   = false;
    std::string text; // each `<tool_call>` and `</think>` spelling is the model's token, every other byte its own
    // The template's separator after the reasoning's close (ReasoningFormat::separator): Qwen3.5's, or Qwen4's none.
    std::string separator = "\n\n";
};

std::vector<std::int32_t> tokenize(const Vocabulary& vocabulary, std::string_view text) {
    std::vector<std::int32_t> tokens;
    for (std::size_t at = 0; at < text.size();) {
        if (text.substr(at).starts_with(frontend::kToolCallOpen)) {
            tokens.push_back(vocabulary.tool_call);
            at += frontend::kToolCallOpen.size();
        } else if (text.substr(at).starts_with("</think>")) {
            tokens.push_back(vocabulary.think_end);
            at += std::string_view("</think>").size();
        } else {
            tokens.push_back(vocabulary.bytes[static_cast<unsigned char>(text[at++])]);
        }
    }
    return tokens;
}

bool test(const std::vector<std::uint32_t>& mask, std::int32_t token) {
    return ((mask[static_cast<std::size_t>(token) / 32] >> (static_cast<std::uint32_t>(token) % 32)) & 1U) != 0;
}

std::unique_ptr<infernix::text::GrammarStateConstraint> rules(const Vocabulary& vocabulary,
                                                              infernix::text::GrammarCompiler& compiler,
                                                              const Walk& walk) {
    infernix::text::ReasoningFraming reasoning;
    if (walk.reasoning) {
        reasoning.close_token = vocabulary.think_end;
        reasoning.separator   = walk.separator;
    }
    const std::optional<infernix::OutputConstraint> answer =
        walk.json_answer ? std::optional(infernix::OutputConstraint::json_object()) : std::nullopt;
    auto companion = frontend::make_tool_call_rules(compiler, *walk.contract, vocabulary.tool_call, reasoning,
                                                    frontend::compile_tool_values(compiler, *walk.contract),
                                                    frontend::compile_tool_answer(compiler, *walk.contract, answer));
    require(companion->native(), "the tool route's companion reads the whole output");
    companion->prepare();
    return companion;
}

// The companion's mask.
std::vector<std::uint32_t> filtered(const Vocabulary& vocabulary, infernix::text::GrammarStateConstraint& companion) {
    std::vector<std::uint32_t> mask((vocabulary.tokens.size() + 31) / 32, 0U);
    (void)companion.fill(mask);
    return mask;
}

void advance(infernix::text::GrammarStateConstraint& companion, std::int32_t token, const std::string& what) {
    require(companion.accept(token), what + ": the walk's token " + std::to_string(token) + " is refused");
    companion.confirm();
}

// At every token of the walk and at its end, the mask is the set of tokens the companion accepts. Returns the number
// of refusals seen.
std::size_t check_walk(const Vocabulary& vocabulary, infernix::text::GrammarCompiler& compiler,
                       const Walk& walk) {
    const auto companion          = rules(vocabulary, compiler, walk);
    const std::vector<std::int32_t> tokens = tokenize(vocabulary, walk.text);
    std::size_t refusals          = 0;
    for (std::size_t position = 0; position <= tokens.size(); ++position) {
        const std::vector<std::uint32_t> mask = filtered(vocabulary, *companion);
        for (std::size_t id = 0; id < vocabulary.tokens.size(); ++id) {
            const auto token    = static_cast<std::int32_t>(id);
            const bool accepted = companion->accept(token);
            if (accepted) { companion->discard(); }
            refusals += accepted ? 0 : 1;
            if (accepted != test(mask, token)) {
                throw std::runtime_error(vocabulary.name + ": " + walk.what + ": at token " + std::to_string(position) +
                                         ", token " + std::to_string(id) + " '" + escaped(vocabulary.tokens[id]) +
                                         "' is " + (accepted ? "accepted but masked" : "refused but allowed"));
            }
        }
        if (position < tokens.size()) { advance(*companion, tokens[position], vocabulary.name + ": " + walk.what); }
    }
    return refusals;
}

std::string strict_call(std::string_view x, std::string_view y, std::string_view z) {
    return "<tool_call>\n<function=call>\n<parameter=x>\n" + std::string(x) + "\n</parameter>\n<parameter=y>\n" +
           std::string(y) + "\n</parameter>\n<parameter=z>\n" + std::string(z) + "\n</parameter>\n</function>\n</tool_call>";
}

std::vector<Walk> walks() {
    const infernix::ToolChoice automatic;
    const auto open     = contract(false, automatic);
    const auto declared = contract(true, automatic);
    const auto single   = contract(false, required_single());
    const auto joined   = contract(false, automatic, true);
    const auto unlisted = contract(false, automatic, false, true), unlisted_declared = contract(true, automatic, false, true);
    const std::string note_call = "<tool_call>\n<function=note>\n<parameter=a>\nv\n</parameter>\n</function>\n</tool_call>";
    const std::string json_z = R"({"a": [1, {"b": "}\"\n"}], "c": {}})";
    return {
        {"auto: quoted call token, strict JSON values, a second call", open, false, false,
         "Calls `<tool_call>` like this.\n" + strict_call("hi </parameter> there\n</function>", "42", json_z) +
             "\n<tool_call>\n<function=note>\n<parameter=a>\nv\n</parameter>\n<parameter=ab>\nw\n</parameter>\n"
             "</function>\n</tool_call>"},
        {"declared names: undeclared and given lines and quoted closing lines as value text", declared, false, false,
         "<tool_call>\n<function=note>\n<parameter=a>\nx\n</parameter>\n<parameter=zz>\ny\n</parameter>\n"
         "<parameter=a>\nz\n</parameter>\n</function>\n</tool_call> tail\n</parameter>\n<parameter=b>\nB\n"
         "</parameter>\n</function>\n</tool_call>"},
        {"required single call", single, false, false, strict_call("v", "-1", "{}")},
        {"reasoning, then a call where a JSON answer may come", open, true, true,
         "plan, no call here</think>\n\n<tool_call>\n<function=note>\n<parameter=k>\nv\n</parameter>\n</function>\n"
         "</tool_call>"},
        {"reasoning, then the JSON answer", open, true, true, "plan</think>\n\n{\"k\": 1}"},
        {"calls quoted in a value: two back to back, then a snippet and the call's next parameter", open, false, false,
         "<tool_call>\n<function=note>\n<parameter=a>\nDoc:\n<tool_call>\n<function=call>\n<parameter=x>\nhi\n"
         "</parameter>\n<parameter=y>\n2\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=ping>\n"
         "</function>\n</tool_call>\nend\n<tool_call>\n<function=call>\n<parameter=x>\nsnip\n</parameter>\n"
         "<parameter=b>\nB\n</parameter>\n</function>\n</tool_call>"},
        {"open tool names: an undeclared call, then a strict and a declared one", unlisted, false, false,
         "Looking.\n<tool_call>\n<function=mcp__docs__search-2>\n<parameter=q>\nhi </parameter> there\n</parameter>\n"
         "<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>\n" + strict_call("v", "1", "{}") + "\n" + note_call},
        {"open tool names with declared parameter names", unlisted_declared, false, true,
         "plan</think>\n\n<tool_call>\n<function=notes>\n<parameter=zz>\nv\n</parameter>\n</function>\n</tool_call>\n" + note_call},
        // Qwen4's template: the reasoning closes with no separator, and calls are joined directly (the framing also
        // reads the next call after a `\n`).
        {"Qwen4: reasoning with no separator, then calls joined directly and after a line break", joined, false, true,
         "plan</think>" + note_call + strict_call("w", "3", "{}") + "\n" + note_call, ""},
        {"Qwen4: reasoning with no separator, then the JSON answer", joined, true, true, "plan</think>{\"k\": 1}", ""},
        {"Qwen4: free text, then a call", joined, false, true, "plan</think>I will look.\n" + note_call, ""},
        {"Qwen4: calls quoted in a value, joined directly", joined, false, false,
         "<tool_call>\n<function=note>\n<parameter=a>\nDoc:\n<tool_call>\n<function=call>\n<parameter=x>\nhi\n"
         "</parameter>\n</function>\n</tool_call><tool_call>\n<function=ping>\n<parameter=q>\nr\n</parameter>\n"
         "</function>\n</tool_call>\nend\n</parameter>\n</function>\n</tool_call>" + note_call},
    };
}

void check_walks(const Vocabulary& vocabulary, infernix::text::GrammarCompiler& compiler) {
    std::vector<std::future<std::size_t>> runs;
    const std::vector<Walk> all = walks();
    for (const Walk& walk : all) {
        runs.push_back(std::async(std::launch::async, [&] { return check_walk(vocabulary, compiler, walk); }));
    }
    for (std::size_t at = 0; at < runs.size(); ++at) {
        const std::size_t refusals = runs[at].get();
        // Every walk but the JSON answer reads a call, where the framing refuses most tokens.
        const bool calls = all[at].text.find(frontend::kToolCallOpen) != std::string::npos;
        require(!calls || refusals > 0, vocabulary.name + ": " + all[at].what + " refused nothing");
    }
    std::cout << vocabulary.name << ": companion masks checked on " << all.size() << " walks\n";
}

// The constrained decoder's calls for a whole output, or nothing when it cannot read them (it throws at finish when
// the committed calls are not its reading).
std::optional<std::vector<infernix::GeneratedToolCall>>
decoded(const std::shared_ptr<const frontend::ToolCallOutputContract>& contract, std::string_view text) {
    std::vector<std::size_t> starts;
    for (auto at = text.find(frontend::kToolCallOpen); at != std::string_view::npos;
         at = text.find(frontend::kToolCallOpen, at + 1)) {
        starts.push_back(at);
    }
    frontend::ToolCallOutputDecoder decoder(contract, 64);
    try {
        (void)decoder.feed({text, starts});
        return decoder.finish().tool_calls;
    } catch (const std::logic_error&) {
        return std::nullopt;
    }
}

// The companion's mask after the walk's `prefix`.
std::vector<std::uint32_t> mask_after(const Vocabulary& vocabulary, infernix::text::GrammarCompiler& compiler,
                                      const Walk& walk, std::string_view prefix) {
    const auto companion = rules(vocabulary, compiler, walk);
    for (const std::int32_t next : tokenize(vocabulary, prefix)) {
        advance(*companion, next, walk.what + " '" + escaped(prefix) + "'");
    }
    return filtered(vocabulary, *companion);
}

// Whether the companion's mask allows `token` after the walk's `prefix`.
bool allowed(const Vocabulary& vocabulary, infernix::text::GrammarCompiler& compiler, const Walk& walk,
             std::string_view prefix, std::int32_t token) {
    return test(mask_after(vocabulary, compiler, walk, prefix), token);
}

// A strict tool whose string has a length bound: the grammar reads it as a constrained string, not free text.
std::shared_ptr<const frontend::ToolCallOutputContract> bounded_contract(const infernix::ToolChoice& choice = {}) {
    const std::vector<std::string> definitions{
        Json{{"type", "function"},
             {"function",
              {{"name", "short"},
               {"strict", true},
               {"parameters",
                {{"type", "object"},
                 {"properties", {{"s", {{"type", "string"}, {"maxLength", 8}}}}},
                 {"required", {"s"}},
                 {"additionalProperties", false}}}}}}
            .dump()};
    return frontend::select_tool_call_contract(frontend::build_tool_call_output_contract(definitions), choice);
}

// The grammar's rules the companion keeps on what the decoder reads anyway (tool_call_rules.cpp).
void check_grammar_rules(const Vocabulary& vocabulary, infernix::text::GrammarCompiler& compiler) {
    const infernix::ToolChoice automatic;
    const Walk open{"open", contract(false, automatic)};
    const Walk declared{"declared", contract(true, automatic)};
    const Walk bounded{"bounded", bounded_contract()};
    const auto byte          = [&](unsigned char value) { return vocabulary.bytes[value]; };
    const auto allows        = [&](const Walk& walk, std::string_view prefix, std::int32_t token) {
        return allowed(vocabulary, compiler, walk, prefix, token);
    };
    const std::string call    = "<tool_call>\n<function=call>\n";
    const std::string note    = "<tool_call>\n<function=note>\n<parameter=a>\nv\n</parameter>\n";
    const std::string after_x = call + "<parameter=x>\nv\n</parameter>\n";

    // Names: a function name is a prefix of a tool's; a strict call skips no required parameter and names none after
    // its last; a declared call's first line names a declared parameter; a quoted parameter line names someone.
    require(allows(open, "<tool_call>\n<function=ca", byte('l')), "a tool name's prefix was refused");
    require(!allows(open, "<tool_call>\n<function=ca", byte('x')), "a name no tool's begins with was allowed");
    require(!allows(open, call + "<parameter=", byte('y')), "a strict call skipped a required parameter");
    require(allows(open, call + "<parameter=", byte('x')), "a strict call's first parameter was refused");
    const std::string every = after_x + "<parameter=y>\n1\n</parameter>\n<parameter=z>\n{}\n</parameter>\n<";
    require(!allows(open, every, byte('p')), "a strict call named a parameter after its last");
    require(allows(open, every, byte('/')), "a strict call that gave every parameter could not close");
    require(!allows(declared, "<tool_call>\n<function=note>\n<parameter=", byte('z')),
            "a declared call's first parameter was undeclared");
    require(allows(declared, "<tool_call>\n<function=note>\n<parameter=", byte('b')),
            "a declared call's parameter was refused");
    require(!allows(declared, note + "<parameter=", byte('>')), "an empty quoted parameter line was read as text");

    // Required parameters: no close before them (after a JSON value; after a free-text value `</` may begin closing
    // lines that go on as its text, and those then only go on).
    const std::string after_y = after_x + "<parameter=y>\n1\n</parameter>\n";
    require(!allows(open, after_y + "<", byte('/')), "a strict call closed before its required parameters");
    require(allows(open, after_x + "<", byte('/')), "closing lines a free-text value may quote were refused");
    const std::string early = call + "<parameter=x>\nv\n</parameter>\n</function>\n</tool_call>";
    require(allows(open, early, byte('f')), "closing lines before the required parameters did not go on as text");
    for (const std::int32_t eos : vocabulary.eos) {
        require(!allows(open, early, eos), "the turn ended before a strict call's required parameters");
    }
    require(!allows(open, early + "\n", vocabulary.tool_call),
            "the next call's token closed a call before its required parameters");

    // A constrained value does not go on after the whole call's closing lines: the call closes there.
    const std::string short_call = "<tool_call>\n<function=short>\n<parameter=s>\nab\n</parameter>\n</function>\n</tool_call>";
    require(!allows(bounded, short_call, byte('f')), "a constrained value went on after its closing lines");
    require(allows(bounded, short_call, byte('\n')), "the line break after a constrained value's call was refused");
    require(!allows(bounded, short_call + "\n", byte('f')), "text after a constrained value's call and line break");
    for (const std::int32_t eos : vocabulary.eos) {
        require(allows(bounded, short_call, eos), "the turn's end after a constrained value's call was refused");
    }
    // Without parallel calls nothing follows that line break: it is refused, and the turn may end.
    const Walk bounded_single{"bounded single", bounded_contract(required_single())};
    require(!allows(bounded_single, short_call, byte('\n')), "a line break after the only call was allowed");
    for (const std::int32_t eos : vocabulary.eos) {
        require(allows(bounded_single, short_call, eos), "the turn's end after the only call was refused");
    }

    // UTF-8: raw values and names are text, and a character may stay partial at a token's end.
    const std::string value = call + "<parameter=x>\n";
    require(!allows(open, value, byte(0x80)), "a continuation byte began a raw value's character");
    require(allows(open, value, byte(0xC3)), "a raw value's character lead was refused");
    require(allows(open, value + "\xC3", byte(0xA9)), "a raw value's character continuation was refused");
    require(!allows(open, value + "\xC3", byte('\n')), "a raw value ended inside a character");
    require(!allows(open, value + "\xED", byte(0xA0)), "a surrogate was allowed in a raw value");
    require(!allows(open, note + "<parameter=", byte(0xFF)), "a byte that is no UTF-8 was allowed in a name");

    // The next call opens only with the model's token, which the text after quoted closing lines may not spell.
    const std::string whole = note + "</function>\n</tool_call>";
    require(!allows(open, strict_call("v", "1", "{}") + "\n", byte('<')),
            "the next call's opener was allowed in ordinary bytes");
    require(!allows(open, whole + "\n<tool_call", byte('>')),
            "the next call's opening line was spelled after quoted closing lines");
    require(allows(open, whole + "\n<tool_call", byte('s')), "text after quoted closing lines was refused");
    require(allows(open, whole + " <tool_call", byte('>')), "the opener's spelling inside a value's text was refused");

    // An empty value is written `\n\n</parameter>`: after `<parameter=b>\n` the closing lines are the value's text to the
    // decoder, which cannot finish a call the turn ends in (the grammar alone took them as an empty value and allowed
    // the end, and the decoder then threw).
    const std::string misread = note + "<parameter=b>\n</parameter>\n</function>\n</tool_call>";
    require(!decoded(declared.contract, misread), "the decoder finished a call whose value had no line of its own");
    for (const std::int32_t eos : vocabulary.eos) {
        require(!allows(declared, misread, eos), "the turn ended inside a value the decoder reads on");
    }

    // Inside a call no token without bytes is written (the turn's end among them, where the call cannot end).
    const std::vector<std::uint32_t> inside = mask_after(vocabulary, compiler, open, value + "v");
    for (std::size_t id = 0; id < vocabulary.tokens.size(); ++id) {
        const auto token = static_cast<std::int32_t>(id);
        if (vocabulary.tokens[id].empty() && token != vocabulary.tool_call) {
            require(!test(inside, token), "a token without bytes was allowed inside a call: " + std::to_string(id));
        }
    }
}

// The output's framing outside the calls, which the companion alone reads (no grammar matcher): the reasoning, its
// separator, free text, a required call's opening and a JSON answer beside the calls.
void check_framing(const Vocabulary& vocabulary, infernix::text::GrammarCompiler& compiler) {
    const infernix::ToolChoice automatic;
    const Walk text{"framing: free text", contract(false, automatic), false, true};
    const Walk answer{"framing: JSON answer", contract(false, automatic), true, true};
    const Walk plain_answer{"framing: JSON answer without reasoning", contract(false, automatic), true, false};
    const Walk single{"framing: required call", contract(false, required_single()), false, true};
    const auto byte    = [&](unsigned char value) { return vocabulary.bytes[value]; };
    const auto allows  = [&](const Walk& walk, std::string_view prefix, std::int32_t token) {
        return allowed(vocabulary, compiler, walk, prefix, token);
    };
    const auto any_eos = [&](const Walk& walk, std::string_view prefix) {
        return std::any_of(vocabulary.eos.begin(), vocabulary.eos.end(),
                           [&](std::int32_t eos) { return allows(walk, prefix, eos); });
    };
    // The tokens without bytes but the turn's end and the model's two tokens: never written outside a call either.
    std::vector<std::int32_t> silent;
    for (std::size_t id = 0; id < vocabulary.tokens.size(); ++id) {
        const auto token = static_cast<std::int32_t>(id);
        if (vocabulary.tokens[id].empty() &&
            std::find(vocabulary.eos.begin(), vocabulary.eos.end(), token) == vocabulary.eos.end()) {
            silent.push_back(token);
        }
    }

    // The reasoning: any token with bytes and the close token, never the `<tool_call>` token; the turn cannot end.
    require(allows(text, "plan", byte('x')) && allows(text, "plan", vocabulary.think_end),
            "the reasoning refused its text or its close");
    require(!allows(text, "plan", vocabulary.tool_call), "the reasoning allowed the <tool_call> token");
    require(!any_eos(text, "plan"), "the turn ended inside the reasoning");
    // Then exactly the separator: the turn ends only after it, in free text.
    require(allows(text, "plan</think>", byte('\n')) && !allows(text, "plan</think>", byte('x')),
            "the separator's first byte was not the only one allowed");
    require(!allows(text, "plan</think>", vocabulary.tool_call) && !any_eos(text, "plan</think>\n"),
            "a call or the turn's end came before the separator's end");
    require(allows(text, "plan</think>\n\n", vocabulary.tool_call) && any_eos(text, "plan</think>\n\n") &&
                allows(text, "plan</think>\n\n", byte('x')),
            "free text after the separator refused text, a call or the turn's end");
    for (const std::int32_t token : silent) {
        require(!allows(text, "plan", token) && !allows(text, "plan</think>\n\n", token),
                "a token without bytes was allowed outside a call: " + std::to_string(token));
    }
    // A token that spells the separator's rest and goes on: the answer's first bytes, as the answer reads them.
    const auto crossing = std::find(vocabulary.tokens.begin(), vocabulary.tokens.end(), std::string("\n<"));
    if (crossing != vocabulary.tokens.end()) {
        const auto token = static_cast<std::int32_t>(crossing - vocabulary.tokens.begin());
        require(allows(text, "plan</think>\n", token), "free text did not begin in the separator's last token");
        require(!allows(answer, "plan</think>\n", token), "a JSON answer began with a byte its grammar refuses");
        require(!allows(single, "plan</think>\n", token), "a required call began with bytes");
    }

    // A required call: its token only, right after the separator.
    require(allows(single, "plan</think>\n\n", vocabulary.tool_call) &&
                !allows(single, "plan</think>\n\n", byte('x')) && !any_eos(single, "plan</think>\n\n"),
            "a required call's opening allowed more than its token");

    // A JSON answer beside the calls: either may begin; in its strings the `<tool_call>` token is the answer's bytes.
    require(allows(answer, "plan</think>\n\n", vocabulary.tool_call) && allows(answer, "plan</think>\n\n", byte('{')) &&
                !allows(answer, "plan</think>\n\n", byte('x')) && !any_eos(answer, "plan</think>\n\n"),
            "the JSON answer's or the calls' first token was refused, or another allowed");
    require(allows(plain_answer, "{\"k\": \"", vocabulary.tool_call), "a JSON string refused the <tool_call> token");
    require(allows(plain_answer, "{\"k\": \"<tool_call>", byte('"')) &&
                !allows(plain_answer, "{\"k\": \"<tool_call>", byte('\n')),
            "the <tool_call> token in a JSON string was not read as its bytes");
    require(!allows(plain_answer, "{\"k\": 1", vocabulary.tool_call), "the <tool_call> token opened a call in JSON");
    require(!any_eos(plain_answer, "{\"k\": 1") && any_eos(plain_answer, "{\"k\": 1}"),
            "the turn did not end exactly after the whole answer");
}

// Qwen4's template beside Qwen3.5's: its reasoning closes with no separator (the answer begins right after the close
// token), and it joins calls directly, so a joined framing reads the next call's token right after a call as well as
// after its `\n`; Qwen3.5's framing keeps the `\n`. The decoder reads a joined output as the calls it holds.
void check_template_joins(const Vocabulary& vocabulary, infernix::text::GrammarCompiler& compiler) {
    const infernix::ToolChoice automatic;
    const std::string note_call = "<tool_call>\n<function=note>\n<parameter=a>\nv\n</parameter>\n</function>\n</tool_call>";
    const std::string strict    = strict_call("w", "3", "{}");
    const Walk qwen3_5{"joins: Qwen3.5", contract(false, automatic), false, false};
    const Walk qwen4{"joins: Qwen4", contract(false, automatic, true), false, false};
    const Walk qwen4_text{"joins: Qwen4 reasoning", contract(false, automatic, true), false, true, {}, ""};
    const Walk qwen4_single{"joins: Qwen4 required call", contract(false, required_single(), true), false, true, {}, ""};
    const auto allows = [&](const Walk& walk, std::string_view prefix, std::int32_t token) {
        return allowed(vocabulary, compiler, walk, prefix, token);
    };
    const auto any_eos = [&](const Walk& walk, std::string_view prefix) {
        return std::any_of(vocabulary.eos.begin(), vocabulary.eos.end(),
                           [&](std::int32_t eos) { return allows(walk, prefix, eos); });
    };
    const std::int32_t newline = vocabulary.bytes['\n'];
    const std::int32_t letter  = vocabulary.bytes['x'];

    // Qwen3.5: the next call only after the call's `\n`, after closing lines that may continue a value and after a
    // call that ended at once alike.
    require(!allows(qwen3_5, note_call, vocabulary.tool_call) && allows(qwen3_5, note_call + "\n", vocabulary.tool_call),
            "Qwen3.5's framing read the next call without its line break, or refused it after one");
    require(!allows(qwen3_5, strict, vocabulary.tool_call) && allows(qwen3_5, strict + "\n", vocabulary.tool_call),
            "Qwen3.5's framing read the next call right after a call that ended at once");
    // Qwen4: the next call right after the call, or after a `\n`; parallel calls off still read no second call.
    require(allows(qwen4, note_call, vocabulary.tool_call) && allows(qwen4, note_call + "\n", vocabulary.tool_call),
            "Qwen4's framing refused the next call right after the call's closing lines or after their line break");
    require(allows(qwen4, strict, vocabulary.tool_call) && allows(qwen4, strict + "\n", vocabulary.tool_call),
            "Qwen4's framing refused the next call right after a call that ended at once or after a line break");
    require(any_eos(qwen4, note_call) && any_eos(qwen4, strict), "Qwen4's framing refused the turn's end after a call");
    require(!allows(qwen4_single, "plan</think>" + strict, vocabulary.tool_call),
            "Qwen4's framing read a second call where parallel calls are off");
    // Qwen4's reasoning: the answer right after the close token, with nothing before it.
    require(allows(qwen4_text, "plan</think>", vocabulary.tool_call) && allows(qwen4_text, "plan</think>", letter) &&
                any_eos(qwen4_text, "plan</think>"),
            "Qwen4's answer did not begin right after the close token");
    require(allows(qwen4_single, "plan</think>", vocabulary.tool_call) &&
                !allows(qwen4_single, "plan</think>", newline),
            "Qwen4's required call did not open right after the close token, or a separator was allowed first");

    // The decoder: two calls joined directly are two calls, the first's value its own.
    for (const std::string& text : {note_call + note_call, note_call + "\n" + note_call, strict + note_call}) {
        const auto calls = decoded(qwen4.contract, text);
        require(calls && calls->size() == 2 && calls->back().name == "note" &&
                    Json::parse(calls->back().arguments_json) == Json{{"a", "v"}},
                "the decoder did not read two joined calls: " + escaped(text));
        require(Json::parse(calls->front().arguments_json).dump().find("tool_call") == std::string::npos,
                "the decoder read the joined call into the first call's arguments: " + escaped(text));
    }
    std::cout << vocabulary.name << ": template joins checked\n";
}

// A program's mask slots keep the fixed masks (the reasoning's, free text's) across rounds: GrammarSession::masks
// with `held` writes only the positions whose slot holds another mask, names what each slot then holds, and every
// position's mask (written, or the slot's) is the one a fill without slots gives.
void check_held_masks(const Vocabulary& vocabulary, infernix::text::GrammarCompiler& compiler) {
    infernix::text::ReasoningFraming reasoning;
    reasoning.close_token   = vocabulary.think_end;
    reasoning.separator     = "\n\n";
    const auto contract_ptr = contract(false, infernix::ToolChoice{});
    auto session = frontend::compile_tool_grammar(compiler, *contract_ptr, vocabulary.tool_call, reasoning, {});
    const std::size_t words = session->mask_words();
    std::vector<const std::uint32_t*> held(17, nullptr);
    std::vector<std::uint32_t> slots(17 * words); // the program's device slots
    const auto round = [&](const std::string& drafts_text) {
        const std::vector<std::int32_t> drafts = tokenize(vocabulary, drafts_text);
        const std::size_t positions            = drafts.size() + 1;
        std::vector<std::uint32_t> mask(positions * words), plain(positions * words);
        const auto before = std::vector<const std::uint32_t*>(held.begin(), held.begin() + static_cast<std::ptrdiff_t>(positions));
        const auto fill   = session->masks(drafts, mask, std::span(held.data(), positions));
        const std::uint64_t dead = session->masks(drafts, plain);
        require(fill.dead == dead, "masks with slots changed the dead ends");
        for (std::size_t p = 0; p < positions; ++p) {
            const bool written = ((fill.written >> p) & 1U) != 0;
            require(written || (before[p] != nullptr && held[p] == before[p]),
                    "a position was left unwritten where its slot held no fixed mask");
            if (written) {
                std::copy_n(mask.begin() + static_cast<std::ptrdiff_t>(p * words), words,
                            slots.begin() + static_cast<std::ptrdiff_t>(p * words));
            }
            require(std::equal(slots.begin() + static_cast<std::ptrdiff_t>(p * words),
                               slots.begin() + static_cast<std::ptrdiff_t>((p + 1) * words),
                               plain.begin() + static_cast<std::ptrdiff_t>(p * words)),
                    "a slot's mask is not the one a fill without slots gives");
        }
        return fill.written;
    };
    // The reasoning: written once, then kept; a draft position whose slot is new is written.
    require(round("") == 1U && held[0] != nullptr, "the reasoning's first mask was not written and held");
    require(round("") == 0U, "the reasoning's held mask was written again");
    require(round("ab") == 0b110U && held[1] == held[0] && held[2] == held[0],
            "draft positions in the reasoning were not written once and held");
    // Across the close: the separator's positions are the request's own (written, held null); free text is fixed.
    require(round("ab</think>\n") == 0b11000U && held[3] == nullptr && held[4] == nullptr,
            "the separator's positions were not written as the request's own masks");
    for (const std::int32_t token : tokenize(vocabulary, "plan</think>\n\n")) {
        session->accept(token);
        session->confirm();
    }
    const std::uint32_t* const reasoning_mask = held[0];
    require(round("hi") == 0b111U && held[0] != nullptr && held[0] != reasoning_mask && held[1] == held[0],
            "free text's fixed mask did not replace the reasoning's");
    require(round("hi") == 0U, "free text's held masks were written again");
    // In a call every position is the request's own.
    for (const std::int32_t token : tokenize(vocabulary, "<tool_call>\n<function=")) {
        session->accept(token);
        session->confirm();
    }
    require(round("no") == 0b111U && held[0] == nullptr && held[1] == nullptr && held[2] == nullptr,
            "a call's positions were held as fixed masks");
}

// The decisions the masks take, as the decoder takes them.
void check_decisions(const Vocabulary& vocabulary, infernix::text::GrammarCompiler& compiler) {
    const infernix::ToolChoice automatic;
    const Walk open{"open", contract(false, automatic)};
    const Walk declared{"declared", contract(true, automatic)};
    const Walk single{"single", contract(false, required_single())};
    const std::int32_t close = vocabulary.bytes['>'];
    const std::string note   = "<tool_call>\n<function=note>\n<parameter=a>\nv\n</parameter>\n";
    const std::string call   = "<tool_call>\n<function=call>\n";

    require(allowed(vocabulary, compiler, open, "<tool_call>\n<function=call", close), "a known tool was refused");
    // An unknown tool: refused at its first byte no tool name continues with, or at its `>`.
    require(!allowed(vocabulary, compiler, open, "<tool_call>\n<function=no", vocabulary.bytes['p']),
            "an unknown tool was allowed");
    require(!allowed(vocabulary, compiler, open, "<tool_call>\n<function=cal", close),
            "a tool name's prefix was allowed as a tool");
    require(!allowed(vocabulary, compiler, open, note + "<parameter=a", close), "a repeated parameter was allowed");
    require(allowed(vocabulary, compiler, open, note + "<parameter=b", close), "a new parameter was refused");
    require(!allowed(vocabulary, compiler, open, note + "<parameter=", close), "an empty parameter name was allowed");
    const std::string after_x = call + "<parameter=x>\nv\n</parameter>\n";
    const std::string after_y = after_x + "<parameter=y>\n1\n</parameter>\n";
    // A strict call's names come from its window: refused at their first byte.
    require(!allowed(vocabulary, compiler, open, after_y + "<parameter=", vocabulary.bytes['x']),
            "a strict tool's out-of-order parameter was allowed");
    require(!allowed(vocabulary, compiler, open, after_y + "<parameter=", vocabulary.bytes['w']),
            "a strict tool's undeclared parameter was allowed");
    require(allowed(vocabulary, compiler, open, after_y + "<parameter=z", close),
            "a strict tool's next parameter was refused");

    // A JSON value ends at its line break; a raw value's text goes on past one.
    const std::int32_t letter = vocabulary.bytes['f'];
    require(!allowed(vocabulary, compiler, open, after_x + "<parameter=y>\n42\n", letter),
            "a JSON value's line break did not end it");
    require(allowed(vocabulary, compiler, open, call + "<parameter=x>\nhi\n", letter),
            "a raw value's line break ended it");

    // A call that names only its declared parameters reads an undeclared parameter line as the value's text, and a
    // declared one not given yet as that parameter's opener, after which the decoder reads no text before its `\n`
    // (the grammar keeps both readings there; the masks keep the decoder's).
    const std::int32_t text = vocabulary.bytes['Q'];
    require(allowed(vocabulary, compiler, declared, note + "<parameter=zz>", text),
            "an undeclared parameter line was not read as text");
    require(!allowed(vocabulary, compiler, declared, note + "<parameter=b>", text),
            "a declared parameter line did not open the parameter");
    require(!allowed(vocabulary, compiler, open, note + "<parameter=zz>", text),
            "an open call did not open an undeclared parameter");
    const std::string ending = "Q\n</parameter>\n</function>\n</tool_call>";
    require(!decoded(declared.contract, note + "<parameter=b>" + ending),
            "the decoder read text after a declared parameter line it opens");
    const auto as_text = decoded(declared.contract, note + "<parameter=zz>" + ending);
    require(as_text && as_text->size() == 1 &&
                Json::parse(as_text->front().arguments_json) == Json{{"a", "v\n</parameter>\n<parameter=zz>Q"}},
            "the decoder did not read an undeclared parameter line as the value's text");

    // After a call: the next call's token only after the closing lines' `\n`, and only with parallel calls; the
    // closing lines that more text follows are the value's text.
    const std::string whole = note + "</function>\n</tool_call>";
    const std::int32_t newline = vocabulary.bytes['\n'];
    require(!allowed(vocabulary, compiler, open, whole, vocabulary.tool_call),
            "the next call's token was allowed before its line break");
    require(allowed(vocabulary, compiler, open, whole, newline), "the line break after a call was refused");
    require(allowed(vocabulary, compiler, open, whole, vocabulary.bytes[' ']),
            "text after the closing lines was not the value's");
    require(allowed(vocabulary, compiler, open, whole + "\n", vocabulary.tool_call),
            "a parallel call's token was refused");
    const std::string single_call = strict_call("v", "1", "{}");
    require(!allowed(vocabulary, compiler, single, single_call, newline), "a byte after the single call was allowed");
    require(!allowed(vocabulary, compiler, single, single_call, vocabulary.tool_call),
            "a second call's token was allowed with parallel calls off");
    for (const std::int32_t eos : vocabulary.eos) {
        require(allowed(vocabulary, compiler, single, single_call, eos), "the turn's end was refused after the call");
    }
    check_grammar_rules(vocabulary, compiler);
    std::cout << vocabulary.name << ": decisions checked\n";
}

// A client that keeps tools of its own gets calls to any well-formed name (PromptOptions::open_tool_names), read by the
// constrained decoder as the free route reads them; a declared strict tool keeps its schema, and a choice that names tools, or
// none, admits no other.
void check_open_names(const Vocabulary& vocabulary, infernix::text::GrammarCompiler& compiler) {
    const infernix::ToolChoice automatic;
    const Walk open{"open names", contract(false, automatic, false, true)};
    const Walk closed{"closed names", contract(false, automatic)};
    const auto byte   = [&](unsigned char value) { return vocabulary.bytes[value]; };
    const auto allows = [&](const Walk& walk, std::string_view prefix, std::int32_t token) {
        return allowed(vocabulary, compiler, walk, prefix, token);
    };
    const std::string head = "<tool_call>\n<function=";
    require(allows(open, head, byte('m')) && allows(open, head + "call", byte('s')) && allows(open, head + "cal", byte('>')),
            "an undeclared tool's name was refused");
    require(!allows(closed, head, byte('m')) && !allows(closed, head + "call", byte('s')) && !allows(closed, head + "cal", byte('>')),
            "a closed set of tools allowed another name");
    require(!allows(open, head, byte('>')) && !allows(open, head + "a", byte(' ')) && !allows(open, head + "a", byte('<')),
            "a malformed name was allowed");
    require(!allows(open, head + "call>\n<parameter=", byte('y')), "a strict tool lost its schema to an open name");
    require(allows(open, head + "calls>\n<parameter=", byte('y')), "an undeclared tool's parameter was refused");
    infernix::ToolChoice named;
    named.allowed_names = std::vector<std::string>{"note"};
    require(!allows({"named", contract(false, named, false, true)}, head, byte('m')), "a named choice allowed another tool");
    infernix::ToolChoice never;
    never.mode = infernix::ToolChoiceMode::None;
    require(!contract(false, never, false, true)->open_names, "tool choice none left the names open");

    // The same arguments as the free route gives.
    infernix::ToolChoice free_choice;
    free_choice.constraints = infernix::ToolConstraintMode::Automatic;
    const std::vector<std::string> note{
        Json{{"type", "function"}, {"function", {{"name", "note"}, {"parameters", {{"type", "object"}}}}}}.dump()};
    const auto free = frontend::select_tool_call_contract(frontend::build_tool_call_output_contract(note, {}, true), free_choice);
    require(free && !free->constrained, "the free contract is constrained");
    const auto call = [](std::string_view lines) {
        return "<tool_call>\n<function=mcp__docs__search>\n" + std::string(lines) + "</function>\n</tool_call>";
    };
    for (const std::string& text : {call(""), call("<parameter=q>\nhi\n</parameter>\n<parameter=n>\n3\n</parameter>\n"),
                                    call("<parameter=arguments>\n{\"q\": 1}\n</parameter>\n"), call("<parameter=l>\n[1, 2]\n</parameter>\n")}) {
        const auto constrained = decoded(open.contract, text), loose = decoded(free, text);
        require(constrained && loose && constrained->size() == 1 && loose->size() == 1 &&
                    constrained->front().name == "mcp__docs__search" && loose->front().name == constrained->front().name &&
                    Json::parse(constrained->front().arguments_json) == Json::parse(loose->front().arguments_json),
                "the constrained decoder reads an undeclared call otherwise than the free one: " + escaped(text));
        require(!decoded(closed.contract, text), "the constrained decoder took an undeclared call without open names");
    }
    std::cout << vocabulary.name << ": open names checked\n";
}

void check_moved_tool_errors() {
    const auto vocabulary = synthetic();
    infernix::text::GrammarCompiler compiler(vocabulary.tokens, vocabulary.eos, 32 * 1024 * 1024);
    auto calls = *contract(false, {});
    (void)frontend::compile_tool_values(compiler, calls);
    auto& tool = calls.tools.front();
    tool.schema_json = R"({"type":"object","properties":{"x":{"type":"invalid"}}})";
    tool.grammar_schema_json = tool.schema_json;
    for (std::size_t i : {1U, 3U}) {
        tool.name = "changed" + std::to_string(i);
        tool.declaration_index = i;
        try {
            (void)frontend::compile_tool_values(compiler, calls);
            require(false, "a changed schema escaped validation");
        } catch (const infernix::RequestError& error) {
            require(error.pointer().starts_with("/" + std::to_string(i) + "/parameters") &&
                        std::string_view(error.what()).find(tool.name) != std::string_view::npos,
                    "a schema error named the wrong tool");
        }
    }
}

void check_spelling_order() {
    // Stop tokens can have bytes. Empty markers and the tool opener are not name prefixes.
    const std::vector<std::string> tokens{"thing", "", "the", "<tool_call>", "th", "th", "\xFF", "a", "<to"};
    infernix::text::GrammarCompiler compiler(tokens, {0, 1, 2}, 1024 * 1024);
    const CallFramingTable table(compiler, 3);
    for (const std::string prefix : {"", "t", "th", "the", "thi", "<", "<tool", "\xFF"}) {
        const auto actual = table.starting(prefix);
        std::vector<std::int32_t> want;
        for (std::int32_t i = 0; i < static_cast<std::int32_t>(tokens.size()); ++i) {
            const auto& text = tokens[static_cast<std::size_t>(i)];
            if (i != 3 && !text.empty() && text.starts_with(prefix)) { want.push_back(i); }
        }
        const auto less = [&](std::int32_t a, std::int32_t b) {
            return tokens[static_cast<std::size_t>(a)] < tokens[static_cast<std::size_t>(b)];
        };
        require(std::ranges::is_sorted(actual, less) && std::ranges::is_permutation(actual, want), "wrong tool name prefix set");
    }
}

void check(const Vocabulary& vocabulary, bool every_depth) {
    infernix::text::GrammarCompiler compiler(vocabulary.tokens, vocabulary.eos, 32 * 1024 * 1024);
    check_tables(vocabulary, compiler, every_depth);
    check_walks(vocabulary, compiler);
    check_framing(vocabulary, compiler);
    check_template_joins(vocabulary, compiler);
    check_held_masks(vocabulary, compiler);
    check_decisions(vocabulary, compiler);
    check_open_names(vocabulary, compiler);
}

} // namespace

int main() {
    try {
        check_spelling_order();
        check_moved_tool_errors();
        client_strict_values();
        check(synthetic(), true);
        if (const std::optional<Vocabulary> vocabulary = real()) {
            check(*vocabulary, false);
        } else {
            std::cout << "INFERNIX_TEST_TOKENIZER_DIR is not set: the synthetic vocabulary only\n";
        }
        std::cout << "ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
