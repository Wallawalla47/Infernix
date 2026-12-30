#include "text/grammar.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <future>
#include <iostream>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace {
void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

std::vector<std::uint32_t> mask(infernix::text::GrammarSession& session) {
    std::vector<std::uint32_t> result(session.mask_words());
    require(session.masks({}, result) == 0, "unexpected grammar dead end");
    return result;
}

bool allows(const std::vector<std::uint32_t>& words, int token) {
    return (words.at(token / 32) & (1u << (token % 32))) != 0;
}

auto compile(infernix::text::GrammarCompiler& compiler, const std::string& source,
             const infernix::text::ReasoningFraming& reasoning, std::string_view continuation) {
    return compiler.compile(infernix::OutputConstraint::grammar(source), reasoning, continuation);
}

void consume(infernix::text::GrammarSession& session, std::string_view text) {
    for (unsigned char byte : text) {
        require(allows(mask(session), byte), "grammar mask rejected valid bytes");
        session.accept(byte);
        session.confirm();
    }
}

// A vocabulary large enough to exercise precomputed byte paths. The language
// accepts a, b and a multibyte scalar, forbids ab, and ends at a single '!'.
void check_recursive_string_masks() {
    const std::string scalar = "\xe4\xbd\xa0";
    std::vector<std::string> vocabulary{"!", "!!", "!a", "a!", "ab", "b!", "a", "b", scalar, "\xe4", "\xbd\xa0",
                                        "\xe4\xbd", "\xa0", "\xed\xa0\x80", "\xc0\x80", "a" + scalar + "b!"};
    for (unsigned n = 0; n < 8192; ++n) {
        std::string token;
        for (unsigned bit = 0; bit < 13; ++bit) token += (n >> bit) & 1U ? "a" : "b";
        vocabulary.push_back(token);
    }
    const int eos = static_cast<int>(vocabulary.size());
    vocabulary.emplace_back();
    infernix::text::GrammarCompiler compiler(vocabulary, {eos}, 8 * 1024 * 1024);
    const auto prefix_of_word = [&](std::string_view rest) {
        if (rest.find("ab") != rest.npos) return false;
        while (!rest.empty()) {
            if (rest.front() == '!') return rest.size() == 1;
            if (rest.front() == 'a' || rest.front() == 'b') rest.remove_prefix(1);
            else if (rest.starts_with(scalar)) rest.remove_prefix(scalar.size());
            else return scalar.starts_with(rest);
        }
        return true;
    };
    const std::string grammar = "root ::= text \"!\"\n"
        "text ::= \"\" | \"a\" after | \"b\" text | \"" + scalar + "\" text\n"
        "after ::= \"\" | \"a\" after | \"" + scalar + "\" text";
    for (const std::string& prefix : std::vector<std::string>{"", "a", "b", "ba", "a\xe4", "\xe4\xbd", scalar, "a!"}) {
        auto session = compile(compiler, grammar, {}, prefix);
        const auto bits = mask(*session);
        for (int t = 0; t <= eos; ++t) {
            const bool expected = t == eos ? prefix.ends_with('!') : prefix_of_word(prefix + vocabulary[t]);
            require(allows(bits, t) == expected, "recursive string mask differs from the language");
        }
    }
}

void check_finite_language_masks() {
    const std::vector<std::string> vocabulary{"a",   "b",    "ab",   "ba",   "aaa",      "bb",
                                              "你",  "\xe4", "\xbd", "\xa0", "\xe4\xbd", "\xbd\xa0",
                                              "a你", "b你",  "a",    "x",    "",         ""};
    constexpr int eos = 16;
    infernix::text::GrammarCompiler compiler(vocabulary, {eos}, 1024 * 1024);

    // Enumerate the complete language independently of the grammar parser and tokenizer.
    std::set<std::string> language;
    std::set<std::string> prefixes;
    for (int length = 1; length <= 3; ++length) {
        for (int bits = 0; bits < (1 << length); ++bits) {
            std::string word;
            for (int bit = 0; bit < length; ++bit) { word += bits & (1 << bit) ? 'b' : 'a'; }
            language.insert(word);
            language.insert(word + "你");
        }
    }
    for (const auto& word : language) {
        for (std::size_t size = 0; size <= word.size(); ++size) {
            prefixes.insert(word.substr(0, size));
        }
    }
    for (const auto& source :
         {"root ::= (\"a\" | \"b\"){1,3} \"你\"?", "root ::= letters suffix\n"
                                                   "letters ::= (\"a\" | \"b\"){1,3} (= suffix)\n"
                                                   "suffix ::= \"你\"?"}) {
        for (const auto& prefix : prefixes) {
            auto session     = compile(compiler, source, {}, prefix);
            const auto words = mask(*session);
            for (int token = 0; token < static_cast<int>(words.size() * 32); ++token) {
                bool expected = token == eos && language.contains(prefix);
                if (token < static_cast<int>(vocabulary.size()) && !vocabulary[token].empty()) {
                    const auto next = prefix + vocabulary[token];
                    expected = std::any_of(language.begin(), language.end(), [&](const auto& word) {
                        return word.starts_with(next);
                    });
                }
                require(allows(words, token) == expected, "mask differs from enumerated language");
                if (expected) {
                    session->accept(token);
                    session->discard();
                    require(mask(*session) == words, "rollback changed the legal token set");
                }
            }
        }
    }
}

// xgrammar #1003 (backported from NInfer 8e46481296): a token may finish a byte literal and enter a token-level
// free-text region (ExcludeToken), which takes the whole token from there; Token still requires a boundary. Every
// case is also compared with a compiler that compiled every other case first (a check that its masks match a cold
// compile's; it does not show the cache-adapted lookahead path ran).
void check_mid_token_exclusion() {
    const std::vector<std::string> vocabulary{"\n\n",  "\n\n\n", "\n\n\n\n", "<",  "<hi",
                                              "<end>", "<tool>", "x",        "hi", ""};
    struct Case {
        std::string source;
        std::vector<std::int32_t> prefix;
        int token;
        bool accepted;
    };
    const std::vector<Case> cases{
        {"root ::= \"\\n\\n\" ExcludeToken(5)* Token(5)", {}, 1, true},
        {"root ::= prefix ExcludeToken(5)*\nprefix ::= \"\\n\\n\" | \"x\"", {}, 1, true},
        {"root ::= \"<\" ExcludeToken(5)*", {}, 5, false},
        {"root ::= \"<\" ExcludeToken(5)*", {}, 4, true},
        {"root ::= \"\\n\\n\" ExcludeToken(1)* Token(5)", {}, 2, true},
        {"root ::= prefix ExcludeToken(1)*\nprefix ::= \"\\n\\n\" | \"x\"", {}, 2, true},
        {"root ::= Token(6) prefix ExcludeToken(5)\nprefix ::= \"<\"", {6}, 4, true},
        {"root ::= \"<\" Token(4)", {}, 4, false},
        {"root ::= Token(6) prefix Token(5)\nprefix ::= \"<\"", {6}, 5, false},
    };
    infernix::text::GrammarCompiler warm(vocabulary, {9}, 4 * 1024 * 1024);
    for (const auto& item : cases) { (void)compile(warm, item.source, {}, {}); }
    for (const auto& item : cases) {
        infernix::text::GrammarCompiler compiler(vocabulary, {9}, 4 * 1024 * 1024);
        auto session = compile(compiler, item.source, {}, {});
        session->accept(item.prefix);
        session->confirm();
        const auto before = mask(*session);
        require(allows(before, item.token) == item.accepted,
                "mid-token exclusion mask differs from token-boundary semantics");
        auto cached = compile(warm, item.source, {}, {});
        cached->accept(item.prefix);
        cached->confirm();
        require(mask(*cached) == before, "a mask depends on the grammars compiled before it");
        const std::array<std::int32_t, 1> draft{item.token};
        std::vector<std::uint32_t> draft_masks(2 * session->mask_words());
        require(session->masks(draft, draft_masks) == 0,
                "mid-token exclusion lookahead reached an unexpected dead end");
        require(mask(*session) == before, "mid-token lookahead changed the legal token set");
        bool accepted = true;
        try {
            session->accept(item.token);
        } catch (const std::logic_error&) { accepted = false; }
        require(accepted == item.accepted, "mid-token matcher disagrees with its mask");
        session->discard();
        require(mask(*session) == before, "mid-token rollback changed the legal token set");
        if (item.accepted) {
            session->accept(item.token);
            session->confirm();
            require(mask(*session) ==
                        std::vector<std::uint32_t>(draft_masks.begin() + session->mask_words(),
                                                   draft_masks.end()),
                    "committed mid-token state differs from speculative lookahead");
        }
    }

    // The seam Infernix's own constrained requests form with thinking on (grammar.cpp compile_model): the
    // reasoning prefix's Token(</think>) "\n\n", then a grammar opening in token-level free text (the Qwen tool
    // grammar's TokenTagDispatch lowers to an ExcludeToken loop). An answer token that extends the separator
    // ("\n\n\n") is legal there and must not be masked out.
    const std::vector<std::string> reasoning_vocabulary{"\n\n", "\n\n\n", "</think>", "x", "<tool>", ""};
    infernix::text::GrammarCompiler reasoning_compiler(reasoning_vocabulary, {5}, 4 * 1024 * 1024);
    const infernix::text::ReasoningFraming framing{.close_token = 2, .separator = "\n\n"};
    auto reasoning = compile(reasoning_compiler, "root ::= ExcludeToken(4)* Token(4)", framing, {});
    reasoning->accept(3); // a thinking token
    reasoning->confirm();
    reasoning->accept(2); // </think>
    reasoning->confirm();
    const auto after_close = mask(*reasoning);
    require(allows(after_close, 0), "the separator token after </think> was masked out");
    require(allows(after_close, 1), "a token extending the separator into free text was masked out after </think>");
    reasoning->accept(1);
    reasoning->confirm();
    require(allows(mask(*reasoning), 4), "free text after a mid-token separator lost its closing token");
}

void check_compiled_grammar_lifetime() {
    std::unique_ptr<infernix::text::GrammarSession> session;
    {
        infernix::text::GrammarCompiler compiler({"a", "b", ""}, {2}, 1);
        session    = compile(compiler, "root ::= \"ab\"", {}, {});
        auto other = compile(compiler, "root ::= \"ba\"", {}, {});
        require(allows(mask(*other), 1), "small-cache compilation failed");
    }
    session->accept(0);
    session->confirm();
    require(allows(mask(*session), 1), "compiler destruction invalidated active matcher");
    session->accept(1);
    session->confirm();
    require(allows(mask(*session), 2), "evicted grammar did not complete");
}

void check_counted_units() {
    const std::vector<std::string> units{"a", "b", "你", "😀", "\\n", "\\u0000", "\\\"", "\\\\"};
    std::vector<std::string> vocabulary{
        "a",        "b",        "ab",   "aaa",  "\"",    "\"!",  "a\"!",     "ab\"!",
        "!",        "你",       "😀",   "\xe4", "\xbd",  "\xa0", "\xe4\xbd", "\xbd\xa0",
        "\xf0\x9f", "\x98\x80", "a你",  "\\",   "n",     "u",    "0",        "\\n",
        "\\u00",    "00",       "\\\"", "\\\\", "\xf0",  "\x9f", "\x98",     "\x80",
        "A",        "B",        "\"A",  "\"B",  "ab\"A", "a\"B"};
    const int eos = static_cast<int>(vocabulary.size());
    vocabulary.emplace_back();
    vocabulary.emplace_back();
    infernix::text::GrammarCompiler compiler(vocabulary, {eos}, 4 * 1024 * 1024);

    struct Bound {
        int minimum, maximum;
        std::string suffix;
    };

    const std::vector<std::vector<Bound>> cases{
        {{0, 2, "!"}}, {{1, 2, "!"}}, {{2, 2, "!"}}, {{0, 1, "A"}, {2, 2, "B"}}};
    for (const auto& branches : cases) {
        std::string source = "root ::= ";
        std::set<std::string> language, prefixes;
        for (const auto& bound : branches) {
            if (source != "root ::= ") source += " | ";
            source += "\"\\\"\" unit{" + std::to_string(bound.minimum) + "," +
                      std::to_string(bound.maximum) + "} \"\\\"" + bound.suffix + "\"";
            const std::string end = "\"" + bound.suffix;
            if (bound.minimum == 0) language.insert("\"" + end);
            for (const auto& first : units) {
                if (bound.minimum <= 1) language.insert("\"" + first + end);
                if (bound.maximum == 2)
                    for (const auto& second : units) language.insert("\"" + first + second + end);
            }
        }
        source += R"(
unit ::= "a" | "b" | "你" | "😀" | "\\n" | "\\u0000" | "\\\"" | "\\\\"
)";
        for (const auto& word : language)
            for (std::size_t n = 0; n <= word.size(); ++n) prefixes.insert(word.substr(0, n));
        for (const auto& prefix : prefixes) {
            auto session      = compile(compiler, source, {}, prefix);
            const auto before = mask(*session);
            for (int token = 0; token < static_cast<int>(before.size() * 32); ++token) {
                const bool expected = token == eos
                                          ? language.contains(prefix)
                                          : token < static_cast<int>(vocabulary.size()) &&
                                                !vocabulary[token].empty() &&
                                                prefixes.contains(prefix + vocabulary[token]);
                require(allows(before, token) == expected,
                        "counted unit mask differs from enumerated language");
                if (!expected) continue;
                session->accept(token);
                session->discard();
                require(mask(*session) == before, "counted unit rollback changed the mask");
                const std::array<std::int32_t, 1> draft{token};
                std::vector<std::uint32_t> draft_masks(2 * session->mask_words());
                require(session->masks(draft, draft_masks) == 0,
                        "counted unit rejected a legal speculative token");
                require(mask(*session) == before, "counted unit speculation changed the mask");
            }
        }
    }
}

void check_draft_lookahead() {
    // IDs: a=0, b=1, c=2, EOS=3, forbidden special=4.
    infernix::text::GrammarCompiler compiler({"a", "b", "c", "", ""}, {3}, 1024 * 1024);
    auto session       = compile(compiler, "root ::= \"ab\" | \"ac\"", {}, {});
    const auto initial = mask(*session);
    std::ostringstream diagnostics;
    auto* previous = std::cerr.rdbuf(diagnostics.rdbuf());
    try {
        for (int invalid : {0, 3, 4, -1, 5}) {
            const std::array<std::int32_t, 2> drafts{0, invalid};
            std::vector<std::uint32_t> words(3 * session->mask_words());
            require(session->masks(drafts, words) == 0, "invalid draft must not fail request");
            require(words[0] == (1u << 0) && words[1] == ((1u << 1) | (1u << 2)),
                    "invalid draft changed the target's legal correction tokens");
            require(mask(*session) == initial, "rejected draft did not restore matcher state");
        }
        const std::array<std::int32_t, 4> drafts{0, 1, 3, 4};
        std::vector<std::uint32_t> words(5 * session->mask_words());
        require(session->masks(drafts, words) == 0, "draft past EOS must not fail request");
        require(words[2] == (1u << 3), "complete draft must allow EOS");
        require(mask(*session) == initial, "lookahead through EOS did not restore matcher state");
    } catch (...) {
        std::cerr.rdbuf(previous);
        throw;
    }
    std::cerr.rdbuf(previous);
    require(diagnostics.str().empty(), "expected draft rejection emitted diagnostics");
    session->accept(0);
    session->confirm();
    session->accept(2);
    session->confirm();
    require(allows(mask(*session), 3), "generation failed after rejected draft lookahead");
}

// Drafts as a tree: every position has the mask behind its own path, as if that path were the only line.
void check_draft_trees() {
    const std::vector<std::string> vocabulary{"a", "b", "c", "ab", "bc", "(", ")", "", ""};
    infernix::text::GrammarCompiler compiler(vocabulary, {7}, 1024 * 1024);
    auto session = compile(compiler, "root ::= item{1,4}\nitem ::= \"a\" | \"b\" \"c\" | \"(\" item{1,3} \")\"", {}, {});
    session->accept(5);
    session->confirm();
    const auto words   = session->mask_words();
    const auto initial = mask(*session);
    std::mt19937 random(11);
    int branches = 0, refused = 0;
    for (int round = 0; round < 400; ++round) {
        const std::size_t count = 1 + random() % 24;
        std::vector<std::int32_t> drafts(count);
        std::vector<std::uint8_t> parents(count);
        for (std::size_t i = 0; i < count; ++i) {
            drafts[i]  = static_cast<std::int32_t>(random() % 9);
            parents[i] = static_cast<std::uint8_t>(random() % 3 == 0 ? random() % (i + 1) : i);
            branches += parents[i] != i;
        }
        std::vector<std::uint32_t> together((count + 1) * words);
        const auto filled = session->masks(drafts, together, {}, parents);
        require(filled.written == (std::uint64_t{2} << count) - 1U, "a position of a tree was not written");
        require(mask(*session) == initial, "a tree's lookahead changed the state");
        for (std::size_t position = 0; position <= count; ++position) {
            std::vector<std::int32_t> line;
            for (std::size_t at = position; at != 0; at = parents[at - 1]) { line.insert(line.begin(), drafts[at - 1]); }
            std::vector<std::uint32_t> alone((line.size() + 1) * words);
            const auto dead = session->masks(line, alone);
            require(std::equal(alone.end() - static_cast<std::ptrdiff_t>(words), alone.end(), together.begin() + static_cast<std::ptrdiff_t>(position * words)),
                    "a position of a tree has another path's mask");
            require((dead >> line.size() & 1U) == (filled.dead >> position & 1U), "a dead end of a tree");
            refused += together[position * words] == 1;
        }
    }
    require(branches > 100 && refused > 100, "the trees had no branches or no refused drafts");
    bool threw = false;
    try {
        std::vector<std::uint32_t> two(3 * words);
        (void)session->masks(std::array<std::int32_t, 2>{0, 0}, two, {}, std::array<std::uint8_t, 2>{0, 2});
    } catch (const std::logic_error&) { threw = true; }
    require(threw, "a draft whose parent stands behind it was taken");
}

// A deferred compile (the token masks built on a compiler worker while the request prefills) gives
// the masks of a compile at submit, still raises every validation error at compile(), and fails a
// session whose compile never ran (shutdown) as a dead end with its error, never a crash.
void check_deferred_compile() {
    using Compile = infernix::text::GrammarCompiler::Compile;
    std::vector<std::string> vocabulary;
    for (int byte = 0; byte < 128; ++byte) { vocabulary.emplace_back(1, static_cast<char>(byte)); }
    for (const char* piece : {"\"a", "b\"", "{\"", "\":", "true", "null", "12", "34"}) {
        vocabulary.emplace_back(piece);
    }
    const int eos = static_cast<int>(vocabulary.size());
    vocabulary.emplace_back();
    const std::string schema =
        R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"boolean"},)"
        R"("c":{"type":"string","maxLength":4}},"required":["a","b"]})";
    infernix::text::GrammarCompiler now_compiler(vocabulary, {eos}, 4 * 1024 * 1024);
    infernix::text::GrammarCompiler deferred_compiler(vocabulary, {eos}, 4 * 1024 * 1024);
    auto reference = now_compiler.compile(infernix::OutputConstraint::json_schema(schema), {}, {});
    auto deferred  = deferred_compiler.compile(infernix::OutputConstraint::json_schema(schema), {},
                                               {}, Compile::Deferred);
    deferred->observe(true, 0.0);
    require(deferred->observation().cache == infernix::ConstraintCacheAccess::Built,
            "a deferred miss must report its build");
    // Walk one path the masks allow (each step a different legal token, cycling through the
    // allowed set), comparing every mask on the way.
    for (int step = 0; step < 48; ++step) {
        const auto expected = mask(*reference);
        require(mask(*deferred) == expected, "a deferred compile changed a mask");
        require(!deferred->pending() && deferred->failure() == nullptr,
                "a used deferred session is still pending or failed");
        std::vector<int> legal;
        for (int token = 0; token < eos; ++token) {
            if (allows(expected, token)) { legal.push_back(token); }
        }
        if (legal.empty()) { break; }
        const int token = legal[static_cast<std::size_t>(step) % legal.size()];
        reference->accept(token);
        reference->confirm();
        deferred->accept(token);
        deferred->confirm();
    }
    require(deferred->observation().compile_seconds > 0.0, "a deferred compile's time was not observed");

    // The second request of the same grammar is a hit, compiled at once.
    auto hit = deferred_compiler.compile(infernix::OutputConstraint::json_schema(schema), {}, {},
                                         Compile::Deferred);
    require(!hit->pending() && hit->observation().cache == infernix::ConstraintCacheAccess::Hit,
            "a cached grammar was compiled again");

    // IC-D269: a compile that has made no token mask yet may take any time, so it counts as slow; an ended one is neither
    // pending nor slow.
    infernix::testing::delay_next_grammar_compile(300);
    auto delayed = deferred_compiler.compile(infernix::OutputConstraint::grammar("root ::= \"delayed\" [0-9]{1,4}"), {}, {}, Compile::Deferred);
    require(delayed->pending() && delayed->slow(), "a compile that has not begun is not slow");
    for (int wait = 0; wait < 1000 && delayed->pending(); ++wait) { std::this_thread::sleep_for(std::chrono::milliseconds(10)); }
    require(!delayed->pending() && !delayed->slow() && allows(mask(*delayed), 'd'), "an ended compile is still slow");
    require(!hit->slow(), "a cached grammar is slow");

    // Validation and continuation errors still come from compile().
    for (const auto& constraint :
         {infernix::OutputConstraint::grammar("root ::= missing"),
          infernix::OutputConstraint::json_schema(R"({"type":)")}) {
        bool rejected = false;
        try {
            (void)deferred_compiler.compile(constraint, {}, {}, Compile::Deferred);
        } catch (const std::exception&) { rejected = true; }
        require(rejected, "a deferred compile accepted an invalid constraint");
    }
    bool rejected = false;
    try {
        (void)deferred_compiler.compile(infernix::OutputConstraint::grammar("root ::= \"xyz\""), {},
                                        "xq", Compile::Deferred);
    } catch (const std::exception&) { rejected = true; }
    require(rejected, "a deferred compile accepted an invalid continuation");

    // Concurrent first requests of one new grammar share a compile and see the same masks.
    const std::string shared = "root ::= \"shared\" [0-9]{2,3}";
    std::vector<std::future<std::vector<std::uint32_t>>> concurrent;
    for (int i = 0; i < 6; ++i) {
        concurrent.push_back(std::async(std::launch::async, [&] {
            auto session = deferred_compiler.compile(infernix::OutputConstraint::grammar(shared),
                                                     {}, {}, Compile::Deferred);
            consume(*session, "shared4");
            return mask(*session);
        }));
    }
    auto expected_shared = now_compiler.compile(infernix::OutputConstraint::grammar(shared), {}, {});
    consume(*expected_shared, "shared4");
    for (auto& task : concurrent) {
        require(task.get() == mask(*expected_shared), "a shared deferred compile changed a mask");
    }

    // A compile whose requests have gone ends, and its worker takes the next one; one that somebody still waits for goes on. A new
    // request of an abandoned key gets the whole grammar.
    {
        const auto grammar_of = [](const char* word) { return infernix::OutputConstraint::grammar("root ::= \"" + std::string(word) + "\" [0-9]{1,3}"); };
        const auto slowly     = [&](const char* word) {
            infernix::testing::delay_next_grammar_compile(20'000);
            auto session = deferred_compiler.compile(grammar_of(word), {}, {}, Compile::Deferred);
            while (infernix::testing::grammar_compile_delay_pending()) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
            return session;
        };
        const auto begin = std::chrono::steady_clock::now();
        auto first = slowly("left"), second = slowly("gone"); // both workers
        auto sharer = deferred_compiler.compile(grammar_of("gone"), {}, {}, Compile::Deferred);
        auto queued = deferred_compiler.compile(grammar_of("next"), {}, {}, Compile::Deferred);
        second.reset();
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        require(sharer->pending() && queued->pending(), "a compile ended although a request waits for it");
        sharer.reset();
        require(allows(mask(*queued), 'n'), "a queued compile did not get the worker of an abandoned one");
        first.reset();
        auto again = deferred_compiler.compile(grammar_of("left"), {}, {}, Compile::Deferred);
        auto now   = deferred_compiler.compile(grammar_of("gone"), {}, {});
        require(allows(mask(*again), 'l') && !allows(mask(*again), 'g') && allows(mask(*now), 'g') && again->failure() == nullptr, "an abandoned key does not compile again");
        require(std::chrono::steady_clock::now() - begin < std::chrono::seconds(10), "an abandoned compile held its worker");
    }

    // Shutdown with compiles queued behind both workers: every session either got its grammar or
    // fails at its first position with the compile's error.
    // A 40K-token vocabulary makes each compile slow enough that compiles queue behind the two workers.
    std::vector<std::string> large = vocabulary;
    large.pop_back(); // EOS moves to the end
    std::mt19937 random(7);
    while (large.size() < 40000) {
        std::string piece;
        for (std::size_t n = 1 + random() % 6; n > 0; --n) { piece += static_cast<char>('a' + random() % 26); }
        large.push_back(std::move(piece));
    }
    const int large_eos = static_cast<int>(large.size());
    large.emplace_back();

    // A request of a grammar whose deferred compile another request started shares that compile, whether it still
    // waits for a worker or runs: one build, reported by the first request only; the second reports no build and no
    // compile time of its own, at once and once taken up, and reads the same masks. Before, a compile still queued
    // was started again and both requests reported a build.
    {
        infernix::text::GrammarCompiler sharing(large, {large_eos}, 64 * 1024 * 1024);
        // Two slow compiles hold both workers, so the shared one is still queued when its second request arrives.
        std::vector<std::unique_ptr<infernix::text::GrammarSession>> busy;
        for (int i = 0; i < 2; ++i) {
            busy.push_back(sharing.compile(
                infernix::OutputConstraint::grammar("root ::= \"b" + std::to_string(i) + "\" [a-z]{1,8}"), {}, {},
                Compile::Deferred));
        }
        const auto constraint = infernix::OutputConstraint::grammar("root ::= \"s\" [a-z]{1,8}");
        auto first            = sharing.compile(constraint, {}, {}, Compile::Deferred);
        auto second           = sharing.compile(constraint, {}, {}, Compile::Deferred);
        first->observe(true, 0.0);
        second->observe(true, 0.0);
        // The second request normally shares the queued compile (waited); a thread descheduled until that compile
        // ended would find it cached (a hit). Neither is a build.
        require(first->observation().cache == infernix::ConstraintCacheAccess::Built,
                "the first request of a new grammar did not report its build");
        require(second->observation().cache != infernix::ConstraintCacheAccess::Built,
                "a request sharing another's queued compile reported a build");
        consume(*first, "s");
        consume(*second, "s");
        require(mask(*first) == mask(*second), "a shared deferred compile changed a mask");
        require(first->observation().cache == infernix::ConstraintCacheAccess::Built &&
                    first->observation().compile_seconds > 0.0,
                "the compiling request lost its build or its compile time");
        require(second->observation().cache != infernix::ConstraintCacheAccess::Built &&
                    second->observation().compile_seconds == 0.0,
                "a request sharing another's compile reported a build or its compile time");
        auto later = sharing.compile(constraint, {}, {}, Compile::Deferred);
        require(!later->pending() && later->observation().cache == infernix::ConstraintCacheAccess::Hit,
                "a request after the shared compile ended did not hit the cache");
    }

    std::vector<std::unique_ptr<infernix::text::GrammarSession>> orphans;
    {
        infernix::text::GrammarCompiler stopping(large, {large_eos}, 64 * 1024 * 1024);
        for (int i = 0; i < 6; ++i) {
            orphans.push_back(stopping.compile(
                infernix::OutputConstraint::grammar("root ::= \"q" + std::to_string(i) + "\" [a-z]{1,8}"),
                {}, {}, Compile::Deferred));
        }
    }
    std::size_t unrun = 0;
    for (std::size_t i = 0; i < orphans.size(); ++i) {
        auto& session = *orphans[i];
        std::vector<std::uint32_t> words(2 * session.mask_words());
        const std::uint64_t dead = session.masks(std::array<std::int32_t, 1>{'q'}, words);
        if (dead != 0) {
            require(dead == 1 && session.failure() != nullptr && words[0] == 1u &&
                        words[session.mask_words()] == 1u,
                    "a session whose compile never ran must fail at position 0 with safe masks");
            ++unrun;
        } else {
            require(session.failure() == nullptr && allows(words, 'q'),
                    "a finished compile lost its mask at shutdown");
        }
    }
    std::cout << "grammar: deferred compiles: " << unrun << " of " << orphans.size()
              << " sessions met a compile the shutdown dropped\n";
}

// A deferred compile whose queue growth or first worker launch fails (RX-425) fails its own request and leaves no
// key behind: the same grammar and another one compile afterwards on the same compiler.
void check_deferred_enqueue_failure() {
    using Compile = infernix::text::GrammarCompiler::Compile;
    std::vector<std::string> vocabulary;
    for (int byte = 0; byte < 128; ++byte) { vocabulary.emplace_back(1, static_cast<char>(byte)); }
    const int eos = static_cast<int>(vocabulary.size());
    vocabulary.emplace_back();
    for (int fault = 0; fault < 2; ++fault) {
        infernix::text::GrammarCompiler compiler(vocabulary, {eos}, 4 * 1024 * 1024);
        const auto same  = infernix::OutputConstraint::grammar("root ::= \"s\" [a-z]{1,4}");
        const auto other = infernix::OutputConstraint::grammar("root ::= \"t\" [a-z]{1,4}");
        if (fault == 0) {
            infernix::testing::fail_next_grammar_enqueue(true);
        } else {
            infernix::testing::fail_next_grammar_worker_launch(true);
        }
        bool failed = false;
        try {
            (void)compiler.compile(same, {}, {}, Compile::Deferred);
        } catch (const std::exception&) { failed = true; }
        infernix::testing::fail_next_grammar_enqueue(false);
        infernix::testing::fail_next_grammar_worker_launch(false);
        require(failed, "an injected enqueue or worker launch failure did not fail the request");
        for (const bool first : {true, false}) {
            auto session = compiler.compile(first ? same : other, {}, {}, Compile::Deferred);
            consume(*session, first ? "s" : "t");
            require(session->failure() == nullptr, "a request after a failed enqueue did not compile");
        }
    }
}
// Four times the grammar may take little more than four times the time: a union of objects made each state's parser read every rule
// (IC-D291), and the states of a pattern's automaton were each compared with all before them (IC-D289). The smaller size runs twice,
// so that a busy moment does not make it the slower one, and the larger one again when it is over the limit (IC-D339).
void check_compile_growth() {
    std::vector<std::string> vocab;
    for (int byte = 0; byte < 256; ++byte) { vocab.emplace_back(1, static_cast<char>(byte)); }
    vocab.emplace_back();
    const auto seconds = [&](const infernix::OutputConstraint& constraint) {
        infernix::text::GrammarCompiler compiler(vocab, {256}, 256U * 1024U * 1024U);
        const auto began = std::chrono::steady_clock::now();
        (void)compiler.compile(constraint, {}, {});
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    };
    const auto objects = [](int count) {
        std::string schema = R"({"anyOf":[)";
        for (int i = 0; i < count; ++i) {
            schema += std::string(i == 0 ? "" : ",") + R"({"type":"object","properties":{"kind)" + std::to_string(i) +
                      R"(":{"type":"string"},"n":{"type":"integer"}},"required":["kind)" + std::to_string(i) +
                      R"("],"additionalProperties":false})";
        }
        return infernix::OutputConstraint::json_schema(schema + "]}");
    };
    const auto pattern = [](int length) {
        return infernix::OutputConstraint::json_schema(R"({"type":"string","minLength":1,"pattern":"^(a|b)*a(a|b){)" +
                                                     std::to_string(length) + R"(}$"})");
    };
    const auto grows = [&](const char* name, const auto& small, const auto& large, double most) {
        const double first = std::min(seconds(small), seconds(small));
        double second      = seconds(large);
        for (int again = 0; again < 2 && second > std::max(1.0, most * first); ++again) { second = std::min(second, seconds(large)); }
        std::cout << name << ": " << first << " s, four times the size " << second << " s\n";
        if (second > std::max(1.0, most * first)) {
            throw std::runtime_error(std::string(name) + ": " + std::to_string(second) + " s for four times the size of " + std::to_string(first) + " s");
        }
    };
    grows("a union of objects", objects(300), objects(1200), 8.0);
    grows("a pattern's automaton", pattern(12), pattern(14), 8.0);
    bool refused = false;
    try {
        (void)seconds(pattern(17)); // 262,144 states
    } catch (const std::exception&) { refused = true; }
    require(refused, "a pattern of 262,144 states was compiled");
}
} // namespace

int main() {
    try {
        check_compile_growth();
        check_finite_language_masks();
        check_recursive_string_masks();
        check_counted_units();
        check_compiled_grammar_lifetime();
        check_mid_token_exclusion();
        check_draft_lookahead();
        check_draft_trees();
        check_deferred_compile();
        check_deferred_enqueue_failure();
        std::vector<std::string> vocab;
        for (int byte = 0; byte < 256; ++byte) { vocab.emplace_back(1, static_cast<char>(byte)); }
        vocab.emplace_back();                        // EOS
        vocab.emplace_back();                        // Forbidden special token
        vocab.emplace_back("\n</think>\n\n answer"); // The close spelled by one ordinary token.
        vocab.emplace_back("</think>");              // The model's close token.
        vocab.emplace_back("\n answer");             // Ends the separator and starts the content.
        infernix::text::GrammarCompiler compiler(std::move(vocab), {256}, 4 * 1024 * 1024);

        auto observed = compiler.compile(infernix::OutputConstraint::regex("a+"), {}, {});
        observed->observe(true, 0.25);
        require(observed->observation().cache == infernix::ConstraintCacheAccess::Built &&
                    !observed->observation().complete,
                "cold constraint observation");
        const auto initial_positions = observed->observation().mask_positions;
        std::vector<std::uint32_t> lookahead(2 * observed->mask_words());
        (void)observed->masks(std::array<std::int32_t, 1>{'a'}, lookahead);
        require(!observed->observation().complete &&
                    observed->observation().mask_positions == initial_positions + 2,
                "lookahead completion escaped rollback or lost real work");
        observed->accept('a');
        observed->confirm();
        require(observed->observation().complete && !observed->observation().terminated,
                "complete prefix was confused with EOS");
        observed->accept(256);
        observed->discard();
        require(observed->observation().complete && !observed->observation().terminated,
                "discarded EOS changed committed completion");
        observed->accept(256);
        observed->confirm();
        observed->uploaded(64);
        require(observed->observation().terminated &&
                    observed->observation().mask_upload_bytes == 64,
                "termination or transfer observation missing");
        auto reused = compiler.compile(infernix::OutputConstraint::regex("a+"), {}, "a");
        require(reused->observation().cache == infernix::ConstraintCacheAccess::Hit &&
                    reused->observation().complete && reused->observation().mask_positions == 0,
                "cache reused request state or lost continuation completion");

        auto literal = compile(compiler, "root ::= \"ab\" | \"ac\"", {}, {});
        require(allows(mask(*literal), 'a') && !allows(mask(*literal), 256),
                "initial literal mask");
        literal->accept('a');
        literal->discard();
        require(allows(mask(*literal), 'a'), "discard did not restore matcher");
        consume(*literal, "ac");
        require(allows(mask(*literal), 256) && !allows(mask(*literal), 'a') &&
                    !allows(mask(*literal), 257),
                "completion must admit only EOS");
        literal->accept(256);
        literal->discard();
        require(allows(mask(*literal), 256), "EOS rollback");
        auto token_rule = compile(compiler, "root ::= Token(97) \"b\"", {}, {});
        consume(*token_rule, "ab");
        require(allows(mask(*token_rule), 256), "ordinary token reference did not complete");
        auto empty = compile(compiler, "root ::= \"\"", {}, {});
        require(allows(mask(*empty), 256) && !allows(mask(*empty), 'a'),
                "empty grammar must allow EOS");

        auto plain_a = compile(compiler, "root ::= \"a\"", {}, {});
        consume(*plain_a, "a");
        require(allows(mask(*plain_a), 256), "plain literal did not complete");
        auto embedded_nul = compile(compiler, "root ::= \"a\\0b\"", {}, {});
        consume(*embedded_nul, "a");
        require(allows(mask(*embedded_nul), 0) && !allows(mask(*embedded_nul), 256),
                "embedded NUL was truncated during grammar compilation or cache lookup");
        consume(*embedded_nul, std::string_view("\0b", 2));
        require(allows(mask(*embedded_nul), 256), "embedded NUL literal did not complete");

        auto unicode = compile(compiler,
                               "# recursive Unicode lists\nroot ::= \"[\" (item (\",\" "
                               "item)*)? \"]\"\nitem ::= [你界] | root",
                               {}, {});
        consume(*unicode, "[你,[界,你],[]]");
        require(allows(mask(*unicode), 256), "recursive Unicode completion");
        auto repeat = compile(compiler, "root ::= [a-c]{2,4} \"!\"?", {}, "ab");
        consume(*repeat, "c!");
        require(allows(mask(*repeat), 256), "continuation and bounded repetition");

        // Only the close token's identity ends the reasoning: its spelling in ordinary tokens is
        // reasoning, and the token must be followed by the separator.
        const infernix::text::ReasoningFraming framing{.close_token = 259, .separator = "\n\n"};
        auto thinking = compile(compiler, "root ::= \" answer\"", framing, {});
        consume(*thinking, "reason\n</think>\n\n answer");
        require(!allows(mask(*thinking), 256), "a spelled close ended the reasoning");
        require(allows(mask(*thinking), 258), "a spelled close token was not admitted as reasoning");
        thinking->accept(258);
        thinking->confirm();
        require(!allows(mask(*thinking), 256), "a token spelling the close ended the reasoning");
        require(allows(mask(*thinking), 259), "the close token was not admitted");
        thinking->accept(259);
        thinking->confirm();
        require(!allows(mask(*thinking), ' ') && !allows(mask(*thinking), 259) &&
                    !allows(mask(*thinking), 256),
                "the close token admitted content, a second close or EOS before its separator");
        consume(*thinking, "\n");
        require(allows(mask(*thinking), 260), "a token ending the separator was not admitted");
        thinking->accept(260);
        thinking->confirm();
        require(allows(mask(*thinking), 256), "thinking framing did not reach content completion");
        // A template with no separator (Qwen4's `</think>` + answer): the answer starts straight after the close.
        const infernix::text::ReasoningFraming bare{.close_token = 259, .separator = ""};
        auto bare_thinking = compile(compiler, "root ::= \" answer\"", bare, {});
        consume(*bare_thinking, "reason");
        bare_thinking->accept(259);
        bare_thinking->confirm();
        require(allows(mask(*bare_thinking), ' ') && !allows(mask(*bare_thinking), '\n') &&
                    !allows(mask(*bare_thinking), 259) && !allows(mask(*bare_thinking), 256),
                "with no separator the close token did not lead straight to the answer");
        consume(*bare_thinking, " answer");
        require(allows(mask(*bare_thinking), 256), "the bare framing did not reach content completion");

        for (const auto& source : {"bad grammar", "root ::= missing", "root ::= Token(256)",
                                   "root ::= Regex(\".*\")", "root[temperature=0.5] ::= \"a\""}) {
            bool rejected = false;
            try {
                (void)compile(compiler, source, {}, {});
            } catch (const std::exception&) { rejected = true; }
            require(rejected, "invalid grammar or special token reference accepted");
        }
        bool rejected = false;
        try {
            (void)compile(compiler, "root ::= \"abc\"", {}, "ax");
        } catch (const std::exception&) { rejected = true; }
        require(rejected, "invalid continuation accepted");
        std::vector<std::future<void>> concurrent;
        for (int i = 0; i < 8; ++i) {
            concurrent.push_back(std::async(std::launch::async, [&compiler] {
                auto session = compile(compiler, "root ::= \"independent\"", {}, {});
                consume(*session, "independent");
                require(allows(mask(*session), 256),
                        "shared compilation shared mutable matcher state");
            }));
        }
        for (auto& task : concurrent) { task.get(); }
        infernix::text::GrammarCompiler limited({"a", ""}, {1}, 1024 * 1024);
        auto dead = compile(limited, "root ::= \"ab\"", {}, {});
        std::vector<std::uint32_t> dead_words(2 * dead->mask_words());
        require(dead->masks(std::array<std::int32_t, 1>{0}, dead_words) == 2,
                "reachable dead end was not assigned to its prediction position");
        require(allows(mask(*dead), 0), "dead lookahead damaged accepted state");
        std::cout << "grammar: literals, recursion, Unicode, repetition, EOS, transactions, "
                     "framing passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
