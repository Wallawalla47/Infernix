// text::Tokenizer: added-token matching (leftmost-longest, as Hugging Face tokenizers 0.22.2), vocabulary overlays,
// and the prompt-cache boundaries around an NFC composition seam (RX-284, RX-285, RX-286).

#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using infernix::text::BoundaryEncodedText;
using infernix::text::Tokenizer;
using Json = nlohmann::json;

int failures = 0;

void expect(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

// GPT-2's byte-to-character table, so the vocabulary below holds one token per byte (ids 0..255).
std::string utf8(int codepoint) {
    std::string out;
    if (codepoint < 0x80) {
        out.push_back(static_cast<char>(codepoint));
    } else {
        out.push_back(static_cast<char>(0xC0 | (codepoint >> 6)));
        out.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
    }
    return out;
}

Json byte_vocab() {
    Json vocab = Json::object();
    int extra  = 0;
    for (int byte = 0; byte < 256; ++byte) {
        const bool printable =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        vocab[utf8(printable ? byte : 256 + extra++)] = byte;
    }
    return vocab;
}

Json added(int id, const std::string& content, bool special = true) {
    return {{"id", id},          {"content", content},    {"single_word", false}, {"lstrip", false},
            {"rstrip", false},   {"normalized", false},   {"special", special}};
}

Tokenizer make(const Json& vocab, const Json& added_tokens, const Json& decoder = Json::object(),
               const Json& merges = Json::array(), std::size_t span_cache_bytes = std::size_t{32} << 20U) {
    const std::string tokenizer_json =
        Json{{"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", merges}}},
             {"added_tokens", added_tokens}}
            .dump();
    const std::string config_json = Json{{"added_tokens_decoder", decoder}}.dump();
    return Tokenizer({.tokenizer_json         = tokenizer_json,
                      .tokenizer_config_json  = config_json,
                      .generation_config_json = R"({"eos_token_id":0})",
                      .span_cache_bytes       = span_cache_bytes});
}

bool rejected(const Json& vocab, const Json& added_tokens, const Json& decoder = Json::object()) {
    try {
        (void)make(vocab, added_tokens, decoder);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void test_longest_added_token() {
    // The shorter token has the lower ID; the reference matcher takes the longer one at the same start.
    const Tokenizer tokenizer =
        make(byte_vocab(), Json::array({added(256, "<x"), added(257, "<x>"), added(258, "<y>")}));
    expect(tokenizer.encode("<x>") == std::vector<int>{257}, "longer added token lost to the lower ID");
    expect(tokenizer.encode("a<x><y><x") == (std::vector<int>{97, 257, 258, 256}),
           "leftmost-longest differs from the reference on mixed matches");
    // A candidate that overlaps a literal span is not eligible; the shorter one still is.
    const std::array<infernix::text::ByteSpan, 1> literal{{{2, 3}}};
    expect(tokenizer.encode_with_boundaries("<x>", {}, {}, literal).input_ids ==
               (std::vector<int>{256, '>'}),
           "a longer added token overlapping a literal span was matched");
}

void test_vocabulary_overlay() {
    // The same synthetic vocabulary as tests/convert/test_resources.py.
    const Json vocab = {{"a", 0}, {"b", 1}, {"c", 2}};
    const Tokenizer overlay = make(vocab, Json::array({added(1, "b")}));
    expect(overlay.is_special_token(1) && !overlay.is_special_token(0),
           "an exact overlay did not mark the vocabulary entry special");
    const Tokenizer decoder_overlay =
        make(vocab, Json::array(),
             Json{{"2", {{"content", "c"}, {"single_word", false}, {"lstrip", false},
                         {"rstrip", false}, {"normalized", false}, {"special", true}}}});
    expect(decoder_overlay.is_special_token(2), "an added_tokens_decoder overlay was not applied");
    expect(rejected(vocab, Json::array({added(1, "c")})), "an added token took another entry's ID");
    expect(rejected(vocab, Json::array({added(3, "b")})), "an added token repeated a vocabulary spelling");
    expect(rejected(vocab, Json::array({added(1, "b"), added(1, "b")})), "a duplicate added ID was accepted");
}

void test_seam_keeps_unrelated_boundaries() {
    const Tokenizer tokenizer = make(byte_vocab(), Json::array());
    // "Title. e" + COMBINING ACUTE + "x": NFC composes the acute into the e.
    const std::string text = "Title. e\xCC\x81x";
    const std::array<std::size_t, 2> plain{6, 10};
    const std::array<std::size_t, 3> seam{6, 8, 10};
    const BoundaryEncodedText before = tokenizer.encode_with_boundaries(text, plain);
    const BoundaryEncodedText after  = tokenizer.encode_with_boundaries(text, seam);
    expect(after.input_ids == tokenizer.encode(text) && before.input_ids == after.input_ids,
           "a requested seam changed the encoded IDs");
    expect(before.boundaries[0].exact_frontier == 6 && before.boundaries[1].exact_frontier == 9,
           "the fixture's own boundaries are not the expected frontiers");
    expect(!after.boundaries[1].exact_frontier, "a marker inside a composition has an exact frontier");
    for (const std::size_t pair : {std::size_t{0}, std::size_t{1}}) {
        const auto& want = before.boundaries[pair];
        const auto& got  = after.boundaries[pair == 0 ? 0 : 2];
        expect(got.exact_frontier == want.exact_frontier && got.stable_frontier == want.stable_frontier,
               "a marker outside the composition window changed with an unrelated seam");
    }
    expect(after.boundaries[1].stable_frontier <= after.boundaries[2].stable_frontier,
           "the seam's stable frontier exceeds a later boundary's");
}

// A capped encode that consumes the whole input maps its boundaries like an uncapped one (RX-416); one that omits
// a token leaves the boundaries past the cut unavailable.
void test_cap_at_input_end() {
    const Tokenizer tokenizer = make(byte_vocab(), Json::array({added(256, "<m>")}));
    const auto capped = [&](const std::string& text, const std::vector<std::size_t>& marks, std::size_t cap) {
        return tokenizer.encode_with_boundaries(text, marks, {.max_tokens = cap});
    };
    const auto same = [](const BoundaryEncodedText& a, const BoundaryEncodedText& b) {
        if (a.input_ids != b.input_ids || a.boundaries.size() != b.boundaries.size()) { return false; }
        for (std::size_t i = 0; i < a.boundaries.size(); ++i) {
            if (a.boundaries[i].exact_frontier != b.boundaries[i].exact_frontier ||
                a.boundaries[i].stable_frontier != b.boundaries[i].stable_frontier) {
                return false;
            }
        }
        return true;
    };
    // Ordinary token, added token, and an NFC composition (e + combining acute is two tokens after NFC).
    const std::string ordinary = "x";
    const std::string added_text = "<m>";
    const std::string composed   = "e\xCC\x81";
    const std::vector<std::size_t> marks_ordinary{0, 1};
    const std::vector<std::size_t> marks_added{0, 3};
    const std::vector<std::size_t> marks_composed{1, 3};
    const BoundaryEncodedText ref_ordinary = capped(ordinary, marks_ordinary, 100);
    const BoundaryEncodedText ref_added    = capped(added_text, marks_added, 100);
    const BoundaryEncodedText ref_composed = capped(composed, marks_composed, 100);
    expect(ref_ordinary.boundaries[1].exact_frontier == 1 && ref_added.boundaries[1].exact_frontier == 1 &&
               ref_composed.boundaries[1].exact_frontier == 2,
           "the uncapped fixtures do not map their end markers");
    expect(same(capped(ordinary, marks_ordinary, 1), ref_ordinary),
           "an ordinary token capped exactly at the input's end lost its boundaries");
    expect(same(capped(added_text, marks_added, 1), ref_added),
           "an added token capped exactly at the input's end lost its boundaries");
    expect(same(capped(composed, marks_composed, 2), ref_composed),
           "a normalized text capped exactly at the input's end lost its boundaries");
    // One token past the cap: the ids are cut and no boundary claims a frontier beyond them.
    const BoundaryEncodedText cut_ordinary = capped("xy", {2}, 1);
    expect(cut_ordinary.input_ids == std::vector<int>{'x'} && !cut_ordinary.boundaries[0].exact_frontier,
           "an ordinary encode cut before its end reported an exact end frontier");
    const BoundaryEncodedText cut_added = capped("<m>x", {4}, 1);
    expect(cut_added.input_ids == std::vector<int>{256} && !cut_added.boundaries[0].exact_frontier,
           "an added-token encode cut before its end reported an exact end frontier");
    const BoundaryEncodedText cut_composed = capped(composed, marks_composed, 1);
    expect(cut_composed.input_ids.size() == 1 && !cut_composed.boundaries[1].exact_frontier,
           "a normalized encode cut before its end reported an exact end frontier");
    // An ordinary span that fills the cap exactly, followed by added or ordinary tokens (RX-475): the cap is an
    // upper bound, and a boundary inside the omitted part claims no frontier.
    for (const std::string text : std::vector<std::string>{"x<m>", "x<m>y", "x<m><m>"}) {
        const BoundaryEncodedText over = capped(text, {1, text.size()}, 1);
        expect(over.input_ids == std::vector<int>{'x'},
               "a capped encode exceeded its cap after an ordinary span filled it: " + text);
        expect(over.boundaries[0].exact_frontier == 1 && !over.boundaries[1].exact_frontier,
               "the boundaries of a capped encode followed an omitted added token: " + text);
    }
    expect(capped("xy<m>z", {}, 2).input_ids == (std::vector<int>{'x', 'y'}),
           "a capped encode with a later added token exceeded its cap");
}

// DR-2026-12-16 (RX-548, DR-321, RX-646, DR-596): boundaries at a cap, inside a multibyte character, and an overlay.
void test_cap_and_interior_boundaries() {
    const Tokenizer tokenizer = make(byte_vocab(), Json::array({added(256, "<m>")}));
    // RX-548: the end of the retained added token is mapped; a marker in the omitted text is not.
    const BoundaryEncodedText retained = tokenizer.encode_with_boundaries("<m>x", std::vector<std::size_t>{3}, {.max_tokens = 1});
    expect(retained.input_ids == std::vector<int>{256} && retained.boundaries[0].exact_frontier == 1 &&
               retained.boundaries[0].stable_frontier == 1,
           "a capped encode lost the boundary at the end of its last added token");
    const BoundaryEncodedText omitted = tokenizer.encode_with_boundaries("<m>x", std::vector<std::size_t>{3, 4}, {.max_tokens = 1});
    expect(omitted.boundaries[0].exact_frontier == 1 && !omitted.boundaries[1].exact_frontier &&
               omitted.boundaries[1].stable_frontier == 0,
           "a capped encode mapped a marker in omitted text");
    // DR-321: markers inside the retained prefix of a capped ordinary text keep their frontiers.
    const BoundaryEncodedText prefix = tokenizer.encode_with_boundaries("x y", std::vector<std::size_t>{0, 1, 3}, {.max_tokens = 1});
    expect(prefix.input_ids == std::vector<int>{'x'} && prefix.boundaries[0].exact_frontier == 0 &&
               prefix.boundaries[1].exact_frontier == 1 && !prefix.boundaries[2].exact_frontier &&
               prefix.boundaries[2].stable_frontier == 0,
           "a capped ordinary text lost the markers of its retained prefix");
    // RX-646: a marker inside a valid multibyte character is resolved without an exact frontier.
    const BoundaryEncodedText inside = tokenizer.encode_with_boundaries("a\xC3\xA9z", std::vector<std::size_t>{2});
    expect(!inside.boundaries[0].exact_frontier, "a marker inside a multibyte character claimed an exact frontier");
    const BoundaryEncodedText edges = tokenizer.encode_with_boundaries("\xC3\xA9", std::vector<std::size_t>{0, 1, 2});
    expect(edges.boundaries[0].exact_frontier == 0 && !edges.boundaries[1].exact_frontier &&
               edges.boundaries[2].exact_frontier == edges.input_ids.size(),
           "markers around a multibyte character were mishandled");
}

// DR-596: an overlay of the byte-level space entry still decodes as a space.
void test_overlay_decoding() {
    const Tokenizer overlay = make(byte_vocab(), Json::array({added(32, utf8(0x120), false)}));
    const std::array<int, 1> space{32};
    expect(overlay.decode_bytes(space) == " ", "an overlay changed the decoding of its vocabulary entry");
}

} // namespace

// The span cache changes no result: ids and boundaries equal a tokenizer's without one, on texts that repeat and edit
// earlier ones, at every cap, whatever the entries hold (ends recorded or not) and while a small budget evicts.
void test_span_cache() {
    Json vocab = byte_vocab();
    vocab["ab"] = 300;
    vocab["abc"] = 301;
    vocab["de"] = 302;
    vocab["\xC4\xA0" "a"] = 303; // " a"
    const Json merges = Json::array({"a b", "ab c", "d e", "\xC4\xA0 a"});
    const Json tokens = Json::array({added(256, "<m>"), added(257, "<e>")});
    const Tokenizer cold  = make(vocab, tokens, Json::object(), merges, 0);
    const Tokenizer warm  = make(vocab, tokens, Json::object(), merges, std::size_t{1} << 20U);
    const Tokenizer tight = make(vocab, tokens, Json::object(), merges, 4096);

    std::uint64_t state = 7;
    const auto below    = [&](std::size_t bound) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::size_t>((state >> 33U) % bound);
    };
    const std::array<std::string, 12> pieces{"abc", " abab", "de", " a", "\n\n", "  ", "7", "e\xCC\x81", "\xC3\xA9", ", ", "x", "<m"};
    const auto body = [&] {
        std::string out;
        for (std::size_t n = below(90); n > 0; --n) { out += pieces[below(pieces.size())]; }
        return out;
    };
    std::vector<std::string> messages;
    for (int i = 0; i < 6; ++i) { messages.push_back(body()); }
    const auto same = [](const BoundaryEncodedText& a, const BoundaryEncodedText& b) {
        if (a.input_ids != b.input_ids || a.boundaries.size() != b.boundaries.size()) { return false; }
        for (std::size_t i = 0; i < a.boundaries.size(); ++i) {
            if (a.boundaries[i].exact_frontier != b.boundaries[i].exact_frontier ||
                a.boundaries[i].stable_frontier != b.boundaries[i].stable_frontier) {
                return false;
            }
        }
        return true;
    };
    // A text's frontiers count from its first token, so tokens before the added token ahead of it shift each by their
    // number: both tokenizers above would agree on frontiers that forgot them.
    const std::string ahead   = "<m>" + messages[0] + "<e>";
    const std::size_t shifted = cold.encode_with_boundaries(ahead, {}, {}, {}).input_ids.size();
    int unshifted             = 0;
    for (int i = 0; i < 200; ++i) {
        const std::string text = body() + "abc";
        const std::array<std::size_t, 2> alone{below(text.size()), text.size() - 1};
        const std::array<std::size_t, 2> after{ahead.size() + alone[0], ahead.size() + alone[1]};
        const BoundaryEncodedText want = cold.encode_with_boundaries(text, alone, {}, {});
        for (const Tokenizer* tokenizer : {&cold, &warm}) {
            const BoundaryEncodedText got = tokenizer->encode_with_boundaries(ahead + text, after, {}, {});
            for (std::size_t mark = 0; mark < alone.size(); ++mark) {
                const auto& a = want.boundaries[mark];
                const auto& b = got.boundaries[mark];
                if (b.stable_frontier != a.stable_frontier + shifted ||
                    b.exact_frontier.has_value() != a.exact_frontier.has_value() ||
                    (a.exact_frontier && *b.exact_frontier != *a.exact_frontier + shifted)) {
                    ++unshifted;
                }
            }
        }
    }
    expect(unshifted == 0, std::to_string(unshifted) + " frontiers did not move with the tokens before their text");

    int differ = 0;
    for (int turn = 0; turn < 400; ++turn) {
        if (below(3) == 0) { messages[below(messages.size())] = body(); }
        if (messages.size() < 14 && below(4) == 0) { messages.push_back(body()); }
        std::string text;
        std::vector<infernix::text::ByteSpan> literals;
        std::vector<std::size_t> marks;
        for (const std::string& message : messages) {
            text += "<m>";
            marks.push_back(text.size());
            const std::size_t begin = text.size();
            text += message;
            if (below(5) == 0) {
                text += "<e>literal<m>";
                literals.push_back({begin, text.size()});
            }
            if (below(3) == 0 && !message.empty()) { marks.push_back(begin + below(message.size())); }
            text += "<e>";
        }
        std::size_t cap = std::numeric_limits<std::size_t>::max();
        if (below(3) == 0) { cap = 1 + below(cold.encode_with_boundaries(text, {}, {}, literals).input_ids.size() + 2); }
        const BoundaryEncodedText want = cold.encode_with_boundaries(text, marks, {.max_tokens = cap}, literals);
        for (const Tokenizer* tokenizer : {&warm, &tight}) {
            if (!same(want, tokenizer->encode_with_boundaries(text, marks, {.max_tokens = cap}, literals))) { ++differ; }
        }
    }
    expect(differ == 0, "a tokenizer with a span cache encoded " + std::to_string(differ) + " texts differently");
    expect(cold.span_cache_stats().hits == 0 && cold.span_cache_stats().entries == 0, "a disabled span cache holds entries");
    const auto hot = warm.span_cache_stats();
    expect(hot.hits > hot.misses, "repeated messages did not come from the span cache");
    const auto small = tight.span_cache_stats();
    expect(small.bytes <= 4096 && small.entries > 0, "the span cache passed its budget");
}

int main() {
    for (void (*test)() : {test_longest_added_token, test_vocabulary_overlay, test_seam_keeps_unrelated_boundaries,
                           test_cap_at_input_end, test_cap_and_interior_boundaries, test_overlay_decoding, test_span_cache}) {
        try {
            test();
        } catch (const std::exception& error) {
            std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
            ++failures;
        }
    }
    return failures == 0 ? 0 : 1;
}
