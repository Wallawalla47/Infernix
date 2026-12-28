// The table of merged words (tokenizer.cpp, BpeWordMemo): a long text, whose repeated words come from it, has the ids and the boundaries
// of the same text encoded in pieces too short to use it, for words of every length, many that share a place, and at the token limit.
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using infernix::text::Tokenizer;
using Json = nlohmann::json;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

std::string shown(int byte) { // GPT-2's character for a byte
    static const std::vector<int> table = [] {
        std::vector<int> t(256);
        for (int b = 0, extra = 0; b < 256; ++b) { t[b] = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174 ? b : 256 + extra++; }
        return t;
    }();
    const int c = table[byte];
    if (c < 0x80) { return {static_cast<char>(c)}; }
    return {static_cast<char>(0xC0 | (c >> 6)), static_cast<char>(0x80 | (c & 0x3F))};
}

// 256 bytes and merges learnt from the words themselves, so that words end in one token or in several.
Tokenizer make() {
    Json vocab = Json::object(), merges = Json::array();
    for (int b = 0; b < 256; ++b) { vocab[shown(b)] = b; }
    std::vector<std::string> pieces;
    for (int b = 0; b < 256; ++b) { pieces.push_back(shown(b)); }
    std::mt19937 random(12);
    const auto letter = [&] { return static_cast<std::size_t>(random() % 5 == 0 ? ' ' : 'a' + random() % 12); };
    for (int i = 0; i < 900; ++i) {
        const std::string left = i % 3 == 0 || pieces.size() == 256 ? pieces[letter()] : pieces[256 + random() % (pieces.size() - 256)], right = pieces[letter()];
        if (right == pieces[' '] || vocab.contains(left + right)) { continue; }
        vocab[left + right] = static_cast<int>(pieces.size());
        merges.push_back(left + " " + right);
        pieces.push_back(left + right);
    }
    return Tokenizer({.tokenizer_json         = Json{{"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", merges}}}, {"added_tokens", Json::array()}}.dump(),
                      .tokenizer_config_json  = R"({"added_tokens_decoder":{}})",
                      .generation_config_json = R"({"eos_token_id":0})",
                      .span_cache_bytes       = 0});
}

} // namespace

int main() {
    const Tokenizer tokenizer = make();
    std::mt19937 random(8);
    std::vector<std::string> words;
    for (int i = 0; i < 9000; ++i) { // more than the table has places
        std::string word(1 + random() % (i % 7 == 0 ? 24 : 9), 'a');
        for (char& c : word) { c = static_cast<char>('a' + random() % 12); }
        words.push_back(word);
    }
    std::string text;
    std::vector<int> expected;
    for (int i = 0; i < 60000; ++i) {
        const std::string piece = " " + words[random() % (i % 2 == 0 ? 40 : words.size())]; // a word of its own: too short for the table
        text += piece;
        const auto ids = tokenizer.encode(piece);
        expected.insert(expected.end(), ids.begin(), ids.end());
    }
    const auto begin = std::chrono::steady_clock::now();
    const auto ids   = tokenizer.encode(text);
    const double ms  = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    check(ids == expected, "a long text's ids are its words' own");
    std::cout << text.size() << " bytes, " << ids.size() << " tokens in " << ms << " ms\n";
    if (failures == 0) { std::cout << "tokenizer words: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
