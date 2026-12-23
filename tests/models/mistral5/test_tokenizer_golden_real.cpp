// The Mistral 5 tokenizer (text/tokenizer.cpp's Tekken pipeline: tekken.json, no normalizer, the hand-written tekken
// Split, whole pieces first, byte-pair merges by joined rank) against mistral-common's Tekkenizer on the real
// tekken.json. The golden ids come from generate_tokenizer_golden.py (tests/fixtures/mistral5/tokenizer_golden.json).
// Besides the golden cases, every ordinary token's decoded bytes are checked against tekken.json's base64 (decoded
// here independently), every special token decodes to its name and is skipped on request, the single bytes encode
// to their byte tokens, and EOS is the default stop.
//
//   INFERNIX_TEST_MISTRAL5_TEKKEN            the checkpoint's tekken.json
//   INFERNIX_TEST_MISTRAL5_TOKENIZER_GOLDEN  optional: another golden of the same tekken.json (the generator's
//                                            --sweep) in place of the fixture
//
// The golden belongs to one tekken.json (its byte count is recorded); another file skips.

#include "infernix/types/basic.h"
#include "distribution.h"
#include "real_test_env.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::json;

std::string read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("cannot open " + path.string()); }
    std::ostringstream contents;
    contents << file.rdbuf();
    return contents.str();
}

// RFC 4648 base64, decoded through a lookup table (independent of the tokenizer's own decoder).
std::string base64_bytes(const std::string& encoded) {
    std::array<int, 256> table{};
    table.fill(-1);
    const std::string alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (std::size_t i = 0; i < alphabet.size(); ++i) { table[static_cast<unsigned char>(alphabet[i])] = static_cast<int>(i); }
    std::string out;
    std::uint32_t buffer = 0;
    int bits             = 0;
    for (const char c : encoded) {
        if (c == '=') { break; }
        const int value = table[static_cast<unsigned char>(c)];
        if (value < 0) { throw std::runtime_error("bad base64 in tekken.json"); }
        buffer = (buffer << 6U) | static_cast<std::uint32_t>(value);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((buffer >> bits) & 0xffU));
        }
    }
    return out;
}

} // namespace

int main() {
    const char* tekken_path = ::infernix::test::test_env("INFERNIX_TEST_MISTRAL5_TEKKEN");
    if (tekken_path == nullptr || *tekken_path == '\0') {
        std::cout << "skip: INFERNIX_TEST_MISTRAL5_TEKKEN is not set\n";
        return 77;
    }
    try {
        const std::string tekken_json = read_file(tekken_path);
        const char* override_path     = ::infernix::test::test_env("INFERNIX_TEST_MISTRAL5_TOKENIZER_GOLDEN");
        const std::filesystem::path golden_path =
            override_path != nullptr && *override_path != '\0'
                ? std::filesystem::path(override_path)
                : std::filesystem::path(INFERNIX_SOURCE_DIR) / "tests" / "fixtures" / "mistral5" / "tokenizer_golden.json";
        const Json golden = Json::parse(read_file(golden_path));
        if (golden.at("tekken_json_bytes").get<std::size_t>() != tekken_json.size()) {
            std::cout << "skip: the tekken.json is not the one the golden ids were made with\n";
            return 77;
        }
        const auto start = std::chrono::steady_clock::now();
        const infernix::text::Tokenizer tokenizer(
            {.tokenizer_json = tekken_json, .pipeline = infernix::text::TokenizerPipeline::Tekken});
        const double load_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        int failures = 0;
        const auto fail = [&](const std::string& message) {
            if (++failures <= 20) { std::cerr << "FAIL: " << message << '\n'; }
        };

        // The vocabulary: every ordinary token's bytes, every special token's name, the single bytes, EOS.
        const Json tekken      = Json::parse(tekken_json);
        const int specials     = tekken.at("config").at("default_num_special_tokens").get<int>();
        const int vocab_size   = tekken.at("config").at("default_vocab_size").get<int>();
        const Json& vocab      = tekken.at("vocab");
        if (tokenizer.vocab_size() != static_cast<std::size_t>(vocab_size)) { fail("vocabulary size differs"); }
        for (int rank = 0; rank < vocab_size - specials; ++rank) {
            const std::string expected = base64_bytes(vocab.at(static_cast<std::size_t>(rank)).at("token_bytes"));
            const int id               = specials + rank;
            if (tokenizer.decode_token_bytes(id) != expected || tokenizer.is_special_token(id)) {
                fail("ordinary token " + std::to_string(id) + " decodes to other bytes or is marked special");
            }
        }
        for (const Json& special : tekken.at("special_tokens")) {
            const int id           = special.at("rank").get<int>();
            const std::string name = special.at("token_str").get<std::string>();
            const std::vector<int> ids{id};
            if (!tokenizer.is_special_token(id) || tokenizer.decode(ids) != name ||
                !tokenizer.decode(ids, {.skip_special_tokens = true}).empty()) {
                fail("special token " + std::to_string(id) + " (" + name + ") decodes wrongly");
            }
        }
        for (int byte = 0; byte < 128; ++byte) {
            const std::vector<int> ids = tokenizer.encode(std::string(1, static_cast<char>(byte)));
            if (ids != std::vector<int>{specials + byte}) { fail("byte " + std::to_string(byte) + " encodes wrongly"); }
        }
        if (tokenizer.default_stop_token_ids() != std::vector<int>{2}) { fail("the default stop is not </s> (2)"); }

        // The vocabulary fingerprint a token ranking binds to (tools/freq_corpus/bind_ranking.py), as the perplexity
        // tool computes it over Engine::detokenize_bytes of each id (Mistral 5's frontend: decode_bytes), against
        // mistral-common's spelling of every id (the golden's).
        const std::string fingerprint = infernix::perplexity::vocabulary_fingerprint(
            tokenizer.vocab_size(), [&](infernix::TokenId id) {
                const int one = static_cast<int>(id);
                return tokenizer.decode_bytes(std::span<const int>(&one, 1));
            });
        if (fingerprint != golden.at("vocabulary_fingerprint").get<std::string>()) {
            fail("vocabulary fingerprint " + fingerprint + " differs from mistral-common's " +
                 golden.at("vocabulary_fingerprint").get<std::string>());
        }

        // The golden cases: ids, and the decode back to the text.
        std::size_t compared = 0;
        for (const Json& item : golden.at("cases")) {
            const std::string text          = item.at("text").get<std::string>();
            const std::vector<int> expected = item.at("ids").get<std::vector<int>>();
            const std::vector<int> actual   = tokenizer.encode(text);
            ++compared;
            const bool round_trip = tokenizer.decode(actual) == text;
            if (actual == expected && round_trip) { continue; }
            fail(std::string(actual == expected ? "decode differs" : "ids differ") + " for " + Json(text).dump() +
                 "\n  expected " + Json(expected).dump() + "\n  actual   " + Json(actual).dump());
        }
        std::cout << compared << " strings compared, " << vocab_size << " tokens checked, " << failures
                  << " failures; tekken.json loaded in " << load_ms << " ms\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
