// The Qwen4 tokenizer (text/tokenizer.cpp's Qwen4 pipeline: no normalizer, Qwen's Split pattern, a word that is itself a
// token emitted whole) against Qwen4's reference, tiktoken over the release's tiktoken.model, on the real resources. The
// golden ids come from generate_qwen4_tokenizer_golden.py (tests/fixtures/qwen4/qwen4_tokenizer_golden.json): the
// shared adversarial corpus plus text NFC would recompose, words that are tokens, and protocol strings inside data.
// Data text never becomes an added token in Qwen4's encoding, so the ids are compared with added-token parsing off.
// Every case also decodes back to its text.
//
//   INFERNIX_TEST_QWEN4_TOKENIZER_DIR   a directory holding tokenizer.json, tokenizer_config.json and
//                                       generation_config.json (the generator writes it from an artifact)
//
// The golden belongs to one tokenizer.json (its byte count is recorded); another tokenizer skips.

#include "real_test_env.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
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

} // namespace

int main() {
    const char* directory = ::infernix::test::test_env("INFERNIX_TEST_QWEN4_TOKENIZER_DIR");
    if (directory == nullptr || *directory == '\0') {
        std::cout << "skip: INFERNIX_TEST_QWEN4_TOKENIZER_DIR is not set\n";
        return 77;
    }
    try {
        const std::filesystem::path root(directory);
        const std::string tokenizer_json   = read_file(root / "tokenizer.json");
        const std::string tokenizer_config = read_file(root / "tokenizer_config.json");
        const std::string generation       = read_file(root / "generation_config.json");
        const Json golden = Json::parse(read_file(std::filesystem::path(INFERNIX_SOURCE_DIR) / "tests" / "fixtures" /
                                                  "qwen4" / "qwen4_tokenizer_golden.json"));
        if (golden.at("tokenizer_json_bytes").get<std::size_t>() != tokenizer_json.size()) {
            std::cout << "skip: the tokenizer.json is not the one the golden ids were made with\n";
            return 77;
        }
        const auto pipeline = infernix::text::qwen_tokenizer_pipeline(tokenizer_json); // as the frontend's described_qwen
        if (pipeline != infernix::text::TokenizerPipeline::Qwen4) {
            std::cerr << "FAIL: Qwen4's tokenizer.json (ignore_merges) did not select the Qwen4 pipeline\n";
            return 1;
        }
        const infernix::text::Tokenizer tokenizer({.tokenizer_json         = tokenizer_json,
                                                   .tokenizer_config_json  = tokenizer_config,
                                                   .generation_config_json = generation,
                                                   .pipeline               = pipeline});
        if (!golden.at("cases").is_array() || golden.at("cases").empty()) {
            std::cerr << "FAIL: the tokenizer golden holds no cases\n";
            return 1;
        }
        int failures         = 0;
        std::size_t compared = 0;
        for (const Json& item : golden.at("cases")) {
            const std::string text          = item.at("text").get<std::string>();
            const std::vector<int> expected = item.at("ids").get<std::vector<int>>();
            const std::vector<int> actual   = tokenizer.encode(text, {.parse_added_tokens = false});
            ++compared;
            const bool round_trip = tokenizer.decode(actual) == text;
            if (actual == expected && round_trip) { continue; }
            if (++failures <= 20) {
                std::cerr << "FAIL: " << (actual == expected ? "decode differs" : "ids differ") << " for "
                          << Json(text).dump() << "\n  expected " << Json(expected).dump() << "\n  actual   "
                          << Json(actual).dump() << '\n';
            }
        }
        std::cout << compared << " strings compared, " << failures << " differ\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
