#include "text/tokenizer.h"

#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace infernix::text {
namespace {

using Json    = nlohmann::json;
namespace uni = infernix::text::unicode_internal;

constexpr std::int64_t kMaxTokenId = 1'000'000;

constexpr std::string_view kQwenSplitPattern =
    R"qwen((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)qwen";

constexpr std::string_view kInklingSplitPattern =
    R"ink([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)ink";

// tekken.json v15's config.pattern (tiktoken's pat_str), which load_tekken requires verbatim.
constexpr std::string_view kTekkenSplitPattern =
    R"tek([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)tek";

const char* pipeline_name(TokenizerPipeline pipeline) {
    switch (pipeline) {
    case TokenizerPipeline::Qwen: return "Qwen";
    case TokenizerPipeline::Qwen4: return "Qwen4";
    case TokenizerPipeline::Inkling: return "Inkling";
    case TokenizerPipeline::Tekken: return "Tekken";
    case TokenizerPipeline::MuseGlimmer: return "Muse Glimmer";
    }
    return "unknown";
}

void validate_pipeline(const Json& root, const Json& model, TokenizerPipeline pipeline) {
    // Qwen and Qwen4 share the Split pattern; Qwen alone normalizes (NFC) and merges every word.
    const bool qwen       = pipeline == TokenizerPipeline::Qwen;
    const bool qwen_split = qwen || pipeline == TokenizerPipeline::Qwen4;
    const auto require = [pipeline](bool valid, const char* field) {
        if (!valid) {
            throw std::invalid_argument(std::string("tokenizer.json ") + field + " is not supported by the " +
                                        pipeline_name(pipeline) + " tokenizer");
        }
    };
    const auto type = [](const Json& value, const char* name) {
        return value.is_object() && value.contains("type") && value["type"] == name;
    };
    // Omitted pipeline descriptions use the architecture's fixed tokenizer semantics.
    // An explicit description must agree with the implemented transformations.
    if (root.contains("normalizer")) {
        require(qwen ? type(root["normalizer"], "NFC") : root["normalizer"].is_null(), "normalizer");
    }
    const std::string_view split_pattern = qwen_split ? kQwenSplitPattern : kInklingSplitPattern;
    if (root.contains("pre_tokenizer")) {
        const auto& pre = root["pre_tokenizer"];
        require(type(pre, "Sequence") && pre.contains("pretokenizers") &&
                    pre["pretokenizers"].is_array() && pre["pretokenizers"].size() == 2,
                "pre_tokenizer");
        const auto& split = pre["pretokenizers"][0];
        const auto& bytes = pre["pretokenizers"][1];
        require(type(split, "Split") && split.contains("pattern") && split["pattern"].is_object() &&
                    split["pattern"].value("Regex", std::string{}) == split_pattern &&
                    split.value("behavior", std::string{}) == "Isolated" &&
                    split.value("invert", Json(false)) == false,
                "pre_tokenizer.Split");
        require(type(bytes, "ByteLevel") && bytes.value("add_prefix_space", Json(true)) == false &&
                    bytes.value("use_regex", Json(true)) == false,
                "pre_tokenizer.ByteLevel");
    }
    if (root.contains("decoder")) { require(type(root["decoder"], "ByteLevel"), "decoder"); }
    if (pipeline == TokenizerPipeline::MuseGlimmer) {
        // Validate the exact release postprocessor rather than pretending it is ByteLevel.
        // The chat template/explicit raw ids own BOS; the common BPE does not apply it.
        static const Json post = Json::parse(R"muse({"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<|begin_of_text|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"SpecialToken":{"id":"<|begin_of_text|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|begin_of_text|>","type_id":1}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"<|begin_of_text|>":{"id":"<|begin_of_text|>","ids":[200000],"tokens":["<|begin_of_text|>"]}}})muse");
        require(root.contains("post_processor") && root["post_processor"] == post, "post_processor.TemplateProcessing");
    } else if (root.contains("post_processor") && !root["post_processor"].is_null()) {
        require(type(root["post_processor"], "ByteLevel"), "post_processor");
    }
    if (model.contains("dropout") && !model["dropout"].is_null()) {
        require(model["dropout"].is_number() && model["dropout"] == 0, "model.dropout");
    }
    for (const char* field : {"continuing_subword_prefix", "end_of_word_suffix"}) {
        require(!model.contains(field) || model[field].is_null() || model[field] == "", field);
    }
    require(model.value("byte_fallback", Json(false)) == false, "model.byte_fallback");
    // Each pipeline's own BPE: Qwen merges every word, Qwen4 and Inkling emit a word that is itself a token whole.
    require(model.value("ignore_merges", Json(!qwen)) == Json(!qwen), "model.ignore_merges");
}

} // namespace

static TokenizerPipeline described_qwen_pipeline(const Json& root) {
    const bool whole_words = root.is_object() && root.contains("model") && root["model"].is_object() &&
                             root["model"].value("ignore_merges", Json(false)) == Json(true);
    return whole_words ? TokenizerPipeline::Qwen4 : TokenizerPipeline::Qwen;
}

TokenizerPipeline qwen_tokenizer_pipeline(std::string_view tokenizer_json) {
    Json root;
    try {
        root = Json::parse(tokenizer_json);
    } catch (const nlohmann::json::exception& ex) {
        throw std::invalid_argument(std::string("malformed tokenizer.json: ") + ex.what());
    }
    return described_qwen_pipeline(root);
}

namespace {

struct VocabMetadata {
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_set<int> occupied_ids;
};

Json read_json_asset(std::string_view contents, std::string_view label) {
    try {
        return Json::parse(contents);
    } catch (const nlohmann::json::exception& ex) {
        throw std::invalid_argument("malformed " + std::string(label) + ": " + ex.what());
    }
}

const Json& require_object_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field)) {
        throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                    std::string(label));
    }
    const Json& value = object.at(field);
    if (!value.is_object()) {
        throw std::invalid_argument("field " + std::string(field) + " must be object in " +
                                    std::string(label));
    }
    return value;
}

const Json& require_array_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field)) {
        throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                    std::string(label));
    }
    const Json& value = object.at(field);
    if (!value.is_array()) {
        throw std::invalid_argument("field " + std::string(field) + " must be array in " +
                                    std::string(label));
    }
    return value;
}

int parse_token_id(const Json& value, const char* field, std::string_view label) {
    if (!value.is_number_integer()) {
        throw std::invalid_argument("field " + std::string(field) + " must be integer in " +
                                    std::string(label));
    }
    if (value.is_number_unsigned()) {
        const std::uint64_t id = value.get<std::uint64_t>();
        if (id > static_cast<std::uint64_t>(kMaxTokenId)) {
            throw std::invalid_argument("field " + std::string(field) + " id is out of range in " +
                                        std::string(label));
        }
        return static_cast<int>(id);
    }

    const std::int64_t id = value.get<std::int64_t>();
    if (id < 0) {
        throw std::invalid_argument("field " + std::string(field) + " has negative id in " +
                                    std::string(label));
    }
    if (id > kMaxTokenId) {
        throw std::invalid_argument("field " + std::string(field) + " id is out of range in " +
                                    std::string(label));
    }
    return static_cast<int>(id);
}

std::string require_string_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_string()) {
        throw std::invalid_argument("field " + std::string(field) + " must be string in " +
                                    std::string(label));
    }
    return object.at(field).get<std::string>();
}

bool require_bool_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_boolean()) {
        throw std::invalid_argument("field " + std::string(field) + " must be boolean in " +
                                    std::string(label));
    }
    return object.at(field).get<bool>();
}

VocabMetadata load_vocab(const Json& model, std::string_view label) {
    if (!model.contains("type") || !model.at("type").is_string() ||
        model.at("type").get<std::string>() != "BPE") {
        throw std::invalid_argument("field model.type must be BPE in " + std::string(label));
    }
    const Json& vocab = require_object_field(model, "vocab", label);
    if (vocab.empty()) {
        throw std::invalid_argument("field model.vocab must not be empty in " + std::string(label));
    }

    int max_id = -1;
    VocabMetadata metadata;
    for (const auto& item : vocab.items()) {
        const int id = parse_token_id(item.value(), "model.vocab", label);
        if (!metadata.occupied_ids.insert(id).second) {
            throw std::invalid_argument("field model.vocab has duplicate id in " +
                                        std::string(label));
        }
        max_id = std::max(max_id, id);
    }

    metadata.id_to_token.resize(static_cast<std::size_t>(max_id + 1));
    for (const auto& item : vocab.items()) {
        const int id = parse_token_id(item.value(), "model.vocab", label);
        metadata.id_to_token.at(static_cast<std::size_t>(id)) = item.key();
        metadata.token_to_id.emplace(item.key(), id);
    }
    return metadata;
}

AddedToken parse_added_token(const Json& item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("field added_tokens item must be object in " +
                                    std::string(label));
    }
    AddedToken token;
    if (!item.contains("id")) {
        throw std::invalid_argument("missing field added_tokens.id in " + std::string(label));
    }
    token.id          = parse_token_id(item.at("id"), "added_tokens.id", label);
    token.content     = require_string_field(item, "content", label);
    token.single_word = require_bool_field(item, "single_word", label);
    token.lstrip      = require_bool_field(item, "lstrip", label);
    token.rstrip      = require_bool_field(item, "rstrip", label);
    token.normalized  = require_bool_field(item, "normalized", label);
    token.special     = require_bool_field(item, "special", label);
    return token;
}

AddedToken parse_added_token_decoder_entry(int id, const Json& item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("field added_tokens_decoder item must be object in " +
                                    std::string(label));
    }
    AddedToken token;
    token.id          = id;
    token.content     = require_string_field(item, "content", label);
    token.single_word = require_bool_field(item, "single_word", label);
    token.lstrip      = require_bool_field(item, "lstrip", label);
    token.rstrip      = require_bool_field(item, "rstrip", label);
    token.normalized  = require_bool_field(item, "normalized", label);
    token.special     = require_bool_field(item, "special", label);
    return token;
}

void validate_supported_added_token(const AddedToken& token, std::string_view label) {
    if (token.content.empty()) {
        throw std::invalid_argument("added token content must not be empty in " +
                                    std::string(label));
    }
    if (token.single_word || token.lstrip || token.rstrip || token.normalized) {
        throw std::invalid_argument("Tokenizer only supports added tokens with single_word=false, "
                                    "lstrip=false, rstrip=false, and normalized=false in " +
                                    std::string(label));
    }
}

bool same_added_token(const AddedToken& lhs, const AddedToken& rhs) noexcept {
    return lhs.id == rhs.id && lhs.content == rhs.content && lhs.single_word == rhs.single_word &&
           lhs.lstrip == rhs.lstrip && lhs.rstrip == rhs.rstrip &&
           lhs.normalized == rhs.normalized && lhs.special == rhs.special;
}

int parse_added_token_decoder_id(std::string_view key, std::string_view label) {
    std::int64_t parsed     = -1;
    const auto [end, error] = std::from_chars(key.data(), key.data() + key.size(), parsed);
    if (error != std::errc{} || end != key.data() + key.size() || parsed < 0 ||
        parsed > kMaxTokenId || std::to_string(parsed) != key) {
        throw std::invalid_argument("added_tokens_decoder key must be a nonnegative token id in " +
                                    std::string(label));
    }
    return static_cast<int>(parsed);
}

// An added token whose id and spelling are exactly a vocabulary entry marks that entry (the reference
// tokenizer allows it); any other overlap of an id or a spelling is a conflicting mapping.
bool is_vocab_overlay(const AddedToken& token, const std::unordered_set<int>& occupied_vocab_ids,
                      const std::unordered_map<std::string, int>& occupied_vocab_tokens) {
    if (!occupied_vocab_ids.contains(token.id)) { return false; }
    const auto found = occupied_vocab_tokens.find(token.content);
    return found != occupied_vocab_tokens.end() && found->second == token.id;
}

std::vector<AddedToken>
load_added_tokens(const Json& root, std::string_view label, std::vector<std::string>& id_to_token,
                  const std::unordered_set<int>& occupied_vocab_ids,
                  const std::unordered_map<std::string, int>& occupied_vocab_tokens) {
    const Json& added = require_array_field(root, "added_tokens", label);
    std::vector<AddedToken> tokens;
    tokens.reserve(added.size());
    std::unordered_set<int> seen_added_ids;
    std::unordered_map<std::string, int> seen_added_contents;
    for (const Json& item : added) {
        AddedToken token = parse_added_token(item, label);
        validate_supported_added_token(token, label);
        const auto index = static_cast<std::size_t>(token.id);
        const bool overlay =
            is_vocab_overlay(token, occupied_vocab_ids, occupied_vocab_tokens);
        if (occupied_vocab_ids.contains(token.id) && !overlay) {
            throw std::invalid_argument("field added_tokens overlaps existing id in " +
                                        std::string(label));
        }
        if (!seen_added_ids.insert(token.id).second) {
            throw std::invalid_argument("field added_tokens has duplicate id in " +
                                        std::string(label));
        }
        if ((occupied_vocab_tokens.contains(token.content) && !overlay) ||
            !seen_added_contents.emplace(token.content, token.id).second) {
            throw std::invalid_argument("field added_tokens has duplicate content mapping in " +
                                        std::string(label));
        }
        if (index >= id_to_token.size()) { id_to_token.resize(index + 1); }
        id_to_token.at(static_cast<std::size_t>(token.id)) = token.content;
        tokens.push_back(std::move(token));
    }
    return tokens;
}

void merge_added_tokens_decoder(const Json& root, std::string_view label,
                                std::vector<std::string>& id_to_token,
                                const std::unordered_set<int>& occupied_vocab_ids,
                                const std::unordered_map<std::string, int>& occupied_vocab_tokens,
                                std::vector<AddedToken>& tokens) {
    const Json& decoder = require_object_field(root, "added_tokens_decoder", label);
    std::unordered_map<int, std::size_t> token_by_id;
    std::unordered_map<std::string, int> token_by_content;
    std::unordered_set<int> decoder_ids;
    token_by_id.reserve(tokens.size() + decoder.size());
    token_by_content.reserve(tokens.size() + decoder.size());
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        token_by_id.emplace(tokens[index].id, index);
        token_by_content.emplace(tokens[index].content, tokens[index].id);
    }

    for (const auto& item : decoder.items()) {
        const int id = parse_added_token_decoder_id(item.key(), label);
        if (!decoder_ids.insert(id).second) {
            throw std::invalid_argument("added_tokens_decoder has duplicate id mapping in " +
                                        std::string(label));
        }
        AddedToken token = parse_added_token_decoder_entry(id, item.value(), label);
        validate_supported_added_token(token, label);

        const auto existing_id = token_by_id.find(id);
        if (existing_id != token_by_id.end()) {
            if (!same_added_token(tokens.at(existing_id->second), token)) {
                throw std::invalid_argument("conflicting added-token definition for id " +
                                            std::to_string(id) +
                                            " between tokenizer.json and tokenizer_config.json");
            }
            continue;
        }
        const bool overlay = is_vocab_overlay(token, occupied_vocab_ids, occupied_vocab_tokens);
        if (occupied_vocab_ids.contains(id) && !overlay) {
            throw std::invalid_argument("added_tokens_decoder overlaps vocabulary id " +
                                        std::to_string(id));
        }
        if (token_by_content.contains(token.content) ||
            (occupied_vocab_tokens.contains(token.content) && !overlay)) {
            throw std::invalid_argument("conflicting added-token content mapping for " +
                                        token.content);
        }

        const auto index = static_cast<std::size_t>(id);
        if (index >= id_to_token.size()) { id_to_token.resize(index + 1); }
        if (!overlay && !id_to_token[index].empty()) {
            throw std::invalid_argument("duplicate tokenizer mapping for id " + std::to_string(id));
        }
        id_to_token[index] = token.content;
        token_by_id.emplace(id, tokens.size());
        token_by_content.emplace(token.content, id);
        tokens.push_back(std::move(token));
    }
    std::sort(tokens.begin(), tokens.end(),
              [](const AddedToken& lhs, const AddedToken& rhs) { return lhs.id < rhs.id; });
}

void validate_muse_special_tokens(const Json& config, const std::vector<AddedToken>& tokens) {
    // In Muse all definitions, including ids and decoder flags, live in tokenizer.json.
    // Its config only lists the special spellings; verify that equivalent set without
    // broadening the stricter added_tokens_decoder rules for the other families.
    if (!config.is_object() || config.contains("added_tokens_decoder") ||
            !config.contains("extra_special_tokens") || !config["extra_special_tokens"].is_array()) {
        throw std::invalid_argument("Muse tokenizer_config.json must declare extra_special_tokens");
    }
    std::unordered_set<std::string_view> remaining;
    for (const auto& token : tokens) {
        if (token.special) { remaining.insert(token.content); }
    }
    for (const auto& spelling : config["extra_special_tokens"]) {
        if (!spelling.is_string() || remaining.erase(spelling.get_ref<const std::string&>()) != 1) {
            throw std::invalid_argument("Muse tokenizer_config.json special-token spellings differ from tokenizer.json");
        }
    }
    if (!remaining.empty()) {
        throw std::invalid_argument("Muse tokenizer_config.json omits special-token spellings");
    }
}

std::vector<int> load_default_stop_token_ids(std::string_view contents) {
    constexpr std::string_view label = "generation_config.json";
    const Json root                  = read_json_asset(contents, label);
    if (!root.is_object() || !root.contains("eos_token_id")) {
        throw std::invalid_argument("missing field eos_token_id in generation_config.json");
    }

    const Json& eos = root.at("eos_token_id");
    if (eos.is_number_integer()) { return {parse_token_id(eos, "eos_token_id", label)}; }
    if (eos.is_array()) {
        if (eos.empty()) {
            throw std::invalid_argument(
                "field eos_token_id must not be empty in generation_config.json");
        }
        std::vector<int> ids;
        ids.reserve(eos.size());
        for (const Json& item : eos) { ids.push_back(parse_token_id(item, "eos_token_id", label)); }
        return ids;
    }
    throw std::invalid_argument(
        "field eos_token_id must be integer or array in generation_config.json");
}

std::uint64_t merge_pair_key(int left, int right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
           static_cast<std::uint32_t>(right);
}

BpeMergeTable load_bpe_merge_rules(const Json& model, std::string_view label,
                                   const std::unordered_map<std::string, int>& token_to_id) {
    const Json& merges = require_array_field(model, "merges", label);
    BpeMergeTable rules;
    rules.reset(merges.size());
    // Rank order matters here and is not incidental: linear probing lets the first claimant keep
    // a slot, and a low rank is a merge the encoder performs often, so walking model.merges in
    // order hands the frequent rules their home slot. Filling the table out of an unordered
    // container instead is measurably slower.
    int rank = 0;
    for (const Json& item : merges) {
        std::string left;
        std::string right;
        if (item.is_array() && item.size() == 2 && item[0].is_string() && item[1].is_string()) {
            left  = item[0].get<std::string>();
            right = item[1].get<std::string>();
        } else if (item.is_string()) {
            const std::string pair  = item.get<std::string>();
            const std::size_t space = pair.find(' ');
            if (space == std::string::npos || space == 0 || space + 1 >= pair.size() ||
                pair.find(' ', space + 1) != std::string::npos) {
                throw std::invalid_argument("malformed model.merges entry in " +
                                            std::string(label));
            }
            left  = pair.substr(0, space);
            right = pair.substr(space + 1);
        } else {
            throw std::invalid_argument("field model.merges must contain symbol pairs in " +
                                        std::string(label));
        }
        const auto left_id   = token_to_id.find(left);
        const auto right_id  = token_to_id.find(right);
        const auto result_id = token_to_id.find(left + right);
        if (left_id == token_to_id.end() || right_id == token_to_id.end() ||
            result_id == token_to_id.end()) {
            throw std::invalid_argument("model.merges references a symbol outside model.vocab in " +
                                        std::string(label));
        }
        const bool inserted =
            rules.insert(merge_pair_key(left_id->second, right_id->second),
                         BpeMergeRule{.rank = rank++, .result = result_id->second});
        if (!inserted) { throw std::invalid_argument("duplicate merge pair in model.merges"); }
    }
    return rules;
}

std::unordered_map<std::uint32_t, char> build_byte_level_decoder() {
    std::unordered_map<std::uint32_t, char> decoder;
    std::uint32_t next = 256;
    for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max(); ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                             (byte >= 174 && byte <= 255);
        const std::uint32_t codepoint = visible ? static_cast<std::uint32_t>(byte) : next++;
        decoder.emplace(codepoint, static_cast<char>(static_cast<unsigned char>(byte)));
    }
    return decoder;
}

std::string decode_byte_level_token(std::string_view token, int id) {
    static const std::unordered_map<std::uint32_t, char> byte_decoder = build_byte_level_decoder();
    std::string bytes;
    const std::vector<uni::CodepointSpan> codepoints =
        uni::utf8_codepoints(token, "Tokenizer::decode token id " + std::to_string(id));
    bytes.reserve(codepoints.size());
    for (const uni::CodepointSpan& codepoint : codepoints) {
        const auto byte = byte_decoder.find(static_cast<std::uint32_t>(codepoint.value));
        if (byte == byte_decoder.end()) {
            throw std::invalid_argument("Tokenizer::decode token id " + std::to_string(id) +
                                        " contains a character outside the byte-level alphabet");
        }
        bytes.push_back(byte->second);
    }
    return bytes;
}

std::array<std::string, 256> build_byte_level_encoder() {
    std::array<std::string, 256> encoder;
    std::uint32_t next = 256;
    for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max(); ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                             (byte >= 174 && byte <= 255);
        const std::uint32_t codepoint = visible ? static_cast<std::uint32_t>(byte) : next++;
        encoder[static_cast<unsigned char>(byte)] =
            uni::codepoint_to_utf8(static_cast<std::int32_t>(codepoint));
    }
    return encoder;
}

bool is_newline(std::int32_t codepoint) noexcept { return codepoint == '\r' || codepoint == '\n'; }

bool is_letter_or_mark(std::int32_t codepoint) noexcept {
    return uni::is_letter(codepoint) || uni::is_mark(codepoint);
}

bool is_non_newline_non_letter_non_number(std::int32_t codepoint) noexcept {
    return !is_newline(codepoint) && !uni::is_letter(codepoint) && !uni::is_number(codepoint);
}

bool is_non_space_non_letter_mark_number(std::int32_t codepoint) noexcept {
    return !uni::is_whitespace(codepoint) && !uni::is_letter(codepoint) &&
           !uni::is_mark(codepoint) && !uni::is_number(codepoint);
}

uni::CodepointSpan codepoint_at(std::string_view text, std::size_t offset) {
    return uni::utf8_codepoint_at(text, offset, "Tokenizer::encode input");
}

// The whitespace alternatives both patterns end with, \s*[\r\n]+ | \s+(?!\S) | \s+, from a whitespace `begin`:
// through the run's last newline if it has one; else the whole run at the end of the text; else the run without
// its last character when that leaves one (the lookahead's backtrack); else the single character.
std::size_t whitespace_end(std::string_view text, std::size_t begin) {
    std::size_t end              = begin;
    std::size_t last_begin       = begin;
    std::size_t last_newline_end = std::string_view::npos;
    std::size_t count            = 0;
    while (end < text.size()) {
        const uni::CodepointSpan value = codepoint_at(text, end);
        if (!uni::is_whitespace(value.value)) { break; }
        last_begin = end;
        end += value.length;
        ++count;
        if (is_newline(value.value)) { last_newline_end = end; }
    }
    if (last_newline_end != std::string_view::npos) { return last_newline_end; }
    if (end == text.size()) { return end; }
    return count >= 2 ? last_begin : end;
}

// The start of the codepoint that ends at `end` (valid UTF-8 already walked forward).
std::size_t previous_codepoint(std::string_view text, std::size_t end) {
    std::size_t offset = end - 1U;
    while (offset > 0 && (static_cast<unsigned char>(text[offset]) & 0xc0U) == 0x80U) { --offset; }
    return offset;
}

// (?i:'s|'t|'re|'ve|'m|'ll|'d)? at `offset`: its end, or `offset`. Oniguruma folds case by Unicode: besides the
// ASCII capitals, U+017F LATIN SMALL LETTER LONG S folds to s (no other character folds to one of these letters).
std::size_t contraction_end(std::string_view text, std::size_t offset) {
    if (offset >= text.size() || text[offset] != '\'') { return offset; }
    const auto folded = [&](std::size_t at, std::size_t& next) -> std::int32_t {
        if (at >= text.size()) { return 0; }
        const uni::CodepointSpan value = codepoint_at(text, at);
        next = at + value.length;
        if (value.value >= 'A' && value.value <= 'Z') { return value.value - 'A' + 'a'; }
        return value.value == 0x017F ? 's' : value.value;
    };
    std::size_t second = 0;
    std::size_t third  = 0;
    switch (folded(offset + 1U, second)) {
    case 's':
    case 't':
    case 'm':
    case 'd':
        return second;
    case 'r':
    case 'v':
        return folded(second, third) == 'e' ? third : offset;
    case 'l':
        return folded(second, third) == 'l' ? third : offset;
    default:
        return offset;
    }
}

std::size_t qwen_word_end(std::string_view text, std::size_t begin) {
    const uni::CodepointSpan first = codepoint_at(text, begin);
    const std::size_t after_first  = begin + first.length;
    const std::int32_t cp          = first.value;

    // (?i:'s|'t|'re|'ve|'m|'ll|'d), folded as Oniguruma folds case (contraction_end).
    if (const std::size_t end = contraction_end(text, begin); end != begin) { return end; }

    const bool has_next     = after_first < text.size();
    const std::int32_t next = has_next ? codepoint_at(text, after_first).value : 0;
    if (is_letter_or_mark(cp) ||
        (is_non_newline_non_letter_non_number(cp) && has_next && is_letter_or_mark(next))) {
        std::size_t end = is_letter_or_mark(cp) ? begin : after_first;
        while (end < text.size()) {
            const uni::CodepointSpan value = codepoint_at(text, end);
            if (!is_letter_or_mark(value.value)) { break; }
            end += value.length;
        }
        return end;
    }

    if (uni::is_number(cp)) { return after_first; }

    if ((cp == ' ' && has_next && is_non_space_non_letter_mark_number(next)) ||
        is_non_space_non_letter_mark_number(cp)) {
        std::size_t end = cp == ' ' ? after_first : begin;
        while (end < text.size()) {
            const uni::CodepointSpan value = codepoint_at(text, end);
            if (!is_non_space_non_letter_mark_number(value.value)) { break; }
            end += value.length;
        }
        while (end < text.size()) {
            const uni::CodepointSpan value = codepoint_at(text, end);
            if (!is_newline(value.value)) { break; }
            end += value.length;
        }
        return end;
    }

    if (uni::is_whitespace(cp)) { return whitespace_end(text, begin); }

    return after_first;
}

// One alternative's letter runs from `start`, as Oniguruma backtracks greedy runs:
//   lower_required: [Lu Lt Lm Lo M]* [Ll Lm Lo M]+ (the upper run gives back characters until one of the lower class
//                   starts the lower run);
//   otherwise:      [Lu Lt Lm Lo M]+ [Ll Lm Lo M]*.
// Returns the end of the match, or npos.
std::size_t inkling_letters_end(std::string_view text, std::size_t start, bool lower_required) {
    std::size_t upper_end = start;
    while (upper_end < text.size()) {
        const uni::CodepointSpan value = codepoint_at(text, upper_end);
        if (!uni::is_cased_upper_or_other_letter_or_mark(value.value)) { break; }
        upper_end += value.length;
    }
    const auto lower_run = [&](std::size_t from) {
        while (from < text.size()) {
            const uni::CodepointSpan value = codepoint_at(text, from);
            if (!uni::is_cased_lower_or_other_letter_or_mark(value.value)) { break; }
            from += value.length;
        }
        return from;
    };
    if (!lower_required) { return upper_end == start ? std::string_view::npos : lower_run(upper_end); }
    // The longest upper prefix whose next character opens a lower run.
    for (std::size_t split = upper_end;;) {
        if (split < text.size() && uni::is_cased_lower_or_other_letter_or_mark(codepoint_at(text, split).value)) {
            return lower_run(split);
        }
        if (split == start) { return std::string_view::npos; }
        split = previous_codepoint(text, split);
    }
}

// The end of the piece starting at `begin` under Inkling's Split pattern (kInklingSplitPattern), alternative by
// alternative in order (leftmost-first), each with Oniguruma's greedy backtracking.
std::size_t inkling_word_end(std::string_view text, std::size_t begin) {
    const uni::CodepointSpan first = codepoint_at(text, begin);
    const std::size_t after_first  = begin + first.length;
    const std::int32_t cp          = first.value;
    // [^\r\n\p{L}\p{N}]? then the letter runs, then the optional contraction (alternatives 1 and 2).
    const bool prefix = !is_newline(cp) && !uni::is_letter(cp) && !uni::is_number(cp);
    for (const bool lower_required : {true, false}) {
        for (const std::size_t start : {prefix ? after_first : std::string_view::npos, begin}) {
            if (start == std::string_view::npos) { continue; }
            const std::size_t end = inkling_letters_end(text, start, lower_required);
            if (end != std::string_view::npos) { return contraction_end(text, end); }
        }
    }
    // \p{N}{1,3}
    if (uni::is_number(cp)) {
        std::size_t end = after_first;
        for (int count = 1; count < 3 && end < text.size(); ++count) {
            const uni::CodepointSpan value = codepoint_at(text, end);
            if (!uni::is_number(value.value)) { break; }
            end += value.length;
        }
        return end;
    }
    //  ?[^\s\p{L}\p{N}]+[\r\n/]*
    const auto punctuation = [](std::int32_t value) {
        return !uni::is_whitespace(value) && !uni::is_letter(value) && !uni::is_number(value);
    };
    const bool spaced = cp == ' ' && after_first < text.size() && punctuation(codepoint_at(text, after_first).value);
    if (spaced || punctuation(cp)) {
        std::size_t end = spaced ? after_first : begin;
        while (end < text.size()) {
            const uni::CodepointSpan value = codepoint_at(text, end);
            if (!punctuation(value.value)) { break; }
            end += value.length;
        }
        while (end < text.size() && (text[end] == '\r' || text[end] == '\n' || text[end] == '/')) { ++end; }
        return end;
    }
    // \s*[\r\n]+ | \s+(?!\S) | \s+
    if (uni::is_whitespace(cp)) { return whitespace_end(text, begin); }
    return after_first; // unreachable: every codepoint starts one of the alternatives
}

// The end of the piece starting at `begin` under tekken's Split pattern (kTekkenSplitPattern): Inkling's alternatives
// without the contraction suffix, and numbers grouped in threes from the right.
std::size_t tekken_word_end(std::string_view text, std::size_t begin) {
    const uni::CodepointSpan first = codepoint_at(text, begin);
    const std::size_t after_first  = begin + first.length;
    const std::int32_t cp          = first.value;
    // [^\r\n\p{L}\p{N}]? then the letter runs (alternatives 1 and 2).
    const bool prefix = !is_newline(cp) && !uni::is_letter(cp) && !uni::is_number(cp);
    for (const bool lower_required : {true, false}) {
        for (const std::size_t start : {prefix ? after_first : std::string_view::npos, begin}) {
            if (start == std::string_view::npos) { continue; }
            const std::size_t end = inkling_letters_end(text, start, lower_required);
            if (end != std::string_view::npos) { return end; }
        }
    }
    // \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})): the longest group of at most three that leaves a multiple of three numbers
    // after it, so a run of n numbers opens with ((n - 1) mod 3) + 1 of them and continues in threes. The fallback
    // \p{N}{1,2} never matches (some group length always qualifies). A piece that follows a number is the
    // continuation of a run whose remainder is already a multiple of three, so only a run's first group counts it:
    // a long run stays linear.
    if (uni::is_number(cp)) {
        std::size_t take = 3;
        if (begin == 0 || !uni::is_number(codepoint_at(text, previous_codepoint(text, begin)).value)) {
            std::size_t run = 0;
            for (std::size_t at = begin; at < text.size(); ++run) {
                const uni::CodepointSpan value = codepoint_at(text, at);
                if (!uni::is_number(value.value)) { break; }
                at += value.length;
            }
            take = (run - 1U) % 3U + 1U;
        }
        std::size_t end = after_first;
        for (std::size_t count = 1; count < take && end < text.size(); ++count) {
            const uni::CodepointSpan value = codepoint_at(text, end);
            if (!uni::is_number(value.value)) { break; }
            end += value.length;
        }
        return end;
    }
    //  ?[^\s\p{L}\p{N}]+[\r\n/]*
    const auto punctuation = [](std::int32_t value) {
        return !uni::is_whitespace(value) && !uni::is_letter(value) && !uni::is_number(value);
    };
    const bool spaced = cp == ' ' && after_first < text.size() && punctuation(codepoint_at(text, after_first).value);
    if (spaced || punctuation(cp)) {
        std::size_t end = spaced ? after_first : begin;
        while (end < text.size()) {
            const uni::CodepointSpan value = codepoint_at(text, end);
            if (!punctuation(value.value)) { break; }
            end += value.length;
        }
        while (end < text.size() && (text[end] == '\r' || text[end] == '\n' || text[end] == '/')) { ++end; }
        return end;
    }
    // \s*[\r\n]+ | \s+(?!\S) | \s+
    if (uni::is_whitespace(cp)) { return whitespace_end(text, begin); }
    return after_first; // unreachable: every codepoint starts one of the alternatives
}

std::size_t word_end(TokenizerPipeline pipeline, std::string_view text, std::size_t begin) {
    switch (pipeline) {
    case TokenizerPipeline::Inkling:
    case TokenizerPipeline::MuseGlimmer: return inkling_word_end(text, begin);
    case TokenizerPipeline::Tekken: return tekken_word_end(text, begin);
    case TokenizerPipeline::Qwen:
    case TokenizerPipeline::Qwen4: break;
    }
    return qwen_word_end(text, begin);
}

bool is_stop_token_id(std::span<const int> stop_token_ids, int id) {
    return std::find(stop_token_ids.begin(), stop_token_ids.end(), id) != stop_token_ids.end();
}

struct BpeNode {
    int symbol               = -1;
    int previous             = -1;
    int next                 = -1;
    std::size_t end          = 0;
    std::uint32_t generation = 0;
    bool live                = true;
};

struct BpeCandidate {
    int rank                       = 0;
    int left                       = -1;
    int right                      = -1;
    int result                     = -1;
    std::uint32_t left_generation  = 0;
    std::uint32_t right_generation = 0;
};

struct LaterBpeCandidate {
    bool operator()(const BpeCandidate& lhs, const BpeCandidate& rhs) const noexcept {
        if (lhs.rank != rhs.rank) { return lhs.rank > rhs.rank; }
        return lhs.left > rhs.left;
    }
};

// The merged form of words an encode call has met. Text repeats its words, and merging one takes a search of its pairs in a heap: a
// fixed table of the short ones, each at the place its bytes hash to, the later word taking it.
class BpeWordMemo {
public:
    static constexpr std::size_t kText = 4096; // the shortest text that fills it often enough
    static constexpr std::size_t kBytes = 15, kTokens = 6;
    struct Word {
        std::array<char, kBytes> bytes{};
        std::uint8_t length = 0; // 0: empty
        std::array<int, kTokens> ids{};
        std::array<std::uint8_t, kTokens> ends{};
        std::uint8_t tokens = 0;
    };

    // The place of a word that fits, or nullptr. It holds that word where `holds`.
    [[nodiscard]] Word* place(std::string_view word, bool& holds) {
        holds = false;
        if (word.empty() || word.size() > kBytes) { return nullptr; }
        if (words_.empty()) { words_.resize(kWords); }
        std::array<std::uint64_t, 2> parts{};
        std::memcpy(parts.data(), word.data(), word.size());
        std::uint64_t hash = (parts[0] ^ (parts[1] + word.size()) * 0x9e3779b97f4a7c15ULL) * 0xff51afd7ed558ccdULL;
        hash ^= hash >> 32U;
        Word& found = words_[static_cast<std::size_t>(hash) % kWords];
        holds       = found.length == word.size() && std::memcmp(found.bytes.data(), word.data(), word.size()) == 0;
        return &found;
    }

private:
    static constexpr std::size_t kWords = 4096;
    std::vector<Word> words_;
};

// One encode call owns this scratch; words and ordinary-text segments reuse its capacity.
struct BpeScratch {
    std::vector<BpeNode> nodes;
    std::vector<BpeCandidate> candidates;
    BpeWordMemo memo;
};

std::array<int, 256> load_byte_token_ids(const std::unordered_map<std::string, int>& token_to_id) {
    static const std::array<std::string, 256> byte_encoder = build_byte_level_encoder();
    std::array<int, 256> ids;
    ids.fill(-1);
    for (std::size_t byte = 0; byte < ids.size(); ++byte) {
        const auto token = token_to_id.find(byte_encoder[byte]);
        if (token != token_to_id.end()) { ids[byte] = token->second; }
    }
    return ids;
}

// The tables one encode call reads.
struct BpeModel {
    TokenizerPipeline pipeline;
    const BpeMergeTable& merge_rules;
    const std::array<int, 256>& byte_token_ids;
    const Tokenizer::WordTable& whole_words; // empty unless model.ignore_merges
};

bool append_normalized_bpe_ids(std::vector<int>& ids, std::string_view normalized, const BpeModel& bpe,
                               std::size_t max_tokens, BpeScratch& scratch,
                               std::vector<std::size_t>* token_ends = nullptr,
                               std::vector<EncodedWordEnd>* word_ends = nullptr) {
    if (normalized.empty()) { return true; }
    if (ids.size() == max_tokens) { return false; }
    const BpeMergeTable& merge_rules           = bpe.merge_rules;
    const std::array<int, 256>& byte_token_ids = bpe.byte_token_ids;

    for (std::size_t begin = 0; begin < normalized.size();) {
        const std::size_t end = word_end(bpe.pipeline, normalized, begin);
        const std::string_view word(normalized.data() + begin, end - begin);
        if (!bpe.whole_words.empty()) {
            if (const auto whole = bpe.whole_words.find(word); whole != bpe.whole_words.end()) {
                if (ids.size() == max_tokens) { return false; } // a token would be omitted
                ids.push_back(whole->second);
                if (token_ends != nullptr) { token_ends->push_back(end); }
                if (word_ends != nullptr) {
                    word_ends->push_back(EncodedWordEnd{.normalized_offset = end, .token_frontier = ids.size()});
                }
                begin = end;
                continue;
            }
        }
        bool known                    = false;
        BpeWordMemo::Word* const memo = normalized.size() >= BpeWordMemo::kText ? scratch.memo.place(word, known) : nullptr;
        if (known) {
            for (std::size_t t = 0; t < memo->tokens; ++t) {
                if (ids.size() == max_tokens) { return false; } // a token would be omitted
                ids.push_back(memo->ids[t]);
                if (token_ends != nullptr) { token_ends->push_back(begin + memo->ends[t]); }
            }
            if (word_ends != nullptr) { word_ends->push_back(EncodedWordEnd{.normalized_offset = end, .token_frontier = ids.size()}); }
            begin = end;
            continue;
        }
        auto& nodes = scratch.nodes;
        nodes.clear();
        nodes.reserve(word.size());
        for (std::size_t index = 0; index < word.size(); ++index) {
            const unsigned char byte = static_cast<unsigned char>(word[index]);
            const int symbol         = byte_token_ids[byte];
            if (symbol < 0) {
                throw std::invalid_argument(
                    "Tokenizer::encode produced byte symbol outside vocabulary");
            }
            nodes.push_back(
                BpeNode{.symbol   = symbol,
                        .previous = index == 0 ? -1 : static_cast<int>(index - 1),
                        .next     = index + 1 == word.size() ? -1 : static_cast<int>(index + 1),
                        .end      = index + 1});
        }

        auto& queue = scratch.candidates;
        queue.clear();
        const auto push_candidate = [&](int left, bool heap_ready) {
            if (left < 0 || !nodes[static_cast<std::size_t>(left)].live) { return; }
            const int right = nodes[static_cast<std::size_t>(left)].next;
            if (right < 0) { return; }
            const BpeMergeEntry* rule =
                merge_rules.find(merge_pair_key(nodes[static_cast<std::size_t>(left)].symbol,
                                                nodes[static_cast<std::size_t>(right)].symbol));
            if (rule == nullptr) { return; }
            queue.push_back(BpeCandidate{
                .rank             = rule->rank,
                .left             = left,
                .right            = right,
                .result           = rule->result,
                .left_generation  = nodes[static_cast<std::size_t>(left)].generation,
                .right_generation = nodes[static_cast<std::size_t>(right)].generation,
            });
            if (heap_ready) { std::push_heap(queue.begin(), queue.end(), LaterBpeCandidate{}); }
        };
        for (std::size_t index = 0; index + 1 < nodes.size(); ++index) {
            push_candidate(static_cast<int>(index), false);
        }
        std::make_heap(queue.begin(), queue.end(), LaterBpeCandidate{});
        while (!queue.empty()) {
            std::pop_heap(queue.begin(), queue.end(), LaterBpeCandidate{});
            const BpeCandidate candidate = queue.back();
            queue.pop_back();
            BpeNode& left  = nodes[static_cast<std::size_t>(candidate.left)];
            BpeNode& right = nodes[static_cast<std::size_t>(candidate.right)];
            if (!left.live || !right.live || left.next != candidate.right ||
                left.generation != candidate.left_generation ||
                right.generation != candidate.right_generation) {
                continue;
            }
            left.symbol = candidate.result;
            left.end    = right.end;
            ++left.generation;
            left.next  = right.next;
            right.live = false;
            ++right.generation;
            if (left.next >= 0) {
                nodes[static_cast<std::size_t>(left.next)].previous = candidate.left;
            }
            push_candidate(left.previous, true);
            push_candidate(candidate.left, true);
        }
        std::size_t tokens = 0;
        for (int node = nodes.empty() ? -1 : 0; node >= 0; node = nodes[static_cast<std::size_t>(node)].next, ++tokens) {
            if (memo == nullptr || tokens >= BpeWordMemo::kTokens) { continue; }
            memo->ids[tokens]  = nodes[static_cast<std::size_t>(node)].symbol;
            memo->ends[tokens] = static_cast<std::uint8_t>(nodes[static_cast<std::size_t>(node)].end);
        }
        if (memo != nullptr) {
            memo->length = tokens <= BpeWordMemo::kTokens ? static_cast<std::uint8_t>(word.size()) : 0;
            memo->tokens = static_cast<std::uint8_t>(std::min(tokens, BpeWordMemo::kTokens));
            std::copy(word.begin(), word.end(), memo->bytes.begin());
        }
        for (int node = nodes.empty() ? -1 : 0; node >= 0;
             node     = nodes[static_cast<std::size_t>(node)].next) {
            if (ids.size() == max_tokens) { return false; } // a token would be omitted
            ids.push_back(nodes[static_cast<std::size_t>(node)].symbol);
            if (token_ends != nullptr) {
                token_ends->push_back(begin + nodes[static_cast<std::size_t>(node)].end);
            }
        }
        if (word_ends != nullptr) {
            word_ends->push_back(
                EncodedWordEnd{.normalized_offset = end, .token_frontier = ids.size()});
        }
        begin = end;
    }
    return true;
}

struct IndexedByteBoundary {
    std::size_t offset = 0;
    std::size_t index  = 0;
};

bool append_ordinary_text(BoundaryEncodedText& encoded, std::string_view text,
                          std::size_t text_offset, std::span<const IndexedByteBoundary> boundaries,
                          const BpeModel& bpe, std::size_t max_tokens, BpeScratch& scratch,
                          EncodedSpanCache* cache) {
    const std::size_t token_base = encoded.input_ids.size();
    if (text.empty()) {
        for (const IndexedByteBoundary boundary : boundaries) {
            encoded.boundaries[boundary.index] =
                TokenBoundaryResult{.exact_frontier = token_base, .stable_frontier = token_base};
        }
        return true;
    }

    const bool has_internal_boundary =
        std::any_of(boundaries.begin(), boundaries.end(), [&](IndexedByteBoundary boundary) {
            const std::size_t local = boundary.offset - text_offset;
            return local != 0 && local != text.size();
        });
    // An earlier text's encoding of the same span, taken whole: one that would pass the cap is encoded below, as far
    // as the cap goes.
    const bool cacheable = cache != nullptr && cache->accepts(text);
    std::shared_ptr<const EncodedSpan> known = cacheable ? cache->find(text, has_internal_boundary) : nullptr;
    if (known && known->ids.size() > max_tokens - std::min(token_base, max_tokens)) { known = nullptr; }
    // Qwen normalizes to NFC; Inkling has no normalizer, so its text is its own normal form.
    const bool nfc = bpe.pipeline == TokenizerPipeline::Qwen;
    std::string nfc_text;
    if (nfc && (!known || has_internal_boundary)) { nfc_text = uni::normalize_nfc(text); }
    const std::string_view normalized = nfc ? std::string_view(nfc_text) : text;
    // The span's own encoding, its ends counted from the span's first token.
    EncodedSpan fresh;
    bool complete = true;
    if (!known) {
        fresh.has_ends = has_internal_boundary;
        if (has_internal_boundary) { fresh.token_ends.reserve(normalized.size() / 3U); }
        complete = append_normalized_bpe_ids(fresh.ids, normalized, bpe, max_tokens - std::min(token_base, max_tokens),
                                             scratch, has_internal_boundary ? &fresh.token_ends : nullptr,
                                             has_internal_boundary ? &fresh.word_ends : nullptr);
        if (complete && cacheable) {
            fresh.text = text;
            fresh.ids.shrink_to_fit();
            fresh.token_ends.shrink_to_fit();
            fresh.word_ends.shrink_to_fit();
            known = std::make_shared<const EncodedSpan>(std::move(fresh));
            cache->insert(known);
        }
    }
    const EncodedSpan& span = known ? *known : fresh;
    encoded.input_ids.insert(encoded.input_ids.end(), span.ids.begin(), span.ids.end());
    const std::vector<std::size_t>& token_ends   = span.token_ends;
    const std::vector<EncodedWordEnd>& word_ends = span.word_ends;
    const std::size_t token_end                  = encoded.input_ids.size();
    if (!has_internal_boundary) {
        for (const IndexedByteBoundary boundary : boundaries) {
            // A capped text maps only its start; its end lies in the omitted part (DR-321).
            if (!complete && boundary.offset != text_offset) { continue; }
            const std::size_t frontier = boundary.offset == text_offset ? token_base : token_end;
            encoded.boundaries[boundary.index] =
                TokenBoundaryResult{.exact_frontier = frontier, .stable_frontier = frontier};
        }
        return complete;
    }
    // A capped text maps the markers inside the retained tokens and claims nothing beyond them.
    const std::size_t retained_end = token_ends.empty() ? 0 : token_ends.back();

    const auto normalize = [nfc](std::string_view part) { return nfc ? uni::normalize_nfc(part) : std::string(part); };
    std::vector<std::size_t> normalized_boundaries(boundaries.size());
    // A marker inside a multibyte character cannot be normalized as a slice (RX-646): it resolves to
    // the character's start and claims no exact frontier.
    const auto char_start = [&](std::size_t local) {
        while (local > 0 && local < text.size() &&
               (static_cast<unsigned char>(text[local]) & 0xC0U) == 0x80U) {
            --local;
        }
        return local;
    };
    std::string independently_normalized;
    independently_normalized.reserve(normalized.size());
    std::size_t raw_begin = 0;
    for (std::size_t request = 0; request < boundaries.size(); ++request) {
        const std::size_t raw_end = char_start(boundaries[request].offset - text_offset);
        if (raw_end != raw_begin) {
            independently_normalized += normalize(text.substr(raw_begin, raw_end - raw_begin));
            raw_begin = raw_end;
        }
        normalized_boundaries[request] = independently_normalized.size();
    }
    if (raw_begin != text.size()) {
        independently_normalized += normalize(text.substr(raw_begin));
    }

    std::vector<bool> split_seam(boundaries.size(), false);
    if (independently_normalized != normalized) {
        // Some requested marker splits a canonical-composition sequence. An ASCII character is a
        // starter that composes with nothing before it, so NFC splits exactly in front of one. A
        // marker is checked only inside its window between the ASCII characters around it; every
        // other marker maps through the whole-text normalization as usual.
        const auto ascii_at = [&](std::size_t at) {
            return static_cast<unsigned char>(text[at]) < 0x80U;
        };
        std::size_t base_raw  = 0;
        std::size_t base_norm = 0;
        for (std::size_t request = 0; request < boundaries.size(); ++request) {
            const std::size_t raw = char_start(boundaries[request].offset - text_offset);
            const bool hard       = raw == 0 || raw == text.size() || ascii_at(raw);
            std::size_t window_begin = raw;
            if (!hard) {
                window_begin = base_raw;
                for (std::size_t at = raw; at > base_raw;) {
                    if (ascii_at(--at)) {
                        window_begin = at;
                        break;
                    }
                }
            }
            if (window_begin != base_raw) {
                base_norm += normalize(text.substr(base_raw, window_begin - base_raw)).size();
                base_raw = window_begin;
            }
            if (hard) {
                normalized_boundaries[request] = base_norm;
                continue;
            }
            std::size_t window_end = raw;
            while (window_end < text.size() && !ascii_at(window_end)) { ++window_end; }
            const std::string left  = normalize(text.substr(base_raw, raw - base_raw));
            const std::string right = normalize(text.substr(raw, window_end - raw));
            const bool joined =
                normalize(text.substr(base_raw, window_end - base_raw)) == left + right;
            split_seam[request]            = !joined;
            normalized_boundaries[request] = joined ? base_norm + left.size() : base_norm;
        }
    }

    for (std::size_t request = 0; request < boundaries.size(); ++request) {
        const std::size_t local = boundaries[request].offset - text_offset;
        if (char_start(local) != local) { split_seam[request] = true; }
    }

    std::size_t token_cursor    = 0;
    std::size_t word_cursor     = 0;
    std::size_t stable_frontier = token_base;
    for (std::size_t request = 0; request < boundaries.size(); ++request) {
        const std::size_t normalized_boundary = normalized_boundaries[request];
        if (!complete && normalized_boundary > retained_end) { continue; }
        while (token_cursor < token_ends.size() &&
               token_ends[token_cursor] <= normalized_boundary) {
            ++token_cursor;
        }
        while (word_cursor < word_ends.size() &&
               word_ends[word_cursor].normalized_offset <= normalized_boundary) {
            stable_frontier = token_base + word_ends[word_cursor].token_frontier;
            ++word_cursor;
        }
        const bool exact =
            !split_seam[request] &&
            (normalized_boundary == 0 ||
             (token_cursor != 0 && token_ends[token_cursor - 1] == normalized_boundary));
        const std::size_t frontier                    = token_base + token_cursor;
        encoded.boundaries[boundaries[request].index] = TokenBoundaryResult{
            .exact_frontier  = exact ? std::optional<std::size_t>(frontier) : std::nullopt,
            .stable_frontier = stable_frontier};
    }
    return complete;
}

// Standard base64 with padding (tekken.json's token_bytes), strictly: a malformed value throws.
std::string decode_base64(std::string_view encoded, std::string_view label) {
    const auto value = [&](char c) -> std::uint32_t {
        if (c >= 'A' && c <= 'Z') { return static_cast<std::uint32_t>(c - 'A'); }
        if (c >= 'a' && c <= 'z') { return static_cast<std::uint32_t>(c - 'a' + 26); }
        if (c >= '0' && c <= '9') { return static_cast<std::uint32_t>(c - '0' + 52); }
        if (c == '+') { return 62U; }
        if (c == '/') { return 63U; }
        throw std::invalid_argument("malformed base64 in " + std::string(label));
    };
    if (encoded.size() % 4U != 0U || encoded.empty()) {
        throw std::invalid_argument("malformed base64 in " + std::string(label));
    }
    const std::size_t padding = encoded.ends_with("==") ? 2U : encoded.ends_with('=') ? 1U : 0U;
    std::string bytes;
    bytes.reserve(encoded.size() / 4U * 3U);
    for (std::size_t at = 0; at < encoded.size(); at += 4U) {
        const bool last = at + 4U == encoded.size();
        std::uint32_t word = 0;
        for (std::size_t k = 0; k < 4U; ++k) {
            const char c = encoded[at + k];
            word = (word << 6U) | (last && k >= 4U - padding ? 0U : value(c));
        }
        bytes.push_back(static_cast<char>((word >> 16U) & 0xffU));
        if (!last || padding < 2U) { bytes.push_back(static_cast<char>((word >> 8U) & 0xffU)); }
        if (!last || padding < 1U) { bytes.push_back(static_cast<char>(word & 0xffU)); }
    }
    return bytes;
}

std::int64_t require_integer(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_number_integer()) {
        throw std::invalid_argument("missing integer field " + std::string(field) + " in " + std::string(label));
    }
    return object.at(field).get<std::int64_t>();
}

} // namespace

// tekken.json (mistral-common's Tekkenizer): special tokens take ids 0 .. specials-1 by rank, ordinary token r takes
// specials + r. Byte-pair merges follow tiktoken: adjacent parts (each always a token) merge when their joined bytes
// are a token, the lowest joined rank first and the leftmost on equal ranks. The pair table therefore holds every
// split of each token into two tokens, each split carrying the joined token's own rank; with the encoder's
// (rank, leftmost) order that is tiktoken's merge exactly. A word that is itself a token is emitted whole, as
// tiktoken looks a piece up before merging it.
void Tokenizer::load_tekken(std::string_view tekken_json) {
    constexpr std::string_view label = "tekken.json";
    if (tekken_json.empty()) { throw std::invalid_argument("embedded tokenizer resources are empty"); }
    pipeline_          = TokenizerPipeline::Tekken;
    const Json root    = read_json_asset(tekken_json, label);
    const Json& config = require_object_field(root, "config", label);
    if (config.value("pattern", std::string{}) != kTekkenSplitPattern) {
        throw std::invalid_argument("tekken.json config.pattern is not tekken v15's Split pattern");
    }
    const std::int64_t specials   = require_integer(config, "default_num_special_tokens", label);
    const std::int64_t vocab_size = require_integer(config, "default_vocab_size", label);
    if (!root.contains("vocab") || !root.at("vocab").is_array() || !root.contains("special_tokens") ||
        !root.at("special_tokens").is_array()) {
        throw std::invalid_argument("tekken.json needs vocab and special_tokens arrays");
    }
    const Json& vocab        = root.at("vocab");
    if (vocab_size < 257 || vocab_size > kMaxTokenId || specials <= 0 || specials > vocab_size - 256) {
        throw std::invalid_argument("Tekken: invalid vocabulary or special token count");
    }
    const std::int64_t inner = vocab_size - specials;
    if (inner > static_cast<std::int64_t>(vocab.size())) {
        throw std::invalid_argument("tekken.json declares an inconsistent vocabulary size");
    }
    const auto size = static_cast<std::size_t>(vocab_size);
    decoded_token_bytes_.assign(size, std::string{});
    valid_token_ids_.assign(size, true);
    special_token_ids_.assign(size, false);

    // Special tokens by rank; ranks the file leaves out get mistral-common's filler names.
    std::vector<bool> named(static_cast<std::size_t>(specials), false);
    std::unordered_set<std::string> special_names;
    for (const Json& item : root.at("special_tokens")) {
        const std::int64_t rank = require_integer(item, "rank", label);
        if (rank < 0 || rank >= specials || named[static_cast<std::size_t>(rank)] || !item.contains("token_str") ||
            !item.at("token_str").is_string()) {
            throw std::invalid_argument("tekken.json holds a malformed or repeated special token");
        }
        named[static_cast<std::size_t>(rank)]                 = true;
        decoded_token_bytes_[static_cast<std::size_t>(rank)] = item.at("token_str").get<std::string>();
    }
    for (std::size_t rank = 0; rank < named.size(); ++rank) {
        if (!named[rank]) { decoded_token_bytes_[rank] = "<SPECIAL_" + std::to_string(rank) + ">"; }
        if (!special_names.insert(decoded_token_bytes_[rank]).second) {
            throw std::invalid_argument("tekken.json repeats a special token's name");
        }
        special_token_ids_[rank] = true;
        added_tokens_.push_back(AddedToken{.id = static_cast<int>(rank), .content = decoded_token_bytes_[rank],
                                           .special = true});
        if (decoded_token_bytes_[rank] == "</s>") { default_stop_token_ids_.push_back(static_cast<int>(rank)); }
    }
    if (default_stop_token_ids_.empty()) { throw std::invalid_argument("tekken.json has no </s> special token"); }

    // Ordinary tokens: ranks 0-255 are the single bytes, as mistral-common requires.
    whole_words_.reserve(static_cast<std::size_t>(inner));
    for (std::int64_t rank = 0; rank < inner; ++rank) {
        const Json& item = vocab.at(static_cast<std::size_t>(rank));
        if (require_integer(item, "rank", label) != rank || !item.contains("token_bytes") ||
            !item.at("token_bytes").is_string()) {
            throw std::invalid_argument("tekken.json vocab entry " + std::to_string(rank) + " is malformed");
        }
        std::string bytes = decode_base64(item.at("token_bytes").get<std::string>(), label);
        if (rank < 256 ? bytes != std::string(1, static_cast<char>(rank)) : bytes.size() < 2U) {
            throw std::invalid_argument("tekken.json vocab entry " + std::to_string(rank) + " has the wrong bytes");
        }
        const int id = static_cast<int>(specials + rank);
        if (!whole_words_.emplace(bytes, id).second) {
            throw std::invalid_argument("tekken.json repeats the bytes of vocab entry " + std::to_string(rank));
        }
        decoded_token_bytes_[static_cast<std::size_t>(id)] = std::move(bytes);
    }
    for (std::size_t byte = 0; byte < byte_token_ids_.size(); ++byte) {
        byte_token_ids_[byte] = static_cast<int>(specials + static_cast<std::int64_t>(byte));
    }

    // Every split of a token into two tokens, in rank order (the frequent rules claim their home slots first).
    const auto splits = [&](const auto& visit) {
        for (std::int64_t rank = 256; rank < inner; ++rank) {
            const int id                  = static_cast<int>(specials + rank);
            const std::string_view joined = decoded_token_bytes_[static_cast<std::size_t>(id)];
            for (std::size_t cut = 1; cut < joined.size(); ++cut) {
                const auto left  = whole_words_.find(joined.substr(0, cut));
                const auto right = whole_words_.find(joined.substr(cut));
                if (left != whole_words_.end() && right != whole_words_.end()) {
                    visit(left->second, right->second, static_cast<int>(rank), id);
                }
            }
        }
    };
    std::size_t rule_count = 0;
    splits([&](int, int, int, int) { ++rule_count; });
    bpe_merge_rules_.reset(rule_count);
    splits([&](int left, int right, int rank, int result) {
        if (!bpe_merge_rules_.insert(merge_pair_key(left, right), BpeMergeRule{.rank = rank, .result = result})) {
            throw std::logic_error("tekken: two tokens join the same pair of tokens");
        }
    });
}

Tokenizer::Tokenizer(TokenizerResources resources) {
    if (resources.span_cache_bytes != 0) { span_cache_ = std::make_shared<EncodedSpanCache>(resources.span_cache_bytes); }
    if (resources.pipeline == TokenizerPipeline::Tekken) {
        load_tekken(resources.tokenizer_json);
        return;
    }
    if (resources.tokenizer_json.empty() || resources.tokenizer_config_json.empty() ||
        resources.generation_config_json.empty()) {
        throw std::invalid_argument("embedded tokenizer resources are empty");
    }
    constexpr std::string_view tokenizer_label        = "tokenizer.json";
    constexpr std::string_view tokenizer_config_label = "tokenizer_config.json";
    const Json root = read_json_asset(resources.tokenizer_json, tokenizer_label);
    const Json tokenizer_config =
        read_json_asset(resources.tokenizer_config_json, tokenizer_config_label);
    const Json& model = require_object_field(root, "model", tokenizer_label);
    pipeline_         = resources.described_qwen ? described_qwen_pipeline(root) : resources.pipeline;
    validate_pipeline(root, model, pipeline_);

    VocabMetadata vocab_metadata = load_vocab(model, tokenizer_label);
    decoded_token_bytes_         = std::move(vocab_metadata.id_to_token);
    // For this construction alone: some 25 MB for 250,000 tokens.
    std::unordered_map<std::string, int> token_to_id = std::move(vocab_metadata.token_to_id);
    valid_token_ids_.resize(decoded_token_bytes_.size());
    for (const int id : vocab_metadata.occupied_ids) {
        valid_token_ids_.at(static_cast<std::size_t>(id)) = true;
    }
    added_tokens_ = load_added_tokens(root, tokenizer_label, decoded_token_bytes_,
                                      vocab_metadata.occupied_ids, token_to_id);
    if (pipeline_ == TokenizerPipeline::MuseGlimmer) {
        validate_muse_special_tokens(tokenizer_config, added_tokens_);
    } else {
        merge_added_tokens_decoder(tokenizer_config, tokenizer_config_label, decoded_token_bytes_,
                                   vocab_metadata.occupied_ids, token_to_id, added_tokens_);
    }
    for (std::size_t index = 0; index < added_tokens_.size(); ++index) {
        const std::string& content = added_tokens_[index].content;
        if (!content.empty()) {
            added_token_candidates_[static_cast<unsigned char>(content.front())].push_back(index);
        }
    }
    // Leftmost-longest, as the reference matcher: the first eligible candidate is the longest.
    for (auto& candidates : added_token_candidates_) {
        std::stable_sort(candidates.begin(), candidates.end(),
                         [&](std::size_t lhs, std::size_t rhs) {
                             return added_tokens_[lhs].content.size() >
                                    added_tokens_[rhs].content.size();
                         });
    }
    if (valid_token_ids_.size() < decoded_token_bytes_.size()) {
        valid_token_ids_.resize(decoded_token_bytes_.size());
    }
    std::vector<bool> added_token_ids(decoded_token_bytes_.size());
    special_token_ids_.resize(decoded_token_bytes_.size());
    for (const AddedToken& token : added_tokens_) {
        const auto index             = static_cast<std::size_t>(token.id);
        // An overlay marks a vocabulary entry: it keeps the entry's byte-level decoding and lookup (DR-596).
        added_token_ids.at(index)    = !vocab_metadata.occupied_ids.contains(token.id);
        valid_token_ids_.at(index)   = true;
        special_token_ids_.at(index) = token.special;
    }
    for (std::size_t index = 0; index < decoded_token_bytes_.size(); ++index) {
        if (valid_token_ids_[index] && !added_token_ids[index]) {
            decoded_token_bytes_[index] =
                decode_byte_level_token(decoded_token_bytes_[index], static_cast<int>(index));
        }
    }
    bpe_merge_rules_        = load_bpe_merge_rules(model, tokenizer_label, token_to_id);
    byte_token_ids_         = load_byte_token_ids(token_to_id);
    default_stop_token_ids_ = load_default_stop_token_ids(resources.generation_config_json);
    if (pipeline_ != TokenizerPipeline::Qwen) { // model.ignore_merges (validate_pipeline): Qwen4 and Inkling
        whole_words_.reserve(token_to_id.size());
        for (std::size_t index = 0; index < decoded_token_bytes_.size(); ++index) {
            if (valid_token_ids_[index] && !added_token_ids[index]) {
                whole_words_.emplace(decoded_token_bytes_[index], static_cast<int>(index));
            }
        }
    }
}

std::vector<int> Tokenizer::encode(std::string_view text, EncodeOptions options) const {
    BoundaryEncodedText encoded = encode_with_boundaries(text, {}, options);
    return std::move(encoded.input_ids);
}

BoundaryEncodedText Tokenizer::encode_with_boundaries(
    std::string_view text, std::span<const std::size_t> byte_boundaries, EncodeOptions options,
    std::span<const text::ByteSpan> literal_spans) const {
    std::size_t previous_end = 0;
    for (const auto span : literal_spans) {
        if (span.begin < previous_end || span.begin >= span.end || span.end > text.size())
            throw std::invalid_argument(
                "Tokenizer literal spans must be ordered disjoint input ranges");
        previous_end = span.end;
    }
    BoundaryEncodedText encoded;
    encoded.boundaries.resize(byte_boundaries.size());
    std::vector<IndexedByteBoundary> boundaries;
    boundaries.reserve(byte_boundaries.size());
    for (std::size_t index = 0; index < byte_boundaries.size(); ++index) {
        if (byte_boundaries[index] > text.size()) {
            throw std::out_of_range("Tokenizer byte boundary exceeds input text");
        }
        boundaries.push_back(IndexedByteBoundary{.offset = byte_boundaries[index], .index = index});
    }
    std::stable_sort(
        boundaries.begin(), boundaries.end(),
        [](IndexedByteBoundary lhs, IndexedByteBoundary rhs) { return lhs.offset < rhs.offset; });
    if (options.max_tokens == 0) { return encoded; }

    BpeScratch scratch;
    const BpeModel bpe{.pipeline       = pipeline_,
                       .merge_rules    = bpe_merge_rules_,
                       .byte_token_ids = byte_token_ids_,
                       .whole_words    = whole_words_};
    std::size_t boundary_cursor     = 0;
    const auto boundary_end_through = [&](std::size_t offset) {
        std::size_t end = boundary_cursor;
        while (end < boundaries.size() && boundaries[end].offset <= offset) { ++end; }
        return end;
    };
    const auto append_ordinary = [&](std::size_t begin, std::size_t end) {
        const std::size_t request_end = boundary_end_through(end);
        const bool complete =
            append_ordinary_text(encoded, text.substr(begin, end - begin), begin,
                                 std::span<const IndexedByteBoundary>(boundaries)
                                     .subspan(boundary_cursor, request_end - boundary_cursor),
                                 bpe, options.max_tokens, scratch, span_cache_.get());
        boundary_cursor = request_end;
        return complete;
    };

    if (!options.parse_added_tokens) {
        (void)append_ordinary(0, text.size());
        return encoded;
    }

    std::size_t ordinary_begin = 0;
    std::size_t pos            = 0;
    while (pos < text.size()) {
        const AddedToken* match_token = nullptr;
        const auto& candidates = added_token_candidates_[static_cast<unsigned char>(text[pos])];
        for (const std::size_t index : candidates) {
            const AddedToken& token = added_tokens_[index];
            if (token.content.size() <= text.size() - pos &&
                text.compare(pos, token.content.size(), token.content) == 0 &&
                !text::overlaps(literal_spans, pos, pos + token.content.size())) {
                match_token = &token;
                break;
            }
        }

        if (match_token == nullptr) {
            ++pos;
            continue;
        }

        if (!append_ordinary(ordinary_begin, pos)) { return encoded; }
        // An ordinary span whose last token exactly fills the cap still reports success (RX-416), but the
        // added token that follows would be one past it; the boundaries beyond the kept prefix stay unset.
        if (encoded.input_ids.size() >= options.max_tokens) { return encoded; }

        const std::size_t token_end      = pos + match_token->content.size();
        const std::size_t stable_frontier = encoded.input_ids.size();
        while (boundary_cursor < boundaries.size() &&
               boundaries[boundary_cursor].offset < token_end) {
            encoded.boundaries[boundaries[boundary_cursor].index] = TokenBoundaryResult{
                .exact_frontier = std::nullopt, .stable_frontier = stable_frontier};
            ++boundary_cursor;
        }
        encoded.input_ids.push_back(match_token->id);
        // The retained token's end is mapped even at the cap; boundaries inside omitted text stay unset.
        while (boundary_cursor < boundaries.size() &&
               boundaries[boundary_cursor].offset == token_end) {
            encoded.boundaries[boundaries[boundary_cursor].index] =
                TokenBoundaryResult{.exact_frontier  = encoded.input_ids.size(),
                                    .stable_frontier = encoded.input_ids.size()};
            ++boundary_cursor;
        }
        // At the cap with input left, a later token is omitted.
        if (encoded.input_ids.size() == options.max_tokens && token_end != text.size()) { return encoded; }
        pos            = token_end;
        ordinary_begin = pos;
    }
    (void)append_ordinary(ordinary_begin, text.size());
    return encoded;
}

std::string Tokenizer::decode_bytes(std::span<const int> ids, DecodeOptions options) const {
    std::string text;
    const std::size_t terminal_stop_index =
        (!ids.empty() && is_stop_token_id(options.stop_token_ids, ids.back())) ? ids.size() - 1
                                                                               : ids.size();

    text.reserve(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const int id = ids[i];
        if (i == terminal_stop_index) { continue; }
        text += decode_token_bytes(id, options.skip_special_tokens);
    }
    return text;
}

std::string Tokenizer::decode(std::span<const int> ids, DecodeOptions options) const {
    std::string text = decode_bytes(ids, std::move(options));
    (void)uni::utf8_codepoints(text, "Tokenizer::decode reconstructed output");
    return text;
}

DecodedTokenView Tokenizer::decoded_token(int id) const {
    if (id < 0) {
        throw std::invalid_argument("Tokenizer::decode received negative token id " +
                                    std::to_string(id));
    }
    const auto index = static_cast<std::size_t>(id);
    if (index >= decoded_token_bytes_.size() || index >= valid_token_ids_.size() ||
        !valid_token_ids_.at(index)) {
        throw std::out_of_range("Tokenizer::decode token id " + std::to_string(id) +
                                " is outside loaded vocabulary");
    }
    return DecodedTokenView{.bytes   = decoded_token_bytes_[index],
                            .special = special_token_ids_[index]};
}

std::string_view Tokenizer::decode_token_bytes(int id, bool skip_special_tokens) const {
    const DecodedTokenView token = decoded_token(id);
    return skip_special_tokens && token.special ? std::string_view{} : token.bytes;
}

bool Tokenizer::is_special_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < special_token_ids_.size() &&
           special_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_valid_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < valid_token_ids_.size() &&
           valid_token_ids_[static_cast<std::size_t>(id)];
}

const AddedToken* Tokenizer::find_added_token(std::string_view content) const noexcept {
    const auto found =
        std::find_if(added_tokens_.begin(), added_tokens_.end(),
                     [&](const AddedToken& token) { return token.content == content; });
    return found == added_tokens_.end() ? nullptr : &*found;
}

bool Tokenizer::has_exact_token_domain(std::size_t size) const noexcept {
    return valid_token_ids_.size() == size &&
           std::find(valid_token_ids_.begin(), valid_token_ids_.end(), false) ==
               valid_token_ids_.end();
}

} // namespace infernix::text
