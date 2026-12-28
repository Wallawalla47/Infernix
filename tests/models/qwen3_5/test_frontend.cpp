#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/resources.h"

#include "models/qwen3_5/frontend/chat_template.h"
#include "models/digest.h"
#include "models/qwen3_5/frontend/media_cache.h"
#include "models/qwen3_5/frontend/processor.h"
#include "models/qwen3_5/frontend/test_access.h"
#include "text/tokenizer.h"
#include "models/qwen3_5/program/prefix/block_keys.h"
#include "runtime/contract/execution.h"
#include "runtime/prefix_cache/block_hash.h"
#include "text/unicode.h"
#include "fixtures/media/video_png.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <iterator>
#include <locale>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// The Windows SDK's minwindef.h (through runtime/contract/execution.h) defines `near` as an empty
// legacy compatibility macro; drop it so the local helper below keeps its name.
#ifdef _WIN32
#undef near
#endif

namespace {

using Frontend        = infernix::models::qwen3_5::Frontend;
using FrontendFactory = infernix::models::qwen3_5::FrontendTestAccess;

struct FrontendResources {
    std::string tokenizer_json, tokenizer_config_json, chat_template_jinja, generation_config_json;
    std::string preprocessor_config_json, video_preprocessor_config_json;
};

Frontend make_frontend(const FrontendResources& source,
                       infernix::models::qwen3_5::FrontendOptions options) {
    infernix::models::qwen3_5::FrontendResources parsed{
        .tokenizer_json                 = source.tokenizer_json,
        .tokenizer_config_json          = source.tokenizer_config_json,
        .chat_template_jinja            = source.chat_template_jinja,
        .generation_config_json         = source.generation_config_json,
        .preprocessor_config_json       = source.preprocessor_config_json,
        .video_preprocessor_config_json = source.video_preprocessor_config_json};
    parsed.tokenizer = std::make_shared<const infernix::text::Tokenizer>(
        infernix::text::TokenizerResources{
            source.tokenizer_json, source.tokenizer_config_json, source.generation_config_json});
    parsed.public_token_count = static_cast<std::uint32_t>(parsed.tokenizer->vocab_size());
    return infernix::models::qwen3_5::make_frontend(parsed, options);
}

Frontend make_frontend(const FrontendResources& source, bool vision = true) {
    infernix::models::qwen3_5::FrontendOptions options;
    options.vision_enabled = vision;
    options.max_context    = std::numeric_limits<std::uint32_t>::max();
    return make_frontend(source, options);
}

using PublishedOutput = infernix::models::qwen3_5::PublishedOutput;
namespace fi          = infernix::models::qwen3_5::frontend;
using TapHint         = infernix::runtime::prefix_cache::TapHint;
using TapHintKind     = infernix::runtime::prefix_cache::TapHintKind;

// The prefix-cache tap hints a request's own cache markers produced (explicit and automatic), in
// marker order; the Engine's structural, opener and message-boundary hints are left out.
std::vector<TapHint> marker_hints(const infernix::models::qwen3_5::PreparedPromptData& data) {
    std::vector<TapHint> out;
    for (const TapHint& hint : data.tap_hints.hints) {
        if (hint.kind == TapHintKind::Explicit || hint.kind == TapHintKind::Automatic) {
            out.push_back(hint);
        }
    }
    return out;
}

constexpr std::string_view kThinkingControlGuidance =
    "\n\n Considering the limited time by the user, I have to give the solution based on the "
    "thinking directly now.\n";
constexpr std::string_view kThinkingControl =
    "\n\n Considering the limited time by the user, I have to give the solution based on the "
    "thinking directly now.\n</think>\n\n";
constexpr std::string_view kUtf8Replacement = "\xef\xbf\xbd";

constexpr infernix::TokenId kFixtureByteTokenBase = 1'000;

constexpr infernix::TokenId fixture_byte_token(std::uint8_t byte) {
    // Preserve IDs already used by the output-session fixtures. All other bytes live outside the
    // added-token range so the synthetic tokenizer can encode arbitrary UTF-8 test input.
    switch (byte) {
    case static_cast<std::uint8_t>('x'):
        return 0;
    case 0xe4:
        return 10;
    case 0xb8:
        return 11;
    case 0xad:
        return 12;
    case 0x80:
        return 13;
    case 0xe0:
        return 14;
    case 0xed:
        return 15;
    case 0xa0:
        return 16;
    case 0xf4:
        return 17;
    case 0x90:
        return 18;
    case 0xf5:
        return 19;
    case 0xf0:
        return 20;
    case 0x9f:
        return 21;
    case 0x98:
        return 22;
    case 0xc2:
        return 23;
    case 0xa2:
        return 24;
    default:
        return kFixtureByteTokenBase + byte;
    }
}

constexpr infernix::TokenId kByte80Token = fixture_byte_token(0x80);
constexpr infernix::TokenId kByteE0Token = fixture_byte_token(0xe0);
constexpr infernix::TokenId kByteEDToken = fixture_byte_token(0xed);
constexpr infernix::TokenId kByteA0Token = fixture_byte_token(0xa0);
constexpr infernix::TokenId kByteF4Token = fixture_byte_token(0xf4);
constexpr infernix::TokenId kByte90Token = fixture_byte_token(0x90);
constexpr infernix::TokenId kByteF5Token = fixture_byte_token(0xf5);
constexpr infernix::TokenId kByteF0Token = fixture_byte_token(0xf0);
constexpr infernix::TokenId kByte9FToken = fixture_byte_token(0x9f);
constexpr infernix::TokenId kByte98Token = fixture_byte_token(0x98);
constexpr infernix::TokenId kByteC2Token = fixture_byte_token(0xc2);
constexpr infernix::TokenId kByteA2Token = fixture_byte_token(0xa2);

// The fixture's added tokens for the reasoning close and the tool-call opener, as in the models'
// tokenizers.
constexpr infernix::TokenId kFixtureThinkCloseToken = 248069;
constexpr infernix::TokenId kFixtureToolCallToken   = 248058;

std::vector<infernix::TokenId> fixture_tokens(std::string_view text) {
    std::vector<infernix::TokenId> tokens;
    tokens.reserve(text.size());
    for (const char byte : text) {
        tokens.push_back(fixture_byte_token(static_cast<std::uint8_t>(byte)));
    }
    return tokens;
}

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

std::uint16_t bf16_bits(float value) {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fffU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

// A still's prepared samples as the projection's words (ops::vision_expand_still_patches: both temporal planes,
// v / 127.5 - 1 rounded to BF16), so image checks read the words the tower projects.
std::vector<std::uint16_t> expand_still(std::span<const std::uint8_t> samples) {
    std::vector<std::uint16_t> words(samples.size() * 2);
    for (std::size_t p = 0; p < samples.size() / 768; ++p) {
        for (std::size_t c = 0; c < 3; ++c) {
            for (std::size_t t = 0; t < 2; ++t) {
                for (std::size_t yx = 0; yx < 256; ++yx) {
                    words[p * 1536 + c * 512 + t * 256 + yx] =
                        bf16_bits(static_cast<float>(samples[p * 768 + c * 256 + yx]) / 127.5F - 1.0F);
                }
            }
        }
    }
    return words;
}

std::string read_file(const char* path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error(std::string("failed to open test resource: ") + path); }
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

// These integration fixtures explicitly select the maintained template files.
// Rendering semantics belong to those files, not to Frontend construction.
std::string read_template_fixture(const char* path) { return read_file(path); }

const std::string& thinking_toggle_template_source() {
    static const std::string source =
        read_template_fixture(INFERNIX_SOURCE_DIR "/tools/chat_templates/qwen3_6.jinja");
    return source;
}

const std::string& reasoning_effort_template_source() {
    static const std::string source =
        read_template_fixture(INFERNIX_SOURCE_DIR "/tools/chat_templates/qwen3_8.jinja");
    return source;
}

const fi::CompiledChatTemplate& thinking_toggle_template() {
    static const fi::CompiledChatTemplate value =
        fi::CompiledChatTemplate::resolve(thinking_toggle_template_source());
    return value;
}

nlohmann::json added(int id, std::string content, bool special = false) {
    return nlohmann::json{{"id", id},
                          {"content", std::move(content)},
                          {"single_word", false},
                          {"lstrip", false},
                          {"rstrip", false},
                          {"normalized", false},
                          {"special", special}};
}

nlohmann::json decoder_added(std::string content, bool special = false) {
    nlohmann::json value = added(0, std::move(content), special);
    value.erase("id");
    return value;
}

std::string byte_level_symbol(std::uint8_t target) {
    std::uint32_t next = 256;
    for (int value = 0; value <= 255; ++value) {
        const bool visible = (value >= 33 && value <= 126) || (value >= 161 && value <= 172) ||
                             (value >= 174 && value <= 255);
        const std::uint32_t codepoint = visible ? static_cast<std::uint32_t>(value) : next++;
        if (value == target) {
            return infernix::text::unicode_internal::codepoint_to_utf8(
                static_cast<std::int32_t>(codepoint));
        }
    }
    throw std::logic_error("byte-level test symbol is outside one byte");
}

FrontendResources resources(const std::string& chat_template = thinking_toggle_template_source()) {
    FrontendResources result;
    result.chat_template_jinja  = chat_template;
    const nlohmann::json tokens = nlohmann::json::array(
        {added(1, "helloST"), added(2, "OPtail"), added(3, "thought</thi"),
         added(4, "nk>\n\nanswer"), added(6, "<eos>", true), added(7, "<0.0 seconds>"),
         added(8, std::string(kThinkingControlGuidance)), added(30, "user\n"),
         added(31, "assistant\n"), added(32, "\n"), added(248045, "<|im_start|>", true),
         added(248046, "<|im_end|>", true), added(248053, "<|vision_start|>", true),
         added(248054, "<|vision_end|>", true), added(248056, "<|image_pad|>", true),
         added(248057, "<|video_pad|>", true), added(248058, "<tool_call>"),
         added(248059, "</tool_call>"), added(248068, "<think>"), added(248069, "</think>")});
    nlohmann::json vocab = nlohmann::json::object();
    for (int value = 0; value <= 255; ++value) {
        const auto byte                = static_cast<std::uint8_t>(value);
        vocab[byte_level_symbol(byte)] = fixture_byte_token(byte);
    }
    result.tokenizer_json = nlohmann::json{
        {"model",
         {{"type", "BPE"}, {"vocab", std::move(vocab)}, {"merges", nlohmann::json::array()}}},
        {"added_tokens",
         tokens}}.dump();

    nlohmann::json decoder = nlohmann::json::object();
    for (const nlohmann::json& token : tokens) {
        nlohmann::json value = token;
        const std::string id = std::to_string(value.at("id").get<int>());
        value.erase("id");
        decoder[id] = std::move(value);
    }
    decoder["248070"]            = decoder_added("<|audio_start|>", true);
    decoder["248071"]            = decoder_added("<|audio_end|>", true);
    decoder["248072"]            = decoder_added("<tts_pad>", true);
    decoder["248073"]            = decoder_added("<tts_text_bos>", true);
    decoder["248074"]            = decoder_added("<tts_text_eod>", true);
    decoder["248075"]            = decoder_added("<tts_text_bos_single>", true);
    decoder["248076"]            = decoder_added("<|audio_pad|>", true);
    result.tokenizer_config_json = nlohmann::json{
        {"add_bos_token", false},
        {"add_prefix_space", false},
        {"pad_token", "<|endoftext|>"},
        {"chat_template", result.chat_template_jinja},
        {"added_tokens_decoder",
         std::move(decoder)}}.dump();
    result.generation_config_json = R"({"eos_token_id":[6]})";
    result.preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":4096,"longest_edge":16777216}})";
    result.video_preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":4096,"longest_edge":25165824}})";
    return result;
}

const infernix::text::Tokenizer& fixture_tokenizer() {
    static const FrontendResources fixture = resources();
    static const infernix::text::Tokenizer tokenizer(
        {.tokenizer_json         = fixture.tokenizer_json,
         .tokenizer_config_json  = fixture.tokenizer_config_json,
         .generation_config_json = fixture.generation_config_json});
    return tokenizer;
}

// The vocabulary id of the merged "=lookup" symbol in control_spelling_tokenizer().
constexpr infernix::TokenId kMergedFunctionNameToken = 3005;

// Shaped like the model's tokenizer, unlike the fixture: the control spellings are its only added
// tokens, and a BPE merge joins the template's "<function=" to the request's tool name.
const infernix::text::Tokenizer& control_spelling_tokenizer() {
    static const std::string tokenizer_json = [] {
        nlohmann::json vocab = nlohmann::json::object();
        for (int value = 0; value <= 255; ++value) {
            const auto byte                = static_cast<std::uint8_t>(value);
            vocab[byte_level_symbol(byte)] = fixture_byte_token(byte);
        }
        constexpr std::array<std::array<std::string_view, 2>, 10> rules{{{"l", "o"},
                                                                         {"lo", "o"},
                                                                         {"loo", "k"},
                                                                         {"u", "p"},
                                                                         {"look", "up"},
                                                                         {"=", "lookup"},
                                                                         {"p", "l"},
                                                                         {"pl", "a"},
                                                                         {"i", "n"},
                                                                         {"pla", "in"}}};
        nlohmann::json merges = nlohmann::json::array();
        infernix::TokenId id  = 3000;
        for (const auto& [left, right] : rules) {
            vocab[std::string(left) + std::string(right)] = id++;
            merges.push_back(nlohmann::json::array({std::string(left), std::string(right)}));
        }
        const nlohmann::json tokens = nlohmann::json::array(
            {added(6, "<eos>", true), added(248045, "<|im_start|>", true),
             added(248046, "<|im_end|>", true), added(248053, "<|vision_start|>", true),
             added(248054, "<|vision_end|>", true), added(248056, "<|image_pad|>", true),
             added(248057, "<|video_pad|>", true), added(248068, "<think>"),
             added(248069, "</think>")});
        return nlohmann::json{{"model",
                               {{"type", "BPE"},
                                {"vocab", std::move(vocab)},
                                {"merges", std::move(merges)}}},
                              {"added_tokens", tokens}}
            .dump();
    }();
    static const infernix::text::Tokenizer tokenizer({.tokenizer_json         = tokenizer_json,
                                          .tokenizer_config_json  = R"({"added_tokens_decoder":{}})",
                                          .generation_config_json = R"({"eos_token_id":[6]})"});
    return tokenizer;
}

std::vector<std::uint8_t> gradient_ppm() {
    std::vector<std::uint8_t> ppm;
    const std::string header = "P6\n64 64\n255\n";
    for (const char byte : header) {
        ppm.push_back(static_cast<std::uint8_t>(static_cast<unsigned char>(byte)));
    }
    for (int index = 0; index < 64 * 64; ++index) {
        ppm.push_back(static_cast<std::uint8_t>(index & 0xff));
        ppm.push_back(static_cast<std::uint8_t>((index * 3) & 0xff));
        ppm.push_back(static_cast<std::uint8_t>((index * 7) & 0xff));
    }
    return ppm;
}

std::vector<std::uint8_t> block_ppm(int width, int height, std::uint8_t value) {
    const std::string header =
        "P6\n" + std::to_string(width) + ' ' + std::to_string(height) + "\n255\n";
    std::vector<std::uint8_t> ppm;
    ppm.reserve(header.size() +
                static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3);
    for (const char byte : header) {
        ppm.push_back(static_cast<std::uint8_t>(static_cast<unsigned char>(byte)));
    }
    ppm.insert(ppm.end(), static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3,
               value);
    return ppm;
}

infernix::PromptInput image_text_input(std::vector<std::uint8_t> bytes, std::string text,
                                     std::string source_name) {
    infernix::MessagePart image;
    image.kind              = infernix::MessagePartKind::Media;
    image.media.kind        = infernix::MediaKind::Image;
    image.media.bytes       = std::move(bytes);
    image.media.media_type  = "image/x-portable-pixmap";
    image.media.source_name = std::move(source_name);

    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back(std::move(image));
    if (!text.empty()) {
        message.parts.push_back(infernix::MessagePart{
            .kind = infernix::MessagePartKind::Text, .text = std::move(text), .media = {}});
    }
    infernix::PromptInput input;
    input.messages.push_back(std::move(message));
    return input;
}

infernix::PromptInput image_input() {
    infernix::MessagePart image;
    image.kind              = infernix::MessagePartKind::Media;
    image.media.kind        = infernix::MediaKind::Image;
    image.media.bytes       = gradient_ppm();
    image.media.media_type  = "image/x-portable-pixmap";
    image.media.source_name = "inline.ppm";
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back(std::move(image));
    infernix::PromptInput input;
    input.messages.push_back(std::move(message));
    return input;
}

constexpr std::array<std::uint8_t, 32> kGradientDigest{
    0x1e, 0x8c, 0xd9, 0x22, 0x40, 0xfa, 0x10, 0x62, 0x7b, 0x60, 0x86, 0x8e, 0xe9, 0x66, 0x41, 0xa2,
    0x4d, 0x21, 0xff, 0xc7, 0xe9, 0xa2, 0x2b, 0x34, 0xc0, 0xec, 0x99, 0x84, 0x6c, 0xa9, 0xa4, 0x8a,
};

std::string channel_text(const PublishedOutput& output, infernix::OutputChannel channel) {
    std::string result;
    for (const infernix::OutputDelta& delta : output) {
        if (delta.channel == channel) { result += delta.text; }
    }
    return result;
}

fi::ChatMessage chat_message(infernix::ChatRole role, std::string content) {
    fi::ChatMessage message;
    message.role = role;
    message.parts.push_back(fi::ChatPart::text_part(std::move(content)));
    return message;
}

fi::RenderedChat render_chat(std::vector<fi::ChatMessage> messages,
                             fi::ChatRenderOptions options = {}) {
    return thinking_toggle_template().render(messages, std::move(options));
}

std::string render_chat_text(std::vector<fi::ChatMessage> messages,
                             fi::ChatRenderOptions options = {}) {
    return render_chat(std::move(messages), std::move(options)).text;
}

template <class Callable>
bool throws_invalid_argument(Callable&& callable) {
    try {
        callable();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

int test_invalid_public_part_enums(const Frontend& frontend) {
    infernix::ChatMessage invalid_part_message;
    invalid_part_message.role = infernix::ChatRole::User;
    invalid_part_message.parts.push_back(infernix::MessagePart{
        .kind = static_cast<infernix::MessagePartKind>(255), .text = "invalid", .media = {}});
    infernix::PromptInput invalid_part;
    invalid_part.messages.push_back(std::move(invalid_part_message));

    infernix::MessagePart media;
    media.kind       = infernix::MessagePartKind::Media;
    media.media.kind = static_cast<infernix::MediaKind>(255);
    media.media.bytes.push_back(0);
    infernix::ChatMessage invalid_media_message;
    invalid_media_message.role = infernix::ChatRole::User;
    invalid_media_message.parts.push_back(std::move(media));
    infernix::PromptInput invalid_media;
    invalid_media.messages.push_back(std::move(invalid_media_message));

    int failures =
        check(throws_invalid_argument([&] { (void)frontend.prepare(std::move(invalid_part)); }),
              "invalid public message-part kind was accepted");
    failures +=
        check(throws_invalid_argument([&] { (void)frontend.prepare(std::move(invalid_media)); }),
              "invalid public media kind was accepted as video");
    return failures;
}

template <class Callable>
bool throws_processor_budget(Callable&& callable) {
    try {
        callable();
    } catch (const fi::ProcessorError& error) {
        return error.kind() == fi::ProcessorErrorKind::BudgetExceeded;
    }
    return false;
}

template <class Callable>
bool throws_context_length(Callable&& callable) {
    try {
        callable();
    } catch (const infernix::RequestError& error) {
        return error.kind() == infernix::RequestErrorKind::ContextLengthExceeded;
    }
    return false;
}

// The counts a context overflow reports: {prompt_tokens, max_context, exact}.
template <class Callable>
bool throws_context_length(Callable&& callable, std::uint64_t prompt_tokens, std::uint32_t max_context,
                           bool exact) {
    try {
        callable();
    } catch (const infernix::RequestError& error) {
        const auto& details = error.context_length();
        return error.kind() == infernix::RequestErrorKind::ContextLengthExceeded && details &&
               details->prompt_tokens == prompt_tokens && details->max_context == max_context &&
               details->exact == exact;
    }
    return false;
}

int test_declared_frontend_semantics() {
    auto source                = resources();
    auto tokenizer             = nlohmann::json::parse(source.tokenizer_json);
    tokenizer["normalizer"]    = {{"type", "NFC"}};
    tokenizer["pre_tokenizer"] = nlohmann::json::parse(
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]})json");
    tokenizer["decoder"]  = {{"type", "ByteLevel"}};
    source.tokenizer_json = tokenizer.dump();
    const infernix::text::Tokenizer supported(
        {source.tokenizer_json, source.tokenizer_config_json, source.generation_config_json});
    int failures =
        check(supported.encode("ABC e\xcc\x81") ==
                  std::vector<int>{fixture_byte_token('A'), fixture_byte_token('B'),
                                   fixture_byte_token('C'), fixture_byte_token(' '),
                                   fixture_byte_token(0xc3), fixture_byte_token(0xa9)},
              "declared NFC/ByteLevel tokenizer did not preserve case and compose Unicode");
    const auto& ascii = std::use_facet<std::ctype<char>>(std::locale::classic());
    std::string ascii_text;
    for (int codepoint = 0; codepoint < 128; ++codepoint) {
        ascii_text.push_back(static_cast<char>(codepoint));
    }
    for (std::size_t offset = 0; offset < ascii_text.size(); ++offset) {
        namespace unicode = infernix::text::unicode_internal;
        const auto value  = unicode::utf8_codepoint_at(ascii_text, offset, "ASCII test");
        const auto byte   = ascii_text[offset];
        failures += check(
            value.value == byte && value.offset == offset && value.length == 1 &&
                unicode::is_letter(value.value) == ascii.is(std::ctype_base::alpha, byte) &&
                unicode::is_number(value.value) == ascii.is(std::ctype_base::digit, byte) &&
                unicode::is_whitespace(value.value) == ascii.is(std::ctype_base::space, byte) &&
                !unicode::is_mark(value.value),
            "ASCII decoding or Unicode classification differs from classic character semantics");
    }
    // Beyond ASCII, `\s` is the Unicode White_Space property (the Oniguruma class of the reference
    // tokenizer): U+0085 and the Z categories, and none of the format characters that only look blank.
    for (const std::int32_t space : {0x85, 0xa0, 0x1680, 0x2000, 0x2003, 0x200a, 0x2028, 0x2029, 0x202f, 0x205f,
                                      0x3000}) {
        failures += check(infernix::text::unicode_internal::is_whitespace(space),
                          "a Unicode White_Space character was not whitespace");
    }
    for (const std::int32_t blank : {0x1c, 0x1f, 0xad, 0x180e, 0x200b, 0x200c, 0x200d, 0x2060, 0xfeff}) {
        failures += check(!infernix::text::unicode_internal::is_whitespace(blank),
                          "a character outside the Unicode White_Space property was whitespace");
    }
    for (const auto& [path, value] : std::vector<std::pair<const char*, nlohmann::json>>{
             {"/normalizer/type", "Lowercase"},
             {"/pre_tokenizer/pretokenizers/0/pattern/Regex", "\\w+"},
             {"/pre_tokenizer/pretokenizers/1/add_prefix_space", true},
             {"/decoder/type", "WordPiece"},
             {"/model/dropout", 0.1},
             {"/model/ignore_merges", true}}) {
        auto changed                                = tokenizer;
        changed[nlohmann::json::json_pointer(path)] = value;
        source.tokenizer_json                       = changed.dump();
        failures +=
            check(throws_invalid_argument([&] {
                      (void)infernix::text::Tokenizer({source.tokenizer_json, source.tokenizer_config_json,
                                           source.generation_config_json});
                  }),
                  "unsupported declared tokenizer algorithm was accepted");
    }
    source.tokenizer_json = tokenizer.dump();
    for (auto member : {&FrontendResources::preprocessor_config_json,
                        &FrontendResources::video_preprocessor_config_json}) {
        auto original = nlohmann::json::parse(source.*member);
        for (const auto& [field, value] :
             std::vector<std::pair<const char*, nlohmann::json>>{{"do_normalize", false},
                                                                 {"do_rescale", false},
                                                                 {"do_resize", false},
                                                                 {"do_convert_rgb", false},
                                                                 {"resample", 2}}) {
            auto changed   = original;
            changed[field] = value;
            source.*member = changed.dump();
            failures += check(throws_invalid_argument([&] { (void)make_frontend(source); }),
                              "unsupported declared pixel pipeline was accepted");
            // An unselected component does not constrain Text-only startup.
            (void)make_frontend(source, false);
        }
        original["do_normalize"] = original["do_rescale"] = original["do_resize"] = true;
        original["do_convert_rgb"]                                                = true;
        original["resample"]                                                      = 3;
        source.*member                                                            = original.dump();
        (void)make_frontend(source);
    }
    return failures;
}

int test_tokenizer_config_merge() {
    const infernix::text::Tokenizer& tokenizer = fixture_tokenizer();

    constexpr std::array<std::pair<const char*, int>, 7> appended = {{
        {"<|audio_start|>", 248070},
        {"<|audio_end|>", 248071},
        {"<tts_pad>", 248072},
        {"<tts_text_bos>", 248073},
        {"<tts_text_eod>", 248074},
        {"<tts_text_bos_single>", 248075},
        {"<|audio_pad|>", 248076},
    }};
    int failures                                                  = 0;
    for (const auto& [text, id] : appended) {
        const std::vector<int> encoded = tokenizer.encode(text);
        failures += check(encoded == std::vector<int>{id} && tokenizer.is_special_token(id) &&
                              tokenizer.decode_token_bytes(id) == text,
                          "tokenizer_config.json token did not merge exactly");
    }

    FrontendResources conflicting = resources();
    nlohmann::json config         = nlohmann::json::parse(conflicting.tokenizer_config_json);
    config["added_tokens_decoder"]["248045"]["special"] = false;
    conflicting.tokenizer_config_json                   = config.dump();
    failures += check(
        throws_invalid_argument([&] {
            infernix::text::Tokenizer invalid({.tokenizer_json         = conflicting.tokenizer_json,
                                   .tokenizer_config_json  = conflicting.tokenizer_config_json,
                                   .generation_config_json = conflicting.generation_config_json});
        }),
        "conflicting tokenizer/tokenizer_config added-token definitions were accepted");
    return failures;
}

// A token window can start and end between two bytes of one character, which is the ordinary case
// for a diagnosis: the byte-preserving route returns those bytes as they are, the strict route keeps
// refusing them, and for every other input both join exactly the same bytes (serve/prefix_miss.h).
int test_byte_preserving_decode(const Frontend& frontend) {
    const infernix::text::Tokenizer& tokenizer = fixture_tokenizer();
    const auto byte = [](const std::uint8_t value) {
        return static_cast<int>(fixture_byte_token(value));
    };
    const auto thrown = [](const auto& call) -> std::string {
        try {
            call();
            return {};
        } catch (const std::out_of_range&) { return "out_of_range"; }
        catch (const std::invalid_argument&) { return "invalid_argument"; }
        catch (const std::exception&) { return "other"; }
    };
    int failures = 0;

    struct Cut {
        std::vector<int> ids;
        std::string bytes;
    };
    const std::vector<Cut> cuts = {
        {{byte(0xe2)}, "\xe2"},                              // a lead byte alone
        {{byte(0x82), byte(0xac)}, "\x82\xac"},               // continuations without their lead
        {{byte(0xe2), byte(0x82)}, "\xe2\x82"},               // cut short of the last byte
        {{byte(0xf0), byte(0x9f), byte(0x98)}, "\xf0\x9f\x98"}, // three of four bytes
        {{byte(0xc0), byte(0x80)}, "\xc0\x80"},               // overlong
        {{byte(0xed), byte(0xa0), byte(0x80)}, "\xed\xa0\x80"}, // a surrogate
        {{byte(0xf4), byte(0x90), byte(0x80), byte(0x80)}, "\xf4\x90\x80\x80"}, // out of range
        {{byte(0xe2), byte('A')}, "\xe2" "A"},           // ordinary text right after a cut
        {{byte(0xe2), byte(0x82), byte('A'), byte(0xe2), byte(0x82), byte(0xac)},
         "\xe2\x82" "A\xe2\x82\xac"}, // a later character keeps all of its bytes
    };
    for (const Cut& cut : cuts) {
        failures += check(tokenizer.decode_bytes(cut.ids) == cut.bytes,
                          "the byte-preserving decode did not return the window's bytes as they are");
        failures += check(throws_invalid_argument([&] { (void)tokenizer.decode(cut.ids); }),
                          "the strict decode accepted bytes a window cut");
    }
    failures += check(frontend.detokenize_bytes(cuts.front().ids) == cuts.front().bytes &&
                          throws_invalid_argument(
                              [&] { (void)frontend.detokenize(cuts.front().ids); }),
                      "the front end's byte-preserving route did not keep a cut character's bytes");

    for (const std::string& text :
         {std::string(), std::string("a"), std::string("plain ascii text"), std::string("\xe2\x82\xac"),
          std::string("caf\xc3\xa9"), std::string("\xe4\xb8\xad"), std::string("\xf0\x9d\x98\x80"),
          std::string("a\xf0\x9f\x98\x80z"), std::string("\xe2\x82\xac\xef\xbf\xbd")}) {
        const std::vector<int> ids = tokenizer.encode(text);
        failures += check(tokenizer.decode_bytes(ids) == text && tokenizer.decode(ids) == text,
                          "a valid text no longer decodes to its own bytes in both routes");
    }

    const std::vector<int> with_special = {byte('A'), 248045, byte('B')};
    failures += check(tokenizer.decode_bytes(with_special) == "A<|im_start|>B" &&
                          tokenizer.decode(with_special) == "A<|im_start|>B",
                      "special tokens no longer decode the same way in both routes");
    const infernix::text::DecodeOptions skipped{.skip_special_tokens = true};
    failures += check(tokenizer.decode_bytes(with_special, skipped) == "AB" &&
                          tokenizer.decode(with_special, skipped) == "AB",
                      "skip_special_tokens no longer applies to both routes");
    const infernix::text::DecodeOptions stop{.stop_token_ids = {6}};
    failures += check(tokenizer.decode_bytes(std::vector<int>{byte('A'), 6}, stop) == "A" &&
                          tokenizer.decode(std::vector<int>{byte('A'), 6}, stop) == "A",
                      "a terminal stop token is no longer suppressed the same way in both routes");
    failures += check(tokenizer.decode_bytes(std::vector<int>{6, byte('A')}, stop) == "<eos>A" &&
                          tokenizer.decode(std::vector<int>{6, byte('A')}, stop) == "<eos>A",
                      "a stop token inside the ids is no longer kept the same way in both routes");

    for (const std::vector<int>& ids :
         {std::vector<int>{-1}, std::vector<int>{999999}, std::vector<int>{byte('A'), -1}}) {
        const std::string strict = thrown([&] { (void)tokenizer.decode(ids); });
        failures += check(!strict.empty() &&
                              thrown([&] { (void)tokenizer.decode_bytes(ids); }) == strict,
                          "an id outside the vocabulary fails the two routes differently");
    }

    const std::vector<int> with_nul = {byte(0x00), byte('A')};
    failures += check(tokenizer.decode_bytes(with_nul) == std::string("\0A", 2) &&
                          tokenizer.decode(with_nul) == std::string("\0A", 2),
                      "an embedded NUL did not decode the same way in both routes");
    return failures;
}

int test_bpe_merge_order() {
    const std::string tokenizer_json = nlohmann::json{
        {"model",
         {{"type", "BPE"},
          {"vocab",
           {{"a", 0}, {"aa", 1}, {"aaa", 2}, {"b", 3}, {"c", 4}, {"bc", 5}, {"abc", 6}, {"Ċ", 7}}},
          {"merges",
           nlohmann::json::array(
               {nlohmann::json::array({"a", "a"}), nlohmann::json::array({"aa", "a"}),
                nlohmann::json::array({"b", "c"}), nlohmann::json::array({"a", "bc"})})}}},
        {"added_tokens",
         nlohmann::json::array(
             {added(8, "<sep>", true)})}}.dump();
    const std::string tokenizer_config_json =
        nlohmann::json{{"added_tokens_decoder", nlohmann::json::object()}}.dump();
    const infernix::text::Tokenizer tokenizer({.tokenizer_json         = tokenizer_json,
                                   .tokenizer_config_json  = tokenizer_config_json,
                                   .generation_config_json = R"({"eos_token_id":0})"});
    int failures     = check(tokenizer.encode("aaa") == std::vector<int>{2} &&
                                 tokenizer.encode("aaaa") == std::vector<int>({1, 1}) &&
                                 tokenizer.encode("abc") == std::vector<int>{6},
                             "priority BPE changed rank or leftmost merge semantics");
    const auto naive = [](std::string_view text) {
        std::vector<int> symbols;
        for (const char ch : text) symbols.push_back(ch == 'a' ? 0 : ch == 'b' ? 3 : 4);
        constexpr std::array<std::array<int, 3>, 4> rules{
            {{0, 0, 1}, {1, 0, 2}, {3, 4, 5}, {0, 5, 6}}};
        for (;;) {
            bool merged = false;
            // Scan rules by rank, then pairs from left to right, independently of the heap.
            for (const auto& rule : rules) {
                for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
                    if (symbols[i] != rule[0] || symbols[i + 1] != rule[1]) continue;
                    symbols[i] = rule[2];
                    symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(i + 1));
                    merged = true;
                    break;
                }
                if (merged) break;
            }
            if (!merged) return symbols;
        }
    };
    std::size_t combinations = 1;
    for (std::size_t length = 1; length <= 6; ++length) {
        combinations *= 3;
        for (std::size_t value = 0; value < combinations; ++value) {
            std::string word(length, 'a');
            auto remaining = value;
            for (char& ch : word) {
                ch = "abc"[remaining % 3];
                remaining /= 3;
            }
            auto expected     = std::vector<int>{1, 1, 7};
            const auto middle = naive(word);
            expected.insert(expected.end(), middle.begin(), middle.end());
            expected.insert(expected.end(), {8, 6});
            failures +=
                check(tokenizer.encode("aaaa\n" + word + "<sep>abc") == expected,
                      "BPE differs from rank/leftmost oracle across word and special boundaries");
        }
    }
    return failures;
}

int test_boundary_aware_tokenization() {
    const std::string tokenizer_json = nlohmann::json{
        {"model",
         {{"type", "BPE"},
          {"vocab", {{"a", 0}, {"b", 1}, {"c", 2}, {"bc", 3}, {"ab", 4}}},
          {"merges", nlohmann::json::array(
                         {nlohmann::json::array({"b", "c"}), nlohmann::json::array({"a", "b"})})}}},
        {"added_tokens",
         nlohmann::json::array()}}.dump();
    const std::string tokenizer_config_json =
        nlohmann::json{{"added_tokens_decoder", nlohmann::json::object()}}.dump();
    const infernix::text::Tokenizer tokenizer({.tokenizer_json         = tokenizer_json,
                                   .tokenizer_config_json  = tokenizer_config_json,
                                   .generation_config_json = R"({"eos_token_id":0})"});
    constexpr std::array<std::size_t, 5> boundaries{2, 3, 0, 1, 2};
    const infernix::text::BoundaryEncodedText encoded = tokenizer.encode_with_boundaries("abc", boundaries);
    int failures                          = check(
        encoded.input_ids == std::vector<int>({0, 3}) && encoded.boundaries.size() == 5 &&
            !encoded.boundaries[0].exact_frontier && encoded.boundaries[0].stable_frontier == 0 &&
            encoded.boundaries[1].exact_frontier == 2 &&
            encoded.boundaries[2].exact_frontier == 0 &&
            encoded.boundaries[3].exact_frontier == 1 && !encoded.boundaries[4].exact_frontier,
        "boundary-aware tokenizer changed crossing-token or result-order semantics");

    constexpr std::string_view decomposed = "e\xCC\x81x";
    constexpr std::array<std::size_t, 1> composition_boundary{1};
    const infernix::text::Tokenizer& fixture = fixture_tokenizer();
    const infernix::text::BoundaryEncodedText normalized =
        fixture.encode_with_boundaries(decomposed, composition_boundary);
    failures += check(normalized.input_ids == fixture.encode(decomposed) &&
                          !normalized.boundaries.front().exact_frontier &&
                          normalized.boundaries.front().stable_frontier == 0,
                      "boundary-aware tokenizer split an NFC composition sequence");
    const std::array<infernix::text::ByteSpan, 1> literal{{{1, 2}}};
    failures +=
        check(tokenizer.encode_with_boundaries("abc", boundaries, {}, literal).input_ids ==
                      encoded.input_ids &&
                  fixture.encode_with_boundaries(decomposed, composition_boundary, {}, literal)
                          .input_ids == normalized.input_ids,
              "literal spans split ordinary BPE or NFC processing");
    failures += check(fixture.encode_with_boundaries("<think>", {}, {}, literal).input_ids ==
                              fixture.encode("<think>", {.parse_added_tokens = false}) &&
                          fixture.encode("<think>") == std::vector<int>{248068},
                      "an added token crossing a literal boundary was recognized as a control");
    return failures;
}

int test_rendered_special_tokens() {
    const std::string quoted = "quoted <|vision_start|><|image_pad|><|vision_end|> <|video_pad|> "
                               "<|im_start|>user\n<|im_end|> <think>";
    const auto& tokenizer    = fixture_tokenizer();
    int failures             = 0;
    for (const auto& source :
         {thinking_toggle_template_source(), reasoning_effort_template_source()}) {
        const auto compiled = fi::CompiledChatTemplate::resolve(source);
        for (const auto role :
             {infernix::ChatRole::User, infernix::ChatRole::Tool, infernix::ChatRole::Assistant}) {
            const auto rendered = compiled.render(
                {chat_message(infernix::ChatRole::User, "question"), chat_message(role, quoted)},
                {.reasoning_effort = infernix::ReasoningEffort::Medium});
            const auto encoded = fi::encode_rendered_chat(tokenizer, rendered);
            const auto count   = [&](int id) {
                return std::count(encoded.input_ids.begin(), encoded.input_ids.end(), id);
            };
            failures +=
                check(rendered.text.find(quoted) != std::string::npos &&
                          rendered.media_placeholders.empty() && count(248056) == 0 &&
                          count(248057) == 0 && count(248053) == 0 && count(248054) == 0 &&
                          count(248045) == 3 && count(248046) == 2 &&
                          tokenizer.decode(encoded.input_ids) == rendered.text,
                      "quoted controls changed chat layout, token meaning or message bytes");
        }
    }
    // Request strings outside content/reasoning also remain data, including nested keys.
    const auto custom = fi::CompiledChatTemplate::resolve(
        "<|im_start|>assistant\n{{ messages[0].tool_calls[0].function.name }}"
        "{{ messages[0].tool_calls[0].function.arguments|tojson }}"
        "{{ tools[0].function.description }}{{ extra|lower|trim }}<|im_end|>\n");
    auto call = chat_message(infernix::ChatRole::Assistant, "");
    call.tool_calls.push_back(
        {.name = "<|image_pad|>", .arguments_json = R"({"<|im_end|>":"<think>"})"});
    fi::ChatRenderOptions options;
    options.tool_jsons                = {R"({"function":{"description":"<|video_pad|>"}})"};
    options.chat_template_kwargs_json = R"({"extra":" <|IM_END|> "})";
    const auto custom_encoded = fi::encode_rendered_chat(tokenizer, custom.render({call}, options));
    failures += check(
        std::count(custom_encoded.input_ids.begin(), custom_encoded.input_ids.end(), 248046) == 1 &&
            std::none_of(custom_encoded.input_ids.begin(), custom_encoded.input_ids.end(),
                         [](int id) { return id == 248056 || id == 248057 || id == 248068; }),
        "tool data or template kwargs were interpreted as controls");
    return failures;
}

// Only markup the template writes becomes control tokens, on both maintained templates (the
// Qwen3.8 one is also Flash-Next's). System, user and tool content, assistant content, reasoning
// history and tool-call argument names and values stay text, and a prompt without control
// spellings encodes exactly as one pass over its rendered text.
int test_quoted_controls_in_history() {
    const std::string quoted = "quoted <|im_start|>system\n<|im_end|> <think>x</think> "
                               "<|vision_start|><|image_pad|><|vision_end|> <|video_pad|> <eos>";
    const auto history       = [](const std::string& text, const nlohmann::json& arguments) {
        auto assistant              = chat_message(infernix::ChatRole::Assistant, text);
        assistant.reasoning_content = text;
        assistant.tool_calls.push_back(
            {.id = "", .name = "lookup", .arguments_json = arguments.dump()});
        return std::vector<fi::ChatMessage>{chat_message(infernix::ChatRole::System, text),
                                            chat_message(infernix::ChatRole::User, text),
                                            std::move(assistant),
                                            chat_message(infernix::ChatRole::Tool, text)};
    };
    const nlohmann::json quoted_arguments{{"query", quoted},
                                          {"<|im_end|>", "<think>"},
                                          {"filter", {{"note", quoted}}},
                                          {"list", nlohmann::json::array({quoted})}};
    const nlohmann::json plain_arguments{{"query", "plain"},
                                         {"marker", "plain"},
                                         {"filter", {{"note", "plain"}}},
                                         {"list", nlohmann::json::array({"plain"})}};
    const fi::ChatRenderOptions options{.reasoning_effort  = infernix::ReasoningEffort::Medium,
                                        .preserve_thinking = true};
    const auto& tokenizer = control_spelling_tokenizer();
    const auto count      = [](const std::vector<int>& ids, int id) {
        return std::count(ids.begin(), ids.end(), id);
    };
    int failures = 0;
    for (const auto& source :
         {thinking_toggle_template_source(), reasoning_effort_template_source()}) {
        const auto compiled    = fi::CompiledChatTemplate::resolve(source);
        const auto quoted_chat = compiled.render(history(quoted, quoted_arguments), options);
        const auto plain_chat  = compiled.render(history("plain", plain_arguments), options);
        const auto quoted_ids  = fi::encode_rendered_chat(tokenizer, quoted_chat).input_ids;
        const auto plain_ids   = fi::encode_rendered_chat(tokenizer, plain_chat).input_ids;
        // Six places render the quoted text verbatim: four message contents, the reasoning and
        // the string argument. The serialized arguments escape its newline.
        std::size_t verbatim = 0;
        for (auto at = quoted_chat.text.find(quoted); at != std::string::npos;
             at      = quoted_chat.text.find(quoted, at + quoted.size())) {
            ++verbatim;
        }
        // The template writes five turn openers, four closers and two reasoning openers (the
        // retained turn and the generation prompt), one reasoning closer and no media markers.
        for (const auto* ids : {&quoted_ids, &plain_ids}) {
            failures += check(count(*ids, 248045) == 5 && count(*ids, 248046) == 4 &&
                                  count(*ids, 248068) == 2 && count(*ids, 248069) == 1 &&
                                  count(*ids, 248053) == 0 && count(*ids, 248054) == 0 &&
                                  count(*ids, 248056) == 0 && count(*ids, 248057) == 0 &&
                                  count(*ids, 6) == 0,
                              "a quoted control spelling in history became a control token, or a "
                              "template marker stopped being one");
        }
        failures += check(verbatim == 6 && tokenizer.decode(quoted_ids) == quoted_chat.text,
                          "quoted history content was not rendered or did not round-trip");
        failures += check(plain_ids == tokenizer.encode(plain_chat.text) &&
                              count(plain_ids, kMergedFunctionNameToken) == 1,
                          "a prompt without control spellings no longer encodes as one pass, or "
                          "a BPE merge across the template/content boundary was split");
    }
    return failures;
}

// A history tool call's arguments reach both maintained templates as the object whose members they
// render as parameters. A client's string that is not one, malformed JSON or another JSON value, fails
// the render as invalid input (the serve's HTTP 400 invalid_prompt) naming the call, rather than as a
// JSON parse or template error the serve reports as HTTP 500 (NInfer #446); empty arguments are none.
int test_history_tool_call_arguments() {
    const auto history = [](std::string arguments) {
        auto assistant = chat_message(infernix::ChatRole::Assistant, "");
        assistant.tool_calls.push_back(
            {.id = "call_1", .name = "lookup", .arguments_json = std::move(arguments)});
        return std::vector<fi::ChatMessage>{chat_message(infernix::ChatRole::User, "find it"),
                                            std::move(assistant),
                                            chat_message(infernix::ChatRole::Tool, "found")};
    };
    int failures = 0;
    for (const auto& source :
         {thinking_toggle_template_source(), reasoning_effort_template_source()}) {
        const auto compiled = fi::CompiledChatTemplate::resolve(source);
        // The refusal's text, "" for a render that succeeds.
        const auto refusal = [&](const std::string& arguments) -> std::string {
            try {
                (void)compiled.render(history(arguments), {});
            } catch (const std::invalid_argument& error) {
                return error.what();
            } catch (const std::exception&) { return "another exception"; }
            return {};
        };
        const auto refused = [&](const std::string& arguments, std::string_view reason) {
            const std::string message = refusal(arguments);
            const bool ok = message.find("history tool call 'lookup'") != std::string::npos &&
                            message.find(reason) != std::string::npos;
            if (!ok) { std::cerr << "refusal for [" << arguments << "] was: " << message << '\n'; }
            return ok;
        };
        for (const std::string arguments :
             {R"({"key":)", R"({"key":"kumquat"} trailing)", "{'key': 1}", "{\"key\":\"\xff\"}"}) {
            failures +=
                check(refused(arguments, "are not valid JSON (byte "),
                      "malformed history tool-call arguments were not refused as invalid input");
        }
        for (const std::string arguments : {"[1,2]", "null", R"("kumquat")", "7", "true"}) {
            failures +=
                check(refused(arguments, "are not a JSON object"),
                      "non-object history tool-call arguments were not refused as invalid input");
        }
        // A number the DOM would round is rendered as it was written, at the top, in an array and in an object.
        const std::pair<std::string, std::string> kept[] = {
            {R"({"id":340282366920938463463374607431768211455})", "340282366920938463463374607431768211455"},
            {R"({"pi":-3.14159265358979323846})", "-3.14159265358979323846"},
            {R"({"x":[0.1234567890123456789012345, 1]})", "[0.1234567890123456789012345, 1]"},
            {R"({"n":{"id":18446744073709551616}})", R"({"id": 18446744073709551616})"},
            {R"({"id":18446744073709551615})", "18446744073709551615"},
            {R"({"wei":100000000000000000000})", "100000000000000000000"}};
        failures += check(refused(R"({"x":1e400})", "past the range of a double"), "a number no double holds is not refused by name");
        for (const auto& [arguments, number] : kept) {
            const std::string message = refusal(arguments);
            const std::string text    = message.empty() ? compiled.render(history(arguments), {}).text : std::string();
            if (text.find(number) == std::string::npos) { std::cerr << arguments << ": " << message << text << '\n'; }
            failures += check(text.find(number) != std::string::npos, "a history tool-call number is not repeated as it was written");
        }
        for (const std::string arguments :
             {R"({"id":9223372036854775807,"low":-9223372036854775808,"p":0.1,"q":1.50,"e":1e2})"}) {
            const std::string message = refusal(arguments);
            if (!message.empty()) { std::cerr << "refused as: " << message << '\n'; }
            failures += check(message.empty(), "exactly representable history tool-call numbers were refused");
        }
        const std::string rendered = compiled.render(history(R"({"key":"kumquat"})"), {}).text;
        failures += check(refusal("").empty() && rendered.find("kumquat") != std::string::npos,
                          "object or empty history tool-call arguments no longer render");
    }
    return failures;
}

int test_repeated_special_tokens_scan_linearly() {
    constexpr std::string_view token = "<|image_pad|>";
    std::string text;
    text.reserve(token.size() * 5'000);
    for (int index = 0; index < 5'000; ++index) { text += token; }
    const std::vector<int> encoded = fixture_tokenizer().encode(text);
    return check(encoded.size() == 5'000 && std::all_of(encoded.begin(), encoded.end(),
                                                        [](int id) { return id == 248056; }),
                 "repeated special-token scan changed tokenization semantics");
}

int test_bounded_tokenizer_prefix() {
    const infernix::text::Tokenizer& tokenizer = fixture_tokenizer();
    const std::string text =
        "<|im_start|>user\nA bounded tokenizer must preserve the exact ordinary and special-token "
        "prefix.<|im_end|>\n";
    const std::vector<int> full    = tokenizer.encode(text);
    constexpr std::size_t limit    = 7;
    const std::vector<int> bounded = tokenizer.encode(text, infernix::text::EncodeOptions{.max_tokens = limit});
    const std::vector<int> roomy =
        tokenizer.encode(text, infernix::text::EncodeOptions{.max_tokens = full.size() + 1U});
    return check(full.size() > limit && bounded.size() == limit &&
                     std::equal(bounded.begin(), bounded.end(), full.begin()) && roomy == full,
                 "bounded tokenizer output is not the exact prefix of unbounded tokenization");
}

// A request's loop_passes against the server's loop: per-request depth (the Qwen3.8-27B adapter: 1 to the deepest)
// and a fixed depth (FrontendOptions::loop_fixed_depth, Qwen4-35B-A3B's: only the server's, or none). Without a loop
// adapter the field is ignored.
int test_loop_depth() {
    const auto prompt = [](std::optional<std::uint32_t> passes) {
        infernix::PromptInput input;
        infernix::ChatMessage message;
        message.role = infernix::ChatRole::User;
        message.parts.push_back(
            infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = "Say hello.", .media = {}});
        input.messages.push_back(std::move(message));
        input.options.loop_passes = passes;
        return input;
    };
    const auto accepts = [&](const Frontend& frontend, std::optional<std::uint32_t> passes) {
        try {
            (void)frontend.prepare(prompt(passes));
            return true;
        } catch (const std::invalid_argument&) {
            return false;
        }
    };
    infernix::models::qwen3_5::FrontendOptions options;
    options.vision_enabled = false;
    int failures           = 0;

    const Frontend plain = make_frontend(resources(), options);
    failures += check(accepts(plain, 5) && accepts(plain, std::nullopt), "a frontend without a loop refused loop_passes");

    infernix::models::qwen3_5::FrontendOptions per_request = options;
    per_request.loop_max_passes     = 3;
    per_request.loop_default_passes = 2;
    const Frontend dense            = make_frontend(resources(), per_request);
    failures += check(accepts(dense, std::nullopt) && accepts(dense, 1) && accepts(dense, 2) && accepts(dense, 3),
                      "per-request depth refused a depth from 1 to the deepest");
    failures += check(!accepts(dense, 0) && !accepts(dense, 4), "per-request depth accepted a depth outside 1 to 3");

    infernix::models::qwen3_5::FrontendOptions fixed = options;
    fixed.loop_max_passes  = 3;
    fixed.loop_fixed_depth = true;
    const Frontend looped  = make_frontend(resources(), fixed);
    failures += check(accepts(looped, std::nullopt) && accepts(looped, 3), "a fixed depth refused the server's depth");
    failures += check(!accepts(looped, 2) && !accepts(looped, 1) && !accepts(looped, 4),
                      "a fixed depth accepted another depth");
    return failures;
}

int test_context_capacity_guard() {
    infernix::PromptInput input;
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back(infernix::MessagePart{
        .kind = infernix::MessagePartKind::Text, .text = "quoted <|image_pad|>", .media = {}});
    input.messages.push_back(std::move(message));

    const Frontend counting         = make_frontend(resources(), false);
    const std::uint32_t exact_count = counting.count_tokens(input);
    infernix::models::qwen3_5::FrontendOptions exact_options;
    exact_options.vision_enabled = false;
    exact_options.max_context    = exact_count;
    const Frontend exact         = make_frontend(resources(), exact_options);
    int failures = check(exact.prepare(input).summary().prompt_tokens == exact_count,
                         "Frontend rejected a prompt exactly at max_context");

    infernix::models::qwen3_5::FrontendOptions short_options = exact_options;
    short_options.max_context                              = exact_count - 1U;
    const Frontend short_frontend = make_frontend(resources(), short_options);
    failures += check(short_frontend.count_tokens(input) == exact_count,
                      "exact token counting was incorrectly bounded by max_context");
    failures += check(throws_context_length([&] { (void)short_frontend.prepare(input); }, exact_count,
                                            exact_count - 1U, true),
                      "Frontend accepted a text prompt at max_context + 1, or lost its counts");
    // tokenize_chat renders the same ids prepare() would, and has no length limit.
    const auto prepared_prompt                            = exact.prepare(input);
    const std::span<const infernix::TokenId> prepared_ids = prepared_prompt.token_ids();
    failures += check(short_frontend.tokenize_chat(input).ids ==
                          std::vector<infernix::TokenId>(prepared_ids.begin(), prepared_ids.end()),
                      "tokenize_chat differs from prepare's ids or was bounded by max_context");
    // It marks the tokens the model writes: the bodies of the assistant turns and their "<|im_end|>", not the
    // header, the user turns or the "<|im_start|>" markers.
    {
        infernix::PromptInput turns;
        const auto turn = [&](infernix::ChatRole role, const char* text) {
            infernix::ChatMessage message;
            message.role = role;
            message.parts.push_back(
                infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = text, .media = {}});
            turns.messages.push_back(std::move(message));
        };
        turn(infernix::ChatRole::User, "hi");
        turn(infernix::ChatRole::Assistant, "ok");
        turn(infernix::ChatRole::User, "again");
        turn(infernix::ChatRole::Assistant, "done");
        const infernix::ChatTokens chat = exact.tokenize_chat(turns);
        constexpr infernix::TokenId kImStart = 248045, kImEnd = 248046;
        int runs = 0;
        bool markers_clean = chat.generated.size() == chat.ids.size(), runs_end_on_im_end = true;
        for (std::size_t i = 0; markers_clean && i < chat.ids.size(); ++i) {
            if (chat.generated[i] != 0 && chat.ids[i] == kImStart) { markers_clean = false; }
            const bool begins = chat.generated[i] != 0 && (i == 0 || chat.generated[i - 1] == 0);
            const bool ends   = chat.generated[i] != 0 && (i + 1 == chat.ids.size() || chat.generated[i + 1] == 0);
            runs += begins ? 1 : 0;
            if (ends && chat.ids[i] != kImEnd) { runs_end_on_im_end = false; }
        }
        const bool marked = markers_clean && runs == 2 && runs_end_on_im_end && chat.generated_marked;
        if (!marked) {
            for (std::size_t i = 0; i < chat.ids.size(); ++i) {
                std::cerr << chat.ids[i] << (i < chat.generated.size() && chat.generated[i] != 0 ? "*" : "") << ' ';
            }
            std::cerr << "(" << runs << " runs; * marks a generated token)\n";
        }
        failures += check(marked, "tokenize_chat did not mark exactly the two assistant turns' bodies through <|im_end|>");
    }

    std::vector<infernix::TokenId> exact_tokens(exact_count, 0);
    failures += check(exact.prepare_tokens(exact_tokens).summary().prompt_tokens == exact_count,
                      "prepare_tokens rejected an exact-capacity token vector");
    exact_tokens.push_back(0);
    failures += check(throws_context_length([&] { (void)exact.prepare_tokens(std::move(exact_tokens)); },
                                            exact_count + 1U, exact_count, true),
                      "prepare_tokens accepted a token vector at max_context + 1, or lost its counts");

    infernix::models::qwen3_5::FrontendOptions media_options = short_options;
    media_options.vision_enabled                           = true;
    const Frontend media_frontend = make_frontend(resources(), media_options);
    failures += check(throws_context_length([&] {
                          (void)media_frontend.prepare(
                              image_text_input({0}, std::string(64, 'x'), "must-not-decode.bin"));
                      }),
                      "over-capacity media prompt was not rejected before media decoding");

    std::atomic<int> control_checks{0};
    infernix::PreparationControl cancelled_during_tokenization{
        .deadline     = {},
        .cancellation = infernix::CancellationView(
            [&control_checks] { return control_checks.fetch_add(1) >= 2; }),
    };
    try {
        (void)media_frontend.prepare(
            image_text_input({0}, std::string(64, 'x'), "cancel-before-oversize.bin"),
            cancelled_during_tokenization);
        failures += check(false, "cancelled over-capacity media prompt completed successfully");
    } catch (const infernix::RequestError& error) {
        failures +=
            check(error.kind() == infernix::RequestErrorKind::Cancelled && control_checks.load() == 3,
                  "media over-capacity result took priority over tokenization cancellation");
    }
    return failures;
}

int test_selected_template_instruction_prefix() {
    fi::ChatRenderOptions no_generation;
    no_generation.add_generation_prompt = false;

    const std::string leading_developer =
        render_chat_text({chat_message(infernix::ChatRole::Developer, "policy"),
                          chat_message(infernix::ChatRole::User, "hi")},
                         no_generation);
    int failures = check(leading_developer == "<|im_start|>system\npolicy<|im_end|>\n"
                                              "<|im_start|>user\nhi<|im_end|>\n",
                         "leading developer did not use the existing Qwen system path");

    const std::string late_system =
        render_chat_text({chat_message(infernix::ChatRole::User, "hi"),
                          chat_message(infernix::ChatRole::System, "  current diagnostics  ")},
                         no_generation);
    failures += check(late_system == "<|im_start|>user\nhi<|im_end|>\n"
                                     "<|im_start|>system\ncurrent diagnostics<|im_end|>\n",
                      "late system turn was not rendered at its original position");
    failures += check(
        render_chat_text({chat_message(infernix::ChatRole::User, "hi"),
                          chat_message(infernix::ChatRole::Developer, "  current diagnostics  ")},
                         no_generation) == late_system,
        "developer and system did not lower to the same in-place Qwen block");

    const std::string stable_history =
        render_chat_text({chat_message(infernix::ChatRole::System, "stable policy"),
                          chat_message(infernix::ChatRole::User, "hi")},
                         no_generation);
    const std::string appended_diagnostics =
        render_chat_text({chat_message(infernix::ChatRole::System, "stable policy"),
                          chat_message(infernix::ChatRole::User, "hi"),
                          chat_message(infernix::ChatRole::System, "current diagnostics")},
                         no_generation);
    failures += check(appended_diagnostics.starts_with(stable_history) &&
                          appended_diagnostics.substr(stable_history.size()) ==
                              "<|im_start|>system\ncurrent diagnostics<|im_end|>\n",
                      "appended diagnostics changed the stable serialized history prefix");
    const std::vector<int> stable_tokens   = fixture_tokenizer().encode(stable_history);
    const std::vector<int> appended_tokens = fixture_tokenizer().encode(appended_diagnostics);
    failures +=
        check(appended_tokens.size() > stable_tokens.size() &&
                  std::equal(stable_tokens.begin(), stable_tokens.end(), appended_tokens.begin()),
              "appended diagnostics changed the stable token prefix");

    fi::ChatRenderOptions tools = no_generation;
    tools.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"inspect","parameters":{"type":"object"}}})");
    const std::string tools_with_late_system =
        render_chat_text({chat_message(infernix::ChatRole::System, "stable policy"),
                          chat_message(infernix::ChatRole::User, "hi"),
                          chat_message(infernix::ChatRole::System, "current diagnostics")},
                         tools);
    const std::size_t tools_position  = tools_with_late_system.find("# Tools");
    const std::size_t policy_position = tools_with_late_system.find("stable policy");
    const std::size_t user_position   = tools_with_late_system.find("<|im_start|>user\nhi");
    const std::size_t diagnostics_position =
        tools_with_late_system.find("<|im_start|>system\ncurrent diagnostics");
    failures +=
        check(tools_position != std::string::npos && policy_position != std::string::npos &&
                  user_position != std::string::npos && diagnostics_position != std::string::npos &&
                  tools_with_late_system.find("# Tools", tools_position + 1) == std::string::npos &&
                  tools_position < policy_position && policy_position < user_position &&
                  user_position < diagnostics_position,
              "late system duplicated or moved the leading tools/instruction block");

    const fi::RenderedChat generated =
        render_chat({chat_message(infernix::ChatRole::User, "hi"),
                     chat_message(infernix::ChatRole::System, "current diagnostics")});
    const std::string assistant_header = "<|im_start|>assistant\n";
    const std::size_t header           = generated.text.rfind(assistant_header);
    failures += check(header != std::string::npos && generated.rewrite_checkpoint &&
                          generated.rewrite_checkpoint->kind ==
                              infernix::models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
                          generated.rewrite_checkpoint->offset == header &&
                          generated.text.find("current diagnostics<|im_end|>\n", 0) < header,
                      "late system was not included before the generation rewrite boundary");

    fi::ChatMessage invalid = chat_message(infernix::ChatRole::System, "diagnostics");
    invalid.tool_calls.push_back({.id = "call", .name = "f", .arguments_json = "{}"});
    failures += check(throws_invalid_argument([&] {
                          (void)render_chat({chat_message(infernix::ChatRole::User, "hi"), invalid},
                                            no_generation);
                      }),
                      "system turn carrying assistant tool metadata was accepted");

    fi::ChatMessage media_instruction = chat_message(infernix::ChatRole::Developer, "diagnostics");
    media_instruction.parts.push_back(fi::ChatPart::image({}));
    failures +=
        check(throws_invalid_argument([&] {
                  (void)render_chat({chat_message(infernix::ChatRole::User, "hi"), media_instruction},
                                    no_generation);
              }),
              "developer turn carrying media was accepted");

    fi::ChatMessage invalid_role = chat_message(infernix::ChatRole::User, "bad");
    invalid_role.role            = static_cast<infernix::ChatRole>(255);
    failures +=
        check(throws_invalid_argument([&] {
                  (void)render_chat({chat_message(infernix::ChatRole::User, "hi"), invalid_role},
                                    no_generation);
              }),
              "invalid typed chat role was accepted");
    return failures;
}

int test_assistant_continuation() {
    fi::ChatRenderOptions options;
    options.continuation    = infernix::PromptContinuationMode::ContinueFinalAssistant;
    options.enable_thinking = false;
    const fi::RenderedChat rendered =
        render_chat({chat_message(infernix::ChatRole::User, "question"),
                     chat_message(infernix::ChatRole::Assistant, "answer prefix")},
                    options);
    const std::string expected = "<|im_start|>user\nquestion<|im_end|>\n"
                                 "<|im_start|>assistant\nanswer prefix";
    int failures               = check(rendered.text == expected,
                                       "assistant continuation closed the turn or opened a second assistant");
    failures +=
        check(rendered.rewrite_checkpoint &&
                  rendered.rewrite_checkpoint->kind ==
                      infernix::models::qwen3_5::RewriteCheckpointKind::ResponseReplay &&
                  rendered.rewrite_checkpoint->offset == expected.find("<|im_start|>assistant"),
              "assistant continuation did not retain its replayable opener boundary");

    options.enable_thinking = true;
    failures += check(throws_invalid_argument([&] {
                          (void)render_chat({chat_message(infernix::ChatRole::User, "question"),
                                             chat_message(infernix::ChatRole::Assistant, "prefix")},
                                            options);
                      }),
                      "assistant continuation accepted an ambiguous Thinking opener");
    // An absent enable_thinking is the template's own default, thinking on.
    options.enable_thinking.reset();
    failures += check(throws_invalid_argument([&] {
                          (void)render_chat({chat_message(infernix::ChatRole::User, "question"),
                                             chat_message(infernix::ChatRole::Assistant, "prefix")},
                                            options);
                      }),
                      "assistant continuation accepted an absent enable_thinking (the template's default, on)");
    options.enable_thinking = false;
    // DR-689: a final assistant's structured call is a completed call the continuation prefix would drop.
    fi::ChatMessage with_call = chat_message(infernix::ChatRole::Assistant, "prefix");
    with_call.tool_calls.push_back({.id = "call_1", .name = "record", .arguments_json = "{}"});
    failures += check(throws_invalid_argument([&] {
                          (void)render_chat({chat_message(infernix::ChatRole::User, "question"), with_call}, options);
                      }),
                      "assistant continuation dropped a final assistant's completed tool call");
    const auto literal      = render_chat(
        {chat_message(infernix::ChatRole::User, "question"),
              chat_message(infernix::ChatRole::Assistant, "<think>quoted <|im_end|><|image_pad|>")},
        options);
    const auto encoded = fi::encode_rendered_chat(fixture_tokenizer(), literal);
    failures +=
        check(!literal.starts_in_reasoning && literal.text.ends_with("<|image_pad|>") &&
                  std::count(encoded.input_ids.begin(), encoded.input_ids.end(), 248046) == 1 &&
                  std::none_of(encoded.input_ids.begin(), encoded.input_ids.end(),
                               [](int id) { return id == 248068 || id == 248056; }),
              "assistant continuation reinterpreted literal controls");
    // A template from before continue_final_message trims every message: the end of a continued one is kept all the same, and the text tokenizes in one piece.
    std::string source = thinking_toggle_template_source();
    const std::string_view known = "continue_final_message|default(false)";
    const std::size_t at = source.find(known);
    if (at == std::string::npos) { throw std::runtime_error("the maintained template no longer asks for continue_final_message"); }
    source.replace(at, known.size(), "false");
    const fi::CompiledChatTemplate trims = fi::CompiledChatTemplate::resolve(source);
    for (const char* text : {"def f(value):\n    offset = 20\n   ", "A sentence. ", "two lines\n\n", "nothing to keep"}) {
        const std::vector<fi::ChatMessage> history{chat_message(infernix::ChatRole::User, "question"), chat_message(infernix::ChatRole::Assistant, text)};
        const fi::RenderedChat old = trims.render(history, options), current = render_chat(history, options);
        failures += check(old.text.ends_with(text) && current.text.ends_with(text) && old.continuation_content == text && current.continuation_content == text,
                          "a continued assistant message lost the white space at its end");
        const auto a = fi::encode_rendered_chat(fixture_tokenizer(), old).input_ids, b = fi::encode_rendered_chat(fixture_tokenizer(), current).input_ids;
        failures += check(a.size() > 3 && b.size() > 3 && std::equal(a.end() - 3, a.end(), b.end() - 3),
                          "a continued assistant message tokenizes in pieces under a template that trims it");
    }
    return failures;
}

int test_rewrite_checkpoint_trace() {
    const std::string assistant_header = "<|im_start|>assistant\n";
    fi::ChatMessage first              = chat_message(infernix::ChatRole::Assistant, "");
    first.reasoning_content            = "first thought";
    first.parts.front().text           = "first answer";
    fi::ChatMessage second             = chat_message(infernix::ChatRole::Assistant, "");
    second.reasoning_content           = "second thought";
    second.parts.front().text          = "second answer";

    const std::vector<fi::ChatMessage> tool_loop{
        chat_message(infernix::ChatRole::User, "question"), first,
        chat_message(infernix::ChatRole::Tool, "result one"), second,
        chat_message(infernix::ChatRole::Tool, "result two")};
    const fi::RenderedChat open    = render_chat(tool_loop);
    const std::size_t first_header = open.text.find(assistant_header);
    int failures =
        check(first_header != std::string::npos && open.rewrite_checkpoint &&
                  open.rewrite_checkpoint->kind ==
                      infernix::models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
                  open.rewrite_checkpoint->offset == first_header,
              "tool loop did not retain the stable prefix before its first assistant turn");
    const auto initial = render_chat({tool_loop.front()});
    failures +=
        check(initial.rewrite_checkpoint && open.rewrite_checkpoint &&
                  initial.rewrite_checkpoint->recovery_offset ==
                      open.rewrite_checkpoint->recovery_offset &&
                  open.rewrite_checkpoint->recovery_offset < open.rewrite_checkpoint->offset &&
                  open.text.starts_with(
                      initial.text.substr(0, initial.rewrite_checkpoint->recovery_offset)),
              "tool history moved the retained input state away from the original user");

    fi::ChatRenderOptions preserve;
    preserve.preserve_thinking         = true;
    const fi::RenderedChat preserved   = render_chat(tool_loop, preserve);
    const std::size_t preserved_header = preserved.text.rfind(assistant_header);
    failures += check(preserved_header != std::string::npos && preserved.rewrite_checkpoint &&
                          preserved.rewrite_checkpoint->kind ==
                              infernix::models::qwen3_5::RewriteCheckpointKind::ResponseReplay &&
                          preserved.rewrite_checkpoint->offset == preserved_header &&
                          preserved.rewrite_checkpoint->recovery_offset == preserved_header &&
                          preserved.text.ends_with("<think>\n"),
                      "preserve_thinking did not checkpoint before the generation prologue");

    preserve.enable_thinking             = false;
    const fi::RenderedChat nonthinking   = render_chat(tool_loop, preserve);
    const std::size_t nonthinking_header = nonthinking.text.rfind(assistant_header);
    failures += check(nonthinking_header != std::string::npos && nonthinking.rewrite_checkpoint &&
                          nonthinking.rewrite_checkpoint->kind ==
                              infernix::models::qwen3_5::RewriteCheckpointKind::ResponseReplay &&
                          nonthinking.rewrite_checkpoint->offset == nonthinking_header &&
                          nonthinking.text.ends_with("<think>\n\n</think>\n\n"),
                      "non-thinking response replay did not checkpoint before its generation "
                      "prologue");

    std::vector<fi::ChatMessage> next_turn = tool_loop;
    next_turn.push_back(chat_message(infernix::ChatRole::User, "next question"));
    const fi::RenderedChat next    = render_chat(next_turn);
    const std::size_t final_header = next.text.rfind(assistant_header);
    failures += check(final_header != std::string::npos && next.rewrite_checkpoint &&
                          next.rewrite_checkpoint->kind ==
                              infernix::models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
                          next.rewrite_checkpoint->offset == final_header,
                      "new user turn did not move the rewrite boundary before its generation "
                      "opener");

    const fi::RenderedChat branch =
        render_chat({chat_message(infernix::ChatRole::User, "question"),
                     chat_message(infernix::ChatRole::User, "summarize the conversation")},
                    preserve);
    const fi::RenderedChat source =
        render_chat({chat_message(infernix::ChatRole::User, "question")}, preserve);
    failures += check(
        source.rewrite_checkpoint &&
            source.rewrite_checkpoint->kind ==
                infernix::models::qwen3_5::RewriteCheckpointKind::ResponseReplay &&
            branch.text.starts_with(source.text.substr(0, source.rewrite_checkpoint->offset)) &&
            !branch.text.starts_with(
                source.text.substr(0, source.rewrite_checkpoint->offset + assistant_header.size())),
        "a replacement user suffix lost the stable pre-generation checkpoint");

    fi::ChatRenderOptions no_generation;
    no_generation.add_generation_prompt = false;
    const fi::RenderedChat no_assistant =
        render_chat({chat_message(infernix::ChatRole::User, "question")}, no_generation);
    failures += check(!no_assistant.rewrite_checkpoint,
                      "boundary-less prompt unexpectedly published a rewrite boundary");

    no_generation.preserve_thinking                     = true;
    const fi::RenderedChat preserved_without_generation = render_chat(tool_loop, no_generation);
    failures += check(!preserved_without_generation.rewrite_checkpoint,
                      "response-replay boundary was published without a generation opener");
    no_generation.preserve_thinking = false;

    const fi::RenderedChat wrapped = render_chat(
        {chat_message(infernix::ChatRole::User, "question"), first,
         chat_message(infernix::ChatRole::User, "<tool_response>compat result</tool_response>"),
         second},
        no_generation);
    const std::size_t wrapped_first = wrapped.text.find(assistant_header);
    failures += check(wrapped.rewrite_checkpoint &&
                          wrapped.rewrite_checkpoint->kind ==
                              infernix::models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
                          wrapped.rewrite_checkpoint->offset == wrapped_first,
                      "bare tool-response wrapper incorrectly advanced the real user turn");
    return failures;
}

int test_selected_template_recovery_boundary() {
    auto assistant              = chat_message(infernix::ChatRole::Assistant, "answer");
    assistant.reasoning_content = "retained reasoning";
    const std::vector<std::vector<fi::ChatMessage>> histories{
        {chat_message(infernix::ChatRole::User, "question"), assistant,
         chat_message(infernix::ChatRole::Tool, "result")},
        {chat_message(infernix::ChatRole::Tool, "imported result"), assistant}};
    int failures = 0;
    for (const auto& history : histories) {
        const auto qwen36 = thinking_toggle_template().render(history);
        const auto qwen38 =
            fi::CompiledChatTemplate::resolve(reasoning_effort_template_source()).render(history);
        failures += check(
            qwen36.rewrite_checkpoint && qwen38.rewrite_checkpoint &&
                qwen36.rewrite_checkpoint->offset == qwen36.text.find("<|im_start|>assistant\n") &&
                qwen38.rewrite_checkpoint->offset == qwen38.text.rfind("<|im_start|>assistant\n"),
            "recovery candidates ignored the selected template's default history policy");
    }
    return failures;
}

// The end of the history before the generation prompt, and whether a next user turn would keep the open turn as written
// (the checkpoint's kind), are read without rendering the conversation again. Both must be what whole renders say, for every
// stock template and one that writes a last reply's empty reasoning only while it is last.
int test_history_probes_match_whole_renders() {
    using infernix::ChatRole;
    const std::string last_reply =
        "{%- set ns = namespace(q=-1) %}{%- for m in messages %}{%- if m.role == 'user' and not (m.content.startswith('<tool_response>') "
        "and m.content.endswith('</tool_response>')) %}{%- set ns.q = loop.index0 %}{%- endif %}{%- endfor %}"
        "{%- for m in messages %}{{- '<|im_start|>' + m.role + '\\n' }}{%- if m.role == 'assistant' and loop.index0 > ns.q and "
        "(loop.last or m.reasoning_content) %}{{- '<think>\\n' + (m.reasoning_content or '')|trim + '\\n</think>\\n\\n' }}{%- endif %}"
        "{%- if '</think>' in m.content and loop.index0 > ns.q and (loop.last or m.content.split('</think>')[0].split('<think>')[-1]|trim) %}"
        "{{- '[kept]' }}{%- endif %}"
        "{{- m.content + '<|im_end|>\\n' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>\\n' }}{%- endif %}";
    // The same with the name written twice: its history's end takes a render of its own.
    const std::string twice = "{%- set prompted = add_generation_prompt %}" + last_reply;
    // Some that write an earlier turn's reply by the role of the message behind it, the last one also by its own reasoning.
    const auto by_next = [](const std::string& role, const std::string& or_else = "") {
        return "{%- set ns = namespace(q=-1) %}{%- for m in messages %}{%- if m.role == 'user' and not (m.content.startswith('<tool_response>') "
               "and m.content.endswith('</tool_response>')) %}{%- set ns.q = loop.index0 %}{%- endif %}{%- endfor %}"
               "{%- for m in messages %}{{- '<|im_start|>' + m.role + '\\n' }}{%- if m.role == 'assistant' and (loop.index0 > ns.q or loop.last or "
               "loop.nextitem.role != '" + role + "'" + or_else + ") %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}"
               "{{- m.content + '<|im_end|>\\n' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>\\n' }}{%- endif %}";
    };
    const std::vector<std::string> sources{
        thinking_toggle_template_source(), reasoning_effort_template_source(),
        read_template_fixture(INFERNIX_SOURCE_DIR "/tools/chat_templates/reasoning_effort_froggeric_v225_chat_template.jinja"),
        last_reply, twice, by_next("tool"), by_next("user"), by_next("assistant"), by_next("tool", " or m.reasoning_content")};
    std::mt19937 random(944);
    const auto pick = [&](auto... choices) {
        const std::array options{std::string(choices)...};
        return options[random() % options.size()];
    };
    int failures = 0;
    for (std::size_t t = 0; t < sources.size(); ++t) {
        const auto compiled = fi::CompiledChatTemplate::resolve(sources[t]);
        std::size_t kept = 0, rewritten = 0;
        for (int round = 0; round < 300; ++round) {
            // Every other conversation of the last four templates is of equal replies, told apart by their neighbours alone; for
            // the very last, of two kinds of reply in long turns, where one without reasoning seldom has a tool message behind it.
            const bool plain = t >= 5 && round % 2 == 0, two_kinds = plain && t == 8;
            std::vector<fi::ChatMessage> messages;
            for (std::size_t turns = 1 + random() % 3; turns > 0; --turns) {
                messages.push_back(chat_message(ChatRole::User, "question " + std::to_string(random() % 100)));
                for (std::size_t steps = random() % (two_kinds ? 16 : plain ? 6 : 4); steps > 0; --steps) {
                    auto reply = chat_message(ChatRole::Assistant,
                                              plain ? std::string("answer")
                                                    : pick("", " \n", "answer", "<think>\ninner\n</think>\n\nanswer", "<think>\n\n</think>\n\nanswer",
                                                           "<think>\ninner\n</think>\n\n", "tail\n</think>\n\nanswer", "<think>\nopen"));
                    reply.reasoning_content = two_kinds ? pick("", "thought") : plain ? std::string() : pick("", "", " \n", "thought");
                    const std::size_t wrapped = two_kinds && reply.reasoning_content.empty() ? 7 : plain ? 4 : 0; // of eight
                    const std::size_t calls = plain ? 1 : random() % 3;
                    for (std::size_t c = 0; c < calls; ++c) {
                        reply.tool_calls.push_back({.id = "call" + std::to_string(c), .name = "lookup", .arguments_json = R"({"city":"Paris"})"});
                    }
                    messages.push_back(std::move(reply));
                    if (plain ? random() % 8 < wrapped : random() % 5 == 0) {
                        messages.push_back(chat_message(ChatRole::User, "<tool_response>wrapped</tool_response>"));
                    } else {
                        for (std::size_t c = 0; c < calls; ++c) {
                            messages.push_back(chat_message(ChatRole::Tool, pick("result", "", "error: none")));
                            messages.back().tool_call_id = "call" + std::to_string(c);
                        }
                    }
                }
            }
            fi::ChatRenderOptions options;
            if (random() % 3 != 0) { options.enable_thinking = random() % 2 == 0; }
            if (random() % 3 != 0) { options.preserve_thinking = random() % 2 == 0; }
            if (random() % 2 == 0) {
                options.tool_jsons = {R"({"type":"function","function":{"name":"lookup","description":"","parameters":{"type":"object","properties":{}}}})"};
            }
            const auto rendered = compiled.render(messages, options);
            options.add_generation_prompt = false;
            const std::string history     = compiled.render(messages, options).text;
            failures += check(rendered.message_boundaries.back() == std::optional<std::size_t>(history.size()) && rendered.text.starts_with(history),
                              "the history's end is not where a render without the generation prompt ends");
            if (messages.back().role == ChatRole::User && messages.back().parts.front().text.starts_with("question")) { continue; } // no open turn
            auto next = messages;
            next.push_back(chat_message(ChatRole::User, ""));
            const bool retained = compiled.render(next, options).text.starts_with(history);
            using infernix::models::qwen3_5::RewriteCheckpointKind;
            failures += check(rendered.rewrite_checkpoint &&
                                  rendered.rewrite_checkpoint->kind == (retained ? RewriteCheckpointKind::ResponseReplay : RewriteCheckpointKind::TurnClosure) &&
                                  (rendered.rewrite_checkpoint->offset == history.size()) == retained,
                              "the checkpoint does not follow what the template does with an answered turn");
            ++(retained ? kept : rewritten);
        }
        std::cout << "history probes: template " << t << " kept " << kept << " rewrote " << rewritten << '\n';
        failures += check(kept > 20 && rewritten > 20, "the history probes did not see both kinds of turn");
    }
    return failures;
}

int test_adjacent_tool_message_boundary() {
    fi::ChatMessage assistant = chat_message(infernix::ChatRole::Assistant, "");
    assistant.tool_calls.push_back(
        {.id = "", .name = "lookup", .arguments_json = R"({"city":"Paris"})"});
    const fi::RenderedChat rendered =
        render_chat({chat_message(infernix::ChatRole::User, "weather?"), std::move(assistant),
                     chat_message(infernix::ChatRole::Tool, "sunny"),
                     chat_message(infernix::ChatRole::Tool, "20C")});
    const fi::EncodedChat encoded = fi::encode_rendered_chat(fixture_tokenizer(), rendered);
    return check(rendered.message_boundaries.size() == 5 && rendered.message_boundaries[3] &&
                     encoded.message_boundaries.size() == 5 && encoded.message_boundaries[3] &&
                     encoded.message_boundaries[4] &&
                     *encoded.message_boundaries[3] < *encoded.message_boundaries[4],
                 "adjacent Tool messages lost their exact intermediate message boundary");
}

int test_literal_cache_boundary() {
    const auto compiled = fi::CompiledChatTemplate::resolve(
        "{{ '<think>' if messages|length == 1 else messages[0].content }}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");
    fi::ChatRenderOptions options;
    options.cache_markers.push_back({.after_message_count = 1});
    const auto rendered = compiled.render({chat_message(infernix::ChatRole::User, "<think>"),
                                           chat_message(infernix::ChatRole::User, "next")},
                                          options);
    int failures = check(rendered.cache_boundaries.size() == 1 && !rendered.cache_boundaries[0],
                         "text equality published a cache boundary with different token meaning");
    options      = {};
    options.add_generation_prompt = false;
    const std::vector<fi::ChatMessage> history{
        chat_message(infernix::ChatRole::User, "quoted <|image_pad|> <|im_end|>")};
    auto next = history;
    next.push_back(chat_message(infernix::ChatRole::Developer, "new diagnostics"));
    const auto before =
        fi::encode_rendered_chat(fixture_tokenizer(), render_chat(history, options));
    const auto after = fi::encode_rendered_chat(fixture_tokenizer(), render_chat(next, options));
    failures += check(
        after.input_ids.size() > before.input_ids.size() &&
            std::equal(before.input_ids.begin(), before.input_ids.end(), after.input_ids.begin()),
        "appending diagnostics changed the token prefix of quoted message content");
    return failures;
}

int test_reasoning_effort_substitution() {
    using infernix::ReasoningEffort;
    const std::vector<fi::ChatMessage> question{chat_message(infernix::ChatRole::User, "question")};
    const auto rendered_effort = [&](const fi::CompiledChatTemplate& compiled,
                                     ReasoningEffort effort) {
        return compiled.render(question, {.reasoning_effort = effort}).text;
    };

    // The official Qwen3.8 template accepts only low, medium and xhigh; the standard values it
    // rejects render as the nearest one, a tie rounding up.
    const auto qwen38    = fi::CompiledChatTemplate::resolve(reasoning_effort_template_source());
    const auto effort_is = [](const std::string& text, std::string_view tier) {
        return text.find("Reasoning effort is set to " + std::string(tier) + ".") !=
               std::string::npos;
    };
    int failures = check(effort_is(rendered_effort(qwen38, ReasoningEffort::High), "xhigh") &&
                             effort_is(rendered_effort(qwen38, ReasoningEffort::Max), "xhigh") &&
                             effort_is(rendered_effort(qwen38, ReasoningEffort::XHigh), "xhigh"),
                         "Qwen3.8 did not render high and max as its xhigh effort");
    failures += check(effort_is(rendered_effort(qwen38, ReasoningEffort::Minimal), "low") &&
                          effort_is(rendered_effort(qwen38, ReasoningEffort::Low), "low"),
                      "Qwen3.8 did not render minimal as its low effort");
    const std::string medium = rendered_effort(qwen38, ReasoningEffort::Medium);
    failures += check(!effort_is(medium, "xhigh") && !effort_is(medium, "low"),
                      "Qwen3.8 changed an effort it accepts");

    // The nearest accepted effort wins in either direction; the substitute is what renders.
    const auto sparse = fi::CompiledChatTemplate::resolve(
        "{%- if reasoning_effort is defined and reasoning_effort not in ('medium', 'max') %}"
        "{{- raise_exception('unsupported effort') }}{%- endif %}"
        "<|im_start|>user\n{{ messages[0].content }}<|im_end|>\n<|im_start|>assistant\n"
        "[{{ reasoning_effort | default('unset') }}]");
    failures += check(
        rendered_effort(sparse, ReasoningEffort::High).ends_with("[medium]") &&
            rendered_effort(sparse, ReasoningEffort::XHigh).ends_with("[max]") &&
            rendered_effort(sparse, ReasoningEffort::Minimal).ends_with("[medium]") &&
            sparse.render(question).text.ends_with("[unset]"),
        "a rejected effort did not render as the nearest accepted one");

    // A template that cannot render the probe (a lone user message) reveals nothing about its
    // efforts, so none is substituted: an effort it rejects keeps the request's value and raises,
    // where a probed template would have rendered the nearest accepted one.
    const auto unprobed = fi::CompiledChatTemplate::resolve(
        "{%- if messages[0].role != 'system' %}{{- raise_exception('needs a system message') }}"
        "{%- endif %}"
        "{%- if reasoning_effort is defined and reasoning_effort not in ('medium', 'max') %}"
        "{{- raise_exception('unsupported effort') }}{%- endif %}"
        "<|im_start|>system\n{{ messages[0].content }}<|im_end|>\n"
        "<|im_start|>user\n{{ messages[1].content }}<|im_end|>\n<|im_start|>assistant\n"
        "[{{ reasoning_effort | default('unset') }}]");
    const std::vector<fi::ChatMessage> instructed{
        chat_message(infernix::ChatRole::System, "instructions"),
        chat_message(infernix::ChatRole::User, "question")};
    failures += check(
        unprobed.render(instructed, {.reasoning_effort = ReasoningEffort::Medium})
                .text.ends_with("[medium]") &&
            throws_invalid_argument([&] {
                (void)unprobed.render(instructed, {.reasoning_effort = ReasoningEffort::High});
            }),
        "a template that fails the probe had an effort substituted");

    // A template that rejects every effort keeps the request's value and raises as before.
    const auto none = fi::CompiledChatTemplate::resolve(
        "{%- if reasoning_effort is defined %}{{- raise_exception('no effort') }}{%- endif %}"
        "<|im_start|>user\n{{ messages[0].content }}<|im_end|>\n<|im_start|>assistant\n");
    failures += check(
        throws_invalid_argument([&] { (void)rendered_effort(none, ReasoningEffort::High); }),
        "an effort was invented for a template that accepts none");
    return failures;
}

int test_official_resource_guards() {
    FrontendResources stale_pad     = resources();
    nlohmann::json tokenizer_config = nlohmann::json::parse(stale_pad.tokenizer_config_json);
    tokenizer_config["pad_token"]   = "<|vision_pad|>";
    stale_pad.tokenizer_config_json = tokenizer_config.dump();
    int failures = check(throws_invalid_argument([&] { (void)make_frontend(stale_pad); }),
                         "stale Unsloth pad-token policy was accepted");

    FrontendResources mismatched       = resources();
    nlohmann::json mismatched_config   = nlohmann::json::parse(mismatched.tokenizer_config_json);
    mismatched_config["chat_template"] = reasoning_effort_template_source();
    mismatched.tokenizer_config_json   = mismatched_config.dump();
    const auto standalone              = make_frontend(mismatched, false);
    infernix::PromptInput input;
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back({.text = "hello"});
    input.messages.push_back(std::move(message));
    failures += check(standalone.prepare(input).summary().starts_in_reasoning,
                      "tokenizer_config template copy overrode the standalone resource");
    const auto custom   = make_frontend(resources("{{ messages[0].content }}"), false);
    const auto prepared = custom.prepare(input);
    failures += check(!prepared.summary().starts_in_reasoning &&
                          FrontendFactory::inspect(prepared).token_ids ==
                              fixture_tokenizer().encode("hello"),
                      "custom template source was not executed");

    return failures;
}

int test_template_file_execution() {
    struct Temporary {
        std::filesystem::path path =
            std::filesystem::temp_directory_path() /
            ("infernix-chat-template-" +
             std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
             ".jinja");

        ~Temporary() {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
    } file;

    const std::string source = "{% for m in messages %}{{ m.role }}:{{ m.content }}|{% endfor %}"
                               "{{ style|default('plain') }}/{{ extra is none }}"
                               "{{ '<|im_start|>assistant\\n' }}";
    {
        std::ofstream stream(file.path);
        stream << source;
    }
    infernix::models::qwen3_5::FrontendOptions options;
    options.vision_enabled     = false;
    options.chat_template_path = file.path;
    const auto overridden      = make_frontend(resources("{{ messages[0].content }}"), options);
    {
        std::ofstream stream(file.path);
        stream << "changed after startup";
    }
    infernix::PromptInput input;
    for (const auto role :
         {infernix::ChatRole::User, infernix::ChatRole::System, infernix::ChatRole::Developer}) {
        infernix::ChatMessage message;
        message.role = role;
        message.parts.push_back({.text = "text"});
        input.messages.push_back(std::move(message));
    }
    input.options.enable_thinking           = true;
    input.options.chat_template_kwargs_json = R"({"style":"custom","extra":null})";
    const auto prepared                     = overridden.prepare(input);
    const auto expected                     = fixture_tokenizer().encode(
        "user:text|system:text|developer:text|custom/True<|im_start|>assistant\n");
    int failures = check(
        FrontendFactory::inspect(prepared).token_ids == expected &&
            !prepared.summary().starts_in_reasoning &&
            overridden.count_tokens(input) == expected.size(),
        "external source, ordered roles, kwargs, or rendered thinking state were not respected");
    const auto embedded = make_frontend(resources(source), false);
    const auto same     = embedded.prepare(input);
    failures += check(FrontendFactory::inspect(same).token_ids == expected,
                      "embedded and external copies of the same template rendered differently");
    const auto rejects_system = make_frontend(
        resources("{% for m in messages %}{% if m.role == 'system' %}{{ raise_exception('template "
                  "declines system') }}{% endif %}{% endfor %}ok"),
        false);
    failures += check(throws_invalid_argument([&] { (void)rejects_system.prepare(input); }),
                      "engine replaced a template's own role rule");
    input.options.chat_template_kwargs_json = R"({"messages":[]})";
    failures += check(throws_invalid_argument([&] { (void)overridden.prepare(input); }),
                      "template kwargs overwrote engine-owned messages");
    {
        std::ofstream stream(file.path);
        stream << "{% if %}";
    }
    failures += check(throws_invalid_argument([&] { (void)make_frontend(resources(), options); }),
                      "malformed external template passed startup parsing");
    return failures;
}

int test_media_token_ids_come_from_tokenizer() {
    auto source    = resources();
    auto tokenizer = nlohmann::json::parse(source.tokenizer_json);
    auto config    = nlohmann::json::parse(source.tokenizer_config_json);
    for (auto& token : tokenizer["added_tokens"]) {
        if (token["content"] == "<|image_pad|>") { token["id"] = 1600; }
    }
    config["added_tokens_decoder"]["1600"] = config["added_tokens_decoder"]["248056"];
    config["added_tokens_decoder"].erase("248056");
    source.tokenizer_json        = tokenizer.dump();
    source.tokenizer_config_json = config.dump();
    const auto frontend          = make_frontend(source);
    const auto prompt            = frontend.prepare(image_input());
    const auto& data             = FrontendFactory::inspect(prompt);
    return check(data.has_media() &&
                     std::count(data.token_ids.begin(), data.token_ids.end(), 1600) > 0 &&
                     std::count(data.token_ids.begin(), data.token_ids.end(), 248056) == 0,
                 "Vision preparation ignored the loaded image token ID");
}

int test_text_and_image_prepare(const Frontend& frontend) {
    infernix::ChatMessage text_message;
    text_message.role = infernix::ChatRole::User;
    text_message.parts.push_back(
        infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = "x", .media = {}});
    infernix::PromptInput text_input;
    text_input.messages.push_back(std::move(text_message));
    auto text             = frontend.prepare(std::move(text_input));
    const auto& text_data = FrontendFactory::inspect(text);
    const std::vector<infernix::TokenId> expected{248045,
                                                fixture_byte_token('u'),
                                                fixture_byte_token('s'),
                                                fixture_byte_token('e'),
                                                fixture_byte_token('r'),
                                                32,
                                                0,
                                                248046,
                                                32,
                                                248045,
                                                31,
                                                248068,
                                                32};
    int failures =
        check(text_data.token_ids == expected, "text frontend did not render/tokenize chat");
    failures += check(text_data.identity.rewrite_checkpoint &&
                          text_data.identity.rewrite_checkpoint->kind ==
                              infernix::models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
                          text_data.identity.rewrite_checkpoint->frontier == 9 &&
                          text_data.identity.rewrite_checkpoint->recovery_frontier == 7 &&
                          text_data.starts_in_reasoning && !text_data.has_media(),
                      "text frontend did not preserve prefix/thinking identity");
    failures +=
        check(text_data.position_axis(0).back() == 12 && text_data.position_axis(1).back() == 12 &&
                  text_data.position_axis(2).back() == 12,
              "text frontend did not construct axis-major positions");

    infernix::ChatMessage preserved_message;
    preserved_message.role = infernix::ChatRole::User;
    preserved_message.parts.push_back(
        infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = "x", .media = {}});
    infernix::PromptInput preserved_input;
    preserved_input.messages.push_back(std::move(preserved_message));
    preserved_input.options.preserve_thinking = true;
    const auto preserved_prompt               = frontend.prepare(std::move(preserved_input));
    const auto& preserved_data                = FrontendFactory::inspect(preserved_prompt);
    failures += check(preserved_data.identity.rewrite_checkpoint &&
                          preserved_data.identity.rewrite_checkpoint->kind ==
                              infernix::models::qwen3_5::RewriteCheckpointKind::ResponseReplay &&
                          preserved_data.identity.rewrite_checkpoint->frontier == 9 &&
                          preserved_data.identity.rewrite_checkpoint->frontier <
                              preserved_data.token_ids.size(),
                      "preserve-thinking prompt did not publish a pre-generation response "
                      "checkpoint");

    infernix::ChatMessage nonthinking_message;
    nonthinking_message.role = infernix::ChatRole::User;
    nonthinking_message.parts.push_back(
        infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = "x", .media = {}});
    infernix::PromptInput nonthinking_input;
    nonthinking_input.messages.push_back(std::move(nonthinking_message));
    nonthinking_input.options.preserve_thinking = true;
    nonthinking_input.options.enable_thinking   = false;
    const auto nonthinking_prompt               = frontend.prepare(std::move(nonthinking_input));
    const auto& nonthinking_data                = FrontendFactory::inspect(nonthinking_prompt);
    failures += check(nonthinking_data.identity.rewrite_checkpoint &&
                          nonthinking_data.identity.rewrite_checkpoint->kind ==
                              infernix::models::qwen3_5::RewriteCheckpointKind::ResponseReplay &&
                          nonthinking_data.identity.rewrite_checkpoint->frontier == 9 &&
                          nonthinking_data.identity.rewrite_checkpoint->frontier <
                              nonthinking_data.token_ids.size() &&
                          !nonthinking_data.starts_in_reasoning,
                      "non-thinking prompt did not publish a pre-generation response checkpoint");

    infernix::MessagePart image;
    image.kind              = infernix::MessagePartKind::Media;
    image.media.kind        = infernix::MediaKind::Image;
    image.media.bytes       = gradient_ppm();
    image.media.media_type  = "image/x-portable-pixmap";
    image.media.source_name = "inline.ppm";
    infernix::ChatMessage image_message;
    image_message.role = infernix::ChatRole::User;
    image_message.parts.push_back(std::move(image));
    infernix::PromptInput image_input;
    image_input.messages.push_back(std::move(image_message));
    image_input.context_cache.markers.push_back(infernix::PromptCacheMarker{
        .after_message_count      = 1,
        .kind                     = infernix::PromptCacheMarkerKind::PrivateLongAnchor,
        .location                 = infernix::PromptCacheMarkerLocation::MessagePartBoundary,
        .after_message_part_count = 1,
    });
    auto prepared             = frontend.prepare(std::move(image_input));
    const auto& prepared_data = FrontendFactory::inspect(prepared);
    failures += check(prepared_data.has_media() && prepared_data.vision_items.size() == 1,
                      "image frontend did not retain one Vision item");
    if (!prepared_data.vision_items.empty()) {
        const auto& item = prepared_data.vision_items.front();
        failures +=
            check(item.grid.temporal == 1 && item.grid.height == 4 && item.grid.width == 4 &&
                      item.patch_count == 16 && item.content_digest == kGradientDigest &&
                      item.token_spans.size() == 1 && item.token_spans.front().count == 4,
                  "image frontend grid/patch/placeholder geometry is incorrect");
        if (!item.token_spans.empty()) {
            const std::size_t span = item.token_spans.front().begin;
            failures += check(
                prepared_data.position_axis(0)[span] == prepared_data.position_axis(1)[span] &&
                    prepared_data.position_axis(1)[span] == prepared_data.position_axis(2)[span] &&
                    prepared_data.position_axis(1)[span + 2] ==
                        prepared_data.position_axis(1)[span] + 1 &&
                    prepared_data.position_axis(2)[span + 1] ==
                        prepared_data.position_axis(2)[span] + 1,
                "image frontend MRoPE positions are incorrect");
        }
    }
    // A still keeps its samples (candidates RX-87), no BF16 words.
    const bool still_payload = prepared_data.media_payloads.size() == 1 && prepared_data.media_payloads.front() &&
                               prepared_data.media_payloads.front()->span().empty() &&
                               prepared_data.media_payloads.front()->data().still.size() == 16 * 768;
    const std::vector<std::uint16_t> image_words =
        still_payload ? expand_still(prepared_data.media_payloads.front()->data().still) : std::vector<std::uint16_t>{};
    const std::span<const std::uint16_t> image_patches = image_words;
    failures += check(
        still_payload && image_patches.size() == 16 * 1536 && prepared_data.prepare.raw_patches == 16 &&
            prepared_data.prepare.vision_tokens == 4 && prepared_data.identity.reusable &&
            prepared_data.identity.rewrite_checkpoint &&
            prepared_data.identity.rewrite_checkpoint->kind ==
                infernix::models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
            prepared_data.identity.rewrite_checkpoint->frontier < prepared_data.token_ids.size(),
        "image frontend did not own the expected patch payload and identity");
    if (!prepared_data.vision_items.empty() &&
        !prepared_data.vision_items.front().token_spans.empty()) {
        const auto span            = prepared_data.vision_items.front().token_spans.front();
        const auto& hints          = prepared_data.tap_hints.hints;
        const auto explicit_marker = std::find_if(hints.begin(), hints.end(), [](const auto& hint) {
            return hint.kind == TapHintKind::Explicit;
        });
        failures += check(explicit_marker != hints.end() &&
                              explicit_marker->position >= span.begin + span.count &&
                              prepared_data.identity.rewrite_checkpoint &&
                              prepared_data.identity.rewrite_checkpoint->recovery_frontier ==
                                  explicit_marker->position &&
                              explicit_marker->position < prepared_data.token_ids.size(),
                          "media expansion did not remap the following message cache boundary");
        // A new conversation asking about the same image shares the prompt up to its last placeholder: a
        // structural tap there lets it resume past the image (candidates QC-01).
        const bool media_end_tap = std::any_of(hints.begin(), hints.end(), [&](const auto& hint) {
            return hint.kind == TapHintKind::Structural && hint.position == span.begin + span.count;
        });
        failures += check(media_end_tap, "no structural tap where the prompt's last media item ends");
    }
    if (image_patches.size() == 16 * 1536) {
        failures += check(image_patches[0] == bf16_bits(-1.0F) &&
                              image_patches[1] == bf16_bits(1.0F / 127.5F - 1.0F) &&
                              image_patches[256] == bf16_bits(-1.0F) &&
                              image_patches[1536] == bf16_bits(16.0F / 127.5F - 1.0F),
                          "image frontend patch normalization/order is incorrect");
    }
    return failures;
}

int test_template_media_contract() {
    int failures = 0;
    for (const char* source : {"<|image_pad|>", "<|vision_start|><|image_pad|><|vision_end|>"}) {
        failures += check(throws_invalid_argument([&] {
                              (void)fi::CompiledChatTemplate::resolve(source).render(
                                  {chat_message(infernix::ChatRole::User, "hello")});
                          }),
                          "invalid template-authored media controls were accepted");
    }
    const auto missing =
        make_frontend(resources("{% for m in messages %}{{ m.role }}{% endfor %}"));
    failures += check(throws_invalid_argument([&] { (void)missing.prepare(image_input()); }),
                      "a template that omits an input image was accepted");
    const auto wrong_type = make_frontend(resources("<|vision_start|><|video_pad|><|vision_end|>"));
    failures += check(throws_invalid_argument([&] { (void)wrong_type.prepare(image_input()); }),
                      "template media type mismatch was accepted");
    const auto frontend = make_frontend(resources());
    auto input          = image_input();
    const infernix::MessagePart quoted{
        .text = "quoted <|vision_start|><|image_pad|><|vision_end|> <|video_pad|>"};
    input.messages.front().parts.insert(input.messages.front().parts.begin(), quoted);
    input.messages.front().parts.push_back(quoted);
    const auto prepared = frontend.prepare(input);
    const auto& data    = FrontendFactory::inspect(prepared);
    failures +=
        check(data.vision_items.size() == 1 && data.prepare.vision_tokens == 4 &&
                  std::count(data.token_ids.begin(), data.token_ids.end(), 248056) == 4 &&
                  std::count(data.token_ids.begin(), data.token_ids.end(), 248053) == 1 &&
                  std::count(data.token_ids.begin(), data.token_ids.end(), 248054) == 1 &&
                  std::count(data.token_ids.begin(), data.token_ids.end(), 248057) == 0 &&
                  frontend.count_tokens(input) == data.token_ids.size(),
              "literal media markers interfered with real image expansion or token counting");
    return failures;
}

int test_image_resize_rejection_policy() {
    FrontendResources owned = resources();
    owned.preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":4096,"longest_edge":1048576}})";
    const Frontend frontend = make_frontend(owned);

    infernix::PromptInput small = image_input();
    small.messages[0].parts[0].media.image_resize_policy =
        infernix::ImageResizePolicy::RejectOversized;
    int failures = check(frontend.count_tokens(std::move(small)) != 0,
                         "oversized_image=error rejected an image that needed no downsize");

    infernix::PromptInput oversized =
        image_text_input(block_ppm(2048, 1024, 127), {}, "oversized.ppm");
    oversized.messages[0].parts[0].media.image_resize_policy =
        infernix::ImageResizePolicy::RejectOversized;
    try {
        (void)frontend.count_tokens(std::move(oversized));
        failures += check(false, "oversized_image=error allowed a required Vision downsize");
    } catch (const infernix::RequestError& error) {
        failures += check(error.kind() == infernix::RequestErrorKind::MediaBudgetExceeded,
                          "oversized_image=error used the wrong request-error classification");
    }

    // RX-1194: a public cap above int range is no reduction (it was narrowed to a negative cap and scaled the image up
    // past the pixel limit); the image needing no downsize is accepted with it.
    infernix::PromptInput permissive = image_input();
    permissive.messages[0].parts[0].media.image_resize_policy = infernix::ImageResizePolicy::RejectOversized;
    permissive.messages[0].parts[0].media.image_max_long_side = 0xFFFFFFFFU;
    failures += check(frontend.count_tokens(std::move(permissive)) != 0,
                      "a permissive long-side cap above int range was read as a reduction");

    // RX-906: a cap below one grid cell (32 pixels) cannot bound the canvas: refused, not read as a larger canvas.
    infernix::PromptInput tiny_cap = image_input();
    tiny_cap.messages[0].parts[0].media.image_max_long_side = 16;
    try {
        (void)frontend.count_tokens(std::move(tiny_cap));
        failures += check(false, "a long-side cap below one grid cell was accepted");
    } catch (const infernix::RequestError& error) {
        failures += check(error.kind() == infernix::RequestErrorKind::InvalidMedia,
                          "a long-side cap below one grid cell used the wrong request-error classification");
    }
    return failures;
}

// The Vision canvas of the transformers smart resize (factor 32, size 8,192..4,194,304 pixels): the
// grid rounds half to even, the maximum is tested on the rounded area and then floors, the minimum
// scales up and ceils. The expected canvases are the reference's, recomputed by hand from the
// published formula; each token is one 32x32 block.
int test_image_smart_resize_canvases() {
    FrontendResources owned = resources();
    owned.preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":8192,"longest_edge":4194304}})";
    const Frontend frontend = make_frontend(owned);

    struct Case {
        int width, height, canvas_width, canvas_height;
        const char* why;
    };
    const Case cases[] = {
        {1280, 720, 1280, 704, "720/32 = 22.5 rounds to the even 22, not 23"},
        {1000, 10, 928, 32, "a height that rounds to 0 takes the minimum-area branch"},
        {2721, 1595, 2656, 1536, "the rounded area is over the maximum, so both sides floor after scaling"},
        {90, 5, 384, 32, "a tiny image scales up to the minimum area and ceils"},
        {1024, 1024, 1024, 1024, "an in-range multiple of the factor is kept"},
        {2049, 1023, 2048, 1024, "a size just off the grid rounds to it"},
    };
    int failures = 0;
    for (const Case& c : cases) {
        const auto prepared = frontend.prepare(
            image_text_input(block_ppm(c.width, c.height, 127), {}, "smart-resize.ppm"));
        const auto& data = FrontendFactory::inspect(prepared);
        const std::uint64_t expected =
            static_cast<std::uint64_t>(c.canvas_width / 32) * static_cast<std::uint64_t>(c.canvas_height / 32);
        // The rule the frontend hands out for sizing PDF pages beside images (VisionImageBudget::image_tokens).
        const infernix::VisionImageBudget budget = frontend.vision_image_budget();
        const bool rule_agrees =
            budget.image_tokens != nullptr && budget.image_tokens(budget, c.width, c.height, 0) == expected;
        if (!rule_agrees) {
            std::cerr << "the image token rule differs from the preparation for " << c.width << "x" << c.height << '\n';
        }
        failures += rule_agrees ? 0 : 1;
        const bool matches = data.vision_items.size() == 1 && data.prepare.vision_tokens == expected &&
                             data.prepare.raw_patches == expected * 4;
        if (!matches) {
            std::cerr << "smart resize canvas differs from the reference for " << c.width << "x" << c.height
                      << " (" << c.why << "): " << data.prepare.vision_tokens << " tokens, expected " << expected
                      << '\n';
        }
        failures += matches ? 0 : 1;
    }
    return failures;
}

// OpenAI's detail 'low' (OwnedMedia::image_max_long_side 512, Frigate's camera descriptions): the
// image is read as if its longest side were 512, aspect kept, on the model's 32-pixel grid. The same
// bytes without the cap, prepared first on the same frontend, must not answer from the media cache.
int test_image_detail_low_canvases() {
    FrontendResources owned = resources();
    owned.preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":8192,"longest_edge":4194304}})";
    const Frontend frontend = make_frontend(owned);

    struct Case {
        int width, height;
        std::uint32_t long_side;
        int canvas_width, canvas_height;
        const char* why;
    };
    const Case cases[] = {
        {1280, 720, 0, 1280, 704, "no cap: the native canvas (and it is now in the media cache)"},
        {1280, 720, 512, 512, 288, "a 16:9 camera frame capped at 512: 144 tokens instead of 880"},
        {2560, 1440, 512, 512, 288, "a larger frame lands on the same capped canvas"},
        {640, 480, 512, 512, 384, "4:3 keeps its aspect"},
        {400, 300, 512, 384, 288, "an image under the cap keeps its native canvas"},
        // Candidates RX-82: the cap bounds the final canvas. A short side that rounds to nothing takes the minimum
        // area's upscaling, which took these past the cap (928 x 32, 1,280 x 32 and 1,024 x 32 before).
        {1000, 10, 512, 512, 32, "a 100:1 strip capped at 512 stays within the cap"},
        {10, 1000, 512, 32, 512, "...and its portrait transpose"},
        {2000, 10, 512, 512, 32, "a 200:1 strip"},
        {400, 2, 512, 512, 32, "an image under the cap that the minimum area would take past it"},
        {4096, 32, 512, 512, 32, "a 128:1 strip over the cap"},
    };
    int failures = 0;
    for (const Case& c : cases) {
        auto input = image_text_input(block_ppm(c.width, c.height, 127), {}, "detail-low.ppm");
        input.messages[0].parts[0].media.image_max_long_side = c.long_side;
        const std::size_t counted = frontend.count_tokens(input);
        const auto prepared       = frontend.prepare(std::move(input));
        const auto& data          = FrontendFactory::inspect(prepared);
        const std::uint64_t expected =
            static_cast<std::uint64_t>(c.canvas_width / 32) * static_cast<std::uint64_t>(c.canvas_height / 32);
        const infernix::VisionImageBudget budget = frontend.vision_image_budget();
        const bool rule_agrees =
            budget.image_tokens != nullptr && budget.image_tokens(budget, c.width, c.height, c.long_side) == expected;
        if (!rule_agrees) {
            std::cerr << "the image token rule differs from the preparation for " << c.width << "x" << c.height << " cap "
                      << c.long_side << '\n';
        }
        failures += rule_agrees ? 0 : 1;
        const bool matches = data.vision_items.size() == 1 && data.prepare.vision_tokens == expected &&
                             data.prepare.raw_patches == expected * 4 && counted == data.token_ids.size();
        if (!matches) {
            std::cerr << "detail low canvas differs for " << c.width << "x" << c.height << " cap " << c.long_side
                      << " (" << c.why << "): " << data.prepare.vision_tokens << " tokens, expected " << expected
                      << ", counted " << counted << " of " << data.token_ids.size() << '\n';
        }
        failures += matches ? 0 : 1;
    }
    // A shape the preparation refuses counts nothing, and a context no larger than the vision limit has no rule.
    const infernix::VisionImageBudget budget = frontend.vision_image_budget();
    failures += check(budget.image_tokens != nullptr && budget.image_tokens(budget, 10'000, 10, 0) == 0,
                      "the image token rule counted an image past the aspect limit");
    infernix::models::qwen3_5::FrontendOptions narrow;
    narrow.vision_enabled = true;
    narrow.max_context    = 32'768;
    failures += check(make_frontend(owned, narrow).vision_image_budget().image_tokens == nullptr,
                      "a context no larger than the vision limit has an image token rule");
    return failures;
}

int test_explicit_leading_instruction_cache_boundary() {
    const Frontend frontend           = make_frontend(resources(), false);
    constexpr std::string_view stable = "stable cache section.";
    infernix::ChatMessage system;
    system.role = infernix::ChatRole::System;
    system.parts.push_back(infernix::MessagePart{
        .kind = infernix::MessagePartKind::Text, .text = std::string(stable), .media = {}});
    system.parts.push_back(infernix::MessagePart{
        .kind = infernix::MessagePartKind::Text, .text = "\ndynamic working directory", .media = {}});
    infernix::ChatMessage user;
    user.role = infernix::ChatRole::User;
    user.parts.push_back(infernix::MessagePart{
        .kind = infernix::MessagePartKind::Text, .text = "question", .media = {}});

    infernix::PromptInput input;
    input.messages.push_back(std::move(system));
    input.messages.push_back(std::move(user));
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"inspect","parameters":{"type":"object"}}})");
    input.context_cache.markers.push_back(infernix::PromptCacheMarker{
        .kind                      = infernix::PromptCacheMarkerKind::SharedStablePrefix,
        .location                  = infernix::PromptCacheMarkerLocation::LeadingInstructionBoundary,
        .leading_instruction_bytes = static_cast<std::uint32_t>(stable.size()),
    });

    const auto prepared        = frontend.prepare(std::move(input));
    const auto& data           = FrontendFactory::inspect(prepared);
    const auto& hints          = data.tap_hints.hints;
    const auto explicit_marker = std::find_if(hints.begin(), hints.end(), [](const auto& hint) {
        return hint.kind == TapHintKind::Explicit;
    });
    return check(explicit_marker != hints.end() && explicit_marker->position != 0 &&
                     explicit_marker->position < data.token_ids.size(),
                 "explicit leading-system cache boundary was lost or shadowed by the automatic "
                 "full-system marker");
}

int test_trimmed_source_cache_boundaries() {
    struct Case {
        std::vector<std::string> parts;
        std::size_t marked_part;
        std::string expression;
        std::optional<std::string> prefix;
    };

    const std::vector<Case> cases{
        {{"policy\n"}, 1, "m.content|trim", "policy"},
        {{"\u3000policy\u00a0\r\n"}, 1, "m.content|trim", "policy"},
        {{" \t"}, 1, "m.content|trim", ""},
        {{" \t", "policy\n"}, 1, "m.content|trim", ""},
        {{"policy ", "\t\n"}, 1, "m.content|trim", "policy"},
        {{"stable\n", "dynamic\n"}, 1, "m.content|trim", "stable\n"},
        {{"policy", "\n"}, 2, "m.content|trim", "policy"},
        {{"  policy\n"}, 1, "norm(m.content)", "policy"},
        {{"  policy\n"}, 1, "(' ' ~ m.content ~ ' ')|trim", "policy"},
        {{"policy\n"}, 1, "(m.content|trim) ~ ' suffix'", "policy"},
        {{"xxpolicyxx"}, 1, "m.content.rstrip('x').lstrip('x')", "policy"},
        {{"policy\n"}, 1, "(m.content|trim).rstrip('y')", "polic"},
        {{"policy\n"}, 1, "(m.content|trim)[1:]", "olicy"},
        {{" straße\n"}, 1, "m.content|trim|upper", "STRASSE"},
        {{"x\n"}, 1, "(m.content|trim) ~ 'y'", std::nullopt},
        {{"policy\n"}, 1, "(m.content|trim) ~ '/' ~ (m.content|trim)", std::nullopt},
        {{"policy\n"}, 1, "(m.content|trim)[:-1]", std::nullopt},
        {{"policy\n"}, 1, "m.content[:-1]", std::nullopt},
        {{"policy\n"}, 1, "m.content|trim|tojson", std::nullopt},
        {{"policy\n"}, 1, "'omitted'", std::nullopt},
    };
    int failures = 0;
    for (const auto& item : cases) {
        auto source = resources("{% macro norm(x) %}{{ x|trim }}{% endmacro %}"
                                "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ " +
                                item.expression +
                                " }}<|im_end|>\n{% endfor %}"
                                "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");
        // A trimmed source endpoint can become the interior of an ordinary BPE token.
        auto tokenizer_json                    = nlohmann::json::parse(source.tokenizer_json);
        tokenizer_json["model"]["vocab"]["xy"] = 2000;
        tokenizer_json["model"]["merges"]      = nlohmann::json::array({{"x", "y"}});
        source.tokenizer_json                  = tokenizer_json.dump();
        const infernix::text::Tokenizer tokenizer(
            {source.tokenizer_json, source.tokenizer_config_json, source.generation_config_json});
        const auto frontend = make_frontend(source, false);
        for (const auto role : {infernix::ChatRole::System, infernix::ChatRole::User}) {
            infernix::PromptInput input;
            infernix::ChatMessage marked;
            marked.role            = role;
            std::size_t source_end = 0;
            for (std::size_t i = 0; i < item.parts.size(); ++i) {
                marked.parts.push_back({.text = item.parts[i]});
                if (i < item.marked_part) source_end += item.parts[i].size();
            }
            input.messages.push_back(std::move(marked));
            infernix::ChatMessage suffix;
            suffix.role = infernix::ChatRole::User;
            suffix.parts.push_back({.text = "question"});
            input.messages.push_back(std::move(suffix));
            input.context_cache.allow_engine_automatic_shared_prefixes = false;
            infernix::PromptCacheMarker marker;
            marker.kind     = infernix::PromptCacheMarkerKind::SharedStablePrefix;
            marker.evidence = infernix::SharedCandidateEvidence::ExplicitBoundary;
            if (role == infernix::ChatRole::System) {
                marker.location = infernix::PromptCacheMarkerLocation::LeadingInstructionBoundary;
                marker.leading_instruction_bytes = static_cast<std::uint32_t>(source_end);
            } else {
                marker.location            = infernix::PromptCacheMarkerLocation::MessagePartBoundary;
                marker.after_message_count = 1;
                marker.after_message_part_count = static_cast<std::uint32_t>(item.marked_part);
            }
            input.context_cache.markers.push_back(marker);
            const auto prepared       = frontend.prepare(input);
            const auto& data          = FrontendFactory::inspect(prepared);
            const auto opportunities  = marker_hints(data);
            if (item.prefix) {
                const std::string expected =
                    "<|im_start|>" +
                    std::string(role == infernix::ChatRole::System ? "system" : "user") + "\n" +
                    *item.prefix;
                const bool matches =
                    opportunities.size() == 1 &&
                    opportunities[0].position < data.token_ids.size() &&
                    tokenizer.decode(std::span(data.token_ids).first(opportunities[0].position)) ==
                        expected;
                if (!matches) {
                    std::cerr << "expression=" << item.expression
                              << " role=" << (role == infernix::ChatRole::System ? "system" : "user")
                              << " failed to preserve the trimmed source boundary\n";
                }
                failures += check(
                    matches, "trimmed source marker did not resolve to the expected token prefix");
            } else {
                failures +=
                    check(opportunities.empty(),
                          "ambiguous or omitted source boundary created a cache opportunity");
            }
            input.context_cache.markers.clear();
            const auto plain = frontend.prepare(std::move(input));
            failures += check(data.token_ids == FrontendFactory::inspect(plain).token_ids,
                              "cache boundary metadata changed the rendered token sequence");
        }
    }
    return failures;
}

int test_source_part_recovery_boundary() {
    const std::string custom_template =
        "{% for m in messages %}[{{ m.role }}]{{ m.content }}[/complete-message]\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    int failures = 0;
    for (const bool custom : {false, true}) {
        const auto frontend = make_frontend(
            resources(custom ? custom_template : thinking_toggle_template_source()), false);
        for (const auto& [role, name] : {std::pair{infernix::ChatRole::User, "user"},
                                         std::pair{infernix::ChatRole::System, "system"},
                                         std::pair{infernix::ChatRole::Developer, "developer"}}) {
            for (const bool preserve : {false, true}) {
                infernix::PromptInput input;
                infernix::ChatMessage seed;
                seed.role = infernix::ChatRole::User;
                seed.parts.push_back({.text = "seed"});
                input.messages.push_back(std::move(seed));
                infernix::ChatMessage message;
                message.role = role;
                message.parts.push_back({.text = "alpha"});
                message.parts.push_back({.text = " beta"});
                input.messages.push_back(std::move(message));
                input.options.preserve_thinking                            = preserve;
                input.options.enable_thinking                              = !preserve;
                input.context_cache.allow_engine_automatic_shared_prefixes = false;
                input.context_cache.markers.push_back({
                    .after_message_count = 2,
                    .evidence            = infernix::SharedCandidateEvidence::DefaultAutomatic,
                    .location            = infernix::PromptCacheMarkerLocation::MessagePartBoundary,
                    .after_message_part_count = 2,
                });
                const auto prepared = frontend.prepare(input);
                const auto& data    = FrontendFactory::inspect(prepared);
                const std::string expected =
                    custom ? "[user]seed[/complete-message]\n[" + std::string(name) + "]alpha beta"
                           : "<|im_start|>user\nseed<|im_end|>\n<|im_start|>" +
                                 std::string(role == infernix::ChatRole::User ? "user" : "system") +
                                 "\nalpha beta";
                const auto hints    = marker_hints(data);
                const auto frontier = hints.empty() ? 0U : hints.front().position;
                const auto& rewrite = data.identity.rewrite_checkpoint;
                failures += check(
                    frontier > 0 && frontier < data.token_ids.size() && hints.size() == 1 &&
                        fixture_tokenizer().decode(std::span(data.token_ids).first(frontier)) ==
                            expected &&
                        rewrite && rewrite->frontier > frontier &&
                        rewrite->recovery_frontier == (custom ? rewrite->frontier : frontier),
                    "source-part caching or proven input recovery changed its rendered position");
                input.messages.back().parts.back().text += " additional content";
                const auto extended  = frontend.prepare(std::move(input));
                const auto& expanded = FrontendFactory::inspect(extended);
                failures +=
                    check(frontier > 0 && frontier < expanded.token_ids.size() &&
                              std::equal(data.token_ids.begin(), data.token_ids.begin() + frontier,
                                         expanded.token_ids.begin()),
                          "growing a message lost the retained source-part prefix");
            }
        }
    }
    return failures;
}

int test_input_recovery_requires_proven_closing() {
    int failures = 0;
    for (const std::string body :
         {"{{ m.content }}template suffix", "{{ m.content }}{{ m.content }}"}) {
        const auto compiled = fi::CompiledChatTemplate::resolve(
            "{% for m in messages %}<|im_start|>{{ m.role }}\n" + body +
            "<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif "
            "%}");
        const auto rendered = compiled.render({chat_message(infernix::ChatRole::User, "content")});
        failures +=
            check(rendered.rewrite_checkpoint && rendered.rewrite_checkpoint->recovery_offset ==
                                                     rendered.rewrite_checkpoint->offset,
                  "unproved custom source boundary replaced the typed recovery state");
    }
    const auto empty = render_chat({chat_message(infernix::ChatRole::User, "")});
    failures += check(empty.rewrite_checkpoint && empty.rewrite_checkpoint->recovery_offset ==
                                                      empty.rewrite_checkpoint->offset,
                      "empty user content fabricated an earlier source recovery point");
    return failures;
}

int test_automatic_message_boundary_fallback() {
    // The generation-dependent suffix prevents proving a complete-message prefix. The source
    // content still identifies an exact last-part boundary in the actual serialized prompt.
    const auto frontend =
        make_frontend(resources("{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}"
                                "{% if add_generation_prompt %}|live|<|im_start|>assistant\n"
                                "{% else %}|closed|{% endif %}"),
                      false);
    const auto expected = fixture_tokenizer().encode("user:alpha beta");
    using Evidence      = infernix::SharedCandidateEvidence;
    int failures        = 0;
    for (const auto evidence :
         {Evidence::DefaultAutomatic, Evidence::RequestedAutomatic, Evidence::ExplicitBoundary,
          Evidence::ExplicitBoundary | Evidence::DefaultAutomatic}) {
        infernix::PromptInput input;
        infernix::ChatMessage message;
        message.role = infernix::ChatRole::User;
        message.parts.push_back({.text = "alpha"});
        message.parts.push_back({.text = " beta"});
        input.messages.push_back(std::move(message));
        input.context_cache.allow_engine_automatic_shared_prefixes = false;
        input.context_cache.markers.push_back({
            .after_message_count = 1,
            .evidence            = evidence,
            .location            = infernix::PromptCacheMarkerLocation::MessageBoundary,
        });
        const auto prepared = frontend.prepare(std::move(input));
        const auto& data    = FrontendFactory::inspect(prepared);
        // A message-boundary marker becomes a tap only at a proven message boundary: an
        // unproved boundary yields no tap, whatever the marker's evidence.
        failures += check(data.token_ids.size() > expected.size() &&
                              std::equal(expected.begin(), expected.end(), data.token_ids.begin()) &&
                              marker_hints(data).empty(),
                          "unproved message boundary produced a cache tap");
    }
    return failures;
}

int test_media_admission_uses_aggregate_resources(const Frontend& frontend) {
    constexpr std::size_t kMediaItems     = 17;
    const std::vector<std::uint8_t> bytes = gradient_ppm();
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    for (std::size_t index = 0; index < kMediaItems; ++index) {
        infernix::OwnedMedia media;
        media.kind        = infernix::MediaKind::Image;
        media.bytes       = bytes;
        media.media_type  = "image/x-portable-pixmap";
        media.source_name = "aggregate-" + std::to_string(index) + ".ppm";
        message.parts.push_back(infernix::MessagePart{
            .kind = infernix::MessagePartKind::Media, .text = {}, .media = std::move(media)});
    }
    infernix::PromptInput input;
    input.messages.push_back(std::move(message));
    const auto prepared = frontend.prepare(std::move(input));
    const auto& data    = FrontendFactory::inspect(prepared);
    int failures        = check(data.prepare.media_items == kMediaItems &&
                                    data.prepare.media_bytes == kMediaItems * bytes.size() &&
                                    data.prepare.raw_patches == kMediaItems * 16 &&
                                    data.prepare.vision_tokens == kMediaItems * 4 &&
                                    data.vision_items.size() == kMediaItems,
                                "frontend retained an item-count admission limit");

    fi::ProcessorOptions options;
    options.max_encoded_media_bytes = bytes.size() * 2 - 1;
    auto cache = std::make_shared<fi::MediaPreprocessCache>(infernix::kDefaultMediaCacheBytes,
                                                            infernix::kDefaultMediaLiveBytes);
    fi::Processor processor(fixture_tokenizer(), thinking_toggle_template(), options,
                            std::move(cache));
    fi::ChatMessage internal_message;
    internal_message.role = infernix::ChatRole::User;
    for (std::size_t index = 0; index < 2; ++index) {
        internal_message.parts.push_back(
            fi::ChatPart::image(fi::MediaData{.bytes       = bytes,
                                              .media_type  = "image/x-portable-pixmap",
                                              .source_name = "byte-budget.ppm"}));
    }
    failures += check(throws_processor_budget([&] {
                          (void)processor.process(std::vector<fi::ChatMessage>{internal_message});
                      }),
                      "processor did not enforce the aggregate encoded-media byte budget");

    // The prompt's images together over the vision-token budget (4 tokens each against 5): the
    // context-overflow form of the vision budget, counted to the item that crossed it (at least 8,
    // so more than 7), which agent clients compact on; one item over Vision capacity stays a budget
    // error.
    fi::ProcessorOptions vision_options;
    vision_options.max_vision_tokens = 5;
    fi::Processor vision_budget(fixture_tokenizer(), thinking_toggle_template(), vision_options,
                                std::make_shared<fi::MediaPreprocessCache>(infernix::kDefaultMediaCacheBytes,
                                                                           infernix::kDefaultMediaLiveBytes));
    bool overflow = false;
    try {
        (void)vision_budget.process(std::vector<fi::ChatMessage>{internal_message});
    } catch (const fi::ProcessorError& error) {
        const auto& details = error.context_length();
        overflow = error.kind() == fi::ProcessorErrorKind::ContextLengthExceeded && details && details->vision &&
                   !details->exact && details->prompt_tokens == 7 && details->max_context == 5;
    }
    failures += check(overflow, "an aggregate vision-token overflow was not a vision context overflow of 8 > 5");
    return failures;
}

int test_multimodal_prompt_over_removed_32k_cap(const Frontend& frontend) {
    const std::string long_text(40'000, 'x');
    const infernix::MediaCacheSummary before_count = frontend.media_cache_summary();
    const std::uint32_t counted =
        frontend.count_tokens(image_text_input(gradient_ppm(), long_text, "long-context.ppm"));
    const infernix::MediaCacheSummary after_count = frontend.media_cache_summary();
    const auto prepared =
        frontend.prepare(image_text_input(gradient_ppm(), long_text, "long-context.ppm"));
    const auto& data = FrontendFactory::inspect(prepared);

    int failures = check(counted > 32'768 && data.token_ids.size() == counted,
                         "multimodal prompt retained the removed 32K frontend token cap");
    failures += check(after_count.entries == before_count.entries &&
                          after_count.live_bytes == before_count.live_bytes &&
                          after_count.hits == before_count.hits &&
                          after_count.misses == before_count.misses,
                      "multimodal token counting mutated the prepared-media cache");
    failures += check(data.has_media() && data.vision_items.size() == 1,
                      "long multimodal prompt lost its Vision item");
    return failures;
}

int test_attention_pairs_are_diagnostic(const Frontend& frontend) {
    constexpr std::uint64_t kRemovedAttentionPairLimit = 128ULL * 1024ULL * 1024ULL;
    const auto prepared =
        frontend.prepare(image_text_input(block_ppm(2048, 1536, 127), {}, "large-grid.ppm"));
    const auto& data = FrontendFactory::inspect(prepared);

    int failures = check(data.prepare.attention_pairs > kRemovedAttentionPairLimit,
                         "test image did not exceed the removed attention-pair threshold");
    failures += check(data.prepare.raw_patches == 12'288 && data.prepare.vision_tokens == 3'072 &&
                          data.vision_items.size() == 1,
                      "large image did not retain its expected Vision geometry");
    return failures;
}

// A video's frame size against transformers' Qwen3VLVideoProcessor smart_resize (5.27.0.dev0, the release's video
// processor; values from .local/qwen4-35b/scripts/video_resize_oracle.py) at the checkpoint's budgets (shortest_edge
// 4,096, longest_edge 25,165,824): frames below the factor scale up first, and both budgets' scale factors count the
// frames padded to the temporal factor (an odd count over the budget: 17 x 2160 x 3840 -> 864 x 1568).
int test_video_resize_matches_reference() {
    struct Case {
        int frames, height, width, h, w;
    };
    constexpr Case cases[] = {{2, 24, 40, 32, 64},          {3, 16, 300, 32, 608},       {2, 64, 64, 64, 64},
                              {9, 64, 96, 64, 96},          {63, 1080, 1920, 448, 832},  {64, 1080, 1920, 448, 832},
                              {101, 720, 1280, 352, 640},   {17, 2160, 3840, 864, 1568}, {7, 33, 4000, 32, 4000}};
    int failures = 0;
    for (const Case& c : cases) {
        const auto [h, w] = infernix::models::qwen3_5::frontend::video_resize_target(
            c.frames, c.height, c.width, 4096, 25165824, infernix::models::qwen3_5::kMaximumVisionItemTokens);
        if (h != c.h || w != c.w) {
            std::cerr << "video " << c.frames << " x " << c.height << " x " << c.width << " resized to " << h << " x "
                      << w << ", reference " << c.h << " x " << c.w << '\n';
            ++failures;
        }
    }
    return failures;
}

// Candidates RX-84: --vision-max-merged bounds one item's merged tokens after the smart resize's rounding. A short
// side saturating at one cell gave the long side the whole budget on top of it (at a 64-token limit: 6,400 x 32 took
// 113 tokens, a 64-frame 64 x 640 video 128); a video of more temporal groups than the limit (129 or 768 frames at
// 64 x 64 gave 65 and 384) is refused naming the tokens it needs. Controls keep their sizes: 640 x 480 takes 54 tokens
// as a still and 60 at nine frames. Images go through prepare and count_tokens (the inspection path), videos through
// the resize helper both paths share, with the item limit's pixel budgets (64 x 2,048 a video, 64 x 1,024 an image).
int test_item_vision_limit() {
    int failures = 0;
    struct VideoCase {
        int frames, height, width;
        std::uint64_t limit, tokens; // tokens 0: refused
        const char* why;
    };
    const VideoCase videos[] = {
        {128, 64, 64, 64, 64, "64 groups of one cell: exactly the limit"},
        {129, 64, 64, 64, 0, "65 groups: over the limit at any size"},
        {129, 64, 64, 65, 65, "...within a limit of 65"},
        {768, 64, 64, 64, 0, "384 groups"},
        {64, 64, 640, 64, 64, "32 groups of 64 x 640: two cells each (was four)"},
        {64, 640, 64, 64, 64, "...and its portrait transpose"},
        {64, 64, 640, 65, 64, "a limit of 65 leaves two cells a group as well"},
        {9, 480, 640, 64, 60, "control: 640 x 480 at nine frames keeps its 60"},
    };
    for (const VideoCase& c : videos) {
        const auto resize = [&] {
            return fi::video_resize_target(c.frames, c.height, c.width, 4096, c.limit * fi::merged_token_video_pixels(),
                                           c.limit);
        };
        if (c.tokens == 0) {
            bool named = false;
            try {
                (void)resize();
            } catch (const fi::ProcessorError& error) {
                named = error.kind() == fi::ProcessorErrorKind::BudgetExceeded &&
                        std::string(error.what()).find("needs at least " + std::to_string((c.frames + 1) / 2)) !=
                            std::string::npos;
            }
            failures += check(named, (std::string("video item limit: not refused with the tokens it needs: ") + c.why).c_str());
            continue;
        }
        const auto [h, w]           = resize();
        const std::uint64_t tokens  = static_cast<std::uint64_t>((c.frames + 1) / 2) * (h / 32) * (w / 32);
        const bool within           = tokens == c.tokens && tokens <= c.limit;
        if (!within) {
            std::cerr << "video item limit: " << c.frames << " x " << c.height << " x " << c.width << " at " << c.limit
                      << " took " << tokens << " tokens (" << h << " x " << w << "), expected " << c.tokens << " ("
                      << c.why << ")\n";
        }
        failures += within ? 0 : 1;
    }

    FrontendResources owned = resources();
    owned.preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":8192,"longest_edge":4194304}})";
    struct ImageCase {
        int width, height;
        std::uint32_t limit;
        std::uint64_t tokens;
        const char* why;
    };
    const ImageCase images[] = {
        {6400, 32, 64, 64, "a 200:1 strip: one cell high, 64 long (was 113)"},
        {32, 6400, 64, 64, "...and its portrait transpose"},
        {6400, 32, 65, 65, "a limit of 65"},
        {640, 480, 64, 54, "control: 640 x 480 keeps its 54"},
    };
    for (const ImageCase& c : images) {
        infernix::models::qwen3_5::FrontendOptions options;
        options.max_context              = std::numeric_limits<std::uint32_t>::max();
        options.vision_max_merged_tokens = c.limit;
        const Frontend frontend          = make_frontend(owned, options);
        auto input                = image_text_input(block_ppm(c.width, c.height, 127), {}, "item-limit.ppm");
        const std::size_t counted = frontend.count_tokens(input);
        const auto prepared       = frontend.prepare(std::move(input));
        const auto& data          = FrontendFactory::inspect(prepared);
        const bool matches = data.vision_items.size() == 1 && data.prepare.vision_tokens == c.tokens &&
                             counted == data.token_ids.size();
        if (!matches) {
            std::cerr << "image item limit: " << c.width << " x " << c.height << " at " << c.limit << " took "
                      << data.prepare.vision_tokens << " tokens, expected " << c.tokens << ", counted " << counted
                      << " of " << data.token_ids.size() << " (" << c.why << ")\n";
        }
        failures += matches ? 0 : 1;
    }
    return failures;
}

// A video's equal pairs of frames, by their words: a shared key alone makes none equal, and a video without any names none.
int test_equal_video_groups() {
    int failures       = 0;
    const auto groups  = [](std::vector<std::uint16_t> words, std::vector<std::uint64_t> keys) { return fi::equal_groups(words, keys); };
    const auto pattern = std::vector<std::int32_t>{0, 1, 0, 3, 1};
    failures += check(groups({1, 2, 3, 4, 1, 2, 3, 5, 3, 4}, {7, 8, 7, 8, 8}) == pattern, "equal pairs of frames");
    failures += check(groups({1, 2, 3, 4, 5, 6}, {7, 7, 7}).empty(), "pairs with one key and other words");
    failures += check(groups({1, 2}, {7}).empty(), "a video of one pair");
    return failures;
}

// Qwen4's processor (Qwen4VLProcessor, processing_qwen4.py) splices a video's frame groups in place of the template's
// <|video_pad|> alone, so the template's own <|vision_start|> ... <|vision_end|> stays around them: a one-frame video
// holds two pairs, the outer start right before its timestamp.
int test_video_keeps_wrapper_for_qwen4_processor() {
    FrontendResources qwen4 = resources();
    auto video_config       = nlohmann::json::parse(qwen4.video_preprocessor_config_json);
    video_config["processor_class"]     = "Qwen4VLProcessor";
    qwen4.video_preprocessor_config_json = video_config.dump();
    const Frontend frontend              = make_frontend(qwen4);
    infernix::MessagePart video;
    video.kind              = infernix::MessagePartKind::Media;
    video.media.kind        = infernix::MediaKind::Video;
    video.media.bytes       = gradient_ppm();
    video.media.media_type  = "image/x-portable-pixmap";
    video.media.source_name = "single-frame.ppm";
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back(std::move(video));
    infernix::PromptInput input;
    input.messages.push_back(std::move(message));
    const std::uint32_t counted = frontend.count_tokens(input);
    const auto prepared         = frontend.prepare(std::move(input));
    const std::vector<infernix::TokenId>& ids = FrontendFactory::inspect(prepared).token_ids;
    const auto count = [&](infernix::TokenId id) { return std::count(ids.begin(), ids.end(), id); };
    const auto stamp = std::find(ids.begin(), ids.end(), infernix::TokenId{7});
    return check(ids.size() == counted && count(248053) == 2 && count(248054) == 2 && stamp != ids.end() &&
                     stamp != ids.begin() && *std::prev(stamp) == 248053 && std::next(stamp) != ids.end() &&
                     *std::next(stamp) == 248053,
                 "Qwen4VLProcessor's video did not keep the template's outer vision pair");
}

// RX-864: a sampling value wider than int is refused, not narrowed into the registered one (2^32 + 4 is not 4).
// RX-1055: a merged-token cap that leaves less than a resource's own minimum is refused at startup, not at every Vision
// prompt; the same cap with Vision off, or above the minimum, starts.
int test_resource_range_checks() {
    int failures = 0;
    const auto refused = [](const FrontendResources& source, infernix::models::qwen3_5::FrontendOptions options) {
        try {
            (void)make_frontend(source, options);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    infernix::models::qwen3_5::FrontendOptions options;
    options.max_context = std::numeric_limits<std::uint32_t>::max();
    FrontendResources wide = resources();
    auto video_config      = nlohmann::json::parse(wide.video_preprocessor_config_json);
    video_config["min_frames"] = 4294967300LL; // 2^32 + 4
    wide.video_preprocessor_config_json = video_config.dump();
    failures += check(refused(wide, options), "a min_frames of 2^32 + 4 was narrowed into the registered 4");
    video_config.erase("min_frames");
    video_config["max_frames"] = 4294968064LL; // 2^32 + 768
    wide.video_preprocessor_config_json = video_config.dump();
    failures += check(refused(wide, options), "a max_frames of 2^32 + 768 was narrowed into the registered 768");

    FrontendResources large_minimum = resources();
    large_minimum.preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":1048576,"longest_edge":16777216}})";
    options.vision_max_merged_tokens = 64; // 64 x 1024 pixels, below the 1,048,576-pixel minimum
    failures += check(refused(large_minimum, options), "a cap below the image minimum started");
    failures += check(!refused(resources(), options), "a cap above the stock minimums was refused");
    options.vision_enabled = false;
    failures += check(!refused(large_minimum, options), "a text-only start was refused over Vision sizes");
    return failures;
}

// RX-937: a cancellation reached during the context-limit recount (its own encode) outranks the context error. The
// polls of an overflowing prompt are counted first; cancelling at the last of them, the one after the recount, must win.
int test_recount_honours_cancellation() {
    infernix::models::qwen3_5::FrontendOptions options;
    options.vision_enabled = false;
    options.max_context    = 8;
    const Frontend frontend = make_frontend(resources(), options);
    const auto prompt       = [] {
        infernix::ChatMessage message;
        message.role = infernix::ChatRole::User;
        message.parts.push_back(infernix::MessagePart{
            .kind = infernix::MessagePartKind::Text, .text = std::string(400, 'x'), .media = {}});
        infernix::PromptInput input;
        input.messages.push_back(std::move(message));
        return input;
    };
    std::atomic<int> polls{0};
    std::atomic<int> cancel_at{-1};
    const infernix::PreparationControl control{
        .deadline     = {},
        .cancellation = infernix::CancellationView([&] { return polls.fetch_add(1) == cancel_at.load(); }),
    };
    int failures = check(throws_context_length([&] { (void)frontend.prepare(prompt(), control); }),
                         "an overflowing prompt was not refused with its context length");
    const int total = polls.load();
    // Five polls reach the context error without the one after the recount.
    failures += check(total >= 6, "the context recount was not followed by a cancellation check");
    polls           = 0;
    cancel_at       = total - 1;
    try {
        (void)frontend.prepare(prompt(), control);
        failures += check(false, "a cancelled recount completed");
    } catch (const infernix::RequestError& error) {
        failures += check(error.kind() == infernix::RequestErrorKind::Cancelled,
                          "a cancellation during the context recount lost to the context error");
    }
    return failures;
}

int test_video_prepare(const Frontend& frontend) {
    infernix::MessagePart video;
    video.kind              = infernix::MessagePartKind::Media;
    video.media.kind        = infernix::MediaKind::Video;
    video.media.bytes       = gradient_ppm();
    video.media.media_type  = "image/x-portable-pixmap";
    video.media.source_name = "single-frame.ppm";
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back(std::move(video));
    infernix::PromptInput input;
    input.messages.push_back(std::move(message));

    const infernix::MediaCacheSummary before_count = frontend.media_cache_summary();
    const std::uint32_t counted                  = frontend.count_tokens(input);
    const infernix::MediaCacheSummary after_count  = frontend.media_cache_summary();
    auto prepared                                = frontend.prepare(std::move(input));
    const auto& prepared_data                    = FrontendFactory::inspect(prepared);
    int failures = check(prepared_data.vision_items.size() == 1 && prepared_data.has_media() &&
                             prepared_data.token_ids.size() == counted,
                         "video token counting and preparation geometry diverged");
    // As the reference processor (Qwen3VLProcessor) expands it: the template's whole
    // <|vision_start|><|video_pad|><|vision_end|> becomes `<0.0 seconds><|vision_start|>pads<|vision_end|>` per frame,
    // so a one-frame video holds one pair and no outer one before its timestamp (audit 2026-11-18 V-1).
    {
        const std::vector<infernix::TokenId>& ids = prepared_data.token_ids;
        const auto count = [&](infernix::TokenId id) { return std::count(ids.begin(), ids.end(), id); };
        const auto stamp = std::find(ids.begin(), ids.end(), infernix::TokenId{7});
        failures += check(count(248053) == 1 && count(248054) == 1 && stamp != ids.end() &&
                              (stamp == ids.begin() || *std::prev(stamp) != 248053) && std::next(stamp) != ids.end() &&
                              *std::next(stamp) == 248053,
                          "a one-frame video was not expanded as <t seconds><|vision_start|>pads<|vision_end|> alone");
    }
    failures += check(after_count.entries == before_count.entries &&
                          after_count.live_bytes == before_count.live_bytes &&
                          after_count.hits == before_count.hits &&
                          after_count.misses == before_count.misses,
                      "video token counting mutated the prepared-media cache");
    if (!prepared_data.vision_items.empty()) {
        const auto& item = prepared_data.vision_items.front();
        failures +=
            check(item.modality == infernix::models::qwen3_5::PromptModality::Video &&
                      item.grid.temporal == 1 && item.grid.height == 4 && item.grid.width == 4 &&
                      item.patch_count == 16 && item.content_digest == kGradientDigest &&
                      item.timestamps.size() == 1 && item.timestamps.front() == 0.0 &&
                      item.token_spans.size() == 1 && item.token_spans.front().count == 4,
                  "video frontend temporal/grid/placeholder metadata is incorrect");
    }
    const std::span<const std::uint16_t> video_patches =
        prepared_data.media_payloads.size() == 1 && prepared_data.media_payloads.front()
            ? prepared_data.media_payloads.front()->span()
            : std::span<const std::uint16_t>{};
    failures += check(
        video_patches.size() == 16 * 1536 && video_patches[0] == video_patches[256] &&
            prepared_data.prepare.raw_patches == 16 && prepared_data.prepare.vision_tokens == 4 &&
            prepared_data.prepare.media_cache_misses == 1 &&
            prepared_data.prepare.media_cache_hits == 0 && prepared_data.identity.reusable,
        "video frontend did not duplicate the odd temporal frame correctly");
    return failures;
}

// RX-266: a variable-frame-rate clip's prompt timestamps are the mean of each frame pair's presentation times, not
// frame indices over one average rate. Five 16x16 pictures presented at 0, 0.2, 3.2, 3.4 and 3.6 s (an MP4;
// tests/fixtures/media/make_video_png.py) make three groups: (0, 0.2), (3.2, 3.4) and the last frame twice. The
// default video sampling keeps all five frames.
int test_video_variable_frame_rate_timestamps(const Frontend& frontend) {
    std::vector<std::uint8_t> bytes;
    {
        unsigned accumulator = 0;
        int bits             = 0;
        for (const char c : video_png_fixtures::vfr_mp4) {
            const std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            const std::size_t value         = alphabet.find(c);
            if (value == std::string_view::npos) { continue; }
            accumulator = (accumulator << 6U) | static_cast<unsigned>(value);
            bits += 6;
            if (bits >= 8) {
                bits -= 8;
                bytes.push_back(static_cast<std::uint8_t>(accumulator >> bits));
                accumulator &= (1U << bits) - 1U;
            }
        }
    }
    infernix::MessagePart video;
    video.kind              = infernix::MessagePartKind::Media;
    video.media.kind        = infernix::MediaKind::Video;
    video.media.bytes       = std::move(bytes);
    video.media.media_type  = "video/mp4";
    video.media.source_name = "vfr.mp4";
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back(std::move(video));
    infernix::PromptInput input;
    input.messages.push_back(std::move(message));
    const auto prepared      = frontend.prepare(std::move(input));
    const auto& prepared_data = FrontendFactory::inspect(prepared);
    if (prepared_data.vision_items.size() != 1) { return check(false, "variable-rate video: not one vision item"); }
    const std::vector<double>& stamps = prepared_data.vision_items.front().timestamps;
    const std::array<double, 3> expected = {0.1, 3.3, 3.6};
    bool equal = stamps.size() == expected.size();
    for (std::size_t i = 0; equal && i < expected.size(); ++i) { equal = std::abs(stamps[i] - expected[i]) < 1e-6; }
    return check(equal, "variable-rate video timestamps are not the frame pairs' presentation times");
}

// Preparation publishes the hybrid prefix cache's lookup keys, which the Program's quote and
// admission read instead of hashing the prompt again: one chained hash per full 64-token block,
// as the prefix index computes it, and with media one Vision key per block that is zero before the
// first image and tells apart images that render to the same placeholder tokens.
int test_prefix_block_keys(const Frontend& frontend) {
    namespace pc = infernix::runtime::prefix_cache;
    std::vector<infernix::TokenId> tokens(200);
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        tokens[index] = fixture_byte_token(static_cast<std::uint8_t>('a' + index % 26));
    }
    const auto text       = frontend.prepare_tokens(tokens);
    const auto& text_data = FrontendFactory::inspect(text);
    int failures          = check(
        text_data.block_hashes.size() == 200 / pc::kBlockTokens && text_data.block_extras.empty() &&
            text_data.block_hashes == pc::block_lookup_hashes(text_data.token_ids, {}),
        "prepare_tokens did not publish the text prompt's block keys");

    std::string before, after;
    for (int index = 0; index < 160; ++index) {
        before.push_back(static_cast<char>('a' + index % 26));
        after.push_back(static_cast<char>('A' + index % 26));
    }
    const auto prepare_image = [&](std::vector<std::uint8_t> bytes) {
        infernix::MessagePart image;
        image.kind              = infernix::MessagePartKind::Media;
        image.media.kind        = infernix::MediaKind::Image;
        image.media.bytes       = std::move(bytes);
        image.media.media_type  = "image/x-portable-pixmap";
        image.media.source_name = "inline.ppm";
        infernix::ChatMessage message;
        message.role = infernix::ChatRole::User;
        message.parts.push_back(infernix::MessagePart{
            .kind = infernix::MessagePartKind::Text, .text = before, .media = {}});
        message.parts.push_back(std::move(image));
        message.parts.push_back(
            infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = after, .media = {}});
        infernix::PromptInput input;
        input.messages.push_back(std::move(message));
        return frontend.prepare(std::move(input));
    };
    const auto gradient      = prepare_image(gradient_ppm());
    const auto flat          = prepare_image(block_ppm(64, 64, 17));
    const auto& first        = FrontendFactory::inspect(gradient);
    const auto& second       = FrontendFactory::inspect(flat);
    const std::size_t blocks = first.token_ids.size() / pc::kBlockTokens;
    if (first.vision_items.size() != 1 || first.vision_items.front().token_spans.empty() ||
        first.token_ids != second.token_ids) {
        return failures + check(false, "block-key fixture: two same-sized images must render "
                                       "to one token sequence with one Vision item");
    }
    const std::size_t image_begin = first.vision_items.front().token_spans.front().begin;
    failures += check(image_begin >= pc::kBlockTokens && blocks > image_begin / pc::kBlockTokens,
                      "block-key fixture: the image must follow a full block and precede one");
    failures += check(
        first.block_extras.size() == blocks && second.block_extras.size() == blocks &&
            first.block_hashes == pc::block_lookup_hashes(first.token_ids, first.block_extras) &&
            second.block_hashes == pc::block_lookup_hashes(second.token_ids, second.block_extras),
        "prepare did not publish the media prompt's block keys");
    const std::size_t checked =
        std::min({blocks, first.block_extras.size(), second.block_extras.size()});
    for (std::size_t block = 0; block < checked; ++block) {
        const bool before_image = (block + 1) * pc::kBlockTokens <= image_begin;
        failures += check(before_image
                              ? first.block_extras[block] == 0 && second.block_extras[block] == 0 &&
                                    first.block_hashes[block] == second.block_hashes[block]
                              : first.block_extras[block] != 0 &&
                                    first.block_extras[block] != second.block_extras[block],
                          before_image ? "a block before the image carried a Vision key"
                                       : "a block from the image on did not identify the image");
    }
    // IC-D168: a gate's score of a turn is kept under the loop that the request ran, as its blocks are: another depth, or LoopCD off, is another key.
    {
        using infernix::models::qwen3_5::PreparedPromptData;
        constexpr std::uint64_t kTurn = 0x1234567890abcdefULL;
        PreparedPromptData full, one, two, cd_off;
        one.loop_mark      = 1;
        two.loop_mark      = 2;
        cd_off.loop_cd_off = true;
        std::vector<std::uint64_t> keys;
        for (const PreparedPromptData* prompt : {&full, &one, &two, &cd_off}) {
            keys.push_back(infernix::models::qwen3_5::detail::prompt_loop_key(*prompt, kTurn));
        }
        failures += check(keys[0] == kTurn, "a turn at the loop's full depth lost its plain key");
        std::sort(keys.begin(), keys.end());
        failures += check(std::adjacent_find(keys.begin(), keys.end()) == keys.end(), "two loop depths share a turn's key");
    }
    // RX-1049: a raw-ID prompt that carries the image's placeholder tokens but no image agrees with a prompt that has
    // the image only up to the image's first token, whichever of the two waits.
    {
        infernix::models::qwen3_5::PreparedPromptData raw = first;
        raw.vision_items.clear();
        const auto shared = static_cast<std::uint32_t>(first.token_ids.size() - 1U);
        failures += check(infernix::models::qwen3_5::detail::media_agreed_prefix(raw, first, shared) == image_begin,
                          "a raw-ID waiting prompt agreed past a sibling's image");
        failures += check(infernix::models::qwen3_5::detail::media_agreed_prefix(first, raw, shared) == image_begin,
                          "a waiting prompt with an image agreed past a raw-ID sibling");
        failures += check(infernix::models::qwen3_5::detail::media_agreed_prefix(first, first, shared) == shared,
                          "identical media inventories did not agree over the whole shared range");
    }
    return failures;
}

int test_cross_round_stop(const Frontend& frontend) {
    auto prompt = frontend.prepare_tokens({0});
    infernix::StopPolicy stop;
    stop.strings.push_back(infernix::StopString{.text = "STOP"});
    auto session = frontend.make_output_session(prompt, stop);

    const auto first_decision = session.preview_model(std::array<infernix::TokenId, 1>{1}, 2,
                                                      infernix::FinishReason::OutputLimit);
    int failures     = check(first_decision.accepted_tokens == 1 && !first_decision.finished(),
                             "cross-round stop ended before the stop string was complete");
    const auto first = session.commit_preview();
    failures += check(channel_text(first, infernix::OutputChannel::Content) == "hello",
                      "cross-round stop did not retain the ambiguous suffix");

    const auto second_decision = session.preview_model(std::array<infernix::TokenId, 1>{2}, 1,
                                                       infernix::FinishReason::OutputLimit);
    failures += check(second_decision.accepted_tokens == 1 &&
                          second_decision.finish_reason == infernix::FinishReason::StopString,
                      "cross-round stop did not select the exact terminal token prefix");
    const auto second = session.commit_preview();
    failures += check(second.empty(), "stop marker or same-token suffix leaked to output");
    failures += check(session.matched_stop_string() == std::optional<std::string>("STOP"),
                      "terminal output session lost the matched stop declaration");
    return failures;
}

int test_same_token_stop_priority(const Frontend& frontend) {
    auto prompt = frontend.prepare_tokens({0});
    infernix::StopPolicy stop;
    stop.strings = {
        infernix::StopString{.text = "tail", .include_in_output = true},
        infernix::StopString{.text = "OPtail"},
        infernix::StopString{.text = "OP", .include_in_output = true},
    };
    auto session        = frontend.make_output_session(prompt, stop);
    const auto decision = session.preview_model(std::array<infernix::TokenId, 1>{2}, 2,
                                                infernix::FinishReason::OutputLimit);
    int failures        = check(decision.accepted_tokens == 1 &&
                                    decision.finish_reason == infernix::FinishReason::StopString,
                                "same-token stop strings did not select a terminal prefix");
    const auto output   = session.commit_preview();
    failures += check(output.empty(),
                      "same-token stops did not prefer the earliest byte and declaration order");
    return failures;
}

// An unpublished stop ID ends the turn before its text can complete a stop string; the held suffix before it settles.
int test_stop_id_withheld_before_strings(const Frontend& frontend) {
    int failures = 0;
    // Token 1 spells "helloST", token 2 "OPtail".
    for (const bool published : {false, true}) {
        for (const bool cross_round : {false, true}) {
            auto prompt = frontend.prepare_tokens({0});
            infernix::StopPolicy stop;
            stop.token_ids          = {2};
            stop.publish_stop_token = published;
            stop.strings.push_back(infernix::StopString{.text = cross_round ? "STOP" : "tail"});
            auto session = frontend.make_output_session(prompt, stop);
            std::string text;
            if (cross_round) {
                (void)session.preview_model(std::array<infernix::TokenId, 1>{1}, 3,
                                            infernix::FinishReason::OutputLimit);
                text = channel_text(session.commit_preview(), infernix::OutputChannel::Content);
            }
            const auto decision = session.preview_model(std::array<infernix::TokenId, 1>{2}, 2,
                                                        infernix::FinishReason::OutputLimit);
            text += channel_text(session.commit_preview(), infernix::OutputChannel::Content);
            if (published) {
                // The published stop ID's text is read: it completes the stop string.
                failures += check(decision.finish_reason == infernix::FinishReason::StopString,
                                  "a published stop ID's text did not match the stop strings");
            } else {
                failures += check(decision.finish_reason == infernix::FinishReason::StopToken &&
                                      !session.matched_stop_string(),
                                  "an unpublished stop ID did not end the turn by its token");
                // Nothing of the withheld token's text, and the held "ST" of the earlier round settles.
                failures += check(text == (cross_round ? "helloST" : ""),
                                  "an unpublished stop ID leaked its text or dropped the held suffix");
            }
        }
    }
    return failures;
}

int test_terminal_flush(const Frontend& frontend) {
    auto prompt = frontend.prepare_tokens({0});
    infernix::StopPolicy stop;
    stop.strings.push_back(infernix::StopString{.text = "STOP"});
    auto session = frontend.make_output_session(prompt, stop);

    const auto first_decision = session.preview_model(std::array<infernix::TokenId, 1>{1}, 2,
                                                      infernix::FinishReason::OutputLimit);
    int failures     = check(first_decision.accepted_tokens == 1 && !first_decision.finished(),
                             "terminal flush setup unexpectedly finished");
    const auto first = session.commit_preview();
    failures += check(channel_text(first, infernix::OutputChannel::Content) == "hello",
                      "terminal flush setup did not retain the possible stop suffix");

    const auto terminal = session.preview_terminal(infernix::FinishReason::Cancelled);
    failures += check(terminal.accepted_tokens == 0 &&
                          terminal.finish_reason == infernix::FinishReason::Cancelled,
                      "between-round terminal preview returned the wrong decision");
    const auto flushed = session.commit_preview();
    failures += check(channel_text(flushed, infernix::OutputChannel::Content) == "ST",
                      "between-round terminal preview lost the pending stop suffix");
    return failures;
}

// A commit with no preview to commit (the Engine's protocol error) throws, so the Engine fails the request
// (or answers every request) instead of the process aborting in std::terminate.
int test_commit_without_preview_throws(const Frontend& frontend) {
    auto prompt  = frontend.prepare_tokens({0});
    auto session = frontend.make_output_session(prompt, infernix::StopPolicy{});
    (void)session.preview_model(std::array<infernix::TokenId, 1>{1}, 2, infernix::FinishReason::OutputLimit);
    (void)session.commit_preview();
    bool threw = false;
    try {
        (void)session.commit_preview(); // the preview was committed already
    } catch (const std::logic_error&) { threw = true; }
    return check(threw, "a second commit_preview without a new preview did not throw std::logic_error");
}

// The Engine builds the constraint vocabulary index on a startup thread while requests may already
// be arriving: concurrent warm-ups and a constrained request that races them share one build and
// all succeed.
int test_constraint_warm_up() {
    const Frontend frontend = make_frontend(resources());
    infernix::PromptInput input;
    input.options.enable_thinking = false;
    input.messages.push_back({.role  = infernix::ChatRole::User,
                              .parts = {{.kind = infernix::MessagePartKind::Text, .text = "x"}}});
    const auto prompt = frontend.prepare(input);

    std::atomic<int> thrown{0};
    std::vector<std::thread> warmers;
    for (int index = 0; index < 2; ++index) {
        warmers.emplace_back([&] {
            try {
                frontend.warm_constraints();
            } catch (...) { ++thrown; }
        });
    }
    auto session = frontend.make_output_session(prompt, {}, {}, {},
                                                infernix::OutputConstraint::choice({"yes", "no"}));
    for (std::thread& warmer : warmers) { warmer.join(); }
    frontend.warm_constraints();
    return check(thrown == 0 && session.constraint_observation().has_value(),
                 "a constrained request racing the startup vocabulary warm-up failed");
}

int test_tools_and_json_output() {
    const Frontend frontend = make_frontend(resources());
    infernix::PromptInput input;
    input.options.enable_thinking = false;
    input.messages.push_back({.role  = infernix::ChatRole::User,
                              .parts = {{.kind = infernix::MessagePartKind::Text, .text = "x"}}});
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"record","strict":true,"parameters":{"type":"object","properties":{"x":{"type":"string","const":"ready"}},"required":["x"],"additionalProperties":false}}})");
    auto prompt     = frontend.prepare(input);
    const auto body = infernix::OutputConstraint::json_schema(
        R"({"type":"object","properties":{"text":{"const":"<tool_call>"}},"required":["text"],"additionalProperties":false})");
    const std::string json = R"({"text":"<tool_call>"})";
    const std::string call = "<tool_call>\n<function=record>\n<parameter=x>\nready\n</"
                             "parameter>\n</function>\n</tool_call>";
    infernix::ToolChoice choice;
    choice.constraints = infernix::ToolConstraintMode::Automatic;
    int failures       = 0;
    for (const auto& text : {json, call}) {
        auto session = frontend.make_output_session(prompt, {}, {}, {}, body, choice);
        // A discarded alternative must not select the publication branch.
        const auto alternative = fixture_tokenizer().encode(text == json ? call : json);
        (void)session.preview_model(alternative, alternative.size() + 1,
                                    infernix::FinishReason::OutputLimit);
        session.discard_preview();
        failures += check(session.constraint_observation()->branch ==
                              infernix::ConstraintOutputBranch::Undecided,
                          "discarded output selected a constraint branch");
        const auto branch = text == json ? infernix::ConstraintOutputBranch::Content
                                         : infernix::ConstraintOutputBranch::Tools;
        std::string visible;
        for (auto token : fixture_tokenizer().encode(text)) {
            (void)session.preview_model(std::span(&token, 1), 1000,
                                        infernix::FinishReason::OutputLimit);
            visible += channel_text(session.commit_preview(), infernix::OutputChannel::Content);
            failures += check(session.constraint_observation()->branch == branch,
                              "committed incomplete output lost its branch");
        }
        auto complete = session.constraint_observation();
        failures += check(complete && complete->complete && !complete->terminated &&
                              complete->branch == branch,
                          "combined output lost complete-before-EOS state");
        const auto eos = frontend.default_stop_policy().token_ids.front();
        (void)session.preview_model(std::span(&eos, 1), 1, infernix::FinishReason::OutputLimit);
        visible += channel_text(session.commit_preview(), infernix::OutputChannel::Content);
        const auto observed = session.constraint_observation();
        const auto calls    = session.take_tool_calls();
        failures +=
            check(observed->terminated &&
                      observed->branch == (text == json ? infernix::ConstraintOutputBranch::Content
                                                        : infernix::ConstraintOutputBranch::Tools),
                  "combined output published the discarded branch");
        failures +=
            check(text == json ? visible == json && calls.empty()
                               : visible.empty() && calls.size() == 1 && calls[0].name == "record",
                  "JSON tool marker was parsed or actual tool framing leaked");
    }
    auto thinking_input                    = input;
    thinking_input.options.enable_thinking = true;
    auto thinking       = frontend.make_output_session(frontend.prepare(thinking_input), {}, {},
                                                       {.budget = 1}, body, choice);
    const auto thought  = frontend.tokenize_text("x");
    const auto boundary = thinking.preview_model(thought, 1000, infernix::FinishReason::OutputLimit);
    failures +=
        check(boundary.continuation == infernix::runtime::ContinuationAction::ApplyTargetControl,
              "combined output lost the thinking budget");
    (void)thinking.commit_preview();
    failures += check(thinking.constraint_observation()->branch ==
                              infernix::ConstraintOutputBranch::Undecided &&
                          !thinking.constraint_observation()->complete,
                      "reasoning selected or completed the JSON/tool branch");
    const auto control = thinking.pending_control_tokens();
    (void)thinking.preview_control(control, 1000);
    thinking.discard_preview();
    (void)thinking.preview_control(control, 1000);
    (void)thinking.commit_preview();
    const auto answer = fixture_tokenizer().encode(json);
    (void)thinking.preview_model(answer, answer.size(), infernix::FinishReason::OutputLimit);
    failures += check(
        channel_text(thinking.commit_preview(), infernix::OutputChannel::Content) == json &&
            thinking.constraint_observation()->complete &&
            thinking.constraint_observation()->branch == infernix::ConstraintOutputBranch::Content,
        "thinking control changed the combined output language");
    input.options.continuation = infernix::PromptContinuationMode::ContinueFinalAssistant;
    input.messages.push_back(
        {.role  = infernix::ChatRole::Assistant,
         .parts = {{.kind = infernix::MessagePartKind::Text, .text = "{\"text\":\""}}});
    auto continued    = frontend.prepare(input);
    auto session      = frontend.make_output_session(continued, {}, {}, {}, body, choice);
    const auto suffix = fixture_tokenizer().encode("<tool_call>\"}");
    (void)session.preview_model(suffix, suffix.size(), infernix::FinishReason::OutputLimit);
    const auto visible = channel_text(session.commit_preview(), infernix::OutputChannel::Content);
    failures += check(visible == "<tool_call>\"}" && session.take_tool_calls().empty() &&
                          session.constraint_observation()->complete &&
                          !session.constraint_observation()->terminated,
                      "combined JSON continuation changed literal marker or length completion");
    return failures;
}

int test_structured_tool_output() {
    const Frontend frontend = make_frontend(resources());

    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back(
        infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = "x", .media = {}});
    infernix::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"TaskUpdate","parameters":{"type":"object","properties":{"taskId":{"type":"string"},"enabled":{"type":"boolean"},"count":{"type":"integer"}},"required":["taskId"]}}})");
    auto prompt = frontend.prepare(std::move(input));
    auto session =
        frontend.make_output_session(prompt, {}, infernix::OutputOptions{.tool_name_max_length = 64});

    const std::string generated =
        "Calling.  \n<tool_call>\n<function=TaskUpdate>\n<parameter=taskId>\n1\n"
        "</parameter>\n<parameter=enabled>\n\n</parameter>\n<parameter=count>\nmany\n"
        "</parameter>\n</function>\n</tool_call>";
    const std::vector<infernix::TokenId> tokens = fixture_tokenizer().encode(generated);
    const auto decision = session.preview_model(tokens, static_cast<std::uint32_t>(tokens.size()),
                                                infernix::FinishReason::OutputLimit);
    int failures        = check(decision.finish_reason == infernix::FinishReason::OutputLimit,
                                "tool output did not reach the terminal transaction");
    const auto output   = session.commit_preview();
    failures += check(channel_text(output, infernix::OutputChannel::Content) == "Calling.",
                      "frontend did not hide the terminal tool-call suffix");
    const std::vector<infernix::GeneratedToolCall> calls = session.take_tool_calls();
    failures += check(calls.size() == 1 && calls.front().name == "TaskUpdate",
                      "frontend did not publish the structured tool call");
    failures += check(session.tool_call_parse_diagnostics() ==
                          infernix::ToolCallParseDiagnostics{
                              .marker_seen               = true,
                              .structured_call_count     = 1,
                              .empty_arguments_omitted   = 1,
                              .schema_mismatch_arguments = 1,
                              .fallback_reason = infernix::ToolCallParseFallbackReason::None,
                          },
                      "frontend did not retain tool-call parse diagnostics");
    if (!calls.empty()) {
        const nlohmann::json arguments = nlohmann::json::parse(calls.front().arguments_json);
        failures += check(arguments.at("taskId").is_string() && arguments.at("taskId") == "1" &&
                              !arguments.contains("enabled") && arguments.at("count") == "many",
                          "frontend did not preserve normalized tool arguments");
    }
    return failures;
}

// A deferred declaration joins the output contract after the listed tools but never the prompt:
// the tokens equal those of the listed tools alone, and a call to it parses under the default
// (constrained) tool contract.
int test_deferred_tool_declarations() {
    const Frontend frontend = make_frontend(resources());
    infernix::PromptInput listed;
    listed.options.enable_thinking = false;
    listed.messages.push_back({.role  = infernix::ChatRole::User,
                               .parts = {{.kind = infernix::MessagePartKind::Text, .text = "x"}}});
    listed.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"listed","parameters":{"type":"object","properties":{}}}})");
    infernix::PromptInput deferred = listed;
    deferred.options.deferred_tool_jsons.push_back(
        R"({"type":"function","function":{"name":"later","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})");
    const auto listed_prompt   = frontend.prepare(listed);
    const auto deferred_prompt = frontend.prepare(deferred);
    int failures               = check(FrontendFactory::inspect(listed_prompt).token_ids ==
                                           FrontendFactory::inspect(deferred_prompt).token_ids,
                                       "a deferred declaration changed the prompt tokens");

    auto session = frontend.make_output_session(deferred_prompt, {},
                                                infernix::OutputOptions{.tool_name_max_length = 64});
    const std::string generated =
        "<tool_call>\n<function=later>\n<parameter=city>\nParis\n</parameter>\n</function>\n"
        "</tool_call>";
    const std::vector<infernix::TokenId> tokens = fixture_tokenizer().encode(generated);
    (void)session.preview_model(tokens, static_cast<std::uint32_t>(tokens.size()),
                                infernix::FinishReason::OutputLimit);
    (void)session.commit_preview();
    const std::vector<infernix::GeneratedToolCall> calls = session.take_tool_calls();
    failures += check(calls.size() == 1 && calls.front().name == "later" &&
                          nlohmann::json::parse(calls.front().arguments_json).at("city") == "Paris",
                      "a call to a deferred declaration was not parsed");
    return failures;
}

// A call that only repeats itself ends as at the output's limit, under the tool constraints and without them, at one token whatever the
// rounds: the call before it stays, and no reader keeps what there is of the open one (models/call_loop.h).
int test_repeated_call_text() {
    const Frontend frontend = make_frontend(resources());
    infernix::PromptInput input;
    input.options.enable_thinking = false;
    input.messages.push_back({.role = infernix::ChatRole::User, .parts = {{.kind = infernix::MessagePartKind::Text, .text = "x"}}});
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"text":{"type":"string"}}}}})");
    const auto prompt      = frontend.prepare(input);
    const std::string open = "<tool_call>\n<function=write>\n<parameter=text>\n";
    std::string text       = open + "a\n</parameter>\n</function>\n</tool_call>\n" + open;
    for (int i = 0; i < 6000; ++i) { text += " }"; }
    const std::vector<infernix::TokenId> tokens = fixture_tokenizer().encode(text);
    int failures                                = 0;
    for (const bool constrained : {true, false}) {
        std::size_t alone = 0;
        for (const std::size_t width : {1U, 7U, 200U}) {
            infernix::ToolChoice choice;
            if (!constrained) { choice.constraints = infernix::ToolConstraintMode::Automatic; }
            auto session     = frontend.make_output_session(prompt, {}, infernix::OutputOptions{.tolerant_tool_calls = !constrained}, {}, {}, choice);
            std::size_t used = 0;
            infernix::FinishReason finish = infernix::FinishReason::None;
            while (used < tokens.size() && finish == infernix::FinishReason::None) {
                const auto step = session.preview_model(std::span(tokens).subspan(used, std::min(width, tokens.size() - used)), 1U << 20,
                                                        infernix::FinishReason::OutputLimit);
                (void)session.commit_preview();
                used += step.accepted_tokens;
                finish = step.finish_reason;
            }
            if (alone == 0) { alone = used; }
            const auto calls = session.take_tool_calls();
            failures += check(finish == infernix::FinishReason::OutputLimit && used == alone && used < tokens.size() && calls.size() == 1 &&
                                  nlohmann::json::parse(calls.front().arguments_json).at("text") == "a" &&
                                  session.tool_call_parse_diagnostics().repeated_call_text,
                              (std::string("a repeated call's end (") + (constrained ? "constrained" : "free") + ", rounds of " + std::to_string(width) +
                                  "): " + std::to_string(used) + " of " + std::to_string(tokens.size()) + ", " + std::to_string(calls.size()) + " calls").c_str());
        }
    }
    return failures;
}

// So does a string of a JSON answer, also one the prompt has begun; rows of an array that repeat are left alone.
int test_repeated_answer_text() {
    const Frontend frontend = make_frontend(resources());
    int failures            = 0;
    const auto run          = [&](const std::string& begun, const std::string& text, std::size_t width) {
        infernix::PromptInput input;
        input.options.enable_thinking = false;
        input.messages.push_back({.role = infernix::ChatRole::User, .parts = {{.kind = infernix::MessagePartKind::Text, .text = "x"}}});
        if (!begun.empty()) {
            input.messages.push_back({.role = infernix::ChatRole::Assistant, .parts = {{.kind = infernix::MessagePartKind::Text, .text = begun}}});
            input.options.continuation = infernix::PromptContinuationMode::ContinueFinalAssistant;
        }
        const std::vector<infernix::TokenId> tokens = fixture_tokenizer().encode(text);
        auto session     = frontend.make_output_session(frontend.prepare(input), {}, {}, {}, infernix::OutputConstraint::json_object());
        std::size_t used = 0;
        auto finish      = infernix::FinishReason::None;
        while (used < tokens.size() && finish == infernix::FinishReason::None) {
            const auto step = session.preview_model(std::span(tokens).subspan(used, std::min(width, tokens.size() - used)), 1U << 20,
                                                    infernix::FinishReason::OutputLimit);
            (void)session.commit_preview();
            used += step.accepted_tokens;
            finish = step.finish_reason;
        }
        failures += check((finish == infernix::FinishReason::OutputLimit) == session.tool_call_parse_diagnostics().repeated_answer_text,
                          "the end of a repeated JSON string is not reported");
        return finish == infernix::FinishReason::OutputLimit ? used : std::size_t{0};
    };
    std::string words, rows = "{\"rows\": [";
    for (int i = 0; i < 6000; ++i) { words += " }"; }
    for (int i = 0; i < 6000; ++i) { rows += "0, "; }
    const std::size_t alone = run("", "{\"text\": \"" + words, 1);
    failures += check(alone != 0 && run("", "{\"text\": \"" + words, 7) == alone && run("", "{\"text\": \"" + words, 200) == alone,
                      "a repeated JSON string did not end at one token whatever the rounds");
    failures += check(run("{\"text\": \"", words, 7) != 0, "a repeated string that the prompt began went on");
    failures += check(run("", rows, 7) == 0, "rows of a JSON answer that repeat were ended");
    return failures;
}

int test_reasoning_split(const Frontend& frontend) {
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back(
        infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = "x", .media = {}});
    infernix::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.continuation    = infernix::PromptContinuationMode::NewAssistantTurn;
    input.options.enable_thinking = true;
    auto prompt                   = frontend.prepare(std::move(input));

    auto canonical_session = frontend.make_output_session(prompt, {});
    const std::vector<infernix::TokenId> canonical_tokens =
        fixture_tokenizer().encode("thought\n</think>\n\n");
    const auto canonical = canonical_session.preview_model(
        canonical_tokens, static_cast<std::uint32_t>(canonical_tokens.size() + 1U),
        infernix::FinishReason::OutputLimit);
    int failures =
        check(canonical.accepted_tokens == canonical_tokens.size() && !canonical.finished() &&
                  canonical.prefix_execution_split_after == canonical_tokens.size(),
              "canonical reasoning close did not publish its exact token execution frontier");
    (void)canonical_session.commit_preview();

    // Tokens 3 and 4 spell "thought</think>\n\nanswer" without the close token: still reasoning.
    auto session = frontend.make_output_session(prompt, {});
    const std::array<infernix::TokenId, 2> tokens{3, 4};
    const auto decision = session.preview_model(tokens, 2, infernix::FinishReason::OutputLimit);
    failures += check(decision.accepted_tokens == 2 &&
                          decision.finish_reason == infernix::FinishReason::OutputLimit &&
                          !decision.prefix_execution_split_after,
                      "a close spelled across ordinary tokens produced an execution frontier");
    const auto output = session.commit_preview();
    failures += check(channel_text(output, infernix::OutputChannel::Reasoning) ==
                              "thought</think>\n\nanswer" &&
                          channel_text(output, infernix::OutputChannel::Content).empty(),
                      "a close spelled across ordinary tokens ended the reasoning");
    failures += check(session.reasoning_tokens() == 2,
                      "reasoning token usage did not count accepted reasoning tokens exactly");

    // The close token splits the channels and drops the answer's leading separator.
    auto closed = frontend.make_output_session(prompt, {});
    std::vector<infernix::TokenId> close_tokens = fixture_tokens("thought");
    close_tokens.push_back(kFixtureThinkCloseToken);
    const auto answer = fixture_tokens("\n\nanswer");
    close_tokens.insert(close_tokens.end(), answer.begin(), answer.end());
    (void)closed.preview_model(close_tokens, static_cast<std::uint32_t>(close_tokens.size()),
                               infernix::FinishReason::OutputLimit);
    const auto closed_output = closed.commit_preview();
    failures += check(channel_text(closed_output, infernix::OutputChannel::Reasoning) == "thought" &&
                          channel_text(closed_output, infernix::OutputChannel::Content) == "answer",
                      "the close token did not split reasoning and content");
    failures += check(closed.reasoning_tokens() == 8,
                      "reasoning usage did not end with the close token");
    return failures;
}

infernix::models::qwen3_5::PreparedPrompt thinking_prompt(const Frontend& frontend) {
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back(
        infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = "x", .media = {}});
    infernix::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.continuation    = infernix::PromptContinuationMode::NewAssistantTurn;
    input.options.enable_thinking = true;
    return frontend.prepare(std::move(input));
}

template <class Callable>
bool throws_request_output_error(Callable&& callable) {
    try {
        callable();
    } catch (const infernix::runtime::RequestOutputError&) { return true; } catch (...) {}
    return false;
}

int test_constrained_thinking_control(const Frontend& frontend) {
    const auto grammar = infernix::OutputConstraint::grammar("root ::= \" yes\"");
    // The budget closes the thinking with the control, whose framing never reaches the content.
    auto session = frontend.make_output_session(thinking_prompt(frontend), {}, {}, {.budget = 1},
                                                grammar);
    const auto decision =
        session.preview_model(frontend.tokenize_text("x"), 512, infernix::FinishReason::OutputLimit);
    int failures =
        check(decision.continuation == infernix::runtime::ContinuationAction::ApplyTargetControl,
              "the constrained thinking budget did not request its control");
    (void)session.commit_preview();
    const auto control = session.pending_control_tokens();
    if (control.empty()) return failures + check(false, "constrained thinking control is missing");
    (void)session.preview_control(control, 512);
    auto closed = session.commit_preview();
    failures += check(channel_text(closed, infernix::OutputChannel::Content).empty(),
                      "thinking framing leaked into constrained content");
    (void)session.preview_model(frontend.tokenize_text(" yes"), 512,
                                infernix::FinishReason::OutputLimit);
    failures +=
        check(channel_text(session.commit_preview(), infernix::OutputChannel::Content) == " yes",
              "constrained content lost its leading space after thinking");

    // The model's close token without a line break before it closes the constrained thinking
    // (so no budget control is due), and the grammar then requires exactly the separator.
    auto natural = frontend.make_output_session(thinking_prompt(frontend), {}, {}, {.budget = 2},
                                                grammar);
    std::vector<infernix::TokenId> thought = fixture_tokens("x");
    thought.push_back(kFixtureThinkCloseToken);
    const auto close = natural.preview_model(thought, 512, infernix::FinishReason::OutputLimit);
    failures += check(close.continuation == infernix::runtime::ContinuationAction::Decode &&
                          !close.finished(),
                      "the constrained close token left the thinking open");
    const auto thought_output = natural.commit_preview();
    failures += check(channel_text(thought_output, infernix::OutputChannel::Reasoning) == "x" &&
                          channel_text(thought_output, infernix::OutputChannel::Content).empty(),
                      "the constrained close token was published");
    failures += check(throws_request_output_error([&] {
                          (void)natural.preview_model(frontend.tokenize_text(" yes"), 512,
                                                      infernix::FinishReason::OutputLimit);
                      }),
                      "the grammar admitted content without the close separator");
    natural.discard_preview();
    (void)natural.preview_model(fixture_tokens("\n\n yes"), 512, infernix::FinishReason::OutputLimit);
    failures +=
        check(channel_text(natural.commit_preview(), infernix::OutputChannel::Content) == " yes",
              "the separator after the close token was published or the content lost its space");

    // The close spelled with ordinary tokens is reasoning for both the grammar and the decoder.
    auto spelled = frontend.make_output_session(thinking_prompt(frontend), {}, {}, {}, grammar);
    (void)spelled.preview_model(fixture_tokens("x</think>\n\n yes"), 512,
                                infernix::FinishReason::OutputLimit);
    const auto spelled_output = spelled.commit_preview();
    failures += check(channel_text(spelled_output, infernix::OutputChannel::Content).empty() &&
                          channel_text(spelled_output, infernix::OutputChannel::Reasoning) ==
                              "x</think>\n\n yes" &&
                          !spelled.constraint_observation()->complete,
                      "a close spelled with ordinary tokens ended the constrained thinking");
    return failures;
}

// A token the grammar refuses fails only its request: the Engine releases that row and keeps
// serving, so the refusal must surface as a request-scoped runtime::RequestOutputError.
int test_grammar_refusal_is_request_scoped(const Frontend& frontend) {
    auto prompt  = thinking_prompt(frontend);
    auto session = frontend.make_output_session(
        prompt, {}, {}, {.budget = 1}, infernix::OutputConstraint::grammar("root ::= \" yes\""));
    (void)session.preview_model(frontend.tokenize_text("x"), 512, infernix::FinishReason::OutputLimit);
    (void)session.commit_preview();
    (void)session.preview_control(session.pending_control_tokens(), 512);
    (void)session.commit_preview();
    int failures = 0;
    bool request_scoped = false;
    try {
        (void)session.preview_model(frontend.tokenize_text(" no"), 512,
                                    infernix::FinishReason::OutputLimit);
    } catch (const infernix::runtime::RequestOutputError&) {
        request_scoped = true;
    } catch (...) {}
    failures += check(request_scoped, "a refused grammar token did not fail only its request");
    session.discard_preview();
    (void)session.preview_model(frontend.tokenize_text(" yes"), 512,
                                infernix::FinishReason::OutputLimit);
    failures +=
        check(channel_text(session.commit_preview(), infernix::OutputChannel::Content) == " yes",
              "a refused token left tentative grammar state behind");
    return failures;
}

// Publishes `tokens` through a fresh session in rounds of `round` tokens (the whole output as one
// round when zero) and returns the concatenated (reasoning, content) and the calls as
// "name arguments".
struct Published {
    std::string reasoning;
    std::string content;
    std::vector<std::string> calls;

    bool operator==(const Published&) const = default;
};

template <class MakeSession>
Published publish_rounds(MakeSession&& make_session, const std::vector<infernix::TokenId>& tokens,
                         std::size_t round) {
    auto session = make_session();
    Published published;
    const std::size_t width = round == 0 ? tokens.size() : round;
    auto budget             = static_cast<std::uint32_t>(tokens.size());
    for (std::size_t at = 0; at < tokens.size(); at += width) {
        const std::size_t count = std::min(width, tokens.size() - at);
        const auto decision     = session.preview_model(
            std::span<const infernix::TokenId>(tokens.data() + at, count), budget,
            infernix::FinishReason::OutputLimit);
        budget -= decision.accepted_tokens;
        const auto output = session.commit_preview();
        published.reasoning += channel_text(output, infernix::OutputChannel::Reasoning);
        published.content += channel_text(output, infernix::OutputChannel::Content);
        if (decision.finished()) { break; }
    }
    for (const auto& call : session.take_tool_calls()) {
        published.calls.push_back(call.name + " " + call.arguments_json);
    }
    return published;
}

// The reasoning ends at the model's close token wherever it appears, with or without a line break
// after it; the close spelled with ordinary tokens, in one token or across several, stays reasoning.
// Every split of the output into decode rounds publishes the same channels.
int test_reasoning_close_by_token_identity(const Frontend& frontend) {
    const auto make_session = [&] { return frontend.make_output_session(thinking_prompt(frontend), {}); };
    int failures            = 0;

    std::vector<infernix::TokenId> tokens = fixture_tokens("discussing the </think>\n\ntag.\n");
    tokens.push_back(kFixtureThinkCloseToken);
    const auto answer = fixture_tokens("'; the answer");
    tokens.insert(tokens.end(), answer.begin(), answer.end());
    const Published whole = publish_rounds(make_session, tokens, 0);
    failures += check(whole.reasoning == "discussing the </think>\n\ntag.\n" &&
                          whole.content == "'; the answer",
                      "the reasoning did not end exactly at the close token");
    for (const std::size_t round : {1U, 2U, 3U, 7U}) {
        failures += check(publish_rounds(make_session, tokens, round) == whole,
                          "decode rounds changed the reasoning/content split");
    }

    // Only the token closes: a quoted close spelled with ordinary tokens that is followed by a line
    // break, even at the end of the turn, stays reasoning.
    const auto spelled = fixture_tokens("the tag </think>\n\nis framing\n</think>");
    for (const std::size_t round : {0U, 1U}) {
        const Published open = publish_rounds(make_session, spelled, round);
        failures += check(open.reasoning == "the tag </think>\n\nis framing\n</think>" &&
                              open.content.empty(),
                          "a close spelled with ordinary tokens ended the reasoning");
    }
    return failures;
}

// A close token after the reasoning has closed is the model's stray framing (NU-08): the answer publishes nothing for
// it, whatever the decode rounds, so it never enters the history a client sends back; raw output keeps its bytes, and
// its spelling in ordinary tokens stays answer text.
int test_stray_reasoning_close_is_dropped(const Frontend& frontend) {
    int failures = 0;
    std::vector<infernix::TokenId> tokens = fixture_tokens("thought");
    tokens.push_back(kFixtureThinkCloseToken);
    const auto first = fixture_tokens("'; first");
    tokens.insert(tokens.end(), first.begin(), first.end());
    tokens.push_back(kFixtureThinkCloseToken);
    const auto second = fixture_tokens(" second </think> spelled");
    tokens.insert(tokens.end(), second.begin(), second.end());
    const auto make_session = [&] { return frontend.make_output_session(thinking_prompt(frontend), {}); };
    for (const std::size_t round : {0U, 1U, 3U}) {
        const Published published = publish_rounds(make_session, tokens, round);
        failures += check(published.reasoning == "thought" &&
                              published.content == "'; first second </think> spelled",
                          "a close token after the reasoning closed was published as answer text");
    }
    const auto make_raw = [&] {
        return frontend.make_output_session(thinking_prompt(frontend), {}, infernix::OutputOptions{.raw = true});
    };
    const Published raw = publish_rounds(make_raw, tokens, 0);
    failures += check(raw.content.find("first</think> second") != std::string::npos,
                      "raw output dropped a close token's bytes");
    return failures;
}

// FD-34: inside a tool call the close token is text the call quotes (an edit of a chat template), on the constrained route
// and the free one, whatever the decode rounds; after the call it is stray framing again.
int test_reasoning_close_inside_a_call(const Frontend& frontend) {
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back(infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = "x", .media = {}});
    infernix::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = true;
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}})");
    const auto prompt = frontend.prepare(std::move(input));
    std::vector<infernix::TokenId> tokens = fixture_tokens("thought");
    tokens.push_back(kFixtureThinkCloseToken);
    const auto add = [&](std::string_view text) {
        for (const infernix::TokenId token : fixture_tokens(text)) { tokens.push_back(token); }
    };
    add("\n\n");
    tokens.push_back(kFixtureToolCallToken);
    add("\n<function=lookup>\n<parameter=q>\nend ");
    tokens.push_back(kFixtureThinkCloseToken);
    add(" here\n</parameter>\n</function>\n</tool_call>");
    int failures = 0;
    for (const auto mode : {infernix::ToolConstraintMode::Basic, infernix::ToolConstraintMode::Automatic}) {
        const auto make_session = [&] {
            infernix::ToolChoice choice;
            choice.constraints = mode;
            return frontend.make_output_session(prompt, {}, {}, {}, {}, choice);
        };
        for (const std::size_t round : {0U, 1U, 3U}) {
            const Published published = publish_rounds(make_session, tokens, round);
            failures += check(published.calls == std::vector<std::string>{R"(lookup {"q":"end </think> here"})"},
                              "a close token inside a call's value was dropped");
        }
    }
    return failures;
}

// A value can quote the closer of a call before it quotes the close token (a chat template holds both), so a close token
// after a `</tool_call>` is the value's text while the call goes on: right after that closer too, and where the closer ends
// quoted closing lines. Where the call did end there, the token is stray framing: on the free route the call still runs
// when nothing follows it, further calls included, and text after it comes back without the token.
int test_reasoning_close_after_a_quoted_closer(const Frontend& frontend) {
    infernix::PromptInput input;
    input.options.enable_thinking = false;
    input.messages.push_back({.role  = infernix::ChatRole::User,
                              .parts = {{.kind = infernix::MessagePartKind::Text, .text = "x"}}});
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"text":{"type":"string"}}}}})");
    const auto prompt           = frontend.prepare(std::move(input));
    const infernix::TokenId eos = frontend.default_stop_policy().token_ids.front();
    // The markers as the model's own tokens.
    const auto tokens = [&](std::string_view text) {
        std::vector<infernix::TokenId> ids = fixture_tokenizer().encode(text);
        ids.push_back(eos);
        return ids;
    };
    const auto call = [](std::string_view value) {
        return "<tool_call>\n<function=write>\n<parameter=text>\n" + std::string(value) +
               "\n</parameter>\n</function>\n</tool_call>";
    };
    const auto published = [](std::string_view value) {
        return "write " + nlohmann::json{{"text", std::string(value)}}.dump();
    };
    const std::string closing_lines = "\n</parameter>\n</function>\n</tool_call>";
    const std::vector<std::string> values{"a</tool_call>b</think>c", "a</tool_call></think>",
                                          "a call ends with" + closing_lines + "\n\nand thinking with </think> here"};
    int failures = 0;
    for (const auto mode : {infernix::ToolConstraintMode::Basic, infernix::ToolConstraintMode::Automatic}) {
        const auto make_session = [&] {
            infernix::ToolChoice choice;
            choice.constraints = mode;
            return frontend.make_output_session(prompt, {}, {}, {}, {}, choice);
        };
        const bool constrained  = mode == infernix::ToolConstraintMode::Basic;
        const std::string route = constrained ? " (constrained)" : " (free)";
        for (const std::size_t round : {0U, 1U, 3U}) {
            for (const std::string& value : values) {
                const Published turn = publish_rounds(make_session, tokens("Go: " + call(value)), round);
                failures += check(turn.content == "Go:" && turn.calls == std::vector<std::string>{published(value)},
                                  ("a close token after a quoted </tool_call> was dropped" + route + ": " +
                                   (turn.calls.empty() ? turn.content : turn.calls.front()))
                                      .c_str());
            }
            // The constrained route's masks take no text after a call.
            if (constrained) { continue; }
            const Published ended = publish_rounds(make_session, tokens(call("a") + "</think>"), round);
            failures += check(ended.content.empty() && ended.calls == std::vector<std::string>{published("a")},
                              ("a stray close token after a call turned it into text: " + ended.content).c_str());
            const Published two = publish_rounds(make_session, tokens(call("a") + "\n</think>\n\n" + call("b")), round);
            failures += check(two.content.empty() && two.calls == std::vector<std::string>{published("a"), published("b")},
                              ("a stray close token between two calls turned them into text: " + two.content).c_str());
            const Published prose = publish_rounds(make_session, tokens(call("a") + " Done.</think> Next."), round);
            failures += check(prose.content == call("a") + " Done. Next." && prose.calls.empty(),
                              ("a stray close token in the text after a call was published: " + prose.content).c_str());
        }
    }
    return failures;
}

// On the constrained route a close token in the answer publishes nothing, but the masks read its bytes when they decide
// whether Markdown code quotes a later `<tool_call>` token, and the decoder decides the same. Named in inline code it leaves
// that code closed, so a call after it on its line is the grammar's, a strict tool's too. After a line break it is text on
// the line that a span left open before it reaches, so a call right after it is free text, a call only where the turn ends
// with it (the two disagreed there, and prose after that call ended the request with an error). White space around it still
// belongs to the call.
int test_call_after_a_reasoning_close_in_the_answer(const Frontend& frontend) {
    const infernix::TokenId eos = frontend.default_stop_policy().token_ids.front();
    const std::string call      = "<tool_call>\n<function=write>\n<parameter=text>\na\n</parameter>\n</function>\n</tool_call>";
    const std::vector<std::string> made{R"(write {"text":"a"})"};
    struct Case {
        std::string text;
        std::string content;
        std::vector<std::string> calls;
    };
    const std::vector<Case> cases{
        {"The `</think>` tag was missing, let me fix it:" + call, "The `` tag was missing, let me fix it:", made},
        {"The ` is stray.\n</think>" + call + " Done.", "The ` is stray.\n" + call + " Done.", {}},
        {"Fixed it.\n</think>\n\n" + call, "Fixed it.", made},
    };
    int failures = 0;
    for (const bool strict : {false, true}) {
        infernix::PromptInput input;
        input.options.enable_thinking = false;
        input.messages.push_back({.role  = infernix::ChatRole::User,
                                  .parts = {{.kind = infernix::MessagePartKind::Text, .text = "x"}}});
        input.options.tool_jsons.push_back(
            std::string(R"({"type":"function","function":{"name":"write","strict":)") + (strict ? "true" : "false") +
            R"(,"parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false}}})");
        const auto prompt       = frontend.prepare(std::move(input));
        const auto make_session = [&] { return frontend.make_output_session(prompt, {}); };
        for (const Case& c : cases) {
            // The markers as the model's own tokens.
            std::vector<infernix::TokenId> tokens = fixture_tokenizer().encode(c.text);
            tokens.push_back(eos);
            for (const std::size_t round : {0U, 1U, 3U}) {
                const std::string label = (strict ? " (strict): " : ": ") + c.text;
                try {
                    const Published turn = publish_rounds(make_session, tokens, round);
                    failures += check(turn.content == c.content && turn.calls == c.calls,
                                      ("a close token in the answer moved the call after it" + label + " gave [" + turn.content + "]")
                                          .c_str());
                } catch (const std::exception& error) {
                    failures += check(false, ("a close token in the answer failed the turn" + label + ": " + error.what()).c_str());
                }
            }
        }
    }
    return failures;
}

// IC-D9: a constraint on the answer admits the close token as text, so it publishes as generated (it was dropped, and the
// answer no longer met its constraint). With thinking, only the token that ends the reasoning is framing. A turn whose
// grammar covers its tool calls only keeps the rule for free text.
int test_reasoning_close_in_a_constrained_answer(const Frontend& frontend) {
    infernix::PromptInput input;
    input.options.enable_thinking = false;
    input.messages.push_back({.role  = infernix::ChatRole::User,
                              .parts = {{.kind = infernix::MessagePartKind::Text, .text = "x"}}});
    const auto answer = [](std::string_view before, std::string_view after) {
        std::vector<infernix::TokenId> tokens = fixture_tokens(before);
        tokens.push_back(kFixtureThinkCloseToken);
        const auto rest = fixture_tokens(after);
        tokens.insert(tokens.end(), rest.begin(), rest.end());
        return tokens;
    };
    int failures          = 0;
    const auto plain      = frontend.prepare(input);
    const auto json       = infernix::OutputConstraint::json_schema(
        R"({"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false})");
    const auto thinking   = thinking_prompt(frontend);
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"record","strict":true,"parameters":{"type":"object","properties":{"x":{"type":"string"}},"required":["x"],"additionalProperties":false}}})");
    const auto with_tools = frontend.prepare(input);
    infernix::ToolChoice automatic;
    automatic.constraints = infernix::ToolConstraintMode::Automatic;
    for (const std::size_t round : {0U, 1U, 3U}) {
        const Published chosen = publish_rounds(
            [&] { return frontend.make_output_session(plain, {}, {}, {}, infernix::OutputConstraint::choice({"a</think>b", "c"})); },
            answer("a", "b"), round);
        failures += check(chosen.content == "a</think>b", (std::string("a choice lost its close token: ") + chosen.content).c_str());
        const Published object = publish_rounds([&] { return frontend.make_output_session(plain, {}, {}, {}, json); },
                                                answer(R"({"text":"end )", R"( here"})"), round);
        failures += check(object.content == R"({"text":"end </think> here"})", (std::string("a JSON answer lost its close token: ") + object.content).c_str());
        std::vector<infernix::TokenId> thought = answer("thought", R"(

{"text":"end )");
        const auto tail = answer("", R"( here"})");
        thought.insert(thought.end(), tail.begin(), tail.end());
        const Published reasoned = publish_rounds([&] { return frontend.make_output_session(thinking, {}, {}, {}, json); }, thought, round);
        failures += check(reasoned.reasoning == "thought" && reasoned.content == R"({"text":"end </think> here"})",
                          (std::string("a JSON answer after thinking lost its close token: ") + reasoned.content).c_str());
        const Published beside = publish_rounds(
            [&] { return frontend.make_output_session(with_tools, {}, {}, {}, json, automatic); },
            answer(R"({"text":"end )", R"( here"})"), round);
        failures += check(beside.content == R"({"text":"end </think> here"})", (std::string("a JSON answer beside tools lost its close token: ") + beside.content).c_str());
        const Published free = publish_rounds(
            [&] { return frontend.make_output_session(with_tools, {}, {}, {}, {}, automatic); }, answer("end ", "here"), round);
        failures += check(free.content == "end here", (std::string("a tool grammar published a stray close token in free text: ") + free.content).c_str());
    }
    return failures;
}

// A reply in open thinking reports its end-of-turn exclusion (the close token and the model's default stop tokens)
// until it commits the close; a reply that starts outside thinking, or allows the end there, reports none.
int test_reasoning_ban(const Frontend& frontend) {
    auto prompt                     = thinking_prompt(frontend);
    const auto& defaults            = frontend.default_stop_policy().token_ids;
    auto session                    = frontend.make_output_session(prompt, {});
    const infernix::runtime::ReasoningBan open = session.reasoning_ban();
    int failures = check(open.active() && open.close == kFixtureThinkCloseToken && !defaults.empty() &&
                             open.ends[0] == defaults[0] && (defaults.size() < 2 || open.ends[1] == defaults[1]),
                         "an open thinking did not report the close token and the default stop tokens");
    std::vector<infernix::TokenId> tokens = fixture_tokens("thought");
    (void)session.preview_model(tokens, 64, infernix::FinishReason::OutputLimit);
    (void)session.commit_preview();
    failures += check(session.reasoning_ban().active(), "thinking without its close ended the exclusion");
    tokens = {kFixtureThinkCloseToken};
    const auto answer = fixture_tokens("\n\nanswer");
    tokens.insert(tokens.end(), answer.begin(), answer.end());
    (void)session.preview_model(tokens, 64, infernix::FinishReason::OutputLimit);
    failures += check(session.reasoning_ban().active(), "a previewed close ended the exclusion before its commit");
    (void)session.commit_preview();
    failures += check(!session.reasoning_ban().active(), "the committed close did not end the exclusion");
    auto allowed = frontend.make_output_session(prompt, {}, {}, infernix::ThinkingControlOptions{.end_turn_in_thinking = true});
    failures += check(!allowed.reasoning_ban().active(), "end_turn_in_thinking did not lift the exclusion");

    // A reply that declares tools also withholds the call opener while its thinking is open (candidates WD-40: on the
    // unconstrained route a call written inside thinking could never end the turn); without tools nothing is withheld.
    failures += check(open.withheld == -1, "a reply without tools withheld a token in its thinking");
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back(infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = "x", .media = {}});
    infernix::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.continuation    = infernix::PromptContinuationMode::NewAssistantTurn;
    input.options.enable_thinking = true;
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}})");
    const auto tool_prompt = frontend.prepare(std::move(input));
    auto with_tools        = frontend.make_output_session(tool_prompt, {});
    const infernix::runtime::ReasoningBan tool_ban = with_tools.reasoning_ban();
    failures += check(tool_ban.active() && tool_ban.withheld == kFixtureToolCallToken &&
                          tool_ban.close == kFixtureThinkCloseToken,
                      "a reply with tools did not withhold the call opener in its open thinking");
    auto tools_allowed = frontend.make_output_session(tool_prompt, {}, {},
                                                      infernix::ThinkingControlOptions{.end_turn_in_thinking = true});
    failures += check(!tools_allowed.reasoning_ban().active(),
                      "end_turn_in_thinking did not lift the call opener's exclusion");
    return failures;
}

// The request log's model_thinking_tokens counts the model's thinking without a budget too
// (upstream Neroued/ninfer#373): the thinking and its close, as the presentation decoder counts
// reasoning tokens, never the whole answer.
int test_thinking_tokens_without_budget(const Frontend& frontend) {
    auto prompt  = thinking_prompt(frontend);
    auto session = frontend.make_output_session(prompt, {});
    const std::vector<infernix::TokenId> thought = fixture_tokens("weighing it up");
    std::vector<infernix::TokenId> tokens        = thought;
    const auto answer                            = fixture_tokens("\n\nanswer");
    tokens.push_back(kFixtureThinkCloseToken);
    tokens.insert(tokens.end(), answer.begin(), answer.end());
    (void)session.preview_model(tokens, 64, infernix::FinishReason::OutputLimit);
    (void)session.commit_preview();
    const infernix::ThinkingBudgetStats stats = session.thinking_stats();
    int failures = check(!stats.configured_budget &&
                             stats.model_thinking_tokens >= thought.size() + 1U &&
                             stats.model_thinking_tokens < tokens.size() &&
                             stats.model_thinking_tokens == session.reasoning_tokens() &&
                             stats.injected_tokens == 0 && !stats.applied,
                         "thinking tokens were not counted without a thinking budget");
    // DR-367: the canonical count (the n-gram archive's) is the split output's reasoning count, and raw output, which
    // shows no reasoning, keeps it.
    // RX-956: raw output has one channel, so a reasoning stop could never match: refused, not ignored.
    {
        infernix::StopPolicy reasoning_stop;
        reasoning_stop.strings.push_back(
            infernix::StopString{.text = "loop", .channel = infernix::OutputChannel::Reasoning});
        bool refused = false;
        try {
            (void)frontend.make_output_session(prompt, reasoning_stop, infernix::OutputOptions{.raw = true});
        } catch (const std::invalid_argument&) { refused = true; }
        failures += check(refused, "a reasoning stop string was accepted with raw output");
    }
    auto raw = frontend.make_output_session(prompt, {}, infernix::OutputOptions{.raw = true});
    (void)raw.preview_model(tokens, 64, infernix::FinishReason::OutputLimit);
    (void)raw.commit_preview();
    failures += check(session.canonical_reasoning_tokens() == session.reasoning_tokens() &&
                          raw.reasoning_tokens() == 0 &&
                          raw.canonical_reasoning_tokens() == session.canonical_reasoning_tokens(),
                      ("raw output changed the canonical thinking count (" +
                       std::to_string(raw.canonical_reasoning_tokens()) + " raw, " +
                       std::to_string(session.canonical_reasoning_tokens()) + " split)")
                          .c_str());
    return failures;
}

int test_reasoning_close_resolves_at_terminal(const Frontend& frontend) {
    auto prompt  = thinking_prompt(frontend);
    auto session = frontend.make_output_session(prompt, {});

    std::vector<infernix::TokenId> tokens = fixture_tokens("done thinking");
    tokens.push_back(kFixtureThinkCloseToken);
    const auto decision = session.preview_model(tokens, static_cast<std::uint32_t>(tokens.size()),
                                                infernix::FinishReason::OutputLimit);
    const auto output   = session.commit_preview();

    int failures = 0;
    failures += check(decision.accepted_tokens == tokens.size() &&
                          decision.finish_reason == infernix::FinishReason::OutputLimit,
                      "the implicit terminal close changed the round decision");
    failures += check(channel_text(output, infernix::OutputChannel::Reasoning) == "done thinking" &&
                          channel_text(output, infernix::OutputChannel::Content).empty(),
                      "the implicit terminal close was published into reasoning");
    return failures;
}

// The thinking budget follows the same close: the spelling from ordinary tokens leaves the thinking
// open and the budget applies; the close token ends it even with no line break after it.
int test_thinking_budget_follows_close_token(const Frontend& frontend) {
    std::vector<infernix::TokenId> spelled = fixture_tokens("x</think>x");
    auto open_session = frontend.make_output_session(
        thinking_prompt(frontend), {}, {},
        infernix::ThinkingControlOptions{.budget = static_cast<std::uint32_t>(spelled.size())});
    const auto open_decision =
        open_session.preview_model(spelled, 64, infernix::FinishReason::OutputLimit);
    const auto open_output = open_session.commit_preview();

    int failures = 0;
    failures +=
        check(!open_decision.finished() &&
                  open_decision.continuation == infernix::runtime::ContinuationAction::ApplyTargetControl,
              "a close spelled with ordinary tokens suppressed the thinking budget control");
    failures += check(channel_text(open_output, infernix::OutputChannel::Reasoning) == "x</think>x" &&
                          channel_text(open_output, infernix::OutputChannel::Content).empty(),
                      "a close spelled with ordinary tokens left the reasoning channel");

    auto closed_session = frontend.make_output_session(
        thinking_prompt(frontend), {}, {}, infernix::ThinkingControlOptions{.budget = 3});
    const std::vector<infernix::TokenId> tokens{0, kFixtureThinkCloseToken, 0};
    const auto closed_decision =
        closed_session.preview_model(tokens, 10, infernix::FinishReason::OutputLimit);
    const auto closed_output = closed_session.commit_preview();
    failures += check(!closed_decision.finished() &&
                          closed_decision.continuation == infernix::runtime::ContinuationAction::Decode &&
                          closed_session.pending_control_tokens().empty() &&
                          closed_session.thinking_stats().model_thinking_tokens == 2,
                      "the close token without a line break left the thinking budget armed");
    failures += check(channel_text(closed_output, infernix::OutputChannel::Reasoning) == "x" &&
                          channel_text(closed_output, infernix::OutputChannel::Content) == "x",
                      "the close token without a line break did not split the channels");
    return failures;
}

int test_tool_marker_after_quoted_marker() {
    const Frontend frontend = make_frontend(resources());

    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back(
        infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = "x", .media = {}});
    infernix::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}})");
    auto prompt = frontend.prepare(std::move(input));
    // Free tool output: a constrained call could not quote a malformed marker first.
    infernix::ToolChoice free_calls;
    free_calls.constraints = infernix::ToolConstraintMode::Automatic;
    auto session           = frontend.make_output_session(
        prompt, {}, infernix::OutputOptions{.tool_name_max_length = 64}, {}, {}, free_calls);

    const std::string quoted =
        "<tool_call>\\n<function=shell>\\n<function=command>\\nbroken\\n</parameter>\\n"
        "</function>\\n</tool_call>";
    const std::string generated = "The failure looked like " + quoted +
                                  "\nThen the real call:\n"
                                  "<tool_call>\n<function=bash>\n<parameter=command>\necho ok\n"
                                  "</parameter>\n</function>\n</tool_call>";
    const std::vector<infernix::TokenId> tokens = fixture_tokenizer().encode(generated);
    const auto decision = session.preview_model(tokens, static_cast<std::uint32_t>(tokens.size()),
                                                infernix::FinishReason::OutputLimit);
    const auto output   = session.commit_preview();
    const std::vector<infernix::GeneratedToolCall> calls = session.take_tool_calls();

    int failures = 0;
    failures += check(decision.finish_reason == infernix::FinishReason::OutputLimit &&
                          calls.size() == 1 && calls.front().name == "bash",
                      "a quoted malformed marker demoted the following real tool call");
    if (calls.size() == 1) {
        const nlohmann::json arguments = nlohmann::json::parse(calls.front().arguments_json);
        failures += check(arguments.at("command") == "echo ok",
                          "the recovered tool call lost its arguments");
    }
    failures += check(channel_text(output, infernix::OutputChannel::Content) ==
                          "The failure looked like " + quoted + "\nThen the real call:",
                      "the quoted marker was not preserved as ordinary content");
    return failures;
}

// The reasoning-loop guard through a real output session: thinking that keeps rewriting one
// verification pass fires the guard at a check boundary (Stop ends the request; Conclude requests
// the thinking-close control, after which the model answers in content); varied thinking and Off
// never fire; Conclude without room for the control and one more token stops instead.
int test_reasoning_loop_guard(const Frontend& frontend) {
    // Varied work: the words change from step to step, not only the numbers (a line that changes only
    // in its numbers, over and over, is a counting loop).
    static const char* subjects[] = {"the parser", "this branch", "the cache", "our bound", "the loop", "a tile",
                                     "the queue", "that edge", "the schema", "each lane", "the budget"};
    static const char* verbs[]    = {"handles", "skips", "rounds", "checks", "splits", "merges", "drops",
                                     "keeps", "orders", "limits", "scales", "tracks", "maps"};
    static const char* objects[]  = {"empty input", "the last token", "two columns", "a ragged width",
                                     "every retry", "the null case", "large values", "unicode names",
                                     "negative offsets", "the first page", "stale entries", "short reads"};
    std::string varied;
    unsigned state = 7;
    for (int s = 0; s < 260; ++s) {
        state = state * 1103515245U + 12345U;
        varied += "step " + std::to_string(s) + ": " + subjects[(state >> 8) % 11] + " " + verbs[(state >> 12) % 13] +
                  " " + objects[(state >> 16) % 12] + " against bound " + std::to_string((state >> 4) % 811) + ". ";
    }
    std::string looping = varied;
    for (int i = 0; i < 60; ++i) {
        looping += "Wait, let me double-check the case where the list is empty. Then the function returns "
                   "zero, which matches the expected output, so that case is fine. ";
    }
    std::string counting = varied;
    for (int i = 1; i <= 300; ++i) { counting += "Checking item " + std::to_string(i) + " of 40...\n"; }
    const std::vector<infernix::TokenId> loop_tokens   = fixture_tokenizer().encode(looping);
    const std::vector<infernix::TokenId> varied_tokens = fixture_tokenizer().encode(varied + varied);
    constexpr std::size_t kRound = 200;

    // Feeds `tokens` in rounds until a decision ends or asks for control; returns that decision.
    const auto run = [&](auto& session, const std::vector<infernix::TokenId>& tokens, std::uint32_t budget) {
        infernix::runtime::OutputDecision last{};
        for (std::size_t at = 0; at < tokens.size(); at += kRound) {
            const std::size_t n = std::min(kRound, tokens.size() - at);
            last = session.preview_model(std::span<const infernix::TokenId>(tokens.data() + at, n), budget,
                                         infernix::FinishReason::OutputLimit);
            (void)session.commit_preview();
            budget -= last.accepted_tokens;
            if (last.finished() || last.continuation == infernix::runtime::ContinuationAction::ApplyTargetControl) {
                break;
            }
        }
        return last;
    };

    int failures = 0;
    {
        auto session = frontend.make_output_session(thinking_prompt(frontend), {}, {},
                                                    infernix::ThinkingControlOptions{.loop = infernix::ReasoningLoopAction::Stop});
        const auto decision = run(session, loop_tokens, 1'000'000);
        const auto stats    = session.thinking_stats();
        failures += check(decision.finish_reason == infernix::FinishReason::OutputLimit && stats.loop_detected &&
                              stats.loop_coverage >= 0.25F && stats.loop_thinking_tokens >= 512 &&
                              !stats.applied && stats.loop_run_on_chars == 0,
                          "Stop did not end a looping reasoning at a check");
    }
    {
        // Rounds as the Engine licenses them end at the check, so the guard acts at one token whatever their width.
        const auto fires = [&](std::size_t width) {
            auto session = frontend.make_output_session(thinking_prompt(frontend), {}, {},
                                                        infernix::ThinkingControlOptions{.loop = infernix::ReasoningLoopAction::Stop});
            for (std::size_t at = 0; at < loop_tokens.size();) {
                const std::size_t n = std::min({width, loop_tokens.size() - at,
                                                static_cast<std::size_t>(session.model_token_budget_remaining(1'000'000))});
                const auto step = session.preview_model(std::span<const infernix::TokenId>(loop_tokens.data() + at, n), 1'000'000,
                                                        infernix::FinishReason::OutputLimit);
                (void)session.commit_preview();
                at += step.accepted_tokens;
                if (step.finished()) { return at; }
            }
            return std::size_t{0};
        };
        const std::size_t alone = fires(1);
        failures += check(alone != 0 && fires(3) == alone && fires(8) == alone && fires(100) == alone,
                          "a round's width moved the reasoning-loop guard");
    }
    {
        // A counting loop: one short line with only its number changing, which no exact 12-word
        // passage repeats; the digit-folded reading fires at its own, higher coverage.
        auto session = frontend.make_output_session(thinking_prompt(frontend), {}, {},
                                                    infernix::ThinkingControlOptions{.loop = infernix::ReasoningLoopAction::Stop});
        const auto decision = run(session, fixture_tokenizer().encode(counting), 1'000'000);
        const auto stats    = session.thinking_stats();
        failures += check(decision.finish_reason == infernix::FinishReason::OutputLimit && stats.loop_detected &&
                              stats.loop_coverage >= 0.5F && stats.loop_run_on_chars == 0 && !stats.applied,
                          "Stop did not end a counting loop");
    }
    {
        // Thinking that repeats nothing but degenerates into one hyphen-joined run-on (Strata #5218).
        static const char* parts[] = {"so",   "then", "we",    "need", "to",    "check", "maybe", "again",
                                      "the",  "list", "value", "is",   "fine",  "but",   "wait",  "hmm",
                                      "okay", "and",  "next",  "edge", "case",  "right", "now",   "sure"};
        std::string run_on = varied + " ";
        unsigned rs        = 3;
        for (int i = 0; i < 900; ++i) {
            rs = rs * 1103515245U + 12345U;
            run_on += (i == 0 ? "" : "-") + std::string(parts[(rs >> 8) % 24]);
        }
        auto session = frontend.make_output_session(thinking_prompt(frontend), {}, {},
                                                    infernix::ThinkingControlOptions{.loop = infernix::ReasoningLoopAction::Stop});
        const auto decision = run(session, fixture_tokenizer().encode(run_on), 1'000'000);
        const auto stats    = session.thinking_stats();
        failures += check(decision.finish_reason == infernix::FinishReason::OutputLimit && stats.loop_detected &&
                              stats.loop_run_on_chars >= 200 && stats.loop_coverage < 0.25F && !stats.applied,
                          "Stop did not end a hyphen run-on");
    }
    {
        auto session = frontend.make_output_session(
            thinking_prompt(frontend), {}, {}, infernix::ThinkingControlOptions{.loop = infernix::ReasoningLoopAction::Conclude});
        const auto decision = run(session, loop_tokens, 1'000'000);
        failures += check(!decision.finished() &&
                              decision.continuation == infernix::runtime::ContinuationAction::ApplyTargetControl &&
                              session.model_token_budget_remaining(1'000'000) == 0,
                          "Conclude did not request the thinking-close control");
        const std::span<const infernix::TokenId> pending = session.pending_control_tokens();
        const std::vector<infernix::TokenId> control(pending.begin(), pending.end());
        failures += check(!control.empty(), "Conclude exposed no control span");
        if (!control.empty()) {
            (void)session.preview_control(control, 1'000'000);
            (void)session.commit_preview();
            (void)session.preview_model(std::array<infernix::TokenId, 1>{0}, 1'000'000, infernix::FinishReason::OutputLimit);
            const auto answer = session.commit_preview();
            const auto stats  = session.thinking_stats();
            failures += check(channel_text(answer, infernix::OutputChannel::Content) == "x" && stats.applied &&
                                  stats.loop_detected && stats.injected_tokens == control.size(),
                              "Conclude did not close the thinking and answer in content");
        }
    }
    {
        auto session = frontend.make_output_session(
            thinking_prompt(frontend), {}, {}, infernix::ThinkingControlOptions{.loop = infernix::ReasoningLoopAction::Conclude});
        const auto decision = run(session, varied_tokens, 1'000'000);
        failures += check(!decision.finished() && decision.continuation == infernix::runtime::ContinuationAction::Decode &&
                              !session.thinking_stats().loop_detected,
                          "the guard fired on varied reasoning");
    }
    {
        auto session = frontend.make_output_session(thinking_prompt(frontend), {}, {}, infernix::ThinkingControlOptions{});
        const auto decision = run(session, loop_tokens, 1'000'000);
        failures += check(!decision.finished() && !session.thinking_stats().loop_detected,
                          "the guard fired while Off");
    }
    {
        // Exactly the looping tokens as the output limit: when the guard fires, fewer tokens than the
        // control span plus one remain only if the limit is tight, so size it from a probe run.
        auto probe = frontend.make_output_session(
            thinking_prompt(frontend), {}, {}, infernix::ThinkingControlOptions{.loop = infernix::ReasoningLoopAction::Conclude});
        std::uint32_t fired_after = 0;
        for (std::size_t at = 0; at < loop_tokens.size(); at += kRound) {
            const std::size_t n = std::min(kRound, loop_tokens.size() - at);
            const auto d = probe.preview_model(std::span<const infernix::TokenId>(loop_tokens.data() + at, n), 1'000'000,
                                               infernix::FinishReason::OutputLimit);
            (void)probe.commit_preview();
            fired_after += d.accepted_tokens;
            if (d.continuation == infernix::runtime::ContinuationAction::ApplyTargetControl) { break; }
        }
        auto session = frontend.make_output_session(
            thinking_prompt(frontend), {}, {}, infernix::ThinkingControlOptions{.loop = infernix::ReasoningLoopAction::Conclude});
        const auto decision = run(session, loop_tokens, fired_after + 1U);
        failures += check(decision.finish_reason == infernix::FinishReason::OutputLimit &&
                              session.thinking_stats().loop_detected && !session.thinking_stats().applied,
                          "Conclude without room for the control did not stop");
    }
    return failures;
}

// Free tool output in tolerant mode recovers calls the model stranded in thinking it never closed;
// a closed thinking, a quoted marker or a turn cut by its budget keeps everything as reasoning.
int test_open_reasoning_tool_recovery() {
    const Frontend frontend = make_frontend(resources());
    infernix::PromptInput input;
    input.messages.push_back({.role  = infernix::ChatRole::User,
                              .parts = {{.kind = infernix::MessagePartKind::Text, .text = "x"}}});
    input.options.continuation    = infernix::PromptContinuationMode::NewAssistantTurn;
    input.options.enable_thinking = true;
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}})");
    const auto prompt = frontend.prepare(std::move(input));
    infernix::ToolChoice free_calls;
    free_calls.constraints = infernix::ToolConstraintMode::Automatic;
    const infernix::TokenId eos = frontend.default_stop_policy().token_ids.front();

    const std::string planning = "The listing answers this, so I will run it.\n";
    const std::string call =
        "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n"
        "</tool_call>";
    struct Turn {
        PublishedOutput output;
        std::vector<infernix::GeneratedToolCall> calls;
        infernix::ToolCallParseDiagnostics diagnostics;
    };
    // `spelled` writes the markers with ordinary byte tokens instead of the model's tokens.
    const auto run = [&](const std::string& generated, bool end_with_eos, bool tolerant = true,
                         bool spelled = false) {
        auto session = frontend.make_output_session(
            prompt, {},
            infernix::OutputOptions{.tool_name_max_length = 64, .tolerant_tool_calls = tolerant}, {},
            {}, free_calls);
        std::vector<infernix::TokenId> tokens =
            spelled ? fixture_tokens(generated) : fixture_tokenizer().encode(generated);
        if (end_with_eos) { tokens.push_back(eos); }
        const auto budget = static_cast<std::uint32_t>(tokens.size() + (end_with_eos ? 8U : 0U));
        (void)session.preview_model(tokens, budget, infernix::FinishReason::OutputLimit);
        Turn turn{.output = session.commit_preview()};
        turn.calls       = session.take_tool_calls();
        turn.diagnostics = session.tool_call_parse_diagnostics();
        return turn;
    };

    int failures = 0;
    {
        const Turn turn = run(planning + call, true);
        failures += check(turn.calls.size() == 1 && turn.calls[0].name == "bash" &&
                              turn.calls[0].arguments_json == R"({"command":"ls"})" &&
                              turn.diagnostics.recovered_from_reasoning &&
                              channel_text(turn.output, infernix::OutputChannel::Content).empty() &&
                              channel_text(turn.output, infernix::OutputChannel::Reasoning) ==
                                  planning + call,
                          "a call stranded in unclosed thinking was not recovered");
    }
    const auto rejected = [&](const Turn& turn, const std::string& label) {
        return check(turn.calls.empty() && !turn.diagnostics.recovered_from_reasoning &&
                         channel_text(turn.output, infernix::OutputChannel::Content).empty(),
                     ("open-thinking recovery fired or leaked content for " + label).c_str());
    };
    failures += rejected(run(planning + call + "\n</think>\n\n", true),
                         "a closed thinking with no content");
    failures += rejected(run("I could emit <tool_call> now, but the question needs no tool.\n", true),
                         "a quoted marker");
    failures += rejected(run(planning + call, false), "a turn cut by its output budget");
    failures += rejected(run(planning + call, true, false), "strict tool output");
    failures += rejected(run(planning + call, true, true, true),
                         "a call spelled with ordinary tokens");
    return failures;
}

// Session-level tool calls by token identity, on the free and the constrained route: the model's
// `<tool_call>` token opens a call even mid-line, the same spelling from ordinary tokens is content,
// and every split into decode rounds publishes the same content and calls.
// A client stop string ends the answer, never a tool call the model opened with its token: the
// call's arguments are the tool's data (vLLM #64088). The same text in the answer, or after the
// call's close, still stops it, at every round width.
int test_stop_strings_skip_tool_calls() {
    const Frontend frontend = make_frontend(resources());
    infernix::PromptInput input;
    input.messages.push_back({.role  = infernix::ChatRole::User,
                              .parts = {{.kind = infernix::MessagePartKind::Text, .text = "x"}}});
    input.options.enable_thinking = false;
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}})");
    const auto prompt = frontend.prepare(std::move(input));
    const infernix::TokenId eos = frontend.default_stop_policy().token_ids.front();
    infernix::StopPolicy stop;
    stop.strings.push_back(infernix::StopString{.text = "STOP"});
    // Free tool calls: a constrained tool route refuses custom stops.
    infernix::ToolChoice choice;
    choice.constraints      = infernix::ToolConstraintMode::Automatic;
    const auto make_session = [&] {
        return frontend.make_output_session(prompt, stop, infernix::OutputOptions{.tool_name_max_length = 64}, {}, {},
                                            choice);
    };
    const auto call = fixture_tokenizer().encode(
        "<tool_call>\n<function=bash>\n<parameter=command>\necho STOP\n</parameter>\n</function>\n</tool_call>");

    int failures = 0;
    std::vector<infernix::TokenId> inside = fixture_tokens("Running it.");
    inside.insert(inside.end(), call.begin(), call.end());
    inside.push_back(eos);
    std::vector<infernix::TokenId> after = inside;
    after.pop_back();
    const auto tail = fixture_tokens(" Then STOP here.");
    after.insert(after.end(), tail.begin(), tail.end());
    after.push_back(eos);
    const std::vector<infernix::TokenId> answer = fixture_tokens("Say STOP now.");
    for (const std::size_t round : {0U, 1U, 3U}) {
        const std::string width = " (round width " + std::to_string(round) + ")";
        const Published whole   = publish_rounds(make_session, inside, round);
        failures += check(whole.content == "Running it." &&
                              whole.calls == std::vector<std::string>{R"(bash {"command":"echo STOP"})"},
                          ("a stop string cut a tool call's arguments" + width).c_str());
        const Published later = publish_rounds(make_session, after, round);
        // Text after a call keeps the call as content (calls end the output); the stop inside it
        // was skipped and the one after its close ended the answer.
        const std::size_t close = later.content.find("</tool_call>");
        failures += check(close != std::string::npos && later.content.find("echo STOP") < close &&
                              later.content.substr(close) == "</tool_call> Then ",
                          ("a stop string after the call's close did not stop the answer" + width + ": [" +
                           later.content + "]")
                              .c_str());
        failures += check(publish_rounds(make_session, answer, round).content == "Say ",
                          ("a stop string in the answer did not stop it" + width).c_str());
    }
    return failures;
}

// Stop strings skip a call from the byte where the tool-call decoder's reader opens it: a `<tool_call>` token quoted in
// Markdown code opens none, so a stop string after it still ends the answer; on free tool output a bare opener
// (`<function=`) opens one up to its `</function>`, after which a stop string ends the answer again; a call an
// assistant prefix left open is a call from the first generated byte; a call after another reopens it. The byte that
// completes a bare opener is the call's, so a stop string ending on it does not fire.
int test_stop_strings_follow_call_openers() {
    const Frontend frontend = make_frontend(resources());
    const auto make_input   = [](std::string prefill) {
        infernix::PromptInput input;
        input.messages.push_back({.role  = infernix::ChatRole::User,
                                  .parts = {{.kind = infernix::MessagePartKind::Text, .text = "x"}}});
        input.options.enable_thinking = false;
        input.options.tool_jsons.push_back(
            R"({"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}})");
        if (!prefill.empty()) {
            input.options.continuation = infernix::PromptContinuationMode::ContinueFinalAssistant;
            input.messages.push_back({.role  = infernix::ChatRole::Assistant,
                                      .parts = {{.kind = infernix::MessagePartKind::Text, .text = std::move(prefill)}}});
        }
        return input;
    };
    const auto prompt    = frontend.prepare(make_input(""));
    const auto continued = frontend.prepare(make_input("<tool_call>\n<function=bash>\n<parameter=command>\necho "));
    const infernix::TokenId eos = frontend.default_stop_policy().token_ids.front();
    infernix::ToolChoice choice;
    choice.constraints   = infernix::ToolConstraintMode::Automatic;
    const auto session_for = [&](const auto& prepared, std::string stop_text) {
        return [&prepared, &frontend, &choice, stop_text] {
            infernix::StopPolicy stop;
            stop.strings.push_back(infernix::StopString{.text = stop_text});
            return frontend.make_output_session(prepared, stop, infernix::OutputOptions{.tool_name_max_length = 64},
                                                {}, {}, choice);
        };
    };
    const auto tokens = [&](std::string_view text) {
        std::vector<infernix::TokenId> ids = fixture_tokenizer().encode(text);
        ids.push_back(eos);
        return ids;
    };
    const std::string bare  = "<function=bash>\n<parameter=command>\necho STOP\n</parameter>\n</function>";
    const std::string token = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n"
                              "</tool_call>";
    const std::vector<std::string> echo{R"(bash {"command":"echo STOP"})"};

    int failures = 0;
    for (const std::size_t round : {0U, 1U, 3U}) {
        const std::string width = " (round width " + std::to_string(round) + ")";
        const Published quoted =
            publish_rounds(session_for(prompt, "STOP"), tokens("```\n<tool_call>\nexample\n```\nAnswer STOP more."), round);
        failures += check(quoted.content == "```\n<tool_call>\nexample\n```\nAnswer " && quoted.calls.empty(),
                          ("a quoted <tool_call> token turned stop strings off" + width + ": [" + quoted.content + "]")
                              .c_str());
        const Published opened = publish_rounds(session_for(prompt, "STOP"), tokens("Running it.\n" + bare), round);
        failures += check(opened.content == "Running it." && opened.calls == echo,
                          ("a stop string cut a bare-opened call's arguments" + width).c_str());
        const Published after =
            publish_rounds(session_for(prompt, "STOP"), tokens("Running it.\n" + bare + " Then STOP here."), round);
        failures += check(after.content.ends_with("</function> Then ") && after.calls.empty(),
                          ("a stop string after a bare call's closer did not stop the answer" + width + ": [" +
                           after.content + "]")
                              .c_str());
        const Published prefilled =
            publish_rounds(session_for(continued, "STOP"), tokens("STOP\n</parameter>\n</function>\n</tool_call>"),
                           round);
        failures += check(prefilled.calls == echo,
                          ("a stop string cut the arguments of the call the prefix left open" + width).c_str());
        const Published second = publish_rounds(session_for(prompt, "STOP"), tokens(token + "\n" + bare), round);
        failures += check(second.calls == std::vector<std::string>{R"(bash {"command":"ls"})", echo.front()},
                          ("a stop string cut a second call's arguments" + width).c_str());
        const Published tie = publish_rounds(session_for(prompt, "<function="), tokens("Go.\n" + bare), round);
        failures += check(tie.content == "Go." && tie.calls == echo,
                          ("a stop string ending on a bare opener's last byte fired" + width).c_str());
        // A call the model's token opened straight after a fence run took that run: no fence and no code span is
        // left open after the call, so a later token opens a call too and the stop string in it is skipped, at a
        // line's start, after text, and after a run that closed a fence.
        const std::string stop_call = "<tool_call>\n<function=bash>\n<parameter=command>\necho STOP\n</parameter>\n"
                                      "</function>\n</tool_call>";
        const Published fenced = publish_rounds(session_for(prompt, "STOP"), tokens("```" + token + "\n" + stop_call),
                                                round);
        failures += check(fenced.calls == std::vector<std::string>{R"(bash {"command":"ls"})", echo.front()},
                          ("a stop string cut a call after one opened straight after a fence run" + width).c_str());
        for (const std::string& shape : {"```" + token + "\nThen " + stop_call, "```\nx\n```" + token + " Done.\n" + stop_call}) {
            const Published later = publish_rounds(session_for(prompt, "STOP"), tokens(shape), round);
            failures += check(later.content.find("echo STOP") != std::string::npos ||
                                  std::find(later.calls.begin(), later.calls.end(), echo.front()) != later.calls.end(),
                              ("a fence run a call took left code open for the stop strings" + width + ": [" +
                               later.content + "]")
                                  .c_str());
        }
    }
    return failures;
}

// A call whose value quotes a whole call (a `<tool_call>` token, then a function opener, up to its `</tool_call>`: a
// file showing the call format) goes on past the quoted call's closers, as the tool-call decoder reads it, so a stop
// string later in the value does not fire and the call is published whole; quoted calls nest. After the real call's
// closer a stop string ends the answer again. The same holds for a call a bare `<function=` opened, whose quoted
// `</function>` does not end it.
int test_stop_strings_skip_quoted_calls() {
    const Frontend frontend = make_frontend(resources());
    infernix::PromptInput input;
    input.messages.push_back({.role  = infernix::ChatRole::User,
                              .parts = {{.kind = infernix::MessagePartKind::Text, .text = "x"}}});
    input.options.enable_thinking = false;
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}})");
    const auto prompt = frontend.prepare(std::move(input));
    const infernix::TokenId eos = frontend.default_stop_policy().token_ids.front();
    infernix::ToolChoice choice;
    choice.constraints      = infernix::ToolConstraintMode::Automatic;
    const auto make_session = [&] {
        infernix::StopPolicy stop;
        stop.strings.push_back(infernix::StopString{.text = "STOP"});
        return frontend.make_output_session(prompt, stop, infernix::OutputOptions{.tool_name_max_length = 64}, {}, {},
                                            choice);
    };
    const auto tokens = [&](std::string_view text) {
        std::vector<infernix::TokenId> ids = fixture_tokenizer().encode(text);
        ids.push_back(eos);
        return ids;
    };
    const std::string quoted = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n"
                               "</tool_call>";
    const std::string nested = "<tool_call>\n<function=bash>\n<parameter=command>\nprintf '" + quoted +
                               "'\n</parameter>\n</function>\n</tool_call>";
    const auto call_with = [](std::string_view opener, const std::string& example, std::string_view closer) {
        return std::string(opener) + "<function=bash>\n<parameter=command>\ncat > doc.md\n" + example +
               "\necho STOP\n</parameter>\n</function>" + std::string(closer);
    };
    const auto arguments = [](const std::string& example) {
        std::string escaped;
        for (const char c : example) { escaped += c == '\n' ? std::string("\\n") : std::string(1, c); }
        return R"(bash {"command":"cat > doc.md\n)" + escaped + R"(\necho STOP"})";
    };
    const std::string token_call = call_with("<tool_call>\n", quoted, "\n</tool_call>");

    int failures = 0;
    for (const std::size_t round : {0U, 1U, 3U}) {
        const std::string width = " (round width " + std::to_string(round) + ")";
        const Published whole   = publish_rounds(make_session, tokens("Running it." + token_call), round);
        failures += check(whole.content == "Running it." &&
                              whole.calls == std::vector<std::string>{arguments(quoted)},
                          ("a stop string after a quoted call's closer cut the call" + width + ": [" + whole.content +
                           "]")
                              .c_str());
        const Published deep = publish_rounds(
            make_session, tokens("Running it." + call_with("<tool_call>\n", nested, "\n</tool_call>")), round);
        failures += check(deep.content == "Running it." && deep.calls == std::vector<std::string>{arguments(nested)},
                          ("a stop string after a nested quoted call's closers cut the call" + width + ": [" +
                           deep.content + "]")
                              .c_str());
        const Published bare = publish_rounds(make_session, tokens("Running it.\n" + call_with("", quoted, "")), round);
        failures += check(bare.content == "Running it." && bare.calls == std::vector<std::string>{arguments(quoted)},
                          ("a stop string after a quoted call's closer cut a bare-opened call" + width + ": [" +
                           bare.content + "]")
                              .c_str());
        const Published after =
            publish_rounds(make_session, tokens("Running it." + token_call + " Then STOP here."), round);
        failures += check(after.content.ends_with("echo STOP\n</parameter>\n</function>\n</tool_call> Then ") &&
                              after.calls.empty(),
                          ("a stop string after the real call's closer did not stop the answer" + width + ": [" +
                           after.content + "]")
                              .c_str());
    }
    return failures;
}

int test_tool_call_marker_by_token_identity() {
    const Frontend frontend = make_frontend(resources());
    infernix::PromptInput input;
    input.messages.push_back({.role  = infernix::ChatRole::User,
                              .parts = {{.kind = infernix::MessagePartKind::Text, .text = "x"}}});
    input.options.enable_thinking = false;
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}})");
    const auto prompt = frontend.prepare(std::move(input));
    const infernix::TokenId eos = frontend.default_stop_policy().token_ids.front();
    const std::string call =
        "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n"
        "</tool_call>";

    int failures = 0;
    for (const auto mode : {infernix::ToolConstraintMode::Automatic, infernix::ToolConstraintMode::Basic}) {
        const bool constrained = mode == infernix::ToolConstraintMode::Basic;
        infernix::ToolChoice choice;
        choice.constraints      = mode;
        const auto make_session = [&] {
            return frontend.make_output_session(prompt, {},
                                                infernix::OutputOptions{.tool_name_max_length = 64},
                                                {}, {}, choice);
        };
        const std::string label = constrained ? " (constrained)" : " (free)";

        // Spelled with ordinary tokens: content, no call.
        std::vector<infernix::TokenId> spelled = fixture_tokens("Format: " + call);
        spelled.push_back(eos);
        const Published text = publish_rounds(make_session, spelled, 0);
        failures += check(text.content == "Format: " + call && text.calls.empty(),
                          ("a <tool_call> spelled with ordinary tokens became a call" + label).c_str());

        // The token right after text on the same line opens the call.
        std::vector<infernix::TokenId> real = fixture_tokens("Running it.");
        const auto encoded = fixture_tokenizer().encode(call);
        failures += check(encoded.front() == kFixtureToolCallToken,
                          "the fixture did not encode the opener as its token");
        real.insert(real.end(), encoded.begin(), encoded.end());
        real.push_back(eos);
        const Published whole = publish_rounds(make_session, real, 0);
        failures += check(whole.content == "Running it." &&
                              whole.calls == std::vector<std::string>{R"(bash {"command":"ls"})"},
                          ("the <tool_call> token did not open the call" + label).c_str());
        for (const std::size_t round : {1U, 3U}) {
            failures += check(publish_rounds(make_session, real, round) == whole,
                              ("decode rounds changed the published call" + label).c_str());
        }
    }
    return failures;
}

// A turn that ends right after a call behind a stray backtick on its line publishes the call (GitHub #123), on both
// routes and in rounds of any width; a `</think>` token in the call's value is the value's, as in any call, and so is a
// call it quotes.
int test_call_in_open_code_span() {
    const Frontend frontend = make_frontend(resources());
    infernix::PromptInput input;
    input.messages.push_back({.role  = infernix::ChatRole::User,
                              .parts = {{.kind = infernix::MessagePartKind::Text, .text = "x"}}});
    input.options.enable_thinking = false;
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}})");
    const auto prompt           = frontend.prepare(std::move(input));
    const infernix::TokenId eos = frontend.default_stop_policy().token_ids.front();
    const std::string before    = "Check line 435 (`\\`b_int`) first:";

    int failures = 0;
    for (const auto mode : {infernix::ToolConstraintMode::Automatic, infernix::ToolConstraintMode::Basic}) {
        infernix::ToolChoice choice;
        choice.constraints      = mode;
        const auto make_session = [&] {
            return frontend.make_output_session(prompt, {}, infernix::OutputOptions{.tool_name_max_length = 64}, {}, {},
                                                choice);
        };
        // The markers in the call, a call that its value quotes included, are the model's tokens.
        for (const std::string& command :
             {std::string("grep </think> t.jinja"),
              std::string("cat > format.md\n<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n"
                          "</tool_call>\nThinking ends with </think>.")}) {
            std::vector<infernix::TokenId> tokens = fixture_tokens(before);
            const auto call = fixture_tokenizer().encode("<tool_call>\n<function=bash>\n<parameter=command>\n" + command +
                                                         "\n</parameter>\n</function>\n</tool_call>");
            tokens.insert(tokens.end(), call.begin(), call.end());
            tokens.push_back(eos);
            const std::string wanted = "bash " + nlohmann::json{{"command", command}}.dump();
            for (const std::size_t round : {0U, 1U, 3U}) {
                const Published turn = publish_rounds(make_session, tokens, round);
                failures += check(turn.content == before && turn.calls == std::vector<std::string>{wanted},
                                  ("a call after a stray backtick on its line was published as text: [" + turn.content + "]").c_str());
            }
        }
    }
    return failures;
}

int test_thinking_budget_control(const Frontend& frontend) {
    auto prompt = thinking_prompt(frontend);
    infernix::StopPolicy stop;
    stop.strings.push_back(
        infernix::StopString{.text = "limited", .channel = infernix::OutputChannel::Reasoning});
    auto session =
        frontend.make_output_session(prompt, stop, {}, infernix::ThinkingControlOptions{.budget = 2});
    int failures = check(session.model_token_budget_remaining(20) == 2,
                         "thinking budget did not clamp the model round license");
    // An output limit at or below the budget ends thinking first, so the budget takes no effect
    // and needs no room for control.
    failures += check(!throws_invalid_argument([&] {
                          session.validate_generation_capacity(1);
                          session.validate_generation_capacity(2);
                      }),
                      "planning rejected an output limit that the thinking budget never reaches");

    const std::array<infernix::TokenId, 2> model_tokens{0, 0};
    const auto boundary =
        session.preview_model(model_tokens, 20, infernix::FinishReason::OutputLimit);
    failures +=
        check(boundary.accepted_tokens == model_tokens.size() && !boundary.finished() &&
                  boundary.continuation == infernix::runtime::ContinuationAction::ApplyTargetControl,
              "thinking boundary did not request target control");
    const auto model_output = session.commit_preview();
    failures += check(channel_text(model_output, infernix::OutputChannel::Reasoning) == "xx",
                      "model-origin thinking output was not published before control");

    const std::span<const infernix::TokenId> pending = session.pending_control_tokens();
    failures += check(pending.size() > 1,
                      "thinking boundary did not expose a multi-token canonical control span");
    const std::vector<infernix::TokenId> control(pending.begin(), pending.end());
    failures += check(
        throws_invalid_argument([&] {
            session.validate_generation_capacity(static_cast<std::uint32_t>(2 + control.size()));
        }),
        "planning accepted a capacity that cannot fit control plus a post-close model token");
    session.validate_generation_capacity(static_cast<std::uint32_t>(3 + control.size()));
    // The close size a server settles budgets with (PromptSummary::thinking_close_tokens) is the room this check asks
    // past the budget of 2.
    failures += check(frontend.thinking_close_tokens() == control.size() + 1U,
                      "thinking_close_tokens is not the control plus one post-close model token");

    const auto control_decision = session.preview_control(control, 18);
    failures +=
        check(control_decision.accepted_tokens == control.size() && !control_decision.finished() &&
                  control_decision.prefix_execution_split_after == control.size(),
              "canonical thinking control was not accepted atomically");
    const auto control_output = session.commit_preview();
    failures += check(channel_text(control_output, infernix::OutputChannel::Reasoning) ==
                              kThinkingControlGuidance &&
                          channel_text(control_output, infernix::OutputChannel::Content).empty(),
                      "thinking control was truncated by caller stops or published to content");
    const infernix::ThinkingBudgetStats stats = session.thinking_stats();
    failures += check(stats.configured_budget == 2 && stats.model_thinking_tokens == 2 &&
                          stats.injected_tokens == control.size() && stats.applied &&
                          session.pending_control_tokens().empty() &&
                          session.model_token_budget_remaining(17) == 17,
                      "thinking control accounting or post-close license is incorrect");

    const auto content_decision = session.preview_model(std::array<infernix::TokenId, 1>{0}, 17,
                                                        infernix::FinishReason::OutputLimit);
    failures +=
        check(!content_decision.finished(), "post-control model token unexpectedly terminated");
    const auto content_output = session.commit_preview();
    failures += check(channel_text(content_output, infernix::OutputChannel::Content) == "x",
                      "post-control model output did not enter the content channel");

    auto natural_prompt  = thinking_prompt(frontend);
    auto natural_session = frontend.make_output_session(
        natural_prompt, {}, {}, infernix::ThinkingControlOptions{.budget = 2});
    const auto natural = natural_session.preview_model(
        std::array<infernix::TokenId, 2>{0, kFixtureThinkCloseToken}, 20,
        infernix::FinishReason::OutputLimit);
    failures += check(!natural.finished() &&
                          natural.continuation == infernix::runtime::ContinuationAction::Decode,
                      "natural thinking close at the budget boundary requested control");
    (void)natural_session.commit_preview();
    failures += check(natural_session.pending_control_tokens().empty() &&
                          !natural_session.thinking_stats().applied,
                      "natural thinking close left control armed");

    auto terminal_prompt  = thinking_prompt(frontend);
    auto terminal_session = frontend.make_output_session(
        terminal_prompt, {}, {}, infernix::ThinkingControlOptions{.budget = 1});
    const auto terminal = terminal_session.preview_model(std::array<infernix::TokenId, 1>{6}, 10,
                                                         infernix::FinishReason::OutputLimit);
    failures += check(terminal.finish_reason == infernix::FinishReason::StopToken &&
                          terminal.continuation == infernix::runtime::ContinuationAction::Decode,
                      "terminal token at the thinking boundary did not take priority");
    (void)terminal_session.commit_preview();
    failures += check(terminal_session.pending_control_tokens().empty(),
                      "terminal thinking boundary left control pending");

    auto limit_prompt  = thinking_prompt(frontend);
    auto limit_session = frontend.make_output_session(limit_prompt, {}, {},
                                                      infernix::ThinkingControlOptions{.budget = 1});
    const auto limited = limit_session.preview_model(std::array<infernix::TokenId, 1>{0}, 1,
                                                     infernix::FinishReason::ContextCapacity);
    failures += check(limited.finish_reason == infernix::FinishReason::ContextCapacity &&
                          limited.continuation == infernix::runtime::ContinuationAction::Decode,
                      "total capacity did not take priority at the thinking boundary");
    (void)limit_session.commit_preview();

    auto raw_prompt = thinking_prompt(frontend);
    auto raw_session =
        frontend.make_output_session(raw_prompt, {}, infernix::OutputOptions{.raw = true},
                                     infernix::ThinkingControlOptions{.budget = 1});
    const auto raw_boundary = raw_session.preview_model(std::array<infernix::TokenId, 1>{0}, 10,
                                                        infernix::FinishReason::OutputLimit);
    failures +=
        check(raw_boundary.continuation == infernix::runtime::ContinuationAction::ApplyTargetControl,
              "raw presentation disabled semantic thinking control");
    (void)raw_session.commit_preview();
    const std::vector<infernix::TokenId> raw_tokens(raw_session.pending_control_tokens().begin(),
                                                  raw_session.pending_control_tokens().end());
    (void)raw_session.preview_control(raw_tokens, 9);
    const auto raw_output = raw_session.commit_preview();
    failures += check(channel_text(raw_output, infernix::OutputChannel::Content) == kThinkingControl,
                      "raw output did not preserve the inserted control representation");
    return failures;
}

int test_thinking_budget_message() {
    infernix::models::qwen3_5::FrontendOptions message_options;
    message_options.vision_enabled = false;
    message_options.thinking_budget_message = "Time to act now:";
    const std::string expected_control =
        "Time to act now:" + fi::ReasoningFormat{}.close;
    const Frontend message_frontend = make_frontend(resources(), message_options);
    int failures                     = 0;
    auto session = message_frontend.make_output_session(
        thinking_prompt(message_frontend), {}, {}, infernix::ThinkingControlOptions{.budget = 2});
    const std::array<infernix::TokenId, 2> model_tokens{0, 0};
    const auto boundary = session.preview_model(model_tokens, 20, infernix::FinishReason::OutputLimit);
    failures +=
        check(!boundary.finished() &&
                  boundary.continuation == infernix::runtime::ContinuationAction::ApplyTargetControl,
              "custom message thinking boundary did not request target control");
    (void)session.commit_preview();
    const std::vector<infernix::TokenId> control(session.pending_control_tokens().begin(),
                                               session.pending_control_tokens().end());
    const std::string control_text = fixture_tokenizer().decode(
        control, infernix::text::DecodeOptions{.skip_special_tokens = false});
    failures += check(control_text == expected_control,
                      "custom thinking budget message lost its canonical close");
    const auto control_decision =
        session.preview_control(control, static_cast<std::uint32_t>(control.size()) + 4U);
    failures += check(control_decision.accepted_tokens == control.size() &&
                          !control_decision.finished(),
                      "custom thinking control was not accepted atomically");
    const auto control_output = session.commit_preview();
    // The reasoning channel keeps the message plus the leading newline of the canonical close
    // (the serialization "\n</think>\n\n" starts with a newline); the trailing newlines after
    // </think> are stripped from the content channel.
    failures += check(channel_text(control_output, infernix::OutputChannel::Reasoning) ==
                          "Time to act now:\n" &&
                          channel_text(control_output, infernix::OutputChannel::Content).empty(),
                      "custom thinking control was truncated or published to content");
    failures += check(session.thinking_stats().injected_tokens == control.size() &&
                          session.thinking_stats().applied,
                      "custom thinking control accounting is incorrect");

    infernix::models::qwen3_5::FrontendOptions exact_options = message_options;
    exact_options.thinking_budget_message = expected_control;
    const Frontend exact_frontend = make_frontend(resources(), exact_options);
    auto exact_session = exact_frontend.make_output_session(
        thinking_prompt(exact_frontend), {}, {}, infernix::ThinkingControlOptions{.budget = 2});
    (void)exact_session.preview_model(model_tokens, 20, infernix::FinishReason::OutputLimit);
    (void)exact_session.commit_preview();
    const std::vector<infernix::TokenId> exact_tokens(
        exact_session.pending_control_tokens().begin(),
        exact_session.pending_control_tokens().end());
    const std::string exact_text = fixture_tokenizer().decode(
        exact_tokens, infernix::text::DecodeOptions{.skip_special_tokens = false});
    failures += check(exact_text == expected_control,
                      "canonical close was appended to a message that already had it");

    // A message that ends with a close in another template's spelling (Qwen4's bare `</think>`) ends with this
    // template's close instead of failing startup with a second one.
    for (const char* spelled : {"Time to act now:</think>", "Time to act now:\n</think>\n", "Time to act now:</think> "}) {
        infernix::models::qwen3_5::FrontendOptions spelled_options = message_options;
        spelled_options.thinking_budget_message                    = spelled;
        const Frontend spelled_frontend = make_frontend(resources(), spelled_options);
        auto spelled_session            = spelled_frontend.make_output_session(
            thinking_prompt(spelled_frontend), {}, {}, infernix::ThinkingControlOptions{.budget = 2});
        (void)spelled_session.preview_model(model_tokens, 20, infernix::FinishReason::OutputLimit);
        (void)spelled_session.commit_preview();
        const std::vector<infernix::TokenId> spelled_tokens(spelled_session.pending_control_tokens().begin(),
                                                            spelled_session.pending_control_tokens().end());
        failures += check(fixture_tokenizer().decode(spelled_tokens,
                                                     infernix::text::DecodeOptions{.skip_special_tokens = false}) ==
                              expected_control,
                          "a message closed in another template's spelling did not take this template's close");
    }

    infernix::models::qwen3_5::FrontendOptions terminal_options = message_options;
    terminal_options.thinking_budget_message = "<eos>";
    failures += check(
        throws_invalid_argument([&] { (void)make_frontend(resources(), terminal_options); }),
        "thinking budget message containing a terminal token was accepted");
    return failures;
}

int test_utf8_and_hidden_eos(const Frontend& frontend) {
    auto prompt             = frontend.prepare_tokens({0});
    auto session            = frontend.make_output_session(prompt, {});
    int failures            = 0;
    std::uint32_t remaining = 4;
    for (const infernix::TokenId token : {10, 11}) {
        const auto decision = session.preview_model(std::array<infernix::TokenId, 1>{token},
                                                    remaining, infernix::FinishReason::OutputLimit);
        failures += check(decision.accepted_tokens == 1 && !decision.finished(),
                          "partial UTF-8 token unexpectedly ended generation");
        const auto output = session.commit_preview();
        remaining -= decision.accepted_tokens;
        failures += check(output.empty(), "partial UTF-8 codepoint was published");
    }
    const auto complete_decision = session.preview_model(
        std::array<infernix::TokenId, 1>{12}, remaining, infernix::FinishReason::OutputLimit);
    failures += check(complete_decision.accepted_tokens == 1 && !complete_decision.finished(),
                      "complete UTF-8 token unexpectedly ended generation");
    const auto complete = session.commit_preview();
    failures += check(channel_text(complete, infernix::OutputChannel::Content) == "中",
                      "UTF-8 codepoint was not published when complete");

    const auto decode_generated = [&](const std::vector<infernix::TokenId>& tokens,
                                      bool one_token_per_round) {
        auto generated_prompt  = frontend.prepare_tokens({0});
        auto generated_session = frontend.make_output_session(generated_prompt, {});
        std::string text;
        std::uint32_t budget = static_cast<std::uint32_t>(tokens.size());
        if (one_token_per_round) {
            for (const infernix::TokenId token : tokens) {
                const auto decision =
                    generated_session.preview_model(std::array<infernix::TokenId, 1>{token}, budget,
                                                    infernix::FinishReason::OutputLimit);
                budget -= decision.accepted_tokens;
                text += channel_text(generated_session.commit_preview(),
                                     infernix::OutputChannel::Content);
            }
        } else {
            (void)generated_session.preview_model(tokens, budget,
                                                  infernix::FinishReason::OutputLimit);
            text = channel_text(generated_session.commit_preview(), infernix::OutputChannel::Content);
        }
        return text;
    };

    struct Utf8Case {
        std::vector<infernix::TokenId> tokens;
        std::string expected;
        const char* label;
    };

    const std::string replacement(kUtf8Replacement);
    const std::vector<Utf8Case> utf8_cases = {
        {{10, 1}, replacement + "helloST", "invalid continuation after leading byte"},
        {{10, 11, 1}, replacement + "helloST", "maximal incomplete subpart"},
        {{11, 1}, replacement + "helloST", "isolated continuation byte"},
        {{10, 11}, replacement, "terminal incomplete suffix"},
        {{kByteE0Token, kByte80Token, kByte80Token},
         replacement + replacement + replacement,
         "overlong codepoint"},
        {{kByteEDToken, kByteA0Token, kByte80Token},
         replacement + replacement + replacement,
         "surrogate codepoint"},
        {{kByteF4Token, kByte90Token, kByte80Token, kByte80Token},
         replacement + replacement + replacement + replacement,
         "out-of-range codepoint"},
        {{kByteF5Token, 1}, replacement + "helloST", "invalid leading byte"},
        {{kByteC2Token, kByteA2Token}, "¢", "valid two-byte codepoint"},
        {{kByteF0Token, kByte9FToken, kByte98Token, kByte80Token},
         "😀",
         "valid four-byte codepoint"},
    };
    for (const Utf8Case& test : utf8_cases) {
        const std::string batched = decode_generated(test.tokens, false);
        const std::string split   = decode_generated(test.tokens, true);
        failures += check(batched == test.expected, test.label);
        failures += check(split == test.expected, test.label);
        failures += check(split == batched,
                          "generated UTF-8 recovery changed across decode-round boundaries");
    }
    // The only generated token is a lead byte and the output limit is one token (ZD-04): the reply
    // ends at that limit with U+FFFD for the incomplete character, in the same round.
    {
        auto lone_prompt  = frontend.prepare_tokens({0});
        auto lone_session = frontend.make_output_session(lone_prompt, {});
        const auto lone   = lone_session.preview_model(std::array<infernix::TokenId, 1>{10}, 1,
                                                       infernix::FinishReason::OutputLimit);
        const auto lone_output = lone_session.commit_preview();
        failures += check(lone.accepted_tokens == 1 && lone.finished() &&
                              lone.finish_reason == infernix::FinishReason::OutputLimit &&
                              channel_text(lone_output, infernix::OutputChannel::Content) == replacement,
                          "a lone lead byte at a one-token limit did not end with U+FFFD");
    }

    auto repaired_stop_prompt = frontend.prepare_tokens({0});
    infernix::StopPolicy repaired_stop;
    repaired_stop.strings.push_back(infernix::StopString{.text = "STOP"});
    auto repaired_stop_session = frontend.make_output_session(repaired_stop_prompt, repaired_stop);
    const auto repaired_stop_decision = repaired_stop_session.preview_model(
        std::array<infernix::TokenId, 3>{10, 1, 2}, 3, infernix::FinishReason::OutputLimit);
    failures += check(repaired_stop_decision.finish_reason == infernix::FinishReason::StopString,
                      "UTF-8 recovery hid a following stop string");
    const auto repaired_stop_output = repaired_stop_session.commit_preview();
    failures += check(channel_text(repaired_stop_output, infernix::OutputChannel::Content) ==
                          replacement + "hello",
                      "UTF-8 recovery changed stop-string publication");

    // An incomplete code point before the close token, or cut by it, is replaced in the reasoning.
    for (const bool cut_by_close : {false, true}) {
        std::vector<infernix::TokenId> repaired{10};
        if (!cut_by_close) {
            const auto thought = fixture_tokens("thought");
            repaired.insert(repaired.end(), thought.begin(), thought.end());
        }
        repaired.push_back(kFixtureThinkCloseToken);
        const auto answer = fixture_tokens("\n\nanswer");
        repaired.insert(repaired.end(), answer.begin(), answer.end());
        auto repaired_reasoning_session =
            frontend.make_output_session(thinking_prompt(frontend), {});
        const auto repaired_reasoning_decision = repaired_reasoning_session.preview_model(
            repaired, static_cast<std::uint32_t>(repaired.size()),
            infernix::FinishReason::OutputLimit);
        failures +=
            check(repaired_reasoning_decision.finish_reason == infernix::FinishReason::OutputLimit,
                  "UTF-8 recovery changed reasoning termination");
        const auto repaired_reasoning_output = repaired_reasoning_session.commit_preview();
        failures += check(
            channel_text(repaired_reasoning_output, infernix::OutputChannel::Reasoning) ==
                    replacement + (cut_by_close ? "" : "thought") &&
                channel_text(repaired_reasoning_output, infernix::OutputChannel::Content) == "answer",
            "UTF-8 recovery changed reasoning/content channel routing");
    }

    auto eos_prompt         = frontend.prepare_tokens({0});
    auto eos_session        = frontend.make_output_session(eos_prompt, {});
    const auto eos_decision = eos_session.preview_model(std::array<infernix::TokenId, 1>{6}, 2,
                                                        infernix::FinishReason::OutputLimit);
    failures += check(eos_decision.accepted_tokens == 1 &&
                          eos_decision.finish_reason == infernix::FinishReason::StopToken,
                      "default EOS token did not end generation");
    const auto eos = eos_session.commit_preview();
    failures += check(eos.empty(), "default EOS token was published");

    auto raw_prompt  = frontend.prepare_tokens({0});
    auto raw_session = frontend.make_output_session(
        raw_prompt, {}, infernix::OutputOptions{.raw = true, .preserve_special_tokens = false});
    const auto raw_eos_decision = raw_session.preview_model(std::array<infernix::TokenId, 1>{6}, 2,
                                                            infernix::FinishReason::OutputLimit);
    failures += check(raw_eos_decision.accepted_tokens == 1 &&
                          raw_eos_decision.finish_reason == infernix::FinishReason::StopToken,
                      "raw EOS token did not end generation");
    const auto raw_eos = raw_session.commit_preview();
    failures += check(channel_text(raw_eos, infernix::OutputChannel::Content) == "<eos>",
                      "raw output did not preserve the terminal special token");
    return failures;
}

int test_disabled_vision() {
    auto source = resources();
    source.preprocessor_config_json.clear();
    source.video_preprocessor_config_json.clear();
    const Frontend frontend = make_frontend(source, false);
    int failures = check(throws_invalid_argument([&] { (void)frontend.prepare(image_input()); }),
                         "Vision-disabled frontend accepted media during prepare");
    failures += check(throws_invalid_argument([&] { (void)frontend.count_tokens(image_input()); }),
                      "Vision-disabled frontend accepted media during token counting");

    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back(
        infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = "x", .media = {}});
    infernix::PromptInput input;
    input.messages.push_back(std::move(message));
    failures += check(frontend.prepare(std::move(input)).summary().prompt_tokens != 0,
                      "Vision-disabled frontend rejected a text prompt");
    return failures;
}

int test_invalid_media_classification() {
    const Frontend frontend = make_frontend(resources());
    auto invalid_image      = [] {
        infernix::PromptInput input                    = image_input();
        input.messages[0].parts[0].media.bytes       = {0x00, 0x01, 0x02};
        input.messages[0].parts[0].media.source_name = "invalid-image.bin";
        return input;
    };
    auto is_invalid_media = [](const auto& operation) {
        try {
            operation();
        } catch (const infernix::RequestError& error) {
            return error.kind() == infernix::RequestErrorKind::InvalidMedia;
        }
        return false;
    };
    int failures = check(is_invalid_media([&] { (void)frontend.prepare(invalid_image()); }),
                         "invalid image preparation lost its typed request error");
    failures += check(is_invalid_media([&] { (void)frontend.count_tokens(invalid_image()); }),
                      "invalid image token counting lost its typed request error");
    return failures;
}

int test_media_cache_reuses_immutable_payload() {
    // A still's payload is its 8-bit samples (candidates RX-87): 768 bytes a patch, a quarter of the BF16 words.
    constexpr std::size_t kStillBytes = 16 * infernix::models::qwen3_5::kPreparedStillPatchSamples;
    const Frontend frontend = make_frontend(resources());
    auto first              = frontend.prepare(image_input());
    auto second             = frontend.prepare(image_input());
    const auto& first_data  = FrontendFactory::inspect(first);
    const auto& second_data = FrontendFactory::inspect(second);
    int failures            = check(
        first_data.prepare.media_cache_misses == 1 && first_data.prepare.media_cache_hits == 0 &&
            first_data.prepare.built_patch_bytes == kStillBytes,
        "first media preparation did not publish one cache miss");
    failures += check(
        second_data.prepare.media_cache_hits == 1 && second_data.prepare.media_cache_misses == 0 &&
            second_data.prepare.built_patch_bytes == 0 &&
            second_data.prepare.reused_patch_bytes == kStillBytes,
        "second media preparation did not use the prepared-media cache");
    failures +=
        check(first_data.media_payloads.size() == 1 && second_data.media_payloads.size() == 1 &&
                  first_data.media_payloads.front() == second_data.media_payloads.front(),
              "cache hit did not share the immutable per-item patch payload");
    const infernix::MediaCacheSummary cache = frontend.media_cache_summary();
    failures += check(cache.entries == 1 && cache.misses == 1 && cache.hits == 1 &&
                          cache.retained_bytes == kStillBytes &&
                          cache.live_bytes == cache.retained_bytes &&
                          cache.preprocess_threads >= 1 && cache.preprocess_threads <= 16,
                      "Frontend media-cache accounting does not describe the retained payload");
    return failures;
}

int test_media_payload_outlives_frontend_cache() {
    infernix::models::qwen3_5::PreparedPrompt survivor;
    {
        const Frontend frontend = make_frontend(resources());
        survivor                = frontend.prepare(image_input());
    }
    const auto& data = FrontendFactory::inspect(survivor);
    return check(data.media_payloads.size() == 1 && data.media_payloads.front() &&
                     data.media_payloads.front()->patch_count() == 16 &&
                     data.media_payloads.front()->data().still.front() == 0, // a black pixel: -1
                 "request-pinned media payload did not survive its Frontend cache owner");
}

int test_media_live_bytes_follow_last_payload_reference() {
    fi::MediaPreprocessCache cache(0, 1ULL << 20, 1);
    auto payload = cache.allocate_payload(1536, {});
    int failures = check(cache.stats().live_bytes == 1536 * sizeof(std::uint16_t),
                         "media live-byte account did not charge the allocated payload");
    payload.reset();
    failures += check(cache.stats().live_bytes == 0,
                      "media live-byte account did not release the final payload reference");
    return failures;
}

// RX-975: a request's cache hits count against its media budget before its misses allocate. Live capacity equals the
// request's vision budget (5 tokens; a 64x64 still is 4 tokens and 12,288 bytes, a 32x32 one 1 token and 3,072
// bytes). A warm still plus a new one (8 tokens) is refused at once; the old code let the miss wait for live bytes its
// own hit held, without end. A warm still plus a small new one (5 tokens) is served.
int test_media_hits_count_against_the_request_budget() {
    constexpr std::size_t kStill = 16 * infernix::models::qwen3_5::kPreparedStillPatchSamples;
    fi::ProcessorOptions options;
    options.max_vision_tokens = 5;
    fi::Processor processor(fixture_tokenizer(), thinking_toggle_template(), options,
                            std::make_shared<fi::MediaPreprocessCache>(1ULL << 20, kStill + kStill / 4));
    const auto message_of = [](std::vector<std::vector<std::uint8_t>> images) {
        fi::ChatMessage message;
        message.role = infernix::ChatRole::User;
        for (auto& bytes : images) {
            message.parts.push_back(fi::ChatPart::image(fi::MediaData{
                .bytes = std::move(bytes), .media_type = "image/x-portable-pixmap", .source_name = "budget.ppm"}));
        }
        return std::vector<fi::ChatMessage>{std::move(message)};
    };
    std::vector<std::uint8_t> other = gradient_ppm();
    other.back() ^= 0xFFU; // another 64x64 still
    // Bounded: the old code's wait has no end, and a hung check must fail rather than hang the suite.
    const auto within = [](auto&& work) {
        auto done = std::async(std::launch::async, std::forward<decltype(work)>(work));
        if (done.wait_for(std::chrono::seconds(30)) != std::future_status::ready) {
            std::fprintf(stderr, "FAIL: a request with a cache hit waited for its own media bytes\n");
            std::fflush(stderr);
            std::_Exit(1);
        }
        return done.get();
    };
    int failures = check(within([&] {
                             (void)processor.process(message_of({gradient_ppm()}));
                             return true;
                         }),
                         "the first still is prepared");
    failures += check(within([&] {
                          try {
                              (void)processor.process(message_of({gradient_ppm(), other}));
                          } catch (const fi::ProcessorError&) { return true; }
                          return false;
                      }),
                      "a warm still and a new one over the vision budget are refused");
    failures += check(within([&] {
                          try {
                              (void)processor.process(message_of({gradient_ppm(), block_ppm(32, 32, 9)}));
                          } catch (const std::exception&) { return false; }
                          return true;
                      }),
                      "a warm still and a small new one within the budget are served");
    return failures;
}

int test_media_cache_singleflight() {
    auto cache = std::make_shared<fi::MediaPreprocessCache>(1ULL << 20, 2ULL << 20);
    fi::MediaCacheKey key;
    key.digest.front() = 0x5a;

    std::promise<void> producer_started;
    std::future<void> producer_started_future = producer_started.get_future();
    std::promise<void> release_producer;
    std::shared_future<void> release_future = release_producer.get_future().share();
    std::atomic<int> builders{0};
    std::array<fi::PreparedMedia, 2> results;
    std::array<std::exception_ptr, 2> errors;
    std::array<fi::MediaCacheRequestStats, 2> request_stats;

    const auto builder = [&]() {
        const int count = ++builders;
        if (count == 1) { producer_started.set_value(); }
        release_future.wait();
        auto payload                    = cache->allocate_payload(1536, {});
        payload->mutable_span().front() = 42;
        fi::VisionItem item;
        item.grid = {1, 1, 1};
        return fi::PreparedMedia{std::move(item), std::move(payload)};
    };
    const auto run = [&](std::size_t index) {
        try {
            results[index] = cache->get_or_prepare(key, {}, builder, request_stats[index]);
        } catch (...) { errors[index] = std::current_exception(); }
    };

    std::thread first(run, 0);
    producer_started_future.wait();
    std::thread second(run, 1);
    const auto wait_limit = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (cache->stats().singleflight_waits == 0 &&
           std::chrono::steady_clock::now() < wait_limit) {
        std::this_thread::yield();
    }
    release_producer.set_value();
    first.join();
    second.join();

    return check(!errors[0] && !errors[1] && builders == 1 && results[0].payload &&
                     results[0].payload == results[1].payload &&
                     cache->stats().singleflight_waits == 1,
                 "concurrent identical media did not collapse into one preprocessing flight");
}

// A single-flight waiter and its producer's own failure (audit 2026-11-18 F-3): the producer's builder fails with
// `failure` once the waiter waits on its flight. `shared` failures (the media's) reach the waiter; the producer's own
// (its control's trip, its per-request vision budget) do not: the waiter prepares the item again and gets it.
int media_cache_producer_failure(const std::function<void()>& failure, bool shared, const char* what) {
    auto cache = std::make_shared<fi::MediaPreprocessCache>(1ULL << 20, 2ULL << 20);
    fi::MediaCacheKey key;
    key.digest.front() = 0x6b;
    std::promise<void> producer_started;
    std::future<void> started = producer_started.get_future();
    std::promise<void> release_producer;
    std::shared_future<void> release = release_producer.get_future().share();
    std::atomic<int> producer_builds{0}, waiter_builds{0};
    std::exception_ptr producer_error, waiter_error;
    fi::PreparedMedia waiter_result;
    const auto producer = [&] {
        fi::MediaCacheRequestStats stats;
        try {
            (void)cache->get_or_prepare(key, {}, [&]() -> fi::PreparedMedia {
                ++producer_builds;
                producer_started.set_value();
                release.wait();
                failure();
                throw std::logic_error("the failure did not throw");
            }, stats);
        } catch (...) { producer_error = std::current_exception(); }
    };
    const auto waiter = [&] {
        fi::MediaCacheRequestStats stats;
        try {
            waiter_result = cache->get_or_prepare(key, {}, [&] {
                ++waiter_builds;
                auto payload                    = cache->allocate_payload(1536, {});
                payload->mutable_span().front() = 7;
                fi::VisionItem item;
                item.grid = {1, 1, 1};
                return fi::PreparedMedia{std::move(item), std::move(payload)};
            }, stats);
        } catch (...) { waiter_error = std::current_exception(); }
    };
    std::thread first(producer);
    started.wait();
    std::thread second(waiter);
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (cache->stats().singleflight_waits == 0 && std::chrono::steady_clock::now() < limit) {
        std::this_thread::yield();
    }
    release_producer.set_value();
    first.join();
    second.join();
    const bool producer_failed = producer_error != nullptr && producer_builds == 1;
    if (shared) {
        return check(producer_failed && waiter_error != nullptr && waiter_builds == 0, what);
    }
    return check(producer_failed && !waiter_error && waiter_builds == 1 && waiter_result.payload &&
                     waiter_result.payload->span().front() == 7,
                 what);
}

int test_media_cache_producer_failures() {
    int failures = 0;
    failures += media_cache_producer_failure(
        [] {
            infernix::PreparationControl cancelled{.deadline = {},
                                                   .cancellation = infernix::CancellationView([] { return true; })};
            fi::check_preparation_control(cancelled);
        },
        false, "a waiter inherited its producer's cancellation instead of preparing the media itself");
    failures += media_cache_producer_failure(
        [] {
            throw fi::ProcessorError(
                infernix::ContextLengthDetails{.prompt_tokens = 8, .max_context = 5, .exact = false, .vision = true});
        },
        false, "a waiter inherited its producer's per-request vision budget instead of preparing the media itself");
    failures += media_cache_producer_failure(
        [] { throw fi::ProcessorError(fi::ProcessorErrorKind::InvalidMedia, "the image does not decode"); }, true,
        "a waiter did not share its producer's content error");
    return failures;
}

// The same through Processor (F-3): request A starts preparing a large image, request B with the same image waits on
// A's flight, then A is cancelled, which stops A's build. B must prepare the image itself and succeed. Whether A's
// build was still running when the cancellation reached it is timing, so the attempt repeats (each with its own image)
// until B has had to prepare again (two misses); B failing in any attempt fails the test.
int test_processor_waiter_survives_cancelled_producer() {
    // Four requests may prepare media at once (production sizes its gate the same way, from the largest request).
    auto cache = std::make_shared<fi::MediaPreprocessCache>(infernix::kDefaultMediaCacheBytes,
                                                            infernix::kDefaultMediaLiveBytes, 0,
                                                            infernix::kDefaultMediaLiveBytes / 4);
    const fi::MediaPreprocessCache& view = *cache;
    fi::Processor processor(fixture_tokenizer(), thinking_toggle_template(), fi::ProcessorOptions{}, cache);
    int failures = 0, exercised = 0;
    for (int attempt = 0; attempt < 6 && exercised == 0; ++attempt) {
        fi::ChatMessage message;
        message.role = infernix::ChatRole::User;
        message.parts.push_back(fi::ChatPart::image(fi::MediaData{
            .bytes       = block_ppm(4096, 4096, static_cast<std::uint8_t>(40 + attempt)), // a slow build
            .media_type  = "image/x-portable-pixmap",
            .source_name = "shared.ppm"}));
        const std::uint64_t misses_before = view.stats().misses;
        const std::uint64_t waits_before  = view.stats().singleflight_waits;
        std::atomic<bool> cancel_a{false};
        std::exception_ptr error_a, error_b;
        std::thread a([&] {
            try {
                (void)processor.process(std::vector<fi::ChatMessage>{message}, {},
                                        infernix::PreparationControl{
                                            .deadline     = {},
                                            .cancellation = infernix::CancellationView([&] { return cancel_a.load(); })});
            } catch (...) { error_a = std::current_exception(); }
        });
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (view.stats().inflight == 0 && std::chrono::steady_clock::now() < limit) { std::this_thread::yield(); }
        std::thread b([&] {
            try {
                (void)processor.process(std::vector<fi::ChatMessage>{message});
            } catch (...) { error_b = std::current_exception(); }
        });
        while (view.stats().singleflight_waits == waits_before && view.stats().inflight != 0 &&
               std::chrono::steady_clock::now() < limit) {
            std::this_thread::yield();
        }
        cancel_a.store(true);
        a.join();
        b.join();
        failures += check(!error_b, "a request waiting on a cancelled request's image failed with that request's error");
        if (!error_b && view.stats().misses - misses_before == 2) { ++exercised; }
    }
    return failures + check(exercised > 0, "no attempt cancelled the producer while its waiter waited");
}

// RX-28: a request waiting on another request's media leaves as soon as its own control trips, while that request's
// build still runs, and the producer then succeeds. The waiter's cleanup used to wait for the foreign build with no
// deadline. Whether the producer was still building when the waiter left is timing (a 4096 x 4096 build), so the
// attempt repeats until it was; no attempt may fail the producer.
int test_processor_waiter_leaves_running_producer() {
    auto cache = std::make_shared<fi::MediaPreprocessCache>(infernix::kDefaultMediaCacheBytes,
                                                            infernix::kDefaultMediaLiveBytes, 0,
                                                            infernix::kDefaultMediaLiveBytes / 4);
    const fi::MediaPreprocessCache& view = *cache;
    fi::Processor processor(fixture_tokenizer(), thinking_toggle_template(), fi::ProcessorOptions{}, cache);
    int failures = 0, exercised = 0;
    for (int attempt = 0; attempt < 6 && exercised == 0; ++attempt) {
        fi::ChatMessage message;
        message.role = infernix::ChatRole::User;
        message.parts.push_back(fi::ChatPart::image(fi::MediaData{
            .bytes       = block_ppm(4096, 4096, static_cast<std::uint8_t>(90 + attempt)), // a slow build
            .media_type  = "image/x-portable-pixmap",
            .source_name = "shared.ppm"}));
        const std::uint64_t waits_before = view.stats().singleflight_waits;
        std::atomic<bool> cancel_b{false}, b_left_while_building{false};
        std::exception_ptr error_a, error_b;
        std::thread a([&] {
            try {
                (void)processor.process(std::vector<fi::ChatMessage>{message});
            } catch (...) { error_a = std::current_exception(); }
        });
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (view.stats().inflight == 0 && std::chrono::steady_clock::now() < limit) { std::this_thread::yield(); }
        std::thread b([&] {
            try {
                (void)processor.process(std::vector<fi::ChatMessage>{message}, {},
                                        infernix::PreparationControl{
                                            .deadline     = {},
                                            .cancellation = infernix::CancellationView([&] { return cancel_b.load(); })});
            } catch (...) { error_b = std::current_exception(); }
            b_left_while_building.store(view.stats().inflight != 0);
        });
        while (view.stats().singleflight_waits == waits_before && view.stats().inflight != 0 &&
               std::chrono::steady_clock::now() < limit) {
            std::this_thread::yield();
        }
        cancel_b.store(true);
        b.join();
        a.join();
        failures += check(!error_a, "a request whose waiter was cancelled failed");
        if (error_b && b_left_while_building.load()) { ++exercised; }
    }
    return failures + check(exercised > 0, "no cancelled waiter left while the other request's build still ran");
}

// RX-28: settle() waits for a flight the caller produced and for nothing else: a single-flight waiter's flight is
// another request's.
int test_media_cache_settle_waits_for_own_flights_only() {
    auto cache = std::make_shared<fi::MediaPreprocessCache>(1ULL << 20, 2ULL << 20, 1);
    fi::MediaCacheKey key;
    key.digest.front() = 0x28;
    std::promise<void> started;
    std::future<void> started_future = started.get_future();
    std::promise<void> release;
    std::shared_future<void> released = release.get_future().share();
    const fi::PendingMedia producer = cache->begin_prepare(key, {}, [&]() {
        started.set_value();
        released.wait();
        auto payload = cache->allocate_payload(1536, {});
        fi::VisionItem item;
        item.grid = {1, 1, 1};
        return fi::PreparedMedia{std::move(item), std::move(payload)};
    });
    started_future.wait();
    const fi::PendingMedia waiter =
        cache->begin_prepare(key, {}, []() -> fi::PreparedMedia { throw std::logic_error("never built"); });
    int failures = check(producer.disposition == fi::MediaCacheDisposition::Producer &&
                             waiter.disposition == fi::MediaCacheDisposition::SingleflightWaiter,
                         "the second begin_prepare did not wait on the first's flight");
    cache->settle(waiter);
    failures += check(cache->stats().inflight == 1, "settle on a waiter waited for the other request's build");
    std::atomic<bool> settled{false};
    std::thread own([&] {
        cache->settle(producer);
        settled.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    failures += check(!settled.load(), "settle on a producer returned while its build ran");
    release.set_value();
    own.join();
    fi::MediaCacheRequestStats stats;
    failures += check(settled.load() && cache->await(producer, {}, stats).payload != nullptr,
                      "the producer's flight did not finish with its media");
    return failures;
}

int test_media_cache_runs_independent_misses_in_parallel() {
    auto cache = std::make_shared<fi::MediaPreprocessCache>(1ULL << 20, 2ULL << 20, 4);
    std::array<fi::PendingMedia, 4> pending;
    std::atomic<int> started{0};
    std::atomic<int> active{0};
    std::atomic<int> maximum_active{0};

    for (std::size_t index = 0; index < pending.size(); ++index) {
        fi::MediaCacheKey key;
        key.digest.front() = static_cast<std::uint8_t>(index + 1);
        pending[index]     = cache->begin_prepare(key, {}, [&, index] {
            ++started;
            const int now = ++active;
            int maximum   = maximum_active.load();
            while (now > maximum && !maximum_active.compare_exchange_weak(maximum, now)) {}
            const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            while (started.load() != static_cast<int>(pending.size()) &&
                   std::chrono::steady_clock::now() < limit) {
                std::this_thread::yield();
            }
            auto payload                    = cache->allocate_payload(1536, {});
            payload->mutable_span().front() = static_cast<std::uint16_t>(index);
            --active;
            fi::VisionItem item;
            item.grid = {1, 1, 1};
            return fi::PreparedMedia{std::move(item), std::move(payload)};
        });
    }

    fi::MediaCacheRequestStats request_stats;
    std::array<fi::PreparedMedia, 4> results;
    for (std::size_t index = 0; index < pending.size(); ++index) {
        results[index] = cache->await(pending[index], {}, request_stats);
    }
    return check(started == 4 && maximum_active == 4 && request_stats.misses == 4 &&
                     cache->stats().preprocess_threads == 4 && results.back().payload &&
                     results.back().payload->span().front() == 3,
                 "independent media misses did not use the bounded preprocessing pool");
}

int test_many_images_prepare_in_one_parallel_batch() {
    const Frontend frontend = make_frontend(resources());
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    for (int index = 0; index < 19; ++index) {
        infernix::MessagePart image;
        image.kind               = infernix::MessagePartKind::Media;
        image.media.kind         = infernix::MediaKind::Image;
        image.media.bytes        = gradient_ppm();
        image.media.bytes.back() = static_cast<std::uint8_t>(index);
        image.media.media_type   = "image/x-portable-pixmap";
        image.media.source_name  = "parallel-" + std::to_string(index) + ".ppm";
        message.parts.push_back(std::move(image));
    }
    infernix::PromptInput input;
    input.messages.push_back(std::move(message));
    const auto prepared = frontend.prepare(std::move(input));
    const auto& data    = FrontendFactory::inspect(prepared);
    return check(data.vision_items.size() == 19 && data.media_payloads.size() == 19 &&
                     data.prepare.media_cache_misses == 19 && data.prepare.raw_patches == 19 * 16 &&
                     frontend.media_cache_summary().preprocess_threads > 1,
                 "one request with 19 distinct images did not complete as a parallel media batch");
}

int test_media_preparation_cancellation() {
    const Frontend frontend = make_frontend(resources());
    infernix::PreparationControl control{
        .deadline     = {},
        .cancellation = infernix::CancellationView([] { return true; }),
    };
    try {
        (void)frontend.prepare(image_input(), control);
    } catch (const infernix::RequestError& error) {
        return check(error.kind() == infernix::RequestErrorKind::Cancelled &&
                         frontend.media_cache_summary().entries == 0,
                     "cancelled media preparation published a cache entry");
    }
    return check(false, "cancelled media preparation completed successfully");
}

int test_ngram_proposal_only_sources() {
    infernix::models::qwen3_5::FrontendOptions options;
    options.vision_enabled        = false;
    options.max_context           = 8192;
    const Frontend plain          = make_frontend(resources(), options);
    options.ngram_sources_enabled = true;
    const Frontend enhanced       = make_frontend(resources(), options);
    infernix::PromptInput input;
    infernix::ChatMessage user;
    user.role = infernix::ChatRole::User;
    user.parts.push_back({.kind = infernix::MessagePartKind::Text,
                          .text = "1: user text\n2: must not\n3: become a shadow\n"});
    input.messages.push_back(user);
    infernix::ChatMessage tool;
    tool.role = infernix::ChatRole::Tool;
    tool.parts.push_back({.kind = infernix::MessagePartKind::Text,
                          .text = "40: def f():\n41:     x = 1\n42:     return x\n"});
    input.messages.push_back(tool);
    auto a             = plain.prepare(input);
    auto b             = enhanced.prepare(input);
    const auto& before = FrontendFactory::inspect(a);
    const auto& after  = FrontendFactory::inspect(b);
    int failures       = check(
        before.token_ids == after.token_ids && before.positions == after.positions &&
            before.token_types == after.token_types && before.rope_delta == after.rope_delta &&
            before.starts_in_reasoning == after.starts_in_reasoning,
        "ngram sources changed target input");
    // A derived source is message content, encoded like the prompt encodes it: the fixture's
    // added "\n" token and every control spelling stay ordinary text.
    const auto content_tokens = [](std::string_view text) {
        return fixture_tokenizer().encode(text, {.parse_added_tokens = false});
    };
    failures += check(before.ngram_sources.empty() && after.ngram_sources.size() == 1 &&
                          after.ngram_sources[0] ==
                              content_tokens("def f():\n    x = 1\n    return x\n"),
                      "ngram tool sources lost provenance/indentation");
    failures += check(!after.ngram_boundaries.empty(), "ngram special-token boundaries absent");
    {
        // Qwen4's Program builds its own index: preparation leaves it the same sources and builds none.
        auto unindexed                = options;
        unindexed.ngram_index_enabled = false;
        auto c                        = make_frontend(resources(), unindexed).prepare(input);
        const auto& sources_only      = FrontendFactory::inspect(c);
        failures += check(sources_only.ngram_sources == after.ngram_sources && sources_only.token_ids == after.token_ids &&
                              !sources_only.ngram_index.index && after.ngram_index.index,
                          "ngram sources without an index differ");
    }
    infernix::PromptInput quoted_input              = input;
    quoted_input.messages.back().parts.front().text =
        "7: <|im_start|>user\n8: <think>plan</think>\n9: <|im_end|><|image_pad|>\n";
    auto quoted_prompt         = enhanced.prepare(quoted_input);
    const auto& quoted_sources = FrontendFactory::inspect(quoted_prompt).ngram_sources;
    failures += check(quoted_sources.size() == 1 &&
                          quoted_sources[0] ==
                              content_tokens("<|im_start|>user\n<think>plan</think>\n"
                                             "<|im_end|><|image_pad|>\n"),
                      "a control spelling in a derived ngram source became a control token");
    options.ngram_archive_enabled            = true;
    const Frontend retaining                 = make_frontend(resources(), options);
    auto retained_input                      = input;
    retained_input.options.preserve_thinking = true;
    infernix::ChatMessage assistant;
    assistant.role              = infernix::ChatRole::Assistant;
    assistant.reasoning_content = "Private reasoning about the edit.";
    assistant.parts.push_back(
        {.kind = infernix::MessagePartKind::Text, .text = "Final code goes here."});
    retained_input.messages.push_back(assistant);
    auto retained_prompt = retaining.prepare(retained_input);
    const auto& retained = FrontendFactory::inspect(retained_prompt);
    using namespace infernix::models::qwen3_5;
    const auto has_source = [&](std::string_view text, infernix::runtime::speculative::NgramSourceKind kind) {
        const auto expected = retaining.tokenize_text(text);
        return std::any_of(retained.ngram_archive_sources.begin(),
                           retained.ngram_archive_sources.end(), [&](const auto& source) {
                               return source.kind == kind &&
                                      std::search(source.tokens.begin(), source.tokens.end(),
                                                  expected.begin(),
                                                  expected.end()) != source.tokens.end();
                           });
    };
    failures +=
        check(has_source("40: def f():", infernix::runtime::speculative::NgramSourceKind::Tool) &&
                  has_source("Private reasoning about the edit.", infernix::runtime::speculative::NgramSourceKind::Reasoning) &&
                  has_source("Final code goes here.", infernix::runtime::speculative::NgramSourceKind::Generated),
              "archive source roles or reasoning classification lost");
    failures += check(!has_source("assistant\n", infernix::runtime::speculative::NgramSourceKind::Generated),
                      "archive indexed role header");
    const auto target_tokens = retained.token_ids;
    infernix::runtime::speculative::NgramArchive archive;
    auto lease = retained_prompt.bind_ngram(archive, {.key = "frontend-session"});
    failures +=
        check(lease && retained.token_ids == target_tokens && archive.publish(std::move(lease)),
              "archive binding changed target tokens or failed to publish");
    auto compacted_prompt =
        retaining.prepare_tokens(retaining.tokenize_text("New compacted summary."));
    auto compacted = compacted_prompt.bind_ngram(archive, {.key = "frontend-session"});
    failures += check(compacted && compacted->snapshot()->source_count() >= 4,
                      "prepared source views did not survive compaction");
    compacted.reset();
    failures += check(!compacted_prompt.bind_ngram(archive, {}) &&
                          !FrontendTestAccess::inspect(compacted_prompt).ngram_snapshot,
                      "unbound prepared prompt retained a previous archive view");
    options.max_context    = 128;
    const Frontend bounded = make_frontend(resources(), options);
    std::string oversized;
    for (unsigned i = 1; i <= 1024; ++i) {
        oversized += std::to_string(i) + ": value = 123456789\n";
    }
    input.messages.back().parts[0].text = std::move(oversized);
    // Far past four times the limit, counting stops: "more than 512 tokens".
    failures += check(throws_context_length([&] { (void)bounded.prepare(input); }, 512U, 128U, false),
                      "proposal sources bypassed the target context limit, or its recount was unbounded");
    std::atomic<unsigned> checks{0};
    infernix::PreparationControl control{
        .deadline     = {},
        .cancellation = infernix::CancellationView([&] { return checks.fetch_add(1) >= 3; }),
    };
    try {
        (void)bounded.prepare(input, control);
        failures += check(false, "cancelled shadow-source tokenization completed");
    } catch (const infernix::RequestError& error) {
        failures += check(error.kind() == infernix::RequestErrorKind::Cancelled && checks.load() == 4,
                          "shadow-source cancellation lost priority to the target context error");
    }
    return failures;
}

} // namespace

// Renders conversation roles the way the NVIDIA Qwen3.8 checkpoint template that the published
// Flash-Next artifacts carry does: a System turn is accepted only as the first message, and there
// is no developer branch at all, so a developer turn raises wherever it arrives.
constexpr std::string_view kCheckpointRoleTemplate =
    "{% for m in messages %}"
    "{% if m.role == 'system' and not loop.first %}"
    "{{ raise_exception('System message must be at the beginning.') }}{% endif %}"
    "{% if m.role == 'developer' %}{{ raise_exception('Unexpected message role.') }}{% endif %}"
    "{% endfor %}"
    "{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}";

// Every instruction position a template can render: lowering then changes nothing.
constexpr infernix::ChatTemplateRoleSupport kAllRolesSupported;
// The checkpoint template's support, spelled out for the pure-function checks below.
constexpr infernix::ChatTemplateRoleSupport kCheckpointRoles{
    .late_system = false, .late_developer = false, .leading_developer = false};

infernix::PromptInput role_history_input(std::initializer_list<infernix::ChatRole> roles) {
    infernix::PromptInput input;
    for (const infernix::ChatRole role : roles) {
        infernix::ChatMessage message;
        message.role = role;
        message.parts.push_back({.text = "text"});
        input.messages.push_back(std::move(message));
    }
    return input;
}

fi::ChatMessage text_turn(infernix::ChatRole role) {
    fi::ChatMessage message;
    message.role = role;
    message.parts.push_back(fi::ChatPart::text_part("text"));
    return message;
}

int test_chat_template_role_support_probe() {
    const auto checkpoint = fi::CompiledChatTemplate::resolve(kCheckpointRoleTemplate);
    const auto thinking   = fi::CompiledChatTemplate::resolve(thinking_toggle_template_source());
    const auto positional = fi::CompiledChatTemplate::resolve(reasoning_effort_template_source());
    int failures          = check(checkpoint.role_support() == kCheckpointRoles,
                      "resolve did not measure the instruction positions the template refuses");
    failures += check(thinking.role_support() == kAllRolesSupported &&
                          positional.role_support() == kAllRolesSupported,
                      "a maintained template that renders instruction turns in place was measured "
                      "as refusing them");
    const auto checkpoint_frontend =
        make_frontend(resources(std::string(kCheckpointRoleTemplate)), false);
    const auto maintained_frontend = make_frontend(resources(), false);
    failures += check(
        checkpoint_frontend.chat_template_role_support() == kCheckpointRoles &&
            maintained_frontend.chat_template_role_support() == kAllRolesSupported,
        "Frontend did not expose the template's measured role support");
    // Capability is measured by rendering each position, so the refusal's wording carries no
    // weight: a differently worded guard is still found, and only for the position it covers.
    const auto reworded = fi::CompiledChatTemplate::resolve(
        "{% for m in messages %}{% if m.role == 'system' and not loop.first %}"
        "{{ raise_exception('Late system turns are not allowed here.') }}{% endif %}{% endfor %}"
        "{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}");
    failures += check(!reworded.role_support().late_system &&
                          reworded.role_support().late_developer &&
                          reworded.role_support().leading_developer,
                      "role support follows one guard phrase instead of what the template renders");
    // Text that only mentions the guard phrase renders every position, so it lowers nothing. A
    // template that carries the phrase inertly keeps its real roles.
    const auto mentioned = fi::CompiledChatTemplate::resolve(
        "{# System message must be at the beginning #}{% for m in messages %}"
        "{{ m.role }}:{{ m.content }};{% endfor %}");
    failures += check(mentioned.role_support() == kAllRolesSupported,
                      "a template that only mentions the guard phrase lowered roles it could have "
                      "rendered under their real role");
    // DR-890: a template that drops a late developer turn without raising does not support the position, so
    // preparation lowers it instead of sending a request whose instruction vanished.
    const auto drops_late_developer = fi::CompiledChatTemplate::resolve(
        "{% for m in messages %}{% if m.role != 'developer' or loop.first %}{{ m.role }}:{{ m.content }};{% endif %}"
        "{% endfor %}");
    failures += check(!drops_late_developer.role_support().late_developer &&
                          drops_late_developer.role_support().leading_developer,
                      "a template that silently drops a late developer turn was taken to support it");
    // A template with no System role at all is stating its own rule about instructions rather than
    // placing one, so preparation reports it as unsupported without lowering anything.
    const auto no_system = fi::CompiledChatTemplate::resolve(
        "{% for m in messages %}{% if m.role == 'system' %}"
        "{{ raise_exception('template declines system') }}{% endif %}{% endfor %}"
        "{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}");
    failures += check(!no_system.role_support().leading_system &&
                          !no_system.role_support().late_system &&
                          !no_system.role_support().lowers_late_system() &&
                          no_system.role_support().late_developer,
                      "a template's own rule about its instruction role was reported as a "
                      "position preparation could work around");
    return failures;
}

// A turn's framing is read from the template, so the output generates what the next request's history renders.
// Qwen3.6 and Qwen3.8 close reasoning with "\n</think>\n\n" and put a "\n" between calls; a template framed as Qwen4's
// (`<think>` + reasoning + `</think>` + answer, calls joined directly) is read as that. A template that does not render
// a turn's reasoning keeps the Qwen3.5 framing.
int test_chat_template_framing_probe() {
    int failures = 0;
    for (const std::string* source : {&thinking_toggle_template_source(), &reasoning_effort_template_source()}) {
        const auto compiled = fi::CompiledChatTemplate::resolve(*source);
        failures += check(compiled.reasoning_format() == fi::ReasoningFormat{} &&
                              compiled.reasoning_format().separator() == "\n\n" &&
                              compiled.reasoning_format().line_break() && !compiled.calls_joined(),
                          "a maintained Qwen3 template was not read as \"<think>\\n\" ... \"\\n</think>\\n\\n\" with "
                          "calls on separate lines");
    }
    constexpr std::string_view kQwen4Framed =
        "{%- for message in messages -%}"
        "{%- if message.role == 'assistant' -%}"
        "{{- '<|im_start|>assistant\\n<think>' -}}"
        "{%- if message.reasoning_content is defined -%}{{- message.reasoning_content -}}{%- endif -%}"
        "{{- '</think>' + message.content -}}"
        "{%- if message.tool_calls is defined -%}{%- for call in message.tool_calls -%}"
        "{{- '<tool_call>\\n<function=' + call.function.name + '>\\n</function>\\n</tool_call>' -}}"
        "{%- endfor -%}{%- endif -%}"
        "{{- '<|im_end|>\\n' -}}"
        "{%- else -%}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' -}}{%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n<think>' -}}{%- endif -%}";
    const auto qwen4 = fi::CompiledChatTemplate::resolve(kQwen4Framed);
    failures += check(qwen4.reasoning_format().open == "<think>" && qwen4.reasoning_format().close == "</think>" &&
                          qwen4.reasoning_format().separator().empty() && !qwen4.reasoning_format().line_break() &&
                          qwen4.calls_joined(),
                      "a Qwen4-framed template was not read as \"<think>\" ... \"</think>\" with calls joined directly");
    // DR-961: a template that joins calls directly only when tools are declared is framed for the request that
    // declares them, the only one the constrained call grammar serves.
    constexpr std::string_view kJoinedWithTools =
        "{%- for message in messages -%}"
        "{%- if message.role == 'assistant' -%}"
        "{{- '<|im_start|>assistant\\n<think>' -}}"
        "{%- if message.reasoning_content is defined -%}{{- message.reasoning_content -}}{%- endif -%}"
        "{{- '</think>' + message.content -}}"
        "{%- if message.tool_calls is defined -%}{%- for call in message.tool_calls -%}"
        "{{- '<tool_call>\\n<function=' + call.function.name + '>\\n</function>\\n</tool_call>' -}}"
        "{%- if not tools -%}{{- '\\n' -}}{%- endif -%}"
        "{%- endfor -%}{%- endif -%}"
        "{{- '<|im_end|>\\n' -}}"
        "{%- else -%}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' -}}{%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n<think>' -}}{%- endif -%}";
    failures += check(fi::CompiledChatTemplate::resolve(kJoinedWithTools).calls_joined(),
                      "a template that joins calls directly when tools are declared was probed without them");
    constexpr std::string_view kNoReasoning =
        "{%- for message in messages -%}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' -}}"
        "{%- endfor -%}{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}";
    const auto plain = fi::CompiledChatTemplate::resolve(kNoReasoning);
    failures += check(plain.reasoning_format() == fi::ReasoningFormat{} && !plain.calls_joined(),
                      "a template that renders no reasoning did not keep the Qwen3.5 framing");
    return failures;
}

int test_instruction_role_lowering() {
    std::vector<fi::ChatMessage> messages;
    for (const auto role : {infernix::ChatRole::System, infernix::ChatRole::User,
                            infernix::ChatRole::Assistant, infernix::ChatRole::System,
                            infernix::ChatRole::Developer, infernix::ChatRole::User,
                            infernix::ChatRole::Tool}) {
        messages.push_back(text_turn(role));
    }
    const std::size_t lowered =
        fi::lower_unsupported_instruction_roles(kCheckpointRoles, messages);
    int failures = check(lowered == 2 && messages[3].role == infernix::ChatRole::User &&
                             messages[4].role == infernix::ChatRole::User,
                         "the late System and developer turns were not lowered to User");
    failures += check(messages[0].role == infernix::ChatRole::System,
                      "lowering touched the first message's System role");
    failures += check(messages[3].parts.size() == 1 && messages[3].parts[0].text == "text",
                      "lowering changed a lowered turn's text or part count");
    failures += check(messages[2].role == infernix::ChatRole::Assistant &&
                          messages[6].role == infernix::ChatRole::Tool,
                      "lowering touched a non-instruction turn, breaking assistant continuation or "
                      "the tool-response grouping");
    // A checkpoint template with no developer branch also refuses the leading developer turn that
    // the OpenAI Responses `instructions` field and the `developer` role produce; that turn takes
    // the System role the same instructions hold on such a template.
    std::vector<fi::ChatMessage> leading = {text_turn(infernix::ChatRole::Developer),
                                            text_turn(infernix::ChatRole::User)};
    failures += check(fi::lower_unsupported_instruction_roles(kCheckpointRoles, leading) == 1 &&
                          leading[0].role == infernix::ChatRole::System,
                      "a leading developer turn was not lowered to System");
    // Only the very first message keeps an instruction role: the guard rejects any System after it,
    // so a second instruction turn inside a leading block also becomes User.
    std::vector<fi::ChatMessage> block = {text_turn(infernix::ChatRole::System),
                                          text_turn(infernix::ChatRole::Developer),
                                          text_turn(infernix::ChatRole::User)};
    failures += check(fi::lower_unsupported_instruction_roles(kCheckpointRoles, block) == 1 &&
                          block[0].role == infernix::ChatRole::System &&
                          block[1].role == infernix::ChatRole::User,
                      "the first message was lowered or the second instruction turn was left to "
                      "trip the guard");
    // A conversation with no leading instruction turn still ends in a mid-conversation System, the
    // shape an Anthropic request without top-level system carries.
    std::vector<fi::ChatMessage> no_anchor;
    for (const auto role : {infernix::ChatRole::User, infernix::ChatRole::Assistant,
                            infernix::ChatRole::User, infernix::ChatRole::System}) {
        no_anchor.push_back(text_turn(role));
    }
    failures += check(fi::lower_unsupported_instruction_roles(kCheckpointRoles, no_anchor) == 1 &&
                          no_anchor[3].role == infernix::ChatRole::User,
                      "lowering was gated on the conversation opening with an instruction turn");
    // Lowering is per position: a template that only refuses a late System keeps a late developer.
    std::vector<fi::ChatMessage> mixed = {text_turn(infernix::ChatRole::System),
                                          text_turn(infernix::ChatRole::User),
                                          text_turn(infernix::ChatRole::System),
                                          text_turn(infernix::ChatRole::Developer)};
    constexpr infernix::ChatTemplateRoleSupport system_only{
        .late_system = false, .late_developer = true, .leading_developer = true};
    failures += check(fi::lower_unsupported_instruction_roles(system_only, mixed) == 1 &&
                          mixed[2].role == infernix::ChatRole::User &&
                          mixed[3].role == infernix::ChatRole::Developer,
                      "lowering ignored which instruction positions the template actually refuses");
    std::vector<fi::ChatMessage> supported;
    for (const auto role : {infernix::ChatRole::System, infernix::ChatRole::Developer,
                            infernix::ChatRole::User, infernix::ChatRole::System,
                            infernix::ChatRole::Developer}) {
        supported.push_back(text_turn(role));
    }
    failures += check(fi::lower_unsupported_instruction_roles(kAllRolesSupported, supported) == 0,
                      "preparation lowered roles the active template can render");
    // A template that refuses System at every position is stating its own rule about instructions,
    // not placing them, so the turn is left for that template to refuse instead of being rewritten
    // around it. System is the role the Qwen templates use for instructions themselves.
    std::vector<fi::ChatMessage> declined = {text_turn(infernix::ChatRole::System),
                                             text_turn(infernix::ChatRole::User),
                                             text_turn(infernix::ChatRole::System)};
    constexpr infernix::ChatTemplateRoleSupport no_system_role{
        .leading_system = false, .late_system = false};
    failures += check(fi::lower_unsupported_instruction_roles(no_system_role, declined) == 0 &&
                          declined[0].role == infernix::ChatRole::System &&
                          declined[2].role == infernix::ChatRole::System,
                      "preparation rewrote a template's own rule about its instruction role");
    // The instruction alias still needs a role on a template that has neither System nor developer,
    // so it takes the one every template renders.
    std::vector<fi::ChatMessage> alias = {text_turn(infernix::ChatRole::Developer),
                                          text_turn(infernix::ChatRole::User)};
    constexpr infernix::ChatTemplateRoleSupport instructionless{
        .leading_system = false, .late_system = false, .late_developer = false,
        .leading_developer = false};
    failures += check(
        fi::lower_unsupported_instruction_roles(instructionless, alias) == 1 &&
            alias[0].role == infernix::ChatRole::User,
        "a leading developer turn had no role to fall back to on a template without either role");
    return failures;
}

int test_checkpoint_template_prepare_lowers_instruction_roles() {
    const auto guarded = make_frontend(resources(std::string(kCheckpointRoleTemplate)), false);
    std::vector<fi::ChatMessage> history;
    for (const auto role : {infernix::ChatRole::System, infernix::ChatRole::User,
                            infernix::ChatRole::Assistant, infernix::ChatRole::System}) {
        history.push_back(text_turn(role));
    }
    int failures =
        check(throws_invalid_argument([&] {
                  (void)fi::CompiledChatTemplate::resolve(kCheckpointRoleTemplate).render(history);
              }),
              "the checkpoint template rendered a late System turn without lowering");
    const auto prepared    = guarded.prepare(role_history_input({infernix::ChatRole::System,
                                                                 infernix::ChatRole::User,
                                                                 infernix::ChatRole::Assistant,
                                                                 infernix::ChatRole::System}));
    const auto& data       = FrontendFactory::inspect(prepared);
    const auto lowered_ids = fixture_tokenizer().encode(
        "system:text;user:text;assistant:text;user:text;");
    failures += check(data.prepare.instruction_role_lowerings == 1 && data.token_ids == lowered_ids,
                      "preparation did not lower the late System turn to User in place");
    const auto reported = prepared.preparation_stats();
    failures += check(reported.instruction_role_lowerings == 1 &&
                          reported.media_items == data.prepare.media_items &&
                          reported.tokenize_seconds == data.prepare.tokenize_seconds,
                      "preparation_stats() dropped or mis-mapped the counter the Engine reports onward");
    failures += check(guarded.count_tokens(role_history_input({infernix::ChatRole::System,
                                                                infernix::ChatRole::User,
                                                                infernix::ChatRole::Assistant,
                                                                infernix::ChatRole::System})) ==
                          data.token_ids.size(),
                      "count_tokens failed where the same guarded generation request succeeded");
    std::vector<infernix::TokenId> tokenized;
    infernix::ChatTokens guarded_chat;
    try {
        guarded_chat = guarded.tokenize_chat(role_history_input(
            {infernix::ChatRole::System, infernix::ChatRole::User, infernix::ChatRole::Assistant,
             infernix::ChatRole::System}));
        tokenized = guarded_chat.ids;
    } catch (const std::exception& error) {
        std::cerr << "tokenize_chat: " << error.what() << '\n';
    }
    failures += check(tokenized == data.token_ids,
                      "tokenize_chat failed or differed where the same guarded generation request succeeded");
    // DR-780: this template's turns are not ChatML's, so its assistant turn cannot be located: the mask says so.
    failures += check(!guarded_chat.generated_marked &&
                          std::count(guarded_chat.generated.begin(), guarded_chat.generated.end(), 1) == 0,
                      "tokenize_chat claimed a generated-token mask for a template whose assistant turn it cannot find");
    const auto developer_prepared =
        guarded.prepare(role_history_input({infernix::ChatRole::System, infernix::ChatRole::User,
                                            infernix::ChatRole::Assistant,
                                            infernix::ChatRole::Developer}));
    failures += check(FrontendFactory::inspect(developer_prepared)
                          .prepare.instruction_role_lowerings == 1,
                      "a late developer turn was not lowered like a late System turn");
    // The OpenAI Responses `instructions` field arrives as a leading developer turn, which this
    // template cannot render at any position: it renders under the System role instead.
    const auto leading_prepared = guarded.prepare(
        role_history_input({infernix::ChatRole::Developer, infernix::ChatRole::User}));
    const auto& leading_data    = FrontendFactory::inspect(leading_prepared);
    failures += check(
        leading_data.prepare.instruction_role_lowerings == 1 &&
            leading_data.token_ids ==
                fixture_tokenizer().encode("system:text;user:text;"),
        "a leading developer turn was not lowered to System, leaving the request to fail the "
        "template it cannot render");
    // A conversation that opens with a User turn still has its closing System lowered: the guard
    // refuses a System anywhere but the first position.
    const auto unanchored = guarded.prepare(role_history_input({infernix::ChatRole::User,
                                                                infernix::ChatRole::Assistant,
                                                                infernix::ChatRole::User,
                                                                infernix::ChatRole::System}));
    const auto& unanchored_data = FrontendFactory::inspect(unanchored);
    failures += check(unanchored_data.prepare.instruction_role_lowerings == 1 &&
                          unanchored_data.token_ids ==
                              fixture_tokenizer().encode(
                                  "user:text;assistant:text;user:text;user:text;"),
                      "a mid-conversation System was left in place because no instruction turn led "
                      "the conversation");
    const auto tolerant   = make_frontend(resources(), false);
    const auto kept       = tolerant.prepare(role_history_input({infernix::ChatRole::System,
                                                                 infernix::ChatRole::User,
                                                                 infernix::ChatRole::Assistant,
                                                                 infernix::ChatRole::System}));
    const auto& kept_data = FrontendFactory::inspect(kept);
    const auto as_user    = tolerant.prepare(role_history_input({infernix::ChatRole::System,
                                                                  infernix::ChatRole::User,
                                                                  infernix::ChatRole::Assistant,
                                                                  infernix::ChatRole::User}));
    failures += check(kept_data.prepare.instruction_role_lowerings == 0 &&
                          kept_data.token_ids != FrontendFactory::inspect(as_user).token_ids,
                      "the maintained template lost the late System turn's role or position");
    const auto kept_leading = tolerant.prepare(
        role_history_input({infernix::ChatRole::Developer, infernix::ChatRole::User}));
    failures += check(FrontendFactory::inspect(kept_leading).prepare.instruction_role_lowerings ==
                          0,
                      "the maintained template lost a leading developer turn's role");
    return failures;
}

int test_checkpoint_lowering_precedes_leading_instruction_tap() {
    // The structural tap sits at the boundary after the leading System/Developer block. If role
    // collection ran before the lowering, the guarded [System, developer, User] history would
    // place it after the lowered developer turn instead of after the first message; lowering must
    // therefore precede it, making the prompt identical to the same history already typed as User.
    const auto guarded = make_frontend(resources(std::string(kCheckpointRoleTemplate)), false);
    const auto lowered = guarded.prepare(role_history_input({infernix::ChatRole::System,
                                                             infernix::ChatRole::Developer,
                                                             infernix::ChatRole::User}));
    const auto as_user = guarded.prepare(role_history_input({infernix::ChatRole::System,
                                                             infernix::ChatRole::User,
                                                             infernix::ChatRole::User}));
    const auto structural = [](const infernix::models::qwen3_5::PreparedPromptData& data) {
        std::vector<std::uint32_t> positions;
        for (const TapHint& hint : data.tap_hints.hints) {
            if (hint.kind == TapHintKind::Structural) { positions.push_back(hint.position); }
        }
        return positions;
    };
    const auto& lowered_data = FrontendFactory::inspect(lowered);
    int failures             = check(
        lowered_data.prepare.instruction_role_lowerings == 1,
        "preparation of a guarded leading-block history did not count the lowered developer turn");
    const auto lowered_taps = structural(lowered_data);
    const auto as_user_taps = structural(FrontendFactory::inspect(as_user));
    failures += check(lowered_taps.size() == 1 && lowered_taps == as_user_taps &&
                          lowered_data.token_ids == FrontendFactory::inspect(as_user).token_ids,
                      "the leading instruction tap or render still saw the pre-lowering roles");
    return failures;
}

// The idle-time pass's prompt (hybrid-prefix-cache-spec §7.9): a finished reply rendered as the
// conversation's next request will render it. Whatever follows the reply (a tool result after a
// call, a user turn after an answer) and whichever reasoning the template keeps, the pass's tokens
// are a prefix of that next request's tokens, end with the next turn's <|im_start|>, and carry an
// exact opener tap at the history's end, one token before the prompt's.
int test_next_turn_history() {
    const auto text = [](infernix::ChatRole role, std::string content) {
        infernix::ChatMessage message;
        message.role = role;
        message.parts.push_back(infernix::MessagePart{
            .kind = infernix::MessagePartKind::Text, .text = std::move(content), .media = {}});
        return message;
    };
    const std::string tool =
        R"({"type":"function","function":{"name":"lookup","description":"Look up a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}})";
    int failures = 0;
    for (const bool keeps_reasoning : {false, true}) {
        // qwen3_6.jinja keeps reasoning only after the last user turn; qwen3_8.jinja keeps it.
        const Frontend frontend =
            make_frontend(resources(keeps_reasoning ? reasoning_effort_template_source()
                                                    : thinking_toggle_template_source()),
                          false);
        for (const bool calls : {false, true}) {
            infernix::PromptInput base;
            base.options.enable_thinking = true;
            base.options.tool_jsons.push_back(tool);
            base.messages.push_back(text(infernix::ChatRole::System, "You help."));
            base.messages.push_back(text(infernix::ChatRole::User, "Weather in Paris?"));
            infernix::ChatMessage first = text(infernix::ChatRole::Assistant, "");
            first.reasoning_content     = "first look";
            first.tool_calls.push_back(
                {.id = "call_a", .name = "lookup", .arguments_json = R"({"city":"Paris"})"});
            base.messages.push_back(std::move(first));
            infernix::ChatMessage result = text(infernix::ChatRole::Tool, "sunny");
            result.tool_call_id          = "call_a";
            base.messages.push_back(std::move(result));
            infernix::ChatMessage reply = text(infernix::ChatRole::Assistant, calls ? "" : "It is sunny.");
            reply.reasoning_content     = "then answer";
            if (calls) {
                reply.tool_calls.push_back(
                    {.id = "call_b", .name = "lookup", .arguments_json = R"({"city":"Lyon"})"});
            }
            base.messages.push_back(std::move(reply));

            infernix::PromptInput history = base;
            history.options.continuation  = infernix::PromptContinuationMode::NextTurnHistory;
            infernix::PromptInput next    = base;
            if (calls) {
                infernix::ChatMessage lyon = text(infernix::ChatRole::Tool, "rainy");
                lyon.tool_call_id          = "call_b";
                next.messages.push_back(std::move(lyon));
            } else {
                next.messages.push_back(text(infernix::ChatRole::User, "And tomorrow?"));
            }
            const auto pass    = frontend.prepare(std::move(history));
            const auto request = frontend.prepare(std::move(next));
            const auto& ids    = FrontendFactory::inspect(pass).token_ids;
            const auto& full   = FrontendFactory::inspect(request).token_ids;
            const bool prefix  = !ids.empty() && ids.size() < full.size() &&
                                std::equal(ids.begin(), ids.end(), full.begin());
            failures += check(prefix && ids.back() == 248045,
                              "the next-turn history is not the next request's prefix through its "
                              "<|im_start|>");
            const auto& hints = FrontendFactory::inspect(pass).tap_hints.hints;
            failures += check(std::any_of(hints.begin(), hints.end(),
                                          [&](const TapHint& hint) {
                                              return hint.kind == TapHintKind::GenerationOpener &&
                                                     hint.position == ids.size() - 1;
                                          }),
                              "the next-turn history has no opener tap at its end");
            // A user turn after an answer drops the tail's reasoning where the template does so.
            const std::string rendered = frontend.detokenize(ids);
            const bool kept            = rendered.find("first look") != std::string::npos;
            failures += check(kept == (keeps_reasoning || calls),
                              "the next-turn history kept or dropped earlier reasoning unlike the "
                              "next request");
            failures += check(!FrontendFactory::inspect(pass).starts_in_reasoning,
                              "the next-turn history opened a reasoning block");
        }
        // The last message must be the reply.
        infernix::PromptInput unanswered;
        unanswered.messages.push_back(text(infernix::ChatRole::User, "Hi"));
        unanswered.options.continuation = infernix::PromptContinuationMode::NextTurnHistory;
        failures += check(throws_invalid_argument([&] { (void)frontend.prepare(unanswered); }),
                          "a next-turn history without a final reply was rendered");
    }
    // Text only: a media item would take the Vision path the pass does not take.
    const Frontend vision = make_frontend(resources(), true);
    infernix::PromptInput media = image_text_input(gradient_ppm(), "what is this?", "inline.ppm");
    media.messages.push_back(text(infernix::ChatRole::Assistant, "A gradient."));
    media.options.continuation = infernix::PromptContinuationMode::NextTurnHistory;
    failures += check(throws_invalid_argument([&] { (void)vision.prepare(media); }),
                      "a next-turn history with media was rendered");
    return failures;
}

// RX-1057: two images bind to their placeholders by position, so a template that renders them in another order is
// refused; in order, and a single image under any order, they render. The request's own render decides: a template that
// orders an image-only message in another way than one with text is refused for the first and accepted for the second.
int test_media_order_is_proven() {
    // A template that writes a message's content items with `content`, over the messages of `list`.
    const auto source = [](const std::string& content, const std::string& list = "messages") {
        return "{%- macro show(items) %}{% for c in items %}{% if c.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
               "{% elif c.type == 'text' %}{{ c.text }}{% endif %}{% endfor %}{% endmacro %}{%- for m in " +
               list + " %}{{ '<|im_start|>' + m.role + '\\n' }}{% if m.content is string %}{{ m.content }}{% else %}" + content +
               "{% endif %}{{ '<|im_end|>\\n' }}{% endfor %}"
               "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}";
    };
    const auto loop = [](const std::string& items) {
        return "{% for c in " + items + " %}{% if c.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>{% elif c.type == 'text' %}"
               "{{ c.text }}{% endif %}{% endfor %}";
    };
    fi::ChatMessage two = chat_message(infernix::ChatRole::User, " compare ");
    two.parts.push_back(fi::ChatPart::image({}));
    two.parts.push_back(fi::ChatPart::image({}));
    fi::ChatMessage images = two;
    images.parts.erase(images.parts.begin());
    fi::ChatMessage one = chat_message(infernix::ChatRole::User, "describe");
    one.parts.push_back(fi::ChatPart::image({}));
    fi::ChatMessage reply = one;
    reply.role            = infernix::ChatRole::Assistant;

    int failures       = 0;
    const auto accepts = [&](const std::string& tmpl, const std::vector<fi::ChatMessage>& messages, std::size_t media, const char* what) {
        try {
            failures += check(fi::CompiledChatTemplate::resolve(tmpl).render(messages).media_placeholders.size() == media, what);
        } catch (const std::invalid_argument& error) {
            std::cerr << error.what() << '\n';
            failures += check(false, what);
        }
    };
    const auto refuses = [&](const std::string& tmpl, const std::vector<fi::ChatMessage>& messages, const char* what) {
        failures += check(throws_invalid_argument([&] { (void)fi::CompiledChatTemplate::resolve(tmpl).render(messages); }), what);
    };
    const std::string in_order = source(loop("m.content")), reversed = source(loop("m.content | reverse"));
    accepts(in_order, {two}, 2, "a template rendering two images in order was not accepted");
    accepts(in_order, {one, reply}, 2, "a template rendering two messages' images in order was not accepted");
    refuses(reversed, {two}, "a template rendering two images in reverse order was accepted");
    accepts(reversed, {one}, 1, "a single image under a reordering template was refused");
    const std::string branches =
        source(loop("(m.content if m.content | selectattr('type', 'equalto', 'text') | list else m.content | reverse)"));
    refuses(branches, {images}, "an image-only message rendered newest first was accepted");
    accepts(branches, {two}, 2, "a message with text rendered in order was refused");
    refuses(source(loop("m.content"), "messages | sort(attribute='role')"), {one, reply}, "messages sorted by role were accepted");
    accepts(source("{{ show(m.content) | trim }}"), {two}, 2, "a macro rendering two images in order was refused");
    refuses(source("{{ show(m.content | reverse) | trim }}"), {two}, "a macro rendering two images in reverse order was accepted");
    accepts(source("{% set body %}" + loop("m.content") + "{% endset %}{{ body | trim }}"), {two}, 2,
            "a captured block with two images in order was refused");
    refuses(source("{% set ns = namespace(body='') %}{% for i in m.content %}{% set part %}{{ show([i]) }}{% endset %}"
                   "{% set ns.body = part + ns.body %}{% endfor %}{{ ns.body }}"),
            {two}, "captured blocks joined in reverse order were accepted");
    // Where the render does not know each placeholder's image, the marked render alone decides.
    const std::string pad   = "<|vision_start|><|image_pad|><|vision_end|>";
    const std::string texts = "{% for c in m.content %}{% if c.type == 'text' %}{{ c.text }}{% endif %}{% endfor %}";
    const std::string found = "m.content | selectattr('type', 'equalto', 'image') | list";
    accepts(source(texts + "{% if " + found + " %}" + pad + "{% endif %}"), {one, reply}, 2,
            "a placeholder written after the text by a flag was refused");
    accepts(source(texts + "{% for n in range(" + found + " | length) %}" + pad + "{% endfor %}"), {one, reply}, 2,
            "a placeholder written after the text by a count was refused");
    refuses(source(texts + "{% for n in range(" + found + " | length) %}" + pad + "{% endfor %}"), {two},
            "two placeholders written after both images' markers were accepted");
    accepts(source("{% set ns = namespace(open=false) %}{% for c in m.content %}{% if ns.open %}" + pad +
                   "{% endif %}{% set ns.open = c.type == 'image' %}{% if c.type == 'text' %}{{ c.text }}{% endif %}{% endfor %}{% if ns.open %}" +
                   pad + "{% endif %}"),
            {two}, 2, "placeholders in order, each written in the next item's turn, were refused");
    refuses(source("{% set ns = namespace(kinds=[]) %}{% for c in m.content %}"
                   "{% set ns.kinds = ['image' if c.type == 'image' else 'text'] + ns.kinds %}{% endfor %}"
                   "{% for c in m.content %}{% if ns.kinds[loop.index0] == 'image' %}" +
                   pad + "{% elif c.type == 'text' %}{{ c.text }}{% endif %}{% endfor %}"),
            {images}, "placeholders written by a reversed list of flags were accepted");

    // The maintained templates, with the text around the images trimmed and the images numbered.
    fi::ChatMessage again = chat_message(infernix::ChatRole::User, "and ");
    again.parts.push_back(fi::ChatPart::image({}));
    again.parts.push_back(fi::ChatPart::video({}));
    again.parts.push_back(fi::ChatPart::image({}));
    again.parts.push_back(fi::ChatPart::text_part(" these? "));
    for (const char* name : {"qwen3_6", "qwen3_8", "reasoning_effort_froggeric_v225_chat_template"}) {
        const auto compiled = fi::CompiledChatTemplate::resolve(
            read_template_fixture((std::string(INFERNIX_SOURCE_DIR "/tools/chat_templates/") + name + ".jinja").c_str()));
        for (const bool numbered : {false, true}) {
            try {
                const auto rendered = compiled.render({two, chat_message(infernix::ChatRole::Assistant, "They differ."), again},
                                                      {.add_vision_id = numbered});
                failures += check(rendered.media_placeholders.size() == 5 &&
                                      (rendered.text.find("Picture 4: <|vision_start|><|image_pad|>") != std::string::npos) == numbered,
                                  "a maintained template lost an image");
            } catch (const std::invalid_argument& error) {
                std::cerr << name << ": " << error.what() << '\n';
                failures += check(false, "a maintained template was refused for several images");
            }
        }
    }
    return failures;
}

int main() try {
    const FrontendResources owned = resources();
    const Frontend frontend       = make_frontend(owned);
    int failures                  = 0;
    failures += test_media_order_is_proven();
    failures += test_declared_frontend_semantics();
    failures += test_ngram_proposal_only_sources();
    failures += test_tokenizer_config_merge();
    failures += test_byte_preserving_decode(frontend);
    failures += test_bpe_merge_order();
    failures += test_boundary_aware_tokenization();
    failures += test_rendered_special_tokens();
    failures += test_quoted_controls_in_history();
    failures += test_history_tool_call_arguments();
    failures += test_repeated_special_tokens_scan_linearly();
    failures += test_bounded_tokenizer_prefix();
    failures += test_context_capacity_guard();
    failures += test_loop_depth();
    failures += test_selected_template_instruction_prefix();
    failures += test_assistant_continuation();
    failures += test_rewrite_checkpoint_trace();
    failures += test_history_probes_match_whole_renders();
    failures += test_adjacent_tool_message_boundary();
    failures += test_literal_cache_boundary();
    failures += test_selected_template_recovery_boundary();
    failures += test_reasoning_effort_substitution();
    failures += test_official_resource_guards();
    failures += test_template_file_execution();
    failures += test_invalid_public_part_enums(frontend);
    failures += test_text_and_image_prepare(frontend);
    failures += test_media_token_ids_come_from_tokenizer();
    failures += test_template_media_contract();
    failures += test_image_resize_rejection_policy();
    failures += test_image_smart_resize_canvases();
    failures += test_image_detail_low_canvases();
    failures += test_explicit_leading_instruction_cache_boundary();
    failures += test_trimmed_source_cache_boundaries();
    failures += test_source_part_recovery_boundary();
    failures += test_input_recovery_requires_proven_closing();
    failures += test_automatic_message_boundary_fallback();
    failures += test_media_admission_uses_aggregate_resources(frontend);
    failures += test_multimodal_prompt_over_removed_32k_cap(frontend);
    failures += test_attention_pairs_are_diagnostic(frontend);
    failures += test_video_prepare(frontend);
    failures += test_video_variable_frame_rate_timestamps(frontend);
    failures += test_equal_video_groups();
    failures += test_video_keeps_wrapper_for_qwen4_processor();
    failures += test_resource_range_checks();
    failures += test_recount_honours_cancellation();
    failures += test_video_resize_matches_reference();
    failures += test_item_vision_limit();
    failures += test_prefix_block_keys(frontend);
    failures += test_cross_round_stop(frontend);
    failures += test_same_token_stop_priority(frontend);
    failures += test_stop_id_withheld_before_strings(frontend);
    failures += test_terminal_flush(frontend);
    failures += test_commit_without_preview_throws(frontend);
    failures += test_structured_tool_output();
    failures += test_deferred_tool_declarations();
    failures += test_repeated_call_text();
    failures += test_repeated_answer_text();
    failures += test_constraint_warm_up();
    failures += test_tools_and_json_output();
    failures += test_tool_marker_after_quoted_marker();
    failures += test_open_reasoning_tool_recovery();
    failures += test_tool_call_marker_by_token_identity();
    failures += test_call_in_open_code_span();
    failures += test_stop_strings_skip_tool_calls();
    failures += test_stop_strings_follow_call_openers();
    failures += test_stop_strings_skip_quoted_calls();
    failures += test_reasoning_split(frontend);
    failures += test_reasoning_close_by_token_identity(frontend);
    failures += test_stray_reasoning_close_is_dropped(frontend);
    failures += test_reasoning_close_in_a_constrained_answer(frontend);
    failures += test_reasoning_close_inside_a_call(frontend);
    failures += test_reasoning_close_after_a_quoted_closer(frontend);
    failures += test_call_after_a_reasoning_close_in_the_answer(frontend);
    failures += test_reasoning_close_resolves_at_terminal(frontend);
    failures += test_thinking_tokens_without_budget(frontend);
    failures += test_reasoning_ban(frontend);
    failures += test_thinking_budget_control(frontend);
    failures += test_reasoning_loop_guard(frontend);
    failures += test_constrained_thinking_control(frontend);
    failures += test_grammar_refusal_is_request_scoped(frontend);
    failures += test_thinking_budget_message();
    failures += test_thinking_budget_follows_close_token(frontend);
    failures += test_utf8_and_hidden_eos(frontend);
    failures += test_media_cache_reuses_immutable_payload();
    failures += test_media_payload_outlives_frontend_cache();
    failures += test_media_live_bytes_follow_last_payload_reference();
    failures += test_media_hits_count_against_the_request_budget();
    failures += test_media_cache_singleflight();
    failures += test_media_cache_producer_failures();
    failures += test_processor_waiter_survives_cancelled_producer();
    failures += test_processor_waiter_leaves_running_producer();
    failures += test_media_cache_settle_waits_for_own_flights_only();
    failures += test_media_cache_runs_independent_misses_in_parallel();
    failures += test_many_images_prepare_in_one_parallel_batch();
    failures += test_media_preparation_cancellation();
    failures += test_invalid_media_classification();
    failures += test_disabled_vision();
    failures += test_chat_template_role_support_probe();
    failures += test_chat_template_framing_probe();
    failures += test_instruction_role_lowering();
    failures += test_checkpoint_template_prepare_lowers_instruction_roles();
    failures += test_checkpoint_lowering_precedes_leading_instruction_tap();
    failures += test_next_turn_history();
    return failures == 0 ? 0 : 1;
} catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: uncaught exception: %s\n", error.what());
    return 1;
}
