// models/bounded_text.h against the definition of such a value: a token is allowed when some way of going on gives a text, up to the
// first terminator, whose characters are within the bounds (or, where `null` is a value, the text `null`). Random small
// vocabularies, bounds and walks, with both families' terminators.
#include "models/bounded_text.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Json = nlohmann::ordered_json;
using namespace infernix::models;

void require(bool value, const std::string& message) {
    if (!value) { throw std::runtime_error(message); }
}

// Whether `text` is a whole value with its terminator (and anything after it).
bool whole(const std::string& text, const TextBounds& bounds, const std::string& terminator) {
    const std::size_t end = text.find(terminator);
    if (end == std::string::npos) { return false; }
    const std::string value = text.substr(0, end);
    if (bounds.null && value == "null") { return true; }
    const auto characters = std::count_if(value.begin(), value.end(), [](char c) { return (static_cast<unsigned char>(c) & 0xC0U) != 0x80U; });
    return characters >= bounds.least && characters <= bounds.most;
}

// Whether some way of going on makes it one.
bool viable(const std::string& text, const TextBounds& bounds, const std::string& terminator) {
    if (text.find(terminator) != std::string::npos) { return whole(text, bounds, terminator); }
    for (std::size_t rest = 0; rest < terminator.size(); ++rest) {
        if (whole(text + terminator.substr(rest), bounds, terminator)) { return true; }
    }
    for (std::int64_t more = 0; more <= bounds.most + 2; ++more) {
        if (whole(text + std::string(static_cast<std::size_t>(more), 'a') + terminator, bounds, terminator)) { return true; }
    }
    for (std::size_t rest = 0; rest < 4; ++rest) {
        if (whole(text + std::string("null").substr(rest) + terminator, bounds, terminator)) { return true; }
    }
    return false;
}

void walks(const std::string& terminator, std::uint32_t seed, bool long_tokens) {
    std::mt19937 random(seed);
    const auto below = [&](std::size_t n) { return static_cast<std::size_t>(random() % n); };
    const std::vector<std::string> pieces{"a", "n", "u", "l", "nu", "ll", "null", "\xC3\xA9", "\xC3", "\xA9", "\n", "<", "/", ">", terminator,
                                          terminator.substr(0, 3), terminator.substr(1), terminator.substr(2, 4)};
    auto vocabulary = std::make_shared<std::vector<std::string>>();
    vocabulary->push_back({}); // a token without bytes is not the filter's to judge
    for (int i = 0; i < 160; ++i) {
        std::string token;
        for (std::size_t n = 1 + below(4); n > 0; --n) { token += pieces[below(pieces.size())]; }
        vocabulary->push_back(token);
    }
    for (const std::string& piece : pieces) { vocabulary->push_back(piece); }
    for (const char byte : terminator) { vocabulary->push_back(std::string(1, byte)); } // as every vocabulary: no dead end for want of a token
    if (long_tokens) {
        for (const std::size_t size : {63U, 64U, 65U, 90U}) {
            vocabulary->push_back(std::string(size, 'a'));
            vocabulary->push_back(std::string(size, 'a') + terminator.substr(0, 2));
        }
    }
    const BoundedTextTokens tokens(vocabulary, terminator);
    const std::size_t words = (vocabulary->size() + 31) / 32;
    for (int walk = 0; walk < 60; ++walk) {
        TextBounds bounds;
        bounds.least = static_cast<std::int64_t>(below(long_tokens ? 80 : 5));
        bounds.most  = bounds.least + static_cast<std::int64_t>(below(long_tokens ? 60 : 5));
        bounds.null  = below(2) == 0;
        BoundedText value(bounds);
        std::string text;
        for (int step = 0; step < 40; ++step) {
            std::vector<std::uint32_t> mask(words, ~std::uint32_t{0});
            tokens.filter(value, mask);
            std::vector<std::size_t> allowed;
            require((mask[0] & 1U) != 0, "a token without bytes was judged");
            for (std::size_t id = 1; id < vocabulary->size(); ++id) {
                const bool expected = viable(text + (*vocabulary)[id], bounds, terminator);
                const bool got      = ((mask[id / 32] >> (id % 32)) & 1U) != 0;
                if (got != expected || tokens.admits(value, (*vocabulary)[id]) != expected) {
                    throw std::runtime_error("after " + Json(text).dump(-1, ' ', false, Json::error_handler_t::replace) + " with " +
                                             std::to_string(bounds.least) + ".." + std::to_string(bounds.most) + (bounds.null ? " or null" : "") + " the token " +
                                             Json((*vocabulary)[id]).dump(-1, ' ', false, Json::error_handler_t::replace) + " was " +
                                             (got ? "allowed" : "refused"));
                }
                if (expected) { allowed.push_back(id); }
            }
            require(!allowed.empty(), "a dead end");
            const std::string& next = (*vocabulary)[allowed[below(allowed.size())]];
            bool ended              = false;
            for (const char byte : next) {
                if (value.step(byte, terminator) != BoundedText::Step::Text) {
                    ended = true;
                    break;
                }
            }
            if (ended) { break; }
            text += next;
        }
    }
}

// Which properties are read by counting.
void schemas() {
    const Json document = Json::parse(R"({"$defs":{"name":{"type":"string","maxLength":9},"loop":{"$ref":"#/$defs/loop"}}})");
    const auto bounds   = [&](const char* source) { return length_bounds(Json::parse(source), document); };
    const auto is       = [&](const char* source, std::int64_t least, std::int64_t most, bool null) {
        const auto got = bounds(source);
        return got && got->least == least && got->most == most && got->null == null;
    };
    constexpr std::int64_t kNone = 2147483647;
    require(is(R"({"type":"string","maxLength":1000,"description":"x"})", 0, 1000, false), "a plain bound");
    require(is(R"({"type":"string","minLength":2})", 2, kNone, false), "a lower bound alone");
    require(is(R"({"type":["string","null"],"maxLength":5})", 0, 5, true), "a nullable type list");
    require(is(R"({"anyOf":[{"type":"string","maxLength":5},{"type":"null"}]})", 0, 5, true), "what Pydantic writes for an optional string");
    require(is(R"({"anyOf":[{"type":"string","minLength":5},{"type":"string","enum":["null"]}]})", 5, kNone, true), "the text null as a member");
    require(is(R"({"$ref":"#/$defs/name"})", 0, 9, false) && is(R"({"allOf":[{"$ref":"#/$defs/name"}]})", 0, 9, false), "a reference");
    for (const char* other : {R"({"type":"string"})", R"({"type":"string","minLength":0})", R"({"type":"string","maxLength":5,"pattern":"a"})",
                              R"({"type":["string","integer"],"maxLength":5})", R"({"type":"string","minLength":3,"maxLength":2})", R"({"type":"integer"})",
                              R"({"anyOf":[{"type":"string","maxLength":2},{"type":"string","minLength":5}]})", R"({"enum":["a"],"maxLength":5})",
                              R"({"anyOf":[{"type":"string","maxLength":5},{"type":"string","enum":["null","x"]}]})", R"({"$ref":"#/$defs/loop"})", "true"}) {
        require(!bounds(other), std::string("this is not a length bound alone: ") + other);
    }
}

} // namespace

int main() {
    try {
        schemas();
        for (const std::string terminator : {"\n</parameter>", "</atem:parameter>"}) {
            for (std::uint32_t seed = 1; seed <= 6; ++seed) { walks(terminator, seed, seed % 3 == 0); }
        }
        std::cout << "bounded text: every token read as the definition reads it\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
