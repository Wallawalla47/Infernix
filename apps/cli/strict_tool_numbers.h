#pragma once

// A strict tool's schema keeps its numbers exactly (as infernix-serve refuses one that cannot): the messages JSON
// file is read as nlohmann reads it, which rounds every number to a double, so the file's own spellings are checked.
// This lives in the CLI, not in product/prompt_input, which may not include the text layer.

#include "text/json_input.h"

#include <nlohmann/json.hpp>

#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace infernix::cli {

// Throws std::invalid_argument when the messages JSON file (an object with `tools`) holds a strict tool whose schema
// has a number that a double does not keep. Files without tools, or that are not valid JSON, are left to the parser.
inline void require_exact_strict_tool_numbers(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { return; }
    const std::string source((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    if (source.find("\"strict\"") == std::string::npos) { return; }
    text::ParsedJsonNumbers numbers;
    try {
        numbers = text::parse_json_numbers(source);
    } catch (const nlohmann::json::exception&) { return; }
    const nlohmann::ordered_json& root    = numbers.value;
    if (!root.is_object() || !root.contains("tools") || !root.at("tools").is_array()) { return; }
    std::size_t index = 0;
    for (const nlohmann::ordered_json& tool : root.at("tools")) {
        const bool nested = tool.is_object() && tool.contains("function") && tool.at("function").is_object();
        const nlohmann::ordered_json& definition = nested ? tool.at("function") : tool;
        if (definition.is_object() && definition.contains("strict") && definition.at("strict") == true &&
            definition.contains("parameters")) {
            const std::string pointer = "/tools/" + std::to_string(index) + (nested ? "/function" : "") + "/parameters";
            if (const auto inexact = text::inexact_schema_number(numbers, pointer)) {
                throw std::invalid_argument("a strict tool's schema number cannot be preserved exactly: " + *inexact);
            }
        }
        ++index;
    }
}

} // namespace infernix::cli
