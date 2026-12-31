#pragma once

// Optional sources for verified tool-call copies. Read only the latest
// instruction and, for a handoff, the last tool result. No candidate
// changes a declaration, the rendered prompt or the grammar.
#include "infernix/types/prompt.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace infernix::models::tool_drafts {

using Json = nlohmann::ordered_json;
struct Call {
    std::string name;
    Json arguments;
};

inline bool identifier(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

inline bool argument_list(const Json& value) {
    return value.is_array() && value.size() <= 64 &&
           std::all_of(value.begin(), value.end(), [](const Json& item) { return item.is_primitive(); });
}

// A single record may be in a response envelope. Discard ambiguous
// matches instead of combining fields from unrelated records.
inline Json handoff(const Json& result, const Json& properties) {
    if (!result.is_object()) { return {}; }
    const auto project = [&](const Json& row) {
        Json selected = Json::object();
        for (const auto& field : properties.items()) {
            const auto it = row.find(field.key());
            if (it != row.end() && it->is_primitive()) { selected[field.key()] = *it; }
        }
        return selected;
    };
    auto selected = project(result);
    if (!selected.empty() || result.size() > 32) { return selected; }
    for (const auto& value : result) {
        const auto& row = value.is_array() && value.size() == 1 ? value.front() : value;
        if (!row.is_object()) { continue; }
        auto match = project(row);
        if (match.empty()) { continue; }
        if (!selected.empty()) { return {}; }
        selected = std::move(match);
    }
    return selected;
}

inline Json command_flags(std::string_view tail, const Json& properties) {
    Json args = Json::object();
    while (!tail.empty() && args.size() < 32) {
        const auto pos = tail.find_first_not_of(" \t\r\n");
        if (pos == tail.npos) { break; }
        tail.remove_prefix(pos);
        if (!tail.starts_with("--")) { return {}; }
        tail.remove_prefix(2);
        const auto sep = tail.find_first_of(" \t");
        if (sep == tail.npos || !sep) { return {}; }
        std::string name(tail.substr(0, sep));
        std::replace(name.begin(), name.end(), '-', '_');
        if (args.contains(name) || !properties.contains(name)) { return {}; }
        const auto first = tail.find_first_not_of(" \t", sep);
        if (first == tail.npos) { return {}; }
        tail.remove_prefix(first);
        const auto n = std::min(tail.find_first_of(" \t\r\n"), tail.size());
        const auto word = tail.substr(0, n);
        if (word.starts_with("--")) { return {}; }
        const auto& property = properties[name];
        if (property.is_object() && property.contains("type") && property["type"] == "string") {
            args[name] = std::string(word);
        } else {
            auto value = Json::parse(word, nullptr, false);
            if (!value.is_primitive()) { return {}; }
            args[name] = std::move(value);
        }
        tail.remove_prefix(n);
    }
    return args;
}

inline Json positional(std::string_view tail, const Json& properties) {
    const auto close = tail.rfind(')');
    if (close == tail.npos || properties.empty() || properties.size() > 32) { return {}; }
    const auto params = Json::parse("[" + std::string(tail.substr(1, close - 1)) + "]", nullptr, false);
    if (params.size() != properties.size() || !argument_list(params)) { return {}; }
    Json args = Json::object();
    std::size_t index = 0;
    for (const auto& entry : properties.items()) { args[entry.key()] = params[index++]; }
    return args;
}

inline std::string_view fenced_body(std::string_view tail) {
    const auto first = tail.find("\x60\x60\x60");
    if (first == tail.npos) { return {}; }
    const auto start = tail.find('\n', first + 3);
    if (start == tail.npos) { return {}; }
    const auto close = tail.find("\n\x60\x60\x60", start + 1);
    if (close == tail.npos || tail.find("\x60\x60\x60", close + 4) != tail.npos) { return {}; }
    return tail.substr(start + 1, close - start - 1);
}

inline std::string_view literal(std::string_view tail, bool bare_paths) {
    const auto open = tail.find_first_of("\"'\x60");
    if (open != tail.npos) {
        const auto end = tail.find(tail[open], open + 1);
        if (end != tail.npos && end > open + 1) { return tail.substr(open + 1, end - open - 1); }
    }
    if (!bare_paths) { return {}; }
    // A path in running text. Require a single path token, and keep
    // the exact case and extension while dropping sentence punctuation.
    std::string_view path;
    while (!tail.empty()) {
        const auto end = std::min(tail.find_first_of(" \t\r\n"), tail.size());
        auto word = tail.substr(0, end);
        tail.remove_prefix(end + (end < tail.size()));
        if (word.size() < 3 || word.find('/') == word.npos) { continue; }
        if (!path.empty() || word.find("://") != word.npos) { return {}; }
        if (word.ends_with('.') || word.ends_with(',')) { word.remove_suffix(1); }
        path = word;
    }
    return path;
}

inline bool valid_arguments(const Json& arguments) {
    if (!arguments.is_object() || arguments.empty() || arguments.size() > 32) { return false; }
    for (const auto& [key, value] : arguments.items()) {
        if ((!value.is_primitive() && !argument_list(value)) || key.empty() || key.find_first_of("\r\n\"<>") != key.npos) { return false; }
    }
    return true;
}

// Stop before prose after the assignments. Quoted strings use JSON
// escapes, so commas, equals signs and spaces may occur in a value.
inline Json assignments(std::string_view line) {
    Json args = Json::object();
    while (!line.empty() && args.size() < 32) {
        const auto eq = line.find('=');
        if (eq == line.npos) { break; }
        std::size_t first = eq;
        while (first && identifier(line[first - 1])) { --first; }
        if (first == eq || eq - first > 128) { return {}; }
        const std::string key(line.substr(first, eq - first));
        line.remove_prefix(eq + 1);
        if (line.empty() || args.contains(key)) { return {}; }
        std::size_t end = 0;
        if (line.front() == '"') {
            for (end = 1; end < line.size() && line[end] != '"'; ++end) {
                if (line[end] == '\\') { ++end; }
            }
            if (end >= line.size()) { return {}; }
            ++end;
        } else {
            end = std::min(line.find_first_of(" ,)\r\n\t;"), line.size());
            if (!end) { return {}; }
        }
        const auto token = line.substr(0, end);
        auto value = Json::parse(token, nullptr, false);
        if (value.is_discarded() && token.front() == '"') { return {}; }
        if (value.is_discarded()) { value = std::string(token); }
        if (!value.is_primitive()) { return {}; }
        args[key] = std::move(value);
        line.remove_prefix(end);
    }
    return args;
}

inline std::string scalar_text(const Json& value) {
    return value.is_string() ? value.get<std::string>() : value.dump();
}

// A named tool followed by its arguments, or a request to use fields
// from a result. Look at the last complete tool name before the data.
template<class Tools, class Schema>
std::optional<Call> predict(std::string_view request, std::string_view result, const Tools& tools, Schema schema,
                            bool bare_paths = false) {
    if (request.empty() || request.size() > 8192 || result.size() > 8192 || tools.empty()) { return {}; }
    const auto lead = request.substr(0, request.find_first_of("{=\"/"));
    std::size_t after = 0;
    const typename Tools::value_type* selected = nullptr;
    for (const auto& tool : tools) {
        if (tool.name.empty()) { continue; }
        const auto pos = lead.rfind(tool.name);
        if (pos == lead.npos || (pos && identifier(lead[pos - 1]))) { continue; }
        const auto end = pos + tool.name.size();
        if (end < lead.size() && identifier(lead[end])) { continue; }
        if (end > after) { after = end; selected = &tool; }
    }
    if (!selected) { return {}; }
    const auto tail = request.substr(after);
    Json args;
    const auto properties = [&] {
        auto shape = Json::parse(schema(*selected), nullptr, false);
        if (!shape.contains("properties") || !shape["properties"].is_object()) { return Json{}; }
        return std::move(shape["properties"]);
    };
    if (!result.empty()) {
        args = handoff(Json::parse(result, nullptr, false), properties());
    } else if (tail.starts_with('(')) {
        args = positional(tail, properties());
    } else if (const auto body = fenced_body(tail); !body.empty()) {
        const auto fields = properties();
        if (fields.size() != 1) { return {}; }
        args = Json::object();
        args[fields.begin().key()] = std::string(body);
    } else if (const auto begin = tail.find('{'); begin != tail.npos) {
        const auto end = tail.rfind('}');
        if (end == tail.npos || end <= begin || end - begin > 4096) { return {}; }
        args = Json::parse(tail.substr(begin, end - begin + 1), nullptr, false);
        if (args.is_object() && std::any_of(args.begin(), args.end(), [](const Json& v) { return v.is_array(); })) {
            const auto fields = properties();
            for (const auto& [key, value] : args.items()) {
                if (value.is_array() && (!fields.contains(key) || !fields[key].contains("type") ||
                                         fields[key]["type"] != "array")) { return {}; }
            }
        }
    } else if (tail.find('=') != tail.npos) {
        args = assignments(tail);
    } else if (tail.find(" --") != tail.npos) {
        args = command_flags(tail, properties());
    } else {
        const auto value = literal(tail, bare_paths);
        if (value.empty()) { return {}; }
        const auto fields = properties();
        if (fields.size() != 1) { return {}; }
        args = Json::object();
        args[fields.begin().key()] = std::string(value);
    }
    if (!valid_arguments(args)) { return {}; }
    return Call{selected->name, std::move(args)};
}

template<class Messages, class Tools, class Schema>
std::optional<Call> last_call(const Messages& messages, const Tools& tools, Schema schema,
                              bool bare_paths = false) {
    if (messages.empty() || tools.empty()) { return {}; }
    const auto& last = messages.back();
    std::string_view result;
    if (last.role == ChatRole::Tool && last.parts.size() == 1) {
        result = last.parts.front().text;
        if (result.empty() || result.front() != '{') { return {}; }
    } else if (last.role != ChatRole::User) { return {}; }
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
        if (it->role != ChatRole::User) { continue; }
        if (it->parts.size() != 1) { break; }
        return predict(it->parts.front().text, result, tools, schema, bare_paths);
    }
    return {};
}

} // namespace infernix::models::tool_drafts
