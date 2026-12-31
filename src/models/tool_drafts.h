#pragma once

// Optional sources for verified tool-call copies. Use the latest instruction
// and optionally the last call or its result. No candidate
// changes a declaration, the rendered prompt or the grammar.
#include "infernix/types/prompt.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace infernix::models::tool_drafts {

using Json = nlohmann::ordered_json;
struct Options {
    bool bare_paths = false;
    bool infer_by_fields = false;
    bool update_call = false;
    bool select_row = false;
    bool object_fields = false;
    bool file_content = false;
    bool query_fields = false;
};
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
inline Json handoff(const Json& result, const Json& properties, const Json& filter) {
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
        if (filter.size() == 1 && value.is_array() && value.size() > 1 && value.size() <= 64) {
            const auto& key = filter.begin().key();
            for (const auto& item : value) {
                if (!item.contains(key) || item[key] != filter.front()) { continue; }
                if (!selected.empty()) { return {}; }
                selected = project(item);
                if (selected.empty()) { return {}; }
            }
            continue;
        }
        const auto& row = value.is_array() && value.size() == 1 ? value.front() : value;
        if (!row.is_object()) { continue; }
        auto match = project(row);
        if (match.empty()) { continue; }
        if (!selected.empty()) { return {}; }
        selected = std::move(match);
    }
    return selected;
}

// A tool may take the parameters of an application link. Restrict
// percent decoding to printable ASCII. Preserve literal UTF-8 text.
inline Json query_arguments(std::string_view query, const Json& fields) {
    Json args = Json::object();
    while (!query.empty()) {
        const auto end = query.find_first_of("& #\t\r\n");
        const auto pair = query.substr(0, end);
        const auto eq = pair.find('=');
        if (eq == pair.npos || eq == 0 || eq + 1 == pair.size()) { return {}; }
        const std::string name(pair.substr(0, eq));
        if (!fields.contains(name) || args.contains(name)) { return {}; }
        std::string value;
        for (auto i = eq + 1; i < pair.size(); ++i) {
            if (pair[i] == '%') {
                if (i + 2 >= pair.size()) { return {}; }
                unsigned n = 0;
                const auto* first = pair.data() + i + 1;
                const auto result = std::from_chars(first, first + 2, n, 16);
                if (result.ptr != first + 2 || n < 32 || n > 126) { return {}; }
                value += static_cast<char>(n);
                i += 2;
            } else { value += pair[i] == '+' ? ' ' : pair[i]; }
        }
        if (fields[name].contains("type") && fields[name]["type"] == "string") {
            args[name] = std::move(value);
        } else {
            auto decoded = Json::parse(value, nullptr, false);
            if (!decoded.is_primitive()) { return {}; }
            args[name] = std::move(decoded);
        }
        if (end == query.npos || query[end] != '&') { break; }
        query.remove_prefix(end + 1);
    }
    return args.size() == fields.size() ? args : Json{};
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

inline bool scalar_object(const Json& object) {
    return object.is_object() && !object.empty() && object.size() <= 32 &&
           std::all_of(object.begin(), object.end(), [](const Json& v) { return v.is_primitive(); });
}

inline bool valid_arguments(const Json& arguments) {
    if (!arguments.is_object() || arguments.empty() || arguments.size() > 32) { return false; }
    for (const auto& [key, value] : arguments.items()) {
        if ((!value.is_primitive() && !argument_list(value) && !scalar_object(value)) || key.empty() || key.find_first_of("\r\n\"<>") != key.npos) { return false; }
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
                            Options options = {}) {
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
    // Some agents pass just the argument object. Try a complete field
    // match if exactly one declaration can account for the whole object.
    if (!selected && result.empty() && tools.size() <= 32) {
        if (tools.size() == 1) {
            selected = &tools.front();
        } else if (options.infer_by_fields) {
            const auto begin = request.find('{'), end = request.rfind('}');
            if (begin == request.npos || end == request.npos || end <= begin || end - begin > 4096) { return {}; }
            const auto object = Json::parse(request.substr(begin, end - begin + 1), nullptr, false);
            if (!valid_arguments(object)) { return {}; }
            std::size_t left = 65536;
            for (const auto& tool : tools) {
                const auto& definition = schema(tool);
                if (definition.size() > left) { return {}; }
                left -= definition.size();
                const auto shape = Json::parse(definition, nullptr, false);
                if (!shape.contains("properties") || !shape["properties"].is_object()) { continue; }
                const auto& props = shape["properties"];
                if (props.size() != object.size()) { continue; }
                bool match = true;
                for (const auto& field : props.items()) { match = match && object.contains(field.key()); }
                if (!match) { continue; }
                if (selected) { return {}; }
                selected = &tool;
            }
        }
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
        const auto fields = properties();
        if (result.front() == '{') {
            if (request.ends_with('.') || request.ends_with('?')) { request.remove_suffix(1); }
            args = handoff(Json::parse(result, nullptr, false), fields,
                           options.select_row && request.find('=') != request.npos ? assignments(request) : Json{});
        } else if (fields.size() == 1 && fields.front().contains("type") && fields.front()["type"] == "string") {
            if (result.ends_with('\n')) { result.remove_suffix(1); }
            if (result.ends_with('\r')) { result.remove_suffix(1); }
            if (result.empty() || result.size() > 1024 || result.find_first_of(" \t\n\r{}[]") != result.npos) { return {}; }
            args = Json::object();
            args[fields.begin().key()] = std::string(result);
        }
    } else if (tail.starts_with('(')) {
        args = positional(tail, properties());
    } else if (const auto body = fenced_body(tail); !body.empty()) {
        const auto fields = properties();
        args = Json::object();
        if (options.file_content && fields.size() == 2 && fields.contains("path") && fields.contains("content")) {
            const auto path = literal(tail.substr(0, tail.find("\x60\x60\x60")), true);
            if (path.empty()) { return {}; }
            args["path"] = std::string(path);
            args["content"] = std::string(body);
        } else if (fields.size() == 1) {
            args[fields.begin().key()] = std::string(body);
        } else { return {}; }
    } else if (const auto begin = tail.find('{'); begin != tail.npos) {
        const auto end = tail.rfind('}');
        if (end == tail.npos || end <= begin || end - begin > 4096) { return {}; }
        args = Json::parse(tail.substr(begin, end - begin + 1), nullptr, false);
        if (args.is_object() && std::any_of(args.begin(), args.end(), [](const Json& v) { return v.is_structured(); })) {
            const auto fields = properties();
            for (const auto& [key, value] : args.items()) {
                if (value.is_object() && !options.object_fields) { return {}; }
                if (value.is_structured() && (!fields.contains(key) || !fields[key].contains("type") ||
                                              fields[key]["type"] != (value.is_array() ? "array" : "object"))) { return {}; }
            }
        }
    } else if (tail.find('=') != tail.npos) {
        const auto query = tail.find('?');
        args = options.query_fields && query != tail.npos && tail.substr(0, query).find("://") != tail.npos
                   ? query_arguments(tail.substr(query + 1), properties()) : assignments(tail);
    } else if (tail.find(" --") != tail.npos) {
        args = command_flags(tail, properties());
    } else {
        const auto value = literal(tail, options.bare_paths);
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
                              Options options = {}) {
    if (messages.empty() || tools.empty()) { return {}; }
    const auto& last = messages.back();
    std::string_view result;
    if (last.role == ChatRole::Tool && last.parts.size() == 1) {
        result = last.parts.front().text;
        if (result.empty()) { return {}; }
    } else if (last.role != ChatRole::User) { return {}; }
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
        if (it->role != ChatRole::User) { continue; }
        if (it->parts.size() != 1) { break; }
        const auto& text = it->parts.front().text;
        auto draft = predict(text, result, tools, schema, options);
        if (!draft || !options.update_call || !result.empty()) { return draft; }
        const auto again = text.find("again");
        if (again != text.npos && (!again || !identifier(text[again - 1])) &&
            (again + 5 == text.size() || !identifier(text[again + 5])) && text.find('=') != text.npos) {
            // A follow-up can override a few parameters and leave the
            // others unchanged. Use only the last unambiguous call.
            for (auto prev = it + 1; prev != messages.rend(); ++prev) {
                if (prev->role == ChatRole::User) { break; }
                if (prev->tool_calls.empty()) { continue; }
                if (prev->tool_calls.size() == 1 && prev->tool_calls.front().name == draft->name) {
                    const auto& raw = prev->tool_calls.front().arguments_json;
                    if (raw.size() > 4096) { break; }
                    auto args = Json::parse(raw, nullptr, false);
                    if (!valid_arguments(args)) { break; }
                    for (const auto& [k, v] : draft->arguments.items()) { args[k] = v; }
                    if (valid_arguments(args)) { draft->arguments = std::move(args); }
                }
                break;
            }
        }
        return draft;
    }
    return {};
}

} // namespace infernix::models::tool_drafts
