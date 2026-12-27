#include "launcher/args.h"
#include "launcher/util.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <iterator>
#include <stdexcept>

namespace infernix::launcher {
namespace {

bool is_flag_token(std::string_view token) {
    return token.size() > 2 && token.starts_with("--");
}

bool matches(std::string_view token, std::string_view flag) {
    return token == flag || (token.size() > flag.size() && token.starts_with(flag) &&
                             token[flag.size()] == '=');
}

bool next_is_value(const Args& args, std::size_t index, std::string_view flag,
                   const TakesValue& takes_value) {
    if (index + 1 >= args.size()) { return false; }
    if (takes_value) {
        if (const std::optional<bool> known = takes_value(flag)) { return *known; }
    }
    return !is_flag_token(args[index + 1]);
}

} // namespace

std::size_t find_flag(const Args& args, std::string_view flag) {
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (matches(args[i], flag)) { return i; }
    }
    return std::string::npos;
}

bool has_flag(const Args& args, std::string_view flag) {
    return find_flag(args, flag) != std::string::npos;
}

std::optional<std::string> flag_value(const Args& args, std::string_view flag) {
    // The last occurrence: infernix-serve (and the CLI) take a repeated option's last value.
    std::size_t index = std::string::npos;
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (matches(args[i], flag)) { index = i; }
    }
    if (index == std::string::npos) { return std::nullopt; }
    const std::string& token = args[index];
    if (token.size() > flag.size()) { return token.substr(flag.size() + 1); }
    if (index + 1 < args.size() && !is_flag_token(args[index + 1])) { return args[index + 1]; }
    return std::nullopt;
}

void set_flag(Args& args, std::string_view flag, std::string_view value) {
    const std::size_t index = find_flag(args, flag);
    if (index == std::string::npos) {
        args.emplace_back(flag);
        args.emplace_back(value);
        return;
    }
    // Keep the first occurrence's position (with its old value token, if separate); drop any later
    // duplicates. The flag takes a value, so a non-flag token right after a bare `--flag` is it.
    std::size_t after = index + 1;
    if (args[index] == flag && after < args.size() && !is_flag_token(args[after])) { ++after; }
    Args tail(args.begin() + static_cast<std::ptrdiff_t>(after), args.end());
    remove_flag(tail, flag, [](std::string_view) -> std::optional<bool> { return true; });
    args.resize(index);
    args.emplace_back(flag);
    args.emplace_back(value);
    args.insert(args.end(), tail.begin(), tail.end());
}

void set_switch(Args& args, std::string_view flag) {
    if (!has_flag(args, flag)) { args.emplace_back(flag); }
}

void complete_former_switches(Args& args, const TakesValue& takes_value) {
    struct FormerSwitch {
        std::string_view flag;
        std::string_view meant;
    };
    // --tolerant-tool-calls takes on|off since 2026-12-04 (1106e5970); NInfer's ninfer-serve and the Infernix releases
    // before it take it bare, meaning on.
    static constexpr FormerSwitch kFormer[] = {{"--tolerant-tool-calls", "on"}};
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto former = std::find_if(std::begin(kFormer), std::end(kFormer),
                                         [&](const FormerSwitch& entry) { return args[i] == entry.flag; });
        if (former != std::end(kFormer) && (i + 1 == args.size() || is_flag_token(args[i + 1]))) {
            args.insert(args.begin() + static_cast<std::ptrdiff_t>(i + 1), std::string(former->meant));
            ++i;
        } else if (is_flag_token(args[i]) && takes_value && takes_value(args[i]) == true) {
            ++i; // its value
        }
    }
}

void split_equals_forms(Args& args, const TakesValue& takes_value) {
    const auto takes = [&takes_value](std::string_view flag) { return takes_value ? takes_value(flag) : std::nullopt; };
    Args out;
    out.reserve(args.size());
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& token = args[i];
        const std::size_t equals = is_flag_token(token) ? token.find('=') : std::string::npos;
        if (equals == std::string::npos) {
            out.push_back(token);
            // Its value, whatever it looks like.
            if (is_flag_token(token) && i + 1 < args.size() && takes(token) == true) { out.push_back(args[++i]); }
        } else if (takes(std::string_view(token).substr(0, equals)) == false) {
            out.push_back(token);
        } else {
            out.push_back(token.substr(0, equals));
            out.push_back(token.substr(equals + 1));
        }
    }
    args = std::move(out);
}

void remove_flag(Args& args, std::string_view flag, const TakesValue& takes_value) {
    Args out;
    out.reserve(args.size());
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (!matches(args[i], flag)) {
            out.push_back(args[i]);
            continue;
        }
        if (args[i] == flag && next_is_value(args, i, flag, takes_value)) { ++i; }
    }
    args = std::move(out);
}

const std::vector<std::string_view>& managed_flags() {
    static const std::vector<std::string_view> kFlags = {
        "--host",          "--port",          "--model-id",    "--any-model-name",
        "--log-stats-panel", "--log-colours", "--config",      "--api-key",
        "--cors",          "--help",
    };
    return kFlags;
}

std::vector<std::string> strip_managed_flags(Args& args, const TakesValue& takes_value) {
    static const std::vector<std::string_view> kSwitches = {"--any-model-name", "--cors", "--help"};
    // One pass, left to right, so a value that looks like a flag (`--chat-template --host`) is read as the value of the
    // option before it and never as a managed flag.
    Args kept;
    kept.reserve(args.size());
    std::vector<bool> found(managed_flags().size(), false);
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& token = args[i];
        const std::string_view name = std::string_view(token).substr(0, token.find('='));
        const auto managed = std::find(managed_flags().begin(), managed_flags().end(), name);
        if (managed == managed_flags().end() || !is_flag_token(token)) {
            kept.push_back(token);
            // An ordinary option that takes a value owns the next token, whatever it looks like.
            if (is_flag_token(token) && token.find('=') == std::string::npos && i + 1 < args.size() && takes_value) {
                if (const std::optional<bool> takes = takes_value(token); takes && *takes) { kept.push_back(args[++i]); }
            }
            continue;
        }
        found[static_cast<std::size_t>(managed - managed_flags().begin())] = true;
        const bool is_switch = std::find(kSwitches.begin(), kSwitches.end(), *managed) != kSwitches.end();
        if (token.size() == managed->size() && !is_switch && i + 1 < args.size()) { ++i; } // its value
    }
    args = std::move(kept);
    std::vector<std::string> removed;
    for (std::size_t i = 0; i < found.size(); ++i) {
        if (found[i]) { removed.emplace_back(managed_flags()[i]); }
    }
    return removed;
}

bool context_auto(const Args& args) { return flag_value(args, "--max-context") == "auto"; }

std::uint64_t context_length(const Args& args) {
    constexpr std::uint64_t kServeDefault = 8192;
    const std::optional<std::string> value = flag_value(args, "--max-context");
    if (!value) { return kServeDefault; }
    if (*value == "auto") { return 0; }
    std::uint64_t parsed = 0;
    const auto [end, error] = std::from_chars(value->data(), value->data() + value->size(), parsed);
    if (error != std::errc{} || end != value->data() + value->size() || parsed == 0) {
        return kServeDefault;
    }
    return parsed;
}

std::string windows_quote(std::string_view arg) {
    if (!arg.empty() && arg.find_first_of(" \t\n\v\"") == std::string_view::npos) {
        return std::string(arg);
    }
    return windows_quoted(arg);
}

std::string windows_command_line(std::string_view program, const std::vector<std::string>& args) {
    std::string command = windows_quote(program);
    for (const std::string& arg : args) { command += " " + windows_quote(arg); }
    return command;
}

std::string cmd_batch_command_line(std::string_view cmd, std::string_view script) {
    return windows_quote(cmd) + " /d /s /c \"\"" + std::string(script) + "\"\"";
}

std::string batch_command_line(const std::vector<std::string>& argv) {
    constexpr std::string_view kMetacharacters = "&|<>^()";
    std::string out;
    bool quoted = false; // cmd's own quote state, which every " on the line toggles (an escaped one too)
    for (std::size_t i = 0; i < argv.size(); ++i) {
        if (i != 0) { out.push_back(' '); }
        const bool special = argv[i].find_first_of(kMetacharacters) != std::string::npos;
        for (const char c : special ? windows_quoted(argv[i]) : windows_quote(argv[i])) {
            if (c == '"') {
                quoted = !quoted;
            } else if (!quoted && kMetacharacters.find(c) != std::string_view::npos) {
                out.push_back('^');
            }
            out.push_back(c);
        }
    }
    return out;
}

std::vector<std::string> around_own_value(std::string_view name, std::string_view value) {
    const auto same = [&](std::string_view text) {
#ifdef _WIN32
        return iequals(text, name);
#else
        return text == name;
#endif
    };
    std::vector<std::string> parts(1);
    for (std::size_t i = 0; i < value.size(); ++i) {
        const std::size_t end = i + 1 + name.size();
        if (!name.empty() && value[i] == '%' && end < value.size() && value[end] == '%' && same(value.substr(i + 1, name.size()))) {
            parts.emplace_back();
            i = end;
        } else {
            parts.back().push_back(value[i]);
        }
    }
    return parts;
}

std::string cmd_set_command(std::string_view name, std::string_view value) {
    const std::string pair = std::string(name) + "=" + std::string(value);
    if (pair.find_first_of("\r\n") != std::string::npos) {
        throw std::invalid_argument("an environment variable with a line break cannot be written for cmd: " +
                                    std::string(name));
    }
    if (pair.find('"') == std::string::npos) { return "set \"" + pair + "\""; }
    if (around_own_value(name, value).size() > 1) {
        throw std::invalid_argument("a quotation mark beside %" + std::string(name) + "% cannot be written for cmd: " + std::string(name));
    }
    std::string out = "set ";
    for (const char c : "\"" + pair + "\"") {
        if (std::string_view("\"&|<>^()").find(c) != std::string_view::npos) { out.push_back('^'); }
        out.push_back(c);
    }
    return out;
}

std::string runnable_command_line(const std::vector<std::pair<std::string, std::string>>& env,
                                  const std::vector<std::string>& argv) {
    std::string out;
    for (const auto& [name, value] : env) {
#ifdef _WIN32
        out += cmd_set_command(name, value) + " && ";
#else
        out += name + "=";
        const std::vector<std::string> parts = around_own_value(name, value);
        for (std::size_t i = 0; i < parts.size(); ++i) {
            if (i != 0) { out += "\"$" + name + "\""; }
            if (!parts[i].empty() || parts.size() == 1) { out += shell_quote(parts[i]); }
        }
        out += " ";
#endif
    }
#ifdef _WIN32
    out += batch_command_line(argv);
#else
    out += command_line_for_display(argv);
#endif
    return out;
}

std::string windows_quoted(std::string_view arg) {
    std::string out = "\"";
    std::size_t backslashes = 0;
    for (const char c : arg) {
        if (c == '\\') {
            ++backslashes;
            continue;
        }
        if (c == '"') {
            out.append(backslashes * 2 + 1, '\\');
        } else {
            out.append(backslashes, '\\');
        }
        backslashes = 0;
        out.push_back(c);
    }
    out.append(backslashes * 2, '\\');
    out.push_back('"');
    return out;
}

std::string shell_quote(std::string_view arg) {
#ifdef _WIN32
    return windows_quote(arg);
#else
    if (!arg.empty() &&
        arg.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_./=:,+@%") ==
            std::string_view::npos) {
        return std::string(arg);
    }
    std::string out = "'";
    for (const char c : arg) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out.push_back(c);
        }
    }
    out.push_back('\'');
    return out;
#endif
}

std::string command_line_for_display(const std::vector<std::string>& argv) {
    std::string out;
    for (const std::string& arg : argv) {
        if (!out.empty()) { out.push_back(' '); }
        out += shell_quote(arg);
    }
    return out;
}

} // namespace infernix::launcher
