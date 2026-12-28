#include "launcher/launch_script.h"

#include "launcher/util.h"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <filesystem>
#include <map>
#include <regex>
#include <set>
#include <utility>

namespace infernix::launcher {
namespace {

// A word of a command line. `op` marks a shell operator (a pipe, a command separator, a redirection) that
// stood unquoted; a quoted or escaped `|` or `>` is data, an ordinary word.
struct Token {
    std::string text;
    bool op = false;
};

// The file name of a command token or path, lower case.
std::string file_name_of(std::string_view token) {
    std::string name = lower(token);
    const std::size_t slash = name.find_last_of("/\\");
    if (slash != std::string::npos) { name.erase(0, slash + 1); }
    return name;
}

bool server_executable(std::string_view token, std::string_view server_name) {
    const std::string name = file_name_of(token);
    return name == "infernix-serve" || name == "infernix-serve.exe" || name == "ninfer-serve" ||
           name == "ninfer-serve.exe" || (!server_name.empty() && name == file_name_of(server_name));
}

// A redirection operator: it ends the command's arguments, and the word after it is a file name.
bool redirection(std::string_view op) { return op.find_first_of("<>") != std::string_view::npos; }

// The simple commands of a line: the words between the unquoted separators (| || & && ; |&), each cut
// at its first redirection.
std::vector<std::vector<std::string>> split_commands(const std::vector<Token>& tokens) {
    std::vector<std::vector<std::string>> commands;
    std::vector<std::string> current;
    bool cut = false;
    for (const Token& token : tokens) {
        if (!token.op) {
            if (!cut) { current.push_back(token.text); }
        } else if (redirection(token.text)) {
            cut = true;
        } else {
            if (!current.empty()) { commands.push_back(std::move(current)); }
            current.clear();
            cut = false;
        }
    }
    if (!current.empty()) { commands.push_back(std::move(current)); }
    return commands;
}

std::vector<std::string> split_lines(std::string_view text) {
    std::vector<std::string> lines;
    std::string line;
    for (const char c : text) {
        if (c == '\n') {
            lines.push_back(line);
            line.clear();
        } else if (c != '\r') {
            line.push_back(c);
        }
    }
    lines.push_back(line);
    return lines;
}

std::string_view without_bom(std::string_view text) {
    if (text.starts_with("\xEF\xBB\xBF")) { text.remove_prefix(3); }
    return text;
}

bool variable_name(std::string_view name) {
    if (name.empty() || std::isdigit(static_cast<unsigned char>(name[0]))) { return false; }
    return std::all_of(name.begin(), name.end(),
                       [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; });
}

// A name between two percent signs that can be a variable's, ProgramFiles(x86) among them, and not the text between two
// literal ones ("50% done, 60%").
bool cmd_name(std::string_view name) {
    return !name.empty() && !std::isdigit(static_cast<unsigned char>(name[0])) &&
           std::all_of(name.begin(), name.end(), [](char c) {
               return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '(' || c == ')';
           });
}

// Where a script's commands run: the folder of its last `cd` or `pushd` (ScriptCommand::folder).
struct ScriptFolder {
    std::string path;
    bool unknown = false;

    void change(const std::string& target, bool script_relative) {
        const std::filesystem::path to = utf8_path(target);
        // A name still to be expanded ($(dirname "$0"), %CD%) is one only the running script knows.
        const bool plain = !script_relative && !target.empty() && target.find_first_of("$`%") == std::string::npos;
        if (plain && to.is_absolute()) {
            path    = path_utf8(to.lexically_normal());
            unknown = false;
        } else if (plain && !path.empty()) {
            path = path_utf8((utf8_path(path) / to).lexically_normal());
        } else {
            path.clear();
            unknown = true;
        }
    }
};

// Whether a word stands for the script's own arguments: %1, %*, %~f1 in a batch file; $1, $@, $*, ${1}, ${@} in a shell.
bool script_argument(std::string_view word, bool cmd) {
    if (cmd) {
        if (word == "%*") { return true; }
        if (word.size() < 2 || word[0] != '%' || !std::isdigit(static_cast<unsigned char>(word.back()))) { return false; }
        const std::string_view between = word.substr(1, word.size() - 2);
        return between.empty() || (between[0] == '~' && std::all_of(between.begin() + 1, between.end(), [](char c) {
                                       return std::isalpha(static_cast<unsigned char>(c)) != 0;
                                   }));
    }
    if (!word.starts_with("$")) { return false; }
    word = word.starts_with("${") && word.ends_with("}") ? word.substr(2, word.size() - 3) : word.substr(1);
    return word == "@" || word == "*" || (word.size() == 1 && std::isdigit(static_cast<unsigned char>(word[0])));
}

// The command's words without those that stand for the script's own arguments; an option such a word is the value of goes
// with it. `dropped` lists what went, as written.
std::vector<std::string> without_script_arguments(std::vector<std::string> words, bool cmd, const TakesValue& takes_value,
                                                  std::vector<std::string>& dropped) {
    std::vector<std::string> kept;
    for (std::string& word : words) {
        if (!script_argument(word, cmd)) {
            kept.push_back(std::move(word));
            continue;
        }
        if (!kept.empty() && kept.back().starts_with("--") && takes_value && takes_value(kept.back()) == true) {
            dropped.push_back(kept.back() + " " + word);
            kept.pop_back();
        } else {
            dropped.push_back(std::move(word));
        }
    }
    return kept;
}

// --- Windows batch ---------------------------------------------------------------------------

// Names the shell provides itself, set in no environment block: what stands for them stays as written.
bool shell_provides(std::string_view name, bool cmd) {
    static constexpr std::string_view kCmd[] = {"cd", "date", "time", "random", "errorlevel", "cmdextversion",
                                                "cmdcmdline", "highestnumanodenumber"};
    static constexpr std::string_view kSh[]  = {"PWD",  "OLDPWD", "HOME",   "USER",    "UID",  "PPID",
                                                "BASH", "RANDOM", "LINENO", "SECONDS", "HOSTNAME"};
    if (cmd) { return std::find(std::begin(kCmd), std::end(kCmd), lower(name)) != std::end(kCmd); }
    return std::find(std::begin(kSh), std::end(kSh), name) != std::end(kSh);
}

// %NAME% from the variables the script set; %% a literal percent sign; %~dp0 (the script's folder)
// dropped, leaving a path relative to it (`relative` says so). A name set nowhere is nothing, noted in `unset`; without
// `unset`, and for anything else, the text stays. One pass: what a variable or %% yields is not expanded again.
// A variable whose value was built from %~dp0 (`relative_vars`, lower-case names) carries that provenance to what uses it.
// A name the script did not set is looked up in `inherited`: `outside` says that one was found there, now or for a variable
// used here (`outside_vars`).
// %NAME:~start,length% and %NAME:old=new%: the part or the change of the value that cmd makes; nullopt for another ending.
std::optional<std::string> cmd_modified(const std::string& value, std::string_view modifier) {
    if (modifier.starts_with("~")) {
        const auto number = [](std::string_view text) -> std::optional<long long> {
            text = std::string_view(text).substr(std::min(text.find_first_not_of(' '), text.size()));
            long long parsed  = 0;
            const auto result = std::from_chars(text.data(), text.data() + text.size(), parsed);
            if (result.ec != std::errc() || result.ptr != text.data() + text.size()) { return std::nullopt; }
            return parsed;
        };
        const std::string_view range = modifier.substr(1);
        const std::size_t comma      = range.find(',');
        const auto size              = static_cast<long long>(value.size());
        const std::optional<long long> from = comma == 0 ? 0 : number(range.substr(0, comma));
        if (!from) { return std::nullopt; }
        const long long begin = std::clamp(*from < 0 ? size + *from : *from, 0LL, size);
        long long end         = size;
        if (comma != std::string_view::npos) {
            const std::optional<long long> count = number(range.substr(comma + 1));
            if (!count) { return std::nullopt; }
            end = std::clamp(*count < 0 ? size + *count : begin + *count, 0LL, size);
        }
        return end > begin ? value.substr(static_cast<std::size_t>(begin), static_cast<std::size_t>(end - begin)) : std::string();
    }
    const std::size_t equals = modifier.find('=');
    if (equals == std::string_view::npos || equals == 0) { return std::nullopt; }
    std::string old         = lower(modifier.substr(0, equals));
    const std::string fresh(modifier.substr(equals + 1));
    const std::string searched = lower(value);
    if (old.starts_with("*")) { // everything up to and with the first match
        old.erase(0, 1);
        const std::size_t at = old.empty() ? std::string::npos : searched.find(old);
        return at == std::string::npos ? value : fresh + value.substr(at + old.size());
    }
    std::string out;
    std::size_t from = 0;
    for (std::size_t at = searched.find(old); at != std::string::npos; at = searched.find(old, from)) {
        out += value.substr(from, at - from) + fresh;
        from = at + old.size();
    }
    return out + value.substr(from);
}

// `mark`: %, or ! for the names that delayed expansion reads (setlocal enabledelayedexpansion).
std::string expand_cmd(std::string_view line, const std::map<std::string, std::string>& vars,
                       const std::set<std::string>& relative_vars, bool& relative, const EnvLookup& inherited,
                       const std::set<std::string>& outside_vars, bool& outside, std::set<std::string>* unset, char mark = '%') {
    std::string out;
    for (std::size_t i = 0; i < line.size(); ++i) {
        if (line[i] != mark) {
            out.push_back(line[i]);
            continue;
        }
        if (mark == '%' && line.substr(i, 2) == "%%") {
            out.push_back('%');
            ++i;
            continue;
        }
        if (mark == '%' && line.substr(i, 5) == "%~dp0") {
            i += 4;
            relative = true;
            continue;
        }
        const std::size_t end = line.find(mark, i + 1);
        if (end == std::string_view::npos) {
            out.push_back(mark);
            continue;
        }
        const std::string_view whole   = line.substr(i + 1, end - i - 1);
        const std::size_t colon        = whole.find(':');
        const std::string_view written = whole.substr(0, colon);
        const std::string name         = lower(written);
        // The value, or what its ending makes of it; nullopt: the text is no name with an ending cmd knows.
        const auto changed = [&](const std::string& value) {
            return colon == std::string_view::npos ? std::optional(value) : cmd_modified(value, whole.substr(colon + 1));
        };
        std::optional<std::string> value;
        if (const auto it = vars.find(name); it != vars.end()) {
            if (value = changed(it->second)) {
                if (relative_vars.contains(name)) { relative = true; }
                if (outside_vars.contains(name)) { outside = true; }
            }
        } else if (const std::optional<std::string> held = inherited && cmd_name(name) ? inherited(name) : std::nullopt) {
            if (value = changed(*held)) { outside = true; }
        } else if (colon == std::string_view::npos && unset != nullptr && inherited && cmd_name(name) && !shell_provides(name, true)) {
            unset->emplace(written);
            value.emplace();
        }
        if (value) {
            out += *value;
            i = end;
        } else {
            out.push_back(mark);
        }
    }
    return out;
}

// The parts of a batch line between its unquoted, unescaped command separators (& && | ||), as written (cmd's quoting:
// every " toggles, and a ^ outside quotes escapes the next character).
std::vector<std::string> split_cmd_segments(std::string_view line) {
    std::vector<std::string> parts;
    std::string current;
    bool quoted = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (c == '"') {
            quoted = !quoted;
        } else if (!quoted && c == '^' && i + 1 < line.size()) {
            current.push_back(c);
            current.push_back(line[++i]);
            continue;
        } else if (!quoted && (c == '&' || c == '|')) {
            parts.push_back(std::move(current));
            current.clear();
            continue;
        }
        current.push_back(c);
    }
    parts.push_back(std::move(current));
    return parts;
}

// Whether a batch line (trailing blanks removed) ends in a line continuation: a ^ outside quotes that escapes nothing
// else, so a pair of carets (a literal caret) does not continue the line.
bool cmd_continues(std::string_view line) {
    bool quoted = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        if (line[i] == '"') {
            quoted = !quoted;
        } else if (!quoted && line[i] == '^') {
            if (i + 1 == line.size()) { return true; }
            ++i;
        }
    }
    return false;
}

// A batch line without the carets cmd takes out: each ^ outside its quotes, which every " toggles, leaves the character
// after it as it is. `escaped`, when given, says which characters of the result a caret stood before.
std::string unescape_cmd(std::string_view batch_line, std::vector<bool>* escaped = nullptr) {
    std::string line;
    bool quoted = false;
    for (std::size_t i = 0; i < batch_line.size(); ++i) {
        const char c = batch_line[i];
        const bool caret = !quoted && c == '^' && i + 1 < batch_line.size();
        if (caret) { ++i; }
        if (!caret && c == '"') { quoted = !quoted; }
        line.push_back(batch_line[i]);
        if (escaped != nullptr) { escaped->push_back(caret); }
    }
    return line;
}

// cmd's pass first: a ^ outside cmd's quotes, which every " toggles, escapes the next character, and
// an unquoted, unescaped & | < > is an operator; then CommandLineToArgvW's rules on what the program
// receives. Operators split words without spaces (`model.ninfer&pause`) and stay marked as such.
std::vector<Token> tokenize_cmd(std::string_view batch_line) {
    std::vector<bool> escaped;
    const std::string line = unescape_cmd(batch_line, &escaped);
    std::vector<bool> meta(line.size(), false); // line[i] is an unquoted, unescaped operator character
    bool cmd_quoted = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (escaped[i]) { continue; }
        if (c == '"') { cmd_quoted = !cmd_quoted; }
        meta[i] = !cmd_quoted && (c == '&' || c == '|' || c == '<' || c == '>');
    }
    std::vector<Token> tokens;
    std::string token;
    bool in_token = false, quoted = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (meta[i]) {
            // `2>nul`: the handle number belongs to the redirection.
            if (in_token && (c == '<' || c == '>') && token.size() == 1 && std::isdigit(static_cast<unsigned char>(token[0]))) {
                token.clear();
            } else if (in_token) {
                tokens.push_back({std::move(token), false});
                token.clear();
            }
            in_token = quoted = false;
            std::string op(1, c);
            while (i + 1 < line.size() && meta[i + 1]) { op.push_back(line[++i]); }
            tokens.push_back({std::move(op), true});
            continue;
        }
        if (c == '\\') {
            std::size_t slashes = 0;
            while (i < line.size() && line[i] == '\\') {
                ++slashes;
                ++i;
            }
            if (i < line.size() && line[i] == '"') {
                token.append(slashes / 2, '\\');
                if (slashes % 2 == 1) {
                    token.push_back('"');
                } else {
                    quoted = !quoted;
                }
            } else {
                token.append(slashes, '\\');
                --i;
            }
            in_token = true;
            continue;
        }
        if (c == '"') {
            if (quoted && i + 1 < line.size() && line[i + 1] == '"') {
                token.push_back('"');
                ++i;
            } else {
                quoted = !quoted;
            }
            in_token = true;
            continue;
        }
        if (!quoted && (c == ' ' || c == '\t')) {
            if (in_token) { tokens.push_back({std::move(token), false}); }
            token.clear();
            in_token = false;
            continue;
        }
        token.push_back(c);
        in_token = true;
    }
    if (in_token) { tokens.push_back({std::move(token), false}); }
    return tokens;
}

// The command a batch simple command runs, past `call`, `start [title] [/switches]` and `cmd /c`:
// the index of its executable word, or npos when it runs something else.
std::size_t cmd_command_position(const std::vector<std::string>& words, std::string_view server_name) {
    std::size_t at = 0;
    while (at < words.size()) {
        const std::string word = lower(words[at]);
        if (word == "call" || word == "cmd") {
            ++at;
            while (word == "cmd" && at < words.size() && words[at].starts_with("/")) { ++at; }
        } else if (word == "start") {
            ++at;
            for (bool title = true; at < words.size();) {
                if (words[at].starts_with("/")) {
                    const std::string flag = lower(words[at]);
                    ++at;
                    if (flag == "/d" && at < words.size()) { ++at; }
                } else if (title && !server_executable(words[at], server_name)) {
                    title = false;
                    ++at;
                } else {
                    break;
                }
            }
        } else {
            break;
        }
    }
    return at < words.size() && server_executable(words[at], server_name) ? at : std::string::npos;
}

// --- POSIX shell -----------------------------------------------------------------------------

// The variables a shell line can use: the script's, then the environment it would be started in. A value taken from the
// latter marks the word it is part of (tokenize_sh).
struct ShNames {
    const std::map<std::string, std::string>& vars;
    const EnvLookup& inherited;
    const std::set<std::string>& outside; // the script's variables whose value took in one of the environment's
    std::set<std::string>& unset;         // the names found set nowhere
};

// At a '$': ${NAME}, $NAME, ${NAME-word} or ${NAME:-word}. A name set nowhere is nothing, as the shell has it (noted in
// `names.unset`). Anything else stays as written ("$", `known` false): a special parameter, a substitution, a name the
// shell provides itself, and every unset name when there is no environment to ask.
std::string expand_sh_name(std::string_view text, std::size_t& i, const ShNames& names, bool& known, bool& outside) {
    known = false;
    const auto value_of = [&](const std::string& name) -> std::optional<std::string> {
        if (const auto it = names.vars.find(name); it != names.vars.end()) {
            if (names.outside.contains(name)) { outside = true; }
            return it->second;
        }
        std::optional<std::string> value = names.inherited && variable_name(name) ? names.inherited(name) : std::nullopt;
        if (value) { outside = true; }
        return value;
    };
    const auto name_end = [&](std::size_t at) {
        while (at < text.size() && (std::isalnum(static_cast<unsigned char>(text[at])) || text[at] == '_')) { ++at; }
        return at;
    };
    const std::size_t start = i + 1;
    const bool braced       = start < text.size() && text[start] == '{';
    const std::size_t from  = braced ? start + 1 : start;
    const std::size_t end   = name_end(from);
    const std::string name(text.substr(from, end - from));
    if (!variable_name(name)) { return "$"; }
    std::size_t close = end; // the last character of the expansion
    std::optional<std::string_view> word;
    bool empty_too = false; // ${NAME:-word}: the word for an empty value as well
    if (braced) {
        for (int depth = 1; close < text.size(); ++close) {
            if (text[close] == '{') {
                ++depth;
            } else if (text[close] == '}' && --depth == 0) {
                break;
            }
        }
        if (close >= text.size()) { return "$"; }
        std::string_view rest = text.substr(end, close - end);
        if (!rest.empty()) {
            empty_too = rest.starts_with(":-");
            if (!empty_too && !rest.starts_with("-")) { return "$"; }
            word = rest.substr(empty_too ? 2 : 1);
        }
    } else {
        close = end - 1;
    }
    std::optional<std::string> value = value_of(name);
    if (word && (!value || (empty_too && value->empty()))) {
        std::string out;
        for (std::size_t at = 0; at < word->size(); ++at) {
            const char c = (*word)[at];
            if (c == '$') {
                bool word_known = false;
                out += expand_sh_name(*word, at, names, word_known, outside);
            } else if (c != '"' && c != '\'') {
                out.push_back(c);
            }
        }
        value = std::move(out);
    }
    if (!value) {
        if (!names.inherited || shell_provides(name, false)) { return "$"; }
        names.unset.insert(name);
        value.emplace();
    }
    i     = close;
    known = true;
    return *std::move(value);
}

bool assignment(std::string_view token, std::string& name, std::string& value) {
    const std::size_t equals = token.find('=');
    if (equals == std::string_view::npos || !variable_name(token.substr(0, equals))) { return false; }
    name  = std::string(token.substr(0, equals));
    value = std::string(token.substr(equals + 1));
    return true;
}

// Words as the shell makes them: quotes removed, `$VAR` expanded (an unquoted expansion splits into
// fields at whitespace, except in an assignment's value), and the unquoted operators | & ; < > marked.
// `outside` names the variables assigned a value that took one from the environment.
std::vector<Token> tokenize_sh(std::string_view line, const ShNames& names, std::set<std::string>& outside_names) {
    std::vector<Token> tokens;
    std::string token;
    bool in_token = false, outside = false;
    const auto flush = [&] {
        std::string name, value;
        if (in_token && outside && assignment(token, name, value)) { outside_names.insert(name); }
        if (in_token) { tokens.push_back({std::move(token), false}); }
        token.clear();
        in_token = outside = false;
    };
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (c == '#' && !in_token) { break; }
        if (c == ' ' || c == '\t') {
            flush();
            continue;
        }
        if (std::string_view("|&;<>").find(c) != std::string_view::npos) {
            if (in_token && (c == '<' || c == '>') && token.size() == 1 && std::isdigit(static_cast<unsigned char>(token[0]))) {
                token.clear(); // `2>log`: the descriptor belongs to the redirection
                in_token = false;
            } else {
                flush();
            }
            std::string op(1, c);
            while (i + 1 < line.size() && std::string_view("|&;<>").find(line[i + 1]) != std::string_view::npos) {
                op.push_back(line[++i]);
            }
            tokens.push_back({std::move(op), true});
            continue;
        }
        if (c == '\'') {
            const std::size_t end = line.find('\'', i + 1);
            token += line.substr(i + 1, end == std::string_view::npos ? std::string_view::npos : end - i - 1);
            i        = end == std::string_view::npos ? line.size() : end;
            in_token = true;
        } else if (c == '"') {
            in_token = true;
            for (++i; i < line.size() && line[i] != '"'; ++i) {
                if (line[i] == '\\' && i + 1 < line.size() && std::string_view("\"\\$`").find(line[i + 1]) != std::string_view::npos) {
                    token.push_back(line[++i]);
                } else if (line[i] == '$') {
                    bool known = false;
                    token += expand_sh_name(line, i, names, known, outside);
                } else {
                    token.push_back(line[i]);
                }
            }
        } else if (c == '\\' && i + 1 < line.size()) {
            token.push_back(line[++i]);
            in_token = true;
        } else if (c == '$') {
            bool known              = false;
            const std::string value = expand_sh_name(line, i, names, known, outside);
            std::string name, ignored;
            if (!known || assignment(token + "x", name, ignored)) {
                token += value;
                in_token = true;
            } else {
                for (const char v : value) {
                    if (v == ' ' || v == '\t' || v == '\n') {
                        flush();
                    } else {
                        token.push_back(v);
                        in_token = true;
                    }
                }
            }
        } else {
            token.push_back(c);
            in_token = true;
        }
    }
    flush();
    return tokens;
}

// Whether the (joined so far) physical line ends in a line continuation: an unescaped backslash outside
// single quotes and outside a comment (a comment ends at its line; a backslash there continues nothing).
bool sh_continues(std::string_view text) {
    bool single = false, dbl = false;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (single) {
            single = c != '\'';
        } else if (c == '\\') {
            if (i + 1 == text.size()) { return true; }
            ++i;
        } else if (dbl) {
            dbl = c != '"';
        } else if (c == '\'') {
            single = true;
        } else if (c == '"') {
            dbl = true;
        } else if (c == '#' && (i == 0 || std::string_view(" \t;&|").find(text[i - 1]) != std::string_view::npos)) {
            return false;
        }
    }
    return false;
}

void set_env(EnvVars& env, const std::string& name, const std::string& value, bool fold_case) {
    const auto it = std::find_if(env.begin(), env.end(), [&](const auto& entry) {
        return fold_case ? iequals(entry.first, name) : entry.first == name;
    });
    if (it != env.end()) {
        it->second = value;
    } else {
        env.emplace_back(name, value);
    }
}

void unset_env(EnvVars& env, const std::string& name, bool fold_case) {
    std::erase_if(env, [&](const auto& entry) { return fold_case ? iequals(entry.first, name) : entry.first == name; });
}

// What a POSIX script has set so far: the shell's variables, and which of them are exported (the
// environment of the commands that follow).
struct ShState {
    std::map<std::string, std::string> vars;
    std::set<std::string> exported;
    EnvVars env; // the exported variables that have a value, in the order set
    ScriptFolder folder;
    std::set<std::string> outside; // variables whose value took in one of the environment's
    std::set<std::string> unset;   // names a variable or a command used that were set nowhere
};

void assign_sh(ShState& state, const std::string& name, const std::string& value, bool export_it) {
    state.vars[name] = value;
    if (export_it) { state.exported.insert(name); }
    if (state.exported.contains(name)) { set_env(state.env, name, value, false); }
}

// The command's arguments after the executable: the artifact (the first positional) and the rest.
ScriptCommand make_command(std::string executable, std::vector<std::string> tokens, EnvVars env,
                           const TakesValue& takes_value) {
    ScriptCommand command;
    command.executable = std::move(executable);
    command.env        = std::move(env);
    std::size_t artifact = std::string::npos;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const std::string& token = tokens[i];
        if (!token.starts_with("-")) {
            artifact = i;
            break;
        }
        if (token.find('=') != std::string::npos) { continue; }
        const std::optional<bool> takes = takes_value ? takes_value(token) : std::nullopt;
        if (takes.value_or(i + 1 < tokens.size() && !tokens[i + 1].starts_with("-") && i != 0)) { ++i; }
    }
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (i == artifact) {
            command.artifact = tokens[i];
        } else {
            command.args.push_back(tokens[i]);
        }
    }
    return command;
}

// The variables of `command` that took in the computer's own value of the same name, once, name it from here on: kept as text,
// the value of the day of the import would stand for it on every later one.
void follow_computer(ScriptCommand& command, const EnvLookup& inherited) {
    std::erase_if(command.inherited, [&](const std::string& variable) {
        const auto entry = std::find_if(command.env.begin(), command.env.end(), [&](const auto& pair) { return pair.first == variable; });
        const std::optional<std::string> own = inherited(variable);
        if (entry == command.env.end() || !own || own->empty()) { return false; }
        std::string& value   = entry->second;
        const std::size_t at = value.find(*own);
        if (at == std::string::npos || value.find(*own, at + 1) != std::string::npos) { return false; }
        value.replace(at, own->size(), "%" + variable + "%");
        command.follows.push_back(variable);
        return true;
    });
}

std::string posix_quote(std::string_view arg) {
    if (!arg.empty() && std::all_of(arg.begin(), arg.end(), [](char c) {
            return std::isalnum(static_cast<unsigned char>(c)) || std::string_view("-_./:=,+@%").find(c) != std::string_view::npos;
        })) {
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
    return out + "'";
}

// One simple command of a POSIX script: a variable declaration, an unset, an assignment, or a command
// (after its assignments and `exec`-like wrappers) that is the server.
void sh_command(const std::vector<std::string>& words, ShState& state, const TakesValue& takes_value,
                std::string_view server_name, std::vector<ScriptCommand>& commands) {
    const std::string& head = words[0];
    if (head == "cd" || head == "pushd" || head == "popd") {
        std::size_t at = 1;
        while (at < words.size() && words[at].starts_with("-") && words[at].size() > 1) { ++at; } // cd -P, cd --
        state.folder.change(at < words.size() && head != "popd" ? words[at] : std::string(), false);
        return;
    }
    if (head == "unset") {
        for (std::size_t i = 1; i < words.size(); ++i) {
            if (words[i].starts_with("-")) { continue; }
            state.vars.erase(words[i]);
            state.exported.erase(words[i]);
            unset_env(state.env, words[i], false);
        }
        return;
    }
    if (head == "export" || head == "declare" || head == "typeset" || head == "local" || head == "readonly") {
        bool export_it = head == "export";
        for (std::size_t i = 1; i < words.size(); ++i) {
            std::string name, value;
            if (assignment(words[i], name, value)) {
                assign_sh(state, name, value, export_it);
            } else if (words[i].starts_with("-")) {
                if (head != "export" && words[i].find('x') != std::string::npos) { export_it = true; }
            } else if (variable_name(words[i]) && export_it) {
                state.exported.insert(words[i]);
                if (const auto it = state.vars.find(words[i]); it != state.vars.end()) {
                    set_env(state.env, words[i], it->second, false);
                }
            }
        }
        return;
    }
    // VAR=value words, then the command.
    std::size_t at = 0;
    std::vector<std::pair<std::string, std::string>> prefix;
    std::string name, value;
    while (at < words.size() && assignment(words[at], name, value)) {
        prefix.emplace_back(name, value);
        ++at;
    }
    if (at == words.size()) { // only assignments: shell variables from here on, exported when they were
        for (const auto& [prefix_name, prefix_value] : prefix) { assign_sh(state, prefix_name, prefix_value, false); }
        return;
    }
    EnvVars command_env = state.env;
    for (const auto& [prefix_name, prefix_value] : prefix) { set_env(command_env, prefix_name, prefix_value, false); }
    while (at < words.size()) {
        const std::string& word = words[at];
        if (word == "exec" || word == "command" || word == "nohup" || word == "time" || word == "sudo" || word == "env") {
            ++at;
            while (word == "env" && at < words.size() && assignment(words[at], name, value)) {
                set_env(command_env, name, value, false);
                ++at;
            }
        } else {
            break;
        }
    }
    if (at >= words.size() || !server_executable(words[at], server_name)) { return; }
    std::vector<std::string> dropped;
    std::vector<std::string> own = without_script_arguments(
        std::vector<std::string>(words.begin() + static_cast<std::ptrdiff_t>(at) + 1, words.end()), false, takes_value, dropped);
    ScriptCommand command  = make_command(words[at], std::move(own), std::move(command_env), takes_value);
    command.dropped        = std::move(dropped);
    command.folder         = state.folder.path;
    command.folder_unknown = state.folder.unknown;
    command.unset.assign(state.unset.begin(), state.unset.end());
    for (const auto& [variable, ignored] : command.env) {
        if (state.outside.contains(variable)) { command.inherited.push_back(variable); }
    }
    commands.push_back(std::move(command));
}

bool used_line(const std::vector<std::vector<std::string>>& commands, std::string_view server_name) {
    return std::any_of(commands.begin(), commands.end(), [&](const std::vector<std::string>& words) {
        const std::string& head = words[0];
        std::string name, value;
        return assignment(head, name, value) || head == "export" || head == "declare" || head == "typeset" ||
               head == "local" || head == "readonly" || head == "cd" || head == "pushd" ||
               std::any_of(words.begin(), words.end(),
                           [&](const std::string& word) { return server_executable(word, server_name); });
    });
}

} // namespace

// PowerShell: a backtick that continues a line, an environment variable of its form, or the call operator before a quoted program.
static bool is_powershell(std::string_view text) {
    static const std::regex marks(R"([ \t]`[ \t]*\r?\n|(^|\n)[ \t]*\$env:[A-Za-z_]|(^|\n)[ \t]*&[ \t]*["'$])", std::regex::icase);
    return std::regex_search(text.begin(), text.end(), marks);
}

// A PowerShell command as the batch file it corresponds to: continued lines joined, `$env:NAME = "value"` as `set`, the call operator left
// out, single quotes as double ones, and comments dropped.
static std::string powershell_as_batch(std::string_view text) {
    std::string joined;
    for (std::string line : split_lines(text)) {
        while (!line.empty() && (line.back() == ' ' || line.back() == '\t' || line.back() == '\r')) { line.pop_back(); }
        if (!line.empty() && line.back() == '`') {
            line.back() = ' ';
            joined += line;
        } else {
            joined += line + "\n";
        }
    }
    std::string out;
    for (const std::string& line : split_lines(joined)) {
        std::string body(trim(line));
        if (body.starts_with("#")) { continue; }
        static const std::regex variable(R"(\$env:([A-Za-z_][A-Za-z0-9_]*)[ \t]*=[ \t]*(.*))", std::regex::icase);
        std::smatch match;
        if (std::regex_match(body, match, variable)) {
            std::string value = match[2].str();
            if (value.size() >= 2 && (value.front() == '"' || value.front() == '\'') && value.back() == value.front()) {
                value = value.substr(1, value.size() - 2);
            }
            out += "set \"" + match[1].str() + "=" + value + "\"\n";
            continue;
        }
        if (body.starts_with("&")) { body = std::string(trim(body.substr(1))); }
        std::string line_out;
        bool quoted = false, literal = false; // in double quotes, where an apostrophe is a letter; in single ones, where all but it are
        const auto before_quote = [&] {       // backslashes that stand before a quote are data: cmd reads two as one there
            const std::size_t last = line_out.find_last_not_of('\\');
            line_out.append(line_out.size() - (last == std::string::npos ? 0 : last + 1), '\\');
        };
        for (std::size_t i = 0; i < body.size(); ++i) {
            const char c = body[i];
            if (literal && c == '\'' && i + 1 < body.size() && body[i + 1] == '\'') {
                line_out += c; // two are one apostrophe
                ++i;
            } else if (literal && (c == '\'' || c == '"')) {
                before_quote();
                line_out += c == '"' ? "\\\"" : "\"";
                literal = c == '"';
            } else if (c == '\'' && !quoted && !literal) {
                line_out += '"';
                literal = true;
            } else {
                if (c == '"') { quoted = !quoted; }
                line_out += c;
            }
        }
        out += line_out + "\n";
    }
    return out;
}

ScriptShell script_shell(std::string_view text, std::string_view file_name) {
    const std::string name = lower(file_name);
    if (name.ends_with(".ps1") || (name.empty() && is_powershell(text))) { return ScriptShell::Cmd; } // read as one (powershell_as_batch)
    if (name.ends_with(".bat") || name.ends_with(".cmd")) { return ScriptShell::Cmd; }
    if (name.ends_with(".sh") || name.ends_with(".bash")) { return ScriptShell::Sh; }
    const std::string lowered = lower(without_bom(text));
    if (lowered.starts_with("#!") || lowered.find("\nexport ") != std::string::npos || lowered.starts_with("export ")) {
        return ScriptShell::Sh;
    }
    if (lowered.find("@echo off") != std::string::npos) { return ScriptShell::Cmd; }
    // A shell's line continuation (Git Bash, with a drive path in quotes or infernix-serve.exe as well, and after a
    // `set -e`), which cmd does not join.
    static const std::regex continued(R"([ \t]\\\r?\n)");
    if (std::regex_search(lowered, continued)) { return ScriptShell::Sh; }
    if (lowered.find("\nset ") != std::string::npos || lowered.starts_with("set ") || lowered.find(".exe") != std::string::npos) {
        return ScriptShell::Cmd;
    }
    // A pasted command line: a drive path (whose backslashes a shell would take out) or cmd's line continuation.
    static const std::regex windows(R"((^|[\s"'=])[a-z]:\\|\^[ \t]*\r?\n)");
    return std::regex_search(lowered, windows) ? ScriptShell::Cmd : ScriptShell::Sh;
}

std::vector<ScriptCommand> parse_launch_script(std::string_view text, ScriptShell shell, const TakesValue& takes_value,
                                               std::string_view server_name, const EnvLookup& inherited, bool pasted) {
    text = without_bom(text);
    std::string batch; // of a PowerShell command
    if (shell == ScriptShell::Cmd && is_powershell(text)) {
        batch = powershell_as_batch(text);
        text  = batch;
    }
    // Logical lines: continuations joined, with nothing in between (batch: a trailing ^; shell: a
    // trailing \ that is not escaped, quoted or in a comment).
    std::vector<std::string> lines;
    std::string pending;
    const bool cmd = shell == ScriptShell::Cmd;
    for (std::string line : split_lines(text)) {
        if (cmd) {
            while (!line.empty() && (line.back() == ' ' || line.back() == '\t')) { line.pop_back(); }
            if (cmd_continues(pending + line)) {
                line.pop_back();
                pending += line;
                continue;
            }
        } else {
            line = pending + line;
            pending.clear();
            if (sh_continues(line)) {
                line.pop_back();
                pending = std::move(line);
                continue;
            }
            lines.push_back(std::move(line));
            continue;
        }
        lines.push_back(pending + line);
        pending.clear();
    }
    if (!pending.empty()) { lines.push_back(pending); }
    // One command typed at a prompt, where cmd keeps a name it does not know.
    const bool typed = pasted && std::count_if(lines.begin(), lines.end(), [](const std::string& line) {
                                     return !trim(line).empty();
                                 }) == 1;

    std::vector<ScriptCommand> commands;
    EnvVars env;                              // batch: the environment
    std::map<std::string, std::string> vars; // batch: the same, by lower-case name
    std::set<std::string> relative_vars;     // batch: the variables whose value starts at the script's folder (%~dp0)
    struct Scope {
        EnvVars env;
        std::map<std::string, std::string> vars;
        std::set<std::string> relative_vars;
        std::set<std::string> outside_vars;
        bool delayed = false;
        ScriptFolder folder;
    };
    std::vector<Scope> scopes; // batch: setlocal
    ScriptFolder folder;       // batch
    std::set<std::string> outside_vars; // batch: the variables whose value took in one of the environment's
    bool delayed = false;               // batch: !NAME! is read too (setlocal enabledelayedexpansion)
    std::set<std::string> unset_names;  // batch: names used that were set nowhere
    ShState sh;
    for (const std::string& raw : lines) {
        std::string line = trim(raw);
        if (cmd) {
            while (line.starts_with("@")) { line.erase(0, 1); }
            const std::string lowered = lower(line);
            if (line.empty() || lowered.starts_with("rem ") || lowered == "rem" || line.starts_with("::") ||
                line.starts_with(":")) {
                continue;
            }
            // Variables set after setlocal are gone after endlocal.
            if (lowered == "setlocal" || lowered.starts_with("setlocal ")) {
                scopes.push_back({env, vars, relative_vars, outside_vars, delayed, folder});
                if (lowered.find("enabledelayedexpansion") != std::string::npos) { delayed = true; }
                if (lowered.find("disabledelayedexpansion") != std::string::npos) { delayed = false; }
                continue;
            }
            if (lowered == "endlocal" || lowered.starts_with("endlocal ")) {
                if (!scopes.empty()) {
                    env           = std::move(scopes.back().env);
                    vars          = std::move(scopes.back().vars);
                    relative_vars = std::move(scopes.back().relative_vars);
                    outside_vars  = std::move(scopes.back().outside_vars);
                    delayed       = scopes.back().delayed;
                    folder        = std::move(scopes.back().folder);
                    scopes.pop_back();
                }
                continue;
            }
            // cmd expands %VAR% once per line, before it runs any of the line's commands: a SET chained with
            // `&`, `&&` or `|` changes the variables only for the next line. Each command of the line is handled
            // on its own text (a SET's value ends at its separator).
            const std::map<std::string, std::string> line_vars = vars;
            const std::set<std::string> line_relative          = relative_vars;
            const std::set<std::string> line_outside           = outside_vars;
            for (std::string segment : split_cmd_segments(line)) {
                segment = trim(segment);
                while (segment.starts_with("@")) { segment.erase(0, 1); }
                const std::string segment_lowered = lower(segment);
                bool relative = false, outside = false;
                std::set<std::string> segment_unset;
                std::set<std::string>* const note_unset = typed ? nullptr : &segment_unset;
                // %NAME% as the line found it, then !NAME! as it is now.
                const auto expand = [&](std::string_view text) {
                    std::string out = expand_cmd(text, line_vars, line_relative, relative, inherited, line_outside, outside, note_unset);
                    return delayed ? expand_cmd(out, vars, relative_vars, relative, inherited, outside_vars, outside, note_unset, '!') : out;
                };
                if (segment_lowered.starts_with("set ") && !segment_lowered.starts_with("set /")) {
                    std::string body = trim(unescape_cmd(std::string_view(segment).substr(4)));
                    if (body.size() >= 2 && body.front() == '"' && body.back() == '"') { body = body.substr(1, body.size() - 2); }
                    const std::size_t equals = body.find('=');
                    if (equals != std::string::npos && equals > 0) {
                        const std::string name = body.substr(0, equals);
                        std::string value = expand(body.substr(equals + 1));
                        unset_names.insert(segment_unset.begin(), segment_unset.end());
                        if (value.empty()) { // `set X=` removes X: from here %X% is nothing, whatever the environment holds
                            vars[lower(name)].clear();
                            // `set "HERE=%~dp0"` holds the script's own folder, which is not known here: nothing stands for it,
                            // and what uses it is marked (IC-D377).
                            if (relative) {
                                relative_vars.insert(lower(name));
                            } else {
                                relative_vars.erase(lower(name));
                            }
                            outside_vars.erase(lower(name));
                            unset_env(env, name, true);
                            continue;
                        }
                        vars[lower(name)] = std::move(value);
                        if (outside) {
                            outside_vars.insert(lower(name));
                        } else {
                            outside_vars.erase(lower(name));
                        }
                        if (relative) {
                            relative_vars.insert(lower(name));
                        } else {
                            relative_vars.erase(lower(name));
                        }
                        set_env(env, name, vars[lower(name)], true);
                    }
                    continue;
                }
                segment = expand(segment);
                for (const std::vector<std::string>& words : split_commands(tokenize_cmd(segment))) {
                    if (const std::string head = lower(words[0]); head == "cd" || head == "chdir" || head == "pushd" || head == "popd") {
                        std::string target; // cd takes a path with spaces without quotes
                        for (std::size_t i = 1; i < words.size() && head != "popd"; ++i) {
                            if (iequals(words[i], "/d")) { continue; }
                            target += (target.empty() ? "" : " ") + words[i];
                        }
                        unset_names.insert(segment_unset.begin(), segment_unset.end());
                        // `cd` alone prints the folder.
                        if (words.size() > 1 || head == "popd") { folder.change(target, relative); }
                        continue;
                    }
                    const std::size_t at = cmd_command_position(words, server_name);
                    if (at == std::string::npos) { continue; }
                    unset_names.insert(segment_unset.begin(), segment_unset.end());
                    std::vector<std::string> dropped;
                    std::vector<std::string> own = without_script_arguments(
                        std::vector<std::string>(words.begin() + static_cast<std::ptrdiff_t>(at) + 1, words.end()), true,
                        takes_value, dropped);
                    ScriptCommand command   = make_command(words[at], std::move(own), env, takes_value);
                    command.script_relative = relative;
                    command.dropped         = std::move(dropped);
                    command.folder          = folder.path;
                    command.folder_unknown  = folder.unknown;
                    command.unset.assign(unset_names.begin(), unset_names.end());
                    for (const auto& [variable, ignored] : command.env) {
                        if (outside_vars.contains(lower(variable))) { command.inherited.push_back(variable); }
                    }
                    commands.push_back(std::move(command));
                }
            }
            continue;
        }
        std::set<std::string> outside, line_unset;
        const std::vector<Token> tokens = tokenize_sh(line, ShNames{sh.vars, inherited, sh.outside, line_unset}, outside);
        sh.outside.insert(outside.begin(), outside.end());
        const std::vector<std::vector<std::string>> line_commands = split_commands(tokens);
        if (used_line(line_commands, server_name)) { sh.unset.insert(line_unset.begin(), line_unset.end()); }
        for (const std::vector<std::string>& words : line_commands) {
            sh_command(words, sh, takes_value, server_name, commands);
        }
    }
    for (ScriptCommand& command : commands) { follow_computer(command, inherited); }
    return commands;
}

ScriptArtifactMatch match_script_artifact(const std::vector<ScannedModel>& models, const std::string& artifact) {
    ScriptArtifactMatch match;
    const auto key = [](const std::filesystem::path& path) {
#ifdef _WIN32
        return lower(path_utf8(path));
#else
        return path_utf8(path);
#endif
    };
    const std::filesystem::path wanted = utf8_path(artifact);
    const std::string wanted_path      = key(wanted.lexically_normal());
    const std::string wanted_name      = key(wanted.filename());
    for (const ScannedModel& candidate : models) {
        for (const std::filesystem::path& location : candidate.locations) {
            if (match.model == nullptr && key(location.lexically_normal()) == wanted_path) { match.model = &candidate; }
        }
        if (key(utf8_path(candidate.file_name)) == wanted_name) { match.candidates.push_back(&candidate); }
    }
    if (match.model == nullptr && match.candidates.size() == 1) { match.model = match.candidates[0]; }
    if (match.model != nullptr) { match.candidates.clear(); }
    return match;
}

std::string write_launch_script(ScriptShell shell, const std::string& executable, const std::string& artifact,
                                const Args& args, const EnvVars& env, const std::string& model_id,
                                const std::string& working_dir) {
    Args argv = {artifact};
    argv.insert(argv.end(), args.begin(), args.end());
    for (const char* flag : {"--host", "127.0.0.1", "--port", "8080", "--model-id"}) { argv.emplace_back(flag); }
    argv.push_back(model_id);
    std::string out;
    if (shell == ScriptShell::Cmd) {
        // In a batch file % must be doubled.
        const auto batch = [](std::string text) {
            std::string escaped;
            for (const char c : text) {
                escaped.push_back(c);
                if (c == '%') { escaped.push_back('%'); }
            }
            return escaped;
        };
        // The file is UTF-8, which cmd reads only in code page 65001.
        out = "@echo off\r\nchcp 65001>nul\r\nrem " + batch(model_id) + ": written by infernix-launcher\r\n";
        // The folder the launcher starts the server in: a relative option (a chat template) means the same file here.
        if (!working_dir.empty()) { out += batch("cd /d \"" + working_dir + "\"") + "\r\n"; }
        for (const auto& [name, value] : env) {
            const std::vector<std::string> parts = around_own_value(name, cmd_set_command(name, value));
            for (std::size_t i = 0; i < parts.size(); ++i) { out += (i == 0 ? "" : "%" + name + "%") + batch(parts[i]); }
            out += "\r\n";
        }
        argv.insert(argv.begin(), executable);
        out += batch(batch_command_line(argv)) + "\r\npause\r\n";
        return out;
    }
    out = "#!/usr/bin/env bash\n# " + model_id + ": written by infernix-launcher\n";
    if (!working_dir.empty()) { out += "cd " + posix_quote(working_dir) + " || exit 1\n"; }
    for (const auto& [name, value] : env) {
        out += "export " + name + "=";
        const std::vector<std::string> parts = around_own_value(name, value);
        for (std::size_t i = 0; i < parts.size(); ++i) {
            if (i != 0) { out += "\"$" + name + "\""; }
            if (!parts[i].empty() || parts.size() == 1) { out += posix_quote(parts[i]); }
        }
        out += "\n";
    }
    out += "exec " + posix_quote(executable);
    for (const std::string& arg : argv) { out += " " + posix_quote(arg); }
    return out + "\n";
}

} // namespace infernix::launcher
