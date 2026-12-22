#include "launcher/serve_help.h"

#include "launcher/artifact_scan.h"
#include "launcher/process.h"

#include <algorithm>
#include <cctype>
#include <exception>
#include <mutex>
#include <sstream>

namespace infernix::launcher {
namespace {

bool is_section(std::string_view line) {
    if (line.empty() || line.front() == ' ') { return false; }
    bool letters = false;
    for (const char c : line) {
        if (std::islower(static_cast<unsigned char>(c))) { return false; }
        if (std::isupper(static_cast<unsigned char>(c))) { letters = true; }
    }
    return letters;
}

std::size_t indent(std::string_view line) {
    std::size_t n = 0;
    while (n < line.size() && line[n] == ' ') { ++n; }
    return n;
}

} // namespace

std::vector<ServeOption> parse_serve_help(std::string_view help) {
    std::vector<ServeOption> options;
    std::string section = "GENERAL";
    std::istringstream lines{std::string(help)};
    std::string raw;
    ServeOption* current = nullptr;
    while (std::getline(lines, raw)) {
        if (!raw.empty() && raw.back() == '\r') { raw.pop_back(); }
        const std::string_view line(raw);
        if (trim(line).empty()) {
            current = nullptr;
            continue;
        }
        if (is_section(line)) {
            section = trim(line);
            current = nullptr;
            continue;
        }
        const std::size_t lead = indent(line);
        if (lead >= 2 && lead <= 4 && line.substr(lead).starts_with("--")) {
            // "--flag[, -x] [ARG]   description": the flag part ends at two spaces.
            const std::string_view rest = line.substr(lead);
            const std::size_t gap       = rest.find("  ");
            const std::string head(rest.substr(0, gap));
            const std::string description = gap == std::string_view::npos ? std::string{} : trim(rest.substr(gap));
            ServeOption option;
            option.section = section;
            const std::size_t space = head.find(' ');
            std::string flag        = head.substr(0, space);
            if (!flag.empty() && flag.back() == ',') { flag.pop_back(); }
            // The NOTES section names options again ("  --greedy forces temperature 0"): the first listing counts.
            if (std::any_of(options.begin(), options.end(), [&](const ServeOption& known) { return known.flag == flag; })) {
                current = nullptr;
                continue;
            }
            option.flag = flag;
            if (space != std::string::npos) {
                std::string arg = trim(head.substr(space));
                // "-h" aliases after a comma are not arguments.
                if (arg.starts_with("-")) { arg.clear(); }
                if (!arg.empty()) { option.arg = arg; }
            }
            option.description = description;
            options.push_back(std::move(option));
            current = &options.back();
            continue;
        }
        if (current != nullptr && lead > 4) {
            if (!current->description.empty()) { current->description += ' '; }
            current->description += trim(line);
        }
    }
    return options;
}

std::optional<bool> ServeOptions::takes_value(std::string_view flag) const {
    for (const ServeOption& option : options) {
        if (option.flag == flag) { return option.arg.has_value(); }
    }
    return std::nullopt;
}

bool ServeOptions::known(std::string_view flag) const {
    for (const ServeOption& option : options) {
        if (option.flag == flag) { return true; }
    }
    return false;
}

bool ServeOptions::lists_value(std::string_view flag, std::string_view value) const {
    for (const ServeOption& option : options) {
        if (option.flag != flag || !option.arg) { continue; }
        std::string_view choices = *option.arg;
        while (!choices.empty()) {
            const std::size_t bar = choices.find('|');
            if (choices.substr(0, bar) == value) { return true; }
            if (bar == std::string_view::npos) { break; }
            choices.remove_prefix(bar + 1);
        }
    }
    return false;
}

std::string_view OptionTable::kind_name(std::string_view model_type, bool offloaded_experts) const {
    const Kind* found = nullptr;
    for (const Kind& kind : kinds) {
        if (kind.model_type != model_type) { continue; }
        if (found == nullptr || kind.offloaded_experts == offloaded_experts) { found = &kind; }
    }
    return found != nullptr ? std::string_view(found->name) : std::string_view{};
}

const OptionTable::Row* OptionTable::row(std::string_view flag) const {
    const auto it = std::find_if(rows.begin(), rows.end(), [&](const Row& row) { return row.flag == flag; });
    return it == rows.end() ? nullptr : &*it;
}

std::optional<OptionTable> parse_option_table(std::string_view json) {
    try {
        const Json parsed = Json::parse(json);
        OptionTable table;
        for (const Json& option : parsed.at("options")) {
            OptionTable::Row row{.flag = option.at("flag").get<std::string>(), .applies = {}};
            for (const Json& model : option.at("applies")) { row.applies.push_back(model.get<std::string>()); }
            table.rows.push_back(std::move(row));
        }
        for (const Json& kind : parsed.at("kinds")) {
            table.kinds.push_back({.name              = kind.at("name").get<std::string>(),
                                   .model_type        = kind.at("model_type").get<std::string>(),
                                   .offloaded_experts = kind.at("offloaded_experts").get<bool>()});
        }
        if (table.rows.empty() || table.kinds.empty()) { return std::nullopt; }
        return table;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

ServeHelpCache::ServeHelpCache(Capture capture, Capture table_capture)
    : capture_(std::move(capture)), table_capture_(std::move(table_capture)) {}

ServeOptions ServeHelpCache::capture_options(const std::filesystem::path& executable) const {
    ServeOptions result;
    result.executable = executable;
    std::error_code error;
    result.found = std::filesystem::is_regular_file(executable, error);
    if (!result.found) {
        result.error = "infernix-serve was not found at " + path_utf8(executable);
    } else if (const std::optional<std::string> help = capture_(executable)) {
        result.options = parse_serve_help(*help);
        if (result.options.empty()) {
            result.error = "infernix-serve --help listed no options";
        } else {
            const std::optional<std::string> json = table_capture_ ? table_capture_(executable) : std::nullopt;
            if (std::optional<OptionTable> table = json ? parse_option_table(*json) : std::nullopt) {
                result.option_table = std::move(*table);
            } else {
                result.error = "infernix-serve --option-table gave no option table: use the infernix-serve of this "
                               "launcher's build";
            }
        }
    } else {
        result.error = "infernix-serve --help did not run";
    }
    return result;
}

ServeOptions ServeHelpCache::get(const std::filesystem::path& executable) {
    // The file's identity (size, write and change times, id), not its write time alone: a build copied over the path
    // with the old time is another program, with its own options.
    const std::string key = path_utf8(executable) + "|" + file_identity(executable);
    std::optional<std::promise<ServeOptions>> promise;
    std::shared_future<ServeOptions> options;
    std::uint64_t number = 0;
    {
        std::lock_guard lock(mutex_);
        if (key != key_ || !options_.valid()) {
            promise.emplace();
            key_     = key;
            options_ = promise->get_future().share();
            number   = ++capture_number_;
        }
        options = options_;
    }
    if (!promise) { return options.get(); }
    // This call captures. A failure is forgotten (unless a later capture replaced it) before the
    // callers waiting on it see it, so the next call tries again.
    const auto forget = [&] {
        std::lock_guard lock(mutex_);
        if (capture_number_ == number) { options_ = std::shared_future<ServeOptions>(); }
    };
    ServeOptions result;
    try {
        result = capture_options(executable);
    } catch (...) {
        forget();
        promise->set_exception(std::current_exception());
        throw;
    }
    if (result.options.empty() || result.error) { forget(); }
    promise->set_value(result);
    return result;
}

ServeOptions load_serve_options(const std::filesystem::path& executable) {
    static ServeHelpCache cache(
        [](const std::filesystem::path& path) -> std::optional<std::string> {
            const std::optional<CaptureResult> help = run_capture(path, {"--help"}, std::chrono::seconds(20));
            if (!help) { return std::nullopt; }
            return help->output;
        },
        [](const std::filesystem::path& path) -> std::optional<std::string> {
            const std::optional<CaptureResult> table = run_capture(path, {"--option-table"}, std::chrono::seconds(20));
            if (!table || table->exit_code != 0) { return std::nullopt; }
            return table->output;
        });
    return cache.get(executable);
}

Json to_json(const ServeOptions& options, const std::optional<std::string>& build) {
    Json list = Json::array();
    for (const ServeOption& option : options.options) {
        list.push_back({{"flag", option.flag},
                        {"arg", option.arg ? Json(*option.arg) : Json(nullptr)},
                        {"section", option.section},
                        {"description", option.description}});
    }
    return {{"executable", path_utf8(options.executable)},
            {"found", options.found},
            {"error", options.error ? Json(*options.error) : Json(nullptr)},
            {"build", build ? Json(*build) : Json(nullptr)},
            {"options", list}};
}

} // namespace infernix::launcher
