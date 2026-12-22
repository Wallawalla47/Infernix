#pragma once

// infernix-serve's own `--help`, parsed into options (flag, argument, section, description): the
// configuration page's option reference, and which flags take a value.

#include "launcher/util.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::launcher {

struct ServeOption {
    std::string flag;
    std::optional<std::string> arg;
    std::string section;
    std::string description;
};

[[nodiscard]] std::vector<ServeOption> parse_serve_help(std::string_view help);

// `infernix-serve --option-table` (include/infernix/option_table.h, the Engine's one table): the model kinds each option
// that does not apply to every model applies to, by the table's model names ("qwen35-dense", ..., "inkling2").
struct OptionTable {
    struct Row {
        std::string flag;
        std::vector<std::string> applies;
    };
    // The Engine's model kinds (include/infernix/model_kinds.h): an artifact's by its text component's model_type and
    // whether its routed experts are offloaded.
    struct Kind {
        std::string name, model_type;
        bool offloaded_experts = false;
    };
    std::vector<Row> rows; // in the table's order; none: the server gave none (ServeOptions::error says so)
    std::vector<Kind> kinds;
    // The name of the kind of an artifact of `model_type`; empty for a type the server does not run. Where one type has
    // one kind, its experts' placement does not matter.
    [[nodiscard]] std::string_view kind_name(std::string_view model_type, bool offloaded_experts) const;
    // The row naming `flag`, or null (the option applies to every model).
    [[nodiscard]] const Row* row(std::string_view flag) const;
};
// Null when `json` is not such a table.
[[nodiscard]] std::optional<OptionTable> parse_option_table(std::string_view json);

struct ServeOptions {
    std::filesystem::path executable;
    bool found = false;
    std::optional<std::string> error;
    std::vector<ServeOption> options;
    OptionTable option_table;

    // Whether `flag` takes a value; nullopt when the help does not list it.
    [[nodiscard]] std::optional<bool> takes_value(std::string_view flag) const;
    [[nodiscard]] bool known(std::string_view flag) const;
    // Whether `flag`'s argument names `value` among its "a|b|c" choices.
    [[nodiscard]] bool lists_value(std::string_view flag, std::string_view value) const;
};

// The parsed `--help` per executable path and modification time. The capture runs outside the
// cache's lock, and callers asking for the same executable meanwhile share its result. Only a help
// that lists options, with the option table, is kept: a run that did not start, timed out, listed nothing or gave no
// table is tried again by the next call.
class ServeHelpCache {
public:
    // The executable's `--help` output; nullopt when it did not run.
    using Capture = std::function<std::optional<std::string>(const std::filesystem::path& executable)>;

    // `table_capture`: the executable's `--option-table` output, read after a help that lists options.
    explicit ServeHelpCache(Capture capture, Capture table_capture = {});
    [[nodiscard]] ServeOptions get(const std::filesystem::path& executable);

private:
    [[nodiscard]] ServeOptions capture_options(const std::filesystem::path& executable) const;

    Capture capture_;
    Capture table_capture_;
    std::mutex mutex_;
    std::string key_;
    std::shared_future<ServeOptions> options_; // valid while key_'s capture runs or after it listed options
    std::uint64_t capture_number_ = 0;         // of the capture options_ belongs to
};

// Runs `executable --help` and `--option-table` through the launcher's one ServeHelpCache. A caller may wait for the
// capture (up to 20 s), so none calls it holding a lock other requests need.
[[nodiscard]] ServeOptions load_serve_options(const std::filesystem::path& executable);

[[nodiscard]] Json to_json(const ServeOptions& options, const std::optional<std::string>& build);

} // namespace infernix::launcher
