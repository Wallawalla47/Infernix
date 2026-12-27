#pragma once

// infernix-serve launch parameters as an argument vector: lookups and edits by flag, the flags the
// launcher sets itself, and quoting for display and for CreateProcess.

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::launcher {

using Args = std::vector<std::string>;

// Whether a flag takes a value. The parsed `--help` answers it when available; without it a flag
// takes a value when the next token is not itself a flag.
using TakesValue = std::function<std::optional<bool>(std::string_view flag)>;

// Index of the first occurrence of `flag` (as `--flag` or `--flag=value`), or npos.
[[nodiscard]] std::size_t find_flag(const Args& args, std::string_view flag);
[[nodiscard]] bool has_flag(const Args& args, std::string_view flag);
// The value after the last occurrence of `flag` (or after its `=`), the one infernix-serve uses; nullopt when absent
// or valueless.
[[nodiscard]] std::optional<std::string> flag_value(const Args& args, std::string_view flag);
// Replaces every occurrence of `flag` with one `flag value` (appended when absent).
void set_flag(Args& args, std::string_view flag, std::string_view value);
// An option and the value set_flag gives it.
struct FlagChange {
    std::string flag;
    std::string value;
};
// Adds a valueless flag when absent.
void set_switch(Args& args, std::string_view flag);
// Gives each bare occurrence of a former infernix-serve switch that now takes a value the value its bare form meant
// (`--tolerant-tool-calls` -> `--tolerant-tool-calls on`): NInfer's commands and configurations saved by earlier
// launchers write the bare form. An option that `takes_value` says takes one owns the token after it, whatever that
// looks like, so a value that reads like a former switch stays a value.
void complete_former_switches(Args& args, const TakesValue& takes_value = {});
// Writes each `--flag=value` as the two arguments infernix-serve reads: it takes no `=` form. A flag known to take no
// value keeps it, for the server to refuse, and so does a value that merely looks like one (`--log-file --a=b`).
void split_equals_forms(Args& args, const TakesValue& takes_value = {});
// Removes every occurrence of `flag` and the value that follows it when it takes one.
void remove_flag(Args& args, std::string_view flag, const TakesValue& takes_value = {});

// Flags infernix-serve gets from the launcher: the listen address, the public model id, console
// rendering and the config file. User launch parameters never carry them.
[[nodiscard]] const std::vector<std::string_view>& managed_flags();
// Removes the managed flags from `args`; returns the names removed.
std::vector<std::string> strip_managed_flags(Args& args, const TakesValue& takes_value = {});

// Effective --max-context (infernix-serve's default 8192 when absent or unreadable); 0 for
// --max-context auto, which the server sizes at startup (Launcher::advertised_context).
[[nodiscard]] std::uint64_t context_length(const Args& args);
[[nodiscard]] bool context_auto(const Args& args);

// One argument quoted for the host shell (cmd/PowerShell on Windows, POSIX sh elsewhere), for
// display.
[[nodiscard]] std::string shell_quote(std::string_view arg);
[[nodiscard]] std::string command_line_for_display(const std::vector<std::string>& argv);
// One argument quoted by the rules CommandLineToArgvW and the MSVC runtime undo: bare when it can
// be, windows_quoted always quoted.
[[nodiscard]] std::string windows_quote(std::string_view arg);
[[nodiscard]] std::string windows_quoted(std::string_view arg);
// A whole command line: the program and each argument windows_quote'd.
[[nodiscard]] std::string windows_command_line(std::string_view program, const std::vector<std::string>& args);
// cmd.exe running one batch file, whatever its path holds: `cmd /d /s /c ""script""`. With /s cmd strips only the
// outer quote pair and runs the path still quoted; a plain /c "script" keeps its quotes only for a path with none of
// & < > ( ) @ ^ |, and splits any other at its first space (a data folder under "C:\Users\Jo Bloggs (work)").
[[nodiscard]] std::string cmd_batch_command_line(std::string_view cmd, std::string_view script);
// A command line cmd.exe reads before the program does (a batch file): each argument
// windows_quote'd, and quoted whenever it holds one of cmd's metacharacters; those the line's
// inner quotes leave outside cmd's own quote state are caret-escaped. A batch file doubles % itself.
[[nodiscard]] std::string batch_command_line(const std::vector<std::string>& argv);
// The parts of an environment variable's value around the places where it names the variable itself as %NAME% (one part:
// it does not). There the value stands for what the launcher's own environment holds, read when the server starts
// (PATH=%PATH%;C:\tools); nothing else between percent signs is looked up. Names compare as the system's do (Windows:
// without case).
[[nodiscard]] std::vector<std::string> around_own_value(std::string_view name, std::string_view value);
// cmd's SET command for one variable, as a batch line or a pasted one takes it: set "NAME=VALUE". A quotation mark in
// either would end cmd's quotes and leave the rest to be read as commands, so such a pair is written with every mark and
// metacharacter caret-escaped. Throws for a line break, which ends the command whatever is written around it, and for a
// mark beside the variable's own value (%NAME%), which would stand outside cmd's quotes. A batch file doubles % itself.
[[nodiscard]] std::string cmd_set_command(std::string_view name, std::string_view value);
// A command line to paste into the host's shell (cmd on Windows, POSIX sh elsewhere): the variables set first, then the
// program and its arguments quoted for that shell (on Windows with cmd's metacharacters escaped, not only for the
// program's own argument parsing, so a path holding `&` stays one argument). The launcher itself starts the program
// with a structured argv, which this does not change.
[[nodiscard]] std::string runnable_command_line(const std::vector<std::pair<std::string, std::string>>& env,
                                                const std::vector<std::string>& argv);

} // namespace infernix::launcher
