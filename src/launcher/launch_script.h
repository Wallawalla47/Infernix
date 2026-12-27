#pragma once

// Launch scripts in and out. Import reads the infernix-serve (or ninfer-serve) commands of a
// Windows batch file (`set VAR=value`, `^` line continuations, %VAR% expansion) or a POSIX shell
// script (`export VAR=value`, `VAR=value command` prefixes, `\` continuations, $VAR / ${VAR}
// expansion): each command's executable, artifact (the first positional argument), the arguments
// after it and the environment set before it. Export writes a configuration as such a script.

#include "launcher/args.h"
#include "launcher/artifact_scan.h"
#include "launcher/store.h"

#include <string>
#include <string_view>
#include <vector>

namespace infernix::launcher {

struct ScriptCommand {
    std::string executable;
    std::string artifact; // empty when the command names none
    Args args;            // after the artifact, in order
    EnvVars env;          // set before the command (script-wide and per-command)
    // The batch command named the script's own folder (%~dp0): its relative paths are relative to a
    // folder the launcher does not know, not to its data directory.
    bool script_relative = false;
    // The folder the script changed to before the command (cd, pushd), which its relative paths start at: absolute, or
    // empty with `folder_unknown` when it changed to one only the running script knows (its own, a relative one).
    std::string folder;
    bool folder_unknown = false;
    // Words that stand for the script's own arguments (%1, %*, "$@"), left out with the option they are the value of.
    std::vector<std::string> dropped;
    // Variables of `env` whose value took in another one the script did not set (X=%Y%\x), from `inherited`: as it is now.
    std::vector<std::string> inherited;
    // Variables of `env` that add to the computer's own value of the same name (PATH=%PATH%;C:\x): the value names it as
    // %PATH% (args.h around_own_value), so each start adds to what it is then.
    std::vector<std::string> follows;
    // Names that the command or a variable before it uses and that are set nowhere: empty, as the shell has them.
    std::vector<std::string> unset;
};

// A variable of the environment a script would be started in; nullopt when it is not set there.
using EnvLookup = std::function<std::optional<std::string>(const std::string& name)>;

enum class ScriptShell { Cmd, Sh };

// The shell a script is written for: by its file name's extension, else by its contents.
[[nodiscard]] ScriptShell script_shell(std::string_view text, std::string_view file_name);

// Every infernix-serve / ninfer-serve command of the script, and every command of `server_name` (the
// launcher's own server, whatever its file is called). `takes_value` tells which flags take a value
// (so a flag's value is never taken for the artifact). A variable the script does not set itself has its value from
// `inherited`, and is nothing when that has none either. Without `inherited` its name stays as written, as do the names
// the shell itself provides (%CD%, $PWD) and, in a `pasted` single command of cmd's, every unset one: cmd keeps those
// at its prompt.
[[nodiscard]] std::vector<ScriptCommand> parse_launch_script(std::string_view text, ScriptShell shell,
                                                             const TakesValue& takes_value,
                                                             std::string_view server_name = {},
                                                             const EnvLookup& inherited = {}, bool pasted = false);

// The library model an imported command's artifact names: the model with that path (compared as the filesystem does:
// not case-folded on Linux), else the one model with that file name. A file name two or more models share is not a
// match (`candidates` lists them, for the user to choose from), and nothing is chosen for the user.
struct ScriptArtifactMatch {
    const ScannedModel* model = nullptr;
    std::vector<const ScannedModel*> candidates;
};
[[nodiscard]] ScriptArtifactMatch match_script_artifact(const std::vector<ScannedModel>& models, const std::string& artifact);

// A runnable script for one configuration: the environment, then infernix-serve with the artifact,
// the launch parameters and a listen address and model id of its own.
[[nodiscard]] std::string write_launch_script(ScriptShell shell, const std::string& executable,
                                              const std::string& artifact, const Args& args, const EnvVars& env,
                                              const std::string& model_id, const std::string& working_dir = {});

} // namespace infernix::launcher
