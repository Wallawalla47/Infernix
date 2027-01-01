// infernix-launcher defect-fix checks (2026-12-16 pass, launcher-b): launch-script import, the Hub's listing, downloads
// and their update, the library scan's caches and checks, default aliases, load advice, the --help cache, old-sidecar
// conversion. Complements test_launcher.cpp.

#include "launcher/artifact_scan.h"
#include "launcher/downloads.h"
#include "launcher/hf_hub.h"
#include "launcher/launch_script.h"
#include "launcher/load_advice.h"
#include "launcher/model_defaults.h"
#include "launcher/serve_help.h"
#include "launcher/sha256.h"
#include "launcher/sidecar_convert.h"
#include "launcher/updates.h"
#include "launcher/util.h"
#include "test_temp_path.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

using namespace infernix::launcher;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

int failures = 0;

void check(bool condition, const char* message) {
    if (condition) { return; }
    std::cerr << "FAILED: " << message << '\n';
    ++failures;
}

fs::path fresh_dir(const char* name) {
    const fs::path dir = fs::temp_directory_path() / name;
    std::error_code ignored;
    fs::remove_all(dir, ignored);
    fs::create_directories(dir, ignored);
    return dir;
}

void write_text(const fs::path& path, const std::string& text) {
    fs::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary | std::ios::trunc) << text;
}

std::string slurp(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
}

bool contains(const Args& args, std::initializer_list<std::string> sequence) {
    return std::search(args.begin(), args.end(), sequence.begin(), sequence.end()) != args.end();
}

// ---------------------------------------------------------------------------------------------------------------
// Launch-script import

const TakesValue kTakes = [](std::string_view flag) -> std::optional<bool> {
    if (flag == "--lm-head-draft" || flag == "--preserve-thinking") { return false; }
    return true;
};

std::vector<ScriptCommand> sh_commands(const std::string& text) { return parse_launch_script(text, ScriptShell::Sh, kTakes); }
std::vector<ScriptCommand> cmd_commands(const std::string& text) { return parse_launch_script(text, ScriptShell::Cmd, kTakes); }

std::optional<std::string> env_value(const ScriptCommand& command, const std::string& name) {
    for (const auto& [key, value] : command.env) {
        if (key == name) { return value; }
    }
    return std::nullopt;
}

void test_script_quoting_and_operators() {
    // RX-492: a quoted `>` or `<` is data, an unquoted one a redirection.
    auto sh = sh_commands("infernix-serve m.ninfer --chat-template \">t.jinja\" --threads 4 > out.log 2>&1\n");
    check(sh.size() == 1 && contains(sh[0].args, {"--chat-template", ">t.jinja"}) && contains(sh[0].args, {"--threads", "4"}) &&
              sh[0].args.size() == 4,
          "RX-492: a quoted redirection character in a shell value is kept, the real redirection ends the command");
    auto cmd = cmd_commands("infernix-serve.exe m.ninfer --chat-template \">t.jinja\" --threads 4 > out.log\r\n");
    check(cmd.size() == 1 && contains(cmd[0].args, {"--chat-template", ">t.jinja"}) && contains(cmd[0].args, {"--threads", "4"}) &&
              cmd[0].args.size() == 4,
          "RX-492: the same in a batch file");

    // DR-886: compact batch operators end the command; a caret-escaped one is data.
    cmd = cmd_commands("infernix-serve.exe m.ninfer --threads 4&pause\r\n");
    check(cmd.size() == 1 && cmd[0].artifact == "m.ninfer" && cmd[0].args == Args({"--threads", "4"}),
          "DR-886: &pause after the last value is not part of it");
    cmd = cmd_commands("infernix-serve.exe m.ninfer&&echo done\r\n");
    check(cmd.size() == 1 && cmd[0].artifact == "m.ninfer" && cmd[0].args.empty(), "DR-886: && after the artifact");
    cmd = cmd_commands("infernix-serve.exe m.ninfer --chat-template a^&b\r\n");
    check(cmd.size() == 1 && contains(cmd[0].args, {"--chat-template", "a&b"}), "DR-886: a caret-escaped & is data");
    cmd = cmd_commands("cd /d C:\\x && infernix-serve.exe m.ninfer\r\n");
    check(cmd.size() == 1 && cmd[0].artifact == "m.ninfer", "a command after && is found");

    // IC-233: a pasted PowerShell command: continued by backticks, the call operator, its environment variables and single quotes.
    const std::string power = "$env:CUDA_VISIBLE_DEVICES = '1'\r\n# the 35B\r\n& 'D:\\in fernix\\infernix-serve.exe' 'D:\\m\\x.infernix' `\r\n"
                              "  --max-context 65536 `\r\n  --chat-template \"D:\\it's.jinja\" `\r\n  --threads 4\r\n";
    check(script_shell(power, "") == ScriptShell::Cmd && script_shell("infernix-serve m --threads 4", "start.ps1") == ScriptShell::Cmd,
          "IC-233: PowerShell is recognised");
    cmd = cmd_commands(power);
    check(cmd.size() == 1 && cmd[0].artifact == "D:\\m\\x.infernix" &&
              cmd[0].args == Args({"--max-context", "65536", "--chat-template", "D:\\it's.jinja", "--threads", "4"}),
          "IC-233: every line of a PowerShell command is read");
    cmd = cmd_commands("& 'D:\\x\\infernix-serve.exe' 'D:\\m\\x.infernix' --chat-template-kwargs '{\"a\": \"b c\"}' --prefix-cache-dir 'D:\\it''s\\' --threads 4\r\n");
    check(cmd.size() == 1 && cmd[0].args == Args({"--chat-template-kwargs", "{\"a\": \"b c\"}", "--prefix-cache-dir", "D:\\it's\\", "--threads", "4"}),
          "IC-233: quotes, a last backslash and an apostrophe in single quotes stay");

    // DR-642: the executable in command position, not any word.
    sh = sh_commands("echo infernix-serve example --max-context 8\necho \"run infernix-serve m\"\nexec infernix-serve real.ninfer\n");
    check(sh.size() == 1 && sh[0].artifact == "real.ninfer", "DR-642: printed examples are not launch commands (shell)");
    cmd = cmd_commands("echo infernix-serve.exe example.ninfer\r\ninfernix-serve.exe real.ninfer\r\nstart \"t\" /min infernix-serve.exe other.ninfer\r\n");
    check(cmd.size() == 2 && cmd[0].artifact == "real.ninfer" && cmd[1].artifact == "other.ninfer",
          "DR-642: printed examples are not launch commands (batch); start with a title is");

    // DR-649: an unquoted expansion makes fields; a quoted one stays one.
    sh = sh_commands("OPTS=\"--max-context 4096\"\ninfernix-serve m.ninfer $OPTS\ninfernix-serve m.ninfer \"$OPTS\"\n");
    check(sh.size() == 2 && contains(sh[0].args, {"--max-context", "4096"}) && sh[0].args.size() == 2,
          "DR-649: an unquoted $OPTS is two arguments");
    check(sh.size() == 2 && sh[1].args.size() == 1 && sh[1].args[0] == "--max-context 4096", "DR-649: a quoted one is one");

    // DR-639 and DR-651: continuations.
    sh = sh_commands("infernix-serve Model\\\nSuffix.ninfer\n");
    check(sh.size() == 1 && sh[0].artifact == "ModelSuffix.ninfer", "DR-639: a shell continuation joins with nothing");
    cmd = cmd_commands("infernix-serve.exe Model^\r\nSuffix.ninfer\r\n");
    check(cmd.size() == 1 && cmd[0].artifact == "ModelSuffix.ninfer", "DR-639: a batch continuation joins with nothing");
    sh = sh_commands("# note about the next line \\\ninfernix-serve m.ninfer\n");
    check(sh.size() == 1 && sh[0].artifact == "m.ninfer", "DR-651: a comment ending in a backslash hides nothing");
    sh = sh_commands("infernix-serve m.ninfer --chat-template 'a \\\n");
    check(sh.size() <= 1, "an unfinished quote does not crash the reader");
}

void test_script_environment() {
    // RX-494: a reassignment of an exported variable changes what is exported.
    auto sh = sh_commands("export LABEL=old\nLABEL=new\nPLAIN=1\nPLAIN=2\ninfernix-serve m.ninfer\n");
    check(sh.size() == 1 && env_value(sh[0], "LABEL") == "new" && !env_value(sh[0], "PLAIN").has_value(),
          "RX-494: an exported variable reassigned is exported with its new value; a plain one is not exported");
    // DR-640: export after the assignment.
    sh = sh_commands("LABEL=local\nexport LABEL\ninfernix-serve m.ninfer\n");
    check(sh.size() == 1 && env_value(sh[0], "LABEL") == "local", "DR-640: a variable exported afterwards is exported");
    // DR-641: unset.
    sh = sh_commands("export LABEL=x\nunset LABEL\ninfernix-serve m.ninfer\n");
    check(sh.size() == 1 && !env_value(sh[0], "LABEL").has_value(), "DR-641: an unset variable is not exported");
    // DR-650: declare without -x.
    sh = sh_commands("declare LOCAL_ONLY=1\ndeclare -x EXPORTED=2\nlocal ALSO_LOCAL=3\ninfernix-serve m.ninfer\n");
    check(sh.size() == 1 && !env_value(sh[0], "LOCAL_ONLY").has_value() && env_value(sh[0], "EXPORTED") == "2" &&
              !env_value(sh[0], "ALSO_LOCAL").has_value(),
          "DR-650: only declare -x and export pass a variable on");
    // A prefix assignment still reaches only its command.
    sh = sh_commands("A=1 infernix-serve m.ninfer\ninfernix-serve m.ninfer\n");
    check(sh.size() == 2 && env_value(sh[0], "A") == "1" && !env_value(sh[1], "A").has_value(), "a prefix assignment is the command's alone");

    // DR-879: setlocal ... endlocal.
    auto cmd = cmd_commands("setlocal\r\nset INSIDE=1\r\nendlocal\r\nset OUTSIDE=2\r\ninfernix-serve.exe m.ninfer\r\n");
    check(cmd.size() == 1 && !env_value(cmd[0], "INSIDE").has_value() && env_value(cmd[0], "OUTSIDE") == "2",
          "DR-879: a variable set inside setlocal is gone after endlocal");

#ifdef _WIN32 // whose paths begin with a drive
    // ...and so is a folder changed to inside it.
    cmd = cmd_commands("cd /d C:\\outer\r\nsetlocal\r\ncd /d C:\\inner\r\nendlocal\r\ninfernix-serve.exe m.ninfer\r\n");
    const auto stayed = cmd_commands("cd /d C:\\outer\r\ninfernix-serve.exe m.ninfer\r\n");
    check(cmd.size() == 1 && stayed.size() == 1 && cmd[0].artifact == stayed[0].artifact && cmd[0].folder == stayed[0].folder && cmd[0].folder.ends_with("outer"),
          "a folder changed to inside setlocal holds after endlocal");
#endif

    // DR-878: the script's own folder is not the launcher's data folder.
    cmd = cmd_commands("\"%~dp0infernix-serve.exe\" \"%~dp0models\\m.ninfer\" --threads 4\r\n");
    check(cmd.size() == 1 && cmd[0].script_relative, "DR-878: a command that names %~dp0 is marked script-relative");
    cmd = cmd_commands("infernix-serve.exe C:\\m.ninfer\r\n");
    check(cmd.size() == 1 && !cmd[0].script_relative, "DR-878: one that does not is not");

    // RX-505: a UTF-8 BOM before the first line.
    const std::string bom = "\xEF\xBB\xBF";
    cmd = cmd_commands(bom + "infernix-serve.exe m.ninfer --threads 4\r\n");
    check(cmd.size() == 1 && cmd[0].artifact == "m.ninfer", "RX-505: a BOM before the first command (batch)");
    cmd = cmd_commands(bom + "set A=1\r\ninfernix-serve.exe m.ninfer\r\n");
    check(cmd.size() == 1 && env_value(cmd[0], "A") == "1", "RX-505: a BOM before the first set");
    sh = sh_commands(bom + "export A=1\ninfernix-serve m.ninfer\n");
    check(sh.size() == 1 && env_value(sh[0], "A") == "1", "RX-505: a BOM before the first export");
    check(script_shell(bom + "#!/bin/sh\nexport A=1\n", "") == ScriptShell::Sh, "RX-505: a BOM before a shebang");

    // RX-493: percent signs through export and import.
    const std::string written = write_launch_script(ScriptShell::Cmd, "C:\\Infernix\\infernix-serve.exe", "D:\\models\\project 50% done.gguf",
                                                    {"--max-context", "4096"}, {{"V", "50%"}}, "m");
    const auto round = cmd_commands(written);
    check(round.size() == 1 && round[0].artifact == "D:\\models\\project 50% done.gguf" && env_value(round[0], "V") == "50%",
          "RX-493: a percent sign survives an exported batch file");
    check(write_launch_script(ScriptShell::Cmd, "C:\\i\\infernix-serve.exe", "D:\\m.ninfer", {}, {}, "a%PATH%b").find("rem a%%PATH%%b:") !=
              std::string::npos,
          "a percent sign in the model id is not doubled in a batch export's remark");
    // DR-247: an export starts in the folder the launcher starts the server in.
    const std::string with_cwd = write_launch_script(ScriptShell::Cmd, "C:\\i\\infernix-serve.exe", "D:\\m.ninfer",
                                                     {"--chat-template", "t.jinja"}, {}, "m", "C:\\Data Dir");
    check(with_cwd.find("cd /d \"C:\\Data Dir\"") != std::string::npos && cmd_commands(with_cwd).size() == 1,
          "DR-247: a batch export changes to the data folder first, and reads back");
    const std::string sh_cwd = write_launch_script(ScriptShell::Sh, "/i/infernix-serve", "/m.ninfer", {}, {}, "m", "/data dir");
    check(sh_cwd.find("cd '/data dir' || exit 1") != std::string::npos && sh_commands(sh_cwd).size() == 1,
          "DR-247: a shell export too");
    check(cmd_commands("set V=%%PATH%%\r\ninfernix-serve.exe m.ninfer\r\n")[0].env[0].second == "%PATH%",
          "RX-493: a doubled percent is a literal, not expanded again");
}

// What an imported script takes from outside itself: the computer's variables, its own arguments and its folder.
void test_script_surroundings() {
    const EnvLookup computer = [](const std::string& name) -> std::optional<std::string> {
        if (lower(name) == "path") { return "C:\\Windows"; }
        if (name == "LD_LIBRARY_PATH") { return "/usr/lib"; }
        if (lower(name) == "programfiles(x86)") { return "C:\\Program Files (x86)"; }
        return std::nullopt;
    };
    const auto one = [&](const std::string& text, ScriptShell shell) {
        const auto commands = parse_launch_script(text, shell, kTakes, {}, computer);
        check(commands.size() == 1, ("one server command in: " + text).c_str());
        return commands.empty() ? ScriptCommand{} : commands[0];
    };
    // A variable built on the computer's own keeps naming it, so that each start adds to the value of its day.
    ScriptCommand cmd = one("set PATH=%PATH%;C:\\CUDA\\bin\r\nset A=1\r\ninfernix-serve.exe m.ninfer\r\n", ScriptShell::Cmd);
    check(env_value(cmd, "PATH") == "%PATH%;C:\\CUDA\\bin" && cmd.follows == std::vector<std::string>{"PATH"} && cmd.inherited.empty(),
          "a batch script's addition to PATH follows the computer's value, and says so");
    const std::string again = write_launch_script(ScriptShell::Cmd, "C:\\i\\infernix-serve.exe", "D:\\m.infernix", {}, cmd.env, "m");
    check(again.find("set \"PATH=%PATH%;C:\\CUDA\\bin\"\r\n") != std::string::npos && one(again, ScriptShell::Cmd).env == cmd.env,
          "...so does the script it is exported as, which reads back");
    cmd = one("set PATH=%PATH%;C:\\a\r\nset PATH=C:\\b;%PATH%\r\nset TOOLS=%PATH%\r\ninfernix-serve.exe m.ninfer\r\n", ScriptShell::Cmd);
    check(env_value(cmd, "PATH") == "C:\\b;%PATH%;C:\\a" && env_value(cmd, "TOOLS") == "C:\\b;C:\\Windows;C:\\a" &&
              cmd.follows == std::vector<std::string>{"PATH"} && cmd.inherited == std::vector<std::string>{"TOOLS"},
          "...added to twice it does, and another variable that takes it in keeps the value of now");
    cmd = one("set PATH=C:\\Windows;%PATH%\r\ninfernix-serve.exe m.ninfer\r\n", ScriptShell::Cmd);
    check(env_value(cmd, "PATH") == "C:\\Windows;C:\\Windows" && cmd.inherited == std::vector<std::string>{"PATH"},
          "...and where the computer's value stands twice, which of the two it is stays open");
    cmd = one("infernix-serve.exe \"%ProgramFiles(x86)%\\m.ninfer\" --chat-template \"50% done, 60%.txt\"\r\n", ScriptShell::Cmd);
    check(cmd.artifact == "C:\\Program Files (x86)\\m.ninfer" && contains(cmd.args, {"--chat-template", "50% done, 60%.txt"}),
          "a computer's variable in the command, and percent signs that name none");
    ScriptCommand sh = one("export LD_LIBRARY_PATH=/opt/cuda/lib64:$LD_LIBRARY_PATH\nexport B=2\ninfernix-serve m.ninfer\n", ScriptShell::Sh);
    check(env_value(sh, "LD_LIBRARY_PATH") == "/opt/cuda/lib64:%LD_LIBRARY_PATH%" && sh.follows == std::vector<std::string>{"LD_LIBRARY_PATH"},
          "...and a shell script's");
    const std::string sh_again = write_launch_script(ScriptShell::Sh, "/i/infernix-serve", "/m.ninfer", {}, sh.env, "m");
    check(sh_again.find("export LD_LIBRARY_PATH=/opt/cuda/lib64:\"$LD_LIBRARY_PATH\"\n") != std::string::npos &&
              one(sh_again, ScriptShell::Sh).env == sh.env,
          "...which is exported and read back too");
    // IC-D242: in a script a variable set nowhere is nothing, as the shell that runs it has it, and is named.
    sh = one("export X=$NOT_SET\ninfernix-serve m.ninfer $EXTRA\n", ScriptShell::Sh);
    check(env_value(sh, "X") == "" && sh.args.empty() && sh.unset == std::vector<std::string>({"EXTRA", "NOT_SET"}),
          "IC-D242: an unset shell variable is empty, and no argument where it stood unquoted");
    sh = one("unset CTX\ninfernix-serve m.ninfer --max-context \"${CTX:-65536}\" --threads ${T-4} --kv-dtype ${K:-${D:-int8}}\n",
             ScriptShell::Sh);
    check(sh.args == Args({"--max-context", "65536", "--threads", "4", "--kv-dtype", "int8"}) && sh.unset.empty(),
          "IC-D242: ${NAME:-word} and ${NAME-word} give the word for an unset name");
    check(one("SET_=8\ninfernix-serve m.ninfer --threads \"${SET_:-4}\"\n", ScriptShell::Sh).args == Args({"--threads", "8"}),
          "IC-D242: ...and the value of a set one");
    sh = one("infernix-serve \"$PWD/m.ninfer\" ${1} \"$@\"\n", ScriptShell::Sh);
    check(sh.artifact == "$PWD/m.ninfer" && sh.args.empty() && sh.dropped.size() == 2,
          "IC-D242: the shell's own names and the script's arguments stay");
    cmd = one("if \"%1\"==\"vision\" set EXTRA=--vision\r\ninfernix-serve.exe m.ninfer %EXTRA%\r\n", ScriptShell::Cmd);
    check(cmd.args.empty() && cmd.unset == std::vector<std::string>{"EXTRA"},
          "IC-D242: an unset batch variable is nothing, and is named");
    cmd = one("cd /d %CD%\\models\r\ninfernix-serve.exe m.ninfer\r\n", ScriptShell::Cmd);
    check(cmd.folder_unknown && cmd.unset.empty(), "IC-D242: cmd's own %CD% is not an unset variable");
    const auto typed = parse_launch_script("infernix-serve.exe m.ninfer --chat-template %NOPE%.jinja", ScriptShell::Cmd, kTakes, {},
                                           computer, true);
    check(typed.size() == 1 && contains(typed[0].args, {"--chat-template", "%NOPE%.jinja"}) && typed[0].unset.empty(),
          "IC-D242: a single command typed at a prompt keeps the text, as cmd does there");
    // `set X=` removes X: kept as an empty value, CUDA_VISIBLE_DEVICES would hide every GPU.
    cmd = one("set CUDA_VISIBLE_DEVICES=0\r\nset CUDA_VISIBLE_DEVICES=\r\ninfernix-serve.exe m.ninfer\r\n", ScriptShell::Cmd);
    check(!env_value(cmd, "CUDA_VISIBLE_DEVICES").has_value(), "set X= removes the variable");
    // From there %X% is nothing: not the text "%X%", which infernix-serve refuses, nor the computer's value.
    cmd = one("set EXTRA=\r\nset PATH=\r\ninfernix-serve.exe m.ninfer %EXTRA% %PATH%\r\n", ScriptShell::Cmd);
    check(cmd.artifact == "m.ninfer" && cmd.args.empty() && !env_value(cmd, "EXTRA") && !env_value(cmd, "PATH"),
          "an optional variable a batch script cleared gives no argument");

    // The script's own arguments: infernix-serve would refuse the words as they stand.
    cmd = one("infernix-serve.exe m.ninfer --max-context %1 --lm-head-draft %* %~f2\r\n", ScriptShell::Cmd);
    check(cmd.args == Args{"--lm-head-draft"} && cmd.dropped == std::vector<std::string>({"--max-context %1", "%*", "%~f2"}),
          "a batch script's arguments are dropped, with the option one is the value of");
    sh = one("infernix-serve m.ninfer --threads 4 \"$@\" ${1}\n", ScriptShell::Sh);
    check(sh.args == Args({"--threads", "4"}) && sh.dropped == std::vector<std::string>({"$@", "${1}"}), "...and a shell script's");
    check(one("infernix-serve.exe %1 --threads 4\r\n", ScriptShell::Cmd).artifact.empty(), "an artifact given as an argument is none");

    // The folder the command runs in.
#ifdef _WIN32
    const std::string root = "D:\\models";
#else
    const std::string root = "/models";
#endif
    cmd = one("cd /d \"" + root + "\"\r\ncd sub dir\r\ninfernix-serve.exe m.ninfer\r\n", ScriptShell::Cmd);
    check(cmd.folder == path_utf8(utf8_path(root) / "sub dir") && !cmd.folder_unknown, "cd to a folder, then to one inside it");
    cmd = one("cd /d \"%~dp0\"\r\ninfernix-serve.exe m.ninfer\r\n", ScriptShell::Cmd);
    check(cmd.folder.empty() && cmd.folder_unknown && !cmd.script_relative, "cd to the script's own folder");
    sh = one("cd \"$(dirname \"$0\")\" || exit 1\ninfernix-serve m.ninfer\n", ScriptShell::Sh);
    check(sh.folder.empty() && sh.folder_unknown, "...in a shell script");
    cmd = one("infernix-serve.exe m.ninfer\r\n", ScriptShell::Cmd);
    check(cmd.folder.empty() && !cmd.folder_unknown, "no cd: the folder it was started in");

    // Which shell a pasted command is for: a drive path's backslashes are lost to a POSIX reader.
    check(script_shell("infernix-serve D:\\m\\x.infernix --lora D:\\loras\\a", "") == ScriptShell::Cmd &&
              script_shell("infernix-serve m.infernix ^\r\n --threads 4", "") == ScriptShell::Cmd &&
              script_shell("infernix-serve /m/x.infernix --chat-template 'a b'", "") == ScriptShell::Sh,
          "a pasted command line with a drive path or a caret is cmd's");
    // Git Bash: the drive path is quoted and the lines end in a backslash, which cmd does not join.
    const std::string bash = "infernix-serve \"D:\\m\\x.infernix\" \\\n  --max-context 65536 \\\n  --lm-head-draft\n";
    check(script_shell(bash, "") == ScriptShell::Sh, "a pasted command continued with backslashes is a shell's");
    sh = one(bash, script_shell(bash, ""));
    check(sh.artifact == "D:\\m\\x.infernix" && sh.args == Args({"--max-context", "65536", "--lm-head-draft"}),
          "...and keeps its path and the options of every line");
    // IC-D243: also when it names infernix-serve.exe, or follows a `set -e`.
    const std::string exe = "./infernix-serve.exe \"D:\\m\\x.infernix\" \\\n  --max-context 65536\n";
    for (const std::string& text : {exe, "set -euo pipefail\n" + bash}) {
        check(script_shell(text, "") == ScriptShell::Sh, "IC-D243: a continued command is a shell's, with .exe or set -e");
        sh = one(text, script_shell(text, ""));
        check(contains(sh.args, {"--max-context", "65536"}), "IC-D243: ...and keeps the options of every line");
    }
}

void test_script_artifact_match() {
    ScannedModel first;
    first.key       = "k1";
    first.file_name = "model.ninfer";
    first.path      = fs::path("D:/a/model.ninfer");
    first.locations = {first.path};
    ScannedModel second = first;
    second.key          = "k2";
    second.path         = fs::path("D:/b/model.ninfer");
    second.locations    = {second.path};
    const std::vector<ScannedModel> models = {first, second};
    // DR-245: the path moved, two models have the file name: neither is chosen.
    ScriptArtifactMatch match = match_script_artifact(models, "E:/moved/model.ninfer");
    check(match.model == nullptr && match.candidates.size() == 2, "DR-245: an ambiguous file name selects nothing and lists both");
    match = match_script_artifact(models, "D:/b/model.ninfer");
    check(match.model != nullptr && match.model->key == "k2", "an exact path wins");
    const std::vector<ScannedModel> single = {first};
    match = match_script_artifact(single, "E:/moved/model.ninfer");
    check(match.model != nullptr && match.model->key == "k1", "a file name only one model has is a match");
#ifndef _WIN32
    // RX-507: on a case-sensitive filesystem two paths that differ in case are two files.
    ScannedModel upper = first;
    upper.key          = "k3";
    upper.file_name    = "Model.ninfer";
    upper.path         = fs::path("/m/Model.ninfer");
    upper.locations    = {upper.path};
    ScannedModel lowercase = first;
    lowercase.key          = "k4";
    lowercase.path         = fs::path("/m/model.ninfer");
    lowercase.locations    = {lowercase.path};
    const std::vector<ScannedModel> cased = {upper, lowercase};
    match = match_script_artifact(cased, "/m/model.ninfer");
    check(match.model != nullptr && match.model->key == "k4", "RX-507: the case-exact path wins over a case-folded sibling");
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// The Hub's listing

void test_hub_listing() {
    const auto throws = [](const std::string& body) {
        try {
            (void)parse_hf_listing(body, "org/m");
        } catch (const std::runtime_error&) { return true; }
        return false;
    };
    const HfListing good = parse_hf_listing(
        R"({"sha":"abc123","siblings":[{"rfilename":"a.bin","size":5,"lfs":{"sha256":"AB","size":5}},{"rfilename":"b.json","size":2,"blobId":"CD"}]})",
        "org/m");
    check(good.revision == "abc123" && good.files.size() == 2 && good.files[0].size == 5 && good.files[0].size_known &&
              good.files[1].git_blob == "cd",
          "a listing is read");
    check(throws(R"({"siblings":[]})"), "DR-493: an answer with no commit is refused, not read as main");
    check(throws(R"({"sha":"abc"})") && throws(R"({"sha":"abc","siblings":{}})") && throws(R"({"sha":"abc","siblings":"x"})"),
          "DR-902: a missing or mistyped file list is not an empty repository");
    check(!throws(R"({"sha":"abc","siblings":[]})"), "DR-902: an empty array is");
    const HfListing unsized = parse_hf_listing(R"({"sha":"abc","siblings":[{"rfilename":"a.bin"}]})", "org/m");
    check(unsized.files.size() == 1 && !unsized.files[0].size_known, "DR-492: a file without a size is marked as having none");
}

// ---------------------------------------------------------------------------------------------------------------
// Downloads

HfListing listing(const std::string& revision, std::vector<HfFile> files) {
    HfListing out;
    out.repo     = "org/model";
    out.revision = revision;
    out.files    = std::move(files);
    return out;
}

HfFile hf_file(const std::string& path, std::uint64_t size, std::optional<std::string> blob = std::nullopt) {
    HfFile file;
    file.path     = path;
    file.size     = size;
    file.git_blob = std::move(blob);
    return file;
}

const std::string kEmptyBlob = "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"; // git's blob id of an empty file

// A range is asked for again after 2, 4, 8, 16 and 32 seconds; a sixth failure ends the file, unless the server cannot be reached: then
// every 32 seconds for an hour (IC-108).
void test_download_retries() {
    using std::chrono::seconds;
    const std::chrono::steady_clock::time_point start{};
    DownloadRetries wrong;
    for (int failures = 1; failures <= 5; ++failures) {
        check(wrong.after(false, start) == seconds(1LL << failures), "a wait between two tries");
    }
    check(!wrong.after(false, start), "a server that answers wrongly six times ends the file");
    DownloadRetries outage;
    auto now = start;
    for (int failures = 1; failures <= 100; ++failures) {
        const auto wait = outage.after(true, now);
        check(wait == seconds(1LL << std::min(failures, 5)), "an outage is waited out");
        now += seconds(35);
    }
    check(outage.after(false, now) == seconds(2), "a busy server behind an outage is asked again");
    check(outage.after(true, now + seconds(200)) == seconds(2), "...and the next outage has its own hour");
    check(!outage.after(true, now + seconds(3800)), "an outage of an hour ends the file");
}

bool wait_state(Downloads& downloads, const std::string& id, const std::string& state) {
    const auto until = std::chrono::steady_clock::now() + 20s;
    std::string seen;
    do {
        for (const Json& job : downloads.list()) {
            if (job.value("id", "") == id) { seen = job.value("state", ""); }
        }
        if (seen != state) { std::this_thread::sleep_for(10ms); }
    } while (seen != state && std::chrono::steady_clock::now() < until);
    return seen == state;
}

void test_download_enqueue() {
    const fs::path dir = fresh_dir("infernix-launcher-b-enqueue");
    Downloads::Hooks hooks;
    HfListing served;
    hooks.list_files = [&](const std::string&, const std::string&) { return served; };
    Downloads downloads(hooks);
    const auto create = [&](const fs::path& target, const Json& files, bool replace = false) {
        return downloads.create({{"repo", "org/model"}, {"dest_dir", path_utf8(target)}, {"files", files}, {"subfolder", false},
                                 {"replace", replace}});
    };

    // RX-546: a resume record that is a JSON array is no record; a fresh download is queued.
    {
        const fs::path target = dir / "wrong-shape";
        write_text(target / "w.json.part.json", "[1, 2, 3]");
        served = listing("rev1", {hf_file("w.json", 0, kEmptyBlob)});
        bool threw = false;
        Json job;
        try {
            job = create(target, Json::array({"w.json"}));
        } catch (const std::exception&) { threw = true; }
        check(!threw, "RX-546: a resume record of the wrong shape does not block enqueueing");
        if (!threw) { check(wait_state(downloads, job.value("id", ""), "done") && fs::exists(target / "w.json"), "...the download runs"); }
    }
    // RX-544: one destination twice in a job.
    {
        const fs::path target = dir / "twice";
        write_text(target / "a.json", "installed");
        served = listing("rev1", {hf_file("a.json", 0, kEmptyBlob)});
        bool refused = false;
        try {
            (void)create(target, Json::array({"a.json", "a.json"}), true);
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused && slurp(target / "a.json") == "installed", "RX-544: a job naming a file twice is refused and changes nothing");
    }
    // DR-492: a size the Hub did not give.
    {
        HfFile unsized = hf_file("a.json", 0, kEmptyBlob);
        unsized.size_known = false;
        served             = listing("rev1", {unsized});
        bool refused       = false;
        try {
            (void)create(dir / "unsized", Json::array({"a.json"}));
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "DR-492: a file with no known size is not downloaded as an empty one");
    }
    // DR-350: a record naming every chunk done, with no partial file behind it, does not discount the download.
    {
        std::error_code space_error;
        const std::uint64_t free_bytes = fs::space(dir, space_error).available;
        if (!space_error && free_bytes < (1ull << 46)) {
            const std::uint64_t chunk  = 64ull << 20;
            const std::uint64_t size   = free_bytes + (20ull << 30);
            Json done                  = Json::array();
            for (std::uint64_t i = 0; i < (size + chunk - 1) / chunk; ++i) { done.push_back(i); }
            const fs::path target = dir / "orphan";
            write_text(target / "big.bin.part.json",
                       Json{{"size", size}, {"chunk", chunk}, {"revision", "rev1"}, {"done", done}}.dump());
            HfFile big = hf_file("big.bin", size);
            big.sha256 = std::string(64, 'a');
            served     = listing("rev1", {big});
            bool refused = false;
            try {
                (void)create(target, Json::array({"big.bin"}));
            } catch (const std::invalid_argument&) { refused = true; }
            check(refused, "DR-350: a resume record without its partial file does not make room that is not there");
        }
    }
    downloads.shutdown();
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

void test_download_identity() {
    const fs::path dir = fresh_dir("infernix-launcher-b-identity");
    // DR-576 and DR-577: names compare as the filesystem does.
    check(path_identity(dir / "a" / ".." / "x") == path_identity(dir / "x"), "a path with .. is its normal form");
#ifdef _WIN32
    check(path_identity(dir / "X") == path_identity(dir / "x"), "DR-576: Windows names compare without case");
#else
    check(path_identity(dir / "X") != path_identity(dir / "x"), "DR-576: Linux names that differ in case are two files");
#endif
    std::error_code link_error;
    fs::create_directories(dir / "real");
    fs::create_directory_symlink(dir / "real", dir / "alias", link_error);
    if (!link_error) {
        check(path_identity(dir / "alias" / "w.bin") == path_identity(dir / "real" / "w.bin"),
              "DR-577: a link to a folder and the folder name one destination");
    }
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

void test_download_resume_and_commit() {
    const fs::path dir = fresh_dir("infernix-launcher-b-commit");
    const auto job_json = [](const char* id, const fs::path& target, Json files, bool replace) {
        return Json{{"id", id}, {"repo", "org/model"}, {"state", "paused"}, {"replace", replace}, {"target_dir", path_utf8(target)},
                    {"files", std::move(files)}};
    };

    // DR-301: an update that stopped between its two moves; the next attempt's second file cannot be replaced.
    {
        const fs::path target = dir / "interrupted";
        write_text(target / "a.bin.part", "NEW-A");
        write_text(target / "a.bin.infernix-old", "ORIGINAL-A"); // parked, then the launcher exited
        write_text(target / "b.bin", "ORIGINAL-B");
        write_text(target / "b.bin.part", "NEW-B");
        write_text(target / "b.bin.infernix-old" / "block", "a folder where the backup would go: the move fails");
        Downloads::Hooks hooks;
        hooks.load_state = [&] {
            return Json::array({job_json("job", target,
                                         Json::array({Json{{"path", "a.bin"}, {"bytes", 5}, {"done", 5}, {"state", "staged"}},
                                                      Json{{"path", "b.bin"}, {"bytes", 5}, {"done", 5}, {"state", "staged"}}}),
                                         true)});
        };
        Downloads downloads(hooks);
        downloads.resume("job");
        check(wait_state(downloads, "job", "failed"), "DR-301: the update whose second file cannot be replaced fails");
        check(slurp(target / "a.bin") == "ORIGINAL-A", "DR-301: the interrupted attempt's backup is the original and is restored");
        check(slurp(target / "b.bin") == "ORIGINAL-B", "...and the second file is as it was");
        downloads.shutdown();
    }

    // An update that stopped behind its last move, before it dropped the originals: the files in place are the new ones. Nothing is
    // fetched again, and when the rest cannot be installed the originals come back.
    for (const bool blocked : {false, true}) {
        const fs::path target = dir / (blocked ? "installed-then-blocked" : "installed");
        write_text(target / "a.bin", "NEW-A");
        write_text(target / "a.bin.infernix-old", "ORIGINAL-A");
        write_text(target / "b.bin", "ORIGINAL-B");
        write_text(target / "b.bin.part", "NEW-B");
        if (blocked) { write_text(target / "b.bin.infernix-old" / "block", "a folder where the backup would go: the move fails"); }
        Downloads::Hooks hooks;
        hooks.load_state = [&] {
            return Json::array({job_json("job", target,
                                         Json::array({Json{{"path", "a.bin"}, {"bytes", 5}, {"done", 5}, {"state", "staged"}},
                                                      Json{{"path", "b.bin"}, {"bytes", 5}, {"done", 5}, {"state", "staged"}}}),
                                         true)});
        };
        Downloads downloads(hooks);
        downloads.resume("job");
        check(wait_state(downloads, "job", blocked ? "failed" : "done"), "an update that stopped after installing a file ends");
        check(slurp(target / "a.bin") == (blocked ? "ORIGINAL-A" : "NEW-A") && slurp(target / "b.bin") == (blocked ? "ORIGINAL-B" : "NEW-B"),
              (std::string(blocked ? "...with the originals, since its second file cannot be replaced" : "...with the new files") + ": " +
                  slurp(target / "a.bin") + ", " + slurp(target / "b.bin")).c_str());
        check(!fs::exists(target / "a.bin.infernix-old"), "...and without a backup left");
        downloads.shutdown();
    }

#ifdef _WIN32
    // A prior install left the new first file live. Holding it without
    // delete sharing prevents rollback when the second install fails.
    {
        const auto target = dir / "rollback-blocked";
        write_text(target / "a.bin", "NEW-A");
        write_text(target / "a.bin.infernix-old", "ORIGINAL-A");
        write_text(target / "b.bin", "ORIGINAL-B");
        write_text(target / "b.bin.part", "NEW-B");
        write_text(target / "b.bin.infernix-old" / "block", "block replacement");
        Downloads::Hooks hooks;
        hooks.load_state = [&] {
            return Json::array({job_json("job", target,
                                         Json::array({Json{{"path", "a.bin"}, {"bytes", 5}, {"done", 5}, {"state", "staged"}},
                                                      Json{{"path", "b.bin"}, {"bytes", 5}, {"done", 5}, {"state", "staged"}}}),
                                         true)});
        };
        const HANDLE held = CreateFileW((target / "a.bin").c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        check(held != INVALID_HANDLE_VALUE, "hold the installed file during rollback");
        Downloads downloads(hooks);
        downloads.resume("job");
        check(wait_state(downloads, "job", "failed"), "a blocked rollback fails the update");
        const auto error = downloads.list().at(0).value("error", Json("")).dump();
        downloads.shutdown();
        if (held != INVALID_HANDLE_VALUE) { CloseHandle(held); }
        check(error.find("rollback incomplete") != std::string::npos && error.find("a.bin") != std::string::npos &&
                  error.find("left as they were") == std::string::npos, "a failed restore names the file");
        check(slurp(target / "a.bin.infernix-old") == "ORIGINAL-A", "a blocked rollback preserves the backup");
    }
#endif

    // DR-343: a file done earlier and deleted since is fetched again when the job resumes.
    {
        const fs::path target = dir / "deleted-shard";
        fs::create_directories(target);
        write_text(target / "b.json", "");
        Downloads::Hooks hooks;
        hooks.load_state = [&] {
            return Json::array({job_json("job", target,
                                         Json::array({Json{{"path", "a.json"}, {"bytes", 0}, {"done", 0}, {"state", "done"},
                                                           {"git_blob", kEmptyBlob}},
                                                      Json{{"path", "b.json"}, {"bytes", 0}, {"done", 0}, {"state", "paused"},
                                                           {"git_blob", kEmptyBlob}}}),
                                         false)});
        };
        Downloads downloads(hooks);
        downloads.resume("job");
        check(wait_state(downloads, "job", "done") && fs::exists(target / "a.json"),
              "DR-343: a finished file that is gone is downloaded again, not skipped");
        downloads.shutdown();
    }

    // A file an earlier run finished is held to its checksum again when the job resumes: it may have changed, at the same
    // size, while the job was stopped. b.json is empty, so what is left of the job needs no transfer.
    {
        const std::string text = "12345678", other = "1234567X";
        int round = 0;
        // The job after it ran: a.bin finished as `file_state` with `content` on disk, b.json still to do.
        const auto resume_finished = [&](const char* digest_key, const std::string& digest, const char* file_state,
                                         const std::string& content, bool verify, const char* job_state) {
            const fs::path target = dir / ("recheck-" + std::to_string(round++));
            write_text(target / "a.bin", content);
            Downloads::Hooks hooks;
            hooks.verify     = [verify] { return verify; };
            hooks.load_state = [&] {
                Json job = job_json("job", target,
                                    Json::array({Json{{"path", "a.bin"}, {"bytes", 8}, {"done", 8}, {"state", file_state},
                                                      {digest_key, digest}},
                                                 Json{{"path", "b.json"}, {"bytes", 0}, {"state", "paused"},
                                                      {"git_blob", kEmptyBlob}}}),
                                    false);
                job["state"] = job_state;
                return Json::array({job});
            };
            Downloads downloads(hooks);
            if (std::string(job_state) != "running") { downloads.resume("job"); }
            const auto until = std::chrono::steady_clock::now() + 20s;
            Json job;
            do {
                std::this_thread::sleep_for(10ms);
                job = downloads.list().at(0);
            } while (job.value("state", "") != "done" && job.value("state", "") != "failed" &&
                     std::chrono::steady_clock::now() < until);
            downloads.shutdown();
            check(slurp(target / "a.bin") == content, "the check of a finished file leaves its bytes alone");
            check(fs::exists(target / "b.json") == (job.value("state", "") == "done"),
                  "the rest of the job is fetched only when the finished file passes");
            return job;
        };
        for (const auto& [key, digest] : {std::pair<const char*, std::string>{"sha256", sha256_hex(text)},
                                          std::pair<const char*, std::string>{"git_blob", git_blob_id(text)}}) {
            for (const char* state : {"done", "skipped"}) {
                const Json changed = resume_finished(key, digest, state, other, true, "failed");
                check(changed.value("state", "") == "failed" && changed["files"][0].value("state", "") == "failed" &&
                          changed.value("error", Json("")).dump().find("checksum mismatch") != std::string::npos,
                      "a finished file that changed while the job was stopped fails it");
                const Json same = resume_finished(key, digest, state, text, true, "paused");
                check(same.value("state", "") == "done" && same["files"][0].value("state", "") == state,
                      "an unchanged finished file passes and keeps what it was");
            }
        }
        check(resume_finished("sha256", sha256_hex(text), "done", other, false, "paused").value("state", "") == "done",
              "with verification off a finished file is not hashed");
        check(resume_finished("sha256", sha256_hex(text), "done", other, true, "running").value("state", "") == "failed",
              "a job the launcher stopped in the middle checks its finished files too");
    }

    // An update whose installed file changed since it was finished fetches it again (its chunks are all on disk here).
    {
        const fs::path target = dir / "recheck-update";
        write_text(target / "a.bin", "1234567X");
        write_text(target / "a.bin.part", "12345678");
        write_text(target / "a.bin.part.json",
                   Json{{"size", 8}, {"chunk", 64ull << 20}, {"revision", "main"}, {"done", Json::array({0})}}.dump());
        Downloads::Hooks hooks;
        hooks.load_state = [&] {
            return Json::array({job_json("job", target,
                                         Json::array({Json{{"path", "a.bin"}, {"bytes", 8}, {"done", 8}, {"state", "done"},
                                                           {"sha256", sha256_hex("12345678")}}}),
                                         true)});
        };
        Downloads downloads(hooks);
        downloads.resume("job");
        check(wait_state(downloads, "job", "done") && slurp(target / "a.bin") == "12345678",
              "an update installs a changed file anew");
        downloads.shutdown();
    }

#ifdef _WIN32
    // IC-D203, IC-D248: a file another program holds for a moment cannot be read, which says nothing of its bytes. It is
    // kept, the job says so, and once it can be read a resume checks it and goes on. The holder here shares deletion and
    // nothing else, so that what would delete the file can.
    {
        const std::string text = "12345678";
        struct Case {
            const char* name;
            const char* state;
            bool replace;
            const char* held;
        };
        for (const Case& one : {Case{"staged", "staged", true, "a.bin.part"}, Case{"finished-update", "done", true, "a.bin"},
                                Case{"present", "queued", false, "a.bin"}}) {
            const fs::path target = dir / (std::string("unreadable-") + one.name);
            write_text(target / one.held, text);
            if (std::string(one.name) == "finished-update") { // so that a job that fetched it again needs no transfer
                write_text(target / "a.bin.part", text);
                write_text(target / "a.bin.part.json",
                           Json{{"size", 8}, {"chunk", 64ull << 20}, {"revision", "main"}, {"done", Json::array({0})}}.dump());
            }
            Downloads::Hooks hooks;
            hooks.load_state = [&] {
                return Json::array({job_json("job", target,
                                             Json::array({Json{{"path", "a.bin"}, {"bytes", 8}, {"done", 8}, {"state", one.state},
                                                               {"sha256", sha256_hex(text)}}}),
                                             one.replace)});
            };
            Downloads downloads(hooks);
            const HANDLE held = CreateFileW((target / one.held).wstring().c_str(), GENERIC_READ, FILE_SHARE_DELETE, nullptr,
                                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            check(held != INVALID_HANDLE_VALUE, "IC-D203: the test could not hold a file");
            downloads.resume("job");
            const bool failed = wait_state(downloads, "job", "failed");
            CloseHandle(held);
            check(failed, "IC-D248: a job whose file cannot be read does not stop");
            const std::string error = downloads.list().at(0).value("error", Json("")).dump();
            check(error.find("cannot read") != std::string::npos,
                  (std::string("IC-D248: an unreadable file is not reported as one: ") + one.name + " " + error).c_str());
            check(slurp(target / one.held) == text, (std::string("IC-D203: an unreadable file is deleted: ") + one.name).c_str());
            downloads.resume("job");
            check(wait_state(downloads, "job", "done") && slurp(target / "a.bin") == text,
                  (std::string("IC-D203: the resumed job does not finish: ") + one.name).c_str());
            downloads.shutdown();
        }
    }
    // IC-D465: a partial file whose record cannot be read is not fetched anew: its chunks stay.
    {
        const fs::path target = dir / "unreadable-record";
        write_text(target / "a.bin.part", "12345678");
        write_text(target / "a.bin.part.json",
                   Json{{"size", 8}, {"chunk", 64ull << 20}, {"revision", "main"}, {"done", Json::array({0})}}.dump());
        Downloads::Hooks hooks;
        hooks.load_state = [&] {
            return Json::array({job_json("job", target,
                                         Json::array({Json{{"path", "a.bin"}, {"bytes", 8}, {"done", 8}, {"state", "queued"},
                                                           {"sha256", sha256_hex("12345678")}}}),
                                         false)});
        };
        Downloads downloads(hooks);
        const HANDLE held = CreateFileW((target / "a.bin.part.json").wstring().c_str(), GENERIC_READ, FILE_SHARE_DELETE,
                                        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        check(held != INVALID_HANDLE_VALUE, "IC-D465: the test could not hold a file");
        downloads.resume("job");
        const bool failed = wait_state(downloads, "job", "failed");
        CloseHandle(held);
        check(failed && slurp(target / "a.bin.part") == "12345678",
              "IC-D465: a partial file with a held record is thrown away");
        downloads.resume("job");
        check(wait_state(downloads, "job", "done") && slurp(target / "a.bin") == "12345678",
              "IC-D465: the resumed job does not go on from the record");
        downloads.shutdown();
    }
#endif

    // A pause during that check stops the job; resumed, it checks again and finishes.
    {
        const fs::path target = dir / "recheck-pause";
        write_text(target / "a.bin", "12345678");
        std::atomic<Downloads*> self{nullptr};
        std::atomic<bool> paused{false};
        Downloads::Hooks hooks;
        hooks.load_state = [&] {
            return Json::array({job_json("job", target,
                                         Json::array({Json{{"path", "a.bin"}, {"bytes", 8}, {"done", 8}, {"state", "done"},
                                                           {"sha256", sha256_hex("12345678")}}}),
                                         false)});
        };
        hooks.changed = [&](const Json& jobs) {
            for (const Json& job : jobs) {
                if (job.value("state", "") == "verifying" && self.load() != nullptr && !paused.exchange(true)) {
                    self.load()->pause("job");
                }
            }
        };
        Downloads downloads(hooks);
        self.store(&downloads);
        downloads.resume("job");
        const bool stopped = wait_state(downloads, "job", "paused");
        check(stopped && downloads.list().at(0)["files"][0].value("state", "") == "done",
              "a pause during the check pauses the job and leaves the file finished");
        downloads.resume("job");
        check(wait_state(downloads, "job", "done"), "...and a resume finishes it");
        downloads.shutdown();
    }

    // The launcher stopping in the middle of a job does not leave it done: it continues at the next start.
    {
        const fs::path target = dir / "shutdown";
        std::atomic<bool> transferring{false};
        Json saved;
        Downloads::Hooks hooks;
        hooks.load_state = [&] {
            Json job     = job_json("job", target,
                                    Json::array({Json{{"path", "b.json"}, {"bytes", 0}, {"git_blob", kEmptyBlob}}}), false);
            job["state"] = "queued";
            return Json::array({job});
        };
        hooks.save_state = [&](const Json& jobs) { saved = jobs; };
        hooks.token      = [&] {
            transferring = true;
            std::this_thread::sleep_for(500ms); // shutdown() interrupts meanwhile
            return std::string();
        };
        Downloads downloads(hooks);
        const auto until = std::chrono::steady_clock::now() + 20s;
        while (!transferring && std::chrono::steady_clock::now() < until) { std::this_thread::sleep_for(10ms); }
        downloads.shutdown();
        check(transferring && saved.is_array() && saved.size() == 1 && saved[0].value("state", "") == "running",
              "a job interrupted by the launcher stopping stays unfinished");
    }

    // DR-811: a malformed row of the saved queue does not end the launcher; the others keep.
    {
        Downloads::Hooks hooks;
        hooks.load_state = [&] {
            return Json::array({nullptr, 7, Json{{"id", "bad"}, {"repo", "org/model"}, {"target_dir", path_utf8(dir)}, {"files", 5}},
                                Json{{"id", "good"}, {"repo", "org/model"}, {"state", "paused"}, {"target_dir", path_utf8(dir / "g")},
                                     {"files", Json::array({nullptr, Json{{"path", "x"}, {"bytes", 1}}, Json{{"path", "x"}, {"bytes", 1}}})}}});
        };
        bool threw = false;
        std::size_t jobs = 0, good_files = 0;
        try {
            Downloads downloads(hooks);
            for (const Json& job : downloads.list()) {
                ++jobs;
                if (job.value("id", "") == "good") { good_files = job["files"].size(); }
            }
            downloads.shutdown();
        } catch (const std::exception&) { threw = true; }
        check(!threw && jobs == 2 && good_files == 1, "DR-811: bad rows are dropped, the good job loads, a file named twice once (RX-544)");
    }

    // RX-545: a cancel that arrives while the files are being installed is too late and changes nothing.
    {
        const fs::path target = dir / "late-cancel";
        write_text(target / "a.bin", "OLD");
        write_text(target / "a.bin.part", "NEW");
        std::atomic<Downloads*> self{nullptr};
        std::atomic<bool> cancelled{false};
        Downloads::Hooks hooks;
        hooks.load_state = [&] {
            return Json::array({job_json("job", target, Json::array({Json{{"path", "a.bin"}, {"bytes", 3}, {"done", 3}, {"state", "staged"}}}),
                                         true)});
        };
        hooks.changed = [&](const Json& jobs) {
            for (const Json& job : jobs) {
                // The commit has installed the file (it says done) but the job is not finished yet.
                if (job.value("id", "") == "job" && job.value("state", "") == "running" && job["files"][0].value("state", "") == "done" &&
                    !cancelled.exchange(true)) {
                    if (Downloads* downloads = self.load()) { downloads->cancel("job"); }
                }
            }
        };
        Downloads downloads(hooks);
        self.store(&downloads);
        downloads.resume("job");
        const bool done = wait_state(downloads, "job", "done");
        check(cancelled.load() && done && slurp(target / "a.bin") == "NEW",
              "RX-545: a cancel during the install leaves a done job and the installed file");
        check(downloads.remove("job") && downloads.remove("unknown"), "DR-812: remove says it removed a finished job, and an unknown one");
        downloads.shutdown();
    }
    // DR-068: a model that began using the folder during the transfer holds the commit back; the staged file waits.
    {
        const fs::path target = dir / "in-use";
        write_text(target / "a.bin", "OLD");
        write_text(target / "a.bin.part", "NEW");
        std::atomic<bool> busy{true};
        Downloads::Hooks hooks;
        hooks.load_state = [&] {
            return Json::array({job_json("job", target, Json::array({Json{{"path", "a.bin"}, {"bytes", 3}, {"done", 3}, {"state", "staged"}}}),
                                         true)});
        };
        hooks.in_use = [&](const fs::path&) { return busy ? std::string("M is loaded from that folder") : std::string(); };
        Downloads downloads(hooks);
        downloads.resume("job");
        check(wait_state(downloads, "job", "failed") && slurp(target / "a.bin") == "OLD" && slurp(target / "a.bin.part") == "NEW",
              "DR-068: files in use are not replaced at commit; the staged download is kept");
        busy = false;
        downloads.resume("job");
        check(wait_state(downloads, "job", "done") && slurp(target / "a.bin") == "NEW", "...and install once the model is unloaded");
        downloads.shutdown();
    }
    // DR-014, DR-346 and DR-408: provenance outlives the list entry; a stale update is refused; the estimate.
    {
        const fs::path target = dir / "provenance";
        write_text(target / "a.json", "old");
        Downloads::Hooks hooks;
        HfListing served = listing("rev2", {hf_file("a.json", 0, kEmptyBlob)});
        hooks.list_files = [&](const std::string&, const std::string&) { return served; };
        Downloads downloads(hooks);
        const Json request = {{"repo", "org/model"}, {"dest_dir", path_utf8(target)}, {"files", Json::array({"a.json"})},
                              {"subfolder", false}, {"replace", true}};
        // DR-408: the estimate counts what would be fetched (the installed file differs, so all of it) and queues nothing.
        const Json before = downloads.estimate(request);
        check(before.value("needed_bytes", 1u) == 0 && before.contains("free_bytes") && downloads.list().empty(),
              "DR-408: an estimate answers the bytes still needed and the room, and queues nothing");
        const Json job = downloads.create(request);
        check(wait_state(downloads, job.value("id", ""), "done"), "the update installs");
        // DR-346: the same update again (the stale Apply of a finding made before) is refused.
        bool refused = false;
        try {
            (void)downloads.create(request);
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "DR-346: an update whose files are already installed at that revision is refused");
        check(downloads.estimate(request)["up_to_date"] == Json::array({"a.json"}), "DR-408: ...and the estimate says it is installed");
        // DR-014: removing the finished entry keeps what it installed.
        check(downloads.remove(job.value("id", "")) && downloads.list().empty() && downloads.provenance().size() == 1,
              "DR-014: a finished download removed from the list stays in the installed-file provenance");
        refused = false;
        try {
            (void)downloads.create(request);
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "DR-346: ...and still tells an installed update from a new one");
        downloads.shutdown();
    }
    // RX-794: the installed record names what was there once; a same-size file that no longer matches it is not
    // passed off as installed, so an explicit update repairs it.
    {
        const fs::path target = dir / "damaged-installed";
        write_text(target / "d.json", "abd"); // damaged: the record and the Hub list the blob of "abc"
        const std::string blob = git_blob_id("abc");
        Downloads::Hooks hooks;
        HfListing served = listing("rev1", {hf_file("d.json", 3, blob)});
        hooks.list_files = [&](const std::string&, const std::string&) { return served; };
        hooks.load_state = [&] {
            return Json::array({Json{{"id", "earlier"}, {"repo", "org/model"}, {"state", "done"}, {"replace", true},
                                     {"target_dir", path_utf8(target)}, {"finish_seq", 1},
                                     {"files", Json::array({Json{{"path", "d.json"}, {"bytes", 3}, {"done", 3},
                                                                 {"state", "done"}, {"git_blob", blob}}})}}});
        };
        Downloads downloads(hooks);
        const Json request = {{"repo", "org/model"}, {"dest_dir", path_utf8(target)}, {"files", Json::array({"d.json"})},
                              {"subfolder", false}, {"replace", true}};
        check(downloads.estimate(request).value("unverified_bytes", 0u) == 3,
              "RX-794: a preview lists a file it cannot vouch for without hashing as unverified");
        bool refused = false;
        Json created;
        try {
            created = downloads.create(request);
        } catch (const std::invalid_argument&) { refused = true; }
        check(!refused, "RX-794: a damaged same-size file is not reported as already installed");
        if (!refused) { downloads.cancel(created.value("id", "")); }
        downloads.shutdown();
        // The same file undamaged is what the record says: nothing to do.
        write_text(target / "d.json", "abc");
        Downloads intact(hooks);
        bool already = false;
        try {
            (void)intact.create(request);
        } catch (const std::invalid_argument&) { already = true; }
        check(already, "RX-794: an intact file is still reported as installed");
        intact.shutdown();
    }
    // DR-838: a same-size file that is not the revision's is not skipped as already there; RX-713: nor is it replaced
    // outside a Replace job's transaction. The job stops before downloading, and the file stays as it was.
    {
        const fs::path target = dir / "stale-same-size";
        write_text(target / "w.json", "abc"); // 3 bytes; the blob id below is of other bytes
        std::atomic<bool> skipped{false}, downloading{false};
        Downloads::Hooks hooks;
        HfListing served = listing("rev1", {hf_file("w.json", 3, kEmptyBlob)});
        hooks.list_files = [&](const std::string&, const std::string&) { return served; };
        hooks.changed    = [&](const Json& jobs) {
            for (const Json& job : jobs) {
                for (const Json& file : job["files"]) {
                    if (file.value("state", "") == "skipped") { skipped = true; }
                    if (file.value("state", "") == "downloading") { downloading = true; }
                }
            }
        };
        Downloads downloads(hooks);
        const Json job = downloads.create({{"repo", "org/model"}, {"dest_dir", path_utf8(target)}, {"files", Json::array({"w.json"})},
                                           {"subfolder", false}});
        check(wait_state(downloads, job.value("id", ""), "failed") && !skipped.load() && !downloading.load(),
              "DR-838, RX-713: a file of the right size and the wrong checksum is neither skipped nor fetched over");
        check(slurp(target / "w.json") == "abc", "RX-713: ...and stays as it was");
        downloads.shutdown();
    }
    // RX-713: a file of another size already there is refused when the job is created.
    {
        const fs::path target = dir / "stale-other-size";
        write_text(target / "w.json", "abcd");
        Downloads::Hooks hooks;
        HfListing served = listing("rev1", {hf_file("w.json", 3, kEmptyBlob)});
        hooks.list_files = [&](const std::string&, const std::string&) { return served; };
        Downloads downloads(hooks);
        bool refused = false;
        try {
            (void)downloads.create({{"repo", "org/model"}, {"dest_dir", path_utf8(target)}, {"files", Json::array({"w.json"})},
                                    {"subfolder", false}});
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused && downloads.list().empty() && slurp(target / "w.json") == "abcd",
              "RX-713: a download onto a different file of another size is refused before anything runs");
        downloads.shutdown();
    }
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

// ---------------------------------------------------------------------------------------------------------------
// Model updates and releases

Json record(const char* path, std::uint64_t bytes, const char* sha, const char* blob) {
    return Json{{"path", path},
                {"bytes", bytes},
                {"sha256", sha != nullptr ? Json(sha) : Json(nullptr)},
                {"git_blob", blob != nullptr ? Json(blob) : Json(nullptr)},
                {"state", "done"}};
}

Json update_job(const char* id, const char* target, std::int64_t created, std::uint64_t seq, Json files) {
    return Json{{"id", id}, {"repo", "org/model"}, {"revision", "r1"}, {"target_dir", target}, {"state", "done"},
                {"created_at", created}, {"finish_seq", seq}, {"files", std::move(files)}};
}

// `on_disk`: which files are there (left out: every one; an empty function: what the disk says). `listed` counts the
// repositories looked up.
Json check_updates(const Json& jobs, HfListing remote, std::function<bool(const fs::path&)> on_disk = [](const fs::path&) { return true; },
                   int* listed = nullptr) {
    ModelUpdates::Hooks hooks;
    hooks.jobs       = [&] { return jobs; };
    hooks.on_disk    = std::move(on_disk);
    hooks.list_files = [&, listed](const std::string&, const std::atomic<bool>*) {
        if (listed != nullptr) { ++*listed; }
        return remote;
    };
    ModelUpdates updates(hooks);
    updates.check();
    const auto until = std::chrono::steady_clock::now() + 10s;
    Json state;
    do {
        std::this_thread::sleep_for(10ms);
        state = updates.state();
    } while (state["checked_at"].is_null() && std::chrono::steady_clock::now() < until);
    updates.shutdown();
    return state;
}

HfFile remote_file(const char* path, std::uint64_t size, std::optional<std::string> sha, std::optional<std::string> blob = std::nullopt) {
    HfFile file;
    file.path     = path;
    file.size     = size;
    file.sha256   = std::move(sha);
    file.git_blob = std::move(blob);
    return file;
}

void test_model_updates_b() {
    // DR-067: an installed file the revision no longer lists is shown.
    {
        const Json jobs  = Json::array({update_job("j1", "C:/models/org", 1, 1, Json::array({record("a.bin", 10, "s1", nullptr), record("b.bin", 5, "s2", nullptr)}))});
        const Json state = check_updates(jobs, listing("r2", {remote_file("a.bin", 10, "s1"), remote_file("c.bin", 5, "s2")}));
        check(state["updates"].size() == 1 && state["updates"][0]["files"].empty() && state["updates"][0]["missing_upstream"] == Json::array({"b.bin"}),
              "DR-067: a file moved or renamed upstream is listed for reconciliation");
    }
    // DR-351: one folder under two spellings is one installation.
    {
        const Json jobs = Json::array({update_job("j1", "C:/models/org", 1, 1, Json::array({record("a.bin", 10, "s1", nullptr)})),
                                       update_job("j2", "C:/models/./org", 2, 2, Json::array({record("a.bin", 10, "s2", nullptr)}))});
        const Json state = check_updates(jobs, listing("r3", {remote_file("a.bin", 10, "s2")}));
        check(state["updates"].empty(), "DR-351: the update installed under another spelling of the folder counts");
    }
    // DR-837: the order jobs finished in, not their wall-clock times (set back after j1).
    {
        const Json jobs = Json::array({update_job("j1", "C:/models/org", 200, 1, Json::array({record("a.bin", 10, "old", nullptr)})),
                                       update_job("j2", "C:/models/org", 100, 2, Json::array({record("a.bin", 10, "new", nullptr)}))});
        const Json state = check_updates(jobs, listing("r3", {remote_file("a.bin", 10, "new")}));
        check(state["updates"].empty(), "DR-837: a later install with an earlier wall-clock time is the installed one");
    }
    // DR-836: an LFS digest known, a git blob upstream, equal sizes: not provably the same.
    {
        const Json jobs  = Json::array({update_job("j1", "C:/models/org", 1, 1, Json::array({record("a.bin", 10, "s1", nullptr)}))});
        const Json state = check_updates(jobs, listing("r2", {remote_file("a.bin", 10, std::nullopt, "blob")}));
        check(state["updates"].size() == 1 && state["updates"][0]["files"].size() == 1,
              "DR-836: a file whose identity cannot be compared is offered");
    }
    // IC-D50: the download records outlive the files. A deleted model is not updated (which would download it again),
    // nor is a deleted file of one that is still there. The files here are real ones: the launcher's own disk check.
    {
        const fs::path dir       = fresh_dir("infernix-launcher-b-deleted");
        const std::string target = path_utf8(dir / "org");
        const Json jobs = Json::array({update_job("j1", target.c_str(), 1, 1,
                                                  Json::array({record("a.bin", 10, "old", nullptr), record("sub/b.bin", 5, "old", nullptr)}))});
        const HfListing newer = listing("r2", {remote_file("a.bin", 10, "new"), remote_file("sub/b.bin", 5, "new")});
        int listed            = 0;
        write_text(dir / "org" / "a.bin", "a");
        write_text(dir / "org" / "sub" / "b.bin", "b");
        Json state = check_updates(jobs, newer, {}, &listed);
        check(state["updates"].size() == 1 && state["updates"][0]["files"].size() == 2 && listed == 1,
              "an installed model whose repository changed is offered whole");
        std::error_code ignored;
        fs::remove(dir / "org" / "sub" / "b.bin", ignored);
        state = check_updates(jobs, newer, {}, &listed);
        check(state["updates"].size() == 1 && state["updates"][0]["files"].size() == 1 &&
                  state["updates"][0]["files"][0]["path"] == "a.bin",
              "IC-D50: a file that was deleted is not offered with the others");
        fs::remove(dir / "org" / "a.bin", ignored);
        listed = 0;
        state  = check_updates(jobs, newer, {}, &listed);
        check(state["updates"].empty() && state["error"].is_null() && listed == 0,
              "IC-D50: a deleted model is not offered, and its repository not asked");
        fs::remove_all(dir, ignored);
    }
    // IC-D247: a check that cannot reach the Hub keeps what an earlier one found.
    {
        const Json jobs = Json::array({update_job("j1", "C:/models/org", 1, 1, Json::array({record("a.bin", 10, "s1", nullptr)}))});
        std::atomic<bool> offline{false};
        ModelUpdates::Hooks hooks;
        hooks.jobs       = [&] { return jobs; };
        hooks.on_disk    = [](const fs::path&) { return true; };
        hooks.list_files = [&](const std::string&, const std::atomic<bool>*) {
            if (offline) { throw std::runtime_error("cannot reach huggingface.co"); }
            return listing("r2", {remote_file("a.bin", 10, "s2")});
        };
        ModelUpdates updates(hooks);
        const auto checked = [&](const auto& done) {
            updates.check();
            const auto until = std::chrono::steady_clock::now() + 10s;
            Json state;
            do {
                std::this_thread::sleep_for(10ms);
                state = updates.state();
            } while (!done(state) && std::chrono::steady_clock::now() < until);
            return state;
        };
        check(checked([](const Json& s) { return !s["updates"].empty(); })["updates"].size() == 1, "IC-D247: an update is found");
        offline          = true;
        const Json state = checked([](const Json& s) { return !s["error"].is_null(); });
        check(state["updates"].size() == 1 && !state["error"].is_null(),
              "IC-D247: a check without a network drops the update found before");
        updates.shutdown();
    }
    // DR-551: an object that is no release does not replace the last answer.
    check(!parse_release("{}") && !parse_release(R"({"tag_name":"","assets":[]})") && parse_release(R"({"tag_name":"windows-2026.12.16"})"),
          "DR-551: a release needs a tag");
#ifdef _WIN32
    // RX-602: the writability check leaves a file of the user's at its old probe name alone.
    {
        const fs::path dir = fresh_dir("infernix-launcher-b-install-dir");
        write_text(dir / ".infernix-update-write-test", "keep me");
        InfernixUpdate::Options options;
        options.build_id    = "windows-2026.12.16";
        options.install_dir = dir;
        options.work_dir    = dir / "work";
        InfernixUpdate update(options);
        const Json state = update.state();
        update.shutdown();
        check(state.contains("blocked") && slurp(dir / ".infernix-update-write-test") == "keep me",
              "RX-602: querying the update state does not delete a file at the probe's old name");
        std::error_code ignored;
        fs::remove_all(dir, ignored);
    }
#endif
}

// IC-D49: the updated launcher starts in the install folder: what a relative option named must stay the same place.
void test_restart_arguments() {
    const auto absolute = [](const char* path) { return path_utf8(fs::absolute(utf8_path(path))); };
    check(restart_arguments({"--data-dir", "profile", "--port", "1240", "--serve", "bin/infernix-serve", "--no-browser",
                             "--ui-dir", "../web/dist"}) ==
              std::vector<std::string>{"--data-dir", absolute("profile"), "--port", "1240", "--serve",
                                       absolute("bin/infernix-serve"), "--no-browser", "--ui-dir", absolute("../web/dist")},
          "IC-D49: relative folders and files are restarted with as absolute ones, the other options as they are");
    const std::string data = absolute("a folder");
    check(fs::path(utf8_path(data)).is_absolute() && restart_arguments({"--data-dir", data}) == std::vector<std::string>{"--data-dir", data},
          "an absolute folder stays as it is");
    check(restart_arguments({"--host", "--data-dir", "--no-browser"}) ==
              std::vector<std::string>{"--host", "--data-dir", "--no-browser"},
          "a value that looks like an option is a value, as the launcher reads it");
    check(restart_arguments({}).empty(), "no arguments");
    check(restart_arguments({"--take-over", "8080", "--port", "1234"}) ==
              std::vector<std::string>{"--port", "1234"},
          "an update never takes control of a replacement on the original port");
}

// ---------------------------------------------------------------------------------------------------------------
// Library scan

Json next_directory(const std::string& name, std::uint64_t entry_payload = 1000, std::uint64_t rows = 320001536) {
    return {{"components",
             {{"text",
               {{"config",
                 {{"model_type", "qwen4_exp_text"},
                  {"hidden_size", 2560},
                  {"num_hidden_layers", 48},
                  {"vocab_size", 248320},
                  {"max_position_embeddings", 262144},
                  {"num_experts", 512},
                  {"ngram_table",
                   {{"format", "fp8_e4m3fn"}, {"rows", rows}, {"row_bytes", 160}, {"volume_id", "59e5d77e802ac95d8faf0a800b8f2301"}}}}},
                {"proposal", {{"domain", "indexed"}, {"rows", 131072}}}}}}},
            {"objects", Json::array({{{"id", "a"}, {"kind", "tensor"}, {"format", "nvfp4"}, {"bytes", 900}}})},
            {"files", Json::array({{{"path", nullptr}, {"payload_bytes", entry_payload}},
                                   {{"path", "Next-00002-of-00002.infernix"}, {"payload_bytes", 2000}}})},
            {"metadata", {{"name", name}}}};
}

// An entry file as the scan reads it: the header, the directory, the entry payload.
void write_entry(const fs::path& path, const Json& directory, std::uint8_t id_base = 1, std::uint64_t real_payload = 1000) {
    const std::string text = directory.dump();
    std::string entry(32, '\0');
    std::memcpy(entry.data(), "NINFER\0\x03", 8);
    for (int i = 0; i < 8; ++i) { entry[8 + i] = static_cast<char>((text.size() >> (8 * i)) & 0xFF); }
    for (int i = 0; i < 16; ++i) { entry[16 + i] = static_cast<char>(id_base + i); }
    entry += text;
    entry.resize((entry.size() + 4095) / 4096 * 4096 + real_payload, '\0');
    fs::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary | std::ios::trunc) << entry;
}

void write_part(const fs::path& path, std::uint64_t index, std::uint8_t id_base, std::size_t bytes) {
    std::string part(bytes, 'x');
    std::memcpy(part.data(), "NINPRT\0\x03", 8);
    for (int i = 0; i < 8; ++i) { part[8 + i] = static_cast<char>((index >> (8 * i)) & 0xFF); }
    for (int i = 0; i < 16; ++i) { part[16 + i] = static_cast<char>(id_base + i); }
    fs::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary | std::ios::trunc) << part;
}

std::string volume_file(std::uint64_t rows, const std::uint8_t id[16], std::size_t bytes,
                        std::uint32_t row_bytes = 160, std::uint16_t tag = 0) {
    std::string header(68, '\0');
    std::memcpy(header.data(), "NINFERNG", 8);
    const auto put = [&](std::size_t at, auto value) { std::memcpy(header.data() + at, &value, sizeof(value)); };
    const std::uint32_t per_block = 4096 / row_bytes;
    put(62, tag);
    put(8, std::uint32_t{1});
    put(12, std::uint32_t{4096});
    put(16, rows);
    put(24, row_bytes);
    put(28, per_block);
    put(32, std::uint32_t{4096});
    put(36, std::uint64_t{(rows + per_block - 1) / per_block});
    std::memcpy(header.data() + 44, id, 16);
    header.resize(bytes, '\0');
    return header;
}

const ScannedModel* find_model(const LibraryScan& scan, const std::string& key) {
    for (const ScannedModel& model : scan.models) {
        if (model.key == key) { return &model; }
    }
    return nullptr;
}

std::string key_of(std::uint8_t base) {
    std::string out;
    char buffer[4];
    for (int i = 0; i < 16; ++i) {
        std::snprintf(buffer, sizeof(buffer), "%02x", base + i);
        out += buffer;
    }
    return out;
}

void test_scan_caches() {
    const fs::path dir = fresh_dir("infernix-launcher-b-scan");
    const fs::path entry = dir / "m.infernix";
    // DR-242: a different artifact of the same size copied over this one, its write time put back.
    write_part(dir / "Next-00002-of-00002.infernix", 1, 1, 4096 + 2000);
    write_entry(entry, next_directory("AAAA"), 1);
    const fs::file_time_type stamp = fs::last_write_time(entry);
    LibraryScan scan = scan_library({dir}, 1);
    check(scan.models.size() == 1 && scan.models[0].name == "AAAA", "the artifact is scanned");
    write_entry(entry, next_directory("BBBB"), 1);
    fs::last_write_time(entry, stamp);
    scan = scan_library({dir}, 1);
    check(scan.models.size() == 1 && scan.models[0].name == "BBBB",
          "DR-242: a same-size replacement with the old time is read again");

    // DR-877: a short primary file is a model that cannot load.
    fs::remove(entry);
    write_entry(entry, next_directory("Short", 5000), 1, 1000);
    scan = scan_library({dir}, 1);
    const ScannedModel* model = find_model(scan, key_of(1));
    check(model != nullptr && std::any_of(model->missing_files.begin(), model->missing_files.end(),
                                          [](const std::string& f) { return f.find("incomplete") != std::string::npos; }),
          "DR-877: a truncated entry file is listed incomplete, which refuses its load");

    // A drafter still being copied (its header whole, its payload not) is not offered: as the newest file it would become
    // the default drafter, and its copy elsewhere would be hidden by it.
    {
        const Json drafter = {
            {"components",
             {{"dflash2",
               {{"config",
                 {{"model_type", "qwen3"},
                  {"target_config",
                   {{"architectures", Json::array({"Qwen4ExpForCausalLM"})}, {"hidden_size", 2560}, {"num_hidden_layers", 48}, {"vocab_size", 248320}}}}},
                {"target", "text"}}}}},
            {"objects", Json::array()},
            {"files", Json::array({{{"path", nullptr}, {"payload_bytes", 5000}}})},
            {"metadata", {{"name", "Drafter"}}}};
        write_entry(dir / "a" / "Drafter.infernix", drafter, 40, 1000);
        const LibraryScan partial = scan_library({dir}, 1);
        check(partial.drafters.empty() && std::any_of(partial.issues.begin(), partial.issues.end(),
                                                      [](const ScanIssue& issue) { return issue.message.find("shorter than its header") != std::string::npos; }),
              "a truncated drafter is an issue, not a drafter");
        write_entry(dir / "b" / "Drafter.infernix", drafter, 40, 5000);
        const LibraryScan both = scan_library({dir}, 1);
        check(both.drafters.size() == 1 && both.drafters[0].path == dir / "b" / "Drafter.infernix", "...and does not hide a whole copy");
        auto split = drafter;
        split["files"].push_back({{"path", "draft.part"}, {"payload_bytes", 2000}});
        const auto part = dir / "a" / "draft.part";
        write_entry(dir / "a" / "Drafter.infernix", split, 40, 5000);
        const auto incomplete = [&] {
            const auto inventory = scan_library({dir}, 1);
            check(inventory.drafters.size() == 1 && inventory.drafters[0].path == dir / "b" / "Drafter.infernix" &&
                  std::any_of(inventory.issues.begin(), inventory.issues.end(), [&](const ScanIssue& issue) {
                      return issue.path == dir / "a" / "Drafter.infernix";
                  }), "an incomplete split drafter must not hide the good copy");
        };
        incomplete();
        write_part(part, 1, 40, 6095);
        incomplete();
        write_part(part, 1, 41, 6096);
        incomplete();
        write_part(part, 2, 40, 6096);
        incomplete();
        fs::remove_all(dir / "b");
        write_part(part, 1, 40, 6096);
        check(scan_library({dir}, 1).drafters.size() == 1, "repaired drafter discovered on rescan");
        fs::remove_all(dir / "a");
    }

    // DR-558: a continuation of the right size that belongs to another artifact.
    write_entry(entry, next_directory("Parts"), 1);
    write_part(dir / "Next-00002-of-00002.infernix", 1, 9, 4096 + 2000); // another artifact's id
    scan  = scan_library({dir}, 1);
    model = find_model(scan, key_of(1));
    check(model != nullptr && std::any_of(model->missing_files.begin(), model->missing_files.end(),
                                          [](const std::string& f) { return f.find("not this artifact") != std::string::npos; }),
          "DR-558: a same-size continuation of another artifact is caught before the running model is replaced");
    write_part(dir / "Next-00002-of-00002.infernix", 2, 1, 4096 + 2000); // the right id, the wrong shard number
    scan  = scan_library({dir}, 1);
    model = find_model(scan, key_of(1));
    check(model != nullptr && !model->missing_files.empty(), "DR-558: the wrong shard number too");
    write_part(dir / "Next-00002-of-00002.infernix", 1, 1, 4096 + 2000);
    scan  = scan_library({dir}, 1);
    model = find_model(scan, key_of(1));
    check(model != nullptr && model->missing_files.empty(), "...and the right one passes");

    // DR-829 and DR-828: the model's own volume beside it, added later; a truncated one.
    const std::uint8_t own_id[16] = {0x59, 0xE5, 0xD7, 0x7E, 0x80, 0x2A, 0xC9, 0x5D, 0x8F, 0xAF, 0x0A, 0x80, 0x0B, 0x8F, 0x23, 0x01};
    write_entry(entry, next_directory("Volumes", 1000, 8), 1);
    scan  = scan_library({dir}, 1);
    model = find_model(scan, key_of(1));
    check(model != nullptr && !model->own_ngram_volume, "no volume beside it yet");
    const fs::path sibling = dir / "m.infernix.ngram";
    {
        auto p12 = next_directory("Unbound", 1000, 8);
        auto& table = p12["components"]["text"]["config"]["ngram_table"];
        table["format"] = "bf16_p12";
        table["row_bytes"] = 208;
        write_entry(entry, p12, 1);
        write_text(sibling, volume_file(8, own_id, 8192, 208, 6));
        scan = scan_library({dir}, 1);
        model = find_model(scan, key_of(1));
        check(model && model->own_ngram_volume == sibling && scan.ngram_volumes.at(0).own_for.size() == 1,
              "Unbound P12 sibling is its own 128-element table");
        write_text(sibling, volume_file(8, own_id, 8192, 128, 1));
        scan = scan_library({dir}, 1);
        check(scan.ngram_volumes.at(0).compatible_models.size() == 1 && scan.ngram_volumes.at(0).own_for.empty(),
              "a P12 model can use a matching-width FP8 alternative");
        for (int bytes : {16, 207, 209, 400}) {
            table["row_bytes"] = bytes;
            write_entry(entry, p12, 1);
            write_text(sibling, volume_file(8, own_id, 8192, bytes, 6));
            scan = scan_library({dir}, 1);
            model = find_model(scan, key_of(1));
            check(model && !model->own_ngram_volume, "a malformed P12 geometry cannot claim a sibling");
        }
        write_entry(entry, next_directory("Volumes", 1000, 8), 1);
    }
    write_text(sibling, volume_file(8, own_id, 8192));
    scan  = scan_library({dir}, 1);
    model = find_model(scan, key_of(1));
    check(model != nullptr && model->own_ngram_volume.has_value(), "DR-829: a volume added beside a cached model is found by the next scan");
    write_text(sibling, volume_file(8, own_id, 8193));
    const auto alternative = dir / "complete.ngram";
    write_text(alternative, volume_file(8, own_id, 8192));
    scan = scan_library({dir}, 1);
    model = find_model(scan, key_of(1));
    check(model && !model->own_ngram_volume && scan.ngram_volumes.size() == 1 &&
          scan.ngram_volumes.front().path == alternative, "trailing bytes exclude a sibling before deduplication");
    fs::remove(alternative);
    write_text(sibling, volume_file(8, own_id, 8192));
    check(scan_library({dir}, 1).ngram_volumes.size() == 1, "corrected sibling discovered on rescan");
    write_text(sibling, volume_file(8, own_id, 8191));
    scan  = scan_library({dir}, 1);
    model = find_model(scan, key_of(1));
    check(model != nullptr && !model->own_ngram_volume.has_value(), "DR-828: a truncated volume is not the model's own");

#ifdef _WIN32
    // DR-827: a file that was locked when scanned is read again once it is not.
    {
        write_entry(entry, next_directory("Locked"), 1);
        write_text(sibling, "");
        HANDLE lock = CreateFileW(entry.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        scan = scan_library({dir}, 1);
        check(lock != INVALID_HANDLE_VALUE && scan.models.empty(), "a locked file is not read");
        if (lock != INVALID_HANDLE_VALUE) { CloseHandle(lock); }
        scan = scan_library({dir}, 1);
        check(scan.models.size() == 1 && scan.models[0].name == "Locked", "DR-827: the file appears once the lock is gone");
    }
#endif
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

void write_sidecar(const fs::path& path, const Json& config, std::uint64_t gate_shape_rows) {
    Json header = {{"__metadata__", {{"format", "ablate-direction-v3"}, {"config", config.dump()}}},
                   {"direction", {{"dtype", "F32"}, {"shape", {1, 4}}, {"data_offsets", {0, 16}}}}};
    if (gate_shape_rows != 0) {
        header["gate"] = {{"dtype", "F32"}, {"shape", {gate_shape_rows, 4}}, {"data_offsets", {16, 16 + gate_shape_rows * 16}}};
    }
    std::string text = header.dump();
    while (text.size() % 8 != 0) { text.push_back(' '); }
    std::string bytes(8, '\0');
    for (int i = 0; i < 8; ++i) { bytes[i] = static_cast<char>((text.size() >> (8 * i)) & 0xFF); }
    bytes += text + std::string((1 + gate_shape_rows) * 16, '\0');
    write_text(path, bytes);
}

// A drive that drops out while its model runs: the model stays in the library, as nothing else of that folder does.
void test_running_model_outlives_its_folder() {
    LibraryScan before, scan;
    for (const char* key : {"running", "other"}) {
        ScannedModel model;
        model.key  = key;
        model.path = utf8_path("X:/models") / "sub" / (std::string(key) + ".infernix");
        before.models.push_back(model);
    }
    scan.dirs = {ScannedDir{.path = utf8_path("X:/models"), .exists = false}, ScannedDir{.path = utf8_path("Y:/models"), .exists = true}};
    keep_running_model(scan, before, "running");
    check(scan.models.size() == 1 && scan.model("running") != nullptr, "the running model left the library with its drive");
    keep_running_model(scan, before, "running");
    check(scan.models.size() == 1, "it is there twice");
    LibraryScan present;
    present.dirs = {ScannedDir{.path = utf8_path("X:/models"), .exists = true}};
    keep_running_model(present, before, "running");
    keep_running_model(present, before, "");
    check(present.models.empty(), "a model that was deleted from its folder stays in the library");
}

void test_scan_sidecars() {
    const fs::path dir = fresh_dir("infernix-launcher-b-sidecars");
    // DR-904: a gate the engine would refuse is not advertised as one.
    const Json base = {{"alpha_attn_per_layer", {{"1", 1.0}}}, {"generation", {{"source", "test"}}}};
    Json whole      = base;
    whole["gate"]   = {{"layers", {1}}, {"weights", {1.0}}, {"thresholds", {{"off", 0.5}, {"on", 0.6}}}, {"calibration", "rule"}};
    Json no_on      = whole;
    no_on["gate"]["thresholds"] = {{"off", 0.5}};
    Json no_note    = whole;
    no_note["gate"].erase("calibration");
    Json unordered  = whole;
    unordered["gate"]["layers"]  = {3, 2};
    unordered["gate"]["weights"] = {1.0, 1.0};
    write_sidecar(dir / "whole.safetensors", whole, 1);
    write_sidecar(dir / "no_on.safetensors", no_on, 1);
    write_sidecar(dir / "no_note.safetensors", no_note, 1);
    write_sidecar(dir / "unordered.safetensors", unordered, 2);
    const LibraryScan scan = scan_library({dir}, 1);
    std::map<std::string, bool> gated;
    for (const ScannedSidecar& sidecar : scan.sidecars) { gated[sidecar.name] = sidecar.gated; }
    check(gated.size() == 4 && gated["whole"] && !gated["no_on"] && !gated["no_note"] && !gated["unordered"],
          "DR-904: only a gate with its thresholds, note and ordered layers is advertised");
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

void test_old_sidecars_b() {
    const fs::path dir = fresh_dir("infernix-launcher-b-old-sidecar");
    const std::string floats(16, '\0');
    const auto write_old = [&](const char* folder, Json config) {
        write_text(dir / folder / "d.f32.bin", floats);
        write_text(dir / folder / "sidecar.json", config.dump());
    };
    const Json base = {{"format", "ablate-direction-v2"}, {"direction_dtype", "float32"}, {"direction_dim", 4},
                       {"direction_file", "d.f32.bin"}, {"alpha_per_layer", {{"1", 1.0}}}, {"generation", {{"source", "s"}}}};
    // DR-901: wrong-typed fields are that file's problem, not the scan's.
    Json odd      = base;
    odd["direction_layout"] = 5;
    write_old("odd", odd);
    bool threw = false;
    LibraryScan scan;
    try {
        scan = scan_library({dir}, 2);
    } catch (const std::exception&) { threw = true; }
    check(!threw, "DR-901: a legacy sidecar with a wrong-typed field does not end the scan");
    check(scan.old_sidecars.size() == 1 && scan.old_sidecars[0].problem.has_value(), "...and is listed with its problem");

    // DR-903: no generation.source: the engine refuses it, so the converter does not make it (and keeps the original).
    Json no_source = base;
    no_source.erase("generation");
    write_old("nosource", no_source);
    bool refused = false;
    try {
        (void)convert_old_sidecar(dir / "nosource" / "sidecar.json");
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused && fs::exists(dir / "nosource" / "sidecar.json") && !fs::exists(dir / "nosource" / "nosource.safetensors"),
          "DR-903: a sidecar the engine would refuse is not converted, and the original stays");
    Json both = base;
    both["alpha_attn_per_layer"] = {{"1", 1.0}};
    write_old("both", both);
    refused = false;
    try {
        (void)convert_old_sidecar(dir / "both" / "sidecar.json");
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "DR-903: shared and per-lane alpha tables together are refused");
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

// ---------------------------------------------------------------------------------------------------------------
// Aliases, advice, --help cache

void test_aliases_and_advice() {
    // RX-534: no two models share a default alias.
    LibraryScan scan;
    const auto add = [&](const char* key, const char* file) {
        ScannedModel model;
        model.key       = key;
        model.file_name = file;
        model.path      = fs::path("D:/models") / key / file;
        scan.models.push_back(model);
    };
    add("k1", "Foo.infernix");
    add("k2", "Foo.infernix");
    add("k3", "Foo-2.infernix");
    std::set<std::string> aliases;
    for (const ScannedModel& model : scan.models) { aliases.insert(lower(default_alias(scan, model))); }
    check(aliases.size() == 3, "RX-534: three models get three aliases though one is named like another's suffixed alias");
    check(default_alias(scan, scan.models[0]) == "Foo" && default_alias(scan, scan.models[1]) == "Foo-2",
          "...the first keeps the plain name");
    // RX-1251: an explicit id another artifact's configuration holds is never a derived default (a newly installed
    // "Foo" would have advertised the id twice); an artifact's own configuration's id does not move its name.
    const std::map<std::string, std::string> held_elsewhere{{"foo", "k9"}};
    std::set<std::string> distinct;
    for (const ScannedModel& model : scan.models) {
        const std::string alias = lower(default_alias(scan, model, held_elsewhere));
        check(alias != "foo", "RX-1251: no derived alias takes another configuration's explicit id");
        distinct.insert(alias);
    }
    check(distinct.size() == 3 && default_alias(scan, scan.models[0], held_elsewhere) == "Foo-2" &&
              default_alias(scan, scan.models[1], held_elsewhere) == "Foo-3",
          "RX-1251: the derived aliases step past the held id, deterministically");
    check(default_alias(scan, scan.models[0], {{"foo", "k1"}}) == "Foo",
          "RX-1251: an artifact's own configuration's id leaves its name");

    // DR-792 and DR-793: advice from the effective placement and the plan's own host cache size.
    ScannedModel resident;
    resident.key = "r";
    Args offloaded = {"--expert-ram-mib", "2048", "--ram-free-mib", "4096"};
    const Json plan = {{"ram", {{"host_context_bytes", 20ull << 30}, {"ram_free_bytes", 4096ull << 20}}}};
    const PlanFigures figures = plan_figures(plan);
    ResourceFacts facts;
    facts.ram_total     = 64ull << 30;
    facts.ram_available = 8ull << 30;
    const auto titles = [&](const Args& args) {
        std::vector<std::string> out;
        for (const LoadSuggestion& suggestion : suggest_load_fixes("ram", resident, args, figures, facts)) { out.push_back(suggestion.title); }
        return out;
    };
    const auto has = [](const std::vector<std::string>& list, const char* title) {
        return std::find(list.begin(), list.end(), title) != list.end();
    };
    check(has(titles(offloaded), "Leave more RAM free"), "DR-792: a resident artifact asked to offload its experts gets the offload advice");
    check(!has(titles({"--ram-free-mib", "4096"}), "Leave more RAM free"), "...and one that is not asked does not");
    check(has(titles({}), "Shrink the Host prefix cache"), "DR-793: an automatic host cache the plan sized large can be shrunk");
}

void test_help_cache_identity() {
    const fs::path dir = fresh_dir("infernix-launcher-b-help");
    const fs::path serve = dir / "infernix-serve.exe";
    write_text(serve, "build one");
    std::atomic<int> runs{0};
    const auto table = [](const fs::path&) -> std::optional<std::string> {
        return R"({"models": ["inkling2"],
            "kinds": [{"name": "inkling2", "model_type": "inkling2_loop_text", "architecture": "A", "offloaded_experts": false}],
            "options": [{"flag": "--q8-weights", "applies": ["inkling2"], "why": ""}]})";
    };
    ServeHelpCache cache(
        [&](const fs::path&) -> std::optional<std::string> {
            ++runs;
            return std::string("  --max-context N            max context tokens per request\n");
        },
        table);
    (void)cache.get(serve);
    const fs::file_time_type stamp = fs::last_write_time(serve);
    write_text(serve, "build two, longer");
    fs::last_write_time(serve, stamp);
    (void)cache.get(serve);
    check(runs == 2, "RX-543: a build copied over the path with the old write time is asked for its options again");
    (void)cache.get(serve);
    check(runs == 2, "...an unchanged one is not");
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

// IC-D246: at the launcher's start, what earlier updates left in the work folder goes: their zips and unpacked copies,
// under the names the launcher gives them and no others. A rollback folder stays (after a failed copy it can be the only
// whole copy of the old install), and nothing goes while a hand-over may still be running.
void test_update_leftovers() {
    const fs::path work = fresh_dir("infernix-launcher-b-leftovers");
    const std::vector<fs::path> spent = {work / "infernix-2026.12.21-windows-x64.zip", work / "infernix-2026.12.22-windows-x64.zip.part",
                                         work / "infernix-2026.12.21" / "a.dll"};
    const std::vector<fs::path> kept = {work / "rollback-2026.12.21" / "a.dll", work / "infernix-notes" / "mine.txt",
                                        work / "my-backup.zip", work / "infernix-2026.12.21.txt",
                                        work / "infernix-2026.12.21-windows-x64.zip.bak", work / "update-not-installed.txt"};
    const auto reset = [&] {
        for (const auto& list : {spent, kept}) {
            for (const fs::path& path : list) { write_text(path, "x"); }
        }
    };
    reset();
    write_text(work / "apply-update.bat", "rem");
    remove_update_leftovers(work);
    check(std::all_of(spent.begin(), spent.end(), [](const fs::path& path) { return fs::exists(path); }),
          "IC-D246: nothing is removed while a hand-over written just now may still run");
    fs::last_write_time(work / "apply-update.bat", fs::last_write_time(work / "apply-update.bat") - 1h);
    remove_update_leftovers(work);
    for (const fs::path& path : spent) { check(!fs::exists(path), ("IC-D246: left behind: " + path_utf8(path.filename())).c_str()); }
    check(!fs::exists(work / "infernix-2026.12.21"), "IC-D246: ...and the unpacked folder itself");
    for (const fs::path& path : kept) { check(fs::exists(path), ("IC-D246: removed: " + path_utf8(path.filename())).c_str()); }
    remove_update_leftovers(work / "no-such-folder");
    std::error_code ignored;
    fs::remove_all(work, ignored);
}

// ---------------------------------------------------------------------------------------------------------------

// DR-002: the update's hand-over copies the release over the install folder, or, when a copy fails part-way (a file
// the old launcher's folder holds locked), restores every replaced file and removes the added ones.
void test_update_rollback() {
    const fs::path dir     = fresh_dir("infernix-launcher-b-update");
    const fs::path release = dir / "release";
    const fs::path install = dir / "install";
    const auto put = [](const fs::path& path, const std::string& text) {
        fs::create_directories(path.parent_path());
        std::ofstream(path, std::ios::binary) << text;
    };
    const auto text = [](const fs::path& path) {
        std::ifstream in(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };
    const auto reset = [&] {
        std::error_code ignored;
        fs::remove_all(release, ignored);
        fs::remove_all(install, ignored);
        put(install / "a.txt", "old a");
        put(install / "z.txt", "old z");
        put(install / "chats" / "keep.json", "user data");
        put(release / "a.txt", "new a");
        put(release / "z.txt", "new z");
        put(release / "sub" / "new.dll", "new file");
        // Robocopy leaves a file as it is where the new one has the same size and time, as files written within one clock tick have.
        for (const char* name : {"a.txt", "z.txt"}) {
            fs::last_write_time(install / name, fs::last_write_time(release / name) - std::chrono::hours(1));
        }
    };
    reset();
    const std::vector<std::string> added = prepare_update_rollback(release, install, dir / "backup");
    check(added == std::vector<std::string>{"sub\\new.dll"}, "DR-002: the release's new file is listed for a rollback");
    check(text(dir / "backup" / "a.txt") == "old a" && text(dir / "backup" / "z.txt") == "old z" &&
              !fs::exists(dir / "backup" / "chats"),
          "DR-002: only the files the release replaces are backed up");
#ifdef _WIN32
    bool old_robocopy = false; // one that does not know /IM, as an older Windows 10's
    const auto run = [&](const std::vector<std::string>& files_added, std::uint32_t wait_pid = 4294967293u /* none */) {
        UpdateHandOver hand_over;
        hand_over.wait_pid     = wait_pid;
        hand_over.release      = path_utf8(release);
        hand_over.install      = path_utf8(install);
        hand_over.backup       = path_utf8(dir / "backup");
        hand_over.added        = files_added;
        hand_over.start_old    = "echo old>\"" + path_utf8(dir / "restarted") + "\"";
        hand_over.retries      = 0;
        hand_over.wait_seconds = 0;
        hand_over.version      = "2026.12.25";
        hand_over.failed_note  = path_utf8(dir / "100% not installed.txt");
        hand_over.unpacked     = path_utf8(dir / "unpacked 100%");
        hand_over.zip          = path_utf8(dir / "release.zip");
        put(dir / "unpacked 100%" / "a.txt", "x");
        put(dir / "release.zip", "x");
        const fs::path script  = dir / "apply-update.bat";
        std::string text = update_hand_over_script(hand_over);
        for (std::size_t at = 0; old_robocopy && (at = text.find(" /IM ", at)) != std::string::npos;) { text.replace(at, 5, " /NOSUCHOPTION "); }
        std::ofstream(script, std::ios::binary) << text;
        return std::system(("cmd /d /c \"\"" + path_utf8(script) + "\"\"").c_str());
    };
    const fs::path note = dir / "100% not installed.txt";
    // A locked file fails the copy after a.txt was replaced: everything comes back, and the launcher that starts again
    // can say so.
    {
        const HANDLE locked = CreateFileW((install / "z.txt").wstring().c_str(), GENERIC_READ, 0, nullptr,
                                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        check(locked != INVALID_HANDLE_VALUE, "DR-002: the test could not lock a file");
        const int code = run(added);
        CloseHandle(locked);
        check(code == 2 && !fs::exists(dir / "restarted") && fs::exists(dir / "backup" / "a.txt"),
              "a failed rollback must preserve the backup without restarting");
        check(text(install / "a.txt") == "old a" && text(install / "z.txt") == "old z" &&
                  !fs::exists(install / "sub" / "new.dll") && text(install / "chats" / "keep.json") == "user data",
              "DR-002: a failed copy left a mixed install instead of the old one");
        const std::optional<std::string> left = take_failed_update(note);
        check(left && left->starts_with("2026.12.25 rollback failed"),
              ("a rolled-back update leaves no note of the version: " + left.value_or("none")).c_str());
        check(fs::exists(dir / "release.zip") && fs::exists(dir / "unpacked 100%"),
              "IC-D246: a failed update keeps what it fetched");
        check(!fs::exists(note) && !take_failed_update(note), "the note is read once");
    }
    // Only the forward source is locked, so restoration can complete.
    reset();
    (void)prepare_update_rollback(release, install, dir / "backup");
    {
        const HANDLE locked = CreateFileW((release / "z.txt").wstring().c_str(), GENERIC_READ, 0, nullptr,
                                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        check(locked != INVALID_HANDLE_VALUE, "could not lock the release source");
        const int code = run(added);
        CloseHandle(locked);
        check(code == 1 && fs::exists(dir / "restarted") && text(install / "a.txt") == "old a" &&
                  !fs::exists(install / "sub" / "new.dll"), "a successful rollback must restore and restart");
        (void)take_failed_update(note);
    }
    // Unlocked, the release replaces the old files, keeps the user's and drops the backup.
    reset();
    (void)prepare_update_rollback(release, install, dir / "backup");
    check(run(added) == 0, "DR-002: an update copy that succeeds did not exit 0");
    check(text(install / "a.txt") == "new a" && text(install / "z.txt") == "new z" &&
              text(install / "sub" / "new.dll") == "new file" && text(install / "chats" / "keep.json") == "user data" &&
              !fs::exists(dir / "backup"),
          "DR-002: a successful update did not install the release and drop the backup");
    check(!fs::exists(note), "an update that was installed leaves a note that it was not");
    reset();
    (void)prepare_update_rollback(release, install, dir / "backup");
    old_robocopy = true;
    check(run(added) == 0 && text(install / "a.txt") == "new a" && text(install / "z.txt") == "new z",
          "a robocopy that does not know /IM installs no update");
    old_robocopy = false;
    (void)fs::remove(note);
    check(!fs::exists(dir / "release.zip") && !fs::exists(dir / "unpacked 100%"),
          "IC-D246: an installed update leaves its zip and its unpacked copy behind");

    // IC-D336: a changed file with the size and the time of the old one is copied all the same, and put back.
    const auto same_times = [&] {
        for (const char* name : {"a.txt", "z.txt"}) { fs::last_write_time(install / name, fs::last_write_time(release / name)); }
        (void)prepare_update_rollback(release, install, dir / "backup");
    };
    reset();
    same_times();
    check(run(added) == 0 && text(install / "a.txt") == "new a" && text(install / "z.txt") == "new z",
          "IC-D336: an update leaves out a changed file of the old one's size and time");
    reset();
    same_times();
    {
        const HANDLE locked = CreateFileW((install / "z.txt").wstring().c_str(), GENERIC_READ, 0, nullptr,
                                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        check(run(added) == 2, "IC-D336: the locked file did not fail the copy");
        CloseHandle(locked);
        check(text(install / "a.txt") == "old a", "IC-D336: a rollback leaves a replaced file of the new one's size and time");
    }
    (void)take_failed_update(note);

    // The script waits for the launcher to exit, whatever tools come first in PATH: here a `find` that never finds.
    {
        reset();
        (void)prepare_update_rollback(release, install, dir / "backup");
        const fs::path tools = dir / "tools";
        for (const char* name : {"find.bat", "tasklist.bat", "timeout.bat", "robocopy.bat", "chcp.bat"}) {
            put(tools / name, "@exit /b 1\r\n");
        }
        wchar_t path[32768];
        const DWORD length = GetEnvironmentVariableW(L"PATH", path, 32768);
        check(length > 0 && length < 32768, "the test could not read PATH");
        SetEnvironmentVariableW(L"PATH", (tools.wstring() + L";" + path).c_str());
        STARTUPINFOW startup{};
        startup.cb = sizeof(startup);
        PROCESS_INFORMATION process{};
        std::wstring line = L"ping.exe -n 4 127.0.0.1";
        check(CreateProcessW(nullptr, line.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &startup, &process),
              "the test could not start a process to wait for");
        const int code = run(added, process.dwProcessId);
        const bool ended = WaitForSingleObject(process.hProcess, 0) == WAIT_OBJECT_0;
        TerminateProcess(process.hProcess, 0);
        CloseHandle(process.hThread);
        CloseHandle(process.hProcess);
        SetEnvironmentVariableW(L"PATH", path);
        check(ended, "the update did not wait for the launcher to exit with another `find` first in PATH");
        check(code == 0 && text(install / "a.txt") == "new a", "...nor was it installed with other tools first in PATH");
    }
#endif
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

} // namespace

int main() {
    const infernix::test::OwnTempDirectory own_temp;
    test_script_quoting_and_operators();
    test_download_retries();
    test_script_environment();
    test_script_surroundings();
    test_script_artifact_match();
    test_hub_listing();
    test_download_enqueue();
    test_download_identity();
    test_download_resume_and_commit();
    test_model_updates_b();
    test_restart_arguments();
    test_scan_caches();
    test_scan_sidecars();
    test_running_model_outlives_its_folder();
    test_old_sidecars_b();
    test_aliases_and_advice();
    test_help_cache_identity();
    test_update_leftovers();
    test_update_rollback();
    if (failures != 0) {
        std::cerr << failures << " launcher-b checks failed\n";
        return 1;
    }
    return 0;
}
