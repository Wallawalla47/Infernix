// infernix-launcher: launch-parameter edits, serve log and --help parsing, the --help cache, the
// server's log files, artifact, n-gram volume and LoRA adapter recognition, the Hub's adapter search,
// default launch parameters, the router's drain-then-switch order, the advice for loads that do not
// fit, the event log, GitHub's release answer and the exit-status wording.

#include "launcher/args.h"
#include "launcher/artifact_scan.h"
#include "launcher/chats.h"
#include "launcher/downloads.h"
#include "launcher/event_log.h"
#include "launcher/events.h"
#include "launcher/hf_hub.h"
#include "launcher/http_access.h"
#include "launcher/launch_script.h"
#include "launcher/launcher.h"
#include "launcher/load_advice.h"
#include "launcher/log_buffer.h"
#include "launcher/model_defaults.h"
#include "launcher/option_support.h"
#include "launcher/process.h"
#include "launcher/proxy.h"
#include "launcher/router.h"
#include "serve/session_end.h"
#include "launcher/routing.h"
#include "launcher/serve_help.h"
#include "launcher/sha256.h"
#include "launcher/store.h"
#include "launcher/supervisor.h"
#include "launcher/telemetry.h"
#include "launcher/updates.h"
#include "launcher/usage.h"
#include "launcher/util.h"

#include "infernix/option_table.h"
#include "test_temp_path.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstring>
#include <filesystem>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include <fstream>
#include <future>
#include <iostream>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <csignal>
#include <utility>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

using namespace infernix::launcher;
using namespace std::chrono_literals;

// The option table infernix-serve gives (--option-table): the Engine's own, so these checks hold the launcher to it.
// The options that also need the artifact's vision component (option_support.cpp's kNeedsVision).
const std::vector<std::string> kNeedsVisionFlags = {"--vision",          "--vision-offload",  "--vision-max-merged",
                                                    "--media-cache-mib", "--media-live-mib", "--media-preprocess-threads"};

const OptionTable& serve_table() {
    static const OptionTable table = [] {
        std::optional<OptionTable> parsed = parse_option_table(infernix::option_table_json());
        if (!parsed) { std::abort(); }
        return *parsed;
    }();
    return table;
}

int failures = 0;

void check(bool condition, const char* message) {
    if (condition) { return; }
    std::cerr << "FAILED: " << message << '\n';
    ++failures;
}

bool contains(const Args& args, std::initializer_list<std::string> sequence) {
    return std::search(args.begin(), args.end(), sequence.begin(), sequence.end()) != args.end();
}

void test_args() {
    Args args = {"--max-context", "8192", "--kv-dtype", "int8", "--max-context", "4096", "--preserve-thinking"};
    set_flag(args, "--max-context", "262144");
    check((args == Args{"--max-context", "262144", "--kv-dtype", "int8", "--preserve-thinking"}),
          "set_flag replaces the first occurrence in place and drops later duplicates");
    set_flag(args, "--spec", "auto");
    check(contains(args, {"--spec", "auto"}), "set_flag appends an absent flag");
    remove_flag(args, "--preserve-thinking");
    check(!has_flag(args, "--preserve-thinking"), "remove_flag removes a switch");
    // A bare --tolerant-tool-calls (NInfer's form, and configurations saved before it took on|off) meant on.
    Args former = {"--tolerant-tool-calls", "--kv-dtype", "int8", "--tolerant-tool-calls"};
    complete_former_switches(former);
    check((former == Args{"--tolerant-tool-calls", "on", "--kv-dtype", "int8", "--tolerant-tool-calls", "on"}),
          "a bare former switch takes the value it meant, before a flag and at the end");
    Args valued = {"--tolerant-tool-calls", "off", "--tolerant-tool-calls=on"};
    complete_former_switches(valued);
    check((valued == Args{"--tolerant-tool-calls", "off", "--tolerant-tool-calls=on"}),
          "a former switch given a value keeps it");
    // IC-D469: an option's value that reads like a former switch stays a value.
    const TakesValue arity = [](std::string_view flag) -> std::optional<bool> { return flag != "--vision"; };
    Args owned = {"--thinking-budget-message", "--tolerant-tool-calls", "--max-context", "8192",
                  "--thinking-budget-message=--tolerant-tool-calls"};
    const Args as_saved = owned;
    complete_former_switches(owned, arity);
    check(owned == as_saved, "IC-D469: a value that looks like a former switch gets no value of its own");
    Args mixed = {"--vision", "--tolerant-tool-calls", "--tolerant-tool-calls", "off"};
    complete_former_switches(mixed, arity);
    const Args completed = mixed;
    complete_former_switches(mixed, arity);
    check((completed == Args{"--vision", "--tolerant-tool-calls", "on", "--tolerant-tool-calls", "off"}) &&
              mixed == completed,
          "IC-D469: a former switch is completed once");
    // infernix-serve takes no `--flag=value`: it is split, except where it is a value itself or the flag takes none.
    const auto takes = [](std::string_view flag) -> std::optional<bool> {
        if (flag == "--vision") { return false; }
        if (flag == "--max-context" || flag == "--log-file" || flag == "--chat-template") { return true; }
        return std::nullopt;
    };
    Args equals = {"--max-context=65536", "--log-file", "--a=b", "--vision=on", "--chat-template=C:/a=b.jinja", "--unknown=", "plain=1", "--vision"};
    split_equals_forms(equals, takes);
    check((equals == Args{"--max-context", "65536", "--log-file", "--a=b", "--vision=on", "--chat-template", "C:/a=b.jinja", "--unknown", "",
                          "plain=1", "--vision"}),
          "the = form becomes two arguments");
    remove_flag(args, "--kv-dtype");
    check(!has_flag(args, "--kv-dtype") && std::find(args.begin(), args.end(), "int8") == args.end(),
          "remove_flag removes a flag with its value");
    check(flag_value({"--draft-tokens=auto"}, "--draft-tokens") == "auto", "flag_value reads --flag=value");
    check(flag_value({"--max-context", "auto", "--kv-dtype", "int8", "--max-context", "250000"}, "--max-context") ==
                  "250000" &&
              !context_auto({"--max-context", "auto", "--max-context", "250000"}) &&
              context_length({"--max-context=4096", "--max-context", "250000"}) == 250000,
          "a repeated flag's value is its last, as infernix-serve parses it");
    check(context_length({"--max-context", "240000"}) == 240000, "context_length reads --max-context");
    check(context_length({}) == 8192, "context_length falls back to infernix-serve's default");
    check(context_length({"--max-context", "auto"}) == 0 && context_auto({"--max-context", "auto"}) &&
              !context_auto({"--max-context", "240000"}) && !context_auto({}),
          "--max-context auto is the server's to size");

    Args managed = {"--port", "9000", "--any-model-name", "--kv-dtype", "int8", "--model-id", "x", "--host", "0.0.0.0"};
    const std::vector<std::string> removed = strip_managed_flags(managed);
    check((managed == Args{"--kv-dtype", "int8"}), "managed flags and their values are stripped");
    check(removed.size() == 4, "every stripped flag is reported");

    check(windows_quote("plain") == "plain", "plain arguments stay bare");
    check(windows_quote("C:\\Program Files\\x.infernix") == "\"C:\\Program Files\\x.infernix\"", "spaces are quoted");
    check(windows_quote("a\"b") == "\"a\\\"b\"", "quotes are escaped");
    check(windows_quote("C:\\my dir\\") == "\"C:\\my dir\\\\\"", "a trailing backslash is doubled before the quote");
    check(windows_quote("") == "\"\"", "an empty argument is kept");
    check(batch_command_line({"plain", "a b"}) == "plain \"a b\"", "a batch line quotes as a program's");
    check(batch_command_line({"R&D\\"}) == "\"R&D\\\\\"", "cmd's metacharacters are quoted, even with no space");
    // The first argument's inner quote leaves cmd in its quotes at each later opening one.
    check(batch_command_line({"a\"b&c", "R&D", "x|y"}) == "\"a\\\"b^&c\" \"R^&D\" \"x^|y\"",
          "metacharacters the line's quotes leave outside cmd's are escaped");
}

// The update hand-over's command line (audit 2026-11-18 F-5): cmd /d /s /c ""script"" runs a batch file from a folder
// whose name holds a space, parentheses and & (a plain /c "script" split it at the first space and ran nothing).
void test_batch_spawn() {
    check(windows_command_line("C:\\Program Files\\x.exe", {"a b", "c"}) == "\"C:\\Program Files\\x.exe\" \"a b\" c",
          "windows_command_line quotes the program and each argument");
    const std::string script = "C:\\Users\\Jo Bloggs (work) & co\\Infernix\\apply-update.bat";
    check(cmd_batch_command_line("C:\\Windows\\System32\\cmd.exe", script) ==
              "C:\\Windows\\System32\\cmd.exe /d /s /c \"\"" + script + "\"\"",
          "cmd_batch_command_line wraps the script in one outer quote pair for /s");
#ifdef _WIN32
    const std::filesystem::path folder =
        std::filesystem::temp_directory_path() / ("infernix launcher (spawn) & test " + std::to_string(GetCurrentProcessId()));
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    const std::filesystem::path marker = folder / "ran.txt";
    {
        std::ofstream bat(folder / "apply-update.bat", std::ios::binary);
        bat << "@echo off\r\necho ran> \"%~dp0ran.txt\"\r\n";
    }
    wchar_t system[MAX_PATH] = {};
    const UINT length        = GetSystemDirectoryW(system, MAX_PATH);
    const std::filesystem::path cmd = std::filesystem::path(std::wstring(system, length)) / L"cmd.exe";
    const bool spawned = spawn_detached_command_line(
        cmd, cmd_batch_command_line(path_utf8(cmd), path_utf8(folder / "apply-update.bat")));
    const auto limit = std::chrono::steady_clock::now() + 60s; // a busy PC; it ends as soon as the file is there
    while (spawned && !std::filesystem::exists(marker) && std::chrono::steady_clock::now() < limit) {
        std::this_thread::sleep_for(20ms);
    }
    check(spawned && std::filesystem::exists(marker), "a batch file in a folder with ( ) & did not run");
    std::this_thread::sleep_for(200ms); // cmd has closed the file
    std::error_code ignored;
    std::filesystem::remove_all(folder, ignored);
#endif
}

// A child's variable that names itself as %NAME% has the launcher's own value there, read when the child starts; one that the
// launcher does not have is nothing, and other text between percent signs stays.
void test_child_adds_to_the_launchers_variable() {
    const auto set = [](const char* value) {
#ifdef _WIN32
        (void)_putenv_s("INFERNIX_OWN_TEST", value);
#else
        (void)setenv("INFERNIX_OWN_TEST", value, 1);
#endif
    };
    const auto seen = [](const EnvOverlay& env) {
#ifdef _WIN32
        const auto run = run_capture("C:\\Windows\\System32\\cmd.exe", {"/d", "/c", "set INFERNIX_OWN_TEST"}, 30s, env);
#else
        const auto run = run_capture("/bin/sh", {"-c", "echo \"INFERNIX_OWN_TEST=$INFERNIX_OWN_TEST\""}, 30s, env);
#endif
        return run ? trim(run->output) : std::string("not run");
    };
    const EnvOverlay adds = {{"INFERNIX_OWN_TEST", "%INFERNIX_OWN_TEST%;/opt/tools"}};
    set("first");
    check(seen(adds) == "INFERNIX_OWN_TEST=first;/opt/tools", ("a child adds to the launcher's value, got " + seen(adds)).c_str());
    set("second");
    check(seen(adds) == "INFERNIX_OWN_TEST=second;/opt/tools", "...of the time it starts");
    set("");
    check(seen(adds) == "INFERNIX_OWN_TEST=;/opt/tools", "...which may be none");
    check(seen({{"INFERNIX_OWN_TEST", "%PATH% 50%"}}) == "INFERNIX_OWN_TEST=%PATH% 50%", "another name between percent signs is text");
}

// IC-D244: an environment value of an exported batch file is data. A quotation mark in it ended cmd's quotes, and what
// stood after the next & | < > was run as a command. The export's own SET lines and the line shown for pasting are run
// by cmd here, and the export is read back.
void test_batch_environment_is_data() {
    const std::vector<std::string> values = {"a\"&echo hit>pwned.txt&rem \"", "$HOME\"&{;", "x\" | echo hit>pwned.txt", "\"a^b\" 50% (c)",
                                             "plain R&D <x> a^b"};
    EnvVars env;
    for (std::size_t i = 0; i < values.size(); ++i) { env.emplace_back("IC_D244_" + std::to_string(i), values[i]); }
    env.emplace_back("IC_D244\"&echo>pwned.txt&rem", "1");
    const std::string script = write_launch_script(ScriptShell::Cmd, "C:\\i\\infernix-serve.exe", "D:\\m.infernix", {}, env, "m");

    const auto read = parse_launch_script(script, ScriptShell::Cmd, {});
    check(read.size() == 1 && read[0].env == env, "IC-D244: the exported environment reads back as it was set");
    const auto refused = [](const EnvVars& bad) {
        try {
            (void)write_launch_script(ScriptShell::Cmd, "C:\\i\\infernix-serve.exe", "D:\\m.infernix", {}, bad, "m");
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    check(refused({{"A", "1\necho hit"}}) && refused({{"A\r", "1"}}), "IC-D244: no batch file holds a value with a line break");
    check(refused({{"A", "\"%A%\""}}), "...nor a quotation mark beside the computer's own value, which would stand outside cmd's quotes");
#ifdef _WIN32
    const std::filesystem::path folder =
        std::filesystem::temp_directory_path() / ("infernix-d244-" + std::to_string(GetCurrentProcessId()));
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    {
        std::ofstream bat(folder / "run.bat", std::ios::binary);
        bat << "@echo off\r\ncd /d \"%~dp0\"\r\nsetlocal\r\n";
        std::istringstream lines(script);
        for (std::string line; std::getline(lines, line);) {
            if (line.starts_with("set ")) { bat << line << '\n'; }
        }
        bat << "set IC_D244_>exported.txt\r\nendlocal\r\n";
        // The line shown for pasting, followed here by a command of its own that shows what was set.
        const std::string shown = runnable_command_line({{"IC_D244_0", values[0]}}, {"rem"});
        bat << shown.substr(0, shown.rfind("rem")) << "set IC_D244_0>pasted.txt\r\n";
        bat << "echo done>done.txt\r\n";
    }
    wchar_t system[MAX_PATH] = {};
    const UINT length        = GetSystemDirectoryW(system, MAX_PATH);
    const std::filesystem::path cmd = std::filesystem::path(std::wstring(system, length)) / L"cmd.exe";
    // In no console of its own (test_batch_spawn has that): of two copies of this test in step, one's cmd ended there unheard.
    const std::optional<CaptureResult> run = run_capture(cmd, {"/d", "/c", ".\\run.bat"}, 60s, {}, folder);
    const auto text = [&](const char* name) {
        std::ifstream in(folder / name, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), {});
    };
    check(run && std::filesystem::exists(folder / "done.txt"),
          ("IC-D244: the batch file ran, got " + (run ? std::to_string(run->exit_code) + " " + run->output : std::string("nothing"))).c_str());
    check(!std::filesystem::exists(folder / "pwned.txt"), "IC-D244: a value's text ran as a command");
    for (std::size_t i = 0; i < values.size(); ++i) {
        const std::string expected = "IC_D244_" + std::to_string(i) + "=" + values[i] + "\r\n";
        check(text("exported.txt").find(expected) != std::string::npos,
              ("IC-D244: cmd set the exported value as written: " + values[i]).c_str());
    }
    check(text("pasted.txt").find("IC_D244_0=" + values[0]) != std::string::npos,
          "IC-D244: cmd set the pasted line's value as written");
    std::error_code ignored;
    std::filesystem::remove_all(folder, ignored);
#endif
}

// Host and Origin checks of the management API (audit 2026-11-18 F-1): a DNS name that begins "127." is not this
// computer, so a DNS-rebound page on 127.evil.com is refused in Host and in Origin.
void test_http_access() {
    check(!loopback_host("127.evil.com"), "127.evil.com is not loopback");
    check(!loopback_host("127.0.0.1.evil.com"), "a dotted name past an address is not loopback");
    check(loopback_host("127.0.0.1") && loopback_host("127.1.2.3") && loopback_host("localhost") &&
              loopback_host("a.localhost") && loopback_host("::1") && loopback_host("::ffff:127.0.0.1"),
          "numeric 127/8, localhost and its subdomains, ::1 and mapped 127 are loopback");
    check(authority_host("127.evil.com:8000") == "127.evil.com" && authority_host("[::1]:80") == "::1",
          "authority_host drops the port and the brackets");
    check(page_refusal("127.evil.com:8000", "", "", false).has_value(), "Host 127.evil.com is refused");
    check(page_refusal("127.0.0.1:8000", "http://127.evil.com:8000", "", false).has_value(),
          "Origin 127.evil.com is refused beside a numeric Host");
    check(!page_refusal("127.0.0.1:8000", "http://127.0.0.1:8000", "", false) &&
              !page_refusal("localhost:8000", "http://localhost:8000", "same-origin", false) &&
              !page_refusal("[::1]:8000", "", "", false),
          "the launcher's own page by address or localhost is allowed");
    check(!page_refusal("box.lan:8000", "", "", true) && page_refusal("box.lan:8000", "", "", false).has_value(),
          "a DNS Host needs an admin key");
    check(page_refusal("127.0.0.1:8000", "http://evil.example", "", true).has_value(),
          "another page's Origin is refused even with an admin key");
    // IC-D299: an image or a link sends no Origin; the browser names where it stands.
    check(page_refusal("127.0.0.1:8000", "", "cross-site", true).has_value() &&
              page_refusal("127.0.0.1:8000", "", "same-site", false).has_value(),
          "another page's image or link is refused, with an admin key too");
    check(!page_refusal("127.0.0.1:8000", "", "none", false) && !page_refusal("192.168.1.20:8000", "", "", false),
          "a typed address, and a browser that sends no Sec-Fetch-Site over plain HTTP, are allowed");
    // IC-D317: a page on another local port is another page. The UI's development server forwards its own page's requests.
    check(page_refusal("127.0.0.1:8000", "http://localhost:3000", "same-site", false).has_value() &&
              page_refusal("127.0.0.1:8000", "http://localhost:3000", "", false).has_value(),
          "a page on another local port is refused");
    check(!page_refusal("127.0.0.1:8000", "http://localhost:5173", "same-origin", false) &&
              page_refusal("127.0.0.1:8000", "http://evil.example", "same-origin", false).has_value(),
          "the web UI's development server on this computer is allowed, one elsewhere is not");
}

// IC-D198, D303: who counts as this computer. A computer that calls its own LAN address has that address as its source;
// what a proxy on this computer forwards comes from anywhere.
void test_who_is_this_computer() {
    check(from_this_computer("127.0.0.1", "127.0.0.1", false) && from_this_computer("::1", "::1", false),
          "a loopback peer is this computer");
    check(from_this_computer("192.168.1.20", "192.168.1.20", false),
          "IC-D198: a peer with the address it called is this computer, calling its own LAN address");
    check(!from_this_computer("192.168.1.30", "192.168.1.20", false), "another computer of the network is not");
    check(!from_this_computer("", "", false), "two unknown addresses are not one");
    check(!from_this_computer("127.0.0.1", "127.0.0.1", true) && !from_this_computer("192.168.1.20", "192.168.1.20", true),
          "IC-D303: a forwarded request is another computer's, by either address");
    // The half of page_refusal that /v1 uses with CORS off (IC-D305).
    check(from_other_page("127.0.0.1:1234", "", "cross-site") && from_other_page("127.0.0.1:1234", "", "same-site") &&
              from_other_page("127.0.0.1:1234", "http://evil.example", "") && from_other_page("127.0.0.1:1234", "null", ""),
          "another page is one by its Sec-Fetch-Site or its Origin");
    check(!from_other_page("192.168.1.20:1234", "http://192.168.1.20:1234", "") &&
              !from_other_page("127.0.0.1:1234", "http://localhost:5173", "same-origin") &&
              !from_other_page("127.0.0.1:1234", "", "none") && !from_other_page("127.0.0.1:1234", "", ""),
          "the server's own page, the development server, a typed address and a program are none");
    check(!page_refusal("192.168.1.20:1234", "http://192.168.1.20:1234", "", false) &&
              page_refusal("192.168.1.20:1234", "http://evil.example", "", false).has_value(),
          "IC-D299 by the LAN address: another page's POST names its Origin and is refused");
}

// IC-D318: what a request or a server's output holds cannot command the terminal the line is printed on.
void test_one_line() {
    const std::string nul("a\x00z", 3);
    check(one_line("a\x1b[2Jb\r\nc\td\x7f" "e") == "a [2Jb  c d e" && one_line(nul) == "a z",
          "IC-D318: C0 and DEL are spaces");
    check(one_line("a\xc2\x9b" "31m \xc3\xa9 \xc2\xa9") == "a 31m \xc3\xa9 \xc2\xa9",
          "IC-D318: C1 too (U+009B starts a sequence), and other letters stay");
    EventRecord record;
    record.level    = "warn";
    record.category = "api";
    record.message  = "GET /v1/models/\x1b[2J";
    check(format_event_line(record).find('\x1b') == std::string::npos, "IC-D318: no event line carries an escape");
}

// IC-D196: the window a sign-out or a shutdown is told to, driven by the messages Windows sends (no session ends).
void test_session_end_window() {
#ifdef _WIN32
    using infernix::serve::SessionEndWindow;
    std::atomic<int> stops{0};
    std::atomic<bool> saving{false};
    const auto reason = [](HWND window) {
        wchar_t text[256] = {};
        DWORD length      = 256;
        return ShutdownBlockReasonQuery(window, text, &length) != FALSE ? std::wstring(text) : std::wstring();
    };
    std::wstring while_stopping;
    HWND window = nullptr;
    {
        const SessionEndWindow session(
            [&] {
                std::this_thread::sleep_for(100ms);
                while_stopping = reason(window);
                ++stops;
            },
            [&] { return saving.load(); }, {.title = L"Infernix test"});
        window = session.window();
        check(window != nullptr && IsWindowVisible(window) == FALSE, "the window exists and is never shown");
        // A message-only window would get no broadcast: this one is among the desktop's top-level windows.
        bool top_level = false;
        for (HWND other = nullptr; (other = FindWindowExW(nullptr, other, L"InfernixSessionEnd", nullptr)) != nullptr;) {
            top_level = top_level || other == window;
        }
        check(top_level, "the window is a top-level one");

        check(SendMessageW(window, WM_QUERYENDSESSION, 0, 0) == TRUE, "a shutdown is never refused");
        check(reason(window).empty(), "with nothing to save, Windows is asked for no time");
        SendMessageW(window, WM_ENDSESSION, FALSE, 0);
        check(stops == 0, "a cancelled shutdown stops nothing");

        saving = true;
        check(SendMessageW(window, WM_QUERYENDSESSION, 0, 0) == TRUE, "nor while a cache is saved");
        check(!reason(window).empty(), "while a prefix cache is to be saved, Windows is told why to wait");
        SendMessageW(window, WM_ENDSESSION, FALSE, 0);
        check(reason(window).empty() && stops == 0, "a cancelled shutdown takes the reason back");

        check(SendMessageW(window, WM_QUERYENDSESSION, 0, 0) == TRUE, "");
        SendMessageW(window, WM_ENDSESSION, TRUE, ENDSESSION_LOGOFF);
        check(stops == 1, "the stop has run when the message returns: Windows may end the process then");
        check(!while_stopping.empty() && reason(window).empty(), "the reason holds while it stops, and no longer");
        SendMessageW(window, WM_ENDSESSION, TRUE, 0);
        check(stops == 1, "the program is stopped once");
    }
    check(IsWindow(window) == FALSE, "the window ends with its owner");
#endif
}

// IC-D293, infernix-serve's half (the vendored server's stop grace): a stop waits for the answers being made, and for no
// client that has not sent its request.
void test_a_server_stop_waits_for_its_answers_only() {
    httplib::Server server;
    server.set_stop_grace(1s);
    std::atomic<bool> asked{false};
    server.Get("/slow", [&](const httplib::Request&, httplib::Response& response) {
        asked = true;
        std::this_thread::sleep_for(3s);
        response.set_content("done", "text/plain");
    });
    server.Post("/slow", [](const httplib::Request&, httplib::Response&) {});
    const int port = server.bind_to_any_port("127.0.0.1");
    std::thread listener([&] { (void)server.listen_after_bind(); });
    server.wait_until_ready();
    std::string answer;
    std::thread client([&] {
        httplib::Client http("127.0.0.1", port);
        if (const auto result = http.Get("/slow")) { answer = result->body; }
    });
    // A request whose body comes one byte at a time, within every read limit.
    const socket_t dripping = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in to{};
    to.sin_family      = AF_INET;
    to.sin_port        = htons(static_cast<std::uint16_t>(port));
    to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    check(connect(dripping, reinterpret_cast<const sockaddr*>(&to), sizeof(to)) == 0, "the dripping client connects");
    const std::string head = "POST /slow HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 1000\r\n\r\n";
    (void)::send(dripping, head.data(), static_cast<int>(head.size()), 0);
    std::atomic<bool> stopped{false};
    std::thread drip([&] {
        for (int i = 0; i < 30 && !stopped; ++i) { // 15 s at most: a stop that waits for it returns then
#ifdef MSG_NOSIGNAL
            (void)::send(dripping, " ", 1, MSG_NOSIGNAL);
#else
            (void)::send(dripping, " ", 1, 0);
#endif
            std::this_thread::sleep_for(500ms);
        }
    });
    for (int i = 0; i < 100 && !asked; ++i) { std::this_thread::sleep_for(20ms); }
    const auto began = std::chrono::steady_clock::now();
    server.stop();
    listener.join();
    const auto took = std::chrono::steady_clock::now() - began;
    stopped = true;
    client.join();
    drip.join();
    httplib::detail::close_socket(dripping);
    check(answer == "done", "IC-D293: an answer that takes longer than the grace is still sent");
    check(took < 8s, "IC-D293: the stop does not wait for a client that sends its body in drips");
}

void test_records() {
    const auto info = parse_serve_record("2026-10-30 11:55:04.605  INFO  build windows-2026.10.18");
    check(info && info->level == "info" && info->message == "build windows-2026.10.18", "INFO record");
    const auto warn = parse_serve_record("2026-10-30 11:55:07.233  WARN  engine | n-gram volume reads are slow");
    check(warn && warn->level == "warn" && warn->message == "engine | n-gram volume reads are slow", "WARN record");
    const auto debug = parse_serve_record("2026-10-30 11:55:04.637  DEBUG initializing CUDA");
    check(debug && debug->level == "debug" && debug->message == "initializing CUDA", "DEBUG record (one space)");
    check(!parse_serve_record("E:\\x.cpp:688: CUDA_CHECK(cudaMemcpyAsync) failed"), "a crash line is not a record");
    // infernix-serve's --log-file writes "[stamp] [level] text" (an attached server's log is read from it).
    const auto filed = parse_serve_record("[2026-10-30 11:55:07.233] [warning] engine | n-gram volume reads are slow");
    check(filed && filed->level == "warn" && filed->message == "engine | n-gram volume reads are slow" &&
              warn && filed->t == warn->t,
          "a --log-file record reads as its console form");
    const auto filed_info = parse_serve_record("[2026-10-30 11:55:04.605] [info] build windows-2026.10.18");
    check(filed_info && filed_info->level == "info" && filed_info->message == "build windows-2026.10.18",
          "a --log-file Info record");
    check(!parse_serve_record("[2026-10-30 11:55:04.605] [nonsense] x"), "an unknown level in a --log-file line");
    check(strip_ansi("\x1b[1mbold\x1b[0m\r") == "bold", "ANSI sequences are stripped");
}

void test_help() {
    const std::string help =
        "usage: infernix-serve <model.infernix> [options]\n"
        "\n"
        "Serves the OpenAI Responses/Chat Completions and Anthropic Messages APIs.\n"
        "  --help, -h                 show this help and exit\n"
        "\n"
        "MODEL & CONTEXT\n"
        "  --max-context N            max context tokens per request (default 8192)\n"
        "  --use-original-int8-prefill-kernel\n"
        "                             prefill INT8 KV with the original prompt kernel at\n"
        "                             the requested chunk\n"
        "  --reproducible             run the reproducible route\n"
        "  --spec auto|off|mtp|dflash|dflash2\n"
        "                             speculative decoding\n"
        "\n"
        "NOTES\n"
        "  --reproducible forces the reproducible kernels.\n";
    const ServeOptions serve{.found = true, .options = parse_serve_help(help)};
    const std::vector<ServeOption>& options = serve.options;
    check(options.size() == 5, "five options parsed (a NOTES line naming one again is not another)");
    check(serve.takes_value("--reproducible") == false, "the first listing gives the arity");
    if (options.size() == 5) {
        check(options[0].flag == "--help" && !options[0].arg, "--help with its alias, no argument");
        check(options[1].flag == "--max-context" && options[1].arg == "N" && options[1].section == "MODEL & CONTEXT",
              "argument and section");
        check(options[2].description == "prefill INT8 KV with the original prompt kernel at the requested chunk",
              "a description on the following lines is joined");
        check(options[3].flag == "--reproducible" && !options[3].arg, "a switch takes no value");
    }
    check(serve.lists_value("--spec", "auto") && serve.lists_value("--spec", "off") &&
              serve.lists_value("--spec", "dflash2"),
          "the first, a middle and the last choice are listed");
    check(!serve.lists_value("--spec", "dflash2x") && !serve.lists_value("--spec", "of") &&
              !serve.lists_value("--max-context", "N|") && !serve.lists_value("--no-such-flag", "off"),
          "a prefix, an unlisted value and an unknown flag are not");
}

void test_help_cache() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "infernix-launcher-test-help";
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
    std::filesystem::create_directories(dir, ignored);
    // Files standing for infernix-serve: the cache keys on the path and the modification time.
    const std::filesystem::path serve = dir / "infernix-serve.exe";
    const std::filesystem::path other = dir / "other-serve.exe";
    write_file_atomic(serve, "x");
    write_file_atomic(other, "x");
    const std::string help = "  --max-context N            max context tokens per request\n";
    // The server's option table, read with its help (a server without one is checked below).
    const auto table = [](const std::filesystem::path&) -> std::optional<std::string> {
        return R"({"models": ["inkling2"],
            "kinds": [{"name": "inkling2", "model_type": "inkling2_loop_text", "architecture": "A", "offloaded_experts": false}],
            "options": [{"flag": "--q8-weights", "applies": ["inkling2"], "why": ""}]})";
    };

    std::atomic<int> runs{0};
    std::atomic<bool> works{false};
    ServeHelpCache cache(
        [&](const std::filesystem::path&) -> std::optional<std::string> {
            ++runs;
            if (!works) { return std::nullopt; }
            return help;
        },
        table);
    const ServeOptions failed = cache.get(serve);
    check(failed.found && failed.options.empty() && failed.error, "a --help that did not run is reported");
    works = true;
    check(cache.get(serve).options.size() == 1 && runs == 2, "a failed run is not kept: the next call runs it again");
    works = false;
    check(cache.get(serve).options.size() == 1 && runs == 2, "a help that lists options is kept");

    // The option table comes with the help that lists options; a server that gives none (a build before the table)
    // leaves it empty, and a malformed one is not a table.
    const std::string table_json = R"({"models": ["qwen35-dense", "inkling2"],
        "kinds": [{"name": "inkling2", "model_type": "inkling2_loop_text", "architecture": "A", "offloaded_experts": false}],
        "options": [{"flag": "--q8-weights", "applies": ["inkling2"], "why": "applies to Inkling 2 artifacts only"}]})";
    std::atomic<int> table_runs{0};
    ServeHelpCache with_table([&](const std::filesystem::path&) -> std::optional<std::string> { return help; },
                              [&](const std::filesystem::path&) -> std::optional<std::string> {
                                  ++table_runs;
                                  return table_json;
                              });
    const ServeOptions tabled = with_table.get(serve);
    check(tabled.option_table.rows.size() == 1 && tabled.option_table.row("--q8-weights") != nullptr &&
              tabled.option_table.row("--q8-weights")->applies == std::vector<std::string>{"inkling2"} &&
              tabled.option_table.row("--lora") == nullptr && table_runs == 1,
          "the option table is read with the help");
    std::atomic<int> no_table_runs{0};
    ServeHelpCache no_table([&](const std::filesystem::path&) -> std::optional<std::string> { return help; },
                            [&](const std::filesystem::path&) -> std::optional<std::string> {
                                ++no_table_runs;
                                return std::nullopt;
                            });
    const ServeOptions untabled = no_table.get(serve);
    check(untabled.option_table.rows.empty() && untabled.error && untabled.error->find("--option-table") != std::string::npos,
          "a server without the option table is an error");
    (void)no_table.get(serve);
    check(no_table_runs == 2, "a capture without the table is not kept: the next call runs it again");
    check(!parse_option_table("--help: unknown option") && !parse_option_table(R"({"options": []})") &&
              !parse_option_table(R"({"options": [{"flag": "--x"}]})") &&
              !parse_option_table(R"({"options": [{"flag": "--x", "applies": []}]})"),
          "a malformed option table is none");
    // The launcher has rules for every kind of the Engine's table: a model added there and not here is found now, not by a
    // user whose Configure page restricts nothing.
    for (const OptionTable::Kind& known : serve_table().kinds) {
        ScannedModel model;
        model.model_type        = known.model_type;
        model.offloaded_experts = known.offloaded_experts;
        check(model_kind(model) != ModelKind::Unknown, ("the launcher has no rules for the Engine's " + known.name).c_str());
        check(serve_table().kind_name(known.model_type, known.offloaded_experts) == known.name, "a kind is found by its type");
    }
    check(serve_table().kind_name("qwen4_moe_text", true) == "qwen4-moe" && serve_table().kind_name("other", false).empty(),
          "one type of one kind, whatever its experts; an unknown type has none");

    // A capture that takes long (infernix-serve's is up to 20 s): a caller asking for the same
    // executable meanwhile shares it, and the cache's lock is not held, so another executable's help
    // is read in the meantime.
    std::atomic<bool> release{false};
    std::atomic<int> slow_runs{0};
    std::atomic<int> other_runs{0};
    const auto slow_capture = [&](const std::filesystem::path& path) -> std::optional<std::string> {
        if (path == serve) {
            ++slow_runs;
            for (int i = 0; i < 500 && !release; ++i) { std::this_thread::sleep_for(10ms); }
        } else {
            ++other_runs;
        }
        return help;
    };
    const auto wait_for_capture = [&](int runs_before) {
        for (int i = 0; i < 400 && slow_runs == runs_before; ++i) { std::this_thread::sleep_for(5ms); }
    };
    {
        ServeHelpCache shared(slow_capture, table);
        ServeOptions first, second;
        std::thread first_caller([&] { first = shared.get(serve); });
        wait_for_capture(0);
        std::thread second_caller([&] { second = shared.get(serve); });
        std::this_thread::sleep_for(100ms);
        release = true;
        first_caller.join();
        second_caller.join();
        check(slow_runs == 1 && first.options.size() == 1 && second.options.size() == 1,
              "callers asking during a capture share it");
    }
    {
        release = false;
        ServeHelpCache unlocked(slow_capture, table);
        ServeOptions blocked;
        std::thread blocked_caller([&] { blocked = unlocked.get(serve); });
        wait_for_capture(1);
        auto unrelated = std::async(std::launch::async, [&] { return unlocked.get(other); });
        const bool answered = unrelated.wait_for(2s) == std::future_status::ready;
        check(answered && other_runs == 1, "another executable's help is read while a capture runs");
        release = true;
        blocked_caller.join();
        check(unrelated.get().options.size() == 1 && blocked.options.size() == 1, "both listed");
    }
    std::filesystem::remove_all(dir, ignored);
}

void test_serve_log_files() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "infernix-launcher-test-serve-logs";
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
    LogBuffer logs(dir);
    logs.begin_instance(1, "first model");
    logs.append_output(1, "2026-10-30 11:55:04.605  INFO  build windows-2026.10.18\nraw ");
    logs.append_output(1, "line\n");
    check(logs.page(0, 10)["lines"].size() == 2, "the server's lines are records at once");
    logs.end_instance();
    logs.begin_instance(2, "second");
    logs.append_output(2, "second output\n");
    check(!std::filesystem::exists(dir, ignored), "reading the server's output writes nothing (write_files does)");

    logs.write_files();
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ignored)) { files.push_back(entry.path()); }
    std::sort(files.begin(), files.end());
    check(files.size() == 2, "one log file per server instance");
    if (files.size() == 2) {
        check(files[0].filename().string().ends_with("-first_model.log") && files[1].filename().string().ends_with("-second.log"),
              "serve-<time>-<run>-<model>.log");
        check(read_file(files[0]).value_or("") == "2026-10-30 11:55:04.605  INFO  build windows-2026.10.18\nraw line\n",
              "an instance's output as it came, in its own file");
        check(read_file(files[1]).value_or("") == "second output\n", "the next instance's in the next file");
        logs.append_output(2, "more\n");
        logs.write_files();
        check(read_file(files[1]).value_or("") == "second output\nmore\n", "later output joins the open file");
    }
    logs.end_instance();
    // Another start of that model straight away (audit 2026-11-17 LN-15: a retry on another port, within the same
    // second) writes a file of its own instead of truncating the log of the start it retries.
    logs.begin_instance(3, "second");
    logs.append_output(3, "retried\n");
    logs.end_instance();
    logs.write_files();
    std::size_t count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ignored)) {
        (void)entry;
        ++count;
    }
    check(count == 3 && files.size() == 2 && read_file(files[1]).value_or("") == "second output\nmore\n",
          "a restart of the same model keeps the previous run's log");
#ifdef _WIN32
    // IC-D200: a write that fails (a full disk; here another program's lock on the file) does not end the log for the
    // rest of the run: the file is opened again.
    std::filesystem::remove_all(dir, ignored);
    logs.begin_instance(4, "locked");
    logs.append_output(4, "before\n");
    logs.write_files();
    std::filesystem::path locked;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ignored)) { locked = entry.path(); }
    const HANDLE handle = CreateFileW(locked.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                      OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    OVERLAPPED range{};
    check(handle != INVALID_HANDLE_VALUE && LockFileEx(handle, LOCKFILE_EXCLUSIVE_LOCK, 0, MAXDWORD, 0, &range),
          "IC-D200: the test could not lock the log");
    logs.append_output(4, "lost\n");
    logs.write_files();
    CloseHandle(handle);
    std::this_thread::sleep_for(5200ms);
    logs.append_output(4, "after\n");
    logs.write_files();
    logs.end_instance();
    logs.write_files();
    check(read_file(locked).value_or("") == "before\nafter\n", "IC-D200: a log stays silent after one failed write");
    const Json lines = logs.page(0, 100)["lines"];
    check(std::count_if(lines.begin(), lines.end(), [](const Json& line) {
              return line.value("level", "") == "warn" && line.value("text", "").find("server log") != std::string::npos;
          }) == 1,
          "IC-D200: the failed write is said once");
#endif
    std::filesystem::remove_all(dir, ignored);
}

std::string volume_header(std::uint32_t row_bytes, const std::uint8_t id[16], std::uint16_t scale, std::uint16_t tag) {
    std::string header(68, '\0');
    std::memcpy(header.data(), "NINFERNG", 8);
    const auto put = [&](std::size_t at, auto value) { std::memcpy(header.data() + at, &value, sizeof(value)); };
    put(8, std::uint32_t{1});
    put(12, std::uint32_t{4096});
    put(16, std::uint64_t{320001536});
    put(24, row_bytes);
    put(28, std::uint32_t{4096 / row_bytes});
    put(32, std::uint32_t{4096});
    put(36, std::uint64_t{(320001536 + 4096 / row_bytes - 1) / (4096 / row_bytes)});
    std::memcpy(header.data() + 44, id, 16);
    put(60, scale);
    put(62, tag);
    return header;
}

Json flash_next_directory() {
    return {{"components",
             {{"text",
               {{"config",
                 {{"architectures", Json::array({"Qwen4ExpForCausalLM"})},
                  {"model_type", "qwen4_exp_text"},
                  {"hidden_size", 2560},
                  {"num_hidden_layers", 48},
                  {"vocab_size", 248320},
                  {"max_position_embeddings", 262144},
                  {"num_experts", 512},
                  {"ngram_table",
                   {{"format", "fp8_e4m3fn"},
                    {"rows", 320001536},
                    {"row_bytes", 160},
                    {"volume_id", "59e5d77e802ac95d8faf0a800b8f2301"}}}}},
                {"proposal", {{"domain", "indexed"}, {"rows", 131072}}}}},
              {"vision", {{"config", Json::object()}, {"target", "text"}}},
              {"mtp", {{"config", Json::object()}, {"target", "text"}}}}},
            {"objects",
             Json::array({{{"id", "a"}, {"kind", "tensor"}, {"format", "nvfp4"}, {"bytes", 900}},
                          {{"id", "b"}, {"kind", "tensor"}, {"format", "fp8_e4m3fn_row_bf16"}, {"bytes", 1000}},
                          {{"id", "n"}, {"kind", "tensor"}, {"format", "fp32"}, {"bytes", 4000}},
                          {{"id", "c"}, {"kind", "resource"}, {"encoding", "raw_bytes_v1"}, {"bytes", 5000}}})},
            {"files", Json::array({{{"path", nullptr}, {"payload_bytes", 1000}},
                                   {{"path", "Next-00002-of-00002.infernix"}, {"payload_bytes", 2000}}})},
            {"metadata", {{"name", "Qwen3.8-Flash-Next-Test"}}},
            {"provenance", {{"recipe", "qwen3_8_flash_next_dense8"}}}};
}

void test_library() {
    const std::array<std::uint8_t, 16> id{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    const std::filesystem::path entry = "Z:/models/Next-00001-of-00002.infernix";
    {
        auto directory = flash_next_directory();
        directory["components"]["text"] = {{"config", {
            {"architectures", Json::array({"MistralLarge5ForCausalLM"})},
            {"model_type", "mistral_large5"},
            {"params", {{"dim", 3072}, {"vocab_size", 262144}, {"max_position_embeddings", 1048576},
                        {"hybrid_layer_pattern", "M-M*E"}, {"moe", {{"num_experts", 512}}}}}}}};
        directory["objects"] = Json::array({{{"id", "bank"}, {"kind", "tensor"},
                                             {"format", "mxfp4_e2m1_g32_e8m0"}, {"bytes", 3342336}}});
        const auto nano_entry = parse_artifact_directory("Z:/models/nano.infernix", id, directory, 4096);
        check(nano_entry.model.has_value(), "Nano recognized as text");
        if (nano_entry.model) {
            const auto& nano = *nano_entry.model;
            check(nano.architecture == "MistralLarge5ForCausalLM" && nano.family == "mistral5-nano" &&
                  nano.offloaded_experts && nano.quantization == "MXFP4" && nano.num_layers == 3 &&
                  nano.hidden_size == 3072 && nano.num_experts == 512 && nano.vocab_size == 262144 &&
                  nano.native_context == 1048576, "Nano nested config counts mixers and skips FFN suffixes");
            const auto defaults = default_args(serve_table(), LibraryScan{}, nano);
            check(supports_option(serve_table(), nano, "--cpu-rates"), "Nano saved CPU expert rates");
            check(supports_option(serve_table(), nano, "--spec-min-p"), "Nano explicit MTP confidence gate");
            check(supports_option(serve_table(), nano, "--logits-dtype"), "Nano BF16 logits");
            Args routes{"--a16-activations", "--no-fast-path", "bf16-prompt-mma", "--reasoning-loop", "conclude"};
            check(strip_unsupported_options(serve_table(), routes, nano).empty() && routes.size() == 5,
                  "Nano route exclusions, 16-bit route and reasoning-loop guard reach its launch");
            // It always reasons: the server refuses --no-thinking, so the form does not offer it and a saved one goes.
            const Json refused = option_support_json(serve_table(), nano).at("unsupported");
            Args quiet{"--no-thinking", "--reasoning-effort", "low"};
            check(std::find(refused.begin(), refused.end(), "--no-thinking") != refused.end() &&
                      strip_unsupported_options(serve_table(), quiet, nano) == std::vector<std::string>{"--no-thinking"} &&
                      quiet == Args{"--reasoning-effort", "low"},
                  "Nano cannot turn thinking off");
            Args cut{"--ablate", "cut.safetensors", "--dynamic-ablation", "on"};
            check(strip_unsupported_options(serve_table(), cut, nano).empty() && cut.size() == 4 &&
                  supports_option(serve_table(), nano, "--lora"), "Nano steering controls");
            ScannedAdapter peft;
            check(!adapter_matches(nano, peft), "unidentified adapter matched Nano");
            peft.config.base_model = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
            check(adapter_matches(nano, peft), "Nano checkpoint adapter");
            peft.config.base_model = "local/nemochonk-nano-95b-a7b-preview-bnb-4bit";
            check(adapter_matches(nano, peft), "repackaged Nano checkpoint");
            peft.config.base_model = "abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw";
            check(adapter_matches(nano, peft), "NemoChonk logical adapter");
            peft.config.base_model = "mistralai/NemoChonk-Nano-95B-A7B-Preview2";
            check(!adapter_matches(nano, peft), "other checkpoint matched Nano");
            ScannedSidecar sidecar;
            sidecar.rows = sidecar.layer_bound = 3;
            sidecar.direction_dim = 3072;
            check(sidecar_fits(nano, sidecar), "one direction per Nano mixer");
            sidecar.rows = 5;
            check(!sidecar_fits(nano, sidecar), "counted FFN suffixes as extra mixers");
            check(!supports_option(serve_table(), nano, "--expert-a4-activations"), "Nano requires A4 permission");
            for (const auto* policy : {"AllowA4", "AllowA8"}) {
                directory["uses"] = Json::array({{{"parameter", "text/blocks/2/moe/experts"},
                                                  {"input", "text/blocks/2/moe/latent_input"},
                                                  {"activation_policy", policy}}});
                const auto parsed = parse_artifact_directory("Z:/models/nano.infernix", id, directory, 4096);
                check(parsed.model && supports_option(serve_table(), *parsed.model, "--expert-a4-activations") ==
                                      (std::string_view(policy) == "AllowA4"), "Nano A4 expert activation Use");
            }
            for (const char* option : {"--expert-ram-mib", "--expert-ram-layout", "--expert-pin-mib", "--expert-stripe"}) {
                check(supports_option(serve_table(), nano, option), "Nano expert tier options");
            }
            check(!supports_option(serve_table(), nano, "--expert-csf"), "NVFP4-only compression on Nano");
            check(weight_sets(nano) == std::vector<std::string>{"dense8", "mixed8", "exact"}, "Nano's three weight sets");
            check(flag_value(defaults, "--spec") == "auto" && flag_value(defaults, "--kv-capacity") == "auto" &&
                  flag_value(defaults, "--max-concurrency") == "1" && flag_value(defaults, "--kv-dtype") == "int8" &&
                  flag_value(defaults, "--draft-tokens") == "auto" &&
                  !has_flag(defaults, "--no-prefix-reuse") &&
                  flag_value(defaults, "--max-context") == "262144" && !supports_context_auto(nano) &&
                  supports_option(serve_table(), nano, "--weights"), "Nano automatic draft defaults");
            auto plain = nano;
            plain.has_mtp = false;
            check(flag_value(default_args(serve_table(), LibraryScan{}, plain), "--spec") == "off",
                  "Nano without MTP");
            Args blocked{"--kv-dtype", "fp8-blocked", "--no-cuda-graph", "--host-context-mib", "384",
                         "--expert-state", "off", "--prefix-cache-file", "history"};
            check(option_support_json(serve_table(), nano).at("fp8_blocked").get<bool>() &&
                  strip_unsupported_options(serve_table(), blocked, nano).empty(), "Nano cache options");
            Args saved = {"--weights", "mixed8", "--vision", "--spec", "mtp", "--q8-weights"};
            (void)strip_unsupported_options(serve_table(), saved, nano);
            check(saved == Args{"--weights", "mixed8", "--vision", "--spec", "mtp"} &&
                  supports_option(serve_table(), nano, "--vision-offload") &&
                  supports_option(serve_table(), nano, "--vision-max-merged"), "Nano MTP with Pixtral");
            auto no_vision = nano;
            no_vision.has_vision = false;
            (void)strip_unsupported_options(serve_table(), saved, no_vision);
            check(saved == Args{"--weights", "mixed8", "--spec", "mtp"}, "Nano text-only artifact");
            Args exact = {"--lossless", "--weights", "exact", "--spec", "off", "--kv-dtype", "bf16", "--vision"};
            (void)strip_unsupported_options(serve_table(), exact, no_vision);
            check(exact == Args{"--lossless", "--weights", "exact", "--spec", "off", "--kv-dtype", "bf16"},
                  "Nano lossless text options retained");
        }
    }
    ParsedEntry parsed = parse_artifact_directory(entry, id, flash_next_directory(), 4096);
    check(parsed.model.has_value() && !parsed.drafter.has_value(), "a text component makes a model");
    if (!parsed.model) { return; }
    ScannedModel& model = *parsed.model;
    check(model.key == "0102030405060708090a0b0c0d0e0f10", "the artifact id is the key");
    check(model.family == "qwen3.8-flash-next" && model.architecture == "Qwen4ExpForCausalLM", "Flash-Next family");
    check(model.needs_ngram_volume && model.accepts_draft_model && model.offloaded_experts, "Flash-Next needs");
    check(model.has_proposal && model.has_vision && model.has_mtp && !model.has_dflash2, "components");
    Args nano_only{"--kv-dtype", "fp8-blocked"};
    (void)strip_unsupported_options(serve_table(), nano_only, model);
    check(nano_only.empty() && !option_support_json(serve_table(), model).at("fp8_blocked").get<bool>(),
          "Nano blocked KV on another family");
    // 1,600 NVFP4 parameters in 900 bytes outnumber 1,000 FP8 ones in more bytes; FP32 norms are not named.
    check(model.quantization == "NVFP4 + FP8", "quantization names the formats holding most parameters");
    check(model.recipe == "qwen3_8_flash_next_dense8", "recipe from provenance");
    check(model.bytes == 3000 + 4096 + 4096, "payload plus framing");

    Json drafter_directory = {
        {"components",
         {{"dflash2",
           {{"config",
             {{"model_type", "qwen3"},
              {"target_config",
               {{"architectures", Json::array({"Qwen4ExpForCausalLM"})},
                {"hidden_size", 2560},
                {"num_hidden_layers", 48},
                {"vocab_size", 248320}}}}},
            {"target", "text"}}}}},
        {"objects", Json::array()},
        {"files", Json::array({{{"path", nullptr}, {"payload_bytes", 776051200}}})},
        {"metadata", {{"name", "Qwen3.8-Flash-Next-DFlash2-Infernix"}}}};
    const std::array<std::uint8_t, 16> drafter_id{9};
    ParsedEntry drafter = parse_artifact_directory("Z:/models/drafter.infernix", drafter_id, drafter_directory, 4096);
    check(drafter.drafter && drafter.drafter->kind == "dflash2" &&
              drafter.drafter->target_architecture == "Qwen4ExpForCausalLM",
          "a text-less artifact is a companion drafter with its target");

    const std::uint8_t nvidia[16] = {0x59, 0xE5, 0xD7, 0x7E, 0x80, 0x2A, 0xC9, 0x5D,
                                     0x8F, 0xAF, 0x0A, 0x80, 0x0B, 0x8F, 0x23, 0x01};
    const std::uint8_t other[16]  = {7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7};
    const auto own  = parse_ngram_header("own.ngram", volume_header(160, nvidia, 0, 0));
    const auto iq4  = parse_ngram_header("iq4.ngram", volume_header(90, other, 0, 0));
    const auto bf16 = parse_ngram_header("bf16.ngram", volume_header(320, other, 0, 3));
    const auto q8   = parse_ngram_header("q8.ngram", volume_header(170, other, 0, 5));
    const auto p12  = parse_ngram_header("p12.ngram", volume_header(256, other, 0, 6));
    const auto fp8_unscaled = parse_ngram_header("fp8.ngram", volume_header(160, other, 0, 1));
    check(own && iq4 && bf16 && q8 && p12 && fp8_unscaled, "n-gram headers parse");
    check(!parse_ngram_header("x", std::string(68, 'x')), "other files are not n-gram volumes");
    if (own && iq4 && bf16 && q8 && p12 && fp8_unscaled) {
        check(iq4->format == "iq4_nl" && bf16->format == "bf16" && q8->format == "q8_0" &&
                  p12->format == "bf16_p12" && own->format == "fp8",
              "formats from tag or row size");
        check(ngram_rank(model, *own) == 0, "the artifact's own volume ranks first");
        check(ngram_rank(model, *iq4) == 3 && ngram_rank(model, *bf16) == 6, "IQ4_NL before BF16");
        check(ngram_rank(model, *q8) == 4 && ngram_rank(model, *p12) == 5, "Q8_0 and BF16 P12 before BF16");
        check(!ngram_rank(model, *fp8_unscaled), "an FP8 volume without a scale serves only its own artifact");

        // An artifact bound to a Q8_0 table (a GGUF or .basalt import): its own Q8_0 volume first, then the
        // other formats of its width (160 values, 170-byte Q8_0 rows).
        Json q8_directory = flash_next_directory();
        q8_directory["components"]["text"]["config"]["ngram_table"] = {
            {"format", "q8_0"}, {"rows", 320001536}, {"row_bytes", 170}, {"volume_id", "07070707070707070707070707070707"}};
        const ParsedEntry q8_parsed = parse_artifact_directory(entry, id, q8_directory, 4096);
        check(q8_parsed.model && q8_parsed.model->ngram_table && q8_parsed.model->ngram_table->format == "q8_0",
              "a Q8_0 table is an artifact's own format");
        if (q8_parsed.model) {
            const ScannedModel& q8_model = *q8_parsed.model;
            check(ngram_rank(q8_model, *q8) == 0, "a Q8_0 artifact's own volume ranks first");
            check(ngram_rank(q8_model, *iq4) == 3 && ngram_rank(q8_model, *p12) == 5 && ngram_rank(q8_model, *bf16) == 6,
                  "a Q8_0 artifact takes the other formats of its width");
        }
        // A converted Flash-Next artifact can bind a packed BF16 table as its own.
        Json p12_directory = flash_next_directory();
        p12_directory["components"]["text"]["config"]["ngram_table"] = {
            {"format", "bf16_p12"}, {"rows", 320001536}, {"row_bytes", 256}, {"volume_id", "07070707070707070707070707070707"}};
        const ParsedEntry p12_parsed = parse_artifact_directory(entry, id, p12_directory, 4096);
        check(p12_parsed.model && p12_parsed.model->ngram_table && p12_parsed.model->ngram_table->format == "bf16_p12" &&
                  ngram_rank(*p12_parsed.model, *p12) == 0 && ngram_rank(*p12_parsed.model, *bf16) == 6,
              "a P12 artifact prefers its own volume and accepts matching 160-wide BF16 rows");
        p12_directory["components"]["text"]["config"]["ngram_table"]["row_bytes"] = 255;
        const auto malformed = parse_artifact_directory(entry, id, p12_directory, 4096);
        check(!malformed.model || !ngram_rank(*malformed.model, *p12),
              "a P12 artifact with incomplete byte pairs cannot match a volume by id alone");
    }

    LibraryScan scan;
    model.path = entry;
    scan.models.push_back(model);
    ScannedDrafter dflash2         = *drafter.drafter;
    dflash2.compatible_models = {model.key};
    scan.drafters.push_back(dflash2);
    ScannedNgramVolume volume = *iq4;
    volume.path               = "Z:/volumes/iq4.ngram";
    scan.ngram_volumes.push_back(volume);
    const Args args = default_args(serve_table(), scan, model);
    check(contains(args, {"--max-context", "262144"}), "Flash-Next default context");
    check(contains(args, {"--spec", "auto"}) && contains(args, {"--draft-tokens", "auto"}), "drafter chosen by the Engine");
    check(!has_flag(args, "--lm-head-draft") && !has_flag(args, "--no-lm-head-draft"),
          "the server picks the drafting head (ProposalHead::Auto)");
    check(contains(args, {"--draft-model", path_utf8(dflash2.path)}), "the DFlash2 drafter is added");
    check(contains(args, {"--ngram-volume", "Z:/volumes/iq4.ngram"}), "the best n-gram volume is added");
    check(!has_flag(args, "--host-context-mib"), "Flash-Next sizes its own Host tier");
    check(default_alias(scan, model) == "Next", "the alias drops the part numbering");

    {
        // Qwen4-35B-A3B (Qwen4MoeForCausalLM, qwen4_moe_text): its routed experts stay resident, so it is its own family
        // with an automatic context; it needs an n-gram volume, and an artifact that bundles its DFlash2 drafter takes
        // no drafter artifact (one without it would, as Flash-Next does).
        Json q35_directory  = flash_next_directory();
        Json& text          = q35_directory["components"]["text"]["config"];
        text["model_type"]  = "qwen4_moe_text";
        text["architectures"] = Json::array({"Qwen4MoeForCausalLM"});
        text["hidden_size"] = 2048;
        text["num_hidden_layers"]               = 40;
        text["num_experts"]                     = 256;
        q35_directory["components"]["dflash2"] = {{"config", Json::object()}, {"target", "text"}};
        q35_directory["metadata"]              = {{"name", "Qwen4-35B-A3B-NVFP4-Dense8-Infernix"}};
        const ParsedEntry q35 = parse_artifact_directory("Z:/models/q35.infernix", id, q35_directory, 4096);
        check(q35.model && q35.model->family == "qwen4-35b-a3b" && q35.model->family_label == "Qwen4-35B-A3B" &&
                  q35.model->architecture == "Qwen4MoeForCausalLM" && model_kind(*q35.model) == ModelKind::FlashNext &&
                  !q35.model->offloaded_experts && q35.model->needs_ngram_volume && q35.model->accepts_draft_model &&
                  q35.model->has_dflash2 && q35.model->has_mtp,
              "Qwen4-35B-A3B: its own family, resident experts, bundled drafters, a DSpine2 drafter artifact");
        // --weights: an artifact whose dense layers are 16-bit runs as released or as a Dense8 version of it; a Dense8
        // artifact has nothing to convert, and Mistral 5's third set goes from a saved launch.
        for (const char* format : {"bf16", "q8_g32_fp16"}) {
            Json dense_directory        = q35_directory;
            dense_directory["objects"]  = Json::array({{{"id", "e"}, {"kind", "tensor"}, {"format", "nvfp4_mul"}, {"bytes", 3000}},
                                                       {{"id", "d"}, {"kind", "tensor"}, {"format", format}, {"bytes", 1000}}});
            dense_directory["bindings"] = {{"text/layers/0/moe/experts", {{"parts", Json::array({{{"object", "e"}}})}}},
                                           {"text/layers/1/gdn/query", {{"parts", Json::array({{{"object", "d"}}})}}}};
            const ParsedEntry dense     = parse_artifact_directory("Z:/models/q35-dense.infernix", id, dense_directory, 4096);
            const bool converts         = std::string_view(format) == "bf16";
            Args dense8{"--weights", "dense8", "--spec", "auto"}, mixed8{"--weights", "mixed8", "--spec", "auto"};
            if (dense.model) {
                (void)strip_unsupported_options(serve_table(), dense8, *dense.model);
                (void)strip_unsupported_options(serve_table(), mixed8, *dense.model);
            }
            check(dense.model && supports_option(serve_table(), *dense.model, "--weights") == converts &&
                      weight_sets(*dense.model) == (converts ? std::vector<std::string>{"exact", "dense8"} : std::vector<std::string>{}) &&
                      option_support_json(serve_table(), *dense.model).at("weight_sets").size() == (converts ? 2U : 0U) &&
                      has_flag(dense8, "--weights") == converts && !has_flag(mixed8, "--weights") && has_flag(mixed8, "--spec") &&
                      !has_flag(default_args(serve_table(), LibraryScan{}, *dense.model), "--weights"),
                  (std::string("Qwen4-35B-A3B's Dense8 choice, dense layers in ") + format).c_str());
            if (converts) {
                dense_directory["components"]["text"]["config"]["dense_weights_default"] = "dense8";
                const auto unbound = parse_artifact_directory("Z:/models/unbound.infernix", id, dense_directory, 4096);
                check(unbound.model && weight_sets(*unbound.model) == std::vector<std::string>{"dense8", "exact"} &&
                          !has_flag(default_args(serve_table(), LibraryScan{}, *unbound.model), "--weights"),
                      "Qwen4-35B-A3B reports the artifact's Dense8 default and allows exact");
            }
        }
        Json bare_directory = q35_directory;
        bare_directory["components"].erase("dflash2");
        const ParsedEntry bare = parse_artifact_directory("Z:/models/q35-bare.infernix", id, bare_directory, 4096);
        check(bare.model && !bare.model->has_dflash2 && bare.model->accepts_draft_model,
              "a Qwen4-35B-A3B artifact without its DFlash2 drafter takes a drafter artifact");
        if (q35.model) {
            check(supports_option(serve_table(), *q35.model, "--draft-model"), "the 35B takes --draft-model (DSpine2)");
            // Tencent's DSpine2 drafter (its own config holds the target's width and vocabulary): it fits Qwen4-35B-A3B
            // only, is offered as --spec dspine and is never a default; a DFlash2 companion fits only a 35B without
            // its bundled DFlash2 drafter.
            Json dspine2_directory = {
                {"components",
                 {{"dspine2",
                   {{"config",
                     {{"architectures", Json::array({"Qwen4DSpine2DraftModel"})},
                      {"hidden_size", 2048},
                      {"vocab_size", 248320}}}}}}},
                {"objects", Json::array()},
                {"files", Json::array({{{"path", nullptr}, {"payload_bytes", 389000000}}})},
                {"metadata", {{"name", "Qwen4-35B-A3B-DSpine2-NVFP4-Infernix"}}}};
            const std::array<std::uint8_t, 16> dspine2_id{9};
            const ParsedEntry dspine2 =
                parse_artifact_directory("Z:/models/drafter/dspine2.infernix", dspine2_id, dspine2_directory, 4096);
            check(dspine2.drafter && dspine2.drafter->kind == "dspine2" && dspine2.drafter->target_hidden_size == 2048 &&
                      dspine2.drafter->target_vocab == 248320 &&
                      dspine2.drafter->target_architecture == std::optional<std::string>("Qwen4MoeForCausalLM"),
                  "a DSpine2 drafter takes its target's dimensions from its own config");
            ScannedModel q35_full = *q35.model;
            q35_full.vocab_size   = 248320;
            ScannedDrafter companion;
            companion.kind = "dflash2";
            if (dspine2.drafter) {
                check(drafter_fits(q35_full, *dspine2.drafter), "a DSpine2 drafter fits Qwen4-35B-A3B");
                ScannedModel other_vocab = q35_full;
                other_vocab.vocab_size   = 151936;
                check(!drafter_fits(other_vocab, *dspine2.drafter), "a target of another vocabulary does not take it");
                check(drafter_fits(q35_full, companion) && bare.model && drafter_fits(*bare.model, companion),
                      "a DFlash2 companion fits the 35B with and without a bundled DFlash2 drafter");
                {
                    // IC-278: offered, but not put into the settings of a model that brings its own.
                    LibraryScan both;
                    companion.path              = "Z:/elsewhere/companion.infernix";
                    companion.compatible_models = {q35_full.key};
                    both.drafters.push_back(companion);
                    check(best_drafter(both, q35_full) == nullptr, "a bundled drafter stays the default beside a companion");
                    ScannedModel without = q35_full;
                    without.has_dflash2  = false;
                    check(best_drafter(both, without) == &both.drafters.front(), "without one the companion is the default");
                }
                ScannedDrafter offered    = *dspine2.drafter;
                offered.compatible_models = {q35_full.key};
                LibraryScan offered_scan;
                offered_scan.models.push_back(q35_full);
                offered_scan.drafters.push_back(offered);
                const Args offered_args = default_args(serve_table(), offered_scan, q35_full);
                check(!has_flag(offered_args, "--draft-model") && contains(offered_args, {"--spec", "auto"}),
                      "DSpine2 is opt-in: the 35B's defaults keep its bundled DFlash2");
            }
            const std::vector<std::string> q35_specs = spec_values(q35_full);
            check(std::find(q35_specs.begin(), q35_specs.end(), "dspine") != q35_specs.end() &&
                      std::find(q35_specs.begin(), q35_specs.end(), "dflash2") != q35_specs.end(),
                  "the 35B offers dspine beside its bundled DFlash2");
            ScannedModel native  = *q35.model;
            native.native_context = 1048576;
            check(!supports_option(serve_table(), native, "--rope-yarn-factor"),
                  "a native context of 1,048,576 positions leaves YaRN nothing to add");
            native.native_context = 262144;
            check(supports_option(serve_table(), native, "--rope-yarn-factor"), "a shorter native context takes YaRN");
        }
        if (q35.model) {
            const ScannedModel& q35_model = *q35.model;
            LibraryScan q35_scan;
            q35_scan.models.push_back(q35_model);
            const Args q35_args = default_args(serve_table(), q35_scan, q35_model);
            check(contains(q35_args, {"--max-context", "auto"}) && supports_context_auto(q35_model),
                  "the 35B's context is the server's to size");
            check(contains(q35_args, {"--spec", "auto"}), "the 35B drafts with what it bundles");
            // IC-D414: a 20.3 GiB NVFP4 artifact fits a 24 GB card with the Engine's margin, so the server's plan decides
            // there; a 16 GB card cannot hold its experts.
            {
                ScannedModel placed = q35_model;
                placed.bytes        = 21'800'000'000ULL;
                place_expert_banks(placed, 25'757'000'000ULL);
                LibraryScan placed_scan;
                placed_scan.models.push_back(placed);
                Args placed_args = default_args(serve_table(), placed_scan, placed);
                check(!placed.offloaded_experts && contains(placed_args, {"--max-context", "auto"}) &&
                          strip_unsupported_options(serve_table(), placed_args, placed).empty(),
                      "IC-D414: a 24 GB card was ruled out for resident experts before planning");
                place_expert_banks(placed, 17'171'000'000ULL);
                check(placed.offloaded_experts, "IC-D414: a 16 GB card takes the 20.3 GiB artifact as resident");
            }
            // DR-935: a 24.19 GiB artifact stays resident on a 32 GB card, but not on a 24 GB one, where the Engine
            // refuses --max-context auto: the defaults take the offloaded family's finite context there.
            {
                ScannedModel placed = q35_model;
                placed.bytes        = 25'973'000'000ULL;
                place_expert_banks(placed, 34'190'000'000ULL);
                check(!placed.offloaded_experts, "DR-935: the NVFP4 35B stays resident on a 32 GB card");
                place_expert_banks(placed, std::nullopt);
                check(!placed.offloaded_experts, "DR-935: unknown VRAM changes no placement");
                place_expert_banks(placed, 25'757'000'000ULL);
                LibraryScan placed_scan;
                placed_scan.models.push_back(placed);
                const Args placed_args = default_args(serve_table(), placed_scan, placed);
                check(placed.offloaded_experts && contains(placed_args, {"--max-context", "262144"}) &&
                          !contains(placed_args, {"--max-context", "auto"}) && !supports_context_auto(placed),
                      "DR-935: on a 24 GB card the NVFP4 35B defaults to a finite context, not auto");
            }
            const std::vector<std::string> specs = spec_values(q35_model);
            check(std::find(specs.begin(), specs.end(), "dflash2") != specs.end() &&
                      std::find(specs.begin(), specs.end(), "mtp") != specs.end(),
                  "the 35B offers its bundled drafters");
            check(supports_option(serve_table(), q35_model, "--expert-a4-activations"),
                  "the 35B offers its checkpoint's W4A4 experts as an opt-in");
            check(supports_option(serve_table(), q35_model, "--a16-activations"),
                  "the NVFP4 35B offers --a16-activations (the 16-bit-class prompt routes; Dense8 takes 8-bit ones by default)");
            Args saved_a16 = q35_args;
            saved_a16.emplace_back("--a16-activations");
            const std::vector<std::string> a16_removed = strip_unsupported_options(serve_table(), saved_a16, q35_model);
            check(has_flag(saved_a16, "--a16-activations") &&
                      std::find(a16_removed.begin(), a16_removed.end(), "--a16-activations") == a16_removed.end(),
                  "a saved --a16-activations reaches the NVFP4 35B's launch");
            check(supports_option(serve_table(), q35_model, "--a8-activations"),
                  "the Dense8 35B offers --a8-activations (its default: two-term prompt experts and one-limb Q8 dense)");
            ScannedModel bitexact = q35_model;
            bitexact.name      = "Qwen4-35B-A3B-NVFP4-Infernix";
            bitexact.file_name = "q35-bitexact.infernix";
            bitexact.recipe.reset();
            check(supports_option(serve_table(), bitexact, "--a8-activations"),
                  "the bit-exact 35B offers --a8-activations (its prompt experts on two A4 terms)");
            check(supports_option(serve_table(), q35_model, "--ngram-volume") && supports_option(serve_table(), q35_model, "--fast-path"),
                  "the 35B takes the Qwen4 options");
            // An expert offload option keeps the resident 35B's experts offloaded, where the server refuses --max-context
            // auto: the launch drops it (the server's default context applies) instead of failing; the options that
            // ask for nothing keep it.
            for (const Args& extra : std::vector<Args>{{"--expert-ram-mib", "20000"},
                                                       {"--expert-csf"},
                                                       {"--expert-stripe", "Z:/stripe"},
                                                       {"--expert-tail-skip", "2"}}) {
                Args offloaded = q35_args;
                offloaded.insert(offloaded.end(), extra.begin(), extra.end());
                const std::vector<std::string> dropped = strip_unsupported_options(serve_table(), offloaded, q35_model);
                check(keeps_experts_offloaded(offloaded) && !supports_context_auto(q35_model, offloaded) &&
                          !has_flag(offloaded, "--max-context") && has_flag(offloaded, extra.front()) &&
                          dropped == std::vector<std::string>{"--max-context"},
                      ("an offloaded 35B (" + extra.front() + ") leaves out --max-context auto and keeps the option").c_str());
            }
            for (const Args& extra : std::vector<Args>{{"--expert-ram-mib", "auto"}, {"--expert-tail-skip", "0"}}) {
                Args resident = q35_args;
                resident.insert(resident.end(), extra.begin(), extra.end());
                check(!keeps_experts_offloaded(resident) && strip_unsupported_options(serve_table(), resident, q35_model).empty() &&
                          contains(resident, {"--max-context", "auto"}),
                      ("the 35B keeps --max-context auto with " + extra.front() + " " + extra.back()).c_str());
            }
        }
        // The official FP8 checkpoint's artifact: its block-FP8 routed experts (most of its parameters) do not fit the
        // card beside the dense weights, so they are offloaded as Flash-Next's, with Flash-Next's fixed context.
        Json fp8_directory       = q35_directory;
        fp8_directory["objects"] = Json::array({{{"id", "e"}, {"kind", "tensor"}, {"format", "fp8_e4m3fn_b128"}, {"bytes", 3000}},
                                                {{"id", "d"}, {"kind", "tensor"}, {"format", "bf16"}, {"bytes", 1000}}});
        fp8_directory["metadata"] = {{"name", "Qwen4-35B-A3B-FP8-Infernix"}};
        const ParsedEntry fp8     = parse_artifact_directory("Z:/models/q35-fp8.infernix", id, fp8_directory, 4096);
        check(fp8.model && fp8.model->family == "qwen4-35b-a3b" && fp8.model->quantization == "FP8" &&
                  fp8.model->offloaded_experts && model_kind(*fp8.model) == ModelKind::FlashNext,
              "the FP8 35B: same family, experts in RAM");
        if (fp8.model) {
            const ScannedModel& fp8_model = *fp8.model;
            LibraryScan fp8_scan;
            fp8_scan.models.push_back(fp8_model);
            const Args fp8_args = default_args(serve_table(), fp8_scan, fp8_model);
            check(contains(fp8_args, {"--max-context", "262144"}) && !supports_context_auto(fp8_model),
                  "the FP8 35B keeps Flash-Next's context default");
            check(supports_option(serve_table(), fp8_model, "--expert-ram-layout") && supports_option(serve_table(), fp8_model, "--expert-ram-mib") &&
                      supports_option(serve_table(), fp8_model, "--ngram-residency") && supports_option(serve_table(), fp8_model, "--vision-offload"),
                  "the FP8 35B takes the offload, n-gram residency and vision offload options");
            check(!supports_option(serve_table(), fp8_model, "--expert-a4-activations") &&
                      !supports_option(serve_table(), fp8_model, "--a16-activations"),
                  "the FP8 35B's experts have no 4-bit activation route and already run 16-bit");
            check(supports_option(serve_table(), fp8_model, "--a8-activations"),
                  "the FP8 35B offers --a8-activations (its experts' wide jobs on MXFP8 tiles)");
        }
    }

    ScannedModel dense;
    dense.key          = "ff";
    dense.path         = "Z:/models/qwen3_8_27b_nvfp4.ninfer";
    dense.model_type   = "qwen3_5_text";
    dense.hidden_size  = 5120;
    dense.has_dflash2  = true;
    dense.has_mtp      = true;
    dense.has_proposal = true;
    dense.family       = "qwen3.8-27b";
    dense.quantization = "NVFP4 + FP8";
    dense.bytes        = 23719715844; // neroued/Qwen3.8-27B-nvfp4-NInfer
    const Args dense_args = default_args(serve_table(), scan, dense);
    check(contains(dense_args, {"--ngram-draft-tokens", "auto"}), "Qwen3.8-27B defaults follow the recommended settings in docs/cli.md");
    // The server picks the 27B's drafting head (the screened full head under DFlash2 on its FP8 and NVFP4 heads).
    check(!has_flag(dense_args, "--lm-head-draft") && !has_flag(dense_args, "--no-lm-head-draft"),
          "the 27B's defaults leave the drafting head to the server");
    // The default chunk: 4096 slowed decoding beside a long prompt about 3x and continuing turns' TTFT 1.8x (VK-01).
    check(!has_flag(dense_args, "--prefill-chunk"), "the 27B prefills at the server's default chunk");
    check(!has_flag(dense_args, "--host-context-mib"), "the Engine sizes every model's Host tier (auto)");
    check(!has_flag(dense_args, "--draft-model"), "bundled drafters take no --draft-model");
    // Every KV page stays on the GPU: the server sizes the context to what its KV cache holds.
    check(contains(dense_args, {"--max-context", "auto"}), "the 27B context is the server's to size");

    // A DSpine drafter (a standalone artifact; its own config records the target's width, vocabulary and layers):
    // it drafts for the Qwen3.8-27B with --spec dspine, never for Flash-Next, and is never a default.
    Json dspine_directory = {
        {"components",
         {{"dspine",
           {{"config",
             {{"architectures", Json::array({"DSpineDraftModel"})},
              {"hidden_size", 5120},
              {"vocab_size", 248320},
              {"num_target_layers", 64}}}}}}},
        {"objects", Json::array()},
        {"files", Json::array({{{"path", nullptr}, {"payload_bytes", 1647574528}}})},
        {"metadata", {{"name", "Qwen3.8-27B-DSpine-b16-Infernix"}}}};
    const std::array<std::uint8_t, 16> dspine_id{8};
    ParsedEntry dspine = parse_artifact_directory("Z:/models/drafter/dspine.infernix", dspine_id, dspine_directory, 4096);
    check(dspine.drafter && dspine.drafter->kind == "dspine" && dspine.drafter->target_hidden_size == 5120 &&
              dspine.drafter->target_layers == 64 && dspine.drafter->target_vocab == 248320 &&
              !dspine.drafter->target_architecture,
          "a DSpine drafter takes its target's dimensions from its own config");
    ScannedModel q27        = dense;
    q27.accepts_draft_model = true;
    q27.num_layers          = 64;
    q27.vocab_size          = 248320;
    q27.architecture        = "Qwen3_5ForCausalLM";
    ScannedModel q27_other  = q27;
    q27_other.num_layers    = 48;
    if (dspine.drafter) {
        check(drafter_fits(q27, *dspine.drafter), "a DSpine drafter fits the Qwen3.8-27B");
        check(!drafter_fits(q27_other, *dspine.drafter), "a target of another layer count does not take it");
        check(!drafter_fits(model, *dspine.drafter), "Flash-Next takes no DSpine drafter");
        check(drafter.drafter && !drafter_fits(q27, *drafter.drafter) && drafter_fits(model, *drafter.drafter),
              "the 27B takes no DFlash2 companion; Flash-Next does");
        ScannedDrafter offered     = *dspine.drafter;
        offered.compatible_models  = {q27.key};
        LibraryScan q27_scan       = scan;
        q27_scan.drafters.push_back(offered);
        const Args q27_args = default_args(serve_table(), q27_scan, q27);
        check(!has_flag(q27_args, "--draft-model") && contains(q27_args, {"--spec", "auto"}) &&
                  !has_flag(q27_args, "--lm-head-draft"),
              "DSpine is opt-in: the NVFP4 27B's defaults keep DFlash2");
    }
    const std::vector<std::string> q27_specs = spec_values(q27);
    check(std::find(q27_specs.begin(), q27_specs.end(), "dspine") != q27_specs.end() &&
              std::find(q27_specs.begin(), q27_specs.end(), "dflash2") != q27_specs.end(),
          "the 27B offers dspine beside its bundled DFlash2");
    ScannedModel q27_plain = q27;
    q27_plain.has_dflash2  = false;
    const std::vector<std::string> plain_specs = spec_values(q27_plain);
    check(std::find(plain_specs.begin(), plain_specs.end(), "dflash2") == plain_specs.end(),
          "a 27B without a bundled DFlash2 drafter offers no dflash2");
    check(supports_option(serve_table(), q27, "--draft-model"), "the 27B takes --draft-model");
}

// Which options each model type takes (option_support.h): the table, the default arguments and a saved configuration.
void test_option_support() {
    const auto kind = [](const char* type, bool offloaded = false) {
        ScannedModel m;
        m.key               = type;
        m.model_type        = type;
        m.family_label      = type;
        m.offloaded_experts = offloaded;
        return m;
    };
    const ScannedModel dense = kind("qwen3_5_text"), moe = kind("qwen3_5_moe_text"), moe_off = kind("qwen3_5_moe_text", true);
    ScannedModel next         = kind("qwen4_exp_text", true);
    next.accepts_draft_model  = true;
    ScannedModel inkling        = kind("inkling2_loop_text");
    inkling.family              = "inkling2-mini";
    inkling.num_experts         = 128;
    inkling.has_dspark          = true;
    inkling.accepts_draft_model = true; // its DFlash2 companion, as classify_family marks it
    check(model_kind(dense) == ModelKind::Qwen35Dense && model_kind(moe) == ModelKind::Qwen35Moe &&
              model_kind(moe_off) == ModelKind::Qwen35MoeOffloaded && model_kind(next) == ModelKind::FlashNext &&
              model_kind(inkling) == ModelKind::Inkling2 && model_kind(kind("other")) == ModelKind::Unknown,
          "the model kinds");
    ScannedModel muse        = kind("muse_glimmer_text");
    muse.family              = "muse-glimmer-30b";
    muse.accepts_draft_model = true;
    check(model_kind(muse) == ModelKind::MuseGlimmer && supports_context_auto(muse) &&
              supports_option(serve_table(), muse, "--draft-model") && supports_option(serve_table(), muse, "--no-cuda-graph") &&
              spec_values(muse) == std::vector<std::string>{"off", "auto", "dflash2"},
          "Muse Glimmer takes its DFlash2 companion and an automatic context");
    ScannedModel drafting        = muse; // the artifact that holds the drafter
    drafting.has_dflash2         = true;
    drafting.accepts_draft_model = false;
    check(spec_values(drafting) == std::vector<std::string>{"off", "auto", "dflash2"} &&
              !supports_option(serve_table(), drafting, "--draft-model") && supports_option(serve_table(), drafting, "--draft-tokens"),
          "Muse Glimmer with its drafter in the artifact needs no companion");
    ScannedModel eight_bit = drafting; // the text in 8 bits
    eight_bit.quantization = "Q8";
    muse.quantization      = "NVFP4";
    check(muse_eight_bit(eight_bit) && !muse_eight_bit(muse) && supports_option(serve_table(), eight_bit, "--a8-activations") &&
              !supports_option(serve_table(), eight_bit, "--a16-activations"),
          "Muse Glimmer with 8-bit weights takes --a8-activations, and 16-bit activations by itself");
    check(supports_option(serve_table(), muse, "--a8-activations") && supports_option(serve_table(), muse, "--a16-activations"),
          "Muse Glimmer's NVFP4 form takes both classes of activations");
    for (const char* flag : {"--kv-dtype", "--lossless", "--lora", "--ablate", "--ngram-draft-tokens", "--dynamic-ablation", "--embedding-host",
                             "--draft-tree-nodes", "--ngram-archive-mib", "--logits-dtype", "--reasoning-loop"}) {
        check(supports_option(serve_table(), muse, flag), (std::string("Muse Glimmer takes ") + flag).c_str());
    }
    // Its start refuses the two tree options: a round's tree already holds its copies, and as many paths as pay.
    for (const char* flag : {"--expert-ram-mib", "--preserve-thinking",
                             "--vision", "--ngram-tree-nodes", "--draft-tree-paths"}) {
        check(!supports_option(serve_table(), muse, flag), (std::string("Muse Glimmer does not take ") + flag).c_str());
    }
    // One row each of what the Engine accepts and refuses.
    const auto row = [&](const char* flag, bool d, bool m, bool o, bool f, bool i) {
        check(supports_option(serve_table(), dense, flag) == d && supports_option(serve_table(), moe, flag) == m &&
                  supports_option(serve_table(), moe_off, flag) == o && supports_option(serve_table(), next, flag) == f &&
                  supports_option(serve_table(), inkling, flag) == i,
              (std::string("option support: ") + flag).c_str());
    };
    row("--lora", true, true, true, true, true);
    row("--dynamic-lora", true, true, true, true, true);
    row("--ablation-gate", true, true, true, true, true);
    for (const char* flag : {"--dynamic-lora", "--ablation-gate"}) {
        check(supports_option(serve_table(), kind("qwen4_moe_text"), flag) && supports_option(serve_table(), muse, flag),
              "Qwen4 MoE and Muse support conditional adapters");
    }
    // Flash-Next (qwen4_exp_text, the `next` row) takes its Looped adapter at a fixed depth (issue #113), but not the
    // prompt split, which refuses an adapter with low-rank updates.
    row("--loop-adapter", true, false, false, true, false);
    row("--loop-passes", true, false, false, true, false);
    row("--loop-default-passes", true, false, false, false, false);
    row("--loop-cd-omega", true, false, false, false, false);
    row("--loop-prompt-split", false, false, false, false, false);
    // Qwen4-35B-A3B takes a loop adapter at a fixed depth, its experts resident (NVFP4) or offloaded (FP8).
    const ScannedModel q4 = kind("qwen4_moe_text"), q4_fp8 = kind("qwen4_moe_text", true);
    check(supports_option(serve_table(), q4, "--loop-adapter") && supports_option(serve_table(), q4, "--loop-passes") &&
              !supports_option(serve_table(), q4, "--loop-default-passes") && !supports_option(serve_table(), q4, "--loop-cd-omega") &&
              supports_option(serve_table(), q4_fp8, "--loop-adapter") && supports_option(serve_table(), q4_fp8, "--loop-passes") &&
              supports_option(serve_table(), q4, "--loop-prompt-split") && supports_option(serve_table(), q4_fp8, "--loop-prompt-split"),
          "option support: Qwen4-35B-A3B loop adapter");
    check(supports_option(serve_table(), q4, "--lora") && supports_option(serve_table(), q4_fp8, "--lora"),
          "option support: Qwen4-35B-A3B LoRA adapter, experts resident or offloaded");
    row("--ablate", true, true, true, true, true);
    // The refusal gate: Inkling 2, the dense Qwen3.8-27B and the Qwen4 family (Flash-Next, Qwen4-35B-A3B either
    // artifact), not the Qwen3.5 MoE models.
    row("--dynamic-ablation", true, false, false, true, true);
    check(supports_option(serve_table(), q4, "--dynamic-ablation") && supports_option(serve_table(), q4_fp8, "--dynamic-ablation"),
          "option support: Qwen4-35B-A3B dynamic ablation");
    row("--q8-weights", false, false, false, false, true);
    row("--weights", false, false, false, false, false);
    row("--kv-window-dtype", false, false, false, false, true);
    row("--expert-state", false, false, true, true, false);
    row("--cpu-rates", false, false, false, true, false);
    row("--expert-tail-skip", false, false, true, true, false);
    row("--embedding-host", true, true, false, false, true);
    row("--rope-yarn-factor", true, true, true, true, false);
    row("--logits-dtype", true, true, true, true, true);
    row("--cache-host-state", true, true, true, false, false);
    row("--device-snapshot-slots", true, true, true, false, false);
    row("--cache-next-turn-ms", true, true, true, true, true);
    // A drafter artifact where classify_family marks the model as taking one (Flash-Next and Inkling here; the
    // Qwen3.8-27B's DSpine drafter is checked in test_library); this dense row is not marked.
    row("--draft-model", false, false, false, true, true);
    // DFlash2 trees in one-row rounds (Qwen4, Inkling 2), and their paths.
    row("--draft-tree-nodes", true, true, true, true, true);
    row("--draft-tree-paths", true, true, true, true, true);
    row("--ngram-draft-tokens", true, true, true, true, true); // Inkling: copies of 1-15 drafts
    row("--ngram-min-match", true, true, true, true, true);
    row("--ngram-tree-nodes", true, true, true, true, true);
    row("--ngram-archive-mib", true, true, true, false, false);
    row("--ngram-volume", false, false, false, true, false);
    row("--preserve-thinking", true, true, true, true, false);
    row("--tool-parameter-names", true, true, true, true, false);
    row("--default-thinking-budget", true, true, true, true, true);
    row("--thinking-budget-message", true, true, true, true, true);
    row("--context-cost-presets", true, true, true, false, false);
    row("--no-cuda-graph", true, true, true, false, true);
    row("--fast-path", true, true, true, true, false);
    row("--max-context", true, true, true, true, true);
    row("--temperature", true, true, true, true, true);
    row("--vision", false, false, false, false, false); // none of these holds a vision component
    check(!supports_option(serve_table(), inkling, "--lm-head-draft"), "--lm-head-draft needs Inkling's proposal/token_rank");
    ScannedModel ranked = inkling;
    ranked.has_proposal = true;
    ranked.has_dspark   = false;
    check(!supports_option(serve_table(), ranked, "--lm-head-draft"),
          "an Inkling artifact with a ranking but no DSpark drafter does not take --lm-head-draft");
    ranked.has_draft_companion = true;
    check(supports_option(serve_table(), ranked, "--lm-head-draft"),
          "an Inkling artifact with a ranking and a DFlash2 companion in the library takes --lm-head-draft");
    ranked.has_draft_companion = false;
    ranked.has_dspark          = true;
    check(supports_option(serve_table(), ranked, "--lm-head-draft"),
          "an Inkling artifact with its ranking and DSpark drafter takes --lm-head-draft");
    check(!supports_context_auto(next) && !supports_context_auto(moe_off) && supports_context_auto(dense) &&
              supports_context_auto(inkling),
          "--max-context auto where experts stay in VRAM");
    const std::vector<std::string> specs = spec_values(inkling);
    check(specs == std::vector<std::string>{"off", "auto", "dflash2", "dspark"}, "Inkling's --spec values");

    // A saved configuration: what the model does not take is gone, and its neighbours and values stay (Inkling takes
    // n-gram copies and their trees).
    Args saved = {"--kv-dtype", "int8", "--preserve-thinking", "--ngram-tree-nodes", "16", "--spec", "mtp",
                  "--ablate",   "x.json", "--rope-yarn-factor=1.5", "--ngram-draft-tokens", "12", "--temperature", "0.7"};
    const std::vector<std::string> removed = strip_unsupported_options(serve_table(), saved, inkling);
    check(saved == Args{"--kv-dtype", "int8", "--ngram-tree-nodes", "16", "--ablate", "x.json", "--ngram-draft-tokens",
                        "12", "--temperature", "0.7"},
          "unsupported options leave the list");
    check(removed.size() == 3 && removed.back() == "--spec", "the removed options are named");
    // Every option the table names, for every model kind, as the table says (one owner: the Engine's).
    for (const OptionTable::Row& option : serve_table().rows) {
        if (option.flag == "--draft-model" || option.flag == "--rope-yarn-factor" ||
            std::find(kNeedsVisionFlags.begin(), kNeedsVisionFlags.end(), option.flag) != kNeedsVisionFlags.end()) {
            continue; // these also ask the artifact (above)
        }
        for (const ScannedModel* model : std::array<const ScannedModel*, 6>{&dense, &moe, &moe_off, &next, &inkling, &muse}) {
            const std::string name(serve_table().kind_name(model->model_type, model->offloaded_experts));
            const bool listed = std::find(option.applies.begin(), option.applies.end(), name) != option.applies.end();
            check(supports_option(serve_table(), *model, option.flag) == listed, ("the table's row: " + option.flag + " on " + name).c_str());
        }
    }
    Args auto_context = {"--max-context", "auto", "--spec", "dflash2"};
    check(strip_unsupported_options(serve_table(), auto_context, next).size() == 1 && !has_flag(auto_context, "--max-context") &&
              has_flag(auto_context, "--spec"),
          "Flash-Next refuses --max-context auto and takes dflash2");
    Args untouched = {"--anything", "1"};
    check(strip_unsupported_options(serve_table(), untouched, kind("other")).empty() && untouched.size() == 2,
          "a model type the launcher does not know is not restricted");

    // Inkling's defaults: auto context and DSpark, nothing the model does not take.
    LibraryScan scan;
    Args defaults = default_args(serve_table(), scan, inkling);
    check(contains(defaults, {"--max-context", "auto"}), "Inkling's context is the server's to size");
    check(contains(defaults, {"--spec", "auto"}) && contains(defaults, {"--draft-tokens", "auto"}), "Inkling drafts with DSpark");
    check(!has_flag(defaults, "--lm-head-draft"), "the server picks the drafting head");
    check(strip_unsupported_options(serve_table(), defaults, inkling).empty(), "Inkling's defaults hold only what it takes");
    ScannedModel ranked_inkling = inkling;
    ranked_inkling.has_proposal = true;
    ranked_inkling.has_dspark   = true;
    check(!has_flag(default_args(serve_table(), scan, ranked_inkling), "--lm-head-draft"),
          "an Inkling artifact with its ranking leaves the shortlist to the server (ProposalHead::Auto)");
    {
        // A DFlash2 companion of this model in the library: it is named (--spec auto then drafts with it, the server
        // choosing its drafting head).
        LibraryScan with_companion;
        ScannedDrafter companion;
        companion.path              = "models/Inkling-2-Mini-DFlash2-Infernix.infernix";
        companion.kind              = "dflash2";
        companion.compatible_models = {ranked_inkling.key};
        with_companion.drafters.push_back(companion);
        ScannedModel bare           = ranked_inkling;
        bare.has_dspark             = false;
        bare.has_draft_companion    = true;
        const Args with             = default_args(serve_table(), with_companion, bare);
        check(contains(with, {"--draft-model", "models/Inkling-2-Mini-DFlash2-Infernix.infernix"}) &&
                  contains(with, {"--spec", "auto"}),
              "an Inkling artifact without DSpark and with a DFlash2 companion in the library defaults to it");
        // With its bundled DSpark drafter the companion is not named: --spec auto drafts with DSpark, which won the
        // agentic replay.
        ScannedModel bundled        = ranked_inkling;
        bundled.has_dspark          = true;
        bundled.has_draft_companion = true;
        const Args kept             = default_args(serve_table(), with_companion, bundled);
        check(!has_flag(kept, "--draft-model") && contains(kept, {"--spec", "auto"}),
              "an Inkling artifact with DSpark keeps it beside a DFlash2 companion in the library");
    }
    ranked_inkling.has_dspark = false;
    check(!has_flag(default_args(serve_table(), scan, ranked_inkling), "--lm-head-draft"),
          "no proposal head without the DSpark drafter it shortlists for");
    Json library_row = option_support_json(serve_table(), inkling);
    check(library_row["context_auto"].get<bool>() && library_row["unsupported"].is_array(), "the form's view");
}

// tests/fixtures/launcher_spec_choices.json holds what the Configure form's drafter controls make of each family's default
// configuration (the web test checks the form against it, test_option_matrix infernix-serve's parser): its defaults are
// default_args', and every --spec value a model is offered has its choice there.
void test_spec_choices_fixture() {
    const std::filesystem::path path =
        std::filesystem::path(INFERNIX_SOURCE_DIR) / "tests" / "fixtures" / "launcher_spec_choices.json";
    std::ifstream in(path, std::ios::binary);
    const Json fixture = Json::parse(in, nullptr, false);
    check(fixture.is_object() && fixture.contains("models") && fixture.at("models").size() >= 8,
          "the drafter choices' fixture is read");
    if (!fixture.is_object() || !fixture.contains("models")) { return; }
    for (const Json& entry : fixture.at("models")) {
        const std::string name = entry.at("name").get<std::string>();
        const Json& facts      = entry.at("model");
        const auto has         = [&facts](const char* fact) { return facts.at(fact).get<bool>(); };
        ScannedModel model;
        model.key                 = "m";
        model.model_type          = facts.at("model_type").get<std::string>();
        model.family              = facts.at("family").get<std::string>();
        model.native_context      = facts.at("native_context").get<std::uint64_t>();
        model.offloaded_experts   = has("offloaded_experts");
        model.has_mtp             = has("has_mtp");
        model.has_dflash          = has("has_dflash");
        model.has_dflash2         = has("has_dflash2");
        model.has_dspark          = has("has_dspark");
        model.accepts_draft_model = has("accepts_draft_model");
        LibraryScan scan;
        for (const Json& listed : entry.at("drafters")) {
            ScannedDrafter drafter;
            drafter.path              = listed.at("path").get<std::string>();
            drafter.kind              = listed.at("kind").get<std::string>();
            drafter.modified          = listed.at("modified").get<std::int64_t>();
            drafter.compatible_models = {model.key};
            scan.drafters.push_back(std::move(drafter));
        }
        const Args defaults = default_args(serve_table(), scan, model);
        check(defaults == entry.at("defaults").get<Args>(),
              (name + ": the fixture's defaults are the launcher's, " + command_line_for_display(defaults)).c_str());
        for (const std::string& value : spec_values(model)) {
            const Json step  = Json::array({Json{{"spec", value}}});
            const Json& list = entry.at("choices");
            check(value == "auto" || std::any_of(list.begin(), list.end(), [&](const Json& choice) { return choice.at("steps") == step; }),
                  (name + ": the fixture holds the choice of --spec " + value).c_str());
        }
    }
}

// A v3 entry file holding `directory`, its artifact id 01 02 .. 10 and 1,000 payload bytes.
void write_test_entry(const std::filesystem::path& path, const Json& directory) {
    const std::string text = directory.dump();
    std::string entry(32, '\0');
    std::memcpy(entry.data(), "NINFER\0\x03", 8);
    for (int i = 0; i < 8; ++i) { entry[8 + i] = static_cast<char>((text.size() >> (8 * i)) & 0xFF); }
    for (int i = 0; i < 16; ++i) { entry[16 + i] = static_cast<char>(i + 1); }
    entry += text;
    entry.resize((entry.size() + 4095) / 4096 * 4096 + 1000, '\0');
    std::ofstream(path, std::ios::binary) << entry;
}

// A continuation file as the reader requires it: the part magic, its number and the artifact's id (write_test_entry's
// 1..16) in its first 32 bytes (the launcher checks them before it lets a model replace the running one).
void write_test_part(const std::filesystem::path& path, std::uint64_t index, std::size_t bytes) {
    std::string part(bytes, 'x');
    std::memcpy(part.data(), "NINPRT\0\x03", 8);
    for (int i = 0; i < 8; ++i) { part[8 + i] = static_cast<char>((index >> (8 * i)) & 0xFF); }
    for (int i = 0; i < 16; ++i) { part[16 + i] = static_cast<char>(i + 1); }
    std::ofstream(path, std::ios::binary) << part;
}

// <artifact>.ngram is the model's own volume (launched without --ngram-volume) only when it holds the artifact's
// table, as infernix-serve requires of that sibling (candidates RX-329); another table there is left to be named.
void test_library_own_volume() {
    const std::filesystem::path root = std::filesystem::temp_directory_path() / "infernix-launcher-test-own-volume";
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
    std::filesystem::create_directories(root);
    write_test_part(root / "Next-00002-of-00002.infernix", 1, 4096 + 2000);
    write_test_entry(root / "Next-00001-of-00002.infernix", flash_next_directory());
    const std::filesystem::path sibling = root / "Next-00001-of-00002.infernix.ngram";
    const std::uint8_t own_id[16]   = {0x59, 0xE5, 0xD7, 0x7E, 0x80, 0x2A, 0xC9, 0x5D,
                                       0x8F, 0xAF, 0x0A, 0x80, 0x0B, 0x8F, 0x23, 0x01};
    const std::uint8_t other_id[16] = {7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7};
    std::size_t pad = 0; // each file a size of its own: the scan's cache keys a file's facts by size and time
    const auto own_volume = [&](const std::string& header) -> std::optional<std::filesystem::path> {
        std::filesystem::remove(sibling, ignored);
        { std::ofstream(sibling, std::ios::binary) << header << std::string(++pad, '\0'); }
        const LibraryScan scan = scan_library({root}, 1);
        const auto model       = std::find_if(scan.models.begin(), scan.models.end(), [](const ScannedModel& m) {
            return m.key == "0102030405060708090a0b0c0d0e0f10";
        });
        check(model != scan.models.end(), "the test artifact is scanned");
        return model != scan.models.end() ? model->own_ngram_volume : std::nullopt;
    };
    // (These volumes are a header and a few bytes, far short of the table's size: DR-828, a truncated sibling is not
    // usable. test_launcher_b.cpp has the complete sibling that is its own.)
    check(!own_volume(volume_header(160, own_id, 0, 0)).has_value(), "the artifact's own table, truncated, beside it is not its own");
    check(!own_volume(volume_header(160, own_id, 0, 3 /* BF16 */)).has_value() &&
              !own_volume(volume_header(90, own_id, 0, 0)).has_value(),
          "the artifact's volume id in another format beside it is not its own");
    check(!own_volume(volume_header(160, other_id, 0, 1)).has_value() &&
              !own_volume(volume_header(90, other_id, 0, 0)).has_value(),
          "another table beside it is not its own");
    std::filesystem::remove_all(root, ignored);
}

// A part file an artifact header names outside the artifact's folder (audit 2026-11-17 LN-10: an absolute path or
// "..") is reported missing and is not one of the model's files, which "Delete model files" deletes.
void test_library_part_paths() {
    const std::filesystem::path root = std::filesystem::temp_directory_path() / "infernix-launcher-test-parts";
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
    const std::filesystem::path models = root / "models";
    std::filesystem::create_directories(models);
    const std::filesystem::path outside = root / "outside.bin";
    { std::ofstream(outside, std::ios::binary) << std::string(4096 + 100, 'x'); }
    write_test_part(models / "Next-00002-of-00002.infernix", 1, 4096 + 2000);
    Json directory     = flash_next_directory();
    directory["files"] = Json::array({{{"path", nullptr}, {"payload_bytes", 1000}},
                                      {{"path", "Next-00002-of-00002.infernix"}, {"payload_bytes", 2000}},
                                      {{"path", "../outside.bin"}, {"payload_bytes", 100}},
                                      {{"path", path_utf8(outside)}, {"payload_bytes", 100}}});
    write_test_entry(models / "Next-00001-of-00002.infernix", directory);

    const LibraryScan scan = scan_library({models}, 2);
    const auto model = std::find_if(scan.models.begin(), scan.models.end(),
                                    [](const ScannedModel& m) { return m.key == "0102030405060708090a0b0c0d0e0f10"; });
    check(model != scan.models.end(), "the test artifact is scanned");
    if (model != scan.models.end()) {
        const bool kept_outside = std::any_of(model->part_files.begin(), model->part_files.end(),
                                              [&](const std::filesystem::path& p) { return p.filename() == "outside.bin"; });
        const auto outside_noted = std::count_if(model->missing_files.begin(), model->missing_files.end(),
                                                 [](const std::string& f) { return f.find("outside") != std::string::npos; });
        check(model->part_files.size() == 1 && !kept_outside, "only the part inside the folder is a model file");
        check(outside_noted == 2, "both parts outside the folder are reported missing");
    }

    // IC-D322: a file the directory names that is another artifact's is not this model's, so deleting the model leaves it.
    // A part cut short still goes with its model, and a name with a folder in it is no part (the engine takes none).
    std::filesystem::create_directories(models / "sub", ignored);
    write_test_part(models / "sub" / "deeper.infernix", 4, 4096 + 100);
    { std::ofstream(models / "Neighbour.infernix", std::ios::binary) << std::string(4096 + 100, 'x'); }
    write_test_part(models / "Cut.infernix", 3, 4096 + 10);
    directory["files"] = Json::array({{{"path", nullptr}, {"payload_bytes", 1000}},
                                      {{"path", "Neighbour.infernix"}, {"payload_bytes", 100}},
                                      {{"path", "Next-00002-of-00002.infernix"}, {"payload_bytes", 4000}},
                                      {{"path", "Cut.infernix"}, {"payload_bytes", 2000}},
                                      {{"path", "sub/deeper.infernix"}, {"payload_bytes", 100}}});
    write_test_entry(models / "Next-00001-of-00002.infernix", directory);
    const LibraryScan again = scan_library({models}, 2);
    const auto broken = std::find_if(again.models.begin(), again.models.end(),
                                     [](const ScannedModel& m) { return m.key == "0102030405060708090a0b0c0d0e0f10"; });
    check(broken != again.models.end(), "IC-D322: the broken artifact is scanned");
    if (broken != again.models.end()) {
        std::vector<std::string> names;
        for (const std::filesystem::path& part : broken->part_files) { names.push_back(part.filename().string()); }
        check(names == std::vector<std::string>{"Cut.infernix"},
              (std::string("IC-D322: only the artifact's own parts are its files, got ") + std::to_string(names.size())).c_str());
    }
    std::filesystem::remove_all(root, ignored);
}

void test_router() {
    std::mutex mutex;
    std::vector<std::string> events;
    std::vector<Router::Switch> switches;
    std::atomic<std::uint32_t> instance{0};
    std::atomic<bool> fail_next{false};
    std::atomic<bool> end_next{false};
    Router* routed = nullptr;
    const auto record = [&](const std::string& event) {
        std::lock_guard lock(mutex);
        events.push_back(event);
    };
    const auto snapshot = [&] {
        std::lock_guard lock(mutex);
        return events;
    };
    Router router(Router::Hooks{
        .load =
            [&](const std::string& key) {
                record("load:" + key);
                std::this_thread::sleep_for(30ms);
                Router::Loaded loaded;
                if (fail_next.exchange(false)) {
                    loaded.error = "boom";
                    return loaded;
                }
                loaded.instance = ++instance;
                loaded.port     = 1000 + static_cast<int>(loaded.instance);
                // The server exits between becoming ready and the load returning.
                if (end_next.exchange(false)) { routed->instance_ended(loaded.instance); }
                loaded.alias         = key;
                loaded.replaced      = loaded.instance > 1 ? "previous" : "";
                loaded.stop_seconds  = 0.25;
                loaded.start_seconds = 0.03;
                return loaded;
            },
        .stop     = [&] { record("stop"); },
        .changed  = [] {},
        .switched =
            [&](const Router::Switch& timing) {
                std::lock_guard lock(mutex);
                switches.push_back(timing);
            },
        .drain_timeout_s = [] { return 60; },
        .load_timeout_s  = [] { return 30; },
        .idle_unload_min = [](const std::string&) { return 0; },
    });
    routed = &router;
    Router::Refusal refusal;
    auto a1 = router.acquire("a", nullptr, refusal);
    check(a1 && a1->port() == 1001, "the first request loads its model");
    auto a2 = router.acquire("a", nullptr, refusal);
    check(a2 && a2->instance() == a1->instance(), "a request for the loaded model is admitted at once");
    // RX-1230: a client that has already gone takes no lease, even for the loaded model.
    {
        Router::Refusal gone;
        const auto none = router.acquire("a", [] { return true; }, gone);
        check(!none && gone.status == 499, "a closed client's request for the loaded model was forwarded");
    }

    // Waits (up to 30 s) for what another thread does next, rather than sleeping a fixed time a loaded machine can
    // outlast before that thread runs.
    const auto settle = [](const auto& done) {
        const auto until = std::chrono::steady_clock::now() + 30s;
        while (!done() && std::chrono::steady_clock::now() < until) { std::this_thread::sleep_for(2ms); }
        return done();
    };
    std::shared_ptr<Router::Lease> b, a3;
    std::thread wants_b([&] { b = router.acquire("b", nullptr, refusal); });
    check(settle([&] { return router.pending_model() == "b"; }), "the switch is asked for");
    // A request for the loaded model arriving after the switch was asked for waits its turn.
    std::thread wants_a([&] { a3 = router.acquire("a", nullptr, refusal); });
    std::this_thread::sleep_for(300ms); // time for a wrongly admitted request or an early load to show
    check(snapshot() == std::vector<std::string>{"load:a"}, "the switch waits for running requests (drain)");
    check(router.pending_model() == "b", "the pending switch is reported");
    a1.reset();
    a2.reset();
    wants_b.join();
    check(b && b->instance() == 2, "the next model loads once the running requests finish");
    {
        // The switch's split: b's request waited the 300 ms drain of a's requests, then the load (30 ms) ran. The
        // router reports it just after it admits b's request.
        (void)settle([&] {
            std::lock_guard lock(mutex);
            return switches.size() >= 2;
        });
        std::lock_guard lock(mutex);
        const bool split =
            switches.size() == 2 && switches[0].key == "a" && switches[0].drain_seconds == 0.0 &&
            switches[1].key == "b" && switches[1].alias == "b" && switches[1].replaced == "previous" &&
            switches[1].drain_seconds >= 0.25 && switches[1].wait_seconds >= switches[1].drain_seconds &&
            switches[1].total_seconds >= switches[1].wait_seconds + 0.025 && switches[1].stop_seconds == 0.25 &&
            switches[1].start_seconds == 0.03 && !switches[1].forced;
        check(split, "each switch reports its wait, drain, stop and start");
    }
    std::this_thread::sleep_for(300ms);
    check(!a3, "a later request for the previous model waits behind the switch");
    b.reset();
    wants_a.join();
    check(a3 && a3->instance() == 3, "then its model loads again, in arrival order");
    check((snapshot() == std::vector<std::string>{"load:a", "load:b", "load:a"}), "load order");
    a3.reset();

    fail_next = true;
    auto c = router.acquire("c", nullptr, refusal);
    check(!c && refusal.code == "model_load_failed" && refusal.message == "boom", "a failed load refuses its requests");
    check(refusal.retry_after_s > 60 && refusal.retry_after_s <= 120, "...with a Retry-After over a minute");
    // Coding tools retry 5xx answers: inside the hold a retry is refused without another load.
    const std::size_t loads_before_retry = snapshot().size();
    auto retried = router.acquire("c", nullptr, refusal);
    check(!retried && refusal.code == "model_load_failed" && refusal.message.starts_with("boom (") &&
              refusal.retry_after_s > 60 && snapshot().size() == loads_before_retry,
          "a retry inside the hold is refused without loading again");
    Router::Refusal peek;
    check(router.held("c", peek) && !router.held("a", peek), "only the failed model is held");
    router.clear_hold("c");
    check(!router.held("c", peek), "a changed configuration ends the hold");
    fail_next = true;
    check(!router.acquire("c", nullptr, refusal) && router.held("c", peek), "a second failure holds it again");
    router.request_load("c", false);
    auto loaded_c = router.acquire("c", nullptr, refusal);
    check(loaded_c != nullptr, "Load in the UI ends the hold and loads the model");
    loaded_c.reset();

    auto held = router.acquire("a", nullptr, refusal);
    check(held != nullptr, "the model loads again after a failure");
    // A switch to x drains held's request; a forced load of d replaces it, and d's switch reports no drain: the
    // 300 ms was x's.
    std::shared_ptr<Router::Lease> x;
    Router::Refusal x_refusal;
    std::thread wants_x([&] { x = router.acquire("x", nullptr, x_refusal); });
    check(settle([&] { return router.pending_model() == "x"; }), "a switch drains the running request");
    std::this_thread::sleep_for(300ms);
    router.request_load("d", true);
    check(settle([&] {
              const std::vector<std::string> forced = snapshot();
              return !forced.empty() && forced.back() == "load:d";
          }),
          "a forced load does not wait for running requests");
    wants_x.join();
    check(!x && x_refusal.code == "model_load_failed", "the drained switch gives way to the forced load");
    {
        (void)settle([&] {
            std::lock_guard lock(mutex);
            return !switches.empty() && switches.back().key == "d";
        });
        std::lock_guard lock(mutex);
        check(!switches.empty() && switches.back().key == "d" && switches.back().forced &&
                  switches.back().drain_seconds == 0.0,
              "a forced switch does not report the drain of the switch it replaced");
    }
    held.reset();

    // Restart (unload, then load the same model) loads it again rather than keeping the old instance.
    const std::size_t before_restart = snapshot().size();
    router.request_unload();
    router.request_load("d", true);
    auto d = router.acquire("d", nullptr, refusal);
    const std::vector<std::string> restarted = snapshot();
    check(d && restarted.size() == before_restart + 2 && restarted[before_restart] == "stop" &&
              restarted.back() == "load:d",
          "a restart stops the model and loads it again");
    d.reset();

    end_next = true;
    auto e = router.acquire("e", nullptr, refusal);
    check(!e && refusal.code == "model_load_failed", "a server that exits as soon as it is ready refuses its requests");
    check(!router.acquire("e", nullptr, refusal) && refusal.retry_after_s > 60, "...and is held like any failed load");
    router.request_load("e", false);
    auto e2 = router.acquire("e", nullptr, refusal);
    check(e2 != nullptr, "Load in the UI loads it again");
    e2.reset();

    // The watchdog's restart of a crashed instance yields to an Unload of it, whether the Unload
    // lands before the crash is seen or after.
    const auto instance_of = [&](const std::string& key) {
        auto lease = router.acquire(key, nullptr, refusal);
        return lease ? lease->instance() : 0U;
    };
    const std::uint32_t f = instance_of("f");
    router.request_unload();
    router.instance_ended(f);
    check(f != 0 && router.unloaded(f) && !router.restart("f", f), "a crashed instance unloaded first is not restarted");
    const std::uint32_t g = instance_of("g");
    router.instance_ended(g);
    router.request_unload();
    check(g > f && !router.restart("g", g), "nor one unloaded after its crash was seen");
    const std::uint32_t h = instance_of("h");
    router.instance_ended(h);
    check(h > g && !router.unloaded(h) && router.restart("h", h), "a crash with no Unload restarts its model");
    check(instance_of("h") > h, "...as a new instance");

    // Attach's admission (RX-129): the attach is queued only while the router is idle, decided with the queueing, so
    // a model loaded during attach's probes is neither replaced nor stopped by it.
    {
        auto lease_h = router.acquire("h", nullptr, refusal);
        check(lease_h && !router.request_load_if_idle("attached:9") && !router.pending_model(),
              "an attach is refused beside a ready model, and nothing is queued");
        std::shared_ptr<Router::Lease> k;
        std::thread wants_k([&] { k = router.acquire("k", nullptr, refusal); });
        check(settle([&] { return router.pending_model() == "k"; }), "a switch to k waits for h's request");
        check(!router.request_load_if_idle("attached:9") && router.pending_model() == "k",
              "an attach is refused while a load is queued, and the queued load stands");
        lease_h.reset();
        wants_k.join();
        check(k != nullptr, "the queued load then runs");
        k.reset();
        const auto stops = [&] {
            const auto all = snapshot();
            return std::count(all.begin(), all.end(), std::string("stop"));
        };
        const auto stopped = stops();
        router.request_unload();
        check(settle([&] { return stops() > stopped; }), "the model unloads");
        check(router.request_load_if_idle("attached:9"), "an idle router admits the attach");
        check(settle([&] { return snapshot().back() == "load:attached:9"; }), "...and loads it");
    }
    router.shutdown();
}

// RX-1425: a failing change notice (the launcher's observer builds JSON) or a throwing cancellation probe leaves no
// phantom waiter behind: a request for another model is still served, not timed out behind an epoch that never pops.
void test_router_observer_failure() {
    using namespace std::chrono_literals;
    std::atomic<bool> fail_notice{false};
    std::atomic<std::uint32_t> instance{0};
    Router router(Router::Hooks{
        .load =
            [&](const std::string& key) {
                Router::Loaded loaded;
                loaded.instance      = ++instance;
                loaded.port          = 2000 + static_cast<int>(loaded.instance);
                loaded.alias         = key;
                loaded.stop_seconds  = 0.01;
                loaded.start_seconds = 0.01;
                return loaded;
            },
        .stop = [] {},
        .changed =
            [&] {
                if (fail_notice.exchange(false)) { throw std::bad_alloc(); }
            },
        .switched        = [](const Router::Switch&) {},
        .drain_timeout_s = [] { return 1; },
        .load_timeout_s  = [] { return 1; },
        .idle_unload_min = [](const std::string&) { return 0; },
    });
    Router::Refusal refusal;
    fail_notice = true;
    {
        std::shared_ptr<Router::Lease> a;
        try {
            a = router.acquire("a", nullptr, refusal);
        } catch (const std::exception&) {}
        check(a && a->port() > 0, "a failed change notice failed the request it announced");
    }
    {
        bool threw = false;
        try {
            (void)router.acquire("b", [] () -> bool { throw std::runtime_error("probe"); }, refusal);
        } catch (const std::runtime_error&) { threw = true; }
        check(threw, "a throwing cancellation probe was not passed to its caller");
    }
    const auto started = std::chrono::steady_clock::now();
    const auto c       = router.acquire("c", nullptr, refusal);
    check(c && std::chrono::steady_clock::now() - started < 20s,
          "a request for another model waited behind a failed request's phantom waiter");
    router.shutdown();
}

// The value a suggestion gives `flag`; none when it leaves the option alone.
std::optional<std::string> change_of(const LoadSuggestion& suggestion, std::string_view flag) {
    for (const FlagChange& change : suggestion.changes) {
        if (change.flag == flag) { return change.value; }
    }
    return std::nullopt;
}

void test_load_advice() {
    // infernix-serve's words when the official 27B NVFP4 did not fit at 240,000 tokens (RTX 5090).
    const std::string kv_error =
        "infernix-serve failed to start: server failed during startup | automatic KV capacity requires 11215218944 "
        "bytes total (10141477120 bytes minimum Engine runtime reservation + 1073741824 bytes automatic headroom), "
        "but only 9738125312 bytes are available after weights";
    check(classify_load_failure(kv_error) == "vram", "a KV reservation shortfall is a VRAM failure");
    // IC-D241: weights larger than the card: no launch parameter helps, so the advice says what would.
    {
        ScannedModel dense_27b;
        dense_27b.family = "qwen3.8-27b";
        const PlanFigures whole = plan_figures(Json{{"vram", {{"weights_bytes", 18ull << 30}, {"planned_bytes", 18ull << 30}}}});
        ResourceFacts small;
        small.vram_total = 16ull << 30;
        const std::vector<LoadSuggestion> none =
            suggest_load_fixes("vram", dense_27b, {"--max-context", "auto", "--max-concurrency", "2"}, whole, small);
        check(none.size() == 2 && none[0].changes.empty() && none[0].title.find("18 GiB") != std::string::npos &&
                  none[0].detail.find("16.0 GiB") != std::string::npos,
              "IC-D241: weights past the card's memory are not said");
        // ...and which models keep their experts in RAM, as far as this computer's RAM holds them.
        const auto others = [&](std::uint64_t ram_total) {
            small.ram_total   = ram_total;
            const auto advice = suggest_load_fixes("vram", dense_27b, {"--max-context", "auto"}, whole, small);
            return advice.size() == 2 && advice[1].changes.empty() ? advice[1].detail : std::string();
        };
        const std::string all = others(0), some_of_them = others((32ull << 30) - (300ull << 20));
        check(all.find("Qwen4-35B-A3B") != std::string::npos && all.find("Mistral 5 Nano") != std::string::npos &&
                  all.find("Qwen3.8-Flash-Next") != std::string::npos && others((64ull << 30) - (300ull << 20)) == all,
              "IC-D241: models that keep their experts in RAM are named");
        check(some_of_them.find("Qwen4-35B-A3B") != std::string::npos && some_of_them.find("Nano") == std::string::npos &&
                  others(16ull << 30).empty(),
              "IC-D241: ...without those this computer's RAM does not hold");
        small.vram_total = 24ull << 30;
        const std::vector<LoadSuggestion> some =
            suggest_load_fixes("vram", dense_27b, {"--max-context", "auto", "--max-concurrency", "2"}, whole, small);
        check(!some.empty() && !some[0].changes.empty(), "IC-D241: ...and are not when they fit the card");
    }
    check(classify_load_failure("SSD tier: the OS let Infernix page-lock only 512 MiB") == "ram", "pinning is RAM");
    check(classify_load_failure("the SSD expert tier needs RAM for at least 4096 experts") == "ram", "the SSD tier is RAM");
    check(!classify_load_failure("startup failed | cannot open the artifact"), "other failures are not resource ones");
    // The memory failures' own words, of each family's start.
    for (const char* error : {"requested Engine runtime reservation requires 9000000000 bytes, but only 8000000000 bytes are available after weights",
                              "Qwen3.8-Flash-Next does not fit in device memory: 9000 MiB free; weights 9500 MiB",
                              "the model's dense weights (21000 MiB) do not fit in the free device memory (20000 MiB) beside the 1024 MiB VRAM headroom",
                              "--max-context auto: no context fits beside the weights in the free VRAM",
                              "Inkling 2: the KV pool (262144 tokens, 9000 MiB), the lanes' state and the workspaces need 12000 MiB with the display "
                              "headroom beside the weights, and 9000 MiB of VRAM is free: lower --max-context or --kv-capacity",
                              "Mistral 5 execution exceeds available VRAM", "Mistral 5 SSD expert tables exceed available VRAM",
                              "Muse Glimmer 1.5: no context fits the free device memory", "CUDA Graph instantiation: out of device memory",
                              "cudaMalloc of 1048576 bytes failed: cudaErrorMemoryAllocation: out of memory",
                              "512 MiB of the model's dense weights were placed in shared system memory by the driver's sysmem fallback: free VRAM "
                              "and start again",
                              "Muse Glimmer: the CUDA graphs spilled to system memory", "Mistral 5 CUDA graphs spilled to system memory",
                              "Qwen4: the KV pool's pages do not fit",
                              "--expert-a4-activations runs Qwen4-35B-A3B's prompt experts W4A4 on resident banks only: drop the offload option "
                              "(--expert-csf) or free the VRAM their 18 GB need",
                              "this artifact's routed experts are W4A4 by their checkpoint, and they were not made resident: drop the offload option "
                              "(--expert-csf) or free the VRAM the experts need, or run them on 16-bit activations (--a16-activations)"}) {
        check(classify_load_failure(error) == "vram", (std::string("a VRAM failure: ") + error).c_str());
    }
    for (const char* error : {"--expert-ram-mib 70000 asks for more Host RAM than is free or pinnable now",
                              "pinned weights need 45.10 GiB, later pins 0.00 GiB and a 4.00 GiB reserve (--ram-free-mib), but only 40.00 GiB of "
                              "physical Host memory is available",
                              "--ngram-residency ram needs 5120 MiB of RAM with the table, the planned memory and --ram-free-mib, and only 2048 MiB of "
                              "physical memory is available",
                              "Mistral 5 weights and host context exceed available RAM", "Mistral 5 execution exceeds available host commit",
                              "Mistral 5 SSD tier needs at least 96 pinned expert slots including staging",
                              "the pinned weights could not be page-locked (cudaHostRegister of 9000000000 bytes failed: out of memory)",
                              "page-locking a Host buffer: page-locking 40.00 GiB more would pass this process's limit",
                              "std::bad_alloc", "bad allocation"}) {
        check(classify_load_failure(error) == "ram", (std::string("a RAM failure: ") + error).c_str());
    }
    // A refusal that names a memory option is none.
    for (const char* error : {"Qwen3.5 applies --vram-headroom-mib only with --kv-capacity auto",
                              "the SSD tier needs a Host tier: --host-context-mib must be positive", "--ram-free-mib is out of range",
                              "--ram-resize must be auto or off", "infernix-serve failed to start: unknown argument: --vram"}) {
        check(!classify_load_failure(error), (std::string("not a memory failure: ") + error).c_str());
    }
    // Nor is a failure after a warning about memory: the errors say why a start ended.
    const auto record = [](const char* level, const char* text) {
        LogRecord out;
        out.level = level;
        out.text  = text;
        return out;
    };
    const std::vector<LogRecord> records = {
        record("warn", "running under WSL2: --ram-free-mib (4096 MiB) and --ram-resize are measured inside the Linux VM, not on the Windows "
                       "host, which cannot reclaim the RAM the engine page-locks"),
        record("warn", "CUDA Graph instantiation: out of device memory at startup; retrying with 1024 MiB more VRAM headroom"),
        record("critical", "server failed during startup | cannot read the chat template missing.jinja")};
    check(!classify_load_failure(load_failure_text("infernix-serve failed to start: " + records.back().text, records)),
          "an earlier warning about memory does not make a memory failure");
    check(classify_load_failure(load_failure_text("it stopped while loading", {record("error", "out of device memory")})) == "vram",
          "an earlier error does");
    // infernix-serve's refusal of a port another program holds (it binds exclusively).
    check(classify_load_failure("infernix-serve failed to start: cannot bind 127.0.0.1:61000: the port is in use "
                                "(another server, an earlier infernix-serve say, holds it): stop it or choose "
                                "another --port") == "port",
          "a port in use is a port failure");
    const std::vector<LoadSuggestion> fixed_port = suggest_port_fixes(61000, true);
    check(!fixed_port.empty() && fixed_port.front().title == "Let the launcher choose the server's port" &&
              std::none_of(fixed_port.begin(), fixed_port.end(), [](const LoadSuggestion& s) { return !s.changes.empty(); }),
          "a fixed port's advice starts with the automatic port, and changes no launch parameter");
    const std::vector<LoadSuggestion> automatic_port = suggest_port_fixes(61000, false);
    check(!automatic_port.empty() && automatic_port.front().title == "Stop the program that holds port 61000",
          "an automatic port's advice names the port's holder");

    ScannedModel dense;
    dense.family = "qwen3.8-27b";
    const Args args = {"--max-context", "240000", "--max-concurrency", "2", "--kv-dtype", "int8", "--host-context-mib", "52000"};
    const ResourceFacts facts{96ull << 30, 60ull << 30, 32607ull << 20, 2ull << 30};
    // The same refusal's figures, as infernix-serve --plan reports them.
    const Json report = Json::parse(R"({"fits": false, "vram": {"left_bytes": 0, "shortfall": {
        "required_bytes": 10141477120, "headroom_bytes": 1073741824, "available_bytes": 9738125312}},
        "ram": {"ram_free_bytes": 4294967296}})");
    const PlanFigures figures = plan_figures(report);
    check(figures.kv_required_bytes == 10141477120ULL && figures.kv_headroom_bytes == 1073741824ULL &&
              figures.kv_available_bytes == 9738125312ULL && figures.ram_free_bytes == 4294967296ULL,
          "the plan's shortfall and RAM figures are read");
    check(!plan_figures(Json::parse(R"({"fits": true, "vram": {"shortfall": null}})")).kv_required_bytes,
          "a plan that fits has no shortfall");
    const std::vector<LoadSuggestion> fixes = suggest_load_fixes("vram", dense, args, figures, facts);
    // Measured: the artifact starts at up to ~196,000 tokens beside the 1 GiB headroom.
    const auto lower = std::find_if(fixes.begin(), fixes.end(), [](const LoadSuggestion& s) {
        return change_of(s, "--max-context").has_value();
    });
    check(lower != fixes.end(), "a smaller context is suggested");
    if (lower != fixes.end()) {
        const std::uint64_t context = std::stoull(*change_of(*lower, "--max-context"));
        check(context >= 160000 && context <= 196000 && context % 4096 == 0, "the suggested context fits, in 4,096 steps");
        check(lower->changes.size() == 1, "a suggestion changes one thing");
    }
    check(std::any_of(fixes.begin(), fixes.end(),
                      [](const LoadSuggestion& s) { return change_of(s, "--vram-headroom-mib") == "0"; }),
          "the headroom can be given up");
    check(std::any_of(fixes.begin(), fixes.end(),
                      [](const LoadSuggestion& s) { return change_of(s, "--max-concurrency") == "1"; }),
          "one lane is suggested");
    check(std::none_of(fixes.begin(), fixes.end(),
                       [](const LoadSuggestion& s) { return change_of(s, "--kv-dtype").has_value(); }),
          "INT8 KV is not suggested again");
    check(std::any_of(fixes.begin(), fixes.end(), [](const LoadSuggestion& s) { return s.changes.empty(); }),
          "other programs' GPU memory is named");

    ScannedModel offloaded;
    offloaded.family            = "qwen3.8-flash-next";
    offloaded.offloaded_experts = true;
    const std::vector<LoadSuggestion> ram = suggest_load_fixes(
        "ram", offloaded, {"--max-context", "262144", "--host-context-mib", "8192"}, figures, facts);
    check(std::any_of(ram.begin(), ram.end(),
                      [](const LoadSuggestion& s) {
                          return change_of(s, "--ram-free-mib") == "12288" && change_of(s, "--expert-ram-mib") == "auto";
                      }),
          "more RAM left free with automatic expert sizing");
    check(std::any_of(ram.begin(), ram.end(),
                      [](const LoadSuggestion& s) { return change_of(s, "--host-context-mib") == "4096"; }),
          "a smaller Host prefix cache");
    // A KV capacity given in tokens does not follow the context: a shorter one alone would come back with the same
    // shortfall. 600,000 tokens in 10.1 GB where 9.7 GB are free: auto holds the context asked for.
    {
        const Args pool = {"--max-context", "131072", "--kv-capacity", "600000", "--kv-dtype", "int8"};
        const PlanFigures short_pool{10141477120ULL, 0, 9738125312ULL, std::nullopt, std::nullopt};
        for (const PlanFigures& known : {short_pool, PlanFigures{}}) {
            const std::vector<LoadSuggestion> kept = suggest_load_fixes("vram", dense, pool, known, facts);
            check(!kept.empty() && change_of(kept.front(), "--kv-capacity") == "auto", "auto comes first for a KV capacity in tokens");
            check(std::none_of(kept.begin(), kept.end(), [](const LoadSuggestion& s) { return change_of(s, "--max-context").has_value(); }),
                  "no shorter context where auto holds this one");
        }
        // One context fills the pool: auto alone would not hold it either.
        const std::vector<LoadSuggestion> both = suggest_load_fixes(
            "vram", dense, {"--max-context", "240000", "--kv-capacity", "240000", "--kv-dtype", "int8"}, short_pool, facts);
        check(!both.empty() && change_of(both.front(), "--kv-capacity") == "auto" && change_of(both.front(), "--max-context").has_value() &&
                  std::stoull(change_of(both.front(), "--max-context").value_or("0")) < 240000,
              "a pool of one context that does not fit: auto and a shorter context together");
        // With offloaded experts auto is a context for every lane, so the capacity shrinks with the context.
        const std::vector<LoadSuggestion> nano = suggest_load_fixes(
            "vram", offloaded, {"--max-context", "262144", "--max-concurrency", "2", "--kv-capacity", "524288"}, PlanFigures{}, facts);
        check(!nano.empty() && change_of(nano.front(), "--max-context") == "131072" && change_of(nano.front(), "--kv-capacity") == "262144",
              "with offloaded experts both are lowered together");
        const std::vector<FlagChange> plain = lower_context({"--max-context", "262144", "--kv-capacity", "auto"}, 131072);
        check(plain.size() == 1 && plain.front().flag == "--max-context", "an automatic capacity follows by itself");
        ScannedModel muse;
        muse.model_type = "muse_glimmer_text";
        const std::vector<LoadSuggestion> stored = suggest_load_fixes("vram", muse, {"--max-context", "262144"}, PlanFigures{}, facts);
        check(std::none_of(stored.begin(), stored.end(), [](const LoadSuggestion& s) { return change_of(s, "--kv-dtype").has_value(); }),
              "Muse Glimmer 1.5 stores INT8 already");
    }
    // Without the plan's figures: the suggestions that need none (no estimated context, no RAM-free figure guessed).
    const std::vector<LoadSuggestion> blind = suggest_load_fixes("vram", dense, args, PlanFigures{}, facts);
    check(std::none_of(blind.begin(), blind.end(),
                       [](const LoadSuggestion& s) { return change_of(s, "--vram-headroom-mib").has_value(); }),
          "no headroom figure without the plan");
    const std::vector<LoadSuggestion> blind_ram =
        suggest_load_fixes("ram", offloaded, {"--max-context", "262144"}, PlanFigures{}, facts);
    check(std::none_of(blind_ram.begin(), blind_ram.end(),
                       [](const LoadSuggestion& s) { return change_of(s, "--ram-free-mib").has_value(); }),
          "no --ram-free-mib suggestion without its current figure");
}

// RX-397: the plan runs where the load runs. This executable is the stand-in server (see main): given --plan it
// reports what its working directory holds.
std::filesystem::path g_self;

int plan_stub(int argc, char** argv) {
    std::string report, artifact = argc > 1 ? argv[1] : "";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--plan") { report = argv[i + 1]; }
    }
    std::error_code ignored;
    const Json out = {{"cwd", path_utf8(std::filesystem::current_path(ignored))},
                      {"adapter_found", std::filesystem::exists("adapter.safetensors", ignored)},
                      {"artifact_found", std::filesystem::exists(artifact, ignored)}};
    std::ofstream(report, std::ios::binary | std::ios::trunc) << out.dump();
    return 0;
}

void test_plan_runs_like_the_load() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path root = fs::temp_directory_path() / "infernix-launcher-test-plan-cwd";
    fs::remove_all(root, ec);
    fs::create_directories(root / "data", ec);
    // The adapter sits in the data folder (the load's working directory); the artifact next to the launcher's own.
    std::ofstream(root / "data" / "adapter.safetensors") << "x";
    std::ofstream(root / "model.infernix") << "x";
    const fs::path previous = fs::current_path(ec);
    fs::current_path(root, ec);
    // Relative artifact, relative data folder, relative adapter.
    const PlanCapture captured =
        capture_serve_plan(g_self, "model.infernix", {"--lora", "adapter.safetensors"}, "data", 30s, {});
    fs::current_path(previous, ec);
    check(captured.run && captured.run->exit_code == 0, "the plan child ran");
    Json report;
    try {
        if (captured.report_text) { report = Json::parse(*captured.report_text); }
    } catch (const Json::exception&) {}
    check(report.is_object(), "the plan report is read although the data folder was relative");
    if (report.is_object()) {
        check(report.value("adapter_found", false), "a relative adapter resolves against the data folder, as in the load");
        check(report.value("artifact_found", false), "the artifact is passed absolute");
        check(fs::weakly_canonical(fs::path(report.value("cwd", std::string())), ec) == fs::weakly_canonical(root / "data", ec),
              "the plan runs in the data folder");
    }
    check(fs::is_empty(root / "data" / "plans", ec), "the plan report is removed");
    fs::remove_all(root, ec);
}

// A plan run that left no report says why in the server's own words (GitHub issue 124).
void test_plan_failure_names_the_reason() {
    const auto says = [](std::string output, int code) { return plan_run_failure(CaptureResult{std::move(output), code}); };
    check(says("infernix-serve: unknown option: --effort\r\nusage: infernix-serve <model.infernix> [options]\r\n", 1) ==
              "infernix-serve refused these settings: unknown option: --effort",
          "refused arguments are named");
    check(says("some other text\nusage: infernix-serve: x\n", 1) == "infernix-serve --plan wrote no report (exit status 1)" &&
              says("", 139) == "infernix-serve --plan wrote no report (exit status 139)",
          "output without a reason gives the exit status");
    check(plan_run_failure(std::nullopt) == "infernix-serve --plan did not finish", "a run that did not finish");
}

// RX-398 / RX-399.
void test_round7_option_and_advice() {
    ScannedModel q35;
    q35.family = "qwen4-35b-a3b";
    // Every spelling Serve's integer parser reads as zero keeps the resident 35B (and its automatic context).
    for (const char* zero : {"0", "00", "+0", "-0", " 0"}) {
        check(!keeps_experts_offloaded({"--expert-tail-skip", zero}), "a numerically zero tail skip is no offload");
        check(!keeps_experts_offloaded({std::string("--expert-tail-skip=") + zero}), "equals form: zero is no offload");
    }
    check(keeps_experts_offloaded({"--expert-tail-skip", "1"}) && keeps_experts_offloaded({"--expert-tail-skip", "01"}),
          "a non-zero tail skip is an offload");
    check(!keeps_experts_offloaded({"--expert-tail-skip", "0.0"}) && !keeps_experts_offloaded({"--expert-tail-skip", "x"}),
          "an invalid tail skip is left for the server to refuse, not read as an offload");
    check(!keeps_experts_offloaded({"--expert-tail-skip", "3", "--expert-tail-skip", "00"}) &&
              keeps_experts_offloaded({"--expert-tail-skip", "00", "--expert-tail-skip", "3"}),
          "the last occurrence decides");
    check(keeps_experts_offloaded({"--expert-tail-skip", "0", "--expert-csf"}) &&
              keeps_experts_offloaded({"--expert-tail-skip", "0", "--expert-stripe", "Z:/s"}) &&
              keeps_experts_offloaded({"--expert-tail-skip", "0", "--expert-ram-mib", "100"}),
          "the other offload options still count");
    Args zero_skip = {"--max-context", "auto", "--expert-tail-skip", "00"};
    check(strip_unsupported_options(serve_table(), zero_skip, q35).empty() && contains(zero_skip, {"--max-context", "auto"}),
          "automatic context stays with --expert-tail-skip 00");

    // A prefix cache without RAM: the Qwen3.5 family keeps it on the GPU, every other family refuses the start.
    for (const auto& [type, refused] : {std::pair{"qwen3_5_text", false}, std::pair{"qwen3_5_moe_text", false},
                                        std::pair{"qwen4_exp_text", true}, std::pair{"qwen4_moe_text", true},
                                        std::pair{"inkling2_loop_text", true}, std::pair{"mistral_large5", true},
                                        std::pair{"muse_glimmer_text", true}}) {
        ScannedModel model;
        model.model_type = type;
        check(refuses_zero_host_tier(model, {"--host-context-mib", "0"}) == refused,
              (std::string("--host-context-mib 0 on ") + type).c_str());
        check(!refuses_zero_host_tier(model, {"--host-context-mib", "4096"}) && !refuses_zero_host_tier(model, {}) &&
                  !refuses_zero_host_tier(model, {"--host-context-mib", "0", "--no-prefix-reuse"}) &&
                  !refuses_zero_host_tier(model, {"--host-context-mib", "0", "--causal-scoring"}),
              (std::string("a size, or no prefix cache, on ") + type).c_str());
    }

    // RX-399: no INT8 KV suggestion for a lossless start; the other fixes stay.
    ScannedModel dense;
    dense.family = "qwen3.8-27b";
    const ResourceFacts facts{96ull << 30, 60ull << 30, 32607ull << 20, 2ull << 30};
    const auto offers_int8 = [&](const Args& args) {
        const std::vector<LoadSuggestion> fixes = suggest_load_fixes("vram", dense, args, PlanFigures{}, facts);
        return std::any_of(fixes.begin(), fixes.end(),
                           [](const LoadSuggestion& s) { return change_of(s, "--kv-dtype") == "int8"; });
    };
    check(offers_int8({"--max-context", "65536"}), "a normal start is offered INT8 KV");
    check(offers_int8({"--max-context", "65536", "--kv-dtype", "bf16"}), "an explicit bf16 start is offered INT8 KV");
    check(!offers_int8({"--max-context", "65536", "--lossless"}), "lossless (implicit bf16) is not offered INT8 KV");
    check(!offers_int8({"--max-context", "65536", "--lossless", "--kv-dtype", "bf16"}),
          "lossless (explicit bf16) is not offered INT8 KV");
    const std::vector<LoadSuggestion> already =
        suggest_load_fixes("vram", dense, {"--max-context", "65536", "--kv-dtype", "int8"}, PlanFigures{}, facts);
    check(!already.empty() && std::none_of(already.begin(), already.end(),
                                           [](const LoadSuggestion& s) { return change_of(s, "--kv-dtype").has_value(); }),
          "an INT8 start is not offered a KV change");
    const std::vector<LoadSuggestion> lossless =
        suggest_load_fixes("vram", dense, {"--max-context", "65536", "--max-concurrency", "2", "--lossless"}, PlanFigures{}, facts);
    check(std::any_of(lossless.begin(), lossless.end(),
                      [](const LoadSuggestion& s) { return change_of(s, "--max-concurrency") == "1"; }) &&
              std::any_of(lossless.begin(), lossless.end(),
                          [](const LoadSuggestion& s) { return change_of(s, "--max-context").has_value(); }) &&
              std::none_of(lossless.begin(), lossless.end(),
                           [](const LoadSuggestion& s) { return change_of(s, "--lossless").has_value(); }),
          "lossless keeps the context and concurrency suggestions, and --lossless");
}

void check_event_log(const std::filesystem::path& dir) {
    std::error_code ignored;
    EventLog log(dir);
    std::vector<std::string> heard;
    log.set_listener([&](const EventRecord& record) { heard.push_back(record.message); });
    log.add("info", "launcher", "first");
    log.add("error", "watchdog", "second line\nwith a break", Json{{"kind", "crash"}});
    const Json page = log.page(0, 10);
    check(page["lines"].size() == 2 && page["lines"][1]["fields"]["kind"] == "crash", "records keep their fields");
    check(log.page(1, 10)["lines"].size() == 1, "a page after a sequence number");
    check(heard == std::vector<std::string>{"first", "second line\nwith a break"}, "the listener hears every record");
    // A record is kept and queued; the file is written by write_files, on the launcher's log thread (audit 2026-11-17
    // P4D-02: a slow log folder held up every thread that logged, the request threads among them).
    check(read_file(dir / EventLog::kEventsFile).value_or("x").empty(), "logging a record writes nothing");
    log.write_files();
    const std::optional<std::string> text = read_file(dir / EventLog::kEventsFile);
    check(text && text->find("  INFO   launcher  first\n") != std::string::npos, "the file has one text line per record");
    check(text && text->find("ERROR  watchdog  second line with a break\n") != std::string::npos, "one record, one line");
    log.add_request_body({{"id", 1}});
    log.write_files();
    check(read_file(dir / EventLog::kRequestsFile) == std::optional<std::string>("{\"id\":1}\n"), "request bodies, one JSON line each");

    const std::filesystem::path moved = dir / "moved";
    std::string error;
    log.add("info", "settings", "queued before the move");
    check(log.set_dir(moved, error), "the log folder can change");
    log.add("info", "settings", "third");
    log.write_files();
    check(read_file(moved / EventLog::kEventsFile).value_or("").find("third") != std::string::npos, "later records go there");
    check(read_file(dir / EventLog::kEventsFile).value_or("").find("queued before the move") != std::string::npos,
          "a record queued before the move is written where it was logged");
    check(log.page(0, 10)["lines"].size() == 4, "the memory keeps the earlier records");
#ifdef _WIN32
    {
        // A full file another program holds open without sharing delete (a tail tool) cannot be
        // rotated: it keeps its records and grows until a later try moves it.
        const std::filesystem::path held_dir = dir / "held";
        std::filesystem::create_directories(held_dir, ignored);
        const std::filesystem::path held = held_dir / EventLog::kEventsFile;
        {
            std::ofstream fill(held, std::ios::binary);
            fill << "oldest record\n" << std::string(EventLog::kEventsLimit - 20, 'x') << '\n';
        }
        HANDLE tail = CreateFileW(held.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        check(tail != INVALID_HANDLE_VALUE, "a tail tool holds the file");
        check(log.set_dir(held_dir, error), "the log folder can change to the held file's");
        log.add("info", "launcher", "past the limit");
        log.write_files();
        const std::string head = read_file(held).value_or("").substr(0, 14);
        check(head == "oldest record\n" && std::filesystem::file_size(held, ignored) > EventLog::kEventsLimit &&
                  !std::filesystem::exists(held_dir / (std::string(EventLog::kEventsFile) + ".1")),
              "a file that cannot be moved keeps its records");
        if (tail != INVALID_HANDLE_VALUE) { CloseHandle(tail); }
        const std::string block(64 << 10, 'y');
        for (int i = 0; i < 20; ++i) { log.add("info", "launcher", block); }
        log.write_files();
        check(read_file(held_dir / (std::string(EventLog::kEventsFile) + ".1")).value_or("").starts_with("oldest record\n") &&
                  std::filesystem::file_size(held, ignored) < EventLog::kEventsLimit,
              "a later try rotates it once it is free");
    }
#endif
}

void test_event_log() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "infernix-launcher-test-events";
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
    check_event_log(dir);
    // After the log, which holds its files open (Windows deletes no open file).
    std::filesystem::remove_all(dir, ignored);
    check(!std::filesystem::exists(dir), "the event log test leaves no files behind");
}

void test_routing() {
    check(wildcard_match("claude-*haiku*", "claude-3-5-HAIKU-20241022"), "wildcards match any run, ignoring case");
    check(wildcard_match("*", "") && wildcard_match("gpt-*", "gpt-") && !wildcard_match("gpt-*", "chatgpt-4"),
          "a pattern matches the whole name");
    check(wildcard_match("a*b*c", "aXbYbZc") && !wildcard_match("a*b*c", "aXbYbZ"), "backtracking");
    const std::vector<ModelRoute> routes = {{"claude-*haiku*", "loaded"}, {"claude-*", "k@00000001"}};
    const auto all_usable = [](const ModelRoute& route) -> std::optional<std::string> { return route.target; };
    check(route_target(routes, "claude-haiku-4-5", all_usable) == std::optional<std::string>("loaded"),
          "the first matching route wins");
    check(!route_target(routes, "gpt-5", all_usable), "no route, no match");
    // A route to a configuration that no longer exists is skipped (docs/launcher.md): a later route that matches and
    // exists still applies, instead of the model being unknown (RX-163).
    const std::vector<ModelRoute> stale = {{"gpt-*", "gone@00000001"}, {"gpt-5*", "k@00000001"}, {"*", "loaded"}};
    const auto exists = [](const ModelRoute& route) -> std::optional<std::string> {
        if (route.target == "gone@00000001") { return std::nullopt; }
        return route.target;
    };
    check(route_target(stale, "gpt-5", exists) == std::optional<std::string>("k@00000001"),
          "a deleted configuration's route is skipped for the next matching route");
    check(route_target(stale, "claude", exists) == std::optional<std::string>("loaded"), "...down to a wildcard");
    check(!route_target({{"gpt-*", "gone@00000001"}}, "gpt-5", exists), "with none left, no route applies");
    check(artifact_key_of("0123@abcd0123") == "0123" && artifact_key_of("0123") == "0123" &&
              is_named_config("0123@abcd0123") && !is_named_config("0123"),
          "configuration ids");
    const std::string id = new_config_id("ff");
    check(id.starts_with("ff@") && id.size() == 11, "a new configuration id is <key>@<8 hex>");
}

void test_launch_scripts() {
    const TakesValue takes = [](std::string_view flag) -> std::optional<bool> {
        if (flag == "--lm-head-draft" || flag == "--preserve-thinking") { return false; }
        return true;
    };
    // The owner's NInfer launch script, abridged.
    const std::string bat =
        "@echo off\r\nrem a comment\r\nset NINFER_CUDA_SYNC=blocking\r\n"
        "\"ninfer-serve.exe\" \"E:\\NInfer-Deploy-V3\\qwen3_8_27b_nvfp4-official.ninfer\" --host 127.0.0.1 --port 8080 "
        "--max-context 220000 --lm-head-draft ^\r\n  --thinking-budget-message \"Time to act:\" --tolerant-tool-calls\r\npause\r\n";
    check(script_shell(bat, "Launch.bat") == ScriptShell::Cmd && script_shell("export A=1\n", "") == ScriptShell::Sh,
          "the script's shell");
    const std::vector<ScriptCommand> commands = parse_launch_script(bat, ScriptShell::Cmd, takes);
    check(commands.size() == 1, "one server command");
    if (commands.size() == 1) {
        const ScriptCommand& command = commands[0];
        check(command.artifact == "E:\\NInfer-Deploy-V3\\qwen3_8_27b_nvfp4-official.ninfer", "the artifact");
        check(contains(command.args, {"--max-context", "220000"}) && contains(command.args, {"--thinking-budget-message", "Time to act:"}) &&
                  has_flag(command.args, "--tolerant-tool-calls"),
              "arguments, quoted and continued");
        // NInfer's bare --tolerant-tool-calls (last on the line; infernix-serve's takes on|off) imports as on.
        Args imported = command.args;
        complete_former_switches(imported);
        check(contains(imported, {"--tolerant-tool-calls", "on"}), "NInfer's bare --tolerant-tool-calls imports as on");
        check(command.env.size() == 1 && command.env[0].first == "NINFER_CUDA_SYNC" && command.env[0].second == "blocking",
              "set VAR=value");
    }
    const std::string sh = "#!/bin/sh\nexport CUDA_VISIBLE_DEVICES=0\nMODEL=/models/a.infernix\n"
                           "INFERNIX_X=1 exec ./infernix-serve \"$MODEL\" --max-context 8192 \\\n  --kv-dtype int8 2>&1 | tee log\n";
    const std::vector<ScriptCommand> posix = parse_launch_script(sh, ScriptShell::Sh, takes);
    check(posix.size() == 1 && posix[0].artifact == "/models/a.infernix" &&
              contains(posix[0].args, {"--kv-dtype", "int8"}) && posix[0].args.size() == 4,
          "a shell script's command, variables expanded, redirections cut");
    check(posix.size() == 1 && posix[0].env.size() == 2, "exported and per-command variables; plain ones stay in the script");

    const std::string out = write_launch_script(ScriptShell::Cmd, "C:\\Infernix\\infernix-serve.exe", "D:\\m.infernix",
                                                {"--thinking-budget-message", "100% done"}, {{"A", "1"}}, "model-a");
    check(out.find("set \"A=1\"") != std::string::npos && out.find("100%% done") != std::string::npos &&
              out.find("--model-id model-a") != std::string::npos,
          "a batch script: variables, %% doubled, a model id");
    check(out.find("chcp 65001") != std::string::npos, "a batch script reads in UTF-8");
    const std::vector<ScriptCommand> batch_round = parse_launch_script(
        write_launch_script(ScriptShell::Cmd, "C:\\R&D\\infernix-serve.exe", "D:\\R&D\\m.infernix",
                            {"--thinking-budget-message", "say \"go\" & act|now"}, {}, "m"),
        ScriptShell::Cmd, takes);
    check(batch_round.size() == 1 && batch_round[0].artifact == "D:\\R&D\\m.infernix" &&
              contains(batch_round[0].args, {"--thinking-budget-message", "say \"go\" & act|now"}),
          "a batch script with cmd's metacharacters written and read back");
    const std::vector<ScriptCommand> round = parse_launch_script(
        write_launch_script(ScriptShell::Sh, "/opt/infernix-serve", "/m/x y.infernix", {"--max-context", "4096"}, {{"A", "it's"}}, "x"),
        ScriptShell::Sh, takes);
    check(round.size() == 1 && round[0].artifact == "/m/x y.infernix" && round[0].env.size() == 1 &&
              round[0].env[0].second == "it's",
          "a shell script written and read back");
    // A launcher whose server has another file name reads back its own exports.
    const std::string renamed =
        write_launch_script(ScriptShell::Cmd, "D:\\builds\\serve-dev.exe", "D:\\m.infernix", {"--max-context", "4096"}, {}, "m");
    check(parse_launch_script(renamed, ScriptShell::Cmd, takes).empty() &&
              parse_launch_script(renamed, ScriptShell::Cmd, takes, "serve-dev.exe").size() == 1,
          "the launcher's own server is recognised by its file name");
}

void test_usage_book() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "infernix-launcher-test-usage";
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
    std::filesystem::create_directories(dir, ignored);
    const std::int64_t now = now_ms();
    {
        UsageBook book(dir);
        UsageSample sample;
        sample.t             = now;
        sample.config_id     = "k";
        sample.model         = "model-k";
        sample.client        = "hermes";
        sample.prompt_tokens = 1000;
        sample.cached_tokens = 600;
        sample.output_tokens = 50;
        sample.decode_tokens = 49;
        book.add(sample);
        // A response that ran a server-side tool: two generations, so 48 of its 50 tokens were decoded.
        sample.decode_tokens = 48;
        sample.failed        = true;
        book.add(sample);
    }
    UsageBook reread(dir);
    const Json rows = reread.rows(local_day(now), local_day(now));
    check(rows.size() == 1 && rows[0]["requests"] == 2 && rows[0]["failed"] == 1 && rows[0]["cached_tokens"] == 1200 &&
              rows[0]["client"] == "hermes" && rows[0]["output_tokens"] == 100 && rows[0]["decode_tokens"] == 97,
          "usage adds up per day, configuration and client, and survives a restart");
    check(reread.rows("1999-01-01", "1999-12-31").empty(), "outside the range nothing");
    {
        // A file saved before rows kept decode tokens: one fewer than the output per request.
        std::ofstream(dir / UsageBook::kFile, std::ios::binary | std::ios::trunc)
            << R"({"schema":1,"rows":[{"day":"2026-11-30","config_id":"k","model":"m","client":"c","requests":3,)"
               R"("failed":0,"prompt_tokens":10,"cached_tokens":0,"prefill_tokens":10,"output_tokens":30,)"
               R"("prefill_s":0.1,"decode_s":0.5}]})";
    }
    const Json old_rows = UsageBook(dir).rows("2026-11-30", "2026-11-30");
    check(old_rows.size() == 1 && old_rows[0]["decode_tokens"] == 27,
          "a row saved without decode tokens estimates them as the output less one per request");
    std::filesystem::remove_all(dir, ignored);
}

void test_release_versions() {
    check(release_version("windows-2026.10.18-174-g52bcb024-dirty") == "2026.10.18", "a build id's release");
    check(release_version("windows-2026.10.09.2") == "2026.10.09.2" && !release_version("g52bcb024"), "tags");
    check(compare_versions("2026.10.18", "2026.10.09.2") > 0 && compare_versions("2026.10.09.2", "2026.10.09") > 0 &&
              compare_versions("2026.10.09", "2026.10.09.0") == 0,
          "versions compare part by part");
}

void test_release_answer() {
    // A release published without notes whose zip GitHub did not hash: both fields are null.
    const std::string unhashed = R"({"tag_name": "windows-2026.11.03", "published_at": "2026-11-03T09:00:00Z",
        "html_url": "https://github.com/Wallawalla47/Infernix/releases/tag/windows-2026.11.03", "body": null,
        "assets": [{"name": "ffmpeg-2026.11.03-source.zip", "size": 10, "digest": null, "browser_download_url": "https://a/f.zip"},
                   {"name": "infernix-2026.11.03-windows-x64.zip", "size": 123, "digest": null,
                    "browser_download_url": "https://a/i.zip"}]})";
    std::optional<Json> release = parse_release(unhashed);
    check(release && (*release)["version"] == "2026.11.03" && (*release)["notes"] == "",
          "a release without notes is read, not refused");
    check(release && (*release)["asset"]["name"] == "infernix-2026.11.03-windows-x64.zip" &&
              (*release)["asset"]["bytes"] == 123 && (*release)["asset"]["sha256"].is_null() &&
              (*release)["asset"]["url"] == "https://a/i.zip",
          "the Windows zip without a digest has no SHA-256");
    release = parse_release(R"({"tag_name": "windows-2026.11.03", "body": "notes", "published_at": null, "html_url": null,
        "assets": [{"name": "infernix-2026.11.03-windows-x64.zip", "size": null, "browser_download_url": "https://a/i.zip",
                    "digest": "sha256:00ff"}]})");
    check(release && (*release)["notes"] == "notes" && (*release)["published_at"] == "" &&
              (*release)["asset"]["sha256"] == "00ff" && (*release)["asset"]["bytes"] == 0,
          "GitHub's sha256: digest is kept; other null fields read as empty");
    release = parse_release(R"({"tag_name": "windows-2026.11.03",
        "assets": [{"name": "infernix-x\\..\\..\\evil-windows-x64.zip", "browser_download_url": "https://a/e.zip"}]})");
    check(release && (*release)["asset"].is_null(), "an asset name that is not a plain file name is no update");
    check(!parse_release("not json") && !parse_release("[1, 2]"), "an answer that is not a JSON object is unreadable");

    check(is_windows_release_asset("infernix-2026.11.03-windows-x64.zip") &&
              is_windows_release_asset("infernix-2026.11.03.2-windows-x64.zip"),
          "release zips");
    check(!is_windows_release_asset("infernix-a/b-windows-x64.zip") && !is_windows_release_asset("infernix-a b-windows-x64.zip") &&
              !is_windows_release_asset("infernix-windows-x64.zip") && !is_windows_release_asset("ffmpeg-1-windows-x64.zip") &&
              !is_windows_release_asset("infernix-1-windows-x64.zip.exe") && !is_windows_release_asset("infernix-1:x-windows-x64.zip"),
          "separators, spaces, other programs and other suffixes are refused");
}

void test_scan_folder() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "infernix-launcher-test-scan";
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
    std::filesystem::create_directories(dir / "sub", ignored);
    const LibraryScan scan = scan_library({dir}, 2);
    check(scan.dirs.size() == 1 && scan.dirs[0].exists && !scan.dirs[0].error, "an empty folder scans whole");
    // The drive's room comes with the scan, so the library routes never ask the drive.
    const Json dirs = to_json(scan)["dirs"];
    check(scan.dirs.size() == 1 && scan.dirs[0].free_bytes && scan.dirs[0].total_bytes &&
              dirs[0]["free_bytes"].is_number() && dirs[0]["total_bytes"].is_number(),
          "the scan records its drive's free and total bytes");
    std::filesystem::remove_all(dir, ignored);
}

// Ablation sidecars (--ablate) in the model folders: a .safetensors file whose metadata names ablate-direction-v3, the
// models whose geometry it fits and the one it was fitted on; a base direction (no cut), another program's safetensors
// file, an adapter's weights and a tools/ablate run's trial sidecars are not listed.
void test_library_sidecars() {
    const std::filesystem::path root = std::filesystem::temp_directory_path() / "infernix-launcher-test-sidecars";
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
    // A safetensors file: `config` as its metadata's config (format `format`), a [rows, 4] F32 direction (its data
    // `data_floats` long, to build a short one) and, with `gate_rows`, a [gate_rows, 4] gate.
    const auto write = [](const std::filesystem::path& path, const Json& config, std::uint64_t rows = 1,
                          std::uint64_t gate_rows = 0, const std::string& format = "ablate-direction-v3",
                          std::uint64_t data_floats = 0) {
        std::filesystem::create_directories(path.parent_path());
        Json header = {{"__metadata__", {{"format", format}, {"config", config.dump()}}},
                       {"direction", {{"dtype", "F32"}, {"shape", {rows, 4}}, {"data_offsets", {0, rows * 16}}}}};
        if (rows == 0) { header.erase("direction"); }
        if (gate_rows != 0) {
            header["gate"] = {{"dtype", "F32"}, {"shape", {gate_rows, 4}}, {"data_offsets", {rows * 16, (rows + gate_rows) * 16}}};
        }
        std::string text = header.dump();
        while (text.size() % 8 != 0) { text.push_back(' '); }
        std::string bytes(8, '\0');
        for (int i = 0; i < 8; ++i) { bytes[i] = static_cast<char>((text.size() >> (8 * i)) & 0xFF); }
        bytes += text + std::string((data_floats != 0 ? data_floats : (rows + gate_rows) * 4) * 4, '\0');
        std::ofstream(path, std::ios::binary) << bytes;
    };
    const std::string id = "00112233445566778899aabbccddeeff";
    const Json cut = {{"alpha_attn_per_layer", {{"1", 1.0}, {"2", 0.0}}},
                      {"alpha_mlp_per_layer", {{"3", 0.5}, {"2", {0.0, 0.0, 0.0}}}},
                      {"artifact_id", id},
                      {"generation", {{"source", "test prompts"}, {"fitted_under", {{"artifact", "M-00001-of-00001.infernix"}}}}}};
    write(root / "refusal-cut.safetensors", cut);
    Json base = cut;
    base["alpha_attn_per_layer"] = Json::object();
    base["alpha_mlp_per_layer"]  = Json::object();
    write(root / "base.safetensors", base);
    write(root / "short.safetensors", cut, 4, 0, "ablate-direction-v3", 10);
    write(root / "other-tool" / "model.safetensors", cut, 1, 0, "pt");
    write(root / "adapter" / "adapter_model.safetensors", cut);
    // A per-pass list (a looped model's layer) counts as a cut when one of its passes is.
    Json looped = base;
    looped["alpha_per_layer"] = {{"2", {0.0, 0.0, 1.5}}};
    write(root / "looped.safetensors", looped);
    // A tools/ablate run directory: its trial sidecars stay out of the library; its candidates (named by their folder)
    // and its export do not.
    std::filesystem::create_directories(root / "run");
    std::ofstream(root / "run" / "run.json", std::ios::binary) << Json{{"schema", "infernix-ablate-run-2"}}.dump();
    write(root / "run" / "fit" / "s1" / "t0" / "sidecar.safetensors", cut);
    write(root / "run" / "candidates" / "mine" / "sidecar.safetensors", cut);
    Json gated = cut;
    gated["gate"] = {{"layers", {3}}, {"weights", {1.0}}, {"thresholds", {{"off", 0.5}, {"on", 0.6}}}, {"calibration", "text"}};
    write(root / "run" / "export" / "share.safetensors", gated, 1, 1);

    const LibraryScan scan = scan_library({root}, 5);
    std::vector<std::string> names;
    for (const ScannedSidecar& sidecar : scan.sidecars) { names.push_back(sidecar.name); }
    check(names == std::vector<std::string>{"looped", "mine", "refusal-cut", "share"},
          "sidecars that cut, a run's candidates and export are listed; a base direction, other files and trials are not");
    check(scan.dirs.size() == 1 && scan.dirs[0].sidecars == 4, "the folder counts its sidecars");
    check(std::any_of(scan.issues.begin(), scan.issues.end(),
                      [](const ScanIssue& issue) { return issue.path.filename() == "short.safetensors"; }),
          "a direction tensor that does not fit in the file is a scan issue");
    check(std::none_of(scan.issues.begin(), scan.issues.end(),
                       [](const ScanIssue& issue) {
                           return issue.path.parent_path().filename() == "other-tool" ||
                                  issue.path.parent_path().filename() == "adapter";
                       }),
          "another program's safetensors file and an adapter's weights are no issue");
    if (scan.sidecars.size() == 4) {
        const ScannedSidecar& sidecar = scan.sidecars[2];
        check(sidecar.direction_dim == 4 && sidecar.rows == 1 && sidecar.attn_layers == 1 && sidecar.mlp_layers == 1 &&
                  sidecar.layer_bound == 4 && sidecar.bytes == std::filesystem::file_size(sidecar.path) &&
                  sidecar.path == root / "refusal-cut.safetensors" && sidecar.artifact_id == id &&
                  sidecar.fitted_artifact == "M-00001-of-00001.infernix" && sidecar.source == "test prompts",
              "a sidecar's geometry, cut layers and provenance");
        check(scan.sidecars[0].attn_layers == 1 && scan.sidecars[0].mlp_layers == 1,
              "a per-pass list with a pass above 0 cuts its layer");
        const Json json = to_json(scan)["sidecars"];
        check(json.size() == 4 && json[2]["direction_dim"] == 4 && json[2]["artifact_id"] == id,
              "the library lists the sidecars");
        check(json.size() == 4 && json[2]["gated"] == false && json[3]["gated"] == true,
              "a sidecar with a gate is gated; one without is not");

        ScannedModel model;
        model.key         = id;
        model.hidden_size = 4;
        model.num_layers  = 4;
        check(sidecar_fits(model, sidecar), "a sidecar fits a model of its hidden size and layers");
        ScannedModel fewer = model;
        fewer.num_layers   = 3;
        ScannedModel wider = model;
        wider.hidden_size  = 8;
        check(!sidecar_fits(fewer, sidecar) && !sidecar_fits(wider, sidecar),
              "not one with fewer layers than its tables name, nor another hidden size");
        ScannedSidecar stack = sidecar;
        stack.rows           = 2;
        check(!sidecar_fits(model, stack), "a per-layer stack needs one row a layer");

        const auto gates = root / "detectors";
        Json config = {{"artifact_id", id}, {"position", "last_user_end"}, {"n_layers", 4}, {"gate", gated["gate"]}};
        write(gates / "only.safetensors", config, 0, 1, "ablate-gate-v1");
        write(gates / "short.safetensors", config, 0, 1, "ablate-gate-v1", 3);
        config["n_layers"] = 3;
        write(gates / "bad-layer.safetensors", config, 0, 1, "ablate-gate-v1");
        const auto detectors = scan_library({gates}, 6);
        check(detectors.sidecars.size() == 1 && detectors.issues.size() == 2,
              "list standalone gates and flag truncated data and out-of-range probes");
        if (detectors.sidecars.size() == 1) {
            const auto& gate = detectors.sidecars.front();
            auto deeper = model;
            deeper.num_layers = 5;
            check(gate.gated && gate.gate_only && to_json(detectors)["sidecars"][0]["gate_only"] == true &&
                      sidecar_fits(model, gate) && !sidecar_fits(deeper, gate) && !sidecar_fits(wider, gate),
                  "a standalone gate needs exact model depth and width even for a single probe row");
        }
    }
    std::filesystem::remove_all(root, ignored);
}

// Old-format sidecars (a folder's sidecar.json, ablate-direction-v2) are listed for Convert, never as sidecars; Convert
// writes the one-file sidecar with the old files' bytes and fields, keeps the old files (sidecar.json renamed), and
// refuses what it cannot convert.
void test_old_sidecar_conversion() {
    const std::filesystem::path root = std::filesystem::temp_directory_path() / "infernix-launcher-test-old-sidecars";
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
    const auto write = [](const std::filesystem::path& path, const std::string& bytes) {
        std::filesystem::create_directories(path.parent_path());
        std::ofstream(path, std::ios::binary) << bytes;
    };
    const auto floats = [](std::size_t n, float base) {
        std::string out(n * 4, '\0');
        for (std::size_t i = 0; i < n; ++i) {
            const float v = base + static_cast<float>(i) * 0.25F;
            std::memcpy(out.data() + i * 4, &v, 4);
        }
        return out;
    };
    const Json generation = {{"source", "test prompts"}, {"notes", "n"}};
    const Json shared = {{"format", "ablate-direction-v2"},   {"direction_dtype", "float32"},
                         {"direction_dim", 4},                {"direction_layout", "shared"},
                         {"direction_file", "d.f32.bin"},     {"default_alpha", 0.0},
                         {"alpha_attn_per_layer", {{"1", 1.5}}}, {"artifact_id", "00112233445566778899aabbccddeeff"},
                         {"generation", generation}};
    write(root / "shared" / "sidecar.json", shared.dump());
    write(root / "shared" / "d.f32.bin", floats(4, 1.0F));
    Json stack = shared;
    stack["direction_layout"] = "per_layer";
    stack.erase("artifact_id");
    write(root / "stack" / "sidecar.json", stack.dump());
    write(root / "stack" / "d.f32.bin", floats(12, -1.0F));
    Json gated = shared;
    gated["gate"] = {{"layers", {1, 2}}, {"weights", {1.0, 0.5}}, {"thresholds", {{"off", 0.4}, {"on", 0.5}}},
                     {"calibration", "text"}, {"direction_file", "gate.f32.bin"}};
    write(root / "gated" / "sidecar.json", gated.dump());
    write(root / "gated" / "d.f32.bin", floats(4, 2.0F));
    write(root / "gated" / "gate.f32.bin", floats(8, 3.0F));
    write(root / "gated" / "gate-calibration.json", Json{{"scores", {{"off", {0.5, 0.6}}}}, {"rank", 4}}.dump());
    write(root / "gated" / "README.md", "measurements");
    Json escape = shared;
    escape["direction_file"] = "../shared/d.f32.bin";
    write(root / "escape" / "sidecar.json", escape.dump());
    Json base = shared;
    base["alpha_attn_per_layer"] = Json::object();
    write(root / "base" / "sidecar.json", base.dump());
    write(root / "base" / "d.f32.bin", floats(4, 1.0F));
    // An old tools/ablate run's export: converted to sidecar.safetensors in its folder (named by the folder).
    write(root / "run" / "run.json", Json{{"schema", "infernix-ablate-run-2"}}.dump());
    write(root / "run" / "export" / "share" / "sidecar.json", shared.dump());
    write(root / "run" / "export" / "share" / "d.f32.bin", floats(4, 1.0F));

    LibraryScan scan = scan_library({root}, 5);
    std::vector<std::string> names;
    for (const OldSidecar& old : scan.old_sidecars) { names.push_back(old.name); }
    check(names == std::vector<std::string>{"escape", "gated", "share", "shared", "stack"},
          "old sidecars that cut are listed for Convert (a base direction is not)");
    check(scan.sidecars.empty(), "and none of them as a sidecar --ablate takes");
    for (const OldSidecar& old : scan.old_sidecars) {
        if (old.name == "escape") {
            check(old.problem && old.problem->find("not a file name") != std::string::npos,
                  "a direction file named outside its folder cannot be converted");
        }
        if (old.name == "share") {
            check(old.target == root / "run" / "export" / "share" / "sidecar.safetensors",
                  "a run's sidecar converts to its folder's sidecar.safetensors");
        }
    }

    for (const char* name : {"shared", "stack", "gated"}) {
        const std::filesystem::path folder = root / name;
        const SidecarConversion done       = convert_old_sidecar(folder / "sidecar.json");
        check(done.target == folder / (std::string(name) + ".safetensors"), (std::string(name) + ": <folder>/<name>.safetensors").c_str());
        check(!std::filesystem::exists(folder / "sidecar.json") && std::filesystem::exists(folder / "sidecar.v2.json") &&
                  std::filesystem::exists(folder / "d.f32.bin"),
              (std::string(name) + ": the old files are kept, sidecar.json as sidecar.v2.json").c_str());
        const std::string bytes = *read_file(done.target);
        std::uint64_t n         = 0;
        for (int i = 0; i < 8; ++i) { n |= static_cast<std::uint64_t>(static_cast<unsigned char>(bytes[i])) << (8 * i); }
        const Json header = Json::parse(bytes.substr(8, n));
        std::optional<std::string> issue;
        const std::optional<ScannedSidecar> parsed = parse_sidecar(done.target, header, bytes.size() - 8 - n, issue);
        check(n % 8 == 0 && parsed && !issue && parsed->direction_dim == 4 && parsed->attn_layers == 1,
              (std::string(name) + ": the new file is a sidecar the library reads").c_str());
        const Json config = Json::parse(header["__metadata__"]["config"].get<std::string>());
        const std::string direction = *read_file(folder / "d.f32.bin");
        check(bytes.compare(8 + n, direction.size(), direction) == 0 && config["generation"] == generation &&
                  config["alpha_attn_per_layer"] == shared["alpha_attn_per_layer"] && !config.contains("direction_file") &&
                  !config.contains("format") && !config.contains("default_alpha"),
              (std::string(name) + ": the direction's bytes and the cut's fields, without v2's layout fields").c_str());
        if (std::string(name) == "stack") {
            check(header["direction"]["shape"] == Json{3, 4} && !config.contains("artifact_id"), "stack: [3, 4] rows");
        }
        if (std::string(name) == "gated") {
            const std::string rows = *read_file(folder / "gate.f32.bin");
            check(bytes.compare(8 + n + direction.size(), std::string::npos, rows) == 0 &&
                      header["gate"]["shape"] == Json{2, 4} && parsed && parsed->gated &&
                      config["gate"] == Json{{"layers", {1, 2}}, {"weights", {1.0, 0.5}},
                                             {"thresholds", {{"off", 0.4}, {"on", 0.5}}}, {"calibration", "text"}} &&
                      config["gate_fit"]["rank"] == 4 && std::filesystem::exists(folder / "README.md"),
                  "gated: the gate's rows as its tensor, its calibration report as gate_fit");
        }
    }
    bool refused = false;
    try {
        (void)convert_old_sidecar(root / "escape" / "sidecar.json");
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused && !std::filesystem::exists(root / "escape" / "escape.safetensors"), "Convert refuses what it cannot convert");
    write(root / "stack2" / "sidecar.json", stack.dump());
    write(root / "stack2" / "d.f32.bin", floats(12, -1.0F));
    write(root / "stack2" / "stack2.safetensors", "someone else's");
    refused = false;
    try {
        (void)convert_old_sidecar(root / "stack2" / "sidecar.json");
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused && *read_file(root / "stack2" / "stack2.safetensors") == "someone else's" &&
              std::filesystem::exists(root / "stack2" / "sidecar.json"),
          "Convert never overwrites a file of the new file's name");

    scan = scan_library({root}, 5);
    names.clear();
    for (const ScannedSidecar& sidecar : scan.sidecars) { names.push_back(sidecar.name); }
    check(names == std::vector<std::string>{"gated", "shared", "stack"}, "the converted sidecars are listed as sidecars");
    names.clear();
    for (const OldSidecar& old : scan.old_sidecars) { names.push_back(old.name); }
    check(names == std::vector<std::string>{"escape", "share", "stack2"}, "and no longer as old ones");
    std::filesystem::remove_all(root, ignored);
}

// LoRA adapters (--lora) in the model folders: a folder with adapter_config.json and adapter_model.safetensors, the
// models of the base it names, and the Hub's adapter search.
void test_library_adapters() {
    // Two owners' adapters of one name download into folders of their own.
    check(adapter_folder_name("alice/qwen-lora") == "alice--qwen-lora" &&
              adapter_folder_name("bob/qwen-lora") != adapter_folder_name("alice/qwen-lora"),
          "an adapter's download folder names its owner");
    const std::filesystem::path root = std::filesystem::temp_directory_path() / "infernix-launcher-test-adapters";
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
    const auto write = [](const std::filesystem::path& path, const std::string& text) {
        std::filesystem::create_directories(path.parent_path());
        std::ofstream(path, std::ios::binary) << text;
    };
    const Json pi_config = {{"peft_type", "LORA"},
                            {"base_model_name_or_path", "Qwen/Qwen3.8-27B"},
                            {"r", 32},
                            {"lora_alpha", 64},
                            {"rank_pattern", {{"model.layers.3.mlp.down_proj", 64}}},
                            {"target_modules", Json::array({"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"})},
                            {"use_rslora", false}};
    write(root / "Qwen3.8-27B-pi-adapted" / "adapter_config.json", pi_config.dump());
    write(root / "Qwen3.8-27B-pi-adapted" / "adapter_model.safetensors", std::string(100, 'x'));
    // A GGUF adapter's folder, or a download still running: no weights, so no adapter.
    write(root / "gguf-only" / "adapter_config.json", pi_config.dump());
    write(root / "gguf-only" / "adapter.gguf", std::string(10, 'x'));
    write(root / "broken" / "adapter_config.json", "{not json");
    write(root / "broken" / "adapter_model.safetensors", std::string(10, 'x'));

    const LibraryScan scan = scan_library({root}, 2);
    check(scan.adapters.size() == 1 && scan.dirs.size() == 1 && scan.dirs[0].adapters == 1,
          "an adapter folder needs both files");
    if (scan.adapters.size() == 1) {
        const ScannedAdapter& adapter = scan.adapters[0];
        check(adapter.name == "Qwen3.8-27B-pi-adapted" && adapter.bytes == 100 &&
                  path_utf8(adapter.path.filename()) == adapter.name,
              "an adapter is its folder, sized by its weights");
        check(adapter.config.base_model == "Qwen/Qwen3.8-27B" && adapter.config.rank == 32u &&
                  adapter.config.max_rank == 64u && adapter.config.alpha == 64.0 &&
                  adapter.config.target_modules.size() == 7 && !adapter.config.rslora,
              "the config's base model, ranks, alpha and modules");
        const Json json = to_json(scan)["adapters"];
        check(json.size() == 1 && json[0]["config"]["max_rank"] == 64 && json[0]["config"]["base_model"] == "Qwen/Qwen3.8-27B",
              "the library lists the adapter with its config");
    }
    check(std::any_of(scan.issues.begin(), scan.issues.end(),
                      [](const ScanIssue& issue) { return issue.path.parent_path().filename() == "broken"; }),
          "an unreadable config is a scan issue");

    ScannedModel qwen38;
    qwen38.key         = "38";
    qwen38.model_type  = "qwen3_5_text";
    qwen38.hidden_size = 5120;
    qwen38.family      = "qwen3.8-27b";
    ScannedModel qwen36 = qwen38;
    qwen36.key          = "36";
    qwen36.family       = "qwen3.6-27b";
    ScannedModel moe    = qwen38;
    moe.model_type      = "qwen3_5_moe_text";
    moe.num_experts     = 256;
    moe.family          = "qwen3.6-35b-a3b";
    ScannedAdapter adapter;
    adapter.config.base_model = "unsloth/Qwen3.8-27B-bnb-4bit";
    check(adapter_matches(qwen38, adapter), "an adapter of a Qwen3.8-27B repackaging fits Qwen3.8-27B");
    check(!adapter_matches(qwen36, adapter) && !adapter_matches(moe, adapter), "nor another base or a MoE model");
    adapter.config.base_model.reset();
    check(!adapter_matches(qwen38, adapter), "an adapter that names no base fits no model");
    // Inkling 2 Mini (its routed experts are no obstacle: --lora adapts its attention and message gates).
    ScannedModel inkling = qwen38;
    inkling.model_type   = "inkling2_loop_text";
    inkling.num_experts  = 128;
    inkling.family       = "inkling2-mini";
    check(!adapter_matches(inkling, adapter), "an adapter that names no base fits no Inkling either");
    adapter.config.base_model = "thinkingmachines/Inkling-2-Mini";
    check(adapter_matches(inkling, adapter), "an adapter of Inkling 2 Mini fits an Inkling artifact");
    check(!adapter_matches(qwen38, adapter), "and not a 27B");
    adapter.config.base_model = "unsloth/Qwen3.8-27B-bnb-4bit";
    check(!adapter_matches(inkling, adapter), "a 27B adapter does not fit Inkling");
    // Qwen4-35B-A3B, its experts resident or offloaded: its own adapters, not a 27B's or the Qwen3.6-35B-A3B's.
    ScannedModel qwen4      = moe;
    qwen4.model_type        = "qwen4_moe_text";
    qwen4.family            = "qwen4-35b-a3b";
    ScannedModel qwen4_fp8  = qwen4;
    qwen4_fp8.offloaded_experts = true;
    check(!adapter_matches(qwen4, adapter), "a 27B adapter does not fit Qwen4-35B-A3B");
    adapter.config.base_model = "Qwen/Qwen4-35B-A3B";
    check(adapter_matches(qwen4, adapter) && adapter_matches(qwen4_fp8, adapter),
          "an adapter of Qwen4-35B-A3B fits its artifacts, experts resident or offloaded");
    check(!adapter_matches(moe, adapter) && !adapter_matches(qwen38, adapter), "and not the Qwen3.6-35B-A3B or a 27B");
    // The Qwen3.5 MoE models and Flash-Next, whose attention projections --lora adapts (docs/lora.md).
    ScannedModel next = moe;
    next.model_type   = "qwen4_exp_text";
    next.family       = "qwen3.8-flash-next";
    adapter.config.base_model = "Qwen/Qwen3.6-35B-A3B";
    check(adapter_matches(moe, adapter) && !adapter_matches(next, adapter) && !adapter_matches(qwen38, adapter),
          "an adapter of Qwen3.6-35B-A3B fits its artifacts alone");
    adapter.config.base_model = "Qwen/Qwen3.8-Flash-Next";
    check(adapter_matches(next, adapter) && !adapter_matches(moe, adapter), "an adapter of Qwen3.8-Flash-Next fits its artifacts alone");
    std::filesystem::remove_all(root, ignored);

    // The Hub's model list: only repositories with both files at their root.
    const Json models = Json::array(
        {{{"id", "harness-hub/Qwen3.8-27B-pi-adapted"},
          {"downloads", 2383},
          {"likes", 40},
          {"lastModified", "2026-11-21T04:31:16.000Z"},
          {"gated", false},
          {"siblings", Json::array({{{"rfilename", "adapter_config.json"}}, {{"rfilename", "adapter_model.safetensors"}}})}},
         {{"id", "someone/gguf-lora"},
          {"siblings", Json::array({{{"rfilename", "adapter_config.json"}}, {{"rfilename", "lora.gguf"}}})}},
         {{"id", "someone/checkpoints"},
          {"siblings",
           Json::array({{{"rfilename", "step-100/adapter_config.json"}}, {{"rfilename", "step-100/adapter_model.safetensors"}}})}},
         {{"id", "someone/gated-lora"},
          {"gated", "manual"},
          {"siblings", Json::array({{{"rfilename", "adapter_model.safetensors"}}, {{"rfilename", "adapter_config.json"}}})}}});
    const std::vector<HfAdapter> found = parse_adapter_search(models.dump());
    check(found.size() == 2 && found[0].repo == "harness-hub/Qwen3.8-27B-pi-adapted" && found[0].downloads == 2383 &&
              !found[0].gated && found[1].repo == "someone/gated-lora" && found[1].gated,
          "the Hub search keeps the adapters --lora reads, in order, with their gating");
    bool refused = false;
    try {
        (void)parse_adapter_search("{\"error\": \"x\"}");
    } catch (const std::runtime_error&) { refused = true; }
    check(refused, "an answer that is not a list is an error");
}

void test_exit_meaning() {
#ifdef _WIN32
    check(exit_status_meaning(static_cast<int>(0xC0000005u), true).find("access violation") != std::string::npos, "0xC0000005");
    check(exit_status_meaning(static_cast<int>(0xC0000409u), true).find("fail-fast") != std::string::npos, "0xC0000409");
    // The loader's statuses: the server never started, and the note names the release to take the DLLs from.
    for (const unsigned status : {0xC0000135u, 0xC0000139u, 0xC000007Bu, 0xC0000142u}) {
        const std::string meaning = exit_status_meaning(static_cast<int>(status), false);
        check(meaning.starts_with("could not start: a DLL") &&
                  meaning.find("https://github.com/Wallawalla47/Infernix/releases/latest") != std::string::npos &&
                  meaning.find("crashed") == std::string::npos,
              "a DLL load failure names the release instead of a crash");
    }
#else
    check(exit_status_meaning(128 + SIGSEGV, true).find("segmentation fault") != std::string::npos, "SIGSEGV");
    const std::string killed = exit_status_meaning(128 + SIGKILL, true);
    check(killed.find("out-of-memory") != std::string::npos && killed.find("systemd-oomd") != std::string::npos,
          "SIGKILL names both memory-pressure killers");
#endif
    check(exit_status_meaning(1, false) == "failed to start", "infernix-serve's own statuses first");
    // taskkill /F ends a serving server with status 1: not a startup failure.
    check(exit_status_meaning(1, true).find("exited unexpectedly") != std::string::npos, "status 1 while serving");
}

void test_events() {
    check(EventHub::format("toast", Json{{"a", 1}}) == "event: toast\ndata: {\"a\":1}\n\n", "SSE framing");
    EventHub hub;
    auto subscription = hub.subscribe();
    hub.publish("x", Json{{"n", 1}});
    const auto event = subscription->next(100ms);
    check(event && event->find("event: x") == 0, "a subscriber receives published events");
    hub.close_all();
    check(subscription->closed() && !subscription->next(10ms), "closing ends subscriptions");
}

} // namespace

// Download checks: git blob ids (`git hash-object`, Python's hashlib for the longer ones).
void test_blob_ids() {
    check(git_blob_id("") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391" &&
              git_blob_id("hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a",
          "git's own blob ids");
    check(git_blob_id(std::string(55, 'b')) == "13836c2549eab2ac757d0279ebbb2641a6a6e1ac",
          "a header and contents one byte short of a block pad into another");
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "infernix-launcher-test-blob";
    {
        std::ofstream out(path, std::ios::binary);
        out << std::string(1000, 'a');
    }
    const std::atomic<bool> cancel{false};
    check(git_blob_id_file(path, cancel) == std::optional<std::string>("a50be72b20f0e3f078d252e8e56b11b4bec67509"),
          "a file's blob id, over several blocks");
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
}

// The chat list reads each file once until it changes, a save through the store or a file
// replaced beside it.
void test_chats() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "infernix-launcher-test-chats";
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
    ChatStore store(dir);
    const Json first = store.put("a", Json{{"title", "first"}, {"messages", Json::array()}, {"updated_at", 1}});
    store.put("b", Json{{"title", "second"}, {"messages", Json::array({1})}, {"updated_at", 2}});
    Json list = store.list();
    check(list.size() == 2 && list[0]["id"] == "b" && list[0]["messages"] == 1 && list[1]["title"] == "first",
          "chat summaries, newest first");
    check(first["revision"] == 1, "a new chat is stored at revision 1");
    const Json renamed = store.put("a", Json{{"title", "renamed"}, {"messages", Json::array()}, {"updated_at", 3},
                                             {"revision", first["revision"]}});
    list = store.list();
    check(list.size() == 2 && list[0]["title"] == "renamed" && renamed["revision"] == 2 && list[0]["revision"] == 2,
          "a save shows in the next list, one revision on");
    write_file_atomic(dir / "b.json", Json{{"id", "b"}, {"title", "edited beside it"}, {"messages", Json::array()},
                                           {"updated_at", 4}}
                                          .dump());
    list = store.list();
    check(list.size() == 2 && list[0]["title"] == "edited beside it", "a file replaced outside the store is read again");
    check(store.remove("a") && store.list().size() == 1 && store.get("b").has_value(), "a removed chat leaves the list");

    // RX-159: a tab's older copy cannot replace a chat another tab has saved since. Tab 1 and tab 2 both hold revision
    // 1 of "t"; tab 2 saves a third turn; tab 1's save of its older copy (a rename, in the page's whole-chat save) is
    // refused and the third turn stays.
    const Json t1 = store.put("t", Json{{"title", "turns"}, {"messages", Json::array({1, 2})}, {"updated_at", 10}});
    Json tab2     = *store.get("t");
    tab2["messages"].push_back(3);
    const Json t2 = store.put("t", tab2);
    check(t1["revision"] == 1 && t2["revision"] == 2, "each save moves the revision on");
    bool conflict = false;
    try {
        store.put("t", Json{{"title", "renamed in an older tab"}, {"messages", Json::array({1, 2})}, {"updated_at", 11},
                            {"revision", t1["revision"]}});
    } catch (const ChatConflict&) { conflict = true; }
    check(conflict, "a save made from an older revision is refused");
    check(store.get("t").value_or(Json::object()).value("messages", Json::array()).size() == 3,
          "...and the turn another tab saved is still stored");
    // The title alone changes in place, whichever copy the page holds.
    const Json titled = store.rename("t", "renamed");
    const Json stored = store.get("t").value_or(Json::object());
    check(titled["title"] == "renamed" && titled["revision"] == 3 && stored.value("messages", Json::array()).size() == 3 &&
              stored.value("title", "") == "renamed",
          "a rename keeps the stored turns");
    bool missing = false;
    try {
        (void)store.rename("nothere", "x");
    } catch (const ChatMissing&) { missing = true; }
    check(missing, "renaming a chat that is not stored says so");

    // RX-169: a save that is refused leaves the stored chat and its listing as they were (a null title used to be
    // written first, and then made the chat unreadable to the list).
    const Json good = store.put("g", Json{{"title", "good"}, {"messages", Json::array({1})}, {"updated_at", 20}});
    bool rejected   = false;
    try {
        store.put("g", Json{{"title", nullptr}, {"messages", Json::array()}, {"updated_at", 21}, {"revision", good["revision"]}});
    } catch (const std::exception&) { rejected = true; }
    bool listed = false;
    for (const Json& chat : store.list()) { listed = listed || (chat["id"] == "g" && chat["title"] == "good"); }
    check(rejected && json_or<std::string>(store.get("g").value_or(Json::object()), "title", "") == "good" && listed,
          "a rejected save leaves the stored chat and its listing unchanged");

    // RX-473: a tab autosaving its open copy after another tab deleted the chat must not bring the chat back.
    const Json doomed = store.put("d", Json{{"title", "doomed"}, {"messages", Json::array({1})}, {"updated_at", 30}});
    const Json held   = *store.get("d");
    check(store.remove("d") && !store.get("d").has_value(), "a chat is deleted");
    bool resurrected = true;
    try {
        store.put("d", held);
    } catch (const ChatConflict&) { resurrected = false; }
    bool listed_again = false;
    for (const Json& chat : store.list()) { listed_again = listed_again || chat["id"] == "d"; }
    check(!resurrected && !store.get("d").has_value() && !listed_again && doomed["revision"] == 1,
          "a save of a deleted chat's older copy is refused and the chat stays deleted");
    check(store.put("d", Json{{"title", "new"}, {"messages", Json::array()}, {"updated_at", 31}})["revision"] == 1,
          "a chat that was never stored is still created at revision 0");

    // RX-160: a chat file that cannot be removed is an error, one that is not there is a delete already done. (A
    // non-empty folder stands where the file would be: no removal of it succeeds on any platform.)
    std::filesystem::create_directories(dir / "stuck.json" / "child");
    bool refused_delete = false;
    try {
        (void)store.remove("stuck");
    } catch (const std::runtime_error&) { refused_delete = true; }
    check(refused_delete, "a chat file that cannot be removed is reported");
    check(!store.remove("never-existed"), "deleting a chat that is not there is not an error");
    std::filesystem::remove_all(dir, ignored);
}

// An unload, or a forced load of another model, while a model loads ends that load at once instead of once it is
// ready (up to the load timeout; audit 2026-11-17 LN-03): the router calls cancel_load and load_cancelled turns
// true for the load in progress. A cancelled load holds nothing: its model loads at its next request.
void test_router_cancel() {
    std::atomic<bool> cancelled{false};
    std::atomic<int> loads{0};
    Router* routed = nullptr;
    Router router(Router::Hooks{
        .load =
            [&](const std::string& key) {
                ++loads;
                Router::Loaded loaded;
                if (key == "slow") { // a long load, until the router cancels it (10 s at most)
                    const auto until = std::chrono::steady_clock::now() + 10s;
                    while (!routed->load_cancelled() && std::chrono::steady_clock::now() < until) {
                        std::this_thread::sleep_for(5ms);
                    }
                    if (routed->load_cancelled()) {
                        loaded.error     = "cancelled";
                        loaded.cancelled = true;
                        return loaded;
                    }
                }
                loaded.instance = static_cast<std::uint32_t>(loads.load());
                loaded.port     = 2000 + loads.load();
                return loaded;
            },
        .cancel_load     = [&] { cancelled = true; },
        .stop            = [] {},
        .changed         = [] {},
        .drain_timeout_s = [] { return 60; },
        .load_timeout_s  = [] { return 30; },
        .idle_unload_min = [](const std::string&) { return 0; },
    });
    routed = &router;
    const auto wait_for = [](const auto& done) {
        const auto until = std::chrono::steady_clock::now() + 5s;
        while (!done() && std::chrono::steady_clock::now() < until) { std::this_thread::sleep_for(5ms); }
        return done();
    };
    router.request_load("slow", false);
    check(wait_for([&] { return router.loading_model() == std::optional<std::string>("slow"); }), "the slow load starts");
    const auto unload_at = std::chrono::steady_clock::now();
    router.request_unload();
    check(wait_for([&] { return !router.loading_model().has_value(); }) && cancelled &&
              std::chrono::steady_clock::now() - unload_at < 2s,
          "an unload ends the load in progress at once");
    Router::Refusal peek;
    check(!router.held("slow", peek), "a cancelled load holds nothing");

    cancelled = false;
    router.request_load("slow", false);
    check(wait_for([&] { return router.loading_model() == std::optional<std::string>("slow"); }),
          "the slow load starts again (no hold)");
    router.request_load("fast", true);
    Router::Refusal refusal;
    auto lease = router.acquire("fast", nullptr, refusal);
    check(cancelled && lease && lease->port() > 2000, "a forced load of another model ends the load in progress");
    lease.reset();
    router.request_load("fast", true); // the model loaded: nothing to cancel
    check(!router.load_cancelled(), "a forced load of the loaded model cancels nothing");
}

// RX-161: a switch only requests asked for must not happen once the last of them has gone; a load the UI asked for
// still does. RX-162: a load refused before the running server was stopped leaves that model the ready one.
void test_router_abandoned_and_refused_switches() {
    std::mutex mutex;
    std::vector<std::string> loads;
    std::atomic<std::uint32_t> instance{0};
    std::atomic<bool> end_running_first{false};
    std::atomic<std::uint32_t> running_instance{0};
    Router* routed = nullptr;
    const auto loaded_keys = [&] {
        std::lock_guard lock(mutex);
        return loads;
    };
    const auto count = [&](const std::string& key) {
        const std::vector<std::string> all = loaded_keys();
        return static_cast<int>(std::count(all.begin(), all.end(), key));
    };
    Router router(Router::Hooks{
        .load =
            [&](const std::string& key) {
                {
                    std::lock_guard lock(mutex);
                    loads.push_back(key);
                }
                Router::Loaded loaded;
                if (key.starts_with("refused")) {
                    // Refused before the running server was touched (an incomplete volume, say).
                    if (end_running_first.exchange(false)) { routed->instance_ended(running_instance.load()); }
                    loaded.error        = "the model has missing or incomplete parts";
                    loaded.kept_running = true;
                    return loaded;
                }
                loaded.instance = ++instance;
                loaded.port     = 4000 + static_cast<int>(loaded.instance);
                return loaded;
            },
        .stop            = [] {},
        .changed         = [] {},
        .drain_timeout_s = [] { return 60; },
        .load_timeout_s  = [] { return 30; },
        .idle_unload_min = [](const std::string&) { return 0; },
    });
    routed = &router;
    const auto settle = [](const auto& done) {
        const auto until = std::chrono::steady_clock::now() + 10s;
        while (!done() && std::chrono::steady_clock::now() < until) { std::this_thread::sleep_for(5ms); }
        return done();
    };
    Router::Refusal refusal;
    auto a = router.acquire("a", nullptr, refusal);
    check(a && a->instance() == 1, "a is loaded");

    // The only request for b disconnects while a's request still runs (b's switch waits for the drain).
    Router::Refusal gone;
    check(router.acquire("b", [] { return true; }, gone) == nullptr && gone.status == 499, "b's client disconnects");
    a.reset(); // a's request ends: the drain is over
    std::this_thread::sleep_for(700ms); // the router looks every 250 ms
    check(count("b") == 0 && !router.pending_model(), "nobody is waiting for b: its switch does not happen");
    auto a_again = router.try_acquire("a");
    check(a_again && a_again->instance() == 1, "a was never stopped and still serves");
    a_again.reset();

    // A Load from the web UI is an explicit switch: it happens without any request waiting.
    router.request_load("c", false);
    check(settle([&] { return count("c") == 1; }), "a load asked for in the UI still switches models");
    // ...and so does a request's epoch once the UI also asked for its model.
    std::shared_ptr<Router::Lease> c;
    check(settle([&] { return (c = router.try_acquire("c")) != nullptr; }), "c is ready");
    Router::Refusal gone_d;
    check(router.acquire("d", [] { return true; }, gone_d) == nullptr, "d's client disconnects");
    router.request_load("d", false); // explicit, whether or not d's request-only epoch was still queued
    c.reset();
    check(settle([&] { return count("d") == 1; }), "a request's epoch the UI asked for too is loaded");

    // RX-162: the load of the next model is refused before stopping d.
    std::shared_ptr<Router::Lease> d;
    check(settle([&] { return (d = router.try_acquire("d")) != nullptr; }), "d is ready");
    if (!d) { return; }
    const std::uint32_t d_instance = d->instance();
    d.reset();
    Router::Refusal refused;
    check(router.acquire("refused-1", nullptr, refused) == nullptr && refused.code == "model_load_failed",
          "the refused load fails its request");
    auto d_still = router.try_acquire("d");
    check(d_still && d_still->instance() == d_instance && count("d") == 1,
          "the model that still runs stays ready: no restart");
    d_still.reset();
    // A running model that ended meanwhile is not handed back.
    running_instance  = d_instance;
    end_running_first = true;
    Router::Refusal refused_2;
    check(router.acquire("refused-2", nullptr, refused_2) == nullptr, "the second refused load fails its request");
    check(router.try_acquire("d") == nullptr, "a model that ended meanwhile is not restored");
    router.shutdown();
}

// RX-156 and the rest of the downloads' contract that needs no network (the listing comes from a hook; files of 0
// bytes complete without a transfer).
HfListing download_listing(const std::string& revision, std::vector<HfFile> files) {
    HfListing listing;
    listing.repo     = "org/model";
    listing.revision = revision;
    listing.files    = std::move(files);
    return listing;
}

HfFile hf_file(const std::string& path, std::uint64_t size, std::optional<std::string> blob = std::nullopt,
               std::optional<std::string> sha = std::nullopt) {
    HfFile file;
    file.path     = path;
    file.size     = size;
    file.git_blob = std::move(blob);
    file.sha256   = std::move(sha);
    return file;
}

std::string slurp(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
}

void test_downloads() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "infernix-launcher-test-downloads";
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
    std::filesystem::create_directories(dir);
    const auto wait_job = [](Downloads& downloads, const std::string& id, const std::string& state) {
        const auto until = std::chrono::steady_clock::now() + 15s;
        std::string seen;
        do {
            for (const Json& job : downloads.list()) {
                if (job.value("id", "") == id) { seen = job.value("state", ""); }
            }
            if (seen != state) { std::this_thread::sleep_for(10ms); }
        } while (seen != state && std::chrono::steady_clock::now() < until);
        return seen == state;
    };
    const std::string empty_blob = "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"; // git's blob id of an empty file

    // RX-156: cancelling a job does not remove the partial data of another unfinished job holding the same path.
    {
        const std::filesystem::path shared = dir / "shared";
        std::filesystem::create_directories(shared);
        { std::ofstream(shared / "w.bin.part", std::ios::binary) << "first job's bytes"; }
        { std::ofstream(shared / "w.bin.part.json") << "{\"done\":[0]}"; }
        Downloads::Hooks hooks;
        hooks.load_state = [&] {
            const auto job = [&](const char* id) {
                return Json{{"id", id}, {"repo", "org/model"}, {"state", "paused"}, {"target_dir", path_utf8(shared)},
                            {"files", Json::array({{{"path", "w.bin"}, {"bytes", 100}, {"state", "paused"}}})}};
            };
            return Json::array({job("job1"), job("job2")});
        };
        Downloads downloads(hooks);
        downloads.cancel("job2");
        check(std::filesystem::exists(shared / "w.bin.part") && std::filesystem::exists(shared / "w.bin.part.json"),
              "cancelling one job leaves another job's partial file and its record");
        downloads.cancel("job1"); // the last holder: its own partial data goes
        check(!std::filesystem::exists(shared / "w.bin.part") && !std::filesystem::exists(shared / "w.bin.part.json"),
              "cancelling the last job holding a path removes its partial data");
        downloads.shutdown();
    }

    // The rest through create(): the listing at the revision asked for, an update's folder and files, and all or none.
    std::mutex mutex;
    std::vector<std::string> revisions;
    Downloads::Hooks hooks;
    HfListing served;
    hooks.list_files = [&](const std::string&, const std::string& revision) {
        std::lock_guard lock(mutex);
        revisions.push_back(revision);
        HfListing listing = served;
        if (revision != "main") { listing.revision = revision; }
        return listing;
    };
    Downloads downloads(hooks);

    // RX-164 and RX-167: an update goes into the folder it updates (not a subfolder of it), from the commit it was
    // previewed at.
    {
        const std::filesystem::path adapter = dir / "Base" / "owner--name";
        std::filesystem::create_directories(adapter);
        { std::ofstream(adapter / "adapter_config.json") << "old config"; }
        served = download_listing("main-sha", {hf_file("adapter_config.json", 0)});
        const Json job = downloads.create({{"repo", "org/model"}, {"dest_dir", path_utf8(adapter)},
                                           {"files", Json::array({"adapter_config.json"})}, {"revision", "abc1234"},
                                           {"subfolder", false}, {"replace", true}});
        check(job.value("target_dir", "") == path_utf8(adapter), "an update downloads into the folder it updates");
        check(job.value("revision", "") == "abc1234" && !revisions.empty() && revisions.back() == "abc1234",
              "...from the commit it was previewed at, not main");
        check(wait_job(downloads, job.value("id", ""), "done") && slurp(adapter / "adapter_config.json").empty() &&
                  !std::filesystem::exists(adapter / "owner--name"),
              "the installed file is replaced and no nested folder appears");
    }
    // RX-168: an update that fails on a later file replaces none of its files.
    std::string failed_job_id;
    const std::filesystem::path model = dir / "model-folder";
    {
        std::filesystem::create_directories(model);
        { std::ofstream(model / "a.json") << "old a"; }
        { std::ofstream(model / "b.json") << "old b"; }
        served = download_listing("rev2", {hf_file("a.json", 0, empty_blob), hf_file("b.json", 0, std::string(40, 'f'))});
        const Json job = downloads.create({{"repo", "org/model"}, {"dest_dir", path_utf8(model)},
                                           {"files", Json::array({"a.json", "b.json"})}, {"subfolder", false}, {"replace", true}});
        failed_job_id = job.value("id", "");
        check(wait_job(downloads, failed_job_id, "failed"), "the update whose second file fails its check fails");
        check(slurp(model / "a.json") == "old a" && slurp(model / "b.json") == "old b",
              "...and no installed file was replaced");
        // RX-156: the failed job still holds its files (it can be resumed): the same files are refused again.
        bool refused = false;
        try {
            (void)downloads.create({{"repo", "org/model"}, {"dest_dir", path_utf8(model)},
                                    {"files", Json::array({"a.json", "b.json"})}, {"subfolder", false}, {"replace", true}});
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "a second job for files an unfinished job holds is refused");
    }
    // An update whose files all pass replaces all of them.
    {
        const std::filesystem::path whole = dir / "whole-folder";
        std::filesystem::create_directories(whole);
        { std::ofstream(whole / "a.json") << "old a"; }
        { std::ofstream(whole / "b.json") << "old b"; }
        served = download_listing("rev2", {hf_file("a.json", 0, empty_blob), hf_file("b.json", 0, empty_blob)});
        const Json job = downloads.create({{"repo", "org/model"}, {"dest_dir", path_utf8(whole)},
                                           {"files", Json::array({"a.json", "b.json"})}, {"subfolder", false}, {"replace", true}});
        check(wait_job(downloads, job.value("id", ""), "done") && slurp(whole / "a.json").empty() &&
                  slurp(whole / "b.json").empty(),
              "an update whose files all pass replaces all of them");
        bool leftovers = false;
        for (const auto& entry : std::filesystem::directory_iterator(whole)) {
            const std::string name = path_utf8(entry.path().filename());
            leftovers = leftovers || name != "a.json" && name != "b.json";
        }
        check(!leftovers, "...and leaves no partial or backup file");
    }
    // RX-474: a staged file of a persisted update that changed while the job was stopped is checked again before it
    // replaces the installed file. The same-size altered part fails its checksum; an intact one is installed.
    {
        const std::string sha_12345678 = "ef797c8118f02dfb649607dd5d3f8c7623048c9c063d532cc95c5ed7a898a64f";
        const std::filesystem::path staged_dir = dir / "staged-resume";
        std::filesystem::create_directories(staged_dir);
        { std::ofstream(staged_dir / "bad.bin") << "old bad!"; }
        { std::ofstream(staged_dir / "bad.bin.part", std::ios::binary) << "1234567X"; } // same size, altered
        { std::ofstream(staged_dir / "good.bin") << "old good"; }
        { std::ofstream(staged_dir / "good.bin.part", std::ios::binary) << "12345678"; }
        const auto staged_file = [&](const char* path) {
            return Json{{"path", path}, {"bytes", 8}, {"done", 8}, {"state", "staged"}, {"sha256", sha_12345678}};
        };
        Downloads::Hooks staged_hooks;
        staged_hooks.load_state = [&] {
            return Json::array({Json{{"id", "bad"}, {"repo", "org/model"}, {"state", "paused"}, {"replace", true},
                                     {"target_dir", path_utf8(staged_dir)}, {"files", Json::array({staged_file("bad.bin")})}},
                                Json{{"id", "good"}, {"repo", "org/other"}, {"state", "paused"}, {"replace", true},
                                     {"target_dir", path_utf8(staged_dir)}, {"files", Json::array({staged_file("good.bin")})}}});
        };
        Downloads staged(staged_hooks);
        staged.resume("good");
        check(wait_job(staged, "good", "done") && slurp(staged_dir / "good.bin") == "12345678",
              "a resumed staged file that still matches its checksum is installed");
        staged.resume("bad");
        check(wait_job(staged, "bad", "failed"), "a resumed staged file that changed while stopped fails its job");
        check(slurp(staged_dir / "bad.bin") == "old bad!", "...and the installed file is left as it was");
        staged.shutdown();
    }
    downloads.shutdown();
    std::filesystem::remove_all(dir, ignored);
}

// RX-165 and RX-166: what the update check compares. The jobs the check reads are those Downloads::list() gives.
void test_model_updates() {
    const auto file_record = [](const char* path, std::uint64_t bytes, const char* sha, const char* blob) {
        return Json{{"path", path},
                    {"bytes", bytes},
                    {"sha256", sha != nullptr ? Json(sha) : Json(nullptr)},
                    {"git_blob", blob != nullptr ? Json(blob) : Json(nullptr)},
                    {"state", "done"}};
    };
    const auto job = [](const char* id, const char* revision, std::int64_t created, Json files) {
        return Json{{"id", id}, {"repo", "org/model"}, {"revision", revision}, {"target_dir", "C:/models/org"},
                    {"state", "done"}, {"created_at", created}, {"files", std::move(files)}};
    };
    const auto check_once = [](const Json& jobs, HfListing listing) {
        ModelUpdates::Hooks hooks;
        hooks.jobs       = [&] { return jobs; };
        hooks.list_files = [&](const std::string&, const std::atomic<bool>*) { return listing; };
        hooks.on_disk    = [](const std::filesystem::path&) { return true; };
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
    };
    // RX-165: a same-length edit of a file kept in git changes its blob id, and is offered; an LFS weight with the
    // same SHA-256 is not.
    {
        const Json jobs = Json::array({job("j1", "r1", 1,
                                           Json::array({file_record("config.json", 3, nullptr, "aaaa"),
                                                        file_record("w.safetensors", 100, "s1", nullptr)}))});
        const Json state = check_once(jobs, download_listing("r2", {hf_file("config.json", 3, std::string("bbbb")),
                                                                    hf_file("w.safetensors", 100, std::nullopt, "s1")}));
        const Json& updates = state["updates"];
        check(updates.size() == 1 && updates[0]["files"].size() == 1 && updates[0]["files"][0]["path"] == "config.json" &&
                  updates[0]["latest_revision"] == "r2",
              "a same-size change to a file kept in git is offered; an unchanged weight is not");
    }
    // RX-166: an update of one file leaves the folder's other files tracked: a later change to one of them is offered.
    {
        const Json jobs = Json::array(
            {job("j1", "r1", 1, Json::array({file_record("a.bin", 10, "a1", nullptr), file_record("b.bin", 20, "b1", nullptr)})),
             job("j2", "r2", 2, Json::array({file_record("a.bin", 10, "a2", nullptr)}))});
        const Json state = check_once(jobs, download_listing("r3", {hf_file("a.bin", 10, std::nullopt, "a2"),
                                                                    hf_file("b.bin", 20, std::nullopt, "b2")}));
        const Json& updates = state["updates"];
        check(updates.size() == 1 && updates[0]["files"].size() == 1 && updates[0]["files"][0]["path"] == "b.bin" &&
                  updates[0]["job_id"] == "j2",
              "after a partial update the files it left alone are still checked");
    }
}

// RX-170 and RX-171 through a real exchange: infernix-serve stand-in -> the launcher's relay -> a client.
void test_proxy_streams() {
    std::atomic<int> upstream_port{0};
    Router router(Router::Hooks{
        .load =
            [&](const std::string&) {
                Router::Loaded loaded;
                loaded.instance = 1;
                loaded.port     = upstream_port.load();
                return loaded;
            },
        .stop            = [] {},
        .changed         = [] {},
        .drain_timeout_s = [] { return 60; },
        .load_timeout_s  = [] { return 30; },
        .idle_unload_min = [](const std::string&) { return 0; },
    });
    std::atomic<bool> endless{false};
    httplib::Server upstream;
    upstream.Post("/v1/responses", [](const httplib::Request&, httplib::Response& response) {
        response.set_chunked_content_provider("text/event-stream", [](size_t offset, httplib::DataSink& sink) {
            const std::string first = "event: response.created\ndata: {\"sequence_number\":5,\"response\":{\"id\":\"resp_1\"}}\n\ndata: {";
            return offset == 0 && sink.write(first.data(), first.size());
        });
    });
    upstream.Post("/v1/chat/completions", [&](const httplib::Request&, httplib::Response& response) {
        if (endless) {
            auto sent = std::make_shared<int>(0);
            response.set_chunked_content_provider("text/event-stream", [sent](size_t, httplib::DataSink& sink) {
                std::this_thread::sleep_for(20ms);
                const std::string event = "data: {\"i\":" + std::to_string((*sent)++) + "}\n\n";
                return *sent < 1000 && sink.write(event.data(), event.size());
            });
            return;
        }
        // One whole event, then the start of a second, and the connection ends there.
        auto step = std::make_shared<int>(0);
        response.set_chunked_content_provider("text/event-stream", [step](size_t, httplib::DataSink& sink) {
            static const std::string parts[] = {"data: {\"a\":1}\n\n", "data: {\"b\":"};
            if (*step < 2) {
                const std::string& part = parts[(*step)++];
                std::this_thread::sleep_for(50ms);
                return sink.write(part.data(), part.size());
            }
            return false; // the chunked stream ends without its terminator: a transport error for the relay
        });
    });
    upstream_port = upstream.bind_to_any_port("127.0.0.1");
    std::thread upstream_thread([&] { upstream.listen_after_bind(); });

    std::promise<ProxyOutcome> finished;
    auto finished_future = finished.get_future();
    std::atomic<bool> finished_set{false};
    httplib::Server front;
    front.Post("/v1/(chat/completions|responses)", [&](const httplib::Request& request, httplib::Response& response) {
        Router::Refusal refusal;
        std::shared_ptr<Router::Lease> lease = router.acquire("m", nullptr, refusal);
        if (!lease) {
            response.status = 503;
            return;
        }
        const int port = lease->port();
        forward_request(request, response, port, std::move(lease),
                        [&](const ProxyOutcome& outcome) {
                            if (!finished_set.exchange(true)) { finished.set_value(outcome); }
                        },
                        std::chrono::steady_clock::now(), 0, "");
    });
    const int front_bound = front.bind_to_any_port("127.0.0.1");
    std::thread front_thread([&] { front.listen_after_bind(); });

    // RX-170: the upstream's connection ends inside a data line: the client sees the first event whole, one error
    // event of its own, and nothing of the cut record.
    {
        httplib::Client client("127.0.0.1", front_bound);
        client.set_read_timeout(10, 0);
        const auto answer = client.Post("/v1/chat/completions", "{}", "application/json");
        check(static_cast<bool>(answer) && answer->status == 200, "the relayed stream answers");
        const std::string body = answer ? answer->body : std::string();
        std::vector<std::string> records;
        for (std::size_t at = 0; at < body.size();) {
            const std::size_t end = body.find("\n\n", at);
            if (end == std::string::npos) {
                records.push_back(body.substr(at));
                break;
            }
            records.push_back(body.substr(at, end - at));
            at = end + 2;
        }
        check(records.size() == 2 && records[0] == "data: {\"a\":1}" && records[1].starts_with("data: {\"error\":") &&
                  records[1].find("upstream_unavailable") != std::string::npos && body.find("{\"b\":") == std::string::npos,
              ("a stream cut inside a record ends with a separate error event; got: " + body).c_str());
        const ProxyOutcome outcome = finished_future.wait_for(10s) == std::future_status::ready ? finished_future.get() : ProxyOutcome{};
        check(outcome.status == 502 && outcome.error.find("ended the stream early") != std::string::npos,
              "...recorded as an upstream failure");
    }

    {
        httplib::Client client("127.0.0.1", front_bound);
        client.set_read_timeout(10, 0);
        const auto answer = client.Post("/v1/responses", "{}", "application/json");
        check(answer && answer->body.find("event: response.failed\n") != std::string::npos &&
                  answer->body.find("\"sequence_number\":6") != std::string::npos &&
                  answer->body.find("\"status\":\"failed\"") != std::string::npos,
              "Responses relay failures continue the ordered event stream");
    }

    // RX-171: a client that leaves a running stream is recorded as having closed it, not as a success.
    {
        endless = true;
        finished = std::promise<ProxyOutcome>();
        finished_future = finished.get_future();
        finished_set    = false;
        httplib::Client client("127.0.0.1", front_bound);
        client.set_read_timeout(10, 0);
        int received = 0;
        (void)client.Post(
            "/v1/chat/completions", httplib::Headers{}, std::string("{}"), "application/json",
            [&](const char*, size_t length) {
                received += static_cast<int>(length);
                return false; // hang up after the first bytes
            });
        check(received > 0, "the client received the start of the stream");
        const ProxyOutcome outcome = finished_future.wait_for(15s) == std::future_status::ready ? finished_future.get() : ProxyOutcome{};
        check(outcome.status == 499 && outcome.error.find("disconnected") != std::string::npos,
              ("a stream the client abandoned is recorded as closed by it, got status " + std::to_string(outcome.status) +
               " error '" + outcome.error + "'")
                  .c_str());
    }
    front.stop();
    upstream.stop();
    front_thread.join();
    upstream_thread.join();
    router.shutdown();
}

// A cancel that races a failure (audit 2026-11-18 F-7): the job the user cancelled stays cancelled (and is not
// reported failed), whatever failure the worker meets after the cancel. Here the job's folder cannot be created (it
// lies under a file) and the cancel lands as the job starts, before run_job fails it.
void test_download_cancel_race() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "infernix-launcher-test-cancel";
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
    std::filesystem::create_directories(dir);
    { std::ofstream(dir / "blocker") << "a file, so no folder under it"; }
    std::atomic<Downloads*> self{nullptr};
    std::atomic<bool> cancelled{false};
    std::atomic<int> failures_reported{0};
    Downloads::Hooks hooks;
    hooks.load_state = [&] {
        return Json::array({{{"id", "job"}, {"repo", "org/model"}, {"state", "queued"},
                             {"target_dir", path_utf8(dir / "blocker" / "model")},
                             {"files", Json::array({{{"path", "weights.bin"}, {"bytes", 1}}})}}});
    };
    hooks.failed  = [&](const std::string&, const std::string&) { ++failures_reported; };
    hooks.changed = [&](const Json& jobs) {
        for (const Json& job : jobs) {
            if (job.value("id", "") != "job" || job.value("state", "") != "running" || cancelled.exchange(true)) {
                continue;
            }
            const auto limit = std::chrono::steady_clock::now() + 60s;
            while (self.load() == nullptr && std::chrono::steady_clock::now() < limit) { std::this_thread::yield(); }
            if (Downloads* downloads = self.load()) { downloads->cancel("job"); }
        }
    };
    std::string state;
    {
        Downloads downloads(hooks);
        self.store(&downloads);
        const auto limit = std::chrono::steady_clock::now() + 60s;
        do {
            std::this_thread::sleep_for(20ms);
            const Json jobs = downloads.list();
            state           = jobs.empty() ? std::string() : jobs[0].value("state", "");
        } while ((state == "queued" || state == "running" || !cancelled.load()) && std::chrono::steady_clock::now() < limit);
        downloads.shutdown();
    }
    check(cancelled.load() && state == "cancelled" && failures_reported.load() == 0,
          ("a cancel racing a failure left the job " + state).c_str());
    std::filesystem::remove_all(dir, ignored);
}

// A download error in the system's code page (audit 2026-11-18 F-6: std::error_code::message() on a non-English
// Windows) is not valid UTF-8; the job holding it must not stop every later save of the memory file.
void test_store_invalid_utf8() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "infernix-launcher-test-utf8";
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
    {
        Store store(dir);
        store.set_downloads(Json::array({{{"id", "job"}, {"state", "failed"},
                                          {"error", std::string("cannot rename x: Zugriff verweigert \xE4")}}}));
        store.set_last_model(std::string("after"));
        check(!store.take_save_failure().has_value(), "a download error that is not UTF-8 failed the save");
    }
    Store store(dir);
    check(store.last_model() == std::optional<std::string>("after"),
          "a change saved after a download error that is not UTF-8 was lost");
    std::filesystem::remove_all(dir, ignored);
}

// The memory file survives a torn write (audit 2026-11-17 LN-01): each save keeps the previous file as its backup,
// and a memory file that is not valid JSON (a power loss after the rename, before the data reached the disk) or is
// missing (a crash between the backup's rename and the new file's) loads the backup instead of defaults. The
// temporary files of the atomic write leave nothing behind.
// IC-D296: a save that fails says so without writing to the console while it holds the lock requests need: an old console
// with text selected holds a write until a click, here a pipe that nobody reads.
void test_failed_saves_hold_no_lock() {
#ifdef _WIN32
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("infernix-d296-" + std::to_string(GetCurrentProcessId()));
    fs::remove_all(dir);
    fs::create_directories(dir);
    Store store(dir);
    UsageBook book(dir);
    // Both files are held open without sharing their deletion: no write can replace them.
    store.update_settings([](Settings& settings) { settings.idle_unload_min = 1; });
    std::ofstream(dir / UsageBook::kFile, std::ios::binary | std::ios::app) << "";
    std::vector<HANDLE> held;
    for (const fs::path& file : {store.memory_file(), dir / UsageBook::kFile}) {
        held.push_back(CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                                   nullptr));
        check(held.back() != INVALID_HANDLE_VALUE, "IC-D296: the test could not hold a file");
    }
    int ends[2] = {};
    check(_pipe(ends, 16, _O_BINARY) == 0, "IC-D296: no pipe");
    const int console = _dup(2);
    std::fflush(stderr);
    (void)_dup2(ends[1], 2);
    UsageSample sample;
    sample.t         = now_ms();
    sample.config_id = "c";
    std::thread saver([&] { (void)store.patch_settings(Json{{"idle_unload_min", 5}}); });
    std::thread counter([&] { book.add(sample); });
    std::this_thread::sleep_for(500ms);
    auto settings = std::async(std::launch::async, [&] { return store.settings().idle_unload_min; });
    auto rows     = std::async(std::launch::async, [&] { return book.rows("0000-01-01", "9999-12-31").size(); });
    const bool settings_answered = settings.wait_for(3s) == std::future_status::ready;
    const bool rows_answered     = rows.wait_for(3s) == std::future_status::ready;
    // The console reads again, so that a writer that was held can end.
    std::thread reader([end = ends[0]] {
        char buffer[256];
        while (_read(end, buffer, sizeof(buffer)) > 0) {}
    });
    saver.join();
    counter.join();
    std::fflush(stderr);
    (void)_dup2(console, 2);
    _close(console);
    _close(ends[1]);
    reader.join();
    _close(ends[0]);
    for (const HANDLE handle : held) { CloseHandle(handle); }
    check(settings_answered, "IC-D296: the settings wait for the console while a save fails");
    check(rows_answered, "IC-D296: the usage rows wait for the console while a save fails");
    check(store.take_save_failure().has_value(), "IC-D296: the failed settings save is still reported");
    check(book.take_save_failure().has_value(), "IC-D296: the failed usage save is reported");
    std::error_code ignored;
    fs::remove_all(dir, ignored);
#endif
}

// IC-D206: what moves to a new id, and what does not.
void test_store_follows_artifacts() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "infernix-launcher-test-follow";
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
    const std::string old_key(32, 'a'), new_key(32, 'b'), other(32, 'c');
    StoredModelConfig config;
    config.args = Args{"--max-context", "4096"};
    {
        Store store(dir);
        store.put_model_config(old_key, config);
        store.set_last_model(old_key);
        check(store.follow_artifacts({{old_key, {"m/a.infernix"}, "qwen3.8-27b"}}).empty(), "IC-D206: the first scan moves nothing");
    }
    Store store(dir);
    check(store.follow_artifacts({}).empty() && store.follow_artifacts({{other, {"m/b.infernix"}, "qwen3.8-27b"}}).empty(),
          "IC-D206: a missing model, a drive not there yet, moves nothing");
    check(store.follow_artifacts({{new_key, {"m/a.infernix"}, "muse-glimmer"}}).empty(),
          "IC-D206: another family's model at the path takes nothing");
    check(store.follow_artifacts({{new_key, {"m/a.infernix"}, "qwen3.8-27b"}, {old_key, {"n/a.infernix"}, "qwen3.8-27b"}}).empty(),
          "IC-D206: a model that moved elsewhere keeps its settings");
    (void)store.follow_artifacts({{old_key, {"m/a.infernix"}, "qwen3.8-27b"}});
    using Moves      = std::vector<Store::ArtifactMove>;
    const auto moved = store.follow_artifacts({{new_key, {"m/a.infernix"}, "qwen3.8-27b"}});
    check(moved == Moves{{old_key, new_key, true}} && store.model_config(new_key) &&
              store.model_config(new_key)->args == config.args && !store.model_config(old_key) && store.last_model() == new_key,
          "IC-D206: the settings move to the new id at their path");
    // IC-D376: a model that no setting names is reported too, so that its saved prefix cache goes. IC-D375: what still names
    // an old id, over any number of updates, finds the present one; an id that comes back is none of the old ones.
    const std::string third(32, 'd'), fourth(32, 'e');
    (void)store.follow_artifacts({{new_key, {"m/a.infernix"}, "qwen3.8-27b"}, {other, {"m/b.infernix"}, "qwen3.8-27b"}});
    check(store.follow_artifacts({{third, {"m/a.infernix"}, "qwen3.8-27b"}, {fourth, {"m/b.infernix"}, "qwen3.8-27b"}}) ==
              Moves{{new_key, third, true}, {other, fourth, false}},
          "IC-D376: the new id of a model without settings is not reported");
    check(store.current_id(old_key + "@12345678") == third + "@12345678" && store.current_id(new_key) == third &&
              store.current_id(other) == fourth && !store.current_id(third),
          "IC-D375: a former id does not lead to the present one");
    {
        const Store again(dir);
        check(again.former_ids() == store.former_ids() && again.former_ids().size() == 3, "IC-D375: the former ids are not kept");
    }
    (void)store.follow_artifacts({{third, {"m/a.infernix"}, "qwen3.8-27b"}, {other, {"m/b.infernix"}, "qwen3.8-27b"}});
    check(!store.current_id(other) && store.current_id(fourth) == other, "IC-D375: an id that is back is called a former one");
    // IC-D372: the files of the last model are deleted.
    check(store.artifact_path(third) == "m/a.infernix" && !store.artifact_path(old_key), "where a model was last seen");
    check(!store.forget_model(other) && store.last_model() == third && store.forget_model(third) && !store.last_model(),
          "IC-D372: a deleted model stays the last one");
    std::filesystem::remove_all(dir, ignored);
}

// IC-D410: two configured models replaced by one file in both places keep their settings, whichever key sorts first,
// also across a restart; with one of the files gone, the other's settings move.
void test_store_ambiguous_follow() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "infernix-launcher-test-follow-two";
    std::error_code ignored;
    const std::string a(32, 'a'), b(32, 'b'), to(32, 'c'), family = "qwen3.8-27b";
    const ArtifactSeen both{to, {"m/p.infernix", "m/q.infernix"}, family};
    for (const bool swapped : {false, true}) {
        std::filesystem::remove_all(dir, ignored);
        const std::string at_p = swapped ? b : a, at_q = swapped ? a : b;
        {
            Store store(dir);
            StoredModelConfig red, blue;
            red.alias  = "red";
            blue.alias = "blue";
            store.put_model_config(at_p, red);
            store.put_model_config(at_q, blue);
            (void)store.follow_artifacts({{at_p, {"m/p.infernix"}, family}, {at_q, {"m/q.infernix"}, family}});
        }
        const auto kept = [&](const Store& store) {
            const auto red = store.model_config(at_p), blue = store.model_config(at_q);
            return red && red->alias == "red" && blue && blue->alias == "blue" && !store.model_config(to) && store.former_ids().empty();
        };
        {
            Store store(dir);
            const auto found = store.follow_artifacts({both});
            check(found.size() == 2 && found[0].ambiguous && found[1].ambiguous && kept(store),
                  "IC-D410: two configured models were merged into one");
            check(store.follow_artifacts({both}).empty() && kept(store), "IC-D410: the conflict is returned at every scan");
        }
        Store store(dir);
        check(store.follow_artifacts({both}).size() == 2 && kept(store), "IC-D410: a restart moved the settings");
        const auto moved = store.follow_artifacts({{to, {"m/p.infernix"}, family}});
        check(moved == std::vector<Store::ArtifactMove>{{at_p, to, true}} && store.model_config(to) &&
                  store.model_config(to)->alias == "red" && store.model_config(at_q)->alias == "blue",
              "IC-D410: with one file left, its settings did not move");
    }
    // The default and a route that name different originals stay apart too.
    std::filesystem::remove_all(dir, ignored);
    Store store(dir);
    store.update_settings([&](Settings& settings) {
        settings.default_model = a;
        settings.model_routes  = {ModelRoute{"x*", b}};
    });
    (void)store.follow_artifacts({{a, {"m/p.infernix"}, family}, {b, {"m/q.infernix"}, family}});
    (void)store.follow_artifacts({both});
    check(store.settings().default_model == a && store.settings().model_routes.at(0).target == b,
          "IC-D410: the default and a route were pointed at one model");
    std::filesystem::remove_all(dir, ignored);
}

// IC-D415: a model that only a saved chat names is still followed after scans that did not find it; not one that was
// deleted, nor one whose place another family's model has taken.
void test_store_follows_after_absence() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "infernix-launcher-test-follow-absent";
    std::error_code ignored;
    const std::string old_key(32, 'a'), new_key(32, 'b'), other(32, 'c'), family = "qwen3.8-27b";
    const ArtifactSeen before{old_key, {"m/a.infernix"}, family}, after{new_key, {"m/a.infernix"}, family};
    std::filesystem::remove_all(dir, ignored);
    {
        Store store(dir);
        (void)store.follow_artifacts({before});
        (void)store.follow_artifacts({});
    }
    {
        Store store(dir);
        (void)store.follow_artifacts({});
        (void)store.follow_artifacts({after});
        check(store.current_id(old_key) == new_key, "IC-D415: an empty scan broke the link to the updated model");
    }
    std::filesystem::remove_all(dir, ignored);
    {
        Store store(dir);
        (void)store.follow_artifacts({before});
        (void)store.follow_artifacts({{other, {"m/a.infernix"}, "muse-glimmer"}});
        (void)store.follow_artifacts({after});
        check(!store.current_id(old_key), "IC-D415: a model followed past another family's model at its path");
    }
    std::filesystem::remove_all(dir, ignored);
    Store store(dir);
    (void)store.follow_artifacts({before});
    (void)store.forget_model(old_key);
    (void)store.follow_artifacts({});
    (void)store.follow_artifacts({after});
    check(!store.current_id(old_key), "IC-D415: a deleted model was followed");
    std::filesystem::remove_all(dir, ignored);
}

void test_store_durability() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "infernix-launcher-test-store";
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
    const std::filesystem::path memory = dir / Store::kMemoryFile;
    {
        Store store(dir);
        store.set_last_model(std::string("first"));
        store.set_last_model(std::string("second"));
    }
    check(std::filesystem::exists(backup_path(memory)), "a save keeps the previous memory file as its backup");
    bool temporary_left = false;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        temporary_left = temporary_left || entry.path().filename().string().find(".tmp") != std::string::npos;
    }
    check(!temporary_left, "the atomic write leaves no temporary file");
    {
        std::ofstream torn(memory, std::ios::binary | std::ios::trunc);
        torn << "{\"schema\": 1, \"last_mo";
    }
    {
        Store store(dir);
        check(store.last_model() == std::optional<std::string>("first"),
              "a torn memory file loads the backup (the save before the last)");
    }
    std::filesystem::remove(memory, ignored);
    {
        Store store(dir);
        check(store.last_model().has_value(), "a missing memory file loads the backup");
    }
    // A file read while it is replaced (audit 2026-11-17 LN-09: a chat the UI reads while the next message's save
    // renames over it): the read shares delete, so the replace is never refused, and the read gets one whole version.
    const std::filesystem::path chat = dir / "chat.json";
    write_file_atomic(chat, std::string(1 << 18, 'a'));
    std::atomic<bool> writing{true};
    std::atomic<int> torn_reads{0};
    std::thread reader([&] {
        while (writing) {
            if (const std::optional<std::string> text = read_file(chat);
                text && (text->size() != (1U << 18) || text->find_first_not_of(text->front()) != std::string::npos)) {
                ++torn_reads;
            }
        }
    });
    int refused = 0;
    for (int i = 0; i < 100; ++i) {
        try {
            write_file_atomic(chat, std::string(1 << 18, static_cast<char>('a' + i % 26)));
        } catch (const std::exception&) { ++refused; }
    }
    writing = false;
    reader.join();
    if (refused != 0) { std::cerr << refused << " of 100 replaces refused\n"; }
    check(refused == 0, "an atomic replace is not refused while the file is read");
    check(torn_reads == 0, "a read during replaces gets one whole version");
    std::filesystem::remove_all(dir, ignored);
}

// With a second NVIDIA card the inference GPU is the one with the most VRAM, listed first (the
// dashboard shows the first, default launch parameters and load advice size from it); the others
// keep NVML's order, and equals keep it too.
// DR-632: a leftover engine is ended by its id only while the process still started when the marker said; this very
// process stands in for "another program that got the id": with a stamp of 0 or any other value it must be left alone
// (ending it would end this test).
void test_leftover_engine_stamp() {
#ifdef _WIN32
    const std::uint32_t self = GetCurrentProcessId();
#else
    const std::uint32_t self = static_cast<std::uint32_t>(getpid());
#endif
    const std::string program = path_utf8(g_self.filename());
    check(end_leftover_process(self, program, 0, 1s), "a marker without a creation stamp leaves the process alone");
    check(end_leftover_process(self, program, 1, 1s), "a different creation stamp means the id was reused");
}

void test_gpu_order() {
    const auto gpu = [](std::uint32_t index, const char* name, std::uint64_t gib) {
        GpuReading reading;
        reading.index      = index;
        reading.name       = name;
        reading.vram_total = gib << 30U;
        return reading;
    };
    check(gpu_listing_order({gpu(0, "NVIDIA GeForce RTX 3060", 12), gpu(1, "NVIDIA GeForce RTX 5090", 32)}) ==
              std::vector<std::size_t>{1, 0},
          "a larger second NVML device is listed first as the inference GPU");
    check(gpu_listing_order({gpu(0, "NVIDIA GeForce RTX 5090", 32), gpu(1, "NVIDIA GeForce RTX 3060", 12)}) ==
              std::vector<std::size_t>{0, 1},
          "the inference GPU as NVML device 0 keeps the order");
    check(gpu_listing_order({gpu(0, "NVIDIA T400", 2), gpu(1, "NVIDIA GeForce RTX 3060", 12),
                             gpu(2, "NVIDIA GeForce RTX 5090", 32)}) == std::vector<std::size_t>{2, 0, 1},
          "the other GPUs keep NVML's order behind the inference GPU");
    check(gpu_listing_order({gpu(0, "NVIDIA GeForce RTX 5090", 32), gpu(1, "NVIDIA GeForce RTX 5090", 32)}) ==
              std::vector<std::size_t>{0, 1},
          "equal GPUs keep NVML's order");
    // IC-D240: an older card with more memory is not the one infernix-serve can compute on.
    const auto capable = [&](std::uint32_t index, const char* name, std::uint64_t gib, int capability) {
        GpuReading reading         = gpu(index, name, gib);
        reading.compute_capability = capability;
        return reading;
    };
    check(gpu_listing_order({capable(0, "NVIDIA GeForce RTX 3090", 24, 86), capable(1, "NVIDIA GeForce RTX 5080", 16, 120)}) ==
              std::vector<std::size_t>{1, 0},
          "IC-D240: the card of compute capability 12.0 is the inference GPU");
    check(gpu_listing_order({capable(0, "NVIDIA GeForce RTX 5070 Ti", 16, 120), capable(1, "NVIDIA GeForce RTX 5090", 32, 120),
                             capable(2, "NVIDIA RTX A6000", 48, 86)}) == std::vector<std::size_t>{1, 0, 2},
          "IC-D240: ...of those, the one with the most memory");
    check(gpu_listing_order({}).empty() && gpu_listing_order({gpu(0, "NVIDIA GeForce RTX 5090", 32)}) ==
                                               std::vector<std::size_t>{0},
          "no GPU or one GPU");

    // RX-778: the GPU a configuration computes on is its --device under its CUDA_VISIBLE_DEVICES, not always the
    // inference GPU the figures were once taken from. A listing is in gpu_listing_order: the 5090 (NVML 1) first.
    const std::vector<GpuReading> two{gpu(1, "NVIDIA GeForce RTX 5090", 32), gpu(0, "NVIDIA GeForce RTX 3060", 12)};
    const auto where = [&](const std::vector<GpuReading>& listing, const Args& args, const EnvVars& env) {
        return effective_gpu_position(listing, device_selection(args, env));
    };
    const auto original = device_selection({}, {{"CUDA_VISIBLE_DEVICES", "0"}});
    const auto edited   = device_selection({}, {{"CUDA_VISIBLE_DEVICES", "1"}});
    check(!same_inference_gpu(two, edited, original) && same_inference_gpu(two, original, original) &&
              same_inference_gpu(two, edited, edited),
          "a saved device change only moves the VRAM credit after restart");
    check(!same_inference_gpu(two, edited, std::nullopt) && !same_inference_gpu({}, edited, original) &&
              !same_inference_gpu({}, original, std::nullopt) && same_inference_gpu({}, original, original),
          "an unknown device or missing telemetry must not transfer VRAM between configurations");
    check(where(two, {}, {}) == std::optional<std::size_t>(0), "no --device and no environment: the inference GPU");
    check(where(two, {"--device", "0"}, {}) == std::optional<std::size_t>(0), "--device 0 is the inference GPU");
    check(where(two, {"--device=1"}, {}) == std::optional<std::size_t>(1), "--device 1 of two GPUs is the other one");
    check(where(two, {"--device", "2"}, {}) == std::nullopt, "--device past the devices is unknown");
    check(where(two, {}, {{"CUDA_VISIBLE_DEVICES", "1"}}) == std::optional<std::size_t>(1),
          "CUDA_VISIBLE_DEVICES=1 puts the other GPU first: the figures are its, not the inference GPU's");
    check(where(two, {}, {{"CUDA_VISIBLE_DEVICES", "0"}, {"CUDA_VISIBLE_DEVICES", "1"}}) == std::optional<std::size_t>(1),
          "the final overlay entry wins");
#ifdef _WIN32
    check(where(two, {}, {{"cuda_visible_devices", "1,0"}}) == std::optional<std::size_t>(1),
          "the environment name compares case-insensitively and reorders the ordinals");
#else
    check(where(two, {}, {{"CUDA_VISIBLE_DEVICES", "0"}, {"cuda_visible_devices", "1,0"}}) == std::optional<std::size_t>(0),
          "POSIX environment names are case sensitive");
#endif
    check(where(two, {"--device", "1"}, {{"CUDA_VISIBLE_DEVICES", "1,0"}}) == std::optional<std::size_t>(0),
          "--device 1 of the visible list 1,0 is ordinal 0");
    check(where(two, {"--device", "1"}, {{"CUDA_VISIBLE_DEVICES", "1"}}) == std::nullopt,
          "--device past the visible devices is unknown");
    check(where(two, {}, {{"CUDA_VISIBLE_DEVICES", "GPU-0123"}}) == std::nullopt, "a UUID is unknown");
    check(where(two, {}, {{"CUDA_VISIBLE_DEVICES", ""}}) == std::nullopt, "no visible device is unknown");
    check(where(two, {}, {{"CUDA_VISIBLE_DEVICES", "1"}, {"CUDA_DEVICE_ORDER", "PCI_BUS_ID"}}) ==
              std::optional<std::size_t>(0),
          "PCI_BUS_ID numbers by NVML index: ordinal 1 is NVML device 1, the 5090 listed first");
    const std::vector<GpuReading> three{gpu(2, "NVIDIA GeForce RTX 5090", 32), gpu(0, "NVIDIA T400", 2),
                                        gpu(1, "NVIDIA GeForce RTX 3060", 12)};
    check(where(three, {}, {}) == std::optional<std::size_t>(0), "three GPUs: the default is the inference GPU");
    check(where(three, {"--device", "1"}, {}) == std::nullopt,
          "three GPUs: a non-default CUDA ordinal cannot be placed (CUDA orders the others by speed)");
    check(where({}, {}, {}) == std::nullopt, "no GPU is unknown");
}

// /v1/models carries its page under data and again as a top-level models (Codex CLI's catalog).
#ifdef __linux__
// Whether `pid` is a running process (a zombie, killed and not yet reaped, is not).
bool running(pid_t pid) {
    std::ifstream stat("/proc/" + std::to_string(pid) + "/stat");
    std::string line;
    if (!std::getline(stat, line)) { return false; }
    const std::size_t close = line.rfind(')');
    return close != std::string::npos && close + 2 < line.size() && line[close + 2] != 'Z' && line[close + 2] != 'X';
}

// --hold-child FD: the stand-in launcher of test_child_ends_with_launcher. Starts `sleep 300` from a thread that
// then ends, writes the child's pid to FD and waits to be killed.
int hold_child(int fd) {
    std::unique_ptr<ChildProcess> child;
    std::thread([&] { child = ChildProcess::start("/bin/sleep", {"300"}, {}, {}); }).join();
    const pid_t pid = static_cast<pid_t>(child->pid());
    if (write(fd, &pid, sizeof(pid)) != static_cast<ssize_t>(sizeof(pid))) { return 1; }
    for (;;) { pause(); }
}

// A server ends with the launcher, even one killed by SIGKILL (Windows: the job object), and not with the
// thread that started it (PR_SET_PDEATHSIG follows the forking thread: ChildProcess forks from one that lives as
// long as the launcher).
void test_child_ends_with_launcher() {
    {
        std::unique_ptr<ChildProcess> child;
        std::thread([&] { child = ChildProcess::start("/bin/sleep", {"30"}, {}, {}); }).join();
        std::this_thread::sleep_for(300ms);
        check(!child->exit_code() && running(static_cast<pid_t>(child->pid())),
              "a child outlives the thread that started it");
        child->kill();
        check(child->wait_for(5s), "a killed child ends");
    }
    int fds[2];
    if (pipe(fds) != 0) {
        check(false, "a pipe to the stand-in launcher");
        return;
    }
    const pid_t launcher = fork();
    if (launcher == 0) {
        close(fds[0]);
        const std::string fd = std::to_string(fds[1]);
        execl("/proc/self/exe", "test_launcher", "--hold-child", fd.c_str(), static_cast<char*>(nullptr));
        _exit(127);
    }
    close(fds[1]);
    pid_t held = -1;
    const bool started = read(fds[0], &held, sizeof(held)) == static_cast<ssize_t>(sizeof(held)) && held > 0;
    close(fds[0]);
    check(started && running(held), "the stand-in launcher's child runs");
    ::kill(launcher, SIGKILL);
    int raw = 0;
    waitpid(launcher, &raw, 0);
    bool ended = !started;
    for (int poll = 0; poll < 100 && !ended; ++poll) {
        ended = !running(held);
        if (!ended) { std::this_thread::sleep_for(50ms); }
    }
    check(started && ended, "a child ends with a launcher killed by SIGKILL");
}
#endif

// A client body nested past kMaxJsonNesting is refused before the launcher builds a DOM it would
// serialize or copy recursively; brackets inside strings do not count.
void test_json_nesting() {
    const auto nested = [](std::size_t depth) { return std::string(depth, '[') + std::string(depth, ']'); };
    check(json_text_nesting(R"({"a":[1,{"b":"[[[{{{"}],"c":"\"]"})") == 3, "nesting counts arrays and objects, not string text");
    check(json_text_nesting("") == 0 && json_text_nesting("\"[\"") == 0, "a scalar has no nesting");
    const Json deepest = parse_client_json(nested(kMaxJsonNesting));
    check(deepest.dump() == nested(kMaxJsonNesting), "a body at the bound parses and serializes");
    bool refused = false;
    try {
        (void)parse_client_json(nested(kMaxJsonNesting + 1));
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "a body past the bound is refused");
    refused = false;
    try {
        (void)parse_client_json(R"({"a": )");
    } catch (const Json::exception&) { refused = true; }
    check(refused, "malformed JSON still fails as a parse error");
}

// The event line of a model switch names its parts, so the log says where a switch's time went (candidates HB-04).
void test_switch_summary() {
    Router::Switch timing{.key           = "q27",
                          .alias         = "qwen-27b",
                          .replaced      = "inkling",
                          .total_seconds = 24.06,
                          .wait_seconds  = 2.31,
                          .drain_seconds = 2.1,
                          .stop_seconds  = 1.4,
                          .start_seconds = 20.36};
    check(switch_summary(timing) == "switched from inkling to qwen-27b in 24.1 s (waited 2.3 s, 2.1 s of it draining; "
                                    "stopping inkling 1.4 s; starting qwen-27b until ready 20.4 s)",
          "a switch names the model it replaced, the drain, the stop and the start");
    timing.replaced      = "";
    timing.drain_seconds = 0.0;
    timing.wait_seconds  = 0.004;
    timing.forced        = true;
    check(switch_summary(timing) == "loaded qwen-27b in 24.1 s (waited 4 ms, forced; starting qwen-27b until ready "
                                    "20.4 s)",
          "a load with nothing to replace names no stop");
}

void test_models_list_body() {
    const Json page = Json::array({Json{{"id", "a"}, {"object", "model"}}, Json{{"id", "b"}, {"object", "model"}}});
    const Json body = models_list_body(page, true);
    check(body["object"] == "list" && body["data"] == page && body["models"] == page,
          "the models list carries the same entries under data and models");
    check(body["has_more"] == true && body["first_id"] == "a" && body["last_id"] == "b",
          "the models list keeps Anthropic's paging fields");
    const Json empty = models_list_body(Json::array(), false);
    check(empty["data"].empty() && empty["models"].is_array() && empty["models"].empty() &&
              empty["first_id"].is_null() && empty["has_more"] == false,
          "an empty models list");
}

// The stand-in infernix-serve of a controlled restart: /health, /metrics and a model card with its own context.
int serve_card(int port) {
    httplib::Server server;
    server.Get("/health", [](const httplib::Request&, httplib::Response& r) { r.set_content("{}", "application/json"); });
    server.Get("/metrics", [](const httplib::Request&, httplib::Response& r) {
        r.set_content(R"({"live":{"requests":[]}})", "application/json");
    });
    server.Get("/v1/models", [](const httplib::Request&, httplib::Response& r) {
        r.set_content(R"({"data":[{"id":"taken","object":"model","n_ctx":4096}]})", "application/json");
    });
    return server.listen("127.0.0.1", port) ? 0 : 1;
}

// IC-D208: a restarted server the launcher controls may run with another context than the one it was taken over with,
// so its card is read again when it is ready.
void test_controlled_restart_reads_the_card() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "infernix-launcher-test-card";
    std::filesystem::create_directories(dir);
    int port = 0;
    {
        httplib::Server probe;
        port = probe.bind_to_any_port("127.0.0.1");
        probe.stop();
    }
    LogBuffer logs(dir);
    std::mutex mutex;
    Json seen = nullptr;
    Supervisor::Callbacks callbacks;
    callbacks.attached_card = [&](std::uint32_t, const Json& card) {
        std::lock_guard lock(mutex);
        seen = card;
    };
    Supervisor supervisor(logs, std::move(callbacks));
    LaunchSpec spec;
    spec.model_key   = "controlled:" + std::to_string(port);
    spec.alias       = "taken";
    spec.executable  = g_self;
    spec.args        = {"--stand-in-card", std::to_string(port), "--log-level", "warn"};
    spec.working_dir = dir;
    spec.port        = port;
    spec.controlled  = true;
    spec.env = {{"CUDA_VISIBLE_DEVICES", "0"}};
    supervisor.start(spec);
    spec.env = {{"CUDA_VISIBLE_DEVICES", "1"}};
    const auto launched = supervisor.snapshot().launch_device;
    check(launched && launched->visible_devices == "0", "editing a configuration changed the running GPU selection");
    check(supervisor.wait_ready(infernix::AwakeClock::now() + 30s), "IC-D208: the stand-in server became ready");
    {
        std::lock_guard lock(mutex);
        check(seen.is_object() && seen.value("n_ctx", 0) == 4096, "IC-D208: a restarted controlled server's card is not read");
    }
    supervisor.stop(2s);
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
}

int main(int argc, char** argv) {
    if (argc > 2 && std::string(argv[1]) == "--stand-in-card") { return serve_card(std::stoi(argv[2])); }
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--plan") { return plan_stub(argc, argv); } // the stand-in server
    }
    g_self = std::filesystem::absolute(argv[0]);
#ifdef __linux__
    if (argc == 3 && std::string(argv[1]) == "--hold-child") { return hold_child(std::stoi(argv[2])); }
    test_child_ends_with_launcher();
#else
    (void)argc;
    (void)argv;
#endif
    const infernix::test::OwnTempDirectory own_temp;
    test_leftover_engine_stamp();
    test_gpu_order();
    test_controlled_restart_reads_the_card();
    test_models_list_body();
    test_switch_summary();
    test_json_nesting();
    test_args();
    test_http_access();
    test_who_is_this_computer();
    test_one_line();
    test_a_server_stop_waits_for_its_answers_only();
    test_session_end_window();
    test_batch_spawn();
    test_batch_environment_is_data();
    test_child_adds_to_the_launchers_variable();
    test_blob_ids();
    test_chats();
    test_store_durability();
    test_store_follows_artifacts();
    test_store_ambiguous_follow();
    test_store_follows_after_absence();
    test_failed_saves_hold_no_lock();
    test_store_invalid_utf8();
    test_download_cancel_race();
    test_records();
    test_help();
    test_help_cache();
    test_serve_log_files();
    test_library();
    test_option_support();
    test_spec_choices_fixture();
    test_library_part_paths();
    test_library_own_volume();
    test_scan_folder();
    test_library_adapters();
    test_library_sidecars();
    test_old_sidecar_conversion();
    test_router();
    test_router_observer_failure();
    test_router_cancel();
    test_router_abandoned_and_refused_switches();
    test_downloads();
    test_model_updates();
    test_proxy_streams();
    test_load_advice();
    test_round7_option_and_advice();
    test_plan_runs_like_the_load();
    test_plan_failure_names_the_reason();
    test_event_log();
    test_routing();
    test_launch_scripts();
    test_usage_book();
    test_release_versions();
    test_release_answer();
    test_exit_meaning();
    test_events();
    if (failures != 0) {
        std::cerr << failures << " launcher checks failed\n";
        return 1;
    }
    return 0;
}
