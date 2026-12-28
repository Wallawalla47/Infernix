// infernix-launcher defect-fix checks (2026-12-16 pass, launcher-a): the usage ledger, the memory file's
// recovery, the event log and server log files, chat identity, managed-flag stripping, /proc/stat arithmetic and
// the telemetry CPU baseline of a restarted server. Complements test_launcher.cpp.

#include "test_temp_path.h"
#include "launcher/args.h"
#include "launcher/chats.h"
#include "launcher/event_log.h"
#include "launcher/events.h"
#include "launcher/log_buffer.h"
#include "launcher/launch_script.h"
#include "launcher/launcher.h"
#include "launcher/process.h"
#include "launcher/proxy.h"
#include "launcher/router.h"
#include "launcher/store.h"
#include "launcher/supervisor.h"
#include "launcher/telemetry.h"
#include "launcher/usage.h"
#include "launcher/util.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <future>
#include <stdexcept>
#include <memory>
#include <fstream>
#include <iostream>
#include <mutex>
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
    std::ofstream(path, std::ios::binary | std::ios::trunc) << text;
}

UsageSample sample_now() {
    UsageSample sample;
    sample.t             = now_ms();
    sample.config_id     = "k";
    sample.model         = "m";
    sample.client        = "c";
    sample.output_tokens = 5;
    sample.decode_tokens = 4;
    return sample;
}

// RX-480, RX-481, DR-417
// The usage page's default range is the 30 calendar days to today, whatever the clock changes in between (candidates
// DR-692: 29 elapsed 24-hour intervals back from just after midnight, with a 23-hour day between, land a day too far).
void test_usage_day_arithmetic() {
    check(add_days("2026-03-30", -29) == "2026-03-01", "the days before the March change, back to the 1st");
    check(add_days("2026-11-01", -29) == "2026-10-03", "the days around the October change");
    check(add_days("2026-03-01", -1) == "2026-02-28", "a common February");
    check(add_days("2028-03-01", -1) == "2028-02-29", "a leap February");
    check(add_days("2100-03-01", -1) == "2100-02-28", "a century that is no leap year");
    check(add_days("2000-03-01", -1) == "2000-02-29", "a fourth century that is");
    check(add_days("2027-01-10", -29) == "2026-12-12", "across the year");
    check(add_days("2026-12-31", 1) == "2027-01-01", "forward too");
    check(add_days("2026-06-15", 0) == "2026-06-15", "no change");
    for (const char* bad : {"2026-6-15", "2026-06-15x", "", "2026-13-01", "2026-00-10", "abcd-ef-gh"}) {
        bool refused = false;
        try { (void)add_days(bad, 1); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "a day of another form is refused");
    }
}

void test_usage_ledger() {
    const fs::path dir = fresh_dir("infernix-launcher-a-usage");
    const std::string today = local_day(now_ms());
    // A ledger of the wrong shape starts the book empty (it used to throw out of the constructor and stop the launcher)
    // and is kept for inspection.
    for (const char* text : {"[]", "null", "42", R"({"rows":{"a":1}})", R"({"schema":1})"}) {
        write_text(dir / UsageBook::kFile, text);
        bool threw = false;
        try {
            UsageBook book(dir);
            check(book.rows("0000-00-00", "9999-99-99").empty(), "a ledger of the wrong shape loads as empty");
        } catch (const std::exception&) { threw = true; }
        check(!threw, "a ledger of the wrong shape does not throw");
        check(fs::exists(dir / (std::string(UsageBook::kFile) + ".invalid")), "the unreadable ledger is kept");
        std::error_code ignored;
        fs::remove(dir / (std::string(UsageBook::kFile) + ".invalid"), ignored);
        fs::remove(dir / UsageBook::kFile, ignored);
    }
    // Rows that are not objects are skipped, the others load; a negative or fractional counter is 0, not 2^64 - 1.
    write_text(dir / UsageBook::kFile,
               R"({"schema":1,"rows":[1,null,"x",{"day":"2026-11-30","config_id":"k","model":"m","client":"c",)"
               R"("requests":-1,"failed":2,"prompt_tokens":1.5,"output_tokens":7,"decode_tokens":-3}]})");
    {
        UsageBook book(dir);
        const Json rows = book.rows("2026-11-30", "2026-11-30");
        check(rows.size() == 1 && rows[0]["requests"] == 0 && rows[0]["failed"] == 2 && rows[0]["prompt_tokens"] == 0 &&
                  rows[0]["output_tokens"] == 7,
              "a negative or fractional saved counter is zero and its neighbours are kept");
    }
    // A failed save leaves the book dirty: once the file can be written, a flush alone saves the totals.
    std::error_code ignored;
    fs::remove(dir / UsageBook::kFile, ignored);
    {
        UsageBook book(dir);
        // A folder where the file goes, made after the book loaded (on Linux a load moves a folder there aside as an
        // unreadable ledger): the replacement fails.
        fs::create_directories(dir / UsageBook::kFile, ignored);
        book.add(sample_now()); // the first add saves at once, and fails
        fs::remove_all(dir / UsageBook::kFile, ignored);
        book.flush();
        const Json rows = UsageBook(dir).rows(today, today);
        check(rows.size() == 1 && rows[0]["requests"] == 1, "a flush after a failed save writes the unsaved totals");
    }
    fs::remove_all(dir, ignored);
}

// RX-828, RX-829
// Dirty totals are written on a schedule (not only by later traffic), and a range of nonexistent or reversed days is
// not a valid query.
void test_usage_schedule_and_calendar() {
    const fs::path dir = fresh_dir("infernix-launcher-a-usage-schedule");
    const std::string today = local_day(now_ms());
    {
        UsageBook book(dir);
        book.add(sample_now()); // the first add saves at once
        book.add(sample_now()); // soon after: held until the schedule is due
        book.flush_if_due();    // not yet 30 s
        check(UsageBook(dir).rows(today, today)[0]["requests"] == 1, "totals added soon after a save wait for the schedule");
        book.flush_if_due(0);
        check(UsageBook(dir).rows(today, today)[0]["requests"] == 2, "a due schedule writes the held totals without new traffic");
    }
    for (const char* good : {"2026-02-28", "2028-02-29", "2000-02-29", "2026-12-31"}) {
        check(is_valid_day(good), "a real calendar day is valid");
    }
    for (const char* bad : {"2026-02-30", "2027-02-29", "2100-02-29", "2026-04-31", "2026-13-01", "2026-00-10",
                            "2026-06-00", "2026-6-15", "2026-06-1x", ""}) {
        check(!is_valid_day(bad), "a nonexistent or malformed day is not valid");
        bool refused = false;
        try { (void)add_days(bad, 0); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "add_days refuses a nonexistent or malformed day");
    }
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

// RX-875
// The activity list drops finished records first, and keeps running ones up to the hard bound (it used to drop the
// oldest running record as soon as no finished one was left, at the soft limit).
void test_activity_eviction_keeps_running_requests() {
    struct Row {
        int id;
        bool live;
    };
    const auto live = [](const Row& row) { return row.live; };
    std::deque<Row> rows;
    for (int i = 0; i < 250; ++i) { rows.push_back({i, true}); }
    evict_oldest_finished(rows, 100, 1000, live);
    check(rows.size() == 250 && rows.front().id == 0, "running requests are kept beyond the soft limit");
    rows.push_back({250, false});
    evict_oldest_finished(rows, 100, 1000, live);
    check(rows.size() == 250 && rows.back().live, "a finished record goes before any running one");
    for (int i = 251; i < 1200; ++i) { rows.push_back({i, true}); }
    evict_oldest_finished(rows, 100, 1000, live);
    check(rows.size() == 1000 && rows.front().id == 199, "above the hard bound the oldest goes");
    std::deque<Row> mixed;
    for (int i = 0; i < 120; ++i) { mixed.push_back({i, i % 2 == 0}); }
    evict_oldest_finished(mixed, 100, 1000, live);
    check(mixed.size() == 100 && mixed.front().id == 0 && mixed.back().id == 119,
          "the oldest finished records go, in order, down to the limit");
}

// RX-877
// A sampled zero of available RAM is the lowest real amount and counts toward the load guard; an unread figure does not.
void test_ram_floor_counts_a_sampled_zero() {
    SystemReading reading;
    reading.ram_total = 64ull << 30;
    const std::uint64_t floor = 2ull << 30;
    reading.ram_available       = 0;
    reading.ram_available_known = false;
    check(!ram_below_floor(reading, floor), "an unread available figure is unknown, not low");
    reading.ram_available_known = true;
    check(ram_below_floor(reading, floor), "a sampled zero is below the floor");
    reading.ram_available = floor;
    check(!ram_below_floor(reading, floor), "at the floor is not below it");
    reading.ram_available = floor - 1;
    check(ram_below_floor(reading, floor), "just under the floor is below it");
    reading.ram_total = 0;
    reading.ram_available = 0;
    check(!ram_below_floor(reading, floor), "a reading with no total is unknown");
}

// RX-848, RX-849, RX-850
// Batch import: a script-folder placeholder kept in a variable still marks the command that uses it, a SET chained with
// other commands neither swallows them nor takes their text as its value, and a pair of carets ends its line.
void test_batch_import_chains_carets_and_provenance() {
    const TakesValue takes = [](std::string_view flag) -> std::optional<bool> {
        return flag == "--tolerant-tool-calls" ? std::optional<bool>(false) : std::optional<bool>(true);
    };
    const auto parse = [&](const std::string& text) { return parse_launch_script(text, ScriptShell::Cmd, takes); };
    {
        const std::vector<ScriptCommand> commands =
            parse("set M=%~dp0models\\a.infernix\r\ninfernix-serve.exe %M% --port 1\r\n"
                  "set N=other\\b.infernix\r\ninfernix-serve.exe %N% --port 2\r\n");
        check(commands.size() == 2 && commands[0].script_relative && !commands[1].script_relative,
              "a script-relative value carried through a variable marks the command that uses it, and only that one");
    }
    // IC-D377: the script's own folder kept in a variable, whole, without its last backslash, and read as !HERE!.
    for (const std::string head : {"set \"HERE=%~dp0\"\r\n", "set \"HERE=%~dp0\"\r\nset \"HERE=%HERE:~0,-1%\"\r\n",
                                   "setlocal enabledelayedexpansion\r\nset HERE=%~dp0\r\n"}) {
        const std::string here = head.starts_with("setlocal") ? "!HERE!" : "%HERE%";
        const std::vector<ScriptCommand> commands =
            parse(head + "infernix-serve.exe \"" + here + "m.infernix\" --chat-template \"" + here + "t.jinja\"\r\n");
        check(commands.size() == 1 && commands[0].script_relative && commands[0].artifact == "m.infernix" &&
                  commands[0].args == Args{"--chat-template", "t.jinja"} && commands[0].unset.empty(),
              ("IC-D377: the script's folder in a variable leaves no mark: " + head).c_str());
    }
    {
        const std::vector<ScriptCommand> commands =
            parse("set \"NAME=model-v1.infernix\"\r\nset \"HERE=\"\r\nset \"NEW=%NAME:v1=v2%\"\r\n"
                  "infernix-serve.exe \"%HERE%%NEW%\" --alias %NAME:~0,5% --port %NAME:~-1%\r\n");
        check(commands.size() == 1 && !commands[0].script_relative && commands[0].artifact == "model-v2.infernix" &&
                  commands[0].args == Args{"--alias", "model", "--port", "x"},
              "IC-D377: cmd's parts and replacements of a value");
        const std::vector<ScriptCommand> plain = parse("infernix-serve.exe a.infernix --alias \"50%: half, 60%: more\" --name !x!\r\n");
        check(plain.size() == 1 && plain[0].args == Args{"--alias", "50%: half, 60%: more", "--name", "!x!"}, "a text with percent signs stays");
    }
    {
        const std::vector<ScriptCommand> commands =
            parse("set M=a.infernix\r\nset \"X=1\" && infernix-serve.exe %M% --port 1\r\n");
        check(commands.size() == 1 && commands[0].artifact == "a.infernix" && commands[0].env.size() == 2 &&
                  commands[0].env[1].first == "X" && commands[0].env[1].second == "1",
              "a command chained after SET is imported, and SET's value ends at the separator");
    }
    {
        const std::vector<ScriptCommand> commands = parse("set \"A=1\" & set \"B=2\"\r\ninfernix-serve.exe a.infernix\r\n");
        check(commands.size() == 1 && commands[0].env.size() == 2 && commands[0].env[0].second == "1" &&
                  commands[0].env[1].second == "2",
              "two chained SETs set two variables");
    }
    {
        const std::vector<ScriptCommand> commands =
            parse("infernix-serve.exe a.infernix --port 1 ^^\r\ninfernix-serve.exe b.infernix --port 2\r\n");
        check(commands.size() == 2 && commands[1].artifact == "b.infernix",
              "a pair of trailing carets is a literal caret: the next line is a command of its own");
        const std::vector<ScriptCommand> joined =
            parse("infernix-serve.exe a.infernix --port 1 ^^^\r\n --max-context 9\r\n");
        bool has_pair = false;
        if (joined.size() == 1) {
            const Args& args = joined[0].args;
            for (std::size_t i = 0; i + 1 < args.size(); ++i) { has_pair = has_pair || (args[i] == "--max-context" && args[i + 1] == "9"); }
        }
        check(joined.size() == 1 && has_pair,
              "an odd number of trailing carets continues the line");
    }
}

// RX-1422
// A request, and /props, that name the attached server's id are for that server (before the library's models).
void test_names_attached_model() {
    InstanceSnapshot attached;
    attached.state     = InstanceState::Ready;
    attached.attached  = true;
    attached.model_key = "attached:9000";
    attached.alias     = "Remote-Model";
    check(names_attached_model(attached, "remote-model", false), "the attached id, in any case");
    check(!names_attached_model(attached, "remote-modle", false), "a typo is not the attached model");
    check(!names_attached_model(attached, "", false) && names_attached_model(attached, "", true),
          "no name: a request is for it, a named lookup is not");
    InstanceSnapshot own = attached;
    own.model_key        = "0123456789abcdef0123456789abcdef";
    check(!names_attached_model(own, "remote-model", true), "a model the launcher started is not an attached one");
    InstanceSnapshot gone = attached;
    gone.state            = InstanceState::Idle;
    check(!names_attached_model(gone, "remote-model", true), "a detached server is no longer named");
}

// RX-1408
// The command shown to paste into cmd keeps a path with an ampersand one argument (a program's own quoting leaves it
// bare when it holds no space).
void test_runnable_command_line_is_for_the_shell() {
#ifdef _WIN32
    const std::string line = runnable_command_line({{"A", "1"}}, {"C:\\Infernix\\infernix-serve.exe", "D:\\R&D\\m.infernix", "--port", "8080"});
    check(line == "set \"A=1\" && C:\\Infernix\\infernix-serve.exe \"D:\\R&D\\m.infernix\" --port 8080",
          "a Windows command line escapes cmd's metacharacters");
#else
    const std::string line = runnable_command_line({{"A", "x y"}}, {"/opt/infernix-serve", "/m/R&D/m.infernix"});
    check(line == "A='x y' /opt/infernix-serve '/m/R&D/m.infernix'", "a POSIX command line quotes for sh");
#endif
}

// RX-796
// Only a setting that changes how a model loads lets a failed load try again at once.
void test_load_settings_changed() {
    const Settings base;
    Settings cosmetic = base;
    cosmetic.open_browser = !base.open_browser;
    cosmetic.cors         = !base.cors;
    cosmetic.log_bodies   = !base.log_bodies;
    cosmetic.idle_unload_min += 5;
    check(!load_settings_changed(base, cosmetic), "a preference that does not touch loading leaves failed loads held");
    Settings port = base;
    port.child_port = 5555;
    Settings exe = base;
    exe.serve_executable = "other-serve.exe";
    Settings dirs = base;
    dirs.model_dirs.push_back("D:/models");
    Settings floor = base;
    floor.load_ram_floor_mib = 0;
    check(load_settings_changed(base, port) && load_settings_changed(base, exe) && load_settings_changed(base, dirs) &&
              load_settings_changed(base, floor),
          "the server port, program, model folders and RAM floor release failed loads");
}

// RX-482
void test_store_wrong_shape_recovery() {
    const fs::path dir = fresh_dir("infernix-launcher-a-store");
    write_text(dir / Store::kMemoryFile, "[]");
    write_text(backup_path(dir / Store::kMemoryFile), R"({"schema":1,"settings":{"port":43210}})");
    {
        Store store(dir);
        check(store.settings().port == 43210, "a primary of the wrong JSON shape recovers the backup");
    }
    std::error_code ignored;
    check(fs::exists(dir / (std::string(Store::kMemoryFile) + ".unreadable")), "...and is kept aside");
    fs::remove_all(dir, ignored);
}

// RX-526, DR-331, DR-384
void test_chat_identity_and_damage() {
    const fs::path dir = fresh_dir("infernix-launcher-a-chats");
    ChatStore store(dir);
    store.put("orig", Json{{"title", "t"}, {"messages", Json::array()}, {"updated_at", 5}});
    std::error_code ignored;
    fs::copy_file(dir / "orig.json", dir / "copied.json", ignored);
    // The copy keeps the id stored inside it ("orig"): it lists under its file's name, which is what get opens.
    {
        std::vector<std::string> ids;
        for (const Json& chat : store.list()) { ids.push_back(chat["id"].get<std::string>()); }
        std::sort(ids.begin(), ids.end());
        check(ids == std::vector<std::string>({"copied", "orig"}), "a copied chat file lists under its own name");
        check(store.get("copied").has_value(), "...and the listed id opens");
    }
    fs::remove(dir / "orig.json", ignored);
    {
        const Json list = store.list();
        check(list.size() == 1 && list[0]["id"] == "copied" && store.get("copied").has_value(),
              "with the original gone the copy still opens under its listed id");
    }
    // A stored null is no chat the page can open.
    write_text(dir / "nul.json", "null");
    check(!store.get("nul").has_value(), "a stored null is not returned as a chat");
    // An unreadable file is damaged, not absent: creating the chat keeps what was there.
    write_text(dir / "bad.json", "{ not json");
    check(!store.get("bad").has_value(), "a damaged chat file is not returned");
    const Json created = store.put("bad", Json{{"title", "fresh"}, {"messages", Json::array()}});
    check(created["revision"] == 1, "a chat is created over a damaged file");
    check(read_file(dir / "bad.json.damaged").value_or("") == "{ not json", "the damaged file is set aside, not overwritten");
    fs::remove_all(dir, ignored);
}

// RX-483, DR-015, DR-040
void test_event_log_files() {
    const fs::path dir = fresh_dir("infernix-launcher-a-events");
    std::error_code ignored;
    {
        // A folder that could not be opened (here a file stands where it goes) is tried again: the log resumes once
        // the folder is there, saving the same path again is not needed.
        const fs::path blocked = dir / "blocked";
        write_text(blocked, "in the way");
        EventLog log(dir / "first");
        std::string error;
        check(!log.set_dir(blocked, error), "a folder that cannot be created is refused");
        fs::remove(blocked, ignored);
        log.add("info", "launcher", "after the folder came back");
        log.write_files();
        check(read_file(blocked / EventLog::kEventsFile).value_or("").find("after the folder came back") != std::string::npos,
              "disk logging resumes by itself once the folder can be opened");
    }
    {
        // RX-874: lines queued while the folder cannot be opened (and the retry delay runs) are kept, in order, and
        // written once it can: neither lost nor written twice.
        const fs::path blocked = dir / "blocked2";
        write_text(blocked, "in the way");
        EventLog log(dir / "second");
        std::string error;
        check(!log.set_dir(blocked, error), "the blocked folder is refused");
        log.add("info", "launcher", "queued one");
        log.write_files(); // fails to open: starts the retry delay
        log.add("info", "launcher", "queued two");
        log.write_files(); // inside the delay
        log.add_request_body(Json{{"body", "queued request"}});
        log.write_files();
        fs::remove(blocked, ignored);
        check(log.set_dir(blocked, error), "the folder is usable again");
        log.write_files();
        const std::string text = read_file(blocked / EventLog::kEventsFile).value_or("");
        const std::size_t one  = text.find("queued one");
        const std::size_t two  = text.find("queued two");
        check(one != std::string::npos && two != std::string::npos && one < two &&
                  text.find("queued one", one + 1) == std::string::npos,
              "lines queued while the file was unavailable are written once, in order, when it is back");
        check(read_file(blocked / EventLog::kRequestsFile).value_or("").find("queued request") != std::string::npos,
              "a request-content record queued meanwhile is kept too");
    }
#ifdef _WIN32
    {
        // A segment another program holds open (no sharing of delete) stops the rotation; the active file is put back,
        // keeps its records, and the next rotation after the lock clears moves it.
        const fs::path held_dir = dir / "held";
        fs::create_directories(held_dir, ignored);
        const fs::path active  = held_dir / EventLog::kEventsFile;
        const fs::path segment = held_dir / (std::string(EventLog::kEventsFile) + ".1");
        {
            std::ofstream fill(active, std::ios::binary);
            fill << "previous active\n" << std::string(EventLog::kEventsLimit - 20, 'x') << '\n';
        }
        write_text(segment, "older history\n");
        HANDLE tail = CreateFileW(segment.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                                  FILE_ATTRIBUTE_NORMAL, nullptr);
        check(tail != INVALID_HANDLE_VALUE, "a reader holds the first segment");
        EventLog log(held_dir);
        log.add("info", "launcher", "past the limit");
        log.write_files();
        const fs::path orphan = held_dir / (std::string(EventLog::kEventsFile) + ".rotating");
        check(!fs::exists(orphan, ignored), "a failed rotation leaves no staged file behind");
        check(read_file(active).value_or("").starts_with("previous active\n") &&
                  read_file(active).value_or("").find("past the limit") != std::string::npos,
              "the previous active log stays the active log when a segment cannot move");
        check(read_file(segment).value_or("") == "older history\n", "the held segment is untouched");
        if (tail != INVALID_HANDLE_VALUE) { CloseHandle(tail); }
        const std::string block(64 << 10, 'y');
        for (int i = 0; i < 20; ++i) { log.add("info", "launcher", block); }
        log.write_files();
        check(read_file(segment).value_or("").starts_with("previous active\n"),
              "the next rotation, once the segment is free, keeps the previous active log as the first segment");
        check(read_file(held_dir / (std::string(EventLog::kEventsFile) + ".2")).value_or("") == "older history\n",
              "...and the older history shifts up");
    }
#endif
    fs::remove_all(dir, ignored);
}

std::vector<fs::path> files_named(const fs::path& dir, const char* prefix) {
    std::vector<fs::path> out;
    std::error_code ignored;
    for (const auto& entry : fs::directory_iterator(dir, ignored)) {
        if (entry.path().filename().string().starts_with(prefix)) { out.push_back(entry.path()); }
    }
    std::sort(out.begin(), out.end());
    return out;
}

// RX-484, RX-485, DR-602
void test_serve_log_files() {
    const fs::path dir = fresh_dir("infernix-launcher-a-serve-logs");
    std::error_code ignored;
    // Two launcher sessions, each at its first instance, with one label in one second: the second must not erase the
    // first's log.
    {
        LogBuffer first(dir);
        first.begin_instance(1, "model");
        first.append_output(1, "first session marker\n");
        first.end_instance();
        first.write_files();
        LogBuffer second(dir);
        second.begin_instance(1, "model");
        second.append_output(1, "second session marker\n");
        second.end_instance();
        second.write_files();
        bool first_kept = false, second_kept = false;
        for (const fs::path& file : files_named(dir, "serve-")) {
            const std::string text = read_file(file).value_or("");
            first_kept             = first_kept || text == "first session marker\n";
            second_kept            = second_kept || text == "second session marker\n";
        }
        check(first_kept && second_kept, "a second session's first log does not replace the first's");
    }
    fs::remove_all(dir, ignored);
    fs::create_directories(dir, ignored);
    // Retention keeps the newest 20 generated logs and touches nothing else.
    write_text(dir / "serve-000-notes.txt", "keep me");
    write_text(dir / "serve-notes.log", "keep me too");
    fs::create_directories(dir / "serve-20200101-000000-1-folder.log", ignored);
    for (int i = 0; i < 25; ++i) {
        char name[64];
        std::snprintf(name, sizeof(name), "serve-20200101-0000%02d-1-old.log", i);
        write_text(dir / name, "old");
    }
    // And a clock that went backwards: the log being opened is older by name than the others, yet is kept.
    LogBuffer logs(dir);
    logs.set_dir(dir);
    for (int i = 0; i < 25; ++i) {
        char name[64];
        std::snprintf(name, sizeof(name), "serve-29990101-0000%02d-1-future.log", i);
        write_text(dir / name, "future");
    }
    logs.begin_instance(7, "now");
    logs.append_output(7, "current\n");
    logs.end_instance();
    logs.write_files();
    check(fs::exists(dir / "serve-000-notes.txt") && fs::exists(dir / "serve-notes.log") &&
              fs::is_directory(dir / "serve-20200101-000000-1-folder.log"),
          "retention leaves files and folders that are not generated logs");
    std::size_t owned = 0;
    bool current_kept = false;
    for (const fs::path& file : files_named(dir, "serve-")) {
        const std::string name = file.filename().string();
        if (name.ends_with("-7-now.log")) { current_kept = read_file(file).value_or("") == "current\n"; }
        if (name.ends_with(".log") && fs::is_regular_file(file, ignored) && name.size() > 22 && name[14] == '-' && name[21] == '-') {
            ++owned;
        }
    }
    check(owned == 20, "the newest 20 generated logs are kept");
    check(current_kept, "the log just opened is never the one pruned");
    fs::remove_all(dir, ignored);
}

// RX-506
void test_managed_flags_after_flag_shaped_values() {
    const TakesValue takes = [](std::string_view flag) -> std::optional<bool> {
        if (flag == "--chat-template" || flag == "--threads" || flag == "--host" || flag == "--port") { return true; }
        return std::nullopt;
    };
    Args args = {"--chat-template", "--host", "--threads", "4"};
    std::vector<std::string> removed = strip_managed_flags(args, takes);
    check(removed.empty() && args == Args({"--chat-template", "--host", "--threads", "4"}),
          "a flag-shaped option value is not a managed flag and drops no other option");
    args    = {"--host", "0.0.0.0", "--chat-template", "--port", "--threads", "4", "--port=9", "--cors"};
    removed = strip_managed_flags(args, takes);
    check(removed == std::vector<std::string>({"--host", "--port", "--cors"}) &&
              args == Args({"--chat-template", "--port", "--threads", "4"}),
          "genuine managed flags go with their values, in the order of the managed list");
}

// RX-532, DR-684
void test_proc_stat_arithmetic() {
    // 50 busy (the kernel counts guest time inside user), 50 idle: 50 percent, the guest field not counted again.
    const auto before = parse_proc_stat_cpu("cpu  0 0 0 0 0 0 0 0 0 0\ncpu0 1 1 1 1 1 1 1 1 1 1\n");
    const auto after  = parse_proc_stat_cpu("cpu  50 0 0 50 0 0 0 0 50 0\n");
    check(before && after, "the aggregate cpu line parses");
    if (before && after) {
        const std::optional<double> percent = cpu_percent_between(*before, *after);
        check(percent && *percent > 49.99 && *percent < 50.01, "guest ticks are not counted twice");
        const auto no_guest = parse_proc_stat_cpu("cpu  50 0 0 50 0 0 0 0");
        const std::optional<double> plain = no_guest ? cpu_percent_between(*before, *no_guest) : std::nullopt;
        check(plain && *plain > 49.99 && *plain < 50.01, "a line without guest fields reads the same");
        // idle + iowait went backwards: no sample, not an idle reading.
        const auto regressed = parse_proc_stat_cpu("cpu  60 0 0 40 0 0 0 0 0 0");
        check(!cpu_percent_between(*after, *regressed), "a regressed counter gives no delta");
    }
    check(!parse_proc_stat_cpu("cpu  1 2 3"), "an incomplete line is no sample");
    check(!parse_proc_stat_cpu("intr 1 2 3 4 5 6 7 8 9"), "another line is no sample");
}

// RX-528
void test_telemetry_server_baseline() {
    std::atomic<int> polls{0};
    std::mutex mutex;
    std::vector<SystemReading> readings;
    Telemetry telemetry(
        [&]() -> std::optional<std::pair<ServerReading, double>> {
            const int n = ++polls;
            ServerReading reading;
            reading.instance = n <= 2 ? 1 : 2;
            // A restart: the new process is already 20 CPU seconds old when first seen.
            return std::make_pair(reading, n <= 2 ? 0.1 * n : 20.0);
        },
        [&](const SystemReading& reading) {
            std::lock_guard lock(mutex);
            readings.push_back(reading);
        });
    for (int i = 0; i < 80; ++i) {
        {
            std::lock_guard lock(mutex);
            if (readings.size() >= 4) { break; }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    telemetry.stop();
    std::lock_guard lock(mutex);
    check(readings.size() >= 3 && readings[2].server.has_value(), "the telemetry thread sampled the probe");
    if (readings.size() >= 3 && readings[2].server) {
        check(!readings[2].server->cpu.has_value(), "the first reading of a new server instance has no CPU baseline to spike from");
    }
}

// A router whose loads can be held at a gate.
struct GatedRouter {
    std::mutex mutex;
    std::condition_variable cv;
    bool open = true;
    std::atomic<std::uint32_t> instances{0};
    std::unique_ptr<Router> router;

    GatedRouter() {
        Router::Hooks hooks;
        hooks.load = [this](const std::string&) {
            std::unique_lock lock(mutex);
            cv.wait(lock, [this] { return open; });
            Router::Loaded loaded;
            loaded.port     = 1;
            loaded.instance = ++instances;
            return loaded;
        };
        hooks.stop            = [] {};
        hooks.drain_timeout_s = [] { return 30; };
        hooks.load_timeout_s  = [] { return 30; };
        router                = std::make_unique<Router>(std::move(hooks));
    }
    void set_gate(bool value) {
        {
            std::lock_guard lock(mutex);
            open = value;
        }
        cv.notify_all();
    }
};

bool wait_until(const std::function<bool()>& condition, int milliseconds = 5000) {
    for (int waited = 0; waited < milliseconds; waited += 10) {
        if (condition()) { return true; }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return condition();
}

// DR-316
void test_router_stale_lease_does_not_block_switch() {
    GatedRouter gated;
    Router& router = *gated.router;
    Router::Refusal refusal;
    std::shared_ptr<Router::Lease> stored = router.acquire("A", nullptr, refusal); // a response kept past A's stop
    check(stored != nullptr, "A loads and admits");
    router.request_load("B", true); // a forced switch does not wait for A's request
    std::shared_ptr<Router::Lease> b = router.acquire("B", nullptr, refusal);
    check(b != nullptr, "B loads");
    check(router.in_flight() == 1, "only the request running on the loaded instance counts");
    b.reset();
    check(router.in_flight() == 0, "an idle B is idle although A's lease lives on");
    auto switched = std::async(std::launch::async, [&] {
        Router::Refusal other;
        return router.acquire("C", nullptr, other) != nullptr;
    });
    const bool quick = switched.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    check(quick, "a normal switch from an idle B does not wait out the drain timeout for A's stale lease");
    router.shutdown();
    (void)switched.get();
}

// RX-1302: the end of a response of a stopped instance is no activity of the loaded model, so it does not restart that
// model's idle clock.
void test_router_old_instance_release_keeps_idle_clock() {
    GatedRouter gated;
    Router& router = *gated.router;
    Router::Refusal refusal;
    std::shared_ptr<Router::Lease> old_lease = router.acquire("A", nullptr, refusal);
    check(old_lease != nullptr, "A loads and admits");
    router.request_load("B", true);
    std::shared_ptr<Router::Lease> b = router.acquire("B", nullptr, refusal);
    check(b != nullptr, "B replaces A");
    b.reset();
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    const std::int64_t before = router.last_activity_ms();
    old_lease.reset(); // A's response ends after B is ready
    check(router.last_activity_ms() == before, "a late end on the replaced instance leaves the loaded model's idle clock alone");
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    std::shared_ptr<Router::Lease> again = router.acquire("B", nullptr, refusal);
    again.reset();
    check(router.last_activity_ms() > before, "a request on the loaded instance still moves the clock");
    router.shutdown();
}

// RX-1304: an unload asked for while a load runs covers the instance that load returns, so a crash of it is not restarted.
void test_router_unload_during_load_covers_the_late_instance() {
    GatedRouter gated;
    gated.set_gate(false);
    auto request = std::async(std::launch::async, [&] {
        Router::Refusal refusal;
        return gated.router->acquire("A", nullptr, refusal) != nullptr;
    });
    check(wait_until([&] { return gated.router->loading_model().has_value(); }), "A is loading");
    gated.router->request_unload();
    // The load's instance (1) ends and the watchdog asks for its restart before the load has returned.
    check(!gated.router->restart("A", 1), "a restart of the instance an unload covers is refused, also before it is known");
    gated.set_gate(true);
    (void)request.get();
    check(wait_until([&] { return gated.router->unloaded(1); }), "the instance the load returned counts as unloaded");
    check(!gated.router->restart("A", 1), "...and its restart stays refused");
    gated.router->shutdown();
}

// RX-1306: the watchdog's restart of an instance that ended before its own load returned survives that load's failure.
void test_router_restart_survives_the_failed_epoch() {
    GatedRouter gated;
    gated.set_gate(false);
    auto first = std::async(std::launch::async, [&] {
        Router::Refusal refusal;
        return gated.router->acquire("A", nullptr, refusal) != nullptr;
    });
    check(wait_until([&] { return gated.router->loading_model().has_value(); }), "A is loading");
    gated.router->instance_ended(1); // the instance dies before its load returns
    check(gated.router->restart("A", 1), "the watchdog's restart is accepted");
    gated.set_gate(true);
    check(!first.get(), "the request that waited on the failed load is refused");
    Router::Refusal refusal;
    std::shared_ptr<Router::Lease> lease;
    for (int attempt = 0; attempt < 100 && !lease; ++attempt) {
        lease = gated.router->acquire("A", nullptr, refusal);
        if (!lease) { std::this_thread::sleep_for(std::chrono::milliseconds(50)); }
    }
    check(lease != nullptr && lease->instance() == 2, "the restart loaded A again as instance 2");
    lease.reset();
    gated.router->shutdown();
}

// DR-496
void test_router_does_not_admit_a_gone_client() {
    GatedRouter gated;
    gated.set_gate(false);
    std::atomic<bool> gone{false};
    auto request = std::async(std::launch::async, [&] {
        Router::Refusal refusal;
        auto lease = gated.router->acquire("A", [&] { return gone.load(); }, refusal);
        return std::make_pair(lease != nullptr, refusal.status);
    });
    check(wait_until([&] { return gated.router->waiting() == 1 && gated.router->loading_model().has_value(); }), "A is loading");
    gone = true;
    gated.set_gate(true);
    const auto result = request.get();
    check(!result.first && result.second == 499, "a client that left as its model became ready is refused, not leased");
    check(gated.router->in_flight() == 0, "...and no request is left counted");
}

// DR-932
void test_router_force_of_the_loading_model_keeps_its_waiters() {
    GatedRouter gated;
    gated.set_gate(false);
    auto first = std::async(std::launch::async, [&] {
        Router::Refusal refusal;
        return gated.router->acquire("A", nullptr, refusal) != nullptr;
    });
    check(wait_until([&] { return gated.router->loading_model().has_value(); }), "A is loading");
    auto second = std::async(std::launch::async, [&] {
        Router::Refusal refusal;
        return gated.router->acquire("B", nullptr, refusal) != nullptr;
    });
    check(wait_until([&] { return gated.router->waiting() == 2; }), "B queues behind A");
    gated.router->request_load("A", true); // the UI's Load of the model that is already loading
    gated.set_gate(true);
    check(first.get(), "the requests waiting for A are served by the load the force asked for");
    (void)second.wait_for(std::chrono::seconds(5));
    gated.router->shutdown();
    (void)second.get();
}

// IC-D48: a model that loads is not a switch still to come; one queued behind it is.
void test_router_waiting_switch_is_not_the_loading_model() {
    GatedRouter gated;
    Router& router = *gated.router;
    check(!router.waiting_switch(), "nothing loaded, nothing asked for: no switch");
    gated.set_gate(false);
    router.request_load("A", false);
    bool reported = false;
    check(wait_until([&] {
              reported = reported || router.waiting_switch().has_value();
              return router.loading_model() == "A";
          }),
          "A is loading");
    check(!reported && !router.waiting_switch(), "IC-D48: the first model loading is no pending switch");
    check(router.pending_model() == "A", "...though an attach or a deletion still sees it coming");
    router.request_load("B", false);
    check(router.waiting_switch() == "B", "a model queued behind the loading one is");
    gated.set_gate(true);
    check(wait_until([&] { return !router.loading_model() && !router.pending_model(); }), "B is loaded");
    check(!router.waiting_switch(), "a loaded model with nothing queued: no switch");
    // A real switch, while a request holds the loaded model.
    Router::Refusal refusal;
    std::shared_ptr<Router::Lease> running = router.acquire("B", nullptr, refusal);
    check(running != nullptr, "B serves a request");
    router.request_load("C", false);
    check(router.waiting_switch() == "C", "a switch that waits for the running request is reported");
    running.reset();
    router.shutdown();
}

// DR-515, DR-372
void test_router_targeted_unload_and_restart() {
    GatedRouter gated;
    Router& router = *gated.router;
    Router::Refusal refusal;
    std::shared_ptr<Router::Lease> a = router.acquire("A", nullptr, refusal);
    check(a != nullptr && a->instance() == 1, "A is loaded as instance 1");
    a.reset();
    check(!router.request_unload_of("B"), "an unload that names another model than the loaded one does nothing");
    std::shared_ptr<Router::Lease> still;
    check(wait_until([&] { return (still = router.try_acquire("A")) != nullptr; }), "...and A still serves");
    still.reset();
    router.request_restart("A");
    std::shared_ptr<Router::Lease> again = router.acquire("A", nullptr, refusal);
    check(again != nullptr && again->instance() == 2, "a restart stops the loaded instance and loads the model again");
    again.reset();
    check(router.request_unload_of("A"), "an unload that names the loaded model unloads it");
    check(wait_until([&] { return !router.try_acquire("A"); }), "...and it no longer admits");
    check(gated.instances == 2, "...without loading it again");
}

// DR-566, DR-573, DR-574
void test_event_streams() {
    EventHub hub;
    auto slow = hub.subscribe();
    for (int i = 0; i < 2100; ++i) { hub.publish("n", Json{{"i", i}}); }
    const auto first = slow->next(std::chrono::milliseconds(100));
    check(first && first->starts_with("event: gap"), "a reader that fell behind is told that events were dropped");
    const auto second = slow->next(std::chrono::milliseconds(100));
    check(second && second->find("\"i\":100}") != std::string::npos, "...then reads the newest events in order");

    auto late = hub.subscribe();
    hub.publish("settings", Json{{"v", "new"}});
    late->prepend({EventHub::format("settings", Json{{"v", "old"}})});
    const auto opening = late->next(std::chrono::milliseconds(100));
    const auto after   = late->next(std::chrono::milliseconds(100));
    check(opening && opening->find("old") != std::string::npos && after && after->find("new") != std::string::npos,
          "a snapshot read after subscribing is delivered before the event published meanwhile");

    auto stopping = hub.subscribe();
    hub.publish("x", Json{{"n", 1}});
    hub.close_all();
    check(!stopping->next(std::chrono::milliseconds(10)), "a closed hub sends nothing more, queued or not");
}

// DR-417's neighbours: DR-919 (a saved idle limit that would narrow to 0), DR-883-style recovery stays as before.
void test_store_idle_limit() {
    const fs::path dir = fresh_dir("infernix-launcher-a-store-idle");
    write_text(dir / Store::kMemoryFile,
               R"({"schema":1,"models":{"k@00000001":{"name":"n","args":["--x"],"idle_unload_min":4294967296},)"
               R"("j@00000002":{"name":"n","args":["--x"],"idle_unload_min":15}}})");
    {
        Store store(dir);
        const auto huge = store.model_config("k@00000001");
        const auto fine = store.model_config("j@00000002");
        check(huge && !huge->idle_unload_min.has_value(), "an idle limit past 100000 minutes is not read (it must not wrap to never)");
        check(fine && fine->idle_unload_min == 15, "a sound idle limit is kept");
        // DR-016 (server half): an out-of-range number is refused, not ignored under a success answer.
        bool refused = false;
        try {
            (void)store.patch_settings(Json{{"port", 70000}});
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused && store.settings().port != 70000, "a port outside 1-65535 is refused");
        (void)store.patch_settings(Json{{"scan_depth", 3}});
        check(store.settings().scan_depth == 3, "a number in range is applied");
        // DR-514: key names are unique, decided with the add.
        ApiKey key;
        key.id   = "aaaaaaaa";
        key.name = "Desk";
        key.hash = std::string(64, 'a');
        ApiKey same = key;
        same.id     = "bbbbbbbb";
        same.name   = "desk";
        check(store.add_api_key(key) && !store.add_api_key(same), "a second key of the same name is refused");
    }
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

// DR-309
void test_log_partial_line_settles() {
    const fs::path dir = fresh_dir("infernix-launcher-a-partial");
    LogBuffer logs(dir);
    logs.begin_instance(1, "m");
    logs.append_output(1, "an unfinished line of the old file");
    logs.settle_partial();
    logs.append_output(1, "the new file's first record\n");
    const Json lines = logs.page(0, 10)["lines"];
    check(lines.size() == 2 && lines[0]["text"] == "an unfinished line of the old file" &&
              lines[1]["text"] == "the new file's first record",
          "an unfinished line is kept apart from the next file's first record");
    // RX-876: a crash diagnostic the process wrote without a final newline is classified like any other line, so the
    // warnings-only incident extraction keeps it.
    logs.begin_instance(2, "m");
    logs.append_output(2, "CUDA_CHECK failed: an illegal memory access");
    logs.end_instance();
    const std::vector<LogRecord> incident = logs.recent(2, 10, true);
    check(incident.size() == 1 && incident[0].level == "error", "an unterminated crash diagnostic is an error record");
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

// DR-309: an attached server's log is followed by file identity, so a file renamed over it is read from its start
// whatever its size (the same size, or larger than what was read), as is the same file truncated.
void test_log_follow_rotation() {
    const fs::path dir  = fresh_dir("infernix-launcher-a-follow");
    const fs::path file = dir / "serve.log";
    const auto put = [](const fs::path& path, const std::string& text) {
        std::ofstream(path, std::ios::binary | std::ios::trunc) << text;
    };
    const auto rotate = [&](const std::string& text) {
        put(dir / "next.log", text);
        fs::rename(dir / "next.log", file);
    };
    LogFollowState state;
    put(file, "first\nsecond\n");
    LogFollowRead read = follow_log_file(file, state, 1 << 20);
    check(!read.error && read.text == "first\nsecond\n" && !read.restarted, "the log is read from its start");
    std::ofstream(file, std::ios::binary | std::ios::app) << "third\n";
    read = follow_log_file(file, state, 1 << 20);
    check(read.text == "third\n" && !read.restarted, "what the server appends is read");
    rotate("rotated, same size\n"); // 19 bytes, as the 19 read so far
    read = follow_log_file(file, state, 1 << 20);
    check(read.restarted && read.text == "rotated, same size\n", "a file of the same size renamed over the log is read");
    rotate("a longer rotated file than the one before it\n");
    read = follow_log_file(file, state, 1 << 20);
    check(read.restarted && read.text == "a longer rotated file than the one before it\n",
          "a larger file renamed over the log is read from its start");
    put(file, "cut\n");
    read = follow_log_file(file, state, 1 << 20);
    check(read.restarted && read.text == "cut\n", "the same file truncated is read from its start");
    read = follow_log_file(dir / "missing.log", state, 1 << 20);
    check(read.error.has_value(), "a log that cannot be opened says why");
    LogFollowState late;
    put(file, "older line\nnewer line\n");
    read = follow_log_file(file, late, 12);
    check(read.text == "newer line\n", "the first read backfills whole lines only");
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

// DR-371: this program is the stand-in infernix-serve (see main).
void test_plan_report_needs_a_finished_run(const std::string& self) {
    const fs::path dir = fresh_dir("infernix-launcher-a-plan");
    const auto run = [&](const char* mode, std::chrono::milliseconds timeout) {
        return capture_serve_plan(self, "artifact.infernix", {}, dir, timeout, {{"LAUNCHER_A_PLAN", mode}});
    };
    const PlanCapture fits = run("exit0", std::chrono::seconds(20));
    check(fits.run && fits.run->exit_code == 0 && fits.report_text && fits.report_text->find("true") != std::string::npos,
          "the report of a plan that finished is read");
    const PlanCapture no_fit = run("exit3", std::chrono::seconds(20));
    check(no_fit.report_text.has_value(), "...and one that says it does not fit");
    const PlanCapture crashed = run("exit139", std::chrono::seconds(20));
    check(!crashed.report_text.has_value(), "a report left by a plan that crashed is not read");
    const PlanCapture hung = run("hang", std::chrono::milliseconds(1500));
    check(!hung.run.has_value() && !hung.report_text.has_value(), "a report left by a plan that timed out is not read");
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

// DR-775: a stream is a successful exchange only when it ends with its protocol's last event; an error event or a
// clean end before that last event is recorded as a failure, and the relayed bytes stay as the server sent them.
ProxyOutcome relay_stream(const std::string& path, const std::string& body, std::string& received) {
    httplib::Server upstream;
    upstream.Post(path, [&](const httplib::Request&, httplib::Response& response) {
        response.set_content(body, "text/event-stream");
    });
    const int upstream_port = upstream.bind_to_any_port("127.0.0.1");
    std::thread upstream_thread([&] { upstream.listen_after_bind(); });

    std::promise<ProxyOutcome> finished;
    std::atomic<bool> set{false};
    httplib::Server front;
    front.Post(path, [&](const httplib::Request& request, httplib::Response& response) {
        forward_request(request, response, upstream_port, nullptr,
                        [&](const ProxyOutcome& outcome) {
                            if (!set.exchange(true)) { finished.set_value(outcome); }
                        },
                        std::chrono::steady_clock::now(), 0, "");
    });
    const int front_port = front.bind_to_any_port("127.0.0.1");
    std::thread front_thread([&] { front.listen_after_bind(); });
    {
        httplib::Client client("127.0.0.1", front_port);
        client.set_read_timeout(10, 0);
        const auto answer = client.Post(path, "{}", "application/json");
        received          = answer ? answer->body : std::string();
    }
    ProxyOutcome outcome;
    auto future = finished.get_future();
    if (future.wait_for(std::chrono::seconds(10)) == std::future_status::ready) {
        outcome = future.get();
    } else {
        check(false, "the exchange ends");
        outcome.error = "the exchange did not end";
    }
    front.stop();
    upstream.stop();
    front_thread.join();
    upstream_thread.join();
    return outcome;
}

// A streamed request that waited for its model's load: the server's error answer arrives as one event with the server's
// own error object (Claude Code compacts for a prompt that is too long, but retries an overloaded server), and a client
// that leaves meanwhile is recorded as gone.
void test_errors_after_a_load() {
    const auto exchange = [](const char* path, StreamDialect dialect, int status, const std::string& body, std::string& received) {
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
        httplib::Server upstream;
        upstream.Post(path, [&](const httplib::Request&, httplib::Response& response) {
            response.status = status;
            response.set_content(body, "application/json");
        });
        upstream_port = upstream.bind_to_any_port("127.0.0.1");
        std::thread upstream_thread([&] { upstream.listen_after_bind(); });
        std::promise<ProxyOutcome> finished;
        httplib::Server front;
        front.Post(path, [&](const httplib::Request& request, httplib::Response& response) {
            forward_after_load(request, response,
                               [&router](const std::function<bool()>& cancelled, Router::Refusal& refusal) {
                                   return router.acquire("m", cancelled, refusal);
                               },
                               dialect, "loading m", [&](const ProxyOutcome& outcome) { finished.set_value(outcome); },
                               std::chrono::steady_clock::now(), 0, "");
        });
        const int port = front.bind_to_any_port("127.0.0.1");
        std::thread front_thread([&] { front.listen_after_bind(); });
        httplib::Client client("127.0.0.1", port);
        client.set_read_timeout(10, 0);
        const auto answer = client.Post(path, "{}", "application/json");
        received          = answer ? answer->body : std::string();
        auto outcome      = finished.get_future();
        const ProxyOutcome out =
            outcome.wait_for(std::chrono::seconds(10)) == std::future_status::ready ? outcome.get() : ProxyOutcome{};
        front.stop();
        upstream.stop();
        front_thread.join();
        upstream_thread.join();
        router.shutdown();
        return out;
    };
    const auto event_error = [](const std::string& text) {
        const std::size_t at = text.find("data: ");
        return at == std::string::npos ? Json(nullptr)
                                       : Json::parse(text.substr(at + 6, text.find("\n\n", at) - at - 6), nullptr, false)["error"];
    };
    std::string text;
    const Json long_prompt = {{"type", "invalid_request_error"}, {"message", "prompt is too long: 300000 tokens > 262144 maximum"}};
    ProxyOutcome outcome = exchange("/v1/messages", StreamDialect::Anthropic, 400, Json{{"type", "error"}, {"error", long_prompt}}.dump(), text);
    check(text.find("event: error") != std::string::npos && event_error(text) == long_prompt && outcome.status == 400,
          ("an Anthropic client gets the server's error type after a load, got " + text).c_str());
    const Json openai = {{"message", "too long"}, {"type", "invalid_request_error"}, {"param", "messages"}, {"code", "context_length_exceeded"}};
    outcome = exchange("/v1/chat/completions", StreamDialect::OpenAI, 400, Json{{"error", openai}}.dump(), text);
    check(event_error(text) == openai && outcome.status == 400, ("an OpenAI client gets its code, got " + text).c_str());
    (void)exchange("/v1/messages", StreamDialect::Anthropic, 429, "busy", text);
    check(event_error(text) == Json{{"message", "busy"}, {"type", "rate_limit_error"}},
          ("an answer that is no error object gets its type from the status, got " + text).c_str());
}

// A streamed request whose client leaves while the model loads is recorded as gone (499), not as status 0.
void test_a_client_that_leaves_during_the_load() {
    std::atomic<bool> loaded{false};
    std::promise<ProxyOutcome> finished;
    httplib::Server front;
    front.Post("/v1/chat/completions", [&](const httplib::Request& request, httplib::Response& response) {
        forward_after_load(request, response,
                           [&](const std::function<bool()>& cancelled, Router::Refusal& refusal) -> std::shared_ptr<Router::Lease> {
                               while (!cancelled() && !loaded) { std::this_thread::sleep_for(std::chrono::milliseconds(20)); }
                               refusal.code = "cancelled";
                               return nullptr;
                           },
                           StreamDialect::OpenAI, "loading m", [&](const ProxyOutcome& outcome) { finished.set_value(outcome); },
                           std::chrono::steady_clock::now(), 0, "");
    });
    const int port = front.bind_to_any_port("127.0.0.1");
    std::thread front_thread([&] { front.listen_after_bind(); });
    {
        httplib::Client client("127.0.0.1", port);
        client.set_read_timeout(1, 0);
        (void)client.Post("/v1/chat/completions", "{}", "application/json"); // gives up after a second
    }
    auto future      = finished.get_future();
    const bool ended = future.wait_for(std::chrono::seconds(20)) == std::future_status::ready;
    check(ended, "the exchange ends once the client is gone");
    if (ended) {
        const ProxyOutcome outcome = future.get();
        check(outcome.status == 499 && outcome.error == "client disconnected while the model loaded",
              ("it is recorded as the client's doing, got " + std::to_string(outcome.status) + " '" + outcome.error + "'").c_str());
    }
    loaded = true;
    front.stop();
    front_thread.join();
}

void test_stream_ends_decide_the_exchange() {
    struct Case {
        const char* path;
        const char* body;
        bool failed;
        const char* what;
    };
    const Case cases[] = {
        {"/v1/chat/completions", "data: {\"a\":1}\n\ndata: {\"error\":{\"message\":\"the engine failed\"}}\n\n", true,
         "a stream that carries an error event is recorded as a failed exchange"},
        {"/v1/chat/completions", "data: {\"a\":1}\n\ndata: [DONE]\n\n", false,
         "a Chat Completions stream that ends with [DONE] is a successful exchange"},
        {"/v1/chat/completions", "data: {\"a\":1}\n\n", true,
         "a Chat Completions stream that ends cleanly without [DONE] is a failed exchange"},
        {"/v1/messages", "event: message_start\ndata: {}\n\nevent: message_stop\ndata: {}\n\n", false,
         "an Anthropic stream that ends with message_stop is a successful exchange"},
        {"/v1/messages", "event: message_start\ndata: {}\n\n", true,
         "an Anthropic stream that ends cleanly without message_stop is a failed exchange"},
        {"/v1/responses", "event: response.created\ndata: {}\n\nevent: response.completed\ndata: {}\n\n", false,
         "a Responses stream that ends with response.completed is a successful exchange"},
        {"/v1/responses", "event: response.created\ndata: {}\n\nevent: response.incomplete\ndata: {}\n\n", false,
         "a Responses stream that ends with response.incomplete is a successful exchange"},
        {"/v1/responses", "event: response.created\ndata: {}\n\nevent: response.failed\ndata: {}\n\n", true,
         "a Responses stream that ends with response.failed is a failed exchange"},
        // RX-715: a record the stream ended inside (no blank line after it) was never dispatched to an SSE client.
        {"/v1/chat/completions", "data: {\"a\":1}\n\ndata: [DONE]", true,
         "a Chat Completions stream whose [DONE] record is unfinished is a failed exchange"},
        {"/v1/messages", "event: message_start\ndata: {}\n\nevent: message_stop\ndata: {}\n", true,
         "an Anthropic stream whose message_stop record is unfinished is a failed exchange"},
    };
    for (const Case& c : cases) {
        std::string received;
        const ProxyOutcome outcome = relay_stream(c.path, c.body, received);
        check(received == c.body, (std::string("the stream reaches the client unchanged: ") + c.what).c_str());
        check(outcome.error.empty() != c.failed, c.what);
    }
}

// IC-D470, IC-D471
void test_chat_revisions_and_copies() {
    const fs::path dir = fresh_dir("infernix-launcher-a-chat-revisions");
    ChatStore store(dir);
    const auto chat = [](const Json& revision) {
        return Json{{"title", "t"}, {"messages", Json::array()}, {"revision", revision}};
    };
    store.put("c", Json{{"title", "t"}, {"messages", Json::array()}});
    const std::string before = read_file(dir / "c.json").value_or("");
    for (const Json& bad : {Json(1.9), Json(1.0), Json(-1), Json(true), Json("1"), Json(18446744073709551615ULL),
                            Json(9223372036854775807LL)}) {
        for (const char* id : {"c", "new"}) {
            bool refused = false;
            try {
                (void)store.put(id, chat(bad));
            } catch (const std::invalid_argument&) { refused = true; }
            check(refused, "IC-D470: a revision that is no whole number from 0 is refused");
        }
    }
    check(read_file(dir / "c.json").value_or("") == before && store.list().size() == 1 &&
              store.list()[0]["revision"] == 1,
          "IC-D470: a refused save leaves the chat and the list as they were, and creates none");
    bool stale = false;
    try {
        (void)store.put("c", chat(0));
    } catch (const ChatConflict&) { stale = true; }
    check(stale, "a save from an older copy is refused");
    check(store.put("c", chat(1))["revision"] == 2, "a save from the stored revision is taken");

    write_text(dir / "hand.json", R"({"messages":[],"revision":1.5})");
    const std::optional<Json> hand = store.get("hand");
    check(hand && (*hand)["revision"] == 0 && store.put("hand", *hand)["revision"] == 1,
          "IC-D470: a stored counter that is none reads as 0, so the chat can still be saved");

    std::error_code ignored;
    fs::copy_file(dir / "c.json", dir / "copy.json", ignored);
    const std::string original = read_file(dir / "c.json").value_or("");
    std::optional<Json> copy   = store.get("copy");
    check(copy && (*copy)["id"] == "copy", "IC-D471: a copied chat has its file's name as its id");
    if (copy) {
        check(store.rename("copy", "other")["id"] == "copy", "IC-D471: ...through a rename");
        copy = store.get("copy");
        check(copy && store.put("copy", *copy)["revision"] == 4, "IC-D471: ...and a save, with a revision of its own");
    }
    check(read_file(dir / "c.json").value_or("") == original, "IC-D471: the original is unchanged");
    fs::remove_all(dir, ignored);
}

// IC-D467
void test_event_log_folder_change() {
    const fs::path dir = fresh_dir("infernix-launcher-a-event-folders");
    std::error_code ignored;
    const auto text = [](const fs::path& folder, const char* name) { return read_file(folder / name).value_or(""); };
    const auto once = [](const std::string& in, const char* what) {
        const std::size_t at = in.find(what);
        return at != std::string::npos && in.find(what, at + 1) == std::string::npos;
    };
    {
        const fs::path first = dir / "first", second = dir / "second";
        write_text(first, "in the way");
        {
            EventLog log(first);
            log.add("info", "launcher", "logged for the first");
            log.add_request_body(Json{{"body", "first request"}});
            log.write_files();
            std::string error;
            check(log.set_dir(second, error), "the folder can change");
            log.add("info", "launcher", "logged for the second");
            log.add_request_body(Json{{"body", "second request"}});
            log.write_files();
            fs::remove(first, ignored);
        } // the last try
        check(once(text(second, EventLog::kEventsFile), "logged for the second") &&
                  text(second, EventLog::kEventsFile).find("logged for the first") == std::string::npos &&
                  text(second, EventLog::kRequestsFile).find("first request") == std::string::npos,
              "IC-D467: what was logged for one folder does not go to the next");
        check(once(text(first, EventLog::kEventsFile), "logged for the first") &&
                  once(text(first, EventLog::kRequestsFile), "first request"),
              "IC-D467: it is written where it was logged once that folder is there");
    }
    {
        const fs::path back = dir / "back", away = dir / "away";
        write_text(back, "in the way");
        {
            EventLog log(back);
            log.add("info", "launcher", "number one");
            log.write_files();
            std::string error;
            check(log.set_dir(away, error), "the folder can change");
            log.add("info", "launcher", "number two");
            fs::remove(back, ignored);
            check(log.set_dir(back, error), "and change back");
            log.add("info", "launcher", "number three");
        }
        const std::string lines = text(back, EventLog::kEventsFile);
        check(once(lines, "number one") && once(lines, "number three") &&
                  lines.find("number one") < lines.find("number three") &&
                  lines.find("number two") == std::string::npos,
              "IC-D467: back in a folder, what waited for it goes first, once");
        check(once(text(away, EventLog::kEventsFile), "number two"), "IC-D467: a line queued at a switch stays with its folder");
    }
    {
        const fs::path never = dir / "never", kept = dir / "kept";
        write_text(never, "in the way");
        {
            EventLog log(never);
            log.add("info", "launcher", "never written");
            std::string error;
            check(log.set_dir(kept, error), "the folder can change");
        }
        check(text(kept, EventLog::kEventsFile).find("are dropped") != std::string::npos &&
                  text(kept, EventLog::kEventsFile).find("never written") == std::string::npos,
              "IC-D467: what can no longer be written is reported as dropped");
    }
    fs::remove_all(dir, ignored);
}

#ifdef _WIN32
// Another program's hold on a file, as long as the object lives or until release().
struct Held {
    HANDLE handle;
    Held(const fs::path& path, DWORD share)
        : handle(CreateFileW(path.c_str(), GENERIC_READ, share, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr)) {
        check(handle != INVALID_HANDLE_VALUE, "the test could not hold a file");
    }
    Held(const Held&)            = delete;
    Held& operator=(const Held&) = delete;
    void release() {
        if (handle != INVALID_HANDLE_VALUE) { CloseHandle(handle); }
        handle = INVALID_HANDLE_VALUE;
    }
    ~Held() { release(); }
};

// IC-D465, IC-D466: a file held without sharing reading, so that it can be replaced but not read.
void test_files_held_at_a_start() {
    const fs::path dir = fresh_dir("infernix-launcher-a-held");
    std::error_code ignored;
    const std::string today = local_day(now_ms());
    {
        const fs::path usage = dir / "usage";
        fs::create_directories(usage, ignored);
        {
            UsageBook book(usage);
            book.add(sample_now());
        }
        const std::string before = read_file(usage / UsageBook::kFile).value_or("");
        {
            Held held(usage / UsageBook::kFile, FILE_SHARE_DELETE);
            UsageBook book(usage);
            check(book.take_save_failure().has_value(), "IC-D465: a ledger that cannot be read is reported");
            book.add(sample_now());
            book.flush_if_due(0);
            book.flush_if_due(0);
            check(!book.take_save_failure().has_value(), "IC-D465: ...once");
            held.release();
            check(read_file(usage / UsageBook::kFile).value_or("") == before, "IC-D465: nothing is written over it");
            book.flush();
        }
        const Json rows = UsageBook(usage).rows(today, today);
        check(rows.size() == 1 && rows[0]["requests"] == 2 && rows[0]["output_tokens"] == 10,
              "IC-D465: the ledger and what was gathered meanwhile are added, once");
    }
    {
        const fs::path settings = dir / "settings";
        const fs::path file     = settings / Store::kMemoryFile;
        {
            Store store(settings);
            store.update_settings([](Settings& s) { s.port = 38111; });
            store.update_settings([](Settings& s) { s.port = 38222; });
        }
        {
            Held held(file, FILE_SHARE_DELETE);
            Store store(settings);
            check(store.settings().port == 38111, "the backup stands in");
            check(store.take_save_failure().has_value(), "IC-D466: a settings file that cannot be read is reported");
            store.update_settings([](Settings& s) { s.scan_depth = 3; });
            held.release();
            store.update_settings([](Settings& s) { s.idle_unload_min = 7; });
            const Settings now = store.settings();
            check(now.port == 38222 && now.scan_depth == 3 && now.idle_unload_min == 7,
                  "IC-D466: the file is taken up, with both changes made meanwhile");
            check(store.take_up() && !store.take_up(), "IC-D466: said once");
        }
        const Settings again = Store(settings).settings();
        check(again.port == 38222 && again.scan_depth == 3 && again.idle_unload_min == 7, "IC-D466: and kept");
    }
    {
        const fs::path alone = dir / "no-backup";
        fs::create_directories(alone, ignored);
        write_text(alone / Store::kMemoryFile,
                   R"({"schema":1,"settings":{"port":38333},"models":{"abc":{"listed":false,"alias":"keep"}}})");
        {
            Held held(alone / Store::kMemoryFile, FILE_SHARE_DELETE);
            Store store(alone);
            StoredModelConfig config;
            config.listed = false;
            store.put_model_config("def", config);
            check(!store.take_up(), "IC-D466: a held file is not taken up");
            check(store.keys_unknown(), "IC-D466: ...nor are its keys known");
            held.release();
            std::this_thread::sleep_for(std::chrono::milliseconds(1100)); // tried once a second
            check(store.take_up(), "IC-D466: a free one is");
            check(!store.keys_unknown(), "IC-D466: ...and that it has no key is known");
        }
        const Store again(alone);
        const std::optional<StoredModelConfig> abc = again.model_config("abc");
        check(again.settings().port == 38333 && abc && abc->alias == "keep" && again.model_config("def").has_value(),
              "IC-D466: without a backup the defaults are not written over the file");
    }
    {
        const fs::path chats = dir / "chats";
        ChatStore(chats).put("c", Json{{"title", "t"}, {"messages", Json::array()}});
        const std::string before = read_file(chats / "c.json").value_or("");
        {
            Held held(chats / "c.json", FILE_SHARE_DELETE);
            ChatStore store(chats);
            int refused = 0;
            try {
                (void)store.put("c", Json{{"messages", Json::array()}, {"revision", 1}});
            } catch (const ChatConflict&) {
            } catch (const std::runtime_error&) { ++refused; }
            try {
                (void)store.get("c");
            } catch (const std::runtime_error&) { ++refused; }
            try {
                (void)store.rename("c", "x");
            } catch (const ChatMissing&) {
            } catch (const std::runtime_error&) { ++refused; }
            check(refused == 3, "a chat that cannot be read is neither missing nor damaged");
        }
        check(read_file(chats / "c.json").value_or("") == before && !fs::exists(chats / "c.json.damaged"),
              "...and stays as it was");
    }
    fs::remove_all(dir, ignored);
}

// IC-D468
void test_event_log_held_segments() {
    const fs::path dir = fresh_dir("infernix-launcher-a-held-segments");
    std::error_code ignored;
    const std::string block(64 << 10, 'y');
    const auto fill = [](const fs::path& active) {
        std::ofstream out(active, std::ios::binary);
        out << "previous active\n" << std::string(EventLog::kEventsLimit - 20, 'x') << '\n';
    };
    for (const int held_index : {1, 3}) {
        const fs::path folder = dir / ("held" + std::to_string(held_index));
        fs::create_directories(folder, ignored);
        const fs::path active = folder / EventLog::kEventsFile;
        const auto segment    = [&](int index) {
            return folder / (std::string(EventLog::kEventsFile) + "." + std::to_string(index));
        };
        const auto older      = [](int index) { return "segment " + std::to_string(index) + "\n"; };
        fill(active);
        for (int i = 1; i <= EventLog::kKeep; ++i) { write_text(segment(i), older(i)); }
        EventLog log(folder);
        Held tail(segment(held_index), FILE_SHARE_READ | FILE_SHARE_WRITE);
        const auto more = [&] { // past the size of the next try
            for (int i = 0; i < 20; ++i) { log.add("info", "launcher", block); }
            log.write_files();
        };
        for (int attempt = 0; attempt < 3; ++attempt) { more(); }
        for (int i = 1; i <= EventLog::kKeep; ++i) {
            check(read_file(segment(i)).value_or("") == older(i),
                  "IC-D468: a rotation that cannot complete keeps every segment");
        }
        tail.release();
        more();
        check(read_file(segment(1)).value_or("").starts_with("previous active\n"),
              "IC-D468: it completes once the segment is free");
        for (int i = 2; i <= EventLog::kKeep; ++i) {
            check(read_file(segment(i)).value_or("") == older(i - 1), "IC-D468: and drops only the oldest");
        }
        check(!fs::exists(segment(EventLog::kKeep + 1), ignored), "IC-D468: no segment beyond those kept");
    }
    {
        // The launcher ended in the middle of a rotation: the next one goes on from the free number.
        const fs::path folder = dir / "ended";
        fs::create_directories(folder, ignored);
        const auto named = [&](const std::string& suffix) { return folder / (std::string(EventLog::kEventsFile) + suffix); };
        fill(named(""));
        write_text(named(".rotating"), "staged\n");
        for (const int i : {1, 2, 3, 5, 6}) { write_text(named("." + std::to_string(i)), "segment " + std::to_string(i) + "\n"); }
        EventLog log(folder);
        log.add("info", "launcher", "past the limit");
        log.write_files();
        check(read_file(named(".1")).value_or("").starts_with("previous active\n") &&
                  read_file(named(".2")).value_or("") == "staged\n" && read_file(named(".3")).value_or("") == "segment 1\n" &&
                  read_file(named(".4")).value_or("") == "segment 2\n" && read_file(named(".5")).value_or("") == "segment 3\n" &&
                  !fs::exists(named(".6"), ignored) && !fs::exists(named(".rotating"), ignored),
              "IC-D468: an interrupted rotation loses no segment that is kept");
    }
    fs::remove_all(dir, ignored);
}
#endif

} // namespace

int main(int argc, char** argv) {
    // The stand-in infernix-serve of test_plan_report_needs_a_finished_run: <artifact> --plan <report>.
    if (argc >= 4 && std::string(argv[2]) == "--plan") {
        const char* mode = std::getenv("LAUNCHER_A_PLAN");
        const std::string kind = mode != nullptr ? mode : "";
        write_text(argv[3], R"({"fits":true})");
        if (kind == "hang") { std::this_thread::sleep_for(std::chrono::seconds(60)); }
        return kind == "exit139" ? 139 : kind == "exit3" ? 3 : 0;
    }
    const infernix::test::OwnTempDirectory own_temp;
    test_plan_report_needs_a_finished_run(argv[0]);
    test_stream_ends_decide_the_exchange();
    test_errors_after_a_load();
    test_a_client_that_leaves_during_the_load();
    test_router_targeted_unload_and_restart();
    test_router_waiting_switch_is_not_the_loading_model();
    test_event_streams();
    test_store_idle_limit();
    test_log_partial_line_settles();
    test_log_follow_rotation();
    test_router_stale_lease_does_not_block_switch();
    test_router_old_instance_release_keeps_idle_clock();
    test_router_unload_during_load_covers_the_late_instance();
    test_router_restart_survives_the_failed_epoch();
    test_router_does_not_admit_a_gone_client();
    test_router_force_of_the_loading_model_keeps_its_waiters();
    test_usage_day_arithmetic();
    test_usage_ledger();
    test_usage_schedule_and_calendar();
    test_activity_eviction_keeps_running_requests();
    test_ram_floor_counts_a_sampled_zero();
    test_load_settings_changed();
    test_names_attached_model();
    test_runnable_command_line_is_for_the_shell();
    test_batch_import_chains_carets_and_provenance();
    test_store_wrong_shape_recovery();
    test_chat_identity_and_damage();
    test_event_log_files();
    test_serve_log_files();
    test_managed_flags_after_flag_shaped_values();
    test_proc_stat_arithmetic();
    test_telemetry_server_baseline();
    test_chat_revisions_and_copies();
    test_event_log_folder_change();
#ifdef _WIN32
    test_files_held_at_a_start();
    test_event_log_held_segments();
#endif
    if (failures != 0) {
        std::cerr << failures << " launcher-a checks failed\n";
        return 1;
    }
    return 0;
}
