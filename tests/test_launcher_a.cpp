// infernix-launcher defect-fix checks (2026-12-16 pass, launcher-a): the usage ledger, the memory file's
// recovery, the event log and server log files, chat identity, managed-flag stripping, /proc/stat arithmetic and
// the telemetry CPU baseline of a restarted server. Complements test_launcher.cpp.

#include "launcher/args.h"
#include "launcher/chats.h"
#include "launcher/event_log.h"
#include "launcher/events.h"
#include "launcher/log_buffer.h"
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
    test_plan_report_needs_a_finished_run(argv[0]);
    test_stream_ends_decide_the_exchange();
    test_router_targeted_unload_and_restart();
    test_event_streams();
    test_store_idle_limit();
    test_log_partial_line_settles();
    test_log_follow_rotation();
    test_router_stale_lease_does_not_block_switch();
    test_router_does_not_admit_a_gone_client();
    test_router_force_of_the_loading_model_keeps_its_waiters();
    test_usage_day_arithmetic();
    test_usage_ledger();
    test_store_wrong_shape_recovery();
    test_chat_identity_and_damage();
    test_event_log_files();
    test_serve_log_files();
    test_managed_flags_after_flag_shaped_values();
    test_proc_stat_arithmetic();
    test_telemetry_server_baseline();
    if (failures != 0) {
        std::cerr << failures << " launcher-a checks failed\n";
        return 1;
    }
    return 0;
}
