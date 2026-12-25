// The launcher as a whole: a Launcher in this process, on a data folder of its own and a free loopback port, driven
// through its HTTP routes as the web UI and coding tools drive it. No infernix-serve runs: the library holds one small
// artifact file, and a stand-in HTTP server plays the infernix-serve the launcher attaches to. Complements
// test_launcher.cpp, which checks the parts one by one.

#include "launcher/http_access.h"
#include "launcher/launcher.h"
#include "launcher/option_support.h"
#include "launcher/util.h"

#include <httplib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace infernix::launcher;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAILED: " << message << "\n";
    }
}

bool wait_until(const std::function<bool()>& done, std::chrono::milliseconds limit = 20s) {
    const auto end = std::chrono::steady_clock::now() + limit;
    while (!done()) {
        if (std::chrono::steady_clock::now() >= end) { return false; }
        std::this_thread::sleep_for(20ms);
    }
    return true;
}

fs::path fresh_dir(const char* name) {
    const fs::path dir = fs::temp_directory_path() / name;
    std::error_code ignored;
    fs::remove_all(dir, ignored);
    fs::create_directories(dir, ignored);
    return dir;
}

int free_port() {
    httplib::Server probe;
    const int port = probe.bind_to_any_port("127.0.0.1");
    probe.stop();
    return port;
}

// The library's one artifact: its id is the bytes 1 to 16, so its key is kKey.
constexpr const char* kKey = "0102030405060708090a0b0c0d0e0f10";

// `first`: the artifact id's first byte; each further byte is one more.
void write_artifact(const fs::path& path, int first = 1) {
    const Json directory = {
        {"components",
         {{"text",
           {{"config",
             {{"architectures", Json::array({"Qwen4ExpForCausalLM"})},
              {"model_type", "qwen4_exp_text"},
              {"hidden_size", 2560},
              {"num_hidden_layers", 48},
              {"vocab_size", 248320},
              {"max_position_embeddings", 262144},
              {"num_experts", 512}}},
            {"proposal", {{"domain", "indexed"}, {"rows", 131072}}}}}}},
        {"objects", Json::array({{{"id", "a"}, {"kind", "tensor"}, {"format", "nvfp4"}, {"bytes", 900}}})},
        {"files", Json::array({{{"path", nullptr}, {"payload_bytes", 1000}}})},
        {"metadata", {{"name", "Service-Test"}}}};
    const std::string text = directory.dump();
    std::string entry(32, '\0');
    std::memcpy(entry.data(), "NINFER\0\x03", 8);
    for (int i = 0; i < 8; ++i) { entry[8 + i] = static_cast<char>((text.size() >> (8 * i)) & 0xFF); }
    for (int i = 0; i < 16; ++i) { entry[16 + i] = static_cast<char>(first + i); }
    entry += text;
    entry.resize((entry.size() + 4095) / 4096 * 4096 + 1000, '\0');
    fs::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary | std::ios::trunc) << entry;
}

struct Answer {
    int status = 0; // 0: no answer
    Json body  = nullptr;
};

// This executable, which plays infernix-serve for a plan (main).
fs::path g_self;

// As infernix-serve's parser: an interval for saving needs a file, and the file a folder. A plan that fits names the
// arguments it was given.
int plan_stand_in(const std::vector<std::string>& arguments) {
    const auto value = [&arguments](const char* flag) {
        const auto at = std::find(arguments.begin(), arguments.end(), flag);
        return at == arguments.end() || at + 1 == arguments.end() ? std::string() : *(at + 1);
    };
    const std::string file = value("--prefix-cache-file");
    if (file.empty() && !value("--prefix-cache-save-mins").empty()) {
        std::cout << "infernix-serve: --prefix-cache-save-mins saves to --prefix-cache-file, which is not set\n";
        return 1;
    }
    std::error_code error;
    if (!file.empty() && !fs::is_directory(utf8_path(file).parent_path(), error)) {
        std::cout << "infernix-serve: --prefix-cache-file " << file << ": the directory does not exist\n";
        return 1;
    }
    std::ofstream(utf8_path(value("--plan")), std::ios::binary | std::ios::trunc)
        << Json{{"fits", true}, {"arguments", arguments}}.dump();
    return 0;
}

// A launcher serving on `data` (its memory file is written with `settings` when there is none yet) until destroyed.
// `server`: the executable it plans with; empty: none, as nothing here starts a server.
class Service {
public:
    Service(const fs::path& data, Json settings, const fs::path& server = {}) {
        write_artifact(data / "models" / "Service-Test.infernix");
        const fs::path memory = data / "infernix-launcher.json";
        if (!fs::exists(memory)) {
            settings["model_dirs"]   = Json::array({path_utf8(data / "models")});
            settings["open_browser"] = false;
            std::ofstream(memory, std::ios::binary) << Json{{"schema", 1}, {"settings", settings}}.dump();
        }
        LauncherOptions options;
        options.data_dir         = data;
        options.host             = "127.0.0.1";
        options.serve_executable = server.empty() ? data / "no-infernix-serve" : server;
        options.open_browser     = false;
        options.version          = "test";
        std::string error;
        for (int attempt = 0; attempt < 5; ++attempt) { // another program may take the port in between
            port_        = free_port();
            options.port = port_;
            launcher_    = std::make_unique<Launcher>(options);
            if (launcher_->bind(error)) { break; }
            launcher_->stop();
            launcher_.reset();
        }
        if (!launcher_) { throw std::runtime_error(error); }
        thread_ = std::thread([this] { (void)launcher_->serve(); });
        if (!wait_until([this] { return get("/health").status == 200; })) {
            stop();
            throw std::runtime_error("the launcher did not answer /health");
        }
    }
    ~Service() { stop(); }
    Service(const Service&)            = delete;
    Service& operator=(const Service&) = delete;

    void stop() {
        if (!launcher_) { return; }
        launcher_->stop();
        if (thread_.joinable()) { thread_.join(); }
        launcher_.reset();
    }

    [[nodiscard]] httplib::Client client() const {
        httplib::Client http("127.0.0.1", port_);
        http.set_read_timeout(30, 0);
        return http;
    }
    Answer get(const std::string& path) const {
        auto http = client();
        return answer(http.Get(path));
    }
    Answer put(const std::string& path, const Json& body) const {
        auto http = client();
        return answer(http.Put(path, body.dump(), "application/json"));
    }
    Answer erase(const std::string& path, const Json& body) const {
        auto http = client();
        return answer(http.Delete(path, body.dump(), "application/json"));
    }
    Answer post(const std::string& path, const Json& body) const {
        auto http = client();
        return answer(http.Post(path, body.dump(), "application/json"));
    }

    // The artifact's route prefix, once the first scan has found it.
    std::string model() const {
        const bool found = wait_until([this] {
            const Answer library = get("/launcher/api/library");
            return library.status == 200 && !library.body["models"].empty();
        });
        if (!found) { throw std::runtime_error("the library scan did not find the artifact"); }
        return std::string("/launcher/api/models/") + kKey;
    }

private:
    static Answer answer(const httplib::Result& result) {
        Answer out;
        if (!result) { return out; }
        out.status = result->status;
        try {
            out.body = Json::parse(result->body);
        } catch (const Json::exception&) {}
        return out;
    }

    std::unique_ptr<Launcher> launcher_;
    std::thread thread_;
    int port_ = 0;
};

// The infernix-serve the launcher attaches to: /health, /metrics (its request rows), /v1/models and a chat route that
// answers at once and adds a row, as infernix-serve does.
class StandIn {
public:
    static constexpr const char* kModel = "outside-model";

    StandIn() {
        // As infernix-serve --cors.
        server_.set_default_headers({{"Access-Control-Allow-Origin", "*"},
                                     {"Access-Control-Expose-Headers", "x-request-id, request-id, retry-after"}});
        server_.Get("/health", [this](const httplib::Request&, httplib::Response& response) {
            const int left = healthy_answers;
            if (left > 0) { healthy_answers = left - 1; }
            response.status = left == 0 ? 503 : 200;
            response.set_content("{}", "application/json");
        });
        server_.Get("/metrics", [this](const httplib::Request&, httplib::Response& response) {
            {
                std::lock_guard lock(mutex_);
                response.set_content(
                    Json{{"live", {{"instance_id", "stand-in"}, {"active", Json::array()}}}, {"requests", rows_}}.dump(),
                    "application/json");
            }
            ++metrics_reads;
        });
        server_.Get("/v1/models", [](const httplib::Request&, httplib::Response& response) {
            response.set_content(Json{{"object", "list"}, {"data", Json::array({Json{{"id", kModel}}})}}.dump(),
                                 "application/json");
        });
        server_.Post("/v1/chat/completions", [this](const httplib::Request& request, httplib::Response& response) {
            const std::string id = request.get_header_value("X-Infernix-Proxy-Id");
            add_row(id.empty() ? Json(nullptr) : Json(id));
            response.set_header("X-Request-Id", "stand-in-1");
            if (request.body.find("\"stream\":true") != std::string::npos) {
                response.set_content("data: {}\n\ndata: [DONE]\n\n", "text/event-stream");
            } else {
                response.set_content(R"({"object":"chat.completion"})", "application/json");
            }
        });
        port_   = server_.bind_to_any_port("127.0.0.1");
        thread_ = std::thread([this] { (void)server_.listen_after_bind(); });
        server_.wait_until_ready();
    }
    ~StandIn() {
        server_.stop();
        thread_.join();
    }
    StandIn(const StandIn&)            = delete;
    StandIn& operator=(const StandIn&) = delete;

    // A finished request with 5 output tokens.
    void add_row(const Json& proxy_id, int prompt_tokens = 10) {
        std::lock_guard lock(mutex_);
        rows_.push_back({{"id", rows_.size() + 1},
                         {"time", static_cast<double>(now_ms()) / 1000.0},
                         {"finish", "stop"},
                         {"prompt_tokens", prompt_tokens},
                         {"output_tokens", 5},
                         {"proxy_id", proxy_id}});
    }
    // Waits until the launcher has taken in a reading made after this call: the next one may have begun before it, the
    // one after that did not, and is done with when a third begins.
    [[nodiscard]] bool read_again() const {
        const int seen = metrics_reads;
        return wait_until([&] { return metrics_reads >= seen + 3; });
    }
    [[nodiscard]] int port() const { return port_; }

    std::atomic<int> healthy_answers{-1}; // this many more /health answers say 200, then 503; negative: all do
    std::atomic<int> metrics_reads{0};

private:
    std::mutex mutex_;
    Json rows_ = Json::array();
    httplib::Server server_;
    std::thread thread_;
    int port_ = 0;
};

// Attaches the launcher to the stand-in and waits until it is ready.
bool attach(const Service& service, const StandIn& server) {
    return service.post("/launcher/api/attach", {{"port", server.port()}}).status == 200 &&
           wait_until([&] { return service.get("/launcher/api/instance").body.value("state", "") == "ready"; });
}

bool holds(const Json& list, const std::string& text) {
    return std::any_of(list.begin(), list.end(), [&](const Json& item) { return item.is_string() && item.get<std::string>() == text; });
}

// IC-D16: with "Keep each model's prefix cache" on, a configuration without a Host tier gets no --prefix-cache-file,
// which infernix-serve refuses beside --host-context-mib 0.
void test_kept_prefix_cache_needs_a_host_tier() {
    for (const char* zero : {"0", "00", "0.0", "0.000"}) {
        check(!saves_prefix_cache({"--host-context-mib", zero}), std::string("no Host tier: --host-context-mib ") + zero);
        check(!saves_prefix_cache({std::string("--host-context-mib=") + zero}), std::string("...in the = form: ") + zero);
    }
    for (const char* size : {"auto", "1", "0.5", "10", "4096", "100"}) {
        check(saves_prefix_cache({"--host-context-mib", size}), std::string("a Host tier: --host-context-mib ") + size);
    }
    check(saves_prefix_cache({}), "the server's default keeps a Host tier");
    check(!saves_prefix_cache({"--no-prefix-reuse"}), "no prefix cache at all");
    check(!saves_prefix_cache({"--causal-scoring"}), "a scoring server has none to save");
    check(saves_prefix_cache({"--host-context-mib", "0", "--host-context-mib", "8192"}) &&
              !saves_prefix_cache({"--host-context-mib", "8192", "--host-context-mib", "0"}),
          "the last occurrence decides, as in infernix-serve");

    const fs::path data = fresh_dir("infernix-launcher-service-prefix-cache");
    {
        Service service(data, {{"persist_prefix_cache", true}});
        const std::string model = service.model();
        const Answer without = service.post(model + "/preview", {{"args", Json::array({"--host-context-mib", "0"})}});
        check(without.status == 200 && !holds(without.body["argv"], "--prefix-cache-file"),
              "IC-D16: the command of a configuration with --host-context-mib 0 names no prefix cache file");
        const auto warned = [](const Answer& answer, const char* text) {
            const Json& warnings = answer.body["warnings"];
            return std::any_of(warnings.begin(), warnings.end(),
                               [text](const Json& warning) { return warning.get<std::string>().starts_with(text); });
        };
        const char* const refused = "--host-context-mib 0 is refused";
        check(warned(without, refused), "...and its preview says that this model refuses it");
        const Answer with = service.post(model + "/preview", {{"args", Json::array({"--host-context-mib", "4096"})}});
        check(with.status == 200 && holds(with.body["argv"], "--prefix-cache-file"),
              "...and that of one with a Host tier does");
        check(!warned(with, refused), "...without that warning");
        const Answer scoring = service.post(model + "/preview",
                                            {{"args", Json::array({"--causal-scoring", "--prefix-cache-save-mins", "30"})}});
        check(scoring.status == 200 && !holds(scoring.body["argv"], "--prefix-cache-file") &&
                  !warned(scoring, "--prefix-cache-save-mins"),
              "a scoring server's command names no prefix cache file, and its preview asks for none");
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// The prefix cache file the launcher keeps for a model is in the preview, in "Will it fit?" and in an exported script as
// it is in the load: without it infernix-serve refuses a configuration that also saves the cache while serving.
void test_every_command_names_the_kept_prefix_cache() {
    const fs::path data = fresh_dir("infernix-launcher-service-kept-everywhere");
    {
        Service service(data, {{"persist_prefix_cache", true}}, g_self);
        const std::string model = service.model();
        const std::string file  = path_utf8(data / "launcher-prefix-cache" / (std::string(kKey) + ".cache"));
        const Json args         = Json::array({"--max-context", "8192", "--prefix-cache-save-mins", "30"});
        const Answer plan       = service.post(model + "/plan", {{"args", args}});
        check(plan.status == 200 && plan.body["error"].is_null() && plan.body["fits"] == true,
              "the plan takes what the load takes, got " + plan.body.dump());
        check(plan.status == 200 && plan.body["report"].is_object() && holds(plan.body["report"]["arguments"], file),
              "...with the file the load would name");
        const Answer preview = service.post(model + "/preview", {{"args", args}});
        check(preview.status == 200 && holds(preview.body["argv"], file), "the preview names it");
        check(service.put(model + "/config", {{"args", args}}).status == 200, "the configuration is saved");
        for (const char* shell : {"cmd", "sh"}) {
            const Answer script    = service.get(model + "/script?shell=" + shell);
            const std::string text = script.status == 200 ? script.body.value("text", "") : std::string();
            check(text.find("--prefix-cache-file") != std::string::npos && text.find(file) != std::string::npos,
                  std::string("the script names it (") + shell + "), got " + text);
            // Read back it is another configuration's: that one gets a file of its own.
            const Answer read = service.post("/launcher/api/scripts/import", {{"text", text}, {"file_name", std::string("export.") + (*shell == 's' ? "sh" : "bat")}});
            check(read.status == 200 && read.body["commands"].size() == 1 && read.body["commands"][0]["args"] == args,
                  "an exported script read back keeps the first configuration's cache file: " + read.body.dump());
        }
        check(service.get(model + "/config").body["args"] == args, "the configuration itself does not take it in");
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// `--flag=value`, which the form reads and infernix-serve refuses as an unknown argument, is two arguments wherever
// parameters enter the launcher, and in a configuration an earlier launcher saved as it was typed.
void test_equals_forms_reach_the_server_as_two_arguments() {
    const fs::path data = fresh_dir("infernix-launcher-service-equals");
    const Json typed    = Json::array({"--max-context=65536", "--kv-dtype=int8"});
    const Json passed   = Json::array({"--max-context", "65536", "--kv-dtype", "int8"});
    const auto starts   = [&passed](const Json& arguments, std::size_t at) {
        return arguments.is_array() && arguments.size() >= at + passed.size() &&
               std::equal(passed.begin(), passed.end(), arguments.begin() + static_cast<std::ptrdiff_t>(at));
    };
    {
        Service service(data, Json::object(), g_self);
        const std::string model = service.model();
        const Answer plan       = service.post(model + "/plan", {{"args", typed}});
        check(plan.status == 200 && plan.body["report"].is_object() && starts(plan.body["report"]["arguments"], 1),
              "the plan passes two arguments, got " + plan.body.dump());
        const Answer preview = service.post(model + "/preview", {{"args", typed}});
        check(preview.status == 200 && starts(preview.body["argv"], 2), "so does the preview");
        const Answer saved = service.put(model + "/config", {{"args", typed}});
        check(saved.status == 200 && saved.body["args"] == passed, "they are saved so, got " + saved.body.dump());
        const Answer script = service.post("/launcher/api/scripts/import",
                                           {{"file_name", "run.sh"}, {"text", "infernix-serve model.infernix --max-context=65536 --kv-dtype=int8\n"}});
        check(script.status == 200 && !script.body["commands"].empty() && script.body["commands"][0]["args"] == passed,
              "and read so from a script, got " + script.body.dump());
    }
    {
        // As an earlier launcher saved it.
        const fs::path memory = data / "infernix-launcher.json";
        std::string text;
        {
            std::ifstream in(memory, std::ios::binary);
            text = Json::parse(in).dump();
        }
        const std::string split = passed.dump();
        const std::size_t at    = text.find(split);
        check(at != std::string::npos, "the saved parameters are in the memory file");
        if (at != std::string::npos) {
            text.replace(at, split.size(), typed.dump());
            std::ofstream(memory, std::ios::binary | std::ios::trunc) << text;
            Service service(data, Json::object(), g_self);
            check(service.get(service.model() + "/config").body["args"] == passed, "a configuration saved with the = form launches with two arguments");
        }
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// IC-D20: a suggestion of the "did not fit" banner is saved as its change, on the configuration's parameters as they are
// when it is applied: a second one, and an edit saved in between, undo nothing.
void test_changes_keep_the_other_parameters() {
    const fs::path data = fresh_dir("infernix-launcher-service-changes");
    {
        Service service(data, Json::object());
        const std::string config = service.model() + "/config";
        const Json failed = Json::array({"--max-context", "262144", "--max-concurrency", "2"});
        check(service.put(config, {{"args", failed}}).status == 200, "the configuration is saved");
        const auto change = [](const char* flag, const char* value) {
            return Json{{"changes", Json::array({Json{{"flag", flag}, {"value", value}}})}};
        };
        check(service.put(config, change("--max-context", "131072")).status == 200, "the first suggestion is applied");
        Json edited = service.get(config).body["args"];
        edited.push_back("--pending-timeout-ms");
        edited.push_back("5000");
        check(service.put(config, {{"args", edited}}).status == 200, "an edit is saved");
        check(service.put(config, change("--kv-dtype", "int8")).status == 200, "the second suggestion is applied");
        const Json expected = Json::array({"--max-context", "131072", "--max-concurrency", "2", "--pending-timeout-ms",
                                           "5000", "--kv-dtype", "int8"});
        const Json saved = service.get(config).body["args"];
        check(saved == expected, "IC-D20: both suggestions and the edit hold, got " + saved.dump());
        for (const Json& bad : {Json("x"), Json::array({"--kv-dtype"}), Json::array({Json{{"flag", "kv"}, {"value", "1"}}}),
                                Json::array({Json{{"flag", "--kv-dtype"}}}),
                                Json::array({Json{{"flag", "--kv-dtype=int8"}, {"value", "1"}}})}) {
            check(service.put(config, {{"changes", bad}}).status == 400, "refused: changes " + bad.dump());
        }
        check(service.get(config).body["args"] == expected, "...and nothing was saved of them");
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// IC-D21: a new configuration without a source is made from the artifact's computed defaults, not from its Default
// configuration, which is a source of its own.
void test_new_configuration_from_the_defaults() {
    const fs::path data = fresh_dir("infernix-launcher-service-new-config");
    {
        Service service(data, Json::object());
        const std::string model = service.model();
        const Json env          = Json::array({Json{{"name", "INFERNIX_X"}, {"value", "1"}}});
        const Json edited       = Json::array({"--max-context", "32768"});
        check(service.put(model + "/config", {{"args", edited}, {"env", env}, {"idle_unload_min", 5}}).status == 200,
              "the Default configuration is edited");
        const Answer fresh = service.post(model + "/configs", {{"name", "From the defaults"}});
        check(fresh.status == 200 && fresh.body["args"] == fresh.body["default_args"] && fresh.body["args"] != edited,
              "IC-D21: its parameters are the artifact's defaults, got " + fresh.body.dump());
        check(fresh.status == 200 && fresh.body["env"].empty() && fresh.body["idle_unload_min"].is_null(),
              "...with no environment and no idle limit of its own");
        const Answer copy = service.post(model + "/configs", {{"name", "Of Default"}, {"from", kKey}});
        check(copy.status == 200 && copy.body["args"] == edited && copy.body["env"] == env && copy.body["idle_unload_min"] == 5,
              "a copy of the Default configuration takes what it was edited to");
        // An imported script's own parameters and environment, and nothing of the Default configuration.
        const Json imported = Json::array({"--max-context", "65536"});
        const Answer script = service.post(model + "/configs", {{"name", "Imported"}, {"args", imported}, {"env", Json::array()}});
        check(script.status == 200 && script.body["args"] == imported && script.body["env"].empty() &&
                  script.body["idle_unload_min"].is_null(),
              "a configuration made from given parameters inherits nothing");
        check(service.post(model + "/configs", {{"name", "Gone"}, {"from", std::string(kKey) + "@00000000"}}).status == 400,
              "a source that does not exist is refused");
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// IC-D48: while a model loads, the dashboard is not told of a switch to that same model.
void test_a_load_is_not_a_pending_switch() {
    const fs::path data = fresh_dir("infernix-launcher-service-loading");
    {
        StandIn server;
        server.healthy_answers = 1; // the attach's first look; then it is not ready until told so
        Service service(data, Json::object());
        check(service.post("/launcher/api/attach", {{"port", server.port()}}).status == 200, "the attach is accepted");
        Json reported  = nullptr;
        const auto see = [&] {
            const Json instance = service.get("/launcher/api/instance").body;
            if (!instance.value("pending_model", Json(nullptr)).is_null()) { reported = instance["pending_model"]; }
            return instance.value("state", "");
        };
        check(wait_until([&] { return see() == "starting"; }), "it is starting");
        for (int i = 0; i < 5; ++i) { check(see() == "starting", "it stays so until the server is ready"); }
        server.healthy_answers = -1;
        check(wait_until([&] { return see() == "ready"; }), "it is ready");
        check(reported.is_null(), "IC-D48: no switch is pending while the only model loads, got " + reported.dump());
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// The requests and prompt tokens in Usage, and the client of each of its rows.
Json counted(const Service& service) {
    Json total      = {{"requests", 0}, {"prompt_tokens", 0}, {"clients", Json::array()}};
    const Json rows = service.get("/launcher/api/usage").body["rows"];
    for (const Json& row : rows) {
        total["requests"]      = total["requests"].get<int>() + row["requests"].get<int>();
        total["prompt_tokens"] = total["prompt_tokens"].get<int>() + row["prompt_tokens"].get<int>();
        total["clients"].push_back(row["client"]);
    }
    return total;
}

// IC-D22: of an attached server's requests, Usage counts those the launcher sent it, once: not those it served before
// the attach (also not again after a restart of the launcher), nor those that reach it directly.
void test_usage_of_an_attached_server() {
    const fs::path data = fresh_dir("infernix-launcher-service-usage");
    {
        StandIn server;
        server.add_row(nullptr);
        server.add_row("launcher-1"); // an earlier launcher session's, whose ids started at 1 as well
        server.add_row("launcher-2");
        {
            Service service(data, Json::object());
            check(service.post("/launcher/api/attach", {{"port", server.port()}, {"take_control", true}}).status == 400,
                  "health and metrics alone do not confer process control");
            check(attach(service, server) && server.read_again(), "the launcher attaches and reads the server's rows");
            check(counted(service)["requests"] == 0, "IC-D22: requests served before the attach are not counted, got " +
                                                         counted(service).dump());
            const Json chat = {{"model", StandIn::kModel}, {"messages", Json::array()}};
            check(service.post("/v1/chat/completions", chat).status == 200, "a request through the launcher is served");
            check(service.post("/v1/chat/completions", chat).status == 200, "...and a second");
            server.add_row(nullptr);     // one that went to the server directly
            server.add_row("launcher-9"); // and one of another launcher
            check(server.read_again(), "the rows are read");
            const Json after = counted(service);
            check(after["requests"] == 2 && after["prompt_tokens"] == 20, "the launcher's own requests count once each, got " + after.dump());
            check(after["clients"] == Json::array({"127.0.0.1"}), "...for the client that sent them");
        }
        Service again(data, Json::object());
        check(attach(again, server) && server.read_again(), "a new launcher attaches to the same server");
        check(counted(again)["requests"] == 2, "IC-D22: nothing is counted a second time, got " + counted(again).dump());
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// IC-D22: a request that waits for the attach takes its id before the first reading, which can hold an earlier
// session's row with the same id: that row is not taken for the request.
void test_usage_of_a_request_that_waited_for_the_attach() {
    const fs::path data = fresh_dir("infernix-launcher-service-usage-early");
    {
        StandIn server;
        server.add_row("launcher-1", 1000);
        std::this_thread::sleep_for(20ms);
        server.healthy_answers = 1;
        Service service(data, Json::object());
        check(service.post("/launcher/api/attach", {{"port", server.port()}}).status == 200, "the attach is accepted");
        check(wait_until([&] { return service.get("/launcher/api/instance").body.value("state", "") == "starting"; }),
              "it is starting");
        int status = 0;
        std::thread early([&] {
            status = service.post("/v1/chat/completions", {{"model", StandIn::kModel}, {"messages", Json::array()}}).status;
        });
        const bool waits = wait_until([&] { return service.get("/launcher/api/instance").body.value("waiting", 0) == 1; });
        server.healthy_answers = -1;
        early.join();
        check(waits && status == 200, "a request waits for the attach and is served");
        check(server.read_again(), "the rows are read");
        const Json after = counted(service);
        check(after["requests"] == 1 && after["prompt_tokens"] == 10,
              "IC-D22: the request counts, the earlier session's row with its id does not, got " + after.dump());
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// IC-D51: an answer relayed from an attached server that runs with --cors carries the launcher's CORS headers, once, and
// none when the launcher's CORS setting is off.
void test_relayed_answers_have_one_cors_origin() {
    for (const bool cors : {true, false}) {
        const fs::path data = fresh_dir("infernix-launcher-service-cors");
        {
            StandIn server;
            Service service(data, {{"cors", cors}});
            check(attach(service, server), "the launcher attaches");
            for (const bool stream : {false, true}) {
                const Json chat = {{"model", StandIn::kModel}, {"messages", Json::array()}, {"stream", stream}};
                httplib::Client http = service.client();
                const auto answer    = http.Post("/v1/chat/completions", chat.dump(), "application/json");
                const std::string what = std::string(stream ? "a stream" : "a JSON answer") + (cors ? ", CORS on" : ", CORS off");
                check(answer && answer->status == 200 && answer->get_header_value("X-Request-Id") == "stand-in-1",
                      what + ": relayed with the server's own headers");
                const std::size_t origins = answer ? answer->get_header_value_count("Access-Control-Allow-Origin") : 99;
                check(origins == (cors ? 1U : 0U),
                      "IC-D51: " + what + ": Access-Control-Allow-Origin sent " + std::to_string(origins) + " times");
            }
        }
        std::error_code ignored;
        fs::remove_all(data, ignored);
    }
}

// IC-D52: "Restore defaults" restores the listing too, as its dialog says, and a hidden configuration is not shown as
// one with the defaults.
void test_restore_defaults_lists_again() {
    const fs::path data = fresh_dir("infernix-launcher-service-restore");
    {
        Service service(data, Json::object());
        const std::string model = service.model();
        const Answer hidden     = service.put(model + "/config", {{"listed", false}});
        check(hidden.status == 200 && hidden.body["listed"] == false && hidden.body["customized"] == true,
              "a hidden Default configuration differs from the defaults");
        const Answer idle = service.put(model + "/config", {{"listed", true}, {"idle_unload_min", 5}});
        check(idle.status == 200 && idle.body["customized"] == true, "...and so does one with an idle limit of its own");
        (void)service.put(model + "/config", {{"listed", false}});
        const Answer restored = service.post(model + "/config/reset", Json::object());
        check(restored.status == 200 && restored.body["listed"] == true && restored.body["idle_unload_min"].is_null() &&
                  restored.body["customized"] == false,
              "IC-D52: restored to the defaults it is listed again, got " + restored.body.dump());

        const Answer named = service.post(model + "/configs", {{"name", "Second"}});
        check(named.status == 200, "a named configuration is created");
        if (named.status == 200) {
            const std::string path = "/launcher/api/models/" + named.body["id"].get<std::string>() + "/config";
            (void)service.put(path, {{"listed", false}});
            const Answer again = service.post(path + "/reset", Json::object());
            check(again.status == 200 && again.body["listed"] == true && again.body["name"] == "Second" &&
                      again.body["alias"] == named.body["alias"],
                  "IC-D52: a named one too; it keeps its name and model id");
        }
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// IC-D47: "Manage from other computers" does what the page says of a restart: turned on, it opens nothing until the
// launcher starts again; turned off, it closes at once and asks for no restart.
void test_remote_management_opens_with_a_restart() {
    check(!remote_admin_open(true, false), "IC-D47: turned on while the launcher runs, it stays closed");
    check(!remote_admin_open(false, true), "turned off, it is closed at once");
    check(remote_admin_open(true, true) && !remote_admin_open(false, false), "otherwise it is what it was at the start");
    check(remote_admin_needs_restart(true, false) && !remote_admin_needs_restart(false, true) &&
              !remote_admin_needs_restart(true, true) && !remote_admin_needs_restart(false, false),
          "only turning it on waits for a restart");

    const fs::path data = fresh_dir("infernix-launcher-service-remote");
    const auto asks     = [](const Service& service, bool on) {
        check(service.put("/launcher/api/settings", {{"allow_remote_admin", on}}).status == 200, "the setting is saved");
        return service.get("/launcher/api/state").body["restart_required"] == true;
    };
    {
        Service service(data, Json::object()); // off at the start
        check(asks(service, true), "turning it on asks for a restart");
        check(!asks(service, false), "turning it off again does not");
        check(asks(service, true), "it is left on");
    }
    {
        Service service(data, Json::object()); // on at the start
        check(service.get("/launcher/api/state").body["restart_required"] == false, "after the restart nothing is left to apply");
        check(!asks(service, false), "IC-D47: turning it off applies at once, so no restart is asked for");
        check(asks(service, true), "...and turning it on again waits for a restart, as it does whenever it is turned on");
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// IC-D299, D301: what another web page may do to the launcher on this computer. An image or a link of such a page sends a
// GET without an Origin; browsers name its source in Sec-Fetch-Site. The folder picker opens the path it is given, a
// network folder too, so it answers POST alone, which always carries the Origin.
void test_other_pages_reach_no_management_route() {
    const fs::path data = fresh_dir("infernix-launcher-service-pages");
    {
        Service service(data, Json::object());
        const auto status = [&service](const char* path, const httplib::Headers& headers) {
            auto http         = service.client();
            const auto result = http.Get(path, headers);
            return result ? result->status : -1;
        };
        const char* const state = "/launcher/api/state";
        check(status(state, {{"Sec-Fetch-Site", "cross-site"}}) == 403, "IC-D299: another site's image or link is refused");
        check(status(state, {{"Sec-Fetch-Site", "same-site"}}) == 403, "...and that of a page on another local port");
        check(status(state, {{"Sec-Fetch-Site", "same-origin"}}) == 200, "the launcher's own page is answered");
        check(status(state, {{"Sec-Fetch-Site", "none"}}) == 200, "...and an address typed into the browser");
        check(status(state, {}) == 200, "...and a program that is no browser");
        check(status("/launcher/api/session", {{"Sec-Fetch-Site", "cross-site"}}) == 403, "the sign-in route too refuses other sites");

        const std::string folder = path_utf8(data / "models");
        check(status(("/launcher/api/fs?path=" + httplib::encode_uri_component(folder)).c_str(), {}) == 404,
              "IC-D299: no GET opens a folder");
        const Answer listed = service.post("/launcher/api/fs", {{"path", folder}, {"files", true}});
        check(listed.status == 200 && listed.body["entries"].size() == 1 && listed.body["entries"][0].value("kind", "") == "file",
              "the folder picker lists by POST: " + std::to_string(listed.status));
        auto http          = service.client();
        const auto foreign = http.Post("/launcher/api/fs", {{"Origin", "http://evil.example"}}, "{}", "text/plain");
        check(foreign && foreign->status == 403, "...and refuses another page's POST");

        http.set_decompress(false);
        const auto page = http.Get("/");
        check(page && page->status == 200 && page->get_header_value("Content-Security-Policy") == "frame-ancestors 'none'" &&
                  page->get_header_value("X-Frame-Options") == "DENY",
              "IC-D301: no other page may show the launcher in a frame");
        check(page && page->get_header_value("X-DNS-Prefetch-Control") == "off", "IC-D319: a link's host is looked up at the click only");
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// IC-D302: with no key at all, "Manage from other computers" answers everybody. Revoking the last key must not open the
// launcher that way: the setting is turned off with it.
void test_revoking_the_last_key_closes_remote_management() {
    const fs::path data = fresh_dir("infernix-launcher-service-last-key");
    {
        Service service(data, {{"allow_remote_admin", true}});
        const auto create = [&service](const char* name, const char* scope) {
            const Answer made = service.post("/launcher/api/keys", {{"name", name}, {"scope", scope}});
            check(made.status == 200, "a key is created");
            return made.body["key"].value("id", "");
        };
        const auto revoke = [&service](const std::string& id) {
            auto http         = service.client();
            const auto result = http.Delete("/launcher/api/keys/" + id);
            Answer out;
            if (result) { out.status = result->status, out.body = Json::parse(result->body, nullptr, false); }
            return out;
        };
        const auto remote = [&service] { return service.get("/launcher/api/settings").body.value("allow_remote_admin", false); };
        check(remote(), "remote management is on, as it was saved");
        const std::string phone = create("Phone", "admin"), tool = create("Tool", "api");
        const Answer first = revoke(phone);
        check(first.status == 200 && first.body["remote_admin_closed"] == false && remote(),
              "another key is left, so other computers still need an admin key: the setting stays");
        const Answer last = revoke(tool);
        check(last.status == 200 && last.body["remote_admin_closed"] == true && !remote(),
              "IC-D302: the last key's revocation turns remote management off");
        check(service.put("/launcher/api/settings", {{"allow_remote_admin", true}}).status == 200 && remote(),
              "it can be turned on again without a key, which is then the owner's own choice");
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// A body sent as a web form, which `curl -d` does unless told otherwise, is read up to 8 KiB: a longer one is refused for its
// content type, in the form the route's clients read. As JSON it reaches the route, and so does a short form.
void test_a_long_form_body_names_the_content_type() {
    const fs::path data = fresh_dir("infernix-launcher-service-form");
    {
        Service service(data, Json::object());
        const auto post = [&service](const char* path, std::size_t size, const char* type) {
            auto http         = service.client();
            const auto result = http.Post(path, std::string(size, 'x'), type);
            Answer out;
            if (!result) { return out; }
            out.status = result->status;
            out.body   = Json::parse(result->body, nullptr, false); // an empty body: discarded, no object
            return out;
        };
        const char* const form = "application/x-www-form-urlencoded";
        const auto names_type  = [](const Answer& answer) {
            return answer.status == 415 && answer.body.is_object() &&
                   answer.body["error"].value("message", "").find("Content-Type: application/json") != std::string::npos;
        };
        const Answer chat = post("/v1/chat/completions", 9000, form);
        check(names_type(chat) && chat.body["error"].value("code", "") == "unsupported_content_type" &&
                  chat.body["error"].value("type", "") == "invalid_request_error",
              "a long chat body sent as a form: " + std::to_string(chat.status));
        const Answer messages = post("/v1/messages", 9000, "application/x-www-form-urlencoded; charset=UTF-8");
        check(names_type(messages) && messages.body.value("type", "") == "error", "...and on the Anthropic route");
        const Answer managed = post("/launcher/api/unload", 9000, form);
        check(names_type(managed), "...and on the management API");
        for (const auto& [size, type] : {std::pair{9000, "application/json"}, std::pair{100, form}}) {
            const Answer read = post("/v1/chat/completions", static_cast<std::size_t>(size), type);
            check(read.status == 400 && read.body.is_object() && read.body["error"].value("code", "") == "invalid_json",
                  "a body the launcher reads reaches the route: " + std::to_string(read.status));
        }
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// Two configurations never share a model id: a rename to a name that gives another's id gets one of its own, as a new
// configuration does.
void test_a_rename_keeps_model_ids_apart() {
    const fs::path data = fresh_dir("infernix-launcher-service-rename");
    {
        Service service(data, Json::object());
        const std::string model = service.model();
        const Answer first      = service.post(model + "/configs", {{"name", "Long context"}});
        const Answer second     = service.post(model + "/configs", {{"name", "Second"}});
        check(first.status == 200 && second.status == 200, "two named configurations are created");
        const std::string path = "/launcher/api/models/" + second.body.value("id", "") + "/config";
        const Answer free      = service.put(path, {{"name", "Third"}});
        check(free.status == 200 && free.body["alias"] == "Service-Test-third",
              "a rename changes the derived model id, got " + free.body.dump());
        const Answer taken = service.put(path, {{"name", "long-context"}});
        check(taken.status == 200 && taken.body["name"] == "long-context" && taken.body["alias"] != first.body["alias"],
              "...to one no other configuration has, got " + taken.body.dump());
        const Json listed = service.get("/v1/models").body["data"];
        std::vector<std::string> ids;
        for (const Json& entry : listed) { ids.push_back(entry["id"]); }
        std::sort(ids.begin(), ids.end());
        check(ids.size() == 3 && std::adjacent_find(ids.begin(), ids.end()) == ids.end(), "/v1/models lists three ids, got " + listed.dump());
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// The answer to a deletion or a conversion is the library without the file, not the one of before the next scan.
void test_answers_show_the_library_as_it_is_now() {
    const fs::path data = fresh_dir("infernix-launcher-service-delete");
    const fs::path cut  = data / "models" / "cut";
    fs::create_directories(cut);
    const Json config = {{"format", "ablate-direction-v2"}, {"direction_dtype", "float32"},      {"direction_dim", 4},
                         {"direction_layout", "shared"},    {"direction_file", "direction.f32"}, {"default_alpha", 0.0},
                         {"alpha_attn_per_layer", {{"1", 1.5}}}, {"generation", {{"source", "test prompts"}, {"notes", "n"}}}};
    std::ofstream(cut / "sidecar.json", std::ios::binary) << config.dump();
    const float direction[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    std::ofstream(cut / "direction.f32", std::ios::binary).write(reinterpret_cast<const char*>(direction), sizeof(direction));
    {
        Service service(data, Json::object());
        const std::string model = service.model();
        // The configuration names the old file with forward slashes and another case, as a script may.
        std::string spelled = path_utf8(cut / "sidecar.json");
        std::replace(spelled.begin(), spelled.end(), '\\', '/');
#ifdef _WIN32
        spelled = lower(spelled);
#endif
        check(service.put(model + "/config", {{"args", Json::array({"--ablate", spelled})}}).status == 200, "the configuration is saved");
        const Json old = service.get("/launcher/api/library").body["old_sidecars"];
        check(old.size() == 1, "the old sidecar is listed, got " + old.dump());
        if (old.size() == 1) {
            const Answer done = service.post("/launcher/api/old-sidecars/" + old[0]["key"].get<std::string>() + "/convert", Json::object());
            check(done.status == 200 && done.body["library"]["old_sidecars"].empty(), "it is converted and no longer listed, got " + done.body.dump().substr(0, 400));
            check(done.status == 200 && done.body["configs"] == 1 &&
                      service.get(model + "/config").body["args"] == Json::array({"--ablate", done.body["target"]}),
                  "the configuration that spelled its path differently names the new file");
        }
        const Answer gone = service.erase(model + "/files", {{"confirm", "Service-Test.infernix"}});
        check(gone.status == 200 && gone.body["models"].empty() && gone.body["freed_bytes"].get<std::uint64_t>() > 0,
              "the answer to a deletion does not list the model, got " + gone.body.dump().substr(0, 400));
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// IC-D207, IC-D246: what the launcher made for a configuration or a model goes with it: its kept prefix cache, and the
// load-time estimates beside the artifact's expert state. Another configuration's cache and other files stay.
void test_deleting_removes_the_launchers_own_files() {
    const fs::path data   = fresh_dir("infernix-launcher-service-caches");
    const fs::path caches = data / "launcher-prefix-cache";
    const fs::path models = data / "models";
    fs::create_directories(caches);
    const auto put    = [](const fs::path& path) { std::ofstream(path, std::ios::binary) << "x"; };
    const auto exists = [](const fs::path& path) { return fs::exists(path); };
    {
        Service service(data, Json::object());
        const std::string model = service.model();
        const Answer named      = service.post(model + "/configs", {{"name", "Second"}});
        check(named.status == 200, "a named configuration is created");
        std::string id = named.body.value("id", "");
        const std::string path = "/launcher/api/models/" + id + "/config";
        std::replace(id.begin(), id.end(), '@', '-');
        const fs::path default_cache = caches / (std::string(kKey) + ".cache");
        const fs::path named_cache   = caches / (id + ".cache");
        const fs::path other_cache   = caches / "ffffffffffffffffffffffffffffffff.cache";
        for (const fs::path& file : {default_cache, named_cache, other_cache}) { put(file); }
        check(service.erase(path, Json::object()).status == 200, "the named configuration is deleted");
        check(!exists(named_cache), "IC-D207: a deleted configuration leaves its prefix cache");
        check(exists(default_cache) && exists(other_cache), "IC-D207: ...and takes no other one");

        const std::vector<fs::path> sidecars = {models / "Service-Test.infernix.expert-state.cpu-rates",
                                                models / "Service-Test.infernix.expert-state.cpu-rates-decode"};
        for (const fs::path& file : sidecars) { put(file); }
        put(models / "notes.cpu-rates");
        const Answer gone = service.erase(model + "/files", {{"confirm", "Service-Test.infernix"}});
        check(gone.status == 200, "the model is deleted, got " + gone.body.dump().substr(0, 300));
        check(!exists(default_cache), "IC-D207: a deleted model leaves its prefix cache");
        check(exists(other_cache), "IC-D207: ...and takes no other one");
        check(!exists(sidecars[0]) && !exists(sidecars[1]), "IC-D246: a deleted model leaves its .cpu-rates files");
        check(exists(models / "notes.cpu-rates"), "IC-D246: ...and takes no other file");
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// IC-D201: load at start waits for a model whose folder comes late (an external or network drive), and meanwhile
// does not load another one in its place.
void test_load_at_start_waits_for_a_late_folder() {
    const fs::path data = fresh_dir("infernix-launcher-service-late");
    const fs::path late = data / "late";
    const auto memory   = [&](const Json& extra, const std::vector<fs::path>& folders) {
        Json dirs = Json::array();
        for (const fs::path& folder : folders) { dirs.push_back(path_utf8(folder)); }
        Json settings = {{"model_dirs", dirs}, {"open_browser", false}, {"autoload", true}, {"default_model", kKey}};
        Json file     = {{"schema", 1}, {"settings", settings}};
        file.update(extra);
        std::ofstream(data / "infernix-launcher.json", std::ios::binary | std::ios::trunc) << file.dump();
    };
    const auto tried = [](const Service& service) {
        const Answer log = service.get("/launcher/api/eventlog?limit=100");
        for (const Json& record : log.body["lines"]) {
            if (record["message"].get<std::string>().find("Service-Test was not loaded") == 0) { return true; }
        }
        return false;
    };
    const auto scanned = [](const Service& service) {
        return wait_until([&] { return !service.get("/launcher/api/library").body.value("scanned_at", Json()).is_null(); });
    };
    memory(Json::object(), {late});
    {
        Service service(data, Json::object());
        check(scanned(service), "the first scan runs without the folder");
        std::this_thread::sleep_for(500ms);
        write_artifact(late / "Service-Test.infernix");
        check(service.post("/launcher/api/library/rescan", Json::object()).status == 200, "the folder is scanned again");
        check(wait_until([&] { return tried(service); }, 10s), "IC-D201: the model that came late is not loaded at start");
    }
    // The default model is still missing: the last one, which is there, is not loaded in its place while the wait lasts.
    memory({{"last_model", kKey}}, {data / "models", late});
    fs::remove_all(late);
    {
        std::string text;
        {
            std::ifstream in(data / "infernix-launcher.json", std::ios::binary);
            text.assign(std::istreambuf_iterator<char>(in), {});
        }
        Json file                        = Json::parse(text);
        file["settings"]["default_model"] = "ffffffffffffffffffffffffffffffff";
        std::ofstream(data / "infernix-launcher.json", std::ios::binary | std::ios::trunc) << file.dump();
        Service service(data, Json::object());
        check(scanned(service), "the library is scanned");
        std::this_thread::sleep_for(2s);
        check(!tried(service), "IC-D201: another model is loaded while the default model's folder is awaited");
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// IC-D206: an update or a new conversion gives the model at a path a new id; its settings, autoload and routes move there.
void test_settings_follow_a_new_artifact_id() {
    const fs::path data = fresh_dir("infernix-launcher-service-new-id");
    const fs::path file = data / "own" / "Service-Test.infernix";
    write_artifact(file);
    std::ofstream(data / "infernix-launcher.json", std::ios::binary)
        << Json{{"schema", 1}, {"settings", {{"model_dirs", Json::array({path_utf8(data / "own")})}, {"open_browser", false}}}}.dump();
    const std::string next = "303132333435363738393a3b3c3d3e3f";
    const Json args        = Json::array({"--max-context", "4096"});
    {
        Service service(data, Json::object());
        const std::string model = service.model();
        check(service.put(model + "/config", {{"args", args}, {"alias", "mine"}}).status == 200, "settings are saved");
        const Answer named = service.post(model + "/configs", {{"name", "Second"}});
        check(named.status == 200, "a named configuration is made");
        const std::string id = named.body.value("id", "");
        check(service.put("/launcher/api/settings",
                          {{"default_model", kKey}, {"model_routes", Json::array({{{"pattern", "gpt-*"}, {"target", id}}})}})
                      .status == 200,
              "the default model and a route name it");
    }
    // Replaced while the launcher was not running.
    write_artifact(file, 0x30);
    {
        Service service(data, Json::object());
        const std::string moved = "/launcher/api/models/" + next;
        check(wait_until([&] { return service.get(moved + "/config").status == 200; }, 10s), "the new artifact is scanned");
        const Json config = service.get(moved + "/config").body;
        check(config["args"] == args && config["alias"] == "mine", "IC-D206: a new id loses the settings, got " + config.dump());
        const Json settings = service.get("/launcher/api/settings").body;
        check(settings["default_model"] == next, "IC-D206: ...and the default model, got " + settings["default_model"].dump());
        check(settings["model_routes"].size() == 1 &&
                  settings["model_routes"][0]["target"].get<std::string>().starts_with(next + "@"),
              "IC-D206: ...and the routes, got " + settings["model_routes"].dump());
        const Json library = service.get("/launcher/api/library").body;
        check(library["models"].size() == 1 && library["models"][0]["configs"].size() == 2,
              "IC-D206: ...and the named configurations, got " + library.dump().substr(0, 600));
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// Routes infernix-serve does not have are not the launcher's either: a request there must not load a model for a 404.
// And /health names no model once none is loaded.
void test_public_routes_follow_the_server() {
    const fs::path data = fresh_dir("infernix-launcher-service-routes");
    {
        StandIn server;
        Service service(data, Json::object());
        (void)service.model();
        const Answer legacy = service.post("/v1/completions", {{"model", "Service-Test"}, {"prompt", "x"}});
        check(legacy.status == 404 && service.get("/launcher/api/activity").body["recent"].empty(),
              "legacy completions are not found, without a load: " + std::to_string(legacy.status));
        check(attach(service, server) && service.get("/health").body["model"] == StandIn::kModel, "/health names the loaded model");
        check(service.post("/launcher/api/unload", Json::object()).status == 200 &&
                  wait_until([&] { return service.get("/launcher/api/instance").body.value("state", "") == "idle"; }),
              "it is unloaded");
        check(service.get("/health").body["model"].is_null(), "...and none after an unload");
        check(service.post("/launcher/api/restart", Json::object()).status == 400, "nothing is left to restart");
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// An Unload ends a read-only attach whose server does not answer yet, instead of after its 30 s.
void test_unload_ends_a_waiting_attach() {
    const fs::path data = fresh_dir("infernix-launcher-service-waiting");
    {
        StandIn server;
        server.healthy_answers = 1; // the attach's first look; then none
        Service service(data, Json::object());
        const auto state = [&] { return service.get("/launcher/api/instance").body.value("state", ""); };
        check(service.post("/launcher/api/attach", {{"port", server.port()}}).status == 200 && wait_until([&] { return state() == "starting"; }),
              "the attach waits for its server");
        check(service.post("/launcher/api/unload", Json::object()).status == 200 && wait_until([&] { return state() == "idle"; }, 8s),
              "an unload ends it, got " + state());
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// A load that is refused before a server starts is reported: the page that asked has no request to answer.
void test_a_refused_load_is_reported() {
    const fs::path data = fresh_dir("infernix-launcher-service-refused");
    {
        Service service(data, Json::object()); // its infernix-serve is not there
        const std::string model = service.model();
        check(service.post(model + "/load", Json::object()).status == 200, "the load is queued");
        const auto reported = [&] {
            const Answer log = service.get("/launcher/api/eventlog?limit=100");
            for (const Json& record : log.body["lines"]) {
                if (record["level"] == "error" && record["message"].get<std::string>().find("Service-Test was not loaded: infernix-serve was not found") == 0) {
                    return true;
                }
            }
            return false;
        };
        check(wait_until(reported, 10s), "a load without an infernix-serve is in the event log");
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

} // namespace

int main(int argc, char** argv) {
    // A launcher here asks its server for a plan, and before that for its --help and --option-table, which this one
    // does not give: its options are then not restricted.
    if (const std::vector<std::string> arguments(argv + 1, argv + argc); !arguments.empty()) {
        return std::find(arguments.begin(), arguments.end(), "--plan") != arguments.end() ? plan_stand_in(arguments) : 1;
    }
    g_self = fs::absolute(argv[0]);
    const std::vector<std::pair<const char*, void (*)()>> tests = {
        {"kept prefix cache", test_kept_prefix_cache_needs_a_host_tier},
        {"kept prefix cache everywhere", test_every_command_names_the_kept_prefix_cache},
        {"equals forms", test_equals_forms_reach_the_server_as_two_arguments},
        {"changes", test_changes_keep_the_other_parameters},
        {"new configuration", test_new_configuration_from_the_defaults},
        {"loading", test_a_load_is_not_a_pending_switch},
        {"usage", test_usage_of_an_attached_server},
        {"usage of an early request", test_usage_of_a_request_that_waited_for_the_attach},
        {"cors", test_relayed_answers_have_one_cors_origin},
        {"restore defaults", test_restore_defaults_lists_again},
        {"remote management", test_remote_management_opens_with_a_restart},
        {"other pages", test_other_pages_reach_no_management_route},
        {"last key", test_revoking_the_last_key_closes_remote_management},
        {"form body", test_a_long_form_body_names_the_content_type},
        {"rename", test_a_rename_keeps_model_ids_apart},
        {"library answers", test_answers_show_the_library_as_it_is_now},
        {"deletion", test_deleting_removes_the_launchers_own_files},
        {"late folder", test_load_at_start_waits_for_a_late_folder},
        {"new artifact id", test_settings_follow_a_new_artifact_id},
        {"public routes", test_public_routes_follow_the_server},
        {"refused load", test_a_refused_load_is_reported},
        {"waiting attach", test_unload_ends_a_waiting_attach},
    };
    for (const auto& [name, test] : tests) {
        try {
            test();
        } catch (const std::exception& error) { check(false, std::string(name) + ": " + error.what()); }
    }
    if (failures != 0) {
        std::cerr << failures << " launcher service checks failed\n";
        return 1;
    }
    return 0;
}
