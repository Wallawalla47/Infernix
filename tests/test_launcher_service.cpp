// The launcher as a whole: a Launcher in this process, on a data folder of its own and a free loopback port, driven
// through its HTTP routes as the web UI and coding tools drive it. No infernix-serve runs: the library holds one small
// artifact file, and a stand-in HTTP server plays the infernix-serve the launcher attaches to. Complements
// test_launcher.cpp, which checks the parts one by one.

#include "test_temp_path.h"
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
    Service(const fs::path& data, Json settings, const fs::path& server = {},
            const std::function<void(LauncherOptions&)>& adjust = {}) {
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
        if (adjust) { adjust(options); }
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

    [[nodiscard]] int port() const { return port_; }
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
            if (asks_for_a_key) {
                response.status = 401;
                return;
            }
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
            if (request.body.find("\"big\":true") != std::string::npos) {
                // Far more than any socket holds: whoever does not read it, blocks the one that writes.
                response.set_chunked_content_provider(
                    "text/event-stream", [sent = std::make_shared<int>(0)](std::size_t, httplib::DataSink& sink) {
                        const std::string event = "data: " + std::string(1u << 16, 'x') + "\n\n";
                        if (++*sent > 512) {
                            sink.done();
                            return true;
                        }
                        return sink.write(event.data(), event.size());
                    });
                return;
            }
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
    std::atomic<bool> asks_for_a_key{false}; // as infernix-serve --api-key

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

// IC-96: the setting that lets the PC sleep reaches the server's command, where that server knows the option; the default leaves the
// server its own (on). The stand-in lists the option under a name of its own (main).
void test_keep_awake_setting() {
    const fs::path data    = fresh_dir("infernix-launcher-service-keep-awake");
    const fs::path knowing = g_self.parent_path() / (g_self.stem().string() + "-keep-awake" + g_self.extension().string());
    std::error_code ignored;
    fs::copy_file(g_self, knowing, fs::copy_options::overwrite_existing);
    const auto named = [&](bool keep, const fs::path& server) {
        const fs::path folder = data / (std::string(keep ? "on-" : "off-") + (server == knowing ? "new" : "old"));
        Service service(folder, {{"keep_awake", keep}}, server);
        const Answer preview = service.post(service.model() + "/preview", {{"args", Json::array({"--max-context", "8192"})}});
        check(preview.status == 200, "a preview, got " + preview.body.dump());
        return holds(preview.body["argv"], "--keep-awake") && holds(preview.body["argv"], "off");
    };
    check(named(false, knowing), "\"Keep the PC awake\" off does not reach the server");
    check(!named(true, knowing), "\"Keep the PC awake\" on names an option");
    check(!named(false, g_self), "a server from before the option is given it");
    fs::remove(knowing, ignored);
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

// IC-232: a launcher that starts while the last one is still ending (a restart, an update) takes the port once it is free.
void test_a_port_that_gets_free() {
    const fs::path data = fresh_dir("infernix-launcher-service-port");
    {
        const int port = free_port();
        httplib::Server before;
        check(before.bind_to_port("127.0.0.1", port), "the port is held");
        LauncherOptions options;
        options.data_dir         = data;
        options.host             = "127.0.0.1";
        options.port             = port;
        options.serve_executable = data / "no-infernix-serve";
        options.open_browser     = false;
        options.version          = "test";
        std::string error;
        {
            options.port_wait = std::chrono::milliseconds(0);
            Launcher refused(options);
            check(!refused.bind(error) && error.find("cannot listen on") != std::string::npos, "a port that stays taken is refused: " + error);
        }
        options.port_wait = std::chrono::seconds(10);
        std::thread ends([&] {
            std::this_thread::sleep_for(600ms);
            before.stop();
        });
        Launcher next(options);
        check(next.bind(error), "IC-232: the port is taken once the last launcher has given it up: " + error);
        ends.join();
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
            server.asks_for_a_key = true;
            for (const bool control : {false, true}) {
                const Answer refused = service.post("/launcher/api/attach", {{"port", server.port()}, {"take_control", control}});
                check(refused.status == 400 && refused.body.dump().find("--api-key") != std::string::npos,
                      "IC-D208: a server that asks for a key is refused with the reason, got " + refused.body.dump());
            }
            server.asks_for_a_key = false;
            check(attach(service, server) && server.read_again(), "the launcher attaches and reads the server's rows");
            check(counted(service)["requests"] == 0, "IC-D22: requests served before the attach are not counted, got " +
                                                         counted(service).dump());
            const Json chat = {{"model", StandIn::kModel}, {"messages", Json::array()}};
            check(service.post("/v1/chat/completions", chat).status == 200, "a request through the launcher is served");
            check(service.post("/v1/chat/completions", chat).status == 200, "...and a second");
            server.add_row(nullptr);     // one that went to the server directly
            server.add_row("launcher-9"); // and one of another launcher
            check(server.read_again(), "the rows are read");
            server.add_row("launcher-1"); // the first request's second row, as each question of a decision has one
            check(server.read_again(), "a later row is read");
            const Json after = counted(service);
            check(after["requests"] == 3 && after["prompt_tokens"] == 30, "the launcher's own rows count once each, got " + after.dump());
            check(after["clients"] == Json::array({"127.0.0.1"}), "...all for the client that sent the requests, got " + after.dump());
        }
        Service again(data, Json::object());
        check(attach(again, server) && server.read_again(), "a new launcher attaches to the same server");
        check(counted(again)["requests"] == 3, "IC-D22: nothing is counted a second time, got " + counted(again).dump());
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
                check(answer && (answer->get_header_value("Access-Control-Expose-Headers").find("x-infernix-draft-generation") !=
                                     std::string::npos) == cors, what + ": draft generation exposure follows launcher CORS");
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
            // Another one of that name gets a model id of its own, which follows the next name; an id the owner typed stays.
            const Answer twin = service.post(model + "/configs", {{"name", "Second"}});
            const std::string given = twin.status == 200 ? twin.body["alias"].get<std::string>() : std::string();
            check(twin.status == 200 && given != named.body["alias"].get<std::string>(), "a second configuration of one name has an id of its own: " + given);
            if (twin.status == 200) {
                const std::string twin_path = "/launcher/api/models/" + twin.body["id"].get<std::string>() + "/config";
                const Answer renamed        = service.put(twin_path, {{"name", "Third"}, {"alias", given}}); // as the page sends it
                const std::string follows   = renamed.status == 200 ? renamed.body["alias"].get<std::string>() : std::string();
                check(follows.ends_with("third"), "a settled model id does not follow the new name: " + follows);
                (void)service.put(twin_path, {{"alias", "my-own"}});
                const Answer fourth = service.put(twin_path, {{"name", "Fourth"}});
                check(fourth.status == 200 && fourth.body["alias"] == "my-own", "an id the owner typed changes with the name");
            }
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
        // A compressed body, which the launcher cannot read, is refused with a reason too, not with an empty answer.
        {
            auto http           = service.client();
            const auto refused  = http.Post("/v1/chat/completions", httplib::Headers{{"Content-Encoding", "gzip"}}, std::string(100, 'x'), "application/json");
            const Json said     = refused ? Json::parse(refused->body, nullptr, false) : Json();
            check(refused && refused->status == 415 && said.is_object() && said["error"].value("message", "").find("gzip") != std::string::npos,
                  "a compressed body is refused without a word");
        }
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
        const Answer gated = service.post(model + "/configs", {{"name", "Gated"}});
        const std::string gated_config = "/launcher/api/models/" + gated.body.value("id", "") + "/config";
        check(service.put(gated_config, {{"args", Json::array({"--dynamic-lora", "adapter", "--ablation-gate", spelled})}}).status == 200,
              "a configuration with a gate is saved");
        const Json old = service.get("/launcher/api/library").body["old_sidecars"];
        check(old.size() == 1, "the old sidecar is listed, got " + old.dump());
        if (old.size() == 1) {
            const Answer done = service.post("/launcher/api/old-sidecars/" + old[0]["key"].get<std::string>() + "/convert", Json::object());
            check(done.status == 200 && done.body["library"]["old_sidecars"].empty(), "it is converted and no longer listed, got " + done.body.dump().substr(0, 400));
            check(done.status == 200 && done.body["configs"] == 2 &&
                      service.get(model + "/config").body["args"] == Json::array({"--ablate", done.body["target"]}),
                  "the configuration that spelled its path differently names the new file");
            check(done.status == 200 && service.get(gated_config).body["args"] ==
                                            Json::array({"--dynamic-lora", "adapter", "--ablation-gate", done.body["target"]}),
                  "...and so does one whose gate it is, got " + service.get(gated_config).body.dump().substr(0, 400));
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
        check(service.put("/launcher/api/settings", {{"default_model", kKey}}).status == 200, "it is the default model");
        const Answer gone = service.erase(model + "/files", {{"confirm", "Service-Test.infernix"}});
        check(gone.status == 200, "the model is deleted, got " + gone.body.dump().substr(0, 300));
        check(service.get("/launcher/api/settings").body.value("default_model", Json()).is_null(), "IC-D372: a deleted model stays the default one");
        check(!exists(default_cache), "IC-D207: a deleted model leaves its prefix cache");
        check(exists(other_cache), "IC-D207: ...and takes no other one");
        check(!exists(sidecars[0]) && !exists(sidecars[1]), "IC-D246: a deleted model leaves its .cpu-rates files");
        check(exists(models / "notes.cpu-rates"), "IC-D246: ...and takes no other file");
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// IC-D380: a model that lies in the library as a link: the link goes, the file stays, and nothing is called freed.
void test_deleting_a_link_frees_nothing() {
    const fs::path data   = fresh_dir("infernix-launcher-service-link");
    const fs::path target = data / "blobs" / "0123";
    write_artifact(target);
    {
        Service service(data, Json::object());
        const fs::path file = data / "models" / "Service-Test.infernix";
        std::error_code error;
        fs::remove(file, error);
        fs::create_symlink(target, file, error);
        if (error) {
            std::cout << "links: this user may not make any here (" << error.message() << ")\n";
        } else {
            check(service.post("/launcher/api/library/rescan", Json::object()).status == 200, "the link is scanned");
            const Answer gone = service.erase(service.model() + "/files", {{"confirm", "Service-Test.infernix"}});
            check(gone.status == 200 && gone.body.value("freed_bytes", 1) == 0 && gone.body["kept_files"].size() == 1 &&
                      !fs::exists(fs::symlink_status(file)) && fs::exists(target),
                  "IC-D380: a deleted link is reported as its file's size: " + gone.body.dump().substr(0, 200));
        }
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

// IC-D345: a file whose name is no valid Unicode, whatever it is, ends neither the launcher nor its library.
void test_an_odd_file_name_ends_nothing() {
    const fs::path data = fresh_dir("infernix-launcher-service-odd-name");
    fs::create_directories(data / "models");
#ifdef _WIN32
    const std::wstring odd = std::wstring(L"a") + wchar_t{0xD800};
    const fs::path note = data / "models" / (odd + L".txt"), model = data / "models" / (odd + L".infernix");
#else
    const fs::path note = data / "models" / "a\xE9.txt", model = data / "models" / "a\xE9.infernix";
#endif
    std::ofstream(note) << "x";
    write_artifact(model, 2);
    {
        Service service(data, Json::object());
        check(wait_until([&] { return service.get("/launcher/api/library").body.value("models", Json::array()).size() == 2; }),
              "IC-D345: the library lacks a model beside an odd file name");
        check(service.post("/launcher/api/library/rescan", Json::object()).status == 200 && service.get("/health").status == 200,
              "IC-D345: the launcher does not go on");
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
    // IC-D372: a default model whose file was taken out of a folder that is there does not come back: the last model loads.
    {
        const std::string gone(32, 'e');
        fs::create_directories(late);
        std::ofstream(late / "notes.txt") << "the folder is there";
        memory({{"last_model", kKey}, {"artifacts", {{gone, {{"path", path_utf8(late / "gone.infernix")}, {"family", "qwen3.8-27b"}}}}}},
               {data / "models", late});
        Json file;
        {
            std::ifstream in(data / "infernix-launcher.json", std::ios::binary);
            file = Json::parse(in);
        }
        file["settings"]["default_model"] = gone;
        std::ofstream(data / "infernix-launcher.json", std::ios::binary | std::ios::trunc) << file.dump();
        Service service(data, Json::object());
        check(wait_until([&] { return tried(service); }, 10s), "IC-D372: a deleted default model is waited for");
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

// A connection of its own, to send a request as far as its headers and read what comes back.
class Wire {
public:
    Wire(const std::string& address, int port, int receive_buffer = 0) {
        socket_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (receive_buffer > 0) {
            (void)setsockopt(socket_, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&receive_buffer),
                             sizeof(receive_buffer));
        }
        sockaddr_in to{};
        to.sin_family = AF_INET;
        to.sin_port   = htons(static_cast<std::uint16_t>(port));
        inet_pton(AF_INET, address.c_str(), &to.sin_addr);
        connected_ = connect(socket_, reinterpret_cast<const sockaddr*>(&to), sizeof(to)) == 0;
    }
    ~Wire() { close(); }
    Wire(const Wire&)            = delete;
    Wire& operator=(const Wire&) = delete;

    [[nodiscard]] bool connected() const { return connected_; }
    void send_text(const std::string& text) const { (void)::send(socket_, text.data(), static_cast<int>(text.size()), 0); }
    // The status of the answer that arrives within `limit`; 0: none.
    [[nodiscard]] int status(std::chrono::milliseconds limit = 5s) const {
        std::string head;
        const auto end = std::chrono::steady_clock::now() + limit;
        while (head.size() < 12 && std::chrono::steady_clock::now() < end) {
            if (httplib::detail::select_read(socket_, 0, 50000) <= 0) { continue; }
            char buffer[256];
            const auto got = ::recv(socket_, buffer, sizeof(buffer), 0);
            if (got <= 0) { break; }
            head.append(buffer, static_cast<std::size_t>(got));
        }
        return head.size() >= 12 && head.starts_with("HTTP/1.1 ") ? std::atoi(head.c_str() + 9) : 0;
    }
    void close() {
        if (socket_ != INVALID_SOCKET) { httplib::detail::close_socket(socket_); }
        socket_ = INVALID_SOCKET;
    }

private:
    socket_t socket_ = INVALID_SOCKET;
    bool connected_  = false;
};

int status_of(const Service& service, const std::string& method, const std::string& path, const httplib::Headers& headers,
              const std::string& body = "{}") {
    auto http = service.client();
    const auto result = method == "GET"   ? http.Get(path.c_str(), headers)
                        : method == "PUT" ? http.Put(path, headers, body, "application/json")
                                          : http.Post(path, headers, body, "text/plain");
    return result ? result->status : -1;
}

std::string new_key(const Service& service, const char* scope) {
    const Answer made = service.post("/launcher/api/keys", {{"name", scope}, {"scope", scope}});
    check(made.status == 200, "a key is created");
    return made.body.value("secret", "");
}

const std::string kChat = R"({"model":"no-such-model","messages":[{"role":"user","content":"hi"}]})";

// IC-D303: a request that a proxy or tunnel on this computer forwards arrives from a loopback address and can come from
// anywhere. It is taken as another computer's: the management API then follows "Manage from other computers" and the
// keys, and the page's exemption from the keys of /v1 does not hold.
void test_a_forwarded_request_is_another_computers() {
    for (const bool remote : {false, true}) {
        const fs::path data = fresh_dir(remote ? "infernix-launcher-service-forwarded-on" : "infernix-launcher-service-forwarded");
        Service service(data, {{"allow_remote_admin", remote}});
        const char* const state = "/launcher/api/state";
        check(status_of(service, "GET", state, {{"X-Forwarded-For", "203.0.113.7"}}) == (remote ? 200 : 403),
              "without a key, a forwarded request follows Manage from other computers");
        const std::string key = new_key(service, "admin");
        for (const char* header : {"Forwarded", "X-Forwarded-For", "X-Real-IP", "Via"}) {
            check(status_of(service, "GET", state, {{header, "203.0.113.7"}}) == (remote ? 401 : 403),
                  std::string("IC-D303: a loopback request with ") + header + " is not this computer's");
        }
        check(status_of(service, "GET", state, {}) == 200, "this computer's own request is");
        check(status_of(service, "GET", state, {{"Sec-Fetch-Site", "same-origin"}, {"Origin", "http://localhost:5173"}}) == 200,
              "the web UI's development server, which adds no forwarding header, keeps working");
        if (!remote) { continue; }
        check(status_of(service, "GET", state, {{"Via", "1.1 proxy"}, {"Authorization", "Bearer " + key}}) == 200,
              "a forwarded request with an admin key manages");
        check(service.get("/launcher/api/session").body.value("required", true) == false, "no sign-in on this computer");
        auto http          = service.client();
        const auto session = http.Get("/launcher/api/session", httplib::Headers{{"X-Forwarded-For", "203.0.113.7"}});
        check(session && Json::parse(session->body).value("required", false), "IC-D303: the forwarded page asks for one");
        check(status_of(service, "POST", "/v1/chat/completions",
                        {{"X-Forwarded-For", "203.0.113.7"}, {"Sec-Fetch-Site", "same-origin"}}, kChat) == 401,
              "IC-D303: the page's use of /v1 without a key is this computer's alone");
    }
}

// IC-D304: another computer without a key is answered before its body is read, and the management routes but the chats
// take small bodies.
void test_the_key_is_checked_before_the_body() {
    const fs::path data = fresh_dir("infernix-launcher-service-body");
    Service service(data, {{"allow_remote_admin", true}});
    const std::string key = new_key(service, "admin");
    const std::string host = "Host: 127.0.0.1:" + std::to_string(service.port()) + "\r\n";
    const auto head = [&](const std::string& line, const std::string& more, std::size_t length) {
        return line + " HTTP/1.1\r\n" + host + more + "Content-Type: application/json\r\nContent-Length: " +
               std::to_string(length) + "\r\n\r\n";
    };
    const std::string remote = "X-Forwarded-For: 203.0.113.7\r\n";
    for (const char* line : {"POST /v1/chat/completions", "POST /v1/messages", "PUT /launcher/api/settings",
                             "PUT /launcher/api/chats/a", "DELETE /launcher/api/dirs"}) {
        Wire wire("127.0.0.1", service.port());
        wire.send_text(head(line, remote, 100000000));
        check(wire.status() == 401, std::string("IC-D304: refused before its body: ") + line);
    }
    {
        // IC-D373: the refused requests of the public API stand in the event log all the same.
        int refused      = 0;
        const Answer log = service.get("/launcher/api/eventlog?limit=100");
        for (const Json& record : log.body["lines"]) {
            const std::string message = record["message"].get<std::string>();
            if (message.find(" 401 ") != std::string::npos && message.find("invalid API key") != std::string::npos) { ++refused; }
        }
        check(refused == 2, "IC-D373: " + std::to_string(refused) + " of 2 refused requests are in the event log");
    }
    {
        Wire wire("127.0.0.1", service.port());
        wire.send_text(head("PUT /launcher/api/settings", "", 2u << 20));
        check(wire.status() == 413, "IC-D304: a management body over 1 MiB is refused before it is read");
        Wire chunked("127.0.0.1", service.port());
        chunked.send_text("PUT /launcher/api/settings HTTP/1.1\r\n" + host + "Transfer-Encoding: chunked\r\n\r\n");
        check(chunked.status() == 411, "...and one that does not say its length");
    }
    const std::string images(3u << 20, 'x');
    check(service.put("/launcher/api/chats/big", {{"title", "t"}, {"messages", Json::array({images})}}).status == 200,
          "a chat with its images may be large");
    check(status_of(service, "POST", "/launcher/api/session", {{"X-Forwarded-For", "203.0.113.7"}},
                    Json{{"key", key}}.dump()) == 200,
          "another computer still signs in");
    check(status_of(service, "POST", "/launcher/api/library/rescan",
                    {{"X-Forwarded-For", "203.0.113.7"}, {"x-api-key", key}}) == 200,
          "and with its key is heard");
}

// IC-D305: with no key and CORS off, another page's request must not run a model or switch the loaded one. With CORS on,
// and with a key, nothing changes.
void test_other_pages_use_no_model_without_a_key() {
    const httplib::Headers foreign = {{"Origin", "http://evil.example"}};
    {
        const fs::path data = fresh_dir("infernix-launcher-service-cors-on");
        Service service(data, Json::object());
        check(status_of(service, "GET", "/v1/models", foreign) == 200, "with CORS on another page reads the models");
    }
    const fs::path data = fresh_dir("infernix-launcher-service-cors-off");
    Service service(data, {{"cors", false}});
    const std::string own = "http://127.0.0.1:" + std::to_string(service.port());
    check(status_of(service, "POST", "/v1/chat/completions", foreign, kChat) == 403,
          "IC-D305: another page's plain-text POST is refused");
    for (const char* site : {"cross-site", "same-site"}) {
        check(status_of(service, "GET", "/v1/models", {{"Sec-Fetch-Site", site}}) == 403,
              std::string("IC-D305: ...and what the browser calls ") + site);
    }
    {
        auto http          = service.client();
        const auto refused = http.Post("/v1/messages", foreign, kChat, "text/plain");
        check(refused && refused->status == 403 && Json::parse(refused->body)["error"]["type"] == "permission_error",
              "in the client's dialect");
    }
    check(status_of(service, "GET", "/v1/models", {}) == 200, "a program that is no browser is answered");
    check(status_of(service, "GET", "/v1/models", {{"Sec-Fetch-Site", "none"}}) == 200, "...and a typed address");
    check(status_of(service, "GET", "/v1/models", {{"Origin", own}}) == 200,
          "...and the launcher's own page, which over a LAN address sends no Sec-Fetch-Site");
    check(status_of(service, "GET", "/v1/models", {{"Origin", "http://localhost:5173"}, {"Sec-Fetch-Site", "same-origin"}}) == 200,
          "...and the development server's");
    const std::string key = new_key(service, "api");
    check(status_of(service, "GET", "/v1/models", {{"Origin", "http://evil.example"}, {"Authorization", "Bearer " + key}}) == 200,
          "a key lets another page in");
    check(status_of(service, "GET", "/v1/models", foreign) == 401, "without one it is asked for");
}

// IC-D323: the log folder is a folder before it is stored, so "Open the log folder" runs no program.
void test_the_log_folder_is_a_folder() {
    const fs::path data = fresh_dir("infernix-launcher-service-log-dir");
    Service service(data, Json::object());
    const fs::path program = data / "program.bin";
    std::ofstream(program) << "x";
    const Answer refused = service.put("/launcher/api/settings", {{"log_dir", path_utf8(program)}});
    check(refused.status == 400, "IC-D323: a file is not taken as the log folder");
    check(service.get("/launcher/api/settings").body.value("log_dir", "?").empty(), "...and not stored");
    check(service.put("/launcher/api/settings", {{"log_dir", path_utf8(data / "logs")}}).status == 200 &&
              fs::is_directory(data / "logs"),
          "a folder that can be made is");
    if (refused.status != 400) { return; }
    // A folder that has since become a file: nothing is handed to the system (which would open or run it).
    service.stop();
    std::ofstream(data / "infernix-launcher.json", std::ios::binary | std::ios::trunc)
        << Json{{"schema", 1}, {"settings", {{"log_dir", path_utf8(program)}, {"open_browser", false}}}}.dump();
    Service again(data, Json::object());
    check(again.post("/launcher/api/logs/open", Json::object()).status == 502, "a file is not opened as the log folder");
}

// IC-D298: the launcher's port is its own, and free again as soon as it stops.
void test_the_port_is_the_launchers_own() {
    const fs::path data = fresh_dir("infernix-launcher-service-port");
    const fs::path other = fresh_dir("infernix-launcher-service-port-other");
    int port = 0;
    const auto second = [&](const fs::path& dir) {
        LauncherOptions options;
        options.data_dir         = dir;
        options.host             = "127.0.0.1";
        options.port             = port;
        options.serve_executable = dir / "no-infernix-serve";
        options.open_browser     = false;
        options.version          = "test";
        Launcher launcher(options);
        std::string error;
        const bool bound = launcher.bind(error);
        launcher.stop();
        return bound;
    };
    Service first(data, Json::object());
    port = first.port();
    check(!second(other), "IC-D298: a second launcher does not share the port");
    auto kept = first.client(); // a connection still open while the launcher stops, as at an update's restart
    kept.set_keep_alive(true);
    check(static_cast<bool>(kept.Get("/health")), "answered");
    first.stop();
    check(second(other), "...and takes it at once when the first has stopped");
}

// IC-D293: a stop waits for no client that sends its request in drips or does not read its answer.
void test_a_stop_waits_for_no_client() {
    const fs::path data = fresh_dir("infernix-launcher-service-stop");
    for (const bool reading : {false, true}) {
        StandIn server;
        Service service(data, Json::object());
        const std::string host = "Host: 127.0.0.1:" + std::to_string(service.port()) + "\r\n";
        if (reading) { check(attach(service, server), "attached"); }
        Wire wire("127.0.0.1", service.port(), 4096);
        if (reading) {
            const std::string body = R"({"model":"outside-model","stream":true,"big":true,"messages":[]})";
            wire.send_text("POST /v1/chat/completions HTTP/1.1\r\n" + host + "Content-Type: application/json\r\n" +
                           "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body); // and never read
        } else {
            wire.send_text("POST /v1/chat/completions HTTP/1.1\r\n" + host +
                           "Content-Type: application/json\r\nContent-Length: 1000\r\n\r\n{");
        }
        std::this_thread::sleep_for(500ms);
        std::atomic<bool> stopped{false};
        const auto began = std::chrono::steady_clock::now();
        std::thread stopper([&] {
            service.stop();
            stopped = true;
        });
        const bool in_time = wait_until([&] { return stopped.load(); }, 10s);
        check(in_time, std::string("IC-D293: a stop does not wait for a client that ") +
                           (reading ? "does not read its answer" : "has sent half its request"));
        wire.close(); // the old code ends here instead of after its ten minutes
        stopper.join();
        check(std::chrono::steady_clock::now() - began >= 1s || !in_time, "it gave the connection its grace first");
    }
}

// IC-D197: a listen address this computer does not have keeps the launcher neither from starting nor from being
// reached, and is added once the computer has it.
void test_a_missing_address_is_served_on_loopback() {
    {
        // A documentation address (RFC 5737), which no computer has.
        const fs::path data = fresh_dir("infernix-launcher-service-no-address");
        Service service(data, Json::object(), {}, [](LauncherOptions& options) { options.host = "192.0.2.1"; });
        const Json state = service.get("/launcher/api/state").body;
        check(state["listen"]["address_missing"] == true && state["listen"]["host"] == "192.0.2.1" &&
                  state["restart_required"] == false,
              "IC-D197: the launcher serves on 127.0.0.1 and says that the address is missing");
        check(state["endpoints"]["anthropic"] == "http://127.0.0.1:" + std::to_string(service.port()),
              "...and gives the address that works");
        const Json events = service.get("/launcher/api/eventlog").body;
        check(events.dump().find("no address 192.0.2.1") != std::string::npos, "...in the log too");
    }
    const fs::path data = fresh_dir("infernix-launcher-service-late-address");
    const auto here     = std::make_shared<std::atomic<bool>>(false);
    Service service(data, Json::object(), {}, [&](LauncherOptions& options) {
        options.host              = "127.0.0.2"; // every computer has it; the test says when
        options.address_available = [here](const std::string&) { return here->load(); };
        options.address_retry     = 50ms;
    });
    const auto reaches = [&](const char* address) {
        Wire wire(address, service.port());
        if (!wire.connected()) { return false; }
        wire.send_text("GET /health HTTP/1.1\r\nHost: " + std::string(address) + "\r\n\r\n");
        return wire.status() == 200;
    };
    std::this_thread::sleep_for(200ms);
    check(!reaches("127.0.0.2") && reaches("127.0.0.1"), "until the address is there, only loopback");
    *here = true;
    check(wait_until([&] { return reaches("127.0.0.2"); }), "IC-D197: the address is tried again and served");
    check(reaches("127.0.0.1") && service.get("/launcher/api/state").body["listen"]["address_missing"] == false,
          "...beside 127.0.0.1, and the page is told");
    {
        // What runs on the added address ends with the launcher too, a half-sent request included.
        Wire wire("127.0.0.2", service.port());
        wire.send_text("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.2\r\nContent-Length: 1000\r\n\r\n{");
        std::this_thread::sleep_for(300ms);
        const auto began = std::chrono::steady_clock::now();
        service.stop();
        check(std::chrono::steady_clock::now() - began < 10s, "the stop does not wait for it");
    }
}

// IC-D198: the launcher listening on a LAN address alone, with remote management off, answers the computer it runs on;
// no other page reaches it by that address either (IC-D299: over plain HTTP to such an address a browser sends no
// Sec-Fetch-Site). Listening beyond loopback makes Windows ask about the firewall, so it runs only on request:
// INFERNIX_TEST_LAN=1.
void test_the_lan_address_is_this_computer() {
    const char* const wanted = std::getenv("INFERNIX_TEST_LAN");
    if (wanted == nullptr || std::string_view(wanted) != "1") {
        std::cout << "skipped: the LAN address (set INFERNIX_TEST_LAN=1)\n";
        return;
    }
    std::string address;
    {
        char name[256] = {};
        addrinfo hints{};
        hints.ai_family = AF_INET;
        addrinfo* found = nullptr;
        if (gethostname(name, sizeof(name) - 1) == 0 && getaddrinfo(name, nullptr, &hints, &found) == 0) {
            for (const addrinfo* at = found; at != nullptr && address.empty(); at = at->ai_next) {
                char text[64] = {};
                inet_ntop(AF_INET, &reinterpret_cast<const sockaddr_in*>(at->ai_addr)->sin_addr, text, sizeof(text));
                if (!std::string_view(text).starts_with("127.")) { address = text; }
            }
            freeaddrinfo(found);
        }
    }
    if (address.empty()) {
        std::cout << "skipped: this computer has no address beyond loopback\n";
        return;
    }
    const fs::path data = fresh_dir("infernix-launcher-service-lan");
    LauncherOptions options;
    options.data_dir         = data;
    options.host             = address;
    options.port             = free_port();
    options.serve_executable = data / "no-infernix-serve";
    options.open_browser     = false;
    options.version          = "test";
    Launcher launcher(options);
    std::string error;
    check(launcher.bind(error), "the LAN address is bound: " + error);
    std::thread thread([&] { (void)launcher.serve(); });
    httplib::Client http(address, *options.port);
    check(wait_until([&] { return static_cast<bool>(http.Get("/health")); }), "it answers");
    const auto state = http.Get("/launcher/api/state");
    check(state && state->status == 200, "IC-D198: this computer manages the launcher by its own LAN address");
    const auto folder = http.Get("/launcher/api/fs?path=.");
    check(folder && folder->status == 404, "IC-D299: an image of another page opens no folder there");
    for (const char* origin : {"http://evil.example", "null"}) {
        const auto posted = http.Post("/launcher/api/fs", {{"Origin", origin}}, "{}", "text/plain");
        check(posted && posted->status == 403, "IC-D299: nor does its POST");
    }
    launcher.stop();
    thread.join();
}

// IC-D281: a server hung in the first step after an idle time still reports no request. The launcher counts the ones it
// waits for itself, and restarts it; a causal score, which counts nothing until it answers, is not taken for a hang.
void test_a_server_silent_about_a_request_is_restarted() {
    const fs::path fake = g_self.parent_path() / (std::string("infernix_launcher_fake_serve") + g_self.extension().string());
    const fs::path data = fresh_dir("infernix-launcher-service-silent");
    Service service(data, {{"stall_timeout_s", 2}, {"restart_on_failure", false}}, fake);
    const std::string base = service.model();
    check(service.post(base + "/load", Json::object()).status == 200, "the load is asked for");
    const auto instance = [&] { return service.get("/launcher/api/instance").body; };
    check(wait_until([&] { return instance().value("state", "") == "ready"; }), "the stand-in serves");
    const int port = instance().value("port", 0);
    {
        httplib::Client direct("127.0.0.1", port);
        const auto silent = direct.Post("/fake/silent", "", "application/json");
        check(silent && silent->status == 200, "the stand-in falls silent");
    }
    const auto ask = [&](const char* path) {
        return std::thread([&service, path] {
            auto http = service.client();
            (void)http.Post(path, kChat, "application/json");
        });
    };
    const auto stalled = [&] {
        return service.get("/launcher/api/eventlog").body.dump().find("stopped making progress") != std::string::npos;
    };
    std::thread score = ask("/v1/score");
    check(!wait_until(stalled, 6s), "a long causal score is not a hang");
    // A request whose video the server still decodes is no hang either; one that it says nothing about is.
    const auto preparing = [&](const char* on) {
        httplib::Client direct("127.0.0.1", port);
        const auto answer = direct.Post(std::string("/fake/preparing?on=") + on, "", "application/json");
        return answer && answer->status == 200;
    };
    check(preparing("1"), "the stand-in prepares");
    std::thread chat = ask("/v1/chat/completions");
    check(!wait_until(stalled, 5s), "a request that is still being prepared is taken for a hang");
    check(preparing("0") && wait_until(stalled, 15s), "IC-D281: a request the server keeps silent about ends it");
    service.post("/launcher/api/unload", Json::object());
    score.join();
    chat.join();
}

// "Will it fit?" beside a loaded model: what that model holds counts as free, as it is unloaded before another loads.
void test_a_plan_counts_the_loaded_models_memory_as_free() {
    const fs::path fake = g_self.parent_path() / (std::string("infernix_launcher_fake_serve") + g_self.extension().string());
    const fs::path data = fresh_dir("infernix-launcher-service-plan-loaded");
    {
        Service service(data, Json::object(), fake);
        const std::string base = service.model();
        const auto plan  = [&] { return service.post(base + "/plan", {{"args", Json::array({"--max-context", "8192"})}}).body; };
        const auto freed = [](const Json& answer) { return answer["report"].value("freed_mib", Json::object()); };
        const auto state = [&] { return service.get("/launcher/api/instance").body.value("state", ""); };
        const Json before = plan();
        check(freed(before) == Json{{"vram", 0}, {"ram", 0}}, "with no model loaded nothing is counted as free: " + before.dump());
        check(before.value("summary", "").find("loaded") == std::string::npos, "...nor said to be");

        check(service.post(base + "/load", Json::object()).status == 200 && wait_until([&] { return state() == "ready"; }),
              "the stand-in serves");
        Json memory;
        check(wait_until([&] {
                  memory = service.get("/launcher/api/metrics").body.value("memory", Json());
                  return memory.is_object();
              }), "it reports its memory");
        const Json beside = plan();
        const auto held   = [&](const char* where) { return memory[where]["process_bytes"].get<std::uint64_t>() >> 20; };
        check(freed(beside) == Json{{"vram", held("device")}, {"ram", held("host")}},
              "the loaded model's memory counts as free, got " + freed(beside).dump());
        check(beside.value("summary", "").find("the memory it holds counts as free") != std::string::npos,
              "...and the answer says so, got " + beside.value("summary", ""));

        check(service.post("/launcher/api/unload", Json::object()).status == 200 && wait_until([&] { return state() == "idle"; }),
              "the stand-in is unloaded");
        check(freed(plan()) == Json{{"vram", 0}, {"ram", 0}}, "an unloaded model's memory is not counted twice");

        // A server that reports no memory: nothing to count, and the answer says what that means.
        check(service.put(base + "/config", {{"args", Json::array({"--fake-no-memory"})}}).status == 200 &&
                  service.post(base + "/load", Json::object()).status == 200 && wait_until([&] { return state() == "ready"; }),
              "a stand-in that reports no memory serves");
        const Json silent = plan();
        check(freed(silent) == Json{{"vram", 0}, {"ram", 0}} &&
                  silent.value("summary", "").find("its memory counts as used") != std::string::npos,
              "memory nobody reported counts as used, and the answer says so, got " + silent.value("summary", ""));
        service.post("/launcher/api/unload", Json::object());
    }
    std::error_code ignored;
    fs::remove_all(data, ignored);
}

} // namespace

int main(int argc, char** argv) {
    // A launcher here asks its server for a plan, and before that for its --help and --option-table, which this one
    // does not give: its options are then not restricted.
    if (const std::vector<std::string> arguments(argv + 1, argv + argc); !arguments.empty()) {
        if (arguments.front() == "--help" && fs::path(argv[0]).stem().string().ends_with("-keep-awake")) {
            std::cout << "usage: infernix-serve MODEL [options]\n\nMemory:\n  --keep-awake on|off        on (default): the PC stays awake\n";
            return 0;
        }
        return std::find(arguments.begin(), arguments.end(), "--plan") != arguments.end() ? plan_stand_in(arguments) : 1;
    }
    g_self = fs::absolute(argv[0]);
    const infernix::test::OwnTempDirectory own_temp;
    const std::vector<std::pair<const char*, void (*)()>> tests = {
        {"kept prefix cache", test_kept_prefix_cache_needs_a_host_tier},
        {"kept prefix cache everywhere", test_every_command_names_the_kept_prefix_cache},
        {"keep awake", test_keep_awake_setting},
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
        {"link", test_deleting_a_link_frees_nothing},
        {"odd name", test_an_odd_file_name_ends_nothing},
        {"late folder", test_load_at_start_waits_for_a_late_folder},
        {"new artifact id", test_settings_follow_a_new_artifact_id},
        {"public routes", test_public_routes_follow_the_server},
        {"refused load", test_a_refused_load_is_reported},
        {"waiting attach", test_unload_ends_a_waiting_attach},
        {"forwarded", test_a_forwarded_request_is_another_computers},
        {"key before body", test_the_key_is_checked_before_the_body},
        {"other pages and v1", test_other_pages_use_no_model_without_a_key},
        {"log folder", test_the_log_folder_is_a_folder},
        {"one port", test_the_port_is_the_launchers_own},
        {"stop", test_a_stop_waits_for_no_client},
        {"missing address", test_a_missing_address_is_served_on_loopback},
        {"LAN address", test_the_lan_address_is_this_computer},
        {"silent server", test_a_server_silent_about_a_request_is_restarted},
        {"plan beside a loaded model", test_a_plan_counts_the_loaded_models_memory_as_free},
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
