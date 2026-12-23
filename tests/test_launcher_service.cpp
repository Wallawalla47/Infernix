// The launcher as a whole: a Launcher in this process, on a data folder of its own and a free loopback port, driven
// through its HTTP routes as the web UI and coding tools drive it. No infernix-serve runs: the library holds one small
// artifact file, and a stand-in HTTP server plays the infernix-serve the launcher attaches to. Complements
// test_launcher.cpp, which checks the parts one by one.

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

void write_artifact(const fs::path& path) {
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
    for (int i = 0; i < 16; ++i) { entry[16 + i] = static_cast<char>(1 + i); }
    entry += text;
    entry.resize((entry.size() + 4095) / 4096 * 4096 + 1000, '\0');
    fs::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary | std::ios::trunc) << entry;
}

struct Answer {
    int status = 0; // 0: no answer
    Json body  = nullptr;
};

// A launcher serving on `data` (its memory file is written with `settings` when there is none yet) until destroyed.
class Service {
public:
    Service(const fs::path& data, Json settings) {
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
        options.serve_executable = data / "no-infernix-serve"; // nothing here starts a server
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
        const Answer with = service.post(model + "/preview", {{"args", Json::array({"--host-context-mib", "4096"})}});
        check(with.status == 200 && holds(with.body["argv"], "--prefix-cache-file"),
              "...and that of one with a Host tier does");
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

} // namespace

int main() {
    const std::vector<std::pair<const char*, void (*)()>> tests = {
        {"kept prefix cache", test_kept_prefix_cache_needs_a_host_tier},
        {"changes", test_changes_keep_the_other_parameters},
        {"new configuration", test_new_configuration_from_the_defaults},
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
