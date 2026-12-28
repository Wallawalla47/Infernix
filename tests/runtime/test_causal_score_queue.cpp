// CausalScoreCore's callers, with a Program that only records its calls: a window announced as the next one is the next
// one scored, every caller gets its own result, and a stop refuses the waiting callers while the accepted one completes.
// A score that fails inside the Program has it recovered before the next score starts, a refused request does not, and a
// Program that cannot be recovered scores nothing more.
// It needs a device because the core binds one to its thread. No kernel runs.

#include "runtime/engine/causal_score_core.h"

#include <chrono>
#include <cstdio>
#include <future>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace rt = infernix::runtime;
using namespace std::chrono_literals;

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

struct Window { int id = -1; };

struct Program {
    std::promise<void> entered, release; // the first window's
    std::vector<int> order;
    std::optional<int> announced;
    int announcements = 0;
    std::string error;
    int failing = -1, refused = -1; // the windows whose score fails inside the Program, and is refused by it
    bool dirty = false, recovers = true;
    int recoveries = 0;

    bool recover_after_failure(infernix::runtime::RecoveryCause) noexcept {
        ++recoveries;
        if (recovers) { dirty = false; }
        return recovers;
    }

    void expect_score(const Window& window, std::uint32_t, const infernix::ScoreOptions&, const Window* next, std::uint32_t next_first, const infernix::ScoreOptions* options) {
        if (announced && *announced != window.id) {
            error = "window " + std::to_string(window.id) + " ran where " + std::to_string(*announced) + " was announced";
        }
        announced.reset();
        if (!next) { return; }
        if (next_first != 100U + static_cast<std::uint32_t>(next->id) || !options) { error = "another window's facts"; }
        announced = next->id;
        ++announcements;
    }
    infernix::ScoreResult causal_score(Window&& window, std::uint32_t, const infernix::ScoreOptions&) {
        if (order.empty()) {
            entered.set_value();
            release.get_future().wait();
        }
        order.push_back(window.id);
        if (dirty) { error = "window " + std::to_string(window.id) + " was scored over a failed score's state"; }
        if (window.id == refused) { throw std::invalid_argument("refused"); }
        if (window.id == failing) {
            dirty = true;
            throw rt::RecoverableExecutionError("the expert service did not answer");
        }
        std::this_thread::sleep_for(2ms);
        infernix::ScoreResult result;
        result.logprobs = {static_cast<float>(window.id)};
        return result;
    }
};

struct Instance {
    struct ModelContract {
        using PreparedPrompt = Window;
        static constexpr rt::ProgramFeatures kFeatures{.score_lookahead = rt::kBuilt};
    };
    Program* program = nullptr;
    rt::KvCapacityResolution kv_capacity_resolution;
};

struct Fixture {
    Program program;
    Instance instance{&program, {}};
    rt::CausalScoreCore<Instance> core;
    explicit Fixture(infernix::DeviceContext& device) : core(instance, device) {}
    std::future<float> call(int id) {
        return std::async(std::launch::async, [this, id] {
            return core.score({id}, 100U + static_cast<std::uint32_t>(id), {}).logprobs.at(0);
        });
    }
};

void test_order(infernix::DeviceContext& device) {
    constexpr int kCallers = 12;
    Fixture f(device);
    std::vector<std::future<float>> results;
    results.push_back(f.call(0));
    f.program.entered.get_future().wait();
    for (int id = 1; id < kCallers; ++id) { results.push_back(f.call(id)); }
    std::this_thread::sleep_for(50ms); // most of them wait by now; the checks hold for any that come later
    f.program.release.set_value();
    for (int id = 0; id < kCallers; ++id) {
        require(results[static_cast<std::size_t>(id)].get() == static_cast<float>(id), "another caller's result");
    }
    require(f.program.error.empty(), f.program.error);
    require(f.program.order.size() == kCallers, "a window was scored twice or not at all");
    require(f.program.announcements > 0, "no waiting window was announced");
}

void test_stop(infernix::DeviceContext& device) {
    Fixture f(device);
    auto accepted = f.call(0);
    f.program.entered.get_future().wait();
    std::vector<std::future<float>> waiting;
    for (int id = 1; id < 4; ++id) { waiting.push_back(f.call(id)); }
    std::this_thread::sleep_for(20ms);
    f.core.stop();
    bool at_once = true, refused = true;
    for (auto& w : waiting) { at_once = at_once && w.wait_for(10s) == std::future_status::ready; }
    f.program.release.set_value();
    for (auto& w : waiting) {
        try {
            (void)w.get();
            refused = false;
        } catch (const infernix::EngineStopping&) {}
    }
    require(at_once, "a waiting caller outlived the stop");
    require(!f.core.has_failed(), "an orderly stop was reported as a failure");
    require(refused, "a waiting caller was scored after the stop");
    require(accepted.get() == 0.0F, "the accepted window did not complete");
}

void test_failure(infernix::DeviceContext& device, bool recovers) {
    Fixture f(device);
    f.program.release.set_value();
    f.program.refused  = 1;
    f.program.failing  = 2;
    f.program.recovers = recovers;
    const auto fails = [&](int id) {
        try {
            (void)f.call(id).get();
        } catch (const infernix::EngineStopping&) { return 2; } catch (const std::exception&) { return 1; }
        return 0;
    };
    require(fails(0) == 0 && fails(1) == 1 && f.program.recoveries == 0, "a refused request had the Program recovered");
    require(!f.core.has_failed(), "a refused request failed the core");
    require(fails(2) == 1, "the failed score's own error did not reach its caller");
    require(f.core.has_failed() == !recovers, "only an unrecovered score fails the core"); // what the server's watch reads
    const int after = fails(3);
    require(f.program.recoveries == 1, "a failed score did not have the Program recovered once");
    require(f.program.error.empty(), f.program.error);
    require(after == (recovers ? 0 : 2), recovers ? "the score after a recovered failure failed"
                                                  : "a Program that could not be recovered went on scoring");
    require(f.core.is_available() == recovers, "the core's availability does not follow the recovery");
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("SKIP no CUDA device");
        return 77;
    }
    try {
        infernix::DeviceContext device(0);
        for (int i = 0; i < 10; ++i) { test_order(device); }
        test_stop(device);
        test_failure(device, true);
        test_failure(device, false);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::puts("PASS causal scoring queue");
    return 0;
}
