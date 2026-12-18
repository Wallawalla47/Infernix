// Regression tests of the round-3 defect fixes in the engine runtime (candidates RX-723, RX-1026, ...). CPU only: no
// device, no model.

#include "runtime/engine/instance_common.h"
#include "runtime/engine/model_instance.h"
#include "runtime/expert_offload/engine_activity.h"
#include "runtime/expert_offload/ram_monitor.h"
#include "runtime/prefix_cache/source_policy.h"

#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

using namespace infernix;
using namespace infernix::runtime;
using namespace infernix::runtime::expert_offload;

constexpr std::uint64_t kGiB = 1ULL << 30U;

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++g_failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

bool wait_for(const std::atomic<int>& value, int at_least) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (value.load() < at_least && std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return value.load() >= at_least;
}

// RX-723: a failed reading that captured a low value, decided after a newer good reading published ample memory, must
// not release memory on the old value. The engine thread's reading fails and waits for the monitor's lock (held by a
// blocked waker); a good reading then publishes 20 GiB; the failed one decides afterwards.
void test_failed_reading_uses_the_latest_good_value() {
    std::atomic<std::uint64_t> value{3 * kGiB};
    std::atomic<bool> fail_once{false};
    std::atomic<int> failures{0}, entered{0}, reads{0};
    std::atomic<bool> go{false};
    RamMonitor monitor(8 * kGiB, -1,
                       [&]() -> std::uint64_t {
                           ++reads;
                           if (fail_once.exchange(false)) {
                               ++failures;
                               throw std::runtime_error("refused");
                           }
                           return value.load();
                       },
                       std::chrono::milliseconds(60000));
    check(wait_for(reads, 2), "the monitor thread's first reading was taken"); // after it, only this test reads
    monitor.set_room(10 * kGiB, 0);
    monitor.set_waker([&] {
        ++entered;
        while (!go.load()) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    });
    // Holds the monitor's lock inside the waker until `go`.
    std::future<void> holder = std::async(std::launch::async, [&] { monitor.poke(); });
    check(wait_for(entered, 1), "the waker holds the monitor lock");
    fail_once = true;
    std::future<RamDecision> engine = std::async(std::launch::async, [&] { return monitor.decide(10 * kGiB, 0); });
    check(wait_for(failures, 1), "the engine thread's reading failed");
    value = 20 * kGiB;
    check(monitor.measure() == 20 * kGiB, "a good reading published the ample value");
    go = true;
    const RamDecision decision = engine.get();
    holder.get();
    check(decision.release == 0, "a failed reading's older low value released memory after a newer good reading");
    monitor.set_waker({});
}

// RX-1026: generation needs a general lane beside the decision lanes, in every model's validation (the Inkling plan
// returned before the common EngineCore guard); a scoring Engine has neither.
void test_decision_lanes_leave_a_general_lane() {
    EngineOptions options;
    options.artifact_path   = "model.infernix";
    options.max_context     = 4096;
    options.kv_capacity     = KvCapacityPolicy::automatic();
    options.max_concurrency = 1;
    options.decision_lanes  = 1;
    bool refused            = false;
    try {
        validate_common_engine_options(options);
    } catch (const std::invalid_argument& error) {
        refused = std::string(error.what()).find("decision_lanes") != std::string::npos;
    }
    check(refused, "one total lane with one decision lane was accepted");
    options.max_concurrency = 2;
    validate_common_engine_options(options); // two lanes, one reserved: fine
    options.max_concurrency = 1;
    options.decision_lanes  = 0;
    validate_common_engine_options(options);
    options.decision_lanes = 1;
    options.purpose        = EnginePurpose::CausalScoring;
    validate_common_engine_options(options); // a scoring Engine zeroes both
}

// RX-1415: a resolved model's fitted zeros are used as zeros: the shipped RTX 5090 Host-to-Device batch intercept (0 ns)
// and a prefill of 10 ms a chunk with no per-token or attention term price as measured, not as the generic defaults
// (20 us a batch, 1/4000 s a token). A zero byte slope has no bandwidth: it keeps the generic one.
void test_fitted_zero_terms_are_used() {
    ContextMachineCostModel model;
    model.transfer[static_cast<std::size_t>(ContextTransferDirection::HostToDevice)] =
        ContextTransferCost{.batch_ns = 0, .operation_ns = 8'457, .ns_per_byte_q32 = 83'354'284};
    model.prefill.chunk_ns = 10'000'000;
    const prefix_cache::CacheCostModel cost = hybrid_cache_cost(model);
    check(cost.transfer_batch_seconds == 0.0, "a fitted zero batch intercept is used as zero");
    check(cost.token_seconds == 0.0 && cost.attention_pair_seconds == 0.0, "a prefill with no slope has none");
    check(std::abs(cost.chunk_seconds - 0.010) < 1e-12, "the fitted chunk time is used");
    check(cost.restore_seconds(1ULL << 20U) < 1.0e-3, "a restore is priced from the byte slope alone");
    model.transfer[static_cast<std::size_t>(ContextTransferDirection::HostToDevice)].ns_per_byte_q32 = 0;
    check(hybrid_cache_cost(model).h2d_bytes_per_second == prefix_cache::CacheCostModel{}.h2d_bytes_per_second,
          "a zero byte slope keeps the generic bandwidth");
}

// RX-1292: a CPU-rate calibration that overlapped another running Engine of the process (one up when it began, or up when
// it ended: a start that finished during it) is not publishable as a quiet reference; an Engine that stopped, or one that
// was only starting, does not count.
void test_calibration_overlap_with_a_running_engine() {
    const int base = running_engine_count().load();
    check(!overlapped_engine(base) || base > 0, "no Engine of the process is running");
    RunningEngine first;
    check(running_engine_count().load() == base, "an Engine that has not finished starting is not counted");
    first.begin();
    first.begin(); // idempotent
    check(running_engine_count().load() == base + 1, "a started Engine is counted once");
    check(overlapped_engine(base), "the calibration of a second Engine overlaps the running one");
    {
        // The count read at the calibration's start (the first Engine was already up) marks the overlap even if it stops.
        const int before = running_engine_count().load();
        first.end();
        check(overlapped_engine(before), "an Engine up when the calibration began overlaps it");
    }
    first.end(); // idempotent
    check(running_engine_count().load() == base, "a stopped Engine is not counted");
    check(overlapped_engine(base) == (base > 0), "after the stop nothing overlaps");
    {
        const int before = running_engine_count().load();
        RunningEngine second; // a start that completes during the calibration
        second.begin();
        check(overlapped_engine(before), "an Engine whose start completed during the calibration overlaps it");
    }
    check(running_engine_count().load() == base, "an Engine's destruction ends its membership");
}

// RX-1118: the metadata totals count every distinct weight parent once, the routed experts' (a streamed parent has no
// resident data, a resident one has) as much as the dense ones, with the format covering the most elements as the id; a
// DFlash2 companion's weights are left out only when a companion is loaded.
void test_metadata_counts_every_distinct_parent_once() {
    struct Bound {
        std::string name;
        WeightView view;
    };
    const auto parent = [](QType format, std::uint64_t elements, std::uint64_t bytes) {
        WeightParent out;
        out.geometry.format   = format;
        out.geometry.elements = elements;
        out.geometry.bytes    = bytes;
        return out;
    };
    const WeightParent dense = parent(QType::BF16, 1000, 2000), experts_a = parent(QType::NVFP4_MUL, 8000, 4500),
                       experts_b = parent(QType::NVFP4_MUL, 8000, 4500), draft = parent(QType::BF16, 300, 600);
    const auto view = [](const WeightParent& p) { return WeightView{.shape = {1}, .parts = {{&p, 0, 1}}}; };
    std::vector<Bound> weights;
    weights.push_back({"text/embedding", view(dense)});
    weights.push_back({"text/head", view(dense)}); // tied: the same parent
    weights.push_back({"text/layers/0/moe/experts", view(experts_a)});
    weights.push_back({"text/layers/1/moe/experts", view(experts_b)});
    weights.push_back({"text/norm", WeightView{}}); // owned values: no parent
    weights.push_back({"dflash2/final_norm", view(draft)});
    ModelMetadata with_experts;
    add_weight_totals<Bound>(with_experts, weights, false);
    check(with_experts.parameters == 1000 + 8000 + 8000 + 300 && with_experts.weight_bytes == 2000 + 4500 + 4500 + 600,
          "every distinct parent counts once, shared ones once");
    check(with_experts.weights_id == "nvfp4_mul", "the id is the format with most elements, experts included");
    ModelMetadata companion;
    add_weight_totals<Bound>(companion, weights, true);
    check(companion.parameters == 17000 && companion.weight_bytes == 11000, "a loaded companion's weights are left out");
}

} // namespace

int main() {
    try {
        test_metadata_counts_every_distinct_parent_once();
        test_calibration_overlap_with_a_running_engine();
        test_failed_reading_uses_the_latest_good_value();
        test_decision_lanes_leave_a_general_lane();
        test_fitted_zero_terms_are_used();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (g_failures == 0) { std::cout << "ok\n"; }
    return g_failures == 0 ? 0 : 1;
}
