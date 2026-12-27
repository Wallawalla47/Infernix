// --gpu-step-trace on the device (core/gpu_steps.h): a traced graph computes what it did, a step that stands still is
// named within its first seconds and forgotten once it goes on, and so is work outside a graph. The held kernels end by
// themselves after 1.8 s, below Windows' default TdrDelay.

#include "core/arena.h"
#include "core/cuda_diagnostics.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/gpu_steps.h"
#include "core/pdl.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

// The skew build (core/pdl_skew.h) adds delay kernels to the graphs: steps of their own, which also stand between two kernels.
#ifdef INFERNIX_PDL_SKEW
constexpr bool kSkewed = true;
#else
constexpr bool kSkewed = false;
#endif

int failures = 0;

void check(bool ok, const std::string& what) {
    if (ok) { return; }
    std::cerr << "FAILED: " << what << '\n';
    ++failures;
}

__global__ void gpu_steps_test_add_kernel(std::uint32_t* value, std::uint32_t amount) {
    infernix::pdl::enter();
    if (threadIdx.x == 0) { *value += amount; }
}

// Stands still until the host sets *go, for 1.8 s at most.
__global__ void gpu_steps_test_hold_kernel(const std::uint32_t* go) {
    infernix::pdl::wait_for_dependencies();
    std::uint64_t start = 0, now = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    do {
        __nanosleep(1000);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (*static_cast<const volatile std::uint32_t*>(go) == 0 && now - start < 1'800'000'000ULL);
}

// Fills the GPU and stands still in the same way: launched early, it leaves no room for the note of the step before it.
__global__ void gpu_steps_test_fill_kernel(const std::uint32_t* go) {
    infernix::pdl::wait_for_dependencies();
    std::uint64_t start = 0, now = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    do {
        __nanosleep(100000);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (*static_cast<const volatile std::uint32_t*>(go) == 0 && now - start < 1'800'000'000ULL);
}

// Lets the kernel behind it start, then stands still in the same way.
__global__ void gpu_steps_test_open_hold_kernel(const std::uint32_t* go) {
    infernix::pdl::wait_for_dependencies();
    infernix::pdl::trigger_dependents();
    std::uint64_t start = 0, now = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    do {
        __nanosleep(1000);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (*static_cast<const volatile std::uint32_t*>(go) == 0 && now - start < 1'800'000'000ULL);
}

// A kernel that does not wait for the step it was launched behind (unless told to).
__global__ void gpu_steps_test_early_kernel(std::uint32_t* value, bool wait) {
    if (wait) { infernix::pdl::wait_for_dependencies(); }
    *static_cast<volatile std::uint32_t*>(value) = 1;
}

class Log {
public:
    void add(std::string line) {
        const std::lock_guard lock(mutex_);
        lines_.push_back(std::move(line));
    }
    // Waits up to three seconds for a line that holds every part.
    bool wait_for(const std::vector<std::string>& parts) const {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        do {
            {
                const std::lock_guard lock(mutex_);
                for (const std::string& line : lines_) {
                    bool all = true;
                    for (const std::string& part : parts) { all = all && line.find(part) != std::string::npos; }
                    if (all) { return true; }
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        } while (std::chrono::steady_clock::now() < until);
        return false;
    }
    void clear() {
        const std::lock_guard lock(mutex_);
        lines_.clear();
    }
    std::string text() const {
        const std::lock_guard lock(mutex_);
        std::string out;
        for (const std::string& line : lines_) { out += "\n    " + line; }
        return out;
    }

private:
    mutable std::mutex mutex_;
    std::vector<std::string> lines_;
};

// The failure's text is read after the wait: the order in which a call's arguments are evaluated is not specified.
void check_logged(const Log& log, const std::vector<std::string>& parts, const std::string& what) {
    const bool found = log.wait_for(parts);
    check(found, what + ":" + log.text());
}

// Hands the launches so far to the GPU: Windows may hold back a launch until something asks about the stream.
void submit(cudaStream_t stream) {
    const cudaError_t status = cudaStreamQuery(stream);
    if (status != cudaErrorNotReady) { CUDA_CHECK(status); }
}

bool settles() { // the last notes reach the host a moment after the stream is done
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (!infernix::gpu_steps::unfinished().empty()) {
        if (std::chrono::steady_clock::now() > until) { return false; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

void run(Log& log) {
    using infernix::pdl::launch_consumer;
    infernix::DeviceContext device;
    check_logged(log, {"GPU step trace: on"}, "the start says that the trace is on");
    log.clear();
    infernix::DeviceArena storage(256);
    infernix::PinnedHostBuffer host(256);
    auto* sum = static_cast<std::uint32_t*>(storage.base());
    auto* go  = static_cast<volatile std::uint32_t*>(host.data());
    auto* ran = go + 1; // the early kernel's word
    CUDA_CHECK(cudaMemset(storage.base(), 0, 256));
    cudaStream_t side = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    cudaEvent_t events[2]{};
    for (cudaEvent_t& event : events) { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }

    // add 1 -> hold -> add 2 -> fork: add 4 on the side stream, add 8 on this one -> join, set a word.
    const infernix::pdl::LaunchConfig main_launch{dim3(1), dim3(32), 0, device.stream}, side_launch{dim3(1), dim3(32), 0, side};
    const auto body = [&] {
        CUDA_CHECK(launch_consumer(main_launch, gpu_steps_test_add_kernel, sum, 1U));
        CUDA_CHECK(launch_consumer(main_launch, gpu_steps_test_hold_kernel, const_cast<const std::uint32_t*>(go)));
        CUDA_CHECK(launch_consumer(main_launch, gpu_steps_test_add_kernel, sum, 2U));
        CUDA_CHECK(cudaEventRecord(events[0], device.stream));
        CUDA_CHECK(cudaStreamWaitEvent(side, events[0], 0));
        CUDA_CHECK(launch_consumer(side_launch, gpu_steps_test_add_kernel, sum + 1, 4U));
        CUDA_CHECK(cudaEventRecord(events[1], side));
        CUDA_CHECK(launch_consumer(main_launch, gpu_steps_test_add_kernel, sum, 8U));
        CUDA_CHECK(cudaStreamWaitEvent(device.stream, events[1], 0));
        CUDA_CHECK(cudaMemsetAsync(sum + 2, 7, 4, device.stream));
    };
    infernix::DecodeGraphDefinition definition;
    definition.capture(device.stream, body);
    infernix::DecodeGraphExecutable graph;
    graph.instantiate(definition);
    graph.label_trace("the test graph");

    *go = 1;
    constexpr std::uint32_t kRuns = 200;
    for (std::uint32_t i = 0; i < kRuns; ++i) { graph.launch(device.stream); }
    device.synchronize();
    check(settles(), "every step of 200 launches is noted as finished: " + log.text());
    std::uint32_t values[3]{};
    CUDA_CHECK(cudaMemcpy(values, storage.base(), sizeof(values), cudaMemcpyDeviceToHost));
    check(values[0] == 11 * kRuns && values[1] == 4 * kRuns && values[2] == 0x07070707U, "a traced graph computes what it did");
    check(log.text().empty(), "steady work logs nothing: " + log.text());

    *go = 0;
    graph.launch(device.stream);
    submit(device.stream);
    check_logged(log, {"no step has finished for 1."}, "a held graph is reported after a second");
    check_logged(log, {kSkewed ? "the test graph, launch 201: " : "the test graph, launch 201: 1 of ", "gpu_steps_test_hold_kernel"},
                 "its held kernel is named");
    *go = 1;
    device.synchronize();
    check_logged(log, {"the GPU went on after"}, "the end of the hold is reported");
    check(settles(), "nothing stays unfinished after it");

    // Another definition installed into the same executable: its launches count for it.
    infernix::DecodeGraphDefinition second;
    second.capture(device.stream, body);
    graph.update(second);
    graph.launch(device.stream);
    graph.update(definition);
    graph.launch(device.stream);
    device.synchronize();
    check(settles(), "an updated executable's launches are counted for the installed definition");

    // A launch the driver refuses for lack of memory runs no step: nothing waits for one afterwards, and the next launch
    // is noted as before (IC-D353).
    infernix::testing::refuse_graph_launch(1);
    bool refused = false;
    try {
        graph.launch(device.stream);
    } catch (const infernix::DeviceMemoryExhausted&) { refused = true; }
    check(refused, "the launch was refused");
    check(infernix::settle_after_memory_exhausted(), "the device goes on after the refusal");
    check(settles(), "a refused launch leaves steps that never finish");
    graph.launch(device.stream);
    device.synchronize();
    check(settles(), "a launch after a refused one is noted");

    // A kernel that fills the GPU, launched early behind a short one: whichever of the two stands first in the line,
    // the filling one must be in it (in a skew build the delay kernel between them is, and the filling one is a step further).
    const infernix::pdl::LaunchConfig fill_launch{dim3(8U * static_cast<unsigned>(device.props.multiProcessorCount)),
                                                  dim3(1024), 0, device.stream};
    infernix::DecodeGraphDefinition full_definition;
    full_definition.capture(device.stream, [&] {
        CUDA_CHECK(launch_consumer(main_launch, gpu_steps_test_add_kernel, sum, 1U));
        CUDA_CHECK(launch_consumer(fill_launch, gpu_steps_test_fill_kernel, const_cast<const std::uint32_t*>(go)));
        CUDA_CHECK(launch_consumer(main_launch, gpu_steps_test_add_kernel, sum, 1U));
    });
    infernix::DecodeGraphExecutable full;
    full.instantiate(full_definition);
    full.label_trace("the full graph");
    log.clear();
    *go = 0;
    full.launch(device.stream);
    submit(device.stream);
    check_logged(log, {"the full graph, launch 1: ", kSkewed ? "skew_delay_kernel" : "gpu_steps_test_fill_kernel"},
                 "a held kernel that fills the GPU is named");
    std::cout << "a held kernel that fills the GPU:" << log.text() << '\n';
    *go = 1;
    device.synchronize();
    check(settles(), "the full graph's steps are noted once it goes on");

    // A kernel that ends while the one it was launched behind stands still. The GPU does not count it as finished
    // before that one, so the line names the one that stands and the early one behind it.
    const infernix::pdl::LaunchConfig one_thread{dim3(1), dim3(1), 0, device.stream};
    infernix::DecodeGraphDefinition early_definition;
    early_definition.capture(device.stream, [&] {
        CUDA_CHECK(launch_consumer(main_launch, gpu_steps_test_add_kernel, sum, 1U));
        CUDA_CHECK(launch_consumer(one_thread, gpu_steps_test_open_hold_kernel, const_cast<const std::uint32_t*>(go)));
        CUDA_CHECK(launch_consumer(one_thread, gpu_steps_test_early_kernel, const_cast<std::uint32_t*>(ran), false));
        CUDA_CHECK(launch_consumer(main_launch, gpu_steps_test_add_kernel, sum, 1U));
    });
    infernix::DecodeGraphExecutable early;
    early.instantiate(early_definition);
    early.label_trace("the early graph");
    log.clear();
    *go  = 0;
    *ran = 0;
    early.launch(device.stream);
    submit(device.stream);
    check_logged(log, {"the early graph, launch 1: ",
                       "with everything before them finished: gpu_steps_test_open_hold_kernel", "gpu_steps_test_early_kernel"},
                 "a held kernel is named with the early one behind it");
    check(*ran == 1, "the early kernel has run by then");
    std::cout << "a kernel that ends before the one ahead of it:" << log.text() << '\n';
    *go = 1;
    device.synchronize();
    check(settles(), "the early graph's steps are noted once it goes on");

    // A graph that is gone gives its counts back, and the next one there counts from where they stand.
    const std::size_t counts = infernix::gpu_steps::counts_taken();
    const auto short_body    = [&] {
        CUDA_CHECK(launch_consumer(main_launch, gpu_steps_test_add_kernel, sum, 1U));
        CUDA_CHECK(launch_consumer(main_launch, gpu_steps_test_hold_kernel, const_cast<const std::uint32_t*>(go)));
        CUDA_CHECK(launch_consumer(main_launch, gpu_steps_test_add_kernel, sum, 1U));
    };
    {
        infernix::DecodeGraphDefinition gone_definition;
        gone_definition.capture(device.stream, short_body);
        infernix::DecodeGraphExecutable gone;
        gone.instantiate(gone_definition);
        for (int i = 0; i < 5; ++i) { gone.launch(device.stream); }
        const std::size_t taken = infernix::gpu_steps::counts_taken() - counts;
        check(kSkewed ? taken > 3 : taken == 3, "a graph takes a count a step: " + std::to_string(taken));
    }
    device.synchronize();
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (infernix::gpu_steps::counts_taken() != counts && std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    check(infernix::gpu_steps::counts_taken() == counts, "a graph that is gone gives its counts back");
    infernix::DecodeGraphDefinition next_definition;
    next_definition.capture(device.stream, short_body);
    infernix::DecodeGraphExecutable next;
    next.instantiate(next_definition);
    next.label_trace("the next graph");
    log.clear();
    *go = 0;
    next.launch(device.stream);
    submit(device.stream);
    check_logged(log, {kSkewed ? "the next graph, launch 1: " : "the next graph, launch 1: 1 of 3 steps finished",
                       "gpu_steps_test_hold_kernel"},
                 "a graph that takes a gone one's counts counts its own launches");
    *go = 1;
    device.synchronize();
    check(settles(), "its steps are noted once it goes on");

    log.clear();
    *go = 0;
    gpu_steps_test_hold_kernel<<<1, 1, 0, device.stream>>>(const_cast<const std::uint32_t*>(go));
    CUDA_CHECK(cudaGetLastError());
    infernix::gpu_steps::mark(device.stream, "the held step");
    infernix::gpu_steps::mark(device.stream, "the step after");
    submit(device.stream);
    check_logged(log, {"outside a graph: the held step has not finished, 1 more noted behind it"},
                 "held work outside a graph is named");
    *go = 1;
    device.synchronize();
    check(settles(), "it is forgotten once it has finished");

    for (cudaEvent_t event : events) { CUDA_CHECK(cudaEventDestroy(event)); }
    CUDA_CHECK(cudaStreamDestroy(side));
}

} // namespace

int main() {
    int count             = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver || (err == cudaSuccess && count == 0)) {
        std::cout << "SKIP: no CUDA device\n";
        return 77;
    }
    try {
        check(infernix::gpu_steps::unfinished().empty() && infernix::gpu_steps::instrument(nullptr) == nullptr,
              "nothing is traced while the trace is off");
        Log log;
        auto previous = infernix::set_cuda_diagnostic_observer(
            {.callback = [&](const infernix::Diagnostic& record) { log.add(std::string(record.message)); }});
        infernix::gpu_steps::enable();
        run(log);
        log.clear();
        run(log); // the watching thread stops with the last context and starts again with the next
        (void)infernix::set_cuda_diagnostic_observer(std::move(previous));
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    if (failures == 0) { std::cout << "gpu steps: ok\n"; }
    return failures == 0 ? 0 : 1;
}
