// The PDL skew build's graph skew (core/pdl_skew.h; this test exists only in -DINFERNIX_PDL_SKEW=ON trees). A captured
// dependent starts once every block of its producer has begun, so its read of the producer's output before its wait
// is stale, while its read after the wait never is. The producer here waits, writes at once and never lets its
// dependents launch early itself, so with the normal build's timing (INFERNIX_PDL_SKEW_EARLY=0) the dependent starts
// only after it: a skew that did nothing would leave the early read fresh. With the delay kernel the producer's
// writes come ~20 us late and the early read is stale nearly always. Also inside a gated chain's conditional body and
// after an executable update.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr int kReplays = 200;

bool cuda_unavailable(cudaError_t err) {
    return err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver;
}

void set_switch(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// A plain kernel (no PDL) ahead of the writer: the writer's programmatic predecessor.
__global__ void reset_kernel(int* slot) {
    if (threadIdx.x == 0) { *slot = -1; }
}

// A waiting producer that writes as soon as its wait returns and never triggers its dependents itself.
__global__ void writer_kernel(const int* source, int* slot) {
    infernix::pdl::enter_streaming();
    if (threadIdx.x == 0) { *slot = *source; }
}

// The dependent: one read of the writer's output before its wait (the race the skew build exposes) and one after.
__global__ void reader_kernel(const int* slot, int* early, int* late) {
    const int before = *reinterpret_cast<const volatile int*>(slot);
    infernix::pdl::enter_streaming();
    if (threadIdx.x == 0) {
        *early = before;
        *late  = *slot;
    }
}

struct Slots {
    int* source;
    int* slot;
    int* early;
    int* late;
};

Slots slots_at(int* base) { return Slots{base, base + 1, base + 2, base + 3}; }

void enqueue(cudaStream_t s, const Slots& b) {
    reset_kernel<<<1, 32, 0, s>>>(b.slot);
    CUDA_CHECK(cudaGetLastError());
    const infernix::pdl::LaunchConfig launch{dim3(1), dim3(32), 0, s};
    CUDA_CHECK(infernix::pdl::launch_consumer(launch, writer_kernel, static_cast<const int*>(b.source), b.slot));
    CUDA_CHECK(infernix::pdl::launch_consumer(launch, reader_kernel, static_cast<const int*>(b.slot), b.early, b.late));
}

struct Tally {
    int stale = 0;
    int wrong = 0;
};

int next_value = 1;

// Replays `executable` kReplays times with a new source value each time; counts the early reads that missed it
// (stale) and the late reads that missed it (wrong: a broken wait).
std::vector<Tally> replay(infernix::DeviceContext& device, infernix::DecodeGraphExecutable& executable,
                          const std::vector<Slots>& steps) {
    const cudaStream_t s = device.stream;
    std::vector<Tally> tallies(steps.size());
    for (int i = 0; i < kReplays; ++i) {
        const int value = next_value++;
        for (const Slots& b : steps) {
            CUDA_CHECK(cudaMemcpyAsync(b.source, &value, sizeof(int), cudaMemcpyHostToDevice, s));
        }
        executable.launch(s);
        std::vector<int> early(steps.size());
        std::vector<int> late(steps.size());
        for (std::size_t j = 0; j < steps.size(); ++j) {
            CUDA_CHECK(cudaMemcpyAsync(&early[j], steps[j].early, sizeof(int), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaMemcpyAsync(&late[j], steps[j].late, sizeof(int), cudaMemcpyDeviceToHost, s));
        }
        device.synchronize();
        for (std::size_t j = 0; j < steps.size(); ++j) {
            tallies[j].stale += early[j] != value ? 1 : 0;
            tallies[j].wrong += late[j] != value ? 1 : 0;
        }
    }
    return tallies;
}

int report(const std::string& name, const Tally& tally, int min_stale) {
    std::cout << name << ": " << tally.stale << "/" << kReplays << " early reads stale, " << tally.wrong << "/"
              << kReplays << " late reads wrong";
    const bool ok = tally.wrong == 0 && tally.stale >= min_stale;
    std::cout << (ok ? "" : "  FAILED") << '\n';
    return ok ? 0 : 1;
}

infernix::DecodeGraphExecutable capture_chain(cudaStream_t s, infernix::DecodeGraphDefinition& definition,
                                              const Slots& b) {
    definition.capture(s, [&] { enqueue(s, b); });
    infernix::DecodeGraphExecutable executable;
    executable.instantiate(definition);
    return executable;
}

} // namespace

int main() {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(count_err) || (count_err == cudaSuccess && count == 0)) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (count_err != cudaSuccess) {
        std::cerr << "cudaGetDeviceCount failed: " << cudaGetErrorString(count_err) << '\n';
        return 1;
    }
    try {
        infernix::DeviceContext device(0);
        const cudaStream_t s = device.stream;
        infernix::DeviceArena memory(sizeof(int) * 4 * 4);
        auto* base         = static_cast<int*>(memory.base());
        const Slots first  = slots_at(base);
        const Slots second = slots_at(base + 4);
        int failures       = 0;

        // The normal build's timing: the reader starts after the writer has exited (no requirement on the early read:
        // its count shows what the skew changes).
        set_switch("INFERNIX_PDL_SKEW_EARLY", "0");
        {
            infernix::DecodeGraphDefinition definition;
            auto executable = capture_chain(s, definition, first);
            failures += report("normal timing", replay(device, executable, {first})[0], 0);
        }
        set_switch("INFERNIX_PDL_SKEW_EARLY", "1");

        // Early launch alone: the reader starts once the writer's block has begun.
        set_switch("INFERNIX_PDL_SKEW_DELAY_NS", "0");
        {
            infernix::DecodeGraphDefinition definition;
            auto executable = capture_chain(s, definition, first);
            failures += report("early launch, no delay", replay(device, executable, {first})[0], 1);
        }

        // Early launch and the default delay: the writer's wait returns ~20 us after the reset.
        set_switch("INFERNIX_PDL_SKEW_DELAY_NS", "20000");
        {
            infernix::DecodeGraphDefinition definition;
            auto executable = capture_chain(s, definition, first);
            failures += report("early launch, 20 us delay", replay(device, executable, {first})[0], kReplays / 2);

            // An update from a recapture with other slots keeps the skew (and the topology cudaGraphExecUpdate needs).
            infernix::DecodeGraphDefinition recaptured;
            recaptured.capture(s, [&] { enqueue(s, second); });
            executable.update(recaptured);
            failures += report("after an executable update", replay(device, executable, {second})[0], kReplays / 2);
        }

        // A gated chain: step 0 in the chain's graph, step 1 inside the IF node's body (a gate that always passes).
        {
            infernix::DeviceArena gate_memory(sizeof(float));
            auto* pass = static_cast<float*>(gate_memory.base());
            CUDA_CHECK(cudaMemsetAsync(pass, 0, sizeof(float), s));
            infernix::DecodeGraphDefinition definition;
            const std::vector<Slots> steps{first, second};
            definition.capture_gated_chain(
                s, 2, [&](std::int32_t j) { enqueue(s, steps[static_cast<std::size_t>(j)]); },
                [&](std::int32_t, cudaGraphConditionalHandle next) { infernix::launch_graph_gate(pass, -1.0, next, s); });
            infernix::DecodeGraphExecutable executable;
            executable.instantiate(definition);
            const std::vector<Tally> tallies = replay(device, executable, steps);
            failures += report("gated chain, chain graph", tallies[0], kReplays / 2);
            failures += report("gated chain, conditional body", tallies[1], kReplays / 2);
        }

        if (failures != 0) {
            std::cerr << failures << " skew checks failed\n";
            return 1;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
