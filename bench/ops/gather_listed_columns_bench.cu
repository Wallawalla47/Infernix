// A tree round's target gather (candidates RX-105): N listed FP32 logits columns of [vocab, columns] into a
// [vocab, N] buffer, as one ops::gather_listed_columns launch against the batch of N device copies it replaced
// (CopyBatch, one cudaMemcpyBatchAsync, which a copy engine runs). On a created stream (the batch API refuses the
// legacy one): the median per-call stream time launched eagerly and as a captured graph (as a captured tree round
// runs it), and the host wall of one eager call through its synchronization.
#include "core/copy_batch.h"
#include "infernix/ops/rows.h"
#include "infernix_bench_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

using namespace infernix;
using namespace infernix::bench;

namespace {

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct Timing {
    double eager_us = 0.0, graph_us = 0.0, wall_us = 0.0;
};

Timing time_call(const std::function<void(cudaStream_t)>& call) {
    constexpr int kCalls = 50, kSamples = 40;
    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t a = nullptr, b = nullptr;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    const auto per_call = [&](const std::function<void()>& one) {
        for (int i = 0; i < 20; ++i) { one(); }
        CUDA_CHECK(cudaStreamSynchronize(s));
        std::vector<double> samples;
        for (int k = 0; k < kSamples; ++k) {
            CUDA_CHECK(cudaEventRecord(a, s));
            for (int i = 0; i < kCalls; ++i) { one(); }
            CUDA_CHECK(cudaEventRecord(b, s));
            CUDA_CHECK(cudaEventSynchronize(b));
            float ms = 0.0F;
            CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
            samples.push_back(1000.0 * ms / kCalls);
        }
        return median(samples);
    };
    Timing t;
    t.eager_us = per_call([&] { call(s); });

    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    call(s);
    CUDA_CHECK(cudaStreamEndCapture(s, &graph));
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    t.graph_us = per_call([&] { CUDA_CHECK(cudaGraphLaunch(exec, s)); });
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));

    std::vector<double> wall;
    for (int i = 0; i < 400; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        call(s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        wall.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    t.wall_us = median(wall);
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    CUDA_CHECK(cudaStreamDestroy(s));
    return t;
}

void run(std::int32_t vocab, std::int32_t columns, std::int32_t listed) {
    const std::size_t column_bytes = static_cast<std::size_t>(vocab) * sizeof(float);
    DeviceBuffer logits(column_bytes * static_cast<std::size_t>(columns));
    DeviceBuffer gathered(column_bytes * static_cast<std::size_t>(listed));
    CUDA_CHECK(cudaMemset(logits.p, 0x3c, logits.bytes));
    std::vector<std::int32_t> source(static_cast<std::size_t>(listed));
    for (std::int32_t i = 0; i < listed; ++i) { source[static_cast<std::size_t>(i)] = (i * 7 + 3) % columns; }
    Tensor in(logits.p, DType::FP32, {vocab, columns});
    Tensor out(gathered.p, DType::FP32, {vocab, listed});

    const auto copies = [&](cudaStream_t s) {
        CopyBatch batch(s);
        for (std::int32_t i = 0; i < listed; ++i) {
            batch.add(static_cast<std::byte*>(gathered.p) + column_bytes * static_cast<std::size_t>(i),
                      static_cast<const std::byte*>(logits.p) +
                          column_bytes * static_cast<std::size_t>(source[static_cast<std::size_t>(i)]),
                      column_bytes);
        }
        batch.flush();
    };
    const auto gather = [&](cudaStream_t s) { ops::gather_listed_columns(in, source, out, s); };

    const Timing c = time_call(copies);
    const Timing g = time_call(gather);
    std::printf("vocab=%d N=%2d  copy batch: eager %8.2f us, graph %8.2f us, wall %8.2f us  |  gather: eager %8.2f us, "
                "graph %8.2f us, wall %8.2f us\n",
                vocab, listed, c.eager_us, c.graph_us, c.wall_us, g.eager_us, g.graph_us, g.wall_us);
}

} // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 0;
    }
    std::int32_t vocab = 248320;
    std::vector<std::int32_t> listed;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--vocab") && i + 1 < argc) {
            vocab = static_cast<std::int32_t>(std::strtol(argv[++i], nullptr, 10));
        } else if (!std::strcmp(argv[i], "--listed") && i + 1 < argc) {
            listed.push_back(static_cast<std::int32_t>(std::strtol(argv[++i], nullptr, 10)));
        } else {
            std::fprintf(stderr, "usage: %s [--vocab V] [--listed N]...\n", argv[0]);
            return 2;
        }
    }
    if (listed.empty()) { listed = {4, 8, 15, 16, 32}; }
    for (const std::int32_t n : listed) { run(vocab, 64, n); }
    return 0;
}
