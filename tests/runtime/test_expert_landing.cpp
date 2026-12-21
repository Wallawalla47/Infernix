// Landing a staged record avoids a second transfer, but the round
// only owns the experts of columns that actually committed.
#include "core/device.h"
#include "core/vram_budget.h"
#include "runtime/expert_offload/expert_residency.h"

#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
using namespace infernix;
using namespace infernix::runtime::expert_offload;

void check(bool ok, const char* why) {
    if (!ok) { throw std::runtime_error(why); }
}

void run() {
    DeviceContext device(0);
    const auto stream = device.stream;
    auto budget = open_vram_budget_source(0);
    constexpr std::size_t stride = 128 * 1024;
    std::vector<std::uint8_t> bank(512 * stride);
    ExpertResidency cache({.layers = 1, .experts = 512, .top_k = 2}, {bank.data()}, stride, 2, 0);
    check(cache.resize(64, stream, *budget).frames >= 16, "no landing capacity");
    const std::array<int, 4> routes{1, 3, 2, 3};
    const std::array<int, 3> landed{1, 2, 3};
    const auto stage = [&] {
        cache.before_round(stream, true);
        std::array<int, 3> frames;
        CUDA_CHECK(cudaMemcpyAsync(frames.data(), cache.landing_table(), sizeof(frames),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (std::size_t i = 0; i < frames.size(); ++i) {
            check(frames[i] >= 0, "lost free frame");
            auto* frame = const_cast<std::uint8_t*>(cache.frame_base(0)) + frames[i] * cache.frame_pitch(0);
            CUDA_CHECK(cudaMemsetAsync(frame, landed[i], stride, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(cache.route_log(), routes.data(), sizeof(routes), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(cache.landed_log(), landed.data(), sizeof(landed), cudaMemcpyHostToDevice, stream));
        cache.enqueue_route_download(stream, 2);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return frames;
    };

    // Abandon an unsettled round, then reject both rows. Neither
    // operation should make the frame pool smaller or publish a key.
    (void)stage();
    (void)stage();
    cache.after_round(stream, 2, 0, std::array<std::uint8_t, 2>{0, 0});
    check(cache.stats().landed == 0 && cache.stats().routed == 0, "discarded rows admitted experts");
    const auto frames = stage();
    cache.after_round(stream, 2, 0, std::array<std::uint8_t, 2>{1, 0});
    check(cache.stats().landed == 2 && cache.stats().routed == 2, "expected only two accepted keys");
    cache.before_round(stream);
    std::array<int, 4> table;
    CUDA_CHECK(cudaMemcpyAsync(table.data(), cache.table(0), sizeof(table), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    check(table[1] == frames[0] && table[2] == -1 && table[3] == frames[2], "wrong published landing frames");
}
} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) { return 77; }
    try {
        run();
        std::puts("PASS abandoned, rejected, shared and accepted expert landings");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
