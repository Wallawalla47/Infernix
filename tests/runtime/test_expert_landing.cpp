// Landing a staged record avoids a second transfer, but the round
// only owns the experts of columns that actually committed.
#include "core/device.h"
#include "core/host_memory.h"
#include "core/vram_budget.h"
#include "expert_cache_shortage.h"
#include "runtime/expert_offload/expert_residency.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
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

// Returned frames stay free: for the landings, or where decode stages no miss (ExpertLayout::decode_lands false) for what its rounds miss, two
// experts a layer at a time and none while the last ones are under way.
void run_refill() {
    DeviceContext device(0);
    const auto stream = device.stream;
    auto budget = open_vram_budget_source(0);
    constexpr std::size_t stride = 128 * 1024;
    constexpr std::uint32_t experts = 64;
    RegisteredHostBuffer bank(experts * stride);
    bank.pin();
    for (const bool lands : {true, false}) {
        const ExpertLayout layout{.layers = 1, .experts = experts, .top_k = 2, .decode_lands = lands};
        ExpertResidency cache(layout, {reinterpret_cast<const std::uint8_t*>(bank.device_data())}, stride, 2, 0);
        check(cache.resize(32, stream, *budget).frames == 32, "no frames for the refill");
        ExpertResidency::SavedState state{.counts = std::vector<std::uint32_t>(experts, 1), .ranked = {}};
        for (std::uint32_t e = 0; e < 32; ++e) { state.ranked.push_back(e); }
        check(cache.warm_start(state, 16, 32, stream) == 32, "the warm start did not fill the frames");
        const auto held = [&] {
            int count = 0;
            for (std::uint32_t e = 0; e < experts; ++e) { count += cache.host_table()[e] >= 0 ? 1 : 0; }
            return count;
        };
        auto lease = cache.lend(8 * cache.frame_pitch(0), stream, {});
        check(lease.valid() && held() <= 24, "the loan displaced no expert");
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cache.give_back(lease, stream);
        CUDA_CHECK(cudaDeviceSynchronize());
        cache.before_round(stream, true); // publishes what has loaded
        check((cache.reserved_per_layer() > 0) == lands, "landing frames held where none lands, or none where they do");
        CUDA_CHECK(cudaDeviceSynchronize());
        const int kept = held();
        check(kept <= 24, "a returned loan loaded its victims at once");
        const std::array<int, 4> missed{40, 41, 42, 43};
        CUDA_CHECK(cudaMemcpyAsync(cache.route_log(), missed.data(), sizeof(missed), cudaMemcpyHostToDevice, stream));
        cache.enqueue_route_download(stream, 2);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        // The loads wait for the table on `stream`, which waits here: they are under way until it goes on.
        std::atomic<bool> go{false};
        CUDA_CHECK(cudaLaunchHostFunc(stream, [](void* flag) {
            while (!static_cast<std::atomic<bool>*>(flag)->load()) { std::this_thread::yield(); }
        }, &go));
        const auto loads = [&] { return cache.stats().promotions; };
        const auto before = loads();
        std::array<std::uint64_t, 2> seen{};
        for (auto& count : seen) {
            cache.after_round(stream, 2, 0);
            count = loads() - before;
        }
        go = true;
        CUDA_CHECK(cudaDeviceSynchronize());
        cache.after_round(stream, 2, 0);
        const auto all = loads() - before;
        CUDA_CHECK(cudaDeviceSynchronize());
        cache.before_round(stream, true);
        CUDA_CHECK(cudaDeviceSynchronize());
        check(lands ? all == 0 : seen[0] == 2 && seen[1] == 2 && all == 4, "a round's misses fill the room, two a layer behind each other");
        check(held() == kept + (lands ? 0 : 4), "the filled frames were not published");
    }
}

// A short round's end does not wait for the bulk copies another call left on the copy engine (a prompt's promotions, tens of ms):
// its routes and landings are on the host while such a copy is still under way.
void run_short_round_beside_copies() {
    DeviceContext device(0);
    const auto stream = device.stream;
    auto budget = open_vram_budget_source(0);
    constexpr std::size_t stride = 128 * 1024, kBulk = std::size_t{1} << 30;
    std::vector<std::uint8_t> bank(512 * stride);
    ExpertResidency cache({.layers = 1, .experts = 512, .top_k = 2}, {bank.data()}, stride, 2, 0);
    check(cache.resize(64, stream, *budget).frames >= 16, "no landing capacity");
    const PinnedHostBuffer from(kBulk);
    DeviceBuffer to(kBulk);
    cudaStream_t copying = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&copying, cudaStreamNonBlocking));
    const std::array<int, 4> routes{1, 3, 2, 3};
    const std::array<int, 3> landed{1, 2, 3};
    cache.before_round(stream, true);
    CUDA_CHECK(cudaMemcpyAsync(cache.route_log(), routes.data(), sizeof(routes), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(cache.landed_log(), landed.data(), sizeof(landed), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpyAsync(to.p, from.data(), kBulk, cudaMemcpyHostToDevice, copying)); // at least 15 ms on any link
    cache.enqueue_route_download(stream, 2);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const cudaError_t bulk = cudaStreamQuery(copying);
    cache.after_round(stream, 2, 0);
    CUDA_CHECK(cudaStreamSynchronize(copying));
    CUDA_CHECK(cudaStreamDestroy(copying));
    check(bulk == cudaErrorNotReady, "a short round's end waited for a bulk copy");
    check(cache.stats().landed == 3 && cache.stats().routed == 3, "the round's routes or landings did not arrive");
}

// A warm start copies registered records from their device address. The
// host address is refused where the two differ, since only some drivers
// copy from it (issue #120).
void run_registered() {
    DeviceContext device(0);
    const auto stream = device.stream;
    auto budget = open_vram_budget_source(0);
    constexpr std::size_t stride = 128 * 1024;
    constexpr std::uint32_t experts = 64;
    const ExpertLayout layout{.layers = 1, .experts = experts, .top_k = 2};
    RegisteredHostBuffer bank(experts * stride);
    for (std::uint32_t e = 0; e < experts; ++e) {
        std::memset(bank.data() + e * stride, static_cast<int>(e + 1), stride);
    }
    bank.pin();
    const auto address = [](const std::byte* p) { return reinterpret_cast<const std::uint8_t*>(p); };
    if (bank.data() != bank.device_data()) {
        bool refused = false;
        try {
            const ExpertResidency host(layout, {address(bank.data())}, stride, 2, 0);
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "a bank was accepted at a host address the device maps elsewhere");
    } else {
        std::puts("host and device addresses are equal here, the refusal is not checked");
    }
    ExpertResidency cache(layout, {address(bank.device_data())}, stride, 2, 0);
    check(cache.resize(8, stream, *budget).frames == 8, "no frames for the warm start");
    const ExpertResidency::SavedState state{.counts = std::vector<std::uint32_t>(experts, 1), .ranked = {5, 63, 0}};
    check(cache.warm_start(state, 16, 8, stream) == 3, "the warm start loaded another number of experts");
    std::vector<std::uint8_t> frame(stride);
    for (const std::uint32_t e : state.ranked) {
        const int at = cache.host_table()[e];
        check(at >= 0, "a warm-started expert has no frame");
        CUDA_CHECK(cudaMemcpyAsync(frame.data(), cache.frame_base(0) + at * cache.frame_pitch(0), stride,
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        check(std::all_of(frame.begin(), frame.end(), [&](std::uint8_t b) { return b == e + 1; }),
              "a frame holds other bytes than its record");
    }
}

// GPU memory shortages inside the cache's operations (expert_cache_shortage.h), with every record in RAM.
void run_shortages() {
    DeviceContext device(0);
    auto budget = open_vram_budget_source(0);
    constexpr std::size_t stride = 32 * 1024;
    constexpr std::uint32_t layers = 2, experts = 64;
    RegisteredHostBuffer bank(layers * experts * stride);
    const auto value = [](std::uint32_t key) { return static_cast<int>(key + 1); };
    for (std::uint32_t key = 0; key < layers * experts; ++key) { std::memset(bank.data() + key * stride, value(key), stride); }
    bank.pin();
    const auto* records = reinterpret_cast<const std::uint8_t*>(bank.device_data());
    ExpertResidency cache({.layers = layers, .experts = experts, .top_k = 4}, {records, records + experts * stride}, stride, 2, 0);
    check(cache.resize(48, device.stream, *budget).frames == 48, "no frames for the shortages");
    const auto calls = test::expert_shortage::sweep(
        {.cache = cache, .tier = nullptr, .stream = device.stream, .vram = *budget, .layers = layers, .experts = experts, .top_k = 4,
         .frames = 48, .fewer = 32, .record = stride, .matches = [&](const std::uint8_t* bytes, std::uint32_t key) {
             return std::all_of(bytes, bytes + stride, [&](std::uint8_t b) { return b == value(key); });
         }});
    std::printf("shortages at %llu calls of the expert cache: rebuilt after each\n", static_cast<unsigned long long>(calls));
}
} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) { return 77; }
    try {
        run();
        run_registered();
        run_refill();
        run_short_round_beside_copies();
        run_shortages();
        std::puts("PASS abandoned, rejected, shared and accepted expert landings, registered banks, refills without landings, a round beside copies");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
