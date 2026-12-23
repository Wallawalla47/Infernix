// copy_device_ranges and zero_device_ranges against the same moves applied on the host: every destination holds its
// source's bytes (or zeros) and every other byte of the allocation is unchanged. The ranges pass one launch's
// kRangesPerLaunch, their sizes run from one 16-byte word to several tiles with every remainder of a tile and of the
// unrolled words, and some are empty, misaligned or not a whole number of words (the driver's calls).
#include "core/device.h"
#include "core/range_batch.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

namespace {

constexpr int kSkip = 77;

struct Placed {
    std::size_t source = 0, destination = 0, bytes = 0;
};

// `count` ranges laid out with gaps between them, sources and destinations in two shuffled halves of the allocation.
std::vector<Placed> place(std::size_t count, bool words_only, std::mt19937& rng, std::size_t& total) {
    static constexpr std::size_t kSizes[] = {16, 48, 512, 4096, 16384, 16400, 32752, 32768, 32784, 65536, 100000, 131072, 200016};
    std::vector<Placed> out(count);
    for (Placed& range : out) {
        range.bytes = kSizes[rng() % std::size(kSizes)] + 16 * (rng() % 300);
        range.bytes -= range.bytes % 16;
        if (!words_only && rng() % 7 == 0) { range.bytes = 0; }
        if (!words_only && rng() % 7 == 0) { range.bytes += 1 + rng() % 15; }
    }
    std::size_t at        = 0;
    const auto lay = [&](std::size_t Placed::* place_at) {
        std::vector<std::size_t> order(count);
        for (std::size_t i = 0; i < count; ++i) { order[i] = i; }
        std::shuffle(order.begin(), order.end(), rng);
        for (const std::size_t i : order) {
            at += 16 * (1 + rng() % 4); // a gap no range may write
            out[i].*place_at = at + (!words_only && rng() % 9 == 0 ? 4 : 0);
            at += (out[i].bytes + 4 + 15) / 16 * 16;
        }
    };
    lay(&Placed::source);
    lay(&Placed::destination);
    total = at + 64;
    return out;
}

int check(std::size_t count, bool words_only, unsigned seed, cudaStream_t stream) {
    std::mt19937 rng(seed);
    std::size_t total                 = 0;
    const std::vector<Placed> ranges = place(count, words_only, rng, total);
    std::vector<std::uint8_t> host(total);
    for (auto& byte : host) { byte = static_cast<std::uint8_t>(1 + rng() % 255); } // never zero: a clear is seen
    std::uint8_t* device = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device), total));
    int failures      = 0;
    const auto differ = [&](const std::vector<std::uint8_t>& expected, const char* what) {
        std::vector<std::uint8_t> got(total);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(got.data(), device, total, cudaMemcpyDeviceToHost));
        const auto at = std::mismatch(got.begin(), got.end(), expected.begin());
        if (at.first != got.end()) {
            ++failures;
            std::cerr << what << " of " << count << " ranges (seed " << seed << ") differs from the host's at byte "
                      << at.first - got.begin() << " of " << total << '\n';
        }
    };
    {
        std::vector<infernix::DeviceRangeCopy> copies;
        std::vector<std::uint8_t> expected = host;
        for (const Placed& range : ranges) {
            copies.push_back({device + range.destination, device + range.source, range.bytes});
            std::memcpy(expected.data() + range.destination, host.data() + range.source, range.bytes);
        }
        CUDA_CHECK(cudaMemcpy(device, host.data(), total, cudaMemcpyHostToDevice));
        infernix::copy_device_ranges(copies, stream);
        differ(expected, "a copy");
    }
    {
        std::vector<infernix::DeviceRange> cleared;
        std::vector<std::uint8_t> expected = host;
        for (const Placed& range : ranges) {
            cleared.push_back({device + range.destination, range.bytes});
            std::memset(expected.data() + range.destination, 0, range.bytes);
        }
        CUDA_CHECK(cudaMemcpy(device, host.data(), total, cudaMemcpyHostToDevice));
        infernix::zero_device_ranges(cleared, stream);
        differ(expected, "a clear");
    }
    CUDA_CHECK(cudaFree(device));
    return failures;
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { return kSkip; }
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    int failures = 0;
    for (const bool words_only : {true, false}) {
        failures += check(1, words_only, 1, stream);
        failures += check(50, words_only, 2, stream);
        failures += check(infernix::kRangesPerLaunch, words_only, 3, stream);
        failures += check(infernix::kRangesPerLaunch + 1, words_only, 4, stream);
        failures += check(3 * infernix::kRangesPerLaunch - 5, words_only, 5, stream);
    }
    infernix::copy_device_ranges({}, stream);
    infernix::zero_device_ranges({}, stream);
    CUDA_CHECK(cudaStreamDestroy(stream));
    if (failures != 0) {
        std::cerr << "range batch test failed\n";
        return 1;
    }
    return 0;
}
