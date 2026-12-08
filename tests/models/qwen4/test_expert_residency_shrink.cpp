// ExpertResidency::shrink_bytes on an unevenly mapped expert cache (GitHub #92's shape; code review 2026-11-28 CR-04).
// Synthetic: no model, one GPU with VMM (skips otherwise). Three record strides make three pools; a grow stopped by its
// growth limit after the first, smallest-stride pool leaves them uneven (that pool at its share of a large total, the
// others at a small one), so the pools map far fewer bytes than their frames at the average frame. The KV pool's growth
// took frames from such a cache at the average frame: the residency's even split then shrank the first pool and grew the
// others into the memory just freed, and the growth found no memory (an idle Engine answered 503). shrink_bytes must
// unmap at least the bytes asked for and never grow a pool.

#include "core/vram_budget.h"
#include "runtime/expert_offload/expert_residency.h"
#include "runtime/expert_offload/memory_plan.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using infernix::VramBudgetSource;
using infernix::runtime::expert_offload::ExpertLayout;
using infernix::runtime::expert_offload::ExpertResidency;
using infernix::runtime::expert_offload::GrowthLimit;
using infernix::runtime::expert_offload::growth_room;

constexpr std::uint64_t kKiB = 1024, kMiB = 1024 * kKiB;
constexpr std::uint32_t kLayers = 6, kExperts = 512;
// Two layers a stride: pools of 128 KiB, 1 MiB and 2 MiB frames (an average frame of 1,067 KiB).
const std::vector<std::uint64_t> kStrides{128 * kKiB, 128 * kKiB, kMiB, kMiB, 2 * kMiB, 2 * kMiB};

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

struct Cache {
    std::vector<std::uint8_t> bank = std::vector<std::uint8_t>(64); // never read: nothing is routed, nothing loads
    std::unique_ptr<ExpertResidency> residency;
};

// A cache of 100 frames a layer, then a grow towards 511 a layer that its growth limit stops after the first pool:
// that pool's frames reach their share (one more chunk of 64 MiB), the others keep 100 a layer.
Cache uneven(cudaStream_t stream, VramBudgetSource& vram) {
    Cache c;
    const ExpertLayout layout{.layers = kLayers, .experts = kExperts, .top_k = 8};
    c.residency = std::make_unique<ExpertResidency>(layout, std::vector<const std::uint8_t*>(kLayers, c.bank.data()),
                                                    2 * kMiB, 1, 0, kStrides);
    if (!c.residency->elastic()) { return c; }
    (void)c.residency->resize(100 * kLayers, stream, vram);
    const std::int64_t room = growth_room(vram.query(), GrowthLimit{});
    require(room > static_cast<std::int64_t>(512 * kMiB), "the device has room for the test's pools");
    // One chunk of the first pool fits; the second pool's first chunk does not.
    GrowthLimit limit;
    limit.reserve = static_cast<std::uint64_t>(room) - (64 + 32) * kMiB;
    const auto grown = c.residency->resize(511 * kLayers, stream, vram, limit);
    require(grown.short_of_room, "the grow did not stop part way");
    return c;
}

} // namespace

int main() {
    try {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
            std::printf("SKIP: no usable CUDA device\n");
            return 77;
        }
        cudaStream_t stream = nullptr;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) { throw std::runtime_error("stream"); }
        auto vram = infernix::open_vram_budget_source(0);
        constexpr std::uint64_t kWant = 256 * kMiB; // the KV pool's growth

        // The defect's mechanism: frames at the average frame, one chunk a pool over (the rule grow_kv and
        // ExpertOffload::take_frames used), free less than the growth on the uneven cache.
        {
            Cache c = uneven(stream, *vram);
            if (!c.residency->elastic()) {
                std::printf("SKIP: no VMM on this device\n");
                return 77;
            }
            ExpertResidency& r = *c.residency;
            const std::uint64_t before = r.pool_bytes();
            const std::uint64_t at_average = static_cast<std::uint64_t>(r.frames()) * r.frame_bytes();
            std::printf("uneven cache: %u frames in %llu MiB (%llu MiB at the average frame)\n", r.frames(),
                        static_cast<unsigned long long>(before / kMiB), static_cast<unsigned long long>(at_average / kMiB));
            require(at_average > before + 3 * 64 * kMiB, "the cache is not uneven beyond the old rule's margin");
            const auto give = static_cast<std::uint32_t>((kWant + r.pools() * ExpertResidency::kChunkBytes +
                                                          r.frame_bytes() - 1) / r.frame_bytes());
            (void)r.resize(r.frames() - give, stream, *vram);
            const std::uint64_t after = r.pool_bytes();
            const std::int64_t freed  = static_cast<std::int64_t>(before) - static_cast<std::int64_t>(after);
            std::printf("the average-frame rule: gave %u frames, the pools unmapped %lld MiB of the %llu MiB needed\n", give,
                        static_cast<long long>(freed / static_cast<std::int64_t>(kMiB)),
                        static_cast<unsigned long long>(kWant / kMiB));
            require(freed < static_cast<std::int64_t>(kWant),
                    "the average-frame rule freed the growth: this cache does not reproduce the defect");
        }

        // shrink_bytes on the same uneven cache: at least the growth unmapped, and no pool grew.
        {
            Cache c = uneven(stream, *vram);
            ExpertResidency& r = *c.residency;
            const std::uint64_t before = r.pool_bytes();
            const std::uint32_t frames = r.frames();
            const auto shrunk = r.shrink_bytes(kWant, stream, *vram);
            std::printf("shrink_bytes: %llu MiB unmapped (%u -> %u frames)\n",
                        static_cast<unsigned long long>(shrunk.freed / kMiB), frames, shrunk.frames);
            require(!shrunk.lent, "nothing is lent, yet the shrink did not run");
            require(shrunk.freed >= kWant, "shrink_bytes freed less than it was asked for");
            require(shrunk.freed == before - r.pool_bytes(), "shrink_bytes reported other bytes than the pools gave");
            require(shrunk.frames < frames && shrunk.frames == r.frames(), "shrink_bytes reported the wrong frames");
            // Not grossly more than asked: each pool gives whole chunks, one more at most past the shortfall.
            require(shrunk.freed <= kWant + r.pools() * ExpertResidency::kChunkBytes + 64 * kMiB,
                    "shrink_bytes gave far more than the growth");
            // Asking for nothing moves nothing.
            const auto none = r.shrink_bytes(0, stream, *vram);
            require(none.freed == 0 && none.frames == r.frames(), "a zero-byte shrink moved frames");
        }
        cudaStreamDestroy(stream);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("expert residency shrink checks passed\n");
    return 0;
}
