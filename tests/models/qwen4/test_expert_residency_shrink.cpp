// ExpertResidency's grow and shrink_bytes after a grow that stopped part way (GitHub #92's shape; code review 2026-11-28
// CR-04). Synthetic: no model, one GPU with VMM (skips otherwise). Three record strides make three pools. A grow used to
// fill the pools one after another, so a growth limit that stopped it after the first, smallest-stride pool left them
// uneven (that pool at its share of a large total, the others at a small one): the pools mapped far fewer bytes than
// their frames at the average frame, the KV pool's growth took frames from such a cache at the average frame, the even
// split grew the under-share pools into the memory just freed, and the growth found no memory (an idle Engine answered
// 503). Now the pools rise through even levels together: a stopped grow leaves every pool at one level's share, and the
// last pool grows too. shrink_bytes must still unmap at least the bytes asked for and never grow a pool. ElasticFrames::fund
// leaves the frames another use must be able to borrow (Mistral 5's image encoder): a growth that needs more is refused.

#include "core/vram_budget.h"
#include "runtime/expert_offload/elastic_frames.h"
#include "runtime/expert_offload/elastic_kv.h"
#include "runtime/expert_offload/expert_residency.h"
#include "runtime/expert_offload/memory_plan.h"

#include <cuda_runtime.h>

#include <array>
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

// A cache of 100 frames a layer, then a grow towards 511 a layer that its growth limit stops part way: room for one
// chunk and a half (the pools filled one after another stopped after the first pool's chunk).
Cache stopped_grow(cudaStream_t stream, VramBudgetSource& vram, std::uint64_t room_chunks = 1) {
    Cache c;
    const ExpertLayout layout{.layers = kLayers, .experts = kExperts, .top_k = 8};
    c.residency = std::make_unique<ExpertResidency>(layout, std::vector<const std::uint8_t*>(kLayers, c.bank.data()),
                                                    2 * kMiB, 1, 0, kStrides);
    if (!c.residency->elastic()) { return c; }
    (void)c.residency->resize(100 * kLayers, stream, vram);
    const std::int64_t room = growth_room(vram.query(), GrowthLimit{});
    require(room > static_cast<std::int64_t>(1024 * kMiB), "the device has room for the test's pools");
    // `room_chunks` chunks fit; the next does not.
    GrowthLimit limit;
    limit.reserve = static_cast<std::uint64_t>(room) - (64 * room_chunks + 32) * kMiB;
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

        // A stopped grow leaves the pools even: their frames are what one even split of their count gives (that split's
        // bytes within a chunk a pool of the bytes mapped). Filled one pool after another, the 1-chunk stop left the first
        // pool at 1,022 frames and the others at 200 (1,422 frames in 832 MiB, 1,536 MiB as an even split), and the
        // 6-chunk stop left the 2 MiB pool where it started.
        for (const std::uint64_t room_chunks : {std::uint64_t{1}, std::uint64_t{6}}) {
            Cache c = stopped_grow(stream, *vram, room_chunks);
            if (!c.residency->elastic()) {
                std::printf("SKIP: no VMM on this device\n");
                return 77;
            }
            ExpertResidency& r     = *c.residency;
            const std::uint64_t mapped = r.pool_bytes();
            const std::uint64_t even   = r.bytes_for_frames(r.frames());
            const std::uint64_t slack  = r.pools() * ExpertResidency::kChunkBytes;
            std::printf("grow stopped after %llu chunk(s): %u frames in %llu MiB (%llu MiB as an even split)\n",
                        static_cast<unsigned long long>(room_chunks), r.frames(),
                        static_cast<unsigned long long>(mapped / kMiB), static_cast<unsigned long long>(even / kMiB));
            require(r.frames() > 100 * kLayers, "the stopped grow added no frames");
            require(even <= mapped + slack && mapped <= even + slack, "a stopped grow left the pools uneven");
            // The frames at the average frame stay near the bytes mapped, so frames taken at the average free them.
            const std::uint64_t at_average = static_cast<std::uint64_t>(r.frames()) * r.frame_bytes();
            require(at_average <= mapped + slack, "a stopped grow left more frames than its bytes hold");
        }

        // A fixed KV floor backs two planes with a hole between them. Top-up fills that hole
        // one chunk at a time, so a spill can return either chunk without disturbing the floor.
        {
            using namespace infernix::runtime::expert_offload;
            constexpr std::array<std::uint8_t, 7> floor{1, 1, 1, 0, 0, 1, 1};
            constexpr std::array<std::uint8_t, 7> full{1, 1, 1, 1, 1, 1, 1};
            infernix::VmmRange range(0, floor.size() * kKvChunkBytes, kKvChunkBytes);
            require(map_kv_chunks(range, floor, stream, KvMapping::FixedFloor), "KV floor did not fit");
            require(range.mapped_bytes() == 5 * kKvChunkBytes && !range.mapped(3) && !range.mapped(4),
                    "KV floor backed a hole");
            auto* marker = static_cast<std::uint8_t*>(range.base()) + 3 * kKvChunkBytes - 1;
            require(cudaMemsetAsync(marker, 0x5a, 1, stream) == cudaSuccess, "write KV floor marker");
            require(map_kv_chunks(range, full, stream), "KV top-up did not fit");
            require(cudaStreamSynchronize(stream) == cudaSuccess, "KV top-up did not finish");
            bool refused = false;
            try { range.unmap(1); } catch (const std::logic_error&) { refused = true; }
            require(refused, "allowed a partial unmap of the fixed KV floor");
            std::array<std::uint8_t, 2> bytes{};
            require(cudaMemcpy(bytes.data(), marker, bytes.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                        bytes[0] == 0x5a && bytes[1] == 0,
                    "top-up changed the KV floor or failed to zero a new chunk");
            range.unmap(4);
            range.unmap(3);
            require(range.mapped_bytes() == 5 * kKvChunkBytes, "top-up rollback changed the KV floor size");
            for (std::size_t c = 0; c < floor.size(); ++c) {
                require(range.mapped(c) == (floor[c] != 0), "top-up rollback changed the KV floor mapping");
            }
        }

        // shrink_bytes after a stopped grow: at least the growth unmapped, and no pool grew.
        {
            Cache c = stopped_grow(stream, *vram, 6);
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
        // While a lease holds frames a resize changes nothing and says so, so that no caller reports one.
        {
            Cache c = stopped_grow(stream, *vram, 6);
            ExpertResidency& r = *c.residency;
            const std::uint32_t frames = r.frames();
            const cudaStream_t writers[] = {stream};
            auto lease = r.lend(8 * kMiB, stream, writers);
            const auto refused = r.resize(frames / 2, stream, *vram);
            require(refused.lent && refused.frames == frames && r.frames() == frames, "a resize beside a loan did not say it was refused");
            r.give_back(lease, stream);
            require(!r.resize(frames / 2, stream, *vram).lent && r.frames() < frames, "the resize after the loan's return did not run");
        }
        // A KV growth paid from the frames stops at their floor, whole chunks counted, and a refused one gives back what it took.
        {
            namespace eo = infernix::runtime::expert_offload;
            Cache c            = stopped_grow(stream, *vram, 6);
            ExpertResidency& r = *c.residency;
            const std::uint32_t before = r.frames(), floor = before - before / 4;
            eo::ElasticFrames frames(r, *vram, {});
            // No more frames than there are: nothing counts as spare, and the growth must come from the frames.
            frames.start({.elastic = true, .frame_bytes = r.frame_bytes(), .max_frames = before}, 0, 1e9, floor);
            const std::uint64_t above = r.pool_bytes() - r.bytes_for_frames(floor);
            std::uint64_t mapped      = 0;
            std::string why;
            const auto fund = [&](std::uint64_t bytes) {
                return frames.fund(bytes, [&] { mapped += bytes; return true; }, [&] { return mapped; }, stream,
                                   [&](const char* reason, const std::string&, bool) { why = reason; });
            };
            require(!fund(above + 256 * kMiB) && mapped == 0, "a growth took frames below the floor");
            require(why.find("must keep") != std::string::npos, "the refusal does not name the floor: " + why);
            require(r.frames() >= floor, "a refused growth left fewer frames than the floor");
            require(fund(ExpertResidency::kChunkBytes) && mapped == ExpertResidency::kChunkBytes && r.frames() >= floor && r.frames() < before,
                    "a growth above the floor was refused");
        }
        cudaStreamDestroy(stream);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("expert residency shrink checks passed\n");
    return 0;
}
