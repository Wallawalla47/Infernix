#pragma once

// A GPU memory shortage at every CUDA call of the expert cache's operations (runtime/expert_offload/expert_residency.h): rounds
// that admit and evict, a loan and its return, a shrink and a growth. Synthetic records on one GPU, no model. After each:
//
//   whoever drops the exception, the next operation reports the shortage, unless the cache is whole;
//   rebuilt (ExpertResidency::rebuild), every frame the device's table names holds its expert's record, nothing is lent, and a
//   lease from before is no longer anybody's; the same operations then run through and leave the frames right;
//   a second shortage inside the rebuild leaves a cache that is empty or whole, never a wrong one.

#include "core/device.h"
#include "core/vram_budget.h"
#include "runtime/expert_offload/expert_residency.h"
#include "runtime/expert_offload/host_expert_tier.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::test::expert_shortage {

namespace offload = runtime::expert_offload;

struct Case {
    offload::ExpertResidency& cache;
    offload::HostExpertTier* tier; // null: every record in RAM
    cudaStream_t stream;
    VramBudgetSource& vram;
    std::uint32_t layers, experts, top_k;
    std::uint32_t frames, fewer;  // the cache's, and a shrink's
    std::uint64_t record;         // bytes
    std::function<bool(const std::uint8_t* bytes, std::uint32_t key)> matches;
};

inline void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error("expert cache shortage: " + what); }
}

// One decode round over random routes, columns 0 and 1.
inline void round(const Case& c, std::mt19937& random) {
    constexpr std::int32_t kColumns = 2;
    c.cache.before_round(c.stream, true);
    std::vector<std::int32_t> routes(c.cache.route_stride() * c.layers, 0);
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        for (std::uint32_t i = 0; i < c.top_k * kColumns; ++i) {
            // Half of the picks from a few experts, so that some become worth an admission.
            const std::uint32_t range = (random() & 1U) != 0 ? c.experts / 8 : c.experts;
            routes[l * c.cache.route_stride() + i] = static_cast<std::int32_t>(random() % range);
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(c.cache.route_log(), routes.data(), routes.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, c.stream));
    c.cache.enqueue_route_download(c.stream, kColumns);
    CUDA_CHECK(cudaStreamSynchronize(c.stream));
    c.cache.after_round(c.stream, kColumns, 4);
}

inline void operations(const Case& c, std::mt19937& random, offload::ExpertResidency::FrameLease& lease) {
    for (int i = 0; i < 3; ++i) { round(c, random); }
    const cudaStream_t writers[] = {c.stream};
    lease = c.cache.lend(c.frames / 3 * c.cache.lend_pitch(), c.stream, writers);
    CUDA_CHECK(cudaMemsetAsync(lease.memory.data, 0xEE, lease.memory.bytes, c.stream)); // the borrower's
    round(c, random);
    c.cache.give_back(lease, c.stream);
    round(c, random);
    (void)c.cache.resize(c.fewer, c.stream, c.vram);
    round(c, random);
    (void)c.cache.resize(c.frames, c.stream, c.vram);
    for (int i = 0; i < 2; ++i) { round(c, random); }
}

// Reads the device's table as the next round would, and every frame it names.
inline std::uint32_t verify(const Case& c, const std::string& when) {
    c.cache.publish_promotions();
    c.cache.before_round(c.stream);
    if (c.tier != nullptr) { c.tier->end_round(); }
    const std::uint32_t keys = c.layers * c.experts;
    std::vector<std::int32_t> table(keys);
    CUDA_CHECK(cudaMemcpyAsync(table.data(), c.cache.table(0), keys * sizeof(std::int32_t), cudaMemcpyDeviceToHost, c.stream));
    CUDA_CHECK(cudaStreamSynchronize(c.stream));
    std::set<std::int32_t> used;
    std::vector<std::uint8_t> bytes(c.record);
    std::uint32_t resident = 0;
    for (std::uint32_t key = 0; key < keys; ++key) {
        if (table[key] < 0) { continue; }
        ++resident;
        require(static_cast<std::uint32_t>(table[key]) < c.cache.frames(), when + ": the table names a frame past the cache");
        require(used.insert(table[key]).second, when + ": two experts name one frame");
        const std::uint32_t layer = key / c.experts;
        CUDA_CHECK(cudaMemcpyAsync(bytes.data(), c.cache.frame_base(layer) + static_cast<std::uint64_t>(table[key]) * c.cache.frame_pitch(layer),
                                   c.record, cudaMemcpyDeviceToHost, c.stream));
        CUDA_CHECK(cudaStreamSynchronize(c.stream));
        require(c.matches(bytes.data(), key), when + ": expert " + std::to_string(key) + " is read from a frame that holds something else");
    }
    if (c.tier != nullptr) { c.tier->controller().check(); }
    return resident;
}

// Returns the CUDA calls swept.
inline std::uint64_t sweep(const Case& c) {
    std::mt19937 random(12251);
    offload::ExpertResidency::FrameLease lease;
    operations(c, random, lease);
    require(verify(c, "before the sweep") != 0, "no expert was admitted");
    const auto recover = [&](const std::string& when) {
        c.cache.forget_loans();
        if (c.tier != nullptr) { c.cache.abandon_round(); }
        const bool held = lease.valid();
        c.cache.give_back(lease, c.stream);
        require(!lease.valid(), when + ": a lease from before is still " + (held ? "held" : "made"));
        require(c.cache.rebuild(c.stream), when + ": the cache could not be rebuilt");
        require(!c.cache.half_changed() && c.cache.stats().lent_frames == 0, when + ": rebuilt, yet half changed or lent");
    };
    std::uint64_t fault = 1;
    for (;; ++fault) {
        const std::string when = "a shortage at call " + std::to_string(fault);
        bool failed            = false;
        infernix::testing::arm_memory_exhausted_here(fault);
        try {
            operations(c, random, lease);
        } catch (const DeviceMemoryExhausted&) { failed = true; }
        infernix::testing::arm_memory_exhausted_here(0);
        if (!failed) { break; }
        require(settle_after_memory_exhausted(), when + ": the device did not settle");
        // Dropped by its caller, as a release drops one.
        bool reported = false;
        try {
            (void)verify(c, when + ", dropped");
        } catch (const DeviceMemoryExhausted&) { reported = true; }
        require(reported == c.cache.half_changed(), when + ": the next operation did not say what the cache is");
        recover(when);
        (void)verify(c, when + ", rebuilt");
        operations(c, random, lease);
        (void)verify(c, when + ", after more work");
    }
    // The shortage is not over when the cache is rebuilt.
    for (std::uint64_t again = 1; again <= 12; ++again) {
        const std::string when = "a shortage at call " + std::to_string(again) + " of the rebuild";
        infernix::testing::arm_memory_exhausted_here(again);
        recover(when);
        infernix::testing::arm_memory_exhausted_here(0);
        (void)verify(c, when);
    }
    operations(c, random, lease);
    require(verify(c, "at the end") != 0, "no expert came back");
    return fault - 1;
}

} // namespace infernix::test::expert_shortage
