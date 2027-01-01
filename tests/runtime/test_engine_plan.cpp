// Engine::plan's shared steps (runtime/engine/engine_plan.h): a plan resolves a capacity curve against the
// free memory less the weights exactly as a start does (resolve_kv_capacity), refuses in the start's own
// words, keeps its first refusal, takes the start's expert-pool slack off its frames and its weights' pool
// beside the arena, totals its RAM, and finds the largest --max-context a start accepts. Pure: no GPU.

#include "core/evictable_weight_pool.h"
#include "core/host_memory.h"
#include "core/released_memory.h"
#include "core/vram_budget.h"
#include "runtime/engine/engine_plan.h"
#include "runtime/engine/kv_capacity.h"
#include "runtime/expert_offload/memory_plan.h"

#include <cstdint>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::runtime;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

std::string refusal_of(const KvCapacityPolicy& policy, const SequenceCapacityCurve& curve, std::size_t free_bytes,
                       std::size_t headroom) {
    try {
        (void)resolve_kv_capacity(policy, curve, free_bytes, headroom);
    } catch (const std::invalid_argument& error) { return error.what(); }
    return {};
}

// A Qwen3.5-like family of curves: 64-token page groups, a fixed part and a per-page part, the smallest
// capacity one lane's context (at least one page per lane).
SequenceCapacityCurve curve_for(std::uint32_t context, std::uint32_t lanes) {
    const std::uint32_t pages = (context + 63U) / 64U;
    const std::uint32_t least = pages > lanes ? pages : lanes;
    return SequenceCapacityCurve{
        .main_page_tokens                     = 64,
        .minimum_main_page_groups             = least,
        .maximum_main_page_groups             = least * lanes + 64,
        .minimum_device_reservation_bytes     = 4000 + 100ULL * least,
        .bytes_per_additional_main_page_group = 100,
    };
}

} // namespace

// Memory of a server that will have stopped (EnginePlanRelease): what the readings make of it.
int test_released_memory() {
    using namespace infernix;
    constexpr std::uint64_t kMiB = 1ULL << 20;
    int failures = 0;
    // Windows, the figures of an RTX 5090 beside a loaded Mistral 5 Nano (2026-12-29): the budget and cudaMemGetInfo do not
    // move with the other process, NVML does.
    VramSnapshot card;
    card.device_total  = 32580 * kMiB;
    card.device_free   = 31100 * kMiB;
    card.has_budget    = true;
    card.physical_used = 31583 * kMiB;
    card.physical_free = 605 * kMiB;
    VramSnapshot now = card;
    settle_free_memory(now, true, 0);
    failures += check(now.device_free == 605 * kMiB, "without a release the other server's memory is used");
    VramSnapshot part = card;
    settle_free_memory(part, true, 20000 * kMiB);
    failures += check(part.device_free == 20605 * kMiB && part.physical_used == 11583 * kMiB,
                      "what other programs hold beside the release still counts as used");
    VramSnapshot all = card;
    settle_free_memory(all, true, 31729 * kMiB); // more than NVML counts in use, as that server reported
    failures += check(all.device_free == 31100 * kMiB && all.physical_used == 0 && all.physical_free == 32188 * kMiB,
                      "a release is at most what is in use, and free memory at most the budget's");
    // Linux: cudaMemGetInfo counts every process.
    VramSnapshot other = card;
    other.has_budget   = false;
    other.device_free  = 700 * kMiB;
    settle_free_memory(other, true, 20000 * kMiB);
    failures += check(other.device_free == 20605 * kMiB, "without a budget the release adds to cudaMemGetInfo's figure");
    other.device_free = 700 * kMiB;
    settle_free_memory(other, false, 40000 * kMiB);
    failures += check(other.device_free == card.device_total, "...up to the device's memory");

    HostMemorySnapshot host;
    host.total_physical     = 98000 * kMiB;
    host.available_physical = 4000 * kMiB;
    host.available_commit   = 160000 * kMiB;
    HostMemorySnapshot freed = host;
    count_released_memory(freed, 77000 * kMiB);
    failures += check(freed.available_physical == 81000 * kMiB && freed.available_commit == 237000 * kMiB,
                      "released RAM is available, and can be committed again");
    count_released_memory(host, 200000 * kMiB);
    failures += check(host.available_physical == host.total_physical, "...at most all of it");

    // The first scope exits while a later scope on another thread is still active.
    std::promise<void> entered, leave;
    std::future<bool> peer;
    {
        ScopedReleasedMemory first(100, 200);
        peer = std::async(std::launch::async, [&] {
            const bool clean = released_ram_bytes() == 0 && released_vram_bytes() == 0;
            ScopedReleasedMemory second(300, 400);
            entered.set_value();
            leave.get_future().wait();
            return clean && released_vram_bytes() == 300 && released_ram_bytes() == 400;
        });
        entered.get_future().wait();
        try {
            ScopedReleasedMemory nested(0, 0);
            failures += check(!released_ram_bytes() && !released_vram_bytes(), "a zero release inherited credit");
            throw 1;
        } catch (int) {}
        failures += check(released_ram_bytes() == 200 && released_vram_bytes() == 100, "another plan changed the release");
    }
    leave.set_value();
    failures += check(peer.get() && !released_vram_bytes() && !released_ram_bytes(), "overlapping plans leaked credit");

    // The live reading takes it while the scope lasts, and only then.
    {
        const ScopedReleasedMemory scope(0, ~std::uint64_t{0});
        const HostMemorySnapshot live = host_memory_snapshot();
        failures += check(live.available_physical == live.total_physical, "a plan's Host reading leaves the release out");
    }
    failures += check(released_ram_bytes() == 0 && released_vram_bytes() == 0, "a release outlives its plan");
    return failures;
}

int main() {
    int failures = test_released_memory();

    // ---- an automatic capacity that fits: the start's resolution, and the device totals ----
    {
        EnginePlan plan;
        plan.vram.weights_bytes          = 20000;
        const SequenceCapacityCurve curve = curve_for(8192, 1); // 128 pages: 16,800 bytes at least
        const std::size_t free_bytes     = planned_free_after_weights(60000, plan.vram.weights_bytes);
        failures += check(free_bytes == 40000, "the free memory a start sizes against excludes the weights");
        const auto resolved = plan_capacity(plan, KvCapacityPolicy::automatic(), curve, free_bytes, 1000);
        const auto start    = resolve_kv_capacity(KvCapacityPolicy::automatic(), curve, free_bytes, 1000);
        failures += check(resolved && resolved->main_page_groups == start.main_page_groups &&
                              resolved->runtime_reservation_bytes == start.runtime_reservation_bytes,
                          "a plan resolves the capacity a start resolves");
        failures += check(plan.fits && plan.error.empty(), "a fitting capacity leaves the plan fitting");
        failures += check(plan.vram.kv_tokens == start.resolved_tokens && plan.vram.headroom_bytes == 1000 &&
                              plan.vram.minimum_reservation_bytes == curve.minimum_device_reservation_bytes &&
                              plan.vram.bytes_per_page_group == 100U && plan.vram.page_group_tokens == 64U,
                          "the curve and the resolution are recorded");
        failures += check(plan.vram.planned_bytes == 20000 + start.runtime_reservation_bytes &&
                              plan.vram.left_bytes == free_bytes - start.runtime_reservation_bytes - 1000,
                          "planned bytes and what is left beside the headroom");
    }

    // ---- an automatic capacity that does not fit: the start's own refusal ----
    {
        EnginePlan plan;
        plan.vram.weights_bytes          = 20000;
        const SequenceCapacityCurve curve = curve_for(65536, 1); // 1,024 pages: 106,400 bytes at least
        const auto resolved = plan_capacity(plan, KvCapacityPolicy::automatic(), curve, 40000, 1000);
        failures += check(!resolved && !plan.fits, "a capacity beyond the free memory does not fit");
        failures += check(plan.error == refusal_of(KvCapacityPolicy::automatic(), curve, 40000, 1000) &&
                              !plan.error.empty(),
                          "the plan's error is the start's refusal");
        failures += check(plan.vram.kv_tokens == 0 && plan.vram.left_bytes == 0 &&
                              plan.vram.planned_bytes == 20000 + curve.minimum_device_reservation_bytes,
                          "a refused capacity plans the smallest reservation and leaves nothing");
        failures += check(plan.vram.shortfall && plan.vram.shortfall->required_bytes == curve.minimum_device_reservation_bytes &&
                              plan.vram.shortfall->headroom_bytes == 1000 && plan.vram.shortfall->available_bytes == 40000,
                          "a refused capacity reports its shortfall's figures");
    }

    // ---- the draft screen and a LoRA adapter beside the weights: in planned_bytes, both ways ----
    {
        EnginePlan plan;
        plan.vram.weights_bytes      = 20000;
        plan.vram.draft_screen_bytes = 3000;
        plan.vram.adapter_bytes      = 2000;
        plan.vram.dspine_head_write_bytes = 700;
        const SequenceCapacityCurve curve = curve_for(8192, 1);
        // A start's free memory after the weights also excludes them (allocated before the KV sizing).
        const std::size_t free_bytes = planned_free_after_weights(60000, plan.vram.weights_bytes, 5000);
        failures += check(free_bytes == 35000, "the free memory a start sizes against excludes the screen and adapter");
        const auto resolved = plan_capacity(plan, KvCapacityPolicy::automatic(), curve, free_bytes, 1000);
        failures += check(resolved && plan.vram.planned_bytes == 20000 + 3000 + 700 + 2000 + resolved->runtime_reservation_bytes,
                          "planned bytes: weights, screen, DSpine table, adapter and the reservation");
        EnginePlan refused;
        refused.vram.weights_bytes = 20000;
        refused.vram.adapter_bytes = 2000;
        const SequenceCapacityCurve large = curve_for(65536, 1);
        (void)plan_capacity(refused, KvCapacityPolicy::automatic(), large, 40000, 1000);
        failures += check(!refused.fits &&
                              refused.vram.planned_bytes == 20000 + 2000 + large.minimum_device_reservation_bytes,
                          "a refused plan counts the adapter beside the smallest reservation");
    }

    // ---- an explicit capacity carries no headroom; the first refusal is kept ----
    {
        EnginePlan plan;
        const SequenceCapacityCurve curve = curve_for(8192, 1);
        const auto resolved =
            plan_capacity(plan, KvCapacityPolicy::explicit_capacity(8192), curve, 16800, 5000);
        failures += check(resolved && resolved->main_page_groups == 128 && plan.vram.headroom_bytes == 0,
                          "an explicit capacity resolves without headroom, as a start's does");
        plan_refuse(plan, "first");
        plan_refuse(plan, "second");
        failures += check(!plan.fits && plan.error == "first", "the first refusal is the plan's error");
    }

    // ---- what a start keeps off its expert frames, which the plan's frames leave off too ----
    {
        constexpr std::uint64_t kChunk = 64ULL << 20;
        // A GGUF import's layers of three record sizes: three pools, three chunks of slack in average frames.
        const std::uint64_t strides[] = {6'291'456, 5'242'880, 6'291'456, 4'194'304, 5'242'880};
        failures += check(expert_offload::frame_pool_layers(strides) == std::vector<std::uint32_t>{1, 2, 2},
                          "one pool per distinct record stride, in increasing stride order, with its layers");
        // 192 MiB in frames of their mean stride (5,452,596 bytes): 36 whole frames.
        failures += check(expert_offload::pool_slack_frames(3, kChunk, 5'452'596) == 36,
                          "one chunk of slack per pool, in average frames");
        // One record size: one pool, whose last chunk still rounds up (64 MiB in 7 MiB frames: 9).
        const std::uint64_t nvfp4[] = {7'340'032, 7'340'032, 7'340'032};
        failures += check(expert_offload::frame_pool_layers(nvfp4) == std::vector<std::uint32_t>{3} &&
                              expert_offload::pool_slack_frames(1, kChunk, 7'340'032) == 9,
                          "one record size: one pool and its chunk of slack");
        failures += check(expert_offload::pool_slack_frames(3, kChunk, 0) == 0, "no frame size: no slack");
    }

    // ---- the frames a start's pools back of its sized frames, which the plan reports ----
    {
        // Pools over 48 layers of 512 experts (the IQ3_S Flash-Next artifact's, whose layers' records differ in size)
        // back the same count a layer, so 12,710 sized frames back 264 x 48 = 12,672 (its Linux start, 2026-12-07)
        // and 12,722 back 12,720 (its Windows start).
        const std::uint32_t iq3[] = {16, 24, 8};
        failures += check(expert_offload::backed_pool_frames(12'710, iq3, 512) == 12'672 &&
                              expert_offload::backed_pool_frames(12'722, iq3, 512) == 12'720,
                          "several pools back a multiple of the layers");
        const std::uint32_t limits[] = {16 * 512 - 1, 24 * 512 - 1, 8 * 512 - 1};
        failures += check(expert_offload::split_pool_frames(12'710, iq3, limits) ==
                              std::vector<std::uint32_t>{16 * 264, 24 * 264, 8 * 264},
                          "each pool takes its layers' share");
        // A pool's share past its limit (every expert but one) stops there.
        failures += check(expert_offload::split_pool_frames(48 * 600, iq3, limits) ==
                              std::vector<std::uint32_t>{16 * 512 - 1, 24 * 512 - 1, 8 * 512 - 1},
                          "a pool takes at most its limit");
        // One pool backs every frame up to its limit.
        const std::uint32_t one[] = {48};
        failures += check(expert_offload::backed_pool_frames(9'235, one, 512) == 9'235 &&
                              expert_offload::backed_pool_frames(30'000, one, 512) == 48 * 512 - 1,
                          "one pool backs every sized frame, up to its limit");
    }

    // ---- --vision-offload on: the weights' pool beside the arena, and its pinned tail mirror ----
    {
        constexpr std::size_t kChunk = EvictableWeightPool::kChunkBytes;
        // The pool maps the arena in whole chunks; an overlay window borrows evicted chunks, nothing more.
        failures += check(EvictableWeightPool::mapped_bytes(10 * kChunk + 5) == 11 * kChunk &&
                              EvictableWeightPool::mapped_bytes(10 * kChunk) == 10 * kChunk,
                          "the weights' pool maps the arena in whole chunks");
        failures += check(planned_free_after_weights(100 * kChunk, 10 * kChunk + 5,
                                                     EvictableWeightPool::mapped_bytes(10 * kChunk + 5) -
                                                         (10 * kChunk + 5)) == 89 * kChunk,
                          "a plan sizes beside the pool's chunks, not beside a window's staging");
        // The loader starts the evictable tail on a chunk (Binder::finish), so the mirror is the whole tail.
        failures += check(EvictableWeightPool::mirror_bytes(10 * kChunk + 5, 3 * kChunk + 5) == 3 * kChunk + 5,
                          "the mirror holds the evictable tail's weights");
        failures += check(EvictableWeightPool::mirror_bytes(10 * kChunk + 5, 3 * kChunk + 9) == 3 * kChunk + 5,
                          "the mirror starts at the tail's first whole chunk");
        failures += check(EvictableWeightPool::mirror_bytes(10 * kChunk, 0) == 0, "no ladder: no mirror");
    }

    // ---- what a Qwen3.5-family start has taken when it reads free memory: whole 2 MiB pages and one block ----
    {
        // The start's measured shortfall against the bytes alone (RTX 5090, 2026-12-06): the official Qwen3.8-27B
        // NVFP4 (weights and drafter 22,602,414,592 bytes, draft screen 357,580,800) 3,819,008 bytes; with an
        // --ablate direction of 1,310,720 bytes 4,605,440; with the loop adapter at 3 passes (304,225,280 bytes)
        // 5,777,920; with a LoRA adapter of 956,301,312 bytes (whole pages) 3,819,008.
        constexpr std::uint64_t kWeights = 22602414592ULL, kScreen = 357580800ULL;
        failures += check(planned_start_device_bytes(kWeights, kScreen, 0, 0) == kWeights + kScreen + 3819008ULL,
                          "the 27B's weights and screen take their pages and one block");
        failures += check(planned_start_device_bytes(kWeights, kScreen, 0, 1310720ULL) ==
                              kWeights + kScreen + 1310720ULL + 4605440ULL,
                          "an ablation direction takes a whole page");
        failures += check(planned_start_device_bytes(kWeights, kScreen, 0, 304225280ULL) ==
                              kWeights + kScreen + 304225280ULL + 5777920ULL,
                          "the loop adapter's storage takes its pages");
        failures += check(planned_start_device_bytes(kWeights, kScreen, 0, 956301312ULL) ==
                              kWeights + kScreen + 956301312ULL + 3819008ULL,
                          "an adapter of whole pages takes no more");
        failures += check(planned_start_device_bytes(0, 0, 0, 0) == 2ULL << 20, "nothing allocated: the block alone");
        // Inkling 2 Mini (RTX 5090, 2026-12-07): its arena, packed BF16 and 8-bit copies and draft head took
        // 19,287,506,944 bytes when the start read free memory, 6,192,664 more than their bytes.
        const std::uint64_t inkling[] = {18075996392ULL, 694001408ULL, 332665344ULL, 178651136ULL};
        failures += check(planned_start_device_bytes(inkling) == 19287506944ULL,
                          "Inkling 2's four allocations take their pages and one block");
        // Qwen4 (RTX 5090, 2026-12-07, every allocation logged): the FP8 Qwen4-35B-A3B's arena and packed block took
        // 5,213,519,872 bytes of free VRAM with the kernel images and the Parameters' scale tables (one shared chunk,
        // which an ablation direction of 327,680 bytes joined); Flash-Next Dense8's arena and DFlash2 companion arena
        // 5,479,858,176.
        const std::uint64_t fp8[] = {4690144000ULL, 516750848ULL};
        failures += check(planned_offload_start_device_bytes(fp8) == 5213519872ULL,
                          "Qwen4: the weights' pages, the kernel images' block and the small tables' chunk");
        const std::uint64_t fp8_ablate[] = {4690144000ULL, 516750848ULL, 327680ULL};
        failures += check(planned_offload_start_device_bytes(fp8_ablate) == 5213519872ULL,
                          "Qwen4: an allocation under 2 MiB shares the small tables' chunk");
        const std::uint64_t dense8[] = {4695688704ULL, 776051200ULL, 0ULL};
        failures += check(planned_offload_start_device_bytes(dense8) == 5479858176ULL,
                          "Qwen4: the companion's arena takes its own pages; an absent allocation none");
        const std::uint64_t page[] = {2ULL << 20};
        failures += check(planned_offload_start_device_bytes(page) == 6ULL << 20,
                          "Qwen4: an allocation of 2 MiB takes one page of its own");
    }

    // ---- the RAM totals ----
    {
        EnginePlan plan;
        plan.ram.available_bytes = 100;
        plan.ram.ram_free_bytes  = 30;
        plan_ram_totals(plan, 50);
        failures += check(plan.ram.planned_bytes == 50 && plan.ram.left_bytes == 20, "RAM left beside the reserve");
        plan_ram_totals(plan, 90);
        failures += check(plan.ram.left_bytes == 0, "an overplanned RAM leaves nothing, not a wrapped count");
        plan_ram_totals(plan, 70);
        failures += check(plan.ram.left_bytes == 0, "an exact fit leaves nothing");
        plan.ram.ram_free_bytes = ~std::uint64_t{0} - 10; // a reserve whose sum with the plan wraps
        plan_ram_totals(plan, 50);
        failures += check(plan.ram.left_bytes == 0, "a reserve beyond the RAM leaves nothing, not a wrapped spare");
        plan.ram.ram_free_bytes = ~std::uint64_t{0};
        plan_ram_totals(plan, 0);
        failures += check(plan.ram.left_bytes == 0, "the maximal reserve leaves nothing");
        failures += check(planned_free_after_weights(100, 60, 50) == 0, "weights beyond the free memory leave none");
    }

    // ---- a fixed KV pool against the context (Qwen4's direct options) ----
    {
        const auto refused = [](EngineOptions options, KvCapacityMode mode, std::uint32_t tokens, std::uint32_t context,
                                bool context_auto) {
            options.kv_capacity.mode            = mode;
            options.kv_capacity.explicit_tokens = tokens;
            options.max_context                 = context;
            options.max_context_auto            = context_auto;
            try {
                validate_fixed_kv_pool(options);
            } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        const EngineOptions base;
        failures += check(refused(base, KvCapacityMode::Explicit, 1024, 4096, false),
                          "a fixed pool smaller than the context is refused");
        failures += check(!refused(base, KvCapacityMode::Explicit, 4096, 4096, false), "an equal pool is accepted");
        failures += check(!refused(base, KvCapacityMode::Explicit, 8192, 4096, false), "a larger pool is accepted");
        failures += check(!refused(base, KvCapacityMode::Explicit, 1024, 4096, true),
                          "an automatic context is capped by the pool, not refused");
        failures += check(!refused(base, KvCapacityMode::Automatic, 0, 4096, false), "an automatic pool is not judged");
        // Causal scoring sizes its own window's KV: infernix-perplexity's 4,096-token window beside the 2,048-token
        // default pool (EngineOptions) is accepted.
        EngineOptions scoring;
        scoring.purpose = EnginePurpose::CausalScoring;
        failures += check(!refused(scoring, KvCapacityMode::Explicit, 2048, 4096, false),
                          "a scoring window larger than the default pool is accepted");
        constexpr std::uint32_t kMost = ~std::uint32_t{0};
        failures += check(!refused(base, KvCapacityMode::Explicit, kMost, kMost, false),
                          "the largest pool is accepted");
        failures += check(kv_pool_page_groups(kMost, 64) == 67108864U, "the largest pool's page count is not wrapped");
        failures += check(kv_pool_page_groups(1024, 64) == 16U && kv_pool_page_groups(4096, 64) == 64U &&
                              kv_pool_page_groups(4097, 64) == 65U,
                          "a pool's pages round up");
        bool beyond = false;
        try {
            (void)kv_pool_page_groups(std::uint64_t{kMost} * 64U + 1U, 64);
        } catch (const std::invalid_argument&) { beyond = true; }
        failures += check(beyond, "a page count beyond 32 bits is refused, not truncated");
    }

    // ---- the largest --max-context: the boundary a start's own resolution draws ----
    {
        const std::size_t free_bytes = 40000;
        const std::size_t headroom   = 1000;
        const auto fits_automatic    = [&](std::uint32_t context) {
            (void)resolve_kv_capacity(KvCapacityPolicy::automatic(), curve_for(context, 2), free_bytes, headroom);
            return true;
        };
        // 4000 + 100 * pages + 1000 <= 40000: 350 pages, 22,400 tokens; from a context that fits and
        // from one that does not.
        for (const std::uint32_t asked : {8192U, 65536U, 22400U, 22401U, 1U}) {
            const auto largest = largest_fitting_context(1U << 20, asked, fits_automatic);
            failures += check(largest == 22400U, "the largest context is the last whole page that fits");
        }
        failures += check(fits_automatic(22400) && refusal_of(KvCapacityPolicy::automatic(), curve_for(22401, 2),
                                                              free_bytes, headroom) != "",
                          "one more token needs another page that does not fit");
        // A context the options cannot take (beyond the model's positions) throws: it does not fit.
        const auto bounded = largest_fitting_context(1U << 20, 8192, [&](std::uint32_t context) {
            if (context > 16384) { throw std::invalid_argument("max_context exceeds the configured position capacity"); }
            return fits_automatic(context);
        });
        failures += check(bounded == 16384U, "the model's positions bound the context");
        for (auto hint : {1U, 2U, 32U, 33U, 64U}) {
            const auto fits = [](std::uint32_t c) { return c >= 2 && c <= 32; };
            failures += check(largest_fitting_context(128, hint, fits, 2) == 32, "Nano context has a legal floor");
            failures += check(!largest_fitting_context(1, hint, fits, 2), "empty context range");
        }
        // A planner that refuses tiny contexts (below a prefill chunk, say) does not hide the answer.
        const auto floor = largest_fitting_context(1U << 20, 8192, [&](std::uint32_t context) {
            if (context < 128) { throw std::invalid_argument("context below the chunk"); }
            return fits_automatic(context);
        });
        failures += check(floor == 22400U, "the search starts at the asked context");
        failures += check(largest_fitting_context(1U << 20, 8192, [](std::uint32_t) { return false; }) == std::nullopt,
                          "nothing fits: no context");
        failures += check(largest_fitting_context(4096, 8192, [](std::uint32_t) { return true; }) == 4096U,
                          "everything fits: the bound");
    }

    // ---- a fit that alternates below the largest: settle_fitting_context completes the edge ----
    {
        // Qwen4-35B-A3B's Dense8 at four lanes (2026-12-14): a topped-up pool's floor maps whole KV chunks, so by
        // 64-token page the contexts fit up to 738,048, again at 738,240 and from 738,560 to 738,688, and never past
        // it. Bisection stops at one of those edges; the largest is 738,688.
        const auto fits = [](std::uint32_t context) {
            const std::uint32_t page_end = (context + 63) / 64 * 64;
            return page_end <= 738048 || page_end == 738240 || (page_end >= 738560 && page_end <= 738688);
        };
        for (const std::uint32_t asked : {8192U, 738304U, 738560U, 1U << 20}) {
            const auto edge = largest_fitting_context(1U << 20, asked, fits);
            failures += check(edge && fits(*edge) && !fits(*edge + 1), "bisection stops at an edge");
            failures += check(settle_fitting_context(*edge, 1U << 20, 64 * 16, 64, fits) == 738688U,
                              "settled: the largest context that fits, whatever the edge");
        }
        failures += check(settle_fitting_context(738048, 1U << 20, 0, 64, fits) == 738048U, "no window: the edge");
        failures += check(settle_fitting_context(738048, 1U << 20, 64 * 3, 64, fits) == 738240U,
                          "a window short of the largest: the largest within it");
        failures += check(settle_fitting_context(738048, 738600, 64 * 16, 64, fits) == 738560U,
                          "the bound holds the window");
        failures += check(settle_fitting_context(738048, 1U << 20, 64 * 16, 64,
                                                 [&](std::uint32_t context) {
                                                     if (context > 738300) { throw std::invalid_argument("past positions"); }
                                                     return fits(context);
                                                 }) == 738240U,
                          "a context that throws does not fit");
    }

    return failures == 0 ? 0 : 1;
}
