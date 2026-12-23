// The shared paged prefix cache and its ledger (runtime/prefix_cache/paged_cache.h, cache_ledger.h) on a few small pages:
// what a failed request published leaves the cache, and what it had displaced is there again (hybrid-prefix-cache-spec
// §7.8). The Programs of Inkling 2, Mistral 5 Nano and Muse Glimmer publish through these. Needs a CUDA device.
//
//   superseded   a request that continues a snapshot and supersedes it fails: its own snapshot and block go, and the one
//                it superseded is its lineage's resume point again.
//   completed    the same request without a failure keeps both, the older one superseded.
//   held         an entry another lane maps stays until that lane releases it.
//   paused       a request that fails after a pause and a resume leaves nothing it published before the pause either; one
//                dropped while paused keeps its entries and no capture result.
//   ended        the snapshot a request ends with holds up no other lane, holds what the image held although the lane's next
//                request writes it at once, and keeps the partial page out of the pool until it has been copied.
//   parts        an image of many rings holds each ring's rows up to its frontier, wherever its slabs lie and through the staging
//                area too.
//   rebuilt      a cache whose bookkeeping failed is unusable until it is rebuilt empty; a request paused before that and
//                failing after it removes none of the new entries.

#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/cache_ledger.h"
#include "runtime/prefix_cache/lane_cache.h"
#include "runtime/prefix_cache/paged_cache.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using namespace infernix;
namespace pc    = infernix::runtime::prefix_cache;
namespace paged = infernix::runtime::paged_prefix;

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what);
    failures += ok ? 0 : 1;
}

constexpr std::uint32_t kPages      = 16;
constexpr std::size_t kImageBytes   = 4096;

struct Fixture {
    DeviceContext device{0};
    std::optional<DeviceArena> arena;
    std::optional<DeviceKVPagePool> pool;
    DeviceBuffer image;
    std::unique_ptr<paged::PrefixCache> cache;
    paged::CacheLedger ledger;
    std::uint64_t captures = 0;
    std::vector<TokenId> tokens;
    std::vector<std::uint64_t> hashes;

    explicit Fixture(std::size_t image_bytes = kImageBytes, std::uint64_t host_bytes = std::uint64_t{8} << 20U) : image(image_bytes) {
        LayoutBuilder builder;
        const DeviceKVPagePoolLayout layout = plan_device_kv_page_pool(
            builder, {.page_group_count = kPages,
                      .geometry         = {.page_tokens = static_cast<std::uint32_t>(kPagedKVPageSize),
                                           .planes      = {{.dtype = DType::BF16, .leading_extent = 8, .head_extent = 2}}}});
        arena.emplace(builder.finish(256));
        pool.emplace(DeviceSpan{arena->base(), arena->capacity()}, layout);
        paged::LaneImages images;
        images.parts.push_back({.device = static_cast<std::byte*>(image.p), .lane_stride = 0, .bytes = image_bytes});
        paged::PrefixCacheConfig config;
        config.model_name = "test";
        config.kv_pages   = kPages;
        cache             = std::make_unique<paged::PrefixCache>(config, *pool, images, host_bytes, device.stream);
        for (std::uint32_t i = 0; i < 4 * pc::kBlockTokens; ++i) { tokens.push_back(static_cast<TokenId>(1000 + i)); }
        hashes = pc::block_lookup_hashes(tokens, {});
    }

    // One lane's request: it maps `path` and publishes from there.
    struct Request {
        std::vector<pc::NodeRef> path;
        paged::Publication publication;
        std::vector<DeviceKVPageLease> pages;
    };

    void publish_block(Request& request) {
        const auto block = static_cast<std::uint32_t>(request.path.size());
        auto reservation = pool->reserve(1);
        if (!reservation) { throw std::runtime_error("the test's pool is too small"); }
        DeviceKVPageLease lease = pool->materialize_one(*reservation);
        const auto parent       = request.path.empty() ? pc::NodeRef{} : request.path.back();
        const auto inserted     = cache->insert_block(parent, hashes[block], std::span(tokens).subspan(block * pc::kBlockTokens, pc::kBlockTokens), 0, lease);
        if (inserted.device_attached) { request.publication.published.push_back(inserted.node); }
        request.path.push_back(inserted.node);
        if (lease.valid()) { request.pages.push_back(std::move(lease)); }
    }

    pc::SnapshotRef publish_snapshot(Request& request, std::optional<pc::SnapshotRef> supersedes) {
        const std::uint64_t id = ++captures;
        const bool taken       = cache->capture(0, {.id         = id,
                                                    .anchor     = request.path.back(),
                                                    .frontier   = static_cast<std::uint32_t>(request.path.size()) * pc::kBlockTokens,
                                                    .claim      = 1.0,
                                                    .supersedes = supersedes},
                                               request.path, device.stream);
        if (!taken) { throw std::runtime_error("the test's Host tier is too small"); }
        request.publication.captures.push_back(id);
        cache->drain();
        const auto result = cache->capture_result(id);
        if (!result || !result->created) { throw std::runtime_error("the capture published nothing"); }
        return result->snapshot;
    }

    paged::CacheLedger::Settled release(Request& request, bool failed) {
        request.publication.withdraw = failed;
        cache->index().release_path(request.path);
        return ledger.settle(*cache, request.publication);
    }
    // The lane goes; what it published stays, on record for the resume.
    paged::CacheLedger::Paused pause(Request& request) {
        cache->index().release_path(request.path);
        paged::CacheLedger::Paused paused = ledger.pause(request.publication);
        (void)ledger.settle(*cache, request.publication, true);
        return paused;
    }
    // The request on a lane again, from its deepest cached block.
    Request resume(paged::CacheLedger::Paused&& paused, std::vector<pc::NodeRef> path) {
        cache->index().acquire_path(path);
        return {.path = std::move(path), .publication = ledger.resume(std::move(paused)), .pages = {}};
    }
};

void superseded(bool failed) {
    std::printf("== %s\n", failed ? "superseded" : "completed");
    Fixture f;
    Fixture::Request first;
    f.publish_block(first);
    const pc::SnapshotRef older = f.publish_snapshot(first, std::nullopt);
    (void)f.release(first, false);
    check(!f.cache->index().snapshot(older).superseded, "the first request's snapshot is retained");

    Fixture::Request second;
    second.path = {f.cache->index().snapshot(older).anchor};
    f.cache->index().acquire_path(second.path);
    f.publish_block(second);
    const pc::SnapshotRef newer = f.publish_snapshot(second, older);
    check(f.cache->index().snapshot(older).superseded, "the continuation supersedes it");
    const auto settled = f.release(second, failed);
    const auto stats   = f.cache->index().stats();
    if (failed) {
        check(settled.withdrew && settled.removed != 0 && settled.waiting == 0, "the failed request's entries are withdrawn");
        check(!f.cache->index().valid(newer) && stats.snapshots == 1 && stats.nodes == 1, "the cache holds the first request's alone");
        check(!f.cache->index().snapshot(older).superseded, "the snapshot it superseded is the resume point again");
    } else {
        check(!settled.withdrew && f.cache->index().valid(newer) && stats.snapshots == 2 && stats.nodes == 2, "both requests' entries stay");
        check(f.cache->index().snapshot(older).superseded, "the older snapshot stays superseded");
    }
    check(f.cache->known_captures() == 0, "no capture result is kept");
}

void held() {
    std::printf("== held\n");
    Fixture f;
    Fixture::Request failing;
    f.publish_block(failing);
    (void)f.publish_snapshot(failing, std::nullopt);
    const std::vector<pc::NodeRef> mapped = failing.path; // another lane maps the block
    f.cache->index().acquire_path(mapped);
    const auto settled = f.release(failing, true);
    check(settled.withdrew && settled.waiting != 0, "an entry another lane maps waits");
    f.cache->index().release_path(mapped);
    paged::Publication other;
    check(f.ledger.settle(*f.cache, other).waiting == 0, "that lane's release removes it");
    const auto stats = f.cache->index().stats();
    check(stats.nodes == 0 && stats.snapshots == 0, "the cache is empty");
}

void paused() {
    std::printf("== paused\n");
    Fixture f;
    {
        Fixture::Request request;
        f.publish_block(request);
        const pc::SnapshotRef before = f.publish_snapshot(request, std::nullopt);
        const auto path              = request.path;
        auto record                  = f.pause(request);
        check(f.cache->index().valid(before), "a pause leaves the cache what the request published");
        paged::Publication other;
        (void)f.ledger.settle(*f.cache, other); // another lane's release meanwhile
        Fixture::Request resumed = f.resume(std::move(record), path);
        f.publish_block(resumed);
        (void)f.publish_snapshot(resumed, std::nullopt);
        const auto settled = f.release(resumed, true);
        const auto stats   = f.cache->index().stats();
        check(settled.withdrew && settled.waiting == 0 && stats.nodes == 0 && stats.snapshots == 0,
              "a failure after the resume takes back what was published before the pause");
        check(f.cache->known_captures() == 0, "no capture result is kept");
    }
    {
        Fixture::Request request;
        f.publish_block(request);
        const pc::SnapshotRef kept = f.publish_snapshot(request, std::nullopt);
        {
            const auto record = f.pause(request);
            check(f.cache->known_captures() == 1, "a paused request's capture result is known");
        } // cancelled while paused
        f.ledger.sweep(*f.cache);
        check(f.cache->index().valid(kept) && f.cache->known_captures() == 0, "a request dropped while paused keeps its entries alone");
    }
}

void ended(bool staged) {
    std::printf("== ended, %s\n", staged ? "through the staging area" : "straight to the Host");
    constexpr std::size_t kImage = std::size_t{128} << 20U; // some milliseconds over PCIe, a fraction of one on the device
    Fixture f(kImage, std::uint64_t{600} << 20U);
    std::optional<DeviceBuffer> stage;
    if (staged) {
        stage.emplace(kImage);
        paged::LaneImages images;
        images.parts.push_back({.device = static_cast<std::byte*>(f.image.p), .lane_stride = 0, .bytes = kImage});
        paged::PrefixCacheConfig config;
        config.model_name    = "test";
        config.kv_pages      = kPages;
        config.capture_stage = static_cast<std::byte*>(stage->p);
        f.cache              = std::make_unique<paged::PrefixCache>(config, *f.pool, images, std::uint64_t{600} << 20U, f.device.stream);
    }
    CUDA_CHECK(cudaMemsetAsync(f.image.p, 0x5A, kImage, f.device.stream));
    Fixture::Request request;
    f.publish_block(request);
    auto reservation = f.pool->reserve(1);
    std::vector<DeviceKVPageLease> pages(2); // the block's is the cache's now
    pages[1]        = f.pool->materialize_one(*reservation);
    const auto free = f.pool->available_pages();
    paged::LaneUse use;
    use.path = request.path;
    // The snapshot of the request's prompt: it has landed, and no poll has taken note of it.
    check(paged::capture_lane(*f.cache, use, {.id = 7, .lane = 0, .frontier = pc::kBlockTokens + 3, .kind = pc::SnapshotKind::Boundary}, f.tokens, pages,
                              f.device.stream),
          "the prompt leaves a snapshot");
    CUDA_CHECK(cudaDeviceSynchronize());
    const bool taken = paged::capture_lane(*f.cache, use, {.id = 1, .lane = 0, .frontier = pc::kBlockTokens + 5, .kind = pc::SnapshotKind::Endpoint, .ends = true},
                                           f.tokens, pages, f.device.stream);
    CUDA_CHECK(cudaStreamSynchronize(f.device.stream)); // another lane's round would run here
    check(taken && f.cache->transfers_pending() && !f.cache->capture_result(1), "the compute stream goes on while the image is copied");
    check(!pages[1].valid() && f.pool->available_pages() == free, "the partial page is not free yet");
    f.cache->order_lane_reuse(0);
    CUDA_CHECK(cudaMemsetAsync(f.image.p, 0xC3, kImage, f.device.stream)); // the lane's next request
    if (staged) {
        CUDA_CHECK(cudaStreamSynchronize(f.device.stream));
        f.cache->poll();
        check(!f.cache->capture_result(1), "the lane's next request does not wait for the copy to the Host");
    }
    f.cache->drain();
    const auto result = f.cache->capture_result(1);
    check(result && result->created && f.pool->available_pages() == free + 1, "it is once the copy has landed");
    if (!result) { return; }
    CUDA_CHECK(cudaStreamSynchronize(f.device.stream));
    f.cache->open_restore(f.device.stream);
    f.cache->restore_image(result->snapshot, 0);
    f.cache->order_after_restore(f.cache->submit_restore(), f.device.stream);
    std::vector<unsigned char> bytes(kImage);
    CUDA_CHECK(cudaMemcpyAsync(bytes.data(), f.image.p, kImage, cudaMemcpyDeviceToHost, f.device.stream));
    CUDA_CHECK(cudaStreamSynchronize(f.device.stream));
    f.cache->drain();
    check(std::all_of(bytes.begin(), bytes.end(), [](unsigned char byte) { return byte == 0x5A; }), "the snapshot holds what the request left");
    f.cache->index().release_path(request.path);
}

// 41 rings alike of 1 MiB, 40 side by side and one apart, and a whole part between: of 256 positions each, cut at 69. That leaves out 30 MiB;
// the cache copies an image whole where a cut would save less than 16.
void parts(bool staged) {
    std::printf("== parts, %s\n", staged ? "through the staging area" : "straight to the Host");
    constexpr std::size_t kRow = 4096, kRing = 256 * kRow, kRings = 40, kPlain = 3 * kRow + 64, kApart = std::size_t{48} << 20U;
    constexpr std::size_t kBytes = kRings * kRing + kPlain + kRing;
    constexpr std::uint32_t kFrontier = pc::kBlockTokens + 5;
    Fixture f;
    const DeviceBuffer lane(kApart + kRing);
    std::optional<DeviceBuffer> stage;
    auto* const at = static_cast<std::byte*>(lane.p);
    paged::LaneImages images;
    for (std::size_t r = 0; r < kRings; ++r) { images.parts.push_back({at + r * kRing, 0, kRing, kRow}); }
    images.parts.push_back({at + kRings * kRing, 0, kPlain});
    images.parts.push_back({at + kApart, 0, kRing, kRow});
    paged::PrefixCacheConfig config;
    config.model_name = "test";
    config.kv_pages   = kPages;
    if (staged) { config.capture_stage = static_cast<std::byte*>(stage.emplace(kBytes).p); }
    f.cache = std::make_unique<paged::PrefixCache>(config, *f.pool, images, std::uint64_t{256} << 20U, f.device.stream);
    // What the image must bring back: every byte of the plain part, a ring's below its frontier.
    std::vector<unsigned char> written(kApart + kRing), read(written.size());
    for (std::size_t i = 0; i < written.size(); ++i) { written[i] = static_cast<unsigned char>((i * 2654435761U) >> 13U); }
    const auto kept = [&](std::size_t i) {
        if (i >= kRings * kRing && i < kRings * kRing + kPlain) { return true; }
        const bool ring = i < kRings * kRing || i >= kApart;
        return ring && (i < kApart ? i % kRing : i - kApart) < kFrontier * kRow;
    };
    bool same = true, untouched = true;
    for (int round = 0; round < 3; ++round) { // later snapshots lie on slabs the earlier ones left
        CUDA_CHECK(cudaMemcpyAsync(lane.p, written.data(), written.size(), cudaMemcpyHostToDevice, f.device.stream));
        Fixture::Request request;
        f.publish_block(request);
        auto reservation = f.pool->reserve(1);
        std::vector<DeviceKVPageLease> pages(2);
        pages[1] = f.pool->materialize_one(*reservation);
        paged::LaneUse use;
        use.path      = request.path;
        const auto id = static_cast<std::uint64_t>(round + 1);
        if (!paged::capture_lane(*f.cache, use, {.id = id, .lane = 0, .frontier = kFrontier, .kind = pc::SnapshotKind::Endpoint, .ends = true}, f.tokens, pages,
                                 f.device.stream)) {
            throw std::runtime_error("the test's Host tier is too small");
        }
        f.cache->order_lane_reuse(0);
        CUDA_CHECK(cudaMemsetAsync(lane.p, 0, written.size(), f.device.stream));
        f.cache->drain();
        const auto result = f.cache->capture_result(id);
        if (!result || !result->snapshot.valid()) { throw std::runtime_error("the capture published nothing"); }
        CUDA_CHECK(cudaStreamSynchronize(f.device.stream));
        f.cache->open_restore(f.device.stream);
        f.cache->restore_image(result->snapshot, 0);
        f.cache->order_after_restore(f.cache->submit_restore(), f.device.stream);
        CUDA_CHECK(cudaMemcpyAsync(read.data(), lane.p, read.size(), cudaMemcpyDeviceToHost, f.device.stream));
        CUDA_CHECK(cudaStreamSynchronize(f.device.stream));
        f.cache->drain();
        for (std::size_t i = 0; i < read.size(); ++i) {
            same      = same && (!kept(i) || read[i] == written[i]);
            untouched = untouched && (kept(i) || read[i] == 0);
        }
        f.cache->index().release_path(request.path);
        for (TokenId& token : f.tokens) { token += 7; } // the next round's own block and snapshot
        f.hashes = pc::block_lookup_hashes(f.tokens, {});
    }
    check(same, "every ring's rows below the frontier, and the whole part, come back");
    check(untouched, "nothing else is written: no row past the frontier, nothing between the parts");
}

void rebuilt() {
    std::printf("== rebuilt\n");
    Fixture f;
    Fixture::Request request;
    f.publish_block(request);
    (void)f.publish_snapshot(request, std::nullopt);
    auto record = f.pause(request);
    f.ledger.fail();
    check(!f.ledger.usable(), "a failed cache is unusable");
    f.ledger.rebuild(*f.cache);
    const auto stats = f.cache->index().stats();
    check(f.ledger.usable() && stats.nodes == 0 && stats.snapshots == 0, "the rebuilt cache is empty and usable");
    check(f.pool->allocated_pages() == 0, "its pages are the pool's again");

    Fixture::Request fresh; // the same block, and the same entries of the index
    f.publish_block(fresh);
    const pc::SnapshotRef kept = f.publish_snapshot(fresh, std::nullopt);
    (void)f.release(fresh, false);
    Fixture::Request resumed = f.resume(std::move(record), {});
    const auto settled       = f.release(resumed, true);
    check(settled.removed == 0 && settled.waiting == 0 && f.cache->index().valid(kept),
          "a request paused before the rebuild takes none of the new entries with it");
}

} // namespace

int main() {
    try {
        superseded(true);
        superseded(false);
        held();
        paused();
        ended(false);
        ended(true);
        parts(false);
        parts(true);
        rebuilt();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::printf(failures == 0 ? "paged prefix cache checks passed\n" : "FAIL: %d checks failed\n", failures);
    return failures == 0 ? 0 : 1;
}
