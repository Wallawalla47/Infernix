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
//   rebuilt      a cache whose bookkeeping failed is unusable until it is rebuilt empty; a request paused before that and
//                failing after it removes none of the new entries.

#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/cache_ledger.h"
#include "runtime/prefix_cache/paged_cache.h"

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
    DeviceBuffer image{kImageBytes};
    std::unique_ptr<paged::PrefixCache> cache;
    paged::CacheLedger ledger;
    std::uint64_t captures = 0;
    std::vector<TokenId> tokens;
    std::vector<std::uint64_t> hashes;

    Fixture() {
        LayoutBuilder builder;
        const DeviceKVPagePoolLayout layout = plan_device_kv_page_pool(
            builder, {.page_group_count = kPages,
                      .geometry         = {.page_tokens = static_cast<std::uint32_t>(kPagedKVPageSize),
                                           .planes      = {{.dtype = DType::BF16, .leading_extent = 8, .head_extent = 2}}}});
        arena.emplace(builder.finish(256));
        pool.emplace(DeviceSpan{arena->base(), arena->capacity()}, layout);
        paged::LaneImages images;
        images.parts.push_back({.device = static_cast<std::byte*>(image.p), .lane_stride = 0, .bytes = kImageBytes});
        paged::PrefixCacheConfig config;
        config.model_name = "test";
        config.kv_pages   = kPages;
        cache             = std::make_unique<paged::PrefixCache>(config, *pool, images, std::uint64_t{8} << 20U, device.stream);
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
        rebuilt();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::printf(failures == 0 ? "paged prefix cache checks passed\n" : "FAIL: %d checks failed\n", failures);
    return failures == 0 ? 0 : 1;
}
