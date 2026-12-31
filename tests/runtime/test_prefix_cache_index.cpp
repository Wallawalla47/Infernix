#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/paused_captures.h"
#include "runtime/prefix_cache/prefix_holds.h"
#include "runtime/prefix_cache/prefix_index.h"
#include "runtime/prefix_cache/tap_planner.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::runtime::prefix_cache;


// test_withdrawal_allocation_faults: > 0, allocations on this thread before one throws; -1: never.
thread_local long t_allocations_left = -1;

void* operator new(std::size_t bytes) {
    if (t_allocations_left > 0 && --t_allocations_left == 0) { throw std::bad_alloc(); }
    if (void* p = std::malloc(bytes != 0 ? bytes : 1)) { return p; }
    throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

void require(bool value, const std::string& message) {
    if (!value) { throw std::runtime_error(message); }
}

template <class F>
void require_throws(F&& f, const std::string& message) {
    try {
        f();
    } catch (const std::exception&) { return; }
    throw std::runtime_error("expected an exception: " + message);
}

class RecordingBackend final : public PrefixIndexBackend {
public:
    void release_device_block(std::uint32_t id) noexcept override {
        released.push_back(id);
        live.erase(id);
    }

    std::uint32_t allocate() {
        const std::uint32_t id = next++;
        live.insert(id);
        return id;
    }

    std::vector<std::uint32_t> released;
    std::set<std::uint32_t> live;
    std::uint32_t next = 1;
};

PrefixIndexConfig small_config(std::uint32_t host_slabs = 64, std::uint32_t slots = 2) {
    PrefixIndexConfig config;
    config.max_nodes                 = 256;
    config.max_snapshots             = 32;
    config.host_slabs                = host_slabs;
    config.image_slabs               = 4;
    config.device_snapshot_slots     = slots;
    config.block_bytes               = 1U << 20U;
    config.image_bytes               = 4U << 20U;
    config.cost.token_seconds        = 1.0e-4;
    config.cost.h2d_bytes_per_second = 50.0e9;
    return config;
}

std::vector<TokenId> make_tokens(std::uint32_t count, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<TokenId> tokens(count);
    for (TokenId& token : tokens) { token = static_cast<TokenId>(rng() % 50000U); }
    return tokens;
}

// Inserts every full block of `tokens` below the root as one sequence would, returning its path.
std::vector<NodeRef> insert_sequence(PrefixCacheIndex& index, RecordingBackend& backend,
                                     const std::vector<TokenId>& tokens) {
    const auto hashes = block_lookup_hashes(tokens, {});
    std::vector<NodeRef> path;
    NodeRef parent;
    for (std::size_t b = 0; b < hashes.size(); ++b) {
        const std::span<const TokenId> block(tokens.data() + b * kBlockTokens, kBlockTokens);
        const std::uint32_t id    = backend.allocate();
        const InsertResult result =
            index.insert_block(parent, hashes[b], block, 0, id, true);
        require(result.inserted == result.device_attached || !result.inserted,
                "a new node must own its device id");
        if (!result.device_attached) { backend.release_device_block(id); }
        if (result.replaced_device_id != kNoId) {
            backend.release_device_block(result.replaced_device_id);
        }
        path.push_back(result.node);
        parent = result.node;
    }
    index.check_invariants();
    return path;
}

SnapshotRef publish_tap(PrefixCacheIndex& index, NodeRef anchor) {
    const auto slot = index.acquire_device_slot();
    require(slot.has_value(), "no device slot for a tap");
    const std::uint32_t frontier = (index.node(anchor).depth + 1U) * kBlockTokens;
    const PublishResult result =
        index.publish_snapshot(anchor, frontier, {}, std::nullopt, *slot, SnapshotKind::Tap);
    require(result.created, "tap snapshot not created");
    index.check_invariants();
    return result.snapshot;
}

// Publishes a snapshot at `frontier` of `tokens`, whose full blocks are `path`; a frontier inside
// a block takes its tail from that block's tokens.
SnapshotRef publish_at(PrefixCacheIndex& index, RecordingBackend& backend,
                       const std::vector<NodeRef>& path, const std::vector<TokenId>& tokens,
                       std::uint32_t frontier, SnapshotKind kind) {
    const std::uint32_t full = frontier / kBlockTokens;
    const std::uint32_t tail = frontier % kBlockTokens;
    const auto slot          = index.acquire_device_slot();
    require(slot.has_value(), "no device slot for a snapshot");
    std::optional<std::uint32_t> tail_id;
    if (tail != 0) { tail_id = backend.allocate(); }
    const PublishResult result = index.publish_snapshot(
        full == 0 ? NodeRef{} : path[full - 1], frontier,
        std::span<const TokenId>(tokens.data() + static_cast<std::size_t>(full) * kBlockTokens,
                                 tail),
        tail_id, *slot, kind);
    require(result.created, "snapshot not created");
    index.check_invariants();
    return result.snapshot;
}

void backup_node(PrefixCacheIndex& index, NodeRef node) {
    index.pin_node(node);
    const auto slab = index.begin_host_fill(node);
    require(slab.has_value(), "no slab for a block backup");
    index.complete_host_fill(node);
    index.unpin_node(node);
    index.check_invariants();
}

void backup_snapshot(PrefixCacheIndex& index, SnapshotRef snapshot) {
    index.pin_snapshot(snapshot);
    require(index.begin_snapshot_host_fill(snapshot), "no slabs for a snapshot backup");
    index.complete_snapshot_host_fill(snapshot);
    index.unpin_snapshot(snapshot);
    index.check_invariants();
}

void test_hashes() {
    const auto tokens = make_tokens(256, 1);
    const auto a      = block_lookup_hashes(tokens, {});
    const auto b      = block_lookup_hashes(tokens, {});
    require(a.size() == 4 && a == b, "block hashes are not deterministic");
    auto changed = tokens;
    changed[130] ^= 1;
    const auto c = block_lookup_hashes(changed, {});
    require(c[0] == a[0] && c[1] == a[1] && c[2] != a[2] && c[3] != a[3],
            "a token change must change its block hash and every later chained hash");
    const std::vector<std::uint64_t> extras{0, 7, 0, 0};
    const auto d = block_lookup_hashes(tokens, extras);
    require(d[0] == a[0] && d[1] != a[1], "the extra key must change the block hash");
    require_throws([&] { (void)block_lookup_hashes(tokens, std::vector<std::uint64_t>{1}); },
                   "short extras");
}

void test_match_and_choice() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(), backend);
    const auto tokens = make_tokens(64 * 8 + 10, 2);
    const std::vector<TokenId> first(tokens.begin(), tokens.begin() + 64 * 6);
    const auto path        = insert_sequence(index, backend, first);
    const SnapshotRef tap2 = publish_tap(index, path[1]); // frontier 128
    const SnapshotRef tap5 = publish_tap(index, path[4]); // frontier 320
    index.release_path(path);
    index.check_invariants();

    const auto hashes = block_lookup_hashes(tokens, {});
    const MatchResult match =
        index.match(tokens, hashes, {}, static_cast<std::uint32_t>(tokens.size()));
    require(match.path.size() == 6, "match did not follow every cached block");
    require(match.candidates.size() == 2 && match.candidates[0].snapshot == tap5 &&
                match.candidates[1].snapshot == tap2,
            "candidates are not deepest first");
    require(match.candidates[0].restore_bytes == 0 && match.candidates[0].image_on_device,
            "device-resident candidate should need no restore");
    const AdmissionChoice choice = index.choose(match, static_cast<std::uint32_t>(tokens.size()));
    require(choice.candidate == 0U, "the deepest device-resident snapshot should be chosen");

    // A prompt that ends exactly at the tap frontier cannot use it (at least one token prefills).
    const MatchResult exact = index.match(tokens, hashes, {}, 320);
    require(exact.candidates.size() == 1 && exact.candidates[0].snapshot == tap2,
            "a snapshot at the prompt end must not be offered");
    require(index.match(tokens, hashes, {}, 321).candidates[0].snapshot == tap5,
            "a snapshot one token before the prompt end must be offered");

    // A different token in block 3 stops the path at block 2 and hides tap5.
    auto edited = tokens;
    edited[64 * 3 + 5] += 1;
    const auto edited_hashes = block_lookup_hashes(edited, {});
    const MatchResult partial =
        index.match(edited, edited_hashes, {}, static_cast<std::uint32_t>(edited.size()));
    require(partial.path.size() == 3 && partial.candidates.size() == 1 &&
                partial.candidates[0].snapshot == tap2,
            "an edit must fall back to the snapshot before it");

    // The extra key (media identity) distinguishes identical tokens.
    std::vector<std::uint64_t> extras(hashes.size(), 0);
    extras[0]               = 99;
    const auto media_hashes = block_lookup_hashes(tokens, extras);
    require(index.match(tokens, media_hashes, extras, static_cast<std::uint32_t>(tokens.size()))
                .path.empty(),
            "different media must not match");
}

void test_collisions_and_tails() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(), backend);
    const auto a = make_tokens(64, 3);
    const auto b = make_tokens(64, 4);
    // Force the same lookup hash for two different blocks: exact comparison must separate them.
    const InsertResult first  = index.insert_block({}, 42, a, 0, backend.allocate(), true);
    const InsertResult second = index.insert_block({}, 42, b, 0, backend.allocate(), true);
    require(first.inserted && second.inserted && !(first.node == second.node),
            "colliding blocks must be distinct nodes");
    require(index.find_child({}, 42, a, 0) == first.node &&
                index.find_child({}, 42, b, 0) == second.node,
            "collision lookup returned the wrong node");
    require(!index.find_child({}, 42, a, 1).has_value(), "extra key mismatch must miss");
    index.check_invariants();

    // Endpoint with a tail: frontier 64 + 10 anchored at `first`.
    std::vector<TokenId> prompt = a;
    const auto tail_tokens      = make_tokens(10, 5);
    prompt.insert(prompt.end(), tail_tokens.begin(), tail_tokens.end());
    prompt.push_back(7);
    prompt.push_back(8);
    const auto slot             = index.acquire_device_slot();
    const std::uint32_t tail_id = backend.allocate();
    const PublishResult endpoint =
        index.publish_snapshot(first.node, 74, tail_tokens, tail_id, *slot, SnapshotKind::Endpoint);
    require(endpoint.created, "endpoint snapshot not created");
    index.check_invariants();

    std::vector<std::uint64_t> hashes{42};
    const MatchResult match =
        index.match(prompt, hashes, {}, static_cast<std::uint32_t>(prompt.size()));
    require(match.candidates.size() == 1 && match.candidates[0].frontier == 74 &&
                match.candidates[0].tail && match.candidates[0].tail_on_device,
            "tail snapshot did not match its exact tail");
    auto other_tail = prompt;
    other_tail[70] += 1;
    require(index.match(other_tail, hashes, {}, static_cast<std::uint32_t>(prompt.size()))
                .candidates.empty(),
            "a different tail token must not match");

    // Duplicate publication frees the new slot and tail and returns the existing snapshot.
    const auto slot2              = index.acquire_device_slot();
    const std::uint32_t tail_copy = backend.allocate();
    const PublishResult duplicate = index.publish_snapshot(first.node, 74, tail_tokens, tail_copy,
                                                           *slot2, SnapshotKind::Endpoint);
    require(!duplicate.created && duplicate.snapshot == endpoint.snapshot,
            "duplicate snapshot publication was not deduplicated");
    require(backend.released.back() == tail_copy, "duplicate tail was not released");
    require(index.stats().free_device_slots == 1, "duplicate staging slot was not freed");
    require_throws(
        [&] {
            const auto s = index.acquire_device_slot();
            (void)index.publish_snapshot(first.node, 75, tail_tokens, backend.allocate(), *s,
                                         SnapshotKind::Tap);
        },
        "frontier mismatch");
    index.check_invariants();
}

void test_device_lru_order() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(0), backend);
    const auto tokens = make_tokens(64 * 4, 6);
    const auto path   = insert_sequence(index, backend, tokens);
    (void)publish_tap(index, path[3]);
    require(index.device_evictable_blocks() == 0, "pinned blocks must not be evictable");
    index.release_path(path);
    index.check_invariants();
    require(index.device_evictable_blocks() == 4, "released blocks must become evictable");

    // Unbacked: evicting the deepest block first loses only that node and its snapshot.
    const std::uint32_t deepest = index.node(path[3]).device_id;
    require(index.evict_device_blocks(1) == 1, "one block should be released");
    require(backend.released.back() == deepest, "deepest block must be evicted first");
    require(!index.valid(path[3]) && index.valid(path[2]), "only the deepest node is lost");
    require(index.stats().snapshots == 0, "the snapshot on a lost node must be removed");
    index.check_invariants();

    // Re-pinning a path protects it.
    const std::vector<NodeRef> prefix(path.begin(), path.begin() + 3);
    index.acquire_path(prefix);
    require(index.evict_device_blocks(10) == 0, "pinned path must not be evicted");
    index.release_path(prefix);
    require(index.evict_device_blocks(10) == 3, "whole released path must be evictable");
    require(index.stats().nodes == 0 && backend.live.empty(), "every page must be released");
    index.check_invariants();
}

// A snapshot whose Host write is in flight outlives its released path: the unbacked eviction that
// would remove its anchor's subtree (the snapshot with it) waits until the write lands.
void test_pinned_snapshot_keeps_anchor() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64), backend);
    const auto tokens          = make_tokens(64 * 4, 70);
    const auto path            = insert_sequence(index, backend, tokens);
    const SnapshotRef endpoint = publish_tap(index, path[3]);
    index.pin_snapshot(endpoint);
    require(index.begin_snapshot_host_fill(endpoint), "no slabs for the snapshot's Host write");
    index.release_path(path);
    index.check_invariants();
    require(index.device_evictable_blocks() == 0,
            "a pinned snapshot's anchor path must not be evictable");
    require(index.evict_device_blocks(4) == 0 && index.valid(endpoint),
            "an unbacked eviction must not remove a pinned snapshot");
    index.complete_snapshot_host_fill(endpoint);
    index.unpin_snapshot(endpoint);
    index.check_invariants();
    require(index.device_evictable_blocks() == 4, "the path is evictable once the write lands");
    require(index.evict_device_blocks(4) == 4 && backend.live.empty(),
            "every page must be released after the write");
    index.check_invariants();
}

void test_backed_before_unbacked() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64), backend);
    const auto a             = make_tokens(64 * 2, 7);
    const auto b             = make_tokens(64 * 2, 8);
    const auto path_a        = insert_sequence(index, backend, a);
    const auto path_b        = insert_sequence(index, backend, b);
    const SnapshotRef snap_a = publish_tap(index, path_a[1]);
    const SnapshotRef snap_b = publish_tap(index, path_b[1]);
    backup_node(index, path_b[0]);
    backup_node(index, path_b[1]);
    backup_snapshot(index, snap_b);
    index.release_path(path_a); // older: unbacked
    index.release_path(path_b); // newer: backed
    index.check_invariants();
    require(index.evict_device_blocks(2) == 2, "two backed blocks should be released");
    require(index.valid(path_b[0]) && index.node(path_b[0]).device == CopyState::Absent &&
                index.node(path_b[0]).host == CopyState::Resident,
            "backed block must survive as host-only");
    require(index.node(path_a[0]).device == CopyState::Resident,
            "unbacked blocks must be evicted only after backed ones");
    require(index.valid(snap_a) && index.valid(snap_b), "no snapshot should be lost");

    // The host-only path is still a candidate and reports its restore bytes.
    const auto hashes = block_lookup_hashes(b, {});
    auto prompt       = b;
    prompt.push_back(1);
    const MatchResult match =
        index.match(prompt, hashes, {}, static_cast<std::uint32_t>(prompt.size()));
    require(match.candidates.size() == 1 && match.candidates[0].host_only_blocks == 2,
            "host-only path blocks must be counted");
    require(match.candidates[0].restore_bytes == 2U * (1U << 20U),
            "restore bytes must cover host-only blocks (image still on device)");

    // Restore one block to device.
    index.acquire_path(match.path);
    const std::uint32_t id = backend.allocate();
    index.begin_device_fill(match.path[0], id);
    require(index.match(prompt, hashes, {}, static_cast<std::uint32_t>(prompt.size()))
                    .candidates[0]
                    .filling_blocks == 1,
            "a filling block must be reported");
    index.complete_device_fill(match.path[0]);
    index.release_path(match.path);
    index.check_invariants();
}

void test_host_dead_and_gdsf() {
    RecordingBackend backend;
    // 12 slabs: images need 4 slabs each.
    PrefixCacheIndex index(small_config(12, 4), backend);
    const auto dead_tokens = make_tokens(64 * 4, 9);
    const auto dead_path   = insert_sequence(index, backend, dead_tokens);
    for (const NodeRef node : dead_path) { backup_node(index, node); }
    index.release_path(dead_path); // no snapshot: dead KV
    index.check_invariants();

    const auto a             = make_tokens(64 * 1, 10);
    const auto path_a        = insert_sequence(index, backend, a);
    const SnapshotRef snap_a = publish_tap(index, path_a[0]);
    // Allocating 4 slabs (8 free) needs no reclaim; the next ones reclaim dead blocks first.
    backup_snapshot(index, snap_a);
    require(index.stats().host_dead_reclaims == 0, "no reclaim needed yet");
    index.release_path(path_a);

    const auto b             = make_tokens(64 * 1, 11);
    const auto path_b        = insert_sequence(index, backend, b);
    const SnapshotRef snap_b = publish_tap(index, path_b[0]);
    backup_snapshot(index, snap_b);
    require(index.stats().host_dead_reclaims == 0, "4 slabs were still free");
    // The four dead slabs cannot also leave an image's room free, and a block write takes no retained image: it is
    // refused and evicts nothing.
    index.pin_node(path_b[0]);
    require(!index.begin_host_fill(path_b[0]).has_value(), "a block write must not take a retained image");
    index.unpin_node(path_b[0]);
    require(index.stats().host_dead_reclaims == 0 && index.valid(snap_a) && index.valid(snap_b),
            "a refused block write evicts nothing");
    index.release_path(path_b);

    // Hit b so it is more valuable; a new snapshot must evict a (the GDSF minimum).
    index.note_hit(snap_b);
    const auto c             = make_tokens(64 * 1, 12);
    const auto path_c        = insert_sequence(index, backend, c);
    const SnapshotRef snap_c = publish_tap(index, path_c[0]);
    // An image takes the dead nodes' slabs before any snapshot's.
    backup_snapshot(index, snap_c);
    require(index.stats().host_dead_reclaims == 4, "all dead nodes must go before snapshots");
    require(index.stats().host_snapshot_evictions == 0 && index.valid(snap_a) && index.valid(snap_b),
            "no snapshot should be evicted for dead KV");
    const auto d             = make_tokens(64 * 1, 13);
    const auto path_d        = insert_sequence(index, backend, d);
    const SnapshotRef snap_d = publish_tap(index, path_d[0]);
    const double before      = index.stats().gdsf_inflation;
    // No dead node is left: a snapshot's host copy must go.
    backup_snapshot(index, snap_d);
    require(index.stats().host_snapshot_evictions == 1, "one snapshot host copy must be evicted");
    // a is the GDSF minimum; it is still complete on the Device, so only its host copy goes.
    require(index.valid(snap_a) && index.snapshot(snap_a).host == CopyState::Absent &&
                index.snapshot(snap_a).device_slot != kNoId,
            "the least valuable snapshot must yield its host copy and keep its device image");
    require(index.valid(snap_b) && index.snapshot(snap_b).host == CopyState::Resident &&
                index.valid(snap_c) && index.snapshot(snap_c).host == CopyState::Resident,
            "more valuable snapshots keep their host copies");
    require(index.stats().gdsf_inflation >= before, "GDSF inflation must be monotonic");

    // Host pressure left a Device-only: it is lost when its slot is taken, so it goes before a
    // backed owner gives up its Device copy, for a snapshot worth as much.
    const auto slot = index.acquire_device_slot();
    require(slot.has_value() && !index.valid(snap_a) && index.valid(snap_b) &&
                index.snapshot(snap_b).device_slot != kNoId &&
                index.snapshot(snap_c).device_slot != kNoId,
            "the Device-only snapshot must lose its slot before a backed one");
    // With no free or Device-only slot left, the least recently hit backed owner keeps only its
    // Host copy.
    const auto backed_slot = index.acquire_device_slot(0.0);
    require(backed_slot.has_value() && index.valid(snap_b) && index.valid(snap_c) &&
                (index.snapshot(snap_b).device_slot == kNoId ||
                 index.snapshot(snap_c).device_slot == kNoId),
            "a backed device slot must be reclaimable whatever the claim");
    index.release_device_slot(*slot);
    index.release_device_slot(*backed_slot);
    index.release_path(path_c);
    index.release_path(path_d);
    index.check_invariants();
}

void test_host_only_reattach() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64, 2), backend);
    const auto tokens      = make_tokens(64 * 3, 30);
    const auto path        = insert_sequence(index, backend, tokens);
    const SnapshotRef snap = publish_tap(index, path[2]);
    for (const NodeRef node : path) { backup_node(index, node); }
    backup_snapshot(index, snap);
    index.release_path(path);
    require(index.evict_device_blocks(3) == 3, "backed blocks must be released");
    for (const NodeRef node : path) {
        require(index.node(node).device == CopyState::Absent, "block must be host-only");
    }
    const std::size_t live_before = backend.live.size();
    const std::array<NodeRef, 1> reader{path[0]};
    index.acquire_path(reader); // another sequence restores block 0 from its Host slab

    // A sequence recomputing the same blocks re-establishes their Device copies. A recomputation need
    // not repeat the earlier bits, so an unpinned block's earlier Host copy goes (the write-through
    // backs the new page); a pinned block's slab may be under a restore copy, and stays.
    const auto again = insert_sequence(index, backend, tokens);
    require(again == path, "recomputed blocks must resolve to the existing nodes");
    require(backend.live.size() == live_before + 3, "the index must keep the recomputed pages");
    for (std::size_t b = 0; b < path.size(); ++b) {
        const NodeView view = index.node(path[b]);
        require(view.device == CopyState::Resident, "a reattached block has its Device copy");
        require(view.host == (b == 0 ? CopyState::Resident : CopyState::Absent),
                "a reattached block keeps its earlier Host copy only while another sequence pins it");
    }
    // Duplicates of Device copies another sequence pins stay private to the inserting sequence.
    const auto twice = insert_sequence(index, backend, tokens);
    require(backend.live.size() == live_before + 3, "a pinned resident duplicate must not be retained");
    index.release_path(twice);
    index.release_path(again);
    index.release_path(reader);
    index.check_invariants();
    for (std::size_t b = 1; b < path.size(); ++b) { backup_node(index, path[b]); } // the write-through
    require(index.evict_device_blocks(3) == 3, "reattached backed blocks are evictable again");
    index.check_invariants();
}

// A sequence recomputing cached blocks (a resume from a shallower snapshot) must not hold two pages
// per block: its page replaces an unpinned Device copy, which returns to the pool, while a copy
// another sequence pins stays and the sequence keeps its page private. Before this, every
// recomputed block pinned its evictable copy beside the sequence's page, and a pool sized to one
// context ran out of pages for the next unit.
void test_resident_duplicate_replacement() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64, 1), backend);
    const auto tokens = make_tokens(64 * 3, 62);
    const auto path   = insert_sequence(index, backend, tokens);
    backup_node(index, path[1]);
    index.release_path(path);
    require(index.device_evictable_blocks() == 3 && backend.live.size() == 3,
            "the cached blocks are evictable Device copies");
    std::vector<std::uint32_t> old_ids;
    for (const NodeRef node : path) { old_ids.push_back(index.node(node).device_id); }
    const std::array<NodeRef, 1> reader{path[0]};
    index.acquire_path(reader); // another sequence maps block 0

    const std::uint32_t first_new = backend.next;
    const auto again              = insert_sequence(index, backend, tokens);
    require(again == path, "recomputed blocks resolve to the existing nodes");
    require(index.node(path[0]).device_id == old_ids[0] && backend.live.contains(old_ids[0]) &&
                !backend.live.contains(first_new),
            "a pinned Device copy stays and the sequence's page stays private");
    for (std::uint32_t b = 1; b < 3; ++b) {
        const NodeView view = index.node(path[b]);
        require(view.device == CopyState::Resident && view.device_id == first_new + b &&
                    view.device_pins == 1,
                "an unpinned Device copy is replaced by the sequence's page");
        require(!backend.live.contains(old_ids[b]), "the replaced copy returns to the pool");
    }
    require(index.node(path[1]).host == CopyState::Absent,
            "a replaced block's Host copy of the earlier computation goes");
    require(backend.live.size() == 3, "one page per block while the sequence holds the path");
    require(index.device_evictable_blocks() == 0, "the sequence pins its path");
    index.check_invariants();

    index.release_path(again);
    index.release_path(reader);
    require(index.device_evictable_blocks() == 3, "the replaced blocks are evictable again");
    require(index.evict_device_blocks(3) == 3 && backend.live.empty(),
            "evicting the blocks releases the adopted pages");
    index.check_invariants();
}

// A sequence whose logits went non-finite withdraws what it published (§7.8): the blocks whose
// Device copy is its page, with their subtrees, and its snapshots, so a resend resumes from what
// was cached before it. Below a block another sequence still maps, the unpinned snapshots go at
// once and the blocks with a later call; stale references are dropped.
void test_withdrawal() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64, 6), backend);
    const auto tokens = make_tokens(64 * 6 + 10, 70);
    const auto n      = static_cast<std::uint32_t>(tokens.size());
    const auto hashes = block_lookup_hashes(tokens, {});
    // An earlier request cached blocks 0-1 and a tap at 128.
    const std::vector<TokenId> prompt(tokens.begin(), tokens.begin() + 64 * 2);
    const auto cached       = insert_sequence(index, backend, prompt);
    const SnapshotRef clean = publish_tap(index, cached[1]);
    index.release_path(cached);

    // The failing request resumes at 128 (it maps blocks 0-1), inserts blocks 2-5 and taps at 256
    // and 384.
    const auto run = [&](std::vector<NodeRef>& path, std::vector<NodeRef>& owned) {
        path = cached;
        owned.clear();
        index.acquire_path(cached);
        for (std::size_t b = 2; b < 6; ++b) {
            const std::span<const TokenId> block(tokens.data() + b * kBlockTokens, kBlockTokens);
            const InsertResult result =
                index.insert_block(path.back(), hashes[b], block, 0, backend.allocate(), true);
            require(result.inserted && result.device_attached, "the request's blocks are new");
            path.push_back(result.node);
            owned.push_back(result.node);
        }
        index.check_invariants();
    };
    const auto only_clean = [&] {
        const MatchResult match = index.match(tokens, hashes, {}, n);
        return match.candidates.size() == 1 && match.candidates[0].snapshot == clean;
    };
    std::vector<NodeRef> path, owned;
    run(path, owned);
    const SnapshotRef tap4 = publish_tap(index, path[3]);
    const SnapshotRef tap6 = publish_tap(index, path[5]);
    index.release_path(path);
    const std::size_t live = backend.live.size();
    Withdrawal withdrawal{owned, {tap4, tap6}};
    require(index.withdraw(withdrawal) == 6, "four blocks and two snapshots are withdrawn");
    require(withdrawal.empty(), "nothing pinned stays to withdraw");
    for (const NodeRef node : owned) { require(!index.valid(node), "a withdrawn block is gone"); }
    require(!index.valid(tap4) && !index.valid(tap6), "the request's snapshots are gone");
    require(index.valid(clean) && index.valid(cached[0]) && index.valid(cached[1]),
            "what was cached before the request stays");
    require(backend.live.size() == live - 4, "the withdrawn blocks' pages are released");
    require(index.match(tokens, hashes, {}, n).path.size() == 2 && only_clean(),
            "a resend resumes from the snapshot cached before the request");
    index.check_invariants();

    // Again, while a sibling that resumed from the request's tap at 256 maps blocks 0-4 and has
    // published its own tap at 320.
    const std::vector<NodeRef> stale = owned;
    run(path, owned);
    const SnapshotRef tap_a = publish_tap(index, path[3]);
    const SnapshotRef tap_b = publish_tap(index, path[5]);
    const std::vector<NodeRef> sibling(path.begin(), path.begin() + 5);
    index.acquire_path(sibling);
    const SnapshotRef tap_s = publish_tap(index, path[4]);
    index.release_path(path);
    withdrawal = Withdrawal{owned, {tap_a, tap_b}};
    withdrawal.nodes.push_back(stale.front());
    require(index.withdraw(withdrawal) == 4, "the unpinned snapshots and block 5 go at once");
    require(!index.valid(tap_a) && !index.valid(tap_b) && !index.valid(tap_s),
            "no snapshot over the withdrawn blocks stays resumable");
    require(!index.valid(path[5]), "a block nothing maps goes at once");
    require(withdrawal.snapshots.empty() && withdrawal.nodes.size() == 3 &&
                withdrawal.nodes[0] == path[2] && withdrawal.nodes[1] == path[3] &&
                withdrawal.nodes[2] == path[4],
            "the blocks the sibling maps stay to withdraw, and the stale reference is dropped");
    require(index.valid(path[2]) && index.node(path[4]).pins == 1, "the sibling's mapping is intact");
    require(only_clean(), "a resend resumes from the snapshot cached before the request");
    index.check_invariants();
    index.release_path(sibling);
    require(index.withdraw(withdrawal) == 3 && withdrawal.empty(),
            "the blocks go once the sibling releases them");
    require(index.valid(clean) && only_clean(), "the earlier snapshot still serves");
    require(backend.live.size() == live - 4, "every withdrawn page returns");
    index.check_invariants();
}

// A withdrawal whose allocation fails (host pressure, RX-1062: the retry another lane's release makes) leaves the index
// whole and the entries pending, and a later call withdraws them all: every allocation of the call fails in turn.
// A cache rebuilt empty: the references kept over the rebuild (a paused request's record) name none of its entries, so a
// withdrawal by them removes nothing.
void test_rebuilt_generations() {
    const auto tokens        = make_tokens(64 * 2, 71);
    PrefixIndexConfig config = small_config();
    Withdrawal kept;
    {
        RecordingBackend backend;
        PrefixCacheIndex index(config, backend);
        kept.nodes = insert_sequence(index, backend, tokens);
        kept.snapshots.push_back(publish_tap(index, kept.nodes.back()));
        index.release_path(kept.nodes);
        config.first_generation = index.next_generation();
    }
    RecordingBackend backend;
    PrefixCacheIndex rebuilt(config, backend);
    const auto path         = insert_sequence(rebuilt, backend, tokens);
    const SnapshotRef fresh = publish_tap(rebuilt, path.back());
    rebuilt.release_path(path);
    require(path[0].index == kept.nodes[0].index && fresh.index == kept.snapshots[0].index,
            "the rebuilt index gives out other entries than the old one: the test shows nothing");
    require(!rebuilt.valid(kept.nodes[0]) && !rebuilt.valid(kept.snapshots[0]),
            "a reference of the old index names an entry of the rebuilt one");
    require(rebuilt.withdraw(kept) == 0 && kept.empty() && rebuilt.valid(path[0]) && rebuilt.valid(fresh),
            "a withdrawal by old references removed a new entry");
    rebuilt.check_invariants();
}

// The capture ids of paused requests: known while the request's state lives, forgotten once it is dropped, and the lane's
// own again after a resume.
void test_paused_captures() {
    struct Cache {
        std::vector<std::uint64_t> forgotten;
        void forget_capture(std::uint64_t id) { forgotten.push_back(id); }
    } cache;
    PausedCaptures paused;
    require(paused.keep({}) == nullptr, "a request without captures got a token");
    PausedCaptures::Token first = paused.keep(std::vector<std::uint64_t>{1, 2});
    PausedCaptures::Token other = paused.keep(std::vector<std::uint64_t>{3});
    paused.sweep(cache);
    require(cache.forgotten.empty(), "a living request's captures were forgotten");
    other.reset(); // cancelled while paused
    paused.sweep(cache);
    require(cache.forgotten == std::vector<std::uint64_t>{3}, "a dropped request's captures are not the ones forgotten");
    paused.resumed(first);
    require(first == nullptr, "a resumed request kept its token");
    paused.sweep(cache);
    require(cache.forgotten.size() == 1, "a resumed request's captures were forgotten under its lane");
    PausedCaptures::Token rebuilt = paused.keep(std::vector<std::uint64_t>{4});
    paused.clear();
    rebuilt.reset();
    paused.sweep(cache);
    require(cache.forgotten.size() == 1, "a capture of the cache before its rebuild was forgotten in the new one");
}

void test_withdrawal_allocation_faults() {
    for (long fail_at = 1;; ++fail_at) {
        RecordingBackend backend;
        PrefixCacheIndex index(small_config(64, 6), backend);
        const auto tokens = make_tokens(64 * 6 + 10, 71);
        const auto n      = static_cast<std::uint32_t>(tokens.size());
        const auto hashes = block_lookup_hashes(tokens, {});
        const std::vector<TokenId> prompt(tokens.begin(), tokens.begin() + 64 * 2);
        const auto cached       = insert_sequence(index, backend, prompt);
        const SnapshotRef clean = publish_tap(index, cached[1]);
        index.release_path(cached);
        std::vector<NodeRef> path = cached, owned;
        index.acquire_path(cached);
        for (std::size_t b = 2; b < 6; ++b) {
            const std::span<const TokenId> block(tokens.data() + b * kBlockTokens, kBlockTokens);
            const InsertResult result = index.insert_block(path.back(), hashes[b], block, 0, backend.allocate(), true);
            path.push_back(result.node);
            owned.push_back(result.node);
        }
        const SnapshotRef tap4 = publish_tap(index, path[3]);
        const SnapshotRef tap5 = publish_tap(index, path[4]);
        const SnapshotRef tap6 = publish_tap(index, path[5]);
        index.release_path(path);
        const std::size_t live = backend.live.size();
        Withdrawal withdrawal{owned, {tap4, tap5, tap6}};
        backend.released.reserve(backend.released.size() + 64); // its noexcept release records without allocating
        bool failed = false;
        t_allocations_left = fail_at;
        try {
            (void)index.withdraw(withdrawal);
        } catch (const std::bad_alloc&) { failed = true; }
        const bool fired   = t_allocations_left == 0;
        t_allocations_left = -1;
        index.check_invariants();
        require(failed == fired, "a withdrawal throws only when an allocation failed");
        while (!withdrawal.empty()) { (void)index.withdraw(withdrawal); }
        for (const NodeRef node : owned) { require(!index.valid(node), "a withdrawn block is gone after a failed call"); }
        require(!index.valid(tap4) && !index.valid(tap5) && !index.valid(tap6),
                "the snapshots are gone after a failed call");
        require(index.valid(clean) && index.valid(cached[0]) && index.valid(cached[1]),
                "what was cached before stays after a failed call");
        require(backend.live.size() == live - 4, "every withdrawn page returns after a failed call");
        const MatchResult match = index.match(tokens, hashes, {}, n);
        require(match.path.size() == 2 && match.candidates.size() == 1 && match.candidates[0].snapshot == clean,
                "a resend resumes from the earlier snapshot after a failed call");
        index.check_invariants();
        if (!fired) {
            std::cout << "withdrawal allocation faults: " << fail_at - 1 << " allocations failed in turn\n";
            return;
        }
    }
}

// A saved Host tier keeps exactly the Host-backed snapshots whose paths are Host-resident, and a
// fresh index rebuilt from it matches the same prompts through host-only blocks.
void test_persistence_roundtrip() {
    RecordingBackend backend;
    PrefixCacheIndex source(small_config(64, 2), backend);
    const auto tokens = make_tokens(64 * 3, 40);
    const auto path   = insert_sequence(source, backend, tokens);
    for (const NodeRef node : path) { backup_node(source, node); }
    const SnapshotRef backed = publish_tap(source, path[1]);
    backup_snapshot(source, backed);
    const auto tail_tokens      = make_tokens(10, 41);
    const auto slot             = source.acquire_device_slot();
    const std::uint32_t tail_id = backend.allocate();
    const PublishResult endpoint =
        source.publish_snapshot(path[2], 202, tail_tokens, tail_id, *slot, SnapshotKind::Endpoint);
    backup_snapshot(source, endpoint.snapshot);
    // A Device-only snapshot on an unbacked path is not persistable.
    const auto other      = make_tokens(64, 42);
    const auto other_path = insert_sequence(source, backend, other);
    const auto other_slot = source.acquire_device_slot();
    require(other_slot.has_value(), "no slot for an unbacked snapshot");
    (void)source.publish_snapshot(other_path[0], 64, {}, std::nullopt, *other_slot,
                                  SnapshotKind::Tap);
    source.release_path(path);
    source.release_path(other_path);
    // The tap a request resumed from is superseded once that request publishes its endpoint; a
    // retry resumes from it again, so the file keeps it (issue #59), after the retained ones.
    require(source.supersede(backed), "the resumed tap must be superseded");

    std::vector<NodeRef> nodes;
    std::vector<SnapshotRef> snapshots;
    source.collect_persistable(nodes, snapshots);
    require(nodes.size() == 3 && snapshots.size() == 2,
            "only Host-backed snapshots and their paths are persistable, superseded ones included");
    require(snapshots[0] == endpoint.snapshot && snapshots[1] == backed,
            "retained snapshots are saved before superseded ones");

    PrefixCacheIndex restored(small_config(64, 2), backend);
    std::vector<std::pair<NodeRef, NodeRef>> mapping;
    const auto mapped = [&](NodeRef ref) {
        for (const auto& [from, to] : mapping) {
            if (from == ref) { return to; }
        }
        return NodeRef{};
    };
    for (const NodeRef node : nodes) {
        const BlockIdentity identity = source.block_identity(node);
        const auto block             = restored.restore_block(mapped(identity.parent), identity.lookup_hash,
                                                              identity.tokens, identity.extra, true, kNoId);
        require(block.has_value(), "a persisted block did not restore");
        mapping.emplace_back(node, block->node);
    }
    std::optional<SnapshotRef> restored_tap;
    for (const SnapshotRef snapshot : snapshots) {
        const SnapshotView view = source.snapshot(snapshot);
        const auto restored_snapshot = restored.restore_snapshot(mapped(view.anchor), view.frontier, view.tail,
                                                                 view.kind, view.hits, view.superseded, true, {}, false);
        require(restored_snapshot.has_value(), "a persisted snapshot did not restore");
        if (snapshot == backed) { restored_tap = restored_snapshot; }
    }
    restored.check_invariants();
    require(restored.snapshot(*restored_tap).superseded,
            "a superseded snapshot must come back superseded");

    auto prompt = tokens;
    prompt.insert(prompt.end(), tail_tokens.begin(), tail_tokens.end());
    prompt.push_back(3);
    const auto hashes = block_lookup_hashes(prompt, {});
    const MatchResult match =
        restored.match(prompt, hashes, {}, static_cast<std::uint32_t>(prompt.size()));
    require(match.candidates.size() == 2 && match.candidates[0].frontier == 202 &&
                match.candidates[0].host_only_blocks == 3 && !match.candidates[0].image_on_device,
            "a restored Host tier must match through host-only blocks and images");

    // The retry of #59: a prompt that ends before the endpoint resumes from the superseded tap.
    std::vector<TokenId> retry(tokens.begin(), tokens.begin() + 64 * 2 + 5);
    const auto retry_hashes = block_lookup_hashes(retry, {});
    const MatchResult retry_match =
        restored.match(retry, retry_hashes, {}, static_cast<std::uint32_t>(retry.size()));
    require(retry_match.candidates.size() == 1 &&
                retry_match.candidates[0].frontier == source.snapshot(backed).frontier,
            "a retry after a restart must resume from the restored superseded tap");
    restored.note_hit(*restored_tap);
    require(!restored.snapshot(*restored_tap).superseded,
            "a hit must retain a restored superseded snapshot again");
    restored.check_invariants();

    // A full Host tier restores what fits and nothing else.
    PrefixCacheIndex tiny(small_config(1, 2), backend);
    const BlockIdentity first = source.block_identity(nodes.front());
    require(tiny.restore_block(NodeRef{}, first.lookup_hash, first.tokens, first.extra, true, kNoId).has_value(),
            "one slab must hold one block");
    const BlockIdentity second = source.block_identity(nodes[1]);
    require(!tiny.restore_block(NodeRef{}, second.lookup_hash, second.tokens, second.extra, true, kNoId).has_value(),
            "restoring must not evict to make room");
    tiny.check_invariants();
}

// A restore whose bookkeeping allocation fails at any position (the slab list's room, the entry's lists) hands back
// every Host slab and SSD claim it took: the next restore and an ordinary reservation have the whole budget.
void test_failed_restore_returns_its_slabs() {
    RecordingBackend backend;
    const auto ssd_config = [](std::uint32_t host_slabs, std::uint32_t ssd_slabs) {
        PrefixIndexConfig config = small_config(host_slabs, 0);
        config.ssd_slabs         = ssd_slabs;
        return config;
    };
    const auto tail = make_tokens(10, 70);
    const std::vector<std::uint32_t> ssd_slabs{0, 1, 2, 3, 4}; // four image slabs and the tail's
    const auto block_tokens = make_tokens(64, 71);
    const auto block_hashes = block_lookup_hashes(block_tokens, {});
    std::uint32_t positions = 0;
    for (std::uint32_t skip = 0;; ++skip) {
        PrefixCacheIndex index(ssd_config(16, 64), backend);
        testing::fail_restore_allocation(skip);
        bool failed = false;
        try {
            const auto block = index.restore_block(NodeRef{}, block_hashes[0], block_tokens, 0, true, 5);
            require(block.has_value(), "the first block restores");
            const auto snapshot = index.restore_snapshot(NodeRef{}, 10, tail, SnapshotKind::Endpoint, 0, false, true,
                                                         ssd_slabs, false);
            require(snapshot.has_value(), "the root-anchored snapshot restores");
        } catch (const std::bad_alloc&) { failed = true; }
        const std::uint32_t seen = testing::restore_allocations_seen();
        if (!failed) {
            index.finish_ssd_restore();
            index.check_invariants();
            require(skip == seen, "the failpoint must reach every restore allocation before the control run");
            require(index.stats().host_free_slabs == 16 - 1 - 5, "the control restore takes its slabs");
            positions = skip;
            break;
        }
        const auto stats = index.stats();
        require(stats.snapshots == 0 && stats.host_free_slabs == (stats.nodes == 0 ? 16U : 15U),
                "a failed restore must return the Host slabs it took");
        // The SSD claim is back too: the same SSD slabs restore again, and the Host budget is whole.
        const auto again = index.restore_snapshot(NodeRef{}, 10, tail, SnapshotKind::Endpoint, 0, false, true,
                                                  ssd_slabs, false);
        require(again.has_value() && index.stats().host_free_slabs == stats.host_free_slabs - 5,
                "the next restore must use the slabs and SSD claims the failed one returned");
        index.finish_ssd_restore();
        index.check_invariants();
    }
    require(positions >= 4, "a block and a snapshot restore allocate at several points");

    // Every position of a snapshot restore, then an ordinary reservation of the whole Host tier (four images).
    std::uint32_t failures = 0;
    for (std::uint32_t skip = 0;; ++skip) {
        PrefixCacheIndex index(ssd_config(16, 64), backend);
        testing::fail_restore_allocation(skip);
        bool failed = false;
        try {
            (void)index.restore_snapshot(NodeRef{}, 10, tail, SnapshotKind::Endpoint, 0, false, true, ssd_slabs, false);
        } catch (const std::bad_alloc&) { failed = true; }
        (void)testing::restore_allocations_seen();
        if (!failed) { break; }
        ++failures;
        index.finish_ssd_restore();
        index.check_invariants();
        std::vector<HostImageReservation> held;
        for (int k = 0; k < 4; ++k) {
            auto image = index.reserve_host_image(false, std::numeric_limits<double>::infinity());
            require(image.has_value(), "a failed restore left less than the full Host budget");
            held.push_back(std::move(*image));
        }
    }
    require(failures >= 3, "a snapshot restore allocates at several points");
}

void test_tail_device_fill() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64, 2), backend);
    const auto tokens = make_tokens(64, 31);
    const auto path   = insert_sequence(index, backend, tokens);
    backup_node(index, path[0]);
    const auto tail_tokens      = make_tokens(10, 32);
    const auto slot             = index.acquire_device_slot();
    const std::uint32_t tail_id = backend.allocate();
    const PublishResult endpoint =
        index.publish_snapshot(path[0], 74, tail_tokens, tail_id, *slot, SnapshotKind::Endpoint);
    require(endpoint.created, "endpoint not created");
    backup_snapshot(index, endpoint.snapshot);
    require(index.snapshot(endpoint.snapshot).host_slabs.size() == 5,
            "a host-backed tail needs its own slab");
    index.release_path(path);
    // Evict the block and the tail; both are host-backed so the snapshot survives.
    require(index.evict_device_blocks(2) == 2, "block and tail must be evictable");
    require(backend.live.count(tail_id) == 0, "the tail's device page must be released");
    const SnapshotView evicted = index.snapshot(endpoint.snapshot);
    require(index.valid(endpoint.snapshot) && evicted.tail_device_copy == CopyState::Absent,
            "a backed tail survives host-only");

    auto prompt = tokens;
    prompt.insert(prompt.end(), tail_tokens.begin(), tail_tokens.end());
    prompt.push_back(7);
    const auto hashes = block_lookup_hashes(prompt, {});
    const MatchResult match =
        index.match(prompt, hashes, {}, static_cast<std::uint32_t>(prompt.size()));
    require(match.candidates.size() == 1 && match.candidates[0].tail &&
                !match.candidates[0].tail_on_device,
            "a host-only tail must be reported");

    // Abort then complete a restore of the tail.
    index.pin_snapshot(endpoint.snapshot);
    require_throws([&] { index.complete_tail_device_fill(endpoint.snapshot); }, "no fill open");
    const std::uint32_t first = backend.allocate();
    index.begin_tail_device_fill(endpoint.snapshot, first);
    index.abort_tail_device_fill(endpoint.snapshot);
    require(backend.live.count(first) == 0, "an aborted tail fill must return its page");
    const std::uint32_t second = backend.allocate();
    index.begin_tail_device_fill(endpoint.snapshot, second);
    index.complete_tail_device_fill(endpoint.snapshot);
    index.unpin_snapshot(endpoint.snapshot);
    index.check_invariants();
    const SnapshotView restored = index.snapshot(endpoint.snapshot);
    require(restored.tail_device_copy == CopyState::Resident && restored.tail_device == second,
            "a completed tail fill is resident");
    require(index.evict_device_blocks(1) == 1 && backend.live.count(second) == 0,
            "a restored tail is evictable again");
    index.check_invariants();
}

void test_device_slots() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64, 1), backend);
    const auto a             = make_tokens(64, 13);
    const auto path_a        = insert_sequence(index, backend, a);
    const SnapshotRef snap_a = publish_tap(index, path_a[0]);
    require(!index.acquire_device_slot(0.0).has_value(),
            "an unbacked slot must not be taken for a snapshot worth less");
    backup_snapshot(index, snap_a);
    const auto slot = index.acquire_device_slot();
    require(slot.has_value(), "a backed slot must be reusable");
    require(index.valid(snap_a) && index.snapshot(snap_a).device_slot == kNoId,
            "the evicted slot's snapshot must survive host-only");
    index.release_device_slot(*slot);

    // Unbacked with permission: the owner is lost.
    const auto b             = make_tokens(64, 14);
    const auto path_b        = insert_sequence(index, backend, b);
    const SnapshotRef snap_b = publish_tap(index, path_b[0]);
    const auto forced        = index.acquire_device_slot();
    require(forced.has_value() && !index.valid(snap_b), "unbacked slot eviction loses its owner");
    index.release_device_slot(*forced);
    index.release_path(path_a);
    index.release_path(path_b);
    index.check_invariants();
}

void test_supersession() {
    RecordingBackend backend;
    // 20 slabs: a tail-less image takes 4, an image with a tail 5.
    PrefixCacheIndex index(small_config(20, 8), backend);
    const auto tokens = make_tokens(64 * 12 + 1, 30);
    const auto path   = insert_sequence(index, backend, tokens);
    const SnapshotRef shared =
        publish_at(index, backend, path, tokens, 64 * 2, SnapshotKind::Boundary);
    const SnapshotRef first =
        publish_at(index, backend, path, tokens, 64 * 3 + 10, SnapshotKind::Endpoint);
    const SnapshotRef second =
        publish_at(index, backend, path, tokens, 64 * 7 + 20, SnapshotKind::Endpoint);
    // A second branch sharing five blocks continues past the boundary differently: from here on
    // it serves two conversations.
    std::vector<TokenId> other(tokens.begin(), tokens.begin() + 64 * 5);
    const auto suffix = make_tokens(64 * 4 + 1, 31);
    other.insert(other.end(), suffix.begin(), suffix.end());
    const auto other_path = insert_sequence(index, backend, other);
    index.supersede(shared);
    require(!index.snapshot(shared).superseded,
            "a boundary another conversation continued from must not be superseded");
    index.supersede(first);
    require(index.snapshot(first).superseded, "the resumed snapshot must be superseded");
    index.note_hit(first);
    require(!index.snapshot(first).superseded, "a hit must retain a superseded snapshot again");
    // Hits make `first` the most valuable snapshot by GDSF; superseding it must still put it first.
    for (int hit = 0; hit < 4; ++hit) { index.note_hit(first); }
    index.supersede(first);
    index.check_invariants();

    // The second branch hangs below `first`, whose tail lies in a shared block.
    const SnapshotRef branch =
        publish_at(index, backend, other_path, other, 64 * 6 + 3, SnapshotKind::Endpoint);

    for (const SnapshotRef snapshot : {shared, first, second, branch}) {
        backup_snapshot(index, snapshot);
    }
    require(index.stats().host_free_slabs == 1, "the Host tier must be nearly full");
    const SnapshotRef tip = publish_at(index, backend, path, tokens, 64 * 11, SnapshotKind::Tap);
    backup_snapshot(index, tip);
    require(!index.valid(first), "the superseded snapshot must be evicted first, entirely");
    require(index.stats().superseded_evictions == 1 && index.stats().host_snapshot_evictions == 1,
            "exactly one superseded eviction");
    require(index.valid(shared) && index.valid(second) && index.valid(branch) && index.valid(tip),
            "retained snapshots must survive");
    index.release_path(path);
    index.release_path(other_path);
    index.check_invariants();
}

// Without a Host tier a slot's owner is lost when the slot is taken, so value decides (§9.2): a
// short request's snapshot must not push out the one a long conversation resumes from, and a
// snapshot worth less than every owner takes no slot.
void test_unbacked_slot_values() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(0, 2), backend);
    const auto long_tokens = make_tokens(64 * 20, 50);
    const auto long_path   = insert_sequence(index, backend, long_tokens);
    const SnapshotRef long_end =
        publish_at(index, backend, long_path, long_tokens, 64 * 20, SnapshotKind::Endpoint);
    const auto short_tokens = make_tokens(64 * 2, 51);
    const auto short_path   = insert_sequence(index, backend, short_tokens);
    const SnapshotRef short_end =
        publish_at(index, backend, short_path, short_tokens, 64 * 2, SnapshotKind::Endpoint);

    // Another short request's endpoint may take the short endpoint's slot, never the long one's.
    const auto other      = make_tokens(64 * 2, 52);
    const auto other_path = insert_sequence(index, backend, other);
    const auto slot       = index.acquire_device_slot(index.estimate_priority(0, 128, false, other_path));
    require(slot.has_value() && index.valid(long_end) && !index.valid(short_end),
            "the least valuable unbacked snapshot must lose its slot first");
    const SnapshotRef other_end =
        index.publish_snapshot(other_path[1], 128, {}, std::nullopt, *slot, SnapshotKind::Endpoint)
            .snapshot;
    // Device-only owners hold at most D - 1 slots, but the rotation never takes the most valuable
    // one's slot: with the less valuable owner pinned, the long one is the only evictable owner and
    // keeps its slot (the pin is released later, and the rotation resumes then).
    index.pin_snapshot(other_end);
    require(!index.acquire_device_slot(0.0).has_value() && index.valid(long_end) && index.valid(other_end),
            "the rotation must not take the most valuable Device-only owner's slot");
    index.unpin_snapshot(other_end);
    // With both slots theirs, even a snapshot worth less than every owner takes the least valuable
    // one's slot, and the long one keeps its own.
    const auto rotated = index.acquire_device_slot(0.0);
    require(rotated.has_value() && index.valid(long_end) && !index.valid(other_end),
            "Device-only owners must not hold every slot for good");
    index.release_device_slot(*rotated);
    index.release_path(long_path);
    index.release_path(short_path);
    index.release_path(other_path);
    index.check_invariants();
}

// A Host-backed owner and a Device-only one: below the Device-only owner's value, a new snapshot
// takes the backed owner's Device copy, never the Device-only one (its last copy).
void test_unbacked_slot_kept_beside_backed_owner() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64, 2), backend);
    const auto long_tokens = make_tokens(64 * 20, 60);
    const auto long_path   = insert_sequence(index, backend, long_tokens);
    const SnapshotRef long_end =
        publish_at(index, backend, long_path, long_tokens, 64 * 20, SnapshotKind::Endpoint);
    const auto short_tokens = make_tokens(64 * 2, 61);
    const auto short_path   = insert_sequence(index, backend, short_tokens);
    const SnapshotRef backed =
        publish_at(index, backend, short_path, short_tokens, 64 * 2, SnapshotKind::Endpoint);
    backup_snapshot(index, backed);
    const auto slot = index.acquire_device_slot(0.0);
    require(slot.has_value() && index.valid(long_end) && index.valid(backed) &&
                index.snapshot(backed).device_slot == kNoId &&
                index.snapshot(long_end).device_slot != kNoId,
            "a backed owner gives up its Device copy before a Device-only owner its last copy");
    index.release_device_slot(*slot);
    index.release_path(long_path);
    index.release_path(short_path);
    index.check_invariants();
}

// A supersession undone (the deeper snapshot never came) leaves the snapshot retained: it is no
// longer the first Host victim, and its retained ancestors are valued as before.
void test_unsupersede_restores_retention() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(8, 2), backend);
    const auto tokens       = make_tokens(64 * 4, 62);
    const auto path         = insert_sequence(index, backend, tokens);
    const SnapshotRef first = publish_at(index, backend, path, tokens, 64 * 2, SnapshotKind::Tap);
    const SnapshotRef second = publish_at(index, backend, path, tokens, 64 * 4, SnapshotKind::Tap);
    require(index.supersede(first), "a retained tap must report its supersession");
    require(!index.supersede(first), "a superseded tap must not report a second supersession");
    require(index.snapshot(first).superseded, "supersede did not mark the tap");
    index.check_invariants();
    index.unsupersede(first);
    require(!index.snapshot(first).superseded && index.valid(second),
            "unsupersede must retain the tap again");
    index.release_path(path);
    index.check_invariants();
}

// A snapshot's Host write only displaces snapshots worth no more than itself (§9.3): a tap just
// past a conversation's boundary must not push another conversation's boundary out of the Host
// tier. Rejected, it stays Device-only.
// IC-D60: a Host tier full of conversations that were each resumed from takes new ones in the end: a conversation resumed from
// h times outlasts h new ones of its size. A claim offered again counts once.
void test_refusals_age_the_host_tier() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(8, 0), backend); // room for two images
    std::uint32_t seed = 860;
    const auto offer   = [&](unsigned times) {
        const auto path = insert_sequence(index, backend, make_tokens(256, seed++));
        std::optional<SnapshotRef> kept;
        const double claim = index.estimate_priority(0, 256, false, path);
        for (unsigned i = 0; i < times && !kept; ++i) {
            if (auto image = index.reserve_host_image(false, claim)) {
                kept = index.publish_host_snapshot(path[3], 256, {}, std::nullopt, std::move(*image), SnapshotKind::Endpoint).snapshot;
            }
        }
        index.release_path(path);
        return kept;
    };
    const auto once = offer(1), often = offer(1);
    require(once && often, "the tier has room for the first two");
    index.note_hit(*once);
    for (int i = 0; i < 3; ++i) { index.note_hit(*often); }

    require(!offer(5) && index.valid(*once) && index.valid(*often), "a new conversation is worth less than one resumed from");
    const auto second = offer(1);
    require(second && !index.valid(*once) && index.valid(*often), "the second new conversation takes the room of the one resumed from once");
    unsigned kept = 0;
    for (int i = 0; i < 8; ++i) { kept += offer(1) ? 1U : 0U; }
    require(kept >= 7 && !index.valid(*often), "the tier kept " + std::to_string(kept) + " of the next 8 conversations");
    index.check_invariants();
}
void test_host_write_admission() {
    RecordingBackend backend;
    // 4 slabs: one tail-less image.
    PrefixCacheIndex index(small_config(4, 4), backend);
    const auto a      = make_tokens(64 * 8, 56);
    const auto path_a = insert_sequence(index, backend, a);
    const SnapshotRef valuable =
        publish_at(index, backend, path_a, a, 64 * 8, SnapshotKind::Boundary);
    backup_snapshot(index, valuable);
    const auto b            = make_tokens(64 * 1, 57);
    const auto path_b       = insert_sequence(index, backend, b);
    const SnapshotRef cheap = publish_tap(index, path_b[0]);
    index.pin_snapshot(cheap);
    require(!index.begin_snapshot_host_fill(cheap),
            "a snapshot worth less must not displace a Host snapshot worth more");
    index.unpin_snapshot(cheap);
    require(index.snapshot(valuable).host == CopyState::Resident &&
                index.snapshot(cheap).host == CopyState::Absent,
            "the rejected snapshot stays Device-only and the valuable one keeps its Host copy");
    index.release_path(path_a);
    index.release_path(path_b);
    index.check_invariants();
}

// A transfer holds only the Device copy it reads or writes: its node's ancestors stay indexed (and an
// unbacked one keeps its Device copy, its eviction would remove the subtree), but a backed ancestor's
// Device copy stays evictable, as under a retained node or a pinned snapshot. The Device copies only
// transfers hold are counted as room once they land.
// A restore pins every block of its path, each below the last. A node holds one pin of its parent, so the walk of a block below
// a pinned one ends at once; with a pin of every ancestor for each block, a path's root held as many pins as the path had
// blocks, and 2,500 blocks took the Engine's thread 22 ms (IC-95).
void test_pins_of_a_path_do_not_add_up() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(), backend);
    const auto path = insert_sequence(index, backend, make_tokens(64 * 40, 92));
    require(index.node(path[0]).pins == 2 && index.node(path[39]).pins == 1, "a mapped path holds one pin a block and one for its child");
    for (const NodeRef node : path) { index.pin_node(node); }
    index.check_invariants();
    require(index.node(path[0]).pins == 3 && index.node(path[39]).pins == 2, "a transfer's pins add up along the path");
    index.release_path(path);
    index.check_invariants();
    require(index.device_transfer_held_blocks() == 40 && index.device_evictable_blocks() == 0, "the transfers hold every block");
    // The deepest one keeps the whole path indexed, whichever order the others go in.
    for (std::size_t b = 0; b < 39; ++b) { index.unpin_node(path[b]); }
    index.check_invariants();
    require(index.node(path[0]).pins == 1 && index.device_evictable_blocks() == 0 && index.evict_device_blocks(40) == 0,
            "an unbacked ancestor of a pinned block was evicted");
    index.unpin_node(path[39]);
    index.check_invariants();
    require(index.node(path[0]).pins == 0 && index.device_evictable_blocks() == 40, "the last pin did not free the path");
}

void test_transfer_pins_hold_only_their_block() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64, 2), backend);
    const auto tokens = make_tokens(64 * 4, 90);
    const auto path   = insert_sequence(index, backend, tokens);
    const SnapshotRef tap = publish_at(index, backend, path, tokens, 64 * 4, SnapshotKind::Tap);
    for (std::size_t b = 0; b < 3; ++b) { backup_node(index, path[b]); }
    index.release_path(path);
    index.check_invariants();
    require(index.device_evictable_blocks() == 4 && index.device_transfer_held_blocks() == 0,
            "an unpinned path is evictable");
    // The deepest block's Host write (pin_node then the fill).
    index.pin_node(path[3]);
    require(index.begin_host_fill(path[3]).has_value(), "no slab for the deepest block");
    index.check_invariants();
    for (std::size_t b = 0; b < 3; ++b) {
        require(index.node(path[b]).evictable, "a backed ancestor of a written block must stay evictable");
    }
    require(!index.node(path[3]).evictable && index.node(path[3]).transfer_held &&
                index.device_transfer_held_blocks() == 1 && index.device_evictable_blocks() == 3,
            "the written block's Device copy is held by its transfer alone");
    require(index.evict_device_blocks(3) == 3, "the ancestors' Device copies must be evictable");
    for (std::size_t b = 0; b < 3; ++b) {
        require(index.valid(path[b]) && index.node(path[b]).host == CopyState::Resident &&
                    index.node(path[b]).device == CopyState::Absent,
                "an evicted ancestor keeps its node and Host copy");
    }
    index.complete_host_fill(path[3]);
    index.unpin_node(path[3]);
    index.check_invariants();
    require(index.node(path[3]).evictable && index.device_transfer_held_blocks() == 0,
            "a landed write releases its block");
    // A pinned snapshot and a retained node keep their backed path's Device copies evictable.
    index.pin_snapshot(tap);
    index.retain_node(path[3]);
    require(index.node(path[3]).evictable, "a retained backed node stays evictable");
    index.unretain_node(path[3]);
    index.unpin_snapshot(tap);
    index.check_invariants();

    // Unbacked ancestors of a transfer keep their Device copies: evicting one would remove the subtree.
    const auto other      = make_tokens(64 * 3, 91);
    const auto other_path = insert_sequence(index, backend, other);
    (void)publish_at(index, backend, other_path, other, 64 * 3, SnapshotKind::Tap);
    index.release_path(other_path);
    index.pin_node(other_path[2]);
    index.check_invariants();
    require(!index.node(other_path[0]).evictable && !index.node(other_path[1]).evictable,
            "an unbacked ancestor of a transfer must keep its Device copy");
    index.unpin_node(other_path[2]);
    index.retain_node(other_path[1]);
    require(!index.node(other_path[1]).evictable && !index.node(other_path[0]).evictable,
            "a retained unbacked node and its ancestors keep their Device copies");
    index.unretain_node(other_path[1]);
    index.check_invariants();
    require(index.node(other_path[0]).evictable, "released, the unbacked path is evictable again");
}

// An allocation evicts only when what its order may take covers it: a resume point (an infinite claim)
// against a Host tier of held snapshots and one unheld one too small for it fails and keeps the unheld
// one, instead of evicting it for nothing (the order used to evict every unheld victim first).
void test_infeasible_allocation_evicts_nothing() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(12, 4), backend); // three tail-less images fill the Host tier
    std::vector<SnapshotRef> images;
    std::vector<std::vector<NodeRef>> paths;
    for (std::uint32_t seed = 0; seed < 3; ++seed) {
        const auto tokens = make_tokens(64 * 2, 100 + seed);
        paths.push_back(insert_sequence(index, backend, tokens));
        images.push_back(publish_at(index, backend, paths.back(), tokens, 64 * 2, SnapshotKind::Tap));
        backup_snapshot(index, images.back());
    }
    index.set_queue_holds(std::span<const SnapshotRef>(images.data(), 2));
    const auto tokens       = make_tokens(64 * 2 + 10, 110);
    const auto path         = insert_sequence(index, backend, tokens);
    const SnapshotRef tailed = publish_at(index, backend, path, tokens, 64 * 2 + 10, SnapshotKind::Endpoint);
    index.pin_snapshot(tailed);
    require(!index.begin_snapshot_host_fill(tailed, std::numeric_limits<double>::infinity()),
            "five slabs cannot come from one unheld four-slab image");
    index.unpin_snapshot(tailed);
    require(index.valid(images[2]) && index.snapshot(images[2]).host == CopyState::Resident,
            "an allocation that cannot complete must evict nothing");
    index.set_queue_holds({});
    for (const auto& p : paths) { index.release_path(p); }
    index.release_path(path);
    index.check_invariants();
}

// A paused request's resume point is admitted with an infinite claim: it displaces a retained Host
// snapshot worth more than itself, but never a held one (the source of a request waiting to resume).
void test_resume_point_admission() {
    for (const bool held : {false, true}) {
        RecordingBackend backend;
        PrefixCacheIndex index(small_config(4, 4), backend); // one tail-less image
        const auto a      = make_tokens(64 * 8, 56);
        const auto path_a = insert_sequence(index, backend, a);
        const SnapshotRef valuable = publish_at(index, backend, path_a, a, 64 * 8, SnapshotKind::Boundary);
        backup_snapshot(index, valuable);
        if (held) { index.set_queue_holds(std::span<const SnapshotRef>(&valuable, 1)); }
        const auto b             = make_tokens(64 * 1, 57);
        const auto path_b        = insert_sequence(index, backend, b);
        const SnapshotRef paused = publish_tap(index, path_b[0]);
        index.pin_snapshot(paused);
        require(!index.begin_snapshot_host_fill(paused), "its own priority does not displace the valuable snapshot");
        const bool admitted = index.begin_snapshot_host_fill(paused, std::numeric_limits<double>::infinity());
        require(admitted == !held, held ? "a held snapshot must keep its Host copy against any claim"
                                        : "a resume point must displace an unheld retained snapshot");
        if (admitted) {
            index.complete_snapshot_host_fill(paused);
            require(!index.valid(valuable) || index.snapshot(valuable).host == CopyState::Absent,
                    "the displaced snapshot gives up its Host copy");
        }
        index.unpin_snapshot(paused);
        index.set_queue_holds({});
        index.release_path(path_a);
        index.release_path(path_b);
        index.check_invariants();
    }
}

// A paused request's resumes (note_hit counted false) add no GDSF frequency: a source a request
// replays from again and again keeps its value, and a new snapshot of the same value displaces it,
// while as many admissions would have kept it (§9.3). Either kind retains a superseded snapshot again.
void test_resume_hits_add_no_frequency() {
    for (const bool counted : {false, true}) {
        RecordingBackend backend;
        PrefixCacheIndex index(small_config(4, 4), backend); // one tail-less image
        const auto a      = make_tokens(64 * 8, 58);
        const auto path_a = insert_sequence(index, backend, a);
        const SnapshotRef source = publish_at(index, backend, path_a, a, 64 * 8, SnapshotKind::Boundary);
        backup_snapshot(index, source);
        require(index.supersede(source), "the source must be superseded");
        index.note_hit(source, counted);
        require(!index.snapshot(source).superseded, "a hit of either kind must retain the source again");
        for (int hit = 0; hit < 3; ++hit) { index.note_hit(source, counted); }
        require(index.snapshot(source).hits == (counted ? 4U : 0U), "only admissions count as hits");
        const auto c      = make_tokens(64 * 8, 59);
        const auto path_c = insert_sequence(index, backend, c);
        const SnapshotRef next = publish_at(index, backend, path_c, c, 64 * 8, SnapshotKind::Boundary);
        index.pin_snapshot(next);
        const bool admitted = index.begin_snapshot_host_fill(next);
        require(admitted == !counted, counted ? "a source admissions hit four times outranks a new snapshot"
                                              : "a source only resumes hit must not outrank a new snapshot");
        if (admitted) { index.complete_snapshot_host_fill(next); }
        index.unpin_snapshot(next);
        index.release_path(path_a);
        index.release_path(path_c);
        index.check_invariants();
    }
}

// A boundary no other conversation continued from is just its lineage's snapshot: superseded
// when the lineage moves past it, and retained again by a later hit.
void test_unshared_boundary() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(20, 4), backend);
    const auto tokens = make_tokens(64 * 6, 58);
    const auto path   = insert_sequence(index, backend, tokens);
    const SnapshotRef boundary =
        publish_at(index, backend, path, tokens, 64 * 2 + 5, SnapshotKind::Boundary);
    index.supersede(boundary);
    require(index.snapshot(boundary).superseded,
            "a boundary no other conversation shares must be superseded like any snapshot");
    index.note_hit(boundary);
    require(!index.snapshot(boundary).superseded, "a hit must retain it again");
    index.release_path(path);
    index.check_invariants();
}

// A lineage that resumes from a tap and goes past an endpoint below it (a client re-rendering the
// reply, a retry, a branch) supersedes that endpoint before the tap, unless the endpoint has been
// resumed from or the tap is a Boundary. Device-only, the endpoint then gives up its slot first.
void test_passed_endpoints() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(0, 4), backend);
    const auto main      = make_tokens(64 * 6, 70);
    const auto main_path = insert_sequence(index, backend, main);
    const SnapshotRef tap = publish_at(index, backend, main_path, main, 64 * 2, SnapshotKind::Tap);
    const SnapshotRef dead =
        publish_at(index, backend, main_path, main, 64 * 3 + 10, SnapshotKind::Endpoint);
    // An endpoint below the same tap that a later request resumed from: an exact-replay client.
    std::vector<TokenId> replayed(main.begin(), main.begin() + 64 * 2);
    const auto replayed_suffix = make_tokens(64 * 2, 71);
    replayed.insert(replayed.end(), replayed_suffix.begin(), replayed_suffix.end());
    const auto replayed_path = insert_sequence(index, backend, replayed);
    const SnapshotRef hit =
        publish_at(index, backend, replayed_path, replayed, 64 * 3 + 5, SnapshotKind::Endpoint);
    index.note_hit(hit);
    const auto unrelated      = make_tokens(64 * 2, 73);
    const auto unrelated_path = insert_sequence(index, backend, unrelated);
    const SnapshotRef other =
        publish_at(index, backend, unrelated_path, unrelated, 64 * 2, SnapshotKind::Tap);

    // A continuation that ends before leaving the endpoint's path passes nothing.
    index.supersede(tap, std::span<const TokenId>(main.data() + 64 * 2, 30));
    require(index.snapshot(tap).superseded && !index.snapshot(dead).superseded,
            "a continuation still on the endpoint's path must not supersede it");

    // The next request shares 150 tokens and goes on differently.
    std::vector<TokenId> next(main.begin(), main.begin() + 150);
    const auto next_suffix = make_tokens(64 * 5 - 150, 72);
    next.insert(next.end(), next_suffix.begin(), next_suffix.end());
    // Superseding the tap again while it is superseded does nothing: the endpoint that continuation passes stays
    // retained, as no undo would ever retain it again (it would carry no passed_by).
    require(!index.supersede(tap, std::span<const TokenId>(next.data() + 64 * 2, next.size() - 64 * 2)),
            "a superseded tap was superseded again");
    require(!index.snapshot(dead).superseded,
            "a supersession that did not happen superseded the endpoint its continuation passed");
    index.note_hit(tap);

    const auto next_path = insert_sequence(index, backend, next);
    // A supersession for room that is undone (the capture refused or abandoned) is undone whole: the endpoint it
    // passed is retained again with the tap (hybrid-prefix-cache-spec §9.3).
    require(index.supersede(tap, std::span<const TokenId>(next.data() + 64 * 2, next.size() - 64 * 2)),
            "the tap is superseded");
    require(index.snapshot(dead).superseded, "the passed endpoint is superseded with it");
    index.unsupersede(tap);
    require(!index.snapshot(tap).superseded && !index.snapshot(dead).superseded,
            "an undone supersession retains the endpoint it passed again");
    index.supersede(tap, std::span<const TokenId>(next.data() + 64 * 2, next.size() - 64 * 2));
    require(index.snapshot(dead).superseded && index.snapshot(tap).superseded,
            "the passed endpoint and the resumed tap must both be superseded");
    require(!index.snapshot(hit).superseded, "an endpoint resumed from must stay retained");
    const auto slot = index.acquire_device_slot();
    require(slot.has_value() && !index.valid(dead) && index.valid(tap),
            "the passed endpoint must give up its slot before the lineage's tap");
    index.release_device_slot(*slot);
    require(index.valid(hit) && index.valid(other), "retained snapshots must survive");

    // Below a Boundary the endpoints may be other conversations': they are left alone.
    RecordingBackend boundary_backend;
    PrefixCacheIndex shared(small_config(0, 4), boundary_backend);
    const auto shared_path = insert_sequence(shared, boundary_backend, main);
    const SnapshotRef boundary =
        publish_at(shared, boundary_backend, shared_path, main, 64 * 2, SnapshotKind::Boundary);
    const SnapshotRef theirs =
        publish_at(shared, boundary_backend, shared_path, main, 64 * 3 + 10, SnapshotKind::Endpoint);
    const auto shared_next = insert_sequence(shared, boundary_backend, next);
    shared.supersede(boundary, std::span<const TokenId>(next.data() + 64 * 2, next.size() - 64 * 2));
    require(!shared.snapshot(theirs).superseded,
            "an endpoint below a Boundary must not be superseded by another conversation");

    index.release_path(main_path);
    index.release_path(replayed_path);
    index.release_path(unrelated_path);
    index.release_path(next_path);
    index.check_invariants();
    shared.release_path(shared_path);
    shared.release_path(shared_next);
    shared.check_invariants();
}

// The production failure: a conversation resuming turn after turn under Host pressure, next to a
// deep stale conversation. Each turn resumes from the previous turn's endpoint and publishes a
// deeper one; the new endpoint must always survive to serve the next turn.
void test_lineage_under_pressure() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(16, 4), backend);
    const auto stale_tokens = make_tokens(64 * 40 + 1, 40);
    const auto stale_path   = insert_sequence(index, backend, stale_tokens);
    const SnapshotRef stale =
        publish_at(index, backend, stale_path, stale_tokens, 64 * 40 - 7, SnapshotKind::Endpoint);
    backup_snapshot(index, stale);
    index.release_path(stale_path);

    const auto tokens = make_tokens(64 * 30 + 1, 41);
    const auto path   = insert_sequence(index, backend, tokens);
    // An aligned tap early in the conversation (the Legacy valuation anchored every later
    // endpoint to it and kept evicting them).
    SnapshotRef resume = publish_at(index, backend, path, tokens, 64 * 4, SnapshotKind::Tap);
    backup_snapshot(index, resume);
    for (std::uint32_t turn = 1; turn <= 8; ++turn) {
        const std::uint32_t frontier = 64 * 4 + turn * 200 + 13;
        index.note_hit(resume);
        const SnapshotRef tip =
            publish_at(index, backend, path, tokens, frontier, SnapshotKind::Endpoint);
        index.supersede(resume);
        backup_snapshot(index, tip);
        // Other traffic writes to the Host tier before this conversation's next turn arrives (a
        // short new conversation here): that allocation used to evict the newest endpoint.
        const auto noise_tokens = make_tokens(64 * 2 + 1, 100 + turn);
        const auto noise_path   = insert_sequence(index, backend, noise_tokens);
        backup_snapshot(index, publish_at(index, backend, noise_path, noise_tokens, 64 * 2 - 5,
                                          SnapshotKind::Endpoint));
        index.release_path(noise_path);
        require(index.valid(tip) && index.snapshot(tip).host == CopyState::Resident,
                "the newest endpoint must keep its Host copy");
        const std::vector<TokenId> next(tokens.begin(), tokens.begin() + frontier + 50);
        const auto hashes = block_lookup_hashes(next, {});
        const MatchResult match =
            index.match(next, hashes, {}, static_cast<std::uint32_t>(next.size()));
        require(!match.candidates.empty() && match.candidates.front().snapshot == tip,
                "the next turn must resume from the newest endpoint");
        resume = tip;
    }
    require(index.stats().superseded_evictions >= 6, "superseded endpoints must make the room");
    index.release_path(path);
    index.check_invariants();
}

void test_image_only_host_tier() {
    RecordingBackend backend;
    PrefixIndexConfig config = small_config(8, 1);
    config.image_slabs       = 1;
    config.host_blocks       = false;
    PrefixCacheIndex index(config, backend);
    const auto a      = make_tokens(64, 15);
    const auto path_a = insert_sequence(index, backend, a);
    index.pin_node(path_a[0]);
    require(!index.begin_host_fill(path_a[0]).has_value(),
            "an image-only host tier must not back KV blocks");
    index.unpin_node(path_a[0]);

    // Endpoint with a tail; its host copy holds the image only.
    const auto tail_tokens      = make_tokens(10, 16);
    const auto slot             = index.acquire_device_slot();
    const std::uint32_t tail_id = backend.allocate();
    const PublishResult endpoint =
        index.publish_snapshot(path_a[0], 74, tail_tokens, tail_id, *slot, SnapshotKind::Endpoint);
    backup_snapshot(index, endpoint.snapshot);
    require(index.snapshot(endpoint.snapshot).host_slabs.size() == 1,
            "an image-only host copy must not reserve a tail slab");
    index.release_path(path_a);
    index.check_invariants();

    // The tail is unbacked: evicting it loses the snapshot even though its image is on host.
    std::uint32_t released = 0;
    while (index.valid(endpoint.snapshot) && released < 4) {
        released += index.evict_device_blocks(1);
        index.check_invariants();
    }
    require(!index.valid(endpoint.snapshot), "a snapshot without its tail KV must be removed");
    require(index.stats().host_free_slabs == 8, "the removed snapshot's image slab was leaked");
}

// Operation counts (after NInfer #402's complexity blowup): a Host allocation takes dead blocks from
// their list without scanning the snapshot table; a snapshot eviction scans it once; and a feasibility
// check walks each lineage node at most once, however deep the lineage's snapshots lie.
void test_host_eviction_operation_counts() {
    {
        RecordingBackend backend;
        PrefixCacheIndex index(small_config(16, 2), backend);
        // Eleven blocks: block writes leave one tailed image's five slabs free.
        const auto old_path = insert_sequence(index, backend, make_tokens(64 * 11, 900));
        for (const NodeRef node : old_path) { backup_node(index, node); }
        index.release_path(old_path);
        const PrefixIndexOperations before = index.operations();
        const std::uint64_t reclaims       = index.stats().host_dead_reclaims;
        const auto fresh                   = insert_sequence(index, backend, make_tokens(64 * 11, 901));
        for (const NodeRef node : fresh) { backup_node(index, node); }
        const PrefixIndexOperations after = index.operations();
        require(index.stats().host_dead_reclaims - reclaims == 11, "eleven dead blocks yield their slabs");
        require(after.victim_scans == before.victim_scans && after.room_scans == before.room_scans &&
                    after.snapshot_visits == before.snapshot_visits,
                "evicting dead blocks scanned the snapshot table");
        index.release_path(fresh);
        index.check_invariants();
    }
    {
        constexpr double kAny = std::numeric_limits<double>::infinity();
        RecordingBackend backend;
        PrefixIndexConfig config = small_config(64 * 4, 1);
        config.max_nodes         = 1024;
        config.max_snapshots     = 64;
        PrefixCacheIndex index(config, backend);
        const auto tokens = make_tokens(64 * 512, 902);
        const auto path   = insert_sequence(index, backend, tokens);
        // 64 Host-only snapshots, one every eight blocks of one 512-block lineage, the deepest first in the table.
        for (std::uint32_t depth = 512; depth >= 8; depth -= 8) {
            auto image = index.reserve_host_image(false, kAny);
            require(image.has_value(), "the Host tier holds 64 images");
            require(index.publish_host_snapshot(path[depth - 1U], depth * 64U, {}, std::nullopt, std::move(*image),
                                                SnapshotKind::Tap)
                        .created,
                    "a Host-only snapshot is created");
        }
        require(index.stats().host_free_slabs == 0, "the Host tier is full");
        // A tailed image takes five slabs, one more than any snapshot frees: the check counts two snapshots
        // and the blocks the first leaves dead, walking up from its anchor only as far as the next snapshot.
        const PrefixIndexOperations before = index.operations();
        const std::uint64_t evictions      = index.stats().host_snapshot_evictions;
        auto tailed                        = index.reserve_host_image(true, kAny);
        require(tailed.has_value(), "two snapshots make room for a tailed image");
        const PrefixIndexOperations after = index.operations();
        const std::uint64_t evicted       = index.stats().host_snapshot_evictions - evictions;
        require(evicted == 2, "a tailed image displaces two four-slab images");
        require(after.room_scans - before.room_scans == 1, "one feasibility check per allocation");
        require(after.room_node_visits - before.room_node_visits >= 1 &&
                    after.room_node_visits - before.room_node_visits <= 8 + 1,
                "the feasibility check walked past the next snapshot of the lineage (or not at all)");
        require(after.victim_scans - before.victim_scans == evicted, "one victim scan per snapshot evicted");
        require(after.snapshot_visits - before.snapshot_visits <= (1 + evicted) * config.max_snapshots,
                "victim selection examined more than one table pass per eviction");
        index.release_host_image(std::move(*tailed));
        index.release_path(path);
        index.check_invariants();
    }
}

// NInfer #394's trap: a Host tier full of unrelated requests' snapshots, then a chat of short turns over a
// 5,120-token system prompt. Each turn ends with an endpoint, which alone keeps the turn's few tokens and is
// valued low (GDSF), so its Host write is refused; the next turn must still resume from it rather than fall
// back to the system prompt's tap.
void test_short_turns_over_a_full_host_tier() {
    RecordingBackend backend;
    PrefixIndexConfig config = small_config(64, 2); // 16 images
    config.max_nodes         = 2048;
    config.max_snapshots     = 64;
    PrefixCacheIndex index(config, backend);
    constexpr double kAny = std::numeric_limits<double>::infinity();
    for (std::uint32_t other = 0; other < 16; ++other) {
        const auto path = insert_sequence(index, backend, make_tokens(64 * 32, 1000 + other));
        auto image      = index.reserve_host_image(false, kAny);
        require(image.has_value(), "the unrelated requests fill the Host tier");
        (void)index.publish_host_snapshot(path.back(), 64 * 32, {}, std::nullopt, std::move(*image),
                                          SnapshotKind::Endpoint);
        index.release_path(path);
    }
    require(index.stats().host_free_slabs == 0, "the Host tier is full");

    std::vector<TokenId> history = make_tokens(64 * 80, 2000); // the system prompt
    const auto system_path       = insert_sequence(index, backend, history);
    const SnapshotRef system_tap = publish_at(index, backend, system_path, history, 64 * 80, SnapshotKind::Boundary);
    index.release_path(system_path);
    SnapshotRef previous;
    std::uint32_t previous_end = 64 * 80;
    for (std::uint32_t turn = 0; turn < 8; ++turn) {
        // The user's message, then the reply; the next request sends both back.
        const auto user = make_tokens(40, 3000 + turn);
        history.insert(history.end(), user.begin(), user.end());
        const auto hashes      = block_lookup_hashes(history, {});
        const MatchResult seen = index.match(history, hashes, {}, static_cast<std::uint32_t>(history.size()));
        require(!seen.candidates.empty() && seen.candidates.front().frontier >= previous_end,
                "turn " + std::to_string(turn) + " resumed from " +
                    std::to_string(seen.candidates.empty() ? 0U : seen.candidates.front().frontier) +
                    ", not from the previous turn's end " + std::to_string(previous_end));
        const auto reply = make_tokens(100, 4000 + turn);
        history.insert(history.end(), reply.begin(), reply.end());
        const auto path         = insert_sequence(index, backend, history);
        const auto end          = static_cast<std::uint32_t>(history.size());
        const SnapshotRef ended = publish_at(index, backend, path, history, end, SnapshotKind::Endpoint);
        index.pin_snapshot(ended);
        if (index.begin_snapshot_host_fill(ended)) { index.complete_snapshot_host_fill(ended); }
        index.unpin_snapshot(ended);
        // The lineage moved past its previous endpoint (hybrid_supersede_resume).
        if (previous.valid() && index.valid(previous)) { (void)index.supersede(previous); }
        index.release_path(path);
        index.check_invariants();
        previous     = ended;
        previous_end = end;
    }
    (void)system_tap; // it may have yielded its Device slot to an endpoint: no turn needed it
}

// RAM pressure while requests run: begin_host_shrink evicts as an allocation would until what is in use fits below
// the limit and retires the slabs from the ceiling on (no allocation takes them); plan_host_moves pairs what stays past
// it with free slabs below (the caller copies), a pinned entry included (a running sequence's path), and an entry that
// leaves meanwhile gives its destination back at commit_host_moves; finish_host_shrink ends it once nothing past the
// ceiling is in use. grow_host brings the slabs back as free ones.
void test_host_tier_resize() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64, 0), backend);
    constexpr double kAny = std::numeric_limits<double>::infinity();
    std::vector<std::vector<NodeRef>> paths;
    std::vector<SnapshotRef> snapshots;
    for (std::uint32_t s = 0; s < 6; ++s) {
        paths.push_back(insert_sequence(index, backend, make_tokens(64 * 2, 700 + s)));
        auto image = index.reserve_host_image(false, kAny);
        require(image.has_value(), "an image reservation");
        snapshots.push_back(
            index.publish_host_snapshot(paths.back()[1], 128, {}, std::nullopt, std::move(*image), SnapshotKind::Tap).snapshot);
    }
    for (const auto& path : paths) {
        for (const NodeRef node : path) { backup_node(index, node); }
    }
    // Five sequences ended; the last still runs, its path pinned.
    for (std::size_t s = 0; s + 1 < paths.size(); ++s) { index.release_path(paths[s]); }
    index.check_invariants();
    require(index.stats().host_free_slabs == 64 - 36 && index.stats().host_slab_limit == 64,
            "six images and twelve blocks take 36 slabs");
    const auto owned_below = [&](std::uint32_t limit) {
        for (const auto& path : paths) {
            for (const NodeRef node : path) {
                if (index.valid(node) && index.node(node).host != CopyState::Absent && index.node(node).host_slab >= limit) {
                    return false;
                }
            }
        }
        for (const SnapshotRef snapshot : snapshots) {
            if (!index.valid(snapshot)) { continue; }
            for (const std::uint32_t slab : index.snapshot(snapshot).host_slabs) {
                if (slab >= limit) { return false; }
            }
        }
        return true;
    };
    const std::uint32_t pinned_top = std::max(index.node(paths[5][0]).host_slab, index.node(paths[5][1]).host_slab);
    require(pinned_top >= 20, "the running sequence's blocks lie past the cut");
    const std::uint32_t dead_slab = index.node(paths[2][0]).host_slab; // its snapshot goes in the eviction below

    require(index.begin_host_shrink(18, 4) == 20 && index.host_shrinking() && index.host_ceiling() == 20 &&
                index.stats().host_slab_limit == 64,
            "the ceiling is the limit rounded up to the granule; the limit stays until the shrink ends");
    index.check_invariants();
    require(index.stats().host_snapshot_evictions > 0, "the shrink evicted to fit");
    require_throws([&] { (void)index.begin_host_shrink(8, 4); }, "one shrink at a time");
    require_throws([&] { index.grow_host(64); }, "no growth during a shrink");
    const std::vector<PrefixCacheIndex::HostMove> moves = index.plan_host_moves();
    index.check_invariants();
    require(!moves.empty() && std::all_of(moves.begin(), moves.end(),
                                          [](const auto& move) { return move.from >= 20 && move.to < 20; }),
            "what stays past the ceiling is paired with free slabs below it");
    require(index.node(paths[2][0]).host == CopyState::Absent &&
                std::none_of(moves.begin(), moves.end(), [&](const auto& move) { return move.from == dead_slab; }),
            "dead KV past the ceiling (its snapshot evicted) is dropped, not copied");
    require(std::any_of(moves.begin(), moves.end(), [&](const auto& move) { return move.from == pinned_top; }),
            "a pinned path's block moves too");
    require(index.plan_host_moves().empty(), "a planned move is planned once");
    // Posting the copies can throw (an allocation under the RAM pressure the shrink answers): the plan is undone, so no
    // entry ever takes a destination nothing wrote; every entry keeps its slab, each destination is free again, and the
    // next plan pairs the same entries.
    const std::uint64_t free_planned = index.stats().host_free_slabs;
    index.cancel_host_moves(moves);
    index.check_invariants();
    require(!index.host_moves_pending() && index.stats().host_free_slabs == free_planned + moves.size() &&
                std::any_of(paths[5].begin(), paths[5].end(),
                            [&](NodeRef node) { return index.node(node).host_slab == pinned_top; }),
            "a cancelled plan frees its destinations and moves nothing");
    const std::vector<PrefixCacheIndex::HostMove> again = index.plan_host_moves();
    index.check_invariants();
    const auto sources = [](std::vector<PrefixCacheIndex::HostMove> planned) {
        std::vector<std::uint32_t> from;
        for (const auto& move : planned) { from.push_back(move.from); }
        std::sort(from.begin(), from.end());
        return from;
    };
    require(sources(again) == sources(moves), "a cancelled plan is planned again");
    // An allocation meanwhile takes only slabs below the ceiling.
    auto during = index.reserve_host_image(false, kAny);
    require(during.has_value() && std::all_of(during->slabs.begin(), during->slabs.end(),
                                              [](std::uint32_t slab) { return slab < 20; }),
            "an allocation during the shrink stays below the ceiling");
    index.release_host_image(std::move(*during));
    require(!index.finish_host_shrink(), "the shrink waits for its moves");
    require(index.commit_host_moves() && index.finish_host_shrink(), "the moves commit and the shrink ends");
    index.check_invariants();
    require(!index.host_shrinking() && index.stats().host_slab_limit == 20 && owned_below(20) &&
                index.valid(paths[5][1]) && index.node(paths[5][1]).host == CopyState::Resident,
            "the limit is the ceiling and the running sequence's path is below it");

    // An entry that leaves while its move is planned gives its destination back.
    index.release_path(paths[5]);
    require(index.begin_host_shrink(8, 4) == 8, "a second shrink");
    const std::vector<PrefixCacheIndex::HostMove> second = index.plan_host_moves();
    const auto moving = std::find_if(snapshots.begin(), snapshots.end(), [&](SnapshotRef snapshot) {
        if (!index.valid(snapshot)) { return false; }
        const auto slabs = index.snapshot(snapshot).host_slabs;
        return std::any_of(slabs.begin(), slabs.end(), [](std::uint32_t slab) { return slab >= 8; });
    });
    require(!second.empty() && moving != snapshots.end(), "a snapshot past the second ceiling is planned to move");
    Withdrawal leaving{{}, {*moving}};
    require(index.withdraw(leaving) == 1 && !index.valid(*moving), "the moving snapshot left");
    index.check_invariants();
    (void)index.commit_host_moves();
    index.check_invariants();
    while (!index.finish_host_shrink()) {
        require(!index.plan_host_moves().empty() || index.host_moves_pending(), "an unfinished shrink has moves left");
        (void)index.commit_host_moves();
    }
    index.check_invariants();
    require(index.stats().host_slab_limit == 8 && owned_below(8), "the second shrink ends at its ceiling");

    index.grow_host(64);
    index.check_invariants();
    const PrefixIndexStats grown = index.stats();
    require(grown.host_slab_limit == 64 && grown.host_free_slabs >= 64 - 8, "grow_host frees the retired slabs");
    auto image = index.reserve_host_image(false, kAny);
    require(image.has_value(), "a grown tier reserves again");
    index.release_host_image(std::move(*image));
    index.check_invariants();
}

// Host-born snapshots (images copied straight to Host slabs) on an index without Device snapshot
// slots: reservations, publication with and without a tail, duplicates, Device-tail eviction.
void test_host_born_snapshots() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64, 0), backend);
    require(!index.acquire_device_slot().has_value(), "no Device slot exists to acquire");
    require(index.stats().free_device_slots == 0, "zero Device slots are configured");
    const auto tokens = make_tokens(64 * 2, 50);
    const auto path   = insert_sequence(index, backend, tokens);

    auto image = index.reserve_host_image(false, std::numeric_limits<double>::infinity());
    require(image.has_value() && image->slabs.size() == 4 && !image->tail,
            "an image reservation takes the image's slabs");
    require(index.stats().host_free_slabs == 60, "reserved slabs are not free");
    index.check_invariants();
    const PublishResult tap =
        index.publish_host_snapshot(path[1], 128, {}, std::nullopt, std::move(*image), SnapshotKind::Tap);
    require(tap.created && image->slabs.empty(), "a Host-born tap is published from its reservation");
    const SnapshotView tap_view = index.snapshot(tap.snapshot);
    require(tap_view.device_slot == kNoId && tap_view.host == CopyState::Resident &&
                tap_view.host_slabs.size() == 4 && tap_view.tail_len == 0,
            "a Host-born snapshot is Host-resident with no Device slot");
    index.check_invariants();

    // A duplicate returns the existing snapshot and its slabs to the free list.
    auto again = index.reserve_host_image(false, std::numeric_limits<double>::infinity());
    require(again.has_value() && index.stats().host_free_slabs == 56, "second reservation");
    const PublishResult duplicate =
        index.publish_host_snapshot(path[1], 128, {}, std::nullopt, std::move(*again), SnapshotKind::Tap);
    require(!duplicate.created && duplicate.snapshot == tap.snapshot,
            "a duplicate returns the existing snapshot");
    require(index.stats().host_free_slabs == 60, "a duplicate frees its reserved slabs");
    index.check_invariants();

    // A reservation that does not match the publication is consumed by the refusal, as by every other outcome
    // (the caller cannot tell a refusal from a later throw, so it never gives the slabs back itself).
    const auto tail_tokens = make_tokens(10, 51);
    auto plain             = index.reserve_host_image(false, std::numeric_limits<double>::infinity());
    require(plain.has_value() && index.stats().host_free_slabs == 56, "plain reservation");
    const std::uint32_t refused_tail = backend.allocate();
    require_throws(
        [&] {
            (void)index.publish_host_snapshot(path[1], 138, tail_tokens, refused_tail, std::move(*plain),
                                              SnapshotKind::Endpoint);
        },
        "a tail needs a reservation with a tail slab");
    require(plain->slabs.empty() && index.stats().host_free_slabs == 60 && !backend.live.contains(refused_tail),
            "a refused publication frees the reservation's slabs and releases the tail id");
    index.check_invariants();
    index.release_host_image(std::move(*plain)); // already consumed: nothing to free
    require(index.stats().host_free_slabs == 60, "a consumed reservation frees nothing again");
    index.check_invariants();

    // An endpoint with a tail and a Device tail copy: the tail slab is part of the reservation.
    auto with_tail = index.reserve_host_image(true, std::numeric_limits<double>::infinity());
    require(with_tail.has_value() && with_tail->slabs.size() == 5 && with_tail->tail,
            "a tail reservation adds the tail slab");
    const std::uint32_t tail_id = backend.allocate();
    const PublishResult endpoint = index.publish_host_snapshot(path[1], 138, tail_tokens, tail_id,
                                                               std::move(*with_tail), SnapshotKind::Endpoint);
    require(endpoint.created, "Host-born endpoint not created");
    const SnapshotView endpoint_view = index.snapshot(endpoint.snapshot);
    require(endpoint_view.host_slabs.size() == 5 && endpoint_view.tail_len == 10 &&
                endpoint_view.tail_device == tail_id && endpoint_view.tail_device_copy == CopyState::Resident,
            "the endpoint keeps its tail on both tiers");
    index.check_invariants();
    index.release_path(path);

    // Its Device tail is Host-backed: evicting it keeps the snapshot, and a match plans the
    // tail's restore from its slab.
    require(index.evict_backed_device_blocks(1) == 1 && backend.live.count(tail_id) == 0,
            "the backed Device tail is evictable");
    require(index.valid(endpoint.snapshot) &&
                index.snapshot(endpoint.snapshot).tail_device_copy == CopyState::Absent,
            "the endpoint survives on its Host tail");
    index.check_invariants();
    auto prompt = tokens;
    prompt.insert(prompt.end(), tail_tokens.begin(), tail_tokens.end());
    prompt.push_back(7);
    const auto hashes = block_lookup_hashes(prompt, {});
    const MatchResult match = index.match(prompt, hashes, {}, static_cast<std::uint32_t>(prompt.size()));
    require(match.candidates.size() == 2 && match.candidates[0].snapshot == endpoint.snapshot &&
                match.candidates[0].tail && !match.candidates[0].tail_on_device &&
                !match.candidates[0].image_on_device,
            "the endpoint is matched with its image and tail on the Host");

    // A Host-born tail without a Device copy is valid from the start.
    const auto other_tail = make_tokens(20, 52);
    auto host_tail        = index.reserve_host_image(true, std::numeric_limits<double>::infinity());
    require(host_tail.has_value(), "tail reservation");
    const PublishResult host_only = index.publish_host_snapshot(path[1], 148, other_tail, std::nullopt,
                                                                std::move(*host_tail), SnapshotKind::Endpoint);
    require(host_only.created && index.snapshot(host_only.snapshot).tail_device_copy == CopyState::Absent,
            "a Host-only tail is published");
    index.check_invariants();

    // Without Host blocks a snapshot's tail cannot live on the Host.
    PrefixIndexConfig image_only = small_config(8, 0);
    image_only.image_slabs       = 1;
    image_only.host_blocks       = false;
    RecordingBackend image_backend;
    PrefixCacheIndex image_index(image_only, image_backend);
    require_throws([&] { (void)image_index.reserve_host_image(true, 0.0); },
                   "a Host-born tail requires Host blocks");
    // And without a Host tier nothing can be reserved.
    PrefixCacheIndex device_only(small_config(0, 1), image_backend);
    require(!device_only.reserve_host_image(false, std::numeric_limits<double>::infinity()).has_value(),
            "no Host tier: no reservation");
}

// Reservations evict like begin_snapshot_host_fill, never past their claim, and outstanding
// reservations are never evicted.
void test_host_image_claims() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(12, 0), backend);
    const auto a      = make_tokens(64, 60);
    const auto path_a = insert_sequence(index, backend, a);
    auto first        = index.reserve_host_image(false, std::numeric_limits<double>::infinity());
    require(first.has_value(), "first reservation");
    const PublishResult snap_a =
        index.publish_host_snapshot(path_a[0], 64, {}, std::nullopt, std::move(*first), SnapshotKind::Tap);
    require(snap_a.created, "snapshot a");
    index.release_path(path_a);

    auto held   = index.reserve_host_image(false, 0.0);
    auto second = index.reserve_host_image(false, 0.0);
    require(held.has_value() && second.has_value() && index.stats().host_free_slabs == 0,
            "free slabs need no eviction");
    index.check_invariants();
    require(!index.has_host_image_room(false, index.estimate_priority(0, 64, false, {}) * 0.5) &&
                index.has_host_image_room(false, std::numeric_limits<double>::infinity()) && index.valid(snap_a.snapshot),
            "asking for room answers as a reservation would, and evicts nothing");
    // Every slab is now owned or reserved: a claim below a's value evicts nothing.
    const double value_a = index.estimate_priority(0, 64, false, {});
    require(!index.reserve_host_image(false, value_a * 0.5).has_value() && index.valid(snap_a.snapshot),
            "a reservation must not evict a snapshot worth more than its claim");
    index.check_invariants();
    // A worthy claim evicts a; the outstanding reservations keep their slabs.
    auto third = index.reserve_host_image(false, std::numeric_limits<double>::infinity());
    require(third.has_value() && !index.valid(snap_a.snapshot) &&
                index.stats().host_snapshot_evictions == 1,
            "the GDSF minimum yields its slabs to a worthy reservation");
    index.check_invariants();
    require(!index.has_host_image_room(false, std::numeric_limits<double>::infinity()) &&
                !index.reserve_host_image(false, std::numeric_limits<double>::infinity()).has_value(),
            "reserved slabs are never evicted");
    std::vector<std::uint32_t> all;
    for (const auto* r : {&*held, &*second, &*third}) { all.insert(all.end(), r->slabs.begin(), r->slabs.end()); }
    std::sort(all.begin(), all.end());
    require(std::adjacent_find(all.begin(), all.end()) == all.end() && all.size() == 12,
            "reservations hold distinct slabs");
    index.release_host_image(std::move(*held));
    index.release_host_image(std::move(*second));
    index.release_host_image(std::move(*third));
    require(index.stats().host_free_slabs == 12, "all slabs return");
    index.check_invariants();
}

// Conversations that open with the same two blocks and go on with two of their own are worth the same, so a full Host tier
// takes the newest and gives up the oldest.
void test_claim_shares_blocks() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(8, 0), backend); // room for two images
    const auto conversation = [&](std::uint32_t seed) {
        auto tokens    = make_tokens(128, 80);
        const auto own = make_tokens(128, seed);
        tokens.insert(tokens.end(), own.begin(), own.end());
        return insert_sequence(index, backend, tokens);
    };
    std::vector<SnapshotRef> kept;
    for (const std::uint32_t seed : {81U, 82U}) {
        const auto path = conversation(seed);
        auto image      = index.reserve_host_image(false, index.estimate_priority(0, 256, false, path));
        require(image.has_value(), "the tier has room for the first two");
        kept.push_back(index.publish_host_snapshot(path[3], 256, {}, std::nullopt, std::move(*image), SnapshotKind::Endpoint).snapshot);
        index.release_path(path);
    }
    require(index.stats().host_free_slabs == 0 && index.valid(kept[0]) && index.valid(kept[1]), "both fill it");
    const auto path = conversation(83);
    require(!index.has_host_image_room(false, index.estimate_priority(0, 256, false, {})),
            "charged for the blocks they share, the third would be worth less than either");
    auto image = index.reserve_host_image(false, index.estimate_priority(0, 256, false, path));
    require(image.has_value() && !index.valid(kept[0]) && index.valid(kept[1]), "the third takes the oldest one's room");
    index.release_host_image(std::move(*image));
    index.release_path(path);
    index.check_invariants();
}

// Queue holds (§9.6): a held snapshot is never a Host victim, so a write that would need its slabs
// is refused; its path's Device copies go after every unheld entry of the same kind, host-backed
// before unbacked, the highest rank first.
void test_queue_holds() {
    constexpr double kAny = std::numeric_limits<double>::infinity();
    // Two conversations fill a 12-slab Host tier: 2 blocks and a 4-slab endpoint image each.
    const auto host_scenario = [&](RecordingBackend& backend, PrefixCacheIndex& index) {
        std::vector<SnapshotRef> out;
        // The blocks first: a block write leaves an image's room free, and the images then fill the tier.
        std::vector<std::vector<NodeRef>> paths;
        for (const std::uint32_t seed : {70U, 71U}) {
            paths.push_back(insert_sequence(index, backend, make_tokens(128, seed)));
            for (const NodeRef node : paths.back()) { backup_node(index, node); }
        }
        for (const auto& path : paths) {
            auto image = index.reserve_host_image(false, kAny);
            require(image.has_value(), "an endpoint image fits");
            out.push_back(index.publish_host_snapshot(path[1], 128, {}, std::nullopt, std::move(*image),
                                                      SnapshotKind::Endpoint)
                              .snapshot);
            index.release_path(path);
        }
        require(index.stats().host_free_slabs == 0, "the Host tier is full");
        return out;
    };
    {
        // Control: without holds the older of two equal GDSF values yields.
        RecordingBackend backend;
        PrefixCacheIndex index(small_config(12, 0), backend);
        const auto snaps = host_scenario(backend, index);
        auto image       = index.reserve_host_image(false, kAny);
        require(image && !index.valid(snaps[0]) && index.valid(snaps[1]), "the older endpoint yields");
        index.release_host_image(std::move(*image));
        index.check_invariants();
    }
    {
        RecordingBackend backend;
        PrefixCacheIndex index(small_config(12, 0), backend);
        const auto snaps = host_scenario(backend, index);
        index.set_queue_holds(std::vector<SnapshotRef>{snaps[0], snaps[0], SnapshotRef{}});
        index.check_invariants();
        require(index.stats().held_snapshots == 1, "a repeated or invalid hold takes no rank");
        auto first = index.reserve_host_image(false, kAny);
        require(first && index.valid(snaps[0]) && !index.valid(snaps[1]),
                "an unheld snapshot yields before a held one");
        index.check_invariants();
        // The 4 freed slabs went to `first`; b's 2 dead blocks remain, then only the held endpoint: two
        // slabs cannot hold a four-slab image, so nothing is evicted for it (host_room_possible).
        require(!index.reserve_host_image(false, kAny).has_value() && index.valid(snaps[0]) &&
                    index.stats().held_host_refusals == 1 && index.stats().host_dead_reclaims == 0,
                "a write is refused rather than evict a held snapshot");
        index.check_invariants();
        index.set_queue_holds({});
        require(index.stats().held_snapshots == 0, "an empty queue releases every hold");
        index.check_invariants();
        auto second = index.reserve_host_image(false, kAny);
        require(second && !index.valid(snaps[0]), "a released hold is an ordinary victim again");
        index.release_host_image(std::move(*first));
        index.release_host_image(std::move(*second));
        index.check_invariants();
    }
    // Device: b's blocks are older, so plain LRU would evict them first.
    const auto device_scenario = [&](RecordingBackend& backend, PrefixCacheIndex& index,
                                     std::vector<std::vector<NodeRef>>& paths) {
        std::vector<SnapshotRef> out;
        for (const std::uint32_t seed : {72U, 73U}) {
            paths.push_back(insert_sequence(index, backend, make_tokens(128, seed)));
            out.push_back(publish_tap(index, paths.back()[1]));
        }
        index.release_path(paths[1]); // b
        index.release_path(paths[0]); // a, most recently used
        index.check_invariants();
        return out; // a, b
    };
    {
        RecordingBackend backend;
        PrefixCacheIndex index(small_config(64, 4), backend);
        std::vector<std::vector<NodeRef>> paths;
        const auto snaps = device_scenario(backend, index, paths);
        index.set_queue_holds(std::vector<SnapshotRef>{snaps[1]});
        index.check_invariants();
        require(index.evict_device_blocks(1) == 1 && !index.valid(snaps[0]) && index.valid(snaps[1]),
                "an unheld unbacked block goes before a held one, whatever its recency");
        require(index.evict_device_blocks(1) == 1 && index.valid(snaps[1]) &&
                    index.stats().held_device_evictions == 0,
                "the unheld path goes entirely before any held block");
        require(index.evict_device_blocks(1) == 1 && !index.valid(snaps[1]) &&
                    index.stats().held_device_evictions == 1 && index.stats().held_snapshot_losses == 1 &&
                    index.stats().held_snapshots == 0,
                "a held block is evicted only when nothing else is left, and its loss is counted");
        index.check_invariants();
    }
    {
        // Ranks: the request furthest back gives way first.
        RecordingBackend backend;
        PrefixCacheIndex index(small_config(64, 4), backend);
        std::vector<std::vector<NodeRef>> paths;
        const auto snaps = device_scenario(backend, index, paths);
        index.set_queue_holds(std::vector<SnapshotRef>{snaps[0], snaps[1]});
        index.check_invariants();
        require(index.evict_device_blocks(1) == 1 && index.valid(snaps[0]) && !index.valid(snaps[1]),
                "the highest rank's block goes first");
        index.check_invariants();
    }
    {
        // A held host-backed copy goes before an unheld unbacked one: dropping it loses nothing.
        RecordingBackend backend;
        PrefixCacheIndex index(small_config(64, 4), backend);
        std::vector<std::vector<NodeRef>> paths;
        const auto snaps = device_scenario(backend, index, paths);
        for (const NodeRef node : paths[1]) { backup_node(index, node); }
        index.set_queue_holds(std::vector<SnapshotRef>{snaps[1]});
        index.check_invariants();
        require(index.evict_backed_device_blocks(8) == 2 && index.valid(snaps[0]) && index.valid(snaps[1]) &&
                    index.node(paths[1][0]).device == CopyState::Absent &&
                    index.node(paths[0][0]).device == CopyState::Resident &&
                    index.stats().held_device_evictions == 2,
                "backed-only eviction may take held copies but never an unbacked block");
        index.check_invariants();
    }
    {
        // Room for a request that is not the next to bind (a prefetch behind the queue head): only host-backed
        // copies no queue hold names. Both conversations are backed; the held one keeps every Device copy.
        RecordingBackend backend;
        PrefixCacheIndex index(small_config(64, 4), backend);
        std::vector<std::vector<NodeRef>> paths;
        const auto snaps = device_scenario(backend, index, paths);
        for (const auto& path : paths) {
            for (const NodeRef node : path) { backup_node(index, node); }
        }
        index.set_queue_holds(std::vector<SnapshotRef>{snaps[1]});
        index.check_invariants();
        const std::uint32_t unheld = index.device_unheld_backed_evictable_blocks();
        require(unheld != 0 && unheld < index.device_backed_evictable_blocks(),
                "the unheld count leaves out the held conversation's copies");
        require(index.evict_unheld_backed_device_blocks(8) == unheld &&
                    index.node(paths[0][0]).device == CopyState::Absent &&
                    index.node(paths[1][0]).device == CopyState::Resident &&
                    index.node(paths[1][1]).device == CopyState::Resident &&
                    index.stats().held_device_evictions == 0 && index.device_unheld_backed_evictable_blocks() == 0,
                "unheld-only eviction never takes a held copy");
        require(index.evict_unheld_backed_device_blocks(8) == 0, "and stops there");
        index.check_invariants();
    }
}

// insert_block without attach pins an identical Host-only child but leaves its Device copy absent:
// the inserting sequence keeps its page private.
void test_insert_without_attach() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64, 1), backend);
    const auto tokens = make_tokens(64 * 2, 61);
    const auto path   = insert_sequence(index, backend, tokens);
    for (const NodeRef node : path) { backup_node(index, node); }
    index.release_path(path);
    require(index.evict_device_blocks(2) == 2, "backed blocks are released");
    const auto hashes = block_lookup_hashes(tokens, {});
    NodeRef parent;
    std::vector<NodeRef> pinned;
    for (std::size_t b = 0; b < hashes.size(); ++b) {
        const std::span<const TokenId> block(tokens.data() + b * kBlockTokens, kBlockTokens);
        const std::uint32_t id    = backend.allocate();
        const InsertResult result = index.insert_block(parent, hashes[b], block, 0, id, false);
        require(!result.inserted && !result.device_attached && result.node == path[b],
                "an existing Host-only child is found without adopting the page");
        const NodeView view = index.node(result.node);
        require(view.pins == 1 && view.device == CopyState::Absent && view.device_id == kNoId,
                "the child is pinned and stays Host-only");
        backend.release_device_block(id); // the caller's private page
        pinned.push_back(result.node);
        parent = result.node;
    }
    index.check_invariants();
    index.release_path(pinned);
    index.check_invariants();
}

// The saturating call cost: rho = 0 is the per-chunk formula exactly; rho > 0 saturates towards
// chunk_seconds and one call is never dearer than two splitting it.
void test_cost_model() {
    CacheCostModel cost;
    cost.chunk_seconds          = 1.28;
    cost.chunk_tokens           = 512;
    cost.token_seconds          = 1.17e-3;
    cost.attention_pair_seconds = 3.0e-9;
    for (const std::uint32_t base : {0U, 100U, 4096U}) {
        for (const std::uint32_t tokens : {0U, 1U, 7U, 511U, 512U, 513U, 1024U, 5000U}) {
            const double s      = tokens;
            const double pairs  = base * s + s * (s + 1.0) / 2.0;
            const double chunks = static_cast<double>((tokens + 511U) / 512U);
            const double before =
                tokens == 0 ? 0.0 : chunks * cost.chunk_seconds + s * cost.token_seconds + pairs * cost.attention_pair_seconds;
            require(cost.prefill_seconds(base, tokens) == before, "rho = 0 must keep the per-chunk cost");
        }
    }
    require(cost.call_seconds(0) == 0.0 && cost.call_seconds(1) == cost.chunk_seconds,
            "rho = 0 charges every call chunk_seconds");

    cost.call_route_fraction = 10.0 / 512.0;
    double previous          = 0.0;
    for (std::uint32_t t = 1; t <= 8192; t = t < 16 ? t + 1 : t * 2) {
        const double got    = cost.call_seconds(t);
        const double oracle = cost.chunk_seconds * (1.0 - std::pow(1.0 - cost.call_route_fraction, t));
        require(std::abs(got - oracle) <= 1e-12 * cost.chunk_seconds, "call_seconds equals its closed form");
        require((got > previous || got == cost.chunk_seconds) && got <= cost.chunk_seconds,
                "call cost grows until it saturates at chunk_seconds");
        previous = got;
    }
    require(cost.chunk_seconds - cost.call_seconds(4096) <= 1e-12 * cost.chunk_seconds,
            "a call far wider than 1 / rho costs chunk_seconds");
    for (const std::uint32_t a : {1U, 8U, 100U}) {
        for (const std::uint32_t b : {1U, 64U, 400U}) {
            require(cost.call_seconds(a + b) <= cost.call_seconds(a) + cost.call_seconds(b),
                    "one call is never dearer than two splitting it");
        }
    }
    const double s    = 1300.0;
    const double want = 2.0 * cost.call_seconds(512) + cost.call_seconds(276) + s * cost.token_seconds +
                        (s * (s + 1.0) / 2.0) * cost.attention_pair_seconds;
    require(std::abs(cost.prefill_seconds(0, 1300) - want) <= 1e-12 * want,
            "prefill charges full calls plus the remainder call");
    require(cost.prefill_seconds(0, 1024) == 2.0 * cost.call_seconds(512) + 1024.0 * cost.token_seconds +
                                                 (1024.0 * 1025.0 / 2.0) * cost.attention_pair_seconds,
            "no remainder call when the tokens fill whole calls");
    cost.call_route_fraction = 1.5;
    require(cost.call_seconds(1) == cost.chunk_seconds, "rho >= 1 charges a full call for any width");
}

void test_random_stress() {
    std::mt19937 rng(1234);
    for (int round = 0; round < 20; ++round) {
        RecordingBackend backend;
        PrefixIndexConfig config = small_config(40, 3);
        config.max_nodes         = 128;
        config.max_snapshots     = 16;
        PrefixCacheIndex index(config, backend);
        // A small vocabulary of shared prefixes so paths overlap.
        std::vector<std::vector<TokenId>> prompts;
        for (int p = 0; p < 6; ++p) {
            auto tokens = make_tokens(64 * (2 + p % 4), 100 + round);
            auto suffix = make_tokens(64 * 3, 200 + p + round * 10);
            tokens.insert(tokens.end(), suffix.begin(), suffix.end());
            tokens.push_back(1);
            prompts.push_back(std::move(tokens));
        }
        std::vector<std::vector<NodeRef>> held;
        std::vector<SnapshotRef> published_snapshots;
        for (int step = 0; step < 300; ++step) {
            const int op = static_cast<int>(rng() % 6U);
            if (op <= 1 && held.size() < 3) {
                const auto& prompt           = prompts[rng() % prompts.size()];
                const auto hashes            = block_lookup_hashes(prompt, {});
                const auto n                 = static_cast<std::uint32_t>(prompt.size());
                MatchResult match            = index.match(prompt, hashes, {}, n);
                const AdmissionChoice choice = index.choose(match, n);
                std::uint32_t reuse_blocks   = 0;
                if (choice.candidate) {
                    const MatchCandidate& candidate = match.candidates[*choice.candidate];
                    reuse_blocks                    = candidate.path_blocks;
                    index.note_hit(candidate.snapshot);
                }
                std::vector<NodeRef> path(match.path.begin(), match.path.begin() + reuse_blocks);
                index.acquire_path(path);
                for (const NodeRef node : path) {
                    if (index.node(node).device == CopyState::Absent) {
                        index.begin_device_fill(node, backend.allocate());
                        index.complete_device_fill(node);
                    }
                }
                NodeRef parent = path.empty() ? NodeRef{} : path.back();
                for (std::uint32_t b = reuse_blocks; b < hashes.size(); ++b) {
                    if (index.stats().nodes + 2 >= config.max_nodes) {
                        (void)index.evict_device_blocks(4);
                    }
                    const std::span<const TokenId> block(prompt.data() + b * kBlockTokens,
                                                         kBlockTokens);
                    const std::uint32_t id    = backend.allocate();
                    const InsertResult result =
                        index.insert_block(parent, hashes[b], block, 0, id, true);
                    if (!result.device_attached) { backend.release_device_block(id); }
                    if (result.replaced_device_id != kNoId) {
                        backend.release_device_block(result.replaced_device_id);
                    }
                    path.push_back(result.node);
                    parent = result.node;
                    if (index.node(result.node).host == CopyState::Absent &&
                        index.node(result.node).device == CopyState::Resident && rng() % 2U) {
                        index.pin_node(result.node);
                        if (index.begin_host_fill(result.node)) {
                            index.complete_host_fill(result.node);
                        }
                        index.unpin_node(result.node);
                    }
                    if (rng() % 3U == 0) {
                        if (const auto slot = index.acquire_device_slot(
                                rng() % 2U ? std::numeric_limits<double>::infinity() : 0.0)) {
                            const PublishResult published = index.publish_snapshot(
                                result.node, (index.node(result.node).depth + 1U) * kBlockTokens,
                                {}, std::nullopt, *slot,
                                rng() % 4U == 0 ? SnapshotKind::Boundary : SnapshotKind::Tap);
                            if (published.created) {
                                published_snapshots.push_back(published.snapshot);
                            }
                            if (published.created && rng() % 2U) {
                                index.pin_snapshot(published.snapshot);
                                if (index.begin_snapshot_host_fill(published.snapshot)) {
                                    index.complete_snapshot_host_fill(published.snapshot);
                                }
                                index.unpin_snapshot(published.snapshot);
                            }
                        }
                    }
                    index.check_invariants();
                }
                held.push_back(std::move(path));
            } else if (op <= 3 && !held.empty()) {
                const std::size_t which = rng() % held.size();
                index.release_path(held[which]);
                held.erase(held.begin() + static_cast<std::ptrdiff_t>(which));
            } else if (op == 4 && !published_snapshots.empty()) {
                const SnapshotRef snapshot =
                    published_snapshots[rng() % published_snapshots.size()];
                if (index.valid(snapshot)) {
                    if (rng() % 2U) {
                        index.supersede(snapshot);
                    } else {
                        index.note_hit(snapshot);
                    }
                }
            } else if (rng() % 2U && !published_snapshots.empty()) {
                // A queue of up to four waiting requests; stale references are skipped.
                std::vector<SnapshotRef> queue;
                for (std::uint32_t i = rng() % 5U; i > 0; --i) {
                    queue.push_back(published_snapshots[rng() % published_snapshots.size()]);
                }
                index.set_queue_holds(queue);
            } else {
                (void)index.evict_device_blocks(1 + rng() % 8U);
            }
            index.check_invariants();
        }
        for (const auto& path : held) { index.release_path(path); }
        (void)index.evict_device_blocks(1000);
        index.check_invariants();
        // Every device page not held by an index node was released exactly once.
        std::uint32_t resident = 0;
        for (std::uint32_t id : backend.live) {
            (void)id;
            ++resident;
        }
        require(resident == index.stats().device_resident_blocks +
                                0U /* tails are never used in this test */,
                "device pages leaked or double-released");
    }
}

// ---- SSD tier (spec §5.7) ------------------------------------------------------------------------

PrefixIndexConfig ssd_config(std::uint32_t host_slabs, std::uint32_t ssd_slabs, std::uint32_t slots = 0) {
    PrefixIndexConfig config = small_config(host_slabs, slots);
    config.ssd_slabs         = ssd_slabs;
    config.max_nodes         = 256;
    config.max_snapshots     = 48;
    return config;
}

// A Host-born endpoint at the end of `tokens` (whole blocks), its blocks backed on the Host first.
SnapshotRef host_endpoint(PrefixCacheIndex& index, RecordingBackend& backend, const std::vector<TokenId>& tokens) {
    const auto path = insert_sequence(index, backend, tokens);
    for (const NodeRef node : path) { backup_node(index, node); }
    auto image = index.reserve_host_image(false, std::numeric_limits<double>::infinity());
    require(image.has_value(), "an endpoint image fits the Host tier");
    const PublishResult result = index.publish_host_snapshot(
        path.back(), static_cast<std::uint32_t>(path.size()) * kBlockTokens, {}, std::nullopt, std::move(*image),
        SnapshotKind::Endpoint);
    require(result.created, "endpoint published");
    index.release_path(path);
    index.check_invariants();
    return result.snapshot;
}

void write_back(PrefixCacheIndex& index) {
    std::optional<SsdJob> job = index.begin_ssd_write();
    require(job.has_value(), "a write-back starts");
    index.check_invariants();
    index.complete_ssd_write(*job);
    index.check_invariants();
}

MatchCandidate match_one(PrefixCacheIndex& index, std::vector<TokenId> prompt) {
    prompt.push_back(5);
    const auto hashes = block_lookup_hashes(prompt, {});
    const MatchResult match = index.match(prompt, hashes, {}, static_cast<std::uint32_t>(prompt.size()));
    require(!match.candidates.empty(), "the prompt matches a snapshot");
    return match.candidates.front();
}

// IC-D63: the snapshot a turn began from stays as good as any other until the next turn resumes at that turn's endpoint; then
// it is superseded, with an endpoint the lineage went past. A paused request's resume shows nothing.
void test_endpoint_keeps_its_source() {
    RecordingBackend backend;
    PrefixCacheIndex index(ssd_config(64, 0), backend);
    const auto longest = make_tokens(256, 310);
    const std::vector<TokenId> first(longest.begin(), longest.begin() + 64), second(longest.begin(), longest.begin() + 192);
    std::vector<TokenId> dropped = first; // the second turn's first form, whose reply the client did not keep
    const auto other = make_tokens(64, 311);
    dropped.insert(dropped.end(), other.begin(), other.end());
    const SnapshotRef source = host_endpoint(index, backend, first);
    const SnapshotRef gone   = host_endpoint(index, backend, dropped);
    const SnapshotRef end    = host_endpoint(index, backend, second);
    index.keep_behind(end, source);
    index.keep_behind(end, end); // itself: nothing
    require(!index.snapshot(source).superseded && !index.snapshot(gone).superseded, "a turn's source is kept beside its endpoint");
    index.note_hit(end, false);
    index.note_hit(end, true, false);
    require(!index.snapshot(source).superseded, "a paused request's resume, or a decision, does not move the conversation on");
    index.note_hit(end);
    index.check_invariants();
    require(index.snapshot(source).superseded && index.snapshot(gone).superseded && !index.snapshot(end).superseded,
            "the next turn supersedes the source and the endpoint the lineage went past");
    index.note_hit(source); // asked for again after all
    index.note_hit(end);
    require(!index.snapshot(source).superseded, "one hit supersedes the source once");
    // A turn paused while it writes: its start is kept behind the pause's snapshot, whose resume does not release it, and passes on
    // to the turn's endpoint.
    {
        const auto whole = make_tokens(256, 312);
        const SnapshotRef start = host_endpoint(index, backend, {whole.begin(), whole.begin() + 64});
        const SnapshotRef pause = host_endpoint(index, backend, {whole.begin(), whole.begin() + 128});
        index.keep_behind(pause, start);
        index.note_hit(pause, false);
        require(index.kept_source(pause) == start && !index.kept_source(start).valid(), "the pause's snapshot keeps the turn's start");
        const SnapshotRef done = host_endpoint(index, backend, {whole.begin(), whole.begin() + 192});
        (void)index.supersede(pause);
        index.keep_behind(done, index.kept_source(pause));
        require(!index.snapshot(start).superseded && index.kept_source(done) == start, "the endpoint takes the start over");
        index.note_hit(done);
        require(index.snapshot(start).superseded && !index.kept_source(done).valid(), "the next turn releases it");
        index.check_invariants();
    }
    // The idle pass resumes from a reply's endpoint and moves nothing on: the endpoint stays behind the pass's own snapshot, and the
    // turn's start behind the endpoint. The next turn, resumed from the pass's, releases both.
    {
        const auto whole = make_tokens(256, 313);
        const SnapshotRef start = host_endpoint(index, backend, {whole.begin(), whole.begin() + 64});
        const SnapshotRef reply = host_endpoint(index, backend, {whole.begin(), whole.begin() + 128});
        index.keep_behind(reply, start);
        index.note_hit(reply, true, false);
        const SnapshotRef pass = host_endpoint(index, backend, {whole.begin(), whole.begin() + 192});
        index.keep_behind(pass, reply, true);
        require(!index.snapshot(start).superseded && !index.snapshot(reply).superseded, "the idle pass supersedes nothing");
        index.note_hit(pass);
        require(index.snapshot(start).superseded && index.snapshot(reply).superseded && !index.snapshot(pass).superseded,
                "the next turn supersedes the reply's endpoint and the start of its turn");
        index.check_invariants();
    }
    // The lineage's next turn on: its source is the endpoint before.
    const SnapshotRef last = host_endpoint(index, backend, longest);
    index.keep_behind(last, end);
    index.note_hit(last);
    require(index.snapshot(end).superseded && !index.snapshot(last).superseded, "each turn on supersedes the one before");
    index.check_invariants();
}

// What a full Host tier gives up of such a pair: the endpoint is worth what it was with its source superseded, the kept source a
// quarter of what it saves, so it goes before the endpoint, but not before a snapshot worth less. Alone again, it is an ordinary one.
void test_kept_source_value() {
    const auto longest = make_tokens(1088, 320);
    const std::vector<TokenId> first(longest.begin(), longest.begin() + 1024);
    const auto small = make_tokens(128, 321);
    const auto publish = [&](PrefixCacheIndex& index, RecordingBackend& backend) {
        CacheCostModel cost;
        cost.token_seconds = 1.0e-3;
        index.set_cost(cost);
        const SnapshotRef source = host_endpoint(index, backend, first);
        index.note_hit(source);
        return std::array{source, host_endpoint(index, backend, longest), host_endpoint(index, backend, small)};
    };
    RecordingBackend before_backend, backend;
    PrefixCacheIndex before(ssd_config(64, 0), before_backend), index(ssd_config(64, 0), backend);
    const auto old = publish(before, before_backend);
    (void)before.supersede(old[0]);
    const auto [source, end, other] = publish(index, backend);
    const double alone = index.snapshot(source).priority;
    index.keep_behind(end, source);
    index.check_invariants();
    require(index.snapshot(end).priority == before.snapshot(old[1]).priority, "the endpoint's value does not see the kept source");
    require(index.snapshot(source).priority < 0.5 * alone && index.snapshot(source).priority < index.snapshot(end).priority,
            "the kept source is worth less than the endpoint");
    require(index.snapshot(source).priority > index.snapshot(other).priority, "a short prompt's snapshot is worth less still");
    // Images of any claim until one of the pair goes: the other prompt's first, then the source.
    std::vector<HostImageReservation> images;
    while (index.valid(source)) {
        auto image = index.reserve_host_image(false, std::numeric_limits<double>::infinity());
        require(image.has_value(), "an image of any claim finds room");
        images.push_back(std::move(*image));
    }
    require(!index.valid(other) && index.valid(end), "the short prompt's snapshot goes first, then the source, the endpoint stays");
    for (HostImageReservation& image : images) { index.release_host_image(std::move(image)); }
    index.check_invariants();
    // The endpoint gone, the source is an ordinary snapshot again.
    RecordingBackend last_backend;
    PrefixCacheIndex last(ssd_config(64, 0), last_backend);
    const auto pair = publish(last, last_backend);
    last.keep_behind(pair[1], pair[0]);
    Withdrawal owned{.nodes = {}, .snapshots = {pair[1]}};
    (void)last.withdraw(owned);
    RecordingBackend single_backend; // the same without the endpoint
    PrefixCacheIndex single(ssd_config(64, 0), single_backend);
    CacheCostModel cost;
    cost.token_seconds = 1.0e-3;
    single.set_cost(cost);
    const SnapshotRef ordinary = host_endpoint(single, single_backend, first);
    single.note_hit(ordinary);
    require(!last.valid(pair[1]) && last.snapshot(pair[0]).priority == single.snapshot(ordinary).priority,
            "a source left alone has its full value back");
    last.check_invariants();
    // Both follow the snapshot above them: once that has gone, the endpoint saves the whole prefix, and the source its quarter.
    const auto pair_below = [&](bool above_goes) {
        RecordingBackend above_backend;
        PrefixCacheIndex above(ssd_config(64, 0), above_backend);
        CacheCostModel dear;
        dear.token_seconds = 1.0e-3;
        above.set_cost(dear);
        const SnapshotRef top   = host_endpoint(above, above_backend, {longest.begin(), longest.begin() + 512});
        const SnapshotRef start = host_endpoint(above, above_backend, first);
        const SnapshotRef reply = host_endpoint(above, above_backend, longest);
        if (!above_goes) { (void)above.supersede(top); }
        above.keep_behind(reply, start);
        if (above_goes) { (void)above.supersede(top); }
        above.check_invariants();
        return std::array{above.snapshot(start).priority, above.snapshot(reply).priority};
    };
    require(pair_below(true) == pair_below(false), "the pair's values follow the snapshot above them");
    // The kept source passes from one snapshot of the idle pass to the next: the first is then valued with it above, as any other.
    const auto passed_on = [&](bool twice) {
        RecordingBackend pass_backend;
        PrefixCacheIndex pass(ssd_config(64, 0), pass_backend);
        CacheCostModel dear;
        dear.token_seconds = 1.0e-3;
        pass.set_cost(dear);
        const SnapshotRef start = host_endpoint(pass, pass_backend, {longest.begin(), longest.begin() + 512});
        const SnapshotRef one   = host_endpoint(pass, pass_backend, first);
        const SnapshotRef two   = host_endpoint(pass, pass_backend, longest);
        if (twice) { pass.keep_behind(one, start, true); }
        pass.keep_behind(two, start, true);
        pass.check_invariants();
        return pass.snapshot(one).priority;
    };
    require(passed_on(true) == passed_on(false), "a snapshot that no longer keeps the source is valued as any other");
}

void test_ssd_write_back_and_demotion() {
    RecordingBackend backend;
    PrefixCacheIndex index(ssd_config(16, 64), backend);
    require_throws([&] { PrefixCacheIndex bad(ssd_config(0, 64), backend); }, "an SSD tier needs a Host tier");
    require_throws([&] { PrefixCacheIndex bad(ssd_config(16, 5), backend); }, "an SSD tier holds a snapshot");
    const auto a          = make_tokens(128, 300);
    const SnapshotRef end = host_endpoint(index, backend, a); // 2 blocks + 4 image slabs
    require(index.stats().host_free_slabs == 10 && index.host_lossless_slabs() == 10,
            "nothing is clean before a write-back");

    // The write-back takes the image and both path blocks, pinned while it runs.
    std::optional<SsdJob> job = index.begin_ssd_write();
    require(job.has_value() && job->snapshot == end && job->image && job->nodes.size() == 2 &&
                job->transfers.size() == 6,
            "the write-back covers the image and the path");
    require(index.snapshot(end).ssd == CopyState::Filling && index.node(job->nodes[0]).ssd == CopyState::Filling,
            "the write-back's copies are Filling");
    // It holds its Host source, not the Device: the path's Device copies stay evictable (a pinned path
    // once kept an idle Engine from admitting a prompt that needed those pages).
    require(index.device_backed_evictable_blocks() == 2, "the written path's Device copies stay evictable");
    require(job->transfers[0].host_slab == index.node(job->nodes[0]).host_slab &&
                job->transfers[0].ssd_slab == 0 && job->transfers[5].ssd_slab == 5,
            "transfers name the Host slabs and the lowest SSD slabs, path first");
    require(!index.begin_ssd_write().has_value(), "nothing else to write");
    index.check_invariants();
    require(index.evict_backed_device_blocks(2) == 2 && index.valid(end), "Device copies go during the write");
    index.check_invariants();
    index.complete_ssd_write(*job);
    index.check_invariants();
    require(index.snapshot(end).ssd == CopyState::Resident && index.snapshot(end).pins == 0 &&
                index.stats().ssd_free_slabs == 58,
            "the write-back landed");
    require(index.host_lossless_slabs() == 16, "every used Host slab is now clean");

    // Host pressure: the clean endpoint gives up its Host image first (no loss), then its blocks.
    (void)host_endpoint(index, backend, make_tokens(192, 301)); // 3 blocks + 4 image slabs
    require(index.stats().host_free_slabs == 3, "a second conversation");
    auto image = index.reserve_host_image(false, std::numeric_limits<double>::infinity());
    auto more  = index.reserve_host_image(false, std::numeric_limits<double>::infinity());
    require(image && more, "two images fit after demotions");
    index.check_invariants();
    // Only the SSD and Host copies remain (the Device copies are backed and go).
    (void)index.evict_backed_device_blocks(1000);
    index.check_invariants();
    const SnapshotView demoted = index.snapshot(end);
    require(index.valid(end) && demoted.host == CopyState::Absent && demoted.ssd == CopyState::Resident,
            "the endpoint lives on in the SSD tier");
    const PrefixIndexStats stats = index.stats();
    require(stats.host_image_demotions == 1 && stats.host_block_demotions == 1 && stats.host_snapshot_evictions == 0,
            "an image and a cold block were demoted, nothing was lost");
    require(stats.ssd_only_snapshots == 1, "one snapshot is SSD-only");

    // Its match names the SSD read, and the cost model adds it.
    const MatchCandidate candidate = match_one(index, a);
    require(candidate.snapshot == end && candidate.image_on_ssd_only && candidate.ssd_only_blocks == 1 &&
                candidate.ssd_bytes == (1U << 20U) + (4U << 20U),
            "the candidate reads one block and the image from the SSD");
    require(candidate.ssd_unread_bytes == candidate.ssd_bytes, "nothing of it is being read yet");
    // The rate a read has measured outlives a new cost model (a restore that times the link brings one), IC-D64.
    {
        const CacheCostModel before = index.config().cost;
        index.set_ssd_rate(7.0e9);
        index.set_cost(before);
        require(index.config().cost.ssd_bytes_per_second == 7.0e9, "a new cost model keeps the measured SSD rate");
        index.set_ssd_rate(before.ssd_bytes_per_second);
    }
    index.release_host_image(std::move(*image));
    index.release_host_image(std::move(*more));
    index.check_invariants();

    // Promotion reads them back into Host slabs; the SSD keeps its copies.
    SsdPromotionStart start = index.begin_ssd_promotion(end);
    require(start.status == SsdPromotionStatus::Started && start.job && start.job->image &&
                start.job->nodes.size() == 1 && start.job->transfers.size() == 5,
            "the promotion reads the block and the image");
    require(index.begin_ssd_promotion(end).status == SsdPromotionStatus::Waiting,
            "a second request waits for the promotion in flight");
    index.check_invariants();
    // While the read is in flight the source still needs it (ssd_bytes: the request waits for the
    // promotion), but the cost model charges no second read: a source whose read is under way must not
    // look as far away as an unread one.
    const MatchCandidate reading = match_one(index, a);
    require(reading.ssd_bytes == (1U << 20U) + (4U << 20U) && reading.ssd_unread_bytes == 0,
            "a promotion in flight is not charged as an SSD read again");
    index.complete_ssd_promotion(*start.job);
    index.check_invariants();
    const MatchCandidate back = match_one(index, a);
    require(back.ssd_bytes == 0 && !back.image_on_ssd_only && index.snapshot(end).ssd == CopyState::Resident,
            "the source is Host-resident again and still SSD-backed");
    require(index.begin_ssd_promotion(end).status == SsdPromotionStatus::Resident, "nothing left to promote");

    // Per-kind fates: the endpoint was written once (image and path) and read once; a second read
    // of the same copy is not a first read.
    const SsdKindStats endpoint = index.stats().ssd_by_kind[static_cast<std::size_t>(SnapshotKind::Endpoint)];
    require(endpoint.writes == 1 && endpoint.written_slabs == 6 && endpoint.reads == 1 && endpoint.first_reads == 1 &&
                endpoint.superseded_unread == 0 && endpoint.dropped_unread == 0,
            "the endpoint's write and read are counted by kind");
    require(index.stats().ssd_by_kind[static_cast<std::size_t>(SnapshotKind::Tap)].writes == 0, "no tap was written");
}

// SSD copies may keep only the first image slabs (Qwen4 leaves out its DFlash2 ring): the write-back
// and the SSD room cover those, and a promotion fills every Host image slab, zeroing the left-out ones.
void test_ssd_partial_image() {
    RecordingBackend backend;
    PrefixIndexConfig config = ssd_config(16, 64);
    config.ssd_image_slabs   = 3; // of 4
    PrefixCacheIndex index(config, backend);
    PrefixIndexConfig bad = config;
    bad.ssd_image_slabs   = 5;
    require_throws([&] { PrefixCacheIndex wrong(bad, backend); }, "an SSD copy keeps at most an image");
    const auto a          = make_tokens(128, 310);
    const SnapshotRef end = host_endpoint(index, backend, a); // 2 blocks + 4 image slabs
    std::optional<SsdJob> job = index.begin_ssd_write();
    require(job.has_value() && job->transfers.size() == 5 && index.stats().ssd_free_slabs == 59,
            "the write-back takes both blocks and three image slabs");
    const SnapshotView writing = index.snapshot(end);
    require(job->transfers[4].host_slab == writing.host_slabs[2], "the image's first three slabs are written");
    index.complete_ssd_write(*job);
    index.check_invariants();
    require(index.host_lossless_slabs() == 16, "the partial copy makes the whole image clean");

    // Pushed off the Host, then read back: four Host image slabs, three read, one zero-filled.
    (void)host_endpoint(index, backend, make_tokens(192, 311));
    auto image = index.reserve_host_image(false, std::numeric_limits<double>::infinity());
    auto more  = index.reserve_host_image(false, std::numeric_limits<double>::infinity());
    require(image && more, "two images fit after demotions");
    (void)index.evict_backed_device_blocks(1000);
    require(index.snapshot(end).host == CopyState::Absent, "the endpoint is SSD-only");
    const MatchCandidate candidate = match_one(index, a);
    require(candidate.image_on_ssd_only && candidate.ssd_bytes == (1U << 20U) + (3U << 20U),
            "the candidate reads three quarters of the image");
    index.release_host_image(std::move(*image));
    index.release_host_image(std::move(*more));
    SsdPromotionStart start = index.begin_ssd_promotion(end);
    require(start.job && start.job->image && start.job->transfers.size() == 4 && start.job->zero_host_slabs.size() == 1,
            "the promotion reads the block and three image slabs and zero-fills the fourth");
    const SnapshotView promoting = index.snapshot(end);
    require(promoting.host_slabs.size() == 4 && start.job->zero_host_slabs[0] == promoting.host_slabs[3],
            "the left-out slab is the image's last");
    index.complete_ssd_promotion(*start.job);
    index.check_invariants();
    require(match_one(index, a).ssd_bytes == 0, "the source is Host-resident again");
}

void test_ssd_eviction_order() {
    constexpr double kAny = std::numeric_limits<double>::infinity();
    RecordingBackend backend;
    // Host: 12 slabs; SSD: 15 (two conversations of 2 blocks + 4 image slabs, and three spare).
    PrefixCacheIndex index(ssd_config(12, 15), backend);
    const SnapshotRef end_a = host_endpoint(index, backend, make_tokens(128, 310));
    write_back(index);
    const SnapshotRef end_b = host_endpoint(index, backend, make_tokens(128, 311));
    write_back(index);
    require(index.stats().ssd_free_slabs == 3, "two conversations on the SSD tier");
    // A third conversation moves a (the older of two equal values) out of the Host tier, then a
    // capture's demand moves b: both stay restorable, nothing is lost.
    const SnapshotRef end_c = host_endpoint(index, backend, make_tokens(128, 312));
    require(index.snapshot(end_a).host == CopyState::Absent && index.snapshot(end_b).host == CopyState::Resident,
            "the older clean endpoint moved to the SSD first");
    {
        auto pressure = index.reserve_host_image(false, kAny);
        require(pressure.has_value(), "room by demotion");
        index.release_host_image(std::move(*pressure));
    }
    index.check_invariants();
    require(index.snapshot(end_b).host == CopyState::Absent && index.stats().host_snapshot_evictions == 0,
            "b moved too, and nothing was lost");
    for (int hit = 0; hit < 3; ++hit) { index.note_hit(end_b); } // b is now worth more than a or c
    // Writing c needs 6 SSD slabs: the SSD-only snapshot worth no more than c goes, b stays.
    write_back(index);
    require(!index.valid(end_a) && index.valid(end_b) && index.snapshot(end_c).ssd == CopyState::Resident,
            "the lowest-priority SSD-only snapshot made room");
    require(index.stats().ssd_snapshot_evictions == 1, "one SSD-only snapshot lost");
    // d would have to displace b (worth more) or c's backup (worth less): it is not written, and the
    // refused write evicts nothing.
    const SnapshotRef end_d = host_endpoint(index, backend, make_tokens(128, 313));
    const PrefixIndexStats before = index.stats();
    require(!index.begin_ssd_write().has_value(), "a write worth less than what it displaces is refused");
    index.check_invariants();
    require(index.stats().ssd_dead_reclaims == before.ssd_dead_reclaims &&
                index.stats().ssd_free_slabs == before.ssd_free_slabs,
            "a refused write-back evicts nothing");
    // Once c is worth more than d, c's backup yields (after the dead blocks a left): the Host keeps c
    // longer than d.
    for (int hit = 0; hit < 6; ++hit) { index.note_hit(end_c); }
    write_back(index);
    const PrefixIndexStats stats = index.stats();
    require(stats.ssd_dead_reclaims == 2 && stats.ssd_backup_drops == 1, "dead copies, then a backup");
    require(index.valid(end_b) && index.snapshot(end_b).ssd == CopyState::Resident, "b survives on the SSD");
    require(index.valid(end_c) && index.snapshot(end_c).ssd == CopyState::Absent &&
                index.snapshot(end_c).host == CopyState::Resident,
            "c lost only its backup");
    require(index.snapshot(end_d).ssd == CopyState::Resident, "d was written");
    // A held snapshot is never an SSD victim, even superseded (otherwise the first to go). Write-backs
    // never displace one another's backups in turn: the loop ends.
    (void)index.supersede(end_b);
    const std::array<SnapshotRef, 1> holds{end_b};
    index.set_queue_holds(holds);
    index.check_invariants();
    (void)host_endpoint(index, backend, make_tokens(128, 314));
    int writes = 0;
    while (std::optional<SsdJob> job = index.begin_ssd_write()) {
        index.complete_ssd_write(*job);
        index.check_invariants();
        require(++writes < 8, "write-backs settle");
    }
    require(index.valid(end_b) && index.snapshot(end_b).ssd == CopyState::Resident, "the held snapshot stays");
}

// The feasibility check counts a clean block (on the Host and the SSD) as room only where evict_for_slabs may drop it:
// a queue-held lineage's clean blocks stay, so they must not make an allocation that cannot complete look possible
// (counted, a resume point's tailed image evicted the one unheld snapshot for nothing).
void test_ssd_held_clean_blocks_are_no_room() {
    RecordingBackend backend;
    PrefixCacheIndex index(ssd_config(16, 64), backend);
    constexpr double kAny = std::numeric_limits<double>::infinity();
    const SnapshotRef held = host_endpoint(index, backend, make_tokens(128, 320)); // 2 blocks + 4 image slabs
    write_back(index);
    require(index.snapshot(held).ssd == CopyState::Resident && index.host_lossless_slabs() == 16,
            "the held lineage is clean");
    index.set_queue_holds(std::span<const SnapshotRef>(&held, 1));
    // A running sequence (pinned, 3 blocks) with an unclean snapshot (4 slabs), and another running one (3 blocks).
    const auto running = insert_sequence(index, backend, make_tokens(192, 321));
    for (const NodeRef node : running) { backup_node(index, node); }
    auto image = index.reserve_host_image(false, kAny);
    require(image.has_value(), "the unclean snapshot's image fits");
    const SnapshotRef unclean =
        index.publish_host_snapshot(running.back(), 192, {}, std::nullopt, std::move(*image), SnapshotKind::Tap).snapshot;
    const auto other = insert_sequence(index, backend, make_tokens(192, 322));
    for (const NodeRef node : other) { backup_node(index, node); }
    index.check_invariants();
    require(index.stats().host_free_slabs == 0, "the Host tier is full");
    const std::uint64_t evictions = index.stats().host_snapshot_evictions;
    // Five slabs (an image and its tail) against one unheld four-slab image: impossible, whatever the claim.
    require(!index.reserve_host_image(true, kAny).has_value(), "five slabs cannot come from one unheld four-slab image");
    require(index.valid(unclean) && index.snapshot(unclean).host == CopyState::Resident &&
                index.stats().host_snapshot_evictions == evictions,
            "an allocation that cannot complete evicts nothing, the held lineage's clean blocks not counted as room");
    index.check_invariants();
    index.set_queue_holds({});
    index.release_path(running);
    index.release_path(other);
    index.check_invariants();
}

// A written block whose last snapshot goes is dead and still clean (its Host and SSD copies stay): it is one slab
// of lossless room, not two (SsdTier paces write-back on this count).
void test_ssd_dead_clean_block_counted_once() {
    RecordingBackend backend;
    PrefixCacheIndex index(ssd_config(16, 64), backend);
    const SnapshotRef end = host_endpoint(index, backend, make_tokens(128, 330)); // 2 blocks + 4 image slabs
    write_back(index);
    require(index.host_lossless_slabs() == 16, "every used Host slab is clean after the write-back");
    Withdrawal withdrawal{{}, {end}};
    require(index.withdraw(withdrawal) == 1 && !index.valid(end), "the snapshot goes");
    index.check_invariants();
    require(index.stats().host_free_slabs == 14, "its image slabs are free; its two blocks keep their Host copies");
    require(index.host_lossless_slabs() == 16,
            "the two dead clean blocks count once: 14 free + 2, not 18");
}

void test_ssd_promotion_abort() {
    RecordingBackend backend;
    PrefixCacheIndex index(ssd_config(12, 32), backend);
    const auto a          = make_tokens(128, 320);
    const SnapshotRef end = host_endpoint(index, backend, a);
    write_back(index);
    // Push it and its blocks out of the Host tier.
    std::vector<HostImageReservation> reservations;
    while (auto image = index.reserve_host_image(false, std::numeric_limits<double>::infinity())) {
        reservations.push_back(std::move(*image));
    }
    require(index.snapshot(end).host == CopyState::Absent, "the endpoint is SSD-only");
    for (HostImageReservation& reservation : reservations) { index.release_host_image(std::move(reservation)); }
    (void)index.evict_backed_device_blocks(1000); // its blocks are only on the SSD now
    index.check_invariants();
    SsdPromotionStart start = index.begin_ssd_promotion(end);
    require(start.status == SsdPromotionStatus::Started && start.job->nodes.size() == 2 && start.job->image,
            "promotion started");
    index.abort_ssd_promotion(*start.job);
    index.check_invariants();
    // The SSD copies were the only ones: the snapshot is gone, and its blocks with it.
    const PrefixIndexStats stats = index.stats();
    require(!index.valid(end) && stats.snapshots == 0 && stats.nodes == 0, "a failed read loses what it read");
    require(stats.ssd_free_slabs == 32 && stats.host_free_slabs == 12, "every slab is free again");
}

void test_ssd_device_slots() {
    // Qwen3.5's layout: Device snapshot slots above the Host and SSD tiers. A slot owner whose image
    // only the SSD backs is not Device-only (§9.2): taking its slot keeps the snapshot on the SSD.
    RecordingBackend backend;
    PrefixCacheIndex index(ssd_config(12, 32, 1), backend);
    const auto a       = make_tokens(128, 330);
    const auto path    = insert_sequence(index, backend, a);
    for (const NodeRef node : path) { backup_node(index, node); }
    const SnapshotRef tap = publish_tap(index, path[1]);
    backup_snapshot(index, tap);
    index.release_path(path);
    write_back(index);
    // Demote the Host image under pressure: the snapshot stays warm on the Device.
    std::vector<HostImageReservation> reservations;
    while (auto image = index.reserve_host_image(false, std::numeric_limits<double>::infinity())) {
        reservations.push_back(std::move(*image));
    }
    index.check_invariants();
    require(index.valid(tap) && index.snapshot(tap).device_slot != kNoId, "the Device copy stays");
    // A new tap takes the slot: the old owner keeps its SSD copy.
    const auto slot = index.acquire_device_slot(0.0);
    require(slot.has_value(), "an SSD-backed owner yields its slot");
    index.check_invariants();
    require(index.valid(tap) && index.snapshot(tap).device_slot == kNoId &&
                index.snapshot(tap).ssd == CopyState::Resident,
            "the former owner is SSD-only");
    index.release_device_slot(*slot);
    for (HostImageReservation& reservation : reservations) { index.release_host_image(std::move(reservation)); }
    index.check_invariants();
}

// IC-D31: a snapshot in a Device slot whose KV tail only the SSD still holds is no backup there. Taken for one (the most
// valuable goes first), its SSD copy went and the snapshot stayed in its slot, with an image and no tail anywhere: nothing
// matched it again, and it kept the slot from new snapshots.
void test_ssd_keeps_a_slots_last_tail() {
    RecordingBackend backend;
    PrefixCacheIndex index(ssd_config(14, 8, 1), backend);
    auto tokens = make_tokens(158, 340); // two blocks and a tail of 30
    const auto path = insert_sequence(index, backend, tokens);
    for (const NodeRef node : path) { backup_node(index, node); }
    const SnapshotRef tap = publish_at(index, backend, path, tokens, 158, SnapshotKind::Tap);
    backup_snapshot(index, tap);
    index.release_path(path);
    write_back(index); // 2 blocks, the image's 4 slabs and the tail's
    for (int hit = 0; hit < 4; ++hit) { index.note_hit(tap); } // worth more than what follows
    {
        std::vector<HostImageReservation> reservations;
        while (auto image = index.reserve_host_image(false, std::numeric_limits<double>::infinity())) {
            reservations.push_back(std::move(*image));
        }
        for (HostImageReservation& reservation : reservations) { index.release_host_image(std::move(reservation)); }
    }
    (void)index.evict_backed_device_blocks(1000);
    index.check_invariants();
    const SnapshotView before = index.snapshot(tap);
    require(index.valid(tap) && before.device_slot != kNoId && before.host == CopyState::Absent &&
                before.tail_device_copy == CopyState::Absent && before.ssd == CopyState::Resident,
            "the fixture's snapshot keeps its slot, and its tail is on the SSD only");
    (void)host_endpoint(index, backend, make_tokens(128, 341)); // 6 slabs, one is free
    std::optional<SsdJob> job = index.begin_ssd_write();
    index.check_invariants();
    require(!job.has_value(), "a cheaper snapshot's write-back displaced a more valuable one's last tail");
    require(index.valid(tap) && index.snapshot(tap).ssd == CopyState::Resident, "the snapshot lost its last tail");
    require(match_one(index, tokens).snapshot == tap, "the snapshot no longer matches its prompt");
}

void test_ssd_random_stress() {
    std::mt19937 rng(4321);
    std::uint64_t completed_writes = 0, completed_promotions = 0, demotions = 0, ssd_evictions = 0;
    for (int round = 0; round < 24; ++round) {
        RecordingBackend backend;
        const std::uint32_t slots = round % 2 == 0 ? 0U : 2U;
        // Mostly an SSD tier smaller than the Host's, so SSD eviction runs often.
        PrefixIndexConfig config  = ssd_config(28, round % 3 == 0 ? 40U : 14U, slots);
        config.max_nodes          = 160;
        config.max_snapshots      = 24;
        PrefixCacheIndex index(config, backend);
        std::vector<std::vector<TokenId>> prompts;
        for (int p = 0; p < 6; ++p) {
            auto tokens = make_tokens(64 * (1 + p % 3), 400 + round);
            auto suffix = make_tokens(64 * 3, 500 + p + round * 10);
            tokens.insert(tokens.end(), suffix.begin(), suffix.end());
            tokens.push_back(1);
            prompts.push_back(std::move(tokens));
        }
        std::vector<std::vector<NodeRef>> held;
        std::vector<SnapshotRef> published;
        std::vector<SsdJob> writes, promotions;
        const auto check = [&] { index.check_invariants(); };
        for (int step = 0; step < 400; ++step) {
            const int op = static_cast<int>(rng() % 11U);
            if (op <= 1 && held.size() < 3) {
                const auto& prompt = prompts[rng() % prompts.size()];
                const auto hashes  = block_lookup_hashes(prompt, {});
                const auto n       = static_cast<std::uint32_t>(prompt.size());
                MatchResult match  = index.match(prompt, hashes, {}, n);
                const AdmissionChoice choice = index.choose(match, n);
                if (choice.candidate && match.candidates[*choice.candidate].ssd_bytes != 0) {
                    // A source on the SSD is promoted first; the request binds later.
                    SsdPromotionStart start = index.begin_ssd_promotion(match.candidates[*choice.candidate].snapshot);
                    if (start.job) { promotions.push_back(std::move(*start.job)); }
                    check();
                    continue;
                }
                std::uint32_t reuse = 0;
                if (choice.candidate) {
                    reuse = match.candidates[*choice.candidate].path_blocks;
                    index.note_hit(match.candidates[*choice.candidate].snapshot);
                }
                std::vector<NodeRef> path(match.path.begin(), match.path.begin() + reuse);
                index.acquire_path(path);
                for (const NodeRef node : path) {
                    const NodeView view = index.node(node);
                    if (view.device == CopyState::Absent) {
                        require(view.host == CopyState::Resident, "a chosen source's blocks are above the SSD");
                        index.begin_device_fill(node, backend.allocate());
                        index.complete_device_fill(node);
                    }
                }
                NodeRef parent = path.empty() ? NodeRef{} : path.back();
                for (std::uint32_t b = reuse; b < hashes.size(); ++b) {
                    if (index.stats().nodes + 2 >= config.max_nodes) { (void)index.evict_device_blocks(4); }
                    if (index.stats().nodes + 2 >= config.max_nodes) { break; }
                    const std::span<const TokenId> block(prompt.data() + b * kBlockTokens, kBlockTokens);
                    const std::uint32_t id    = backend.allocate();
                    const InsertResult result = index.insert_block(parent, hashes[b], block, 0, id, true);
                    if (!result.device_attached) { backend.release_device_block(id); }
                    if (result.replaced_device_id != kNoId) { backend.release_device_block(result.replaced_device_id); }
                    path.push_back(result.node);
                    parent = result.node;
                    const NodeView view = index.node(result.node);
                    if (view.host == CopyState::Absent && view.device == CopyState::Resident && rng() % 3U != 0) {
                        index.pin_node(result.node);
                        if (index.begin_host_fill(result.node)) { index.complete_host_fill(result.node); }
                        index.unpin_node(result.node);
                    }
                    if (rng() % 3U == 0) {
                        const std::uint32_t frontier = (index.node(result.node).depth + 1U) * kBlockTokens;
                        if (slots != 0 && rng() % 2U) {
                            if (const auto slot = index.acquire_device_slot(
                                    rng() % 2U ? std::numeric_limits<double>::infinity() : 0.0)) {
                                const PublishResult created = index.publish_snapshot(
                                    result.node, frontier, {}, std::nullopt, *slot, SnapshotKind::Tap);
                                if (created.created) {
                                    published.push_back(created.snapshot);
                                    if (rng() % 2U) {
                                        index.pin_snapshot(created.snapshot);
                                        if (index.begin_snapshot_host_fill(created.snapshot)) {
                                            index.complete_snapshot_host_fill(created.snapshot);
                                        }
                                        index.unpin_snapshot(created.snapshot);
                                    }
                                }
                            }
                        } else if (rng() % 3U == 0 && b + 1U < hashes.size()) {
                            // An endpoint inside the next block: its tail goes with the image on the Host
                            // and the SSD, and sometimes also has a Device copy.
                            const std::uint32_t tail = 1U + rng() % 63U;
                            if (auto image = index.reserve_host_image(true, 1.0e9)) {
                                std::optional<std::uint32_t> tail_id;
                                if (rng() % 2U) { tail_id = backend.allocate(); }
                                const PublishResult created = index.publish_host_snapshot(
                                    result.node, frontier + tail,
                                    std::span<const TokenId>(prompt.data() + frontier, tail), tail_id,
                                    std::move(*image), SnapshotKind::Endpoint);
                                if (created.created) { published.push_back(created.snapshot); }
                            }
                        } else if (auto image = index.reserve_host_image(false, rng() % 2U ? 0.0 : 1.0e9)) {
                            const PublishResult created = index.publish_host_snapshot(
                                result.node, frontier, {}, std::nullopt, std::move(*image),
                                rng() % 4U == 0 ? SnapshotKind::Boundary : SnapshotKind::Endpoint);
                            if (created.created) { published.push_back(created.snapshot); }
                        }
                    }
                    check();
                }
                held.push_back(std::move(path));
            } else if (op == 2 && !held.empty()) {
                const std::size_t which = rng() % held.size();
                index.release_path(held[which]);
                held.erase(held.begin() + static_cast<std::ptrdiff_t>(which));
            } else if (op == 3 && writes.size() < 3) {
                if (auto job = index.begin_ssd_write()) { writes.push_back(std::move(*job)); }
            } else if (op == 4 && !writes.empty()) {
                const std::size_t which = rng() % writes.size();
                if (rng() % 8U == 0) {
                    index.abort_ssd_write(writes[which]);
                } else {
                    index.complete_ssd_write(writes[which]);
                    ++completed_writes;
                }
                writes.erase(writes.begin() + static_cast<std::ptrdiff_t>(which));
            } else if (op == 5 && !promotions.empty()) {
                const std::size_t which = rng() % promotions.size();
                if (rng() % 8U == 0) {
                    index.abort_ssd_promotion(promotions[which]);
                } else {
                    index.complete_ssd_promotion(promotions[which]);
                    ++completed_promotions;
                }
                promotions.erase(promotions.begin() + static_cast<std::ptrdiff_t>(which));
            } else if (op == 6 && !published.empty()) {
                const SnapshotRef snapshot = published[rng() % published.size()];
                if (index.valid(snapshot)) {
                    if (rng() % 2U) {
                        (void)index.supersede(snapshot);
                    } else {
                        index.note_hit(snapshot);
                    }
                }
            } else if (op == 7 && !published.empty()) {
                std::vector<SnapshotRef> queue;
                for (std::uint32_t i = rng() % 4U; i > 0; --i) { queue.push_back(published[rng() % published.size()]); }
                index.set_queue_holds(queue);
            } else if (op == 8) {
                (void)index.evict_device_blocks(1 + rng() % 8U);
            } else if (op == 9) {
                // Host pressure from a capture that is then dropped.
                if (auto image = index.reserve_host_image(false, std::numeric_limits<double>::infinity())) {
                    check();
                    index.release_host_image(std::move(*image));
                }
            } else if (op == 10) {
                // A Host tier shrink (RAM pressure) under way among the other operations, as while requests run:
                // it begins, plans and commits its moves (pinned paths move, I/O-pinned and filling entries wait)
                // and ends between them; then the tier grows back.
                if (!index.host_shrinking()) {
                    if (index.host_slab_limit() < 28) {
                        index.grow_host(28);
                    } else {
                        (void)index.begin_host_shrink(12, 4);
                        (void)index.plan_host_moves();
                    }
                } else {
                    (void)index.commit_host_moves();
                    if (!index.finish_host_shrink()) { (void)index.plan_host_moves(); }
                }
            }
            check();
        }
        for (SsdJob& job : writes) { index.complete_ssd_write(job); }
        for (SsdJob& job : promotions) { index.complete_ssd_promotion(job); }
        for (const auto& path : held) { index.release_path(path); }
        check();
        // A shrink still under way ends once nothing is in flight.
        for (int round = 0; index.host_shrinking(); ++round) {
            require(round < 8, "a shrink with nothing in flight ends");
            (void)index.commit_host_moves();
            if (!index.finish_host_shrink()) { (void)index.plan_host_moves(); }
            check();
        }
        (void)index.evict_device_blocks(1000);
        check();
        // Every surviving snapshot is restorable: its image and blocks have a copy somewhere.
        for (const SnapshotRef snapshot : published) {
            if (!index.valid(snapshot)) { continue; }
            const SnapshotView view = index.snapshot(snapshot);
            require(view.device_slot != kNoId || view.host == CopyState::Resident || view.ssd == CopyState::Resident,
                    "a surviving snapshot has an image copy");
        }
        const PrefixIndexStats stats = index.stats();
        demotions += stats.host_image_demotions + stats.host_block_demotions;
        ssd_evictions += stats.ssd_snapshot_evictions + stats.ssd_backup_drops + stats.ssd_dead_reclaims;
    }
    std::cout << "ssd stress: " << completed_writes << " write-backs, " << completed_promotions << " promotions, "
              << demotions << " demotions, " << ssd_evictions << " SSD evictions\n";
    require(completed_writes > 50 && completed_promotions > 10 && demotions > 50 && ssd_evictions > 10,
            "the stress exercises every SSD path");
}

// A Host tier smaller than a conversation's blocks and image (issue #77): write-through of a block the Device holds
// never takes the conversation's retained snapshot, and leaves room for its next capture at any claim. Once that
// snapshot is superseded, it is what a block write takes first.
void test_block_writes_keep_resume_state() {
    RecordingBackend backend;
    const PrefixIndexConfig config = small_config(16, 0);
    PrefixCacheIndex index(config, backend);
    const auto tokens = make_tokens(14U * kBlockTokens, 770);
    const auto path   = insert_sequence(index, backend, tokens);
    auto image        = index.reserve_host_image(false, std::numeric_limits<double>::infinity());
    require(image.has_value(), "the first image fits");
    const PublishResult resume = index.publish_host_snapshot(path[5], 6U * kBlockTokens, {}, std::nullopt,
                                                             std::move(*image), SnapshotKind::Endpoint);
    require(resume.created, "the resume point is published");
    std::uint32_t written = 0;
    for (const NodeRef node : path) {
        index.pin_node(node);
        const auto slab = index.begin_host_fill(node);
        if (!slab) {
            index.unpin_node(node);
            break;
        }
        index.complete_host_fill(node);
        index.unpin_node(node);
        ++written;
    }
    index.check_invariants();
    require(written == 16U - config.image_slabs - (config.image_slabs + 1U), "block writes stop at the image reserve");
    require(index.valid(resume.snapshot), "a block write must not evict the retained resume point");
    require(index.stats().host_snapshot_evictions == 0, "no snapshot was evicted for a block copy");
    require(index.stats().host_free_slabs == config.image_slabs + 1U, "one image and its tail stay free");

    auto next = index.reserve_host_image(true, 0.0);
    require(next.has_value(), "the next capture finds the reserve at any claim");
    require(index.valid(resume.snapshot), "the reserve costs the resume point nothing");
    index.release_host_image(std::move(*next));

    require(index.supersede(resume.snapshot), "the lineage moves past it");
    const NodeRef unwritten = path[written];
    index.pin_node(unwritten);
    require(index.begin_host_fill(unwritten).has_value(), "a superseded snapshot yields to a block write");
    index.complete_host_fill(unwritten);
    index.unpin_node(unwritten);
    require(!index.valid(resume.snapshot), "the superseded snapshot was the victim");
    index.release_path(path);
    index.check_invariants();
}

// A prompt call with a large fixed cost (Nano's offloaded experts), and one with almost none (Muse).
constexpr CacheCostModel kDearCalls{.chunk_seconds = 0.75, .chunk_tokens = 16384, .token_seconds = 4.6e-5, .call_route_fraction = 10.0 / 512};
constexpr CacheCostModel kCheapCalls{.chunk_seconds = 5.0e-3, .token_seconds = 1.0 / 16'700, .attention_pair_seconds = 1.0e-9};

bool has_branch(const std::vector<PlannedTap>& taps, std::uint32_t at) {
    return std::any_of(taps.begin(), taps.end(), [&](const PlannedTap& tap) {
        return tap.position == at && tap.boundary && tap.placement == TapPlacement::Exact;
    });
}

// What the budget leaves after plan_taps, spread over a long prompt (plan_paged_taps).
void test_paged_history() {
    constexpr std::uint32_t n = 379000;
    const std::array hints{TapHint{146, TapHintKind::Structural}, TapHint{n - 7, TapHintKind::Automatic}};
    // The default budget is spent by plan_taps: a late edit finds the ladder's snapshots as before.
    require(plan_paged_taps({.tokens = n}, hints, {}, {}, kCheapCalls) == plan_taps(n, 0, hints, {}, {}, {}),
            "the spread took a snapshot from plan_taps");
    for (const std::uint32_t budget : {16U, 32U, 64U}) {
        const TapPlannerConfig config{budget, 2688, 1024};
        const auto plan = plan_paged_taps({.tokens = n}, hints, {}, config, kCheapCalls);
        require(plan.size() == budget, "a long prompt left some of its budget");
        for (const PlannedTap& tap : plan_taps(n, 0, hints, {}, {}, config)) {
            require(std::find(plan.begin(), plan.end(), tap) != plan.end(), "the spread moved a tap of plan_taps");
        }
        std::uint32_t before = 0, widest = 0;
        for (const PlannedTap& tap : plan) {
            require(tap.position > before && tap.position < n, "taps out of order");
            require(tap.placement == TapPlacement::Exact || tap.position - before >= config.min_gap_tokens, "a tap closer than the minimum gap");
            widest = std::max(widest, tap.position - before);
            before = tap.position;
        }
        // Halving leaves no gap wider than twice an even share.
        require(widest <= 2 * n / (budget - 8), "a wide gap was left while budget remained");
    }
    // Neither a shorter prompt, a prompt without a ladder nor a wide minimum gap is filled up.
    const TapPlannerConfig dense{64, 2688, 1024};
    require(plan_paged_taps({.tokens = 131071}, {}, {}, dense, kCheapCalls) == plan_taps(131071, 0, {}, {}, {}, dense), "a shorter prompt was filled");
    require(plan_paged_taps({.tokens = n}, hints, {}, {64, 0, 1024}, kCheapCalls) == plan_taps(n, 0, hints, {}, {}, {64, 0, 1024}),
            "a prompt without a ladder was filled");
    require(plan_paged_taps({.tokens = n}, hints, {}, {64, 2688, 50000}, kCheapCalls).size() < 12, "the minimum gap was ignored");
    require(plan_paged_taps({.tokens = n, .cached = 32768}, hints, {}, {.max_new_taps = 0}, kCheapCalls).empty(), "a budget of none");
    // Overlapping media items: no tap inside, one at an edge where the middle of a gap falls into them.
    const std::array media{TapExclusion{50000, 175000}, TapExclusion{140000, 225000}};
    const auto around = plan_paged_taps({.tokens = n, .base = 12000, .cached = 32768}, hints, media, dense, kCheapCalls);
    require(around.size() <= 64 && has_branch(around, 32768), "a prompt with media lost its branch or passed its budget");
    for (const PlannedTap& tap : around) {
        require(tap.position > 12000 && (tap.position <= 50000 || tap.position >= 225000), "a tap inside a media item");
    }
    // A resumed request takes no snapshot of what it computes again (the ladder's at 4,960), but keeps an opener just past it.
    const std::array opener{TapHint{9050, TapHintKind::GenerationOpener}};
    require(plan_paged_taps({.tokens = 9056, .base = 1000}, opener, {}, {}, kCheapCalls).size() == 2, "a history tap and the opener");
    const std::array prior{TapHint{4096, TapHintKind::Explicit}, TapHint{9050, TapHintKind::GenerationOpener}};
    const auto remaining = plan_paged_taps({.tokens = 9056, .computed = 5000}, prior, {}, {.max_new_taps = 1}, kCheapCalls);
    require(remaining.size() == 1 && remaining.front().position == 9050, "a replayed hint consumed the new tap budget");
    const auto resumed = plan_paged_taps({.tokens = 9056, .base = 1000, .computed = 9040}, opener, {}, {}, kCheapCalls);
    require(resumed.size() == 1 && resumed.front().position == 9050, "a resumed request's opener");
    require(plan_paged_taps({.tokens = 9056, .base = 1000, .computed = 9056}, opener, {}, {}, kCheapCalls).empty(), "a prompt already computed");
}

// The snapshot where a prompt leaves the cached blocks.
void test_paged_branch() {
    const auto plan = [](const PagedPrompt& prompt, const CacheCostModel& cost, std::span<const TapHint> hints = {},
                         std::span<const TapExclusion> media = {}, const TapPlannerConfig& config = {}) {
        return plan_paged_taps(prompt, hints, media, config, cost);
    };
    require(has_branch(plan({.tokens = 8192, .cached = 1024}, kCheapCalls), 1024), "no branch at the least gain");
    require(!has_branch(plan({.tokens = 8192, .cached = 960}, kCheapCalls), 960), "a branch for too little");
    require(!has_branch(plan({.tokens = 8192, .base = 4096, .cached = 4096}, kCheapCalls), 4096), "a branch at the source");
    require(!has_branch(plan({.tokens = 8192, .base = 1024, .computed = 4000, .cached = 4096}, kCheapCalls), 4096),
            "a branch just past what a resumed request computes again");
    require(!has_branch(plan({.tokens = 8192, .cached = 8128}, kCheapCalls), 8128), "the same prompt again is no branch");
    const std::array media{TapExclusion{3000, 5000}};
    require(!has_branch(plan({.tokens = 8192, .cached = 4096}, kCheapCalls, {}, media), 4096), "a branch inside a media item");
    // Where a call costs as much as 8,000 tokens with their share of the calls, a branch must save as much, whatever the length.
    for (const std::uint32_t tokens : {15000U, 17000U, 33000U, 40000U}) { // 17,000 and 33,000: a call less behind the branch
        require(!has_branch(plan({.tokens = tokens, .cached = 6016}, kDearCalls), 6016), "a call cut for less than it costs");
        require(has_branch(plan({.tokens = tokens, .cached = 9024}, kDearCalls), 9024), "a branch worth its call, whatever the length");
    }
    require(has_branch(plan({.tokens = 391126, .base = 131071, .cached = 156352}, kDearCalls), 156352), "a branch worth its call");
    // A tap a later prompt resumes from anyway serves the branch just behind it. A flexible one does not: it moves past it.
    const std::array marker{TapHint{4090, TapHintKind::Explicit}};
    require(!has_branch(plan({.tokens = 8192, .cached = 4096}, kCheapCalls, marker), 4096), "two exact taps six tokens apart");
    // The end of the system prompt a few tokens behind the branch: one snapshot serves both places, and it is the earlier one
    // (IC-D357), unless the client marked its own.
    const auto at = [](const std::vector<PlannedTap>& taps, std::uint32_t position) {
        return std::any_of(taps.begin(), taps.end(), [&](const PlannedTap& tap) { return tap.position == position; });
    };
    const std::array header{TapHint{4100, TapHintKind::Structural}};
    const auto one_place = plan({.tokens = 8192, .cached = 4096}, kCheapCalls, header);
    require(has_branch(one_place, 4096) && !at(one_place, 4100), "two snapshots for the end of one system prompt");
    const std::array far{TapHint{4160, TapHintKind::Structural}};
    const auto two_places = plan({.tokens = 8192, .cached = 4096}, kCheapCalls, far);
    require(has_branch(two_places, 4096) && at(two_places, 4160), "a system prompt's end a block behind the branch was dropped");
    const std::array own{TapHint{4100, TapHintKind::Explicit}};
    const auto client = plan({.tokens = 8192, .cached = 4096}, kCheapCalls, own);
    require(has_branch(client, 4096) && at(client, 4100), "a client's own marker was dropped");
    const auto beside = plan({.tokens = 8200, .cached = 4160}, kCheapCalls); // the ladder's lies at 4,104
    require(has_branch(beside, 4160) && std::none_of(beside.begin(), beside.end(), [](const PlannedTap& tap) { return tap.position == 4104; }),
            "a flexible tap beside the branch");
    // A full budget: the farthest history tap makes way, nothing else, and with no history tap the branch does not come.
    constexpr std::uint32_t n = 379000;
    const std::array hints{TapHint{146, TapHintKind::Structural}, TapHint{n - 7, TapHintKind::Automatic}};
    const auto normal = plan_taps(n, 0, hints, {}, {}, {});
    const auto full   = plan({.tokens = n, .cached = 64000}, kCheapCalls, hints);
    require(normal.size() == 8 && full.size() == 8 && has_branch(full, 64000) &&
                std::equal(normal.begin() + 2, normal.end(), full.begin() + 2),
            "a branch took more than the farthest history tap");
    const TapPlannerConfig one{.max_new_taps = 1};
    require(plan({.tokens = n, .cached = 64000}, kCheapCalls, hints, {}, one) == plan_taps(n, 0, hints, {}, {}, one), "a branch displaced a semantic tap");

    // The second request shares blocks but no deep snapshot. The one it leaves at its branch serves a third with another
    // suffix, never one that differs before the branch.
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(), backend);
    auto tokens     = make_tokens(8192, 41);
    const auto path = insert_sequence(index, backend, tokens);
    publish_at(index, backend, path, tokens, 146, SnapshotKind::Boundary);
    const auto match = [&] { return index.match(tokens, block_lookup_hashes(tokens, {}), {}, 8192); };
    ++tokens[3081];
    const auto before = match();
    const auto blocks = static_cast<std::uint32_t>(before.path.size()) * kBlockTokens;
    require(blocks == 3072 && !before.candidates.empty() && before.candidates.front().frontier == 146, "unexpected cold branch");
    require(has_branch(plan({.tokens = 8192, .base = 146, .cached = blocks}, kCheapCalls), blocks), "no branch where the prompts part");
    publish_at(index, backend, path, tokens, blocks, SnapshotKind::Boundary);
    ++tokens[3081];
    const auto after  = match();
    const auto choice = index.choose(after, 8192).candidate;
    require(choice && after.candidates[*choice].frontier == blocks, "the next suffix missed the branch");
    ++tokens[3071];
    const auto earlier = match();
    require(!earlier.candidates.empty() && earlier.candidates.front().frontier == 146, "reused a branch after an earlier edit");
    index.release_path(path);
    index.check_invariants();
}

void test_paged_retry() {
    constexpr std::uint32_t n = 379000;
    std::vector<PlannedTap> pending;
    retry_paged_tap(pending, 8192, n, 16384, true, {});
    require(pending.size() == 1 && pending.front().retry && !pending.front().boundary && pending.front().position == 24575,
            "a retry where a snapshot may not end a block");
    retry_paged_tap(pending, 8192, n, 16384, true, {});
    require(pending.size() == 1, "a second retry at the same place");
    pending.assign(1, PlannedTap{.position = 24600});
    retry_paged_tap(pending, 8192, n, 16384, false, {});
    require(pending.size() == 1, "a retry just before a planned tap");
    pending.clear();
    const std::array media{TapExclusion{30000, 38000}};
    retry_paged_tap(pending, 16384, n, 16384, false, media);
    retry_paged_tap(pending, 16384, 18000, 2048, false, {});
    require(pending.empty(), "a retry inside a media item or past the prompt");
}

void test_tap_planner() {
    TapPlannerConfig config;
    config.max_new_taps   = 8;
    config.ladder_tokens  = 4096;
    config.min_gap_tokens = 1024;
    const std::vector<TapHint> hints{
        {100, TapHintKind::Structural},        {5000, TapHintKind::MessageBoundary},
        {9000, TapHintKind::MessageBoundary},  {21800, TapHintKind::MessageBoundary},
        {29990, TapHintKind::MessageBoundary}, {30010, TapHintKind::GenerationOpener},
        {12345, TapHintKind::Explicit},
    };
    const auto taps = plan_taps(30020, 0, hints, {}, {}, config);
    require(std::is_sorted(
                taps.begin(), taps.end(),
                [](const PlannedTap& a, const PlannedTap& b) { return a.position < b.position; }),
            "taps must be sorted");
    for (const PlannedTap& tap : taps) {
        require(tap.position > 0 && tap.position <= 30019, "tap outside the legal domain");
    }
    auto find = [&](const std::vector<PlannedTap>& planned,
                    std::uint32_t position) -> std::optional<PlannedTap> {
        for (const PlannedTap& tap : planned) {
            if (tap.position == position) { return tap; }
        }
        return std::nullopt;
    };
    require(find(taps, 12345) && find(taps, 12345)->placement == TapPlacement::Exact,
            "an explicit hint must be tapped exactly");
    require(find(taps, 30010) && find(taps, 30010)->placement == TapPlacement::Exact,
            "the generation opener must be tapped exactly");
    require(find(taps, 100) && find(taps, 100)->placement == TapPlacement::Exact,
            "a structural hint must be tapped exactly");
    require(find(taps, 100)->boundary && find(taps, 12345)->boundary &&
                !find(taps, 30010)->boundary,
            "structural and explicit taps are boundaries, the generation opener is not");
    require(!find(taps, 30019),
            "the prompt tail next to the generation opener covers nothing and must be dropped");
    // A protocol-automatic marker is planned like a structural boundary but marks the latest turn,
    // so its snapshot is supersedable; clustered with a shared boundary it stays shared.
    const std::vector<TapHint> automatic{{3000, TapHintKind::Automatic},
                                         {5000, TapHintKind::Automatic},
                                         {5030, TapHintKind::Structural}};
    const auto automatic_taps = plan_taps(8000, 0, automatic, {}, {}, config);
    require(find(automatic_taps, 3000) &&
                find(automatic_taps, 3000)->placement == TapPlacement::Exact &&
                !find(automatic_taps, 3000)->boundary,
            "an automatic marker must be tapped exactly and stay supersedable");
    require(find(automatic_taps, 5000) && find(automatic_taps, 5000)->boundary &&
                !find(automatic_taps, 5030),
            "a cluster keeps its earliest position, shared when any member is");
    // n - 8192 = 21828: the boundary 28 tokens below is within the gap, so the ladder snaps.
    require(find(taps, 21800) && find(taps, 21800)->placement == TapPlacement::Flexible,
            "the ladder must snap to a nearby message boundary and stay flexible");
    // n - 4096 = 25924 has no boundary within the gap: the ladder keeps its target.
    require(find(taps, 25924) && find(taps, 25924)->placement == TapPlacement::Flexible,
            "the ladder must keep its target without a nearby boundary");

    // A short user turn puts the system-block end and the generation opener in one cluster: the
    // earlier boundary is kept because a new conversation sharing the system block diverges
    // there, and the prompt tail next to it is dropped.
    const std::vector<TapHint> short_turn{{1085, TapHintKind::Structural},
                                          {1098, TapHintKind::GenerationOpener}};
    const auto clustered = plan_taps(1104, 0, short_turn, {}, {}, config);
    require(clustered.size() == 1 && clustered[0].position == 1085 &&
                clustered[0].placement == TapPlacement::Exact,
            "a semantic cluster must keep its earliest boundary alone");

    // An explicit breakpoint right after the system-block end does not replace it: only the
    // earlier snapshot serves a new conversation diverging between the two.
    const std::vector<TapHint> marked{{2109, TapHintKind::Structural},
                                      {2115, TapHintKind::Explicit},
                                      {2117, TapHintKind::GenerationOpener}};
    const auto both = plan_taps(2124, 0, marked, {}, {}, config);
    require(both.size() == 2 && both[0].position == 2109 && both[1].position == 2115,
            "an explicit breakpoint must not displace an earlier semantic boundary");

    // A conversation whose next turn resumes at this turn's endpoint keeps neither mark of its latest turn; a breakpoint
    // the client names, the structural boundaries and the message boundaries stay.
    const std::vector<TapHint> latest_turn{{100, TapHintKind::Structural},
                                           {2990, TapHintKind::MessageBoundary},
                                           {2993, TapHintKind::Automatic},
                                           {2993, TapHintKind::Explicit},
                                           {2996, TapHintKind::GenerationOpener}};
    const std::vector<TapHint> kept = without_latest_turn(latest_turn);
    require(kept.size() == 3 && kept[0].kind == TapHintKind::Structural && kept[0].position == 100 &&
                kept[1].kind == TapHintKind::MessageBoundary && kept[1].position == 2990 &&
                kept[2].kind == TapHintKind::Explicit && kept[2].position == 2993,
            "only the generation opener and the automatic marker mark the latest turn");
    // The tap that stands for the opener is the opener's own, or the automatic marker's of the same turn; not the
    // system block's end, which other conversations share, nor a marker without an opener behind it.
    const auto stands = [&](const std::vector<TapHint>& hints, std::uint32_t prompt) {
        std::vector<std::uint32_t> out;
        for (const PlannedTap& tap : plan_taps(prompt, 0, hints, {}, {}, config)) {
            if (tap.opener) { out.push_back(tap.position); }
        }
        return out;
    };
    const std::vector<TapHint> own{{100, TapHintKind::Structural}, {2996, TapHintKind::GenerationOpener}};
    const std::vector<TapHint> by_marker{{100, TapHintKind::Structural},
                                         {2993, TapHintKind::Automatic},
                                         {2996, TapHintKind::GenerationOpener}};
    const std::vector<TapHint> first_turn{{2960, TapHintKind::Structural},
                                          {2993, TapHintKind::Automatic},
                                          {2996, TapHintKind::GenerationOpener}};
    const std::vector<TapHint> marker_alone{{100, TapHintKind::Structural}, {2993, TapHintKind::Automatic}};
    require(stands(own, 3000) == std::vector<std::uint32_t>{2996}, "the opener's tap stands for it");
    require(stands(by_marker, 3000) == std::vector<std::uint32_t>{2993},
            "the automatic marker's tap stands for the opener of its cluster");
    require(stands(first_turn, 3000).empty(), "the end of a shared system block does not stand for the opener");
    require(stands(marker_alone, 3000).empty(), "a marker without an opener stands for none");
    // Only an endpoint at or past where the latest reply's ids begin shows that the reply came back.
    const std::vector<std::uint32_t> replies{1200, 5200};
    require(resumed_past_latest_reply(5200, replies) && resumed_past_latest_reply(5431, replies),
            "the latest reply's endpoint shows that the client sent the reply back");
    require(!resumed_past_latest_reply(5199, replies) && !resumed_past_latest_reply(1300, replies),
            "an endpoint older than the latest reply shows nothing");
    require(!resumed_past_latest_reply(5431, {}), "a prompt without reply frontiers shows nothing");

    // Without an opener near the end the prompt tail is a flexible tap.
    const std::vector<TapHint> plain{{100, TapHintKind::Structural}};
    const auto tail = plan_taps(3000, 0, plain, {}, {}, config);
    require(find(tail, 2999) && find(tail, 2999)->placement == TapPlacement::Flexible,
            "the prompt tail must be a flexible tap");

    // Resume base and existing snapshots suppress taps at or near them.
    const std::vector<std::uint32_t> existing{12345};
    const auto resumed = plan_taps(30020, 10000, hints, existing, {}, config);
    for (const PlannedTap& tap : resumed) {
        require(tap.position > 10000 && tap.position != 12345,
                "tap below base or duplicating an existing snapshot");
    }
    const std::vector<std::uint32_t> near_opener{30000};
    require(!find(plan_taps(30020, 0, hints, near_opener, {}, config), 30010),
            "a tap within the minimum separation of an existing snapshot must be dropped");

    // Forward snapshots (ZK-03): a conversation whose turns resume at the opener (it does not echo its
    // generated turns) keeps the opener however close the resume base is, from kMinimumForwardTokens on.
    const std::vector<TapHint> short_reply{{5040, TapHintKind::MessageBoundary},
                                           {5050, TapHintKind::GenerationOpener}};
    const std::vector<std::uint32_t> at_base{5000}, at_close_base{5040}, past_base{5000, 5030};
    require(!find(plan_taps(5056, 5000, short_reply, at_base, {}, config), 5050),
            "an opener less than the minimum separation past the base must be dropped by default");
    const auto forward = plan_taps(5056, 5000, short_reply, at_base, {}, config, true);
    require(find(forward, 5050) && find(forward, 5050)->forward &&
                find(forward, 5050)->placement == TapPlacement::Exact && !find(forward, 5050)->boundary,
            "a forward opener must be tapped exactly, marked forward and stay supersedable");
    require(!find(plan_taps(5056, 5040, short_reply, at_close_base, {}, config, true), 5050),
            "a forward opener closer than kMinimumForwardTokens to the base must be dropped");
    require(!find(forward, 5055), "the prompt tail next to a forward opener covers nothing and must be dropped");
    // A snapshot between the base and the opener still makes it redundant.
    require(!find(plan_taps(5056, 5000, short_reply, past_base, {}, config, true), 5050),
            "a forward opener near a snapshot past the base must be dropped");
    // An earlier boundary at or behind the base does not absorb a forward opener; one past the base does
    // and carries the forward mark.
    const std::vector<TapHint> marked_turn{{4990, TapHintKind::Automatic}, {5050, TapHintKind::GenerationOpener}};
    require(find(plan_taps(5056, 5000, marked_turn, at_base, {}, config, true), 5050).has_value(),
            "a forward opener clustered with a boundary behind the base must stay");
    const std::vector<TapHint> late_marker{{5030, TapHintKind::Automatic}, {5050, TapHintKind::GenerationOpener}};
    const auto carried = plan_taps(5056, 5000, late_marker, at_base, {}, config, true);
    require(find(carried, 5030) && find(carried, 5030)->forward && !find(carried, 5050),
            "a boundary past the base that absorbs a forward opener must carry the forward mark");
    // DR-966: a structural boundary less than kMinimumForwardTokens past the base cannot carry the opener: it is
    // dropped as covered by the base, so the explicitly eligible opener stays as its own forward tap.
    {
        const std::vector<TapHint> near_base{{105, TapHintKind::Structural}, {140, TapHintKind::GenerationOpener}};
        const std::vector<std::uint32_t> at_hundred{100};
        const auto kept_opener = plan_taps(200, 100, near_base, at_hundred, {}, config, true);
        require(find(kept_opener, 140) && find(kept_opener, 140)->forward && !find(kept_opener, 105),
                "an opener clustered with a boundary that cannot be a forward tap must stay");
    }
    for (const PlannedTap& tap : plan_taps(30020, 0, hints, {}, {}, config, true)) {
        require(!tap.forward || tap.position == 30010, "only the opener may be planned forward");
    }

    // Exclusions move taps to the start of the excluded span.
    const std::vector<TapExclusion> exclusions{{12000, 13000}};
    const auto excluded = plan_taps(30020, 0, hints, {}, exclusions, config);
    for (const PlannedTap& tap : excluded) {
        require(!(tap.position > 12000 && tap.position < 13000), "tap inside a Vision span");
    }
    require(find(excluded, 12000).has_value(), "an excluded explicit tap moves to the span start");

    // A media item's exclusion reaches the end of the block it begins in: an item lying wholly in a
    // snapshot's partial tail block is in no key (only full blocks carry media keys).
    const auto same = [](TapExclusion a, TapExclusion b) { return a.begin == b.begin && a.end == b.end; };
    require(same(media_exclusion(10, 30), {10, 64}) && same(media_exclusion(10, 200), {10, 200}) &&
                same(media_exclusion(64, 70), {64, 128}) && same(media_exclusion(63, 64), {63, 64}),
            "a media exclusion does not reach the end of the item's first block");
    const std::vector<TapHint> late{{12010, TapHintKind::Explicit}};
    const std::vector<TapExclusion> short_item{media_exclusion(12000, 12005)};
    require(find(plan_taps(30020, 0, late, {}, short_item, config), 12000).has_value(),
            "a tap after a short media item in its own block did not move to the item's start");

    // Budget: the highest-priority tap survives.
    TapPlannerConfig one = config;
    one.max_new_taps     = 1;
    const auto single    = plan_taps(30020, 0, hints, {}, {}, one);
    require(single.size() == 1 && single[0].position == 12345, "tap budget or priority ignored");

    // Ladder size is logarithmic for a long prompt without hints.
    const auto ladder = plan_taps(240000, 0, {}, {}, {}, config);
    require(ladder.size() <= 7, "ladder must be logarithmic");
    require(plan_taps(1, 0, hints, {}, {}, config).empty(), "no taps for a 1-token prompt");
}

// A Host tier smaller than a saved one restores whole snapshots with their paths, most valuable
// first, and never a block no chosen snapshot resumes through.
void test_restore_plan() {
    const PrefixIndexConfig config = small_config();
    // Two lineages sharing blocks 0-1: 0-1-2-3-4 and 0-1-5-6-7-8-9.
    const std::vector<std::int32_t> parents         = {-1, 0, 1, 2, 3, 1, 5, 6, 7, 8};
    const std::vector<SavedSnapshotShape> snapshots = {
        {.anchor = 4, .frontier = 5 * 64, .slabs = 4, .hits = 0},
        {.anchor = 9, .frontier = 7 * 64 + 10, .slabs = 5, .hits = 5},
        {.anchor = 1, .frontier = 2 * 64, .slabs = 4, .hits = 0},
    };
    const auto chosen_blocks = [](const HostRestorePlan& plan) {
        std::vector<std::uint32_t> out;
        for (std::uint32_t index = 0; index < plan.blocks.size(); ++index) {
            if (plan.blocks[index]) { out.push_back(index); }
        }
        return out;
    };

    const HostRestorePlan all = plan_host_restore(parents, snapshots, 23, config);
    require(all.slabs == 23 && chosen_blocks(all).size() == parents.size() &&
                std::all_of(all.snapshots.begin(), all.snapshots.end(), [](bool b) { return b; }),
            "a tier that holds the whole file must restore all of it");

    // The blocks alone would fill 10 of these 12 slabs and leave no room for any image: the plan
    // instead takes the most used snapshot and exactly its path.
    const HostRestorePlan one = plan_host_restore(parents, snapshots, 12, config);
    require(!one.snapshots[0] && one.snapshots[1] && !one.snapshots[2] && one.slabs == 12,
            "a small tier must keep the most valuable snapshot");
    require(chosen_blocks(one) == std::vector<std::uint32_t>{0, 1, 5, 6, 7, 8, 9},
            "a small tier must restore exactly the kept snapshot's path");

    // Shared path blocks are paid for once, and a snapshot that does not fit is passed over for a
    // later one that does.
    const HostRestorePlan two = plan_host_restore(parents, snapshots, 16, config);
    require(!two.snapshots[0] && two.snapshots[1] && two.snapshots[2] && two.slabs == 16,
            "a snapshot sharing a kept path must cost only its own slabs");

    // Between otherwise equal snapshots, use decides.
    const std::vector<std::int32_t> roots        = {-1, -1};
    const std::vector<SavedSnapshotShape> equals = {
        {.anchor = 0, .frontier = 64, .slabs = 4, .hits = 0},
        {.anchor = 1, .frontier = 64, .slabs = 4, .hits = 3},
    };
    const HostRestorePlan used = plan_host_restore(roots, equals, 5, config);
    require(!used.snapshots[0] && used.snapshots[1] && !used.blocks[0] && used.blocks[1],
            "the more used of two equal snapshots must be kept");

    // A running cache evicts superseded snapshots first, so a small tier restores the retained
    // one even when the superseded one is denser.
    const std::vector<SavedSnapshotShape> lineage = {
        {.anchor = 0, .frontier = 64, .slabs = 4, .hits = 3, .superseded = true},
        {.anchor = 1, .frontier = 64, .slabs = 4, .hits = 0},
    };
    const HostRestorePlan retained = plan_host_restore(roots, lineage, 5, config);
    require(!retained.snapshots[0] && retained.snapshots[1] && !retained.blocks[0] &&
                retained.blocks[1],
            "a retained snapshot must be restored before a superseded one");
    const HostRestorePlan both = plan_host_restore(roots, lineage, 10, config);
    require(both.snapshots[0] && both.snapshots[1], "a tier that holds both restores both");

    require_throws([&] { (void)plan_host_restore(std::vector<std::int32_t>{0}, {}, 8, config); },
                   "a block that is its own parent must be rejected");
}

// A Host allocation during a shrink (2026-11-15): a slab at or past the ceiling retires when freed and a planned
// move keeps its destination until it commits, so a snapshot whose slabs all lie past the ceiling frees nothing an
// allocation can take. The feasibility check counted such slabs as room and the eviction took those snapshots first
// (the GDSF minimum): they were lost for nothing, one after another.
void test_allocation_during_host_shrink() {
    constexpr double kAny = std::numeric_limits<double>::infinity();
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(24, 0), backend);
    std::vector<std::vector<NodeRef>> paths;
    std::vector<SnapshotRef> snapshots; // image i on slabs [4i, 4i + 4)
    for (std::uint32_t s = 0; s < 5; ++s) {
        paths.push_back(insert_sequence(index, backend, make_tokens(64, 800 + s)));
        auto image = index.reserve_host_image(false, kAny);
        require(image.has_value() && image->slabs.front() == 4 * s, "images take the lowest slabs in order");
        snapshots.push_back(
            index.publish_host_snapshot(paths.back()[0], 64, {}, std::nullopt, std::move(*image), SnapshotKind::Tap)
                .snapshot);
    }
    // Twelve slabs stay: the two oldest images go, and the two past the ceiling are planned onto the freed slabs.
    require(index.begin_host_shrink(12, 4) == 12, "the shrink keeps twelve slabs");
    require(!index.valid(snapshots[0]) && !index.valid(snapshots[1]) && index.valid(snapshots[2]) &&
                index.valid(snapshots[3]) && index.valid(snapshots[4]),
            "the shrink evicted the two oldest images");
    require(index.plan_host_moves().size() == 8 && index.stats().host_free_slabs == 0,
            "both images past the ceiling are planned to move and no slab is free below it");
    // The image below the ceiling is worth the most; the two being moved are the GDSF minimum.
    index.note_hit(snapshots[2]);
    const double moving_value = index.snapshot(snapshots[3]).priority;
    require(index.snapshot(snapshots[2]).priority > moving_value, "the image below the ceiling is worth more");
    index.check_invariants();

    const std::uint64_t evictions = index.stats().host_snapshot_evictions;
    // A claim only the moving images are within: their slabs are no room, so nothing is evicted.
    require(!index.reserve_host_image(false, moving_value).has_value(), "no slab below the ceiling can be had");
    require(index.stats().host_snapshot_evictions == evictions && index.valid(snapshots[2]) &&
                index.valid(snapshots[3]) && index.valid(snapshots[4]),
            "an allocation that only snapshots past the ceiling could serve must evict nothing");
    // Any claim: exactly the one image below the ceiling yields, and the moving ones stay.
    auto image = index.reserve_host_image(false, kAny);
    require(image.has_value() && std::all_of(image->slabs.begin(), image->slabs.end(),
                                             [](std::uint32_t slab) { return slab >= 8 && slab < 12; }),
            "the allocation takes the slabs of the image below the ceiling");
    require(index.stats().host_snapshot_evictions == evictions + 1 && !index.valid(snapshots[2]) &&
                index.valid(snapshots[3]) && index.valid(snapshots[4]),
            "exactly one snapshot is evicted for a four-slab allocation during a shrink");
    index.check_invariants();
    index.release_host_image(std::move(*image));
    require(index.commit_host_moves() && index.finish_host_shrink() && index.stats().host_slab_limit == 12,
            "the moves commit and the shrink ends");
    for (const SnapshotRef moved : {snapshots[3], snapshots[4]}) {
        const auto slabs = index.snapshot(moved).host_slabs;
        require(std::all_of(slabs.begin(), slabs.end(), [](std::uint32_t slab) { return slab < 8; }),
                "a moved image lies below the ceiling");
    }
    for (const auto& path : paths) { index.release_path(path); }
    index.check_invariants();
}

// A shrink evicts nothing when what its eviction can free retires no granule (2026-11-15): the blocks a queue-held
// snapshot keeps alive are no room, but only the held image itself was counted as kept, so the one unheld snapshot
// was evicted and the ceiling then rounded back up to the limit.
void test_shrink_counts_held_paths() {
    constexpr double kAny = std::numeric_limits<double>::infinity();
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(16, 0), backend);
    const auto held_path = insert_sequence(index, backend, make_tokens(64 * 6, 805));
    for (const NodeRef node : held_path) { backup_node(index, node); }
    auto held_image = index.reserve_host_image(false, kAny);
    require(held_image.has_value(), "the held conversation's image fits");
    const SnapshotRef held =
        index.publish_host_snapshot(held_path[5], 64 * 6, {}, std::nullopt, std::move(*held_image), SnapshotKind::Tap)
            .snapshot;
    index.release_path(held_path);
    const auto other_path = insert_sequence(index, backend, make_tokens(64, 806));
    auto other_image      = index.reserve_host_image(false, kAny);
    require(other_image.has_value(), "the unheld image fits");
    const SnapshotRef unheld =
        index.publish_host_snapshot(other_path[0], 64, {}, std::nullopt, std::move(*other_image), SnapshotKind::Tap)
            .snapshot;
    index.release_path(other_path);
    index.set_queue_holds(std::span<const SnapshotRef>(&held, 1));
    require(index.stats().host_free_slabs == 2, "ten held slabs, four unheld, two free");

    // Eight-slab granules: the held conversation's ten slabs leave no granule to retire, whatever is evicted.
    require(index.begin_host_shrink(8, 8) == 16 && !index.host_shrinking(), "nothing can be retired");
    require(index.valid(unheld) && index.snapshot(unheld).host == CopyState::Resident &&
                index.stats().host_snapshot_evictions == 0,
            "a shrink that retires nothing must evict nothing");
    // Without the hold everything can go: the shrink happens.
    index.set_queue_holds({});
    require(index.begin_host_shrink(8, 8) == 8 && index.host_shrinking(), "an unheld tier shrinks");
    (void)index.plan_host_moves();
    (void)index.commit_host_moves();
    require(index.finish_host_shrink() && index.stats().host_slab_limit == 8, "the shrink ends at its ceiling");
    index.check_invariants();
}

// The claim is judged on the values an allocation begins with (2026-11-15). Evicting a snapshot revalues the
// snapshots below it: they resume from further up without it, so their value can rise past the claim. The
// feasibility check counted them, the eviction then refused them, and the allocation failed after its first
// victims were gone. A snapshot above the claim from the start is still never taken, and then nothing is.
void test_claim_survives_revaluation() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(8, 0), backend); // two tail-less images
    const auto tokens = make_tokens(64 * 8, 810);
    const auto path   = insert_sequence(index, backend, tokens);
    const auto host_tap = [&](std::uint32_t blocks) {
        auto image = index.reserve_host_image(false, std::numeric_limits<double>::infinity());
        require(image.has_value(), "an image fits");
        return index
            .publish_host_snapshot(path[blocks - 1U], blocks * 64U, {}, std::nullopt, std::move(*image), SnapshotKind::Tap)
            .snapshot;
    };
    const SnapshotRef above = host_tap(2);
    const SnapshotRef below = host_tap(8); // valued against `above`: the prefill of blocks 2-7
    const double above_value = index.snapshot(above).priority;
    const double below_value = index.snapshot(below).priority;
    require(above_value < below_value && index.stats().host_free_slabs == 0, "the Host tier is full, `above` its minimum");

    // A tailed image needs five slabs: both images. Between their values only `above` is within the claim.
    require(!index.reserve_host_image(true, (above_value + below_value) / 2.0).has_value(),
            "one four-slab image within the claim cannot serve five slabs");
    require(index.valid(above) && index.valid(below) && index.stats().host_snapshot_evictions == 0,
            "a refused allocation evicts nothing");
    // Just above `below`'s value both are within the claim. Without `above`, `below` is worth the prefill from
    // the root (more than this claim): it must still yield, or `above` was evicted for a refusal.
    auto image = index.reserve_host_image(true, below_value * 1.05);
    require(image.has_value(), "an allocation found feasible must complete");
    require(!index.valid(above) && !index.valid(below) && index.stats().host_snapshot_evictions == 2,
            "both snapshots within the claim yield");
    require(index.stats().gdsf_inflation <= below_value * 1.05, "GDSF time never rises past the claim");
    index.release_host_image(std::move(*image));
    index.release_path(path);
    index.check_invariants();
}

// A duplicate publication (2026-11-15): the lineage that published the same state again resumes from the
// existing snapshot next, so a superseded one is retained again, and it takes what it lacks: the tail's
// Device copy, and the Device slot when the caller asks (it attaches the image).
void test_duplicate_publication() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64, 1), backend);
    const auto tokens      = make_tokens(64, 820);
    const auto tail_tokens = make_tokens(10, 821);
    const auto path        = insert_sequence(index, backend, tokens);
    auto reservation       = index.reserve_host_image(true, std::numeric_limits<double>::infinity());
    require(reservation.has_value(), "a tailed image fits");
    const SnapshotRef endpoint =
        index.publish_host_snapshot(path[0], 74, tail_tokens, std::nullopt, std::move(*reservation), SnapshotKind::Endpoint)
            .snapshot;
    require(index.supersede(endpoint), "another lineage moved past the endpoint");

    // The endpoint published again from the Device: its tail's Device copy is taken, the slot is not asked for.
    const auto slot           = index.acquire_device_slot();
    const std::uint32_t tail1 = backend.allocate();
    const PublishResult first =
        index.publish_snapshot(path[0], 74, tail_tokens, tail1, *slot, SnapshotKind::Endpoint);
    require(!first.created && first.snapshot == endpoint && first.tail_adopted && !first.device_adopted,
            "a duplicate returns the existing snapshot and gives it the tail copy it lacked");
    SnapshotView view = index.snapshot(endpoint);
    require(!view.superseded, "a duplicate publication must retain a superseded snapshot again");
    require(view.tail_device == tail1 && view.tail_device_copy == CopyState::Resident && backend.live.count(tail1) == 1,
            "the tail's Device copy is the snapshot's");
    require(view.device_slot == kNoId && index.stats().free_device_slots == 1,
            "a slot the caller did not offer is freed");
    index.check_invariants();

    // Again, offering the slot: the snapshot owns it now; its tail copy is there already.
    const auto slot2          = index.acquire_device_slot();
    const std::uint32_t tail2 = backend.allocate();
    const PublishResult second =
        index.publish_snapshot(path[0], 74, tail_tokens, tail2, *slot2, SnapshotKind::Endpoint, std::nullopt, true);
    require(!second.created && second.snapshot == endpoint && second.device_adopted && !second.tail_adopted,
            "a duplicate gives the existing snapshot the Device slot it lacked");
    view = index.snapshot(endpoint);
    require(view.device_slot == *slot2 && index.slot_owner(*slot2) == endpoint && index.stats().free_device_slots == 0,
            "the staging slot is the snapshot's");
    require(view.tail_device == tail1 && backend.live.count(tail2) == 0, "a tail copy it does not need is released");
    index.release_path(path);
    index.check_invariants();
}

// Device eviction takes dead blocks first (2026-11-15): a block with no snapshot at or below it serves no request,
// yet as an unbacked copy it used to go after every backed copy, held ones included, so live conversations lost their
// Device KV (a Host restore at their next turn) while dead pages kept theirs. Found at the first lists looked at,
// however many live blocks are cached.
void test_dead_device_blocks_first() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64, 4), backend);
    const auto conversation = [&](std::uint32_t seed, bool snapshot, bool backed) {
        const auto path = insert_sequence(index, backend, make_tokens(128, seed));
        if (backed) {
            for (const NodeRef node : path) { backup_node(index, node); }
        }
        return std::pair{path, snapshot ? publish_tap(index, path[1]) : SnapshotRef{}};
    };
    const auto [live_backed, tap_backed]     = conversation(830, true, true);
    const auto [held_backed, tap_held]       = conversation(831, true, true);
    const auto [live_unbacked, tap_unbacked] = conversation(832, true, false);
    const auto [dead_backed, none_a]         = conversation(833, false, true);
    const auto [dead_unbacked, none_b]       = conversation(834, false, false);
    // The dead paths are released last: plain recency would evict them last.
    for (const auto* path : {&live_backed, &held_backed, &live_unbacked, &dead_backed, &dead_unbacked}) {
        index.release_path(*path);
    }
    index.set_queue_holds(std::vector<SnapshotRef>{tap_held});
    index.check_invariants();
    require(index.device_evictable_blocks() == 10, "every block is evictable");
    const auto resident = [&](const std::vector<NodeRef>& path) {
        return std::all_of(path.begin(), path.end(), [&](NodeRef node) {
            return index.valid(node) && index.node(node).device == CopyState::Resident;
        });
    };

    std::uint64_t probes = index.operations().device_list_probes;
    require(index.evict_device_blocks(1) == 1 && index.node(dead_backed[1]).device == CopyState::Absent,
            "a dead backed block goes first, the deepest first");
    require(index.operations().device_list_probes - probes == 1, "a dead backed block is found at the first list");
    require(index.evict_backed_device_blocks(1) == 1 && index.node(dead_backed[0]).device == CopyState::Absent,
            "a backed-only eviction takes dead blocks first too");
    require(index.valid(dead_backed[0]) && index.node(dead_backed[0]).host == CopyState::Resident,
            "a dead backed block keeps its Host copy for the Host tier's own sweep");
    probes = index.operations().device_list_probes;
    require(index.evict_device_blocks(1) == 1 && !index.valid(dead_unbacked[1]) && index.valid(dead_unbacked[0]),
            "a dead unbacked block goes next, before any live copy");
    require(index.operations().device_list_probes - probes == 2, "a dead unbacked block is found at the second list");
    require(index.evict_device_blocks(1) == 1 && !index.valid(dead_unbacked[0]), "the last dead block");
    require(resident(live_backed) && resident(held_backed) && resident(live_unbacked) &&
                index.valid(tap_backed) && index.valid(tap_held) && index.valid(tap_unbacked) &&
                index.stats().held_device_evictions == 0 && index.stats().unbacked_node_losses == 2,
            "no live block, held or not, lost its Device copy to a dead one's eviction");
    index.check_invariants();
    // A backed-only eviction leaves a dead unbacked block alone: it is that block's last copy.
    const auto again = insert_sequence(index, backend, make_tokens(128, 835));
    index.release_path(again);
    require(index.evict_backed_device_blocks(1) == 1 && resident(again) &&
                index.node(live_backed[1]).device == CopyState::Absent,
            "a backed-only eviction takes a live backed copy before a dead unbacked one");
    // With the dead gone, the order is the one before: unheld backed, held backed, then unbacked.
    require(index.evict_device_blocks(1) == 1 && !index.valid(again[1]), "the dead block goes before the rest");
    index.set_queue_holds({});
    index.check_invariants();
}

// RX-1360: a pool shrink that can free only its top pages drops just the host-backed copies on them: the older
// copies on low pages stay, and an unbacked copy (its last) is never taken, whatever its page.
void test_evict_backed_device_blocks_above() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64, 4), backend);
    const auto backed_a   = insert_sequence(index, backend, make_tokens(128, 850));
    const auto backed_b   = insert_sequence(index, backend, make_tokens(128, 851));
    const auto unbacked_c = insert_sequence(index, backend, make_tokens(128, 852)); // the highest ids, no Host copy
    for (const auto* path : {&backed_a, &backed_b}) {
        for (const NodeRef node : *path) { backup_node(index, node); }
    }
    for (const auto* path : {&backed_a, &backed_b, &unbacked_c}) { index.release_path(*path); }
    const auto page_of = [](std::uint32_t id) { return id; };
    // The split falls inside the second backed path: its upper blocks are above it, the first path's are all below.
    const std::uint32_t split = index.node(backed_b[1]).device_id;
    std::vector<NodeRef> above, below;
    for (const auto* path : {&backed_a, &backed_b}) {
        for (const NodeRef node : *path) {
            (index.node(node).device_id >= split ? above : below).push_back(node);
        }
    }
    require(!above.empty() && !below.empty(), "the split divides the backed copies");
    require(index.device_backed_evictable_blocks_above(split, page_of) == above.size(), "the copies above are counted");
    require(index.evict_backed_device_blocks_above(split, page_of) == above.size(), "exactly the copies above go");
    for (const NodeRef node : above) { require(index.node(node).device == CopyState::Absent, "an upper copy was kept"); }
    for (const NodeRef node : below) { require(index.node(node).device == CopyState::Resident, "a lower copy was dropped"); }
    for (const NodeRef node : unbacked_c) {
        require(index.valid(node) && index.node(node).device == CopyState::Resident, "an unbacked copy was taken");
    }
    require(index.evict_backed_device_blocks_above(split, page_of) == 0, "nothing is left above");
    index.check_invariants();
}

// A retained snapshot's value counts the path blocks it alone keeps (2026-11-15). A retained snapshot on another
// branch that shares blocks with it (no snapshot where the two part) changes that count when it is published,
// superseded, retained again or removed; it was revalued only at its own next hit.
void test_sibling_revaluation() {
    RecordingBackend backend;
    const PrefixIndexConfig config = small_config(0, 4);
    PrefixCacheIndex index(config, backend);
    const auto value = [&](std::uint32_t exclusive_blocks) {
        const double saved = config.cost.prefill_seconds(0, 512) - config.cost.restore_seconds(config.image_bytes);
        return saved / (static_cast<double>(config.image_bytes) +
                        static_cast<double>(exclusive_blocks) * static_cast<double>(config.block_bytes));
    };
    const auto same = [](double got, double want) { return std::abs(got - want) <= 1e-12 * want; };
    const auto first = make_tokens(64 * 8, 840);
    std::vector<TokenId> second(first.begin(), first.begin() + 64 * 4); // four shared blocks, four of its own
    const auto suffix = make_tokens(64 * 4, 841);
    second.insert(second.end(), suffix.begin(), suffix.end());
    const auto first_path = insert_sequence(index, backend, first);
    const SnapshotRef a   = publish_at(index, backend, first_path, first, 512, SnapshotKind::Tap);
    require(same(index.snapshot(a).priority, value(8)), "alone, the snapshot keeps its eight blocks");
    const auto second_path = insert_sequence(index, backend, second);
    const SnapshotRef b    = publish_at(index, backend, second_path, second, 512, SnapshotKind::Tap);
    require(same(index.snapshot(b).priority, value(4)), "the new snapshot keeps its own four blocks");
    require(same(index.snapshot(a).priority, value(4)),
            "a sibling's publication leaves the first snapshot only its own four blocks");
    require(index.supersede(b) && same(index.snapshot(a).priority, value(8)),
            "a superseded sibling keeps no block: the first snapshot has all eight again");
    index.unsupersede(b);
    require(same(index.snapshot(a).priority, value(4)), "retained again, the sibling shares them again");
    Withdrawal gone{{}, {b}};
    require(index.withdraw(gone) == 1 && same(index.snapshot(a).priority, value(8)),
            "a removed sibling returns the shared blocks to the first snapshot");
    index.release_path(first_path);
    index.release_path(second_path);
    index.check_invariants();
}

// GDSF time after slot rotations (2026-11-15). With Device-only owners in every slot the least valuable one
// yields to any new snapshot (§9.2), though it is worth more than the claim. Raising GDSF time to its value on
// every rotation aged the whole cache by a hot owner's value per new snapshot: time rises no further than the
// least valuable retained snapshot's value.
void test_rotation_keeps_gdsf_time() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64, 2), backend);
    const auto long_tokens = make_tokens(64 * 20, 850);
    const auto long_path   = insert_sequence(index, backend, long_tokens);
    const SnapshotRef long_end = publish_at(index, backend, long_path, long_tokens, 64 * 20, SnapshotKind::Endpoint);
    const auto short_tokens    = make_tokens(64 * 2, 851);
    const auto short_path      = insert_sequence(index, backend, short_tokens);
    const SnapshotRef short_end = publish_at(index, backend, short_path, short_tokens, 64 * 2, SnapshotKind::Endpoint);
    // The cache's least valuable snapshot lives on the Host only.
    const auto cheap_path = insert_sequence(index, backend, make_tokens(64, 852));
    auto image            = index.reserve_host_image(false, std::numeric_limits<double>::infinity());
    require(image.has_value(), "a Host image fits");
    const SnapshotRef cheap =
        index.publish_host_snapshot(cheap_path[0], 64, {}, std::nullopt, std::move(*image), SnapshotKind::Tap).snapshot;
    const double cheap_value = index.snapshot(cheap).priority;
    const double short_value = index.snapshot(short_end).priority;
    require(cheap_value < short_value && short_value < index.snapshot(long_end).priority &&
                index.stats().gdsf_inflation == 0.0,
            "the Host snapshot is the minimum, the long conversation's endpoint the maximum");

    const auto rotated = index.acquire_device_slot(0.0);
    require(rotated.has_value() && !index.valid(short_end) && index.valid(long_end), "the lesser owner's slot rotates");
    require(index.stats().gdsf_inflation == cheap_value,
            "a rotation must not raise GDSF time past the least valuable retained snapshot");
    // The next conversation's endpoint takes the slot and rotates out in turn: time stays.
    const auto next_tokens = make_tokens(64 * 2, 853);
    const auto next_path   = insert_sequence(index, backend, next_tokens);
    const SnapshotRef next =
        index.publish_snapshot(next_path[1], 128, {}, std::nullopt, *rotated, SnapshotKind::Endpoint).snapshot;
    require(index.valid(next) && index.snapshot(next).priority > cheap_value, "the new endpoint is worth more");
    const auto again = index.acquire_device_slot(0.0);
    require(again.has_value() && !index.valid(next) && index.valid(long_end) && index.valid(cheap),
            "the new endpoint rotates out, the long conversation keeps its slot");
    require(index.stats().gdsf_inflation == cheap_value, "GDSF time is unchanged by a second rotation");
    index.release_device_slot(*again);
    for (const auto* path : {&long_path, &short_path, &cheap_path, &next_path}) { index.release_path(*path); }
    index.check_invariants();
}

// The holds of prefix_holds.h: one that dies holding gives its pin, retention, slot, reservation or block back,
// also when its scope ends by an exception; one released hands it over untouched; a moved-from one gives nothing.
void test_holds() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64, 1), backend);
    const auto tokens = make_tokens(64 * 3, 870);
    const auto path   = insert_sequence(index, backend, tokens);
    const SnapshotRef tap = publish_at(index, backend, path, tokens, 64 * 3, SnapshotKind::Tap);
    index.release_path(path);
    index.check_invariants();
    const std::uint32_t evictable = index.device_evictable_blocks();
    require(evictable == 3, "an unpinned path is evictable");

    {
        const PathPin pinned(index, path);
        require(index.device_evictable_blocks() == 0, "a path hold pins the path");
    }
    require(index.device_evictable_blocks() == evictable, "a dying path hold releases the path");
    require_throws(
        [&] {
            const PathPin pinned(index, path);
            const NodePin pin(index, path[2]);
            throw std::runtime_error("a step after the acquisitions fails");
        },
        "the scope's failure propagates");
    require(index.device_evictable_blocks() == evictable && index.device_pinned_nodes() == 0,
            "holds unwound by an exception give their pins back");
    index.check_invariants();

    NodePin moved_from(index, path[2]);
    NodePin owner = std::move(moved_from);
    require(!moved_from.held() && owner.held() && !index.node(path[2]).evictable, "a move hands the pin over");
    const NodeRef handed = owner.release();
    owner.reset(); // released: nothing to give back
    require(handed == path[2] && !index.node(path[2]).evictable, "a released pin stays with its new owner");
    index.unpin_node(path[2]);
    require(index.node(path[2]).evictable, "the owner unpins it");

    {
        const SnapshotPin pin(index, tap);
        const NodeRetention retention(index, path[0]);
        require(index.snapshot(tap).pins == 1 && index.node(path[0]).pins != 0, "snapshot pin and retention held");
    }
    require(index.snapshot(tap).pins == 0 && index.node(path[0]).pins == 0,
            "a dying snapshot pin and retention give them back");
    index.check_invariants();

    // A staging slot: the configuration's one slot (the tap's, evicted for it once the tap is backed on the Host)
    // comes back when its hold dies.
    backup_snapshot(index, tap);
    {
        const auto slot = index.acquire_device_slot();
        require(slot.has_value() && index.stats().free_device_slots == 0, "the one slot is staged");
        const DeviceSlotHold staging(index, *slot);
    }
    require(index.stats().free_device_slots == 1, "a dying slot hold frees its staging slot");

    {
        auto reserved = index.reserve_host_image(false, std::numeric_limits<double>::infinity());
        require(reserved.has_value(), "a Host image reservation");
        const std::uint32_t free_slabs = index.stats().host_free_slabs;
        const HostImageHold image(index, std::move(*reserved));
        require(image.get().slabs.size() == 4 && index.stats().host_free_slabs == free_slabs, "slabs reserved");
    }
    const std::uint32_t slabs_after = index.stats().host_free_slabs;
    {
        auto reserved = index.reserve_host_image(false, std::numeric_limits<double>::infinity());
        HostImageHold image(index, std::move(*reserved));
        HostImageReservation handed_image = image.release();
        require(index.stats().host_free_slabs + 4 == slabs_after, "a released reservation stays reserved");
        index.release_host_image(std::move(handed_image));
    }
    require(index.stats().host_free_slabs == slabs_after, "a dying reservation hold frees its slabs");

    const std::uint32_t block = backend.allocate();
    { const DeviceBlockHold held(backend, block); }
    require(!backend.live.contains(block), "a dying block hold releases its Device block");
    index.check_invariants();
}

// Every refused publication consumes the staging slot and the tail id it was given (CM-07): its caller cannot tell
// a refusal from a throw past the index's first change, so it never gives them back itself.
void test_publish_refusals_consume() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(64, 1), backend);
    const auto tokens = make_tokens(64 * 2, 880);
    const auto path   = insert_sequence(index, backend, tokens);
    const auto tail_tokens = make_tokens(10, 881);

    const auto refuse = [&](std::uint32_t frontier, std::span<const TokenId> tail, bool with_tail,
                            const std::string& what) {
        const auto slot = index.acquire_device_slot();
        require(slot.has_value(), what + ": a staging slot");
        std::optional<std::uint32_t> tail_id;
        if (with_tail) { tail_id = backend.allocate(); }
        require_throws(
            [&] {
                (void)index.publish_snapshot(path[1], frontier, tail, tail_id, *slot, SnapshotKind::Tap);
            },
            what);
        require(!tail_id || !backend.live.contains(*tail_id), what + ": the tail id is released");
        const auto again = index.acquire_device_slot();
        require(again.has_value() && *again == *slot, what + ": the slot is free again");
        index.release_device_slot(*again);
        index.check_invariants();
    };
    refuse(129, {}, false, "a frontier that does not match the anchor");
    refuse(138, tail_tokens, false, "a tail without its Device copy");
    refuse(139, tail_tokens, true, "a tail frontier that does not match the anchor");
    refuse(128, {}, true, "a tail id without a tail");
    require(index.stats().snapshots == 0, "no refusal publishes anything");
    index.release_path(path);
    index.check_invariants();
}

// RX-1270: what a candidate costs to restore changes without a snapshot being published or removed (a copy landing on
// the Host tier, one going away), and the queue's holds are recomputed against hold_revision, which then moves with it;
// it stays put while nothing changes (O(1) and stable between queries).
void test_hold_revision_follows_availability() {
    RecordingBackend backend;
    PrefixCacheIndex index(small_config(), backend);
    const auto tokens = make_tokens(64 * 4 + 10, 31);
    const auto path   = insert_sequence(index, backend, tokens);
    index.release_path(path);
    const std::uint64_t quiet_availability = index.availability_revision();
    const std::uint64_t quiet_hold         = index.hold_revision();
    require(index.availability_revision() == quiet_availability && index.hold_revision() == quiet_hold,
            "the revision is stable while nothing changes");
    const std::uint64_t epoch = index.snapshot_epoch();
    backup_node(index, path[1]); // a Host copy lands: the block's restore cost changes, no snapshot changes
    require(index.snapshot_epoch() == epoch, "a Host copy publishes or removes no snapshot");
    require(index.availability_revision() != quiet_availability && index.hold_revision() != quiet_hold,
            "a Host copy landing moves the revision the holds are validated against");
}

} // namespace

int main() {
    try {
        test_hold_revision_follows_availability();
        test_hashes();
        test_match_and_choice();
        test_collisions_and_tails();
        test_device_lru_order();
        test_pinned_snapshot_keeps_anchor();
        test_backed_before_unbacked();
        test_host_dead_and_gdsf();
        test_device_slots();
        test_supersession();
        test_lineage_under_pressure();
        test_unbacked_slot_values();
        test_unbacked_slot_kept_beside_backed_owner();
        test_unsupersede_restores_retention();
        test_refusals_age_the_host_tier();
    test_host_write_admission();
        test_pins_of_a_path_do_not_add_up();
        test_transfer_pins_hold_only_their_block();
        test_infeasible_allocation_evicts_nothing();
        test_host_eviction_operation_counts();
        test_short_turns_over_a_full_host_tier();
        test_resume_point_admission();
        test_resume_hits_add_no_frequency();
        test_unshared_boundary();
        test_passed_endpoints();
        test_host_only_reattach();
        test_resident_duplicate_replacement();
        test_withdrawal();
        test_rebuilt_generations();
        test_paused_captures();
        test_withdrawal_allocation_faults();
        test_tail_device_fill();
        test_persistence_roundtrip();
        test_failed_restore_returns_its_slabs();
        test_restore_plan();
        test_image_only_host_tier();
        test_host_tier_resize();
        test_host_born_snapshots();
        test_host_image_claims();
        test_claim_shares_blocks();
        test_queue_holds();
        test_insert_without_attach();
        test_cost_model();
        test_random_stress();
        test_endpoint_keeps_its_source();
        test_kept_source_value();
        test_ssd_write_back_and_demotion();
        test_ssd_partial_image();
        test_ssd_eviction_order();
        test_ssd_held_clean_blocks_are_no_room();
        test_ssd_dead_clean_block_counted_once();
        test_ssd_promotion_abort();
        test_ssd_device_slots();
        test_ssd_keeps_a_slots_last_tail();
        test_ssd_random_stress();
        test_allocation_during_host_shrink();
        test_shrink_counts_held_paths();
        test_claim_survives_revaluation();
        test_duplicate_publication();
        test_dead_device_blocks_first();
        test_evict_backed_device_blocks_above();
        test_sibling_revaluation();
        test_rotation_keeps_gdsf_time();
        test_holds();
        test_publish_refusals_consume();
        test_block_writes_keep_resume_state();
        test_tap_planner();
        test_paged_history();
        test_paged_branch();
        test_paged_retry();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "prefix cache index tests passed\n";
    return 0;
}
