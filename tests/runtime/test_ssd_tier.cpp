// The prefix cache's SSD tier driver (hybrid-prefix-cache-spec §5.7) over a real index and scratch
// file: write-back starts below its lossless-room target, demotion keeps the snapshot, a promotion
// reads back exactly the bytes the Host slabs held (blocks and image), the measured read rate reaches
// the cost model, and drain/abandon settle every transfer. CPU and disk only.
#include "test_temp_path.h"
#include "core/content_hash.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/periodic_save.h"
#include "runtime/prefix_cache/persist_file.h"
#include "runtime/prefix_cache/prefix_index.h"
#include "runtime/prefix_cache/source_policy.h"
#include "runtime/prefix_cache/ssd_tier.h"
#include "runtime/prefix_cache/fp32_row_codec.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#endif
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <new>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace infernix;
using namespace infernix::runtime::prefix_cache;

namespace {

constexpr std::size_t kSlabBytes  = 64 * 1024;
constexpr std::uint32_t kHostSlabs = 32;
constexpr double kAny              = std::numeric_limits<double>::infinity();

void require(bool value, const std::string& message) {
    if (!value) { throw std::runtime_error(message); }
}

// The Host slab pool and the Device ids the index hands back.
class Backend final : public PrefixIndexBackend {
public:
    Backend() : memory(static_cast<std::byte*>(::operator new(kSlabBytes * kHostSlabs, std::align_val_t{4096}))) {}
    ~Backend() override { ::operator delete(memory, std::align_val_t{4096}); }
    void release_device_block(std::uint32_t) noexcept override {}
    std::byte* slab(std::uint32_t id) const { return memory + static_cast<std::size_t>(id) * kSlabBytes; }
    std::byte* memory = nullptr;
    std::uint32_t next = 1;
};

std::byte pattern(std::uint32_t entity, std::size_t at) {
    return static_cast<std::byte>((entity * 131U) ^ (at * 7U) ^ (at >> 9));
}

void fill(Backend& backend, std::uint32_t slab, std::uint32_t entity) {
    std::byte* p = backend.slab(slab);
    for (std::size_t i = 0; i < kSlabBytes; ++i) { p[i] = pattern(entity, i); }
}

bool holds(const Backend& backend, std::uint32_t slab, std::uint32_t entity) {
    const std::byte* p = backend.slab(slab);
    for (std::size_t i = 0; i < kSlabBytes; ++i) {
        if (p[i] != pattern(entity, i)) { return false; }
    }
    return true;
}

PrefixIndexConfig config(std::uint32_t image_slabs = 4) {
    PrefixIndexConfig c;
    c.max_nodes                 = 128;
    c.max_snapshots             = 16;
    c.host_slabs                = kHostSlabs;
    c.image_slabs               = image_slabs;
    c.device_snapshot_slots     = 0;
    c.block_bytes               = kSlabBytes;
    c.image_bytes               = image_slabs * kSlabBytes;
    c.ssd_slabs                 = 64;
    c.cost.token_seconds        = 1.0e-4;
    c.cost.h2d_bytes_per_second = 50.0e9;
    return c;
}

struct Conversation {
    std::vector<TokenId> tokens;
    std::vector<NodeRef> path;
    SnapshotRef endpoint;
    SnapshotRef tap; // with tap_blocks
};

// Blocks written through to the Host (each slab's bytes keyed by its node index), then a Host-born
// endpoint whose image slabs are keyed by 1000 + snapshot index + slab position. With `tap_blocks`, a
// Host-born tap after that many blocks first.
Conversation publish(PrefixCacheIndex& index, Backend& backend, std::uint32_t seed, std::uint32_t blocks,
                     std::uint32_t tap_blocks = 0) {
    Conversation c;
    std::mt19937 rng(seed);
    c.tokens.resize(blocks * kBlockTokens);
    for (TokenId& token : c.tokens) { token = static_cast<TokenId>(rng() % 50000U); }
    const auto hashes = block_lookup_hashes(c.tokens, {});
    NodeRef parent;
    for (std::uint32_t b = 0; b < blocks; ++b) {
        const InsertResult inserted = index.insert_block(
            parent, hashes[b], std::span<const TokenId>(c.tokens.data() + b * kBlockTokens, kBlockTokens), 0,
            backend.next++, true);
        const auto slab = index.begin_host_fill(inserted.node);
        require(slab.has_value(), "a block is written through");
        fill(backend, *slab, inserted.node.index);
        index.complete_host_fill(inserted.node);
        c.path.push_back(inserted.node);
        parent = inserted.node;
    }
    if (tap_blocks != 0) {
        auto tap_image = index.reserve_host_image(false, kAny);
        require(tap_image.has_value(), "a tap image fits");
        const std::vector<std::uint32_t> tap_slabs = tap_image->slabs;
        const PublishResult tap = index.publish_host_snapshot(c.path[tap_blocks - 1], tap_blocks * kBlockTokens, {}, std::nullopt,
                                                              std::move(*tap_image), SnapshotKind::Tap);
        require(tap.created, "tap published");
        for (std::size_t k = 0; k < tap_slabs.size(); ++k) {
            fill(backend, tap_slabs[k], 1000U + tap.snapshot.index * 8U + static_cast<std::uint32_t>(k));
        }
        c.tap = tap.snapshot;
    }
    auto image = index.reserve_host_image(false, kAny);
    require(image.has_value(), "an endpoint image fits");
    const std::vector<std::uint32_t> slabs = image->slabs;
    const PublishResult result = index.publish_host_snapshot(c.path.back(), blocks * kBlockTokens, {}, std::nullopt,
                                                             std::move(*image), SnapshotKind::Endpoint);
    require(result.created, "endpoint published");
    for (std::size_t k = 0; k < slabs.size(); ++k) {
        fill(backend, slabs[k], 1000U + result.snapshot.index * 8U + static_cast<std::uint32_t>(k));
    }
    c.endpoint = result.snapshot;
    index.release_path(c.path);
    (void)index.evict_backed_device_blocks(1000); // only the Host (and later the SSD) hold them
    index.check_invariants();
    return c;
}

void settle(SsdTier& tier, PrefixCacheIndex& index) {
    const auto stop = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (tier.busy() && std::chrono::steady_clock::now() < stop) {
        (void)tier.poll(index);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    require(!tier.busy(), "the transfers land");
    index.check_invariants();
}

// FP32 words like a recurrent state's: random signs and mantissas, exponents within a few binades.
void fill_state(std::byte* p, std::size_t bytes, std::uint32_t seed) {
    std::mt19937 rng(seed);
    for (std::size_t i = 0; i < bytes; i += 4) {
        const std::uint32_t word = (rng() & 0x807FFFFFU) | ((118U + rng() % 9U) << 23U);
        std::memcpy(p + i, &word, 4);
    }
}

// The image codec (fp32_row_codec): exact for every bit pattern, smaller on state-like words, raw where
// nothing shrinks, and a damaged payload is refused.
void test_codec() {
    constexpr std::size_t kBytes = 64 * 1024;
    std::vector<std::byte> in(kBytes), payload(codec_payload_bound(kBytes)), out(kBytes);
    const auto round_trip = [&](const char* what) {
        const std::size_t size = encode_slab(in.data(), kBytes, payload.data());
        require(size <= codec_payload_bound(kBytes) && payload_size(payload.data()) == size, std::string(what) + ": payload size");
        require(decode_slab(payload.data(), size, out.data(), kBytes) && out == in, std::string(what) + ": round trip");
        return size;
    };
    fill_state(in.data(), kBytes, 7);
    const std::size_t state = round_trip("state-like words");
    require(state < kBytes * 92 / 100, "state-like words shrink by more than 8 % (" + std::to_string(state) + ")");
    // Outliers in one row (escapes), the 14/15 escape boundary and special values in another.
    const std::uint32_t specials[] = {0x00000000U, 0x80000000U, 0x7F800000U, 0xFF800000U, 0x7FC00001U,
                                      0x00000001U, 0x807FFFFFU, 0x3F800000U};
    for (std::size_t i = 0; i < 8; ++i) { std::memcpy(in.data() + 4 * i, &specials[i], 4); }
    const std::uint32_t edge14 = (126U - 14U) << 23U, edge15 = (126U - 15U) << 23U;
    std::memcpy(in.data() + 512, &edge14, 4);
    std::memcpy(in.data() + 516, &edge15, 4);
    (void)round_trip("special values and escapes");
    std::fill(in.begin(), in.end(), std::byte{0});
    require(round_trip("zeros") < kBytes, "zeros shrink");
    std::mt19937 rng(9);
    for (std::byte& b : in) { b = static_cast<std::byte>(rng()); }
    require(round_trip("random bytes") == 4U + kBytes, "an incompressible slab is stored raw");
    // RX-598: a slab whose rows shrink it is packed even when a worst-case row would not fit after it: a single
    // all-zero row (455 packed bytes against 512 raw) and a two-row slab.
    for (const std::size_t rows : {std::size_t{1}, std::size_t{2}}) {
        const std::size_t bytes = rows * kCodecRowBytes;
        std::vector<std::byte> zero(bytes, std::byte{0}), coded(codec_payload_bound(bytes)), back(bytes);
        const std::size_t coded_size = encode_slab(zero.data(), bytes, coded.data());
        require(coded_size < 4U + bytes && decode_slab(coded.data(), coded_size, back.data(), bytes) && back == zero,
                "a compressible " + std::to_string(rows) + "-row slab is not stored raw");
    }
    // DR-100: the first block's extra key is recorded even when no earlier block exists to spell the others out.
    {
        std::vector<TokenId> history(2 * kBlockTokens + 5, 7);
        std::vector<std::uint64_t> hashes, extras;
        extend_history_keys(history, hashes, extras, 0);
        require(hashes.size() == 2 && extras.empty(), "an untagged history keeps its extras empty");
        hashes.clear();
        extend_history_keys(history, hashes, extras, 9);
        require(hashes.size() == 2 && extras == std::vector<std::uint64_t>{9, 9}, "a tagged first block records its extra");
        history.resize(3 * kBlockTokens + 1, 7);
        extend_history_keys(history, hashes, extras, 9);
        require(hashes.size() == 3 && extras == std::vector<std::uint64_t>{9, 9, 9}, "a later block of the tag extends them");
    }
    // A damaged payload is refused.
    fill_state(in.data(), kBytes, 11);
    const std::size_t size = encode_slab(in.data(), kBytes, payload.data());
    require(!decode_slab(payload.data(), size - 1, out.data(), kBytes), "a truncated payload is refused");
    payload[5] = std::byte{0};
    payload[7] = std::byte{1};
    require(!decode_slab(payload.data(), size, out.data(), kBytes), "an exponent below zero was accepted");
    payload[4] = std::byte{7}; // the first row's kind
    require(!decode_slab(payload.data(), size, out.data(), kBytes), "a damaged row is refused");
}

// With INFERNIX_TEST_CODEC_DUMP naming a saved Flash-Next Host tier (--prefix-cache-file), times the codec
// on its state images (found by their header magic) and reports the ratio and the encode and decode rates,
// one thread and eight. Not a check: the numbers are for the SSD tier's design notes.
void bench_codec(const char* dump) {
    constexpr std::size_t kSlab = 860'160; // FP4-Local INT8 KV with DFlash2 (no MTP planes)
    std::FILE* file = std::fopen(dump, "rb");
    require(file != nullptr, "the codec dump opens");
    std::vector<std::byte> bytes(static_cast<std::size_t>(std::filesystem::file_size(dump)));
    require(std::fread(bytes.data(), 1, bytes.size(), file) == bytes.size(), "the codec dump reads");
    std::fclose(file);
    const std::size_t end = bytes.size() - 16;
    std::vector<std::size_t> images;
    for (std::size_t k = 1; k * kSlab <= end; ++k) {
        if (std::memcmp(bytes.data() + end - k * kSlab, "QWQ4IMG1", 8) == 0) { images.push_back(end - k * kSlab); }
    }
    require(!images.empty(), "the dump holds state images");
    // The SSD copy keeps the image up to its DFlash2 ring: 136 of its 184 slabs (116.5 MB of 157.6).
    constexpr std::size_t kKept = 136;
    std::vector<const std::byte*> slabs;
    for (std::size_t i = 0; i < std::min<std::size_t>(images.size(), 4); ++i) {
        for (std::size_t k = 0; k < kKept; ++k) { slabs.push_back(bytes.data() + images[i] + k * kSlab); }
    }
    std::vector<std::byte> stream(slabs.size() * codec_payload_bound(kSlab));
    std::vector<std::size_t> offsets(slabs.size() + 1, 0);
    auto start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < slabs.size(); ++i) {
        offsets[i + 1] = offsets[i] + encode_slab(slabs[i], kSlab, stream.data() + offsets[i]);
    }
    const double encode = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const double raw    = static_cast<double>(slabs.size() * kSlab);
    std::vector<std::byte> out(slabs.size() * kSlab);
    const auto decode = [&](unsigned threads) {
        const auto begin = std::chrono::steady_clock::now();
        std::vector<std::thread> pool;
        std::atomic<bool> ok{true};
        for (unsigned t = 0; t < threads; ++t) {
            pool.emplace_back([&, t] {
                for (std::size_t i = slabs.size() * t / threads; i < slabs.size() * (t + 1) / threads; ++i) {
                    if (!decode_slab(stream.data() + offsets[i], offsets[i + 1] - offsets[i], out.data() + i * kSlab, kSlab)) {
                        ok = false;
                    }
                }
            });
        }
        for (std::thread& thread : pool) { thread.join(); }
        require(ok.load(), "the dump's payloads decode");
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    };
    const double one = decode(1), eight = decode(8);
    for (std::size_t i = 0; i < slabs.size(); ++i) {
        require(std::memcmp(out.data() + i * kSlab, slabs[i], kSlab) == 0, "the dump's slabs decode exactly");
    }
    std::cout << "codec on " << images.size() << " dumped images (" << slabs.size() / kKept << " timed, the kept "
              << kKept << " slabs each): " << 100.0 * (1.0 - static_cast<double>(offsets.back()) / raw)
              << " % smaller; encode " << raw / encode / 1e9 << " GB/s (one thread); decode " << raw / one / 1e9
              << " GB/s (one), " << raw / eight / 1e9 << " GB/s (eight)\n";
}

// The codec with a partial SSD copy (Qwen4 leaves out its DFlash2 ring): 16 of 17 image slabs are
// packed into 15, and a promotion decodes them and zero-fills the 17th.
void test_packed_partial(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    Backend backend;
    PrefixIndexConfig c = config(17);
    c.ssd_image_slabs   = 16;
    PrefixCacheIndex index(c, backend);
    SsdTier tier(directory, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab); }, 0, true);
    const Conversation a = publish(index, backend, 77, 2);
    const SnapshotView view = index.snapshot(a.endpoint);
    std::vector<std::byte> copy;
    for (std::size_t k = 0; k < view.host_slabs.size(); ++k) {
        fill_state(backend.slab(view.host_slabs[k]), kSlabBytes, 500U + static_cast<std::uint32_t>(k));
        copy.insert(copy.end(), backend.slab(view.host_slabs[k]), backend.slab(view.host_slabs[k]) + kSlabBytes);
    }
    for (int i = 0; i < 20 && tier.counters().image_writes == 0; ++i) {
        (void)tier.poll(index);
        settle(tier, index);
    }
    require(tier.counters().image_writes == 1 && tier.counters().packed_images == 1 &&
                tier.counters().packed_saved_bytes == kSlabBytes,
            "a partial image was written packed, one SSD slab smaller (" + std::to_string(tier.counters().image_writes) +
                " writes, " + std::to_string(tier.counters().packed_images) + " packed)");
    auto image = index.reserve_host_image(false, kAny);
    require(image.has_value(), "a second image displaces the first to the SSD");
    for (const std::uint32_t slab : image->slabs) { std::memset(backend.slab(slab), 0xAB, kSlabBytes); }
    index.release_host_image(std::move(*image));
    require(index.snapshot(a.endpoint).host == CopyState::Absent, "the image is SSD-only");
    require(tier.promote(index, a.endpoint) == SsdTier::Promotion::Pending, "a packed partial promotion starts");
    settle(tier, index);
    const SnapshotView back = index.snapshot(a.endpoint);
    require(back.host == CopyState::Resident, "it landed");
    for (std::size_t k = 0; k < 16; ++k) {
        require(std::memcmp(backend.slab(back.host_slabs[k]), copy.data() + k * kSlabBytes, kSlabBytes) == 0,
                "a kept slab decodes to its bytes");
    }
    const std::byte* omitted = backend.slab(back.host_slabs[16]);
    require(std::all_of(omitted, omitted + kSlabBytes, [](std::byte b) { return b == std::byte{0}; }),
            "the omitted slab holds zeros");
    tier.drain(index);
    index.check_invariants();
}

// The prefix cache file's binding for this test's Host tier and kept SSD tier.
PersistBinding test_binding(Backend& backend, SsdTier& tier, std::uint32_t image_slabs) {
    PersistBinding binding;
    binding.magic       = {'T', 'E', 'S', 'T', 'P', 'C', '0', '1'};
    binding.geometry    = {std::byte{1}, std::byte{2}, std::byte{3}};
    binding.slab_bytes  = kSlabBytes;
    binding.image_slabs = image_slabs;
    binding.host_slabs  = kHostSlabs;
    binding.slab        = [&backend](std::uint32_t id) { return backend.slab(id); };
    binding.ssd         = &tier;
    return binding;
}

// The only snapshot a restored index holds.
SnapshotRef only_snapshot(const PrefixCacheIndex& index) {
    std::vector<NodeRef> nodes;
    std::vector<SnapshotRef> snapshots;
    index.collect_persistable(nodes, snapshots, true);
    require(snapshots.size() == 1, "the restored index holds one snapshot (" + std::to_string(snapshots.size()) + ")");
    return snapshots.front();
}

// The SSD tier across a restart (§5.5, candidates YK-02): a snapshot only on the SSD is saved by reference
// in the prefix cache file, a restart reopens the kept file and takes it back without reading it, and its
// first promotion reads exactly the bytes the Host slabs held. A slab overwritten after the save (a crash
// after it) fails that promotion: the entry goes and nothing of it is used.
// RX-313: a kept SSD file is named by its prefix-cache file, on Windows whatever the capitals its path is written with; one that is there
// under the path as it was written stays in use.
void test_kept_name(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    const std::filesystem::path upper = directory / "Chats.Cache", lower = directory / "chats.cache";
    require(kept_ssd_file(directory, upper) != kept_ssd_file(directory, directory / "other.cache"), "two prefix-cache files share a kept file");
#ifdef _WIN32
    const std::filesystem::path file = kept_ssd_file(directory, lower);
    require(kept_ssd_file(directory, upper) == file, "a path in other capitals names another kept file");
    // The name that an earlier version gave: the hash of the path as it was written.
    const std::string written = std::filesystem::absolute(upper).generic_string();
    char hex[17]{};
    std::snprintf(hex, sizeof(hex), "%016llx",
                  static_cast<unsigned long long>(content_hash(reinterpret_cast<const std::byte*>(written.data()), written.size())));
    std::string name = file.filename().string();
    name.replace(name.size() - 4 - 16, 16, hex);
    std::ofstream(directory / name) << "kept";
    require(kept_ssd_file(directory, upper) == directory / name && kept_ssd_file(directory, lower) == file, "a kept file under the written path was left behind");
    std::ofstream(file) << "kept";
    require(kept_ssd_file(directory, upper) == file, "the common name does not win once it is there");
#else
    require(kept_ssd_file(directory, upper) != kept_ssd_file(directory, lower), "two files of a system that tells capitals apart share a kept file");
#endif
}

void test_kept_restart(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    const std::filesystem::path kept = directory / "kept.bin";
    const std::filesystem::path file = directory / "cache.bin";
    const PrefixIndexConfig c        = config(17);
    std::vector<std::byte> image;
    std::uint32_t frontier = 0;
    {
        Backend backend;
        PrefixCacheIndex index(c, backend);
        SsdTier tier(directory, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab); }, 0, false, kept);
        require(tier.kept() && !tier.kept_content(), "a new kept file holds no previous run");
        const Conversation a = publish(index, backend, 91, 2);
        const SnapshotView view = index.snapshot(a.endpoint);
        for (const std::uint32_t slab : view.host_slabs) {
            image.insert(image.end(), backend.slab(slab), backend.slab(slab) + kSlabBytes);
        }
        frontier = view.frontier;
        for (int i = 0; i < 20 && tier.counters().image_writes == 0; ++i) {
            (void)tier.poll(index);
            settle(tier, index);
        }
        require(tier.counters().image_writes == 1, "the endpoint was written back");
        auto displacing = index.reserve_host_image(false, kAny);
        require(displacing.has_value(), "a second image displaces the first to the SSD");
        index.release_host_image(std::move(*displacing));
        require(index.snapshot(a.endpoint).host == CopyState::Absent, "the endpoint is SSD-only");
        tier.drain(index);
        const PersistResult saved = save_prefix_cache(index, test_binding(backend, tier, c.image_slabs), file, "fp", {});
        require(saved.ok && saved.snapshots == 1 && saved.ssd_snapshots == 1,
                "the SSD-only snapshot is saved by reference (" + saved.message + ")");
    }
    std::uint32_t first_ssd_slab = kNoId;
    {
        Backend backend;
        PrefixCacheIndex index(c, backend);
        SsdTier tier(directory, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab); }, 0, false, kept);
        require(tier.kept_content(), "the restart finds the previous run's SSD file");
        const PersistResult loaded = load_prefix_cache(index, test_binding(backend, tier, c.image_slabs), file, "fp", {});
        require(loaded.ok && loaded.snapshots == 1 && loaded.ssd_snapshots == 1 && loaded.ssd_message.empty(),
                "the SSD-only snapshot comes back (" + loaded.message + loaded.ssd_message + ")");
        index.check_invariants();
        const SnapshotRef snapshot = only_snapshot(index);
        require(index.snapshot(snapshot).frontier == frontier && index.snapshot(snapshot).host == CopyState::Absent &&
                    index.snapshot(snapshot).ssd == CopyState::Resident,
                "it is SSD-only at its frontier");
        first_ssd_slab = index.snapshot(snapshot).ssd_slabs[0];
        require(tier.promote(index, snapshot) == SsdTier::Promotion::Pending, "its promotion starts");
        settle(tier, index);
        const SnapshotView back = index.snapshot(snapshot);
        require(back.host == CopyState::Resident && tier.counters().kept_slab_mismatches == 0, "it landed, checked");
        for (std::size_t k = 0; k < back.host_slabs.size(); ++k) {
            require(std::memcmp(backend.slab(back.host_slabs[k]), image.data() + k * kSlabBytes, kSlabBytes) == 0,
                    "a promoted slab holds the bytes saved before the restart");
        }
        tier.drain(index);
    }
    {
        // Another process wrote over the slab after the save.
        std::fstream damage(kept, std::ios::in | std::ios::out | std::ios::binary);
        damage.seekp(static_cast<std::streamoff>(first_ssd_slab) * static_cast<std::streamoff>(kSlabBytes));
        const std::vector<char> junk(4096, 'x');
        damage.write(junk.data(), static_cast<std::streamsize>(junk.size()));
    }
    {
        Backend backend;
        PrefixCacheIndex index(c, backend);
        SsdTier tier(directory, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab); }, 0, false, kept);
        const PersistResult loaded = load_prefix_cache(index, test_binding(backend, tier, c.image_slabs), file, "fp", {});
        require(loaded.ok && loaded.ssd_snapshots == 1, "the file still names the slab");
        const SnapshotRef snapshot = only_snapshot(index);
        require(tier.promote(index, snapshot) == SsdTier::Promotion::Pending, "its promotion starts");
        settle(tier, index);
        require(tier.counters().kept_slab_mismatches == 1 && tier.counters().read_failures == 1,
                "the changed slab fails the promotion");
        require(!index.valid(snapshot), "the snapshot whose bytes changed is gone");
        index.check_invariants();
    }
}

// A source quoted for promotion after a failed read dropped its entry (§5.7, §9.4). A tap and an endpoint on one
// path are saved SSD-only; the endpoint's slab then changes on the drive. The endpoint's promotion starts and
// its read fails; the next quote applies that failure first (as prefix_select's candidates, chosen before, do),
// so the source it names is already gone: the entry or the tap that rode on its path. That is a clean miss
// (Unavailable, the request goes on with a shallower source or none), never a logic error.
void test_stale_promotion_quote(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    const std::filesystem::path kept = directory / "kept.bin";
    const std::filesystem::path file = directory / "cache.bin";
    const PrefixIndexConfig c        = config(4);
    std::uint32_t damaged_slab       = kNoId;
    std::vector<TokenId> prompt;
    {
        Backend backend;
        PrefixCacheIndex index(c, backend);
        SsdTier tier(directory, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab); }, 0, false, kept);
        const Conversation a = publish(index, backend, 93, 2, 1);
        prompt               = a.tokens;
        prompt.push_back(7); // a prompt that continues the conversation: both snapshots lie below it
        std::vector<HostImageReservation> reservations;
        for (;;) {
            (void)tier.poll(index);
            settle(tier, index);
            auto image = index.reserve_host_image(false, kAny);
            if (!image) { break; }
            reservations.push_back(std::move(*image));
        }
        for (HostImageReservation& reservation : reservations) { index.release_host_image(std::move(reservation)); }
        require(index.snapshot(a.endpoint).host == CopyState::Absent && index.snapshot(a.tap).host == CopyState::Absent &&
                    index.snapshot(a.endpoint).ssd == CopyState::Resident && index.snapshot(a.tap).ssd == CopyState::Resident,
                "the tap and the endpoint are SSD-only");
        damaged_slab = index.snapshot(a.endpoint).ssd_slabs[0];
        tier.drain(index);
        const PersistResult saved = save_prefix_cache(index, test_binding(backend, tier, c.image_slabs), file, "fp", {});
        require(saved.ok && saved.ssd_snapshots == 2, "both are saved by reference (" + saved.message + ")");
    }
    {
        std::fstream damage(kept, std::ios::in | std::ios::out | std::ios::binary);
        damage.seekp(static_cast<std::streamoff>(damaged_slab) * static_cast<std::streamoff>(kSlabBytes));
        const std::vector<char> junk(4096, 'x');
        damage.write(junk.data(), static_cast<std::streamsize>(junk.size()));
        require(static_cast<bool>(damage), "the slab is changed for the test");
    }
    for (const int variant : {0, 1, 2}) {
        const bool dependent = variant == 1;
        Backend backend;
        PrefixCacheIndex index(c, backend);
        SsdTier tier(directory, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab); }, 0, false, kept);
        const PersistResult loaded = load_prefix_cache(index, test_binding(backend, tier, c.image_slabs), file, "fp", {});
        require(loaded.ok && loaded.ssd_snapshots == 2, "both come back (" + loaded.message + loaded.ssd_message + ")");
        std::vector<NodeRef> nodes;
        std::vector<SnapshotRef> snapshots;
        index.collect_persistable(nodes, snapshots, true);
        require(snapshots.size() == 2, "the restored index holds both");
        SnapshotRef endpoint = snapshots[0], tap = snapshots[1];
        if (index.snapshot(endpoint).kind != SnapshotKind::Endpoint) { std::swap(endpoint, tap); }
        require(index.snapshot(endpoint).kind == SnapshotKind::Endpoint && index.snapshot(tap).kind == SnapshotKind::Tap,
                "an endpoint and a tap");
        require(index.snapshot(endpoint).host == CopyState::Absent && index.snapshot(tap).host == CopyState::Absent,
                "both are SSD-only");
        if (variant == 2) {
            // The families' walk (Qwen4 prefix_select): the match is made first; another request's promotion of the
            // endpoint is in flight and its read fails while no one polls. The endpoint is the first candidate, so
            // its quote applies the failure, which drops the tap the walk reaches next: it reads the snapshot's
            // kind before quoting it, so it must not reach a dropped candidate.
            const std::vector<std::uint64_t> hashes = block_lookup_hashes(prompt, {});
            MatchResult match = index.match(prompt, hashes, {}, static_cast<std::uint32_t>(prompt.size()));
            require(match.candidates.size() == 2 && match.candidates[0].ssd_bytes != 0 && match.candidates[1].ssd_bytes != 0,
                    "the match offers both SSD-only sources");
            const AdmissionChoice choice = index.choose(match, static_cast<std::uint32_t>(prompt.size()));
            const std::vector<std::size_t> order = source_order(match, choice.candidate, false);
            require(order.size() == 2 && match.candidates[order.front()].snapshot == endpoint,
                    "the endpoint is tried first");
            require(tier.promote(index, endpoint) == SsdTier::Promotion::Pending, "another request promotes the endpoint");
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            bool waiting = false;
            std::optional<SnapshotRef> chosen;
            try {
                chosen = first_live_source(
                    index, match, order,
                    [&](const MatchCandidate& candidate) -> std::optional<SnapshotRef> {
                        (void)index.snapshot(candidate.snapshot).kind;
                        const SsdTier::Promotion promotion = tier.promote(index, candidate.snapshot);
                        if (promotion == SsdTier::Promotion::Pending) {
                            waiting = true;
                            return std::nullopt;
                        }
                        if (promotion == SsdTier::Promotion::Unavailable) { return std::nullopt; }
                        return candidate.snapshot;
                    },
                    [&] { return waiting; });
            } catch (const std::exception& error) {
                throw std::runtime_error(std::string("the walk reaches a dropped candidate: ") + error.what());
            }
            require(!chosen && !waiting, "no source: the request goes on as a miss");
            require(erase_dropped_candidates(index, match) && match.candidates.empty(), "the dropped candidates are erased");
            require(!erase_dropped_candidates(index, match), "nothing more to erase");
            require(tier.counters().read_failures == 1 && !tier.busy(), "one failed read, nothing left in flight");
            index.check_invariants();
            tier.drain(index);
            continue;
        }
        require(tier.promote(index, endpoint) == SsdTier::Promotion::Pending, "the endpoint's promotion starts");
        // Its read ends (and fails) while no one polls: only the next quote applies it.
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        const SnapshotRef quoted = dependent ? tap : endpoint;
        SsdTier::Promotion promotion = SsdTier::Promotion::Pending;
        try {
            promotion = tier.promote(index, quoted);
        } catch (const std::exception& error) {
            throw std::runtime_error(std::string("a quote after a failed read throws: ") + error.what());
        }
        require(promotion == SsdTier::Promotion::Unavailable, "the dropped source is a miss");
        require(tier.counters().kept_slab_mismatches == 1 && tier.counters().read_failures == 1,
                "the changed slab failed the promotion");
        require(!index.valid(endpoint) && !index.valid(tap), "the endpoint and the tap on its path are gone");
        require(!tier.promoting() && !tier.busy(), "nothing is left in flight");
        index.check_invariants();
        tier.drain(index);
    }
}

// A promotion that finds no Host room while a write-back is in flight waits for it (§5.7: the write pins
// its entries until it lands, then they are clean and yield without loss; a restart's restored Host
// entries are in that state): promote says Pending and counts the wait, poll reports the write's landing,
// and quoting again at each landing ends with the source Ready and its bytes. False when the write landed
// before the quote (the promotion then simply started), so the caller tries again.
bool room_wait_once(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    Backend backend;
    PrefixCacheIndex index(config(17), backend);
    SsdTier tier(directory, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab); });
    // a: 2 blocks + a 17-slab image, written back, then displaced to the SSD (its blocks stay, clean).
    const Conversation a = publish(index, backend, 61, 2);
    for (int i = 0; i < 20 && tier.counters().image_writes == 0; ++i) {
        (void)tier.poll(index);
        settle(tier, index);
    }
    require(tier.counters().image_writes == 1, "the first endpoint was written back");
    auto displacing = index.reserve_host_image(false, kAny);
    require(displacing.has_value(), "a second image displaces the first to the SSD");
    index.release_host_image(std::move(*displacing));
    require(index.snapshot(a.endpoint).host == CopyState::Absent, "the first endpoint is SSD-only");
    // b: 19 Host-only slabs; its write-back starts (lossless room 13 < 24) and pins them. 11 slabs are
    // free, a's image needs 17, and nothing else may yield: no room until b's write lands.
    const Conversation b = publish(index, backend, 62, 2);
    for (int i = 0; i < 20 && !tier.busy(); ++i) { (void)tier.poll(index); }
    require(tier.busy(), "the second conversation's write-back is in flight");
    const SsdTier::Promotion first = tier.promote(index, a.endpoint);
    if (tier.counters().promotions_waiting_for_room == 0) {
        settle(tier, index);
        tier.drain(index);
        return false;
    }
    require(first == SsdTier::Promotion::Pending, "no room while a write-back is in flight: the promotion waits");
    bool ready = false;
    for (int quote = 0; quote < 50 && !ready; ++quote) {
        bool landed     = false;
        const auto stop = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (!landed && std::chrono::steady_clock::now() < stop) {
            landed = tier.poll(index);
            if (!landed) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        }
        require(landed, "poll reports the landing the waiting promotion needs");
        const SsdTier::Promotion again = tier.promote(index, a.endpoint);
        require(again != SsdTier::Promotion::Unavailable, "a waiting promotion is not given up once room comes");
        ready = again == SsdTier::Promotion::Ready;
    }
    require(ready, "the waiting promotion lands");
    require(tier.counters().promotions == 1, "one promotion landed");
    const SnapshotView image = index.snapshot(a.endpoint);
    for (std::size_t k = 0; k < image.host_slabs.size(); ++k) {
        require(holds(backend, image.host_slabs[k], 1000U + a.endpoint.index * 8U + static_cast<std::uint32_t>(k)),
                "the promoted image holds its bytes");
    }
    require(index.snapshot(b.endpoint).ssd == CopyState::Resident, "b's write-back landed");
    tier.drain(index);
    index.check_invariants();
    return true;
}

void test_room_wait(const std::filesystem::path& directory) {
    for (int attempt = 0; attempt < 5; ++attempt) {
        if (room_wait_once(directory / std::to_string(attempt))) { return; }
    }
    require(false, "no promotion met a write-back in flight in 5 attempts (each write landed before the quote)");
}

// The tier with the codec: state-like images are written packed (fewer SSD bytes) and read back exactly;
// incompressible ones (the main test's pattern) still go raw through the same pipeline.
void test_packed_tier(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    Backend backend;
    PrefixCacheIndex index(config(9), backend); // nine 64 KiB slabs: a packed image saves one
    SsdTier tier(directory, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab); }, 0, true);
    std::vector<std::vector<std::byte>> images;
    std::vector<Conversation> conversations;
    for (std::uint32_t seed = 1; seed <= 2; ++seed) {
        conversations.push_back(publish(index, backend, 40 + seed, 2 + seed));
        const SnapshotView view = index.snapshot(conversations.back().endpoint);
        std::vector<std::byte> copy;
        for (std::size_t k = 0; k < view.host_slabs.size(); ++k) {
            fill_state(backend.slab(view.host_slabs[k]), kSlabBytes, 100U * seed + static_cast<std::uint32_t>(k));
            copy.insert(copy.end(), backend.slab(view.host_slabs[k]), backend.slab(view.host_slabs[k]) + kSlabBytes);
        }
        images.push_back(std::move(copy));
        (void)tier.poll(index);
        settle(tier, index);
    }
    std::vector<HostImageReservation> reservations;
    for (;;) {
        (void)tier.poll(index);
        settle(tier, index);
        auto image = index.reserve_host_image(false, kAny);
        if (!image) { break; }
        for (const std::uint32_t slab : image->slabs) { std::memset(backend.slab(slab), 0, kSlabBytes); }
        reservations.push_back(std::move(*image));
    }
    require(tier.counters().image_writes == 2 && tier.counters().packed_images == 2 &&
                tier.counters().packed_saved_bytes == 2 * kSlabBytes,
            "both state-like images were written packed, one SSD slab smaller each");
    for (HostImageReservation& reservation : reservations) { index.release_host_image(std::move(reservation)); }
    for (std::size_t c = 0; c < conversations.size(); ++c) {
        require(tier.promote(index, conversations[c].endpoint) == SsdTier::Promotion::Pending, "a packed promotion starts");
        settle(tier, index);
        require(tier.promote(index, conversations[c].endpoint) == SsdTier::Promotion::Ready, "it landed");
        const SnapshotView view = index.snapshot(conversations[c].endpoint);
        for (std::size_t k = 0; k < view.host_slabs.size(); ++k) {
            require(std::memcmp(backend.slab(view.host_slabs[k]), images[c].data() + k * kSlabBytes, kSlabBytes) == 0,
                    "a packed image decodes to its bytes");
        }
    }
    tier.drain(index);
    index.check_invariants();
}

// RX-421: a packed image counts as packed (and its saved bytes) only once its write completes. A write the file
// refuses at submission and one whose completion fails, both after the image was packed, count neither; the
// successful compressed image beside them counts one slab saved. Every image here packs, so the packed counters
// must equal the image-write counters whatever the retries.
void test_packed_write_failures(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    Backend backend;
    PrefixCacheIndex index(config(9), backend);
    SsdTier tier(directory, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab); }, 0, true);
    const auto offer = [&](std::uint32_t seed, std::uint32_t refused, std::uint32_t failed) {
        const Conversation conversation = publish(index, backend, 240 + seed, 2 + seed);
        const SnapshotView view         = index.snapshot(conversation.endpoint);
        for (std::size_t k = 0; k < view.host_slabs.size(); ++k) {
            fill_state(backend.slab(view.host_slabs[k]), kSlabBytes, 700U * seed + static_cast<std::uint32_t>(k));
        }
        infernix::runtime::prefix_cache::testing::fail_ssd_writes(refused, failed);
        (void)tier.poll(index);
        settle(tier, index);
        infernix::runtime::prefix_cache::testing::fail_ssd_writes(0, 0);
    };
    const auto consistent = [&](const char* what) {
        const SsdTier::Counters counters = tier.counters();
        require(counters.packed_images == counters.image_writes &&
                    counters.packed_saved_bytes == counters.image_writes * kSlabBytes,
                std::string(what) + ": the packed counters follow the completed image writes (" +
                    std::to_string(counters.image_writes) + " written, " + std::to_string(counters.packed_images) +
                    " packed, " + std::to_string(counters.packed_saved_bytes) + " bytes saved)");
    };
    offer(1, 1, 0);
    require(tier.counters().write_failures >= 1, "a refused submission is a failed write");
    consistent("a refused submission");
    offer(2, 0, 1);
    require(tier.counters().write_failures >= 2, "a failed completion is a failed write");
    consistent("a failed completion");
    offer(3, 0, 0);
    consistent("a successful write");
    require(tier.counters().image_writes >= 1, "the compressed image control was written");
    tier.drain(index);
    index.check_invariants();
}

// QW-02: the codec's posts refused (testing::refuse_ssd_codec_posts). A packed image whose encode cannot be posted is
// written raw (one SSD slab more, nothing lost), and a promotion whose slab zeroing cannot be posted lands with the
// landing filling them: both images read back as their bytes, and the index stays consistent.
void test_refused_codec_posts(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    Backend backend;
    PrefixCacheIndex index(config(9), backend);
    SsdTier tier(directory, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab); }, 0, true);
    std::vector<std::vector<std::byte>> images;
    std::vector<Conversation> conversations;
    for (std::uint32_t seed = 1; seed <= 2; ++seed) {
        conversations.push_back(publish(index, backend, 140 + seed, 2 + seed));
        const SnapshotView view = index.snapshot(conversations.back().endpoint);
        std::vector<std::byte> copy;
        for (std::size_t k = 0; k < view.host_slabs.size(); ++k) {
            fill_state(backend.slab(view.host_slabs[k]), kSlabBytes, 300U * seed + static_cast<std::uint32_t>(k));
            copy.insert(copy.end(), backend.slab(view.host_slabs[k]), backend.slab(view.host_slabs[k]) + kSlabBytes);
        }
        images.push_back(std::move(copy));
        infernix::runtime::prefix_cache::testing::refuse_ssd_codec_posts(seed == 1 ? 1 : 0); // the first encode only
        (void)tier.poll(index);
        settle(tier, index);
    }
    infernix::runtime::prefix_cache::testing::refuse_ssd_codec_posts(0);
    std::vector<HostImageReservation> reservations;
    for (;;) {
        (void)tier.poll(index);
        settle(tier, index);
        auto image = index.reserve_host_image(false, kAny);
        if (!image) { break; }
        for (const std::uint32_t slab : image->slabs) { std::memset(backend.slab(slab), 0, kSlabBytes); }
        reservations.push_back(std::move(*image));
    }
    require(tier.counters().image_writes == 2 && tier.counters().packed_images == 1,
            "the image whose encode was refused was written raw, the other packed (" +
                std::to_string(tier.counters().packed_images) + " packed)");
    for (HostImageReservation& reservation : reservations) { index.release_host_image(std::move(reservation)); }
    for (std::size_t c = 0; c < conversations.size(); ++c) {
        // Every post of the promotion refused: its slab zeroing (where the image leaves slabs out) and its decode.
        infernix::runtime::prefix_cache::testing::refuse_ssd_codec_posts(8);
        const SsdTier::Promotion started = tier.promote(index, conversations[c].endpoint);
        infernix::runtime::prefix_cache::testing::refuse_ssd_codec_posts(0);
        if (started == SsdTier::Promotion::Pending) {
            settle(tier, index);
            require(tier.promote(index, conversations[c].endpoint) == SsdTier::Promotion::Ready,
                    "a promotion whose codec posts were refused lands");
        } else {
            require(started == SsdTier::Promotion::Ready, "a promotion with its posts refused starts or lands");
        }
        const SnapshotView view = index.snapshot(conversations[c].endpoint);
        for (std::size_t k = 0; k < view.host_slabs.size(); ++k) {
            require(std::memcmp(backend.slab(view.host_slabs[k]), images[c].data() + k * kSlabBytes, kSlabBytes) == 0,
                    "an image read back with its codec posts refused holds its bytes");
        }
        index.check_invariants();
    }
    tier.drain(index);
    index.check_invariants();
}

// The write budget (--ssd-context-gib-per-hour): an hour's bytes, refilled over the hour and kept across
// restarts; everything is written while it is at least half full, then only the most valuable share
// (2 x fill, by bytes) of the recent candidates, and nothing larger than what is left.
// The steady and the wall clock read the same instants in these tests, so an offset from `start` is one time on both.
SsdWriteBudget::WallClock::time_point wall_of(SsdWriteBudget::Clock::time_point t) {
    return SsdWriteBudget::WallClock::time_point{
        std::chrono::duration_cast<SsdWriteBudget::WallClock::duration>(t.time_since_epoch())};
}

SsdWriteBudget open_budget(std::uint64_t per_hour, const std::filesystem::path& state, SsdWriteBudget::Clock::time_point t) {
    return SsdWriteBudget(per_hour, state, wall_of(t), t);
}

bool budget_busy(std::uint64_t per_hour, const std::filesystem::path& state, SsdWriteBudget::Clock::time_point t) {
    try {
        SsdWriteBudget other(per_hour, state, wall_of(t), t);
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

void test_write_budget(const std::filesystem::path& directory) {
    using Clock      = SsdWriteBudget::Clock;
    const auto start = Clock::time_point{std::chrono::hours(1000)};
    std::filesystem::create_directories(directory);
    SsdWriteBudget selective = open_budget(1000, directory / "selective.txt", start);
    require(selective.available_bytes(start) == 1000, "a budget without a saved level starts full");
    // Ten candidates of 50 bytes worth 1..10, all written while the bucket is at least half full.
    for (int value = 1; value <= 10; ++value) {
        require(selective.admit(value, 50, true, start), "at least half full: every candidate is written");
        selective.charge(50);
    }
    require(selective.available_bytes(start) == 500, "charged");
    selective.charge(100); // 400 left: fill 0.4, the best 80 % by bytes of the recent candidates
    require(!selective.admit(2.0, 50, false, start), "a candidate below the best 80 % is passed over");
    require(selective.admit(3.0, 50, false, start), "one inside it is written");
    selective.charge(300); // 100 left: fill 0.1, the best 20 %
    require(!selective.admit(8.0, 50, false, start) && selective.admit(9.0, 50, false, start), "the best 20 % only");
    require(!selective.admit(100.0, 150, false, start), "nothing larger than what is left");
    // A candidate larger than an hour's bytes is written from a full bucket (it could never be written
    // otherwise) and empties it; from anything less it waits.
    SsdWriteBudget oversized = open_budget(1000, directory / "oversized.txt", start);
    require(oversized.admit(1.0, 1500, true, start), "an oversized candidate is written from a full bucket");
    oversized.charge(1500);
    require(oversized.available_bytes(start) == 0, "it takes the whole bucket");
    require(!oversized.admit(1.0, 1500, false, start + std::chrono::minutes(59)),
            "an oversized candidate waits for a full bucket");
    require(oversized.admit(1.0, 1500, false, start + std::chrono::minutes(61)), "and is written once it is full again");
    // It refills at an hour's bytes per hour, and a restart keeps the level.
    const auto state = directory / "budget.txt";
    const auto later = start + std::chrono::minutes(30);
    {
        SsdWriteBudget budget = open_budget(1000, state, start);
        budget.charge(900);
        require(budget.admit(1.0, 50, false, later) && budget.available_bytes(later) == 600, "half an hour refills half the budget");
        budget.save(wall_of(later), later);
    }
    // The next start refills over the wall time since the save (the downtime); the steady clock starts anew.
    {
        const auto restart = Clock::time_point{std::chrono::hours(3)}; // another steady epoch
        SsdWriteBudget restarted(1000, state, wall_of(later + std::chrono::minutes(15)), restart);
        require(restarted.available_bytes(restart) == 850, "a restart keeps the level and refills from when it was saved");
    }
    {
        SsdWriteBudget capped = open_budget(1000, state, later + std::chrono::hours(2));
        require(capped.available_bytes(later + std::chrono::hours(2)) == 1000, "the bucket holds at most an hour");
    }
    // A clock that was ahead when the level was saved, then set back: the level is kept, and refills from now.
    {
        const auto before = later - std::chrono::hours(5);
        SsdWriteBudget ahead = open_budget(1000, state, before);
        require(ahead.available_bytes(before) == 600, "a level saved in the future is kept as it was");
        ahead.charge(600);
        require(ahead.admit(1.0, 100, false, before + std::chrono::minutes(6)),
                "a level saved in the future refills from now, not from its saved time");
        ahead.save(wall_of(before + std::chrono::minutes(6)), before + std::chrono::minutes(6));
    }
    {
        const auto before = later - std::chrono::hours(5);
        SsdWriteBudget back = open_budget(1000, state, before + std::chrono::minutes(12));
        require(back.available_bytes(before + std::chrono::minutes(12)) == 200, "the save after a clock set back records the new time");
    }
    bool refused = false;
    try {
        SsdWriteBudget empty(0, state, wall_of(start), start);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "a budget needs a positive hourly size");
    // The level as of a time refills without an offer (RX-17: a tier blocked by its budget offers nothing).
    SsdWriteBudget idle = open_budget(3600, directory / "idle.txt", start);
    idle.charge(3600);
    require(idle.available_bytes(start + std::chrono::seconds(10)) == 10, "the level refills with time alone");
    require(idle.available_bytes(start + std::chrono::hours(3)) == 3600, "up to a full bucket");
    // A charge takes at most the level and returns what it took; a refund gives back at most a full bucket.
    SsdWriteBudget reserve = open_budget(1000, directory / "reserve.txt", start);
    require(reserve.charge(1500) == 1000 && reserve.available_bytes(start) == 0, "a charge takes at most the level");
    reserve.refund(5000);
    require(reserve.available_bytes(start) == 1000, "a refund fills at most the bucket");
    require(reserve.charge(700) == 700 && reserve.available_bytes(start) == 300, "a charge within the level");
}

// RX-420: the live bucket refills by elapsed monotonic time only. A wall clock set back or forward changes nothing
// while running; only the downtime between a save and the next start is estimated from wall time.
void test_budget_clock_corrections(const std::filesystem::path& directory) {
    using Clock = SsdWriteBudget::Clock;
    using Wall  = SsdWriteBudget::WallClock;
    std::filesystem::create_directories(directory);
    const auto start = Clock::time_point{std::chrono::hours(1000)};
    const auto state = directory / "clock.txt";
    {
        SsdWriteBudget budget = open_budget(8000, state, start);
        budget.charge(8000);
        // The wall clock is not an input of the live bucket: the same steady time after a correction of any size
        // and direction (modelled by the wall time the save is stamped with) refills the same.
        require(!budget.admit(1.0, 1000, false, start + std::chrono::seconds(1)), "an empty bucket refuses");
        require(budget.available_bytes(start) == budget.available_bytes(start + std::chrono::seconds(1)), "time that ran backward earns nothing");
        require(budget.available_bytes(start + std::chrono::minutes(30)) == 4000, "ordinary elapsed refill");
        // Time polled earlier than an earlier poll does not move the bucket's reference back, so a later poll does
        // not count the same interval twice.
        require(budget.admit(1.0, 1000, false, start + std::chrono::minutes(30)), "refilled half an hour");
        require(budget.available_bytes(start + std::chrono::minutes(10)) == 4000, "an earlier poll adds nothing");
        require(budget.admit(1.0, 1000, false, start + std::chrono::minutes(10)), "a poll at an earlier time still admits");
        require(budget.available_bytes(start + std::chrono::minutes(30)) == 4000, "and takes nothing back");
        require(budget.available_bytes(start + std::chrono::minutes(60)) == 8000, "the rest refills from the reference");
        require(budget.admit(1.0, 8000, false, start + std::chrono::minutes(60)), "a full bucket admits");
        budget.charge(8000);
        // Saving stamps wall time (any value, here far from the steady one) and changes no level.
        budget.save(Wall::time_point{std::chrono::hours(500)}, start + std::chrono::minutes(60));
        require(budget.available_bytes(start + std::chrono::minutes(66)) == 800, "6 minutes of steady time earn 800 bytes");
    }
    // Restart: downtime comes from the wall clock. A save stamped 30 minutes ago refills half; one stamped in the
    // future (clock set back since) refills nothing; one stamped long ago refills to full.
    const auto steady = Clock::time_point{std::chrono::hours(2)};
    const auto saved  = Wall::time_point{std::chrono::hours(500)};
    {
        SsdWriteBudget budget = open_budget(8000, directory / "down.txt", start);
        budget.charge(8000);
        budget.save(saved, start);
    }
    {
        SsdWriteBudget half(8000, directory / "down.txt", saved + std::chrono::minutes(30), steady);
        require(half.available_bytes(steady) == 4000, "the downtime refills at the budget's rate");
        require(half.available_bytes(steady + std::chrono::minutes(6)) == 4800, "and the live bucket goes on from the start");
    }
    {
        SsdWriteBudget back(8000, directory / "down.txt", saved - std::chrono::hours(3), steady);
        require(back.available_bytes(steady) == 0, "a wall clock set back adds no downtime credit");
    }
    {
        SsdWriteBudget forward(8000, directory / "down.txt", saved + std::chrono::hours(40), steady);
        require(forward.available_bytes(steady) == 8000, "a long downtime refills at most a full bucket");
    }
}

// RX-419: one budget owns a state file. A second owner is refused (not left to spend and overwrite its level), the
// refusal leaves the first owner's level alone, and the file is free again whichever owner ends first.
void test_budget_one_owner(const std::filesystem::path& directory) {
    using Clock = SsdWriteBudget::Clock;
    std::filesystem::create_directories(directory);
    const auto start = Clock::time_point{std::chrono::hours(1000)};
    const auto state = directory / "owner.txt";
    {
        SsdWriteBudget first = open_budget(8000, state, start);
        require(budget_busy(8000, state, start), "a second owner of the state file is refused");
        first.charge(8000);
        first.save(wall_of(start), start);
        require(budget_busy(8000, state, start), "and is still refused after the first saved");
        {
            // The same directory, another state file: not shared.
            SsdWriteBudget other = open_budget(8000, directory / "owner-other.txt", start);
            require(other.available_bytes(start) == 8000, "a distinct state file is its own budget");
        }
    }
    {
        // Released by the first owner's end: the next one starts from what it saved.
        SsdWriteBudget second = open_budget(8000, state, start);
        require(second.available_bytes(start) == 0, "the next owner sees the first one's level");
        // Exit order the other way: the later owner ends while an earlier one of another file lives.
        SsdWriteBudget third = open_budget(8000, directory / "owner-third.txt", start);
        require(budget_busy(8000, state, start), "a held file stays refused");
        third.charge(100);
    }
    require(!budget_busy(8000, state, start), "released at the end");
    require(!budget_busy(8000, state, start), "released again after a refused open");
}

// A tier blocked by its write budget writes again once the budget has refilled, with no snapshot published in
// between (RX-17: it compared the level as stored at the block, which nothing refilled, so a quiet tier with
// unwritten content never wrote). The budget's saved state starts it empty (stamped an hour ahead: a level saved in
// the future refills from the budget's construction, so the test's own setup time does not count); the rate refills
// a 128 KiB image in 0.45 s and the retry's bytes well inside the sleep. Then an image larger than the whole bucket,
// blocked just below full: written once the bucket is full (the retry threshold stops at a full bucket; the stored
// level plus the image never reached it).
void test_budget_refill_retry(const std::filesystem::path& directory) {
    const auto save_level = [](const std::filesystem::path& dir, std::uint64_t level) {
        std::filesystem::create_directories(dir);
        const auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(
                                (SsdWriteBudget::WallClock::now() + std::chrono::hours(1)).time_since_epoch())
                                .count();
        std::ofstream(dir / "infernix-ssd-write-budget.txt") << "infernix-ssd-write-budget " << level << ' ' << millis
                                                              << '\n';
    };
    {
        const auto dir = directory / "refill";
        save_level(dir, 0);
        Backend backend;
        PrefixCacheIndex index(config(), backend);
        const std::uint64_t per_hour = std::uint64_t{1} << 30; // about 0.29 MiB a second
        SsdTier tier(dir, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab); }, per_hour);
        (void)publish(index, backend, 81, 2);
        (void)publish(index, backend, 82, 3);
        (void)tier.poll(index);
        require(!tier.busy() && tier.counters().image_writes == 0, "an empty budget writes nothing");
        // RX-1157: the write the budget alone holds back is still wanted, at the time the budget has refilled, so an
        // idle Engine (nothing else to wake it) tries again then.
        const auto retry = tier.write_back_retry_at();
        const auto now   = std::chrono::steady_clock::now();
        require(retry.has_value() && *retry > now && *retry < now + std::chrono::seconds(3),
                "a budget-held write is wanted at the budget's refill time");
        std::this_thread::sleep_for(std::chrono::milliseconds(2500));
        (void)tier.poll(index);
        require(tier.busy() || tier.counters().image_writes >= 1, "the refilled budget writes at the same epoch");
        settle(tier, index);
        require(tier.counters().image_writes >= 1, "and the write lands");
        tier.drain(index);
        index.check_invariants();
    }
    {
        const auto dir = directory / "oversized";
        const std::uint64_t per_hour = 3600U * 30U; // 30 bytes a second; an image (128 KiB or more) exceeds it
        save_level(dir, per_hour - 15U); // half a second short of full
        Backend backend;
        PrefixCacheIndex index(config(), backend);
        SsdTier tier(dir, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab); }, per_hour);
        (void)publish(index, backend, 83, 2);
        (void)publish(index, backend, 84, 3);
        (void)tier.poll(index);
        if (tier.counters().image_writes == 0 && !tier.busy()) { // just below full when it was offered
            std::this_thread::sleep_for(std::chrono::milliseconds(700));
            (void)tier.poll(index);
        }
        require(tier.busy() || tier.counters().image_writes >= 1, "an image larger than the bucket is written from full");
        settle(tier, index);
        tier.drain(index);
        index.check_invariants();
    }
}

// A refused write-back is tried again without anything else waking the caller (§5.7): the candidates are
// refused while pinned (as a snapshot whose Host copies are still landing is), the tier names a near time
// for the next attempt, and once that time has come it reports the write-back due with no poll in between
// (an idle Engine waits until then) and the next poll writes.
void test_idle_retry(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    Backend backend;
    PrefixCacheIndex index(config(), backend);
    SsdTier tier(directory, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab); });
    const Conversation a = publish(index, backend, 71, 2);
    (void)tier.poll(index);
    require(!tier.write_back_retry_at().has_value() && !tier.write_back_due(), "a Host tier with room wants no write-back");
    const Conversation b = publish(index, backend, 72, 3);
    index.pin_snapshot(a.endpoint);
    index.pin_snapshot(b.endpoint);
    (void)tier.poll(index);
    require(!tier.busy() && tier.counters().image_writes == 0, "pinned candidates are refused");
    const auto retry = tier.write_back_retry_at();
    require(retry.has_value(), "a refused write-back names its next attempt");
    require(*retry - std::chrono::steady_clock::now() < std::chrono::seconds(1), "the next attempt is near");
    // Due first, then the clock: a due answer read its clock no later than this one, so it must be past the retry
    // (the other order fails when this thread loses the CPU between its clock reading and the tier's).
    const bool due_early = tier.write_back_due();
    require(!due_early || std::chrono::steady_clock::now() >= *retry, "not due before its time");
    index.unpin_snapshot(a.endpoint);
    index.unpin_snapshot(b.endpoint);
    std::this_thread::sleep_until(*retry + std::chrono::milliseconds(1));
    require(tier.write_back_due(), "due once its time has come, with no poll in between");
    (void)tier.poll(index);
    require(tier.busy(), "the retried write-back starts");
    settle(tier, index);
    require(tier.counters().image_writes >= 1, "and lands");
    // Refusals with nothing new published back off, so an idle caller is not woken ten times a second.
    index.pin_snapshot(a.endpoint);
    index.pin_snapshot(b.endpoint);
    std::chrono::steady_clock::duration longest{};
    for (int attempt = 0; attempt < 4 && tier.write_back_retry_at().has_value(); ++attempt) {
        (void)tier.poll(index);
        const auto next = tier.write_back_retry_at();
        if (!next) { break; }
        longest = std::max(longest, *next - std::chrono::steady_clock::now());
        std::this_thread::sleep_until(*next + std::chrono::milliseconds(1));
    }
    if (tier.write_back_retry_at().has_value()) {
        require(longest > std::chrono::milliseconds(150), "repeated refusals wait longer than the first");
    }
    index.unpin_snapshot(a.endpoint);
    index.unpin_snapshot(b.endpoint);
    tier.drain(index);
    index.check_invariants();
}

// A write the file refuses at once (here: Host memory that is not 4 KiB-aligned) fails like a write the
// drive fails: after three the tier stops writing, and the poll that met them returns.
void test_refused_submit(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    Backend backend;
    PrefixCacheIndex index(config(), backend);
    SsdTier tier(directory, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab) + 512; });
    const Conversation a = publish(index, backend, 81, 2);
    const Conversation b = publish(index, backend, 82, 3);
    (void)tier.poll(index); // spun forever before the failure limit was tested inside the loop
    require(!tier.busy() && tier.counters().write_failures == 3 && !tier.last_error().empty(),
            "three refused writes stop the write-back (" + std::to_string(tier.counters().write_failures) + ")");
    require(index.snapshot(a.endpoint).ssd == CopyState::Absent && index.snapshot(b.endpoint).ssd == CopyState::Absent,
            "the entries stay as they were");
    (void)tier.poll(index);
    require(tier.counters().write_failures == 3 && !tier.write_back_due(), "and nothing is tried again");
    index.check_invariants();
}

// IC-D180: a tier whose drive refused three writes in a row says so once, waits, and writes again once the drive does.
void test_write_pause_ends(const std::filesystem::path& directory) {
    namespace pc = infernix::runtime::prefix_cache;
    std::filesystem::create_directories(directory);
    Backend backend;
    PrefixCacheIndex index(config(), backend);
    SsdTier tier(directory, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab); });
    std::vector<infernix::DiagnosticLevel> lines;
    tier.set_report([&](infernix::DiagnosticLevel level, const std::string&) { lines.push_back(level); });
    pc::testing::set_ssd_write_pause(300);
    (void)publish(index, backend, 870, 2);
    (void)publish(index, backend, 871, 3);
    pc::testing::fail_ssd_writes(4, 0);
    const auto began = std::chrono::steady_clock::now();
    while (tier.counters().write_failures < 3 && std::chrono::steady_clock::now() - began < std::chrono::seconds(5)) { (void)tier.poll(index); }
    const auto writes = [&] { return tier.counters().image_writes + tier.counters().block_writes; };
    (void)tier.poll(index);
    require(tier.counters().write_failures == 3 && writes() == 0 && !tier.write_back_due(), "three refused writes did not pause the tier");
    require(tier.write_back_retry_at().has_value(), "an idle Engine is not told when the pause ends");
    require(lines == std::vector{infernix::DiagnosticLevel::Warning}, "the pause was not reported once");
    // The drive refuses once more after the pause, then takes the writes.
    while (writes() == 0 && std::chrono::steady_clock::now() - began < std::chrono::seconds(20)) {
        (void)tier.poll(index);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    pc::testing::fail_ssd_writes(0, 0);
    pc::testing::set_ssd_write_pause(0);
    settle(tier, index);
    require(tier.counters().write_failures == 4 && writes() > 0, "the tier did not write again after its pause");
    require(std::chrono::steady_clock::now() - began >= std::chrono::milliseconds(550), "a pause was cut short");
    require(lines == std::vector{infernix::DiagnosticLevel::Warning, infernix::DiagnosticLevel::Info}, "the end of the pause was not reported once");
    tier.drain(index);
    index.check_invariants();
}

// IC-D178: one slow read does not price the tier out of every later choice.
void test_read_rate() {
    using infernix::runtime::prefix_cache::blend_ssd_rate;
    require(blend_ssd_rate(0.0, 2.0e9, 7.0e9) == 7.0e9, "a first fast read is the drive's rate");
    require(blend_ssd_rate(0.0, 2.0e9, 1.0e6) > 1.5e9, "a first slow read was taken for the drive");
    require(blend_ssd_rate(7.0e9, 2.0e9, 1.0e6) > 5.0e9, "one slow read replaced the rate");
    double rate = 7.0e9;
    for (int i = 0; i < 40; ++i) { rate = blend_ssd_rate(rate, 2.0e9, 1.0e6); }
    require(rate < 0.25e9 && rate >= infernix::runtime::prefix_cache::kSsdFloorBytesPerSecond * 0.999, "a drive that stays slow is not priced as one");
    for (int i = 0; i < 12; ++i) { rate = blend_ssd_rate(rate, 2.0e9, 7.0e9); }
    require(rate > 6.0e9, "a drive that is fast again is not priced as one");
}

// DR-864: the stop counts failures in a row. Three rounds, each one refused write and then a write that lands: three
// failures in all, never two in a row, and the tier keeps writing (a total-count limit stopped it at the third
// failure, so nothing landed after it). A first conversation gives the Host tier the dirty data write-back starts at.
void test_failures_reset_by_landed_write(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    Backend backend;
    PrefixCacheIndex index(config(), backend);
    SsdTier tier(directory, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab); });
    const auto writes = [&] { return tier.counters().image_writes + tier.counters().block_writes; };
    (void)publish(index, backend, 860, 2);
    for (std::uint64_t round = 1; round <= 3; ++round) {
        (void)publish(index, backend, 860 + static_cast<std::uint32_t>(round), 3);
        const std::uint64_t before = writes();
        infernix::runtime::prefix_cache::testing::fail_ssd_writes(1, 0);
        for (int i = 0; i < 50 && tier.counters().write_failures < round; ++i) {
            (void)tier.poll(index);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        infernix::runtime::prefix_cache::testing::fail_ssd_writes(0, 0);
        require(tier.counters().write_failures == round,
                "round " + std::to_string(round) + ": one refused write (" +
                    std::to_string(tier.counters().write_failures) + " in all)");
        const auto stop = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (writes() == before && std::chrono::steady_clock::now() < stop) {
            (void)tier.poll(index);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        settle(tier, index);
        require(writes() > before, "round " + std::to_string(round) + ": a write lands after the refused one (" +
                                       std::to_string(tier.counters().write_failures) + " failures in all)");
    }
    tier.drain(index);
    index.check_invariants();
}

// A promotion whose read cannot be submitted (here a misaligned destination, which the file refuses) has read
// nothing, so the entry keeps its SSD copies (PC-03): Unavailable now, and a later promotion reads them back.
void test_refused_promotion(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    Backend backend;
    PrefixCacheIndex index(config(), backend);
    bool misaligned = false;
    SsdTier tier(directory, 64, kSlabBytes,
                 [&](std::uint32_t slab) { return backend.slab(slab) + (misaligned ? 512 : 0); });
    const Conversation a = publish(index, backend, 91, 2);
    (void)publish(index, backend, 92, 3);
    // As the main test: captures take the Host tier while the write-back keeps ahead, so a moves to the SSD.
    std::vector<HostImageReservation> reservations;
    for (;;) {
        (void)tier.poll(index);
        settle(tier, index);
        auto image = index.reserve_host_image(false, kAny);
        if (!image) { break; }
        reservations.push_back(std::move(*image));
    }
    for (HostImageReservation& reservation : reservations) { index.release_host_image(std::move(reservation)); }
    require(index.snapshot(a.endpoint).host == CopyState::Absent && index.snapshot(a.endpoint).ssd == CopyState::Resident,
            "the endpoint is on the SSD only");
    index.check_invariants();

    misaligned = true;
    require(tier.promote(index, a.endpoint) == SsdTier::Promotion::Unavailable,
            "a promotion whose read cannot be submitted is unavailable");
    require(index.valid(a.endpoint) && index.snapshot(a.endpoint).ssd == CopyState::Resident &&
                index.snapshot(a.endpoint).host == CopyState::Absent,
            "...and the entry keeps its SSD copies (nothing was read)");
    index.check_invariants();

    misaligned = false;
    require(tier.promote(index, a.endpoint) == SsdTier::Promotion::Pending, "a later promotion starts");
    bool landed     = false;
    const auto stop = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (!landed && std::chrono::steady_clock::now() < stop) {
        landed = tier.poll(index);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    require(landed && tier.promote(index, a.endpoint) == SsdTier::Promotion::Ready, "...and reads the copies back");
    const SnapshotView image = index.snapshot(a.endpoint);
    for (std::size_t k = 0; k < image.host_slabs.size(); ++k) {
        require(holds(backend, image.host_slabs[k], 1000U + a.endpoint.index * 8U + static_cast<std::uint32_t>(k)),
                "the promoted image holds its bytes");
    }
    index.check_invariants();
}

// The prefix cache file's binding for a Host tier alone; `slab` maps a slab id to its memory.
PersistBinding host_binding(std::function<std::byte*(std::uint32_t)> slab, std::uint32_t image_slabs,
                            std::uint32_t host_slabs = kHostSlabs) {
    PersistBinding binding;
    binding.magic       = {'T', 'E', 'S', 'T', 'P', 'C', '0', '1'};
    binding.geometry    = {std::byte{1}, std::byte{2}, std::byte{3}};
    binding.slab_bytes  = kSlabBytes;
    binding.image_slabs = image_slabs;
    binding.host_slabs  = host_slabs;
    binding.slab        = std::move(slab);
    return binding;
}

// The size of a prefix cache file's head (its tables, padded to 4 KiB): the 64-bit field after the magic
// and the version.
std::uint64_t head_bytes_of(const std::filesystem::path& file) {
    std::ifstream in(file, std::ios::binary);
    in.seekg(12);
    std::uint64_t bytes = 0;
    in.read(reinterpret_cast<char*>(&bytes), sizeof(bytes));
    require(static_cast<bool>(in), "the file's head size reads");
    return bytes;
}

void flip_byte(const std::filesystem::path& file, std::uint64_t offset) {
    std::fstream damage(file, std::ios::in | std::ios::out | std::ios::binary);
    damage.seekg(static_cast<std::streamoff>(offset));
    char byte = 0;
    damage.read(&byte, 1);
    byte = static_cast<char>(byte ^ 0x5A);
    damage.seekp(static_cast<std::streamoff>(offset));
    damage.write(&byte, 1);
    require(static_cast<bool>(damage), "the file is damaged for the test");
}

// The Host slabs of an image, in order.
std::vector<std::byte> image_bytes(const PrefixCacheIndex& index, SnapshotRef snapshot,
                                   const std::function<std::byte*(std::uint32_t)>& slab) {
    std::vector<std::byte> out;
    for (const std::uint32_t id : index.snapshot(snapshot).host_slabs) { out.insert(out.end(), slab(id), slab(id) + kSlabBytes); }
    return out;
}

// The prefix cache file through its unbuffered writer and reader (§5.5): the slabs go to and from the Host
// tier's own memory, here in chunks of three slabs laid out in reverse (so runs join inside a chunk and
// break between chunks), behind tables whose size is no multiple of 4 KiB; every block and image comes
// back with its bytes, and the file is whole 4 KiB blocks.
void test_file_round_trip(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    const std::filesystem::path file = directory / "cache.bin";
    const std::string fingerprint    = "a fingerprint of odd length";
    const auto chunked = [](Backend& backend) {
        return [&backend](std::uint32_t id) { return id < 30U ? backend.slab((9U - id / 3U) * 3U + id % 3U) : backend.slab(id); };
    };
    std::vector<std::byte> image_a, image_b;
    std::uint32_t frontier_a = 0;
    {
        Backend backend;
        PrefixCacheIndex index(config(), backend);
        const Conversation a = publish(index, backend, 21, 2);
        const Conversation b = publish(index, backend, 22, 3);
        // The bytes as this layout holds them: every slab in use keyed by its id.
        std::vector<NodeRef> nodes;
        std::vector<SnapshotRef> snapshots;
        index.collect_persistable(nodes, snapshots, false);
        const auto slab = chunked(backend);
        const auto write = [&](std::uint32_t id) {
            std::byte* p = slab(id);
            for (std::size_t i = 0; i < kSlabBytes; ++i) { p[i] = pattern(5000U + id, i); }
        };
        for (const NodeRef node : nodes) { write(index.node(node).host_slab); }
        for (const SnapshotRef snapshot : snapshots) {
            for (const std::uint32_t id : index.snapshot(snapshot).host_slabs) { write(id); }
        }
        image_a    = image_bytes(index, a.endpoint, slab);
        image_b    = image_bytes(index, b.endpoint, slab);
        frontier_a = index.snapshot(a.endpoint).frontier;
        const PersistResult saved = save_prefix_cache(index, host_binding(slab, 4), file, fingerprint, {});
        require(saved.ok && saved.blocks == 5 && saved.snapshots == 2, "the Host tier is saved (" + saved.message + ")");
        const std::uint64_t head = head_bytes_of(file);
        require(head % 4096 == 0 && std::filesystem::file_size(file) == head + 13 * kSlabBytes && saved.bytes == head + 13 * kSlabBytes,
                "the file is its padded tables and its 13 slabs");
        require(infernix::test::temporary_siblings(file).empty(), "the temporary file was renamed");
#ifdef _WIN32
        // A backup program holds the old file for a moment, without letting it be replaced.
        const HANDLE held = CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        require(held != INVALID_HANDLE_VALUE, "the test could not hold the file");
        std::thread release([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(700));
            CloseHandle(held);
        });
        const PersistResult waited = save_prefix_cache(index, host_binding(slab, 4), file, fingerprint, {});
        release.join();
        require(waited.ok && infernix::test::temporary_siblings(file).empty(), "a save beside a program that holds the old file is lost (" + waited.message + ")");
#endif
    }
    {
        Backend backend;
        PrefixCacheIndex index(config(), backend);
        const auto slab            = chunked(backend);
        const PersistResult loaded = load_prefix_cache(index, host_binding(slab, 4), file, fingerprint, {});
        require(loaded.ok && loaded.message.empty() && loaded.blocks == 5 && loaded.snapshots == 2,
                "everything comes back, every slab matching its hash (" + loaded.message + ")");
        index.check_invariants();
        std::vector<NodeRef> nodes;
        std::vector<SnapshotRef> snapshots;
        index.collect_persistable(nodes, snapshots, false);
        require(snapshots.size() == 2, "both snapshots are restored");
        for (const SnapshotRef snapshot : snapshots) {
            const std::vector<std::byte>& expected = index.snapshot(snapshot).frontier == frontier_a ? image_a : image_b;
            require(image_bytes(index, snapshot, slab) == expected, "a restored image holds its bytes");
        }
        // Saved again from the restored tier, the file is the same size (the same entries).
        const PersistResult again = save_prefix_cache(index, host_binding(slab, 4), file, fingerprint, {});
        require(again.ok && again.bytes == loaded.bytes, "a restored tier saves the same file size");
        Backend other;
        PrefixCacheIndex fresh(config(), other);
        const PersistResult foreign =
            load_prefix_cache(fresh, host_binding([&](std::uint32_t id) { return other.slab(id); }, 4), file, "another", {});
        require(!foreign.ok && fresh.stats().nodes == 0, "a file of another fingerprint loads nothing");
    }
}

// RX-1265: a save replaces only this family's prefix cache file (or an empty one). A model artifact's bytes, another
// family's cache and a directory at the path are left as they are and the save fails; an empty file is replaced.
void test_file_foreign_destination(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    Backend backend;
    PrefixCacheIndex index(config(), backend);
    (void)publish(index, backend, 43, 2);
    const auto slab = [&](std::uint32_t id) { return backend.slab(id); };
    const auto put  = [](const std::filesystem::path& path, const std::string& bytes) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << bytes;
    };
    const auto bytes_of = [](const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), {});
    };
    const std::string artifact = std::string("NINFER\0\3", 8) + std::string(8000, 'w'); // an Infernix v3 entry's start
    const std::string other    = std::string("NINFXXPC", 8) + std::string(4088, 'o');
    for (const auto& [name, bytes] : {std::pair{"model.infernix", artifact}, std::pair{"other-family.bin", other}}) {
        const std::filesystem::path file = directory / name;
        put(file, bytes);
        const PersistResult saved = save_prefix_cache(index, host_binding(slab, 4), file, "fp", {});
        require(!saved.ok && saved.message.find("not replaced") != std::string::npos,
                std::string(name) + ": a foreign file is not saved over (" + saved.message + ")");
        require(bytes_of(file) == bytes, std::string(name) + ": the foreign file keeps its bytes");
        require(infernix::test::temporary_siblings(file).empty(), std::string(name) + ": no temporary file is left");
    }
    const std::filesystem::path folder = directory / "folder.bin";
    std::filesystem::create_directories(folder);
    require(!save_prefix_cache(index, host_binding(slab, 4), folder, "fp", {}).ok && std::filesystem::is_directory(folder),
            "a directory at the path is not saved over");
    const std::filesystem::path empty = directory / "empty.bin";
    put(empty, "");
    const PersistResult first = save_prefix_cache(index, host_binding(slab, 4), empty, "fp", {});
    require(first.ok, "an empty file is replaced (" + first.message + ")");
    require(save_prefix_cache(index, host_binding(slab, 4), empty, "fp", {}).ok, "the family's own cache file is replaced");
    // RX-1196: a run with nothing to keep (it restored nothing, say another KV format's file, and did no work) leaves
    // the sound file in place; with no file there, it still writes one.
    const std::string sound = bytes_of(empty);
    Backend idle_backend;
    PrefixCacheIndex idle(config(), idle_backend);
    const auto idle_slab        = [&](std::uint32_t id) { return idle_backend.slab(id); };
    const PersistResult nothing = save_prefix_cache(idle, host_binding(idle_slab, 4), empty, "another fp", {});
    require(nothing.ok && bytes_of(empty) == sound, "an empty save keeps the existing file (" + nothing.message + ")");
    const std::filesystem::path fresh = directory / "fresh.bin";
    require(save_prefix_cache(idle, host_binding(idle_slab, 4), fresh, "fp", {}).ok && std::filesystem::file_size(fresh) > 0,
            "an empty save with no file there writes one");
}

// The family's own bytes (PersistBinding::extra): a load hands back what a save kept, once, and none when the file is
// another's, damaged or held none; a save refuses more than their bound.
void test_file_extra(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    const std::filesystem::path file = directory / "extra.bin";
    std::vector<std::byte> bytes(5000);
    for (std::size_t i = 0; i < bytes.size(); ++i) { bytes[i] = pattern(77, i); }
    Backend backend;
    PrefixCacheIndex index(config(), backend);
    (void)publish(index, backend, 41, 2);
    const auto slab  = [&](std::uint32_t id) { return backend.slab(id); };
    const auto write = [&](std::vector<std::byte> extra) {
        PersistBinding binding = host_binding(slab, 4);
        binding.extra          = std::move(extra);
        return save_prefix_cache(index, binding, file, "fp", {});
    };
    const auto read = [&](const char* fingerprint) {
        std::optional<std::vector<std::byte>> got;
        Backend other;
        PrefixCacheIndex fresh(config(), other);
        PersistBinding binding = host_binding([&](std::uint32_t id) { return other.slab(id); }, 4);
        binding.take_extra     = [&](std::span<const std::byte> in) { got.emplace(in.begin(), in.end()); };
        (void)load_prefix_cache(fresh, binding, file, fingerprint, {});
        return got;
    };
    require(write(bytes).ok, "a file with the family's bytes is saved");
    require(read("fp") == bytes, "the family's bytes come back as they were saved");
    require(!read("another"), "a file of another fingerprint gives no bytes");
    // A changed byte of them: the head's hash no longer matches and nothing loads.
    std::ifstream in(file, std::ios::binary);
    std::vector<char> whole((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    const auto* first = reinterpret_cast<const char*>(bytes.data());
    const auto at = std::search(whole.begin(), whole.end(), first, first + 64);
    require(at != whole.end(), "the bytes are in the head");
    flip_byte(file, static_cast<std::uint64_t>(at - whole.begin()) + 40);
    require(!read("fp"), "a file whose bytes changed gives none");
    require(write({}).ok && read("fp") && read("fp")->empty(), "a file without any gives empty bytes");
    std::vector<std::byte> oversized(kMaxExtraBytes + 1);
    const PersistResult refused = write(std::move(oversized));
    require(!refused.ok && !refused.message.empty(), "bytes past the bound are refused");

    // RX-550: a failure after the payload was read (the family refuses its bytes) is reported to the startup observer
    // as the phase's one terminal event, Failed, not as a Complete followed by another; a restore that works reports
    // Complete once.
    require(write(bytes).ok, "the file is saved again");
    const auto terminal_events = [&](bool throws) {
        std::vector<StartupStatus> terminal;
        StartupObserver observer;
        observer.callback = [&](const StartupEvent& event) {
            if (event.phase == StartupPhase::PrefixCacheLoad &&
                (event.status == StartupStatus::Complete || event.status == StartupStatus::Failed)) {
                terminal.push_back(event.status);
            }
        };
        Backend other;
        PrefixCacheIndex fresh(config(), other);
        PersistBinding binding = host_binding([&](std::uint32_t id) { return other.slab(id); }, 4);
        binding.take_extra     = [&](std::span<const std::byte>) {
            if (throws) { throw std::runtime_error("the family refuses its bytes"); }
        };
        const PersistResult loaded = load_prefix_cache(fresh, binding, file, "fp", observer);
        require(loaded.ok != throws, "the restore's result follows the family's bytes");
        return terminal;
    };
    require(terminal_events(true) == std::vector<StartupStatus>{StartupStatus::Failed},
            "a restore whose payload step failed reports Failed once, never Complete");
    require(terminal_events(false) == std::vector<StartupStatus>{StartupStatus::Complete},
            "a restore that worked reports Complete once");
}

// A Host slab whose bytes changed on the drive (§5.5): its content hash no longer matches, and the entry
// it belongs to is dropped while the rest of the file loads; damage to the tables refuses the whole file.
// A save writes beside the file under a name it creates (core/temporary_sibling.h, candidates RX-91): a file the
// user keeps at `<file>.tmp` survives a successful save, a save that fails before its file exists (the slab lookup
// throws while the tables are built) and one that fails after writing (abandoned after the last slab), and only the
// saved file is left beside it.
void test_file_sibling(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    const std::filesystem::path file     = directory / "state";
    const std::filesystem::path sentinel = directory / "state.tmp";
    const auto plant                     = [&] {
        std::ofstream out(sentinel, std::ios::binary | std::ios::trunc);
        out << "another job's file";
    };
    const auto sentinel_kept = [&] {
        std::ifstream in(sentinel, std::ios::binary);
        std::string text;
        std::getline(in, text);
        return text == "another job's file";
    };
    const auto only_ours = [&] {
        std::vector<std::string> names;
        for (const auto& entry : std::filesystem::directory_iterator(directory)) { names.push_back(entry.path().filename().string()); }
        std::sort(names.begin(), names.end());
        return names == std::vector<std::string>{"state", "state.tmp"};
    };
    Backend backend;
    PrefixCacheIndex index(config(), backend);
    const auto slab = [&](std::uint32_t id) { return backend.slab(id); };
    (void)publish(index, backend, 41, 2);
    plant();
    const PersistResult saved = save_prefix_cache(index, host_binding(slab, 4), file, "fp", {});
    require(saved.ok, "the save succeeds beside another file (" + saved.message + ")");
    require(sentinel_kept(), "a successful save leaves <file>.tmp as it was");
    require(only_ours(), "a successful save leaves no file of its own");
    const std::uintmax_t size = std::filesystem::file_size(file);

    const PersistResult failed = save_prefix_cache(
        index, host_binding([](std::uint32_t) -> std::byte* { throw std::runtime_error("slab lookup"); }, 4), file, "fp", {});
    require(!failed.ok && failed.message == "slab lookup", "a lookup that throws fails the save");
    require(sentinel_kept(), "a save that fails before its file leaves <file>.tmp as it was");
    require(only_ours() && std::filesystem::file_size(file) == size, "and the saved file as it was");

    // Abandoned once the tables look a slab up: the save then stops at its first write, after its file exists.
    bool abandon                  = false;
    const PersistResult abandoned = save_prefix_cache(index, host_binding([&](std::uint32_t id) {
                                                          abandon = true;
                                                          return backend.slab(id);
                                                      }, 4),
                                                      file, "fp", CancellationView([&] { return abandon; }));
    require(!abandoned.ok, "a save abandoned while it writes fails");
    require(sentinel_kept(), "a save that fails after writing leaves <file>.tmp as it was");
    require(only_ours() && std::filesystem::file_size(file) == size, "and removes its own file");

    // Abandoned while the flush or the close blocks (RX-312): the stop arrives after the last look at it and before
    // the rename, which is the commit point. A second conversation makes the new file differ from the saved one.
    const auto bytes_of = [&] {
        std::ifstream in(file, std::ios::binary);
        return std::vector<char>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };
    const std::vector<char> before = bytes_of();
    (void)publish(index, backend, 43, 3);
    abandon = false;
    PersistBinding late = host_binding(slab, 4);
    late.after_flush    = [&] { abandon = true; };
    const PersistResult stopped = save_prefix_cache(index, late, file, "fp", CancellationView([&] { return abandon; }));
    require(!stopped.ok && stopped.message.find("abandoned") != std::string::npos,
            "a save abandoned during its flush reports the abandonment (" + stopped.message + ")");
    require(bytes_of() == before, "and the previous file is byte-identical");
    require(only_ours() && sentinel_kept(), "and its scratch file is gone");
    Backend other;
    PrefixCacheIndex reloaded(config(), other);
    const PersistResult loaded =
        load_prefix_cache(reloaded, host_binding([&](std::uint32_t id) { return other.slab(id); }, 4), file, "fp", {});
    require(loaded.ok && loaded.blocks == 2, "the cache saved first still loads (" + loaded.message + ")");
}

// Periodic saves and the SSD tier (RX-315, RX-316). A write-back that lands adds an SSD copy the saved manifest does
// not name, with no Host write: the periodic save is due by the tier's manifest revision, and a revision committed
// is the one snapshotted before the save, so a write that landed since stays due.
void test_periodic_save_due(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    const std::filesystem::path kept = directory / "kept.bin";
    const std::filesystem::path file = directory / "cache.bin";
    const PrefixIndexConfig c        = config(17);
    Backend backend;
    PrefixCacheIndex index(c, backend);
    SsdTier tier(directory, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab); }, 0, false, kept);
    (void)publish(index, backend, 91, 2);
    constexpr std::uint64_t host_writes = 777; // the family's counter does not move below
    require(!periodic_save_due(host_writes, host_writes, &tier), "nothing is due before anything landed");
    const std::uint64_t first = tier.manifest_revision();
    const PersistResult empty = save_prefix_cache(index, test_binding(backend, tier, c.image_slabs), file, "fp", {});
    require(empty.ok && empty.ssd_snapshots == 0, "the manifest saved first names no SSD copy");
    tier.manifest_committed(first);
    for (int i = 0; i < 20 && tier.counters().image_writes == 0; ++i) {
        (void)tier.poll(index);
        settle(tier, index);
    }
    tier.drain(index);
    require(tier.counters().image_writes == 1, "the endpoint was written back");
    require(periodic_save_due(host_writes, host_writes, &tier),
            "a landed write-back makes the save due although no Host write happened");
    require(!periodic_save_due(host_writes, host_writes, nullptr), "without a kept SSD tier it does not");
    const std::uint64_t seen = tier.manifest_revision();
    require(seen != first, "the revision moved");
    // Another write lands while the save of `seen` runs: committing `seen` must leave the later one due.
    (void)publish(index, backend, 92, 2);
    for (int i = 0; i < 20 && tier.manifest_revision() == seen; ++i) {
        (void)tier.poll(index);
        settle(tier, index);
    }
    tier.drain(index);
    require(tier.manifest_revision() != seen, "a second write-back landed");
    const PersistResult now = save_prefix_cache(index, test_binding(backend, tier, c.image_slabs), file, "fp", {});
    require(now.ok && now.ssd_snapshots >= 1, "the next manifest names the SSD copy");
    tier.manifest_committed(seen);
    require(periodic_save_due(host_writes, host_writes, &tier), "committing an older revision leaves the newer write due");
    tier.manifest_committed(tier.manifest_revision());
    require(!periodic_save_due(host_writes, host_writes, &tier), "committing the revision saved clears it");
    require(periodic_save_due(host_writes + 1, host_writes, &tier), "a Host write is still due");
    tier.drain(index);
}

// A failed sequence's entries wait in the withdrawal while an SSD write-back pins them (RX-316): a periodic save that
// retried the withdrawal before the transfers landed would write them. Settling lands the transfers first, so the
// retry removes them; an entry a live lane still pins is not written but waits, and goes once the lane lets go.
void test_save_settles_withdrawal(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    const std::filesystem::path file = directory / "cache.bin";
    const PrefixIndexConfig c        = config(17);
    const auto build = [&](Backend& backend, PrefixCacheIndex& index, SsdTier& tier, Withdrawal& withdrawal) {
        const Conversation a = publish(index, backend, 91, 2);
        (void)tier.poll(index); // the write-back is submitted and pins the endpoint and its blocks until it lands
        require(tier.busy(), "the write-back is in flight");
        withdrawal.nodes     = a.path;
        withdrawal.snapshots = {a.endpoint};
        require(index.withdraw(withdrawal) == 0 && !withdrawal.empty(), "the withdrawal waits on the transfer's pins");
        return a;
    };
    {
        Backend backend;
        PrefixCacheIndex index(c, backend);
        SsdTier tier(directory, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab); }, 0, false,
                     directory / "kept-a.bin");
        Withdrawal withdrawal;
        (void)build(backend, index, tier, withdrawal);
        require(settle_for_save(index, &tier, withdrawal), "the transfers landed and the retry removed the entries");
        require(withdrawal.empty() && index.stats().snapshots == 0 && index.stats().nodes == 0, "nothing of them is left");
        const PersistResult saved = save_prefix_cache(index, test_binding(backend, tier, c.image_slabs), file, "fp", {});
        require(saved.ok && saved.snapshots == 0 && saved.blocks == 0, "the manifest does not name them");
        index.check_invariants();
    }
    {
        // IC-D32: the failed request's own withdrawal waits for the write-backs that pin its entries, so nothing of them can
        // be matched when it returns (the client's resend is often the next request).
        Backend backend;
        PrefixCacheIndex index(c, backend);
        SsdTier tier(directory, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab); }, 0, false,
                     directory / "kept-c.bin");
        Withdrawal withdrawal;
        const Conversation a = build(backend, index, tier, withdrawal);
        require(index.valid(a.endpoint) && !withdrawal.empty(), "a write-back in flight keeps the entries");
        require(withdraw_failed(index, &tier, withdrawal) != 0 && withdrawal.empty() && !index.valid(a.endpoint),
                "the withdrawal waited for the write-back and removed the entries");
        index.check_invariants();
    }
    {
        // Control: a lane's pin outlives the transfers. The save is deferred, and the entries go at the release.
        Backend backend;
        PrefixCacheIndex index(c, backend);
        SsdTier tier(directory, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab); }, 0, false,
                     directory / "kept-b.bin");
        Withdrawal withdrawal;
        const Conversation a = build(backend, index, tier, withdrawal);
        index.pin_snapshot(a.endpoint);
        require(!settle_for_save(index, &tier, withdrawal) && !tier.busy(),
                "a lane's pin defers the save once the transfers landed");
        require(index.valid(a.endpoint) && !withdrawal.empty(), "the entries wait");
        index.unpin_snapshot(a.endpoint);
        require(settle_for_save(index, &tier, withdrawal) && !index.valid(a.endpoint), "the release lets the retry remove them");
        index.check_invariants();
    }
}

void test_file_damage(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    const std::filesystem::path file = directory / "cache.bin";
    std::vector<std::byte> image_a, image_b;
    std::uint32_t frontier_a = 0;
    {
        Backend backend;
        PrefixCacheIndex index(config(), backend);
        const auto slab      = [&](std::uint32_t id) { return backend.slab(id); };
        const Conversation a = publish(index, backend, 31, 2);
        const Conversation b = publish(index, backend, 32, 3);
        image_a              = image_bytes(index, a.endpoint, slab);
        image_b              = image_bytes(index, b.endpoint, slab);
        frontier_a           = index.snapshot(a.endpoint).frontier;
        const PersistResult saved = save_prefix_cache(index, host_binding(slab, 4), file, "fp", {});
        require(saved.ok && saved.snapshots == 2, "two conversations are saved (" + saved.message + ")");
    }
    const std::uint64_t head = head_bytes_of(file);
    const auto load = [&](const char* what, bool ok, std::uint64_t snapshots) {
        Backend backend;
        PrefixCacheIndex index(config(), backend);
        const auto slab            = [&](std::uint32_t id) { return backend.slab(id); };
        const PersistResult loaded = load_prefix_cache(index, host_binding(slab, 4), file, "fp", {});
        require(loaded.ok == ok, std::string(what) + ": " + (ok ? "the file still loads (" : "the file is refused (") + loaded.message + ")");
        if (!ok) { return; }
        require(loaded.snapshots == snapshots && loaded.saved_snapshots == 2 && !loaded.message.empty(),
                std::string(what) + ": the damaged entry is dropped and reported, the other kept (" +
                    std::to_string(loaded.snapshots) + " snapshots)");
        index.check_invariants();
        std::vector<NodeRef> nodes;
        std::vector<SnapshotRef> kept;
        index.collect_persistable(nodes, kept, false);
        require(kept.size() == snapshots, std::string(what) + ": the index holds what the result counts");
        for (const SnapshotRef snapshot : kept) {
            const std::vector<std::byte>& expected = index.snapshot(snapshot).frontier == frontier_a ? image_a : image_b;
            require(image_bytes(index, snapshot, slab) == expected, std::string(what) + ": a kept image holds its bytes");
        }
    };
    // The file's last slab is the last snapshot's last image slab: that snapshot goes, alone.
    flip_byte(file, std::filesystem::file_size(file) - 100);
    load("a damaged image slab", true, 1);
    flip_byte(file, std::filesystem::file_size(file) - 100); // restored
    // The first slab is a root block's: it goes with what resumed through it, the other conversation stays.
    flip_byte(file, head + 100);
    load("a damaged block slab", true, 1);
    flip_byte(file, head + 100);
    // A damaged end mark (the last bytes of the tables, before their padding) refuses the file.
    {
        std::ifstream in(file, std::ios::binary);
        std::vector<char> tables(static_cast<std::size_t>(head));
        in.read(tables.data(), static_cast<std::streamsize>(tables.size()));
        std::size_t end = tables.size();
        while (end > 0 && tables[end - 1] == 0) { --end; }
        require(end > 16, "the tables end in their end mark");
        in.close();
        flip_byte(file, end - 10);
        load("damaged tables", false, 0);
        flip_byte(file, end - 10);
        // So does a flipped byte anywhere inside them (a block's tokens or lookup hash, a snapshot's fields): the
        // tables carry their own hash, so a block is never restored under another identity (audit 2026-11-17 PC-04).
        for (const std::size_t at : {end / 2, end * 3 / 4, std::size_t{64}}) {
            flip_byte(file, at);
            load("a flipped byte inside the tables", false, 0);
            flip_byte(file, at);
        }
    }
    // A truncated file is refused before anything is read.
    std::filesystem::resize_file(file, std::filesystem::file_size(file) - kSlabBytes);
    load("a truncated file", false, 0);
}

// A file saved with SSD copies, loaded by a start without the SSD tier into a Host tier smaller than the
// file (§5.5): a snapshot whose path has a block only the SSD held cannot come back, so it takes none of
// the Host tier, and every snapshot that can come back and fits does.
void test_restore_without_ssd(const std::filesystem::path& directory) {
    std::filesystem::create_directories(directory);
    const std::filesystem::path kept = directory / "kept.bin";
    const std::filesystem::path file = directory / "cache.bin";
    std::uint32_t frontier_c = 0;
    {
        Backend backend;
        PrefixCacheIndex index(config(), backend);
        SsdTier tier(directory, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab); }, 0, false, kept);
        // x: four blocks, a tap after two and an endpoint; c: two blocks and an endpoint. Only the tap is
        // written back (the endpoints are pinned meanwhile), with x's first two blocks.
        const Conversation x = publish(index, backend, 51, 4, 2);
        const Conversation c = publish(index, backend, 52, 2);
        frontier_c           = index.snapshot(c.endpoint).frontier;
        index.pin_snapshot(x.endpoint);
        index.pin_snapshot(c.endpoint);
        for (int i = 0; i < 20 && tier.counters().image_writes == 0; ++i) {
            (void)tier.poll(index);
            settle(tier, index);
        }
        index.unpin_snapshot(x.endpoint);
        index.unpin_snapshot(c.endpoint);
        require(tier.counters().image_writes == 1 && index.snapshot(x.tap).ssd == CopyState::Resident,
                "the tap and its two blocks were written back");
        // Captures displace what the SSD holds: the tap's Host image, then x's first two blocks' Host copies.
        std::vector<HostImageReservation> reservations;
        while (index.node(x.path[0]).host == CopyState::Resident) {
            auto image = index.reserve_host_image(false, kAny);
            require(image.has_value(), "a capture displaces clean Host copies");
            reservations.push_back(std::move(*image));
        }
        require(index.snapshot(x.endpoint).host == CopyState::Resident && index.node(x.path[2]).host == CopyState::Resident &&
                    index.snapshot(c.endpoint).host == CopyState::Resident,
                "the unwritten endpoints and x's last blocks are still on the Host");
        for (HostImageReservation& reservation : reservations) { index.release_host_image(std::move(reservation)); }
        tier.drain(index);
        const PersistResult saved = save_prefix_cache(index, test_binding(backend, tier, 4), file, "fp", {});
        require(saved.ok && saved.snapshots == 3 && saved.ssd_snapshots == 1 && saved.ssd_blocks == 2,
                "x's endpoint is saved over two blocks only the SSD holds (" + saved.message + ")");
    }
    for (const std::uint32_t host_slabs : {8U, kHostSlabs}) {
        Backend backend;
        PrefixCacheIndex index(config(), backend);
        const PersistResult loaded = load_prefix_cache(
            index, host_binding([&](std::uint32_t id) { return backend.slab(id); }, 4, host_slabs), file, "fp", {});
        require(loaded.ok && !loaded.ssd_message.empty(), "the file loads without its SSD copies (" + loaded.message + ")");
        require(loaded.snapshots == 1 && loaded.blocks == 2,
                "the snapshot that can come back does, in a Host tier of " + std::to_string(host_slabs) + " slabs (" +
                    std::to_string(loaded.snapshots) + " snapshots, " + std::to_string(loaded.blocks) + " blocks)");
        require(index.snapshot(only_snapshot(index)).frontier == frontier_c, "it is the conversation the Host tier held whole");
        index.check_invariants();
    }
}

} // namespace

int main() {
    const std::filesystem::path directory = infernix::test::unique_temp_path("ssd_tier");
    std::filesystem::create_directories(directory);
    int status = 0;
    try {
        test_write_budget(directory / "budget-state");
        test_budget_clock_corrections(directory / "budget-clock");
        test_budget_one_owner(directory / "budget-owner");
        test_budget_refill_retry(directory / "budget-refill");
        test_codec();
        if (const char* dump = std::getenv("INFERNIX_TEST_CODEC_DUMP"); dump != nullptr && *dump != '\0') { bench_codec(dump); }
        test_packed_tier(directory / "packed");
        test_packed_write_failures(directory / "packed-failures");
        test_refused_codec_posts(directory / "refused-codec");
        test_packed_partial(directory / "partial");
        test_kept_name(directory / "kept-name");
        test_kept_restart(directory / "kept");
        test_stale_promotion_quote(directory / "stale-quote");
        test_room_wait(directory / "room");
        test_idle_retry(directory / "retry");
        test_refused_submit(directory / "refused");
        test_failures_reset_by_landed_write(directory / "failures-reset");
        test_write_pause_ends(directory / "write-pause");
        test_read_rate();
        test_refused_promotion(directory / "refused-promotion");
        test_file_round_trip(directory / "file");
        test_file_foreign_destination(directory / "foreign");
        test_file_extra(directory / "extra");
        test_file_damage(directory / "damage");
        test_file_sibling(directory / "sibling");
        test_periodic_save_due(directory / "periodic");
        test_save_settles_withdrawal(directory / "withdrawal");
        test_restore_without_ssd(directory / "no-ssd");
        Backend backend;
        PrefixCacheIndex index(config(), backend);
        SsdTier tier(directory, 64, kSlabBytes, [&](std::uint32_t slab) { return backend.slab(slab); });

        // a: 2 blocks + 4 image slabs; the Host's lossless room (26) is above three quarters of its 32
        // slabs (24): a quarter may stay unwritten.
        Conversation a = publish(index, backend, 1, 2);
        (void)tier.poll(index);
        require(!tier.busy(), "no write-back while the Host tier has room");
        // b: 3 blocks + 4 image slabs: lossless room 19 < 24, so the lowest-priority snapshot is written.
        Conversation b = publish(index, backend, 2, 3);
        (void)tier.poll(index);
        require(tier.busy(), "a write-back starts below the target");
        settle(tier, index);
        require(tier.counters().image_writes == 1 && tier.counters().write_bytes >= 6 * kSlabBytes,
                "one write-back wrote an image and its blocks, enough to reach the target");

        // Captures take the Host tier slab by slab, the tier polled between them as the Engine does:
        // write-back keeps ahead, so both conversations move to the SSD and nothing is lost. The
        // slabs they leave are overwritten.
        std::vector<HostImageReservation> reservations;
        for (;;) {
            (void)tier.poll(index);
            settle(tier, index);
            auto image = index.reserve_host_image(false, kAny);
            if (!image) { break; }
            for (const std::uint32_t slab : image->slabs) { std::memset(backend.slab(slab), 0, kSlabBytes); }
            reservations.push_back(std::move(*image));
            index.check_invariants();
        }
        require(reservations.size() == kHostSlabs / 4, "the captures took the whole Host tier");
        require(tier.counters().image_writes == 2, "each conversation was written once");
        require(index.snapshot(a.endpoint).host == CopyState::Absent && index.snapshot(b.endpoint).host == CopyState::Absent,
                "both endpoints moved to the SSD");
        require(index.stats().host_snapshot_evictions == 0, "nothing was lost");
        for (HostImageReservation& reservation : reservations) { index.release_host_image(std::move(reservation)); }

        // Promote a: Pending until it lands, then its blocks and image hold their bytes again.
        require(tier.promote(index, a.endpoint) == SsdTier::Promotion::Pending, "a promotion starts");
        require(tier.promote(index, a.endpoint) == SsdTier::Promotion::Pending, "a second quote waits");
        require(tier.promoting(), "promoting");
        bool landed       = false;
        const auto stop   = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (!landed && std::chrono::steady_clock::now() < stop) {
            landed = tier.poll(index);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        require(landed, "poll reports the landing");
        index.check_invariants();
        require(tier.promote(index, a.endpoint) == SsdTier::Promotion::Ready, "the source is ready");
        for (const NodeRef node : a.path) {
            const NodeView view = index.node(node);
            require(view.host == CopyState::Resident && holds(backend, view.host_slab, node.index),
                    "a promoted block holds its bytes");
        }
        const SnapshotView image = index.snapshot(a.endpoint);
        for (std::size_t k = 0; k < image.host_slabs.size(); ++k) {
            require(holds(backend, image.host_slabs[k], 1000U + a.endpoint.index * 8U + static_cast<std::uint32_t>(k)),
                    "the promoted image holds its bytes");
        }
        require(tier.counters().promotions == 1 && tier.counters().read_bytes == 6 * kSlabBytes,
                "one promotion read 2 blocks and 4 image slabs");

        // a is clean on the Host again (its SSD copies stayed): nothing more is written for it.
        const std::uint64_t written = tier.counters().write_bytes;
        (void)tier.poll(index);
        settle(tier, index);
        require(tier.counters().write_bytes == written, "a promoted conversation is not written again");
        require(index.config().cost.ssd_bytes_per_second == 2.0e9 || tier.counters().read_bytes_per_second > 0.0,
                "a measured read rate reaches the cost model");

        tier.drain(index);
        index.check_invariants();
        tier.abandon();
        require(!tier.busy(), "nothing in flight after abandon");
        std::cout << "ssd tier: ok (" << tier.counters().write_bytes << " bytes written, "
                  << tier.counters().read_bytes << " read)\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        status = 1;
    }
    std::error_code ec;
    std::filesystem::remove_all(directory, ec);
    return status;
}
