#include "models/qwen4/program/ngram_volume.h"

#include "core/scoped_threads.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace infernix::models::qwen4 {
namespace {

constexpr char kMagic[8]          = {'N', 'I', 'N', 'F', 'E', 'R', 'N', 'G'};
constexpr std::uint32_t kVersion  = 1;
constexpr std::size_t kHeaderSize = 8 + 4 + 4 + 8 + 4 + 4 + 4 + 8 + 16;
// An FP8 table's per-tensor scale (BF16 bits) after the fixed fields; 0 when not recorded.
constexpr std::size_t kScaleOffset = kHeaderSize;
// The row format (1 FP8, 2 IQ4_NL, 3 BF16, 4 NVFP4, 5 Q8_0, 6 BF16 P12; 0 in volumes written before
// 2026-10-19, whose row size tells their format) and an NVFP4 table's FP32 multiplier (bits).
constexpr std::size_t kFormatOffset      = kScaleOffset + 2;
constexpr std::size_t kNvfp4ScaleOffset  = kFormatOffset + 2;
constexpr std::size_t kHeaderFieldsBytes = kNvfp4ScaleOffset + 4;
static_assert(kHeaderFieldsBytes <= 4096);

template <class T>
T read_le(const std::byte* p) {
    T value{};
    std::memcpy(&value, p, sizeof(T));
    return value;
}

// A recorded scale is a positive, finite, normal BF16 value.
bool valid_fp8_scale(std::uint16_t bits) noexcept {
    const unsigned exponent = (bits >> 7U) & 0xFFU;
    return (bits & 0x8000U) == 0 && exponent != 0 && exponent != 0xFFU;
}

// A recorded NVFP4 multiplier is a positive, finite, normal FP32 value.
bool valid_nvfp4_scale(std::uint32_t bits) noexcept {
    const unsigned exponent = (bits >> 23U) & 0xFFU;
    return (bits & 0x80000000U) == 0 && exponent != 0 && exponent != 0xFFU;
}

// FP8 volumes published before volumes recorded their scale, by volume id (16 random bytes the
// converter drew, so an id names one file): their scale is the artifacts' ngram_scale. Published
// files stay unchanged.
struct KnownFp8Volume {
    std::array<std::uint8_t, 16> id;
    std::uint16_t scale;
};
constexpr KnownFp8Volume kKnownFp8Volumes[] = {
    // NVIDIA's table (Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram, 52,429,058,048 bytes, in the
    // NVIDIA NVFP4 and Dense8 repositories): 0x3951 = 1.9931793e-4.
    {{0x59, 0xE5, 0xD7, 0x7E, 0x80, 0x2A, 0xC9, 0x5D, 0x8F, 0xAF, 0x0A, 0x80, 0x0B, 0x8F, 0x23, 0x01}, 0x3951},
};

std::uint16_t fp8_scale_of(const std::byte* p, const NgramTableConfig& table) {
    const auto bits = read_le<std::uint16_t>(p + kScaleOffset);
    if (!bits) {
        for (const KnownFp8Volume& known : kKnownFp8Volumes) {
            if (known.id == table.volume_id) { return known.scale; }
        }
    }
    return bits;
}

// Check the very handle supplying the rows, including a speculative resident
// read that began before weight loading. Own-table scales live in the artifact.
void validate_volume(const ReadOnlyFile& file, const std::filesystem::path& path, const NgramTableConfig& table) {
    if (table.header_bytes < 4096 || table.header_bytes % 4096 || !table.block_bytes || table.block_bytes % 4096 ||
        table.file_bytes < table.header_bytes || (table.file_bytes - table.header_bytes) % table.block_bytes ||
        table.blocks != (table.file_bytes - table.header_bytes) / table.block_bytes) {
        throw std::runtime_error(path.string() + ": inconsistent n-gram table extent");
    }
    if (file.current_bytes() != table.file_bytes) {
        throw std::runtime_error(path.string() + ": n-gram volume size differs from the artifact's table");
    }
    alignas(4096) std::array<std::byte, 4096> header{};
    if (file.read_direct(0, header) != 4096) {
        throw std::runtime_error(path.string() + ": short n-gram volume header");
    }
    const std::byte* p = header.data();
    if (std::memcmp(p, kMagic, 8) != 0 || read_le<std::uint32_t>(p + 8) != kVersion ||
        read_le<std::uint32_t>(p + 12) != table.header_bytes || read_le<std::uint64_t>(p + 16) != table.rows ||
        read_le<std::uint32_t>(p + 24) != table.row_bytes ||
        read_le<std::uint32_t>(p + 28) != table.rows_per_block ||
        read_le<std::uint32_t>(p + 32) != table.block_bytes || read_le<std::uint64_t>(p + 36) != table.blocks ||
        std::memcmp(p + 44, table.volume_id.data(), 16) != 0) {
        throw std::runtime_error(path.string() + ": n-gram volume does not belong to this artifact");
    }
    static_assert(kHeaderSize == 60);
    const auto tag = read_le<std::uint16_t>(p + kFormatOffset);
    const auto expected = 1U + static_cast<unsigned>(table.format);
    if ((tag ? tag != expected : expected > 3) ||
        (table.fp8_scale && fp8_scale_of(p, table) != *table.fp8_scale) ||
        (table.nvfp4_scale && read_le<std::uint32_t>(p + kNvfp4ScaleOffset) != *table.nvfp4_scale)) {
        throw std::runtime_error(path.string() + ": n-gram format or scale differs from the resolved volume");
    }
}

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

} // namespace

NgramTableRead::NgramTableRead(std::filesystem::path path, const NgramTableConfig& table)
    : path_(std::move(path)), table_(table), thread_([this] { run(); }) {}

NgramTableRead::~NgramTableRead() {
    stop_.store(true, std::memory_order_relaxed);
    if (thread_.joinable()) { thread_.join(); }
}

void NgramTableRead::run() {
    try {
        const auto start = std::chrono::steady_clock::now();
        const ReadOnlyFile file(path_, FileMapping::None);
        validate_volume(file, path_, table_);
        auto rows = std::make_unique<ResidentHostBuffer>(NgramVolume::resident_bytes(table_));
        // Each read keeps 16 reads of 8 MiB in flight on Windows.
        constexpr std::size_t kPiece = std::size_t{256} << 20;
        for (std::size_t at = 0; at < rows->size(); at += kPiece) {
            if (stop_.load(std::memory_order_relaxed)) { return; }
            const std::size_t bytes = std::min(kPiece, rows->size() - at);
            if (file.read_direct(table_.header_bytes + at, std::span<std::byte>(rows->data() + at, bytes)) != bytes) {
                throw std::runtime_error(path_.string() + ": short n-gram volume read");
            }
        }
        read_ = {.rows = std::move(rows), .validated = table_, .source = path_, .seconds = seconds_since(start)};
    } catch (...) { failure_ = std::current_exception(); }
}

NgramTableRead::Table NgramTableRead::take() {
    if (!thread_.joinable()) { throw std::logic_error("the n-gram table's read was taken before"); }
    const auto start = std::chrono::steady_clock::now();
    thread_.join();
    if (failure_) { std::rethrow_exception(failure_); }
    read_.waited = seconds_since(start);
    return std::move(read_);
}

NgramVolume::NgramVolume(const std::filesystem::path& path, const NgramTableConfig& table, NgramTableRead* resident)
    : file_(path, FileMapping::None), table_(table) {
    if (resident == nullptr) {
        tags_.assign(std::size_t{1} << kCacheBits, 0xFFFFFFFFU);
        cache_.reset(static_cast<std::byte*>(std::calloc(std::size_t{1} << kCacheBits, table.row_bytes)));
        if (!cache_) { throw std::bad_alloc(); }
    }
    if (table.block_bytes < 4096 || table.block_bytes % 4096 != 0 || table.header_bytes % 4096 != 0) {
        throw std::runtime_error(path.string() + ": n-gram blocks and header must be whole 4 KiB pages");
    }
    ring_storage_.assign(kInFlight * table.block_bytes + 4096, std::byte{0});
    const auto base = reinterpret_cast<std::uintptr_t>(ring_storage_.data());
    ring_           = ring_storage_.data() + ((4096 - base % 4096) % 4096);
    validate_volume(file_, path, table);
    if (resident != nullptr) {
        NgramTableRead::Table read = resident->take();
        if (read.source != path || read.validated != table) {
            throw std::runtime_error(path.string() + ": pre-read belongs to another n-gram table");
        }
        resident_                  = std::move(read.rows);
        resident_seconds_          = read.seconds;
        resident_waited_           = read.waited;
        counters_.reads            = table.blocks;
        counters_.read_ns          = static_cast<std::uint64_t>(read.seconds * 1e9);
    }
}

void NgramVolume::read_rows(std::span<const std::uint32_t> rows, std::span<std::byte> out) const {
    if (out.size() != rows.size() * table_.row_bytes) {
        throw std::invalid_argument("n-gram rows: output size differs from the row count");
    }
    const std::size_t row_bytes = table_.row_bytes;
    if (resident_) {
        const std::byte* blocks = resident_->data();
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (rows[i] >= table_.rows) { throw std::out_of_range("n-gram row id outside the table"); }
        }
        // One thread: gathering a prefill chunk's rows on kReadThreads threads (candidates §8.3 GX-08) measured
        // flat (prefill is compute-bound; removed 2026-10-28).
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const std::uint64_t at = static_cast<std::uint64_t>(rows[i] / table_.rows_per_block) * table_.block_bytes +
                                     static_cast<std::uint64_t>(rows[i] % table_.rows_per_block) * row_bytes;
            std::memcpy(out.data() + i * row_bytes, blocks + at, row_bytes);
        }
        counters_.rows += rows.size();
        counters_.hits += rows.size();
        return;
    }
    misses_.clear();
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] >= table_.rows) { throw std::out_of_range("n-gram row id outside the table"); }
        const std::size_t slot = slot_of(rows[i]);
        if (tags_[slot] == rows[i]) {
            std::memcpy(out.data() + i * row_bytes, cache_.get() + slot * row_bytes, row_bytes);
            ++counters_.hits;
        } else {
            misses_.push_back((static_cast<std::uint64_t>(rows[i] / table_.rows_per_block) << 32U) | i);
        }
    }
    counters_.rows += rows.size();
    if (misses_.empty()) { return; }
    const auto start = std::chrono::steady_clock::now();
    // One read per distinct block: a block serves every missing row it holds, however often each
    // appears in the call.
    miss_order_.sort(misses_);
    offsets_.clear();
    first_miss_.clear();
    for (std::size_t m = 0; m < misses_.size(); ++m) {
        const std::uint64_t block = misses_[m] >> 32U;
        if (m == 0 || block != (misses_[m - 1] >> 32U)) {
            offsets_.push_back(table_.header_bytes + block * table_.block_bytes);
            first_miss_.push_back(m);
        }
    }
    first_miss_.push_back(misses_.size());
    const std::size_t blocks = offsets_.size();
    if (blocks >= kParallelBlocks) {
        // Each thread copies its blocks' rows to `out` (distinct indices); the cache is filled
        // afterwards on this thread, from `out`.
        read_parallel(offsets_, [&](std::size_t b, std::span<const std::byte> block) {
            for (std::size_t m = first_miss_[b]; m < first_miss_[b + 1]; ++m) {
                const auto i = static_cast<std::size_t>(misses_[m] & 0xFFFFFFFFULL);
                std::memcpy(out.data() + i * row_bytes, block.data() + (rows[i] % table_.rows_per_block) * row_bytes,
                            row_bytes);
            }
        });
        for (const std::uint64_t miss : misses_) {
            const auto i           = static_cast<std::size_t>(miss & 0xFFFFFFFFULL);
            const std::size_t slot = slot_of(rows[i]);
            fill_slot(slot, rows[i]);
            std::memcpy(cache_.get() + slot * row_bytes, out.data() + i * row_bytes, row_bytes);
        }
        counters_.reads += blocks;
        counters_.read_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
        return;
    }
    file_.read_direct_blocks(
        offsets_, table_.block_bytes, std::span<std::byte>(ring_, kInFlight * table_.block_bytes),
        [&](std::size_t b, std::span<const std::byte> block) {
            for (std::size_t m = first_miss_[b]; m < first_miss_[b + 1]; ++m) {
                const auto i         = static_cast<std::size_t>(misses_[m] & 0xFFFFFFFFULL);
                const std::byte* row = block.data() + (rows[i] % table_.rows_per_block) * row_bytes;
                std::memcpy(out.data() + i * row_bytes, row, row_bytes);
                const std::size_t slot = slot_of(rows[i]);
                fill_slot(slot, rows[i]);
                std::memcpy(cache_.get() + slot * row_bytes, row, row_bytes);
            }
        });
    counters_.reads += offsets_.size();
    counters_.read_ns += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
}

bool NgramVolume::cached(std::span<const std::uint32_t> rows) const noexcept {
    if (resident_) {
        for (const std::uint32_t row : rows) {
            if (row >= table_.rows) { return false; }
        }
        return true;
    }
    for (const std::uint32_t row : rows) {
        if (row >= table_.rows || tags_[slot_of(row)] != row) { return false; }
    }
    return true;
}

std::byte* NgramVolume::parallel_rings() const {
    if (parallel_ring_ == nullptr) {
        parallel_storage_.assign(kReadThreads * kParallelInFlight * table_.block_bytes + 4096, std::byte{0});
        const auto base = reinterpret_cast<std::uintptr_t>(parallel_storage_.data());
        parallel_ring_  = parallel_storage_.data() + ((4096 - base % 4096) % 4096);
    }
    return parallel_ring_;
}

void NgramVolume::read_parallel(std::span<const std::uint64_t> offsets,
                                const std::function<void(std::size_t, std::span<const std::byte>)>& consume) const {
    const std::size_t ring_bytes = kParallelInFlight * table_.block_bytes;
    std::byte* const rings       = parallel_rings();
    const std::size_t blocks     = offsets.size();
    // In the given (sorted) order, each thread one contiguous range: a scattered order (candidates BX-04)
    // measured flat (removed 2026-10-28).
    std::vector<std::exception_ptr> errors(kReadThreads);
    // A reader that fails to start: the ones started finish their reads, which use this frame's rings and consumer,
    // and are joined before the exception leaves (ScopedThreads).
    ScopedThreads threads;
    threads.reserve(kReadThreads);
    for (std::size_t t = 0; t < kReadThreads; ++t) {
        const std::size_t lo = blocks * t / kReadThreads, hi = blocks * (t + 1) / kReadThreads;
        if (lo == hi) { continue; }
        threads.start([&, t, lo, hi] {
            try {
                file_.read_direct_blocks(offsets.subspan(lo, hi - lo), table_.block_bytes,
                                         std::span<std::byte>(rings + t * ring_bytes, ring_bytes),
                                         [&](std::size_t b, std::span<const std::byte> block) { consume(lo + b, block); });
            } catch (...) { errors[t] = std::current_exception(); }
        });
    }
    threads.join();
    for (const auto& error : errors) {
        if (error) { std::rethrow_exception(error); }
    }
}

NgramVolume::ReadProbe NgramVolume::probe_reads(std::size_t reads, double max_seconds) const {
    ReadProbe probe;
    if (resident_ || table_.blocks == 0) { return probe; }
    // A different set of blocks each start, so the drive's own cache cannot answer the same ones.
    std::uint64_t state = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) | 1U;
    std::vector<std::uint64_t> offsets;
    std::size_t round   = kReadThreads * kParallelInFlight;
    const auto start    = std::chrono::steady_clock::now();
    while (probe.reads < reads) {
        offsets.resize(std::min(round, reads - probe.reads));
        for (std::uint64_t& at : offsets) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            at    = table_.header_bytes + (state >> 33U) % table_.blocks * table_.block_bytes;
        }
        std::sort(offsets.begin(), offsets.end()); // as read_rows reads a call's blocks
        read_parallel(offsets, [](std::size_t, std::span<const std::byte>) {});
        probe.reads += offsets.size();
        probe.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (probe.seconds >= max_seconds) { break; }
        round *= 2;
    }
    return probe;
}

std::filesystem::path default_ngram_volume(const std::filesystem::path& artifact) {
    // The suffix goes onto the native path: a narrow string would lose characters the system code page lacks.
    std::filesystem::path sidecar = artifact;
    sidecar += ".ngram";
    return sidecar;
}

namespace {

std::string format_name(NgramRowFormat format) {
    switch (format) {
    case NgramRowFormat::Fp8E4m3: return "FP8";
    case NgramRowFormat::Iq4Nl: return "IQ4_NL";
    case NgramRowFormat::Bf16: return "BF16";
    case NgramRowFormat::Nvfp4: return "NVFP4";
    case NgramRowFormat::Q8_0: return "Q8_0";
    case NgramRowFormat::Bf16P12: return "BF16_P12";
    }
    return "unknown";
}

std::string id_hex(const std::array<std::uint8_t, 16>& id) {
    std::string out;
    for (const std::uint8_t byte : id) {
        out += "0123456789abcdef"[byte >> 4U];
        out += "0123456789abcdef"[byte & 15U];
    }
    return out;
}

NgramTableConfig resolve(const std::filesystem::path& path, const PleConfig& ple, bool artifact_own_only) {
    const auto fail = [&](const std::string& why) { throw std::runtime_error(path.string() + ": " + why); };
    // The header's first page, read unbuffered like every later read of the volume: once a process has
    // read a file through the cache, Windows completes its unbuffered reads about one at a time (~12K
    // reads/s; F9, Basalt #57).
    std::array<std::byte, kHeaderFieldsBytes> header{};
    // The file's length as the header was read from it: a partial download with an intact header is refused here,
    // in the plan, as the volume's own open refuses it at startup (RX-1075).
    std::uint64_t physical_bytes = 0;
    {
        std::unique_ptr<ReadOnlyFile> file;
        try {
            file = std::make_unique<ReadOnlyFile>(path, FileMapping::None);
        } catch (const std::exception&) { fail("cannot open the n-gram volume"); }
        std::vector<std::byte> page(2 * 4096);
        const auto base = reinterpret_cast<std::uintptr_t>(page.data());
        const std::span<std::byte> aligned(page.data() + (4096 - base % 4096) % 4096, 4096);
        if (file->read_direct(0, aligned) < header.size()) { fail("short n-gram volume header"); }
        std::memcpy(header.data(), aligned.data(), header.size());
        physical_bytes = file->current_bytes();
    }
    const auto require_whole = [&](std::uint64_t expected) {
        if (physical_bytes != expected) {
            fail("the n-gram volume holds " + std::to_string(physical_bytes) + " bytes of its table's " +
                 std::to_string(expected) + " (an incomplete copy?)");
        }
    };
    const std::byte* p = header.data();
    if (std::memcmp(p, kMagic, 8) != 0 || read_le<std::uint32_t>(p + 8) != kVersion) {
        fail("not an n-gram volume (v1)");
    }
    NgramTableConfig out;
    out.header_bytes   = read_le<std::uint32_t>(p + 12);
    out.rows           = read_le<std::uint64_t>(p + 16);
    out.row_bytes      = read_le<std::uint32_t>(p + 24);
    out.rows_per_block = read_le<std::uint32_t>(p + 28);
    out.block_bytes    = read_le<std::uint32_t>(p + 32);
    out.blocks         = read_le<std::uint64_t>(p + 36);
    std::memcpy(out.volume_id.data(), p + 44, 16);
    // A corrupt header's empty rows would match a format this head width cannot hold (row_bytes_of's 0).
    if (out.row_bytes == 0) { fail("the n-gram volume header records rows of 0 bytes"); }
    // The row format: the header's tag, or for a volume written before the tag, the row size: head_width
    // FP8 codes, IQ4_NL blocks of 32 (18 bytes each) or head_width BF16 values. NVFP4 rows (head_width / 2
    // code bytes and head_width / 16 scales) have IQ4_NL's size, so they always carry the tag.
    const std::uint32_t width = ple.head_width();
    const auto row_bytes_of = [&](NgramRowFormat format) -> std::uint32_t {
        switch (format) {
        case NgramRowFormat::Fp8E4m3: return width;
        case NgramRowFormat::Iq4Nl: return width % 32 == 0 ? width / 32 * 18 : 0;
        case NgramRowFormat::Bf16: return 2 * width;
        case NgramRowFormat::Nvfp4: return width % 16 == 0 ? width / 2 + width / 16 : 0;
        case NgramRowFormat::Q8_0: return width % 32 == 0 ? width / 32 * 34 : 0;
        case NgramRowFormat::Bf16P12: return width % 2 == 0 && width <= 255 ? width + width / 2 + 16 : 0;
        }
        return 0;
    };
    const std::uint16_t tag = read_le<std::uint16_t>(p + kFormatOffset);
    if (tag != 0) {
        if (tag > 6) { fail("unknown n-gram row format tag " + std::to_string(tag)); }
        constexpr NgramRowFormat kTagged[] = {NgramRowFormat::Fp8E4m3, NgramRowFormat::Iq4Nl, NgramRowFormat::Bf16,
                                              NgramRowFormat::Nvfp4, NgramRowFormat::Q8_0, NgramRowFormat::Bf16P12};
        out.format = kTagged[tag - 1];
        if (out.row_bytes != row_bytes_of(out.format)) {
            fail("n-gram rows of " + std::to_string(out.row_bytes) + " bytes differ from its format's");
        }
    } else if (out.row_bytes == row_bytes_of(NgramRowFormat::Bf16)) {
        out.format = NgramRowFormat::Bf16;
    } else if (out.row_bytes == row_bytes_of(NgramRowFormat::Fp8E4m3)) {
        out.format = NgramRowFormat::Fp8E4m3;
    } else if (out.row_bytes == row_bytes_of(NgramRowFormat::Iq4Nl)) {
        out.format = NgramRowFormat::Iq4Nl;
    } else {
        fail("n-gram rows of " + std::to_string(out.row_bytes) + " bytes fit no table of this model");
    }
    // Its own volume (the artifact's format and volume id): the artifact's table and, for FP8 and
    // NVFP4, its scale.
    if (out.format == ple.table.format && out.volume_id == ple.table.volume_id) {
        require_whole(ple.table.file_bytes);
        return ple.table;
    }
    if (artifact_own_only) {
        fail("the artifact's default n-gram sidecar is not its own table (it holds " + format_name(out.format) +
             " rows of volume " + id_hex(out.volume_id) + "; the artifact's is " + format_name(ple.table.format) +
             " volume " + id_hex(ple.table.volume_id) + "); pass --ngram-volume to use another table deliberately");
    }
    // Another table of this model, in any of the five formats: its own geometry and id, and an FP8
    // table's scale or an NVFP4 table's multiplier from its header (a quantization's scale is a
    // property of the volume, not of the artifact).
    out.file_bytes = static_cast<std::uint64_t>(out.header_bytes) + out.blocks * out.block_bytes;
    if (out.rows != ple.table.rows || out.block_bytes != 4096 || out.header_bytes != 4096 ||
        out.rows_per_block != out.block_bytes / out.row_bytes ||
        out.blocks != (out.rows + out.rows_per_block - 1) / out.rows_per_block) {
        fail("the n-gram volume's geometry differs from this model's table");
    }
    require_whole(out.file_bytes);
    if (out.format == NgramRowFormat::Fp8E4m3) {
        // Its header's scale, or a published volume's known one.
        const auto scale = fp8_scale_of(p, out);
        if (!valid_fp8_scale(scale)) {
            fail("this FP8 n-gram volume records no scale, so it can only serve the artifact it was written for; "
                 "use the BF16 or IQ4_NL volume, or NVIDIA's published FP8 volume");
        }
        out.fp8_scale = scale;
    }
    if (out.format == NgramRowFormat::Nvfp4) {
        const std::uint32_t scale = read_le<std::uint32_t>(p + kNvfp4ScaleOffset);
        if (!valid_nvfp4_scale(scale)) { fail("this NVFP4 n-gram volume records no valid multiplier"); }
        out.nvfp4_scale = scale;
    }
    return out;
}

} // namespace

NgramTableConfig resolve_ngram_volume(const std::filesystem::path& path, const PleConfig& ple) {
    return resolve(path, ple, false);
}

NgramTableConfig resolve_default_ngram_volume(const std::filesystem::path& path, const PleConfig& ple) {
    return resolve(path, ple, true);
}

} // namespace infernix::models::qwen4
