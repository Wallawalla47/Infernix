// NgramVolume::read_rows on a synthetic volume (n-gram step S1, design §19.3.4). The oracle is the
// closed-form row contents f(r, k), never the volume: random rows, duplicates and rows sharing a block
// read each distinct block once (counters), more than 64 distinct blocks wrap the ring, a second
// call hits the host cache, two rows of one cache slot both return their own bytes, a row past the
// table throws, and a volume of the wrong size is refused at open. A call of thousands of distinct
// blocks (a prefill chunk) takes the multi-threaded route: the same oracle, counters and cache.
// resolve_ngram_volume accepts a volume of any format in place of the artifact's table and refuses mismatches.

#include "test_temp_path.h"
#include "models/qwen4/program/ngram_volume.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4 = infernix::models::qwen4;

namespace {

constexpr std::uint32_t kRowBytes = 16;
constexpr std::uint32_t kBlockBytes = 4096;
constexpr std::uint32_t kRowsPerBlock = kBlockBytes / kRowBytes;
constexpr std::uint64_t kRows = 1ULL << 21; // twice the cache's slots: slot collisions exist

std::uint8_t f(std::uint64_t row, std::size_t k) { return static_cast<std::uint8_t>((row * 29U + k * 13U + 7U) & 0xFFU); }

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

template <class T>
void put(std::vector<std::byte>& header, std::size_t at, T value) {
    std::memcpy(header.data() + at, &value, sizeof(T));
}

q4::NgramTableConfig make_volume(const std::filesystem::path& path) {
    q4::NgramTableConfig table;
    table.rows           = kRows;
    table.row_bytes      = kRowBytes;
    table.rows_per_block = kRowsPerBlock;
    table.block_bytes    = kBlockBytes;
    table.header_bytes   = 4096;
    table.blocks         = kRows / kRowsPerBlock;
    table.file_bytes     = table.header_bytes + table.blocks * kBlockBytes;
    for (std::size_t i = 0; i < table.volume_id.size(); ++i) { table.volume_id[i] = static_cast<std::uint8_t>(i * 17); }
    std::vector<std::byte> header(4096);
    std::memcpy(header.data(), "NINFERNG", 8);
    put<std::uint32_t>(header, 8, 1);
    put<std::uint32_t>(header, 12, table.header_bytes);
    put<std::uint64_t>(header, 16, table.rows);
    put<std::uint32_t>(header, 24, table.row_bytes);
    put<std::uint32_t>(header, 28, table.rows_per_block);
    put<std::uint32_t>(header, 32, table.block_bytes);
    put<std::uint64_t>(header, 36, table.blocks);
    std::memcpy(header.data() + 44, table.volume_id.data(), 16);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
    std::vector<std::uint8_t> block(kBlockBytes);
    for (std::uint64_t b = 0; b < table.blocks; ++b) {
        for (std::uint32_t r = 0; r < kRowsPerBlock; ++r) {
            for (std::uint32_t k = 0; k < kRowBytes; ++k) { block[r * kRowBytes + k] = f(b * kRowsPerBlock + r, k); }
        }
        out.write(reinterpret_cast<const char*>(block.data()), static_cast<std::streamsize>(block.size()));
    }
    return table;
}

bool rows_match(std::span<const std::uint32_t> rows, const std::vector<std::byte>& out) {
    for (std::size_t i = 0; i < rows.size(); ++i) {
        for (std::uint32_t k = 0; k < kRowBytes; ++k) {
            if (static_cast<std::uint8_t>(out[i * kRowBytes + k]) != f(rows[i], k)) { return false; }
        }
    }
    return true;
}

std::vector<std::byte> read(const q4::NgramVolume& volume, const std::vector<std::uint32_t>& rows) {
    std::vector<std::byte> out(rows.size() * kRowBytes);
    volume.read_rows(rows, out);
    return out;
}

std::uint64_t distinct_blocks(const std::vector<std::uint32_t>& rows) {
    std::set<std::uint32_t> blocks;
    for (const auto r : rows) { blocks.insert(r / kRowsPerBlock); }
    return blocks.size();
}

// A volume's header and its length (resolve_ngram_volume reads nothing else; the blocks stay zero): rows of
// `row_bytes`, as the converter lays them out, with `id`, an FP8 scale word (0: none recorded), the row format tag
// (0: a volume written before the tag) and an NVFP4 multiplier (FP32 bits). `missing`: bytes cut from the end (an
// incomplete copy).
void write_header(const std::filesystem::path& path, std::uint64_t rows, std::uint32_t row_bytes, std::uint8_t id,
                  std::uint16_t scale = 0, std::uint16_t tag = 0, std::uint32_t multiplier = 0,
                  std::uint64_t missing = 0) {
    std::vector<std::byte> header(4096);
    const std::uint32_t per_block = row_bytes == 0 ? 1 : kBlockBytes / row_bytes; // 0: a corrupt header
    std::memcpy(header.data(), "NINFERNG", 8);
    put<std::uint32_t>(header, 8, 1);
    put<std::uint32_t>(header, 12, 4096);
    put<std::uint64_t>(header, 16, rows);
    put<std::uint32_t>(header, 24, row_bytes);
    put<std::uint32_t>(header, 28, per_block);
    put<std::uint32_t>(header, 32, kBlockBytes);
    put<std::uint64_t>(header, 36, (rows + per_block - 1) / per_block);
    std::memset(header.data() + 44, id, 16);
    put<std::uint16_t>(header, 60, scale);
    put<std::uint16_t>(header, 62, tag);
    put<std::uint32_t>(header, 64, multiplier);
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
    }
    const std::uint64_t blocks = (rows + per_block - 1) / per_block;
    if (row_bytes != 0) { std::filesystem::resize_file(path, 4096 + blocks * kBlockBytes - missing); } // 0: corrupt
}

// resolve_ngram_volume: the artifact's own volume (its format and id) keeps the artifact's table; a
// volume of the same table geometry in any of the five formats (FP8 rows of the head width, IQ4_NL
// blocks of 18 bytes per 32, BF16 rows of twice the width, NVFP4 codes and block scales, BF16 P12 rows
// of W + W/2 + 16 bytes) replaces any artifact's table with its own geometry and id, an FP8 one only
// with a scale and an NVFP4 one only with a multiplier in its header; another row count or row size is
// refused. The header's format tag decides the format (NVFP4 rows have IQ4_NL's 90 bytes); a volume
// written before the tag is read by row size. BF16 P12 is a run-time volume only, never an artifact's own.
void test_resolve(const std::filesystem::path& path) {
    constexpr std::uint64_t rows        = 100'003;
    constexpr std::uint16_t kScale      = 0x3A83;     // a positive normal BF16 value
    constexpr std::uint32_t kMultiplier = 0x380B6B3CU; // a positive normal FP32 value
    const q4::NgramRowFormat formats[]  = {q4::NgramRowFormat::Fp8E4m3, q4::NgramRowFormat::Iq4Nl,
                                           q4::NgramRowFormat::Bf16, q4::NgramRowFormat::Nvfp4,
                                           q4::NgramRowFormat::Bf16P12};
    const std::uint32_t row_bytes[]     = {160, 90, 320, 90, 256};
    const std::uint16_t tags[]          = {1, 2, 3, 4, 6};
    constexpr int kFormats              = 5;
    constexpr int kArtifactFormats      = 4; // the formats an artifact binds as its own (not BF16 P12)
    const auto scale_of = [&](int format) { return formats[format] == q4::NgramRowFormat::Fp8E4m3 ? kScale : std::uint16_t{0}; };
    const auto multiplier_of = [&](int format) {
        return formats[format] == q4::NgramRowFormat::Nvfp4 ? kMultiplier : std::uint32_t{0};
    };
    for (int own = 0; own < kArtifactFormats; ++own) {
        q4::PleConfig ple;
        ple.embed_dim             = 2560;
        ple.ngram.ngram_size      = 3;
        ple.ngram.heads_per_ngram = 8; // 16 heads of 160
        ple.table.format          = formats[own];
        ple.table.rows            = rows;
        ple.table.row_bytes       = row_bytes[own];
        ple.table.volume_id.fill(0xAA);
        {
            const std::uint32_t per_block = kBlockBytes / row_bytes[own];
            ple.table.file_bytes          = 4096 + (rows + per_block - 1) / per_block * kBlockBytes;
        }
        const std::string name = "artifact table " + std::to_string(own) + ": ";
        const auto refused = [&] {
            try {
                (void)q4::resolve_ngram_volume(path, ple);
            } catch (const std::runtime_error&) { return true; }
            return false;
        };

        // RX-1075: an incomplete copy of the artifact's own volume, or of another, is refused when planning.
        write_header(path, rows, row_bytes[own], 0xAA, 0, tags[own], multiplier_of(own), 4096);
        check(refused(), name + "an incomplete copy of the artifact's own volume is refused");
        write_header(path, rows, row_bytes[own], 0x55, 0, tags[own], multiplier_of(own), 4096);
        if (formats[own] != q4::NgramRowFormat::Fp8E4m3) {
            check(refused(), name + "an incomplete copy of another volume is refused");
        }
        write_header(path, rows, row_bytes[own], 0xAA, 0, tags[own], multiplier_of(own));
        const q4::NgramTableConfig mine = q4::resolve_ngram_volume(path, ple);
        check(mine.format == formats[own] && mine.volume_id == ple.table.volume_id && !mine.fp8_scale &&
                  !mine.nvfp4_scale,
              name + "the artifact's own volume keeps its table (and its own scale)");
        for (int other = 0; other < kFormats; ++other) {
            // Another volume of any format, the artifact's own format included (another id), tagged as
            // volumes are written now.
            write_header(path, rows, row_bytes[other], 0x55, scale_of(other), tags[other], multiplier_of(other));
            const q4::NgramTableConfig t = q4::resolve_ngram_volume(path, ple);
            const std::uint32_t per_block = kBlockBytes / row_bytes[other];
            const bool fp8 = formats[other] == q4::NgramRowFormat::Fp8E4m3, nvfp4 = formats[other] == q4::NgramRowFormat::Nvfp4;
            check(t.format == formats[other] && t.row_bytes == row_bytes[other] && t.rows_per_block == per_block &&
                      t.blocks == (rows + per_block - 1) / per_block && t.file_bytes == 4096 + t.blocks * 4096 &&
                      t.volume_id[0] == 0x55 &&
                      t.fp8_scale == (fp8 ? std::optional<std::uint16_t>(kScale) : std::nullopt) &&
                      t.nvfp4_scale == (nvfp4 ? std::optional<std::uint32_t>(kMultiplier) : std::nullopt),
                  name + "another volume of format " + std::to_string(other) + " replaces the table");
            // As published before the tag: the row size tells the format (BF16 P12 never predates it).
            if (!nvfp4 && formats[other] != q4::NgramRowFormat::Bf16P12) {
                write_header(path, rows, row_bytes[other], 0x55, scale_of(other));
                check(q4::resolve_ngram_volume(path, ple).format == formats[other],
                      name + "an untagged volume of format " + std::to_string(other) + " is read by its row size");
            }
            write_header(path, rows + 1, row_bytes[other], 0x55, kScale, tags[other], multiplier_of(other));
            check(refused(), name + "another volume of another row count is refused");
        }
        write_header(path, rows, 90, 0x55, 0, 4, 0);
        check(refused(), name + "an NVFP4 volume without a multiplier is refused");
        write_header(path, rows, 90, 0x55, 0, 4, 0x80000001U);
        check(refused(), name + "an NVFP4 volume with a negative multiplier is refused");
        write_header(path, rows, 160, 0x55, kScale, 4, kMultiplier);
        check(refused(), name + "a tag that disagrees with the row size is refused");
        write_header(path, rows, 90, 0x55, 0, 9, kMultiplier);
        check(refused(), name + "an unknown format tag is refused");
        write_header(path, rows, 160, 0x55);
        check(refused(), name + "another FP8 volume without a recorded scale is refused");
        // NVIDIA's published FP8 volume (written before volumes recorded a scale): its id names its scale.
        write_header(path, rows, 160, 0x55);
        {
            constexpr std::uint8_t kNvidia[16] = {0x59, 0xE5, 0xD7, 0x7E, 0x80, 0x2A, 0xC9, 0x5D,
                                                  0x8F, 0xAF, 0x0A, 0x80, 0x0B, 0x8F, 0x23, 0x01};
            std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
            file.seekp(44);
            file.write(reinterpret_cast<const char*>(kNvidia), 16);
        }
        if (formats[own] != q4::NgramRowFormat::Fp8E4m3) {
            const q4::NgramTableConfig nvidia = q4::resolve_ngram_volume(path, ple);
            check(nvidia.format == q4::NgramRowFormat::Fp8E4m3 && nvidia.fp8_scale == std::uint16_t{0x3951},
                  name + "NVIDIA's published FP8 volume brings its known scale");
        }
        write_header(path, rows, 160, 0x55, 0xBA83);
        check(refused(), name + "a negative recorded scale is refused");
        write_header(path, rows, 160, 0x55, 0x7F80);
        check(refused(), name + "an infinite recorded scale is refused");
        write_header(path, rows, 200, 0x55);
        check(refused(), name + "a row size of no known format is refused");
    }
    // BF16 P12 rows: W + W/2 + 16 bytes (160 values -> 256 bytes, 16 rows per 4 KiB block), replacing an
    // FP8 artifact's table. The tag names the format; a row size that is not its formula is refused.
    {
        q4::PleConfig ple;
        ple.embed_dim             = 2560;
        ple.ngram.ngram_size      = 3;
        ple.ngram.heads_per_ngram = 8; // 16 heads of 160
        ple.table.format          = q4::NgramRowFormat::Fp8E4m3;
        ple.table.rows            = rows;
        ple.table.row_bytes       = 160;
        ple.table.volume_id.fill(0xAA);
        const auto refused = [&] {
            try {
                (void)q4::resolve_ngram_volume(path, ple);
            } catch (const std::runtime_error&) { return true; }
            return false;
        };
        write_header(path, rows, 256, 0x55, 0, 6, 0);
        const q4::NgramTableConfig p12 = q4::resolve_ngram_volume(path, ple);
        check(p12.format == q4::NgramRowFormat::Bf16P12 && p12.row_bytes == 256 && p12.rows_per_block == 16 &&
                  p12.blocks == (rows + 15) / 16 && p12.file_bytes == 4096 + p12.blocks * 4096 && !p12.fp8_scale &&
                  !p12.nvfp4_scale && p12.volume_id[0] == 0x55,
              "a BF16 P12 volume of 256-byte rows replaces the table");
        write_header(path, rows, 320, 0x55, 0, 6, 0);
        check(refused(), "a BF16 P12 tag with BF16 row bytes is refused");
        write_header(path, rows, 256, 0x55, 0, 7, 0);
        check(refused(), "a format tag past BF16 P12 is refused");
    }
    // Qwen4-35B-A3B's heads of 128: BF16 P12 rows of 208 bytes, 19 a block (a 144-byte tail), replacing its
    // FP8 table of 128-byte rows (the official FP8 checkpoint's own volume).
    {
        q4::PleConfig ple;
        ple.embed_dim             = 2048;
        ple.ngram.ngram_size      = 3;
        ple.ngram.heads_per_ngram = 8; // 16 heads of 128
        ple.table.format          = q4::NgramRowFormat::Fp8E4m3;
        ple.table.rows            = rows;
        ple.table.row_bytes       = 128;
        ple.table.volume_id.fill(0xAA);
        write_header(path, rows, 208, 0x55, 0, 6, 0);
        const q4::NgramTableConfig p12 = q4::resolve_ngram_volume(path, ple);
        check(p12.format == q4::NgramRowFormat::Bf16P12 && p12.row_bytes == 208 && p12.rows_per_block == 19 &&
                  p12.blocks == (rows + 18) / 19 && p12.file_bytes == 4096 + p12.blocks * 4096 && !p12.fp8_scale &&
                  p12.volume_id[0] == 0x55,
              "a BF16 P12 volume of 208-byte rows replaces a 128-wide FP8 table");
        write_header(path, rows, 256, 0x55, 0, 6, 0);
        bool refused = false;
        try {
            (void)q4::resolve_ngram_volume(path, ple);
        } catch (const std::runtime_error&) { refused = true; }
        check(refused, "a BF16 P12 volume of 160-wide rows is refused for 128-wide heads");
    }
}

// A corrupt header recording rows of 0 bytes, for a head width (150) no block format divides, where
// IQ4_NL's and NVFP4's row size is 0 too: refused, tagged or not, for another volume and for the artifact's
// own id, instead of dividing the block by its row size.
void test_zero_row_bytes(const std::filesystem::path& path) {
    q4::PleConfig ple;
    ple.embed_dim             = 2400;
    ple.ngram.ngram_size      = 3;
    ple.ngram.heads_per_ngram = 8; // 16 heads of 150
    ple.table.format          = q4::NgramRowFormat::Fp8E4m3;
    ple.table.rows            = 100'003;
    ple.table.row_bytes       = 150;
    ple.table.volume_id.fill(0xAA);
    check(ple.head_width() == 150, "the corrupt-header table has heads of 150");
    for (const std::uint16_t tag : {std::uint16_t{0}, std::uint16_t{2}, std::uint16_t{4}}) {
        for (const std::uint8_t id : {std::uint8_t{0x55}, std::uint8_t{0xAA}}) {
            write_header(path, ple.table.rows, 0, id, 0, tag, 0x380B6B3CU);
            bool refused = false;
            try {
                (void)q4::resolve_ngram_volume(path, ple);
            } catch (const std::runtime_error&) { refused = true; }
            check(refused, "a header of 0-byte rows (tag " + std::to_string(tag) + ", id " + std::to_string(id) +
                               ") is refused");
        }
    }
}

// The implicit `<artifact>.ngram` sidecar (resolve_default_ngram_volume) must be the artifact's own table: its format
// and volume id. Another table of the same geometry under that name (another id, or another format) is refused with
// an error that names --ngram-volume, which keeps taking such a table deliberately (RX-329).
void test_default_sidecar(const std::filesystem::path& path) {
    constexpr std::uint64_t rows = 100'003;
    q4::PleConfig ple;
    ple.embed_dim             = 2560;
    ple.ngram.ngram_size      = 3;
    ple.ngram.heads_per_ngram = 8; // 16 heads of 160
    ple.table.format          = q4::NgramRowFormat::Iq4Nl;
    ple.table.rows            = rows;
    ple.table.row_bytes       = 90;
    ple.table.file_bytes      = 4096 + (rows + 44) / 45 * kBlockBytes; // 45 rows a block, as config.json gives it
    ple.table.volume_id.fill(0xAA);
    // Refused with a message that names the explicit option; otherwise the message is "".
    const auto refusal = [&] {
        try {
            (void)q4::resolve_default_ngram_volume(path, ple);
        } catch (const std::runtime_error& error) { return std::string(error.what()); }
        return std::string();
    };
    write_header(path, rows, 90, 0xAA, 0, 2);
    const q4::NgramTableConfig own = q4::resolve_default_ngram_volume(path, ple);
    check(own.format == q4::NgramRowFormat::Iq4Nl && own.volume_id == ple.table.volume_id,
          "a default sidecar that is the artifact's own volume keeps the artifact's table");

    write_header(path, rows, 90, 0x55, 0, 2); // the artifact's format, another volume id
    check(refusal().find("--ngram-volume") != std::string::npos,
          "a default sidecar of another volume id in the artifact's format is refused, naming --ngram-volume");
    write_header(path, rows, 320, 0xAA, 0, 3); // the artifact's id, another format
    check(refusal().find("--ngram-volume") != std::string::npos,
          "a default sidecar of the artifact's id in another format is refused, naming --ngram-volume");
    write_header(path, rows, 320, 0x55, 0, 3);
    check(refusal().find("--ngram-volume") != std::string::npos,
          "a default sidecar of another id and another format is refused, naming --ngram-volume");

    // The explicit option is unchanged: the same files are accepted as a deliberate substitution.
    write_header(path, rows, 90, 0x55, 0, 2);
    const q4::NgramTableConfig other_id = q4::resolve_ngram_volume(path, ple);
    check(other_id.format == q4::NgramRowFormat::Iq4Nl && other_id.volume_id[0] == 0x55,
          "--ngram-volume still takes another volume of the artifact's format");
    write_header(path, rows, 320, 0x55, 0, 3);
    check(q4::resolve_ngram_volume(path, ple).format == q4::NgramRowFormat::Bf16,
          "--ngram-volume still takes another format");
}

} // namespace

int main() {
    const auto path = infernix::test::unique_temp_path("infernix_ngram_volume_test.ngram");
    try {
        const q4::NgramTableConfig table = make_volume(path);
        const q4::NgramVolume volume(path, table);
        std::mt19937 rng(20261004);

        // Random rows (cold): one read per distinct block.
        std::vector<std::uint32_t> rows(500);
        for (auto& r : rows) { r = static_cast<std::uint32_t>(rng() % kRows); }
        auto before = volume.counters();
        check(rows_match(rows, read(volume, rows)), "random rows equal the oracle");
        check(volume.counters().reads - before.reads == distinct_blocks(rows), "one read per distinct block");

        // Duplicates and rows sharing a block, in one call: one read per distinct block.
        const std::uint32_t base = 1'000'000 / kRowsPerBlock * kRowsPerBlock; // a block's first row
        std::vector<std::uint32_t> shared{base, base + 1, base + 5, base, base + 1, base + kRowsPerBlock * 3};
        before = volume.counters();
        check(rows_match(shared, read(volume, shared)), "duplicates and shared blocks equal the oracle");
        check(volume.counters().reads - before.reads == 2, "two distinct blocks, two reads");

        // More than 64 distinct blocks: the ring wraps.
        std::vector<std::uint32_t> many;
        for (std::uint32_t b = 0; b < 200; ++b) { many.push_back((b * 37 + 11) * kRowsPerBlock + b % kRowsPerBlock); }
        before = volume.counters();
        check(rows_match(many, read(volume, many)), "200 distinct blocks equal the oracle");
        check(volume.counters().reads - before.reads == 200, "200 reads through a 64-block ring");

        // The same rows again: host-cache hits, no reads.
        before = volume.counters();
        check(rows_match(many, read(volume, many)), "cached rows equal the oracle");
        check(volume.counters().reads == before.reads && volume.counters().hits - before.hits == many.size(),
              "a second call hits the cache");
        check(volume.cached(many), "cached() reports rows already read");
        std::vector<std::uint32_t> with_new = many;
        std::uint32_t unread = 7;
        const auto seen = [&](std::uint32_t r) {
            return std::find(rows.begin(), rows.end(), r) != rows.end() ||
                   std::find(shared.begin(), shared.end(), r) != shared.end() ||
                   std::find(many.begin(), many.end(), r) != many.end();
        };
        while (seen(unread)) { unread += 9973; }
        with_new.push_back(unread); // never read
        check(!volume.cached(with_new), "cached() reports a row not yet read");
        check(!volume.cached(std::vector<std::uint32_t>{static_cast<std::uint32_t>(kRows)}), "cached() rejects a row past the table");

        // The startup read-rate probe times real reads on the large-call route and leaves the row cache
        // and counters alone; a zero time limit stops it after its first round.
        before                  = volume.counters();
        const auto probe        = volume.probe_reads(64, 60.0);
        const auto rounds       = volume.probe_reads(1000, 60.0);
        const auto limited      = volume.probe_reads(1'000'000, 0.0);
        check(probe.reads == 64 && probe.seconds > 0.0 && probe.reads_per_second() > 0.0,
              "the read probe completes its reads and times them");
        check(rounds.reads == 1000, "the read probe completes a count that is not a whole number of rounds");
        check(limited.reads == q4::NgramVolume::kReadThreads * q4::NgramVolume::kParallelInFlight,
              "the read probe stops at its time limit after its first round");
        check(volume.counters().rows == before.rows && volume.counters().reads == before.reads &&
                  volume.counters().hits == before.hits && volume.cached(many) && !volume.cached(with_new),
              "the read probe leaves the counters and the row cache unchanged");
        // Ten blocks a token: a 16,384-token call reads 163,840, and a drive without a measured rate never finishes.
        check(q4::NgramVolume::prompt_read_seconds(16384.0, 327680.0) == 0.5 &&
                  q4::NgramVolume::prompt_read_seconds(4096.0, 81920.0) == 0.5 &&
                  q4::NgramVolume::prompt_read_seconds(256.0, 0.0) > 1e30,
              "a prompt call's read time follows from the probed rate");

        // Two rows of one cache slot (the slot is a hash of the row id; brute-force a collision).
        const auto slot_of = [](std::uint32_t row) { return (row * 2654435761U) >> 12U; };
        std::uint32_t a = 0, b = 0;
        for (std::uint32_t r = 1; r < kRows && b == 0; ++r) {
            if (slot_of(r) == slot_of(0)) { b = r; }
        }
        check(b != 0, "the test found two rows sharing a cache slot");
        const std::vector<std::uint32_t> pair{a, b, a, b};
        check(rows_match(pair, read(volume, pair)), "rows sharing a cache slot return their own bytes");
        check(rows_match(pair, read(volume, pair)), "and again after evicting each other");

        // A prefill-sized call (thousands of distinct blocks, duplicates and cache-slot collisions):
        // the multi-threaded route, then every row from the cache.
        std::vector<std::uint32_t> large(20000);
        for (auto& r : large) { r = static_cast<std::uint32_t>(rng() % kRows); }
        for (std::size_t i = 0; i < 2000; ++i) { large[rng() % large.size()] = large[rng() % large.size()]; }
        const std::uint64_t large_blocks = [&] {
            std::set<std::uint32_t> missing;
            for (const auto r : large) {
                if (!volume.cached(std::vector<std::uint32_t>{r})) { missing.insert(r / kRowsPerBlock); }
            }
            return static_cast<std::uint64_t>(missing.size());
        }();
        check(large_blocks >= 4000, "the large call has thousands of uncached blocks");
        before = volume.counters();
        check(rows_match(large, read(volume, large)), "a prefill-sized call equals the oracle");
        check(volume.counters().reads - before.reads == large_blocks, "one read per distinct uncached block");
        check(rows_match(large, read(volume, large)), "the large call's rows again equal the oracle");

        // The row cache's state after a large cold call: each slot holds
        // the last row, in (block, index) order, that maps to it, so a second call hits exactly the rows still in their slot.
        {
            const q4::NgramVolume fresh(path, table);
            std::vector<std::uint32_t> big(40000);
            for (auto& r : big) { r = static_cast<std::uint32_t>(rng() % kRows); }
            for (std::size_t i = 0; i < 6000; ++i) { big[rng() % big.size()] = big[rng() % big.size()]; }
            std::vector<std::uint64_t> order;
            for (std::size_t i = 0; i < big.size(); ++i) { order.push_back((std::uint64_t{big[i] / kRowsPerBlock} << 32U) | i); }
            std::sort(order.begin(), order.end());
            std::map<std::uint32_t, std::uint32_t> slot_row; // slot -> the row the call leaves in it
            for (const std::uint64_t m : order) {
                const auto i = static_cast<std::size_t>(m & 0xFFFFFFFFULL);
                slot_row[slot_of(big[i])] = big[i];
            }
            std::uint64_t expected_hits = 0;
            for (const auto r : big) { expected_hits += slot_row[slot_of(r)] == r ? 1U : 0U; }
            check(expected_hits < big.size() && expected_hits > big.size() / 2, "the large cold call has slot collisions to order");
            check(rows_match(big, read(fresh, big)), "a large cold call equals the oracle");
            const auto cold_counters = fresh.counters();
            check(rows_match(big, read(fresh, big)), "and again");
            check(fresh.counters().hits - cold_counters.hits == expected_hits,
                  "the second call hits exactly the rows the first left in their slots (hits " +
                      std::to_string(fresh.counters().hits - cold_counters.hits) + ", expected " + std::to_string(expected_hits) + ")");
            check(fresh.rows_in_ram() == slot_row.size(), "the cache counts the slots the call filled");
        }

        // Calls of thousands of cold misses over few distinct blocks, either side of the 512-block parallel dispatch
        // (the miss list is long enough for the radix order whatever the block count): every row
        // equals the oracle, one read per distinct block, and the first row of each block found where the order puts it.
        for (const std::uint32_t distinct : {1U, 2U, 300U, 511U, 512U, 513U, 2000U}) {
            const q4::NgramVolume cold(path, table);
            std::vector<std::uint32_t> rows_in_blocks(4000);
            for (std::size_t i = 0; i < rows_in_blocks.size(); ++i) {
                const std::uint32_t block = static_cast<std::uint32_t>((i * 7919U) % distinct) * 3U + 3U;
                rows_in_blocks[i]          = block * kRowsPerBlock + static_cast<std::uint32_t>((i * 13U) % kRowsPerBlock);
            }
            std::shuffle(rows_in_blocks.begin(), rows_in_blocks.end(), rng);
            const std::uint64_t expected_reads = distinct_blocks(rows_in_blocks);
            check(expected_reads == std::min<std::uint64_t>(distinct, rows_in_blocks.size()),
                  "the call spans the intended number of blocks");
            check(rows_match(rows_in_blocks, read(cold, rows_in_blocks)), "a long miss list over few blocks equals the oracle");
            check(cold.counters().reads == expected_reads,
                  "one read per distinct block: " + std::to_string(expected_reads) + " blocks");
            check(rows_match(rows_in_blocks, read(cold, rows_in_blocks)), "and again from the cache");
        }

        bool threw = false;
        try {
            (void)read(volume, {static_cast<std::uint32_t>(kRows)});
        } catch (const std::out_of_range&) { threw = true; }
        check(threw, "a row past the table throws out_of_range");

        // RAM residency: the whole table read at open into memory locked for the CPU (not page-locked for
        // the device); every call is served from it with the volume's bytes and no further reads.
        {
            q4::NgramTableRead reading(path, table);
            const q4::NgramVolume ram(path, table, &reading);
            // Two seconds beside the read: on a busy PC the thread that reads starts late, and the one that waits wakes late.
            check(ram.resident() && ram.resident_read_seconds() > 0.0 && ram.resident_waited_seconds() <= ram.resident_read_seconds() + 2.0,
                  "a resident table reports its residency and its read");
            const auto opened = ram.counters();
            check(rows_match(rows, read(ram, rows)) && rows_match(shared, read(ram, shared)) &&
                      rows_match(many, read(ram, many)) && rows_match(large, read(ram, large)) &&
                      rows_match(pair, read(ram, pair)),
                  "resident rows equal the oracle");
            check(ram.counters().reads == opened.reads, "a resident table reads nothing after its open");
            if (const std::string why = ram.resident_lock_failure(); !why.empty()) {
                std::printf("note: the resident table was not locked in RAM (%s)\n", why.c_str());
            }
            threw = false;
            try {
                (void)read(ram, {static_cast<std::uint32_t>(kRows)});
            } catch (const std::out_of_range&) { threw = true; }
            check(threw, "a resident row past the table throws out_of_range");
        }

        // A read that fails says so to the volume that takes it, one nobody takes ends with its owner, and none is taken twice.
        {
            const auto missing = infernix::test::unique_temp_path("infernix_ngram_missing_test.ngram");
            q4::NgramTableRead absent(missing, table);
            q4::NgramTableConfig longer = table;
            longer.blocks += 1024;
            q4::NgramTableRead cut(path, longer);
            auto other = table;
            other.volume_id[0] ^= 1;
            q4::NgramTableRead wrong_id(path, other);
            other = table;
            other.fp8_scale = 0x3f80;
            q4::NgramTableRead wrong_scale(path, other);
            other = table;
            other.format = q4::NgramRowFormat::Nvfp4;
            q4::NgramTableRead wrong_format(path, other);
            int refused = 0;
            for (q4::NgramTableRead* read : {&absent, &cut, &wrong_id, &wrong_scale, &wrong_format}) {
                try {
                    (void)read->take();
                } catch (const std::exception&) { ++refused; }
            }
            check(refused == 5, "a table read that failed was handed over");
            // A different valid pre-read must not supply the consumer's payload.
            const auto second = infernix::test::unique_temp_path("infernix_other_volume.ngram");
            {
                q4::NgramTableRead foreign(second, make_volume(second));
                threw = false;
                try { q4::NgramVolume bad(path, table, &foreign); } catch (const std::runtime_error&) { threw = true; }
                check(threw, "a different pre-read path was accepted");
            }
            std::filesystem::remove(second);
            { const q4::NgramTableRead dropped(path, table); }
            q4::NgramTableRead once(path, table);
            (void)once.take();
            threw = false;
            try {
                (void)once.take();
            } catch (const std::logic_error&) { threw = true; }
            check(threw, "a table was handed over twice");
        }

        q4::NgramTableConfig wrong = table;
        wrong.file_bytes += 4096;
        threw = false;
        try {
            const q4::NgramVolume bad(path, wrong);
        } catch (const std::runtime_error&) { threw = true; }
        check(threw, "a volume of the wrong size is refused at open");
        const auto headers = infernix::test::unique_temp_path("infernix_ngram_resolve_test.ngram");
        test_resolve(headers); // its own file: the volume above holds `path` without write sharing
        test_zero_row_bytes(headers);
        test_default_sidecar(headers);
        std::error_code removed;
        std::filesystem::remove(headers, removed);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        ++failures;
    }
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    std::printf(failures == 0 ? "ngram volume checks passed\n" : "FAIL: %d checks failed\n", failures);
    return failures == 0 ? 0 : 1;
}
