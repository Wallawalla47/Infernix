// The dense projections' test data itself: packed weights with no equal rows (so a kernel that reads
// another row, tile or segment's codes or scales gives other numbers), inputs without a period whose
// groups and columns differ in size, and row samples that reach a tile's interior. Host-only.

#include "ops/hashed_inputs.h"
#include "ops/quantized_weight.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::test;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

void check_weight(QType qtype, const char* name) {
    constexpr std::int32_t kRows = 4096, kColumns = 256;
    quantized_weight::PatternedWeightOptions options;
    if (qtype == QType::NVFP4) {
        options.weight_scale_divisor = 0.125F;
        options.input_scale_divisor  = 3.5F;
    }
    const auto weight = quantized_weight::make_patterned_weight(qtype, kRows, kColumns, 811U, options);
    // Codes and scales apart: a fixture whose codes differ but whose scales repeat still hides a wrong scale.
    std::set<std::vector<std::uint8_t>> codes;
    std::vector<std::vector<float>> rows(kRows);
    const std::size_t row_bytes = static_cast<std::size_t>(weight.code_plane_bytes) / kRows;
    for (std::int32_t row = 0; row < kRows; ++row) {
        const auto* at = weight.payload.data() + static_cast<std::size_t>(row) * row_bytes;
        const bool fresh = codes.insert({at, at + row_bytes}).second;
        if (!fresh) {
            check(false, std::string(name) + ": row " + std::to_string(row) + " repeats an earlier row's codes");
            return;
        }
        for (std::int32_t column = 0; column < kColumns; ++column) {
            rows[row].push_back(static_cast<float>(quantized_weight::logical_weight_fp64(weight, row, column)));
        }
    }
    for (const std::int32_t distance : {8, 16, 128, 1024, 2048}) {
        std::int32_t same = 0;
        for (std::int32_t row = 0; row + distance < kRows; ++row) { same += rows[row] == rows[row + distance]; }
        check(same == 0, std::string(name) + ": " + std::to_string(same) + " rows equal the row " +
                             std::to_string(distance) + " further on");
    }
}

// The scales alone, NVFP4's: the words of two 128-row tiles and of rows 8 apart differ.
void check_nvfp4_scales() {
    constexpr std::int32_t kRows = 1024, kColumns = 256;
    quantized_weight::PatternedWeightOptions options;
    options.weight_scale_divisor = 0.125F;
    options.input_scale_divisor  = 3.5F;
    const auto weight = quantized_weight::make_patterned_weight(QType::NVFP4, kRows, kColumns, 811U, options);
    const auto* scales = weight.payload.data() + weight.scale_plane_offset;
    const std::size_t tile_bytes = static_cast<std::size_t>(kColumns / 64) * 512;
    for (std::int32_t tile = 1; tile < kRows / 128; ++tile) {
        check(!std::equal(scales, scales + tile_bytes, scales + tile * tile_bytes),
              "NVFP4: scale tile " + std::to_string(tile) + " equals tile 0");
    }
}

void check_activation() {
    constexpr std::int32_t kRows = 4096, kColumns = 16;
    const auto bits = hashed_inputs::activation_bits(kRows, kColumns, 812U);
    for (const std::int32_t period : {16, 256, 512}) {
        std::int32_t same = 0;
        for (std::int32_t row = 0; row + period < kRows; ++row) { same += bits[row] == bits[row + period]; }
        check(same < kRows / 8, "activation: repeats after " + std::to_string(period) + " rows");
    }
    std::int32_t group_pairs = 0, column_pairs = 0;
    std::vector<float> column_peak(kColumns, 0.0F);
    for (std::int32_t column = 0; column < kColumns; ++column) {
        float previous = 0.0F;
        for (std::int32_t group = 0; group < kRows / 16; ++group) {
            float peak = 0.0F;
            for (std::int32_t row = 16 * group; row < 16 * group + 16; ++row) {
                peak = std::max(peak, std::fabs(bf16_to_f32(bits[static_cast<std::size_t>(column) * kRows + row])));
            }
            group_pairs += group != 0 && (peak > 1.5F * previous || previous > 1.5F * peak);
            previous = peak;
            column_peak[column] = std::max(column_peak[column], peak);
        }
        column_pairs += column != 0 && column_peak[column] != column_peak[column - 1];
    }
    check(group_pairs > kColumns * (kRows / 16 - 1) / 2, "activation: neighbouring groups of 16 have like sizes");
    check(column_pairs > kColumns / 3, "activation: neighbouring columns have the same largest value");
}

void check_rows() {
    for (const std::int32_t extent : {1024, 5120, 14336, 34816, 248320}) {
        const auto rows = hashed_inputs::spread_rows(extent);
        std::set<std::int32_t> offsets, tile_offsets;
        for (const std::int32_t row : rows) {
            check(row >= 0 && row < extent, "rows: out of range");
            offsets.insert(row % 16);
            tile_offsets.insert(row % 128);
        }
        const std::string at = "rows of " + std::to_string(extent) + ": ";
        check(rows.size() >= 32, at + "fewer than 32");
        check(offsets.size() == 16, at + "not every offset of a 16-row group");
        check(tile_offsets.count(0) && tile_offsets.count(127), at + "no tile edge");
        check(tile_offsets.size() >= 24, at + "too few offsets of a 128-row tile");
    }
}

} // namespace

int main() {
    check_weight(QType::NVFP4, "NVFP4");
    check_weight(QType::FP8_E4M3FN_ROW_BF16, "FP8 row-BF16");
    check_weight(QType::FP8_E4M3FN_ROW_F32, "FP8 row-F32");
    check_nvfp4_scales();
    check_activation();
    check_rows();
    std::cout << (failures == 0 ? "OK" : "FAIL") << " test fixtures\n";
    return failures == 0 ? 0 : 1;
}
