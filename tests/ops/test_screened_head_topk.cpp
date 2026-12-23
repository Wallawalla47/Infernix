// ops::screened_head_fit and ops::screened_head_topk (the 5,120- and 6,656-wide screened heads, candidates RV-41) against
// host oracles, at 6,656 on an nvfp4_rg16_v1 head and at 5,120 on an FP8 row-scaled (BF16 scales), a row-split q8_g32_fp16 and two NVFP4 (block_scale_k16_m128x4, multiplier and
// divisor forms) heads of 8,192 x 5,120 (512 items over the device's screen CTAs, so each CTA streams several), valid_rows =
// 8,176.
//
// Fit: the screen's bytes against a host replay of the documented fit (every step an explicitly rounded FP32
// operation, binary16 by round to nearest even), for every 13th row and the planted rows, all its groups; and at
// screened_head_top's widths (2,560 and 2,048, a load-time fit of a head stored without its screen), every row and
// group of 512-row FP8 row-scaled, row-split q8_g32_fp16 and NVFP4 heads.
//
// Top sixteen, over 120 columns (eight requests of 15 drafts), each column alone (T = 1 at its own offset) and in calls
// of T = 16, 5, 8, 9, 15, 17, 24, 25, 32, 33, 49, 56 and 120 (every screen tile width of a pass, one pass and several, full
// and ragged):
// - columns with planted rows (the even columns below 16, and columns 32 and 40 in a call's second pass: 16 rows
//   aligned with the column's signs, at distinct magnitudes, so their exact scores exceed every other valid row's
//   by far): the candidates equal the FP64 top sixteen exactly; a planted row past valid_rows with a still larger
//   score never appears;
// - every column: each candidate's score is its row's FP64 dot within the FP32 summation bound
//   |s - e| <= 2^-12 sum |w x| + 1e-30, the candidates are distinct valid rows in descending score order (equal
//   scores in ascending row order);
// - column invariance: a column's candidates and scores are the same bits in every call that holds it, at any
//   offset, pass or tile width (each against the column's own T = 1 call);
// - CUDA Graph replays of the T = 16 and T = 120 calls give the columns' bits.
// The recall of the FP64 top sixteen on the unplanted columns below 16 is reported (the screen's quality on this
// synthetic head), not asserted: the contract promises the exact top sixteen only for rows the screen selects.
#include "ops/op_family.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "infernix/ops/screened_head.h"
#include "ops/input_projection_test_common.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iostream>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

using namespace infernix;
using namespace infernix::test;
using namespace infernix::test::input_projection;

namespace {

namespace qw = quantized_weight;

constexpr int kRows    = 8192;
constexpr int kValid   = kRows - 16;
constexpr int kColumns = 120; // eight requests of 15 drafts
constexpr int kTop     = 16;

int g_width = 5120; // the head's width, a screened_topk_width: the test runs at each

// Planted columns: the even ones below 16 and two in a call's second pass of 32 columns.
bool planted_column(int column) { return column < 16 ? column % 2 == 0 : column == 32 || column == 40; }
// The columns whose every row's FP64 score the test computes: those below 16 and the planted ones.
bool exact_column(int column) { return column < 16 || planted_column(column); }

int failures = 0;

void fail(const std::string& what) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

std::uint32_t next(std::uint32_t& state) { return state = state * 1664525U + 1013904223U; }

// x: BF16 [g_width, 120] in [-1, 1].
std::vector<std::uint16_t> make_x() {
    std::vector<std::uint16_t> x(static_cast<std::size_t>(g_width) * kColumns);
    std::uint32_t state = 0x5EEDU;
    for (auto& v : x) {
        const float unit = static_cast<float>(static_cast<std::int32_t>(next(state) >> 8) - (1 << 23)) /
                           static_cast<float>(1 << 23);
        v = f32_to_bf16(unit);
    }
    return x;
}

float x_value(const std::vector<std::uint16_t>& x, int column, int k) {
    return bf16_to_f32(x[static_cast<std::size_t>(column) * g_width + k]);
}

int planted_row(int column, int j) { return 64 + column * 200 + j * 7; } // column 40's last: 8,169 < valid_rows
constexpr int kInvalidPlant = kRows - 3; // past valid_rows

// An nvfp4_rg16_v1 head (Muse Glimmer 1.5's): 144-byte units of 16 rows x 16 elements, row group major. Element j of row r:
// the low (r % 16 < 8) or high nibble of byte 32 (j / 4) + 4 (r % 8) + j % 4; its E4M3 scale byte 128 + r % 16.
struct Rg16Place {
    std::size_t code;
    int shift;
    std::size_t scale;
};
Rg16Place rg16_place(int width, int row, int k) {
    const std::size_t unit = (static_cast<std::size_t>(row / 16) * (width / 16) + k / 16) * 144;
    const int r = row % 16, j = k % 16;
    return {unit + 32 * (j / 4) + 4 * (r % 8) + j % 4, r < 8 ? 0 : 4, unit + 128 + r};
}

// Hashed codes, and scales of 2^-9 to 2^-6: below every planted row's.
qw::PackedWeight rg16_head(int rows, int width, float multiplier) {
    qw::PackedWeight out;
    out.payload.resize(static_cast<std::size_t>(rows) * width / 256 * 144);
    std::uint32_t state = 0x4616U;
    for (std::size_t at = 0; at < out.payload.size(); ++at) {
        const std::uint32_t draw = next(state) >> 8;
        out.payload[at]          = static_cast<std::uint8_t>(at % 144 < 128 ? draw : 1 + draw % 24);
    }
    out.code_plane_bytes         = out.payload.size();
    Weight& w                    = out.weight;
    w.qtype                      = QType::NVFP4_MUL;
    w.layout                     = QuantLayout::Rg16;
    w.payload_bytes              = out.payload.size();
    w.ndim                       = 2;
    w.n = w.shape[0] = w.padded_shape[0] = rows;
    w.k = w.shape[1] = w.padded_shape[1] = width;
    w.weight_multiplier          = multiplier;
    return out;
}

// Rows aligned with the planted columns' signs, at decreasing code magnitudes; row kInvalidPlant aligned with column 0
// at the largest magnitude (and, FP8, a doubled row scale).
void plant(qw::PackedWeight& head, const std::vector<std::uint16_t>& x) {
    if (head.weight.qtype == QType::NVFP4_MUL) { // as NVFP4 below, at the units' places
        const auto put = [&](int row, int column, std::uint8_t scale_word) {
            for (int k = 0; k < g_width; ++k) {
                const float v       = x_value(x, column, k);
                const unsigned code = v == 0.0F ? 0U : v < 0.0F ? 0x0FU : 0x07U;
                const Rg16Place at  = rg16_place(g_width, row, k);
                std::uint8_t& byte  = head.payload[at.code];
                byte                = static_cast<std::uint8_t>((byte & ~(0x0FU << at.shift)) | (code << at.shift));
                head.payload[at.scale] = scale_word;
            }
        };
        for (int column = 0; column < kColumns; ++column) {
            if (!planted_column(column)) { continue; }
            for (int j = 0; j < kTop; ++j) { put(planted_row(column, j), column, static_cast<std::uint8_t>(0x38 - j)); }
        }
        put(kInvalidPlant, 0, 0x40);
        return;
    }
    if (head.weight.qtype == QType::NVFP4) {
        // E2M1 codes of magnitude 6 (index 7) with the column's signs; every block scale of the row the E4M3 word
        // 0x38 - j (1.0, 0.9375, ..., 0.28125), the invalid row's 0x40 (2.0).
        const auto put = [&](int row, int column, std::uint8_t scale_word) {
            for (int k = 0; k < g_width; ++k) {
                const float v           = x_value(x, column, k);
                const std::uint8_t code = v == 0.0F ? 0 : static_cast<std::uint8_t>(v < 0.0F ? 0x0F : 0x07);
                std::uint8_t& byte      = head.payload[static_cast<std::size_t>(row) * (g_width / 2) + k / 2];
                byte = static_cast<std::uint8_t>((k & 1) == 0 ? (byte & 0xF0U) | code : (byte & 0x0FU) | (code << 4));
            }
            for (int group = 0; group < g_width / 16; ++group) {
                const std::size_t at = head.scale_plane_offset +
                                       static_cast<std::size_t>((row / 128) * (g_width / 64) + group / 4) * 512U +
                                       static_cast<std::size_t>(row % 32) * 16U +
                                       static_cast<std::size_t>((row % 128) / 32) * 4U + static_cast<std::size_t>(group % 4);
                head.payload[at] = scale_word;
            }
        };
        for (int column = 0; column < kColumns; ++column) {
            if (!planted_column(column)) { continue; }
            for (int j = 0; j < kTop; ++j) { put(planted_row(column, j), column, static_cast<std::uint8_t>(0x38 - j)); }
        }
        put(kInvalidPlant, 0, 0x40);
        return;
    }
    const bool fp8 = head.weight.qtype == QType::FP8_E4M3FN_ROW_BF16;
    const auto put = [&](int row, int column, int j) {
        for (int k = 0; k < g_width; ++k) {
            const float v = x_value(x, column, k);
            std::uint8_t code;
            if (fp8) {
                const std::uint8_t magnitude = static_cast<std::uint8_t>(0x7e - j); // 448, 416, 384, ...
                code = v == 0.0F ? 0 : static_cast<std::uint8_t>(v < 0.0F ? 0x80 | magnitude : magnitude);
            } else {
                const int magnitude = 127 - 6 * j;
                code = static_cast<std::uint8_t>(static_cast<std::int8_t>(v == 0.0F ? 0 : (v < 0.0F ? -magnitude : magnitude)));
            }
            head.payload[static_cast<std::size_t>(row) * g_width + k] = code;
        }
    };
    for (int column = 0; column < kColumns; ++column) {
        if (!planted_column(column)) { continue; }
        for (int j = 0; j < kTop; ++j) { put(planted_row(column, j), column, j); }
    }
    put(kInvalidPlant, 0, 0);
    if (fp8) {
        qw::detail::store_u16_le(head.payload, head.scale_plane_offset + static_cast<std::size_t>(kInvalidPlant) * 2,
                                 0x3c00U); // 2^-7: above every fixture row scale (2^-9 x [1, 1.75])
    }
}

// The head's dequantized FP32 values of one row, as the Op decodes them (FP8 code times the BF16 row scale, or the
// q8 code times its group's binary16 scale, each one rounded FP32 product).
std::vector<float> row_values(const qw::PackedWeight& head, int row, int k_ = g_width) {
    std::vector<float> w(k_);
    if (head.weight.qtype == QType::NVFP4_MUL) {
        for (int k = 0; k < k_; ++k) {
            const Rg16Place at  = rg16_place(k_, row, k);
            const auto code     = static_cast<std::uint8_t>((head.payload[at.code] >> at.shift) & 0x0FU);
            const float product = static_cast<float>(qw::detail::decode_e2m1(code) * qw::detail::decode_e4m3fn(head.payload[at.scale]));
            w[k]                = product * head.weight.weight_multiplier;
        }
        return w;
    }
    if (head.weight.qtype == QType::NVFP4) {
        // The documented decode: the E2M1 code (low nibble first) times its block's E4M3 scale (the stored
        // block_scale_k16_m128x4 permutation), exact in FP32, times the matrix coefficient fl32(multiplier) or
        // fl32(1 / divisor) in one rounded FP32 product.
        const float alpha = head.weight.weight_multiplier > 0.0F ? head.weight.weight_multiplier
                                                                 : 1.0F / head.weight.weight_scale_divisor;
        for (int k = 0; k < k_; ++k) {
            const std::uint8_t byte = head.payload[static_cast<std::size_t>(row) * (k_ / 2) + k / 2];
            const std::uint8_t code = (k & 1) == 0 ? (byte & 0x0FU) : (byte >> 4);
            const int group         = k / 16;
            const std::size_t at    = head.scale_plane_offset +
                                   static_cast<std::size_t>((row / 128) * (k_ / 64) + group / 4) * 512U +
                                   static_cast<std::size_t>(row % 32) * 16U +
                                   static_cast<std::size_t>((row % 128) / 32) * 4U + static_cast<std::size_t>(group % 4);
            const float product =
                static_cast<float>(qw::detail::decode_e2m1(code) * qw::detail::decode_e4m3fn(head.payload[at]));
            w[k] = product * alpha;
        }
        return w;
    }
    if (head.weight.qtype == QType::FP8_E4M3FN_ROW_BF16) {
        const float scale = qw::detail::bf16_to_f32(
            qw::detail::load_u16_le(head.payload, head.scale_plane_offset + static_cast<std::size_t>(row) * 2));
        for (int k = 0; k < k_; ++k) {
            w[k] = static_cast<float>(qw::detail::decode_e4m3fn(head.payload[static_cast<std::size_t>(row) * k_ + k])) *
                   scale;
        }
    } else {
        for (int k = 0; k < k_; ++k) {
            const float scale = qw::detail::f16_to_f32(qw::detail::load_u16_le(
                head.payload, head.scale_plane_offset + (static_cast<std::size_t>(row) * (k_ / head.weight.group) + k / head.weight.group) * 2));
            w[k] = static_cast<float>(static_cast<std::int8_t>(head.payload[static_cast<std::size_t>(row) * k_ + k])) *
                   scale;
        }
    }
    return w;
}

// ---- The fit's host replay

float half_round(float v) { return qw::detail::f16_to_f32(qw::detail::f32_to_f16(v)); }

int q2_code(float w, float reciprocal) {
    const float product = w * reciprocal;
    return std::max(-2, std::min(1, static_cast<int>(std::nearbyint(product))));
}

float q2_reciprocal(float scale) { return scale != 0.0F ? 1.0F / scale : 0.0F; }

float q2_error(const float* w, float scale) {
    const float reciprocal = q2_reciprocal(scale);
    float sse              = 0.0F;
    for (int i = 0; i < 64; ++i) {
        const float e = std::fma(-static_cast<float>(q2_code(w[i], reciprocal)), scale, w[i]);
        sse           = std::fma(e, e, sse);
    }
    return sse;
}

// The group's 16 code bytes and binary16 scale word.
void fit_group(const float* w, std::uint8_t (&codes)[16], std::uint16_t& scale_word) {
    float amax = 0.0F, energy = 0.0F;
    for (int i = 0; i < 64; ++i) {
        amax   = std::max(amax, std::fabs(w[i]));
        energy = std::fma(w[i], w[i], energy);
    }
    float scale = 0.0F;
    if (amax > 0.0F) {
        float best_error    = INFINITY;
        const auto consider = [&](float candidate) {
            const float rounded = half_round(candidate);
            if (rounded == 0.0F || !std::isfinite(rounded)) { return; }
            const float error = q2_error(w, rounded);
            if (error < best_error) {
                best_error = error;
                scale      = rounded;
            }
        };
        for (int sign = 1; sign >= -1; sign -= 2) {
            for (int i = 0; i < 29; ++i) {
                const float step   = 0.025F * static_cast<float>(i);
                const float factor = 0.300F + step;
                const float base   = static_cast<float>(sign) * amax;
                consider(base * factor);
            }
        }
        const float canonical = half_round(amax);
        if (canonical > 0.0F && std::isfinite(canonical)) {
            const float base = 1.0F / canonical;
            float overlap = 0.0F, norm = 0.0F;
            for (int i = 0; i < 64; ++i) {
                const float c = static_cast<float>(q2_code(w[i], base));
                overlap       = std::fma(w[i], c, overlap);
                norm          = std::fma(c, c, norm);
            }
            if (norm > 0.0F) { consider(overlap / norm); }
        }
    }
    const float reciprocal = q2_reciprocal(scale);
    float overlap          = 0.0F;
    for (int b = 0; b < 16; ++b) {
        std::uint32_t byte = 0;
        for (int f = 0; f < 4; ++f) {
            const int c          = q2_code(w[4 * b + f], reciprocal);
            const float product  = static_cast<float>(c) * scale;
            overlap              = std::fma(w[4 * b + f], product, overlap);
            byte |= (static_cast<std::uint32_t>(c) & 3U) << (2 * f);
        }
        codes[b] = static_cast<std::uint8_t>(byte);
    }
    float stretched = scale;
    if (overlap > 0.0F) {
        const float ratio     = energy / overlap;
        const float candidate = scale * std::sqrt(ratio);
        if (std::isfinite(half_round(candidate))) { stretched = candidate; }
    }
    scale_word = qw::detail::f32_to_f16(stretched);
}

void check_fit(const std::string& label, const qw::PackedWeight& head, const Weight& screen) {
    const auto codes  = from_device<std::uint8_t>(screen.qdata, static_cast<std::size_t>(kRows) * (g_width / 4));
    const auto scales = from_device<std::uint16_t>(screen.scales, static_cast<std::size_t>(kRows) * (g_width / 64));
    std::vector<int> rows;
    for (int row = 0; row < kRows; row += 13) { rows.push_back(row); }
    for (int column = 0; column < kColumns; ++column) {
        if (!planted_column(column)) { continue; }
        for (int j = 0; j < kTop; ++j) { rows.push_back(planted_row(column, j)); }
    }
    rows.push_back(kInvalidPlant);
    for (const int row : rows) {
        const std::vector<float> w = row_values(head, row);
        for (int group = 0; group < g_width / 64; ++group) {
            std::uint8_t want[16];
            std::uint16_t want_scale = 0;
            fit_group(w.data() + group * 64, want, want_scale);
            const std::size_t at = static_cast<std::size_t>(row) * (g_width / 4) + group * 16;
            if (!std::equal(want, want + 16, codes.begin() + static_cast<std::ptrdiff_t>(at)) ||
                scales[static_cast<std::size_t>(row) * (g_width / 64) + group] != want_scale) {
                fail(label + ": fit row " + std::to_string(row) + " group " + std::to_string(group) + " (scale " +
                     std::to_string(scales[static_cast<std::size_t>(row) * (g_width / 64) + group]) + ", expected " +
                     std::to_string(want_scale) + ")");
                return;
            }
        }
    }
}

// The fit at a narrower width: every row and group of a `rows` x `k` head.
void check_fit_width(const std::string& label, qw::PackedWeight packed, int rows, int k) {
    DevicePackedWeight head_buffer(std::move(packed));
    const Weight head = head_buffer.view();
    DeviceBuffer storage(ops::screened_head_screen_bytes(rows, k));
    const Weight screen = ops::screened_head_screen(storage.p, rows, k);
    ops::screened_head_fit(head, screen, nullptr);
    cuda_synchronize();
    const int groups  = k / 64;
    const auto codes  = from_device<std::uint8_t>(screen.qdata, static_cast<std::size_t>(rows) * (k / 4));
    const auto scales = from_device<std::uint16_t>(screen.scales, static_cast<std::size_t>(rows) * groups);
    for (int row = 0; row < rows; ++row) {
        const std::vector<float> w = row_values(head_buffer.host, row, k);
        for (int group = 0; group < groups; ++group) {
            std::uint8_t want[16];
            std::uint16_t want_scale = 0;
            fit_group(w.data() + group * 64, want, want_scale);
            const std::size_t at = static_cast<std::size_t>(row) * (k / 4) + group * 16;
            if (!std::equal(want, want + 16, codes.begin() + static_cast<std::ptrdiff_t>(at)) ||
                scales[static_cast<std::size_t>(row) * groups + group] != want_scale) {
                fail(label + ": fit row " + std::to_string(row) + " group " + std::to_string(group));
                return;
            }
        }
    }
    failures += head_buffer.verify_preserved(label + " head");
}

// ---- The top sixteen

struct Exact {
    std::vector<double> score;     // [column][row], the exact columns' (exact_column)
    std::vector<double> magnitude; // sum |w x|
};

// The FP64 score and sum |w x| of one row and column.
std::pair<double, double> row_dot(const std::vector<float>& w, const std::vector<std::uint16_t>& x, int column) {
    double sum = 0.0, magnitude = 0.0;
    for (int k = 0; k < g_width; ++k) {
        const double p = static_cast<double>(w[k]) * x_value(x, column, k);
        sum += p;
        magnitude += std::fabs(p);
    }
    return {sum, magnitude};
}

Exact exact_scores(const qw::PackedWeight& head, const std::vector<std::uint16_t>& x) {
    Exact out{std::vector<double>(static_cast<std::size_t>(kColumns) * kRows),
              std::vector<double>(static_cast<std::size_t>(kColumns) * kRows)};
    for (int row = 0; row < kRows; ++row) {
        const std::vector<float> w = row_values(head, row);
        for (int column = 0; column < kColumns; ++column) {
            if (!exact_column(column)) { continue; }
            const auto [sum, magnitude] = row_dot(w, x, column);
            out.score[static_cast<std::size_t>(column) * kRows + row]     = sum;
            out.magnitude[static_cast<std::size_t>(column) * kRows + row] = magnitude;
        }
    }
    return out;
}

std::vector<int> oracle_top(const Exact& exact, int column) {
    std::vector<int> rows(kValid);
    std::iota(rows.begin(), rows.end(), 0);
    const double* s = exact.score.data() + static_cast<std::size_t>(column) * kRows;
    std::partial_sort(rows.begin(), rows.begin() + kTop, rows.end(),
                      [&](int a, int b) { return s[a] > s[b] || (s[a] == s[b] && a < b); });
    rows.resize(kTop);
    return rows;
}

struct Result {
    std::vector<std::int32_t> ids;
    std::vector<float> scores;
};

// The call over x's columns [first, first + columns).
Result run_topk(const Weight& head, const Weight& screen, const DeviceBuffer& x, int first, int columns,
                DeviceArena& workspace, cudaStream_t stream = nullptr) {
    DeviceBuffer ids(static_cast<std::size_t>(kTop) * columns * 4), scores(static_cast<std::size_t>(kTop) * columns * 4);
    Tensor xt(static_cast<std::uint8_t*>(x.p) + static_cast<std::size_t>(first) * g_width * 2, DType::BF16, {g_width, columns});
    Tensor id_t(ids.p, DType::I32, {kTop, columns});
    Tensor score_t(scores.p, DType::FP32, {kTop, columns});
    ops::screened_head_topk(xt, head, screen, kValid, ops::ScreenedHeadPolicy{}, id_t, score_t, workspace, stream);
    cuda_synchronize();
    return {from_device<std::int32_t>(ids, static_cast<std::size_t>(kTop) * columns),
            from_device<float>(scores, static_cast<std::size_t>(kTop) * columns)};
}

void check_head(const std::string& label, qw::PackedWeight packed, const std::vector<std::uint16_t>& x_bits) {
    plant(packed, x_bits);
    DevicePackedWeight head_buffer(std::move(packed));
    const Weight head = head_buffer.view();
    DeviceBuffer screen_storage(ops::screened_head_screen_bytes(kRows, g_width));
    const Weight screen = ops::screened_head_screen(screen_storage.p, kRows, g_width);
    ops::screened_head_fit(head, screen, nullptr);
    cuda_synchronize();
    check_fit(label, head_buffer.host, screen);

    const Exact exact     = exact_scores(head_buffer.host, x_bits);
    const DeviceBuffer x  = to_device(x_bits);
    DeviceArena workspace(ops::screened_head_topk_workspace_bytes(kColumns));

    // Each column alone (T = 1 at its own offset): the reference of every call's column, checked against FP64.
    std::vector<Result> alone;
    double recall_sum  = 0.0;
    int recall_columns = 0;
    for (int column = 0; column < kColumns; ++column) {
        alone.push_back(run_topk(head, screen, x, column, 1, workspace));
        const std::string where = label + " column " + std::to_string(column);
        const std::int32_t* ids = alone.back().ids.data();
        const float* scores     = alone.back().scores.data();
        for (int j = 0; j < kTop; ++j) {
            const int row = ids[j];
            if (row < 0 || row >= kValid) {
                fail(where + ": candidate " + std::to_string(row) + " is not a valid row");
                return;
            }
            for (int i = 0; i < j; ++i) {
                if (ids[i] == row) {
                    fail(where + ": candidate repeated");
                    return;
                }
            }
            const std::size_t at = static_cast<std::size_t>(column) * kRows + row;
            const auto [want_score, magnitude] =
                exact_column(column) ? std::pair{exact.score[at], exact.magnitude[at]}
                                     : row_dot(row_values(head_buffer.host, row), x_bits, column);
            if (!(std::fabs(scores[j] - want_score) <= std::ldexp(magnitude, -12) + 1e-30)) {
                fail(where + ": score of row " + std::to_string(row) + " is " + std::to_string(scores[j]) +
                     ", exact " + std::to_string(want_score));
                return;
            }
            if (j > 0 && !(scores[j - 1] > scores[j] || (scores[j - 1] == scores[j] && ids[j - 1] < row))) {
                fail(where + ": candidates out of order");
                return;
            }
        }
        if (!exact_column(column)) { continue; }
        const std::vector<int> want = oracle_top(exact, column);
        if (planted_column(column)) {
            if (!std::equal(want.begin(), want.end(), ids)) {
                fail(where + ": planted column's candidates differ from the exact top sixteen");
                return;
            }
        } else {
            int hits = 0;
            for (const int row : want) { hits += std::find(ids, ids + kTop, row) != ids + kTop; }
            recall_sum += static_cast<double>(hits) / kTop;
            ++recall_columns;
        }
    }
    std::printf("%s: recall of the exact top sixteen on unplanted columns %.3f (%d columns)\n", label.c_str(),
                recall_columns > 0 ? recall_sum / recall_columns : 0.0, recall_columns);

    // Column invariance: every call's columns carry their alone bits.
    const auto same_as_alone = [&](const Result& r, int T, const std::string& call) {
        for (int column = 0; column < T; ++column) {
            for (int j = 0; j < kTop; ++j) {
                const std::size_t i = static_cast<std::size_t>(column) * kTop + j;
                if (r.ids[i] != alone[column].ids[j] || std::memcmp(&r.scores[i], &alone[column].scores[j], 4) != 0) {
                    fail(call + ": column " + std::to_string(column) + " differs from its call alone");
                    return false;
                }
            }
        }
        return true;
    };
    for (const int T : {16, 5, 8, 9, 15, 17, 24, 25, 32, 33, 49, 56, 120}) {
        if (!same_as_alone(run_topk(head, screen, x, 0, T, workspace), T, label + " T=" + std::to_string(T))) {
            return;
        }
    }

    // CUDA Graph replays of the T = 16 call (one pass) and the T = 120 call (four).
    for (const int T : {16, 120}) {
        DeviceBuffer ids(static_cast<std::size_t>(kTop) * T * 4), scores(static_cast<std::size_t>(kTop) * T * 4);
        Tensor xt(x.p, DType::BF16, {g_width, T});
        Tensor id_t(ids.p, DType::I32, {kTop, T});
        Tensor score_t(scores.p, DType::FP32, {kTop, T});
        DeviceContext device;
        DecodeGraphDefinition definition;
        DecodeGraphExecutable graph;
        definition.capture(device.stream, [&] {
            ops::screened_head_topk(xt, head, screen, kValid, ops::ScreenedHeadPolicy{}, id_t, score_t, workspace,
                                    device.stream);
        });
        graph.instantiate(definition);
        graph.launch(device.stream);
        cuda_synchronize(device.stream);
        const Result replay{from_device<std::int32_t>(ids, static_cast<std::size_t>(kTop) * T),
                            from_device<float>(scores, static_cast<std::size_t>(kTop) * T)};
        if (!same_as_alone(replay, T, label + " graph replay T=" + std::to_string(T))) { return; }
    }
    if (workspace.used() != 0) { fail(label + ": workspace scope not released"); }
    failures += head_buffer.verify_preserved(label + " head");
}

} // namespace

INFERNIX_OP_TEST(screened_head_topk) {
    try {
        if (cuda_unavailable()) { return 77; }
        const std::vector<std::uint16_t> x = make_x();
        check_head("fp8 row head", qw::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16, kRows, g_width, 0x41U), x);
        qw::PatternedWeightOptions q8;
        q8.row_split_codes = qw::RowSplitCodePattern::Hashed;
        check_head("q8 head", qw::make_patterned_weight(QType::Q8_G32_FP16, kRows, g_width, 0x42U, q8), x);
        // NVIDIA's NVFP4-QAD 27B head form: an nvfp4_mul BlockScale parent run as QType::NVFP4 (a multiplier).
        qw::PatternedWeightOptions nvfp4;
        nvfp4.weight_multiplier = 0.0123F;
        nvfp4.activation_scale  = 1.0F;
        check_head("nvfp4 head", qw::make_patterned_weight(QType::NVFP4, kRows, g_width, 0x43U, nvfp4), x);
        // An Infernix nvfp4 conversion's head form: an FP32 divisor (its coefficient fl32(1 / divisor)).
        qw::PatternedWeightOptions nvfp4_divisor;
        nvfp4_divisor.weight_scale_divisor = 81.0F;
        nvfp4_divisor.input_scale_divisor  = 1.0F;
        check_head("nvfp4 divisor head", qw::make_patterned_weight(QType::NVFP4, kRows, g_width, 0x44U, nvfp4_divisor), x);
        // Muse Glimmer 1.5's head: 6,656 wide, in nvfp4_rg16_v1; its screen runs two-stage passes of 24 columns.
        g_width = 6656;
        check_head("rg16 head at 6656", rg16_head(kRows, g_width, 0.0123F), make_x());
        check_head("q8 g128 head at 6656", qw::make_patterned_weight(QType::Q8_G128_FP16, kRows, g_width, 0x45U, q8), make_x()); // its 8-bit form
        // A load-time fit at screened_head_top's widths (Flash-Next's 2,560, Qwen4-35B-A3B's 2,048, Nano's 3,072).
        for (const int k : {2560, 2048, 3072}) {
            const std::string at = " at " + std::to_string(k);
            check_fit_width("fp8 row head" + at, qw::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16, 512, k, 0x51U), 512, k);
            check_fit_width("q8 head" + at, qw::make_patterned_weight(QType::Q8_G32_FP16, 512, k, 0x52U, q8), 512, k);
            check_fit_width("nvfp4 head" + at, qw::make_patterned_weight(QType::NVFP4, 512, k, 0x53U, nvfp4), 512, k);
        }
    } catch (const std::exception& error) {
        std::cerr << "screened_head_topk: " << error.what() << '\n';
        return 1;
    }
    std::printf("%s screened_head_topk\n", failures == 0 ? "OK" : "FAIL");
    return failures == 0 ? 0 : 1;
}
