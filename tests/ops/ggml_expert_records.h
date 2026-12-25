#pragma once

// GGUF and block-FP8 expert records and their exact scalar oracle (ops/ggml/ggml_exact.h, fp8_exact.h), for the CPU
// route's tests with and without an expert adapter.

#include "core/ggml_format.h"
#include "ops/common/canonical_math.h"
#include "ops/expert_lora/expert_lora_math.h"
#include "ops/fp8_block/fp8_exact.h"
#include "ops/ggml/ggml_exact.h"
#include "ops/offloaded_sparse_moe/cpu/ggml_expert.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace infernix::test::ggml_expert {

namespace canon = infernix::ops::canon;
namespace ggml  = infernix::ggml;
namespace moe   = infernix::ops::offloaded_moe;
using infernix::QType;

inline std::uint32_t row_bytes(QType q, int k) { return k / infernix::ggml_block_elems(q) * infernix::ggml_block_bytes(q); }

inline void random_rows(QType q, int rows, int k, std::mt19937& rng, std::uint8_t* out) {
    const int blocks = k / static_cast<int>(infernix::ggml_block_elems(q)), size = static_cast<int>(infernix::ggml_block_bytes(q));
    for (int i = 0; i < rows * blocks * size; ++i) { out[i] = static_cast<std::uint8_t>(rng()); }
    for (int i = 0; i < rows * blocks; ++i) {
        std::uint8_t* b = out + static_cast<std::size_t>(i) * size;
        // Small finite scales (exponent field 3..12) keep the outputs in BF16's normal range.
        const auto w = static_cast<std::uint16_t>((rng() & 0x83FF) | ((3 + rng() % 10) << 10));
        b[0] = static_cast<std::uint8_t>(w & 0xFF);
        b[1] = static_cast<std::uint8_t>(w >> 8);
    }
}

inline ggml::I128 row_dot(QType q, const std::uint8_t* row, const std::int32_t* x, int k) {
    switch (q) {
    case QType::GGML_IQ2_XXS: return ggml::row_dot<QType::GGML_IQ2_XXS>(row, x, k);
    case QType::GGML_IQ2_XS: return ggml::row_dot<QType::GGML_IQ2_XS>(row, x, k);
    case QType::GGML_IQ2_S: return ggml::row_dot<QType::GGML_IQ2_S>(row, x, k);
    case QType::GGML_IQ3_XXS: return ggml::row_dot<QType::GGML_IQ3_XXS>(row, x, k);
    case QType::GGML_IQ3_S: return ggml::row_dot<QType::GGML_IQ3_S>(row, x, k);
    case QType::GGML_IQ4_XS: return ggml::row_dot<QType::GGML_IQ4_XS>(row, x, k);
    case QType::GGML_IQ4_NL: return ggml::row_dot<QType::GGML_IQ4_NL>(row, x, k);
    case QType::GGML_Q2_0: return ggml::row_dot<QType::GGML_Q2_0>(row, x, k);
    case QType::GGML_Q5_0: return ggml::row_dot<QType::GGML_Q5_0>(row, x, k);
    default: throw std::logic_error("format");
    }
}

inline std::vector<std::int32_t> encode(const std::uint16_t* v, int n, int& emax) {
    emax = canon::a16_column_exponent(v, n);
    std::vector<std::int32_t> x(static_cast<std::size_t>(n), 0);
    if (emax != canon::kA16NonFinite) {
        for (int j = 0; j < n; ++j) { x[static_cast<std::size_t>(j)] = canon::a16_value(v[j], emax); }
    }
    return x;
}

// Block-FP8 records (fp8_expert_b128_v1) of a geometry: codes without NaN, then BF16 tile scales
// 2^-14..2^-7.
inline std::size_t fp8_gate(const moe::ExpertShape& g) { return static_cast<std::size_t>(g.intermediate) * g.hidden; }
inline int fp8_gate_tiles(const moe::ExpertShape& g) { return (g.intermediate / 128) * (g.hidden / 128); }

inline void random_fp8_record(const moe::ExpertShape& g, std::mt19937& rng, std::uint8_t* r) {
    for (std::size_t i = 0; i < 3 * fp8_gate(g); ++i) {
        auto c = static_cast<std::uint8_t>(rng());
        r[i]   = (c & 0x7F) == 0x7F ? static_cast<std::uint8_t>(c ^ 1) : c;
    }
    auto* s = reinterpret_cast<std::uint16_t*>(r + 3 * fp8_gate(g));
    for (int t = 0; t < 3 * fp8_gate_tiles(g); ++t) {
        s[t] = static_cast<std::uint16_t>(((127 - 14 + static_cast<int>(rng() % 8)) << 7) | (rng() & 0x7F));
    }
}

inline std::uint16_t fp8_row(const std::uint8_t* codes, const std::uint16_t* tiles, const std::int32_t* x, int k, int emax) {
    const int e = infernix::fp8b128::min_exponent(tiles, k / 128);
    return infernix::fp8b128::output_bf16(infernix::fp8b128::row_dot(codes, tiles, x, k, e), e, emax);
}

// `terms`: an expert adapter's [gate rows, up rows] in BF16, added as expert_lora_math.h's `adapted`; `h_out`: h.
inline std::vector<std::uint16_t> oracle(const moe::ExpertShape& g, const std::uint8_t* record, const moe::GgmlExpertFormat& f,
                                         const std::uint16_t* xv, const std::uint16_t* terms = nullptr,
                                         std::vector<std::uint16_t>* h_out = nullptr) {
    const int H = g.hidden, I = g.intermediate;
    const auto unit = [&](int i, std::uint16_t gate_row, std::uint16_t up_row) {
        if (terms != nullptr) {
            gate_row = infernix::ops::expert_lora::adapted(gate_row, terms[i]);
            up_row   = infernix::ops::expert_lora::adapted(up_row, terms[I + i]);
        }
        return canon::swiglu_bf16(gate_row, up_row);
    };
    int ex = 0;
    if (f.gate_up == QType::FP8_E4M3FN_B128) { // fp8_exact.h's scalar reference
        const std::size_t gate = fp8_gate(g);
        const int gate_tiles   = fp8_gate_tiles(g);
        const auto x = encode(xv, H, ex);
        const auto* s = reinterpret_cast<const std::uint16_t*>(record + 3 * gate);
        std::vector<std::uint16_t> h(static_cast<std::size_t>(I));
        for (int i = 0; i < I; ++i) {
            const std::uint16_t* tiles = s + (i / 128) * (H / 128);
            h[static_cast<std::size_t>(i)] = unit(
                i, fp8_row(record + static_cast<std::size_t>(i) * H, tiles, x.data(), H, ex),
                fp8_row(record + gate + static_cast<std::size_t>(i) * H, tiles + gate_tiles, x.data(), H, ex));
        }
        if (h_out != nullptr) { *h_out = h; }
        int eh = 0;
        const auto hx = encode(h.data(), I, eh);
        std::vector<std::uint16_t> y(static_cast<std::size_t>(H));
        for (int r = 0; r < H; ++r) {
            y[static_cast<std::size_t>(r)] = fp8_row(record + 2 * gate + static_cast<std::size_t>(r) * I,
                                                     s + 2 * gate_tiles + (r / 128) * (I / 128), hx.data(), I, eh);
        }
        return y;
    }
    const auto x = encode(xv, H, ex);
    std::vector<std::uint16_t> h(static_cast<std::size_t>(I));
    for (int i = 0; i < I; ++i) {
        const auto yg = ggml::output_bf16(row_dot(f.gate_up, record + static_cast<std::size_t>(i) * f.gate_row_bytes, x.data(), H), ex, f.gate_up);
        const auto yu = ggml::output_bf16(row_dot(f.gate_up, record + static_cast<std::size_t>(I + i) * f.gate_row_bytes, x.data(), H), ex, f.gate_up);
        h[static_cast<std::size_t>(i)] = unit(i, yg, yu);
    }
    if (h_out != nullptr) { *h_out = h; }
    int eh = 0;
    const auto hx = encode(h.data(), I, eh);
    std::vector<std::uint16_t> y(static_cast<std::size_t>(H));
    const std::uint8_t* d = record + 2ULL * I * f.gate_row_bytes;
    for (int r = 0; r < H; ++r) {
        y[static_cast<std::size_t>(r)] = ggml::output_bf16(row_dot(f.down, d + static_cast<std::size_t>(r) * f.down_row_bytes, hx.data(), I), eh, f.down);
    }
    return y;
}

inline std::uint16_t bf16(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<std::uint16_t>((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

inline moe::GgmlExpertFormat format_of(QType gu, QType down, const moe::ExpertShape& g) {
    const bool fp8 = gu == QType::FP8_E4M3FN_B128;
    return {.gate_up = gu, .down = down,
            .gate_row_bytes = fp8 ? static_cast<std::uint32_t>(g.hidden) : row_bytes(gu, g.hidden),
            .down_row_bytes = fp8 ? static_cast<std::uint32_t>(g.intermediate) : row_bytes(down, g.intermediate)};
}

} // namespace infernix::test::ggml_expert
