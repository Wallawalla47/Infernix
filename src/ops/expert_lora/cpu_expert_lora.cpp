#include "ops/expert_lora/cpu_expert_lora.h"

#include "ops/expert_lora/expert_lora_math.h"

#include <algorithm>
#include <cstddef>

#if defined(__x86_64__) || defined(_M_X64)
#    define INFERNIX_EXPERT_LORA_X86
#    include <immintrin.h>
#    if defined(_MSC_VER) && !defined(__clang__)
#        define INFERNIX_TARGET(x)
#    else
#        define INFERNIX_TARGET(x) __attribute__((target(x)))
#    endif
#endif

namespace infernix::ops::expert_lora {
namespace {

constexpr int kRowBlock = 64; // rows expanded together: eight registers

#if defined(INFERNIX_EXPERT_LORA_X86)
INFERNIX_TARGET("avx2")
inline __m256 load8(const std::uint16_t* p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))), 16));
}

// canon::f32_to_bf16_rn of eight lanes, a word each.
INFERNIX_TARGET("avx2")
inline __m256i round8(__m256 x) {
    const __m256i u   = _mm256_castps_si256(x);
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    const __m256i r   = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(u, _mm256_set1_epi32(0x7FFF)), lsb), 16);
    return _mm256_blendv_epi8(r, _mm256_set1_epi32(0x7FC0), _mm256_castps_si256(_mm256_cmp_ps(x, x, _CMP_UNORD_Q)));
}

INFERNIX_TARGET("avx2")
inline void store8(std::uint16_t* p, __m256i words) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), _mm256_castsi256_si128(_mm256_permute4x64_epi64(_mm256_packus_epi32(words, words), 0x08)));
}

// row_product for k a multiple of kBlock.
INFERNIX_TARGET("avx2,fma")
float row_product8(const std::uint16_t* a, const std::uint16_t* x, int k) {
    constexpr int kTogether = 8; // blocks whose chains run side by side
    float q[kBlocks];
    for (int b0 = 0; b0 < kBlocks; b0 += kTogether) {
        __m256 s[kTogether];
        for (auto& v : s) { v = _mm256_setzero_ps(); }
        for (int at = b0 * kBlock; at < k; at += kStride) {
            const int blocks = std::min(kTogether, (k - at) / kBlock);
            for (int b = 0; b < blocks; ++b) { s[b] = _mm256_fmadd_ps(load8(a + at + b * kBlock), load8(x + at + b * kBlock), s[b]); }
        }
        for (int b = 0; b < kTogether; ++b) {
            alignas(32) float p[kBlock];
            _mm256_store_ps(p, s[b]);
            q[b0 + b] = fold_block(p);
        }
    }
    for (int step = kBlocks / 2; step > 0; step /= 2) {
        for (int b = 0; b < step; ++b) { q[b] = canon::add_rn(q[b], q[b + step]); }
    }
    return q[0];
}

// The chains of rows [row, row + kRowBlock) (or fewer, a multiple of eight): b [rank, width].
INFERNIX_TARGET("avx2,fma")
void expand8(const std::uint16_t* b, int width, int row, int rows, const float* u, int rank, __m256* c) {
    const int n = rows / kBlock;
    for (int i = 0; i < n; ++i) { c[i] = _mm256_setzero_ps(); }
    for (int j = 0; j < rank; ++j) {
        const std::uint16_t* from = b + static_cast<std::ptrdiff_t>(j) * width + row;
        const __m256 uj           = _mm256_set1_ps(u[j]);
        for (int i = 0; i < n; ++i) { c[i] = _mm256_fmadd_ps(load8(from + i * kBlock), uj, c[i]); }
    }
}

INFERNIX_TARGET("avx2,fma")
void terms8(const std::uint16_t* b, int width, const float* u, int rank, std::uint16_t* out) {
    for (int row = 0; row < width; row += kRowBlock) {
        const int rows = std::min(kRowBlock, width - row);
        __m256 c[kRowBlock / kBlock];
        expand8(b, width, row, rows, u, rank, c);
        for (int i = 0; i < rows / kBlock; ++i) { store8(out + row + i * kBlock, round8(c[i])); }
    }
}

INFERNIX_TARGET("avx2,fma")
void add8(const std::uint16_t* b, int width, const float* u, int rank, std::uint16_t* y) {
    for (int row = 0; row < width; row += kRowBlock) {
        const int rows = std::min(kRowBlock, width - row);
        __m256 c[kRowBlock / kBlock];
        expand8(b, width, row, rows, u, rank, c);
        for (int i = 0; i < rows / kBlock; ++i) {
            std::uint16_t* to    = y + row + i * kBlock;
            const __m256 before  = load8(to);
            const __m256i kept   = _mm256_srli_epi32(_mm256_castps_si256(before), 16);
            const __m256i zero   = _mm256_castps_si256(_mm256_cmp_ps(c[i], _mm256_setzero_ps(), _CMP_EQ_OQ));
            store8(to, _mm256_blendv_epi8(round8(_mm256_add_ps(before, c[i])), kept, zero));
        }
    }
}

INFERNIX_TARGET("avx2")
int adapt8(const std::uint16_t* values, const std::uint16_t* terms, int n, std::uint16_t* out) {
    int i = 0;
    for (; i + kBlock <= n; i += kBlock) {
        const __m256 value = load8(values + i), term = load8(terms + i);
        const __m256i kept = _mm256_srli_epi32(_mm256_castps_si256(value), 16);
        const __m256i zero = _mm256_castps_si256(_mm256_cmp_ps(term, _mm256_setzero_ps(), _CMP_EQ_OQ));
        store8(out + i, _mm256_blendv_epi8(round8(_mm256_add_ps(value, term)), kept, zero));
    }
    return i;
}
#endif

float product(bool vector, const std::uint16_t* a, const std::uint16_t* x, int k) {
#if defined(INFERNIX_EXPERT_LORA_X86)
    if (vector && k % kBlock == 0) { return row_product8(a, x, k); }
#else
    (void)vector;
#endif
    return row_product(a, x, k);
}

const std::uint16_t* of(const std::uint16_t* p, bool shared, int expert, std::ptrdiff_t each) { return p + (shared ? 0 : expert * each); }

} // namespace

void cpu_gate_up_terms(bool vector, const ExpertLoraFactors& f, int expert, const std::uint16_t* x, int hidden, int inter, std::uint16_t* terms, bool always_only) {
    float u[kExpertLoraMaxRank];
    const std::uint16_t* a = of(f.in_a, f.in_a_shared, expert, static_cast<std::ptrdiff_t>(f.in_rank) * hidden);
    for (int j = 0; j < f.in_rank; ++j) { u[j] = product(vector, a + static_cast<std::ptrdiff_t>(j) * hidden, x, hidden); }
    const auto part = [&](const ExpertLoraFactors::Rows& rows, std::uint16_t* out) {
        const int rank = always_only ? rows.always : rows.rank;
        if (rows.b == nullptr || rank == 0) {
            std::fill_n(out, inter, std::uint16_t{0});
            return;
        }
        const std::uint16_t* b = of(rows.b, rows.shared, expert, static_cast<std::ptrdiff_t>(rows.rank) * inter);
#if defined(INFERNIX_EXPERT_LORA_X86)
        if (vector && inter % kBlock == 0) {
            terms8(b, inter, u + rows.first, rank, out);
            return;
        }
#endif
        for (int i = 0; i < inter; ++i) { out[i] = canon::f32_to_bf16_rn(expand(b + i, inter, u + rows.first, rank)); }
    };
    if (f.gate_rows) { part(f.gate, terms); }
    part(f.up, terms + (f.gate_rows ? inter : 0));
}

void cpu_add_down(bool vector, const ExpertLoraFactors& f, int expert, const std::uint16_t* h, int hidden, int inter, std::uint16_t* y, bool always_only) {
    const int rank = always_only ? f.down_always : f.down_rank;
    if (rank == 0) { return; }
    float u[kExpertLoraMaxRank];
    const std::uint16_t* a = of(f.down_a, f.down_a_shared, expert, static_cast<std::ptrdiff_t>(f.down_rank) * inter);
    for (int j = 0; j < rank; ++j) { u[j] = product(vector, a + static_cast<std::ptrdiff_t>(j) * inter, h, inter); }
    const std::uint16_t* b = of(f.down_b, f.down_b_shared, expert, static_cast<std::ptrdiff_t>(f.down_rank) * hidden);
#if defined(INFERNIX_EXPERT_LORA_X86)
    if (vector && hidden % kBlock == 0) {
        add8(b, hidden, u, rank, y);
        return;
    }
#endif
    for (int i = 0; i < hidden; ++i) {
        const float c = expand(b + i, hidden, u, rank);
        if (c != 0.0F) { y[i] = canon::f32_to_bf16_rn(canon::add_rn(canon::bf16_to_f32(y[i]), c)); }
    }
}

void cpu_adapt(bool vector, const std::uint16_t* values, const std::uint16_t* terms, int n, std::uint16_t* out) {
    int i = 0;
#if defined(INFERNIX_EXPERT_LORA_X86)
    if (vector) { i = adapt8(values, terms, n, out); }
#else
    (void)vector;
#endif
    for (; i < n; ++i) { out[i] = adapted(values[i], terms[i]); }
}

} // namespace infernix::ops::expert_lora
