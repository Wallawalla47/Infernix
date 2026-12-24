#include "ops/offloaded_sparse_moe/cpu/mxfp4_expert.h"

#include "ops/expert_lora/cpu_expert_lora.h"
#include "ops/mxfp4/mxfp4_exact.h"
#include "ops/offloaded_sparse_moe/cpu/x86_mad.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace infernix::ops::offloaded_moe {
namespace {

// A row's int64 sums hold its live scale words' spread up to this: |P_b| < 2^30 and at most kMaxBlocks blocks, so
// sum |P_b| 2^26 < 2^63 (mxfp4_exact.h; tools/artifact/codecs/mxfp4_expert.py MXFP4_INT64_ROW_SPREAD).
constexpr int kInt64Spread = 26;
static_assert(mxfp4::kMaxBlocks * (std::int64_t{1} << 30) <= (std::int64_t{1} << (63 - kInt64Spread)));

// The first of a block's four zero-quad bits in its flag byte (mxfp4_mark_zeros).
constexpr unsigned kZeroQuadBit = 4;

// Code nibble of row r (0..15) at element k (0..31) of one unit.
inline unsigned unit_code(const std::uint8_t* unit, int r, int k) {
    const std::uint8_t byte = unit[32 * (k / 4) + 4 * (r % 8) + k % 4];
    return r < 8 ? (byte & 15U) : (byte >> 4);
}

// Whether row r of a unit has a code of nonzero magnitude.
inline bool unit_row_live(const std::uint8_t* unit, int r) {
    unsigned any = 0;
    for (int q = 0; q < 8; ++q) {
        for (int kk = 0; kk < 4; ++kk) { any |= unit[32 * q + 4 * (r % 8) + kk]; }
    }
    return (any & (r < 8 ? 0x07U : 0x70U)) != 0;
}

// A row group's 16 reference exponents and which rows sum in int128: a row whose scale words (live or dead) span at
// most kInt64Spread takes its smallest word; another takes its smallest live word, in int128 when its live words span
// more than kInt64Spread. (An all-dead row sums to zero whatever its reference.)
struct RowPlan {
    alignas(16) std::uint8_t e_ref[16];
    bool wide[16];
    bool any_wide;
};

RowPlan row_plan(const std::uint8_t* units, int blocks) {
    RowPlan plan{};
    alignas(16) std::uint8_t hi[16];
#if defined(INFERNIX_CPU_X86)
    __m128i least = _mm_set1_epi8(-1), most = _mm_setzero_si128();
    for (int b = 0; b < blocks; ++b) {
        const __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i*>(units + static_cast<std::size_t>(b) * kMxfp4UnitBytes + 256));
        least           = _mm_min_epu8(least, s);
        most            = _mm_max_epu8(most, s);
    }
    _mm_store_si128(reinterpret_cast<__m128i*>(plan.e_ref), least);
    const __m128i beyond = _mm_subs_epu8(_mm_sub_epi8(most, least), _mm_set1_epi8(kInt64Spread));
    if (_mm_movemask_epi8(_mm_cmpeq_epi8(beyond, _mm_setzero_si128())) == 0xFFFF) { return plan; }
    _mm_store_si128(reinterpret_cast<__m128i*>(hi), most);
#else
    std::fill(plan.e_ref, plan.e_ref + 16, std::uint8_t{255});
    std::fill(hi, hi + 16, std::uint8_t{0});
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* s = units + static_cast<std::size_t>(b) * kMxfp4UnitBytes + 256;
        for (int r = 0; r < 16; ++r) {
            plan.e_ref[r] = std::min(plan.e_ref[r], s[r]);
            hi[r]         = std::max(hi[r], s[r]);
        }
    }
#endif
    for (int r = 0; r < 16; ++r) {
        if (hi[r] - plan.e_ref[r] <= kInt64Spread) { continue; }
        int live_lo = 255, live_hi = 0;
        for (int b = 0; b < blocks; ++b) {
            const std::uint8_t* unit = units + static_cast<std::size_t>(b) * kMxfp4UnitBytes;
            if (!unit_row_live(unit, r)) { continue; }
            live_lo = std::min<int>(live_lo, unit[256 + r]);
            live_hi = std::max<int>(live_hi, unit[256 + r]);
        }
        if (live_lo > live_hi) { continue; }
        plan.e_ref[r] = static_cast<std::uint8_t>(live_lo);
        plan.wide[r]  = live_hi - live_lo > kInt64Spread;
        plan.any_wide = plan.any_wide || plan.wide[r];
    }
    return plan;
}

// The exact R of row r of a row group against one column, from the blocks' canonical X (line 1), in int128: the
// reference, and every ISA's wide rows.
exact::I128 row_sum_scalar(const std::uint8_t* units, int blocks, int r, int e_ref, const A16CpuBlock* a) {
    exact::I128 acc;
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* unit = units + static_cast<std::size_t>(b) * kMxfp4UnitBytes;
        if (!unit_row_live(unit, r)) { continue; }
        std::int32_t p = 0; // |P_b| < 2^30
        for (int k = 0; k < 32; ++k) { p += canon::e2m1_x2(unit_code(unit, r, k)) * a16_cpu_x(a[2 * b + k / 16], k % 16); }
        mxfp4::add_block(acc, p, unit[256 + r] - e_ref);
    }
    return acc;
}

#if defined(INFERNIX_CPU_X86)

// Code -> doubled E2M1 value as a signed byte (for the unsigned activation bytes), and biased by +12 as an unsigned
// byte (for the signed high limbs: the products then count 12 x the limb too many, the blocks' bias words).
constexpr std::array<std::int8_t, 16> kSignedCodes = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
constexpr std::array<std::int8_t, 16> kBiasedCodes = {12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};

inline std::int32_t quad_word(const void* bytes, int q) {
    std::int32_t w;
    std::memcpy(&w, static_cast<const std::uint8_t*>(bytes) + 4 * q, 4);
    return w;
}

inline void prefetch_unit(const std::uint8_t* unit, int distance) {
    if (distance > 0) {
        const char* p = reinterpret_cast<const char*>(unit) + distance;
        _mm_prefetch(p, _MM_HINT_T0);
        _mm_prefetch(p + 64, _MM_HINT_T0);
        _mm_prefetch(p + 128, _MM_HINT_T0);
        _mm_prefetch(p + 192, _MM_HINT_T0);
    }
}

INFERNIX_TARGET("avx2")
inline __m256i dot4_avx2(__m256i acc, __m256i u, __m256i s) {
    const __m256i pairs = _mm256_maddubs_epi16(u, s); // |pair| <= 2 * 255 * 12 or 2 * 24 * 128: no saturation
    return _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
}

INFERNIX_TARGET("avx2,avxvnni")
inline __m256i dot4_avxvnni(__m256i acc, __m256i u, __m256i s) { return _mm256_dpbusd_avx_epi32(acc, u, s); }

INFERNIX_TARGET("avx2,avx512f,avx512vl,avx512vnni")
inline __m256i dot4_avx512vl(__m256i acc, __m256i u, __m256i s) { return _mm256_dpbusd_epi32(acc, u, s); }

// Eight rows' int64 sums in row order.
INFERNIX_TARGET("avx2")
inline void store_rows(__m256i even, __m256i odd, std::int64_t* out) {
    const __m256i low = _mm256_unpacklo_epi64(even, odd), high = _mm256_unpackhi_epi64(even, odd); // 0 1 4 5, 2 3 6 7
    _mm256_store_si256(reinterpret_cast<__m256i*>(out), _mm256_permute2x128_si256(low, high, 0x20));
    _mm256_store_si256(reinterpret_cast<__m256i*>(out + 4), _mm256_permute2x128_si256(low, high, 0x31));
}

// fl32_rn(v 2^k) of four int64 sums, `scale` = 2^k as binary64 exponent fields. Below 2^52 a magnitude is a binary64;
// above, its low 11 bits fold into a sticky bit, which keeps a later rounding to 24 bits (or to a multiple of 2^-149)
// what it is of the whole. The product by 2^k is exact (2^-274 <= 2^k < 2^246), so the conversion rounds once.
INFERNIX_TARGET("avx2")
inline __m128 fl32_rows(__m256i v, __m256i scale) {
    const __m256i zero = _mm256_setzero_si256(), sign = _mm256_cmpgt_epi64(zero, v);
    const __m256i mag    = _mm256_sub_epi64(_mm256_xor_si256(v, sign), sign);
    const __m256i sticky = _mm256_srli_epi64(_mm256_cmpgt_epi64(_mm256_and_si256(mag, _mm256_set1_epi64x(0x7FF)), zero), 63);
    const __m256i large  = _mm256_cmpgt_epi64(_mm256_srli_epi64(mag, 52), zero);
    const __m256i m      = _mm256_blendv_epi8(mag, _mm256_or_si256(_mm256_srli_epi64(mag, 11), sticky), large);
    const __m256i s      = _mm256_add_epi64(scale, _mm256_and_si256(large, _mm256_set1_epi64x(std::int64_t{11} << 52)));
    const __m256d two52  = _mm256_set1_pd(0x1p52);
    const __m256d d      = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(m, _mm256_castpd_si256(two52))), two52);
    const __m256d r      = _mm256_mul_pd(d, _mm256_castsi256_pd(s));
    return _mm256_cvtpd_ps(_mm256_or_pd(r, _mm256_castsi256_pd(_mm256_slli_epi64(sign, 63))));
}

// The BF16 outputs of a row group's 16 int64 sums against a finite column: mxfp4::output_bf16 of each.
INFERNIX_TARGET("avx2")
void round_rows(const std::int64_t* sums, const std::uint8_t* e_ref, int emax, std::uint16_t* out) {
    const __m256i bias = _mm256_set1_epi64x(emax - 275 + 1023);
    __m256i u[2];
    for (int half = 0; half < 2; ++half) {
        __m128 f[2];
        for (int quarter = 0; quarter < 2; ++quarter) {
            const int row = 8 * half + 4 * quarter;
            std::int32_t e = 0;
            std::memcpy(&e, e_ref + row, 4);
            const __m256i scale = _mm256_slli_epi64(_mm256_add_epi64(_mm256_cvtepu8_epi64(_mm_cvtsi32_si128(e)), bias), 52);
            f[quarter] = fl32_rows(_mm256_load_si256(reinterpret_cast<const __m256i*>(sums + row)), scale);
        }
        const __m256i bits = _mm256_castps_si256(_mm256_set_m128(f[1], f[0]));
        const __m256i lsb  = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
        u[half] = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(bits, _mm256_set1_epi32(0x7FFF)), lsb), 16); // canon::f32_to_bf16_rn
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm256_permute4x64_epi64(_mm256_packus_epi32(u[0], u[1]), 0xD8));
}

// One row group's int64 sums against N columns (out[16 c + r]), lane i of a 256-bit vector being row i (low nibbles,
// rows 0-7) or row 8 + i (high nibbles). Per unit, each of its two 16-element halves takes its encoded block's form
// (forms[2 b + half], the call's AND of the columns' flags): two dot products a quad and the block's shift for a
// narrow block (line 0), else three (line 1); P_b is their sum, exact in wrapping int32 (|P_b| < 2^30). kZeros: a quad
// that is zero in every column (the forms' high bits) is left out. Its limbs are zero, so it would add nothing. P_b
// times 2^(e_b - e_ref), with e_b - e_ref saturated to [0, kInt64Spread] (a block outside that range is dead, P_b = 0),
// goes into the rows' int64 sums (even rows: lanes 0, 2, ...; odd rows: lanes 1, 3, ...). Rows the plan marks wide get
// wrong values here, which the caller replaces.
#define INFERNIX_MXFP4_RG_SUMS(NAME, TARGET, DOT)                                                                     \
    template <int N, bool kZeros>                                                                                     \
    INFERNIX_TARGET(TARGET)                                                                                           \
    void NAME(const std::uint8_t* units, int blocks, const std::uint8_t* e_ref, const A16CpuBlock* const* acts,       \
              const std::uint8_t* forms, std::int64_t* out, int prefetch_bytes) {                                     \
        const __m256i lut_s = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kSignedCodes.data()))); \
        const __m256i lut_b = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kBiasedCodes.data()))); \
        const __m256i low4  = _mm256_set1_epi8(0x0F);                                                                 \
        const __m128i eref  = _mm_load_si128(reinterpret_cast<const __m128i*>(e_ref));                                \
        const __m128i cap   = _mm_set1_epi8(kInt64Spread);                                                            \
        __m256i even0[N], odd0[N], even1[N], odd1[N];                                                                 \
        for (int c = 0; c < N; ++c) { even0[c] = odd0[c] = even1[c] = odd1[c] = _mm256_setzero_si256(); }             \
        for (int b = 0; b < blocks; ++b) {                                                                            \
            const std::uint8_t* unit = units + static_cast<std::size_t>(b) * kMxfp4UnitBytes;                         \
            prefetch_unit(unit, prefetch_bytes);                                                                      \
            __m256i p0[N], p1[N];                                                                                     \
            for (int c = 0; c < N; ++c) { p0[c] = p1[c] = _mm256_setzero_si256(); }                                   \
            for (int half = 0; half < 2; ++half) {                                                                    \
                const int ab = 2 * b + half;                                                                          \
                unsigned live = 0xFU;                                                                                 \
                if constexpr (kZeros) {                                                                               \
                    live = ~static_cast<unsigned>(forms[ab]) >> kZeroQuadBit & 0xFU;                                  \
                    if (live == 0) { continue; }                                                                      \
                }                                                                                                     \
                if ((forms[ab] & 1U) != 0) {                                                                          \
                    __m256i l0[N], m0[N], l1[N], m1[N];                                                               \
                    for (int c = 0; c < N; ++c) { l0[c] = m0[c] = l1[c] = m1[c] = _mm256_setzero_si256(); }           \
                    for (unsigned left = live; left != 0; left &= left - 1) {                                         \
                        const int q       = std::countr_zero(left);                                                   \
                        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(unit + 32 * (4 * half + q))); \
                        const __m256i i0  = _mm256_and_si256(raw, low4);                                              \
                        const __m256i i1  = _mm256_and_si256(_mm256_srli_epi16(raw, 4), low4);                        \
                        const __m256i s0 = _mm256_shuffle_epi8(lut_s, i0), b0 = _mm256_shuffle_epi8(lut_b, i0);       \
                        const __m256i s1 = _mm256_shuffle_epi8(lut_s, i1), b1 = _mm256_shuffle_epi8(lut_b, i1);       \
                        for (int c = 0; c < N; ++c) {                                                                 \
                            const A16CpuBlock& a = acts[c][ab];                                                       \
                            const __m256i lo     = _mm256_set1_epi32(quad_word(a.nlo, q));                            \
                            const __m256i mid    = _mm256_set1_epi32(quad_word(a.nmid, q));                           \
                            l0[c] = DOT(l0[c], lo, s0);                                                               \
                            m0[c] = DOT(m0[c], b0, mid);                                                              \
                            l1[c] = DOT(l1[c], lo, s1);                                                               \
                            m1[c] = DOT(m1[c], b1, mid);                                                              \
                        }                                                                                             \
                    }                                                                                                 \
                    for (int c = 0; c < N; ++c) {                                                                     \
                        const A16CpuBlock& a = acts[c][ab];                                                           \
                        const __m256i bias   = _mm256_set1_epi32(a.narrow_bias);                                      \
                        const __m256i shift  = _mm256_set1_epi32(a.shift);                                            \
                        p0[c] = _mm256_add_epi32(p0[c], _mm256_sllv_epi32(_mm256_add_epi32(l0[c], _mm256_slli_epi32(_mm256_sub_epi32(m0[c], bias), 8)), shift)); \
                        p1[c] = _mm256_add_epi32(p1[c], _mm256_sllv_epi32(_mm256_add_epi32(l1[c], _mm256_slli_epi32(_mm256_sub_epi32(m1[c], bias), 8)), shift)); \
                    }                                                                                                 \
                } else {                                                                                              \
                    __m256i l0[N], m0[N], h0[N], l1[N], m1[N], h1[N];                                                 \
                    for (int c = 0; c < N; ++c) { l0[c] = m0[c] = h0[c] = l1[c] = m1[c] = h1[c] = _mm256_setzero_si256(); } \
                    for (unsigned left = live; left != 0; left &= left - 1) {                                         \
                        const int q       = std::countr_zero(left);                                                   \
                        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(unit + 32 * (4 * half + q))); \
                        const __m256i i0  = _mm256_and_si256(raw, low4);                                              \
                        const __m256i i1  = _mm256_and_si256(_mm256_srli_epi16(raw, 4), low4);                        \
                        const __m256i s0 = _mm256_shuffle_epi8(lut_s, i0), b0 = _mm256_shuffle_epi8(lut_b, i0);       \
                        const __m256i s1 = _mm256_shuffle_epi8(lut_s, i1), b1 = _mm256_shuffle_epi8(lut_b, i1);       \
                        for (int c = 0; c < N; ++c) {                                                                 \
                            const A16CpuBlock& a = acts[c][ab];                                                       \
                            const __m256i lo     = _mm256_set1_epi32(quad_word(a.lo, q));                             \
                            const __m256i mid    = _mm256_set1_epi32(quad_word(a.mid, q));                            \
                            const __m256i hi     = _mm256_set1_epi32(quad_word(a.hi, q));                             \
                            l0[c] = DOT(l0[c], lo, s0);                                                               \
                            m0[c] = DOT(m0[c], mid, s0);                                                              \
                            h0[c] = DOT(h0[c], b0, hi);                                                               \
                            l1[c] = DOT(l1[c], lo, s1);                                                               \
                            m1[c] = DOT(m1[c], mid, s1);                                                              \
                            h1[c] = DOT(h1[c], b1, hi);                                                               \
                        }                                                                                             \
                    }                                                                                                 \
                    for (int c = 0; c < N; ++c) {                                                                     \
                        const __m256i bias = _mm256_set1_epi32(acts[c][ab].wide_bias);                                \
                        p0[c] = _mm256_add_epi32(p0[c], _mm256_add_epi32(_mm256_add_epi32(l0[c], _mm256_slli_epi32(m0[c], 8)), \
                                                                         _mm256_slli_epi32(_mm256_sub_epi32(h0[c], bias), 16))); \
                        p1[c] = _mm256_add_epi32(p1[c], _mm256_add_epi32(_mm256_add_epi32(l1[c], _mm256_slli_epi32(m1[c], 8)), \
                                                                         _mm256_slli_epi32(_mm256_sub_epi32(h1[c], bias), 16))); \
                    }                                                                                                 \
                }                                                                                                     \
            }                                                                                                         \
            const __m128i d    = _mm_min_epu8(_mm_subs_epu8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(unit + 256)), eref), cap); \
            const __m256i one  = _mm256_set1_epi32(1);                                                                \
            const __m256i sw0  = _mm256_sllv_epi32(one, _mm256_cvtepu8_epi32(d));                                     \
            const __m256i sw1  = _mm256_sllv_epi32(one, _mm256_cvtepu8_epi32(_mm_srli_si128(d, 8)));                  \
            const __m256i sw0o = _mm256_srli_epi64(sw0, 32), sw1o = _mm256_srli_epi64(sw1, 32);                       \
            for (int c = 0; c < N; ++c) {                                                                             \
                even0[c] = _mm256_add_epi64(even0[c], _mm256_mul_epi32(p0[c], sw0));                                  \
                odd0[c]  = _mm256_add_epi64(odd0[c], _mm256_mul_epi32(_mm256_srli_epi64(p0[c], 32), sw0o));           \
                even1[c] = _mm256_add_epi64(even1[c], _mm256_mul_epi32(p1[c], sw1));                                  \
                odd1[c]  = _mm256_add_epi64(odd1[c], _mm256_mul_epi32(_mm256_srli_epi64(p1[c], 32), sw1o));           \
            }                                                                                                         \
        }                                                                                                             \
        for (int c = 0; c < N; ++c) {                                                                                 \
            store_rows(even0[c], odd0[c], out + 16 * c);                                                              \
            store_rows(even1[c], odd1[c], out + 16 * c + 8);                                                          \
        }                                                                                                             \
    }

INFERNIX_MXFP4_RG_SUMS(rg_sums_avx2, "avx2", dot4_avx2)
INFERNIX_MXFP4_RG_SUMS(rg_sums_avxvnni, "avx2,avxvnni", dot4_avxvnni)
INFERNIX_MXFP4_RG_SUMS(rg_sums_avx512, "avx2,avx512f,avx512vl,avx512vnni", dot4_avx512vl)
#undef INFERNIX_MXFP4_RG_SUMS

// One row group's int64 sums against `n` (1 or 2) columns on `isa`.
void rg_sums_vector(CpuIsa isa, int n, bool zeros, const std::uint8_t* units, int blocks, const std::uint8_t* e_ref,
                    const A16CpuBlock* const* acts, const std::uint8_t* forms, std::int64_t* out, int prefetch_bytes) {
#define INFERNIX_MXFP4_CALL(NAME)                                                                                     \
    if (zeros) {                                                                                                      \
        n == 1 ? NAME<1, true>(units, blocks, e_ref, acts, forms, out, prefetch_bytes)                                \
               : NAME<2, true>(units, blocks, e_ref, acts, forms, out, prefetch_bytes);                               \
    } else {                                                                                                          \
        n == 1 ? NAME<1, false>(units, blocks, e_ref, acts, forms, out, prefetch_bytes)                               \
               : NAME<2, false>(units, blocks, e_ref, acts, forms, out, prefetch_bytes);                              \
    }
    switch (isa) {
    case CpuIsa::kAvx2: INFERNIX_MXFP4_CALL(rg_sums_avx2) return;
    case CpuIsa::kAvxVnni: INFERNIX_MXFP4_CALL(rg_sums_avxvnni) return;
    default: INFERNIX_MXFP4_CALL(rg_sums_avx512) return;
    }
#undef INFERNIX_MXFP4_CALL
}

#endif // INFERNIX_CPU_X86

// ---------------------------------------------------------------- the tall form (mxfp4_tall.h)

// Code nibble of row r (0..127) of a band at element k of one tall unit.
inline unsigned tall_code(const std::uint8_t* unit, int r, int k) {
    const std::uint8_t byte = unit[tall::kLineBytes * k + tall::line_byte(r / 16, r % 8)];
    return r % 16 < 8 ? (byte & 15U) : (byte >> 4);
}

// The place of row r in a BandSums: a row group's rows 0..7 and 8..15 are a vector's lanes each, even lanes first.
constexpr int tall_lane(int r) { return r / 16 * 16 + r % 16 / 8 * 8 + r % 2 * 4 + r % 8 / 2; }

// The exact R of row r of a band against one column, in int128, relative to the row's smallest scale word, which `e_ref`
// receives.
exact::I128 tall_row_sum(const std::uint8_t* units, int blocks, int r, const A16CpuBlock* a, int& e_ref) {
    e_ref = 255;
    for (int b = 0; b < blocks; ++b) { e_ref = std::min<int>(e_ref, units[static_cast<std::size_t>(b) * tall::kUnitBytes + tall::kScales + r]); }
    exact::I128 acc;
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* unit = units + static_cast<std::size_t>(b) * tall::kUnitBytes;
        std::int32_t p = 0;
        for (int k = 0; k < 32; ++k) { p += canon::e2m1_x2(tall_code(unit, r, k)) * a16_cpu_x(a[2 * b + k / 16], k % 16); }
        mxfp4::add_block(acc, p, unit[tall::kScales + r] - e_ref);
    }
    return acc;
}

const std::uint8_t* tall_band(const ExpertShape& shape, const std::uint8_t* record, int band) {
    return record + mxfp4_up_bytes(shape) +
           static_cast<std::size_t>(band) * mxfp4_blocks(shape.intermediate) * tall::kUnitBytes;
}

void tall_sums_scalar(const std::uint8_t* units, const std::uint8_t* refs, const tall::LiveUnits& live, int ncols,
                      int begin, int end, tall::BandSums* sums) {
    for (int c = 0; c < ncols; ++c) { std::fill_n(sums[c].lane, tall::kRows, std::int64_t{0}); }
    for (int b = begin; b < end; ++b) {
        const std::uint8_t* unit = units + static_cast<std::size_t>(b) * tall::kUnitBytes;
        for (int c = 0; c < ncols && live.quads[b] != 0; ++c) {
            const auto& limbs = live.limbs[c][b];
            std::int32_t x[32];
            for (int j = 0; j < 4 * live.quads[b]; ++j) {
                const auto limb = [&](const std::uint32_t* words) { return words[j / 4] >> (8 * (j % 4)) & 0xFFU; };
                x[j] = static_cast<std::int32_t>(limb(limbs.lo) + (limb(limbs.mid) << 8)) + 65536 * static_cast<std::int8_t>(limb(limbs.hi));
            }
            for (int r = 0; r < tall::kRows; ++r) {
                if (refs[r] == tall::kWideRow) { continue; }
                std::int32_t p = 0;
                for (int j = 0; j < 4 * live.quads[b]; ++j) { p += canon::e2m1_x2(tall_code(unit, r, live.unit[b][j])) * x[j]; }
                sums[c].lane[tall_lane(r)] += static_cast<std::int64_t>(p) * (std::int64_t{1} << (unit[tall::kScales + r] - refs[r]));
            }
        }
    }
}

#if defined(INFERNIX_CPU_X86)

// The places of a byte's set bits in ascending order, then 0x80 (which a byte shuffle turns into zero).
constexpr auto kPlaces = [] {
    std::array<std::array<std::uint8_t, 8>, 256> table{};
    for (unsigned mask = 0; mask < 256; ++mask) {
        int n = 0;
        for (unsigned bit = 0; bit < 8; ++bit) {
            if ((mask >> bit & 1U) != 0) { table[mask][static_cast<std::size_t>(n++)] = static_cast<std::uint8_t>(bit); }
        }
        while (n < 8) { table[mask][static_cast<std::size_t>(n++)] = 0x80; }
    }
    return table;
}();

// tall::pack_live: a block's live units eight at a time, their places in a byte of the live mask by table.
INFERNIX_TARGET("avx2")
void pack_live_avx2(const A16CpuBlock* const* h, int ncols, int begin, int end, tall::LiveUnits& out) {
    const __m256i zero = _mm256_setzero_si256();
    for (int b = begin; b < end; ++b) {
        std::uint32_t live = 0;
        for (int c = 0; c < ncols; ++c) {
            const A16CpuBlock* two = h[c] + 2 * b;
            const __m256i lo  = _mm256_set_m128i(_mm_load_si128(reinterpret_cast<const __m128i*>(two[1].lo)), _mm_load_si128(reinterpret_cast<const __m128i*>(two[0].lo)));
            const __m256i mid = _mm256_set_m128i(_mm_load_si128(reinterpret_cast<const __m128i*>(two[1].mid)), _mm_load_si128(reinterpret_cast<const __m128i*>(two[0].mid)));
            const __m256i hi  = _mm256_set_m128i(_mm_load_si128(reinterpret_cast<const __m128i*>(two[1].hi)), _mm_load_si128(reinterpret_cast<const __m128i*>(two[0].hi)));
            const __m256i any = _mm256_or_si256(_mm256_or_si256(lo, mid), hi);
            live |= ~static_cast<std::uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(any, zero)));
        }
        const int n     = std::popcount(live);
        const int quads = (n + 3) / 4;
        out.quads[b]    = static_cast<std::uint8_t>(quads);
        if (n == 0) { continue; }
        for (int c = 0; c < ncols; ++c) {
            auto& limbs = out.limbs[c][b];
            _mm256_store_si256(reinterpret_cast<__m256i*>(limbs.lo), zero);
            _mm256_store_si256(reinterpret_cast<__m256i*>(limbs.mid), zero);
            _mm256_store_si256(reinterpret_cast<__m256i*>(limbs.hi), zero);
            limbs.bias = h[c][2 * b].wide_bias + h[c][2 * b + 1].wide_bias;
        }
        int at = 0; // units packed so far: at most eight a part, so eight bytes from here stay inside the block's 32
        for (int part = 0; part < 4; ++part) {
            const unsigned mask = live >> (8 * part) & 0xFFU;
            if (mask == 0) { continue; }
            const __m128i places = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(kPlaces[mask].data()));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(out.unit[b] + at), _mm_add_epi8(places, _mm_set1_epi8(static_cast<char>(8 * part))));
            for (int c = 0; c < ncols; ++c) {
                const A16CpuBlock& block = h[c][2 * b + part / 2];
                auto& limbs              = out.limbs[c][b];
                const int from           = 8 * (part % 2);
                const __m128i lo  = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(block.lo + from));
                const __m128i mid = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(block.mid + from));
                const __m128i hi  = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(block.hi + from));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(reinterpret_cast<std::uint8_t*>(limbs.lo) + at), _mm_shuffle_epi8(lo, places));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(reinterpret_cast<std::uint8_t*>(limbs.mid) + at), _mm_shuffle_epi8(mid, places));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(reinterpret_cast<std::uint8_t*>(limbs.hi) + at), _mm_shuffle_epi8(hi, places));
            }
            at += std::popcount(mask);
        }
        for (int j = n; j < 4 * quads; ++j) { out.unit[b][j] = out.unit[b][n - 1]; }
    }
}

// How many blocks ahead of its sums a band's live lines are asked for.
constexpr int kTallAhead = 4;

inline void prefetch_tall(const std::uint8_t* units, const tall::LiveUnits& live, int b) {
    const int places = 4 * live.quads[b];
    if (places == 0) { return; }
    const char* unit = reinterpret_cast<const char*>(units) + static_cast<std::size_t>(b) * tall::kUnitBytes;
    _mm_prefetch(unit + tall::kScales, _MM_HINT_T0);
    _mm_prefetch(unit + tall::kScales + 64, _MM_HINT_T0);
    for (int j = 0; j < places; ++j) { _mm_prefetch(unit + tall::kLineBytes * live.unit[b][j], _MM_HINT_T0); }
}

// Sums of a band's rows over blocks [begin, end) against N columns, live.limbs[c0 + n]. Per block the live quads' lines are
// interleaved into each row group's vectors (raw[a][q]: lane i the quad's codes of row 16 a + i in the low nibbles, 16 a + i + 8
// in the high ones), then every row group takes three dot products a quad and scales P_b into its rows' int64 sums as
// the stored form's kernels do.
#define INFERNIX_MXFP4_TALL_SUMS(NAME, TARGET, DOT)                                                                   \
    template <int N>                                                                                                  \
    INFERNIX_TARGET(TARGET)                                                                                           \
    void NAME(const std::uint8_t* units, const std::uint8_t* refs, const tall::LiveUnits& live, int c0, int begin,    \
              int end, tall::BandSums* sums) {                                                                        \
        const __m256i lut_s = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kSignedCodes.data()))); \
        const __m256i lut_b = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kBiasedCodes.data()))); \
        const __m256i low4  = _mm256_set1_epi8(0x0F);                                                                 \
        const __m256i one   = _mm256_set1_epi32(1);                                                                   \
        const __m128i cap   = _mm_set1_epi8(kInt64Spread);                                                            \
        for (int c = 0; c < N; ++c) { std::memset(sums[c0 + c].lane, 0, sizeof(sums[c0 + c].lane)); }                 \
        for (int b = begin; c0 == 0 && b < std::min(begin + kTallAhead, end); ++b) { prefetch_tall(units, live, b); } \
        for (int b = begin; b < end; ++b) {                                                                           \
            if (c0 == 0 && b + kTallAhead < end) { prefetch_tall(units, live, b + kTallAhead); }                      \
            const int quads = live.quads[b];                                                                          \
            if (quads == 0) { continue; }                                                                             \
            const std::uint8_t* unit = units + static_cast<std::size_t>(b) * tall::kUnitBytes;                        \
            __m256i raw[tall::kGroups][8];                                                                            \
            for (int q = 0; q < quads; ++q) {                                                                         \
                const std::uint8_t* at = live.unit[b] + 4 * q;                                                        \
                for (int half = 0; half < 2; ++half) {                                                                \
                    const std::uint8_t* lines = unit + 32 * half;                                                     \
                    const __m256i e0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lines + tall::kLineBytes * at[0])); \
                    const __m256i e1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lines + tall::kLineBytes * at[1])); \
                    const __m256i e2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lines + tall::kLineBytes * at[2])); \
                    const __m256i e3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lines + tall::kLineBytes * at[3])); \
                    const __m256i a = _mm256_unpacklo_epi8(e0, e1), b2 = _mm256_unpackhi_epi8(e0, e1);                \
                    const __m256i d = _mm256_unpacklo_epi8(e2, e3), f = _mm256_unpackhi_epi8(e2, e3);                 \
                    raw[4 * half][q]     = _mm256_unpacklo_epi16(a, d);                                               \
                    raw[4 * half + 1][q] = _mm256_unpackhi_epi16(a, d);                                               \
                    raw[4 * half + 2][q] = _mm256_unpacklo_epi16(b2, f);                                              \
                    raw[4 * half + 3][q] = _mm256_unpackhi_epi16(b2, f);                                              \
                }                                                                                                     \
            }                                                                                                         \
            for (int g = 0; g < tall::kGroups; ++g) {                                                                 \
                __m256i l0[N], m0[N], h0[N], l1[N], m1[N], h1[N];                                                     \
                for (int c = 0; c < N; ++c) { l0[c] = m0[c] = h0[c] = l1[c] = m1[c] = h1[c] = _mm256_setzero_si256(); } \
                for (int q = 0; q < quads; ++q) {                                                                     \
                    const __m256i i0 = _mm256_and_si256(raw[g][q], low4);                                             \
                    const __m256i i1 = _mm256_and_si256(_mm256_srli_epi16(raw[g][q], 4), low4);                       \
                    const __m256i s0 = _mm256_shuffle_epi8(lut_s, i0), b0 = _mm256_shuffle_epi8(lut_b, i0);           \
                    const __m256i s1 = _mm256_shuffle_epi8(lut_s, i1), b1 = _mm256_shuffle_epi8(lut_b, i1);           \
                    for (int c = 0; c < N; ++c) {                                                                     \
                        const auto& x      = live.limbs[c0 + c][b];                                                   \
                        const __m256i lo   = _mm256_set1_epi32(static_cast<std::int32_t>(x.lo[q]));                   \
                        const __m256i mid  = _mm256_set1_epi32(static_cast<std::int32_t>(x.mid[q]));                  \
                        const __m256i high = _mm256_set1_epi32(static_cast<std::int32_t>(x.hi[q]));                   \
                        l0[c] = DOT(l0[c], lo, s0);                                                                   \
                        m0[c] = DOT(m0[c], mid, s0);                                                                  \
                        h0[c] = DOT(h0[c], b0, high);                                                                 \
                        l1[c] = DOT(l1[c], lo, s1);                                                                   \
                        m1[c] = DOT(m1[c], mid, s1);                                                                  \
                        h1[c] = DOT(h1[c], b1, high);                                                                 \
                    }                                                                                                 \
                }                                                                                                     \
                const __m128i words = _mm_loadu_si128(reinterpret_cast<const __m128i*>(unit + tall::kScales + 16 * g)); \
                const __m128i d     = _mm_min_epu8(_mm_subs_epu8(words, _mm_loadu_si128(reinterpret_cast<const __m128i*>(refs + 16 * g))), cap); \
                const __m256i sw0   = _mm256_sllv_epi32(one, _mm256_cvtepu8_epi32(d));                                \
                const __m256i sw1   = _mm256_sllv_epi32(one, _mm256_cvtepu8_epi32(_mm_srli_si128(d, 8)));             \
                const __m256i sw0o = _mm256_srli_epi64(sw0, 32), sw1o = _mm256_srli_epi64(sw1, 32);                   \
                for (int c = 0; c < N; ++c) {                                                                         \
                    const __m256i bias = _mm256_set1_epi32(live.limbs[c0 + c][b].bias);                               \
                    const __m256i p0 = _mm256_add_epi32(_mm256_add_epi32(l0[c], _mm256_slli_epi32(m0[c], 8)),         \
                                                        _mm256_slli_epi32(_mm256_sub_epi32(h0[c], bias), 16));        \
                    const __m256i p1 = _mm256_add_epi32(_mm256_add_epi32(l1[c], _mm256_slli_epi32(m1[c], 8)),         \
                                                        _mm256_slli_epi32(_mm256_sub_epi32(h1[c], bias), 16));        \
                    __m256i* out = reinterpret_cast<__m256i*>(sums[c0 + c].lane) + 4 * g;                             \
                    _mm256_store_si256(out, _mm256_add_epi64(_mm256_load_si256(out), _mm256_mul_epi32(p0, sw0)));     \
                    _mm256_store_si256(out + 1, _mm256_add_epi64(_mm256_load_si256(out + 1),                          \
                                                                 _mm256_mul_epi32(_mm256_srli_epi64(p0, 32), sw0o))); \
                    _mm256_store_si256(out + 2, _mm256_add_epi64(_mm256_load_si256(out + 2), _mm256_mul_epi32(p1, sw1))); \
                    _mm256_store_si256(out + 3, _mm256_add_epi64(_mm256_load_si256(out + 3),                          \
                                                                 _mm256_mul_epi32(_mm256_srli_epi64(p1, 32), sw1o))); \
                }                                                                                                     \
            }                                                                                                         \
        }                                                                                                             \
    }

INFERNIX_MXFP4_TALL_SUMS(tall_sums_avx2, "avx2", dot4_avx2)
INFERNIX_MXFP4_TALL_SUMS(tall_sums_avxvnni, "avx2,avxvnni", dot4_avxvnni)
INFERNIX_MXFP4_TALL_SUMS(tall_sums_avx512, "avx2,avx512f,avx512vl,avx512vnni", dot4_avx512vl)
#undef INFERNIX_MXFP4_TALL_SUMS

// The parts' total of one row group, in row order.
INFERNIX_TARGET("avx2")
void tall_total(const tall::BandSums* parts, int n_parts, int c, int g, std::int64_t* rows) {
    __m256i v[4];
    for (auto& lanes : v) { lanes = _mm256_setzero_si256(); }
    for (int p = 0; p < n_parts; ++p) {
        const __m256i* at = reinterpret_cast<const __m256i*>(parts[p * kMaxColumns + c].lane) + 4 * g;
        for (int i = 0; i < 4; ++i) { v[i] = _mm256_add_epi64(v[i], _mm256_load_si256(at + i)); }
    }
    store_rows(v[0], v[1], rows);
    store_rows(v[2], v[3], rows + 8);
}

#endif // INFERNIX_CPU_X86

} // namespace

namespace tall {

void raise_down_matrix(const ExpertShape& shape, std::uint8_t* record, std::uint8_t* refs) {
    const int blocks        = mxfp4_blocks(shape.intermediate);
    const std::size_t group = static_cast<std::size_t>(blocks) * kMxfp4UnitBytes; // a stored row group
    thread_local std::vector<std::uint8_t> stored;
    stored.resize(kGroups * group);
    for (int band = 0; band < shape.hidden / kRows; ++band) {
        std::uint8_t* out = record + mxfp4_up_bytes(shape) + static_cast<std::size_t>(band) * kGroups * group;
        std::memcpy(stored.data(), out, stored.size());
        for (int a = 0; a < kGroups; ++a) {
            const std::uint8_t* units = stored.data() + static_cast<std::size_t>(a) * group;
            const RowPlan plan        = row_plan(units, blocks);
            std::uint8_t most[16]{}, least[16];
            std::fill(least, least + 16, std::uint8_t{255});
            for (int b = 0; b < blocks; ++b) {
                const std::uint8_t* unit = units + static_cast<std::size_t>(b) * kMxfp4UnitBytes;
                std::uint8_t* to         = out + static_cast<std::size_t>(b) * kUnitBytes;
                for (int q = 0; q < 8; ++q) {
                    for (int i = 0; i < 8; ++i) {
                        for (int kk = 0; kk < 4; ++kk) { to[kLineBytes * (4 * q + kk) + line_byte(a, i)] = unit[32 * q + 4 * i + kk]; }
                    }
                }
                std::copy_n(unit + 256, 16, to + kScales + 16 * a);
                for (int r = 0; r < 16; ++r) {
                    least[r] = std::min(least[r], unit[256 + r]);
                    most[r]  = std::max(most[r], unit[256 + r]);
                }
            }
            for (int r = 0; r < 16; ++r) {
                refs[band * kRows + 16 * a + r] = plan.wide[r] ? kWideRow : plan.e_ref[r];
                if (most[r] - least[r] <= kInt64Spread) { continue; }
                for (int b = 0; b < blocks; ++b) { // the blocks of zero codes take the reference
                    if (unit_row_live(units + static_cast<std::size_t>(b) * kMxfp4UnitBytes, r)) { continue; }
                    out[static_cast<std::size_t>(b) * kUnitBytes + kScales + 16 * a + r] = plan.e_ref[r];
                }
            }
        }
    }
}

void pack_live(CpuIsa isa, const A16CpuBlock* const* h, int ncols, int begin, int end, LiveUnits& out) {
    if (ncols < 1 || ncols > kMaxColumns || begin < 0 || end < begin || end > static_cast<int>(std::size(out.quads))) {
        throw std::invalid_argument("offloaded_moe: invalid MXFP4 live-unit range");
    }
#if defined(INFERNIX_CPU_X86)
    if (isa != CpuIsa::kScalar) {
        pack_live_avx2(h, ncols, begin, end, out);
        return;
    }
#endif
    (void)isa;
    for (int b = begin; b < end; ++b) {
        int n = 0;
        for (int c = 0; c < ncols; ++c) { out.limbs[c][b] = {}; }
        for (int k = 0; k < 32; ++k) {
            bool live = false;
            for (int c = 0; c < ncols; ++c) { live = live || a16_cpu_x(h[c][2 * b + k / 16], k % 16) != 0; }
            if (!live) { continue; }
            out.unit[b][n] = static_cast<std::uint8_t>(k);
            for (int c = 0; c < ncols; ++c) {
                const auto x = static_cast<std::uint32_t>(a16_cpu_x(h[c][2 * b + k / 16], k % 16));
                auto& limbs  = out.limbs[c][b];
                limbs.lo[n / 4] |= (x & 0xFFU) << (8 * (n % 4));
                limbs.mid[n / 4] |= (x >> 8 & 0xFFU) << (8 * (n % 4));
                limbs.hi[n / 4] |= (x >> 16 & 0xFFU) << (8 * (n % 4));
            }
            ++n;
        }
        out.quads[b] = static_cast<std::uint8_t>((n + 3) / 4);
        for (int j = n; j < 4 * out.quads[b]; ++j) { out.unit[b][j] = out.unit[b][n - 1]; }
        for (int c = 0; c < ncols; ++c) { out.limbs[c][b].bias = h[c][2 * b].wide_bias + h[c][2 * b + 1].wide_bias; }
    }
}

void band_sums(CpuIsa isa, const ExpertShape& shape, const std::uint8_t* record, const std::uint8_t* refs,
               const LiveUnits& live, int ncols, int band, int begin, int end, BandSums* sums) {
    const std::uint8_t* units = tall_band(shape, record, band);
    refs += static_cast<std::size_t>(band) * kRows;
#if defined(INFERNIX_CPU_X86)
#    define INFERNIX_MXFP4_TALL_CALL(NAME)                                                                            \
        for (int c = 0; c < ncols; c += 2) {                                                                          \
            c + 1 < ncols ? NAME<2>(units, refs, live, c, begin, end, sums) : NAME<1>(units, refs, live, c, begin, end, sums); \
        }
    switch (isa) {
    case CpuIsa::kScalar: break;
    case CpuIsa::kAvx2: INFERNIX_MXFP4_TALL_CALL(tall_sums_avx2) return;
    case CpuIsa::kAvxVnni: INFERNIX_MXFP4_TALL_CALL(tall_sums_avxvnni) return;
    default: INFERNIX_MXFP4_TALL_CALL(tall_sums_avx512) return;
    }
#    undef INFERNIX_MXFP4_TALL_CALL
#else
    (void)isa;
#endif
    tall_sums_scalar(units, refs, live, ncols, begin, end, sums);
}

void round_band(CpuIsa isa, const ExpertShape& shape, const std::uint8_t* record, const std::uint8_t* refs,
                const A16CpuBlock* const* h, const int* h_emax, int ncols, int band, const BandSums* parts, int n_parts,
                std::uint16_t* const* y) {
    refs += static_cast<std::size_t>(band) * kRows;
    for (int c = 0; c < ncols; ++c) {
        std::uint16_t* out = y[c] + static_cast<std::size_t>(band) * kRows;
        if (h_emax[c] == canon::kA16NonFinite) {
            std::fill_n(out, kRows, std::uint16_t{0x7FC0U});
            continue;
        }
        for (int g = 0; g < kGroups; ++g) {
            alignas(32) std::int64_t rows[16];
#if defined(INFERNIX_CPU_X86)
            if (isa != CpuIsa::kScalar) {
                tall_total(parts, n_parts, c, g, rows);
                round_rows(rows, refs + 16 * g, h_emax[c], out + 16 * g);
                continue;
            }
#endif
            for (int r = 0; r < 16; ++r) {
                rows[r] = 0;
                for (int p = 0; p < n_parts; ++p) { rows[r] += parts[p * kMaxColumns + c].lane[tall_lane(16 * g + r)]; }
                exact::I128 total;
                exact::add_shifted(total, rows[r], 0);
                out[16 * g + r] = mxfp4::output_bf16(total, refs[16 * g + r], h_emax[c]);
            }
        }
        for (int r = 0; r < kRows; ++r) {
            if (refs[r] != kWideRow) { continue; }
            int e_ref              = 0;
            const exact::I128 sum  = tall_row_sum(tall_band(shape, record, band), mxfp4_blocks(shape.intermediate), r, h[c], e_ref);
            out[r]                 = mxfp4::output_bf16(sum, e_ref, h_emax[c]);
        }
    }
    (void)isa;
}

} // namespace tall

int mxfp4_encode(const std::uint16_t* v, int n, A16CpuBlock* out, std::uint8_t* flags) {
    const int emax = encode_a16(v, n, out, flags);
    mxfp4_mark_zeros(out, n / 16, flags);
    return emax;
}

void mxfp4_mark_zeros(const A16CpuBlock* blocks, int count, std::uint8_t* flags) {
    for (int b = 0; b < count; ++b) {
        const A16CpuBlock& block = blocks[b];
#if defined(INFERNIX_CPU_X86)
        const auto limb     = [](const void* p) { return _mm_load_si128(static_cast<const __m128i*>(p)); };
        const __m128i any   = _mm_or_si128(_mm_or_si128(limb(block.lo), limb(block.mid)), limb(block.hi));
        const auto zeros    = static_cast<unsigned>(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(any, _mm_setzero_si128()))));
#else
        unsigned zeros = 0;
        for (int q = 0; q < 4; ++q) {
            std::uint32_t lo, mid, hi;
            std::memcpy(&lo, block.lo + 4 * q, 4);
            std::memcpy(&mid, block.mid + 4 * q, 4);
            std::memcpy(&hi, block.hi + 4 * q, 4);
            zeros |= static_cast<unsigned>((lo | mid | hi) == 0) << q;
        }
#endif
        flags[b] = static_cast<std::uint8_t>((flags[b] & 1U) | zeros << kZeroQuadBit);
    }
}

namespace {

// Rows [16 rg_begin, 16 rg_end) of one MXFP4 matrix (`matrix`: its row group 0; `blocks` = K / 32 units a row group)
// against `ncols` columns: put(rg, col, u) receives the 16 BF16 outputs of row group rg. Rows whose live words span at
// most kInt64Spread binades sum in int64 on the vector ISAs, wider ones in int128.
template <class Put>
void rows_bf16(CpuIsa isa, const std::uint8_t* matrix, int blocks, int rg_begin, int rg_end, const A16CpuBlock* const* acts,
               const std::uint8_t* const* flags, const int* emax, int ncols, int prefetch_bytes, Put&& put) {
    if (ncols < 1 || ncols > kMaxColumns) { throw std::invalid_argument("offloaded_moe: MXFP4 ncols must be in [1, 8]"); }
    if (blocks < 1 || blocks > mxfp4::kMaxBlocks || rg_begin < 0 || rg_end < rg_begin) {
        throw std::invalid_argument("offloaded_moe: MXFP4 rows of at most 4,096 elements, whole row groups");
    }
    if (!cpu_isa_supported(isa)) { throw std::invalid_argument("offloaded_moe: unsupported CPU ISA"); }
    alignas(32) std::uint16_t u[2][16];
    const auto wide_row = [&](const std::uint8_t* units, const RowPlan& plan, int row, int c) {
        return mxfp4::output_bf16(row_sum_scalar(units, blocks, row, plan.e_ref[row], acts[c]), plan.e_ref[row], emax[c]);
    };
#if defined(INFERNIX_CPU_X86)
    if (isa != CpuIsa::kScalar) {
        // Per pair of columns, the blocks' forms: narrow where both are, a quad zero where both are.
        std::uint8_t forms[(kMaxColumns + 1) / 2][2 * mxfp4::kMaxBlocks];
        bool zeros[(kMaxColumns + 1) / 2]{};
        for (int c = 0; c < ncols; c += 2) {
            unsigned any = 0;
            for (int b = 0; b < 2 * blocks; ++b) {
                const std::uint8_t f = c + 1 < ncols ? flags[c][b] & flags[c + 1][b] : flags[c][b];
                forms[c / 2][b]      = f;
                any |= f;
            }
            zeros[c / 2] = any > 1U;
        }
        for (int rg = rg_begin; rg < rg_end; ++rg) {
            const std::uint8_t* units = matrix + static_cast<std::size_t>(rg) * blocks * kMxfp4UnitBytes;
            const RowPlan plan        = row_plan(units, blocks);
            for (int c0 = 0; c0 < ncols; c0 += 2) {
                const int n = std::min(2, ncols - c0);
                alignas(32) std::int64_t sums[16 * 2];
                rg_sums_vector(isa, n, zeros[c0 / 2], units, blocks, plan.e_ref, acts + c0, forms[c0 / 2], sums,
                               c0 == 0 ? prefetch_bytes : 0);
                for (int c = 0; c < n; ++c) {
                    if (emax[c0 + c] == canon::kA16NonFinite) {
                        std::fill_n(u[c], 16, std::uint16_t{0x7FC0U});
                    } else {
                        round_rows(sums + 16 * c, plan.e_ref, emax[c0 + c], u[c]);
                    }
                    if (plan.any_wide) {
                        for (int row = 0; row < 16; ++row) {
                            if (plan.wide[row]) { u[c][row] = wide_row(units, plan, row, c0 + c); }
                        }
                    }
                    put(rg, c0 + c, u[c]);
                }
            }
        }
        return;
    }
#endif
    (void)flags;
    (void)prefetch_bytes;
    for (int rg = rg_begin; rg < rg_end; ++rg) {
        const std::uint8_t* units = matrix + static_cast<std::size_t>(rg) * blocks * kMxfp4UnitBytes;
        const RowPlan plan        = row_plan(units, blocks);
        for (int c = 0; c < ncols; ++c) {
            for (int row = 0; row < 16; ++row) { u[0][row] = wide_row(units, plan, row, c); }
            put(rg, c, u[0]);
        }
    }
}

} // namespace

void mxfp8_round(const std::uint16_t* v, int n, std::uint16_t* out) {
    for (int g = 0; g < n; g += 32) {
        unsigned peak = 0;
        for (int k = g; k < g + 32; ++k) { peak = std::max(peak, v[k] & 0x7FFFU); }
        if (peak >= 0x7F80U) {
            std::copy_n(v + g, 32, out + g);
            continue;
        }
        // 448 = 1.75 * 2^8: the scale's exponent word. Word zero flushes the group, and so do peaks that word one rounds to word zero's
        // 448 (0x461 to 0x468): rounded values round to themselves.
        const int e = peak <= 0x468U ? 0 : static_cast<int>(peak >> 7) - 8 + ((peak & 127U) > 96);
        for (int k = g; k < g + 32; ++k) {
            const unsigned sign = v[k] & 0x8000U, a = v[k] & 0x7FFFU;
            if (e <= 0) {
                out[k] = static_cast<std::uint16_t>(sign);
                continue;
            }
            // E4M3 keeps 4 significant bits down to 2^-6 of the scale. Adding 1.5 * 2^52 quanta rounds to a quantum. A subnormal's
            // first bit lies below its exponent field, which matters under the least scales alone.
            const int first = e < 7 && a < 128 ? std::bit_width(a) - 7 : static_cast<int>(a >> 7);
            const int field = std::max(first, e - 6);
            const double step =
                std::bit_cast<double>(static_cast<std::uint64_t>(field - 127 - 3 + 52 + 1023) << 52 | std::uint64_t{1} << 51);
            const double r = (static_cast<double>(std::bit_cast<float>(a << 16)) + step) - step;
            out[k] = static_cast<std::uint16_t>(sign | std::bit_cast<std::uint32_t>(static_cast<float>(r)) >> 16);
        }
    }
}

void mxfp4_relu2_table(float clamp, std::uint16_t* table) {
    for (unsigned u = 0; u < 65536; ++u) { table[u] = mxfp4::expert_relu2_bf16(static_cast<std::uint16_t>(u), clamp); }
}

void mxfp4_up(CpuIsa isa, const ExpertShape& shape, const std::uint8_t* record, const A16CpuBlock* const* x,
              const std::uint8_t* const* x_flags, const int* x_emax, int ncols, int rg_begin, int rg_end,
              const std::uint16_t* relu2, std::uint16_t* const* h, int prefetch_bytes, const CpuExpertTerms* terms) {
    if (rg_end > shape.intermediate / 16) { throw std::invalid_argument("offloaded_moe: MXFP4 up rows beyond I"); }
    rows_bf16(isa, record, shape.hidden / 32, rg_begin, rg_end, x, x_flags, x_emax, ncols, prefetch_bytes,
              [&](int rg, int c, const std::uint16_t* u) {
                  std::uint16_t up[16];
                  if (terms != nullptr && terms->column[c] != nullptr) {
                      expert_lora::cpu_adapt(isa != CpuIsa::kScalar, u, terms->column[c] + 16 * rg, 16, up);
                      u = up;
                  }
                  for (int row = 0; row < 16; ++row) { h[c][16 * rg + row] = relu2[u[row]]; }
              });
}

void mxfp4_down(CpuIsa isa, const ExpertShape& shape, const std::uint8_t* record, const A16CpuBlock* const* h,
                const std::uint8_t* const* h_flags, const int* h_emax, int ncols, int rg_begin, int rg_end,
                std::uint16_t* const* y, int prefetch_bytes) {
    if (rg_end > shape.hidden / 16) { throw std::invalid_argument("offloaded_moe: MXFP4 down rows beyond H"); }
    rows_bf16(isa, record + mxfp4_up_bytes(shape), shape.intermediate / 32, rg_begin, rg_end, h, h_flags, h_emax, ncols,
              prefetch_bytes, [&](int rg, int c, const std::uint16_t* u) { std::copy_n(u, 16, y[c] + 16 * rg); });
}

} // namespace infernix::ops::offloaded_moe
