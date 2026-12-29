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

// The widest span of a row's scale words in a flat row group (below).
constexpr int kFlatSpread = 3;

#if defined(INFERNIX_CPU_X86)
inline bool all_flat(__m128i spans) {
    return _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_subs_epu8(spans, _mm_set1_epi8(kFlatSpread)),
                                            _mm_setzero_si128())) == 0xFFFF;
}
#endif

// A row group's 16 reference exponents and which rows sum in int128: a row whose scale words (live or dead) span at
// most kInt64Spread takes its smallest word; another takes its smallest live word, in int128 when its live words span
// more than kInt64Spread. (An all-dead row sums to zero whatever its reference.)
struct RowPlan {
    alignas(16) std::uint8_t e_ref[16];
    bool wide[16];
    bool any_wide;
    bool flat; // every row's words, live or dead, span at most three binades (only the vector ISAs'
               // plans say so)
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
    const __m128i spans  = _mm_sub_epi8(most, least);
    plan.flat            = all_flat(spans);
    const __m128i beyond = _mm_subs_epu8(spans, _mm_set1_epi8(kInt64Spread));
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

// ---------------------------------------------------------------- flat row groups on balanced
// digits
//
// The scale words of almost every row span at most three binades (99.7 % of Nano's rows span at
// most two). A row group of such rows alone is flat: each weight, times its block's 2^(e_b -
// e_ref), is a small integer c2 2^s with |c2 2^s| <= 96, and one row's whole sum is a sum of such
// products, with no scaling a block. The weights are kept as unsigned bytes c2 2^s + 96, so that X
// can take balanced digits, X = d0 + 256 d1 + 65536 d2 with each a signed byte: a quad of X rarely
// needs all three, and a digit that is zero in a whole quad is left out. The offset adds 96 X an
// element, the same for every row: one subtraction a column. |a digit's sum| <= 4,096 * 192 * 128 <
// 2^27, exact in int32.
constexpr int kCodeBias = 12; // kBiasedCodes' offset
constexpr int kFlatBias = 96;
static_assert(kCodeBias << kFlatSpread == kFlatBias && 2 * kFlatBias <= 255);

// One block's scales for a flat row group: per half (rows 0-7, 8-15; a lane a row) the shift s and
// the bytes 96 - 12 2^s.
struct FlatScales {
    __m256i shift[2], offset[2];
};

INFERNIX_TARGET("avx2")

inline void flat_scales(__m128i s, FlatScales& out) {
    const __m128i offsets =
        _mm_setr_epi8(kFlatBias - kCodeBias, kFlatBias - 2 * kCodeBias, kFlatBias - 4 * kCodeBias,
                      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i spread = _mm256_setr_epi8(0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12, 0,
                                            0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12);
    const __m128i o      = _mm_shuffle_epi8(offsets, s);
    out.shift[0]         = _mm256_cvtepu8_epi32(s);
    out.shift[1]         = _mm256_cvtepu8_epi32(_mm_srli_si128(s, 8));
    out.offset[0]        = _mm256_shuffle_epi8(_mm256_cvtepu8_epi32(o), spread);
    out.offset[1]        = _mm256_shuffle_epi8(_mm256_cvtepu8_epi32(_mm_srli_si128(o, 8)), spread);
}

// Eight rows' int64 sums l + 256 m + 65536 h - bias, those of the even and of the odd lanes.
INFERNIX_TARGET("avx2")

inline __m256i even_digit_rows(__m256i l, __m256i m, __m256i h, __m256i bias) {
    const __m256i low = _mm256_mul_epi32(l, _mm256_set1_epi64x(1)),
                  mid = _mm256_mul_epi32(m, _mm256_set1_epi64x(256));
    return _mm256_sub_epi64(_mm256_add_epi64(_mm256_add_epi64(low, mid),
                                             _mm256_mul_epi32(h, _mm256_set1_epi64x(65536))),
                            bias);
}
INFERNIX_TARGET("avx2")

inline void digit_rows(__m256i l, __m256i m, __m256i h, __m256i bias, __m256i& even, __m256i& odd) {
    even = even_digit_rows(l, m, h, bias);
    odd  = even_digit_rows(_mm256_srli_epi64(l, 32), _mm256_srli_epi64(m, 32),
                           _mm256_srli_epi64(h, 32), bias);
}

// A flat row group's weights, per quad the 32 bytes of rows 0-7 and of rows 8-15 (lane i row i, or
// 8 + i).
INFERNIX_TARGET("avx2")

void flat_weights(const std::uint8_t* units, int blocks, const std::uint8_t* e_ref,
                  std::uint8_t* out, int prefetch_bytes) {
    const __m256i lut = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kBiasedCodes.data())));
    const __m256i low4 = _mm256_set1_epi8(0x0F);
    const __m128i eref = _mm_load_si128(reinterpret_cast<const __m128i*>(e_ref));
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* unit = units + static_cast<std::size_t>(b) * kMxfp4UnitBytes;
        prefetch_unit(unit, prefetch_bytes);
        FlatScales s;
        flat_scales(
            _mm_sub_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(unit + 256)), eref), s);
        for (int q = 0; q < 8; ++q, out += 64) {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(unit + 32 * q));
            const __m256i w0  = _mm256_shuffle_epi8(lut, _mm256_and_si256(raw, low4));
            const __m256i w1 =
                _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), low4));
            _mm256_store_si256(reinterpret_cast<__m256i*>(out),
                               _mm256_add_epi8(_mm256_sllv_epi32(w0, s.shift[0]), s.offset[0]));
            _mm256_store_si256(reinterpret_cast<__m256i*>(out + 32),
                               _mm256_add_epi8(_mm256_sllv_epi32(w1, s.shift[1]), s.offset[1]));
        }
    }
}

// One column's 16 int64 row sums over a flat row group's weights. The quads of two digits run three
// at a time and those of three two at a time: a dot product's result is ready five cycles later,
// and two start each cycle.
#    define INFERNIX_MXFP4_QUAD_DOTS(DOT, l0, l1, h0, h1, i, first, second)                        \
        {                                                                                          \
            const __m256i w0 =                                                                     \
                _mm256_load_si256(reinterpret_cast<const __m256i*>(weights + x.at[i]));            \
            const __m256i w1 =                                                                     \
                _mm256_load_si256(reinterpret_cast<const __m256i*>(weights + x.at[i] + 32));       \
            __m256i d = _mm256_set1_epi32(x.digit[first][i]);                                      \
            l0        = DOT(l0, w0, d);                                                            \
            l1        = DOT(l1, w1, d);                                                            \
            d         = _mm256_set1_epi32(x.digit[second][i]);                                     \
            h0        = DOT(h0, w0, d);                                                            \
            h1        = DOT(h1, w1, d);                                                            \
        }
#    define INFERNIX_MXFP4_QUAD_SUMS(NAME, TARGET, DOT)                                            \
        template <int kLow>                                                                        \
        INFERNIX_TARGET(TARGET)                                                                    \
        void NAME##_two(const std::uint8_t* weights, const UpQuads& x, int i, int end,             \
                        __m256i* acc) {                                                            \
            const __m256i zero = _mm256_setzero_si256();                                           \
            __m256i a0 = acc[0], a1 = acc[1], a2 = acc[2], a3 = acc[3];                            \
            __m256i b0 = zero, b1 = zero, b2 = zero, b3 = zero, c0 = zero, c1 = zero, c2 = zero,   \
                    c3 = zero;                                                                     \
            for (; i + 3 <= end; i += 3) {                                                         \
                INFERNIX_MXFP4_QUAD_DOTS(DOT, a0, a1, a2, a3, i, kLow, kLow + 1)                   \
                INFERNIX_MXFP4_QUAD_DOTS(DOT, b0, b1, b2, b3, i + 1, kLow, kLow + 1)               \
                INFERNIX_MXFP4_QUAD_DOTS(DOT, c0, c1, c2, c3, i + 2, kLow, kLow + 1)               \
            }                                                                                      \
            for (; i < end; ++i) {                                                                 \
                INFERNIX_MXFP4_QUAD_DOTS(DOT, a0, a1, a2, a3, i, kLow, kLow + 1)                   \
            }                                                                                      \
            acc[0] = _mm256_add_epi32(a0, _mm256_add_epi32(b0, c0));                               \
            acc[1] = _mm256_add_epi32(a1, _mm256_add_epi32(b1, c1));                               \
            acc[2] = _mm256_add_epi32(a2, _mm256_add_epi32(b2, c2));                               \
            acc[3] = _mm256_add_epi32(a3, _mm256_add_epi32(b3, c3));                               \
        }                                                                                          \
        INFERNIX_TARGET(TARGET)                                                                    \
        void NAME(const std::uint8_t* weights, const UpQuads& x, std::int64_t* out) {              \
            const __m256i zero = _mm256_setzero_si256();                                           \
            __m256i acc[6]     = {zero, zero, zero,                                                \
                                  zero, zero, zero}; /* d0, d1, d2: rows 0-7, 8-15 each */         \
            NAME##_two<0>(weights, x, 0, x.top, acc);                                              \
            NAME##_two<1>(weights, x, x.low, x.count, acc + 2);                                    \
            __m256i a0 = acc[0], a1 = acc[1], a2 = acc[2], a3 = acc[3], a4 = acc[4], a5 = acc[5];  \
            __m256i b0 = zero, b1 = zero, b2 = zero, b3 = zero, b4 = zero, b5 = zero;              \
            int i = x.top;                                                                         \
            for (; i < x.low; ++i) {                                                               \
                {                                                                                  \
                    const __m256i w0 =                                                             \
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(weights + x.at[i]));    \
                    const __m256i w1 = _mm256_load_si256(                                          \
                        reinterpret_cast<const __m256i*>(weights + x.at[i] + 32));                 \
                    __m256i d = _mm256_set1_epi32(x.digit[0][i]);                                  \
                    a0        = DOT(a0, w0, d);                                                    \
                    a1        = DOT(a1, w1, d);                                                    \
                    d         = _mm256_set1_epi32(x.digit[1][i]);                                  \
                    a2        = DOT(a2, w0, d);                                                    \
                    a3        = DOT(a3, w1, d);                                                    \
                    d         = _mm256_set1_epi32(x.digit[2][i]);                                  \
                    a4        = DOT(a4, w0, d);                                                    \
                    a5        = DOT(a5, w1, d);                                                    \
                }                                                                                  \
                if (++i == x.low) { break; }                                                       \
                const __m256i w0 =                                                                 \
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(weights + x.at[i]));        \
                const __m256i w1 =                                                                 \
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(weights + x.at[i] + 32));   \
                __m256i d = _mm256_set1_epi32(x.digit[0][i]);                                      \
                b0        = DOT(b0, w0, d);                                                        \
                b1        = DOT(b1, w1, d);                                                        \
                d         = _mm256_set1_epi32(x.digit[1][i]);                                      \
                b2        = DOT(b2, w0, d);                                                        \
                b3        = DOT(b3, w1, d);                                                        \
                d         = _mm256_set1_epi32(x.digit[2][i]);                                      \
                b4        = DOT(b4, w0, d);                                                        \
                b5        = DOT(b5, w1, d);                                                        \
            }                                                                                      \
            const __m256i bias = _mm256_set1_epi64x(kFlatBias * x.sum);                            \
            __m256i even, odd;                                                                     \
            digit_rows(_mm256_add_epi32(a0, b0), _mm256_add_epi32(a2, b2),                         \
                       _mm256_add_epi32(a4, b4), bias, even, odd);                                 \
            store_rows(even, odd, out);                                                            \
            digit_rows(_mm256_add_epi32(a1, b1), _mm256_add_epi32(a3, b3),                         \
                       _mm256_add_epi32(a5, b5), bias, even, odd);                                 \
            store_rows(even, odd, out + 8);                                                        \
        }

INFERNIX_MXFP4_QUAD_SUMS(quad_sums_avxvnni, "avx2,avxvnni", dot4_avxvnni)
INFERNIX_MXFP4_QUAD_SUMS(quad_sums_avx512, "avx2,avx512f,avx512vl,avx512vnni", dot4_avx512vl)
#    undef INFERNIX_MXFP4_QUAD_SUMS
#    undef INFERNIX_MXFP4_QUAD_DOTS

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

using tall::LiveUnits;

void tall_sums_scalar(const std::uint8_t* units, const std::uint8_t* refs, const LiveUnits* live,
                      int ncols, int begin, int end, tall::BandSums* sums) {
    for (int c = 0; c < ncols; ++c) {
        const LiveUnits& x = live[c];
        std::fill_n(sums[c].lane, tall::kRows, std::int64_t{0});
        for (int run = begin / LiveUnits::kRun; run < end / LiveUnits::kRun; ++run) {
            for (int q = run * LiveUnits::kRunQuads; q < x.end[run]; ++q) {
                const std::uint8_t* unit =
                    units + static_cast<std::size_t>(x.block[q]) * tall::kUnitBytes;
                for (int k = 0; k < 4; ++k) {
                    std::int64_t v = 0;
                    for (int d = 2; d >= 0; --d) {
                        v = 256 * v + static_cast<std::int8_t>(x.digit[d][q] >> (8 * k) & 0xFF);
                    }
                    for (int r = 0; r < tall::kRows; ++r) {
                        if (refs[r] == tall::kWideRow) { continue; }
                        sums[c].lane[tall_lane(r)] +=
                            canon::e2m1_x2(tall_code(unit, r, x.unit[q][k])) * v *
                            (std::int64_t{1} << (unit[tall::kScales + r] - refs[r]));
                    }
                }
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

INFERNIX_TARGET("avx2")

inline __m256i two_blocks(const void* low, const void* high) {
    return _mm256_set_m128i(_mm_load_si128(static_cast<const __m128i*>(high)),
                            _mm_load_si128(static_cast<const __m128i*>(low)));
}

// The sum of 32 bytes' products u[i] s[i], u unsigned and s signed, |u s| < 2^14.
INFERNIX_TARGET("avx2")

inline std::int32_t byte_products(__m256i u, __m256i s) {
    const __m256i words = _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
    const __m128i four =
        _mm_add_epi32(_mm256_castsi256_si128(words), _mm256_extracti128_si256(words, 1));
    const __m128i two = _mm_add_epi32(four, _mm_unpackhi_epi64(four, four));
    return _mm_cvtsi128_si32(two) + _mm_extract_epi32(two, 1);
}

// 32 elements' balanced digits from their limbs: a byte of 128 or more is, as a signed byte, itself
// less 256, and carries one into the next limb. (The low digit is the low limb itself.)
INFERNIX_TARGET("avx2")

inline void upper_digits(__m256i lo, __m256i mid, __m256i hi, __m256i& second, __m256i& third) {
    const __m256i zero = _mm256_setzero_si256(), carry = _mm256_cmpgt_epi8(zero, lo);
    second = _mm256_sub_epi8(mid, carry);
    third  = _mm256_sub_epi8(
        hi, _mm256_or_si256(_mm256_cmpgt_epi8(zero, second),
                            _mm256_and_si256(carry, _mm256_cmpeq_epi8(second, zero))));
}

// The 32-bit lanes of a byte's set bits, first ones first (the rest repeat lane 0).
constexpr auto kLanes = [] {
    std::array<std::array<std::int32_t, 8>, 256> table{};
    for (unsigned mask = 0; mask < 256; ++mask) {
        int n = 0;
        for (int bit = 0; bit < 8; ++bit) {
            if ((mask >> bit & 1U) != 0) { table[mask][static_cast<std::size_t>(n++)] = bit; }
        }
    }
    return table;
}();

INFERNIX_TARGET("avx2")

inline unsigned zero_lanes(__m256i v) {
    return static_cast<unsigned>(
        _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, _mm256_setzero_si256()))));
}

INFERNIX_TARGET("avx2")

inline void store_lanes(void* to, __m256i v, __m256i lanes) {
    _mm256_storeu_si256(static_cast<__m256i*>(to), _mm256_permutevar8x32_epi32(v, lanes));
}

// mxfp4_up_quads: the digits of eight quads at a time, then each class's quads moved together. A
// move writes eight places, those past its own overwritten by the next one's; the classes follow
// each other in the arrays, which hold eight places more.
INFERNIX_TARGET("avx2")

void up_quads_avx2(const A16CpuBlock* x, UpQuads& out) {
    constexpr int kEights = UpQuads::kQuads / 8;
    const __m256i one     = _mm256_set1_epi8(1);
    __m256i digit[kEights][3];
    unsigned classes[3][kEights];
    int counts[3]    = {};
    std::int64_t sum = 0;
    for (int e = 0; e < kEights; ++e) {
        const A16CpuBlock* two = x + 2 * e;
        const __m256i lo       = two_blocks(two[0].lo, two[1].lo),
                      mid      = two_blocks(two[0].mid, two[1].mid),
                      hi       = two_blocks(two[0].hi, two[1].hi);
        digit[e][0]            = lo;
        upper_digits(lo, mid, hi, digit[e][1], digit[e][2]);
        sum +=
            byte_products(lo, one) + 256 * byte_products(mid, one) + 65536 * byte_products(one, hi);
        const unsigned no_top = zero_lanes(digit[e][2]), no_low = zero_lanes(lo);
        const unsigned none = no_top & no_low & zero_lanes(digit[e][1]);
        classes[0][e]       = no_top & ~none;
        classes[1][e]       = ~no_top & ~no_low & 0xFFU;
        classes[2][e]       = no_low & ~no_top;
        for (int k = 0; k < 3; ++k) { counts[k] += std::popcount(classes[k][e]); }
    }
    out.top             = counts[0];
    out.low             = out.top + counts[1];
    out.count           = out.low + counts[2];
    out.sum             = sum;
    const __m256i eight = _mm256_setr_epi32(0, 64, 128, 192, 256, 320, 384, 448);
    int n               = 0;
    for (const auto& masks : classes) {
        for (int e = 0; e < kEights; ++e) {
            if (masks[e] == 0) { continue; }
            const __m256i lanes =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kLanes[masks[e]].data()));
            store_lanes(out.at + n, _mm256_add_epi32(eight, _mm256_set1_epi32(512 * e)), lanes);
            for (int d = 0; d < 3; ++d) { store_lanes(out.digit[d] + n, digit[e][d], lanes); }
            n += std::popcount(masks[e]);
        }
    }
}

// tall::pack_live: a block's live units eight at a time, their places in a byte of the live mask by
// table.
INFERNIX_TARGET("avx2")

void pack_live_avx2(const A16CpuBlock* h, int begin, int end, LiveUnits& out) {
    const __m256i zero = _mm256_setzero_si256(), one = _mm256_set1_epi8(1);
    for (int run = begin / LiveUnits::kRun; run < end / LiveUnits::kRun; ++run) {
        int n = run * LiveUnits::kRunQuads;
        for (int b = run * LiveUnits::kRun; b < (run + 1) * LiveUnits::kRun; ++b) {
            const A16CpuBlock* two = h + 2 * b;
            const __m256i lo       = two_blocks(two[0].lo, two[1].lo),
                          mid      = two_blocks(two[0].mid, two[1].mid),
                          hi       = two_blocks(two[0].hi, two[1].hi);
            const __m256i any      = _mm256_or_si256(_mm256_or_si256(lo, mid), hi);
            const auto live =
                ~static_cast<std::uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(any, zero)));
            if (live == 0) {
                out.sum[b] = 0;
                continue;
            }
            __m256i second, third;
            upper_digits(lo, mid, hi, second, third);
            alignas(32) std::uint8_t digit[3][32];
            _mm256_store_si256(reinterpret_cast<__m256i*>(digit[0]), lo);
            _mm256_store_si256(reinterpret_cast<__m256i*>(digit[1]), second);
            _mm256_store_si256(reinterpret_cast<__m256i*>(digit[2]), third);
            out.sum[b] = byte_products(lo, one) + 256 * byte_products(mid, one) +
                         65536 * byte_products(one, hi);
            alignas(32) std::uint8_t unit[40], packed[3][64];
            for (auto& p : packed) { _mm256_store_si256(reinterpret_cast<__m256i*>(p), zero); }
            int at = 0; // units packed so far: at most eight a part, so eight bytes from here stay
                        // inside the block's 32
            for (int part = 0; part < 4; ++part) {
                const unsigned mask = live >> (8 * part) & 0xFFU;
                if (mask == 0) { continue; }
                const __m128i places =
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(kPlaces[mask].data()));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(unit + at),
                                 _mm_add_epi8(places, _mm_set1_epi8(static_cast<char>(8 * part))));
                for (int d = 0; d < 3; ++d) {
                    const __m128i eight =
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(digit[d] + 8 * part));
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(packed[d] + at),
                                     _mm_shuffle_epi8(eight, places));
                }
                at += std::popcount(mask);
            }
            const int quads = (at + 3) / 4;
            for (int j = at; j < 4 * quads; ++j) { unit[j] = unit[at - 1]; }
            // Eight quads' places each, those past the block's own overwritten by the next block's.
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.unit[n]),
                                _mm256_load_si256(reinterpret_cast<const __m256i*>(unit)));
            for (int d = 0; d < 3; ++d) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(&out.digit[d][n]),
                                    _mm256_load_si256(reinterpret_cast<const __m256i*>(packed[d])));
            }
            std::memset(out.block + n, b, 8);
            n += quads;
        }
        out.end[run] = static_cast<std::uint16_t>(n);
    }
}

constexpr int kPiece     = 32; // the blocks whose codes band_sums gathers at a time
constexpr int kTallAhead = 12; // the quads whose lines are fetched ahead
static_assert(sizeof(tall::Codes) ==
              static_cast<std::size_t>(kMaxColumns) * tall::kGroups * 8 * kPiece * 32);

// Brings in a column's lines kTallAhead quads before they are read, across runs, a block's scale
// lines with its first quad.
struct Fetch {
    const std::uint8_t* units;
    const LiveUnits& x;
    int run, stop, q;
    int block = -1;

    Fetch(const std::uint8_t* record, const LiveUnits& column, int first_run, int last_run)
        : units(record), x(column), run(first_run), stop(last_run),
          q(first_run * LiveUnits::kRunQuads) {
        for (int i = 0; i < kTallAhead; ++i) { next(); }
    }

    void next() {
        for (; run < stop && q == x.end[run]; q = run * LiveUnits::kRunQuads) { ++run; }
        if (run >= stop) { return; }
        const char* unit = reinterpret_cast<const char*>(units) +
                           static_cast<std::size_t>(x.block[q]) * tall::kUnitBytes;
        if (x.block[q] != block) {
            block = x.block[q];
            _mm_prefetch(unit + tall::kScales, _MM_HINT_T0);
            _mm_prefetch(unit + tall::kScales + 64, _MM_HINT_T0);
        }
        // Written out: of a loop over the four, MSVC keeps the first alone.
        _mm_prefetch(unit + tall::kLineBytes * x.unit[q][0], _MM_HINT_T0);
        _mm_prefetch(unit + tall::kLineBytes * x.unit[q][1], _MM_HINT_T0);
        _mm_prefetch(unit + tall::kLineBytes * x.unit[q][2], _MM_HINT_T0);
        _mm_prefetch(unit + tall::kLineBytes * x.unit[q][3], _MM_HINT_T0);
        ++q;
    }
};

// Quad q's four lines interleaved into each row group's vector: out[g pitch] holds its codes of row
// 16 g + r in lane r's low nibbles, those of row 16 g + r + 8 in its high ones.
INFERNIX_TARGET("avx2")

inline void gather_quad(const std::uint8_t* units, const LiveUnits& x, int q, int pitch,
                        __m256i* out) {
    const std::uint8_t* unit = units + static_cast<std::size_t>(x.block[q]) * tall::kUnitBytes;
    for (int half = 0; half < 2; ++half, out += static_cast<std::ptrdiff_t>(4) * pitch) {
        const std::uint8_t* lines = unit + 32 * half;
        const __m256i e0          = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(lines + tall::kLineBytes * x.unit[q][0]));
        const __m256i e1 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(lines + tall::kLineBytes * x.unit[q][1]));
        const __m256i e2 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(lines + tall::kLineBytes * x.unit[q][2]));
        const __m256i e3 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(lines + tall::kLineBytes * x.unit[q][3]));
        const __m256i a = _mm256_unpacklo_epi8(e0, e1), b = _mm256_unpackhi_epi8(e0, e1);
        const __m256i c = _mm256_unpacklo_epi8(e2, e3), d = _mm256_unpackhi_epi8(e2, e3);
        _mm256_store_si256(out, _mm256_unpacklo_epi16(a, c));
        _mm256_store_si256(out + pitch, _mm256_unpackhi_epi16(a, c));
        _mm256_store_si256(out + 2 * static_cast<std::ptrdiff_t>(pitch),
                           _mm256_unpacklo_epi16(b, d));
        _mm256_store_si256(out + 3 * static_cast<std::ptrdiff_t>(pitch),
                           _mm256_unpackhi_epi16(b, d));
    }
}

// flat_quads: a column's quads [from, to) against a flat row group, l, m and h (acc[0], [1]; [2],
// [3]; [4], [5]) the digits' sums. scaled_blocks: one column's blocks [begin, end) against the row
// groups of the mask `groups`, whatever their scales: each block's lines are gathered and its P_b
// scaled into the rows' int64 sums as the stored form's kernels do, while the next lines arrive.
#    define INFERNIX_MXFP4_TALL_FLAT(NAME, TARGET, DOT)                                            \
        INFERNIX_TARGET(TARGET)                                                                    \
        void NAME(const __m256i* codes, const LiveUnits& x, int from, int to,                      \
                  const FlatScales* scales, __m256i* acc) {                                        \
            const __m256i lut = _mm256_broadcastsi128_si256(                                       \
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(kBiasedCodes.data())));           \
            const __m256i low4 = _mm256_set1_epi8(0x0F);                                           \
            __m256i l0 = acc[0], l1 = acc[1], m0 = acc[2], m1 = acc[3], h0 = acc[4], h1 = acc[5];  \
            for (int q = from; q < to; ++q) {                                                      \
                const __m256i raw   = _mm256_load_si256(codes++);                                  \
                const FlatScales& s = scales[x.block[q] % kPiece];                                 \
                const __m256i w0    = _mm256_add_epi8(                                             \
                    _mm256_sllv_epi32(_mm256_shuffle_epi8(lut, _mm256_and_si256(raw, low4)),       \
                                      s.shift[0]),                                                 \
                    s.offset[0]);                                                                  \
                const __m256i w1 = _mm256_add_epi8(                                                \
                    _mm256_sllv_epi32(_mm256_shuffle_epi8(                                         \
                                          lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), low4)), \
                                      s.shift[1]),                                                 \
                    s.offset[1]);                                                                  \
                __m256i d = _mm256_set1_epi32(x.digit[0][q]);                                      \
                l0        = DOT(l0, w0, d);                                                        \
                l1        = DOT(l1, w1, d);                                                        \
                d         = _mm256_set1_epi32(x.digit[1][q]);                                      \
                m0        = DOT(m0, w0, d);                                                        \
                m1        = DOT(m1, w1, d);                                                        \
                d         = _mm256_set1_epi32(x.digit[2][q]);                                      \
                h0        = DOT(h0, w0, d);                                                        \
                h1        = DOT(h1, w1, d);                                                        \
            }                                                                                      \
            acc[0] = l0, acc[1] = l1, acc[2] = m0, acc[3] = m1, acc[4] = h0, acc[5] = h1;          \
        }

#    define INFERNIX_MXFP4_TALL_SCALED(NAME, TARGET, DOT)                                          \
        INFERNIX_TARGET(TARGET)                                                                    \
        void NAME(const std::uint8_t* units, const std::uint8_t* refs, const LiveUnits& x,         \
                  int begin, int end, unsigned groups, __m256i* sums) {                            \
            const __m256i lut = _mm256_broadcastsi128_si256(                                       \
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(kBiasedCodes.data())));           \
            const __m256i low4 = _mm256_set1_epi8(0x0F), one = _mm256_set1_epi32(1);               \
            const __m128i cap = _mm_set1_epi8(kInt64Spread);                                       \
            Fetch ahead(units, x, begin / LiveUnits::kRun, end / LiveUnits::kRun);                 \
            for (int run = begin / LiveUnits::kRun; run < end / LiveUnits::kRun; ++run) {          \
                const int first = run * LiveUnits::kRunQuads, last = x.end[run];                   \
                for (int q = first; q < last;) {                                                   \
                    const int b = x.block[q];                                                      \
                    __m256i codes[8 * tall::kGroups];                                              \
                    int n = 0;                                                                     \
                    for (; q + n < last && x.block[q + n] == b; ++n) {                             \
                        ahead.next();                                                              \
                        gather_quad(units, x, q + n, 8, codes + n);                                \
                    }                                                                              \
                    const std::uint8_t* words =                                                    \
                        units + static_cast<std::size_t>(b) * tall::kUnitBytes + tall::kScales;    \
                    const __m256i bias = _mm256_set1_epi32(kCodeBias * x.sum[b]);                  \
                    for (unsigned left = groups; left != 0; left &= left - 1) {                    \
                        const int g = std::countr_zero(left);                                      \
                        __m256i l0 = _mm256_setzero_si256(), l1 = l0, m0 = l0, m1 = l0, h0 = l0,   \
                                h1 = l0;                                                           \
                        for (int i = 0; i < n; ++i) {                                              \
                            const __m256i raw = _mm256_load_si256(codes + 8 * g + i);              \
                            const __m256i w0 =                                                     \
                                _mm256_shuffle_epi8(lut, _mm256_and_si256(raw, low4));             \
                            const __m256i w1 = _mm256_shuffle_epi8(                                \
                                lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), low4));           \
                            __m256i d = _mm256_set1_epi32(x.digit[0][q + i]);                      \
                            l0        = DOT(l0, w0, d);                                            \
                            l1        = DOT(l1, w1, d);                                            \
                            d         = _mm256_set1_epi32(x.digit[1][q + i]);                      \
                            m0        = DOT(m0, w0, d);                                            \
                            m1        = DOT(m1, w1, d);                                            \
                            d         = _mm256_set1_epi32(x.digit[2][q + i]);                      \
                            h0        = DOT(h0, w0, d);                                            \
                            h1        = DOT(h1, w1, d);                                            \
                        }                                                                          \
                        const __m128i e =                                                          \
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(words + 16 * g));     \
                        const __m128i s = _mm_min_epu8(                                            \
                            _mm_subs_epu8(e, _mm_loadu_si128(reinterpret_cast<const __m128i*>(     \
                                                 refs + 16 * g))),                                 \
                            cap);                                                                  \
                        const __m256i s0 = _mm256_sllv_epi32(one, _mm256_cvtepu8_epi32(s)),        \
                                      s1 = _mm256_sllv_epi32(                                      \
                                          one, _mm256_cvtepu8_epi32(_mm_srli_si128(s, 8)));        \
                        const __m256i p0 = _mm256_sub_epi32(                                       \
                            _mm256_add_epi32(_mm256_add_epi32(l0, _mm256_slli_epi32(m0, 8)),       \
                                             _mm256_slli_epi32(h0, 16)),                           \
                            bias);                                                                 \
                        const __m256i p1 = _mm256_sub_epi32(                                       \
                            _mm256_add_epi32(_mm256_add_epi32(l1, _mm256_slli_epi32(m1, 8)),       \
                                             _mm256_slli_epi32(h1, 16)),                           \
                            bias);                                                                 \
                        __m256i* out = sums + 4 * g;                                               \
                        _mm256_store_si256(out, _mm256_add_epi64(_mm256_load_si256(out),           \
                                                                 _mm256_mul_epi32(p0, s0)));       \
                        _mm256_store_si256(                                                        \
                            out + 1,                                                               \
                            _mm256_add_epi64(_mm256_load_si256(out + 1),                           \
                                             _mm256_mul_epi32(_mm256_srli_epi64(p0, 32),           \
                                                              _mm256_srli_epi64(s0, 32))));        \
                        _mm256_store_si256(out + 2, _mm256_add_epi64(_mm256_load_si256(out + 2),   \
                                                                     _mm256_mul_epi32(p1, s1)));   \
                        _mm256_store_si256(                                                        \
                            out + 3,                                                               \
                            _mm256_add_epi64(_mm256_load_si256(out + 3),                           \
                                             _mm256_mul_epi32(_mm256_srli_epi64(p1, 32),           \
                                                              _mm256_srli_epi64(s1, 32))));        \
                    }                                                                              \
                    q += n;                                                                        \
                }                                                                                  \
            }                                                                                      \
        }

INFERNIX_MXFP4_TALL_FLAT(flat_quads_avxvnni, "avx2,avxvnni", dot4_avxvnni)
INFERNIX_MXFP4_TALL_FLAT(flat_quads_avx512, "avx2,avx512f,avx512vl,avx512vnni", dot4_avx512vl)
INFERNIX_MXFP4_TALL_SCALED(scaled_blocks_avx2, "avx2", dot4_avx2)
INFERNIX_MXFP4_TALL_SCALED(scaled_blocks_avxvnni, "avx2,avxvnni", dot4_avxvnni)
INFERNIX_MXFP4_TALL_SCALED(scaled_blocks_avx512, "avx2,avx512f,avx512vl,avx512vnni", dot4_avx512vl)
#    undef INFERNIX_MXFP4_TALL_FLAT
#    undef INFERNIX_MXFP4_TALL_SCALED

// Few columns block by block. More of them (and eight-bit dot products) by the piece: each column's
// lines are gathered first, then every flat row group runs over all the columns with its blocks'
// scales worked out once.
constexpr int kFlatColumns = 3;

INFERNIX_TARGET("avx2")

void tall_sums_vector(CpuIsa isa, const std::uint8_t* units, const std::uint8_t* refs,
                      const LiveUnits* live, int ncols, int begin, int end, tall::BandSums* sums,
                      tall::Codes& codes) {
    const auto flat_quads    = isa == CpuIsa::kAvxVnni ? flat_quads_avxvnni : flat_quads_avx512;
    const auto scaled_blocks = isa == CpuIsa::kAvx2      ? scaled_blocks_avx2
                               : isa == CpuIsa::kAvxVnni ? scaled_blocks_avxvnni
                                                         : scaled_blocks_avx512;
    for (int c = 0; c < ncols; ++c) { std::memset(sums[c].lane, 0, sizeof(sums[c].lane)); }
    if (ncols < kFlatColumns || isa == CpuIsa::kAvx2) {
        for (int c = 0; c < ncols; ++c) {
            scaled_blocks(units, refs, live[c], begin, end, (1U << tall::kGroups) - 1,
                          reinterpret_cast<__m256i*>(sums[c].lane));
        }
        return;
    }
    for (int piece = begin, stop = 0; piece < end; piece = stop) {
        stop                = std::min(end, (piece / kPiece + 1) * kPiece);
        const int first_run = piece / LiveUnits::kRun, last_run = stop / LiveUnits::kRun;
        int quads[kMaxColumns];
        __m256i bias[kMaxColumns];
        for (int c = 0; c < ncols; ++c) {
            const LiveUnits& x = live[c];
            quads[c]           = 0;
            for (int run = first_run; run < last_run; ++run) {
                quads[c] += x.end[run] - run * LiveUnits::kRunQuads;
            }
            auto* out = reinterpret_cast<__m256i*>(codes.bytes[c]);
            Fetch ahead(units, x, first_run, last_run);
            for (int run = first_run; run < last_run; ++run) {
                const int from = run * LiveUnits::kRunQuads, to = x.end[run];
                for (int q = from; q < to; ++q) {
                    ahead.next();
                    gather_quad(units, x, q, quads[c], out++);
                }
            }
            std::int64_t sum = 0;
            for (int b = piece; b < stop; ++b) { sum += x.sum[b]; }
            bias[c] = _mm256_set1_epi64x(kFlatBias * sum);
        }
        unsigned wide = 0; // the row groups that are not flat here
        for (int g = 0; g < tall::kGroups; ++g) {
            const std::uint8_t* words = units + tall::kScales + 16 * g;
            const __m128i group = _mm_loadu_si128(reinterpret_cast<const __m128i*>(refs + 16 * g));
            FlatScales scales[kPiece];
            __m128i most = _mm_setzero_si128();
            for (int b = piece; b < stop; ++b) {
                const __m128i e = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                    words + static_cast<std::size_t>(b) * tall::kUnitBytes));
                const __m128i s = _mm_subs_epu8(e, group);
                most            = _mm_max_epu8(most, s);
                flat_scales(s, scales[b % kPiece]);
            }
            if (!all_flat(most)) {
                wide |= 1U << g;
                continue;
            }
            for (int c = 0; c < ncols; ++c) {
                const LiveUnits& x = live[c];
                const auto* in     = reinterpret_cast<const __m256i*>(codes.bytes[c]) +
                                     static_cast<std::ptrdiff_t>(g) * quads[c];
                auto* out          = reinterpret_cast<__m256i*>(sums[c].lane) + 4 * g;
                __m256i acc[6]     = {_mm256_setzero_si256(), _mm256_setzero_si256(),
                                      _mm256_setzero_si256(), _mm256_setzero_si256(),
                                      _mm256_setzero_si256(), _mm256_setzero_si256()};
                for (int run = first_run; run < last_run; ++run) {
                    const int from = run * LiveUnits::kRunQuads, to = x.end[run];
                    flat_quads(in, x, from, to, scales, acc);
                    in += to - from;
                }
                for (int half = 0; half < 2; ++half) {
                    __m256i even, odd;
                    digit_rows(acc[half], acc[2 + half], acc[4 + half], bias[c], even, odd);
                    out[2 * half]     = _mm256_add_epi64(out[2 * half], even);
                    out[2 * half + 1] = _mm256_add_epi64(out[2 * half + 1], odd);
                }
            }
        }
        for (int c = 0; wide != 0 && c < ncols; ++c) {
            scaled_blocks(units, refs, live[c], piece, stop, wide,
                          reinterpret_cast<__m256i*>(sums[c].lane));
        }
    }
}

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

void pack_live(CpuIsa isa, const A16CpuBlock* h, int begin, int end, LiveUnits& out) {
    if (begin < 0 || end < begin || end > LiveUnits::kBlocks || begin % LiveUnits::kRun != 0 ||
        end % LiveUnits::kRun != 0) {
        throw std::invalid_argument("offloaded_moe: invalid MXFP4 live-unit range");
    }
#if defined(INFERNIX_CPU_X86)
    if (isa != CpuIsa::kScalar) {
        pack_live_avx2(h, begin, end, out);
        return;
    }
#endif
    (void)isa;
    for (int run = begin / LiveUnits::kRun; run < end / LiveUnits::kRun; ++run) {
        int n = run * LiveUnits::kRunQuads;
        for (int b = run * LiveUnits::kRun; b < (run + 1) * LiveUnits::kRun; ++b) {
            int at     = 0;
            out.sum[b] = 0;
            for (int k = 0; k < 32; ++k) {
                const std::int32_t x = a16_cpu_x(h[2 * b + k / 16], k % 16);
                if (x == 0) { continue; }
                const int q = n + at / 4, place = at % 4;
                if (place == 0) {
                    out.block[q] = static_cast<std::uint8_t>(b);
                    for (auto& digits : out.digit) { digits[q] = 0; }
                }
                for (int rest = place; rest < 4; ++rest) {
                    out.unit[q][rest] = static_cast<std::uint8_t>(k);
                }
                // The bytes of X + 0x808080, each less 128.
                const std::uint32_t bytes = (static_cast<std::uint32_t>(x) + 0x808080U) ^ 0x808080U;
                for (int d = 0; d < 3; ++d) {
                    out.digit[d][q] =
                        static_cast<std::int32_t>(static_cast<std::uint32_t>(out.digit[d][q]) |
                                                  (bytes >> (8 * d) & 0xFFU) << (8 * place));
                }
                out.sum[b] += x;
                ++at;
            }
            n += (at + 3) / 4;
        }
        out.end[run] = static_cast<std::uint16_t>(n);
    }
}

void band_sums(CpuIsa isa, const ExpertShape& shape, const std::uint8_t* record,
               const std::uint8_t* refs, const LiveUnits* live, int ncols, int band, int begin,
               int end, BandSums* sums, Codes& codes) {
    if (ncols < 1 || ncols > kMaxColumns || begin < 0 || end < begin || end > LiveUnits::kBlocks ||
        begin % LiveUnits::kRun != 0 || end % LiveUnits::kRun != 0) {
        throw std::invalid_argument("offloaded_moe: invalid MXFP4 band range");
    }
    const std::uint8_t* units = tall_band(shape, record, band);
    refs += static_cast<std::size_t>(band) * kRows;
#if defined(INFERNIX_CPU_X86)
    if (isa != CpuIsa::kScalar) {
        tall_sums_vector(isa, units, refs, live, ncols, begin, end, sums, codes);
        return;
    }
#endif
    (void)isa;
    (void)codes;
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

void mxfp4_up_quads(CpuIsa isa, const A16CpuBlock* x, UpQuads& out) {
#if defined(INFERNIX_CPU_X86)
    if (isa != CpuIsa::kScalar) {
        up_quads_avx2(x, out);
        return;
    }
#endif
    (void)isa;
    constexpr std::uint32_t kTops = 0x80808080U;
    std::uint32_t digit[UpQuads::kQuads][3];
    std::uint8_t kind[UpQuads::kQuads]; // 0: no top digit, 1: all three, 2: no low one, 3: all zero
    int counts[4]    = {};
    std::int64_t low = 0, mid = 0, high = 0; // the limbs' sums
    const auto bytes = [](std::uint32_t w) {
        return ((w & 0x00FF00FFU) + (w >> 8 & 0x00FF00FFU)) * 0x00010001U >> 16;
    };
    for (int q = 0; q < UpQuads::kQuads; ++q) {
        const A16CpuBlock& block = x[q / 4];
        std::uint32_t l, m, h;
        std::memcpy(&l, block.lo + 4 * (q % 4), 4);
        std::memcpy(&m, block.mid + 4 * (q % 4), 4);
        std::memcpy(&h, block.hi + 4 * (q % 4), 4);
        low += bytes(l);
        mid += bytes(m);
        high += static_cast<std::int64_t>(bytes(h ^ kTops)) - 4 * 128;
        // Four bytes at a time: one of 128 or more is, as a signed byte, itself less 256, and
        // carries one into the next limb.
        const std::uint32_t carry = (l & kTops) >> 7, second = ((m & ~kTops) + carry) ^ (m & kTops);
        const std::uint32_t next  = ((second | (m & ~second)) & kTops) >> 7,
                            third = ((h & ~kTops) + next) ^ (h & kTops);
        digit[q][0] = l, digit[q][1] = second, digit[q][2] = third;
        kind[q] = static_cast<std::uint8_t>((l | second | third) == 0 ? 3
                                            : third == 0              ? 0
                                            : l == 0                  ? 2
                                                                      : 1);
        ++counts[kind[q]];
    }
    int place[4] = {0, counts[0], counts[0] + counts[1], 0};
    out.top      = place[1];
    out.low      = place[2];
    out.count    = place[2] + counts[2];
    out.sum      = low + 256 * mid + 65536 * high;
    for (int q = 0; q < UpQuads::kQuads; ++q) {
        if (kind[q] == 3) { continue; }
        const int i = place[kind[q]]++;
        out.at[i]   = static_cast<std::uint32_t>(64 * q);
        for (int d = 0; d < 3; ++d) { out.digit[d][i] = static_cast<std::int32_t>(digit[q][d]); }
    }
}

namespace {

// Rows [16 rg_begin, 16 rg_end) of one MXFP4 matrix (`matrix`: its row group 0; `blocks` = K / 32
// units a row group) against `ncols` columns: put(rg, col, u) receives the 16 BF16 outputs of row
// group rg. Rows whose live words span at most kInt64Spread binades sum in int64 on the vector
// ISAs, wider ones in int128. With `quads` (the columns' own) and the eight-bit dot products, a
// flat row group's weights are unpacked once for all of several columns.
template <class Put>
void rows_bf16(CpuIsa isa, const std::uint8_t* matrix, int blocks, int rg_begin, int rg_end,
               const A16CpuBlock* const* acts, const std::uint8_t* const* flags,
               const UpQuads* const* quads, const int* emax, int ncols, int prefetch_bytes,
               Put&& put) {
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
        const bool digits =
            quads != nullptr && ncols > 1 && isa != CpuIsa::kAvx2 && 8 * blocks == UpQuads::kQuads;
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
            if (digits && plan.flat) {
                alignas(64) std::uint8_t weights[64 * UpQuads::kQuads];
                flat_weights(units, blocks, plan.e_ref, weights, prefetch_bytes);
                for (int c = 0; c < ncols; ++c) {
                    alignas(32) std::int64_t sums[16];
                    if (emax[c] == canon::kA16NonFinite) {
                        std::fill_n(u[0], 16, std::uint16_t{0x7FC0U});
                    } else {
                        isa == CpuIsa::kAvxVnni ? quad_sums_avxvnni(weights, *quads[c], sums)
                                                : quad_sums_avx512(weights, *quads[c], sums);
                        round_rows(sums, plan.e_ref, emax[c], u[0]);
                    }
                    put(rg, c, u[0]);
                }
                continue;
            }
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
    (void)quads;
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

void mxfp4_up(CpuIsa isa, const ExpertShape& shape, const std::uint8_t* record,
              const A16CpuBlock* const* x, const std::uint8_t* const* x_flags,
              const UpQuads* const* x_quads, const int* x_emax, int ncols, int rg_begin, int rg_end,
              const std::uint16_t* relu2, std::uint16_t* const* h, int prefetch_bytes,
              const CpuExpertTerms* terms) {
    if (rg_end > shape.intermediate / 16) { throw std::invalid_argument("offloaded_moe: MXFP4 up rows beyond I"); }
    rows_bf16(isa, record, shape.hidden / 32, rg_begin, rg_end, x, x_flags, x_quads, x_emax, ncols,
              prefetch_bytes, [&](int rg, int c, const std::uint16_t* u) {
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
    rows_bf16(isa, record + mxfp4_up_bytes(shape), shape.intermediate / 32, rg_begin, rg_end, h,
              h_flags, nullptr, h_emax, ncols, prefetch_bytes,
              [&](int rg, int c, const std::uint16_t* u) { std::copy_n(u, 16, y[c] + 16 * rg); });
}

} // namespace infernix::ops::offloaded_moe
