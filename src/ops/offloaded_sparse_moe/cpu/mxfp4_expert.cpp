#include "ops/offloaded_sparse_moe/cpu/mxfp4_expert.h"

#include "ops/mxfp4/mxfp4_exact.h"
#include "ops/offloaded_sparse_moe/cpu/x86_mad.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <stdexcept>

namespace infernix::ops::offloaded_moe {
namespace {

// A row's int64 sums hold its live scale words' spread up to this: |P_b| < 2^30 and at most kMaxBlocks blocks, so
// sum |P_b| 2^26 < 2^63 (mxfp4_exact.h; tools/artifact/codecs/mxfp4_expert.py MXFP4_INT64_ROW_SPREAD).
constexpr int kInt64Spread = 26;
static_assert(mxfp4::kMaxBlocks * (std::int64_t{1} << 30) <= (std::int64_t{1} << (63 - kInt64Spread)));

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
    int lo[16], hi[16];
    std::fill(lo, lo + 16, 255);
    std::fill(hi, hi + 16, 0);
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* s = units + static_cast<std::size_t>(b) * kMxfp4UnitBytes + 256;
        for (int r = 0; r < 16; ++r) {
            lo[r] = std::min<int>(lo[r], s[r]);
            hi[r] = std::max<int>(hi[r], s[r]);
        }
    }
    RowPlan plan{};
    for (int r = 0; r < 16; ++r) {
        plan.e_ref[r] = static_cast<std::uint8_t>(lo[r]);
        if (hi[r] - lo[r] <= kInt64Spread) { continue; }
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

exact::I128 from_int64(std::int64_t v) {
    exact::I128 r;
    r.lo = static_cast<std::uint64_t>(v);
    r.hi = v < 0 ? -1 : 0;
    return r;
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

// One row group's int64 sums against N columns (out[r * N + c]), lane i of a 256-bit vector being row i (low nibbles,
// rows 0-7) or row 8 + i (high nibbles). Per unit, each of its two 16-element halves takes its encoded block's form
// (forms[2 b + half], the call's AND of the columns' narrow flags): two dot products a quad and the block's shift for a
// narrow block (line 0), else three (line 1); P_b is their sum, exact in wrapping int32 (|P_b| < 2^30). P_b times
// 2^(e_b - e_ref), with e_b - e_ref saturated to [0, kInt64Spread] (a block outside that range is dead, P_b = 0), goes
// into the rows' int64 sums (even rows: lanes 0, 2, ...; odd rows: lanes 1, 3, ...). Rows the plan marks wide get
// wrong values here, which the caller replaces.
#define INFERNIX_MXFP4_RG_SUMS(NAME, TARGET, DOT)                                                                     \
    template <int N>                                                                                                  \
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
                if (forms[ab] != 0) {                                                                                 \
                    __m256i l0[N], m0[N], l1[N], m1[N];                                                               \
                    for (int c = 0; c < N; ++c) { l0[c] = m0[c] = l1[c] = m1[c] = _mm256_setzero_si256(); }           \
                    for (int q = 0; q < 4; ++q) {                                                                     \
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
                    for (int q = 0; q < 4; ++q) {                                                                     \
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
            alignas(32) std::int64_t e0[4], o0[4], e1[4], o1[4];                                                      \
            _mm256_store_si256(reinterpret_cast<__m256i*>(e0), even0[c]);                                             \
            _mm256_store_si256(reinterpret_cast<__m256i*>(o0), odd0[c]);                                              \
            _mm256_store_si256(reinterpret_cast<__m256i*>(e1), even1[c]);                                             \
            _mm256_store_si256(reinterpret_cast<__m256i*>(o1), odd1[c]);                                              \
            for (int i = 0; i < 4; ++i) {                                                                             \
                out[(2 * i) * N + c]         = e0[i];                                                                 \
                out[(2 * i + 1) * N + c]     = o0[i];                                                                 \
                out[(8 + 2 * i) * N + c]     = e1[i];                                                                 \
                out[(8 + 2 * i + 1) * N + c] = o1[i];                                                                 \
            }                                                                                                         \
        }                                                                                                             \
    }

INFERNIX_MXFP4_RG_SUMS(rg_sums_avx2, "avx2", dot4_avx2)
INFERNIX_MXFP4_RG_SUMS(rg_sums_avxvnni, "avx2,avxvnni", dot4_avxvnni)
INFERNIX_MXFP4_RG_SUMS(rg_sums_avx512, "avx2,avx512f,avx512vl,avx512vnni", dot4_avx512vl)
#undef INFERNIX_MXFP4_RG_SUMS

// One row group's int64 sums against `n` (1 or 2) columns on `isa`.
void rg_sums_vector(CpuIsa isa, int n, const std::uint8_t* units, int blocks, const std::uint8_t* e_ref,
                    const A16CpuBlock* const* acts, const std::uint8_t* forms, std::int64_t* out, int prefetch_bytes) {
    switch (isa) {
    case CpuIsa::kAvx2:
        n == 1 ? rg_sums_avx2<1>(units, blocks, e_ref, acts, forms, out, prefetch_bytes)
               : rg_sums_avx2<2>(units, blocks, e_ref, acts, forms, out, prefetch_bytes);
        return;
    case CpuIsa::kAvxVnni:
        n == 1 ? rg_sums_avxvnni<1>(units, blocks, e_ref, acts, forms, out, prefetch_bytes)
               : rg_sums_avxvnni<2>(units, blocks, e_ref, acts, forms, out, prefetch_bytes);
        return;
    default:
        n == 1 ? rg_sums_avx512<1>(units, blocks, e_ref, acts, forms, out, prefetch_bytes)
               : rg_sums_avx512<2>(units, blocks, e_ref, acts, forms, out, prefetch_bytes);
        return;
    }
}

#endif // INFERNIX_CPU_X86

} // namespace

void mxfp4_row_sums(CpuIsa isa, const std::uint8_t* matrix, int blocks, int rg_begin, int rg_end,
                    const A16CpuBlock* const* acts, const std::uint8_t* const* narrow, int ncols, exact::I128* r,
                    int* e_ref, int prefetch_bytes) {
    if (ncols < 1 || ncols > kMaxColumns) { throw std::invalid_argument("offloaded_moe: MXFP4 ncols must be in [1, 8]"); }
    if (blocks < 1 || blocks > mxfp4::kMaxBlocks || rg_begin < 0 || rg_end < rg_begin) {
        throw std::invalid_argument("offloaded_moe: MXFP4 rows of at most 4,096 elements, whole row groups");
    }
    if (!cpu_isa_supported(isa)) { throw std::invalid_argument("offloaded_moe: unsupported CPU ISA"); }
    std::uint8_t forms[2 * mxfp4::kMaxBlocks];
    std::memcpy(forms, narrow[0], static_cast<std::size_t>(2 * blocks));
    for (int c = 1; c < ncols; ++c) {
        for (int b = 0; b < 2 * blocks; ++b) { forms[b] &= narrow[c][b]; }
    }
    for (int rg = rg_begin; rg < rg_end; ++rg) {
        const std::uint8_t* units = matrix + static_cast<std::size_t>(rg) * blocks * kMxfp4UnitBytes;
        const RowPlan plan        = row_plan(units, blocks);
        exact::I128* group        = r + static_cast<std::size_t>(rg - rg_begin) * 16 * ncols;
        for (int row = 0; row < 16; ++row) { e_ref[(rg - rg_begin) * 16 + row] = plan.e_ref[row]; }
#if defined(INFERNIX_CPU_X86)
        if (isa != CpuIsa::kScalar) {
            for (int c0 = 0; c0 < ncols; c0 += 2) {
                const int n = std::min(2, ncols - c0);
                std::int64_t sums[16 * 2];
                rg_sums_vector(isa, n, units, blocks, plan.e_ref, acts + c0, forms, sums, prefetch_bytes);
                for (int row = 0; row < 16; ++row) {
                    for (int c = 0; c < n; ++c) { group[row * ncols + c0 + c] = from_int64(sums[row * n + c]); }
                }
            }
            if (plan.any_wide) {
                for (int row = 0; row < 16; ++row) {
                    if (!plan.wide[row]) { continue; }
                    for (int c = 0; c < ncols; ++c) {
                        group[row * ncols + c] = row_sum_scalar(units, blocks, row, plan.e_ref[row], acts[c]);
                    }
                }
            }
            continue;
        }
#endif
        (void)prefetch_bytes;
        for (int row = 0; row < 16; ++row) {
            for (int c = 0; c < ncols; ++c) {
                group[row * ncols + c] = row_sum_scalar(units, blocks, row, plan.e_ref[row], acts[c]);
            }
        }
    }
}

void mxfp8_round(const std::uint16_t* v, int n, std::uint16_t* out) {
    for (int g = 0; g < n; g += 32) {
        unsigned peak = 0;
        for (int k = g; k < g + 32; ++k) { peak = std::max(peak, v[k] & 0x7FFFU); }
        if (peak >= 0x7F80U) {
            std::copy_n(v + g, 32, out + g);
            continue;
        }
        // 448 = 1.75 * 2^8: the scale's exponent word. Word zero flushes the group.
        const int e = static_cast<int>(peak >> 7) - 8 + ((peak & 127U) > 96);
        for (int k = g; k < g + 32; ++k) {
            const unsigned sign = v[k] & 0x8000U, a = v[k] & 0x7FFFU;
            if (e <= 0) {
                out[k] = static_cast<std::uint16_t>(sign);
                continue;
            }
            // E4M3 keeps 4 significant bits down to 2^-6 of the scale. Adding 1.5 * 2^52 quanta rounds to a quantum.
            const int field = std::max({static_cast<int>(a >> 7), e - 6, 1});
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
              const std::uint8_t* const* x_narrow, const int* x_emax, int ncols, int rg_begin, int rg_end,
              const std::uint16_t* relu2, std::uint16_t* const* h, int prefetch_bytes) {
    if (rg_end > shape.intermediate / 16) { throw std::invalid_argument("offloaded_moe: MXFP4 up rows beyond I"); }
    exact::I128 r[16 * kMaxColumns];
    int e[16];
    for (int rg = rg_begin; rg < rg_end; ++rg) {
        mxfp4_row_sums(isa, record, shape.hidden / 32, rg, rg + 1, x, x_narrow, ncols, r, e, prefetch_bytes);
        for (int row = 0; row < 16; ++row) {
            for (int c = 0; c < ncols; ++c) {
                const std::uint16_t u = mxfp4::output_bf16(r[row * ncols + c], e[row], x_emax[c]);
                h[c][16 * rg + row]   = relu2[u];
            }
        }
    }
}

void mxfp4_down(CpuIsa isa, const ExpertShape& shape, const std::uint8_t* record, const A16CpuBlock* const* h,
                const std::uint8_t* const* h_narrow, const int* h_emax, int ncols, int rg_begin, int rg_end,
                std::uint16_t* const* y, int prefetch_bytes) {
    if (rg_end > shape.hidden / 16) { throw std::invalid_argument("offloaded_moe: MXFP4 down rows beyond H"); }
    exact::I128 r[16 * kMaxColumns];
    int e[16];
    const std::uint8_t* down = record + mxfp4_up_bytes(shape);
    for (int rg = rg_begin; rg < rg_end; ++rg) {
        mxfp4_row_sums(isa, down, shape.intermediate / 32, rg, rg + 1, h, h_narrow, ncols, r, e, prefetch_bytes);
        for (int row = 0; row < 16; ++row) {
            for (int c = 0; c < ncols; ++c) { y[c][16 * rg + row] = mxfp4::output_bf16(r[row * ncols + c], e[row], h_emax[c]); }
        }
    }
}

} // namespace infernix::ops::offloaded_moe
