#include "ops/offloaded_sparse_moe/cpu/w4a16_expert.h"

#include "ops/offloaded_sparse_moe/csf_record.h"

#include <array>
#include <bit>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#    include <immintrin.h>
#    include "ops/offloaded_sparse_moe/cpu/csf_scales.h"
#    define INFERNIX_MOE_X86 1
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#    define INFERNIX_TARGET(x)
#else
#    define INFERNIX_TARGET(x) __attribute__((target(x)))
#endif

namespace infernix::ops::offloaded_moe {
namespace {

// The biased codes' offset: an unsigned byte times a signed high limb counts 12 x the limb too many.
constexpr std::int32_t kBias = 12;

// Code nibble of row r (0..15) at k (0..15) inside one 144-byte unit (design §6.2).
inline unsigned unit_code(const std::uint8_t* unit, int r, int k) {
    const std::uint8_t byte = unit[32 * (k / 4) + 4 * (r % 8) + k % 4];
    return r < 8 ? (byte & 15U) : (byte >> 4);
}

// The reference: every block from its canonical X, whatever its form.
void row_sums_scalar(const Rg16Matrix& m, int rg_begin, int rg_end, const A16CpuBlock* const* acts, int ncols,
                     std::int64_t* out) {
    csf::GroupScales g;
    for (int rg = rg_begin; rg < rg_end; ++rg) {
        csf::group_scales(m, rg, g);
        for (int c = 0; c < ncols; ++c) {
            std::int64_t s[16] = {};
            for (int b = 0; b < m.blocks; ++b) {
                const std::uint8_t* unit = g.units + static_cast<std::size_t>(b) * g.pitch;
                const A16CpuBlock& a     = acts[c][b];
                for (int r = 0; r < 16; ++r) {
                    std::int32_t p = 0; // |P| < 2^31 (design §16.2.1)
                    for (int k = 0; k < 16; ++k) { p += canon::e2m1_x2(unit_code(unit, r, k)) * a16_cpu_x(a, k); }
                    s[r] += static_cast<std::int64_t>(p) * canon::e4m3_scaled(g.scales[b][r]);
                }
            }
            for (int r = 0; r < 16; ++r) { out[(static_cast<std::size_t>(rg - rg_begin) * 16 + r) * ncols + c] = s[r]; }
        }
    }
}

#if defined(INFERNIX_MOE_X86)

// Software prefetch `distance` bytes ahead along the unit stream (design §10.3, §14.2).
inline void prefetch_unit(const std::uint8_t* unit, int distance) {
    if (distance > 0) {
        const char* p = reinterpret_cast<const char*>(unit) + distance;
        _mm_prefetch(p, _MM_HINT_T0);
        _mm_prefetch(p + 64, _MM_HINT_T0);
        _mm_prefetch(p + 128, _MM_HINT_T0);
    }
}

// Code -> doubled E2M1 value as a signed byte (for unsigned activation bytes), and biased by +12 as
// an unsigned byte (for the signed high limbs).
constexpr std::array<std::int8_t, 16> kSignedCodes = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
constexpr std::array<std::int8_t, 16> kBiasedCodes = {12, 13, 14, 15, 16, 18, 20, 24,
                                                      12, 11, 10, 9,  8,  6,  4,  0};

template <class T>
inline std::int32_t quad_word(const T (&bytes)[16], int q) {
    std::int32_t w;
    std::memcpy(&w, &bytes[4 * q], 4);
    return w;
}

// The form a call takes block by block: forms[b] = 1 where every one of its columns' block b is narrow (two dot
// products a quad, from line 0), else 0 (three, from line 1). The AND of the columns' narrow flags: contiguous bytes,
// a few vector instructions a call, and no block line read for it.
void block_forms(const std::uint8_t* const* narrow, int ncols, int blocks, std::uint8_t* forms) {
    std::memcpy(forms, narrow[0], static_cast<std::size_t>(blocks));
    for (int c = 1; c < ncols; ++c) {
        const std::uint8_t* f = narrow[c];
        for (int b = 0; b < blocks; ++b) { forms[b] &= f[b]; }
    }
}

// Scale sources of a row group's kernels: kRawScales (expanded units: each unit's scale bytes) and kInlineScales (a
// compressed group, its units' scales decoded in the walk) convert the multipliers in the walk; kRawMultipliers /
// kCsfMultipliers (an expanded or compressed group) read the multipliers the caller converted into `pre` once for
// the call's column groups.
constexpr int kRawScales = 0, kInlineScales = 1, kRawMultipliers = 2, kCsfMultipliers = 3;
constexpr bool compressed_pitch(int s) { return s == kInlineScales || s == kCsfMultipliers; }

// ----------------------------------------------------------------------------------- AVX-512

INFERNIX_TARGET("avx512f,avx512bw,avx512vnni")
inline __m512i scales16_avx512(__m128i s) {
    const __m512i w    = _mm512_cvtepu8_epi32(s);
    const __m512i m    = _mm512_and_si512(w, _mm512_set1_epi32(7));
    const __m512i e    = _mm512_and_si512(_mm512_srli_epi32(w, 3), _mm512_set1_epi32(15));
    const __m512i norm = _mm512_sllv_epi32(_mm512_or_si512(m, _mm512_set1_epi32(8)),
                                           _mm512_sub_epi32(e, _mm512_set1_epi32(1)));
    const __mmask16 sub = _mm512_cmpeq_epi32_mask(e, _mm512_setzero_si512());
    return _mm512_mask_blend_epi32(sub, norm, m);
}

// Lane r of the 16-lane vectors is row r of the unit (rows 0-7: low nibbles of the first 256 bits, rows 8-15: high
// nibbles moved into the second 256 bits). Per block and column, a wide block (line 1): lo and mid bytes (unsigned)
// times signed codes, hi bytes (signed) times biased codes, P = lo + 256 mid + 65536 hi; a narrow block (every
// column's, line 0): nlo times signed codes, nmid times biased codes, P = (nlo + 256 nmid) << shift. Both in wrapping
// int32 (exact: |P| < 2^31), then P * Sw into int64 per row. One pass to six columns (3N block
// accumulators and 2N row sums in the 32 registers); seven or more run as two column groups (rg16_row_sums_a16).
// forms[b]: the call's form of block b (block_forms).
template <int N, int S>
INFERNIX_TARGET("avx512f,avx512bw,avx512vnni")
void rg_sums_avx512(const csf::Group& g, int blocks, const A16CpuBlock* const* acts, const std::uint8_t* forms, std::int64_t* out,
                    int prefetch_bytes, const __m512i* pre = nullptr) {
    const __m512i lut_s = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kSignedCodes.data())));
    const __m512i lut_b = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kBiasedCodes.data())));
    const __m512i low4  = _mm512_set1_epi8(0x0F);
    constexpr std::size_t kPitch = compressed_pitch(S) ? csf::kBodyBytes : kUnitBytes;
    __m128i bases                = _mm_setzero_si128();
    if constexpr (S == kInlineScales) { bases = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g.bases)); }
    const std::uint8_t* escape = g.escapes;
    __m512i even[N], odd[N];
    for (int c = 0; c < N; ++c) { even[c] = odd[c] = _mm512_setzero_si512(); }
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* unit = g.units + static_cast<std::size_t>(b) * kPitch;
        prefetch_unit(unit, prefetch_bytes);
        __m512i p[N];
        if (forms[b] != 0) {
            __m512i plo[N], phi[N];
            for (int c = 0; c < N; ++c) { plo[c] = phi[c] = _mm512_setzero_si512(); }
            for (int q = 0; q < 4; ++q) {
                __m512i v = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(unit + 32 * q)));
                v         = _mm512_and_si512(_mm512_mask_srli_epi16(v, 0xFFFF0000U, v, 4), low4);
                const __m512i ws = _mm512_shuffle_epi8(lut_s, v);
                const __m512i wb = _mm512_shuffle_epi8(lut_b, v);
                for (int c = 0; c < N; ++c) {
                    const A16CpuBlock& a = acts[c][b];
                    plo[c] = _mm512_dpbusd_epi32(plo[c], _mm512_set1_epi32(quad_word(a.nlo, q)), ws);
                    phi[c] = _mm512_dpbusd_epi32(phi[c], wb, _mm512_set1_epi32(quad_word(a.nmid, q)));
                }
            }
            for (int c = 0; c < N; ++c) {
                const A16CpuBlock& a = acts[c][b];
                const __m512i hi     = _mm512_sub_epi32(phi[c], _mm512_set1_epi32(a.narrow_bias));
                p[c] = _mm512_sllv_epi32(_mm512_add_epi32(plo[c], _mm512_slli_epi32(hi, 8)), _mm512_set1_epi32(a.shift));
            }
        } else {
            __m512i plo[N], pmid[N], phi[N];
            for (int c = 0; c < N; ++c) { plo[c] = pmid[c] = phi[c] = _mm512_setzero_si512(); }
            for (int q = 0; q < 4; ++q) {
                __m512i v = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(unit + 32 * q)));
                v         = _mm512_and_si512(_mm512_mask_srli_epi16(v, 0xFFFF0000U, v, 4), low4);
                const __m512i ws = _mm512_shuffle_epi8(lut_s, v);
                const __m512i wb = _mm512_shuffle_epi8(lut_b, v);
                for (int c = 0; c < N; ++c) {
                    const A16CpuBlock& a = acts[c][b];
                    plo[c]  = _mm512_dpbusd_epi32(plo[c], _mm512_set1_epi32(quad_word(a.lo, q)), ws);
                    pmid[c] = _mm512_dpbusd_epi32(pmid[c], _mm512_set1_epi32(quad_word(a.mid, q)), ws);
                    phi[c]  = _mm512_dpbusd_epi32(phi[c], wb, _mm512_set1_epi32(quad_word(a.hi, q)));
                }
            }
            for (int c = 0; c < N; ++c) {
                const A16CpuBlock& a = acts[c][b];
                const __m512i hi     = _mm512_sub_epi32(phi[c], _mm512_set1_epi32(a.wide_bias));
                p[c] = _mm512_add_epi32(_mm512_add_epi32(plo[c], _mm512_slli_epi32(pmid[c], 8)), _mm512_slli_epi32(hi, 16));
            }
        }
        __m512i sw;
        if constexpr (S == kInlineScales) {
            const csf::UnitScales u = csf::unit_scales_sse(unit, bases, escape);
            escape += u.escapes;
            sw = scales16_avx512(u.scales);
        } else if constexpr (S == kRawScales) {
            sw = scales16_avx512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(unit + 128)));
        } else {
            sw = pre[b];
        }
        const __m512i sw_odd = _mm512_srli_epi64(sw, 32);
        for (int c = 0; c < N; ++c) {
            even[c] = _mm512_add_epi64(even[c], _mm512_mul_epi32(p[c], sw));
            odd[c]  = _mm512_add_epi64(odd[c], _mm512_mul_epi32(_mm512_srli_epi64(p[c], 32), sw_odd));
        }
    }
    for (int c = 0; c < N; ++c) {
        alignas(64) std::int64_t e[8], o[8];
        _mm512_store_si512(reinterpret_cast<__m512i*>(e), even[c]);
        _mm512_store_si512(reinterpret_cast<__m512i*>(o), odd[c]);
        for (int i = 0; i < 8; ++i) {
            out[(2 * i) * N + c]     = e[i];
            out[(2 * i + 1) * N + c] = o[i];
        }
    }
}

// A row group's 16-lane multipliers (unit b's at out[b]) for the AVX-512 column groups.
INFERNIX_TARGET("avx512f,avx512bw,avx512vnni,popcnt")
void group_multipliers_avx512(const csf::Group& g, int blocks, __m512i* out) {
    if (g.bases == nullptr) {
        for (int b = 0; b < blocks; ++b) {
            out[b] = scales16_avx512(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(g.units + static_cast<std::size_t>(b) * kUnitBytes + 128)));
        }
        return;
    }
    const __m128i bases        = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g.bases));
    const std::uint8_t* escape = g.escapes;
    for (int b = 0; b < blocks; ++b) {
        const csf::UnitScales u = csf::unit_scales_sse(g.units + static_cast<std::size_t>(b) * csf::kBodyBytes, bases, escape);
        out[b]                  = scales16_avx512(u.scales);
        escape += u.escapes;
    }
}

// ----------------------------------------------------------------------------------- AVX2 / AVX-VNNI

// The multipliers of rows 0..7 of `s` (lanes 0..7: the low 8 bytes): the two-pass kernel's one half a pass.
INFERNIX_TARGET("avx2")
inline __m256i scales8_avx2(__m128i s) {
    const __m256i w    = _mm256_cvtepu8_epi32(s);
    const __m256i m    = _mm256_and_si256(w, _mm256_set1_epi32(7));
    const __m256i e    = _mm256_and_si256(_mm256_srli_epi32(w, 3), _mm256_set1_epi32(15));
    const __m256i norm = _mm256_sllv_epi32(_mm256_or_si256(m, _mm256_set1_epi32(8)),
                                           _mm256_sub_epi32(e, _mm256_set1_epi32(1)));
    const __m256i sub  = _mm256_cmpeq_epi32(e, _mm256_setzero_si256());
    return _mm256_blendv_epi8(norm, m, sub);
}

// The 16 rows' multipliers of a unit's scale bytes `s` (canon::e4m3_scaled; rows 0-7 in lo, 8-15 in hi): the mantissa
// (8 | m, or m for a subnormal code) and the exponent step (e - 1, or 0) formed on the 16 bytes at once, then a
// widening and a variable shift per half: ~15 instructions a unit against ~20 for two eight-lane conversions.
INFERNIX_TARGET("avx2")
inline void scales16_avx2(__m128i s, __m256i& lo, __m256i& hi) {
    const __m128i m    = _mm_and_si128(s, _mm_set1_epi8(7));
    const __m128i e    = _mm_and_si128(_mm_srli_epi16(s, 3), _mm_set1_epi8(15));
    const __m128i mant = _mm_or_si128(m, _mm_andnot_si128(_mm_cmpeq_epi8(e, _mm_setzero_si128()), _mm_set1_epi8(8)));
    const __m128i step = _mm_subs_epu8(e, _mm_set1_epi8(1));
    lo = _mm256_sllv_epi32(_mm256_cvtepu8_epi32(mant), _mm256_cvtepu8_epi32(step));
    hi = _mm256_sllv_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(mant, 8)), _mm256_cvtepu8_epi32(_mm_srli_si128(step, 8)));
}

// acc + sum of four (unsigned byte of u) * (signed byte of s) per lane.
INFERNIX_TARGET("avx2")
inline __m256i dot4_avx2(__m256i acc, __m256i u, __m256i s) {
    const __m256i pairs = _mm256_maddubs_epi16(u, s); // |pair| <= 2 * 255 * 12 or 2 * 24 * 128: no saturation
    return _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
}

INFERNIX_TARGET("avx2,avxvnni")
inline __m256i dot4_avxvnni(__m256i acc, __m256i u, __m256i s) {
    return _mm256_dpbusd_avx_epi32(acc, u, s);
}

// One half's block sums P (rows 8h..8h+7 of block b, `idx` the half's code nibbles of quad q): the narrow form's two
// dot products a quad and its shift when every column's block has one (line 0), else the wide form's three (line 1). Used inside the
// kernels below, whose target attributes the DOT argument (dot4_avx2 or dot4_avxvnni) matches.
#define INFERNIX_A16_HALF_SUMS(DOT, FORM, P, LOAD_IDX)                                                                \
    if ((FORM) != 0) {                                                                                                \
        __m256i plo_[N], phi_[N];                                                                                     \
        for (int c = 0; c < N; ++c) { plo_[c] = phi_[c] = _mm256_setzero_si256(); }                                   \
        for (int q = 0; q < 4; ++q) {                                                                                 \
            const __m256i idx = LOAD_IDX(q);                                                                          \
            const __m256i ws  = _mm256_shuffle_epi8(lut_s, idx);                                                      \
            const __m256i wb  = _mm256_shuffle_epi8(lut_b, idx);                                                      \
            for (int c = 0; c < N; ++c) {                                                                             \
                const A16CpuBlock& a = acts[c][b];                                                                    \
                plo_[c] = DOT(plo_[c], _mm256_set1_epi32(quad_word(a.nlo, q)), ws);                                   \
                phi_[c] = DOT(phi_[c], wb, _mm256_set1_epi32(quad_word(a.nmid, q)));                                  \
            }                                                                                                         \
        }                                                                                                             \
        for (int c = 0; c < N; ++c) {                                                                                 \
            const A16CpuBlock& a = acts[c][b];                                                                        \
            const __m256i hi     = _mm256_sub_epi32(phi_[c], _mm256_set1_epi32(a.narrow_bias));                       \
            P[c] = _mm256_sllv_epi32(_mm256_add_epi32(plo_[c], _mm256_slli_epi32(hi, 8)),                         \
                                     _mm256_set1_epi32(a.shift));                                                     \
        }                                                                                                             \
    } else {                                                                                                          \
        __m256i plo_[N], pmid_[N], phi_[N];                                                                           \
        for (int c = 0; c < N; ++c) { plo_[c] = pmid_[c] = phi_[c] = _mm256_setzero_si256(); }                        \
        for (int q = 0; q < 4; ++q) {                                                                                 \
            const __m256i idx = LOAD_IDX(q);                                                                          \
            const __m256i ws  = _mm256_shuffle_epi8(lut_s, idx);                                                      \
            const __m256i wb  = _mm256_shuffle_epi8(lut_b, idx);                                                      \
            for (int c = 0; c < N; ++c) {                                                                             \
                const A16CpuBlock& a = acts[c][b];                                                                    \
                plo_[c]  = DOT(plo_[c], _mm256_set1_epi32(quad_word(a.lo, q)), ws);                                   \
                pmid_[c] = DOT(pmid_[c], _mm256_set1_epi32(quad_word(a.mid, q)), ws);                                 \
                phi_[c]  = DOT(phi_[c], wb, _mm256_set1_epi32(quad_word(a.hi, q)));                                   \
            }                                                                                                         \
        }                                                                                                             \
        for (int c = 0; c < N; ++c) {                                                                                 \
            const A16CpuBlock& a = acts[c][b];                                                                        \
            const __m256i hi     = _mm256_sub_epi32(phi_[c], _mm256_set1_epi32(a.wide_bias));                         \
            P[c] = _mm256_add_epi32(_mm256_add_epi32(plo_[c], _mm256_slli_epi32(pmid_[c], 8)),                        \
                                    _mm256_slli_epi32(hi, 16));                                                       \
        }                                                                                                             \
    }

// P * Sw into the half's int64 row sums (even rows: lanes 0, 2, ...; odd rows: lanes 1, 3, ...).
#define INFERNIX_A16_ACCUMULATE(P, SW, EVEN, ODD)                                                                     \
    {                                                                                                                 \
        const __m256i sw_odd_ = _mm256_srli_epi64(SW, 32);                                                            \
        for (int c = 0; c < N; ++c) {                                                                                 \
            EVEN[c] = _mm256_add_epi64(EVEN[c], _mm256_mul_epi32(P[c], SW));                                          \
            ODD[c]  = _mm256_add_epi64(ODD[c], _mm256_mul_epi32(_mm256_srli_epi64(P[c], 32), sw_odd_));               \
        }                                                                                                             \
    }

#define INFERNIX_A16_STORE_HALF(H, EVEN, ODD)                                                                         \
    for (int c = 0; c < N; ++c) {                                                                                     \
        alignas(32) std::int64_t e_[4], o_[4];                                                                        \
        _mm256_store_si256(reinterpret_cast<__m256i*>(e_), EVEN[c]);                                                  \
        _mm256_store_si256(reinterpret_cast<__m256i*>(o_), ODD[c]);                                                   \
        for (int i = 0; i < 4; ++i) {                                                                                 \
            out[(8 * (H) + 2 * i) * N + c]     = e_[i];                                                               \
            out[(8 * (H) + 2 * i + 1) * N + c] = o_[i];                                                               \
        }                                                                                                             \
    }

// A quad's code nibbles of half 0 (low nibbles), half 1 (high) or half h, of `unit` (macros, not lambdas: a
// GCC lambda does not take its enclosing function's target attribute).
#define INFERNIX_A16_IDX0(q) _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(unit + 32 * (q))), low4)
#define INFERNIX_A16_IDX1(q) _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(unit + 32 * (q))), 4), low4)
#define INFERNIX_A16_IDXH(q) (h == 0 ? INFERNIX_A16_IDX0(q) : INFERNIX_A16_IDX1(q))

constexpr int kOnePassColumns = 2;

// The single pass over a row group's blocks, both halves at once (rows 8h..8h+7: low nibbles for h = 0, high for
// h = 1), for calls of at most kOnePassColumns columns: decode's CPU-served misses. Its live vectors spill, but the
// two-pass form below (candidates WB-01) decoded slower with the whole CPU team, where these calls wait on memory:
// FP4-Local conv -1.1 %, struct -2.0 %, the 122B plain -4.2 %, MTP -3.8 % (2026-11-05, candidates §58; its
// single-thread bench and prompt calls were faster). One body, two target attributes: AVX-VNNI must not leak into
// the plain AVX2 variant.
#define INFERNIX_AVX2_RG_SUMS_A16_ONE(NAME, DOT)                                                                      \
    void NAME(const csf::Group& g, int blocks, const A16CpuBlock* const* acts, const std::uint8_t* forms, std::int64_t* out, int prefetch_bytes) { \
        const __m256i lut_s = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kSignedCodes.data()))); \
        const __m256i lut_b = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kBiasedCodes.data()))); \
        const __m256i low4  = _mm256_set1_epi8(0x0F);                                                                 \
        constexpr std::size_t kPitch = Csf ? csf::kBodyBytes : kUnitBytes;                                            \
        __m128i bases = _mm_setzero_si128();                                                                          \
        if constexpr (Csf) { bases = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g.bases)); }                    \
        const std::uint8_t* escape = g.escapes;                                                                       \
        __m256i even0[N], odd0[N], even1[N], odd1[N];                                                                 \
        for (int c = 0; c < N; ++c) { even0[c] = odd0[c] = even1[c] = odd1[c] = _mm256_setzero_si256(); }             \
        for (int b = 0; b < blocks; ++b) {                                                                            \
            const std::uint8_t* unit = g.units + static_cast<std::size_t>(b) * kPitch;                                \
            prefetch_unit(unit, prefetch_bytes);                                                                      \
            const std::uint8_t form = forms[b];                                                                       \
            __m256i p0[N], p1[N];                                                                                     \
            INFERNIX_A16_HALF_SUMS(DOT, form, p0, INFERNIX_A16_IDX0)                                                             \
            INFERNIX_A16_HALF_SUMS(DOT, form, p1, INFERNIX_A16_IDX1)                                                             \
            __m128i s16;                                                                                              \
            if constexpr (Csf) {                                                                                      \
                const csf::UnitScales u_ = csf::unit_scales_sse(unit, bases, escape);                                 \
                s16 = u_.scales;                                                                                      \
                escape += u_.escapes;                                                                                 \
            } else {                                                                                                  \
                s16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(unit + 128));                                  \
            }                                                                                                         \
            __m256i sw0, sw1;                                                                                         \
            scales16_avx2(s16, sw0, sw1);                                                                             \
            INFERNIX_A16_ACCUMULATE(p0, sw0, even0, odd0)                                                             \
            INFERNIX_A16_ACCUMULATE(p1, sw1, even1, odd1)                                                             \
        }                                                                                                             \
        INFERNIX_A16_STORE_HALF(0, even0, odd0)                                                                       \
        INFERNIX_A16_STORE_HALF(1, even1, odd1)                                                                       \
    }

template <int N, bool Csf>
INFERNIX_TARGET("avx2")
INFERNIX_AVX2_RG_SUMS_A16_ONE(rg_sums_avx2_one, dot4_avx2)

template <int N, bool Csf>
INFERNIX_TARGET("avx2,avxvnni")
INFERNIX_AVX2_RG_SUMS_A16_ONE(rg_sums_avxvnni_one, dot4_avxvnni)

#undef INFERNIX_AVX2_RG_SUMS_A16_ONE

// One body, two target attributes: AVX-VNNI must not leak into the plain AVX2 variant. Half h holds
// rows 8h..8h+7 (low nibbles for h = 0, high nibbles for h = 1). The halves run as two passes over a
// row group's blocks (its ~23 KB of units stay in L1/L2 for the second, which issues no prefetch): one
// half's block accumulators and row sums are live instead of both halves', which spilled to the stack in
// every instance (candidates WB-01; Basalt #182 removed the same spill). The sums are exact integers, so
// the pass order leaves the bits unchanged. Scales S: kRawScales (expanded units) and kInlineScales (a
// compressed group: the first pass decodes each unit's scales and keeps them, in L1, for the second) convert each
// pass's half (scales8_avx2; converting both in the first pass and keeping the second half's multipliers measured
// slower, 2026-11-09); kRawMultipliers / kCsfMultipliers read the multipliers the caller converted into `pre`
// (unit b's half h at pre[2b + h]): the grouped columns' two calls convert a row group once.
#define INFERNIX_AVX2_RG_SUMS_A16(NAME, DOT)                                                                          \
    void NAME(const csf::Group& g, int blocks, const A16CpuBlock* const* acts, const std::uint8_t* forms, std::int64_t* out, int prefetch_bytes, \
              const __m256i* pre = nullptr) {                                                                         \
        const __m256i lut_s = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kSignedCodes.data()))); \
        const __m256i lut_b = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kBiasedCodes.data()))); \
        const __m256i low4  = _mm256_set1_epi8(0x0F);                                                                 \
        constexpr std::size_t kPitch = compressed_pitch(S) ? csf::kBodyBytes : kUnitBytes;                            \
        __m128i bases = _mm_setzero_si128();                                                                          \
        if constexpr (S == kInlineScales) { bases = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g.bases)); }     \
        const std::uint8_t* escape = g.escapes;                                                                       \
        alignas(16) std::uint8_t decoded[S == kInlineScales ? csf::kMaxChunkUnits : 1][16];                           \
        for (int h = 0; h < 2; ++h) {                                                                                 \
            __m256i even[N], odd[N];                                                                                  \
            for (int c = 0; c < N; ++c) { even[c] = odd[c] = _mm256_setzero_si256(); }                                \
            for (int b = 0; b < blocks; ++b) {                                                                        \
                const std::uint8_t* unit = g.units + static_cast<std::size_t>(b) * kPitch;                            \
                if (h == 0) { prefetch_unit(unit, prefetch_bytes); }                                                  \
                const std::uint8_t form = forms[b];                                                                   \
                __m256i p[N];                                                                                         \
                INFERNIX_A16_HALF_SUMS(DOT, form, p, INFERNIX_A16_IDXH)                                                           \
                __m256i sw;                                                                                           \
                if constexpr (S == kInlineScales) {                                                                   \
                    __m128i s8;                                                                                       \
                    if (h == 0) {                                                                                     \
                        const csf::UnitScales u_ = csf::unit_scales_sse(unit, bases, escape);                         \
                        s8 = u_.scales;                                                                               \
                        escape += u_.escapes;                                                                         \
                        _mm_store_si128(reinterpret_cast<__m128i*>(decoded[b]), s8);                                  \
                    } else {                                                                                          \
                        s8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(decoded[b] + 8));                       \
                    }                                                                                                 \
                    sw = scales8_avx2(s8);                                                                            \
                } else if constexpr (S == kRawScales) {                                                               \
                    sw = scales8_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(unit + 128 + 8 * h)));         \
                } else {                                                                                              \
                    sw = pre[2 * b + h];                                                                              \
                }                                                                                                     \
                INFERNIX_A16_ACCUMULATE(p, sw, even, odd)                                                             \
            }                                                                                                         \
            INFERNIX_A16_STORE_HALF(h, even, odd)                                                                     \
        }                                                                                                             \
    }

template <int N, int S>
INFERNIX_TARGET("avx2")
INFERNIX_AVX2_RG_SUMS_A16(rg_sums_avx2, dot4_avx2)

template <int N, int S>
INFERNIX_TARGET("avx2,avxvnni")
INFERNIX_AVX2_RG_SUMS_A16(rg_sums_avxvnni, dot4_avxvnni)

#undef INFERNIX_AVX2_RG_SUMS_A16
#undef INFERNIX_A16_HALF_SUMS
#undef INFERNIX_A16_ACCUMULATE
#undef INFERNIX_A16_STORE_HALF
#undef INFERNIX_A16_IDX0
#undef INFERNIX_A16_IDX1
#undef INFERNIX_A16_IDXH

// A row group's multipliers (unit b's half h at out[2b + h]), from its units' scale bytes or (compressed) its decoded
// scales: the grouped columns' two calls read them.
INFERNIX_TARGET("avx2,popcnt")
void group_multipliers(const csf::Group& g, int blocks, __m256i* out) {
    if (g.bases == nullptr) {
        for (int b = 0; b < blocks; ++b) {
            scales16_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(g.units + static_cast<std::size_t>(b) * kUnitBytes + 128)),
                          out[2 * b], out[2 * b + 1]);
        }
        return;
    }
    const __m128i bases        = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g.bases));
    const std::uint8_t* escape = g.escapes;
    for (int b = 0; b < blocks; ++b) {
        const csf::UnitScales u = csf::unit_scales_sse(g.units + static_cast<std::size_t>(b) * csf::kBodyBytes, bases, escape);
        scales16_avx2(u.scales, out[2 * b], out[2 * b + 1]);
        escape += u.escapes;
    }
}

// A call's row groups by the per-group kernel (its compressed or raw instance).
template <class Body>
void for_groups(const Rg16Matrix& m, int rg_begin, int rg_end, std::size_t stride, std::int64_t* out, Body&& body) {
    for (int rg = rg_begin; rg < rg_end; ++rg) { body(csf::group(m, rg), out + static_cast<std::size_t>(rg - rg_begin) * stride); }
}

template <int N>
void row_sums_avx512(const Rg16Matrix& m, int rg_begin, int rg_end, const A16CpuBlock* const* acts, const std::uint8_t* forms, std::int64_t* out,
                     int prefetch_bytes) {
    for_groups(m, rg_begin, rg_end, 16 * N, out, [&](const csf::Group& g, std::int64_t* o) {
        if (g.bases != nullptr) { rg_sums_avx512<N, kInlineScales>(g, m.blocks, acts, forms, o, prefetch_bytes); }
        else { rg_sums_avx512<N, kRawScales>(g, m.blocks, acts, forms, o, prefetch_bytes); }
    });
}

#define INFERNIX_A16_GROUPS_ONE(NAME, RG)                                                                             \
    template <int N>                                                                                                  \
    void NAME(const Rg16Matrix& m, int rg_begin, int rg_end, const A16CpuBlock* const* acts, const std::uint8_t* forms, std::int64_t* out,      \
              int prefetch_bytes) {                                                                                   \
        for_groups(m, rg_begin, rg_end, 16 * N, out, [&](const csf::Group& g, std::int64_t* o) {                     \
            if (g.bases != nullptr) { RG<N, true>(g, m.blocks, acts, forms, o, prefetch_bytes); }                            \
            else { RG<N, false>(g, m.blocks, acts, forms, o, prefetch_bytes); }                                              \
        });                                                                                                           \
    }
INFERNIX_A16_GROUPS_ONE(row_sums_avx2_one, rg_sums_avx2_one)
INFERNIX_A16_GROUPS_ONE(row_sums_avxvnni_one, rg_sums_avxvnni_one)
#undef INFERNIX_A16_GROUPS_ONE

#define INFERNIX_A16_GROUPS(NAME, RG)                                                                                 \
    template <int N>                                                                                                  \
    void NAME(const Rg16Matrix& m, int rg_begin, int rg_end, const A16CpuBlock* const* acts, const std::uint8_t* forms, std::int64_t* out,      \
              int prefetch_bytes) {                                                                                   \
        for_groups(m, rg_begin, rg_end, 16 * N, out, [&](const csf::Group& g, std::int64_t* o) {                     \
            if (g.bases != nullptr) { RG<N, kInlineScales>(g, m.blocks, acts, forms, o, prefetch_bytes); }                   \
            else { RG<N, kRawScales>(g, m.blocks, acts, forms, o, prefetch_bytes); }                                         \
        });                                                                                                           \
    }
INFERNIX_A16_GROUPS(row_sums_avx2, rg_sums_avx2)
INFERNIX_A16_GROUPS(row_sums_avxvnni, rg_sums_avxvnni)
#undef INFERNIX_A16_GROUPS

// One column group (3 or 4 columns) of a grouped call over row group g, its multipliers converted ahead into `pre`
// (AVX2 / AVX-VNNI: two 8-lane halves a unit; AVX-512: one 16-lane vector a unit).
void grouped_sums(CpuIsa isa, const csf::Group& g, int blocks, const void* pre, const A16CpuBlock* const* acts,
                  const std::uint8_t* forms, int n, std::int64_t* out, int prefetch_bytes) {
    const bool csf_group = g.bases != nullptr;
    const auto* pre256   = static_cast<const __m256i*>(pre);
    const auto* pre512   = static_cast<const __m512i*>(pre);
#define INFERNIX_GROUP(N)                                                                                             \
    switch (isa) {                                                                                                    \
    case CpuIsa::kAvx512Vnni:                                                                                         \
        if (csf_group) { rg_sums_avx512<N, kCsfMultipliers>(g, blocks, acts, forms, out, prefetch_bytes, pre512); }          \
        else { rg_sums_avx512<N, kRawMultipliers>(g, blocks, acts, forms, out, prefetch_bytes, pre512); }                    \
        return;                                                                                                       \
    case CpuIsa::kAvxVnni:                                                                                            \
        if (csf_group) { rg_sums_avxvnni<N, kCsfMultipliers>(g, blocks, acts, forms, out, prefetch_bytes, pre256); }         \
        else { rg_sums_avxvnni<N, kRawMultipliers>(g, blocks, acts, forms, out, prefetch_bytes, pre256); }                   \
        return;                                                                                                       \
    default:                                                                                                          \
        if (csf_group) { rg_sums_avx2<N, kCsfMultipliers>(g, blocks, acts, forms, out, prefetch_bytes, pre256); }            \
        else { rg_sums_avx2<N, kRawMultipliers>(g, blocks, acts, forms, out, prefetch_bytes, pre256); }                      \
        return;                                                                                                       \
    }
    switch (n) {
    case 3: INFERNIX_GROUP(3)
    case 4: INFERNIX_GROUP(4)
    default: throw std::invalid_argument("offloaded_moe: a column group holds 3 or 4 columns");
    }
#undef INFERNIX_GROUP
}

#define INFERNIX_MOE_DISPATCH(CALL)                                                                   \
    switch (ncols) {                                                                                \
    case 1: CALL(1); break;                                                                         \
    case 2: CALL(2); break;                                                                         \
    case 3: CALL(3); break;                                                                         \
    case 4: CALL(4); break;                                                                         \
    case 5: CALL(5); break;                                                                         \
    default: throw std::invalid_argument("offloaded_moe: ncols must be in [1, 5] for one column group"); \
    }

#define INFERNIX_MOE_DISPATCH_AVX512(CALL)                                                            \
    switch (ncols) {                                                                                \
    case 1: CALL(1); break;                                                                         \
    case 2: CALL(2); break;                                                                         \
    case 3: CALL(3); break;                                                                         \
    case 4: CALL(4); break;                                                                         \
    case 5: CALL(5); break;                                                                         \
    case 6: CALL(6); break;                                                                         \
    default: throw std::invalid_argument("offloaded_moe: ncols must be in [1, 6] for one column group"); \
    }

#endif // INFERNIX_MOE_X86

} // namespace

namespace {

// The X of a block's 16 elements (canon::a16_value at exponent emax, a finite column's: emax is at least every
// element's exponent).
void block_x_scalar(const std::uint16_t* v, int emax, std::int32_t* x) {
    for (int j = 0; j < 16; ++j) { x[j] = canon::a16_value(v[j], emax); }
}

#if defined(INFERNIX_MOE_X86)
// The same eight lanes at a time: d = emax - max(field, 1) >= 0 and q = M * 2^13 < 2^21; x = (q + 2^(d-1) - 1 +
// ((q >> d) & 1)) >> d rounds half to even (d = 0: q; d >= 22: 0, as variable shifts of 32 or more give 0 and
// 2^(d-1) exceeds q from d = 22), then the sign. Bit for bit canon::a16_value (the encoding test covers every BF16
// value at every exponent).
INFERNIX_TARGET("avx2")
inline __m256i eight_x_avx2(const std::uint16_t* v, int emax, __m256i& mag) {
    const __m256i one   = _mm256_set1_epi32(1);
    const __m256i w     = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v)));
    const __m256i field = _mm256_and_si256(_mm256_srli_epi32(w, 7), _mm256_set1_epi32(0xFF));
    const __m256i sub   = _mm256_cmpeq_epi32(field, _mm256_setzero_si256());
    const __m256i m     = _mm256_or_si256(_mm256_and_si256(w, _mm256_set1_epi32(0x7F)),
                                          _mm256_andnot_si256(sub, _mm256_set1_epi32(0x80)));
    const __m256i d     = _mm256_sub_epi32(_mm256_set1_epi32(emax), _mm256_max_epi32(field, one));
    const __m256i q     = _mm256_slli_epi32(m, 13);
    const __m256i half  = _mm256_sub_epi32(_mm256_srli_epi32(_mm256_sllv_epi32(one, d), 1),
                                           _mm256_and_si256(_mm256_cmpgt_epi32(d, _mm256_setzero_si256()), one));
    const __m256i odd   = _mm256_and_si256(_mm256_srlv_epi32(q, d), one);
    mag                 = _mm256_srlv_epi32(_mm256_add_epi32(_mm256_add_epi32(q, half), odd), d);
    const __m256i neg   = _mm256_srai_epi32(_mm256_slli_epi32(w, 16), 31); // all ones where the sign bit is set
    return _mm256_sub_epi32(_mm256_xor_si256(mag, neg), neg);
}

// Bytes 0, 1 and 2 of 16 int32 values, each as 16 bytes in order.
struct Limbs {
    __m128i b0, b1, b2;
};

INFERNIX_TARGET("avx2")
inline Limbs limbs_avx2(__m256i x0, __m256i x1) {
    const __m256i pick = _mm256_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, -1, -1, -1, -1,
                                          0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, -1, -1, -1, -1);
    const __m256i lanes = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i p0    = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(x0, pick), lanes);
    const __m256i p1    = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(x1, pick), lanes);
    const __m128i low0 = _mm256_castsi256_si128(p0), low1 = _mm256_castsi256_si128(p1);
    return {_mm_unpacklo_epi64(low0, low1), _mm_unpackhi_epi64(low0, low1),
            _mm_unpacklo_epi64(_mm256_extracti128_si256(p0, 1), _mm256_extracti128_si256(p1, 1))};
}

// The sum of 16 signed bytes.
INFERNIX_TARGET("avx2")
inline std::int32_t signed_sum_avx2(__m128i v) {
    const __m128i s = _mm_sad_epu8(_mm_xor_si128(v, _mm_set1_epi8(-128)), _mm_setzero_si128());
    return _mm_cvtsi128_si32(s) + _mm_extract_epi16(s, 4) - 16 * 128;
}

// encode_block (below) on AVX2, a finite column's: the same bytes. X's magnitudes and their OR have the same top bit,
// so the OR alone tells whether every X / 2^shift stays below 2^15.
INFERNIX_TARGET("avx2")
void encode_blocks_avx2(const std::uint16_t* v, int emax, int block_begin, int block_end, A16CpuBlock* out,
                        std::uint8_t* narrow) {
    const auto store = [](void* p, __m128i a) { _mm_store_si128(static_cast<__m128i*>(p), a); };
    for (int b = block_begin; b < block_end; ++b) {
        __m256i m0, m1;
        const __m256i x0 = eight_x_avx2(v + 16 * b, emax, m0), x1 = eight_x_avx2(v + 16 * b + 8, emax, m1);
        A16CpuBlock& o  = out[b];
        const Limbs x   = limbs_avx2(x0, x1);
        store(o.lo, x.b0);
        store(o.mid, x.b1);
        store(o.hi, x.b2);
        o.wide_bias     = kBias * signed_sum_avx2(x.b2);
        if (!narrow) { continue; }
        const __m256i m = _mm256_or_si256(m0, m1);
        __m128i any     = _mm_or_si128(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1));
        any             = _mm_or_si128(any, _mm_unpackhi_epi64(any, any));
        const auto bits = static_cast<std::uint32_t>(_mm_cvtsi128_si32(any) | _mm_extract_epi32(any, 1));
        const int shift = bits == 0 ? 0 : std::countr_zero(bits);
        narrow[b]       = (bits >> shift) <= 32767U ? 1 : 0;
        if (narrow[b] == 0) { continue; }
        const __m128i count = _mm_cvtsi32_si128(shift);
        const Limbs y       = limbs_avx2(_mm256_sra_epi32(x0, count), _mm256_sra_epi32(x1, count));
        store(o.nlo, y.b0);
        store(o.nmid, y.b1);
        o.narrow_bias = kBias * signed_sum_avx2(y.b1);
        o.shift       = shift;
    }
}

// canon::a16_column_exponent of a column of whole blocks.
INFERNIX_TARGET("avx2")
int column_exponent_avx2(const std::uint16_t* v, int n) {
    __m256i key = _mm256_setzero_si256();
    for (int j = 0; j < n; j += 16) {
        key = _mm256_max_epu16(key, _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(v + j)),
                                                     _mm256_set1_epi16(0x7FFF)));
    }
    alignas(32) std::uint16_t lanes[16];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), key);
    return canon::a16_column_exponent(lanes, 16);
}
#endif

// One block into `out` and its narrow flag: X, its canonical limbs (line 1), and where every X / 2^shift fits
// [-32767, 32767] (shift = the trailing zeros its X share) Y = X >> shift in two limbs (line 0, else unwritten).
void encode_block(const std::uint16_t* v, int emax, A16CpuBlock& out, std::uint8_t& narrow) {
    std::int32_t x[16];
    if (emax == canon::kA16NonFinite) { // a non-finite column encodes as zeros (canon::a16_block)
        std::memset(x, 0, sizeof(x));
    } else {
        block_x_scalar(v, emax, x);
    }
    std::uint32_t bits = 0, peak = 0;
    std::int32_t hi_sum = 0;
    for (int j = 0; j < 16; ++j) {
        const auto u = static_cast<std::uint32_t>(x[j]);
        out.lo[j]    = static_cast<std::uint8_t>(u & 0xFFU);
        out.mid[j]   = static_cast<std::uint8_t>((u >> 8) & 0xFFU);
        out.hi[j]    = static_cast<std::int8_t>(x[j] >> 16);
        hi_sum += out.hi[j];
        const std::uint32_t mag = x[j] < 0 ? 0U - u : u; // |X| < 2^21
        bits |= mag;
        peak = mag > peak ? mag : peak;
    }
    out.wide_bias   = kBias * hi_sum;
    const int shift = bits == 0 ? 0 : std::countr_zero(bits); // every X is a multiple of 2^shift
    narrow          = (peak >> shift) <= 32767U ? 1 : 0;
    if (narrow == 0) { return; }
    std::int32_t nmid_sum = 0;
    for (int j = 0; j < 16; ++j) {
        const std::int32_t y = x[j] >> shift; // arithmetic and exact: y = nlo + 256 nmid, nmid in [-128, 127]
        out.nlo[j]           = static_cast<std::uint8_t>(static_cast<std::uint32_t>(y) & 0xFFU);
        out.nmid[j]          = static_cast<std::int8_t>(y >> 8);
        nmid_sum += out.nmid[j];
    }
    out.narrow_bias = kBias * nmid_sum;
    out.shift       = shift;
}

} // namespace

A16CpuBlock a16_cpu_block(const std::uint16_t* v_bf16, int emax, std::uint8_t& narrow) {
    A16CpuBlock out{};
    encode_a16_blocks(v_bf16, emax, 0, 1, &out, &narrow);
    return out;
}

int encode_a16(const std::uint16_t* v, int n, A16CpuBlock* out, std::uint8_t* narrow) {
    if (n <= 0 || n % 16 != 0) { throw std::invalid_argument("offloaded_moe: A16 columns hold whole blocks"); }
#if defined(INFERNIX_MOE_X86)
    const int emax = cpu_isa_supported(CpuIsa::kAvx2) ? column_exponent_avx2(v, n) : canon::a16_column_exponent(v, n);
#else
    const int emax = canon::a16_column_exponent(v, n);
#endif
    encode_a16_blocks(v, emax, 0, n / 16, out, narrow);
    return emax;
}

void encode_a16_blocks(const std::uint16_t* v, int emax, int block_begin, int block_end, A16CpuBlock* out,
                       std::uint8_t* narrow) {
#if defined(INFERNIX_MOE_X86)
    if (emax != canon::kA16NonFinite && cpu_isa_supported(CpuIsa::kAvx2)) {
        encode_blocks_avx2(v, emax, block_begin, block_end, out, narrow);
        return;
    }
#endif
    std::uint8_t unused;
    for (int b = block_begin; b < block_end; ++b) { encode_block(v + 16 * b, emax, out[b], narrow ? narrow[b] : unused); }
}

// From this many columns the SIMD kernels run as two column groups of at most four (candidates YK-06). AVX2 /
// AVX-VNNI: a half's live vectors exceed the 16 YMM registers from about five columns (35-95 spills at 5-8,
// candidates §58.3): one thread, AVX-VNNI (7168560d), 6 columns took 428 us against 3 + 3 = 352, 7 took 783 against
// 4 + 3 = 408 and 8 took 719 against 4 + 4 = 465; 5 gain nothing (304 against 3 + 2 = 307). The second group re-reads
// the row group's ~23 KB from L1/L2, so DRAM traffic is unchanged. Each column's sums are computed on their own, exact
// integers either way, so the bits are unchanged. Measured as built (2026-11-08, RTX 5090 host,
// infernix_cpu_rows_bench a16, one thread, same output hashes, median of two runs, one call -> two groups): AVX-VNNI 6
// columns 431 -> 372 us, 7: 800 -> 428, 8: 721 -> 489; AVX2 6: 676 -> 606, 7: 833 -> 698, 8: 894 -> 792; 1-5 columns
// unchanged. Prefill, ABBA of three blocks (fresh processes, pp128 / 255 / 384 / 575): the 122B's pp255 2.2-2.5 %
// faster in every block (328 against 320 tok/s), its other widths within 0.4 %; FP4-Local within 0.4 % at every width
// but one block of pp128 (2.1 %, one slow grouped run). AVX-512 (32 ZMM registers) splits from seven columns. Under
// Intel SDE (-spr, gate/up and down rows, 2026-12-09), the single-pass kernel's instructions a call grow 1.19x from
// five columns to six, then reach 1.50x and 1.70x six's at seven and eight (spills). A build that ran six columns
// as two groups of three counted 1.11x (all-wide blocks) and 1.17x (down, SwiGLU h) the single-pass kernel's
// instructions at six. These are instruction counts only: this host has no AVX-512 to time.
constexpr int kGroupedColumns       = 6;
constexpr int kGroupedColumnsAvx512 = 7;

void rg16_row_sums_a16(CpuIsa isa, const Rg16Matrix& matrix, int rg_begin, int rg_end,
                       const A16CpuBlock* const* acts, const std::uint8_t* const* narrow, int ncols, std::int64_t* out,
                       int prefetch_bytes) {
    if (ncols < 1 || ncols > kMaxColumns) { throw std::invalid_argument("offloaded_moe: ncols must be in [1, 8]"); }
    if (!cpu_isa_supported(isa)) { throw std::invalid_argument("offloaded_moe: unsupported CPU ISA"); }
    csf::require_cpu_walk_units(matrix.blocks);
    if (isa == CpuIsa::kScalar) {
        row_sums_scalar(matrix, rg_begin, rg_end, acts, ncols, out);
        return;
    }
#if defined(INFERNIX_MOE_X86)
    alignas(64) std::uint8_t forms[2][csf::kMaxChunkUnits]; // blocks <= kMaxChunkUnits (require_cpu_walk_units)
    if (ncols >= (isa == CpuIsa::kAvx512Vnni ? kGroupedColumnsAvx512 : kGroupedColumns)) {
        const int first = (ncols + 1) / 2;
        const std::array<std::array<int, 2>, 2> groups{{{0, first}, {first, ncols - first}}};
        block_forms(narrow, first, matrix.blocks, forms[0]);
        block_forms(narrow + first, ncols - first, matrix.blocks, forms[1]);
        std::int64_t part[16 * 4];
        // The row group's multipliers, converted once for both column groups.
        alignas(64) std::array<std::uint8_t, csf::kMaxChunkUnits * sizeof(__m512i)> pre;
        for (int rg = rg_begin; rg < rg_end; ++rg) {
            const csf::Group g = csf::group(matrix, rg);
            if (isa == CpuIsa::kAvx512Vnni) { group_multipliers_avx512(g, matrix.blocks, reinterpret_cast<__m512i*>(pre.data())); }
            else { group_multipliers(g, matrix.blocks, reinterpret_cast<__m256i*>(pre.data())); }
            for (const auto& [begin, count] : groups) {
                // Only the first group prefetches: the second reads what the first brought in.
                grouped_sums(isa, g, matrix.blocks, pre.data(), acts + begin, forms[begin == 0 ? 0 : 1], count, part,
                             begin == 0 ? prefetch_bytes : 0);
                for (int r = 0; r < 16; ++r) {
                    for (int c = 0; c < count; ++c) {
                        out[(static_cast<std::size_t>(rg - rg_begin) * 16 + r) * ncols + begin + c] = part[r * count + c];
                    }
                }
            }
        }
        return;
    }
    block_forms(narrow, ncols, matrix.blocks, forms[0]);
    switch (isa) {
    case CpuIsa::kAvx512Vnni:
#    define INFERNIX_CALL(n) row_sums_avx512<n>(matrix, rg_begin, rg_end, acts, forms[0], out, prefetch_bytes)
        INFERNIX_MOE_DISPATCH_AVX512(INFERNIX_CALL)
#    undef INFERNIX_CALL
        return;
    case CpuIsa::kAvxVnni:
#    define INFERNIX_CALL(n)                                                                                  \
        (n <= kOnePassColumns ? row_sums_avxvnni_one<n>(matrix, rg_begin, rg_end, acts, forms[0], out, prefetch_bytes) \
                              : row_sums_avxvnni<n>(matrix, rg_begin, rg_end, acts, forms[0], out, prefetch_bytes))
        INFERNIX_MOE_DISPATCH(INFERNIX_CALL)
#    undef INFERNIX_CALL
        return;
    case CpuIsa::kAvx2:
#    define INFERNIX_CALL(n)                                                                                  \
        (n <= kOnePassColumns ? row_sums_avx2_one<n>(matrix, rg_begin, rg_end, acts, forms[0], out, prefetch_bytes) \
                              : row_sums_avx2<n>(matrix, rg_begin, rg_end, acts, forms[0], out, prefetch_bytes))
        INFERNIX_MOE_DISPATCH(INFERNIX_CALL)
#    undef INFERNIX_CALL
        return;
    default: break;
    }
#endif
    throw std::invalid_argument("offloaded_moe: unsupported CPU ISA");
}

void gate_up_units_a16(CpuIsa isa, const ExpertShape& shape, const Rg16Record& record,
                       const ExpertScales& scales, const A16CpuBlock* const* x, const std::uint8_t* const* x_narrow,
                       const int* x_exp, int ncols, int unit_begin, int unit_end, std::uint16_t* const* h,
                       int prefetch_bytes, const CpuExpertTerms* terms) {
    std::int64_t s[32 * kMaxColumns]; // one unit's sums: no allocation on the miss path
    for (int u = unit_begin; u < unit_end; ++u) {
        // Unit u is row groups 2u, 2u+1: rows 32u..32u+31, gate_i at even rows, up_i at odd rows.
        rg16_row_sums_a16(isa, gate_up_matrix(record, shape), 2 * u, 2 * u + 2, x, x_narrow, ncols, s, prefetch_bytes);
        for (int c = 0; c < ncols; ++c) {
            std::uint16_t g[16], p[16];
            for (int i = 0; i < 16; ++i) {
                g[i] = canon::a16_row_output(s[static_cast<std::size_t>(2 * i) * ncols + c], x_exp[c], scales.alpha_gate);
                p[i] = canon::a16_row_output(s[static_cast<std::size_t>(2 * i + 1) * ncols + c], x_exp[c], scales.alpha_up);
            }
            swiglu_terms_n(isa, terms, c, 16 * u, g, p, 16, &h[c][16 * u]);
        }
    }
}

void down_rows_a16(CpuIsa isa, const ExpertShape& shape, const Rg16Record& record,
                   const ExpertScales& scales, const A16CpuBlock* const* h, const std::uint8_t* const* h_narrow,
                   const int* h_exp, int ncols, int rg_begin, int rg_end, std::uint16_t* const* y, int prefetch_bytes) {
    std::int64_t s[16 * kMaxColumns]; // one row group at a time
    for (int rg = rg_begin; rg < rg_end; ++rg) {
        rg16_row_sums_a16(isa, down_matrix(record, shape), rg, rg + 1, h, h_narrow, ncols, s,
                          prefetch_bytes);
        for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < ncols; ++c) {
                y[c][rg * 16 + r] = canon::a16_row_output(s[r * ncols + c], h_exp[c], scales.alpha_down);
            }
        }
    }
}

void expert_forward_a16(CpuIsa isa, const ExpertShape& shape, const Rg16Record& record,
                        const ExpertScales& scales, int ncols, const std::uint16_t* const* x,
                        std::uint16_t* const* y, int prefetch_bytes) {
    if (ncols < 1 || ncols > kMaxColumns) { throw std::invalid_argument("offloaded_moe: ncols must be in [1, 8]"); }
    if (!registered_shape(shape)) { throw std::invalid_argument("offloaded_moe: unregistered expert geometry"); }
    const int x_blocks = shape.gate_up_blocks(), h_blocks = shape.h_blocks();
    std::vector<A16CpuBlock> xb(static_cast<std::size_t>(ncols) * x_blocks);
    std::vector<A16CpuBlock> hb(static_cast<std::size_t>(ncols) * h_blocks);
    std::vector<std::uint8_t> xn(static_cast<std::size_t>(ncols) * x_blocks), hn(static_cast<std::size_t>(ncols) * h_blocks);
    std::vector<std::uint16_t> hv(static_cast<std::size_t>(ncols) * shape.intermediate);
    const A16CpuBlock* x_ptr[kMaxColumns];
    const A16CpuBlock* h_ptr[kMaxColumns];
    const std::uint8_t* xn_ptr[kMaxColumns];
    const std::uint8_t* hn_ptr[kMaxColumns];
    std::uint16_t* hv_ptr[kMaxColumns];
    int x_exp[kMaxColumns], h_exp[kMaxColumns];
    for (int c = 0; c < ncols; ++c) {
        x_exp[c]  = encode_a16(x[c], shape.hidden, &xb[static_cast<std::size_t>(c) * x_blocks],
                               &xn[static_cast<std::size_t>(c) * x_blocks]);
        x_ptr[c]  = &xb[static_cast<std::size_t>(c) * x_blocks];
        xn_ptr[c] = &xn[static_cast<std::size_t>(c) * x_blocks];
        hn_ptr[c] = &hn[static_cast<std::size_t>(c) * h_blocks];
        hv_ptr[c] = &hv[static_cast<std::size_t>(c) * shape.intermediate];
        h_ptr[c]  = &hb[static_cast<std::size_t>(c) * h_blocks];
    }
    gate_up_units_a16(isa, shape, record, scales, x_ptr, xn_ptr, x_exp, ncols, 0, h_blocks, hv_ptr, prefetch_bytes);
    for (int c = 0; c < ncols; ++c) {
        h_exp[c] = encode_a16(hv_ptr[c], shape.intermediate, &hb[static_cast<std::size_t>(c) * h_blocks],
                              &hn[static_cast<std::size_t>(c) * h_blocks]);
    }
    down_rows_a16(isa, shape, record, scales, h_ptr, hn_ptr, h_exp, ncols, 0, shape.down_row_groups(), y,
                  prefetch_bytes);
}

} // namespace infernix::ops::offloaded_moe
