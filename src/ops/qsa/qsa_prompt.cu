// QSA prompt attention on Tensor Cores (see qsa_prompt.h).

#include "ops/qsa/qsa_prompt.h"


#include "ops/common/fp_codec.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kv_cache/bf16p_codec.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"
#include "ops/kv_cache/q4_lloyd_codec.cuh"
#include "ops/kv_cache/vq2_codec.cuh"
#include "ops/qsa/page_spaces.cuh"
#include "ops/qsa/vq_window.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace infernix::ops::detail {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kD      = 256; // head dimension
constexpr int kTile   = 16;  // tokens per warp tile
constexpr int kRows   = 16;  // MMA rows: one KV head's query heads, padded
constexpr int kQRow   = 2 * kD; // bytes of one FP16/BF16 query row in shared memory

// How a stored row enters the MMAs. Keys: BF16 rows on BF16 Tensor Cores; 8-bit codes (INT8, FP8
// E4M3) widened exactly to FP16 with their scales applied to the FP32 partial of each scale group;
// NVFP4 codes decoded exactly to FP16 values (E2M1 times E4M3 is exact in FP16). Values: FP16 rows;
// 8-bit codes widened and multiplied once by their key's scale in FP16 (even/odd dimension tiles);
// NVFP4 rows decoded exactly to an FP16 tile in shared memory.
enum class Code { Bf16, Fp16, Int8, Fp8, Nvfp4 };

template <Code C>
struct Row;
template <>
struct Row<Code::Bf16> {
    static constexpr int Bytes = 2 * kD, ScaleSlot = 0;
};
template <>
struct Row<Code::Fp16> {
    static constexpr int Bytes = 2 * kD, ScaleSlot = 0;
};
template <>
struct Row<Code::Int8> {
    static constexpr int Bytes = kD, ScaleSlot = 8, Groups = 4;
    static constexpr float MaxScale = 256.0f; // 127 x 256 stays finite in FP16
};
// One FP16 row scale, gathered as the aligned 4-byte word holding it; its half is the token's parity.
template <>
struct Row<Code::Fp8> {
    static constexpr int Bytes = kD, ScaleSlot = 4, Groups = 1;
    static constexpr float MaxScale = 64.0f; // 448 x 64 stays finite in FP16
};
template <>
struct Row<Code::Nvfp4> {
    static constexpr int Bytes = kD / 2, ScaleSlot = 16;
};

template <KvCacheStorage Storage>
struct PromptShape;

template <>
struct PromptShape<KvCacheStorage::Int8Group64> {
    static constexpr int Vq    = 0;
    static constexpr int Warps = 4;
    static constexpr Code Key = Code::Int8, Value = Code::Int8;
};
template <>
struct PromptShape<KvCacheStorage::BFloat16> {
    static constexpr int Vq    = 0;
    static constexpr int Warps = 2;
    static constexpr Code Key = Code::Bf16, Value = Code::Fp16;
};
// Packed BF16 (ops/kv_cache/bf16p_codec.cuh): each tile row's 384 bytes gather into the front of a bf16
// row with its side record, then the warp rewrites the row in place as the bf16 storage holds it (K as
// BF16, V as FP16, swizzled), so the tile is the bf16 storage's from there on and so are the bits.
template <>
struct PromptShape<KvCacheStorage::Bf16Packed> {
    static constexpr int Vq    = 0;
    static constexpr int Warps = 2;
    static constexpr Code Key = Code::Bf16, Value = Code::Fp16;
};
template <>
struct PromptShape<KvCacheStorage::Fp8E4M3Row256> {
    static constexpr int Vq    = 0;
    static constexpr int Warps = 4;
    static constexpr Code Key = Code::Fp8, Value = Code::Fp8;
};
// With a window (vq_window.cuh) a tile's exact rows take the place of their code rows: a row's K and V codes are as long
// as one INT8-G64 row, so the K row is gathered with the tile and the V row over it once the tile's scores are taken.
template <>
struct PromptShape<KvCacheStorage::Nvfp4Group16> {
    static constexpr int Vq    = 0;
    static constexpr int Warps = 4;
    static constexpr Code Key = Code::Nvfp4, Value = Code::Nvfp4;
};
// The vector-quantized storage: each tile's rows become INT8-G64 rows of the rotated vectors (the window's
// exact rows, or the codes decoded with the row scale as every group's), then the INT8 path. `Vq` is
// the key code's bytes; three warps keep two stages, the codes and the codebook within one CTA.
template <>
struct PromptShape<KvCacheStorage::Q4KeyVq2Value> {
    static constexpr int Vq    = kKVCacheQ4CodeBytes;
    static constexpr int Warps = 3;
    static constexpr Code Key = Code::Int8, Value = Code::Int8;
};
// Three warps: one stage and the NVFP4 value tile then fit two CTAs per SM. With a window a tile's exact K rows take the
// place of their code rows, as long as they are, and the exact V rows are gathered over them once the tile's scores are
// taken.
template <>
struct PromptShape<KvCacheStorage::Fp8KeyNvfp4Value> {
    static constexpr int Vq    = 0;
    static constexpr int Warps = 3;
    static constexpr Code Key = Code::Fp8, Value = Code::Nvfp4;
};

// One warp stage: [K rows | V rows | K scales | V scales | parity word], 16 tokens each; rows keep
// their 16-byte chunks swizzled. The parity word's bit j is token j's parity (FP8 row scales).
template <KvCacheStorage Storage>
struct Stage {
    using Shape                     = PromptShape<Storage>;
    using K                         = Row<Shape::Key>;
    using V                         = Row<Shape::Value>;
    static constexpr bool Parity    = Shape::Key == Code::Fp8 || Shape::Value == Code::Fp8 || Shape::Vq > 0;
    static constexpr bool Packed    = Storage == KvCacheStorage::Bf16Packed;
    static constexpr int Values     = kTile * K::Bytes;
    static constexpr int KeyScales  = Values + kTile * V::Bytes;
    static constexpr int ValueScales = KeyScales + kTile * K::ScaleSlot;
    static constexpr int ParityWord = ValueScales + kTile * V::ScaleSlot;
    // K8V4: the group scales of the K rows read exactly, [row][4] FP16.
    static constexpr bool ExactFp8    = Storage == KvCacheStorage::Fp8KeyNvfp4Value;
    // Packed BF16: the rows' side records, [K, V][row].
    static constexpr int ExactKeyScales = ParityWord + (Parity ? 16 : 0);
    static constexpr int Sides        = ExactKeyScales + (ExactFp8 ? kTile * 8 : 0);
    // Vector-quantized: the paged code rows, each row's FP16 code scale (K, V) as its aligned word,
    // the window tags (K, V) and each row's token and read mode.
    static constexpr int VqKeyCodes   = Sides + (Packed ? 2 * kTile * kBf16pSideBytes : 0);
    static constexpr int VqValueCodes = VqKeyCodes + kTile * Shape::Vq;
    static constexpr int VqCodeScales = VqValueCodes + (Shape::Vq > 0 ? kTile * kKVCacheVq2CodeBytes : 0);
    static constexpr int VqTags       = VqCodeScales + (Shape::Vq > 0 ? kTile * 8 : 0);
    static constexpr int VqMeta       = VqTags + (Shape::Vq > 0 ? kTile * 8 : 0);
    static constexpr int Bytes        = VqMeta + (Shape::Vq > 0 ? kTile * 8 : 0);
    // NVFP4 values decode into one FP16 [16][128] tile per warp, half the dimensions at a time.
    static constexpr int Scratch = Shape::Value == Code::Nvfp4 ? kTile * kD : 0; // half the dimensions, FP16
    static constexpr bool RotatedKeys   = Shape::Key != Code::Bf16;
    static constexpr bool RotatedValues = Shape::Value == Code::Nvfp4 || Shape::Vq > 0;
    static constexpr bool EvenOddValues = Shape::Value == Code::Int8 || Shape::Value == Code::Fp8;
    static_assert(Values % 16 == 0 && KeyScales % 16 == 0 && ValueScales % 16 == 0 && ParityWord % 16 == 0);
};

// Shared memory: the query rows, then each warp's `Stages` stages (and NVFP4 value tile), later the merge:
// one FP32 row buffer the warps accumulate into and every warp's (max, sum) per row; then the codebook.
template <KvCacheStorage Storage, int Stages>
__host__ __device__ constexpr int prompt_smem_bytes() {
    using S              = Stage<Storage>;
    constexpr int Warps  = PromptShape<Storage>::Warps;
    constexpr int stages = Warps * (Stages * S::Bytes + S::Scratch);
    constexpr int merge  = (kRows * kD + Warps * kRows * 2) * 4;
    constexpr int book   = PromptShape<Storage>::Vq > 0 ? static_cast<int>(sizeof(kKVCacheVq2Codebook)) : 0;
    return kQRow * kRows + (stages > merge ? stages : merge) + book;
}

// 16-byte chunk c of row r lives at chunk c ^ (r & 7): the eight rows an ldmatrix reads hit
// distinct banks.
__device__ __forceinline__ int swizzled(int row, int row_bytes, int chunk) {
    return row * row_bytes + ((chunk ^ (row & 7)) << 4);
}

// The attended token at index i of a column's list (the decode kernel's order: selected blocks in
// ascending order, then the incomplete block's positions; every token 0..p while dense).
__device__ __forceinline__ int attended_token(int i, int count, const std::int32_t* list, int ratio, int p) {
    if (count < 0) { return i; }
    const int block_tokens = count * ratio;
    if (i < block_tokens) { return list[i / ratio] * ratio + i % ratio; }
    return (p + 1) / ratio * ratio + (i - block_tokens);
}

// 8-bit key rows: the k positions {2t, 2t+1 | 2t+8, 2t+9} of a 16-wide MMA k step hold dimensions
// {4t, 4t+1 | 4t+2, 4t+3}, which is what one ldmatrix lane receives of a code row (four
// consecutive bytes). The query rows are stored in that order, so the dot product is unchanged.
__device__ __forceinline__ int int8_query_position(int d) {
    const int local = d & 15;
    const int p     = ((local & 2) != 0 ? 8 : 0) + 2 * (local >> 2) + (local & 1);
    return (d & ~15) + p;
}

// NVFP4 key rows: one ldmatrix lane receives eight dimensions 32c + 8t .. + 7 of a code row (four
// bytes); k step 2c takes the first four at positions {2t, 2t+1 | 2t+8, 2t+9} and k step 2c + 1
// the last four.
__device__ __forceinline__ int nvfp4_query_position(int d) {
    const int c = d >> 5, t = (d >> 3) & 3, w = d & 7;
    const int step = 2 * c + (w >> 2), u = w & 3;
    return 16 * step + 2 * t + ((u & 2) != 0 ? 8 : 0) + (u & 1);
}

template <Code C>
__device__ __forceinline__ int query_position(int d) {
    if constexpr (C == Code::Int8 || C == Code::Fp8) { return int8_query_position(d); }
    if constexpr (C == Code::Nvfp4) { return nvfp4_query_position(d); }
    return d;
}

// Four INT8 codes (dimensions d..d+3 of one key) as the two FP16 B registers of a k step:
// {c0, c1} and {c2, c3}, widened exactly.
__device__ __forceinline__ void widen_codes(unsigned codes, unsigned& lo, unsigned& hi) {
    // code ^ 0x80 is code + 128; 0x6400 | byte is the FP16 value 1024 + byte.
    const unsigned biased = codes ^ 0x80808080u;
    const unsigned e      = __byte_perm(biased, 0x64646464u, 0x5140);
    const unsigned o      = __byte_perm(biased, 0x64646464u, 0x7362);
    const __half2 offset  = __float2half2_rn(1152.0f);
    const __half2 l       = __hsub2(load_vec<__half2>(&e), offset);
    const __half2 h       = __hsub2(load_vec<__half2>(&o), offset);
    lo                    = load_vec<unsigned>(&l);
    hi                    = load_vec<unsigned>(&h);
}

// Two E4M3 codes (low byte first) as an FP16 pair, exactly.
__device__ __forceinline__ unsigned e4m3x2_to_f16x2(unsigned pair) {
    const __half2 value = ::infernix::ops::e4m3x2_to_half2(static_cast<std::uint16_t>(pair));
    return load_vec<unsigned>(&value);
}

// Four E4M3 codes (dimensions d..d+3 of one key) as {c0, c1} and {c2, c3}, exactly.
__device__ __forceinline__ void widen_e4m3(unsigned codes, unsigned& lo, unsigned& hi) {
    lo = e4m3x2_to_f16x2(codes & 0xffffu);
    hi = e4m3x2_to_f16x2(codes >> 16);
}

// Two E2M1 codes (low nibble first) times an FP16 scale pair, exactly.
__device__ __forceinline__ unsigned e2m1x2_times(unsigned byte, __half2 scale) {
    const __half2 v = __hmul2(::infernix::ops::e2m1x2_to_half2(static_cast<std::uint8_t>(byte)), scale);
    return load_vec<unsigned>(&v);
}

__device__ __forceinline__ __half e4m3_to_half(unsigned char code) { return ::infernix::ops::e4m3_to_half(code); }

// One ldmatrix.trans b16 lane of an 8-bit [key][d] tile holds {V[k][d], V[k][d+1], V[k+1][d],
// V[k+1][d+1]}: the FP16 B halves {V[k][d], V[k+1][d]} and {V[k][d+1], V[k+1][d+1]}, each code
// widened exactly and multiplied once by its key's scale (`scales` = {s_k, s_k+1}).
template <Code C>
__device__ __forceinline__ void decode_v_pair(unsigned codes, __half2 scales, unsigned& even, unsigned& odd) {
    if constexpr (C == Code::Int8) {
        const unsigned biased = codes ^ 0x80808080u;
        const unsigned e      = __byte_perm(biased, 0x64646464u, 0x4240);
        const unsigned o      = __byte_perm(biased, 0x64646464u, 0x4341);
        const __half2 offset  = __float2half2_rn(1152.0f);
        const __half2 ve      = __hmul2(__hsub2(load_vec<__half2>(&e), offset), scales);
        const __half2 vo      = __hmul2(__hsub2(load_vec<__half2>(&o), offset), scales);
        even                  = load_vec<unsigned>(&ve);
        odd                   = load_vec<unsigned>(&vo);
    } else {
        const unsigned e  = e4m3x2_to_f16x2(__byte_perm(codes, 0, 0x0020));
        const unsigned o  = e4m3x2_to_f16x2(__byte_perm(codes, 0, 0x0031));
        const __half2 ve = __hmul2(load_vec<__half2>(&e), scales);
        const __half2 vo = __hmul2(load_vec<__half2>(&o), scales);
        even              = load_vec<unsigned>(&ve);
        odd               = load_vec<unsigned>(&vo);
    }
}

// What one gather copies of a tile: its keys and values together, or one of them (the split stage).
enum class Part { Both, Keys, Values };
template <Part P>
using PartTag = std::integral_constant<Part, P>;

// `Split` (one stage, scalar storages; qsa_prompt_split chooses it by storage): each warp gathers tile
// i + Warps's keys into its stage as soon as tile i's scores are taken and its values as soon as tile
// i's P x V is done, so every gather overlaps the rest of a tile's arithmetic instead of waiting in
// front of it; the first tile's gather is issued before the query rows. The arithmetic, the tile
// partition and the merge are the unsplit kernel's, so the bits are too.
template <KvCacheStorage Storage, int Stages, bool Split, bool Mqa>
__global__ void __launch_bounds__(PromptShape<Storage>::Warps * 32, Stages == 1 ? 2 : 1)
    qsa_prompt_kernel(const bf16* __restrict__ q, int query_heads, int cache_heads, const void* __restrict__ k_pages,
                      const void* __restrict__ v_pages, const void* __restrict__ k_scales,
                      const void* __restrict__ v_scales, const std::int32_t* __restrict__ tables,
                      int table_stride, const std::int32_t* __restrict__ table_rows,
                      const std::int32_t* __restrict__ positions, int width, int block_size,
                      const std::int32_t* __restrict__ selected, const std::int32_t* __restrict__ counts,
                      int top_blocks, float scale, bf16* __restrict__ out, QsaPageSpaces spaces, QsaVqWindow vq) {
    using Shape                 = PromptShape<Storage>;
    using S                     = Stage<Storage>;
    using K                     = Row<Shape::Key>;
    using V                     = Row<Shape::Value>;
    constexpr int Warps         = Shape::Warps;
    constexpr int Threads       = Warps * 32;
    constexpr float Log2E       = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;
    static_assert(!Split || (Stages == 1 && Shape::Vq == 0), "the split stage serves one-stage scalar storages");
    // The split stage gathers a tile's keys while the last tile's values are unread, so it serves calls without a window.
    constexpr bool WindowRows = Storage == KvCacheStorage::Nvfp4Group16 && !Split;
    constexpr bool WindowFp8  = Storage == KvCacheStorage::Fp8KeyNvfp4Value && !Split;
    extern __shared__ __align__(16) unsigned char smem[];

    const int t = static_cast<int>(blockIdx.x), kv_head = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, lid = lane & 3;
    // No padded rows or pooled-block addressing in the 16/1 specialization.
    const int heads = Mqa ? kRows : query_heads;
    const int kv_heads = Mqa ? 1 : cache_heads;
    const int ratio = Mqa ? 1 : block_size;
    const int group = heads / kv_heads;
    const int p     = positions[t];
    const int count = counts != nullptr ? counts[t] : -1;
    const int total = count < 0 ? p + 1 : count * ratio + (p + 1) % ratio;
    const std::int32_t* table = tables + static_cast<std::int64_t>(table_rows[t / width]) * table_stride;
    const std::int32_t* list  = selected + static_cast<std::size_t>(t) * top_blocks;
    unsigned char* q_s        = smem;
    const int call_first = positions[(t / width) * width];
    const int sequence   = t / width;
    const int window_row = vq.slots != nullptr ? vq.slots[sequence] : 0;
    unsigned char* stages  = smem + kQRow * kRows + warp * (Stages * S::Bytes + S::Scratch);
    unsigned char* scratch = stages + Stages * S::Bytes;
    const int tiles        = (total + kTile - 1) / kTile;

    // The parity word (bit j: tile token j's parity) the values' FP8 row scales read: the keys' word,
    // except in the split stage, where the next tile's keys replace it while this tile's values are
    // still unread.
    constexpr int ValueParity = Split ? 4 : 0;

    // Lane l's row l % 16 of tile i: whether it is in the column's list, its token and page id.
    struct Located {
        bool valid;
        int token, id;
        QsaExactRow exact; // NVFP4 and K8V4 with a window: how the query reads the token
    };
    const auto locate = [&](int i) {
        const int index  = i * kTile + (lane & 15);
        const bool valid = index < total;
        const int token  = valid ? attended_token(index, count, list, ratio, p) : 0;
        QsaExactRow exact{0, 0};
        if constexpr (WindowRows || WindowFp8) {
            if (valid) { exact = nvfp4_exact_row(vq, token, p, call_first, sequence, window_row, kv_head, kv_heads); }
        }
        return Located{valid, token, table[token >> kPagedKVPageShift], exact};
    };

    // Of stage s: the rows read exactly (bit r), and lane l's row l % 16 of the window or staged V plane. One variable a
    // stage: an array indexed by the stage would live in local memory.
    static_assert(Stages <= 2);
    unsigned exact_rows_a = 0, exact_rows_b = 0;
    const std::int8_t *exact_values_a = nullptr, *exact_values_b = nullptr;
    const auto exact_rows_of = [&](int s) { return Stages == 1 || s == 0 ? exact_rows_a : exact_rows_b; };
    // Notes, for stage s, the rows read exactly and lane l's V row; true for an exact row of its own.
    [[maybe_unused]] const auto note_exact = [&](const Located& at, int s) {
        const auto* exact_v = (at.exact.mode == 2 ? vq.staged_v_codes : vq.v_codes) + at.exact.row * kD;
        const unsigned mask = __ballot_sync(FullMask, at.exact.mode != 0) & 0xffffu;
        if (Stages == 1 || s == 0) {
            exact_rows_a = mask, exact_values_a = exact_v;
        } else {
            exact_rows_b = mask, exact_values_b = exact_v;
        }
        return at.exact.mode != 0;
    };

    // Gathers the located tile's keys, values and scales (`part`: both, or only the keys or the values
    // with their scales) into stage s as one cp.async group; tokens past the column's list are
    // zero-filled. Lane l locates row l % 16 once (its token, page space and row in the planes); the
    // lanes copying a row's chunks take its addresses by shuffle.
    const auto issue = [&](const Located& at, int s, auto part) {
        constexpr Part P   = decltype(part)::value;
        constexpr bool Ks  = P != Part::Values, Vs = P != Part::Keys;
        unsigned char* k_s = stages + s * S::Bytes;
        unsigned char* v_s = k_s + S::Values;
        const int row      = lane & 15;
        const bool valid   = at.valid;
        const int token    = at.token;
        const int id       = at.id;
        int page;
        const auto* k_plane =
            static_cast<const unsigned char*>(qsa_space_plane(spaces, k_pages, spaces.host_k, spaces.lent_k, id, page));
        const auto* v_plane =
            static_cast<const unsigned char*>(qsa_space_plane(spaces, v_pages, spaces.host_v, spaces.lent_v, id, page));
        const std::size_t row_at =
            static_cast<std::size_t>(kv_head + kv_heads * page) * kPagedKVPageSize + (token & kPagedKVPageMask);
        // Copies every row's `Bytes` from its lane's `own_row` (zero-filled unless `own_ok`), with the
        // 16-byte chunks swizzled for ldmatrix or in order.
        const auto copy_rows = [&](unsigned char* dst_rows, const void* own_row, bool own_ok, auto bytes, auto swizzle) {
            constexpr int Bytes  = decltype(bytes)::value;
            constexpr int Chunks = Bytes / 16;
            const auto own       = reinterpret_cast<unsigned long long>(own_row);
#pragma unroll
            for (int j = 0; j < kTile * Chunks / 32; ++j) {
                const int chunk = lane + 32 * j;
                const int r = chunk / Chunks, c = chunk % Chunks;
                const auto* src = reinterpret_cast<const unsigned char*>(__shfl_sync(FullMask, own, r));
                const bool ok   = __shfl_sync(FullMask, static_cast<int>(own_ok), r) != 0;
                unsigned char* dst = decltype(swizzle)::value ? dst_rows + swizzled(r, Bytes, c) : dst_rows + r * Bytes + 16 * c;
                cp_async_zfill<16, Cache::cg>(dst, src + 16 * c, ok ? 16 : 0);
            }
        };
        const auto rows = [&](unsigned char* dst_rows, const unsigned char* own_row, auto bytes) {
            copy_rows(dst_rows, own_row, valid, bytes, std::true_type{});
        };
        if constexpr (Shape::Vq > 0) {
            static_assert(P == Part::Both, "vector-quantized tiles expand keys and values together");
            // Paged code rows; the exact rows (window slot or staged call row) of the keys this column
            // reads exactly, with their group scales and window tags; the code scales; token and mode.
            copy_rows(k_s + S::VqKeyCodes, k_plane + row_at * Shape::Vq, valid,
                      std::integral_constant<int, Shape::Vq>{}, std::false_type{});
            copy_rows(k_s + S::VqValueCodes, v_plane + row_at * kKVCacheVq2CodeBytes, valid,
                      std::integral_constant<int, kKVCacheVq2CodeBytes>{}, std::false_type{});
            const int mode = valid ? vq_read_mode(vq, token, p, call_first) : 0;
            std::int64_t exact = 0;
            if (mode == 2) { exact = vq_staged_row(vq, sequence, kv_head, kv_heads, token - call_first); }
            if (mode == 1) { exact = vq_window_row(window_row, kv_head, kv_heads, kv_window_slot(token)); }
            const std::int8_t* ek = mode == 2 ? vq.staged_k_codes : vq.k_codes;
            const std::int8_t* ev = mode == 2 ? vq.staged_v_codes : vq.v_codes;
            copy_rows(k_s, mode != 0 ? static_cast<const void*>(ek + exact * kD) : k_plane, mode != 0,
                      std::integral_constant<int, kD>{}, std::true_type{});
            copy_rows(v_s, mode != 0 ? static_cast<const void*>(ev + exact * kD) : v_plane, mode != 0,
                      std::integral_constant<int, kD>{}, std::true_type{});
            const int role = lane >> 4;
            int scale_page;
            const auto* code_scales = static_cast<const unsigned char*>(
                role ? qsa_space_plane(spaces, v_scales, spaces.host_v_scale, spaces.lent_v_scale, id, scale_page)
                     : qsa_space_plane(spaces, k_scales, spaces.host_k_scale, spaces.lent_k_scale, id, scale_page));
            cp_async_zfill<4>(k_s + S::VqCodeScales + (2 * row + role) * 4, code_scales + (2 * row_at & ~std::size_t{3}),
                              valid ? 4 : 0);
            if (mode != 0) {
                const __half* groups = mode == 2 ? (role ? vq.staged_v_scales : vq.staged_k_scales)
                                                 : (role ? vq.v_scales : vq.k_scales);
                cp_async<8>(k_s + (role ? S::ValueScales : S::KeyScales) + row * 8, groups + exact * kKVWindowGroups);
            }
            if (mode == 1) { cp_async<4>(k_s + S::VqTags + (2 * row + role) * 4, vq.tags + exact * 2 + role); }
            if (role == 0) {
                reinterpret_cast<int*>(k_s + S::VqMeta)[2 * row]     = token;
                reinterpret_cast<int*>(k_s + S::VqMeta)[2 * row + 1] = mode;
            }
            const unsigned odd = __ballot_sync(FullMask, role == 0 && (token & 1) != 0);
            if (lane == 0) { *reinterpret_cast<unsigned*>(k_s + S::ParityWord) = odd; }
            cp_commit();
            return;
        }
        if constexpr (S::Packed) {
            static_assert(P == Part::Both, "packed tiles decode keys and values together");
            // Each row's 384 bytes in order at the front of its bf16 row (expand decodes them in place), and its
            // side record: lanes 0-15 the keys', 16-31 the values'. Rows past the list are zero (an all-zero
            // record decodes to zeros).
            constexpr int Chunks = kBf16pRowUnits;
            const auto own_k     = reinterpret_cast<unsigned long long>(k_plane + row_at * kBf16pRowBytes);
            const auto own_v     = reinterpret_cast<unsigned long long>(v_plane + row_at * kBf16pRowBytes);
#pragma unroll
            for (int j = 0; j < kTile * Chunks / 32; ++j) {
                const int chunk = lane + 32 * j;
                const int r = chunk / Chunks, c = chunk % Chunks;
                const bool ok   = __shfl_sync(FullMask, static_cast<int>(valid), r) != 0;
                const auto* ks  = reinterpret_cast<const unsigned char*>(__shfl_sync(FullMask, own_k, r));
                const auto* vs  = reinterpret_cast<const unsigned char*>(__shfl_sync(FullMask, own_v, r));
                cp_async_zfill<16, Cache::cg>(k_s + r * K::Bytes + 16 * c, ks + 16 * c, ok ? 16 : 0);
                cp_async_zfill<16, Cache::cg>(v_s + r * V::Bytes + 16 * c, vs + 16 * c, ok ? 16 : 0);
            }
            const int role = lane >> 4;
            int side_page;
            const auto* sides = static_cast<const unsigned char*>(
                role ? qsa_space_plane(spaces, v_scales, spaces.host_v_scale, spaces.lent_v_scale, id, side_page)
                     : qsa_space_plane(spaces, k_scales, spaces.host_k_scale, spaces.lent_k_scale, id, side_page));
            cp_async_zfill<kBf16pSideBytes>(k_s + S::Sides + (role * kTile + row) * kBf16pSideBytes,
                                            sides + row_at * kBf16pSideBytes, valid ? kBf16pSideBytes : 0);
            cp_commit();
            return;
        }
        if constexpr (WindowRows) {
            const bool staged    = at.exact.mode == 2;
            const auto* exact_k  = reinterpret_cast<const unsigned char*>((staged ? vq.staged_k_codes : vq.k_codes) +
                                                                         at.exact.row * kD);
            const bool own_exact = note_exact(at, s);
            rows(k_s, own_exact ? exact_k : k_plane + row_at * K::Bytes, std::integral_constant<int, K::Bytes>{});
            rows(v_s, own_exact ? exact_k + K::Bytes : v_plane + row_at * V::Bytes,
                 std::integral_constant<int, V::Bytes>{});
            const int role     = lane >> 4;
            unsigned char* dst = k_s + (role ? S::ValueScales : S::KeyScales) + row * 16;
            if (own_exact) {
                const __half* groups = staged ? (role ? vq.staged_v_scales : vq.staged_k_scales)
                                              : (role ? vq.v_scales : vq.k_scales);
                cp_async<8>(dst, groups + at.exact.row * kKVWindowGroups);
            } else {
                int scale_page;
                const auto* base = static_cast<const unsigned char*>(
                    role ? qsa_space_plane(spaces, v_scales, spaces.host_v_scale, spaces.lent_v_scale, id, scale_page)
                         : qsa_space_plane(spaces, k_scales, spaces.host_k_scale, spaces.lent_k_scale, id, scale_page));
                cp_async_zfill<16>(dst, base + 16 * row_at, valid ? 16 : 0);
            }
            cp_commit();
            return;
        }
        bool own_exact = false; // K8V4: the row is read exactly, its value gathered after the scores
        if constexpr (WindowFp8) {
            static_assert(P == Part::Both && K::Bytes == kD, "an exact K row takes the place of its codes");
            own_exact = note_exact(at, s);
        }
        if constexpr (Ks) {
            const unsigned char* own_key = k_plane + row_at * K::Bytes;
            if (WindowFp8 && own_exact) {
                own_key = reinterpret_cast<const unsigned char*>((at.exact.mode == 2 ? vq.staged_k_codes : vq.k_codes) +
                                                                 at.exact.row * kD);
            }
            rows(k_s, own_key, std::integral_constant<int, K::Bytes>{});
        }
        if constexpr (Vs) {
            copy_rows(v_s, v_plane + row_at * V::Bytes, valid && !own_exact, std::integral_constant<int, V::Bytes>{},
                      std::true_type{});
        }
        if constexpr ((Ks && K::ScaleSlot > 0) || (Vs && V::ScaleSlot > 0) || S::Parity) {
            // Lanes 0-15 gather their row's key scales, lanes 16-31 its value scales.
            const bool key    = lane < 16;
            const auto scales = [&](const void* pool, const void* host, const void* lent, int slot_bytes,
                                    unsigned char* dst) {
                int scale_page;
                const auto* base = static_cast<const unsigned char*>(qsa_space_plane(spaces, pool, host, lent, id, scale_page));
                if (slot_bytes == 4) { // one FP16: its aligned word
                    cp_async_zfill<4>(dst, base + (2 * row_at & ~std::size_t{3}), valid ? 4 : 0);
                } else if (slot_bytes == 8) {
                    cp_async_zfill<8>(dst, base + 8 * row_at, valid ? 8 : 0);
                } else {
                    cp_async_zfill<16>(dst, base + 16 * row_at, valid ? 16 : 0);
                }
            };
            if (key) {
                if constexpr (Ks && K::ScaleSlot > 0) {
                    if (WindowFp8 && own_exact) {
                        cp_async<8>(k_s + S::ExactKeyScales + row * 8,
                                    (at.exact.mode == 2 ? vq.staged_k_scales : vq.k_scales) +
                                        at.exact.row * kKVWindowGroups);
                    } else {
                        scales(k_scales, spaces.host_k_scale, spaces.lent_k_scale, K::ScaleSlot,
                               k_s + S::KeyScales + row * K::ScaleSlot);
                    }
                }
            } else {
                if constexpr (Vs && V::ScaleSlot > 0) {
                    if (WindowFp8 && own_exact) {
                        cp_async<8>(k_s + S::ValueScales + row * V::ScaleSlot,
                                    (at.exact.mode == 2 ? vq.staged_v_scales : vq.v_scales) +
                                        at.exact.row * kKVWindowGroups);
                    } else {
                        scales(v_scales, spaces.host_v_scale, spaces.lent_v_scale, V::ScaleSlot,
                               k_s + S::ValueScales + row * V::ScaleSlot);
                    }
                }
            }
            if constexpr (S::Parity) {
                const unsigned odd = __ballot_sync(FullMask, key && (token & 1) != 0);
                if (lane == 0) {
                    if constexpr (Ks) { *reinterpret_cast<unsigned*>(k_s + S::ParityWord) = odd; }
                    if constexpr (Vs && ValueParity != 0) {
                        *reinterpret_cast<unsigned*>(k_s + S::ParityWord + ValueParity) = odd;
                    }
                }
            }
        }
        cp_commit();
    };

    // Chunk c (16 bytes) of stage s's exact row r: NVFP4's in the row's K and V codes, K8V4's in its K codes.
    const auto exact_chunk = [&](int s, int r, int c) {
        unsigned char* base = stages + s * S::Bytes;
        if constexpr (WindowFp8) { return base + swizzled(r, kD, c); }
        return base + (c < 8 ? 0 : S::Values) + swizzled(r, kD / 2, c & 7);
    };
    // Stage s's exact V rows, over the K rows its scores are done with. The wait also takes the next tile's gather.
    [[maybe_unused]] const auto load_exact_values = [&](int s) {
        __syncwarp();
        const unsigned mask = exact_rows_of(s);
        const auto own =
            reinterpret_cast<unsigned long long>(Stages == 1 || s == 0 ? exact_values_a : exact_values_b);
#pragma unroll
        for (int j = 0; j < kTile * (kD / 16) / 32; ++j) {
            const int chunk = lane + 32 * j;
            const int r = chunk / (kD / 16), c = chunk % (kD / 16);
            const auto* src = reinterpret_cast<const unsigned char*>(__shfl_sync(FullMask, own, r));
            if (((mask >> r) & 1U) == 0) { continue; }
            cp_async<16, Cache::cg>(exact_chunk(s, r, c), src + 16 * c);
        }
        cp_commit();
        cp_wait<0>();
        __syncwarp();
    };
    // Dimensions d .. d + 7 (d a multiple of eight) of stage s's exact row `row`, times their group scale, in FP16.
    [[maybe_unused]] const auto exact_f16x8 = [&](int s, int row, int d, int scales_at) {
        const __half group = reinterpret_cast<const __half*>(stages + s * S::Bytes + scales_at + row * 16)[d >> 6];
        return kv_window_dequant_f16x8(load_vec<int2>(exact_chunk(s, row, d >> 4) + (d & 15)), group);
    };

    // The split stage's first tile: gathered while the query rows are staged.
    if constexpr (Split) {
        if (warp < tiles) {
            const Located first = locate(warp);
            issue(first, 0, PartTag<Part::Keys>{});
            issue(first, 0, PartTag<Part::Values>{});
        }
    }

    // Query rows (rotated into the keys' Hadamard domain where keys are rotated, then FP16 in the
    // key code's k-step order; BF16 keys: the stored values). Rows past the group are zero.
    for (int r = warp; r < kRows; r += Warps) {
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            v[k] = r < group ? __bfloat162float(
                                   q[(static_cast<std::size_t>(t) * heads + kv_head * group + r) * kD + lane + 32 * k])
                             : 0.0f;
        }
        if constexpr (S::RotatedKeys) { normalized_hadamard_d256_inplace(v, lane); }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int d = lane + 32 * k;
            const int e = query_position<Shape::Key>(d);
            unsigned char* at = q_s + swizzled(r, kQRow, e >> 3) + 2 * (e & 7);
            if constexpr (Shape::Key == Code::Bf16) {
                *reinterpret_cast<bf16*>(at) = __float2bfloat16_rn(v[k]);
            } else {
                *reinterpret_cast<__half*>(at) = __float2half_rn(v[k]);
            }
        }
    }
    __syncthreads();

    // VQ2 codebook (vector-quantized storages): behind the stages and the merge rows.
    constexpr int kCodebookAt = prompt_smem_bytes<Storage, Stages>() -
                                (Shape::Vq > 0 ? static_cast<int>(sizeof(kKVCacheVq2Codebook)) : 0);
    const auto* codebook = reinterpret_cast<const std::int8_t*>(smem + kCodebookAt);
    if constexpr (Shape::Vq > 0) {
        for (int i = tid; i < static_cast<int>(sizeof(kKVCacheVq2Codebook)) / 16; i += Threads) {
            reinterpret_cast<uint4*>(const_cast<std::int8_t*>(codebook))[i] =
                reinterpret_cast<const uint4*>(g_kv_cache_vq2_codebook)[i];
        }
        __syncthreads();
    }

    // The A fragments of k step kb of the query rows.
    const int a_mat = lane >> 3, a_rin = lane & 7;
    const int a_row = a_rin + ((a_mat & 1) << 3);
    const auto query_fragment = [&](int kb, unsigned (&a)[4]) {
        ldmatrix_x4(a[0], a[1], a[2], a[3], smem_addr(q_s + swizzled(a_row, kQRow, 2 * kb + (a_mat >> 1))));
    };

    // Output rows g (registers 0/1) and g + 8 (2/3) of 32 n8 tiles: 8-bit value tiles [db][0] and
    // [db][1] hold the even and odd dimensions of block db; FP16 tiles [db][h] dimensions
    // 16 db + 8 h .. + 7.
    float o[16][2][4];
#pragma unroll
    for (int b = 0; b < 16; ++b) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { o[b][h][i] = 0.0f; }
        }
    }
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.0f, l1 = 0.0f;
    const float scale_l2 = scale * Log2E;

    // A tile's scores from the keys and key scales of stage s.
    const auto qk = [&](int s, float (&score)[2][4]) {
        const unsigned char* k_s = stages + s * S::Bytes;
        unsigned parity          = 0;
        if constexpr (S::Parity) { parity = *reinterpret_cast<const unsigned*>(k_s + S::ParityWord); }
        // FP16 row scale of tile token `key` from its gathered word.
        const auto row_scale = [&](int scales_at, int key) {
            return reinterpret_cast<const __half*>(k_s + scales_at)[2 * key + ((parity >> key) & 1)];
        };
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) { score[nt][j] = 0.0f; }
        }
        if constexpr (Shape::Key == Code::Int8 || Shape::Key == Code::Fp8) {
            constexpr int Groups = K::Groups, Steps = 16 / Groups;
            // Four codes (dimensions 16 kb + 4 lid ..) of tile key 8 nt + gid as two FP16 pairs: FP8 without its row
            // scale, which multiplies the finished sums; an exact K8V4 row's INT8 codes times their group scale.
            const auto exact_key = [&](int key) {
                return WindowFp8 && ((exact_rows_of(s) >> key) & 1U) != 0;
            };
            const auto widen = [&](unsigned codes, int nt, int kb, unsigned& lo, unsigned& hi) {
                if constexpr (Shape::Key == Code::Int8) {
                    widen_codes(codes, lo, hi);
                } else {
                    if constexpr (WindowFp8) {
                        const int key = nt * 8 + gid;
                        if (exact_key(key)) {
                            const __half group =
                                reinterpret_cast<const __half*>(k_s + S::ExactKeyScales)[key * kKVWindowGroups + (kb >> 2)];
                            const __half2 scales = __halves2half2(group, group);
                            widen_codes(codes, lo, hi);
                            const __half2 l = __hmul2(load_vec<__half2>(&lo), scales);
                            const __half2 h = __hmul2(load_vec<__half2>(&hi), scales);
                            lo              = load_vec<unsigned>(&l);
                            hi              = load_vec<unsigned>(&h);
                            return;
                        }
                    }
                    widen_e4m3(codes, lo, hi);
                }
            };
#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                float acc[2][4];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) { acc[nt][j] = 0.0f; }
                }
#pragma unroll
                for (int kk = 0; kk < Steps; ++kk) {
                    const int kb = g * Steps + kk;
                    unsigned a[4];
                    query_fragment(kb, a);
                    unsigned r0, r1;
                    ldmatrix_x2(r0, r1, smem_addr(k_s + swizzled(lane & 15, K::Bytes, kb)));
                    unsigned lo, hi;
                    widen(r0, 0, kb, lo, hi);
                    mma_f16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a[0], a[1], a[2], a[3], lo, hi);
                    widen(r1, 1, kb, lo, hi);
                    mma_f16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a[0], a[1], a[2], a[3], lo, hi);
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int key = nt * 8 + 2 * lid;
                    float ks0, ks1;
                    if constexpr (Shape::Key == Code::Int8) {
                        const __half* ks = reinterpret_cast<const __half*>(k_s + S::KeyScales);
                        ks0              = __half2float(ks[key * Groups + g]);
                        ks1              = __half2float(ks[(key + 1) * Groups + g]);
                    } else {
                        ks0 = exact_key(key) ? 1.0f : __half2float(row_scale(S::KeyScales, key));
                        ks1 = exact_key(key + 1) ? 1.0f : __half2float(row_scale(S::KeyScales, key + 1));
                    }
                    score[nt][0] = __fmaf_rn(ks0, acc[nt][0], score[nt][0]);
                    score[nt][1] = __fmaf_rn(ks1, acc[nt][1], score[nt][1]);
                    score[nt][2] = __fmaf_rn(ks0, acc[nt][2], score[nt][2]);
                    score[nt][3] = __fmaf_rn(ks1, acc[nt][3], score[nt][3]);
                }
            }
        } else if constexpr (Shape::Key == Code::Nvfp4) {
            // Lane (gid, lid) decodes dimensions 32c + 8 lid .. + 7 of keys gid and gid + 8 with their
            // group scale 2c + lid / 2: exact FP16 values, no per-group partials.
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                unsigned r[2];
                ldmatrix_x2(r[0], r[1], smem_addr(k_s + swizzled(lane & 15, K::Bytes, c)));
                unsigned b[2][4];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int key   = nt * 8 + gid;
                    const __half sc = e4m3_to_half(k_s[S::KeyScales + key * K::ScaleSlot + 2 * c + (lid >> 1)]);
                    const __half2 s2 = __halves2half2(sc, sc);
#pragma unroll
                    for (int byte = 0; byte < 4; ++byte) { b[nt][byte] = e2m1x2_times((r[nt] >> (8 * byte)) & 0xffu, s2); }
                    if constexpr (WindowRows) {
                        if (((exact_rows_of(s) >> key) & 1U) != 0) {
                            const int4 exact = exact_f16x8(s, key, 32 * c + 8 * lid, S::KeyScales);
                            b[nt][0] = exact.x, b[nt][1] = exact.y, b[nt][2] = exact.z, b[nt][3] = exact.w;
                        }
                    }
                }
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    unsigned a[4];
                    query_fragment(2 * c + half, a);
                    mma_f16(score[0][0], score[0][1], score[0][2], score[0][3], a[0], a[1], a[2], a[3], b[0][2 * half],
                            b[0][2 * half + 1]);
                    mma_f16(score[1][0], score[1][1], score[1][2], score[1][3], a[0], a[1], a[2], a[3], b[1][2 * half],
                            b[1][2 * half + 1]);
                }
            }
        } else {
            const int b_mat = lane >> 3, b_rin = lane & 7;
            const int b_row = b_rin + ((b_mat >> 1) << 3);
#pragma unroll
            for (int kb = 0; kb < 16; ++kb) {
                unsigned a[4];
                query_fragment(kb, a);
                unsigned b[4];
                ldmatrix_x4(b[0], b[1], b[2], b[3],
                            smem_addr(k_s + swizzled(b_row, K::Bytes, 2 * kb + (b_mat & 1))));
                mma_bf16(score[0][0], score[0][1], score[0][2], score[0][3], a[0], a[1], a[2], a[3], b[0], b[1]);
                mma_bf16(score[1][0], score[1][1], score[1][2], score[1][3], a[0], a[1], a[2], a[3], b[2], b[3]);
            }
        }
    };

    // Online softmax over tile i's 16 tokens (columns past the list are masked): the running (max,
    // sum) and the output rows rescaled, and the tile's probabilities `pr`.
    const auto softmax = [&](int i, float (&score)[2][4], float (&pr)[2][4]) {
        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int index = i * kTile + nt * 8 + 2 * lid;
            if (index >= total) { score[nt][0] = score[nt][2] = -CUDART_INF_F; }
            if (index + 1 >= total) { score[nt][1] = score[nt][3] = -CUDART_INF_F; }
            bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
        bm0 = warp_max<4>(bm0, FullMask);
        bm1 = warp_max<4>(bm1, FullMask);
        const float nm0 = fmaxf(m0, bm0), nm1 = fmaxf(m1, bm1);
        const float alpha0 = m0 == -CUDART_INF_F ? 0.0f : exp2_approx((m0 - nm0) * scale_l2);
        const float alpha1 = m1 == -CUDART_INF_F ? 0.0f : exp2_approx((m1 - nm1) * scale_l2);
        m0 = nm0;
        m1 = nm1;
        const float base0 = nm0 * scale_l2, base1 = nm1 * scale_l2;
        float bl0 = 0.0f, bl1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            pr[nt][0] = exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -base0));
            pr[nt][1] = exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -base0));
            pr[nt][2] = exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -base1));
            pr[nt][3] = exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -base1));
            bl0 += pr[nt][0] + pr[nt][1];
            bl1 += pr[nt][2] + pr[nt][3];
        }
        l0 = __fmaf_rn(l0, alpha0, bl0);
        l1 = __fmaf_rn(l1, alpha1, bl1);
#pragma unroll
        for (int b = 0; b < 16; ++b) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                o[b][h][0] *= alpha0;
                o[b][h][1] *= alpha0;
                o[b][h][2] *= alpha1;
                o[b][h][3] *= alpha1;
            }
        }
    };

    // P x V of a tile's probabilities over the values and value scales of stage s.
    const auto values_times = [&](int s, const float (&pr)[2][4]) {
        const unsigned char* k_s = stages + s * S::Bytes;
        const unsigned char* v_s = k_s + S::Values;
        unsigned parity          = 0;
        if constexpr (S::Parity) {
            parity = *reinterpret_cast<const unsigned*>(k_s + S::ParityWord + ValueParity);
        }
        // FP16 row scale of tile token `key` from its gathered word.
        const auto row_scale = [&](int scales_at, int key) {
            return reinterpret_cast<const __half*>(k_s + scales_at)[2 * key + ((parity >> key) & 1)];
        };
        if constexpr (S::EvenOddValues) {
            // Decoded values stay finite in FP16: a tile whose largest scale exceeds MaxScale decodes
            // with its scales divided by 2^shift and multiplies the probabilities by 2^shift
            // (both exact, so every product is unchanged).
            constexpr int Groups = V::Groups;
            float own;
            if constexpr (Shape::Value == Code::Int8) {
                const __half* vs = reinterpret_cast<const __half*>(k_s + S::ValueScales);
                const __half2 pair = load_vec<__half2>(&vs[2 * lane]);
                own                = fmaxf(fabsf(__low2float(pair)), fabsf(__high2float(pair)));
            } else {
                own = lane < 16 ? fabsf(__half2float(row_scale(S::ValueScales, lane))) : 0.0f;
            }
            const float vmax = warp_max(own, FullMask);
            int shift        = 0;
            while (shift < 14 && ldexpf(vmax, -shift) > V::MaxScale) { ++shift; }
            const float up = ldexpf(1.0f, shift);
            unsigned pa[4];
            pa[0] = pack_f16x2(pr[0][0] * up, pr[0][1] * up);
            pa[1] = pack_f16x2(pr[0][2] * up, pr[0][3] * up);
            pa[2] = pack_f16x2(pr[1][0] * up, pr[1][1] * up);
            pa[3] = pack_f16x2(pr[1][2] * up, pr[1][3] * up);
            const __half2 down = __float2half2_rn(ldexpf(1.0f, -shift));
            const int v_mat = lane >> 3, v_rin = lane & 7;
            const int v_row = v_rin + ((v_mat & 1) << 3);
            const auto value_scale = [&](int key, int g) {
                if constexpr (Shape::Value == Code::Int8) {
                    return reinterpret_cast<const __half*>(k_s + S::ValueScales)[key * Groups + g];
                } else {
                    return row_scale(S::ValueScales, key);
                }
            };
#pragma unroll
            for (int db = 0; db < 16; db += 2) {
                unsigned r[4];
                ldmatrix_x4_t(r[0], r[1], r[2], r[3],
                              smem_addr(v_s + swizzled(v_row, V::Bytes, db + (v_mat >> 1))));
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int g       = (db + h) * Groups / 16;
                    const int key     = 2 * lid;
                    const __half2 s01 = __hmul2(__halves2half2(value_scale(key, g), value_scale(key + 1, g)), down);
                    const __half2 s89 = __hmul2(__halves2half2(value_scale(key + 8, g), value_scale(key + 9, g)), down);
                    unsigned e0, o0, e1, o1;
                    decode_v_pair<Shape::Value>(r[2 * h], s01, e0, o0);
                    decode_v_pair<Shape::Value>(r[2 * h + 1], s89, e1, o1);
                    float* even = o[db + h][0];
                    float* odd  = o[db + h][1];
                    mma_f16(even[0], even[1], even[2], even[3], pa[0], pa[1], pa[2], pa[3], e0, e1);
                    mma_f16(odd[0], odd[1], odd[2], odd[3], pa[0], pa[1], pa[2], pa[3], o0, o1);
                }
            }
        } else {
            unsigned pa[4];
            pa[0] = pack_f16x2(pr[0][0], pr[0][1]);
            pa[1] = pack_f16x2(pr[0][2], pr[0][3]);
            pa[2] = pack_f16x2(pr[1][0], pr[1][1]);
            pa[3] = pack_f16x2(pr[1][2], pr[1][3]);
            const int v_mat = lane >> 3, v_rin = lane & 7;
            const int v_row = v_rin + ((v_mat & 1) << 3);
            // P x V over FP16 rows of `row_bytes` holding dimensions 8 c0 .. 8 c1 - 1 (16-byte chunks).
            const auto pv = [&]<int C0, int C1>(const unsigned char* fp16_rows, int row_bytes) {
#pragma unroll
                for (int c = C0; c < C1; c += 2) {
                    unsigned r[4];
                    ldmatrix_x4_t(r[0], r[1], r[2], r[3],
                                  smem_addr(fp16_rows + swizzled(v_row, row_bytes, c - C0 + (v_mat >> 1))));
                    float* first  = o[c >> 1][0];
                    float* second = o[c >> 1][1];
                    mma_f16(first[0], first[1], first[2], first[3], pa[0], pa[1], pa[2], pa[3], r[0], r[1]);
                    mma_f16(second[0], second[1], second[2], second[3], pa[0], pa[1], pa[2], pa[3], r[2], r[3]);
                }
            };
            if constexpr (Shape::Value == Code::Nvfp4) {
                // Each half: lane l decodes key l / 2's code chunks 4 half + 2 (l % 2) and + 1 (32
                // dimensions each) into the [16][128] FP16 tile, then P x V over those dimensions.
                const int key = lane >> 1, sub = lane & 1;
                const unsigned char* vs = k_s + S::ValueScales + key * V::ScaleSlot;
                bool exact              = false;
                if constexpr (WindowRows || WindowFp8) { exact = ((exact_rows_of(s) >> key) & 1U) != 0; }
#pragma unroll
                for (int half = 0; half < 2; ++half) {
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int chunk = 4 * half + 2 * sub + c; // 16 code bytes: dimensions 32 chunk .. + 31
                        if (exact) {
#pragma unroll
                            for (int w = 0; w < 4; ++w) {
                                store_vec(scratch + swizzled(key, kD, 4 * (chunk - 4 * half) + w),
                                          exact_f16x8(s, key, 32 * chunk + 8 * w, S::ValueScales));
                            }
                            continue;
                        }
                        const uint4 codes = load_vec<uint4>(v_s + swizzled(key, V::Bytes, chunk));
                        const unsigned words[4] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
                        for (int w = 0; w < 4; ++w) { // dimensions 32 chunk + 8 w .. + 7
                            const __half sc  = e4m3_to_half(vs[2 * chunk + (w >> 1)]);
                            const __half2 s2 = __halves2half2(sc, sc);
                            uint4 values;
                            values.x = e2m1x2_times(words[w] & 0xffu, s2);
                            values.y = e2m1x2_times((words[w] >> 8) & 0xffu, s2);
                            values.z = e2m1x2_times((words[w] >> 16) & 0xffu, s2);
                            values.w = e2m1x2_times(words[w] >> 24, s2);
                            store_vec(scratch + swizzled(key, kD, 4 * (chunk - 4 * half) + w), values);
                        }
                    }
                    __syncwarp();
                    if (half == 0) {
                        pv.template operator()<0, 16>(scratch, kD);
                    } else {
                        pv.template operator()<16, 32>(scratch, kD);
                    }
                    __syncwarp();
                }
            } else {
                pv.template operator()<0, 32>(v_s, 2 * kD);
            }
        }
    };

    // Vector-quantized storages: settle stage st's rows (exact rows kept, codes decoded). Packed BF16: each
    // row rewritten in place as the bf16 storage holds it, swizzled (every lane reads its code bytes, nibbles
    // and the side record before any lane writes); a token's key and value rows a step, two independent
    // decodes in flight (two tokens a step measured no faster). Calls that run in a lent arena unpack the
    // sequence once instead (qsa_attention's `unpack`).
    const auto expand = [&](int st) {
        if constexpr (S::Packed) {
            static_assert(K::Bytes == V::Bytes, "packed key and value rows share the bf16 row size");
            unsigned char* k_s = stages + st * S::Bytes;
            unsigned char* v_s = k_s + S::Values;
#pragma unroll 1
            for (int row = 0; row < kTile; ++row) {
                const unsigned char* k_at = k_s + row * K::Bytes;
                const unsigned char* v_at = v_s + row * V::Bytes;
                const uint2 k_side   = *reinterpret_cast<const uint2*>(k_s + S::Sides + row * kBf16pSideBytes);
                const uint2 v_side   = *reinterpret_cast<const uint2*>(k_s + S::Sides + (kTile + row) * kBf16pSideBytes);
                const uint2 k_code   = *reinterpret_cast<const uint2*>(k_at + 8 * lane);
                const uint2 v_code   = *reinterpret_cast<const uint2*>(v_at + 8 * lane);
                const unsigned k_nib = *reinterpret_cast<const unsigned*>(k_at + kBf16pNibbles + 4 * lane);
                const unsigned v_nib = *reinterpret_cast<const unsigned*>(v_at + kBf16pNibbles + 4 * lane);
                const uint4 k_out    = bf16p_decode_regs(k_code, k_nib, k_side, lane);
                const uint4 v_out    = bf16p_decode_regs_f16(v_code, v_nib, v_side, lane);
                __syncwarp();
                *reinterpret_cast<uint4*>(k_s + swizzled(row, K::Bytes, lane)) = k_out;
                *reinterpret_cast<uint4*>(v_s + swizzled(row, V::Bytes, lane)) = v_out;
            }
            __syncwarp();
        }
        if constexpr (Shape::Vq > 0) {
            // Lane l takes row l % 16 of role l / 16 (K, V): its exact row stays when the read is from
            // the call's staged row or the window slot's tag matches the stored codes; otherwise the
            // codes are decoded into the INT8 row and the code scale becomes every group's scale.
            unsigned char* k_s = stages + st * S::Bytes;
            const int row = lane & 15, role = lane >> 4;
            const int token = reinterpret_cast<const int*>(k_s + S::VqMeta)[2 * row];
            const int mode  = reinterpret_cast<const int*>(k_s + S::VqMeta)[2 * row + 1];
            const unsigned parity  = (*reinterpret_cast<const unsigned*>(k_s + S::ParityWord) >> row) & 1U;
            const __half code_scale =
                reinterpret_cast<const __half*>(k_s + S::VqCodeScales + (2 * row + role) * 4)[parity];
            const unsigned char* codes = role ? k_s + S::VqValueCodes + row * kKVCacheVq2CodeBytes
                                              : k_s + S::VqKeyCodes + row * Shape::Vq;
            bool keep = mode == 2;
            if (mode == 1) {
                const std::uint32_t bits = __half_as_ushort(code_scale);
                const std::uint32_t tag =
                    role == 0
                        ? kv_window_tag<kKVCacheQ4CodeBytes / 4>(token, reinterpret_cast<const std::uint32_t*>(codes), bits)
                        : kv_window_tag<kKVCacheVq2CodeBytes / 4>(token, reinterpret_cast<const std::uint32_t*>(codes), bits);
                keep = static_cast<std::uint32_t>(reinterpret_cast<const std::int32_t*>(k_s + S::VqTags)[2 * row + role]) == tag;
            }
            if (!keep) {
                unsigned char* rows_base = role ? k_s + S::Values : k_s;
#pragma unroll 4
                for (int w = 0; w < 32; ++w) {
                    const uint2 values = role == 0
                                             ? kv_cache_q4_decode_word(reinterpret_cast<const std::uint32_t*>(codes)[w])
                                             : kv_cache_vq2_decode_word(reinterpret_cast<const std::uint16_t*>(codes)[w], codebook);
                    *reinterpret_cast<uint2*>(rows_base + swizzled(row, kD, w >> 1) + 8 * (w & 1)) = values;
                }
                __half* groups = reinterpret_cast<__half*>(k_s + (role ? S::ValueScales : S::KeyScales) + row * 8);
#pragma unroll
                for (int g = 0; g < kKVWindowGroups; ++g) { groups[g] = code_scale; }
            }
            __syncwarp();
        }
    };
    // Tile i from stage s.
    const auto compute = [&](int i, int s) {
        float score[2][4], pr[2][4];
        qk(s, score);
        if constexpr (WindowRows || WindowFp8) {
            if (exact_rows_of(s) != 0) { load_exact_values(s); }
        }
        softmax(i, score, pr);
        values_times(s, pr);
    };

    if constexpr (Split) {
        // One stage that the next tile refills in two parts: groups complete in issue order (tile i's
        // keys, its values, tile i + Warps's keys, its values), so one pending group is the other
        // half's. The next tile's rows are located (list and page-table reads) while tile i's keys
        // may still be in flight.
        for (int i = warp; i < tiles; i += Warps) {
            const bool next         = i + Warps < tiles;
            const Located next_rows = next ? locate(i + Warps) : Located{};
            cp_wait<1>(); // tile i's keys
            __syncwarp();
            float score[2][4], pr[2][4];
            qk(0, score);
            __syncwarp(); // every lane is done with the keys
            if (next) { issue(next_rows, 0, PartTag<Part::Keys>{}); }
            softmax(i, score, pr);
            if (next) {
                cp_wait<1>(); // tile i's values
            } else {
                cp_wait<0>();
            }
            __syncwarp();
            values_times(0, pr);
            __syncwarp(); // every lane is done with the values
            if (next) { issue(next_rows, 0, PartTag<Part::Values>{}); }
        }
    } else if constexpr (Stages == 1) {
        // Two CTAs per SM: the other warps hide each tile's gather.
        for (int i = warp; i < tiles; i += Warps) {
            issue(locate(i), 0, PartTag<Part::Both>{});
            cp_wait<0>();
            __syncwarp();
            expand(0);
            compute(i, 0);
            __syncwarp();
        }
    } else {
        int s = 0;
        if (warp < tiles) { issue(locate(warp), 0, PartTag<Part::Both>{}); }
        for (int i = warp; i < tiles; i += Warps) {
            if (i + Warps < tiles) {
                issue(locate(i + Warps), s ^ 1, PartTag<Part::Both>{});
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncwarp();
            expand(s);
            compute(i, s);
            __syncwarp();
            s ^= 1;
        }
    }
    cp_wait<0>();

    // Merge the warps' rows in warp order: every warp publishes its (max, sum) per row, then the warps
    // add their scaled unnormalized rows into one FP32 buffer in turn (fma per element in warp order,
    // skipping a warp without keys for the row), and l the same way.
    l0 += __shfl_xor_sync(FullMask, l0, 1);
    l0 += __shfl_xor_sync(FullMask, l0, 2);
    l1 += __shfl_xor_sync(FullMask, l1, 1);
    l1 += __shfl_xor_sync(FullMask, l1, 2);
    __syncthreads();
    float* rows  = reinterpret_cast<float*>(smem + kQRow * kRows); // [kRows][kD]
    float* stats = rows + kRows * kD;                               // [Warps][kRows][2]
    if (lid == 0) {
        stats[(warp * kRows + gid) * 2]         = m0;
        stats[(warp * kRows + gid) * 2 + 1]     = l0;
        stats[(warp * kRows + gid + 8) * 2]     = m1;
        stats[(warp * kRows + gid + 8) * 2 + 1] = l1;
    }
    __syncthreads();
    const auto row_max = [&](int row) {
        float m = -CUDART_INF_F;
#pragma unroll
        for (int w = 0; w < Warps; ++w) { m = fmaxf(m, stats[(w * kRows + row) * 2]); }
        return m;
    };
    const float f0 = m0 == -CUDART_INF_F ? 0.0f : exp2_approx((m0 - row_max(gid)) * scale_l2);
    const float f1 = m1 == -CUDART_INF_F ? 0.0f : exp2_approx((m1 - row_max(gid + 8)) * scale_l2);
    for (int w = 0; w < Warps; ++w) {
        if (warp == w) {
#pragma unroll
            for (int b = 0; b < 16; ++b) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int upper = j >> 1;
                        const int row   = gid + 8 * upper;
                        const int d = S::EvenOddValues ? 16 * b + 4 * lid + 2 * (j & 1) + h : 16 * b + 8 * h + 2 * lid + (j & 1);
                        const bool live = (upper ? m1 : m0) != -CUDART_INF_F;
                        float& a        = rows[row * kD + d];
                        if (w == 0) {
                            a = live ? __fmaf_rn(upper ? f1 : f0, o[b][h][j], 0.0f) : 0.0f;
                        } else if (live) {
                            a = __fmaf_rn(upper ? f1 : f0, o[b][h][j], a);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    for (int e = tid; e < group * kD; e += Threads) {
        const int row = e / kD, d = e % kD;
        const float m = row_max(row);
        float l       = 0.0f;
#pragma unroll
        for (int w = 0; w < Warps; ++w) {
            const float mw = stats[(w * kRows + row) * 2];
            if (mw == -CUDART_INF_F) { continue; }
            l = __fmaf_rn(exp2_approx((mw - m) * scale_l2), stats[(w * kRows + row) * 2 + 1], l);
        }
        const float value = l > 0.0f ? rows[row * kD + d] / l : 0.0f;
        if constexpr (S::RotatedValues) {
            rows[row * kD + d] = value;
        } else {
            out[(static_cast<std::size_t>(t) * heads + kv_head * group + row) * kD + d] = __float2bfloat16_rn(value);
        }
    }
    if constexpr (S::RotatedValues) {
        // Values are stored in the normalized Hadamard domain (its own inverse): rotate back.
        __syncthreads();
        for (int row = warp; row < group; row += Warps) {
            float v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) { v[k] = rows[row * kD + lane + 32 * k]; }
            normalized_hadamard_d256_inplace(v, lane);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                out[(static_cast<std::size_t>(t) * heads + kv_head * group + row) * kD + lane + 32 * k] =
                    __float2bfloat16_rn(v[k]);
            }
        }
    }
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("qsa prompt: ") + message); }
}

template <KvCacheStorage Storage>
void launch(const Tensor& q, const QsaKVLayer& layer, const QsaBatch& batch, const QsaGeometry& g, float scale,
            const std::int32_t* selected, const std::int32_t* counts, Tensor& out, cudaStream_t stream,
            const QsaVqWindow& vq) {
    const auto dispatch = [&]<int Stages, bool Split, bool Mqa>() {
        constexpr int bytes = prompt_smem_bytes<Storage, Stages>();
        static_assert(bytes <= 99 * 1024, "one CTA's shared memory on sm_120");
        static const cudaError_t configured = cudaFuncSetAttribute(
            qsa_prompt_kernel<Storage, Stages, Split, Mqa>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        require(configured == cudaSuccess, "cannot reserve the kernel's shared memory");
        const int columns = q.ne[2];
        const dim3 grid(static_cast<unsigned>(columns), static_cast<unsigned>(g.kv_heads));
        qsa_prompt_kernel<Storage, Stages, Split, Mqa><<<grid, PromptShape<Storage>::Warps * 32, bytes, stream>>>(
            static_cast<const bf16*>(q.data), g.heads, g.kv_heads, layer.kv.k_pages.data, layer.kv.v_pages.data,
            layer.kv.k_scale_pages.data, layer.kv.v_scale_pages.data,
            static_cast<const std::int32_t*>(batch.block_tables.data), batch.block_tables.ne[0],
            static_cast<const std::int32_t*>(batch.table_rows.data),
            static_cast<const std::int32_t*>(batch.positions.data), batch.width, g.ratio, selected, counts,
            g.budget / g.ratio, scale, static_cast<bf16*>(out.data), layer.spaces, vq);
    };
    const auto run = [&]<int Stages, bool Split>() {
        if (g.ratio == 1) {
            dispatch.template operator()<Stages, Split, true>();
        } else {
            dispatch.template operator()<Stages, Split, false>();
        }
    };
    // One stage where two CTAs fit an SM and the call fills a wave: the second CTA's warps hide each
    // tile's gather better than a second stage does (26-41 % faster at 86-512 columns, design
    // §19.3.15). Narrower calls, and storages whose stages and value tile keep one CTA per SM, keep
    // two stages.
    static const int sms = [] {
        int device = 0, count = 0;
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || count <= 0) {
            throw std::runtime_error("qsa prompt: cannot query the multiprocessor count");
        }
        return count;
    }();
    // The one-stage calls of the scalar storages may take the split stage (qsa_prompt_split), which gives the
    // same bits.
    constexpr bool two_ctas = 2 * (prompt_smem_bytes<Storage, 1>() + 1024) <= 100 * 1024;
    if (two_ctas && q.ne[2] * g.kv_heads >= sms) {
        if constexpr (two_ctas && PromptShape<Storage>::Vq == 0 && !Stage<Storage>::Packed) {
            if (qsa_prompt_split(Storage) && vq.tags == nullptr) {
                run.template operator()<1, true>();
            } else {
                run.template operator()<1, false>();
            }
        } else {
            run.template operator()<1, false>();
        }
    } else {
        run.template operator()<2, false>();
    }
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) { throw std::runtime_error(std::string("qsa prompt attention: ") + cudaGetErrorString(error)); }
}

} // namespace

bool qsa_prompt_supported(const QsaKVLayer& layer, const QsaGeometry& geometry) {
    if (geometry.ratio == 1 && (geometry.heads != kRows || geometry.kv_heads != 1)) { return false; }
    switch (layer.kv.storage) {
    case KvCacheStorage::BFloat16:
    case KvCacheStorage::Bf16Packed:
    case KvCacheStorage::Int8Group64:
    case KvCacheStorage::Fp8E4M3Row256:
    case KvCacheStorage::Nvfp4Group16:
    case KvCacheStorage::Fp8KeyNvfp4Value:
    case KvCacheStorage::Q4KeyVq2Value:
        return geometry.head_dim == kD && geometry.kv_heads > 0 && geometry.heads / geometry.kv_heads <= kRows;
    default:
        return false;
    }
}

void qsa_prompt_attention(const Tensor& q, const QsaKVLayer& layer, const QsaBatch& batch,
                          const QsaGeometry& geometry, float scale, const std::int32_t* selected,
                          const std::int32_t* counts, Tensor& out, cudaStream_t stream, const QsaVqWindow& vq) {
    require(qsa_prompt_supported(layer, geometry), "the prompt route does not serve this layer");
    if (qsa_prompt_shared_supported(layer, geometry)) {
        qsa_prompt_shared_attention(q, layer, batch, geometry, scale, selected, counts, out, stream);
        return;
    }
    switch (layer.kv.storage) {
    case KvCacheStorage::Bf16Packed:
        launch<KvCacheStorage::Bf16Packed>(q, layer, batch, geometry, scale, selected, counts, out, stream, vq);
        break;
    case KvCacheStorage::Int8Group64:
        launch<KvCacheStorage::Int8Group64>(q, layer, batch, geometry, scale, selected, counts, out, stream, vq);
        break;
    case KvCacheStorage::Fp8E4M3Row256:
        launch<KvCacheStorage::Fp8E4M3Row256>(q, layer, batch, geometry, scale, selected, counts, out, stream, vq);
        break;
    case KvCacheStorage::Nvfp4Group16:
        launch<KvCacheStorage::Nvfp4Group16>(q, layer, batch, geometry, scale, selected, counts, out, stream, vq);
        break;
    case KvCacheStorage::Fp8KeyNvfp4Value:
        launch<KvCacheStorage::Fp8KeyNvfp4Value>(q, layer, batch, geometry, scale, selected, counts, out, stream, vq);
        break;
    case KvCacheStorage::Q4KeyVq2Value:
        launch<KvCacheStorage::Q4KeyVq2Value>(q, layer, batch, geometry, scale, selected, counts, out, stream, vq);
        break;
    default:
        launch<KvCacheStorage::BFloat16>(q, layer, batch, geometry, scale, selected, counts, out, stream, vq);
        break;
    }
}

namespace {

// qsa_prompt_force's variant: -1 by storage.
std::atomic<int>& forced_variant() {
    static std::atomic<int> state{-1};
    return state;
}

} // namespace

bool qsa_prompt_split(KvCacheStorage storage) {
    const int forced = forced_variant().load(std::memory_order_relaxed);
    if (forced >= 0) { return forced != 0; }
    return storage == KvCacheStorage::BFloat16 || storage == KvCacheStorage::Fp8E4M3Row256;
}

void qsa_prompt_force(int variant) {
    if (variant < -1 || variant > 1) { throw std::invalid_argument("qsa_prompt_force: -1, 0 or 1"); }
    forced_variant().store(variant, std::memory_order_relaxed);
}

int qsa_prompt_forced() { return forced_variant().load(std::memory_order_relaxed); }

} // namespace infernix::ops::detail
