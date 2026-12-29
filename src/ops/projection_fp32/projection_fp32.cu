#include "infernix/ops/projection_fp32.h"
#include "ops/projection_fp32/projection_fp32_route.h"
#include "ops/projection_fp32/projection_fp32_mma.h"
#include "ops/projection_fp32/projection_fp32_p12.h"
#include "ops/projection_fp32/projection_fp32_q8_mma.h"
#include "ops/common/bytes.cuh"
#include "ops/common/memory.cuh"
#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/lora/lora_device.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kThreads     = 256;
constexpr int kWarps       = kThreads / 32;
constexpr int kRowsPerWarp = 4;
constexpr int kRowsPerCta  = kWarps * kRowsPerWarp;
constexpr int kColumns     = 8; // columns staged per CTA
// The widest call on the one-row-per-warp mapping (two column groups at 9-16: a verification round of up to 16
// columns keeps its routers' latency of one DRAM trip). Qwen4-35B-A3B's [257, 2048] routers at 16 columns, 25.5 us
// a call on the four-rows-per-warp mapping -> 16.7 on this one (13.0 at 8 columns; nsys node traces of eight-row
// rounds, kernel spans with their PDL wait, RTX 5090, 2026-12-06).
constexpr int kNarrowMaxColumns = 2 * kColumns;
constexpr int kMaxSegments = 4;
constexpr int kMaxK        = 3072;
constexpr int kMaxLaneChunks = kMaxK / 8 / 32; // 8-element chunks one lane reads per row
constexpr int kMaxStaged     = kColumns * kMaxK * static_cast<int>(sizeof(bf16)); // above the 32 KiB a kernel may use without asking

struct Segments {
    const bf16* data[kMaxSegments];
    int begin[kMaxSegments + 1]; // first output row of each segment, then the total
    int count;
};

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("projection_fp32: ") + message); }
}

bool aligned16(const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; }

// The total row count. Segment fields are read at compile-time indices only: a runtime index into
// the kernel parameter would copy it to local memory and put a local load before the weight loads.
__device__ __forceinline__ int total_rows(const Segments& segments) {
    int rows = segments.begin[1];
#pragma unroll
    for (int s = 2; s <= kMaxSegments; ++s) {
        if (s == segments.count) { rows = segments.begin[s]; }
    }
    return rows;
}

// Issues lane `lane`'s chunk loads of `row` (chunks lane, lane + 32, ...) into `loaded`.
__device__ __forceinline__ void load_row(const Segments& segments, int row, int k, int chunks, int lane,
                                         uint4 (&loaded)[kMaxLaneChunks]) {
    const bf16* data = segments.data[0];
    int begin        = 0;
#pragma unroll
    for (int s = 1; s < kMaxSegments; ++s) {
        if (s < segments.count && row >= segments.begin[s]) {
            data  = segments.data[s];
            begin = segments.begin[s];
        }
    }
    const auto* w = reinterpret_cast<const uint4*>(data + static_cast<std::size_t>(row - begin) * k);
#pragma unroll
    for (int i = 0; i < kMaxLaneChunks; ++i) {
        const int chunk = lane + 32 * i;
        if (chunk < chunks) { loaded[i] = w[chunk]; }
    }
}

// Warp w of a CTA owns rows first + w, first + w + Warps, ...; lane l accumulates the 8-element
// chunks l, l + 32, ... in order and the warp reduces by a fixed butterfly, so an output's bits
// depend only on K. A lane issues all of a row's chunk loads before its FMAs, and the first row's
// loads before x is staged, so the weights' DRAM trip overlaps the staging instead of following
// it. Decode and verification widths (up to kNarrowMaxColumns) give each warp one row (Threads = 128,
// RowsPerWarp = 1: 129 CTAs for a 513-row router instead of 17), so a router's latency is one DRAM
// round trip instead of ~40; wider calls keep four rows per warp, which stages x in fewer CTAs. Both
// mappings produce the same bits.
// The adapter instance (Lora a device addend, one row a warp) adds the canonical term to its adapted rows' sums: the
// warp stages its row's B before the PDL wait (rows of unadapted segments none) and reads U's columns at the end.
template <int Threads, int RowsPerWarp, class Lora = detail::LoraNone>
__global__ void __launch_bounds__(Threads)
    projection_kernel(const bf16* __restrict__ x, int k, int columns, Segments segments, float* __restrict__ out,
                      Lora lora = {}) {
    constexpr int Warps = Threads / 32;
    // 16-byte x chunks of the CTA's columns, as one unrolled batch of at most this many per thread.
    constexpr int kStagePerThread = (kColumns * kMaxK / 8 + Threads - 1) / Threads;
    extern __shared__ uint4 staged[];
    const int first_column = blockIdx.y * kColumns;
    const int count        = min(kColumns, columns - first_column);
    const int chunks       = k / 8;
    const int rows         = total_rows(segments);
    const int lane         = threadIdx.x % 32;
    const int first_row    = blockIdx.x * (Warps * RowsPerWarp) + threadIdx.x / 32;
    uint4 loaded[kMaxLaneChunks];
    if (first_row < rows) { load_row(segments, first_row, k, chunks, lane, loaded); }
    [[maybe_unused]] int term_rows[1] = {-1};
    [[maybe_unused]] detail::LoraWarpStageB<1, detail::kLoraStageRank<Lora>>* lora_stage = nullptr;
    if constexpr (detail::kLoraTerm<Lora>) {
        static_assert(RowsPerWarp == 1, "the adapter instance has one row a warp");
        __shared__ detail::LoraWarpStageB<1, detail::kLoraStageRank<Lora>> lora_stages[Warps];
        lora_stage = &lora_stages[threadIdx.x / 32];
        if (first_row < rows && lora.offset_of(lora.segment_of(first_row)) >= 0) { term_rows[0] = first_row; }
        detail::lora_stage_warp_b(lora, term_rows, *lora_stage);
    }
    // Launched as a programmatic dependent: the weights are immutable, so their loads precede the wait.
    pdl::enter();
    // The CTA's columns of x are contiguous, so chunk i of the staging is chunk i of x from there.
    const auto* xs = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(first_column) * k);
#pragma unroll
    for (int u = 0; u < kStagePerThread; ++u) {
        const int i = static_cast<int>(threadIdx.x) + u * Threads;
        if (i < count * chunks) {
            const auto dst = static_cast<unsigned>(__cvta_generic_to_shared(staged + i));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(xs + i) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    for (int r = 0; r < RowsPerWarp; ++r) {
        const int row = first_row + r * Warps;
        if (row >= rows) { return; }
        if (r > 0) { load_row(segments, row, k, chunks, lane, loaded); }
        float sums[kColumns] = {};
#pragma unroll
        for (int i = 0; i < kMaxLaneChunks; ++i) {
            const int chunk = lane + 32 * i;
            if (chunk >= chunks) { break; }
            const uint4 packed = loaded[i];
            const bf16* wv     = reinterpret_cast<const bf16*>(&packed);
            float wf[8];
            for (int i = 0; i < 8; ++i) { wf[i] = __bfloat162float(wv[i]); }
            for (int column = 0; column < kColumns; ++column) {
                if (column < count) {
                    const uint4 xp = staged[column * chunks + chunk];
                    const bf16* xv = reinterpret_cast<const bf16*>(&xp);
                    for (int i = 0; i < 8; ++i) { sums[column] = fmaf(wf[i], __bfloat162float(xv[i]), sums[column]); }
                }
            }
        }
        [[maybe_unused]] float add[1][kColumns];
        [[maybe_unused]] bool has[1];
        if constexpr (detail::kLoraTerm<Lora>) {
            detail::lora_warp_rows_b_staged<1, kColumns>(lora, term_rows, first_column, first_column + count, add, has,
                                                         *lora_stage);
        }
        for (int column = 0; column < kColumns; ++column) {
            float v = sums[column];
            for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFU, v, offset); }
            if constexpr (detail::kLoraTerm<Lora>) { v = detail::lora_add(v, add[0][column], has[0]); }
            if (lane == 0 && column < count) {
                out[static_cast<std::size_t>(first_column + column) * rows + row] = v;
            }
        }
    }
}

// Wide calls (prefill chunks). The narrow mapping re-reads a CTA's weight rows for every eight
// columns and reads nine 16-byte words per 64 FMAs: a 4K-token router call takes ~0.75 ms at
// ~14 TFLOP/s. Here a CTA owns a kWideRows x kWideColumns output tile and walks K in slices of 256
// elements, which is exactly one 8-element chunk per lane: in slice s lane l handles chunk
// 32 s + l, the narrow kernels' l-th lane partial in the same order. Each slice's weight rows and
// x columns are staged with cp.async (double-buffered); a warp owns a 4-row x 8-column sub-tile, so
// a lane loads 12 16-byte words per 256 FMAs. After the last slice each warp reduces its partials
// by the same butterfly, so the bits equal the narrow kernels' (an output's summation still
// depends only on K).
// 512 threads: a lane's 32 accumulators and 32 widened weights need more than the 64 registers a
// 1,024-thread CTA allows (that version spilled and ran at 1.6 ms).
constexpr int kWideRows        = 32; // output rows per CTA
constexpr int kWideColumns     = 16; // output columns per CTA
constexpr int kWideTileRows    = 4;  // per warp
constexpr int kWideTileColumns = 8;
constexpr int kWideRowWarps    = kWideRows / kWideTileRows;       // 8
constexpr int kWideColumnWarps = kWideColumns / kWideTileColumns; // 2
constexpr int kWideThreads     = kWideRowWarps * kWideColumnWarps * 32;
constexpr int kSliceChunks     = 32; // chunks per K slice: one per lane
constexpr int kStageWords      = (kWideRows + kWideColumns) * kSliceChunks; // 16-byte words per stage
constexpr int kWideSharedBytes = 2 * kStageWords * 16;
constexpr int kWideMinColumns  = 64; // narrower calls keep the narrow mapping (same bits)
static_assert(kWideThreads == 512 && kStageWords % kWideThreads == 0);

// The address of chunk `chunk` (8 elements) of output row `row`.
__device__ __forceinline__ const uint4* row_chunk(const Segments& segments, int row, int k, int chunk) {
    const bf16* data = segments.data[0];
    int begin        = 0;
#pragma unroll
    for (int s = 1; s < kMaxSegments; ++s) {
        if (s < segments.count && row >= segments.begin[s]) {
            data  = segments.data[s];
            begin = segments.begin[s];
        }
    }
    return reinterpret_cast<const uint4*>(data + static_cast<std::size_t>(row - begin) * k) + chunk;
}

__device__ __forceinline__ void widen8(const uint4& packed, float (&out)[8]) {
    const auto* v = reinterpret_cast<const bf16*>(&packed);
#pragma unroll
    for (int i = 0; i < 8; ++i) { out[i] = __bfloat162float(v[i]); }
}

// 16 bytes from `src` to shared `dst`, or zeros when `valid` is false (src is then not read).
__device__ __forceinline__ void stage16(uint4* dst, const void* src, bool valid) {
    const auto d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

// row_block_offset: the first row block (router-mma computes the rows before it on tensor cores).
// Nano's 512 x 3072 router has one segment, full row tiles and twelve full K
// slices. Resolve its weight addresses without testing segments or padding.
template <bool FullRouter>
__global__ void __launch_bounds__(kWideThreads, 1)
    projection_wide_kernel(const bf16* __restrict__ x, int k, int columns, Segments segments, float* __restrict__ out,
                           int row_block_offset) {
    extern __shared__ uint4 stage[]; // [2][rows then columns][kSliceChunks]
    if constexpr (FullRouter) { k = 3072; }
    const int chunks       = k / 8;
    const int slices       = (chunks + kSliceChunks - 1) / kSliceChunks;
    const int rows         = total_rows(segments);
    const int first_row    = (static_cast<int>(blockIdx.x) + row_block_offset) * kWideRows;
    const int first_column = static_cast<int>(blockIdx.y) * kWideColumns;
    const auto issue = [&](int slice, int buffer) {
        uint4* base = stage + buffer * kStageWords;
#pragma unroll
        for (int u = 0; u < kStageWords / kWideThreads; ++u) {
            const int i     = static_cast<int>(threadIdx.x) + u * kWideThreads;
            const int line  = i / kSliceChunks;
            const int chunk = slice * kSliceChunks + i % kSliceChunks;
            if (line < kWideRows) {
                const int row = first_row + line;
                if constexpr (FullRouter) {
                    stage16(base + i, segments.data[0] + row * k + 8 * chunk, true);
                } else {
                    const bool valid = row < rows && chunk < chunks;
                    stage16(base + i, valid ? static_cast<const void*>(row_chunk(segments, row, k, chunk)) : x, valid);
                }
            } else {
                const int column = first_column + line - kWideRows;
                const bool valid = column < columns && chunk < chunks;
                stage16(base + i, valid ? static_cast<const void*>(x + static_cast<std::size_t>(column) * k + 8 * chunk) : x,
                        valid);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
    const int r0 = (warp % kWideRowWarps) * kWideTileRows;
    const int c0 = (warp / kWideRowWarps) * kWideTileColumns;
    float sums[kWideTileRows][kWideTileColumns] = {};
    issue(0, 0);
#pragma unroll 1
    for (int s = 0; s < slices; ++s) {
        if (s + 1 < slices) {
            issue(s + 1, (s + 1) & 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();
        if (s * kSliceChunks + lane < chunks) { // the narrow kernels' loop ends at the last chunk too
            const uint4* base = stage + (s & 1) * kStageWords;
            float wf[kWideTileRows][8];
#pragma unroll
            for (int r = 0; r < kWideTileRows; ++r) { widen8(base[(r0 + r) * kSliceChunks + lane], wf[r]); }
#pragma unroll
            for (int c = 0; c < kWideTileColumns; ++c) {
                float xf[8];
                widen8(base[(kWideRows + c0 + c) * kSliceChunks + lane], xf);
#pragma unroll
                for (int r = 0; r < kWideTileRows; ++r) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) { sums[r][c] = fmaf(wf[r][i], xf[i], sums[r][c]); }
                }
            }
        }
        __syncthreads(); // the next iteration's issue overwrites this buffer
    }
#pragma unroll
    for (int r = 0; r < kWideTileRows; ++r) {
        const int row = first_row + r0 + r;
#pragma unroll
        for (int c = 0; c < kWideTileColumns; ++c) {
            const int column = first_column + c0 + c;
            float v          = sums[r][c];
            for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFU, v, offset); }
            if (lane == 0 && row < rows && column < columns) { out[static_cast<std::size_t>(column) * rows + row] = v; }
        }
    }
}

// The q8_g32_fp16 form: row r's codes start at r * padded_k, its FP16 scales at r * padded_k / 32.
// Lane l reads the same 8-element chunks as the BF16 form, decodes each weight exactly and
// accumulates in the same order.
__global__ void projection_q8_kernel(const bf16* __restrict__ x, int k, int padded_k, int columns, int rows,
                                     const std::int8_t* __restrict__ codes, const __half* __restrict__ scales,
                                     float* __restrict__ out) {
    extern __shared__ uint4 staged[];
    const int first_column = blockIdx.y * kColumns;
    const int count        = min(kColumns, columns - first_column);
    const int chunks       = k / 8;
    for (int i = threadIdx.x; i < count * chunks; i += blockDim.x) {
        const int column = i / chunks, chunk = i % chunks;
        staged[column * chunks + chunk] =
            reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(first_column + column) * k)[chunk];
    }
    __syncthreads();
    const int lane = threadIdx.x % 32;
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int row = blockIdx.x * kRowsPerCta + r * kWarps + threadIdx.x / 32;
        if (row >= rows) { return; }
        const auto* w      = reinterpret_cast<const uint2*>(codes + static_cast<std::size_t>(row) * padded_k);
        const __half* srow = scales + static_cast<std::size_t>(row) * (padded_k / 32);
        float sums[kColumns] = {};
        for (int chunk = lane; chunk < chunks; chunk += 32) {
            // Read once per call (a full-vocabulary head is 636 MB): it leaves L2 first.
            const uint2 packed = ld_nc_na_evict_first(w + chunk);
            const float scale  = __half2float(srow[chunk / 4]);
            float wf[8];
            for (int i = 0; i < 8; ++i) { wf[i] = static_cast<float>(signed_byte_of(packed, i)) * scale; }
            for (int column = 0; column < kColumns; ++column) {
                if (column < count) {
                    const uint4 xp = staged[column * chunks + chunk];
                    const bf16* xv = reinterpret_cast<const bf16*>(&xp);
                    for (int i = 0; i < 8; ++i) { sums[column] = fmaf(wf[i], __bfloat162float(xv[i]), sums[column]); }
                }
            }
        }
        for (int column = 0; column < kColumns; ++column) {
            float v = sums[column];
            for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFU, v, offset); }
            if (lane == 0 && column < count) {
                out[static_cast<std::size_t>(first_column + column) * rows + row] = v;
            }
        }
    }
}

// The q4_g64_fp16 form: row r's two's-complement nibbles start at r * padded_k / 2 (low nibble
// first), its FP16 scales at r * padded_k / 64. Same chunks and order as the other forms.
__global__ void projection_q4_kernel(const bf16* __restrict__ x, int k, int padded_k, int columns, int rows,
                                     const std::uint8_t* __restrict__ codes, const __half* __restrict__ scales,
                                     float* __restrict__ out) {
    extern __shared__ uint4 staged[];
    const int first_column = blockIdx.y * kColumns;
    const int count        = min(kColumns, columns - first_column);
    const int chunks       = k / 8;
    for (int i = threadIdx.x; i < count * chunks; i += blockDim.x) {
        const int column = i / chunks, chunk = i % chunks;
        staged[column * chunks + chunk] =
            reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(first_column + column) * k)[chunk];
    }
    __syncthreads();
    const int lane = threadIdx.x % 32;
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int row = blockIdx.x * kRowsPerCta + r * kWarps + threadIdx.x / 32;
        if (row >= rows) { return; }
        const auto* w      = reinterpret_cast<const std::uint32_t*>(codes + static_cast<std::size_t>(row) * (padded_k / 2));
        const __half* srow = scales + static_cast<std::size_t>(row) * (padded_k / 64);
        float sums[kColumns] = {};
        for (int chunk = lane; chunk < chunks; chunk += 32) {
            const std::uint32_t packed = w[chunk];
            const float scale          = __half2float(srow[chunk / 8]);
            float wf[8];
            for (int i = 0; i < 8; ++i) {
                const int u = static_cast<int>((packed >> (4 * i)) & 0xFU);
                wf[i]       = static_cast<float>(u >= 8 ? u - 16 : u) * scale;
            }
            for (int column = 0; column < kColumns; ++column) {
                if (column < count) {
                    const uint4 xp = staged[column * chunks + chunk];
                    const bf16* xv = reinterpret_cast<const bf16*>(&xp);
                    for (int i = 0; i < 8; ++i) { sums[column] = fmaf(wf[i], __bfloat162float(xv[i]), sums[column]); }
                }
            }
        }
        for (int column = 0; column < kColumns; ++column) {
            float v = sums[column];
            for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFU, v, offset); }
            if (lane == 0 && column < count) {
                out[static_cast<std::size_t>(first_column + column) * rows + row] = v;
            }
        }
    }
}

// Tall projections (vocabulary heads, ~250K rows) at verification widths. The narrow mapping stages
// eight columns per CTA, so 9..16 columns read every weight twice, and it gives each warp one row at a
// time, so each staged x chunk is widened again for every row: the BF16 head [248320, 2560] took
// 1.04 ms at 8 columns and 1.5 ms at 9-16 against a 0.71 ms DRAM floor. Here a CTA stages all of a
// call's columns (up to 16) once, each warp preloads all of its two rows' chunks before the first FMA,
// and each x chunk is widened once for both rows. Lane l still accumulates chunks l, l + 32, ... in
// order per (row, column) and the warp reduces by the same butterfly, so the bits equal the narrow
// kernels' at every width.
constexpr int kTallThreads     = 256;
constexpr int kTallWarps       = kTallThreads / 32;
constexpr int kTallRowsPerWarp = 2;
constexpr int kTallMaxColumns  = 16;
constexpr int kTallMinRows     = 32768;
// From these widths the tall mapping is faster (RTX 5090, [248320, 2560], 2026-10-08): BF16 840 vs
// 1043 us at 8 columns and 869 vs 1500 at 9; q8_g32_fp16 841 vs 1209 at 9 but slower up to 8
// (799 vs 762), where the narrow mapping stays near the DRAM floor.
constexpr int kTallMinColumnsBf16 = 8;
constexpr int kTallMinColumnsQ8   = 9;
constexpr std::size_t kTallMaxSharedBytes = static_cast<std::size_t>(kTallMaxColumns) * kMaxK * sizeof(bf16);

// ld_nc_na_evict_first (ops/common/memory.cuh) for 16 bytes: a BF16 head's chunks.
__device__ __forceinline__ uint4 ld_nc_na_evict_first_v4(const void* ptr) {
    std::uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    uint4 value;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
        : "l"(ptr), "l"(policy));
    return value;
}

// The tall codecs' weights are a vocabulary head's, read once per call: their loads leave L2 first (the
// narrow q8 kernel's evict-first, design §19.3.20d), so the head does not push out the next round's L2 data
// (against plain loads: Dense8 DFlash2 decode, which verifies 8 columns through the q8 head, 1.000x, 2026-10-27).
struct TallBf16 {
    Segments segments;
    int k;
    using Chunk = uint4;
    __device__ Chunk load(int row, int chunk) const {
        return ld_nc_na_evict_first_v4(row_chunk(segments, row, k, chunk));
    }
    __device__ static void decode(const Chunk& c, float (&w)[8]) { widen8(c, w); }
};

struct TallQ8 {
    const std::int8_t* codes;
    const __half* scales;
    int padded_k;
    struct Chunk {
        uint2 code;
        float scale;
    };
    __device__ Chunk load(int row, int chunk) const {
        const auto* p = reinterpret_cast<const uint2*>(codes + static_cast<std::size_t>(row) * padded_k) + chunk;
        return {ld_nc_na_evict_first(p), __half2float(scales[static_cast<std::size_t>(row) * (padded_k / 32) + chunk / 4])};
    }
    __device__ static void decode(const Chunk& c, float (&w)[8]) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { w[i] = static_cast<float>(signed_byte_of(c.code, i)) * c.scale; }
    }
};

template <class Codec>
__global__ void __launch_bounds__(kTallThreads, 1)
    projection_tall_kernel(const bf16* __restrict__ x, int k, int columns, int rows, Codec codec,
                           float* __restrict__ out) {
    extern __shared__ uint4 staged[]; // [columns][chunks]
    const int chunks    = k / 8;
    const int lane      = static_cast<int>(threadIdx.x) % 32;
    const int first_row = (static_cast<int>(blockIdx.x) * kTallWarps + static_cast<int>(threadIdx.x) / 32) *
                          kTallRowsPerWarp;
    // 1. Every chunk of both rows, before x is staged.
    typename Codec::Chunk w[kTallRowsPerWarp][kMaxLaneChunks];
#pragma unroll
    for (int r = 0; r < kTallRowsPerWarp; ++r) {
        const int row = min(first_row + r, rows - 1);
#pragma unroll
        for (int i = 0; i < kMaxLaneChunks; ++i) {
            const int chunk = lane + 32 * i;
            if (chunk < chunks) { w[r][i] = codec.load(row, chunk); }
        }
    }
    for (int i = static_cast<int>(threadIdx.x); i < columns * chunks; i += kTallThreads) {
        const auto dst = static_cast<unsigned>(__cvta_generic_to_shared(staged + i));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(reinterpret_cast<const uint4*>(x) + i)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    // 2. Per chunk in lane order: widen both rows' weights, then each column's x once.
    float sums[kTallRowsPerWarp][kTallMaxColumns] = {};
#pragma unroll
    for (int i = 0; i < kMaxLaneChunks; ++i) {
        const int chunk = lane + 32 * i;
        if (chunk >= chunks) { break; }
        float wf[kTallRowsPerWarp][8];
#pragma unroll
        for (int r = 0; r < kTallRowsPerWarp; ++r) { Codec::decode(w[r][i], wf[r]); }
#pragma unroll
        for (int column = 0; column < kTallMaxColumns; ++column) {
            if (column < columns) {
                float xf[8];
                widen8(staged[column * chunks + chunk], xf);
#pragma unroll
                for (int r = 0; r < kTallRowsPerWarp; ++r) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) { sums[r][column] = fmaf(wf[r][j], xf[j], sums[r][column]); }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kTallRowsPerWarp; ++r) {
        const int row = first_row + r;
#pragma unroll
        for (int column = 0; column < kTallMaxColumns; ++column) {
            if (column < columns) {
                float v = sums[r][column];
                for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFU, v, offset); }
                if (lane == 0 && row < rows) { out[static_cast<std::size_t>(column) * rows + row] = v; }
            }
        }
    }
}

template <class Codec>
void launch_tall(const Tensor& x, int k, int columns, int rows, const Codec& codec, Tensor& out, cudaStream_t stream) {
    static const bool configured = [] {
        return cudaFuncSetAttribute(projection_tall_kernel<Codec>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(kTallMaxSharedBytes)) == cudaSuccess;
    }();
    require(configured, "the tall kernel's shared memory could not be configured");
    const int rows_per_cta   = kTallWarps * kTallRowsPerWarp;
    const std::size_t staged = static_cast<std::size_t>(columns) * k * sizeof(bf16);
    projection_tall_kernel<Codec><<<(rows + rows_per_cta - 1) / rows_per_cta, kTallThreads, staged, stream>>>(
        static_cast<const bf16*>(x.data), k, columns, rows, codec, static_cast<float*>(out.data));
}

// BF16 vocabulary heads at 1..16 columns: the tensor-core mapping, one route for every width, at the
// DRAM floor (701-708 us for [248320, 2560] at 1..16 columns, 2026-10-08).
bool mma_route(int rows, int columns, bool supported, detail::ProjectionRoute route) {
    if (route == detail::ProjectionRoute::Mma) {
        require(supported, "the tensor-core mapping does not serve this problem");
        return true;
    }
    return route == detail::ProjectionRoute::Automatic && supported && rows >= kTallMinRows &&
           columns <= detail::kProjectionMmaMaxColumns;
}

bool tall_route(int rows, int columns, int min_columns, detail::ProjectionRoute route) {
    if (route == detail::ProjectionRoute::Tall) { return true; }
    if (route == detail::ProjectionRoute::Narrow) { return false; }
    return rows >= kTallMinRows && columns >= min_columns && columns <= kTallMaxColumns;
}

} // namespace

void projection_fp32(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    if (weight.qtype == QType::BF16_P12) {
        require(x.data != nullptr && x.dtype == DType::BF16 && x.is_contiguous() && x.ne[2] == 1 && x.ne[3] == 1 &&
                    aligned16(x.data),
                "x must be contiguous, 16-byte aligned BF16 [K, T]");
        require(out.data != nullptr && out.dtype == DType::FP32 && out.is_contiguous(), "out must be contiguous FP32");
        detail::projection_fp32_bf16_p12(x, weight, out, stream);
        return;
    }
    detail::projection_fp32_route(x, weight, out, detail::ProjectionRoute::Automatic, stream);
}

void projection_fp32(const Tensor& x, std::span<const Tensor* const> weights, Tensor& out,
                     cudaStream_t stream) {
    detail::projection_fp32_route(x, weights, out, detail::ProjectionRoute::Automatic, stream);
}

void projection_fp32_router_mma(const Tensor& x, std::span<const Tensor* const> weights, Tensor& out,
                                cudaStream_t stream) {
    require(x.data != nullptr && x.dtype == DType::BF16 && x.is_contiguous() && x.ne[2] == 1 && x.ne[3] == 1 &&
                aligned16(x.data),
            "x must be contiguous, 16-byte aligned BF16 [K, T]");
    require(out.data != nullptr && out.dtype == DType::FP32 && out.is_contiguous(), "out must be contiguous FP32");
    const int k = x.ne[0], columns = x.ne[1];
    require(k > 0 && k <= kMaxK && columns >= kWideMinColumns, "router-mma: K up to 3072 and at least 64 columns");
    require(!weights.empty() && weights.size() <= kMaxSegments, "between one and four weights");
    Segments segments{};
    segments.count = static_cast<int>(weights.size());
    int rows       = 0;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const Tensor& w = *weights[i];
        require(w.data != nullptr && w.dtype == DType::BF16 && w.is_contiguous() && w.ne[0] == k && w.ne[1] > 0 &&
                    w.ne[2] == 1 && w.ne[3] == 1 && aligned16(w.data),
                "each weight must be contiguous, 16-byte aligned BF16 [K, N]");
        segments.data[i]  = static_cast<const bf16*>(w.data);
        segments.begin[i] = rows;
        rows += w.ne[1];
    }
    segments.begin[segments.count] = rows;
    require(out.ne[0] == rows && out.ne[1] == columns && out.ne[2] == 1 && out.ne[3] == 1,
            "out must be FP32 [sum N, T]");
    const int first_rows = weights[0]->ne[1];
    require(detail::projection_fp32_bf16_wide_mma_supported(first_rows, k) && first_rows % kWideRows == 0,
            "router-mma: the first weight's rows and K must be multiples of 64");
    detail::projection_fp32_bf16_wide_mma(x, segments.data[0], first_rows, rows, static_cast<float*>(out.data), stream);
    if (rows > first_rows) {
        // The other weights' rows: the wide SIMT kernel's own bits, from the row block after the first weight.
        static const bool configured = [] {
            return cudaFuncSetAttribute(projection_wide_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        kWideSharedBytes) == cudaSuccess;
        }();
        require(configured, "the wide kernel's shared memory could not be configured");
        const int offset = first_rows / kWideRows;
        projection_wide_kernel<false><<<dim3((rows + kWideRows - 1) / kWideRows - offset, (columns + kWideColumns - 1) / kWideColumns),
                                 kWideThreads, kWideSharedBytes, stream>>>(
            static_cast<const bf16*>(x.data), k, columns, segments, static_cast<float*>(out.data), offset);
    }
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("projection_fp32_router_mma: ") + cudaGetErrorString(error));
    }
}

void detail::projection_fp32_route(const Tensor& x, const Weight& weight, Tensor& out, ProjectionRoute route,
                                   cudaStream_t stream) {
    require(x.data != nullptr && x.dtype == DType::BF16 && x.is_contiguous() && x.ne[2] == 1 && x.ne[3] == 1,
            "x must be contiguous BF16 [K, T]");
    require(out.data != nullptr && out.dtype == DType::FP32 && out.is_contiguous(), "out must be contiguous FP32");
    const int k = x.ne[0], columns = x.ne[1], rows = weight.n, padded_k = weight.padded_shape[1];
    require(k > 0 && k % 8 == 0 && k <= kMaxK && columns > 0, "K must be a multiple of 8 up to 3072");
    const bool q4 = weight.qtype == QType::Q4_G64_FP16;
    require((weight.qtype == QType::Q8_G32_FP16 || q4) && weight.layout == QuantLayout::RowSplit &&
                weight.qhigh == nullptr && weight.k == k && rows > 0 && padded_k >= k &&
                padded_k % (q4 ? 64 : 32) == 0 && weight.qdata != nullptr && weight.scales != nullptr &&
                aligned16(weight.qdata) && aligned16(x.data),
            "weight must be an aligned row-split q8_g32_fp16 or q4_g64_fp16 [N, K]");
    require(out.ne[0] == rows && out.ne[1] == columns && out.ne[2] == 1 && out.ne[3] == 1,
            "out must be FP32 [N, T]");
    const dim3 grid((rows + kRowsPerCta - 1) / kRowsPerCta, (columns + kColumns - 1) / kColumns);
    const std::size_t staged = static_cast<std::size_t>(std::min(kColumns, columns)) * k * sizeof(bf16);
    // A K 2,048 q8 vocabulary head (Qwen4-35B-A3B's [248320, 2048]) runs on BF16 tensor cores at every width
    // (projection_fp32_q8_mma.cu: each group's exact products summed in FP32, then its scale; other bits than the SIMT
    // kernels', column-invariant, within the same FP32 bound). Its call stays at the DRAM floor at every width (RTX
    // 5090, 2026-12-04: 324.7 / 325.6 / 327.5 us at 1 / 8 / 16 columns against the narrow and tall kernels' 303.6 /
    // 490.2 / 1,115.3); Qwen4-35B-A3B Dense8, INT8 KV, 16 x (512 + 256), two runs each: plain decode 15.30-15.31 ->
    // 15.30 s, DFlash2 one request 9.44-9.45 -> 9.34-9.38, four requests 4.971 -> 4.865-4.877. (Its first form, which
    // read each lane's MMA bytes directly, 32-byte pieces of eight rows a load, was 4-14 % slower in those runs.)
    static_assert(kTallMinRows == detail::kQ8MmaMinRows);
    if (!q4 && route == detail::ProjectionRoute::Automatic &&
        detail::projection_q8_mma_route_supported(rows, k, padded_k, columns)) {
        detail::projection_q8_mma(static_cast<const bf16*>(x.data), k, padded_k, columns, rows,
                                  static_cast<const std::int8_t*>(weight.qdata),
                                  static_cast<const __half*>(weight.scales), static_cast<float*>(out.data), stream);
    } else if (!q4 && columns <= kTallMaxColumns && tall_route(rows, columns, kTallMinColumnsQ8, route)) {
        launch_tall(x, k, columns, rows,
                    TallQ8{static_cast<const std::int8_t*>(weight.qdata), static_cast<const __half*>(weight.scales),
                           padded_k},
                    out, stream);
    } else if (q4) {
        projection_q4_kernel<<<grid, kThreads, staged, stream>>>(
            static_cast<const bf16*>(x.data), k, padded_k, columns, rows,
            static_cast<const std::uint8_t*>(weight.qdata), static_cast<const __half*>(weight.scales),
            static_cast<float*>(out.data));
    } else {
        projection_q8_kernel<<<grid, kThreads, staged, stream>>>(
            static_cast<const bf16*>(x.data), k, padded_k, columns, rows,
            static_cast<const std::int8_t*>(weight.qdata), static_cast<const __half*>(weight.scales),
            static_cast<float*>(out.data));
    }
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("projection_fp32 quantized: ") + cudaGetErrorString(error));
    }
}

void projection_fp32(const Tensor& x, std::span<const Tensor* const> weights, Tensor& out, const LoraAddend& lora,
                     cudaStream_t stream) {
    if (!lora.present()) {
        projection_fp32(x, weights, out, stream);
        return;
    }
    require(x.data != nullptr && x.dtype == DType::BF16 && x.is_contiguous() && x.ne[2] == 1 && x.ne[3] == 1,
            "x must be contiguous BF16 [K, T]");
    require(out.data != nullptr && out.dtype == DType::FP32 && out.is_contiguous(), "out must be contiguous FP32");
    const int k = x.ne[0], columns = x.ne[1];
    require(k > 0 && k % 8 == 0 && k <= kMaxK && columns > 0 && columns <= kProjectionFp32LoraMaxColumns,
            "a LoRA term needs K a multiple of 8 up to 3072 and 1-16 columns");
    require(!weights.empty() && weights.size() <= kMaxSegments, "between one and four weights");
    require(aligned16(x.data), "x must be 16-byte aligned");
    Segments segments{};
    segments.count = static_cast<int>(weights.size());
    int rows       = 0;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const Tensor& w = *weights[i];
        require(w.data != nullptr && w.dtype == DType::BF16 && w.is_contiguous() && w.ne[0] == k && w.ne[1] > 0 &&
                    w.ne[2] == 1 && w.ne[3] == 1 && aligned16(w.data),
                "each weight must be contiguous, 16-byte aligned BF16 [K, N]");
        segments.data[i]  = static_cast<const bf16*>(w.data);
        segments.begin[i] = rows;
        rows += w.ne[1];
    }
    segments.begin[segments.count] = rows;
    require(out.ne[0] == rows && out.ne[1] == columns && out.ne[2] == 1 && out.ne[3] == 1,
            "out must be FP32 [sum N, T]");
    // The calls projection_fp32 runs on the one-row-per-warp mapping (no tall or MMA route at these rows).
    require(rows < kTallMinRows && !(segments.count == 1 && detail::projection_fp32_bf16_mma_supported(rows, k, columns)),
            "a LoRA term's rows must take the one-row-per-warp mapping");
    validate_lora_addend(lora, rows, columns, 1); // a row a warp: any segment boundary (the router's score row 256)
    const std::size_t staged = static_cast<std::size_t>(std::min(kColumns, columns)) * k * sizeof(bf16);
    constexpr int threads = 128, rows_per_cta = threads / 32;
    detail::with_lora_term(&lora, 0, [&](auto term) {
        static const bool configured = cudaFuncSetAttribute(projection_kernel<threads, 1, decltype(term)>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxStaged) == cudaSuccess;
        require(configured, "the kernel's shared memory could not be configured");
        CUDA_CHECK(pdl::launch_consumer({dim3((rows + rows_per_cta - 1) / rows_per_cta, (columns + kColumns - 1) / kColumns),
                                         dim3(threads), staged, stream},
                                        projection_kernel<threads, 1, decltype(term)>, static_cast<const bf16*>(x.data),
                                        k, columns, segments, static_cast<float*>(out.data), term));
    });
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("projection_fp32 (LoRA): ") + cudaGetErrorString(error));
    }
}

void detail::projection_fp32_route(const Tensor& x, std::span<const Tensor* const> weights, Tensor& out,
                                   ProjectionRoute route, cudaStream_t stream) {
    require(x.data != nullptr && x.dtype == DType::BF16 && x.is_contiguous() && x.ne[2] == 1 && x.ne[3] == 1,
            "x must be contiguous BF16 [K, T]");
    require(out.data != nullptr && out.dtype == DType::FP32 && out.is_contiguous(), "out must be contiguous FP32");
    const int k = x.ne[0], columns = x.ne[1];
    require(k > 0 && k % 8 == 0 && k <= kMaxK && columns > 0, "K must be a multiple of 8 up to 3072");
    require(!weights.empty() && weights.size() <= kMaxSegments, "between one and four weights");
    require(aligned16(x.data), "x must be 16-byte aligned");
    Segments segments{};
    segments.count = static_cast<int>(weights.size());
    int rows       = 0;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const Tensor& w = *weights[i];
        require(w.data != nullptr && w.dtype == DType::BF16 && w.is_contiguous() && w.ne[0] == k && w.ne[1] > 0 &&
                    w.ne[2] == 1 && w.ne[3] == 1 && aligned16(w.data),
                "each weight must be contiguous, 16-byte aligned BF16 [K, N]");
        segments.data[i]  = static_cast<const bf16*>(w.data);
        segments.begin[i] = rows;
        rows += w.ne[1];
    }
    segments.begin[segments.count] = rows;
    require(out.ne[0] == rows && out.ne[1] == columns && out.ne[2] == 1 && out.ne[3] == 1,
            "out must be FP32 [sum N, T]");
    const std::size_t staged = static_cast<std::size_t>(std::min(kColumns, columns)) * k * sizeof(bf16);
    const dim3 column_groups(1, (columns + kColumns - 1) / kColumns);
    if (segments.count == 1 &&
        mma_route(rows, columns, detail::projection_fp32_bf16_mma_supported(rows, k, columns), route)) {
        detail::projection_fp32_bf16_mma(x, segments.data[0], rows, out, stream);
    } else if (columns <= kTallMaxColumns && tall_route(rows, columns, kTallMinColumnsBf16, route)) {
        launch_tall(x, k, columns, rows, TallBf16{segments, k}, out, stream);
    } else if (columns >= kWideMinColumns) {
        const auto launch = [&]<bool FullRouter>() {
            static const bool configured = cudaFuncSetAttribute(projection_wide_kernel<FullRouter>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kWideSharedBytes) == cudaSuccess;
            require(configured, "the wide kernel's shared memory could not be configured");
            const dim3 grid((rows + kWideRows - 1) / kWideRows, (columns + kWideColumns - 1) / kWideColumns);
            projection_wide_kernel<FullRouter><<<grid, kWideThreads, kWideSharedBytes, stream>>>(
                static_cast<const bf16*>(x.data), k, columns, segments, static_cast<float*>(out.data), 0);
        };
        if (segments.count == 1 && rows == 512 && k == 3072) { launch.operator()<true>(); }
        else { launch.operator()<false>(); }
    } else if (columns <= kNarrowMaxColumns) {
        constexpr int threads = 128, rows_per_warp = 1, rows_per_cta = threads / 32 * rows_per_warp;
        static const bool configured = cudaFuncSetAttribute(projection_kernel<threads, rows_per_warp>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxStaged) == cudaSuccess;
        require(configured, "the kernel's shared memory could not be configured");
        CUDA_CHECK(pdl::launch_consumer({dim3((rows + rows_per_cta - 1) / rows_per_cta, column_groups.y), dim3(threads),
                                         staged, stream},
                                        projection_kernel<threads, rows_per_warp>, static_cast<const bf16*>(x.data), k,
                                        columns, segments, static_cast<float*>(out.data), detail::LoraNone{}));
    } else {
        static const bool configured = cudaFuncSetAttribute(projection_kernel<kThreads, kRowsPerWarp>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxStaged) == cudaSuccess;
        require(configured, "the kernel's shared memory could not be configured");
        CUDA_CHECK(pdl::launch_consumer({dim3((rows + kRowsPerCta - 1) / kRowsPerCta, column_groups.y), dim3(kThreads),
                                         staged, stream},
                                        projection_kernel<kThreads, kRowsPerWarp>, static_cast<const bf16*>(x.data), k,
                                        columns, segments, static_cast<float*>(out.data), detail::LoraNone{}));
    }
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("projection_fp32: ") + cudaGetErrorString(error));
    }
}

} // namespace infernix::ops
