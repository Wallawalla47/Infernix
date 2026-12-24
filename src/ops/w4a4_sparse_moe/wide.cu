// Inkling 2's routed experts on the prompt route (include/infernix/ops/w4a4_sparse_moe.h moe_experts_prompt): the NVFP4
// layers as offloaded_sparse_moe's grouped block-scaled GEMM (ops/offloaded_sparse_moe/cuda/wide_expert.cuh, at
// Inkling's expert geometry) with this Op's own epilogues; the MXFP8 layers as this file's grouped block-scaled FP8
// GEMM (below).
//
//   plan       one CTA: each job's 64-entry tiles (128-entry from kTallTileColumns columns) and its record
//   gather x   every dispatched entry's A4(x) row (the MoE mixer's four-over-six codes and scales of its column) in the
//              GEMM's plane layout, in dispatch order
//   gate/up    grouped GEMM (ScheduleScaleTable: the producer warp's scale table and idle-column skipping; ScheduleWideTall
//              from kTallTileColumns columns: 128-column tiles over 192 weight rows, two thirds of the activation reads); epilogue
//              g, u = bf16(acc * rs), rs the header's NVFP4 row scale, h = the softcapped SwiGLU (two table reads of
//              Workspace::swiglu for the model's caps) times gamma into the entry's BF16 h row
//   h          a warp per entry: the row's amax, its four-over-six blocks (canon::four_over_six_block) into the h
//              plane, the amax for the down epilogue
//   down       grouped GEMM; epilogue y = bf16(acc * rs_h) into the entry's output row
//
// Every output depends on its own entry's rows and the expert's weights alone (an MMA's output element reads only its
// row and column, in one fixed K order), so a prompt column's outputs do not depend on the call's other columns.
//
// A16: the NVFP4 layers' experts run on BF16 activations (b16.cu) and the MXFP8 layers on this file's grouped W8A16 GEMM
// (mx_a16_math.cuh's block arithmetic: the narrow route's bits). A8: the NVFP4 layers' experts run on two-term FP4 rows of the BF16 x
// and h (below, the block-scaled GEMM over two A4 terms an element), the MXFP8 layers the checkpoint's. A4R3 (the 16-bit-class
// fast path of 16-bit prompts): the NVFP4 layers on three-term rows (the same GEMM over three terms an element), the MXFP8 layers
// A16's W8A16.

#include "infernix/ops/w4a4_sparse_moe.h"

#include "core/device.h"
#include "core/tma_descriptor_staging.cuh"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.cuh"
#include "ops/common/four_over_six.cuh"
#include "ops/w4a4_sparse_moe/expert_math.cuh"
#include "ops/w4a4_sparse_moe/mx_a16_math.cuh"
#include "ops/w4a4_sparse_moe/prompt_route.h"
#include "ops/w4a4_sparse_moe/swiglu_batch.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace infernix::ops::w4a4_moe {
namespace {

namespace wide = ::infernix::ops::offloaded_moe::wide;
using G        = ::infernix::ops::offloaded_moe::ExpertGeometry<2304, 1152>;

constexpr int kHidden       = 2304;
constexpr int kInter        = 1152;
constexpr int kXCodeBytes   = kHidden / 2;  // 1,152
constexpr int kXScaleBytes  = kHidden / 16; //   144
constexpr int kHCodeBytes   = kInter / 2;   //   576
constexpr int kHScaleMap    = 80;           // 72 scale bytes; the last 16-byte box reads 8 more inside the row
constexpr int kRowXBytes    = kHidden / 2 + kHidden / 16; // the MoE mixer's natural x row (codes, then scales)
constexpr int kTile         = wide::kTileColumns;         // 64
// Calls of this many columns or more take 128-column tiles of 192 weight rows (ScheduleWideTall; 2026-12-01, forward-test prompt calls, INT8 pools,
// the same hashes, experts in a call: 4,096 columns 55.7 -> 53.3 ms (against the 256-row tiles they replaced; 58.7 before those), 2,048 33.4 ->
// 31.8, 1,536 28.0 -> 26.7, 3,968 after 32,768 positions 54.3 -> 52.0; against the 64-column tiles 1,024 21.8 -> 21.1, 768 18.5 -> 18.2 with the call
// unchanged (0.05 %), 512 +0.5 %, 256 +2.7 %, 64 +10 %).
constexpr int kTallTileColumns = 1024;
constexpr int kPlanThreads  = 1024;
constexpr int kGatherThreads = 256;
constexpr int kHWarps       = 8;
static_assert(kPromptXRowBytes == kXCodeBytes + kXScaleBytes && kPromptHRowBytes == kHCodeBytes + kHScaleMap);
static_assert(kPromptXRowBytes % 16 == 0 && kPromptHRowBytes % 16 == 0);

void check_launch(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("w4a4_sparse_moe prompt ") + what + ": " + cudaGetErrorString(error));
    }
}

// Each job's Tile-entry tiles (job, first entry within the job) in job order, every job's record, and the one pass's
// tile range.
template <int Tile = kTile>
__global__ void __launch_bounds__(kPlanThreads)
    plan_kernel(Workspace ws, const std::uint8_t* records, std::uint64_t record_stride) {
    __shared__ int scan[kPlanThreads];
    const int tid  = static_cast<int>(threadIdx.x);
    const int jobs = *ws.job_count;
    int n          = 0;
    if (tid < jobs) {
        const int expert = ws.jobs[tid];
        n                = (ws.offsets[expert + 1] - ws.offsets[expert] + Tile - 1) / Tile;
        ws.job_records[tid] = records + static_cast<std::size_t>(expert) * record_stride;
    }
    scan[tid] = n;
    __syncthreads();
    for (int step = 1; step < kPlanThreads; step <<= 1) {
        const int add = tid >= step ? scan[tid - step] : 0;
        __syncthreads();
        scan[tid] += add;
        __syncthreads();
    }
    const int first = scan[tid] - n;
    for (int i = 0; i < n; ++i) {
        ws.tiles[2 * (first + i)]     = tid;
        ws.tiles[2 * (first + i) + 1] = i * Tile;
    }
    if (tid == kPlanThreads - 1) {
        ws.pass_tiles[0] = 0;
        ws.pass_tiles[1] = scan[tid];
        ws.pass_tiles[2] = ws.pass_tiles[3] = 0; // the grouped GEMMs' tiles handed out
    }
}

// The 16 E2M1 codes of a block (element order) as the plane's 8 bytes: byte j (j < 4) holds elements j and 4 + j,
// byte 4 + j elements 8 + j and 12 + j (wide_expert.cu quantize_kernel's packing).
__device__ __forceinline__ uint2 plane_codes(const std::uint8_t (&c)[16]) {
    unsigned low = 0, high = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        low |= (static_cast<unsigned>(c[j]) | (static_cast<unsigned>(c[4 + j]) << 4)) << (8 * j);
        high |= (static_cast<unsigned>(c[8 + j]) | (static_cast<unsigned>(c[12 + j]) << 4)) << (8 * j);
    }
    return make_uint2(low, high);
}

// Entry p's A4(x) row from its column's natural row (byte j of a block: elements 2j low, 2j + 1 high).
__global__ void __launch_bounds__(kGatherThreads)
    gather_x_kernel(const std::uint8_t* __restrict__ rows, Workspace ws, int entries) {
    constexpr int kBlocks = kHidden / 16;
    for (int task = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); task < entries * kBlocks;
         task += static_cast<int>(gridDim.x * blockDim.x)) {
        const int p = task / kBlocks, b = task % kBlocks;
        const int column = ws.entries[p] / kTopK;
        const std::uint8_t* src = rows + static_cast<std::size_t>(column) * kRowXBytes;
        const uint2 natural = *reinterpret_cast<const uint2*>(src + 8 * b);
        const unsigned words[2] = {natural.x, natural.y};
        std::uint8_t c[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned byte = (words[j / 4] >> (8 * (j % 4))) & 0xFFU;
            c[2 * j]     = static_cast<std::uint8_t>(byte & 0xFU);
            c[2 * j + 1] = static_cast<std::uint8_t>(byte >> 4);
        }
        std::uint8_t* dst = ws.x_plane + static_cast<std::size_t>(p) * kPromptXRowBytes;
        const int position = wide::plane_block(b);
        *reinterpret_cast<uint2*>(dst + 8 * position) = plane_codes(c);
        dst[kXCodeBytes + position]                    = src[kXCodeBytes + b];
    }
}

// rcp of a row scale (amax_row * amax_w) * rcp: 1 / (Unit * denominator), the activations' codes being in units of amax / Unit
// (1,536 = 6 x 256: four-over-six, detail::nvfp4_rcp; kTermsUnit: the two-term rows).
template <int Unit>
__device__ __forceinline__ float row_rcp(float denominator) {
    return canon::div_rn(1.0F, canon::mul_rn(static_cast<float>(Unit), denominator));
}

// swiglu_gate and swiglu_up of every BF16 input (65,536 entries each) for the exact softcaps 4 and 25: detail::swiglu_fast's factors,
// so a table read gives its bits (Workspace::swiglu: gate, then up).

__global__ void __launch_bounds__(1024) fill_swiglu_tables_kernel(float* tables) {
    const detail::SwigluCaps caps = detail::swiglu_caps(4.0F, 25.0F);
    const unsigned i              = blockIdx.x * 1024U + threadIdx.x;
    const float v                 = canon::bf16_to_f32(static_cast<std::uint16_t>(i));
    tables[i]                     = detail::swiglu_gate(v, caps);
    tables[65536U + i]            = detail::swiglu_up(v, caps);
}

__host__ __device__ __forceinline__ detail::SwigluTables swiglu_tables(const Workspace& ws) { return {ws.swiglu, ws.swiglu + 65536}; }

// g, u = bf16(acc * rs) (rs = (amax_x * amax_w) * rcp), h = swiglu(g, u) * gamma into the entry's BF16 h row.
// kLora: a call with low-rank terms on g and u, whose factors are formed for each pair (the tables' values).
template <bool Exact, int Unit = 1536, int BlockRows = wide::Schedule::kBlockRows, bool kLora = false>
struct GateUpEpilogue {
    const std::int32_t* entries;
    const float* x_amax;
    const float* gamma;
    const float* w_amax;
    const float* denominators;
    float gate_cap, up_cap;
    std::uint16_t* h;
    detail::SwigluTables tables; // Exact: every BF16 input's factors
    ExpertLoraHook lora{};       // kLora

    template <int T, int kRows>
    __device__ __forceinline__ void operator()(float (&acc)[T][kRows][4], const wide::TileContext& ctx) const {
        const float wa      = w_amax[2 * ctx.expert];
        const float rcp     = row_rcp<Unit>(denominators[0]);
        const detail::SwigluCaps caps = detail::swiglu_caps(gate_cap, up_cap);
        // Straight-line code for the thread's 2 T columns (the column's loads issued together, an idle column reading the
        // last one's), every pair's math interleaved, then the stores of the valid columns.
        int entry[T][2];
        float rs[T][2], gm[T][2];
#pragma unroll
        for (int m = 0; m < T; ++m) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int column = ctx.warp_m * 16 * T + m * 16 + ctx.group + 8 * half;
                entry[m][half]   = entries[ctx.first + min(column, ctx.columns - 1)];
            }
        }
#pragma unroll
        for (int m = 0; m < T; ++m) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                rs[m][half] = detail::nvfp4_row_scale(x_amax[entry[m][half] / kTopK], wa, rcp);
                gm[m][half] = gamma[entry[m][half]];
            }
        }
        // The thread's rows four at a time: a chunk's factors live together, not all kRows'.
        constexpr int kChunk = 4;
#pragma unroll
        for (int r0 = 0; r0 < kRows; r0 += kChunk) {
            std::uint16_t out[T][2][kChunk];
            if constexpr (Exact && !kLora) {
                // All loads before the first use: a chunk's factors overlap.
                float tg[T][2][kChunk], tu[T][2][kChunk];
#pragma unroll
                for (int m = 0; m < T; ++m) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
#pragma unroll
                        for (int r = 0; r < kChunk; ++r) {
                            const std::uint16_t gate = canon::f32_to_bf16_rn(canon::mul_rn(acc[m][r0 + r][2 * half], rs[m][half]));
                            const std::uint16_t up   = canon::f32_to_bf16_rn(canon::mul_rn(acc[m][r0 + r][2 * half + 1], rs[m][half]));
                            tg[m][half][r]           = tables.gate[gate];
                            tu[m][half][r]           = tables.up[up];
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < T; ++m) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
#pragma unroll
                        for (int r = 0; r < kChunk; ++r) {
                            out[m][half][r] = canon::f32_to_bf16_rn(
                                canon::mul_rn(canon::mul_rn(tg[m][half][r], tu[m][half][r]), gm[m][half]));
                        }
                    }
                }
            } else {
#pragma unroll
                for (int m = 0; m < T; ++m) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
#pragma unroll
                        for (int r = 0; r < kChunk; ++r) {
                            std::uint16_t gate = canon::f32_to_bf16_rn(canon::mul_rn(acc[m][r0 + r][2 * half], rs[m][half]));
                            std::uint16_t up   = canon::f32_to_bf16_rn(canon::mul_rn(acc[m][r0 + r][2 * half + 1], rs[m][half]));
                            detail::add_terms<kLora>(lora, entry[m][half], (ctx.row_block * BlockRows + wide::tile_row<kRows>(ctx.warp_n, r0 + r, ctx.tig)) / 2, gate, up);
                            out[m][half][r]    = detail::swiglu_pick<Exact>(gate, up, gm[m][half], caps);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < T; ++m) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    if (ctx.warp_m * 16 * T + m * 16 + ctx.group + 8 * half >= ctx.columns) { continue; }
                    std::uint16_t* row = h + static_cast<std::size_t>(entry[m][half]) * kInter;
#pragma unroll
                    for (int r = 0; r < kChunk; ++r) {
                        row[(ctx.row_block * BlockRows + wide::tile_row<kRows>(ctx.warp_n, r0 + r, ctx.tig)) / 2] = out[m][half][r];
                    }
                }
            }
        }
    }
};

// y = bf16(acc * rs_h) (rs_h = (amax_h * amax_w) * rcp) into the entry's output row.
template <int Unit = 1536, int BlockRows = wide::Schedule::kBlockRows>
struct DownEpilogue {
    const std::int32_t* entries;
    const std::uint32_t* h_amax;
    const float* w_amax;
    const float* denominators;
    std::uint16_t* outputs;

    template <int T, int kRows>
    __device__ __forceinline__ void operator()(float (&acc)[T][kRows][4], const wide::TileContext& ctx) const {
        const float wa      = w_amax[2 * ctx.expert + 1];
        const float rcp     = row_rcp<Unit>(denominators[1]);
#pragma unroll
        for (int m = 0; m < T; ++m) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int column = ctx.warp_m * 16 * T + m * 16 + ctx.group + 8 * half;
                if (column >= ctx.columns) { continue; }
                const int entry = entries[ctx.first + column];
                const float rs  = detail::nvfp4_row_scale(canon::f32_from_bits(h_amax[entry]), wa, rcp);
                std::uint16_t* out = outputs + static_cast<std::size_t>(entry) * kHidden +
                                     ctx.row_block * BlockRows;
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    const std::uint32_t y0 = canon::f32_to_bf16_rn(canon::mul_rn(acc[m][r][2 * half], rs));
                    const std::uint32_t y1 = canon::f32_to_bf16_rn(canon::mul_rn(acc[m][r][2 * half + 1], rs));
                    *reinterpret_cast<std::uint32_t*>(out + wide::tile_row<kRows>(ctx.warp_n, r, ctx.tig)) = y0 | (y1 << 16);
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------- the checkpoint's h, NVFP4 layers

// A warp per dispatched entry: its BF16 h row's amax and four-over-six blocks into the h plane (blocks l, l + 32,
// l + 64 on lane l), the amax's bits into h_amax for the down epilogue. The amax pass keeps only the magnitudes; the
// block pass reads the row again (from L1), so a thread holds one block's values, not the row's 48: 72 registers, three
// 8-warp CTAs an SM (2026-11-30: a 4,096-column prompt call's experts -2.0 ms, 0.9 %, against holding the row at 108
// registers and two CTAs; the same values through the same arithmetic).
__global__ void __launch_bounds__(kHWarps * 32, 3) quantize_h_kernel(Workspace ws, int entries) {
    constexpr int kBlocks = kInter / 16; // 72
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int p    = static_cast<int>(blockIdx.x) * kHWarps + static_cast<int>(threadIdx.x) / 32;
    if (p >= entries) { return; }
    const int entry = ws.entries[p];
    const std::uint16_t* row = ws.h + static_cast<std::size_t>(entry) * kInter;
    const auto words = [&](int b, std::uint32_t (&w)[8]) {
        const uint4 q0 = *reinterpret_cast<const uint4*>(row + 16 * b);
        const uint4 q1 = *(reinterpret_cast<const uint4*>(row + 16 * b) + 1);
        w[0] = q0.x, w[1] = q0.y, w[2] = q0.z, w[3] = q0.w, w[4] = q1.x, w[5] = q1.y, w[6] = q1.z, w[7] = q1.w;
    };
    std::uint32_t mag = 0;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int b = lane + 32 * i;
        if (b >= kBlocks) { continue; }
        std::uint32_t w[8];
        words(b, w);
#pragma unroll
        for (int j = 0; j < 8; ++j) { // the magnitudes of the pair's low and high BF16 values as FP32 bits
            mag = max(mag, (w[j] << 16) & 0x7FFFFFFFU);
            mag = max(mag, w[j] & 0x7FFF0000U);
        }
    }
#pragma unroll
    for (int o = 16; o >= 1; o /= 2) { mag = max(mag, __shfl_xor_sync(0xFFFFFFFFU, mag, o)); }
    const canon::FourOverSixRow r = canon::four_over_six_row(canon::f32_from_bits(mag));
    std::uint8_t* dst = ws.h_plane + static_cast<std::size_t>(p) * kPromptHRowBytes;
#pragma unroll 1
    for (int i = 0; i < 3; ++i) {
        const int b = lane + 32 * i;
        if (b >= kBlocks) { continue; }
        std::uint32_t w[8];
        words(b, w);
        float x[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            x[2 * j]     = canon::f32_from_bits(w[j] << 16);
            x[2 * j + 1] = canon::f32_from_bits(w[j] & 0xFFFF0000U);
        }
        const canon::FourOverSixBlock q = canon::four_over_six_block_hw(x, r);
        const int position = wide::plane_block(b);
        *reinterpret_cast<uint2*>(dst + 8 * position) = plane_codes(q.code);
        dst[kHCodeBytes + position]                    = q.scale_word;
    }
    if (lane == 0) { ws.h_amax[entry] = mag; }
}

// ---------------------------------------------------------------------------- two-term rows (A8, NVFP4 layers)
//
// The prompt route's A8 arithmetic: x and h as sums of two FP4 terms (Flash-Next's A4 residual, quantize_nvfp4_terms_k16): a row's values times
// d = fl32(kTermsUnit / amax), each 16-element block as two NVFP4 blocks, the second encoding what the first left (A4R3: three, the
// third encoding what the second left; canon::a4r_block_terms' rule):
//   s_t = e4m3(fl32(max_j |rem_j| * fl32(1/6))), k_t = fl32(1 / s_t) (0 for a zero scale word),
//   c_t,j = e2m1(fl32(rem_j * k_t)), rem_j <- fma(-c_t,j, s_t, rem_j)
// so a value is (s_1 c_1 + s_2 c_2) amax / kTermsUnit. On Gaussian, Laplace and Student-t rows the two terms' rms error is 0.85 % of
// the row (one four-over-six term 8 %, int8 codes a 32-element slice 0.5-0.7 %).
constexpr int kTermsUnit = 2688; // 6 x 448: every first scale is finite

template <int Terms>
struct TermBlock {
    uint2 code[Terms];
    std::uint8_t scale[Terms];
};

// `rem`: a block's values times d (clobbered). plane_codes' byte order.
template <int Terms>
__device__ __forceinline__ TermBlock<Terms> block_terms(float (&rem)[16]) {
    TermBlock<Terms> out;
#pragma unroll
    for (int t = 0; t < Terms; ++t) {
        float m = 0.0F;
#pragma unroll
        for (int j = 0; j < 16; ++j) { m = fmaxf(m, fabsf(rem[j])); }
        const std::uint8_t word = canon::e4m3_hw(canon::mul_rn(m, 1.0F / 6.0F));
        const float s           = canon::e4m3_value(word);
        const float k           = word != 0 ? canon::div_rn(1.0F, s) : 0.0F;
        unsigned w[2]           = {0U, 0U};
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int a = 8 * half + j, b = a + 4;
                const unsigned pair = canon::e2m1_pair(canon::mul_rn(rem[a], k), canon::mul_rn(rem[b], k));
                w[half] |= pair << (8 * j);
                if (t + 1 < Terms) {
                    rem[a] = __fmaf_rn(-canon::e2m1_signed_value(pair & 0xFU), s, rem[a]);
                    rem[b] = __fmaf_rn(-canon::e2m1_signed_value(pair >> 4), s, rem[b]);
                }
            }
        }
        out.code[t]  = make_uint2(w[0], w[1]);
        out.scale[t] = word;
    }
    return out;
}

// d of a row whose largest magnitude has binary32 bits `mag`: 0 (zero terms) for a zero or non-finite row and one whose quotient
// overflows; a non-finite row's amax makes its outputs NaN in the epilogues (a zero sum times an infinity or a NaN).
__device__ __forceinline__ float terms_multiplier(std::uint32_t mag) {
    if (mag == 0U || mag >= 0x7F800000U) { return 0.0F; }
    const float d = canon::div_rn(static_cast<float>(kTermsUnit), canon::f32_from_bits(mag));
    return canon::f32_bits(d) >= 0x7F800000U ? 0.0F : d;
}

// The 16 values of a block of BF16 words (pairs) times d.
__device__ __forceinline__ void scaled_block(const std::uint32_t (&w)[8], float d, float (&v)[16]) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[2 * j]     = canon::mul_rn(canon::f32_from_bits(w[j] << 16), d);
        v[2 * j + 1] = canon::mul_rn(canon::f32_from_bits(w[j] & 0xFFFF0000U), d);
    }
}
__device__ __forceinline__ void block_words(const std::uint16_t* block, std::uint32_t (&w)[8]) {
    const uint4 q0 = *reinterpret_cast<const uint4*>(block);
    const uint4 q1 = *(reinterpret_cast<const uint4*>(block) + 1);
    w[0] = q0.x, w[1] = q0.y, w[2] = q0.z, w[3] = q0.w, w[4] = q1.x, w[5] = q1.y, w[6] = q1.z, w[7] = q1.w;
}
// The largest magnitude of a block as binary32 bits (a non-finite value's is above every finite one's).
__device__ __forceinline__ std::uint32_t block_magnitude(const std::uint32_t (&w)[8]) {
    std::uint32_t mag = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        mag = max(mag, (w[j] << 16) & 0x7FFFFFFFU);
        mag = max(mag, w[j] & 0x7FFF0000U);
    }
    return mag;
}

// Each dispatched entry's position (its plane row).
__global__ void __launch_bounds__(kGatherThreads) term_slots_kernel(Workspace ws, int entries) {
    for (int p = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); p < entries; p += static_cast<int>(gridDim.x * blockDim.x)) {
        ws.slots[ws.entries[p]] = p;
    }
}

// The row's amax and its blocks' terms (a block a thread): PerEntry false: a CTA a token, stored into the plane rows of the token's entries
// (ws.slots); PerEntry: a CTA an entry in dispatch order, each computing its column's row itself (a narrow call's: no slot map).
constexpr int kXTermThreads = 160; // 144 blocks, whole warps
template <bool PerEntry, int Terms>
__global__ void __launch_bounds__(kXTermThreads) x_terms_kernel(const std::uint16_t* __restrict__ x, Workspace ws) {
    constexpr int kBlocks = kHidden / 16;
    __shared__ std::uint32_t maxima[kXTermThreads / 32];
    __shared__ float d;
    const int t = PerEntry ? ws.entries[blockIdx.x] / kTopK : static_cast<int>(blockIdx.x), b = static_cast<int>(threadIdx.x);
    std::uint32_t w[8] = {};
    std::uint32_t mag  = 0;
    if (b < kBlocks) {
        block_words(x + static_cast<std::size_t>(t) * kHidden + 16 * b, w);
        mag = block_magnitude(w);
    }
#pragma unroll
    for (int o = 16; o >= 1; o /= 2) { mag = max(mag, __shfl_xor_sync(0xFFFFFFFFU, mag, o)); }
    if (b % 32 == 0) { maxima[b / 32] = mag; }
    __syncthreads();
    if (b == 0) {
        std::uint32_t all = 0;
#pragma unroll
        for (int i = 0; i < kXTermThreads / 32; ++i) { all = max(all, maxima[i]); }
        d            = terms_multiplier(all);
        ws.x_amax[t] = canon::f32_from_bits(all);
    }
    __syncthreads();
    if (b >= kBlocks) { return; }
    float v[16];
    scaled_block(w, d, v);
    const TermBlock<Terms> q = block_terms<Terms>(v);
    const int position       = wide::plane_block(b);
#pragma unroll 1
    for (int slot = 0; slot < (PerEntry ? 1 : kTopK); ++slot) {
        const int p       = PerEntry ? static_cast<int>(blockIdx.x) : ws.slots[t * kTopK + slot];
        std::uint8_t* dst = ws.x_plane + static_cast<std::size_t>(p) * (Terms * kPromptXRowBytes);
#pragma unroll
        for (int term = 0; term < Terms; ++term) {
            *reinterpret_cast<uint2*>(dst + term * kPromptXRowBytes + 8 * position) = q.code[term];
            dst[term * kPromptXRowBytes + kXCodeBytes + position]                   = q.scale[term];
        }
    }
}

// A warp per dispatched entry: its BF16 h row's amax and its blocks' terms into the h plane (quantize_h_kernel's two passes).
template <int Terms>
__global__ void __launch_bounds__(kHWarps * 32, 3) h_terms_kernel(Workspace ws, int entries) {
    constexpr int kBlocks = kInter / 16; // 72
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int p    = static_cast<int>(blockIdx.x) * kHWarps + static_cast<int>(threadIdx.x) / 32;
    if (p >= entries) { return; }
    const int entry = ws.entries[p];
    const std::uint16_t* row = ws.h + static_cast<std::size_t>(entry) * kInter;
    std::uint32_t mag = 0;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int b = lane + 32 * i;
        if (b >= kBlocks) { continue; }
        std::uint32_t w[8];
        block_words(row + 16 * b, w);
        mag = max(mag, block_magnitude(w));
    }
#pragma unroll
    for (int o = 16; o >= 1; o /= 2) { mag = max(mag, __shfl_xor_sync(0xFFFFFFFFU, mag, o)); }
    const float d     = terms_multiplier(mag);
    std::uint8_t* dst = ws.h_plane + static_cast<std::size_t>(p) * (Terms * kPromptHRowBytes);
#pragma unroll 1
    for (int i = 0; i < 3; ++i) {
        const int b = lane + 32 * i;
        if (b >= kBlocks) { continue; }
        std::uint32_t w[8];
        float v[16];
        block_words(row + 16 * b, w);
        scaled_block(w, d, v);
        const TermBlock<Terms> q = block_terms<Terms>(v);
        const int position       = wide::plane_block(b);
#pragma unroll
        for (int term = 0; term < Terms; ++term) {
            *reinterpret_cast<uint2*>(dst + term * kPromptHRowBytes + 8 * position) = q.code[term];
            dst[term * kPromptHRowBytes + kHCodeBytes + position]                   = q.scale[term];
        }
    }
    if (lane == 0) { ws.h_amax[entry] = mag; }
}

// ---------------------------------------------------------------------------- MXFP8 (layers 20-23)
//
// A grouped GEMM over the same tiles on block-scaled FP8 tensor cores (mma m16n8k32 kind::mxf8f6f4, UE8M0 per 32):
// a CTA of 8 warps takes 128 rows (one 16-row group a warp, the record's units as A fragments: lane l's 16 code bytes
// at 16 l of a unit) by a tile's 64 entries (B from shared memory: the entries' E4M3 codes and UE8M0 words, 4 blocks a stage),
// accumulating each output in FP32 over K's 32-blocks in ascending order. Gate/up: g, u = bf16(acc), h = the softcapped
// SwiGLU times gamma into the entry's BF16 h row; then each h row's MXFP8 groups (canon::mxfp8_group, a warp an entry)
// into the x plane's row of its position (free in an MXFP8 layer); down: y = bf16(acc) into the entry's output row.

constexpr int kA8Unit       = 528; // 512 code bytes in A-fragment order, 16 UE8M0 row words
constexpr int kA8Warps      = 8;
constexpr int kA8Threads    = kA8Warps * 32;
constexpr int kA8Blocks     = 4;   // K blocks of 32 a stage
constexpr int kA8RowStride  = 32 * kA8Blocks + 16; // a staged entry's codes, padded (conflict-free B reads)
constexpr int kA8XRowBytes  = kHidden + kHidden / 32; // the mixer's MXFP8 x row: codes then UE8M0 words (2,376)
constexpr int kA8HScales    = kInter;                // an h plane row: 1,152 codes then 36 words
constexpr int kA8RowBlocks  = 2304 / 128;            // 18 for gate/up (2 I rows) and for down (H rows)
constexpr std::uint64_t kA8GateUpBytes = std::uint64_t{2 * kInter / 16} * (kHidden / 32) * kA8Unit;

struct A8Smem {
    std::uint8_t codes[2][kTile][kA8RowStride];
    std::uint8_t scales[2][kTile][kA8Blocks];
};

struct A8Call {
    Workspace ws;
    const std::uint8_t* records;
    std::uint64_t record_stride;
    const std::uint8_t* x_rows; // gate/up: the columns' MXFP8 rows
    const float* gamma;
    float gate_cap, up_cap;
    std::uint16_t* outputs;
};

template <bool Down, bool Exact, bool kLora = false>
__global__ void __launch_bounds__(kA8Threads, 2) a8_grouped_kernel(const A8Call c) {
    __shared__ __align__(16) A8Smem sm;
    constexpr int kBlocks   = Down ? kInter / 32 : kHidden / 32; // K blocks: 36 or 72
    constexpr int kStages   = kBlocks / kA8Blocks;              // 9 or 18
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int work = c.ws.pass_tiles[1] * kA8RowBlocks;
    for (int w = static_cast<int>(blockIdx.x); w < work; w += static_cast<int>(gridDim.x)) {
        const int tile = w / kA8RowBlocks, rb = w % kA8RowBlocks;
        const int job = c.ws.tiles[2 * tile], column = c.ws.tiles[2 * tile + 1];
        const int expert = c.ws.jobs[job];
        const int first  = c.ws.offsets[expert] + column;
        const int count  = min(kTile, c.ws.offsets[expert + 1] - first);
        const int rg     = rb * kA8Warps + warp; // this warp's row group
        const std::uint8_t* units = c.records + static_cast<std::size_t>(expert) * c.record_stride +
                                    (Down ? kA8GateUpBytes : 0) + static_cast<std::size_t>(rg) * kBlocks * kA8Unit;
        // The stage's B: each entry's codes and words of K blocks 4s .. 4s + 3 (past the tile's entries: its last).
        const auto stage_b = [&](int buf, int s) {
            for (int i = tid; i < kTile * (kA8Blocks * 32 / 8); i += kA8Threads) {
                const int e = i / (kA8Blocks * 4), part = i % (kA8Blocks * 4);
                const int p = first + min(e, count - 1);
                const std::uint8_t* row = Down ? c.ws.x_plane + static_cast<std::size_t>(p) * kPromptXRowBytes
                                               : c.x_rows + static_cast<std::size_t>(c.ws.entries[p] / kTopK) * kA8XRowBytes;
                ops::cp_async<8>(&sm.codes[buf][e][8 * part], row + 128 * s + 8 * part);
            }
            for (int e = tid; e < kTile; e += kA8Threads) {
                const int p = first + min(e, count - 1);
                const std::uint8_t* row = Down ? c.ws.x_plane + static_cast<std::size_t>(p) * kPromptXRowBytes
                                               : c.x_rows + static_cast<std::size_t>(c.ws.entries[p] / kTopK) * kA8XRowBytes;
                ops::cp_async<4>(&sm.scales[buf][e][0], row + (Down ? kA8HScales : kHidden) + kA8Blocks * s);
            }
            ops::cp_commit();
        };
        float acc[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F; }
        __syncthreads(); // the previous work item's last stage is read
        stage_b(0, 0);
        for (int s = 0; s < kStages; ++s) {
            const int buf = s & 1;
            // This stage's weights: the warp's unit of each of its 4 blocks, lane l's 16 code bytes at 16 l.
            uint4 a[kA8Blocks];
            unsigned sfa[kA8Blocks];
#pragma unroll
            for (int b = 0; b < kA8Blocks; ++b) {
                const std::uint8_t* unit = units + static_cast<std::size_t>(kA8Blocks * s + b) * kA8Unit;
                a[b]   = __ldcs(reinterpret_cast<const uint4*>(unit) + lane);
                sfa[b] = unit[512 + ((t & 1) != 0 ? g + 8 : g)];
            }
            if (s + 1 < kStages) {
                stage_b(buf ^ 1, s + 1);
                ops::cp_wait<1>();
            } else {
                ops::cp_wait<0>();
            }
            __syncthreads();
#pragma unroll
            for (int b = 0; b < kA8Blocks; ++b) {
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    unsigned b0, b1; // the entry's bytes 4t .. 4t + 3 and 16 + 4t .. of the block: two 8 x 16-byte rows by one ldmatrix
                    ops::ldmatrix_x2(b0, b1, ops::smem_addr(sm.codes[buf][8 * n + (lane & 7)] + 32 * b + 16 * ((lane >> 3) & 1)));
                    mma_fp8_e4m3_block_scaled<0, 0>(acc[n][0], acc[n][1], acc[n][2], acc[n][3], a[b].x, a[b].y, a[b].z,
                                                     a[b].w, b0, b1, sfa[b], sm.scales[buf][8 * n + g][b]);
                }
            }
            __syncthreads(); // the stage is refilled two steps on
        }
        // Accumulator (n, i): row 16 rg + g (+ 8 for i >= 2), entry 8 n + 2 t + (i & 1) of the tile.
        if constexpr (Down) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int e = 8 * n + 2 * t + (i & 1);
                    if (e >= count) { continue; }
                    const int entry = c.ws.entries[first + e];
                    c.outputs[static_cast<std::size_t>(entry) * kHidden + 16 * rg + g + (i < 2 ? 0 : 8)] =
                        canon::f32_to_bf16_rn(acc[n][i]);
                }
            }
        } else {
            // Row 2j is intermediate j's gate, 2j + 1 its up: even-g lanes hold gates, lane + 4 the matching ups.
            std::uint16_t y[8][4], up[8][4];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int i = 0; i < 4; ++i) { y[n][i] = canon::f32_to_bf16_rn(acc[n][i]); }
#pragma unroll
                for (int i = 0; i < 4; ++i) { up[n][i] = static_cast<std::uint16_t>(__shfl_down_sync(0xFFFFFFFFU, y[n][i], 4)); }
            }
            if ((g & 1) == 0) {
                const detail::SwigluCaps caps = detail::swiglu_caps(c.gate_cap, c.up_cap);
                int entry[8][2];
                float gm[8][2];
#pragma unroll
                for (int n = 0; n < 8; ++n) {
#pragma unroll
                    for (int b = 0; b < 2; ++b) { entry[n][b] = c.ws.entries[first + min(8 * n + 2 * t + b, count - 1)]; }
                }
#pragma unroll
                for (int n = 0; n < 8; ++n) {
#pragma unroll
                    for (int b = 0; b < 2; ++b) { gm[n][b] = c.gamma[entry[n][b]]; }
                }
                std::uint16_t hv[8][4];
#pragma unroll
                for (int n = 0; n < 8; ++n) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        detail::add_terms<kLora>(c.ws.lora, entry[n][i & 1], (16 * rg + g + (i < 2 ? 0 : 8)) / 2, y[n][i], up[n][i]);
                        hv[n][i] = detail::swiglu_pick<Exact>(y[n][i], up[n][i], gm[n][i & 1], caps);
                    }
                }
#pragma unroll
                for (int n = 0; n < 8; ++n) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (8 * n + 2 * t + (i & 1) >= count) { continue; }
                        const int j = (16 * rg + g + (i < 2 ? 0 : 8)) / 2;
                        c.ws.h[static_cast<std::size_t>(entry[n][i & 1]) * kInter + j] = hv[n][i];
                    }
                }
            }
        }
    }
}

// A warp per dispatched entry: its BF16 h row's MXFP8 groups (lane l: groups l and l + 32) into the x plane's row.
__global__ void __launch_bounds__(kHWarps * 32) quantize_h_a8_kernel(Workspace ws, int entries) {
    constexpr int kGroups = kInter / 32; // 36
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int p    = static_cast<int>(blockIdx.x) * kHWarps + static_cast<int>(threadIdx.x) / 32;
    if (p >= entries) { return; }
    const std::uint16_t* row = ws.h + static_cast<std::size_t>(ws.entries[p]) * kInter;
    std::uint8_t* dst        = ws.x_plane + static_cast<std::size_t>(p) * kPromptXRowBytes;
    for (int grp = lane; grp < kGroups; grp += 32) {
        float v[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) { v[j] = canon::bf16_to_f32(row[32 * grp + j]); }
        const canon::Mxfp8Group q = canon::mxfp8_group(v);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            reinterpret_cast<std::uint32_t*>(dst + 32 * grp)[j] =
                q.code[4 * j] | (static_cast<std::uint32_t>(q.code[4 * j + 1]) << 8) |
                (static_cast<std::uint32_t>(q.code[4 * j + 2]) << 16) | (static_cast<std::uint32_t>(q.code[4 * j + 3]) << 24);
        }
        dst[kA8HScales + grp] = q.exponent;
    }
}

// ---------------------------------------------------------------------------- MXFP8, the pipelined GEMM of wide calls
//
// a8_grouped_kernel's MMAs (a CTA's 16 row groups of 16 rows by the tile's entries, K's 32-blocks in order from +0, the same
// A fragment of the records' units and B of the entries' codes: the same bits) as a producer / consumer pipeline over 128-entry
// tiles: 16 consumer warps (a 16-row group each) read weight units and code rows from shared-memory stages of 64 K that the
// producer warp fills (the units by cp.async.bulk, the code rows by cp.async, whose sources are 8-byte aligned), 3 stages in
// flight, one CTA an SM. The 128-entry tile reads an expert's weights half as often as a8_grouped_kernel's 64. Persistent
// CTAs, as the other prompt GEMMs; kM8Columns columns or more. A warp skips the 8-entry groups past the tile's entries.

// The calls of this many columns or more (2026-11-30, forward test, INT8 pools, ABBA, same bits: 4,096 columns 195.4 ->
// 193.6 ms, 3,072 148.0 -> 146.8, 2,048 104.0 -> 103.2; 1,024 and fewer not faster).
constexpr int kM8Columns    = 2048;
constexpr int kM8Tile       = 128;
static_assert(kM8Tile == wide::ScheduleWideTall::kBlockTokens); // one plan for both
constexpr int kM8RowGroups  = 16;
constexpr int kM8Stages     = 3;
constexpr int kM8RowBlocks  = 2304 / (16 * kM8RowGroups); // 9
constexpr int kM8RowStride  = 80;                         // a staged entry row: 64 codes, the 4-byte word of its scales, 12 free
constexpr int kM8UnitRun    = 2 * kA8Unit;                // a row group's units of one stage
constexpr int kM8Threads    = (kM8RowGroups + 1) * 32;

struct M8Smem {
    alignas(128) std::uint8_t rows[kM8Stages][kM8Tile * kM8RowStride];
    alignas(128) std::uint8_t units[kM8Stages][kM8RowGroups * kM8UnitRun];
    alignas(8) std::uint64_t full[kM8Stages];
    alignas(8) std::uint64_t empty[kM8Stages];
};
static_assert(sizeof(M8Smem) + 1024 <= 102400 && kM8RowStride % 8 == 0 && kM8UnitRun % 16 == 0);

// The calling thread's cp.async copies so far complete, then it arrives (without incrementing the barrier's pending count, so
// a barrier initialised for such a producer counts every such arrival).
__device__ __forceinline__ void cp_async_mbarrier_arrive_noinc(std::uint64_t* barrier) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" : : "r"(smem_addr(barrier)) : "memory");
}

template <bool Down, bool Exact, bool kLora = false>
__global__ void __launch_bounds__(kM8Threads, 1) m8_grouped_kernel(const A8Call c) {
    constexpr int kK       = Down ? kInter : kHidden;
    constexpr int kBlocksK = kK / 32;  // 36 or 72 units a row group
    constexpr int kStagesK = kK / 64;  // 18 or 36 stages
    extern __shared__ __align__(128) unsigned char m8_shared[];
    auto& sm       = *reinterpret_cast<M8Smem*>(m8_shared);
    const int work = c.ws.pass_tiles[1] * kM8RowBlocks;
    if (static_cast<int>(blockIdx.x) >= work) { return; }
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < kM8Stages; ++s) {
            // full: every producer lane's copies (an arrival each) and the weight units' transfer (an arrival with its bytes).
            cta_mbarrier_init(&sm.full[s], 33);
            cta_mbarrier_init(&sm.empty[s], kM8RowGroups);
        }
        cta_mbarrier_fence_init();
    }
    __syncthreads();

    if (threadIdx.x < 32) { // the producer warp
        const int lane = static_cast<int>(threadIdx.x);
        int it         = 0;
        for (int w = static_cast<int>(blockIdx.x); w < work; w += static_cast<int>(gridDim.x)) {
            const int tile = w / kM8RowBlocks, rb = w % kM8RowBlocks;
            const int job = c.ws.tiles[2 * tile], column = c.ws.tiles[2 * tile + 1];
            const int expert = c.ws.jobs[job];
            const int first  = c.ws.offsets[expert] + column;
            const int count  = min(kM8Tile, c.ws.offsets[expert + 1] - first);
            const std::uint8_t* matrix = c.records + static_cast<std::size_t>(expert) * c.record_stride + (Down ? kA8GateUpBytes : 0) +
                                         static_cast<std::size_t>(rb) * kM8RowGroups * kBlocksK * kA8Unit;
            const std::uint8_t* rows[kM8Tile / 32];
#pragma unroll
            for (int i = 0; i < kM8Tile / 32; ++i) {
                const int col = lane + 32 * i;
                rows[i]       = nullptr;
                if (col < count) {
                    const int p = first + col;
                    rows[i]     = Down ? c.ws.x_plane + static_cast<std::size_t>(p) * kPromptXRowBytes
                                       : c.x_rows + static_cast<std::size_t>(c.ws.entries[p] / kTopK) * kA8XRowBytes;
                }
            }
#pragma unroll 1
            for (int s = 0; s < kStagesK; ++s, ++it) {
                const int stage = it % kM8Stages;
                if (lane == 0) {
                    cta_mbarrier_wait(&sm.empty[stage], 1U ^ ((static_cast<unsigned>(it) / kM8Stages) & 1U));
                    cta_mbarrier_arrive_expect_tx(&sm.full[stage], static_cast<std::uint32_t>(kM8RowGroups * kM8UnitRun));
                }
                __syncwarp();
                // The stage's 64 codes of each entry and the word holding its two UE8M0 bytes (2 s and 2 s + 1 of the row's scales;
                // the word is the one their pair falls in).
#pragma unroll
                for (int i = 0; i < kM8Tile / 32; ++i) {
                    if (rows[i] == nullptr) { continue; }
                    std::uint8_t* dst = sm.rows[stage] + (lane + 32 * i) * kM8RowStride;
#pragma unroll
                    for (int part = 0; part < 8; ++part) { ops::cp_async<8>(dst + 8 * part, rows[i] + 64 * s + 8 * part); }
                    ops::cp_async<4>(dst + 64, rows[i] + (Down ? kA8HScales : kHidden) + 4 * (s >> 1));
                }
                if (lane < kM8RowGroups) {
                    wide::bulk_load(sm.units[stage] + lane * kM8UnitRun,
                                    matrix + (static_cast<std::size_t>(lane) * kBlocksK + 2 * s) * kA8Unit, kM8UnitRun, &sm.full[stage]);
                }
                cp_async_mbarrier_arrive_noinc(&sm.full[stage]);
            }
        }
        return;
    }

    const int consumer = static_cast<int>(threadIdx.x) - 32;
    const int lane = consumer & 31, warp = consumer >> 5, g = lane >> 2, t = lane & 3;
    int it = 0;
#pragma unroll 1
    for (int w = static_cast<int>(blockIdx.x); w < work; w += static_cast<int>(gridDim.x)) {
        const int tile = w / kM8RowBlocks, rb = w % kM8RowBlocks;
        const int job = c.ws.tiles[2 * tile], column = c.ws.tiles[2 * tile + 1];
        const int expert = c.ws.jobs[job];
        const int first  = c.ws.offsets[expert] + column;
        const int count  = min(kM8Tile, c.ws.offsets[expert + 1] - first);
        const int live   = min((count + 7) / 8, kM8Tile / 8); // the 8-entry groups holding an entry (warp-uniform)
        const int rg     = rb * kM8RowGroups + warp;
        float acc[kM8Tile / 8][4];
#pragma unroll
        for (int n = 0; n < kM8Tile / 8; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F; }
#pragma unroll 1
        for (int s = 0; s < kStagesK; ++s, ++it) {
            const int stage = it % kM8Stages;
            cta_mbarrier_wait(&sm.full[stage], (static_cast<unsigned>(it) / kM8Stages) & 1U);
            const std::uint8_t* rows = sm.rows[stage];
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const std::uint8_t* unit = sm.units[stage] + warp * kM8UnitRun + b * kA8Unit;
                const uint4 a      = *reinterpret_cast<const uint4*>(unit + 16 * lane);
                const unsigned sfa = unit[512 + ((t & 1) != 0 ? g + 8 : g)];
#pragma unroll
                for (int n = 0; n < kM8Tile / 8; ++n) {
                    if (n >= live) { continue; }
                    // B by one ldmatrix: a thread's two words are its entry's bytes 4t .. 4t + 3 and 16 + 4t .. of the block (rows of 16 bytes
                    // by lane: lanes 0-7 give the first half's rows, 8-15 the second's), the two LDS.32 of a8_grouped_kernel's form.
                    unsigned b0, b1;
                    ops::ldmatrix_x2(b0, b1, ops::smem_addr(rows + (8 * n + (lane & 7)) * kM8RowStride + 32 * b + 16 * ((lane >> 3) & 1)));
                    const unsigned sfb = rows[(8 * n + g) * kM8RowStride + 64 + 2 * (s & 1) + b];
                    mma_fp8_e4m3_block_scaled<0, 0>(acc[n][0], acc[n][1], acc[n][2], acc[n][3], a.x, a.y, a.z, a.w, b0, b1, sfa, sfb);
                }
            }
            fence_reads_before_async_refill();
            __syncwarp();
            if (lane == 0) { cta_mbarrier_arrive(&sm.empty[stage]); }
        }
        // Accumulator (n, i): row 16 rg + g (+ 8 for i >= 2), entry 8 n + 2 t + (i & 1) of the tile.
        if constexpr (Down) {
#pragma unroll
            for (int n = 0; n < kM8Tile / 8; ++n) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int e = 8 * n + 2 * t + (i & 1);
                    if (e >= count) { continue; }
                    const int entry = c.ws.entries[first + e];
                    c.outputs[static_cast<std::size_t>(entry) * kHidden + 16 * rg + g + (i < 2 ? 0 : 8)] = canon::f32_to_bf16_rn(acc[n][i]);
                }
            }
        } else {
            // Row 2j is intermediate j's gate, 2j + 1 its up: even-g lanes hold gates, lane + 4 the matching ups; four groups of
            // 8 entries at a time (the loads together, the math, the stores).
            const detail::SwigluCaps caps = detail::swiglu_caps(c.gate_cap, c.up_cap);
#pragma unroll
            for (int quarter = 0; quarter < 4; ++quarter) {
                const int n0 = 4 * quarter;
                std::uint16_t y[4][4], up[4][4];
#pragma unroll
                for (int n = 0; n < 4; ++n) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) { y[n][i] = canon::f32_to_bf16_rn(acc[n0 + n][i]); }
#pragma unroll
                    for (int i = 0; i < 4; ++i) { up[n][i] = static_cast<std::uint16_t>(__shfl_down_sync(0xFFFFFFFFU, y[n][i], 4)); }
                }
                if ((g & 1) == 0) {
                    int entry[4][2];
                    float gm[4][2];
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
#pragma unroll
                        for (int b = 0; b < 2; ++b) { entry[n][b] = c.ws.entries[first + min(8 * (n0 + n) + 2 * t + b, count - 1)]; }
                    }
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
#pragma unroll
                        for (int b = 0; b < 2; ++b) { gm[n][b] = c.gamma[entry[n][b]]; }
                    }
                    std::uint16_t hv[4][4];
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            detail::add_terms<kLora>(c.ws.lora, entry[n][i & 1], (16 * rg + g + (i < 2 ? 0 : 8)) / 2, y[n][i], up[n][i]);
                            hv[n][i] = detail::swiglu_pick<Exact>(y[n][i], up[n][i], gm[n][i & 1], caps);
                        }
                    }
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            if (8 * (n0 + n) + 2 * t + (i & 1) >= count) { continue; }
                            const int j = (16 * rg + g + (i < 2 ? 0 : 8)) / 2;
                            c.ws.h[static_cast<std::size_t>(entry[n][i & 1]) * kInter + j] = hv[n][i];
                        }
                    }
                }
            }
        }
    }
}

template <bool Down, bool Exact, bool kLora = false>
void launch_m8(const A8Call& call, cudaStream_t stream) {
    static const bool configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(m8_grouped_kernel<Down, Exact, kLora>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(sizeof(M8Smem))));
        CUDA_CHECK(cudaFuncSetAttribute(m8_grouped_kernel<Down, Exact, kLora>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        return true;
    }();
    (void)configured;
    const int ctas = wide::persistent_ctas() / wide::Schedule::kMinBlocksPerSm; // one an SM
    m8_grouped_kernel<Down, Exact, kLora><<<ctas, kM8Threads, sizeof(M8Smem), stream>>>(call);
}


// ---------------------------------------------------------------------------- A16 (--a16-activations), MXFP8 layers
//
// W8A16 as a grouped GEMM over a8_grouped_kernel's work (a CTA of 8 warps takes 128 rows, a 16-row group a warp, by a
// tile's 64 entries): B is the entries' BF16 x (by token) or h (by position) staged in shared memory 4 blocks a stage,
// A each unit's codes as the narrow kernels read them, and per output the narrow kernels' arithmetic (mx_a16_math.cuh):
// each block's two MMAs from zero, then acc = fma(block, 2^(s - 127), acc); gate/up in kMxA16GateUpChains chains over
// consecutive K ranges (the narrow kernels' K halves) added in order, down in one chain. So an entry's bits are the
// narrow route's.

constexpr int kMxBlocks    = 4;                          // K blocks of 32 a stage
constexpr int kMxRowStride = 2 * 32 * kMxBlocks + 32;    // a staged entry's 256 bytes, padded: conflict-free B reads

struct MxA16Smem {
    alignas(16) std::uint8_t values[2][kTile][kMxRowStride];
};

struct MxA16Call {
    Workspace ws;
    const std::uint8_t* records;
    std::uint64_t record_stride;
    const std::uint16_t* x16; // [T][H]: the columns' BF16 x
    const float* gamma;
    float gate_cap, up_cap;
    std::uint16_t* outputs;
};

template <bool Down, bool Exact, bool kLora = false>
__global__ void __launch_bounds__(kA8Threads, 2) mx_a16_grouped_kernel(const MxA16Call c) {
    __shared__ __align__(16) MxA16Smem sm;
    constexpr int kBlocks = Down ? kInter / 32 : kHidden / 32;   // K blocks: 36 or 72
    constexpr int kStages = kBlocks / kMxBlocks;                 // 9 or 18
    constexpr int kChains = Down ? 1 : detail::kMxA16GateUpChains;
    constexpr int kChainStages = kStages / kChains;              // 9: a chain's stages
    static_assert(kStages % kChains == 0, "whole stages a chain");
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int work = c.ws.pass_tiles[1] * kA8RowBlocks;
    for (int w = static_cast<int>(blockIdx.x); w < work; w += static_cast<int>(gridDim.x)) {
        const int tile = w / kA8RowBlocks, rb = w % kA8RowBlocks;
        const int job = c.ws.tiles[2 * tile], column = c.ws.tiles[2 * tile + 1];
        const int expert = c.ws.jobs[job];
        const int first  = c.ws.offsets[expert] + column;
        const int count  = min(kTile, c.ws.offsets[expert + 1] - first);
        const int rg     = rb * kA8Warps + warp; // this warp's row group
        const std::uint8_t* units = c.records + static_cast<std::size_t>(expert) * c.record_stride +
                                    (Down ? kA8GateUpBytes : 0) + static_cast<std::size_t>(rg) * kBlocks * kA8Unit;
        // The stage's B: each entry's BF16 values of K blocks 4s .. 4s + 3 (past the tile's entries: its last).
        const auto stage_b = [&](int buf, int s) {
            for (int i = tid; i < kTile * 16; i += kA8Threads) {
                const int e = i / 16, part = i % 16;
                const int p = first + min(e, count - 1);
                const std::uint16_t* row = Down ? c.ws.h + static_cast<std::size_t>(p) * kInter
                                                : c.x16 + static_cast<std::size_t>(c.ws.entries[p] / kTopK) * kHidden;
                ops::cp_async<16, ops::Cache::cg>(&sm.values[buf][e][16 * part],
                                                  reinterpret_cast<const std::uint8_t*>(row + 32 * kMxBlocks * s) + 16 * part);
            }
            ops::cp_commit();
        };
        float acc[kChains][8][4];
#pragma unroll
        for (int ch = 0; ch < kChains; ++ch) {
#pragma unroll
            for (int n = 0; n < 8; ++n) { acc[ch][n][0] = acc[ch][n][1] = acc[ch][n][2] = acc[ch][n][3] = 0.0F; }
        }
        // The warp's unit of K block kb (as the narrow kernels read a unit), loaded one block ahead of its use: two
        // chains of 32 accumulators leave no registers for a whole stage's units.
        const auto unit_of = [&](int kb) { return units + static_cast<std::size_t>(kb) * kA8Unit; };
        uint4 w_next      = __ldcs(reinterpret_cast<const uint4*>(unit_of(0)) + lane);
        unsigned lo_next  = unit_of(0)[512 + g], hi_next = unit_of(0)[520 + g];
        __syncthreads(); // the previous work item's last stage is read
        stage_b(0, 0);
#pragma unroll
        for (int ch = 0; ch < kChains; ++ch) {
#pragma unroll 1
            for (int cs = 0; cs < kChainStages; ++cs) {
                const int s = ch * kChainStages + cs, buf = s & 1;
                if (s + 1 < kStages) {
                    stage_b(buf ^ 1, s + 1);
                    ops::cp_wait<1>();
                } else {
                    ops::cp_wait<0>();
                }
                __syncthreads();
#pragma unroll
                for (int b = 0; b < kMxBlocks; ++b) {
                    const int kb = kMxBlocks * s + b;
                    const uint4 w = w_next;
                    const float s_lo = detail::ue8m0_value(lo_next), s_hi = detail::ue8m0_value(hi_next);
                    if (kb + 1 < kBlocks) {
                        const std::uint8_t* next = unit_of(kb + 1);
                        w_next  = __ldcs(reinterpret_cast<const uint4*>(next) + lane);
                        lo_next = next[512 + g];
                        hi_next = next[520 + g];
                    }
                    const detail::MxA16Fragment f = detail::mx_a16_fragment(w);
#pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        const std::uint8_t* col = sm.values[buf][8 * n + g] + 64 * b;
                        const uint2 x0 = *reinterpret_cast<const uint2*>(col + 8 * t);
                        const uint2 x1 = *reinterpret_cast<const uint2*>(col + 32 + 8 * t);
                        detail::mx_a16_block(f, x0, x1, s_lo, s_hi, acc[ch][n]);
                    }
                }
                __syncthreads(); // the stage is refilled two steps on
            }
        }
        // Accumulator (n, i): row 16 rg + g (+ 8 for i >= 2), entry 8 n + 2 t + (i & 1) of the tile.
        if constexpr (Down) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int e = 8 * n + 2 * t + (i & 1);
                    if (e >= count) { continue; }
                    const int entry = c.ws.entries[first + e];
                    c.outputs[static_cast<std::size_t>(entry) * kHidden + 16 * rg + g + (i < 2 ? 0 : 8)] =
                        canon::f32_to_bf16_rn(acc[0][n][i]);
                }
            }
        } else {
            // Row 2j is intermediate j's gate, 2j + 1 its up: even-g lanes hold gates, lane + 4 the matching ups.
            std::uint16_t y[8][4], up[8][4];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float sum = acc[0][n][i];
#pragma unroll
                    for (int ch = 1; ch < kChains; ++ch) { sum = canon::add_rn(sum, acc[ch][n][i]); }
                    y[n][i] = canon::f32_to_bf16_rn(sum);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) { up[n][i] = static_cast<std::uint16_t>(__shfl_down_sync(0xFFFFFFFFU, y[n][i], 4)); }
            }
            if ((g & 1) == 0) {
                const detail::SwigluCaps caps = detail::swiglu_caps(c.gate_cap, c.up_cap);
                int entry[8][2];
                float gm[8][2];
#pragma unroll
                for (int n = 0; n < 8; ++n) {
#pragma unroll
                    for (int b = 0; b < 2; ++b) { entry[n][b] = c.ws.entries[first + min(8 * n + 2 * t + b, count - 1)]; }
                }
#pragma unroll
                for (int n = 0; n < 8; ++n) {
#pragma unroll
                    for (int b = 0; b < 2; ++b) { gm[n][b] = c.gamma[entry[n][b]]; }
                }
                std::uint16_t hv[8][4];
#pragma unroll
                for (int n = 0; n < 8; ++n) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        detail::add_terms<kLora>(c.ws.lora, entry[n][i & 1], (16 * rg + g + (i < 2 ? 0 : 8)) / 2, y[n][i], up[n][i]);
                        hv[n][i] = detail::swiglu_pick<Exact>(y[n][i], up[n][i], gm[n][i & 1], caps);
                    }
                }
#pragma unroll
                for (int n = 0; n < 8; ++n) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (8 * n + 2 * t + (i & 1) >= count) { continue; }
                        const int j = (16 * rg + g + (i < 2 ? 0 : 8)) / 2;
                        c.ws.h[static_cast<std::size_t>(first + 8 * n + 2 * t + (i & 1)) * kInter + j] = hv[n][i];
                        detail::keep_h<kLora>(c.ws.lora, entry[n][i & 1], j, hv[n][i]);
                    }
                }
            }
        }
    }
}

int a8_ctas() {
    static const int ctas = [] {
        int device = 0, sms = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        return 2 * sms;
    }();
    return ctas;
}

#ifdef _WIN32
template <int Box = kTile, int Terms = 1>
TmaDescriptorStaging<wide::Descriptors>& descriptor_staging() {
    static TmaDescriptorStaging<wide::Descriptors> staging;
    return staging;
}
#else
template <int Box = kTile, int Terms = 1>
wide::Descriptors& host_descriptors() {
    static wide::Descriptors descriptors;
    return descriptors;
}
#endif

// The planes' tensor maps, each box S::kBlockTokens rows (the schedule's token tile); a plane row holds S::kTerms A4 rows.
template <class S = wide::Schedule>
wide::Descriptors make_descriptors(const Workspace& ws) {
    const auto rows = static_cast<std::uint64_t>(ws.capacity) * kTopK;
    wide::Descriptors d{};
    const auto x_maps = [&](int term, CUtensorMap& codes, CUtensorMap& scales) {
        std::uint8_t* base = ws.x_plane + term * kPromptXRowBytes;
        codes  = ::infernix::ops::detail::nvfp4_make_tma_2d(base, CU_TENSOR_MAP_DATA_TYPE_UINT8, kXCodeBytes, rows,
                                           S::kTerms * kPromptXRowBytes, S::kCodeRowBytes, S::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_64B,
                                           "inkling prompt x codes TMA");
        scales = ::infernix::ops::detail::nvfp4_make_tma_2d(base + kXCodeBytes, CU_TENSOR_MAP_DATA_TYPE_UINT8, kXScaleBytes, rows,
                                           S::kTerms * kPromptXRowBytes, 16, S::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_NONE,
                                           "inkling prompt x scales TMA");
    };
    const auto h_maps = [&](int term, CUtensorMap& codes, CUtensorMap& scales) {
        std::uint8_t* base = ws.h_plane + term * kPromptHRowBytes;
        codes  = ::infernix::ops::detail::nvfp4_make_tma_2d(base, CU_TENSOR_MAP_DATA_TYPE_UINT8, kHCodeBytes, rows,
                                           S::kTerms * kPromptHRowBytes, S::kCodeRowBytes, S::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_64B,
                                           "inkling prompt h codes TMA");
        scales = ::infernix::ops::detail::nvfp4_make_tma_2d(base + kHCodeBytes, CU_TENSOR_MAP_DATA_TYPE_UINT8, kHScaleMap, rows,
                                           S::kTerms * kPromptHRowBytes, 16, S::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_NONE,
                                           "inkling prompt h scales TMA");
    };
    x_maps(0, d.x_codes, d.x_scales);
    h_maps(0, d.h_codes, d.h_scales);
    if constexpr (S::kTerms >= 2) {
        x_maps(1, d.x2_codes, d.x2_scales);
        h_maps(1, d.h2_codes, d.h2_scales);
    }
    if constexpr (S::kTerms >= 3) {
        x_maps(2, d.x3_codes, d.x3_scales);
        h_maps(2, d.h3_codes, d.h3_scales);
    }
    return d;
}

#ifdef _WIN32
// The maps of a workspace's planes never change, so one device copy serves every call of it: no staging kernel and no encoding a visit
// (a narrow call's kernels are short, so the launches and the host's time count).
template <class S>
const wide::Descriptors* resident_descriptors(const Workspace& ws) {
    static std::mutex mutex;
    static std::map<std::array<std::uintptr_t, 3>, const wide::Descriptors*> known;
    const std::array<std::uintptr_t, 3> key{reinterpret_cast<std::uintptr_t>(ws.x_plane), reinterpret_cast<std::uintptr_t>(ws.h_plane),
                                            static_cast<std::uintptr_t>(ws.capacity)};
    const std::lock_guard<std::mutex> lock(mutex);
    if (const auto found = known.find(key); found != known.end()) { return found->second; }
    const wide::Descriptors* copy = descriptor_staging<S::kBlockTokens, S::kTerms>().resident(make_descriptors<S>(ws));
    known.emplace(key, copy);
    return copy;
}
#endif

wide::Call grouped_call(const Workspace& ws) {
    wide::Call call{};
    call.dispatch.counts    = ws.counts;
    call.dispatch.offsets   = ws.offsets;
    call.dispatch.entries   = ws.entries;
    call.dispatch.jobs      = ws.jobs;
    call.dispatch.job_count = ws.job_count;
    call.job_records        = ws.job_records;
    call.tiles              = ws.tiles;
    call.pass_tiles         = ws.pass_tiles;
    call.passes             = 1;
    return call;
}

// The grouped block-scaled GEMMs of an NVFP4 bank under schedule S over planned tiles and the encoded x plane: gate/up, h's
// rows by `encode_h`, down.
template <class S, int Unit, class EncodeH>
void grouped_experts(const float* x_amax, const Routing& routing, const Bank& bank, const Workspace& ws, std::uint16_t* outputs,
                     const EncodeH& encode_h, cudaStream_t stream) {
    wide::Call call = grouped_call(ws);
#ifdef _WIN32
    call.descriptors = resident_descriptors<S>(ws);
#else
    host_descriptors<S::kBlockTokens, S::kTerms>() = make_descriptors<S>(ws);
    call.descriptors = &host_descriptors<S::kBlockTokens, S::kTerms>();
#endif
    if (ws.lora.terms != nullptr) {
        const auto adapted = [&]<bool Exact>() {
            wide::launch<wide::Matrix::GateUp, S, G>(call, 0,
                                                     GateUpEpilogue<Exact, Unit, S::kBlockRows, true>{ws.entries, x_amax, routing.gamma, bank.amax, bank.denominators,
                                                                                bank.gate_softcap, bank.up_softcap, ws.h, detail::SwigluTables{}, ws.lora},
                                                     stream);
        };
        if (detail::swiglu_caps_exact(bank.gate_softcap, bank.up_softcap)) { adapted.template operator()<true>(); }
        else { adapted.template operator()<false>(); }
    } else if (detail::swiglu_caps_exact(bank.gate_softcap, bank.up_softcap)) {
        if (ws.swiglu_ready == 0) {
            throw std::invalid_argument("w4a4_sparse_moe prompt: the workspace's SwiGLU tables are not filled "
                                        "(moe_fill_swiglu_tables)");
        }
        wide::launch<wide::Matrix::GateUp, S, G>(call, 0,
                                                 GateUpEpilogue<true, Unit, S::kBlockRows>{ws.entries, x_amax, routing.gamma, bank.amax, bank.denominators,
                                                                            bank.gate_softcap, bank.up_softcap, ws.h, swiglu_tables(ws)},
                                                 stream);
    } else {
        wide::launch<wide::Matrix::GateUp, S, G>(call, 0,
                                                 GateUpEpilogue<false, Unit, S::kBlockRows>{ws.entries, x_amax, routing.gamma, bank.amax, bank.denominators,
                                                                             bank.gate_softcap, bank.up_softcap, ws.h, detail::SwigluTables{}},
                                                 stream);
    }
    check_launch("gate/up");
    encode_h();
    wide::launch<wide::Matrix::Down, S, G>(call, 0, DownEpilogue<Unit, S::kBlockRows>{ws.entries, ws.h_amax, bank.amax, bank.denominators, outputs}, stream);
    check_launch("down");
}

// A call of at most this many columns takes the 16-column tiles (2026-12-01, against the 64-column ones: 64 columns -4.7 %, 128 -4.4 %, 256 -0.6 %;
// the same bits).
constexpr int kNarrowTermColumns = 128;

// Three terms' 16-column tiles in three stages: ScheduleTermsNarrow's four are 52,224 bytes a CTA, past the two CTAs an SM its static
// tiles are planned for (two of 39,168 fit). The same MMA sequence, so the same bits.
struct ScheduleTermsNarrow3 : wide::ScheduleTermsNarrow<3> {
    static constexpr int kStages = 3;
};
template <int Terms>
using NarrowTerms = std::conditional_t<Terms == 3, ScheduleTermsNarrow3, wide::ScheduleTermsNarrow<Terms>>;

// Three-term calls of more than 128 columns run ScheduleResidual<3, G> (Schedule's scales from the units, static tiles: 50,176
// bytes a CTA, two CTAs an SM), not the two-term calls' ScheduleTerms (its scale table and dynamic tiles are 52,368 bytes at
// three terms: one CTA an SM). Every output's MMA sequence is Schedule's in both, so the bits are equal; RTX 5090, 2026-12-08,
// Inkling 2 Mini prefill calls: equal at 64 and 128 columns, the experts 117.8 against 123.9 ms at 4,096 (36.4 against 39.3
// at 1,024; the call -2.4 % / -3.4 %).
template <int Terms>
using WideTerms = std::conditional_t<Terms == 3, wide::ScheduleResidual<3, G>, wide::ScheduleTerms<Terms>>;

// ScheduleWideTall with Terms A4 terms an element: 128-column tiles over 192 rows, the producer's scale table, dynamic tiles, two
// stages (three terms: 44,544 bytes a stage, 93,328 a CTA, one CTA an SM). Every output's MMA sequence is Schedule's.
template <int Terms>
struct ScheduleWideTallTerms : wide::ScheduleWideTall {
    static constexpr int kTerms  = Terms;
    static constexpr int kStages = 2;
    static constexpr std::uint32_t kStageBytes =
        kTerms * (kBlockTokens * kCodeRowBytes + kBlockTokens * kScaleWordsPerRow * 4) + kRowGroups * kUnitRunBytes;
};
static_assert(wide::shared_bytes_of<ScheduleWideTallTerms<3>>() <= 99 * 1024, "sm_120's 99 KB a CTA");

// Three-term calls of kT64TermColumns columns or more (and under kTallTileColumns) run WideTerms<3> with four consumer warps of
// 64 columns (WarpTile64: half the B decodes an MMA); from kTallTileColumns ScheduleWideTallTerms<3>. The same bits as WideTerms<3>
// (every output's MMA sequence is Schedule's). RTX 5090, 2026-12-08, Inkling 2 Mini prompt experts against WideTerms<3>: the op
// bench's call at 256 / 512 columns +0.5 % (inside its spread) / -4.4 % with WarpTile64; forward-test prompt calls at 1,024 /
// 4,096 / 4,096 from 32K -0.3 / -0.7 / -0.5 % with WarpTile64 and -2.9 / -8.3 / -6.0 % with ScheduleWideTallTerms<3>.
constexpr int kT64TermColumns = 512;

// An NVFP4 bank's experts on Terms-term rows of the BF16 x (A8: two, A4R3: three).
template <int Terms>
void experts_prompt_terms(const std::uint16_t* x, std::int32_t columns, const Routing& routing, const Bank& bank, const Workspace& ws,
                          std::uint16_t* outputs, cudaStream_t stream) {
    const int entries = columns * kTopK;
    const bool narrow = columns <= kNarrowTermColumns;
    const bool tall   = Terms == 3 && columns >= kTallTileColumns;
    const bool t64    = Terms == 3 && !tall && columns >= kT64TermColumns;
    detail::plan_prompt_tiles(narrow ? 16 : tall ? kM8Tile : kTile, ws, bank, stream);
    if (narrow) {
        x_terms_kernel<true, Terms><<<entries, kXTermThreads, 0, stream>>>(x, ws);
    } else {
        term_slots_kernel<<<std::min((entries + kGatherThreads - 1) / kGatherThreads, 256), kGatherThreads, 0, stream>>>(ws, entries);
        x_terms_kernel<false, Terms><<<columns, kXTermThreads, 0, stream>>>(x, ws);
    }
    check_launch("x terms");
    const auto encode_h = [&] {
        h_terms_kernel<Terms><<<(entries + kHWarps - 1) / kHWarps, kHWarps * 32, 0, stream>>>(ws, entries);
        check_launch("h terms");
    };
    if (narrow) {
        grouped_experts<NarrowTerms<Terms>, kTermsUnit>(ws.x_amax, routing, bank, ws, outputs, encode_h, stream);
        return;
    }
    if constexpr (Terms == 3) {
        if (tall) {
            grouped_experts<ScheduleWideTallTerms<3>, kTermsUnit>(ws.x_amax, routing, bank, ws, outputs, encode_h, stream);
            return;
        }
        if (t64) {
            grouped_experts<wide::WarpTile64<WideTerms<3>>, kTermsUnit>(ws.x_amax, routing, bank, ws, outputs, encode_h, stream);
            return;
        }
    }
    grouped_experts<WideTerms<Terms>, kTermsUnit>(ws.x_amax, routing, bank, ws, outputs, encode_h, stream);
}

} // namespace

void detail::plan_prompt_tiles(int tile, const Workspace& ws, const Bank& bank, cudaStream_t stream) {
    switch (tile) {
    case 16: plan_kernel<16><<<1, kPlanThreads, 0, stream>>>(ws, bank.records, bank.record_stride); break;
    case kTile: plan_kernel<kTile><<<1, kPlanThreads, 0, stream>>>(ws, bank.records, bank.record_stride); break;
    case kM8Tile: plan_kernel<kM8Tile><<<1, kPlanThreads, 0, stream>>>(ws, bank.records, bank.record_stride); break;
    default: throw std::invalid_argument("w4a4_sparse_moe prompt: tiles of 16, 64 or 128 entries");
    }
    check_launch("plan");
}

void moe_fill_swiglu_tables(Workspace& ws, cudaStream_t stream) {
    if (ws.swiglu == nullptr) { throw std::invalid_argument("w4a4_sparse_moe: a carved workspace"); }
    fill_swiglu_tables_kernel<<<64, 1024, 0, stream>>>(ws.swiglu);
    check_launch("SwiGLU tables");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    ws.swiglu_ready = 1;
}

void moe_experts_prompt(const Activations& x, const Routing& routing, const Bank& bank, const Workspace& ws,
                        std::uint16_t* outputs, cudaStream_t stream) {
    if (bank.hidden != kHidden || bank.intermediate != kInter || bank.experts <= 0 || bank.experts > 256 ||
        x.columns <= 0 || x.columns > ws.capacity) {
        throw std::invalid_argument("w4a4_sparse_moe prompt: Inkling 2's [E, 2304, 1152] banks, 1..capacity columns");
    }
    const bool a8   = x.activation == ExpertActivation::A8;
    const bool a4r3 = x.activation == ExpertActivation::A4R3;
    const bool mx   = bank.format == ExpertFormat::Mxfp8;
    const bool a16  = x.activation == ExpertActivation::A16 || (a4r3 && mx); // A4R3's MXFP8 layers run A16's W8A16
    if ((a8 && mx) || ((a8 || a16 || a4r3) && x.x16 == nullptr)) {
        throw std::invalid_argument("w4a4_sparse_moe prompt: the checkpoint's activations, or the columns' BF16 x under A16 "
                                    "and A4R3 and, on an NVFP4 layer, under A8");
    }
    if (a8) { // an NVFP4 layer
        experts_prompt_terms<2>(x.x16, x.columns, routing, bank, ws, outputs, stream);
        return;
    }
    if (a4r3 && !mx) {
        experts_prompt_terms<3>(x.x16, x.columns, routing, bank, ws, outputs, stream);
        return;
    }
    if (a16 && !mx) {
        detail::experts_prompt_b16(x.x16, x.columns, routing, bank, ws, outputs, stream);
        return;
    }
    if (!a16 && (x.rows == nullptr || (!mx && x.amax == nullptr) || ws.x_plane == nullptr)) {
        throw std::invalid_argument("w4a4_sparse_moe prompt: the columns' checkpoint rows (NVFP4: with their amax) and a "
                                    "workspace not carved for A16");
    }
    const bool exact = detail::swiglu_caps_exact(bank.gate_softcap, bank.up_softcap);
    const int entries = x.columns * kTopK;
    // The tiles a call's kernels take: 128 entries in calls of kTallTileColumns columns (NVFP4, ScheduleWideTall) or
    // kM8Columns (MXFP8, the pipelined kernel) or more, half the passes over each expert's weights; else 64.
    const bool tall = !mx && x.columns >= kTallTileColumns;
    const bool m8         = !a16 && mx && x.columns >= kM8Columns;
    detail::plan_prompt_tiles(tall || m8 ? kM8Tile : kTile, ws, bank, stream);
    if (a16) {
        const MxA16Call call{ws, bank.records, bank.record_stride, x.x16, routing.gamma, bank.gate_softcap, bank.up_softcap,
                             outputs};
        if (ws.lora.present()) {
            if (exact) { mx_a16_grouped_kernel<false, true, true><<<a8_ctas(), kA8Threads, 0, stream>>>(call); }
            else { mx_a16_grouped_kernel<false, false, true><<<a8_ctas(), kA8Threads, 0, stream>>>(call); }
        } else if (exact) {
            mx_a16_grouped_kernel<false, true><<<a8_ctas(), kA8Threads, 0, stream>>>(call);
        } else {
            mx_a16_grouped_kernel<false, false><<<a8_ctas(), kA8Threads, 0, stream>>>(call);
        }
        check_launch("MXFP8 A16 gate/up");
        mx_a16_grouped_kernel<true, true><<<a8_ctas(), kA8Threads, 0, stream>>>(call);
        check_launch("MXFP8 A16 down");
        return;
    }
    if (mx) {
        const A8Call call{ws, bank.records, bank.record_stride, x.rows, routing.gamma, bank.gate_softcap, bank.up_softcap,
                          outputs};
        if (m8) {
            if (ws.lora.terms != nullptr) {
                exact ? launch_m8<false, true, true>(call, stream) : launch_m8<false, false, true>(call, stream);
            } else if (exact) {
                launch_m8<false, true>(call, stream);
            } else {
                launch_m8<false, false>(call, stream);
            }
            check_launch("MXFP8 pipelined gate/up");
            quantize_h_a8_kernel<<<(entries + kHWarps - 1) / kHWarps, kHWarps * 32, 0, stream>>>(ws, entries);
            check_launch("MXFP8 quantize h");
            launch_m8<true, true>(call, stream);
            check_launch("MXFP8 pipelined down");
            return;
        }
        if (ws.lora.terms != nullptr) {
            if (exact) { a8_grouped_kernel<false, true, true><<<a8_ctas(), kA8Threads, 0, stream>>>(call); }
            else { a8_grouped_kernel<false, false, true><<<a8_ctas(), kA8Threads, 0, stream>>>(call); }
        } else if (exact) {
            a8_grouped_kernel<false, true><<<a8_ctas(), kA8Threads, 0, stream>>>(call);
        } else {
            a8_grouped_kernel<false, false><<<a8_ctas(), kA8Threads, 0, stream>>>(call);
        }
        check_launch("MXFP8 gate/up");
        quantize_h_a8_kernel<<<(entries + kHWarps - 1) / kHWarps, kHWarps * 32, 0, stream>>>(ws, entries);
        check_launch("MXFP8 quantize h");
        a8_grouped_kernel<true, true><<<a8_ctas(), kA8Threads, 0, stream>>>(call);
        check_launch("MXFP8 down");
        return;
    }
    const int gather_ctas = std::min((entries * (kHidden / 16) + kGatherThreads - 1) / kGatherThreads, 4096);
    gather_x_kernel<<<gather_ctas, kGatherThreads, 0, stream>>>(x.rows, ws, entries);
    check_launch("gather x");

    // Calls of kTallTileColumns columns or more: 128-column tiles over 192 rows (ScheduleWideTall), planned above, with 128-row
    // tensor-map boxes; narrower calls 64-column tiles (ScheduleScaleTable).
    const auto encode_h = [&] {
        quantize_h_kernel<<<(entries + kHWarps - 1) / kHWarps, kHWarps * 32, 0, stream>>>(ws, entries);
        check_launch("quantize h");
    };
    if (tall) {
        grouped_experts<wide::ScheduleWideTall, 1536>(x.amax, routing, bank, ws, outputs, encode_h, stream);
    } else {
        grouped_experts<wide::ScheduleScaleTable, 1536>(x.amax, routing, bank, ws, outputs, encode_h, stream);
    }
}

} // namespace infernix::ops::w4a4_moe
