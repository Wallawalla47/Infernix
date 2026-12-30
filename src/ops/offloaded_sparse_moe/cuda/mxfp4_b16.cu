// Nano's prompt experts over BF16 activations (WideA16::kBf16 on an MXFP4 bank): the jobs of a prompt pass on block-scaled E4M3 tensor cores,
// every activation as two MXFP8 terms. The pipeline of wide_expert_b16.cu at the ungated RG16 MXFP4 record:
//
//   A operand, activations: each column's x (up, by token) or h (down, by dispatch position) as records of 64 values (kRecord bytes: the
//     first terms' codes, the second terms', then four UE8M0 words). A term covers 32 values under one power of two. The first takes a value
//     to four significant bits and the second what that left, under a scale 2^-4 of the first's: together a BF16 value whole, unless it is
//     less than 2^-14 of its group's largest, and then to 2^-22 of that.
//   B operand, weights: the record's 272-byte units (16 rows x 32 E2M1 codes, a UE8M0 word a row) as stored, or eight row groups' as one
//     unit of the load's tall form (Tall down matrices, mxfp4_tall.h). E2M1 values are E4M3 values; the tensor core applies both operands'
//     scales.
//   Per output one FP32 chain over the 32-value groups in ascending K, each group's first term before its second, then one BF16 rounding.
//     Up outputs take the bank's clamped ReLU squared table; a consumer warp holds whole groups of 32 of them.
//
// The chain is the same in both tile shapes and a group's scales follow its own column alone, so a column's bits depend on neither the
// call's width nor its other columns.

#include "ops/offloaded_sparse_moe/cuda/passes.h"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.cuh"
#include "ops/offloaded_sparse_moe/mxfp4_tall.h"

#include "core/device.h"
#include "ops/common/mbarrier.cuh"
#include "ops/common/mma.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace infernix::ops::moe_nvfp4 {
namespace {

namespace wide = offloaded_moe::wide;
namespace tall = offloaded_moe::tall;
using wide::bulk_load;
using bf16 = __nv_bfloat16;

constexpr int kX = offloaded_moe::kMistral5Shape.hidden, kH = offloaded_moe::kMistral5Shape.intermediate;
constexpr int kStageK = wide::kPairValues, kRecord = wide::kPairRecordBytes;
constexpr int kUnit   = static_cast<int>(offloaded_moe::kMxfp4UnitBytes); // 16 rows x 32 elements
constexpr int kRun    = kStageK / 32 * kUnit;                             // a row group's units of one stage
constexpr std::size_t kUpBytes = offloaded_moe::mxfp4_up_bytes(offloaded_moe::kMistral5Shape);
// Records lie back to back in shared memory: 144 bytes apart, the rows of an ldmatrix sit in distinct banks.
static_assert(kStageK == 64 && kRecord == 2 * kStageK + 16 && kUnit == 272 && kRun % 16 == 0);

// Cols columns x RowGroups x 16 rows, a consumer warp two row groups, PerSm CTAs an SM. The tensor cores take an MXFP8 product of these
// shapes in 16 clocks and a BF16 one of half the depth in 32 (RTX 5090), so a warp needs 32 rows for each load of activations to feed four.
// Two producer warps. A bulk copy takes its addresses from uniform registers and an SM about 50 clocks, whatever its size: as bulk copies the
// 64 columns' records of a stage took twice as long as the products on them. So they come 16 bytes a lane, and only the weights in bulk.
template <int Cols, int RowGroups, int Stages, int PerSm>
struct Tile {
    static constexpr int kColumns     = Cols;
    static constexpr int kRowGroups   = RowGroups;
    static constexpr int kStages      = Stages;
    static constexpr int kPerSm       = PerSm;
    static constexpr int kMmaTiles    = Cols / 16;
    static constexpr int kWarps       = RowGroups / 2;
    static constexpr int kProducers   = 2;
    static constexpr int kThreads     = (kWarps + kProducers) * 32;
    static constexpr int kPieces      = Cols * kRecord / 16; // of a stage's activations
    struct Storage {
        alignas(128) std::uint8_t a[Stages][Cols * kRecord];
        alignas(128) std::uint8_t b[Stages][RowGroups * kRun];
        alignas(8) std::uint64_t full[Stages];
        alignas(8) std::uint64_t empty[Stages];
    };
    static_assert(Cols % 16 == 0 && RowGroups % 2 == 0 && kThreads >= 64 && RowGroups <= 32 && PerSm * (sizeof(Storage) + 1024) <= 102400);
};
using WideTile   = Tile<wide::kTileColumns, 16, 4, 1>;
using NarrowTile = Tile<wide::kB16NarrowTileColumns, 8, 6, 2>;

struct Args {
    MoeDispatch dispatch;
    const std::uint8_t* const* job_records;
    const std::uint8_t* x;
    std::uint8_t* h;
    std::uint16_t* outputs;
    const std::uint16_t* relu2;
    const std::int32_t* tiles; // [count][2]: job, first column
    const std::int32_t* count;
    int top_k;
    ExpertLoraHook lora; // MoeExpertSource::lora
};

// The pass's work tiles in job order, of the jobs of more than `least` columns. At most kMaxPassJobs jobs a pass, so two rounds of 256.
constexpr int kPlanThreads = 256;
__global__ void __launch_bounds__(kPlanThreads)
    plan_kernel(MoeDispatch d, int base, int jobs, int columns, int least, std::int32_t* tiles, std::int32_t* count) {
    __shared__ int counts[kPlanThreads];
    const int id = static_cast<int>(threadIdx.x);
    const int live = min(base + jobs, *d.job_count);
    int total = 0;
    for (int first = base; first < live; first += kPlanThreads) {
        const int job = first + id;
        int n = 0;
        if (job < live) {
            const int expert = d.jobs[job];
            n = d.offsets[expert + 1] - d.offsets[expert];
            n = n > least ? (n + columns - 1) / columns : 0;
        }
        counts[id] = n;
        __syncthreads();
        int before = 0, all = 0;
        for (int i = 0; i < kPlanThreads; ++i) {
            if (i == id) { before = all; }
            all += counts[i];
        }
        for (int i = 0; i < n; ++i) {
            tiles[2 * (total + before + i)]     = job;
            tiles[2 * (total + before + i) + 1] = i * columns;
        }
        total += all;
        __syncthreads();
    }
    if (id == 0) { *count = total; }
}

__device__ __forceinline__ std::uint16_t output(float acc) {
    return isfinite(acc) ? canon::f32_to_bf16_rn(acc) : std::uint16_t{0x7FC0U};
}

// The two terms of values that share a group.
struct Scale {
    float inverse;
    unsigned words; // the first term's UE8M0 word, the second's 16 bits up
    bool live;
    // `peak`: the group's largest magnitude in BF16. 448 = 1.75 * 2^8. A group with an infinity or a NaN becomes NaN.
    __device__ __forceinline__ explicit Scale(unsigned peak) {
        const int e = max(0, static_cast<int>(peak >> 7) - 8 + ((peak & 127U) > 96));
        const bool finite = peak < 0x7F80U;
        live    = e > 4 && finite; // the second term's scale is a UE8M0 word too: a group below 2^-115 counts as zero
        inverse = __uint_as_float((254U - static_cast<unsigned>(e)) << 23);
        words   = finite ? static_cast<unsigned>(e) | static_cast<unsigned>(max(e - 4, 0)) << 16 : 0x00FF00FFU;
    }
    // Codes of two BF16 values: the first terms' in the low half, the second terms' in the high.
    __device__ __forceinline__ unsigned encode(unsigned u, unsigned v) const {
        if (!live) { return 0; }
        const float2 value = make_float2(__uint_as_float(u << 16) * inverse, __uint_as_float(v << 16) * inverse);
        const __nv_fp8x2_storage_t first = __nv_cvt_float2_to_fp8x2(value, __NV_SATFINITE, __NV_E4M3);
        const __half2_raw raw = __nv_cvt_fp8x2_to_halfraw2(first, __NV_E4M3);
        const float2 kept     = __half22float2(*reinterpret_cast<const __half2*>(&raw));
        const float2 left     = make_float2((value.x - kept.x) * 16.0F, (value.y - kept.y) * 16.0F);
        return static_cast<unsigned>(first) | static_cast<unsigned>(__nv_cvt_float2_to_fp8x2(left, __NV_SATFINITE, __NV_E4M3)) << 16;
    }
};

// Every column's x: a thread a group of 32.
constexpr int kEncodeThreads = 256;
__global__ void __launch_bounds__(kEncodeThreads) encode_x_kernel(const bf16* __restrict__ x, int groups, std::uint8_t* __restrict__ records) {
    const int i = static_cast<int>(blockIdx.x) * kEncodeThreads + static_cast<int>(threadIdx.x);
    if (i >= groups) { return; }
    const auto* from = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(i) * 32);
    auto* record     = records + static_cast<std::size_t>(i / 2) * kRecord;
    unsigned pairs[16], top = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint4 v = from[p];
        pairs[4 * p] = v.x, pairs[4 * p + 1] = v.y, pairs[4 * p + 2] = v.z, pairs[4 * p + 3] = v.w;
#pragma unroll
        for (int j = 0; j < 4; ++j) { top = __vmaxu2(top, pairs[4 * p + j] & 0x7FFF7FFFU); }
    }
    const Scale scale(max(top & 0xFFFFU, top >> 16));
    unsigned first[8], second[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned lo = scale.encode(pairs[2 * j] & 0xFFFFU, pairs[2 * j] >> 16), hi = scale.encode(pairs[2 * j + 1] & 0xFFFFU, pairs[2 * j + 1] >> 16);
        first[j]  = (lo & 0xFFFFU) | hi << 16;
        second[j] = lo >> 16 | (hi & 0xFFFF0000U);
    }
    auto* codes = reinterpret_cast<uint4*>(record + 32 * (i & 1));
    codes[0] = make_uint4(first[0], first[1], first[2], first[3]);
    codes[1] = make_uint4(first[4], first[5], first[6], first[7]);
    codes[4] = make_uint4(second[0], second[1], second[2], second[3]);
    codes[5] = make_uint4(second[4], second[5], second[6], second[7]);
    record[2 * kStageK + (i & 1)]     = static_cast<std::uint8_t>(scale.words);
    record[2 * kStageK + 2 + (i & 1)] = static_cast<std::uint8_t>(scale.words >> 16);
}

// Lane i names row i of two 16 x 16 byte matrices (rows 0 to 15 of each); lane 4 g + t gets bytes g (r0) and g + 8 (r1) of the first's rows
// 4 t to 4 t + 3 and, in r2 and r3, the second's.
__device__ __forceinline__ void ldmatrix_b8_x2_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m16n16.trans.x2.shared.b8 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void load16(void* destination, const void* source) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(smem_addr(destination)), "l"(source) : "memory");
}
// Arrives, for this thread, when its load16 copies so far have landed. The barrier's count includes it.
__device__ __forceinline__ void arrive_when_loaded(std::uint64_t* barrier) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" : : "r"(smem_addr(barrier)) : "memory");
}

// Four E2M1 codes (the low nibbles) as E4M3 codes.
__device__ __forceinline__ unsigned widen(unsigned v) {
    const unsigned indices = v & 0x07070707U;
    const unsigned pairs   = (indices | (indices >> 4)) & 0x00FF00FFU;
    return __byte_perm(0x3C383000U, 0x4C484440U, pairs | (pairs >> 8)) | ((v & 0x08080808U) << 4);
}

template <bool Up, bool Tall, class S, bool kLora>
__global__ void __launch_bounds__(S::kThreads, S::kPerSm) mxfp4_b16_kernel(const Args p) {
    static_assert(!Tall || (!Up && S::kRowGroups % tall::kGroups == 0));
    static_assert(tall::line_byte(6, 5) == 32 + 16 + 4 * 2 + 1 && tall::kLineBytes == 64, "row_of names the tall form's bytes");
    // A stage's weights arrive a row group at a time, or a band of eight.
    constexpr int kLoads     = S::kRowGroups / (Tall ? tall::kGroups : 1);
    constexpr int kLoadRows  = S::kRowGroups / kLoads; // its row groups
    constexpr int kK         = Up ? kX : kH;
    constexpr int kRows      = Up ? kH : kX;
    constexpr int kKTiles    = kK / kStageK;
    constexpr int kRowBlocks = kRows / (16 * S::kRowGroups);
    constexpr int kMt        = S::kMmaTiles;
    constexpr std::size_t kOffset       = Up ? 0 : kUpBytes;
    constexpr std::size_t kRowGroupSize = static_cast<std::size_t>(kK / 32) * kUnit;
    constexpr std::size_t kActs         = static_cast<std::size_t>(kKTiles) * kRecord; // a column's records
    static_assert(kK % kStageK == 0 && kRows % (16 * S::kRowGroups) == 0);
    extern __shared__ __align__(128) unsigned char shared_bytes[];
    auto& shared = *reinterpret_cast<typename S::Storage*>(shared_bytes);
    // Written by the plan before this launch.
    const int work = *p.count * kRowBlocks;
    if (static_cast<int>(blockIdx.x) >= work) { return; }
    const MoeDispatch& d = p.dispatch;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < S::kStages; ++s) {
            cta_mbarrier_init(&shared.full[s], 33); // each lane of the activations' warp, one of the weights'
            cta_mbarrier_init(&shared.empty[s], S::kWarps);
        }
        cta_mbarrier_fence_init();
    }
    __syncthreads();

    if (threadIdx.x < 32 * S::kProducers) {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const bool acts = threadIdx.x < 32;
        constexpr int kPerLane = (S::kPieces + 31) / 32;
        int it         = 0;
#pragma unroll 1
        for (int w = static_cast<int>(blockIdx.x); w < work; w += static_cast<int>(gridDim.x)) {
            const int tile = w / kRowBlocks, block = w % kRowBlocks;
            const int job = p.tiles[2 * tile], column = p.tiles[2 * tile + 1];
            const auto* record = p.job_records[job];
            if (record == nullptr) { continue; }
            const int expert  = d.jobs[job];
            const int first   = d.offsets[expert] + column;
            const int columns = min(S::kColumns, d.offsets[expert + 1] - first);
            const auto* matrix = record + kOffset + static_cast<std::size_t>(block) * S::kRowGroups * kRowGroupSize;
            // Consecutive lanes take consecutive pieces of a column's record.
            const std::uint8_t* pieces[kPerLane];
#pragma unroll
            for (int i = 0; i < kPerLane; ++i) {
                const int piece = lane + 32 * i, col = piece / (kRecord / 16);
                pieces[i]       = nullptr;
                if (acts && col < columns) {
                    const int entry = first + col;
                    pieces[i] = (Up ? p.x + static_cast<std::size_t>(d.entries[entry] / p.top_k) * kActs : p.h + static_cast<std::size_t>(entry) * kActs) +
                                piece % (kRecord / 16) * 16;
                }
            }
            const auto* run = matrix + static_cast<std::size_t>(lane * kLoadRows) * kRowGroupSize;
#pragma unroll 1
            for (int k = 0; k < kKTiles; ++k, ++it) {
                const int stage = it % S::kStages;
                if (lane == 0) { cta_mbarrier_wait(&shared.empty[stage], 1U ^ ((static_cast<unsigned>(it) / S::kStages) & 1U)); }
                if (acts) {
                    __syncwarp();
#pragma unroll
                    for (int i = 0; i < kPerLane; ++i) {
                        if (pieces[i] != nullptr) { load16(shared.a[stage] + (lane + 32 * i) * 16, pieces[i] + static_cast<std::size_t>(k * kRecord)); }
                    }
                    arrive_when_loaded(&shared.full[stage]);
                } else {
                    if (lane == 0) { cta_mbarrier_arrive_expect_tx(&shared.full[stage], S::kRowGroups * kRun); }
                    __syncwarp();
                    if (lane < kLoads) {
                        bulk_load(shared.b[stage] + lane * kLoadRows * kRun, run + static_cast<std::size_t>(k * kLoadRows * kRun), kLoadRows * kRun,
                                  &shared.full[stage]);
                    }
                }
            }
        }
        return;
    }

    const int consumer = static_cast<int>(threadIdx.x) - 32 * S::kProducers;
    const int lane = consumer & 31, warp = consumer >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int a_row = lane & 15, a_piece = 16 * (lane >> 4);
    const int scale_row = ((lane & 1) << 3) | g; // the A row whose scale the tensor core takes from this lane
    // The warp's 32 rows are four B operands of eight, r = 2 f + nibble. Stored form: rows 16 f + 8 nibble + n of its two row groups. Tall form:
    // the 16 bytes of a line that hold rows 16 a + i and 16 a + i + 8 of a = 4 high + (b >> 2), i = 4 low + (b & 3), b = 8 f + n.
    const int high = warp >> 1 & 1, low = warp & 1; // tall form
    const auto row_of = [&](int r, int n) {
        const int b = 8 * (r >> 1) + n;
        if constexpr (Tall) { return tall::kRows * (warp >> 2) + 16 * (4 * high + (b >> 2)) + 4 * low + (b & 3) + 8 * (r & 1); }
        else { return 32 * warp + 8 * r + n; }
    };
    int it = 0;
#pragma unroll 1
    for (int w = static_cast<int>(blockIdx.x); w < work; w += static_cast<int>(gridDim.x)) {
        const int tile = w / kRowBlocks, block = w % kRowBlocks;
        const int job = p.tiles[2 * tile], column = p.tiles[2 * tile + 1];
        if (p.job_records[job] == nullptr) { continue; } // in step with the producer
        const int expert  = d.jobs[job];
        const int first   = d.offsets[expert] + column;
        const int columns = min(S::kColumns, d.offsets[expert + 1] - first);
        const int live    = (columns + 15) / 16;
        float acc[kMt][4][4] = {};
        // L live 16-column MMA tiles, a compile-time count: no guard inside the hot loop.
        const auto k_loop = [&](auto tiles) {
            constexpr int L = decltype(tiles)::value;
#pragma unroll 1
            for (int k = 0; k < kKTiles; ++k, ++it) {
                const int stage = it % S::kStages;
                cta_mbarrier_wait(&shared.full[stage], (static_cast<unsigned>(it) / S::kStages) & 1U);
                const auto* rows  = shared.a[stage];
                const auto* units = shared.b[stage] + (Tall ? (warp >> 2) * tall::kGroups : 2 * warp) * kRun;
                unsigned sa[L];
#pragma unroll
                for (int m = 0; m < L; ++m) { sa[m] = *reinterpret_cast<const unsigned*>(rows + (m * 16 + scale_row) * kRecord + 2 * kStageK); }
                const auto half = [&](auto which) {
                    constexpr int u = decltype(which)::value; // 32 of the stage's values
                    unsigned b[4][2], sb[4];
                    if constexpr (Tall) {
                        const auto* unit = units + u * tall::kUnitBytes;
                        unsigned v[4];
                        ldmatrix_b8_x2_t(v[0], v[1], v[2], v[3], smem_addr(unit + tall::kLineBytes * lane + 32 * high + 16 * low));
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            b[r][0] = widen(v[r >> 1] >> (4 * (r & 1)));
                            b[r][1] = widen(v[2 + (r >> 1)] >> (4 * (r & 1)));
                            sb[r]   = unit[tall::kScales + row_of(r, g) % tall::kRows];
                        }
                    } else {
#pragma unroll
                        for (int f = 0; f < 2; ++f) {
                            const auto* unit  = units + f * kRun + u * kUnit;
                            const unsigned v0 = *reinterpret_cast<const unsigned*>(unit + 32 * t + 4 * g);
                            const unsigned v1 = *reinterpret_cast<const unsigned*>(unit + 128 + 32 * t + 4 * g);
#pragma unroll
                            for (int n = 0; n < 2; ++n) {
                                b[2 * f + n][0] = widen(v0 >> (4 * n));
                                b[2 * f + n][1] = widen(v1 >> (4 * n));
                                sb[2 * f + n]   = unit[256 + 8 * n + g];
                            }
                        }
                    }
                    const auto term = [&](auto number) {
                        constexpr int n = decltype(number)::value;
#pragma unroll
                        for (int m = 0; m < L; ++m) {
                            unsigned a[4];
                            ldmatrix_x4(a[0], a[1], a[2], a[3], smem_addr(rows + (m * 16 + a_row) * kRecord + a_piece + kStageK * n + 32 * u));
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                mma_fp8_e4m3_block_scaled<2 * n + u, 0>(acc[m][r][0], acc[m][r][1], acc[m][r][2], acc[m][r][3], a[0], a[1], a[2], a[3],
                                                                        b[r][0], b[r][1], sa[m], sb[r]);
                            }
                        }
                    };
                    term(std::integral_constant<int, 0>{});
                    term(std::integral_constant<int, 1>{});
                };
                half(std::integral_constant<int, 0>{});
                half(std::integral_constant<int, 1>{});
                fence_reads_before_async_refill();
                __syncwarp();
                if (lane == 0) { cta_mbarrier_arrive(&shared.empty[stage]); }
            }
        };
        static_assert(kMt == 1 || kMt == 4);
        if (live == kMt) {
            k_loop(std::integral_constant<int, kMt>{});
        } else if constexpr (kMt == 4) {
            if (live == 1) { k_loop(std::integral_constant<int, 1>{}); }
            else if (live == 2) { k_loop(std::integral_constant<int, 2>{}); }
            else { k_loop(std::integral_constant<int, 3>{}); }
        }
        // The stages belong to the next tile now: registers and global memory only.
        const int block_row = block * S::kRowGroups * 16;
#pragma unroll
        for (int m = 0; m < kMt; ++m) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int col = m * 16 + g + 8 * half;
                if constexpr (!Up) {
                    if (col >= columns) { continue; }
                    auto* out = p.outputs + static_cast<std::size_t>(d.entries[first + col]) * kX + block_row;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        *reinterpret_cast<std::uint32_t*>(out + row_of(r, 2 * t)) =
                            output(acc[m][r][2 * half]) | static_cast<std::uint32_t>(output(acc[m][r][2 * half + 1])) << 16;
                    }
                } else {
                    // The column's group of 32: four lanes hold elements 8 r + 2 t and the next of each r.
                    const int slot = kLora && col < columns ? d.entries[first + col] : 0;
                    unsigned h[4], top = 0;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const auto act = [&](int j) -> unsigned {
                            if constexpr (kLora) {
                                if (col >= columns) { return 0; } // no such entry
                            }
                            return expert_lora::table_activation<kLora>(p.lora, slot, block_row + row_of(r, 2 * t + j), output(acc[m][r][2 * half + j]),
                                                                        p.relu2);
                        };
                        h[r] = act(0) | act(1) << 16;
                        top  = __vmaxu2(top, h[r] & 0x7FFF7FFFU);
                    }
                    top = max(top & 0xFFFFU, top >> 16);
#pragma unroll
                    for (int mask = 1; mask <= 2; mask <<= 1) { top = max(top, __shfl_xor_sync(0xFFFFFFFFU, top, mask)); }
                    const Scale scale(top);
#pragma unroll
                    for (int r = 0; r < 4; ++r) { h[r] = scale.encode(h[r] & 0xFFFFU, h[r] >> 16); }
                    // Lane t gathers r = t of the four lanes: eight consecutive codes of each term.
                    const bool odd = t & 1, upper = t & 2;
                    const unsigned x0 = __shfl_xor_sync(0xFFFFFFFFU, odd ? h[0] : h[1], 1), x1 = __shfl_xor_sync(0xFFFFFFFFU, odd ? h[2] : h[3], 1);
                    const unsigned p0[2] = {odd ? x0 : h[0], odd ? h[1] : x0}, p1[2] = {odd ? x1 : h[2], odd ? h[3] : x1};
                    const unsigned y0 = __shfl_xor_sync(0xFFFFFFFFU, upper ? p0[0] : p1[0], 2), y1 = __shfl_xor_sync(0xFFFFFFFFU, upper ? p0[1] : p1[1], 2);
                    const unsigned q[4] = {upper ? y0 : p0[0], upper ? y1 : p0[1], upper ? p1[0] : y0, upper ? p1[1] : y1};
                    if (col >= columns) { continue; }
                    const int row = block_row + 32 * warp;
                    auto* record  = p.h + static_cast<std::size_t>(first + col) * (kH / kStageK * kRecord) + row / kStageK * kRecord;
                    auto* codes   = record + row % kStageK + 8 * t;
                    *reinterpret_cast<uint2*>(codes)           = make_uint2((q[0] & 0xFFFFU) | q[1] << 16, (q[2] & 0xFFFFU) | q[3] << 16);
                    *reinterpret_cast<uint2*>(codes + kStageK) = make_uint2(q[0] >> 16 | (q[1] & 0xFFFF0000U), q[2] >> 16 | (q[3] & 0xFFFF0000U));
                    if (t == 0) {
                        record[2 * kStageK + (warp & 1)]     = static_cast<std::uint8_t>(scale.words);
                        record[2 * kStageK + 2 + (warp & 1)] = static_cast<std::uint8_t>(scale.words >> 16);
                    }
                }
            }
        }
    }
}

template <bool Up, bool Tall, class S, bool kLora = false>
void launch(const Args& args, cudaStream_t stream) {
    constexpr int bytes = static_cast<int>(sizeof(typename S::Storage));
    static constexpr auto kernel = mxfp4_b16_kernel<Up, Tall, S, kLora>;
    static const bool configured = [] {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        return true;
    }();
    (void)configured;
    const int ctas = wide::persistent_ctas() / wide::Schedule::kMinBlocksPerSm * S::kPerSm;
    kernel<<<ctas, S::kThreads, bytes, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <class S>
void run(const Args& args, bool raised, cudaStream_t stream) {
    args.lora.present() ? launch<true, false, S, true>(args, stream) : launch<true, false, S>(args, stream);
    if (raised) { launch<false, true, S>(args, stream); }
    else { launch<false, false, S>(args, stream); }
}

} // namespace

// Every column's x as records, once a call.
void launch_encode_mxfp4_b16(const Tensor& x, std::uint8_t* records, cudaStream_t stream) {
    const int groups = static_cast<int>(x.ne[1]) * (kX / 32);
    encode_x_kernel<<<static_cast<unsigned>((groups + kEncodeThreads - 1) / kEncodeThreads), kEncodeThreads, 0, stream>>>(static_cast<const bf16*>(x.data), groups,
                                                                                                                         records);
    CUDA_CHECK(cudaGetLastError());
}

// One serial pass over staged or resident records. Passes of a call share the tile list, in stream order.
void launch_pass_mxfp4_b16(const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k, const std::uint8_t* const* job_records, int base, int jobs,
                           const offloaded_moe::wide::ExpertsWorkspace& layout, bf16* outputs, cudaStream_t stream, int columns) {
    const int tile = wide::b16_tile_columns(columns);
    const int least = source.wide_a16 == offloaded_moe::WideA16::kBf16Wide ? offloaded_moe::kMixedExactColumns : 0; // the exact pass has those
    plan_kernel<<<1, kPlanThreads, 0, stream>>>(dispatch, base, jobs, tile, least, layout.tiles, layout.pass_tiles);
    CUDA_CHECK(cudaGetLastError());
    const Args args{dispatch, job_records, layout.x_terms_plane, layout.h_rows, reinterpret_cast<std::uint16_t*>(outputs), source.ggml.relu2,
                    layout.tiles, layout.pass_tiles, top_k, source.lora};
    if (tile == NarrowTile::kColumns) { run<NarrowTile>(args, source.ggml.tall_down, stream); }
    else { run<WideTile>(args, source.ggml.tall_down, stream); }
}

} // namespace infernix::ops::moe_nvfp4
