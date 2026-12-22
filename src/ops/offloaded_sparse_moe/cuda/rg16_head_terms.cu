// rg16_head_terms (include/infernix/ops/rg16_linear.h): Muse Glimmer 1.5's output head with its activations as three 4-bit terms, on
// the 4-bit tensor cores. The exact head (rg16_linear.cu) takes 16-bit activations apart into three integer products and reads the
// matrix once for every 64 columns; here a column's terms are three products of a quarter of the time each, and one tile holds up to
// 128 columns, so a call reads its 756 MB once.
//
// A CTA an SM runs over its row groups in rounds. Each consumer warp owns one 16-row group a round and up to 64 columns; at 128 two
// warps share a group. A producer warp stages 128 elements of the columns' terms and of the groups' units with bulk copies, two stages
// deep. The terms of a K64 step go into one FP32 chain over K, term by term, so a column's bits depend on neither the call's width nor
// its other columns.

#include "infernix/ops/rg16_linear.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/mbarrier.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/nvfp4/nvfp4_column_encode.cuh"
#include "ops/offloaded_sparse_moe/cuda/rg16_fragments.cuh"
#include "ops/offloaded_sparse_moe/cuda/rg16_head.cuh"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace infernix::ops {
namespace {

namespace moe  = offloaded_moe;
namespace wide = offloaded_moe::wide;

constexpr int kTerms = kHeadTerms;
constexpr int kRows = 202048, kK = 6656, kGroups = kRows / 16, kBlocks = kK / 16;
constexpr int kStageUnits = 8, kSteps = kBlocks / kStageUnits; // 128 elements a stage
constexpr int kRun        = kStageUnits * static_cast<int>(moe::kUnitBytes);
constexpr int kStages     = 2;
constexpr int kCodeBytes = 64, kScaleBytes = 8; // of a column's term, a stage
constexpr int kMostCtas = 256;
static_assert(kBlocks % kStageUnits == 0 && kRows % 16 == 0);

// A tile of `Columns` columns and its row groups: of the 12,628 on 170 SMs, 25 make 2.97 rounds and 15 pairs of warps 4.95.
template <int Columns>
struct Shape {
    static_assert(Columns == 16 || Columns == 32 || Columns == 64 || Columns == 128);
    static constexpr int kColumns   = Columns;
    static constexpr int kSides     = Columns > 64 ? 2 : 1;           // warps of a row group
    static constexpr int kMmas      = Columns / kSides / 16;          // a warp's 16-column products
    static constexpr int kGroups    = Columns > 64 ? 15 : 25;
    static constexpr int kConsumers = kGroups * kSides;
    static constexpr int kThreads   = (kConsumers + 1) * 32;
    static constexpr int kPlanes    = kTerms * Columns * (kCodeBytes + kScaleBytes); // bytes of a stage: [term][column] codes, then scales
};

// The planes of a tile: [step][Shape::kPlanes].
constexpr std::size_t planes_bytes(int columns) { return static_cast<std::size_t>(kSteps) * kTerms * columns * (kCodeBytes + kScaleBytes); }

// Byte of the 16-byte segment `segment` of a tile row's 64 code bytes: the segments swizzled by row, for conflict-free ldmatrix.
__host__ __device__ constexpr int code_segment(int row, int segment) { return 16 * (segment ^ ((row >> 1) & 3)); }

// Eight codes k0 .. k7, lowest first, as the record's units hold theirs: element j and j + 4 a byte (wide::plane_block).
__device__ __forceinline__ std::uint32_t paired_codes(std::uint32_t w) {
    const auto spread = [](std::uint32_t v) {
        v = (v | v << 8) & 0x00FF00FFU;
        return (v | v << 4) & 0x0F0F0F0FU;
    };
    return spread(w & 0xFFFFU) | spread(w >> 16) << 4;
}

// One CTA a column.
__global__ __launch_bounds__(256, 2) void encode_kernel(const __nv_bfloat16* __restrict__ x, std::uint8_t* __restrict__ planes, float* __restrict__ inverse,
                                                        int tile_columns) {
    pdl::enter();
    const int column = static_cast<int>(blockIdx.x);
    const auto* from = x + static_cast<std::size_t>(column) * kK;
    std::uint32_t top;
    const float undo = detail::encode_nvfp4_column_with<kK, kTerms>(
        0.F,
        [&](int group, std::uint32_t(&words)[8]) {
            const uint4 low = load_vec<uint4>(from + group * 16), high = load_vec<uint4>(from + group * 16 + 8);
            words[0] = low.x, words[1] = low.y, words[2] = low.z, words[3] = low.w;
            words[4] = high.x, words[5] = high.y, words[6] = high.z, words[7] = high.w;
        },
        [&](int term, int group, uint2 code, std::uint8_t scale) {
            const int position = wide::plane_block(group % kStageUnits), row = term * tile_columns + column;
            auto* stage = planes + static_cast<std::size_t>(group / kStageUnits) * (kTerms * tile_columns * (kCodeBytes + kScaleBytes));
            store_vec(stage + row * kCodeBytes + code_segment(row, position / 2) + position % 2 * 8, make_uint2(paired_codes(code.x), paired_codes(code.y)));
            stage[kTerms * tile_columns * kCodeBytes + row * kScaleBytes + position] = scale;
        },
        top);
    if (threadIdx.x == 0) { inverse[column] = top >= 0x7F80U ? __uint_as_float(0x7FC00000U) : undo; } // an Inf or NaN gives a column of NaN
}

template <class S>
struct Storage {
    alignas(128) std::uint8_t planes[kStages][S::kPlanes];
    alignas(128) std::uint8_t units[kStages][S::kGroups * kRun];
    unsigned long long best[S::kColumns]; // rg16_head_key of each column's best logit
    HeadColumn columns[S::kColumns];
    alignas(8) std::uint64_t full[kStages];
    alignas(8) std::uint64_t empty[kStages];
};

// Asked: columns' requests and winners; without, every logit is stored.
template <class S, bool Asked>
__global__ __launch_bounds__(S::kThreads, 1) void tile_kernel(const std::uint8_t* __restrict__ planes, const float* __restrict__ inverse,
                                                              const std::uint8_t* __restrict__ matrix, float multiplier, int n, float* __restrict__ out,
                                                              detail::Rg16HeadArgs head) {
    extern __shared__ __align__(128) unsigned char smem_raw[];
    auto& shared = *reinterpret_cast<Storage<S>*>(smem_raw);
    pdl::enter_streaming();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < kStages; ++stage) {
            cta_mbarrier_init(&shared.full[stage], 1);
            cta_mbarrier_init(&shared.empty[stage], S::kConsumers);
        }
        cta_mbarrier_fence_init();
    }
    if (static_cast<int>(threadIdx.x) < S::kColumns) {
        shared.best[threadIdx.x] = 0ULL;
        if (Asked && static_cast<int>(threadIdx.x) < n) { shared.columns[threadIdx.x] = head.columns[threadIdx.x]; }
    }
    __syncthreads();

    const int lane = static_cast<int>(threadIdx.x) & 31, warp = static_cast<int>(threadIdx.x) >> 5;
    const int stride = static_cast<int>(gridDim.x) * S::kGroups;
    int it = 0;
    if (warp == S::kConsumers) { // the producer
#pragma unroll 1
        for (int first = static_cast<int>(blockIdx.x) * S::kGroups; first < kGroups; first += stride) {
            const int groups          = min(S::kGroups, kGroups - first);
            const std::uint8_t* units = matrix + static_cast<std::size_t>(first + lane) * kBlocks * moe::kUnitBytes;
#pragma unroll 1
            for (int step = 0; step < kSteps; ++step, ++it) {
                const int stage = it % kStages;
                if (lane == 0) {
                    cta_mbarrier_wait(&shared.empty[stage], 1U ^ ((static_cast<unsigned>(it) / kStages) & 1U));
                    cta_mbarrier_arrive_expect_tx(&shared.full[stage], static_cast<std::uint32_t>(S::kPlanes + groups * kRun));
                    wide::bulk_load(shared.planes[stage], planes + static_cast<std::size_t>(step) * S::kPlanes, S::kPlanes, &shared.full[stage]);
                }
                __syncwarp();
                if (lane < groups) { wide::bulk_load(shared.units[stage] + lane * kRun, units + step * kRun, kRun, &shared.full[stage]); }
            }
        }
    } else {
        const int slot = warp / S::kSides, side = S::kColumns / S::kSides * (warp % S::kSides);
        const int live = (n - side + 15) / 16; // the products that hold a column of the call
        const int g = lane >> 2, t = lane & 3;
        // The fragments and scales of nvfp4_a4_tma_kernel.
        const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3), a_segment = lane >> 4, scale_row = ((lane & 1) << 3) | g;
#pragma unroll 1
        for (int first = static_cast<int>(blockIdx.x) * S::kGroups; first < kGroups; first += stride) {
            float acc[S::kMmas][2][4] = {};
#pragma unroll 1
            for (int step = 0; step < kSteps; ++step, ++it) {
                const int stage = it % kStages;
                cta_mbarrier_wait(&shared.full[stage], (static_cast<unsigned>(it) / kStages) & 1U);
                const std::uint8_t* const codes  = shared.planes[stage];
                const std::uint8_t* const scales = codes + kTerms * S::kColumns * kCodeBytes;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    unsigned b[2][2], b_scale[2];
                    wide::rg16_fragments(shared.units[stage] + slot * kRun + half * 4 * static_cast<int>(moe::kUnitBytes), g, t, b[0], b[1], b_scale[0], b_scale[1]);
#pragma unroll
                    for (int m = 0; m < S::kMmas; ++m) {
                        if (m >= live) { continue; }
#pragma unroll
                        for (int term = 0; term < kTerms; ++term) {
                            const int base = term * S::kColumns + side + 16 * m, row = base + a_row;
                            unsigned a[4];
                            ldmatrix_x4(a[0], a[1], a[2], a[3], smem_addr(codes + row * kCodeBytes + code_segment(row, 2 * half + a_segment)));
                            const unsigned a_scale = load_vec<unsigned>(scales + (base + scale_row) * kScaleBytes + half * 4);
#pragma unroll
                            for (int r = 0; r < 2; ++r) {
                                mma_nvfp4_e4m3(acc[m][r][0], acc[m][r][1], acc[m][r][2], acc[m][r][3], a[0], a[1], a[2], a[3], b[r][0], b[r][1], a_scale,
                                               b_scale[r]);
                            }
                        }
                    }
                }
                fence_reads_before_async_refill();
                __syncwarp();
                if (lane == 0) { cta_mbarrier_arrive(&shared.empty[stage]); }
            }
            if (first + slot >= kGroups) { continue; } // an absent row group's stale units
            // Lane (g, t) holds columns g and g + 8 of each product against rows 2t, 2t + 1 (and + 8) of the warp's row group.
#pragma unroll
            for (int part = 0; part < 2 * S::kMmas; ++part) {
                const int column = side + g + 8 * part;
                if (column >= n) { continue; } // a column's four lanes together
                const int row          = (first + slot) * 16 + 2 * t;
                float* const to        = out + static_cast<std::size_t>(column) * kRows + row;
                const float undo       = inverse[column];
                const auto logit       = [&](float sum) { return softcapped(__fmul_rn(__fmul_rn(sum, multiplier), undo), head.cap.multiplier, head.cap.cap, head.cap.bf16); };
                unsigned long long best = 0ULL;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float2 y = make_float2(logit(acc[part / 2][r][2 * (part % 2)]), logit(acc[part / 2][r][2 * (part % 2) + 1]));
                    if constexpr (Asked) {
                        const HeadColumn& asked = shared.columns[column];
                        best = max(best, max(detail::rg16_head_key(asked, y.x, row + 8 * r), detail::rg16_head_key(asked, y.y, row + 8 * r + 1)));
                        if (asked.stored == 0) { continue; }
                    }
                    *reinterpret_cast<float2*>(to + 8 * r) = y;
                }
                if constexpr (Asked) {
                    const unsigned quad = 0xFU << (4 * g); // the lanes of this column
                    best = max(best, __shfl_xor_sync(quad, best, 1));
                    best = max(best, __shfl_xor_sync(quad, best, 2));
                    if (t == 0) { atomicMax(&shared.best[column], best); }
                }
            }
        }
    }
    pdl::trigger_dependents();
    if constexpr (Asked) {
        __syncthreads();
        if (static_cast<int>(threadIdx.x) < n) { head.best[static_cast<std::size_t>(blockIdx.x) * n + threadIdx.x] = shared.best[threadIdx.x]; }
    }
}

struct Plan {
    std::uint8_t* planes;     // planes_bytes
    float* inverse;           // [columns]: 1 / a column's scale
    unsigned long long* best; // [CTAs][columns]
};
constexpr int tile_columns(int columns) { return columns <= 16 ? 16 : columns <= 32 ? 32 : columns <= 64 ? 64 : 128; }

template <class Arena>
Plan carve(Arena& arena, int columns) { // of a pass
    const auto take = [&](std::size_t bytes) { return arena.alloc_bytes((bytes + 255) / 256 * 256, 256).data; };
    return {static_cast<std::uint8_t*>(take(planes_bytes(tile_columns(columns)))), static_cast<float*>(take(sizeof(float) * columns)),
            static_cast<unsigned long long*>(take(sizeof(unsigned long long) * kMostCtas * columns))};
}

template <class S, bool Asked>
void launch(const Plan& plan, const __nv_bfloat16* x, const Weight& weight, int n, float* out, const detail::Rg16HeadArgs& head, HeadWinner* winners,
            cudaStream_t stream) {
    constexpr int bytes = static_cast<int>(sizeof(Storage<S>));
    static_assert(bytes <= 99 * 1024);
    static const int ctas = [] {
        CUDA_CHECK(cudaFuncSetAttribute(tile_kernel<S, Asked>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        int device = 0, sms = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        return std::min({(kGroups + S::kGroups - 1) / S::kGroups, sms, kMostCtas});
    }();
    CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<unsigned>(n)), dim3(256), 0, stream}, encode_kernel, x, plan.planes, plan.inverse, S::kColumns));
    CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<unsigned>(ctas)), dim3(S::kThreads), bytes, stream}, tile_kernel<S, Asked>,
                                    static_cast<const std::uint8_t*>(plan.planes), static_cast<const float*>(plan.inverse),
                                    static_cast<const std::uint8_t*>(weight.qdata), weight.weight_multiplier, n, out, head));
    if constexpr (Asked) {
        detail::rg16_winner_kernel<><<<n, detail::kRg16WinnerThreads, 0, stream>>>(plan.best, ctas, n, winners);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <bool Asked>
void pass(const Plan& plan, const __nv_bfloat16* x, const Weight& weight, int n, float* out, const detail::Rg16HeadArgs& head, HeadWinner* winners,
          cudaStream_t stream) {
    switch (tile_columns(n)) {
    case 16: return launch<Shape<16>, Asked>(plan, x, weight, n, out, head, winners, stream);
    case 32: return launch<Shape<32>, Asked>(plan, x, weight, n, out, head, winners, stream);
    case 64: return launch<Shape<64>, Asked>(plan, x, weight, n, out, head, winners, stream);
    default: return launch<Shape<128>, Asked>(plan, x, weight, n, out, head, winners, stream);
    }
}

} // namespace

std::size_t rg16_head_terms_workspace_bytes(std::int32_t columns) {
    if (columns <= 0) { throw std::invalid_argument("rg16_head_terms: empty call"); }
    WorkspaceLayoutBuilder layout;
    (void)carve(layout, std::min(columns, 128));
    return layout.peak_bytes(1);
}

void rg16_head_terms(const Tensor& x, const Weight& weight, const HeadCap& cap, const HeadColumn* columns, Tensor& logits, HeadWinner* winners,
                     WorkspaceArena& workspace, cudaStream_t stream) {
    const int count    = x.ne[1];
    const auto aligned = [](const void* p) { return p != nullptr && reinterpret_cast<std::uintptr_t>(p) % 16 == 0; };
    if (weight.qtype != QType::NVFP4_MUL || weight.layout != QuantLayout::Rg16 || weight.n != kRows || weight.k != kK || !aligned(weight.qdata) ||
        !std::isfinite(weight.weight_multiplier) || x.dtype != DType::BF16 || !x.is_contiguous() || x.ne[0] != kK || count <= 0 || x.ne[2] != 1 || x.ne[3] != 1 ||
        !aligned(x.data) || logits.dtype != DType::FP32 || !logits.is_contiguous() || logits.ne[0] != kRows || logits.ne[1] != count || !aligned(logits.data) ||
        (columns == nullptr) != (winners == nullptr) || !std::isfinite(cap.multiplier) || !(cap.cap > 0.F) || !std::isfinite(cap.cap)) {
        throw std::invalid_argument("rg16_head_terms: BF16 [6656, T] columns, FP32 [202048, T] logits, requests with their winners, a finite multiplier and a positive cap");
    }
    auto scope      = workspace.scope();
    const Plan plan = carve(workspace, std::min(count, 128));
    for (int first = 0; first < count; first += 128) {
        const int n        = std::min(128, count - first);
        const auto* from   = static_cast<const __nv_bfloat16*>(x.data) + static_cast<std::size_t>(first) * kK;
        float* const to    = static_cast<float*>(logits.data) + static_cast<std::size_t>(first) * kRows;
        if (columns != nullptr) {
            pass<true>(plan, from, weight, n, to, {cap, columns + first, plan.best}, winners + first, stream);
        } else {
            pass<false>(plan, from, weight, n, to, {cap, nullptr, nullptr}, nullptr, stream);
        }
    }
}

} // namespace infernix::ops
