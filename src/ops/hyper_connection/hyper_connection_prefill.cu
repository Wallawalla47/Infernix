#include "ops/hyper_connection/hyper_connection_prefill.h"

#include "core/tma_descriptor_staging.cuh"
#include "ops/common/mbarrier.cuh"
#include "ops/linear/bf16/bf16_a16_tma_mma.cuh"
#include "ops/linear/bf16/bf16_mma_common.cuh"
#include "ops/linear/bf16_p12/bf16_p12_dispatch.h"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops::detail {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kStreams = 4;
constexpr int kHidden  = 2048;
constexpr int kRank    = 256;
constexpr int kWidth   = kStreams * kHidden;

std::size_t align256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// ---- Weight decode ------------------------------------------------------------------------------------------------

// A Q8_G32_FP16 RowSplit matrix [n, k] (codes [n, padded_k], then FP16 scales [n, padded_k / 32]) as BF16 [n, k]: each
// value bf16(code * scale), the expression the Q8 MMA tiles dequantize with (q8_a16_mma.cuh), so the same operand bits.
__global__ void hc_q8_decode_kernel(const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
                                    int n, int k, int padded_k, bf16* __restrict__ out) {
    const int chunks = k / 8;
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<long long>(n) * chunks) { return; }
    const int row = static_cast<int>(i / chunks), col = static_cast<int>(i % chunks) * 8;
    const float scale = __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t*>(
        scales + (static_cast<std::size_t>(row) * (padded_k / 32) + col / 32) * 2)));
    const uint2 packed = *reinterpret_cast<const uint2*>(codes + static_cast<std::size_t>(row) * padded_k + col);
    union alignas(16) {
        uint4 raw;
        __nv_bfloat162 pair[4];
    } decoded;
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const unsigned word = (pair < 2 ? packed.x : packed.y) >> ((pair & 1) * 16);
        const int q0        = static_cast<int>(static_cast<std::int8_t>(word & 0xffu));
        const int q1        = static_cast<int>(static_cast<std::int8_t>((word >> 8) & 0xffu));
        decoded.pair[pair]  = __floats2bfloat162_rn(static_cast<float>(q0) * scale, static_cast<float>(q1) * scale);
    }
    *reinterpret_cast<uint4*>(out + static_cast<std::size_t>(row) * k + col) = decoded.raw;
}

bool q8_rowsplit(const Weight& w) {
    return w.qtype == QType::Q8_G32_FP16 && w.layout == QuantLayout::RowSplit && w.qdata != nullptr &&
           w.scales != nullptr && w.padded_shape[1] % 128 == 0 && w.padded_shape[1] >= w.k;
}

bool bf16_contiguous(const Weight& w) {
    return w.qtype == QType::BF16 && w.layout == QuantLayout::Contiguous && w.qdata != nullptr &&
           reinterpret_cast<std::uintptr_t>(w.qdata) % 16 == 0;
}

bool decodable(const Weight& w) { return q8_rowsplit(w) || bf16_contiguous(w) || w.qtype == QType::BF16_P12; }

std::size_t matrix_bytes(const Weight& w) {
    return static_cast<std::size_t>(w.n) * static_cast<std::size_t>(w.k) * 2;
}

// `w` as BF16 [n, k] at `dst`.
void decode_into(const Weight& w, void* dst, cudaStream_t stream) {
    if (bf16_contiguous(w)) {
        CUDA_CHECK(cudaMemcpyAsync(dst, w.qdata, matrix_bytes(w), cudaMemcpyDeviceToDevice, stream));
    } else if (w.qtype == QType::BF16_P12) {
        bf16_p12_unpack(w, dst, stream);
    } else {
        const long long chunks = static_cast<long long>(w.n) * (w.k / 8);
        hc_q8_decode_kernel<<<static_cast<unsigned>((chunks + 255) / 256), 256, 0, stream>>>(
            static_cast<const std::uint8_t*>(w.qdata), static_cast<const std::uint8_t*>(w.scales), w.n, w.k,
            w.padded_shape[1], static_cast<bf16*>(dst));
        CUDA_CHECK(cudaGetLastError());
    }
}

// The workspace decode takes: none for a BF16 Contiguous matrix read in place.
std::size_t decoded_bytes(const Weight& w, const Weight* below) {
    if (below != nullptr) { return align256(matrix_bytes(w) + matrix_bytes(*below)); }
    return bf16_contiguous(w) ? 0 : align256(matrix_bytes(w));
}

// `w` as a BF16 [n, k] matrix, followed by `below`'s rows when given (one [n + below.n, k] matrix).
const bf16* decode(const Weight& w, const Weight* below, WorkspaceArena& workspace, cudaStream_t stream) {
    if (below == nullptr && bf16_contiguous(w)) { return static_cast<const bf16*>(w.qdata); }
    const DeviceSpan span =
        workspace.alloc_bytes(matrix_bytes(w) + (below != nullptr ? matrix_bytes(*below) : std::size_t{0}));
    decode_into(w, span.data, stream);
    if (below != nullptr) { decode_into(*below, static_cast<std::byte*>(span.data) + matrix_bytes(w), stream); }
    return static_cast<const bf16*>(span.data);
}

// ---- TMA tensor-core GEMM ------------------------------------------------------------------------------------------

// out[r, t] = sum_k W[r, k] x[t, k] over BlockRows x BlockTokens tiles: one producer warp issues the TMA copies of both
// operands per K stage (128-byte swizzle), the consumer warps run bf16_mma_compute_stage (m16n8k16, ascending k16 steps,
// one FP32 accumulator an output; the composed route's tiles' order), and the epilogue takes the accumulators. A plain
// weight map reads rows [row_begin, row_begin + BlockRows) (rows past the matrix zero-filled); a striped one reads the
// 4 streams' BlockRows / 4 rows from feature row_begin / 4, so tile row s * (BlockRows / 4) + j is W row
// s * H + row_begin / 4 + j. The raster is row-fast: a token tile's row tiles run together and share its activations.
template <class S, bool Striped, bool FullTokens, class Epilogue, bool InPlace>
__global__ __launch_bounds__(S::kThreads, S::kMinBlocksPerSm) void hc_tma_mma_kernel(
#ifdef _WIN32
    const __grid_constant__ TmaDescriptorParameter<Bf16TmaDescriptors, InPlace> descriptors_pointer,
#else
    const __grid_constant__ Bf16TmaDescriptors descriptors,
#endif
    Epilogue epilogue, int rows, int k, int tokens) {
#ifdef _WIN32
    const Bf16TmaDescriptors& descriptors = *descriptors_pointer;
#endif
    constexpr int BR = S::kBlockRows, BT = S::kBlockTokens, BK = S::kBlockK, St = S::kStages;
    const int tiles_r = (rows + BR - 1) / BR;
    const int tiles   = tiles_r * ((tokens + BT - 1) / BT);
    extern __shared__ __align__(1024) unsigned char storage[];
    auto* a     = reinterpret_cast<bf16*>(storage);
    auto* b     = a + St * BR * BK;
    auto* full  = reinterpret_cast<std::uint64_t*>(storage + bf16_tma_scratch_bytes<S, Epilogue>);
    auto* empty = full + St;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < St; ++stage) {
            cta_mbarrier_init(full + stage, 1);
            cta_mbarrier_init(empty + stage, S::kConsumerWarps);
        }
        cta_mbarrier_fence_init();
    }
    __syncthreads();
    const int tiles_k = k / BK;
    if (threadIdx.x < S::kProducerThreads) {
        if (threadIdx.x == 0) {
#ifdef _WIN32
            acquire_staged_tensor_map<InPlace>(&descriptors.weight);
            acquire_staged_tensor_map<InPlace>(&descriptors.activation);
#endif
            // One stage ring over every tile this CTA takes (a persistent grid takes tiles blockIdx.x + i gridDim.x).
            int step = 0;
            for (int tile = static_cast<int>(blockIdx.x); tile < tiles; tile += static_cast<int>(gridDim.x)) {
            const int row_begin = (tile % tiles_r) * BR, token_begin = (tile / tiles_r) * BT;
            for (int kt = 0; kt < tiles_k; ++kt, ++step) {
                const int stage = step % St;
                cta_mbarrier_wait(empty + stage, 1U ^ ((step / St) & 1U));
                cta_mbarrier_arrive_expect_tx(full + stage, (BR + BT) * BK * 2);
                if constexpr (Striped) {
                    asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                                 "[%0], [%1, {%2, %3, %4, %5}], [%6];"
                                 :
                                 : "r"(smem_addr(a + stage * BR * BK)), "l"(&descriptors.weight), "r"(0),
                                   "r"(kt * (BK / 64)), "r"(row_begin / kStreams), "r"(0), "r"(smem_addr(full + stage))
                                 : "memory");
                } else {
                    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                                 "[%0], [%1, {%2, %3, %4}], [%5];"
                                 :
                                 : "r"(smem_addr(a + stage * BR * BK)), "l"(&descriptors.weight), "r"(0),
                                   "r"(kt * (BK / 64)), "r"(row_begin), "r"(smem_addr(full + stage))
                                 : "memory");
                }
                asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                             "[%0], [%1, {%2, %3, %4}], [%5];"
                             :
                             : "r"(smem_addr(b + stage * BT * BK)), "l"(&descriptors.activation), "r"(0),
                               "r"(kt * (BK / 64)), "r"(token_begin), "r"(smem_addr(full + stage))
                             : "memory");
            }
            }
        }
        return;
    }
    const int tid  = static_cast<int>(threadIdx.x) - S::kProducerThreads;
    const int warp = tid / 32, lane = tid & 31;
    int step       = 0;
    for (int tile = static_cast<int>(blockIdx.x); tile < tiles; tile += static_cast<int>(gridDim.x)) {
        const int row_begin = (tile % tiles_r) * BR, token_begin = (tile / tiles_r) * BT;
        float accum[S::kMmaRows][S::kMmaTokens][4] = {};
#pragma unroll 1
        for (int kt = 0; kt < tiles_k; ++kt, ++step) {
            const int stage = step % St;
            cta_mbarrier_wait(full + stage, (step / St) & 1U);
            bf16_mma_compute_stage<S>(a + stage * BR * BK, b + stage * BT * BK, accum, warp, lane);
            fence_reads_before_async_refill();
            __syncwarp();
            if (lane == 0) cta_mbarrier_arrive(empty + stage);
        }
        epilogue.template finish<S, FullTokens>(storage, accum, row_begin, token_begin, rows, tokens, warp, lane);
    }
}

CUtensorMap tensor_map(const bf16* pointer, int rank, const std::uint64_t* dimensions, const std::uint64_t* strides,
                       const std::uint32_t* box) {
    CUtensorMap map{};
    const std::uint32_t steps[]{1, 1, 1, 1};
    const CUresult status = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, static_cast<cuuint32_t>(rank), const_cast<bf16*>(pointer), dimensions,
        strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(status, &name);
        throw std::runtime_error(std::string("hyper_connection prefill TMA descriptor: ") + (name ? name : "CUDA error"));
    }
    return map;
}

// A [rows, k] matrix (row-major BF16) read in 64-element K sectors, BK / 64 sectors and `box_rows` rows a box.
CUtensorMap plain_map(const bf16* pointer, int rows, int k, int box_rows, int block_k) {
    const std::uint64_t dimensions[]{64, static_cast<std::uint64_t>(k / 64), static_cast<std::uint64_t>(rows)};
    const std::uint64_t strides[]{128, static_cast<std::uint64_t>(k) * 2};
    const std::uint32_t box[]{64, static_cast<std::uint32_t>(block_k / 64), static_cast<std::uint32_t>(box_rows)};
    return tensor_map(pointer, 3, dimensions, strides, box);
}

// W_up [S * H, k] as [S][H][k]: a box is the S streams' block_rows / S consecutive features.
CUtensorMap striped_map(const bf16* pointer, int hidden, int k, int block_rows, int block_k) {
    const std::uint64_t dimensions[]{64, static_cast<std::uint64_t>(k / 64), static_cast<std::uint64_t>(hidden),
                                     static_cast<std::uint64_t>(kStreams)};
    const std::uint64_t strides[]{128, static_cast<std::uint64_t>(k) * 2,
                                  static_cast<std::uint64_t>(hidden) * static_cast<std::uint64_t>(k) * 2};
    const std::uint32_t box[]{64, static_cast<std::uint32_t>(block_k / 64),
                              static_cast<std::uint32_t>(block_rows / kStreams), static_cast<std::uint32_t>(kStreams)};
    return tensor_map(pointer, 4, dimensions, strides, box);
}

int sm_count() {
    static const int count = [] {
        int device = 0, value = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, device));
        return value;
    }();
    return count;
}

// `persistent`: at most S::kMinBlocksPerSm CTAs an SM, each taking every gridDim.x-th tile (an epilogue that keeps to
// registers then runs beside the next tile's copies); else one CTA a tile.
template <class S, bool Striped, class Epilogue>
void launch_tma(const Bf16TmaDescriptors& descriptors, const Epilogue& epilogue, int rows, int k, int tokens,
                cudaStream_t stream, bool persistent = false) {
    const int tiles  = (rows + S::kBlockRows - 1) / S::kBlockRows * ((tokens + S::kBlockTokens - 1) / S::kBlockTokens);
    const int blocks = persistent ? std::min(tiles, sm_count() * S::kMinBlocksPerSm) : tiles;
    const auto run = [&]<bool InPlace>(std::bool_constant<InPlace>, const auto& parameter) {
        const auto launch = [&]<bool Full>() {
            constexpr auto kernel = hc_tma_mma_kernel<S, Striped, Full, Epilogue, InPlace>;
            constexpr int bytes   = bf16_tma_scratch_bytes<S, Epilogue> + S::kBarrierBytes;
            const int dynamic     = prepare_dynamic_shared<bytes, kernel, true>();
            kernel<<<static_cast<unsigned>(blocks), S::kThreads, dynamic, stream>>>(parameter, epilogue, rows, k, tokens);
            CUDA_CHECK(cudaGetLastError());
        };
        if (tokens % S::kBlockTokens == 0) {
            launch.template operator()<true>();
        } else {
            launch.template operator()<false>();
        }
    };
#ifdef _WIN32
    with_tma_descriptor_parameter(bf16_tma_descriptor_staging(), descriptors, stream, run);
#else
    run(std::false_type{}, descriptors);
#endif
}

// ---- Down: z = W_down Rn with the gates in the store ----------------------------------------------------------------

// The gates' own expressions (hyper_connection.cu gates_kernel) on z rounded to BF16 as the composed route stores it.
__device__ __forceinline__ float hc_sigmoid(float x) { return 1.0F / (1.0F + expf(-x)); }

struct HcGatesEpilogue {
    bf16* mix;     // [rank, T]
    float* inject; // [S, T], or null (down without injection rows)
    int rank;

    template <bool FullTokens>
    __device__ __forceinline__ void store(int row, int token, float value, int rows, int tokens) const {
        if (row >= rows || (!FullTokens && token >= tokens)) { return; }
        const float scale = 1.0F / static_cast<float>(kStreams);
        const float v     = __bfloat162float(__float2bfloat16_rn(value)) * scale;
        if (row < rank) {
            mix[static_cast<std::size_t>(token) * rank + row] = __float2bfloat16_rn(v * hc_sigmoid(v));
        } else {
            inject[static_cast<std::size_t>(token) * kStreams + (row - rank)] = 2.0F * hc_sigmoid(v);
        }
    }

    template <class S, bool FullTokens>
    __device__ __forceinline__ void finish(unsigned char*, const float (&accum)[S::kMmaRows][S::kMmaTokens][4],
                                           int row_begin, int token_begin, int rows, int tokens, int warp,
                                           int lane) const {
        const int wm = warp / S::kWarpsTokens, wn = warp % S::kWarpsTokens;
#pragma unroll
        for (int mi = 0; mi < S::kMmaRows; ++mi) {
            const int row = row_begin + wm * S::kWarpRows + mi * 16 + (lane >> 2);
#pragma unroll
            for (int ni = 0; ni < S::kMmaTokens; ++ni) {
                const int token = token_begin + wn * S::kWarpTokens + ni * 8 + 2 * (lane & 3);
                store<FullTokens>(row, token, accum[mi][ni][0], rows, tokens);
                store<FullTokens>(row, token + 1, accum[mi][ni][1], rows, tokens);
                store<FullTokens>(row + 8, token, accum[mi][ni][2], rows, tokens);
                store<FullTokens>(row + 8, token + 1, accum[mi][ni][3], rows, tokens);
            }
        }
    }
};

// ---- Up: u = W_up m with the collapse in the epilogue ----------------------------------------------------------------

// The collapse from the accumulators in place: a 64-row tile is the 4 streams of 16 features and each warp holds all 64
// rows (S::kWarpRows 64), so accumulator block mi is stream mi and a thread holds the 4 streams' u of each (feature,
// token) it owns. It loads those Rn values and forms x with collapse_kernel's expressions, without shared memory or a
// barrier (so a persistent CTA's next tile streams in meanwhile).
struct HcCollapseRegisterEpilogue {
    const bf16* normalized; // [S * H, T]
    bf16* x;                // [H, T]

    template <class S, bool FullTokens>
    __device__ __forceinline__ void finish(unsigned char*, const float (&accum)[S::kMmaRows][S::kMmaTokens][4],
                                           int row_begin, int token_begin, int, int tokens, int warp,
                                           int lane) const {
        static_assert(S::kBlockRows == 64 && S::kWarpRows == 64 && S::kMmaRows == kStreams,
                      "a warp holds the 4 streams of 16 features");
        const int wn = warp % S::kWarpsTokens, gid = lane >> 2, lid = lane & 3;
        const int d0 = row_begin / kStreams;
        bf16 rn[S::kMmaTokens][4][kStreams];
#pragma unroll
        for (int ni = 0; ni < S::kMmaTokens; ++ni) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int t = token_begin + wn * S::kWarpTokens + ni * 8 + 2 * lid + (e & 1);
                const int d = d0 + gid + 8 * (e >> 1);
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    rn[ni][e][s] = (FullTokens || t < tokens)
                                       ? normalized[static_cast<std::size_t>(t) * kWidth +
                                                    static_cast<std::size_t>(s) * kHidden + d]
                                       : __float2bfloat16_rn(0.0F);
                }
            }
        }
#pragma unroll
        for (int ni = 0; ni < S::kMmaTokens; ++ni) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int t = token_begin + wn * S::kWarpTokens + ni * 8 + 2 * lid + (e & 1);
                const int d = d0 + gid + 8 * (e >> 1);
                if (!FullTokens && t >= tokens) { continue; }
                float sum = 0.0F;
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    const float u = __bfloat162float(__float2bfloat16_rn(accum[s][ni][e]));
                    sum += hc_sigmoid(u) * __bfloat162float(rn[ni][e][s]);
                }
                x[static_cast<std::size_t>(t) * kHidden + d] = __float2bfloat16_rn(sum / static_cast<float>(kStreams));
            }
        }
    }
};

template <class S>
void launch_down(const bf16* down, int rows, const Tensor& normalized, const HcGatesEpilogue& epilogue,
                 cudaStream_t stream) {
    const int T = normalized.ne[1];
    const Bf16TmaDescriptors descriptors{
        plain_map(down, rows, kWidth, S::kBlockRows, S::kBlockK),
        plain_map(static_cast<const bf16*>(normalized.data), T, kWidth, S::kBlockTokens, S::kBlockK)};
    launch_tma<S, false>(descriptors, epilogue, rows, kWidth, T, stream);
}

template <class S, class Epilogue>
void launch_up(const bf16* up, const Tensor& m, const Epilogue& epilogue, cudaStream_t stream, bool persistent = false) {
    const int T = m.ne[1];
    const Bf16TmaDescriptors descriptors{striped_map(up, kHidden, kRank, S::kBlockRows, S::kBlockK),
                                         plain_map(static_cast<const bf16*>(m.data), T, kRank, S::kBlockTokens, S::kBlockK)};
    launch_tma<S, true>(descriptors, epilogue, kWidth, kRank, T, stream, persistent);
}

} // namespace

bool hc_prefill_supported(const Weight& down, const Weight* inject_rows, const Weight& up, std::int32_t hidden,
                          std::int32_t streams, std::int32_t rank, std::int32_t columns, LinearPolicy policy) noexcept {
    if (streams != kStreams || hidden != kHidden || rank != kRank || columns <= kHcPrefillMinColumns ||
        !valid_linear_policy(policy) || column_invariant(policy) || policy == LinearPolicy::A8Only) {
        return false;
    }
    if (inject_rows != nullptr &&
        (!decodable(*inject_rows) || inject_rows->n != kStreams || inject_rows->k != kWidth || down.n != kRank)) {
        return false;
    }
    return decodable(down) && decodable(up) && down.k == kWidth && (down.n == kRank || down.n == kRank + kStreams) &&
           up.n == kWidth && up.k == kRank;
}

std::size_t hc_prefill_workspace_bytes(const Weight& down, const Weight* inject_rows, const Weight& up,
                                       std::int32_t streams, std::int32_t rank, std::int32_t columns,
                                       bool normalized) noexcept {
    const auto T = static_cast<std::size_t>(columns);
    return decoded_bytes(down, inject_rows) + decoded_bytes(up, nullptr) +
           (normalized ? align256(static_cast<std::size_t>(streams) * kHidden * T * 2) : 0) +
           align256(static_cast<std::size_t>(rank) * T * 2);
}

void hc_prefill(const Tensor& normalized, const Weight& down, const Weight* inject_rows, const Weight& up,
                std::int32_t streams, std::int32_t rank, Tensor& x, Tensor* inject, WorkspaceArena& workspace,
                cudaStream_t stream) {
    const std::int32_t T    = normalized.ne[1];
    const std::int32_t rows = down.n + (inject_rows != nullptr ? inject_rows->n : 0);
    if (!hc_prefill_supported(down, inject_rows, up, x.ne[0], streams, rank, T, LinearPolicy::A16Only) ||
        normalized.ne[0] != kWidth || x.ne[1] != T || rows != rank + (inject != nullptr ? kStreams : 0)) {
        throw std::invalid_argument("hyper_connection: prefill route shapes disagree");
    }
    const bf16* down_bf16 = decode(down, inject_rows, workspace, stream);
    const bf16* up_bf16   = decode(up, nullptr, workspace, stream);
    Tensor m              = workspace.alloc(DType::BF16, {rank, T});
    const HcGatesEpilogue gates{static_cast<bf16*>(m.data), inject != nullptr ? static_cast<float*>(inject->data) : nullptr,
                                rank};
    // Tiles by width (bench/ops/hyper_connection_bench.cu, RTX 5090, 2026-12-05; every tile gives the same bits). Down:
    // 64 x 64 (3 stages, 2 CTAs an SM) to 2,048 columns, then 64 x 128 (2 stages). Up: the in-register collapse on
    // persistent CTAs, 64 x 64 (3 CTAs an SM) to 2,048 columns, then 64 x 128 (2 CTAs an SM).
    if (T <= 2048) {
        launch_down<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 32, 3, 2>>(down_bf16, rows, normalized, gates, stream);
    } else {
        launch_down<Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 2, 1>>(down_bf16, rows, normalized, gates, stream);
    }
    const HcCollapseRegisterEpilogue collapse{static_cast<const bf16*>(normalized.data), static_cast<bf16*>(x.data)};
    if (T <= 2048) {
        launch_up<Bf16A16TmaMmaSchedule<64, 64, 64, 64, 16, 2, 3>>(up_bf16, m, collapse, stream, true);
    } else {
        launch_up<Bf16A16TmaMmaSchedule<64, 128, 64, 64, 32, 2, 2>>(up_bf16, m, collapse, stream, true);
    }
}

} // namespace infernix::ops::detail
