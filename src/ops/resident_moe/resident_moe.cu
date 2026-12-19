// Resident routed experts (include/infernix/ops/resident_moe.h). One CTA per (row tile, entry):
// each warp streams whole weight rows in 16-byte chunks against the entry's activation staged in
// shared memory as FP32 (swizzled, so lanes on different chunks read different banks), applies each
// chunk's FP16 group scale once, and reduces by a fixed butterfly, so an output's bits depend only
// on the shapes, never on the batch or placement.
#include "infernix/ops/resident_moe.h"

#include "core/device.h"
#include "core/grid_rows.h"
#include "core/pdl.cuh"
#include "ops/common/bytes.cuh"
#include "ops/common/canonical_math.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace infernix::ops {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kThreads       = 256;
constexpr int kWarps         = kThreads / 32;
constexpr int kGateRowsPerCta = kWarps * 2; // intermediate rows (each a gate and an up row)
constexpr int kDownRowsPerCta = kWarps * 4;
constexpr int kMaxHidden      = 4096;
constexpr int kMaxIntermediate = 2048;

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("resident_moe_experts: ") + message); }
}

// Row-split codecs: one 16-byte chunk holds Q4's 32 or Q8's 16 consecutive codes of one group.
//
// Lane l of a warp reads chunks l, l + 32, ... of a row, so with the activation stored in order the
// lanes' reads of one chunk element are a whole number of banks apart (a 32- or 16-way conflict).
// The staged activation is swizzled instead: chunk c's float4 q lives at float4 c * kQuads +
// ((q + c / kChunksPerRow) % kQuads), where a row of 32 banks holds kChunksPerRow chunks. A quarter
// warp's eight 16-byte reads then fall in eight distinct bank groups. The products and their order
// are unchanged, so the output bits are too.
struct Q4 {
    static constexpr int kCodes = 32, kGroup = 64, kQuads = kCodes / 4, kChunksPerRow = 1;
    __device__ static float chunk_dot(uint4 w, const float4* x, int c) {
        const std::uint32_t words[4] = {w.x, w.y, w.z, w.w};
        float dot = 0.0F;
#pragma unroll
        for (int q = 0; q < kQuads; ++q) {
            const float4 v    = x[(q + c / kChunksPerRow) % kQuads];
            const float xs[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int u = static_cast<int>((words[q / 2] >> (4 * (4 * (q % 2) + j))) & 0xFU);
                dot = fmaf(static_cast<float>(u >= 8 ? u - 16 : u), xs[j], dot);
            }
        }
        return dot;
    }
};

// Q2: one chunk is one 64-code group (element i of the chunk in byte i / 4, bits 2 (i % 4); codes
// {-2, -1, 0, 1}). A chunk spans two bank rows, so the rotation by the chunk index alone (kChunksPerRow
// 1) already puts a quarter warp's eight reads in eight distinct bank groups.
struct Q2 {
    static constexpr int kCodes = 64, kGroup = 64, kQuads = kCodes / 4, kChunksPerRow = 1;
    __device__ static float chunk_dot(uint4 w, const float4* x, int c) {
        const std::uint32_t words[4] = {w.x, w.y, w.z, w.w};
        float dot = 0.0F;
#pragma unroll
        for (int q = 0; q < kQuads; ++q) {
            const float4 v    = x[(q + c / kChunksPerRow) % kQuads];
            const float xs[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int u = static_cast<int>((words[q / 4] >> (2 * (4 * (q % 4) + j))) & 0x3U);
                dot = fmaf(static_cast<float>(u >= 2 ? u - 4 : u), xs[j], dot);
            }
        }
        return dot;
    }
};

struct Q8 {
    static constexpr int kCodes = 16, kGroup = 32, kQuads = kCodes / 4, kChunksPerRow = 2;
    __device__ static float chunk_dot(uint4 w, const float4* x, int c) {
        float dot = 0.0F;
#pragma unroll
        for (int q = 0; q < kQuads; ++q) {
            const float4 v    = x[(q + c / kChunksPerRow) % kQuads];
            const float xs[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) { dot = fmaf(static_cast<float>(signed_byte_of(w, 4 * q + j)), xs[j], dot); }
        }
        return dot;
    }
};

// Element i of the staged activation, at its swizzled position (in floats).
template <class Codec>
__device__ int staged_index(int i) {
    const int c = i / Codec::kCodes, q = i % Codec::kCodes / 4;
    return c * Codec::kCodes + 4 * ((q + c / Codec::kChunksPerRow) % Codec::kQuads) + i % 4;
}

struct Bank {
    const std::uint8_t* codes;
    const __half* scales;
    int padded_k;
};

// Dot product of row `row` of a bank with the staged (swizzled) FP32 vector x (K = padded_k), reduced
// over the warp.
template <class Codec>
__device__ float row_dot(const Bank& bank, std::int64_t row, const float* x, int lane) {
    const int chunks       = bank.padded_k / Codec::kCodes;
    const int groups       = bank.padded_k / Codec::kGroup;
    const auto* chunks_row = reinterpret_cast<const uint4*>(bank.codes) + row * chunks;
    const __half* scale_row = bank.scales + row * groups;
    float sum = 0.0F;
    for (int c = lane; c < chunks; c += 32) {
        const uint4 w     = __ldcs(chunks_row + c);
        const float scale = __half2float(__ldg(scale_row + c * Codec::kCodes / Codec::kGroup));
        sum = fmaf(Codec::chunk_dot(w, reinterpret_cast<const float4*>(x) + c * Codec::kQuads, c), scale, sum);
    }
    for (int offset = 16; offset > 0; offset >>= 1) { sum += __shfl_xor_sync(0xFFFFFFFFU, sum, offset); }
    return sum;
}

// The two kernels launch serialized. Programmatic dependents with the down rows prefetched into L2
// before the wait (candidates §2.3 W5) measured within chance (6 blocks, removed 2026-10-28).
template <class Codec>
__global__ void __launch_bounds__(kThreads)
    gate_up_kernel(const bf16* __restrict__ x, const std::int32_t* __restrict__ ids, int top_k, int entries,
                   int hidden, int intermediate, Bank bank, float* __restrict__ h) {
    __shared__ __align__(16) float xs[kMaxHidden];
    // gridDim.y is grid_rows(entries): a call of more than 65,535 entries (top_k x T) wraps.
    for (int entry = static_cast<int>(blockIdx.y); entry < entries; entry += static_cast<int>(gridDim.y)) {
        if (entry != static_cast<int>(blockIdx.y)) { __syncthreads(); } // the last entry's reads of xs are done
        const int t = entry / top_k;
        const int e = ids[entry];
        for (int i = static_cast<int>(threadIdx.x); i < bank.padded_k; i += kThreads) {
            xs[staged_index<Codec>(i)] = i < hidden ? __bfloat162float(x[static_cast<std::int64_t>(t) * hidden + i]) : 0.0F;
        }
        __syncthreads();
        const int lane = static_cast<int>(threadIdx.x % 32), warp = static_cast<int>(threadIdx.x / 32);
        for (int i = 0; i < 2; ++i) {
            const int r = static_cast<int>(blockIdx.x) * kGateRowsPerCta + warp * 2 + i;
            if (r >= intermediate) { break; }
            const std::int64_t base = static_cast<std::int64_t>(e) * 2 * intermediate;
            const float g = row_dot<Codec>(bank, base + r, xs, lane);
            const float u = row_dot<Codec>(bank, base + intermediate + r, xs, lane);
            if (lane == 0) { h[static_cast<std::int64_t>(entry) * intermediate + r] = g / (1.0F + __expf(-g)) * u; }
        }
    }
}

template <class Codec>
__global__ void __launch_bounds__(kThreads)
    down_kernel(const float* __restrict__ h, const std::int32_t* __restrict__ ids, int entries, int hidden,
                int intermediate, Bank bank, bf16* __restrict__ out) {
    __shared__ __align__(16) float hs[kMaxIntermediate];
    for (int entry = static_cast<int>(blockIdx.y); entry < entries; entry += static_cast<int>(gridDim.y)) {
        if (entry != static_cast<int>(blockIdx.y)) { __syncthreads(); } // the last entry's reads of hs are done
        const int e = ids[entry];
        for (int i = static_cast<int>(threadIdx.x); i < bank.padded_k; i += kThreads) {
            hs[staged_index<Codec>(i)] = i < intermediate ? h[static_cast<std::int64_t>(entry) * intermediate + i] : 0.0F;
        }
        __syncthreads();
        const int lane = static_cast<int>(threadIdx.x % 32), warp = static_cast<int>(threadIdx.x / 32);
        for (int i = 0; i < kDownRowsPerCta / kWarps; ++i) {
            const int r = static_cast<int>(blockIdx.x) * kDownRowsPerCta + warp * (kDownRowsPerCta / kWarps) + i;
            if (r >= hidden) { break; }
            const float y = row_dot<Codec>(bank, static_cast<std::int64_t>(e) * hidden + r, hs, lane);
            if (lane == 0) { out[static_cast<std::int64_t>(entry) * hidden + r] = __float2bfloat16_rn(y); }
        }
    }
}

Bank bank_of(const Weight& w) {
    return {static_cast<const std::uint8_t*>(w.qdata), static_cast<const __half*>(w.scales), w.padded_shape[1]};
}

template <class Codec>
void launch(const Tensor& x, const Tensor& ids, const Weight& gate_up, const Weight& down, int top_k, int hidden,
            int intermediate, float* h, Tensor& outputs, cudaStream_t stream) {
    const int entries = ids.ne[0] * ids.ne[1];
    gate_up_kernel<Codec><<<dim3((intermediate + kGateRowsPerCta - 1) / kGateRowsPerCta, grid_rows(entries)),
                            kThreads, 0, stream>>>(static_cast<const bf16*>(x.data),
                                                   static_cast<const std::int32_t*>(ids.data), top_k, entries, hidden,
                                                   intermediate, bank_of(gate_up), h);
    CUDA_CHECK(cudaGetLastError());
    down_kernel<Codec><<<dim3((hidden + kDownRowsPerCta - 1) / kDownRowsPerCta, grid_rows(entries)), kThreads, 0,
                         stream>>>(h, static_cast<const std::int32_t*>(ids.data), entries, hidden, intermediate,
                                   bank_of(down), static_cast<bf16*>(outputs.data));
    CUDA_CHECK(cudaGetLastError());
}

// The BF16 trial bank has no scale plane. Keep the same warp layout
// while reading contiguous BF16 words across the warp.
struct B16 {};

template <class Codec, bool Up>
__global__ void __launch_bounds__(kThreads)
    latent_kernel(const bf16* x, const int* ids, int entries, Bank bank, const std::uint16_t* relu2, bf16* out) {
    constexpr int k = Up ? 768 : 4096, n = Up ? 4096 : 768;
    constexpr int tile = 32;
    __shared__ __align__(16) float xs[k];
    pdl::enter();
    for (int entry = blockIdx.y; entry < entries; entry += gridDim.y) {
        if (entry != blockIdx.y) { __syncthreads(); }
        const auto* column = x + static_cast<std::size_t>(Up ? entry / 10 : entry) * k;
        for (int d = threadIdx.x; d < k; d += kThreads) {
            if constexpr (std::is_same_v<Codec, B16>) {
                xs[d] = __bfloat162float(column[d]);
            } else {
                xs[staged_index<Codec>(d)] = __bfloat162float(column[d]);
            }
        }
        __syncthreads();
        const int expert = ids[entry], lane = threadIdx.x % 32;
#pragma unroll
        for (int i = 0; i < tile / kWarps; ++i) {
            const int r = blockIdx.x * tile + threadIdx.x / 32 + kWarps * i;
            const auto row = static_cast<std::int64_t>(expert) * n + r;
            float sum = 0;
            if constexpr (std::is_same_v<Codec, B16>) {
                const auto* w = reinterpret_cast<const bf16*>(bank.codes) + row * k;
                for (int d = lane; d < k; d += 32) {
                    sum = __fmaf_rn(xs[d], __bfloat162float(w[d]), sum);
                }
                for (int d = 16; d; d >>= 1) { sum += __shfl_xor_sync(0xffffffffU, sum, d); }
            } else {
                sum = row_dot<Codec>(bank, row, xs, lane);
            }
            if (!lane) {
                auto value = __float2bfloat16_rn(sum);
                if constexpr (Up) { value = __ushort_as_bfloat16(relu2[__bfloat16_as_ushort(value)]); }
                out[static_cast<std::size_t>(entry) * n + r] = value;
            }
        }
    }
}

template <class Codec>
void latent_launch(const Tensor& x, const Tensor& ids, const Weight& up, const Weight& down,
                   const std::uint16_t* relu2, Tensor& h, Tensor& out, cudaStream_t stream) {
    const int entries = h.ne[1];
    const auto* indices = static_cast<const int*>(ids.data);
    auto* middle = static_cast<bf16*>(h.data);
    const pdl::LaunchConfig first{dim3(4096 / 32, grid_rows(entries)), dim3(kThreads), 0, stream};
    const pdl::LaunchConfig last{dim3(768 / 32, grid_rows(entries)), dim3(kThreads), 0, stream};
    CUDA_CHECK(pdl::launch_consumer(first, latent_kernel<Codec, true>, static_cast<const bf16*>(x.data),
                                    indices, entries, bank_of(up), relu2, middle));
    CUDA_CHECK(pdl::launch_consumer(last, latent_kernel<Codec, false>, middle, indices, entries, bank_of(down),
                                    relu2, static_cast<bf16*>(out.data)));
}

// One RG16 unit per CTA and K32 step. A thread reads one byte
// (two output rows) for one channel of each block. Transpose once
// to put the 32 channel sums of a row on one warp, preserving the
// FMA and butterfly order of latent_kernel<B16>. The four padding
// words per row make both shared-memory accesses conflict-free.
template <bool Up>
__global__ void __launch_bounds__(256)
latent_mxfp4(const bf16* x, const int* ids, int entries, const std::uint8_t* bank,
             const std::uint16_t* relu2, bf16* out) {
    constexpr int k = Up ? 768 : 4096, n = Up ? 4096 : 768;
    constexpr int groups = k / 32;
    constexpr int matrix_bytes = n / 16 * groups * 272;
    __shared__ float sums[2][8][36];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int i = lane / 4, channel = 4 * warp + lane % 4;
    pdl::enter();
    for (int entry = blockIdx.y; entry < entries; entry += gridDim.y) {
        const auto* column = x + static_cast<std::size_t>(Up ? entry / 10 : entry) * k;
        const auto* matrix = bank + (2 * ids[entry] + (Up ? 0 : 1)) * static_cast<std::size_t>(matrix_bytes);
        const auto* tile = matrix + blockIdx.x * groups * 272;
        float lo = 0, hi = 0;
#pragma unroll 4
        for (int g = 0; g < groups; ++g) {
            const auto* unit = tile + g * 272;
            const unsigned byte = unit[threadIdx.x];
            // Doubled E2M1 times half the power-of-two scale.
            const float a = __uint_as_float((unit[256 + i] - 1U) << 23);
            const float b = __uint_as_float((unit[264 + i] - 1U) << 23);
            const float v = __bfloat162float(column[32 * g + channel]);
            lo = __fmaf_rn(v, a * canon::e2m1_x2(byte & 15U), lo);
            hi = __fmaf_rn(v, b * canon::e2m1_x2(byte >> 4), hi);
        }
        if (entry != blockIdx.y) { __syncthreads(); }
        sums[0][i][channel] = lo;
        sums[1][i][channel] = hi;
        __syncthreads();
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float sum = sums[half][warp][lane];
#pragma unroll
            for (int d = 16; d; d >>= 1) { sum += __shfl_xor_sync(0xffffffffU, sum, d); }
            if (!lane) {
                auto value = __float2bfloat16_rn(sum);
                if constexpr (Up) { value = __ushort_as_bfloat16(relu2[__bfloat16_as_ushort(value)]); }
                out[static_cast<std::size_t>(entry) * n + blockIdx.x * 16 + half * 8 + warp] = value;
            }
        }
    }
}

void require_latent(const Tensor& x, const Tensor& ids, const std::uint16_t* relu2,
                    const Tensor& intermediate, const Tensor& outputs) {
    const int n = x.ne[1];
    const auto shape = [](const Tensor& t, DType type, int rows, int cols) {
        return t.data && t.dtype == type && t.is_contiguous() && t.ne[0] == rows && t.ne[1] == cols &&
               t.ne[2] == 1 && t.ne[3] == 1;
    };
    require(n > 0 && n <= (2147483647 - 65535) / 10 && relu2 && shape(x, DType::BF16, 768, n) &&
                shape(ids, DType::I32, 10, n) &&
                shape(intermediate, DType::BF16, 4096, 10 * n) && shape(outputs, DType::BF16, 768, 10 * n),
            "invalid latent expert tensor");
}

bool row_split(const Weight& w, QType qtype) {
    return w.qtype == qtype && w.layout == QuantLayout::RowSplit && w.qdata != nullptr && w.scales != nullptr &&
           w.qhigh == nullptr;
}

} // namespace

std::size_t resident_moe_workspace_bytes(std::int32_t pairs, std::int32_t intermediate) {
    return (static_cast<std::size_t>(pairs) * intermediate * sizeof(float) + 255) / 256 * 256;
}

void resident_moe_experts(const Tensor& x, const Tensor& ids, const Weight& gate_up, const Weight& down,
                          std::int32_t experts, std::int32_t intermediate, void* workspace,
                          std::size_t workspace_bytes, Tensor& outputs, cudaStream_t stream) {
    const int hidden = x.ne[0], columns = x.ne[1], top_k = ids.ne[0];
    require(x.dtype == DType::BF16 && x.is_contiguous() && ids.dtype == DType::I32 && ids.is_contiguous() &&
                outputs.dtype == DType::BF16 && outputs.is_contiguous(),
            "x, ids and outputs must be contiguous BF16/I32/BF16");
    require(ids.ne[1] == columns && top_k > 0 && outputs.ne[0] == hidden && outputs.ne[1] == top_k * columns,
            "ids must be [k, T] and outputs [H, k*T]");
    require(hidden > 0 && hidden <= kMaxHidden && intermediate > 0 && intermediate <= kMaxIntermediate,
            "hidden or intermediate size is out of range");
    require(gate_up.qtype == down.qtype, "both banks must share one codec");
    require(gate_up.n == experts * 2 * intermediate && gate_up.k == hidden && down.n == experts * hidden &&
                down.k == intermediate,
            "bank shapes differ from [E*2I, H] and [E*H, I]");
    require(workspace_bytes >= resident_moe_workspace_bytes(top_k * columns, intermediate) && workspace != nullptr,
            "workspace is too small");
    require(gate_up.padded_shape[1] <= kMaxHidden && down.padded_shape[1] <= kMaxIntermediate &&
                gate_up.padded_shape[1] >= hidden && down.padded_shape[1] >= intermediate,
            "padded rows exceed the staged activation");
    auto* h = static_cast<float*>(workspace);
    if (row_split(gate_up, QType::Q4_G64_FP16) && row_split(down, QType::Q4_G64_FP16)) {
        require(gate_up.padded_shape[1] % 64 == 0 && down.padded_shape[1] % 64 == 0, "Q4 rows must hold whole groups");
        launch<Q4>(x, ids, gate_up, down, top_k, hidden, intermediate, h, outputs, stream);
    } else if (row_split(gate_up, QType::Q8_G32_FP16) && row_split(down, QType::Q8_G32_FP16)) {
        require(gate_up.padded_shape[1] % 32 == 0 && down.padded_shape[1] % 32 == 0, "Q8 rows must hold whole groups");
        launch<Q8>(x, ids, gate_up, down, top_k, hidden, intermediate, h, outputs, stream);
    } else if (row_split(gate_up, QType::Q2_G64_FP16) && row_split(down, QType::Q2_G64_FP16)) {
        require(gate_up.padded_shape[1] % 64 == 0 && down.padded_shape[1] % 64 == 0, "Q2 rows must hold whole groups");
        launch<Q2>(x, ids, gate_up, down, top_k, hidden, intermediate, h, outputs, stream);
    } else {
        throw std::invalid_argument("resident_moe_experts: banks must be row-split Q2_G64_FP16, Q4_G64_FP16 or Q8_G32_FP16");
    }
}

void resident_latent_experts(const Tensor& x, const Tensor& ids, const Weight& up, const Weight& down,
                             const std::uint16_t* relu2, Tensor& intermediate, Tensor& outputs, cudaStream_t stream) {
    require_latent(x, ids, relu2, intermediate, outputs);
    require(up.n == 512 * 4096 && up.k == 768 && down.n == 512 * 768 && down.k == 4096 &&
                up.qdata && down.qdata && up.qtype == down.qtype, "invalid latent bank shape or format");
    if (up.qtype == QType::BF16 && up.layout == QuantLayout::Contiguous && down.layout == QuantLayout::Contiguous) {
        latent_launch<B16>(x, ids, up, down, relu2, intermediate, outputs, stream);
        return;
    }
    require(up.padded_shape[1] == up.k && down.padded_shape[1] == down.k &&
                row_split(up, up.qtype) && row_split(down, up.qtype), "expected row-split latent banks");
    if (up.qtype == QType::Q2_G64_FP16) {
        latent_launch<Q2>(x, ids, up, down, relu2, intermediate, outputs, stream);
    } else if (up.qtype == QType::Q4_G64_FP16) {
        latent_launch<Q4>(x, ids, up, down, relu2, intermediate, outputs, stream);
    } else {
        throw std::invalid_argument("unsupported MTP latent bank codec");
    }
}

void resident_latent_experts(const Tensor& x, const Tensor& ids, const ExpertBankPlanes& bank,
                             const std::uint16_t* relu2, Tensor& intermediate, Tensor& outputs, cudaStream_t stream) {
    require_latent(x, ids, relu2, intermediate, outputs);
    constexpr int bytes = 4096 / 16 * (768 / 32) * 272;
    static_assert((bytes * 2) % 4096 == 0);
    require(bank.device_records && bank.gate_up_format == QType::MXFP4_E2M1_G32_E8M0 &&
                bank.down_format == bank.gate_up_format && bank.hidden == 768 && bank.intermediate == 4096 &&
                bank.experts == 512 && bank.gate_up_bytes == bytes && bank.record_bytes == 2 * bytes &&
                bank.record_stride == bank.record_bytes, "invalid resident MXFP4 draft bank");
    const int entries = intermediate.ne[1];
    const auto* indices = static_cast<const int*>(ids.data);
    const auto* records = reinterpret_cast<const std::uint8_t*>(bank.device_records);
    auto* middle = static_cast<bf16*>(intermediate.data);
    const pdl::LaunchConfig first{dim3(4096 / 16, grid_rows(entries)), dim3(256), 0, stream};
    const pdl::LaunchConfig last{dim3(768 / 16, grid_rows(entries)), dim3(256), 0, stream};
    CUDA_CHECK(pdl::launch_consumer(first, latent_mxfp4<true>, static_cast<const bf16*>(x.data),
                                    indices, entries, records, relu2, middle));
    CUDA_CHECK(pdl::launch_consumer(last, latent_mxfp4<false>, middle, indices, entries, records,
                                    relu2, static_cast<bf16*>(outputs.data)));
}

} // namespace infernix::ops
