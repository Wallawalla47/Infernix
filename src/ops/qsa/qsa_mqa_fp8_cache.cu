#include "infernix/ops/qsa_mqa_fp8_cache.h"

#include "core/paged_kv_cache.h"
#include "core/pdl.cuh"
#include "ops/qsa/fp8_group.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

constexpr int kGroups = 4, kThreads = kGroups * kWarpSize, kBytes = 528;

struct Row {
    unsigned codes[kGroups][kWarpSize];
    float scales[kGroups];
};
static_assert(sizeof(Row) == kBytes);

// Each warp handles a full group, two warps per projection. Code and
// scale addresses use the same physical slot even for reordered pages.
__global__ void write_rows(const uint2* k, const uint2* v, const int* slots, Row* cache,
                           std::size_t capacity, int min_exponent) {
    pdl::enter();
    const auto t = static_cast<std::size_t>(blockIdx.x);
    const auto slot = static_cast<std::size_t>(slots[t]);
    if (slot >= capacity) { return; }
    const int g = threadIdx.x / kWarpSize;
    const auto i = t * 64 + threadIdx.x % 64;
    const auto x = detail::fp8_group::load_four((g < 2 ? k : v)[i]);
    const float scale = detail::fp8_group::encode(x, cache[slot].codes[g], min_exponent);
    if (threadIdx.x % kWarpSize == 0) { cache[slot].scales[g] = scale; }
}

__global__ void gather_rows(const Row* cache, const int* slots, uint2* out, std::size_t capacity) {
    pdl::enter();
    const auto t = static_cast<std::size_t>(blockIdx.x);
    const auto slot = static_cast<std::size_t>(slots[t]);
    if (slot >= capacity) { return; }
    const int g = threadIdx.x / kWarpSize;
    const unsigned codes = cache[slot].codes[g][threadIdx.x % kWarpSize];
    const float scale = cache[slot].scales[g];
    uint2 result;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const __half2 pair = __nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(codes >> (16 * j)), __NV_E4M3);
        const auto x = __half22float2(pair);
        const __nv_bfloat162_raw bits =
            __floats2bfloat162_rn(__fmul_rn(x.x, scale), __fmul_rn(x.y, scale));
        (j == 0 ? result.x : result.y) = bits.x | (static_cast<unsigned>(bits.y) << 16);
    }
    out[t * kThreads + threadIdx.x] = result;
}

bool dense(const Tensor& x, DType type, int n, int m = 1, int p = 1) {
    return x.data && reinterpret_cast<std::uintptr_t>(x.data) % (type == DType::BF16 ? 8 : 4) == 0 &&
           x.dtype == type && x.ne[0] == n && x.ne[1] == m && x.ne[2] == p && x.ne[3] == 1 &&
           x.is_contiguous();
}

std::size_t validate(const Tensor& cache, const Tensor& slots) {
    const int pages = cache.ne[2];
    if (pages <= 0 || slots.ne[0] <= 0 || !dense(slots, DType::I32, slots.ne[0]) ||
        !dense(cache, DType::U8, kBytes, kPagedKVPageSize, pages)) {
        throw std::invalid_argument("FP8 MQA: invalid cache or slot map");
    }
    return static_cast<std::size_t>(pages) * kPagedKVPageSize;
}

void check(cudaError_t error) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("FP8 MQA: ") + cudaGetErrorString(error));
    }
}

} // namespace

void qsa_mqa_fp8_write(const Tensor& k, const Tensor& v, const Tensor& slots, Tensor& cache,
                       float scale_floor, cudaStream_t stream) {
    const auto capacity = validate(cache, slots);
    const int columns = slots.ne[0];
    const float floor_peak = 448.0F * scale_floor;
    if (!dense(k, DType::BF16, 256, columns) || !dense(v, DType::BF16, 256, columns) ||
        !std::isfinite(floor_peak) || scale_floor < 0.0F) {
        throw std::invalid_argument("FP8 MQA: invalid K/V or scale floor");
    }
    // Apply the reference's FP32 floor to the maximum before division.
    // Rounding upward is monotone, so its exponent can be folded once.
    int exponent = 0;
    if (scale_floor > 0) {
        int e;
        const float fraction = std::frexp(floor_peak / 448.0F, &e);
        exponent = std::max(1, 127 + e - (fraction == 0.5F));
    }
    check(pdl::launch_consumer({dim3(columns), dim3(kThreads), 0, stream}, write_rows,
                               static_cast<const uint2*>(k.data), static_cast<const uint2*>(v.data),
                               static_cast<const int*>(slots.data), static_cast<Row*>(cache.data),
                               capacity, exponent));
}

void qsa_mqa_fp8_gather(const Tensor& cache, const Tensor& slots, Tensor& out, cudaStream_t stream) {
    const auto capacity = validate(cache, slots);
    const int columns = slots.ne[0];
    if (!dense(out, DType::BF16, 512, columns)) {
        throw std::invalid_argument("FP8 MQA: invalid gather output");
    }
    check(pdl::launch_consumer({dim3(columns), dim3(kThreads), 0, stream}, gather_rows,
                               static_cast<const Row*>(cache.data), static_cast<const int*>(slots.data),
                               static_cast<uint2*>(out.data), capacity));
}

} // namespace infernix::ops
