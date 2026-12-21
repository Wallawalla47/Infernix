#include "infernix/ops/vision_patches.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/kernel/rmsnorm.cuh"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace infernix::ops {
namespace {

constexpr int kThreads = 256;

__global__ void pack_patches(const float2* pixels, int width, int height, int columns,
                             __nv_bfloat162* out, int2* positions) {
    pdl::enter();
    const int patch = static_cast<int>(blockIdx.x);
    const int row = patch / columns;
    const int col = patch % columns;
    if (threadIdx.x == 0) { positions[patch] = make_int2(row, col); }
    // Pairs never straddle the fourteen-pixel patch boundary.
    for (int i = threadIdx.x; i < 320; i += kThreads) {
        float2 v = make_float2(0, 0);
        if (i < 294) {
            const int plane = i / 98;
            const int y = row * 14 + (i / 7) % 14;
            v = pixels[(plane * height + y) * (width / 2) + col * 7 + i % 7];
        }
        out[patch * 320 + i] = __float22bfloat162_rn(v);
    }
}

__device__ __forceinline__ unsigned pair(unsigned a, unsigned b, int shift) {
    return ((a >> shift) & 0xffffU) | ((b >> shift) << 16);
}

__global__ void merge_patches(const unsigned* features, int cols, uint4* cells) {
    pdl::enter();
    const int cell = static_cast<int>(blockIdx.x);
    const int patch = (cell / cols) * 4 * cols + 2 * (cell % cols);
    const auto* first = features + patch * 1024;
    const auto* second = first + 2 * cols * 1024;
    // Two consecutive features per thread. One aligned store
    // contains both channels' four spatial positions.
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int i = n * kThreads + threadIdx.x;
        const auto a = first[i], b = first[1024 + i];
        const auto c = second[i], d = second[1024 + i];
        cells[cell * 1024 + i] = make_uint4(pair(a, b, 0), pair(c, d, 0), pair(a, b, 16), pair(c, d, 16));
    }
}

bool dense(const Tensor& t, int alignment, DType type, int x, int y, int z = 1) {
    return t.data && reinterpret_cast<std::uintptr_t>(t.data) % alignment == 0 &&
           t.dtype == type && t.ne[0] == x && t.ne[1] == y && t.ne[2] == z && t.ne[3] == 1 && t.is_contiguous();
}

} // namespace

void pixtral_patches(const Tensor& image, Tensor& patches, Tensor& positions, cudaStream_t stream) {
    const int width = image.ne[0], height = image.ne[1];
    if (width < 28 || height < 28 || width > 1540 || height > 1540 || width % 28 || height % 28 ||
        !dense(image, 8, DType::FP32, width, height, 3)) {
        throw std::invalid_argument("Pixtral expects a planar FP32 image on the 28-pixel grid");
    }
    const int count = width / 14 * (height / 14);
    if (!dense(patches, 4, DType::BF16, 640, count) || !dense(positions, 8, DType::I32, 2, count) ||
        patches.data == positions.data || patches.data == image.data || image.data == positions.data) {
        throw std::invalid_argument("Pixtral patch or position layout");
    }
    CUDA_CHECK(pdl::launch_consumer({dim3(count), dim3(kThreads), 0, stream}, pack_patches,
                                    static_cast<const float2*>(image.data), width, height, width / 14,
                                    static_cast<__nv_bfloat162*>(patches.data), static_cast<int2*>(positions.data)));
}

void pixtral_rmsnorm(const Tensor& x, const Tensor& gain, float eps, Tensor& out, cudaStream_t stream) {
    const int n = x.ne[1];
    if (n < 1 || n > 12100 || !(eps > 0) || !std::isfinite(eps) ||
        !dense(x, 4, DType::BF16, 2048, n) || !dense(gain, 4, DType::BF16, 2048, 1) ||
        !dense(out, 4, DType::BF16, 2048, n) || out.data == gain.data || out.data == x.data) {
        throw std::invalid_argument("Pixtral normalization layout or epsilon");
    }
    rmsnorm_d2048_bf16x2_kernel<RmsEpilogue::RoundBeforeWeight><<<n, 512, 0, stream>>>(
        static_cast<const __nv_bfloat162*>(x.data), static_cast<const __nv_bfloat162*>(gain.data), nullptr,
        static_cast<__nv_bfloat162*>(out.data), n, eps);
    CUDA_CHECK(cudaGetLastError());
}

void pixtral_merge(const Tensor& features, Tensor& cells, cudaStream_t stream) {
    const int cols = cells.ne[1], rows = cells.ne[2];
    if (cols < 1 || cols > 55 || rows < 1 || rows > 55 ||
        !dense(features, 4, DType::BF16, 2048, 2 * cols, 2 * rows) ||
        !dense(cells, 16, DType::BF16, 8192, cols, rows) || features.data == cells.data) {
        throw std::invalid_argument("Pixtral 2x2 patch merge layout");
    }
    CUDA_CHECK(pdl::launch_consumer({dim3(cols * rows), dim3(kThreads), 0, stream}, merge_patches,
                                    static_cast<const unsigned*>(features.data), cols, static_cast<uint4*>(cells.data)));
}

} // namespace infernix::ops
