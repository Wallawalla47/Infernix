#include "models/muse_glimmer/vision/cuda_geometry.h"

#include "models/muse_glimmer/vision/media_preparation.h"
#include "ops/common/canonical_math.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::models::muse_glimmer::vision {
namespace {

namespace canon = ops::canon;
constexpr unsigned H = kCudaVisionHidden, D = kCudaVisionDim, half = D / 2;
constexpr unsigned kBlock = 128;

void cuda_ok(cudaError_t error, const char* context) {
    if (error != cudaSuccess) { throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(error)); }
}

unsigned grid(std::uint64_t jobs, unsigned block) {
    const auto count = (jobs + block - 1) / block;
    if (count > 0x7fffffffU) { throw std::invalid_argument("Muse CUDA spatial grid overflow"); }
    return static_cast<unsigned>(count);
}

__device__ __forceinline__ float bf(float x) { return canon::bf16_to_f32(canon::f32_to_bf16_rn(x)); }

// A thread a source byte; `stride` elements from one patch to the next, whose `held` bytes fill it.
__global__ void patch_cast(const std::uint8_t* source, std::uint16_t* dest, std::uint64_t items, std::uint32_t held, std::uint32_t stride) {
    const auto i = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= items) { return; }
    const std::uint16_t value = canon::f32_to_bf16_rn(__fdiv_rn(__fsub_rn(float(source[i]), 127.5F), 127.5F));
    std::uint16_t* const row  = dest + i / held * stride + i % held;
    for (std::uint32_t at = 0; at < stride; at += held) { row[at] = value; }
}

__global__ void embed_positions(const std::uint16_t* pixels, const std::uint16_t* table,
                                 const CudaEmbedRow* mapping, std::uint16_t* out, unsigned rows) {
    const auto i = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::uint64_t(rows) * H) { return; }
    const auto token = i / H;
    const auto ch = i % H;
    const auto& map = mapping[token];
    if (map.raster >= rows) { out[i] = 0; return; }
    float position = 0;
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        if (map.index[j] >= 1024) { out[i] = 0; return; }
        const auto v = canon::bf16_to_f32(table[std::uint64_t(map.index[j]) * H + ch]);
        position = __fadd_rn(position, __fmul_rn(v, map.coefficient[j]));
    }
    const auto patch = canon::bf16_to_f32(pixels[std::uint64_t(map.raster) * H + ch]);
    out[i] = canon::f32_to_bf16_rn(__fadd_rn(patch, bf(position)));
}

__global__ void rotary(std::uint16_t* qkv, const std::uint16_t* c, const std::uint16_t* s, unsigned rows) {
    const auto i = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::uint64_t(rows) * H) { return; }
    const auto token = i / H;
    const auto pair = static_cast<unsigned>(i % H);
    const auto j = pair % half;
    const auto start = token * (3 * H) + (pair / half) * D + j;
    const auto trig = token * half + j;
    const auto cosine = canon::bf16_to_f32(c[trig]), sine = canon::bf16_to_f32(s[trig]);
    const auto a = canon::bf16_to_f32(qkv[start]), b = canon::bf16_to_f32(qkv[start + half]);
    qkv[start] = canon::f32_to_bf16_rn(__fsub_rn(__fmul_rn(a, cosine), __fmul_rn(b, sine)));
    qkv[start + half] = canon::f32_to_bf16_rn(__fadd_rn(__fmul_rn(b, cosine), __fmul_rn(a, sine)));
}

// Two values a thread, and the row's channel pair of the bias.
__global__ void bias_gelu(std::uint32_t* x, const std::uint32_t* bias, unsigned pairs, std::uint64_t items) {
    const auto i = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= items) { return; }
    const std::uint32_t word = x[i], add = bias[i % pairs];
    const auto gelu          = [](float value) { return __fmul_rn(__fmul_rn(0.5F, value), erfcf(__fmul_rn(value, -0.70710678118654752F))); };
    const float low  = canon::bf16_to_f32(static_cast<std::uint16_t>(word)) + canon::bf16_to_f32(static_cast<std::uint16_t>(add));
    const float high = canon::bf16_to_f32(static_cast<std::uint16_t>(word >> 16)) +
                       canon::bf16_to_f32(static_cast<std::uint16_t>(add >> 16));
    x[i] = canon::f32_to_bf16_rn(gelu(low)) | std::uint32_t(canon::f32_to_bf16_rn(gelu(high))) << 16;
}

__global__ void projection_merge(const std::uint16_t* x, const CudaPoolTaps* taps, std::uint16_t* out,
                                  unsigned rows, unsigned merged) {
    const auto i = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::uint64_t(merged) * H * 4) { return; }
    const auto tile = i / (H * 4);
    const auto subpixel = i % 4;
    const auto channel = (i / 4) % H;
    const auto group = taps[tile * 4 + subpixel];
    if ((group.count != 1 && group.count != 4) || group.row[0] >= rows) {
        out[i] = 0;
        return;
    }
    if (group.count == 1) {
        out[i] = x[std::uint64_t(group.row[0]) * H + channel];
        return;
    }
    float value = 0;
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
        if (group.row[k] >= rows) { out[i] = 0; return; }
        value = __fadd_rn(value, canon::bf16_to_f32(x[std::uint64_t(group.row[k]) * H + channel]));
    }
    out[i] = canon::f32_to_bf16_rn(value * 0.25F);
}

// One block owns one projected image/video token. Precompute the scaleless
// RMS before rewriting any value; the adapter intentionally has no learned gain.
__global__ void perception_rms(std::uint16_t* rows, unsigned width, float eps) {
    auto* row = rows + std::uint64_t(blockIdx.x) * width;
    __shared__ float reduction[kBlock];
    float energy = 0;
    for (auto i = threadIdx.x; i < width; i += blockDim.x) {
        const auto x = canon::bf16_to_f32(row[i]);
        energy = __fadd_rn(energy, __fmul_rn(x, x));
    }
    reduction[threadIdx.x] = energy;
    __syncthreads();
    for (unsigned step = kBlock / 2; step; step >>= 1) {
        if (threadIdx.x < step) { reduction[threadIdx.x] = __fadd_rn(reduction[threadIdx.x], reduction[threadIdx.x + step]); }
        __syncthreads();
    }
    const auto inv = powf(__fadd_rn(__fdiv_rn(reduction[0], float(width)), eps), -0.5F);
    for (auto i = threadIdx.x; i < width; i += blockDim.x) {
        row[i] = canon::f32_to_bf16_rn(__fmul_rn(canon::bf16_to_f32(row[i]), inv));
    }
}

} // namespace

void cuda_vision_cast_patches(const std::uint8_t* source, std::uint16_t* patches, std::uint32_t rows, std::uint32_t patch_bytes, cudaStream_t stream) {
    if (!source || !patches || !rows || (patch_bytes != kFrameElements && patch_bytes != kPatchElements)) { throw std::invalid_argument("invalid Muse CUDA patch cast"); }
    const auto count = std::uint64_t(rows) * patch_bytes;
    patch_cast<<<grid(count, kBlock), kBlock, 0, stream>>>(source, patches, count, patch_bytes, kPatchElements);
    cuda_ok(cudaGetLastError(), "Muse CUDA raw patch BF16 cast");
}

void cuda_vision_embed_positions(const std::uint16_t* raster, const std::uint16_t* table,
    const CudaEmbedRow* layout, std::uint16_t* windows, std::uint32_t rows, cudaStream_t stream) {
    if (!raster || !table || !layout || !windows || !rows || raster == windows) {
        throw std::invalid_argument("invalid Muse CUDA embedding raster, learned positions or output");
    }
    embed_positions<<<grid(std::uint64_t(rows) * H, kBlock), kBlock, 0, stream>>>(raster, table, layout, windows, rows);
    cuda_ok(cudaGetLastError(), "Muse CUDA learned position interpolation and window placement");
}

void cuda_vision_rotate(std::uint16_t* qkv, const std::uint16_t* cosine, const std::uint16_t* sine, std::uint32_t rows,
                        cudaStream_t stream) {
    if (!qkv || !cosine || !sine || !rows) { throw std::invalid_argument("invalid Muse CUDA rotary tensors"); }
    rotary<<<grid(std::uint64_t(rows) * H, kBlock), kBlock, 0, stream>>>(qkv, cosine, sine, rows);
    cuda_ok(cudaGetLastError(), "Muse CUDA axial rotary launch");
}

void cuda_vision_bias_gelu(std::uint16_t* x, const std::uint16_t* bias, std::uint32_t rows, std::uint32_t width,
                           cudaStream_t stream) {
    if (!x || !bias || !rows || !width || width % 2 != 0 || reinterpret_cast<std::uintptr_t>(x) % 4 != 0 ||
            reinterpret_cast<std::uintptr_t>(bias) % 4 != 0) {
        throw std::invalid_argument("invalid Muse CUDA bias and GELU tensors");
    }
    const auto items = std::uint64_t(rows) * (width / 2);
    bias_gelu<<<grid(items, kBlock), kBlock, 0, stream>>>(reinterpret_cast<std::uint32_t*>(x),
                                                         reinterpret_cast<const std::uint32_t*>(bias), width / 2, items);
    cuda_ok(cudaGetLastError(), "Muse CUDA bias and GELU launch");
}

void cuda_vision_merge(const std::uint16_t* input, const CudaPoolTaps* taps, std::uint16_t* merged,
    std::uint32_t source_rows, std::uint32_t projected_rows, cudaStream_t stream) {
    if (!input || !taps || !merged || input == merged || !source_rows || !projected_rows ||
            projected_rows > source_rows / 4) {
        throw std::invalid_argument("invalid Muse CUDA visual merge tensors");
    }
    projection_merge<<<grid(std::uint64_t(projected_rows) * H * 4, kBlock), kBlock, 0, stream>>>(
        input, taps, merged, source_rows, projected_rows);
    cuda_ok(cudaGetLastError(), "Muse CUDA inverse-window pool and merge launch");
}

void cuda_perception_rms(std::uint16_t* output, std::uint32_t rows, cudaStream_t stream) {
    if (!output || !rows || rows > 0x7fffffffU) { throw std::invalid_argument("invalid Muse perception RMS rows"); }
    perception_rms<<<rows, kBlock, 0, stream>>>(output, 6656, 1e-5F);
    cuda_ok(cudaGetLastError(), "Muse CUDA scaleless perception RMS launch");
}

} // namespace infernix::models::muse_glimmer::vision
