#include "infernix/ops/vision_patches.h"

#include "core/device.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

constexpr int kThreads = 256;
// A patch's samples as 4-byte quads: 768 / 4.
constexpr int kQuadsPerPatch = kStillPatchSamples / 4;
static_assert(kStillPatchSamples % 4 == 0 && kThreads == 256, "one table entry a thread");

// Each block first writes the normalization table (thread v: bf16_rne(v / 127.5 - 1), each step correctly rounded),
// then each thread expands one quad of samples: 4 consecutive columns of one row of one channel, which land as one
// 8-byte store in each temporal plane. Quad g of the samples is patch g / 192, channel (g % 192) / 64, columns
// 4 (g % 64) .. of its plane: the samples' order is the output's with the plane pair removed.
__global__ void __launch_bounds__(kThreads) expand_still_kernel(const uchar4* __restrict__ samples, std::int64_t quads,
                                                               uint2* __restrict__ out) {
    __shared__ std::uint16_t table[256];
    const float normalized  = __fsub_rn(__fdiv_rn(static_cast<float>(threadIdx.x), 127.5f), 1.0f);
    table[threadIdx.x]      = __bfloat16_as_ushort(__float2bfloat16_rn(normalized));
    __syncthreads();
    const std::int64_t g = static_cast<std::int64_t>(blockIdx.x) * kThreads + threadIdx.x;
    if (g >= quads) { return; }
    const uchar4 s         = samples[g];
    const std::int64_t p   = g / kQuadsPerPatch;
    const int q            = static_cast<int>(g - p * kQuadsPerPatch);
    const int channel      = q / 64;
    const int offset       = (q % 64) * 4; // y * 16 + x of the quad's first column
    const uint2 words      = make_uint2(static_cast<unsigned>(table[s.x]) | (static_cast<unsigned>(table[s.y]) << 16U),
                                        static_cast<unsigned>(table[s.z]) | (static_cast<unsigned>(table[s.w]) << 16U));
    const std::int64_t at  = (p * 1536 + channel * 512 + offset) / 4; // in 4-word units
    out[at]                = words;      // temporal plane 0
    out[at + 256 / 4]      = words;      // temporal plane 1
}

} // namespace

void vision_expand_still_patches(const std::uint8_t* samples, Tensor& out, cudaStream_t stream) {
    if (samples == nullptr || out.data == nullptr || out.dtype != DType::BF16 || !out.is_contiguous() ||
        out.ne[0] != 2 * kStillPatchSamples || out.ne[1] < 1 || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("vision_expand_still_patches: samples and a contiguous BF16 [1536, P] output");
    }
    if (reinterpret_cast<std::uintptr_t>(samples) % 4 != 0 || reinterpret_cast<std::uintptr_t>(out.data) % 8 != 0) {
        throw std::invalid_argument("vision_expand_still_patches: samples 4-byte and output 8-byte aligned");
    }
    const std::int64_t quads  = static_cast<std::int64_t>(out.ne[1]) * kQuadsPerPatch;
    const std::int64_t blocks = (quads + kThreads - 1) / kThreads;
    expand_still_kernel<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
        reinterpret_cast<const uchar4*>(samples), quads, static_cast<uint2*>(out.data));
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("vision_expand_still_patches: ") + cudaGetErrorString(error));
    }
}

} // namespace infernix::ops
