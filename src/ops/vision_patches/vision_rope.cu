#include "infernix/ops/vision_rope.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/math.cuh"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace infernix::ops {
namespace {

constexpr int kThreads = 16 * 128 / 8;

__device__ __forceinline__ unsigned rotate(unsigned pair, float c, float s) {
    const float re = __uint_as_float(pair << 16);
    const float im = __uint_as_float(pair & 0xffff0000U);
    return pack_bf16x2(fmaf(re, c, -im * s), fmaf(re, s, im * c));
}

__device__ __forceinline__ uint4 rotate_four(uint4 x, float4 a, float4 b) {
    return make_uint4(rotate(x.x, a.x, a.y), rotate(x.y, a.z, a.w), rotate(x.z, b.x, b.y),
                      rotate(x.w, b.z, b.w));
}

// One CTA per patch. Each eight-lane group stays on one axis of a head.
// The same two float4 loads supply four adjacent complex pairs of both Q and K.
__global__ void __launch_bounds__(kThreads)
    vision_rope_kernel(uint4* q, uint4* k, std::int64_t qs, std::int64_t ks, const int2* positions,
                       const float4* table) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    pdl::enter();
    const int2 pos       = positions[t];
    const int group      = tid % 16;
    const int coordinate = group < 8 ? pos.x : pos.y;
    if (static_cast<unsigned>(coordinate) >= kVisionRopeExtent) { return; }
    const int base = coordinate * 32 + group * 2;
    const float4 a = table[base], b = table[base + 1];
    const uint4 query = q[t * qs + tid], key = k[t * ks + tid];
    q[t * qs + tid] = rotate_four(query, a, b);
    k[t * ks + tid] = rotate_four(key, a, b);
}

bool aligned(const Tensor& tensor, unsigned bytes) {
    return tensor.data && reinterpret_cast<std::uintptr_t>(tensor.data) % bytes == 0;
}

bool valid_heads(const Tensor& x, int tokens) {
    return aligned(x, 16) && x.dtype == DType::BF16 && x.ne[0] == 128 && x.ne[1] == 16 &&
           x.ne[2] == tokens && x.ne[3] == 1 && x.nb[0] == 2 && x.nb[1] == 256 && x.nb[2] >= 4096 &&
           x.nb[2] % 16 == 0;
}

} // namespace

VisionRopeTable prepare_vision_rope() {
    VisionRopeTable table{};
    for (int j = 0; j < 64; ++j) {
        const int frequency = 2 * (j % 32) + j / 32;
        const double inv    = std::pow(10000.0, -frequency / 64.0);
        for (int p = 0; p < kVisionRopeExtent; ++p) {
            table[128 * p + 2 * j]     = static_cast<float>(std::cos(p * inv));
            table[128 * p + 2 * j + 1] = static_cast<float>(std::sin(p * inv));
        }
    }
    return table;
}

void vision_rope(Tensor& q, Tensor& k, const Tensor& positions, const Tensor& table,
                 cudaStream_t stream) {
    const int tokens = q.ne[2];
    if (tokens <= 0 || !valid_heads(q, tokens) || !valid_heads(k, tokens) || q.data == k.data ||
        !aligned(positions, 8) || positions.dtype != DType::I32 || positions.ne[0] != 2 ||
        positions.ne[1] != tokens || positions.ne[2] != 1 || positions.ne[3] != 1 ||
        !positions.is_contiguous() || !aligned(table, 16) || table.dtype != DType::FP32 ||
        table.ne[0] != 2 || table.ne[1] != 64 || table.ne[2] != kVisionRopeExtent ||
        table.ne[3] != 1 || !table.is_contiguous()) {
        throw std::invalid_argument(
            "vision_rope: expected BF16 [128,16,T], I32 [2,T] and FP32 [2,64,110]");
    }
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(tokens), dim3(kThreads), 0, stream}, vision_rope_kernel, static_cast<uint4*>(q.data),
        static_cast<uint4*>(k.data), q.nb[2] / 16, k.nb[2] / 16,
        static_cast<const int2*>(positions.data), static_cast<const float4*>(table.data)));
}

} // namespace infernix::ops
