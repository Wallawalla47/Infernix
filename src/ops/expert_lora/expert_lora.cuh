#pragma once

// The device side of a routed expert's low-rank terms: a warp's row product, the terms' chain, and the hook the experts' gate/up kernels call in place of their
// activation (infernix/ops/expert_lora.h).

#include "infernix/ops/expert_lora.h"
#include "ops/expert_lora/expert_lora_math.h"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops::expert_lora {

__device__ __forceinline__ void unpack(const uint4& v, float (&out)[kBlock]) {
    const std::uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i]     = __uint_as_float(w[i] << 16);
        out[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000U);
    }
}

__device__ __forceinline__ uint4 pack(const std::uint16_t (&v)[kBlock]) {
    return make_uint4(v[0] | static_cast<unsigned>(v[1]) << 16, v[2] | static_cast<unsigned>(v[3]) << 16, v[4] | static_cast<unsigned>(v[5]) << 16,
                      v[6] | static_cast<unsigned>(v[7]) << 16);
}

// row_product by a whole warp, its value in lane 0: a lane is a block. `a` and `x` on 16-byte boundaries, k a multiple of kBlock.
__device__ __forceinline__ float warp_product(const std::uint16_t* a, const std::uint16_t* x, int k) {
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    float s[kBlock] = {};
    for (int at = lane * kBlock; at < k; at += kStride) {
        float av[kBlock], xv[kBlock];
        unpack(*reinterpret_cast<const uint4*>(a + at), av);
        unpack(*reinterpret_cast<const uint4*>(x + at), xv);
#pragma unroll
        for (int i = 0; i < kBlock; ++i) { s[i] = __fmaf_rn(av[i], xv[i], s[i]); }
    }
    float q = fold_block(s);
#pragma unroll
    for (int step = kBlocks / 2; step > 0; step /= 2) {
        const float other = __shfl_down_sync(0xFFFFFFFFU, q, step);
        if (lane < step) { q = __fadd_rn(q, other); }
    }
    return q;
}

// Whether column `column` of a call takes the adapter's terms.
__device__ __forceinline__ bool column_on(const LoraLaneMask& lanes, int column) {
    if (lanes.enabled == nullptr) { return true; }
    const int lane = lanes.width > 0 ? column / lanes.width : column;
    return lanes.enabled[lanes.slots != nullptr ? lanes.slots[lane] : lane] != 0;
}

// `expand` for eight consecutive rows from `row`: b [rank, width], u in shared memory.
__device__ __forceinline__ void expand_block(const std::uint16_t* b, int width, int row, const float* u, int rank, float (&c)[kBlock]) {
#pragma unroll
    for (int i = 0; i < kBlock; ++i) { c[i] = 0.0F; }
    for (int j = 0; j < rank; ++j) {
        float bv[kBlock];
        unpack(*reinterpret_cast<const uint4*>(b + static_cast<std::int64_t>(j) * width + row), bv);
        const float uj = u[j];
#pragma unroll
        for (int i = 0; i < kBlock; ++i) { c[i] = __fmaf_rn(bv[i], uj, c[i]); }
    }
}

// CombineLora in a combine's kernel. The ranks A h of column t's entries, an entry and rank a warp of the calling block: put(slot, j, value) in the warp's lane 0, slot
// top_k the shared expert's.
template <int kWarps, class Put>
__device__ __forceinline__ void combine_ranks(const CombineLora& c, int t, int top_k, const Put& put) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const bool on = column_on(c.lanes, t), first = (threadIdx.x & 31U) == 0;
    for (int i = warp; i < top_k * c.routed.rank; i += kWarps) {
        const int slot = i / c.routed.rank, j = i % c.routed.rank, entry = t * top_k + slot;
        const std::int64_t row = (c.routed.a_shared ? 0 : static_cast<std::int64_t>(c.ids[entry]) * c.routed.rank) + j;
        const float value = on || j < c.routed.always ? warp_product(c.routed.a + row * c.inter, c.h + static_cast<std::int64_t>(entry) * c.inter, c.inter) : 0.0F;
        if (first) { put(slot, j, value); }
    }
    for (int j = warp; j < c.shared.rank; j += kWarps) {
        const float value =
            on || j < c.shared.always ? warp_product(c.shared.a + static_cast<std::int64_t>(j) * c.inter, c.h + static_cast<std::int64_t>(c.entries + t) * c.inter, c.inter) : 0.0F;
        if (first) { put(top_k, j, value); }
    }
}

// Output y (a BF16 value) of an entry with ranks u, given its row's b by rank: expert_lora_down's expand and add.
__device__ __forceinline__ float combine_add(const float (&b)[kCombineLoraMaxRank], const float* u, int rank, float y) {
    float c = 0.0F;
#pragma unroll
    for (int j = 0; j < kCombineLoraMaxRank; ++j) {
        if (j < rank) { c = __fmaf_rn(b[j], u[j], c); }
    }
    return c == 0.0F ? y : __bfloat162float(__float2bfloat16_rn(__fadd_rn(y, c)));
}

// Row d of a part's B by rank.
__device__ __forceinline__ void combine_row(const CombineLora::Part& part, int hidden, int d, float (&b)[kCombineLoraMaxRank]) {
#pragma unroll
    for (int j = 0; j < kCombineLoraMaxRank; ++j) {
        b[j] = j < part.rank ? canon::bf16_to_f32(part.b[static_cast<std::int64_t>(j) * hidden + d]) : 0.0F;
    }
}

// A block's own ranks, [slot][rank], for at most `Slots` slots.
template <int Slots>
__device__ __forceinline__ float* combine_store() {
    __shared__ float u[Slots * kCombineLoraMaxRank];
    return u;
}

// The activation of an expert's intermediate i at entry `entry`: canon::swiglu_bf16(gate, up), with the entry's terms added to both first and the result stored for
// the down rows' term. kOn false is the activation alone, the kernels' instance without an adapter.
template <bool kOn>
__device__ __forceinline__ std::uint16_t swiglu(const ExpertLoraHook& hook, int entry, int i, std::uint16_t gate, std::uint16_t up) {
    if constexpr (!kOn) {
        return canon::swiglu_bf16(gate, up);
    } else {
        if (entry >= hook.entries) { return canon::swiglu_bf16(gate, up); }
        if (hook.terms != nullptr) {
            const std::uint16_t* terms = hook.terms + 2 * static_cast<std::int64_t>(entry) * hook.inter;
            gate                       = adapted(gate, terms[i]);
            up                         = adapted(up, terms[hook.inter + i]);
        }
        const std::uint16_t h = canon::swiglu_bf16(gate, up);
        if (hook.h != nullptr) { hook.h[static_cast<std::int64_t>(entry) * hook.inter + i] = h; }
        return h;
    }
}

// The same for an ungated expert whose activation is a table over the BF16 up output (Mistral 5's clamped squared ReLU).
template <bool kOn>
__device__ __forceinline__ std::uint16_t table_activation(const ExpertLoraHook& hook, int entry, int i, std::uint16_t up, const std::uint16_t* table) {
    if constexpr (!kOn) {
        return __ldg(table + up);
    } else {
        if (hook.terms != nullptr) { up = adapted(up, hook.terms[static_cast<std::int64_t>(entry) * hook.inter + i]); }
        const std::uint16_t h = __ldg(table + up);
        if (hook.h != nullptr) { hook.h[static_cast<std::int64_t>(entry) * hook.inter + i] = h; }
        return h;
    }
}

} // namespace infernix::ops::expert_lora
