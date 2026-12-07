#pragma once

// infernix::ops - the causal_conv1d pieces a fused projection epilogue shares with the convolution kernels
// (causal_conv1d.cuh, whose kernels one translation unit defines): the paired FP32 tap and the output address maps.

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

__device__ __forceinline__ void causal_conv1d_acc_pair(__nv_bfloat162 w, __nv_bfloat162 x,
                                                       float& acc0, float& acc1) {
    acc0 += __low2float(w) * __low2float(x);
    acc1 += __high2float(w) * __high2float(x);
}

namespace detail {

// One destination column resolved for a fixed row: the address of element (row,0) and the row
// count of the destination that owns it.
template <class Element>
struct CausalConvOutputColumn {
    Element* base;
    std::int32_t rows;

    __device__ __forceinline__ Element* at(std::int32_t t) const {
        return base + static_cast<std::int64_t>(t) * rows;
    }
};

// Output address map for three destinations partitioned by row. The partition is a template
// parameter: the registered geometries are the only ones the wrapper admits, so the boundaries and
// the three leading dimensions are constants here. Callers writing pairs pass halved row counts,
// which requires every boundary to be even.
template <class Element, std::int32_t Rows0, std::int32_t Rows1, std::int32_t Rows2>
struct CausalConvSplitOutput3 {
    static_assert(Rows0 > 0 && Rows1 > 0 && Rows2 > 0);

    Element* __restrict__ out0;
    Element* __restrict__ out1;
    Element* __restrict__ out2;

    __device__ __forceinline__ CausalConvOutputColumn<Element> column(std::int64_t row) const {
        constexpr std::int32_t split1 = Rows0;
        constexpr std::int32_t split2 = Rows0 + Rows1;
        if (row < split1) { return {out0 + row, Rows0}; }
        if (row < split2) { return {out1 + (row - split1), Rows1}; }
        return {out2 + (row - split2), Rows2};
    }
};

} // namespace detail
} // namespace infernix::ops
