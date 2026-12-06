#pragma once

#include "core/tensor.h"
#include "ops/common/memory.cuh"
#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops::detail {

// Coordinates are logical output rows and tokens of the complete call, including
// when a launcher splits the CUDA grid into several launches.
struct LinearBf16Output {
    __nv_bfloat16* data;
    std::int32_t rows;

    __device__ __forceinline__ __nv_bfloat16* at(int row, int token) const {
        return data + static_cast<std::int64_t>(token) * rows + row;
    }

    __device__ __forceinline__ void store(int row, int token, float value) const {
        *at(row, token) = __float2bfloat16_rn(value);
    }

    __device__ __forceinline__ void store_vector(int row, int token, uint4 values) const {
        store_vec(at(row, token), values);
    }

    // Rows row (even) and row + 1 of one token, as two store()s give them.
    __device__ __forceinline__ void store_row_pair(int row, int token, float first, float second) const {
        *reinterpret_cast<__nv_bfloat162*>(at(row, token)) = __floats2bfloat162_rn(first, second);
    }
};

// The FP32 sum itself, unrounded (vocabulary heads: BF16 logits tie near-equal tokens). Kernels that
// round to BF16 before storing (linear_store_bf16_vector) cannot take it.
struct LinearFp32Output {
    static constexpr bool kFp32 = true;
    float* data;
    std::int32_t rows;

    __device__ __forceinline__ float* at(int row, int token) const {
        return data + static_cast<std::int64_t>(token) * rows + row;
    }

    __device__ __forceinline__ void store(int row, int token, float value) const { *at(row, token) = value; }
};

// Runs `launch` with the output view of `out`: FP32 or BF16 [rows, T].
template <class Launch>
void with_linear_output(Tensor& out, std::int32_t rows, Launch&& launch) {
    if (out.dtype == DType::FP32) {
        launch(LinearFp32Output{static_cast<float*>(out.data), rows});
    } else {
        launch(LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), rows});
    }
}

struct LinearBf16StridedOutput {
    __nv_bfloat16* data;
    std::int64_t leading_dim;
    std::int32_t row_begin;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        data[static_cast<std::int64_t>(token) * leading_dim + row_begin + row] =
            __float2bfloat16_rn(value);
    }
};

struct LinearBf16InputView {
    const __nv_bfloat16* data;
    std::int64_t leading_dim;
    std::int32_t row_begin = 0;

    __device__ __forceinline__ float load(int row, int token) const {
        return __bfloat162float(
            data[static_cast<std::int64_t>(token) * leading_dim + row_begin + row]);
    }
};

template <int SplitRow>
struct LinearBf16SplitOutput2 {
    static_assert(SplitRow > 0);
    LinearBf16StridedOutput first;
    LinearBf16StridedOutput second;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        if (row < SplitRow)
            first.store(row, token, value);
        else
            second.store(row - SplitRow, token, value);
    }
};

// A bound segment still receives coordinates of the complete contraction.
struct LinearBf16SegmentOutput {
    __nv_bfloat16* data;
    int rows;
    int parent_row_begin;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        data[static_cast<std::int64_t>(token) * rows + row - parent_row_begin] =
            __float2bfloat16_rn(value);
    }

    __device__ __forceinline__ void store_vector(int row, int token, uint4 values) const {
        store_vec(data + static_cast<std::int64_t>(token) * rows + row - parent_row_begin, values);
    }

    // Rows row and row + 1 of one token (row - parent_row_begin even), as two store()s give them.
    __device__ __forceinline__ void store_row_pair(int row, int token, float first, float second) const {
        *reinterpret_cast<__nv_bfloat162*>(data + static_cast<std::int64_t>(token) * rows + row - parent_row_begin) =
            __floats2bfloat162_rn(first, second);
    }
};

template <int... SegmentRows>
struct LinearBf16SegmentedOutput {
    static_assert(sizeof...(SegmentRows) > 0 && ((SegmentRows > 0) && ...));
    __nv_bfloat16* data[sizeof...(SegmentRows)];

    // Constant indices keep segment pointers in registers. A runtime array index
    // would spill the pointer array into local memory in CUDA decode kernels.
    template <int Index = 0, int Begin = 0>
    __device__ __forceinline__ LinearBf16SegmentOutput segment(int row) const {
        constexpr int sizes[]{SegmentRows...};
        constexpr int rows = sizes[Index];
        if constexpr (Index + 1 == sizeof...(SegmentRows)) {
            return {data[Index], rows, Begin};
        } else {
            if (row < Begin + rows) return {data[Index], rows, Begin};
            return segment<Index + 1, Begin + rows>(row);
        }
    }

    __device__ __forceinline__ void store(int row, int token, float value) const {
        segment(row).store(row, token, value);
    }

    __device__ __forceinline__ void store_vector(int row, int token, uint4 values) const {
        if constexpr (((SegmentRows % 8 == 0) && ...)) {
            segment(row).store_vector(row, token, values);
        } else {
            const unsigned words[]{values.x, values.y, values.z, values.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
                store(row + i, token,
                      __bfloat162float(__ushort_as_bfloat16(
                          static_cast<unsigned short>(words[i / 2] >> ((i & 1) * 16)))));
        }
    }

    // Rows row (even) and row + 1 of one token, in one segment when every segment's rows are even.
    __device__ __forceinline__ void store_row_pair(int row, int token, float first, float second) const
        requires(((SegmentRows % 2 == 0) && ...))
    {
        segment(row).store_row_pair(row, token, first, second);
    }

    template <int TileRows>
    __device__ __forceinline__ auto bind_tile(int row_begin) const {
        if constexpr (((SegmentRows % TileRows == 0) && ...))
            return segment(row_begin);
        else
            return *this;
    }
};

template <int TileRows, class Output>
__device__ __forceinline__ auto linear_output_tile(Output output, int row_begin) {
    if constexpr (requires { output.template bind_tile<TileRows>(row_begin); })
        return output.template bind_tile<TileRows>(row_begin);
    else
        return output;
}

} // namespace infernix::ops::detail
