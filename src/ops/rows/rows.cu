#include "infernix/ops/rows.h"

#include "core/device.h"
#include "core/dtype.h"
#include "core/grid_rows.h"
#include "core/pdl.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

constexpr int kMaxOutputs = 8;
constexpr int kThreads    = 256;

struct SplitTargets {
    __nv_bfloat16* data[kMaxOutputs];
    int begin[kMaxOutputs + 1];
    int count;
};

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("rows: ") + message); }
}

bool contiguous_bf16(const Tensor& t) {
    return t.data != nullptr && t.dtype == DType::BF16 && t.is_contiguous() && t.ne[2] == 1 && t.ne[3] == 1;
}

// The output holding row `row`: the last one beginning at or before it (an empty output begins where the next one
// does, which then wins). The scan is unrolled over constant indices, so `targets` stays in the parameter bank; the
// former `while` over a runtime index copied all 104 bytes of it to local memory in every thread.
struct SplitTarget {
    __nv_bfloat16* data;
    int begin, width;
};
__device__ __forceinline__ SplitTarget split_target(const SplitTargets& targets, int row) {
    SplitTarget out{targets.data[0], 0, targets.begin[1]};
#pragma unroll
    for (int i = 1; i < kMaxOutputs; ++i) {
        if (row >= targets.begin[i]) { out = {targets.data[i], targets.begin[i], targets.begin[i + 1] - targets.begin[i]}; }
    }
    return out;
}

// The split kernels give each row of blocks every gridDim.y-th column (core/grid_rows.h).
__global__ void split_kernel(const __nv_bfloat16* __restrict__ in, int rows, int columns, SplitTargets targets) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) { return; }
    const SplitTarget target = split_target(targets, r);
    for (int t = blockIdx.y; t < columns; t += gridDim.y) {
        target.data[static_cast<std::size_t>(t) * target.width + (r - target.begin)] =
            in[static_cast<std::size_t>(t) * rows + r];
    }
}

// Eight rows (16 bytes) per thread: every output boundary, the row count and every pointer are
// multiples of eight elements, so a thread's rows lie in one output and both accesses are aligned.
__global__ void split_vector_kernel(const uint4* __restrict__ in, int rows8, int columns, SplitTargets targets) {
    pdl::enter(); // launched as a programmatic dependent
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows8) { return; }
    const int row            = r * 8;
    const SplitTarget target = split_target(targets, row);
    auto* out                = reinterpret_cast<uint4*>(target.data);
    for (int t = blockIdx.y; t < columns; t += gridDim.y) {
        out[(static_cast<std::size_t>(t) * target.width + (row - target.begin)) / 8] =
            in[static_cast<std::size_t>(t) * rows8 + r];
    }
}

struct ListedColumns {
    std::int32_t column[kGatherListedColumns];
};

// gather_listed_columns: grid row i copies listed column i. `T` is uint4 (16 bytes a thread: every column starts
// 16-byte aligned) or the element type; `units` counts T per column. The list stays in the parameter bank.
template <class T>
__global__ void gather_listed_kernel(const T* __restrict__ in, std::int64_t units, const __grid_constant__ ListedColumns list,
                                     T* __restrict__ out) {
    pdl::enter(); // launched as a programmatic dependent
    const std::int64_t u = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (u >= units) { return; }
    const auto i = static_cast<std::int64_t>(blockIdx.y);
    out[i * units + u] = in[static_cast<std::int64_t>(list.column[blockIdx.y]) * units + u];
}

__global__ void gather_kernel(const __nv_bfloat16* __restrict__ in, int rows,
                              const std::int32_t* __restrict__ columns, __nv_bfloat16* __restrict__ out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y;
    if (r < rows) {
        out[static_cast<std::size_t>(i) * rows + r] = in[static_cast<std::size_t>(columns[i]) * rows + r];
    }
}

} // namespace

void split_rows(const Tensor& in, std::span<Tensor* const> outs, cudaStream_t stream) {
    require(contiguous_bf16(in) && !outs.empty() && outs.size() <= kMaxOutputs, "split needs BF16 [R, T] and 1..8 outputs");
    SplitTargets targets{};
    targets.count    = static_cast<int>(outs.size());
    targets.begin[0] = 0;
    for (std::size_t i = 0; i < outs.size(); ++i) {
        require(contiguous_bf16(*outs[i]) && outs[i]->ne[1] == in.ne[1], "split outputs must be BF16 [r_i, T]");
        targets.data[i]      = static_cast<__nv_bfloat16*>(outs[i]->data);
        targets.begin[i + 1] = targets.begin[i] + outs[i]->ne[0];
    }
    for (std::size_t i = outs.size(); i < kMaxOutputs; ++i) { targets.begin[i + 1] = targets.begin[outs.size()]; }
    require(targets.begin[outs.size()] == in.ne[0], "split outputs must cover the input rows");
    const auto aligned = [](const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; };
    bool vector = in.ne[0] % 8 == 0 && aligned(in.data);
    for (std::size_t i = 0; i < outs.size(); ++i) {
        vector = vector && targets.begin[i + 1] % 8 == 0 && aligned(targets.data[i]);
    }
    const int columns = static_cast<int>(in.ne[1]);
    if (vector) {
        const int rows8 = in.ne[0] / 8;
        CUDA_CHECK(pdl::launch_consumer({dim3((rows8 + kThreads - 1) / kThreads, grid_rows(columns)), dim3(kThreads), 0, stream},
                                        split_vector_kernel, static_cast<const uint4*>(in.data), rows8, columns, targets));
    } else {
        split_kernel<<<dim3((in.ne[0] + kThreads - 1) / kThreads, grid_rows(columns)), kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(in.data), in.ne[0], columns, targets);
    }
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) { throw std::runtime_error(std::string("split_rows: ") + cudaGetErrorString(error)); }
}

void gather_columns(const Tensor& in, const Tensor& columns, Tensor& out, cudaStream_t stream) {
    require(contiguous_bf16(in) && contiguous_bf16(out) && columns.dtype == DType::I32 && columns.is_contiguous() &&
                out.ne[0] == in.ne[0] && columns.numel() == out.ne[1],
            "gather needs BF16 [R, T] in, BF16 [R, N] out and I32 [N] columns");
    gather_kernel<<<dim3((in.ne[0] + kThreads - 1) / kThreads, out.ne[1]), kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(in.data), in.ne[0], static_cast<const std::int32_t*>(columns.data),
        static_cast<__nv_bfloat16*>(out.data));
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) { throw std::runtime_error(std::string("gather_columns: ") + cudaGetErrorString(error)); }
}

void gather_listed_columns(const Tensor& in, std::span<const std::int32_t> columns, Tensor& out, cudaStream_t stream) {
    const auto plain = [](const Tensor& t) {
        return t.data != nullptr && (t.dtype == DType::BF16 || t.dtype == DType::FP32) && t.is_contiguous() &&
               t.ne[2] == 1 && t.ne[3] == 1;
    };
    const auto n = static_cast<std::int32_t>(columns.size());
    require(plain(in) && plain(out) && out.dtype == in.dtype && out.ne[0] == in.ne[0] && out.ne[1] == n && n >= 1 &&
                n <= kGatherListedColumns,
            "listed gather needs BF16 or FP32 [R, T] in, [R, N] out of its type and 1..32 columns");
    ListedColumns list{};
    for (std::int32_t i = 0; i < n; ++i) {
        require(columns[static_cast<std::size_t>(i)] >= 0 && columns[static_cast<std::size_t>(i)] < in.ne[1],
                "listed gather: a column outside the input");
        list.column[i] = columns[static_cast<std::size_t>(i)];
    }
    const std::size_t column_bytes = static_cast<std::size_t>(in.ne[0]) * dtype_size(in.dtype);
    const auto aligned = [](const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; };
    const dim3 block(kThreads);
    if (column_bytes % 16 == 0 && aligned(in.data) && aligned(out.data)) {
        const auto units = static_cast<std::int64_t>(column_bytes / 16);
        CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<unsigned>((units + kThreads - 1) / kThreads), static_cast<unsigned>(n)), block, 0, stream},
                                        gather_listed_kernel<uint4>, static_cast<const uint4*>(in.data), units, list,
                                        static_cast<uint4*>(out.data)));
    } else if (in.dtype == DType::FP32) {
        const auto units = static_cast<std::int64_t>(in.ne[0]);
        CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<unsigned>((units + kThreads - 1) / kThreads), static_cast<unsigned>(n)), block, 0, stream},
                                        gather_listed_kernel<float>, static_cast<const float*>(in.data), units, list,
                                        static_cast<float*>(out.data)));
    } else {
        const auto units = static_cast<std::int64_t>(in.ne[0]);
        CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<unsigned>((units + kThreads - 1) / kThreads), static_cast<unsigned>(n)), block, 0, stream},
                                        gather_listed_kernel<std::uint16_t>, static_cast<const std::uint16_t*>(in.data),
                                        units, list, static_cast<std::uint16_t*>(out.data)));
    }
}

} // namespace infernix::ops
