// Implements: include/infernix/ops/logits_validity.h
// One CTA per column: each thread scans a stride of the column's valid rows for a NaN or +infinity and for a finite
// value; the CTA's votes decide the column, and an invalid column stores 1 to the flag (only ever 1, so concurrent
// stores need no atomics).
#include "infernix/ops/logits_validity.h"

#include "core/device.h" // CUDA_CHECK

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace infernix::ops {
namespace {

constexpr int kValidityBlock = 256;

__global__ void flag_invalid_logit_columns_kernel(const float* logits, std::int32_t physical_rows,
                                                  std::int32_t valid_rows, std::int32_t* invalid) {
    const float* column = logits + static_cast<std::int64_t>(blockIdx.x) * physical_rows;
    int bad = 0, finite = 0;
    for (std::int32_t row = static_cast<std::int32_t>(threadIdx.x); row < valid_rows; row += kValidityBlock) {
        const float value = column[row];
        bad    = bad | ((isnan(value) || value == INFINITY) ? 1 : 0);
        finite = finite | (isfinite(value) ? 1 : 0);
    }
    const int any_bad    = __syncthreads_or(bad);
    const int any_finite = __syncthreads_or(finite);
    if (threadIdx.x == 0 && (any_bad != 0 || any_finite == 0)) { *invalid = 1; }
}

} // namespace

void flag_invalid_logit_columns(const Tensor& logits, std::int32_t valid_rows, std::int32_t* invalid,
                                cudaStream_t stream) {
    if (logits.dtype != DType::FP32) { throw std::invalid_argument("flag_invalid_logit_columns: logits must be FP32"); }
    if (logits.ne[2] != 1 || logits.ne[3] != 1 || logits.ne[0] <= 0 || logits.ne[1] < 0 || !logits.is_contiguous() ||
        (logits.ne[1] > 0 && logits.data == nullptr)) {
        throw std::invalid_argument("flag_invalid_logit_columns: logits must be a contiguous FP32 [physical_rows,T]");
    }
    if (valid_rows < 1 || valid_rows > logits.ne[0]) {
        throw std::invalid_argument("flag_invalid_logit_columns: valid_rows must be in [1, physical_rows]");
    }
    if (invalid == nullptr) { throw std::invalid_argument("flag_invalid_logit_columns: invalid is null"); }
    if (logits.ne[1] == 0) { return; }
    flag_invalid_logit_columns_kernel<<<static_cast<unsigned int>(logits.ne[1]), kValidityBlock, 0, stream>>>(
        static_cast<const float*>(logits.data), logits.ne[0], valid_rows, invalid);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops
