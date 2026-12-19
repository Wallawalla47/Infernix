#include "infernix/ops/cast.h"

#include "ops/launcher/cast.h"

#include <stdexcept>

namespace infernix::ops {

void cast_fp32_to_bf16(const Tensor& source, Tensor& destination, cudaStream_t stream) {
    if (source.dtype != DType::FP32 || destination.dtype != DType::BF16) {
        throw std::invalid_argument("cast_fp32_to_bf16: source must be FP32 and destination BF16");
    }
    for (int dim = 0; dim < 4; ++dim) {
        if (source.ne[dim] != destination.ne[dim]) {
            throw std::invalid_argument("cast_fp32_to_bf16: shapes must match");
        }
    }
    if (!source.is_contiguous() || !destination.is_contiguous() || source.data == nullptr ||
        destination.data == nullptr) {
        throw std::invalid_argument("cast_fp32_to_bf16: tensors must be contiguous and non-null");
    }
    if (source.data == destination.data) {
        throw std::invalid_argument("cast_fp32_to_bf16: source and destination must not alias");
    }
    detail::cast_fp32_to_bf16_launch(source, destination, stream);
}

void cast_bf16_to_fp32(const Tensor& source, Tensor& destination, cudaStream_t stream) {
    if (source.dtype != DType::BF16 || destination.dtype != DType::FP32 ||
        !source.is_contiguous() || !destination.is_contiguous() ||
        !source.data || !destination.data || source.data == destination.data) {
        throw std::invalid_argument("cast_bf16_to_fp32 requires distinct contiguous BF16 and FP32 tensors");
    }
    for (int i = 0; i < 4; ++i) {
        if (source.ne[i] != destination.ne[i]) { throw std::invalid_argument("cast_bf16_to_fp32: shapes must match"); }
    }
    detail::cast_bf16_to_fp32_launch(source, destination, stream);
}

void round_bf16_in_place(Tensor& values, cudaStream_t stream) {
    if (!values.data || !values.is_contiguous() || values.dtype != DType::FP32) {
        throw std::invalid_argument("round_bf16_in_place needs contiguous FP32 values");
    }
    detail::round_bf16_in_place_launch(values, stream);
}

} // namespace infernix::ops
