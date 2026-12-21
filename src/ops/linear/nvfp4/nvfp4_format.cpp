#include "core/weight.h"
#include "ops/linear/nvfp4/nvfp4_format.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::ops::detail {
namespace {

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

std::uint64_t checked_mul(std::uint64_t left, std::uint64_t right, const char* operation) {
    if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
        throw std::overflow_error(std::string(operation) + ": NVFP4 geometry overflows");
    }
    return left * right;
}

std::uint64_t checked_add(std::uint64_t left, std::uint64_t right, const char* operation) {
    if (right > std::numeric_limits<std::uint64_t>::max() - left) {
        throw std::overflow_error(std::string(operation) + ": NVFP4 geometry overflows");
    }
    return left + right;
}

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment, const char* operation) {
    return checked_mul(checked_add(value, alignment - 1, operation) / alignment, alignment,
                       operation);
}

} // namespace

Nvfp4WeightGeometry validate_nvfp4_weight(const Weight& weight, const char* operation) {
    if (weight.n <= 0 || weight.k <= 0 || (weight.n % 128) != 0 || (weight.k % 64) != 0) {
        throw std::invalid_argument(std::string(operation) + ": NVFP4 requires N%128=0 and K%64=0");
    }

    const std::uint64_t elements = checked_mul(static_cast<std::uint64_t>(weight.n),
                                               static_cast<std::uint64_t>(weight.k), operation);
    Nvfp4WeightGeometry geometry{};
    geometry.code_plane_bytes   = elements / 2;
    geometry.scale_plane_offset = align_up(geometry.code_plane_bytes, 256, operation);
    geometry.scale_plane_bytes  = elements / 16;
    geometry.required_payload_bytes =
        checked_add(checked_add(geometry.scale_plane_offset, geometry.scale_plane_bytes, operation),
                    sizeof(float), operation);

    if (weight.qtype != QType::NVFP4 || weight.layout != QuantLayout::BlockScaleK16M128x4 ||
        weight.scale_dtype != DType::FP8_E4M3FN || weight.group_size != 16 || weight.group != 16 ||
        weight.ndim != 2 || weight.shape[0] != weight.n || weight.shape[1] != weight.k ||
        weight.padded_shape[0] != weight.n || weight.padded_shape[1] != weight.k ||
        weight.payload == nullptr || weight.qdata == nullptr || weight.scales == nullptr ||
        weight.qhigh != nullptr || weight.high_plane_bytes != 0 ||
        weight.payload_bytes < geometry.required_payload_bytes || !valid_nvfp4_coefficient(weight) ||
        !std::isfinite(weight.input_scale_divisor) || weight.input_scale_divisor <= 0.0F ||
        !aligned_to(weight.qdata, 16) || !aligned_to(weight.scales, 16)) {
        throw std::invalid_argument(std::string(operation) + ": invalid NVFP4 weight");
    }

    const auto base = reinterpret_cast<std::uintptr_t>(weight.payload);
    const auto codes = reinterpret_cast<std::uintptr_t>(weight.qdata);
    const auto scales = reinterpret_cast<std::uintptr_t>(weight.scales);
    if (codes == base && scales >= base && scales - base == geometry.scale_plane_offset) { return geometry; }

    // A row view retains its full parent's payload and coefficient.
    // Every 128 x K code tile already ends on a 256-byte boundary.
    // Recover the parent rows from its exact payload length and require
    // that both planes name the same complete run of 128-row tiles.
    const std::uint64_t code_row = weight.k / 2, scale_row = weight.k / 16;
    const auto body = weight.payload_bytes - sizeof(float);
    const auto rows = body / (code_row + scale_row);
    const auto offset = codes - base;
    const auto first = offset / code_row;
    if (codes < base || scales < base || body % (code_row + scale_row) || rows % 128 ||
        offset % (128 * code_row) || first > rows || rows - first < static_cast<std::uint64_t>(weight.n) ||
        scales - base != rows * code_row + first * scale_row) {
        throw std::invalid_argument(std::string(operation) + ": invalid NVFP4 plane geometry");
    }
    geometry.scale_plane_offset = scales - base;
    geometry.required_payload_bytes = weight.payload_bytes;
    return geometry;
}

} // namespace infernix::ops::detail
