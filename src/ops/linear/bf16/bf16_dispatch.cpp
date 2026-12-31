#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/bf16/bf16_shapes.h"
#include <algorithm>
#include <array>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {
struct ShapeEntry {
    std::int32_t n, k;
    Bf16Launch (*select)(std::int32_t);
};

constexpr std::array kShapes{
    ShapeEntry{14336, 5120, select_bf16_n14336_k5120},
    ShapeEntry{5120, 6144, select_bf16_n5120_k6144},
    ShapeEntry{48, 2560, select_bf16_n48_k2560},
    ShapeEntry{96, 2560, select_bf16_n96_k2560},
    ShapeEntry{96, 3072, select_bf16_n96_k3072},
    ShapeEntry{18432, 3072, select_bf16_n18432_k3072},
    ShapeEntry{3072, 1536, select_bf16_n3072_k1536},
    ShapeEntry{768, 3072, select_bf16_n768_k3072},
    ShapeEntry{3072, 768, select_bf16_n3072_k768},
    ShapeEntry{1664, 2560, select_bf16_n1664_k2560},
    ShapeEntry{324, 10240, select_bf16_n324_k10240},
    ShapeEntry{320, 10240, select_bf16_n320_k10240},
    ShapeEntry{10240, 320, select_bf16_n10240_k320},
    ShapeEntry{12800, 2560, select_bf16_n12800_k2560},
    ShapeEntry{248320, 2560, select_bf16_n248320_k2560},
    ShapeEntry{13952, 2560, select_bf16_n13952_k2560},
    ShapeEntry{2560, 6144, select_bf16_n2560_k6144},
    ShapeEntry{2560, 2560, select_bf16_n2560_k2560},
    ShapeEntry{16384, 2560, select_bf16_n16384_k2560},
    ShapeEntry{1280, 2560, select_bf16_n1280_k2560},
    ShapeEntry{2560, 640, select_bf16_n2560_k640},
    ShapeEntry{1152, 1536, select_bf16_n1152_k1536},
    ShapeEntry{3456, 1152, select_bf16_n3456_k1152},
    ShapeEntry{1152, 1152, select_bf16_n1152_k1152},
    ShapeEntry{4304, 1152, select_bf16_n4304_k1152},
    ShapeEntry{1152, 4304, select_bf16_n1152_k4304},
    ShapeEntry{4608, 4608, select_bf16_n4608_k4608},
    ShapeEntry{2560, 4608, select_bf16_n2560_k4608},
    ShapeEntry{256, 5120, select_bf16_n256_k5120},
    ShapeEntry{256, 6656, select_bf16_n256_k6656},
    ShapeEntry{5120, 4608, select_bf16_n5120_k4608},
    ShapeEntry{1024, 5120, select_bf16_n1024_k5120},
    ShapeEntry{1536, 1024, select_bf16_n1536_k1024},
    ShapeEntry{5120, 512, select_bf16_n5120_k512},
    // Qwen4-35B-A3B's Dense8 BF16 projections: the QSA parent and the GDN control.
    ShapeEntry{9856, 2048, select_bf16_n9856_k2048},
    // Its per-layer embedding's key and value rows.
    ShapeEntry{10240, 2048, select_bf16_n10240_k2048},
    ShapeEntry{64, 2048, select_bf16_n64_k2048},
    // The bit-exact artifact's other BF16 projections.
    ShapeEntry{12288, 2048, select_bf16_n12288_k2048},
    ShapeEntry{2048, 4096, select_bf16_n2048_k4096},
    ShapeEntry{1024, 2048, select_bf16_n1024_k2048},
    ShapeEntry{2048, 512, select_bf16_n2048_k512},
    // The bit-exact artifact's hyper-connection mixers (bf16_p12 at load, decoded per call by
    // ops::hyper_connection_mix): down and injection rows [260, 8192], the final mixer's down [256, 8192], the up
    // [8192, 256].
    ShapeEntry{260, 8192, select_bf16_n260_k8192},
    ShapeEntry{256, 8192, select_bf16_n256_k8192},
    ShapeEntry{8192, 256, select_bf16_n8192_k256},
};
} // namespace

bool bf16_shape_registered(std::int32_t n, std::int32_t k) noexcept {
    return std::ranges::any_of(kShapes, [&](const ShapeEntry& entry) { return entry.n == n && entry.k == k; });
}

Bf16Launch select_bf16_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t) {
    if (t <= 0) throw std::invalid_argument("bf16 linear: T must be positive");
    for (const auto& entry : kShapes) {
        if (entry.n == n && entry.k == k) return entry.select(t);
    }
    // Shapes without a specialised kernel (for example a full-precision vocab head) fall back to the
    // general runtime-shape GEMM.
    return select_bf16_general_launch(t);
}

Bf16Launch select_bf16_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    if (!valid_linear_policy(policy) || column_invariant(policy))
        throw std::invalid_argument("bf16 linear: unsupported policy");
    return select_bf16_a16_launch(n, k, t);
}

bool bf16_column_invariant_route(std::int32_t n, std::int32_t k) noexcept {
    // Nano's prompt schedules replace the skinny GEMV at one column too. The GEMV stays their invariant route.
    const bool nano = (k == 3072 && (n == 96 || n == 768 || n == 18432)) || (n == 3072 && (k == 768 || k == 1536));
    return nano || (n > 0 && k > 0 && select_bf16_a16_launch(n, k, 1) == select_bf16_general_launch(1));
}

void bf16_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                   cudaStream_t stream) {
    // FP32 output (a vocabulary head's logits): the runtime-shape fallback, the one route writing FP32.
    if (out.dtype == DType::FP32 && !column_invariant(policy)) {
        if (!valid_linear_policy(policy))
            throw std::invalid_argument("bf16 linear: unsupported policy");
        select_bf16_general_launch(x.ne[1])(x, weight, out, stream);
        return;
    }
    if (column_invariant(policy)) {
        if (!bf16_column_invariant_route(weight.n, weight.k))
            throw std::invalid_argument("bf16 linear: the problem has no column-invariant route");
        bf16_column_invariant_launch()(x, weight, out, stream);
        return;
    }
    select_bf16_launch(weight.n, weight.k, x.ne[1], policy)(x, weight, out, stream);
}
} // namespace infernix::ops::detail
