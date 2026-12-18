// infernix::ops - rmsnorm wrapper: public api validation and launcher dispatch.
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/gated_rmsnorm.h"

#include "ops/launcher/rmsnorm.h" // detail::rmsnorm_launch

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

std::int64_t numel_allow_zero(const Tensor& t, const char* label) {
    bool has_zero = false;
    for (int d = 0; d < 4; ++d) {
        if (t.ne[d] < 0) {
            throw std::invalid_argument(std::string("rmsnorm: ") + label +
                                        " dimensions must be nonnegative");
        }
        if (t.ne[d] == 0) { has_zero = true; }
    }
    if (has_zero) { return 0; }

    std::int64_t total = 1;
    for (int d = 0; d < 4; ++d) {
        if (total > std::numeric_limits<std::int64_t>::max() / t.ne[d]) {
            throw std::overflow_error("rmsnorm: tensor size overflows int64");
        }
        total *= t.ne[d];
    }
    return total;
}

void require_same_shape(const Tensor& a, const Tensor& b, const char* b_label) {
    for (int d = 0; d < 4; ++d) {
        if (a.ne[d] != b.ne[d]) {
            throw std::invalid_argument(std::string("rmsnorm: x/") + b_label +
                                        " shapes must match");
        }
    }
}

} // namespace

namespace {

void rmsnorm_impl(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                  const Tensor* z, bool sigmoid_gate, Tensor& out, std::int32_t multiprocessor_count,
                  cudaStream_t stream) {
    if (x.dtype != DType::BF16 || weight.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        (z != nullptr && z->dtype != DType::BF16)) {
        throw std::invalid_argument("rmsnorm: x/weight/z/out must be BF16");
    }
    if (!(eps > 0.0f) || !std::isfinite(eps)) {
        throw std::invalid_argument("rmsnorm: eps must be positive and finite");
    }

    const std::int64_t n = numel_allow_zero(x, "x");
    (void)numel_allow_zero(out, "out");
    (void)numel_allow_zero(weight, "weight");
    require_same_shape(x, out, "out");
    if (z != nullptr) {
        (void)numel_allow_zero(*z, "z");
        require_same_shape(x, *z, "z");
    }
    if (weight.ne[0] != x.ne[0] || weight.ne[1] != 1 || weight.ne[2] != 1 || weight.ne[3] != 1) {
        throw std::invalid_argument("rmsnorm: weight must be 1-D with ne[0] == x.ne[0]");
    }
    if (n == 0) { return; }
    const std::int64_t rows = n / x.ne[0];
    if (rows > std::numeric_limits<int>::max()) {
        throw std::overflow_error("rmsnorm: row count exceeds CUDA grid limit");
    }

    if (!x.is_contiguous() || !weight.is_contiguous() || !out.is_contiguous() ||
        (z != nullptr && !z->is_contiguous())) {
        throw std::invalid_argument("rmsnorm: x/weight/z/out must be contiguous");
    }
    if (x.data == nullptr || weight.data == nullptr || out.data == nullptr ||
        (z != nullptr && z->data == nullptr)) {
        throw std::invalid_argument("rmsnorm: x/weight/z/out data must be non-null");
    }

    detail::rmsnorm_launch(x, weight, eps, unit_offset, z, sigmoid_gate, out, multiprocessor_count, stream);
}

} // namespace

void rmsnorm(const Tensor& x, const Tensor& weight, float eps, bool unit_offset, Tensor& out,
             cudaStream_t stream) {
    rmsnorm_impl(x, weight, eps, unit_offset, nullptr, false, out, 0, stream);
}

void gated_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& z, float eps, Tensor& out,
                   DeviceExecutionView execution) {
    gated_rmsnorm(x, weight, z, RmsGate::Silu, eps, out, execution);
}

void gated_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& z, RmsGate gate, float eps,
                   Tensor& out, DeviceExecutionView execution) {
    if (execution.multiprocessor_count <= 0) {
        throw std::invalid_argument("gated_rmsnorm: positive multiprocessor count required");
    }
    rmsnorm_impl(x, weight, eps, false, &z, gate == RmsGate::Sigmoid, out, execution.multiprocessor_count,
                 execution.stream);
}

void gated_rmsnorm_gate_first(const Tensor& x, const Tensor& weight, const Tensor& z, float eps, Tensor& out,
                              DeviceExecutionView execution) {
    const auto refuse = [](const char* what) {
        throw std::invalid_argument(std::string("gated_rmsnorm_gate_first: ") + what);
    };
    const Tensor* const operands[] = {&x, &weight, &z, &out};
    for (const Tensor* t : operands) {
        if (t->dtype != DType::BF16 || !t->is_contiguous() || t->data == nullptr ||
            reinterpret_cast<std::uintptr_t>(t->data) % 4 != 0) {
            refuse("x, weight, z and out must be contiguous, non-null, four-byte aligned BF16");
        }
    }
    if (x.ne[0] != 64) { refuse("rows of 64 elements are registered"); }
    require_same_shape(x, z, "z");
    require_same_shape(x, out, "out");
    if (weight.ne[0] != 64 || weight.ne[1] <= 0 || weight.ne[2] != 1 || weight.ne[3] != 1) {
        refuse("weight must be [64,P]");
    }
    if (!(eps > 0.0f) || !std::isfinite(eps)) { refuse("eps must be positive and finite"); }
    const std::int64_t rows = numel_allow_zero(x, "x") / 64;
    if (rows == 0) { return; }
    if (rows % weight.ne[1] != 0) { refuse("the row count must be a multiple of the weight's rows"); }
    if (rows > std::numeric_limits<int>::max()) { refuse("the row count exceeds the grid"); }
    const auto overlap = [](const Tensor& a, const Tensor& b) {
        const auto* a0 = static_cast<const char*>(a.data);
        const auto* b0 = static_cast<const char*>(b.data);
        return a0 < b0 + b.bytes() && b0 < a0 + a.bytes();
    };
    if (overlap(out, x) || overlap(out, z) || overlap(out, weight)) { refuse("out must not overlap an input"); }
    detail::rmsnorm_gate_first_launch(x, weight, z, eps, out, execution.stream);
}

} // namespace infernix::ops
