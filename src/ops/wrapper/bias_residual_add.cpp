// infernix::ops - bias_residual_add wrapper: implements the public api, validates parameters, and
// dispatches to the launcher. Host-compiled; never includes the kernel header.
#include "infernix/ops/bias_residual_add.h"

#include "ops/launcher/bias_residual_add.h"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace infernix::ops {
namespace {

// Every dimension is checked before a zero one makes the count 0: a negative dimension after a zero one is refused.
std::int64_t checked_numel(const Tensor& t) {
    bool zero      = false;
    std::int64_t n = 1;
    for (int i = 0; i < 4; ++i) {
        if (t.ne[i] < 0) { throw std::invalid_argument("bias_residual_add: negative dimension"); }
        if (t.ne[i] == 0) {
            zero = true;
            continue;
        }
        if (n > std::numeric_limits<std::int64_t>::max() / t.ne[i]) {
            throw std::overflow_error("bias_residual_add: tensor size overflows int64");
        }
        n *= t.ne[i];
    }
    return zero ? 0 : n;
}

} // namespace

void bias_residual_add(const Tensor& y, const Tensor& bias, Tensor& x, cudaStream_t stream) {
    if (y.dtype != DType::BF16 || bias.dtype != DType::BF16 || x.dtype != DType::BF16) {
        throw std::invalid_argument("bias_residual_add: y/bias/x must be BF16");
    }
    const std::int64_t n = checked_numel(x);
    (void)checked_numel(y);
    (void)checked_numel(bias);
    for (int d = 0; d < 4; ++d) {
        if (y.ne[d] != x.ne[d]) {
            throw std::invalid_argument("bias_residual_add: y/x shapes must match");
        }
    }
    if (bias.ne[0] != x.ne[0] || bias.ne[1] != 1 || bias.ne[2] != 1 || bias.ne[3] != 1) {
        throw std::invalid_argument("bias_residual_add: bias must have shape [x.ne[0]]");
    }
    if (n == 0) { return; }
    if (!y.is_contiguous() || !bias.is_contiguous() || !x.is_contiguous()) {
        throw std::invalid_argument("bias_residual_add: y/bias/x must be contiguous");
    }
    if (y.data == nullptr || bias.data == nullptr || x.data == nullptr) {
        throw std::invalid_argument("bias_residual_add: y/bias/x data must be non-null");
    }
    detail::bias_residual_add_launch(y, bias, x, stream);
}

} // namespace infernix::ops
