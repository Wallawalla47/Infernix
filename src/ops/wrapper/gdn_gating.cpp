// infernix::ops - gdn_gating wrapper: public api validation and launcher dispatch.
#include "infernix/ops/gdn_gating.h"

#include "ops/launcher/gdn_gating.h" // detail::gdn_gating_launch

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
            throw std::invalid_argument(std::string("gdn_gating: ") + label +
                                        " dimensions must be nonnegative");
        }
        if (t.ne[d] == 0) { has_zero = true; }
    }
    if (has_zero) { return 0; }

    std::int64_t total = 1;
    for (int d = 0; d < 4; ++d) {
        if (total > std::numeric_limits<std::int64_t>::max() / t.ne[d]) {
            throw std::overflow_error("gdn_gating: tensor size overflows int64");
        }
        total *= t.ne[d];
    }
    return total;
}

// The registered value-head counts: Qwen3.8-Flash-Next's 48 and Qwen4-35B-A3B's 32.
bool registered_heads(std::int32_t heads) { return heads == 48 || heads == 32; }

void require_gate_shape(const Tensor& t, const char* label) {
    if (!registered_heads(t.ne[0]) || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument(std::string("gdn_gating: ") + label +
                                    " must have shape [heads,T] with 48 or 32 heads");
    }
}

void require_heads_vector(const Tensor& t, std::int32_t heads, const char* label) {
    if (t.ne[0] != heads || t.ne[1] != 1 || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument(std::string("gdn_gating: ") + label + " must have shape [heads]");
    }
}

void require_same_gate_shape(const Tensor& ref, const Tensor& t, const char* label) {
    for (int d = 0; d < 4; ++d) {
        if (ref.ne[d] != t.ne[d]) {
            throw std::invalid_argument(std::string("gdn_gating: ") + label +
                                        " shape must match a");
        }
    }
}

void gdn_gating_checked(const Tensor& a, const Tensor& b, const Tensor& A_log, const Tensor& dt_bias,
                        Tensor& g, Tensor& beta, bool a_direct, cudaStream_t stream) {
    if (a.dtype != DType::BF16 || b.dtype != DType::BF16) {
        throw std::invalid_argument("gdn_gating: a/b must be BF16");
    }
    if (A_log.dtype != DType::FP32 || dt_bias.dtype != DType::FP32) {
        throw std::invalid_argument("gdn_gating: A_log/dt_bias must be FP32");
    }
    if (g.dtype != DType::FP32 || beta.dtype != DType::FP32) {
        throw std::invalid_argument("gdn_gating: g/beta must be FP32");
    }

    const std::int64_t n = numel_allow_zero(a, "a");
    (void)numel_allow_zero(b, "b");
    (void)numel_allow_zero(A_log, "A_log");
    (void)numel_allow_zero(dt_bias, "dt_bias");
    (void)numel_allow_zero(g, "g");
    (void)numel_allow_zero(beta, "beta");

    require_gate_shape(a, "a");
    require_gate_shape(b, "b");
    require_gate_shape(g, "g");
    require_gate_shape(beta, "beta");
    require_heads_vector(A_log, a.ne[0], "A_log");
    require_heads_vector(dt_bias, a.ne[0], "dt_bias");
    require_same_gate_shape(a, b, "b");
    require_same_gate_shape(a, g, "g");
    require_same_gate_shape(a, beta, "beta");
    if (n == 0) { return; }

    // a and b: each column's heads contiguous, columns at any element-aligned stride that does
    // not overlap the next column (a row slice of a wider projection qualifies).
    const auto columns_contiguous = [](const Tensor& t) {
        constexpr std::int64_t element = 2;
        return t.nb[0] == element &&
               (t.ne[1] == 1 || (t.nb[1] >= t.ne[0] * element && t.nb[1] % element == 0));
    };
    if (!columns_contiguous(a) || !columns_contiguous(b) || !A_log.is_contiguous() ||
        !dt_bias.is_contiguous() || !g.is_contiguous() || !beta.is_contiguous()) {
        throw std::invalid_argument(
            "gdn_gating: a/b columns and every other tensor must be contiguous");
    }
    if (a.data == nullptr || b.data == nullptr || A_log.data == nullptr ||
        dt_bias.data == nullptr || g.data == nullptr || beta.data == nullptr) {
        throw std::invalid_argument("gdn_gating: all tensor data pointers must be non-null");
    }

    detail::gdn_gating_launch(a, b, A_log, dt_bias, g, beta, a_direct, stream);
}

} // namespace

void gdn_gating(const Tensor& a, const Tensor& b, const Tensor& A_log, const Tensor& dt_bias,
                Tensor& g, Tensor& beta, cudaStream_t stream) {
    gdn_gating_checked(a, b, A_log, dt_bias, g, beta, false, stream);
}

void gdn_gating_direct(const Tensor& a, const Tensor& b, const Tensor& A, const Tensor& dt_bias,
                       Tensor& g, Tensor& beta, cudaStream_t stream) {
    gdn_gating_checked(a, b, A, dt_bias, g, beta, true, stream);
}

} // namespace infernix::ops
