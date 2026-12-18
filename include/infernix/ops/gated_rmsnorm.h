#pragma once

#include "core/device.h"
#include "core/tensor.h"

#include <cstdint>

namespace infernix::ops {

/**
 * Applies RMS normalization over ne[0] and an elementwise SiLU gate. For each logical row r:
 *
 *   inv_r    = 1 / sqrt((1/D) * sum_d x[d,r]^2 + eps)
 *   ideal[d,r] = x[d,r] * inv_r * weight[d] * SiLU(z[d,r]).
 *
 * `x`, `z`, and `out` are same-shaped contiguous BF16 tensors, `weight` is contiguous BF16 [D],
 * and eps is positive and finite. This form does not apply a unit offset to weight. Inputs and
 * output must not overlap. The oracle evaluates `ideal` naively in FP64 from the represented
 * inputs. The BF16 output is promoted and compared directly with that result; output storage
 * rounding belongs to the Op's numerical criterion, not the oracle. Kernel reduction, staging,
 * and accumulator precision are implementation choices. There is no workspace or persistent state
 * side effect. `execution` supplies the stream and the selected device's positive physical SM
 * count for launch selection.
 */
void gated_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& z, float eps, Tensor& out,
                   DeviceExecutionView execution);

enum class RmsGate : std::uint8_t { Silu, Sigmoid };

/**
 * The same normalization with a selectable gate: ideal[d,r] = x[d,r] * inv_r * weight[d] *
 * G(z[d,r]), where G is SiLU or the logistic sigmoid. Every other requirement and the numerical
 * criterion are those of the SiLU form above.
 */
void gated_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& z, RmsGate gate, float eps,
                   Tensor& out, DeviceExecutionView execution);

/**
 * Gate, then group RMS normalization (RMSNormGated with norm_before_gate false: Mistral 5's GDP output norm, design
 * §9.3). For each row r of D elements, with p = r mod P selecting the row's weights:
 *
 *   u[d,r]     = x[d,r] * SiLU(z[d,r])
 *   inv_r      = 1 / sqrt((1/D) * sum_d u[d,r]^2 + eps)
 *   ideal[d,r] = u[d,r] * inv_r * weight[d,p].
 *
 * `x`, `z` and `out` are same-shaped contiguous BF16 tensors of D-element rows (R rows in all), `weight` contiguous
 * BF16 [D,P] with R a multiple of P: the GDP's rows are (head, token) pairs, [64,24,T], and P its 24 heads, each with
 * its own weights. D = 64 is registered. u is not rounded before the output (the reference's FP32 product, one
 * rounding at the output). Pointers are four-byte aligned; inputs and output do not overlap. The oracle and the
 * numerical criterion are those of the forms above.
 */
void gated_rmsnorm_gate_first(const Tensor& x, const Tensor& weight, const Tensor& z, float eps, Tensor& out,
                              DeviceExecutionView execution);

} // namespace infernix::ops
