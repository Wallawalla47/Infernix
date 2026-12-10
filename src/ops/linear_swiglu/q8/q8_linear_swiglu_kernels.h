#pragma once

#include "core/weight.h"
#include "core/tensor.h"
#include "infernix/ops/lora.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops::detail {

// The Qwen4 shared experts' gate/up parents: Qwen3.8-Flash-Next's [1280, 2560] and Qwen4-35B-A3B's [1024, 2048].
[[nodiscard]] inline bool q8_linear_swiglu_stream_pair_shape(std::int32_t gate_up_rows, std::int32_t input_rows) noexcept {
    return (gate_up_rows == 1280 && input_rows == 2560) || (gate_up_rows == 1024 && input_rows == 2048);
}

// The Qwen4 shared experts' register-streamed pair route (any T; a column's bits do not depend on T), with the
// canonical term on the gate and up rows when `lora` is given.
void q8_linear_swiglu_stream_pair_launch(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                                         const LoraAddend* lora = nullptr);
void q8_linear_swiglu_decode_pair_r16_launch(const Tensor& x, const Weight& w, Tensor& out,
                                             cudaStream_t stream);
void q8_linear_swiglu_splitk_exact_t_launch(const Tensor& x, const Weight& w, Tensor& out,
                                            cudaStream_t stream);
void q8_linear_swiglu_mma_r32_c64_launch(const Tensor& x, const Weight& w, Tensor& out,
                                         cudaStream_t stream);
void q8_linear_swiglu_mma_r32_c32_launch(const Tensor& x, const Weight& w, Tensor& out,
                                         cudaStream_t stream);
void q8_linear_swiglu_mma_r32_c48_launch(const Tensor& x, const Weight& w, Tensor& out,
                                         cudaStream_t stream);
void q8_linear_swiglu_mma_r32_c80_launch(const Tensor& x, const Weight& w, Tensor& out,
                                         cudaStream_t stream);
void q8_linear_swiglu_mma_r32_c96_launch(const Tensor& x, const Weight& w, Tensor& out,
                                         cudaStream_t stream);
void q8_linear_swiglu_mma_r32_c128_launch(const Tensor& x, const Weight& w, Tensor& out,
                                          cudaStream_t stream);
void q8_linear_swiglu_mma_r64_c64_launch(const Tensor& x, const Weight& w, Tensor& out,
                                         cudaStream_t stream);
void q8_linear_swiglu_mma_r64_c96_launch(const Tensor& x, const Weight& w, Tensor& out,
                                         cudaStream_t stream);
void q8_linear_swiglu_mma_r64_c128_launch(const Tensor& x, const Weight& w, Tensor& out,
                                          cudaStream_t stream);
void q8_linear_swiglu_mma_r128_c64_launch(const Tensor& x, const Weight& w, Tensor& out,
                                          cudaStream_t stream);
void q8_linear_swiglu_mma_r128_c80_launch(const Tensor& x, const Weight& w, Tensor& out,
                                          cudaStream_t stream);
void q8_dflash2_linear_swiglu_small_t_launch(const Tensor& x, const Weight& w, Tensor& out,
                                             cudaStream_t stream);

void q8_dflash2_linear_swiglu_mma_r32_c64_k128_launch(const Tensor&, const Weight&, Tensor&,
                                                      cudaStream_t);

void q8_dflash2_linear_swiglu_mma_r64_c64_k128_launch(const Tensor&, const Weight&, Tensor&,
                                                      cudaStream_t);

void q8_dflash2_linear_swiglu_mma_r64_c80_k128_launch(const Tensor&, const Weight&, Tensor&,
                                                      cudaStream_t);

void q8_dflash2_linear_swiglu_mma_r64_c96_k128_launch(const Tensor&, const Weight&, Tensor&,
                                                      cudaStream_t);

} // namespace infernix::ops::detail
