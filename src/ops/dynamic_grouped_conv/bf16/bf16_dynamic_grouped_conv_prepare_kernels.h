#pragma once
#include "core/weight.h"
#include "core/tensor.h"
#include <cuda_runtime.h>

namespace infernix::ops::detail {
struct DynamicConvPrepareRoute {
    int rows;
    int columns;
    int split_k;
    bool fused = false; // bf16_dynamic_grouped_conv_prepare_fused_launch instead of the three launches
};

// The R16 tiles' split of K (64-wide K tiles): 8, or 9 for H 2304 (Inkling 2 Mini's 36 tiles, which 8 does not divide).
constexpr int dynamic_conv_prepare_r16_split(int hidden) { return hidden == 2304 ? 9 : 8; }

void bf16_dynamic_grouped_conv_prepare_partial_launch(DynamicConvPrepareRoute route,
                                                      const Tensor& input, const Weight& weight,
                                                      float* partial, cudaStream_t stream);
void bf16_dynamic_grouped_conv_prepare_reduce_launch(DynamicConvPrepareRoute route,
                                                     const Tensor& base, const float* partial,
                                                     Tensor& prepared, Tensor& finish,
                                                     cudaStream_t stream);
// The whole prepare in one kernel (bf16_dynamic_grouped_conv_prepare_fused.cu): any call at the hidden widths it
// instantiates (chunks of whole rows on the grid's second dimension).
bool bf16_dynamic_grouped_conv_prepare_fused_hidden(int hidden);
// The fused kernel's grid for a W x B call: the columns a grid row takes, its CTAs (chunks x H / 64, or x H / 32 with
// four taps, one an SM) and whether they fit one wave of the device's SMs.
struct DynamicConvPrepareFusedGrid {
    int chunk;
    int ctas;
    bool one_wave;
};
DynamicConvPrepareFusedGrid bf16_dynamic_grouped_conv_prepare_fused_grid(int hidden, int width, int batch, int taps = 2);
void bf16_dynamic_grouped_conv_prepare_fused_launch(const Tensor& residual, const Tensor& norm, float eps,
                                                    const Tensor& base, const Weight& weight, Tensor& prepared,
                                                    Tensor& finish, cudaStream_t stream);
} // namespace infernix::ops::detail
