// offloaded_sparse_moe's passes built on the GGUF tiles and 8-bit slices (passes.h): GGUF banks (ggml_expert.cuh,
// ggml_expert_a8.cuh), the 8-bit NVFP4 route on the same slices (nvfp4_expert_a8.cuh) and block-FP8 banks on the
// same tiles and x encoding (fp8_expert.cuh with fp8_expert_a8.cuh).

#include "ops/offloaded_sparse_moe/cuda/pass_common.cuh"

namespace infernix::ops::moe_tile {

#include "ops/offloaded_sparse_moe/cuda/ggml_expert.cuh"
#include "ops/offloaded_sparse_moe/cuda/ggml_expert_a8.cuh"
#include "ops/offloaded_sparse_moe/cuda/nvfp4_expert_a8.cuh"
#include "ops/offloaded_sparse_moe/cuda/fp8_expert.cuh"

} // namespace infernix::ops::moe_tile
