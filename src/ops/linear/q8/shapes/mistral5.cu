#include "ops/linear/q8/q8_shapes.h"
#include "ops/linear/q8/q8_sliced_k_launch.cuh"

namespace infernix::ops::detail {
namespace {
// Mistral 5 Nano's checkpoint-scaled dense projections as Q8 (design §9.9): the sparse-MQA parent and output, the
// indexer query, the shared experts and the dense FFN. Column-invariant at every width: all tiles split K among four
// warps and add their FP32 partials in order, so a column's bits depend on K alone.
template <int K, int T, int RowTiles, int PerSm>
using Tile = Q8A16SlicedKMmaSchedule<T, 4, 2, PerSm, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                                     Q8ActivationStage::ActiveOnly, K, T, false, RowTiles>;

template <int K>
void launch_tiles(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const auto operands = q8_linear_operands(x, weight);
    const LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]};
    const LinearIdentityEpilogue epilogue{};
    const int tokens = operands.tokens;
    if (tokens <= 8) { return launch_q8_a16_sliced_k_mma<Tile<K, 8, 1, 2>>(operands, output, epilogue, stream); }
    if (tokens <= 16) { return launch_q8_a16_sliced_k_mma<Tile<K, 16, 1, 2>>(operands, output, epilogue, stream); }
    if (tokens <= 32) { return launch_q8_a16_sliced_k_mma<Tile<K, 32, 1, 2>>(operands, output, epilogue, stream); }
    // 32 rows share one tile's 64 staged columns.
    launch_q8_a16_sliced_k_mma<Tile<K, 64, 2, 1>>(operands, output, epilogue, stream);
}
} // namespace

Q8Launch select_q8_mistral5_invariant(std::int32_t n, std::int32_t k) noexcept {
    if (k == 3072 && (n == 4608 || n == 4096 || n == 512 || n == 12288)) { return launch_tiles<3072>; }
    if (k == 4096 && n == 3072) { return launch_tiles<4096>; }
    if (k == 12288 && n == 3072) { return launch_tiles<12288>; }
    return nullptr;
}

} // namespace infernix::ops::detail
