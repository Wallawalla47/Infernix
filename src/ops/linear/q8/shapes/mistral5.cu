#include "ops/linear/q8/q8_instances.cuh"
#include "ops/linear/q8/q8_shapes.h"
#include "ops/linear/q8/q8_simt_launch.cuh"
#include "ops/linear/q8/q8_sliced_k_launch.cuh"

namespace infernix::ops::detail {
namespace {
// Mistral 5 Nano's checkpoint-scaled dense projections as Q8 (design §9.9): the sparse-MQA parent and output, the
// indexer query, the shared experts and the dense FFN. Column-invariant at every width: all tiles split K among four
// warps and add their FP32 partials in order, so a column's bits depend on K alone.
//
// Decode widths keep four K blocks of 4 KB in flight ahead of the one computed (Stages, which changes no bit): 16 to 32 KB
// an SM, the most speed asks for at these widths (Qwen4-35B design, L2). With two stages one block was, and in the model,
// where the experts read beside them, a shared expert's 13.4 MB matrices took 23.5 and 14.4 us at four columns, 0.57 and
// 0.93 TB/s (RTX 5090 timeline of 2026-12-20; the Op's own bench reads them from L2 and does not show it).
template <int K, int T, int RowTiles, int PerSm, int Stages = 2>
using Tile = Q8A16SlicedKMmaSchedule<T, 4, Stages, PerSm, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                                     Q8ActivationStage::ActiveOnly, K, T, false, RowTiles>;

template <int K>
void launch_tiles(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const auto operands = q8_linear_operands(x, weight);
    const LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]};
    const LinearIdentityEpilogue epilogue{};
    const int tokens = operands.tokens;
    // Decode widths follow kernels of a few blocks (the residual write, the activation, the attention's merge), beside which
    // the tile's first weights can be on their way. The recurrence's parent stays behind its producer: it fills every SM, and
    // the routed branch's blocks must have their places before it (offloaded_sparse_moe/cuda/latent_front.cuh).
    constexpr auto beside = pdl::Dependency::Programmatic;
    if (tokens <= 8) { return launch_q8_a16_sliced_k_mma<Tile<K, 8, 1, 2, 5>>(operands, output, epilogue, stream, {}, beside); }
    if (tokens <= 16) { return launch_q8_a16_sliced_k_mma<Tile<K, 16, 1, 2, 3>>(operands, output, epilogue, stream, {}, beside); }
    if (tokens <= 32) { return launch_q8_a16_sliced_k_mma<Tile<K, 32, 1, 2>>(operands, output, epilogue, stream); }
    // 32 rows share one tile's 64 staged columns.
    launch_q8_a16_sliced_k_mma<Tile<K, 64, 2, 1>>(operands, output, epilogue, stream);
}

// The experts' read-out [3072, 768], the recurrence's output [3072, 1536] and the drafter's stem [3072, 6144], on the generic
// invariant route's kernels and bits. Each follows a kernel of a few blocks (the experts' combine, the gated norm, the
// drafter's norms) on its block's critical path, so in a captured graph its weights are on their way before that kernel ends.
// Stages of 8 KB a block, a K of 1,024 each: four for the stem, which read 1.1 TB/s with two. The other two matrices' rows end
// inside two, and what a block holds beyond that keeps it from a place beside the experts' blocks.
template <int T, int Stages>
using Deep = Q8A16SimtSchedule<8, T, 1, 32, Stages, Cache::cg, 1>;

void launch_read_out(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const auto operands = q8_linear_operands(x, weight);
    const LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]};
    const LinearIdentityEpilogue epilogue{};
    const auto run = [&]<int Stages>() {
        if (operands.tokens <= 4) {
            launch_q8_a16_simt<Deep<4, Stages>, false, false, false, true>(operands, output, epilogue, stream);
        } else {
            launch_q8_a16_simt<Deep<8, Stages>, false, false, false, true>(operands, output, epilogue, stream);
        }
    };
    if (weight.k <= 2048) {
        run.template operator()<2>();
    } else {
        run.template operator()<4>();
    }
}
} // namespace

Q8Launch select_q8_mistral5_invariant(std::int32_t n, std::int32_t k) noexcept {
    if (n == 3072 && (k == 768 || k == 1536 || k == 6144)) { return launch_read_out; }
    if (k == 3072 && (n == 4608 || n == 4096 || n == 512 || n == 12288)) { return launch_tiles<3072>; }
    if (k == 4096 && n == 3072) { return launch_tiles<4096>; }
    if (k == 12288 && n == 3072) { return launch_tiles<12288>; }
    return nullptr;
}

} // namespace infernix::ops::detail
