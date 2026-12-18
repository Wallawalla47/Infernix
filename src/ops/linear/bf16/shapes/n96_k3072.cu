#include "ops/linear/bf16/bf16_instances.cuh"
#include "ops/linear/bf16/bf16_shapes.h"
#include "ops/linear/bf16/bf16_launch.cuh"

namespace infernix::ops::detail {

// Mistral 5: the GDP decay and beta rows (`w_decay` then `w_beta`, one BF16 parent; gdp_gating's input), T = a call's
// columns. T <= 8 runs the runtime-shape route's column-invariant skinny GEMV, so the problem keeps its
// column-invariant route (A16ColumnInvariant: that GEMV at every width). Wider calls take the fastest measured route
// per interval (bench/ops/bf16_flash_next_sweep.cu --shape m5gdpgate, RTX 5090, cold-L2 graphs, 2 % tolerance, seams
// at the last measured T, 2026-12-18): 8.8 us from T = 9 to 256 against the fallback's 72-268 us, and 10.9-25.7 us
// from 384 to 4,096 against 267-282 us.
Bf16Launch select_bf16_n96_k3072(std::int32_t tokens) {
    if (tokens <= 8) return select_bf16_general_launch(tokens);
    if (tokens <= 512) return launch_bf16_sliced_k_mma<Bf16A16SlicedR32T16W4>; // sliced_r32t16w4
    if (tokens <= 1536) return launch_bf16_mma<Bf16A16MmaR32T32K256S3>; // mma_r32t32k256s3
    if (tokens <= 2048) return launch_bf16_tma_mma<Bf16A16TmaTailMmaSchedule<64, 32, 32, 16, 3>>; // tail_r64t32s3
    if (tokens <= 3072) return launch_bf16_mma<Bf16A16MmaR32T32K128S3>; // mma_r32t32k128s3
    return launch_bf16_tma_mma<Bf16A16TmaTailMmaSchedule<64, 64, 32, 32, 3>>; // tail_r64t64s3
}

} // namespace infernix::ops::detail
