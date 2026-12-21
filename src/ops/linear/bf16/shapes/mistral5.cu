#include "ops/linear/bf16/bf16_instances.cuh"
#include "ops/linear/bf16/bf16_shapes.h"
#include "ops/linear/bf16/bf16_launch.cuh"

namespace infernix::ops::detail {

// Nano GDP input/output and latent down/up. Cold-L2 graph sweep on RTX 5090
// (bf16_flash_next_sweep, 2026-12-19, T=17..16384, 2% tolerance).
// Every width takes an MMA or TMA schedule: one FP32 chain per output over K in ascending 16-element steps, whatever
// the tile, so a column has the same bits at every T (test_bf16_a16.cpp). The sliced-K schedules and the skinny GEMV
// reduce in another order and stay out. A16ColumnInvariant keeps decode's order (bf16_general.cu) at every width.
namespace {
// The GDP input's schedule at a width, for its packed and its split output.
template <class Mma, class Tma>
auto gdp_input_schedule(std::int32_t tokens, Mma mma, Tma tma) {
    if (tokens <= 32)
        return mma.template operator()<Bf16A16MmaR32T32K128S3>(); // mma_r32t32k128s3
    if (tokens <= 64)
        return tma.template operator()<Bf16A16TmaMmaSchedule<64, 32, 64, 32, 16, 3>>(); // tma_r64t32k64s3
    if (tokens <= 256)
        return tma.template operator()<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3, 1, Bf16MmaRaster::Grouped, 8>>(); // tma_r128t128k64s3_w64x32_group8
    if (tokens <= 512)
        return tma.template operator()<Bf16A16TmaTailMmaSchedule<64, 128, 32, 32, 2>>(); // tail_r64t128s2
    return tma.template operator()<Bf16A16TmaTailMmaSchedule<128, 128, 64, 32, 3, 1, Bf16MmaRaster::Grouped, 8>>(); // tail_r128t128s3_w64x32_group8
}
} // namespace

Bf16Launch select_bf16_n18432_k3072(std::int32_t tokens) {
    return gdp_input_schedule(tokens, [&]<class S>() -> Bf16Launch { return launch_bf16_mma<S>; },
                              [&]<class S>() -> Bf16Launch { return launch_bf16_tma_mma<S>; });
}

void launch_bf16_n18432_k3072_split(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z, cudaStream_t stream) {
    const LinearBf16SegmentedOutput<16896, 1536> output{
        {static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)}};
    const auto p = bf16_a16_operands(x, weight);
    gdp_input_schedule(p.tokens,
                       [&]<class S>() { launch_bf16_a16_mma<S>(p, output, LinearIdentityEpilogue{}, stream); },
                       [&]<class S>() { launch_bf16_a16_tma_mma<S>(p, output, LinearIdentityEpilogue{}, stream); });
}

Bf16Launch select_bf16_n3072_k1536(std::int32_t tokens) {
    if (tokens <= 128)
        return launch_bf16_tma_mma<Bf16A16TmaMmaSchedule<64, 32, 64, 32, 16, 3>>; // tma_r64t32k64s3
    if (tokens <= 256)
        return launch_bf16_tma_mma<Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 2>>; // tma_r64t128k64s2
    if (tokens <= 1024)
        return launch_bf16_tma_mma<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 32, 3>>; // tma_r64t64k64s3
    return launch_bf16_tma_mma<Bf16A16TmaTailMmaSchedule<64, 128, 32, 32, 2>>; // tail_r64t128s2
}

Bf16Launch select_bf16_n768_k3072(std::int32_t tokens) {
    if (tokens <= 128)
        return launch_bf16_mma<Bf16A16MmaR32T32K256S3>; // mma_r32t32k256s3
    if (tokens <= 256)
        return launch_bf16_tma_mma<Bf16A16TmaMmaSchedule<64, 32, 64, 32, 16, 3>>; // tma_r64t32k64s3
    if (tokens <= 512)
        return launch_bf16_tma_mma<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 32, 3>>; // tma_r64t64k64s3
    if (tokens <= 1024)
        return launch_bf16_tma_mma<Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 2, 1, Bf16MmaRaster::RowFast>>; // tma_r64t128k64s2_rows
    if (tokens <= 4096)
        return launch_bf16_tma_mma<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 32, 3>>; // tma_r64t64k64s3
    if (tokens <= 8192)
        return launch_bf16_tma_mma<Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 2>>; // tma_r64t128k64s2
    return launch_bf16_tma_mma<Bf16A16TmaTailMmaSchedule<128, 128, 64, 32, 3, 1, Bf16MmaRaster::Grouped, 8>>; // tail_r128t128s3_w64x32_group8
}

Bf16Launch select_bf16_n3072_k768(std::int32_t tokens) {
    if (tokens <= 64)
        return launch_bf16_tma_mma<Bf16A16TmaMmaSchedule<64, 32, 64, 32, 16, 3>>; // tma_r64t32k64s3
    if (tokens <= 128)
        return launch_bf16_tma_mma<Bf16A16TmaTailMmaSchedule<64, 64, 32, 32, 3>>; // tail_r64t64s3
    if (tokens <= 256)
        return launch_bf16_tma_mma<Bf16A16TmaMmaSchedule<128, 64, 64, 32, 32, 4>>; // tma_r128t64k64s4
    if (tokens <= 2048)
        return launch_bf16_tma_mma<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 32, 3>>; // tma_r64t64k64s3
    return launch_bf16_tma_mma<Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 2, 1, Bf16MmaRaster::RowFast>>; // tma_r64t128k64s2_rows
}

} // namespace infernix::ops::detail
