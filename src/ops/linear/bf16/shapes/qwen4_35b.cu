#include "ops/linear/bf16/bf16_instances.cuh"
#include "ops/linear/bf16/bf16_launch.cuh"
#include "ops/linear/bf16/bf16_shapes.h"

namespace infernix::ops::detail {

// Qwen4-35B-A3B's BF16 projections: the Dense8 artifact's QSA parent [9856, 2048] (q, gate, k, v and the indexer's
// rows) and GDN control [64, 2048] (a's and b's rows); the per-layer embedding's key and value [10240, 2048]; and the
// bit-exact artifact's other projections (it stores every
// dense weight as RadixArk does): the GDN input [12288, 2048], the GDN and QSA output [2048, 4096], the shared
// expert's gate|up [1024, 2048] and down [2048, 512], and the hyper-connection mixers (packed bf16_p12 at load and
// decoded per call by ops::hyper_connection_mix past its fused route's 16 columns): down and injection rows
// [260, 8192], the final mixer's down [256, 8192] and the up [8192, 256].
//
// Decode and verification calls of at most 8 columns keep the runtime-shape route's small-T kernels (the skinny GEMV,
// the same at every width, so a column's bits never depend on how many share the call). Wider calls take tensor-core
// tiles that are not split along K: each output is one accumulator over K in ascending k16 steps whatever the tile, so
// every schedule below gives a column the same bits at every width (test_bf16_a16 checks the seams bit for bit), and a
// prompt column's bits do not depend on its chunk (resumed equals cold on the reproducible route).
//
// Schedules by width from bench/ops/bf16_flash_next_sweep.cu (RTX 5090, cold-L2 CUDA graphs, 2026-12-05, us at
// T = 9 / 64 / 512 / 4,096; "before" the previous route: the runtime-shape GEMM for the mixers, one 128 x 128 TMA
// tile for the others):
//   [260, 8192]   125.1 / 180.9 / 717.8 / 1,049.5 -> 35.0 / 33.9 / 33.6 / 98.9
//   [256, 8192]   125.3 / 180.3 at 9 / 64        -> 26.8 / 24.9 (the head's columns; wider calls as [260, 8192])
//   [8192, 256]    10.8 /  45.4 / 117.1 / 762.1  ->  8.5 /  6.5 / 17.0 / 90.3
//   [12288, 2048]  56.3 /  51.3 / 149.8 / 938.5  -> 37.2 / 37.2 / 131.3 / 930.1
//   [9856, 2048]   50.1 /  49.4 / 102.6 / 741.8  -> 29.3 / 29.7 / 102.6 / 741.8
//   [2048, 4096]   94.6 /  94.6 /  94.5 / 381.2  -> 18.7 / 31.0 / 53.6 / 332.1
//   [1024, 2048]   49.4 /  49.7 /  49.5 /  99.4  -> 10.8 / 11.2 / 16.7 / 90.4
//   [2048, 512]    15.2 /  15.3 /  15.5 /  55.8  ->  6.6 /  6.7 / 10.7 / 45.6
namespace {
using Tma64x32  = Bf16A16TmaMmaSchedule<64, 32, 64, 32, 16, 3>;
using Tma64x64  = Bf16A16TmaMmaSchedule<64, 64, 64, 32, 32, 3>;
using Tma128x64 = Bf16A16TmaMmaSchedule<128, 64, 64, 32, 32, 4>;
using Tma128    = Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3>;
using Tail64x32  = Bf16A16TmaTailMmaSchedule<64, 32, 32, 16, 3>;
using Tail64x64  = Bf16A16TmaTailMmaSchedule<64, 64, 32, 32, 3>;
using Tail64x128 = Bf16A16TmaTailMmaSchedule<64, 128, 32, 32, 2>;
using Tail64x128Rows = Bf16A16TmaTailMmaSchedule<64, 128, 32, 32, 2, 1, Bf16MmaRaster::RowFast>;
} // namespace

Bf16Launch select_bf16_n9856_k2048(std::int32_t tokens) {
    if (tokens <= 8) return select_bf16_general_launch(tokens);
    if (tokens <= 128) return launch_bf16_tma_mma<Tma128x64>;
    return launch_bf16_tma_mma<Tma128>;
}

// The per-layer embedding's key and value rows [10240, 2048] (every layer's in one call a round): the QSA parent's
// schedules. The runtime-shape route it took before (the chain kernel to 64 columns, the GEMM past) against these, us
// at T = 9 / 16 / 64 / 65 / 128 / 129 / 512 / 4,096: 72.3 / 111.1 / 426.6 / 246.9 / 264.8 / 356.9 / 903.8 / 6,623.4
// -> 31.4 / 31.4 / 31.3 / 33.4 / 33.4 / 51.8 / 103.0 / 791.7 (bf16_flash_next_sweep, RTX 5090, 2026-12-06). Past 8
// columns, prompts included, a column's bits differ from that route's (the tiles' K order).
Bf16Launch select_bf16_n10240_k2048(std::int32_t tokens) { return select_bf16_n9856_k2048(tokens); }

Bf16Launch select_bf16_n64_k2048(std::int32_t tokens) {
    if (tokens <= 8) return select_bf16_general_launch(tokens);
    return launch_bf16_tma_mma<Tail64x128>;
}

Bf16Launch select_bf16_n12288_k2048(std::int32_t tokens) {
    if (tokens <= 8) return select_bf16_general_launch(tokens);
    if (tokens <= 64) return launch_bf16_tma_mma<Tma128x64>;
    if (tokens <= 512) return launch_bf16_tma_mma<Tail64x64>;
    return launch_bf16_tma_mma<Tail64x128Rows>;
}

Bf16Launch select_bf16_n2048_k4096(std::int32_t tokens) {
    if (tokens <= 8) return select_bf16_general_launch(tokens);
    if (tokens <= 32) return launch_bf16_tma_mma<Tma64x32>;
    if (tokens <= 512) return launch_bf16_tma_mma<Tma64x64>;
    if (tokens <= 1024) return launch_bf16_tma_mma<Tma128>;
    return launch_bf16_tma_mma<Tail64x64>;
}

Bf16Launch select_bf16_n1024_k2048(std::int32_t tokens) {
    if (tokens <= 8) return select_bf16_general_launch(tokens);
    if (tokens <= 256) return launch_bf16_tma_mma<Tma64x32>;
    return launch_bf16_tma_mma<Tail64x64>;
}

Bf16Launch select_bf16_n2048_k512(std::int32_t tokens) {
    if (tokens <= 8) return select_bf16_general_launch(tokens);
    if (tokens <= 512) return launch_bf16_tma_mma<Tail64x64>;
    return launch_bf16_tma_mma<Tail64x128>;
}

Bf16Launch select_bf16_n260_k8192(std::int32_t tokens) {
    if (tokens <= 8) return select_bf16_general_launch(tokens);
    if (tokens <= 1024) return launch_bf16_tma_mma<Tail64x32>;
    if (tokens <= 2048) return launch_bf16_tma_mma<Tail64x64>;
    return launch_bf16_tma_mma<Tail64x128Rows>;
}

Bf16Launch select_bf16_n256_k8192(std::int32_t tokens) {
    if (tokens <= 8) return select_bf16_general_launch(tokens);
    if (tokens <= 64) return launch_bf16_mma<Bf16A16MmaR32T32K256S3>;
    return select_bf16_n260_k8192(tokens);
}

Bf16Launch select_bf16_n8192_k256(std::int32_t tokens) {
    if (tokens <= 8) return select_bf16_general_launch(tokens);
    return launch_bf16_tma_mma<Tma64x64>;
}

} // namespace infernix::ops::detail
