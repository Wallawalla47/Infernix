#include "ops/linear/bf16/bf16_instances.cuh"
#include "ops/linear/bf16/bf16_launch.cuh"
#include "ops/linear/bf16/bf16_shapes.h"

namespace infernix::ops::detail {

// Qwen4-35B-A3B's BF16 projections in its Dense8 artifact: the QSA parent [9856, 2048] (q, gate, k, v and the
// indexer's rows) and the GDN control [64, 2048] (a's and b's rows). Without entries they took the runtime-shape
// GEMM, which ran a 4,096-token prompt's QSA parent at ~26 TFLOP/s (6.26 ms a layer, 62.6 ms of a 321 ms pp4096;
// the control 0.18 ms a layer; nsys, RTX 5090, 2026-12-04).
//
// Decode and verification calls of at most 8 columns keep the runtime-shape route's small-T kernels (the skinny GEMV,
// the same at every width, so a column's bits never depend on how many share the call). Wider calls, prompt chunks and
// their tails, take one TMA tensor-core schedule at every width: it is not split along K, so an output's sum runs in
// the same order whatever the call's width, and a prompt column's bits do not depend on its chunk (resumed equals
// cold on the reproducible route).
Bf16Launch select_bf16_n9856_k2048(std::int32_t tokens) {
    if (tokens <= 8) return select_bf16_general_launch(tokens);
    return launch_bf16_tma_mma<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3>>;
}

Bf16Launch select_bf16_n64_k2048(std::int32_t tokens) {
    if (tokens <= 8) return select_bf16_general_launch(tokens);
    return launch_bf16_tma_mma<Bf16A16TmaTailMmaSchedule<64, 128, 32, 32, 2>>;
}

// The bit-exact artifact's other BF16 projections (it stores every dense weight as RadixArk does): the GDN input
// projection [12288, 2048], the GDN and QSA output [2048, 4096] and the shared expert's gate|up [1024, 2048] and down
// [2048, 512], by the same rule.
Bf16Launch select_bf16_n12288_k2048(std::int32_t tokens) {
    if (tokens <= 8) return select_bf16_general_launch(tokens);
    return launch_bf16_tma_mma<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3>>;
}

Bf16Launch select_bf16_n2048_k4096(std::int32_t tokens) {
    if (tokens <= 8) return select_bf16_general_launch(tokens);
    return launch_bf16_tma_mma<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3>>;
}

Bf16Launch select_bf16_n1024_k2048(std::int32_t tokens) {
    if (tokens <= 8) return select_bf16_general_launch(tokens);
    return launch_bf16_tma_mma<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3>>;
}

Bf16Launch select_bf16_n2048_k512(std::int32_t tokens) {
    if (tokens <= 8) return select_bf16_general_launch(tokens);
    return launch_bf16_tma_mma<Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 3>>;
}

} // namespace infernix::ops::detail
