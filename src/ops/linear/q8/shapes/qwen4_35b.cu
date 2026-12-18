#include "ops/linear/q8/q8_shapes.h"
#include "ops/linear/q8/q8_instance_launch.cuh"
#include "ops/linear/q8/q8_stream_launch.cuh"

// Qwen4-35B-A3B's Dense8 Q8 problems at H 2,048 that would otherwise run the runtime-shape templates (design §9.5):
// Qwen3.8-Flash-Next's tuned decode routes for the same roles, at the 35B's widths (H 2,560 -> 2,048, hyper-connection
// rank 320 -> 256, shared expert 640 -> 512). The register-streamed schedules keep Flash-Next's warp shapes; prefill
// widths take the runtime-shape MMA tiles. Measured against the runtime-shape route (2026-12-04, RTX 5090,
// infernix_linear_bench graph-timed, cold L2, two interleaved rounds each; us at 1 / 4 / 8 / 16 / 64 columns):
//   [260, 8,192]   5.80 / 7.21 / 9.77 / 56.4 / 56.9  ->  2.29 / 5.29 / 9.14 / 15.4 / 33.6
//   [256, 8,192]   5.83 / 6.69 / 10.3 / 56.5 / 55.4  ->  2.34 / 5.23 / 9.13 / 15.3 / 33.4
//   [8,192, 256]   3.50 / 3.77 / 5.67 at 1 / 4 / 8   ->  2.87 / 3.58 / 4.90; 256 and 1,024 columns -14 %
//   [2,048, 512]   2.21 / 2.34 / 3.11-3.24 at 1 / 4 / 5-7 -> 2.04 / 2.23 / 2.72-2.85; at 9-16 the one-pass stream
//                  below (2 rows a warp, 16 columns a pass) against the MMA tile, nsys kernel time, cold L2, 2026-12-05:
//                  6.00 / 6.17 -> 4.36 / 4.57 us at 12 / 16 (two passes of 8 columns, 4 rows a warp: 4.88 / 5.24)
//   [2,048, 2,048] 3.90 / 4.22 / 6.05-6.22 at 1 / 3 / 5-7 -> 3.11 / 3.58 / 5.29-5.83; 4 and 8 columns equal
// Widths from 64 columns take the same kernels as before (equal within 0.6 %).
namespace infernix::ops::detail {
namespace {
// Hyper-connection down + inject [260, 8,192] and the final mixer down [256, 8,192] (Flash-Next's [324, 10,240] and
// [320, 10,240]): 2 rows a warp, 8 warps splitting each row's K, x read through L1.
template <int MaxCols, int ColsPerPass>
using DownStream = Q8A16StreamSchedule<8192, 2, 8, 8, MaxCols, ColsPerPass, Q8StreamX::Global, 2>;
// Hyper-connection up [8,192, 256] (Flash-Next's [10,240, 320]): 4 rows a warp, x staged in shared memory a pass.
template <int MaxCols, int ColsPerPass>
using UpStream = Q8A16StreamSchedule<256, 4, 1, 8, MaxCols, ColsPerPass, Q8StreamX::Shared, 2>;
// Shared expert down [2,048, 512] (Flash-Next's [2,560, 640]).
template <int MaxCols, int ColsPerPass>
using SharedDownStream = Q8A16StreamSchedule<512, 4, 1, 4, MaxCols, ColsPerPass, Q8StreamX::Shared, 2>;
// Its 9-16 column calls: 2 rows a warp and 8 warps (16 rows a CTA, as above), every column in one pass. One K warp a
// row like SharedDownStream, so a column's bits are the same at 1-16 columns.
using SharedDownWide = Q8A16StreamSchedule<512, 2, 1, 8, 16, 16, Q8StreamX::Shared, 2>;
// MTP embedding and hidden projections [2,048, 2,048] (Flash-Next's [2,560, 2,560]).
template <int MaxCols, int ColsPerPass>
using MtpStream = Q8A16StreamSchedule<2048, 2, 1, 8, MaxCols, ColsPerPass, Q8StreamX::Shared, 2>;
} // namespace

Q8Launch select_q8_n260_k8192(std::int32_t tokens) {
    if (tokens <= 3) return launch_q8_a16_stream_linear<DownStream<4, 4>>;
    if (tokens <= 4) return launch_q8_a16_simt_r1_t4_w8;
    if (tokens <= 8) return launch_q8_a16_simt_r1_t8_w8;
    if (tokens <= 64) return launch_q8_a16_stream_linear<DownStream<16, 8>>;
    if (tokens <= 96) return launch_q8_a16_mma_r32_t96;
    return launch_q8_a16_mma_r32_t128;
}

Q8Launch select_q8_n256_k8192(std::int32_t tokens) { return select_q8_n260_k8192(tokens); }

Q8Launch select_q8_n8192_k256(std::int32_t tokens) {
    if (tokens <= 4) return launch_q8_a16_stream_linear<UpStream<4, 4>>;
    if (tokens <= 8) return launch_q8_a16_stream_linear<UpStream<8, 8>>;
    if (tokens <= 64) return launch_q8_a16_mma_r32_t64;
    if (tokens <= 96) return launch_q8_a16_mma_r32_t96;
    if (tokens <= 192) return launch_q8_a16_mma_r48_t64;
    return launch_q8_a16_wide_t128;
}

Q8Launch select_q8_n2048_k512(std::int32_t tokens) {
    if (tokens <= 4) return launch_q8_a16_stream_linear<SharedDownStream<4, 4>>;
    if (tokens <= 8) return launch_q8_a16_stream_linear<SharedDownStream<8, 8>>;
    if (tokens <= 16) return launch_q8_a16_stream_linear<SharedDownWide>;
    if (tokens <= 64) return launch_q8_a16_mma_r32_t64;
    if (tokens <= 96) return launch_q8_a16_mma_r32_t96;
    if (tokens <= 256) return launch_q8_a16_mma_r32_t64;
    return launch_q8_a16_wide_t128;
}

// The shared expert down's adapter instances (--lora): its 1-16 column routes.
Q8LoraLaunch select_q8_lora_n2048_k512(std::int32_t tokens) {
    if (tokens <= 4) return launch_q8_a16_stream_lora<SharedDownStream<4, 4>>;
    if (tokens <= 8) return launch_q8_a16_stream_lora<SharedDownStream<8, 8>>;
    if (tokens <= 16) return launch_q8_a16_stream_lora<SharedDownWide>;
    return nullptr;
}

Q8Launch select_q8_n2048_k2048(std::int32_t tokens) {
    if (tokens <= 3) return launch_q8_a16_stream_linear<MtpStream<4, 4>>;
    if (tokens <= 4) return launch_q8_a16_simt_r8_t4;
    if (tokens <= 8) return launch_q8_a16_stream_linear<MtpStream<8, 8>>;
    if (tokens <= 64) return launch_q8_a16_mma_r32_t64;
    if (tokens <= 96) return launch_q8_a16_mma_r32_t96;
    return launch_q8_a16_mma_r32_t128;
}

// The DSpine2 drafter's bridge (six sender columns a lane, 6 to 48): its core head [8,192, 2,048] and core embedding
// [2,048, 8,192], 17.8 MB each, which the runtime-shape SIMT pair streamed at ~0.9 TB/s (19-21 us at 6 columns, nsys
// in the proposal graph, 2026-12-18). To 8 columns the [9,856, 2,048] copy's sliced-K schedule (8 K warps), to 16
// R16T16W8S2, then the runtime-shape tiles.
Q8Launch select_q8_n8192_k2048(std::int32_t tokens) {
    if (tokens <= 8) return launch_q8_a16_sliced<Q8N8192K2048, 8, Q8SlicedKDefault<8, 8>>;
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t16_w8_s2;
    if (tokens <= 64) return launch_q8_a16_mma_r32_t64;
    if (tokens <= 96) return launch_q8_a16_mma_r32_t96;
    return launch_q8_a16_mma_r32_t128;
}

Q8Launch select_q8_n2048_k8192(std::int32_t tokens) {
    if (tokens <= 8) return launch_q8_a16_sliced<Q8N2048K8192, 8, Q8SlicedKDefault<8, 8>>;
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t16_w8_s2;
    if (tokens <= 64) return launch_q8_a16_mma_r32_t64;
    if (tokens <= 96) return launch_q8_a16_mma_r32_t96;
    return launch_q8_a16_mma_r32_t128;
}

// The QSA parent's Q8 copy [9,856, 2,048] that Dense8's --a8-activations decode and verification calls read (its
// prompt calls take linear_qsa_group's int8 route): the GDN input projection's sliced-K schedule (8 K warps) to 8
// columns, R16T16W8S2 to 16; a column's bits are the same at 1-16 columns. Against the BF16 parent's skinny GEMV
// (infernix_qsa_parent_q8_bench, graph-timed, 16 weight sets past L2, RTX 5090, 2026-12-12; us at 1 / 4 / 8 / 12 /
// 16 columns): 23.7 / 23.7 / 24.3 / 26.6 / 26.7 -> 13.0 / 12.9 / 13.2 / 14.7 / 15.6 (Q8SlicedKDefault<8, 4> at 1-4:
// 13.7-13.8). Past 16 the MMA tiles: 23.8 / 23.8 / 25.3 / 27.0 at 24 / 32 / 48 / 64 against 26.8 / 26.9 / 26.9 / 26.9.
Q8Launch select_q8_n9856_k2048(std::int32_t tokens) {
    if (tokens <= 8) return launch_q8_a16_sliced<Q8N9856K2048, 8, Q8SlicedKDefault<8, 8>>;
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t16_w8_s2;
    if (tokens <= 64) return launch_q8_a16_mma_r32_t64;
    if (tokens <= 96) return launch_q8_a16_mma_r32_t96;
    if (tokens <= 128) return launch_q8_a16_mma_r32_t128;
    return launch_q8_a16_wide_t128;
}

} // namespace infernix::ops::detail
