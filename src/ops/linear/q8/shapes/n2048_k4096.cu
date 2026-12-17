#include "ops/linear/q8/q8_shapes.h"
#include "ops/linear/q8/q8_instance_launch.cuh"

namespace infernix::ops::detail {
namespace {
using Geometry = Q8N2048K4096;
using Access   = Q8ScaleAccess;
using Stage    = Q8ActivationStage;
// Decode and verification widths: three stages, two K blocks of 1,024 in flight ahead of the one computed (48 KB of
// codes an SM; one or two stages wait a whole DRAM trip a block, as the blocks' MMAs are shorter than their fetch).
// The same 16 K-warp reduction and block order as one stage, so the same bits. Op bench (graph, cold L2, RTX 5090,
// same hashes, 2026-12-04): 10.85 -> 8.80-9.34 us at 1-8 columns; Qwen4-35B-A3B Dense8 (its GDN and QSA output
// projections), INT8 KV, 16 x (512 + 256), two runs each: plain decode 15.30-15.31 -> 15.23-15.24 s, DFlash2 one
// request 9.44-9.45 -> 9.36-9.39, four requests 4.971 -> 4.943-4.967. (Two stages measured level with one.)
// Every K block's scale pair is loaded into registers before the producer wait (DirectEarly: the same words, so the
// same bits), so no scale load waits behind a block's barrier. Op bench (graph, cold L2, RTX 5090, same hashes, 2026-12-17,
// widths 1-4): 0.897 of the Direct kernel's time summed over the four widths; Qwen4-35B-A3B Dense8 decode ABBA +0.2 %.
using C4 = Q8A16SlicedKMmaSchedule<8, 16, 3, 1, Access::DirectEarly, Cache::cg, Cache::cg, Stage::RuntimeActive>;
using C8 = Q8A16SlicedKMmaSchedule<8, 16, 3, 1, Access::Shared, Cache::ca, Cache::cg, Stage::RuntimeActive>;
using C40 =
    Q8A16SlicedKMmaSchedule<40, 8, 1, 2, Access::Shared, Cache::cg, Cache::cg, Stage::ActiveOnly>;
using C48 = Q8A16SlicedKMmaSchedule<48, 8, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                    Stage::RuntimeActive>;
using C56 =
    Q8A16SlicedKMmaSchedule<56, 8, 1, 2, Access::Shared, Cache::ca, Cache::cg, Stage::ActiveOnly>;
using C64 = Q8A16SlicedKMmaSchedule<64, 8, 1, 2, Access::Shared, Cache::ca, Cache::cg,
                                    Stage::RuntimeActive>;
} // namespace

Q8Launch select_q8_n2048_k4096(std::int32_t tokens) {
    if (tokens <= 4) return launch_q8_a16_sliced<Geometry, 4, C4>;
    if (tokens <= 8) return launch_q8_a16_sliced<Geometry, 8, C8>;
    if (tokens <= 32) return launch_q8_a16_sliced_r16_t16_w8_s2;
    if (tokens <= 40) return launch_q8_a16_sliced<Geometry, 40, C40>;
    if (tokens <= 48) return launch_q8_a16_sliced<Geometry, 48, C48>;
    if (tokens <= 56) return launch_q8_a16_sliced<Geometry, 56, C56>;
    if (tokens <= 64) return launch_q8_a16_sliced<Geometry, 64, C64>;
    if (tokens <= 128) return launch_q8_a16_sliced_r16_t16_w8_s2;
    if (tokens < 896) return launch_q8_a16_mma_r32_t128;
    return launch_q8_a16_wide_t128;
}

// The same routes' adapter instances (the sliced-K schedules up to 128 columns; none past them).
Q8LoraLaunch select_q8_lora_n2048_k4096(std::int32_t tokens) {
    if (tokens <= 4) return launch_q8_a16_sliced_lora<Geometry, 4, C4>;
    if (tokens <= 8) return launch_q8_a16_sliced_lora<Geometry, 8, C8>;
    if (tokens <= 32) return launch_q8_a16_sliced_lora<Geometry, 0, q8_instances::SlicedR16T16W8S2>;
    if (tokens <= 40) return launch_q8_a16_sliced_lora<Geometry, 40, C40>;
    if (tokens <= 48) return launch_q8_a16_sliced_lora<Geometry, 48, C48>;
    if (tokens <= 56) return launch_q8_a16_sliced_lora<Geometry, 56, C56>;
    if (tokens <= 64) return launch_q8_a16_sliced_lora<Geometry, 64, C64>;
    if (tokens <= 128) return launch_q8_a16_sliced_lora<Geometry, 0, q8_instances::SlicedR16T16W8S2>;
    return nullptr;
}

} // namespace infernix::ops::detail
