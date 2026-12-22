#include "core/weight.h"
#include "ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_plan.h"

#include "core/device.h"
#include "ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_output.cuh"
#include "ops/linear/nvfp4/nvfp4_schedule.cuh"
#include "ops/linear/nvfp4/nvfp4_template_launch.cuh"
#include "ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_a4_tma_launch.h"
#include "ops/lora/lora_device.cuh"

namespace infernix::ops::detail {
namespace {

using Geometry = Nvfp4N16384K5120;

using M32N64            = Nvfp4A4MmaSchedule<32, 64, 256, 2, 4, 2, 2>;
using M32N128           = Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>;
using M128N128Pipelined = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>;

// This projection selects its own route, so the layout the quantizer writes below must be derived
// from the same predicate; the two are read together at the call site for that reason. From 129 columns
// (512 until 2026-11-11): the partly filled 256-token TMA tile takes 44-47 us at 129-256 columns against
// 62-68 for the MMA tiles, 74-80 against 90-97 at 257-384 and 78-91 against 113-119 at 385-511 (RTX 5090,
// cold weights, each cut forced in turn). Same bits (one K order per output).
constexpr bool uses_tma(std::int32_t tokens) { return tokens >= 129; }

// The two terms' tiles. From 33 columns blocks of 128 rows, 128 of them for 64 columns: 30.5 against 38.3 us for 256 of 64 rows, which
// need two rounds over the SMs (RTX 5090, 2026-12-22).
template <int Tokens, int Rows, int WarpsTokens, int WarpsRows, int Stages, int PerSm>
using Residual = Nvfp4A4MmaSchedule<Tokens, Rows, 256, WarpsTokens, WarpsRows, Stages, PerSm, Cache::cg, Cache::cg, kNvfp4A4ResidualTerms>;

template <class Schedule>
void launch_gemm(const Weight& weight, Tensor& qkv, Tensor& z, Nvfp4A4Workspace workspace,
                 std::int32_t tokens, cudaStream_t stream, const LoraAddend* lora, pdl::Dependency dependency = pdl::Dependency::Serialized) {
    with_lora_epilogue(lora, LinearIdentityEpilogue{}, [&](auto epilogue) {
        launch_nvfp4_a4_mma<Nvfp4ScheduleInstance<Schedule, Geometry::kInputRows>>(
            nvfp4_a4_operands(weight, workspace, tokens, Nvfp4ScaleLayout::RowMajor),
            Nvfp4GdnInputOutput{static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)},
            epilogue, stream, {}, dependency);
    });
}

} // namespace

void nvfp4_gdn_input_a4_residual_launch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                        Nvfp4A4Workspace workspace, cudaStream_t stream, const LoraAddend* lora) {
    const std::int32_t tokens = x.ne[1];
    launch_nvfp4_a4_quantize(x, weight, workspace, Nvfp4ScaleLayout::RowMajor, stream);
    const auto launch = [&]<class Schedule>(Schedule) { launch_gemm<Schedule>(weight, qkv, z, workspace, tokens, stream, lora, pdl::Dependency::Programmatic); };
    if (tokens <= 16) { return launch(Residual<16, 64, 1, 4, 3, 2>{}); }
    if (tokens <= 32) { return launch(Residual<32, 64, 2, 4, 3, 2>{}); }
    launch(Residual<64, 128, 4, 2, 2, 1>{});
}

void nvfp4_gdn_input_a4_launch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                               Nvfp4A4Workspace workspace, cudaStream_t stream, const LoraAddend* lora) {
    const std::int32_t tokens = x.ne[1];
    const auto layout = uses_tma(tokens) ? Nvfp4ScaleLayout::Tiled256 : Nvfp4ScaleLayout::RowMajor;
    launch_nvfp4_a4_quantize(x, weight, workspace, layout, stream);
    if (uses_tma(tokens)) {
        launch_nvfp4_a4_tma_gdn(nvfp4_a4_operands(weight, workspace, tokens, layout),
                                static_cast<__nv_bfloat16*>(qkv.data),
                                static_cast<__nv_bfloat16*>(z.data), stream, lora);
    } else if (tokens <= 64) {
        launch_gemm<M32N64>(weight, qkv, z, workspace, tokens, stream, lora);
    } else if (tokens <= 96) {
        launch_gemm<M32N128>(weight, qkv, z, workspace, tokens, stream, lora);
    } else { // at most 128 tokens: wider calls take the TMA route
        launch_gemm<M128N128Pipelined>(weight, qkv, z, workspace, tokens, stream, lora);
    }
}

} // namespace infernix::ops::detail
