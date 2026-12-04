#include "core/weight.h"
#include "ops/linear_swiglu/q8/q8_linear_swiglu_plan.h"

#include "ops/linear_swiglu/q8/q8_linear_swiglu_kernels.h"

#include <array>
#include <limits>
#include <stdexcept>

namespace infernix::ops::detail {

namespace {

constexpr std::int32_t kAnyCols = std::numeric_limits<std::int32_t>::max();

struct RouteSpec {
    std::int32_t first;
    std::int32_t last;
    Q8LinearSwiGluScheduleId schedule;
};

constexpr std::array<RouteSpec, 18> kCompanionRoutes{{
    {1, 1, Q8LinearSwiGluScheduleId::DecodePairR16},
    {2, 48, Q8LinearSwiGluScheduleId::SplitKMmaExactT},
    {49, 64, Q8LinearSwiGluScheduleId::MmaR32C64},
    {65, 80, Q8LinearSwiGluScheduleId::MmaR32C80},
    {81, 96, Q8LinearSwiGluScheduleId::MmaR32C96},
    {97, 128, Q8LinearSwiGluScheduleId::MmaR64C64},
    {129, 192, Q8LinearSwiGluScheduleId::MmaR32C64},
    {193, 240, Q8LinearSwiGluScheduleId::MmaR128C80},
    {241, 255, Q8LinearSwiGluScheduleId::MmaR32C128},
    {256, 256, Q8LinearSwiGluScheduleId::MmaR64C128},
    {257, 264, Q8LinearSwiGluScheduleId::MmaR64C64},
    {265, 288, Q8LinearSwiGluScheduleId::MmaR64C96},
    {289, 320, Q8LinearSwiGluScheduleId::MmaR64C64},
    {321, 384, Q8LinearSwiGluScheduleId::MmaR64C128},
    {385, 448, Q8LinearSwiGluScheduleId::MmaR128C64},
    {449, 512, Q8LinearSwiGluScheduleId::MmaR64C128},
    {513, 560, Q8LinearSwiGluScheduleId::MmaR128C80},
    {561, kAnyCols, Q8LinearSwiGluScheduleId::MmaR64C128},
}};

// Small-T K-split followed by row-tiled MMA; live columns do not select exact-T kernels.
constexpr std::array<RouteSpec, 6> kDFlash2Routes{{
    {1, 40, Q8LinearSwiGluScheduleId::DFlash2SmallT},
    {41, 63, Q8LinearSwiGluScheduleId::DFlash2MmaR32C64K128},
    {64, 64, Q8LinearSwiGluScheduleId::DFlash2MmaR64C64K128},
    {65, 80, Q8LinearSwiGluScheduleId::DFlash2MmaR64C80K128},
    {81, 96, Q8LinearSwiGluScheduleId::DFlash2MmaR64C96K128},
    {97, kAnyCols, Q8LinearSwiGluScheduleId::DFlash2MmaR64C128},
}};

// Qwen3.8-Flash-Next's shared expert, gate/up [1280, 2560] -> [640]: the register-streamed pair
// route while the weights dominate, then the paired-row MMA tiles.
constexpr std::array<RouteSpec, 3> kFlashNextSharedRoutes{{
    {1, 16, Q8LinearSwiGluScheduleId::StreamPair},
    {17, 64, Q8LinearSwiGluScheduleId::MmaR32C64},
    {65, kAnyCols, Q8LinearSwiGluScheduleId::MmaR64C128},
}};

template <std::size_t N>
constexpr bool catalog_is_closed(const std::array<RouteSpec, N>& routes) {
    std::int64_t expected = 1;
    for (const RouteSpec& route : routes) {
        if (route.first != expected || route.first > route.last) { return false; }
        expected = static_cast<std::int64_t>(route.last) + 1;
    }
    return expected == static_cast<std::int64_t>(kAnyCols) + 1;
}

static_assert(catalog_is_closed(kCompanionRoutes),
              "Q8 companion LinearSwiGLU routes must be exact and closed");
static_assert(catalog_is_closed(kDFlash2Routes),
              "Q8 DFlash2 LinearSwiGLU routes must be exact and closed");
static_assert(catalog_is_closed(kFlashNextSharedRoutes),
              "Q8 Flash-Next shared-expert LinearSwiGLU routes must be exact and closed");

bool is_companion_shape(const Q8LinearSwiGluProblem& problem) noexcept {
    return problem.gate_up_rows == 12288 && problem.output_rows == 6144 && problem.k == 2048 &&
           problem.padded_k == 2048;
}

bool is_dflash2_shape(const Q8LinearSwiGluProblem& problem) noexcept {
    // Qwen3.8-27B's drafter, Qwen3.8-Flash-Next's, Qwen3.5-122B-A10B's and Inkling 2 Mini's.
    return (problem.gate_up_rows == 34816 && problem.output_rows == 17408 && problem.k == 5120 &&
            problem.padded_k == 5120) ||
           (problem.gate_up_rows == 15360 && problem.output_rows == 7680 && problem.k == 2560 &&
            problem.padded_k == 2560) ||
           (problem.gate_up_rows == 18432 && problem.output_rows == 9216 && problem.k == 3072 &&
            problem.padded_k == 3072) ||
           (problem.gate_up_rows == 13824 && problem.output_rows == 6912 && problem.k == 2304 &&
            problem.padded_k == 2304);
}

// The Qwen4Exp shared experts: Qwen3.8-Flash-Next's [1280, 2560] -> [640] and Qwen4-35B-A3B's [1024, 2048] -> [512]
// (the same routes: the stream pair while the weights dominate, then the paired-row MMA tiles).
bool is_flash_next_shared_shape(const Q8LinearSwiGluProblem& problem) noexcept {
    return (problem.gate_up_rows == 1280 && problem.output_rows == 640 && problem.k == 2560 &&
            problem.padded_k == 2560) ||
           (problem.gate_up_rows == 1024 && problem.output_rows == 512 && problem.k == 2048 &&
            problem.padded_k == 2048);
}

bool supported_shape(const Q8LinearSwiGluProblem& problem) noexcept {
    return is_companion_shape(problem) || is_dflash2_shape(problem) || is_flash_next_shared_shape(problem);
}

} // namespace

const char* q8_linear_swiglu_schedule_name(Q8LinearSwiGluScheduleId schedule) noexcept {
    switch (schedule) {
    case Q8LinearSwiGluScheduleId::DecodePairR16:
        return "linear_swiglu.q8.decode.pair.r16";
    case Q8LinearSwiGluScheduleId::SplitKMmaExactT:
        return "linear_swiglu.q8.splitk.mma.pair.exact_t";
    case Q8LinearSwiGluScheduleId::MmaR32C64:
        return "linear_swiglu.q8.mma.pair.r16.c64";
    case Q8LinearSwiGluScheduleId::MmaR32C80:
        return "linear_swiglu.q8.mma.pair.r16.c80";
    case Q8LinearSwiGluScheduleId::MmaR32C96:
        return "linear_swiglu.q8.mma.pair.r16.c96";
    case Q8LinearSwiGluScheduleId::MmaR32C128:
        return "linear_swiglu.q8.mma.pair.r16.c128";
    case Q8LinearSwiGluScheduleId::MmaR64C64:
        return "linear_swiglu.q8.mma.pair.r32.c64";
    case Q8LinearSwiGluScheduleId::MmaR64C96:
        return "linear_swiglu.q8.mma.pair.r32.c96";
    case Q8LinearSwiGluScheduleId::MmaR64C128:
        return "linear_swiglu.q8.mma.pair.r32.c128";
    case Q8LinearSwiGluScheduleId::MmaR128C64:
        return "linear_swiglu.q8.mma.pair.r64.c64";
    case Q8LinearSwiGluScheduleId::MmaR128C80:
        return "linear_swiglu.q8.mma.pair.r64.c80";
    case Q8LinearSwiGluScheduleId::DFlash2SmallT:
        return "linear_swiglu.q8.dflash2.small_t";
    case Q8LinearSwiGluScheduleId::DFlash2MmaR32C64K128:
        return "linear_swiglu.q8.dflash2.mma.r32.c64.k128";
    case Q8LinearSwiGluScheduleId::DFlash2MmaR64C64K128:
        return "linear_swiglu.q8.dflash2.mma.r64.c64.k128";
    case Q8LinearSwiGluScheduleId::DFlash2MmaR64C80K128:
        return "linear_swiglu.q8.dflash2.mma.r64.c80.k128";
    case Q8LinearSwiGluScheduleId::DFlash2MmaR64C96K128:
        return "linear_swiglu.q8.dflash2.mma.r64.c96.k128";
    case Q8LinearSwiGluScheduleId::DFlash2MmaR64C128:
        return "linear_swiglu.q8.dflash2.mma.pair.r32.c128";
    case Q8LinearSwiGluScheduleId::StreamPair:
        return "linear_swiglu.q8.stream.pair";
    }
    return "linear_swiglu.q8.unknown";
}

bool q8_linear_swiglu_schedule_uses_mma(Q8LinearSwiGluScheduleId schedule) noexcept {
    return schedule != Q8LinearSwiGluScheduleId::DecodePairR16 && schedule != Q8LinearSwiGluScheduleId::StreamPair;
}

bool q8_linear_swiglu_admits(const Q8LinearSwiGluProblem& problem) noexcept {
    return supported_shape(problem) && problem.cols > 0;
}

Q8LinearSwiGluPlan q8_linear_swiglu_resolve_plan(const Q8LinearSwiGluProblem& problem) {
    if (!q8_linear_swiglu_admits(problem)) {
        throw std::invalid_argument(
            "Q8 LinearSwiGLU: exact problem or column count is not admitted");
    }
    const auto resolve_from = [&](const auto& routes) -> Q8LinearSwiGluPlan {
        for (const RouteSpec& route : routes) {
            if (problem.cols >= route.first && problem.cols <= route.last) {
                return {route.schedule};
            }
        }
        throw std::logic_error("Q8 LinearSwiGLU: admitted problem has no route");
    };
    if (is_dflash2_shape(problem)) { return resolve_from(kDFlash2Routes); }
    if (is_flash_next_shared_shape(problem)) { return resolve_from(kFlashNextSharedRoutes); }
    return resolve_from(kCompanionRoutes);
}

void q8_linear_swiglu_execute_plan(const Q8LinearSwiGluPlan& plan, const Tensor& x, const Weight& w,
                                   Tensor& out, cudaStream_t stream) {
    const Q8LinearSwiGluProblem problem{w.n, out.ne[0], x.ne[0], w.padded_shape[1], x.ne[1]};
    const Q8LinearSwiGluPlan resolved = q8_linear_swiglu_resolve_plan(problem);
    if (resolved.schedule != plan.schedule) {
        throw std::invalid_argument("Q8 LinearSwiGLU: plan does not match exact problem");
    }
    switch (plan.schedule) {
    case Q8LinearSwiGluScheduleId::DecodePairR16:
        q8_linear_swiglu_decode_pair_r16_launch(x, w, out, stream);
        return;
    case Q8LinearSwiGluScheduleId::SplitKMmaExactT:
        q8_linear_swiglu_splitk_exact_t_launch(x, w, out, stream);
        return;
    case Q8LinearSwiGluScheduleId::MmaR32C64:
        q8_linear_swiglu_mma_r32_c64_launch(x, w, out, stream);
        return;
    case Q8LinearSwiGluScheduleId::MmaR32C80:
        q8_linear_swiglu_mma_r32_c80_launch(x, w, out, stream);
        return;
    case Q8LinearSwiGluScheduleId::MmaR32C96:
        q8_linear_swiglu_mma_r32_c96_launch(x, w, out, stream);
        return;
    case Q8LinearSwiGluScheduleId::MmaR32C128:
        q8_linear_swiglu_mma_r32_c128_launch(x, w, out, stream);
        return;
    case Q8LinearSwiGluScheduleId::MmaR64C64:
        q8_linear_swiglu_mma_r64_c64_launch(x, w, out, stream);
        return;
    case Q8LinearSwiGluScheduleId::MmaR64C96:
        q8_linear_swiglu_mma_r64_c96_launch(x, w, out, stream);
        return;
    case Q8LinearSwiGluScheduleId::MmaR64C128:
        q8_linear_swiglu_mma_r64_c128_launch(x, w, out, stream);
        return;
    case Q8LinearSwiGluScheduleId::MmaR128C64:
        q8_linear_swiglu_mma_r128_c64_launch(x, w, out, stream);
        return;
    case Q8LinearSwiGluScheduleId::MmaR128C80:
        q8_linear_swiglu_mma_r128_c80_launch(x, w, out, stream);
        return;
    case Q8LinearSwiGluScheduleId::DFlash2SmallT:
        q8_dflash2_linear_swiglu_small_t_launch(x, w, out, stream);
        return;
    case Q8LinearSwiGluScheduleId::DFlash2MmaR32C64K128:
        q8_dflash2_linear_swiglu_mma_r32_c64_k128_launch(x, w, out, stream);
        return;
    case Q8LinearSwiGluScheduleId::DFlash2MmaR64C64K128:
        q8_dflash2_linear_swiglu_mma_r64_c64_k128_launch(x, w, out, stream);
        return;
    case Q8LinearSwiGluScheduleId::DFlash2MmaR64C80K128:
        q8_dflash2_linear_swiglu_mma_r64_c80_k128_launch(x, w, out, stream);
        return;
    case Q8LinearSwiGluScheduleId::DFlash2MmaR64C96K128:
        q8_dflash2_linear_swiglu_mma_r64_c96_k128_launch(x, w, out, stream);
        return;
    case Q8LinearSwiGluScheduleId::DFlash2MmaR64C128:
        q8_linear_swiglu_mma_r64_c128_launch(x, w, out, stream);
        return;
    case Q8LinearSwiGluScheduleId::StreamPair:
        q8_linear_swiglu_stream_pair_launch(x, w, out, stream);
        return;
    }
    throw std::logic_error("Q8 LinearSwiGLU: unknown schedule");
}

void q8_linear_swiglu_dispatch(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const Q8LinearSwiGluProblem problem{w.n, out.ne[0], x.ne[0], w.padded_shape[1], x.ne[1]};
    q8_linear_swiglu_execute_plan(q8_linear_swiglu_resolve_plan(problem), x, w, out, stream);
}

} // namespace infernix::ops::detail
