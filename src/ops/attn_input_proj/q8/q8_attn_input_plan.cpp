#include "core/weight.h"
#include "ops/attn_input_proj/q8/q8_attn_input_plan.h"

#include "ops/attn_input_proj/q8/q8_attn_input_kernels.h"

#include <array>
#include <limits>
#include <stdexcept>

namespace infernix::ops::detail {

namespace {

constexpr std::int32_t kAnyCols = std::numeric_limits<std::int32_t>::max();

struct RouteSpec {
    std::int32_t first;
    std::int32_t last;
    Q8AttnInputScheduleId schedule;
};

constexpr std::array<RouteSpec, 4> kTargetRoutes{{
    {1, 1, Q8AttnInputScheduleId::DecodeR8Direct},
    {2, 64, Q8AttnInputScheduleId::SplitKMmaDirect},
    {65, 128, Q8AttnInputScheduleId::MmaR32C128},
    {129, kAnyCols, Q8AttnInputScheduleId::WideC128},
}};

constexpr std::array<RouteSpec, 9> kCompanionRoutes{{
    {1, 1, Q8AttnInputScheduleId::DecodeR8Direct},
    {2, 96, Q8AttnInputScheduleId::SplitKMmaDirect},
    {97, 192, Q8AttnInputScheduleId::MmaR32C64},
    {193, 288, Q8AttnInputScheduleId::MmaR64C96},
    {289, 320, Q8AttnInputScheduleId::MmaR64C64},
    {321, 384, Q8AttnInputScheduleId::WideC128},
    {385, 448, Q8AttnInputScheduleId::MmaR128C64},
    {449, 560, Q8AttnInputScheduleId::MmaR128C80},
    {561, kAnyCols, Q8AttnInputScheduleId::WideC128},
}};

constexpr std::array<RouteSpec, 6> kDFlash2Routes{{
    {1, 48, Q8AttnInputScheduleId::DFlash2SmallT},
    {49, 63, Q8AttnInputScheduleId::DFlash2MmaR16C64K128},
    {64, 96, Q8AttnInputScheduleId::DFlash2MmaR32C32K128},
    {97, 128, Q8AttnInputScheduleId::DFlash2MmaR32C64K128},
    {129, 192, Q8AttnInputScheduleId::DFlash2MmaR32C64},
    {193, kAnyCols, Q8AttnInputScheduleId::DFlash2MmaR64C128},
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

static_assert(catalog_is_closed(kTargetRoutes),
              "Q8 target attention input routes must be exact and closed");
static_assert(catalog_is_closed(kCompanionRoutes),
              "Q8 companion attention input routes must be exact and closed");
static_assert(catalog_is_closed(kDFlash2Routes),
              "Q8 DFlash2 attention input routes must be exact and closed");

bool is_companion_shape(const Q8AttnInputProblem& problem) noexcept {
    return problem.input_rows == 2048 && problem.query_rows == 4096 && problem.kv_rows == 1024 &&
           problem.parent_rows == 6144 && problem.padded_k == 2048;
}

bool is_dflash2_shape(const Q8AttnInputProblem& problem) noexcept {
    // Qwen3.8-27B's drafter (H 5120), Qwen3.8-Flash-Next's (H 2560), Qwen3.5-122B-A10B's (H 3072) and Inkling 2
    // Mini's (H 2304), of 32 query and 8 K/V heads; Mistral 5 Nano's (H 3072), of 24 and 8; Qwen4-35B-A3B's (H 2048), of
    // 16 and 2.
    return ((problem.input_rows == 5120 || problem.input_rows == 2560 || problem.input_rows == 3072 ||
             problem.input_rows == 2304) &&
            problem.query_rows == 4096 && problem.kv_rows == 1024 && problem.parent_rows == 6144 &&
            problem.padded_k == problem.input_rows) ||
           (problem.input_rows == 3072 && problem.query_rows == 3072 && problem.kv_rows == 1024 &&
            problem.parent_rows == 5120 && problem.padded_k == 3072) ||
           (problem.input_rows == 2048 && problem.query_rows == 2048 && problem.kv_rows == 256 &&
            problem.parent_rows == 2560 && problem.padded_k == 2048);
}

// The four-output MTP parents: the Qwen3.6-35B-A3B's [9216, 2048] and the Qwen3.5-122B-A10B's
// [17408, 3072] (q8_attn_input_n17408.cu).
bool is_target_shape(const Q8AttnInputProblem& problem) noexcept {
    return problem.input_rows == 2048 && problem.padded_k == 2048 && problem.query_rows == 4096 &&
           problem.kv_rows == 512 && problem.parent_rows == 9216;
}

bool is_n17408_shape(const Q8AttnInputProblem& problem) noexcept {
    return problem.input_rows == 3072 && problem.padded_k == 3072 && problem.query_rows == 8192 &&
           problem.kv_rows == 512 && problem.parent_rows == 17408;
}

bool supported_shape(const Q8AttnInputProblem& problem) noexcept {
    return is_target_shape(problem) || is_n17408_shape(problem) || is_companion_shape(problem) ||
           is_dflash2_shape(problem);
}

} // namespace

const char* q8_attn_input_schedule_name(Q8AttnInputScheduleId schedule) noexcept {
    switch (schedule) {
    case Q8AttnInputScheduleId::DecodeR8Direct:
        return "attn_input_proj.q8.decode.r8.direct.k2048";
    case Q8AttnInputScheduleId::SplitKMmaDirect:
        return "attn_input_proj.q8.splitk.mma.r16.direct";
    case Q8AttnInputScheduleId::SimtR8C4:
        return "attn_input_proj.q8.simt.r8.c4";
    case Q8AttnInputScheduleId::MmaR32C64:
        return "attn_input_proj.q8.mma.r32.c64";
    case Q8AttnInputScheduleId::MmaR32C128:
        return "attn_input_proj.q8.mma.r32.c128";
    case Q8AttnInputScheduleId::MmaR64C64:
        return "attn_input_proj.q8.mma.r64.c64";
    case Q8AttnInputScheduleId::MmaR64C96:
        return "attn_input_proj.q8.mma.r64.c96";
    case Q8AttnInputScheduleId::WideC128:
        return "attn_input_proj.q8.wide.c128";
    case Q8AttnInputScheduleId::MmaR128C64:
        return "attn_input_proj.q8.mma.r128.c64";
    case Q8AttnInputScheduleId::MmaR128C80:
        return "attn_input_proj.q8.mma.r128.c80";
    case Q8AttnInputScheduleId::DFlash2SmallT:
        return "attn_input_proj.q8.dflash2.small_t";
    case Q8AttnInputScheduleId::DFlash2MmaR16C64K128:
        return "attn_input_proj.q8.dflash2.mma.r16.c64.k128";
    case Q8AttnInputScheduleId::DFlash2MmaR32C32K128:
        return "attn_input_proj.q8.dflash2.mma.r32.c32.k128";
    case Q8AttnInputScheduleId::DFlash2MmaR32C64K128:
        return "attn_input_proj.q8.dflash2.mma.r32.c64.k128";
    case Q8AttnInputScheduleId::DFlash2MmaR32C64:
        return "attn_input_proj.q8.dflash2.mma.r32.c64";
    case Q8AttnInputScheduleId::DFlash2MmaR64C128:
        return "attn_input_proj.q8.dflash2.mma.r64.c128";
    case Q8AttnInputScheduleId::ColumnInvariant:
        return "attn_input_proj.q8.splitk.mma.column_invariant";
    }
    return "attn_input_proj.q8.unknown";
}

bool q8_attn_input_admits(const Q8AttnInputProblem& problem) noexcept {
    return supported_shape(problem) && problem.cols > 0;
}

Q8AttnInputPlan q8_attn_input_resolve_plan(const Q8AttnInputProblem& problem,
                                           bool column_invariant) {
    if (!q8_attn_input_admits(problem)) {
        throw std::invalid_argument(
            "Q8 attention input: exact problem or column count is not admitted");
    }
    if (column_invariant) {
        if (is_dflash2_shape(problem) || is_companion_shape(problem)) {
            throw std::invalid_argument(
                "Q8 attention input: the problem registers no column-invariant route");
        }
        return {Q8AttnInputScheduleId::ColumnInvariant};
    }
    const auto resolve_from = [&](const auto& routes) -> Q8AttnInputPlan {
        for (const RouteSpec& route : routes) {
            if (problem.cols >= route.first && problem.cols <= route.last) {
                return {route.schedule};
            }
        }
        throw std::logic_error("Q8 attention input: admitted problem has no covering route");
    };
    if (is_dflash2_shape(problem)) { return resolve_from(kDFlash2Routes); }
    if (is_companion_shape(problem)) { return resolve_from(kCompanionRoutes); }
    return resolve_from(kTargetRoutes);
}

void q8_attn_input_execute_plan(const Q8AttnInputPlan& plan, const Tensor& x, const Weight& weight,
                                Tensor& q, Tensor& gate, Tensor& k, Tensor& v,
                                cudaStream_t stream, bool column_invariant) {
    const Q8AttnInputProblem problem{x.ne[0], q.ne[0], k.ne[0], weight.n, weight.padded_shape[1],
                                     x.ne[1]};
    const Q8AttnInputPlan resolved = q8_attn_input_resolve_plan(problem, column_invariant);
    const bool n17408              = is_n17408_shape(problem);
    if ((!is_target_shape(problem) && !n17408) || resolved.schedule != plan.schedule) {
        throw std::invalid_argument(
            "Q8 attention input: plan does not match exact four-output problem");
    }
    if (n17408) {
        switch (plan.schedule) {
        case Q8AttnInputScheduleId::ColumnInvariant:
            q8_attn_input_n17408_column_invariant_launch(x, weight, q, gate, k, v, stream);
            return;
        case Q8AttnInputScheduleId::DecodeR8Direct:
            q8_attn_input_n17408_decode_launch(x, weight, q, gate, k, v, stream);
            return;
        case Q8AttnInputScheduleId::SplitKMmaDirect:
            q8_attn_input_n17408_splitk_mma_launch(x, weight, q, gate, k, v, stream);
            return;
        case Q8AttnInputScheduleId::MmaR32C128:
            q8_attn_input_n17408_mma_r32_c128_launch(x, weight, q, gate, k, v, stream);
            return;
        case Q8AttnInputScheduleId::WideC128:
            q8_attn_input_n17408_mma_r64_c128_launch(x, weight, q, gate, k, v, stream);
            return;
        default:
            throw std::logic_error("Q8 attention input: unregistered [17408,3072] schedule");
        }
    }
    switch (plan.schedule) {
    case Q8AttnInputScheduleId::ColumnInvariant:
        q8_attn_input_column_invariant_launch(x, weight, q, gate, k, v, stream);
        return;
    case Q8AttnInputScheduleId::DecodeR8Direct:
        q8_attn_input_decode_launch(x, weight, q, gate, k, v, stream);
        return;
    case Q8AttnInputScheduleId::SplitKMmaDirect:
        q8_attn_input_splitk_mma_launch(x, weight, q, gate, k, v, stream);
        return;
    case Q8AttnInputScheduleId::SimtR8C4:
        q8_attn_input_simt_r8_c4_launch(x, weight, q, gate, k, v, stream);
        return;
    case Q8AttnInputScheduleId::MmaR32C128:
        q8_attn_input_mma_r32_c128_launch(x, weight, q, gate, k, v, stream);
        return;
    case Q8AttnInputScheduleId::WideC128:
        q8_attn_input_wide_c128_launch(x, weight, q, gate, k, v, stream);
        return;
    case Q8AttnInputScheduleId::MmaR32C64:
    case Q8AttnInputScheduleId::MmaR64C64:
    case Q8AttnInputScheduleId::MmaR64C96:
    case Q8AttnInputScheduleId::MmaR128C64:
    case Q8AttnInputScheduleId::MmaR128C80:
    case Q8AttnInputScheduleId::DFlash2SmallT:
    case Q8AttnInputScheduleId::DFlash2MmaR32C64:
    case Q8AttnInputScheduleId::DFlash2MmaR64C128:
    case Q8AttnInputScheduleId::DFlash2MmaR16C64K128:
    case Q8AttnInputScheduleId::DFlash2MmaR32C32K128:
    case Q8AttnInputScheduleId::DFlash2MmaR32C64K128:
        throw std::logic_error("Q8 attention input: three-output schedule in four-output plan");
    }
    throw std::logic_error("Q8 attention input: unknown schedule");
}

void q8_attn_input_dispatch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                            Tensor& k, Tensor& v, cudaStream_t stream, bool column_invariant) {
    const Q8AttnInputProblem problem{x.ne[0], q.ne[0], k.ne[0], weight.n, weight.padded_shape[1],
                                     x.ne[1]};
    q8_attn_input_execute_plan(q8_attn_input_resolve_plan(problem, column_invariant), x, weight, q,
                               gate, k, v, stream, column_invariant);
}

void q8_attn_input_execute_plan(const Q8AttnInputPlan& plan, const Tensor& x, const Weight& weight,
                                Tensor& q, Tensor& k, Tensor& v, cudaStream_t stream) {
    const Q8AttnInputProblem problem{x.ne[0], q.ne[0], k.ne[0], weight.n, weight.padded_shape[1],
                                     x.ne[1]};
    const Q8AttnInputPlan resolved = q8_attn_input_resolve_plan(problem);
    const bool companion           = is_companion_shape(problem);
    const bool dflash2             = is_dflash2_shape(problem);
    if ((!companion && !dflash2) || resolved.schedule != plan.schedule) {
        throw std::invalid_argument(
            "Q8 attention input: plan does not match exact three-output problem");
    }
    if (dflash2) {
        switch (plan.schedule) {
        case Q8AttnInputScheduleId::DFlash2SmallT:
            q8_dflash2_attn_input_small_t_launch(x, weight, q, k, v, stream);
            return;
        case Q8AttnInputScheduleId::DFlash2MmaR16C64K128:
            q8_dflash2_attn_input_mma_r16_c64_k128_launch(x, weight, q, k, v, stream);
            return;
        case Q8AttnInputScheduleId::DFlash2MmaR32C32K128:
            q8_dflash2_attn_input_mma_r32_c32_k128_launch(x, weight, q, k, v, stream);
            return;
        case Q8AttnInputScheduleId::DFlash2MmaR32C64K128:
            q8_dflash2_attn_input_mma_r32_c64_k128_launch(x, weight, q, k, v, stream);
            return;
        case Q8AttnInputScheduleId::DFlash2MmaR32C64:
            q8_dflash2_attn_input_mma_r32_c64_launch(x, weight, q, k, v, stream);
            return;
        case Q8AttnInputScheduleId::DFlash2MmaR64C128:
            q8_dflash2_attn_input_mma_r64_c128_launch(x, weight, q, k, v, stream);
            return;
        default:
            throw std::logic_error("Q8 attention input: non-DFlash2 schedule in DFlash2 plan");
        }
    }
    switch (plan.schedule) {
    case Q8AttnInputScheduleId::DecodeR8Direct:
        q8_attn_input_decode_launch(x, weight, q, k, v, stream);
        return;
    case Q8AttnInputScheduleId::SplitKMmaDirect:
        q8_attn_input_splitk_mma_launch(x, weight, q, k, v, stream);
        return;
    case Q8AttnInputScheduleId::SimtR8C4:
        q8_attn_input_simt_r8_c4_launch(x, weight, q, k, v, stream);
        return;
    case Q8AttnInputScheduleId::MmaR32C128:
        q8_attn_input_mma_r32_c128_launch(x, weight, q, k, v, stream);
        return;
    case Q8AttnInputScheduleId::MmaR32C64:
        q8_companion_attn_input_mma_r32_c64_launch(x, weight, q, k, v, stream);
        return;
    case Q8AttnInputScheduleId::MmaR64C64:
        q8_companion_attn_input_mma_r64_c64_launch(x, weight, q, k, v, stream);
        return;
    case Q8AttnInputScheduleId::MmaR64C96:
        q8_companion_attn_input_mma_r64_c96_launch(x, weight, q, k, v, stream);
        return;
    case Q8AttnInputScheduleId::MmaR128C64:
        q8_companion_attn_input_mma_r128_c64_launch(x, weight, q, k, v, stream);
        return;
    case Q8AttnInputScheduleId::MmaR128C80:
        q8_companion_attn_input_mma_r128_c80_launch(x, weight, q, k, v, stream);
        return;
    case Q8AttnInputScheduleId::WideC128:
        q8_attn_input_wide_c128_launch(x, weight, q, k, v, stream);
        return;
    case Q8AttnInputScheduleId::DFlash2SmallT:
    case Q8AttnInputScheduleId::DFlash2MmaR32C64:
    case Q8AttnInputScheduleId::DFlash2MmaR64C128:
    case Q8AttnInputScheduleId::DFlash2MmaR16C64K128:
    case Q8AttnInputScheduleId::DFlash2MmaR32C32K128:
    case Q8AttnInputScheduleId::DFlash2MmaR32C64K128:
        throw std::logic_error("Q8 attention input: DFlash2 schedule in companion plan");
    case Q8AttnInputScheduleId::ColumnInvariant:
        throw std::logic_error("Q8 attention input: four-output schedule in companion plan");
    }
    throw std::logic_error("Q8 attention input: unknown schedule");
}

void q8_attn_input_dispatch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& k, Tensor& v,
                            cudaStream_t stream) {
    const Q8AttnInputProblem problem{x.ne[0], q.ne[0], k.ne[0], weight.n, weight.padded_shape[1],
                                     x.ne[1]};
    q8_attn_input_execute_plan(q8_attn_input_resolve_plan(problem), x, weight, q, k, v, stream);
}

} // namespace infernix::ops::detail
