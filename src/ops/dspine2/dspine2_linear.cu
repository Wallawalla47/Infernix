// The DSpine2 drafter's projections finished in the launch that computes them (dspine2_linear, include/infernix/ops/
// dspine2.h): the SiLU, residual add, CLSM gate or SwiGLU that follows a projection runs where the projection stores its
// value, instead of in a kernel of its own. Each projected value is rounded to BF16 first, and the schedules are the ones
// ops::linear selects for these shapes, so the result is bit for bit ops::linear followed by the elementwise Op. One is not
// (Simt1, one column of [4096, 6144]): it adds in another order, and a value next to a BF16 tie may round to the other side.

#include "ops/dspine2/dspine2_common.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/nvfp4/nvfp4_template_launch.cuh"
#include "ops/linear/q8/q8_instances.cuh"
#include "ops/linear/q8/q8_mma_launch.cuh"
#include "ops/linear/q8/q8_simt_launch.cuh"
#include "ops/linear/q8/q8_stream_launch.cuh"
#include "ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_epilogue.cuh"

#include <algorithm>
#include <array>

namespace infernix::ops {
namespace {

using namespace dspine2_detail;
using namespace dspine2_host;
using Kind = DSpine2Finish::Kind;

// Output views: store() takes the projection's value at (row, column) and writes the finished one.
struct SiluOutput {
    bf16* out;
    int group_rows, columns; // row g group_rows + d of column n goes to out[d, n, g]

    __device__ __forceinline__ void store(int row, int token, float value) const {
        const int g = row / group_rows, d = row % group_rows;
        out[(static_cast<std::int64_t>(g) * columns + token) * group_rows + d] =
            to_bf(dspine2_detail::silu(bfr(value)));
    }
};

struct AddOutput {
    bf16* out;
    const bf16* a;
    int rows;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        const std::int64_t at = static_cast<std::int64_t>(token) * rows + row;
        out[at]               = to_bf(ld(a + at) + bfr(value));
    }
};

struct ClsmOutput {
    bf16* out;
    const bf16* go;
    const float* base_scale;
    int rows;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        const std::int64_t at = static_cast<std::int64_t>(token) * rows + row;
        const float g         = bfr(ld(go + at) * (base_scale[row] + 0.5F * tanhf(bfr(value))));
        out[at]               = to_bf(ld(out + at) + g);
    }
};

struct SwiGluFinish {
    template <class Output>
    __device__ __forceinline__ void apply_pair(Output output, int row, int token, float gate, float up) const {
        output.store(row, token, dspine2_detail::silu(bfr(gate)) * bfr(up));
    }
};

// ---- Q8: the runtime-shape schedules, and [2048, 512]'s register-streamed ones -------------------------------------------

struct Shape {
    std::int32_t n, k;
};
// Auxiliary and adapter down; adapter, CLSM, read and innovation up; innovation down.
constexpr std::array kQ8Shapes{Shape{512, 10240}, Shape{256, 2048}, Shape{2048, 256}, Shape{2048, 128},
                               Shape{2048, 384},  Shape{384, 2560}, Shape{2048, 512}};

template <int MaxCols>
using Stream512 = detail::Q8A16StreamSchedule<512, 4, 1, 4, MaxCols, MaxCols, detail::Q8StreamX::Shared, 2>;

template <class Output>
void q8_launch(const Tensor& x, const Weight& w, Output output, cudaStream_t stream) {
    const auto p = detail::q8_linear_operands(x, w);
    const detail::LinearIdentityEpilogue identity{};
    if (w.n == 2048 && w.k == 512) {
        if (p.tokens <= 4) {
            detail::launch_q8_a16_stream<Stream512<4>>(p, output, identity, stream);
        } else {
            detail::launch_q8_a16_stream<Stream512<8>>(p, output, identity, stream);
        }
        return;
    }
    if (p.tokens <= 4) {
        detail::launch_q8_a16_simt<detail::q8_instances::SimtR8T4>(p, output, identity, stream);
    } else if (p.tokens <= 8) {
        detail::launch_q8_a16_simt<detail::q8_instances::SimtR8T8>(p, output, identity, stream);
    } else {
        detail::launch_q8_a16_mma<detail::q8_instances::MmaR32T64>(p, output, identity, stream);
    }
}

// ---- NVFP4: the drafter shapes' ladder (ops/linear/nvfp4/shapes) ----------------------------------------------------------

using Gemv = detail::Nvfp4A16GemvSchedule<8, 2, 16, 4, detail::Nvfp4ScaleAccess::StagedRaw,
                                          detail::Nvfp4CodeCache::Default, 2>;
using Simt2 = detail::Nvfp4A16SimtSchedule<4, 1, 2, 16, 2, 1, detail::Nvfp4SimtActivationAccess::TokenPacked,
                                           detail::Nvfp4ScaleAccess::Direct, detail::Nvfp4CodeCache::Default, 1,
                                           detail::Nvfp4SimtBlockOrder::RowsContiguous, 1>;

// One column of the tail's [4096, 6144]: two warps split a row's K, each holding a gate row and its up row. Against the
// GEMV it took 10 us off a one-lane proposal of seven steps (1219 to 1209 us, RTX 5090, 2026-12-19).
using Simt1 = detail::Nvfp4A16SimtSchedule<8, 2, 2, 16, 1, 4, detail::Nvfp4SimtActivationAccess::TokenPacked,
                                           detail::Nvfp4ScaleAccess::Direct, detail::Nvfp4CodeCache::Default, 1,
                                           detail::Nvfp4SimtBlockOrder::RowsContiguous, 2>;

template <int K, class Output, class Epilogue, class SimtRows, class TileRows>
void nvfp4_launch(const Tensor& x, const Weight& w, Output output, Epilogue epilogue, SimtRows simt_rows,
                  TileRows tile_rows, cudaStream_t stream) {
    using namespace detail;
    const auto p      = nvfp4_a16_operands(x, w);
    const auto sliced = [&]<class Schedule>() {
        launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Schedule, K>>(p, output, epilogue, stream, tile_rows);
    };
    if (p.tokens == 1) {
        if constexpr (K == 6144) {
            launch_nvfp4_a16_simt<Nvfp4ScheduleInstance<Simt1, K, 1, true>>(p, output, epilogue, stream, simt_rows);
        } else {
            launch_nvfp4_a16_gemv<Nvfp4ScheduleInstance<Gemv, K>>(p, output, epilogue, stream, simt_rows);
        }
    } else if (p.tokens == 2) {
        launch_nvfp4_a16_simt<Nvfp4ScheduleInstance<Simt2, K, 2, true>>(p, output, epilogue, stream, simt_rows);
    } else if (p.tokens <= 8) {
        sliced.template operator()<Nvfp4SlicedInstance<8, 8, 2>>();
    } else if constexpr (K == 2048 && TileRows::kPaired) {
        // The layers' MLP: 7 columns a lane.
        if (p.tokens <= 16) {
            sliced.template operator()<Nvfp4SlicedInstance<16, 8, 2>>();
        } else if (p.tokens <= 24) {
            sliced.template operator()<Nvfp4SlicedInstance<32, 8, 1>>();
        } else if (p.tokens <= 32) {
            sliced.template operator()<Nvfp4SlicedInstance<32, 4, 2>>();
        } else if (p.tokens <= 48) {
            sliced.template operator()<Nvfp4SlicedInstance<32, 2, 2>>();
        } else {
            sliced.template operator()<Nvfp4SlicedInstance<64, 2, 2>>();
        }
    }
}

bool nvfp4_fused(const Weight& w, std::int32_t columns, Kind kind) {
    switch (kind) {
    case Kind::Silu: return w.n == 3072 && w.k == 4096 && columns <= 8;  // the slots' down projection
    case Kind::Add: return w.n == 2048 && w.k == 2048 && columns <= 8;   // the tail's output projection
    case Kind::SwiGlu:
        return (w.n == 12288 && w.k == 2048 && columns <= 64) || (w.n == 4096 && w.k == 6144 && columns <= 8);
    default: return false;
    }
}

} // namespace

bool dspine2_linear_fused(const Weight& w, std::int32_t columns, DSpine2Finish::Kind kind) noexcept {
    if (columns < 1) return false;
    if (w.qtype == QType::NVFP4) return nvfp4_fused(w, columns, kind);
    if (w.qtype != QType::Q8_G32_FP16 || w.layout != QuantLayout::RowSplit || kind == Kind::SwiGlu) return false;
    const bool shape = std::any_of(kQ8Shapes.begin(), kQ8Shapes.end(),
                                   [&](const Shape& s) { return s.n == w.n && s.k == w.k; });
    return shape && columns <= (w.k == 512 ? 8 : 64);
}

void dspine2_linear(const Tensor& x, const Weight& w, const DSpine2Finish& finish, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "dspine2_linear";
    const std::int32_t N     = x.ne[1];
    need(dspine2_linear_fused(w, N, finish.kind), op, "no fused route takes this weight, width and finish");
    const bool paired             = finish.kind == Kind::SwiGlu;
    const std::int32_t rows       = paired ? w.n / 2 : w.n;
    const std::int64_t elements   = static_cast<std::int64_t>(rows) * N;
    need(is(x, DType::BF16, static_cast<std::int64_t>(w.k) * N) && is(out, DType::BF16, elements), op,
         "x must be BF16 [K, N] and out BF16 of the finished rows");
    need(finish.groups >= 1 && w.n % finish.groups == 0 && (finish.kind == Kind::Silu || finish.groups == 1), op,
         "only a SiLU regroups its rows");
    need((finish.kind == Kind::Add || finish.kind == Kind::Clsm) == (finish.a != nullptr) &&
             (finish.a == nullptr || is(*finish.a, DType::BF16, elements)),
         op, "an add takes its addend and the CLSM gate its gated values, BF16 [N rows, N]");
    need((finish.kind == Kind::Clsm) == (finish.base_scale != nullptr) &&
             (finish.base_scale == nullptr || is(*finish.base_scale, DType::FP32, rows)),
         op, "the CLSM gate takes its FP32 base scale a row");
    auto* o       = static_cast<bf16*>(out.data);
    const auto* a = finish.a != nullptr ? static_cast<const bf16*>(finish.a->data) : nullptr;
    const SiluOutput silu_out{o, w.n / finish.groups, N};
    const AddOutput add_out{o, a, rows};
    if (w.qtype == QType::Q8_G32_FP16) {
        switch (finish.kind) {
        case Kind::Silu: q8_launch(x, w, silu_out, stream); return;
        case Kind::Add: q8_launch(x, w, add_out, stream); return;
        default:
            q8_launch(x, w, ClsmOutput{o, a, static_cast<const float*>(finish.base_scale->data), rows}, stream);
            return;
        }
    }
    const detail::LinearIdentityEpilogue identity{};
    const detail::Nvfp4IdentityRows plain{};
    const detail::LinearBf16Output product{o, rows};
    const detail::Nvfp4SwiGluRows<1> pair_rows{};
    const detail::Nvfp4SwiGluRows<8> pair_tiles{};
    if (finish.kind == Kind::Silu) {
        nvfp4_launch<4096>(x, w, silu_out, identity, plain, plain, stream);
    } else if (finish.kind == Kind::Add) {
        nvfp4_launch<2048>(x, w, add_out, identity, plain, plain, stream);
    } else if (w.k == 2048) {
        nvfp4_launch<2048>(x, w, product, SwiGluFinish{}, pair_rows, pair_tiles, stream);
    } else {
        nvfp4_launch<6144>(x, w, product, SwiGluFinish{}, pair_rows, pair_tiles, stream);
    }
}

} // namespace infernix::ops
