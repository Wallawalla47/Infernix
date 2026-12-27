// nvfp4_f16.h: the encoder's launch and the tiles of Muse Glimmer 1.5's MLP.

#include "ops/linear/nvfp4/nvfp4_f16_tile.cuh"

#include "core/device.h"
#include "ops/common/dynamic_shared.cuh"
#include "ops/linear/nvfp4/nvfp4_operands.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

using Slices = Nvfp4F16Slices;

__global__ void __launch_bounds__(256) encode_kernel(const __nv_bfloat16* x, Nvfp4F16Columns to, int k) {
    pdl::enter();
    const int column = static_cast<int>(blockIdx.x);
    for (int i = static_cast<int>(threadIdx.x) * 2; i < k; i += 512) {
        const __nv_bfloat162 pair = *reinterpret_cast<const __nv_bfloat162*>(x + static_cast<std::int64_t>(column) * k + i);
        store_nvfp4_f16_pair(to, i, column, __low2float(pair), __high2float(pair));
    }
}

template <class Shape, class Finish>
void launch(const Nvfp4F16Operands& p, const Finish& finish, cudaStream_t stream) {
    static constexpr auto kernel = nvfp4_f16_tile_kernel<Shape, Finish>;
    // Two blocks on an SM would run at half speed while other SMs idle: more than half its shared memory keeps a second one off.
    constexpr int kAlone = 52 * 1024;
    const int bytes      = prepare_dynamic_shared<(Shape::kSharedBytes > kAlone ? Shape::kSharedBytes : kAlone), kernel, true>();
    constexpr int rows           = Shape::Units * 8 * (Finish::kPaired ? Shape::R / 2 : Shape::R);
    const dim3 grid(static_cast<unsigned>((p.rows + rows - 1) / rows), static_cast<unsigned>((p.tokens + Shape::kTokens - 1) / Shape::kTokens),
                    Shape::kJoin == Slices::Apart ? Shape::Slices : 1);
    CUDA_CHECK(pdl::launch_consumer({grid, dim3(Shape::kThreads), static_cast<std::size_t>(bytes), stream}, kernel, p, finish));
}

// The tiles, fastest by width in a CUDA graph of whole layers under steady load, when the clock has settled at the board's power limit; neither alone nor cold
// (RTX 5090, 27 December 2026; bring-up document, section 5.6). One block an SM. The slices are part of the arithmetic: one count a matrix at every width, an
// even number of chunks each.
// Gate and up [2 x 19968, 6656], one slice.
template <int TB, int R, int Stages>
using GateUpTile = Nvfp4F16Shape<TB, R, 1, Slices::Beside, 32 / R, Stages>;
template <class Finish>
void gate_up(const Nvfp4F16Operands& p, const Finish& finish, cudaStream_t stream) {
    if (p.tokens <= 16) { return launch<GateUpTile<1, 2, 6>>(p, finish, stream); }
    if (p.tokens <= 32) { return launch<GateUpTile<2, 4, 4>>(p, finish, stream); }
    if (p.tokens <= 48) { return launch<GateUpTile<3, 4, 4>>(p, finish, stream); }
    if (p.tokens <= 64) { return launch<GateUpTile<4, 4, 3>>(p, finish, stream); }
    if (p.tokens <= 96) { return launch<GateUpTile<6, 2, 3>>(p, finish, stream); }
    launch<GateUpTile<8, 2, 3>>(p, finish, stream);
}
// Down [6656, 19968], three slices.
template <int TB, int Stages>
using DownTile = Nvfp4F16Shape<TB, 2, 3, Slices::Apart, 8, Stages>;
void down(const Nvfp4F16Operands& p, const Nvfp4F16Linear& finish, cudaStream_t stream) {
    if (p.tokens <= 16) { return launch<Nvfp4F16Shape<1, 1, 3, Slices::Beside, 5, 4>>(p, finish, stream); }
    if (p.tokens <= 32) { return launch<DownTile<2, 4>>(p, finish, stream); }
    if (p.tokens <= 48) { return launch<DownTile<3, 4>>(p, finish, stream); }
    if (p.tokens <= 64) { return launch<DownTile<4, 4>>(p, finish, stream); }
    if (p.tokens <= 96) { return launch<DownTile<6, 3>>(p, finish, stream); }
    launch<DownTile<8, 3>>(p, finish, stream);
}

bool aligned(const void* p, std::uintptr_t to) { return p != nullptr && reinterpret_cast<std::uintptr_t>(p) % to == 0; }
bool is(const Weight& w, int n, int k) { return w.n == n && w.k == k; }

void check(const Nvfp4F16Columns& x, const Weight& w, int tokens) {
    if ((w.qtype != QType::NVFP4 && w.qtype != QType::NVFP4_MUL) || w.layout != QuantLayout::BlockScaleK16M128x4 || !aligned(w.qdata, 16) || !aligned(w.scales, 16) || tokens <= 0 ||
        !aligned(x.x, 256) || x.stride < tokens || x.stride % 16 != 0 || !(x.unit > 0.F) || !std::isfinite(1.F / x.unit)) {
        throw std::invalid_argument("nvfp4 f16: a block-scaled matrix and columns with their stride and unit");
    }
}

Nvfp4F16Operands operands(const Nvfp4F16Columns& x, const Weight& w, int rows, int first, int tokens, const Nvfp4F16Join& join, bool ready = false) {
    return {x.x + static_cast<std::int64_t>(first) * kNvfp4F16Chunk,
            static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales),
            rows,
            w.k,
            tokens,
            x.stride,
            nvfp4_a16_alpha(w) * 256.F / x.unit,
            w.streamed,
            join.parts,
            join.arrivals,
            ready ? join.arrivals + kNvfp4F16Arrivals / 2 : nullptr};
}

} // namespace

std::size_t nvfp4_f16_parts_bytes(std::int32_t tokens) noexcept {
    return static_cast<std::size_t>(std::min(tokens, kNvfp4F16Tokens)) * 3 * 6656 * sizeof(float); // the down projection's
}

float nvfp4_f16_calibrated_unit(const Weight& w) {
    if (!(w.input_scale > 0.F) || !std::isfinite(1.F / w.input_scale)) { throw std::invalid_argument("nvfp4 f16: a matrix without a calibrated input scale"); }
    // The release's scale takes the largest value to 6 * 448 times itself.
    return nvfp4_f16_bounded_unit(6.F * 448.F * w.input_scale) / 16.F;
}
float nvfp4_f16_bounded_unit(float bound) {
    if (!(bound > 0.F) || !std::isfinite(1.F / bound)) { throw std::invalid_argument("nvfp4 f16: no bound of the columns' values"); }
    return std::exp2(std::floor(std::log2(kNvfp4F16Bound / (2.F * bound))));
}

void encode_nvfp4_f16_columns(const Tensor& x, const Nvfp4F16Columns& to, cudaStream_t stream) {
    const int k = x.ne[0], tokens = x.ne[1];
    if (x.dtype != DType::BF16 || !x.is_contiguous() || !aligned(x.data, 4) || k <= 0 || k % kNvfp4F16Chunk != 0 || tokens <= 0 || x.ne[2] != 1 || x.ne[3] != 1 || !aligned(to.x, 256) ||
        to.stride < tokens || to.stride % 16 != 0 || !(to.unit > 0.F)) {
        throw std::invalid_argument("nvfp4 f16: BF16 columns of whole 128-value chunks and room for them");
    }
    CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<unsigned>(tokens)), dim3(256), 0, stream}, encode_kernel, static_cast<const __nv_bfloat16*>(x.data), to, k));
}

void linear_nvfp4_f16(const Nvfp4F16Columns& x, const Weight& w, Tensor& y, const Nvfp4F16Join& join, cudaStream_t stream) {
    const int tokens = y.ne[1];
    check(x, w, tokens);
    if (y.dtype != DType::BF16 || !y.is_contiguous() || !aligned(y.data, 4) || y.ne[0] != w.n || y.ne[2] != 1 || y.ne[3] != 1 || !join.parts || !join.arrivals) {
        throw std::invalid_argument("nvfp4 f16: a BF16 output and the slices' join");
    }
    for (int first = 0; first < tokens; first += kNvfp4F16Tokens) {
        const Nvfp4F16Operands p = operands(x, w, w.n, first, std::min(kNvfp4F16Tokens, tokens - first), join);
        const Nvfp4F16Linear out{static_cast<__nv_bfloat16*>(y.data) + static_cast<std::int64_t>(first) * w.n};
        if (is(w, 39936, 6656)) {
            gate_up(p, out, stream);
        } else if (is(w, 6656, 19968)) {
            down(p, out, stream);
        } else {
            throw std::invalid_argument("nvfp4 f16: no tile for this matrix");
        }
    }
}

void rounded_mlp_nvfp4_f16(const Nvfp4F16Columns& x, const Weight& gate_up_weight, const Weight& down_weight, const Nvfp4F16Columns& product, Tensor& out, const Nvfp4F16Join& join,
                           cudaStream_t stream) {
    const int tokens = out.ne[1];
    check(x, gate_up_weight, tokens), check(product, down_weight, std::min(tokens, kNvfp4F16Tokens));
    if (!is(gate_up_weight, 39936, 6656) || !is(down_weight, 6656, 19968) || out.dtype != DType::BF16 || !out.is_contiguous() || !aligned(out.data, 4) || out.ne[0] != 6656 || !join.parts ||
        !join.arrivals) {
        throw std::invalid_argument("nvfp4 f16: Muse Glimmer 1.5's gate and up, its down projection and the join");
    }
    for (int first = 0; first < tokens; first += kNvfp4F16Tokens) {
        const int count = std::min(kNvfp4F16Tokens, tokens - first);
        gate_up(operands(x, gate_up_weight, 19968, first, count, join, true), Nvfp4F16GateUp{product}, stream);
        down(operands(product, down_weight, 6656, 0, count, join, true), Nvfp4F16Linear{static_cast<__nv_bfloat16*>(out.data) + static_cast<std::int64_t>(first) * 6656}, stream);
    }
}

} // namespace infernix::ops::detail
