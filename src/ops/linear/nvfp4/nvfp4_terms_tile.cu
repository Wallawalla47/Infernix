// nvfp4_terms_tile.h: the encoder's launch and the tiles of Muse Glimmer 1.5's MLP with two 4-bit terms.

#include "ops/linear/nvfp4/nvfp4_terms_tile.cuh"

#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_operands.h"
#include "ops/linear/nvfp4/nvfp4_static_a4.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

using Slices = Nvfp4TileSlices;

template <int K, bool Reciprocal>
__global__ void __launch_bounds__(256) encode_kernel(const __nv_bfloat16* x, Nvfp4TermRecords to, float fixed) {
    pdl::enter();
    const int column = static_cast<int>(blockIdx.x);
    encode_nvfp4_term_record<K, Reciprocal>(to, column, fixed, x + static_cast<std::int64_t>(column) * K);
}

template <class Shape, class Finish>
void launch(const Nvfp4TileOperands& p, const Finish& finish, cudaStream_t stream) {
    static constexpr auto kernel = nvfp4_terms_tile_kernel<Shape, Finish>;
    launch_nvfp4_tile<Shape, Finish::kPaired, kernel>(p, stream, p, finish);
}

// The tiles, fastest by width in a CUDA graph of whole layers under steady load (RTX 5090, 27 December 2026; bring-up document, section 5.6). One block an SM. The
// slices are part of the arithmetic: one count a matrix at every width, an even number of chunks each.
// Gate and up [2 x 19968, 6656], one slice. The narrowest takes 128 registers a thread, half an SM's for its eight warps: with eight idle ones all of them.
template <int TB, int Stages>
using GateUpTile = Nvfp4TermsShape<TB, 4, 1, Slices::Beside, 8, Stages, TB == 1 ? 8 : 0>;
template <class Finish>
void gate_up(const Nvfp4TileOperands& p, const Finish& finish, cudaStream_t stream) {
    if (p.tokens <= 16) { return launch<GateUpTile<1, 6>>(p, finish, stream); }
    if (p.tokens <= 32) { return launch<GateUpTile<2, 4>>(p, finish, stream); }
    if (p.tokens <= 48) { return launch<GateUpTile<3, 4>>(p, finish, stream); }
    if (p.tokens <= 64) { return launch<GateUpTile<4, 4>>(p, finish, stream); }
    if (p.tokens <= 96) { return launch<GateUpTile<6, 4>>(p, finish, stream); }
    launch<GateUpTile<8, 3>>(p, finish, stream);
}
// Down [6656, 19968], three slices.
template <int TB, int Stages>
using DownTile = Nvfp4TermsShape<TB, 2, 3, Slices::Apart, 8, Stages>;
void down(const Nvfp4TileOperands& p, const Nvfp4TermsLinear& finish, cudaStream_t stream) {
    if (p.tokens <= 16) { return launch<Nvfp4TermsShape<1, 1, 3, Slices::Beside, 5, 4>>(p, finish, stream); }
    if (p.tokens <= 32) { return launch<DownTile<2, 4>>(p, finish, stream); }
    if (p.tokens <= 48) { return launch<DownTile<3, 4>>(p, finish, stream); }
    if (p.tokens <= 64) { return launch<DownTile<4, 4>>(p, finish, stream); }
    if (p.tokens <= 96) { return launch<DownTile<6, 4>>(p, finish, stream); }
    launch<DownTile<8, 3>>(p, finish, stream);
}

bool aligned(const void* p, std::uintptr_t to) { return p != nullptr && reinterpret_cast<std::uintptr_t>(p) % to == 0; }
bool is(const Weight& w, int n, int k) { return w.n == n && w.k == k; }

void check(const Nvfp4TermRecords& x, const Weight& w, int tokens) {
    if ((w.qtype != QType::NVFP4 && w.qtype != QType::NVFP4_MUL) || w.layout != QuantLayout::BlockScaleK16M128x4 || !aligned(w.qdata, 16) || !aligned(w.scales, 16) || tokens <= 0 ||
        !aligned(x.x, 256) || !aligned(x.inverse, 4) || x.stride < tokens || x.stride % 16 != 0) {
        throw std::invalid_argument("nvfp4 term tiles: a block-scaled matrix and records with their stride");
    }
}

Nvfp4TileOperands operands(const Nvfp4TermRecords& x, const Weight& w, int rows, int first, int tokens, float scale, const Nvfp4F16Join& join, bool ready = false) {
    return {x.x + static_cast<std::int64_t>(first) * kNvfp4TermRecordBytes,
            static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales),
            rows,
            w.k,
            tokens,
            x.stride,
            nvfp4_a16_alpha(w) / scale,
            w.streamed,
            join.parts,
            join.arrivals,
            // Every gate and up launch clears and sets its words, also where nothing waits for them.
            ready ? join.arrivals + kNvfp4F16Arrivals / 2 : nullptr};
}

} // namespace

void encode_nvfp4_term_records(const Tensor& x, const Nvfp4TermRecords& to, float fixed, cudaStream_t stream) {
    const int k = x.ne[0], tokens = x.ne[1];
    if (x.dtype != DType::BF16 || !x.is_contiguous() || !aligned(x.data, 16) || (k != 6656 && k != 19968) || tokens <= 0 || x.ne[2] != 1 || x.ne[3] != 1 || !aligned(to.x, 256) ||
        !aligned(to.inverse, 4) || to.stride < tokens || to.stride % 16 != 0 || !(fixed >= 0.F)) {
        throw std::invalid_argument("nvfp4 term tiles: BF16 columns of 6656 or 19968 values and room for them");
    }
    CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<unsigned>(tokens)), dim3(256), 0, stream}, k == 6656 ? encode_kernel<6656, false> : encode_kernel<19968, true>,
                                    static_cast<const __nv_bfloat16*>(x.data), to, fixed));
}

void linear_nvfp4_term_records(const Nvfp4TermRecords& x, const Weight& w, Tensor& y, const Nvfp4F16Join& join, cudaStream_t stream) {
    const int tokens = y.ne[1];
    check(x, w, tokens);
    if (y.dtype != DType::BF16 || !y.is_contiguous() || !aligned(y.data, 4) || y.ne[0] != w.n || y.ne[2] != 1 || y.ne[3] != 1 || !join.parts || !join.arrivals) {
        throw std::invalid_argument("nvfp4 term tiles: a BF16 output and the slices' join");
    }
    for (int first = 0; first < tokens; first += kNvfp4TermTileTokens) {
        const Nvfp4TileOperands p = operands(x, w, w.n, first, std::min(kNvfp4TermTileTokens, tokens - first), 1.F, join);
        const Nvfp4TermsLinear out{x.inverse + first, static_cast<__nv_bfloat16*>(y.data) + static_cast<std::int64_t>(first) * w.n};
        if (is(w, 39936, 6656)) {
            gate_up(p, out, stream);
        } else if (is(w, 6656, 19968)) {
            down(p, out, stream);
        } else {
            throw std::invalid_argument("nvfp4 term tiles: no tile for this matrix");
        }
    }
}

void rounded_mlp_nvfp4_term_records(const Nvfp4TermRecords& x, const Weight& gate_up_weight, const Weight& down_weight, const Nvfp4TermRecords& product, Tensor& out,
                                    const Nvfp4F16Join& join, cudaStream_t stream) {
    const int tokens = out.ne[1];
    check(x, gate_up_weight, tokens), check(product, down_weight, std::min(tokens, kNvfp4TermTileTokens));
    if (!is(gate_up_weight, 39936, 6656) || !is(down_weight, 6656, 19968) || out.dtype != DType::BF16 || !out.is_contiguous() || !aligned(out.data, 4) || out.ne[0] != 6656 || !join.parts ||
        !join.arrivals) {
        throw std::invalid_argument("nvfp4 term tiles: Muse Glimmer 1.5's gate and up, its down projection and the join");
    }
    const float scale = nvfp4_static_terms_scale(down_weight);
    for (int first = 0; first < tokens; first += kNvfp4TermTileTokens) {
        const int count = std::min(kNvfp4TermTileTokens, tokens - first);
        gate_up(operands(x, gate_up_weight, 19968, first, count, 1.F, join, true), Nvfp4TermsGateUp{x.inverse + first, product, scale}, stream);
        down(operands(product, down_weight, 6656, 0, count, scale, join, true), Nvfp4TermsLinear{nullptr, static_cast<__nv_bfloat16*>(out.data) + static_cast<std::int64_t>(first) * 6656}, stream);
    }
}

} // namespace infernix::ops::detail
