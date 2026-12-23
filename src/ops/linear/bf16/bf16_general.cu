#include "ops/linear/bf16/bf16_general.cuh"
#include "ops/linear/bf16/bf16_invariant.cuh"
#include "core/device.h"
#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/bf16/bf16_shapes.h"
#include "ops/linear/bf16/bf16_skinny.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {
namespace {

constexpr std::int32_t kSkinnyMaxTokens = 8;
// The column-invariant route's launch width: the skinny GEMV's widest instance.
constexpr std::int32_t kSkinnyInvariantColumns = 16;

constexpr std::int32_t kSkinnySmallNRows    = 256;
constexpr std::int32_t kSkinnySmallNPreload = 16; // chunks per lane: K <= 4096
// K <= 4608 (Inkling 2's message-gate downs [64, 4608]): the default instance would give them 4 CTAs. A separate
// instance, so the shapes above keep theirs.
constexpr std::int32_t kSkinnySmallNPreloadWide = 18;
// Mistral 5's read-outs [3072, 768] and [3072, 1536] in BF16: each follows a kernel of a few blocks on its block's critical
// path (shapes/mistral5.cu holds the Q8 pair), so its weights leave before that kernel ends.
constexpr std::int32_t kReadOutRows = 3072, kReadOutPreload = 6;

template <int Tokens>
void bf16_skinny_gemv(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    if (weight.n <= kSkinnySmallNRows && weight.k <= 8 * 32 * kSkinnySmallNPreload) {
        launch_bf16_skinny_gemv<Tokens, 2, 1, kSkinnySmallNPreload>(x, weight, out, stream);
    } else if (weight.n <= kSkinnySmallNRows && weight.k <= 8 * 32 * kSkinnySmallNPreloadWide) {
        launch_bf16_skinny_gemv<Tokens, 2, 1, kSkinnySmallNPreloadWide>(x, weight, out, stream);
    } else if (weight.n == kReadOutRows && weight.k <= 8 * 32 * kReadOutPreload && out.dtype == DType::BF16) {
        launch_bf16_skinny_gemv<Tokens, 8, 2, kReadOutPreload, true>(x, weight, out, stream);
    } else {
        launch_bf16_skinny_gemv<Tokens, 8, 2, 0>(x, weight, out, stream);
    }
}

// Calls of 1 to kSkinnyInvariantColumns columns (wider calls never reach it: the runtime-shape route sends them to the
// chain or the GEMM, the column-invariant route launches them in pieces of at most that many).
void bf16_skinny_dispatch(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    switch (x.ne[1]) {
    case 1: return bf16_skinny_gemv<1>(x, weight, out, stream);
    case 2: return bf16_skinny_gemv<2>(x, weight, out, stream);
    case 3: return bf16_skinny_gemv<3>(x, weight, out, stream);
    case 4: return bf16_skinny_gemv<4>(x, weight, out, stream);
    case 5: return bf16_skinny_gemv<5>(x, weight, out, stream);
    case 6: return bf16_skinny_gemv<6>(x, weight, out, stream);
    case 7: return bf16_skinny_gemv<7>(x, weight, out, stream);
    case 8: return bf16_skinny_gemv<8>(x, weight, out, stream);
    case 9: return bf16_skinny_gemv<9>(x, weight, out, stream);
    case 10: return bf16_skinny_gemv<10>(x, weight, out, stream);
    case 11: return bf16_skinny_gemv<11>(x, weight, out, stream);
    case 12: return bf16_skinny_gemv<12>(x, weight, out, stream);
    case 13: return bf16_skinny_gemv<13>(x, weight, out, stream);
    case 14: return bf16_skinny_gemv<14>(x, weight, out, stream);
    case 15: return bf16_skinny_gemv<15>(x, weight, out, stream);
    default: return bf16_skinny_gemv<16>(x, weight, out, stream);
    }
}

// Runtime-shape bf16 GEMM used for every linear projection the specialised bf16 kernels do not
// tile. x is [tokens, k], weight is [n, k] row-major, and out is [tokens, n] token-major, matching
// the contiguous layout the specialised kernels produce.
void bf16_general_gemm(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const std::int32_t N = weight.n;
    const std::int32_t K = weight.k;
    const std::int32_t T = x.ne[1];
    const dim3 grid(static_cast<unsigned>((N + kTileN - 1) / kTileN),
                    static_cast<unsigned>((T + kTileT - 1) / kTileT));
    const auto* xs = static_cast<const __nv_bfloat16*>(x.data);
    const auto* ws = static_cast<const __nv_bfloat16*>(weight.qdata);
    if (out.dtype == DType::FP32) {
        bf16_general_gemm_kernel<<<grid, kThreads, 0, stream>>>(xs, ws, static_cast<float*>(out.data), N, K, T);
    } else {
        bf16_general_gemm_kernel<<<grid, kThreads, 0, stream>>>(xs, ws, static_cast<__nv_bfloat16*>(out.data), N,
                                                                K, T);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Calls of 9 to 64 columns: the chain kernel (the tile's bits) where it applies, else the tile.
void bf16_general_chain(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const std::int32_t T = x.ne[1];
    const bool chain = T <= kChainMaxTokens && out.dtype == DType::BF16 && weight.n <= kChainMaxRows && weight.k % 8 == 0 &&
                       reinterpret_cast<std::uintptr_t>(weight.qdata) % 16 == 0 &&
                       reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0;
    if (!chain) {
        bf16_general_gemm(x, weight, out, stream);
        return;
    }
    const std::int32_t shift = T <= 16 ? 4 : (T <= 32 ? 5 : 6);
    const std::int32_t rows  = kChainThreads >> shift;
    const dim3 grid(static_cast<unsigned>((weight.n + rows - 1) / rows));
    bf16_general_chain_kernel<<<grid, kChainThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.qdata),
        static_cast<__nv_bfloat16*>(out.data), weight.n, weight.k, T, shift);
    CUDA_CHECK(cudaGetLastError());
}

// Decode-sized calls stream each weight row once when the rows can be read in 16-byte chunks.
void bf16_general_small(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const bool vector = weight.k % 8 == 0 && reinterpret_cast<std::uintptr_t>(weight.qdata) % 16 == 0 &&
                        reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0;
    if (vector) {
        bf16_skinny_dispatch(x, weight, out, stream);
    } else {
        bf16_general_gemm(x, weight, out, stream);
    }
}

// At Nano's measured shapes run many column tiles in one grid. Preserve
// the skinny GEMV's lane ownership, FMA sequence and XOR reduction order.
// The sweep in bench/ops/bf16_flash_next_sweep.cu --invariant-only
// compared all output words through 16K on an RTX 5090 (2026-12-19).
// Other shapes still launch at most 16 columns at once. Rows that cannot
// use 16-byte loads take the one-column fallback, as linear() would.
void bf16_column_invariant(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const bool vector = weight.k % 8 == 0 && reinterpret_cast<std::uintptr_t>(weight.qdata) % 16 == 0 &&
                        reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0;
    const std::int32_t columns = x.ne[1], step = vector ? kSkinnyInvariantColumns : 1;
    if (vector && columns > kSkinnyInvariantColumns && columns <= 16384 && out.dtype == DType::BF16) {
        const int n = weight.n, k = weight.k;
        if ((k == 3072 && (n == 96 || n == 132 || n == 768 || n == 18432)) ||
            (n == 3072 && (k == 768 || k == 1536))) {
            if (n == 18432 && columns > 64) {
                return launch_bf16_prompt_grid<16, 4, 4, 8, true>(x, weight, out, stream);
            }
            if ((n == 768 && columns <= 39) || (n == 96 && columns <= 1024) || (n == 132 && columns <= 256)) {
                return launch_bf16_prompt_grid<4, 8, 4, 8, true>(x, weight, out, stream);
            }
            return launch_bf16_prompt_grid<8, 8, 4, 8, true>(x, weight, out, stream);
        }
    }
    for (std::int32_t first = 0; first < columns; first += step) {
        const std::int32_t n = std::min(step, columns - first);
        const Tensor part_x  = x.slice(1, first, n);
        Tensor part_out      = out.slice(1, first, n);
        bf16_general_small(part_x, weight, part_out, stream);
    }
}

} // namespace

[[nodiscard]] Bf16Launch select_bf16_general_launch(std::int32_t tokens) {
    if (tokens <= kSkinnyMaxTokens) { return &bf16_general_small; }
    return tokens <= kChainMaxTokens ? &bf16_general_chain : &bf16_general_gemm;
}

[[nodiscard]] Bf16Launch bf16_column_invariant_launch() { return &bf16_column_invariant; }

} // namespace infernix::ops::detail
