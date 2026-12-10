#include "ops/gdn_input_proj/q8/q8_gdn_conv_prefill.h"

#include "ops/gdn_input_proj/q8/q8_gdn_conv_prefill.cuh"
#include "ops/linear/q8/q8_dual_int8_encode.cuh"
#include "ops/linear/q8/q8_dual_int8_linear.cuh"
#include "ops/linear/q8/q8_dual_int8_ops.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

constexpr std::int32_t kRows = kQ8GdnConvRows;
// One launch slice of the GEMM (token_slices.h): the seams assume the call is one slice.
constexpr std::int32_t kMaxTokens = Q8DualInt8Tile::BN * kCudaGridYLimit;

// The scratch the epilogue stages a tile in is the ring: both tiles' stages must hold it.
template <class Tile, int Limbs>
constexpr bool tile_fits() {
    return kQ8GdnConvTileStride * Tile::BN * static_cast<int>(sizeof(__nv_bfloat16)) <=
           Q8DualInt8LinearRing<Tile, Limbs>::kBarrierOffset;
}
static_assert(tile_fits<Q8DualInt8Tile, 1>() && tile_fits<Q8DualInt8Tile, 2>() && tile_fits<Q8DualInt8TailTile, 1>() &&
              tile_fits<Q8DualInt8TailTile, 2>());

[[nodiscard]] Q8GdnConvTiles tiles_of(std::int32_t tokens, int forced_tail = -1) {
    const int tail = forced_tail >= 0 ? std::min<int>(forced_tail, tokens) : q8_dual_int8_tail_tokens(kRows, tokens);
    if (tail > 0 && (tokens - tail) % kQ8GdnConvLargeTile != 0) {
        throw std::invalid_argument("q8 GDN conv prefill: the large tiles must be whole");
    }
    return {tokens, tokens - tail};
}

[[nodiscard]] std::size_t rim_offset(std::int32_t padded_k, std::int32_t tokens, int limbs) {
    return (q8_dual_int8_planes_bytes(padded_k, tokens, limbs) + 255) / 256 * 256;
}

template <int Limbs>
void run(const Q8LinearOperands& operands, const Q8GdnConvPrefillBuffers& buffers, unsigned char* workspace,
         cudaStream_t stream, int forced_tail, const LoraAddend* lora) {
    const Q8GdnConvTiles tiles = tiles_of(operands.tokens, forced_tail);
    const Q8DualInt8Planes planes = carve_q8_dual_int8_planes(workspace, operands.padded_k, operands.tokens, Limbs);
    auto* rim = reinterpret_cast<__nv_bfloat16*>(workspace + rim_offset(operands.padded_k, operands.tokens, Limbs));
    launch_q8_dual_int8_encode<Limbs>(operands.x, operands.k, operands.padded_k, operands.tokens, planes, stream);
    const Q8GdnConvOutput output{{reinterpret_cast<__nv_bfloat162*>(buffers.q), reinterpret_cast<__nv_bfloat162*>(buffers.k),
                                  reinterpret_cast<__nv_bfloat162*>(buffers.v)},
                                 buffers.z};
    const Q8GdnConvPrefillEpilogue epilogue{buffers.conv_weight, rim, tiles};
    if (lora != nullptr && lora->present()) {
        // The q/k/v and z rows' term after the projection's rounding, before the convolution reads the tile.
        if constexpr (Limbs == 2) {
            with_lora_rounded_term(*lora, [&](auto term) {
                const LoraRoundedEpilogue<Q8GdnConvPrefillEpilogue, decltype(term)> adapted{epilogue, term};
                launch_q8_dual_int8_linear<Limbs>(operands, planes.view(), output, adapted, stream, forced_tail);
            });
        } else {
            throw std::invalid_argument("q8 GDN conv prefill: a LoRA term takes two limbs");
        }
    } else {
        launch_q8_dual_int8_linear<Limbs>(operands, planes.view(), output, epilogue, stream, forced_tail);
    }
    const dim3 grid(static_cast<unsigned>((kQ8GdnConvChannels / 2 + 255) / 256), static_cast<unsigned>(tiles.tiles()));
    q8_gdn_conv_seam_kernel<<<grid, 256, 0, stream>>>(buffers.conv_weight, buffers.state_in, buffers.state_out, rim, output,
                                                      tiles);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool q8_gdn_conv_prefill_admits(std::int32_t rows, std::int32_t k, std::int32_t padded_k, std::int32_t tokens,
                                LinearRoutes routes) noexcept {
    const int limbs = q8_dual_int8_limbs(routes);
    return limbs != 0 && rows == kRows && k == 2048 && q8_dual_int8_admits(rows, k, padded_k, limbs) && tokens > 0 &&
           tokens <= kMaxTokens;
}

std::size_t q8_gdn_conv_prefill_workspace_bytes(std::int32_t rows, std::int32_t k, std::int32_t padded_k,
                                                std::int32_t tokens, LinearRoutes routes) {
    if (!q8_gdn_conv_prefill_admits(rows, k, padded_k, tokens, routes)) { return 0; }
    const int limbs = q8_dual_int8_limbs(routes);
    // The arena's own alignment slack.
    return rim_offset(padded_k, tokens, limbs) + q8_gdn_conv_rim_bytes(tokens) + 256;
}

void q8_gdn_conv_prefill(const Q8LinearOperands& operands, int limbs, const Q8GdnConvPrefillBuffers& buffers,
                         void* workspace, std::size_t workspace_bytes, cudaStream_t stream, int forced_tail,
                         const LoraAddend* lora) {
    if (limbs != 1 && limbs != 2) { throw std::invalid_argument("q8 GDN conv prefill: limbs must be 1 or 2"); }
    if (lora != nullptr && lora->present() && limbs != 2) {
        throw std::invalid_argument("q8 GDN conv prefill: a LoRA term takes two limbs");
    }
    validate_q8_operands(operands);
    const LinearRoutes routes = limbs == 1 ? LinearRoutes::Q8Int8 : LinearRoutes::Q8DualInt8;
    if (!q8_gdn_conv_prefill_admits(operands.rows, operands.k, operands.padded_k, operands.tokens, routes)) {
        throw std::invalid_argument("q8 GDN conv prefill: the problem is not admitted");
    }
    if (workspace == nullptr || workspace_bytes < rim_offset(operands.padded_k, operands.tokens, limbs) +
                                                     q8_gdn_conv_rim_bytes(operands.tokens)) {
        throw std::invalid_argument("q8 GDN conv prefill: the workspace is too small");
    }
    auto* base = static_cast<unsigned char*>(workspace);
    if (limbs == 2) {
        run<2>(operands, buffers, base, stream, forced_tail, lora);
    } else {
        run<1>(operands, buffers, base, stream, forced_tail, lora);
    }
}

void q8_gdn_conv_prefill(const Tensor& x, const Weight& weight, const Tensor& conv_weight, const Tensor& conv_state_in,
                         Tensor& conv_state_out, Tensor& query, Tensor& key, Tensor& value, Tensor& z, LinearRoutes routes,
                         WorkspaceArena& workspace, cudaStream_t stream, const LoraAddend* lora) {
    const int limbs = q8_dual_int8_limbs(routes);
    const Q8LinearOperands operands = q8_linear_operands(x, weight);
    if (!q8_gdn_conv_prefill_admits(operands.rows, operands.k, operands.padded_k, operands.tokens, routes)) {
        throw std::invalid_argument("q8 GDN conv prefill: the problem is not admitted");
    }
    auto scope = workspace.scope();
    const std::size_t bytes = rim_offset(operands.padded_k, operands.tokens, limbs) +
                              q8_gdn_conv_rim_bytes(operands.tokens);
    const DeviceSpan span = workspace.alloc_bytes(bytes);
    q8_gdn_conv_prefill(operands, limbs,
                        {static_cast<const __nv_bfloat16*>(conv_weight.data),
                         static_cast<const __nv_bfloat16*>(conv_state_in.data),
                         static_cast<__nv_bfloat16*>(conv_state_out.data), static_cast<__nv_bfloat16*>(query.data),
                         static_cast<__nv_bfloat16*>(key.data), static_cast<__nv_bfloat16*>(value.data),
                         static_cast<__nv_bfloat16*>(z.data)},
                        span.data, bytes, stream, -1, lora);
}

} // namespace infernix::ops::detail
