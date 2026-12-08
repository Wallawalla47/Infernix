#include "ops/linear_attention/gated_delta_net/chunked/prepare.cuh"

#include <stdexcept>

namespace infernix::ops::detail::gated_delta_net::chunked {
namespace {

inline constexpr int kPrepareThreads = 256;

// One block a chunk of one Q/K head (prepare.cuh).
template <bool Normalize>
__global__ __launch_bounds__(kPrepareThreads, 3) void prepare_kernel(Arguments args, QkChunk* __restrict__ qk_workspace,
                                                                   ControlChunk* __restrict__ control_workspace) {
    __shared__ PrepareShared sm;
    prepare_chunk<Normalize>(args, qk_workspace, control_workspace, sm, blockIdx.x % args.qk_heads,
                             blockIdx.x / args.qk_heads);
}
} // namespace

void launch_prepare(const Arguments& args, QkChunk* qk, ControlChunk* control, bool normalize_qk,
                    cudaStream_t stream, GdnChunkArithmetic arithmetic) {
    const unsigned blocks =
        static_cast<unsigned>(static_cast<std::int64_t>(args.qk_heads) * chunk_count(args.tokens));
    if (arithmetic == GdnChunkArithmetic::Fp16Accumulate && !normalize_qk) {
        throw std::invalid_argument("gated_delta_net: gdn-f16-accumulate requires normalize_qk");
    }
    if (normalize_qk)
        prepare_kernel<true><<<blocks, kPrepareThreads, 0, stream>>>(args, qk, control);
    else
        prepare_kernel<false><<<blocks, kPrepareThreads, 0, stream>>>(args, qk, control);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace infernix::ops::detail::gated_delta_net::chunked
