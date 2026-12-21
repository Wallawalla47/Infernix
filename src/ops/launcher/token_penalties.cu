// Implements: include/infernix/ops/token_penalties.h
//
// A CTA takes kTile tokens of a column. Most have no count: only those that change are stored.

#include "infernix/ops/token_penalties.h"

#include "core/device.h"
#include "core/grid_rows.h"
#include "ops/kernel/sampling_device.cuh"

#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

constexpr int kThreads = 256, kTile = 8192;

__global__ void __launch_bounds__(kThreads)
    token_penalties_kernel(float* __restrict__ logits, std::int32_t physical_rows, std::int32_t domain,
                           const TokenPenalty* __restrict__ penalties, const std::int32_t* __restrict__ inputs) {
    const int column       = static_cast<int>(blockIdx.y);
    const TokenPenalty own = penalties[column];
    if (own.token_counts == nullptr) { return; }
    SamplingConfig config;
    config.presence_penalty  = own.presence;
    config.frequency_penalty = own.frequency;
    config.token_counts      = const_cast<std::int32_t*>(own.token_counts); // read only here
    const int drafts         = inputs != nullptr ? own.drafts : 0;
    const auto* before       = drafts != 0 ? inputs + (column - drafts) + 1 : nullptr;
    __shared__ std::int32_t followed[kTokenPenaltyPath];
    if (drafts != 0 && own.path != nullptr) {
        const int i = static_cast<int>(threadIdx.x);
        if (i < drafts) { followed[i] = inputs[own.first + own.path[i + 1]]; }
        __syncthreads();
        before = followed;
    }
    float* const row         = logits + static_cast<std::size_t>(column) * physical_rows;
    const int begin = static_cast<int>(blockIdx.x) * kTile, end = min(begin + kTile, domain);
    for (int v = begin + static_cast<int>(threadIdx.x); v < end; v += kThreads) {
        const float raw = row[v], adjusted = sampling_adjusted_logit(raw, v, config, before, drafts);
        if (adjusted != raw) { row[v] = adjusted; }
    }
}

} // namespace

void apply_token_penalties(Tensor& logits, std::int32_t token_domain, const TokenPenalty* penalties, const std::int32_t* inputs,
                           cudaStream_t stream) {
    const auto require = [](bool condition, const char* message) {
        if (!condition) { throw std::invalid_argument(std::string("apply_token_penalties: ") + message); }
    };
    require(logits.dtype == DType::FP32 && logits.data != nullptr && logits.is_contiguous() && logits.ne[1] > 0 &&
                logits.ne[1] <= kMaxGridRows && logits.ne[2] == 1 && logits.ne[3] == 1,
            "logits must be contiguous FP32 [physical_rows, columns]");
    require(token_domain > 0 && token_domain <= logits.ne[0], "the token domain must be within the rows");
    require(penalties != nullptr, "penalties must be non-null");
    const dim3 grid(static_cast<unsigned>((token_domain + kTile - 1) / kTile), static_cast<unsigned>(logits.ne[1]));
    token_penalties_kernel<<<grid, kThreads, 0, stream>>>(static_cast<float*>(logits.data), static_cast<std::int32_t>(logits.ne[0]),
                                                          token_domain, penalties, inputs);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops
