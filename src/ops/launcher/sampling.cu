// Implements: include/infernix/ops/sampling.h
// Match: validated contiguous FP32 or BF16 logits, I32 tensors and a shared-layout workspace.
// Algorithm assumptions: launcher and kernels use sampler_multiblock_ok() from
// the same layout authority, so exactly one finite route owns each shape.
#include "ops/launcher/sampling.h"

#include "ops/common/math.h"
#include "ops/kernel/sampling.cuh"
#include "core/device.h"

namespace infernix::ops::detail {

__global__ void increment_token_counts_kernel(const std::int32_t* token_ids, std::int32_t count,
                                              std::int32_t* token_counts) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) { atomicAdd(&token_counts[token_ids[index]], 1); }
}

// One CTA per row: its licensed prefix, the count read here.
__global__ void increment_licensed_token_counts_kernel(const std::int32_t* licensed_tokens, const std::int32_t* counts,
                                                       const SamplingConfig* configs, std::int32_t width) {
    const int row               = blockIdx.x;
    std::int32_t* token_counts  = configs[row].token_counts;
    if (token_counts == nullptr) { return; }
    const std::int32_t licensed = min(max(counts[row], 0), width);
    for (int j = threadIdx.x; j < licensed; j += blockDim.x) {
        atomicAdd(&token_counts[licensed_tokens[static_cast<std::int64_t>(row) * width + j]], 1);
    }
}

std::size_t sampling_workspace_exact_bytes(std::int32_t token_domain, std::int32_t columns) {
    return make_sampling_workspace_layout(token_domain, columns).bytes;
}

namespace {

// Full: the call's rows may set SamplingConfig::full_vocabulary (sample()'s full_vocabulary_rows); every other call
// takes the kernels without that route.
template <class Logit, bool Full>
void sample_batch(const Logit* logits, Tensor& out, std::int32_t token_domain, std::int32_t physical_rows,
                  std::int32_t batch, const SamplingConfig* configs, const std::int32_t* positions,
                  std::int32_t purpose, DeviceSpan workspace, cudaStream_t stream) {
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, batch);
    if (!layout.multiblock) {
        sample_row_kernel<Logit, Full><<<static_cast<unsigned int>(batch), kSamplerBlock, 0, stream>>>(
            logits, static_cast<std::int32_t*>(out.data), configs, positions, purpose, token_domain,
            physical_rows);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const std::int32_t partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const std::int32_t groups         = sampler_group_count(partial_blocks);
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(partial_blocks),
                            static_cast<unsigned int>(batch));
    if constexpr (Full) {
        sampling_partial_topk_full_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
            logits, configs, positions, purpose, token_domain, physical_rows, scratch);
    } else {
        sampling_partial_topk_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(logits, configs, token_domain,
                                                                                 physical_rows, scratch);
    }
    CUDA_CHECK(cudaGetLastError());
    const dim3 group_grid(static_cast<unsigned int>(groups), static_cast<unsigned int>(batch));
    if constexpr (Full) {
        sampling_group_finalize_full_kernel<Logit><<<group_grid, kSamplerGroupBlock, 0, stream>>>(
            static_cast<std::int32_t*>(out.data), configs, positions, purpose, token_domain, partial_blocks, groups,
            scratch, logits, physical_rows);
    } else {
        sampling_group_finalize_sample_kernel<false><<<group_grid, kSamplerGroupBlock, 0, stream>>>(
            static_cast<std::int32_t*>(out.data), configs, positions, purpose, token_domain,
            partial_blocks, groups, scratch);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class Logit>
void sample_batch(const Logit* logits, Tensor& out, std::int32_t token_domain, std::int32_t physical_rows,
                  std::int32_t batch, const SamplingConfig* configs, const std::int32_t* positions,
                  std::int32_t purpose, DeviceSpan workspace, cudaStream_t stream, bool full_vocabulary_rows) {
    if (full_vocabulary_rows) {
        sample_batch<Logit, true>(logits, out, token_domain, physical_rows, batch, configs, positions, purpose,
                                  workspace, stream);
    } else {
        sample_batch<Logit, false>(logits, out, token_domain, physical_rows, batch, configs, positions, purpose,
                                   workspace, stream);
    }
}

} // namespace

void sample_batch_launch(const Tensor& logits, Tensor& out, std::int32_t token_domain,
                         const SamplingConfig* configs, const Tensor& logical_positions,
                         std::int32_t purpose, DeviceSpan workspace, cudaStream_t stream,
                         bool full_vocabulary_rows) {
    const std::int32_t physical_rows = logits.ne[0];
    const std::int32_t batch         = logits.ne[1];
    const auto* positions            = static_cast<const std::int32_t*>(logical_positions.data);
    if (logits.dtype == DType::FP32) {
        sample_batch(static_cast<const float*>(logits.data), out, token_domain, physical_rows, batch, configs,
                     positions, purpose, workspace, stream, full_vocabulary_rows);
    } else {
        sample_batch(static_cast<const __nv_bfloat16*>(logits.data), out, token_domain, physical_rows, batch,
                     configs, positions, purpose, workspace, stream, full_vocabulary_rows);
    }
}

void increment_token_counts_launch(const Tensor& token_ids, Tensor& token_counts,
                                   cudaStream_t stream) {
    constexpr int kBlock = 256;
    const int count      = token_ids.ne[0];
    increment_token_counts_kernel<<<div_up(count, kBlock), kBlock, 0, stream>>>(
        static_cast<const std::int32_t*>(token_ids.data), count,
        static_cast<std::int32_t*>(token_counts.data));
    CUDA_CHECK(cudaGetLastError());
}

void increment_licensed_token_counts_launch(const Tensor& licensed_tokens, const Tensor& licensed_counts,
                                            const SamplingConfig* configs, cudaStream_t stream) {
    increment_licensed_token_counts_kernel<<<licensed_tokens.ne[1], 32, 0, stream>>>(
        static_cast<const std::int32_t*>(licensed_tokens.data), static_cast<const std::int32_t*>(licensed_counts.data),
        configs, licensed_tokens.ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
