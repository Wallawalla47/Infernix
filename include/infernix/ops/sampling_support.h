#pragma once

#include "core/tensor.h"
#include "infernix/ops/sampling.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

// The widest token domain: the kernel ranks tied tokens in 1,024 groups of 256 ids.
inline constexpr std::int32_t kSamplingSupportMaxDomain = 1024 * 256;

[[nodiscard]] constexpr std::int32_t sampling_support_words(std::int32_t token_domain) noexcept {
    return (token_domain + 31) / 32;
}

/**
 * Narrows each positive-temperature row of a call to its truncated support for any top_k, top_p and min_p, as a token
 * mask: sample()'s own truncation keeps at most twenty candidates. A row narrowed here is then drawn from the mask alone:
 * the caller sets its full_vocabulary and passes full_vocabulary_rows to sample().
 *
 * logits: contiguous FP32 [physical_rows, B], physical_rows >= token_domain. configs: device-resident, read and written,
 * [B]. words: contiguous I32 [sampling_support_words(token_domain), B]. For row b with temperature T > 0 and one of
 * top_k > 0, top_p < 1, min_p > 0, over the tokens whose adjusted value a_v (sample()'s penalties, mask at position zero
 * and reasoning exclusions) is finite, ordered by a_v descending and then by id, with M the largest a_v:
 *
 *   w_v = rint(2^40 exp((a_v - M) / T)), evaluated in FP32 and held as an integer;
 *   C   = the first min(top_k, n) tokens (all n when top_k <= 0);
 *   S   = the shortest prefix of C whose weight reaches ceil(top_p * sum_C w) (all of C when top_p >= 1),
 *         without the tokens with exp((a_v - M) / T) < min_p.
 *
 * The weights add as integers, so S does not depend on the order of the sums; it holds at least the best token. The Op
 * writes S to the row's words and points configs[b].mask at them (stride 0). A row with no finite value gets no token
 * (sample() then reports it). Every other row's words and config stay as they are.
 */
void sampling_support(const Tensor& logits, std::int32_t token_domain, SamplingConfig* configs, Tensor& words,
                      cudaStream_t stream);

} // namespace infernix::ops
