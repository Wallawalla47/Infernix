#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h> // cudaStream_t

namespace infernix::ops {

// Counter-based RNG subkey. Distinct purposes keep draws at the same logical position separate.
enum SamplePurpose : std::int32_t {
    kSamplePurposePrefill               = 0,
    kSamplePurposeDecode                = 1,
    kSamplePurposeSpeculativeAccept     = 2,
    kSamplePurposeSpeculativeCorrection = 3,
    kSamplePurposeSpeculativeBonus      = 4,
    kSamplePurposeDFlash2Proposal       = 5,
    // SamplingConfig::gumbel_max: the Gumbel noise of a token, keyed by the produced token's position.
    kSamplePurposeGumbel = 6,
    // Block verification's prefix tests, keyed by (L + i, purpose, i) for prefix i of the round at
    // committed length L: block verification reads every prefix's uniform, so a later round must not
    // meet one again (the token rule reads only up to its first rejection).
    kSamplePurposeSpeculativeBlockAccept = 7,
    // A DSpine drafter's sampled proposal (ops::dspine_path), keyed by the drafted position.
    kSamplePurposeDSpineProposal = 8,
    // A DSpine2 drafter's sampled proposal (ops::dspine2_pick), keyed by the anchor position plus the step.
    kSamplePurposeDSpine2Proposal = 9,
    // The transport rule of a draft tree (ops::SpeculativeTreeRow transport), keyed by (L + depth(v) + 1, purpose,
    // speculative_transport_index(v, depth(v))): it reads every column's uniform, passed or failed, so neither the
    // walk of a later round (kSamplePurposeSpeculativeAccept) nor a later transport round may meet one again.
    kSamplePurposeSpeculativeTransport = 10,
};

// The index of tree column v's uniform at depth d (columns below 32). At one position a later round's columns are less deep, so
// the depth keeps the rounds' numbers apart where the column alone repeated them (IC-D175).
[[nodiscard]] __host__ __device__ constexpr std::uint32_t speculative_transport_index(std::int32_t column, std::int32_t depth) noexcept {
    return static_cast<std::uint32_t>(column) | (static_cast<std::uint32_t>(depth) << 5U);
}

// Borrowed round operand. Positions are contiguous packed vocabulary masks; null disables it.
// Each consumed position must have at least one legal token. The caller carries dead-end status
// separately and supplies a safe filler for dead/unreachable speculative positions.
struct SamplingMask {
    const std::uint32_t* words = nullptr;
    std::int32_t stride        = 0;
};

// Device-resident sampling parameters and operands. token_counts is an optional device I32
// [token_domain] committed generated-token occurrence-count array used by both penalties.
struct SamplingConfig {
    float temperature          = 0.0f; // <= 0 => greedy argmax over allowed tokens
    std::int32_t top_k         = 20;   // runtime contract is [1,20]; Op defensively caps otherwise
    float top_p                = 1.0f; // >= 1 => disabled
    float min_p                = 0.0f; // <= 0 => disabled
    float presence_penalty     = 0.0f;
    float frequency_penalty    = 0.0f;
    unsigned long long seed    = 0;
    std::int32_t* token_counts = nullptr; // device [token_domain] i32, or null
    SamplingMask mask;
    // Optional device-addressable I32 (pinned host memory serves under UVA), or null: the Op sets
    // it to 1 when the row's selection has no finite value, and never clears it. See sample().
    std::int32_t* nonfinite = nullptr;
    // Positive-temperature draws by Gumbel-max (the reproducible and lossless routes): the token of
    // the truncated support maximizing log p_v + g_v, g_v a standard Gumbel variate keyed by (seed, the
    // produced token's position, v). Speculative verification then compares each draft with that
    // token as greedy verification does, so speculation returns plain sampling's text.
    bool gumbel_max = false;
    // A positive-temperature row drawn from the whole token domain (candidates JM-40): the token maximizing
    // adjusted_v / temperature + g_v, g_v the gumbel_max noise (keyed by seed, the produced token's position and v),
    // whatever gumbel_max says; top_k, top_p and min_p do not apply, so a caller sets it only when all three are
    // unlimited. sample() reads it only on a call that passes full_vocabulary_rows: speculative acceptance keeps its
    // 20-candidate supports, so only a family that verifies drafts by sampling each column with sample() sets it.
    // candidate_selector_path also reads it on a call that couples its drafts with sample()'s draws (couple_draws,
    // candidate_selector.h).
    bool full_vocabulary = false;
    // A row whose reasoning is open at the call's first position (the frontend's thinking not yet closed):
    // reasoning_close is the close token and reasoning_ends the end-of-turn tokens (-1: none), which take no
    // probability at a position before which the row has not written reasoning_close (sample(): the call's one
    // position; speculative verify column c: drafts[0..c-1]). reasoning_close -1: no such row. reasoning_withheld (-1:
    // none) is excluded the same way: the tool-call opener of a row that declares tools, so a call starts only after
    // the row closes its thinking.
    std::int32_t reasoning_close    = -1;
    std::int32_t reasoning_ends[2]  = {-1, -1};
    std::int32_t reasoning_withheld = -1;
};

// Caller-owned transient capacity for every parallel sampling-lane count in the inclusive
// interval. For sample(), one lane is one batch row; speculative acceptance uses the same
// workspace substrate for its verification columns. token_domain is the fixed route profile.
// Invalid profiles or intervals throw; a legal single-block route returns zero.
[[nodiscard]] std::size_t sampling_workspace_capacity_bytes(std::int32_t token_domain,
                                                            std::int32_t min_lanes,
                                                            std::int32_t max_lanes);

/**
 * Produces one token id per independent request row. `logits` is contiguous FP32 or BF16
 * [physical_rows,B], `out` and `logical_positions` are contiguous I32 [B], and only vocabulary
 * rows v in [0,token_domain) participate. `configs` is a device-resident contiguous
 * SamplingConfig[B] array. Greedy and stochastic rows may coexist in one invocation.
 * A non-null config.mask excludes vocabulary rows before argmax/top-k and normalization. sample()
 * consumes mask position zero; speculative acceptance consumes its corresponding verify position.
 *
 * For row b with configs[b].temperature<=0:
 *
 * With either greedy or positive-temperature sampling, let
 * c_v=configs[b].token_counts[v] (or zero when the pointer is null):
 *
 *   adjusted_v = float(logits[v,b])
 *                - configs[b].presence_penalty * (c_v > 0)
 *                - configs[b].frequency_penalty * c_v.
 *
 * A greedy row selects min argmax_v adjusted_v and skips filters and RNG. Candidates for a
 * positive-temperature row are sorted by adjusted_v descending with lower token id breaking
 * ties. Per-row top_k
 * in [1,19] keeps that many candidates; top_k<=0 or top_k>=20 keeps min(20,token_domain).
 * Candidate weights are exp(adjusted_v/temperature-max), max the best candidate's adjusted_v/temperature; where
 * that quotient reaches 2^16 in magnitude or is not finite (a tiny temperature), they are evaluated as
 * exp((adjusted_v - adjusted_best)/temperature), the same weights with the best candidate's rounding left out, so
 * tied best candidates weigh 1 each (RX-09, RX-113). min_p removes the suffix below
 * min_p*max_weight; top_p keeps the shortest remaining prefix whose cumulative weight reaches
 * top_p times the pre-truncation candidate weight. At least the best candidate remains, the
 * support is renormalized, and one id is drawn for that row.
 *
 * Row b uses counter-based RNG key
 * (configs[b].seed,logical_positions[b],purpose), without mutable RNG state or dependence on the
 * compact row index. A gumbel_max row instead takes the Gumbel-max token of the support with noise
 * keyed by (seed, P, v) for the produced token's position P: logical_positions[b] under
 * kSamplePurposePrefill (the prompt's next position), logical_positions[b] + 1 otherwise (the
 * input token's position). On a call with full_vocabulary_rows, a full_vocabulary row with positive temperature
 * takes the token maximizing adjusted_v/temperature + g_v over the whole token domain (the same key, a finite noise,
 * lower id on ties), with no top_k, top_p or min_p; when that winning key reaches 2^16 in magnitude or is infinite
 * (a tiny temperature: the key has lost the noise), the row maximizes (adjusted_v - M)/temperature + g_v instead, M
 * the row's largest adjusted value, so tied best tokens share the draws (RX-09). Without it the call runs the
 * kernels that have no such route
 * (they cost the top-20 rows nothing) and such a row samples as if the flag were unset. In every mode the selected
 * token atomically increments configs[b].token_counts when it is non-null.
 *
 * A greedy or full-vocabulary row never selects a NaN score of either sign, on any launch width: the best of the
 * other scores wins, ties to the lowest id (a row with only NaN scores has no finite selection).
 * A row has no finite selection when its greedy winner's adjusted value, or its best
 * positive-temperature candidate, is NaN or infinite, or when no finite candidate remains (model
 * execution failed; a nonempty mask is the caller's contract). Such a row writes 1 to
 * *configs[b].nonfinite when it is non-null and publishes token 0 (counted as above), an id every
 * consumer of the round can index; the caller fails the row's request instead of committing it.
 * Rows with a finite selection are unaffected. Non-null token-count arrays belonging to distinct
 * active requests must not alias. `out` must not overlap logits, configs, logical_positions, or any
 * token-count array. The Op writes all of out, uses caller-owned transient storage reported by
 * sampling_workspace_capacity_bytes(), and has no other persistent-state side effect than the
 * counts and the non-finite flags.
 */
void sample(const Tensor& logits, Tensor& out, std::int32_t token_domain,
            const SamplingConfig* configs, const Tensor& logical_positions, std::int32_t purpose,
            WorkspaceArena& workspace, cudaStream_t stream, bool full_vocabulary_rows = false);

// Adds every id in the contiguous non-empty I32 token_ids vector to the contiguous I32
// [token_domain] committed count array. IDs must be in [0,token_domain).
void increment_token_counts(const Tensor& token_ids, Tensor& token_counts, cudaStream_t stream);

// increment_token_counts of each row's licensed tokens, with the counts read on the device: for every
// row b whose device-resident configs[b].token_counts is non-null, adds licensed_tokens[0:L,b] with
// L = clamp(licensed_counts[b],0,K+1). licensed_tokens is contiguous I32 [K+1,B] and licensed_counts
// I32 [B] (a speculative acceptance's outputs); their ids must be in that row's count domain.
void increment_licensed_token_counts(const Tensor& licensed_tokens, const Tensor& licensed_counts,
                                     const SamplingConfig* configs, cudaStream_t stream);

} // namespace infernix::ops
