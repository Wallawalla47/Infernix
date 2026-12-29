#pragma once

#include "models/qwen3_5/model.h"
#include "models/qwen3_5/program/speculative/dflash_width_policy.h"
#include "infernix/ops/linear.h"
#include "infernix/types/choices.h"
#include "infernix/types/fast_path.h"
#include "infernix/types/options.h"

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::models::qwen3_5 {

// The narrowest activation precision any text-decoder linear computes with.
enum class ActivationClass : std::uint8_t { A4, A8, A16 };

// The format of the text MLP's dense gate/up weights, which tells apart the dense 27B artifacts the registry
// measured: GroupwiseQ4 (RowSplit Q4_G64_FP16, the official groupwise recipes, the format the q4-w4a8 kernels run
// on) and Nvfp4 (NVFP4 or ModelOpt's NVFP4 with a multiplier: NVIDIA's, NInfer's and the other NVFP4 27Bs, whose
// other projections may be FP8). Other: anything else (a Q6 or Q8 gate/up recipe, a Q8_0 GGUF import) and the
// MoE models, which have no dense MLP. A layer decides it when both its gate and up are in the format; groupwise
// Q4 first.
// NoDenseMlp: no text layer has a dense MLP (the MoE 35B-A3B and the offloaded 122Bs); Other: a dense MLP whose
// gate/up is neither RowSplit Q4_G64 nor NVFP4, which no row is measured on.
enum class GateUpFormat : std::uint8_t { Other, GroupwiseQ4, Nvfp4, NoDenseMlp };

// What a fast path is qualified by: the precision that sets the default route's noise floor
// (activations and KV format), the attention geometry the kernels run in, and the text MLP's gate/up
// format, which separates artifacts of the same geometry and precision (docs/maintainer/model-quality.md
// section 6).
struct FastPathConfiguration {
    std::uint32_t query_heads   = 0;
    ActivationClass activations = ActivationClass::A16;
    KvCacheStorage kv           = KvCacheStorage::BFloat16;
    GateUpFormat gate_up        = GateUpFormat::NoDenseMlp;
    // Routed experts held outside device memory (Qwen3.5-122B-A10B): a verified draft column brings
    // its own expert misses, which prices speculation differently.
    bool offloaded_experts = false;

    // Every text layer's GDN and attention output projection is a RowSplit Q8_G32_FP16 matrix (the official groupwise
    // recipes' non-expert matrices: the Qwen3.6-35B-A3B). A fact the Q8 prompt routes (q8-dual-int8, q8-dual-int8-input)
    // read, not a qualification key: the registry rows name the geometry above, and operator== ignores it.
    bool q8_dense = false;

    [[nodiscard]] bool operator==(const FastPathConfiguration& other) const noexcept {
        return query_heads == other.query_heads && activations == other.activations && kv == other.kv &&
               gate_up == other.gate_up && offloaded_experts == other.offloaded_experts;
    }
};

// For example "24 heads, 4-bit activations, int8 KV, NVFP4 gate/up" (", Q4 gate/up" or ", NVFP4 gate/up"
// appended for those formats, ", offloaded experts" when set).
[[nodiscard]] std::string describe(const FastPathConfiguration& configuration);

[[nodiscard]] FastPathConfiguration fast_path_configuration(const Model& model,
                                                            const EngineOptions& options);
// The same from the parts of the Model it reads: the bound weights, the text decoder's layers, its query heads
// and whether its routed experts are offloaded.
[[nodiscard]] FastPathConfiguration fast_path_configuration(std::span<const BoundWeight> bound,
                                                            const TextWeights& text, std::uint32_t query_heads,
                                                            bool offloaded_experts, const EngineOptions& options);
// The same from a LoadPlan, before anything is uploaded: the stored geometry of each weight's parents is the
// artifact's, so it equals the Model's after materialization (RX-1063).
[[nodiscard]] FastPathConfiguration fast_path_configuration(const LoadPlan& plan, const EngineOptions& options);

// What the configuration reads of a weight set, whether the Model's materialized views or a LoadPlan's bindings
// provide it: each weight's name and uses (by index), and the stored geometry of every parent its parts lie in
// (empty for an unbound id, or a weight without parts).
struct ConfigurationWeights {
    std::size_t count = 0;
    std::function<std::string_view(std::size_t)> name;
    std::function<std::span<const WeightUse>(std::size_t)> uses;
    std::function<std::vector<WeightGeometry>(WeightId)> geometries;
};
[[nodiscard]] FastPathConfiguration configuration_of(const ConfigurationWeights& weights, const TextWeights& text,
                                                     std::uint32_t query_heads, bool offloaded_experts,
                                                     const EngineOptions& options);

// Whether the path's kernels run in this configuration at all. The request-coupling paths give up a
// part of the exact route's invariance, which every artifact has (every decode projection runs a
// column-invariant route, or its exact route once per column). adaptive-mtp, adaptive-dflash and
// idle-wide-prefill couple requests with behaviour no exact route runs.
[[nodiscard]] bool fast_path_applies(FastPath path, const FastPathConfiguration& configuration,
                                     const EngineOptions& options);

// A path that couples a request's arithmetic to the other requests of the Engine.
[[nodiscard]] constexpr bool couples_requests(FastPath path) noexcept {
    switch (path) {
    case FastPath::PromptPv8:
    case FastPath::DecodeSplit64:
    case FastPath::Q8SlicedK:
    case FastPath::GdnConvFused:
    case FastPath::QsaPrepareFused:
    case FastPath::Fp8A8Pair:
    case FastPath::Fp8A8PairBlock32:
    case FastPath::Q4W4A8:
    case FastPath::SampledMtpDrafts:
    case FastPath::GdnF16Accumulate:
    case FastPath::Q5KSplitMma:
    case FastPath::Bf16PromptSplit:
    case FastPath::Fp16GdnState:
    case FastPath::BlockVerification:
    case FastPath::UniverTrees:
    case FastPath::GdnTreeClosedForm:
    case FastPath::PromptPv16:
    case FastPath::PromptInt8Scores:
    case FastPath::Q8DualInt8:
    case FastPath::Q8DualInt8Input:
    case FastPath::Bf16PromptMma:
    case FastPath::Mxfp4Bf16Prompt:
    case FastPath::Mxfp4Bf16ShortPrompt:
    case FastPath::AttentionA4Residual: // another model's
    case FastPath::HeadA4Residual3:
    case FastPath::ReplyMlpA4Residual:
    case FastPath::ReplyMlpBf16:
    case FastPath::PromptHeaders:
    case FastPath::BlockCopies:
    case FastPath::ExpertFp8Pair:
    case FastPath::ExpertFp8Pair2H1:
    case FastPath::ExpertFp8Decode:
    case FastPath::GumbelSampling: return false;
    case FastPath::ExpertA4Residual:
    case FastPath::ExpertA4Residual3:
    case FastPath::ExpertA4Residual3H2:
    case FastPath::ExpertA4ResidualDecode:
    case FastPath::BatchedDecode:
    case FastPath::BatchedA8Decode:
    case FastPath::BatchedA4Decode:
    case FastPath::BatchedA4ResidualDecode:
    case FastPath::BatchedA8ResidualDecode:
    case FastPath::BatchedA8SubsetDecode:
    case FastPath::SingleColumnDecode:
    case FastPath::BatchSplitAttention:
    case FastPath::AdaptiveSpeculation:
    case FastPath::FreeCacheResume:
    case FastPath::Preemption:
    case FastPath::AdaptiveMtp:
    case FastPath::AdaptiveDFlash:
    case FastPath::DFlash2Pairs:
    case FastPath::DFlash2Rows:
    case FastPath::MtpRows:
    case FastPath::IdleWidePrefill:
    case FastPath::GgmlBf16Prefill:
    case FastPath::F16AccumulatePrefill:
    case FastPath::RouterMma:
    case FastPath::PrefillGroups: return true;
    }
    return false;
}

// Whether the path passed the acceptance gate in this configuration (the registry, section 6.7).
[[nodiscard]] bool fast_path_qualified(FastPath path, const FastPathConfiguration& configuration);

// The drafter components an artifact bundles beside its text.
struct BundledDrafters {
    bool mtp     = false;
    bool dflash  = false;
    bool dflash2 = false;
};

// --spec auto: the bundled drafter measured fastest overall with --draft-tokens auto (README "Recommended
// settings per model"), or None where the artifact bundles none worth binding.
[[nodiscard]] SpeculativeBackend auto_speculative_backend(bool offloaded_experts,
                                                          const BundledDrafters& drafters) noexcept;

// Whether --draft-tokens auto decodes without the drafter: where none of its draft lengths was measured
// faster than plain decode. The engine then turns speculation off before it binds the drafter
// (normalize_engine_options), so the drafter's VRAM stays with the expert cache.
[[nodiscard]] bool auto_drafts_nothing(bool offloaded_experts, SpeculativeBackend backend) noexcept;

// The fixed draft length --draft-tokens auto runs where its policy (adaptive-mtp, adaptive-dflash)
// does not (not qualified for the configuration, or fast paths disabled): the single length
// measured fastest overall for the configuration and drafter (section 6.7).
[[nodiscard]] std::uint32_t auto_fixed_draft_tokens(const FastPathConfiguration& configuration,
                                                    SpeculativeBackend backend) noexcept;

// The block a DFlash or DFlash2 --draft-tokens auto round proposes (its ceiling), unless given: the
// 27B's DFlash2 15, the 35B-A3B's DFlash 7 (its proposals of 16 columns cost more than the drafts
// they add; section 6.7, adaptive-dflash).
[[nodiscard]] std::uint32_t dflash_auto_ceiling(const FastPathConfiguration& configuration,
                                                SpeculativeBackend backend) noexcept;

// adaptive-dflash's round costs for the configuration and block drafter, in plain rounds: the
// proposal of the whole block and each verified draft (dflash_width_policy.h), measured per
// configuration (section 6.7, adaptive-dflash).
[[nodiscard]] detail::DFlashWidthCosts dflash_width_costs(const FastPathConfiguration& configuration,
                                                          SpeculativeBackend backend) noexcept;

// adaptive-dflash's batch length: rounds of several rows run plain neural rounds at this many
// drafts (one graph, no host wait) and the width policy chooses for one row only; 0 leaves
// batched rounds to the policy too (section 6.7, adaptive-dflash).
[[nodiscard]] std::uint32_t dflash_batch_drafts(const FastPathConfiguration& configuration,
                                                SpeculativeBackend backend) noexcept;

// adaptive-dflash's trees, in the place of its chains: an all-neural round of at most `rows` requests verifies free trees
// (ops::SpeculativeTreeShape::free_chain) of `columns` columns a request over the drafter's whole block, of `long_columns` once a request's
// context reaches `long_context` tokens, where every column costs attention time. The width follows the round's requests and their longest
// context, never a measured time, so a lone request's rounds repeat from run to run. Rounds of more requests verify trees of `batch_columns` over the batch length's proposal (dflash_batch_drafts), 0
// for chains. No columns where the configuration verifies chains (section 6.7, adaptive-dflash).
struct DFlashTrees {
    std::uint32_t columns = 0, long_columns = 0, long_context = 0;
    std::uint32_t rows = 0, batch_columns = 0;
};
[[nodiscard]] DFlashTrees dflash_trees(const FastPathConfiguration& configuration, SpeculativeBackend backend) noexcept;

// --ngram-draft-tokens auto's copy window (0: no copies), the window of rounds of several requests
// (0: the same) and minimum match.
struct NgramSettings {
    std::uint32_t window       = 0;
    std::uint32_t batch_window = 0;
    std::uint32_t min_match    = 12;

    bool operator==(const NgramSettings&) const = default;
};

// The configuration's measured n-gram settings beside its drafter, where speculation is adaptive
// (copy rounds take the narrowest copy family; with fixed speculation every round would verify
// the window, and auto keeps copies off). `adaptive_drafts`: --draft-tokens auto's policy acts
// (adaptive-mtp or adaptive-dflash), so neural rounds draft their own lengths (section 6.7).
[[nodiscard]] NgramSettings auto_ngram_settings(const FastPathConfiguration& configuration,
                                                SpeculativeBackend backend, bool adaptive_drafts) noexcept;

// Resolves --ngram-draft-tokens auto to `settings`. A minimum match other than SpeculativeOptions' was asked for
// (--ngram-min-match) and stays.
void apply_auto_ngram(SpeculativeOptions& options, const NgramSettings& settings) noexcept;

struct FastPathSelection {
    FastPathConfiguration configuration;
    // In kFastPaths order.
    std::vector<FastPath> paths;

    [[nodiscard]] bool selected(FastPath path) const noexcept;
    // Request invariance holds for `path`'s concern: the path is not selected.
    [[nodiscard]] bool invariant(FastPath path) const noexcept { return !selected(path); }
    // A request's outputs depend only on the request, the artifact, the options and the build.
    [[nodiscard]] bool request_invariant() const noexcept;
};

// The qualified paths that apply when options.fast_paths is set, plus every
// options.fast_path_candidates entry (qualification runs), which must apply, less every
// options.fast_path_exclusions entry, which must be one of those qualified paths.
[[nodiscard]] FastPathSelection select_fast_paths(const Model& model, const EngineOptions& options);
// The same from a configuration alone: a stale or wrong --fast-path / --no-fast-path is refused with the same
// invalid_argument. The Engine runs it on the LoadPlan's configuration before anything is uploaded (RX-1063).
[[nodiscard]] FastPathSelection select_fast_paths(const FastPathConfiguration& configuration,
                                                  const EngineOptions& options);

// --a8-activations (EngineOptions::a8_activations; LOSSY, opt-in, never a fast path;
// docs/maintainer/qwen3_8-flash-next-design.md §19.3.31): the 8-bit activation routes a configuration takes,
// by call width. A route stays only where it measured faster than the route it replaces; a8_activation_routes
// sets each on one line, which withdraws it. The other projections have none faster than their own (the dense
// 8-bit decode routes measured slower and were removed), or take 8- and 4-bit activations by the artifact's
// own permissions already (the NVFP4 27B's FP8 and NVFP4 sites).
struct A8Routes {
    // Decode and verification calls: the offloaded experts' calls of at most 128 columns and their CPU-served
    // misses (NVFP4 W4A16 banks, ops::offloaded_moe::NarrowA16::kA8; design §16.2.3).
    bool experts = false;
    // Prefill calls: the offloaded experts' calls of more than 128 columns on the same codec
    // (ops::offloaded_moe::WideA16::kA8, which needs their 8-bit narrow route), in place of the exact route or a
    // forced expert-a4-residual's A4 terms; and the groupwise Q4 MLP gate/up's calls of 256 or more columns on
    // q4-w4a8's route, int8 activations with a scale per token (ops::LinearRoutes::Q4W4A8; model-quality.md 6.7).
    bool experts_prefill = false;
    bool q4_gate_up      = false;

    [[nodiscard]] bool any() const noexcept { return experts || experts_prefill || q4_gate_up; }
    // What takes 8-bit activations in decode and in prefill (the startup line).
    [[nodiscard]] std::string describe() const;
};

// The routes of the configuration; the Engine applies them only with options.a8_activations on the fast route
// (the reproducible and lossless routes refuse the flag).
[[nodiscard]] A8Routes a8_activation_routes(const FastPathConfiguration& configuration) noexcept;


// The Q8 prompt routes a selection takes (Phase::Prefill calls of the target's layers only; decode, verification and the
// drafters keep the exact routes): q8-dual-int8's output projections and q8-dual-int8-input's input projections.
struct PromptDenseRoutes {
    ops::LinearRoutes output = ops::LinearRoutes::Exact;
    ops::LinearRoutes input  = ops::LinearRoutes::Exact;

    [[nodiscard]] bool any() const noexcept {
        return output != ops::LinearRoutes::Exact || input != ops::LinearRoutes::Exact;
    }
    [[nodiscard]] bool operator==(const PromptDenseRoutes&) const = default;
};

[[nodiscard]] PromptDenseRoutes prompt_dense_routes(const FastPathSelection& selection) noexcept;

// The persistent prefix cache's prompt-arithmetic term ("" for the exact route / ";prompt_dense=q8dual:out" / ":in" /
// ":out+in"): prompt-computed KV and state differ between the routes, so a saved state never restores under another.
[[nodiscard]] std::string prompt_dense_signature(const FastPathSelection& selection);

// The same of prompts' attention over INT8 KV (";int8_attention=q8p8": the query's and the probabilities' bits; "" over another format). Only the
// persistent cache's: the timing presets keep one key for both.
[[nodiscard]] std::string prompt_attention_signature(const FastPathSelection& selection);

} // namespace infernix::models::qwen3_5
