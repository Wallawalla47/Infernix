#pragma once

// The values an Engine option can take where a plan, a result or a report names them too. A part of infernix/types.h.

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace infernix {

// The vocabulary head's logits (EngineOptions::logits_dtype), which the sampler, greedy argmax, draft
// acceptance, constraints and scoring read.
enum class LogitsDtype : std::uint8_t {
    // The head's sums without a final rounding (the default).
    FP32,
    // Each logit rounded once to BF16, the dtype Hugging Face Transformers returns them in: near-equal
    // logits become exact ties, which selection breaks by token id. For comparisons.
    BF16,
};

enum class EnginePurpose : std::uint8_t {
    Generation,
    CausalScoring,
};

// The precision of the dense matrices, converted at load (--weights). Exact is the artifact's own, which does not select
// correctly rounded execution (--lossless does). Mistral 5: all large ones in Q8 (Automatic, but for the lossless and
// reference routes and 8-bit activations), the ones the checkpoint trained for 8 bits in Q8, or as stored.
// Qwen4-35B-A3B: Dense8 converts BF16 dense layers at load. Automatic follows the artifact default
// (as stored unless it selects Dense8), with the stored weights always used for lossless runs.
enum class DenseWeights : std::uint8_t { Dense8, Mixed8, Exact, Automatic };
enum class Mistral5ReferenceExperts : std::uint8_t { Mxfp8, Bf16 };

enum class KvCapacityMode : std::uint8_t {
    Explicit,
    Automatic,
};

struct KvCapacityPolicy {
    KvCapacityMode mode           = KvCapacityMode::Explicit;
    std::uint32_t explicit_tokens = 2048;

    [[nodiscard]] static constexpr KvCapacityPolicy
    explicit_capacity(std::uint32_t tokens) noexcept {
        return KvCapacityPolicy{KvCapacityMode::Explicit, tokens};
    }

    [[nodiscard]] static constexpr KvCapacityPolicy automatic() noexcept {
        return KvCapacityPolicy{KvCapacityMode::Automatic, 0};
    }
};

// The head a drafter ranks its candidates with: the model's full head (Full), screened where a screen applies, or
// the artifact's proposal head (Optimized, --lm-head-draft: tools.convert --proposal's most frequent tokens, or
// Inkling 2's shortlist from its stored ranking). Drafts only: verification keeps the output.
enum class ProposalHead : std::uint8_t {
    Full,
    Optimized,
    // Startup resolves it, per artifact, to the head measured fastest (Engine::options() then reports Full or
    // Optimized): Optimized where the artifact carries a proposal head and a drafter that takes it runs, except the
    // Qwen3.8-27B FP8 and NVFP4 heads under DFlash2 and DSpine, whose screened full head decoded 1.7-1.8 % faster
    // (docs/maintainer/dflash.md), Qwen3.8-Flash-Next and Inkling 2 under DFlash2 (chat prompts, 2026-12-13: the
    // proposal head 0.8 % slower on Dense8 and level on FP4-Local and IQ3_S; Inkling's shortlist 1.2 % slower over
    // eight, 1-5.4 % faster in English but 24 % slower on a translation whose words it mostly lacks), and the
    // offloaded-expert Qwen3.5 artifacts (the 122B's MTP rounds gained nothing); Full everywhere else.
    Auto,
};

// Where the Vision tower's weights live between encodes (--vision-offload).
enum class VisionOffload : std::uint8_t { Auto, On, Off };

enum class SpeculativeBackend : std::uint8_t {
    None,
    Mtp,
    DFlash,
    DFlash2,
    DSpark, // Inkling 2's DFlash-style block drafter with its Markov head (the artifact's dspark component)
    // A DSpine drafter (Tencent DSpine): a standalone artifact (SpeculativeOptions::draft_model) beside a
    // Qwen3.5-family model, verified as DFlash2's proposals are (docs/maintainer/dspine.md).
    DSpine,
};

// Automatic tree verification considers, besides the chain, trees of these many columns
// (anchor included) for all-neural rounds of at most kDraftTreeAutoMaxBatch rows.
inline constexpr std::uint32_t kDraftTreeAutoMaxBatch = 4;

[[nodiscard]] constexpr std::array<std::uint32_t, 2>
draft_tree_auto_widths(std::uint32_t draft_tokens) noexcept {
    return {draft_tokens + 5U, draft_tokens + 9U};
}

// How a snapshot's linear-attention recurrent state (FP32 on the Device) is stored on the Host
// tier. Fp32 is exact; Fp24 (sign, exponent and the 15 high mantissa bits, rounded to nearest
// even) and Bf16 shrink the Host image, and a snapshot restored from the Host then resumes from a
// rounded state. Device snapshots stay exact.
enum class HybridHostStatePrecision : std::uint8_t { Fp32, Fp24, Bf16 };

// What a benchmark's requests are, in the route trace (Engine::mark_route_trace_phase): its CUDA-graph priming requests,
// a test's warm-up repetitions, or its measured ones.
enum class RouteTracePhase : std::uint32_t { Prime = 0, Warmup = 1, Measured = 2 };

// Where Qwen3.8-Flash-Next's n-gram table lives while serving.
enum class NgramResidency : std::uint8_t {
    Auto,   // the whole table in RAM when the RAM ledger still keeps every expert resident, else Volume
    Ram,    // the whole table read into pinned RAM at startup
    Volume, // rows read from the volume on demand through a small row cache
};

// The CLI spelling: auto, ram or volume.
inline NgramResidency parse_ngram_residency(std::string_view value) {
    if (value == "auto") { return NgramResidency::Auto; }
    if (value == "ram") { return NgramResidency::Ram; }
    if (value == "volume") { return NgramResidency::Volume; }
    throw std::invalid_argument("--ngram-residency must be auto, ram or volume");
}

// Which offloaded routed experts (Qwen3.8-Flash-Next, the Qwen3.5-122B-A10B) keep a copy in Host RAM when VRAM
// cannot hold them all.
enum class ExpertRamLayout : std::uint8_t {
    Exclusive, // only the experts VRAM does not hold, plus shadows for what a prefill borrows (the SSD tier)
    Full,      // every expert, whenever the RAM ledger allows it (else the SSD tier with the ledger's share)
};

// The CLI spelling: exclusive or full.
inline ExpertRamLayout parse_expert_ram_layout(std::string_view value) {
    if (value == "exclusive") { return ExpertRamLayout::Exclusive; }
    if (value == "full") { return ExpertRamLayout::Full; }
    throw std::invalid_argument("--expert-ram-layout must be exclusive or full");
}

inline const char* expert_ram_layout_name(ExpertRamLayout layout) {
    return layout == ExpertRamLayout::Exclusive ? "exclusive" : "full";
}

// The layout without --expert-ram-layout, by model: Qwen3.8-Flash-Next exclusive (Full's decode speed with 4-6 GiB
// less RAM, design §19.3.7, 2026-10-29), the Qwen3.5-122B-A10B full (exclusive's 3.9 GiB less RAM cost 1.0 % of its
// decode after a 32K prompt and 0.4 % of prefill, 2026-10-30; its design §11.3), Qwen4-35B-A3B exclusive, but full for FP8
// experts that decode in place where RAM holds every one.
inline constexpr const char* kExpertRamLayoutDefaults = "exclusive for Qwen3.8-Flash-Next and Qwen4-35B-A3B, whose FP8 experts take full where RAM holds them; full for the 122B and Mistral 5";

} // namespace infernix
