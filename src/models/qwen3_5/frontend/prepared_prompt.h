#pragma once

#include "runtime/contract/resources.h"
#include "runtime/prefix_cache/tap_planner.h"

#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/vision_patches.h"
#include "runtime/speculative/ngram_proposer.h"
#include "runtime/speculative/record_predictor.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace infernix::models::qwen3_5 {

namespace frontend {
struct ToolCallOutputContract;
}

inline constexpr std::uint64_t kRawPatchesPerVisionToken  = 4;
// Aggregate prompt capacity and one-item execution capacity are intentionally distinct. Multiple
// media items are retained by one prepared prompt but pass through the Vision tower sequentially.
inline constexpr std::uint64_t kMaximumPromptVisionTokens = 32'768;
inline constexpr std::uint64_t kMaximumPromptVisionRawPatches =
    kMaximumPromptVisionTokens * kRawPatchesPerVisionToken;
inline constexpr std::uint64_t kMaximumVisionItemTokens = 16'384;
inline constexpr std::uint64_t kMaximumVisionItemRawPatches =
    kMaximumVisionItemTokens * kRawPatchesPerVisionToken;

struct PreparedMediaPayload {
    // The Vision patch projection's input in one of its two forms (VisionPatchData): a video's exact row-major BF16
    // words, or a still's 8-bit samples.
    std::unique_ptr<std::uint16_t[]> patches;
    std::size_t patch_elements = 0;
    std::unique_ptr<std::uint8_t[]> samples;
    std::size_t sample_bytes = 0;
    std::vector<std::int32_t> equal_groups; // VisionPatchData::equal_groups

    [[nodiscard]] std::span<std::uint16_t> mutable_span() noexcept {
        return {patches.get(), patch_elements};
    }

    [[nodiscard]] std::span<const std::uint16_t> span() const noexcept {
        return {patches.get(), patch_elements};
    }

    [[nodiscard]] std::span<std::uint8_t> mutable_samples() noexcept { return {samples.get(), sample_bytes}; }

    [[nodiscard]] VisionPatchData data() const noexcept { return {span(), {samples.get(), sample_bytes}, equal_groups}; }
    [[nodiscard]] std::size_t patch_count() const noexcept { return data().patch_count(); }
};

enum class PromptModality : std::uint8_t {
    Image = 1,
    Video = 2,
};

struct VisionGrid {
    std::int32_t temporal = 0;
    std::int32_t height   = 0;
    std::int32_t width    = 0;
};

struct TokenSpan {
    std::size_t begin = 0;
    std::size_t count = 0;
};

struct VisionItem {
    PromptModality modality = PromptModality::Image;
    VisionGrid grid;
    // The submitted media's display size before Vision resizing (PromptSummary::media).
    MediaGeometry source;
    std::size_t patch_begin = 0;
    std::size_t patch_count = 0;
    // SHA-256 of the owned encoded media bytes. Grid/modality/span identity is carried
    // separately so this digest binds the content without retaining the request payload.
    std::array<std::uint8_t, 32> content_digest{};
    std::vector<double> timestamps;
    std::vector<TokenSpan> token_spans;
};

enum class RewriteCheckpointKind : std::uint8_t {
    TurnClosure,
    ResponseReplay,
};

struct RewriteCheckpointSpec {
    RewriteCheckpointKind kind = RewriteCheckpointKind::TurnClosure;
    std::uint32_t frontier     = 0;
    // The actual state to retain; restoring it recomputes any closing structure before frontier.
    std::uint32_t recovery_frontier = 0;
};

struct PromptIdentity {
    bool reusable = true;
    std::optional<RewriteCheckpointSpec> rewrite_checkpoint;
    // Exact token frontiers at which this serialization can agree with a typed rewrite captured
    // by an earlier turn. Prefill splits at these frontiers so resumed and root execution use the
    // same GDN decomposition; they are not capture requests by themselves.
    std::vector<std::uint32_t> rewrite_execution_frontiers;
};

struct PrepareStats {
    double seconds                       = 0.0;
    double media_preprocess_seconds      = 0.0;
    double media_preprocess_work_seconds = 0.0;
    double tokenize_seconds              = 0.0;
    std::size_t media_items              = 0;
    std::size_t media_bytes              = 0;
    std::uint64_t raw_patches            = 0;
    std::uint64_t vision_tokens          = 0;
    std::uint64_t attention_pairs        = 0; // Informational; not enforced against any budget.
    std::size_t patch_bytes              = 0;
    std::size_t media_cache_hits         = 0;
    std::size_t media_cache_misses       = 0;
    std::size_t media_singleflight_waits = 0;
    std::size_t built_patch_bytes        = 0;
    std::size_t reused_patch_bytes       = 0;
    // Instruction turns whose role preparation lowered because the active chat template cannot
    // render them where they arrived. 0 when the template renders every position it received.
    std::size_t instruction_role_lowerings = 0;
};

// The one-shot ngram index of a prepared prompt. Planning moves the index out before the prompt is
// ever copied, so a copy carries no index instead of sharing a mutable one.
struct PreparedNgramIndexSlot {
    std::unique_ptr<runtime::speculative::NgramProposer> index;

    PreparedNgramIndexSlot() noexcept                                    = default;
    PreparedNgramIndexSlot(PreparedNgramIndexSlot&&) noexcept            = default;
    PreparedNgramIndexSlot& operator=(PreparedNgramIndexSlot&&) noexcept = default;
    PreparedNgramIndexSlot(const PreparedNgramIndexSlot&) noexcept {}
    PreparedNgramIndexSlot& operator=(const PreparedNgramIndexSlot&) noexcept {
        index.reset();
        return *this;
    }
    ~PreparedNgramIndexSlot() = default;
};

// Prompt boundary facts for hybrid prefix-cache tap placement
// (docs/maintainer/hybrid-prefix-cache-spec.md §7.1). Frontiers are exact token positions.
struct PreparedTapHints {
    std::vector<runtime::prefix_cache::TapHint> hints;
};

struct PreparedPromptData {
    // Proposal-only sources, never part of target tokens, positions or cache identity.
    std::vector<std::vector<TokenId>> ngram_sources;
    std::vector<TokenId> ngram_boundaries;
    std::vector<runtime::speculative::NgramSourceView> ngram_archive_sources;
    std::shared_ptr<const runtime::speculative::NgramSnapshot> ngram_snapshot;
    std::shared_ptr<const runtime::speculative::RecordSources> records; // for the reply's lists (record_predictor.h); null: none
    // The request's live ngram index over token_ids and ngram_sources, present with
    // FrontendOptions::ngram_index_enabled. Preparation builds it so admission only moves it into the request.
    PreparedNgramIndexSlot ngram_index;
    bool one_token = false; // PromptOptions::one_token: without an index, as no round can draft
    // Hybrid prefix-cache lookup keys over token_ids (program/prefix/block_keys.h): one chained
    // hash per full 64-token block and, with media, one cumulative Vision key per block.
    std::vector<std::uint64_t> block_hashes;
    std::vector<std::uint64_t> block_extras;
    std::vector<TokenId> token_ids;
    std::vector<std::uint8_t> token_types;
    std::vector<std::int32_t> positions;
    std::int32_t rope_delta = 0;
    // One immutable payload per Vision item, in the same order as vision_items.
    std::vector<std::shared_ptr<const PreparedMediaPayload>> media_payloads;
    std::vector<VisionItem> vision_items;
    PromptIdentity identity;
    PreparedTapHints tap_hints;
    // Token frontiers where each earlier assistant reply's generated ids begin, one a reply, in order: a request
    // that resumed from an endpoint at or past the last one echoed its latest reply token for token. A reply whose
    // reasoning is empty begins inside one token of the rendered history (the "\n\n" of `<think>\n\n</think>`), so
    // its frontier is the first token boundary past that token, which no resume from generated ids reaches.
    std::vector<std::uint32_t> reply_frontiers;
    // Whether the history shows that the client sends back all the next reply can hold: thinking is off, so that is text
    // and calls, or some earlier reply holds its reasoning. A reply that had none comes back token for token from a
    // client that drops reasoning too, which says nothing about the next one.
    bool returns_reasoning = false;
    std::shared_ptr<const frontend::ToolCallOutputContract> tool_call_output;
    bool starts_in_reasoning = false;
    // A chat prompt with thinking off on a model that runs LoopCD-Hidden (FrontendOptions::loop_cd): it runs without it,
    // and its block keys carry that (prompt_block_keys), so it shares no cached state with prompts that run with it.
    bool loop_cd_off = false;
    // A model with a loop adapter: the passes this prompt runs (PromptOptions::loop_passes resolved; 0 without a loop),
    // and its block keys' mark: the depth when shallower than the visits' (a state of another depth is not this one's),
    // else 0.
    std::uint32_t loop_passes = 0;
    std::uint32_t loop_mark   = 0;
    // Whether the prompt's states differ from those the same tokens leave by default: its blocks' extra keys say so
    // (prompt_identity_extra), and a snapshot inside its first block, keyed by its tokens alone, could not.
    [[nodiscard]] bool marked() const noexcept { return loop_cd_off || loop_mark != 0 || ablation_cut; }
    // --dynamic-ablation: a prompt the Program runs with the sidecar's cut (its gate cut the request). Never set by the
    // frontend: the Program keys a copy with it (prompt_block_keys), so a cut request's blocks share no cached state
    // with a stock one's.
    bool ablation_cut = false;
    std::string continuation_content;
    PrepareStats prepare;

    [[nodiscard]] std::span<const std::int32_t> position_axis(int axis) const;

    [[nodiscard]] bool has_media() const noexcept { return !vision_items.empty(); }
};

class PreparedPromptAccess {
public:
    [[nodiscard]] static const PreparedPromptData& view(const PreparedPrompt& prompt);
    [[nodiscard]] static PreparedPromptData take(PreparedPrompt&& prompt);
};

} // namespace infernix::models::qwen3_5
