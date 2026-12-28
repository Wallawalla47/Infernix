#pragma once

// Next-token distribution comparison for infernix-perplexity: a reference run saves each scored
// position's most probable tokens, and a later run of the same corpus windows measures its
// KL divergence from them.

#include "evaluation.h"
#include "infernix/types/basic.h"
#include "infernix/types/score.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace infernix::perplexity {

// Most probable tokens a reference keeps per scored position: the most Engine::score_tokens returns,
// so the KL lower bound resolves as much of the distribution as scoring can.
inline constexpr std::uint32_t kReferenceTopTokens = kMaximumScoreTopTokens;

// FP32 rounding can put a log-probability a little above 0 (kLogProbabilityOvershoot, evaluation.h) and a row's top
// mass a little above 1 (a few units in the last place); more than these is no distribution (candidates RX-178): the
// reader refuses such a reference row and the divergence such a pair of rows.
inline constexpr double kTopMassOvershoot = 1.0e-3;

// The scoring a reference describes; a comparison must repeat it exactly.
struct ReferenceHeader {
    std::string corpus_id;
    std::string mode;
    std::uint32_t context = 0;
    std::uint32_t stride  = 0;
    std::uint32_t top_k   = kReferenceTopTokens;
    // vocabulary_fingerprint() of the scoring model's vocabulary (version 2, RX-1255): the stored top ids and the input
    // fingerprints mean the same tokens only under the same vocabulary, which the input hash alone does not show (a
    // tokenizer with the corpus's tokens at the same ids but other spellings elsewhere would compare other tokens).
    std::string vocabulary;
};

// The fingerprint of a vocabulary of `size` token ids: FNV-1a 64 over each id's spelling as `spell(id)` gives its bytes
// (Engine::detokenize_bytes of that one id), each preceded by its length (four little-endian bytes), as 16 hex digits.
template <class Spell>
[[nodiscard]] std::string vocabulary_fingerprint(std::uint64_t size, Spell&& spell) {
    std::uint64_t hash = 14695981039346656037ULL;
    const auto mix     = [&](unsigned char byte) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    };
    for (std::uint64_t id = 0; id < size; ++id) {
        const std::string bytes = spell(static_cast<TokenId>(id));
        const auto length       = static_cast<std::uint32_t>(bytes.size());
        for (int shift = 0; shift < 32; shift += 8) { mix(static_cast<unsigned char>(length >> shift)); }
        for (const char c : bytes) { mix(static_cast<unsigned char>(c)); }
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; --i, hash >>= 4) { out[static_cast<std::size_t>(i)] = kHex[hash & 0xF]; }
    return out;
}

// One scored window: its stream, target range and input fingerprint, then per scored position
// the target token's log-probability and the top_k most probable tokens, most probable first.
struct ReferenceWindow {
    std::uint32_t stream_index = 0;
    std::uint64_t target_begin = 0;
    std::uint64_t target_end   = 0;
    std::uint64_t input_hash   = 0;
    std::vector<float> target_logprobs;
    std::vector<TokenId> top_ids;
    std::vector<float> top_logprobs;
};

// FNV-1a over the window's input token ids.
[[nodiscard]] std::uint64_t token_fingerprint(std::span<const TokenId> tokens) noexcept;

// Native-endian binary reference file: a header, the windows in scoring order, and an end marker.
// The file is written beside its name (`<path>.tmp`) and put in place by finish(), so a run that fails or stops
// first leaves an earlier reference of that name as it was (candidates DR-488), and each window is checked as the
// reader checks it (candidates DR-484): a row the reader would refuse is refused when it is written.
class ReferenceWriter {
public:
    ReferenceWriter(const std::filesystem::path& path, const ReferenceHeader& header);
    ReferenceWriter(ReferenceWriter&& other) noexcept;
    ReferenceWriter& operator=(ReferenceWriter&&) = delete;
    ~ReferenceWriter();
    void write(const ReferenceWindow& window);
    void finish();

private:
    std::filesystem::path path_;
    std::filesystem::path staging_;
    std::ofstream out_;
    std::uint32_t top_k_ = 0;
    bool finished_       = false;
    std::vector<TokenId> row_ids_;
};

// A reference window's stored target log-probabilities against the tokens they were scored for (`targets`, one per
// position): a target in the row's top tokens must have that entry's log-probability, and one outside them cannot be
// more probable than the row's last top token (candidates DR-485), nor bring the listed probabilities and its own
// above 1 (by more than kTopMassOvershoot). Throws std::runtime_error naming the position.
void check_reference_targets(const ReferenceWindow& window, std::span<const TokenId> targets, std::uint32_t top_k,
                             const std::filesystem::path& path);

class ReferenceReader {
public:
    explicit ReferenceReader(const std::filesystem::path& path);
    [[nodiscard]] const ReferenceHeader& header() const noexcept { return header_; }
    // The next window; throws when the reference has no more windows.
    [[nodiscard]] ReferenceWindow next();
    // The next window, or nothing at the end of the reference (which then needs no finish()); reaching the end
    // marker throws if any byte follows it. Every row is checked
    // before it is returned: a finite target log-probability, finite top scores most probable first (equal scores
    // kept in their stored order), and distinct non-negative ids; a bad row throws naming the file, window and
    // position (candidates RX-74). The ids are the vocabulary's whose fingerprint the header records (version 2); a
    // version-1 reference, which records none, is refused: it is regenerated (RX-1255).
    [[nodiscard]] std::optional<ReferenceWindow> try_next();
    // Throws unless every window has been read and the end marker is the end of the file (a missing marker, more
    // windows and trailing bytes are told apart). A caller that stops early on purpose does not call it.
    void finish();

private:
    void verify_end();

    bool ended_ = false;
    std::filesystem::path path_;
    std::ifstream in_;
    ReferenceHeader header_;
    std::vector<TokenId> row_ids_; // one row's ids, sorted to find a repeat (reused across rows)
};

// One position's comparison with its reference.
struct PositionDivergence {
    // KL(reference || evaluated) between the two distributions coarsened to the reference's top
    // tokens plus one bucket for every other token: a lower bound of the full KL divergence.
    double kl = 0.0;
    // The reference's top-token probability mass (how much of it the bound resolves).
    double reference_top_mass = 0.0;
    bool top1_match           = false;
    // Evaluated minus reference negative log-likelihood of the target token.
    double delta_nll = 0.0;
    // By how much the larger of the two top masses passes 1, as rounding lets it (at most kTopMassOvershoot): such a row's bound can lie
    // that much below the true divergence, below 0 even.
    double excess = 0.0;
};

// reference_logprobs and evaluated_logprobs hold the reference's top tokens' log-probabilities
// under each distribution, in the reference's order.
[[nodiscard]] PositionDivergence position_divergence(std::span<const float> reference_logprobs,
                                                     std::span<const float> evaluated_logprobs,
                                                     bool top1_match, float reference_target,
                                                     float evaluated_target);

// Divergence statistics by context length: the number of tokens before the predicted one, in
// buckets [0,1K), [1K,2K), [2K,4K), ... doubling.
class DivergenceAggregate {
public:
    void add(std::uint64_t context_tokens, const PositionDivergence& value);
    void add(const DivergenceAggregate& other);
    [[nodiscard]] std::uint64_t positions() const noexcept { return overall_.count; }
    [[nodiscard]] double mean_kl() const;
    [[nodiscard]] double top1_agreement() const;
    // Overall statistics with KL quantiles, and per-bucket statistics.
    [[nodiscard]] nlohmann::json to_json() const;
    // Overall statistics only (one window's entry in the report).
    [[nodiscard]] nlohmann::json summary_json() const { return overall_.to_json(); }
    // Mean KL by bucket, "label mean" pairs for a log line.
    [[nodiscard]] std::string bucket_summary() const;

private:
    struct Sums {
        std::uint64_t count        = 0;
        std::uint64_t top1_matches = 0;
        double kl                  = 0.0;
        double kl_squares          = 0.0;
        double delta_nll           = 0.0;
        double reference_top_mass  = 0.0;
        std::uint64_t rounded      = 0; // positions with an excess
        double largest_excess      = 0.0;
        void add(const PositionDivergence& value);
        void add(const Sums& other);
        [[nodiscard]] nlohmann::json to_json() const;
    };

    Sums overall_;
    std::vector<Sums> buckets_;
    std::vector<double> values_;
};

} // namespace infernix::perplexity
