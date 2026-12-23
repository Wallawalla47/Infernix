#pragma once

// llama.cpp's KL-divergence measurement (tools/perplexity/perplexity.cpp of build b10221), reproduced so
// that Infernix and llama.cpp are scored by one definition: the
// `_logits_` base file llama-perplexity --kl-divergence-base writes and reads, the per-position values its
// --kl-divergence mode computes against a base row, and its final summary, printed in its format.
//
// A base file holds "_logits_", the context n_ctx (u32), the vocabulary (i32), the chunk count (i32) and the
// chunks' tokens (i32, n_ctx per chunk); then, per chunk, one row for each position n_ctx/2 .. n_ctx-2 (the
// row of position r predicts token r + 1). A row is row_words() uint16 words: the first four hold two
// binary32 values, the scale s and the minimum log-probability m, then one code c per token, its
// log-probability being s * c + m (codes are 0 for logits more than 16 below the maximum), padded to an even
// count. All native-endian, as llama.cpp writes it.

#include "infernix/types/basic.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iosfwd>
#include <span>
#include <string>
#include <vector>

namespace infernix::certify::llama {

struct BaseHeader {
    std::uint32_t context = 0;
    std::int32_t vocab    = 0;
    std::int32_t chunks   = 0;
    std::vector<TokenId> tokens; // chunks x context

    [[nodiscard]] std::uint32_t first_row() const noexcept { return context / 2; }
    [[nodiscard]] std::uint32_t rows_per_chunk() const noexcept { return context - 1 - context / 2; }
    [[nodiscard]] std::size_t row_words() const noexcept { return 2 * ((static_cast<std::size_t>(vocab) + 1) / 2) + 4; }
    [[nodiscard]] std::span<const TokenId> chunk(std::size_t index) const {
        return std::span<const TokenId>(tokens).subspan(index * context, context);
    }
    // The byte offset of chunk `chunk`'s row `row` (0 .. rows_per_chunk() - 1) in the file.
    [[nodiscard]] std::uint64_t row_offset(std::size_t chunk, std::size_t row) const noexcept;
};

// One row as llama.cpp's writer encodes a logits row (its log_softmax with a uint16 output).
void encode_row(std::span<const float> logits, std::span<std::uint16_t> row);

[[nodiscard]] float row_scale(std::span<const std::uint16_t> row) noexcept;
[[nodiscard]] float row_min_log_prob(std::span<const std::uint16_t> row) noexcept;
// The base log-probability of `token`, s * c + m in binary32.
[[nodiscard]] float row_log_prob(std::span<const std::uint16_t> row, TokenId token) noexcept;

class BaseWriter {
public:
    BaseWriter(const std::filesystem::path& path, const BaseHeader& header);
    // The rows of the next position, in order: rows_per_chunk() per chunk.
    void write_row(std::span<const float> logits);
    // Throws unless every row has been written.
    void finish();

private:
    std::filesystem::path path_;
    std::ofstream out_;
    std::vector<std::uint16_t> row_;
    std::uint64_t remaining_ = 0;
};

class BaseReader {
public:
    explicit BaseReader(const std::filesystem::path& path);
    [[nodiscard]] const BaseHeader& header() const noexcept { return header_; }
    // The next chunk's rows, rows_per_chunk() x row_words() words.
    [[nodiscard]] std::vector<std::uint16_t> next_chunk();
    // Throws unless every chunk has been read and nothing follows.
    void finish();
    // Chunk `chunk`'s row `row` read through its own stream (any order; one stream per thread).
    static void read_row(std::ifstream& in, const BaseHeader& header, std::size_t chunk, std::size_t row,
                         std::span<std::uint16_t> out);

private:
    std::filesystem::path path_;
    std::ifstream in_;
    BaseHeader header_;
    std::int32_t read_chunks_ = 0;
};

// One position, as llama.cpp's --kl-divergence mode computes it against a base row.
struct Position {
    double kld       = 0.0;   // sum over tokens with base log-probability above -16 of p_base (log p_base - log q)
    float p_diff     = 0.0F;  // q(target) - p_base(target)
    bool same_top    = false; // the evaluated and base most probable tokens agree (each: lowest id among equals)
    float nll        = 0.0F;  // -log q(target)
    float nll_base   = 0.0F;  // -log p_base(target)
    // The decode path's form of kld (compare_bucket): the same sum over the target and the base's most
    // probable tokens, the rest of the sum's tokens as one bucket. A lower bound of kld (the log-sum
    // inequality); every arm reports it, so the decode arms' approximation is measured on the prompt arms.
    double kld_top   = 0.0;
};

// Every value rounded to the nearest BF16 (ties to even), kept as binary32: logits at one precision for
// engines whose heads write FP32 and BF16 (infernix-certify --round-logits bf16).
void round_to_bf16(std::span<float> values) noexcept;

// The same rounding at a softcapped model's own point (--round-logits bf16 --softcap C): each logit read as
// C * tanh(x / C) of a head's sum x, which is recovered in binary64 (x = C * atanh(y / C)), rounded to the nearest
// BF16 (ties to even) and capped again (binary64, rounded once to binary32). Inkling 2 rounds its head's sums before
// the softcap, so an engine whose head writes FP32 is compared with the model's BF16 logits at their rounding point
// rather than after the cap. A saturated logit (|y| >= C) and a non-finite one stay as they are.
void round_to_bf16_under_softcap(std::span<float> values, double cap) noexcept;

// Whether a logits row holds a finite value. A row of only -inf (every token masked) is no distribution: its
// log-sum is NaN, and its default top token would count as agreement (candidates RX-130).
[[nodiscard]] bool has_finite_logit(std::span<const float> logits) noexcept;

// From the evaluated run's whole logits row, in llama.cpp's arithmetic. The row must hold a finite logit
// (has_finite_logit); -inf entries (masked tokens) are allowed beside it, NaN and +inf are refused (candidates RX-180:
// a finite value BF16 rounding carried past its largest). llama.cpp adds the log-sum back to the largest logit in
// FP32; a row whose logits share an offset so large that this loses more than kNormalizationLoss is refused, as that
// arithmetic would report a distribution that is not the row's (candidates RX-179). The loss is at most half FP32's
// spacing at the largest logit, so only rows whose largest logit is 32,768 or more in magnitude can be refused.
inline constexpr double kNormalizationLoss = 1.0e-3;
[[nodiscard]] Position compare_logits(std::span<const float> logits, std::span<const std::uint16_t> base, TokenId target);

// The tokens of the KL sum (base log-probability above -16), ascending.
[[nodiscard]] std::vector<TokenId> kl_support(std::span<const std::uint16_t> base, std::int32_t vocab);
// The base's most probable token (the lowest id among equal codes).
[[nodiscard]] TokenId base_top(std::span<const std::uint16_t> base, std::int32_t vocab);

// From the evaluated run's log-probabilities of kl_support's tokens (in its order) and of the target, and
// whether its most probable token is base_top: what another base file gives (llama-compare).
[[nodiscard]] Position compare_observed(std::span<const std::uint16_t> base, std::int32_t vocab,
                                        std::span<const TokenId> support, std::span<const float> log_probs,
                                        float target_log_prob, bool same_top, TokenId target);

// Most tokens a decode step observes (the Engine's kMaximumObservedTokens): the target and the base's 255
// most probable others.
inline constexpr std::size_t kObservedTokens = 256;

// What a decode step needs of its base row: the tokens it observes (the target first, then the base's most
// probable others by code, the lowest id first among equal codes, at most kObservedTokens in all), their
// base log-probabilities, the base probability mass of the KL sum's tokens (base log-probability above -16)
// and the base's most probable token.
struct BucketRow {
    TokenId target = 0;
    TokenId top    = 0;
    double support_mass = 0.0;
    std::vector<TokenId> tokens;
    std::vector<float> log_probs;
};

[[nodiscard]] BucketRow bucket_row(std::span<const std::uint16_t> base, std::int32_t vocab, TokenId target);

// From the evaluated log-probabilities of row.tokens (in its order) and whether its most probable token is
// row.top: llama.cpp's terms for the observed tokens of the KL sum, plus one term P log(P / Q) for the rest
// of its tokens (P their base mass, Q the evaluated mass outside the observed tokens; none when either is not
// positive). kld and kld_top both hold that value; nll, p_diff and same_top are exact.
[[nodiscard]] Position compare_bucket(const BucketRow& row, std::span<const float> log_probs, bool same_top);

// llama.cpp's accumulation and final summary ("====== Perplexity statistics ======" onwards).
class Summary {
public:
    void add(const Position& value);
    [[nodiscard]] std::uint64_t count() const noexcept { return count_; }
    // The summary text, line for line as llama-perplexity prints it.
    [[nodiscard]] std::string text() const;
    [[nodiscard]] nlohmann::json to_json() const;

private:
    double sum_nll_ = 0, sum_nll2_ = 0, sum_nll_base_ = 0, sum_nll_base2_ = 0, sum_nll_nll_base_ = 0;
    double sum_kld_ = 0, sum_kld2_ = 0, sum_p_diff_ = 0, sum_p_diff2_ = 0, sum_p_diff4_ = 0;
    std::uint64_t same_top_ = 0, count_ = 0;
    std::vector<float> kld_, p_diff_;
};

// A digest of outputs as an arm produced them, before any display rounding (--round-logits): FNV-1a over the bytes
// taken as little-endian 64-bit words (a short tail zero-padded), the byte count folded in last. A row's digest is
// over its values; a chunk's is the same over its rows' digests in order (tools/quality/llama_kld.py's same_outputs).
// Equal digests mean the same outputs; equal per-position statistics do not (candidates RX-77: against the reference
// row [3, 2, 2, 0], the rows [3, 4, 2, 0] and [3, 2, 4, 0] pick different winners and give one CSV row). One differing
// word always changes the digest (each step is a bijection of the state).
[[nodiscard]] std::uint64_t output_digest(const void* bytes, std::size_t count) noexcept;
template <class T>
[[nodiscard]] std::uint64_t output_digest(std::span<const T> values) noexcept {
    return output_digest(values.data(), values.size_bytes());
}
// Sixteen lowercase hex digits.
[[nodiscard]] std::string digest_hex(std::uint64_t digest);

// One row per position for the paired statistics (tools/quality/llama_kld.py): chunk, position, and
// Position's fields (kld, p_diff, same_top, nll, nll_base, kld_top). A row that cannot be written throws, and close()
// flushes and closes the file, throwing if that fails: an arm publishes its summary and JSON (which declare rows())
// only after close(), so a short CSV never stands beside success metadata (candidates RX-131).
// Rows written to PATH.partial; publish() renames it to PATH once the run's input was whole, and a writer destroyed
// unpublished removes it: a rerun that fails leaves the previous report as it was (RX-1299).
class PositionWriter {
public:
    explicit PositionWriter(const std::filesystem::path& path);
    ~PositionWriter();
    PositionWriter(const PositionWriter&)            = delete;
    PositionWriter& operator=(const PositionWriter&) = delete;
    void add(std::uint32_t chunk, std::uint32_t position, const Position& value);
    void close();
    void publish();
    [[nodiscard]] std::uint64_t rows() const noexcept { return rows_; }

private:
    std::filesystem::path path_;
    std::filesystem::path staging_;
    std::ofstream out_;
    std::uint64_t rows_ = 0;
    bool published_     = false;
};

} // namespace infernix::certify::llama
