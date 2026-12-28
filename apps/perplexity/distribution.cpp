#include "distribution.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace infernix::perplexity {
namespace {

constexpr std::array<char, 8> kMagic{'N', 'I', 'N', 'F', 'T', 'O', 'P', 'K'};
constexpr std::uint32_t kVersion   = 2; // 2: the header records the vocabulary's fingerprint (RX-1255)
constexpr std::uint32_t kEndMarker = std::numeric_limits<std::uint32_t>::max();
// Bucket 0 holds contexts below 1024 tokens; bucket b>0 holds [1024*2^(b-1), 1024*2^b).
constexpr std::uint64_t kFirstBucketTokens = 1024;

// The row checks of ReferenceReader (defined below), which ReferenceWriter applies to what it writes.
void check_rows(const ReferenceWindow& window, std::uint32_t top_k, const std::filesystem::path& path,
                std::vector<TokenId>& ids);

template <class T>
void write_pod(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <class T>
void write_array(std::ofstream& out, const std::vector<T>& values) {
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(T)));
}

void write_string(std::ofstream& out, const std::string& value) {
    write_pod(out, static_cast<std::uint32_t>(value.size()));
    out.write(value.data(), static_cast<std::streamsize>(value.size()));
}

template <class T>
T read_pod(std::ifstream& in, const std::filesystem::path& path) {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) { throw std::runtime_error("truncated top-token reference: " + path.string()); }
    return value;
}

template <class T>
std::vector<T> read_array(std::ifstream& in, std::size_t count, const std::filesystem::path& path) {
    std::vector<T> values(count);
    in.read(reinterpret_cast<char*>(values.data()),
            static_cast<std::streamsize>(count * sizeof(T)));
    if (!in) { throw std::runtime_error("truncated top-token reference: " + path.string()); }
    return values;
}

std::string read_string(std::ifstream& in, const std::filesystem::path& path) {
    const auto size = read_pod<std::uint32_t>(in, path);
    if (size > 4096) { throw std::runtime_error("invalid top-token reference: " + path.string()); }
    std::string value(size, '\0');
    in.read(value.data(), size);
    if (!in) { throw std::runtime_error("truncated top-token reference: " + path.string()); }
    return value;
}

std::size_t bucket_of(std::uint64_t context_tokens) {
    std::size_t bucket = 0;
    for (std::uint64_t limit = kFirstBucketTokens; context_tokens >= limit; limit *= 2) {
        ++bucket;
    }
    return bucket;
}

std::string token_label(std::uint64_t tokens) {
    return tokens == 0 ? "0" : std::to_string(tokens / 1024) + "K";
}

std::pair<std::uint64_t, std::uint64_t> bucket_range(std::size_t bucket) {
    if (bucket == 0) { return {0, kFirstBucketTokens}; }
    return {kFirstBucketTokens << (bucket - 1), kFirstBucketTokens << bucket};
}

} // namespace

std::uint64_t token_fingerprint(std::span<const TokenId> tokens) noexcept {
    std::uint64_t hash = 14695981039346656037ULL;
    for (const TokenId token : tokens) {
        auto value = static_cast<std::uint32_t>(token);
        for (int byte = 0; byte < 4; ++byte) {
            hash ^= value & 0xffU;
            hash *= 1099511628211ULL;
            value >>= 8;
        }
    }
    return hash;
}

ReferenceWriter::ReferenceWriter(const std::filesystem::path& path, const ReferenceHeader& header)
    : path_(path), staging_(path.string() + ".tmp"), out_(staging_, std::ios::binary | std::ios::trunc),
      top_k_(header.top_k) {
    const auto abandon = [&] {
        out_.close();
        std::error_code ignored;
        std::filesystem::remove(staging_, ignored);
    };
    if (!out_) { throw std::runtime_error("cannot create top-token reference: " + staging_.string()); }
    out_.write(kMagic.data(), kMagic.size());
    write_pod(out_, kVersion);
    write_pod(out_, header.top_k);
    write_pod(out_, header.context);
    write_pod(out_, header.stride);
    write_string(out_, header.corpus_id);
    write_string(out_, header.mode);
    if (header.vocabulary.empty()) {
        abandon();
        throw std::logic_error("a top-token reference records its vocabulary's fingerprint");
    }
    write_string(out_, header.vocabulary);
    if (!out_) {
        abandon();
        throw std::runtime_error("cannot write top-token reference: " + path.string());
    }
}

ReferenceWriter::ReferenceWriter(ReferenceWriter&& other) noexcept
    : path_(std::move(other.path_)), staging_(std::move(other.staging_)), out_(std::move(other.out_)),
      top_k_(other.top_k_), finished_(other.finished_), row_ids_(std::move(other.row_ids_)) {
    other.finished_ = true; // the moved-from writer owns no staging file
}

ReferenceWriter::~ReferenceWriter() {
    if (finished_) { return; }
    out_.close();
    std::error_code ignored;
    std::filesystem::remove(staging_, ignored); // never published: the reference of this name, if any, is untouched
}

void ReferenceWriter::write(const ReferenceWindow& window) {
    const std::size_t positions = window.target_end - window.target_begin;
    if (window.target_logprobs.size() != positions || window.top_ids.size() != positions * top_k_ ||
        window.top_logprobs.size() != positions * top_k_) {
        throw std::logic_error("top-token reference window has inconsistent sizes");
    }
    check_rows(window, top_k_, path_, row_ids_);
    write_pod(out_, window.stream_index);
    write_pod(out_, window.target_begin);
    write_pod(out_, window.target_end);
    write_pod(out_, window.input_hash);
    write_array(out_, window.target_logprobs);
    write_array(out_, window.top_ids);
    write_array(out_, window.top_logprobs);
    if (!out_) { throw std::runtime_error("cannot write top-token reference: " + path_.string()); }
}

void ReferenceWriter::finish() {
    write_pod(out_, kEndMarker);
    out_.flush();
    if (!out_) { throw std::runtime_error("cannot write top-token reference: " + path_.string()); }
    out_.close();
    if (out_.fail()) { throw std::runtime_error("cannot write top-token reference: " + path_.string()); }
    std::error_code error;
    std::filesystem::rename(staging_, path_, error); // replaces an earlier reference of this name
    if (error) {
        throw std::runtime_error("cannot publish top-token reference " + path_.string() + ": " + error.message());
    }
    finished_ = true;
}

ReferenceReader::ReferenceReader(const std::filesystem::path& path)
    : path_(path), in_(path, std::ios::binary) {
    if (!in_) { throw std::runtime_error("cannot open top-token reference: " + path.string()); }
    std::array<char, 8> magic{};
    in_.read(magic.data(), magic.size());
    if (!in_ || magic != kMagic) { throw std::runtime_error("not a top-token reference: " + path.string()); }
    if (const auto version = read_pod<std::uint32_t>(in_, path); version != kVersion) {
        throw std::runtime_error("top-token reference " + path.string() + " is version " + std::to_string(version) +
                                 (version == 1 ? ", which records no vocabulary to check its token ids against: "
                                                 "regenerate it"
                                               : ", not " + std::to_string(kVersion)));
    }
    header_.top_k      = read_pod<std::uint32_t>(in_, path);
    header_.context    = read_pod<std::uint32_t>(in_, path);
    header_.stride     = read_pod<std::uint32_t>(in_, path);
    header_.corpus_id  = read_string(in_, path);
    header_.mode       = read_string(in_, path);
    header_.vocabulary = read_string(in_, path);
    if (header_.top_k == 0 || header_.top_k > kMaximumScoreTopTokens) {
        throw std::runtime_error("invalid top-token reference: " + path.string());
    }
}

namespace {

// Candidates RX-74: a NaN target gave a null mean change in NLL beside zero KL and full agreement, and a repeated id
// counted its probability twice, with nothing refused. Rows are checked here, the one reader every consumer
// (perplexity's --kl-reference, certify's --reference) goes through.
void check_rows(const ReferenceWindow& window, std::uint32_t top_k, const std::filesystem::path& path,
                std::vector<TokenId>& ids) {
    const std::size_t positions = window.target_logprobs.size();
    for (std::size_t row = 0; row < positions; ++row) {
        const auto refuse = [&](const std::string& what) {
            throw std::runtime_error("invalid top-token reference row: " + path.string() + " window " +
                                     std::to_string(window.stream_index) + " position " +
                                     std::to_string(window.target_begin + row) + ": " + what);
        };
        if (!std::isfinite(window.target_logprobs[row])) { refuse("the target log-probability is not finite"); }
        if (window.target_logprobs[row] > kLogProbabilityOvershoot) {
            refuse("the target log-probability " + std::to_string(window.target_logprobs[row]) + " is above 0");
        }
        const float* scores = window.top_logprobs.data() + row * top_k;
        const TokenId* top  = window.top_ids.data() + row * top_k;
        double mass         = 0.0;
        for (std::uint32_t i = 0; i < top_k; ++i) {
            if (!std::isfinite(scores[i])) { refuse("top score " + std::to_string(i) + " is not finite"); }
            if (scores[i] > kLogProbabilityOvershoot) {
                refuse("top score " + std::to_string(i) + " (" + std::to_string(scores[i]) + ") is above 0");
            }
            mass += std::exp(static_cast<double>(scores[i]));
            if (i > 0 && scores[i] > scores[i - 1]) {
                refuse("top score " + std::to_string(i) + " is above the one before it (scores are stored most "
                       "probable first)");
            }
            if (top[i] < 0) { refuse("top id " + std::to_string(i) + " is negative"); }
        }
        if (mass > 1.0 + kTopMassOvershoot) {
            refuse("the top tokens' probabilities sum to " + std::to_string(mass) + ", above 1");
        }
        // The target is one token, so it cannot be more probable than the recorded winner (candidates RX-413). The
        // target's id is not stored, so this is all a row alone shows (check_reference_targets checks the rest, given
        // the id); the allowance is the log-probability one
        // (kLogProbabilityOvershoot): both scores are FP32 roundings of a logit minus a log-sum-exp, and a tied
        // winner may differ in the last places.
        if (static_cast<double>(window.target_logprobs[row]) > static_cast<double>(scores[0]) + kLogProbabilityOvershoot) {
            refuse("the target log-probability " + std::to_string(window.target_logprobs[row]) +
                   " is above the most probable token's " + std::to_string(scores[0]));
        }
        ids.assign(top, top + top_k);
        std::sort(ids.begin(), ids.end());
        if (const auto repeat = std::adjacent_find(ids.begin(), ids.end()); repeat != ids.end()) {
            refuse("token " + std::to_string(*repeat) + " is listed twice");
        }
    }
}

} // namespace

void check_reference_targets(const ReferenceWindow& window, std::span<const TokenId> targets, std::uint32_t top_k,
                             const std::filesystem::path& path) {
    const std::size_t positions = window.target_logprobs.size();
    if (targets.size() != positions) {
        throw std::runtime_error("top-token reference " + path.string() + " window " +
                                 std::to_string(window.stream_index) + " holds " + std::to_string(positions) +
                                 " positions for " + std::to_string(targets.size()) + " target tokens");
    }
    for (std::size_t row = 0; row < positions; ++row) {
        const TokenId* ids  = window.top_ids.data() + row * top_k;
        const float* scores = window.top_logprobs.data() + row * top_k;
        const double stored = window.target_logprobs[row];
        const auto refuse   = [&](const std::string& what) {
            throw std::runtime_error("inconsistent top-token reference: " + path.string() + " window " +
                                     std::to_string(window.stream_index) + " position " +
                                     std::to_string(window.target_begin + row) + ": " + what);
        };
        const TokenId* found = std::find(ids, ids + top_k, targets[row]);
        if (found != ids + top_k) {
            const double listed = scores[found - ids];
            if (std::abs(stored - listed) > kLogProbabilityOvershoot) {
                refuse("target token " + std::to_string(targets[row]) + " is listed with log-probability " +
                       std::to_string(listed) + " but stored as " + std::to_string(stored));
            }
        } else if (stored > static_cast<double>(scores[top_k - 1]) + kLogProbabilityOvershoot) {
            refuse("target token " + std::to_string(targets[row]) + " is outside the top tokens, yet its stored "
                   "log-probability " + std::to_string(stored) + " is above the last listed " +
                   std::to_string(scores[top_k - 1]));
        } else {
            // Another token than the listed ones, so its probability comes on top of theirs.
            double mass = std::exp(stored);
            for (std::uint32_t i = 0; i < top_k; ++i) { mass += std::exp(static_cast<double>(scores[i])); }
            if (mass > 1.0 + kTopMassOvershoot) {
                refuse("target token " + std::to_string(targets[row]) + " and the top tokens' probabilities sum to " +
                       std::to_string(mass) + ", above 1");
            }
        }
    }
}

ReferenceWindow ReferenceReader::next() {
    std::optional<ReferenceWindow> window = try_next();
    if (!window) {
        throw std::runtime_error("top-token reference has fewer windows than this run: " +
                                 path_.string());
    }
    return std::move(*window);
}

std::optional<ReferenceWindow> ReferenceReader::try_next() {
    ReferenceWindow window;
    if (ended_) { return std::nullopt; }
    window.stream_index = read_pod<std::uint32_t>(in_, path_);
    if (window.stream_index == kEndMarker) {
        verify_end();
        return std::nullopt;
    }
    window.target_begin = read_pod<std::uint64_t>(in_, path_);
    window.target_end   = read_pod<std::uint64_t>(in_, path_);
    window.input_hash   = read_pod<std::uint64_t>(in_, path_);
    if (window.target_end <= window.target_begin ||
        window.target_end - window.target_begin > (std::uint64_t{1} << 24)) {
        throw std::runtime_error("invalid top-token reference window: " + path_.string());
    }
    const std::size_t positions = window.target_end - window.target_begin;
    window.target_logprobs      = read_array<float>(in_, positions, path_);
    window.top_ids              = read_array<TokenId>(in_, positions * header_.top_k, path_);
    window.top_logprobs         = read_array<float>(in_, positions * header_.top_k, path_);
    check_rows(window, header_.top_k, path_, row_ids_);
    return window;
}

// The end marker is the file's last word (candidates RX-362): try_next and finish both end here, so no consumer
// accepts a reference with an appended or concatenated suffix.
void ReferenceReader::verify_end() {
    if (in_.peek() != std::ifstream::traits_type::eof()) {
        throw std::runtime_error("top-token reference has bytes after its end marker: " + path_.string());
    }
    if (in_.bad()) { throw std::runtime_error("cannot read top-token reference: " + path_.string()); }
    ended_ = true;
}

void ReferenceReader::finish() {
    if (ended_) { return; }
    if (read_pod<std::uint32_t>(in_, path_) != kEndMarker) {
        throw std::runtime_error("top-token reference has more windows than this run: " +
                                 path_.string());
    }
    verify_end();
}

PositionDivergence position_divergence(std::span<const float> reference_logprobs,
                                       std::span<const float> evaluated_logprobs, bool top1_match,
                                       float reference_target, float evaluated_target) {
    if (reference_logprobs.empty() || reference_logprobs.size() != evaluated_logprobs.size()) {
        throw std::logic_error("divergence needs one evaluated log-probability per top token");
    }
    // The two targets obey the same rule as the top scores (candidates RX-412): a finite impossible or NaN target
    // otherwise became a spurious or NaN change in NLL beside a correct KL.
    if (!is_valid_logprob(reference_target)) {
        throw std::runtime_error("divergence received an invalid reference target log-probability " +
                                 std::to_string(reference_target));
    }
    if (!is_valid_logprob(evaluated_target)) {
        throw std::runtime_error("divergence received an invalid evaluated target log-probability " +
                                 std::to_string(evaluated_target));
    }
    double kl             = 0.0;
    double reference_mass = 0.0;
    double evaluated_mass = 0.0;
    for (std::size_t index = 0; index < reference_logprobs.size(); ++index) {
        const double reference = reference_logprobs[index];
        const double evaluated = evaluated_logprobs[index];
        if (!std::isfinite(reference) || !std::isfinite(evaluated)) {
            throw std::runtime_error("divergence received a non-finite log-probability");
        }
        if (reference > kLogProbabilityOvershoot || evaluated > kLogProbabilityOvershoot) {
            throw std::runtime_error("divergence received a log-probability above 0");
        }
        const double probability = std::exp(reference);
        kl += probability * (reference - evaluated);
        reference_mass += probability;
        evaluated_mass += std::exp(evaluated);
    }
    if (reference_mass > 1.0 + kTopMassOvershoot || evaluated_mass > 1.0 + kTopMassOvershoot) {
        throw std::runtime_error("divergence received top probabilities summing above 1 (reference " +
                                 std::to_string(reference_mass) + ", evaluated " + std::to_string(evaluated_mass) + ")");
    }
    // The remaining tokens form one bucket. FP32 log-probabilities can put either top mass a
    // rounding step above one; the reference's remainder then carries no weight, and the
    // evaluated one is kept positive.
    const double reference_rest = 1.0 - reference_mass;
    if (reference_rest > 0.0) {
        const double evaluated_rest = std::max(1.0 - evaluated_mass, 1.0e-12);
        kl += reference_rest * (std::log(reference_rest) - std::log(evaluated_rest));
    }
    return {.kl                 = kl,
            .reference_top_mass = std::min(reference_mass, 1.0),
            .top1_match         = top1_match,
            .delta_nll = static_cast<double>(reference_target) - static_cast<double>(evaluated_target),
            .excess    = std::max({reference_mass - 1.0, evaluated_mass - 1.0, 0.0})};
}

void DivergenceAggregate::Sums::add(const PositionDivergence& value) {
    ++count;
    top1_matches += value.top1_match ? 1U : 0U;
    kl += value.kl;
    kl_squares += value.kl * value.kl;
    delta_nll += value.delta_nll;
    reference_top_mass += value.reference_top_mass;
    rounded += value.excess > 0.0 ? 1U : 0U;
    largest_excess = std::max(largest_excess, value.excess);
}

void DivergenceAggregate::Sums::add(const Sums& other) {
    count += other.count;
    top1_matches += other.top1_matches;
    kl += other.kl;
    kl_squares += other.kl_squares;
    delta_nll += other.delta_nll;
    reference_top_mass += other.reference_top_mass;
    rounded += other.rounded;
    largest_excess = std::max(largest_excess, other.largest_excess);
}

nlohmann::json DivergenceAggregate::Sums::to_json() const {
    const double n = static_cast<double>(count);
    return nlohmann::json{
        {"positions", count},
        {"positions_above_one", rounded}, // whose top probabilities sum to more than 1 by rounding, and the most of it
        {"largest_excess", largest_excess},
        {"mean_kl", count ? kl / n : 0.0},
        {"kl_standard_deviation",
         count ? std::sqrt(std::max(kl_squares / n - (kl / n) * (kl / n), 0.0)) : 0.0},
        {"top1_agreement", count ? static_cast<double>(top1_matches) / n : 0.0},
        {"mean_delta_nll", count ? delta_nll / n : 0.0},
        {"mean_reference_top_mass", count ? reference_top_mass / n : 0.0}};
}

void DivergenceAggregate::add(std::uint64_t context_tokens, const PositionDivergence& value) {
    const std::size_t bucket = bucket_of(context_tokens);
    if (buckets_.size() <= bucket) { buckets_.resize(bucket + 1); }
    buckets_[bucket].add(value);
    overall_.add(value);
    values_.push_back(value.kl);
}

void DivergenceAggregate::add(const DivergenceAggregate& other) {
    if (buckets_.size() < other.buckets_.size()) { buckets_.resize(other.buckets_.size()); }
    for (std::size_t bucket = 0; bucket < other.buckets_.size(); ++bucket) {
        buckets_[bucket].add(other.buckets_[bucket]);
    }
    overall_.add(other.overall_);
    values_.insert(values_.end(), other.values_.begin(), other.values_.end());
}

double DivergenceAggregate::mean_kl() const {
    if (overall_.count == 0) { throw std::logic_error("divergence aggregate is empty"); }
    return overall_.kl / static_cast<double>(overall_.count);
}

double DivergenceAggregate::top1_agreement() const {
    if (overall_.count == 0) { throw std::logic_error("divergence aggregate is empty"); }
    return static_cast<double>(overall_.top1_matches) / static_cast<double>(overall_.count);
}

nlohmann::json DivergenceAggregate::to_json() const {
    nlohmann::json out = overall_.to_json();
    if (!values_.empty()) {
        std::vector<double> sorted = values_;
        std::sort(sorted.begin(), sorted.end());
        const auto quantile = [&](double q) {
            const auto index = static_cast<std::size_t>(q * static_cast<double>(sorted.size() - 1));
            return sorted[index];
        };
        out["median_kl"] = quantile(0.5);
        out["p90_kl"]    = quantile(0.9);
        out["p99_kl"]    = quantile(0.99);
        out["p999_kl"]   = quantile(0.999);
        out["max_kl"]    = sorted.back();
    }
    nlohmann::json buckets = nlohmann::json::array();
    for (std::size_t bucket = 0; bucket < buckets_.size(); ++bucket) {
        if (buckets_[bucket].count == 0) { continue; }
        const auto [begin, end] = bucket_range(bucket);
        nlohmann::json item     = buckets_[bucket].to_json();
        item["context_begin"]   = begin;
        item["context_end"]     = end;
        buckets.push_back(std::move(item));
    }
    out["by_context"] = std::move(buckets);
    return out;
}

std::string DivergenceAggregate::bucket_summary() const {
    std::ostringstream out;
    out.setf(std::ios::scientific);
    out.precision(2);
    bool first = true;
    for (std::size_t bucket = 0; bucket < buckets_.size(); ++bucket) {
        const Sums& sums = buckets_[bucket];
        if (sums.count == 0) { continue; }
        const auto [begin, end] = bucket_range(bucket);
        out << (first ? "" : " ") << token_label(begin) << '-' << token_label(end) << ' '
            << sums.kl / static_cast<double>(sums.count);
        first = false;
    }
    return out.str();
}

} // namespace infernix::perplexity
