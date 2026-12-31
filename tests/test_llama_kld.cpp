// llama.cpp's KL-divergence format and statistics (apps/certify/llama_kld.h) against an independent binary64
// evaluation of their definitions: the base row's log-probabilities, each position's KL over the base tokens
// above -16, the target's NLL and probability change, the top-token rule, and the summary's lines.

#include "infernix/types/basic.h"
#include "llama_kld.h"
#include "test_temp_path.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace llama = infernix::certify::llama;
using infernix::TokenId;

int failures = 0;

void require(bool condition, const std::string& label) {
    if (!condition) {
        std::cerr << "FAIL: " << label << '\n';
        ++failures;
    }
}

std::vector<float> random_logits(std::mt19937& rng, std::size_t vocab, float spread) {
    std::normal_distribution<float> normal(0.0F, spread);
    std::vector<float> out(vocab);
    for (float& value : out) { value = normal(rng); }
    return out;
}

std::vector<double> log_softmax(const std::vector<float>& logits) {
    const double max = *std::max_element(logits.begin(), logits.end());
    double sum       = 0;
    for (const float value : logits) { sum += std::exp(static_cast<double>(value) - max); }
    std::vector<double> out(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) { out[i] = static_cast<double>(logits[i]) - max - std::log(sum); }
    return out;
}

std::vector<std::uint16_t> encoded(const std::vector<float>& logits) {
    std::vector<std::uint16_t> row(2 * ((logits.size() + 1) / 2) + 4);
    llama::encode_row(logits, row);
    return row;
}

void check_encoding() {
    std::mt19937 rng(1);
    for (const std::size_t vocab : {std::size_t{1001}, std::size_t{4096}}) {
        const std::vector<float> logits = random_logits(rng, vocab, 6.0F);
        const std::vector<std::uint16_t> row = encoded(logits);
        const std::vector<double> exact      = log_softmax(logits);
        const float max = *std::max_element(logits.begin(), logits.end());
        const float min = std::max(*std::min_element(logits.begin(), logits.end()), max - 16);
        const double scale = llama::row_scale(row);
        require(std::abs(scale - (static_cast<double>(max) - min) / 65535) < 1e-9, "scale spans the 16-nat window");
        double worst = 0;
        for (std::size_t i = 0; i < vocab; ++i) {
            const double decoded = llama::row_log_prob(row, static_cast<TokenId>(i));
            if (logits[i] > min) {
                worst = std::max(worst, std::abs(decoded - exact[i]));
            } else {
                require(row[4 + i] == 0 && decoded >= exact[i] - 1e-5, "a logit below the window reads as the floor");
            }
        }
        // Half a step of the uint16 grid, plus binary32 rounding of the window's ends.
        require(worst <= scale / 2 + 1e-5, "codes hold the log-probabilities to half a step");
        const auto top = static_cast<std::size_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        require(row[4 + top] == 65535, "the most probable token takes the top code");
        if (vocab % 2 == 1) { require(row.back() == 0, "an odd vocabulary's padding word is zero"); }
    }
}

// `path`: a file of this process's own in the temp directory, removed at the end.
void check_file(const std::filesystem::path& path) {
    std::mt19937 rng(2);
    llama::BaseHeader header{.context = 8, .vocab = 5, .chunks = 2, .tokens = {1, 2, 3, 4, 0, 1, 2, 3, 4, 4, 3, 2, 1, 0, 1, 2}};
    std::vector<std::vector<std::uint16_t>> written;
    {
        llama::BaseWriter writer(path, header);
        for (std::uint32_t r = 0; r < 2 * header.rows_per_chunk(); ++r) {
            const std::vector<float> logits = random_logits(rng, 5, 2.0F);
            written.push_back(encoded(logits));
            writer.write_row(logits);
        }
        writer.finish();
    }
    {
        // In a scope of its own: the reader holds the file open until it is destroyed.
        llama::BaseReader reader(path);
        require(reader.header().context == 8 && reader.header().vocab == 5 && reader.header().chunks == 2 &&
                    reader.header().tokens == header.tokens,
                "the header round-trips");
        require(header.rows_per_chunk() == 3 && header.first_row() == 4 && header.row_words() == 10,
                "llama.cpp's row geometry");
        for (int c = 0; c < 2; ++c) {
            const std::vector<std::uint16_t> rows = reader.next_chunk();
            for (std::uint32_t k = 0; k < 3; ++k) {
                require(std::equal(written[c * 3 + k].begin(), written[c * 3 + k].end(), rows.begin() + k * 10),
                        "rows round-trip");
            }
        }
        reader.finish();
    }
    // Rows read in any order through a stream of their own.
    std::ifstream in(path, std::ios::binary);
    std::vector<std::uint16_t> row(header.row_words());
    for (const auto& [c, k] : {std::pair{1U, 2U}, std::pair{0U, 0U}, std::pair{1U, 0U}}) {
        llama::BaseReader::read_row(in, header, c, k, row);
        require(row == written[c * 3 + k], "a row read by its offset is the row written there");
    }
    in.close();
    // A truncated file is refused when it is opened.
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 2);
    bool refused = false;
    try {
        llama::BaseReader truncated(path);
    } catch (const std::runtime_error&) { refused = true; }
    require(refused, "a truncated base file is refused");
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    require(!std::filesystem::exists(path), "the base file is not left in the temp directory");
}

// The definitions in binary64: the base's decoded log-probabilities, the evaluated run's log-softmax.
struct Oracle {
    double kld = 0, nll = 0, nll_base = 0, p_diff = 0;
};

Oracle oracle(const std::vector<std::uint16_t>& base, const std::vector<float>& logits, TokenId target) {
    const std::vector<double> q = log_softmax(logits);
    Oracle out;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const double p = llama::row_log_prob(base, static_cast<TokenId>(i));
        if (p > -16.0) { out.kld += std::exp(p) * (p - q[i]); }
    }
    out.nll      = -q[static_cast<std::size_t>(target)];
    out.nll_base = -static_cast<double>(llama::row_log_prob(base, target));
    out.p_diff   = std::exp(-out.nll) - std::exp(-out.nll_base);
    return out;
}

bool close(double a, double b, double relative, double absolute) { return std::abs(a - b) <= absolute + relative * std::abs(b); }

void check_positions() {
    std::mt19937 rng(3);
    const std::size_t vocab = 3000;
    for (int trial = 0; trial < 8; ++trial) {
        const std::vector<float> reference = random_logits(rng, vocab, 3.0F);
        std::vector<float> evaluated       = reference;
        std::normal_distribution<float> noise(0.0F, trial < 4 ? 0.02F : 0.5F);
        for (float& value : evaluated) { value += noise(rng); }
        const std::vector<std::uint16_t> base = encoded(reference);
        const TokenId target                  = static_cast<TokenId>(rng() % vocab);
        const llama::Position full            = llama::compare_logits(evaluated, base, target);
        const Oracle want                     = oracle(base, evaluated, target);
        // llama.cpp sums binary32 terms p (log p - (l - L)): about 1e-6 nats of absolute rounding.
        require(close(full.kld, want.kld, 1e-4, 5e-6), "KL matches the definition");
        require(close(full.nll, want.nll, 1e-6, 1e-5) && close(full.nll_base, want.nll_base, 1e-6, 1e-6), "NLLs match");
        require(close(full.p_diff, want.p_diff, 1e-5, 1e-7), "the probability change matches");
        const auto top_of = [](const std::vector<float>& v) {
            return static_cast<TokenId>(std::max_element(v.begin(), v.end()) - v.begin());
        };
        require(full.same_top == (top_of(evaluated) == llama::base_top(base, static_cast<std::int32_t>(vocab))),
                "same top compares the most probable tokens");

        // From observations of the KL sum's tokens, as the decode arm and llama-compare have them.
        const std::vector<TokenId> support = llama::kl_support(base, static_cast<std::int32_t>(vocab));
        require(std::is_sorted(support.begin(), support.end()), "the support is ascending");
        const std::vector<double> q = log_softmax(evaluated);
        std::vector<float> observed;
        for (const TokenId token : support) { observed.push_back(static_cast<float>(q[static_cast<std::size_t>(token)])); }
        const llama::Position from_observed =
            llama::compare_observed(base, static_cast<std::int32_t>(vocab), support, observed,
                                    static_cast<float>(q[static_cast<std::size_t>(target)]), full.same_top, target);
        require(close(from_observed.kld, want.kld, 1e-4, 5e-6), "observed KL matches the definition");
        require(close(from_observed.p_diff, want.p_diff, 1e-5, 1e-7) && from_observed.same_top == full.same_top,
                "observed values match");
    }
    // Equal maxima: the lowest token id is the most probable, on both sides.
    std::vector<float> logits(16, 0.0F);
    logits[3] = logits[7] = 5.0F;
    const std::vector<std::uint16_t> base_tie = encoded(logits);
    require(llama::base_top(base_tie, 16) == 3, "the base breaks a tie by the lowest id");
    require(llama::compare_logits(logits, base_tie, 3).same_top, "equal maxima agree on the lowest id");
    std::vector<float> other = logits;
    other[3]                 = 4.0F; // the evaluated run's top is now 7
    require(!llama::compare_logits(other, base_tie, 3).same_top, "a different top token is a flip");
}

// Masked rows (RX-130): a row of only -inf is no distribution and is refused (it gave NaN NLL and KL and counted its
// default top token 0 as agreement); a row with one masked token keeps finite NLLs, and the masked token in the
// reference's support makes the divergence +inf, not NaN.
void check_masked_rows() {
    const std::vector<float> reference{2.0F, 1.0F, 0.0F};
    const std::vector<std::uint16_t> base = encoded(reference);
    const std::vector<float> masked(3, -INFINITY);
    bool refused = false;
    try {
        (void)llama::compare_logits(masked, base, 0);
    } catch (const std::invalid_argument&) { refused = true; }
    require(refused, "a row of only -inf is refused");
    const std::vector<float> partial{2.0F, -INFINITY, 0.0F};
    const llama::Position p = llama::compare_logits(partial, base, 0);
    require(std::isfinite(p.nll) && std::isfinite(p.nll_base), "a partly masked row keeps finite NLLs");
    require(std::isinf(p.kld) && p.kld > 0, "a masked token in the reference's support makes the divergence +inf");
    require(p.same_top, "a partly masked row keeps its top token");
}

// Rows FP32 cannot score as llama.cpp does (RX-179, RX-180): a finite FP32 logit BF16 rounding carries to +inf, and a
// uniform row whose common offset (1e8) swallows its log-sum, are refused instead of scored as NaN or as a negative KL;
// the same uniform row near zero, or at an offset FP32 holds, scores as the definition.
void check_unscorable_rows() {
    const std::vector<std::uint16_t> uniform = encoded({0.0F, 0.0F});
    auto corrupt = uniform;
    const float low = -1000.0F;
    std::memcpy(corrupt.data() + 2, &low, sizeof(low));
    bool rejected = false;
    try { (void)llama::compare_logits(std::vector<float>{3, 1}, corrupt, 0); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "an impossible reference reported zero KL");
    const auto refused = [&](std::vector<float> row) {
        try {
            (void)llama::compare_logits(row, uniform, 0);
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    std::vector<float> large{std::numeric_limits<float>::max(), 0.0F};
    require(!refused(large), "a row of finite FP32 logits is scored");
    llama::round_to_bf16(large);
    require(std::isinf(large[0]) && refused(large), "a logit BF16 rounding carried to +inf is refused");
    require(refused({std::numeric_limits<float>::quiet_NaN(), 0.0F}), "a NaN logit is refused");
    require(refused({1.0e8F, 1.0e8F}), "a row whose offset leaves no room for its normalization is refused");
    // Below 32,768 FP32's half spacing (at most 2^-10) stays under the bound: such a row is scored.
    const llama::Position below = llama::compare_logits(std::vector<float>{30000.0F, 30000.0F}, uniform, 0);
    require(std::abs(below.nll - std::log(2.0)) < 1.0e-3, "a row below 32,768 is scored within the bound");
    const llama::Position at_zero = llama::compare_logits(std::vector<float>{0.0F, 0.0F}, uniform, 0);
    const llama::Position offset  = llama::compare_logits(std::vector<float>{30.0F, 30.0F}, uniform, 0);
    require(std::abs(at_zero.nll - std::log(2.0)) < 1e-6 && std::abs(at_zero.kld) < 1e-6 &&
                std::abs(offset.nll - std::log(2.0)) < 1e-5 && std::abs(offset.kld) < 1e-5,
            "a uniform row scores log 2 and no divergence at zero and at an offset FP32 holds");
}

// The positions CSV (RX-131): close() leaves the header and every counted row on disk, and a row the stream cannot
// take throws instead of being counted (here one written after close()). RX-1299: the rows are staged in PATH.partial
// and appear at PATH only when the run publishes them; a writer let go unpublished (a failed run) leaves neither.
void check_position_writer(const std::filesystem::path& path) {
    const std::filesystem::path staged = path.string() + ".partial";
    const llama::Position value{.kld = 0.25, .p_diff = 0.0F, .same_top = true, .nll = 1.0F, .nll_base = 1.0F, .kld_top = 0.0};
    const auto lines_in = [](const std::filesystem::path& file) {
        std::ifstream in(file);
        std::string line;
        int lines = 0;
        while (std::getline(in, line)) { ++lines; }
        return lines;
    };
    {
        llama::PositionWriter rows(path);
        for (std::uint32_t k = 0; k < 3; ++k) { rows.add(0, k, value); }
        rows.close();
        require(rows.rows() == 3, "three rows counted");
        require(lines_in(staged) == 4 && !std::filesystem::exists(path),
                "close() leaves the header and the three rows in the staging file, not at the published path");
        bool refused = false;
        try {
            rows.add(0, 3, value);
        } catch (const std::runtime_error&) { refused = true; }
        require(refused && rows.rows() == 3, "a row the stream cannot take throws and is not counted");
        rows.publish();
        require(lines_in(path) == 4 && !std::filesystem::exists(staged), "publish() puts the rows at the path");
    }
    require(std::filesystem::exists(path), "a published writer's rows stay");
    std::filesystem::remove(path);
    {
        llama::PositionWriter rows(path);
        rows.add(0, 0, value);
        rows.close();
    }
    require(!std::filesystem::exists(path) && !std::filesystem::exists(staged),
            "an unpublished writer (a failed run) left rows behind");
}

// The decode path's observed form (bucket_row, compare_bucket) against its definition in binary64: the KL sum's
// terms over the observed tokens plus P log(P / Q') for the rest, P the rest's base mass and Q' the evaluated
// mass outside the observed tokens of the sum.
void check_bucket() {
    std::mt19937 rng(4);
    for (const std::size_t vocab : {std::size_t{3000}, std::size_t{200}}) {
        for (int trial = 0; trial < 6; ++trial) {
            const std::vector<float> reference = random_logits(rng, vocab, trial % 2 == 0 ? 3.0F : 1.0F);
            std::vector<float> evaluated       = reference;
            std::normal_distribution<float> noise(0.0F, trial < 3 ? 0.02F : 0.5F);
            for (float& value : evaluated) { value += noise(rng); }
            const std::vector<std::uint16_t> base = encoded(reference);
            const TokenId target                  = static_cast<TokenId>(rng() % vocab);
            const llama::BucketRow row            = llama::bucket_row(base, static_cast<std::int32_t>(vocab), target);

            require(row.tokens.size() == std::min(vocab, llama::kObservedTokens) && row.tokens[0] == target,
                    "the target leads the observed tokens");
            const auto code = [&](TokenId t) { return base[4 + static_cast<std::size_t>(t)]; };
            bool ordered = true;
            for (std::size_t k = 2; k < row.tokens.size(); ++k) {
                const TokenId a = row.tokens[k - 1], b = row.tokens[k];
                ordered = ordered && (code(a) > code(b) || (code(a) == code(b) && a < b));
            }
            std::vector<TokenId> sorted = row.tokens;
            std::sort(sorted.begin(), sorted.end());
            require(ordered && std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(),
                    "the others follow by code, distinct");
            std::uint16_t lowest_taken = 65535;
            for (std::size_t k = 1; k < row.tokens.size(); ++k) { lowest_taken = std::min(lowest_taken, code(row.tokens[k])); }
            bool most_probable = true;
            for (TokenId t = 0; t < static_cast<TokenId>(vocab); ++t) {
                if (std::find(row.tokens.begin(), row.tokens.end(), t) == row.tokens.end()) { most_probable = most_probable && code(t) <= lowest_taken; }
            }
            require(most_probable, "no unobserved token is more probable than an observed one");
            require(row.top == llama::base_top(base, static_cast<std::int32_t>(vocab)) &&
                        row.tokens[row.tokens[0] == row.top ? 0 : 1] == row.top,
                    "the base's top leads the others");

            const std::vector<double> q = log_softmax(evaluated);
            std::vector<float> observed;
            for (const TokenId token : row.tokens) { observed.push_back(static_cast<float>(q[static_cast<std::size_t>(token)])); }
            double kl = 0, support = 0, observed_base = 0, observed_q = 0;
            for (std::size_t i = 0; i < vocab; ++i) {
                const double p = llama::row_log_prob(base, static_cast<TokenId>(i));
                if (p > -16.0) { support += std::exp(p); }
            }
            for (const TokenId token : row.tokens) {
                const double p = llama::row_log_prob(base, token);
                if (p > -16.0) {
                    kl += std::exp(p) * (p - q[static_cast<std::size_t>(token)]);
                    observed_base += std::exp(p);
                    observed_q += std::exp(q[static_cast<std::size_t>(token)]);
                }
            }
            const double rest_base = support - observed_base, rest = 1 - observed_q;
            if (rest_base > 1e-12 && rest > 0) { kl += rest_base * std::log(rest_base / rest); }
            const llama::Position bucket = llama::compare_bucket(row, observed, true);
            const llama::Position full   = llama::compare_logits(evaluated, base, target);
            require(close(bucket.kld, kl, 1e-4, 5e-6) && bucket.kld_top == bucket.kld, "the observed form matches its definition");
            require(bucket.kld <= full.kld + 5e-6, "the observed form is a lower bound of the KL sum");
            // compare_logits takes binary32 log-probabilities l - (max + L), as llama.cpp does: ~1e-6 nats apart.
            require(close(full.kld_top, kl, 1e-4, 5e-6), "compare_logits reports the observed form too");
            require(bucket.nll == full.nll || close(bucket.nll, full.nll, 1e-6, 1e-6), "the observed NLL is the target's");
            if (vocab <= llama::kObservedTokens) { require(close(bucket.kld, full.kld, 1e-4, 5e-6), "observing every token leaves no bucket"); }
        }
    }
}

// Nearest-even BF16 against the definition: a value exactly between two BF16 neighbours takes the even one.
void check_bf16_rounding() {
    const auto bits_of = [](float v) {
        std::uint32_t b = 0;
        std::memcpy(&b, &v, sizeof b);
        return b;
    };
    const auto from = [](std::uint32_t b) {
        float v = 0;
        std::memcpy(&v, &b, sizeof v);
        return v;
    };
    std::vector<float> v = {from(0x3F808000U), from(0x3F818000U), from(0x3F808001U), from(0xBF807FFFU), 1.0F, -0.0F,
                            from(0x7F7FFFFFU), -INFINITY};
    llama::round_to_bf16(v);
    require(bits_of(v[0]) == 0x3F800000U && bits_of(v[1]) == 0x3F820000U, "halfway values round to the even neighbour");
    require(bits_of(v[2]) == 0x3F810000U && bits_of(v[3]) == 0xBF800000U, "other values round to the nearest");
    require(v[4] == 1.0F && bits_of(v[5]) == 0x80000000U && std::isinf(v[6]) && v[7] == -INFINITY,
            "exact values, signed zero and overflow to infinity");
}

// The rounding at a softcapped model's point: a logit capped from a BF16 head sum comes back as that sum's cap (the
// recovery does not move it), a logit capped from another sum comes back as its nearest BF16 sum's cap, and a
// saturated or non-finite logit stays as it is.
void check_bf16_rounding_under_softcap() {
    constexpr double cap = 30.0;
    const auto capped = [](double x) { return static_cast<float>(cap * std::tanh(x / cap)); };
    // BF16 sums (7 explicit significand bits), small to near saturation, both signs.
    const std::vector<double> sums = {0.0078125, 1.5, -7.25, 22.0, -41.0, 63.5, 0.0};
    std::vector<float> v;
    for (double x : sums) { v.push_back(capped(x)); }
    std::vector<float> want = v;
    llama::round_to_bf16_under_softcap(v, cap);
    bool same = true;
    for (std::size_t i = 0; i < v.size(); ++i) { same = same && v[i] == want[i]; }
    require(same, "a BF16 sum's capped logit is unchanged");
    // 1 + 0.3 ulp rounds to 1, 1 + 0.7 ulp to 1 + 1 ulp (ulp 2^-7 at 1); -(6 + 0.6 ulp) to -(6 + 1 ulp) (ulp 2^-5).
    std::vector<float> off = {capped(1.0 + 0.3 * 0x1p-7), capped(1.0 + 0.7 * 0x1p-7), capped(-(6.0 + 0.6 * 0x1p-5))};
    llama::round_to_bf16_under_softcap(off, cap);
    require(off[0] == capped(1.0) && off[1] == capped(1.0 + 0x1p-7) && off[2] == capped(-(6.0 + 0x1p-5)),
            "another sum's capped logit takes its nearest BF16 sum's cap");
    std::vector<float> edge = {static_cast<float>(cap), -static_cast<float>(cap), -INFINITY, std::nanf("")};
    llama::round_to_bf16_under_softcap(edge, cap);
    require(edge[0] == static_cast<float>(cap) && edge[1] == -static_cast<float>(cap) && edge[2] == -INFINITY &&
                std::isnan(edge[3]),
            "saturated and non-finite logits stay");
}

// Candidates RX-77: equal statistics are not equal outputs. Against the reference row [3, 2, 2, 0] with target 0, the
// rows [3, 4, 2, 0] (winner 1) and [3, 2, 4, 0] (winner 2) give one Position; their digests differ, a one-bit change
// changes a digest, and a replay of the same row gives the same one.
void check_output_digests() {
    const std::vector<std::uint16_t> base = encoded({3.0F, 2.0F, 2.0F, 0.0F});
    const std::vector<float> one          = {3.0F, 4.0F, 2.0F, 0.0F};
    const std::vector<float> two          = {3.0F, 2.0F, 4.0F, 0.0F};
    const llama::Position a = llama::compare_logits(one, base, 0);
    const llama::Position b = llama::compare_logits(two, base, 0);
    require(a.kld == b.kld && a.p_diff == b.p_diff && a.same_top == b.same_top && a.nll == b.nll &&
                a.nll_base == b.nll_base && a.kld_top == b.kld_top,
            "the swapped winners give one row of statistics");
    const auto digest = [](const std::vector<float>& row) { return llama::output_digest(std::span<const float>(row)); };
    require(digest(one) != digest(two), "the swapped winners' digests differ");
    std::vector<float> flipped = one;
    std::uint32_t bits         = 0;
    std::memcpy(&bits, &flipped[3], sizeof(bits));
    bits ^= 1U;
    std::memcpy(&flipped[3], &bits, sizeof(bits));
    require(digest(flipped) != digest(one), "a one-bit change changes the digest");
    require(digest(std::vector<float>(one)) == digest(one), "a replay gives the same digest");
    // A chunk's digest is over its rows' in order: a missing final row or two rows swapped change it.
    const std::vector<std::uint64_t> rows    = {digest(one), digest(two)};
    const std::vector<std::uint64_t> swapped = {digest(two), digest(one)};
    const std::vector<std::uint64_t> short_  = {digest(one)};
    const auto chunk = [](const std::vector<std::uint64_t>& r) { return llama::output_digest(std::span<const std::uint64_t>(r)); };
    require(chunk(rows) != chunk(swapped) && chunk(rows) != chunk(short_), "a chunk's digest follows its rows in order");
    require(llama::digest_hex(0x0123456789abcdefULL) == "0123456789abcdef", "digests print as sixteen hex digits");
}

void check_summary() {
    llama::Summary few;
    for (int i = 0; i < 99; ++i) { few.add(llama::Position{.kld = 0.01, .p_diff = 0, .same_top = true, .nll = 1, .nll_base = 1}); }
    require(few.text().empty(), "fewer than 100 positions print no statistics, as in llama.cpp");

    llama::Summary summary;
    double kld_sum = 0;
    for (int i = 0; i < 1000; ++i) {
        const llama::Position position{.kld      = 1e-4 * i,
                                       .p_diff   = static_cast<float>((i % 7) - 3) * 1e-3F,
                                       .same_top = i % 50 != 0,
                                       .nll      = 2.0F + static_cast<float>(i % 5) * 0.1F,
                                       .nll_base = 2.0F + static_cast<float>(i % 3) * 0.1F};
        summary.add(position);
        kld_sum += position.kld;
    }
    const std::string text = summary.text();
    const auto has         = [&](const std::string& line) { return text.find(line) != std::string::npos; };
    char expected[128];
    std::snprintf(expected, sizeof expected, "Mean    KLD: %10.6lf \xC2\xB1", kld_sum / 1000);
    require(has(expected), "the mean KLD line");
    // Median of 1000 sorted values: the mean of the 500th and 501st.
    std::snprintf(expected, sizeof expected, "Median  KLD: %10.6f\n", static_cast<double>(0.5F * (0.0499F + 0.05F)));
    require(has(expected), "the median KLD line");
    require(has("Maximum KLD:   0.099900\n") && has("Minimum KLD:   0.000000\n"), "the KLD extremes");
    std::snprintf(expected, sizeof expected, "Same top p: %6.3lf \xC2\xB1 %5.3lf %%\n", 98.0, 100.0 * std::sqrt(0.98 * 0.02 / 999));
    require(has(expected), "the same top p line");
    require(has("====== KL divergence statistics ======\n") && has("RMS \xCE\x94p    :"), "the section headings");
    require(close(summary.to_json().at("clipped_mean_kld").get<double>(), kld_sum / 1000, 1e-6, 0), "clipping at 0.1 leaves these values");
}

} // namespace

int main() {
    try {
        check_encoding();
        check_file(infernix::test::unique_temp_path("llama-base.kld"));
        check_positions();
        check_masked_rows();
        check_unscorable_rows();
        check_position_writer(infernix::test::unique_temp_path("llama-positions.csv"));
        check_bucket();
        check_bf16_rounding();
        check_bf16_rounding_under_softcap();
        check_summary();
        check_output_digests();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures == 0) { std::cout << "llama_kld: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
