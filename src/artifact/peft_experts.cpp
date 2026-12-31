#include "artifact/peft_experts.h"

#include "artifact/schema.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <map>
#include <optional>
#include <regex>
#include <string>
#include <utility>

namespace infernix::artifact {
namespace {

// The largest |cosine| between two of an expert's own columns past which they are one direction. Trained experts reach 0.8, copies 0.96 and more.
constexpr double kAlike = 0.9;
// The expert must explain this share of the norms, and this many times the share it explains under the other reading.
constexpr double kExplained = 0.5, kMargin = 1.5;

[[noreturn]] void refuse(const PeftLoraAdapter& adapter, const std::string& what) {
    throw ArtifactError("LoRA adapter " + adapter.weights_path().parent_path().string() + " is refused: " + what);
}

std::uint64_t column(FusedOrder order, std::uint32_t experts, std::uint32_t rank, std::uint32_t e, std::uint32_t j) {
    return order == FusedOrder::RankExpert ? std::uint64_t(j) * experts + e : std::uint64_t(e) * rank + j;
}

// An expert without a gate has two matrices: w1 is then its up projection (Mistral's names).
std::optional<ExpertPart> named_part(const std::string& leaf, bool gated) {
    if (leaf == "w1" && !gated) { return ExpertPart::Up; }
    if (leaf == "gate_proj" || leaf == "w1") { return ExpertPart::Gate; }
    if (leaf == "up_proj" || (leaf == "w3" && gated)) { return ExpertPart::Up; }
    if (leaf == "down_proj" || leaf == "w2") { return ExpertPart::Down; }
    if (leaf == "gate_up_proj") { return ExpertPart::GateUp; }
    return std::nullopt;
}

} // namespace

FusedOrderEvidence fused_order(std::span<const float> b, std::uint64_t out, std::uint32_t experts, std::uint32_t rank) {
    FusedOrderEvidence result;
    const std::uint64_t columns = std::uint64_t(experts) * rank;
    if (rank < 2 || experts < 2 || b.size() != out * columns) { return result; }
    std::vector<double> norm(columns);
    for (std::uint64_t i = 0; i < out; ++i) {
        for (std::uint64_t c = 0; c < columns; ++c) { norm[c] += double(b[i * columns + c]) * b[i * columns + c]; }
    }
    for (double& n : norm) { n = std::sqrt(n); }
    const std::uint32_t step = std::max(1U, experts / 48);
    for (const FusedOrder order : {FusedOrder::RankExpert, FusedOrder::ExpertRank}) {
        // Of a sample of experts, the largest |cosine| between two of an expert's columns; the median over the experts.
        std::vector<double> alike;
        std::vector<double> gram(std::size_t(rank) * rank);
        for (std::uint32_t e = 0; e < experts; e += step) {
            std::fill(gram.begin(), gram.end(), 0.0);
            for (std::uint64_t i = 0; i < out; ++i) {
                for (std::uint32_t p = 1; p < rank; ++p) {
                    const double v = b[i * columns + column(order, experts, rank, e, p)];
                    for (std::uint32_t q = 0; q < p; ++q) { gram[p * rank + q] += v * b[i * columns + column(order, experts, rank, e, q)]; }
                }
            }
            double most = 0;
            for (std::uint32_t p = 1; p < rank; ++p) {
                for (std::uint32_t q = 0; q < p; ++q) {
                    const double size = norm[column(order, experts, rank, e, p)] * norm[column(order, experts, rank, e, q)];
                    if (size > 0) { most = std::max(most, std::fabs(gram[p * rank + q]) / size); }
                }
            }
            alike.push_back(most);
        }
        std::nth_element(alike.begin(), alike.begin() + std::ptrdiff_t(alike.size() / 2), alike.end());
        result.alike[std::size_t(order)] = alike[alike.size() / 2];
        // One-way analysis of variance of the log norms by expert, each rank's mean removed first.
        double between = 0, total = 0;
        std::vector<double> sums(experts);
        for (std::uint32_t j = 0; j < rank; ++j) {
            double mean = 0;
            for (std::uint32_t e = 0; e < experts; ++e) { mean += std::log(norm[column(order, experts, rank, e, j)] + 1e-30); }
            mean /= experts;
            for (std::uint32_t e = 0; e < experts; ++e) {
                const double v = std::log(norm[column(order, experts, rank, e, j)] + 1e-30) - mean;
                sums[e] += v;
                total += v * v;
            }
        }
        for (const double s : sums) { between += s * s / rank; }
        result.explained[std::size_t(order)] = total > 0 ? between / total : 0.0;
    }
    const bool copies[2] = {result.alike[0] > kAlike, result.alike[1] > kAlike};
    if (copies[0] != copies[1]) {
        result.decided = true;
        result.order   = copies[0] ? FusedOrder::ExpertRank : FusedOrder::RankExpert;
        return result;
    }
    for (const FusedOrder order : {FusedOrder::RankExpert, FusedOrder::ExpertRank}) {
        const double here = result.explained[std::size_t(order)], there = result.explained[1 - std::size_t(order)];
        if (here >= kExplained && here >= kMargin * there) {
            result.decided = true;
            result.order   = order;
        }
    }
    return result;
}

PeftExperts::PeftExperts(const PeftLoraAdapter& adapter, const ExpertGeometry& geometry) : adapter_(adapter) {
    static const std::regex kFused(R"(^(.*experts)(\.base_layer)*$)");
    static const std::regex kEach(R"(^(.*experts)\.(\d+)\.(\w+)$)");
    static const std::regex kStacked(R"(^(.*experts)\.(\w+)$)");
    const std::uint64_t H = geometry.hidden, I = geometry.intermediate;
    const auto widths = [&](ExpertPart part) -> std::pair<std::uint64_t, std::uint64_t> {
        return part == ExpertPart::Down ? std::pair{I, H} : std::pair{H, part == ExpertPart::GateUp ? 2 * I : I};
    };
    const auto shape = [](const SafetensorsTensor& t) {
        std::string text = "[";
        for (std::size_t i = 0; i < t.shape.size(); ++i) { text += (i != 0 ? ", " : "") + std::to_string(t.shape[i]); }
        return text + "]";
    };
    std::map<std::pair<std::string, ExpertPart>, PeftExpertModule> each;
    for (const PeftFactorPair& pair : adapter.expert_pairs()) {
        const SafetensorsTensor &a = adapter.file().tensor(pair.a_tensor), &b = adapter.file().tensor(pair.b_tensor);
        const std::string shapes = "lora_A " + shape(a) + " and lora_B " + shape(b);
        const auto misfit = [&] {
            refuse(adapter, "its expert module '" + pair.module + "' has " + shapes + ", which do not fit this model's " + std::to_string(geometry.experts) +
                                " experts of " + std::to_string(H) + " -> " + std::to_string(I) + " -> " + std::to_string(H) +
                                ": the adapter was trained for another base model");
        };
        PeftExpertModule m;
        m.experts = geometry.experts;
        std::smatch match;
        std::string parameter; // the name that rank_pattern and alpha_pattern match
        if (std::regex_match(pair.module, match, kEach)) {
            const std::optional<ExpertPart> part = named_part(match[3].str(), geometry.gated);
            const std::string digits             = match[2].str();
            std::uint64_t expert                 = geometry.experts;
            (void)std::from_chars(digits.data(), digits.data() + digits.size(), expert);
            if (!part || a.shape.size() != 2 || b.shape.size() != 2 || expert >= geometry.experts) { misfit(); }
            const auto [in, out] = widths(*part);
            if (a.shape[1] != in || b.shape[0] != out || a.shape[0] != b.shape[1] || a.shape[0] == 0) { misfit(); }
            const auto [value, scale] = adapter.scaling(pair.module, a.shape[0]);
            PeftExpertModule& all     = each[{match[1].str(), *part}];
            if (all.experts == 0) {
                all.module = match[1].str(), all.part = *part, all.experts = geometry.experts, all.form = PeftExpertModule::Form::Each;
                all.rank = static_cast<std::uint32_t>(a.shape[0]), all.in = in, all.out = out, all.alpha = value, all.scale = scale;
                all.a_tensors.resize(geometry.experts), all.b_tensors.resize(geometry.experts);
            }
            if (all.rank != a.shape[0] || all.scale != scale) {
                refuse(adapter, "its expert module '" + pair.module + "' has another rank or alpha than the layer's other experts, which Infernix does not support");
            }
            if (!all.a_tensors[expert].empty()) {
                refuse(adapter, "duplicate projection for " + all.module + " expert " + digits + ": " +
                                    all.a_tensors[expert] + " and " + pair.a_tensor);
            }
            all.a_tensors[expert] = pair.a_tensor, all.b_tensors[expert] = pair.b_tensor;
            continue;
        }
        if (std::regex_match(pair.module, match, kFused)) {
            // The level of a fused pair says only the order in which the parameters were wrapped; the widths say which one it is.
            if (a.shape.size() != 2 || b.shape.size() != 2 || a.shape[0] != b.shape[1] || a.shape[0] == 0 || a.shape[0] % geometry.experts != 0) { misfit(); }
            for (const ExpertPart part : {ExpertPart::GateUp, ExpertPart::Down}) {
                if (std::pair{a.shape[1], b.shape[0]} == widths(part)) { m.part = part, m.in = a.shape[1], m.out = b.shape[0]; }
            }
            if (!geometry.gated && std::pair{a.shape[1], b.shape[0]} == widths(ExpertPart::Up)) { m.part = ExpertPart::Up, m.in = a.shape[1], m.out = b.shape[0]; }
            if (m.in == 0) { misfit(); }
            m.form    = PeftExpertModule::Form::Fused;
            m.rank    = static_cast<std::uint32_t>(a.shape[0] / geometry.experts);
            parameter = match[1].str() + (m.part == ExpertPart::Down ? ".down_proj" : m.part == ExpertPart::Up ? ".up_proj" : ".gate_up_proj");
        } else if (std::regex_match(pair.module, match, kStacked)) {
            const std::optional<ExpertPart> part = named_part(match[2].str(), geometry.gated);
            const auto count                     = [&](std::uint64_t n) { return n == 1 || n == geometry.experts; };
            if (!part || a.shape.size() != 3 || b.shape.size() != 3 || !count(a.shape[0]) || !count(b.shape[0]) || a.shape[1] != b.shape[2] || a.shape[1] == 0) {
                misfit();
            }
            if (std::pair{a.shape[2], b.shape[1]} != widths(*part)) { misfit(); }
            m.form = PeftExpertModule::Form::Stacked;
            m.part = *part, m.in = a.shape[2], m.out = b.shape[1];
            m.rank     = static_cast<std::uint32_t>(a.shape[1]);
            m.shared_a = a.shape[0] == 1 && geometry.experts != 1, m.shared_b = b.shape[0] == 1 && geometry.experts != 1;
            parameter  = pair.module;
        } else {
            misfit();
        }
        m.module                  = match[1].str();
        const auto [value, scale] = adapter.scaling(parameter, m.rank);
        m.alpha = value, m.scale = scale;
        m.a_tensors = {pair.a_tensor}, m.b_tensors = {pair.b_tensor};
        modules_.push_back(std::move(m));
    }
    for (auto& [key, m] : each) { modules_.push_back(std::move(m)); }
    std::map<std::pair<std::string, ExpertPart>, int> seen;
    for (const PeftExpertModule& m : modules_) {
        const bool twice = ++seen[{m.module, m.part}] > 1 ||
                           (m.part == ExpertPart::GateUp ? seen.contains({m.module, ExpertPart::Gate}) || seen.contains({m.module, ExpertPart::Up})
                                                         : m.part != ExpertPart::Down && seen.contains({m.module, ExpertPart::GateUp}));
        if (twice) { refuse(adapter, "it adapts a projection of '" + m.module + "' twice"); }
        if (!geometry.gated && (m.part == ExpertPart::GateUp || m.part == ExpertPart::Gate)) {
            refuse(adapter, "it adapts a gate of '" + m.module + "', which this model's experts do not have");
        }
    }
    // The fused pairs' order, from up to four layers of each parameter; they must agree.
    std::vector<const PeftExpertModule*> fused;
    for (const PeftExpertModule& m : modules_) {
        if (m.form == PeftExpertModule::Form::Fused && m.rank > 1) { fused.push_back(&m); }
    }
    int votes[2]{};
    for (std::size_t i = 0; i < std::min<std::size_t>(fused.size(), 8); ++i) {
        const PeftExpertModule& m        = *fused[i * fused.size() / std::min<std::size_t>(fused.size(), 8)];
        const FusedOrderEvidence evidence = fused_order(adapter.file().read_f32(m.b_tensors[0]), m.out, m.experts, m.rank);
        if (evidence.decided) { ++votes[std::size_t(evidence.order)]; }
    }
    if (votes[0] != 0 && votes[1] != 0) {
        refuse(adapter, "its fused expert factors do not show one order of ranks and experts in lora_B (" + std::to_string(votes[0]) + " layers read as PEFT's, " +
                            std::to_string(votes[1]) + " as Unsloth's)");
    }
    decided_ = votes[0] + votes[1] != 0;
    order_   = votes[1] != 0 ? FusedOrder::ExpertRank : FusedOrder::RankExpert;
}

ExpertFactors PeftExperts::load(const PeftExpertModule& m) const {
    ExpertFactors f;
    const SafetensorsFile& file = adapter_.file();
    const std::size_t rank = m.rank, in = m.in, out = m.out, experts = m.experts;
    switch (m.form) {
    case PeftExpertModule::Form::Stacked:
        f.a = file.read_f32(m.a_tensors[0]);
        f.b = file.read_f32(m.b_tensors[0]);
        break;
    case PeftExpertModule::Form::Each:
        f.a.resize(experts * rank * in);
        f.b.resize(experts * out * rank);
        for (std::size_t e = 0; e < experts; ++e) {
            if (m.a_tensors[e].empty()) { continue; }
            const std::vector<float> a = file.read_f32(m.a_tensors[e]), b = file.read_f32(m.b_tensors[e]);
            std::copy(a.begin(), a.end(), f.a.begin() + std::ptrdiff_t(e * rank * in));
            std::copy(b.begin(), b.end(), f.b.begin() + std::ptrdiff_t(e * out * rank));
        }
        break;
    case PeftExpertModule::Form::Fused: {
        f.a = file.read_f32(m.a_tensors[0]); // [experts, rank, in] as it is
        const std::vector<float> b = file.read_f32(m.b_tensors[0]);
        f.b.resize(b.size());
        const std::size_t columns = experts * rank;
        for (std::size_t i = 0; i < out; ++i) {
            for (std::size_t e = 0; e < experts; ++e) {
                for (std::size_t j = 0; j < rank; ++j) {
                    f.b[(e * out + i) * rank + j] = b[i * columns + column(order_, m.experts, m.rank, static_cast<std::uint32_t>(e), static_cast<std::uint32_t>(j))];
                }
            }
        }
        break;
    }
    }
    return f;
}

} // namespace infernix::artifact
