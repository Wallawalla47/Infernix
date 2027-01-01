// The judge's --report JSON, built with the JSON library (a generation file's name may hold any character a path can,
// tab and control characters included) and written as one staged file (bench_io.h).
#pragma once

#include "bench_io.h"
#include "decode_quality_file.h"

#include <algorithm>
#include <map>
#include <numeric>
#include <random>

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace decode_quality {

struct ReportSegment {
    std::size_t offset    = 0;
    std::uint32_t prompt_tokens = 0;
    std::uint64_t prompt_digest = 0;
    std::uint64_t tokens  = 0;
    std::uint64_t agree   = 0;
    double logprob        = 0.0;
    double regret         = 0.0;
};

struct ReportRun {
    std::string file;
    std::vector<ReportSegment> segments;
    bool legacy = false;
};

// Union both sources of dependence: repeated token sequences anywhere and
// intersecting windows in a raw corpus. Record offsets index whole prompts.
inline nlohmann::json build_report(const std::string& reference, const std::vector<ReportRun>& runs,
                                   const std::string& corpus, bool records) {
    const auto& rows = runs.at(0).segments;
    const auto n = rows.size();
    std::vector<std::size_t> group(n), order(n);
    std::iota(group.begin(), group.end(), 0);
    order = group;
    const auto root = [&](std::size_t i) {
        while (group[i] != i) { group[i] = group[group[i]]; i = group[i]; }
        return i;
    };
    std::map<std::pair<std::uint64_t, std::uint32_t>, std::size_t> unique;
    std::stable_sort(order.begin(), order.end(), [&](auto i, auto j) { return rows[i].offset < rows[j].offset; });
    std::size_t end = 0, interval = 0;
    for (auto i : order) {
        const auto& row = rows[i];
        const auto [it, added] = unique.emplace(std::pair{row.prompt_digest, row.prompt_tokens}, i);
        if (!added) { group[root(i)] = root(it->second); }
        if (!records) {
            if (row.offset < end) { group[root(i)] = root(interval); }
            else { interval = i; }
            end = std::max(end, row.offset + row.prompt_tokens);
        }
    }
    std::map<std::size_t, std::size_t> clusters;
    for (std::size_t i = 0; i < n; ++i) { clusters.emplace(root(i), clusters.size()); }
    nlohmann::json report{{"version", 2}, {"reference", reference}, {"corpus_digest", corpus},
                          {"source", records ? "records" : "token_windows"}, {"unique_prompts", unique.size()},
                          {"source_clusters", clusters.size()}, {"runs", nlohmann::json::array()},
                          {"paired_agreement", nlohmann::json::array()}};
    std::vector<double> baseline;
    for (const ReportRun& run : runs) {
        if (run.segments.size() != n) { throw std::runtime_error("unpaired segment count"); }
        nlohmann::json segments = nlohmann::json::array();
        std::vector<double> rates(clusters.size());
        std::vector<std::size_t> counts(clusters.size());
        double total = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const auto& s = run.segments[i];
            if (s.offset != rows[i].offset || s.prompt_tokens != rows[i].prompt_tokens ||
                s.prompt_digest != rows[i].prompt_digest || !s.tokens) {
                throw std::runtime_error("unpaired or empty segment");
            }
            const auto cluster = clusters.at(root(i));
            const double rate = static_cast<double>(s.agree) / s.tokens;
            total += rate;
            rates[cluster] += rate;
            ++counts[cluster];
            segments.push_back({{"pair", i}, {"cluster", cluster}, {"offset", s.offset}, {"prompt_tokens", s.prompt_tokens},
                                {"prompt_digest", hex16(s.prompt_digest)}, {"tokens", s.tokens}, {"agree", s.agree},
                                {"logprob", s.logprob}, {"regret", s.regret}});
        }
        report["runs"].push_back({{"file", run.file}, {"segments", std::move(segments)},
                                  {"segment_mean_agreement", total / n}, {"prompt_identity_verified", !run.legacy}});
        for (std::size_t i = 0; i < rates.size(); ++i) { rates[i] /= counts[i]; }
        if (&run == &runs.front()) { baseline = std::move(rates); continue; }
        nlohmann::json comparison{{"reference_run", 0}, {"run", report["runs"].size() - 1},
                                  {"cluster_mean_delta_95", nullptr}};
        if (run.legacy || runs.front().legacy || rates.size() < 20) {
            comparison["reason"] = run.legacy || runs.front().legacy ? "unverified prompt identity" : "fewer than 20 source clusters";
        } else {
            // Paired percentile bootstrap, one equal-weight difference per source cluster.
            std::mt19937 random(401);
            std::uniform_int_distribution<std::size_t> pick(0, rates.size() - 1);
            std::vector<double> draws(10000);
            for (auto& draw : draws) {
                for (std::size_t i = 0; i < rates.size(); ++i) {
                    const auto j = pick(random);
                    draw += rates[j] - baseline[j];
                }
                draw /= rates.size();
            }
            std::sort(draws.begin(), draws.end());
            comparison["cluster_mean_delta_95"] = {draws[249], draws[9749]};
        }
        report["paired_agreement"].push_back(std::move(comparison));
    }
    return report;
}

// Writes the report to `path`, replacing an earlier file only when every byte was written and the file closed.
inline void write_report(const std::filesystem::path& path, const nlohmann::json& report) {
    bench_io::StagedOutput out(path);
    out.stream() << report.dump() << '\n';
    out.commit();
}

} // namespace decode_quality
