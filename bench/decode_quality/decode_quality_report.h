// The judge's --report JSON, built with the JSON library (a generation file's name may hold any character a path can,
// tab and control characters included) and written as one staged file (bench_io.h).
#pragma once

#include "bench_io.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace decode_quality {

struct ReportSegment {
    std::size_t offset    = 0;
    std::uint64_t tokens  = 0;
    std::uint64_t agree   = 0;
    double logprob        = 0.0;
    double regret         = 0.0;
};

struct ReportRun {
    std::string file;
    std::vector<ReportSegment> segments;
};

inline nlohmann::json build_report(const std::string& reference, const std::vector<ReportRun>& runs) {
    nlohmann::json report{{"reference", reference}, {"runs", nlohmann::json::array()}};
    for (const ReportRun& run : runs) {
        nlohmann::json segments = nlohmann::json::array();
        for (const ReportSegment& s : run.segments) {
            segments.push_back({{"offset", s.offset}, {"tokens", s.tokens}, {"agree", s.agree},
                                {"logprob", s.logprob}, {"regret", s.regret}});
        }
        report["runs"].push_back({{"file", run.file}, {"segments", std::move(segments)}});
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
