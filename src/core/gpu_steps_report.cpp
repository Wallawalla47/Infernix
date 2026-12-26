#include "core/gpu_steps_report.h"

#include <algorithm>
#include <cstddef>
#include <iterator>

namespace infernix::gpu_steps {
namespace {

// Steps named in a line at most: a stalled round has a handful, a launch that never began has its first ones.
constexpr std::size_t kMostNamed = 6;

[[nodiscard]] bool digit(char c) noexcept { return c >= '0' && c <= '9'; }

// "name (17 of 40)": which of the graph's steps of that name, in launch order; a decode graph runs the same kernels
// once a layer, so the number is about the layer's. Without the count for a name that occurs once.
std::string named(std::span<const Step> steps, std::size_t index) {
    std::size_t before = 0, all = 0;
    for (std::size_t i = 0; i < steps.size(); ++i) {
        if (steps[i].name != steps[index].name) { continue; }
        before += i <= index ? 1U : 0U;
        ++all;
    }
    std::string out = steps[index].name;
    if (all > 1) { out += " (" + std::to_string(before) + " of " + std::to_string(all) + ")"; }
    return out;
}

std::string named(std::span<const Step> steps, std::span<const std::size_t> indices) {
    std::string out;
    for (std::size_t i = 0; i < std::min(indices.size(), kMostNamed); ++i) {
        if (i > 0) { out += ", "; }
        out += named(steps, indices[i]);
    }
    if (indices.size() > kMostNamed) { out += " and " + std::to_string(indices.size() - kMostNamed) + " more"; }
    return out;
}

} // namespace

std::string short_kernel_name(std::string_view symbol) {
    std::string_view rest = symbol;
    if (!rest.starts_with("_Z")) { return std::string(symbol); }
    rest.remove_prefix(2);
    const bool nested = rest.starts_with("N");
    if (nested) { rest.remove_prefix(1); }
    std::string_view last, parent;
    while (!rest.empty()) {
        if (rest.front() == 'L' && rest.size() > 1 && digit(rest[1])) { rest.remove_prefix(1); } // internal linkage
        if (!digit(rest.front())) { break; }
        std::size_t length = 0;
        while (!rest.empty() && digit(rest.front())) {
            length = length * 10 + static_cast<std::size_t>(rest.front() - '0');
            if (length > symbol.size()) { return std::string(symbol); }
            rest.remove_prefix(1);
        }
        if (length == 0 || length > rest.size()) { return std::string(symbol); }
        const std::string_view name = rest.substr(0, length);
        rest.remove_prefix(length);
        if (name.starts_with("_GLOBAL__N_")) { continue; } // an unnamed namespace says nothing
        parent = last;
        last   = name;
    }
    // A nested name ends here, or its template arguments begin; anything else was not read to its end.
    const bool whole = !nested || rest.starts_with("E") || rest.starts_with("I");
    if (last.empty() || !whole) { return std::string(symbol); }
    return parent.empty() ? std::string(last) : std::string(parent) + "::" + std::string(last);
}

bool all_finished(std::span<const std::uint32_t> seen, std::uint32_t launches) noexcept {
    return std::all_of(seen.begin(), seen.end(), [&](std::uint32_t count) { return finished(count, launches); });
}

std::string describe_graph(std::string_view label, std::span<const Step> steps, std::span<const std::uint32_t> seen,
                           std::uint32_t launches) {
    const std::size_t count = std::min(steps.size(), seen.size());
    std::vector<std::uint8_t> done(count);
    std::size_t complete = 0;
    for (std::size_t i = 0; i < count; ++i) {
        done[i] = finished(seen[i], launches) ? 1 : 0;
        complete += done[i];
    }
    if (complete == count) { return {}; }
    std::vector<std::size_t> standing, early, behind;
    std::vector<std::uint8_t> stands(count);
    for (std::size_t i = 0; i < count; ++i) {
        const bool ready = std::all_of(steps[i].after.begin(), steps[i].after.end(),
                                       [&](std::uint32_t before) { return before >= count || done[before] != 0; });
        if (done[i] == 0 && ready) {
            standing.push_back(i);
            stands[i] = 1;
        }
        if (done[i] != 0 && !ready) { early.push_back(i); }
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (done[i] == 0 && std::any_of(steps[i].after.begin(), steps[i].after.end(),
                                        [&](std::uint32_t before) { return before < count && stands[before] != 0; })) {
            behind.push_back(i);
        }
    }
    std::string out(label);
    out += ", launch " + std::to_string(launches) + ": " + std::to_string(complete) + " of " + std::to_string(count) +
           " steps finished; not finished, with everything before them finished: " + named(steps, standing);
    if (!behind.empty()) { out += "; next behind them: " + named(steps, behind); }
    if (!early.empty()) { out += "; finished although a step before them has not: " + named(steps, early); }
    return out;
}

std::vector<std::pair<std::uint32_t, std::uint32_t>> note_links(std::span<const Step> steps) {
    std::vector<std::pair<std::uint32_t, std::uint32_t>> out;
    std::vector<std::uint32_t> two_back;
    for (std::size_t i = 0; i < steps.size(); ++i) {
        const std::vector<std::uint32_t>& after = steps[i].after;
        two_back.clear();
        for (const std::uint32_t before : after) {
            two_back.insert(two_back.end(), steps[before].after.begin(), steps[before].after.end());
        }
        std::sort(two_back.begin(), two_back.end());
        two_back.erase(std::unique(two_back.begin(), two_back.end()), two_back.end());
        for (const std::uint32_t earlier : two_back) {
            if (std::find(after.begin(), after.end(), earlier) == after.end()) {
                out.emplace_back(earlier, static_cast<std::uint32_t>(i));
            }
        }
    }
    return out;
}

std::optional<std::size_t> CountRuns::take(std::size_t count) {
    const auto run = std::find_if(free_.begin(), free_.end(), [&](const auto& entry) { return entry.second >= count; });
    if (run == free_.end()) { return std::nullopt; }
    const auto [first, size] = *run;
    free_.erase(run);
    if (size > count) { free_.emplace(first + count, size - count); }
    taken_ += count;
    return first;
}

void CountRuns::give_back(std::size_t first, std::size_t count) {
    taken_ -= count;
    auto run = free_.emplace(first, count).first;
    if (const auto next = std::next(run); next != free_.end() && first + count == next->first) {
        run->second += next->second;
        free_.erase(next);
    }
    if (run != free_.begin()) {
        const auto before = std::prev(run);
        if (before->first + before->second == first) {
            before->second += run->second;
            free_.erase(run);
        }
    }
}

StallWatch::Result StallWatch::observe(double now, std::uint64_t progress, bool pending) noexcept {
    if (pending && since_ && progress == progress_) {
        const double waited = now - *since_;
        if (waited < next_report_) { return {}; }
        reported_    = true;
        next_report_ = std::max(next_report_, waited) * 3.0;
        return {.event = Event::Stalled, .seconds = waited};
    }
    const Result out = reported_ && since_ ? Result{.event = Event::Resumed, .seconds = now - *since_} : Result{};
    since_           = pending ? std::optional<double>(now) : std::nullopt;
    progress_        = progress;
    next_report_     = kFirstReport;
    reported_        = false;
    return out;
}

} // namespace infernix::gpu_steps
