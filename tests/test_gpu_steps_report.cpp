// What --gpu-step-trace says and when (core/gpu_steps_report.h). No GPU.

#include "core/gpu_steps_report.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace infernix::gpu_steps;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (ok) { return; }
    std::cerr << "FAILED: " << what << '\n';
    ++failures;
}

void check_equal(const std::string& actual, const std::string& expected, const std::string& what) {
    check(actual == expected, what + "\n  got      " + actual + "\n  expected " + expected);
}

bool has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

void check_names() {
    check_equal(short_kernel_name("_ZN8infernix3ops9moe_nvfp416down_rows_kernelINS0_13offloaded_moe14ExpertGeometryILi2048"
                                  "ELi512EEELi4EEEvNS1_8RowsArgsE"),
                "moe_nvfp4::down_rows_kernel", "a kernel template keeps its last two names");
    check_equal(short_kernel_name("_ZN8infernix3ops8inkling2_GLOBAL__N__attention_cu16attention_kernelILb0EEEvNS1_1AE"),
                "_ZN8infernix3ops8inkling2_GLOBAL__N__attention_cu16attention_kernelILb0EEEvNS1_1AE",
                "a symbol that is not read to its end is left alone");
    check_equal(short_kernel_name("_ZN8infernix3ops8inkling236_GLOBAL__N__8a1b2c3d_12_attention_cu16attention_kernelILb0EE"
                                  "EvNS1_1AE"),
                "inkling2::attention_kernel", "nvcc's own unnamed namespace is left out");
    check_equal(short_kernel_name("_ZN8infernixL13expand_kernelEPKt"), "infernix::expand_kernel", "a static kernel");
    check_equal(short_kernel_name("_ZN8infernix12_GLOBAL__N_113expand_kernelEPKt"), "infernix::expand_kernel",
                "an unnamed namespace is left out");
    check_equal(short_kernel_name("_Z11some_kernelPf"), "some_kernel", "a kernel outside a namespace");
    check_equal(short_kernel_name("some_kernel"), "some_kernel", "an unmangled name");
    check_equal(short_kernel_name(""), "", "an empty name");
    check_equal(short_kernel_name("_Z"), "_Z", "nothing after the prefix");
    check_equal(short_kernel_name("_ZN99999999999999999999999x"), "_ZN99999999999999999999999x", "an absurd length");
}

void check_counts() {
    check(finished(7, 7), "the launch itself has finished");
    check(!finished(6, 7), "one launch behind is unfinished");
    check(finished(1, 0), "a count past the launch is finished");
    constexpr std::uint32_t kMost = std::numeric_limits<std::uint32_t>::max();
    check(!finished(kMost, 0) && finished(0, 0) && finished(1, kMost), "the counts wrap");
    const std::vector<std::uint32_t> seen = {3, 3, 2};
    check(all_finished(std::span(seen).first(2), 3) && !all_finished(seen, 3), "every step must have finished");
    check(all_finished({}, 5), "a graph without steps has nothing unfinished");
}

void check_description() {
    // Two layers of a pair whose second half launches early, then a sampler: 0 -> 1 -> 2 -> 3 -> 4.
    const std::vector<Step> steps = {{"gate_up", {}}, {"down", {0}}, {"gate_up", {1}}, {"down", {2}}, {"sampler", {3}}};
    check(describe_graph("g", steps, std::vector<std::uint32_t>{4, 4, 4, 4, 4}, 4).empty(), "a finished launch says nothing");
    check_equal(describe_graph("decode 1x1", steps, std::vector<std::uint32_t>{4, 4, 3, 3, 3}, 4),
                "decode 1x1, launch 4: 2 of 5 steps finished; not finished, with everything before them finished: "
                "gate_up (2 of 2); next behind them: down (2 of 2)",
                "the step that stands still is named and the one right behind it, no later one");
    check_equal(describe_graph("g", steps, std::vector<std::uint32_t>{4, 4, 3, 4, 3}, 4),
                "g, launch 4: 3 of 5 steps finished; not finished, with everything before them finished: gate_up (2 of 2), "
                "sampler; finished although a step before them has not: down (2 of 2)",
                "a step that finished before the one it was launched behind is named");
    check_equal(describe_graph("g", steps, std::vector<std::uint32_t>{0, 0, 0, 0, 0}, 1),
                "g, launch 1: 0 of 5 steps finished; not finished, with everything before them finished: gate_up (1 of 2); "
                "next behind them: down (1 of 2)",
                "a launch that has not begun names its first step");

    // A fork: two steps behind one, both unfinished; and more of them than a line names.
    std::vector<Step> wide = {{"fork", {}}};
    for (int i = 0; i < 9; ++i) { wide.push_back({"branch " + std::to_string(i), {0}}); }
    std::vector<std::uint32_t> seen(wide.size(), 0);
    seen[0] = 1;
    const std::string many = describe_graph("g", wide, seen, 1);
    check(has(many, "branch 0, branch 1, branch 2, branch 3, branch 4, branch 5 and 3 more"), "a long list is cut: " + many);
}

void check_links() {
    using Links = std::vector<std::pair<std::uint32_t, std::uint32_t>>;
    const auto chain = [](std::uint32_t count) {
        std::vector<Step> steps(count);
        for (std::uint32_t i = 1; i < count; ++i) { steps[i].after = {i - 1}; }
        return steps;
    };
    check(note_links({}).empty() && note_links(chain(2)).empty(), "one or two steps have nothing two steps back");
    check(note_links(chain(5)) == Links{{0, 2}, {1, 3}, {2, 4}}, "a chain's notes wait two steps back");
    // The graph's ends: notes no other note waits for.
    const std::vector<Step> decode = chain(1500);
    std::vector<std::uint8_t> waited(decode.size());
    for (const auto& [earlier, later] : note_links(decode)) { waited[earlier] = 1; }
    check(std::count(waited.begin(), waited.end(), 0) == 2, "a decode graph's notes leave two ends");
    // A fork (0 to 1 and 2) and its join (3), which the graph may also tie to the fork itself; an edge given twice.
    check(note_links(std::vector<Step>{{"", {}}, {"", {0}}, {"", {0}}, {"", {1, 2}}}) == Links{{0, 3}}, "a join waits once");
    check(note_links(std::vector<Step>{{"", {}}, {"", {0}}, {"", {0, 1}}, {"", {2, 2}}}) == Links{{0, 3}, {1, 3}},
          "a note does not wait for a step its own was launched directly behind");
}

void check_runs() {
    CountRuns runs(10);
    check(runs.take(4) == 0U && runs.take(3) == 4U && runs.take(3) == 7U && runs.taken() == 10, "runs follow each other");
    check(!runs.take(1), "a full trace has no room");
    runs.give_back(4, 3);
    check(!runs.take(4) && runs.take(2) == 4U && runs.take(1) == 6U, "a gone graph's counts are used again");
    runs.give_back(0, 4);
    runs.give_back(6, 1);
    check(!runs.take(5), "a run in use parts the free ones");
    runs.give_back(4, 2);
    check(runs.take(7) == 0U, "free neighbours join on both sides");
    runs.give_back(0, 7);
    runs.give_back(7, 3);
    check(runs.taken() == 0 && runs.take(10) == 0U, "and make the whole again");
    CountRuns steady(100);
    bool room = true;
    for (std::size_t i = 0; i < 10'000 && room; ++i) { // graphs captured for as long as a server runs, three at a time
        const auto a = steady.take(30 + i % 4), b = steady.take(20 + i % 7), c = steady.take(25);
        room = a && b && c;
        if (!room) { break; }
        steady.give_back(*b, 20 + i % 7);
        steady.give_back(*a, 30 + i % 4);
        steady.give_back(*c, 25);
    }
    check(room && steady.taken() == 0, "counts given back never run out");
}

void check_watch() {
    using Event = StallWatch::Event;
    StallWatch watch;
    check(watch.observe(0.0, 0, false).event == Event::None, "nothing to do is no stall");
    check(watch.observe(50.0, 0, false).event == Event::None, "however long");
    check(watch.observe(50.1, 0, true).event == Event::None, "work begins");
    check(watch.observe(51.0, 0, true).event == Event::None, "0.9 s are not reported");
    StallWatch::Result result = watch.observe(51.2, 0, true);
    check(result.event == Event::Stalled && result.seconds > 1.0 && result.seconds < 1.2, "1.1 s without a step are");
    check(watch.observe(52.0, 0, true).event == Event::None, "not again at once");
    check(watch.observe(54.0, 0, true).event == Event::Stalled, "again after about three times as long");
    result = watch.observe(54.1, 1, true);
    check(result.event == Event::Resumed && result.seconds > 3.9 && result.seconds < 4.1, "a finished step ends the stall");
    check(watch.observe(55.0, 1, true).event == Event::None, "the wait begins anew after a step");
    check(watch.observe(55.2, 1, true).event == Event::Stalled, "and is reported at one second again");
    result = watch.observe(55.3, 5, false);
    check(result.event == Event::Resumed, "work that ends resumes too");
    check(watch.observe(99.0, 5, false).event == Event::None, "once");
    // Steady work: a step finishes between any two looks.
    for (int i = 0; i < 100; ++i) {
        check(watch.observe(100.0 + 0.9 * i, 6U + static_cast<unsigned>(i), true).event == Event::None, "steady work is no stall");
    }
    // Short work that never spans a second, with idle time between.
    StallWatch brief;
    for (int i = 0; i < 20; ++i) {
        check(brief.observe(i, 7, true).event == Event::None && brief.observe(i + 0.5, 7, false).event == Event::None,
              "idle time between two pieces of work does not add up");
    }
}

} // namespace

int main() {
    check_names();
    check_counts();
    check_description();
    check_links();
    check_runs();
    check_watch();
    if (failures == 0) { std::cout << "gpu steps report: ok\n"; }
    return failures == 0 ? 0 : 1;
}
