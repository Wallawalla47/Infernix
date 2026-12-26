#pragma once

// What --gpu-step-trace says about unfinished GPU work (core/gpu_steps.h): which steps of a graph stand still, and
// when that is worth a line. Host code only, without CUDA, so its tests need no GPU.

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::gpu_steps {

// A step of a captured graph: a kernel, a copy, a set or a conditional part.
struct Step {
    std::string name;
    std::vector<std::uint32_t> after; // the steps it was launched behind, by index
};

// "moe_nvfp4::down_rows_kernel" of a kernel's Itanium-mangled symbol: its last two names, without template arguments
// or parameters. A symbol of another form is returned as it is.
[[nodiscard]] std::string short_kernel_name(std::string_view symbol);

// Whether a step that has finished `seen` times has finished its graph's launch number `launches` (counts wrap).
[[nodiscard]] constexpr bool finished(std::uint32_t seen, std::uint32_t launches) noexcept {
    return static_cast<std::int32_t>(launches - seen) <= 0;
}

[[nodiscard]] bool all_finished(std::span<const std::uint32_t> seen, std::uint32_t launches) noexcept;

// The unfinished steps of a graph's latest launch: how many finished, the ones that stand still although every step
// before them has finished, the ones right behind those, and the ones noted although a step before them is not. The
// ones behind are named because a kernel launched early that fills the GPU leaves no room for the note of the step
// before it: that step then looks unfinished while the kernel behind it is what stands still. A kernel that ends
// without waiting for the one it was launched behind is not noted before that one has ended (RTX 5090, 2026-12-26),
// so it too shows as the step behind. One line; empty when every step has finished.
[[nodiscard]] std::string describe_graph(std::string_view label, std::span<const Step> steps,
                                         std::span<const std::uint32_t> seen, std::uint32_t launches);

// Which steps' notes wait for which (earlier, later), beside each note's own step: a note waits for the notes two steps
// back. Notes that wait for their step alone are ends of the graph, over a thousand in a decode graph: the 61
// executables of Qwen3.8-27B with --spec auto then took 3.3 GiB instead of 0.3, and Qwen4-35B-A3B decoded 12 % slower
// instead of 0.5 % (2026-12-26). This way a chain has two ends. One step back measured the same but for VRAM (356 against
// 322 MiB on that 27B, one start each); two keeps a note independent of the one for the step just before its own.
[[nodiscard]] std::vector<std::pair<std::uint32_t, std::uint32_t>> note_links(std::span<const Step> steps);

// Which of `capacity` counts are in use: a run of them for a graph's steps, given back when the graph is gone. A model
// may capture graphs for as long as it serves (Inkling 2 keeps the 42 it used last).
class CountRuns {
public:
    explicit CountRuns(std::size_t capacity) : free_{{0, capacity}} {}

    // The first of `count` (at least one) neighbouring free counts, the lowest there are; empty when none are free.
    [[nodiscard]] std::optional<std::size_t> take(std::size_t count);
    void give_back(std::size_t first, std::size_t count);
    [[nodiscard]] std::size_t taken() const noexcept { return taken_; }

private:
    std::map<std::size_t, std::size_t> free_; // first -> how many; no two are neighbours
    std::size_t taken_ = 0;
};

// When unfinished work that makes no progress is worth a line: after kFirstReport seconds, then at about three times
// the wait before, and once more when it goes on.
class StallWatch {
public:
    static constexpr double kFirstReport = 1.0; // below Windows' default TdrDelay (2 s), after which it resets the GPU

    enum class Event : std::uint8_t { None, Stalled, Resumed };
    struct Result {
        Event event    = Event::None;
        double seconds = 0.0; // how long nothing has finished, or had not
    };

    // `now` in seconds, `progress` any count that changes when a step finishes, `pending` whether work is unfinished.
    [[nodiscard]] Result observe(double now, std::uint64_t progress, bool pending) noexcept;

private:
    std::optional<double> since_; // when the work now unfinished last made progress; empty while none is
    std::uint64_t progress_ = 0;
    double next_report_     = kFirstReport;
    bool reported_          = false;
};

} // namespace infernix::gpu_steps
