#include "runtime/expert_offload/route_trace.h"

#include "infernix/types/choices.h"
#include <array>
#include <atomic>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infernix::runtime::expert_offload {
namespace {

constexpr std::uint32_t kVersion = 3;
constexpr std::size_t kBufferBytes = std::size_t{4} << 20;

std::mutex& seam_mutex() {
    static std::mutex mutex;
    return mutex;
}

// The marked phase (mark_route_trace_phase): its generation is read on every record without the lock, which is taken
// only when a mark is new.
struct PhaseMark {
    std::uint64_t generation = 0;
    RouteTracePhase phase    = RouteTracePhase::Prime;
    std::uint32_t test       = 0;
};
std::atomic<std::uint64_t> g_phase_generation{0};
std::mutex& phase_mutex() {
    static std::mutex mutex;
    return mutex;
}
PhaseMark& phase_mark() {
    static PhaseMark mark;
    return mark;
}

std::filesystem::path& seam_path() {
    static std::filesystem::path path;
    return path;
}

} // namespace

RouteTrace::RouteTrace(const std::filesystem::path& path, const RouteTraceSetup& setup)
    : layers_(setup.layers), top_k_(setup.top_k), max_columns_(setup.max_columns) {
#ifdef _WIN32
    file_ = _wfopen(path.c_str(), L"wb");
#else
    file_ = std::fopen(path.c_str(), "wb");
#endif
    if (file_ == nullptr) { throw std::runtime_error("route trace: cannot create " + path.string()); }
    std::setvbuf(file_, nullptr, _IOFBF, kBufferBytes);
    std::array<std::uint32_t, 16> header{};
    std::memcpy(header.data(), "NRTRACE1", 8);
    header[2]  = kVersion;
    header[3]  = setup.layers;
    header[4]  = setup.experts;
    header[5]  = setup.top_k;
    header[6]  = setup.frames;
    header[7]  = setup.max_columns;
    header[8]  = setup.lanes;
    header[9]  = setup.max_width;
    header[10] = setup.mtp_draft_tokens;
    header[11] = setup.ngram_draft_tokens;
    header[12] = setup.prefill_chunk;
    write(header.data(), sizeof(header));
}

void RouteTrace::flush() {
    if (file_ && std::fflush(file_) != 0) {
        throw std::runtime_error("route trace: flush failed, the trace is incomplete");
    }
}

// fclose flushes the last buffered records, so it is where a deferred write error shows: a trace that lost its tail is
// reported rather than left looking complete.
void RouteTrace::close() {
    if (file_ == nullptr) { return; }
    std::FILE* file = file_;
    file_           = nullptr;
    if (std::fclose(file) != 0) { throw std::runtime_error("route trace: the final flush failed; the trace is incomplete"); }
}

RouteTrace::~RouteTrace() {
    try {
        close();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[engine] %s\n", error.what());
    }
}

void RouteTrace::write(const void* data, std::size_t bytes) {
    if (bytes != 0 && std::fwrite(data, 1, bytes, file_) != bytes) {
        throw std::runtime_error("route trace: write failed");
    }
}

// A phase marked since this trace's last record: its Phase record goes first, in execution order (DR-855).
void RouteTrace::write_marked_phase() {
    if (g_phase_generation.load(std::memory_order_acquire) == phase_seen_) { return; }
    PhaseMark mark;
    {
        const std::lock_guard lock(phase_mutex());
        mark = phase_mark();
    }
    if (mark.generation == phase_seen_) { return; }
    phase_seen_ = mark.generation;
    const std::array<std::uint32_t, 8> head{static_cast<std::uint32_t>(RouteTraceKind::Phase),
                                            static_cast<std::uint32_t>(mark.phase), mark.test, 0, 0, 0, 0, 0};
    write(head.data(), sizeof(head));
}

void RouteTrace::append(const RouteTraceRound& round, std::span<const std::int32_t> lanes,
                        std::span<const std::uint8_t> live, const std::int32_t* routes, std::size_t route_stride) {
    const std::uint64_t columns = static_cast<std::uint64_t>(round.rows) * round.width;
    if (round.kind == RouteTraceKind::Graph || round.kind == RouteTraceKind::Phase || columns == 0 ||
        columns > max_columns_ || lanes.size() != round.rows || (!live.empty() && live.size() < columns) ||
        static_cast<std::uint64_t>(top_k_) * columns > route_stride) {
        throw std::logic_error("route trace: round does not match its routes");
    }
    write_marked_phase();
    const std::array<std::uint32_t, 8> head{static_cast<std::uint32_t>(round.kind),
                                            static_cast<std::uint32_t>(columns),
                                            round.rows,
                                            round.width,
                                            round.tokens,
                                            round.budget,
                                            round.position,
                                            round.frames};
    write(head.data(), sizeof(head));
    write(lanes.data(), lanes.size_bytes());
    std::vector<std::uint8_t> mask((columns + 3) / 4 * 4, 0);
    for (std::size_t c = 0; c < columns; ++c) { mask[c] = live.empty() ? 1 : (live[c] != 0 ? 1 : 0); }
    write(mask.data(), mask.size());
    const std::size_t used = static_cast<std::size_t>(top_k_) * columns;
    for (std::uint32_t layer = 0; layer < layers_; ++layer) {
        write(routes + static_cast<std::size_t>(layer) * route_stride, used * sizeof(std::int32_t));
    }
}

void RouteTrace::graph(RouteTraceGraph family, std::uint32_t batch, std::uint32_t width, std::uint64_t free_before,
                       std::uint64_t free_after) {
    write_marked_phase();
    const std::array<std::uint32_t, 8> head{static_cast<std::uint32_t>(RouteTraceKind::Graph),
                                            static_cast<std::uint32_t>(family),
                                            batch,
                                            width,
                                            static_cast<std::uint32_t>(free_before),
                                            static_cast<std::uint32_t>(free_before >> 32),
                                            static_cast<std::uint32_t>(free_after),
                                            static_cast<std::uint32_t>(free_after >> 32)};
    write(head.data(), sizeof(head));
}

void mark_route_trace_phase(RouteTracePhase phase, std::uint32_t test) noexcept {
    const std::lock_guard lock(phase_mutex());
    PhaseMark& mark = phase_mark();
    mark.phase      = phase;
    mark.test       = test;
    mark.generation = g_phase_generation.load(std::memory_order_relaxed) + 1;
    g_phase_generation.store(mark.generation, std::memory_order_release);
}

namespace testing {

void set_route_trace(std::filesystem::path path) {
    const std::lock_guard lock(seam_mutex());
    seam_path() = std::move(path);
}

std::filesystem::path route_trace() {
    const std::lock_guard lock(seam_mutex());
    return seam_path();
}

} // namespace testing

} // namespace infernix::runtime::expert_offload
