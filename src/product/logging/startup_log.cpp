#include "product/logging/startup_log.h"

#include "infernix/types/fast_path.h"
#include "product/logging/logging.h"
#include "product/logging/pretty_format.h"

#include <spdlog/logger.h>

#ifdef _WIN32
#    include <windows.h>
#else
#    include <sys/ioctl.h>
#    include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::product {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kStartupPhaseCount =
    static_cast<std::size_t>(StartupPhase::EngineFinalize) + 1;
constexpr auto kInteractiveRefresh = std::chrono::milliseconds(200);
constexpr auto kPersistentRefresh  = std::chrono::seconds(10);

// Info phases are persistent milestones. A Transient phase shows only as the terminal's transient
// line while it runs; its persistent records, like a Debug phase's, are engine detail.
enum class PhaseVisibility : std::uint8_t {
    Info,
    Transient,
    Debug,
};

struct PhasePresentation {
    const char* active;
    const char* complete;
    PhaseVisibility visibility;
    bool potentially_long;
    bool show_rate;
};

PhasePresentation phase_presentation(StartupPhase phase) noexcept {
    switch (phase) {
    case StartupPhase::EngineStartup:
        return {"starting engine", "engine startup", PhaseVisibility::Info, true, false};
    case StartupPhase::CudaInitialize:
        return {"initializing CUDA", "CUDA initialized", PhaseVisibility::Debug, false, false};
    case StartupPhase::ArtifactInspect:
        return {"inspecting artifact", "artifact inspected", PhaseVisibility::Debug, false, false};
    case StartupPhase::TargetPlan:
        return {"planning runtime", "runtime planned", PhaseVisibility::Debug, false, false};
    case StartupPhase::WeightsMaterialize:
        return {"loading weights", "weights ready", PhaseVisibility::Info, true, true};
    case StartupPhase::DraftWeightsMaterialize:
        return {"loading drafter weights", "drafter weights ready", PhaseVisibility::Info, true,
                true};
    case StartupPhase::WeightsStagingPin:
        return {"pinning staging buffers", "staging buffers pinned", PhaseVisibility::Debug, false,
                false};
    case StartupPhase::TargetFinalize:
        return {"finalizing target", "target finalized", PhaseVisibility::Debug, false, false};
    case StartupPhase::FrontendInitialize:
        return {"initializing frontend", "frontend ready", PhaseVisibility::Debug, false, false};
    case StartupPhase::ProgramInitialize:
        // Experts read into RAM, the prefix cache's memory, CUDA graphs: up to half a minute after "weights ready".
        return {"preparing the model for requests", "model prepared", PhaseVisibility::Info, true, false};
    case StartupPhase::HostContextPin:
        return {"pinning host context", "host context pinned", PhaseVisibility::Transient, true,
                false};
    case StartupPhase::CudaGraphPrepare:
        return {"preparing CUDA graphs", "CUDA graphs ready", PhaseVisibility::Transient, false,
                false};
    case StartupPhase::PrefixCacheLoad:
        // "read", not "loaded": a file damaged part way through still completes the phase, and
        // the engine-ready summary reports whether the tier was restored.
        return {"loading prefix cache", "prefix cache read", PhaseVisibility::Info, true, true};
    case StartupPhase::EngineFinalize:
        return {"finalizing engine", "engine finalized", PhaseVisibility::Debug, false, false};
    }
    return {"starting unknown phase", "unknown phase complete", PhaseVisibility::Debug, false,
            false};
}

std::size_t terminal_columns() noexcept {
#ifdef _WIN32
    const HANDLE handle = ::GetStdHandle(STD_ERROR_HANDLE);
    if (handle != INVALID_HANDLE_VALUE && handle != 0) {
        CONSOLE_SCREEN_BUFFER_INFO info{};
        if (::GetConsoleScreenBufferInfo(handle, &info)) {
            const std::size_t columns =
                static_cast<std::size_t>(info.srWindow.Right - info.srWindow.Left + 1);
            if (columns != 0) { return columns; }
        }
    }
    return 120;
#else
    winsize size{};
    if (::ioctl(STDERR_FILENO, TIOCGWINSZ, &size) == 0 && size.ws_col != 0) { return size.ws_col; }
    return 120;
#endif
}

std::string progress_bar(double ratio, std::size_t width) {
    const std::size_t completed = static_cast<std::size_t>(ratio * static_cast<double>(width));
    std::string bar(width, '.');
    for (std::size_t index = 0; index < std::min(completed, width); ++index) { bar[index] = '='; }
    if (completed < width) { bar[completed] = '>'; }
    return bar;
}

struct PhaseProgress {
    Clock::time_point last_persistent;
    Clock::time_point last_interactive;
    Clock::time_point sample_time;
    std::uint64_t sample_bytes       = 0;
    double smoothed_bytes_per_second = 0.0;
};

void update_rate(PhaseProgress& state, std::uint64_t current, Clock::time_point now) {
    const double seconds = std::chrono::duration<double>(now - state.sample_time).count();
    if (current >= state.sample_bytes && seconds > 0.0) {
        const double instantaneous = static_cast<double>(current - state.sample_bytes) / seconds;
        if (instantaneous > 0.0) {
            constexpr double alpha = 0.25;
            state.smoothed_bytes_per_second =
                state.smoothed_bytes_per_second > 0.0
                    ? alpha * instantaneous + (1.0 - alpha) * state.smoothed_bytes_per_second
                    : instantaneous;
        }
    }
    state.sample_time  = now;
    state.sample_bytes = current;
}

std::string begin_line(const PhasePresentation& phase, const StartupEvent& event) {
    std::string line = phase.active;
    if (event.progress_unit == StartupProgressUnit::Bytes && event.total != 0) {
        line += " | " + format_pretty_bytes(event.total);
    }
    return line;
}

std::string progress_line_candidate(const PhasePresentation& phase, const StartupEvent& event,
                                    const PhaseProgress& state, double ratio, std::size_t bar_width,
                                    bool include_bytes, bool include_rate, bool include_eta) {
    std::ostringstream out;
    out << "  " << phase.active << ' ';
    if (bar_width != 0) { out << '[' << progress_bar(ratio, bar_width) << "] "; }
    out << format_pretty_percent(ratio);
    if (include_bytes) {
        out << " | " << format_pretty_bytes(event.current) << '/'
            << format_pretty_bytes(event.total);
    }
    if (include_rate && state.smoothed_bytes_per_second > 0.0) {
        out << " | "
            << format_pretty_bytes(static_cast<std::uint64_t>(state.smoothed_bytes_per_second))
            << "/s";
        // Below 5 % the rate is from a few early samples and the ETA misleads.
        if (include_eta && event.current < event.total && ratio >= 0.05) {
            const double eta =
                static_cast<double>(event.total - event.current) / state.smoothed_bytes_per_second;
            out << " | ETA " << format_pretty_duration(eta);
        }
    }
    return out.str();
}

std::string interactive_progress_line(const PhasePresentation& phase, const StartupEvent& event,
                                      const PhaseProgress& state) {
    const double ratio =
        event.total == 0
            ? 0.0
            : std::clamp(static_cast<double>(event.current) / static_cast<double>(event.total), 0.0,
                         1.0);
    const std::size_t columns   = terminal_columns();
    const std::array candidates = {
        progress_line_candidate(phase, event, state, ratio, 20, true, true, true),
        progress_line_candidate(phase, event, state, ratio, 16, true, true, false),
        progress_line_candidate(phase, event, state, ratio, 12, true, false, false),
        progress_line_candidate(phase, event, state, ratio, 0, true, false, false),
    };
    for (const std::string& candidate : candidates) {
        if (candidate.size() < columns) { return candidate; }
    }
    std::string compact = "  " + std::string(phase.active) + " " + format_pretty_percent(ratio);
    if (columns > 1 && compact.size() >= columns) { compact.resize(columns - 1); }
    return compact;
}

std::string complete_line(const PhasePresentation& phase, const StartupEvent& event) {
    std::ostringstream out;
    out << phase.complete;
    if (event.progress_unit == StartupProgressUnit::Bytes) {
        const std::uint64_t bytes = event.current != 0 ? event.current : event.total;
        out << " | " << format_pretty_bytes(bytes);
    }
    const double seconds = static_cast<double>(event.elapsed_ns) * 1.0e-9;
    out << " | " << format_pretty_duration(seconds);
    if (phase.show_rate && seconds > 0.0 && event.current != 0) {
        out << " | "
            << format_pretty_bytes(
                   static_cast<std::uint64_t>(static_cast<double>(event.current) / seconds))
            << "/s";
    }
    return out.str();
}

} // namespace

struct StartupLogRenderer::Impl {
    Impl(std::shared_ptr<spdlog::logger> logger_in, std::shared_ptr<TerminalProgress> progress_in)
        : logger(std::move(logger_in)), progress(std::move(progress_in)) {}

    ~Impl() { progress->clear(); }

    void render(const StartupEvent& event) {
        const PhasePresentation presentation = phase_presentation(event.phase);
        const std::size_t index              = static_cast<std::size_t>(event.phase);
        switch (event.status) {
        case StartupStatus::Begin: {
            const Clock::time_point now = Clock::now();
            phases[index]               = PhaseProgress{
                              .last_persistent  = now,
                              .last_interactive = now - kInteractiveRefresh,
                              .sample_time      = now,
            };
            if (event.phase == StartupPhase::EngineStartup) {
                logger->info("starting engine");
            } else if (presentation.visibility == PhaseVisibility::Debug) {
                logger->debug("{}", begin_line(presentation, event));
            } else if (progress->enabled()) {
                progress->update("  " + begin_line(presentation, event));
            } else if (presentation.potentially_long &&
                       presentation.visibility == PhaseVisibility::Info) {
                logger->info("{}", begin_line(presentation, event));
            } else {
                logger->debug("{}", begin_line(presentation, event));
            }
            return;
        }
        case StartupStatus::Progress: {
            const Clock::time_point now = Clock::now();
            PhaseProgress& state        = phases[index];
            update_rate(state, event.current, now);
            if (progress->enabled()) {
                if (now - state.last_interactive < kInteractiveRefresh) { return; }
                state.last_interactive = now;
                if (event.progress_unit == StartupProgressUnit::Bytes && event.total != 0) {
                    progress->update(interactive_progress_line(presentation, event, state));
                }
                return;
            }
            if (now - state.last_persistent < kPersistentRefresh) { return; }
            state.last_persistent = now;
            if (presentation.visibility != PhaseVisibility::Info) { return; }
            if (event.progress_unit == StartupProgressUnit::Bytes && event.total != 0) {
                logger->info("{}", progress_line_candidate(presentation, event, state,
                                                           static_cast<double>(event.current) /
                                                               static_cast<double>(event.total),
                                                           0, true, true, true));
            }
            return;
        }
        case StartupStatus::Complete: {
            progress->clear();
            if (event.phase == StartupPhase::EngineStartup) {
                engine_elapsed_ns = event.elapsed_ns;
                return;
            }
            const std::string line = complete_line(presentation, event);
            // A short preparation says nothing at its end: the next line follows at once.
            const bool brief = event.phase == StartupPhase::ProgramInitialize && event.elapsed_ns < 2'000'000'000U;
            if (presentation.visibility == PhaseVisibility::Info && !brief) {
                logger->info("{}", line);
            } else {
                logger->debug("{}", line);
            }
            return;
        }
        case StartupStatus::Failed:
            progress->clear();
            if (failure_logged) { return; }
            failure_logged = true;
            logger->error("startup failed | {} | {}", presentation.active,
                          format_pretty_duration(static_cast<double>(event.elapsed_ns) * 1.0e-9));
            return;
        }
    }

    std::shared_ptr<spdlog::logger> logger;
    std::shared_ptr<TerminalProgress> progress;
    std::array<PhaseProgress, kStartupPhaseCount> phases;
    std::uint64_t engine_elapsed_ns = 0;
    bool failure_logged             = false;
};

StartupLogRenderer::StartupLogRenderer(LoggingRuntime& logging)
    : impl_(std::make_shared<Impl>(logging.logger(), logging.terminal_progress())) {}

StartupLogRenderer::~StartupLogRenderer() = default;

StartupObserver StartupLogRenderer::observer() {
    const std::shared_ptr<Impl> state = impl_;
    return StartupObserver{
        .callback = [state](const StartupEvent& event) { state->render(event); }};
}

void StartupLogRenderer::engine_ready(const LoadSummary& load) {
    impl_->progress->clear();
    const double total_seconds = impl_->engine_elapsed_ns != 0
                                     ? static_cast<double>(impl_->engine_elapsed_ns) * 1.0e-9
                                     : load.load_seconds;
    impl_->logger->info("engine ready | {} | total {} | GPU upload {}",
                        format_pretty_text(load.model_name), format_pretty_duration(total_seconds),
                        format_pretty_bytes(load.host_to_device_bytes));
    impl_->logger->debug(
        "load detail | architecture {} | artifact read {} | H2D {} | staging peak {} | device "
        "objects {} | host objects {} | CUDA sync {}",
        format_pretty_text(load.architecture), format_pretty_bytes(load.artifact_bytes_read),
        format_pretty_bytes(load.host_to_device_bytes),
        format_pretty_bytes(load.peak_staging_bytes), format_pretty_count(load.device_object_count),
        format_pretty_count(load.host_object_count), load.cuda_sync_mode);
    // Whether fast paths run and what that means for a request's output; the paths themselves and
    // the configuration they are qualified for are engine detail.
    if (!load.fast_path_configuration.empty()) {
        std::string paths;
        for (const std::string& path : load.fast_paths) {
            paths += (paths.empty() ? "" : ", ") + path;
            // The idle width startup planned, against the chunk taken beside decode work.
            if (path == fast_path_name(FastPath::IdleWidePrefill) && load.idle_prefill_width != 0) {
                paths += load.idle_prefill_width > load.prefill_chunk
                             ? " (" + std::to_string(load.idle_prefill_width) + " idle, " +
                                   std::to_string(load.prefill_chunk) + " beside decode)"
                             : std::string(" (inactive: no step wider than ") +
                                   std::to_string(load.prefill_chunk) + " fits)";
            }
        }
        const std::string state =
            !load.fast_paths.empty() ? "on (" + std::to_string(load.fast_paths.size()) + ")"
            : load.fast_paths_disabled ? std::string("off")
                                       : std::string("none qualified for this configuration");
        impl_->logger->info("fast paths | {} | {}", state,
                            load.request_invariant
                                ? "request-invariant: a request's output never depends on other "
                                  "requests"
                                : "a request's output can depend on the requests running beside it");
        impl_->logger->debug("fast paths | {} | qualified for {}", paths.empty() ? "none" : paths,
                             load.fast_path_configuration);
    }
    // The temporary A/B switches: the ones set, so an arm can be checked from its log; every
    // switch's value with --log-level debug.
    if (!load.temporary_switches.empty()) {
        std::string set;
        for (std::size_t begin = 0; begin < load.temporary_switches.size();) {
            const std::size_t end = std::min(load.temporary_switches.find(" | ", begin),
                                             load.temporary_switches.size());
            const std::string_view item =
                std::string_view(load.temporary_switches).substr(begin, end - begin);
            if (!item.ends_with("=unset")) { set += (set.empty() ? "" : " | ") + std::string(item); }
            begin = end + 3;
        }
        if (!set.empty()) { impl_->logger->info("temporary switches | {}", set); }
        impl_->logger->debug("temporary switches | {}", load.temporary_switches);
    }
    // Projections whose format and shape have no column-invariant route: decode and verification
    // stay request-invariant by running each once per column, which is much slower. Such an
    // artifact is unsupported, so say so plainly.
    if (!load.column_by_column_projections.empty()) {
        std::string projections;
        for (const std::string& projection : load.column_by_column_projections) {
            projections += (projections.empty() ? "" : ", ") + projection;
        }
        impl_->logger->warn(
            "UNSUPPORTED ARTIFACT: decode and verification will run VERY SLOWLY | these projections "
            "have no column-invariant route, so each runs one column at a time to keep outputs "
            "request-invariant | {} | convert with a supported recipe for full speed",
            projections);
    }
    impl_->logger->debug("context cost | transfer {} | prefill {} | signature {}",
                         context_cost_preset_source_name(load.context_cost.transfer_source),
                         context_cost_preset_source_name(load.context_cost.prefill_source),
                         load.prefill_signature);
    const LoadSummary::PrefixCacheRestore& cache = load.prefix_cache;
    // Coverage is what came back against what the file held; the Host budget is only the reason a
    // shortfall gives (entries kept on SSD need no Host slab, so a smaller Host alone loses nothing).
    const bool host_short = cache.required_host_bytes > cache.host_bytes;
    const std::string host_note =
        host_short ? " | the file needs " + format_pretty_bytes(cache.required_host_bytes) +
                         " of Host tier; --host-context-mib gives " +
                         format_pretty_bytes(cache.host_bytes)
                   : std::string();
    if (cache.restored && cache.snapshots == 0 && cache.saved_snapshots != 0) {
        // Nothing resumes without a snapshot, and a restore keeps only the blocks its snapshots
        // resume through: say so, since the save at shutdown then replaces the whole file.
        impl_->logger->warn(
            "prefix cache not restored | none of the file's {} snapshots could be kept{} | the save "
            "at shutdown replaces the file",
            format_pretty_count(cache.saved_snapshots), host_note);
    } else if (cache.restored &&
               (cache.snapshots < cache.saved_snapshots || cache.blocks < cache.saved_blocks)) {
        impl_->logger->warn("prefix cache partly restored | {} of {} snapshots | {} of {} blocks | {} | {} | "
                            "{}",
                            format_pretty_count(cache.snapshots),
                            format_pretty_count(cache.saved_snapshots),
                            format_pretty_count(cache.blocks), format_pretty_count(cache.saved_blocks),
                            format_pretty_bytes(cache.bytes), format_pretty_duration(cache.seconds),
                            host_short ? host_note.substr(3) + ", so the most valuable snapshots were kept"
                                       : std::string("the rest was dropped"));
    } else if (cache.restored) {
        impl_->logger->info("prefix cache restored | {} blocks | {} snapshots | {} | {}{}",
                            format_pretty_count(cache.blocks), format_pretty_count(cache.snapshots),
                            format_pretty_bytes(cache.bytes), format_pretty_duration(cache.seconds),
                            host_note);
    } else if (load.prefix_cache.attempted) {
        impl_->logger->info("prefix cache not restored | {}", load.prefix_cache.message);
    }
    // A restore that salvaged the undamaged entries still dropped the damaged ones.
    if (cache.restored && !cache.message.empty()) {
        impl_->logger->warn("prefix cache data dropped | {}", cache.message);
    }
    // The SSD tier's copies come back without being read (each slab is checked at its first use).
    if (cache.restored && (cache.ssd_snapshots != 0 || cache.ssd_blocks != 0)) {
        impl_->logger->info("prefix cache SSD tier kept | {} snapshots | {} blocks",
                            format_pretty_count(cache.ssd_snapshots), format_pretty_count(cache.ssd_blocks));
    }
    if (cache.restored && !cache.ssd_message.empty()) {
        impl_->logger->warn("prefix cache SSD copies not used | {}", cache.ssd_message);
    }
}

void StartupLogRenderer::chat_template_roles(infernix::ChatTemplateRoleSupport roles,
                                             std::string_view active_override_path) {
    std::vector<std::string> lowered;
    if (roles.lowers_late_system()) {
        lowered.emplace_back("a system message after the first (sent as a user message)");
    }
    if (!roles.late_developer) {
        lowered.emplace_back("a developer message after the first (sent as a user message)");
    }
    if (!roles.leading_developer) {
        lowered.emplace_back(roles.leading_system
                                 ? "a leading developer message (sent as a system message)"
                                 : "a leading developer message (sent as a user message)");
    }
    if (lowered.empty()) { return; }
    std::string listed;
    for (std::size_t index = 0; index < lowered.size(); ++index) {
        listed += index == 0 ? "" : index + 1 == lowered.size() ? " or " : ", ";
        listed += lowered[index];
    }
    std::string override_note;
    if (!active_override_path.empty()) {
        override_note = " | override active: " + std::string(active_override_path);
    }
    // Debug: nothing is wrong and nothing is lost unless a client sends such a turn; the serve says so
    // at Info on the first request that has one (OperationalLog::request_start).
    impl_->logger->debug(
        "chat template | the active template cannot render {}; each such message keeps its text "
        "and position | to keep every role, pass --chat-template tools/chat_templates/qwen3_8.jinja "
        "(also in the release zip's chat_templates folder){}",
        listed, override_note);
}

} // namespace infernix::product
