#pragma once

// What a start and a running Engine report: startup events and diagnostics, and who receives them. A part of infernix/types.h.

#include <cstdint>
#include <functional>
#include <string>

namespace infernix {

enum class StartupPhase : std::uint8_t {
    EngineStartup,
    CudaInitialize,
    ArtifactInspect,
    TargetPlan,
    WeightsMaterialize,
    // A companion drafter's weights (--draft-model), read after the model's own.
    DraftWeightsMaterialize,
    WeightsStagingPin,
    TargetFinalize,
    FrontendInitialize,
    ProgramInitialize,
    HostContextPin,
    CudaGraphPrepare,
    PrefixCacheLoad,
    EngineFinalize,
};

enum class StartupStatus : std::uint8_t {
    Begin,
    Progress,
    Complete,
    Failed,
};

enum class StartupProgressUnit : std::uint8_t {
    None,
    Bytes,
};

struct StartupEvent {
    StartupPhase phase                = StartupPhase::EngineStartup;
    StartupStatus status              = StartupStatus::Begin;
    StartupProgressUnit progress_unit = StartupProgressUnit::None;
    std::uint64_t current             = 0;
    std::uint64_t total               = 0;
    std::uint64_t elapsed_ns          = 0;
};

struct StartupObserver {
    // Startup diagnostics never participate in Engine control flow. Callback exceptions are
    // ignored by the publishing boundary so a logging failure cannot invalidate model startup.
    std::function<void(const StartupEvent& event)> callback;
};

enum class DiagnosticLevel : std::uint8_t {
    Debug,
    Info,
    Warning,
    Error,
};

// One runtime diagnostic from the Engine worker or its shutdown, or a core CUDA failure reported
// from any thread.
struct Diagnostic {
    DiagnosticLevel level = DiagnosticLevel::Info;
    std::string message;
};

struct DiagnosticObserver {
    // Receives every diagnostic, from the worker thread, the Engine's helper threads (the startup
    // constraint warm-up, expert offload workers), the destructor, or a core CUDA failure on any
    // thread, so it must be thread-safe; the product decides which levels to show. A callback on the
    // worker thread may call the Engine's memory_summary and reset_memory_peaks. Without a
    // callback, Info and above go to stderr. Callback exceptions are ignored so a logging failure
    // cannot disturb execution.
    std::function<void(const Diagnostic& diagnostic)> callback;
    // Whether the callback would show a diagnostic of this level now (it may change while the Engine
    // runs). The Engine builds a Debug diagnostic's text only when this says yes. Empty: every level.
    // Called on the worker thread, so it must be cheap and thread-safe.
    std::function<bool(DiagnosticLevel level)> enabled;
};

} // namespace infernix
