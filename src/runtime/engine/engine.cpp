#include "infernix/engine.h"

#include "core/device.h"
#include "core/gpu_steps.h"
#include "core/host_memory.h"
#include "core/nvtx.h"
#include "core/io_priority.h"
#include "core/power_throttling.h"
#include "core/released_memory.h"
#include "core/startup.h"
#include "core/temporary_switches.h"
#include "core/vram_budget.h"
#include "infernix/ops/kernel_images.h"
#include "infernix/ops/lossless_ops.h"
#include "runtime/contract/sampling.h"
#include "runtime/contract/request.h"
#include "runtime/engine/causal_score_core.h"
#include "runtime/engine/constraint_validation.h"
#include "runtime/engine/engine_core.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/context_cache/hybrid_resource_manager.h"
#include "runtime/engine/model_families.h"
#include "runtime/engine/model_shelf.h"
#include "runtime/engine/stop_request.h"
#include "runtime/expert_offload/engine_activity.h"
#include "runtime/expert_offload/host_slot_pool.h"
#include "runtime/expert_offload/route_trace.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace infernix {
namespace {

// The per-thread stack an Engine reserves (design note candidates §22 VM-12). The driver keeps stack x resident
// threads of local memory for it (1 KiB by default, ~267 MiB on an RTX 5090), taken before the Programs size their
// frames and KV. Every kernel off the lossless route has a frame of at most 240 bytes (cuobjdump of the 2026-10-26
// build: the GGUF dense tiles), so 256 bytes serve them; the lossless route's attention and fallback GEMMs need up to
// 1,472 (twenty-two functions over 256), so a lossless Engine reserves 1.5 KiB up front instead of the driver growing
// the stack outside the plan at their first launch.
constexpr std::size_t kStackBytes         = 256;
constexpr std::size_t kLosslessStackBytes = 1536;

// The calling thread's CUDA device, put back when this ends: planning and an Engine's last release select the Engine's
// device for their work, which must not change what the caller's own CUDA calls use (RX-1036, RX-1054).
class CallerDevice {
public:
    CallerDevice() noexcept { capture(); }
    CallerDevice(const CallerDevice&)            = delete;
    CallerDevice& operator=(const CallerDevice&) = delete;
    ~CallerDevice() {
        int now = -1;
        if (device_ >= 0 && cudaGetDevice(&now) == cudaSuccess && now != device_) { (void)cudaSetDevice(device_); }
    }
    void capture() noexcept {
        int device = -1;
        device_    = cudaGetDevice(&device) == cudaSuccess ? device : -1;
    }

private:
    int device_ = -1;
};

// What a refusal says of the PC's other cards: the first that Infernix runs on.
std::string usable_device() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) { return {}; }
    for (int id = 0; id < count; ++id) {
        cudaDeviceProp props{};
        if (cudaGetDeviceProperties(&props, id) == cudaSuccess && props.major == 12 && props.minor == 0) {
            return std::string("; use --device ") + std::to_string(id) + " (" + props.name + ")";
        }
    }
    return {};
}

// A start reads the kernel images beside its weight read, after its RAM plan (ops::KernelImagesLoad).
DeviceContext initialize_device(const EngineOptions& options) {
    StartupPhaseScope phase(options.startup_observer, StartupPhase::CudaInitialize);
    DeviceContext device(options.device);
    // Every kernel is built for sm_120a alone: another GPU is refused by name here, before the artifact is read, rather
    // than at its first kernel launch after a long load (candidates IH-01).
    if (device.compute_capability() != 120) {
        throw std::runtime_error("Infernix needs an NVIDIA GPU of compute capability 12.0 (sm_120a: GeForce RTX 50 "
                                 "series, RTX PRO Blackwell); device " + std::to_string(options.device) + ", " +
                                 device.props.name + ", is compute capability " + std::to_string(device.props.major) +
                                 "." + std::to_string(device.props.minor) + usable_device());
    }
    const std::size_t stack = options.lossless ? kLosslessStackBytes : kStackBytes;
    device.bind_to_current_thread();
    if (const cudaError_t err = cudaDeviceSetLimit(cudaLimitStackSize, stack); err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaDeviceSetLimit(cudaLimitStackSize) failed: ") + cudaGetErrorString(err));
    }
    phase.complete();
    return device;
}

runtime::ResolvedRequestOptions resolve_request_options(const ModelSamplingDefaults& defaults,
                                                        SamplingMode mode, RequestOptions options, std::int32_t top_k_limit) {
    if (options.execution.thinking.budget && *options.execution.thinking.budget == 0) {
        throw std::invalid_argument("thinking budget must be positive");
    }
    const std::vector<TokenId>& readout = options.execution.readout_tokens;
    if (readout.size() > kMaximumReadoutTokens) {
        throw std::invalid_argument("readout names more than kMaximumReadoutTokens tokens");
    }
    if (!readout.empty() && options.execution.requested_output_tokens == 0) {
        // The readout is taken where the first output token is chosen.
        throw std::invalid_argument("readout requires at least one requested output token");
    }
    std::vector<TokenId> distinct = readout;
    std::ranges::sort(distinct);
    if (std::ranges::adjacent_find(distinct) != distinct.end()) {
        throw std::invalid_argument("readout tokens must be distinct");
    }
    const TokenConstraint& constraint = options.execution.constraint;
    runtime::validate_constraint_shape(constraint, options.execution.thinking, options.execution.requested_output_tokens);
    runtime::ResolvedRequestOptions resolved;
    resolved.execution.sampling =
        runtime::resolve_sampling(defaults, mode, options.execution.sampling, options.constraint.has_value(), top_k_limit);
    resolved.execution.requested_output_tokens = options.execution.requested_output_tokens;
    resolved.execution.allow_prefix_reuse      = options.execution.allow_prefix_reuse;
    resolved.execution.thinking                = options.execution.thinking;
    resolved.execution.readout_tokens          = std::move(options.execution.readout_tokens);
    resolved.execution.constraint              = std::move(options.execution.constraint);
    resolved.execution.publish_endpoint        = !options.execution.decision;
    resolved.decision                          = options.execution.decision;
    resolved.stop                            = std::move(options.stop);
    resolved.output                            = options.output;
    resolved.constraint                        = options.constraint;
    resolved.tool_choice                       = std::move(options.tool_choice);
    resolved.ngram_session                     = std::move(options.ngram_session);
    return resolved;
}

// std::variant over the types of `Ts`, each once.
template <class Variant, class... Ts>
struct Distinct {
    using type = Variant;
};
template <class... Held, class T, class... Ts>
struct Distinct<std::variant<Held...>, T, Ts...>
    : Distinct<std::conditional_t<(std::is_same_v<Held, T> || ...), std::variant<Held...>, std::variant<Held..., T>>, Ts...> {};

template <class List>
struct PromptOf;
template <class First, class... Families>
struct PromptOf<runtime::FamilyList<First, Families...>>
    : Distinct<std::variant<typename First::Instance::ModelContract::PreparedPrompt>,
               typename Families::Instance::ModelContract::PreparedPrompt...> {};

} // namespace

class PreparedPrompt::Impl {
public:
    // The prompt of the Engine's model family (the Qwen families share one frontend, so one prompt type).
    using Value = typename PromptOf<runtime::ModelFamilies>::type;

    template <class Prepared>
    Impl(PromptSummary prompt_summary, PromptPreparationStats preparation, SamplingMode mode, Prepared prepared)
        : summary(std::move(prompt_summary)), prepare(std::move(preparation)), sampling_mode(mode),
          value(std::move(prepared)) {}

    PromptSummary summary;
    PromptPreparationStats prepare;
    SamplingMode sampling_mode = SamplingMode::Thinking;
    // Rendered by the chat template (Engine::prepare), not raw tokens (prepare_tokens): --dynamic-ablation's gate
    // reads it (ResolvedExecutionOptions::templated_thinking).
    bool templated = false;
    // The Engine that prepared it (Engine::Impl::identity): its token ids, positions and media come from that Engine's
    // tokenizer, template and frontend, which another Engine of the same family need not share (candidates RX-290).
    std::uint64_t origin = 0;
    Value value;
};

PreparedPrompt::PreparedPrompt() noexcept                            = default;
PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty;
    return impl_ != nullptr ? impl_->prepare : empty;
}

std::span<const TokenId> PreparedPrompt::token_ids() const noexcept {
    if (impl_ == nullptr) { return {}; }
    return std::visit([](const auto& value) { return value.token_ids(); }, impl_->value);
}

std::vector<PromptMediaItem> PreparedPrompt::media_items() const {
    if (impl_ == nullptr) { return {}; }
    return std::visit([](const auto& prompt) { return runtime::media_items_of(prompt); }, impl_->value);
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

class GenerationHandle::Impl {
public:
    class Concept {
    public:
        virtual ~Concept() = default;
        virtual GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) = 0;
        virtual bool await_admission(const CancellationView& cancellation,
                                     std::chrono::steady_clock::time_point until) = 0;
    };

    template <class Submission>
    class Model final : public Concept {
    public:
        Model(std::shared_ptr<void> keep_alive, Submission submission)
            : keep_alive_(std::move(keep_alive)), submission_(std::move(submission)) {}

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) override {
            return submission_.wait(sink, cancellation);
        }

        bool await_admission(const CancellationView& cancellation,
                             std::chrono::steady_clock::time_point until) override {
            return submission_.await_admission(cancellation, until);
        }

    private:
        std::shared_ptr<void> keep_alive_;
        Submission submission_;
    };

    template <class Submission>
    Impl(std::shared_ptr<void> keep_alive, Submission submission,
         ResolvedSamplingParameters sampling)
        : state_(std::make_unique<Model<Submission>>(std::move(keep_alive), std::move(submission))),
          sampling_(sampling) {}

    GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
        return state_->wait(sink, cancellation);
    }

    bool await_admission(const CancellationView& cancellation, std::chrono::steady_clock::time_point until) {
        return state_->await_admission(cancellation, until);
    }

    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept {
        return sampling_;
    }

private:
    std::unique_ptr<Concept> state_;
    ResolvedSamplingParameters sampling_;
};

GenerationHandle::GenerationHandle() noexcept                              = default;
GenerationHandle::~GenerationHandle()                                      = default;
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty;
    return impl_ != nullptr ? impl_->resolved_sampling() : empty;
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (impl_ == nullptr) { throw std::logic_error("GenerationHandle is empty"); }
    std::unique_ptr<Impl> impl = std::move(impl_);
    return impl->wait(sink, cancellation);
}

bool GenerationHandle::await_admission(const CancellationView& cancellation,
                                       std::chrono::steady_clock::time_point until) {
    if (impl_ == nullptr) { throw std::logic_error("GenerationHandle is empty"); }
    return impl_->await_admission(cancellation, until);
}

namespace {

// Each Engine's identity, which its prepared prompts carry (PreparedPrompt::Impl::origin).
std::atomic<std::uint64_t> g_engine_identities{0};

// The lossless ops' noise seed and scale are __constant__ symbols, one copy per device context (ops/lossless/noise.cuh),
// which every lossless kernel launched on the device reads. A lossless Engine claims its device's setting before it
// writes it; while one holds a claim, another whose setting differs is refused before it changes anything, so it
// cannot alter a running Engine's arithmetic, even when its own load fails later (candidates RX-291). Engines of the
// same setting share the claim; the last to end releases it.
class LosslessNoiseClaim {
public:
    LosslessNoiseClaim() = default;

    // Whether a lossless Engine of `options` would be refused now beside a held claim: the claim's own test, without
    // taking it (Engine::plan, RX-1098; the start rechecks under its own lock).
    static void check(const EngineOptions& options) {
        if (!options.lossless) { return; }
        std::lock_guard lock(mutex());
        const auto found = claims().find(options.device);
        refuse_if_different(options, found == claims().end() ? 0U : found->second.holders,
                            found == claims().end() ? Setting{} : found->second.setting);
    }

    explicit LosslessNoiseClaim(const EngineOptions& options) {
        if (!options.lossless) { return; }
        std::lock_guard lock(mutex());
        auto& [held, holders] = claims()[options.device];
        const Setting setting = setting_of(options);
        refuse_if_different(options, holders, held);
        if (holders == 0) {
            ops::lossless_set_noise(setting.seed, setting.units, setting.scale);
            held = setting;
        }
        ++holders;
        device_ = options.device;
    }

    LosslessNoiseClaim(const LosslessNoiseClaim&)            = delete;
    LosslessNoiseClaim& operator=(const LosslessNoiseClaim&) = delete;

    ~LosslessNoiseClaim() {
        if (!device_) { return; }
        std::lock_guard lock(mutex());
        if (const auto found = claims().find(*device_); found != claims().end() && --found->second.holders == 0) {
            claims().erase(found);
        }
    }

private:
    struct Setting {
        std::uint64_t seed  = 0;
        std::uint32_t units = 0;
        float scale         = 1.0F;
        bool operator==(const Setting&) const = default;
    };
    // With no seed every unit rounds to nearest: the units and the scale then change nothing.
    static Setting setting_of(const EngineOptions& options) {
        return options.lossless_noise_seed == 0
                   ? Setting{}
                   : Setting{options.lossless_noise_seed, options.lossless_noise_units, options.lossless_noise_scale};
    }
    static void refuse_if_different(const EngineOptions& options, std::uint32_t holders, const Setting& held) {
        if (holders != 0 && !(held == setting_of(options))) {
            throw std::invalid_argument(
                "another lossless Engine on device " + std::to_string(options.device) +
                " runs a different noise setting (--lossless-noise-*): the lossless ops' noise is set per device, "
                "so stop that Engine first or use the same setting");
        }
    }
    struct Claim {
        Setting setting;
        std::uint32_t holders = 0;
    };
    static std::mutex& mutex() {
        static std::mutex m;
        return m;
    }
    static std::map<int, Claim>& claims() {
        static std::map<int, Claim> c;
        return c;
    }
    std::optional<int> device_;
};

// One family's started Engine: its instance and the core its purpose runs, which goes first.
template <class F>
struct StartedFamily {
    using Family     = F;
    using Instance   = typename F::Instance;
    using Generation = runtime::EngineCore<Instance>;
    using Scoring    = runtime::CausalScoreCore<Instance>;

    std::unique_ptr<Instance> instance;
    std::unique_ptr<Generation> generation; // exactly one of the two until the Engine ends
    std::unique_ptr<Scoring> scoring;
};

} // namespace

class Engine::Impl {
public:
    const std::uint64_t identity = g_engine_identities.fetch_add(1, std::memory_order_relaxed) + 1;

    // A prompt this Engine prepared; another Engine's, even of the same family, is refused before it is used.
    void check_origin(const PreparedPrompt::Impl& prompt) const {
        if (prompt.origin != identity) { throw std::invalid_argument("PreparedPrompt was prepared by another Engine"); }
    }

    // The core's prepared prompt, taken from the facade's variant.
    template <class CoreType>
    static auto take_prompt(PreparedPrompt::Impl::Value& value) {
        using Prompt = typename CoreType::PreparedPrompt;
        if (!std::holds_alternative<Prompt>(value)) {
            throw std::logic_error("PreparedPrompt of another model family passed its origin check");
        }
        return std::move(std::get<Prompt>(value));
    }

    explicit Impl(EngineOptions engine_options,
                  std::shared_ptr<runtime::expert_offload::HostSlotPool> slot_pool = nullptr,
                  std::shared_ptr<runtime::ModelShelf> shelf                       = nullptr)
        : Impl(runtime::choose_family(std::move(engine_options)),
               runtime::StartContext{.slot_pool = std::move(slot_pool), .shelf = std::move(shelf)}) {}

    Impl(runtime::ChosenFamily chosen, const runtime::StartContext& start)
        : options(std::move(chosen.options)), device(initialize_device(options)), noise_claim(options) {
        nvtx::ScopedRange load_range(nvtx::Name::EngineLoad, nvtx::Category::Runtime);
        std::visit([&]<class F>(std::type_identity<F>) { start_family<F>(start); }, chosen.family);
    }

    template <class F>
    void start_family(const runtime::StartContext& start) {
        // The host's idle page-locked expert chunks serve a Qwen4 start only: another family's start (whose model the
        // shelf drops from a Qwen4 switch too) would hold them idle beside its own RAM plan (RX-1396).
        if (start.slot_pool && !F::kTakesHostSlots) { start.slot_pool->release_idle(); }
        auto constructed        = F::construct(options, device, start);
        auto& started           = model.template emplace<StartedFamily<F>>();
        started.instance        = std::move(constructed.instance);
        load                    = std::move(constructed.load);
        model_metadata          = std::move(constructed.model_metadata);
        load.cuda_sync_mode     = device.sync_mode();
        load.temporary_switches = temporary_switches::describe(F::kSwitches);
        sampling_defaults       = started.instance->frontend.sampling_defaults();
        top_k_limit             = F::kTopKLimit;
        StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
        if (options.purpose == EnginePurpose::CausalScoring) {
            started.scoring = std::make_unique<typename StartedFamily<F>::Scoring>(*started.instance, device);
        } else {
            started.generation = std::make_unique<typename StartedFamily<F>::Generation>(*started.instance, device, options);
        }
        finalize_phase.complete();
    }

    ~Impl() noexcept {
        // The thread that drops the last reference (a GenerationHandle's, maybe) gets its own device back once every
        // member is destroyed (restore_caller is the first member, so the last destroyed).
        restore_caller.capture();
        device.bind_to_current_thread_noexcept();
        const bool persists = persists_prefix_cache();
        stop(); // the worker announces the prefix cache save as it begins
        // Joins the generation core's orderly stop, which saves the Host tier before dropping it.
        std::visit(
            []<class S>(S& started) {
                if constexpr (!std::is_same_v<S, std::monostate>) {
                    started.generation.reset();
                    started.scoring.reset();
                }
            },
            model);
        try {
            device.synchronize();
        } catch (...) {}
        if (persists) { report_prefix_cache_save(); }
    }

    void stop() noexcept {
        running.end(); // a stopping Engine no longer shares the machine with a calibration (RX-1292)
        (void)runtime::begin_stop(stop_requested, [this] {
            std::visit(
                []<class S>(S& started) {
                    if constexpr (!std::is_same_v<S, std::monostate>) {
                        if (started.generation) { started.generation->stop(); }
                        if (started.scoring) { started.scoring->stop(); }
                    }
                },
                model);
        });
    }

    // Every family's `f` returns one type; an Engine with no model (a start that threw) has none to ask. Above its users,
    // whose return type is deduced from it.
    template <class Model, class F>
    static decltype(auto) visit_model(Model& model, F&& f) {
        using First = std::variant_alternative_t<1, std::remove_const_t<Model>>;
        using Asked = std::conditional_t<std::is_const_v<Model>, const First, First>;
        using Result = std::invoke_result_t<F&, Asked&>;
        return std::visit(
            [&]<class S>(S& started) -> Result {
                if constexpr (std::is_same_v<std::remove_const_t<S>, std::monostate>) {
                    throw std::logic_error("Engine core is unavailable");
                } else {
                    return f(started);
                }
            },
            model);
    }
    // `f(started)` for the family that started.
    template <class F>
    decltype(auto) with_model(F&& f) const {
        return visit_model(model, std::forward<F>(f));
    }
    template <class F>
    decltype(auto) with_model(F&& f) {
        return visit_model(model, std::forward<F>(f));
    }

    // `f(core)` for the core that runs, of either purpose.
    template <class F>
    decltype(auto) with_core(F&& f) const {
        return with_model([&](const auto& started) -> decltype(auto) {
            if (started.generation) { return f(std::as_const(*started.generation)); }
            if (started.scoring) { return f(std::as_const(*started.scoring)); }
            throw std::logic_error("Engine core is unavailable");
        });
    }

    // Calls `f` with the model family's frontend.
    template <class F>
    decltype(auto) with_frontend(F&& f) const {
        return with_model([&](const auto& started) -> decltype(auto) { return f(std::as_const(started.instance->frontend)); });
    }

    [[nodiscard]] std::uint32_t capacity() const {
        return with_model([&]<class S>(const S& started) { return S::Family::capacity(*started.instance, options); });
    }

    [[nodiscard]] bool persists_prefix_cache() const noexcept {
        return options.purpose == EnginePurpose::Generation && !std::holds_alternative<std::monostate>(model) &&
               options.context_cache.enabled && !options.context_cache.hybrid.persistent_file.empty();
    }

    void report_prefix_cache_save() const noexcept {
        try {
            report_prefix_cache_save(
                with_model([]<class S>(const S& started) -> std::optional<runtime::prefix_cache::PersistResult> {
                    return S::Family::shutdown_save(*started.instance);
                }));
        } catch (const std::exception& error) {
            runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                                        "prefix cache not saved: %s", error.what());
        } catch (...) {}
    }

    void report_prefix_cache_save(const std::optional<runtime::prefix_cache::PersistResult>& result) const {
        if (!result) {
            runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                                        "prefix cache not saved: the Engine did not stop cleanly");
            return;
        }
        const runtime::prefix_cache::PersistResult& saved = *result;
        if (saved.ok) {
            runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                                        "prefix cache saved: %llu blocks, %llu snapshots, "
                                        "%.1f MiB in %.1f s",
                                        static_cast<unsigned long long>(saved.blocks),
                                        static_cast<unsigned long long>(saved.snapshots),
                                        static_cast<double>(saved.bytes) / 1048576.0, saved.seconds);
            if (!saved.durability_unconfirmed.empty()) {
                runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                                            "prefix cache saved, but the file may not survive a crash: %s",
                                            saved.durability_unconfirmed.c_str());
            }
        } else {
            runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                                        "prefix cache not saved: %s", saved.message.c_str());
        }
    }

    CallerDevice restore_caller; // first: destroyed after everything else (~Impl)
    EngineOptions options;
    DeviceContext device;
    // Before the instances and the core, so it is released after their last kernel.
    LosslessNoiseClaim noise_claim;
    LoadSummary load;
    ModelMetadata model_metadata;
    ModelSamplingDefaults sampling_defaults;
    std::int32_t top_k_limit = runtime::kTopKLimit;
    runtime::ModelFamilies::Started<StartedFamily> model;
    std::atomic<bool> stop_requested{false};
    // Counted once the start has completed (Engine's constructors), until stop(): a CPU-rate calibration of another
    // Engine in this process that overlaps it does not publish its readings as a quiet reference.
    runtime::expert_offload::RunningEngine running;
    // device_memory(): its own source, opened at the first reading.
    std::mutex vram_mutex;
    std::unique_ptr<VramBudgetSource> vram_source;
};

class EngineHost::Impl {
public:
    // The SSD expert tier's page-locked chunks (HostExpertTier's own allocation: cudaHostAlloc, freed by
    // cudaFreeHost), shared with every Program started on the host.
    std::shared_ptr<runtime::expert_offload::HostSlotPool> slots =
        std::make_shared<runtime::expert_offload::HostSlotPool>([](void* p) { (void)cudaFreeHost(p); });
    // The immutable model the last Engine on the host kept, for the next start of the
    // same weights (runtime/engine/model_shelf.h).
    std::shared_ptr<runtime::ModelShelf> models = std::make_shared<runtime::ModelShelf>();
};

EngineHost::EngineHost() : impl_(std::make_shared<Impl>()) {}
EngineHost::~EngineHost()                                = default;
EngineHost::EngineHost(EngineHost&&) noexcept            = default;
EngineHost& EngineHost::operator=(EngineHost&&) noexcept = default;

void EngineHost::release() noexcept {
    if (impl_) {
        impl_->slots->release_idle();
        impl_->models->release();
    }
}

std::uint64_t EngineHost::kept_bytes() const noexcept {
    try {
        // The idle expert slots and the kept Model's page-locked host objects: what release() gives back (RX-1124).
        return impl_ ? impl_->slots->idle_bytes() + impl_->models->kept_pinned_bytes() : 0;
    } catch (...) {
        return 0;
    }
}

namespace {

// PreparationControl's contract (types.h) for every family, at the Engine's entry and return: a request that is cancelled
// or expired before or during its preparation is refused even where its frontend has no checkpoint for the stage it
// was in (candidates EA-15).
void check_preparation_control(const PreparationControl& control) {
    if (control.cancellation.requested()) {
        throw RequestError(RequestErrorKind::Cancelled, "inference request was cancelled during prompt preparation");
    }
    if (control.deadline != std::chrono::steady_clock::time_point{} &&
        std::chrono::steady_clock::now() >= control.deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout, "inference request expired during prompt preparation");
    }
}

// Process settings every start applies first.
void prepare_process(const EngineOptions& options) {
    if (options.gpu_step_trace) { gpu_steps::enable(); } // before the device is opened
    // Before any host thread starts: a throttled process runs every one of them slower.
    if (const auto refused = exempt_process_from_power_throttling()) {
        runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                                    "Windows refused the power-throttling exemption (error %lu): run in a "
                                    "background window, the host threads may be slowed many times over",
                                    *refused);
    }
    // Before the artifact is read: an inherited low I/O priority throttles every direct read.
    if (const auto io = raise_low_io_priority()) {
        if (io->after >= kIoPriorityNormal) {
            runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                                        "raised the I/O priority this process inherited (%d, below normal) to normal: "
                                        "Windows throttles low-priority reads",
                                        io->before);
        } else {
            runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                                        "this process inherited I/O priority %d (below normal) and Windows refused to "
                                        "raise it: model, n-gram and SSD-tier reads may be several times slower; start "
                                        "the engine from a normal-priority process",
                                        io->before);
        }
    }
    // Under WSL2 every RAM reading is the virtual machine's: --ram-free-mib, an automatic --host-context-mib and
    // --ram-resize cannot see the Windows host's memory, and the host cannot take back what the engine page-locks.
    if (host_is_wsl()) {
        runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                                    "running under WSL2: --ram-free-mib (%llu MiB) and --ram-resize are measured inside "
                                    "the Linux VM, not on the Windows host, which cannot reclaim the RAM the engine "
                                    "page-locks; bound the VM with `memory=` in .wslconfig, or set --host-context-mib "
                                    "to leave Windows the RAM it needs",
                                    static_cast<unsigned long long>(options.ram_free_bytes >> 20));
    }
}

} // namespace

Engine::Engine(EngineOptions options) {
    prepare_process(options);
    StartupObserver startup_observer = options.startup_observer;
    StartupPhaseScope startup_phase(startup_observer, StartupPhase::EngineStartup);
    impl_ = std::make_shared<Impl>(std::move(options));
    impl_->running.begin();
    startup_phase.complete();
}

Engine::Engine(EngineOptions options, EngineHost& host) {
    if (!host.impl_) { throw std::logic_error("EngineHost is moved from"); }
    prepare_process(options);
    StartupObserver startup_observer = options.startup_observer;
    StartupPhaseScope startup_phase(startup_observer, StartupPhase::EngineStartup);
    // The Program shares the host's slot pool (ProgramOptions::expert_slot_pool): its tier gives the chunks back
    // when it ends, even after the host itself is gone.
    impl_ = std::make_shared<Impl>(std::move(options), host.impl_->slots, host.impl_->models);
    impl_->running.begin();
    startup_phase.complete();
}

std::string Engine::artifact_architecture(const std::filesystem::path& artifact) {
    // Every family reports its text component's one architecture name (Qwen3.5 and Qwen4 resolve it with the model
    // type, which never renames it; Inkling 2 requires it).
    const artifact::Reader reader(artifact);
    const auto& components = reader.directory().components;
    const auto text        = components.find("text");
    if (text == components.end()) {
        throw std::invalid_argument(artifact.string() + ": the artifact has no text component");
    }
    const auto names = text->second.config.find("architectures");
    if (names == text->second.config.end() || !names->is_array() || names->size() != 1 || !(*names)[0].is_string()) {
        throw std::invalid_argument(artifact.string() + ": the text component names no single architecture");
    }
    return (*names)[0].get<std::string>();
}

EnginePlan Engine::plan(EngineOptions engine_options, EnginePlanRelease release) {
    const ScopedReleasedMemory released(release.vram_bytes, release.ram_bytes);
    if (engine_options.gpu_step_trace) { gpu_steps::enable(); } // its counts and the graphs' room, as a start takes them
    // Destroyed last, after the plan's device context: the caller's device is its own again, whether the plan
    // succeeds or throws.
    const CallerDevice caller;
    runtime::ChosenFamily chosen = runtime::choose_family(std::move(engine_options));
    EngineOptions& options       = chosen.options;
    // A start beside a held lossless noise setting of another kind is refused: so is its plan (RX-1098).
    LosslessNoiseClaim::check(options);
    // The start's CUDA context and stack reserve come first there too, so the free memory the plan
    // reads is the free memory a start would read.
    DeviceContext device = initialize_device(options);
    EnginePlan plan;
    std::visit([&]<class F>(std::type_identity<F>) { (void)F::construct(options, device, {.plan = &plan}); }, chosen.family);
    return plan;
}

Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime);
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    check_preparation_control(control);
    return impl_->with_frontend([&](const auto& frontend) {
        auto prepared      = frontend.prepare(std::move(input), control);
        check_preparation_control(control);
        PromptSummary info = prepared.summary();
        info.thinking_close_tokens = frontend.thinking_close_tokens();
        const SamplingMode sampling_mode =
            info.starts_in_reasoning ? SamplingMode::Thinking : SamplingMode::NonThinking;
        if (info.prompt_tokens > impl_->capacity()) {
            throw std::logic_error("target Frontend admitted a prompt beyond Engine capacity");
        }
        const PromptPreparationStats preparation = prepared.preparation_stats();
        auto impl       = std::make_unique<PreparedPrompt::Impl>(info, preparation, sampling_mode, std::move(prepared));
        impl->templated = true;
        impl->origin    = impl_->identity;
        return PreparedPrompt(std::move(impl));
    });
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_identity) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime,
                                    static_cast<std::uint64_t>(token_ids.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (token_ids.size() > impl_->capacity()) {
        throw RequestError(ContextLengthDetails{.prompt_tokens = token_ids.size(),
                                                .max_context   = impl_->capacity()});
    }
    return impl_->with_frontend([&](const auto& frontend) {
        auto prepared      = frontend.prepare_tokens(std::move(token_ids), allow_prefix_identity);
        PromptSummary info = prepared.summary();
        info.thinking_close_tokens = frontend.thinking_close_tokens();
        if (info.prompt_tokens > impl_->capacity()) {
            throw std::logic_error("target Frontend admitted prompt tokens beyond capacity");
        }
        const PromptPreparationStats preparation = prepared.preparation_stats();
        auto impl   = std::make_unique<PreparedPrompt::Impl>(info, preparation, SamplingMode::Thinking, std::move(prepared));
        impl->origin = impl_->identity;
        return PreparedPrompt(std::move(impl));
    });
}

std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->with_frontend([&](const auto& frontend) { return frontend.tokenize_text(text); });
}

std::string Engine::detokenize(std::span<const TokenId> token_ids) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->with_frontend([&](const auto& frontend) { return frontend.detokenize(token_ids); });
}

std::string Engine::detokenize_bytes(std::span<const TokenId> token_ids) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->with_frontend([&](const auto& frontend) { return frontend.detokenize_bytes(token_ids); });
}

ChatTokens Engine::tokenize_chat(PromptInput input) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->with_frontend([&](const auto& frontend) { return frontend.tokenize_chat(std::move(input)); });
}

ScoreResult Engine::score_tokens(std::vector<TokenId> tokens, std::uint32_t first_target,
                                 ScoreOptions options) {
    nvtx::ScopedRange score_range(nvtx::Name::Score, nvtx::Category::Scoring,
                                  static_cast<std::uint64_t>(tokens.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::CausalScoring) {
        throw std::logic_error("score_tokens requires a CausalScoring Engine");
    }
    if (tokens.size() < 2 || tokens.size() > impl_->options.max_context) {
        throw std::invalid_argument("score_tokens token count must be in [2,max_context]");
    }
    if (first_target == 0 || first_target >= tokens.size()) {
        throw std::invalid_argument("score_tokens first_target must be in [1,token_count-1]");
    }
    const std::size_t positions = tokens.size() - first_target;
    if (options.top_k > kMaximumScoreTopTokens ||
        options.candidates_per_position > kMaximumScoreTopTokens) {
        throw std::invalid_argument("score_tokens top_k and candidates_per_position must be in "
                                    "[0,kMaximumScoreTopTokens]");
    }
    if (options.candidates.size() != positions * options.candidates_per_position) {
        throw std::invalid_argument(
            "score_tokens needs candidates_per_position candidates for every scored position");
    }
    if (options.logits_positions.size() > kMaximumScoreLogitPositions ||
        std::ranges::adjacent_find(options.logits_positions, std::ranges::greater_equal{}) != options.logits_positions.end() ||
        (!options.logits_positions.empty() && options.logits_positions.back() >= positions)) {
        throw std::invalid_argument("score_tokens logits_positions must be strictly ascending scored positions, at "
                                    "most kMaximumScoreLogitPositions");
    }
    if (options.prompt_hidden_states && impl_->options.lossless) {
        throw std::invalid_argument("score_tokens prompt_hidden_states is not offered on the lossless route");
    }
    // The owning Program finds the last user message's end in its own encoding; Inkling 2 has no such readout.
    if (options.hidden_states_at_last_user_end &&
        !impl_->with_model([]<class S>(const S&) { return S::Family::kLastUserStates; })) {
        throw std::invalid_argument("score_tokens hidden states at the last user message's end are offered on the "
                                    "Qwen chat-template models, Mistral 5 Nano and Muse Glimmer 1.5 only");
    }
    const bool hidden_states          = options.prompt_hidden_states;
    const bool argmax_only = options.argmax_only;
    bool argmax_by_top_k   = false;
    if (argmax_only) {
        if (options.top_k != 0 || options.candidates_per_position != 0 || !options.logits_positions.empty() ||
            hidden_states) {
            throw std::invalid_argument("score_tokens argmax_only excludes top_k, candidates, logits_positions and "
                                        "prompt_hidden_states");
        }
        // A family whose scoring does not select winners directly computes the first rank, whose scores are discarded.
        if (!impl_->with_model([]<class S>(const S&) { return S::Family::kSelectsWinners; })) {
            options.argmax_only = false;
            options.top_k       = 1;
            argmax_by_top_k     = true;
        }
    }
    const std::size_t logit_rows       = options.logits_positions.size();
    const std::size_t top_values       = positions * options.top_k;
    const std::size_t candidate_values = options.candidates.size();
    PreparedPrompt prompt              = prepare_tokens(std::move(tokens), false);
    ScoreResult result                 = impl_->with_model([&]<class S>(S& started) -> ScoreResult {
        if (!started.scoring) { throw std::logic_error("Engine scoring core is unavailable"); }
        return started.scoring->score(Impl::take_prompt<typename S::Scoring>(prompt.impl_->value), first_target,
                                      std::move(options));
    });
    if (result.logprobs.size() != (argmax_only && !argmax_by_top_k ? 0 : positions) ||
        result.top_ids.size() != (argmax_only ? positions : top_values) || result.top_logprobs.size() != top_values ||
        result.candidate_logprobs.size() != candidate_values ||
        (logit_rows == 0 ? !result.logits.empty() : result.logits.empty() || result.logits.size() % logit_rows != 0) ||
        result.hidden_states.empty() == hidden_states ||
        (hidden_states && (result.hidden_state_layers == 0 || result.hidden_states.size() % result.hidden_state_layers != 0))) {
        throw std::logic_error("target Program returned an invalid causal score count");
    }
    if (argmax_by_top_k) {
        result.logprobs.clear();
        result.top_logprobs.clear();
    }
    return result;
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    check_preparation_control(control);
    const std::uint32_t tokens = impl_->with_frontend(
        [&](const auto& frontend) { return frontend.count_tokens(std::move(input), control); });
    check_preparation_control(control);
    return tokens;
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->sampling_defaults;
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::Generation) {
        throw std::logic_error("submit requires a Generation Engine");
    }
    if (prompt.impl_ == nullptr) { throw std::invalid_argument("PreparedPrompt is empty"); }
    impl_->check_origin(*prompt.impl_);
    if (observation.live_timings) { observation.phase_timings = true; }
    if (consumer_mode != OutputConsumerMode::Streaming &&
        (observation.live_timings || observation.prompt_progress)) {
        throw std::invalid_argument("live generation observations require a Streaming consumer");
    }

    runtime::ResolvedRequestOptions resolved_options = resolve_request_options(
        impl_->sampling_defaults, prompt.impl_->sampling_mode, std::move(options), impl_->top_k_limit);
    if (prompt.impl_->templated) {
        resolved_options.execution.templated_thinking = prompt.impl_->summary.starts_in_reasoning;
    }
    const ResolvedSamplingParameters resolved_sampling = resolved_options.execution.sampling;
    const auto in_domain = [&](TokenId id) {
        return id >= 0 && static_cast<std::uint64_t>(id) < impl_->model_metadata.vocab_size;
    };
    for (const TokenId id : resolved_options.execution.readout_tokens) {
        if (!in_domain(id)) {
            throw std::invalid_argument("readout token is outside the tokenizer domain");
        }
    }
    runtime::validate_constraint_domain(resolved_options.execution.constraint, in_domain);
    // A token constraint chooses every output step itself, the end of the turn included.
    if (!resolved_options.execution.constraint.empty()) {
        resolved_options.execution.thinking.end_turn_in_thinking = true;
    }

    const PromptSummary prompt_summary = prompt.impl_->summary;
    if (prompt_summary.prompt_tokens > impl_->options.max_context) {
        throw RequestError(ContextLengthDetails{.prompt_tokens = prompt_summary.prompt_tokens,
                                                .max_context   = impl_->options.max_context});
    }
    const double prepare_seconds = prompt.impl_->prepare.seconds;
    if (resolved_options.execution.requested_output_tokens == 0) {
        // Answered here without the core, but only by an Engine that would accept the request: after stop() or a
        // failure a zero-token request is refused as Unavailable like any other, and an explicit deadline already past
        // is refused as QueueTimeout first, as EngineCore::submit does (a default deadline never is).
        if (runtime::explicit_deadline_expired(std::chrono::steady_clock::now(), pending_deadline)) {
            throw RequestError(RequestErrorKind::QueueTimeout, "inference request expired before submission");
        }
        if (!is_available()) { throw RequestError(RequestErrorKind::Unavailable, "inference engine is unavailable"); }
        struct ImmediateSubmission {
            GenerationResult result;
            OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;

            GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
                const bool streaming = consumer_mode == OutputConsumerMode::Streaming;
                if (streaming != (sink != nullptr)) {
                    throw std::invalid_argument(
                        "GenerationHandle wait sink does not match its submitted consumer mode");
                }
                if (cancellation.requested()) { result.finish_reason = FinishReason::Cancelled; }
                return std::move(result);
            }

            // Answered on submit: no queue, so no admission to wait for; valid on a stream-consumed handle only, as on
            // a queued one (candidates RX-292).
            bool await_admission(const CancellationView&, std::chrono::steady_clock::time_point) const {
                if (consumer_mode != OutputConsumerMode::Streaming) {
                    throw std::invalid_argument("await_admission requires a stream-consumed submission");
                }
                return true;
            }
        } immediate{.consumer_mode = consumer_mode};

        immediate.result.prompt                     = prompt_summary;
        immediate.result.finish_reason              = FinishReason::OutputLimit;
        immediate.result.thinking.configured_budget = resolved_options.execution.thinking.budget;
        immediate.result.timings.prepare_seconds    = prepare_seconds;
        immediate.result.timings.total_seconds      = prepare_seconds;
        prompt.impl_.reset();
        return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
            impl_, std::move(immediate), resolved_sampling));
    }

    return impl_->with_model([&]<class S>(S& started) -> GenerationHandle {
        if (!started.generation) { throw std::logic_error("Engine generation core is unavailable"); }
        auto submission = started.generation->submit(
            Impl::take_prompt<typename S::Generation>(prompt.impl_->value), prompt_summary, prepare_seconds,
            std::move(resolved_options), consumer_mode, std::move(observation), pending_deadline);
        return GenerationHandle(std::make_unique<GenerationHandle::Impl>(impl_, std::move(submission), resolved_sampling));
    });
}

void Engine::prefill_next_turn(PromptInput conversation) noexcept {
    if (impl_ == nullptr) { return; }
    impl_->with_model([&](auto& started) {
        if (started.generation) { started.generation->prefill_next_turn(std::move(conversation)); }
    });
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    const OutputConsumerMode consumer_mode =
        sink != nullptr ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate;
    return submit(std::move(prompt), std::move(options), consumer_mode, {})
        .wait(sink, cancellation);
}

const EngineOptions& Engine::options() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->options;
}

LoadSummary Engine::load_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->load;
}

ModelMetadata Engine::model_metadata() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->model_metadata;
}

MemorySummary Engine::memory_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->with_core([](const auto& core) { return core.memory_summary(); });
}

DeviceMemoryReading Engine::device_memory() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    std::lock_guard lock(impl_->vram_mutex);
    // The calling thread (an HTTP worker) reads the Engine's device.
    if (cudaSetDevice(impl_->options.device) != cudaSuccess) {
        (void)cudaGetLastError();
        return {};
    }
    if (impl_->vram_source == nullptr) {
        impl_->vram_source = open_vram_budget_source(impl_->options.device, impl_->options.vram_past_budget);
    }
    const VramSnapshot reading = impl_->vram_source->query();
    DeviceMemoryReading out;
    out.total_bytes = reading.device_total;
    out.free_bytes  = reading.device_free;
    if (reading.has_local_usage) { out.process_bytes = reading.local_usage; }
    if (reading.shared_system != 0) { out.process_pinned_bytes = reading.nonlocal_usage; }
    return out;
}

MediaCacheSummary Engine::media_cache_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->with_frontend([](const auto& frontend) { return frontend.media_cache_summary(); });
}

ChatTemplateRoleSupport Engine::chat_template_role_support() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->with_frontend([](const auto& frontend) { return frontend.chat_template_role_support(); });
}

VisionImageBudget Engine::vision_image_budget() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->with_frontend([](const auto& frontend) { return frontend.vision_image_budget(); });
}

RuntimeStats Engine::runtime_stats() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->with_core([](const auto& core) { return core.runtime_stats(); });
}

RequestMonitor Engine::request_monitor() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->with_model([](const auto& started) {
        // A scoring Engine holds no generation requests.
        return started.generation ? started.generation->request_monitor() : RequestMonitor{};
    });
}

bool Engine::is_available() const {
    if (impl_ == nullptr) { return false; }
    return impl_->with_core([](const auto& core) { return core.is_available(); });
}

bool Engine::has_failed() const {
    if (impl_ == nullptr) { return false; }
    return impl_->with_core([](const auto& core) { return core.has_failed(); });
}

void Engine::reset_memory_peaks() noexcept {
    if (impl_ == nullptr) { return; }
    impl_->with_model([](auto& started) {
        if (started.generation) { started.generation->reset_memory_peaks(); }
        if (started.scoring) { started.scoring->reset_memory_peaks(); }
    });
}

void Engine::reset_execution_maxima() noexcept {
    if (impl_ == nullptr) { return; }
    impl_->with_model([](auto& started) {
        if (started.generation) { started.generation->reset_execution_maxima(); }
    });
}

// The trace's phase marks are process-wide (route_trace.h): a benchmark runs one Engine at a time.
void Engine::mark_route_trace_phase(RouteTracePhase phase, std::uint32_t test) noexcept {
    using runtime::expert_offload::RouteTracePhase;
    static_assert(static_cast<std::uint32_t>(infernix::RouteTracePhase::Prime) == static_cast<std::uint32_t>(RouteTracePhase::Prime) &&
                  static_cast<std::uint32_t>(infernix::RouteTracePhase::Warmup) == static_cast<std::uint32_t>(RouteTracePhase::Warmup) &&
                  static_cast<std::uint32_t>(infernix::RouteTracePhase::Measured) == static_cast<std::uint32_t>(RouteTracePhase::Measured));
    runtime::expert_offload::mark_route_trace_phase(static_cast<RouteTracePhase>(phase), test);
}

void Engine::stop() noexcept {
    if (impl_ != nullptr) { impl_->stop(); }
}

} // namespace infernix
