#include "infernix/engine.h"

#include "core/device.h"
#include "core/host_memory.h"
#include "core/nvtx.h"
#include "core/io_priority.h"
#include "core/power_throttling.h"
#include "core/startup.h"
#include "core/temporary_switches.h"
#include "core/vram_budget.h"
#include "infernix/ops/kernel_images.h"
#include "infernix/ops/lossless_ops.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "runtime/contract/sampling.h"
#include "runtime/contract/request.h"
#include "runtime/engine/causal_score_core.h"
#include "runtime/engine/constraint_validation.h"
#include "runtime/engine/engine_core.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/context_cache/hybrid_resource_manager.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/muse_glimmer_instance.h"
#include "runtime/engine/inkling2_instance.h"
#include "runtime/engine/mistral5_instance.h"
#include "runtime/engine/model_shelf.h"
#include "runtime/engine/stop_request.h"
#include "runtime/engine/qwen4_instance.h"
#include "runtime/expert_offload/engine_activity.h"
#include "runtime/expert_offload/host_slot_pool.h"
#include "runtime/expert_offload/route_trace.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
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
                                 "." + std::to_string(device.props.minor));
    }
    const std::size_t stack = options.lossless ? kLosslessStackBytes : kStackBytes;
    device.bind_to_current_thread();
    if (const cudaError_t err = cudaDeviceSetLimit(cudaLimitStackSize, stack); err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaDeviceSetLimit(cudaLimitStackSize) failed: ") + cudaGetErrorString(err));
    }
    phase.complete();
    return device;
}

// Options are checked before the artifact is opened; defaults that depend on the model (the hybrid
// prefix cache's, --spec auto's drafter) need the artifact's architecture and drafters, read once
// here. An unreadable artifact is reported by the (Qwen3.5) model construction, after option
// validation, or here when --spec auto (the CLI's and server's default) needs its drafters.
EngineOptions normalize_options(EngineOptions engine_options, models::Architecture& architecture) {
    bool offloaded_experts = false;
    std::optional<models::qwen3_5::BundledDrafters> drafters;
    runtime::ArtifactHeads heads;
    std::vector<std::filesystem::path> dflash2_companions;
    bool dspine2_draft_model = false;
    std::exception_ptr unreadable;
    bool muse = false, muse_drafter = false;
    bool inkling2 = false, inkling2_drafter = false, inkling2_ranking = false, mistral5 = false;
    bool mistral5_q2_draft = false, mistral5_indexed = false;
    std::vector<std::filesystem::path> inkling2_companions;
    try {
        const artifact::Reader reader(engine_options.artifact_path);
        const auto text = reader.directory().components.find("text");
        if (text != reader.directory().components.end()) {
            const auto& config = text->second.config;
            mistral5 = config.value("model_type", "") == "mistral_large5" &&
                       config.value("architectures", nlohmann::json{}) ==
                           nlohmann::json::array({"MistralLarge5ForCausalLM"});
        }
        if (mistral5 && engine_options.purpose == EnginePurpose::Generation &&
            (engine_options.speculative.backend_auto || engine_options.speculative.backend != SpeculativeBackend::None)) {
            mistral5_q2_draft = models::mistral5::has_q2_draft(reader);
            const auto& proposal = text->second.proposal;
            mistral5_indexed = proposal && proposal->indexed && proposal->rows == 131072;
        }
        muse             = runtime::artifact_is_muse_glimmer(reader);
        muse_drafter     = runtime::artifact_has_muse_glimmer_drafter(reader);
        inkling2         = runtime::artifact_is_inkling2(reader);
        inkling2_drafter = inkling2 && runtime::artifact_has_inkling2_drafter(reader);
        inkling2_ranking = inkling2 && reader.directory().bindings.contains("proposal/token_rank");
        const SpeculativeOptions& speculative = engine_options.speculative;
        if (inkling2 && speculative.backend_auto && speculative.draft_model.empty() && !engine_options.lossless &&
            engine_options.purpose == EnginePurpose::Generation) {
            inkling2_companions = runtime::inkling2_dflash2_companions_beside(engine_options.artifact_path, reader.directory());
        }
    } catch (const std::exception&) {}
    if (engine_options.kv_cache_auto && !muse) { // Muse Glimmer's normalization picks its own
        if (engine_options.reference && mistral5) { engine_options.kv_cache = KvCacheStorage::Fp8Blocked; }
        engine_options.kv_cache_auto = false;
    }
    if (mistral5) {
        architecture = models::Architecture::Mistral5;
        return runtime::normalize_mistral5_options(std::move(engine_options), mistral5_q2_draft, mistral5_indexed);
    }
    if (engine_options.mistral5_reference_experts) {
        throw std::invalid_argument("--reference-experts requires Mistral 5");
    }
    if (engine_options.mistral5_weights == Mistral5Weights::Automatic) {
        engine_options.mistral5_weights = Mistral5Weights::Default;
    }
    if (engine_options.mistral5_weights != Mistral5Weights::Default) {
        throw std::invalid_argument("--weights served and exact require Mistral 5");
    }
    if (muse) {
        architecture = models::Architecture::MuseGlimmer;
        return runtime::normalize_muse_glimmer_options(std::move(engine_options), muse_drafter);
    }
    if (inkling2) { // its own options (runtime/engine/inkling2_instance.h); none of the Qwen families' defaults apply
        architecture = models::Architecture::Inkling2Loop;
        return runtime::normalize_inkling2_options(std::move(engine_options), inkling2_drafter, inkling2_companions,
                                                   inkling2_ranking);
    }
    try {
        const artifact::Reader reader(engine_options.artifact_path);
        if (runtime::artifact_is_qwen4(reader)) {
            architecture = models::Architecture::Qwen4;
            const SpeculativeOptions& speculative = engine_options.speculative;
            if (speculative.backend_auto && speculative.draft_model.empty() && !engine_options.lossless &&
                engine_options.purpose == EnginePurpose::Generation) {
                dflash2_companions = runtime::dflash2_companions_beside(engine_options.artifact_path,
                                                                        reader.directory());
            }
            // --spec auto with --draft-model: a DSpine2 drafter artifact (one dspine2 component) or a DFlash2 one.
            if (speculative.backend_auto && !speculative.draft_model.empty()) {
                try {
                    dspine2_draft_model =
                        artifact::Reader(speculative.draft_model).directory().components.contains("dspine2");
                } catch (const std::exception&) {} // the load reports an unreadable drafter
            }
        } else {
            offloaded_experts = runtime::artifact_offloads_experts(reader);
        }
        drafters = runtime::artifact_drafters(reader);
        heads    = runtime::artifact_heads(reader);
    } catch (const std::exception&) {
        unreadable = std::current_exception();
    }
    runtime::validate_engine_options(engine_options, architecture, offloaded_experts);
    if (drafters) {
        runtime::resolve_auto_speculative_backend(engine_options, architecture, offloaded_experts, *drafters,
                                                  dflash2_companions, dspine2_draft_model);
    } else if (engine_options.speculative.backend_auto &&
               engine_options.purpose == EnginePurpose::Generation && unreadable) {
        std::rethrow_exception(unreadable);
    }
    return runtime::normalize_engine_options(std::move(engine_options), architecture, offloaded_experts, heads);
}

runtime::ResolvedRequestOptions resolve_request_options(const ModelSamplingDefaults& defaults,
                                                        SamplingMode mode, RequestOptions options, bool muse_sampling) {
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
        runtime::resolve_sampling(defaults, mode, options.execution.sampling, options.constraint.has_value(),
                                  muse_sampling ? runtime::kMuseGlimmerTopKLimit : runtime::kTopKLimit);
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

} // namespace

class PreparedPrompt::Impl {
public:
    // The prompt of the Engine's model family: Qwen3.5's frontend (Qwen3.5 and Qwen3.8-Flash-Next) or Inkling 2's.
    using Value = std::variant<models::qwen3_5::PreparedPrompt, models::inkling2::PreparedPrompt,
                               models::mistral5::PreparedPrompt, models::muse_glimmer::PreparedPrompt>;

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
    std::vector<PromptMediaItem> items;
    if (impl_ == nullptr) { return items; }
    if (const auto* qwen = std::get_if<models::qwen3_5::PreparedPrompt>(&impl_->value); qwen != nullptr && *qwen) {
        // An item's identity: the leading bytes of its encoded bytes' SHA-256.
        for (const models::qwen3_5::VisionItem& item : models::qwen3_5::PreparedPromptAccess::view(*qwen).vision_items) {
            if (item.token_spans.empty()) { continue; }
            std::uint64_t content = 0;
            std::memcpy(&content, item.content_digest.data(), sizeof(content));
            items.push_back({.first_token = static_cast<std::uint32_t>(item.token_spans.front().begin), .content = content});
        }
    } else if (const auto* inkling = std::get_if<models::inkling2::PreparedPrompt>(&impl_->value);
               inkling != nullptr && *inkling) {
        // An image's identity: the prefix-cache key of the images from the first through it.
        const models::inkling2::PreparedPromptData& data = inkling->data();
        for (std::size_t i = 0; i < data.images.size(); ++i) {
            items.push_back({.first_token = data.images[i].first_token,
                             .content     = i < data.image_prefix_keys.size() ? data.image_prefix_keys[i] : 0});
        }
    } else if (const auto* nano = std::get_if<models::mistral5::PreparedPrompt>(&impl_->value); nano && *nano) {
        for (const auto& item : nano->data().images) {
            items.push_back({.first_token = item.first_token, .content = item.cumulative_key});
        }
    }
    return items;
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

} // namespace

class Engine::Impl {
public:
    using GenerationCore = runtime::EngineCore<runtime::ModelInstance>;
    using ScoringCore    = runtime::CausalScoreCore<runtime::ModelInstance>;
    // Qwen3.8-Flash-Next: the common cores over its own Program.
    using Qwen4Core        = runtime::EngineCore<runtime::Qwen4Instance>;
    using Qwen4ScoringCore = runtime::CausalScoreCore<runtime::Qwen4Instance>;
    // Inkling 2: the common cores over its own frontend and Program.
    using Inkling2Core        = runtime::EngineCore<runtime::Inkling2Instance>;
    using Inkling2ScoringCore = runtime::CausalScoreCore<runtime::Inkling2Instance>;
    using Mistral5ScoringCore    = runtime::CausalScoreCore<runtime::Mistral5Instance>;
    using Mistral5Core           = runtime::EngineCore<runtime::Mistral5Instance>;
    using MuseGlimmerCore        = runtime::EngineCore<runtime::MuseGlimmerInstance>;
    using MuseGlimmerScoringCore = runtime::CausalScoreCore<runtime::MuseGlimmerInstance>;
    using Core = std::variant<std::monostate, std::unique_ptr<GenerationCore>, std::unique_ptr<ScoringCore>,
                              std::unique_ptr<Qwen4Core>, std::unique_ptr<Qwen4ScoringCore>,
                              std::unique_ptr<Inkling2Core>, std::unique_ptr<Inkling2ScoringCore>,
                              std::unique_ptr<Mistral5ScoringCore>, std::unique_ptr<Mistral5Core>,
                              std::unique_ptr<MuseGlimmerCore>, std::unique_ptr<MuseGlimmerScoringCore>>;
    template <class CoreState>
    static constexpr bool kScoring = std::is_same_v<CoreState, std::unique_ptr<ScoringCore>> ||
                                     std::is_same_v<CoreState, std::unique_ptr<Qwen4ScoringCore>> ||
                                     std::is_same_v<CoreState, std::unique_ptr<Inkling2ScoringCore>> ||
                                     std::is_same_v<CoreState, std::unique_ptr<Mistral5ScoringCore>> ||
                                     std::is_same_v<CoreState, std::unique_ptr<MuseGlimmerScoringCore>>;

    const std::uint64_t identity = g_engine_identities.fetch_add(1, std::memory_order_relaxed) + 1;

    // A prompt this Engine prepared; another Engine's, even of the same family, is refused before it is used.
    void check_origin(const PreparedPrompt::Impl& prompt) const {
        if (prompt.origin != identity) { throw std::invalid_argument("PreparedPrompt was prepared by another Engine"); }
    }

    // The core's prepared prompt, taken from the facade's variant.
    template <class CoreState>
    static auto take_prompt(PreparedPrompt::Impl::Value& value) {
        using Prompt = typename CoreState::element_type::PreparedPrompt;
        if (!std::holds_alternative<Prompt>(value)) {
            throw std::logic_error("PreparedPrompt of another model family passed its origin check");
        }
        return std::move(std::get<Prompt>(value));
    }

    explicit Impl(EngineOptions engine_options,
                  std::shared_ptr<runtime::expert_offload::HostSlotPool> slot_pool = nullptr,
                  const std::shared_ptr<runtime::ModelShelf>& shelf                = nullptr)
        : options(normalize(std::move(engine_options))),
          device(initialize_device(options)), noise_claim(options) {
        nvtx::ScopedRange load_range(nvtx::Name::EngineLoad, nvtx::Category::Runtime);
        // The host's idle page-locked expert chunks serve a Qwen4 start only: another family's start (whose model the
        // shelf drops from a Qwen4 switch too) would hold them idle beside its own RAM plan (RX-1396).
        if (slot_pool && architecture != models::Architecture::Qwen4) { slot_pool->release_idle(); }
        if (architecture == models::Architecture::Mistral5) {
            auto constructed = runtime::construct_mistral5(options, device, nullptr, shelf);
            mistral = std::move(constructed.instance);
            load = std::move(constructed.load);
            load.temporary_switches = temporary_switches::describe(temporary_switches::Scope::Mistral5);
            model_metadata = std::move(constructed.metadata);
            load.cuda_sync_mode = device.sync_mode();
            sampling_defaults = mistral->frontend.sampling_defaults();
            StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
            if (options.purpose == EnginePurpose::CausalScoring) {
                core = std::make_unique<Mistral5ScoringCore>(*mistral, device);
            } else {
                core = std::make_unique<Mistral5Core>(*mistral, device, options);
            }
            finalize_phase.complete();
            return;
        }
        if (architecture == models::Architecture::MuseGlimmer) {
            // Muse is resident but not yet a kept-weight ModelShelf kind.
            if (shelf) { shelf->release(); }
            auto constructed  = runtime::construct_muse_glimmer(options, device);
            options           = std::move(constructed.options);
            muse              = std::move(constructed.instance);
            load              = std::move(constructed.load);
            model_metadata    = std::move(constructed.model_metadata);
            sampling_defaults = muse->frontend.sampling_defaults();
            StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
            if (options.purpose == EnginePurpose::CausalScoring) {
                core = std::make_unique<MuseGlimmerScoringCore>(*muse, device);
            } else {
                core = std::make_unique<MuseGlimmerCore>(*muse, device, options);
            }
            finalize_phase.complete();
            return;
        }
        if (architecture == models::Architecture::Inkling2Loop) {
            auto constructed    = runtime::construct_inkling2(options, device, nullptr, shelf);
            options             = std::move(constructed.options);
            inkling             = std::move(constructed.instance);
            load                = std::move(constructed.load);
            model_metadata      = std::move(constructed.model_metadata);
            load.cuda_sync_mode = device.sync_mode();
            load.temporary_switches = temporary_switches::describe(temporary_switches::Scope::Inkling2);
            sampling_defaults   = inkling->frontend.sampling_defaults();
            StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
            if (options.purpose == EnginePurpose::CausalScoring) {
                core = std::make_unique<Inkling2ScoringCore>(*inkling, device);
            } else {
                core = std::make_unique<Inkling2Core>(*inkling, device, options);
            }
            finalize_phase.complete();
            return;
        }
        if (architecture == models::Architecture::Qwen4) {
            auto constructed = [&] {
                try {
                    return runtime::construct_qwen4(options, device, nullptr, slot_pool, shelf);
                } catch (const runtime::ResidentExpertsRefused& resident) {
                    // The card's size chose resident experts, but what other programs hold now leaves too little
                    // room: the offloaded route, which needs less VRAM, is tried before refusing (RX-1076).
                    runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                                                "the routed experts do not fit in VRAM beside what other programs "
                                                "hold now (%s): starting with them offloaded",
                                                resident.what());
                    try {
                        return runtime::construct_qwen4(options, device, nullptr, slot_pool, shelf, false);
                    } catch (const std::exception& offloaded) {
                        throw std::runtime_error(std::string(resident.what()) + "; with the experts offloaded: " +
                                                 offloaded.what());
                    }
                }
            }();
            options           = std::move(constructed.options);
            qwen4             = std::move(constructed.instance);
            load              = std::move(constructed.load);
            model_metadata    = std::move(constructed.model_metadata);
            load.cuda_sync_mode = device.sync_mode();
            load.temporary_switches = temporary_switches::describe(temporary_switches::Scope::Qwen4);
            sampling_defaults = qwen4->frontend.sampling_defaults();
            StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
            if (options.purpose == EnginePurpose::CausalScoring) {
                core = std::make_unique<Qwen4ScoringCore>(*qwen4, device);
            } else {
                core = std::make_unique<Qwen4Core>(*qwen4, device, options);
            }
            finalize_phase.complete();
            return;
        }
        const bool tree_auto_requested = options.speculative.draft_tree_auto;
        auto constructed               = runtime::construct_model(options, device, nullptr, shelf);
        active                         = std::move(constructed.instance);
        load                           = std::move(constructed.load);
        model_metadata                 = std::move(constructed.model_metadata);
        load.cuda_sync_mode            = device.sync_mode();
        load.temporary_switches        = temporary_switches::describe(temporary_switches::Scope::Qwen3_5);
        if (tree_auto_requested && !options.speculative.draft_tree_auto) {
            runtime::publish_diagnostic(
                options.diagnostic_observer, DiagnosticLevel::Warning,
                "automatic tree verification does not run here (an artifact whose GDN input "
                "projections are not single FP8, NVFP4 or Q8 parents, fixed speculation, MTP without "
                "sampled-mtp-drafts or beside adaptive-mtp's draft lengths, or --draft-tokens "
                "auto's adaptive-dflash widths, which verify chains faster); rounds verify chains");
        }
        sampling_defaults = active->frontend.sampling_defaults();
        StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
        if (options.purpose == EnginePurpose::CausalScoring) {
            core = std::make_unique<ScoringCore>(*active, device);
        } else {
            core = std::make_unique<GenerationCore>(*active, device, options);
        }
        finalize_phase.complete();
    }

    EngineOptions normalize(EngineOptions engine_options) {
        return normalize_options(std::move(engine_options), architecture);
    }

    ~Impl() noexcept {
        // The thread that drops the last reference (a GenerationHandle's, maybe) gets its own device back once every
        // member is destroyed (restore_caller is the first member, so the last destroyed).
        restore_caller.capture();
        device.bind_to_current_thread_noexcept();
        const bool persists = persists_prefix_cache();
        stop(); // the worker announces the prefix cache save as it begins
        // Joins the generation core's orderly stop, which saves the Host tier before dropping it.
        core.emplace<std::monostate>();
        try {
            device.synchronize();
        } catch (...) {}
        if (persists) { report_prefix_cache_save(); }
    }

    void stop() noexcept {
        running.end(); // a stopping Engine no longer shares the machine with a calibration (RX-1292)
        (void)runtime::begin_stop(stop_requested, [this] {
            std::visit(
                [](auto& state) {
                    using CoreState = std::remove_cvref_t<decltype(state)>;
                    if constexpr (!std::is_same_v<CoreState, std::monostate>) { state->stop(); }
                },
                core);
        });
    }

    [[nodiscard]] bool persists_prefix_cache() const noexcept {
        return (std::holds_alternative<std::unique_ptr<GenerationCore>>(core) ||
                std::holds_alternative<std::unique_ptr<Qwen4Core>>(core) ||
                std::holds_alternative<std::unique_ptr<Mistral5Core>>(core) ||
                std::holds_alternative<std::unique_ptr<Inkling2Core>>(core)) &&
               options.context_cache.enabled &&
               !options.context_cache.hybrid.persistent_file.empty();
    }

    void report_prefix_cache_save() const noexcept {
        try {
            if (mistral) {
                report_prefix_cache_save(mistral->program->prefix_shutdown_save());
            } else if (inkling) {
                report_prefix_cache_save(inkling->program->prefix_shutdown_save());
            } else if (qwen4) {
                report_prefix_cache_save(qwen4->program->prefix_shutdown_save());
            } else {
                report_prefix_cache_save(active->program->hybrid_shutdown_save());
            }
        } catch (const std::exception& error) {
            runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                                        "prefix cache not saved: %s", error.what());
        } catch (...) {}
    }

    // Either model's shutdown-save result (the same fields).
    template <class Result>
    void report_prefix_cache_save(const std::optional<Result>& result) const {
        if (!result) {
            runtime::publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Warning,
                                        "prefix cache not saved: the Engine did not stop cleanly");
            return;
        }
        const Result& saved = *result;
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

    // Calls `f` with the model family's frontend (Qwen3.5's for Qwen3.5 and Qwen3.8-Flash-Next, Inkling 2's).
    template <class F>
    decltype(auto) with_frontend(F&& f) const {
        if (mistral != nullptr) { return std::forward<F>(f)(mistral->frontend); }
        if (muse != nullptr) { return std::forward<F>(f)(muse->frontend); }
        if (inkling != nullptr) { return std::forward<F>(f)(inkling->frontend); }
        return std::forward<F>(f)(qwen4 != nullptr ? qwen4->frontend : active->frontend);
    }

    [[nodiscard]] std::uint32_t capacity() const {
        if (mistral != nullptr) { return options.max_context; }
        if (muse != nullptr) { return muse->capacity; }
        if (inkling != nullptr) { return inkling->capacity; }
        return qwen4 != nullptr ? qwen4->capacity : active->capacity;
    }

    CallerDevice restore_caller; // first: destroyed after everything else (~Impl)
    models::Architecture architecture = models::Architecture::Qwen3_5; // set by normalize
    EngineOptions options;
    DeviceContext device;
    // Before the instances and the core, so it is released after their last kernel.
    LosslessNoiseClaim noise_claim;
    std::unique_ptr<runtime::ModelInstance> active;
    std::unique_ptr<runtime::Qwen4Instance> qwen4;
    std::unique_ptr<runtime::Inkling2Instance> inkling;
    std::unique_ptr<runtime::Mistral5Instance> mistral;
    std::unique_ptr<runtime::MuseGlimmerInstance> muse;
    LoadSummary load;
    ModelMetadata model_metadata;
    ModelSamplingDefaults sampling_defaults;
    Core core;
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

EnginePlan Engine::plan(EngineOptions engine_options) {
    // Destroyed last, after the plan's device context: the caller's device is its own again, whether the plan
    // succeeds or throws.
    const CallerDevice caller;
    models::Architecture architecture = models::Architecture::Qwen3_5;
    EngineOptions options             = normalize_options(std::move(engine_options), architecture);
    // A start beside a held lossless noise setting of another kind is refused: so is its plan (RX-1098).
    LosslessNoiseClaim::check(options);
    // The start's CUDA context and stack reserve come first there too, so the free memory the plan
    // reads is the free memory a start would read.
    DeviceContext device = initialize_device(options);
    EnginePlan plan;
    if (architecture == models::Architecture::MuseGlimmer) {
        (void)runtime::construct_muse_glimmer(options, device, &plan);
    } else if (architecture == models::Architecture::Mistral5) {
        (void)runtime::construct_mistral5(options, device, &plan);
    } else if (architecture == models::Architecture::Inkling2Loop) {
        (void)runtime::construct_inkling2(options, device, &plan);
    } else if (architecture == models::Architecture::Qwen4) {
        (void)runtime::construct_qwen4(options, device, &plan);
    } else {
        (void)runtime::construct_model(options, device, &plan);
    }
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
        !std::ranges::is_sorted(options.logits_positions, std::ranges::less_equal{}) ||
        (!options.logits_positions.empty() && options.logits_positions.back() >= positions)) {
        throw std::invalid_argument("score_tokens logits_positions must be strictly ascending scored positions, at "
                                    "most kMaximumScoreLogitPositions");
    }
    if (options.prompt_hidden_states && impl_->options.lossless) {
        throw std::invalid_argument("score_tokens prompt_hidden_states is not offered on the lossless route");
    }
    // The owning Program finds the last user message's end in its own encoding; Inkling 2 has no such readout.
    if (options.hidden_states_at_last_user_end &&
        !std::holds_alternative<std::unique_ptr<Impl::Mistral5ScoringCore>>(impl_->core) &&
        !std::holds_alternative<std::unique_ptr<Impl::Qwen4ScoringCore>>(impl_->core) &&
        !std::holds_alternative<std::unique_ptr<Impl::ScoringCore>>(impl_->core) &&
        !std::holds_alternative<std::unique_ptr<Impl::MuseGlimmerScoringCore>>(impl_->core)) {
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
        // Inkling 2 and Nano select winners directly. Qwen's
        // scoring computes the first rank and discards its scores.
        if (!std::holds_alternative<std::unique_ptr<Impl::Inkling2ScoringCore>>(impl_->core) &&
            !std::holds_alternative<std::unique_ptr<Impl::Mistral5ScoringCore>>(impl_->core)) {
            options.argmax_only = false;
            options.top_k       = 1;
            argmax_by_top_k     = true;
        }
    }
    const std::size_t logit_rows       = options.logits_positions.size();
    const std::size_t top_values       = positions * options.top_k;
    const std::size_t candidate_values = options.candidates.size();
    PreparedPrompt prompt              = prepare_tokens(std::move(tokens), false);
    ScoreResult result                 = std::visit(
        [&](auto& core) -> ScoreResult {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (Impl::kScoring<CoreState>) {
                return core->score(Impl::take_prompt<CoreState>(prompt.impl_->value), first_target,
                                   std::move(options));
            } else {
                throw std::logic_error("Engine scoring core is unavailable");
            }
        },
        impl_->core);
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
        impl_->sampling_defaults, prompt.impl_->sampling_mode, std::move(options),
        impl_->architecture == models::Architecture::MuseGlimmer);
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

    return std::visit(
        [&](auto& core) -> GenerationHandle {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (Impl::kScoring<CoreState>) {
                throw std::logic_error("Engine generation core is unavailable");
            } else {
                auto submission =
                    core->submit(Impl::take_prompt<CoreState>(prompt.impl_->value), prompt_summary, prepare_seconds,
                                 std::move(resolved_options), consumer_mode, std::move(observation),
                                 pending_deadline);
                return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
                    impl_, std::move(submission), resolved_sampling));
            }
        },
        impl_->core);
}

void Engine::prefill_next_turn(PromptInput conversation) noexcept {
    if (impl_ == nullptr) { return; }
    std::visit(
        [&](auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (!std::is_same_v<CoreState, std::monostate> && !Impl::kScoring<CoreState>) {
                if (core != nullptr) { core->prefill_next_turn(std::move(conversation)); }
            }
        },
        impl_->core);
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
    return std::visit(
        [](const auto& core) -> MemorySummary {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else {
                return core->memory_summary();
            }
        },
        impl_->core);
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
    return std::visit(
        [](const auto& core) -> RuntimeStats {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else {
                return core->runtime_stats();
            }
        },
        impl_->core);
}

RequestMonitor Engine::request_monitor() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> RequestMonitor {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (requires { core->request_monitor(); }) {
                return core->request_monitor();
            } else {
                return {}; // a scoring Engine holds no generation requests
            }
        },
        impl_->core);
}

bool Engine::is_available() const {
    if (impl_ == nullptr) { return false; }
    return std::visit(
        [](const auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                return false;
            } else {
                return core != nullptr && core->is_available();
            }
        },
        impl_->core);
}

bool Engine::has_failed() const {
    if (impl_ == nullptr) { return false; }
    return std::visit(
        [](const auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                return false;
            } else if constexpr (requires { core->has_failed(); }) {
                return core != nullptr && core->has_failed();
            } else {
                return false; // a causal scoring core fails its call instead
            }
        },
        impl_->core);
}

void Engine::reset_memory_peaks() noexcept {
    if (impl_ == nullptr) { return; }
    std::visit(
        [](auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (!std::is_same_v<CoreState, std::monostate>) {
                core->reset_memory_peaks();
            }
        },
        impl_->core);
}

void Engine::reset_execution_maxima() noexcept {
    if (impl_ == nullptr) { return; }
    std::visit(
        [](auto& core) {
            if constexpr (requires { core->reset_execution_maxima(); }) {
                core->reset_execution_maxima();
            }
        },
        impl_->core);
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
