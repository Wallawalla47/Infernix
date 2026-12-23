#pragma once

#include "core/weight.h"
#include "models/qwen4/execution/fast_path_flags.h"
#include "infernix/types/fast_path.h"
#include "infernix/types/options.h"

#include <cstddef>
#include <string>
#include <vector>

namespace infernix::models::qwen4 {

struct Config;

// The dense kernels an artifact's GDN q/k/v/z projection runs: one family per kernel set, so every
// GGUF block format (one exact A16 kernel family, design 19.3.25) is one configuration.
enum class DenseKernels : std::uint8_t { Bf16, Q8, Fp8Row, Nvfp4, Ggml, Mxfp8, Other };

[[nodiscard]] DenseKernels dense_kernels(QType qtype) noexcept;

// What a Qwen3.8-Flash-Next fast path is qualified by (docs/maintainer/model-quality.md section 6):
// the kernels it runs on (the dense family and whether the routed experts take 4-bit activations)
// and the KV format. Approval follows the kernels (6.1): every artifact of a configuration shares it.
// The model geometry, by its hidden width: Qwen3.8-Flash-Next's 2,560 and Qwen4-35B-A3B's 2,048. A geometry runs its
// own instances of the kernels, so it is a configuration of its own, qualified apart.
inline constexpr std::uint32_t kFlashNextHidden = 2560;
inline constexpr std::uint32_t kQwen4MoeHidden  = 2048;

struct FastPathConfiguration {
    DenseKernels dense   = DenseKernels::Bf16;
    // W4A4 banks (NVFP4 with activation scales), else 16-bit banks: the decode class's experts. Qwen4-35B-A3B's W4A4
    // prompt calls (MoeConfig::a4_prompts) keep 16-bit banks, so their configuration is the 16-bit one.
    bool a4_experts      = false;
    KvCacheStorage kv    = KvCacheStorage::Int8Group64;
    std::uint32_t hidden = kFlashNextHidden; // the model geometry, by its hidden width
    // Block-FP8 routed experts (the official FP8 imports), for applicability only: the registry's entries name no
    // expert format and match on the four fields above (same_kernels). A path that changes an expert format's
    // kernels gates on the format in fast_path_applies (expert-fp8-pair: block-FP8 banks; the expert-a4-residual
    // routes act on NVFP4 banks only where they run).
    bool fp8_experts     = false;

    bool operator==(const FastPathConfiguration&) const = default;
    // The registry's key: every field but fp8_experts.
    [[nodiscard]] bool same_kernels(const FastPathConfiguration& other) const noexcept {
        return dense == other.dense && a4_experts == other.a4_experts && kv == other.kv && hidden == other.hidden;
    }
};

// For example "Q8 dense, 4-bit expert activations, int8 KV".
[[nodiscard]] std::string describe(const FastPathConfiguration& configuration);

// From the model's configuration (the stored formats TextConfig records: a load plan's, before any weight is
// read, and the loaded Model's alike).
[[nodiscard]] FastPathConfiguration fast_path_configuration(const Config& config, const EngineOptions& options);

// Whether the path acts in this configuration under these options at all.
[[nodiscard]] bool fast_path_applies(FastPath path, const FastPathConfiguration& configuration,
                                     const EngineOptions& options);

// Whether the path passed the acceptance gate in this configuration (the registry, section 6.7).
[[nodiscard]] bool fast_path_qualified(FastPath path, const FastPathConfiguration& configuration);

// Whether screened-lm-head is qualified in some configuration with this KV format and model geometry (hidden width):
// elsewhere it is never selected unless asked for, so the loader need not bind the LM head's screen (which keeps the
// head from being packed and costs its VRAM: 143 MB on Qwen4-35B-A3B).
[[nodiscard]] bool screened_lm_head_qualified_with(KvCacheStorage kv, std::uint32_t hidden) noexcept;

struct FastPathSelection {
    FastPathConfiguration configuration;
    // In kFastPaths order.
    std::vector<FastPath> paths;
    // Rows may verify drafts (a drafter or n-gram copies) beside other lanes: a row then verifies in rounds of its own
    // and decodes plain in rounds of two or more rows (without adaptive-speculation or dflash2-pairs), so a path that
    // gives plain decode other bits than verification couples the request to the others.
    bool verifying_lanes = false;

    [[nodiscard]] bool selected(FastPath path) const noexcept;
    // The Forward's flags for the selected paths.
    [[nodiscard]] execution::ForwardFastPaths forward() const noexcept;
    // No request-coupling path (adaptive-speculation, dflash2-pairs, dflash2-rows, mtp-rows, free-cache-resume,
    // preemption, q8-sliced-k, expert-a4-residual and its forms, expert-fp8-pair, fp8-a8-pair, fp8-a8-pair-block32,
    // ggml-bf16-prefill, f16-accumulate-prefill, router-mma, screened-lm-head, prefill-groups; gdn-conv-fused with
    // verifying_lanes) is selected: a request's output depends only on the request, the artifact, the options and the
    // build.
    [[nodiscard]] bool request_invariant() const noexcept;
};

// The qualified paths that apply when options.fast_paths is set, plus every
// options.fast_path_candidates entry (qualification runs), which must apply (std::invalid_argument otherwise),
// less every options.fast_path_exclusions entry, which must be one of those qualified paths.
// `output_head_screen`: the LM head has its 2-bit screen, bound or fitted at load where the path runs
// (LoadPlan::head_screen_available).
[[nodiscard]] FastPathSelection select_fast_paths(const Config& config, bool output_head_screen,
                                                  const EngineOptions& options);

// --a8-activations (EngineOptions::a8_activations; LOSSY, opt-in, never a fast path; design §19.3.31): the
// 8-bit activation routes an artifact takes, by call width. A route stays only where it measured faster than
// the route it replaces; a8_activation_routes sets each on one line, which withdraws it.
struct A8Routes {
    // A GGUF import's dense projections (their count; 0 for other artifacts), which ggml_dense and
    // ggml_dense_prefill cover.
    std::size_t ggml_projections = 0;
    // Decode and verification calls: a GGUF import's dense projections in calls of 1-31 columns
    // (ops::LinearRoutes::GgmlA8), and the routed experts' calls of at most 128 columns with their CPU-served
    // misses: GGUF banks (ops::MoeGgmlBank::a8) and NVFP4 W4A16 banks (ops::offloaded_moe::NarrowA16::kA8,
    // design §16.2.3).
    bool ggml_dense    = false;
    bool ggml_experts  = false;
    bool nvfp4_experts = false;
    // Prefill calls: a GGUF import's dense projections in calls of 32 or more columns on the same codec
    // (ops::LinearRoutes::GgmlA8Wide, ahead of ggml-bf16-prefill's BF16 tiles); MXFP8 dense projections
    // (NVIDIA FP4-Local) on fp8-a8-pair-block32's route, two E4M3 terms per 32 activation values
    // (ops::LinearRoutes::Fp8A8PairBlock32, from 33 to 1,025 columns by problem), in place of
    // f16-accumulate-prefill's FP16 route; and the routed experts' calls of more than 128 columns on the same
    // codec (ops::offloaded_moe::WideA16::kA8, which needs their 8-bit narrow route), in place of
    // expert-a4-residual's A4 terms, ggml-bf16-prefill's BF16 tiles or the exact route.
    bool ggml_dense_prefill = false;
    bool mxfp8_dense        = false;
    bool experts_prefill    = false;
    // Prefill calls: Qwen4-35B-A3B's wide Q8 dense projections with one int8 code per value
    // (ops::LinearRoutes::Q8Int8, ahead of q8-dual-int8's two).
    bool q8_dense_prefill   = false;
    // Prefill calls: Qwen4-35B-A3B's NVFP4 W4A16 experts on expert-a4-residual's two A4 terms per activation (the
    // 8-bit class; ops::offloaded_moe::WideA16::kA4Residual), where no expert-a4-residual path already gives them
    // terms: both artifacts' defaults run them on 16-bit activations (BF16 tensor cores).
    bool a4r_experts_prefill = false;
    // Prompt calls: Qwen4-35B-A3B FP8's block-FP8 experts, their jobs of more than eight columns on MXFP8 tensor-core
    // tiles, one E4M3 code per activation under a power of two per 32 (ops::offloaded_moe::WideA16::kA8; their narrow
    // jobs and CPU-served misses stay exact), in place of expert-fp8-pair's two terms or the exact limb tiles.
    bool fp8_experts_wide = false;
    // Prefill calls: Qwen4-35B-A3B's Q8 hyper-connection mixers (Dense8), the down GEMM's operand one int8 code per 32
    // normalized values on int8 tensor cores (ops::hyper_connection_mix under ops::LinearRoutes::Q8Int8), ahead of the
    // default route's BF16 operand.
    bool hc_prefill = false;
    // Decode and verification calls: Qwen4-35B-A3B Dense8's BF16 QSA parents [9,856, 2,048] read through their Q8
    // copies (execution::Parameters' parent_q8 copies, which its prompt calls read too), on 16-bit activations: an
    // 8-bit weight route, not an 8-bit activation route, so neither any() nor decode_routes() counts it (the
    // shared expert keeps its early fork).
    bool qsa_parent_q8 = false;
    // NVIDIA's W4A4 banks (MoeConfig::a4_native) run as 16-bit banks under the option: nvfp4_experts and
    // experts_prefill in prompt calls alone, their decode and verification calls on the exact 16-bit route (owner,
    // 2026-12-05; ForwardFastPaths::a8_experts_prompts_only).
    bool nvfp4_prompts_only = false;

    [[nodiscard]] bool any() const noexcept {
        return ggml_dense || ggml_experts || nvfp4_experts || ggml_dense_prefill || mxfp8_dense || experts_prefill ||
               q8_dense_prefill || a4r_experts_prefill || fp8_experts_wide || hc_prefill;
    }
    // A route in decode and verification calls (else the option changes prompt calls alone).
    [[nodiscard]] bool decode_routes() const noexcept {
        return ggml_dense || ggml_experts || (nvfp4_experts && !nvfp4_prompts_only);
    }
    // Adds the routes to the Forward's flags.
    void apply(execution::ForwardFastPaths& fast) const noexcept;
    // What takes 8-bit activations in decode and in prefill (the startup line).
    [[nodiscard]] std::string describe() const;
};

// The routes of a configuration whose routed experts' gate/up plane is `expert_format`, with `ggml_projections`
// GGUF dense projections; `expert_a4_narrow`: expert-a4-residual-decode is selected (its two A4 terms keep the
// W4A16 experts' narrow calls); `a4_native`: the banks are W4A4 by their checkpoint (MoeConfig::a4_native), whose 8-bit
// route is a prompt route. (--a16-activations, which keeps Qwen4-35B-A3B's experts on 16-bit activations in both call
// classes, refuses --a8-activations.)
[[nodiscard]] A8Routes a8_activation_routes(const FastPathConfiguration& configuration, QType expert_format,
                                            std::size_t ggml_projections, bool expert_a4_narrow,
                                            bool a4_native = false) noexcept;
// The same for a model's configuration (its stored formats) beside its selected fast paths.
[[nodiscard]] A8Routes a8_activation_routes(const Config& config, const FastPathSelection& fast);
// The 8-bit dense prompt routes --expert-a4-activations takes on its own (without --a8-activations) where its prompt
// calls run W4A4 (MoeConfig::a4_prompts: Qwen4-35B-A3B): Dense8's wide Q8 dense projections (q8_dense_prefill) and Q8
// hyper-connection mixers (hc_prefill), so the 4-bit option's prompts are never more precise, nor slower, than the
// 8-bit option's. None elsewhere.
[[nodiscard]] A8Routes a4_prompt_dense_routes(const Config& config, const FastPathConfiguration& configuration) noexcept;

// Whether the artifact's default route takes --a8-activations' routes: Qwen4-35B-A3B's Dense8 (Q8 dense projections,
// NVFP4 W4A16 experts; owner, 2026-12-12: prompts +23-28 % for a KL from Qwen's FP8 model still below SGLang's,
// plain decode level, drafted decode level but on prose prompts, whose acceptance fell). Every other artifact keeps
// them opt-in.
[[nodiscard]] bool a8_activations_by_default(const Config& config) noexcept;
// The options a start runs with: options.a8_activations set where a8_activations_by_default (read from the stored
// formats: a load plan's config) and no option sets the activations otherwise: --a16-activations (the 16-bit class),
// --expert-a4-activations, and the reproducible, lossless and reference routes. True where it turned them on.
bool resolve_a8_activations(const Config& config, EngineOptions& options) noexcept;

} // namespace infernix::models::qwen4
