#include "models/qwen4/execution/forward.h"

#include "core/gpu_steps.h"
#include "core/host_memory.h"
#include "core/kv_window_rows.h"
#include "core/layout.h"
#include "infernix/ops/causal_conv1d_silu.h"
#include "infernix/ops/direction_cut.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/gated_delta_net.h"
#include "infernix/ops/gated_rmsnorm.h"
#include "infernix/ops/gdn_gating.h"
#include "infernix/ops/ggml_encode.h"
#include "infernix/ops/ggml_linear.h"
#include "infernix/ops/ggml_rows.h"
#include "infernix/ops/gdn_input_proj.h"
#include "infernix/ops/hyper_connection.h"
#include "infernix/ops/kv_cache_append.h"
#include "infernix/ops/l2_prefetch.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/linear_swiglu.h"
#include "infernix/ops/lora_term_add.h"
#include "infernix/ops/ple.h"
#include "infernix/ops/dspine2.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix/ops/q8_encode.h"
#include "infernix/ops/argmax.h"
#include "infernix/ops/top_logprobs.h"
#include "ops/offloaded_sparse_moe/cpu/miss_request.h"
#include "infernix/ops/cast.h"
#include "infernix/ops/resident_moe.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/rope.h"
#include "infernix/ops/rows.h"
#include "infernix/ops/scatter.h"
#include "infernix/ops/screened_head.h"
#include "infernix/ops/sigmoid_mul.h"
#include "infernix/ops/silu_mul.h"
#include "infernix/ops/speculative_round.h"
#include "runtime/contract/execution.h"

#include <algorithm>
#include <array>
#include <optional>
#include <tuple>
#include <vector>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace infernix::models::qwen4::execution {

std::uint64_t row_gate_timeout_ns() noexcept {
    static const std::uint64_t limit = gpu_under_wddm() ? 500ULL * 1000 * 1000 : kPinnedGateTimeoutNs;
    return limit;
}

namespace {

std::int32_t dim(std::uint64_t v) { return static_cast<std::int32_t>(v); }

// Submits the launches queued on the stream (WDDM batches them), unless the stream is being captured (a query there
// would end the capture).
void flush_eager(DeviceContext& device) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(device.stream, &capture));
    if (capture == cudaStreamCaptureStatusNone) { device.flush(); }
}

// The widest decode or verification call whose columns must keep one arithmetic at every width: eight rows of a decode
// round or a row's eight verified columns, two rows of up to eight in a pair round.
constexpr std::int32_t kInvariantCallColumns = 16;

// The screened heads' selection: the rows within 5 logits of a column's best screen score, at most 64,
// rescored exactly (Basalt's screened draft head: the exact head's pick in 99.93 % of 1,500 real inputs).
constexpr ops::ScreenedHeadPolicy kScreenedHeadPolicy{.margin = 5.0F, .rescored = 64};
// A sampled round's, and one with a presence penalty: a draw reads a column's twenty best rows at most (SamplingConfig::top_k), so
// the hundred and twenty-eight best by the screen are rescored, whatever lies within the margin at least thirty-two.
constexpr ops::ScreenedHeadPolicy kDrawnHeadPolicy{.margin = 20.0F, .rescored = 128};
constexpr std::int32_t kDrawnHeadRanks = 32;

ops::offloaded_moe::ExpertActivation expert_activation(const TextConfig& c) {
    return c.moe.a16_experts ? ops::offloaded_moe::ExpertActivation::kA16 : ops::offloaded_moe::ExpertActivation::kA4;
}

// The forward's steps run on a WorkspaceArena (kRuns: they launch) or plan their allocations on a
// WorkspaceLayoutBuilder (Forward::plan_run and its siblings): the same allocation code, nothing launched.
template <class A>
constexpr bool kRuns = std::is_same_v<A, WorkspaceArena>;

// An Op's scratch in a plan: its capacity query's bytes in a scope (every Op the forward calls with the arena
// returns its scratch before it returns).
template <class A>
void plan_scratch(A& a, std::size_t bytes) {
    auto scope = a.scope();
    (void)a.alloc_bytes(bytes);
}

// A planned tensor where an Op's predicate reads it: linear_qsa_group_supported requires its parts' data, which a
// plan's tensors do not have.
Tensor with_data(Tensor t) {
    if (t.data == nullptr) { t.data = reinterpret_cast<void*>(std::uintptr_t{256}); }
    return t;
}

// `routes` carries the selected fast paths' linear route flags (Forward::dense_routes) to the
// projections they serve; a problem without a route for a flag runs its exact route. A GGUF import's
// projection runs the ggml route (ggml-bf16-prefill's BF16 tiles at prefill widths, else exact).
template <class A>
void project(const Tensor& x, const LinearParameters& p, Tensor& out, A& work, cudaStream_t s,
             ops::LinearRoutes routes = ops::LinearRoutes::Exact) {
    if constexpr (kRuns<A>) {
        if (p.is_ggml()) {
            ops::ggml_linear(x, p.ggml, out, p.input_perm, p.perm_block, work, s, routes);
            return;
        }
        ops::linear(x, p.weight, out, p.policy, work, s, routes);
    } else {
        (void)out, (void)s, (void)routes;
        plan_scratch(work, p.is_ggml() ? ops::ggml_linear_workspace_bytes(x.ne[0], x.ne[1])
                                       : ops::linear_workspace_capacity_bytes(p.weight.qtype, p.weight.n, p.weight.k,
                                                                              p.policy, x.ne[1], x.ne[1], routes));
    }
}

// A decode or verification call's projection whose fused route is column-invariant but which a --lora or loop update
// composes (the shared expert's gate/up: linear_swiglu's register-streamed route at 1-16 columns, while Q8
// [1024, 2048]'s own linear routes change arithmetic between 4 and 5 columns): such a call of up to
// kInvariantCallColumns columns takes the problem's column-invariant schedule, so a row decoded or verified beside
// others keeps its bits. Prompt calls, GGUF imports, A8-only projections and problems without a dedicated
// column-invariant route keep their own routes (the FP8 shared gate/up: the unadapted model's own projection, whose
// decode widths keep their bits; the per-column fallback would launch a GEMV a column).
template <class A>
void project_composed(const Tensor& x, const LinearParameters& p, Tensor& out, A& work, cudaStream_t s,
                      ops::LinearRoutes routes, bool prompt_call) {
    if (prompt_call || p.is_ggml() || ops::a8_only(p.policy) || x.ne[1] > kInvariantCallColumns ||
        !ops::linear_column_invariant_route(p.weight.qtype, p.weight.n, p.weight.k)) {
        project(x, p, out, work, s, routes);
        return;
    }
    if constexpr (kRuns<A>) {
        ops::linear(x, p.weight, out, ops::LinearPolicy::A16ColumnInvariant, work, s, routes);
    } else {
        (void)out, (void)s;
        plan_scratch(work, ops::linear_workspace_capacity_bytes(p.weight.qtype, p.weight.n, p.weight.k,
                                                                ops::LinearPolicy::A16ColumnInvariant, x.ne[1],
                                                                x.ne[1], routes));
    }
}

// Whether a GGUF projection of `columns` columns of K = k takes its input encoded by the input's producer
// (infernix/ops/ggml_encode.h; design §19.3.39) instead of encoding it itself: the exact narrow route, and no
// activation scan to feed.
bool producer_encodes(const LinearParameters& p, std::int32_t k, std::int32_t columns, ops::LinearRoutes routes,
                      bool scanning) {
    return !scanning && p.is_ggml() && ops::ggml_encode_length(k) && (p.input_perm == nullptr || p.perm_block % 8 == 0) &&
           ops::ggml_linear_takes_encoded(k, columns, routes);
}

template <class A>
ops::GgmlEncodedColumns alloc_encoded(A& work, std::int32_t k, std::int32_t columns) {
    return {work.alloc(DType::I32, {ops::ggml_encoded_column_words(k), columns}), work.alloc(DType::I32, {columns}), k};
}

// A GGUF import's projection split among several outputs (one encoding of x).
template <class A>
void project_ggml_split(const Tensor& x, std::span<const ops::GgmlSegment> segments, std::span<const std::int32_t> bounds,
                        std::span<Tensor* const> parts, A& work, cudaStream_t s, ops::LinearRoutes routes) {
    if constexpr (kRuns<A>) {
        const auto split = ops::ggml_split_segments(segments, x.ne[0], bounds);
        ops::ggml_linear(x, split, parts, nullptr, 0, work, s, routes);
    } else {
        (void)segments, (void)bounds, (void)parts, (void)s, (void)routes;
        plan_scratch(work, ops::ggml_linear_workspace_bytes(x.ne[0], x.ne[1]));
    }
}

// Token rows: BF16 (packed at load or not), or a GGUF import's IQ4_XS rows decoded exactly (an id outside the vocabulary
// embeds zeros and writes kErrorTokenId to `error`).
void embed_tokens(const Tensor& ids, const Weight& table, Tensor& out, cudaStream_t s, std::uint32_t* error) {
    const DeviceFault fault{.word = error, .value = kErrorTokenId};
    if (table.layout == QuantLayout::GgmlRows) {
        ops::ggml_embedding(ids, table, out, s, fault);
    } else {
        ops::embedding(ids, table, out, s, fault);
    }
}

// FP32 logits of the text head (BF16, packed BF16, Q8 or a GGUF import's ggml rows) for the columns of x.
template <class A>
void text_head_logits(const Parameters& parameters, const Tensor& x, Tensor& logits, A& work, cudaStream_t s) {
    if constexpr (!kRuns<A>) {
        (void)logits, (void)s;
        if (parameters.output_head_weight && parameters.output_head_weight->is_ggml()) {
            plan_scratch(work, ops::ggml_linear_workspace_bytes(x.ne[0], x.ne[1]));
        }
    } else if (parameters.output_head_weight && parameters.output_head_weight->is_ggml()) {
        ops::ggml_linear(x, parameters.output_head_weight->ggml, logits, nullptr, 0, work, s, ops::LinearRoutes::Exact);
    } else if (parameters.output_head_weight) {
        ops::projection_fp32(x, parameters.output_head_weight->weight, logits, s);
    } else {
        const Tensor* head[] = {&parameters.output_head};
        ops::projection_fp32(x, head, logits, s);
    }
}

// The screened-lm-head fast path's logits for the columns of x (at most 16): every row from the head's
// 2-bit screen, and each column's near-best public rows with text_head_logits' bits (a BF16 or Q8 head).
// `terms`: an adapted head's (head_lora_terms), null without; `rows`: those a column may take, null for all.
void screened_text_head_logits(const Parameters& parameters, const Tensor& x, Tensor& logits, WorkspaceArena& work,
                               cudaStream_t s, const std::int32_t* draw_word, const Tensor* terms, const ops::ScreenedHeadRows* rows) {
    if (!parameters.output_head_screen || (parameters.output_head_weight && parameters.output_head_weight->is_ggml())) {
        throw std::logic_error("Qwen4 forward: a screened head round needs the head's screen and a BF16 or Q8 head");
    }
    const std::int32_t valid = dim(parameters.model.resources().public_token_count);
    const ops::ScreenedHeadDraw drawn{Tensor(const_cast<std::int32_t*>(draw_word), DType::I32, {1}), kDrawnHeadPolicy,
                                      kDrawnHeadRanks};
    const ops::ScreenedHeadDraw* const draw = draw_word != nullptr ? &drawn : nullptr;
    if (parameters.output_head_weight) {
        ops::screened_head_logits(x, Tensor{}, parameters.output_head_weight->weight, *parameters.output_head_screen, valid,
                                  kScreenedHeadPolicy, logits, work, s, draw, terms, rows);
    } else {
        ops::screened_head_logits(x, parameters.output_head, Weight{}, *parameters.output_head_screen, valid,
                                  kScreenedHeadPolicy, logits, work, s, draw, terms, rows);
    }
}

// The shared expert's SiLU(gate) * up: one fused call for Q8 weights (gate and up stay FP32); BF16
// weights (recipe A) project, split and multiply, as do Q8 weights on the 8-bit dense prompt route.
template <class A>
void shared_swiglu(const Tensor& x, const LinearParameters& gate_up, Tensor& out, A& work, cudaStream_t s,
                   ops::LinearRoutes routes = ops::LinearRoutes::Exact) {
    // Q8 (Dense8) at every width; BF16 (the bit-exact artifact) on its register-streamed route at decode
    // and verification widths, the tuned GEMM then SwiGLU beyond. Under the 8-bit dense prompt route (Q8Int8:
    // --a8-activations, --expert-a4-activations) a prompt call's Q8 gate/up projects on int8 tensor cores like the
    // other dense projections, then SwiGLU from BF16 gate and up (the routed experts' boundary): the fused BF16-rate
    // call took 123 us a layer at 4,096 columns (nsys 2026-12-06).
    // Every width of such a call, as the route's other projections (Q8Int8 is a prompt call's route only): a column's
    // bits do not depend on the call's width.
    const bool int8_prompt =
        gate_up.weight.qtype == QType::Q8_G32_FP16 && ops::has_route(routes, ops::LinearRoutes::Q8Int8);
    if (!int8_prompt &&
        (gate_up.weight.qtype == QType::Q8_G32_FP16 || (gate_up.weight.qtype == QType::BF16 && x.ne[1] <= 16))) {
        if constexpr (kRuns<A>) {
            ops::linear_swiglu(x, gate_up.weight, out, gate_up.policy, work, s);
        } else {
            plan_scratch(work, ops::linear_swiglu_workspace_capacity_bytes(gate_up.weight.qtype, gate_up.weight.n,
                                                                           gate_up.weight.k, gate_up.policy, x.ne[1],
                                                                           x.ne[1]));
        }
        return;
    }
    auto scope = work.scope();
    const std::int32_t I = out.ne[0], T = out.ne[1];
    if (gate_up.is_ggml() && gate_up.input_perm == nullptr) {
        // A GGUF import: the gate and up rows straight into their own tensors (no split copy).
        Tensor gate = work.alloc(DType::BF16, {I, T});
        Tensor up   = work.alloc(DType::BF16, {I, T});
        const std::int32_t bounds[] = {0, I, 2 * I};
        Tensor* parts[]             = {&gate, &up};
        project_ggml_split(x, gate_up.ggml, bounds, parts, work, s, routes);
        if constexpr (kRuns<A>) { ops::silu_mul(gate, up, out, s); }
        return;
    }
    // silu_mul reads the gate and up halves of each column in place (its strided-input route), so the
    // projection is not split into two tensors first; the arithmetic is the same.
    Tensor projected = work.alloc(DType::BF16, {2 * I, T});
    project(x, gate_up, projected, work, s, routes);
    if constexpr (kRuns<A>) { ops::silu_mul(projected.slice(0, 0, I), projected.slice(0, I, I), out, s); }
}

} // namespace

ops::QsaGeometry qsa_geometry(const TextConfig& c) {
    return {.heads          = dim(c.attention.heads),
            .kv_heads       = dim(c.attention.kv_heads),
            .head_dim       = dim(c.attention.head_dim),
            .index_heads    = dim(c.qsa.index_heads),
            .index_head_dim = dim(c.qsa.index_head_dim),
            .rotary_dim     = dim(c.rope.rotary_dim),
            .budget         = dim(c.qsa.budget),
            .ratio          = dim(c.qsa.compress_ratio),
            .theta          = c.rope.theta,
            .eps            = c.rms_norm_eps,
            .yarn_factor    = c.rope.yarn_factor,
            .original_positions = dim(c.max_position_embeddings)};
}

Forward::Forward(const Parameters& parameters, DeviceContext& device, WorkspaceArena& work,
                 ForwardState state, ForwardKV kv, ForwardExperts experts, std::int32_t max_context,
                 ForwardFastPaths fast_paths)
    : parameters_(parameters), config_(parameters.model.config().text), device_(device), work_(work),
      state_(std::move(state)), kv_(std::move(kv)), experts_(std::move(experts)), max_context_(max_context),
      fast_(fast_paths), storage_(kv_.layers.empty() ? KvCacheStorage{} : kv_.layers.front().kv.storage),
      rope_(ops::prepare_rope(dim(config_.rope.rotary_dim), config_.rope.theta,
                              {config_.rope.yarn_factor, config_.max_position_embeddings})) {
    if (state_.gdn == nullptr || state_.gdn->layer_count() != config_.gdn_layers ||
        state_.qsa_tails.size() != config_.attention_layers || kv_.layers.size() != config_.attention_layers ||
        experts_.frames.size() != config_.num_hidden_layers) {
        throw std::invalid_argument("Qwen4 forward: state, KV or expert residency is incomplete");
    }
    if (experts_.split != nullptr) {
        const auto E   = static_cast<std::size_t>(config_.moe.experts);
        split_offsets_ = PinnedHostBuffer(2 * (E + 1) * sizeof(std::int32_t));
        split_columns_.assign(E, 0);
        split_cpu_.assign(E, 0);
        split_priced_.assign(E, 0);
        guess_columns_.assign(E, 0);
        CUDA_CHECK(cudaEventCreateWithFlags(&split_ready_, cudaEventDisableTiming | cudaEventBlockingSync));
    }
    bind_draft_taps();
    scan_ = ActivationScan::from_environment(config_.num_hidden_layers);
    if (config_.gdn_layers != 0) {
        gdn_arrivals_ = DeviceBuffer(static_cast<std::size_t>(config_.gdn.value_heads) * kGdnArrivalRows * sizeof(std::int32_t));
        gdn_arrivals_.fill(0);
    }
}

void Forward::bind_draft_taps() {
    const Config& config = parameters_.model.config();
    std::optional<DFlash2Config> taps = config.dflash2;
    if (config.dspine2) {
        // DSpine2: the mixer inputs of its seven layers, then its final hidden and index-query rows.
        taps                 = dspine2_round_config(*config.dspine2);
        dspine2_             = true;
        dspine2_index_first_ = config_.compact_layer_indices.at(config_.visit_of(23));
    }
    if (!taps) { return; }
    draft_taps_   = taps->target_layer_ids;
    draft_tap_    = taps->tap;
    feature_rows_ = dim(taps->feature_width(config_.hidden_size));
    // With a loop adapter the drafter reads the visits that leave the stored layers it was trained on (a core
    // layer's last pass; a mixer-input tap the visit after it): the taps are visit indices from here on.
    for (std::uint32_t& tap : draft_taps_) { tap = config_.visit_of(tap); }
}

Forward::Forward(PlanOnly, const Parameters& parameters, DeviceContext& device, WorkspaceArena& work,
                 std::int32_t max_context, ForwardFastPaths fast_paths, KvCacheStorage storage)
    : parameters_(parameters), config_(parameters.model.config().text), device_(device), work_(work),
      max_context_(max_context), fast_(fast_paths), storage_(storage),
      rope_(ops::prepare_rope(dim(config_.rope.rotary_dim), config_.rope.theta,
                              {config_.rope.yarn_factor, config_.max_position_embeddings})) {
    bind_draft_taps();
    scan_ = ActivationScan::from_environment(config_.num_hidden_layers);
}

std::unique_ptr<Forward> Forward::planner(const Parameters& parameters, DeviceContext& device, WorkspaceArena& work,
                                          std::int32_t max_context, ForwardFastPaths fast_paths, KvCacheStorage storage) {
    return std::unique_ptr<Forward>(new Forward(PlanOnly{}, parameters, device, work, max_context, fast_paths, storage));
}

Forward::~Forward() {
    if (split_ready_ != nullptr) { (void)cudaEventDestroy(split_ready_); }
}

Forward::CallShape Forward::call_shape(const ForwardBatch& batch) const {
    return {.batch           = batch.batch,
            .width           = batch.width,
            .verify          = batch.verify != nullptr,
            .bf16_rows       = batch.ngram_format.value_or(config_.ple.table.format) == NgramRowFormat::Bf16,
            .trim_last_layer = batch.trim_last_layer};
}

ops::offloaded_moe::ExpertActivation Forward::expert_call_activation(const MoeParameters& p) const noexcept {
    // A prompt call (an eager chunk) of a 16-bit bank whose prompts run W4A4 takes the W4A4 routes on the checkpoint's
    // scales; decode-form and verification calls keep the bank's 16-bit routes (qwen4_35b_a3b-design.md §9.4). A W4A4
    // bank whose decode runs W4A16 (MoeConfig::a16_decode) takes the 16-bit routes in decode-form and verification calls
    // and keeps W4A4 in prompt calls.
    if (eager_chunk_ && p.prompt_scales != nullptr) { return ops::offloaded_moe::ExpertActivation::kA4; }
    if (!eager_chunk_ && p.decode_scales != nullptr) { return ops::offloaded_moe::ExpertActivation::kA16; }
    return p.bank->activation;
}

ops::offloaded_moe::WideA16 Forward::expert_wide_a16(const MoeParameters& p) const {
    // --a8-activations' wide route (GGUF and NVFP4 W4A16 banks, beside their 8-bit narrow route) takes a call of
    // more than 128 columns first. A block-FP8 bank's prompt calls (eager chunks) run their wide jobs on MXFP8 tiles,
    // their narrow ones exact: one term under --a8-activations, else two under expert-fp8-pair; decode and
    // verification calls keep the exact 16-bit route (the owner's rule, 2026-12-05: --a8-activations changes prompts
    // only). The A4 residual routes exist for NVFP4 W4A16 banks only; their layouts carry no
    // x limbs, which the GGUF and block-FP8 wide routes read, so another bank keeps the exact layout whatever the
    // flag. ggml-bf16-prefill takes a GGUF bank's wide jobs in prefill calls onto the BF16 stage-decode tiles.
    const QType format   = p.bank->planes.gate_up_format;
    const bool ggml_bank = format != QType::NVFP4_MUL && format != QType::FP8_E4M3FN_B128;
    const bool nvfp4_a16 = expert_call_activation(p) == ops::offloaded_moe::ExpertActivation::kA16 && format == QType::NVFP4_MUL;
    // The prompt class's 16-bit arithmetic (qwen4_35b_a3b-design.md §9.4): a prefill call (an eager chunk; a one-token
    // call is a decode-form call and takes the decode class) of an NVFP4 W4A16 bank at a geometry the BF16 prompt route
    // is built for runs every job on it, whatever the job's column count, unless a fast path above takes the call.
    // Decode and verification calls keep the exact route (the narrow kernels and, for jobs of more than eight
    // columns, the limb route: the same bits). The route computes every expert on the GPU: only a Program of resident
    // banks takes it (ForwardFastPaths::expert_b16_prompt, the default route), whose calls have no CPU or fetch channel.
    const bool b16_prompt = eager_chunk_ && fast_.expert_b16_prompt && nvfp4_a16 &&
                            ops::offloaded_moe::b16_shape(p.bank->shape());
    const bool fp8_prompt = format == QType::FP8_E4M3FN_B128 && eager_chunk_;
    // Qwen4-35B-A3B's A4 residual routes (expert-a4-residual-3 by default on its NVFP4 artifacts, --a8-activations' two
    // terms, the expert-a4-residual-3h2 opt-in) are prompt routes, as the BF16 prompt route they replace: its decode and
    // verification calls keep the exact route, so a round's experts compute as on the 16-bit default whatever the prompt
    // route. Flash-Next's take every call.
    const bool a4_residual = fast_.expert_a4_terms != 0 && format == QType::NVFP4_MUL &&
                             (eager_chunk_ || p.bank->shape() != ops::offloaded_moe::kQwen4_35BShape);
    // NVIDIA's W4A4 banks under --a8-activations: their 8-bit routes in prompt calls alone (a8_experts_prompts_only).
    const bool a8_call = eager_chunk_ || !fast_.a8_experts_prompts_only;
    return (fast_.a8_experts_wide && a8_call && (ggml_bank || nvfp4_a16)) || (fast_.fp8_a8_experts_wide && fp8_prompt)
               ? ops::offloaded_moe::WideA16::kA8
           : fast_.expert_fp8_pair && fp8_prompt
               ? (fast_.expert_fp8_2h1 ? ops::offloaded_moe::WideA16::kFp8Pair2H1 : ops::offloaded_moe::WideA16::kFp8Pair)
           : a4_residual
               ? (fast_.expert_a4_terms != 3     ? ops::offloaded_moe::WideA16::kA4Residual
                  : fast_.expert_a4_h_terms == 2 ? ops::offloaded_moe::WideA16::kA4Residual3H2
                                                 : ops::offloaded_moe::WideA16::kA4Residual3)
           : b16_prompt ? ops::offloaded_moe::WideA16::kBf16
           : ggml_bank && ops::has_route(dense_routes(), ops::LinearRoutes::GgmlBf16Wide)
               ? ops::offloaded_moe::WideA16::kGgmlBf16
               : ops::offloaded_moe::WideA16::kExact;
}

ops::offloaded_moe::NarrowA16 Forward::expert_narrow_a16(const MoeParameters& p) const {
    // expert-a4-residual-decode, else --a8-activations' 8-bit route (calls of at most 128 columns): an NVFP4 W4A16
    // bank's narrow jobs (the CPU service was created with the same choice, which moe_experts checks).
    const bool nvfp4_a16 = expert_call_activation(p) == ops::offloaded_moe::ExpertActivation::kA16 &&
                           p.bank->planes.gate_up_format == QType::NVFP4_MUL;
    // NVIDIA's W4A4 banks under --a8-activations take the 8-bit route in prompt calls alone (a8_experts_prompts_only).
    const bool a8_call = eager_chunk_ || !fast_.a8_experts_prompts_only;
    const bool b16_call = !eager_chunk_ && fast_.expert_b16_decode && p.bank->shape() == ops::offloaded_moe::kQwen4_35BShape;
    const bool fp8_b16  = !eager_chunk_ && fast_.expert_fp8_decode && p.bank->planes.gate_up_format == QType::FP8_E4M3FN_B128 &&
                         p.bank->shape() == ops::offloaded_moe::kQwen4_35BShape;
    return fp8_b16                                    ? ops::offloaded_moe::NarrowA16::kBf16
           : nvfp4_a16 && fast_.expert_a4_narrow  ? ops::offloaded_moe::NarrowA16::kA4Residual
           : nvfp4_a16 && fast_.a8_experts && a8_call ? ops::offloaded_moe::NarrowA16::kA8
           : nvfp4_a16 && b16_call                    ? ops::offloaded_moe::NarrowA16::kBf16
                                                      : ops::offloaded_moe::NarrowA16::kExact;
}

bool Forward::trimmed_routes(const MoeParameters& p, std::int32_t columns) const {
    // The op decides from the bank's arithmetic in this call (expert_source's bank kind, expert_wide_a16,
    // expert_narrow_a16, the GGUF 8-bit flag).
    ops::MoeExpertSource arithmetic{};
    arithmetic.activation = expert_call_activation(p);
    const QType format    = p.bank->planes.gate_up_format;
    if (format != QType::NVFP4_MUL) {
        arithmetic.ggml.gate_up_format = format;
        arithmetic.ggml.a8             = fast_.a8_experts && format != QType::FP8_E4M3FN_B128;
    }
    arithmetic.wide_a16   = expert_wide_a16(p);
    arithmetic.narrow_a16 = expert_narrow_a16(p);
    return ops::moe_routes_by_width(arithmetic, columns);
}

template <class F>
std::size_t Forward::memoized(int kind, std::int32_t a, std::int32_t b, std::int32_t c, const F& plan) {
    const auto key = std::make_tuple(kind, a, b, c);
    if (const auto it = plans_.find(key); it != plans_.end()) { return it->second; }
    if (config_.lossless) { throw std::logic_error("Qwen4 forward: the lossless route keeps its workspace formula"); }
    // The plan places prefill steps (dense_routes adds the prefill routes); the forward's own flag comes back after it,
    // whatever the plan throws.
    struct EagerScope {
        bool& flag;
        bool saved;
        ~EagerScope() { flag = saved; }
    } eager{eager_chunk_, std::exchange(eager_chunk_, true)};
    WorkspaceLayoutBuilder layout;
    plan(layout);
    return plans_[key] = layout.peak_bytes();
}

std::size_t Forward::plan_run(const PrefillPlan& call) {
    return memoized(0, call.columns, call.mtp_cells,
                    (call.logits ? 1 : 0) | (call.may_gate ? 2 : 0) | (call.trim_last_layer ? 4 : 0),
                    [&](WorkspaceLayoutBuilder& a) {
                        const CallShape shape{.width           = call.columns,
                                              .trim_last_layer = call.trim_last_layer,
                                              .may_gate        = call.may_gate};
                        const FinishShape finish{.mtp_cells = call.mtp_cells, .logit_columns = call.logits ? 1 : 0};
                        Tensor logits(nullptr, DType::FP32, {dim(config_.vocab_size), 1});
                        run_impl(a, nullptr, shape, finish, call.logits ? &logits : nullptr, nullptr);
                    });
}

std::size_t Forward::plan_split(std::int32_t head, std::int32_t tail) {
    return memoized(1, head, tail, 0, [&](WorkspaceLayoutBuilder& a) {
        Tensor logits(nullptr, DType::FP32, {dim(config_.vocab_size), 1});
        run_split_impl(a, nullptr, nullptr, CallShape{.width = head}, CallShape{.width = tail}, logits, Tensor{}, nullptr);
    });
}

std::size_t Forward::plan_walk_mixer(std::int32_t columns) {
    return memoized(2, columns, 0, 0, [&](WorkspaceLayoutBuilder& a) {
        const CallShape shape{.width = columns};
        const std::int32_t H = dim(config_.hidden_size), S = dim(config_.hc.streams);
        Tensor residual(nullptr, DType::BF16, {dim(config_.residual_width()), columns});
        Tensor xm(nullptr, DType::BF16, {H, columns});
        Tensor inject(nullptr, DType::FP32, {S, columns});
        embed_impl(a, nullptr, residual);
        for (std::uint32_t l = 0; l < config_.num_hidden_layers; ++l) {
            layer_mixer_impl(a, l, nullptr, shape, residual, xm, inject);
        }
    });
}

std::size_t Forward::plan_walk_moe(std::int32_t columns) {
    return memoized(3, columns, 0, 0, [&](WorkspaceLayoutBuilder& a) {
        const CallShape shape{.width = columns};
        const std::int32_t H = dim(config_.hidden_size), S = dim(config_.hc.streams);
        Tensor residual(nullptr, DType::BF16, {dim(config_.residual_width()), columns});
        const Tensor xm(nullptr, DType::BF16, {H, columns});
        const Tensor inject(nullptr, DType::FP32, {S, columns});
        for (std::uint32_t l = 0; l < config_.num_hidden_layers; ++l) {
            layer_moe_impl(a, l, nullptr, shape, xm, inject, residual, columns, 0, CallChunks{});
        }
    });
}

std::size_t Forward::plan_walk_finish(std::int32_t columns, std::int32_t mtp_cells, bool logits) {
    return memoized(4, columns, mtp_cells, logits ? 1 : 0, [&](WorkspaceLayoutBuilder& a) {
        Tensor residual(nullptr, DType::BF16, {dim(config_.residual_width()), columns});
        Tensor out(nullptr, DType::FP32, {dim(config_.vocab_size), 1});
        finish_impl(a, nullptr, FinishShape{.mtp_cells = mtp_cells, .logit_columns = logits ? 1 : 0}, residual,
                    logits ? &out : nullptr);
    });
}

void Forward::scan_input(const Tensor& x, std::uint32_t layer, ActivationScan::Site site) {
    if (scan_ != nullptr && eager_chunk_) { scan_->scan(x, layer, site, device_.stream); }
}

ops::LinearRoutes Forward::dense_routes() const noexcept {
    return eager_chunk_ ? fast_.dense_routes | fast_.prefill_routes : fast_.dense_routes;
}

ops::LinearRoutes Forward::hc_routes() const noexcept {
    return eager_chunk_ && fast_.a8_hc_prefill ? ops::LinearRoutes::Q8Int8 : ops::LinearRoutes::Exact;
}

std::size_t Forward::workspace_bytes(const TextConfig& c, std::int32_t columns, std::int32_t max_context,
                                     KvCacheStorage storage, ops::offloaded_moe::WideA16 wide_a16) {
    const std::size_t t = static_cast<std::size_t>(columns);
    const std::size_t h = c.hidden_size, w = c.residual_width(), k = c.moe.top_k;
    const std::size_t bf = 2;
    std::size_t bytes = 0;
    bytes += w * t * bf * 3;                                  // residual, normalized, mix logits
    bytes += (c.hc.rank + c.hc.streams) * t * (bf + 4) + c.hc.rank * t * bf;
    bytes += 512; // a split mix's injection rows (ops::hyper_connection_mix_split): their z apart from down's
    // A packed mixer's matrices decoded for a call past its fused route (ops::hyper_connection_mix).
    if (columns > 16) { bytes += (2 * std::size_t(c.hc.rank) + c.hc.streams) * w * bf + 512; }
    bytes += h * t * bf * 4;                                  // x, y, embedding, final
    bytes += std::size_t(c.ple.embed_dim) * t * bf * 2 + (w + h) * t * bf + w * t * bf * 2;
    bytes += std::size_t(c.gdn.conv_channels()) * t * bf * 2 + std::size_t(c.gdn.value_width()) * t * bf * 4;
    bytes += std::size_t(c.gdn.value_heads) * t * (bf + 4) * 2;
    const std::size_t qkv = 2 * std::size_t(c.attention.query_width()) + 2 * c.attention.key_width() +
                            std::size_t(c.qsa.index_heads + 1) * c.qsa.index_head_dim;
    bytes += qkv * t * bf * 2 + std::size_t(c.attention.query_width()) * t * bf * 2;
    bytes += ops::qsa_attention_workspace_bytes(qsa_geometry(c), columns, max_context, storage);
    if (storage == KvCacheStorage::Bf16Packed && columns > kQsaUnpackColumns) {
        bytes += ops::qsa_attention_unpack_bytes(qsa_geometry(c), max_context);
    }
    bytes += (c.moe.experts + 1) * t * 4 + k * t * 8 + t * 4;           // FP32 router logits, routing
    // A shared expert bank is the call's last job: one more expert and T more entries and outputs.
    const std::size_t sj = c.moe.shared_bank ? 1 : 0;
    bytes += ops::moe_dispatch_bytes(dim(c.moe.experts + sj), dim((k + sj) * t));
    // A gated call's copy-ahead guess: each expert's guessed column count and the count's stripes (candidates RX-99).
    bytes += c.moe.experts * 4 + ops::moe_route_counts_workspace_bytes(dim(c.moe.experts));
    // The bank's arithmetic, and with W4A4 prompt calls or W4A16 decode calls (MoeConfig::a4_prompts, a16_decode) the
    // larger of both.
    const auto experts_ws = [&](ops::offloaded_moe::ExpertActivation activation) {
        const auto route_ws = [&](ops::offloaded_moe::WideA16 route) {
            return ops::moe_experts_workspace_bytes(ops::offloaded_moe::ExpertShape{dim(c.hidden_size), dim(c.moe.intermediate)},
                                                    dim(c.moe.experts + sj), dim((k + sj) * t), std::max(columns, 1),
                                                    activation, route);
        };
        const bool a4_residual = wide_a16 == ops::offloaded_moe::WideA16::kA4Residual ||
                                 wide_a16 == ops::offloaded_moe::WideA16::kA4Residual3 ||
                                 wide_a16 == ops::offloaded_moe::WideA16::kA4Residual3H2;
        return a4_residual ? std::max(route_ws(wide_a16), route_ws(ops::offloaded_moe::WideA16::kExact)) : route_ws(wide_a16);
    };
    bytes += h * (k + sj) * t * bf +
             (c.moe.a4_prompts || c.moe.a16_decode
                  ? std::max(experts_ws(ops::offloaded_moe::ExpertActivation::kA16), experts_ws(ops::offloaded_moe::ExpertActivation::kA4))
                               : experts_ws(expert_activation(c)));
    bytes += 2 * std::size_t(c.moe.shared_intermediate) * t * bf * 3;
    // A --lora adapter's terms (Forward::lora_terms): one site's U, BF16 [its modules (at most four) x the site's padded
    // rank, T]; a loop visit's low-rank updates (Forward::low_rank): u of up to four downs over a slice of the columns.
    // They run one after the other, each in its own scope.
    const bool loop_updates  = c.loop && c.loop->looping() && c.loop->lowrank_rank != 0;
    // A site's U whose projection takes its term in its epilogue lives to the layer's end, beside a loop visit's u.
    const std::size_t lora_u = c.lora_rank != 0 ? 4 * std::size_t(lora_term_rank(c.lora_rank)) * t * bf + 512 : 0;
    const std::size_t loop_u =
        loop_updates ? 4 * std::size_t(c.loop->lowrank_rank) * std::min<std::size_t>(t, 1024) * 4 + 512 : 0;
    bytes += 2 * lora_u + loop_u;
    // The routed experts' low-rank terms: BF16 [2 I, K T] of gate and up terms, [I, K T] of h; a shared expert bank's with T more columns.
    const std::size_t entry_rows = (c.expert_lora_gate_up ? 2 : 0) + (c.expert_lora_down ? 1 : 0);
    bytes += entry_rows * std::size_t(c.moe.intermediate) * (k + (c.expert_lora_shared ? 1 : 0)) * t * bf + 512;
    // The embedding's or the head's U, and a screened round's terms of every row.
    if (c.lora_rank != 0 || entry_rows != 0) {
        bytes += token_lora_workspace_bytes(dim(kLoraMaxRank), columns) + std::size_t(ops::kScreenedHeadMaxColumns) * c.vocab_size * sizeof(float);
    }
    if (loop_updates) {
        // A shared expert bank's layer whose visit updates it runs dense (MoeParameters::shared_up): its output and
        // the W4A16 projections' encoded activations.
        if (c.moe.shared_bank) {
            bytes += h * t * bf + ops::linear_workspace_capacity_bytes(QType::NVFP4_MUL, dim(h), dim(c.moe.shared_intermediate),
                                                                       ops::LinearPolicy::A16Only, dim(t), dim(t),
                                                                       ops::LinearRoutes::Exact) +
                     ops::linear_workspace_capacity_bytes(QType::NVFP4_MUL, dim(c.moe.shared_intermediate), dim(h),
                                                          ops::LinearPolicy::A16Only, dim(t), dim(t), ops::LinearRoutes::Exact);
        }
    }
    // Linear and GDN scratch (chunked recurrence), plus alignment slack per allocation.
    bytes += ops::gated_delta_net_workspace_capacity_bytes(dim(c.gdn.key_heads), dim(c.gdn.value_heads), 1,
                                                           std::max(columns, 1));
    // A GGUF import's projections encode their input columns (K up to the GDN/QSA value width).
    if (c.ggml_weights) {
        const std::int32_t k = dim(std::max<std::size_t>({h, std::size_t(c.gdn.value_width()), std::size_t(c.attention.query_width())}));
        bytes += ops::ggml_linear_workspace_bytes(k, std::max(columns, 1));
    }
    bytes += 64ULL << 20;
    return bytes;
}

void Forward::begin_call(const ForwardBatch& batch, const Tensor* logits) {
    eager_chunk_ = check_call(batch, logits);
    cut_call_    = cut_call_for(batch, eager_chunk_);
    if (parameters_.model.options().dynamic_lora && cut_call_ == CutCall::Switched) {
        lora_lanes_ = {lane_cut_device_, static_cast<const std::int32_t*>(batch.slots.data), batch.width};
    }
    work_.reset();
}

bool Forward::check_call(const ForwardBatch& batch, const Tensor* logits) const {
    const std::int32_t T = batch.ids.ne[0];
    if (const ForwardVerify* v = batch.verify) {
        const bool matches = v->packed != nullptr
                                 ? batch.width == 1 && v->packed->columns == batch.batch && v->gdn.spec.width == batch.batch &&
                                       v->sequence_slots.ne[0] == v->packed->sequences
                                 : batch.width >= 2 && v->gdn.spec.width == batch.width &&
                                       v->gdn.spec.record_capacity >= batch.batch;
        if (!matches) { throw std::invalid_argument("Qwen4 forward: verification records do not match the call"); }
    }
    if (batch.batch <= 0 || batch.width <= 0 || batch.batch * batch.width != T ||
        (logits != nullptr && (!head_logits_dtype(*logits) || logits->ne[1] != batch.logit_columns.ne[0] ||
                               logits->ne[0] != dim(config_.vocab_size)))) {
        throw std::invalid_argument("Qwen4 forward: batch geometry is invalid");
    }
    if (batch.rope_positions.ne[0] != T || batch.rope_positions.ne[1] != 3 ||
        batch.block_start_rope.ne[0] != batch.batch || batch.block_start_rope.ne[1] != 3) {
        throw std::invalid_argument("Qwen4 forward: RoPE positions must be [T, 3] and block starts [batch, 3]");
    }
    for (const auto& events : batch.layer_waits) {
        if (!events.empty() && events.size() != config_.num_hidden_layers + 1U) {
            throw std::invalid_argument("Qwen4 forward: layer waits do not match the layers");
        }
    }
    // Prefill chunks and forced tokens run eagerly; decode and verification rounds may be captured. A
    // streamed call is a prefill chunk at any width: a layer walk's one-token chunk run as a decode call
    // took its experts beside the span's stream ring and read 2.6-12 nats off its cold prefill
    // (candidates SA-12; the walk keeps a one-token last call on its own for coalescing).
    return batch.verify == nullptr && (batch.width > 1 || batch.stream);
}

// From the end of a decode or verification layer's experts on, what the next layer's chain reads once its input projection is through goes
// into L2: its mixer's output projection and the input projection of the layer after it, 36 of a recurrence layer's 49 MB of dense weights.
// The memory idles then: the input projection reads its own weights from L2, where the layer before it asked for them, and the recurrence,
// the mixes and the router read little. The experts, which stream as much again in between, leave L2 first (MoeExpertSource's kernels).
// Those few megabytes come with them from five columns on: behind the lines on their way a small kernel's own reads wait long. Up to four
// the experts are over too soon for more (node timelines, RTX 5090, 22 December 2026).
void Forward::weights_ahead(std::uint32_t layer, std::int32_t columns) {
    if (eager_chunk_ || experts_.ahead_stream == nullptr) { return; }
    std::vector<ops::L2Span> spans;
    const auto ask = [&](const LinearParameters& p) {
        if (!p.is_ggml()) { ops::append_weight(spans, p.weight); }
    };
    constexpr std::int32_t kLargeAlone = 4;
    const bool chain = columns > kLargeAlone;
    const auto ask_tensor = [&](const Tensor& t) {
        if (t.data != nullptr) { spans.push_back({t.data, t.bytes()}); }
    };
    const auto ask_mix = [&](const HyperConnectionParameters& p) {
        ask_tensor(p.norm);
        ask(p.down);
        ask(p.up);
    };
    std::visit([&](const auto& mixer) { ask(mixer.output); }, parameters_.layers[layer].mixer);
    if (chain) {
        ask_mix(parameters_.layers[layer].mlp_hc);
        ask_tensor(parameters_.layers[layer].moe.router);
    }
    if (layer + 1 < config_.num_hidden_layers) {
        const auto& mixer = parameters_.layers[layer + 1].mixer;
        if (chain) { ask_mix(parameters_.layers[layer + 1].attn_hc); }
        if (const auto* gdn = std::get_if<GdnParameters>(&mixer)) {
            ask(gdn->projection);
            if (chain) {
                ask(gdn->control);
                ask_tensor(gdn->convolution);
            }
        } else {
            const auto& attention = std::get<AttentionParameters>(mixer);
            const bool q8 = attention.q8_projection && (ops::has_route(dense_routes(), ops::LinearRoutes::Q8Int8) || fast_.qsa_parent_q8);
            ask(q8 ? *attention.q8_projection : attention.projection);
        }
    }
    if (spans.empty()) { return; }
    if (!std::exchange(experts_marked_, false)) { CUDA_CHECK(cudaEventRecord(experts_.ahead_events[0], device_.stream)); }
    CUDA_CHECK(cudaStreamWaitEvent(experts_.ahead_stream, experts_.ahead_events[0], 0));
    ops::l2_prefetch(spans, experts_.ahead_stream);
    ahead_open_ = true;
}

void Forward::wait_layer(const ForwardBatch& batch, std::size_t entry) {
    for (const auto& events : batch.layer_waits) {
        if (!events.empty()) { CUDA_CHECK(cudaStreamWaitEvent(device_.stream, events[entry], 0)); }
    }
}

Forward::FinishShape Forward::finish_shape(const ForwardBatch& batch, const Tensor* logits) {
    const MtpChunk* chunk = batch.mtp_chunk;
    return {.mtp_cells     = chunk != nullptr ? (chunk->prepend ? 1 : 0) + chunk->columns : 0,
            .logit_columns = logits != nullptr ? batch.logit_columns.ne[0] : 0,
            .screened_head = batch.screened_head};
}

Forward::AttentionShape Forward::attention_shape(const AttentionCall& call) {
    return {.batch       = call.batch,
            .width       = call.width,
            .kv_only     = call.kv_only,
            .key_records = call.key_records.data != nullptr,
            .storage     = call.layer.kv.storage};
}

void Forward::run(const ForwardBatch& batch, Tensor& logits, const ForwardTap* tap) {
    // A logits tensor without data is no head: the call exports its residuals and MTP cells and projects no logits
    // (finish_impl's null-logits finish, as a layer walk's chunks run it). A scored prompt's calls and a prompt's inner
    // calls pass one (candidates RX-304, RX-1346).
    Tensor* const out = logits.data != nullptr ? &logits : nullptr;
    begin_call(batch, out);
    run_impl(work_, &batch, call_shape(batch), finish_shape(batch, out), out, tap);
}

template <class A>
void Forward::run_impl(A& a, const ForwardBatch* batch, const CallShape& shape, const FinishShape& finish,
                       Tensor* logits, const ForwardTap* tap) {
    Tensor residual = a.alloc(DType::BF16, {dim(config_.residual_width()), shape.batch * shape.width});
    if constexpr (kRuns<A>) { experts_marked_ = false; }
    const LoopBuffers loop = loop_buffers(a, residual.ne[1]);
    embed_impl(a, batch, residual);
    // A prompt call whose layers' mixes take the MoE combine (combine_mix_takes) keeps each MoE's outputs, routing
    // weights, shared output and the injects past its layer's scope (MoeCarry); every layer's MoE then writes them in
    // place. One predicate for runs and plans, so the plan's workspace holds them.
    struct CarryScope {
        MoeCarry& carry;
        ~CarryScope() { carry = MoeCarry{}; }
    } carry_scope{carry_};
    carry_ = MoeCarry{};
    const std::int32_t T = residual.ne[1];
    if (eager_chunk_ && tap == nullptr && !config_.lossless && config_.num_hidden_layers > 1 &&
        combine_mix_takes(parameters_.layers[1].attn_hc, T)) {
        const std::int32_t H = dim(config_.hidden_size), K = dim(config_.moe.top_k);
        const std::int32_t SJ = config_.moe.shared_bank ? 1 : 0;
        carry_.enabled = true;
        carry_.inject  = a.alloc(DType::FP32, {dim(config_.hc.streams), T});
        carry_.outputs = a.alloc(DType::BF16, {H, (K + SJ) * T});
        carry_.weights = a.alloc(DType::FP32, {K, T});
        carry_.gate    = a.alloc(DType::FP32, {T});
        if (SJ == 0) { carry_.shared = a.alloc(DType::BF16, {H, T}); }
        if (config_.expert_lora_down) {
            carry_.ids      = a.alloc(DType::I32, {K, T});
            carry_.expert_h = a.alloc(DType::BF16, {dim(config_.moe.intermediate), (K + (config_.expert_lora_shared ? 1 : 0)) * T});
        }
    }
    // A prompt call holds one request (prefill groups and pair calls stay off while an adapter loops): see loop_before.
    const bool loop_prompt = eager_chunk_ && shape.batch == 1;
    // --loop-prompt-split: a prompt call skips the later passes' visits (split_state writes their state beside pass 0).
    struct SplitScope {
        bool& split;
        ~SplitScope() { split = false; }
    } split_scope{split_call_};
    split_call_ = loop_prompt && tap == nullptr && config_.loop && config_.loop->looping() && config_.loop->prompt_split;
    for (std::uint32_t l = 0; l < config_.num_hidden_layers; ++l) {
        if (split_call_) {
            if (config_.loop->visits[l].pass == 0) { layer_impl(a, l, batch, shape, residual, tap); }
            continue;
        }
        loop_before(a, l, residual, loop, loop_prompt);
        layer_impl(a, l, batch, shape, residual, tap);
    }
    if constexpr (kRuns<A>) {
        const std::int32_t n        = batch->draft_features.ne[1];
        const MixerCapture capture{batch->draft_features, T - n, 0};
        finish_impl(a, batch, finish, residual, logits, batch->draft_features.data != nullptr ? &capture : nullptr);
        if (ahead_open_) { // a captured call's streams end joined
            CUDA_CHECK(cudaEventRecord(experts_.ahead_events[1], experts_.ahead_stream));
            CUDA_CHECK(cudaStreamWaitEvent(device_.stream, experts_.ahead_events[1], 0));
            ahead_open_ = false;
        }
    } else {
        finish_impl(a, batch, finish, residual, logits);
    }
}

bool Forward::combine_mix_takes(const HyperConnectionParameters& p, std::int32_t T) const {
    // mix_takes_inject's choice of injection rows, and the combine's top-k.
    if (p.inject && p.inject->policy != p.down.policy) { return false; }
    return ops::hyper_connection_combine_mix_supported(
        p.down.weight, p.inject && p.combine ? &p.inject->weight : nullptr, p.up.weight, p.down.policy,
        dim(config_.hc.streams), dim(config_.hc.rank), T, dim(config_.moe.top_k));
}

template <class A>
Forward::LoopBuffers Forward::loop_buffers(A& a, std::int32_t columns) {
    if (!parameters_.loop) { return {}; }
    const std::int32_t W = dim(config_.residual_width());
    return {a.alloc(DType::BF16, {W, columns}), a.alloc(DType::BF16, {W, columns})};
}

template <class A>
void Forward::loop_before(A& a, std::uint32_t visit, Tensor& residual, const LoopBuffers& buffers, bool prompt) {
    if (!parameters_.loop) { return; }
    const LoopVisitParameters& step = parameters_.loop->visits.at(visit);
    if (!step.acts()) { return; }
    const cudaStream_t s          = device_.stream;
    const ops::LoopStackForm form = parameters_.loop->form;
    const std::int32_t T = residual.ne[1], W = dim(config_.residual_width());
    if constexpr (kRuns<A>) {
        // The anchor (the stack before the core), and the previous pass's output the entry replaces.
        if (step.anchor || step.entry) {
            const Tensor& target = step.anchor ? buffers.anchor : buffers.previous;
            CUDA_CHECK(cudaMemcpyAsync(target.data, residual.data, residual.bytes(), cudaMemcpyDeviceToDevice, s));
        }
    }
    // ops/loop.h: the loop Ops sum a call of more than 64 columns in another order than a narrower one. A decode or
    // verification call's width is its round's rows together, so it runs slices of at most 64 columns: each column's
    // bytes are a narrow call's whatever shares the round. A prompt call holds one request, and without
    // free-cache-resume (the reproducible route) its calls are the cold prefill's: resumes lie on the prefill-chunk
    // grid (ProgramImpl::resume_grid) and no request is paused for Replay (engine-architecture "Replay"), as for the
    // other prefill routes whose arithmetic follows the call's width. So it keeps the wide products, in slices of at
    // most kPromptSlice columns that bound the FP32 delta's workspace ([W, slice]: 32 MiB at 1,024).
    constexpr std::int32_t kStepSlice = 64, kPromptSlice = 1024;
    const std::int32_t kSlice = prompt ? kPromptSlice : kStepSlice;
    for (std::int32_t from = 0; from < T; from += kSlice) {
        const std::int32_t n = std::min(kSlice, T - from);
        Tensor x             = residual.slice(1, from, n);
        const Tensor previous = buffers.previous.slice(1, from, n);
        if (step.entry) {
            const LoopStackEntryParameters& e = *step.entry;
            if constexpr (kRuns<A>) {
                const Tensor anchor = buffers.anchor.slice(1, from, n);
                ops::loop_stack_entry(anchor, previous, form, e.state_norm, e.anchor_norm, e.down, e.up, e.state_gate,
                                      e.mix_gate, x, a, s);
            } else {
                plan_scratch(a, ops::loop_stack_entry_workspace_bytes(form, W, e.down.ne[1], n, n));
            }
        }
        if (step.mixer) {
            const LoopStackMixerParameters& m = *step.mixer;
            auto scope                        = a.scope();
            Tensor u     = a.alloc(DType::FP32, {m.down.down.ne[1], n});
            Tensor stats = a.alloc(DType::FP32, {form.streams * n});
            if constexpr (kRuns<A>) {
                ops::loop_stack_mix_project(previous, form.streams, std::span<const ops::LoopMixDown>(&m.down, 1), u,
                                            stats, s);
                ops::loop_stack_mix_apply(x, u, 0, m.up, m.kappa, m.gamma, form, a, s);
            } else {
                (void)u, (void)stats;
                plan_scratch(a, ops::loop_stack_mix_apply_workspace_bytes(form, W, n, n));
            }
        }
    }
}

const LoraSite* Forward::lora_site_of(std::span<const LowRankTarget> targets) {
    const LoraSite* site = nullptr;
    for (const LowRankTarget& t : targets) {
        if (!t.update->has_value()) { continue; }
        if ((*t.update)->site == nullptr || (site != nullptr && (*t.update)->site != site)) {
            throw std::logic_error("Qwen4 LoRA: a call's targets are one site's modules");
        }
        site = (*t.update)->site;
    }
    return site;
}

ops::LoraShrinkWeight Forward::lora_call_weight(const LoraSite& site) const {
    auto weight = site.a;
    if (parameters_.model.options().dynamic_lora && cut_call_ == CutCall::Switched) { weight.lanes = lora_lanes_; }
    return weight;
}

template <class A>
Tensor Forward::lora_shrink_site(A& a, const Tensor& x, const LoraSite& site, cudaStream_t s) {
    // U over the call's every column: lora_shrink's bits for a column do not depend on the call's width or the column's
    // place in it (no slices).
    Tensor u = a.alloc(DType::BF16, {site.a.rows, x.ne[1]});
    if constexpr (kRuns<A>) {
        ops::lora_shrink(x, lora_call_weight(site), u, s);
    } else {
        (void)s;
    }
    return u;
}

void Forward::lora_add_terms(const Tensor& u, const LoraSite& site, std::span<const LowRankTarget> targets,
                             cudaStream_t s) {
    const std::int32_t T = u.ne[1];
    // One launch per output type and eight targets (one rank: the site's).
    for (const bool fp32 : {false, true}) {
        ops::LoraTermArgs args{};
        args.columns  = T;
        args.rank     = site.rank;
        args.fp32_out = fp32;
        for (const LowRankTarget& t : targets) {
            if (!t.update->has_value() || (t.destination.dtype == DType::FP32) != fp32) { continue; }
            const LowRankUpdate& m  = **t.update;
            const Tensor& y         = t.destination;
            const std::int64_t elem = fp32 ? 4 : 2;
            if (m.site != &site || (!fp32 && y.dtype != DType::BF16) || y.ne[0] != m.rows || y.ne[1] != T ||
                y.nb[1] % elem != 0) {
                throw std::logic_error("Qwen4 LoRA: a term's destination is not its rows over the call's columns");
            }
            args.targets[args.count++] = {.b        = static_cast<const std::uint16_t*>(m.b),
                                          .u        = static_cast<const std::uint16_t*>(u.data) + m.u_offset,
                                          .y        = y.data,
                                          .rows     = m.rows,
                                          .y_stride = static_cast<std::int32_t>(y.nb[1] / elem),
                                          .scale    = m.gate.scale,
                                          .u_stride = site.a.rows};
            if (args.count == ops::kMaxLoraTermTargets) {
                ops::lora_term_add(args, s);
                args.count = 0;
            }
        }
        if (args.count != 0) { ops::lora_term_add(args, s); }
    }
}

std::optional<ops::LoraAddend> Forward::lora_parent(const Tensor& u, std::span<const LoraPart> parts) {
    ops::LoraAddend addend{};
    const LowRankUpdate* first = nullptr;
    std::int32_t row = 0, parent_base = 0;
    for (const LoraPart& part : parts) {
        const LowRankUpdate* m = part.update->has_value() ? &**part.update : nullptr;
        if (m != nullptr && m->site == nullptr) { return std::nullopt; } // the lossless route's module
        if (m != nullptr) {
            // The parts' rows are their B rows' order in the site's parent block: one base for every part.
            if (first == nullptr) {
                first       = m;
                parent_base = m->parent_row - row;
                addend.b    = static_cast<const std::uint16_t*>(m->b) -
                           static_cast<std::int64_t>(m->parent_row - parent_base) * m->site->rank;
            } else if (m->site != first->site || m->parent_row - row != parent_base) {
                return std::nullopt; // not the site's B rows in order (rows not multiples of 16): composed
            }
        }
        const std::int32_t offset = m != nullptr ? m->u_offset : -1;
        const float scale         = m != nullptr ? m->gate.scale : 0.0F;
        row += part.rows;
        ops::LoraSegment* last = addend.segments > 0 ? &addend.segment[static_cast<std::size_t>(addend.segments - 1)]
                                                     : nullptr;
        if (last != nullptr && last->u_offset == offset && (offset < 0 || last->scale == scale)) {
            last->row_end = row;
        } else {
            if (addend.segments == static_cast<std::int32_t>(addend.segment.size())) { return std::nullopt; }
            addend.segment[static_cast<std::size_t>(addend.segments++)] = {row, offset, scale};
        }
    }
    if (first == nullptr) { return std::nullopt; }
    addend.rank   = first->site->rank;
    addend.u      = u.data;
    addend.u_rows = u.ne[0];
    return addend;
}

template <class A>
void Forward::project_output(A& a, const Tensor& x, const LinearParameters& p, Tensor& y,
                             const std::optional<LowRankUpdate>* lora, const std::optional<LowRankUpdate>* loop,
                             cudaStream_t s) {
    const bool adapted = lora != nullptr && lora->has_value() && (*lora)->site != nullptr;
    if (adapted && !eager_chunk_ && x.ne[1] <= kInvariantCallColumns && !p.is_ggml() &&
        ops::linear_lora_supported(p.weight, x.ne[1], p.policy, dense_routes())) {
        auto scope                  = a.scope();
        const Tensor u              = lora_shrink_site(a, x, *(*lora)->site, s);
        const LoraPart parts[]      = {{lora, y.ne[0]}};
        const std::optional<ops::LoraAddend> term = lora_parent(u, parts);
        if (!term) { throw std::logic_error("Qwen4 LoRA: an output projection's module is not its parent's term"); }
        if constexpr (kRuns<A>) {
            ops::linear(x, p.weight, y, p.policy, a, s, dense_routes(), &*term);
        } else {
            (void)y;
            plan_scratch(a, ops::linear_workspace_capacity_bytes(p.weight.qtype, p.weight.n, p.weight.k, p.policy,
                                                                 x.ne[1], x.ne[1], dense_routes()));
        }
    } else if (adapted && !p.is_ggml() &&
               ops::linear_lora_rounded_supported(p.weight, x.ne[1], p.policy, dense_routes(), (*lora)->site->rank)) {
        // A prompt call on q8-dual-int8's route (out_proj, o_proj) or the staging ring's (the shared expert's down from
        // 2,048 columns): the term after the rounding in the projection's epilogue (linear_lora_rounded: the bits of
        // the projection and lora_add_terms, without the term's pass over y).
        auto scope             = a.scope();
        const Tensor u         = lora_shrink_site(a, x, *(*lora)->site, s);
        const LoraPart parts[] = {{lora, y.ne[0]}};
        const std::optional<ops::LoraAddend> term = lora_parent(u, parts);
        if (!term) { throw std::logic_error("Qwen4 LoRA: an output projection's module is not its parent's term"); }
        if constexpr (kRuns<A>) {
            ops::linear_lora_rounded(x, p.weight, y, p.policy, a, s, dense_routes(), *term);
        } else {
            plan_scratch(a, ops::linear_workspace_capacity_bytes(p.weight.qtype, p.weight.n, p.weight.k, p.policy,
                                                                 x.ne[1], x.ne[1], dense_routes()));
        }
    } else {
        project(x, p, y, a, s, dense_routes());
        if (adapted) {
            const LowRankTarget targets[] = {{lora, y}};
            lora_terms(a, x, targets, s);
        }
    }
    if (loop != nullptr && loop->has_value()) {
        const LowRankTarget targets[] = {{loop, y}};
        low_rank(a, x, targets, s);
    }
}

template <class A>
void Forward::lora_terms(A& a, const Tensor& x, std::span<const LowRankTarget> targets, cudaStream_t s) {
    const LoraSite* site = lora_site_of(targets);
    if (site == nullptr) { return; }
    auto scope     = a.scope();
    const Tensor u = lora_shrink_site(a, x, *site, s);
    if constexpr (kRuns<A>) { lora_add_terms(u, *site, targets, s); }
}

template <class A>
void Forward::low_rank(A& a, const Tensor& x, std::span<const LowRankTarget> targets, cudaStream_t s) {
    // A --lora adapter's modules on the fast routes: their site's shrink and terms.
    for (const LowRankTarget& t : targets) {
        if (!t.update->has_value()) { continue; }
        if ((*t.update)->site != nullptr) {
            lora_terms(a, x, targets, s);
            return;
        }
        break;
    }
    constexpr std::size_t kMaxTargets = 8;
    constexpr std::int32_t kMaxRank   = 128; // ops::lowrank_project's product
    if (targets.size() > kMaxTargets) { throw std::logic_error("Qwen4 low-rank: too many targets"); }
    // loop_before's slices: 64 columns in decode and verification calls, wide ones in a prompt call.
    const std::int32_t T = x.ne[1], kSlice = eager_chunk_ ? 1024 : 64;
    // The targets in order, in groups whose distinct downs (q_proj's query and gate updates share one) fit one product:
    // at most four downs and 128 rank rows (a loop's q, k and v downs of rank above 42 may not). Each group is one
    // product and its expansions.
    std::size_t begin = 0;
    while (begin < targets.size()) {
        std::array<Tensor, ops::kLowRankMaximumDowns> downs{};
        std::array<std::int32_t, kMaxTargets> offsets{};
        std::size_t count = 0, end = begin;
        std::int32_t rank = 0;
        for (; end < targets.size(); ++end) {
            if (!targets[end].update->has_value()) { continue; }
            const Tensor& down = (*targets[end].update)->down;
            std::size_t j      = 0;
            std::int32_t first = 0;
            for (; j < count && downs[j].data != down.data; ++j) { first += downs[j].ne[1]; }
            if (j == count) {
                if (count == downs.size() || rank + down.ne[1] > kMaxRank) {
                    if (count == 0) { throw std::logic_error("Qwen4 low-rank: a down's rank exceeds one product"); }
                    break;
                }
                downs[count++] = down;
                rank += down.ne[1];
            }
            offsets[end] = first;
        }
        if (count == 0) { return; }
        for (std::int32_t from = 0; from < T; from += kSlice) {
            const std::int32_t n = std::min(kSlice, T - from);
            auto scope           = a.scope();
            Tensor u             = a.alloc(DType::FP32, {rank, n});
            if constexpr (kRuns<A>) {
                ops::lowrank_project(x.slice(1, from, n), std::span<const Tensor>(downs.data(), count), u, s);
                // One expansion launch per destination dtype, rank (one R a launch) and four targets.
                std::array<Tensor, kMaxTargets> slices{};
                std::array<bool, kMaxTargets> done{};
                for (std::size_t first = begin; first < end; ++first) {
                    if (done[first] || !targets[first].update->has_value()) { continue; }
                    const DType dtype       = targets[first].destination.dtype;
                    const std::int32_t step = (*targets[first].update)->up.ne[0];
                    std::array<ops::LowRankExpansion, ops::kLowRankMaximumExpansions> list{};
                    std::size_t listed = 0;
                    for (std::size_t i = first; i < end; ++i) {
                        if (done[i] || !targets[i].update->has_value() || targets[i].destination.dtype != dtype ||
                            (*targets[i].update)->up.ne[0] != step) {
                            continue;
                        }
                        done[i]        = true;
                        slices[i]      = targets[i].destination.slice(1, from, n);
                        list[listed++] = {.rank_offset = offsets[i],
                                          .up          = (*targets[i].update)->up,
                                          .gate        = (*targets[i].update)->gate,
                                          .destination = &slices[i]};
                        if (listed == list.size()) {
                            ops::lowrank_expand_add(u, std::span<const ops::LowRankExpansion>(list.data(), listed), s);
                            listed = 0;
                        }
                    }
                    if (listed != 0) {
                        ops::lowrank_expand_add(u, std::span<const ops::LowRankExpansion>(list.data(), listed), s);
                    }
                }
            } else {
                (void)u, (void)s, (void)offsets;
            }
        }
        begin = end;
    }
}

template <class A>
void Forward::split_state(A& a, std::uint32_t visit, const ForwardBatch* batch, const CallShape& shape,
                          const Tensor& xa, const Tensor* xa_a8) {
    const LoopConfig& loop    = *config_.loop;
    const std::uint32_t layer = loop.visits.at(visit).layer;
    if (layer < loop.core_begin || layer >= loop.core_end) { return; }
    if constexpr (!kRuns<A>) {
        // The K/V-only calls allocate on top of the mixer's output (still live in the layer's scope): plan them as
        // they run. The Gated DeltaNet copies allocate nothing.
        (void)batch;
        if (config_.layer_types.at(visit) != MixerKind::Gdn) {
            for (std::uint32_t pass = 1; pass < loop.passes; ++pass) {
                const std::uint32_t later = visit + pass * loop.core_layers();
                auto scope                = a.scope();
                (void)attention_impl(a, std::get<AttentionParameters>(parameters_.layers.at(later).mixer), xa, nullptr,
                                     AttentionShape{.batch   = shape.batch,
                                                    .width   = shape.width,
                                                    .kv_only = true,
                                                    .storage = storage_},
                                     xa_a8);
            }
        }
    } else {
        const cudaStream_t s       = device_.stream;
        const bool gdn             = config_.layer_types.at(visit) == MixerKind::Gdn;
        const std::uint32_t source = config_.compact_layer_indices.at(visit);
        if (gdn && batch->host_slots.empty()) { throw std::invalid_argument("Qwen4 prompt split: missing host slot"); }
        // apply_loop's order: the core's pass p visit of a layer lies p core lengths after its pass-0 visit.
        for (std::uint32_t pass = 1; pass < loop.passes; ++pass) {
            const std::uint32_t later  = visit + pass * loop.core_layers();
            const std::uint32_t target = config_.compact_layer_indices.at(later);
            if (gdn) {
                const std::int32_t slot = batch->host_slots[0];
                const std::pair<Tensor, Tensor> copies[] = {
                    {state_.gdn->conv_slot(source, slot), state_.gdn->conv_slot(target, slot)},
                    {state_.gdn->recurrent_slot(source, slot), state_.gdn->recurrent_slot(target, slot)}};
                for (const auto& [from, to] : copies) {
                    CUDA_CHECK(cudaMemcpyAsync(to.data, from.data, from.bytes(), cudaMemcpyDeviceToDevice, s));
                }
                continue;
            }
            auto scope = a.scope();
            const AttentionCall call{.layer            = kv_.layers.at(target),
                                     .tails            = state_.qsa_tails.at(target),
                                     .key_records      = Tensor{},
                                     .update_tails     = true,
                                     .kv_only          = true,
                                     .positions        = batch->positions,
                                     .rope_positions   = batch->rope_positions,
                                     .block_start_rope = batch->block_start_rope,
                                     .slots            = batch->slots,
                                     .table_rows       = batch->table_rows,
                                     .batch            = batch->batch,
                                     .width            = batch->width,
                                     .context_bound    = batch->context_bound};
            (void)attention_impl(a, std::get<AttentionParameters>(parameters_.layers.at(later).mixer), xa, &call,
                                 attention_shape(call), xa_a8);
        }
    }
}

void Forward::run_split(const ForwardBatch& head, const ForwardBatch& tail, Tensor& logits,
                        const Tensor& draft_features, const std::function<void(std::uint32_t)>& at_split) {
    if (parameters_.loop) { throw std::logic_error("Qwen4 forward: a loop adapter runs no pair call"); }
    for (const ForwardBatch* chunk : {&head, &tail}) {
        if (config_.lossless || chunk->batch != 1 || chunk->verify != nullptr || chunk->mtp_chunk != nullptr ||
            chunk->stream || chunk->decode_round || chunk->residual_out.data != nullptr ||
            chunk->draft_features.data != nullptr) {
            throw std::invalid_argument("Qwen4 forward: a pair call takes two plain one-row prefill chunks");
        }
    }
    // Each chunk's steps run as its own call's would: eager or not by its own width (check_call).
    const bool head_eager = check_call(head, nullptr);
    const bool tail_eager = check_call(tail, &logits);
    if (!head_eager || !tail_eager) {
        throw std::invalid_argument("Qwen4 forward: a pair call's chunks are prefill chunks of two or more columns");
    }
    eager_chunk_ = true;
    cut_call_    = cut_call_for(head, true); // one lane: its tail's state too
    if (parameters_.model.options().dynamic_lora && cut_call_ == CutCall::Switched) {
        throw std::logic_error("Qwen4: paired LoRA prefill needs a known lane");
    }
    work_.reset();
    run_split_impl(work_, &head, &tail, call_shape(head), call_shape(tail), logits, draft_features, &at_split);
}

// Both chunks are eager (run_split checks it), so eager_chunk_ stays set throughout.
template <class A>
void Forward::run_split_impl(A& a, const ForwardBatch* head, const ForwardBatch* tail, const CallShape& head_shape,
                             const CallShape& tail_shape, Tensor& logits, const Tensor& draft_features,
                             const std::function<void(std::uint32_t)>* at_split) {
    const std::int32_t T0 = head_shape.width, T1 = tail_shape.width, T = T0 + T1;
    const std::int32_t H = dim(config_.hidden_size), S = dim(config_.hc.streams);
    const std::uint32_t L = config_.num_hidden_layers;
    Tensor residual = a.alloc(DType::BF16, {dim(config_.residual_width()), T});
    Tensor xm       = a.alloc(DType::BF16, {H, T});
    Tensor inject   = a.alloc(DType::FP32, {S, T});
    Tensor residual_head = residual.slice(1, 0, T0), residual_tail = residual.slice(1, T0, T1);
    Tensor xm_head = xm.slice(1, 0, T0), xm_tail = xm.slice(1, T0, T1);
    Tensor inject_head = inject.slice(1, 0, T0), inject_tail = inject.slice(1, T0, T1);
    embed_impl(a, head, residual_head);
    embed_impl(a, tail, residual_tail);
    // A drafter tapping mixer inputs takes the call's last columns from each chunk's mixer inputs.
    const bool mixer_taps = draft_features.data != nullptr && taps_mixer_inputs();
    const std::int32_t nf = mixer_taps ? draft_features.ne[1] : 0;
    const MixerCapture head_capture{draft_features, T - nf, 0}, tail_capture{draft_features, T - nf, T0};
    for (std::uint32_t l = 0; l < L; ++l) {
        layer_mixer_impl(a, l, head, head_shape, residual_head, xm_head, inject_head, mixer_taps ? &head_capture : nullptr);
        if constexpr (kRuns<A>) { (*at_split)(l); }
        layer_mixer_impl(a, l, tail, tail_shape, residual_tail, xm_tail, inject_tail, mixer_taps ? &tail_capture : nullptr);
        // One MoE over both chunks: its routing, routed experts and combine act column by column, and its router and
        // shared expert, whose routes go by width (a Q8 projection is SIMT to 8 columns and tensor-core beyond), run
        // on each chunk on their own, so every column has its own call's bits. The last layer's runs over the tail's
        // trailing columns alone where the tail's own call would trim it (YC-01; its dense shared expert over the tail
        // chunk, as that call runs it): no other final residual is read.
        const std::int32_t kept = l + 1 == L && tail_shape.trim_last_layer ? last_layer_kept(T1) : 0;
        if (kept > 0) {
            const Tensor xm_kept     = xm.slice(1, T - kept, kept);
            const Tensor inject_kept = inject.slice(1, T - kept, kept);
            Tensor residual_kept     = residual.slice(1, T - kept, kept);
            layer_moe_impl(a, l, tail, tail_shape, xm_kept, inject_kept, residual_kept, -1, T - kept, CallChunks{},
                           TrimmedCall{.shared = &xm_tail, .routes = &xm, .routes_chunk = T0});
        } else {
            layer_moe_impl(a, l, tail, tail_shape, xm, inject, residual, -1, 0, CallChunks{{T0, T1}, 2});
        }
        if constexpr (kRuns<A>) {
            if (draft_features.data != nullptr) {
                const std::int32_t n = draft_features.ne[1];
                if (n > T) { throw std::invalid_argument("Qwen4 forward: DFlash2 features exceed the pair call"); }
                capture_draft_features(l, residual.slice(1, T - n, n), draft_features);
            }
        }
    }
    if constexpr (kRuns<A>) {
        finish_impl(a, head, finish_shape(*head, nullptr), residual_head, nullptr, mixer_taps ? &head_capture : nullptr);
        (*at_split)(L);
        finish_impl(a, tail, finish_shape(*tail, &logits), residual_tail, &logits, mixer_taps ? &tail_capture : nullptr);
    } else {
        (void)draft_features, (void)at_split;
        finish_impl(a, head, FinishShape{}, residual_head, nullptr);
        finish_impl(a, tail, FinishShape{.logit_columns = 1}, residual_tail, &logits);
    }
}

bool Forward::routes_by_width(std::int32_t columns) {
    // As a prefill call decides (ggml-bf16-prefill's wide tiles are a prefill route: dense_routes), whatever call ran
    // last; the forward's own flag comes back after it.
    struct EagerScope {
        bool& flag;
        bool saved;
        ~EagerScope() { flag = saved; }
    } eager{eager_chunk_, std::exchange(eager_chunk_, true)};
    return std::any_of(parameters_.layers.begin(), parameters_.layers.end(),
                       [&](const BlockParameters& block) { return trimmed_routes(block.moe, columns); });
}

// Every chunk is eager (checked below), so eager_chunk_ stays set throughout. The program keeps a joint call within
// its static arena's columns, which the workspace formula covers as a chunk-major call of that width.
void Forward::run_joint(std::span<const ForwardBatch> chunks, std::span<const std::int32_t> logit_columns,
                        Tensor& logits, const Tensor& draft_features,
                        const std::function<void(std::size_t, std::uint32_t)>& after) {
    const std::size_t n = chunks.size();
    if (parameters_.loop) { throw std::logic_error("Qwen4 forward: a loop adapter runs no joint call"); }
    if (config_.lossless || n < 2 || n > static_cast<std::size_t>(kMaxCallChunks) || logit_columns.size() != n) {
        throw std::invalid_argument("Qwen4 forward: a joint call takes 2 to 16 chunks, each with its logit column");
    }
    CallChunks call_chunks;
    std::vector<CallShape> shapes;
    std::vector<Tensor> chunk_logits(n);
    std::int32_t T = 0;
    for (std::size_t c = 0; c < n; ++c) {
        const ForwardBatch& chunk = chunks[c];
        if (chunk.batch != 1 || chunk.verify != nullptr || chunk.mtp_chunk != nullptr || chunk.stream ||
            chunk.decode_round || chunk.trim_last_layer || chunk.residual_out.data != nullptr ||
            chunk.draft_features.data != nullptr || chunk.vision != nullptr || chunk.ngram_gate != nullptr ||
            !chunk.hidden_columns.empty()) {
            throw std::invalid_argument("Qwen4 forward: a joint call takes plain one-row prefill chunks");
        }
        const std::int32_t column = logit_columns[c];
        if (column >= logits.ne[1]) { throw std::invalid_argument("Qwen4 forward: a joint call's logit column is past its logits"); }
        if (column >= 0) { chunk_logits[c] = logits.slice(1, column, 1); }
        // Each chunk's steps run as its own call's would: eager by its own width (check_call).
        if (!check_call(chunk, column >= 0 ? &chunk_logits[c] : nullptr)) {
            throw std::invalid_argument("Qwen4 forward: a joint call's chunks are prefill chunks of two or more columns");
        }
        shapes.push_back(call_shape(chunk));
        call_chunks.widths[c] = chunk.width;
        T += chunk.width;
    }
    call_chunks.count = static_cast<std::int32_t>(n);
    if (draft_features.data != nullptr && draft_features.ne[1] > T) {
        throw std::invalid_argument("Qwen4 forward: DFlash2 features exceed the joint call");
    }
    eager_chunk_ = true;
    // --dynamic-ablation: the Program groups only lanes of one cut state (the joint MoE injects every chunk's columns).
    cut_call_ = cut_call_for(chunks[0], true);
    for (std::size_t c = 1; c < n; ++c) {
        if (cut_call_for(chunks[c], true) != cut_call_ || cut_call_ == CutCall::Switched) {
            throw std::invalid_argument("Qwen4 forward: a joint call's lanes differ in their --dynamic-ablation cut");
        }
    }
    work_.reset();
    const std::int32_t H = dim(config_.hidden_size), S = dim(config_.hc.streams);
    const std::uint32_t L = config_.num_hidden_layers;
    Tensor residual = work_.alloc(DType::BF16, {dim(config_.residual_width()), T});
    Tensor xm       = work_.alloc(DType::BF16, {H, T});
    Tensor inject   = work_.alloc(DType::FP32, {S, T});
    std::vector<Tensor> residuals, xms, injects;
    // A drafter tapping mixer inputs takes the call's last columns from each chunk's mixer inputs.
    const bool mixer_taps = draft_features.data != nullptr && taps_mixer_inputs();
    std::vector<MixerCapture> captures;
    for (std::int32_t c = 0, from = 0; c < static_cast<std::int32_t>(n); from += chunks[c].width, ++c) {
        residuals.push_back(residual.slice(1, from, chunks[c].width));
        xms.push_back(xm.slice(1, from, chunks[c].width));
        injects.push_back(inject.slice(1, from, chunks[c].width));
        captures.push_back(MixerCapture{draft_features, mixer_taps ? T - draft_features.ne[1] : 0, from});
        embed_impl(work_, &chunks[c], residuals.back());
    }
    for (std::uint32_t l = 0; l < L; ++l) {
        for (std::size_t c = 0; c < n; ++c) {
            layer_mixer_impl(work_, l, &chunks[c], shapes[c], residuals[c], xms[c], injects[c],
                             mixer_taps ? &captures[c] : nullptr);
            after(c, l);
        }
        // The last chunk's batch carries the call's flags (no stream, no trim, a prefill call); the MoE reads no other.
        layer_moe_impl(work_, l, &chunks[n - 1], shapes[n - 1], xm, inject, residual, -1, 0, call_chunks);
        if (draft_features.data != nullptr) {
            const std::int32_t f = draft_features.ne[1];
            capture_draft_features(l, residual.slice(1, T - f, f), draft_features);
        }
    }
    for (std::size_t c = 0; c < n; ++c) {
        Tensor* out = logit_columns[c] >= 0 ? &chunk_logits[c] : nullptr;
        finish_impl(work_, &chunks[c], finish_shape(chunks[c], out), residuals[c], out,
                    mixer_taps ? &captures[c] : nullptr);
    }
}

void Forward::embed(const ForwardBatch& batch, Tensor& residual) { embed_impl(work_, &batch, residual); }

template <class A>
void Forward::embed_impl(A& a, const ForwardBatch* batch, Tensor& residual) {
    const std::int32_t T = residual.ne[1], H = dim(config_.hidden_size);
    auto scope = a.scope();
    Tensor x0  = a.alloc(DType::BF16, {H, T});
    if constexpr (kRuns<A>) {
        const cudaStream_t s = device_.stream;
        if (batch->embedded.data != nullptr) {
            if (batch->embedded.ne[0] != H || batch->embedded.ne[1] != T) {
                throw std::logic_error("Qwen4 forward: the gathered embeddings do not match the call");
            }
            x0 = batch->embedded;
        } else {
            embed_tokens(batch->ids, parameters_.token_embedding, x0, s, experts_.error);
        }
        if (EmbeddingLora adapted = stock_lora_call() ? parameters_.always_embedding_lora : parameters_.embedding_lora; adapted.present()) {
            if (batch->ids.data == nullptr || batch->ids.numel() != T) { throw std::logic_error("Qwen4 forward: the embedding's LoRA term needs the call's token ids"); }
            if (parameters_.model.options().dynamic_lora && cut_call_ == CutCall::Switched) { adapted.lanes = lora_lanes_; }
            add_embedding_lora(adapted, batch->ids, x0, a, s);
        }
        if (batch->vision != nullptr && batch->vision->columns.data != nullptr) {
            ops::scatter(batch->vision->embeddings, batch->vision->columns, x0, s);
        }
        ops::hyper_connection_expand(x0, dim(config_.hc.streams), residual, s);
        if (batch->embedded_consumed != nullptr) { batch->embedded_consumed->record(s); }
        if (gpu_steps::enabled()) { gpu_steps::mark(s, "the embedding"); }
    } else {
        (void)batch;
        if (const EmbeddingLora& e = parameters_.embedding_lora; e.present()) { plan_scratch(a, token_lora_workspace_bytes(std::max(e.rank, e.always.rank), T)); }
    }
}

Forward::CutCall Forward::cut_call_for(const ForwardBatch& batch, bool eager) const {
    if (lane_cut_device_ == nullptr || (!parameters_.ablate && !parameters_.model.options().dynamic_lora)) { return CutCall::Always; }
    if (!eager || batch.host_slots.empty()) { return CutCall::Switched; }
    std::size_t cut = 0;
    for (const std::int32_t slot : batch.host_slots) { cut += lane_cut_host_[slot] != 0 ? 1U : 0U; }
    return cut == 0 ? CutCall::None : cut == batch.host_slots.size() ? CutCall::All : CutCall::Switched;
}

ops::DirectionCut Forward::ablate_cut(std::uint32_t layer, AblateParameters::Lane lane, const ForwardBatch* batch) const {
    ops::DirectionCut cut = parameters_.ablate_cut(layer, lane);
    if (!cut.active() || cut_call_ == CutCall::Always || cut_call_ == CutCall::All) { return cut; }
    if (cut_call_ == CutCall::None) { return {}; }
    if (batch == nullptr || batch->slots.data == nullptr) {
        throw std::logic_error("Qwen4 forward: a switched --dynamic-ablation cut needs its call's slots");
    }
    cut.lane_on = lane_cut_device_;
    cut.slots   = static_cast<const std::int32_t*>(batch->slots.data);
    cut.width   = batch->width;
    return cut;
}

void Forward::inject_lane(const Tensor& y, std::uint32_t layer, AblateParameters::Lane lane, const Tensor& inject,
                          Tensor& residual, cudaStream_t stream, const ForwardBatch* batch) const {
    if (const ops::DirectionCut cut = ablate_cut(layer, lane, batch); cut.active()) {
        ops::hyper_connection_cut_inject(y, cut, inject, residual, stream);
    } else {
        ops::hyper_connection_inject(y, inject, residual, stream);
    }
}

void Forward::layer(std::uint32_t layer, const ForwardBatch& batch, Tensor& residual, const ForwardTap* tap) {
    layer_impl(work_, layer, &batch, call_shape(batch), residual, tap);
}

template <class A>
void Forward::layer_impl(A& a, std::uint32_t layer, const ForwardBatch* batch, const CallShape& shape, Tensor& residual,
                         const ForwardTap* tap) {
    const cudaStream_t s = device_.stream;
    const std::int32_t T = residual.ne[1];
    const auto& block    = parameters_.layers[layer];
    if constexpr (kRuns<A>) {
        wait_layer(*batch, layer);
        if (config_.lossless) {
            if (tap != nullptr) { throw std::invalid_argument("Qwen4 forward: the lossless route takes no taps"); }
            check_lossless_call(*batch);
            try {
                lossless_layer(layer, *batch, residual);
            } catch (const std::exception&) {
                runtime::rethrow_with_context("qwen4/layers/" + std::to_string(layer) + ": ");
            }
            return;
        }
    }
    // The visit's low-rank updates for its mixer and MoE (Forward::updates_), cleared when the layer ends.
    struct UpdatesScope {
        const LowRankUpdates*& updates;
        ~UpdatesScope() { updates = nullptr; }
    } updates_scope{updates_};
    const LowRankUpdates* const visit_updates =
        parameters_.loop && parameters_.loop->visits.at(layer).updates ? &*parameters_.loop->visits.at(layer).updates
                                                                       : nullptr;
    try {
        auto scope = a.scope();
        if constexpr (kRuns<A>) { weights_ahead(layer, T); }
        if (block.ple) { ple_impl(a, *block.ple, residual, batch, shape); }
        Tensor inject = carry_.enabled ? carry_.inject : a.alloc(DType::FP32, {dim(config_.hc.streams), T});
        Tensor xa_a8;
        Tensor xa;
        if constexpr (kRuns<A>) {
            if (carry_.pending) {
                // The previous layer's MoE combine (its moe_impl left it for this mix, which takes it: combine_mix_takes):
                // formed in the mix's norm, `inject` holding its coefficients until the norm writes this mix's own.
                carry_.pending = false;
                const HyperConnectionParameters& p = block.attn_hc;
                xa                                 = a.alloc(DType::BF16, {dim(config_.hidden_size), T});
                ops::hyper_connection_combine_mix(carry_.moe, inject, residual, p.norm, p.down.weight,
                                                  p.inject && p.combine ? &p.inject->weight : nullptr, p.up.weight,
                                                  p.down.policy, dim(config_.hc.streams), dim(config_.hc.rank),
                                                  config_.rms_norm_eps, xa, p.combine ? &inject : nullptr, a, device_.stream,
                                                  hc_routes());
            } else {
                xa = mix_mixer_input_impl(a, block, residual, inject, xa_a8);
            }
        } else {
            xa = mix_mixer_input_impl(a, block, residual, inject, xa_a8);
        }
        if constexpr (kRuns<A>) {
            // xa is the output of visit layer - 1 (in a prompt-split call, of the stored layer it stands for).
            if (layer > 0) { capture_hidden(*batch, tap_visit(layer - 1), xa); }
            if (batch->draft_features.data != nullptr && layer > 0) {
                const std::int32_t n = batch->draft_features.ne[1];
                capture_mixer_input(tap_visit(layer - 1) + 1, xa, MixerCapture{batch->draft_features, T - n, 0});
            }
        }
        updates_      = visit_updates;
        std::optional<MixerCapture> features;
        if constexpr (kRuns<A>) {
            if (batch->draft_features.data != nullptr) {
                features = MixerCapture{batch->draft_features, T - batch->draft_features.ne[1], 0};
            }
        }
        Tensor y = mixer_impl(a, layer, batch, shape, xa, xa_a8.data != nullptr ? &xa_a8 : nullptr,
                              features ? &*features : nullptr);
        updates_      = nullptr;
        if (split_call_) { split_state(a, layer, batch, shape, xa, xa_a8.data != nullptr ? &xa_a8 : nullptr); }
        // The attention half's inject, then the MLP half's mix (on its prefill route one Op injects and forms the
        // mix's norm). One fused Op folding the inject into the mixer's reads (candidates §7.3 D6) measured flat
        // (removed 2026-10-28).
        Tensor xm = inject_mix_impl(a, y, layer, block.mlp_hc, inject, residual, batch, nullptr);
        if constexpr (kRuns<A>) {
            if (layer + 1 == config_.num_hidden_layers) { capture_hidden(*batch, layer, xm); }
            note_step(layer, config_.layer_types[layer] == MixerKind::Gdn ? "recurrence" : "attention");
        }
        // YC-01: the last layer's MoE over the trailing columns whose final residuals are read (their logits). The
        // mix stays whole: a layer walk mixes each chunk whole too, and its MoE then takes the same columns.
        // A visit with low-rank updates (a coda reaching the last layer) keeps its whole MoE: the trimmed call's
        // reference router and shared expert would run without them.
        const std::int32_t kept = tap == nullptr && visit_updates == nullptr && shape.trim_last_layer &&
                                          layer + 1 == config_.num_hidden_layers
                                      ? last_layer_kept(T)
                                      : 0;
        Tensor ym;
        updates_ = visit_updates;
        if (kept > 0) {
            Tensor xm_kept       = xm.slice(1, T - kept, kept);
            Tensor inject_kept   = inject.slice(1, T - kept, kept);
            Tensor residual_kept = residual.slice(1, T - kept, kept);
            // The dense shared expert over the whole call, as the untrimmed call runs it.
            (void)moe_impl(a, block.moe, xm_kept, layer, nullptr, batch, shape, -1, &inject_kept, &residual_kept, T - kept,
                           nullptr, CallChunks{}, TrimmedCall{.shared = &xm, .routes = &xm});
        } else {
            // The combine injects its output directly unless a tap records it.
            const bool fused_inject = tap == nullptr || tap->moe_outputs == nullptr;
            ym = moe_impl(a, block.moe, xm, layer,
                          tap != nullptr && tap->routes != nullptr ? &tap->routes->at(layer) : nullptr, batch, shape, -1,
                          fused_inject ? &inject : nullptr, fused_inject ? &residual : nullptr, 0, &residual, CallChunks{});
            if constexpr (kRuns<A>) {
                // A tap records ym as the MoE formed it, before any --ablate cut.
                if (!fused_inject) { inject_lane(ym, layer, AblateParameters::Lane::Mlp, inject, residual, s, batch); }
            }
        }
        updates_ = nullptr;
        if constexpr (kRuns<A>) {
            note_step(layer, "experts");
            if (tap != nullptr) {
                const std::pair<std::vector<Tensor>*, const Tensor*> copies[] = {
                    {tap->mixer_inputs, &xa}, {tap->mixer_outputs, &y}, {tap->moe_inputs, &xm}, {tap->moe_outputs, &ym}};
                for (const auto& [targets, source] : copies) {
                    if (targets != nullptr &&
                        cudaMemcpyAsync(targets->at(layer).data, source->data, source->bytes(),
                                        cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
                        throw std::runtime_error("Qwen4 forward: block tap copy failed");
                    }
                }
            }
        }
    } catch (const std::exception&) {
        runtime::rethrow_with_context("qwen4/layers/" + std::to_string(layer) + ": ");
    }
    if constexpr (kRuns<A>) {
        if (batch->draft_features.data != nullptr) {
            const std::int32_t n = batch->draft_features.ne[1];
            if (n > T) { throw std::invalid_argument("Qwen4 forward: DFlash2 features exceed the call"); }
            capture_draft_features(tap_visit(layer), residual.slice(1, T - n, n), batch->draft_features);
        }
        if (tap != nullptr && tap->residuals != nullptr) {
            Tensor& copy = tap->residuals->at(layer);
            if (cudaMemcpyAsync(copy.data, residual.data, residual.bytes(), cudaMemcpyDeviceToDevice, s) !=
                cudaSuccess) {
                throw std::runtime_error("Qwen4 forward: residual tap copy failed");
            }
        }
    } else {
        (void)s;
    }
}

void Forward::capture_hidden(const ForwardBatch& batch, std::uint32_t visit, const Tensor& x) {
    if (batch.hidden_columns.empty()) { return; }
    // A row a stored layer: with a loop adapter a core layer's row is its last visit's (last pass's) output.
    const std::uint32_t stored = config_.stored_layer(visit);
    if (config_.visit_of(stored) != visit) { return; }
    const auto row       = static_cast<std::int32_t>(stored);
    const std::int32_t H = dim(config_.hidden_size);
    const auto L         = static_cast<std::int32_t>(config_.stored_layers());
    const auto n         = static_cast<std::int32_t>(batch.hidden_columns.size());
    if (batch.hidden_out.dtype != DType::BF16 || batch.hidden_out.ne[0] != H || batch.hidden_out.ne[1] != L * n ||
        x.dtype != DType::BF16 || x.ne[0] != H || batch.hidden_rows == nullptr ||
        batch.hidden_rows->size() != config_.stored_layers()) {
        throw std::invalid_argument("Qwen4 forward: the hidden-state capture does not match the call");
    }
    const std::size_t column_bytes = 2ULL * static_cast<std::size_t>(H);
    for (std::int32_t c = 0; c < n; ++c) {
        const std::int32_t column = batch.hidden_columns[static_cast<std::size_t>(c)];
        if (column < 0 || column >= x.ne[1]) {
            throw std::invalid_argument("Qwen4 forward: a hidden-state column lies outside the call");
        }
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(batch.hidden_out.data) +
                                       (static_cast<std::size_t>(c) * L + row) * column_bytes,
                                   static_cast<const std::byte*>(x.data) + static_cast<std::size_t>(column) * column_bytes,
                                   column_bytes, cudaMemcpyDeviceToDevice, device_.stream));
    }
    ++(*batch.hidden_rows)[row];
}

void Forward::capture_draft_features(std::uint32_t layer, const Tensor& residual, const Tensor& features) {
    if (draft_tap_ != DFlash2Tap::StreamMean) { return; } // mixer inputs land where they are formed
    const auto& taps = draft_taps_;
    const auto it    = std::find(taps.begin(), taps.end(), layer);
    if (it == taps.end()) { return; }
    const std::int32_t H = dim(config_.hidden_size);
    if (features.ne[1] != residual.ne[1] || features.ne[0] != feature_rows_) {
        throw std::invalid_argument("Qwen4 forward: DFlash2 features do not match the residual");
    }
    Tensor out = features.slice(0, static_cast<std::int32_t>(it - taps.begin()) * H, H);
    ops::hyper_connection_stream_mean(residual, dim(config_.hc.streams), out, device_.stream);
}

void Forward::capture_mixer_input(std::uint32_t layer, const Tensor& xa, const MixerCapture& capture) {
    if (draft_tap_ != DFlash2Tap::MixerInput || layer == 0 || capture.features.data == nullptr) { return; }
    const auto& taps = draft_taps_;
    const auto it    = std::find(taps.begin(), taps.end(), layer - 1);
    if (it == taps.end()) { return; }
    const std::int32_t H = dim(config_.hidden_size), T = xa.ne[1], n = capture.features.ne[1];
    if (capture.features.dtype != DType::BF16 || xa.dtype != DType::BF16 || xa.ne[0] != H ||
        capture.features.ne[0] != feature_rows_) {
        throw std::invalid_argument("Qwen4 forward: DFlash2 mixer-input features do not match the call");
    }
    // The chunk's columns [offset, offset + T) that the features hold ([first, first + n)).
    const std::int32_t lo = std::max(capture.offset, capture.first);
    const std::int32_t hi = std::min(capture.offset + T, capture.first + n);
    if (lo >= hi) { return; }
    auto* dst = static_cast<std::byte*>(capture.features.data) +
                static_cast<std::size_t>(it - taps.begin()) * 2ULL * static_cast<std::size_t>(H) +
                static_cast<std::size_t>(lo - capture.first) * static_cast<std::size_t>(capture.features.nb[1]);
    const auto* src =
        static_cast<const std::byte*>(xa.data) + static_cast<std::size_t>(lo - capture.offset) * static_cast<std::size_t>(xa.nb[1]);
    CUDA_CHECK(cudaMemcpy2DAsync(dst, static_cast<std::size_t>(capture.features.nb[1]), src,
                                 static_cast<std::size_t>(xa.nb[1]), 2ULL * static_cast<std::size_t>(H),
                                 static_cast<std::size_t>(hi - lo), cudaMemcpyDeviceToDevice, device_.stream));
}

// The GGUF input projection call of a layer's mixer (gdn() and attention() make the same one): its segments, or none
// when the mixer projects otherwise (another format, an input permutation).
std::vector<ops::GgmlSegment> Forward::mixer_input_segments(const BlockParameters& block) const {
    std::vector<ops::GgmlSegment> segments;
    if (const auto* g = std::get_if<GdnParameters>(&block.mixer)) {
        if (!g->projection.is_ggml() || g->projection.input_perm != nullptr) { return segments; }
        segments = g->projection.ggml;
        if (g->control.is_ggml() && g->control.input_perm == nullptr) {
            segments.insert(segments.end(), g->control.ggml.begin(), g->control.ggml.end());
        }
        return segments;
    }
    const auto& a = std::get<AttentionParameters>(block.mixer);
    if (!a.projection.is_ggml() || a.projection.input_perm != nullptr ||
        (a.index_projection && (!a.index_projection->is_ggml() || a.index_projection->input_perm != nullptr))) {
        return segments;
    }
    segments = a.projection.ggml;
    if (a.index_projection) { segments.insert(segments.end(), a.index_projection->ggml.begin(), a.index_projection->ggml.end()); }
    return segments;
}

// The attention half's mix. Under --a8-activations, where the mixer's GGUF input projection runs on the 8-bit route and
// the fused mix serves the call, the mix also writes the projection's 8-bit columns into x_a8 (the same words the
// projection would encode, so the same bits; no encoding launch); x_a8 stays empty otherwise.
template <class A>
Tensor Forward::mix_mixer_input_impl(A& a, const BlockParameters& block, Tensor& residual, Tensor& inject, Tensor& x_a8) {
    const auto& p        = block.attn_hc;
    const std::int32_t T = residual.ne[1], H = dim(config_.hidden_size);
    // The 8-bit copy rides on the fused route, which reads down and the injection rows as one matrix.
    if (scan_ == nullptr && !eager_chunk_ && !p.inject) {
        if constexpr (kRuns<A>) {
            const std::vector<ops::GgmlSegment> segments = mixer_input_segments(block);
            if (!segments.empty() && ops::ggml_a8_takes_encoded(segments, H, T, dense_routes(), nullptr, 0)) {
                Tensor x     = a.alloc(DType::BF16, {H, T});
                Tensor words = a.alloc(DType::I32, {ops::ggml_a8_encoded_column_words(segments, H), T});
                if (ops::hyper_connection_mix_a8_encoded(residual, p.norm, p.down.weight, p.up.weight,
                                                         dim(config_.hc.streams), dim(config_.hc.rank),
                                                         config_.rms_norm_eps, x, p.combine ? &inject : nullptr, words,
                                                         ops::ggml_a8_sums(segments), a, device_.stream)) {
                    x_a8 = words;
                    return x;
                }
                return mix_impl(a, p, residual, &inject, &x);
            }
        } else {
            (void)x_a8, (void)T, (void)H;
            throw std::logic_error("Qwen4 forward: a plan covers prefill calls");
        }
    }
    return mix_impl(a, p, residual, &inject);
}

template <class A>
Tensor Forward::mixer_impl(A& a, std::uint32_t layer, const ForwardBatch* batch, const CallShape& shape, const Tensor& xa,
                           const Tensor* xa_a8, const MixerCapture* capture) {
    const auto& block           = parameters_.layers[layer];
    const std::uint32_t compact = config_.compact_layer_indices[layer];
    scan_layer_                 = layer;
    if (config_.layer_types[layer] == MixerKind::Gdn) {
        return gdn_impl(a, std::get<GdnParameters>(block.mixer), xa, compact, batch, shape, xa_a8);
    }
    if constexpr (kRuns<A>) {
        const std::int32_t T = xa.ne[1];
        // The prepared index queries a caller takes: ForwardBatch::index_queries' last columns, or a DSpine2 drafter's
        // feature rows of the five layers it reads.
        Tensor index_out;
        std::int32_t index_column = 0;
        if (batch->index_queries.data != nullptr) {
            const std::int32_t n = batch->index_queries.ne[1];
            index_out            = batch->index_queries.slice(2, static_cast<std::int32_t>(compact), 1)
                            .view({batch->index_queries.ne[0], n});
            index_column = T - n;
        } else if (capture != nullptr && dspine2_ && compact >= dspine2_index_first_ &&
                   compact < dspine2_index_first_ + static_cast<std::uint32_t>(ops::kDSpine2QsaLayers)) {
            const std::int32_t rows = ops::kDSpine2IndexRows;
            std::tie(index_out, index_column) =
                dspine2_rows(*capture, T, T, 8 * dim(config_.hidden_size) +
                                                 static_cast<std::int32_t>(compact - dspine2_index_first_) * rows,
                             rows);
        }
        const ForwardVerify* verify = batch->verify;
        PagedKVWindowView held;
        if (verify != nullptr && verify->held_rows != nullptr) {
            held = kv_window_rows_view(verify->held_rows + compact * verify->held_stride, batch->width,
                                       dim(config_.attention.kv_heads), batch->batch);
        }
        // A verification call records the raw index keys for the tail commit.
        const AttentionCall call{.layer       = kv_.layers.at(compact),
                                 .tails       = state_.qsa_tails.at(compact),
                                 .key_records = batch->verify != nullptr
                                                    ? batch->verify->qsa_keys.slice(3, static_cast<std::int32_t>(compact), 1)
                                                          .view({dim(config_.qsa.index_head_dim), T})
                                                    : Tensor{},
                                 .update_tails     = batch->verify == nullptr,
                                 .positions        = batch->positions,
                                 .rope_positions   = batch->rope_positions,
                                 .block_start_rope = batch->block_start_rope,
                                 .slots            = batch->slots,
                                 .table_rows       = batch->table_rows,
                                 .batch            = batch->batch,
                                 .width            = batch->width,
                                 .context_bound    = batch->context_bound,
                                 .index_query_out    = index_out,
                                 .index_query_column = index_column,
                                 .held               = held,
                                 .packed             = verify != nullptr ? verify->packed : nullptr};
        return attention_impl(a, std::get<AttentionParameters>(block.mixer), xa, &call, attention_shape(call), xa_a8);
    } else {
        (void)batch, (void)capture;
        return attention_impl(a, std::get<AttentionParameters>(block.mixer), xa, nullptr,
                              AttentionShape{.batch = shape.batch, .width = shape.width, .storage = storage_}, xa_a8);
    }
}

void Forward::layer_mixer(std::uint32_t layer, const ForwardBatch& batch, Tensor& residual, Tensor& xm, Tensor& inject,
                          const MixerCapture* capture) {
    if (config_.lossless) { throw std::logic_error("Qwen4 forward: the lossless route runs no layer walks"); }
    layer_mixer_impl(work_, layer, &batch, call_shape(batch), residual, xm, inject, capture);
}

template <class A>
void Forward::layer_mixer_impl(A& a, std::uint32_t layer, const ForwardBatch* batch, const CallShape& shape,
                               Tensor& residual, Tensor& xm, Tensor& inject, const MixerCapture* capture) {
    const auto& block = parameters_.layers[layer];
    if constexpr (kRuns<A>) { wait_layer(*batch, layer); }
    try {
        auto scope = a.scope();
        if (block.ple) { ple_impl(a, *block.ple, residual, batch, shape); }
        Tensor xa = mix_impl(a, block.attn_hc, residual, &inject);
        if constexpr (kRuns<A>) {
            if (layer > 0) { capture_hidden(*batch, layer - 1, xa); }
            if (capture != nullptr) { capture_mixer_input(layer, xa, *capture); }
        } else {
            (void)capture;
        }
        Tensor y  = mixer_impl(a, layer, batch, shape, xa, nullptr, capture);
        (void)inject_mix_impl(a, y, layer, block.mlp_hc, inject, residual, batch, &xm);
        if constexpr (kRuns<A>) {
            if (layer + 1 == config_.num_hidden_layers) { capture_hidden(*batch, layer, xm); }
            note_step(layer, config_.layer_types[layer] == MixerKind::Gdn ? "recurrence" : "attention");
        }
    } catch (const std::exception&) {
        runtime::rethrow_with_context("qwen4/layers/" + std::to_string(layer) + ": ");
    }
}

void Forward::layer_kv_only(std::uint32_t layer, const ForwardBatch& batch, Tensor& residual, Tensor& inject,
                            const MixerCapture* capture) {
    if (config_.lossless) { throw std::logic_error("Qwen4 forward: the lossless route runs no layer walks"); }
    if (config_.layer_types.at(layer) == MixerKind::Gdn) {
        throw std::invalid_argument("Qwen4 forward: a GDN layer has no K/V-only form");
    }
    const auto& block = parameters_.layers[layer];
    wait_layer(batch, layer);
    try {
        auto scope = work_.scope();
        // layer_mixer_impl's steps, so the stored bytes are its own.
        if (block.ple) { ple_impl(work_, *block.ple, residual, &batch, call_shape(batch)); }
        Tensor xa = mix_impl(work_, block.attn_hc, residual, &inject);
        if (layer > 0) { capture_hidden(batch, layer - 1, xa); }
        if (capture != nullptr) { capture_mixer_input(layer, xa, *capture); }
        const std::uint32_t compact = config_.compact_layer_indices[layer];
        scan_layer_                 = layer;
        const AttentionCall call{.layer            = kv_.layers.at(compact),
                                 .tails            = state_.qsa_tails.at(compact),
                                 .key_records      = Tensor{},
                                 .update_tails     = true,
                                 .kv_only          = true,
                                 .positions        = batch.positions,
                                 .rope_positions   = batch.rope_positions,
                                 .block_start_rope = batch.block_start_rope,
                                 .slots            = batch.slots,
                                 .table_rows       = batch.table_rows,
                                 .batch            = batch.batch,
                                 .width            = batch.width};
        if (batch.verify != nullptr) { throw std::invalid_argument("Qwen4 forward: a verification call reads its outputs"); }
        (void)attention_impl(work_, std::get<AttentionParameters>(block.mixer), xa, &call, attention_shape(call), nullptr);
    } catch (const std::exception&) {
        runtime::rethrow_with_context("qwen4/layers/" + std::to_string(layer) + ": ");
    }
}

void Forward::layer_moe(std::uint32_t layer, const ForwardBatch& batch, const Tensor& xm, const Tensor& inject,
                        Tensor& residual, std::int32_t route_columns, std::int32_t route_skipped,
                        const CallChunks& chunks, TrimmedCall trimmed) {
    layer_moe_impl(work_, layer, &batch, call_shape(batch), xm, inject, residual, route_columns, route_skipped, chunks,
                   trimmed);
}

template <class A>
void Forward::layer_moe_impl(A& a, std::uint32_t layer, const ForwardBatch* batch, const CallShape& shape,
                             const Tensor& xm, const Tensor& inject, Tensor& residual, std::int32_t route_columns,
                             std::int32_t route_skipped, const CallChunks& chunks, TrimmedCall trimmed) {
    try {
        auto scope = a.scope();
        Tensor ym  = moe_impl(a, parameters_.layers[layer].moe, xm, layer, nullptr, batch, shape, route_columns, nullptr,
                              nullptr, route_skipped, &residual, chunks, trimmed);
        if constexpr (kRuns<A>) {
            inject_lane(ym, layer, AblateParameters::Lane::Mlp, inject, residual, device_.stream, batch);
            note_step(layer, "experts");
        }
    } catch (const std::exception&) {
        runtime::rethrow_with_context("qwen4/layers/" + std::to_string(layer) + ": ");
    }
}

void Forward::note_step(std::uint32_t layer, const char* part) const {
    if (gpu_steps::enabled()) { gpu_steps::mark(device_.stream, "layer " + std::to_string(layer) + " " + part); }
}

std::int32_t Forward::last_layer_kept(std::int32_t columns) const noexcept {
    const std::uint32_t last = config_.num_hidden_layers - 1;
    if (config_.lossless || scan_ != nullptr || std::find(draft_taps_.begin(), draft_taps_.end(), last) != draft_taps_.end()) {
        return 0;
    }
    // The router keeps its form: its MMA form needs kRouterMmaMinColumns columns. A dense shared expert runs over the
    // whole call (the callers' TrimmedCall::shared): keeping it to these columns moved the first token's logits by up
    // to 0.038 at 17 to 1,000 columns (NVIDIA Dense8 and IQ3_S's Q8 and GGUF, recipe A's BF16; 2026-11-18). The routed
    // experts follow the whole call's routes where they go by width (TrimmedCall::routes, trimmed_routes): without
    // that, ggml-bf16-prefill moved IQ3_S's logits by up to 3.1e-3 and expert-a4-residual FP4-Local's by up to 0.052
    // (2026-11-19).
    const std::int32_t kept = fast_.router_mma && columns >= kRouterMmaMinColumns ? kRouterMmaMinColumns : 1;
    return kept < columns ? kept : 0;
}

void Forward::finish(const ForwardBatch& batch, Tensor& residual, Tensor* logits, const MixerCapture* capture) {
    finish_impl(work_, &batch, finish_shape(batch, logits), residual, logits, capture);
}

std::pair<Tensor, std::int32_t> Forward::dspine2_rows(const MixerCapture& capture, std::int32_t T, std::int32_t tail,
                                                      std::int32_t row, std::int32_t rows) const {
    // The chunk's columns [T - tail, T) are the call's [offset + T - tail, offset + T); the features hold the call's
    // [first, first + n).
    const std::int32_t n  = capture.features.ne[1];
    const std::int32_t lo = std::max(capture.offset + T - tail, capture.first);
    const std::int32_t hi = std::min(capture.offset + T, capture.first + n);
    if (!dspine2_ || capture.features.data == nullptr || lo >= hi) { return {Tensor{}, 0}; }
    if (capture.features.dtype != DType::BF16 || capture.features.ne[0] != feature_rows_ || row + rows > feature_rows_) {
        throw std::invalid_argument("Qwen4 forward: DSpine2 features do not match the call");
    }
    Tensor out(static_cast<std::byte*>(capture.features.data) + 2ULL * static_cast<std::size_t>(row) +
                   static_cast<std::size_t>(lo - capture.first) * static_cast<std::size_t>(capture.features.nb[1]),
               DType::BF16, {rows, hi - lo});
    out.nb[1] = capture.features.nb[1];
    out.nb[2] = out.nb[3] = out.nb[1] * out.ne[1];
    return {out, lo - (capture.offset + T - tail)};
}

template <class A>
void Forward::finish_impl(A& a, const ForwardBatch* batch, const FinishShape& shape, Tensor& residual, Tensor* logits,
                          const MixerCapture* capture) {
    const cudaStream_t s = device_.stream;
    const std::int32_t T = residual.ne[1], W = dim(config_.residual_width());
    bool mtp_cells = shape.mtp_cells > 0;
    if constexpr (kRuns<A>) {
        if (batch->residual_out.data != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(batch->residual_out.data, residual.data, residual.bytes(), cudaMemcpyDeviceToDevice, s));
        }
        wait_layer(*batch, config_.num_hidden_layers);
        if (scan_ != nullptr && eager_chunk_) { scan_->write(s); }
        mtp_cells = batch->mtp_chunk != nullptr;
    }
    if (mtp_cells) {
        // The chunk's MTP cells from its live residuals, then its last residual becomes pending.
        const std::int32_t cells = shape.mtp_cells;
        const std::size_t column = static_cast<std::size_t>(W) * 2;
        std::int32_t first_column = 0;
        if constexpr (kRuns<A>) {
            const MtpChunk& chunk = *batch->mtp_chunk;
            if (chunk.columns < 0 || chunk.columns > T || batch->batch != 1 ||
                (cells > 0 && (chunk.ids.ne[0] != cells || chunk.positions.ne[0] != cells ||
                               chunk.rope_positions == nullptr || chunk.block_start_rope == nullptr))) {
                throw std::invalid_argument("Qwen4 forward: MTP chunk does not match the call");
            }
            // Cell v is `saved` (v = 0 when prepending) or chunk column v - prepend; sub-chunks bound
            // the drafter's workspace.
            first_column = chunk.prepend ? -1 : 0;
        }
        for (std::int32_t begin = 0; begin < cells; begin += kMtpChunkColumns) {
            const std::int32_t n = std::min(kMtpChunkColumns, cells - begin);
            auto scope  = a.scope();
            Tensor rows = a.alloc(DType::BF16, {W, n});
            if constexpr (kRuns<A>) {
                const MtpChunk& chunk = *batch->mtp_chunk;
                auto* out             = static_cast<std::byte*>(rows.data);
                std::int32_t from     = first_column + begin;
                if (from < 0) {
                    CUDA_CHECK(cudaMemcpyAsync(out, chunk.saved.data, column, cudaMemcpyDeviceToDevice, s));
                    out += column;
                    from = 0;
                }
                const std::int32_t rest = first_column + begin + n - from;
                if (rest > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(out, static_cast<const std::byte*>(residual.data) + column * from,
                                               column * rest, cudaMemcpyDeviceToDevice, s));
                }
                const std::int32_t k = begin / kMtpChunkColumns;
                MtpCall call{.residuals        = rows,
                             .ids              = chunk.ids.slice(0, begin, n),
                             .positions        = chunk.positions.slice(0, begin, n),
                             .rope_positions   = Tensor(chunk.rope_positions + 3 * static_cast<std::size_t>(begin),
                                                        DType::I32, {n, 3}),
                             .block_start_rope = Tensor(chunk.block_start_rope + 3 * static_cast<std::size_t>(k),
                                                        DType::I32, {1, 3}),
                             .slots            = batch->slots,
                             .table_rows       = batch->table_rows,
                             .batch            = 1,
                             .width            = n,
                             .kv_only          = true,
                             .vision           = chunk.vision != nullptr ? &chunk.vision[k] : nullptr};
                mtp_block_impl(a, &call, n, true, rows);
            } else {
                mtp_block_impl(a, nullptr, n, true, rows);
            }
        }
        if constexpr (kRuns<A>) {
            CUDA_CHECK(cudaMemcpyAsync(batch->mtp_chunk->saved.data,
                                       static_cast<const std::byte*>(residual.data) + column * (T - 1), column,
                                       cudaMemcpyDeviceToDevice, s));
        } else {
            (void)column, (void)first_column;
        }
    }
    if (logits == nullptr) { return; }
    auto scope = a.scope();
    // The head's columns are gathered before the final mix, as the lossless route does (candidates TM-06): the mix then
    // runs on those columns alone, so a prompt's first token no longer depends on the width of the call that ends the
    // prompt (the mix routes by width), and a prefill call mixes one column instead of all of them.
    Tensor last = a.alloc(DType::BF16, {W, shape.logit_columns});
    if constexpr (kRuns<A>) {
        ops::gather_columns(residual, batch->logit_columns, last, s);
        if (config_.lossless) {
            lossless_head(last, *logits);
            return;
        }
    }
    const Tensor final_x = mix_impl(a, parameters_.final_mixer, last, nullptr);
    if constexpr (kRuns<A>) {
        // DSpine2: the final mixer outputs of the logit columns (the chunk's trailing ones) its features hold.
        if (capture != nullptr) {
            const std::int32_t H        = dim(config_.hidden_size);
            const auto [out, from]      = dspine2_rows(*capture, T, final_x.ne[1], 7 * H, H);
            if (out.data != nullptr) {
                CUDA_CHECK(cudaMemcpy2DAsync(out.data, static_cast<std::size_t>(out.nb[1]),
                                             static_cast<const std::byte*>(final_x.data) +
                                                 static_cast<std::size_t>(from) * static_cast<std::size_t>(final_x.nb[1]),
                                             static_cast<std::size_t>(final_x.nb[1]), 2ULL * static_cast<std::size_t>(H),
                                             static_cast<std::size_t>(out.ne[1]), cudaMemcpyDeviceToDevice, s));
            }
        }
    } else {
        (void)capture;
    }
    // An adapted head's rows all take their term: a screened call ranks its scores with them.
    const HeadLora& head_lora = stock_lora_call() ? parameters_.always_head_lora : parameters_.head_lora;
    const bool adapted_head   = head_lora.present();
    if (shape.screened_head) {
        if constexpr (kRuns<A>) {
            auto scope = a.scope();
            Tensor terms;
            if (adapted_head) {
                const bool lanes = parameters_.model.options().dynamic_lora && cut_call_ == CutCall::Switched;
                if (lanes && final_x.ne[1] != T) { throw std::logic_error("Qwen4 forward: a gated head term needs every column's logits"); }
                terms = a.alloc(DType::FP32, {logits->ne[0], logits->ne[1]});
                head_lora_terms(head_lora, final_x, terms, a, s, lanes ? lora_lanes_ : ops::LoraLaneMask{});
            }
            const ops::ScreenedHeadRows rows{batch->head_rows.masks, batch->head_rows.masks.data == nullptr ? Tensor{} : batch->head_rows.slots.slice(0, 0, final_x.ne[1])};
            screened_text_head_logits(parameters_, final_x, *logits, a, s, batch->head_draw, adapted_head ? &terms : nullptr,
                                      adapted_head || rows.masks.data == nullptr ? nullptr : &rows);
        } else {
            throw std::logic_error("Qwen4 forward: a plan covers prefill calls");
        }
    } else {
        text_head_logits(parameters_, final_x, *logits, a, s);
        if constexpr (kRuns<A>) {
            if (adapted_head) {
                const bool lanes = parameters_.model.options().dynamic_lora && cut_call_ == CutCall::Switched;
                if (lanes && final_x.ne[1] != T) { throw std::logic_error("Qwen4 forward: a gated head term needs every column's logits"); }
                add_head_lora(head_lora, final_x, *logits, a, s, lanes ? lora_lanes_ : ops::LoraLaneMask{});
            }
        } else if (adapted_head) {
            plan_scratch(a, token_lora_workspace_bytes(head_lora.rank, final_x.ne[1]));
        }
    }
}

void Forward::head_logits(const Tensor& residuals, Tensor& logits) {
    if (residuals.dtype != DType::BF16 || residuals.ne[0] != dim(config_.residual_width()) ||
        !head_logits_dtype(logits) || logits.ne[0] != dim(config_.vocab_size) ||
        logits.ne[1] != residuals.ne[1]) {
        throw std::invalid_argument("Qwen4 forward: head logits need BF16 [S*H, n] residuals and FP32 [V, n] "
                                    "logits (or BF16 on the lossless route)");
    }
    work_.reset();
    auto scope           = work_.scope();
    if (config_.lossless) {
        lossless_head(residuals, logits);
        return;
    }
    // Scored positions are a prompt's: its final mixer route too, not the last call's, which one of a single column changed (IC-D232).
    const bool last_call = std::exchange(eager_chunk_, true);
    const Tensor final_x = mix(parameters_.final_mixer, residuals, nullptr);
    eager_chunk_         = last_call;
    text_head_logits(parameters_, final_x, logits, work_, device_.stream);
    // Scoring's alone, and scoring runs every window without the gated adapter: chosen by the option, not by what the last call
    // happened to be (a last call of one column left the gated head in every row, IC-D172).
    add_head_lora(parameters_.model.options().dynamic_lora ? parameters_.always_head_lora : parameters_.head_lora, final_x, logits, work_, device_.stream);
}

Tensor Forward::mix(const HyperConnectionParameters& p, const Tensor& residual, Tensor* inject, Tensor* into) {
    return mix_impl(work_, p, residual, inject, into);
}

template <class A>
Tensor Forward::mix_impl(A& a, const HyperConnectionParameters& p, const Tensor& residual, Tensor* inject, Tensor* into) {
    const std::int32_t T = residual.ne[1], H = dim(config_.hidden_size);
    const std::int32_t S = dim(config_.hc.streams), rank = dim(config_.hc.rank);
    Tensor x = into != nullptr ? *into : a.alloc(DType::BF16, {H, T});
    if constexpr (kRuns<A>) {
        Tensor* injects = p.combine ? inject : nullptr;
        if (p.inject && injects != nullptr) {
            // Injection rows of their own (HyperConnectionParameters::inject): down holds the rank rows only.
            ops::hyper_connection_mix_split(residual, p.norm, p.down.weight, p.inject->weight, p.up.weight,
                                            p.down.policy, p.inject->policy, S, rank, config_.rms_norm_eps, x, *injects,
                                            a, device_.stream, hc_routes());
        } else {
            ops::hyper_connection_mix(residual, p.norm, p.down.weight, p.up.weight, p.down.policy, S, rank,
                                      config_.rms_norm_eps, x, p.inject ? nullptr : injects, a, device_.stream,
                                      hc_routes());
        }
    } else if (p.inject) {
        (void)inject;
        plan_scratch(a, ops::hyper_connection_mix_split_workspace_capacity_bytes(
                            p.down.weight, p.inject->weight, p.up.weight, p.down.policy, p.inject->policy, S, rank, T,
                            hc_routes()));
    } else {
        (void)inject;
        plan_scratch(a, ops::hyper_connection_mix_workspace_capacity_bytes(p.down.weight, p.up.weight, p.down.policy, S,
                                                                           rank, T, hc_routes()));
    }
    return x;
}

bool Forward::mix_takes_inject(const HyperConnectionParameters& p, std::int32_t T) const {
    // A mix asked for its injects runs the split route where its injection rows are their own (mix_impl).
    if (p.inject && p.inject->policy != p.down.policy) { return false; }
    return ops::hyper_connection_mix_takes_inject(p.down.weight, p.inject && p.combine ? &p.inject->weight : nullptr,
                                                  p.up.weight, p.down.policy, dim(config_.hc.streams),
                                                  dim(config_.hc.rank), T);
}

template <class A>
Tensor Forward::inject_mix_impl(A& a, const Tensor& y, std::uint32_t layer, const HyperConnectionParameters& p,
                                Tensor& inject, Tensor& residual, const ForwardBatch* batch, Tensor* into) {
    const std::int32_t T = residual.ne[1], H = dim(config_.hidden_size);
    bool fused           = mix_takes_inject(p, T);
    if constexpr (kRuns<A>) { fused = fused && !ablate_cut(layer, AblateParameters::Lane::Attn, batch).active(); }
    if (!fused) {
        if constexpr (kRuns<A>) {
            inject_lane(y, layer, AblateParameters::Lane::Attn, inject, residual, device_.stream, batch);
        } else {
            (void)y, (void)layer, (void)batch;
        }
        return mix_impl(a, p, residual, &inject, into);
    }
    Tensor x = into != nullptr ? *into : a.alloc(DType::BF16, {H, T});
    if constexpr (kRuns<A>) {
        // mix_impl's choice of injection rows and outputs, the pending inject applied first.
        Tensor* injects     = p.combine ? &inject : nullptr;
        const Weight* rows  = p.inject && injects != nullptr ? &p.inject->weight : nullptr;
        Tensor* out_injects = p.inject && injects == nullptr ? nullptr : injects;
        ops::hyper_connection_inject_mix(y, inject, residual, p.norm, p.down.weight, rows, p.up.weight, p.down.policy,
                                         dim(config_.hc.streams), dim(config_.hc.rank), config_.rms_norm_eps, x,
                                         out_injects, a, device_.stream, hc_routes());
    } else {
        (void)y, (void)layer, (void)batch;
        (void)mix_impl(a, p, residual, &inject, &x);
    }
    return x;
}

Tensor Forward::ple_embedding(const PleParameters& p, const ForwardBatch& batch) {
    return ple_embedding_impl(work_, p, &batch, call_shape(batch), batch.ids.ne[0]);
}

// A plan takes decoded rows (CallShape::bf16_rows is false): the embedding then lives in the workspace, which covers a
// call reading BF16 rows in place too.
template <class A>
Tensor Forward::ple_embedding_impl(A& a, const PleParameters& p, const ForwardBatch* batch, const CallShape& shape,
                                   std::int32_t columns) {
    const std::int32_t T = columns;
    if (shape.bf16_rows) {
        if constexpr (kRuns<A>) {
            // BF16 rows are the embedding itself: rows [W, heads] of a column are e[h * W + j] (ple_embed's
            // order), so the rows are read in place.
            // Checked before the gated upload is enqueued: a refused call leaves nothing on the stream.
            if (batch->ngram_rows.ne[0] != 2 * dim(config_.ple.head_width())) {
                throw std::invalid_argument("Qwen4 forward: BF16 n-gram rows must be 2 x head width bytes");
            }
            if (const NgramRowGate* gate = batch->ngram_gate) {
                flush_eager(device_); // the layers before ple.layer run during the host's read (WDDM batches launches)
                const DeviceFault fault{.word = experts_.error, .value = config_.ple.layer << 16U | kErrorRowGateTimeout};
                upload_pinned_when(batch->ngram_rows.data, gate->pinned_rows, batch->ngram_rows.bytes(), gate->ready,
                                   gate->expected, gate->wait_stats, gate->wait_row, fault, device_.stream, row_gate_timeout_ns());
            }
            return Tensor(batch->ngram_rows.data, DType::BF16, {dim(config_.ple.embed_dim), T});
        } else {
            return Tensor(nullptr, DType::BF16, {dim(config_.ple.embed_dim), T});
        }
    }
    Tensor e = a.alloc(DType::BF16, {dim(config_.ple.embed_dim), T});
    if constexpr (!kRuns<A>) {
        (void)p, (void)batch;
        return e;
    } else {
        const cudaStream_t s = device_.stream;
        const ForwardBatch& b = *batch;
        if (const NgramRowGate* gate = b.ngram_gate) {
            // ple_embed is a plain launch (no PDL), so stream order holds it behind the copy. A host that
            // never publishes fails the round through the error word, and the stream drains. The flush submits the
            // layers before ple.layer, so they run during the host's read (WDDM batches launches).
            flush_eager(device_);
            const DeviceFault fault{.word = experts_.error, .value = config_.ple.layer << 16U | kErrorRowGateTimeout};
            upload_pinned_when(b.ngram_rows.data, gate->pinned_rows, b.ngram_rows.bytes(), gate->ready, gate->expected,
                               gate->wait_stats, gate->wait_row, fault, s, row_gate_timeout_ns());
        }
        const NgramRowFormat format = b.ngram_format.value_or(config_.ple.table.format);
        if (format == NgramRowFormat::Iq4Nl) {
            ops::ple_embed_iq4_nl(b.ngram_rows, e, s);
        } else if (format == NgramRowFormat::Q8_0) {
            ops::ple_embed_q8_0(b.ngram_rows, e, s);
        } else if (format == NgramRowFormat::Bf16P12) {
            // The rows are self-contained: their base and escapes carry every BF16 bit, with no scale.
            ops::ple_embed_bf16_p12(b.ngram_rows, e, s);
        } else {
            // FP8 rows take their table's BF16 scale, NVFP4 rows their table's FP32 multiplier.
            const Tensor& scale = b.ngram_scale.data != nullptr ? b.ngram_scale : p.ngram_scale;
            if (scale.data == nullptr) {
                throw std::invalid_argument("Qwen4 forward: FP8 and NVFP4 n-gram rows need their table's scale");
            }
            if (format == NgramRowFormat::Nvfp4) {
                ops::ple_embed_nvfp4(b.ngram_rows, scale, e, s);
            } else {
                ops::ple_embed(b.ngram_rows, scale, e, s);
            }
        }
        return e;
    }
}

template <class A>
void Forward::ple_impl(A& a, const PleParameters& p, Tensor& residual, const ForwardBatch* batch, const CallShape& shape) {
    const cudaStream_t s = device_.stream;
    const std::int32_t T = residual.ne[1], W = residual.ne[0], H = dim(config_.hidden_size);
    auto scope = a.scope();
    const Tensor e = ple_embedding_impl(a, p, batch, shape, T);
    Tensor kv = a.alloc(DType::BF16, {W + H, T});
    project(e, p.projection, kv, a, s);
    if (const LowRankUpdates* const lora = low_ranks(p.lora)[0]) { // --lora: after the projection's rounding, as every composed projection's term
        const LowRankTarget targets[] = {{&lora->ple_key, kv.slice(0, 0, W)}, {&lora->ple_value, kv.slice(0, W, H)}};
        lora_terms(a, e, targets, s);
    }
    Tensor key = a.alloc(DType::BF16, {W, T});
    Tensor value = a.alloc(DType::BF16, {H, T});
    if constexpr (kRuns<A>) {
        Tensor* parts[] = {&key, &value};
        ops::split_rows(kv, parts, s);
    }
    Tensor gated = a.alloc(DType::BF16, {W, T});
    // A verification call records the convolution inputs for its commit and leaves the history.
    Tensor normalized;
    if (shape.verify) {
        if constexpr (kRuns<A>) {
            normalized = batch->verify->ple_inputs.view({W, T});
        } else {
            throw std::logic_error("Qwen4 forward: a plan covers prefill calls");
        }
    } else {
        normalized = a.alloc(DType::BF16, {W, T});
    }
    if constexpr (kRuns<A>) {
        ops::ple_gate(key, value, residual, p.key_norm, p.query_norm, p.conv_norm, dim(config_.hc.streams),
                      config_.rms_norm_eps, gated, normalized, s);
        const ops::PackedRows* const packed = batch->verify != nullptr ? batch->verify->packed : nullptr;
        ops::ple_conv_inject(gated, normalized, p.convolution, dim(config_.ple.conv_dilation), state_.ple_conv,
                             packed != nullptr ? batch->verify->sequence_slots : batch->slots,
                             batch->verify != nullptr ? Tensor{} : batch->slots, residual, s, packed);
    }
}

template <class A>
Tensor Forward::gdn_impl(A& a, const GdnParameters& p, const Tensor& x, std::uint32_t index, const ForwardBatch* batch,
                         const CallShape& shape, const Tensor* x_a8) {
    const cudaStream_t s = device_.stream;
    const auto& g        = config_.gdn;
    const std::int32_t T = x.ne[1], H = dim(config_.hidden_size);
    const std::int32_t C = dim(g.conv_channels()), KW = dim(g.key_width()), VW = dim(g.value_width());
    const std::int32_t NV = dim(g.value_heads), NK = dim(g.key_heads), DK = dim(g.key_head_dim),
                       DV = dim(g.value_head_dim);
    // A verification call projects its convolution inputs straight into the replay records.
    GdnReplayRecordLayer records;
    const ops::PackedRows* packed = nullptr; // a packed round: its columns are one record row
    if constexpr (kRuns<A>) {
        if (shape.verify) {
            packed  = batch->verify->packed;
            records = batch->verify->gdn.layer(static_cast<std::int32_t>(index), packed != nullptr ? 1 : batch->batch);
        }
        scan_input(x, scan_layer_, ActivationScan::Site::GdnInput);
    } else if (shape.verify || shape.width <= 1) {
        throw std::logic_error("Qwen4 forward: a plan covers prefill calls");
    }
    // gdn-conv-fused: a decode call's Q8 projection runs the causal convolution in its epilogue, from
    // the FP32 projection rather than its BF16 rounding. Verification and prefill stay composed.
    const bool decode     = !shape.verify && shape.width <= 1;
    // A loop visit's or a --lora adapter's low-rank updates of q/k/v, z, a and b add to the projections' outputs
    // (low_rank): composed.
    const std::array<const LowRankUpdates*, 2> updates = low_ranks(p.lora);
    const bool input_updates = any_low_rank(updates, [](const LowRankUpdates& u) { return u.gdn_input(); });
    const bool fused_conv = fast_.gdn_conv_fused && decode && p.projection.weight.qtype == QType::Q8_G32_FP16 &&
                            !input_updates;
    // A --lora adapter's input modules (its fast-route site): one shrink of x for the four, before the control's fork
    // (the side stream adds a's and b's terms after its projection). A decode or verification call's Q8 projection takes
    // the q/k/v and z terms in its epilogue (gdn_input_proj's adapter instances, before its BF16 rounding), a prompt
    // call's convolution route in its epilogue after the rounding (below); every other call adds them after the
    // projection (lora_add_terms).
    const LowRankUpdates* const lora = updates[0];
    const LowRankTarget lora_targets[] = {{lora ? &lora->gdn_qkv : nullptr, {}},
                                          {lora ? &lora->gdn_z : nullptr, {}},
                                          {lora ? &lora->gdn_a : nullptr, {}},
                                          {lora ? &lora->gdn_b : nullptr, {}}};
    const LoraSite* const lora_site = lora != nullptr && lora->gdn_input() ? lora_site_of(lora_targets) : nullptr;
    Tensor lora_u;
    if (lora_site != nullptr) { lora_u = lora_shrink_site(a, x, *lora_site, s); }
    std::optional<ops::LoraAddend> lora_projection; // the q/k/v and z rows' term, in the projection's epilogue
    // A prompt call under q8-dual-int8 / a8-activations runs the convolution in the projection's epilogue (the same bits
    // as the composed projection and causal_conv1d_silu_split below, without the BF16 qkv between them). A --lora
    // adapter's q/k/v and z terms ride it under two limbs, after the projection's rounding and before the convolution
    // reads it (the composed route's bits: the projection, lora_add_terms, then the convolution); a loop visit's input
    // updates, or a --lora module without a fast-route site, keep the route composed.
    const bool loop_input = updates_ != nullptr && updates_->gdn_input();
    bool prefill_conv = !fused_conv && !shape.verify && shape.width > 1 && eager_chunk_ && !p.projection.is_ggml() &&
                        !loop_input && (!input_updates || lora_site != nullptr) &&
                        ops::gdn_input_proj_conv_prefill_supported(p.projection.weight.qtype, p.projection.weight.n,
                                                                   p.projection.weight.k, T, dense_routes());
    if (prefill_conv && lora_site != nullptr && (lora->gdn_qkv || lora->gdn_z)) {
        const LoraPart parts[] = {{&lora->gdn_qkv, C}, {&lora->gdn_z, VW}};
        if (ops::gdn_input_proj_conv_prefill_lora_supported(p.projection.weight.qtype, p.projection.weight.n,
                                                            p.projection.weight.k, T, dense_routes(), lora_site->rank)) {
            lora_projection = lora_parent(lora_u, parts);
        }
        prefill_conv = lora_projection.has_value();
    }
    Tensor qkv;
    if (!fused_conv && !prefill_conv) { qkv = shape.verify ? records.conv.view({C, T}) : a.alloc(DType::BF16, {C, T}); }
    Tensor z  = a.alloc(DType::BF16, {VW, T});
    Tensor ab = a.alloc(DType::BF16, {2 * NV, T}); // the control projection: a's rows, then b's
    Tensor q, k, v;
    bool lora_control_done = false;                 // a's and b's terms added on the side stream
    const bool ggml = p.projection.is_ggml() && p.projection.input_perm == nullptr;
    // The control projection (a's and b's rows) reads only x, and only the gates read ab: a decode or verification
    // call runs it on the shared expert's side stream (idle until the MoE) beside the input projection, joined right
    // after it. It allocates no workspace, so nothing the main stream allocates meanwhile can overlap it. At one column
    // it held 2.6 us a GDN layer on the critical path: one request's plain decode took 15.33-15.36 s beside the input
    // projection against 15.65-15.67 in order (Qwen4-35B-A3B Dense8, 16 x (512 + 256), RTX 5090, 2026-12-04).
    const bool control_side = !ggml && !p.control.is_ggml() && !eager_chunk_ && experts_.shared_stream != nullptr &&
                              (decode || shape.verify) &&
                              ops::linear_workspace_capacity_bytes(p.control.weight.qtype, p.control.weight.n,
                                                                   p.control.weight.k, p.control.policy, T, T) == 0 &&
                              (T > kInvariantCallColumns ||
                               !ops::linear_column_invariant_route(p.control.weight.qtype, p.control.weight.n, p.control.weight.k) ||
                               ops::linear_workspace_capacity_bytes(p.control.weight.qtype, p.control.weight.n, p.control.weight.k,
                                                                    ops::LinearPolicy::A16ColumnInvariant, T, T) == 0);
    if (control_side) {
        if constexpr (kRuns<A>) {
            CUDA_CHECK(cudaEventRecord(experts_.shared_events[4], s));
            CUDA_CHECK(cudaStreamWaitEvent(experts_.shared_stream, experts_.shared_events[4], 0));
            // The decode kernel at every width of such a call, with a column's bits at one column: the prompt tile is one block for
            // the 64 rows, which could not start before the parent projection's blocks had left and ended 18.7 us after them, 30
            // times a round (Qwen4-35B-A3B Dense8, 16 columns, traced 2026-12-17).
            project_composed(x, p.control, ab, a, experts_.shared_stream, ops::LinearRoutes::Exact, false);
            if (lora_site != nullptr && (lora->gdn_a || lora->gdn_b)) {
                const LowRankTarget targets[] = {{&lora->gdn_a, ab.slice(0, 0, NV)}, {&lora->gdn_b, ab.slice(0, NV, NV)}};
                lora_add_terms(lora_u, *lora_site, targets, experts_.shared_stream);
            }
            CUDA_CHECK(cudaEventRecord(experts_.shared_events[5], experts_.shared_stream));
        }
        lora_control_done = true;
    }
    if (fused_conv) {
        q = a.alloc(DType::BF16, {KW, T});
        k = a.alloc(DType::BF16, {KW, T});
        v = a.alloc(DType::BF16, {VW, T});
        if constexpr (kRuns<A>) {
            auto layer          = state_.gdn->layer_view(index);
            const Tensor x_rows = x.view({H, 1, T});
            Tensor q_rows = q.view({KW, 1, T}), k_rows = k.view({KW, 1, T}), v_rows = v.view({VW, 1, T}),
                   z_rows = z.view({VW, 1, T});
            ops::gdn_input_proj_conv_snapshot(x_rows, p.projection.weight, p.convolution, layer.conv, batch->slots,
                                              batch->slots, q_rows, k_rows, v_rows, z_rows, dense_routes(), s);
        }
        if (!control_side) { project(x, p.control, ab, a, s); }
    } else if (prefill_conv) {
        q = a.alloc(DType::BF16, {KW, T});
        k = a.alloc(DType::BF16, {KW, T});
        v = a.alloc(DType::BF16, {VW, T});
        if constexpr (kRuns<A>) {
            if (batch->batch != 1) { throw std::invalid_argument("Qwen4 GDN: multi-position calls hold one sequence"); }
            if (batch->host_slots.empty()) { throw std::invalid_argument("Qwen4 GDN: missing host slot"); }
            Tensor conv_state = state_.gdn->conv_slot(index, batch->host_slots[0]);
            ops::gdn_input_proj_conv_prefill(x, p.projection.weight, p.convolution, conv_state, conv_state, q, k, v, z,
                                             dense_routes(), a, s, lora_projection ? &*lora_projection : nullptr);
        } else {
            plan_scratch(a, ops::gdn_input_proj_conv_prefill_workspace_capacity_bytes(
                                p.projection.weight.qtype, p.projection.weight.n, p.projection.weight.k, T,
                                dense_routes()));
        }
        project(x, p.control, ab, a, s);
    } else if (ggml && p.control.is_ggml() && p.control.input_perm == nullptr) {
        // A GGUF import's two projections of x in one call (one encoding of x), each part written to
        // its own tensor.
        std::vector<ops::GgmlSegment> segments = p.projection.ggml;
        for (ops::GgmlSegment segment : p.control.ggml) {
            segment.out_offset += C + VW;
            segments.push_back(segment);
        }
        const std::int32_t bounds[] = {0, C, C + VW, C + VW + 2 * NV};
        Tensor* parts[]             = {&qkv, &z, &ab};
        if (x_a8 != nullptr) {
            if constexpr (kRuns<A>) {
                ops::ggml_linear_a8_encoded(*x_a8, H, ops::ggml_split_segments(segments, H, bounds), parts, s);
            }
        } else {
            project_ggml_split(x, segments, bounds, parts, a, s, dense_routes());
        }
    } else {
        if (ggml) {
            // A GGUF import's projection (its control projection BF16): qkv and z in their own tensors.
            const std::int32_t bounds[] = {0, C, C + VW};
            Tensor* parts[]             = {&qkv, &z};
            if (x_a8 != nullptr) {
                if constexpr (kRuns<A>) {
                    ops::ggml_linear_a8_encoded(*x_a8, H, ops::ggml_split_segments(p.projection.ggml, H, bounds), parts,
                                                s);
                }
            } else {
                project_ggml_split(x, p.projection.ggml, bounds, parts, a, s, dense_routes());
            }
        } else if (p.projection.weight.qtype == QType::Q8_G32_FP16 ||
                   p.projection.weight.qtype == QType::FP8_E4M3FN_G32_E8M0) {
            // Q8 (Dense8) and MXFP8 (FP4-Local): the projection writes q/k/v and z to their
            // destinations itself (MXFP8's f16-accumulate-prefill route encodes x in the workspace).
            // Decode and verification calls take one arithmetic at every width: Flash-Next's [16384,2560] routes do
            // under A16Only, while Qwen4-35B-A3B's [12288,2048] parent (Qwen3.6-35B's routes) runs another reduction at
            // one column (DecodeR8Direct) than at 2-96 (split-K MMA), so a row decoded beside others changed its bits;
            // its column-invariant schedule is that split-K reduction at every width (its one-column instance at T=1).
            // A prefill call under q8-dual-int8 / a8-activations keeps A16Only at every width: the route then serves
            // all of a prompt's calls, so a token's bits do not depend on where its call starts.
            const bool dual = eager_chunk_ && (ops::has_route(dense_routes(), ops::LinearRoutes::Q8DualInt8) ||
                                               ops::has_route(dense_routes(), ops::LinearRoutes::Q8Int8));
            const ops::LinearPolicy policy =
                !dual && T <= kInvariantCallColumns &&
                        ops::gdn_input_proj_column_invariant_route(p.projection.weight.qtype, p.projection.weight.n,
                                                                   p.projection.weight.k) &&
                        p.projection.weight.k != 2560
                    ? ops::LinearPolicy::A16ColumnInvariant
                    : ops::LinearPolicy::A16Only;
            // A --lora adapter's q/k/v and z terms: a decode or verification call's in the column-invariant route's
            // epilogue before the rounding; a prompt call's (on q8-dual-int8's two limbs, here when a loop visit's input
            // updates keep the convolution route composed) after it (gdn_input_proj_lora_rounded: the projection's and
            // lora_add_terms' bits).
            bool rounded = false;
            if (lora_site != nullptr && (lora->gdn_qkv || lora->gdn_z)) {
                const LoraPart parts[] = {{&lora->gdn_qkv, C}, {&lora->gdn_z, VW}};
                if (policy == ops::LinearPolicy::A16ColumnInvariant &&
                    ops::gdn_input_proj_lora_supported(p.projection.weight.qtype, p.projection.weight.n,
                                                       p.projection.weight.k)) {
                    lora_projection = lora_parent(lora_u, parts);
                } else if (dual && ops::gdn_input_proj_lora_rounded_supported(
                                               p.projection.weight.qtype, p.projection.weight.n, p.projection.weight.k,
                                               dense_routes(), lora_site->rank)) {
                    lora_projection = lora_parent(lora_u, parts);
                    rounded         = lora_projection.has_value();
                }
            }
            if constexpr (kRuns<A>) {
                if (rounded) {
                    ops::gdn_input_proj_lora_rounded(x, p.projection.weight, qkv, z, a, s, dense_routes(),
                                                     *lora_projection);
                } else {
                    ops::gdn_input_proj(x, p.projection.weight, qkv, z, policy, a, s, dense_routes(),
                                        lora_projection ? &*lora_projection : nullptr);
                }
            } else {
                plan_scratch(a, ops::gdn_input_proj_workspace_capacity_bytes(p.projection.weight.qtype,
                                                                             p.projection.weight.n, p.projection.weight.k,
                                                                             policy, T, T, dense_routes()));
            }
        } else {
            Tensor projected = a.alloc(DType::BF16, {C + VW, T});
            project(x, p.projection, projected, a, s, dense_routes());
            if constexpr (kRuns<A>) {
                Tensor* parts[] = {&qkv, &z};
                ops::split_rows(projected, parts, s);
            }
        }
        if (!control_side) {
            project_composed(x, p.control, ab, a, s, ops::LinearRoutes::Exact,
                             eager_chunk_ || !(decode || shape.verify));
        }
    }
    if (control_side) {
        if constexpr (kRuns<A>) { CUDA_CHECK(cudaStreamWaitEvent(s, experts_.shared_events[5], 0)); }
    }
    if (lora_site != nullptr) {
        if constexpr (kRuns<A>) {
            const std::optional<LowRankUpdate> none;
            const LowRankTarget targets[] = {{lora_projection ? &none : &lora->gdn_qkv, qkv},
                                             {lora_projection ? &none : &lora->gdn_z, z},
                                             {lora_control_done ? &none : &lora->gdn_a, ab.slice(0, 0, NV)},
                                             {lora_control_done ? &none : &lora->gdn_b, ab.slice(0, NV, NV)}};
            lora_add_terms(lora_u, *lora_site, targets, s);
        }
    }
    if (updates_ != nullptr && updates_->gdn_input()) {
        // A loop visit's updates, after the LoRA terms (in the projection's epilogue or after it).
        const LowRankTarget targets[] = {{&updates_->gdn_qkv, qkv},
                                         {&updates_->gdn_z, z},
                                         {&updates_->gdn_a, ab.slice(0, 0, NV)},
                                         {&updates_->gdn_b, ab.slice(0, NV, NV)}};
        low_rank(a, x, targets, s);
    }
    // A verification of at most kGdnReplayConvMaxWidth columns evaluates its convolution and gates inside the
    // recurrence (gated_delta_net_replay_record_conv, the same bits as the composed kernels below; design §19.3.38).
    const bool replay_conv = shape.verify && shape.width <= ops::kGdnReplayConvMaxWidth && NK == 16 &&
                             (NV == 48 || NV == 32) &&
                             DK == 128 && DV == 128;
    if (packed != nullptr && !replay_conv) { throw std::logic_error("Qwen4 GDN: a packed round needs the fused record kernel"); }
    // Verification and prefill chunks evaluate the gates once for their recurrence; decode evaluates
    // them inside the recurrent update, except a GGUF import's (its third input holds A itself), whose
    // decode takes them from gdn_gating_direct too.
    Tensor gate, beta;
    if (!replay_conv && (shape.verify || shape.width > 1 || g.a_direct)) {
        gate = a.alloc(DType::FP32, {NV, T});
        beta = a.alloc(DType::FP32, {NV, T});
        if constexpr (kRuns<A>) {
            if (g.a_direct) {
                ops::gdn_gating_direct(ab.slice(0, 0, NV), ab.slice(0, NV, NV), p.a_log, p.dt_bias, gate, beta, s);
            } else {
                ops::gdn_gating(ab.slice(0, 0, NV), ab.slice(0, NV, NV), p.a_log, p.dt_bias, gate, beta, s);
            }
        }
    }

    if (!fused_conv && !prefill_conv && !replay_conv) {
        q = a.alloc(DType::BF16, {KW, T});
        k = a.alloc(DType::BF16, {KW, T});
        v = a.alloc(DType::BF16, {VW, T});
    }
    Tensor o = a.alloc(DType::BF16, {DV, NV, T});
    // The recurrence's own kernel normalises and gates its heads (ops::GdnHeadNorm) where the output projection reads BF16 rows: no
    // kernel stands between the two then.
    const bool gating_update = !shape.verify && shape.width == 1 && !g.a_direct;
    const bool joined_norm   = (replay_conv || gating_update) && DV == 128 && (NV == 48 || NV == 32) && scan_ == nullptr &&
                             !p.output.is_ggml() && !ops::linear_q8_encoded_supported(p.output.weight, p.output.policy, dense_routes());
    const ops::RmsGate gate_kind = g.output_gate == GateActivation::Sigmoid ? ops::RmsGate::Sigmoid : ops::RmsGate::Silu;
    Tensor normed;
    if (joined_norm) { normed = a.alloc(DType::BF16, {DV, NV * T}); }
    const ops::GdnHeadNorm joined{p.norm, z, normed, Tensor(gdn_arrivals_.p, DType::I32, {NV, kGdnArrivalRows}), gate_kind, config_.rms_norm_eps};
    const ops::GdnHeadNorm* const head_norm = joined_norm ? &joined : nullptr;
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(DK)));
    if constexpr (!kRuns<A>) {
        (void)scale, (void)index, (void)x_a8;
        plan_scratch(a, ops::gated_delta_net_workspace_capacity_bytes(NK, NV, T, T)); // the chunked recurrence's
    } else if (replay_conv) {
        const std::int32_t Wd = packed != nullptr ? T : batch->width, B = packed != nullptr ? 1 : batch->batch;
        auto layer    = state_.gdn->layer_view(index);
        Tensor o_rows = o.view({DV, NV, Wd, B});
        ops::gated_delta_net_replay_record_conv(qkv.view({C, Wd, B}), p.convolution, layer.conv, ab.slice(0, 0, NV),
                                                ab.slice(0, NV, NV), p.a_log, p.dt_bias, g.a_direct, scale,
                                                layer.recurrent, packed != nullptr ? batch->verify->sequence_slots : batch->slots,
                                                records.key, records.value, records.gate, o_rows, s, head_norm, packed);
    } else if (shape.verify) {
        // Speculative verification: the convolution and recurrence run from the live states
        // without changing them, and the recurrence's inputs are recorded for the commit fold.
        const std::int32_t Wd = batch->width, B = batch->batch;
        auto layer = state_.gdn->layer_view(index);
        ops::causal_conv1d_silu_from_states_split(qkv.view({C, Wd, B}), p.convolution, layer.conv,
                                                  batch->slots, q, k, v, s);
        Tensor o_rows = o.view({DV, NV, Wd, B});
        ops::gated_delta_net_replay_record(q.view({DK, NK, Wd, B}), k.view({DK, NK, Wd, B}), v.view({DV, NV, Wd, B}),
                                           gate.view({NV, Wd, B}), beta.view({NV, Wd, B}), scale, layer.recurrent,
                                           Tensor{}, batch->slots, records.key, records.value, records.gate,
                                           o_rows, s);
    } else if (shape.width > 1) {
        // One sequence of several positions (a prefill chunk): chunked recurrence.
        if (batch->batch != 1) { throw std::invalid_argument("Qwen4 GDN: multi-position calls hold one sequence"); }
        if (batch->host_slots.empty()) { throw std::invalid_argument("Qwen4 GDN: missing host slot"); }
        const std::int32_t slot = batch->host_slots[0];
        Tensor conv_state = state_.gdn->conv_slot(index, slot);
        if (!prefill_conv) { ops::causal_conv1d_silu_split(qkv, p.convolution, conv_state, conv_state, q, k, v, s); }
        Tensor state = state_.gdn->recurrent_slot(index, slot);
        ops::gated_delta_net(q.view({DK, NK, T}), k.view({DK, NK, T}), v.view({DV, NV, T}), gate, beta, scale,
                             /*normalize_qk=*/true, a, state, state, o, device_.execution_view(),
                             fast_.gdn_arithmetic);
    } else {
        // One position per sequence (decode): the recurrent update with device-chosen slots.
        auto layer = state_.gdn->layer_view(index);
        if (!fused_conv) {
            ops::causal_conv1d_silu_snapshot_split(qkv.view({C, 1, T}), p.convolution, layer.conv, Tensor{},
                                                   batch->slots, batch->slots, q, k, v, s);
        }
        Tensor o_batch = o.view({DV, NV, 1, T});
        if (g.a_direct) {
            ops::gated_delta_net_batch_update(q.view({DK, NK, 1, T}), k.view({DK, NK, 1, T}), v.view({DV, NV, 1, T}),
                                              gate.view({NV, 1, T}), beta.view({NV, 1, T}), scale, /*normalize_qk=*/true,
                                              layer.recurrent, batch->slots, batch->slots, o_batch, s);
        } else {
            // The gates are evaluated inside the update from the control projection (no gdn_gating kernel).
            ops::gated_delta_net_batch_update_gating(q.view({DK, NK, 1, T}), k.view({DK, NK, 1, T}),
                                                     v.view({DV, NV, 1, T}), ab.slice(0, 0, NV), ab.slice(0, NV, NV),
                                                     p.a_log, p.dt_bias, scale, /*normalize_qk=*/true, layer.recurrent,
                                                     batch->slots, batch->slots, o_batch, s, head_norm);
        }
    }
    const Tensor rows  = o.view({DV, NV * T});
    const Tensor gates = z.view({DV, NV * T});
    Tensor y = a.alloc(DType::BF16, {H, T});
    // The output projection's low-rank update reads the gated norm's BF16 output: no encoding producer then.
    const bool output_update = any_low_rank(updates, [](const LowRankUpdates& u) { return u.gdn_out.has_value(); });
    if (!output_update && !(scan_ != nullptr && eager_chunk_) && p.output.is_ggml() &&
        ops::ggml_a8_takes_encoded(p.output.ggml, VW, T, dense_routes(), p.output.input_perm, p.output.perm_block)) {
        // --a8-activations: the gated norm writes the output projection's 8-bit columns (no encoding launch; the
        // same words, so the same bits).
        Tensor encoded = a.alloc(DType::I32, {ops::ggml_a8_encoded_column_words(p.output.ggml, VW), T});
        if constexpr (kRuns<A>) {
            ops::gated_rmsnorm_ggml_a8_encoded(rows, p.norm, gates, gate_kind, config_.rms_norm_eps, p.output.input_perm,
                                               p.output.perm_block, p.output.ggml, encoded, s);
            Tensor* const outs[] = {&y};
            ops::ggml_linear_a8_encoded(encoded, VW, p.output.ggml, outs, s);
        }
        return y;
    }
    if (!output_update && producer_encodes(p.output, VW, T, dense_routes(), scan_ != nullptr && eager_chunk_)) {
        // The gated norm writes the output projection's input encoded (no encoding launch).
        ops::GgmlEncodedColumns encoded = alloc_encoded(a, VW, T);
        if constexpr (kRuns<A>) {
            ops::gated_rmsnorm_ggml_encoded(rows, p.norm, gates, gate_kind, config_.rms_norm_eps, p.output.input_perm,
                                            p.output.perm_block, encoded, s);
            Tensor* const outs[] = {&y};
            ops::ggml_linear_encoded(encoded, p.output.ggml, outs, s);
        }
        return y;
    }
    if (!output_update && !(scan_ != nullptr && eager_chunk_) && !p.output.is_ggml() && DV == 128 &&
        ops::linear_q8_encoded_supported(p.output.weight, p.output.policy, dense_routes())) {
        // The q8-dual-int8 routes (Dense8 prompt calls): the gated norm writes the output projection's int8 planes (no
        // BF16 output, no encoding launch; the same planes, so the same bits).
        Tensor encoded = a.alloc(DType::I32, {static_cast<std::int32_t>(
                                                  ops::linear_q8_encoded_bytes(p.output.weight, T, dense_routes()) / 4)});
        if constexpr (kRuns<A>) {
            ops::gated_rmsnorm_q8_encoded(rows, p.norm, gates, gate_kind, config_.rms_norm_eps, p.output.weight,
                                          dense_routes(), encoded, s);
            ops::linear_q8_encoded(encoded, p.output.weight, y, dense_routes(), s);
        }
        return y;
    }
    if (!joined_norm) { normed = a.alloc(DType::BF16, {DV, NV * T}); }
    if constexpr (kRuns<A>) {
        if (!joined_norm) {
            ops::gated_rmsnorm(rows, p.norm, gates, gate_kind, config_.rms_norm_eps, normed, device_.execution_view().on_stream(s));
        }
        scan_input(normed.view({VW, T}), scan_layer_, ActivationScan::Site::GdnOutput);
    }
    const LowRankUpdates* const own = call_updates(p.lora);
    project_output(a, normed.view({VW, T}), p.output, y, own != nullptr ? &own->gdn_out : nullptr,
                   updates_ ? &updates_->gdn_out : nullptr, s);
    return y;
}

template <class A>
Tensor Forward::attention_impl(A& ws, const AttentionParameters& p, const Tensor& x, const AttentionCall* call,
                               const AttentionShape& shape, const Tensor* x_a8) {
    const cudaStream_t s = device_.stream;
    const auto& a        = config_.attention;
    const std::int32_t T = x.ne[1], H = dim(config_.hidden_size);
    const std::int32_t QW = dim(a.query_width()), KW = dim(a.key_width()), D = dim(a.head_dim);
    const std::int32_t IH = dim(config_.qsa.index_heads), ID = dim(config_.qsa.index_head_dim);
    const std::int32_t index_rows = IH * ID + ID;
    // The MTP block's K/V-only chunk (in a prefill chunk, after the last layer) is no layer's attention input:
    // scan_layer_ still names the last layer.
    if constexpr (kRuns<A>) {
        if (!shape.kv_only) { scan_input(x, scan_layer_, ActivationScan::Site::QsaInput); }
    }
    Tensor q = ws.alloc(DType::BF16, {D, dim(a.heads), T});
    Tensor gate = ws.alloc(DType::BF16, {QW, T});
    Tensor k = ws.alloc(DType::BF16, {D, dim(a.kv_heads), T});
    Tensor v = ws.alloc(DType::BF16, {D, dim(a.kv_heads), T});
    Tensor iq = ws.alloc(DType::BF16, {ID, IH, T});
    Tensor ik;
    if (shape.key_records) {
        if constexpr (kRuns<A>) {
            ik = call->key_records.view({ID, T});
        } else {
            throw std::logic_error("Qwen4 forward: a plan covers prefill calls");
        }
    } else {
        ik = ws.alloc(DType::BF16, {ID, T});
    }
    const bool ggml = p.projection.is_ggml() && p.projection.input_perm == nullptr &&
                      (!p.index_projection || (p.index_projection->is_ggml() && p.index_projection->input_perm == nullptr));
    // The BF16 parent's Q8 copy (Parameters' parent_q8): prompt calls on the 8-bit dense route read it, and under
    // --a8-activations' qsa_parent_q8 decode and verification calls too (on 16-bit activations).
    const LinearParameters& parent =
        p.q8_projection && (ops::has_route(dense_routes(), ops::LinearRoutes::Q8Int8) || fast_.qsa_parent_q8)
            ? *p.q8_projection
            : p.projection;
    Tensor qf = q.view({QW, T}), kf = k.view({KW, T}), vf = v.view({KW, T}), iqf = iq.view({IH * ID, T});
    // linear_qsa_group_supported reads its parts' data, which a plan's tensors do not have (with_data).
    const std::array<Tensor, 6> group_parts{with_data(qf),  with_data(gate), with_data(kf),
                                            with_data(vf),  with_data(iqf),  with_data(ik)};
    if (ggml) {
        // A GGUF import: the projection and the index projection of x in one call (one encoding of
        // x), each part written to its own tensor.
        std::vector<ops::GgmlSegment> segments = p.projection.ggml;
        if (p.index_projection) {
            for (ops::GgmlSegment segment : p.index_projection->ggml) {
                segment.out_offset += 2 * QW + 2 * KW;
                segments.push_back(segment);
            }
        }
        const std::int32_t bounds[] = {0, QW, 2 * QW, 2 * QW + KW, 2 * QW + 2 * KW, 2 * QW + 2 * KW + IH * ID,
                                       2 * QW + 2 * KW + index_rows};
        Tensor* parts[] = {&qf, &gate, &kf, &vf, &iqf, &ik};
        if (x_a8 != nullptr) {
            if constexpr (kRuns<A>) {
                ops::ggml_linear_a8_encoded(*x_a8, H, ops::ggml_split_segments(segments, H, bounds), parts, s);
            }
        } else {
            project_ggml_split(x, segments, bounds, parts, ws, s, dense_routes());
        }
    } else if (!p.index_projection && !parent.is_ggml() &&
               ops::linear_qsa_group_supported(parent.weight,
                                               std::array<const Tensor*, 6>{&group_parts[0], &group_parts[1],
                                                                            &group_parts[2], &group_parts[3],
                                                                            &group_parts[4], &group_parts[5]}
                                                   .data(),
                                               parent.policy, dense_routes())) {
        // The parent writes its six parts directly (linear's bits), with no [rows,T] intermediate and no split_rows
        // copy: Flash-Next's [13952,2560] (candidates §7 D7: FP4-Local pp32768 / pp65536 +0.7 / +0.6 %, Dense8 flat,
        // 2026-10-28) and Qwen4-35B-A3B's [9856,2048] prompt copy on the 8-bit dense route.
        if constexpr (kRuns<A>) {
            Tensor* parts[] = {&qf, &gate, &kf, &vf, &iqf, &ik};
            ops::linear_qsa_group(x, parent.weight, parts, parent.policy, ws, s, dense_routes());
        } else {
            // linear_qsa_group's workspace is linear's for the parent problem (with the route's encoded activations).
            plan_scratch(ws, ops::linear_workspace_capacity_bytes(parent.weight.qtype, parent.weight.n,
                                                                  parent.weight.k, parent.policy, T, T,
                                                                  dense_routes()));
        }
    } else {
        Tensor projected = ws.alloc(DType::BF16, {2 * QW + 2 * KW + (p.index_projection ? 0 : index_rows), T});
        project(x, parent, projected, ws, s, dense_routes());
        if (p.index_projection) {
            Tensor indexed = ws.alloc(DType::BF16, {index_rows, T});
            project(x, *p.index_projection, indexed, ws, s);
            if constexpr (kRuns<A>) {
                Tensor* parts[]       = {&qf, &gate, &kf, &vf};
                Tensor* index_parts[] = {&iqf, &ik};
                ops::split_rows(projected, parts, s);
                ops::split_rows(indexed, index_parts, s);
            }
        } else if constexpr (kRuns<A>) {
            Tensor* parts[] = {&qf, &gate, &kf, &vf, &iqf, &ik};
            ops::split_rows(projected, parts, s);
        }
    }
    // A loop visit's or a --lora adapter's low-rank updates of q (its query and gate parents' rows), k and v, and (--lora)
    // the indexer's query and key (index_qk_proj's parts), before the norms and RoPE.
    const std::array<const LowRankUpdates*, 2> updates = low_ranks(p.lora);
    for (const LowRankUpdates* u : updates) {
        if (u == nullptr || !u->attention_input()) { continue; }
        const LowRankTarget targets[] = {{&u->query, qf},        {&u->query_gate, gate},
                                         {&u->key, kf},          {&u->value, vf},
                                         {&u->index_query, iqf}, {&u->index_key, ik}};
        low_rank(ws, x, targets, s);
    }
    // A storage's exact window is addressed by the sequences' state slots.
    ops::QsaKVLayer layer;
    ops::QsaBatch qsa_batch;
    bool attention_appends = false; // K4V2, and any storage with a window (ops/qsa.h QsaAppend)
    if constexpr (kRuns<A>) {
        layer = call->layer;
        if (layer.kv.window.present()) { layer.kv.window.slots = call->slots; }
        layer.held = call->held;
        attention_appends = layer.kv.storage == KvCacheStorage::Q4KeyVq2Value || layer.kv.window.present();
        qsa_batch         = ops::QsaBatch{.block_tables     = kv_.block_tables,
                                  .table_rows       = call->table_rows,
                                  .positions        = call->positions,
                                  .tail_slots       = call->slots,
                                  .rope_positions   = call->rope_positions,
                                  .block_start_rope = call->block_start_rope,
                                  .batch            = call->batch,
                                  .width            = call->width,
                                  .update_tails     = call->update_tails,
                                  .context_bound    = call->context_bound,
                                  .packed           = call->packed};
    }
    const std::int32_t KVH          = dim(a.kv_heads);
    const ops::QsaGeometry geometry = qsa_geometry(config_);
    // qsa-prepare-fused: every call (decode, verification, prefill and MTP chunks alike, so a position's
    // stored K and pooled keys do not depend on which route wrote them, as Replay and prefix-cache
    // equivalence require) normalizes and rotates Q, K, the index query and the pooled keys and appends
    // K/V and the tails in one kernel, FP32 from the projection rows into the cache codec. Q and the
    // index query are prepared in place.
    Tensor qn = q;
    ops::QsaAppend append{};
    // The attention's output and workspace, before the append: qsa_prepare leaves a wide call's window rows there.
    Tensor out;
    DeviceSpan span{};
    if (!shape.kv_only) {
        out  = ws.alloc(DType::BF16, {D, dim(a.heads), T});
        span = ws.alloc_bytes(ops::qsa_attention_workspace_bytes(geometry, T, max_context_, shape.storage));
    }
    if (fast_.qsa_prepare_fused && ops::qsa_prepare_supports(shape.storage)) {
        if constexpr (kRuns<A>) {
            const ops::QsaPrepareInputs inputs{.q = q, .k = k, .v = v, .index_q = iq, .index_k = ik};
            const ops::QsaPrepareNorms norms{.query       = p.query_norm,
                                             .key         = p.key_norm,
                                             .index_query = p.index_query_norm,
                                             .index_key   = p.index_key_norm};
            Tensor q_out  = shape.kv_only ? Tensor{} : q;
            Tensor iq_out = shape.kv_only ? Tensor{} : iq;
            ops::qsa_prepare(inputs, norms, call->tails, layer, qsa_batch, geometry, q_out, iq_out, s, span.data,
                             max_context_);
        }
        if (shape.kv_only) { return Tensor{}; }
    } else {
        qn        = ws.alloc(DType::BF16, {D, dim(a.heads), T});
        Tensor kn = ws.alloc(DType::BF16, {D, dim(a.kv_heads), T});
        if constexpr (kRuns<A>) {
            {
                Tensor qn_rows = qn.view({D, dim(a.heads) * T});
                Tensor kn_rows = kn.view({D, dim(a.kv_heads) * T});
                ops::rmsnorm(q.view({D, dim(a.heads) * T}), p.query_norm, config_.rms_norm_eps, true, qn_rows, s);
                ops::rmsnorm(k.view({D, dim(a.kv_heads) * T}), p.key_norm, config_.rms_norm_eps, true, kn_rows, s);
            }
            ops::rope(call->rope_positions, rope_, qn, kn, device_.execution_view().on_stream(s));

            // Append K/V of every sequence through its device-chosen table row, then the pooled index
            // keys. qsa_attention appends K4V2's and a windowed storage's K/V itself (a wide call stages
            // its window rows); a K/V-only call appends here.
            append = ops::QsaAppend{.k = kn.view({D, KVH, call->width, call->batch}),
                                    .v = v.view({D, KVH, call->width, call->batch})};
            if (!attention_appends || shape.kv_only) {
                const PagedKVBatchLayerView view{.k_pages       = layer.kv.k_pages,
                                                 .v_pages       = layer.kv.v_pages,
                                                 .k_scale_pages = layer.kv.k_scale_pages,
                                                 .v_scale_pages = layer.kv.v_scale_pages,
                                                 .block_tables  = kv_.block_tables,
                                                 .head_dim      = layer.kv.head_dim,
                                                 .num_kv_heads  = layer.kv.num_kv_heads,
                                                 .storage       = layer.kv.storage,
                                                 .window        = layer.kv.window,
                                                 .unpackable    = layer.kv.unpackable};
                ops::kv_cache_append_batch(append.k, append.v, call->positions.view({call->width, call->batch}),
                                           call->table_rows, view, s);
            }
            ops::qsa_pool_keys(ik, p.index_key_norm, call->tails, layer, qsa_batch, geometry, s);
        } else {
            (void)KVH;
        }
        if (shape.kv_only) { return Tensor{}; }
        if constexpr (kRuns<A>) { ops::qsa_index_query(iq, p.index_query_norm, call->rope_positions, geometry, s); }
    }

    if constexpr (kRuns<A>) {
        // The prepared index queries a caller takes (AttentionCall::index_query_out), as qsa_select reads them.
        if (call->index_query_out.data != nullptr) {
            const Tensor& dst          = call->index_query_out;
            const std::int32_t n       = dst.ne[1], from = call->index_query_column;
            const std::size_t row_bytes = 2ULL * static_cast<std::size_t>(config_.qsa.index_heads * config_.qsa.index_head_dim);
            if (dst.dtype != DType::BF16 || dst.ne[0] != dim(config_.qsa.index_heads * config_.qsa.index_head_dim) ||
                from < 0 || from + n > T || static_cast<std::size_t>(iq.nb[2]) != row_bytes) {
                throw std::invalid_argument("Qwen4 forward: index-query capture does not match the call");
            }
            CUDA_CHECK(cudaMemcpy2DAsync(dst.data, static_cast<std::size_t>(dst.nb[1]),
                                         static_cast<const std::byte*>(iq.data) + static_cast<std::size_t>(from) * row_bytes,
                                         row_bytes, row_bytes, static_cast<std::size_t>(n), cudaMemcpyDeviceToDevice, s));
        }
    }
    void* unpack = nullptr;
    if (shape.storage == KvCacheStorage::Bf16Packed && T > kQsaUnpackColumns && shape.batch == 1) {
        unpack = ws.alloc_bytes(ops::qsa_attention_unpack_bytes(geometry, max_context_)).data;
    }
    if constexpr (kRuns<A>) {
        ops::qsa_attention(qn, iq, layer, qsa_batch, geometry,
                           static_cast<float>(1.0 / std::sqrt(static_cast<double>(D))), max_context_, span.data,
                           span.bytes, out, s, attention_appends ? &append : nullptr, unpack);
    } else {
        (void)span, (void)unpack, (void)attention_appends, (void)call;
    }
    // Output gate: out * sigmoid(gate), then o_proj. Applying the gate in qsa_attention's split merge
    // (candidates §7.3 D7) measured flat (removed 2026-10-28).
    Tensor gated = out.view({QW, T});
    Tensor y     = ws.alloc(DType::BF16, {H, T});
    // The output projection's low-rank update reads the gated BF16 output: no encoding producer then.
    const bool output_update = any_low_rank(updates, [](const LowRankUpdates& u) { return u.output.has_value(); });
    if (!output_update && producer_encodes(p.output, QW, T, dense_routes(), scan_ != nullptr && eager_chunk_)) {
        // The gate writes the output projection's input encoded (no encoding launch).
        ops::GgmlEncodedColumns encoded = alloc_encoded(ws, QW, T);
        if constexpr (kRuns<A>) {
            ops::sigmoid_mul_ggml_encoded(gate, gated, p.output.input_perm, p.output.perm_block, encoded, s);
            Tensor* const outs[] = {&y};
            ops::ggml_linear_encoded(encoded, p.output.ggml, outs, s);
        }
        return y;
    }
    if (!output_update && !(scan_ != nullptr && eager_chunk_) && !p.output.is_ggml() &&
        ops::linear_q8_encoded_supported(p.output.weight, p.output.policy, dense_routes())) {
        // The q8-dual-int8 routes (Dense8 prompt calls): the gate writes the output projection's int8 planes (no gated
        // BF16 output, no encoding launch; the same planes, so the same bits).
        Tensor encoded = ws.alloc(DType::I32, {static_cast<std::int32_t>(
                                                   ops::linear_q8_encoded_bytes(p.output.weight, T, dense_routes()) / 4)});
        if constexpr (kRuns<A>) {
            ops::sigmoid_mul_q8_encoded(gate, gated, p.output.weight, dense_routes(), encoded, s);
            ops::linear_q8_encoded(encoded, p.output.weight, y, dense_routes(), s);
        }
        return y;
    }
    if constexpr (kRuns<A>) {
        ops::sigmoid_mul(gate, gated, s);
        scan_input(gated, scan_layer_, ActivationScan::Site::QsaOutput);
    }
    const LowRankUpdates* const own = call_updates(p.lora);
    project_output(ws, gated, p.output, y, own != nullptr ? &own->output : nullptr, updates_ ? &updates_->output : nullptr,
                   s);
    return y;
}

template <class A>
Tensor Forward::moe_impl(A& a, const MoeParameters& p, const Tensor& x, std::uint32_t layer, Tensor* route_tap,
                         const ForwardBatch* batch, const CallShape& shape, std::int32_t route_columns,
                         const Tensor* inject, Tensor* residual, std::int32_t route_skipped, const Tensor* streams,
                         const CallChunks& chunks, TrimmedCall trimmed) {
    const cudaStream_t s = device_.stream;
    const auto& m        = config_.moe;
    const std::int32_t T = x.ne[1], H = dim(config_.hidden_size), E = dim(m.experts), K = dim(m.top_k);
    // The low-rank updates: a --lora adapter's (the shared expert's and its score's), then a loop visit's (the
    // router's, the shared expert's).
    const std::array<const LowRankUpdates*, 2> updates = low_ranks(p.lora);
    if (updates_ != nullptr && updates_->shared() && p.shared_bank != nullptr) {
        throw std::logic_error("Qwen4 MoE: a visit that updates a shared expert bank runs it dense (prepare_loop)");
    }
    // A joint call's chunks (CallChunks: a pair call's two, a prefill group's one a lane): the router and the shared
    // expert pick their routes by the columns they are given, so each chunk's run on their own, as that chunk's own
    // call runs them; the routed experts run over every column.
    std::vector<std::pair<std::int32_t, std::int32_t>> call_chunks;
    if (chunks.count != 0) {
        std::int32_t from = 0;
        for (std::int32_t i = 0; i < chunks.count && i < kMaxCallChunks; ++i) {
            if (chunks.widths[static_cast<std::size_t>(i)] <= 0) { break; }
            call_chunks.emplace_back(from, chunks.widths[static_cast<std::size_t>(i)]);
            from += chunks.widths[static_cast<std::size_t>(i)];
        }
        if (chunks.count < 2 || chunks.count > kMaxCallChunks ||
            call_chunks.size() != static_cast<std::size_t>(chunks.count) || from != T || !eager_chunk_) {
            throw std::invalid_argument("Qwen4 MoE: a joint call's chunks must cover an eager call, 2 to 8 of them");
        }
    } else {
        call_chunks = {{0, T}};
    }
    Tensor logits = a.alloc(DType::FP32, {E + 1, T});
    // A prompt call's carried buffers (MoeCarry): this layer's combine inject is the call's persistent one.
    // Not a visit that runs a shared expert bank's layer dense (MoeParameters::shared_up): the carried buffers hold the
    // bank's job.
    const bool carried = carry_.enabled && (p.shared_bank != nullptr || !config_.moe.shared_bank) && inject != nullptr && residual != nullptr && inject->data == carry_.inject.data &&
                         chunks.count == 0 && trimmed.shared == nullptr && trimmed.routes == nullptr && T == carry_.inject.ne[1];
    ops::MoeRouting routing{carried && config_.expert_lora_down ? carry_.ids : a.alloc(DType::I32, {K, T}), carried ? carry_.weights : a.alloc(DType::FP32, {K, T}),
                            carried ? carry_.gate : a.alloc(DType::FP32, {T})};
    // The route log holds the call's last `logged` columns: all of them (written by the dispatch), or
    // the trailing ones (a layer walk's grouped call logs its last chunk), copied from the routing.
    const std::int32_t logged = route_columns < 0 ? T : std::min(route_columns, T);
    std::int32_t* route_log   = nullptr;
    std::int32_t* log_tail    = nullptr;
    if constexpr (kRuns<A>) {
        if (experts_.route_log != nullptr) {
            if (route_skipped < 0 || static_cast<std::size_t>(K) * (logged + route_skipped) > experts_.route_stride) {
                throw std::invalid_argument("Qwen4 MoE: route log is too small for this call");
            }
            std::int32_t* log = experts_.route_log + config_.stored_layer(layer) * experts_.route_stride;
            if (route_skipped > 0) {
                // A trimmed last layer's skipped columns route nowhere (the residency skips ids past its experts).
                CUDA_CHECK(
                    cudaMemsetAsync(log, 0xFF, static_cast<std::size_t>(K) * route_skipped * sizeof(std::int32_t), s));
                log += static_cast<std::size_t>(K) * route_skipped;
            }
            if (logged == T) {
                route_log = log;
            } else {
                log_tail = log;
            }
        }
    }
    // A shared expert bank (MoeConfig::shared_bank) is the call's last job: expert E with entries K*T + t, its outputs
    // the last T columns of `outputs` (design §8.6), in the routed bank's arithmetic.
    const bool shared_job = p.shared_bank != nullptr;
    const std::int32_t SJ = shared_job ? 1 : 0;
    const DeviceSpan dispatch_bytes = a.alloc_bytes(ops::moe_dispatch_bytes(E + SJ, (K + SJ) * T));
    ops::MoeDispatch dispatch{};
    // A trimmed last layer whose experts follow the untrimmed call's routes (TrimmedCall::routes, trimmed_routes): that
    // call's router and dispatch over its R columns (x is their trailing T), in plans and runs alike.
    const std::int32_t R = trimmed.routes != nullptr && trimmed_routes(p, trimmed.routes->ne[1]) ? trimmed.routes->ne[1] : 0;
    if (R > 0 && (R < T || trimmed.routes_chunk < 0 || trimmed.routes_chunk >= R ||
                  (kRuns<A> && static_cast<const std::byte*>(trimmed.routes->data) +
                                       static_cast<std::size_t>(R - T) * H * sizeof(std::uint16_t) !=
                                   static_cast<const std::byte*>(x.data)))) {
        throw std::invalid_argument("Qwen4 MoE: a trimmed call's columns must be its reference call's trailing ones");
    }
    Tensor route_logits;
    ops::MoeRouting route_routing{};
    DeviceSpan route_dispatch_bytes{};
    ops::MoeDispatch route_dispatch{};
    if (R > 0) {
        route_logits         = a.alloc(DType::FP32, {E + 1, R});
        route_routing        = {a.alloc(DType::I32, {K, R}), a.alloc(DType::FP32, {K, R}), a.alloc(DType::FP32, {R})};
        route_dispatch_bytes = a.alloc_bytes(ops::moe_dispatch_bytes(E + SJ, (K + SJ) * R));
    }
    bool streamed_chunk = false, route_plans = true;
    ops::MoeExpertSource source = {};
    if constexpr (!kRuns<A>) {
        (void)route_tap, (void)batch, (void)residual, (void)streams, (void)route_log, (void)dispatch_bytes;
        if (!eager_chunk_) { throw std::logic_error("Qwen4 forward: a plan covers prefill calls"); }
    } else {
    dispatch = ops::carve_moe_dispatch(dispatch_bytes.data, E + SJ, (K + SJ) * T);
    if (R > 0) {
        route_dispatch         = ops::carve_moe_dispatch(route_dispatch_bytes.data, E + SJ, (K + SJ) * R);
        dispatch.route_offsets = route_dispatch.offsets;
    }
    // Without a route tap or a streamed prefill chunk (whose host-side split reads the dispatch), the
    // route waits until the experts' source is known, so its kernel also plans the CPU-served misses.
    streamed_chunk = eager_chunk_ && batch != nullptr && batch->stream && experts_.stream != nullptr &&
                     experts_.stream->active();
    route_plans    = route_tap == nullptr && !streamed_chunk;
    source         = expert_source(p, layer);
    source.route_columns = R; // 0: the call's own (MoeExpertSource::route_columns)
    // --expert-tail-skip acts in generation rounds only; prefill, forced and scored tokens stay exact.
    if (batch != nullptr && batch->decode_round) { source.tail_skip_rank = experts_.tail_skip_rank; }
    // Prefill chunks (one sequence of many positions, run eagerly) overlap staging with compute.
    if (eager_chunk_ && experts_.overlap_stream != nullptr) {
        source.overlap_stream = experts_.overlap_stream;
        for (int i = 0; i < 5; ++i) { source.overlap_events[i] = experts_.overlap_events[static_cast<std::size_t>(i)]; }
    } else if (experts_.overlap_stream != nullptr) {
        // Decode and verification calls (one pass, possibly graph-captured): resident experts
        // compute while the misses stage on the same side stream.
        source.fork_stream    = experts_.overlap_stream;
        source.fork_events[0] = experts_.overlap_events[0];
        source.fork_events[1] = experts_.overlap_events[1];
        source.split_stream    = experts_.split_stream;
        source.split_events[0] = experts_.split_events[0];
        source.split_events[1] = experts_.split_events[1];
        if (experts_.landing != nullptr) {
            source.landing       = experts_.landing + static_cast<std::size_t>(config_.stored_layer(layer)) * experts_.landing_slots;
            source.landed        = experts_.landed + static_cast<std::size_t>(config_.stored_layer(layer)) * experts_.landing_slots;
            source.landing_slots = experts_.landing_slots;
        }
    }
    // While the host computes this call's misses, the CPU wait warms the next layer's weights into L2
    // in the order its dense chain reads them. A one-column call (plain decode) warms the chain up to
    // 40 MiB: tg512 plain 121.8 -> 123.3 tok/s against the attention mixer and 16 MiB of input (32 MiB
    // +0.7 %, 48-56 MiB alike, 64-80 MiB less). A wider call keeps that smaller set: under MTP the
    // wait is shorter and 48-64 MiB measured 0.4-1.4 % slower (design §19.3.20b). A GGUF import's
    // projections warm their segments in order.
    if (source.cpu.max_jobs > 0 && layer + 1 < config_.num_hidden_layers) {
        const auto& next = parameters_.layers[layer + 1];
        const bool whole_chain = T == 1;
        constexpr std::size_t kChainWarm = 40ULL << 20, kInputWarm = 16ULL << 20;
        std::array<std::pair<const void*, std::size_t>, 16> chain{};
        std::size_t spans = 0, queued = 0;
        const std::size_t budget = whole_chain ? kChainWarm : ~std::size_t{0};
        const auto add = [&](const void* data, std::size_t bytes) {
            if (spans < chain.size()) {
                chain[spans++] = {data, bytes};
                queued += std::min(bytes, budget - queued);
            }
        };
        // A linear's weights, at most `cap` bytes of them.
        const auto add_linear = [&](const LinearParameters& linear, std::int32_t k, std::size_t cap) {
            if (linear.weight.qtype == QType::BF16_P12) {
                // bf16_p12: the same leading rows of the code and exponent planes (two code bytes to one), as many
                // as the cap and the chain's budget leave room for.
                const std::size_t room = std::min(cap, budget - queued);
                const std::size_t rows =
                    std::min(static_cast<std::size_t>(linear.weight.n), room / (static_cast<std::size_t>(k) * 3 / 2));
                add(linear.weight.qdata, rows * k);
                add(linear.weight.qhigh, rows * k / 2);
                return;
            }
            if (linear.weight.qtype == QType::FP8_E4M3FN_G32_E8M0) {
                // MXFP8: every stage of its route reads codes and group scales together, and the scale
                // plane follows the codes, so it warms first (1/32 of the code bytes).
                const std::size_t scale_bytes = static_cast<std::size_t>(linear.weight.n) * (linear.weight.k / 32);
                const std::size_t code_bytes  = static_cast<std::size_t>(linear.weight.n) * linear.weight.k;
                add(linear.weight.scales, std::min(scale_bytes, cap));
                add(linear.weight.qdata, std::min(code_bytes, cap - std::min(scale_bytes, cap)));
                return;
            }
            if (!linear.is_ggml()) {
                add(linear.weight.payload, std::min(linear.weight.payload_bytes, cap));
                return;
            }
            for (const auto& segment : linear.ggml) {
                const std::size_t bytes = static_cast<std::size_t>(segment.rows) * ops::ggml_row_bytes(segment.format, k);
                add(segment.data, std::min(bytes, cap));
                cap -= std::min(bytes, cap);
                if (cap == 0) { break; }
            }
        };
        add(next.attn_hc.down.weight.payload, next.attn_hc.down.weight.payload_bytes);
        if (next.attn_hc.inject) { add(next.attn_hc.inject->weight.payload, next.attn_hc.inject->weight.payload_bytes); }
        add(next.attn_hc.up.weight.payload, next.attn_hc.up.weight.payload_bytes);
        const LinearParameters* input  = nullptr;
        const LinearParameters* output = nullptr;
        const LinearParameters* extra  = nullptr; // GDN control or the separate QSA index projection
        std::int32_t output_k          = 0;
        if (config_.layer_types[layer + 1] == MixerKind::Gdn) {
            const auto& g = std::get<GdnParameters>(next.mixer);
            input = &g.projection, extra = &g.control, output = &g.output;
            output_k = dim(config_.gdn.value_width());
        } else {
            const auto& attn = std::get<AttentionParameters>(next.mixer);
            input = &attn.projection, output = &attn.output;
            output_k = dim(config_.attention.query_width());
            if (attn.index_projection) { extra = &*attn.index_projection; }
        }
        add_linear(*input, H, whole_chain ? ~std::size_t{0} : kInputWarm);
        if (whole_chain) {
            if (extra != nullptr) { add_linear(*extra, H, ~std::size_t{0}); }
            add_linear(*output, output_k, ~std::size_t{0});
            add(next.mlp_hc.down.weight.payload, next.mlp_hc.down.weight.payload_bytes);
            if (next.mlp_hc.inject) { add(next.mlp_hc.inject->weight.payload, next.mlp_hc.inject->weight.payload_bytes); }
            add(next.mlp_hc.up.weight.payload, next.mlp_hc.up.weight.payload_bytes);
            add(next.moe.router.data, next.moe.router.bytes());
            if (next.moe.shared_bank != nullptr) {
                // The shared expert's record: the next call's resident last job.
                add(next.moe.shared_bank->planes.device_records, next.moe.shared_bank->shape().record_bytes());
            } else {
                add_linear(next.moe.shared_gate_up, H, ~std::size_t{0});
                if (next.moe.shared_up) { add_linear(*next.moe.shared_up, H, ~std::size_t{0}); }
                add_linear(next.moe.shared_down, dim(config_.moe.shared_intermediate), ~std::size_t{0});
            }
        }
        std::size_t left = whole_chain ? kChainWarm : ~std::size_t{0};
        int i = 0;
        for (std::size_t n = 0; n < spans && i < ops::MoeL2Warm::kSpans && left >= 16; ++n) {
            const auto [data, bytes] = chain[n];
            if (data == nullptr || reinterpret_cast<std::uintptr_t>(data) % 16 != 0 || bytes < 16) { continue; }
            const std::size_t take  = std::min(bytes, left);
            source.l2_warm.ptr[i]   = data;
            source.l2_warm.bytes[i] = take;
            left -= take;
            ++i;
        }
    }
    }
    if (shared_job) {
        source.shared_expert = E;
        source.shared_record = reinterpret_cast<const std::uint8_t*>(p.shared_bank->planes.device_records);
    }
    Tensor outputs = carried ? carry_.outputs : a.alloc(DType::BF16, {H, (K + SJ) * T});
    const std::int32_t max_jobs = std::min(E, K * T) + SJ;
    // The bank's wide route (expert_wide_a16, the plan's too) and narrow route.
    source.wide_a16   = expert_wide_a16(p);
    source.narrow_a16 = expert_narrow_a16(p);
    // The BF16 passes hold at most eight columns a job: a wider call takes them only where its dispatch splits its larger experts below,
    // else its narrow and wide jobs are exact. A block-FP8 bank's take the calls that have no wide jobs, whole.
    const QType bank_format = source.ggml.gate_up_format;
    const bool split_passes = T <= ops::offloaded_moe::kMaxColumns ||
                              (route_plans && max_jobs >= K * T && ops::moe_split_columns(source, T, K * T) != 0);
    if (source.narrow_a16 == ops::offloaded_moe::NarrowA16::kBf16 &&
        (shared_job || (bank_format == QType::FP8_E4M3FN_B128 ? T > ops::moe_narrow_call_columns(bank_format, source.wide_a16) : !split_passes))) {
        source.narrow_a16 = ops::offloaded_moe::NarrowA16::kExact;
    }
    // Where an expert may be on the SSD alone (the exclusive layout, the SSD tier) the calls keep their fetch channel, stage and land.
    source.misses_in_place = experts_.misses_in_place && source.narrow_a16 == ops::offloaded_moe::NarrowA16::kBf16;
    if (source.misses_in_place) {
        // The CPU service takes every miss it has room for. One left to the GPU is read over the link inside its kernel: with the staged
        // calls' shares (a third, 51/256 from eight columns) a miss cost 70 to 190 us of a round, with none 12 to 40 (Qwen4-35B-A3B FP8,
        // 26 December 2026).
        source.cpu.pcie_divisor    = 0;
        source.cpu.pcie_share      = 0;
        source.cpu.wide_share_from = 0;
        source.cpu.assist_share    = 0;
    }
    // expert_source keeps MoeExpertSource's shape; a plan's source is the default too.
    const DeviceSpan expert_ws = a.alloc_bytes(ops::moe_experts_workspace_bytes(source.shape, max_jobs, (K + SJ) * T, T,
                                                                                expert_call_activation(p), source.wide_a16));
    // A --lora adapter's terms on the routed experts and a shared expert bank's job (ops::ExpertLoraHook): written once the route is known, read by the experts'
    // kernels.
    const ops::MoeExpertLora every{.factors = p.expert_lora, .shared = p.shared_bank_lora}; // of the calls' adapters the one with the most terms
    ops::MoeExpertLora expert_lora = stock_lora_call() ? ops::MoeExpertLora{.factors = p.always_expert_lora, .shared = p.always_shared_bank_lora} : every;
    Tensor combine_u; // a wide combine's ranks of its down terms (ops::CombineLora::u)
    const bool terms_in_combine = inject != nullptr && T >= ops::kCombineLoraMinColumns && ops::combine_lora_takes(expert_lora);
    // Allocated where any call's adapter passes: a plan is made for no particular call, and the --lora adapter alone can pass where
    // the pair does not (IC-D162).
    const bool ranks_in_combine = inject != nullptr && T >= ops::kCombineLoraMinColumns &&
                                  (ops::combine_lora_takes(every) ||
                                   ops::combine_lora_takes(ops::MoeExpertLora{.factors = p.always_expert_lora, .shared = p.always_shared_bank_lora}));
    if (every.present()) {
        const std::int32_t rows = dim(m.intermediate), held = every.entries(K, T);
        const Tensor terms      = every.gate_up() ? a.alloc(DType::BF16, {2 * rows, held}) : Tensor{};
        const Tensor hidden_out = !every.down() ? Tensor{} : carried ? carry_.expert_h.slice(1, 0, held) : a.alloc(DType::BF16, {rows, held});
        if (terms_in_combine || ranks_in_combine) { combine_u = a.alloc(DType::FP32, {ops::kCombineLoraMaxRank, held}); }
        if constexpr (kRuns<A>) {
            if (expert_lora.present()) {
                expert_lora.down_in_combine = terms_in_combine && !ablate_cut(layer, AblateParameters::Lane::Mlp, batch).active();
                expert_lora.ids = static_cast<const std::int32_t*>(routing.ids.data);
                source.lora     = {.terms       = expert_lora.gate_up() ? static_cast<const std::uint16_t*>(terms.data) : nullptr,
                                   .h           = expert_lora.down() ? static_cast<std::uint16_t*>(hidden_out.data) : nullptr,
                                   .entries     = expert_lora.entries(K, T),
                                   .inter       = rows,
                                   .experts     = expert_lora.factors.present(),
                                   .always_only = stock_lora_call()};
                if (parameters_.model.options().dynamic_lora && cut_call_ == CutCall::Switched) { source.lora.lanes = lora_lanes_; }
                source.lora_call = &expert_lora;
                if (ops::moe_experts_take_down(x, expert_lora, source, max_jobs, expert_ws.data, outputs)) {
                    expert_lora.down_in_experts = true, expert_lora.down_in_combine = false;
                    source.lora.h = nullptr;
                }
            }
        } else {
            (void)terms, (void)hidden_out;
        }
    }
    const std::int32_t I = dim(m.shared_intermediate);
    // The dense shared expert's input and calls: x, as one call or a pair call's two chunks, else a trimmed last
    // layer's whole call (TrimmedCall::shared), whose trailing T columns are x.
    const Tensor& sx      = trimmed.shared != nullptr ? *trimmed.shared : x;
    const std::int32_t SW = sx.ne[1];
    std::vector<std::pair<std::int32_t, std::int32_t>> shared_chunks;
    if (trimmed.shared == nullptr && chunks.count != 0) {
        shared_chunks = call_chunks;
    } else {
        shared_chunks = {{0, SW}};
    }
    if (SW < T || (trimmed.shared != nullptr && sx.dtype != DType::BF16)) {
        throw std::invalid_argument("Qwen4 MoE: the shared expert's input must hold the MoE's columns");
    }
    // The dense shared expert's product and output (over its input), and the trailing T columns the combine reads; a
    // shared job's output is the call's last T columns.
    // A loop visit's low-rank updates of the shared expert: its gate and up project to BF16, take their updates, then
    // SiLU(gate) * up; its down takes its own after the projection. A --lora adapter's gate or up update composes the
    // gate/up projection the same way, and its down update keeps the BF16 product the down's update reads.
    const bool loop_shared    = updates_ != nullptr && updates_->shared();
    const LowRankUpdates* const shared_lora = updates[0];
    const bool lora_gate_up   = shared_lora != nullptr && (shared_lora->shared_gate || shared_lora->shared_up);
    const bool lora_down      = shared_lora != nullptr && shared_lora->shared_down.has_value();
    const bool shared_updates = loop_shared || lora_gate_up;
    // Under the 8-bit dense prompt route (Q8Int8) the Q8 gate/up projects to BF16 (shared_swiglu) and SiLU(gate) * up
    // writes the down projection's int8 planes (no BF16 product, no encoding launch; the same planes, so the same bits).
    // A --lora gate/up update adds to that BF16 projection first.
    const bool shared_encoded = !shared_job && !loop_shared && !lora_down && !(scan_ != nullptr && eager_chunk_) &&
                                !p.shared_gate_up.is_ggml() && !p.shared_down.is_ggml() &&
                                p.shared_gate_up.weight.qtype == QType::Q8_G32_FP16 &&
                                ops::has_route(dense_routes(), ops::LinearRoutes::Q8Int8) && I % 256 == 0 &&
                                ops::linear_q8_encoded_supported(p.shared_down.weight, p.shared_down.policy, dense_routes());
    Tensor product    = shared_job || shared_encoded ? Tensor{} : a.alloc(DType::BF16, {I, SW});
    Tensor shared_all = shared_job ? Tensor{} : carried && SW == T ? carry_.shared : a.alloc(DType::BF16, {H, SW});
    Tensor shared     = shared_job ? outputs.slice(1, K * T, T) : shared_all.slice(1, SW - T, T);
    // A --lora adapter's shared expert input site (gate, up, the router and the score: LoraSiteKind::SharedInput): one shrink of sx.
    // A decode or verification call's Q8 gate/up takes its terms in linear_swiglu's epilogue (before the SwiGLU); other
    // calls add them to the BF16 projection. The router's rows and the score's add their terms to the FP32 logits (x's columns of
    // the U, sx's trailing T), so with an update of either the shrink runs on this stream before the side stream forks; without
    // one only the shared expert reads U and its shrink runs first in the shared expert's own stream (off the call's
    // critical path when the shared expert forks early).
    const LoraSite* lora_sx_site = nullptr;
    Tensor lora_sx_u;
    bool lora_sx_in_shared = false;
    const bool lora_routing = shared_lora != nullptr && shared_lora->routing();
    if (shared_lora != nullptr && (shared_lora->shared_gate || shared_lora->shared_up || lora_routing)) {
        const LowRankTarget targets[] = {
            {&shared_lora->shared_gate, {}}, {&shared_lora->shared_up, {}}, {&shared_lora->router, {}}, {&shared_lora->shared_score, {}}};
        lora_sx_site = lora_site_of(targets);
        if (lora_sx_site != nullptr) {
            lora_sx_in_shared = !lora_routing;
            if (lora_sx_in_shared) {
                lora_sx_u = a.alloc(DType::BF16, {lora_sx_site->a.rows, sx.ne[1]});
            } else {
                lora_sx_u = lora_shrink_site(a, sx, *lora_sx_site, s);
            }
        }
    }
    // The gate/up terms of the columns [from, from + n) of sx: added into gate_up (BF16 [2I, n]).
    const auto lora_gate_up_terms = [&](Tensor& gate_up, std::int32_t from, std::int32_t n, cudaStream_t stream) {
        if (lora_sx_site == nullptr || !lora_gate_up) { return; }
        if constexpr (kRuns<A>) {
            const LowRankTarget targets[] = {{&shared_lora->shared_gate, gate_up.slice(0, 0, I)},
                                             {&shared_lora->shared_up, gate_up.slice(0, I, I)}};
            lora_add_terms(lora_sx_u.slice(1, from, n), *lora_sx_site, targets, stream);
        } else {
            (void)gate_up, (void)from, (void)n, (void)stream;
        }
    };
    // Each call of the dense shared expert as that call alone runs it: every gate/up projection, then every down.
    const auto run_shared = [&](cudaStream_t stream) {
        if (lora_sx_in_shared) {
            if constexpr (kRuns<A>) { ops::lora_shrink(sx, lora_call_weight(*lora_sx_site), lora_sx_u, stream); }
        }
        if (shared_encoded) {
            for (const auto [from, n] : shared_chunks) {
                auto scope       = a.scope();
                Tensor projected = a.alloc(DType::BF16, {2 * I, n});
                project(sx.slice(1, from, n), p.shared_gate_up, projected, a, stream, dense_routes());
                lora_gate_up_terms(projected, from, n, stream);
                Tensor encoded = a.alloc(DType::I32, {static_cast<std::int32_t>(
                                                          ops::linear_q8_encoded_bytes(p.shared_down.weight, n,
                                                                                       dense_routes()) / 4)});
                Tensor shared_chunk = shared_all.slice(1, from, n);
                if constexpr (kRuns<A>) {
                    ops::silu_mul_q8_encoded(projected.slice(0, 0, I), projected.slice(0, I, I), p.shared_down.weight,
                                             dense_routes(), encoded, stream);
                    ops::linear_q8_encoded(encoded, p.shared_down.weight, shared_chunk, dense_routes(), stream);
                }
            }
            return;
        }
        for (const auto [from, n] : shared_chunks) {
            Tensor product_chunk = product.slice(1, from, n);
            if (shared_updates && p.shared_up) {
                // A shared expert bank's layer run dense: gate and up are matrices of their own.
                auto scope = a.scope();
                Tensor gate = a.alloc(DType::BF16, {I, n}), up = a.alloc(DType::BF16, {I, n});
                project_composed(sx.slice(1, from, n), p.shared_gate_up, gate, a, stream, dense_routes(), eager_chunk_);
                project_composed(sx.slice(1, from, n), *p.shared_up, up, a, stream, dense_routes(), eager_chunk_);
                for (const LowRankUpdates* u : updates) {
                    if (u == nullptr) { continue; }
                    const LowRankTarget targets[] = {{&u->shared_gate, gate}, {&u->shared_up, up}};
                    low_rank(a, sx.slice(1, from, n), targets, stream);
                }
                if constexpr (kRuns<A>) { ops::silu_mul(gate, up, product_chunk, stream); }
                continue;
            }
            if (lora_gate_up && !loop_shared && lora_sx_site != nullptr && !eager_chunk_ && n <= kInvariantCallColumns &&
                !p.shared_gate_up.is_ggml() &&
                ops::linear_swiglu_lora_supported(p.shared_gate_up.weight.qtype, p.shared_gate_up.weight.n,
                                                  p.shared_gate_up.weight.k, ops::LinearPolicy::A16ColumnInvariant)) {
                // The fused SwiGLU's column-invariant route (a column's bits as at every decode width) with the gate
                // and up terms in its epilogue.
                const LoraPart parts[] = {{&shared_lora->shared_gate, I}, {&shared_lora->shared_up, I}};
                if (const std::optional<ops::LoraAddend> term = lora_parent(lora_sx_u.slice(1, from, n), parts)) {
                    if constexpr (kRuns<A>) {
                        ops::linear_swiglu(sx.slice(1, from, n), p.shared_gate_up.weight, product_chunk,
                                           ops::LinearPolicy::A16ColumnInvariant, a, stream, ops::LinearRoutes::Exact,
                                           &*term);
                    }
                    continue;
                }
            }
            if (shared_updates) {
                auto scope = a.scope();
                Tensor gate_up = a.alloc(DType::BF16, {2 * I, n});
                // A prompt call on q8-dual-int8's route takes the gate/up terms after the rounding in the projection's
                // epilogue (linear_lora_rounded: the bits of the projection and lora_gate_up_terms).
                std::optional<ops::LoraAddend> rounded;
                if (lora_gate_up && lora_sx_site != nullptr && !p.shared_gate_up.is_ggml() &&
                    ops::linear_lora_rounded_supported(p.shared_gate_up.weight, n, p.shared_gate_up.policy,
                                                       dense_routes(), lora_sx_site->rank)) {
                    const LoraPart parts[] = {{&shared_lora->shared_gate, I}, {&shared_lora->shared_up, I}};
                    rounded                = lora_parent(lora_sx_u.slice(1, from, n), parts);
                }
                if (rounded) {
                    if constexpr (kRuns<A>) {
                        ops::linear_lora_rounded(sx.slice(1, from, n), p.shared_gate_up.weight, gate_up,
                                                 p.shared_gate_up.policy, a, stream, dense_routes(), *rounded);
                    } else {
                        plan_scratch(a, ops::linear_workspace_capacity_bytes(
                                            p.shared_gate_up.weight.qtype, p.shared_gate_up.weight.n,
                                            p.shared_gate_up.weight.k, p.shared_gate_up.policy, n, n, dense_routes()));
                    }
                } else {
                    project_composed(sx.slice(1, from, n), p.shared_gate_up, gate_up, a, stream, dense_routes(),
                                     eager_chunk_);
                    lora_gate_up_terms(gate_up, from, n, stream);
                }
                if (loop_shared) {
                    const LowRankTarget targets[] = {{&updates_->shared_gate, gate_up.slice(0, 0, I)},
                                                     {&updates_->shared_up, gate_up.slice(0, I, I)}};
                    low_rank(a, sx.slice(1, from, n), targets, stream);
                }
                if constexpr (kRuns<A>) {
                    ops::silu_mul(gate_up.slice(0, 0, I), gate_up.slice(0, I, I), product_chunk, stream);
                }
                continue;
            }
            shared_swiglu(sx.slice(1, from, n), p.shared_gate_up, product_chunk, a, stream, dense_routes());
        }
        if constexpr (kRuns<A>) { scan_input(product, layer, ActivationScan::Site::SharedDown); }
        for (const auto [from, n] : shared_chunks) {
            Tensor shared_chunk = shared_all.slice(1, from, n);
            project_output(a, product.slice(1, from, n), p.shared_down, shared_chunk,
                           shared_lora ? &shared_lora->shared_down : nullptr, updates_ ? &updates_->shared_down : nullptr,
                           stream);
        }
    };
    // The shared expert runs while the host computes the CPU-served misses, and in decode and
    // verification calls on its own stream while the routed experts compute too. It reads only x,
    // and its scoped workspace lies past every buffer the routed experts use; this stream allocates
    // nothing more until the join. Eager prefill chunks keep the serial order: the side stream there
    // (candidates W18) measured flat twice (removed 2026-10-28).
    const bool side = !eager_chunk_ && experts_.shared_stream != nullptr;
    bool early = false, shared_early = false, front = false;
    if constexpr (kRuns<A>) {
    // A decode or verification call of a few columns whose experts all lie in VRAM: the router, the route, the dispatch and the experts'
    // encoding in one kernel, beside whose end the experts start. Not where something adds to the router's logits.
    front = !eager_chunk_ && experts_.front_exchange != nullptr && R == 0 && route_plans && log_tail == nullptr && !shared_job &&
            updates_ == nullptr && !lora_routing && source.lora.terms == nullptr && routing.mask.valid == nullptr &&
            ops::moe_front_admits(x, p.router, p.shared_score, source, K, max_jobs, expert_ws.data, outputs);
    // The routed experts' activation encoding needs x alone, so it runs on the side stream beside the router and
    // the route (it followed the route on the call's critical path, ~3 us a layer); a call without one (an NVFP4
    // W4A16 bank) forks nothing: the empty fork and join alone cost Dense8 MTP decode 1.4 %. 16K decode, 3 runs each
    // (2026-10-29): IQ3_S 265.5 -> 267.7 tok/s with the fork, Dense8 243.9 either way.
    early = side && !front && ops::moe_experts_prepares(x, source, max_jobs, expert_ws.data, outputs);
    // ForwardExperts::shared_early: the shared expert forks at the layer's input (after the encoding, when the call
    // has one) on the side stream at once, beside the router and the route's plan (a nearly idle device), instead of
    // after the plan beside the routed experts. Its scoped workspace lies past every buffer this call allocated, and
    // this stream allocates nothing until the join.
    // Not on a loop visit with low-rank updates, or under a --lora update of the shared expert's score of a trimmed
    // call's routes: the router's or that score's update allocates on this stream after the fork.
    shared_early = side && !shared_job && experts_.shared_early && scan_ == nullptr && updates_ == nullptr &&
                   !(lora_routing && (R > 0 || lora_sx_site == nullptr));
    if (early || shared_early) {
        CUDA_CHECK(cudaEventRecord(experts_.shared_events[2], s));
        CUDA_CHECK(cudaStreamWaitEvent(experts_.shared_stream, experts_.shared_events[2], 0));
        if (early) {
            ops::moe_experts_prepare(x, source, max_jobs, expert_ws.data, outputs, experts_.shared_stream);
            CUDA_CHECK(cudaEventRecord(experts_.shared_events[3], experts_.shared_stream));
        }
        if (shared_early) {
            run_shared(experts_.shared_stream);
            CUDA_CHECK(cudaEventRecord(experts_.shared_events[1], experts_.shared_stream));
        }
    }
    }
    cudaStream_t shared_s = s;
    if constexpr (!kRuns<A>) {
        // A plan routes the copy-ahead's guess wherever the call may be gated (CallShape::may_gate): run mode
        // allocates its routing below when the stream's gated call reads it ahead.
        (void)log_tail, (void)logged, (void)route_plans, (void)streamed_chunk, (void)side;
        // The updates' workspace (run mode adds into the logits above).
        if (updates_ != nullptr && updates_->router) {
            const LowRankTarget targets[] = {{&updates_->router, logits}};
            low_rank(a, x, targets, s);
        }
        if (lora_routing && (R > 0 || lora_sx_site == nullptr)) {
            const LowRankTarget targets[] = {{&shared_lora->router, logits.slice(0, 0, E)}, {&shared_lora->shared_score, logits.slice(0, E, 1)}};
            low_rank(a, x, targets, s);
        }
        if (shape.may_gate && layer + 1 < config_.num_hidden_layers) {
            (void)a.alloc(DType::I32, {E});
            (void)a.alloc_bytes(ops::moe_route_counts_workspace_bytes(E));
        }
    } else {
    (void)shape;
    const Tensor* rows[] = {&p.router, &p.shared_score};
    // A --lora update of the router and of the shared expert's score adds to their FP32 logits (rows [0, E) and E), per chunk as the
    // router runs.
    const auto route = [&](const Tensor& input, Tensor& out, std::int32_t from, std::int32_t n) {
        const Tensor input_chunk = input.slice(1, from, n);
        Tensor out_chunk         = out.slice(1, from, n);
        if (lora_routing && &input == &x && lora_sx_site != nullptr && !eager_chunk_ &&
            n <= kInvariantCallColumns && n <= ops::kProjectionFp32LoraMaxColumns) {
            // A decode or verification call: the terms in the router's epilogue.
            const LoraPart parts[] = {{&shared_lora->router, E}, {&shared_lora->shared_score, 1}};
            if (const std::optional<ops::LoraAddend> term = lora_parent(lora_sx_u.slice(1, SW - T + from, n), parts)) {
                ops::projection_fp32(input_chunk, rows, out_chunk, *term, s);
                return;
            }
        }
        if (fast_.router_mma && n >= kRouterMmaMinColumns) {
            ops::projection_fp32_router_mma(input_chunk, rows, out_chunk, s);
        } else {
            ops::projection_fp32(input_chunk, rows, out_chunk, s);
        }
        if (lora_routing) {
            const LowRankTarget targets[] = {{&shared_lora->router, out_chunk.slice(0, 0, E)}, {&shared_lora->shared_score, out_chunk.slice(0, E, 1)}};
            if (&input == &x && lora_sx_site != nullptr) {
                lora_add_terms(lora_sx_u.slice(1, SW - T + from, n), *lora_sx_site, targets, s);
            } else {
                low_rank(a, input_chunk, targets, s);
            }
        }
    };
    if (R > 0) {
        // The reference call's router, per chunk as that call runs it, and its dispatch: each kept entry's route goes by
        // its expert's entry count there (MoeDispatch::route_offsets, the shared job's R included). The kept columns'
        // logits are its trailing T, so their routing is its own bit for bit.
        const std::int32_t first = trimmed.routes_chunk > 0 ? trimmed.routes_chunk : R;
        route(*trimmed.routes, route_logits, 0, first);
        if (first < R) { route(*trimmed.routes, route_logits, first, R - first); }
        ops::moe_route_dispatch(route_logits, K, route_routing, route_dispatch, nullptr, s, ops::RouterLogits::kFp32,
                                shared_job);
        CUDA_CHECK(cudaMemcpyAsync(logits.data, route_logits.slice(1, R - T, T).data, logits.bytes(),
                                   cudaMemcpyDeviceToDevice, s));
    } else if (!front) {
        for (const auto [from, n] : call_chunks) {
            if (n > 0) { route(x, logits, from, n); }
        }
    }
    if (updates_ != nullptr && updates_->router) {
        // A loop visit's low-rank update of the router: its expert logits (not the shared gate's row), FP32.
        if (R > 0 || chunks.count != 0) { throw std::logic_error("Qwen4 MoE: a loop visit's MoE is never trimmed or joint"); }
        const LowRankTarget targets[] = {{&updates_->router, logits.slice(0, 0, E)}};
        low_rank(a, x, targets, s);
    }
    if (!route_plans) {
        ops::moe_route_dispatch(logits, K, routing, dispatch, route_log, s, ops::RouterLogits::kFp32, shared_job);
    }
    if (route_tap != nullptr &&
        cudaMemcpyAsync(route_tap->data, routing.ids.data, routing.ids.bytes(), cudaMemcpyDeviceToDevice, s) !=
            cudaSuccess) {
        throw std::runtime_error("Qwen4 forward: route tap copy failed");
    }
    // A streamed prefill chunk: the layer's copied-ahead experts are read from the ring.
    ExpertStream* const streaming = streamed_chunk ? experts_.stream : nullptr;
    // The copy-ahead (ExpertStream::plan_ahead, candidates BX-09): a gated call also routes a guess of the next
    // layer's MoE input through the next layer's router and copies the experts that guess makes heavy while this layer
    // ends, so the link does not wait idle for the next layer's routing. Placement only: the same record bytes are read.
    // A trimmed last layer (YC-01) routes only its kept columns: guessing it from the whole call would copy for nothing.
    const bool trims_next = batch != nullptr && batch->trim_last_layer && layer + 2 == config_.num_hidden_layers &&
                            last_layer_kept(T) > 0;
    const bool ahead = streaming != nullptr && streaming->gated() && batch->release_stream &&
                       layer + 1 < config_.num_hidden_layers && !trims_next && streams != nullptr &&
                       streams->ne[1] == T;
    if (streaming != nullptr && streaming->gated()) {
        // A gated call (design §19.3.12): the layer's routing decides which experts the link copies
        // and which the CPU serves. The CPU takes exactly the experts the stream leaves out: every
        // narrow miss is offered (no PCIe share), capped at the policy's count.
        auto* offsets = static_cast<std::int32_t*>(split_offsets_.data());
        CUDA_CHECK(cudaMemcpyAsync(offsets, dispatch.offsets, (static_cast<std::size_t>(E) + 1) * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, s));
        if (ahead) {
            // The route has read `logits`, so the guess reuses them. It decides placement only, so the
            // router's tensor-core form serves every model (a gated call has at least 256 columns). The guess
            // input (candidates YH-02, imp #3052): the streams normed with the next layer's own MLP norm weights and
            // averaged without the mixer's gates, closer to that layer's MoE input than this layer's x. It lives in
            // `shared` ([H, T]): a gated call is an eager chunk, whose shared expert writes it later on this stream,
            // after the router has read the guess.
            const auto& next          = parameters_.layers[layer + 1].moe;
            const Tensor* next_rows[] = {&next.router, &next.shared_score};
            Tensor& guess_input       = shared;
            ops::hyper_connection_normed_stream_mean(*streams, parameters_.layers[layer + 1].mlp_hc.norm,
                                                     dim(config_.hc.streams), config_.rms_norm_eps, guess_input, s);
            ops::projection_fp32_router_mma(guess_input, next_rows, logits, s);
            // The copy-ahead reads only each expert's guessed columns: the routing's counts, without its weights, gate
            // or job lists (candidates RX-99).
            const Tensor counts         = a.alloc(DType::I32, {E});
            const DeviceSpan count_work = a.alloc_bytes(ops::moe_route_counts_workspace_bytes(E));
            ops::moe_route_counts(logits, K, static_cast<std::int32_t*>(counts.data), count_work.data, s);
            CUDA_CHECK(cudaMemcpyAsync(offsets + E + 1, counts.data, static_cast<std::size_t>(E) * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToHost, s));
        }
        // A trimmed call following its reference's routes (R > 0, which copies nothing ahead): the reference's
        // offsets, after this call's.
        if (R > 0) {
            if (ahead) { throw std::logic_error("Qwen4 MoE: a trimmed last layer copies nothing ahead"); }
            CUDA_CHECK(cudaMemcpyAsync(offsets + E + 1, route_dispatch.offsets,
                                       (static_cast<std::size_t>(E) + 1) * sizeof(std::int32_t), cudaMemcpyDeviceToHost, s));
        }
        CUDA_CHECK(cudaEventRecord(split_ready_, s));
        CUDA_CHECK(cudaEventSynchronize(split_ready_));
        for (std::int32_t e = 0; e < E; ++e) { split_columns_[static_cast<std::size_t>(e)] = offsets[e + 1] - offsets[e]; }
        if (R > 0) {
            // An expert of this call that its reference makes wide is wide here too (the CPU computes narrow jobs only):
            // the split prices it at the reference's columns, and only the link takes it.
            const std::int32_t* reference = offsets + E + 1;
            for (std::int32_t e = 0; e < E; ++e) {
                const std::int32_t columns = reference[e + 1] - reference[e];
                auto& own                  = split_columns_[static_cast<std::size_t>(e)];
                if (own > 0 && columns > ops::offloaded_moe::kMaxColumns) { own = columns; }
            }
        }
        std::fill(split_cpu_.begin(), split_cpu_.end(), std::uint8_t{0});
        // Experts copied ahead for this layer are on their way: the CPU split neither takes nor prices them.
        std::copy(split_columns_.begin(), split_columns_.end(), split_priced_.begin());
        streaming->mask_ahead(layer, split_priced_);
        const std::uint32_t cpu = batch->split && experts_.split != nullptr && source.cpu.max_jobs > 0
                                      ? experts_.split->choose(layer, T, split_priced_, split_cpu_)
                                      : 0U;
        split_streamed_experts_ += streaming->plan_layer(layer, split_columns_, split_cpu_);
        split_cpu_experts_ += cpu;
        if (cpu > 0) {
            // The call takes the channel's connection and arithmetic and only the link share the policy names (a
            // share field added later stays at its "none"): below split_keep_columns the assisted calls' share of
            // the split's experts, below split_wide_keep_below the wide calls' share, else none, so they all go to
            // the CPU. Until 2026-11-04 the call reset the shares one by one and missed the wide calls' and the
            // assisted calls': from 11-02 every split call kept 51/256 or more of its CPU experts on the link
            // (Flash-Next design §19.3.50).
            const ops::MoeCpuChannel& channel = source.cpu;
            ops::MoeCpuChannel split;
            split.request         = channel.request;
            split.x               = channel.x;
            split.y               = channel.y;
            split.done            = channel.done;
            split.status          = channel.status;
            split.heartbeat       = channel.heartbeat;
            split.sequence        = channel.sequence;
            split.message         = channel.message;
            split.message_x       = channel.message_x;
            split.layer           = channel.layer;
            split.max_jobs        = channel.max_jobs;
            split.max_job_columns = channel.max_job_columns;
            split.narrow_a16      = channel.narrow_a16;
            split.ggml_a8         = channel.ggml_a8;
            split.expert_lora     = channel.expert_lora;
            // The service's expert geometry: without it the split channel kept Flash-Next's, and moe_experts refused
            // Qwen4-35B-A3B's first split call (an offloaded NVFP4 35B failed every prompt the split took, 2026-12-06).
            split.shape           = channel.shape;
            // 4,096 stays the assisted share ramp's end; a wider gated call keeps no assisted share (split_keep_columns).
            split.max_columns     = std::max(T, ops::offloaded_moe::kMaxCpuCallColumns);
            split.pcie_divisor    = 0;
            split.wide_from       = 1;
            split.wide_jobs       = static_cast<std::int32_t>(cpu);
            if (T < experts_.split_keep_columns) {
                split.assist_share      = channel.assist_share;
                split.assist_share_wide = channel.assist_share_wide;
                split.assist_ramp_from  = channel.assist_ramp_from;
            } else if (T < experts_.split_wide_keep_below) {
                split.wide_share      = channel.wide_share;
                split.wide_share_from = channel.wide_share_from;
            }
            source.cpu            = split;
        } else {
            source.cpu = ops::MoeCpuChannel{};
        }
    }
    if (streaming != nullptr) {
        streaming->before_experts(layer, s);
        source.prefetched      = streaming->slots(layer);
        source.prefetch_base   = streaming->base();
        source.prefetch_stride = streaming->pitch(); // the ring's slots: the largest record
        // Every expert not resident when the chunk began has a ring slot and every record is in RAM:
        // the call stages nothing, so it runs as one pass over every job instead of staging passes of
        // half the slots (13 for a 16,384-column call of the layer walk). An expert a decode round
        // evicted since is read in place from its host record (the same bytes, so the same bits). With the
        // SSD tier, while no expert left both tiers since the span began (stream_whole), an expert evicted
        // since is still in its held frame or in RAM: IQ3_S's exclusive 16K prefill ran 13 passes a layer,
        // 6,500 against the full layout's 6,794 tok/s (2026-10-29).
        if (streaming->complete(layer) && (experts_.host_tables.empty() || batch->stream_whole)) {
            // CSF records cannot be read in place: the evicted ones are staged, still in one pass when they fit the
            // slots (else the call keeps its staging passes).
            const bool csf = source.host_csf != nullptr || source.host_csf_pitch != 0;
            if (!csf || static_cast<std::int32_t>(streaming->uncovered(layer)) <= source.staging_slots) {
                if (csf) {
                    source.one_pass = true;
                } else {
                    source.staging_slots = 0;
                }
                source.overlap_stream = nullptr;
                source.fetch          = {}; // nothing is SSD-only: an unserved record would fail the call
            }
        }
    }
    // The multiplicity miss planner (ForwardExperts::mult_cost_params): applies to every CPU-served
    // generation round (single- or multi-lane decode, pair speculation, n-gram tree, and multi-lane
    // verification up to `source.cpu.max_columns`); prefill/forced/scored calls clear
    // `plan_cost_params` so they keep the divisor/share CPU plan, with its own job cap.
    if (batch == nullptr || !batch->decode_round || source.cpu.request == nullptr || T > source.cpu.max_columns) {
        source.plan_cost_params = nullptr;
    }
    if (source.plan_cost_params == nullptr && experts_.unplanned_cpu_jobs > 0) {
        source.cpu.max_jobs = std::min(source.cpu.max_jobs, experts_.unplanned_cpu_jobs);
    }
    // An expert with more than 8 columns holds several jobs where the call then needs no wide pass (moe_split_columns).
    if (route_plans && !eager_chunk_ && !shared_job && max_jobs >= K * T) {
        dispatch.split_columns = ops::moe_split_columns(source, T, K * T);
    }
    bool front_planned = false; // the front made the CPU plan too
    if (front) {
        front_planned = ops::moe_front(x, p.router, p.shared_score, K, experts_.front_exchange, routing, dispatch, route_log, source, max_jobs, expert_ws.data,
                       outputs, s);
    }
    const bool planned = !front && route_plans &&
                         ops::moe_route_dispatch_plan(logits, K, routing, dispatch, route_log, x, source, max_jobs, expert_ws.data,
                                                      outputs, s, ops::RouterLogits::kFp32, shared_job);
    if (log_tail != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(log_tail, static_cast<const std::int32_t*>(routing.ids.data) + static_cast<std::size_t>(K) * (T - logged),
                                   static_cast<std::size_t>(K) * logged * sizeof(std::int32_t), cudaMemcpyDeviceToDevice, s));
    }
    if (early) { CUDA_CHECK(cudaStreamWaitEvent(s, experts_.shared_events[3], 0)); }
    if (side && !shared_early && !shared_job) {
        CUDA_CHECK(cudaEventRecord(experts_.shared_events[0], s));
        CUDA_CHECK(cudaStreamWaitEvent(experts_.shared_stream, experts_.shared_events[0], 0));
        shared_s = experts_.shared_stream;
    }
    ops::moe_experts(x, dispatch, source, K, max_jobs, expert_ws.data, outputs, s, /*wait_for_cpu=*/false, planned || front_planned,
                     /*x_prepared=*/early || front);
    if (experts_.ahead_stream != nullptr && !eager_chunk_) { // weights_ahead's start: the memory is free once these have ended
        CUDA_CHECK(cudaEventRecord(experts_.ahead_events[0], s));
        experts_marked_ = true;
    }
    if (streaming != nullptr && batch->release_stream) { streaming->after_experts(layer, s); }
    if (ahead) {
        // The next layer's guessed experts follow this layer's copies on the link (their counts landed with the split).
        const auto* guessed = static_cast<const std::int32_t*>(split_offsets_.data()) + E + 1;
        std::copy(guessed, guessed + E, guess_columns_.begin());
        // Copied ahead: the guessed experts of more than ExpertStream::ahead_rows(T) columns (T / 64, at least 8;
        // design §19.3.12).
        (void)streaming->plan_ahead(layer + 1, guess_columns_, runtime::expert_offload::ExpertStream::ahead_rows(T), 0);
    }
    }
    if (!shared_early && !shared_job) {
        if constexpr (kRuns<A>) { scan_input(sx, layer, ActivationScan::Site::SharedInput); }
        run_shared(shared_s);
    }
    // y = bf16(sum_i w_i y_i + s y_shared): the routed entries (a shared job's T columns follow them).
    const Tensor routed = shared_job ? outputs.slice(1, 0, K * T) : outputs;
    if constexpr (kRuns<A>) {
        ops::moe_experts_cpu_wait(x, dispatch, source, max_jobs, expert_ws.data, outputs, s);
        if (side && !shared_job) {
            if (!shared_early) { CUDA_CHECK(cudaEventRecord(experts_.shared_events[1], shared_s)); }
            CUDA_CHECK(cudaStreamWaitEvent(s, experts_.shared_events[1], 0));
        }
        if (inject != nullptr) {
            // An --ablate cut on this layer's MLP lane joins the fused combine; without one the inject is unchanged.
            // A switched cut indexes the call's sequences by column: only a call's whole MoE (no trimmed or joint
            // part: those are eager prompt calls of one cut state).
            if (cut_call_ == CutCall::Switched && (route_skipped != 0 || chunks.count != 0 || T != batch->batch * batch->width)) {
                throw std::logic_error("Qwen4 forward: a switched --dynamic-ablation cut over part of a call");
            }
            ops::CombineLora down{};
            if (expert_lora.down_in_combine) { down = ops::combine_lora(expert_lora, source.lora, K, T); }
            if (const ops::DirectionCut cut = ablate_cut(layer, AblateParameters::Lane::Mlp, batch); cut.active()) {
                ops::moe_combine_cut_inject(routed, routing, shared, cut, *inject, *residual, s);
            } else if (carried && layer + 1 < config_.num_hidden_layers && batch != nullptr &&
                       (batch->draft_features.data == nullptr || (taps_mixer_inputs() && !parameters_.loop)) &&
                       !parameters_.layers[layer + 1].ple && routing.mask.valid == nullptr && !loop_step_at(layer + 1) &&
                       combine_mix_takes(parameters_.layers[layer + 1].attn_hc, T)) {
                // The next layer's mix forms the combine (layer_impl; nothing reads the residual before it: not a
                // visit whose loop step reads or rewrites the stack first, loop_before). DFlash2 features stay out of
                // the way when the drafter taps mixer inputs (RX-121, 2026-12-14): it reads the next layer's mixer
                // input, formed after the combine (capture_mixer_input), never this residual; a stream-mean drafter
                // reads the residual at the layer's end (capture_draft_features) and keeps the combine here, as does
                // a loop adapter's call.
                carry_.moe     = ops::MoeCombinePending{routed, routing.weights, routing.shared_gate, shared, down};
                carry_.pending = true;
            } else {
                if (down.present()) {
                    ops::expert_lora_combine_ranks(down, K, T, combine_u, s);
                    down.u = static_cast<const float*>(combine_u.data);
                }
                ops::moe_combine_inject(routed, routing, shared, *inject, *residual, s, down.present() ? &down : nullptr);
            }
            return Tensor{};
        }
    } else if (inject != nullptr) {
        (void)early, (void)expert_ws, (void)routed;
        return Tensor{};
    }
    Tensor y = a.alloc(DType::BF16, {H, T});
    if constexpr (kRuns<A>) { ops::moe_combine(routed, routing, shared, y, s); }
    return y;
}


ops::MoeExpertSource Forward::expert_source(const MoeParameters& p, std::uint32_t layer) const {
    // A 16-bit bank's W4A4 prompt call reads the checkpoint's W4A4 scalars (MoeParameters::prompt_scales), a W4A4 bank's
    // W4A16 decode call the stored multipliers (MoeParameters::decode_scales).
    const ops::offloaded_moe::ExpertActivation activation = expert_call_activation(p);
    ops::MoeExpertSource source{.frame_base   = experts_.frame_bases.empty() ? nullptr : experts_.frame_bases.at(layer),
                                .frames       = experts_.frames.at(layer),
                                .host_records = reinterpret_cast<const std::uint8_t*>(p.bank->planes.device_records),
                                .record_stride = p.bank->planes.record_stride,
                                .scales        = activation == p.bank->activation               ? p.device_scales
                                                 : activation == ops::offloaded_moe::ExpertActivation::kA4 ? p.prompt_scales
                                                                                                         : p.decode_scales,
                                .activation    = activation,
                                .staging_base  = experts_.staging_base,
                                .staging_slots = experts_.staging_slots,
                                .cpu           = experts_.cpu.empty() ? ops::MoeCpuChannel{} : experts_.cpu.at(layer)};
    source.shape = p.bank->shape(); // the bank's geometry (Flash-Next's, or Qwen4-35B-A3B's)
    if (!experts_.host_tables.empty()) {
        source.host_records   = nullptr; // the banks hold no records in tier mode
        source.host_table     = experts_.host_tables.at(layer);
        source.host_csf_pitch = experts_.tier_csf_pitch; // compressed RAM slots: staged misses expand as they copy
        if (!experts_.fetch.empty()) { source.fetch = experts_.fetch.at(layer); }
    } else {
        source.host_csf = p.bank->csf.device; // the pinned bank's CSF records: staged misses expand as they copy
    }
    source.error   = experts_.error;
    source.wait_ns = experts_.wait_ns;
    source.plan_cost_params = experts_.mult_cost_params;
    source.a4_shared_input = p.a4_shared_input;
    source.a4_layer_input  = p.a4_layer_input;
    // The layer's frame pool: its pitch is the layer's own record stride.
    const std::uint64_t pitch = experts_.frame_pitches.empty() ? 0 : experts_.frame_pitches.at(layer);
    const auto& planes = p.bank->planes;
    if (planes.gate_up_format != QType::NVFP4_MUL) {
        // A GGUF import's or block-FP8 bank: its own record size in frames of its pool's pitch, the
        // exact A16 kernels on every column count, and CPU-served misses through the exact CPU
        // route; the SSD tier's fetch channel hands over its records like any other. Stages copy the
        // record rounded up to 16 bytes (the stride's zero padding).
        source.ggml = ops::MoeGgmlBank{.gate_up_format = planes.gate_up_format,
                                       .down_format    = planes.down_format,
                                       .gate_row_bytes = static_cast<std::uint32_t>(planes.gate_row_bytes),
                                       .down_row_bytes = static_cast<std::uint32_t>(planes.down_row_bytes),
                                       .record_bytes   = (planes.record_bytes + 15) / 16 * 16,
                                       .a8            = fast_.a8_experts &&
                                                         planes.gate_up_format != QType::FP8_E4M3FN_B128};
    }
    source.frame_stride = pitch;
    if (pitch != 0 && pitch != source.record_stride) {
        throw std::invalid_argument("Qwen4 MoE: the layer's frame pitch differs from its bank's record stride");
    }
    return source;
}

void Forward::run_mtp(const MtpCall& call) {
    if (!parameters_.mtp || !kv_.mtp || state_.mtp_tails.data == nullptr) {
        throw std::logic_error("Qwen4 forward: the MTP drafter is not loaded");
    }
    if (call.batch <= 0 || call.width <= 0 || call.ids.numel() != call.batch * call.width ||
        call.residuals.ne[0] != dim(config_.residual_width()) || call.residuals.ne[1] != call.batch * call.width ||
        (!call.kv_only && call.width != 1) ||
        call.rope_positions.ne[0] != call.batch * call.width || call.rope_positions.ne[1] != 3 ||
        call.block_start_rope.ne[0] != call.batch || call.block_start_rope.ne[1] != 3) {
        throw std::invalid_argument("Qwen4 forward: MTP call geometry is invalid");
    }
    if (call.residuals.dtype != DType::BF16 || !call.residuals.is_contiguous()) {
        throw std::invalid_argument("Qwen4 forward: MTP residuals must be contiguous BF16");
    }
    eager_chunk_ = false;
    work_.reset();
    const std::int32_t T = call.batch * call.width;
    // The chain is read in place (candidates RX-193): only the hidden RMSNorm reads it, so a copy into scratch bought
    // nothing. The step's result reaches residual_out (often the same chain) by a copy after the last kernel that
    // reads it, in stream order.
    Tensor rows = call.residuals;
    mtp_block_impl(work_, &call, T, call.kv_only, rows);
}

template <class A>
void Forward::mtp_block_impl(A& a, const MtpCall* call_ptr, std::int32_t columns, bool kv_only, Tensor& rows) {
    const cudaStream_t s = device_.stream;
    const auto& p        = *parameters_.mtp;
    const std::int32_t H = dim(config_.hidden_size), W = dim(config_.residual_width()), S = dim(config_.hc.streams);
    const std::int32_t T = columns;
    try {
        auto scope = a.scope();
        // Input fusion: R = fc_hidden(per stream of RMSNorm_{S*H}(rows)) + fc_embedding(RMSNorm_H(embed(id))).
        Tensor x0 = a.alloc(DType::BF16, {H, T});
        if constexpr (kRuns<A>) {
            embed_tokens(call_ptr->ids, parameters_.token_embedding, x0, s, experts_.error);
            if (call_ptr->vision != nullptr && call_ptr->vision->columns.data != nullptr) {
                ops::scatter(call_ptr->vision->embeddings, call_ptr->vision->columns, x0, s);
            }
        }
        Tensor e = a.alloc(DType::BF16, {H, T});
        if constexpr (kRuns<A>) { ops::rmsnorm(x0, p.embedding_norm, config_.rms_norm_eps, true, e, s); }
        Tensor ep = a.alloc(DType::BF16, {H, T});
        project(e, p.embedding_projection, ep, a, s);
        Tensor hn = a.alloc(DType::BF16, {W, T});
        if constexpr (kRuns<A>) { ops::rmsnorm(rows, p.hidden_norm, config_.rms_norm_eps, true, hn, s); }
        Tensor residual = a.alloc(DType::BF16, {W, T});
        {
            Tensor per_stream = residual.view({H, S * T});
            project(hn.view({H, S * T}), p.hidden_projection, per_stream, a, s);
        }
        if constexpr (kRuns<A>) { ops::hyper_connection_inject(ep, state_.mtp_ones.slice(1, 0, T), residual, s); }

        Tensor inject = a.alloc(DType::FP32, {S, T});
        Tensor xa     = mix_impl(a, p.attn_hc, residual, &inject);
        Tensor y;
        if constexpr (kRuns<A>) {
            const MtpCall& call = *call_ptr;
            const AttentionCall attention_call{.layer        = *kv_.mtp,
                                               .tails        = state_.mtp_tails,
                                               .key_records  = call.key_records,
                                               .update_tails = call.kv_only && call.key_records.data == nullptr,
                                               .kv_only          = call.kv_only,
                                               .positions        = call.positions,
                                               .rope_positions   = call.rope_positions,
                                               .block_start_rope = call.block_start_rope,
                                               .slots            = call.slots,
                                               .table_rows   = call.table_rows,
                                               .batch        = call.batch,
                                               .width        = call.width};
            y = attention_impl(a, p.attention, xa, &attention_call, attention_shape(attention_call), nullptr);
        } else {
            (void)rows;
            y = attention_impl(a, p.attention, xa, nullptr,
                               AttentionShape{.batch = 1, .width = T, .kv_only = kv_only, .storage = storage_}, nullptr);
        }
        if (kv_only) { return; }
        if constexpr (!kRuns<A>) {
            throw std::logic_error("Qwen4 forward: a plan covers the MTP block's K/V-only form");
        } else {
        const MtpCall& call = *call_ptr;
        ops::hyper_connection_inject(y, inject, residual, s);

        // MoE over the device-resident experts, with the shared expert.
        Tensor xm = mix(p.mlp_hc, residual, &inject);
        const auto& m        = config_.moe;
        const std::int32_t E = dim(m.experts), K = dim(m.top_k), I = dim(m.intermediate);
        Tensor logits = work_.alloc(DType::FP32, {E + 1, T});
        const Tensor* router_rows[] = {&p.router, &p.shared_score};
        ops::projection_fp32(xm, router_rows, logits, s);
        ops::MoeRouting routing{work_.alloc(DType::I32, {K, T}), work_.alloc(DType::FP32, {K, T}),
                                work_.alloc(DType::FP32, {T})};
        Tensor outputs = work_.alloc(DType::BF16, {H, K * T});
        const DeviceSpan expert_ws = work_.alloc_bytes(ops::resident_moe_workspace_bytes(K * T, I));
        if (experts_.drafter_slots > 0) { // the drafter pool: among the pooled experts, by their slots
            ops::moe_route_pooled(logits, K, experts_.drafter_slot_of, experts_.drafter_demand, routing, s);
            ops::resident_moe_experts(xm, routing.ids, experts_.drafter_gate_up, experts_.drafter_down,
                                      experts_.drafter_slots, I, expert_ws.data, expert_ws.bytes, outputs, s);
        } else {
            ops::moe_route(logits, K, routing, s);
            ops::resident_moe_experts(xm, routing.ids, p.experts_gate_up, p.experts_down, E, I, expert_ws.data,
                                      expert_ws.bytes, outputs, s);
        }
        const std::int32_t SI = dim(m.shared_intermediate);
        Tensor product = work_.alloc(DType::BF16, {SI, T});
        shared_swiglu(xm, p.shared_gate_up, product, work_, s);
        Tensor shared = work_.alloc(DType::BF16, {H, T});
        project(product, p.shared_down, shared, work_, s);
        ops::moe_combine_inject(outputs, routing, shared, inject, residual, s);
        CUDA_CHECK(cudaMemcpyAsync(call.residual_out.data, residual.data, residual.bytes(), cudaMemcpyDeviceToDevice, s));

        // The draft token: argmax of the draft head (the proposal head's rows mapped to token ids,
        // or the text head over the public tokens).
        Tensor final_x = mix(p.final_mixer, residual, nullptr);
        const auto& head            = parameters_.draft_head;
        const std::int32_t rows_out = head.rows ? head.rows->weight.n : dim(config_.vocab_size);
        const std::int32_t valid    = head.rows ? rows_out : dim(parameters_.model.resources().public_token_count);
        // With the proposal head's screen bound (--screen-heads artifacts): the rows scored from their 2-bit
        // copy and the near-best ones exactly (ops::screened_head_top), so the draft is the exact head's
        // argmax unless the screen misses it, and a sampled draft's ranks carry exact logits with an
        // approximate normalizer. Draft-only: verification is unchanged. A head of a width the screen kernels are not
        // built for drafts from the whole proposal head.
        const bool screened = head.rows && head.screen && ops::screened_head_width(head.rows->weight.k);
        Tensor drafts = call.drafts;
        Tensor narrow;
        if (!screened) {
            Tensor head_logits = work_.alloc(DType::FP32, {rows_out, T});
            if (head.rows) {
                ops::projection_fp32(final_x, head.rows->weight, head_logits, s);
            } else {
                text_head_logits(parameters_, final_x, head_logits, work_, s);
            }
            narrow = work_.alloc(DType::BF16, {rows_out, T});
            ops::cast_fp32_to_bf16(head_logits, narrow, s);
        }
        if (call.sample_configs != nullptr) {
            // Sampled drafts: the head's top rows, one draw each under the column's sampler; the top
            // row's log-probability is also the cumulative cut's confidence (a greedy row's).
            Tensor sample_rows     = call.sample_rows;
            Tensor sample_logprobs = call.sample_logprobs;
            if (screened) {
                Tensor unmapped;
                ops::screened_head_top(final_x, head.rows->weight, *head.screen, valid, kScreenedHeadPolicy, sample_rows,
                                       sample_logprobs, unmapped, unmapped, work_, s);
            } else {
                ops::top_logprobs(narrow, valid, sample_rows, sample_logprobs, s);
            }
            Tensor candidates = call.draft_candidates;
            Tensor q          = call.draft_q;
            Tensor confidence = call.draft_logprobs.data != nullptr
                                    ? Tensor(call.draft_logprobs.data, DType::FP32, {T})
                                    : Tensor{};
            ops::speculative_sample_sparse_drafts(
                sample_rows, sample_logprobs, head.rows ? static_cast<const std::int32_t*>(head.token_ids.data) : nullptr,
                call.sample_configs, call.positions, call.draft_step, drafts, candidates, q, confidence, s);
        } else if (screened) {
            // The top row, its token (the draft) and its log-probability (the confidence) in one call.
            Tensor top_row = work_.alloc(DType::I32, {1, T});
            Tensor logprob = call.draft_logprobs.data != nullptr ? Tensor(call.draft_logprobs.data, DType::FP32, {1, T})
                                                                 : work_.alloc(DType::FP32, {1, T});
            ops::screened_head_top(final_x, head.rows->weight, *head.screen, valid, kScreenedHeadPolicy, top_row, logprob,
                                   head.token_ids, drafts, work_, s);
        } else if (head.rows) {
            ops::argmax(narrow, head.token_ids, drafts, rows_out, s);
        } else {
            ops::argmax(narrow, drafts, dim(parameters_.model.resources().public_token_count), s);
        }
        if (!screened && call.draft_logprobs.data != nullptr && call.sample_configs == nullptr) {
            // The top row's log-probability over the head's rows: the draft's own (same rows, same
            // tie order as the argmax above).
            Tensor top_row = work_.alloc(DType::I32, {1, T});
            Tensor logprob(call.draft_logprobs.data, DType::FP32, {1, T});
            ops::top_logprobs(narrow, valid, top_row, logprob, s);
        }
        }
    } catch (const std::exception&) {
        runtime::rethrow_with_context("qwen4/mtp: ");
    }
}

std::size_t Forward::mtp_workspace_bytes(const TextConfig& c, std::int32_t kv_columns, std::int32_t draft_columns,
                                         std::int32_t vocabulary_rows, std::int32_t max_context,
                                         KvCacheStorage storage) {
    const std::size_t t = static_cast<std::size_t>(std::max(std::min(kv_columns, kMtpChunkColumns), draft_columns));
    const std::size_t d = static_cast<std::size_t>(draft_columns);
    // One block at t columns (as the text forward sizes it), the input fusion's and the copied
    // residuals; the draft head's logits and the resident experts only at full steps, which run
    // one column per sequence.
    return workspace_bytes(c, static_cast<std::int32_t>(t), max_context, storage) +
           std::size_t(c.residual_width()) * t * 2 * 4 + std::size_t(c.hidden_size) * t * 2 * 4 +
           std::size_t(vocabulary_rows) * d * 6 +
           ops::resident_moe_workspace_bytes(dim(c.moe.top_k * d), dim(c.moe.intermediate));
}

} // namespace infernix::models::qwen4::execution
