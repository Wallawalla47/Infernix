#include "models/qwen3_5/execution/attention.h"
#include "models/qwen3_5/execution/ffn.h"
#include "models/qwen3_5/execution/gdn.h"
#include "models/qwen3_5/execution/lora_parameters.h"
#include "models/qwen3_5/execution/lossless.h"
#include "models/qwen3_5/execution/mtp.h"
#include "models/qwen3_5/execution/offloaded_moe.h"
#include "models/qwen3_5/program/planning/fast_paths.h"
#include "models/qwen3_5/program/planning/graph_profiles.h"
#include "models/qwen3_5/program/planning/idle_prefill.h"
#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/program/offload.h"
#include "models/qwen3_5/program/planning/startup.h"
#include "models/qwen3_5/program/prefix/hybrid_host_layout.h"
#include "models/qwen3_5/program/speculative/dflash_width_policy.h"
#include "models/qwen3_5/program/speculative/mtp_draft_policy.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/execution/workspace.h"
#include "core/device.h"
#include "core/gpu_steps.h"
#include "core/vmm_arena.h"
#include "infernix/ops/loop.h"
#include "infernix/ops/argmax.h"
#include "core/temporary_switches.h"
#include "infernix/ops/gated_delta_net.h"
#include "infernix/ops/candidate_selector.h"
#include "infernix/ops/context_kv_materialize.h"
#include "infernix/ops/dspine.h"
#include "infernix/ops/dynamic_grouped_conv.h"
#include "infernix/ops/linear_topk.h"
#include "infernix/ops/gdn_gating_proj.h"
#include "infernix/ops/gdn_input_proj.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/linear_add.h"
#include "infernix/ops/linear_swiglu.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/screened_head.h"
#include "infernix/ops/sliding_window_attention.h"
#include "infernix/ops/softmax_attention.h"
#include "infernix/ops/speculative_round.h"
#include "infernix/ops/speculative_tree.h"
#include <algorithm>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace infernix::models::qwen3_5::detail {
namespace {

using execution::dimension;
namespace workspace = execution::workspace;

constexpr std::size_t kMiB        = 1024ULL * 1024ULL;
constexpr std::size_t kArenaAlign = 256ULL;

enum class GdnWorkspacePath : std::uint8_t {
    Prefill,
    Snapshot,
    ReplayRecord,
};

std::size_t checked_add(std::size_t a, std::size_t b, const char* label) {
    if (b > std::numeric_limits<std::size_t>::max() - a) { throw std::overflow_error(label); }
    return a + b;
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* label) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(label);
    }
    return a * b;
}

std::int32_t checked_i32(std::uint64_t value, const char* label) {
    if (value == 0 ||
        value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error(label);
    }
    return static_cast<std::int32_t>(value);
}

bool tree_table_enabled(const std::array<std::uint32_t, kMaximumConcurrency>& nodes) {
    return std::any_of(nodes.begin(), nodes.end(), [](std::uint32_t n) { return n != 0; });
}

// Whether every GDN layer's input projection is a single FP8, NVFP4 or Q8 parent: tree convolution
// reads each column's ancestors from that parent's materialized projection.
bool tree_verification_supported(const execution::Parameters& parameters) {
    for (const auto& block : parameters.text.layers) {
        const auto* gdn = std::get_if<execution::GdnParameters>(&block.mixer);
        if (gdn == nullptr) { continue; }
        const auto* single = std::get_if<ops::SingleProjectionWeight>(&gdn->projection);
        if (single == nullptr ||
            (single->weight.qtype != QType::NVFP4 && single->weight.qtype != QType::Q8_G32_FP16 &&
             !is_fp8_row(single->weight.qtype))) {
            return false;
        }
    }
    return true;
}

// The tree widths the options select: their fixed table, or the automatic widths for rounds of
// up to kDraftTreeAutoMaxBatch rows. Automatic mode on a target that cannot verify trees resolves
// to chain verification.
TreeWidthPlan resolve_tree_widths(const execution::Parameters& parameters,
                                  const EngineOptions& options) {
    TreeWidthPlan plan{.fixed = options.speculative.draft_tree_nodes};
    if (options.speculative.draft_tree_auto && tree_verification_supported(parameters)) {
        const auto widths = draft_tree_auto_widths(options.speculative.draft_tokens);
        plan.automatic.assign(widths.begin(), widths.end());
        plan.automatic_max_batch = std::min(kDraftTreeAutoMaxBatch, options.max_concurrency);
    }
    return plan;
}

bool plan_has_split(const SequencePlanImpl& plan) {
    return std::any_of(plan.round_shapes.begin(), plan.round_shapes.end(),
                       [](const SpeculativeRoundShape& shape) { return shape.split; });
}

// Whether the plan builds draft trees on the device (from the drafter's candidates).
bool plan_has_tree(const SequencePlanImpl& plan) {
    return std::any_of(plan.round_shapes.begin(), plan.round_shapes.end(),
                       [](const SpeculativeRoundShape& shape) {
                           return shape.kind == SpeculativeRoundKind::Tree;
                       });
}

// Whether the plan verifies tree rows: device-built draft trees or n-gram trees.
bool plan_verifies_tree(const SequencePlanImpl& plan) {
    return std::any_of(plan.round_shapes.begin(), plan.round_shapes.end(),
                       [](const SpeculativeRoundShape& shape) { return verifies_tree(shape.kind); });
}

// The speculative round families an engine captures. Neural rounds verify at the drafter's window
// and n-gram copy rounds at the n-gram window, for every backend. With adaptive-mtp every shorter
// MTP draft length has its own neural family; lengths outside the batch lengths serve one row. With
// adaptive-dflash the neural rounds instead verify, after a proposal of the whole block, one of the
// policy's widths (dflash_width_policy.h), each a split family; widths outside the batch widths
// serve one row. With a batch length (batch_drafts) there are no batch widths: rounds of several
// rows run a plain neural family of that length.
std::vector<SpeculativeRoundShape> speculative_round_shapes(const EngineOptions& options,
                                                            const TreeWidthPlan& tree_widths,
                                                            bool adaptive_mtp, bool adaptive_dflash,
                                                            std::uint32_t batch_drafts) {
    const SpeculativeOptions& spec = options.speculative;
    std::vector<SpeculativeRoundShape> shapes;
    if (spec.backend == SpeculativeBackend::None) { return shapes; }
    if (adaptive_dflash && is_masked_draft_backend(spec.backend)) {
        const bool plain_batches = batch_drafts != 0 && options.max_concurrency > 1;
        const std::vector<std::uint32_t> batch =
            plain_batches ? std::vector<std::uint32_t>{} : dflash_policy_widths(spec.draft_tokens, true);
        // Beside free trees the chains serve a round with a constrained row, or a request's last tokens: the coarse widths do.
        for (const std::uint32_t width : dflash_policy_widths(spec.draft_tokens, tree_widths.free_chain)) {
            const bool batches = std::find(batch.begin(), batch.end(), width) != batch.end();
            shapes.push_back({.kind          = SpeculativeRoundKind::Neural,
                              .verify_drafts = width - 1U,
                              .single_row    = options.max_concurrency > 1 && !batches,
                              .split         = true});
        }
        if (plain_batches) {
            shapes.push_back({.kind          = SpeculativeRoundKind::Neural,
                              .verify_drafts = std::min(batch_drafts, spec.draft_tokens),
                              .batch_only    = true});
        }
    } else {
        shapes.push_back({SpeculativeRoundKind::Neural, spec.draft_tokens});
    }
    if (adaptive_mtp && spec.backend == SpeculativeBackend::Mtp) {
        for (std::uint32_t k = 1; k < spec.draft_tokens; ++k) {
            shapes.push_back({SpeculativeRoundKind::Neural, k,
                              options.max_concurrency > 1 &&
                                  !mtp_batch_draft_length(k, spec.draft_tokens)});
        }
    }
    if (spec.ngram_draft_tokens != 0) {
        // Copy rounds take the narrowest n-gram family that holds their longest copy, so short
        // copies do not pay for the whole window. Narrower families lie strictly between the
        // neural proposal a copy must exceed (ProgramImpl::ngram_copy_floor: the neural window,
        // or adaptive-dflash's batch length) and the n-gram window.
        std::uint32_t copy_floor = spec.draft_tokens;
        if (adaptive_dflash && is_masked_draft_backend(spec.backend) && batch_drafts != 0 &&
            options.max_concurrency > 1) {
            copy_floor = std::min(copy_floor, batch_drafts);
        }
        for (const std::uint32_t narrow : {7U, 15U, 31U}) {
            if (narrow > copy_floor && narrow < spec.ngram_draft_tokens) {
                shapes.push_back({SpeculativeRoundKind::Ngram, narrow});
            }
        }
        // Where batched copies stop at a narrower window, the widest family serves one row.
        const bool narrow_batches = spec.ngram_batch_draft_tokens != 0 &&
                                    spec.ngram_batch_draft_tokens < spec.ngram_draft_tokens;
        if (narrow_batches && std::none_of(shapes.begin(), shapes.end(), [&](const SpeculativeRoundShape& s) {
                return s.kind == SpeculativeRoundKind::Ngram && s.verify_drafts == spec.ngram_batch_draft_tokens;
            })) {
            shapes.push_back({SpeculativeRoundKind::Ngram, spec.ngram_batch_draft_tokens});
        }
        shapes.push_back({.kind          = SpeculativeRoundKind::Ngram,
                          .verify_drafts = spec.ngram_draft_tokens,
                          .single_row    = narrow_batches && options.max_concurrency > 1});
    }
    // N-gram tree rounds verify at their own width; its rows without a divergent copy verify their
    // chain in it (a copy within the width, or the neural proposal, which it holds: validate_target_options).
    if (spec.ngram_draft_tokens != 0 && spec.ngram_tree_nodes != 0) {
        shapes.push_back({SpeculativeRoundKind::NgramTree, spec.ngram_tree_nodes - 1U});
    }
    // One tree family per distinct tree width.
    for (const std::uint32_t nodes : tree_widths.widths()) {
        const SpeculativeRoundShape shape{SpeculativeRoundKind::Tree, nodes - 1U};
        if (std::none_of(shapes.begin(), shapes.end(), [&](const SpeculativeRoundShape& other) {
                return other.kind == shape.kind && other.verify_drafts == shape.verify_drafts;
            })) {
            shapes.push_back(shape);
        }
    }
    return shapes;
}

std::uint32_t page_count(std::uint32_t capacity) {
    if (capacity == 0) { throw std::invalid_argument("Paged KV capacity must be positive"); }
    return 1U + (capacity - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
}

// The Main KV pages a plan may hold. Without a prefix cache only the C active lanes' windows
// hold pages, so C * L pages bound it. The prefix cache keeps every Device page no active lease
// holds as cached blocks, so only the token capacity representation (pages * page size in int32)
// bounds it and automatic sizing spends the free VRAM on cache.
std::uint64_t maximum_main_page_groups(std::uint32_t concurrency, std::uint32_t logical_pages,
                                       const ContextCacheOptions& cache) {
    std::uint64_t maximum = static_cast<std::uint64_t>(concurrency) * logical_pages;
    if (cache.enabled) {
        maximum = std::max<std::uint64_t>(
            maximum, static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) /
                         static_cast<std::uint64_t>(kPagedKVPageSize));
    }
    if (maximum > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("maximum Main KV page count exceeds uint32");
    }
    return maximum;
}

// Device memory the driver takes for CUDA Graph decode executables. Every topology class of a
// graph family is instantiated as one executable per batch size, uploaded and launched once at
// startup, so graph memory scales with the executable count. Measured on an RTX 5090 (driver 621.01,
// CUDA 13.4, Qwen3.8-27B NVFP4, INT8 KV, 2026-11-13: the drop in free Device memory over graph
// preparation, which matched the process's use against --no-cuda-graph net of the KV the allowance
// displaced, 38 against 42 MiB for DFlash2 at max concurrency 2): 1.0-1.5 MiB per executable, the
// driver's own share within the 2 MiB granularity, for no speculation (2-4 MiB at max concurrency
// 1-2), MTP (2-10 MiB at 1-4), DFlash2 (28, 42 and 74 MiB at 1, 2 and 4), DFlash2 with n-gram
// drafting (72 MiB at 2) and MTP verifying a 15-wide n-gram window (182 MiB for 136 executables at
// 4). The 2026-09-26 calibration measured 2.2-4.1 MiB on the graphs of then, and the 4 MiB and
// 64 MiB it kept left 66-426 MiB of these configurations free above the headroom, KV capacity
// automatic sizing never used. The allowance keeps 2 MiB per executable plus 16 MiB; serve warns at
// startup when the graphs took more. DFlash2 tree verification (2026-11-18, the same 27B at max concurrency
// 1-4, every KV format, which changes nothing): the table 16,12,12,10 took 18, 38 and 80 MiB against 36, 56 and
// 96 allowed, automatic widths 28, 58 and 124 against 46, 76 and 136, the largest share 1.8 MiB an executable
// past the 16 MiB, so the margin there is 12 MiB. Column-invariant decode (the
// reproducible route, without batched-decode) launches each column's kernels apart, so its executables carry
// more nodes: 2026-11-16, the same 27B with DFlash2 and n-gram drafting at max concurrency 4 took 76 MiB for 28
// executables on --reproducible (2.1 MiB each past the 16 MiB, past the 72 MiB allowed: serve warned), against
// 212 MiB for 112 on the default route (1.75 MiB each). It keeps 3 MiB per executable. 2026-12-06 (RTX 5090, the
// official Qwen3.8-27B NVFP4, INT8 KV, --spec auto: adaptive DFlash2 with n-gram drafting): max concurrency 1, 2 and
// 8 took 58, 120 and 410 MiB for 42, 70 and 196 executables (1.0, 1.49 and 2.01 MiB each past the 16 MiB; 410
// against 408 allowed: serve warned), so the default route keeps 2 MiB and 64 KiB. Both are for the model's own
// layers: an executable that runs more visits (a loop adapter) keeps them in proportion (GraphForward).
constexpr std::size_t kGraphExecutableAllowance                = 2ULL * kMiB + 64ULL * 1024;
constexpr std::size_t kGraphExecutableAllowanceColumnInvariant = 3ULL * kMiB;
// A loop adapter's executables (--loop-adapter), past their visits' share of the allowance above and their sites'
// (2026-12-06, the same 27B and options with the Looped Qwen3.8-27B adapter, visits 80, 96 and 176 at --loop-passes
// 2, 3 and 8; graphs at the default depth): each executable took 0.2-1.0 MiB more than the default's per-executable
// share scaled by visits/layers at max concurrency 1, 2 and 8 (T=3: 112, 230 and 780 MiB; T=8 at 2: 358 MiB, at
// --loop-default-passes 3: 230, as T=3), the entries' and mixers' nodes and their sites' adapter calls; the
// reproducible route at T=3 took 58 MiB for 14. The allowance keeps 1 MiB an executable more.
constexpr std::size_t kGraphLoopExecutableAllowance = 1ULL * kMiB;
// --ablate: each cut lane (a layer's attention or MLP write the sidecar cuts) snapshots the residual and cuts the
// delta in every executable. 2026-12-06, the same 27B with a sidecar cutting both lanes of 32 layers (64 lanes): 60,
// 136 and 608 MiB at max concurrency 1, 2 and 8 against the start without it (58, 120, 410), 42 against 28 MiB on
// the reproducible route (14 executables), at most 16 KiB a lane an executable (8 lanes; the reproducible route);
// 184 against 126 MiB beside a 160-site --lora at 2. The allowance keeps 20 KiB a lane.
constexpr std::size_t kGraphCutLaneAllowance = 20ULL * 1024;
constexpr std::size_t kGraphDriverAllowance                    = 16ULL * kMiB;
// --lora: each adapted site (lora_sites) adds its shrink and its projection's adapter nodes to every executable.
// Measured 2026-11-21 (RTX 5090, driver 621.01, CUDA 13.4, Qwen3.8-27B NVFP4-QAD, INT8 KV, a rank-32 adapter on all
// seven projections: 160 sites; the zero adapter, which runs every kernel an adapter does), the graphs' growth over
// the same start without it: default route 2, 4 and 4 MiB at max concurrency 1, 2 and 4 (26-41 executables, at most
// 0.15 MiB each), reproducible 2, 10 and 16 MiB (5-20 executables, at most 1.0 MiB each), lossless 8 MiB (one
// executable at max concurrency 1). The allowance keeps about twice that a site.
constexpr std::size_t kGraphLoraSiteAllowance                 = 2ULL * 1024;
constexpr std::size_t kGraphLoraSiteAllowanceColumnInvariant  = 12ULL * 1024;
constexpr std::size_t kGraphLoraSiteAllowanceLossless         = 96ULL * 1024;

// --lora and a loop adapter's updates: a block's adapted sites (an adapted input's shrink and its projection's term).
std::uint64_t block_lora_sites(const execution::BlockParameters& block) {
    std::uint64_t sites = 0;
    if (const auto* attention = std::get_if<execution::AttentionParameters>(&block.mixer)) {
        sites += (attention->lora_input || attention->lossless_lora_input ? 1U : 0U) +
                 (attention->lora_output || attention->lossless_lora_output ? 1U : 0U);
    } else if (const auto* gdn = std::get_if<execution::GdnParameters>(&block.mixer)) {
        // An adapted control is a site of its own (the norm, the shrink and its control kernel). Its rank marks it:
        // Engine::plan binds the adapter without uploading its factors, so B's pointer (present()) is null there, and
        // the plan counted 176 sites where the start counted 209 (the Looped Qwen3.8-27B adapter, 2026-12-06).
        sites += (gdn->lora_input || gdn->lossless_lora_input ? 1U : 0U) + (gdn->lora_control.rank != 0 ? 1U : 0U) +
                 (gdn->lora_output || gdn->lossless_lora_output ? 1U : 0U);
    }
    if (const auto* dense = std::get_if<execution::DenseParameters>(&block.ffn)) {
        sites += (dense->lora_gate_up || dense->lossless_lora_gate_up ? 1U : 0U) +
                 (dense->lora_down || dense->lossless_lora_down ? 1U : 0U);
    }
    return sites;
}

// What every captured forward runs beyond the model's own layers, which the per-executable allowance grows by: the
// layer visits (a loop adapter's at its default depth, the one graphs capture: ProgramImpl::graph_loop_depth), their
// adapted sites, the loop's entry and mixer steps, and the ablation sidecar's cut lanes. Counted from the configuration
// and the bound sites, never from device pointers: Engine::plan binds without uploading.
struct GraphForward {
    std::uint64_t layers     = 0; // the model's stored text layers
    std::uint64_t visits     = 0;
    std::uint64_t lora_sites = 0;
    std::uint64_t loop_steps = 0;
    std::uint64_t cut_lanes  = 0;
};

GraphForward graph_forward(const execution::Parameters& parameters) {
    GraphForward out;
    const execution::TextParameters& text = parameters.text;
    const auto& loop                      = parameters.model.config().text.loop;
    if (text.loop && loop && loop->looping()) {
        out.layers = loop->stored_layers;
        for (const execution::LoopStep& step : text.loop->depth(loop->default_passes).steps) {
            const execution::BlockParameters& block =
                step.variant >= 0 ? text.loop_blocks.at(static_cast<std::size_t>(step.variant))
                                  : text.layers.at(step.visit);
            ++out.visits;
            out.lora_sites += block_lora_sites(block);
            out.loop_steps += (step.ops.entry ? 1U : 0U) + (step.ops.mixer ? 1U : 0U);
        }
    } else {
        out.layers = text.layers.size();
        out.visits = text.layers.size();
        for (const execution::BlockParameters& block : text.layers) { out.lora_sites += block_lora_sites(block); }
    }
    if (const models::AblateSidecarBinding* binding = parameters.model.ablate()) {
        for (const std::array<float, 2>& alphas : models::ablate_visit_alphas(binding->sidecar)) {
            out.cut_lanes += (alphas[0] != 0.0F ? 1U : 0U) + (alphas[1] != 0.0F ? 1U : 0U);
        }
    }
    return out;
}

// Number of executables one family instantiates for one batch size: one per topology class.
std::uint32_t graph_topology_classes(const std::vector<GraphExecutionProfile>& profiles) {
    std::vector<std::uint32_t> classes;
    for (const GraphExecutionProfile profile : profiles) {
        if (std::find(classes.begin(), classes.end(), profile.topology_class) == classes.end()) {
            classes.push_back(profile.topology_class);
        }
    }
    return static_cast<std::uint32_t>(classes.size());
}

TensorLayout add_tensor(LayoutBuilder& builder, DType dtype,
                        std::initializer_list<std::int32_t> shape, const char* label) {
    return builder.add_tensor(dtype, shape, kArenaAlign, label);
}

PersistentLayout persistent_layout(const SequencePlanImpl& plan) {
    const auto& parameters = *plan.parameters;
    const auto& config     = parameters.model.config().text;

    // One StateImage per lane, plus the prefix cache's Device snapshot slots, or the beginning that scoring windows share.
    if (!plan.context_cache.hybrid.device_snapshot_slots) {
        throw std::logic_error("Qwen3.5 context cache options are not normalized");
    }
    const std::int32_t state_image_slots = checked_i32(
        static_cast<std::uint64_t>(plan.max_concurrency) +
            *plan.context_cache.hybrid.device_snapshot_slots + (keeps_score_beginning(plan) ? 1U : 0U),
        "Qwen3.5 StateImage slot count exceeds int32");
    // Prefill buffers hold the widest step: the idle-wide-prefill width, else the chunk.
    const auto effective_prefill_chunk =
        static_cast<std::int32_t>(std::min(plan.idle_prefill_width, plan.capacity));
    const std::uint32_t logical_pages  = page_count(plan.capacity);
    const std::uint32_t physical_pages = plan.main_page_groups;
    const std::uint64_t mtp_extra_pages =
        plan.features.mtp()
            ? static_cast<std::uint64_t>(plan.max_concurrency) *
                  ((static_cast<std::uint64_t>(plan.draft_window - 1U) + kPagedKVPageSize - 1U) /
                   static_cast<std::uint32_t>(kPagedKVPageSize))
            : 0ULL;
    const std::uint32_t mtp_physical_pages = static_cast<std::uint32_t>(
        checked_i32(static_cast<std::uint64_t>(physical_pages) + mtp_extra_pages,
                    "MTP Paged KV physical pages exceed int32"));
    LayoutBuilder builder;
    PersistentLayout out;
    // Offloaded experts take the VRAM the Program leaves, so a generation Program's text KV pages grow
    // from them on demand (elastic KV): planned in their own region, backed beyond kElasticKvBaseTokens
    // as requests need. (Every capacity plans the region the same way, so the plan stays affine in it.)
    // Without CUDA virtual memory management there is no region to reserve: the planes are planned in the
    // persistent arena, whole, as the expert frames fall back to one allocation (ExpertResidency).
    const bool elastic_kv =
        parameters.model.offloaded_experts() && !plan.causal_scoring && VmmArena::supported(plan.device);
    LayoutBuilder text_pages;
    out.decoder = qwen3_5::plan_decoder_state(
        builder, qwen3_5::DecoderStateSpec{
                     .full_attention_layers     = config.full_attention_layers,
                     .mtp_layers                = 1,
                     .capacity                  = plan.capacity,
                     .kv_heads                  = dimension(config.attention->num_key_value_heads),
                     .attention_head_dim        = dimension(config.attention->head_dim),
                     .kv_storage                = plan.kv_storage,
                     .lossless                  = plan.execution_schedule.lossless,
                     .enable_mtp                = plan.features.mtp(),
                     .kv_table_rows             = static_cast<std::int32_t>(plan.max_concurrency),
                     .text_physical_page_groups = physical_pages,
                     .mtp_physical_page_groups  = mtp_physical_pages,
                 },
        elastic_kv ? &text_pages : nullptr);
    if (elastic_kv) {
        out.text_kv_region_bytes = text_pages.finish(kArenaAlign, "elastic text KV pages");
        out.text_kv_base_pages   = std::min(physical_pages, page_count(kElasticKvBaseTokens));
    }
    out.kv_bytes = builder.finish();
    qwen3_5::StateImageSpec state_image_spec{
        .linear =
            {
                .layers        = config.linear_attention_layers,
                .conv_channels = (config.gdn ? dimension(config.gdn->conv_channels()) : 0),
                .conv_width  = (config.gdn ? dimension(config.gdn->linear_conv_kernel_dim - 1) : 0),
                .value_heads = (config.gdn ? dimension(config.gdn->linear_num_value_heads) : 0),
                .value_head_dim = (config.gdn ? dimension(config.gdn->linear_value_head_dim) : 0),
                .key_head_dim   = (config.gdn ? dimension(config.gdn->linear_key_head_dim) : 0),
                .slot_count     = state_image_slots,
                .conv_dtype     = DType::BF16,
                .recurrent_dtype = plan.execution_schedule.fp16_gdn_state ? DType::FP16 : DType::FP32,
            },
        .hidden = dimension(config.hidden_size),
    };
    // Only the prefix cache's Host tier holds the Host form, so without it the exact form stays. A
    // FP16 pool (fp16-gdn-state) keeps its own exact bytes there: the packed forms round an FP32 state.
    if (plan.context_cache.enabled && !plan.execution_schedule.fp16_gdn_state) {
        switch (plan.context_cache.hybrid.host_state_precision) {
        case HybridHostStatePrecision::Fp32:
            state_image_spec.recurrent_host = qwen3_5::RecurrentHostFormat::Exact;
            break;
        case HybridHostStatePrecision::Fp24:
            state_image_spec.recurrent_host = qwen3_5::RecurrentHostFormat::Fp24;
            break;
        case HybridHostStatePrecision::Bf16:
            state_image_spec.recurrent_host = qwen3_5::RecurrentHostFormat::Bf16;
            break;
        }
    }
    {
        const auto* draft =
            parameters.model.config().draft ? &*parameters.model.config().draft : nullptr;
        if (plan.features.masked_draft()) {
            state_image_spec.dflash_local = qwen3_5::DFlashLocalStateSpec{
                .layers   = draft->local_layer_count(),
                .capacity = draft->sliding_window.value_or(0),
                .kv_heads = dimension(draft->attention.num_key_value_heads),
                .head_dim = dimension(draft->attention.head_dim),
            };
        }
    }
    if (kv_storage_has_exact_window(plan.kv_storage)) {
        state_image_spec.kv_window = qwen3_5::KVWindowStateSpec{
            .layers   = config.full_attention_layers + (plan.features.mtp() ? 1U : 0U),
            .kv_heads = dimension(config.attention->num_key_value_heads),
        };
    }
    out.state_images      = qwen3_5::plan_state_image_device_pool(builder, state_image_spec);
    out.state_image_bytes = builder.finish() - out.kv_bytes;
    if (plan.speculative_backend != SpeculativeBackend::None) {
        // A layer's records hold the widest round's columns (verify_column_capacity), as the verify
        // logits do: rows of draft_window + 1 columns, enough of them for every family's width times the
        // rows it serves (ProgramImpl views a narrower round's records with the rows its columns hold).
        out.replay_records = plan_gdn_replay_records(
            builder,
            GdnReplayRecordSpec{
                .layers          = dimension(config.linear_attention_layers),
                .record_capacity = static_cast<std::int32_t>(replay_record_rows(
                    plan.round_shapes, plan.tree_widths, plan.max_concurrency, plan.draft_window)),
                .width           = static_cast<std::int32_t>(plan.draft_window + 1U),
                .conv_channels   = (config.gdn ? dimension(config.gdn->conv_channels()) : 0),
                .qk_heads        = (config.gdn ? dimension(config.gdn->linear_num_key_heads) : 0),
                .value_heads     = (config.gdn ? dimension(config.gdn->linear_num_value_heads) : 0),
                .key_dim         = (config.gdn ? dimension(config.gdn->linear_key_head_dim) : 0),
                .value_dim       = (config.gdn ? dimension(config.gdn->linear_value_head_dim) : 0),
            });
    }
    {
        const std::size_t before = builder.finish();
        const auto* draft =
            parameters.model.config().draft ? &*parameters.model.config().draft : nullptr;
        if (plan.features.masked_draft()) {
            DFlashPersistentLayout& dflash = out.dflash.emplace();
            if (draft->full_layer_count() != 0) {
                const PagedKVStorageLayout full_storage = paged_kv_storage_layout(
                    KvCacheStorage::BFloat16, dimension(draft->attention.head_dim));
                KVPageGeometry full_geometry{
                    .page_tokens        = kPagedKVPageSize,
                    .device_plane_order = PagedKVPlaneOrder::HeadMajor,
                    .planes =
                        {
                            {full_storage.key.data_dtype, full_storage.key.data_leading_extent,
                             dimension(draft->attention.num_key_value_heads), 256},
                            {full_storage.value.data_dtype, full_storage.value.data_leading_extent,
                             dimension(draft->attention.num_key_value_heads), 256},
                        },
                };
                const auto planes = full_geometry.planes;
                for (std::uint32_t layer = 1; layer < draft->full_layer_count(); ++layer) {
                    full_geometry.planes.insert(full_geometry.planes.end(), planes.begin(),
                                                planes.end());
                }
                dflash.full = qwen3_5::PagedKVCacheLayout{
                    .pages = plan_device_kv_page_pool(
                        builder, DeviceKVPagePoolSpec{.page_group_count = physical_pages,
                                                      .geometry = std::move(full_geometry)}),
                    .execution_tables = plan_kv_execution_tables(
                        builder,
                        KVExecutionTableSpec{
                            .logical_page_capacity = logical_pages,
                            .table_rows = static_cast<std::int32_t>(plan.max_concurrency),
                        }),
                    .layers        = draft->full_layer_count(),
                    .max_context   = plan.capacity,
                    .kv_heads      = dimension(draft->attention.num_key_value_heads),
                    .layer_storage = full_storage,
                };
            }
            dflash.prefill_features = add_tensor(
                builder, DType::BF16,
                {dimension(config.hidden_size * std::uint64_t(draft->target_layer_ids.size())),
                 effective_prefill_chunk},
                "DFlash prefill target features");
            dflash.prefill_positions = add_tensor(builder, DType::I32, {effective_prefill_chunk},
                                                  "DFlash prefill target positions");
            dflash.pending_features  = add_tensor(
                builder, DType::BF16,
                {dimension(config.hidden_size * std::uint64_t(draft->target_layer_ids.size())),
                  static_cast<std::int32_t>(plan.draft_window + 1U),
                  static_cast<std::int32_t>(plan.max_concurrency)},
                "DFlash pending target features");
        }
        out.drafter_bytes = builder.finish() - before;
    }

    out.round = qwen3_5::begin_round_state_layout(
        builder, qwen3_5::RoundStateSpec{.hidden         = dimension(config.hidden_size),
                                         .output_rows    = dimension(config.vocab_size),
                                         .batch_capacity = plan.max_concurrency,
                                         .draft_window   = plan.draft_window,
                                         .backend        = plan.speculative_backend,
                                         .causal_scoring = plan.causal_scoring,
                                         .verify_columns = verify_column_capacity(plan.round_shapes, plan.tree_widths,
                                                                                  plan.max_concurrency),
                                         .logits         = plan.execution_schedule.logits,
                                         .block_drafts   = plan_has_split(plan) ? plan.neural_draft_window : 0U,
                                         .tree           = plan_verifies_tree(plan),
                                         .loop_lanes     = config.loop && config.loop->contrasts()
                                                               ? std::max(plan.max_concurrency, 1U)
                                                               : 0U,
                                         .ablate_lanes   = plan.dynamic_ablation ? std::max(plan.max_concurrency, 1U)
                                                                                 : 0U});
    out.prefill_hidden =
        add_tensor(builder, DType::BF16, {dimension(config.hidden_size), effective_prefill_chunk},
                   "step prefill hidden");
    if (plan.causal_scoring) {
        out.score_hidden =
            add_tensor(builder, DType::BF16,
                       {dimension(config.hidden_size), static_cast<std::int32_t>(kCausalScoreTile)},
                       "causal score hidden staging");
        out.score_layer_hidden =
            add_tensor(builder, DType::BF16,
                       {dimension(config.hidden_size), dimension(config.stored_layers())},
                       "causal score layer hidden states");
    }
    if (plan.dynamic_ablation && !plan.causal_scoring) {
        const models::AblateSidecarBinding* ablate = parameters.model.ablate();
        if (ablate == nullptr || !ablate->sidecar.gate) {
            throw std::invalid_argument("--dynamic-ablation on needs --ablate with a gated sidecar (docs/ablate.md)");
        }
        out.gate_probe = add_tensor(
            builder, DType::BF16,
            {dimension(config.hidden_size),
             static_cast<std::int32_t>(ablate->sidecar.gate->layers.size() * kGateProbeColumns)},
            "dynamic ablation gate probe");
        // A gate reading the last layer probes it untrimmed (TextContext::run_layers) when YC-01 trims its tail.
        const auto& layers = ablate->sidecar.gate->layers;
        if (std::any_of(layers.begin(), layers.end(), [&](std::uint32_t l) { return config.visit_of(l) + 1 == config.num_hidden_layers; })) {
            out.gate_untrimmed = add_tensor(builder, DType::BF16,
                                            {dimension(config.hidden_size), effective_prefill_chunk},
                                            "dynamic ablation untrimmed last layer");
        }
    }
    qwen3_5::complete_round_state_layout(builder, out.round);
    if (!plan.causal_scoring) {
        out.grammar_masks =
            add_tensor(builder, DType::I32,
                       {dimension((parameters.model.resources().public_token_count + 31) / 32),
                        static_cast<std::int32_t>(plan.draft_window + 1),
                        static_cast<std::int32_t>(plan.max_concurrency)},
                       "grammar token masks");
        out.token_counts        = add_tensor(builder, DType::I32,
                                             {dimension(parameters.model.resources().public_token_count),
                                              static_cast<std::int32_t>(plan.max_concurrency)},
                                             "sampling token counts");
        const auto config_words = static_cast<std::int32_t>(
            (sizeof(ops::SamplingConfig) + sizeof(std::int32_t) - 1) / sizeof(std::int32_t));
        out.sampling_config = add_tensor(
            builder, DType::I32, {config_words, static_cast<std::int32_t>(plan.max_concurrency)},
            "sampling config");
    }
    out.bytes = builder.finish(kArenaAlign, "persistent layout");
    out.kv_payload_bytes =
        out.decoder.kv_payload_bytes() + (out.dflash ? out.dflash->kv_payload_bytes() : 0);
    return out;
}

WorkspacePlan build_workspace_plan(const SequencePlanImpl& plan) {
    const DeviceExecutionView device_execution{nullptr, plan.multiprocessor_count};
    const auto& parameters = *plan.parameters;
    const auto& config     = parameters.model.config().text;

    // Prefill passes are as wide as the widest step: the idle-wide-prefill width, else the chunk.
    const std::uint32_t chunk_u32 = std::min(plan.idle_prefill_width, plan.capacity);
    if (chunk_u32 == 0 ||
        chunk_u32 > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        plan.draft_window >= static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("sequence workspace dimensions are invalid");
    }
    const auto chunk  = static_cast<std::int32_t>(chunk_u32);
    const auto drafts = static_cast<std::int32_t>(plan.draft_window);
    const auto verify = drafts + 1;
    // Offloaded experts (122B design §10): a pass wider than kOffloadedMoeStaticColumns runs on a
    // workspace the expert cache lends for the whole pass (ProgramOffload::begin_pass), so the
    // Program's own workspace plans prefill to that width and *_prefill_wide records a full pass's.
    // The lossless route's layers keep their own path (execution/lossless.cpp) and lend nothing.
    const bool lent_prefill =
        !plan.execution_schedule.lossless && chunk > execution::kOffloadedMoeStaticColumns &&
        std::holds_alternative<execution::OffloadedMoeParameters>(parameters.text.layers.front().ffn);
    const std::int32_t prefill_width = lent_prefill ? execution::kOffloadedMoeStaticColumns : chunk;
    // Every launch takes the schedule's fast-path permission, which sizes partials (see
    // execution/text.cpp).
    const ops::CausalAttentionExecutionEnvelope text_envelope =
        plan.execution_schedule.apply({1, plan.capacity});
    // Prefill chunks run the selected prompt kernel, which may split keys into workspace.
    const ops::CausalAttentionExecutionEnvelope prefill_envelope =
        plan.execution_schedule.envelope(1, plan.capacity);
    // Target verification only: the drafters' attention runs text_envelope, since proposals need
    // no column invariance, and its workspace must be planned with the envelope it runs.
    const ops::CausalAttentionExecutionEnvelope verify_envelope =
        plan.execution_schedule.verify({1, plan.capacity});

    const auto matrix  = [](WorkspaceLayoutBuilder& layout, DType dtype, std::int32_t rows,
                           std::int32_t tokens) { (void)layout.alloc(dtype, {rows, tokens}); };
    const auto scratch = [](WorkspaceLayoutBuilder& layout, std::size_t bytes) {
        if (bytes == 0) { return; }
        auto scope = layout.scope();
        (void)layout.alloc_bytes(bytes);
    };
    const auto finish = [](const WorkspaceLayoutBuilder& layout) { return layout.peak_bytes(1); };

    const auto text_common_root = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens) {
        (void)workspace::text_prefill_roots(layout, config, tokens, plan.features.vision ? 3 : 0,
                                            plan.features.vision ? tokens : 0);
    };
    const auto linear_scratch = [&](WorkspaceLayoutBuilder& layout,
                                    const execution::LinearParameters& p, int first, int last) {
        scratch(layout, ops::linear_workspace_capacity_bytes(p.weight.qtype, p.weight.n, p.weight.k,
                                                             p.policy, first, last));
    };
    const auto add_scratch = [&](WorkspaceLayoutBuilder& layout,
                                 const execution::LinearParameters& p, int first, int last,
                                 bool wide_verification = false,
                                 ops::LinearRoutes routes = ops::LinearRoutes::Exact) {
        // A round's narrower families may resolve the ordinary policy at the same columns.
        const auto bytes = [&](bool wide) {
            return ops::linear_add_workspace_capacity_bytes(
                p.weight.qtype, p.weight.n, p.weight.k,
                execution::residual_projection_policy(p, wide), first, last, routes);
        };
        scratch(layout, wide_verification ? std::max(bytes(true), bytes(false)) : bytes(false));
    };
    const auto target_layers = [&](WorkspaceLayoutBuilder& layout,
                                   const execution::TextParameters& text, std::int32_t first,
                                   std::int32_t last, TextPhase phase, GdnWorkspacePath path,
                                   std::int32_t batch_size, std::int32_t min_width,
                                   std::int32_t max_width,
                                   ops::CausalAttentionExecutionEnvelope envelope) {
        const bool wide_verification = wide_residual_verification(phase, min_width, max_width);
        // q8-dual-int8 / q8-dual-int8-input: the prefill calls' routes, whose encoded activations are workspace.
        const ops::LinearRoutes in_routes =
            phase == TextPhase::Prefill ? plan.execution_schedule.prompt_input_routes : ops::LinearRoutes::Exact;
        const ops::LinearRoutes out_routes =
            phase == TextPhase::Prefill ? plan.execution_schedule.prompt_output_routes : ops::LinearRoutes::Exact;
        // --ablate: a cut lane copies the residual columns it writes first (TextContext::snapshot_residual), one BF16
        // [H, T] held through the lane's write; the sidecar's table says which lanes (a plan-only model has it too).
        // Without a sidecar nothing is reserved.
        const models::AblateSidecarBinding* ablate = parameters.model.ablate();
        const auto reserve_cut_output = [&](WorkspaceLayoutBuilder& at, std::size_t layer,
                                            models::AblateParameters::Lane lane) {
            if (ablate != nullptr && ablate->sidecar.lane_cut(static_cast<std::uint32_t>(layer), lane)) {
                (void)at.alloc(DType::BF16, {dimension(config.hidden_size), last});
            }
        };
        // --loop-adapter: the anchor and the previous pass's output, held through the layers (TextContext::run_layers).
        if (text.loop) {
            (void)workspace::matrix(layout, DType::BF16, dimension(config.hidden_size), last);
            (void)workspace::matrix(layout, DType::BF16, dimension(config.hidden_size), last);
            // A narrow call's mixer products of a pass and their statistics (TextContext::run_layers).
            if (text.loop->pass_mixer_rank != 0 && first <= execution::kLoopMixTogetherColumns) {
                const std::int32_t columns = std::min(last, execution::kLoopMixTogetherColumns);
                (void)layout.alloc(DType::FP32, {text.loop->pass_mixer_rank, columns});
                (void)layout.alloc(DType::FP32, {columns});
            }
        }
        // The entry and mixers' scratch (every depth's have the deepest's ranks); a depth variant's block has its visit's
        // shapes, so the visits below cover them.
        if (text.loop) {
            for (const execution::LoopStep& step : text.loop->depth(0).steps) {
                if (step.ops.entry) {
                    scratch(layout, ops::loop_entry_workspace_bytes(step.ops.entry->down.ne[1], first, last));
                }
                if (step.ops.mixer) {
                    scratch(layout, ops::loop_mix_workspace_bytes(step.ops.mixer->down.ne[1], first, last));
                }
            }
        }
        for (const auto& block : text.layers) {
            const auto layer = static_cast<std::size_t>(&block - text.layers.data());
            {
                auto stage = layout.scope();
                if (const auto* attention =
                        std::get_if<execution::AttentionParameters>(&block.mixer)) {
                    (void)workspace::text_attention_projection(layout, config, last);
                    scratch(layout, execution::attention_projection_workspace_bytes(*attention,
                                                                                    first, last, in_routes));
                    (void)workspace::text_attention_results(layout, config, last);
                    scratch(layout, ops::causal_softmax_attention_workspace_capacity_bytes(
                                        {dimension(config.attention->head_dim),
                                         dimension(config.attention->num_attention_heads),
                                         dimension(config.attention->num_key_value_heads)},
                                        plan.kv_storage, envelope, batch_size, min_width, max_width,
                                        device_execution));
                    // --lora: o_proj's U (attention_output_lora), held under the output projection's scratch.
                    if (attention->lora_output) {
                        (void)layout.alloc(DType::BF16, {attention->lora_output->a.rows, last});
                    }
                    reserve_cut_output(layout, layer, models::AblateParameters::Lane::Attn);
                    add_scratch(layout, attention->output, first, last, wide_verification, out_routes);
                } else {
                    const auto& gdn = std::get<execution::GdnParameters>(block.mixer);
                    const auto* control = std::get_if<execution::LinearParameters>(&gdn.control);
                    (void)workspace::gdn_control(layout, config, last);
                    // --lora: the adapted inputs' U (text.cpp gdn_mix), held through the projection.
                    if (gdn.lora_input) { (void)layout.alloc(DType::BF16, {gdn.lora_input->a.rows, last}); }
                    scratch(layout, ops::gdn_norm_gating_proj_workspace_capacity_bytes(
                                        dimension(config.gdn->linear_num_value_heads),
                                        dimension(config.hidden_size),
                                        control != nullptr ? control->policy
                                                           : ops::LinearPolicy::A16Only,
                                        first, last));
                    (void)workspace::gdn_projection(layout, config, last);
                    if (path == GdnWorkspacePath::Snapshot) {
                        scratch(layout, execution::gdn_snapshot_workspace_bytes(
                                            gdn, *config.gdn, batch_size, min_width, max_width));
                    } else if (path == GdnWorkspacePath::ReplayRecord) {
                        scratch(layout, execution::gdn_record_workspace_bytes(
                                            gdn, *config.gdn, batch_size, min_width, max_width,
                                            plan_verifies_tree(plan)));
                    } else {
                        (void)workspace::gdn_prefill_conv(layout, config, last);
                        scratch(layout,
                                execution::gdn_projection_workspace_bytes(gdn, first, last, in_routes));
                    }
                    (void)workspace::gdn_recurrent_output(layout, config, last);
                    if (path == GdnWorkspacePath::Prefill) {
                        scratch(layout,
                                ops::gated_delta_net_workspace_capacity_bytes(
                                    dimension(config.gdn->linear_num_key_heads),
                                    dimension(config.gdn->linear_num_value_heads), first, last));
                    }
                    (void)workspace::gdn_normalized_output(layout, config, last);
                    // --lora: out_proj's U (gdn_output_lora), held under the output projection's scratch.
                    if (gdn.lora_output) { (void)layout.alloc(DType::BF16, {gdn.lora_output->a.rows, last}); }
                    reserve_cut_output(layout, layer, models::AblateParameters::Lane::Attn);
                    add_scratch(layout, gdn.output, first, last, wide_verification, out_routes);
                }
            }
            auto stage = layout.scope();
            reserve_cut_output(layout, layer, models::AblateParameters::Lane::Mlp);
            (void)workspace::post_mixer_hidden(layout, config, last);
            const ops::LinearRoutes ffn_routes = plan.execution_schedule.linear_routes;
            const ops::offloaded_moe::WideA16 expert_wide = plan.execution_schedule.expert_wide;
            const auto ffn_bytes = [&](const execution::FfnParameters& ffn) {
                return std::max(execution::ffn_workspace_bytes(ffn, first, last, false, wide_verification, ffn_routes, expert_wide),
                                execution::ffn_workspace_bytes(ffn, first, last, false, false, ffn_routes, expert_wide));
            };
            std::size_t bytes = ffn_bytes(block.ffn);
            if (block.always_lora) { // a call without a selected request: fewer ranks, which a wide combine may take where the joined adapters' are too many
                execution::BlockParameters alone = block;
                execution::set_always_lora(alone, *block.always_lora);
                bytes = std::max(bytes, ffn_bytes(alone.ffn));
            }
            scratch(layout, bytes);
        }
        if (!plan.causal_scoring) { linear_scratch(layout, text.output_head, first, last); }
        scratch(layout, token_lora_workspace_bytes(std::max(parameters.head_lora.rank, std::max(parameters.embedding_lora.rank, parameters.embedding_lora.always.rank)), last));
    };
    // Decode and verification calls run Parameters::decode_text: the column-invariant copy unless
    // batched_columns, which single-column-decode grants to one-column calls only, so a family that
    // can run one column also sizes the batched route there.
    const auto target_body = [&](WorkspaceLayoutBuilder& layout, std::int32_t first,
                                 std::int32_t last, TextPhase phase, GdnWorkspacePath path,
                                 std::int32_t batch_size, std::int32_t min_width,
                                 std::int32_t max_width,
                                 ops::CausalAttentionExecutionEnvelope envelope) {
        if (phase != TextPhase::Verify) {
            target_layers(layout, parameters.text, first, last, phase, path, batch_size, min_width,
                          max_width, envelope);
            return;
        }
        const auto& schedule = plan.execution_schedule;
        const execution::DecodePrecision precision = schedule.decode_precision(last);
        target_layers(layout, parameters.decode_text(!schedule.batched_columns(last), precision), first,
                      last, phase, path, batch_size, min_width, max_width, envelope);
        // batched-a8-subset-decode's minimum width inside the interval: the narrower calls run the
        // other precision.
        if (const execution::DecodePrecision narrow = schedule.decode_precision(first);
            narrow.a8_subset != precision.a8_subset) {
            target_layers(layout, parameters.decode_text(!schedule.batched_columns(last), narrow),
                          first, last, phase, path, batch_size, min_width, max_width, envelope);
        }
        if (first == 1 && schedule.batched_columns(1) != schedule.batched_columns(last)) {
            target_layers(layout, parameters.decode_text(false, schedule.decode_precision(1)), 1, 1,
                          phase, path, batch_size, min_width, max_width, envelope);
        }
    };
    // The drafter the MTP sizing below plans: its own routes (the prompt's drafts), or its
    // column-invariant copy (Parameters::invariant_mtp), which the exact route's batched draft
    // calls run.
    const execution::MtpParameters* drafter = parameters.mtp ? &*parameters.mtp : nullptr;
    const execution::LinearParameters* drafter_proposal =
        parameters.proposal ? &parameters.proposal->head : nullptr;
    const auto mtp_post_mixer = [&](WorkspaceLayoutBuilder& layout, int first, int last) {
        linear_scratch(layout, drafter->output, first, last);
        scratch(layout, execution::ffn_workspace_bytes(drafter->ffn, first, last, true));
    };
    const auto proposal_scratch = [&](WorkspaceLayoutBuilder& layout, std::int32_t columns) {
        std::int32_t head_rows = dimension(config.vocab_size);
        if (plan.proposal_head == ProposalHead::Optimized) {
            head_rows = dimension(parameters.proposal->rows);
            matrix(layout, DType::BF16, head_rows, columns);
            linear_scratch(layout, *drafter_proposal, columns, columns);
        } else {
            linear_scratch(layout, drafter->output_head, columns, columns);
        }
        // The draft's selection (TextContext::proposal_argmax): the argmax with its probability
        // (its tiles' partials; at most the head's rows are valid), or sampled-mtp-drafts' top ranks.
        if (plan.execution_schedule.sampled_mtp_drafts) {
            matrix(layout, DType::I32, kMtpSampledDraftRanks, columns);
            matrix(layout, DType::FP32, kMtpSampledDraftRanks, columns);
        } else {
            if (plan.execution_schedule.mtp_draft_confidence) {
                scratch(layout,
                        ops::argmax_with_probability_workspace_bytes(DType::BF16, head_rows, head_rows, columns));
            }
            // QK-04: the Gumbel-max routes re-draw sampled rows' argmax drafts under the target's keys.
            if (plan.execution_schedule.gumbel_sampling) {
                scratch(layout, ops::speculative_couple_drafts_workspace_bytes(head_rows, columns));
            }
        }
    };
    const auto mtp_stem = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                              bool preembedded) {
        (void)workspace::mtp_stem(layout, config, tokens, !preembedded);
        linear_scratch(layout, drafter->input_projection, 1, tokens);
    };
    const auto mtp_full_core = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                                   ops::CausalAttentionExecutionEnvelope envelope) {
        auto core = layout.scope();
        mtp_stem(layout, tokens, false);
        (void)workspace::mtp_attention_projection(layout, config, tokens);
        scratch(layout, execution::mtp_projection_workspace_bytes(drafter->projection, tokens,
                                                                  tokens));
        (void)workspace::mtp_attention_results(layout, config, tokens);
        scratch(layout, ops::causal_softmax_attention_workspace_capacity_bytes(
                            {dimension(config.attention->head_dim),
                             dimension(config.attention->num_attention_heads),
                             dimension(config.attention->num_key_value_heads)},
                            plan.kv_storage, envelope, 1, tokens, tokens, device_execution));
        (void)workspace::mtp_post_attention(layout, config, tokens);
        mtp_post_mixer(layout, tokens, tokens);
    };
    const auto mtp_full_call = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   bool build_proposal) {
        auto call = layout.scope();
        matrix(layout, DType::I32, 1, tokens);
        mtp_full_core(layout, tokens, envelope);
        if (build_proposal) {
            auto proposal = layout.scope();
            proposal_scratch(layout, 1);
        }
    };
    const auto mtp_prefill_chunk = [&](WorkspaceLayoutBuilder& layout, std::int32_t first,
                                       std::int32_t last, bool preembedded) {
        auto call = layout.scope();
        matrix(layout, DType::BF16, dimension(config.hidden_size), 1);
        matrix(layout, DType::BF16, dimension(config.hidden_size), 1);
        {
            auto bulk = layout.scope();
            mtp_stem(layout, last, preembedded);
            matrix(layout, DType::BF16, dimension(config.attention->key_width()), last);
            matrix(layout, DType::BF16, dimension(config.attention->key_width()), last);
            scratch(layout, execution::mtp_kv_workspace_bytes(drafter->projection,
                                                              *config.attention, first, last));
            matrix(layout, DType::BF16, dimension(config.attention->key_width()), last);
        }
        matrix(layout, DType::BF16, dimension(config.attention->query_width()), 1);
        matrix(layout, DType::BF16, dimension(config.attention->query_width()), 1);
        scratch(layout, execution::mtp_query_gate_workspace_bytes(drafter->projection,
                                                                  *config.attention, 1, 1));
        matrix(layout, DType::BF16, dimension(config.attention->query_width()), 1);
        matrix(layout, DType::I32, 3, 1);
        matrix(layout, DType::BF16, dimension(config.attention->query_width()), 1);
        scratch(layout, ops::causal_softmax_attention_workspace_capacity_bytes(
                            {dimension(config.attention->head_dim),
                             dimension(config.attention->num_attention_heads),
                             dimension(config.attention->num_key_value_heads)},
                            plan.kv_storage, text_envelope, 1, 1, 1, device_execution));
        matrix(layout, DType::BF16, dimension(config.hidden_size), 1);
        matrix(layout, DType::BF16, dimension(config.hidden_size), 1);
        mtp_post_mixer(layout, 1, 1);
        proposal_scratch(layout, 1);
    };

    WorkspacePlan out;
    // A text prefill pass of `width` columns (its roots, layers, head and first-token sampling).
    const auto plan_text_prefill = [&](std::int32_t width) {
        WorkspaceLayoutBuilder text_prefill;
        text_common_root(text_prefill, width);
        // KJ-02: a prefill group's lanes' attention table rows, beside the roots (TextContext::prefill_group).
        if (plan.prefill_groups) { (void)text_prefill.alloc(DType::I32, {static_cast<std::int32_t>(plan.max_concurrency)}); }
        // The lossless route's cache form (generation): its sequences and key capacity size the attention.
        execution::LosslessCache lossless_shape{.sequences    = 1,
                                                .key_capacity = plan.execution_schedule.lossless_keys};
        const execution::LosslessCache* lossless_cache =
            plan.execution_schedule.lossless_keys != 0 ? &lossless_shape : nullptr;
        if (plan.execution_schedule.lossless) {
            // The chunk's rotary table and (cache form) state slots, then the widest layer
            // (execution/lossless.cpp's own allocations), the hidden output and the head's logits.
            (void)text_prefill.alloc_bytes(execution::lossless_rope_window_bytes(config, width));
            if (lossless_cache != nullptr) { matrix(text_prefill, DType::I32, 2, 1); }
            for (std::size_t layer = 0; layer < parameters.text.layers.size(); ++layer) {
                scratch(text_prefill, execution::lossless_layer_workspace_bytes(
                                          parameters.text.layers[layer], config, config.layer_types[layer], width,
                                          lossless_cache, plan.execution_schedule.lossless_design));
            }
            matrix(text_prefill, DType::BF16, dimension(config.hidden_size), width);
            scratch(text_prefill, execution::lossless_head_workspace_bytes(parameters.text.output_head.weight, 1));
        } else {
            target_body(text_prefill, 1, width, qwen3_5::TextPhase::Prefill, GdnWorkspacePath::Prefill, 1,
                        1, width, prefill_envelope);
        }
        if (!plan.causal_scoring) {
            scratch(text_prefill,
                    ops::sampling_workspace_capacity_bytes(
                        dimension(parameters.model.resources().public_token_count), 1, 1));
        }
        if (plan.prefill_groups && !plan.execution_schedule.lossless) {
            // KJ-02: the group's head after its layers: its rows' last hidden and logits, their sampling
            // configs, keys and tokens, the head's projection over them and the sampler.
            auto head        = text_prefill.scope();
            const auto rows  = static_cast<std::int32_t>(plan.max_concurrency);
            matrix(text_prefill, DType::BF16, dimension(config.hidden_size), rows);
            matrix(text_prefill, plan.execution_schedule.logits, dimension(config.vocab_size), rows);
            (void)text_prefill.alloc(DType::U8, {static_cast<std::int32_t>(sizeof(ops::SamplingConfig)) * rows});
            (void)text_prefill.alloc(DType::I32, {rows});
            (void)text_prefill.alloc(DType::I32, {rows});
            linear_scratch(text_prefill, parameters.text.output_head, rows, rows);
            scratch(text_prefill, token_lora_workspace_bytes(parameters.head_lora.rank, rows));
            scratch(text_prefill, ops::sampling_workspace_capacity_bytes(
                                      dimension(parameters.model.resources().public_token_count), 1, rows));
        }
        return finish(text_prefill);
    };
    out.text_prefill      = plan_text_prefill(prefill_width);
    out.text_prefill_wide = lent_prefill ? plan_text_prefill(chunk) : 0;
    if (lent_prefill) {
        // The ladder a prompt-sized loan picks from (OffloadGeometry::wide_pass_ladder); the MTP plans join
        // below.
        for (std::int32_t width = 512; width < chunk; width *= 2) {
            out.prefill_wide_ladder.emplace_back(width, plan_text_prefill(width));
        }
        out.prefill_wide_ladder.emplace_back(chunk, out.text_prefill_wide);
    }

    if (plan.causal_scoring) {
        WorkspaceLayoutBuilder causal_score;
        matrix(causal_score, plan.execution_schedule.logits, dimension(config.vocab_size),
               static_cast<std::int32_t>(kCausalScoreTile));
        matrix(causal_score, DType::I32, 1, static_cast<std::int32_t>(kCausalScoreTile));
        matrix(causal_score, DType::FP32, 1, static_cast<std::int32_t>(kCausalScoreTile));
        // Top tokens and candidates: ids and log-probabilities of each.
        for (const DType dtype : {DType::I32, DType::FP32, DType::I32, DType::FP32}) {
            matrix(causal_score, dtype, static_cast<std::int32_t>(kMaximumScoreTopTokens),
                   static_cast<std::int32_t>(kCausalScoreTile));
        }
        if (plan.execution_schedule.lossless) {
            scratch(causal_score, execution::lossless_head_workspace_bytes(
                                      parameters.text.output_head.weight, static_cast<std::int32_t>(kCausalScoreTile)));
        } else {
            linear_scratch(causal_score, parameters.text.output_head, 1, kCausalScoreTile);
            scratch(causal_score, token_lora_workspace_bytes(parameters.head_lora.rank, static_cast<std::int32_t>(kCausalScoreTile)));
        }
        out.causal_score = finish(causal_score);
    }

    if (!plan.causal_scoring) {
        for (std::int32_t batch = 1; batch <= static_cast<std::int32_t>(plan.max_concurrency);
             ++batch) {
            WorkspaceLayoutBuilder ordinary;
            matrix(ordinary, DType::BF16, dimension(config.hidden_size), batch);
            if (plan.execution_schedule.lossless) {
                // TextContext::ordinary_decode_batch's lossless allocations: the rotary table, the widest
                // layer of the cache form over `batch` sequences, the head.
                (void)ordinary.alloc_bytes(execution::lossless_rope_window_bytes(config, batch));
                const execution::LosslessCache shape{.sequences    = batch,
                                                     .key_capacity = plan.execution_schedule.lossless_keys};
                for (std::size_t layer = 0; layer < parameters.text.layers.size(); ++layer) {
                    scratch(ordinary, execution::lossless_layer_workspace_bytes(
                                          parameters.text.layers[layer], config, config.layer_types[layer], batch,
                                          &shape));
                }
                scratch(ordinary,
                        execution::lossless_head_workspace_bytes(parameters.text.output_head.weight, batch));
            } else {
                target_body(ordinary, batch, batch, qwen3_5::TextPhase::Verify,
                            GdnWorkspacePath::Snapshot, batch, 1, 1, text_envelope);
            }
            scratch(ordinary,
                    ops::sampling_workspace_capacity_bytes(
                        dimension(parameters.model.resources().public_token_count), batch, batch));
            out.ordinary_round = std::max(out.ordinary_round, finish(ordinary));
        }
    }

    if (plan.features.mtp()) {
        const auto plan_mtp_prefill = [&](std::int32_t width) {
            WorkspaceLayoutBuilder mtp_prefill;
            text_common_root(mtp_prefill, width);
            target_body(mtp_prefill, 1, width, qwen3_5::TextPhase::Prefill, GdnWorkspacePath::Prefill,
                        1, 1, width, prefill_envelope);
            matrix(mtp_prefill, DType::I32, 1, width);
            if (plan.features.vision) {
                matrix(mtp_prefill, DType::BF16, dimension(config.hidden_size), width);
                (void)workspace::visual_scatter_indices(mtp_prefill, width);
            }
            mtp_prefill_chunk(mtp_prefill, 1, width, plan.features.vision);
            for (std::int32_t i = 1; i < drafts; ++i) {
                matrix(mtp_prefill, DType::BF16, dimension(config.hidden_size), 1);
                mtp_full_call(mtp_prefill, 1, text_envelope, true);
            }
            return finish(mtp_prefill);
        };
        out.mtp_prefill      = plan_mtp_prefill(prefill_width);
        out.mtp_prefill_wide = lent_prefill ? plan_mtp_prefill(chunk) : 0;
        for (auto& [width, bytes] : out.prefill_wide_ladder) {
            bytes = std::max(bytes, width == chunk ? out.mtp_prefill_wide : plan_mtp_prefill(width));
        }

        // A round's draft calls run either drafter copy: each is sized.
        std::vector<std::pair<const execution::MtpParameters*, const execution::LinearParameters*>>
            drafters{{drafter, drafter_proposal}};
        if (plan.execution_schedule.column_invariant_decode && parameters.invariant_mtp) {
            drafters.emplace_back(&*parameters.invariant_mtp,
                                  parameters.invariant_proposal_head
                                      ? &*parameters.invariant_proposal_head
                                      : nullptr);
        }
        // sampled-mtp-drafts verifies by sparse rejection sampling against the drafts' proposals,
        // and a tree round by its tree form.
        const auto mtp_accept = [&](std::int32_t batch) {
            const auto domain = dimension(parameters.model.resources().public_token_count);
            std::size_t bytes =
                plan.execution_schedule.sampled_mtp_drafts
                    ? ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(domain, {false}, drafts,
                                                                                     drafts, batch, batch)
                    : ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(domain, drafts, drafts,
                                                                                     batch, batch);
            for (const SpeculativeRoundShape& shape : plan.round_shapes) {
                if (!verifies_tree(shape.kind)) { continue; }
                bytes = std::max(bytes, ops::speculative_accept_sparse_tree_workspace_capacity_bytes(
                                            domain, static_cast<std::int32_t>(shape.verify_drafts + 1U),
                                            batch, batch));
            }
            return bytes;
        };
        const std::size_t accept = mtp_accept(1);
        out.mtp_round = accept;
        for (const auto& [mtp, proposal] : drafters) {
            drafter          = mtp;
            drafter_proposal = proposal;
            WorkspaceLayoutBuilder mtp_batch;
            mtp_full_call(mtp_batch, verify, text_envelope, false);
            WorkspaceLayoutBuilder mtp_ar;
            mtp_full_call(mtp_ar, 1, text_envelope, true);
            WorkspaceLayoutBuilder mtp_align;
            mtp_full_call(mtp_align, 1, text_envelope, false);
            WorkspaceLayoutBuilder mtp_proposal;
            proposal_scratch(mtp_proposal, 1);
            out.mtp_round =
                std::max({out.mtp_round, finish(mtp_batch), finish(mtp_ar), finish(mtp_proposal)});
            out.ordinary_round = std::max(out.ordinary_round, finish(mtp_align));
        }

        for (std::int32_t batch = 1; batch <= static_cast<std::int32_t>(plan.max_concurrency);
             ++batch) {
            const std::int32_t aggregate = batch * verify;
            WorkspaceLayoutBuilder target;
            matrix(target, DType::BF16, dimension(config.hidden_size), aggregate);
            target_body(target, aggregate, aggregate, qwen3_5::TextPhase::Verify,
                        GdnWorkspacePath::ReplayRecord, batch, verify, verify, verify_envelope);
            const std::size_t batch_accept = mtp_accept(batch);
            out.mtp_round = std::max({out.mtp_round, finish(target), batch_accept});

            const auto mtp_decode_core = [&](WorkspaceLayoutBuilder& layout, std::int32_t width) {
                const std::int32_t tokens = batch * width;
                auto core                 = layout.scope();
                mtp_stem(layout, tokens, false);
                (void)workspace::mtp_attention_projection(layout, config, tokens);
                scratch(layout, execution::mtp_projection_workspace_bytes(drafter->projection,
                                                                          tokens, tokens));
                (void)workspace::mtp_attention_results(layout, config, tokens);
                scratch(layout, ops::causal_softmax_attention_workspace_capacity_bytes(
                                    {dimension(config.attention->head_dim),
                                     dimension(config.attention->num_attention_heads),
                                     dimension(config.attention->num_key_value_heads)},
                                    plan.kv_storage, text_envelope, batch, width, width,
                                    device_execution));
                (void)workspace::mtp_post_attention(layout, config, tokens);
                mtp_post_mixer(layout, tokens, tokens);
            };
            for (const auto& [mtp, proposal_head] : drafters) {
                drafter          = mtp;
                drafter_proposal = proposal_head;
                WorkspaceLayoutBuilder alignment;
                mtp_decode_core(alignment, verify);
                WorkspaceLayoutBuilder ar;
                mtp_decode_core(ar, 1);
                WorkspaceLayoutBuilder proposal;
                proposal_scratch(proposal, batch);
                out.mtp_round = std::max(
                    {out.mtp_round, finish(alignment), finish(ar), finish(proposal)});
            }
        }
        drafter          = &*parameters.mtp;
        drafter_proposal = parameters.proposal ? &parameters.proposal->head : nullptr;
    }

    if (plan.features.masked_draft()) {
        {
            const auto* draft                  = &*parameters.model.config().draft;
            const auto dflash_context_capacity = [&](std::int32_t width, std::int32_t batch,
                                                     bool compact_input) {
                const auto tokens = width * batch;
                WorkspaceLayoutBuilder layout;
                if (compact_input) {
                    matrix(layout, DType::BF16,
                           dimension(config.hidden_size *
                                     std::uint64_t(draft->target_layer_ids.size())),
                           tokens);
                }
                if (draft->dflash2.has_value() || draft->dspine.has_value()) {
                    // The fused materialization takes a single request's columns in slices of 2048
                    // (a DSpine ring's prefill block is wider).
                    const auto local_width =
                        std::min({width, dimension(draft->sliding_window.value_or(0)), 2048});
                    (void)workspace::dflash_context(layout, config, *draft, local_width * batch);
                    linear_scratch(layout, parameters.draft->feature_projection,
                                   local_width * batch, local_width * batch);
                    scratch(layout, ops::context_kv_materialize_workspace_capacity_bytes(
                                        static_cast<std::int32_t>(draft->num_hidden_layers),
                                        static_cast<std::int32_t>(draft->attention.num_key_value_heads), batch,
                                        local_width, local_width));
                    return finish(layout);
                }
                (void)workspace::dflash_context(layout, config, *draft, tokens);
                linear_scratch(layout, parameters.draft->feature_projection, tokens, tokens);
                {
                    auto layer = layout.scope();
                    (void)workspace::dflash_context_layer(layout, config, *draft, tokens);
                }
                return finish(layout);
            };
            const auto dflash_proposal_capacity = [&](std::int32_t width, std::int32_t batch) {
                WorkspaceLayoutBuilder layout;
                const std::int32_t tokens          = width * batch;
                const std::int32_t proposal_drafts = width - 1;
                matrix(layout, DType::BF16, dimension(config.hidden_size), tokens);
                if (draft->dspine.has_value()) {
                    // propose_dspine_rows: the aligned anchors and frontiers, the normed stream, the
                    // last write's scale, denominator, packed rows and message beside the residual.
                    const auto& extra       = *draft->dspine;
                    const std::int32_t h    = dimension(config.hidden_size);
                    const std::int32_t rank = dimension(extra.rank);
                    const auto mask_columns = proposal_drafts * batch;
                    matrix(layout, DType::I32, 1, batch);
                    matrix(layout, DType::I32, 1, batch);
                    matrix(layout, DType::BF16, h, tokens);
                    matrix(layout, DType::FP32, 1, tokens);
                    matrix(layout, DType::FP32, 1, tokens);
                    matrix(layout, DType::BF16, 3 * rank, tokens);
                    matrix(layout, DType::BF16, rank, tokens);
                    {
                        auto attention = layout.scope();
                        matrix(layout, DType::BF16, dimension(draft->attention.query_width()), tokens);
                        matrix(layout, DType::BF16, dimension(draft->attention.key_width()), tokens);
                        matrix(layout, DType::BF16, dimension(draft->attention.key_width()), tokens);
                        matrix(layout, DType::BF16, dimension(draft->attention.query_width()), tokens);
                        std::size_t widest = ops::sliding_window_attention_workspace_capacity_bytes(
                            {dimension(draft->attention.head_dim), dimension(draft->attention.num_attention_heads),
                             dimension(draft->attention.num_key_value_heads)},
                            dimension(draft->sliding_window.value_or(0)), {0, plan.capacity}, width, width, batch);
                        // An output projection linear_add does not register projects into a column block first.
                        bool separate = false;
                        for (const auto& block : parameters.draft->layers) {
                            const auto& p = block.output;
                            if (execution::dspine_fused_add(p.weight)) {
                                widest = std::max(widest, ops::linear_add_workspace_capacity_bytes(
                                                              p.weight.qtype, p.weight.n, p.weight.k, p.policy,
                                                              tokens, tokens));
                            } else {
                                separate = true;
                                widest   = std::max(widest, ops::linear_workspace_capacity_bytes(
                                                              p.weight.qtype, p.weight.n, p.weight.k, p.policy,
                                                              tokens, tokens));
                            }
                        }
                        if (separate) { matrix(layout, DType::BF16, h, tokens); }
                        scratch(layout, widest);
                    }
                    {
                        auto mlp = layout.scope();
                        matrix(layout, DType::BF16, h, tokens);
                        matrix(layout, DType::BF16, dimension(draft->intermediate_size), tokens);
                        std::size_t widest = 0;
                        for (const auto& block : parameters.draft->layers) {
                            const auto& p = block.mlp.gate_up;
                            widest        = std::max(widest, ops::linear_swiglu_workspace_capacity_bytes(
                                                          p.weight.qtype, p.weight.n, p.weight.k, p.policy,
                                                          tokens, tokens));
                            if (execution::dspine_gate_up_terms(p.weight, tokens)) {
                                widest = std::max(widest, ops::linear_swiglu_terms_workspace_bytes(p.weight.k, tokens));
                            }
                            const auto& down = block.mlp.down;
                            widest = std::max(widest, execution::dspine_fused_add(down.weight)
                                                          ? ops::linear_add_workspace_capacity_bytes(
                                                                down.weight.qtype, down.weight.n, down.weight.k,
                                                                down.policy, tokens, tokens)
                                                          : ops::linear_workspace_capacity_bytes(
                                                                down.weight.qtype, down.weight.n, down.weight.k,
                                                                down.policy, tokens, tokens) +
                                                                std::size_t(h) * tokens * 2 + 256);
                        }
                        scratch(layout, widest);
                    }
                    {
                        auto bridge = layout.scope();
                        const auto& b = *parameters.draft->dspine;
                        matrix(layout, DType::BF16, h, tokens);
                        matrix(layout, DType::BF16, dimension(extra.code_size), tokens);
                        matrix(layout, DType::BF16, h, tokens);
                        std::size_t widest = ops::linear_workspace_capacity_bytes(
                            b.projection.weight.qtype, b.projection.weight.n, b.projection.weight.k,
                            b.projection.policy, tokens, tokens);
                        for (const auto& layer : b.layers) {
                            for (const auto* p : {&layer.read, &layer.write}) {
                                widest = std::max(widest, ops::linear_workspace_capacity_bytes(
                                                              p->weight.qtype, p->weight.n, p->weight.k,
                                                              p->policy, tokens, tokens));
                            }
                        }
                        scratch(layout, widest);
                    }
                    // The packed final hidden, the candidates (staged for another frame) and their scores.
                    matrix(layout, DType::BF16, h, mask_columns);
                    matrix(layout, DType::I32, ops::kSparseSpeculativeCandidates, mask_columns);
                    matrix(layout, DType::FP32, ops::kSparseSpeculativeCandidates, mask_columns);
                    // The candidates: the screened full head's (RV-41, every round) or linear_topk's.
                    if (parameters.draft_head_screen) {
                        scratch(layout, ops::screened_head_topk_workspace_bytes(mask_columns));
                    } else {
                        const auto& head = parameters.draft->output_head;
                        scratch(layout, ops::linear_topk_workspace_capacity_bytes(head.weight.qtype, head.weight.n,
                                                                                  head.weight.k, mask_columns,
                                                                                  mask_columns));
                    }
                    // The drafts (staged for alignment or another frame), their laws and confidences.
                    matrix(layout, DType::I32, 1, mask_columns);
                    matrix(layout, DType::I32, 1, mask_columns);
                    matrix(layout, DType::FP32, ops::kSparseSpeculativeCandidates, mask_columns);
                    matrix(layout, DType::FP32, 1, mask_columns);
                    scratch(layout, ops::dspine_path_workspace_capacity_bytes(proposal_drafts, batch));
                    return finish(layout);
                }
                if (draft->dflash2.has_value()) {
                    // The shared backbone's layer stack (models/dflash2) beside the residual, its MLP terms from the
                    // drafter's own formats and policies.
                    if (!parameters.dflash2) { throw std::logic_error("DFlash2: the plan has no drafter operands"); }
                    {
                        auto layers         = layout.scope();
                        const auto geometry = execution::dflash2_geometry(config, *draft);
                        scratch(layout, models::dflash2::branch_bytes(
                                            geometry,
                                            models::dflash2::block_terms(geometry, width, batch, plan.capacity,
                                                                         &*parameters.dflash2),
                                            static_cast<std::size_t>(tokens)));
                    }
                    const auto mask_columns = proposal_drafts * batch;
                    matrix(layout, DType::BF16, dimension(config.hidden_size), mask_columns);
                    // A proposal landing in another (wider) frame keeps the lattice's candidates
                    // apart from the frame's column candidates.
                    matrix(layout, DType::I32, dimension(draft->dflash2->selector_top_k),
                           mask_columns);
                    matrix(layout, DType::FP32, dimension(draft->dflash2->selector_top_k),
                           mask_columns);
                    // The candidates: the screened full head's (RV-41, every round) or linear_topk's over the head
                    // the plan proposes from.
                    if (plan.proposal_head == ProposalHead::Full && parameters.draft_head_screen) {
                        scratch(layout, ops::screened_head_topk_workspace_bytes(mask_columns));
                    } else {
                        const auto& head = plan.proposal_head == ProposalHead::Optimized
                                               ? parameters.proposal->head
                                               : parameters.draft->output_head;
                        scratch(layout, ops::linear_topk_workspace_capacity_bytes(
                                            head.weight.qtype, head.weight.n, head.weight.k,
                                            mask_columns, mask_columns));
                    }
                    matrix(layout, DType::BF16, dimension(draft->dflash2->selector_rank),
                           mask_columns);
                    linear_scratch(layout, parameters.draft->selector->hidden_projection,
                                   mask_columns, mask_columns);
                    // Staged chain drafts and laws before their copy into another frame.
                    matrix(layout, DType::I32, 1, mask_columns);
                    matrix(layout, DType::FP32, dimension(draft->dflash2->selector_top_k),
                           mask_columns);
                    scratch(layout, ops::candidate_selector_path_workspace_capacity_bytes(
                                        proposal_drafts, proposal_drafts, batch, batch));
                    if (plan_has_tree(plan)) {
                        // The tree build always runs over the full lattice.
                        scratch(layout, ops::candidate_selector_tree_workspace_capacity_bytes(
                                            proposal_drafts, batch, batch));
                    }
                    return finish(layout);
                }
                {
                    auto attention = layout.scope();
                    (void)workspace::dflash_attention(layout, config, *draft, tokens);
                    scratch(layout,
                            std::max(ops::sliding_window_attention_workspace_capacity_bytes(
                                         {dimension(draft->attention.head_dim),
                                          dimension(draft->attention.num_attention_heads),
                                          dimension(draft->attention.num_key_value_heads)},
                                         dimension(draft->sliding_window.value_or(0)),
                                         {0, plan.capacity}, width, width, batch),
                                     ops::context_softmax_attention_workspace_capacity_bytes(
                                         {dimension(draft->attention.head_dim),
                                          dimension(draft->attention.num_attention_heads),
                                          dimension(draft->attention.num_key_value_heads)},
                                         {0, plan.capacity}, width, width, batch)));
                    for (const auto& block : parameters.draft->layers) {
                        add_scratch(layout, block.output, tokens, tokens);
                    }
                }
                {
                    auto mlp = layout.scope();
                    (void)workspace::dflash_mlp(layout, config, *draft, tokens);
                    for (const auto& block : parameters.draft->layers) {
                        const auto& p = block.mlp.gate_up;
                        scratch(layout, ops::linear_swiglu_workspace_capacity_bytes(
                                            p.weight.qtype, p.weight.n, p.weight.k, p.policy,
                                            tokens, tokens));
                    }
                    for (const auto& block : parameters.draft->layers) {
                        add_scratch(layout, block.mlp.down, tokens, tokens);
                    }
                }
                matrix(layout, DType::BF16, dimension(config.hidden_size), proposal_drafts * batch);
                matrix(layout, DType::BF16, dimension(config.hidden_size), proposal_drafts * batch);
                // Staged drafts before their copy into another round's frame.
                matrix(layout, DType::I32, 1, proposal_drafts * batch);
                if (plan.proposal_head == ProposalHead::Optimized) {
                    matrix(layout, DType::BF16, dimension(parameters.proposal->rows),
                           proposal_drafts * batch);
                } else {
                    matrix(layout, DType::BF16, dimension(config.vocab_size),
                           proposal_drafts * batch);
                }
                const auto& head = plan.proposal_head == ProposalHead::Optimized
                                       ? parameters.proposal->head
                                       : parameters.draft->output_head;
                linear_scratch(layout, head, proposal_drafts * batch, proposal_drafts * batch);
                if (plan_has_tree(plan)) {
                    // A tree round's top candidates and their log-probabilities at every position,
                    // then its tree outputs staged for rows whose frame slices are unaligned.
                    const std::int32_t candidates = ops::kSparseSpeculativeCandidates;
                    matrix(layout, DType::I32, candidates, proposal_drafts * batch);
                    matrix(layout, DType::FP32, candidates, proposal_drafts * batch);
                    std::int32_t tree_columns = 0;
                    for (const SpeculativeRoundShape& shape : plan.round_shapes) {
                        if (shape.kind == SpeculativeRoundKind::Tree) {
                            tree_columns = std::max(tree_columns,
                                                    static_cast<std::int32_t>(shape.verify_drafts + 1U));
                        }
                    }
                    // Frontiers, extents and live column counts.
                    for (int operand = 0; operand < 3; ++operand) {
                        matrix(layout, DType::I32, 1, batch);
                    }
                    matrix(layout, DType::I32, tree_columns - 1, batch);
                    matrix(layout, DType::I32, candidates * (tree_columns - 1), batch);
                    matrix(layout, DType::FP32, candidates * (tree_columns - 1), batch);
                    matrix(layout, DType::I32, ops::kSpeculativeTreeRowWords, batch);
                    matrix(layout, DType::I32, tree_columns, batch);
                }
                return finish(layout);
            };

            out.dflash_context = dflash_context_capacity(chunk, 1, false);
            for (std::int32_t batch = 1; batch <= static_cast<std::int32_t>(plan.max_concurrency);
                 ++batch) {
                const std::int32_t aggregate = verify * batch;
                WorkspaceLayoutBuilder target;
                matrix(target, DType::BF16, dimension(config.hidden_size), aggregate);
                target_body(target, aggregate, aggregate, qwen3_5::TextPhase::Verify,
                            GdnWorkspacePath::ReplayRecord, batch, verify, verify, verify_envelope);
                std::size_t accept =
                    draft->dflash2.has_value() || draft->dspine.has_value()
                        ? ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                              dimension(parameters.model.resources().public_token_count), {false},
                              drafts, drafts, batch, batch)
                        : ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                              dimension(parameters.model.resources().public_token_count), drafts,
                              drafts, batch, batch);
                for (const SpeculativeRoundShape& shape : plan.round_shapes) {
                    if (!verifies_tree(shape.kind)) { continue; }
                    accept = std::max(
                        accept,
                        ops::speculative_accept_sparse_tree_workspace_capacity_bytes(
                            dimension(parameters.model.resources().public_token_count),
                            static_cast<std::int32_t>(shape.verify_drafts + 1U), batch, batch));
                }
                const std::size_t proposal = dflash_proposal_capacity(
                    static_cast<std::int32_t>(plan.neural_draft_window) + 1, batch);
                out.dflash_round =
                    std::max({out.dflash_round, finish(target), accept,
                              dflash_context_capacity(verify, batch, true), proposal});
            }
        }
    }

    out.general_capacity =
        std::max({out.text_prefill, out.ordinary_round, out.mtp_prefill, out.mtp_round,
                  out.dflash_context, out.dflash_round, out.causal_score});
    out.capacity = out.general_capacity;
    if (plan.features.vision) {
        const std::uint64_t capped =
            std::min<std::uint64_t>(plan.capacity, kMaximumVisionItemTokens);
        // EngineOptions::vision_max_merged_tokens 0 leaves the compiled limit, as the frontend reads it (candidates
        // RX-89: the zero reached plan_workspace, which refuses an empty workspace, before any weight was read).
        const std::uint64_t configured = plan.features.vision_max_merged_tokens == 0
                                             ? capped
                                             : static_cast<std::uint64_t>(plan.features.vision_max_merged_tokens);
        const std::uint32_t merged = static_cast<std::uint32_t>(std::min(capped, configured));
        out.vision = execution::VisionContext::plan_workspace(
            *parameters.model.config().vision, *parameters.vision, merged, out.general_capacity);
        if (plan.features.overlay_vision()) {
            // Overlay: the resident reservation carries only the output handoff; the encode
            // workspace comes from the evicted weight tail during each overlay window.
            out.vision->capacity_bytes =
                out.vision->handoff_offset_bytes + out.vision->handoff_capacity_bytes;
        }
        out.capacity = std::max(out.capacity, out.vision->capacity_bytes);
    }
    return out;
}

ExecutionSchedule execution_schedule(const execution::Parameters& parameters, const EngineOptions& options);

void validate_target_options(const execution::Parameters& parameters,
                             const EngineOptions& options) {
    if (!parameters.model.config().text.attention ||
        parameters.model.config().text.full_attention_layers == 0) {
        throw std::invalid_argument("Qwen3.5 Program requires at least one full-attention layer");
    }
    // The RAM ledger, not the options, decides whether offloaded banks stay in the artifact (the SSD
    // tier): the loaded model's choice stands.
    auto expected           = models::load_options(options, Architecture::Qwen3_5);
    expected.stream_experts = parameters.model.options().stream_experts;
    // The Engine decides --a8-activations' dense binding from the artifact's directory (LoadOptions::a8_dense):
    // the loaded model's choice stands where the flag is set.
    expected.a8_dense = options.a8_activations && parameters.model.options().a8_dense;
    if (parameters.model.options() != expected) {
        throw std::invalid_argument(
            "loaded components do not match the requested execution options");
    }
    if (parameters.draft &&
        options.max_context > rope_context_ceiling(
            parameters.model.config().draft->max_position_embeddings, options.rope_yarn_factor)) {
        throw std::invalid_argument("max_context exceeds the selected draft position capacity");
    }
    if (options.max_context == 0 ||
        options.max_context > rope_context_ceiling(
            parameters.model.config().text.max_position_embeddings, options.rope_yarn_factor)) {
        throw std::invalid_argument("max_context exceeds the configured position capacity");
    }
    if (options.prefill_chunk == 0 || options.prefill_chunk % kPrefillChunkAlignment != 0) {
        throw std::invalid_argument("prefill_chunk must be a nonzero multiple of 128");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("max_concurrency must be in [1,8]");
    }
    // FP32 logits off the lossless route need a head format ops::linear writes FP32 for (the lossless head
    // writes either dtype for every format).
    if (options.logits_dtype == LogitsDtype::FP32 && !options.lossless &&
        !ops::linear_fp32_output(parameters.text.output_head.weight.qtype)) {
        throw std::invalid_argument("text/output_head: FP32 logits need a q6_g64_fp16, q8_g32_fp16, bf16, "
                                    "fp8_e4m3fn_row_bf16, fp8_e4m3fn_row_f32 or nvfp4_rg16_v1 head (or "
                                    "--logits-dtype bf16)");
    }
    const std::uint32_t logical_pages = page_count(options.max_context);
    const std::uint32_t minimum_pages = std::max(logical_pages, options.max_concurrency);
    const std::uint64_t maximum_pages64 =
        maximum_main_page_groups(options.max_concurrency, logical_pages, options.context_cache);
    switch (options.kv_capacity.mode) {
    case KvCapacityMode::Explicit: {
        if (options.kv_capacity.explicit_tokens < options.max_context) {
            throw std::invalid_argument("kv_capacity must be at least max_context");
        }
        const std::uint32_t requested_pages = page_count(options.kv_capacity.explicit_tokens);
        if (requested_pages < minimum_pages || requested_pages > maximum_pages64) {
            throw std::invalid_argument(
                "kv_capacity is outside the usable range for max_context and max_concurrency");
        }
        break;
    }
    case KvCapacityMode::Automatic:
        break;
    default:
        throw std::invalid_argument("unknown kv_capacity policy");
    }
    switch (options.speculative.backend) {
    case SpeculativeBackend::None:
        if (options.speculative.draft_tokens != 0 ||
            options.speculative.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument(
                "disabled speculative decoding requires draft_tokens=0 and the full proposal head");
        }
        break;
    case SpeculativeBackend::Mtp:
        if (options.speculative.draft_tokens == 0 ||
            options.speculative.draft_tokens > kMaximumMtpDraftTokens) {
            throw std::invalid_argument("MTP draft window must be in [1,5]");
        }
        break;
    case SpeculativeBackend::DFlash:
    case SpeculativeBackend::DFlash2:
        if (!parameters.draft || (options.speculative.backend == SpeculativeBackend::DFlash2) !=
                                     parameters.model.config().draft->dflash2.has_value()) {
            throw std::invalid_argument(
                "selected masked draft backend is not supported by this target");
        }
        if (options.speculative.draft_tokens == 0 || options.speculative.draft_tokens > 15) {
            throw std::invalid_argument("masked draft window must be in [1,15]");
        }
        break;
    case SpeculativeBackend::DSpark:
        throw std::invalid_argument("--spec dspark drafts for Inkling 2 artifacts only");
    case SpeculativeBackend::DSpine: {
        if (!parameters.draft || !parameters.draft->dspine || !parameters.model.config().draft->dspine) {
            throw std::invalid_argument("--spec dspine: the DSpine drafter is not loaded");
        }
        // A round drafts at most the trained block less its anchor.
        const std::uint32_t most = std::min(15U, parameters.model.config().draft->dspine->block_size - 1U);
        if (options.speculative.draft_tokens == 0 || options.speculative.draft_tokens > most) {
            throw std::invalid_argument("DSpine draft window must be in [1," + std::to_string(most) + "]");
        }
        if (options.speculative.draft_tree_auto || tree_table_enabled(options.speculative.draft_tree_nodes)) {
            throw std::invalid_argument("--spec dspine verifies chains: it takes no tree verification");
        }
        // Its head write reads the full head (its own final hidden state's top 16): it has no proposal head to take.
        if (options.speculative.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument("--spec dspine drafts from the full head: it takes no --lm-head-draft");
        }
        break;
    }
    }
    const bool tree_table = tree_table_enabled(options.speculative.draft_tree_nodes);
    if (tree_table || options.speculative.draft_tree_auto) {
        if (!is_masked_draft_backend(options.speculative.backend) &&
            options.speculative.backend != SpeculativeBackend::Mtp) {
            throw std::invalid_argument("tree verification requires an MTP, DFlash or DFlash2 drafter");
        }
        if (tree_table && options.speculative.draft_tree_auto) {
            throw std::invalid_argument("automatic tree widths take no fixed table");
        }
        std::vector<std::uint32_t> widths(options.speculative.draft_tree_nodes.begin(),
                                          options.speculative.draft_tree_nodes.end());
        if (options.speculative.draft_tree_auto) {
            const auto automatic = draft_tree_auto_widths(options.speculative.draft_tokens);
            widths.assign(automatic.begin(), automatic.end());
        }
        for (const std::uint32_t nodes : widths) {
            if (nodes == 0) { continue; }
            ops::validate_speculative_tree_shape(
                {static_cast<std::int32_t>(nodes),
                 static_cast<std::int32_t>(options.speculative.draft_tokens),
                 static_cast<std::int32_t>(options.speculative.draft_tree_paths)});
        }
        // A fixed table needs trees; automatic mode falls back to chains (resolve_tree_widths).
        if (tree_table && !tree_verification_supported(parameters)) {
            throw std::invalid_argument("tree verification requires single FP8, NVFP4 or Q8 "
                                        "GDN input projections");
        }
        // Fixed speculation verifies the chain at a fixed width every round and plans no tree family (below), so
        // a fixed table would never run: refused, as n-gram trees are (automatic widths fall back to chains).
        if (tree_table && execution_schedule(parameters, options).fixed_speculation) {
            throw std::invalid_argument("--draft-tree-nodes needs adaptive speculation: the reproducible route, and a "
                                        "configuration without adaptive-speculation, verify chains at a fixed width");
        }
    }
    if (options.speculative.ngram_draft_tokens != 0 &&
        ((options.speculative.backend != SpeculativeBackend::DFlash2 &&
          options.speculative.backend != SpeculativeBackend::DFlash &&
          options.speculative.backend != SpeculativeBackend::DSpine &&
          options.speculative.backend != SpeculativeBackend::Mtp) ||
         options.speculative.ngram_draft_tokens > 63 || options.speculative.ngram_min_match < 4 ||
         options.speculative.ngram_min_match > 64)) {
        throw std::invalid_argument("ngram requires MTP/DFlash/DFlash2/DSpine, K1..63 and match 4..64");
    }
    if (options.speculative.ngram_batch_draft_tokens > options.speculative.ngram_draft_tokens) {
        throw std::invalid_argument("the batched ngram window must lie within the ngram window");
    }
    if (const std::uint32_t nodes = options.speculative.ngram_tree_nodes; nodes != 0) {
        if (options.speculative.ngram_draft_tokens == 0) {
            throw std::invalid_argument("n-gram trees (--ngram-tree-nodes) require ngram drafting");
        }
        // Rows without a divergent copy verify their chain in the tree's round: a batched row without a
        // copy its neural proposal (adaptive-dflash's batch length where it has one), which the width must
        // hold. A one-row copy round runs no drafter.
        const std::uint32_t batch_drafts =
            dflash_batch_drafts(select_fast_paths(parameters.model, options).configuration, options.speculative.backend);
        const std::uint32_t batched_proposal =
            options.max_concurrency <= 1 ? 0U
            : execution_schedule(parameters, options).adaptive_dflash && batch_drafts != 0
                ? std::min(batch_drafts, options.speculative.draft_tokens)
                : options.speculative.draft_tokens;
        if (nodes < 4 || nodes > static_cast<std::uint32_t>(ops::kSpeculativeTreeMaxNodes) ||
            nodes < batched_proposal + 2U) {
            throw std::invalid_argument("--ngram-tree-nodes must be in [4, 32] and hold a batched row's neural "
                                        "proposal (" + std::to_string(batched_proposal) + " drafts) and its anchor");
        }
        ops::validate_speculative_tree_shape(
            {static_cast<std::int32_t>(nodes),
             static_cast<std::int32_t>(std::min<std::uint32_t>(nodes - 2U, ops::kSpeculativeTreeMaxPathLength - 1)),
             static_cast<std::int32_t>(options.speculative.draft_tree_paths)});
        if (!tree_verification_supported(parameters)) {
            throw std::invalid_argument("n-gram trees require single FP8, NVFP4 or Q8 GDN input projections");
        }
        // Fixed speculation (the reproducible route) verifies every copy round at the n-gram window.
        if (execution_schedule(parameters, options).fixed_speculation) {
            throw std::invalid_argument("n-gram trees need adaptive speculation; the reproducible route verifies "
                                        "copies as chains");
        }
    }
}

std::unique_ptr<SequencePlanImpl> build_sequence_candidate(const SequencePlanningInputs& inputs,
                                                           std::uint32_t main_page_groups) {
    if (main_page_groups == 0) {
        throw std::invalid_argument("Main KV physical page count must be positive");
    }
    auto impl                  = std::make_unique<SequencePlanImpl>();
    impl->parameters           = inputs.parameters;
    impl->capacity             = inputs.capacity;
    impl->main_page_groups     = main_page_groups;
    impl->kv_capacity          = static_cast<std::uint32_t>(checked_i32(
        static_cast<std::uint64_t>(main_page_groups) * static_cast<std::uint32_t>(kPagedKVPageSize),
        "resolved Paged KV capacity exceeds int32"));
    impl->max_concurrency      = inputs.max_concurrency;
    impl->prefill_chunk        = inputs.prefill_chunk;
    impl->idle_prefill_width   = inputs.idle_prefill_width;
    impl->prefill_groups       = inputs.prefill_groups;
    impl->dynamic_ablation     = inputs.dynamic_ablation;
    impl->execution_schedule   = inputs.execution_schedule;
    impl->draft_window         = inputs.draft_window;
    impl->neural_draft_window  = inputs.neural_draft_window;
    impl->round_shapes         = inputs.round_shapes;
    impl->dflash_width_costs   = inputs.dflash_width_costs;
    impl->tree_widths          = inputs.tree_widths;
    impl->draft_tree_paths     = inputs.draft_tree_paths;
    impl->ngram_draft_window   = inputs.ngram_draft_window;
    impl->ngram_batch_window   = inputs.ngram_batch_window;
    impl->ngram_min_match      = inputs.ngram_min_match;
    impl->ngram_tree_nodes     = inputs.ngram_tree_nodes;
    impl->speculative_backend  = inputs.speculative_backend;
    impl->proposal_head        = inputs.proposal_head;
    impl->features             = inputs.features;
    impl->use_cuda_graph       = inputs.use_cuda_graph;
    impl->causal_scoring       = inputs.causal_scoring;
    impl->device               = inputs.device;
    impl->vram_past_budget     = inputs.vram_past_budget;
    impl->multiprocessor_count = inputs.multiprocessor_count;
    impl->context_cache        = inputs.context_cache;
    impl->kv_storage           = inputs.kv_storage;
    impl->offload_fixed_bytes  = inputs.offload_fixed_bytes;
    impl->persistent           = persistent_layout(*impl);
    if (impl->context_cache.enabled) {
        // The whole Host budget is the slab pool that KV blocks and state snapshots share
        // (docs/maintainer/hybrid-prefix-cache-spec.md §5.4); a paused request recovers by
        // Replay. A budget too small for one snapshot is rejected here, before anything is
        // allocated. The backend pool is the MTP KV
        // pool, or the DFlash draft's paged full-attention pool.
        const KVPageGeometry* backend = nullptr;
        if (impl->speculative_backend == SpeculativeBackend::Mtp &&
            impl->persistent.decoder.mtp_kv) {
            backend = &impl->persistent.decoder.mtp_kv->pages.spec.geometry;
        } else if (impl->persistent.dflash && impl->persistent.dflash->full) {
            backend = &impl->persistent.dflash->full->pages.spec.geometry;
        }
        const HybridHostLayout host =
            plan_hybrid_host_layout(impl->persistent.decoder.text_kv.pages.spec.geometry, backend,
                                    impl->persistent.state_images.host.image_bytes);
        if (!impl->context_cache.host_capacity_bytes) {
            impl->context_cache.host_capacity_bytes = kDefaultHybridHostCacheBytes;
        }
        (void)hybrid_host_slabs(host, *impl->context_cache.host_capacity_bytes);
    } else {
        impl->context_cache.host_capacity_bytes = 0U;
        impl->context_cache.host_growth_capacity_bytes.reset();
    }
    impl->workspace = build_workspace_plan(*impl);
    if (impl->use_cuda_graph) {
        // Definitions remain per execution profile, but only one executable is instantiated for
        // each topology class, per batch size, of each family prepare_graphs() captures.
        std::uint64_t executables = 0;
        if (impl->speculative_backend == SpeculativeBackend::None) {
            executables = static_cast<std::uint64_t>(
                              graph_topology_classes(ordinary_graph_profiles(impl->capacity))) *
                          impl->max_concurrency;
            if (impl->features.dynamic_lora) { executables *= 2; } // stock and adapter-capable families
        } else {
            // Each speculative round family's profiles are captured at the family's own width for
            // every batch size, on the one frame viewed at that width, as a Forward/Finish pair.
            // MTP Finish keeps the Forward profiles; DFlash Finish has one executable per exact B.
            // Every MTP round proposes the next round's drafts at its neural family's draft length
            // (copy rounds at the configured neural depth), or one row through the gated proposal
            // chain at the configured depth.
            const bool mtp      = impl->speculative_backend == SpeculativeBackend::Mtp;
            const bool chain    = impl->execution_schedule.mtp_proposal_chain;
            bool split          = false;
            bool split_batches  = false;
            for (const SpeculativeRoundShape& shape : impl->round_shapes) {
                const std::uint32_t ar_depth =
                    mtp_family_proposal_drafts(shape, impl->neural_draft_window, chain);
                split                        = split || shape.split;
                split_batches                = split_batches || (shape.split && !shape.single_row);
                const auto profiles =
                    mtp           ? mtp_graph_profiles(impl->capacity, shape.verify_drafts, ar_depth,
                                                       mtp_chained_round(shape, 1U, chain))
                    : shape.split ? dflash_verify_graph_profiles(impl->capacity, shape.verify_drafts)
                                  : dflash_graph_profiles(impl->speculative_backend, impl->capacity,
                                                          shape.verify_drafts);
                // A tree family serves only the batch sizes that may verify its width. Chain
                // families serve every batch size: a round with a constrained row verifies the
                // chain whatever the tree table selects. A single-row family serves one row, a
                // batch-only family every other batch size.
                std::uint32_t batch_sizes = 0;
                for (std::uint32_t b = 1; b <= impl->max_concurrency; ++b) {
                    batch_sizes += round_shape_serves(shape, impl->tree_widths, b);
                }
                const std::uint64_t forward = graph_topology_classes(profiles);
                executables += (forward + (mtp ? forward : 1U)) * batch_sizes;
            }
            // adaptive-dflash's proposal graphs: the drafter's profiles at the whole block, for every
            // batch size a split family serves.
            if (split) {
                executables += static_cast<std::uint64_t>(graph_topology_classes(dflash_graph_profiles(
                                   impl->speculative_backend, impl->capacity, impl->neural_draft_window))) *
                               (split_batches ? impl->max_concurrency : 1U);
            }
        }
        const std::size_t lora_per_site = impl->execution_schedule.lossless ? kGraphLoraSiteAllowanceLossless
                                          : impl->execution_schedule.column_invariant_decode
                                              ? kGraphLoraSiteAllowanceColumnInvariant
                                              : kGraphLoraSiteAllowance;
        const GraphForward forward = graph_forward(*impl->parameters);
        const std::uint64_t layers_share =
            impl->execution_schedule.column_invariant_decode ? kGraphExecutableAllowanceColumnInvariant
                                                             : kGraphExecutableAllowance;
        const std::size_t per_executable = static_cast<std::size_t>(
            (layers_share * forward.visits / std::max<std::uint64_t>(forward.layers, 1U) +
             lora_per_site * forward.lora_sites + (forward.loop_steps != 0 ? kGraphLoopExecutableAllowance : 0U) +
             kGraphCutLaneAllowance * forward.cut_lanes) *
            gpu_steps::graph_memory_share());
        impl->graph_allowance_bytes = checked_add(
            kGraphDriverAllowance, checked_mul(per_executable, executables, "CUDA Graph executable allowance"),
            "CUDA Graph allowance");
    }

    // An elastic text KV region counts whole: the frames give it back as it grows. Offloaded experts add the
    // engine's staging and tables (candidates RF-04: the frames used to absorb them unplanned).
    impl->device_reservation_bytes = checked_add(
        checked_add(checked_add(checked_add(impl->persistent.bytes, impl->persistent.text_kv_region_bytes,
                                            "elastic KV region"),
                                impl->workspace.capacity, "sequence memory plan"),
                    impl->graph_allowance_bytes, "sequence graph allowance"),
        impl->offload_fixed_bytes, "offloaded experts' staging and tables");
    return impl;
}

} // namespace

namespace {
// INT8 KV prefills with the fast prompt kernel unless the original kernel was selected.
bool uses_fast_int8_prefill(const EngineOptions& options) {
    return options.kv_cache == KvCacheStorage::Int8Group64 && !options.original_int8_prefill_kernel;
}

static_assert(std::size_t{kDefaultPrefillSplitWorkspaceMiB} << 20 ==
              ops::kCausalPromptSplitWorkspaceDefaultBytes);

// INT8 and NVFP4 KV prefill with their fast prompt kernels unless the original was selected.
// Prompt P*V runs in FP16 unless the prompt-pv8 fast path is selected, and single-column decode
// keeps 128-key splits unless decode-split64 is (fast_paths.h). The MLP gate/up takes the q4-w4a8
// route at prefill widths when that path is selected, or with --a8-activations (A8Routes::q4_gate_up).
ExecutionSchedule execution_schedule(const execution::Parameters& parameters,
                                     const EngineOptions& options) {
    // The lossless route: causal scoring takes each window in one pass (its attention reads the window's
    // own keys); generation runs text through bf16 KV (V stored as BF16), without speculation.
    if (options.lossless) {
        if (options.purpose == EnginePurpose::CausalScoring && options.prefill_chunk < options.max_context) {
            throw std::invalid_argument("the Qwen3.5 lossless route scores a window in one pass: its prefill_chunk "
                                        "must cover max_context");
        }
        if (options.purpose == EnginePurpose::Generation &&
            (options.kv_cache != KvCacheStorage::BFloat16 ||
             options.speculative.backend != SpeculativeBackend::None || options.enable_vision)) {
            throw std::invalid_argument("Qwen3.5 lossless generation takes text requests with bf16 KV and no "
                                        "speculation");
        }
    }
    // The exact route is request-invariant (docs/maintainer/model-quality.md, 6.1); each request-coupling
    // fast path gives up one part of it, and each part holds whenever its coupling path is not selected.
    const FastPathSelection fast_paths = select_fast_paths(parameters.model, options);
    // The MTP drafting package (one-row rounds): the cut of --spec-min-p, the calibrated extents and
    // sampled drafts. Sampled drafts verify every draft (no cut), as on Qwen3.8-Flash-Next; the cut and
    // the calibrated extents read argmax drafts' probabilities.
    const bool mtp          = options.speculative.backend == SpeculativeBackend::Mtp;
    const bool offloaded    = parameters.model.offloaded_experts();
    const bool adaptive_mtp = fast_paths.selected(FastPath::AdaptiveMtp) &&
                              fast_paths.selected(FastPath::AdaptiveSpeculation);
    const bool sampled_mtp  = mtp && fast_paths.selected(FastPath::SampledMtpDrafts);
    const MtpDraftSwitches& switches = mtp_draft_switches();
    const double mtp_min_p =
        mtp && !sampled_mtp ? static_cast<double>(options.speculative.draft_min_p.value_or(0.0F)) : 0.0;
    const bool calibrated = mtp && !offloaded && !sampled_mtp && adaptive_mtp && switches.calibrated;
    const bool chain      = mtp && !sampled_mtp && adaptive_mtp && (mtp_min_p > 0.0 || calibrated);
    // --a8-activations' routes (the Engine refuses the flag where none applies, and on the reproducible and
    // lossless routes).
    const A8Routes a8 = options.a8_activations && options.fast_paths && !options.lossless
                            ? a8_activation_routes(fast_paths.configuration)
                            : A8Routes{};
    // The prompt routes of q8-dual-int8 (output projections) and q8-dual-int8-input (input projections).
    const PromptDenseRoutes dense_routes_selected = prompt_dense_routes(fast_paths);
    return {.fast = uses_fast_int8_prefill(options) ||
                    (options.kv_cache == KvCacheStorage::Nvfp4Group16 &&
                     !options.original_nvfp4_prefill_kernel),
            .pv8                     = fast_paths.selected(FastPath::PromptPv8),
            .query16                 = options.kv_cache == KvCacheStorage::Int8Group64 && !fast_paths.selected(FastPath::PromptInt8Scores),
            .bf16_prompt_split       = fast_paths.selected(FastPath::Bf16PromptSplit),
            .split_workspace_bytes   = std::size_t{options.prefill_split_workspace_mib} << 20,
            .decode_split64          = fast_paths.selected(FastPath::DecodeSplit64),
            .column_invariant_decode = fast_paths.invariant(FastPath::BatchedDecode),
            .single_column_decode    = fast_paths.selected(FastPath::SingleColumnDecode),
            .a8_decode               = fast_paths.selected(FastPath::BatchedA8Decode),
            .a4_decode               = fast_paths.selected(FastPath::BatchedA4Decode),
            .a8_residual_decode      = fast_paths.selected(FastPath::BatchedA8ResidualDecode),
            .a4_residual_decode      = fast_paths.selected(FastPath::BatchedA4ResidualDecode),
            .a8_subset_decode        = fast_paths.selected(FastPath::BatchedA8SubsetDecode),
            .row_invariant_partition = !fast_paths.selected(FastPath::BatchSplitAttention),
            .fixed_speculation       = !fast_paths.selected(FastPath::AdaptiveSpeculation),
            .grid_cache              = !fast_paths.selected(FastPath::FreeCacheResume),
            .held_extent             = !fast_paths.selected(FastPath::Preemption),
            .adaptive_mtp            = fast_paths.selected(FastPath::AdaptiveMtp) &&
                                       fast_paths.selected(FastPath::AdaptiveSpeculation),
            .adaptive_dflash         = fast_paths.selected(FastPath::AdaptiveDFlash) &&
                                       fast_paths.selected(FastPath::AdaptiveSpeculation),
            // Offloaded experts make an unverified draft column free (the verification's masked
            // padding routes no expert); resident targets save a column only by verifying a narrower
            // family (the cut and the calibrated extents, through the proposal chain).
            .mtp_draft_confidence    = mtp && (offloaded || (!sampled_mtp && (mtp_min_p > 0.0 || calibrated))),
            .mtp_min_p               = mtp_min_p,
            .mtp_proposal_chain      = chain,
            .mtp_calibrated_extent   = calibrated,
            .sampled_mtp_drafts      = sampled_mtp,
            .linear_routes         = fast_paths.selected(FastPath::Q4W4A8) || a8.q4_gate_up
                                         ? ops::LinearRoutes::Q4W4A8
                                         : ops::LinearRoutes::Exact,
            .prompt_output_routes    = dense_routes_selected.output,
            .prompt_input_routes     = dense_routes_selected.input,
            .q5_ksplit               = fast_paths.selected(FastPath::Q5KSplitMma),
            .gdn_arithmetic          = fast_paths.selected(FastPath::GdnF16Accumulate)
                                           ? ops::GdnChunkArithmetic::Fp16Accumulate
                                           : ops::GdnChunkArithmetic::Compensated,
            .fp16_gdn_state          = fast_paths.selected(FastPath::Fp16GdnState),
            .block_verification      = fast_paths.selected(FastPath::BlockVerification),
            .univer_trees            = fast_paths.selected(FastPath::UniverTrees),
            .gdn_tree_closed_form    = fast_paths.selected(FastPath::GdnTreeClosedForm),
            // --a8-activations' wide route first (as on Flash-Next), then the three-term form where both A4
            // forms are selected; the lossless route's experts are its own.
            .expert_wide             = options.lossless ? ops::offloaded_moe::WideA16::kExact
                                       : a8.experts_prefill && a8.experts ? ops::offloaded_moe::WideA16::kA8
                                       : fast_paths.selected(FastPath::ExpertA4Residual3)
                                           ? ops::offloaded_moe::WideA16::kA4Residual3
                                       : fast_paths.selected(FastPath::ExpertA4Residual)
                                           ? ops::offloaded_moe::WideA16::kA4Residual
                                           : ops::offloaded_moe::WideA16::kExact,
            .router_mma              = !options.lossless && fast_paths.selected(FastPath::RouterMma),
            .a8_experts              = a8.experts,
            .lossless                = options.lossless,
            .lossless_keys           = options.lossless && options.purpose == EnginePurpose::Generation
                                           ? static_cast<std::int32_t>(options.max_context)
                                           : 0,
            .lossless_design         = {.active = options.reference, .kv = options.kv_cache},
            .gumbel_sampling         = !options.fast_paths || options.lossless ||
                                       fast_paths.selected(FastPath::GumbelSampling),
            .coupled_mtp_steps       = std::holds_alternative<MoeConfig>(parameters.model.config().text.ffn)
                                           ? 1U
                                           : std::numeric_limits<std::uint32_t>::max(),
            .logits                  = options.logits_dtype == LogitsDtype::BF16 ? DType::BF16 : DType::FP32};
}
// The fast INT8, NVFP4 and K4V2 prompt kernels and the MXFP8 tiled kernel of FP8 and K8V4 KV
// run one 128-row CTA of one query head per SM; BF16 KV and the original INT8 and NVFP4 kernels use
// other tiles.
bool prefill_attention_runs_waves(const EngineOptions& options) {
    switch (options.kv_cache) {
    case KvCacheStorage::Int8Group64: return !options.original_int8_prefill_kernel;
    case KvCacheStorage::Nvfp4Group16: return !options.original_nvfp4_prefill_kernel;
    case KvCacheStorage::Fp8E4M3Row256:
    case KvCacheStorage::Fp8KeyNvfp4Value:
    case KvCacheStorage::Q4KeyVq2Value: return true;
    case KvCacheStorage::BFloat16:
    case KvCacheStorage::Bf16Packed: return false;
    }
    return false;
}
} // namespace

// Every chunk but a prompt's last one has the effective width, so with a prompt-attention kernel of
// whole-SM row blocks it is rounded down to whole prompt-attention waves, keeping each full chunk's
// attention free of a partial last wave.
std::uint32_t prefill_step_width(const execution::Parameters& parameters,
                                 const EngineOptions& options, std::uint32_t requested) {
    requested = std::min(requested, options.max_context);
    // The lossless route's attention is its own (no prompt waves): its window form needs the whole
    // window in one pass.
    if (options.lossless || !prefill_attention_runs_waves(options)) { return requested; }
    const auto& attention = *parameters.model.config().text.attention;
    const auto wave = static_cast<std::uint32_t>(ops::causal_softmax_attention_prompt_wave_tokens(
        {static_cast<std::int32_t>(attention.head_dim),
         static_cast<std::int32_t>(attention.num_attention_heads),
         static_cast<std::int32_t>(attention.num_key_value_heads)}));
    return requested < wave ? requested : requested / wave * wave;
}

std::uint32_t effective_prefill_chunk(const execution::Parameters& parameters,
                                      const EngineOptions& options) {
    return prefill_step_width(parameters, options, options.prefill_chunk);
}

std::vector<std::uint32_t> idle_prefill_widths_impl(const execution::Parameters& parameters,
                                                    const EngineOptions& options) {
    if (options.purpose != EnginePurpose::Generation ||
        !select_fast_paths(parameters.model, options)
             .selected(FastPath::IdleWidePrefill)) {
        return {};
    }
    // Each width is taken as the chunk is (prefill_step_width), then kept on the chunk's grid.
    std::array<std::uint32_t, kIdlePrefillRequestedWidths.size()> steps{};
    for (std::size_t i = 0; i < steps.size(); ++i) {
        steps[i] = prefill_step_width(parameters, options, kIdlePrefillRequestedWidths[i]);
    }
    return idle_prefill_width_ladder(effective_prefill_chunk(parameters, options), steps);
}

std::uint32_t resolve_auto_draft_length_impl(const execution::Parameters& parameters,
                                             EngineOptions& options) {
    // A block drafter's automatic ceiling, unless given: the configuration's block.
    if (options.speculative.draft_tokens_auto && is_masked_draft_backend(options.speculative.backend) &&
        options.speculative.draft_tokens == 0) {
        options.speculative.draft_tokens = dflash_auto_ceiling(
            select_fast_paths(parameters.model, options).configuration, options.speculative.backend);
        // A DSpine drafter drafts at most its trained block less the anchor (validate's DSpine window): a drafter of a
        // block below 16 takes that as its ceiling instead of being refused a window nobody asked for.
        if (options.speculative.backend == SpeculativeBackend::DSpine && parameters.model.config().draft &&
            parameters.model.config().draft->dspine) {
            options.speculative.draft_tokens =
                std::min(options.speculative.draft_tokens, parameters.model.config().draft->dspine->block_size - 1U);
        }
    }
    const ExecutionSchedule schedule = execution_schedule(parameters, options);
    // Automatic lengths take automatic trees where the configuration measured them faster (dflash_trees).
    if (options.speculative.draft_tokens_auto && schedule.adaptive_dflash && !options.speculative.draft_trees_off &&
        !options.speculative.draft_tree_auto &&
        !tree_table_enabled(options.speculative.draft_tree_nodes) && tree_verification_supported(parameters) &&
        dflash_trees(select_fast_paths(parameters.model, options).configuration, options.speculative.backend).columns != 0) {
        options.speculative.draft_tree_auto = true;
    }
    if (!options.speculative.draft_tokens_auto || schedule.adaptive_mtp || schedule.adaptive_dflash) {
        return 0;
    }
    // The policies act only where speculation is adaptive; a qualification run that names one must
    // also name adaptive-speculation.
    for (const FastPath policy : {FastPath::AdaptiveMtp, FastPath::AdaptiveDFlash}) {
        if (std::find(options.fast_path_candidates.begin(), options.fast_path_candidates.end(), policy) !=
            options.fast_path_candidates.end()) {
            throw std::invalid_argument(std::string("--fast-path ") + fast_path_name(policy) +
                                        " acts only where speculation is adaptive: add --fast-path "
                                        "adaptive-speculation");
        }
    }
    const FastPathSelection fast =
        select_fast_paths(parameters.model, options);
    options.speculative.draft_tokens_auto = false;
    options.speculative.draft_tokens =
        std::min(options.speculative.draft_tokens,
                 auto_fixed_draft_tokens(fast.configuration, options.speculative.backend));
    // A --no-fast-path of the policy has acted: it made the length fixed, where the policy no longer
    // applies, so a later selection must not refuse it as an exclusion of a path that is not selected.
    std::erase(options.fast_path_exclusions, FastPath::AdaptiveMtp);
    std::erase(options.fast_path_exclusions, FastPath::AdaptiveDFlash);
    return options.speculative.draft_tokens;
}

const MtpDraftSwitches& mtp_draft_switches() {
    static const MtpDraftSwitches switches = [] {
        MtpDraftSwitches out;
        out.calibrated = temporary_switches::flag("INFERNIX_TMP_QWEN35_MTP_CALIBRATED");
        out.draft_log  = temporary_switches::value("INFERNIX_TMP_QWEN35_MTP_DRAFT_LOG").value_or(std::string());
        return out;
    }();
    return switches;
}

std::string mtp_draft_switch_report_impl(const execution::Parameters& parameters, const EngineOptions& options) {
    // The switches' values are in the startup log's temporary switches line; this is what they resolved to.
    const ExecutionSchedule schedule = execution_schedule(parameters, options);
    const auto flag                  = [](bool value) { return value ? "1" : "0"; };
    return std::string("spec-min-p ") + std::to_string(schedule.mtp_min_p) +
           ", probabilities " + flag(schedule.mtp_draft_confidence) +
           ", proposal chain " + flag(schedule.mtp_proposal_chain) +
           ", calibrated extents " + flag(schedule.mtp_calibrated_extent) +
           ", sampled drafts " + flag(schedule.sampled_mtp_drafts);
}

std::uint32_t resolve_auto_ngram_impl(const Model& model, EngineOptions& options) {
    SpeculativeOptions& spec = options.speculative;
    if (!spec.ngram_draft_tokens_auto) { return spec.ngram_draft_tokens; }
    const FastPathSelection fast = select_fast_paths(model, options);
    // Fixed speculation verifies every round at the n-gram window (decode_dflash_batch,
    // decode_mtp_batch): auto keeps copies off there.
    const bool adaptive        = fast.selected(FastPath::AdaptiveSpeculation);
    const bool adaptive_drafts = spec.draft_tokens_auto && (fast.selected(FastPath::AdaptiveMtp) ||
                                                            fast.selected(FastPath::AdaptiveDFlash));
    const NgramSettings settings =
        adaptive ? auto_ngram_settings(fast.configuration, spec.backend, adaptive_drafts) : NgramSettings{};
    apply_auto_ngram(spec, settings);
    return settings.window;
}

std::unique_ptr<qwen3_5::detail::SequencePlannerImpl>
make_sequence_planner_impl(const execution::Parameters& parameters, DeviceContext& device,
                           const EngineOptions& options, std::uint32_t idle_prefill_width,
                           const ProgramOffloadOptions* offload) {
    validate_target_options(parameters, options);
    if (idle_prefill_width != 0) {
        const std::vector<std::uint32_t> widths = idle_prefill_widths_impl(parameters, options);
        if (std::find(widths.begin(), widths.end(), idle_prefill_width) == widths.end()) {
            throw std::invalid_argument("idle prefill width is not an idle-wide-prefill width of "
                                        "these options");
        }
    }
    TreeWidthPlan tree_widths = resolve_tree_widths(parameters, options);
    // Fixed speculation (the exact route, and any route without adaptive-speculation) verifies the chain at a
    // fixed width every round and never picks a tree (decode_mtp/dflash rounds), so no tree family is
    // planned or captured: its column-invariant attention workspace does not hold the tree route.
    if (execution_schedule(parameters, options).fixed_speculation) { tree_widths = TreeWidthPlan{}; }
    // Fixed speculation verifies every copy round at the n-gram window, which a narrower batched
    // window would leave without a family for its batches.
    if (execution_schedule(parameters, options).fixed_speculation &&
        options.speculative.ngram_batch_draft_tokens != 0 &&
        options.speculative.ngram_batch_draft_tokens != options.speculative.ngram_draft_tokens) {
        throw std::invalid_argument("a batched ngram window needs adaptive speculation");
    }
    const bool adaptive_mtp    = execution_schedule(parameters, options).adaptive_mtp;
    const bool adaptive_dflash = execution_schedule(parameters, options).adaptive_dflash;
    const FastPathConfiguration configuration = select_fast_paths(parameters.model, options).configuration;
    // adaptive-dflash verifies its policy's chain widths. Automatic trees of K + 5 and K + 9 columns
    // on its 15-draft block, whose main chain took all fifteen, ran slower than the chain they replace
    // (2026-10-22, NVFP4 27B, one request: 20 and 24 columns -1.0 to -1.9 % by the same-text estimate),
    // so automatic widths are not those there.
    if (adaptive_dflash) {
        tree_widths.automatic.clear();
        tree_widths.automatic_max_batch = 0;
        // Where the configuration lists free trees (resolve_auto_draft_length_impl asked for them), they take the chains' place.
        if (options.speculative.draft_tree_auto && tree_verification_supported(parameters)) {
            const DFlashTrees trees = dflash_trees(configuration, options.speculative.backend);
            if (trees.columns != 0) {
                tree_widths.automatic = {trees.columns};
                if (options.max_context > trees.long_context) { tree_widths.automatic.insert(tree_widths.automatic.begin(), trees.long_columns); }
                tree_widths.automatic_max_batch = std::min(trees.rows, options.max_concurrency);
                tree_widths.long_context        = trees.long_context;
                if (options.max_concurrency > trees.rows) { tree_widths.batch_columns = trees.batch_columns; }
                tree_widths.free_chain          = true;
            }
        }
    }
    // MTP trees extend each chain over its drafts' sparse proposals, which only sampled-mtp-drafts
    // publishes (the confidence schedules of offloaded experts, the cut and the calibrated extents
    // draft argmax chains). Beside adaptive-mtp's draft-length policy, whose rounds a tree would
    // replace, automatic widths resolve to chains; a fixed table's batch sizes verify trees instead.
    if (options.speculative.backend == SpeculativeBackend::Mtp) {
        const ExecutionSchedule schedule = execution_schedule(parameters, options);
        const bool sparse = schedule.sampled_mtp_drafts && !schedule.mtp_draft_confidence;
        if (tree_table_enabled(options.speculative.draft_tree_nodes) && !sparse) {
            throw std::invalid_argument(
                "MTP tree verification needs --fast-path sampled-mtp-drafts (and resident experts)");
        }
        if (!sparse || adaptive_mtp) {
            tree_widths.automatic.clear();
            tree_widths.automatic_max_batch = 0;
        }
    }
    // resolve_auto_draft_length made --draft-tokens auto a fixed length wherever its policy does
    // not act; without it the rounds would silently draft the ceiling.
    if (options.speculative.draft_tokens_auto && !adaptive_mtp && !adaptive_dflash) {
        throw std::logic_error("--draft-tokens auto reached planning without its policy; "
                               "resolve_auto_draft_length was not applied");
    }
    const std::vector<SpeculativeRoundShape> round_shapes = speculative_round_shapes(
        options, tree_widths, adaptive_mtp, adaptive_dflash,
        dflash_batch_drafts(configuration, options.speculative.backend));
    std::uint32_t draft_window = 0;
    for (const SpeculativeRoundShape& shape : round_shapes) {
        draft_window = std::max(draft_window, shape.verify_drafts);
    }
    SequencePlanningInputs inputs{
        .parameters          = &parameters,
        .neural_draft_window = options.speculative.draft_tokens,
        .round_shapes        = round_shapes,
        .dflash_width_costs  = dflash_width_costs(configuration, options.speculative.backend),
        .tree_widths         = std::move(tree_widths),
        .draft_tree_paths    = options.speculative.draft_tree_paths,
        .ngram_draft_window  = options.speculative.ngram_draft_tokens,
        .ngram_batch_window  = options.speculative.ngram_batch_draft_tokens,
        .ngram_min_match     = options.speculative.ngram_min_match,
        .ngram_tree_nodes    = options.speculative.ngram_tree_nodes,
        .capacity            = options.max_context,
        .max_concurrency     = options.max_concurrency,
        .prefill_chunk       = effective_prefill_chunk(parameters, options),
        .idle_prefill_width  = idle_prefill_width != 0 ? idle_prefill_width
                                                       : effective_prefill_chunk(parameters, options),
        .execution_schedule   = execution_schedule(parameters, options),
        .draft_window         = draft_window,
        .speculative_backend  = options.speculative.backend,
        .kv_storage           = options.kv_cache,
        .proposal_head        = options.speculative.proposal_head,
        // The loaded model's options (validate_target_options checked them against these options): they
        // carry the RAM ledger's tier choice.
        .features             = parameters.model.options(),
        // Lossless decode rounds are captured too: nothing on their path waits for the host, and the
        // attention's launches depend on the round's shape, not on its key bound.
        .use_cuda_graph       = options.use_cuda_graph,
        .causal_scoring       = options.purpose == EnginePurpose::CausalScoring,
        .prefill_groups       = options.purpose == EnginePurpose::Generation && options.max_concurrency > 1 &&
                                select_fast_paths(parameters.model, options).selected(FastPath::PrefillGroups),
        .dynamic_ablation     = options.dynamic_ablation,
        .device               = options.device,
        .vram_past_budget     = options.vram_past_budget,
        .multiprocessor_count = device.multiprocessor_count(),
        .context_cache        = options.context_cache,
    };
    if (offload != nullptr) {
        inputs.offload_fixed_bytes = ProgramOffload::fixed_bytes(
            parameters,
            offload_round_geometry(inputs.max_concurrency, inputs.draft_window, inputs.prefill_chunk,
                                   inputs.idle_prefill_width, inputs.speculative_backend, inputs.neural_draft_window,
                                   inputs.ngram_draft_window, inputs.device),
            offload->engine);
    }
    const std::uint32_t logical_pages = page_count(inputs.capacity);
    const std::uint32_t minimum_pages = std::max(logical_pages, inputs.max_concurrency);
    const auto maximum_pages          = static_cast<std::uint32_t>(
        maximum_main_page_groups(inputs.max_concurrency, logical_pages, inputs.context_cache));

    auto planner     = std::make_unique<qwen3_5::detail::SequencePlannerImpl>();
    planner->inputs  = inputs;
    planner->minimum = build_sequence_candidate(inputs, minimum_pages);
    planner->curve   = runtime::SequenceCapacityCurve{
          .main_page_tokens                     = static_cast<std::uint32_t>(kPagedKVPageSize),
          .minimum_main_page_groups             = minimum_pages,
          .maximum_main_page_groups             = maximum_pages,
          .minimum_device_reservation_bytes     = planner->minimum->device_reservation_bytes,
          .bytes_per_additional_main_page_group = 0,
    };
    if (minimum_pages < maximum_pages) {
        auto adjacent = build_sequence_candidate(inputs, minimum_pages + 1U);
        if (adjacent->device_reservation_bytes <= planner->minimum->device_reservation_bytes) {
            throw std::logic_error("Qwen3.5 sequence layout has a nonpositive KV capacity stride");
        }
        planner->curve.bytes_per_additional_main_page_group =
            adjacent->device_reservation_bytes - planner->minimum->device_reservation_bytes;
    }
    return planner;
}

std::unique_ptr<SequencePlanImpl>
finalize_sequence_plan_impl(std::unique_ptr<qwen3_5::detail::SequencePlannerImpl> planner,
                            std::uint32_t main_page_groups) {
    if (planner == nullptr || planner->minimum == nullptr) {
        throw std::invalid_argument("Qwen3.5 sequence planner is empty");
    }
    const std::size_t expected = planner->curve.reservation_bytes(main_page_groups);
    std::unique_ptr<SequencePlanImpl> plan;
    if (main_page_groups == planner->curve.minimum_main_page_groups) {
        plan = std::move(planner->minimum);
    } else {
        plan = build_sequence_candidate(planner->inputs, main_page_groups);
    }
    if (plan->device_reservation_bytes != expected) {
        throw std::logic_error(
            "Qwen3.5 physical sequence layout is not affine in Main KV page capacity");
    }
    return plan;
}

} // namespace infernix::models::qwen3_5::detail
