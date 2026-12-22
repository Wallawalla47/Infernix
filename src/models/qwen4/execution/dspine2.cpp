#include "models/qwen4/execution/dspine2.h"
#include "models/qwen4/execution/forward.h"

#include "core/layout.h"
#include "core/nvtx.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix/ops/screened_head.h"
#include "infernix/ops/ggml_linear.h"
#include "infernix/ops/ggml_rows.h"
#include "infernix/ops/speculative_round.h"
#include "infernix/ops/candidate_selector.h"
#include "ops/qsa/qsa_select.h"

#include <algorithm>
#include <array>
#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace infernix::models::qwen4::execution {
namespace {

constexpr std::int32_t H = ops::kDSpine2Hidden;
constexpr std::int32_t R = ops::kDSpine2Rows; // a block's proposals
// The target's stored layers the drafter reads. With a loop adapter (docs/looped-qwen.md) their K/V and states are
// those of their last visit (TextConfig::visit_of), as the taps' are.
constexpr std::array<std::uint32_t, 5> kQsaLayers{23, 27, 31, 35, 39};
constexpr std::array<std::uint32_t, 2> kGdnLayers{34, 38};

std::int32_t dim(std::uint64_t v) { return static_cast<std::int32_t>(v); }

template <class A>
constexpr bool kRuns = std::is_same_v<A, WorkspaceArena>;

// Pass 1 through the head's screen: up to 128 rows a column rescored exactly.
constexpr ops::ScreenedHeadPolicy kPassOnePolicy{.margin = 5.0F, .rescored = 128};

// The workspace a linear of a drafter shape may take, whatever the companion's formats (BF16, Q8_G32, NVFP4; A16).
std::size_t linear_pad(std::int32_t n, std::int32_t k, std::int32_t columns) {
    std::size_t most = 0;
    for (const QType qtype : {QType::BF16, QType::Q8_G32_FP16, QType::NVFP4}) {
        try {
            most = std::max(most, ops::linear_workspace_capacity_bytes(qtype, n, k, ops::LinearPolicy::A16Only, columns,
                                                                       columns));
        } catch (const std::exception&) {
            // A format without that shape's profile is one the constructor refuses there.
        }
    }
    return most;
}

void embed_tokens(const Tensor& ids, const Weight& table, Tensor& out, cudaStream_t s, std::uint32_t* error) {
    ops::embedding(ids, table, out, s, DeviceFault{.word = error, .value = kErrorTokenId});
}

// One proposal, run (A = WorkspaceArena) or planned (A = WorkspaceLayoutBuilder: the allocations alone). Linears
// take their workspace from the same arena after the tensors they write.
template <class A>
struct Proposal {
    A& a;
    const DSpine2Operands* p;
    cudaStream_t s;
    float eps;

    Tensor alloc(DType dtype, std::initializer_list<std::int32_t> shape) { return a.alloc(dtype, shape); }

    void linear(const Tensor& x, const Weight* w, std::int32_t n, Tensor& out) {
        if constexpr (kRuns<A>) {
            ops::linear(x, *w, out, ops::LinearPolicy::A16Only, a, s);
        } else {
            auto scope = a.scope();
            (void)a.alloc_bytes(std::max<std::size_t>(linear_pad(n, x.ne[0], x.ne[1]), 1));
            (void)out;
        }
    }

    // The projection finished in its own launch (ops::dspine2_linear) where its format has that route, else into
    // `plain` and then `step` (the elementwise Op): the same bits.
    template <class Step>
    void linear(const Tensor& x, const Weight* w, std::int32_t n, Tensor& plain, const ops::DSpine2Finish& finish,
                Tensor& out, Step&& step) {
        if constexpr (kRuns<A>) {
            if (ops::dspine2_linear_fused(*w, x.ne[1], finish.kind)) {
                ops::dspine2_linear(x, *w, finish, out, s);
                return;
            }
        }
        linear(x, w, n, plain);
        if constexpr (kRuns<A>) { step(); }
    }
};

} // namespace

DSpine2::DSpine2(const Parameters& parameters, const DSpine2Config& config, DeviceContext& device, WorkspaceArena& work,
                 CyclicKVCacheLayerView ring, const ForwardKV& kv, const LinearAttentionStatePool& gdn,
                 std::uint32_t max_context, std::uint32_t* error, DSpine2SideStream side)
    : parameters_(parameters), p_(*parameters.dspine2), config_(config), device_(device), work_(work), side_(side),
      max_context_(max_context), error_(error) {
    const TextConfig& c = parameters.model.config().text;
    if (ring.head_dim * 2 != ops::kDSpine2FeatureRows || ring.num_kv_heads != 1 || ring.capacity < 3 ||
        ring.k.dtype != DType::BF16) {
        throw std::invalid_argument("Qwen4 DSpine2: the context ring must hold one BF16 feature column a position");
    }
    ring_ = ops::DSpine2Ring{ring.k.data, ring.v.data, static_cast<std::int32_t>(ring.capacity),
                             static_cast<std::int32_t>(ring.padded_capacity)};
    if (config_.candidates != 64 && config_.candidates != 128) {
        throw std::invalid_argument("Qwen4 DSpine2: the pass-1 candidates must be 64 or 128");
    }
    block_tables_ = kv.block_tables;
    for (const std::uint32_t layer : kQsaLayers) {
        const ops::QsaKVLayer& l = kv.layers.at(c.compact_layer_indices.at(c.visit_of(layer)));
        // The reader decodes every storage but the vector-quantized one (ops::dspine2_qsa_attention) at the
        // target's geometry, from device pages.
        if (l.kv.storage == KvCacheStorage::Q4KeyVq2Value || l.kv.head_dim != 256 || l.kv.num_kv_heads != 2 || l.spaces.host_pages != 0) {
            throw std::invalid_argument("Qwen4 DSpine2: the drafter reads the target's K/V in device pages of a storage "
                                        "other than k4v2");
        }
        pooled_.push_back(l);
        qsa_.push_back(ops::DSpine2TargetKV{.kv = l.kv, .block_tables = kv.block_tables, .table_rows = {}});
    }
    for (std::size_t g = 0; g < kGdnLayers.size(); ++g) {
        const std::uint32_t index = c.compact_layer_indices.at(c.visit_of(kGdnLayers[g]));
        const LinearAttentionStateLayerView view = gdn.layer_view(index);
        // FP32 states, or FP16 ones (--fast-path fp16-gdn-state).
        const bool fp16 = view.recurrent.dtype == DType::FP16;
        if ((!fp16 && view.recurrent.dtype != DType::FP32) || view.recurrent.ne[0] != 128 ||
            view.recurrent.ne[1] != 128 || view.recurrent.ne[2] != 32) {
            throw std::invalid_argument("Qwen4 DSpine2: the drafter reads the target's FP32 or FP16 GDN states "
                                        "[128, 128, 32] a slot");
        }
        states_[g] = ops::DSpine2TargetState{.base        = view.recurrent.data,
                                             .fp16        = fp16,
                                             .slot_stride = static_cast<std::int64_t>(view.recurrent.nb[3] / (fp16 ? 2 : 4)),
                                             .slots       = {}};
    }
}

void DSpine2::materialize(const DFlash2ContextCall& call) {
    if (call.max_count == 0) { return; }
    ops::dspine2_store_context(call.features, call.positions, call.counts, call.slots, ring_, device_.stream);
}

void DSpine2::pass_one(const Tensor& hidden, Tensor& logits) {
    const cudaStream_t s = device_.stream;
    if (const auto& proposal = parameters_.draft_head.rows) {
        // --lm-head-draft: the artifact's proposal head (a frequency shortlist of the vocabulary's rows); the candidates'
        // rows become token ids after the top-K (remap_candidates), and the tail rescores them with the text head.
        if (proposal->is_ggml()) {
            ops::ggml_linear(hidden, proposal->ggml, logits, nullptr, 0, work_, s, ops::LinearRoutes::Exact);
        } else {
            ops::projection_fp32(hidden, proposal->weight, logits, s);
        }
        return;
    }
    if (parameters_.output_head_weight) {
        ops::projection_fp32(hidden, parameters_.output_head_weight->weight, logits, s);
    } else {
        const Tensor* rows[] = {&parameters_.output_head};
        ops::projection_fp32(hidden, rows, logits, s);
    }
}

void DSpine2::pass_one_listed(const Tensor& hidden, std::int32_t ranks, Tensor& rows, Tensor& logits, Tensor& counts,
                              WorkspaceArena& workspace, cudaStream_t s) {
    // The screened head's listed rows and their exact logits (the head's 2-bit screen ranks every row; the rows it
    // lists near each column's best, at least `ranks` of them, take the exact head's logits). Columns in calls of at
    // most kScreenedHeadMaxColumns. With --lm-head-draft the proposal head's screen ranks its shortlist (half the
    // vocabulary's rows and bytes), and the rows it lists, as token ids, take the text head's logits.
    const auto& proposal = parameters_.draft_head;
    const Weight none{};
    const Weight& head   = parameters_.output_head_weight ? parameters_.output_head_weight->weight : none;
    const Tensor bf16    = parameters_.output_head_weight ? Tensor{} : parameters_.output_head;
    const std::int32_t N = hidden.ne[1];
    for (std::int32_t c0 = 0; c0 < N; c0 += ops::kScreenedHeadMaxColumns) {
        const std::int32_t n = std::min(ops::kScreenedHeadMaxColumns, N - c0);
        Tensor r = rows.slice(1, c0, n), l = logits.slice(1, c0, n);
        Tensor c(static_cast<std::int32_t*>(counts.data) + c0, DType::I32, {n});
        if (proposal.screen) {
            Tensor none_listed;
            ops::screened_head_rows(hidden.slice(1, c0, n), Tensor{}, none, *proposal.screen, head_rows(), ranks,
                                    kPassOnePolicy, r, none_listed, c, workspace, s);
            continue;
        }
        ops::screened_head_rows(hidden.slice(1, c0, n), bf16, head, *parameters_.output_head_screen,
                                dim(parameters_.model.resources().public_token_count), ranks, kPassOnePolicy, r, l, c,
                                workspace, s);
    }
    if (proposal.screen) {
        remap_candidates(rows, s);
        ops::dspine2_row_dots(p_.head_rows, rows, rows.ne[0], rows.ne[0], hidden, logits, rows.ne[0], s);
    }
}

void dspine2_gather_head(const DSpine2Operands& d, const Tensor& ids, Tensor& out, cudaStream_t stream) {
    ops::ggml_embedding(ids, d.head_gather.value(), out, stream);
}

void DSpine2::build_tree(const DFlash2TreeCall& call) {
    // The proposal's chain gains side leaves (candidate_chain_tree): siblings of chain columns, ranked by the step's
    // recorded scores (greedy rows) or drawn without replacement from the step's law (sampled rows). The tail's
    // later steps are conditioned on the chain, so a side column takes no children.
    const cudaStream_t s = device_.stream;
    const std::int32_t D = call.shape.main_depth;
    if (call.configs == nullptr || D < 1 || call.candidates.numel() != 16LL * D || call.scores.numel() != 16LL * D ||
        call.laws.numel() != 16LL * D || call.chain.numel() < D || call.drafts.numel() < D) {
        throw std::invalid_argument("Qwen4 DSpine2: a tree's lattice does not match its depth");
    }
    CUDA_CHECK(cudaMemcpyAsync(call.drafts.data, call.chain.data, 4ULL * static_cast<std::size_t>(D),
                               cudaMemcpyDeviceToDevice, s));
    Tensor drafts  = call.drafts;
    Tensor columns = call.column_candidates;
    Tensor q       = call.proposal_q;
    Tensor rows    = call.tree_rows;
    Tensor masks   = call.tree_masks;
    Tensor valid   = call.valid_columns;
    ops::candidate_chain_tree(call.candidates.view({16, D, 1}), call.laws.view({16, D, 1}), call.scores.view({16, D, 1}),
                              call.frontiers, call.current_extents, call.configs, call.shape, drafts, columns, q, rows,
                              masks, valid, s);
}

void DSpine2::remap_candidates(Tensor& candidates, cudaStream_t s) {
    if (parameters_.draft_head.token_ids.data == nullptr) { return; }
    Tensor flat = candidates.view({static_cast<std::int32_t>(candidates.numel())});
    ops::proposal_remap_token_ids(flat, static_cast<const std::int32_t*>(parameters_.draft_head.token_ids.data),
                                  head_rows(), s);
}

std::int32_t DSpine2::head_rows() const {
    const Tensor& ids = parameters_.draft_head.token_ids;
    return ids.data != nullptr ? static_cast<std::int32_t>(ids.numel()) : dim(parameters_.model.config().text.vocab_size);
}

namespace {

// The proposal's steps (shared by DSpine2::propose and workspace_bytes): `run` is the drafter in a real call.
struct ProposeIo {
    Tensor anchors, frontiers, slots;
    const ops::SamplingConfig* configs = nullptr;
    Tensor drafts, candidates, q, confidence;
    Tensor lattice; // FP32 [16, K, 1]: a tree engine's one-row proposal keeps its candidates' scores (empty: none)
};

} // namespace

// Rows a gathered head's row_dots takes at a time (its BF16 copies: 16 MiB).
constexpr std::int32_t kHeadGatherRows = 4096;

// out[i, n] = head row ids[n ids_stride + i] . x[:, n] (ops::dspine2_row_dots): in place for a BF16 or Q8 head; a head
// read through head_gather has its rows gathered to BF16 first, kHeadGatherRows at a time.
template <class A>
static void head_dots(A& arena, const DSpine2Operands* p, const Tensor& ids, std::int32_t m, std::int64_t ids_stride,
                      std::int32_t columns, const Tensor& x, Tensor& out, std::int64_t out_stride, cudaStream_t s) {
    constexpr bool run = std::is_same_v<A, WorkspaceArena>;
    if (!p->head_gather) {
        if constexpr (run) { ops::dspine2_row_dots(p->head_rows, ids, m, ids_stride, x, out, out_stride, s); }
        return;
    }
    const std::int32_t chunk = std::max(1, kHeadGatherRows / m);
    for (std::int32_t c0 = 0; c0 < columns; c0 += chunk) {
        const std::int32_t n = std::min(chunk, columns - c0);
        auto scope           = arena.scope();
        Tensor gather        = arena.alloc(DType::I32, {m * n});
        Tensor local         = arena.alloc(DType::I32, {m * n});
        Tensor rows          = arena.alloc(DType::BF16, {ops::kDSpine2Hidden, m * n});
        if constexpr (run) {
            const Tensor chunk_ids(static_cast<std::int32_t*>(ids.data) + c0 * ids_stride, DType::I32, {m, n});
            ops::dspine2_gather_ids(chunk_ids, m, ids_stride, n, gather, local, s);
            dspine2_gather_head(*p, gather, rows, s);
            ops::DSpine2TableRows table;
            table.values  = rows.data;
            table.rows    = m * n;
            table.row_pad = ops::kDSpine2Hidden;
            const Tensor xs(static_cast<std::uint16_t*>(x.data) + static_cast<std::int64_t>(c0) * ops::kDSpine2Hidden,
                            DType::BF16, {ops::kDSpine2Hidden, n});
            Tensor os(static_cast<float*>(out.data) + c0 * out_stride, DType::FP32, {m, n});
            ops::dspine2_row_dots(table, local, m, m, xs, os, out_stride, s);
        }
    }
}

// Runs (or plans) everything before the tail and returns the tail's step, to be called for steps 0, 1, ...
template <class A>
static std::function<void(std::int32_t)>
propose_steps(A& arena, const DSpine2Operands* p, DSpine2* self, const ProposeIo* io, std::int32_t B,
              std::int32_t drafts_out, std::int32_t K, std::int32_t vocab, std::int32_t valid_rows,
              std::uint32_t max_context, const ops::QsaGeometry& geometry, float eps, cudaStream_t s,
              const std::function<void(Tensor&, Tensor&, Tensor&, Tensor&, Tensor&)>* gather,
              const std::function<void(const Tensor&, Tensor&)>* embed,
              const std::function<void(std::int32_t, const Tensor&, const Tensor&, void*, std::size_t,
                                       Tensor&, Tensor&, Tensor&, Tensor&, cudaStream_t)>* select,
              const std::function<void(std::int32_t, const Tensor&, const Tensor&, const Tensor&,
                                       const Tensor&, const Tensor&, const Tensor&, void*, Tensor&,
                                       Tensor&)>* attend,
              const std::function<void(std::int32_t, const Tensor&, const Tensor*, const Tensor*,
                                       const Tensor&, std::int32_t, std::int32_t, std::int32_t,
                                       const DSpine2LayerOperands&, Tensor&, cudaStream_t)>* gdn_read,
              const std::function<void(const Tensor&, Tensor&)>* head_logits,
              const std::function<void(const Tensor&, std::int32_t, Tensor&, Tensor&, Tensor&,
                                       WorkspaceArena&, cudaStream_t)>* head_listed,
              const DSpine2SideStream* side) {
    (void)self;
    Proposal<A> P{arena, p, s, eps};
    constexpr bool run = kRuns<A>;
    const std::int32_t N = R * B, S6 = 6 * B;
    const auto L = [&](const Tensor& x, const Weight* w, std::int32_t n, Tensor& out) { P.linear(x, w, n, out); };
    // The projections an elementwise step follows: `plain` holds the bare projection where the two run apart.
    using Finish         = ops::DSpine2Finish;
    const auto L_silu    = [&](const Tensor& x, const Weight* w, std::int32_t n, Tensor& plain, Tensor& out,
                            std::int32_t groups = 1) {
        P.linear(x, w, n, plain, {.kind = Finish::Kind::Silu, .groups = groups}, out,
                 [&] { ops::dspine2_silu_regroup(plain, groups, out, s); });
    };
    const auto L_add = [&](const Tensor& x, const Weight* w, std::int32_t n, Tensor& plain, const Tensor& a, Tensor& out) {
        P.linear(x, w, n, plain, {.kind = Finish::Kind::Add, .a = &a}, out, [&] { ops::dspine2_add(a, plain, out, s); });
    };
    const auto L_swiglu = [&](const Tensor& x, const Weight* w, std::int32_t n, Tensor& plain, Tensor& out) {
        P.linear(x, w, n, plain, {.kind = Finish::Kind::SwiGlu}, out, [&] { ops::dspine2_silu_mul_halves(plain, out, s); });
    };

    // 1. The committed context and the anchor's embedding.
    Tensor taps6    = P.alloc(DType::BF16, {6 * H, B});
    Tensor boundary = P.alloc(DType::BF16, {H, 3, B, 2});
    Tensor valid    = P.alloc(DType::I32, {3, B});
    Tensor index_q  = P.alloc(DType::BF16, {ops::kDSpine2IndexRows, B, ops::kDSpine2QsaLayers});
    Tensor previous = P.alloc(DType::I32, {B});
    Tensor e        = P.alloc(DType::BF16, {H, B});
    Tensor h_prev   = P.alloc(DType::BF16, {H, B});
    if constexpr (run) {
        (*gather)(taps6, boundary, valid, index_q, previous);
        (*embed)(io->anchors, e);
        CUDA_CHECK(cudaMemcpy2DAsync(h_prev.data, H * 2ULL, static_cast<std::byte*>(taps6.data) + 5ULL * H * 2,
                                     6ULL * H * 2, H * 2ULL, static_cast<std::size_t>(B), cudaMemcpyDeviceToDevice, s));
    }
    // The target's selection at a - 1 and the positions each reader attends.
    std::array<Tensor, 5> positions, lengths;
    {
        Tensor selected = P.alloc(DType::I32, {512, B});
        Tensor counts   = P.alloc(DType::I32, {B});
        for (std::int32_t l = 0; l < 5; ++l) {
            positions[l] = P.alloc(DType::I32, {ops::kDSpine2Selected, B});
            lengths[l]   = P.alloc(DType::I32, {B});
        }
        // With a side stream the selection runs there beside the entry (its scratch held until the first layer).
        const std::size_t sbytes = ops::detail::qsa_select_scratch_bytes(geometry, B, dim(max_context));
        const DeviceSpan scratch = arena.alloc_bytes(std::max<std::size_t>(sbytes, 1));
        if constexpr (run) {
            const cudaStream_t t = side != nullptr ? side->stream : s;
            if (side != nullptr) {
                CUDA_CHECK(cudaEventRecord(side->events[0], s));
                CUDA_CHECK(cudaStreamWaitEvent(t, side->events[0], 0));
            }
            for (std::int32_t l = 0; l < 5; ++l) {
                (*select)(l, index_q, previous, scratch.data, sbytes, selected, counts, positions[l], lengths[l], t);
            }
            if (side != nullptr) { CUDA_CHECK(cudaEventRecord(side->events[3], t)); }
        }
    }

    // 2. The entry: the fused hidden state, the block's first rows and the five layers' contexts.
    Tensor ctx_delta = P.alloc(DType::BF16, {H, B, 5});
    Tensor h         = P.alloc(DType::BF16, {H, R, B});
    Tensor hn        = P.alloc(DType::BF16, {H, R, B});
    {
        auto scope        = arena.scope();
        Tensor aux_cat    = P.alloc(DType::BF16, {5 * H, B});
        Tensor aux_pre    = P.alloc(DType::BF16, {512, B});
        Tensor aux_lat    = P.alloc(DType::BF16, {512, B});
        Tensor up         = P.alloc(DType::BF16, {H, B});
        Tensor h_fused    = P.alloc(DType::BF16, {H, B});
        Tensor in_m       = P.alloc(DType::BF16, {2 * H, B});
        Tensor in_s       = P.alloc(DType::BF16, {2 * H, B});
        Tensor mtp_delta  = P.alloc(DType::BF16, {H, B});
        Tensor si         = P.alloc(DType::BF16, {6 * 512, B});
        Tensor si_lat     = P.alloc(DType::BF16, {512, B, 6});
        Tensor tail_delta = P.alloc(DType::BF16, {H, B, 6});
        Tensor base_ctx   = P.alloc(DType::BF16, {H, B});
        Tensor ctx        = P.alloc(DType::BF16, {H, B, 5});
        if constexpr (run) {
            std::array<ops::DSpine2NormSegment, 5> aux{};
            for (std::int32_t t = 0; t < 5; ++t) {
                aux[t] = {static_cast<std::byte*>(taps6.data) + static_cast<std::size_t>(t) * H * 2, 6LL * H,
                          p->aux_norm[t].data, H};
            }
            ops::dspine2_norm_concat(aux.data(), 5, B, eps, aux_cat, s);
        }
        L_silu(aux_cat, &p->aux_down, 512, aux_pre, aux_lat);
        L_add(aux_lat, &p->aux_up, H, up, h_prev, h_fused);
        if constexpr (run) {
            // [e ; h] normed twice, the MTP's and the slots' inputs, in one launch.
            const ops::DSpine2NormSegment g[] = {{e.data, H, p->mtp_enorm.data, H}, {h_fused.data, H, p->mtp_hnorm.data, H},
                                                 {e.data, H, p->slot_enorm.data, H}, {h_fused.data, H, p->slot_hnorm.data, H}};
            auto* m  = static_cast<std::uint16_t*>(in_m.data);
            auto* sl = static_cast<std::uint16_t*>(in_s.data);
            const ops::DSpine2NormOutput o[] = {{m, 2LL * H}, {m + H, 2LL * H}, {sl, 2LL * H}, {sl + H, 2LL * H}};
            ops::dspine2_norms(g, o, 4, B, eps, s);
        }
        L(in_m, &p->mtp_eh, H, mtp_delta);
        L_silu(in_s, &p->slot_down, 6 * 512, si, si_lat, 6);
        for (std::int32_t g = 0; g < 6; ++g) {
            Tensor lat = si_lat.slice(2, g, 1).view({512, B});
            Tensor out = tail_delta.slice(2, g, 1).view({H, B});
            L(lat, &p->slot_up[g], H, out);
        }
        L(taps6, &p->context_proj, H, base_ctx);
        if constexpr (run) { ops::dspine2_context(taps6, base_ctx, p->fusion, p->context_norm, eps, ctx, s); }
        for (std::int32_t i = 0; i < 5; ++i) {
            Tensor in  = ctx.slice(2, i, 1).view({H, B});
            Tensor out = ctx_delta.slice(2, i, 1).view({H, B});
            L(in, &p->layers[i].ctx_inject, H, out);
        }
        if constexpr (run) {
            const Tensor ctx0 = ctx_delta.slice(2, 0, 1).view({H, B});
            Tensor hf = h.view({H, N}), hnf = hn.view({H, N});
            ops::dspine2_init_block(e, mtp_delta, tail_delta, p->slot_embed, ctx0, p->layers[0].input_norm, eps, h, hn, s);
            (void)hf, (void)hnf;
        }
    }

    // 3. The five layers and the bridge's four hops (the first reads the selection).
    if constexpr (run) {
        if (side != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(s, side->events[3], 0)); }
    }
    Tensor hf      = h.view({H, N});
    Tensor hnf     = hn.view({H, N});
    Tensor steer   = P.alloc(DType::BF16, {H, N});
    Tensor u       = P.alloc(DType::FP32, {512, N});
    Tensor e_in    = P.alloc(DType::BF16, {H, R, B});
    bool steered   = false;
    for (std::int32_t li = 0; li < 5; ++li) {
        const DSpine2LayerOperands* lp = &p->layers[li];
        const bool gdn = li >= 2, wy = li >= 3;
        const std::int32_t cols = gdn ? N + 3 * B : N; // the block's columns, then the GDN boundary's
        auto scope = arena.scope();
        Tensor ak      = P.alloc(DType::BF16, {512, N});
        Tensor hc      = P.alloc(DType::BF16, {H, cols}); // the convolved state (hkv's base), then the boundary
        Tensor hq      = steered ? P.alloc(DType::BF16, {H, cols}) : hc;
        Tensor hkv     = steered ? P.alloc(DType::BF16, {H, N}) : hc.slice(1, 0, N);
        L(hnf, &lp->attn_kernel, 512, ak);
        if constexpr (run) {
            Tensor hc_block = hc.slice(1, 0, N), hq_block = hq.slice(1, 0, N);
            ops::dspine2_conv_prepare(hnf, ak, lp->attn_base, steered ? &steer : nullptr, hc_block,
                                      steered ? &hq_block : nullptr, steered ? &hkv : nullptr, s);
            if (gdn) {
                // The boundary rows of target layer 34 (layers 2, 3) or 38 (layer 4), raw, after the block.
                const std::size_t plane = li == 4 ? 1 : 0, bytes = 3ULL * B * H * 2;
                const auto* from = static_cast<const std::byte*>(boundary.data) + plane * bytes;
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(hc.data) + static_cast<std::size_t>(N) * H * 2, from,
                                           bytes, cudaMemcpyDeviceToDevice, s));
                if (steered) {
                    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(hq.data) + static_cast<std::size_t>(N) * H * 2,
                                               from, bytes, cudaMemcpyDeviceToDevice, s));
                }
            }
        }
        const std::int32_t qrows = gdn ? 16 * 512 + H : 16 * 512;
        Tensor qproj = P.alloc(DType::BF16, {qrows, cols});
        Tensor kvp   = P.alloc(DType::BF16, {1024, N});
        L(hq, &lp->query, qrows, qproj);
        L(hkv, &lp->key_value, 1024, kvp);
        // A GDN layer's reader (z, a, b, the CLSM latent; k and v over the boundary too) reads only the convolved state
        // and the query projection: with a side stream it runs there beside the QSA reader and the adapter, joining
        // before the CLSM gate. [kv 6144 (in-block); z 4096; a 32, b 32 (in-block); the CLSM latent 128; 64 padding
        // rows (in-block)].
        const std::int32_t prow = wy ? 10496 : 2 * H + 128, h_row = wy ? 3 * H + 2 * H + 64 : 2 * H;
        const std::int32_t gcols = wy ? cols : N;
        Tensor gproj, qc, kc, vc, go, gp;
        const bool gdn_forked = gdn && run && side != nullptr;
        if (gdn) {
            gproj = P.alloc(DType::BF16, {prow, gcols});
            qc    = P.alloc(DType::FP32, {H, N});
            kc    = wy ? P.alloc(DType::FP32, {H, N}) : Tensor{};
            vc    = wy ? P.alloc(DType::FP32, {2 * H, N}) : Tensor{};
            go    = P.alloc(DType::BF16, {2 * H, N});
            gp    = P.alloc(DType::BF16, {H, N});
        }
        const Tensor hcg = gdn ? hc.slice(1, 0, gcols) : Tensor{};
        // The reader's run (its linears' workspace from `wa`, on stream `t`).
        const auto gdn_reader = [&](cudaStream_t t, WorkspaceArena& wa) {
            ops::linear(hcg, lp->conv_input, gproj, ops::LinearPolicy::A16Only, wa, t);
            ops::dspine2_gdn_conv(qproj, 16 * 512, H, valid, lp->conv_q, true, qc, t);
            if (wy) {
                ops::dspine2_gdn_conv(gproj, 0, H, valid, lp->conv_kv.slice(1, 0, H), true, kc, t);
                ops::dspine2_gdn_conv(gproj, H, 2 * H, valid, lp->conv_kv.slice(1, H, 2 * H), false, vc, t);
            }
            const std::int32_t z_row = wy ? 3 * H : 0;
            (*gdn_read)(li == 4 ? 1 : 0, qc, wy ? &kc : nullptr, wy ? &vc : nullptr, gproj, z_row,
                        wy ? z_row + 2 * H : -1, wy ? z_row + 2 * H + 32 : -1, *lp, go, t);
            ops::linear(go, lp->gdn_output, gp, ops::LinearPolicy::A16Only, wa, t);
        };
        if (gdn) {
            const DeviceSpan gdn_span = arena.alloc_bytes(
                std::max<std::size_t>({linear_pad(prow, H, gcols), linear_pad(H, 2 * H, N), std::size_t{1}}));
            if constexpr (run) {
                if (gdn_forked) {
                    WorkspaceArena side_arena(gdn_span);
                    CUDA_CHECK(cudaEventRecord(side->events[0], s));
                    CUDA_CHECK(cudaStreamWaitEvent(side->stream, side->events[0], 0));
                    gdn_reader(side->stream, side_arena);
                    CUDA_CHECK(cudaEventRecord(side->events[3], side->stream));
                }
            }
        }
        Tensor q_out = P.alloc(DType::BF16, {256, 16, N});
        Tensor k_out = P.alloc(DType::BF16, {256, 2, N});
        Tensor heads = P.alloc(DType::BF16, {16 * 256, N});
        Tensor stats = P.alloc(DType::FP32, {32, N});
        {
            auto inner            = arena.scope();
            const DeviceSpan sc   = arena.alloc_bytes(std::max<std::size_t>(ops::dspine2_qsa_attention_scratch_bytes(B), 1));
            if constexpr (run) {
                const Tensor qblock = qproj.slice(1, 0, N);
                ops::dspine2_qsa_prepare(qblock, kvp, io->frontiers, lp->q_norm, lp->k_norm, lp->q_scale, eps, q_out,
                                         k_out, s);
                (*attend)(li, q_out, k_out, kvp, qblock, positions[li], lengths[li], sc.data, heads, stats);
            }
        }
        Tensor ao  = P.alloc(DType::BF16, {H, N});
        Tensor ad  = P.alloc(DType::BF16, {256, N});
        Tensor ads = P.alloc(DType::BF16, {256, N});
        Tensor adu = P.alloc(DType::BF16, {H, N});
        Tensor ao2 = P.alloc(DType::BF16, {H, N});
        L(heads, &lp->qsa_output, H, ao);
        L_silu(ao, &lp->adapt_down, 256, ad, ads);
        L_add(ads, &lp->adapt_up, H, adu, ao, ao2);
        if (gdn) {
            Tensor lat = P.alloc(DType::BF16, {128, N});
            Tensor dyn = P.alloc(DType::BF16, {H, N});
            if (!gdn_forked) {
                if constexpr (run) {
                    gdn_reader(s, arena);
                } else {
                    L(hcg, &lp->conv_input, prow, gproj);
                    L(go, &lp->gdn_output, H, gp);
                }
            }
            if constexpr (run) {
                if (gdn_forked) { CUDA_CHECK(cudaStreamWaitEvent(s, side->events[3], 0)); }
                ops::dspine2_clsm_latent(gproj, h_row, stats, lp->clsm_s_down, lp->clsm_s_bias, lat, s);
            }
            P.linear(lat, &lp->clsm_gate_up, H, dyn,
                     {.kind = Finish::Kind::Clsm, .a = &gp, .base_scale = &lp->clsm_base}, ao2,
                     [&] { ops::dspine2_clsm_apply(gp, dyn, lp->clsm_base, ao2, s); });
        }
        if constexpr (run) {
            ops::dspine2_conv_finish(ao2, ak, lp->attn_base, hf, &lp->post_norm, eps, &hnf, s);
        }
        // The MLP sublayer.
        {
            auto inner = arena.scope();
            Tensor mk  = P.alloc(DType::BF16, {512, N});
            Tensor hm  = P.alloc(DType::BF16, {H, N});
            Tensor gu  = P.alloc(DType::BF16, {2 * 6144, N});
            Tensor act = P.alloc(DType::BF16, {6144, N});
            Tensor mo  = P.alloc(DType::BF16, {H, N});
            L(hnf, &lp->mlp_kernel, 512, mk);
            if constexpr (run) { ops::dspine2_conv_prepare(hnf, mk, lp->mlp_base, nullptr, hm, nullptr, nullptr, s); }
            L_swiglu(hm, &lp->gate_up, 2 * 6144, gu, act);
            L(act, &lp->down, H, mo);
            if constexpr (run) {
                ops::dspine2_conv_finish(mo, mk, lp->mlp_base, hf, li == 4 ? &p->norm : nullptr, eps,
                                         li == 4 ? &hnf : nullptr, s);
            }
        }
        if (li == 4) { break; }
        // The bridge hop li -> li + 1.
        const DSpine2HopOperands* hp = &p->hops[li];
        Tensor hqn  = P.alloc(DType::BF16, {H, S6});
        Tensor gd   = P.alloc(DType::BF16, {768, S6});
        Tensor va   = P.alloc(DType::BF16, {384, S6});
        Tensor ru   = P.alloc(DType::BF16, {H, S6});
        Tensor hq6  = P.alloc(DType::BF16, {H, S6});
        Tensor core = P.alloc(DType::BF16, {8192, S6});
        Tensor rl   = P.alloc(DType::BF16, {1024, S6});
        Tensor ids  = P.alloc(DType::I32, {512, S6});
        Tensor dl   = P.alloc(DType::FP32, {512, S6});
        Tensor pc   = P.alloc(DType::BF16, {8192, S6});
        Tensor pd   = P.alloc(DType::BF16, {512, S6});
        Tensor ce   = P.alloc(DType::BF16, {H, S6});
        Tensor hn7    = P.alloc(DType::BF16, {H, N});
        Tensor hn_all = P.alloc(DType::BF16, {1536, N});
        // With a side stream two branches run there: the state norm and projection (they read h alone, which
        // bridge_write updates last) beside the senders' read, then the dynamic candidates' router, clusters and
        // logits beside the core head (in place for a head read through a gather). Their linears take the span below.
        const DeviceSpan side_span = arena.alloc_bytes(
            std::max<std::size_t>({linear_pad(1536, H, N), linear_pad(1024, H, S6), std::size_t{1}}));
        const bool forked  = run && side != nullptr;
        const bool dynamic = forked && !p->head_gather;
        if constexpr (run) {
            if (forked) {
                const cudaStream_t t = side->stream;
                WorkspaceArena side_arena(side_span);
                CUDA_CHECK(cudaEventRecord(side->events[0], s));
                CUDA_CHECK(cudaStreamWaitEvent(t, side->events[0], 0));
                const ops::DSpine2NormSegment g[] = {{h.data, H, hp->state_norm.data, H}};
                const ops::DSpine2NormOutput o[]  = {{hn7.data, H}};
                ops::dspine2_norms(g, o, 1, N, eps, t);
                ops::linear(hn7, hp->state_proj, hn_all, ops::LinearPolicy::A16Only, side_arena, t);
                CUDA_CHECK(cudaEventRecord(side->events[3], t));
            }
        }
        if (!forked) {
            if constexpr (run) {
                const ops::DSpine2NormSegment g[] = {{h.data, H, hp->state_norm.data, H}};
                const ops::DSpine2NormOutput o[]  = {{hn7.data, H}};
                ops::dspine2_norms(g, o, 1, N, eps, s);
            }
            L(hn7, &hp->state_proj, 1536, hn_all);
        }
        if constexpr (run) { ops::dspine2_norm_senders(hf, hp->read_norm, eps, hqn, s); }
        L_swiglu(hqn, &hp->read_gate_down, 768, gd, va);
        L_add(va, &hp->read_up, H, ru, hqn, hq6);
        if constexpr (run) {
            if (dynamic) {
                const cudaStream_t t = side->stream;
                WorkspaceArena side_arena(side_span);
                CUDA_CHECK(cudaEventRecord(side->events[1], s));
                CUDA_CHECK(cudaStreamWaitEvent(t, side->events[1], 0));
                ops::linear(hq6, hp->router, rl, ops::LinearPolicy::A16Only, side_arena, t);
                ops::dspine2_bridge_clusters(rl, p->cluster_ids, p->cluster_novel, ids, t);
                head_dots(side_arena, p, ids, 512, 512, S6, hq6, dl, 512, t);
                CUDA_CHECK(cudaEventRecord(side->events[2], t));
            }
        }
        L(hq6, &p->core_head, 8192, core);
        if (!dynamic) {
            L(hq6, &hp->router, 1024, rl);
            if constexpr (run) { ops::dspine2_bridge_clusters(rl, p->cluster_ids, p->cluster_novel, ids, s); }
            head_dots(arena, p, ids, 512, 512, S6, hq6, dl, 512, s);
        }
        if constexpr (run) {
            if (dynamic) { CUDA_CHECK(cudaStreamWaitEvent(s, side->events[2], 0)); }
            ops::dspine2_bridge_softmax(core, dl, p->raw_inv_temp, li, pc, pd, s);
        }
        L(pc, &p->core_embed, H, ce);
        {
            auto inner          = arena.scope();
            const DeviceSpan sc = arena.alloc_bytes(std::max<std::size_t>(ops::dspine2_bridge_embed_scratch_bytes(B), 1));
            if constexpr (run) { ops::dspine2_bridge_embed(e, ce, pd, ids, p->embed_rows, sc.data, e_in, s); }
        }
        Tensor en     = P.alloc(DType::BF16, {H, N});
        Tensor en_all = P.alloc(DType::BF16, {2560, N});
        Tensor u_mod  = P.alloc(DType::BF16, {512, N});
        Tensor st_in  = P.alloc(DType::BF16, {1024, N});
        Tensor wproj  = P.alloc(DType::BF16, {H, N});
        if constexpr (run) {
            const ops::DSpine2NormSegment g[] = {{e_in.data, H, hp->emb_norm.data, H}};
            const ops::DSpine2NormOutput o[]  = {{en.data, H}};
            ops::dspine2_norms(g, o, 1, N, eps, s);
        }
        L(en, &hp->emb_proj, 2560, en_all);
        if constexpr (run) {
            if (forked) { CUDA_CHECK(cudaStreamWaitEvent(s, side->events[3], 0)); }
            ops::dspine2_spine(en_all, hn_all, p->gate_biases, p->rec_gate_biases, li, u, u_mod, st_in, s);
        }
        L(u_mod, &hp->write, H, wproj);
        if constexpr (run) {
            const Tensor ctx = ctx_delta.slice(2, li + 1, 1).view({H, B});
            ops::dspine2_bridge_write(wproj, p->write_scales, li, ctx, H, p->layers[li + 1].input_norm, eps, hf, hnf, s);
        }
        L(st_in, &hp->steer_out, H, steer);
        steered = true;
    }

    // 4. Pass 1: the full head's K best candidates of every row. A screened head lists at least K rows a column and
    // rescores those alone (the K best of their exact logits); otherwise the K best of every row's logit.
    // The listed form's tensors and workspace stay allocated through the tail: with a side stream it runs there beside
    // the tail's first step up to its candidates' dots. (A plan holds them beside the other form's.)
    Tensor cand          = P.alloc(DType::I32, {K, N});
    const bool listed    = head_listed != nullptr;
    const bool pass_fork = run && listed && side != nullptr;
    if (listed || !run) {
        Tensor rows   = P.alloc(DType::I32, {kPassOnePolicy.rescored, N});
        Tensor lg     = P.alloc(DType::FP32, {kPassOnePolicy.rescored, N});
        Tensor counts = P.alloc(DType::I32, {N});
        const DeviceSpan head_span =
            arena.alloc_bytes(ops::screened_head_workspace_bytes(vocab, ops::kScreenedHeadMaxColumns, kPassOnePolicy));
        if constexpr (run) {
            if (listed) {
                WorkspaceArena head_arena(head_span);
                const cudaStream_t t = pass_fork ? side->stream : s;
                if (pass_fork) {
                    CUDA_CHECK(cudaEventRecord(side->events[0], s));
                    CUDA_CHECK(cudaStreamWaitEvent(t, side->events[0], 0));
                }
                (*head_listed)(hnf, K, rows, lg, counts, head_arena, t);
                ops::dspine2_topk_listed(rows, lg, counts, K, cand, t);
                if (pass_fork) { CUDA_CHECK(cudaEventRecord(side->events[3], t)); }
            }
        }
    }
    if (!listed) {
        auto scope    = arena.scope();
        Tensor logits = P.alloc(DType::FP32, {vocab, N});
        if constexpr (run) {
            (*head_logits)(hnf, logits);
        } else {
            auto inner = arena.scope();
            (void)arena.alloc_bytes(ops::screened_head_workspace_bytes(vocab, ops::kScreenedHeadMaxColumns, kPassOnePolicy));
        }
        const std::size_t bytes = ops::dspine2_topk_scratch_bytes(valid_rows, N, K);
        const DeviceSpan sc     = arena.alloc_bytes(std::max<std::size_t>(bytes, 1));
        if constexpr (run) {
            ops::dspine2_topk(logits, valid_rows, K, sc.data, cand, s);
            self->remap_candidates(cand, s);
        }
    }

    // 5. The causal tail corrector, one step a draft: each step reads the token drafted by the step before.
    Tensor current = P.alloc(DType::I32, {B});
    Tensor cache   = P.alloc(DType::FP32, {2, H, R, B});
    Tensor et      = P.alloc(DType::BF16, {H, B});
    Tensor wt      = P.alloc(DType::BF16, {H, B});
    Tensor innov   = P.alloc(DType::BF16, {2560, B});
    Tensor gu_in   = P.alloc(DType::BF16, {3 * H, B});
    Tensor idn     = P.alloc(DType::BF16, {384, B});
    Tensor ids_    = P.alloc(DType::BF16, {384, B});
    Tensor delta   = P.alloc(DType::BF16, {H, B});
    Tensor m       = P.alloc(DType::BF16, {H, B});
    Tensor gu      = P.alloc(DType::BF16, {2 * H, B});
    Tensor act     = P.alloc(DType::BF16, {H, B});
    Tensor dn      = P.alloc(DType::BF16, {H, B});
    Tensor m2      = P.alloc(DType::BF16, {H, B});
    Tensor mn      = P.alloc(DType::BF16, {H, B});
    Tensor qkv     = P.alloc(DType::BF16, {3 * H, B});
    Tensor tao     = P.alloc(DType::BF16, {H, B});
    Tensor pfx     = P.alloc(DType::BF16, {H, B});
    Tensor x       = P.alloc(DType::BF16, {H, B});
    Tensor scores  = P.alloc(DType::FP32, {K, B});
    if constexpr (run) {
        CUDA_CHECK(cudaMemcpyAsync(current.data, io->anchors.data, 4ULL * B, cudaMemcpyDeviceToDevice, s));
    }
    // The step's token rows: the embedding's and the head's read in place by tail_input (a GGUF table's gathered first).
    ops::DSpine2TailRows tail_rows;
    if constexpr (run) {
        const auto lane_rows = [&](const Tensor& t) {
            ops::DSpine2TableRows r;
            r.values = t.data, r.rows = B, r.row_pad = H;
            return r;
        };
        tail_rows.embed_by_lane = p->token_rows.values == nullptr;
        tail_rows.head_by_lane  = p->head_gather.has_value();
        tail_rows.embed         = tail_rows.embed_by_lane ? lane_rows(et) : p->token_rows;
        tail_rows.head          = tail_rows.head_by_lane ? lane_rows(wt) : p->head_rows;
    }
    // The step keeps what it reads by value: the block's tensors stay in the arena, this call's locals do not.
    const auto embed_row = run ? *embed : std::function<void(const Tensor&, Tensor&)>{};
    const ProposeIo tail_io        = run ? *io : ProposeIo{};
    const cudaEvent_t listed_ready = pass_fork ? side->events[3] : nullptr;
    return [=, &arena](std::int32_t step) mutable {
        Proposal<A> T{arena, p, s, eps};
        if constexpr (run) {
            if (tail_rows.embed_by_lane) { embed_row(current, et); }
            if (tail_rows.head_by_lane) { dspine2_gather_head(*p, current, wt, s); }
            ops::dspine2_tail_input(tail_rows, current, e_in.view({H, N}), u, step, p->innov_norm, p->spine_norm,
                                    p->tail_embed_norm, p->tail_lm_norm, eps, innov, gu_in, s);
        }
        T.linear(innov, &p->innov_down, 384, idn, {.kind = Finish::Kind::Silu}, ids_,
                 [&] { ops::dspine2_silu_regroup(idn, 1, ids_, s); });
        T.linear(ids_, &p->innov_up, H, delta);
        if constexpr (run) { ops::dspine2_add_norm(hnf, step, delta, p->tail_h_norm, eps, m, gu_in, 3LL * H, s); }
        T.linear(gu_in, &p->tail_gate_up, 2 * H, gu, {.kind = Finish::Kind::SwiGlu}, act,
                 [&] { ops::dspine2_silu_mul_halves(gu, act, s); });
        T.linear(act, &p->tail_down, H, dn);
        if constexpr (run) { ops::dspine2_add_norm(m, -1, dn, p->tail_pfx_norm, eps, m2, mn, H, s); }
        T.linear(mn, &p->tail_qkv, 3 * H, qkv);
        if constexpr (run) { ops::dspine2_tail_attention(qkv, step, cache, tao, s); }
        T.linear(tao, &p->tail_output, H, pfx, {.kind = Finish::Kind::Add, .a = &m2}, x,
                 [&] { ops::dspine2_add(m2, pfx, x, s); });
        if constexpr (run) {
            if (step == 0 && listed_ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(s, listed_ready, 0)); }
        }
        {
            const Tensor step_ids = run ? Tensor(static_cast<std::int32_t*>(cand.data) + static_cast<std::size_t>(step) * K,
                                                 DType::I32, {K, B})
                                        : Tensor{};
            head_dots(arena, p, step_ids, K, static_cast<std::int64_t>(R) * K, B, x, scores, K, s);
        }
        if constexpr (run) {
            Tensor drafts = tail_io.drafts, candidates = tail_io.candidates, q = tail_io.q;
            Tensor confidence = tail_io.confidence, lattice = tail_io.lattice;
            ops::dspine2_pick(scores, cand, step, drafts_out, tail_io.configs, tail_io.frontiers, drafts, candidates, q,
                              confidence.data != nullptr ? &confidence : nullptr, current, s,
                              lattice.data != nullptr ? &lattice : nullptr);
        }
    };
}

void DSpine2::propose(const DFlash2ProposalCall& call) {
    propose_block(call);
    for (std::int32_t step = 0; step < call.width - 1; ++step) { propose_tail(step); }
}

void DSpine2::propose_block(const DFlash2ProposalCall& call) {
    const cudaStream_t s = device_.stream;
    const std::int32_t B = call.batch, drafts_out = call.width - 1;
    if (B < 1 || B > static_cast<std::int32_t>(kMaximumConcurrency) || drafts_out < 1 || drafts_out > R ||
        call.configs == nullptr) {
        throw std::invalid_argument("Qwen4 DSpine2: proposal geometry is invalid");
    }
    const nvtx::ScopedRange range(nvtx::Name::DFlashProposal, nvtx::Category::DFlash, static_cast<std::uint64_t>(B * R));
    const TextConfig& c = parameters_.model.config().text;
    const ops::QsaGeometry geometry = qsa_geometry(c);
    work_.reset();
    const ProposeIo io{.anchors    = call.anchors,
                       .frontiers  = call.frontiers,
                       .slots      = call.slots,
                       .configs    = call.configs,
                       .drafts     = call.drafts,
                       .candidates = call.candidates,
                       .q          = call.proposal_q,
                       .confidence = call.confidence,
                       .lattice    = call.lattice_scores};
    const std::function<void(Tensor&, Tensor&, Tensor&, Tensor&, Tensor&)> gather =
        [&](Tensor& taps6, Tensor& boundary, Tensor& valid, Tensor& index_q, Tensor& previous) {
            ops::dspine2_gather_context(ring_, call.frontiers, call.slots, taps6, boundary, valid, index_q, previous, s);
        };
    // Kept by the tail's steps past this call: no reference to its locals.
    const std::function<void(const Tensor&, Tensor&)> embed = [this, s](const Tensor& ids, Tensor& out) {
        embed_tokens(ids, parameters_.token_embedding, out, s, error_);
    };
    const std::function<void(std::int32_t, const Tensor&, const Tensor&, void*, std::size_t, Tensor&, Tensor&, Tensor&,
                             Tensor&, cudaStream_t)>
        select = [&](std::int32_t l, const Tensor& index_q, const Tensor& previous, void* scratch, std::size_t bytes,
                     Tensor& selected, Tensor& counts, Tensor& positions, Tensor& lengths, cudaStream_t t) {
            // Layer l's index queries at a - 1 ([128, 4, B] in its slice), selected as the target selects there.
            const Tensor iq(static_cast<std::byte*>(index_q.data) + static_cast<std::size_t>(l) * 512 * B * 2,
                            DType::BF16, {128, 4, B});
            const ops::QsaBatch batch{.block_tables = block_tables_,
                                      .table_rows   = call.slots,
                                      .positions    = previous,
                                      .batch        = B,
                                      .width        = 1};
            ops::detail::qsa_select(iq, pooled_[static_cast<std::size_t>(l)].pooled_pages, batch, geometry,
                                    dim(max_context_), scratch, bytes,
                                    {.selected = static_cast<std::int32_t*>(selected.data),
                                     .counts   = static_cast<std::int32_t*>(counts.data)},
                                    t);
            ops::dspine2_qsa_positions(selected, counts, call.frontiers, positions, lengths, t);
        };
    const std::function<void(std::int32_t, const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                             const Tensor&, void*, Tensor&, Tensor&)>
        attend = [&](std::int32_t l, const Tensor& q, const Tensor& block_k, const Tensor& key_value,
                     const Tensor& query, const Tensor& positions, const Tensor& lengths, void* scratch, Tensor& ao,
                     Tensor& stats) {
            ops::DSpine2TargetKV target = qsa_[static_cast<std::size_t>(l)];
            target.table_rows           = call.slots;
            ops::dspine2_qsa_attention(q, block_k, key_value, query, target, positions, lengths,
                                       p_.layers[static_cast<std::size_t>(l)].sink, scratch, ao, stats, s);
        };
    const std::function<void(std::int32_t, const Tensor&, const Tensor*, const Tensor*, const Tensor&, std::int32_t,
                             std::int32_t, std::int32_t, const DSpine2LayerOperands&, Tensor&, cudaStream_t)>
        gdn_read = [&](std::int32_t g, const Tensor& q, const Tensor* k, const Tensor* v, const Tensor& gates,
                       std::int32_t z_row, std::int32_t a_row, std::int32_t b_row, const DSpine2LayerOperands& lp,
                       Tensor& out, cudaStream_t t) {
            ops::DSpine2TargetState state = states_[static_cast<std::size_t>(g)];
            state.slots                   = call.slots;
            ops::dspine2_gdn_read(q, k, v, gates, z_row, a_row, b_row, lp.wy ? &lp.a_log : nullptr,
                                  lp.wy ? &lp.dt_bias : nullptr, state, lp.gdn_norm, out, t);
        };
    const std::function<void(const Tensor&, Tensor&)> head = [&](const Tensor& hidden, Tensor& logits) {
        pass_one(hidden, logits);
    };
    const std::function<void(const Tensor&, std::int32_t, Tensor&, Tensor&, Tensor&, WorkspaceArena&, cudaStream_t)> listed =
        [&](const Tensor& hidden, std::int32_t ranks, Tensor& rows, Tensor& logits, Tensor& counts, WorkspaceArena& wa,
            cudaStream_t t) { pass_one_listed(hidden, ranks, rows, logits, counts, wa, t); };
    const bool shortlist = parameters_.draft_head.token_ids.data != nullptr;
    const bool screened  = shortlist ? parameters_.draft_head.screen.has_value() : parameters_.output_head_screen.has_value();
    // Pass 1 over the proposal head's rows (--lm-head-draft) or the text head's public tokens.
    const std::int32_t rows  = head_rows();
    const std::int32_t valid = shortlist ? rows : dim(parameters_.model.resources().public_token_count);
    tail_ = propose_steps(work_, &p_, this, &io, B, drafts_out, dim(config_.candidates), rows, valid, max_context_,
                          geometry, config_.rms_norm_eps, s, &gather, &embed, &select, &attend, &gdn_read, &head,
                          screened ? &listed : nullptr, side_.stream != nullptr ? &side_ : nullptr);
}

std::size_t DSpine2::workspace_bytes(const TextConfig& text, std::int32_t max_batch, std::uint32_t max_context,
                                     std::uint32_t candidates) {
    std::size_t most = 0;
    const ops::QsaGeometry geometry = qsa_geometry(text);
    // Operands the plan names but never reads (it allocates alone).
    DSpine2Operands shapes;
    shapes.layers.resize(5);
    shapes.hops.resize(4);
    shapes.head_gather = Weight{}; // a gathered head's row copies (the most a head's reads take)
    for (std::int32_t B = 1; B <= max_batch; ++B) {
        WorkspaceLayoutBuilder builder;
        const auto tail = propose_steps(builder, &shapes, nullptr, nullptr, B, R, dim(candidates), dim(text.vocab_size),
                                        dim(text.vocab_size), max_context, geometry, 1e-6F, nullptr, nullptr, nullptr,
                                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        for (std::int32_t step = 0; step < R; ++step) { tail(step); }
        most = std::max(most, builder.peak_bytes());
    }
    return most;
}

} // namespace infernix::models::qwen4::execution
