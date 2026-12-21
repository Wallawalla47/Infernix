#include "models/mistral5/execution/mtp.h"
#include "models/mistral5/execution/trunk.h"

#include "core/layout.h"
#include "infernix/ops/kv_cache_append.h"
#include "infernix/ops/resident_moe.h"
#include "infernix/ops/rows.h"
#include "infernix/ops/wide_residual.h"

#include <algorithm>
#include <stdexcept>
#include <type_traits>

namespace infernix::models::mistral5 {
namespace {

// A draft step, or a short history, in decode's order. A prompt's history
// takes the wide tiles: its bits reach only drafts, which the target checks.
constexpr auto policy = ops::LinearPolicy::A16ColumnInvariant;
constexpr int kShortHistory = 48;

void project(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& work, cudaStream_t stream) {
    auto scope = work.scope();
    ops::linear(x, w, out, x.ne[1] > kShortHistory ? ops::LinearPolicy::A16Only : policy, work, stream);
}

} // namespace

void mtp_stem(const MtpOperands& p, const Tensor& embedding, const Tensor& hidden,
              Tensor& residual, Tensor& normalized, WorkspaceArena& work, cudaStream_t stream) {
    auto scope = work.scope();
    auto pair = work.alloc(DType::BF16, {6144, embedding.ne[1]});
    ops::mtp_normalize(embedding, p.embedding_norm, &hidden, &p.hidden_norm, pair, stream);
    project(pair, p.stem, residual, work, stream);
    ops::mtp_normalize(residual, p.attention_norm, nullptr, nullptr, normalized, stream);
}

std::size_t mtp_history_workspace_bytes(const MtpOperands& p, int n) {
    WorkspaceLayoutBuilder b;
    const auto scratch = [&](const Weight& w) {
        const auto narrow = ops::linear_workspace_capacity_bytes(w.qtype, w.n, w.k, policy, 1, std::min(n, kShortHistory));
        const auto wide = n > kShortHistory ? ops::linear_workspace_capacity_bytes(
                                                  w.qtype, w.n, w.k, ops::LinearPolicy::A16Only, 1, n) : 0;
        if (const auto bytes = std::max(narrow, wide)) { (void)b.alloc_bytes(bytes); }
    };
    (void)b.alloc(DType::BF16, {3072, n});
    {
        auto stem = b.scope();
        (void)b.alloc(DType::BF16, {3072, n});
        (void)b.alloc(DType::BF16, {6144, n});
        scratch(p.stem);
    }
    {
        auto index = b.scope();
        (void)b.alloc(DType::BF16, {128, n});
        scratch(p.index_key);
    }
    (void)b.alloc(DType::BF16, {256, n});
    (void)b.alloc(DType::BF16, {256, n});
    (void)b.alloc(DType::BF16, {512, n});
    scratch(p.kv);
    return b.peak_bytes();
}

void mtp_history(const MtpOperands& p, const Tensor& embedding, const Tensor& hidden,
                 SparseMqaCache& cache, const SparseMqaCall& call, WorkspaceArena& work, cudaStream_t stream) {
    const int n = embedding.ne[1];
    const auto& batch = call.batch;
    const auto& kv = cache.layer.kv;
    if (batch.width < 1 || batch.batch < 1 || std::int64_t(batch.width) * batch.batch != n ||
        cache.blocked.data || kv.storage != KvCacheStorage::BFloat16) {
        throw std::invalid_argument("MTP history requires complete BF16 cache rows");
    }
    auto frame = work.scope();
    auto x = work.alloc(DType::BF16, {3072, n});
    {
        auto stem = work.scope();
        auto residual = work.alloc(DType::BF16, {3072, n});
        mtp_stem(p, embedding, hidden, residual, x, work, stream);
    }
    {
        auto index = work.scope();
        auto key = work.alloc(DType::BF16, {128, n});
        project(x, p.index_key, key, work, stream);
        ops::qsa_index_key_fp8(key, &p.attention.key_norm, call.index_slots, cache.index_codes,
                               cache.index_scales, stream);
    }
    auto k = work.alloc(DType::BF16, {256, n});
    auto v = work.alloc(DType::BF16, {256, n});
    auto packed = work.alloc(DType::BF16, {512, n});
    project(x, p.kv, packed, work, stream);
    Tensor* parts[] = {&k, &v};
    ops::split_rows(packed, parts, stream);
    PagedKVBatchLayerView target{.k_pages = kv.k_pages, .v_pages = kv.v_pages, .block_tables = batch.block_tables,
                                 .head_dim = 256, .num_kv_heads = 1, .storage = kv.storage};
    ops::kv_cache_append_batch(k.view({256, 1, batch.width, batch.batch}), v.view({256, 1, batch.width, batch.batch}),
                               batch.positions.view({batch.width, batch.batch}), batch.table_rows, target, stream);
}

namespace {

// The routed experts of `shortcut`, in scratch of their own.
template <class Arena>
void routed_experts(const DraftBlock& p, int n, const Tensor& shortcut, const std::uint16_t* relu2, Tensor& routed,
                    Arena& work, cudaStream_t stream) {
    constexpr bool run = std::is_same_v<Arena, WorkspaceArena>;
    auto frame = work.scope();
    ops::MoeRouting routing{work.alloc(DType::I32, {10, n}), work.alloc(DType::FP32, {10, n}),
                            work.alloc(DType::FP32, {n}), {}};
    auto results = work.alloc(DType::BF16, {768, 10 * n});
    {
        auto experts = work.scope();
        auto x = work.alloc(DType::BF16, {768, n});
        if constexpr (run) {
            latent_route(p.latent, shortcut, routing, x, work, stream);
        } else {
            auto route = work.scope();
            (void)work.alloc_bytes(latent_workspace_bytes(p.latent, n));
        }
        auto h = work.alloc(DType::BF16, {4096, 10 * n});
        if constexpr (run) {
            if (const auto* rows = std::get_if<DraftRows>(&p.experts)) {
                ops::resident_latent_experts(x, routing.ids, rows->up, rows->down, relu2, h, results, stream);
            } else {
                ops::resident_latent_experts(x, routing.ids, std::get<ExpertBankPlanes>(p.experts),
                                             relu2, h, results, stream);
            }
        }
    }
    if constexpr (run) { latent_output(p.latent, results, routing, routed, work, stream); }
    else { (void)work.alloc_bytes(latent_workspace_bytes(p.latent, n)); }
}

template <class Arena>
void draft(const DraftBlock& p, int n, int context, const Tensor& embedding, const Tensor& hidden,
           SparseMqaCache& cache, const SparseMqaCall& call, const std::uint16_t* relu2,
           Tensor& output, Arena& work, cudaStream_t stream, const ExpertStream* beside) {
    constexpr bool run = std::is_same_v<Arena, WorkspaceArena>;
    if (n < 1 || n > (2147483647 - 65535) / 10) { throw std::invalid_argument("MTP draft columns"); }
    auto frame = work.scope();
    auto residual = work.alloc(DType::BF16, {3072, n});
    auto shortcut = work.alloc(DType::BF16, {3072, n});
    auto ffn_input = work.alloc(DType::BF16, {3072, n});
    auto shared = work.alloc(DType::BF16, {3072, n});
    auto routed = work.alloc(DType::BF16, {3072, n});
    WorkspaceLayoutBuilder branch;
    routed_experts(p, n, {}, nullptr, routed, branch, nullptr);
    const auto side = work.alloc_bytes(branch.peak_bytes());
    if constexpr (run) {
        mtp_stem(p.stem, embedding, hidden, residual, ffn_input, work, stream);
        ops::mtp_normalize(residual, p.shortcut_norm, nullptr, nullptr, shortcut, stream);
        if (beside) {
            beside->ready.record(stream);
            beside->ready.wait(beside->stream);
        }
        WorkspaceArena own(side);
        routed_experts(p, n, shortcut, relu2, routed, own, beside ? beside->stream : stream);
        if (beside) { beside->done.record(beside->stream); }
        sparse_mqa(p.stem.attention, ffn_input, cache, call, shared, work, stream);
        ops::mtp_add_normalize(shared, nullptr, residual, p.ffn_norm, ffn_input, stream);
        ffn(p.shared, ffn_input, shared, work, stream);
        if (beside) { beside->done.wait(stream); }
        ops::mtp_add_normalize(shared, &routed, residual, p.final_norm, output, stream);
    } else {
        {
            auto stem = work.scope();
            (void)work.alloc(DType::BF16, {6144, n});
            const auto& w = p.stem.stem;
            const auto bytes = ops::linear_workspace_capacity_bytes(w.qtype, w.n, w.k, policy, 1, n);
            if (bytes) { (void)work.alloc_bytes(bytes); }
        }
        {
            auto attention = work.scope();
            (void)work.alloc_bytes(sparse_mqa_workspace_bytes(p.stem.attention, n, context, KvCacheStorage::BFloat16));
        }
        auto own = work.scope();
        (void)work.alloc_bytes(ffn_workspace_bytes(p.shared, n));
    }
}

} // namespace

std::size_t draft_workspace_bytes(const DraftBlock& p, int max_columns, int max_context) {
    WorkspaceLayoutBuilder plan;
    SparseMqaCache cache;
    Tensor out;
    draft(p, max_columns, max_context, {}, {}, cache, {}, nullptr, out, plan, nullptr, nullptr);
    return plan.peak_bytes();
}

void draft_forward(const DraftBlock& p, const Tensor& embedding, const Tensor& hidden,
                   SparseMqaCache& cache, const SparseMqaCall& call, const std::uint16_t* relu2,
                   Tensor& output, WorkspaceArena& work, cudaStream_t stream, const ExpertStream* beside) {
    if (!relu2 || cache.blocked.data || cache.layer.kv.storage != KvCacheStorage::BFloat16) {
        throw std::invalid_argument("MTP requires BF16 cache and routed activation table");
    }
    draft(p, embedding.ne[1], call.max_context, embedding, hidden, cache, call, relu2, output, work, stream, beside);
}

} // namespace infernix::models::mistral5
