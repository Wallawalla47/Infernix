#include "models/mistral5/execution/sparse_mqa.h"

#include "core/layout.h"
#include "core/paged_kv_storage.h"
#include "infernix/ops/kv_cache_append.h"
#include "infernix/ops/layer_norm.h"
#include "infernix/ops/qsa_index_select_fp8.h"
#include "infernix/ops/qsa_mqa_fp8_cache.h"
#include "infernix/ops/rows.h"

#include <algorithm>
#include <stdexcept>
#include <type_traits>

namespace infernix::models::mistral5 {
namespace {

void require_matrix(const Weight& w, int rows, int inner) {
    if (w.n != rows || w.k != inner) { throw std::invalid_argument("Mistral 5 sparse projection shape"); }
}

// Planning and execution follow identical lifetimes. Selection temporaries
// die before the large QKV projection, and attention scratch dies before Wo.
template <class Arena>
void mixer(const SparseMqaOperands& p, int n, int context, KvCacheStorage storage, Arena& work,
           const Tensor& x, SparseMqaCache& cache, const SparseMqaCall& call, Tensor& out, cudaStream_t stream) {
    constexpr bool run = std::is_same_v<Arena, WorkspaceArena>;
    require_matrix(p.qkv, 4608, 3072);
    require_matrix(p.output, 3072, 4096);
    require_matrix(p.index_query, 512, 3072);
    const bool separate = p.index_weights.n != 0;
    require_matrix(p.index_key, separate ? 128 : 132, 3072);
    if (separate) { require_matrix(p.index_weights, 4, 3072); }
    const auto project = [&](const Tensor& input, const Weight& w, Tensor& result) {
        auto scope = work.scope();
        if constexpr (run) {
            ops::linear(input, w, result, p.policy, work, stream);
        } else {
            const auto bytes = ops::linear_workspace_capacity_bytes(w.qtype, w.n, w.k, p.policy, 1, n);
            if (bytes) { (void)work.alloc_bytes(bytes); }
        }
    };
    auto frame = work.scope();
    Tensor attended = work.alloc(DType::BF16, {4096, n});
    {
        auto inner = work.scope();
        Tensor ids = work.alloc(DType::I32, {2048, n}), counts = work.alloc(DType::I32, {n});
        {
            auto index = work.scope();
            Tensor codes = work.alloc(DType::FP8_E4M3FN, {128, 4, n});
            Tensor factors = work.alloc(DType::FP32, {4, n});
            {
                auto projections = work.scope();
                Tensor query = work.alloc(DType::BF16, {512, n});
                {
                    auto norm = work.scope();
                    Tensor z = work.alloc(DType::BF16, {3072, n});
                    if constexpr (run) { ops::layer_norm(x, p.query_norm, p.query_bias, 1e-6F, z, stream); }
                    project(z, p.index_query, query);
                }
                Tensor packed = work.alloc(DType::BF16, {p.index_key.n, n});
                project(x, p.index_key, packed);
                Tensor weights;
                if (separate) {
                    weights = work.alloc(DType::BF16, {4, n});
                    project(x, p.index_weights, weights);
                }
                if constexpr (run) {
                    if (!separate) { weights = packed.slice(0, 128, 4); }
                    ops::qsa_index_query_fp8(query.view({128, 4, n}), &weights, codes, factors, stream);
                    ops::qsa_index_key_fp8(packed.slice(0, 0, 128), &p.key_norm, call.index_slots,
                                           cache.index_codes, cache.index_scales, stream);
                }
            }
            const auto bytes = ops::qsa_index_select_fp8_scratch_bytes(n, context);
            void* temp = bytes ? work.alloc_bytes(bytes).data : nullptr;
            if constexpr (run) {
                auto batch = call.batch;
                batch.block_tables = call.index_tables;
                ops::qsa_index_select_fp8(codes, factors, cache.index_codes, cache.index_scales, batch,
                                          context, temp, bytes, ids, counts, stream);
            }
        }
        Tensor q = work.alloc(DType::BF16, {4096, n});
        Tensor k = work.alloc(DType::BF16, {256, n}), v = work.alloc(DType::BF16, {256, n});
        {
            auto parent = work.scope();
            Tensor projected = work.alloc(DType::BF16, {4608, n});
            project(x, p.qkv, projected);
            if constexpr (run) {
                Tensor* parts[] = {&q, &k, &v};
                ops::split_rows(projected, parts, stream);
            }
        }
        const auto bytes = std::max(ops::qsa_mqa_workspace_bytes(n, storage), ops::qsa_mqa_fp8_workspace_bytes(n));
        const auto temp = work.alloc_bytes(bytes);
        if constexpr (run) {
            const auto& batch = call.batch;
            Tensor a = attended.view({256, 16, n});
            const Tensor query = q.view({256, 16, n});
            if (cache.blocked.data) {
                ops::qsa_mqa_fp8_write(k, v, call.blocked_slots, cache.blocked, cache.scale_floor, stream);
                ops::qsa_mqa_fp8_attention(query, ids, counts, cache.blocked, batch, temp.data, bytes, a, stream);
            } else {
                const auto& kv = cache.layer.kv;
                const bool vq = kv_storage_has_exact_window(storage);
                const ops::QsaAppend append{k.view({256, 1, batch.width, batch.batch}),
                                            v.view({256, 1, batch.width, batch.batch})};
                if (!vq) {
                    PagedKVBatchLayerView target{.k_pages = kv.k_pages, .v_pages = kv.v_pages,
                        .k_scale_pages = kv.k_scale_pages, .v_scale_pages = kv.v_scale_pages,
                        .block_tables = batch.block_tables, .head_dim = 256, .num_kv_heads = 1,
                        .storage = storage, .unpackable = kv.unpackable};
                    ops::kv_cache_append_batch(append.k, append.v, batch.positions.view({batch.width, batch.batch}),
                                               batch.table_rows, target, stream);
                }
                // The prompt MMA kernel rounds differently from the
                // fixed-split verification kernel. Preserve the latter's
                // reduction at every width on the column-invariant path.
                constexpr int tile = 16;
                if (p.policy == ops::LinearPolicy::A16ColumnInvariant && n > tile && batch.batch == 1) {
                    for (int first = 0; first < n; first += tile) {
                        auto part = batch;
                        part.width = std::min(tile, n - first);
                        part.positions = batch.positions.slice(0, first, part.width);
                        auto dst = a.slice(2, first, part.width);
                        const ops::QsaAppend rows{append.k.slice(2, first, part.width),
                                                  append.v.slice(2, first, part.width)};
                        ops::qsa_mqa_attention(query.slice(2, first, part.width), ids.slice(1, first, part.width),
                                               counts.slice(0, first, part.width), cache.layer, part,
                                               temp.data, bytes, dst, stream, vq ? &rows : nullptr);
                    }
                } else {
                    ops::qsa_mqa_attention(query, ids, counts, cache.layer, batch, temp.data, bytes, a, stream,
                                           vq ? &append : nullptr);
                }
            }
        }
    }
    project(attended, p.output, out);
}

} // namespace

std::size_t sparse_mqa_workspace_bytes(const SparseMqaOperands& p, int max_columns, int max_context,
                                       KvCacheStorage storage) {
    WorkspaceLayoutBuilder plan;
    SparseMqaCache cache;
    Tensor out;
    mixer(p, max_columns, max_context, storage, plan, {}, cache, {}, out, nullptr);
    return plan.peak_bytes();
}

void sparse_mqa(const SparseMqaOperands& p, const Tensor& x, SparseMqaCache& cache,
                const SparseMqaCall& call, Tensor& out, WorkspaceArena& work, cudaStream_t stream) {
    const int n = x.ne[1];
    if (n < 1 || x.ne[0] != 3072 || x.ne[2] != 1 || x.ne[3] != 1 ||
        call.batch.width < 1 || call.batch.batch < 1 ||
        static_cast<std::int64_t>(call.batch.width) * call.batch.batch != n) {
        throw std::invalid_argument("Mistral 5 sparse mixer batch");
    }
    mixer(p, n, call.max_context, cache.layer.kv.storage, work, x, cache, call, out, stream);
}

} // namespace infernix::models::mistral5
