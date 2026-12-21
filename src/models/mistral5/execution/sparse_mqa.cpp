#include "models/mistral5/execution/sparse_mqa.h"

#include "core/device.h"
#include "core/kv_window_rows.h"
#include "core/layout.h"
#include "core/paged_kv_storage.h"
#include "infernix/ops/kv_cache_append.h"
#include "infernix/ops/layer_norm.h"
#include "models/mistral5/execution/projection.h"
#include "infernix/ops/lossless_ops.h"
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
    const bool blocked = storage == KvCacheStorage::Fp8Blocked;
    if (p.lossless && !(p.mxfp8_inputs && blocked) &&
        (storage != KvCacheStorage::BFloat16 || (run && cache.layer.kv.v_pages.dtype != DType::BF16))) {
        throw std::invalid_argument("lossless Mistral 5 needs BF16 K and V");
    }
    const bool separate = p.index_weights.n != 0;
    require_matrix(p.index_key, separate ? 128 : 132, 3072);
    if (separate) { require_matrix(p.index_weights, 4, 3072); }
    const auto project = [&](const Tensor& input, const Weight& w, Tensor& result, LoraGroup LoraLayer::* site) {
        project_columns(input, w, result, n, call_policy(w, p.policy, p.prompt, p.bf16_mma), p.lossless, work, stream,
                        p.mxfp8_inputs, p.routes);
        adapt_projection(p.lora, site, input, result, n, p.lossless, work, stream);
    };
    auto frame = work.scope();
    Tensor attended = work.alloc(DType::BF16, {4096, n});
    {
        auto inner = work.scope();
        Tensor ids = work.alloc(DType::I32, {2048, n}), counts = work.alloc(DType::I32, {n});
        // All keys remain visible through position 2047. Keep their
        // index rows for future sparse queries, but no query score
        // can affect this call. Captured calls use the graph's bound.
        const int bound = call.batch.context_bound ? call.batch.context_bound : context;
        if (bound < 1 || bound > context || context > (1 << 20)) {
            throw std::invalid_argument("Mistral 5 sparse context bound");
        }
        const auto append_key = [&](const Tensor& packed) {
            auto scope = work.scope();
            Tensor normalized;
            if (p.lossless) { normalized = work.alloc(DType::BF16, {128, n}); }
            if constexpr (run) {
                const auto key = packed.slice(0, 0, 128);
                if (p.lossless) {
                    ops::lossless_index_layer_norm(key, p.key_norm.weight, p.key_norm.bias, normalized, stream);
                }
                ops::qsa_index_key_fp8(p.lossless ? normalized : key, p.lossless ? nullptr : &p.key_norm,
                                       call.index_slots, cache.index_codes, cache.index_scales, stream);
            }
        };
        if (bound <= 2048) {
            auto index = work.scope();
            Tensor packed = work.alloc(DType::BF16, {p.index_key.n, n});
            project(x, p.index_key, packed, &LoraLayer::index_key);
            append_key(packed);
            if constexpr (run) {
                if (call.every_key.data) {
                    if (call.every_key.ne[0] < n) { throw std::invalid_argument("too few Mistral 5 key counts"); }
                    counts = call.every_key.slice(0, 0, n);
                } else {
                    CUDA_CHECK(cudaMemsetAsync(counts.data, 0xff, counts.bytes(), stream));
                }
            }
        } else {
            auto index = work.scope();
            Tensor codes = work.alloc(DType::FP8_E4M3FN, {128, 4, n});
            Tensor factors = work.alloc(DType::FP32, {4, n});
            {
                auto projections = work.scope();
                Tensor query = work.alloc(DType::BF16, {512, n});
                {
                    auto norm = work.scope();
                    Tensor z = work.alloc(DType::BF16, {3072, n});
                    if constexpr (run) {
                        if (p.lossless) {
                            ops::lossless_index_layer_norm(x, p.query_norm, p.query_bias, z, stream);
                        } else {
                            ops::layer_norm(x, p.query_norm, p.query_bias, 1e-6F, z, stream);
                        }
                    }
                    project(z, p.index_query, query, &LoraLayer::index_query);
                }
                Tensor packed = work.alloc(DType::BF16, {p.index_key.n, n});
                project(x, p.index_key, packed, &LoraLayer::index_key);
                Tensor weights;
                if (separate) {
                    weights = work.alloc(DType::BF16, {4, n});
                    project(x, p.index_weights, weights, &LoraLayer::index_weights);
                }
                if constexpr (run) {
                    if (!separate) { weights = packed.slice(0, 128, 4); }
                    ops::qsa_index_query_fp8(query.view({128, 4, n}), &weights, codes, factors, stream);
                }
                append_key(packed);
            }
            const auto bytes = ops::qsa_index_select_fp8_scratch_bytes(n, bound);
            void* temp = bytes ? work.alloc_bytes(bytes).data : nullptr;
            if constexpr (run) {
                auto batch = call.batch;
                batch.block_tables = call.index_tables;
                const auto select = p.lossless ? ops::lossless_qsa_index_select_fp8 : ops::qsa_index_select_fp8;
                select(codes, factors, cache.index_codes, cache.index_scales, batch,
                       context, temp, bytes, ids, counts, stream);
            }
        }
        Tensor q = work.alloc(DType::BF16, {4096, n});
        Tensor k = work.alloc(DType::BF16, {256, n}), v = work.alloc(DType::BF16, {256, n});
        {
            auto parent = work.scope();
            Tensor projected = work.alloc(DType::BF16, {4608, n});
            project(x, p.qkv, projected, &LoraLayer::input);
            if constexpr (run) {
                Tensor* parts[] = {&q, &k, &v};
                ops::split_rows(projected, parts, stream);
            }
        }
        const auto& batch = call.batch;
        Tensor mask;
        if (p.lossless && bound > 2048) { mask = work.alloc(DType::I32, {(bound + 31) / 32, n}); }
        Tensor expanded_k, expanded_v, identity;
        if (p.lossless && blocked) {
            // One bounded scratch row shared across sequences. Persist
            // only the actual 528 bytes per token, even for the reference.
            const int pages = (bound + 63) / 64;
            expanded_k = work.alloc(DType::BF16, {256, 64, 1, pages});
            expanded_v = work.alloc(DType::BF16, {256, 64, 1, pages});
            identity = work.alloc(DType::I32, {pages});
        }
        const auto bytes = p.lossless
            ? ops::lossless_paged_attention_workspace_bytes(16, 1, run ? batch.width : n,
                                                             run ? batch.batch : std::min(8, n), context)
            : blocked ? ops::qsa_mqa_fp8_workspace_bytes(n) : ops::qsa_mqa_workspace_bytes(n, storage);
        const auto temp = work.alloc_bytes(bytes);
        if constexpr (run) {
            Tensor a = attended.view({256, 16, n});
            const Tensor query = q.view({256, 16, n});
            if (blocked) {
                ops::qsa_mqa_fp8_write(k, v, call.blocked_slots, cache.blocked, cache.scale_floor, stream);
            }
            if (p.lossless && mask.data) { ops::lossless_qsa_index_mask(ids, counts, mask, stream); }
            if (p.lossless && blocked) {
                const PagedKVBatchLayerView pages{.k_pages = expanded_k, .v_pages = expanded_v,
                    .block_tables = identity, .head_dim = 256, .num_kv_heads = 1, .storage = KvCacheStorage::BFloat16};
                for (int b = 0; b < batch.batch; ++b) {
                    const int first = b * batch.width;
                    const auto positions = batch.positions.slice(0, first, batch.width);
                    ops::qsa_mqa_fp8_expand(cache.blocked, batch.block_tables, batch.table_rows.slice(0, b, 1),
                                           positions.slice(0, batch.width - 1, 1), expanded_k, expanded_v, identity, stream);
                    auto output = a.slice(2, first, batch.width);
                    const auto* bits = mask.data ? static_cast<const std::uint32_t*>(mask.data) +
                                                    std::size_t(first) * mask.ne[0] : nullptr;
                    ops::lossless_paged_attention(query.slice(2, first, batch.width), positions, 1,
                                                  identity.slice(0, 0, 1), pages, bound, bound,
                                                  output, temp.data, stream, bits, mask.ne[0], 1);
                }
            } else if (p.lossless) {
                const auto& kv = cache.layer.kv;
                const PagedKVBatchLayerView pages{.k_pages = kv.k_pages, .v_pages = kv.v_pages,
                    .block_tables = batch.block_tables, .head_dim = 256, .num_kv_heads = 1, .storage = storage};
                ops::lossless_kv_append(k.view({256, 1, n}), v.view({256, 1, n}), batch.positions,
                                        batch.batch, batch.table_rows, pages, stream);
                ops::lossless_paged_attention(query, batch.positions, batch.batch, batch.table_rows, pages,
                                              bound, context, a, temp.data, stream,
                                              static_cast<const std::uint32_t*>(mask.data), mask.ne[0], 1);
            } else if (blocked) {
                ops::qsa_mqa_fp8_attention(query, ids, counts, cache.blocked, batch, temp.data, bytes, a, stream);
            } else {
                const auto& kv = cache.layer.kv;
                const bool windowed = kv_storage_has_exact_window(storage);
                const ops::QsaAppend append{k.view({256, 1, batch.width, batch.batch}),
                                            v.view({256, 1, batch.width, batch.batch})};
                if (!windowed) {
                    PagedKVBatchLayerView target{.k_pages = kv.k_pages, .v_pages = kv.v_pages,
                        .k_scale_pages = kv.k_scale_pages, .v_scale_pages = kv.v_scale_pages,
                        .block_tables = batch.block_tables, .head_dim = 256, .num_kv_heads = 1,
                        .storage = storage, .unpackable = call.packed_failures.data ? nullptr : kv.unpackable};
                    ops::kv_cache_append_batch(append.k, append.v, batch.positions.view({batch.width, batch.batch}),
                                               batch.table_rows, target, stream, call.packed_failures);
                }
                // The prompt MMA kernel rounds differently from the
                // fixed-split verification kernel. Preserve the latter's
                // reduction at every width on the column-invariant path.
                // INT8 has one schedule for every width and needs no slices.
                constexpr int tile = 16;
                const bool sliced = p.policy == ops::LinearPolicy::A16ColumnInvariant && n > tile &&
                                    storage != KvCacheStorage::Int8Group64;
                if (sliced && batch.batch > 1) {
                    // Compact verification must stay on the same
                    // reduction too. Slice only between whole rows.
                    // A windowed storage appends inside attention. Rejected columns
                    // cannot evict a visible recent key and future
                    // positions are overwritten before the next read.
                    static_assert(tile <= kKVWindowInlineWidth);
                    if (batch.width > tile) { throw std::invalid_argument("unsupported MQA verification tile"); }
                    const int rows = tile / batch.width;
                    for (int i = 0; i < batch.batch; i += rows) {
                        auto part = batch;
                        part.batch = std::min(rows, batch.batch - i);
                        const int start = i * batch.width, count = part.batch * batch.width;
                        part.table_rows = batch.table_rows.slice(0, i, part.batch);
                        part.positions = batch.positions.slice(0, start, count);
                        auto dst = a.slice(2, start, count);
                        auto layer = cache.layer;
                        ops::QsaAppend rows_kv{};
                        if (windowed) {
                            layer.kv.window.slots = kv.window.slots.slice(0, i, part.batch);
                            if (layer.held.present()) { layer.held = kv_window_rows_slice(layer.held, i, part.batch); }
                            rows_kv = {append.k.slice(3, i, part.batch), append.v.slice(3, i, part.batch)};
                        }
                        ops::qsa_mqa_attention(query.slice(2, start, count), ids.slice(1, start, count),
                                               counts.slice(0, start, count), layer, part, temp.data,
                                               bytes, dst, stream, windowed ? &rows_kv : nullptr);
                    }
                } else if (sliced) {
                    for (int first = 0; first < n; first += tile) {
                        auto part = batch;
                        part.width = std::min(tile, n - first);
                        part.positions = batch.positions.slice(0, first, part.width);
                        auto dst = a.slice(2, first, part.width);
                        const ops::QsaAppend rows{append.k.slice(2, first, part.width),
                                                  append.v.slice(2, first, part.width)};
                        ops::qsa_mqa_attention(query.slice(2, first, part.width), ids.slice(1, first, part.width),
                                               counts.slice(0, first, part.width), cache.layer, part,
                                               temp.data, bytes, dst, stream, windowed ? &rows : nullptr);
                    }
                } else {
                    ops::qsa_mqa_attention(query, ids, counts, cache.layer, batch, temp.data, bytes, a, stream,
                                           windowed ? &append : nullptr);
                }
            }
        }
    }
    project(attended, p.output, out, &LoraLayer::output);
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
        call.batch.width < 1 || call.batch.batch < 1 || (p.lossless && call.batch.batch > 8) ||
        static_cast<std::int64_t>(call.batch.width) * call.batch.batch != n) {
        throw std::invalid_argument("Mistral 5 sparse mixer batch");
    }
    const auto storage = cache.blocked.data ? KvCacheStorage::Fp8Blocked : cache.layer.kv.storage;
    mixer(p, n, call.max_context, storage, work, x, cache, call, out, stream);
}

} // namespace infernix::models::mistral5
