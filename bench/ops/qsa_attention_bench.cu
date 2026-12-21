// Public-Op benchmark for QSA attention (Qwen4 geometry: 24/2 heads, or 16/2 with --heads 16; D 256, Di 128,
// R 4, B 2048). With --heads 16 --kv-heads 1, measure per-token sparse MQA
// alone over precomputed selections instead.
// One row of W columns at the end of a C-token context, KV in the requested storage. Each case
// times one public qsa_attention() call (selection, attention, merge) and the selection alone
// (detail::qsa_select); their difference is the attention and merge. Every measurement is a
// captured graph launched after an L2 flush: in a forward, a layer's KV is never L2-resident.
// Plane contents are fixed finite fixture values; the timing does not depend on them.

#include "infernix/ops/qsa.h"
#include "infernix/ops/qsa_mqa_fp8_cache.h"

#include "core/device.h"
#include "core/temporary_switches.h"
#include "core/paged_kv_storage.h"
#include "infernix_bench_common.h"
#include "ops/qsa/qsa_prompt.h"
#include "ops/qsa/qsa_select.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace infernix;

namespace {

constexpr int kD = 256, kDi = 128, kIndexHeads = 4, kR = 4, kBudget = 2048;
constexpr int kPage           = 64;
constexpr std::size_t kFlush  = std::size_t{256} << 20;
ops::QsaGeometry kGeometry{.heads          = 24,
                                 .kv_heads       = 2,
                                 .head_dim       = kD,
                                 .index_heads    = kIndexHeads,
                                 .index_head_dim = kDi,
                                 .rotary_dim     = 64,
                                 .budget         = kBudget,
                                 .ratio          = kR,
                                 .theta          = 1.0e7F,
                                 .eps            = 1.0e-6F};

struct Options {
    bool blocked = false;
    std::vector<KvCacheStorage> storages{KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64};
    std::vector<int> contexts{8192, 131072};
    std::vector<int> widths{1, 5};
    int warmup = 5;
    int repeat = 50;
    // The prompt-kernel variants timed per case, in order (-1: the storage's default; e.g. 0,1,1,0 for an
    // in-process ABBA).
    std::vector<int> prompt_v2{-1};
    // Packed BF16: give qsa_attention its `unpack` scratch (prompt calls unpack the sequence once).
    bool unpack = true;
    // Print each case's output digest (FNV-1a 64 over the BF16 output) after its timing: two runs compare
    // their bits case by case (an A/B of a same-bit change).
    bool digest = false;
    // K4V2 and NVFP4 with their exact recent-key window, or every key from its codes.
    bool window = true;
    // Query heads (24: Qwen3.8-Flash-Next; 16: Qwen4-35B-A3B).
    int heads = 24;
    int kv_heads = 2;
    // INT8 MQA: columns whose partials the workspace holds (0: the Op's own size).
    std::vector<int> mqa_batch{0};
    // The prompt kernels timed per case at 8 heads a KV head, in order (-1 the default: the 8-head kernels where
    // they serve; 0 the per-column kernel; e.g. 0,-1,-1,0 for an in-process ABBA).
    std::vector<int> shared{-1};
    // Index queries: column j's is mix x column 0's + (1 - mix) x its own random one, so the columns' selections
    // overlap more as mix grows (0: independent, near-random selections; 1: every column selects the same blocks).
    float iq_mix = 0.0F;
    // The selection's call: max_context (0: the case's context, as the attention timing always uses), whether the call
    // gives QsaBatch::context_bound (its largest position + 1), whether to time the selection alone (no attention),
    // and the selection's warm timing (no L2 flush) beside the cold one.
    int max_context        = 0;
    bool bound             = false;
    bool select_only       = false;
    bool warm              = false;
};

const char* storage_name(KvCacheStorage s) {
    switch (s) {
    case KvCacheStorage::BFloat16: return "bf16";
    case KvCacheStorage::Int8Group64: return "int8";
    case KvCacheStorage::Fp8E4M3Row256: return "fp8";
    case KvCacheStorage::Nvfp4Group16: return "nvfp4";
    case KvCacheStorage::Fp8KeyNvfp4Value: return "k8v4";
    case KvCacheStorage::Q4KeyVq2Value: return "k4v2";
    case KvCacheStorage::Bf16Packed: return "bf16p";
    }
    return "?";
}

KvCacheStorage parse_storage(std::string_view s) {
    for (const auto k : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                         KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                         KvCacheStorage::Q4KeyVq2Value, KvCacheStorage::Bf16Packed}) {
        if (s == storage_name(k)) { return k; }
    }
    throw std::invalid_argument("unknown storage " + std::string(s));
}

std::vector<std::string_view> split(std::string_view s) {
    std::vector<std::string_view> out;
    while (!s.empty()) {
        const auto comma = s.find(',');
        out.push_back(s.substr(0, comma));
        s = comma == std::string_view::npos ? std::string_view{} : s.substr(comma + 1);
    }
    return out;
}

Options parse_options(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        const auto value           = [&]() -> std::string_view {
            if (i + 1 >= argc) { throw std::invalid_argument("missing value for " + std::string(arg)); }
            return argv[++i];
        };
        const auto ints = [&](std::string_view v) {
            std::vector<int> out;
            for (const auto part : split(v)) { out.push_back(std::atoi(std::string(part).c_str())); }
            return out;
        };
        if (arg == "--storage") {
            o.storages.clear();
            const auto names = value();
            o.blocked = names == "fp8-blocked";
            if (!o.blocked) {
                for (const auto part : split(names)) { o.storages.push_back(parse_storage(part)); }
            }
        } else if (arg == "--contexts") {
            o.contexts = ints(value());
        } else if (arg == "--widths") {
            o.widths = ints(value());
        } else if (arg == "--warmup") {
            o.warmup = std::atoi(argv[++i]);
        } else if (arg == "--repeat") {
            o.repeat = std::atoi(argv[++i]);
        } else if (arg == "--prompt-v2") {
            o.prompt_v2 = ints(value());
        } else if (arg == "--unpack") {
            o.unpack = std::atoi(value().data()) != 0;
        } else if (arg == "--digest") {
            o.digest = std::atoi(value().data()) != 0;
        } else if (arg == "--window") {
            o.window = std::atoi(value().data()) != 0;
        } else if (arg == "--heads") {
            o.heads = std::atoi(value().data());
        } else if (arg == "--kv-heads") {
            o.kv_heads = std::atoi(value().data());
        } else if (arg == "--mqa-batch") {
            o.mqa_batch = ints(value());
        } else if (arg == "--shared") {
            o.shared = ints(value());
        } else if (arg == "--max-context") {
            o.max_context = std::atoi(value().data());
        } else if (arg == "--bound") {
            o.bound = std::atoi(value().data()) != 0;
        } else if (arg == "--select-only") {
            o.select_only = std::atoi(value().data()) != 0;
        } else if (arg == "--warm") {
            o.warm = std::atoi(value().data()) != 0;
        } else if (arg == "--iq-mix") {
            o.iq_mix = static_cast<float>(std::atof(std::string(value()).c_str()));
        } else if (arg == "--help") {
            std::printf("infernix_qsa_attention_bench [--storage bf16,bf16p,int8,fp8,nvfp4,k8v4,k4v2] "
                        "[--contexts 8192,131072] [--widths 1,5] [--warmup N] [--repeat N] [--prompt-v2 0,1,1,0] "
                        "[--unpack 0|1] [--digest 0|1] [--window 0|1] [--heads 24|16] [--kv-heads 2|1] [--shared -1,0] [--iq-mix 0..1]\n"
                        "  --heads 16 --kv-heads 1 times sparse MQA over precomputed token IDs, excluding selection\n"
                        "  --storage fp8-blocked alone times direct MQA on the 528-byte reference rows\n"
                        "  --mqa-batch: columns whose INT8 MQA partials are held at once, timed in this order (0 the default)\n"
                        "  --shared: at 16 heads, the prompt kernels timed per case in this order (-1 the default, "
                        "the 8-head kernels; 0 the per-column kernel)\n"
                        "  --iq-mix: index-query overlap between columns (0 independent, 1 identical)\n"
                        "  --max-context N / --bound 0|1 / --select-only 0|1 / --warm 0|1: the selection call's max_context "
                        "(0: the case's context), QsaBatch::context_bound = the call's largest position + 1, the selection "
                        "timed alone, and its warm timing (no L2 flush) beside the cold one; --digest prints the selection's\n"
                        "  --prompt-v2: the prompt kernel's variants timed per case in this order "
                        "(0 combined gather, 1 split K/V stage, -1 the storage's default; default -1)\n"
                        "  --unpack: bf16p calls get qsa_attention's unpack scratch (default 1)\n");
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown option " + std::string(arg));
        }
    }
    if ((o.blocked || o.kv_heads != 2) && (o.kv_heads != 1 || o.heads != 16)) {
        throw std::invalid_argument("MQA needs --heads 16 --kv-heads 1");
    }
    if (o.kv_heads == 1 && (o.select_only || o.warm || o.digest || o.bound || o.max_context || !o.unpack ||
                            o.iq_mix != 0 || o.prompt_v2 != std::vector<int>{-1} || o.shared != std::vector<int>{-1})) {
        throw std::invalid_argument("MQA accepts only storage, context, width, warmup and repeat controls");
    }
    if (o.mqa_batch != std::vector<int>{0} &&
        (o.kv_heads != 1 || o.storages != std::vector<KvCacheStorage>{KvCacheStorage::Int8Group64})) {
        throw std::invalid_argument("--mqa-batch needs --kv-heads 1 --storage int8");
    }
    return o;
}

DeviceBuffer filled(std::size_t bytes, std::uint64_t seed) {
    // Fixture BF16 values in [0.002, 0.01]: finite under every storage's interpretation.
    return bench::make_bf16((bytes + 1) / 2, seed, 0.002F, 0.01F);
}

// Packed BF16 rows (ops/kv_cache/bf16p_codec.cuh) as real KV packs: the fixture's code bytes, exponent nibbles
// 0..7 over base 120 (magnitudes 2^-7 .. 1), no escapes or zeros (real rows hold 0.05-0.08 escapes on average).
float g_iq_mix = 0.0F;

// Column j's `column` values become mix x column 0's + (1 - mix) x its own (column 0 unchanged).
__global__ void mix_columns(__nv_bfloat16* values, unsigned column, unsigned count, float mix) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || i < column) { return; }
    const float shared = __bfloat162float(values[i % column]);
    values[i]          = __float2bfloat16_rn(mix * shared + (1.0F - mix) * __bfloat162float(values[i]));
}

__global__ void packed_fixture(std::uint8_t* rows, std::uint8_t* sides, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    for (int b = 256; b < 384; ++b) { rows[std::size_t{i} * 384 + b] &= 0x77; }
    for (int b = 0; b < 8; ++b) { sides[std::size_t{i} * 8 + b] = b == 0 ? 120 : 0; }
}

Tensor plane(const DeviceBuffer& b, DType dtype, int leading, int pages) {
    return Tensor(b.p, dtype, {leading, kPage, kGeometry.kv_heads, pages});
}

struct Case {
    int width, context, pages;
    DeviceBuffer k, v, ks, vs, pooled, q, iq, tables, positions, rows, slots, workspace, out;
    DeviceBuffer selected, counts, blocked;
    DeviceBuffer call_k, call_v, window_k, window_v, window_ks, window_vs, window_tags; // k4v2 and nvfp4
    std::size_t workspace_bytes = 0;
    ops::QsaKVLayer layer;
    ops::QsaBatch batch;
    ops::QsaAppend append;
    bool appends = false; // the call takes QsaAppend
    DeviceBuffer unpacked; // packed BF16 with --unpack 1: qsa_attention's unpack scratch

    int max_context = 0; // the selection's max_context (at least the pages' tokens)

    Case(KvCacheStorage storage, int width_, int context_, bool unpack, bool window, int max_context_ = 0,
         bool bound = false)
        : width(width_), context(context_) {
        const int kKvHeads = kGeometry.kv_heads;
        if (kKvHeads == 1 && (width <= 0 || width > context || context > (1 << 20))) {
            throw std::invalid_argument("MQA requires 1 <= width <= context <= 1048576");
        }
        pages                = (context + kPage - 1) / kPage;
        max_context          = std::max(max_context_, pages * kPage);
        const auto layout    = paged_kv_storage_layout(storage, kD);
        const auto bytes     = [&](DType t, int leading) {
            return static_cast<std::size_t>(leading) * kPage * kKvHeads * pages * dtype_size(t);
        };
        k = filled(bytes(layout.key.data_dtype, layout.key.data_leading_extent), 11);
        v = filled(bytes(layout.value.data_dtype, layout.value.data_leading_extent), 12);
        layer.kv.storage      = storage;
        layer.kv.head_dim     = kD;
        layer.kv.num_kv_heads = kKvHeads;
        layer.kv.k_pages      = plane(k, layout.key.data_dtype, layout.key.data_leading_extent, pages);
        layer.kv.v_pages      = plane(v, layout.value.data_dtype, layout.value.data_leading_extent, pages);
        if (layout.key.has_scale()) {
            ks = filled(bytes(layout.key.scale_dtype, layout.key.scale_leading_extent), 13);
            layer.kv.k_scale_pages = plane(ks, layout.key.scale_dtype, layout.key.scale_leading_extent, pages);
        }
        if (layout.value.has_scale()) {
            vs = filled(bytes(layout.value.scale_dtype, layout.value.scale_leading_extent), 14);
            layer.kv.v_scale_pages =
                plane(vs, layout.value.scale_dtype, layout.value.scale_leading_extent, pages);
        }
        if (storage == KvCacheStorage::Bf16Packed) {
            const unsigned rows_n = static_cast<unsigned>(kPage) * kKvHeads * pages;
            for (auto [data, side] : {std::pair{&k, &ks}, std::pair{&v, &vs}}) {
                packed_fixture<<<(rows_n + 255) / 256, 256>>>(static_cast<std::uint8_t*>(data->p),
                                                              static_cast<std::uint8_t*>(side->p), rows_n);
            }
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        if (kKvHeads != 1) {
            pooled = bench::make_bf16(static_cast<std::size_t>(kDi / kR) * kPage * pages, 15);
            layer.pooled_pages = Tensor(pooled.p, DType::BF16, {kDi / kR, kPage, 1, pages});
            iq = bench::make_bf16(static_cast<std::size_t>(kDi) * kIndexHeads * width, 17);
        }
        q                  = bench::make_bf16(static_cast<std::size_t>(kD) * kGeometry.heads * width, 16);
        if (g_iq_mix > 0.0F) {
            const unsigned n = static_cast<unsigned>(kDi * kIndexHeads) * static_cast<unsigned>(width);
            mix_columns<<<(n + 255) / 256, 256>>>(static_cast<__nv_bfloat16*>(iq.p), kDi * kIndexHeads, n, g_iq_mix);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        std::vector<std::int32_t> table(pages), position(width), zero{0};
        for (int p = 0; p < pages; ++p) { table[p] = (p * 7919) % pages; } // scattered pages
        for (int j = 0; j < width; ++j) { position[j] = context - width + j; }
        const auto upload = [](const std::vector<std::int32_t>& h) {
            DeviceBuffer d(h.size() * sizeof(std::int32_t));
            bench::upload(d.p, h.data(), d.bytes);
            return d;
        };
        tables    = upload(table);
        positions = upload(position);
        rows      = upload(zero);
        slots     = upload(zero);
        batch     = ops::QsaBatch{.block_tables = Tensor(tables.p, DType::I32, {pages, 1}),
                                  .table_rows   = Tensor(rows.p, DType::I32, {1}),
                                  .positions    = Tensor(positions.p, DType::I32, {width}),
                                  .tail_slots   = Tensor(slots.p, DType::I32, {1}),
                                  .batch        = 1,
                                  .width        = width,
                                  // The positions are context - width .. context - 1.
                                  .context_bound = bound ? context : 0};
        // K4V2: the call's K/V, which the Op appends. NVFP4 with a window: rows qsa_prepare has appended (an
        // empty QsaAppend), so the timing is the attention's, as without a window.
        const bool vq = storage == KvCacheStorage::Q4KeyVq2Value;
        window        = window && kv_storage_has_exact_window(storage);
        appends       = vq || window;
        if (vq) {
            call_k = bench::make_bf16(static_cast<std::size_t>(kD) * kKvHeads * width, 18);
            call_v = bench::make_bf16(static_cast<std::size_t>(kD) * kKvHeads * width, 19);
            append = {.k = Tensor(call_k.p, DType::BF16, {kD, kKvHeads, width, 1}),
                      .v = Tensor(call_v.p, DType::BF16, {kD, kKvHeads, width, 1})};
        }
        if (window) {
            const int slots_n = kKVWindowSlots;
            window_k    = bench::make_zeros(static_cast<std::size_t>(kD) * slots_n * kKvHeads);
            window_v    = bench::make_zeros(static_cast<std::size_t>(kD) * slots_n * kKvHeads);
            window_ks   = bench::make_zeros(sizeof(std::uint16_t) * 4 * slots_n * kKvHeads);
            window_vs   = bench::make_zeros(sizeof(std::uint16_t) * 4 * slots_n * kKvHeads);
            window_tags = bench::make_zeros(sizeof(std::int32_t) * 2 * slots_n * kKvHeads);
            // K4V2's tags stay zero, so its exact keys also decode their codes after the tag check. NVFP4's slots hold the
            // sinks and the last keys before the call, and a narrow call's own, as the sequence's appends leave them.
            if (!vq) {
                std::vector<std::int32_t> tags(static_cast<std::size_t>(2) * slots_n * kKvHeads, 0);
                const int last = width > kKVWindowInlineWidth ? context - width : context;
                for (int key = 0; key < last; ++key) {
                    const bool sink = key < kKVWindowSinkTokens;
                    if (!sink && key < last - kKVWindowRingTokens) { continue; }
                    const int slot = sink ? key : kKVWindowSinkTokens + key % kKVWindowRingTokens;
                    for (int h = 0; h < kKvHeads; ++h) {
                        const std::size_t at = 2 * (static_cast<std::size_t>(h) * slots_n + slot);
                        tags[at] = tags[at + 1] = 2 * key + 1;
                    }
                }
                bench::upload(window_tags.p, tags.data(), window_tags.bytes);
            }
            layer.kv.window = PagedKVWindowView{.k_codes  = Tensor(window_k.p, DType::I8, {kD, slots_n, kKvHeads, 1}),
                                                .v_codes  = Tensor(window_v.p, DType::I8, {kD, slots_n, kKvHeads, 1}),
                                                .k_scales = Tensor(window_ks.p, DType::FP16, {4, slots_n, kKvHeads, 1}),
                                                .v_scales = Tensor(window_vs.p, DType::FP16, {4, slots_n, kKvHeads, 1}),
                                                .tags     = Tensor(window_tags.p, DType::I32, {2, slots_n, kKvHeads, 1}),
                                                .slots    = Tensor(rows.p, DType::I32, {1})};
        }
        if (kKvHeads == 1) {
            // Ascending token IDs sampled across the causal span, including self.
            std::vector<int> ids(static_cast<std::size_t>(width) * kBudget, -1), sizes(width, -1);
            for (int j = 0; j < width; ++j) {
                if (position[j] < kBudget) { continue; }
                sizes[j] = kBudget;
                for (int i = 0; i < kBudget; ++i) {
                    ids[static_cast<std::size_t>(j) * kBudget + i] = i * position[j] / (kBudget - 1);
                }
            }
            selected = upload(ids);
            counts = upload(sizes);
            workspace_bytes = ops::qsa_mqa_workspace_bytes(width, storage);
        } else {
            workspace_bytes = ops::qsa_attention_workspace_bytes(kGeometry, width, max_context, storage);
        }
        workspace       = DeviceBuffer(workspace_bytes);
        out             = DeviceBuffer(static_cast<std::size_t>(kD) * kGeometry.heads * width * 2);
        if (kKvHeads != 1 && storage == KvCacheStorage::Bf16Packed && unpack) {
            unpacked = DeviceBuffer(ops::qsa_attention_unpack_bytes(kGeometry, pages * kPage));
        }
    }

    void prepare_blocked() {
        const int n = pages * kPage;
        std::vector<int> mapping(n);
        for (int i = 0; i < n; ++i) { mapping[i] = i; }
        DeviceBuffer map(n * sizeof(int));
        bench::upload(map.p, mapping.data(), map.bytes);
        blocked = DeviceBuffer(static_cast<std::size_t>(n) * 528);
        Tensor cache(blocked.p, DType::U8, {528, kPage, pages});
        ops::qsa_mqa_fp8_write(Tensor(k.p, DType::BF16, {kD, n}), Tensor(v.p, DType::BF16, {kD, n}),
                               Tensor(map.p, DType::I32, {n}), cache, 0.0F, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        workspace_bytes = ops::qsa_mqa_fp8_workspace_bytes(width);
        workspace = DeviceBuffer(workspace_bytes);
    }

    void attention(cudaStream_t s) {
        Tensor o(out.p, DType::BF16, {kD, kGeometry.heads, width});
        if (blocked.p) {
            ops::qsa_mqa_fp8_attention(Tensor(q.p, DType::BF16, {kD, 16, width}),
                                       Tensor(selected.p, DType::I32, {kBudget, width}),
                                       Tensor(counts.p, DType::I32, {width}),
                                       Tensor(blocked.p, DType::U8, {528, kPage, pages}),
                                       batch, workspace.p, workspace_bytes, o, s);
            return;
        }
        if (kGeometry.kv_heads == 1) {
            ops::qsa_mqa_attention(Tensor(q.p, DType::BF16, {kD, 16, width}),
                                   Tensor(selected.p, DType::I32, {kBudget, width}),
                                   Tensor(counts.p, DType::I32, {width}), layer, batch, workspace.p,
                                   workspace_bytes, o, s, appends ? &append : nullptr);
            return;
        }
        ops::qsa_attention(Tensor(q.p, DType::BF16, {kD, kGeometry.heads, width}),
                           Tensor(iq.p, DType::BF16, {kDi, kIndexHeads, width}), layer, batch, kGeometry,
                           1.0F / 16.0F, pages * kPage, workspace.p, workspace_bytes, o, s, appends ? &append : nullptr,
                           unpacked.p);
    }

    // The selection qsa_attention runs first, into the head of the same workspace layout.
    void selection(cudaStream_t s) {
        const std::size_t select_bytes = ops::detail::qsa_select_scratch_bytes(kGeometry, width, max_context);
        auto* base                     = static_cast<unsigned char*>(workspace.p);
        const std::size_t list_bytes   = (sizeof(std::int32_t) * (kBudget / kR) * width + 255) / 256 * 256;
        const std::size_t count_bytes  = (sizeof(std::int32_t) * width + 255) / 256 * 256;
        ops::detail::qsa_select(Tensor(iq.p, DType::BF16, {kDi, kIndexHeads, width}), layer.pooled_pages, batch,
                                kGeometry, max_context, base + list_bytes + count_bytes, select_bytes,
                                {reinterpret_cast<std::int32_t*>(base),
                                 reinterpret_cast<std::int32_t*>(base + list_bytes)},
                                s, layer.spaces);
    }

    // FNV-1a over the selection's ids and counts after one run: two builds' runs compare their bits.
    std::uint64_t selection_digest(cudaStream_t s) {
        const std::size_t list_bytes  = (sizeof(std::int32_t) * (kBudget / kR) * width + 255) / 256 * 256;
        CUDA_CHECK(cudaMemsetAsync(workspace.p, 0, list_bytes, s)); // dense columns write no ids
        selection(s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        const std::size_t count_bytes = sizeof(std::int32_t) * width;
        std::vector<unsigned char> host(list_bytes + count_bytes);
        auto* base = static_cast<unsigned char*>(workspace.p);
        CUDA_CHECK(cudaMemcpy(host.data(), base, sizeof(std::int32_t) * (kBudget / kR) * width, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(host.data() + sizeof(std::int32_t) * (kBudget / kR) * width, base + list_bytes, count_bytes,
                              cudaMemcpyDeviceToHost));
        host.resize(sizeof(std::int32_t) * (kBudget / kR) * width + count_bytes);
        std::uint64_t hash = 1469598103934665603ULL;
        for (const unsigned char byte : host) { hash = (hash ^ byte) * 1099511628211ULL; }
        return hash;
    }
};

bench::ColdTiming time(bench::L2FlushBuffer& flush, cudaStream_t stream, int warmup, int repeat,
                       const std::function<void(cudaStream_t)>& body) {
    body(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    bench::TimedGraph graph;
    graph.capture(stream, body);
    return bench::measure_cold_graph(graph, flush, stream, warmup, repeat);
}

} // namespace

int main(int argc, char** argv) {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::printf("SKIP: no usable CUDA device\n");
            return 0;
        }
        const Options options = parse_options(argc, argv);
        cudaStream_t stream   = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        bench::L2FlushBuffer flush(kFlush);
        std::printf("%s\n", temporary_switches::describe(temporary_switches::Scope::Qwen4).c_str());
        kGeometry.heads = options.heads;
        kGeometry.kv_heads = options.kv_heads;
        g_iq_mix        = options.iq_mix;
        if (options.kv_heads == 1) {
            std::printf("MQA 16/1, preselected IDs, median of %d cold L2 graph replays\n", options.repeat);
            auto storages = options.storages;
            if (options.blocked) { storages.push_back(KvCacheStorage::BFloat16); }
            for (const auto storage : storages) {
                for (int context : options.contexts) {
                    for (int width : options.widths) {
                        Case data(storage, width, context, false, options.window);
                        if (options.blocked) { data.prepare_blocked(); }
                        for (const int held : options.mqa_batch) {
                            if (held > 0) {
                                data.workspace_bytes = std::max(ops::qsa_mqa_workspace_bytes(width, storage),
                                                                held * ops::qsa_mqa_workspace_bytes(1, storage));
                                data.workspace = DeviceBuffer(data.workspace_bytes);
                            }
                            const auto result = time(flush, stream, options.warmup, options.repeat,
                                                     [&](cudaStream_t s) { data.attention(s); });
                            std::printf("mqa %s context %d width %d workspace %zu bytes median_us %.2f\n",
                                        options.blocked ? "fp8-blocked" : storage_name(storage), context, width,
                                        data.workspace_bytes, result.median_us);
                            std::fflush(stdout);
                        }
                    }
                }
            }
            CUDA_CHECK(cudaStreamDestroy(stream));
            return 0;
        }
        std::printf("heads %d, iq mix %.2f\n", kGeometry.heads, static_cast<double>(g_iq_mix));
        std::printf("storage context width v2 sh   total_us  select_alone_us  (median of %d, cold L2, graph; the "
                    "difference is not the attention's time)\n",
                    options.repeat);
        int measured = 0; // cases that produced a timing
        for (const auto storage : options.storages) {
            for (const int context : options.contexts) {
                for (const int width : options.widths) {
                    Case data(storage, width, context, options.unpack, options.window, options.max_context,
                              options.bound);
                    try {
                        const auto select = time(flush, stream, options.warmup, options.repeat,
                                                 [&](cudaStream_t s) { data.selection(s); });
                        if (options.select_only) {
                            double warm_us = 0.0;
                            if (options.warm) {
                                bench::TimedGraph graph;
                                graph.capture(stream, [&](cudaStream_t s) { data.selection(s); });
                                warm_us = bench::measure_graph_prepared([](cudaStream_t) {}, graph, stream, options.warmup,
                                                                        options.repeat)
                                              .median_us;
                            }
                            std::printf("select %-7s context %7d width %5d max_context %7d bound %d  cold_us %9.2f  "
                                        "warm_us %9.2f",
                                        storage_name(storage), context, width, data.max_context, options.bound ? 1 : 0,
                                        select.median_us, warm_us);
                            ++measured;
                            if (options.digest) {
                                std::printf("  digest %016llx",
                                            static_cast<unsigned long long>(data.selection_digest(stream)));
                            }
                            std::printf("\n");
                            std::fflush(stdout);
                            continue;
                        }
                        for (const int variant : options.prompt_v2) {
                          for (const int shared : options.shared) {
                            // One arm of the case: an arm the shape does not support is reported and the others still
                            // run; the forced kernel choices are put back after each.
                            try {
                            ops::detail::qsa_prompt_force(variant);
                            ops::detail::qsa_prompt_shared_force(shared == 0 ? 0 : -1);
                            const bool v2 = ops::detail::qsa_prompt_split(storage);
                            const bool sh = ops::detail::qsa_prompt_shared_supported(data.layer, kGeometry);
                            const auto total = time(flush, stream, options.warmup, options.repeat,
                                                    [&](cudaStream_t s) { data.attention(s); });
                            // The whole call and the selection alone are separate measurements: the call's own
                            // selection can take another route (a bounded dense call skips it) or extent, so their
                            // difference is not the attention's time.
                            std::printf("%-7s %7d %5d %2d %2d %10.2f %10.2f\n", storage_name(storage), context,
                                        width, v2 ? 1 : 0, sh ? 1 : 0, total.median_us, select.median_us);
                            ++measured;
                            if (options.digest) {
                                data.attention(stream);
                                CUDA_CHECK(cudaStreamSynchronize(stream));
                                std::vector<unsigned char> host(static_cast<std::size_t>(kD) * kGeometry.heads * width * 2);
                                CUDA_CHECK(cudaMemcpy(host.data(), data.out.p, host.size(), cudaMemcpyDeviceToHost));
                                std::uint64_t hash = 1469598103934665603ULL;
                                for (const unsigned char byte : host) { hash = (hash ^ byte) * 1099511628211ULL; }
                                std::printf("digest %s %d %d %d %d %016llx\n", storage_name(storage), context, width,
                                            v2 ? 1 : 0, sh ? 1 : 0, static_cast<unsigned long long>(hash));
                            }
                            std::fflush(stdout);
                            } catch (const std::invalid_argument& e) {
                                std::printf("%-7s %7d %5d variant %d shared %d unsupported: %s\n", storage_name(storage),
                                            context, width, variant, shared, e.what());
                            }
                            ops::detail::qsa_prompt_force(-1);
                            ops::detail::qsa_prompt_shared_force(-1);
                          }
                        }
                    } catch (const std::invalid_argument& e) {
                        std::printf("%-7s %7d %5d unsupported: %s\n", storage_name(storage), context, width,
                                    e.what());
                    }
                    std::fflush(stdout);
                }
            }
        }
        CUDA_CHECK(cudaStreamDestroy(stream));
        if (measured == 0) {
            // Every requested case was unavailable: that is not a completed run.
            std::fprintf(stderr, "infernix_qsa_attention_bench: no requested case could be measured\n");
            return 3;
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "infernix_qsa_attention_bench: %s\n", error.what());
        return 1;
    }
}
