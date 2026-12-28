// Qwen4 forward on the real converted artifact, against the independent FP64 reference
// (tools/flash_next/reference.py). Skips unless INFERNIX_QWEN4_ARTIFACT names a Qwen4 artifact.
//
//   INFERNIX_QWEN4_ARTIFACT=out.ninfer [INFERNIX_QWEN4_NGRAM=out.ninfer.ngram]
//   infernix_qwen4_forward_real_test TOKENS [--kv KV] [--logits OUT.bin] [--residuals OUT.bin]
//       [--routes OUT.bin] [--blocks OUT.bin]
//   infernix_qwen4_forward_real_test TOKENS --dump-logits OUT.bin [--chunk N] [--kv KV]
//       [--dump-from P] [TOKENS --dump-logits OUT.bin [--chunk N] [--kv KV] [--dump-from P]]...
//       [--expert-b16-prompt]
//   infernix_qwen4_forward_real_test TOKENS --cpu-columns [--kv KV]
//   infernix_qwen4_forward_real_test TOKENS --decode-widths [--kv KV]
//   infernix_qwen4_forward_real_test TOKENS --trim-last-layer [--default-fast-paths [--drop-fast-path NAME]...]
//       [--kv KV] [--expert-a16-activations | --a8-activations]
//   infernix_qwen4_forward_real_test TOKENS --screened-heads [--kv KV]
//
// KV is a KV-cache storage: bf16 (default), int8, fp8, nvfp4 or k8v4.
//
// With --screened-heads (an artifact converted with --proposal --screen-heads) the test compares the
// screened LM head and the screened proposal head with the exact heads at every position of TOKENS
// (check_screened_heads).
//
// With --cpu-columns the test checks that calls the Program serves with the CPU expert service
// (decode widths, and prefill calls up to 255 columns with the assist) give the GPU route's logits
// bit for bit (check_cpu_columns). With --decode-widths it checks that a decode row's bits do not
// depend on how many rows share the call, 1 to 8, in every block and the logits
// (check_decode_widths). With --trim-last-layer it checks that a prefill's trimmed last layer
// (YC-01) gives the untrimmed call's logits bit for bit, in plain and pair calls, that a layer
// walk of two chunks, trimmed or not, gives the chunk-major calls', and that a trimmed walk of two
// MoE groups whose earlier group's last layer runs K/V-only (ZC-01) gives the walk's logits and every
// state byte with that layer whole (check_trim_last_layer).
// TOKENS is a comma-separated id list, or @FILE holding ids separated by commas or whitespace; the
// options after a TOKENS apply to it. With --dump-logits the test scores the text teacher-forced
// instead: it prefills it in chunks of N (default 256) with FP32 logits at every position, writes
// them in Strata's --dump-logits layout (int32 vocabulary, int32 rows, then one FP32 row per
// position) and prints the perplexity. With --dump-from P only positions from P on are written and
// scored (long texts: the logits of every position would not fit on disk). Several such texts are
// scored in order with one model load. --expert-b16-prompt, anywhere, runs the dump's prefill calls on the
// 16-bit experts' prompt class (ForwardFastPaths::expert_b16_prompt), as an Engine whose routed experts stay
// resident runs them on the default route without expert-a4-residual-3: the reference
// infernix_qwen4_score_real_test judges such an Engine against (the experts are still read from the pinned bank; where they live changes no arithmetic).
// --rope-yarn-factor F, anywhere, loads the model with that text
// YaRN factor (contexts up to the native positions times F); --expert-a4-activations, anywhere, runs
// the routed experts of FP4-Local or Qwen4-35B-A3B with 4-bit activations; and
// --stream-experts, anywhere, leaves the expert banks in the artifact and reads each layer's records
// into a pinned buffer before the layer runs (artifacts whose experts exceed the pinned ceiling, such
// as the FP8 import; not with --cpu-columns); --pack-bf16, anywhere, packs the BF16 matrices to bf16_p12 at load as
// the Engine does (its skinny route, up to 8 columns, gives the BF16 route's bits: a short TOKENS compares exactly).
// Otherwise the test prefills all but the last token as one chunk,
// then decodes the last token twice in one batch (two sequences with identical histories), and
// checks that both decode rows equal each other bit for bit and agree with a single prefill of
// every token at the last position. It writes the prefill logits of the last position (FP32) for
// comparison with the reference.

#include "real_test_env.h"
#include "artifact/reader.h"
#include "kv_cache_storage.h"
#include "core/device.h"
#include "core/host_memory.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"
#include "core/paged_kv_cache.h"
#include "core/paged_kv_storage.h"
#include "models/qwen4/execution/forward.h"
#include "models/qwen4/execution/parameters.h"
#include "models/qwen4/frontend/ngram_hash.h"
#include "models/qwen4/load.h"
#include "models/qwen4/program/fast_paths.h"
#include "models/qwen4/program/prefix/state_image.h"
#include "models/qwen4/program/ngram_volume.h"
#include "models/qwen4/program/rope_positions.h"
#include "infernix/ops/hyper_connection.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix/ops/screened_head.h"
#include "ops/offloaded_sparse_moe/cpu/miss_service.h"
#include "ops/qsa/qsa_select.h"
#include "runtime/expert_offload/expert_bank.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

using namespace infernix;
namespace q4 = infernix::models::qwen4;

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e)); }
}

std::vector<std::int32_t> parse_tokens(const std::string& argument) {
    std::string text = argument;
    if (!text.empty() && text.front() == '@') {
        std::ifstream file(text.substr(1));
        if (!file) { throw std::invalid_argument("cannot read " + text.substr(1)); }
        text.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    }
    for (char& ch : text) {
        if (ch == ',' || ch == '\n' || ch == '\r' || ch == '\t') { ch = ' '; }
    }
    std::vector<std::int32_t> out;
    std::stringstream stream(text);
    std::int32_t id = 0;
    while (stream >> id) { out.push_back(id); }
    return out;
}

// Host memory after each stage: the pinned weights are the bulk; the rest should stay small.
void print_memory(const char* stage) {
    constexpr double gib = 1073741824.0;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX counters{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
                                sizeof(counters))) {
        std::printf("[memory] %s: private %.2f GiB, working set %.2f GiB, system available %.2f GiB\n", stage,
                    counters.PrivateUsage / gib, counters.WorkingSetSize / gib, host_memory_snapshot().available_physical / gib);
        return;
    }
#endif
    std::printf("[memory] %s: system available %.2f GiB\n", stage, host_memory_snapshot().available_physical / gib);
}

double seconds_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

// --stream-experts: the banks stay in the artifact (LoadOptions::stream_experts; an FP8 import's 120 GB of
// experts exceed the pinned ceiling). Before each layer runs, all of that layer's records are read into
// one pinned, mapped buffer, which every layer's host-record table points into, and the Forward reads them
// zero-copy as it does from the RAM tier.
class StreamedExperts {
public:
    StreamedExperts(const q4::ExpertStore& store, const q4::execution::Parameters& parameters)
        : store_(store), experts_(store.experts()) {
        for (std::uint32_t l = 0; l < store.layers(); ++l) {
            if (parameters.layers[l].moe.bank->planes.record_stride != store.record_bytes(l)) {
                throw std::runtime_error("streamed experts: a bank's record stride differs from its store's");
            }
        }
        const std::size_t bytes = static_cast<std::size_t>(experts_) * store.record_bytes();
        check(cudaHostAlloc(reinterpret_cast<void**>(&host_), bytes, cudaHostAllocMapped), "cudaHostAlloc");
        void* mapped = nullptr;
        check(cudaHostGetDevicePointer(&mapped, host_, 0), "cudaHostGetDevicePointer");
        std::vector<const std::uint8_t*> table(static_cast<std::size_t>(store.layers()) * experts_);
        for (std::uint32_t l = 0; l < store.layers(); ++l) {
            for (std::uint32_t e = 0; e < experts_; ++e) {
                table[static_cast<std::size_t>(l) * experts_ + e] =
                    static_cast<const std::uint8_t*>(mapped) + static_cast<std::size_t>(e) * store.record_bytes(l);
            }
        }
        table_ = DeviceBuffer(table.size() * sizeof(void*));
        table_.copy_from_host(table.data(), table.size() * sizeof(void*), 0);
        for (const auto& path : store.files()) {
            files_.emplace_back(path, std::ios::binary);
            if (!files_.back()) { throw std::runtime_error("streamed experts: cannot open " + path.string()); }
        }
    }
    ~StreamedExperts() { cudaFreeHost(host_); }
    StreamedExperts(const StreamedExperts&)            = delete;
    StreamedExperts& operator=(const StreamedExperts&) = delete;

    // Layer l's device table of host-record pointers.
    [[nodiscard]] const std::uint8_t* const* table(std::uint32_t layer) const {
        return static_cast<const std::uint8_t* const*>(table_.p) + static_cast<std::size_t>(layer) * experts_;
    }
    // Reads every record of `layer` into the buffer; the caller has synchronized the device first.
    void load(std::uint32_t layer) {
        for (std::uint32_t e = 0; e < experts_; ++e) {
            std::uint8_t* record = host_ + static_cast<std::size_t>(e) * store_.record_bytes(layer);
            for (const auto& segment : store_.segments(layer, e)) {
                auto& file = files_.at(segment.file);
                file.seekg(static_cast<std::streamoff>(segment.offset));
                file.read(reinterpret_cast<char*>(record + segment.at), segment.bytes);
                if (!file) { throw std::runtime_error("streamed experts: short read"); }
            }
        }
    }

private:
    const q4::ExpertStore& store_;
    std::uint32_t experts_ = 0;
    std::uint8_t* host_    = nullptr;
    DeviceBuffer table_;
    std::vector<std::ifstream> files_;
};

// Every slot's recurrent state, KV pages for `rows` sequences of up to `context` tokens, and no
// resident experts (every expert is read zero-copy from the pinned bank, or with streamed banks from
// the layer's records read into a pinned buffer before the layer runs).
struct Harness {
    Harness(const q4::execution::Parameters& parameters, DeviceContext& device, std::int32_t context, std::int32_t columns,
            std::int32_t rows, KvCacheStorage storage, q4::execution::ForwardFastPaths fast = {})
        : config(parameters.model.config().text) {
        const auto& c = config;
        LayoutBuilder builder;
        const LinearAttentionStatePoolSpec gdn_spec{
            .layers         = c.gdn_layers,
            .conv_channels  = static_cast<std::int32_t>(c.gdn.conv_channels()),
            .conv_width     = static_cast<std::int32_t>(c.gdn.conv_kernel - 1),
            .value_heads    = static_cast<std::int32_t>(c.gdn.value_heads),
            .value_head_dim = static_cast<std::int32_t>(c.gdn.value_head_dim),
            .key_head_dim   = static_cast<std::int32_t>(c.gdn.key_head_dim),
            .slot_count     = rows,
        };
        const auto gdn_layout = plan_linear_attention_state_pool(builder, gdn_spec);
        state_bytes           = builder.finish(256);
        state_backing         = DeviceBuffer(state_bytes);
        state_backing.fill(0);
        gdn = std::make_unique<LinearAttentionStatePool>(DeviceSpan{state_backing.p, state_backing.bytes},
                                                         gdn_layout);

        const std::int32_t width = static_cast<std::int32_t>(c.residual_width());
        const std::int32_t span  = static_cast<std::int32_t>(c.ple.conv_span());
        ple_backing = DeviceBuffer(static_cast<std::size_t>(width) * span * rows * 2);
        ple_backing.fill(0);
        const std::int32_t di = static_cast<std::int32_t>(c.qsa.index_head_dim);
        const std::int32_t r  = static_cast<std::int32_t>(c.qsa.compress_ratio);
        tails_backing = DeviceBuffer(static_cast<std::size_t>(c.attention_layers) * di * (r - 1) * rows * 2);
        tails_backing.fill(0);

        const auto layout = paged_kv_storage_layout(storage, static_cast<std::int32_t>(c.attention.head_dim));
        KVPageGeometry geometry;
        for (std::uint32_t l = 0; l < c.attention_layers; ++l) {
            const auto kv_heads = static_cast<std::int32_t>(c.attention.kv_heads);
            geometry.planes.push_back({layout.key.data_dtype, layout.key.data_leading_extent, kv_heads});
            if (layout.key.has_scale()) {
                geometry.planes.push_back({layout.key.scale_dtype, layout.key.scale_leading_extent, kv_heads});
            }
            geometry.planes.push_back({layout.value.data_dtype, layout.value.data_leading_extent, kv_heads});
            if (layout.value.has_scale()) {
                geometry.planes.push_back({layout.value.scale_dtype, layout.value.scale_leading_extent, kv_heads});
            }
            geometry.planes.push_back({DType::BF16, di / r, 1});
        }
        pages_per_row = (context + kPagedKVPageSize - 1) / kPagedKVPageSize;
        LayoutBuilder kv_builder;
        const auto pool_layout = plan_device_kv_page_pool(
            kv_builder, {.page_group_count = static_cast<std::uint32_t>(pages_per_row * rows), .geometry = geometry});
        const auto table_layout = plan_kv_execution_tables(
            kv_builder, {.logical_page_capacity = static_cast<std::uint32_t>(pages_per_row), .table_rows = rows});
        kv_backing = DeviceBuffer(kv_builder.finish(256));
        kv_backing.fill(0);
        pool   = std::make_unique<DeviceKVPagePool>(DeviceSpan{kv_backing.p, kv_backing.bytes}, pool_layout);
        tables = std::make_unique<KVExecutionTablePool>(DeviceSpan{kv_backing.p, kv_backing.bytes}, table_layout,
                                                        *pool);
        for (std::int32_t row = 0; row < rows; ++row) {
            auto reservation = pool->reserve(static_cast<std::uint32_t>(pages_per_row));
            if (!reservation) { throw std::runtime_error("KV pool too small"); }
            std::vector<DeviceKVPageLease> pages;
            pages.reserve(static_cast<std::size_t>(pages_per_row));
            pool->materialize(*reservation, static_cast<std::uint32_t>(pages_per_row), pages);
            row_leases.push_back(tables->acquire(row));
            tables->publish(row_leases.back().handle(), 0, pages, device.stream);
            page_leases.push_back(std::move(pages));
            reservations.push_back(std::move(*reservation));
        }
        device.synchronize();

        frames_backing = DeviceBuffer(sizeof(std::int32_t) * c.moe.experts * c.num_hidden_layers);
        frames_backing.fill(0xFF); // -1: every expert served from the pinned host bank

        q4::execution::ForwardState state;
        state.gdn      = gdn.get();
        state.ple_conv = Tensor(ple_backing.p, DType::BF16, {width, span, rows});
        for (std::uint32_t l = 0; l < c.attention_layers; ++l) {
            state.qsa_tails.push_back(Tensor(static_cast<std::byte*>(tails_backing.p) +
                                                 static_cast<std::size_t>(l) * di * (r - 1) * rows * 2,
                                             DType::BF16, {di, r - 1, rows}));
        }
        // k4v2: the exact window of every attention layer and row, zeroed (no tag matches).
        window_geometry = q4::prefix::kv_window_geometry(c, storage, false, static_cast<std::uint32_t>(rows));
        if (window_geometry.present()) {
            window_backing = DeviceBuffer(window_geometry.bytes());
            window_backing.fill(0);
        }
        q4::execution::ForwardKV kv;
        kv.block_tables = tables->matrix();
        std::size_t plane   = 0;
        const auto kv_heads = static_cast<std::int32_t>(c.attention.kv_heads);
        for (std::uint32_t l = 0; l < c.attention_layers; ++l) {
            ops::QsaKVLayer layer;
            layer.kv.storage      = storage;
            layer.kv.head_dim     = static_cast<std::int32_t>(c.attention.head_dim);
            layer.kv.num_kv_heads = kv_heads;
            layer.kv.k_pages      = pool->plane(plane++);
            if (layout.key.has_scale()) { layer.kv.k_scale_pages = pool->plane(plane++); }
            layer.kv.v_pages = pool->plane(plane++);
            if (layout.value.has_scale()) { layer.kv.v_scale_pages = pool->plane(plane++); }
            layer.pooled_pages = pool->plane(plane++);
            if (window_geometry.present()) {
                layer.kv.window = q4::prefix::kv_window_view(window_geometry, window_backing.p, l);
            }
            kv.layers.push_back(layer);
        }
        q4::execution::ForwardExperts experts;
        for (std::uint32_t l = 0; l < c.num_hidden_layers; ++l) {
            experts.frames.push_back(static_cast<const std::int32_t*>(frames_backing.p) + l * c.moe.experts);
        }
        if (parameters.model.expert_store()) {
            streamed = std::make_unique<StreamedExperts>(*parameters.model.expert_store(), parameters);
            for (std::uint32_t l = 0; l < c.num_hidden_layers; ++l) { experts.host_tables.push_back(streamed->table(l)); }
        }
        work_capacity = q4::execution::Forward::workspace_bytes(c, columns, context, storage);
        work          = std::make_unique<WorkspaceArena>(work_capacity);
        state_view    = state;
        kv_view       = kv;
        experts_view  = experts;
        forward = std::make_unique<q4::execution::Forward>(parameters, device, *work, std::move(state), std::move(kv),
                                                           std::move(experts), context, fast);
    }

    // Another Forward over the same state, KV and workspace, with other expert sources.
    std::unique_ptr<q4::execution::Forward>
    forward_with(const q4::execution::Parameters& parameters, DeviceContext& device,
                 q4::execution::ForwardExperts sources, std::int32_t context) const {
        return std::make_unique<q4::execution::Forward>(parameters, device, *work, state_view,
                                                        kv_view, std::move(sources), context,
                                                        q4::execution::ForwardFastPaths{});
    }

    const q4::TextConfig& config;
    q4::execution::ForwardState state_view;
    q4::execution::ForwardKV kv_view;
    q4::execution::ForwardExperts experts_view;
    std::size_t state_bytes = 0;
    DeviceBuffer state_backing, ple_backing, tails_backing, kv_backing, frames_backing;
    DeviceBuffer window_backing;
    q4::prefix::KvWindowGeometry window_geometry;
    std::unique_ptr<LinearAttentionStatePool> gdn;
    std::unique_ptr<DeviceKVPagePool> pool;
    std::unique_ptr<KVExecutionTablePool> tables;
    std::vector<DeviceKVPageReservation> reservations;
    std::vector<std::vector<DeviceKVPageLease>> page_leases;
    std::vector<KVExecutionRowLease> row_leases;
    std::int32_t pages_per_row = 0;
    std::size_t work_capacity  = 0;
    std::unique_ptr<WorkspaceArena> work;
    std::unique_ptr<StreamedExperts> streamed; // with streamed banks only
    std::unique_ptr<q4::execution::Forward> forward;
};

// One call of the harness's Forward: run(), or with streamed banks the same steps layer by layer
// (Forward::run's composition, bit for bit), each layer's records read before it runs.
void run_call(Harness& harness, DeviceContext& device, const q4::execution::ForwardBatch& batch, Tensor& logits,
              const q4::execution::ForwardTap* tap = nullptr) {
    if (!harness.streamed) {
        harness.forward->run(batch, logits, tap);
        return;
    }
    auto& forward = *harness.forward;
    const auto& c = harness.config;
    forward.begin_call(batch, &logits);
    DeviceBuffer backing(static_cast<std::size_t>(c.residual_width()) * batch.ids.ne[0] * 2);
    Tensor residual(backing.p, DType::BF16, {static_cast<std::int32_t>(c.residual_width()), batch.ids.ne[0]});
    forward.embed(batch, residual);
    for (std::uint32_t l = 0; l < c.num_hidden_layers; ++l) {
        device.synchronize(); // the previous layer's experts are no longer read
        harness.streamed->load(l);
        forward.layer(l, batch, residual, tap);
    }
    forward.finish(batch, residual, &logits);
    device.synchronize();
}

// Device copies of one call's inputs.
struct Call {
    DeviceBuffer buffer;
    q4::execution::ForwardBatch batch;
    std::vector<std::int32_t> host_slots, host_rows;
};

Call make_call(const q4::TextConfig& c, const q4::NgramVolume& volume, const std::vector<std::vector<std::int32_t>>& histories,
               std::int32_t first, std::int32_t width, std::vector<std::int32_t> slots, std::vector<std::int32_t> rows,
               bool every_column = false) {
    const auto batch = static_cast<std::int32_t>(histories.size());
    const std::int32_t columns = batch * width;
    const q4::NgramHash hash(c.ple.ngram, 0);
    const std::size_t row_bytes = volume.table().row_bytes; // the artifact's table, or a BF16 volume's
    const std::size_t heads     = hash.heads();
    std::vector<std::int32_t> ids, positions, last;
    // Text prompts: RoPE positions equal the index on all three axes.
    std::vector<std::int32_t> rope(3 * static_cast<std::size_t>(columns)), block_rope(3 * static_cast<std::size_t>(batch));
    const q4::LaneRope text;
    std::vector<std::byte> ngram(columns * heads * row_bytes);
    for (std::int32_t b = 0; b < batch; ++b) {
        const auto& history = histories[b];
        std::vector<std::int32_t> padded(c.ple.ngram.ngram_size - 1, c.eos_token_id);
        padded.insert(padded.end(), history.begin(), history.begin() + first + width);
        std::vector<std::uint32_t> row_ids(static_cast<std::size_t>(width) * heads);
        hash.row_ids(padded, static_cast<std::size_t>(width), row_ids.data());
        volume.read_rows(row_ids, std::span<std::byte>(ngram).subspan(static_cast<std::size_t>(b) * width * heads * row_bytes,
                                                                    static_cast<std::size_t>(width) * heads * row_bytes));
        for (std::int32_t i = 0; i < width; ++i) {
            ids.push_back(history[first + i]);
            positions.push_back(first + i);
        }
        q4::stage_rope(text, static_cast<std::uint32_t>(first), width, rope, columns, b * width);
        q4::stage_rope_value(q4::block_start_rope(text, static_cast<std::uint32_t>(first), c.qsa.compress_ratio),
                             block_rope, batch, b);
        if (every_column) {
            for (std::int32_t i = 0; i < width; ++i) { last.push_back(b * width + i); }
        } else {
            last.push_back(b * width + width - 1);
        }
    }
    Call call;
    const std::size_t i32 = sizeof(std::int32_t);
    const auto padded_bytes = [](std::size_t n) { return (n + 255) / 256 * 256; };
    const std::size_t bytes = padded_bytes(ids.size() * i32) + padded_bytes(positions.size() * i32) +
                              padded_bytes(rope.size() * i32) + padded_bytes(block_rope.size() * i32) +
                              padded_bytes(slots.size() * i32) + padded_bytes(rows.size() * i32) +
                              padded_bytes(last.size() * i32) + padded_bytes(ngram.size()) + padded_bytes(2);
    call.buffer = DeviceBuffer(bytes);
    auto* base = static_cast<std::byte*>(call.buffer.p);
    std::size_t offset = 0;
    auto put = [&](const void* data, std::size_t n) {
        call.buffer.copy_from_host(data, n, offset);
        void* p = base + offset;
        offset += (n + 255) / 256 * 256;
        return p;
    };
    call.batch.ids        = Tensor(put(ids.data(), ids.size() * i32), DType::I32, {columns});
    call.batch.positions  = Tensor(put(positions.data(), positions.size() * i32), DType::I32, {columns});
    call.batch.rope_positions   = Tensor(put(rope.data(), rope.size() * i32), DType::I32, {columns, 3});
    call.batch.block_start_rope = Tensor(put(block_rope.data(), block_rope.size() * i32), DType::I32, {batch, 3});
    call.batch.slots      = Tensor(put(slots.data(), slots.size() * i32), DType::I32, {batch});
    call.batch.table_rows = Tensor(put(rows.data(), rows.size() * i32), DType::I32, {batch});
    call.batch.logit_columns =
        Tensor(put(last.data(), last.size() * i32), DType::I32, {static_cast<std::int32_t>(last.size())});
    call.batch.ngram_rows = Tensor(put(ngram.data(), ngram.size()), DType::U8,
                                   {static_cast<std::int32_t>(row_bytes), static_cast<std::int32_t>(heads), columns});
    call.batch.ngram_format = volume.table().format;
    // A volume that is not the artifact's own carries its scale, as the Engine passes it (program_setup.cpp,
    // graph_set.cpp): an FP8 volume's per-tensor BF16 scale, an NVFP4 volume's FP32 multiplier (candidates RX-155:
    // without it an FP4-Local table stopped at the first PLE).
    if (const auto scale = volume.table().fp8_scale) {
        call.batch.ngram_scale = Tensor(put(&*scale, sizeof(*scale)), DType::BF16, {1});
    } else if (const auto multiplier = volume.table().nvfp4_scale) {
        call.batch.ngram_scale = Tensor(put(&*multiplier, sizeof(*multiplier)), DType::FP32, {1});
    }
    call.host_slots       = std::move(slots);
    call.host_rows        = std::move(rows);
    call.batch.host_slots = call.host_slots;
    call.batch.host_table_rows = call.host_rows;
    call.batch.batch = batch;
    call.batch.width = width;
    return call;
}

std::vector<float> to_float(const DeviceBuffer& logits, std::size_t count) {
    std::vector<float> out(count);
    logits.copy_to_host(out.data(), count * sizeof(float));
    return out;
}

std::vector<int> top(const std::vector<float>& v, std::size_t offset, std::size_t n, int k) {
    std::vector<int> index(n);
    std::iota(index.begin(), index.end(), 0);
    std::partial_sort(index.begin(), index.begin() + k, index.end(),
                      [&](int a, int b) { return v[offset + a] > v[offset + b]; });
    index.resize(k);
    return index;
}

// The Program CPU-serves the misses of every call of at most kMaxCpuColumns columns (short prompts,
// chunk remainders, forced tokens) and, with the prefill assist (design §19.3.1 P7), the thinnest
// misses of prefill calls up to 255 columns. A CPU-served expert has at most kMaxCpuColumns columns,
// so its output is the same bits on the CPU and the GPU (design §16.2), and so are the call's
// logits. Two sequences run the same prefix, then the last tokens as calls of 1, 2, 5, 8, 24 and 100
// columns, through the Program's MoE configuration (64 staging slots, the prefill overlap stream;
// no resident experts here), one of them with a CPU expert service configured as the Program's
// (decode cap 32, assist cap 256 from 9 columns) as well.
bool check_cpu_columns(const q4::execution::Parameters& parameters, DeviceContext& device,
                       const q4::NgramVolume& volume, const std::vector<std::int32_t>& tokens,
                       std::int32_t context, KvCacheStorage kv) {
    namespace moe               = infernix::ops::offloaded_moe;
    const auto& c               = parameters.model.config().text;
    const auto n                = static_cast<std::int32_t>(tokens.size());
    const std::int32_t widths[] = {1, 2, 5, moe::kMaxCpuColumns, 24, 100};
    const std::int32_t tail     = 1 + 2 + 5 + moe::kMaxCpuColumns + 24 + 100;
    if (n <= tail + moe::kMaxCpuColumns) {
        throw std::invalid_argument("--cpu-columns needs more than 148 tokens");
    }
    const std::int32_t prefix = n - tail;
    Harness harness(parameters, device, context, prefix, 2, kv);
    std::uint64_t record_stride = 0;
    std::vector<moe::CpuMissService::Layer> layers;
    for (const auto& layer : parameters.layers) {
        record_stride = layer.moe.bank->planes.record_stride;
        // As the Program's: a block-FP8 bank's records are read by the ggml route its format names.
        layers.push_back(
            {.records       = reinterpret_cast<const std::uint8_t*>(layer.moe.bank->planes.records),
             .record_stride = record_stride,
             .csf           = layer.moe.bank->planes.records != nullptr ? layer.moe.bank->csf.host : nullptr,
             .scales        = layer.moe.bank->scales.data(),
             .ggml          = infernix::runtime::expert_offload::ggml_format(*layer.moe.bank)});
    }
    constexpr std::int32_t kStagingSlots = 64;
    DeviceBuffer staging(static_cast<std::size_t>(kStagingSlots) * record_stride);
    cudaStream_t overlap = nullptr;
    std::array<cudaEvent_t, 5> events{};
    check(cudaStreamCreateWithFlags(&overlap, cudaStreamNonBlocking), "cudaStreamCreate");
    for (auto& event : events) {
        check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "cudaEventCreate");
    }
    bool ok = true;
    {
        constexpr std::int32_t kAssistColumns = 255;
        moe::CpuMissService service(layers, {.workers      = 6,
                                             .max_jobs     = 32,
                                             .max_columns  = kAssistColumns,
                                             .pcie_divisor = 3,
                                             .wide_from    = moe::kMaxCpuColumns + 1,
                                             .wide_jobs    = moe::kMaxCpuJobs,
                                             .cpus         = {},
                                             .activation   = parameters.layers.front().moe.bank->activation,
                                             .shape        = parameters.layers.front().moe.bank->shape()});
        auto sources           = harness.experts_view;
        sources.staging_base   = static_cast<std::uint8_t*>(staging.p);
        sources.staging_slots  = kStagingSlots;
        sources.overlap_stream = overlap;
        sources.overlap_events = events;
        const auto gpu         = harness.forward_with(parameters, device, sources, context);
        for (std::uint32_t l = 0; l < c.num_hidden_layers; ++l) {
            sources.cpu.push_back(service.channel(static_cast<int>(l)));
        }
        const auto cpu   = harness.forward_with(parameters, device, sources, context);
        const auto vocab = static_cast<std::int32_t>(c.vocab_size);
        DeviceBuffer logits(static_cast<std::size_t>(vocab) * moe::kMaxCpuColumns * sizeof(float));
        const auto run = [&](q4::execution::Forward& forward, std::int32_t slot, std::int32_t first,
                             std::int32_t width) {
            const bool every = width <= moe::kMaxCpuColumns;
            auto call        = make_call(c, volume, {tokens}, first, width, {slot}, {slot}, every);
            Tensor out(logits.p, DType::FP32, {vocab, every ? width : 1});
            forward.run(call.batch, out);
            device.synchronize();
            return to_float(logits, static_cast<std::size_t>(vocab) * (every ? width : 1));
        };
        (void)run(*gpu, 0, 0, prefix);
        (void)run(*cpu, 1, 0, prefix);
        if (prefix > kAssistColumns && service.served_experts() != 0) {
            std::printf("FAIL: a %d-column call reached the CPU service\n", prefix);
            ok = false;
        }
        std::int32_t first = prefix;
        for (const std::int32_t width : widths) {
            const auto before   = service.served_experts();
            const auto expected = run(*gpu, 0, first, width);
            const auto served   = run(*cpu, 1, first, width);
            const auto experts  = service.served_experts() - before;
            const bool same     = expected == served;
            std::printf("%d-column call at position %d: %llu experts CPU-served, logits %s the GPU "
                        "route's\n",
                        width, first, static_cast<unsigned long long>(experts),
                        same ? "equal" : "DIFFER FROM");
            ok = ok && same && experts > 0;
            first += width;
        }
    }
    for (auto event : events) { cudaEventDestroy(event); }
    cudaStreamDestroy(overlap);
    std::printf(ok ? "CPU-served calls equal the GPU route bit for bit\n"
                   : "FAIL: CPU-served calls differ from the GPU route\n");
    return ok;
}

// A layer walk of two chunks as ProgramImpl::walk_step / walk_moe run it (prefill_walk.cpp), on Forward's public steps:
// each chunk's embedding and every layer's mixer chunk by chunk, every layer's MoE once over both chunks, the last
// layer's over the last chunk's trailing columns when `trim` (its dense shared expert and its experts' routes over both
// chunks, as the untrimmed walk's MoE runs them); the last chunk's logits.
std::vector<float> walk_logits(const q4::execution::Parameters& parameters, DeviceContext& device,
                               const q4::NgramVolume& volume, const std::vector<std::int32_t>& tokens, KvCacheStorage kv,
                               q4::execution::ForwardFastPaths fast, std::int32_t w0, std::int32_t w1, bool trim,
                               std::int32_t& kept) {
    const auto& c     = parameters.model.config().text;
    const auto vocab  = static_cast<std::int32_t>(c.vocab_size);
    const std::int32_t W = w0 + w1, H = static_cast<std::int32_t>(c.hidden_size);
    const auto S = static_cast<std::int32_t>(c.hc.streams), R = static_cast<std::int32_t>(c.residual_width());
    Harness harness(parameters, device, std::max<std::int32_t>(256, (W + 63) / 64 * 64), W, 1, kv, fast);
    auto& f    = *harness.forward;
    auto call0 = make_call(c, volume, {tokens}, 0, w0, {0}, {0});
    auto call1 = make_call(c, volume, {tokens}, w0, w1, {0}, {0});
    call1.batch.trim_last_layer = trim;
    DeviceBuffer residual_buffer(2ULL * R * W), xm_buffer(2ULL * H * W), inject_buffer(4ULL * S * W);
    Tensor residual(residual_buffer.p, DType::BF16, {R, W}), xm(xm_buffer.p, DType::BF16, {H, W});
    Tensor inject(inject_buffer.p, DType::FP32, {S, W});
    Tensor residual0 = residual.slice(1, 0, w0), residual1 = residual.slice(1, w0, w1);
    Tensor xm0 = xm.slice(1, 0, w0), xm1 = xm.slice(1, w0, w1);
    Tensor inject0 = inject.slice(1, 0, w0), inject1 = inject.slice(1, w0, w1);
    f.begin_call(call0.batch, nullptr);
    f.embed(call0.batch, residual0);
    f.begin_call(call1.batch, nullptr);
    f.embed(call1.batch, residual1);
    const std::uint32_t L       = c.num_hidden_layers;
    kept                        = trim ? f.last_layer_kept(w1) : 0;
    for (std::uint32_t l = 0; l < L; ++l) {
        f.begin_call(call0.batch, nullptr);
        f.layer_mixer(l, call0.batch, residual0, xm0, inject0);
        f.begin_call(call1.batch, nullptr);
        f.layer_mixer(l, call1.batch, residual1, xm1, inject1);
        f.begin_call(call1.batch, nullptr);
        if (l + 1 == L && kept > 0) {
            const Tensor xm_kept     = xm.slice(1, W - kept, kept);
            const Tensor inject_kept = inject.slice(1, W - kept, kept);
            Tensor residual_kept     = residual.slice(1, W - kept, kept);
            f.layer_moe(l, call1.batch, xm_kept, inject_kept, residual_kept, w1, w1 - kept, q4::execution::CallChunks{},
                        q4::execution::TrimmedCall{.shared = &xm, .routes = &xm});
        } else {
            f.layer_moe(l, call1.batch, xm, inject, residual, w1);
        }
    }
    DeviceBuffer logits(static_cast<std::size_t>(vocab) * sizeof(float));
    Tensor out(logits.p, DType::FP32, {vocab, 1});
    f.begin_call(call1.batch, &out);
    f.finish(call1.batch, residual1, &out);
    device.synchronize();
    return to_float(logits, static_cast<std::size_t>(vocab));
}

// Every state byte a harness holds: its KV pool and tables, QSA tails, GDN state, PLE history and k4v2 window.
std::vector<std::uint8_t> harness_state(const Harness& harness) {
    std::vector<std::uint8_t> bytes;
    for (const DeviceBuffer* buffer : {&harness.kv_backing, &harness.tails_backing, &harness.state_backing,
                                       &harness.ple_backing, &harness.window_backing}) {
        const std::size_t at = bytes.size();
        bytes.resize(at + buffer->bytes);
        if (buffer->bytes != 0 && cudaMemcpy(bytes.data() + at, buffer->p, buffer->bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            throw std::runtime_error("state download failed");
        }
    }
    return bytes;
}

// A trimmed layer walk of two MoE groups, one chunk each, as ProgramImpl::walk_enqueue runs it: each layer's mixer and
// MoE for chunk 0, then for chunk 1; the last layer's MoE over chunk 1's trailing columns only (Forward::last_layer_kept,
// TrimmedCall over chunk 1), chunk 0's (an earlier group's) not at all. Chunk 0's last layer runs whole (layer_mixer)
// or K/V-only (`kv_only`: Forward::layer_kv_only, walk_kv_only). Returns chunk 1's logits; `state` receives every
// state byte afterwards.
std::vector<float> walk_groups_logits(const q4::execution::Parameters& parameters, DeviceContext& device,
                                      const q4::NgramVolume& volume, const std::vector<std::int32_t>& tokens,
                                      KvCacheStorage kv, q4::execution::ForwardFastPaths fast, std::int32_t w0,
                                      std::int32_t w1, bool kv_only, std::int32_t& kept,
                                      std::vector<std::uint8_t>& state) {
    const auto& c        = parameters.model.config().text;
    const auto vocab     = static_cast<std::int32_t>(c.vocab_size);
    const std::int32_t W = w0 + w1, H = static_cast<std::int32_t>(c.hidden_size);
    const auto S = static_cast<std::int32_t>(c.hc.streams), R = static_cast<std::int32_t>(c.residual_width());
    Harness harness(parameters, device, std::max<std::int32_t>(256, (W + 63) / 64 * 64), W, 1, kv, fast);
    auto& f    = *harness.forward;
    auto call0 = make_call(c, volume, {tokens}, 0, w0, {0}, {0});
    auto call1 = make_call(c, volume, {tokens}, w0, w1, {0}, {0});
    call1.batch.trim_last_layer = true;
    DeviceBuffer residual_buffer(2ULL * R * W), xm_buffer(2ULL * H * W), inject_buffer(4ULL * S * W);
    Tensor residual(residual_buffer.p, DType::BF16, {R, W}), xm(xm_buffer.p, DType::BF16, {H, W});
    Tensor inject(inject_buffer.p, DType::FP32, {S, W});
    Tensor residual0 = residual.slice(1, 0, w0), residual1 = residual.slice(1, w0, w1);
    Tensor xm0 = xm.slice(1, 0, w0), xm1 = xm.slice(1, w0, w1);
    Tensor inject0 = inject.slice(1, 0, w0), inject1 = inject.slice(1, w0, w1);
    f.begin_call(call0.batch, nullptr);
    f.embed(call0.batch, residual0);
    f.begin_call(call1.batch, nullptr);
    f.embed(call1.batch, residual1);
    const std::uint32_t L = c.num_hidden_layers;
    kept                  = f.last_layer_kept(w1);
    if (kept == 0) { throw std::invalid_argument("walk_groups_logits: the last layer does not trim"); }
    for (std::uint32_t l = 0; l < L; ++l) {
        const bool last = l + 1 == L;
        f.begin_call(call0.batch, nullptr);
        if (last && kv_only) {
            f.layer_kv_only(l, call0.batch, residual0, inject0);
        } else {
            f.layer_mixer(l, call0.batch, residual0, xm0, inject0);
        }
        if (!last) {
            f.begin_call(call0.batch, nullptr);
            f.layer_moe(l, call0.batch, xm0, inject0, residual0, w0);
        }
        f.begin_call(call1.batch, nullptr);
        f.layer_mixer(l, call1.batch, residual1, xm1, inject1);
        f.begin_call(call1.batch, nullptr);
        if (last) {
            const Tensor xm_kept     = xm1.slice(1, w1 - kept, kept);
            const Tensor inject_kept = inject1.slice(1, w1 - kept, kept);
            Tensor residual_kept     = residual1.slice(1, w1 - kept, kept);
            f.layer_moe(l, call1.batch, xm_kept, inject_kept, residual_kept, w1, w1 - kept, q4::execution::CallChunks{},
                        q4::execution::TrimmedCall{.shared = &xm1, .routes = &xm1});
        } else {
            f.layer_moe(l, call1.batch, xm1, inject1, residual1, w1);
        }
    }
    DeviceBuffer logits(static_cast<std::size_t>(vocab) * sizeof(float));
    Tensor out(logits.p, DType::FP32, {vocab, 1});
    f.begin_call(call1.batch, &out);
    f.finish(call1.batch, residual1, &out);
    device.synchronize();
    state = harness_state(harness);
    return to_float(logits, static_cast<std::size_t>(vocab));
}

// --trim-last-layer: YC-01's trim (ForwardBatch::trim_last_layer: a prefill's last layer runs its router, routed
// experts and combine over the trailing columns alone, Forward::last_layer_kept, and its dense shared expert over the
// whole call) gives the logit column the untrimmed call's bits. Prefills of 9 to 16,384 columns of the text, and pair
// calls (run_split) whose tail trims (each on a fresh harness), trimmed and untrimmed, with router-mma off and on (on,
// a call of 256 columns or more keeps 256), on the exact routes: the logits compared bit for bit. Each line prints
// the kept columns (0: nothing trims, so the line holds trivially).
// With `selected` (--default-fast-paths: the artifact's default fast paths at this KV storage, as a server runs them),
// the same comparisons run once on those paths' Forward flags instead of on the exact routes with router-mma off and on.
bool check_trim_last_layer(const q4::execution::Parameters& parameters, DeviceContext& device,
                           const q4::NgramVolume& volume, const std::vector<std::int32_t>& tokens, KvCacheStorage kv,
                           std::optional<q4::execution::ForwardFastPaths> selected = std::nullopt) {
    const auto& c     = parameters.model.config().text;
    const auto n      = static_cast<std::int32_t>(tokens.size());
    const auto vocab  = static_cast<std::int32_t>(c.vocab_size);
    bool ok           = true;
    int compared      = 0;
    const auto compare = [&](const std::string& label, const std::vector<float> (&rows)[2], std::int32_t kept) {
        std::int32_t differing = 0;
        double largest         = 0.0;
        for (std::int32_t v = 0; v < vocab; ++v) {
            if (std::memcmp(&rows[0][v], &rows[1][v], sizeof(float)) != 0) {
                ++differing;
                largest = std::max(largest, std::fabs(static_cast<double>(rows[0][v]) - rows[1][v]));
            }
        }
        std::printf("%s (%d kept): trimmed logits %s (%d of %d differ, largest %.3g)\n", label.c_str(), kept,
                    differing == 0 ? "equal" : "DIFFER", differing, vocab, largest);
        ok = ok && differing == 0;
        ++compared;
    };
    if (selected) {
        // Engagement: the selected paths must change a wide call's untrimmed logits against the exact routes, or the
        // comparisons below say nothing about them. Repeat: the selected paths' untrimmed call, run again on a fresh
        // harness, must give the same bits, or trimmed against untrimmed has no oracle on these paths.
        for (const std::int32_t width : {std::min<std::int32_t>(n, 1000), std::min<std::int32_t>(n, 4096)}) {
            const std::int32_t context = std::max<std::int32_t>(256, (width + 63) / 64 * 64);
            std::vector<float> rows[3];
            for (const int which : {0, 1, 2}) {
                Harness harness(parameters, device, context, width, 1, kv,
                                which == 0 ? q4::execution::ForwardFastPaths{} : *selected);
                auto call = make_call(c, volume, {tokens}, 0, width, {0}, {0});
                DeviceBuffer logits(static_cast<std::size_t>(vocab) * sizeof(float));
                Tensor out(logits.p, DType::FP32, {vocab, 1});
                harness.forward->run(call.batch, out);
                device.synchronize();
                rows[which] = to_float(logits, static_cast<std::size_t>(vocab));
            }
            std::int32_t engaged = 0, repeat = 0;
            for (std::int32_t v = 0; v < vocab; ++v) {
                engaged += std::memcmp(&rows[0][v], &rows[1][v], sizeof(float)) != 0;
                repeat += std::memcmp(&rows[1][v], &rows[2][v], sizeof(float)) != 0;
            }
            std::printf("default fast paths %s at %d columns: %d of %d untrimmed logits differ from the exact routes'\n",
                        engaged != 0 ? "ENGAGED" : "NOT ENGAGED (equal to the exact routes)", width, engaged, vocab);
            std::printf("default fast paths, %d columns run twice: %s (%d of %d differ)\n", width,
                        repeat == 0 ? "repeatable" : "NOT REPEATABLE", repeat, vocab);
            ok = ok && repeat == 0;
        }
    }
    for (const bool router_mma : {false, true}) {
        if (selected && router_mma) { break; }
        q4::execution::ForwardFastPaths fast{};
        fast.router_mma = router_mma;
        std::string mode = std::string("router-mma ") + (router_mma ? "on" : "off");
        if (selected) {
            fast = *selected;
            mode = std::string("default fast paths (router-mma ") + (fast.router_mma ? "on)" : "off)");
        }
        // Both sides of every width where a route of the last layer's MoE may change, to the default prefill chunk.
        for (const std::int32_t width : {9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 32, 33, 64, 65, 96, 97, 128, 129, 200, 255,
                                         256, 257, 300, 512, 1000, 4096, 16384}) {
            if (width > n) { continue; }
            const std::int32_t context = std::max<std::int32_t>(256, (width + 63) / 64 * 64);
            std::vector<float> rows[2];
            std::int32_t kept = 0; // the trimmed call's (0: the last layer runs whole, so the check holds trivially)
            // On the selected paths the untrimmed call taps its routes (a tap leaves the routing, the experts and their
            // routes as they are): how many of the call's columns chose each of the last column's experts, the entry
            // counts that send a job to an expert's wide route (more than 8).
            const auto K = static_cast<std::int32_t>(c.moe.top_k), L = static_cast<std::int32_t>(c.num_hidden_layers);
            DeviceBuffer route_buffer(selected ? static_cast<std::size_t>(L) * K * width * sizeof(std::int32_t) : 0);
            std::vector<Tensor> route_taps;
            for (std::int32_t l = 0; selected && l < L; ++l) {
                route_taps.emplace_back(static_cast<std::byte*>(route_buffer.p) +
                                            static_cast<std::size_t>(l) * K * width * sizeof(std::int32_t),
                                        DType::I32, std::initializer_list<std::int32_t>{K, width});
            }
            q4::execution::ForwardTap route_tap{};
            route_tap.routes = &route_taps;
            for (const int trim : {0, 1}) {
                Harness harness(parameters, device, context, width, 1, kv, fast);
                if (trim == 1) { kept = harness.forward->last_layer_kept(width); }
                auto call                  = make_call(c, volume, {tokens}, 0, width, {0}, {0});
                call.batch.trim_last_layer = trim == 1;
                DeviceBuffer logits(static_cast<std::size_t>(vocab) * sizeof(float));
                Tensor out(logits.p, DType::FP32, {vocab, 1});
                harness.forward->run(call.batch, out, selected && trim == 0 ? &route_tap : nullptr);
                device.synchronize();
                rows[trim] = to_float(logits, static_cast<std::size_t>(vocab));
            }
            if (selected) {
                std::vector<std::int32_t> ids(static_cast<std::size_t>(K) * width);
                if (cudaMemcpy(ids.data(), route_taps.back().data, ids.size() * sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost) != cudaSuccess) {
                    throw std::runtime_error("route tap download failed");
                }
                std::vector<std::int32_t> count(static_cast<std::size_t>(c.moe.experts), 0);
                for (const std::int32_t e : ids) { ++count.at(static_cast<std::size_t>(e)); }
                std::string counts;
                int wide = 0;
                for (std::int32_t k = 0; k < K; ++k) {
                    const std::int32_t e = ids[static_cast<std::size_t>(width - 1) * K + k];
                    counts += (k == 0 ? "" : " ") + std::to_string(count[static_cast<std::size_t>(e)]);
                    wide += count[static_cast<std::size_t>(e)] > 8;
                }
                std::printf("%s, %d columns: the last column's experts hold %s of the call's columns (%d of %d more "
                            "than 8)\n", mode.c_str(), width, counts.c_str(), wide, K);
            }
            compare(mode + ", " + std::to_string(width) + " columns", rows, kept);
        }
        // Pair calls (the zero-split tap): a head chunk, then a tail that trims as its own call would; the tail's
        // dense shared expert runs over the tail alone.
        for (const auto [head, tail] : {std::pair{95, 5}, std::pair{500, 17}, std::pair{1000, 200}, std::pair{3000, 300}}) {
            if (head + tail > n) { continue; }
            const std::int32_t context = std::max<std::int32_t>(256, (head + tail + 63) / 64 * 64);
            std::vector<float> rows[2];
            std::int32_t kept = 0;
            for (const int trim : {0, 1}) {
                Harness harness(parameters, device, context, head + tail, 1, kv, fast);
                if (trim == 1) { kept = harness.forward->last_layer_kept(tail); }
                auto head_call                  = make_call(c, volume, {tokens}, 0, head, {0}, {0});
                auto tail_call                  = make_call(c, volume, {tokens}, head, tail, {0}, {0});
                tail_call.batch.trim_last_layer = trim == 1;
                DeviceBuffer logits(static_cast<std::size_t>(vocab) * sizeof(float));
                Tensor out(logits.p, DType::FP32, {vocab, 1});
                harness.forward->run_split(head_call.batch, tail_call.batch, out, Tensor{}, [](std::uint32_t) {});
                device.synchronize();
                rows[trim] = to_float(logits, static_cast<std::size_t>(vocab));
            }
            compare(mode + ", pair " + std::to_string(head) + " + " + std::to_string(tail) + " columns", rows, kept);
        }
        // Layer walks of two chunks against the chunk-major calls: untrimmed (every layer's MoE once over both chunks)
        // and with the last layer trimmed.
        for (const auto [w0, w1] : {std::pair{1024, 1000}, std::pair{4096, 300}, std::pair{3072, 4096}}) {
            if (w0 + w1 > n) { continue; }
            std::vector<float> chunk_major;
            {
                Harness harness(parameters, device, std::max<std::int32_t>(256, (w0 + w1 + 63) / 64 * 64), w0 + w1, 1, kv,
                                fast);
                auto call0 = make_call(c, volume, {tokens}, 0, w0, {0}, {0});
                auto call1 = make_call(c, volume, {tokens}, w0, w1, {0}, {0});
                DeviceBuffer logits(static_cast<std::size_t>(vocab) * sizeof(float));
                Tensor out(logits.p, DType::FP32, {vocab, 1});
                harness.forward->run(call0.batch, out);
                harness.forward->run(call1.batch, out);
                device.synchronize();
                chunk_major = to_float(logits, static_cast<std::size_t>(vocab));
            }
            const std::string label = mode + ", walk " + std::to_string(w0) + " + " + std::to_string(w1) + " columns";
            std::int32_t kept = 0;
            if (selected) {
                // Fast paths such as ggml-bf16-prefill route by how the walk groups its chunks, so a walk need not give
                // the chunk-major calls' bits (printed only); the trim must still give the untrimmed walk's.
                std::int32_t whole = 0;
                std::vector<float> walk = walk_logits(parameters, device, volume, tokens, kv, fast, w0, w1, false, whole);
                std::int32_t differing = 0;
                for (std::int32_t v = 0; v < vocab; ++v) {
                    differing += std::memcmp(&walk[v], &chunk_major[v], sizeof(float)) != 0;
                }
                std::printf("%s: the walk against chunk-major (information): %d of %d differ\n", label.c_str(), differing,
                            vocab);
                std::vector<float> rows[2] = {walk, walk_logits(parameters, device, volume, tokens, kv, fast, w0, w1, true,
                                                                kept)};
                compare(label + ", last layer trimmed, against the untrimmed walk", rows, kept);
                continue;
            }
            for (const bool trim : {false, true}) {
                std::vector<float> rows[2] = {chunk_major, walk_logits(parameters, device, volume, tokens, kv, fast, w0,
                                                                       w1, trim, kept)};
                compare(label + (trim ? ", last layer trimmed, against chunk-major" : ", against chunk-major"), rows,
                        kept);
            }
        }
        // ZC-01: a trimmed walk of two MoE groups whose earlier group's last layer runs K/V-only
        // (Forward::layer_kv_only) against the same walk with that layer whole: the logits and every state byte
        // (the KV pages, QSA tails, GDN state, PLE history, k4v2 window) equal.
        for (const auto [w0, w1] : {std::pair{1024, 1000}, std::pair{4096, 300}, std::pair{3072, 4096}}) {
            if (w0 + w1 > n) { continue; }
            if (c.layer_types.back() == q4::MixerKind::Gdn) { break; }
            std::vector<std::uint8_t> states[2];
            std::int32_t kept          = 0;
            std::vector<float> rows[2] = {
                walk_groups_logits(parameters, device, volume, tokens, kv, fast, w0, w1, false, kept, states[0]),
                walk_groups_logits(parameters, device, volume, tokens, kv, fast, w0, w1, true, kept, states[1])};
            const std::string label =
                mode + ", walk of two groups " + std::to_string(w0) + " + " + std::to_string(w1) + " columns";
            compare(label + ", earlier group's last layer K/V-only, against whole", rows, kept);
            std::size_t differing = 0;
            const bool sized      = states[0].size() == states[1].size();
            for (std::size_t i = 0; sized && i < states[0].size(); ++i) { differing += states[0][i] != states[1][i]; }
            std::printf("%s: state bytes %s (%zu of %zu differ)\n", label.c_str(),
                        sized && differing == 0 ? "equal" : "DIFFER", differing, states[0].size());
            ok = ok && sized && differing == 0;
        }
    }
    if (compared == 0) { throw std::invalid_argument("--trim-last-layer needs at least 9 tokens"); }
    std::printf(ok ? "trimmed last layers give the untrimmed logits bit for bit\n"
                   : "FAIL: a trimmed last layer changes the logits\n");
    return ok;
}

// --decode-widths: the last token decoded in batches of 1..8 identical sequences (after identical
// prefills) must give every row the solo row's bits in every block's residual, routes, mixer and
// MoE inputs and outputs, and logits (the Forward's share of the exact route's request invariance);
// prints the first block and tap that differs per width.
bool check_decode_widths(const q4::execution::Parameters& parameters, DeviceContext& device,
                         const q4::NgramVolume& volume, const std::vector<std::int32_t>& tokens,
                         std::int32_t context, KvCacheStorage kv) {
    const auto& c        = parameters.model.config().text;
    const auto n         = static_cast<std::int32_t>(tokens.size());
    const auto blocks    = static_cast<std::size_t>(c.num_hidden_layers);
    const auto W         = static_cast<std::int32_t>(c.residual_width());
    const auto K         = static_cast<std::int32_t>(c.moe.top_k);
    const auto H         = static_cast<std::int32_t>(c.hidden_size);
    const auto vocab     = static_cast<std::size_t>(c.vocab_size);
    constexpr int kMaxWidth = 8;
    // Per block: residual [W], routes [K] (as 2-byte halves), four io taps [H]: one column's values.
    const std::size_t column_words = static_cast<std::size_t>(W) + 2 * K + 4 * static_cast<std::size_t>(H);
    std::vector<std::vector<std::uint16_t>> solo; // [block] one column
    std::vector<float> solo_logits;
    bool ok = true;
    for (std::int32_t width = 1; width <= kMaxWidth; ++width) {
        Harness harness(parameters, device, context, n, width, kv);
        DeviceBuffer logits(vocab * width * sizeof(float));
        for (std::int32_t slot = 0; slot < width; ++slot) {
            auto head = make_call(c, volume, {tokens}, 0, n - 1, {slot}, {slot});
            Tensor head_logits(logits.p, DType::FP32, {static_cast<std::int32_t>(vocab), 1});
            harness.forward->run(head.batch, head_logits);
        }
        const std::size_t residual_bytes = static_cast<std::size_t>(W) * width * 2;
        const std::size_t route_bytes    = static_cast<std::size_t>(K) * width * 4;
        const std::size_t io_bytes       = static_cast<std::size_t>(H) * width * 2;
        const std::size_t block_bytes    = residual_bytes + route_bytes + 4 * io_bytes;
        DeviceBuffer taps(blocks * block_bytes);
        std::vector<Tensor> residual_taps, route_taps, io_taps[4];
        auto* base = static_cast<std::byte*>(taps.p);
        for (std::size_t b = 0; b < blocks; ++b) {
            std::byte* at = base + b * block_bytes;
            residual_taps.emplace_back(at, DType::BF16, std::initializer_list<std::int32_t>{W, width});
            route_taps.emplace_back(at + residual_bytes, DType::I32, std::initializer_list<std::int32_t>{K, width});
            for (std::size_t kind = 0; kind < 4; ++kind) {
                io_taps[kind].emplace_back(at + residual_bytes + route_bytes + kind * io_bytes, DType::BF16,
                                           std::initializer_list<std::int32_t>{H, width});
            }
        }
        q4::execution::ForwardTap tap{&residual_taps, &route_taps, &io_taps[0], &io_taps[1], &io_taps[2], &io_taps[3]};
        std::vector<std::int32_t> slots(static_cast<std::size_t>(width));
        std::iota(slots.begin(), slots.end(), 0);
        auto step = make_call(c, volume, std::vector<std::vector<std::int32_t>>(static_cast<std::size_t>(width), tokens),
                              n - 1, 1, slots, slots);
        Tensor step_logits(logits.p, DType::FP32, {static_cast<std::int32_t>(vocab), width});
        harness.forward->run(step.batch, step_logits, &tap);
        device.synchronize();
        std::vector<std::byte> host(blocks * block_bytes);
        taps.copy_to_host(host.data(), host.size(), 0);
        const auto all_logits = to_float(logits, vocab * width);
        // Column `col` of block b as one word vector: residual, routes, then the four io taps.
        const auto column = [&](std::size_t b, std::int32_t col) {
            std::vector<std::uint16_t> out(column_words);
            const std::byte* at = host.data() + b * block_bytes;
            std::memcpy(out.data(), at + static_cast<std::size_t>(col) * W * 2, static_cast<std::size_t>(W) * 2);
            std::memcpy(out.data() + W, at + residual_bytes + static_cast<std::size_t>(col) * K * 4,
                        static_cast<std::size_t>(K) * 4);
            for (std::size_t kind = 0; kind < 4; ++kind) {
                std::memcpy(out.data() + W + 2 * K + kind * H,
                            at + residual_bytes + route_bytes + kind * io_bytes + static_cast<std::size_t>(col) * H * 2,
                            static_cast<std::size_t>(H) * 2);
            }
            return out;
        };
        if (width == 1) {
            for (std::size_t b = 0; b < blocks; ++b) { solo.push_back(column(b, 0)); }
            solo_logits.assign(all_logits.begin(), all_logits.begin() + static_cast<std::ptrdiff_t>(vocab));
            std::printf("width 1: reference row recorded\n");
            continue;
        }
        static const char* kTaps[] = {"residual", "routes", "mixer in", "mixer out", "moe in", "moe out"};
        for (std::int32_t col = 0; col < width; ++col) {
            std::string first = "none";
            for (std::size_t b = 0; b < blocks && first == "none"; ++b) {
                const auto got = column(b, col);
                for (std::size_t i = 0; i < column_words; ++i) {
                    if (got[i] != solo[b][i]) {
                        const std::size_t part = i < static_cast<std::size_t>(W)         ? 0
                                                 : i < static_cast<std::size_t>(W + 2 * K) ? 1
                                                                                           : 2 + (i - W - 2 * K) / H;
                        first = "block " + std::to_string(b) + " " + kTaps[part];
                        break;
                    }
                }
            }
            const bool logits_same = std::equal(solo_logits.begin(), solo_logits.end(),
                                                all_logits.begin() + static_cast<std::ptrdiff_t>(col * vocab));
            if (first != "none" || !logits_same) {
                std::printf("width %d row %d: first difference at %s; logits %s\n", width, col, first.c_str(),
                            logits_same ? "equal" : "differ");
                ok = false;
                // Every tap of the first differing block that differs, in the block's own order, with its count of
                // differing words: names the stage that first leaves the solo row's bits.
                if (col == 0) {
                    for (std::size_t b = 0; b < blocks; ++b) {
                        const auto got = column(b, col);
                        std::size_t differing[6] = {};
                        for (std::size_t i = 0; i < column_words; ++i) {
                            if (got[i] == solo[b][i]) { continue; }
                            const std::size_t part = i < static_cast<std::size_t>(W)         ? 0
                                                     : i < static_cast<std::size_t>(W + 2 * K) ? 1
                                                                                               : 2 + (i - W - 2 * K) / H;
                            ++differing[part];
                        }
                        if (std::all_of(std::begin(differing), std::end(differing), [](std::size_t n) { return n == 0; })) {
                            continue;
                        }
                        std::printf("        block %zu:", b);
                        for (const std::size_t part : {std::size_t{2}, std::size_t{3}, std::size_t{4}, std::size_t{1},
                                                       std::size_t{5}, std::size_t{0}}) {
                            std::printf(" %s %zu", kTaps[part], differing[part]);
                        }
                        std::printf("\n");
                        break;
                    }
                }
            }
        }
        std::printf("width %d checked\n", width);
    }
    std::printf(ok ? "every decode width equals the solo row bit for bit\n"
                   : "FAIL: a decode width changes a row's bits\n");
    return ok;
}

// --screened-heads (B-03): the screened heads on the artifact's own heads and 2-bit screens (an artifact
// converted with --proposal --screen-heads), over real hidden states: the final mixer's output at every
// position of TOKENS' prefill. Per position: the screened LM head's argmax (ops::screened_head_logits; the
// screen is a DSpine2 drafter's) against the exact head's, and the screened proposal head's draft and
// four ranks (ops::screened_head_top, the MTP drafter's screened head) against the exact proposal
// head's; the normalizer's error is reported. The policy is the Forward's (margin 5, 64 rows). Fails
// when either agreement is below 99.5 % (Basalt reports 99.93 % for its draft screen).
bool check_screened_heads(const q4::execution::Parameters& parameters, DeviceContext& device,
                          const q4::NgramVolume& volume, const std::vector<std::int32_t>& tokens, std::int32_t context,
                          KvCacheStorage kv) {
    if (!parameters.output_head_screen || !parameters.draft_head.rows || !parameters.draft_head.screen ||
        (parameters.output_head_weight && parameters.output_head_weight->is_ggml())) {
        throw std::invalid_argument("--screened-heads needs the proposal head, both 2-bit screens and a BF16 or Q8 head");
    }
    const auto& c       = parameters.model.config().text;
    const auto n        = static_cast<std::int32_t>(tokens.size());
    const auto W        = static_cast<std::int32_t>(c.residual_width());
    const auto H        = static_cast<std::int32_t>(c.hidden_size);
    const auto V        = static_cast<std::int32_t>(c.vocab_size);
    const auto valid    = static_cast<std::int32_t>(parameters.model.resources().public_token_count);
    const auto& draft   = parameters.draft_head;
    const std::int32_t R = draft.rows->weight.n;
    const ops::ScreenedHeadPolicy policy{.margin = 5.0F, .rescored = 64};
    Harness harness(parameters, device, context, n, 1, kv);
    auto call = make_call(c, volume, {tokens}, 0, n, {0}, {0});
    DeviceBuffer residuals(static_cast<std::size_t>(W) * n * 2);
    call.batch.residual_out = Tensor(residuals.p, DType::BF16, {W, n});
    DeviceBuffer last(static_cast<std::size_t>(V) * 4);
    Tensor last_logits(last.p, DType::FP32, {V, 1});
    run_call(harness, device, call.batch, last_logits);
    device.synchronize();
    // The final mixer over every position, once: both heads read the same hidden states.
    const auto& mixer = parameters.final_mixer;
    const std::size_t mix_bytes = ops::hyper_connection_mix_workspace_capacity_bytes(
        mixer.down.weight, mixer.up.weight, mixer.down.policy, static_cast<std::int32_t>(c.hc.streams),
        static_cast<std::int32_t>(c.hc.rank), n);
    WorkspaceArena work(mix_bytes + ops::screened_head_workspace_bytes(V, ops::kScreenedHeadMaxColumns, policy) + (16ULL << 20));
    DeviceBuffer hidden(static_cast<std::size_t>(H) * n * 2);
    Tensor x(hidden.p, DType::BF16, {H, n});
    {
        auto scope = work.scope();
        ops::hyper_connection_mix(call.batch.residual_out, mixer.norm, mixer.down.weight, mixer.up.weight, mixer.down.policy,
                                  static_cast<std::int32_t>(c.hc.streams), static_cast<std::int32_t>(c.hc.rank),
                                  c.rms_norm_eps, x, nullptr, work, device.stream);
        device.synchronize();
    }
    std::vector<std::int32_t> ids(static_cast<std::size_t>(R));
    check(cudaMemcpy(ids.data(), draft.token_ids.data, ids.size() * 4, cudaMemcpyDeviceToHost), "token ids");
    const auto bf16 = [](float v) {
        std::uint32_t u;
        std::memcpy(&u, &v, 4);
        u = (u + 0x7FFFU + ((u >> 16) & 1U)) & 0xFFFF0000U;
        float out;
        std::memcpy(&out, &u, 4);
        return out;
    };
    // Column t's first k rows of `logits` [rows, cols] by (BF16 value desc, row asc) among [0, limit).
    const auto top = [&](const std::vector<float>& logits, std::int32_t rows, std::int32_t t, std::int32_t limit, int k) {
        std::vector<int> index(static_cast<std::size_t>(limit));
        std::iota(index.begin(), index.end(), 0);
        const float* column = logits.data() + static_cast<std::size_t>(t) * rows;
        std::partial_sort(index.begin(), index.begin() + k, index.end(), [&](int a, int b) {
            const float va = bf16(column[a]), vb = bf16(column[b]);
            return va > vb || (va == vb && a < b);
        });
        index.resize(static_cast<std::size_t>(k));
        return index;
    };
    // The argmax over [0, limit) of column t's BF16 values, the lowest row on ties (ops::argmax's rule).
    const auto argmax = [&](const std::vector<float>& logits, std::int32_t rows, std::int32_t t, std::int32_t limit) {
        const float* column = logits.data() + static_cast<std::size_t>(t) * rows;
        int best            = 0;
        for (int r = 1; r < limit; ++r) {
            if (bf16(column[r]) > bf16(column[best])) { best = r; }
        }
        return best;
    };
    std::int64_t positions = 0, verify_same = 0, draft_same = 0, ranks_same = 0;
    double normalizer_sum = 0.0, normalizer_worst = 0.0;
    DeviceBuffer exact_buffer(static_cast<std::size_t>(V) * ops::kScreenedHeadMaxColumns * 4);
    DeviceBuffer screened_buffer(static_cast<std::size_t>(V) * ops::kScreenedHeadMaxColumns * 4);
    DeviceBuffer outputs(4096);
    for (std::int32_t first = 0; first < n; first += ops::kScreenedHeadMaxColumns) {
        const std::int32_t cols = std::min(ops::kScreenedHeadMaxColumns, n - first);
        const Tensor xs(static_cast<std::byte*>(hidden.p) + static_cast<std::size_t>(first) * H * 2, DType::BF16, {H, cols});
        auto scope = work.scope();
        // The LM head: exact (the text head's projection) against screened.
        Tensor exact(exact_buffer.p, DType::FP32, {V, cols}), screened(screened_buffer.p, DType::FP32, {V, cols});
        if (parameters.output_head_weight) {
            ops::projection_fp32(xs, parameters.output_head_weight->weight, exact, device.stream);
            ops::screened_head_logits(xs, Tensor{}, parameters.output_head_weight->weight, *parameters.output_head_screen, valid,
                                      policy, screened, work, device.stream);
        } else {
            const Tensor* head[] = {&parameters.output_head};
            ops::projection_fp32(xs, head, exact, device.stream);
            ops::screened_head_logits(xs, parameters.output_head, Weight{}, *parameters.output_head_screen, valid, policy,
                                      screened, work, device.stream);
        }
        device.synchronize();
        const auto exact_host    = to_float(exact_buffer, static_cast<std::size_t>(V) * cols);
        const auto screened_host = to_float(screened_buffer, static_cast<std::size_t>(V) * cols);
        // The proposal head: exact logits, and the screened draft (one rank with tokens) and four ranks.
        Tensor proposal(exact_buffer.p, DType::FP32, {R, cols});
        ops::projection_fp32(xs, draft.rows->weight, proposal, device.stream);
        auto* words = static_cast<std::byte*>(outputs.p);
        Tensor rows1(words, DType::I32, {1, cols}), lp1(words + 256, DType::FP32, {1, cols}), drafts(words + 512, DType::I32, {cols});
        Tensor rows4(words + 1024, DType::I32, {4, cols}), lp4(words + 2048, DType::FP32, {4, cols});
        Tensor none;
        ops::screened_head_top(xs, draft.rows->weight, *draft.screen, R, policy, rows1, lp1, draft.token_ids, drafts, work,
                               device.stream);
        ops::screened_head_top(xs, draft.rows->weight, *draft.screen, R, policy, rows4, lp4, none, none, work, device.stream);
        device.synchronize();
        const auto proposal_host = to_float(exact_buffer, static_cast<std::size_t>(R) * cols);
        std::vector<std::int32_t> got_rows4(static_cast<std::size_t>(4) * cols), got_drafts(static_cast<std::size_t>(cols));
        std::vector<float> got_lp1(static_cast<std::size_t>(cols));
        check(cudaMemcpy(got_rows4.data(), rows4.data, got_rows4.size() * 4, cudaMemcpyDeviceToHost), "ranks");
        check(cudaMemcpy(got_drafts.data(), drafts.data, got_drafts.size() * 4, cudaMemcpyDeviceToHost), "drafts");
        check(cudaMemcpy(got_lp1.data(), lp1.data, got_lp1.size() * 4, cudaMemcpyDeviceToHost), "log-probabilities");
        for (std::int32_t t = 0; t < cols; ++t) {
            ++positions;
            verify_same += argmax(exact_host, V, t, valid) == argmax(screened_host, V, t, valid);
            const auto best = top(proposal_host, R, t, R, 4);
            draft_same += got_drafts[t] == ids[best[0]];
            bool ranks = true;
            for (int j = 0; j < 4; ++j) { ranks = ranks && got_rows4[static_cast<std::size_t>(t) * 4 + j] == best[j]; }
            ranks_same += ranks;
            // The normalizer: the draft's log-probability against the exact one over every proposal row.
            const float* column = proposal_host.data() + static_cast<std::size_t>(t) * R;
            double peak = -INFINITY, sum = 0.0;
            for (std::int32_t r = 0; r < R; ++r) { peak = std::max(peak, static_cast<double>(bf16(column[r]))); }
            for (std::int32_t r = 0; r < R; ++r) { sum += std::exp(static_cast<double>(bf16(column[r])) - peak); }
            const double exact_logprob = bf16(column[best[0]]) - (peak + std::log(sum));
            const double error         = std::fabs(static_cast<double>(got_lp1[t]) - exact_logprob);
            normalizer_sum += error;
            normalizer_worst = std::max(normalizer_worst, error);
        }
    }
    const double verify_rate = 100.0 * verify_same / positions, draft_rate = 100.0 * draft_same / positions;
    std::printf("screened heads over %lld positions: LM head argmax same as the exact head %.3f%%; draft same as the "
                "exact proposal head's argmax %.3f%%, all four ranks %.3f%%; draft log-probability error mean %.4f, "
                "worst %.4f nats\n",
                static_cast<long long>(positions), verify_rate, draft_rate, 100.0 * ranks_same / positions,
                normalizer_sum / positions, normalizer_worst);
    const bool ok = verify_rate >= 99.5 && draft_rate >= 99.5;
    std::printf(ok ? "screened heads agree with the exact heads\n" : "FAIL: a screened head disagrees too often\n");
    return ok;
}

// --dspine2-dump DIR: greedy decode of TOKENS (the prompt) for `generate` tokens, writing what a DSpine2 drafter reads at
// every `every`-th decode step (tools/dspine2/reference.py replays it): for anchor position a (the token the step at
// a - 1 produced), the final mixer output at a - 1, the mixer inputs of layers 20/24/28/32/36 at a - 1 and of layers
// 34/38 at a - 3 .. a - 1, the recurrent states of layers 34/38 after a - 1; then the whole sequence's tokens, the
// K/V planes of the attention layers with the row's block table, the token embedding and the BF16 head.
void dspine2_dump(const q4::execution::Parameters& parameters, DeviceContext& device, const q4::NgramVolume& volume,
                  std::vector<std::int32_t> tokens, KvCacheStorage kv, const std::string& dir, std::int32_t generate,
                  std::int32_t every) {
    const auto& c        = parameters.model.config().text;
    const auto P         = static_cast<std::int32_t>(tokens.size());
    const auto H         = static_cast<std::int32_t>(c.hidden_size);
    const auto W         = static_cast<std::int32_t>(c.residual_width());
    const auto V         = static_cast<std::int32_t>(c.vocab_size);
    const auto L         = static_cast<std::int32_t>(c.num_hidden_layers);
    const std::int32_t context = (P + generate + 64 + 63) / 64 * 64;
    if (kv != KvCacheStorage::BFloat16) { throw std::invalid_argument("--dspine2-dump runs bf16 KV"); }
    if (parameters.output_head_weight) { throw std::invalid_argument("--dspine2-dump needs a BF16 head (the bit-exact artifact)"); }
    std::filesystem::create_directories(dir);
    const auto write = [&](const std::string& name, const void* data, std::size_t bytes) {
        std::ofstream f(dir + "/" + name, std::ios::binary);
        f.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
        if (!f) { throw std::runtime_error("cannot write " + name); }
    };
    Harness harness(parameters, device, context, P, 1, kv);
    DeviceBuffer logits(static_cast<std::size_t>(V) * 4);
    DeviceBuffer residual(static_cast<std::size_t>(W) * P * 2);
    DeviceBuffer inputs(static_cast<std::size_t>(L) * H * P * 2);
    std::vector<Tensor> mixer_inputs;
    for (std::int32_t l = 0; l < L; ++l) {
        mixer_inputs.emplace_back(static_cast<std::byte*>(inputs.p) + static_cast<std::size_t>(l) * H * P * 2, DType::BF16,
                                  std::initializer_list<std::int32_t>{H, P});
    }
    const auto& mixer = parameters.final_mixer;
    WorkspaceArena work(ops::hyper_connection_mix_workspace_capacity_bytes(mixer.down.weight, mixer.up.weight,
                                                                          mixer.down.policy,
                                                                          static_cast<std::int32_t>(c.hc.streams),
                                                                          static_cast<std::int32_t>(c.hc.rank), 1) +
                        (16ULL << 20));
    DeviceBuffer hidden(static_cast<std::size_t>(H) * 2);
    const std::array<std::int32_t, 5> taps{20, 24, 28, 32, 36};
    const std::array<std::int32_t, 2> gdn{34, 38};
    const std::size_t state_values = 128ULL * 128 * c.gdn.value_heads;
    // Ring of the last three columns' mixer inputs of the GDN layers.
    std::vector<std::vector<std::uint16_t>> ring[2];
    std::ofstream anchors(dir + "/anchors.bin", std::ios::binary);
    std::ofstream selections(dir + "/selections.bin", std::ios::binary);
    std::int32_t anchor_count = 0;
    std::int32_t pos          = 0; // next position to run
    // The index queries of the call's last column at every attention layer, and the target's selection at a - 1 of
    // the five layers the drafter reads (qsa_select: ascending block ids, count -1 when it selects every block).
    const auto IR             = static_cast<std::int32_t>(c.qsa.index_heads * c.qsa.index_head_dim);
    const auto AL             = static_cast<std::int32_t>(c.attention_layers);
    const ops::QsaGeometry qg = q4::execution::qsa_geometry(c);
    const std::int32_t top    = static_cast<std::int32_t>(c.qsa.block_budget());
    DeviceBuffer index_queries(static_cast<std::size_t>(IR) * AL * 2);
    DeviceBuffer select_words(static_cast<std::size_t>(top + 3) * 4);
    const std::size_t select_scratch = ops::detail::qsa_select_scratch_bytes(qg, 1, context);
    DeviceBuffer select_scratch_buffer(select_scratch);
    const std::array<std::int32_t, 5> qsa_layers{23, 27, 31, 35, 39};
    const auto step = [&](std::int32_t width) {
        auto call                 = make_call(c, volume, {tokens}, pos, width, {0}, {0});
        call.batch.residual_out   = Tensor(residual.p, DType::BF16, {W, width});
        call.batch.index_queries  = Tensor(index_queries.p, DType::BF16, {IR, 1, AL});
        std::vector<Tensor> views;
        for (auto& t : mixer_inputs) { views.emplace_back(t.data, DType::BF16, std::initializer_list<std::int32_t>{H, width}); }
        q4::execution::ForwardTap tap{};
        tap.mixer_inputs = &views;
        Tensor out(logits.p, DType::FP32, {V, 1});
        run_call(harness, device, call.batch, out, &tap);
        device.synchronize();
        std::vector<float> row(static_cast<std::size_t>(V));
        logits.copy_to_host(row.data(), row.size() * 4);
        const auto next = static_cast<std::int32_t>(std::max_element(row.begin(), row.end()) - row.begin());
        // The GDN layers' mixer inputs of the call's columns, into the ring.
        for (std::size_t g = 0; g < gdn.size(); ++g) {
            for (std::int32_t t = std::max(0, width - 3); t < width; ++t) {
                std::vector<std::uint16_t> x(static_cast<std::size_t>(H));
                inputs.copy_to_host(x.data(), x.size() * 2,
                                    (static_cast<std::size_t>(gdn[g]) * H * P + static_cast<std::size_t>(t) * H) * 2);
                ring[g].push_back(std::move(x));
                if (ring[g].size() > 3) { ring[g].erase(ring[g].begin()); }
            }
        }
        pos += width;
        return next;
    };
    tokens.push_back(step(P));
    for (std::int32_t i = 1; i < generate; ++i) {
        const bool anchor = i % every == 0 && ring[0].size() == 3;
        tokens.push_back(step(1)); // the call runs position pos (= P + i - 1); it produces token a = pos + 1
        if (!anchor) { continue; }
        const std::int32_t a = pos; // the committed length; tokens[a] is the anchor
        {
            auto scope = work.scope();
            Tensor x(hidden.p, DType::BF16, {H, 1});
            ops::hyper_connection_mix(Tensor(residual.p, DType::BF16, {W, 1}), mixer.norm, mixer.down.weight,
                                      mixer.up.weight, mixer.down.policy, static_cast<std::int32_t>(c.hc.streams),
                                      static_cast<std::int32_t>(c.hc.rank), c.rms_norm_eps, x, nullptr, work,
                                      device.stream);
            device.synchronize();
        }
        std::vector<std::uint16_t> record(static_cast<std::size_t>(H) * (1 + 5 + 6));
        hidden.copy_to_host(record.data(), static_cast<std::size_t>(H) * 2);
        for (std::size_t k = 0; k < taps.size(); ++k) {
            inputs.copy_to_host(record.data() + (1 + k) * H, static_cast<std::size_t>(H) * 2,
                                static_cast<std::size_t>(taps[k]) * H * P * 2);
        }
        for (std::size_t g = 0; g < 2; ++g) {
            for (std::size_t t = 0; t < 3; ++t) {
                std::copy(ring[g][t].begin(), ring[g][t].end(), record.begin() + (6 + g * 3 + t) * H);
            }
        }
        std::vector<float> states(2 * state_values);
        for (std::size_t g = 0; g < 2; ++g) {
            const Tensor state = harness.gdn->recurrent_slot(c.compact_layer_indices[gdn[g]], 0);
            if (state.dtype != DType::FP32 || static_cast<std::size_t>(state.numel()) != state_values) {
                throw std::logic_error("unexpected GDN state");
            }
            check(cudaMemcpy(states.data() + g * state_values, state.data, state_values * 4, cudaMemcpyDeviceToHost),
                  "state");
        }
        // The target's selection at a - 1 (selections.bin: per anchor, per drafter layer, count then `top` ids).
        for (const std::int32_t layer : qsa_layers) {
            const std::int32_t compact = static_cast<std::int32_t>(c.compact_layer_indices[layer]);
            auto* words                = static_cast<std::int32_t*>(select_words.p);
            const std::int32_t host_words[2] = {a - 1, 0}; // position, table row
            check(cudaMemcpy(words + top + 1, host_words, 8, cudaMemcpyHostToDevice), "select words");
            ops::QsaBatch qb{.block_tables  = harness.kv_view.block_tables,
                             .table_rows    = Tensor(words + top + 2, DType::I32, {1}),
                             .positions     = Tensor(words + top + 1, DType::I32, {1}),
                             .batch         = 1,
                             .width         = 1,
                             .context_bound = a};
            const Tensor iq(static_cast<std::byte*>(index_queries.p) + static_cast<std::size_t>(compact) * IR * 2,
                            DType::BF16,
                            {static_cast<std::int32_t>(c.qsa.index_head_dim), static_cast<std::int32_t>(c.qsa.index_heads), 1});
            ops::detail::qsa_select(iq, harness.kv_view.layers.at(compact).pooled_pages, qb, qg, context,
                                    select_scratch_buffer.p, select_scratch,
                                    {.selected = words, .counts = words + top}, device.stream);
            device.synchronize();
            std::vector<std::int32_t> host(static_cast<std::size_t>(top) + 1);
            check(cudaMemcpy(host.data(), words, host.size() * 4, cudaMemcpyDeviceToHost), "selection");
            selections.write(reinterpret_cast<const char*>(&host[top]), 4);
            selections.write(reinterpret_cast<const char*>(host.data()), static_cast<std::streamsize>(top) * 4);
        }
        anchors.write(reinterpret_cast<const char*>(&a), 4);
        anchors.write(reinterpret_cast<const char*>(record.data()), static_cast<std::streamsize>(record.size() * 2));
        anchors.write(reinterpret_cast<const char*>(states.data()), static_cast<std::streamsize>(states.size() * 4));
        ++anchor_count;
    }
    write("tokens.bin", tokens.data(), tokens.size() * 4);
    // K/V planes of the attention layers (bf16 storage: BF16 K, FP16 V) and row 0's block table.
    const auto& view = harness.kv_view;
    std::string meta = "{\"prompt\": " + std::to_string(P) + ", \"generated\": " + std::to_string(generate) +
                       ", \"anchors\": " + std::to_string(anchor_count) + ", \"hidden\": " + std::to_string(H) +
                       ", \"vocab\": " + std::to_string(V) + ", \"state_values\": " + std::to_string(state_values) +
                       ", \"kv_layers\": [";
    for (std::size_t l = 0; l < view.layers.size(); ++l) {
        const auto& layer = view.layers[l].kv;
        for (const auto& [name, plane] : {std::pair{"k", &layer.k_pages}, std::pair{"v", &layer.v_pages}}) {
            std::vector<std::byte> host(plane->bytes());
            check(cudaMemcpy(host.data(), plane->data, host.size(), cudaMemcpyDeviceToHost), "plane");
            write("kv_" + std::to_string(l) + "_" + name + ".bin", host.data(), host.size());
        }
        meta += std::string(l ? ", " : "") + "[" + std::to_string(layer.k_pages.ne[0]) + ", " +
                std::to_string(layer.k_pages.ne[1]) + ", " + std::to_string(layer.k_pages.ne[2]) + ", " +
                std::to_string(layer.k_pages.ne[3]) + "]";
    }
    {
        const Tensor& table = view.block_tables;
        std::vector<std::int32_t> host(static_cast<std::size_t>(table.numel()));
        check(cudaMemcpy(host.data(), table.data, host.size() * 4, cudaMemcpyDeviceToHost), "table");
        write("block_table.bin", host.data(), host.size() * 4);
        meta += "], \"table\": [" + std::to_string(table.ne[0]) + ", " + std::to_string(table.ne[1]) + "]";
    }
    // The token embedding and the head, BF16 [V, H] each.
    const std::size_t table_bytes = static_cast<std::size_t>(V) * H * 2;
    const Weight& embedding       = parameters.token_embedding;
    if (embedding.qtype != QType::BF16 || embedding.payload_bytes < table_bytes ||
        parameters.output_head.dtype != DType::BF16 || parameters.output_head.bytes() != table_bytes) {
        throw std::invalid_argument("--dspine2-dump: the embedding and head must be BF16 [V, H]");
    }
    for (const auto& [name, data] : {std::pair{"embed", embedding.payload},
                                     std::pair{"head", static_cast<const void*>(parameters.output_head.data)}}) {
        std::vector<std::byte> host(table_bytes);
        check(cudaMemcpy(host.data(), data, table_bytes, cudaMemcpyDefault), name);
        write(std::string(name) + ".bin", host.data(), host.size());
    }
    meta += "}";
    write("meta.json", meta.data(), meta.size());
    std::printf("dspine2 dump: %d prompt + %d generated tokens, %d anchors in %s\n", P, generate, anchor_count,
                dir.c_str());
}

} // namespace

int main(int argc, char** argv) {
    const char* artifact_env = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    if (artifact_env == nullptr || argc < 2) {
        std::printf("SKIP: set INFERNIX_QWEN4_ARTIFACT and pass a token list\n");
        return 77;
    }
    // Each token list takes the options that follow it.
    struct Job {
        std::vector<std::int32_t> tokens;
        std::string logits_path, residuals_path, routes_path, blocks_path, dump_path, dspine2_dir;
        std::int32_t generate  = 256; // --dspine2-dump: greedy tokens to generate
        std::int32_t every     = 4;   // --dspine2-dump: an anchor every this many decode steps
        std::int32_t chunk     = 256;
        std::int32_t dump_from = 0;
        KvCacheStorage kv      = KvCacheStorage::BFloat16;
        bool cpu_columns    = false;
        bool decode_widths  = false;
        bool screened_heads = false;
        bool trim_last      = false;
        bool default_fast   = false; // --default-fast-paths: --trim-last-layer on the artifact's default fast paths
        std::vector<FastPath> dropped; // --drop-fast-path NAME: one of those paths left out (attribution)
    };
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        std::vector<Job> jobs;
        // Anywhere: --rope-yarn-factor F (the model's YaRN factor) and --expert-a4-activations (NVIDIA
        // FP4-Local's optional 4-bit expert activations).
        models::LoadOptions load;
        bool a8_activations = false;
        bool b16_prompt     = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--expert-b16-prompt") {
                b16_prompt = true;
                continue;
            }
            if (arg == "--rope-yarn-factor") {
                if (i + 1 >= argc) { throw std::invalid_argument("--rope-yarn-factor needs a value"); }
                load.rope_yarn_factor = std::stof(argv[++i]);
                continue;
            }
            if (arg == "--expert-a4-activations") {
                load.expert_a4_activations = true;
                continue;
            }
            if (arg == "--expert-a16-activations") { // a W4A4 checkpoint's banks (NVFP4-QAD) with 16-bit activations
                load.expert_a16_activations = true;
                continue;
            }
            if (arg == "--a8-activations") { // --default-fast-paths with --a8-activations' routes (16-bit banks)
                load.expert_a16_activations = true;
                a8_activations              = true;
                continue;
            }
            if (arg == "--stream-experts") {
                load.stream_experts = true;
                continue;
            }
            if (arg == "--pack-bf16") { // the Engine's load-time bf16_p12 packing (LoadOptions::pack_bf16)
                load.pack_bf16 = true;
                continue;
            }
            if (arg.rfind("--", 0) != 0) {
                jobs.push_back(Job{parse_tokens(arg)});
                if (jobs.back().tokens.size() < 2) { throw std::invalid_argument("pass at least two tokens"); }
                continue;
            }
            if (arg == "--cpu-columns") {
                if (jobs.empty()) { throw std::invalid_argument("--cpu-columns needs a token list before it"); }
                jobs.back().cpu_columns = true;
                continue;
            }
            if (arg == "--decode-widths") {
                if (jobs.empty()) { throw std::invalid_argument("--decode-widths needs a token list before it"); }
                jobs.back().decode_widths = true;
                continue;
            }
            if (arg == "--trim-last-layer") {
                if (jobs.empty()) { throw std::invalid_argument("--trim-last-layer needs a token list before it"); }
                jobs.back().trim_last = true;
                continue;
            }
            if (arg == "--default-fast-paths") {
                if (jobs.empty()) { throw std::invalid_argument("--default-fast-paths needs a token list before it"); }
                jobs.back().default_fast = true;
                continue;
            }
            if (arg == "--drop-fast-path") {
                if (jobs.empty() || !jobs.back().default_fast || i + 1 >= argc) {
                    throw std::invalid_argument("--drop-fast-path NAME follows --default-fast-paths");
                }
                const auto path = parse_fast_path(argv[++i]);
                if (!path) { throw std::invalid_argument(std::string("unknown fast path: ") + argv[i]); }
                jobs.back().dropped.push_back(*path);
                continue;
            }
            if (arg == "--screened-heads") {
                if (jobs.empty()) { throw std::invalid_argument("--screened-heads needs a token list before it"); }
                jobs.back().screened_heads = true;
                // Bind the proposal head (the MTP drafter's, --lm-head-draft) and both 2-bit screens.
                load.speculative          = SpeculativeBackend::Mtp;
                load.proposal_head        = ProposalHead::Optimized;
                load.proposal_head_screen = true;
                load.lm_head_screen       = true;
                load.fit_lm_head_screen   = true;
                continue;
            }
            if (jobs.empty() || i + 1 >= argc) { throw std::invalid_argument(arg + " needs a token list before it and a value"); }
            const std::string value = argv[++i];
            Job& job = jobs.back();
            if (arg == "--logits") {
                job.logits_path = value;
            } else if (arg == "--residuals") {
                job.residuals_path = value;
            } else if (arg == "--routes") {
                job.routes_path = value;
            } else if (arg == "--blocks") {
                job.blocks_path = value;
            } else if (arg == "--dump-logits") {
                job.dump_path = value;
            } else if (arg == "--dspine2-dump") {
                job.dspine2_dir = value;
            } else if (arg == "--generate") {
                job.generate = std::stoi(value);
            } else if (arg == "--every") {
                job.every = std::stoi(value);
            } else if (arg == "--chunk") {
                job.chunk = std::stoi(value);
                if (job.chunk <= 0) { throw std::invalid_argument("--chunk must be positive"); }
            } else if (arg == "--dump-from") {
                job.dump_from = std::stoi(value);
                if (job.dump_from < 0) { throw std::invalid_argument("--dump-from must not be negative"); }
            } else if (arg == "--kv") {
                job.kv = infernix::test::parse_kv_cache_storage(value);
            } else {
                throw std::invalid_argument("unknown option " + arg);
            }
        }
        const bool scoring = !jobs.front().dump_path.empty();
        if (b16_prompt && !scoring) { throw std::invalid_argument("--expert-b16-prompt applies to --dump-logits"); }
        for (const Job& job : jobs) {
            if (job.dump_path.empty() != !scoring || (jobs.size() > 1 && job.dump_path.empty())) {
                throw std::invalid_argument("several token lists are scored only, each with its own --dump-logits");
            }
        }
        print_memory("start");
        DeviceContext device(0);
        print_memory("device context");
        auto t0 = std::chrono::steady_clock::now();
        artifact::Reader reader(artifact_env);
        if (!q4::is_qwen4(reader)) { throw std::invalid_argument("artifact is not Qwen4"); }
        auto plan  = q4::plan_load(reader, load);
        print_memory("load plan");
        auto model = q4::materialize_model(std::move(plan), device);
        device.synchronize();
        const auto& stats = model->storage_stats();
        std::printf("loaded in %.1f s: %.2f GiB device, %.2f GiB pinned host\n", seconds_since(t0),
                    stats.device_capacity_bytes / 1073741824.0, stats.pinned_bytes / 1073741824.0);
        print_memory("materialized");
        const q4::execution::Parameters parameters(*model);
        print_memory("parameters");
        const auto& c = model->config().text;
        const char* ngram_env = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM");
        const std::filesystem::path volume_path =
            ngram_env != nullptr ? std::filesystem::path(ngram_env) : q4::default_ngram_volume(artifact_env);
        const q4::NgramVolume volume(volume_path, q4::resolve_ngram_volume(volume_path, c.ple));
        const std::size_t vocab = c.vocab_size;
        if (scoring) {
            // Teacher-forced scoring: chunked prefill of each whole text in slot 0 of its own harness.
            for (const Job& job : jobs) {
                const auto& tokens          = job.tokens;
                const auto n                = static_cast<std::int32_t>(tokens.size());
                const std::int32_t context  = std::max<std::int32_t>(256, (n + 63) / 64 * 64);
                const std::int32_t chunk    = std::min(job.chunk, n);
                q4::execution::ForwardFastPaths fast{};
                fast.expert_b16_prompt = b16_prompt;
                Harness harness(parameters, device, context, chunk, 1, job.kv, fast);
                DeviceBuffer logits(vocab * chunk * sizeof(float));
                std::ofstream out(job.dump_path, std::ios::binary);
                const std::int32_t from      = std::min(job.dump_from, n);
                const std::int32_t header[2] = {static_cast<std::int32_t>(vocab), n - from};
                out.write(reinterpret_cast<const char*>(header), sizeof(header));
                // --blocks: every block's mixer and MoE inputs and outputs at every position, so calls
                // of different widths can be compared block by block.
                const auto blocks             = static_cast<std::size_t>(c.num_hidden_layers);
                const auto H                  = static_cast<std::int32_t>(c.hidden_size);
                const std::size_t block_values = job.blocks_path.empty() ? 1 : 4 * blocks * H * chunk;
                DeviceBuffer block_taps(block_values * 2);
                std::vector<Tensor> block_tensors[4];
                for (std::size_t b = 0; b < blocks; ++b) {
                    for (std::size_t kind = 0; kind < 4; ++kind) {
                        block_tensors[kind].emplace_back(static_cast<std::byte*>(block_taps.p) +
                                                             (b * 4 + kind) * static_cast<std::size_t>(H) * chunk * 2,
                                                         DType::BF16, std::initializer_list<std::int32_t>{H, chunk});
                    }
                }
                q4::execution::ForwardTap block_tap{nullptr, nullptr, &block_tensors[0], &block_tensors[1],
                                                    &block_tensors[2], &block_tensors[3]};
                std::ofstream block_out;
                if (!job.blocks_path.empty()) { block_out.open(job.blocks_path, std::ios::binary); }
                double nll = 0.0;
                std::int32_t scored = 0, same_top1 = 0;
                t0 = std::chrono::steady_clock::now();
                for (std::int32_t first = 0; first < n; first += chunk) {
                    const std::int32_t width = std::min(chunk, n - first);
                    auto call = make_call(c, volume, {tokens}, first, width, {0}, {0}, true);
                    Tensor chunk_logits(logits.p, DType::FP32, {static_cast<std::int32_t>(vocab), width});
                    run_call(harness, device, call.batch, chunk_logits, job.blocks_path.empty() ? nullptr : &block_tap);
                    device.synchronize();
                    if (!job.blocks_path.empty()) {
                        // [position][block][mixer in, mixer out, moe in, moe out][H]
                        std::vector<std::uint16_t> host(block_values);
                        block_taps.copy_to_host(host.data(), block_values * 2, 0);
                        for (std::int32_t t = 0; t < width; ++t) {
                            for (std::size_t tap = 0; tap < 4 * blocks; ++tap) {
                                const std::size_t at = tap * static_cast<std::size_t>(H) * chunk +
                                                       static_cast<std::size_t>(t) * H;
                                block_out.write(reinterpret_cast<const char*>(host.data() + at),
                                                static_cast<std::streamsize>(H) * 2);
                            }
                        }
                    }
                    if (first + width <= from) { continue; }
                    const auto rows       = to_float(logits, vocab * width);
                    const std::int32_t lo = std::max(0, from - first);
                    out.write(reinterpret_cast<const char*>(rows.data() + static_cast<std::size_t>(lo) * vocab),
                              static_cast<std::streamsize>((rows.size() - static_cast<std::size_t>(lo) * vocab) *
                                                           sizeof(float)));
                    for (std::int32_t i = lo; i < width && first + i + 1 < n; ++i) {
                        const float* row = rows.data() + static_cast<std::size_t>(i) * vocab;
                        const float peak = *std::max_element(row, row + vocab);
                        double sum = 0.0;
                        for (std::size_t v = 0; v < vocab; ++v) { sum += std::exp(double(row[v]) - peak); }
                        const std::int32_t next = tokens[first + i + 1];
                        nll -= double(row[next]) - peak - std::log(sum);
                        same_top1 += std::max_element(row, row + vocab) - row == next;
                        ++scored;
                    }
                }
                if (!out) { throw std::runtime_error("cannot write " + job.dump_path); }
                std::printf("%s: scored %d positions in %.1f s: mean NLL %.5f nats, perplexity %.4f, top-1 = next %.1f%%\n",
                            job.dump_path.c_str(), scored, seconds_since(t0), nll / scored, std::exp(nll / scored),
                            100.0 * same_top1 / scored);
            }
            return 0;
        }
        const Job& job = jobs.front();
        const auto& tokens = job.tokens;
        const auto n = static_cast<std::int32_t>(tokens.size());
        const std::int32_t context = std::max<std::int32_t>(256, (n + 63) / 64 * 64);
        const std::string& logits_path    = job.logits_path;
        const std::string& residuals_path = job.residuals_path;
        const std::string& routes_path    = job.routes_path;
        const std::string& blocks_path    = job.blocks_path;
        if (job.cpu_columns) {
            if (load.stream_experts) { throw std::invalid_argument("--cpu-columns reads a pinned bank: not with --stream-experts"); }
            return check_cpu_columns(parameters, device, volume, tokens, context, job.kv) ? 0 : 1;
        }
        if (job.decode_widths) { return check_decode_widths(parameters, device, volume, tokens, context, job.kv) ? 0 : 1; }
        if (job.trim_last) {
            if (load.stream_experts) { throw std::invalid_argument("--trim-last-layer runs whole calls: not with --stream-experts"); }
            std::optional<q4::execution::ForwardFastPaths> selected;
            if (job.default_fast) {
                // The paths a server qualifies by default for this artifact and KV storage (no drafter, no
                // --fast-path candidates); only their Forward flags matter here.
                EngineOptions options;
                options.kv_cache       = job.kv;
                options.a8_activations = a8_activations;
                q4::FastPathSelection selection = q4::select_fast_paths(model->config(), options);
                for (const FastPath path : job.dropped) {
                    selection.paths.erase(std::remove(selection.paths.begin(), selection.paths.end(), path),
                                          selection.paths.end());
                    std::printf("left out: %s\n", fast_path_name(path));
                }
                std::string names;
                for (const FastPath path : selection.paths) { names += std::string(names.empty() ? "" : ", ") + fast_path_name(path); }
                std::printf("default fast paths at this KV storage: %s\n", names.empty() ? "none" : names.c_str());
                selected = selection.forward();
                if (a8_activations) {
                    const q4::A8Routes a8 = q4::a8_activation_routes(model->config(), selection);
                    if (!a8.any()) { throw std::invalid_argument("--a8-activations: no 8-bit route applies to this artifact"); }
                    a8.apply(*selected);
                    std::printf("--a8-activations: %s\n", a8.describe().c_str());
                }
            }
            return check_trim_last_layer(parameters, device, volume, tokens, job.kv, selected) ? 0 : 1;
        }
        if (job.screened_heads) { return check_screened_heads(parameters, device, volume, tokens, context, job.kv) ? 0 : 1; }
        if (!job.dspine2_dir.empty()) {
            dspine2_dump(parameters, device, volume, tokens, job.kv, job.dspine2_dir, job.generate, job.every);
            return 0;
        }
        Harness harness(parameters, device, context, n, 3, job.kv);
        DeviceBuffer logits(vocab * 2 * sizeof(float));
        print_memory("harness");

        // 1. All tokens as one prefill chunk in slot/row 0: logits of the last position, and
        //    optionally every block's residual and routed experts.
        auto full = make_call(c, volume, {tokens}, 0, n, {0}, {0});
        Tensor full_logits(logits.p, DType::FP32, {static_cast<std::int32_t>(vocab), 1});
        const auto blocks = static_cast<std::size_t>(c.num_hidden_layers);
        const auto W = static_cast<std::int32_t>(c.residual_width());
        const auto K = static_cast<std::int32_t>(c.moe.top_k);
        const std::size_t residual_bytes = static_cast<std::size_t>(W) * n * 2;
        const std::size_t route_bytes    = static_cast<std::size_t>(K) * n * 4;
        const auto H = static_cast<std::int32_t>(c.hidden_size);
        const std::size_t io_bytes = static_cast<std::size_t>(H) * n * 2;
        DeviceBuffer taps(blocks * (residual_bytes + route_bytes + 4 * io_bytes));
        std::vector<Tensor> residual_taps, route_taps, io_taps[4];
        auto* base = static_cast<std::byte*>(taps.p);
        const std::size_t io_offset = blocks * (residual_bytes + route_bytes);
        for (std::size_t b = 0; b < blocks; ++b) {
            residual_taps.emplace_back(base + b * residual_bytes, DType::BF16, std::initializer_list<std::int32_t>{W, n});
            route_taps.emplace_back(base + blocks * residual_bytes + b * route_bytes, DType::I32,
                                    std::initializer_list<std::int32_t>{K, n});
            for (std::size_t kind = 0; kind < 4; ++kind) {
                io_taps[kind].emplace_back(base + io_offset + (b * 4 + kind) * io_bytes, DType::BF16,
                                           std::initializer_list<std::int32_t>{H, n});
            }
        }
        q4::execution::ForwardTap tap{&residual_taps, &route_taps, &io_taps[0], &io_taps[1], &io_taps[2], &io_taps[3]};
        t0 = std::chrono::steady_clock::now();
        run_call(harness, device, full.batch, full_logits, &tap);
        device.synchronize();
        const auto dump = [&](const std::string& path, std::size_t offset, std::size_t bytes) {
            if (path.empty()) { return; }
            std::vector<std::byte> host(bytes);
            taps.copy_to_host(host.data(), bytes, offset);
            std::ofstream file(path, std::ios::binary);
            file.write(reinterpret_cast<const char*>(host.data()), static_cast<std::streamsize>(bytes));
        };
        dump(residuals_path, 0, blocks * residual_bytes);
        dump(routes_path, blocks * residual_bytes, blocks * route_bytes);
        dump(blocks_path, io_offset, blocks * 4 * io_bytes); // [blocks][mixer in, mixer out, moe in, moe out][T][H]
        std::printf("prefill %d tokens: %.1f ms\n", n, seconds_since(t0) * 1e3);
        print_memory("prefill");
        const auto prefill = to_float(logits, vocab);
        const auto best = top(prefill, 0, vocab, 5);
        std::printf("prefill top-5 at position %d:", n - 1);
        for (int id : best) { std::printf(" %d (%.3f)", id, prefill[id]); }
        std::printf("\n");
        if (!logits_path.empty()) {
            std::ofstream file(logits_path, std::ios::binary);
            file.write(reinterpret_cast<const char*>(prefill.data()), static_cast<std::streamsize>(vocab * sizeof(float)));
        }

        // 2. All but the last token in slots/rows 1 and 2, then one batched decode step of both.
        for (std::int32_t slot : {1, 2}) {
            auto head = make_call(c, volume, {tokens}, 0, n - 1, {slot}, {slot});
            Tensor head_logits(logits.p, DType::FP32, {static_cast<std::int32_t>(vocab), 1});
            run_call(harness, device, head.batch, head_logits);
        }
        auto step = make_call(c, volume, {tokens, tokens}, n - 1, 1, {1, 2}, {1, 2});
        Tensor step_logits(logits.p, DType::FP32, {static_cast<std::int32_t>(vocab), 2});
        t0 = std::chrono::steady_clock::now();
        run_call(harness, device, step.batch, step_logits);
        device.synchronize();
        std::printf("batched decode of 2 sequences: %.1f ms\n", seconds_since(t0) * 1e3);
        const auto decode = to_float(logits, 2 * vocab);
        std::size_t rows_differ = 0;
        double max_diff = 0;
        for (std::size_t i = 0; i < vocab; ++i) {
            rows_differ += decode[i] != decode[vocab + i];
            max_diff = std::max(max_diff, std::abs(double(decode[i]) - prefill[i]));
        }
        const auto decode_best = top(decode, 0, vocab, 5);
        std::printf("decode top-5:");
        for (int id : decode_best) { std::printf(" %d (%.3f)", id, decode[id]); }
        std::printf("\ndecode rows differing between identical sequences: %zu; max |decode - prefill| = %.4f\n",
                    rows_differ, max_diff);
        const bool ok = rows_differ == 0 && decode_best.front() == best.front();
        std::printf(ok ? "forward checks passed\n" : "FAIL: decode disagrees with prefill\n");
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
