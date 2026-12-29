// Fused multiplicity miss planner tests:
//   - Startup hardware calibration (calibrate_mult_cost_params)
//   - Skew controller (update_from_cpu_time_ratio fed by CpuSpeed, --reproducible freeze)
//   - Production fused ops::moe_route_dispatch_plan on GPU with VRAM, pinned and non-pinned (unpinned or
//     SSD-only) misses: multiplicities 1..10, CPU caps, the non-pinned misses' CPU-first cap with the fetch
//     channel taking the rest, masked columns and tail_skip_rank
//   - An unpinned record's CPU job read through the service's RecordProvider (the tier's in-place read)
// GPU sections skip (77) without a GPU.

#include "infernix/ops/expert_miss_plan.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/offloaded_sparse_moe/cpu/cpu_speed.h"
#include "ops/offloaded_sparse_moe/cpu/miss_service.h"
#include "ops/offloaded_sparse_moe/cpu/record_provider.h"
#include "runtime/expert_offload/mult_miss_controller.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace {

using infernix::DType;
using infernix::Tensor;
using infernix::ops::MoeCpuChannel;
using infernix::ops::MoeDispatch;
using infernix::ops::MoeExpertSource;
using infernix::ops::MoeRouting;
using infernix::ops::offloaded_moe::CpuMissService;
using infernix::ops::offloaded_moe::ExpertScales;
using infernix::ops::offloaded_moe::FetchRequest;
using infernix::ops::offloaded_moe::FetchResponse;
using infernix::ops::offloaded_moe::kFlashNextShape;
using infernix::ops::offloaded_moe::MissCostParams;
using infernix::ops::offloaded_moe::MissRequest;
using infernix::runtime::expert_offload::calibrate_mult_cost_params;
using infernix::runtime::expert_offload::LayerSkewController;

constexpr int kExperts = 512; // Qwen3.8-Flash-Next's routed experts per layer

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

void cuda_check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        std::cerr << "FAIL: cuda " << what << ": " << cudaGetErrorString(error) << '\n';
        ++failures;
    }
}

// ---- hardware calibration (host only)

void test_calibration() {
    // 2.7648 MB at 55.296 GB/s = 50.0 us/expert.
    // CPU 1-col = 10,000 experts/s (100 us), 8-col = 40,000 expert-cols/s (200 us/8-col job)
    // => per_col = (200 - 100) / 7 = 14.2857 us, base = 100 - 14.2857 = 85.7143 us.
    const MissCostParams p = calibrate_mult_cost_params(2'764'800ULL, 55.296e9, 1.0, 10000.0, 40000.0, 16, 8);
    check(std::abs(p.pcie_expert_us - 50.0F) < 1e-3F, "pcie_expert_us derives from record_bytes / link_bps");
    check(std::abs(p.cpu_per_col_us - (100.0F / 7.0F)) < 1e-2F, "cpu_per_col_us derives from 1-col and 8-col rates");
    check(std::abs(p.cpu_base_us - (100.0F - 100.0F / 7.0F)) < 1e-2F, "cpu_base_us derives from t1 - cpu_per_col_us");
    check(p.max_cpu_jobs == 16 && p.max_cpu_job_columns == 8, "calibration carries channel caps");

    // The link factor: 1 at the x16 anchor, the fitted factor at the x8 anchor, larger on a slower link (PCIe 4.0 x8),
    // the x8 factor for an unknown rate; the calibration multiplies the bulk copy time by it. Above the x16 anchor
    // the link cost holds at the anchor's: a faster probe never prices a staged miss cheaper.
    using infernix::runtime::expert_offload::kMultLinkFactorMax;
    using infernix::runtime::expert_offload::kMultLinkFactorX8;
    using infernix::runtime::expert_offload::kMultLinkX16;
    using infernix::runtime::expert_offload::kMultLinkX8;
    using infernix::runtime::expert_offload::mult_link_factor;
    check(mult_link_factor(kMultLinkX16) == 1.0, "link factor 1 at the x16 anchor");
    {
        const double anchor_us = 1e6 * 2'764'800.0 / kMultLinkX16;
        for (const double rate : {kMultLinkX16, 57.9e9, 64e9}) {
            const MissCostParams fast =
                calibrate_mult_cost_params(2'764'800ULL, rate, mult_link_factor(rate), 10000.0, 40000.0, 16, 8);
            check(std::abs(fast.pcie_expert_us - static_cast<float>(anchor_us)) < 1e-2F,
                  "above the x16 anchor the link cost holds at the anchor's");
        }
    }
    check(std::abs(mult_link_factor(kMultLinkX8) - kMultLinkFactorX8) < 1e-9, "link factor at the x8 anchor");
    check(mult_link_factor(13.8e9) > kMultLinkFactorX8 && mult_link_factor(13.8e9) <= kMultLinkFactorMax &&
              mult_link_factor(36e9) > 1.0 && mult_link_factor(36e9) < kMultLinkFactorX8,
          "link factor falls with the link rate, within its bounds");
    check(mult_link_factor(0.0) == kMultLinkFactorX8, "an unknown link rate takes the x8 factor");
    const MissCostParams x8 = calibrate_mult_cost_params(2'760'000ULL, kMultLinkX8, mult_link_factor(kMultLinkX8), 10000.0, 40000.0, 16, 8);
    check(std::abs(x8.pcie_expert_us - static_cast<float>(100.0 * kMultLinkFactorX8)) < 1e-2F,
          "the x8 link cost is the bulk copy time times the x8 factor");

    const MissCostParams fallback = calibrate_mult_cost_params(0, 0.0, 1.0, 0.0, 0.0, 12, 8);
    check(fallback.pcie_expert_us == 52.0F && fallback.cpu_base_us == 42.0F && fallback.cpu_per_col_us == 16.0F,
          "non-positive rates fall back cleanly to design defaults");
}

// ---- skew controller (host only)

void test_skew_controller() {
    MissCostParams base{};
    base.pcie_expert_us     = 50.0f;
    base.gpu_mma_per_col_us = 2.0f;
    base.cpu_base_us        = 100.0f;
    base.cpu_per_col_us     = 20.0f;
    base.max_cpu_jobs       = 16;
    base.max_cpu_job_columns = 8;

    MissCostParams frozen = base;
    LayerSkewController repro(base, true);
    for (int i = 0; i < 10; ++i) { repro.update_from_cpu_time_ratio(2.0, &frozen); }
    check(std::memcmp(&frozen, &base, sizeof(MissCostParams)) == 0, "the reproducible route keeps startup rates frozen");

    MissCostParams live = base;
    LayerSkewController speed_slow(base, false);
    for (int i = 0; i < 200; ++i) { speed_slow.update_from_cpu_time_ratio(1.0 / 0.60, &live); }
    check(std::abs(live.pcie_expert_us - 0.60f * base.pcie_expert_us) < 1e-2f,
          "a slow CPU (time ratio 1/0.6) lowers pcie_expert_us to 0.6 of its startup value");
    check(live.max_cpu_jobs == 16 && live.max_cpu_job_columns == 8,
          "the pcie_expert_us update leaves cap fields untouched");

    live = base;
    LayerSkewController speed_fast(base, false);
    for (int i = 0; i < 200; ++i) { speed_fast.update_from_cpu_time_ratio(1.0 / 1.50, &live); }
    check(std::abs(live.pcie_expert_us - 1.50f * base.pcie_expert_us) < 1e-2f,
          "a fast CPU (time ratio 1/1.5) raises pcie_expert_us to 1.5 of its startup value");

    // The controller fed by the CPU team's own estimate (CpuSpeed, what CpuMissService::time_ratio returns): a team
    // taking twice its predicted time is slow, so the link takes more misses (a lower link price), and a team taking
    // 0.6 of it is fast, so the CPU does (a higher one). The two once disagreed about the ratio's direction.
    for (const double taken : {2.0, 0.6}) {
        infernix::ops::offloaded_moe::CpuSpeed speed;
        speed.set_reference(10000.0, 40000.0); // 100 us an expert, 25 us a column
        const int columns[] = {1, 1, 2, 4};
        const double predicted = speed.predicted(columns);
        for (int i = 0; i < 2000; ++i) { speed.add(columns, taken * predicted); }
        check(std::abs(speed.ratio() - taken) < 1e-6, "CpuSpeed reads observed over predicted time");
        live = base;
        LayerSkewController fed(base, false);
        for (int i = 0; i < 200; ++i) { fed.update_from_cpu_time_ratio(speed.ratio(), &live); }
        const float expected = std::clamp(static_cast<float>(1.0 / taken), 0.55f, 1.80f) * base.pcie_expert_us;
        check(std::abs(live.pcie_expert_us - expected) < 1e-2f &&
                  (taken > 1.0 ? live.pcie_expert_us < base.pcie_expert_us : live.pcie_expert_us > base.pcie_expert_us),
              "a slow team prices the link lower and a fast one higher (time ratio " + std::to_string(taken) + ")");
    }
}

// ---- fused GPU multiplicity planner inside ops::moe_route_dispatch_plan

void test_fused_multiplicity_plan() {
    constexpr int E = kExperts;
    constexpr int K = 10;
    constexpr int H = kFlashNextShape.hidden;

    // Build router logits [E + 1, T] so column t picks exactly the requested top-K expert ids
    // (rank 0 gets highest logit, rank K-1 lowest among top-K, others -100).
    auto make_logits = [&](const std::vector<std::vector<int>>& col_experts) {
        const int T = static_cast<int>(col_experts.size());
        std::vector<float> logits(static_cast<std::size_t>(E + 1) * T, -100.0f);
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < K; ++r) {
                const int e = col_experts[static_cast<std::size_t>(t)][static_cast<std::size_t>(r)];
                logits[static_cast<std::size_t>(t) * (E + 1) + e] = 20.0f - static_cast<float>(r);
            }
            logits[static_cast<std::size_t>(t) * (E + 1) + E] = 0.0f; // shared gate
        }
        return logits;
    };

    // VRAM resident: 3, 7. Pinned RAM (host_table set): 20..24 and 250..273. Every other expert is outside pinned
    // RAM (null host_table: an unpinned record or an SSD-only one; the device sees no difference).
    std::vector<std::int32_t> h_frames(E, -1);
    h_frames[3] = 0;
    h_frames[7] = 1;

    std::vector<const std::uint8_t*> h_host_table(E, nullptr);
    std::vector<std::uint8_t> dummy_pinned(E, 1);
    h_host_table[20] = &dummy_pinned[20];
    h_host_table[21] = &dummy_pinned[21];
    h_host_table[22] = &dummy_pinned[22];
    h_host_table[23] = &dummy_pinned[23];
    h_host_table[24] = &dummy_pinned[24];
    for (int e = 250; e < 274; ++e) { h_host_table[static_cast<std::size_t>(e)] = &dummy_pinned[static_cast<std::size_t>(e)]; }


    std::int32_t* d_frames              = nullptr;
    const std::uint8_t** d_host_table   = nullptr;
    std::uint8_t* d_dummy_frame_base    = nullptr;
    std::uint32_t* d_cpu_seq            = nullptr;
    std::uint32_t* d_fetch_seq          = nullptr;
    cuda_check(cudaMalloc(&d_frames, E * sizeof(std::int32_t)), "alloc frames");
    cuda_check(cudaMalloc(&d_host_table, E * sizeof(const std::uint8_t*)), "alloc host_table");
    cuda_check(cudaMalloc(&d_dummy_frame_base, 256), "alloc frame_base");
    cuda_check(cudaMalloc(&d_cpu_seq, sizeof(std::uint32_t)), "alloc cpu_seq");
    cuda_check(cudaMalloc(&d_fetch_seq, sizeof(std::uint32_t)), "alloc fetch_seq");
    cuda_check(cudaMemcpy(d_frames, h_frames.data(), E * sizeof(std::int32_t), cudaMemcpyHostToDevice), "copy frames");
    cuda_check(cudaMemcpy(d_host_table, h_host_table.data(), E * sizeof(const std::uint8_t*), cudaMemcpyHostToDevice),
               "copy host_table");
    cuda_check(cudaMemset(d_cpu_seq, 0, sizeof(std::uint32_t)), "zero cpu_seq");
    cuda_check(cudaMemset(d_fetch_seq, 0, sizeof(std::uint32_t)), "zero fetch_seq");

    MissRequest* h_channel      = nullptr; // the channel's request: a message's sequence
    MissRequest* h_messages     = nullptr;
    std::uint16_t* h_message_x  = nullptr;
    MissRequest* h_req          = nullptr; // what the last case sent (run_case)
    std::uint16_t* h_cpu_x      = nullptr;
    std::uint16_t* h_cpu_y      = nullptr;
    std::uint32_t* h_cpu_done   = nullptr;
    FetchRequest* h_fetch_req   = nullptr;
    FetchResponse* h_fetch_resp = nullptr;
    std::uint64_t* h_fetch_cons = nullptr;
    std::uint32_t* h_fetch_beat = nullptr;
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&h_channel), sizeof(MissRequest), cudaHostAllocMapped), "alloc req");
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&h_messages), sizeof(MissRequest) * infernix::ops::offloaded_moe::kMessageBuffers,
                             cudaHostAllocMapped),
               "alloc messages");
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&h_message_x),
                             sizeof(std::uint16_t) * H * infernix::ops::offloaded_moe::kMessageColumns *
                                 infernix::ops::offloaded_moe::kMessageBuffers,
                             cudaHostAllocMapped),
               "alloc message x");
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&h_cpu_x), sizeof(std::uint16_t) * H * 64, cudaHostAllocMapped),
               "alloc cpu_x");
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&h_cpu_y), sizeof(std::uint16_t) * H * 80 * 8, cudaHostAllocMapped),
               "alloc cpu_y");
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&h_cpu_done), 64, cudaHostAllocMapped), "alloc cpu_done");
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&h_fetch_req), sizeof(FetchRequest), cudaHostAllocMapped),
               "alloc fetch_req");
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&h_fetch_resp), sizeof(FetchResponse), cudaHostAllocMapped),
               "alloc fetch_resp");
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&h_fetch_cons), 64, cudaHostAllocMapped), "alloc fetch_cons");
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&h_fetch_beat), 64, cudaHostAllocMapped), "alloc fetch_beat");
    std::memset(h_fetch_req, 0, sizeof(FetchRequest));
    *h_fetch_beat = 1;

    auto run_case = [&](const std::vector<std::vector<int>>& col_experts, MissCostParams cost, int tail_skip_rank,
                        std::int32_t max_cpu_jobs_ch, const std::vector<std::int32_t>* row_valid = nullptr,
                        std::int32_t mask_width = 0, const std::vector<std::int32_t>* copied_ahead = nullptr) {
        const int T        = static_cast<int>(col_experts.size());
        const int max_jobs = std::min(E, K * T);
        const auto h_logits = make_logits(col_experts);

        float* d_logits       = nullptr;
        std::int32_t* d_ids   = nullptr;
        float* d_weights      = nullptr;
        float* d_sgate        = nullptr;
        std::int32_t* d_mask  = nullptr;
        std::uint16_t* d_x    = nullptr;
        std::uint16_t* d_out  = nullptr;
        void* d_dispatch      = nullptr;
        void* d_ws            = nullptr;
        std::int32_t* d_rlog  = nullptr;

        const std::size_t disp_bytes = infernix::ops::moe_dispatch_bytes(E, K * T);
        const std::size_t ws_bytes   = infernix::ops::moe_experts_workspace_bytes(
            kFlashNextShape, max_jobs, K * T, T, infernix::ops::offloaded_moe::ExpertActivation::kA16,
            infernix::ops::offloaded_moe::WideA16::kExact);

        cuda_check(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)), "alloc logits");
        cuda_check(cudaMalloc(&d_ids, static_cast<std::size_t>(K) * T * sizeof(std::int32_t)), "alloc ids");
        cuda_check(cudaMalloc(&d_weights, static_cast<std::size_t>(K) * T * sizeof(float)), "alloc weights");
        cuda_check(cudaMalloc(&d_sgate, static_cast<std::size_t>(T) * sizeof(float)), "alloc sgate");
        if (row_valid != nullptr) {
            cuda_check(cudaMalloc(&d_mask, row_valid->size() * sizeof(std::int32_t)), "alloc mask");
            cuda_check(cudaMemcpy(d_mask, row_valid->data(), row_valid->size() * sizeof(std::int32_t),
                                  cudaMemcpyHostToDevice),
                       "copy mask");
        }
        cuda_check(cudaMalloc(&d_x, static_cast<std::size_t>(H) * T * sizeof(std::uint16_t)), "alloc x");
        cuda_check(cudaMalloc(&d_out, static_cast<std::size_t>(H) * K * T * sizeof(std::uint16_t)), "alloc out");
        cuda_check(cudaMalloc(&d_dispatch, disp_bytes), "alloc dispatch");
        cuda_check(cudaMalloc(&d_ws, ws_bytes), "alloc ws");
        cuda_check(cudaMalloc(&d_rlog, static_cast<std::size_t>(K) * T * sizeof(std::int32_t)), "alloc rlog");
        cuda_check(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice),
                   "copy logits");
        cuda_check(cudaMemset(d_x, 0, static_cast<std::size_t>(H) * T * sizeof(std::uint16_t)), "zero x");

        MissCostParams* d_costs = nullptr;
        cuda_check(cudaMalloc(&d_costs, sizeof(cost)), "alloc costs");
        cuda_check(cudaMemcpy(d_costs, &cost, sizeof(cost), cudaMemcpyHostToDevice), "copy costs");

        std::int32_t* d_ahead = nullptr; // each expert's slot among the records copied ahead, or -1
        if (copied_ahead != nullptr) {
            cuda_check(cudaMalloc(&d_ahead, copied_ahead->size() * sizeof(std::int32_t)), "alloc copied ahead");
            cuda_check(cudaMemcpy(d_ahead, copied_ahead->data(), copied_ahead->size() * sizeof(std::int32_t), cudaMemcpyHostToDevice),
                       "copy copied ahead");
        }

        Tensor logits(d_logits, DType::FP32, {E + 1, T});
        Tensor x(d_x, DType::BF16, {H, T});
        Tensor outputs(d_out, DType::BF16, {H, K * T});
        MoeRouting routing{Tensor(d_ids, DType::I32, {K, T}), Tensor(d_weights, DType::FP32, {K, T}),
                           Tensor(d_sgate, DType::FP32, {T}),
                           infernix::ops::MoeColumnMask{d_mask, d_mask != nullptr ? mask_width : 0}};
        MoeDispatch dispatch = infernix::ops::carve_moe_dispatch(d_dispatch, E, K * T);

        MoeExpertSource source{};
        source.frame_base       = d_dummy_frame_base;
        source.frames           = d_frames;
        source.host_table       = d_host_table;
        source.record_stride    = kFlashNextShape.record_bytes();
        source.activation       = infernix::ops::offloaded_moe::ExpertActivation::kA16;
        source.staging_slots    = 32;
        source.tail_skip_rank   = tail_skip_rank;
        source.plan_cost_params = d_costs;
        source.prefetched       = d_ahead;

        source.cpu.request         = h_channel;
        source.cpu.message         = h_messages;
        source.cpu.message_x       = h_message_x;
        source.cpu.x               = h_cpu_x;
        source.cpu.y               = h_cpu_y;
        source.cpu.done            = h_cpu_done;
        source.cpu.sequence        = d_cpu_seq;
        source.cpu.layer           = 5;
        source.cpu.max_jobs        = max_cpu_jobs_ch;
        source.cpu.max_columns     = 64;
        source.cpu.max_job_columns = 8;

        source.fetch.request   = h_fetch_req;
        source.fetch.response  = h_fetch_resp;
        source.fetch.consumed  = h_fetch_cons;
        source.fetch.heartbeat = h_fetch_beat;
        source.fetch.sequence  = d_fetch_seq;
        source.fetch.layer     = 5;

        std::memset(static_cast<void*>(h_channel), 0, sizeof(MissRequest));
        std::memset(static_cast<void*>(h_messages), 0, sizeof(MissRequest) * infernix::ops::offloaded_moe::kMessageBuffers);
        std::memset(h_fetch_req, 0, sizeof(FetchRequest));

        const bool planned = infernix::ops::moe_route_dispatch_plan(
            logits, K, routing, dispatch, d_rlog, x, source, max_jobs, d_ws, outputs, 0);
        check(planned, "moe_route_dispatch_plan executes fused path");
        cuda_check(cudaGetLastError(), "moe_route_dispatch_plan launch");
        cuda_check(cudaDeviceSynchronize(), "moe_route_dispatch_plan sync");
        // The call sent a message (miss_request.h); its sequence stands in the channel's request.
        h_req           = h_messages + infernix::ops::offloaded_moe::message_buffer(h_channel->sequence);
        h_req->sequence = h_channel->sequence;

        cuda_check(cudaFree(d_logits), "free logits");
        cuda_check(cudaFree(d_ids), "free ids");
        cuda_check(cudaFree(d_weights), "free weights");
        cuda_check(cudaFree(d_sgate), "free sgate");
        if (d_mask != nullptr) { cuda_check(cudaFree(d_mask), "free mask"); }
        cuda_check(cudaFree(d_x), "free x");
        cuda_check(cudaFree(d_out), "free out");
        cuda_check(cudaFree(d_dispatch), "free dispatch");
        cuda_check(cudaFree(d_ws), "free ws");
        cuda_check(cudaFree(d_rlog), "free rlog");
        cuda_check(cudaFree(d_costs), "free costs");
        if (d_ahead != nullptr) { cuda_check(cudaFree(d_ahead), "free copied ahead"); }
    };

    // Case 1: width 4, the link cheaper than the CPU, max_forced_cpu_jobs = 4.
    //   - VRAM 3, 7: neither CPU nor fetch.
    //   - Pinned 20 (m=4), 21 (m=3), 22 (m=2), 24 (m=2), 23 (m=1): all on the GPU (the forced jobs keep the CPU
    //     the longer side, so every pinned miss moves back to the link).
    //   - Outside pinned RAM: 40 (m=3), 41, 60, 101, 102 (m=2), 30, 61, 103..111 (11 at m=1): the 4 narrowest
    //     to the CPU with record 0 (the service reads them through the tier), the other 12 to the fetch channel.
    const std::vector<std::vector<int>> cols_w4 = {
        {3, 20, 21, 22, 24, 40, 60, 101, 102, 103},
        {3, 20, 21, 7, 41, 30, 104, 105, 106, 107},
        {3, 20, 7, 22, 23, 40, 61, 108, 109, 110},
        {3, 20, 21, 24, 40, 41, 60, 111, 101, 102},
    };
    run_case(cols_w4, MissCostParams{50.0f, 2.0f, 100.0f, 20.0f, 16, 8, 4, 0}, /*tail_skip_rank=*/0, 16);
    check(h_req->sequence != 0 && h_req->jobs == 4,
          "width-4 fused plan sends max_forced_cpu_jobs = 4 non-pinned misses to the CPU (got " +
              std::to_string(h_req->jobs) + ")");
    const std::set<int> narrow_outside = {30, 61, 103, 104, 105, 106, 107, 108, 109, 110, 111};
    std::set<int> served;
    for (int j = 0; j < h_req->jobs; ++j) {
        const int e = h_req->expert[j];
        served.insert(e);
        check(narrow_outside.count(e) == 1 && h_req->ncols[j] == 1, "the CPU takes the narrowest non-pinned misses");
        check(h_req->record[j] == 0, "a non-pinned miss carries record 0 for the tier's read");
    }
    check(h_fetch_req->sequence != 0 && h_fetch_req->count == 12,
          "the fetch channel takes the other 12 non-pinned misses (got " + std::to_string(h_fetch_req->count) + ")");
    for (int i = 0; i < h_fetch_req->count; ++i) {
        const int e = h_fetch_req->expert[i];
        check(e < 20 || e > 24, "the fetch channel never receives a pinned RAM expert");
        check(served.insert(e).second, "no miss is both CPU-served and fetched");
    }
    check(served.size() == 16, "every non-pinned miss is CPU-served or fetched");

    // Case 2: Width 10 with wide experts (m = 10 > 8) and tight max_cpu_jobs = 2.
    // Neither wide pinned (20) nor wide unpinned (40) may enter CPU, and valid m <= 8 experts
    // must still fill up to max_cpu_jobs = 2 without dropping the layer's CPU list.
    std::vector<std::vector<int>> cols_w10(10);
    for (int t = 0; t < 10; ++t) {
        if (t < 2) {
            cols_w10[static_cast<std::size_t>(t)] = {3, 20, 40, 41, 21, 22, 23, 24, 101 + t, 120 + t};
        } else {
            cols_w10[static_cast<std::size_t>(t)] = {3, 20, 40, 7, 101 + t, 120 + t, 140 + t, 160 + t, 180 + t, 200 + t};
        }
    }
    run_case(cols_w10, MissCostParams{50.0f, 2.0f, 100.0f, 20.0f, 2, 8, 0}, /*tail_skip_rank=*/0, 16);
    check(h_req->jobs == 2, "width-10 fused plan respects max_cpu_jobs=2 without dropping valid CPU experts");
    for (int j = 0; j < h_req->jobs; ++j) {
        check(h_req->ncols[j] >= 1 && h_req->ncols[j] <= 8, "every CPU job respects max_job_columns=8");
        check(h_req->expert[j] != 20 && h_req->expert[j] != 40, "wide m=10 experts stay off CPU");
    }

    // Case 3: Tail skip (tail_skip_rank = 8) on width 1 excludes rank 8..9 misses from both CPU and fetch.
    const std::vector<std::vector<int>> cols_tail = {{3, 7, 20, 21, 22, 23, 24, 40, 41, 60}};
    // Rank 8 is unpinned 41; rank 9 is SSD 60 — both tail-skipped.
    run_case(cols_tail, MissCostParams{50.0f, 2.0f, 100.0f, 20.0f, 16, 8, 0}, /*tail_skip_rank=*/8, 16);
    for (int j = 0; j < h_req->jobs; ++j) {
        check(h_req->expert[j] != 41 && h_req->expert[j] != 60, "tail-skipped misses do not enter CPU request");
    }
    check(h_fetch_req->count == 0, "tail-skipped SSD miss does not enter fetch request");

    // Case 4: 8-lane plain decode (T = 8) with 26 pinned misses (20 at m=8, 21 at m=6, and 24 tail
    // m=1 misses 250..273) and scaled multi-lane max_cpu_jobs = 80. Verifies CPU offload scales
    // past the legacy single-lane cap of 16 while keeping high-multiplicity experts (20, 21) on GPU.
    std::vector<std::vector<int>> cols_8lane(8);
    for (int t = 0; t < 8; ++t) {
        cols_8lane[static_cast<std::size_t>(t)] = {
            3, 7, 20, (t < 6 ? 21 : 101 + t), 250 + 3 * t, 251 + 3 * t, 252 + 3 * t, 120 + t, 140 + t, 160 + t};
    }
    run_case(cols_8lane, MissCostParams{100.0f, 1.0f, 50.0f, 10.0f, 80, 8, 0}, /*tail_skip_rank=*/0, 80);
    check(h_req->sequence != 0 && h_req->jobs > 16,
          "8-lane decode spills >16 m=1 tail misses to CPU when max_cpu_jobs=80 (got " + std::to_string(h_req->jobs) + ")");
    for (int j = 0; j < h_req->jobs; ++j) {
        check(h_req->expert[j] != 20 && h_req->expert[j] != 21,
              "high-multiplicity 8-lane experts (m=8, m=6) stay on GPU");
        check(h_req->ncols[j] == 1, "only m=1 tail misses spilled to CPU in 8-lane split");
    }

    // Case 4b: the same call with the records of 20, 21 and ten of the tail copied ahead, and at most four misses from outside pinned RAM on the CPU.
    // No side takes the records copied ahead. With copied_ahead_cost the link still carries them, so the CPU takes more of the 14 other pinned ones.
    std::vector<std::int32_t> ahead(static_cast<std::size_t>(E), -1);
    std::int32_t slot = 0;
    for (const int e : {20, 21, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259}) { ahead[static_cast<std::size_t>(e)] = slot++; }
    std::array<int, 2> spilled{};
    for (const std::uint16_t counted : {0, 1}) {
        run_case(cols_8lane, MissCostParams{100.0f, 1.0f, 50.0f, 10.0f, 80, 8, 4, counted}, /*tail_skip_rank=*/0, 80, nullptr, 0, &ahead);
        spilled[counted] = h_req->jobs;
        for (int j = 0; j < h_req->jobs; ++j) {
            check(ahead[static_cast<std::size_t>(h_req->expert[j])] < 0, "the CPU takes no record that was copied ahead");
        }
    }
    check(spilled[1] > spilled[0], "records copied ahead count on the link's side where the prices say so (" + std::to_string(spilled[0]) +
                                       " and " + std::to_string(spilled[1]) + " CPU jobs)");

    // Case 5: Wide fused multi-lane verification (T = 24 > old 16-column limit, <= 32) with
    // routing.mask excluding columns 12..23 (as in n-gram tree rounds).
    //   - Pinned 20: all 24 cols -> live m = 12 (> 8, wide -> GPU)
    //   - Pinned 21: cols 0..5 + 12..23 -> raw m = 18, live m = 6 (promoted back to GPU: cheaper)
    //   - Pinned 22: cols 0..1 + 12..23 -> raw m = 14, live m = 2 (promoted back to GPU: cheaper)
    //   - Pinned 23: col 0 -> live m = 1 -> spills to CPU with ncols == 1
    //   - The non-pinned misses (300+, 340+, ...) take max_forced_cpu_jobs = 1 CPU job; the rest go to the fetch
    //     channel.
    std::vector<std::vector<int>> cols_w24(24);
    const std::vector<std::int32_t> row_valid_w24 = {8, 4, 0}; // 3 rows x width 8 -> live cols 0..11, masked 12..23
    for (int t = 0; t < 24; ++t) {
        const int e1 = (t < 6 || t >= 12) ? 21 : 300 + t;
        const int e2 = (t < 2 || t >= 12) ? 22 : 340 + t;
        const int e3 = (t == 0) ? 23 : 380 + t;
        cols_w24[static_cast<std::size_t>(t)] = {3, 7, 20, e1, e2, e3, 420 + (t % 10), 430 + (t % 10), 440 + (t % 10),
                                                 450 + (t % 10)};
    }
    run_case(cols_w24, MissCostParams{50.0f, 2.0f, 100.0f, 20.0f, 80, 8, 1, 0}, /*tail_skip_rank=*/0, 80,
             &row_valid_w24, /*mask_width=*/8);
    check(h_req->sequence != 0 && h_req->jobs == 2,
          "masked T=24 fused plan sends one non-pinned miss and live-m=1 expert 23 to CPU (got " +
              std::to_string(h_req->jobs) + ")");
    std::set<int> w24_cpu;
    for (int j = 0; j < h_req->jobs; ++j) {
        w24_cpu.insert(h_req->expert[j]);
        if (h_req->expert[j] == 23) {
            check(h_req->ncols[j] == 1, "expert 23 has live ncols=1");
        }
    }
    check(w24_cpu.count(23) == 1 && w24_cpu.count(20) == 0 && w24_cpu.count(21) == 0 && w24_cpu.count(22) == 0,
          "T=24 keeps wide 20 and cheaper-to-stage 21 and 22 on GPU and spills 23");

    cuda_check(cudaFree(d_frames), "free frames");
    cuda_check(cudaFree(d_host_table), "free host_table");
    cuda_check(cudaFree(d_dummy_frame_base), "free frame_base");
    cuda_check(cudaFree(d_cpu_seq), "free cpu_seq");
    cuda_check(cudaFree(d_fetch_seq), "free fetch_seq");
    cuda_check(cudaFreeHost(h_channel), "free req");
    cuda_check(cudaFreeHost(h_messages), "free messages");
    cuda_check(cudaFreeHost(h_message_x), "free message x");
    cuda_check(cudaFreeHost(h_cpu_x), "free cpu_x");
    cuda_check(cudaFreeHost(h_cpu_y), "free cpu_y");
    cuda_check(cudaFreeHost(h_cpu_done), "free cpu_done");
    cuda_check(cudaFreeHost(h_fetch_req), "free fetch_req");
    cuda_check(cudaFreeHost(h_fetch_resp), "free fetch_resp");
    cuda_check(cudaFreeHost(h_fetch_cons), "free fetch_cons");
    cuda_check(cudaFreeHost(h_fetch_beat), "free fetch_beat");
}

// ---- unfused fallback (T = 40 > kRouteDispatchColumns = 32) through cpu_plan_kernel

// The SSD tier's part for an unpinned record (HostExpertTier::demand serves one in place): layer 0's expert 40.
class UnpinnedRecords final : public infernix::ops::offloaded_moe::RecordProvider {
public:
    explicit UnpinnedRecords(const std::uint8_t* record) : record_(record) {}
    std::uint32_t demand(int layer, int expert) noexcept override {
        demands_.fetch_add(1, std::memory_order_relaxed);
        return layer == 0 && expert == 40 ? 1U : 0U;
    }
    [[nodiscard]] bool landed(std::uint32_t) const noexcept override { return true; }
    const std::uint8_t* wait(std::uint32_t ticket, std::uint32_t& status) noexcept override {
        if (ticket == 1U) { return record_; }
        status = ENOENT;
        return nullptr;
    }
    void done(std::uint32_t) noexcept override {}
    [[nodiscard]] int demands() const noexcept { return demands_.load(std::memory_order_relaxed); }

private:
    const std::uint8_t* record_;
    std::atomic<int> demands_{0};
};

void test_unfused_wide_multiplicity_plan() {
    constexpr int E = kExperts;
    constexpr int K = 10;
    constexpr int T = 40; // > 32: moe_route_dispatch_plan returns false, moe_experts runs cpu_plan_kernel
    constexpr int H = kFlashNextShape.hidden;
    const std::size_t record_bytes = kFlashNextShape.record_bytes();

    // Zeroed pinned host record shared by pinned misses, plus a pageable record for unpinned expert 40.
    std::uint8_t* pinned_record = nullptr;
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&pinned_record), record_bytes, cudaHostAllocMapped),
               "alloc pinned_record");
    std::memset(pinned_record, 0, record_bytes);
    std::vector<std::uint8_t> pageable_record(record_bytes, 0);

    std::vector<ExpertScales> h_scales(E);
    for (auto& s : h_scales) {
        s.alpha_gate = 1.0f;
        s.alpha_up   = 1.0f;
        s.alpha_down = 1.0f;
    }

    CpuMissService::Layer layer;
    layer.records       = pinned_record;
    layer.record_stride = record_bytes;
    layer.scales        = h_scales.data();
    // The tier's place: HostExpertTier::demand serves an unpinned record in place, as this does for expert 40.
    UnpinnedRecords unpinned(pageable_record.data());
    CpuMissService::Options opts;
    opts.records     = &unpinned;
    opts.workers     = 2;
    opts.max_jobs    = 80;
    opts.max_columns = 64;
    opts.activation  = infernix::ops::offloaded_moe::ExpertActivation::kA16;
    CpuMissService service({std::move(layer)}, opts);


    // Experts 0..9 VRAM resident; 20..23 pinned RAM; 40 pageable unpinned RAM.
    std::vector<std::int32_t> h_frames(E, -1);
    for (int e = 0; e < 10; ++e) { h_frames[static_cast<std::size_t>(e)] = 0; }
    std::vector<const std::uint8_t*> h_host_table(E, nullptr);
    for (int e = 20; e <= 23; ++e) { h_host_table[static_cast<std::size_t>(e)] = pinned_record; }

    // Route T = 40 columns:
    //   20 (pinned): all 40 cols (m=40 > 8 -> wide GPU)
    //   21 (pinned): cols 0..5   (m=6 <= 8 -> promoted back to GPU: cheaper to stage)
    //   22 (pinned): cols 0..2   (m=3 <= 8 -> promoted back to GPU: cheaper to stage)
    //   23 (pinned): col 39      (m=1, col > 31 -> spills to CPU, tests multi-word x compaction)
    //   40 (unpinned): cols 0,35 (m=2, col > 31 -> forced CPU, read through the RecordProvider)
    //   Remaining slots: VRAM-resident 0..9.
    std::vector<float> h_logits(static_cast<std::size_t>(E + 1) * T, -100.0f);
    for (int t = 0; t < T; ++t) {
        std::vector<int> picks;
        picks.push_back(20);
        if (t < 6) { picks.push_back(21); }
        if (t < 3) { picks.push_back(22); }
        if (t == 39) { picks.push_back(23); }
        if (t == 0 || t == 35) { picks.push_back(40); }
        for (int e = 0; static_cast<int>(picks.size()) < K; ++e) { picks.push_back(e); }
        for (int r = 0; r < K; ++r) {
            h_logits[static_cast<std::size_t>(t) * (E + 1) + picks[static_cast<std::size_t>(r)]] =
                20.0f - static_cast<float>(r);
        }
        h_logits[static_cast<std::size_t>(t) * (E + 1) + E] = 0.0f;
    }

    const int max_jobs           = std::min(E, K * T);
    const std::size_t disp_bytes = infernix::ops::moe_dispatch_bytes(E, K * T);
    const std::size_t ws_bytes   = infernix::ops::moe_experts_workspace_bytes(
        kFlashNextShape, max_jobs, K * T, T, infernix::ops::offloaded_moe::ExpertActivation::kA16,
        infernix::ops::offloaded_moe::WideA16::kExact);

    std::int32_t* d_frames            = nullptr;
    const std::uint8_t** d_host_table = nullptr;
    ExpertScales* d_scales            = nullptr;
    std::uint8_t* d_frame_base        = nullptr;
    std::uint8_t* d_staging_base      = nullptr;
    float* d_logits                   = nullptr;
    std::int32_t* d_ids               = nullptr;
    float* d_weights                  = nullptr;
    float* d_sgate                    = nullptr;
    std::uint16_t* d_x                = nullptr;
    std::uint16_t* d_out              = nullptr;
    void* d_dispatch                  = nullptr;
    void* d_ws                        = nullptr;
    std::int32_t* d_rlog              = nullptr;

    cuda_check(cudaMalloc(&d_frames, E * sizeof(std::int32_t)), "alloc frames");
    cuda_check(cudaMalloc(&d_host_table, E * sizeof(const std::uint8_t*)), "alloc host_table");
    cuda_check(cudaMalloc(&d_scales, E * sizeof(ExpertScales)), "alloc scales");
    cuda_check(cudaMalloc(&d_frame_base, record_bytes), "alloc frame_base");
    cuda_check(cudaMalloc(&d_staging_base, record_bytes * 16), "alloc staging_base");
    cuda_check(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)), "alloc logits");
    cuda_check(cudaMalloc(&d_ids, static_cast<std::size_t>(K) * T * sizeof(std::int32_t)), "alloc ids");
    cuda_check(cudaMalloc(&d_weights, static_cast<std::size_t>(K) * T * sizeof(float)), "alloc weights");
    cuda_check(cudaMalloc(&d_sgate, static_cast<std::size_t>(T) * sizeof(float)), "alloc sgate");
    cuda_check(cudaMalloc(&d_x, static_cast<std::size_t>(H) * T * sizeof(std::uint16_t)), "alloc x");
    cuda_check(cudaMalloc(&d_out, static_cast<std::size_t>(H) * K * T * sizeof(std::uint16_t)), "alloc out");
    cuda_check(cudaMalloc(&d_dispatch, disp_bytes), "alloc dispatch");
    cuda_check(cudaMalloc(&d_ws, ws_bytes), "alloc ws");
    cuda_check(cudaMalloc(&d_rlog, static_cast<std::size_t>(K) * T * sizeof(std::int32_t)), "alloc rlog");

    cuda_check(cudaMemcpy(d_frames, h_frames.data(), E * sizeof(std::int32_t), cudaMemcpyHostToDevice), "copy frames");
    cuda_check(cudaMemcpy(d_host_table, h_host_table.data(), E * sizeof(const std::uint8_t*), cudaMemcpyHostToDevice),
               "copy host_table");
    cuda_check(cudaMemcpy(d_scales, h_scales.data(), E * sizeof(ExpertScales), cudaMemcpyHostToDevice), "copy scales");
    cuda_check(cudaMemset(d_frame_base, 0, record_bytes), "zero frame_base");
    cuda_check(cudaMemset(d_staging_base, 0, record_bytes * 16), "zero staging_base");
    cuda_check(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice),
               "copy logits");
    cuda_check(cudaMemset(d_x, 0, static_cast<std::size_t>(H) * T * sizeof(std::uint16_t)), "zero x");
    cuda_check(cudaMemset(d_out, 0, static_cast<std::size_t>(H) * K * T * sizeof(std::uint16_t)), "zero out");

    const MissCostParams cost{50.0f, 2.0f, 100.0f, 20.0f, 80, 8, 0};
    MissCostParams* d_costs = nullptr;
    cuda_check(cudaMalloc(&d_costs, sizeof(cost)), "alloc costs");
    cuda_check(cudaMemcpy(d_costs, &cost, sizeof(cost), cudaMemcpyHostToDevice), "copy costs");

    Tensor logits(d_logits, DType::FP32, {E + 1, T});
    Tensor x(d_x, DType::BF16, {H, T});
    Tensor outputs(d_out, DType::BF16, {H, K * T});
    MoeRouting routing{Tensor(d_ids, DType::I32, {K, T}), Tensor(d_weights, DType::FP32, {K, T}),
                       Tensor(d_sgate, DType::FP32, {T})};
    MoeDispatch dispatch = infernix::ops::carve_moe_dispatch(d_dispatch, E, K * T);

    MoeExpertSource source{};
    source.frame_base       = d_frame_base;
    source.frames           = d_frames;
    source.host_table       = d_host_table;
    source.record_stride    = record_bytes;
    source.scales           = d_scales;
    source.activation       = infernix::ops::offloaded_moe::ExpertActivation::kA16;
    source.staging_base     = d_staging_base;
    source.staging_slots    = 16;
    source.cpu              = service.channel(0);
    source.plan_cost_params = d_costs;

    const bool planned = infernix::ops::moe_route_dispatch_plan(
        logits, K, routing, dispatch, d_rlog, x, source, max_jobs, d_ws, outputs, 0);
    check(!planned, "T=40 (>32) falls back to unfused cpu_plan_kernel");

    service.wake();
    infernix::ops::moe_experts(x, dispatch, source, K, max_jobs, d_ws, outputs, 0, /*wait_for_cpu=*/false,
                               /*cpu_planned=*/false);
    infernix::ops::moe_experts_cpu_wait(x, dispatch, source, max_jobs, d_ws, outputs, 0);
    cuda_check(cudaGetLastError(), "unfused wide moe_experts launch");
    cuda_check(cudaDeviceSynchronize(), "unfused wide moe_experts sync");

    const MoeCpuChannel ch = service.channel(0);
    check(ch.request->sequence != 0 && ch.request->jobs == 2,
          "T=40 unfused cpu_plan_kernel sends the unpinned miss and live-m=1 spill 23 to CPU (got " +
              std::to_string(ch.request->jobs) + ")");
    std::set<int> cpu_experts;
    for (int j = 0; j < ch.request->jobs; ++j) {
        cpu_experts.insert(ch.request->expert[j]);
        for (int c = 0; c < ch.request->ncols[j]; ++c) {
            check(ch.request->column[j][c] >= 0 && ch.request->column[j][c] < 3,
                  "T=40 cpu_plan_kernel compacts used columns {0,35,39} into [0,3)");
        }
    }
    check(cpu_experts == std::set<int>({23, 40}),
          "T=40 unfused planner keeps wide 20 and cheaper-to-stage 21 and 22 on GPU and offloads {23,40}");
    check(unpinned.demands() == 1, "T=40 unfused planner's CPU job read unpinned expert 40 through the tier");
    check(*reinterpret_cast<const volatile std::uint32_t*>(ch.status) == 0,
          "T=40 CpuMissService finished with status 0");

    cuda_check(cudaFree(d_frames), "free frames");
    cuda_check(cudaFree(d_host_table), "free host_table");
    cuda_check(cudaFree(d_scales), "free scales");
    cuda_check(cudaFree(d_frame_base), "free frame_base");
    cuda_check(cudaFree(d_staging_base), "free staging_base");
    cuda_check(cudaFree(d_logits), "free logits");
    cuda_check(cudaFree(d_ids), "free ids");
    cuda_check(cudaFree(d_weights), "free weights");
    cuda_check(cudaFree(d_sgate), "free sgate");
    cuda_check(cudaFree(d_x), "free x");
    cuda_check(cudaFree(d_out), "free out");
    cuda_check(cudaFree(d_dispatch), "free dispatch");
    cuda_check(cudaFree(d_ws), "free ws");
    cuda_check(cudaFree(d_rlog), "free rlog");
    cuda_check(cudaFree(d_costs), "free costs");
    cuda_check(cudaFreeHost(pinned_record), "free pinned_record");
}

} // namespace

int main() try {
    test_calibration();
    test_skew_controller();
    if (failures != 0) {
        std::cerr << failures << " host check(s) failed\n";
        return 1;
    }

    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { return 77; }

    test_fused_multiplicity_plan();
    test_unfused_wide_multiplicity_plan();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "multiplicity planner: all checks passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "UNCAUGHT EXCEPTION: " << e.what() << "\n";
    return 1;
}
