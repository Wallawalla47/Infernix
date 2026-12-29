#pragma once

// The CPU expert engine's worker team (docs/maintainer/qwen3_8-flash-next-design.md §10.3).
//
// A round runs phases separated by barriers, each handing out work through an atomic counter so
// that faster cores (P-cores on hybrid CPUs) take more of it: A4 quantization (A16 encoding) of every
// job's columns, the gate/up 16-intermediate units with SwiGLU and A4 of h (A16: h in BF16, then its
// encoding in a phase of its own, since h's column exponent spans all units), then the down row
// groups. Sums are exact int64, so the output bits do not depend on N, the ISA, which worker took
// which item, or the order in which workers finish; they equal expert_forward's (A16:
// expert_forward_a16's; two-term A4, NarrowA16::kA4Residual: expert_forward_a4r's). The 8-bit
// activation rounds (CpuExpertJob::a8) fix each output's FP32 order by its row instead (GGUF jobs:
// ggml_expert.h's a8 functions; NVFP4 W4A16 jobs: expert_forward_a8's, w4a8_expert.h), with the
// same independence.
//
// The calling thread is worker 0 and starts computing at once. Idle workers spin for a bounded
// time, then park on a futex (std::atomic::wait).
//
// GGUF rounds (both activation routes) run the same items without barriers between the phases: a
// job's gate/up units wait for its own x encodes, the worker that completes a job's last unit encodes
// that job's h, and its down items wait for that job alone, so a slow core's last item delays one job,
// not the round. The items and their arithmetic are the phased round's, so the bits are too. Measured
// 2026-10-28 (candidates §27 CX-01; RTX 5090 + i9-13900K, 16 workers): IQ3_S DFlash2 decode after 8K
// +0.7..+0.85 %, team op 16x1 1035 -> 909 us (with the v2 rows); the NVFP4 rounds keep the phases,
// where it measured -0.16..-0.50 % (Dense8 MTP-3 decode).
//
// MXFP4 rounds (Mistral 5's banks) wait per job too, and encode each distinct input column once: a token's ten experts
// read the same column. Their claims shrink towards the end of a phase, since most rounds are of one to three jobs. In
// such a round several workers encode a column's h, in slices, and a worker that waits fetches the records of the claim
// it holds into its L2: the round is bounded by the records' way from memory.

#include "ops/offloaded_sparse_moe/cpu/a4r_expert.h"
#include "ops/offloaded_sparse_moe/cpu/ggml_expert.h"
#include "ops/offloaded_sparse_moe/cpu/mxfp4_expert.h"
#include "ops/offloaded_sparse_moe/cpu/w4a16_expert.h"
#include "ops/offloaded_sparse_moe/cpu/w4a4_expert.h"
#include "ops/offloaded_sparse_moe/cpu/w4a8_expert.h"

#include "core/scoped_threads.h"
#include "infernix/ops/expert_lora_factors.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <thread>
#include <vector>

namespace infernix::ops::offloaded_moe {

struct CpuExpertJob {
    const std::uint8_t* record = nullptr;
    const std::uint32_t* csf   = nullptr; // an NVFP4 record's CSF table (csf_record.h), or null: expanded
    ExpertScales scales{};
    GgmlExpertFormat ggml{};                // a GGUF bank's record (ggml_expert.h); scales unused
    // An MXFP4 record whose down matrix is in the tall form (mxfp4_tall.h): its rows' references [H]. Null: as stored.
    // Every job of a round has it or none.
    const std::uint8_t* refs = nullptr;
    // A job of a call on the 8-bit activation route (MissRequest::a8): a GGUF job takes ggml_expert.h's a8
    // functions, an NVFP4 W4A16 job (activation kA16) w4a8_expert.h's. Every job of a round has the same value.
    bool a8   = false;
    // A W4A4 team's (Options::a16_jobs) job on 16-bit activations (MissRequest::a16): the exact W4A16 route over
    // `scales` (the stored multipliers). Every job of a round has the same value.
    bool a16  = false;
    // The layer's low-rank factors (host memory), the expert's place in them and the columns that take its terms (bit c: column c): their y holds all three. A column
    // left out takes the always-on ranks alone (ExpertLoraFactors::Rows::always).
    const ExpertLoraFactors* lora = nullptr;
    int expert       = 0;
    unsigned adapted = 0;
    int ncols = 0;                          // 1..kMaxColumns
    const std::uint16_t* x[kMaxColumns]{};  // BF16 [H] per column (H: the team's shape.hidden)
    std::uint16_t* y[kMaxColumns]{};        // BF16 [H] per column

    [[nodiscard]] Rg16Record rg16() const noexcept { return {record, csf}; }
};

// A liveness word the device watches (CpuMissService's heartbeat) and its writer's counter. At
// namespace scope: a struct nested in CpuExpertTeam cannot carry default member initializers and
// also be the braced default argument of a CpuExpertTeam member (its initializers are parsed only
// once the enclosing class is complete; GCC bug 96645, and Clang rejects it the same way).
struct CpuExpertHeartbeat {
    volatile std::uint32_t* word = nullptr;
    std::uint32_t* count         = nullptr;
};

class CpuExpertTeam {
public:
    struct Options {
        int workers         = 1;  // including the calling thread
        CpuIsa isa          = best_cpu_isa();
        int max_jobs        = 16; // per round
        int spin_iterations = 1 << 16; // pause-loop iterations before parking
        int prefetch_bytes  = kDefaultPrefetchBytes; // calibrated on the target (§14.2)
        ExpertActivation activation = ExpertActivation::kA4; // of every job's expert
        // The arithmetic of kA16 jobs: exact, or the two-term A4 of expert-a4-residual-decode
        // (a4r_expert.h; NVFP4 banks at Flash-Next's geometry), which must equal the GPU calls' choice.
        NarrowA16 narrow_a16 = NarrowA16::kExact;
        bool ggml = false; // jobs may be GGUF records (ggml_expert.h; activation kA16)
        bool ggml_a8 = false; // GGUF jobs may take the 8-bit activation route (CpuExpertJob::a8; needs ggml)
        // NVFP4 W4A16 jobs may take the 8-bit activation route (CpuExpertJob::a8; w4a8_expert.h; needs
        // activation kA16).
        bool nvfp4_a8 = false;
        // A W4A4 team (activation kA4) whose jobs may also take the exact W4A16 route (CpuExpertJob::a16; Qwen4Exp's
        // MoeConfig::a16_decode): both arithmetics' buffers.
        bool a16_jobs = false;
        // Every job is an MXFP4 expert (mxfp4_expert_rg16_v1, mxfp4_expert.h: Mistral 5's banks, shape kMistral5Shape,
        // activation kA16): the exact A16 route through the routed experts' clamped ReLU² of this clamp scale (the
        // checkpoint's activation_tanh_clamp_scale). A job with CpuExpertJob::a8 rounds x and h to MXFP8 first
        // (mxfp8_round).
        bool mxfp4 = false;
        float mxfp4_clamp = 16.0F;
        bool mxfp4_tall = false; // MXFP4 jobs may have down matrices in the tall form (CpuExpertJob::refs)
        bool lora = false;       // jobs may have low-rank terms (CpuExpertJob::lora)
        // Every job's expert geometry: Flash-Next's for every bank, or another registered one
        // (w4a4_expert.h) for NVFP4 A16 banks and an fp8_shape one for block-FP8 banks (ggml).
        ExpertShape shape = kFlashNextShape;
        // Optional: the logical CPUs (a mask, bit i: CPU i) worker i may run on; 0 or a missing entry
        // leaves it unpinned (worker 0 is the caller, not pinned here).
        std::vector<std::uint64_t> cpus;
    };

    explicit CpuExpertTeam(Options options);
    ~CpuExpertTeam();
    CpuExpertTeam(const CpuExpertTeam&)            = delete;
    CpuExpertTeam& operator=(const CpuExpertTeam&) = delete;

    // Computes every job; returns when all outputs are written. Not reentrant. The calling thread
    // advances `heartbeat` after each item it completes, so a long round stays alive to the device
    // while a hung worker (worker 0 then waits at a barrier or for a job's items) still stops it.
    void run(std::span<const CpuExpertJob> jobs, CpuExpertHeartbeat heartbeat = {});

    [[nodiscard]] int workers() const { return workers_; }
    [[nodiscard]] CpuIsa isa() const { return isa_; }
    [[nodiscard]] ExpertActivation activation() const { return activation_; }
    [[nodiscard]] NarrowA16 narrow_a16() const { return narrow_a16_; }
    [[nodiscard]] const ExpertShape& shape() const { return shape_; }

private:

    void worker_main(int w);
    void run_tile(std::span<const CpuExpertJob> jobs, CpuExpertHeartbeat heartbeat);
    void work(int w);
    // A round with adapted columns: their gate and up terms first, a barrier, the round, a barrier, their down terms.
    void round(int w);
    // Job j's terms for its gate/up items, null when none of its columns has any.
    const CpuExpertTerms* terms_of(int j, CpuExpertTerms& terms) const;
    [[nodiscard]] static unsigned termed_columns(const CpuExpertJob& job) noexcept; // the columns with any term, as bits
    void work_a16(int w);
    void work_a4r(int w);
    void work_a8(int w);
    void work_ggml(int w);
    void work_ggml_a8(int w);
    void work_mxfp4(int w);
    void down_tall(int w);
    // The GGUF rounds' driver: x items (x_per_job per job), then unit items (units_per_job), each job's
    // h once its units are done (h_job, by the worker completing its last unit), then down items
    // (down_per_job), with per-job waits instead of barriers. Every item callable takes the item index.
    template <class XItem, class UnitItem, class HJob, class DownItem>
    void flow(int w, int x_per_job, int units_per_job, int down_per_job, XItem&& x_item, UnitItem&& unit_item,
              HJob&& h_job, DownItem&& down_item);
    void barrier();
    // Worker 0's beat after an item.
    void beat(int w) const {
        if (w == 0 && heartbeat_.word != nullptr) { *heartbeat_.word = ++*heartbeat_.count; }
    }

    int workers_;
    CpuIsa isa_;
    int max_jobs_;
    int spin_iterations_;
    int prefetch_bytes_;
    ExpertShape shape_;
    std::vector<canon::A4Block> x_gate_; // [job][col][kGateUpBlocks]
    std::vector<canon::A4Block> x_up_;
    std::vector<canon::A4Block> h_; // [job][col][kHBlocks], shared between the phases
    std::vector<A16CpuBlock> x16_; // A16 jobs: [job][col][shape_.gate_up_blocks()]
    std::vector<A16CpuBlock> h16_; // A16 jobs: [job][col][shape_.h_blocks()]
    std::vector<std::uint8_t> x16n_, h16n_; // their narrow flags, indexed as x16_ / h16_
    std::vector<std::uint16_t> hv_;    // A16 jobs: BF16 h [job][col][shape_.intermediate]
    std::vector<int> x_exp_, h_exp_;   // A16 jobs: column exponents [job][col]
    // Two-term A4 jobs (narrow_a16 kA4Residual): x and h terms [job][col][term][blocks] and row
    // scales [job][col]; h in BF16 is hv_.
    std::vector<canon::A4Block> xr_, hr_;
    std::vector<float> x_scale_, h_scale_;
    // NVFP4 W4A16 jobs on the 8-bit route (options nvfp4_a8): x and h quantized [job][col][slices] (H / 32 and
    // I / 32 slices; h in BF16 is hv_), and per [job][h slice] how many of its two units are done (the second
    // quantizes it; reset by run()).
    std::vector<CpuW4A8Slice> x8_, h8_;
    std::vector<std::atomic<int>> h8_units_;
    NarrowA16 narrow_a16_ = NarrowA16::kExact;
    std::vector<CpuLimbSlice> xg_, hg_; // ggml jobs: [job][col][H / 32], [job][col][I / 32] (the team's shape)
    std::vector<CpuA8Slice> xa_, ha_;   // ggml jobs on the 8-bit route: the same shapes
    ExpertActivation activation_;
    // Options::lora: BF16 [job][col][2 I] gate and up terms, the round's adapted columns (packed as round_columns_) and what they need.
    std::vector<std::uint16_t> terms_;
    std::vector<std::int32_t> adapted_columns_;
    bool lora_gate_up_ = false, lora_down_ = false;
    bool ggml_ = false;
    bool a16_jobs_ = false; // Options::a16_jobs
    bool mxfp4_ = false;    // Options::mxfp4
    std::vector<std::uint16_t> relu2_; // MXFP4 teams: the clamped ReLU² of every BF16 input (mxfp4_relu2_table)
    std::span<const CpuExpertJob> jobs_;
    CpuExpertHeartbeat heartbeat_;
    // GGUF rounds, per job: x items not yet done, units not yet done, and whether its h is ready (reset by run()).
    std::vector<std::atomic<int>> x_left_, units_left_, h_ready_;
    // MXFP4 rounds (set by run()): the distinct input columns, each job column's place among them ([job][col]), and per
    // job its columns whose h is not yet encoded (units_left_: its up claims not yet done). x16_, x16n_ and x_exp_ hold
    // the distinct columns.
    std::vector<const std::uint16_t*> inputs_;
    std::vector<std::int32_t> input_of_;
    std::vector<std::atomic<int>> h_left_; // h_slices_ a column
    std::vector<std::atomic<int>> h_peak_; // [job][col]: the largest magnitude bits of the h its up claims wrote
    int h_slices_ = 1;
    bool several_ = false; // a job of the round has several columns: the distinct inputs' quads are
                           // worked out too
    std::vector<UpQuads> x_quads_;
    // Rounds whose down matrices are in the tall form: each column's live hidden units, per band of
    // a job's rows the sums of each part of the blocks and the parts not yet summed, and each
    // worker's room for the lines it gathers.
    bool tall_ = false;
    std::vector<tall::LiveUnits> live_;            // [job][col]
    std::vector<tall::BandSums> band_sums_;        // [job][band][part][col]
    std::vector<std::atomic<int>> band_left_;      // [job][band]
    std::vector<std::unique_ptr<tall::Codes>> codes_; // [worker]
    // NVFP4 rounds' per-column phases hand out only the round's real columns (set by run()): every column as
    // job * kMaxColumns + col, and the A4 round's x encodes as (job * kMaxColumns + col) * 2 + up (up only for
    // an expert whose up input scale differs from its gate's). Walking every job's kMaxColumns slots instead
    // took a contended counter increment per empty slot (a one-column job used 8 of the A4 round's 128).
    std::vector<std::int32_t> round_columns_, a4_x_columns_;

    alignas(64) std::atomic<std::uint64_t> epoch_{0};
    alignas(64) std::atomic<int> sleepers_{0};
    alignas(64) std::atomic<int> arrived_{0};
    alignas(64) std::atomic<std::uint32_t> barrier_generation_{0};
    alignas(64) std::atomic<int> finished_{0};
    alignas(64) std::atomic<int> next_quantize_{0};
    alignas(64) std::atomic<int> next_unit_{0};
    alignas(64) std::atomic<int> next_encode_h_{0};
    alignas(64) std::atomic<int> next_rows_{0};
    alignas(64) std::atomic<int> next_terms_{0}, next_added_{0};
    alignas(64) std::atomic<int> inputs_left_{0}; // MXFP4 rounds: distinct inputs not yet encoded
    alignas(64) std::atomic<bool> stop_{false};
    // Last: destroyed first, after it has stopped and joined the workers (also when a later worker failed to start).
    ScopedThreads threads_{[this] {
        stop_.store(true, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_release);
        epoch_.notify_all();
    }};
};

} // namespace infernix::ops::offloaded_moe
