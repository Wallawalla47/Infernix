#include "ops/offloaded_sparse_moe/cpu/expert_team.h"

#include "ops/expert_lora/cpu_expert_lora.h"

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#endif

#include <algorithm>
#include <array>
#include <stdexcept>

#if defined(__x86_64__) || defined(_M_X64)
#    include <immintrin.h>
#endif
#if defined(__linux__)
#    include <pthread.h>
#    include <sched.h>
#endif

namespace infernix::ops::offloaded_moe {
namespace {

inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

void pin_current_thread(std::uint64_t cpus) {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c = 0; c < 64; ++c) {
        if (((cpus >> c) & 1U) != 0) { CPU_SET(c, &set); }
    }
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#elif defined(_WIN32)
    (void)SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(cpus));
#else
    (void)cpus;
#endif
}

// Four cache lines of a record on their way into this core's L2.
inline void fetch_ahead(const std::uint8_t* record) {
#if defined(__x86_64__) || defined(_M_X64)
    const char* p = reinterpret_cast<const char*>(record);
    // Written out: of a loop over the four, MSVC keeps the first alone.
    _mm_prefetch(p, _MM_HINT_T1);
    _mm_prefetch(p + 64, _MM_HINT_T1);
    _mm_prefetch(p + 128, _MM_HINT_T1);
    _mm_prefetch(p + 192, _MM_HINT_T1);
#else
    (void)record;
#endif
}

inline void raise(std::atomic<int>& peak, int value) {
    int seen = peak.load(std::memory_order_relaxed);
    while (seen < value && !peak.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {}
}

// The parts of a matrix's blocks in which a round over the tall form (mxfp4_tall.h) packs its live units and sums its bands.
constexpr int kTallParts = 4;

// A prompt may send 512 experts at once. Reuse the team's intermediate
// buffers across tiles so that the up results are still hot for down.
constexpr int kTallJobs = 16;

// A job column's x blocks and h blocks, `x_blocks` and `h_blocks` per column.
std::size_t xs_index(int job, int col, int x_blocks = kGateUpBlocks) {
    return (static_cast<std::size_t>(job) * kMaxColumns + col) * x_blocks;
}

std::size_t h_index(int job, int col, int h_blocks = kHBlocks) {
    return (static_cast<std::size_t>(job) * kMaxColumns + col) * h_blocks;
}

} // namespace

CpuExpertTeam::CpuExpertTeam(Options options)
    : workers_(options.workers), isa_(options.isa), max_jobs_(options.max_jobs),
      spin_iterations_(options.spin_iterations), prefetch_bytes_(options.prefetch_bytes),
      shape_(options.shape), activation_(options.activation), ggml_(options.ggml), a16_jobs_(options.a16_jobs),
      mxfp4_(options.mxfp4) {
    const int capacity = mxfp4_ && options.mxfp4_tall ? std::min(max_jobs_, kTallJobs) : max_jobs_;
    if (mxfp4_) {
        // MXFP4 banks: Mistral 5's geometry, exact sums (mxfp4_expert.h). An a8 job only rounds its inputs first.
        if (shape_ != kMistral5Shape || activation_ != ExpertActivation::kA16 || ggml_ || options.ggml_a8 ||
            options.nvfp4_a8 || a16_jobs_ || options.narrow_a16 != NarrowA16::kExact) {
            throw std::invalid_argument("CpuExpertTeam: MXFP4 experts take the exact A16 route at Mistral 5's geometry");
        }
        relu2_.resize(65536);
        mxfp4_relu2_table(options.mxfp4_clamp, relu2_.data());
        const auto jobs = static_cast<std::size_t>(std::max(capacity, 0));
        units_left_     = std::vector<std::atomic<int>>(jobs);
        h_left_         = std::vector<std::atomic<int>>(jobs);
        h_peak_         = std::vector<std::atomic<int>>(jobs * kMaxColumns);
        input_of_.resize(jobs * kMaxColumns);
        inputs_.reserve(jobs * kMaxColumns);
        if (options.mxfp4_tall) {
            const auto bands = jobs * static_cast<std::size_t>(shape_.hidden / tall::kRows);
            live_.resize(jobs);
            band_sums_.resize(bands * kTallParts * kMaxColumns);
            live_left_ = std::vector<std::atomic<int>>(jobs);
            band_left_ = std::vector<std::atomic<int>>(bands);
        }
    } else if (!registered_shape(shape_) ||
               (shape_ != kFlashNextShape && (activation_ != ExpertActivation::kA16 || (ggml_ && !fp8_shape(shape_))))) {
        // Another geometry than Flash-Next's: NVFP4 A16 banks, and block-FP8 banks at fp8_shape (the jobs' formats are
        // checked per call: a GGUF pair needs Flash-Next's, ggml_cpu_supported).
        throw std::invalid_argument("CpuExpertTeam: this expert geometry is registered for NVFP4 A16 and block-FP8 banks only");
    }
    if (workers_ < 1 || workers_ > shape_.h_blocks()) {
        throw std::invalid_argument("CpuExpertTeam: workers must be in [1, I / 16]");
    }
    if (max_jobs_ < 1) { throw std::invalid_argument("CpuExpertTeam: max_jobs must be positive"); }
    if (!cpu_isa_supported(isa_)) { throw std::invalid_argument("CpuExpertTeam: unsupported CPU ISA"); }
    if (ggml_ && activation_ != ExpertActivation::kA16) {
        throw std::invalid_argument("CpuExpertTeam: GGUF experts take the A16 activation");
    }
    if (a16_jobs_ && (activation_ != ExpertActivation::kA4 || ggml_ || options.narrow_a16 != NarrowA16::kExact ||
                      options.nvfp4_a8)) {
        throw std::invalid_argument("CpuExpertTeam: exact W4A16 jobs beside W4A4 ones need a W4A4 NVFP4 team");
    }
    narrow_a16_ = options.narrow_a16;
    if (narrow_a16_ == NarrowA16::kA4Residual &&
        (activation_ != ExpertActivation::kA16 || ggml_ || shape_ != kFlashNextShape)) {
        throw std::invalid_argument("CpuExpertTeam: two-term A4 jobs need NVFP4 W4A16 experts of Flash-Next's geometry");
    }
    if (narrow_a16_ == NarrowA16::kA4Residual) {
        constexpr int kTerms = canon::kA4ResidualTerms;
        xr_.resize(xs_index(max_jobs_, 0) * kTerms);
        hr_.resize(h_index(max_jobs_, 0) * kTerms);
        x_scale_.resize(static_cast<std::size_t>(max_jobs_) * kMaxColumns);
        h_scale_.resize(static_cast<std::size_t>(max_jobs_) * kMaxColumns);
    }
    if (ggml_) {
        x_left_     = std::vector<std::atomic<int>>(static_cast<std::size_t>(max_jobs_));
        units_left_ = std::vector<std::atomic<int>>(static_cast<std::size_t>(max_jobs_));
        h_ready_    = std::vector<std::atomic<int>>(static_cast<std::size_t>(max_jobs_));
        const std::size_t columns = static_cast<std::size_t>(max_jobs_) * kMaxColumns;
        xg_.resize(columns * static_cast<std::size_t>(shape_.hidden / 32));
        hg_.resize(columns * static_cast<std::size_t>(shape_.intermediate / 32));
        if (options.ggml_a8) {
            xa_.resize(columns * static_cast<std::size_t>(shape_.hidden / 32));
            ha_.resize(columns * static_cast<std::size_t>(shape_.intermediate / 32));
        }
    }
    if (options.nvfp4_a8) {
        if (activation_ != ExpertActivation::kA16) {
            throw std::invalid_argument("CpuExpertTeam: 8-bit NVFP4 jobs need experts without activation scales (kA16)");
        }
        const std::size_t columns = static_cast<std::size_t>(max_jobs_) * kMaxColumns;
        const int h_slices        = shape_.intermediate / 32;
        x8_.resize(columns * static_cast<std::size_t>(shape_.hidden / 32));
        h8_.resize(columns * static_cast<std::size_t>(h_slices));
        h8_units_ = std::vector<std::atomic<int>>(static_cast<std::size_t>(max_jobs_) * h_slices);
    }
    if (activation_ == ExpertActivation::kA16 || a16_jobs_) {
        x16_.resize(xs_index(capacity, 0, shape_.gate_up_blocks()));
        h16_.resize(h_index(capacity, 0, shape_.h_blocks()));
        x16n_.resize(x16_.size());
        h16n_.resize(h16_.size());
        hv_.resize(static_cast<std::size_t>(capacity) * kMaxColumns * shape_.intermediate);
        x_exp_.resize(static_cast<std::size_t>(capacity) * kMaxColumns);
        h_exp_.resize(static_cast<std::size_t>(capacity) * kMaxColumns);
    }
    if (options.lora) {
        terms_.resize(static_cast<std::size_t>(capacity) * kMaxColumns * 2 * shape_.intermediate);
        hv_.resize(static_cast<std::size_t>(capacity) * kMaxColumns * shape_.intermediate); // a W4A4 team keeps h in BF16 too
        adapted_columns_.reserve(static_cast<std::size_t>(capacity) * kMaxColumns);
    }
    if (activation_ != ExpertActivation::kA16) {
        x_gate_.resize(xs_index(max_jobs_, 0));
        x_up_.resize(xs_index(max_jobs_, 0));
        h_.resize(h_index(max_jobs_, 0));
    }
    round_columns_.reserve(static_cast<std::size_t>(capacity) * kMaxColumns);
    a4_x_columns_.reserve(static_cast<std::size_t>(capacity) * kMaxColumns * 2);
    threads_.reserve(static_cast<std::size_t>(workers_ - 1));
    for (int w = 1; w < workers_; ++w) {
        const std::uint64_t cpus = w < static_cast<int>(options.cpus.size()) ? options.cpus[static_cast<std::size_t>(w)] : 0;
        threads_.start([this, w, cpus] {
            if (cpus != 0) { pin_current_thread(cpus); }
            worker_main(w);
        });
    }
}

CpuExpertTeam::~CpuExpertTeam() { threads_.join(); }

void CpuExpertTeam::barrier() {
    if (workers_ == 1) { return; }
    const std::uint32_t generation = barrier_generation_.load(std::memory_order_acquire);
    if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == workers_) {
        arrived_.store(0, std::memory_order_relaxed);
        barrier_generation_.store(generation + 1, std::memory_order_release);
        return;
    }
    while (barrier_generation_.load(std::memory_order_acquire) == generation) { cpu_relax(); }
}

// The A16 round (design §16.2.1): the same item scheme as the A4 round, with x encoded under each
// column's exponent, h kept in BF16 by Phase A and encoded under its own column exponent in Phase
// A' (that exponent spans all I / 16 units of a column), then Phase B on the encoded h.
void CpuExpertTeam::work_a16(int w) {
    const int n_jobs = static_cast<int>(jobs_.size());
    constexpr int kRowsPerItem = 4;
    const auto column = [](int job, int col) { return static_cast<std::size_t>(job) * kMaxColumns + col; };
    const int hidden = shape_.hidden, intermediate = shape_.intermediate;
    const int x_blocks = shape_.gate_up_blocks(), h_blocks = shape_.h_blocks();
    const int down_items = shape_.down_row_groups() / kRowsPerItem;

    // Phase 0: x encoded in slices of a column's blocks. Every slice derives the column exponent
    // itself (an H-element scan), so no slice waits for another; slice 0 stores it.
    constexpr int kSlices = 8;
    const int slice_blocks = x_blocks / kSlices; // 20 or 24
    const int encode_items = static_cast<int>(round_columns_.size()) * kSlices;
    for (int i = next_quantize_.fetch_add(1, std::memory_order_relaxed); i < encode_items;
         i = next_quantize_.fetch_add(1, std::memory_order_relaxed)) {
        const int slice = i % kSlices, packed = round_columns_[static_cast<std::size_t>(i / kSlices)];
        const int j = packed / kMaxColumns, c = packed % kMaxColumns;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const int emax = canon::a16_column_exponent(job.x[c], hidden);
        if (slice == 0) { x_exp_[column(j, c)] = emax; }
        encode_a16_blocks(job.x[c], emax, slice * slice_blocks, (slice + 1) * slice_blocks,
                          &x16_[xs_index(j, c, x_blocks)], &x16n_[xs_index(j, c, x_blocks)]);
        beat(w);
    }
    barrier();
    // Phase A: gate/up units with SwiGLU, h in BF16.
    const int unit_items = n_jobs * h_blocks;
    for (int i = next_unit_.fetch_add(1, std::memory_order_relaxed); i < unit_items;
         i = next_unit_.fetch_add(1, std::memory_order_relaxed)) {
        const int j = i / h_blocks, u = i % h_blocks;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const A16CpuBlock* xb[kMaxColumns];
        const std::uint8_t* xn[kMaxColumns];
        std::uint16_t* hv[kMaxColumns];
        int exps[kMaxColumns];
        for (int c = 0; c < job.ncols; ++c) {
            xb[c]   = &x16_[xs_index(j, c, x_blocks)];
            xn[c]   = &x16n_[xs_index(j, c, x_blocks)];
            exps[c] = x_exp_[column(j, c)];
            hv[c]   = &hv_[column(j, c) * intermediate];
        }
        CpuExpertTerms terms;
        gate_up_units_a16(isa_, shape_, job.rg16(), job.scales, xb, xn, exps, job.ncols, u, u + 1, hv,
                          prefetch_bytes_, terms_of(j, terms));
        beat(w);
    }
    barrier();
    // Phase A': each column's h encoded under its exponent.
    const int h_items = static_cast<int>(round_columns_.size());
    for (int i = next_encode_h_.fetch_add(1, std::memory_order_relaxed); i < h_items;
         i = next_encode_h_.fetch_add(1, std::memory_order_relaxed)) {
        const int packed = round_columns_[static_cast<std::size_t>(i)];
        const int j = packed / kMaxColumns, c = packed % kMaxColumns;
        h_exp_[column(j, c)] =
            encode_a16(&hv_[column(j, c) * intermediate], intermediate, &h16_[h_index(j, c, h_blocks)],
                       &h16n_[h_index(j, c, h_blocks)]);
        beat(w);
    }
    barrier();
    // Phase B: down row groups.
    const int row_items = n_jobs * down_items;
    for (int i = next_rows_.fetch_add(1, std::memory_order_relaxed); i < row_items;
         i = next_rows_.fetch_add(1, std::memory_order_relaxed)) {
        const int j = i / down_items, rg = (i % down_items) * kRowsPerItem;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const A16CpuBlock* hb[kMaxColumns];
        const std::uint8_t* hn[kMaxColumns];
        for (int c = 0; c < job.ncols; ++c) {
            hb[c] = &h16_[h_index(j, c, h_blocks)];
            hn[c] = &h16n_[h_index(j, c, h_blocks)];
        }
        down_rows_a16(isa_, shape_, job.rg16(), job.scales, hb, hn, &h_exp_[column(j, 0)], job.ncols, rg,
                      rg + kRowsPerItem, job.y, prefetch_bytes_);
        beat(w);
    }
}

namespace {

// A phase's row groups cut into claims: groups of `most`, then of half as many over the last half, a quarter over the
// last eighth and so on down to one, so that few claims are taken while much is left and a slow core's last one is
// short. begin[i]..begin[i + 1] is claim i.
template <int kGroups>
struct Claims {
    std::array<std::int16_t, kGroups + 1> begin{};
    int count = 0;

    constexpr explicit Claims(int most) {
        int at = 0;
        while (at < kGroups) {
            int size = most;
            for (int left = kGroups / 2; size > 1 && kGroups - at <= left; left /= 4) { size /= 2; }
            at += std::min(size, kGroups - at);
            begin[static_cast<std::size_t>(++count)] = static_cast<std::int16_t>(at);
        }
    }
};

constexpr Claims<kMistral5Shape.intermediate / 16> kUpClaims{4};
constexpr Claims<kMistral5Shape.hidden / 16> kDownClaims{2};

} // namespace

// The down rows of a round whose records are in the tall form (mxfp4_tall.h): each job's live hidden units packed in parts,
// then each band of its rows summed over the same parts of the blocks; whoever sums a band's last part rounds the band. The
// live units' lines are all it reads of a matrix. As in work_mxfp4 an item waits only for what it reads.
void CpuExpertTeam::down_tall(int w) {
    const int n_jobs = static_cast<int>(jobs_.size()), h_blocks = shape_.h_blocks();
    const int blocks = mxfp4_blocks(shape_.intermediate), bands = shape_.hidden / tall::kRows;
    const auto next  = [](std::atomic<int>& items) { return items.fetch_add(1, std::memory_order_relaxed); };
    const auto wait  = [](const std::atomic<int>& left) {
        while (left.load(std::memory_order_acquire) != 0) { cpu_relax(); }
    };
    const auto encoded = [&](int j, const A16CpuBlock* (&hb)[kMaxColumns]) {
        for (int c = 0; c < jobs_[static_cast<std::size_t>(j)].ncols; ++c) { hb[c] = &h16_[h_index(j, c, h_blocks)]; }
    };
    for (int i = next(next_live_); i < n_jobs * kTallParts; i = next(next_live_)) {
        const int j = i / kTallParts, part = i % kTallParts;
        if (jobs_[static_cast<std::size_t>(j)].ncols == 1) { continue; } // packed by the encoders
        const A16CpuBlock* hb[kMaxColumns]{};
        encoded(j, hb);
        wait(h_left_[static_cast<std::size_t>(j)]);
        tall::pack_live(isa_, hb, jobs_[static_cast<std::size_t>(j)].ncols, blocks * part / kTallParts,
                        blocks * (part + 1) / kTallParts, live_[static_cast<std::size_t>(j)]);
        live_left_[static_cast<std::size_t>(j)].fetch_sub(1, std::memory_order_acq_rel);
        beat(w);
    }
    const int items = n_jobs * bands * kTallParts;
    for (int i = next(next_rows_); i < items; i = next(next_rows_)) {
        const int part = i % kTallParts, whole = i / kTallParts, band = whole % bands, j = whole / bands;
        const auto index = static_cast<std::size_t>(j);
        const auto& job  = jobs_[index];
        const auto& live = live_[index];
        const auto& left = job.ncols == 1 ? h_left_[index] : live_left_[index];
        const int begin = blocks * part / kTallParts, end = blocks * (part + 1) / kTallParts;
#if defined(__x86_64__) || defined(_M_X64)
        // The weight lines depend on the live hidden units. Their scale lines
        // are already known. Use the wait for packing to bring those in.
        const auto* units = job.record + mxfp4_up_bytes(shape_) + band * blocks * tall::kUnitBytes;
        for (int b = begin; b < end && left.load(std::memory_order_relaxed) != 0; ++b) {
            const auto* scales = reinterpret_cast<const char*>(units + b * tall::kUnitBytes + tall::kScales);
            _mm_prefetch(scales, _MM_HINT_T0);
            _mm_prefetch(scales + 64, _MM_HINT_T0);
        }
#endif
        wait(left);
        tall::band_sums(isa_, shape_, job.record, job.refs, live, job.ncols, band, begin, end,
                        &band_sums_[static_cast<std::size_t>(i) * kMaxColumns]);
        if (band_left_[static_cast<std::size_t>(whole)].fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const A16CpuBlock* hb[kMaxColumns]{};
            encoded(j, hb);
            tall::round_band(isa_, shape_, job.record, job.refs, hb, &h_exp_[static_cast<std::size_t>(j) * kMaxColumns], job.ncols,
                             band, &band_sums_[static_cast<std::size_t>(whole) * kTallParts * kMaxColumns], kTallParts, job.y);
        }
        beat(w);
    }
}

// The MXFP4 round (Options::mxfp4; mxfp4_expert.h): each distinct input column encoded once however many jobs read it
// (run() lists them), the up row groups through the clamped ReLU² (h in BF16), each column's h encoded under its
// exponent (in h_slices_ slices; the up claims leave the column's largest magnitude), then the down row groups. No
// barriers: an item waits for what it reads alone (the inputs, its job's up rows, its job's encoded h), and every
// worker reaches a phase only after the one before has no item left to take, so no worker waits on an item not yet
// taken. A worker that waits with a claim in hand fetches that claim's records. Exact sums, so the bits are mxfp4_up's
// and mxfp4_down's whatever the workers.
void CpuExpertTeam::work_mxfp4(int w) {
    const int n_jobs = static_cast<int>(jobs_.size());
    const auto column = [](int job, int col) { return static_cast<std::size_t>(job) * kMaxColumns + col; };
    const auto next = [](std::atomic<int>& items) { return items.fetch_add(1, std::memory_order_relaxed); };
    constexpr std::size_t kFetched = 256;
    const auto wait = [&](const std::atomic<int>& left, const std::uint8_t* claim = nullptr, std::size_t bytes = 0) {
        for (std::size_t at = 0; left.load(std::memory_order_acquire) != 0;) {
            if (at < bytes) {
                fetch_ahead(claim + at);
                at += kFetched;
            } else {
                cpu_relax();
            }
        }
    };
    const int hidden = shape_.hidden, intermediate = shape_.intermediate;
    const int x_blocks = hidden / 16, h_blocks = intermediate / 16;
    const std::size_t up_group = static_cast<std::size_t>(hidden / 32) * kMxfp4UnitBytes; // a row group's bytes
    const std::size_t down_group = static_cast<std::size_t>(intermediate / 32) * kMxfp4UnitBytes;
    const bool a8 = jobs_.front().a8; // the round's

    const int inputs = static_cast<int>(inputs_.size());
    for (int i = next(next_quantize_); i < inputs; i = next(next_quantize_)) {
        const auto k           = static_cast<std::size_t>(i);
        const std::uint16_t* x = inputs_[k];
        std::uint16_t rounded[kMistral5Shape.hidden];
        if (a8) {
            mxfp8_round(x, hidden, rounded);
            x = rounded;
        }
        x_exp_[k] = encode_a16(x, hidden, &x16_[k * x_blocks], &x16n_[k * x_blocks]);
        inputs_left_.fetch_sub(1, std::memory_order_release);
        beat(w);
    }
    const int up_items = n_jobs * kUpClaims.count;
    for (int i = next(next_unit_); i < up_items; i = next(next_unit_)) {
        const int j = i / kUpClaims.count, claim = i % kUpClaims.count;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const A16CpuBlock* xb[kMaxColumns];
        const std::uint8_t* xf[kMaxColumns];
        std::uint16_t* hv[kMaxColumns];
        int exps[kMaxColumns];
        const int rows = kUpClaims.begin[claim], end = kUpClaims.begin[claim + 1];
        wait(inputs_left_, job.record + static_cast<std::size_t>(rows) * up_group, static_cast<std::size_t>(end - rows) * up_group);
        for (int c = 0; c < job.ncols; ++c) {
            const auto k = static_cast<std::size_t>(input_of_[column(j, c)]);
            xb[c]   = &x16_[k * x_blocks];
            xf[c]   = &x16n_[k * x_blocks];
            exps[c] = x_exp_[k];
            hv[c]   = &hv_[column(j, c) * intermediate];
        }
        CpuExpertTerms terms;
        mxfp4_up(isa_, shape_, job.record, xb, xf, exps, job.ncols, rows, end, relu2_.data(), hv, prefetch_bytes_, terms_of(j, terms));
        for (int c = 0; h_slices_ > 1 && c < job.ncols; ++c) {
            int peak = 0;
            for (int row = 16 * rows; row < 16 * end; ++row) { peak = std::max(peak, hv[c][row] & 0x7FFF); }
            raise(h_peak_[column(j, c)], peak);
        }
        units_left_[static_cast<std::size_t>(j)].fetch_sub(1, std::memory_order_acq_rel);
        beat(w);
    }
    const int h_items = static_cast<int>(round_columns_.size()) * h_slices_;
    for (int i = next(next_encode_h_); i < h_items; i = next(next_encode_h_)) {
        const int packed = round_columns_[static_cast<std::size_t>(i / h_slices_)], slice = i % h_slices_;
        const int j = packed / kMaxColumns, c = packed % kMaxColumns;
        wait(units_left_[static_cast<std::size_t>(j)]);
        auto* h      = &hv_[column(j, c) * intermediate];
        auto* blocks = &h16_[h_index(j, c, h_blocks)];
        auto* flags  = &h16n_[h_index(j, c, h_blocks)];
        if (h_slices_ == 1) {
            std::uint16_t rounded[kMistral5Shape.intermediate];
            if (a8) { // beside h, which the down rows' low-rank term reads as it was
                mxfp8_round(h, intermediate, rounded);
                h = rounded;
            }
            h_exp_[column(j, c)] = tall_ ? encode_a16(h, intermediate, blocks, nullptr)
                                         : mxfp4_encode(h, intermediate, blocks, flags);
        } else {
            const auto peak = static_cast<std::uint16_t>(h_peak_[column(j, c)].load(std::memory_order_relaxed));
            const int emax  = canon::a16_column_exponent(&peak, 1);
            const int first = h_blocks / h_slices_ * slice, count = h_blocks / h_slices_;
            if (slice == 0) { h_exp_[column(j, c)] = emax; }
            encode_a16_blocks(h, emax, first, first + count, blocks, tall_ ? nullptr : flags);
            if (!tall_) { mxfp4_mark_zeros(blocks + first, count, flags + first); }
        }
        if (tall_ && jobs_[static_cast<std::size_t>(j)].ncols == 1) {
            // Every slice already knows its live units. Only a multi-column expert
            // needs the union across columns before packing the down projection.
            const A16CpuBlock* own[] = {blocks};
            const int span = h_blocks / (2 * h_slices_);
            tall::pack_live(isa_, own, 1, slice * span, (slice + 1) * span, live_[static_cast<std::size_t>(j)]);
        }
        h_left_[static_cast<std::size_t>(j)].fetch_sub(1, std::memory_order_acq_rel);
        beat(w);
    }
    if (tall_) {
        down_tall(w);
        return;
    }
    const int down_items = n_jobs * kDownClaims.count;
    for (int i = next(next_rows_); i < down_items; i = next(next_rows_)) {
        const int j = i / kDownClaims.count, claim = i % kDownClaims.count;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const A16CpuBlock* hb[kMaxColumns];
        const std::uint8_t* hf[kMaxColumns];
        const int rows = kDownClaims.begin[claim], end = kDownClaims.begin[claim + 1];
        wait(h_left_[static_cast<std::size_t>(j)], job.record + mxfp4_up_bytes(shape_) + static_cast<std::size_t>(rows) * down_group,
             static_cast<std::size_t>(end - rows) * down_group);
        for (int c = 0; c < job.ncols; ++c) {
            hb[c] = &h16_[h_index(j, c, h_blocks)];
            hf[c] = &h16n_[h_index(j, c, h_blocks)];
        }
        mxfp4_down(isa_, shape_, job.record, hb, hf, &h_exp_[column(j, 0)], job.ncols, rows, end, job.y, prefetch_bytes_);
        beat(w);
    }
}

// The two-term A4 round (NarrowA16::kA4Residual, a4r_expert.h): the A16 round's phases, with x and h
// encoded as terms under their row scales (each spans a whole column, so every x slice derives it
// itself and h is encoded in a phase of its own) and the terms' exact sums.
void CpuExpertTeam::work_a4r(int w) {
    constexpr int kTerms = canon::kA4ResidualTerms;
    const int n_jobs = static_cast<int>(jobs_.size());
    constexpr int kRowsPerItem = 4;
    const auto column = [](int job, int col) { return static_cast<std::size_t>(job) * kMaxColumns + col; };
    const auto x_terms = [this](int job, int col) { return &xr_[xs_index(job, col) * kTerms]; };
    const auto h_terms = [this](int job, int col) { return &hr_[h_index(job, col) * kTerms]; };

    // Phase 0: x terms in slices of a column's blocks; every slice scans the column for its row scale.
    constexpr int kSlices = 8, kSliceBlocks = kGateUpBlocks / kSlices;
    static_assert(kGateUpBlocks % kSlices == 0);
    const int encode_items = static_cast<int>(round_columns_.size()) * kSlices;
    for (int i = next_quantize_.fetch_add(1, std::memory_order_relaxed); i < encode_items;
         i = next_quantize_.fetch_add(1, std::memory_order_relaxed)) {
        const int slice = i % kSlices, packed = round_columns_[static_cast<std::size_t>(i / kSlices)];
        const int j = packed / kMaxColumns, c = packed % kMaxColumns;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const float row_scale = a4r_row_scale_of(job.x[c], kHidden);
        if (slice == 0) { x_scale_[column(j, c)] = row_scale; }
        encode_a4r_blocks(job.x[c], kGateUpBlocks, row_scale, slice * kSliceBlocks, (slice + 1) * kSliceBlocks,
                          x_terms(j, c));
        beat(w);
    }
    barrier();
    // Phase A: gate/up units with SwiGLU, h in BF16.
    const int unit_items = n_jobs * kHBlocks;
    for (int i = next_unit_.fetch_add(1, std::memory_order_relaxed); i < unit_items;
         i = next_unit_.fetch_add(1, std::memory_order_relaxed)) {
        const int j = i / kHBlocks, u = i % kHBlocks;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const canon::A4Block* xb[kMaxColumns];
        std::uint16_t* hv[kMaxColumns];
        float scales[kMaxColumns];
        for (int c = 0; c < job.ncols; ++c) {
            xb[c]     = x_terms(j, c);
            scales[c] = x_scale_[column(j, c)];
            hv[c]     = &hv_[column(j, c) * kIntermediate];
        }
        CpuExpertTerms terms;
        gate_up_units_a4r(isa_, job.rg16(), job.scales, xb, scales, job.ncols, u, u + 1, hv, prefetch_bytes_, terms_of(j, terms));
        beat(w);
    }
    barrier();
    // Phase A': each column's h as terms under its row scale.
    const int h_items = static_cast<int>(round_columns_.size());
    for (int i = next_encode_h_.fetch_add(1, std::memory_order_relaxed); i < h_items;
         i = next_encode_h_.fetch_add(1, std::memory_order_relaxed)) {
        const int packed = round_columns_[static_cast<std::size_t>(i)];
        const int j = packed / kMaxColumns, c = packed % kMaxColumns;
        h_scale_[column(j, c)] = encode_a4r(&hv_[column(j, c) * kIntermediate], kIntermediate, h_terms(j, c));
        beat(w);
    }
    barrier();
    // Phase B: down row groups.
    const int row_items = n_jobs * (kDownRowGroups / kRowsPerItem);
    for (int i = next_rows_.fetch_add(1, std::memory_order_relaxed); i < row_items;
         i = next_rows_.fetch_add(1, std::memory_order_relaxed)) {
        const int j = i / (kDownRowGroups / kRowsPerItem), rg = (i % (kDownRowGroups / kRowsPerItem)) * kRowsPerItem;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const canon::A4Block* hb[kMaxColumns];
        for (int c = 0; c < job.ncols; ++c) { hb[c] = h_terms(j, c); }
        down_rows_a4r(isa_, job.rg16(), job.scales, hb, &h_scale_[column(j, 0)], job.ncols, rg, rg + kRowsPerItem,
                      job.y, prefetch_bytes_);
        beat(w);
    }
}

// The 8-bit activation round of NVFP4 W4A16 jobs (w4a8_expert.h): x quantized per 32-element slice (no column
// exponent, so a column's chunks of slices are independent items), the gate/up units with SwiGLU (h in BF16),
// each h slice (two units) quantized by the worker that completes its second unit, so h needs no phase or barrier
// of its own, then the down row groups. Each output's FP32 order is fixed by its row (nvfp4_a8.h), so the item
// split changes no bit, and the bits are the GPU 8-bit expert kernels'.
void CpuExpertTeam::work_a8(int w) {
    const int n_jobs = static_cast<int>(jobs_.size());
    constexpr int kRowsPerItem = 4;
    const auto column = [](int job, int col) { return static_cast<std::size_t>(job) * kMaxColumns + col; };
    const int intermediate = shape_.intermediate, units = shape_.h_blocks();
    const int x_slices = shape_.hidden / 32, h_slices = intermediate / 32;
    const int down_items = shape_.down_row_groups() / kRowsPerItem;

    // Phase 0: x quantized in chunks of a column's slices.
    constexpr int kChunks = 8;
    const int encode_items = static_cast<int>(round_columns_.size()) * kChunks;
    for (int i = next_quantize_.fetch_add(1, std::memory_order_relaxed); i < encode_items;
         i = next_quantize_.fetch_add(1, std::memory_order_relaxed)) {
        const int chunk = i % kChunks, packed = round_columns_[static_cast<std::size_t>(i / kChunks)];
        const int j = packed / kMaxColumns, c = packed % kMaxColumns;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        encode_a8_slices(job.x[c], chunk * x_slices / kChunks, (chunk + 1) * x_slices / kChunks,
                         &x8_[column(j, c) * x_slices]);
        beat(w);
    }
    barrier();
    // Phase A: gate/up units with SwiGLU, h in BF16; the second of an h slice's units quantizes it. The counter's
    // acq_rel makes the first unit's h visible to the second unit's worker; the barrier then publishes h8_.
    const int unit_items = n_jobs * units;
    for (int i = next_unit_.fetch_add(1, std::memory_order_relaxed); i < unit_items;
         i = next_unit_.fetch_add(1, std::memory_order_relaxed)) {
        const int j = i / units, u = i % units;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const CpuW4A8Slice* xs[kMaxColumns];
        std::uint16_t* hv[kMaxColumns];
        for (int c = 0; c < job.ncols; ++c) {
            xs[c] = &x8_[column(j, c) * x_slices];
            hv[c] = &hv_[column(j, c) * intermediate];
        }
        CpuExpertTerms terms;
        gate_up_units_a8(isa_, shape_, job.rg16(), job.scales, xs, job.ncols, u, u + 1, hv, prefetch_bytes_, terms_of(j, terms));
        const int t = u / 2;
        if (h8_units_[static_cast<std::size_t>(j) * h_slices + t].fetch_add(1, std::memory_order_acq_rel) == 1) {
            for (int c = 0; c < job.ncols; ++c) { encode_a8_slices(hv[c], t, t + 1, &h8_[column(j, c) * h_slices]); }
        }
        beat(w);
    }
    barrier();
    // Phase B: down row groups.
    const int row_items = n_jobs * down_items;
    for (int i = next_rows_.fetch_add(1, std::memory_order_relaxed); i < row_items;
         i = next_rows_.fetch_add(1, std::memory_order_relaxed)) {
        const int j = i / down_items, rg = (i % down_items) * kRowsPerItem;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const CpuW4A8Slice* hs[kMaxColumns];
        for (int c = 0; c < job.ncols; ++c) { hs[c] = &h8_[column(j, c) * h_slices]; }
        down_rows_a8(isa_, shape_, job.rg16(), job.scales, hs, job.ncols, rg, rg + kRowsPerItem, job.y,
                     prefetch_bytes_);
        beat(w);
    }
}

// The GGUF rounds' driver (see expert_team.h). x items first: the units wait for them, and every worker
// reaches the units only after the x counter is exhausted, so no worker waits on an x item not yet taken.
template <class XItem, class UnitItem, class HJob, class DownItem>
void CpuExpertTeam::flow(int w, int x_per_job, int units_per_job, int down_per_job, XItem&& x_item, UnitItem&& unit_item,
                         HJob&& h_job, DownItem&& down_item) {
    const int n_jobs  = static_cast<int>(jobs_.size());
    const int x_items = n_jobs * x_per_job;
    for (int i = next_quantize_.fetch_add(1, std::memory_order_relaxed); i < x_items;
         i = next_quantize_.fetch_add(1, std::memory_order_relaxed)) {
        x_item(i);
        x_left_[static_cast<std::size_t>(i / x_per_job)].fetch_sub(1, std::memory_order_release);
        beat(w);
    }
    // Units: the worker completing a job's last unit encodes its h (the acq_rel chain of units_left_
    // makes every unit's h visible to it); h_ready_ then publishes h to the job's down items.
    const int unit_items = n_jobs * units_per_job;
    for (int i = next_unit_.fetch_add(1, std::memory_order_relaxed); i < unit_items;
         i = next_unit_.fetch_add(1, std::memory_order_relaxed)) {
        const auto j = static_cast<std::size_t>(i / units_per_job);
        while (x_left_[j].load(std::memory_order_acquire) != 0) { cpu_relax(); }
        unit_item(i);
        if (units_left_[j].fetch_sub(1, std::memory_order_acq_rel) == 1) {
            h_job(static_cast<int>(j));
            h_ready_[j].store(1, std::memory_order_release);
        }
        beat(w);
    }
    const int down_items = n_jobs * down_per_job;
    for (int i = next_rows_.fetch_add(1, std::memory_order_relaxed); i < down_items;
         i = next_rows_.fetch_add(1, std::memory_order_relaxed)) {
        const auto j = static_cast<std::size_t>(i / down_per_job);
        while (h_ready_[j].load(std::memory_order_acquire) == 0) { cpu_relax(); }
        down_item(i);
        beat(w);
    }
}

namespace {
constexpr int kGgmlUnitSize = 16, kGgmlRowsPerItem = 64;
} // namespace

// A round of GGUF or block-FP8 records (ggml_expert.h) of the team's geometry: x encoded per column, the gate/up
// 16-intermediate units with SwiGLU (h in BF16), h encoded per column (its exponent spans all I), then the down
// rows in groups of 64. Every output is an exact sum rounded once, so the item split changes no bit.
void CpuExpertTeam::work_ggml(int w) {
    const auto column = [](int job, int col) { return static_cast<std::size_t>(job) * kMaxColumns + col; };
    const int hidden = shape_.hidden, intermediate = shape_.intermediate;
    const int x_slices = hidden / 32, h_slices = intermediate / 32;
    const int units = intermediate / kGgmlUnitSize, row_items = hidden / kGgmlRowsPerItem;
    flow(
        w, kMaxColumns, units, row_items,
        [&](int i) {
            const int j = i / kMaxColumns, c = i % kMaxColumns;
            const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
            if (c < job.ncols) { x_exp_[column(j, c)] = ggml_encode_column(job.x[c], hidden, &xg_[column(j, c) * x_slices]); }
        },
        [&](int i) {
            const int j = i / units, u = i % units;
            const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
            const CpuLimbSlice* xs[kMaxColumns];
            std::uint16_t* hv[kMaxColumns];
            for (int c = 0; c < job.ncols; ++c) {
                xs[c] = &xg_[column(j, c) * x_slices];
                hv[c] = &hv_[column(j, c) * intermediate];
            }
            CpuExpertTerms terms;
            ggml_gate_up(isa_, shape_, job.record, job.ggml, xs, &x_exp_[column(j, 0)], job.ncols, kGgmlUnitSize * u,
                         kGgmlUnitSize * u + kGgmlUnitSize, hv, terms_of(j, terms));
        },
        [&](int j) {
            for (int c = 0; c < jobs_[static_cast<std::size_t>(j)].ncols; ++c) {
                h_exp_[column(j, c)] =
                    ggml_encode_column(&hv_[column(j, c) * intermediate], intermediate, &hg_[column(j, c) * h_slices]);
            }
        },
        [&](int i) {
            const int j = i / row_items, r = (i % row_items) * kGgmlRowsPerItem;
            const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
            const CpuLimbSlice* hs[kMaxColumns];
            for (int c = 0; c < job.ncols; ++c) { hs[c] = &hg_[column(j, c) * h_slices]; }
            ggml_down(isa_, shape_, job.record, job.ggml, hs, &h_exp_[column(j, 0)], job.ncols, r, r + kGgmlRowsPerItem,
                      job.y);
        });
}

// A round of GGUF records on the 8-bit activation route (ggml_expert.h's a8 functions; Flash-Next's geometry, which
// ggml_cpu_supported requires of GGUF pairs): work_ggml's items with x and h quantized per 32-element slice instead
// of encoded. Each output's FP32 order is fixed by its row (ggml_a8.h), so the item split changes no bit, and the
// bits are the GPU kernels'.
void CpuExpertTeam::work_ggml_a8(int w) {
    constexpr int kUnits = kIntermediate / kGgmlUnitSize, kRowItems = kHidden / kGgmlRowsPerItem;
    const auto column = [](int job, int col) { return static_cast<std::size_t>(job) * kMaxColumns + col; };
    flow(
        w, kMaxColumns, kUnits, kRowItems,
        [&](int i) {
            const int j = i / kMaxColumns, c = i % kMaxColumns;
            const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
            if (c < job.ncols) { ggml_a8_encode_column(job.x[c], kHidden, &xa_[column(j, c) * kGgmlXSlices]); }
        },
        [&](int i) {
            const int j = i / kUnits, u = i % kUnits;
            const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
            const CpuA8Slice* xs[kMaxColumns];
            std::uint16_t* hv[kMaxColumns];
            for (int c = 0; c < job.ncols; ++c) {
                xs[c] = &xa_[column(j, c) * kGgmlXSlices];
                hv[c] = &hv_[column(j, c) * kIntermediate];
            }
            CpuExpertTerms terms;
            ggml_a8_gate_up(isa_, job.record, job.ggml, xs, job.ncols, kGgmlUnitSize * u, kGgmlUnitSize * u + kGgmlUnitSize, hv, terms_of(j, terms));
        },
        [&](int j) {
            for (int c = 0; c < jobs_[static_cast<std::size_t>(j)].ncols; ++c) {
                ggml_a8_encode_column(&hv_[column(j, c) * kIntermediate], kIntermediate, &ha_[column(j, c) * kGgmlHSlices]);
            }
        },
        [&](int i) {
            const int j = i / kRowItems, r = (i % kRowItems) * kGgmlRowsPerItem;
            const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
            const CpuA8Slice* hs[kMaxColumns];
            for (int c = 0; c < job.ncols; ++c) { hs[c] = &ha_[column(j, c) * kGgmlHSlices]; }
            ggml_a8_down(isa_, job.record, job.ggml, hs, job.ncols, r, r + kGgmlRowsPerItem, job.y);
        });
}

unsigned CpuExpertTeam::termed_columns(const CpuExpertJob& job) noexcept {
    return job.lora != nullptr && job.lora->any_always() ? (1U << job.ncols) - 1U : job.adapted;
}

const CpuExpertTerms* CpuExpertTeam::terms_of(int j, CpuExpertTerms& terms) const {
    const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
    const unsigned takes = termed_columns(job);
    if (!lora_gate_up_ || takes == 0) { return nullptr; }
    terms.inter = shape_.intermediate;
    for (int c = 0; c < job.ncols; ++c) {
        terms.column[c] = (takes >> c & 1U) != 0 ? &terms_[(static_cast<std::size_t>(j) * kMaxColumns + c) * 2 * shape_.intermediate] : nullptr;
    }
    return &terms;
}

void CpuExpertTeam::work(int w) {
    const bool vector = isa_ != CpuIsa::kScalar;
    const int columns = static_cast<int>(adapted_columns_.size());
    const auto each   = [&](std::atomic<int>& items, auto&& item) {
        for (int i = items.fetch_add(1, std::memory_order_relaxed); i < columns; i = items.fetch_add(1, std::memory_order_relaxed)) {
            const auto packed = static_cast<std::size_t>(adapted_columns_[static_cast<std::size_t>(i)]);
            item(jobs_[packed / kMaxColumns], packed % kMaxColumns, packed);
            beat(w);
        }
    };
    const std::size_t inter = static_cast<std::size_t>(shape_.intermediate);
    if (lora_gate_up_) {
        each(next_terms_, [&](const CpuExpertJob& job, std::size_t c, std::size_t packed) {
            expert_lora::cpu_gate_up_terms(vector, *job.lora, job.expert, job.x[c], shape_.hidden, shape_.intermediate, &terms_[packed * 2 * inter],
                                           (job.adapted >> c & 1U) == 0);
        });
        barrier();
    }
    round(w);
    if (lora_down_) {
        barrier();
        each(next_added_, [&](const CpuExpertJob& job, std::size_t c, std::size_t packed) {
            expert_lora::cpu_add_down(vector, *job.lora, job.expert, &hv_[packed * inter], shape_.hidden, shape_.intermediate, job.y[c], (job.adapted >> c & 1U) == 0);
        });
    }
}

void CpuExpertTeam::round(int w) {
    if (mxfp4_) {
        work_mxfp4(w);
        return;
    }
    if (!jobs_.empty() && jobs_.front().ggml.valid()) {
        if (jobs_.front().a8) {
            work_ggml_a8(w);
        } else {
            work_ggml(w);
        }
        return;
    }
    if (!jobs_.empty() && jobs_.front().a16) { // a W4A4 team's exact W4A16 round (Options::a16_jobs)
        work_a16(w);
        return;
    }
    if (activation_ == ExpertActivation::kA16) {
        // A request on the 8-bit route takes it whatever narrow_a16 says (the call chose it).
        if (!jobs_.empty() && jobs_.front().a8) {
            work_a8(w);
        } else if (narrow_a16_ == NarrowA16::kA4Residual) {
            work_a4r(w);
        } else {
            work_a16(w);
        }
        return;
    }
    const int n_jobs = static_cast<int>(jobs_.size());
    constexpr int kRowsPerItem = 4; // down row groups per item

    // Phase 0: A4 of every job's columns, once for the team (gate scale, and up scale if distinct),
    // in slices of a column's blocks: one decode job is otherwise a single serial item while the
    // other workers wait at the barrier. Blocks quantize independently, so slicing changes no bit.
    constexpr int kSlices = 8, kSliceBlocks = kGateUpBlocks / kSlices;
    static_assert(kGateUpBlocks % kSlices == 0);
    const int quantize_items = static_cast<int>(a4_x_columns_.size()) * kSlices;
    for (int i = next_quantize_.fetch_add(1, std::memory_order_relaxed); i < quantize_items;
         i = next_quantize_.fetch_add(1, std::memory_order_relaxed)) {
        const int slice = i % kSlices, column_item = a4_x_columns_[static_cast<std::size_t>(i / kSlices)];
        const int j = column_item / (kMaxColumns * 2), c = (column_item / 2) % kMaxColumns, up = column_item % 2;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const std::uint16_t* x = job.x[c] + static_cast<std::size_t>(slice) * kSliceBlocks * 16;
        const std::size_t first = xs_index(j, c) + static_cast<std::size_t>(slice) * kSliceBlocks;
        if (up) {
            quantize_a4(isa_, x, kSliceBlocks * 16, job.scales.input_up, &x_up_[first]);
        } else {
            quantize_a4(isa_, x, kSliceBlocks * 16, job.scales.input_gate, &x_gate_[first]);
        }
        beat(w);
    }
    barrier();
    // Phase A: gate/up 16-intermediate units with SwiGLU and A4 of their h block.
    const int unit_items = n_jobs * kHBlocks;
    for (int i = next_unit_.fetch_add(1, std::memory_order_relaxed); i < unit_items;
         i = next_unit_.fetch_add(1, std::memory_order_relaxed)) {
        const int j = i / kHBlocks, u = i % kHBlocks;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const bool shared = job.scales.input_gate == job.scales.input_up;
        const canon::A4Block* xg[kMaxColumns];
        const canon::A4Block* xu[kMaxColumns];
        canon::A4Block* hb[kMaxColumns];
        for (int c = 0; c < job.ncols; ++c) {
            xg[c] = &x_gate_[xs_index(j, c)];
            xu[c] = shared ? xg[c] : &x_up_[xs_index(j, c)];
            hb[c] = &h_[h_index(j, c)];
        }
        CpuExpertTerms terms;
        std::uint16_t* hv[kMaxColumns]{};
        for (int c = 0; lora_down_ && c < job.ncols; ++c) { hv[c] = &hv_[(static_cast<std::size_t>(j) * kMaxColumns + c) * shape_.intermediate]; }
        // Equal scales: the same array for both (gate_up_units compares the arrays, and then walks the rows once).
        gate_up_units(isa_, job.rg16(), job.scales, xg, shared ? xg : xu, job.ncols, u, u + 1, hb, prefetch_bytes_, terms_of(j, terms),
                      lora_down_ ? hv : nullptr);
        beat(w);
    }
    barrier();
    // Phase B: down row groups, reading all of A4(h).
    const int row_items = n_jobs * (kDownRowGroups / kRowsPerItem);
    for (int i = next_rows_.fetch_add(1, std::memory_order_relaxed); i < row_items;
         i = next_rows_.fetch_add(1, std::memory_order_relaxed)) {
        const int j = i / (kDownRowGroups / kRowsPerItem), rg = (i % (kDownRowGroups / kRowsPerItem)) * kRowsPerItem;
        const CpuExpertJob& job = jobs_[static_cast<std::size_t>(j)];
        const canon::A4Block* hb[kMaxColumns];
        for (int c = 0; c < job.ncols; ++c) { hb[c] = &h_[h_index(j, c)]; }
        down_rows(isa_, job.rg16(), job.scales, hb, job.ncols, rg, rg + kRowsPerItem, job.y, prefetch_bytes_);
        beat(w);
    }
}

void CpuExpertTeam::worker_main(int w) {
    std::uint64_t seen = 0;
    for (;;) {
        std::uint64_t now = epoch_.load(std::memory_order_acquire);
        for (int i = 0; now == seen && i < spin_iterations_; ++i) {
            cpu_relax();
            now = epoch_.load(std::memory_order_acquire);
        }
        while (now == seen) {
            // Sequentially consistent with run()'s epoch increment and sleepers load (a Dekker handshake): one of
            // the two sides sees the other, so a parking worker is never left unnotified. On x86 these are the same
            // instructions as acquire/release.
            sleepers_.fetch_add(1, std::memory_order_seq_cst);
            epoch_.wait(seen, std::memory_order_seq_cst);
            sleepers_.fetch_sub(1, std::memory_order_acq_rel);
            now = epoch_.load(std::memory_order_acquire);
        }
        seen = now;
        if (stop_.load(std::memory_order_acquire)) { return; }
        work(w);
        finished_.fetch_add(1, std::memory_order_acq_rel);
    }
}

void CpuExpertTeam::run(std::span<const CpuExpertJob> jobs, CpuExpertHeartbeat heartbeat) {
    if (jobs.empty()) { return; }
    if (static_cast<int>(jobs.size()) > max_jobs_) { throw std::invalid_argument("CpuExpertTeam: too many jobs"); }
    const bool ggml = jobs.front().ggml.valid();
    const bool a8   = jobs.front().a8;
    const bool a16  = jobs.front().a16;
    const bool raised = jobs.front().refs != nullptr;
    for (const auto& job : jobs) {
        // An 8-bit job: a GGUF pair (not block-FP8) of a team with ggml_a8, or an NVFP4 W4A16 expert of a team
        // with nvfp4_a8 (x8_ is allocated only then), or any MXFP4 job.
        if (job.ncols < 1 || job.ncols > kMaxColumns || !job.record || job.ggml.valid() != ggml || job.a8 != a8 ||
            job.a16 != a16 || (a16 && (!a16_jobs_ || ggml || a8)) ||
            (ggml && job.csf != nullptr) || (mxfp4_ && (ggml || a16 || job.csf != nullptr)) ||
            (job.refs != nullptr) != raised || (raised && live_.empty()) ||
            (ggml && (!ggml_ || !ggml_cpu_supported(job.ggml, shape_))) ||
            (job.adapted != 0 && job.lora == nullptr) || (termed_columns(job) != 0 && terms_.empty()) ||
            (a8 && !mxfp4_ && (ggml ? xa_.empty() || job.ggml.gate_up == QType::FP8_E4M3FN_B128 : x8_.empty()))) {
            throw std::invalid_argument("CpuExpertTeam: invalid job");
        }
    }
    // Validate the entire request before any tile can write output.
    if (!live_.empty()) {
        while (jobs.size() > kTallJobs) {
            run_tile(jobs.first(kTallJobs), heartbeat);
            jobs = jobs.subspan(kTallJobs);
        }
    }
    run_tile(jobs, heartbeat);
}

void CpuExpertTeam::run_tile(std::span<const CpuExpertJob> jobs, CpuExpertHeartbeat heartbeat) {
    const bool ggml = jobs.front().ggml.valid();
    const bool a8 = jobs.front().a8;
    const bool raised = jobs.front().refs != nullptr;
    if (a8 && !ggml && !mxfp4_) { // each h slice's unit count, published by the epoch below
        const std::size_t counters = jobs.size() * static_cast<std::size_t>(shape_.intermediate / 32);
        for (std::size_t i = 0; i < counters; ++i) { h8_units_[i].store(0, std::memory_order_relaxed); }
    }
    adapted_columns_.clear();
    lora_gate_up_ = lora_down_ = false;
    for (std::size_t j = 0; j < jobs.size(); ++j) {
        const unsigned takes = termed_columns(jobs[j]);
        if (takes == 0) { continue; }
        lora_gate_up_ = lora_gate_up_ || jobs[j].lora->gate_up();
        lora_down_    = lora_down_ || jobs[j].lora->down();
        for (int c = 0; c < jobs[j].ncols; ++c) {
            if ((takes >> c & 1U) != 0) { adapted_columns_.push_back(static_cast<std::int32_t>(j * kMaxColumns + static_cast<std::size_t>(c))); }
        }
    }
    next_terms_.store(0, std::memory_order_relaxed);
    next_added_.store(0, std::memory_order_relaxed);
    jobs_      = jobs;
    heartbeat_ = heartbeat;
    if (ggml) { // each job's countdowns, published by the epoch below
        for (std::size_t j = 0; j < jobs.size(); ++j) {
            x_left_[j].store(kMaxColumns, std::memory_order_relaxed);
            units_left_[j].store(shape_.intermediate / kGgmlUnitSize, std::memory_order_relaxed); // work_ggml's units
            h_ready_[j].store(0, std::memory_order_relaxed);
        }
    } else { // the real columns, published by the epoch below (capacity reserved: no allocation here)
        round_columns_.clear();
        a4_x_columns_.clear();
        for (std::size_t j = 0; j < jobs.size(); ++j) {
            const bool up = jobs[j].scales.input_up != jobs[j].scales.input_gate;
            for (int c = 0; c < jobs[j].ncols; ++c) {
                const auto packed = static_cast<std::int32_t>(j * kMaxColumns + static_cast<std::size_t>(c));
                round_columns_.push_back(packed);
                a4_x_columns_.push_back(2 * packed);
                if (up) { a4_x_columns_.push_back(2 * packed + 1); }
            }
        }
    }
    if (mxfp4_) { // the round's distinct inputs, and what each job's items wait for
        // About two h items a worker, a slice being at least 32 blocks: with the records fetched by the workers that wait, one expert of
        // one column takes 35 us instead of 39 (i9-13900K, 16 workers). An 8-bit job rounds its whole column first.
        h_slices_ = 1;
        while (!a8 && h_slices_ < 8 && static_cast<int>(round_columns_.size()) * h_slices_ < 2 * workers_) { h_slices_ *= 2; }
        inputs_.clear();
        for (std::size_t j = 0; j < jobs.size(); ++j) {
            for (int c = 0; c < jobs[j].ncols; ++c) {
                const auto at = std::find(inputs_.begin(), inputs_.end(), jobs[j].x[c]);
                input_of_[j * kMaxColumns + static_cast<std::size_t>(c)] = static_cast<std::int32_t>(at - inputs_.begin());
                if (at == inputs_.end()) { inputs_.push_back(jobs[j].x[c]); }
                h_peak_[j * kMaxColumns + static_cast<std::size_t>(c)].store(0, std::memory_order_relaxed);
            }
            units_left_[j].store(kUpClaims.count, std::memory_order_relaxed);
            h_left_[j].store(jobs[j].ncols * h_slices_, std::memory_order_relaxed);
        }
        inputs_left_.store(static_cast<int>(inputs_.size()), std::memory_order_relaxed);
        tall_ = raised;
        if (raised) {
            const std::size_t bands = static_cast<std::size_t>(shape_.hidden / tall::kRows);
            for (std::size_t j = 0; j < jobs.size(); ++j) { live_left_[j].store(kTallParts, std::memory_order_relaxed); }
            for (std::size_t b = 0; b < jobs.size() * bands; ++b) { band_left_[b].store(kTallParts, std::memory_order_relaxed); }
        }
    }
    finished_.store(0, std::memory_order_relaxed);
    next_quantize_.store(0, std::memory_order_relaxed);
    next_unit_.store(0, std::memory_order_relaxed);
    next_encode_h_.store(0, std::memory_order_relaxed);
    next_live_.store(0, std::memory_order_relaxed);
    next_rows_.store(0, std::memory_order_relaxed);
    epoch_.fetch_add(1, std::memory_order_seq_cst); // seq_cst with worker_main's park (see there)
    if (sleepers_.load(std::memory_order_seq_cst) > 0) { epoch_.notify_all(); }
    work(0);
    while (finished_.load(std::memory_order_acquire) != workers_ - 1) { cpu_relax(); }
    jobs_      = {};
    heartbeat_ = {};
}

} // namespace infernix::ops::offloaded_moe
