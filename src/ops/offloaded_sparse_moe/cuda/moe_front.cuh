// moe_front (offloaded_sparse_moe.h): a short call's way from its MoE input to its experts in one grid, for a bank whose experts all
// lie in VRAM (Qwen4-35B-A3B), or one whose BF16 passes read their records in place beside a CPU service (fp8_b16_lined; Served below:
// the planning block then also makes the CPU plan, from its own copies, and no block encodes x). Included by moe_layer.cu after latent_front.cuh, which hands values between blocks the same way.
//
// As kernels of their own the router's projection, the route with its dispatch and the launch behind them put 6.4 to 8.1 us between
// the MoE's input and the first expert's weights, in each of the 40 layers of a drafted round (RTX 5090, node timeline of
// 2026-12-22), and the memory idles for them. Here
//
// - kMoeFrontRowCtas blocks for each eight columns take the router's rows and the shared expert's score, one a warp, their weights on
//   the way before x is there; the sums are projection_fp32's;
// - one block ranks the experts (route_column), writes what moe_dispatch writes, and each job's line: its record, scales and entries,
//   which the passes otherwise fetch through four loads that depend on each other;
// - one block a column encodes the experts' input as moe_experts_prepare does.
//
// The experts' first pass starts behind it. Beside it, waiting for a word of its planner, it saved nothing (22 December 2026).

constexpr int kMoeFrontHidden  = moe::kQwen4_35BShape.hidden;
constexpr int kMoeFrontExperts = 256;
constexpr int kMoeFrontRows    = kMoeFrontExperts + 1; // the shared expert's score last
constexpr int kMoeFrontTop     = 8;
constexpr int kMoeFrontChunks  = kMoeFrontHidden / 8 / 32; // the 8-element chunks of a row a lane takes
constexpr int kMoeFrontRowCtas = (kMoeFrontRows + kWarps - 1) / kWarps;
constexpr int kMoeFrontEntries = kMoeFrontTop * kMoeFrontColumns;
constexpr int kMoeFrontWords   = kMoeFrontExperts / 32; // of a column's mask of routed experts
static_assert(kThreads == kMoeFrontExperts && kMoeFrontColumns == 2 * kWarps && kMoeFrontEntries <= kThreads && kMoeFrontHidden / 8 == kThreads &&
              kJobLineColumns == moe::kMaxColumns);

struct MoeFrontExchange {
    std::uint32_t logits[kMoeFrontColumns][kMoeFrontRows]; // FP32; kFrontMissing until its row's warp stores it, and again once read
};

struct MoeFrontArgs {
    MoeDispatch dispatch;
    MoeExpertSource source;
    const bf16* x;             // [columns][kMoeFrontHidden]
    const bf16* router;        // [kMoeFrontExperts][kMoeFrontHidden]
    const bf16* score;         // [kMoeFrontHidden]
    MoeFrontExchange* exchange;
    std::int32_t* ids;         // [columns][kMoeFrontTop], as are the weights
    float* weights;
    float* gate;               // [columns]
    std::int32_t* route_log;   // null, or [columns][kMoeFrontTop]
    std::uint32_t* job_counts; // [max_jobs], cleared
    uint4* job_lines;          // [max_jobs][kScaledLineVectors]
    std::uint8_t* x_rows;      // [columns][A16Planes::kXRowBytes]
    std::int32_t* x_emax;      // [columns]
    int columns, max_jobs;
    std::int32_t* cpu_flags;   // Served: [max_jobs]
    CpuCall* call;             // Served
};

// The sums of a warp's row over its columns, each the tree 16, 8, 4, 2, 1 of its lanes' parts, by one fold: at each of the first levels a
// lane keeps half of the Held columns it still has and trades the others. A lane ends with one sum, sums[0], of column `column` (0 before the
// first level); lanes that share a column hold the same bits.
template <int Held, int Offset, int Live>
__device__ __forceinline__ void moe_front_fold(float (&sums)[Live], int lane, int& column) {
    if constexpr (Offset == 0) {
        return;
    } else if constexpr (Held > 1) {
        constexpr int kKept = Held / 2;
        const bool upper    = (lane & Offset) != 0;
        column              = 2 * column + (upper ? 1 : 0);
#pragma unroll
        for (int i = 0; i < kKept; ++i) {
            const float keep = upper ? sums[i + kKept] : sums[i], trade = upper ? sums[i] : sums[i + kKept];
            sums[i] = keep + __shfl_xor_sync(0xFFFFFFFFU, trade, Offset);
        }
        moe_front_fold<kKept, Offset / 2>(sums, lane, column);
    } else {
        sums[0] += __shfl_xor_sync(0xFFFFFFFFU, sums[0], Offset);
        moe_front_fold<1, Offset / 2>(sums, lane, column);
    }
}

// A row block's part: its rows of the router over the columns [from, from + Live) of the call, of which `columns` are there.
template <int Live>
__device__ __forceinline__ void moe_front_rows(const MoeFrontArgs& a, int block, int from, int columns, uint4* staged) {
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int row  = kWarps * block + static_cast<int>(threadIdx.x) / 32;
    const bool mine = row < kMoeFrontRows;
    uint4 held[kMoeFrontChunks];
    if (mine) {
        const auto* w = reinterpret_cast<const uint4*>(row < kMoeFrontExperts ? a.router + static_cast<std::size_t>(row) * kMoeFrontHidden : a.score);
#pragma unroll
        for (int i = 0; i < kMoeFrontChunks; ++i) { held[i] = __ldcs(w + lane + 32 * i); }
    }
    pdl::wait_for_dependencies();
    constexpr int kVectors = kMoeFrontHidden / 8; // of a column
    const auto* x          = reinterpret_cast<const uint4*>(a.x) + from * kVectors;
    for (int i = static_cast<int>(threadIdx.x); i < columns * kVectors; i += kThreads) {
        const auto to = static_cast<unsigned>(__cvta_generic_to_shared(staged + i));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(to), "l"(x + i) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    if (!mine) { return; }
    float sums[Live] = {};
#pragma unroll
    for (int i = 0; i < kMoeFrontChunks; ++i) {
        const bf16* packed = reinterpret_cast<const bf16*>(&held[i]);
        float w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) { w[j] = __bfloat162float(packed[j]); }
#pragma unroll
        for (int c = 0; c < Live; ++c) { // a column past the call sums what the block's memory held, and is not stored
            const uint4 chunk = staged[c * kVectors + lane + 32 * i];
            const bf16* v     = reinterpret_cast<const bf16*>(&chunk);
#pragma unroll
            for (int j = 0; j < 8; ++j) { sums[c] = fmaf(w[j], __bfloat162float(v[j]), sums[c]); }
        }
    }
    int column = 0;
    moe_front_fold<Live, 16>(sums, lane, column);
    const std::uint32_t bits = __float_as_uint(sums[0]);
    if (lane % (32 / Live) == 0 && column < columns) {
        front_store(&a.exchange->logits[from + column][row], bits == kFrontMissing ? canon::kCanonicalNan : bits);
    }
}

// Columns: the most of a call the instance takes.
template <int Columns>
struct MoeFrontShared {
    float logits[Columns][kMoeFrontRows];
    std::int32_t routed[kMoeFrontTop * Columns];
    std::int32_t entries[kMoeFrontTop * Columns];
    // A column's experts as a mask, a word 32 experts, and how many lie in the words before; empty past the call's columns.
    std::uint32_t mask[Columns][kMoeFrontWords];
    std::int32_t before[Columns][kMoeFrontWords];
    std::int32_t listed[kWarps]; // jobs, by warp
    std::int32_t failed;
};

// What the CPU plan reads of the call, in the planning block.
struct MoeFrontServed {
    std::int32_t first[kMoeFrontExperts], count[kMoeFrontExperts], jobs[kMoeFrontEntries], job_count;
    std::uint8_t framed[kMoeFrontExperts];
    CpuPlanShared<true> plan;
    alignas(16) uint4 x[moe::kMaxColumns * kMoeFrontHidden / 8];
};
struct MoeFrontTables {
    static constexpr bool kGuess = false;
    __device__ __forceinline__ bool guessed(int) const { return false; }
    const MoeFrontServed& served;
    const std::int32_t* entries;
    const MoeExpertSource& source;
    std::uint32_t last; // the last request's sequence
    __device__ __forceinline__ offloaded_moe::MissCostParams costs() const { return *source.plan_cost_params; }
    // Every column at its own index.
    __device__ __forceinline__ void send_columns(const MoeCpuChannel& channel, std::uint32_t sequence, int columns) const {
        uint4* const to = message_x(channel, sequence, kMoeFrontHidden);
        for (int i = static_cast<int>(threadIdx.x); i < columns * (kMoeFrontHidden / 8); i += kThreads) { send_x(to + i, served.x[i]); }
    }
    __device__ __forceinline__ int job_count() const { return served.job_count; }
    __device__ __forceinline__ int job(int j) const { return served.jobs[j]; }
    __device__ __forceinline__ int offset(int expert) const { return served.first[expert]; }
    __device__ __forceinline__ int count(int expert) const { return served.count[expert]; }
    __device__ __forceinline__ int entry(int i) const { return entries[i]; }
    __device__ __forceinline__ int route_count(int expert) const { return count(expert); }
    __device__ __forceinline__ bool resident(int expert) const { return served.framed[expert] != 0; }
};

// `served`: null (every expert in VRAM), or the CPU plan's tables, in a call of at most kJobLineColumns columns.
template <int Columns, bool Served = false>
__device__ __forceinline__ void moe_front_planner(const MoeFrontArgs& a, MoeFrontShared<Columns>& sm, MoeFrontServed* served = nullptr) {
    static_assert(!Served || Columns <= kJobLineColumns, "an expert of a served call has one job");
    const int t = static_cast<int>(threadIdx.x), lane = t % 32, warp = t / 32;
    const int columns = a.columns, entries = kMoeFrontTop * columns;
    if (t == 0) { sm.failed = 0; }
    // Thread t's own expert t: neither its record nor its scales change while the engine generates.
    const std::uint8_t* record     = a.source.frame_base == nullptr ? host_record(a.source, t) : resident_record(a.source, t);
    [[maybe_unused]] const bool home = a.source.frame_base != nullptr && record != nullptr;
    moe::ExpertScales scales{};
    if constexpr (!Served) { scales = a.source.scales[t]; }
    if (record == nullptr) { record = host_record(a.source, t); }
    pdl::wait_for_dependencies();
    [[maybe_unused]] std::uint32_t last = 0;
    if constexpr (Served) { // x for the CPU, on its way while the logits are awaited
        last = *a.source.cpu.sequence;
        for (int i = t; i < columns * (kMoeFrontHidden / 8); i += kThreads) {
            ggml::tile::cp_async16(served->x + i, reinterpret_cast<const uint4*>(a.x) + i, 16);
        }
        ggml::tile::cp_async_commit();
        served->framed[t] = home ? 1 : 0;
    }
    for (int j = t; j < a.max_jobs; j += kThreads) { a.job_counts[j] = 0U; }
    // The logits of expert t in every column, and the shared expert's in column t.
    std::uint32_t v[Columns] = {}, score = 0;
    const bool ok = front_wait(a.source, [&] {
#pragma unroll
        for (int c = 0; c < Columns; ++c) {
            if (c < columns) { v[c] = front_poll(&a.exchange->logits[c][t]); }
        }
        if (t < columns) { score = front_poll(&a.exchange->logits[t][kMoeFrontExperts]); }
        bool missing = score == kFrontMissing;
#pragma unroll
        for (int c = 0; c < Columns; ++c) { missing = missing || v[c] == kFrontMissing; }
        return missing;
    });
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
        if (c >= columns) { continue; }
        front_store(&a.exchange->logits[c][t], kFrontMissing);
        sm.logits[c][t] = __uint_as_float(v[c]);
    }
    if (t < columns) {
        front_store(&a.exchange->logits[t][kMoeFrontExperts], kFrontMissing);
        sm.logits[t][kMoeFrontExperts] = __uint_as_float(score);
    }
    if (!ok) { sm.failed = 1; }
    __syncthreads();
    if (sm.failed != 0) { // the error word ends the round: no job
        for (int j = t; j < a.max_jobs; j += kThreads) { a.job_lines[kScaledLineVectors * j] = make_uint4(0U, 0U, 0U, 0U); }
        if (t == 0) { *a.dispatch.job_count = 0; }
        if constexpr (Served) {
            if (t == 0) { a.call->pending = 0, a.call->jobs = 0; }
        }
        return;
    }
#pragma unroll
    for (int c = warp; c < Columns; c += kWarps) {
        std::uint32_t word = 0;
        int before         = 0;
        if (c < columns) {
            const int id = route_column<kMoeFrontWords>(&sm.logits[0][0], kMoeFrontExperts, kMoeFrontTop, c, false, a.ids, a.weights, a.gate);
            if (lane < kMoeFrontTop) { sm.routed[c * kMoeFrontTop + lane] = id; }
#pragma unroll
            for (int k = 0; k < kMoeFrontTop; ++k) {
                const int e = __shfl_sync(0xFFFFFFFFU, id, k);
                word |= e / 32 == lane ? 1U << (e % 32) : 0U;
                before += e / 32 < lane ? 1 : 0;
            }
        }
        if (lane < kMoeFrontWords) {
            sm.mask[c][lane]   = word;
            sm.before[c][lane] = before;
        }
    }
    __syncthreads();
    // moe_dispatch's tables: the entries below and at expert t, and the place of entry t among the entries by expert, then column. A
    // column routes an expert once at most, so both follow from the columns' masks.
    const int own = t < entries ? sm.routed[t] : 0, own_column = t / kMoeFrontTop;
    int first = 0, count = 0, place = 0;
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
        const std::uint32_t mask = sm.mask[c][warp], own_mask = sm.mask[c][own / 32];
        first += sm.before[c][warp] + __popc(mask & ((1U << lane) - 1U));
        count += static_cast<int>(mask >> lane & 1U);
        place += sm.before[c][own / 32] + __popc(own_mask & ((1U << (own % 32)) - 1U));
        place += c < own_column ? static_cast<int>(own_mask >> (own % 32) & 1U) : 0;
    }
    a.dispatch.offsets[t] = first;
    a.dispatch.counts[t]  = count;
    // An expert's jobs: one, or two of at most kJobLineColumns entries each where a call can give it more (dispatch.split_columns).
    const unsigned used  = __ballot_sync(0xFFFFFFFFU, count > 0);
    const unsigned twice = Columns > kJobLineColumns ? static_cast<unsigned>(__ballot_sync(0xFFFFFFFFU, count > kJobLineColumns)) : 0U;
    if (lane == 0) { sm.listed[warp] = __popc(used) + __popc(twice); }
    if (t < entries) {
        sm.entries[place]         = t;
        a.dispatch.entries[place] = t;
        if (a.route_log != nullptr) { a.route_log[t] = own; }
    }
    if (t == 0) { a.dispatch.offsets[kMoeFrontExperts] = entries; }
    __syncthreads();
    const unsigned below = (1U << lane) - 1U;
    int job = __popc(used & below) + __popc(twice & below), jobs = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        job += w < warp ? sm.listed[w] : 0;
        jobs += sm.listed[w];
    }
    static_assert(Columns <= 2 * kJobLineColumns);
    if constexpr (Served) {
        served->first[t] = first, served->count[t] = count;
        if (count > 0) {
            served->jobs[job]    = t;
            a.dispatch.jobs[job] = t;
        }
        if (t == 0) {
            served->job_count     = jobs;
            *a.dispatch.job_count = jobs;
        }
        ggml::tile::cp_async_wait<0>();
        __syncthreads();
        cpu_plan_body<true>(MoeFrontTables{*served, sm.entries, a.source, last}, a.dispatch.shared_first, a.source, static_cast<const bf16*>(nullptr), columns,
                            kMoeFrontTop, a.max_jobs, a.cpu_flags, a.call, served->plan);
        __syncthreads(); // the plan's flags
        if (count > 0) {
            // No flag is set where the plan chose no CPU job and skipped none.
            const bool flagged = (served->plan.chosen != 0 || a.source.tail_skip_rank > 0) && a.cpu_flags[job] != 0;
            if (!flagged && record == nullptr) { report_error(a.source, offloaded_moe::kErrorUnservedRecord); }
            std::uint64_t low = 0, high = 0;
#pragma unroll
            for (int k = 0; k < kJobLineColumns; ++k) {
                const std::uint64_t placed = static_cast<std::uint64_t>(k < count ? sm.entries[first + k] : 0) << (16 * (k & 3));
                if (k < 4) { low |= placed; } else { high |= placed; }
            }
            store_scaled_line(a.job_lines, job, flagged ? nullptr : record, t, first, count, low, high, scales);
        }
        for (int j = t; j < a.max_jobs; j += kThreads) {
            if (j >= jobs) { a.job_lines[kScaledLineVectors * j] = make_uint4(0U, 0U, 0U, 0U); }
        }
    } else {
        for (int part = 0; part * kJobLineColumns < count; ++part) {
            const int from = first + part * kJobLineColumns, held = min(count - part * kJobLineColumns, kJobLineColumns);
            a.dispatch.jobs[job + part] = t | part << 16;
            std::uint64_t low = 0, high = 0;
            std::int32_t entry[kJobLineColumns];
#pragma unroll
            for (int k = 0; k < kJobLineColumns; ++k) { entry[k] = k < held ? sm.entries[from + k] : 0; }
#pragma unroll
            for (int k = 0; k < kJobLineColumns; ++k) {
                const std::uint64_t placed = static_cast<std::uint64_t>(entry[k]) << (16 * (k & 3));
                if (k < 4) { low |= placed; } else { high |= placed; }
            }
            store_scaled_line(a.job_lines, job + part, record, t, from, held, low, high, scales);
        }
        for (int j = t; j < a.max_jobs; j += kThreads) {
            if (j >= jobs) { a.job_lines[kScaledLineVectors * j] = make_uint4(0U, 0U, 0U, 0U); }
        }
        if (t == 0) { *a.dispatch.job_count = jobs; }
    }
}

// The experts' input of one column as moe_experts_prepare writes it, a thread eight elements: the row pairs' blocks (Rows) or the limb
// planes.
template <bool Rows>
__device__ __forceinline__ void moe_front_encoder(const MoeFrontArgs& a, int column, unsigned* peaks) {
    const int t = static_cast<int>(threadIdx.x), lane = t % 32, warp = t / 32;
    pdl::wait_for_dependencies();
    const uint4 words = reinterpret_cast<const uint4*>(a.x + static_cast<std::size_t>(column) * kMoeFrontHidden)[t];
    const unsigned w[4] = {words.x, words.y, words.z, words.w};
    std::uint16_t v[8];
    unsigned peak = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = static_cast<std::uint16_t>(w[j / 2] >> (16 * (j % 2)));
        peak = max(peak, static_cast<unsigned>(v[j]) & 0x7FFFU);
    }
    peak = __reduce_max_sync(0xFFFFFFFFU, peak);
    if (lane == 0) { peaks[warp] = peak; }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kWarps; ++i) { peak = max(peak, peaks[i]); }
    const int emax = moe::wide::a16_emax(peak);
    if (t == 0) { a.x_emax[column] = emax; }
    constexpr int kRowBytes = moe::wide::a16_x_row_bytes(moe::kQwen4_35BShape);
    std::uint8_t* row       = a.x_rows + static_cast<std::size_t>(column) * kRowBytes;
    if constexpr (Rows) {
        FrontBlock& block = reinterpret_cast<FrontBlock*>(row)[t / 2];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            std::uint32_t lo = 0, mid = 0, hi = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto x = static_cast<std::uint32_t>(emax == canon::kA16NonFinite ? 0 : canon::a16_value(v[4 * half + j], emax));
                lo |= (x & 0xFFU) << (8 * j);
                mid |= ((x >> 8) & 0xFFU) << (8 * j);
                hi |= ((x >> 16) & 0xFFU) << (8 * j);
            }
            const int q  = 2 * (t % 2) + half;
            block.lo[q]  = lo;
            block.mid[q] = mid;
            block.hi[q]  = hi;
        }
    } else {
        moe::wide::store_a16_half(row, t / 2, t % 2, v, emax);
    }
}

template <int Columns>
__device__ __forceinline__ void moe_front_row_block(const MoeFrontArgs& a, int block, uint4* staged) {
    const int part = block % kMoeFrontRowCtas, from = block / kMoeFrontRowCtas * moe::kMaxColumns, live = min(a.columns - from, moe::kMaxColumns);
    if (live > 4) {
        moe_front_rows<8>(a, part, from, live, staged);
    } else if (live > 2) {
        moe_front_rows<4>(a, part, from, live, staged);
    } else if (live > 1) {
        moe_front_rows<2>(a, part, from, live, staged);
    } else {
        moe_front_rows<1>(a, part, from, live, staged);
    }
}

// The served form: the row blocks, then the planning block.
struct MoeFrontServedShared {
    MoeFrontShared<moe::kMaxColumns> route;
    MoeFrontServed served;
};
__global__ void __launch_bounds__(kThreads, 1) moe_front_served_kernel(MoeFrontArgs a) {
    extern __shared__ __align__(16) unsigned char front_bytes[];
    const int block = static_cast<int>(blockIdx.x);
    if (block < kMoeFrontRowCtas) {
        moe_front_row_block<moe::kMaxColumns>(a, block, reinterpret_cast<uint4*>(front_bytes));
    } else {
        static_assert(sizeof(MoeFrontServedShared) <= 48 * 1024, "the launch does not raise the kernel's shared-memory limit");
        auto& sm = *reinterpret_cast<MoeFrontServedShared*>(front_bytes);
        moe_front_planner<moe::kMaxColumns, true>(a, sm.route, &sm.served);
    }
}

template <bool Rows, int Columns>
__global__ void __launch_bounds__(kThreads, 1) moe_front_kernel(MoeFrontArgs a) {
    extern __shared__ __align__(16) unsigned char front_bytes[];
    const int block = static_cast<int>(blockIdx.x), role = block - Columns / moe::kMaxColumns * kMoeFrontRowCtas;
    if (role < 0) {
        moe_front_row_block<Columns>(a, block, reinterpret_cast<uint4*>(front_bytes));
    } else if (role == 0) {
        moe_front_planner(a, *reinterpret_cast<MoeFrontShared<Columns>*>(front_bytes));
    } else {
        moe_front_encoder<Rows>(a, role - 1, reinterpret_cast<unsigned*>(front_bytes));
    }
}
