// latent_front (latent_moe.h): a short call's way from its block's input to its routed experts in one grid. Included by
// moe_layer.cu after the CPU plan and the calls' bookkeeping, which it shares.
//
// As kernels of their own the router's projection, the route, the latent projection, the dispatch, the encoding of the
// experts' input and the plan of the CPU's jobs took 50 us of every recurrence block of a four-column round and 34 us of an
// attention block, and nothing else of the block's routed branch can start before them (RTX 5090 timelines of 2026-12-20).
// Each boundary costs a launch and two or three trips through L2 behind the other stream's projection, and in the
// recurrence blocks the route's single block waited another 12 us for a place: that projection had filled every SM. Here all
// blocks have their places before it starts, and wait for values, not for grids:
//
// - kFrontRowCtas blocks take the rows of the router and of the latent projection, one a warp: a lane's whole share of the
//   weights is on its way before x is there (the call is a programmatic dependent in captured graphs).
// - One block plans the call. It ranks every column's experts (latent_route.cuh), writes what moe_dispatch writes and then,
//   where a CPU channel serves the call, plans the CPU's jobs as moe_route_dispatch_plan does, from its own copies of the
//   tables and of the resident experts, so no step of it waits for the memory again.
// - One block a column encodes the experts' input as mxfp4_prepare_kernel does.
//
// The planner also leaves the job lines (pass_common.cuh), which the experts' passes read in the tables' place. The up pass over
// the resident experts need not wait for this kernel's end, which comes 5 us and more after the lines (the plan, its fence over the
// host's memory, the next launch): in a captured graph it is a programmatic dependent, takes its places while this one runs and
// waits for FrontExchange::ready. The planner clears that word before it lets dependents start, so none reads an earlier call's,
// and before it tells the encoders to count.
//
// The blocks hand each other values through `exchange`, a word each: kFrontMissing until its row's warp stores it. A word has one
// writer and one reader (the latent input has two copies, the planner's for the CPU and the encoders'), and the reader puts
// kFrontMissing back, so a call finds the exchange as the call before it did. The stores and the polls are relaxed atomics of
// one size at device scope, so a poll sees a whole value or none; the value is all that is passed.
//
// The sums are the separate kernels': a lane adds the 8-element chunks lane, lane + 32, ... of a row in order and the warp
// reduces by one butterfly, for BF16 rows (projection_fp32.cu, bf16_skinny.cuh) as for Q8 rows (q8_a16_simt.cuh).

constexpr int kFrontColumns = kLatentFrontColumns;
constexpr int kFrontInput   = 3072;
constexpr int kFrontLatent  = 768;
constexpr int kFrontExperts = latent_route::kExperts;
constexpr int kFrontTop     = latent_route::kTop;
constexpr int kFrontChunks  = kFrontInput / 8 / 32; // the 8-element chunks of a row a lane takes
constexpr int kFrontRowCtas = (kFrontExperts + kFrontLatent) / kWarps;
constexpr int kFrontRouterCtas = kFrontExperts / kWarps;
constexpr int kFrontEntries = kFrontTop * kFrontColumns;
constexpr int kFrontVectors = kFrontLatent / 8;     // 16-byte vectors of a column's BF16 latent input
constexpr std::uint32_t kFrontMissing = 0xFFFFFFFFU;
static_assert(kThreads == latent_route::kThreads && kFrontColumns <= kWarps && kFrontEntries <= kThreads &&
              kFrontExperts % kWarps == 0 && kFrontLatent % kWarps == 0 && kFrontInput % 256 == 0);

// Sixteen elements of the experts' input as nvfp4_pass.cu's A16Act: four elements' bytes a word, by limb.
struct FrontBlock {
    std::uint32_t lo[4], mid[4], hi[4];
};
static_assert(kFrontLatent == moe::kMistral5Shape.hidden &&
              moe::wide::a16_x_row_bytes(moe::kMistral5Shape) == kFrontLatent / 16 * static_cast<int>(sizeof(FrontBlock)));

struct FrontExchange {
    std::uint32_t logits[kFrontColumns][kFrontExperts];   // FP32
    std::uint32_t published[kFrontColumns][kFrontLatent]; // BF16 in the low half, for the planner
    std::uint32_t encoded[kFrontColumns][kFrontLatent];   // the same, for the encoders
    std::uint32_t open[kFrontColumns];                    // the planner to each encoder: `ready` counts for this call
    // Blocks that have left what the resident pass reads: every encoder, and the planner, which adds the call's jobs << 8 and
    // those with a frame << 16. Not cleaned up: the next call's planner clears it.
    std::uint32_t ready, padding[3];
};
static_assert(kFrontColumns + 1 < 256 && kFrontEntries < 256);

struct FrontArgs {
    MoeDispatch dispatch;
    MoeExpertSource source;
    const bf16* x;                // [columns][kFrontInput]
    const bf16* router;           // [kFrontExperts][kFrontInput]
    const void* down;             // [kFrontLatent][kFrontInput]: BF16, or Q8 codes
    const std::uint16_t* scales;  // Q8: FP16, one per 32 codes
    const float* bias;            // [kFrontExperts]
    FrontExchange* exchange;
    std::int32_t* ids;            // [columns][kFrontTop], as are the weights
    float* weights;
    float* gate;                  // [columns]
    bf16* latent;                 // [columns][kFrontLatent]
    std::int32_t* route_log;      // null, or [columns][kFrontTop]
    std::int32_t* cpu_flags;
    CpuCall* call;                // null: the CPU serves none of the call's misses
    std::uint32_t* job_counts;    // [max_jobs], cleared
    uint4* job_lines;             // [1 + 2 max_jobs]
    std::uint8_t* x_rows;         // [columns]: a FrontBlock per 16 elements
    std::int32_t* x_emax;         // [columns]
    float scale;
    int columns, max_jobs;
};

__device__ __forceinline__ std::uint32_t front_poll(const std::uint32_t* word) {
    std::uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(word) : "memory");
    return v;
}

__device__ __forceinline__ void front_store(std::uint32_t* word, std::uint32_t v) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(word), "r"(v) : "memory");
}

// By one thread, after a barrier behind every store it stands for.
__device__ __forceinline__ void front_leave(FrontExchange* exchange, std::uint32_t what) {
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(&exchange->ready), "r"(what) : "memory");
}

// Polls until missing() is false, for at most MoeExpertSource::down_ready_timeout_ns of the thread's own running time (a gap
// between two polls counts for a tenth of a millisecond at most: a grid can lose the GPU to another process). False, with
// kErrorDownStalled in the call's error word, when the bound passes: a lost value fails the round and never hangs the GPU.
template <class Missing>
__device__ __forceinline__ bool front_wait(const MoeExpertSource& source, const Missing& missing) {
    if (!missing()) { return true; }
    constexpr std::uint64_t kGap = 100'000;
    std::uint64_t last = global_ns(), waited = 0;
    while (missing()) {
        const std::uint64_t now = global_ns();
        waited += min(now - last, kGap);
        last = now;
        if (waited > source.down_ready_timeout_ns) {
            report_error(source, moe::kErrorDownStalled);
            return false;
        }
    }
    return true;
}

// Takes a block's share of the latent input from the exchange into shared memory: word t + kThreads k of `count`, k < Held, for
// thread t, a line of 32 words a warp's load. `waiting` starts as front_share() and keeps the k still missing.
template <int Held>
__device__ __forceinline__ unsigned front_share(int count) {
    unsigned waiting = 0;
#pragma unroll
    for (int k = 0; k < Held; ++k) { waiting |= static_cast<int>(threadIdx.x) + kThreads * k < count ? 1U << k : 0U; }
    return waiting;
}

template <int Held>
__device__ __forceinline__ void front_take(std::uint32_t* words, std::uint16_t* to, unsigned& waiting) {
    std::uint32_t v[Held];
#pragma unroll
    for (int k = 0; k < Held; ++k) {
        if ((waiting >> k & 1U) != 0U) { v[k] = front_poll(words + threadIdx.x + kThreads * k); }
    }
#pragma unroll
    for (int k = 0; k < Held; ++k) {
        if ((waiting >> k & 1U) == 0U || v[k] == kFrontMissing) { continue; }
        to[threadIdx.x + kThreads * k] = static_cast<std::uint16_t>(v[k]);
        front_store(words + threadIdx.x + kThreads * k, kFrontMissing);
        waiting &= ~(1U << k);
    }
}

// One row of the router or of the latent projection a warp, against every column.
template <bool Q8>
__device__ __forceinline__ void front_rows(const FrontArgs& a, uint4* staged) {
    const int lane = static_cast<int>(threadIdx.x) % 32, warp = static_cast<int>(threadIdx.x) / 32;
    const bool router = static_cast<int>(blockIdx.x) < kFrontRouterCtas;
    const bool codes  = Q8 && !router;
    const int row     = kWarps * static_cast<int>(blockIdx.x) + warp - (router ? 0 : kFrontExperts);
    uint4 held[kFrontChunks];
    if (codes) {
        const auto* w = reinterpret_cast<const uint2*>(static_cast<const std::uint8_t*>(a.down) + static_cast<std::size_t>(row) * kFrontInput);
        const auto* s = a.scales + static_cast<std::size_t>(row) * (kFrontInput / 32);
#pragma unroll
        for (int i = 0; i < kFrontChunks; ++i) {
            const uint2 v = __ldcs(w + lane + 32 * i);
            held[i].x     = v.x;
            held[i].y     = v.y;
            held[i].z     = __ldcs(s + 8 * i + lane / 4);
        }
    } else {
        const auto* rows = router ? a.router : static_cast<const bf16*>(a.down);
        const auto* w    = reinterpret_cast<const uint4*>(rows + static_cast<std::size_t>(row) * kFrontInput);
#pragma unroll
        for (int i = 0; i < kFrontChunks; ++i) { held[i] = __ldcs(w + lane + 32 * i); }
    }
    pdl::wait_for_dependencies();
    constexpr int kVectors = kFrontInput / 8; // of a column
    const auto* x          = reinterpret_cast<const uint4*>(a.x);
    for (int i = static_cast<int>(threadIdx.x); i < a.columns * kVectors; i += kThreads) {
        const auto to = static_cast<unsigned>(__cvta_generic_to_shared(staged + i));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(to), "l"(x + i) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    float sums[kFrontColumns] = {};
#pragma unroll
    for (int i = 0; i < kFrontChunks; ++i) {
        float w[8];
        if (codes) {
            const float scale = __half2float(__ushort_as_half(static_cast<unsigned short>(held[i].z)));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                w[j] = static_cast<float>(static_cast<std::int8_t>((j < 4 ? held[i].x : held[i].y) >> (8 * (j & 3)))) * scale;
            }
        } else {
            const bf16* v = reinterpret_cast<const bf16*>(&held[i]);
#pragma unroll
            for (int j = 0; j < 8; ++j) { w[j] = __bfloat162float(v[j]); }
        }
#pragma unroll
        for (int c = 0; c < kFrontColumns; ++c) {
            if (c >= a.columns) { continue; }
            const uint4 packed = staged[c * kVectors + lane + 32 * i];
            const bf16* v      = reinterpret_cast<const bf16*>(&packed);
#pragma unroll
            for (int j = 0; j < 8; ++j) { sums[c] = fmaf(w[j], __bfloat162float(v[j]), sums[c]); }
        }
    }
#pragma unroll
    for (int c = 0; c < kFrontColumns; ++c) {
        if (c >= a.columns) { continue; }
        float v = sums[c];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFU, v, offset); }
        if (lane != 0) { continue; }
        if (router) {
            const std::uint32_t bits = __float_as_uint(v);
            front_store(&a.exchange->logits[c][row], bits == kFrontMissing ? canon::kCanonicalNan : bits);
        } else {
            const bf16 rounded = __float2bfloat16_rn(v);
            a.latent[static_cast<std::size_t>(c) * kFrontLatent + row] = rounded;
            const std::uint32_t bits = __bfloat16_as_ushort(rounded);
            front_store(&a.exchange->encoded[c][row], bits);
            if (a.call != nullptr) { front_store(&a.exchange->published[c][row], bits); }
        }
    }
}

struct FrontShared {
    latent_route::Candidates candidates[kFrontColumns];
    std::int32_t routed[kFrontEntries];
    std::int32_t entries[kFrontEntries];
    std::int32_t jobs[kFrontEntries];
    std::int32_t offsets[kFrontExperts + 1];
    std::int32_t listed[2][kWarps]; // experts with entries among threads' first and second experts, by warp
    std::int32_t job_count;
    std::int32_t failed;
    CpuPlanShared<true> plan;
    alignas(16) std::uint16_t latent[kFrontColumns * kFrontLatent];
    std::int32_t frames[kFrontExperts];
};

// The planner's own copies for cpu_plan_body.
struct FrontTables {
    const FrontShared& sm;
    const MoeExpertSource& source;
    std::uint32_t last; // the last request's sequence
    __device__ __forceinline__ offloaded_moe::MissCostParams costs() const { return *source.plan_cost_params; }
    // Every column at its own index.
    __device__ __forceinline__ void send_columns(const MoeCpuChannel& channel, std::uint32_t sequence, int columns) const {
        const auto* from = reinterpret_cast<const uint4*>(sm.latent);
        uint4* const to  = message_x(channel, sequence, kFrontLatent);
        for (int i = static_cast<int>(threadIdx.x); i < columns * kFrontVectors; i += kThreads) { send_x(to + i, from[i]); }
    }
    __device__ __forceinline__ int job_count() const { return sm.job_count; }
    __device__ __forceinline__ int job(int j) const { return sm.jobs[j]; }
    __device__ __forceinline__ int offset(int expert) const { return sm.offsets[expert]; }
    __device__ __forceinline__ int count(int expert) const { return sm.offsets[expert + 1] - sm.offsets[expert]; }
    __device__ __forceinline__ int entry(int i) const { return sm.entries[i]; }
    __device__ __forceinline__ int route_count(int expert) const { return count(expert); }
    __device__ __forceinline__ bool resident(int expert) const { return sm.frames[expert] >= 0; }
};

// moe_dispatch's tables from the call's ids in shared memory. Thread t counts the entries below and at its experts t and
// t + kThreads, and the place of entry t among the entries by expert, then column.
__device__ __forceinline__ void front_dispatch(const FrontArgs& a, FrontShared& sm, int entries) {
    const int t = static_cast<int>(threadIdx.x), lane = t % 32, warp = t / 32;
    const int own = t < entries ? sm.routed[t] : kFrontExperts;
    int below[2] = {0, 0}, same[2] = {0, 0}, place = 0;
    for (int i = 0; i < entries; ++i) {
        const int id = sm.routed[i];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            below[j] += id < t + kThreads * j ? 1 : 0;
            same[j] += id == t + kThreads * j ? 1 : 0;
        }
        place += id < own || (id == own && i < t) ? 1 : 0;
    }
    unsigned used[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int expert            = t + kThreads * j;
        sm.offsets[expert]          = below[j];
        a.dispatch.offsets[expert]  = below[j];
        a.dispatch.counts[expert]   = same[j];
        used[j]                     = __ballot_sync(0xFFFFFFFFU, same[j] > 0);
        if (lane == 0) { sm.listed[j][warp] = __popc(used[j]); }
    }
    if (t < entries) {
        sm.entries[place]         = t;
        a.dispatch.entries[place] = t;
        if (a.route_log != nullptr) { a.route_log[t] = own; }
    }
    if (t == 0) {
        sm.offsets[kFrontExperts]         = entries;
        a.dispatch.offsets[kFrontExperts] = entries;
    }
    __syncthreads();
    int before = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (w == warp && same[j] > 0) {
                const int at         = before + __popc(used[j] & ((1U << lane) - 1U));
                sm.jobs[at]          = t + kThreads * j;
                a.dispatch.jobs[at]  = t + kThreads * j;
            }
            before += sm.listed[j][w];
        }
    }
    if (t == 0) {
        sm.job_count          = before;
        *a.dispatch.job_count = before;
    }
    __syncthreads();
}

// The job lines, from the tables in shared memory: thread t job t's.
__device__ __forceinline__ void front_lines(const FrontArgs& a, FrontShared& sm) {
    static_assert(kFrontColumns <= kJobLineColumns); // an expert has at most one entry a column
    const int t = static_cast<int>(threadIdx.x), lane = t % 32, warp = t / 32, jobs = sm.job_count;
    const bool mine = t < jobs;
    int expert = 0, frame = -1;
    if (mine) {
        expert = sm.jobs[t];
        frame  = sm.frames[expert];
    }
    const unsigned here = __ballot_sync(0xFFFFFFFFU, mine && frame >= 0);
    if (lane == 0) { sm.listed[0][warp] = __popc(here); }
    __syncthreads();
    int before = __popc(here & ((1U << lane) - 1U)), home = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        before += w < warp ? sm.listed[0][w] : 0;
        home += sm.listed[0][w];
    }
    if (mine) {
        const int first = sm.offsets[expert], count = sm.offsets[expert + 1] - first;
        std::uint32_t columns = 0;
        for (int k = 0; k < count; ++k) { columns |= static_cast<std::uint32_t>(sm.entries[first + k] / kFrontTop) << (4 * k); }
        const uint4 line = job_line(frame, first, count, columns, expert, t);
        a.job_lines[1 + t] = line;
        a.job_lines[1 + a.max_jobs + (frame >= 0 ? before : a.max_jobs - 1 - (t - before))] = line;
    }
    if (t == 0) { a.job_lines[0] = make_uint4(static_cast<unsigned>(jobs), static_cast<unsigned>(home), 0U, 0U); }
    __syncthreads();
    if (t == 0) { front_leave(a.exchange, 1U | static_cast<std::uint32_t>(jobs) << 8 | static_cast<std::uint32_t>(home) << 16); }
}

__device__ __forceinline__ void front_planner(const FrontArgs& a, FrontShared& sm) {
    const int t = static_cast<int>(threadIdx.x), lane = t % 32, warp = t / 32;
    const int columns = a.columns, entries = kFrontTop * columns;
    const bool cpu    = a.call != nullptr;
    // The host changes the resident experts between rounds only, and nothing on the device writes the bias.
    float bias[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        bias[j]                     = a.bias[t + kThreads * j];
        sm.frames[t + kThreads * j] = a.source.frames[t + kThreads * j];
    }
    if (t == 0) { sm.failed = 0; }
    pdl::wait_for_dependencies();
    const std::uint32_t last = cpu ? *a.source.cpu.sequence : 0U;
    for (int j = t; j < a.max_jobs; j += kThreads) { a.job_counts[j] = 0U; }
    __syncthreads();
    // The thread's logits, and its share of the latent input for the CPU, whose polls leave with them.
    std::uint32_t logits[kFrontColumns][2] = {};
    constexpr int kHeld = kFrontColumns * kFrontLatent / kThreads;
    unsigned waiting    = cpu ? front_share<kHeld>(columns * kFrontLatent) : 0U;
    bool ok = front_wait(a.source, [&] {
#pragma unroll
        for (int c = 0; c < kFrontColumns; ++c) {
            if (c >= columns) { continue; }
#pragma unroll
            for (int j = 0; j < 2; ++j) { logits[c][j] = front_poll(&a.exchange->logits[c][t + kThreads * j]); }
        }
        front_take<kHeld>(&a.exchange->published[0][0], sm.latent, waiting);
        bool missing = false;
#pragma unroll
        for (int c = 0; c < kFrontColumns; ++c) { missing = missing || logits[c][0] == kFrontMissing || logits[c][1] == kFrontMissing; }
        return missing;
    });
    float prob[kFrontColumns][2];
    unsigned key[kFrontColumns][2];
#pragma unroll
    for (int c = 0; c < kFrontColumns; ++c) {
        if (c >= columns) { continue; }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            front_store(&a.exchange->logits[c][t + kThreads * j], kFrontMissing);
            prob[c][j] = canon::sigmoid_c(__uint_as_float(logits[c][j]));
            key[c][j]  = latent_route::rank_key(canon::add_rn(prob[c][j], bias[j]));
        }
    }
    latent_route::first_ten(prob, key, columns, sm.candidates);
    __syncthreads();
    if (warp < columns) {
        int expert;
        float selected, sum;
        latent_route::merge(sm.candidates[warp], expert, selected, sum);
        if (lane < kFrontTop) {
            const int at  = warp * kFrontTop + lane;
            sm.routed[at] = expert;
            a.ids[at]     = expert;
            a.weights[at] = canon::mul_rn(canon::div_rn(selected, sum), a.scale);
        }
        if (lane == 0) { a.gate[warp] = 1.0F; }
    }
    if (waiting != 0U) {
        ok = front_wait(a.source, [&] {
            front_take<kHeld>(&a.exchange->published[0][0], sm.latent, waiting);
            return waiting != 0U;
        }) && ok;
    }
    if (!ok) { sm.failed = 1; }
    __syncthreads();
    if (sm.failed != 0) { // the error word ends the round: no job, nothing for the CPU
        if (t == 0) {
            *a.dispatch.job_count = 0;
            a.job_lines[0]        = make_uint4(0U, 0U, 0U, 0U);
            front_leave(a.exchange, 1U);
            if (cpu) { a.call->pending = 0; }
        }
        return;
    }
    front_dispatch(a, sm, entries);
    front_lines(a, sm);
    if (cpu) {
        cpu_plan_body<true>(FrontTables{sm, a.source, last}, a.dispatch.shared_first, a.source, static_cast<const bf16*>(nullptr), columns, kFrontTop,
                            a.max_jobs, a.cpu_flags, a.call, sm.plan);
    }
}

struct FrontEncoderShared {
    alignas(8) std::uint16_t latent[kFrontLatent];
    unsigned peaks[kWarps];
};

// The blocks and the exponent of one column of the experts' input (encode_a16_columns' values), a thread four elements.
__device__ __forceinline__ void front_encoder(const FrontArgs& a, int column, FrontEncoderShared& sm) {
    const int t = static_cast<int>(threadIdx.x), lane = t % 32, warp = t / 32;
    constexpr int kHeld = kFrontLatent / kThreads;
    pdl::wait_for_dependencies();
    unsigned waiting = front_share<kHeld>(kFrontLatent);
    (void)front_wait(a.source, [&] { // after a lost value the round has failed, whatever is encoded
        front_take<kHeld>(a.exchange->encoded[column], sm.latent, waiting);
        return waiting != 0U;
    });
    unsigned peak = 0;
#pragma unroll
    for (int k = 0; k < kHeld; ++k) { peak = max(peak, static_cast<unsigned>(sm.latent[t + kThreads * k]) & 0x7FFFU); }
    peak = __reduce_max_sync(0xFFFFFFFFU, peak);
    if (lane == 0) { sm.peaks[warp] = peak; }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < kWarps; ++w) { peak = max(peak, sm.peaks[w]); }
    const int emax = peak >= 0x7F80U ? canon::kA16NonFinite : max(static_cast<int>(peak >> 7), 1);
    if (t == 0) { a.x_emax[column] = emax; }
    if (t < kFrontLatent / 4) {
        std::uint32_t lo = 0, mid = 0, hi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto x = static_cast<std::uint32_t>(emax == canon::kA16NonFinite ? 0 : canon::a16_value(sm.latent[4 * t + j], emax));
            lo |= (x & 0xFFU) << (8 * j);
            mid |= ((x >> 8) & 0xFFU) << (8 * j);
            hi |= ((x >> 16) & 0xFFU) << (8 * j);
        }
        constexpr int kRowBytes = moe::wide::a16_x_row_bytes(moe::kMistral5Shape);
        FrontBlock& block       = reinterpret_cast<FrontBlock*>(a.x_rows + static_cast<std::size_t>(column) * kRowBytes)[t / 4];
        block.lo[t % 4]  = lo;
        block.mid[t % 4] = mid;
        block.hi[t % 4]  = hi;
    }
    __syncthreads();
    if (t == 0) {
        // Not before the planner has cleared the count. After a lost word the round has failed (front_wait), and the passes with it.
        (void)front_wait(a.source, [&] { return front_poll(&a.exchange->open[column]) == kFrontMissing; });
        front_store(&a.exchange->open[column], kFrontMissing);
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        front_leave(a.exchange, 1U);
    }
}

template <bool Q8>
__global__ void __launch_bounds__(kThreads, 1) latent_front_kernel(FrontArgs a) {
    extern __shared__ __align__(16) unsigned char front_bytes[];
    const int role = static_cast<int>(blockIdx.x) - kFrontRowCtas;
    if (role != 0) {
        pdl::trigger_dependents();
    } else if (threadIdx.x == 0) { // no pass of an earlier call still reads the word: those ended before this call's input was made
        front_store(&a.exchange->ready, 0U);
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
#pragma unroll
        for (int c = 0; c < kFrontColumns; ++c) {
            if (c < a.columns) { front_store(&a.exchange->open[c], 1U); }
        }
        pdl::trigger_dependents();
    }
    if (role < 0) {
        front_rows<Q8>(a, reinterpret_cast<uint4*>(front_bytes));
    } else if (role == 0) {
        front_planner(a, *reinterpret_cast<FrontShared*>(front_bytes));
    } else {
        front_encoder(a, role - 1, *reinterpret_cast<FrontEncoderShared*>(front_bytes));
    }
}
