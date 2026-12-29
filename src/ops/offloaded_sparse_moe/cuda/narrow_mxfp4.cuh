// Mistral 5's MXFP4 expert banks (mxfp4_expert_rg16_v1; docs/maintainer/mistral5_nano-design.md §9.8) on the GPU,
// included by nvfp4_pass.cu after the row-pair kernels, whose A16 encoding, h rows and per-job h counts they share.
// Every A16 job takes these kernels at every column count. The arithmetic
// is ops/mxfp4/mxfp4_exact.h, so every output equals the CPU engine's (cpu/mxfp4_expert.h) bit for bit.
//
// - The call's x is encoded once (mxfp4_prepare_kernel) into the workspace's x rows as A16Act blocks with its column
//   exponents, and the jobs' h counts are cleared.
// - Up, in calls of at most eight columns: narrow_mxfp4_stream.cuh.
// - Up, wider: one CTA per kMxfp4UpGroups up row groups of a job, a warp per row group (24 units of 32 elements). Lane
//   l = 8 s + i holds rows i and i + 8 of units s, s + 4, ..., s + 20: eight code words and two scale words a unit,
//   loaded once and kept in registers for every column of the job. A unit's block product against the column's two
//   A16 blocks is three dp4a chains a row, wrapping in 32 bits to the exact P_b (|P_b| < 2^30).
// - Each row's sum skips its dead blocks and takes P_b 2^(e_b - e_ref) relative to its smallest scale word when all
//   its words span at most 26 binades, else to its smallest live one: in int64 when its live words span at most 26
//   (every row of the checkpoint but 279 down rows of layer 5's expert 74), else the warp (or CTA) sums every row in
//   int128 (mxfp4::add_block). Exact either way, so the choice changes no bit.
// - An up row's BF16 output goes through the bank's clamped ReLU² table (MoeGgmlBank::relu2) into the entry's h row,
//   counted (red.release) only for short calls with overlapping up and down grids.
// - Down, for records in the load's tall form: narrow_mxfp4_tall.cuh.
// - Down, as stored: one CTA per down row group of a job, warp w taking units 16 w .. 16 w + 15 (lane l = 8 s + i: units
//   16 w + s + 4 t), its rows' references from every warp's scale words. The CTA waits for its job's h count (the
//   intermediate size per column), encodes each column's h under its own exponent in shared memory, and writes the
//   outputs.

// Mistral 5's expert geometry (kMistral5Shape) as the kernels index it.
struct Mxfp4Geometry {
    static constexpr int kHidden        = 768;
    static constexpr int kIntermediate  = 4096;
    static constexpr int kUpRowGroups   = kIntermediate / 16; // 256
    static constexpr int kUpBlocks      = kHidden / 32;       // 24 units a row group
    static constexpr int kDownRowGroups = kHidden / 16;       // 48
    static constexpr int kDownBlocks    = kIntermediate / 32; // 128 units a row group
    static constexpr int kUnitBytes     = 272;
    static constexpr std::size_t kUpBytes = static_cast<std::size_t>(kUpRowGroups) * kUpBlocks * kUnitBytes;
    static constexpr int kXRowBytes     = kHidden / 16 * static_cast<int>(sizeof(A16Act));             // 2,304
    static constexpr int kHRowElements  = moe::wide::a16_h_row_bytes(moe::kMistral5Shape) / 2;         // 6,144
};
static_assert(Mxfp4Geometry::kHidden == moe::kMistral5Shape.hidden && Mxfp4Geometry::kIntermediate == moe::kMistral5Shape.intermediate &&
                  Mxfp4Geometry::kUnitBytes == static_cast<int>(moe::kMxfp4UnitBytes) &&
                  Mxfp4Geometry::kUpBytes == moe::mxfp4_up_bytes(moe::kMistral5Shape),
              "the kernels' geometry is kMistral5Shape's record");
static_assert(Mxfp4Geometry::kXRowBytes == moe::wide::a16_x_row_bytes(moe::kMistral5Shape) &&
                  Mxfp4Geometry::kHRowElements >= Mxfp4Geometry::kIntermediate,
              "an x row of A16Act blocks is the workspace's x row; an h row holds the BF16 h");

constexpr int kMxfp4UpGroups    = kWarps;                               // up row groups a CTA: a warp each
constexpr int kMxfp4UpUnits     = Mxfp4Geometry::kUpBlocks / 4;         // 6 units a lane
constexpr int kMxfp4DownUnits   = Mxfp4Geometry::kDownBlocks / kWarps;  // 16 units a warp
constexpr int kMxfp4DownLane    = kMxfp4DownUnits / 4;                  // 4 units a lane
constexpr int kMxfp4Int64Spread = 26;                                   // mxfp4_exact.h, cpu/mxfp4_expert.cpp
static_assert(Mxfp4Geometry::kUpBlocks % 4 == 0 && Mxfp4Geometry::kUpRowGroups % kMxfp4UpGroups == 0 &&
              Mxfp4Geometry::kDownBlocks % (4 * kWarps) == 0);

// A lane's code words of one unit (word q: element 4 q .. 4 q + 3 of rows i, low nibbles, and i + 8, high) and its two
// rows' scale words (byte 0: row i, byte 1: row i + 8).
struct Mxfp4Unit {
    std::uint32_t codes[8];
    std::uint32_t scales;
};

__device__ __forceinline__ Mxfp4Unit mxfp4_load_unit(const std::uint8_t* unit, int i) {
    Mxfp4Unit u;
#pragma unroll
    for (int q = 0; q < 8; ++q) { u.codes[q] = __ldg(reinterpret_cast<const unsigned*>(unit + 32 * q + 4 * i)); }
    u.scales = static_cast<std::uint32_t>(__ldg(unit + 256 + i)) | (static_cast<std::uint32_t>(__ldg(unit + 264 + i)) << 8);
    return u;
}

// Whether row i (half 0) or row i + 8 (half 1) of a unit has a code of nonzero magnitude.
__device__ __forceinline__ bool mxfp4_live(const Mxfp4Unit& u, int half) {
    std::uint32_t any = 0;
#pragma unroll
    for (int q = 0; q < 8; ++q) { any |= u.codes[q]; }
    return (any & (half == 0 ? 0x07070707U : 0x70707070U)) != 0;
}

// The exact block products of rows i (p0) and i + 8 (p1) against the column's two A16 blocks of the unit.
__device__ __forceinline__ void mxfp4_products(const Mxfp4Unit& u, const A16Act& a0, const A16Act& a1, int& p0, int& p1) {
    int l0 = 0, m0 = 0, h0 = 0, l1 = 0, m1 = 0, h1 = 0;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const A16Act& a = q < 4 ? a0 : a1;
        const int k     = q % 4;
        const int c0    = static_cast<int>(canon::e2m1_x2_quad(u.codes[q] & 0x0F0F0F0FU));
        const int c1    = static_cast<int>(canon::e2m1_x2_quad((u.codes[q] >> 4) & 0x0F0F0F0FU));
        l0 = dp4a_su(c0, a.lo[k], l0);
        m0 = dp4a_su(c0, a.mid[k], m0);
        h0 = __dp4a(c0, a.hi[k], h0);
        l1 = dp4a_su(c1, a.lo[k], l1);
        m1 = dp4a_su(c1, a.mid[k], m1);
        h1 = __dp4a(c1, a.hi[k], h1);
    }
    // Wrapping assembly: the true block products fit int32.
    p0 = static_cast<int>(static_cast<unsigned>(l0) + (static_cast<unsigned>(m0) << 8) + (static_cast<unsigned>(h0) << 16));
    p1 = static_cast<int>(static_cast<unsigned>(l1) + (static_cast<unsigned>(m1) << 8) + (static_cast<unsigned>(h1) << 16));
}

// A row's scale-word extremes over some of its units: every word, and the live blocks' (255 / 0 when none).
struct Mxfp4Span {
    int lo = 255, hi = 0, live_lo = 255, live_hi = 0;
    __device__ void add(int e, bool live) {
        lo = min(lo, e);
        hi = max(hi, e);
        if (live) {
            live_lo = min(live_lo, e);
            live_hi = max(live_hi, e);
        }
    }
    __device__ void merge(const Mxfp4Span& o) {
        lo      = min(lo, o.lo);
        hi      = max(hi, o.hi);
        live_lo = min(live_lo, o.live_lo);
        live_hi = max(live_hi, o.live_hi);
    }
    // The span of lanes l ^ 8 and l ^ 16 (the other unit sets of the same rows) merged in.
    __device__ void merge_lanes() {
#pragma unroll
        for (int offset = 8; offset <= 16; offset <<= 1) {
            Mxfp4Span o;
            o.lo      = __shfl_xor_sync(0xFFFFFFFFU, lo, offset);
            o.hi      = __shfl_xor_sync(0xFFFFFFFFU, hi, offset);
            o.live_lo = __shfl_xor_sync(0xFFFFFFFFU, live_lo, offset);
            o.live_hi = __shfl_xor_sync(0xFFFFFFFFU, live_hi, offset);
            merge(o);
        }
    }
    // The row's reference exponent (mxfp4_exact.h: at or below its smallest live word) and whether it sums in int128.
    __device__ int reference() const { return hi - lo <= kMxfp4Int64Spread ? lo : live_lo; }
    __device__ bool wide() const { return hi - lo > kMxfp4Int64Spread && live_lo <= live_hi && live_hi - live_lo > kMxfp4Int64Spread; }
};

// The sum of a value over lanes l, l ^ 8, l ^ 16 and l ^ 24 (the four unit sets of the same rows).
__device__ __forceinline__ std::int64_t mxfp4_lane_sum(std::int64_t v) {
#pragma unroll
    for (int offset = 8; offset <= 16; offset <<= 1) { v += __shfl_xor_sync(0xFFFFFFFFU, v, offset); }
    return v;
}

__device__ __forceinline__ exact::I128 mxfp4_lane_sum(exact::I128 v) {
#pragma unroll
    for (int offset = 8; offset <= 16; offset <<= 1) {
        exact::I128 o;
        o.lo = __shfl_xor_sync(0xFFFFFFFFU, v.lo, offset);
        o.hi = __shfl_xor_sync(0xFFFFFFFFU, v.hi, offset);
        exact::add(v, o);
    }
    return v;
}

__device__ __forceinline__ exact::I128 mxfp4_i128(std::int64_t v) {
    exact::I128 r;
    r.lo = static_cast<std::uint64_t>(v);
    r.hi = v < 0 ? -1 : 0;
    return r;
}

// A lane's two rows' sums over `Units` units (units[t] against the column's blocks acts[2 b_t], acts[2 b_t + 1]),
// relative to e0 (row i) and e1 (row i + 8), dead blocks skipped: int64, or with Wide int128.
template <int Units, bool Wide, class Sum>
__device__ __forceinline__ void mxfp4_lane_sums(const Mxfp4Unit (&u)[Units], const int (&block)[Units], const A16Act* acts,
                                                int e0, int e1, Sum& s0, Sum& s1) {
    s0 = Sum{};
    s1 = Sum{};
#pragma unroll
    for (int t = 0; t < Units; ++t) {
        int p0, p1;
        mxfp4_products(u[t], acts[2 * block[t]], acts[2 * block[t] + 1], p0, p1);
        const int w0 = static_cast<int>(u[t].scales & 0xFFU), w1 = static_cast<int>((u[t].scales >> 8) & 0xFFU);
        const bool live0 = mxfp4_live(u[t], 0), live1 = mxfp4_live(u[t], 1);
        if constexpr (Wide) {
            if (live0) { mxfp4::add_block(s0, p0, w0 - e0); }
            if (live1) { mxfp4::add_block(s1, p1, w1 - e1); }
        } else {
            if (live0) { s0 += static_cast<std::int64_t>(p0) * (std::int64_t{1} << (w0 - e0)); }
            if (live1) { s1 += static_cast<std::int64_t>(p1) * (std::int64_t{1} << (w1 - e1)); }
        }
    }
}

struct Mxfp4Args {
    MoeDispatch dispatch;
    MoeExpertSource source;
    int top_k;
    const std::uint8_t* const* job_records;
    const std::int32_t* cpu_flags;
    int job_base;
    const std::uint8_t* x_rows; // [T][kXRowBytes]: A16Act blocks
    const std::int32_t* x_emax; // [T]
    std::uint16_t* h_rows;      // [entries][kHRowElements]: BF16 h
    std::uint32_t* job_counts;  // [max_jobs]: h elements stored
    bf16* outputs;              // [entries][hidden]
    PassPhase phase;
    int job_wait;               // 1: down CTAs wait for their job's h count; 0: the PDL wait
    // The integer tiles (mxfp4_a16_mma.cuh). Not 0: only jobs of at most `most` entries, whose h rows and exponents lie `most` a job.
    int most = 0;
};
__device__ __forceinline__ int mxfp4_h_row(int most, int job, int first, int column) { return most ? job * most + column : first + column; }

// A job as a pass reads it: its record (null: another pass's or the CPU's), its entries and, in calls of at most kJobLineColumns
// columns, the column of each.
struct Mxfp4Job {
    const std::uint8_t* record = nullptr;
    int job = 0, first = 0, count = 0;
    std::uint32_t columns = 0;
    __device__ __forceinline__ int column(int entry) const { return static_cast<int>(columns >> (4 * min(entry, count - 1)) & 15U); }
};

// The jobs of a pass, numbered from 0: with job lines the resident ones or the others alone, else those from job_base on.
__device__ __forceinline__ int mxfp4_pass_jobs(const Mxfp4Args& a, int jobs) {
    if (a.dispatch.job_lines == nullptr) { return min(jobs, *a.dispatch.job_count - a.job_base); }
    const uint2 head = *reinterpret_cast<const uint2*>(a.dispatch.job_lines);
    const int all = static_cast<int>(head.x), home = static_cast<int>(head.y);
    return a.phase == PassPhase::Resident ? home : a.phase == PassPhase::Staged ? all - home : min(jobs, all - a.job_base);
}

// The line of a pass's job i. The load leaves here, whatever reads it: a caller asks for a line a tile before it needs it.
__device__ __forceinline__ uint4 mxfp4_job_line(const Mxfp4Args& a, int jobs, int i) {
    const auto* lines = reinterpret_cast<const uint4*>(a.dispatch.job_lines);
    const uint4* line = a.phase == PassPhase::Resident ? lines + 1 + jobs + i
                        : a.phase == PassPhase::Staged ? lines + 2 * jobs - i
                                                       : lines + 1 + a.job_base + i;
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(line));
    return v;
}

__device__ __forceinline__ Mxfp4Job mxfp4_lined_job(const Mxfp4Args& a, const uint4& line) {
    const int frame = static_cast<int>(line.x);
    Mxfp4Job out;
    out.job     = static_cast<int>(line.w >> 16);
    out.first   = static_cast<int>(line.y & 0xFFFFU);
    out.count   = static_cast<int>(line.y >> 16);
    out.columns = line.z;
    if (frame >= 0) { // the CPU's plan names absent experts only
        out.record = a.source.frame_base + static_cast<std::uint64_t>(frame) * frame_pitch(a.source);
    } else if (a.cpu_flags == nullptr || a.cpu_flags[out.job] == 0) {
        out.record = a.job_records[out.job];
    }
    return out;
}

// The same from the tables. Columns: the entries' columns too.
template <bool Columns>
__device__ __forceinline__ Mxfp4Job mxfp4_listed_job(const Mxfp4Args& a, int i) {
    Mxfp4Job out;
    out.job = a.job_base + i;
    if (a.cpu_flags != nullptr && a.cpu_flags[out.job] != 0) { return out; }
    const MoeDispatch& dispatch = a.dispatch;
    const int expert            = dispatch.jobs[out.job];
    out.record                  = pass_record(a.phase, a.source, expert, a.job_records, out.job);
    out.first                   = dispatch.offsets[expert];
    out.count                   = dispatch.offsets[expert + 1] - out.first;
    if constexpr (Columns) {
        for (int k = 0; k < min(out.count, kJobLineColumns); ++k) {
            out.columns |= static_cast<std::uint32_t>(moe::wide::entry_column(dispatch.entries[out.first + k], a.top_k, dispatch.shared_first)) << (4 * k);
        }
    }
    return out;
}

// Every token's x blocks and exponent (CTA t < columns), and the jobs' h counts cleared (CTA `columns`).
__global__ void __launch_bounds__(kThreads)
    mxfp4_prepare_kernel(const bf16* __restrict__ x, int columns, A16Act* __restrict__ acts,
                         std::int32_t* __restrict__ emax, std::uint32_t* __restrict__ job_counts, int max_jobs) {
    __shared__ unsigned key[kWarps][1];
    const int t = static_cast<int>(blockIdx.x);
    if (t == columns) {
        for (int j = static_cast<int>(threadIdx.x); j < max_jobs; j += kThreads) { job_counts[j] = 0U; }
        return;
    }
    const auto base = [&](int) { return reinterpret_cast<const std::uint16_t*>(x) + static_cast<std::size_t>(t) * Mxfp4Geometry::kHidden; };
    encode_a16_columns<1>(base, 1, Mxfp4Geometry::kHidden,
                          reinterpret_cast<A16Act*>(reinterpret_cast<std::uint8_t*>(acts) + static_cast<std::size_t>(t) * Mxfp4Geometry::kXRowBytes),
                          emax + t, key);
}

struct Mxfp4UpShared {
    A16Act acts[Mxfp4Geometry::kHidden / 16];
};

// One CTA per (kMxfp4UpGroups up row groups, job): warp w takes row group kMxfp4UpGroups blockIdx.x + w whole.
template <bool Notify, bool kLora>
__global__ void __launch_bounds__(kThreads) mxfp4_up_kernel(Mxfp4Args a) {
    __shared__ Mxfp4UpShared sm;
    // The down pass (a programmatic dependent in captured graphs) may launch and load its weights now: it reads h only
    // after its job's count is complete. The trigger stays first on every path (narrow_rows_a16.cuh's reason).
    if constexpr (Notify) { pdl::trigger_dependents(); }
    const MoeDispatch& dispatch = a.dispatch;
    const int job = a.job_base + static_cast<int>(blockIdx.y);
    if (job >= *dispatch.job_count || (a.cpu_flags != nullptr && a.cpu_flags[job] != 0)) { return; }
    const int expert           = dispatch.jobs[job];
    const std::uint8_t* record = pass_record(a.phase, a.source, expert, a.job_records, job);
    if (record == nullptr) { return; }
    const int first = dispatch.offsets[expert], count = dispatch.offsets[expert + 1] - first;
    const int lane = static_cast<int>(threadIdx.x) % 32, warp = static_cast<int>(threadIdx.x) / 32;
    const int s = lane >> 3, i = lane & 7;
    const int g = kMxfp4UpGroups * static_cast<int>(blockIdx.x) + warp;
    const std::uint8_t* units = record + static_cast<std::size_t>(g) * Mxfp4Geometry::kUpBlocks * Mxfp4Geometry::kUnitBytes;
    Mxfp4Unit u[kMxfp4UpUnits];
    int block[kMxfp4UpUnits];
    Mxfp4Span span0, span1;
#pragma unroll
    for (int t = 0; t < kMxfp4UpUnits; ++t) {
        block[t] = s + 4 * t;
        u[t]     = mxfp4_load_unit(units + static_cast<std::size_t>(block[t]) * Mxfp4Geometry::kUnitBytes, i);
        span0.add(static_cast<int>(u[t].scales & 0xFFU), mxfp4_live(u[t], 0));
        span1.add(static_cast<int>((u[t].scales >> 8) & 0xFFU), mxfp4_live(u[t], 1));
    }
    span0.merge_lanes();
    span1.merge_lanes();
    const int e0 = span0.reference(), e1 = span1.reference();
    const bool wide = __any_sync(0xFFFFFFFFU, span0.wide() || span1.wide());
    const std::uint16_t* relu2 = a.source.ggml.relu2;
    for (int c = 0; c < count; ++c) {
        if (c > 0) { __syncthreads(); } // every warp has read the previous column's acts
        const int token = moe::wide::entry_column(dispatch.entries[first + c], a.top_k, dispatch.shared_first);
        stage_async(a.x_rows + static_cast<std::size_t>(token) * Mxfp4Geometry::kXRowBytes,
                    reinterpret_cast<std::uint8_t*>(sm.acts), static_cast<int>(sizeof(sm.acts)));
        stage_wait();
        __syncthreads();
        exact::I128 r0, r1;
        if (wide) {
            mxfp4_lane_sums<kMxfp4UpUnits, true>(u, block, sm.acts, e0, e1, r0, r1);
            r0 = mxfp4_lane_sum(r0);
            r1 = mxfp4_lane_sum(r1);
        } else {
            std::int64_t s0, s1;
            mxfp4_lane_sums<kMxfp4UpUnits, false>(u, block, sm.acts, e0, e1, s0, s1);
            r0 = mxfp4_i128(mxfp4_lane_sum(s0));
            r1 = mxfp4_i128(mxfp4_lane_sum(s1));
        }
        if (s == 0) {
            const int emax   = a.x_emax[token];
            std::uint16_t* h = a.h_rows + static_cast<std::size_t>(first + c) * Mxfp4Geometry::kHRowElements + 16 * g;
            const int entry = kLora ? dispatch.entries[first + c] : 0;
            h[i]     = expert_lora::table_activation<kLora>(a.source.lora, entry, 16 * g + i, mxfp4::output_bf16(r0, e0, emax), relu2);
            h[8 + i] = expert_lora::table_activation<kLora>(a.source.lora, entry, 16 * g + 8 + i, mxfp4::output_bf16(r1, e1, emax), relu2);
            if constexpr (Notify) {
                asm volatile("red.release.gpu.global.add.u32 [%0], 2;" ::"l"(a.job_counts + job) : "memory");
            }
        }
    }
}

// Plain words (a __shared__ variable takes no initializers): a warp's span of each row and its partial sums.
struct Mxfp4SpanWords {
    int lo, hi, live_lo, live_hi;
};

__device__ __forceinline__ Mxfp4SpanWords mxfp4_words(const Mxfp4Span& s) { return {s.lo, s.hi, s.live_lo, s.live_hi}; }

__device__ __forceinline__ Mxfp4Span mxfp4_span(const Mxfp4SpanWords& w) {
    Mxfp4Span s;
    s.lo      = w.lo;
    s.hi      = w.hi;
    s.live_lo = w.live_lo;
    s.live_hi = w.live_hi;
    return s;
}

struct Mxfp4DownShared {
    A16Act acts[Mxfp4Geometry::kIntermediate / 16];
    Mxfp4SpanWords span[kWarps][16];
    std::int64_t partial[kWarps][16];
    std::uint64_t wide_lo[kWarps][16];
    std::int64_t wide_hi[kWarps][16];
    int emax;
    unsigned key[kWarps][1];
    int ready;
    int wide;
};

// The row's span over the row group's warps.
__device__ __forceinline__ Mxfp4Span mxfp4_row_span(const Mxfp4DownShared& sm, int row) {
    Mxfp4Span span;
#pragma unroll
    for (int v = 0; v < kWarps; ++v) { span.merge(mxfp4_span(sm.span[v][row])); }
    return span;
}

// One CTA per (down row group, job). A programmatic dependent of the up pass: the dispatch, the job records, the frames
// and the weights are read before the wait, h only after it.
__global__ void __launch_bounds__(kThreads) mxfp4_down_kernel(Mxfp4Args a) {
    __shared__ Mxfp4DownShared sm;
    const MoeDispatch& dispatch = a.dispatch;
    const int job  = a.job_base + static_cast<int>(blockIdx.y);
    const int g    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x) % 32, warp = static_cast<int>(threadIdx.x) / 32;
    const int s = lane >> 3, i = lane & 7;
    int expert = 0, first = 0, count = 0;
    const std::uint8_t* record = nullptr;
    if (job < *dispatch.job_count && (a.cpu_flags == nullptr || a.cpu_flags[job] == 0)) {
        expert = dispatch.jobs[job];
        record = pass_record(a.phase, a.source, expert, a.job_records, job);
    }
    if (record != nullptr) {
        first = dispatch.offsets[expert];
        count = dispatch.offsets[expert + 1] - first;
    }
    Mxfp4Unit u[kMxfp4DownLane];
    int block[kMxfp4DownLane];
    if (record != nullptr) {
        const std::uint8_t* units = record + Mxfp4Geometry::kUpBytes +
                                    static_cast<std::size_t>(g) * Mxfp4Geometry::kDownBlocks * Mxfp4Geometry::kUnitBytes;
        Mxfp4Span span0, span1;
#pragma unroll
        for (int t = 0; t < kMxfp4DownLane; ++t) {
            block[t] = kMxfp4DownUnits * warp + s + 4 * t;
            u[t]     = mxfp4_load_unit(units + static_cast<std::size_t>(block[t]) * Mxfp4Geometry::kUnitBytes, i);
            span0.add(static_cast<int>(u[t].scales & 0xFFU), mxfp4_live(u[t], 0));
            span1.add(static_cast<int>((u[t].scales >> 8) & 0xFFU), mxfp4_live(u[t], 1));
        }
        span0.merge_lanes();
        span1.merge_lanes();
        if (s == 0) {
            sm.span[warp][i]     = mxfp4_words(span0);
            sm.span[warp][8 + i] = mxfp4_words(span1);
        }
    }
    if (a.job_wait != 0) {
        // The up grid is a serialized launch, so every earlier kernel has finished, and this grid launched only once
        // every up CTA had started (each triggers at entry): the job's CTAs are running.
        if (record == nullptr) { return; }
        if (threadIdx.x == 0) {
            sm.ready = rows_wait_job(a.source, a.job_counts + job,
                                     static_cast<std::uint32_t>(Mxfp4Geometry::kIntermediate) * static_cast<std::uint32_t>(count))
                           ? 1
                           : 0;
        }
        __syncthreads();
        if (sm.ready == 0) { return; } // the wait's bound passed: the call's error word fails the round
    } else {
        pdl::wait_for_dependencies();
        if (record == nullptr) { return; }
        __syncthreads();
    }
    // Every row's reference over the row group's warps, and whether the CTA sums in int128.
    const int e0 = mxfp4_row_span(sm, i).reference(), e1 = mxfp4_row_span(sm, 8 + i).reference();
    if (threadIdx.x == 0) {
        int any = 0;
        for (int r = 0; r < 16; ++r) { any |= mxfp4_row_span(sm, r).wide() ? 1 : 0; }
        sm.wide = any;
    }
    __syncthreads();
    const bool wide = sm.wide != 0;
    auto* out = reinterpret_cast<std::uint16_t*>(a.outputs);
    for (int c = 0; c < count; ++c) {
        if (c > 0) { __syncthreads(); } // every warp has read the previous column's acts and partials
        const std::uint16_t* h = a.h_rows + static_cast<std::size_t>(first + c) * Mxfp4Geometry::kHRowElements;
        // Written by the up grid: read through L2.
        encode_a16_columns<1, true>([&](int) { return h; }, 1, Mxfp4Geometry::kIntermediate, sm.acts, &sm.emax, sm.key);
        if (wide) {
            exact::I128 r0, r1;
            mxfp4_lane_sums<kMxfp4DownLane, true>(u, block, sm.acts, e0, e1, r0, r1);
            r0 = mxfp4_lane_sum(r0);
            r1 = mxfp4_lane_sum(r1);
            if (s == 0) {
                sm.wide_lo[warp][i]     = r0.lo;
                sm.wide_hi[warp][i]     = r0.hi;
                sm.wide_lo[warp][8 + i] = r1.lo;
                sm.wide_hi[warp][8 + i] = r1.hi;
            }
        } else {
            std::int64_t s0, s1;
            mxfp4_lane_sums<kMxfp4DownLane, false>(u, block, sm.acts, e0, e1, s0, s1);
            s0 = mxfp4_lane_sum(s0);
            s1 = mxfp4_lane_sum(s1);
            if (s == 0) {
                sm.partial[warp][i]     = s0;
                sm.partial[warp][8 + i] = s1;
            }
        }
        __syncthreads();
        if (threadIdx.x < 16) {
            const int row = static_cast<int>(threadIdx.x);
            exact::I128 total;
            if (wide) {
#pragma unroll
                for (int v = 0; v < kWarps; ++v) {
                    exact::I128 p;
                    p.lo = sm.wide_lo[v][row];
                    p.hi = sm.wide_hi[v][row];
                    exact::add(total, p);
                }
            } else {
                std::int64_t sum = 0;
#pragma unroll
                for (int v = 0; v < kWarps; ++v) { sum += sm.partial[v][row]; }
                total = mxfp4_i128(sum);
            }
            out[static_cast<std::size_t>(dispatch.entries[first + c]) * Mxfp4Geometry::kHidden + 16 * g + row] =
                mxfp4::output_bf16(total, mxfp4_row_span(sm, row).reference(), sm.emax);
        }
    }
}

// MoeGgmlBank::mxfp8_inputs: the h of a pass's jobs rounded to MXFP8's values, between its up and its down matrix. CTA (b, j): groups
// 16 b .. 16 b + 15 of every entry of job j.
__global__ void __launch_bounds__(kThreads) mxfp4_round_h_kernel(Mxfp4Args a) {
    const int job = a.job_base + static_cast<int>(blockIdx.y);
    if (job >= *a.dispatch.job_count) { return; }
    const Mxfp4Job mine = mxfp4_listed_job<false>(a, static_cast<int>(blockIdx.y));
    if (mine.record == nullptr) { return; }
    for (int c = 0; c < mine.count; ++c) {
        auto* h = reinterpret_cast<uint2*>(a.h_rows + static_cast<std::size_t>(mine.first + c) * Mxfp4Geometry::kHRowElements) +
                  static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
        *h = mxfp8_group::rounded(*h);
    }
}

#include "ops/offloaded_sparse_moe/cuda/narrow_mxfp4_tall.cuh"
#include "ops/offloaded_sparse_moe/cuda/narrow_mxfp4_stream.cuh"

// Encodes the call's x blocks and clears its jobs' h counts (once per call, before its passes).
void launch_prepare_mxfp4(const Tensor& x, int max_jobs, const moe::wide::ExpertsWorkspace& layout, cudaStream_t stream) {
    const int columns = static_cast<int>(x.ne[1]);
    mxfp4_prepare_kernel<<<static_cast<unsigned>(columns + 1), kThreads, 0, stream>>>(
        static_cast<const bf16*>(x.data), columns, reinterpret_cast<A16Act*>(layout.x_limbs), layout.x_emax,
        layout.job_ctas, max_jobs);
    check_launch("MXFP4 prepare");
}

// MXFP8 and MXFP4 inputs use a separate grouped product on the same record.
#include "ops/offloaded_sparse_moe/cuda/mxfp4_mx.cuh"
#include "ops/offloaded_sparse_moe/cuda/mxfp4_a16_mma.cuh"

void launch_encode_mxfp4(const Tensor& x, std::uint8_t* codes, cudaStream_t stream) {
    nano_mx::prepare4(x, codes, stream);
}

// One pass: an up CTA per kMxfp4UpGroups row groups and a down CTA per row group of each job, or per 64 rows of a record in
// the tall form (MoeGgmlBank::tall_down).
void launch_pass_mxfp4(const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                       const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                       const moe::wide::ExpertsWorkspace& layout, bf16* outputs, cudaStream_t stream, PassPhase phase,
                       PassPart part, int columns) {
    const bool a4 = source.activation == moe::ExpertActivation::kA4, tall = source.ggml.tall_down;
    if (a4 || source.wide_a16 == moe::WideA16::kA8) {
        if (tall) { throw std::invalid_argument("MXFP4 experts on 4- and 8-bit activations read their records as stored"); }
        const auto bytes = static_cast<std::size_t>(columns) * (nano_mx::kX / (a4 ? 2 : 1));
        const nano_mx::Arguments p{dispatch, source, job_records, flags, layout.x_limbs, layout.x_limbs + bytes,
                                    layout.h_rows, outputs, base, top_k, phase};
        if (a4) { nano_mx::launch<true>(p, jobs, columns, stream, part); }
        else { nano_mx::launch<false>(p, jobs, columns, stream, part); }
        return;
    }
    Mxfp4Args args{dispatch, source, top_k, job_records, flags, base, layout.x_limbs, layout.x_emax,
                   reinterpret_cast<std::uint16_t*>(layout.h_rows), layout.job_ctas, outputs, phase};
    if (source.wide_a16 == moe::WideA16::kBf16Wide) { // the jobs that launch_pass_mxfp4_b16 leaves
        require(columns >= 128 && part == PassPart::Both, "experts: the mixed prompt route takes calls of at least 128 columns");
        args.h_rows = reinterpret_cast<std::uint16_t*>(layout.narrow_h);
        args.most   = moe::kMixedExactColumns;
        nano_integer::launch(args, layout.h_emax, jobs, columns, tall, stream);
        return;
    }
    // The exact 16x8 tiles amortize their activation encoding
    // at 128 columns (§9.8). Split passes keep BF16 h until down.
    if (columns >= 128 && part == PassPart::Both) {
        nano_integer::launch(args, layout.h_emax, jobs, columns, tall, stream);
        return;
    }
    // At 16 columns and up the counter traffic costs more than
    // overlapping the two grids saves (§9.8). A split down pass
    // already follows its up pass through a stream event.
    const bool rounded = source.ggml.mxfp8_inputs; // a kernel of its own between the two grids
    args.job_wait      = part != PassPart::Down && columns < 16 && !rounded;
    if (part != PassPart::Down && columns <= nano_stream::kColumns) {
        nano_stream::launch(args, jobs, columns, stream);
    } else if (part != PassPart::Down) {
        with_expert_lora(source, [&]<bool kLora>() {
            const auto up = args.job_wait ? mxfp4_up_kernel<true, kLora> : mxfp4_up_kernel<false, kLora>;
            CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized,
                                        {dim3(Mxfp4Geometry::kUpRowGroups / kMxfp4UpGroups, jobs), dim3(kThreads), 0, stream},
                                        up, args));
        });
        check_launch("MXFP4 up");
    }
    if (part == PassPart::GateUp) { return; }
    if (rounded) {
        static_assert(Mxfp4Geometry::kIntermediate % (4 * kThreads) == 0);
        mxfp4_round_h_kernel<<<dim3(Mxfp4Geometry::kIntermediate / (4 * kThreads), jobs), kThreads, 0, stream>>>(args);
        check_launch("MXFP4 h rounding");
    }
    const auto down = tall ? mxfp4_tall_down_kernel : mxfp4_down_kernel;
    CUDA_CHECK(pdl::launch_with(args.job_wait ? pdl::Dependency::Programmatic : pdl::Dependency::Serialized,
                                {dim3(tall ? kTallCtas : Mxfp4Geometry::kDownRowGroups, jobs), dim3(kThreads), 0, stream},
                                down, args));
    check_launch("MXFP4 down");
}
