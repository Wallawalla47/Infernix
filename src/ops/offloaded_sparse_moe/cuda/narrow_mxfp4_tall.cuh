// The down pass over records whose down matrices are in the load's tall form (mxfp4_tall.h): the lines of a job's live
// hidden units are all it reads of them. Included by narrow_mxfp4.cuh after the stored form's kernels, whose arguments, h
// rows, per-job counts and exact sums it shares, so the outputs are the same bits.
//
// - One CTA takes 64 output rows of a job: a 32-byte sector of every element's line. While the up pass runs it reads its
//   rows' scale words for their references (raise_down_matrix left no block of zero codes outside a row's span). With job
//   lines the grid's job y is the pass's y-th own one (mxfp4_pass_jobs).
// - Once the job's h is complete it takes the job's columns kTallBatch at a time. Thread b < 128 reads block b's 32 values
//   of each and lists the units that are not zero in one of them, four to an entry: the block, the elements and their X
//   as three words of byte limbs a column (canon::a16_value under the column's exponent). A block's last entry repeats an
//   element with X = 0.
// - Eight lanes take a listed quad: lane w8 = 4 (i / 4) + a loads its word of the four elements' lines, whose bytes are
//   rows 16 a + i for four i, transposes the four words into the rows' quads of codes and takes three dp4a chains a row
//   and column. A quad's product, below 2^27, times 2^(e_b - e_ref) goes into the row's int64 sum; a CTA with a row
//   whose words span more than 26 binades sums in int128, a column at a time.

constexpr int kTallRows   = moe::tall::kRows / 2;               // a CTA's output rows
constexpr int kTallCtas   = Mxfp4Geometry::kHidden / kTallRows; // CTAs a job
constexpr int kTallBatch  = 2;                                  // columns that share a list of live units
constexpr int kTallWindow = 384;                                // listed quads in shared memory at a time
constexpr int kTallGroups = kThreads / 8;                       // lane groups, a quad each
constexpr int kTallHeld   = 4;                                  // quads a group holds in registers
constexpr int kTallListWarps = Mxfp4Geometry::kDownBlocks / 32; // the warps that list the blocks' units
static_assert(kTallCtas * kTallRows == Mxfp4Geometry::kHidden && Mxfp4Geometry::kDownBlocks <= 128 &&
              Mxfp4Geometry::kDownBlocks % 32 == 0 && Mxfp4Geometry::kDownBlocks <= kThreads);

struct Mxfp4TallShared {
    std::uint32_t quad[kTallWindow];                     // block | element j << (7 + 5 j), j = 0..3
    std::uint32_t limbs[kTallBatch][3][kTallWindow];     // the elements' low, middle and high byte limbs
    std::int64_t partial[kTallBatch][kWarps][kTallRows]; // int128 sums: low words, then high ones
    std::uint32_t least[kWarps][kTallRows / 4];          // extremes of the scale words of rows 4 w .. 4 w + 3
    std::uint32_t most[kWarps][kTallRows / 4];
    unsigned key[kWarps][kTallBatch];
    int listed[kWarps]; // quads of a warp's blocks
    int ready;
};

// The smallest scale words of rows 4 w .. 4 w + 3 over every block.
__device__ __forceinline__ std::uint32_t tall_least(const Mxfp4TallShared& sm, int w) {
    std::uint32_t v = sm.least[0][w];
#pragma unroll
    for (int warp = 1; warp < kWarps; ++warp) { v = __vminu4(v, sm.least[warp][w]); }
    return v;
}

// Whether one of the rows 4 w .. 4 w + 3 spans more binades than int64 sums take.
__device__ __forceinline__ bool tall_wide(const Mxfp4TallShared& sm, int w, std::uint32_t least) {
    std::uint32_t most = sm.most[0][w];
#pragma unroll
    for (int warp = 1; warp < kWarps; ++warp) { most = __vmaxu4(most, sm.most[warp][w]); }
    bool wide = false;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        wide = wide || static_cast<int>((most >> (8 * j)) & 0xFFU) - static_cast<int>((least >> (8 * j)) & 0xFFU) > kMxfp4Int64Spread;
    }
    return wide;
}

// Block t's 32 BF16 values of a column, two a word, and their largest magnitude; the live elements join `live`.
__device__ __forceinline__ void tall_values(const std::uint16_t* column, int t, std::uint32_t (&w)[16], unsigned& key, unsigned& live) {
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const uint4 four = __ldcg(reinterpret_cast<const uint4*>(column + 32 * t) + v); // written by the up grid: through L2
        w[4 * v]     = four.x;
        w[4 * v + 1] = four.y;
        w[4 * v + 2] = four.z;
        w[4 * v + 3] = four.w;
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const unsigned low = w[j] & 0x7FFFU, high = (w[j] >> 16) & 0x7FFFU;
        key = max(key, max(low, high));
        live |= ((low != 0U ? 1U : 0U) | (high != 0U ? 2U : 0U)) << (2 * j);
    }
}

// Value e of a block held in 16 registers, by selects: a dynamic index would put them on the stack.
__device__ __forceinline__ std::uint16_t tall_pick(const std::uint32_t (&w)[16], int e) {
    std::uint32_t s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { s[j] = (e & 16) != 0 ? w[j + 8] : w[j]; }
#pragma unroll
    for (int j = 0; j < 4; ++j) { s[j] = (e & 8) != 0 ? s[j + 4] : s[j]; }
#pragma unroll
    for (int j = 0; j < 2; ++j) { s[j] = (e & 4) != 0 ? s[j + 2] : s[j]; }
    const std::uint32_t word = (e & 2) != 0 ? s[1] : s[0];
    return static_cast<std::uint16_t>((e & 1) != 0 ? word >> 16 : word & 0xFFFFU);
}

// The four elements' words (byte i of w[j]: element j's codes of rows i and i + 8) as rows' quads (byte j of row[i]).
__device__ __forceinline__ void tall_quads(const std::uint32_t (&w)[4], std::uint32_t (&row)[4]) {
    const std::uint32_t a01 = __byte_perm(w[0], w[1], 0x5140U), b01 = __byte_perm(w[0], w[1], 0x7362U);
    const std::uint32_t a23 = __byte_perm(w[2], w[3], 0x5140U), b23 = __byte_perm(w[2], w[3], 0x7362U);
    row[0] = __byte_perm(a01, a23, 0x5410U);
    row[1] = __byte_perm(a01, a23, 0x7632U);
    row[2] = __byte_perm(b01, b23, 0x5410U);
    row[3] = __byte_perm(b01, b23, 0x7632U);
}

// Adds the listed quads [0, total) of the current window that fall to this lane: sums[c][h][i] is row i + 8 h of its four
// i against column c of the batch.
template <int Columns, class Sum>
__device__ __forceinline__ void tall_accumulate(const Mxfp4TallShared& sm, const std::uint8_t* band, int half, int total,
                                                const std::uint32_t (&refs)[2], Sum (&sums)[Columns][2][4]) {
    const int w8 = static_cast<int>(threadIdx.x) & 7, group = static_cast<int>(threadIdx.x) >> 3;
    for (int base = group; base < total; base += kTallHeld * kTallGroups) {
        std::uint32_t words[kTallHeld][4] = {}, scales[kTallHeld][2] = {};
#pragma unroll
        for (int r = 0; r < kTallHeld; ++r) {
            const int q = base + r * kTallGroups;
            if (q < total) {
                const std::uint32_t item = sm.quad[q];
                const std::uint8_t* unit = band + static_cast<std::size_t>(item & 127U) * moe::tall::kUnitBytes;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const std::uint32_t element = (item >> (7 + 5 * j)) & 31U;
                    words[r][j] = __ldg(reinterpret_cast<const unsigned*>(unit + moe::tall::kLineBytes * element + kTallRows / 2 * half + 4 * w8));
                }
                const std::uint8_t* rows = unit + moe::tall::kScales + kTallRows * half + 16 * (w8 & 3) + 4 * (w8 >> 2);
                scales[r][0] = __ldg(reinterpret_cast<const unsigned*>(rows));
                scales[r][1] = __ldg(reinterpret_cast<const unsigned*>(rows + 8));
            }
        }
#pragma unroll
        for (int r = 0; r < kTallHeld; ++r) {
            const int q = base + r * kTallGroups;
            if (q < total) {
                std::uint32_t row[4], lo[Columns], mid[Columns];
                int hi[Columns];
                tall_quads(words[r], row);
#pragma unroll
                for (int c = 0; c < Columns; ++c) {
                    lo[c]  = sm.limbs[c][0][q];
                    mid[c] = sm.limbs[c][1][q];
                    hi[c]  = static_cast<int>(sm.limbs[c][2][q]);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int code  = static_cast<int>(canon::e2m1_x2_quad((row[i] >> (4 * h)) & 0x0F0F0F0FU));
                        const int shift = static_cast<int>((scales[r][h] >> (8 * i)) & 0xFFU) - static_cast<int>((refs[h] >> (8 * i)) & 0xFFU);
#pragma unroll
                        for (int c = 0; c < Columns; ++c) {
                            // Wrapping assembly: the quad's true product fits int32.
                            const int p = static_cast<int>(static_cast<unsigned>(dp4a_su(code, lo[c], 0)) +
                                                           (static_cast<unsigned>(dp4a_su(code, mid[c], 0)) << 8) +
                                                           (static_cast<unsigned>(__dp4a(code, hi[c], 0)) << 16));
                            if constexpr (std::is_same_v<Sum, exact::I128>) {
                                mxfp4::add_block(sums[c][h][i], p, shift);
                            } else {
                                sums[c][h][i] += static_cast<std::int64_t>(p) * static_cast<std::int64_t>(1 << shift);
                            }
                        }
                    }
                }
            }
        }
    }
}

// One batch of `columns` columns (entries first .. of the job): lists their live units, sums and writes their outputs.
// Columns = 1 with int128 sums for a CTA with a wide row, else kTallBatch with int64 ones.
template <int Columns, class Sum>
__device__ __forceinline__ void tall_batch(const Mxfp4Args& a, Mxfp4TallShared& sm, const std::uint8_t* band, int part, int first,
                                           int columns, const std::uint32_t (&refs)[2], int row_word) {
    constexpr bool kWide = std::is_same_v<Sum, exact::I128>;
    static_assert(Columns <= kTallBatch && (!kWide || (Columns == 1 && kTallBatch >= 2)));
    const int t = static_cast<int>(threadIdx.x), lane = t % 32, warp = t / 32;
    const auto column = [&](int c) { return a.h_rows + static_cast<std::size_t>(first + c) * Mxfp4Geometry::kHRowElements; };
    // Where the outputs go, asked for now: at the end nothing else would be left to do while it comes.
    int to[Columns] = {};
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
        if (c < columns) { asm volatile("ld.global.s32 %0, [%1];" : "=r"(to[c]) : "l"(a.dispatch.entries + first + c)); }
    }
    std::uint32_t h[Columns][16] = {};
    unsigned key[Columns] = {}, live = 0U;
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
        if (c < columns && t < Mxfp4Geometry::kDownBlocks) { tall_values(column(c), t, h[c], key[c], live); }
    }
    // Where the block's quads go in the list, and the columns' exponents.
    const int quads = (__popc(live) + 3) / 4;
    int through     = quads;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int v = __shfl_up_sync(0xFFFFFFFFU, through, offset);
        if (lane >= offset) { through += v; }
    }
    if (lane == 31) { sm.listed[warp] = through; }
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
        key[c] = __reduce_max_sync(0xFFFFFFFFU, key[c]);
        if (lane == 0) { sm.key[warp][c] = key[c]; }
    }
    __syncthreads();
    int begin = through - quads, total = 0, emax[Columns];
#pragma unroll
    for (int v = 0; v < kTallListWarps; ++v) {
        if (v < warp) { begin += sm.listed[v]; }
        total += sm.listed[v];
    }
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
        unsigned k = 0U;
#pragma unroll
        for (int v = 0; v < kTallListWarps; ++v) { k = max(k, sm.key[v][c]); }
        emax[c] = k >= 0x7F80U ? canon::kA16NonFinite : max(static_cast<int>(k >> 7), 1);
    }
    Sum sums[Columns][2][4]{};
    for (int window = 0; window < total; window += kTallWindow) {
        if (window > 0) {
            __syncthreads(); // every thread has read the previous window
#pragma unroll
            for (int c = 0; c < Columns; ++c) { // read again: held over the sums they would cost their registers
                if (c < columns && t < Mxfp4Geometry::kDownBlocks) { tall_values(column(c), t, h[c], key[c], live); }
            }
        }
        if (t < Mxfp4Geometry::kDownBlocks) {
            unsigned left = live;
            for (int place = begin - window; left != 0U; ++place) {
                std::uint32_t item = static_cast<std::uint32_t>(t), element = 0U;
                std::uint32_t lo[Columns] = {}, mid[Columns] = {}, hi[Columns] = {};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const bool more = left != 0U;
                    if (more) {
                        element = static_cast<std::uint32_t>(__ffs(static_cast<int>(left)) - 1);
                        left &= left - 1U;
                    }
                    item |= element << (7 + 5 * j);
#pragma unroll
                    for (int c = 0; c < Columns; ++c) {
                        if (more && emax[c] != canon::kA16NonFinite) {
                            const auto x = static_cast<std::uint32_t>(canon::a16_value(tall_pick(h[c], static_cast<int>(element)), emax[c]));
                            lo[c] |= (x & 0xFFU) << (8 * j);
                            mid[c] |= ((x >> 8) & 0xFFU) << (8 * j);
                            hi[c] |= ((x >> 16) & 0xFFU) << (8 * j);
                        }
                    }
                }
                if (place >= 0 && place < kTallWindow) {
                    sm.quad[place] = item;
#pragma unroll
                    for (int c = 0; c < Columns; ++c) {
                        sm.limbs[c][0][place] = lo[c];
                        sm.limbs[c][1][place] = mid[c];
                        sm.limbs[c][2][place] = hi[c];
                    }
                }
            }
        }
        __syncthreads();
        tall_accumulate<Columns>(sm, band, part & 1, min(total - window, kTallWindow), refs, sums);
    }
    // The lane groups' sums of a row, then the warps'.
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const Sum v   = mxfp4_lane_sum(sums[c][half][i]);
                const int row = 4 * row_word + 8 * half + i;
                if (lane < 8) {
                    if constexpr (kWide) {
                        sm.partial[0][warp][row] = static_cast<std::int64_t>(v.lo);
                        sm.partial[1][warp][row] = v.hi;
                    } else {
                        sm.partial[c][warp][row] = v;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (t < columns * kTallRows) {
        const int c = t / kTallRows, row = t % kTallRows;
        exact::I128 sum;
        if constexpr (kWide) {
#pragma unroll
            for (int v = 0; v < kWarps; ++v) {
                exact::I128 p;
                p.lo = static_cast<std::uint64_t>(sm.partial[0][v][row]);
                p.hi = sm.partial[1][v][row];
                exact::add(sum, p);
            }
        } else {
            std::int64_t s = 0;
#pragma unroll
            for (int v = 0; v < kWarps; ++v) { s += sm.partial[c][v][row]; }
            sum = mxfp4_i128(s);
        }
        int e = emax[0], entry = to[0];
#pragma unroll
        for (int k = 1; k < Columns; ++k) {
            e     = c == k ? emax[k] : e;
            entry = c == k ? to[k] : entry;
        }
        const int e_ref = static_cast<int>((tall_least(sm, row / 4) >> (8 * (row % 4))) & 0xFFU);
        reinterpret_cast<std::uint16_t*>(a.outputs)[static_cast<std::size_t>(entry) * Mxfp4Geometry::kHidden + kTallRows * part + row] =
            mxfp4::output_bf16(sum, e_ref, e);
    }
}

// One CTA per (64 down rows, job). A programmatic dependent of the up pass like mxfp4_down_kernel: the dispatch, the job
// records, the frames and the scale words are read before the wait, h and the lines it selects only after it.
__global__ void __launch_bounds__(kThreads, 2) mxfp4_tall_down_kernel(Mxfp4Args a) {
    __shared__ Mxfp4TallShared sm;
    const int i = static_cast<int>(blockIdx.y), jobs = static_cast<int>(gridDim.y), part = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x), lane = t % 32, warp = t / 32;
    const bool lined = a.dispatch.job_lines != nullptr;
    const uint4 line = lined ? mxfp4_job_line(a, jobs, i) : uint4{};
    Mxfp4Job own;
    if (i < mxfp4_pass_jobs(a, jobs)) { own = lined ? mxfp4_lined_job(a, line) : mxfp4_listed_job<false>(a, i); }
    const std::uint8_t* const record = own.record;
    const int first = own.first, count = own.count;
    const std::uint8_t* band = nullptr;
    if (record != nullptr) {
        band = record + Mxfp4Geometry::kUpBytes +
               static_cast<std::size_t>(part / 2) * Mxfp4Geometry::kDownBlocks * moe::tall::kUnitBytes;
        // The scale words of four rows over 8 of the 128 blocks a thread.
        constexpr int kSets = kThreads / 16;
        const int w         = t % 16;
        std::uint32_t least = 0xFFFFFFFFU, most = 0U;
#pragma unroll
        for (int k = 0; k < Mxfp4Geometry::kDownBlocks / kSets; ++k) {
            const std::uint8_t* unit = band + static_cast<std::size_t>(t / 16 + k * kSets) * moe::tall::kUnitBytes;
            const std::uint32_t v = __ldg(reinterpret_cast<const unsigned*>(unit + moe::tall::kScales + kTallRows * (part & 1) + 4 * w));
            least = __vminu4(least, v);
            most  = __vmaxu4(most, v);
        }
        least = __vminu4(least, __shfl_xor_sync(0xFFFFFFFFU, least, 16));
        most  = __vmaxu4(most, __shfl_xor_sync(0xFFFFFFFFU, most, 16));
        if (lane < 16) {
            sm.least[warp][w] = least;
            sm.most[warp][w]  = most;
        }
    }
    if (a.job_wait != 0) { // mxfp4_down_kernel's reasons
        if (record == nullptr) { return; }
        if (t == 0) {
            sm.ready = rows_wait_job(a.source, a.job_counts + own.job,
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
    // The lane's rows are 16 a + i and 16 a + i + 8 with a = w8 & 3 and the four i from 4 (w8 >> 2): two words of scales.
    const int w8 = lane & 7, row_word = 4 * (w8 & 3) + (w8 >> 2);
    const std::uint32_t refs[2] = {tall_least(sm, row_word), tall_least(sm, row_word + 2)};
    const int beyond = tall_wide(sm, row_word, refs[0]) || tall_wide(sm, row_word + 2, refs[1]) ? 1 : 0;
    const bool wide  = __syncthreads_or(beyond) != 0;
    const int batch  = wide ? 1 : kTallBatch;
    for (int c = 0; c < count; c += batch) {
        if (c > 0) { __syncthreads(); } // every thread has read the previous batch's list and partial sums
        if (wide) {
            tall_batch<1, exact::I128>(a, sm, band, part, first + c, 1, refs, row_word);
        } else if (count - c == 1) {
            tall_batch<1, std::int64_t>(a, sm, band, part, first + c, 1, refs, row_word);
        } else {
            tall_batch<kTallBatch, std::int64_t>(a, sm, band, part, first + c, min(batch, count - c), refs, row_word);
        }
    }
}
