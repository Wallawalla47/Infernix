// The narrow up pass of calls of at most eight columns as a stream of weights through integer tensor cores, included by
// narrow_mxfp4.cuh. mxfp4_up_kernel holds its units and their converted codes in 163 registers a thread, so an SM runs one
// of its CTAs at a time and the memory rests between a wave's loads and the next wave's: a layer's ten resident experts at
// one column took 40.7 us, 0.8 TB/s of records (the op test's --bench, 2026-12-19). Here two CTAs an SM keep copies in
// flight from their first row group to their last.
//
// - A work tile is eight row groups of a job, a consumer warp each. The producer warp copies the call's x blocks once, then
//   every tile's units in stages of two a row group (cp.async.bulk) through a ring of six.
// - A row group's unit of 32 elements is one m16n8k32 A fragment, its low nibbles rows i and its high ones rows i + 8,
//   against the job's eight columns, three products for the three byte limbs of X (nano_integer's fragments). A job of
//   fewer columns repeats its last one.
// - A lane's P_b add into int64 relative to the smallest scale word of a block that has added to its row, which falls as
//   the stream goes: the sums then shift up, exactly. A block of zero codes adds nothing and moves nothing. Where a row's
//   blocks span more than 26 binades the warp sums the row group again in int128 from the record.
// - A warp has 290 instructions a stage and one chain of them, so an SM with one CTA was bound by latency: with two the ten
//   experts take 26.9 us in place of 30.0, 39 at four columns 60.7 in place of 77.2 (2026-12-22).
// - Between its tiles a warp waits for no memory. A tile's job line is asked for one tile ahead, its columns' exponents
//   when it begins, and its outputs' last step, a table read, is stored once the next tile's first stage is through. Beside
//   other streams each such trip takes 2 to 3 us, more than the ring holds.
// - Over the resident experts of a call that latent_front planned it starts beside that kernel and waits, a thread a block,
//   for the word that says the job lines and the columns' blocks are there.
// - The outputs are mxfp4_up_kernel's bits: the same exact R, rounded once whatever its reference.
namespace nano_stream {

using G = Mxfp4Geometry;
constexpr int kColumns    = kJobLineColumns;               // the widest call: a job's columns are one MMA's eight
constexpr int kRowWarps   = 8;                             // row groups of a tile
constexpr int kStageUnits = 2;                             // units of each row group a stage
constexpr int kStages     = 6;
constexpr int kRunBytes   = kStageUnits * G::kUnitBytes;   // 544
constexpr int kGroupBytes = G::kUpBlocks * G::kUnitBytes;  // 6,528
constexpr int kTiles      = G::kUpRowGroups / kRowWarps;   // 32 a job
constexpr int kBlocksPerSm  = 2;
constexpr int kBlockThreads = (kRowWarps + 1) * 32;
// A row of x and four words more: a warp's lanes read the same place of up to eight rows at once, and rows a multiple of
// 128 bytes apart would lie in the same banks of shared memory.
constexpr int kXStride = G::kXRowBytes + 16;
static_assert(kColumns == 8 && G::kXRowBytes % 128 == 0);
static_assert(G::kUpRowGroups % kRowWarps == 0 && G::kUpBlocks % kStageUnits == 0 && kRunBytes % 16 == 0 && kRowWarps <= 32);

struct Shared {
    alignas(16) std::uint8_t units[kStages][kRowWarps][kRunBytes];
    alignas(16) std::uint64_t full[kStages];
    std::uint64_t empty[kStages];
    std::uint64_t inputs[1]; // the call's x is there
    std::uint32_t front[2];  // wait_front's word; padding
    // The call's x rows follow, [columns][kXStride].
};
static_assert(sizeof(Shared) % 16 == 0 && sizeof(Shared) + kColumns * kXStride <= 48 * 1024, "the default dynamic shared memory");

__device__ __forceinline__ void bulk_copy(void* to, const void* from, std::uint32_t bytes, std::uint64_t* barrier) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :
                 : "r"(smem_addr(to)), "l"(from), "r"(bytes), "r"(smem_addr(barrier))
                 : "memory");
}

// The exact products of the 32 elements of a unit (its codes at `words`, a lane's word 8 q + i of each half) against
// blocks b0 and b1 of the lane's column i: p[0], p[1] row i and p[2], p[3] row i + 8, columns 2 q and 2 q + 1.
__device__ __forceinline__ void products(const unsigned p0, const unsigned p1, const A16Act& b0, const A16Act& b1, int q, int (&p)[4]) {
    const unsigned a0 = canon::e2m1_x2_quad(p0 & 0x0F0F0F0FU), a1 = canon::e2m1_x2_quad((p0 >> 4) & 0x0F0F0F0FU);
    const unsigned a2 = canon::e2m1_x2_quad(p1 & 0x0F0F0F0FU), a3 = canon::e2m1_x2_quad((p1 >> 4) & 0x0F0F0F0FU);
    int lo[4], mid[4], hi[4];
    mma_s8u8_k32_zero(lo[0], lo[1], lo[2], lo[3], a0, a1, a2, a3, b0.lo[q], b1.lo[q]);
    mma_s8u8_k32_zero(mid[0], mid[1], mid[2], mid[3], a0, a1, a2, a3, b0.mid[q], b1.mid[q]);
    mma_s8s8_k32_zero(hi[0], hi[1], hi[2], hi[3], a0, a1, a2, a3, static_cast<unsigned>(b0.hi[q]), static_cast<unsigned>(b1.hi[q]));
#pragma unroll
    for (int j = 0; j < 4; ++j) { // wrapping: the block's true product fits int32
        p[j] = static_cast<int>(static_cast<unsigned>(lo[j]) + (static_cast<unsigned>(mid[j]) << 8) + (static_cast<unsigned>(hi[j]) << 16));
    }
}

// One row's sums against the lane's two columns, and the extremes of the scale words that have added to them.
struct RowSums {
    std::int64_t s[2] = {0, 0};
    int least = mxfp4::kNoLiveBlock, most = 0;

    __device__ __forceinline__ void add(int word, int p0, int p1) {
        if ((p0 | p1) == 0) { return; }
        if (word < least) {
            const int fall = min(least - word, 63); // from kNoLiveBlock the sums are still zero
#pragma unroll
            for (int j = 0; j < 2; ++j) { s[j] = static_cast<std::int64_t>(static_cast<std::uint64_t>(s[j]) << fall); }
            least = word;
        }
        most            = max(most, word);
        const int shift = min(word - least, 30); // past kMxfp4Int64Spread the sums are taken again
        s[0] += static_cast<std::int64_t>(p0) * static_cast<std::int64_t>(1 << shift);
        s[1] += static_cast<std::int64_t>(p1) * static_cast<std::int64_t>(1 << shift);
    }
};

// A lane's outputs of a tile, rows i and i + 8 of its two columns, whose table reads are under way.
struct Held {
    unsigned short value[2][2]; // [column][row]
    std::uint16_t* to = nullptr; // row i of the first column; the next entry's row follows it
    int columns       = 0;       // of the two, those the job has
    std::uint32_t* counter = nullptr; // the job's count of stored elements, and what a warp adds to it
    std::uint32_t stored   = 0;

    template <bool Notify>
    __device__ __forceinline__ void store(int lane) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (j < columns) {
                to[j * G::kHRowElements]     = value[j][0];
                to[j * G::kHRowElements + 8] = value[j][1];
            }
        }
        columns = 0;
        if constexpr (Notify) {
            if (counter != nullptr) {
                __syncwarp(); // orders the lanes' stores before lane 0's release
                if (lane == 0) { asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(counter), "r"(stored) : "memory"); }
                counter = nullptr;
            }
        }
    }
};

template <bool Notify, bool kLora>
__global__ void __launch_bounds__(kBlockThreads, kBlocksPerSm) up_kernel(Mxfp4Args a, int jobs, int columns, bool early) {
    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto& sm              = *reinterpret_cast<Shared*>(shared_bytes);
    unsigned char* inputs = shared_bytes + sizeof(Shared);
    const int block = static_cast<int>(blockIdx.x), grid = static_cast<int>(gridDim.x);
    if (early) {
        if (threadIdx.x == 0) { sm.front[0] = wait_front(a.dispatch, a.source, columns); }
        __syncthreads();
    } else {
        pdl::wait_for_dependencies();
    }
    // The down pass may launch and read its records' scale words now (mxfp4_up_kernel's reason).
    if constexpr (Notify) { pdl::trigger_dependents(); }
    // With job lines the first tile's leaves beside the pass's count, and every later one a tile before its use.
    const bool lined = a.dispatch.job_lines != nullptr;
    uint4 line       = lined ? mxfp4_job_line(a, jobs, block / kTiles) : uint4{};
    const int work   = (early ? static_cast<int>(sm.front[0] >> 16) : mxfp4_pass_jobs(a, jobs)) * kTiles;
    if (block >= work) { return; }
    const auto take = [&](int w) { // tile w's job; the next tile's line is asked for
        const Mxfp4Job job = lined ? mxfp4_lined_job(a, line) : mxfp4_listed_job<true>(a, w / kTiles);
        if (lined && w + grid < work) { line = mxfp4_job_line(a, jobs, (w + grid) / kTiles); }
        return job;
    };
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < kStages; ++s) {
            cta_mbarrier_init(&sm.full[s], 1);
            cta_mbarrier_init(&sm.empty[s], kRowWarps);
        }
        cta_mbarrier_init(&sm.inputs[0], 1);
        cta_mbarrier_fence_init();
    }
    __syncthreads();

    if (threadIdx.x < 32) { // the producer warp
        const int lane = static_cast<int>(threadIdx.x);
        if (lane == 0) { cta_mbarrier_arrive_expect_tx(&sm.inputs[0], static_cast<std::uint32_t>(columns * G::kXRowBytes)); }
        __syncwarp();
        if (lane < columns) {
            bulk_copy(inputs + lane * kXStride, a.x_rows + static_cast<std::size_t>(lane) * G::kXRowBytes, G::kXRowBytes, &sm.inputs[0]);
        }
        int it = 0;
#pragma unroll 1
        for (int w = block; w < work; w += grid) {
            const Mxfp4Job job = take(w);
            if (job.record == nullptr) { continue; }
            const std::uint8_t* rows = job.record + static_cast<std::size_t>(w % kTiles) * kRowWarps * kGroupBytes;
#pragma unroll 1
            for (int k = 0; k < G::kUpBlocks / kStageUnits; ++k, ++it) {
                const int stage = it % kStages;
                if (lane == 0) {
                    cta_mbarrier_wait(&sm.empty[stage], 1U ^ ((static_cast<unsigned>(it) / kStages) & 1U));
                    cta_mbarrier_arrive_expect_tx(&sm.full[stage], kRowWarps * kRunBytes);
                }
                __syncwarp();
                if (lane < kRowWarps) {
                    bulk_copy(sm.units[stage][lane], rows + lane * kGroupBytes + k * kRunBytes, kRunBytes, &sm.full[stage]);
                }
            }
        }
        return;
    }

    const int consumer = static_cast<int>(threadIdx.x) - 32, lane = consumer & 31, warp = consumer >> 5;
    const int i = lane >> 2, q = lane & 3;
    cta_mbarrier_wait(&sm.inputs[0], 0U);
    Held held{};
    int it = 0;
#pragma unroll 1
    for (int w = block; w < work; w += grid) {
        const Mxfp4Job job = take(w);
        if (job.record == nullptr) { continue; } // in step with the producer
        const auto* x = reinterpret_cast<const A16Act*>(inputs + job.column(i) * kXStride);
        int emax[2]; // of the lane's columns
#pragma unroll
        for (int j = 0; j < 2; ++j) { asm volatile("ld.global.s32 %0, [%1];" : "=r"(emax[j]) : "l"(a.x_emax + job.column(2 * q + j))); }
        RowSums rows[2];
#pragma unroll 1
        for (int k = 0; k < G::kUpBlocks / kStageUnits; ++k, ++it) {
            const int stage = it % kStages;
            cta_mbarrier_wait(&sm.full[stage], (static_cast<unsigned>(it) / kStages) & 1U);
            const std::uint8_t* units = sm.units[stage][warp];
#pragma unroll
            for (int u = 0; u < kStageUnits; ++u) {
                const std::uint8_t* unit = units + u * G::kUnitBytes;
                const auto* words        = reinterpret_cast<const unsigned*>(unit) + 8 * q + i;
                const int b              = 2 * (k * kStageUnits + u);
                int p[4];
                products(words[0], words[32], x[b], x[b + 1], q, p);
                rows[0].add(unit[256 + i], p[0], p[1]);
                rows[1].add(unit[264 + i], p[2], p[3]);
            }
            fence_reads_before_async_refill();
            __syncwarp();
            if (lane == 0) { cta_mbarrier_arrive(&sm.empty[stage]); }
            if (k == 0) { held.template store<Notify>(lane); } // the tile before this one
        }
        const int group = w % kTiles * kRowWarps + warp;
        held.to         = a.h_rows + static_cast<std::size_t>(job.first + 2 * q) * G::kHRowElements + 16 * group + i;
        held.columns    = min(job.count - 2 * q, 2);
        if constexpr (Notify) {
            held.counter = a.job_counts + job.job;
            held.stored  = static_cast<std::uint32_t>(16 * job.count);
        }
        const auto hold = [&](int r, int j, const exact::I128& sum) {
            if constexpr (kLora) {
                if (2 * q + j < job.count) {
                    held.value[j][r] = expert_lora::table_activation<true>(a.source.lora, a.dispatch.entries[job.first + 2 * q + j], 16 * group + i + 8 * r,
                                                                           mxfp4::output_bf16(sum, rows[r].least, emax[j]), a.source.ggml.relu2);
                }
                return;
            }
            const std::uint16_t* from = a.source.ggml.relu2 + mxfp4::output_bf16(sum, rows[r].least, emax[j]);
            asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(held.value[j][r]) : "l"(from));
        };
        if (__any_sync(0xFFFFFFFFU, max(rows[0].most - rows[0].least, rows[1].most - rows[1].least) > kMxfp4Int64Spread)) {
            exact::I128 sums[4]{};
#pragma unroll 1
            for (int b = 0; b < G::kUpBlocks; ++b) {
                const std::uint8_t* unit = job.record + static_cast<std::size_t>(group) * kGroupBytes + b * G::kUnitBytes;
                const auto* words        = reinterpret_cast<const unsigned*>(unit) + 8 * q + i;
                int p[4];
                products(__ldg(words), __ldg(words + 32), x[2 * b], x[2 * b + 1], q, p);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (p[j] != 0) { mxfp4::add_block(sums[j], p[j], static_cast<int>(__ldg(unit + 256 + i + 8 * (j / 2))) - rows[j / 2].least); }
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) { hold(j / 2, j % 2, sums[j]); }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) { hold(j / 2, j % 2, mxfp4_i128(rows[j / 2].s[j % 2])); }
        }
    }
    held.template store<Notify>(lane);
}

void launch(const Mxfp4Args& args, int jobs, int columns, cudaStream_t stream) {
    static const int sms = [] {
        int device = 0, count = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device));
        return count;
    }();
    // Resident: a forked call, whose staged pass depends on the front kernel's end and joins this pass before anything else of the
    // call runs, so that kernel is over before the next call's front uses its memory again.
    const bool early  = args.phase == PassPhase::Resident && args.dispatch.lines_ready != nullptr;
    if (early && args.source.lora.terms != nullptr) { throw std::logic_error("MXFP4 up stream: the expert terms follow the route, so no pass starts beside it"); }
    with_expert_lora(args.source, [&]<bool kLora>() {
        const auto kernel = args.job_wait != 0 ? up_kernel<true, kLora> : up_kernel<false, kLora>;
        CUDA_CHECK(pdl::launch_with(early ? pdl::Dependency::Programmatic : pdl::Dependency::Serialized,
                                    {dim3(std::min(kBlocksPerSm * sms, jobs * kTiles)), dim3(kBlockThreads), sizeof(Shared) + columns * kXStride, stream},
                                    kernel, args, jobs, columns, early));
    });
    check_launch("MXFP4 up stream");
}

} // namespace nano_stream
