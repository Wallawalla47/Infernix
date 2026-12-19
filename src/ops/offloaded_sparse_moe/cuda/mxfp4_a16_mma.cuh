// Exact A16 prompt tiles. Included by narrow_mxfp4.cuh after its
// geometry and the scalar narrow paths. The 16 rows of an RG16 unit
// already occupy an MMA A fragment, packed in two 4-bit halves.
namespace nano_integer {

constexpr int kWarpsPerBlock = 4;
using G = Mxfp4Geometry;
static_assert(G::kIntermediate / 16 == kThreads);
static_assert(G::kIntermediate / 16 * sizeof(A16Act) == G::kHRowElements * 2);

// A warp handles 16 rows by 8 columns. Its four consecutive lanes for
// each row pair inspect disjoint blocks, then share the two references.
// Stay on the fast scale-only scan if even dead words fit in int64.
template <int Groups>
__device__ __forceinline__ bool references(const std::uint8_t* matrix, int i, int q, int& e0, int& e1) {
    int lo0 = 255, lo1 = 255, hi0 = 0, hi1 = 0;
#pragma unroll 4
    for (int g = q; g < Groups; g += 4) {
        const auto* scales = matrix + g * G::kUnitBytes + 256;
        const int a = scales[i], b = scales[i + 8];
        lo0 = min(lo0, a);
        hi0 = max(hi0, a);
        lo1 = min(lo1, b);
        hi1 = max(hi1, b);
    }
#pragma unroll
    for (int offset = 1; offset <= 2; offset *= 2) {
        lo0 = min(lo0, __shfl_xor_sync(0xffffffffU, lo0, offset));
        hi0 = max(hi0, __shfl_xor_sync(0xffffffffU, hi0, offset));
        lo1 = min(lo1, __shfl_xor_sync(0xffffffffU, lo1, offset));
        hi1 = max(hi1, __shfl_xor_sync(0xffffffffU, hi1, offset));
    }
    e0 = lo0;
    e1 = lo1;
    if (!__any_sync(0xffffffffU, max(hi0 - lo0, hi1 - lo1) > kMxfp4Int64Spread)) { return false; }
    // A dead block may have an arbitrary scale. It cannot force
    // the row outside the live-spread bounds of the artifact.
    Mxfp4Span a, b;
    for (int g = q; g < Groups; g += 4) {
        const auto u = mxfp4_load_unit(matrix + g * G::kUnitBytes, i);
        a.add(u.scales & 255U, mxfp4_live(u, 0));
        b.add((u.scales >> 8) & 255U, mxfp4_live(u, 1));
    }
#pragma unroll
    for (int offset = 1; offset <= 2; offset *= 2) {
        a.live_lo = min(a.live_lo, __shfl_xor_sync(0xffffffffU, a.live_lo, offset));
        a.live_hi = max(a.live_hi, __shfl_xor_sync(0xffffffffU, a.live_hi, offset));
        b.live_lo = min(b.live_lo, __shfl_xor_sync(0xffffffffU, b.live_lo, offset));
        b.live_hi = max(b.live_hi, __shfl_xor_sync(0xffffffffU, b.live_hi, offset));
    }
    e0 = a.live_lo;
    e1 = b.live_lo;
    return __any_sync(0xffffffffU, max(a.live_hi - e0, b.live_hi - e1) > kMxfp4Int64Spread);
}

template <bool Wide, int Groups>
__device__ __forceinline__ void multiply(const std::uint8_t* matrix, const A16Act* x,
                                          int i, int q, int e0, int e1, exact::I128 (&out)[4]) {
    std::int64_t sum[4]{};
#pragma unroll 2
    for (int g = 0; g < Groups; ++g) {
        const auto* unit = matrix + g * G::kUnitBytes;
        const auto* quads = reinterpret_cast<const unsigned*>(unit) + q * 8 + i;
        const unsigned p0 = quads[0], p1 = quads[32];
        const unsigned a0 = canon::e2m1_x2_quad(p0 & 0x0f0f0f0fU);
        const unsigned a1 = canon::e2m1_x2_quad((p0 >> 4) & 0x0f0f0f0fU);
        const unsigned a2 = canon::e2m1_x2_quad(p1 & 0x0f0f0f0fU);
        const unsigned a3 = canon::e2m1_x2_quad((p1 >> 4) & 0x0f0f0f0fU);
        const auto& b0 = x[2 * g];
        const auto& b1 = x[2 * g + 1];
        int lo[4], mid[4], hi[4];
        mma_s8u8_k32_zero(lo[0], lo[1], lo[2], lo[3], a0, a1, a2, a3, b0.lo[q], b1.lo[q]);
        mma_s8u8_k32_zero(mid[0], mid[1], mid[2], mid[3], a0, a1, a2, a3, b0.mid[q], b1.mid[q]);
        mma_s8s8_k32_zero(hi[0], hi[1], hi[2], hi[3], a0, a1, a2, a3, b0.hi[q], b1.hi[q]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            // Wrap the limb combination. Its signed value is the
            // exact block dot (< 2^30 in magnitude). Out-of-range
            // shifts are possible only for dead blocks, with dot 0.
            const int p = static_cast<int>(static_cast<unsigned>(lo[j]) +
                (static_cast<unsigned>(mid[j]) << 8) + (static_cast<unsigned>(hi[j]) << 16));
            const int s = unit[256 + i + (j / 2) * 8] - (j < 2 ? e0 : e1);
            if constexpr (Wide) {
                if (p) { mxfp4::add_block(out[j], p, s); }
            } else {
                sum[j] += static_cast<std::int64_t>(p) * (std::int64_t{1} << min(max(s, 0), kMxfp4Int64Spread));
            }
        }
    }
    if constexpr (!Wide) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { out[j] = mxfp4_i128(sum[j]); }
    }
}

template <bool Up>
__global__ void __launch_bounds__(kWarpsPerBlock * 32)
tile(Mxfp4Args a, const int* h_emax) {
    constexpr int groups = Up ? G::kUpBlocks : G::kDownBlocks;
    const int job = a.job_base + blockIdx.y;
    if (job >= *a.dispatch.job_count || (a.cpu_flags && a.cpu_flags[job])) { return; }
    const int expert = a.dispatch.jobs[job];
    const auto* record = pass_record(a.phase, a.source, expert, a.job_records, job);
    if (!record) { return; }
    const int first = a.dispatch.offsets[expert];
    const int count = a.dispatch.offsets[expert + 1] - first;
    const int start = 8 * blockIdx.z;
    if (start >= count) { return; }
    const int lane = threadIdx.x % 32, i = lane / 4, q = lane % 4;
    const int group = blockIdx.x * kWarpsPerBlock + threadIdx.x / 32;
    const auto* matrix = record + (Up ? 0 : G::kUpBytes) + group * groups * G::kUnitBytes;
    int e0, e1;
    const bool wide = references<groups>(matrix, i, q, e0, e1);
    for (int c = start; c < count; c += 8 * gridDim.z) {
        const int entry = first + min(c + i, count - 1);
        const int t = Up ? a.dispatch.entries[entry] / a.top_k : entry;
        const auto* acts = reinterpret_cast<const A16Act*>(Up ? a.x_rows : reinterpret_cast<const std::uint8_t*>(a.h_rows));
        const auto* x = acts + static_cast<std::size_t>(t) * (2 * groups);
        exact::I128 result[4]{};
        if (wide) { multiply<true, groups>(matrix, x, i, q, e0, e1, result); }
        else { multiply<false, groups>(matrix, x, i, q, e0, e1, result); }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int column = c + 2 * q + j;
            if (column >= count) { continue; }
            const int dst = first + column;
            const int slot = a.dispatch.entries[dst];
            const int exp = Up ? a.x_emax[slot / a.top_k] : h_emax[dst];
            const auto lo = mxfp4::output_bf16(result[j], e0, exp);
            const auto hi = mxfp4::output_bf16(result[j + 2], e1, exp);
            const int r = group * 16 + i;
            if constexpr (Up) {
                auto* h = a.h_rows + static_cast<std::size_t>(dst) * G::kHRowElements;
                h[r] = __ldg(a.source.ggml.relu2 + lo);
                h[r + 8] = __ldg(a.source.ggml.relu2 + hi);
            } else {
                auto* y = reinterpret_cast<std::uint16_t*>(a.outputs) + static_cast<std::size_t>(slot) * G::kHidden;
                y[r] = lo;
                y[r + 8] = hi;
            }
        }
    }
}

// The workspace row already has room for the encoded limbs. Keep
// all codes in shared memory until every BF16 input has been read.
__global__ void __launch_bounds__(kThreads) encode_hidden(Mxfp4Args a, int* h_emax) {
    const int job = a.job_base + blockIdx.y;
    if (job >= *a.dispatch.job_count || (a.cpu_flags && a.cpu_flags[job])) { return; }
    const int expert = a.dispatch.jobs[job];
    if (!pass_record(a.phase, a.source, expert, a.job_records, job)) { return; }
    __shared__ A16Act acts[kThreads];
    __shared__ int e;
    __shared__ unsigned key[kWarps][1];
    const int end = a.dispatch.offsets[expert + 1];
    for (int t = a.dispatch.offsets[expert] + blockIdx.x; t < end; t += gridDim.x) {
        auto* h = a.h_rows + static_cast<std::size_t>(t) * G::kHRowElements;
        encode_a16_columns<1, true>([&](int) { return h; }, 1, G::kIntermediate, acts, &e, key);
        if (!threadIdx.x) { h_emax[t] = e; }
        reinterpret_cast<A16Act*>(h)[threadIdx.x] = acts[threadIdx.x];
        __syncthreads();
    }
}

// Trial: reuse the same decoded RG16 fragment for multiple 16x8
// products. The exponent deltas depend only on the weight row.
template <int Groups, int Tiles>
__device__ __forceinline__ void multi_dot(const std::uint8_t* matrix, const A16Act* const (&x)[Tiles],
                                         int i, int q, int e0, int e1, exact::I128 (&out)[Tiles][4]) {
    std::int64_t sum[Tiles][4]{};
#pragma unroll 2
    for (int g = 0; g < Groups; ++g) {
        const auto* unit = matrix + g * G::kUnitBytes;
        const auto* quads = reinterpret_cast<const unsigned*>(unit) + q * 8 + i;
        const unsigned p0 = quads[0], p1 = quads[32];
        const unsigned a0 = canon::e2m1_x2_quad(p0 & 0x0f0f0f0fU);
        const unsigned a1 = canon::e2m1_x2_quad((p0 >> 4) & 0x0f0f0f0fU);
        const unsigned a2 = canon::e2m1_x2_quad(p1 & 0x0f0f0f0fU);
        const unsigned a3 = canon::e2m1_x2_quad((p1 >> 4) & 0x0f0f0f0fU);
        // Clamp scales on dead blocks too. Their exact dot is zero.
        const int scale0 = 1 << min(max(int(unit[256 + i]) - e0, 0), kMxfp4Int64Spread);
        const int scale1 = 1 << min(max(int(unit[264 + i]) - e1, 0), kMxfp4Int64Spread);
#pragma unroll
        for (int tile_id = 0; tile_id < Tiles; ++tile_id) {
            const auto& b0 = x[tile_id][2 * g];
            const auto& b1 = x[tile_id][2 * g + 1];
            int lo[4], mid[4], hi[4];
            mma_s8u8_k32_zero(lo[0], lo[1], lo[2], lo[3], a0, a1, a2, a3, b0.lo[q], b1.lo[q]);
            mma_s8u8_k32_zero(mid[0], mid[1], mid[2], mid[3], a0, a1, a2, a3, b0.mid[q], b1.mid[q]);
            mma_s8s8_k32_zero(hi[0], hi[1], hi[2], hi[3], a0, a1, a2, a3, b0.hi[q], b1.hi[q]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                // Wrap the limb combination. Its signed value is the
                // exact block dot (< 2^30 in magnitude). Out-of-range
                // shifts are possible only for dead blocks, with dot 0.
                const int p = static_cast<int>(static_cast<unsigned>(lo[j]) +
                    (static_cast<unsigned>(mid[j]) << 8) + (static_cast<unsigned>(hi[j]) << 16));
                sum[tile_id][j] += static_cast<std::int64_t>(p) * (j < 2 ? scale0 : scale1);
            }
        }
    }
#pragma unroll
    for (int u = 0; u < Tiles; ++u) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { out[u][j] = mxfp4_i128(sum[u][j]); }
    }
}

template <bool Up, int Tiles>
__global__ void __launch_bounds__(kWarpsPerBlock * 32)
multi_tile(Mxfp4Args a, const int* h_emax) {
    constexpr int groups = Up ? G::kUpBlocks : G::kDownBlocks;
    const int job = a.job_base + blockIdx.y;
    if (job >= *a.dispatch.job_count || (a.cpu_flags && a.cpu_flags[job])) { return; }
    const int expert = a.dispatch.jobs[job];
    const auto* record = pass_record(a.phase, a.source, expert, a.job_records, job);
    if (!record) { return; }
    const int first = a.dispatch.offsets[expert];
    const int count = a.dispatch.offsets[expert + 1] - first;
    const int start = 8 * Tiles * blockIdx.z;
    if (start >= count) { return; }
    const int lane = threadIdx.x % 32, i = lane / 4, q = lane % 4;
    const int group = blockIdx.x * kWarpsPerBlock + threadIdx.x / 32;
    const auto* matrix = record + (Up ? 0 : G::kUpBytes) + group * groups * G::kUnitBytes;
    int e0, e1;
    const bool wide = references<groups>(matrix, i, q, e0, e1);
    const auto* acts = reinterpret_cast<const A16Act*>(Up ? a.x_rows : reinterpret_cast<const std::uint8_t*>(a.h_rows));
    for (int c = start; c < count; c += 8 * Tiles * gridDim.z) {
        const A16Act* x[Tiles];
#pragma unroll
        for (int u = 0; u < Tiles; ++u) {
            const int entry = first + min(c + u * 8 + i, count - 1);
            const int t = Up ? a.dispatch.entries[entry] / a.top_k : entry;
            x[u] = acts + static_cast<std::size_t>(t) * (2 * groups);
        }
        exact::I128 result[Tiles][4]{};
        if (wide) {
#pragma unroll
            for (int u = 0; u < Tiles; ++u) {
                if (c + u * 8 < count) { multiply<true, groups>(matrix, x[u], i, q, e0, e1, result[u]); }
            }
        } else {
            multi_dot<groups, Tiles>(matrix, x, i, q, e0, e1, result);
        }
#pragma unroll
        for (int u = 0; u < Tiles; ++u) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int column = c + 8 * u + 2 * q + j;
                if (column >= count) { continue; }
                const int dst = first + column;
                const int slot = a.dispatch.entries[dst];
                const int exp = Up ? a.x_emax[slot / a.top_k] : h_emax[dst];
                const auto lo = mxfp4::output_bf16(result[u][j], e0, exp);
                const auto hi = mxfp4::output_bf16(result[u][j + 2], e1, exp);
                const int r = group * 16 + i;
                if constexpr (Up) {
                    auto* h = a.h_rows + static_cast<std::size_t>(dst) * G::kHRowElements;
                    h[r] = __ldg(a.source.ggml.relu2 + lo);
                    h[r + 8] = __ldg(a.source.ggml.relu2 + hi);
                } else {
                    auto* y = reinterpret_cast<std::uint16_t*>(a.outputs) + static_cast<std::size_t>(slot) * G::kHidden;
                    y[r] = lo;
                    y[r + 8] = hi;
                }
            }
        }
    }
}

template <int Tiles>
void launch_multi(Mxfp4Args a, int* h_emax, int jobs, int columns, cudaStream_t stream) {
    constexpr int threads = kWarpsPerBlock * 32;
    const int slices = std::min(16, 1 + (columns * a.top_k - 1) / (8 * Tiles * 512));
    multi_tile<true, Tiles><<<dim3(G::kUpRowGroups / kWarpsPerBlock, jobs, slices), threads, 0, stream>>>(a, h_emax);
    check_launch("MXFP4 integer MMA up");
    encode_hidden<<<dim3(std::min(128, columns), jobs), kThreads, 0, stream>>>(a, h_emax);
    check_launch("MXFP4 encode hidden");
    multi_tile<false, Tiles><<<dim3(G::kDownRowGroups / kWarpsPerBlock, jobs, slices), threads, 0, stream>>>(a, h_emax);
    check_launch("MXFP4 integer MMA down");
}

void launch(Mxfp4Args a, int* h_emax, int jobs, int columns, cudaStream_t stream) {
    static const int tiles = static_cast<int>(temporary_switches::integer("INFERNIX_TMP_MISTRAL5_MX_TILES", 0, 0, 4));
    if (tiles == 1) { return launch_multi<1>(a, h_emax, jobs, columns, stream); }
    if (tiles == 2) { return launch_multi<2>(a, h_emax, jobs, columns, stream); }
    if (tiles == 4) { return launch_multi<4>(a, h_emax, jobs, columns, stream); }
    if (tiles != 0) { throw std::invalid_argument("Nano MX tiles must be 0, 1, 2 or 4"); }
    constexpr int threads = kWarpsPerBlock * 32;
    const int slices = std::min(16, 1 + (columns * a.top_k - 1) / (8 * 512));
    tile<true><<<dim3(G::kUpRowGroups / kWarpsPerBlock, jobs, slices), threads, 0, stream>>>(a, h_emax);
    check_launch("MXFP4 integer MMA up");
    encode_hidden<<<dim3(std::min(128, columns), jobs), kThreads, 0, stream>>>(a, h_emax);
    check_launch("MXFP4 encode hidden");
    tile<false><<<dim3(G::kDownRowGroups / kWarpsPerBlock, jobs, slices), threads, 0, stream>>>(a, h_emax);
    check_launch("MXFP4 integer MMA down");
}

} // namespace nano_integer
