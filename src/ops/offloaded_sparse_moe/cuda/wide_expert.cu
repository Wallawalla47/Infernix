// The wide route of offloaded_sparse_moe: work planning, A4 quantization of x for the wide
// entries, TMA descriptors and the per-pass GEMM launches (wide_expert.h, wide_expert.cuh), the
// W4A16 route's limb encodings and exact integer GEMMs (wide_expert_a16.cuh), and its 8-bit activation
// GEMMs with the h encoding between them (WideA16::kA8, wide_expert_a8.cuh).

#include "ops/offloaded_sparse_moe/cuda/wide_expert_a8.cuh"

#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace infernix::ops::offloaded_moe::wide {
namespace {

constexpr int kPlanThreads     = 1024;
constexpr int kQuantizeThreads = 256;

std::size_t round256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

void check_launch(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("offloaded_sparse_moe wide ") + what + ": " + cudaGetErrorString(error));
    }
}

// One CTA: the call's wide work tiles, (job, first column) for each `tile_columns`-column slice of every wide job (with
// `every_job`, the BF16 prompt route's: every job) in job order, and for each pass of pass_jobs jobs the index of its
// first tile.
__global__ void __launch_bounds__(kPlanThreads)
    plan_kernel(MoeDispatch dispatch, const ExpertScales* __restrict__ scales, int max_jobs, int pass_jobs, int passes,
                int tile_columns, bool every_job, std::int32_t* __restrict__ tiles, std::int32_t* __restrict__ pass_tiles) {
    __shared__ int scan[kPlanThreads];
    __shared__ int base;
    const int tid  = static_cast<int>(threadIdx.x);
    const int jobs = min(*dispatch.job_count, max_jobs);
    if (tid == 0) { base = 0; }
    __syncthreads();
    for (int chunk = 0; chunk < passes * pass_jobs; chunk += kPlanThreads) {
        const int job = chunk + tid;
        int n         = 0;
        if (job < jobs) {
            const int expert  = dispatch.jobs[job];
            const int columns = dispatch.offsets[expert + 1] - dispatch.offsets[expert];
            if (every_job || wide_route(route_count(dispatch, expert), scales[expert])) {
                n = (columns + tile_columns - 1) / tile_columns;
            }
        }
        scan[tid] = n;
        __syncthreads();
        for (int step = 1; step < kPlanThreads; step <<= 1) {
            const int add = tid >= step ? scan[tid - step] : 0;
            __syncthreads();
            scan[tid] += add;
            __syncthreads();
        }
        const int first = base + scan[tid] - n;
        for (int i = 0; i < n; ++i) {
            tiles[2 * (first + i)]     = job;
            tiles[2 * (first + i) + 1] = i * tile_columns;
        }
        if (job % pass_jobs == 0 && job / pass_jobs < passes) { pass_tiles[job / pass_jobs] = first; }
        __syncthreads();
        if (tid == kPlanThreads - 1) { base = first + n; }
        __syncthreads();
    }
    if (tid == 0) { pass_tiles[passes] = base; }
}

// A4(x) of every wide entry with its expert's gate/up input scale, in the plane layout of
// wide_expert.h at geometry G: row p (the entry's dispatch index) holds H / 2 code bytes then H / 16 scale bytes
// (Flash-Next: 1,280 and 160).
template <class G>
__global__ void __launch_bounds__(kQuantizeThreads, 1) // 1: see ggml_expert.cuh
    quantize_kernel(const std::uint16_t* __restrict__ x, int top_k, MoeDispatch dispatch,
                    const ExpertScales* __restrict__ scales, const std::int32_t* __restrict__ tiles,
                    const std::int32_t* __restrict__ pass_tiles, int passes, std::uint8_t* __restrict__ plane) {
    using P         = A4Planes<G>;
    const int total = pass_tiles[passes];
    for (int tile = static_cast<int>(blockIdx.x); tile < total; tile += static_cast<int>(gridDim.x)) {
        const int job = tiles[2 * tile], column = tiles[2 * tile + 1];
        const int expert = dispatch.jobs[job];
        const int first  = dispatch.offsets[expert] + column;
        const int count  = min(kTileColumns, dispatch.offsets[expert + 1] - first);
        const float scale = scales[expert].input_gate;
        for (int task = static_cast<int>(threadIdx.x); task < count * G::kGateUpBlocks; task += kQuantizeThreads) {
            const int i = task / G::kGateUpBlocks, b = task % G::kGateUpBlocks;
            const int p = first + i;
            const int t = entry_column(dispatch.entries[p], top_k, dispatch.shared_first);
            const auto* source = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(t) * G::kHidden + 16 * b);
            const uint4 v0 = source[0], v1 = source[1];
            std::uint16_t v[16];
            const unsigned words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                v[2 * w]     = static_cast<std::uint16_t>(words[w] & 0xFFFFU);
                v[2 * w + 1] = static_cast<std::uint16_t>(words[w] >> 16);
            }
            const canon::A4Codes q = canon::quantize_a4_codes(v, scale);
            unsigned low = 0, high = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                low |= (static_cast<unsigned>(q.code[j]) | (static_cast<unsigned>(q.code[4 + j]) << 4)) << (8 * j);
                high |= (static_cast<unsigned>(q.code[8 + j]) | (static_cast<unsigned>(q.code[12 + j]) << 4)) << (8 * j);
            }
            std::uint8_t* row  = plane + static_cast<std::size_t>(p) * P::kXRowBytes;
            const int position = plane_block(b);
            *reinterpret_cast<uint2*>(row + 8 * position) = make_uint2(low, high);
            row[P::kXCodeBytes + position]                = q.scale_word;
        }
    }
}

// The W4A4 planes' maps at geometry G (W4A4Planes).
template <class G>
Descriptors make_descriptors(const std::uint8_t* x_plane, const std::uint8_t* h_plane, int entries) {
    using P         = A4Planes<G>;
    using W         = W4A4Planes<G>;
    const auto rows = static_cast<std::uint64_t>(entries);
    auto* x = const_cast<std::uint8_t*>(x_plane);
    auto* h = const_cast<std::uint8_t*>(h_plane);
    Descriptors d{};
    d.x_codes  = detail::nvfp4_make_tma_2d(x, CU_TENSOR_MAP_DATA_TYPE_UINT8, P::kXCodeBytes, rows, W::kXRowBytes,
                                           Schedule::kCodeRowBytes, Schedule::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_64B,
                                           "encode wide x codes TMA");
    d.x_scales = detail::nvfp4_make_tma_2d(x + P::kXCodeBytes, CU_TENSOR_MAP_DATA_TYPE_UINT8, P::kXScaleBytes, rows,
                                           W::kXRowBytes, 16, Schedule::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_NONE,
                                           "encode wide x scales TMA");
    d.h_codes  = detail::nvfp4_make_tma_2d(h, CU_TENSOR_MAP_DATA_TYPE_UINT8, P::kHCodeBytes, rows, W::kHRowStride,
                                           Schedule::kCodeRowBytes, Schedule::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_64B,
                                           "encode wide h codes TMA");
    // I / 16 scale bytes per row (Flash-Next 40, Qwen4-35B-A3B 32): a K tile's 16-byte box past them (Flash-Next's last)
    // also reads up to 8 bytes after them (inside the row), which no MMA step uses.
    d.h_scales = detail::nvfp4_make_tma_2d(h + P::kHCodeBytes, CU_TENSOR_MAP_DATA_TYPE_UINT8, P::kHScaleMapBytes, rows,
                                           W::kHRowStride, 16, Schedule::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_NONE,
                                           "encode wide h scales TMA");
    return d;
}

#ifdef _WIN32
// The single staging of the wide route's descriptors (core/tma_descriptor_staging.cuh); every wide
// launch runs on the compute stream that stages them.
TmaDescriptorStaging<Descriptors>& descriptor_staging() {
    static TmaDescriptorStaging<Descriptors> staging;
    return staging;
}
#else
// Kernel parameters are copied at launch, so one host copy serves every call in turn.
Descriptors& host_descriptors() {
    static Descriptors descriptors;
    return descriptors;
}
#endif

} // namespace

std::int32_t max_tiles(std::int32_t max_jobs, std::int32_t entries) {
    return max_jobs + (entries + kTileColumns - 1) / kTileColumns;
}

std::int32_t b16_max_tiles(std::int32_t max_jobs, std::int32_t entries) {
    return max_jobs + (entries + kB16NarrowTileColumns - 1) / kB16NarrowTileColumns;
}

ResidualTerms residual_terms(WideA16 route) {
    if (route == WideA16::kA4Residual) { return {2, 2}; }
    if (route == WideA16::kA4Residual3) { return {3, 3}; }
    if (route == WideA16::kA4Residual3H2) { return {3, 2}; }
    return {};
}

namespace {

// Byte offsets of the workspace's regions; `end` is its size.
struct Offsets {
    std::size_t job_records, cpu_flags, cpu_call, tiles, pass_tiles;
    std::size_t h_blocks, x_plane, x_slot_scales;       // W4A4 (and x_slot_entries)
    std::size_t x_limbs, h_rows, x_emax, h_emax, job_ctas, job_lines, narrow_h; // W4A16
    std::size_t x_terms_plane, x_row_scale, x_slot_entries, h_terms_plane, h_row_scale; // W4A16 two-term A4
    std::size_t lossless;                              // kLossless
    std::size_t x_acts, h_acts, ring_jobs, ring_counters; // the narrow ring (ring_call)
    bool has_ring;
    bool has_nmma; // the A4 residual routes' x limbs, x_emax and job_ctas for the tensor-core narrow jobs
    bool has_a4_counts; // a W4A4 call's job_ctas for the narrow kernels' per-job waits (kMaxColumns)
    bool has_fp8_a8;    // the 8-bit wide route's MXFP8 x (x_terms_plane) at a block-FP8 bank's geometry
    bool has_a4_columns; // a W4A4 call's x_slot_entries and x_slot_scales (Qwen4-35B-A3B's per-column A4(x) encode)
    std::size_t end;
};

Offsets offsets(const ExpertShape& shape, std::int32_t max_jobs, std::int32_t entries, std::int32_t columns,
                ExpertActivation activation, WideA16 wide_a16) {
    if (max_jobs <= 0 || entries <= 0 || columns <= 0) {
        throw std::invalid_argument("offloaded_sparse_moe experts workspace: empty call");
    }
    // The bank kind (GGUF, block FP8, MXFP4 or NVFP4) is checked by moe_experts; each sizes the same A16 planes, so a
    // route that some bank kind takes at the geometry passes.
    if (!shape_supported(shape, activation, wide_a16, false, false) && !shape_supported(shape, activation, wide_a16, false, true) &&
        !mxfp4_call_supported(shape, activation, wide_a16)) {
        throw std::invalid_argument("offloaded_sparse_moe experts workspace: unsupported expert geometry");
    }
    const auto x_row = static_cast<std::size_t>(a16_x_row_bytes(shape));
    const auto h_row = static_cast<std::size_t>(a16_h_row_bytes(shape));
    const auto e = static_cast<std::size_t>(entries), j = static_cast<std::size_t>(max_jobs);
    const auto t = static_cast<std::size_t>(columns);
    Offsets o{};
    std::size_t p = 0;
    const auto take = [&p](std::size_t bytes) {
        const std::size_t at = p;
        p += round256(bytes);
        return at;
    };
    o.job_records = take(j * sizeof(void*));
    o.cpu_flags   = take(j * sizeof(std::int32_t));
    o.cpu_call    = take(kCpuCallBytes);
    const bool exact_narrow = wide_a16 == WideA16::kBf16Wide, b16 = wide_a16 == WideA16::kBf16 || exact_narrow;
    o.tiles = take(static_cast<std::size_t>(b16 ? b16_max_tiles(max_jobs, entries) : max_tiles(max_jobs, entries)) * 2 *
                   sizeof(std::int32_t));
    o.pass_tiles  = take((j + 2) * sizeof(std::int32_t));
    const ResidualTerms terms = activation == ExpertActivation::kA16 ? residual_terms(wide_a16) : ResidualTerms{};
    if (wide_a16 == WideA16::kLossless) {
        o.lossless = take(lossless_experts_bytes(shape, max_jobs, entries, columns));
    } else if (shape == kMistral5Shape && (activation == ExpertActivation::kA4 || wide_a16 == WideA16::kA8)) {
        // One encoded x per token (separate exponent plane) and
        // one h per routed entry (exponents at the end of the row).
        const int divisor = activation == ExpertActivation::kA4 ? 2 : 1;
        o.x_limbs = take(t * (shape.hidden / divisor + shape.hidden / 32));
        o.h_rows = take(e * (shape.intermediate / divisor + shape.intermediate / 32));
    } else if (b16) {
        // The BF16 prompt route's only plane is every entry's BF16 h; it reads x as given, but Nano's activations are two terms. Smaller than kExact's
        // layout (x limbs, limb-sized h rows, exponents) at every call, so a capacity sized for kExact covers it.
        // kBf16Wide adds the exact planes of its narrow jobs, kMixedExactColumns rows a job.
        const bool pair = shape == kMistral5Shape;
        o.h_rows = take(e * static_cast<std::size_t>(shape.intermediate) / kPairValues * (pair ? kPairRecordBytes : 2 * kPairValues));
        if (pair) { o.x_terms_plane = take(t * static_cast<std::size_t>(shape.hidden / kPairValues * kPairRecordBytes)); }
        if (exact_narrow) {
            o.x_limbs  = take(t * x_row);
            o.x_emax   = take(t * sizeof(std::int32_t));
            o.narrow_h = take(j * kMixedExactColumns * h_row);
            o.h_emax   = take(j * kMixedExactColumns * sizeof(std::int32_t));
            o.job_ctas = take(j * sizeof(std::uint32_t));
        }
    } else if (terms.x != 0) {
        // The narrow route still needs its h rows (BF16 h of every entry) and exponents, and a ring
        // call (ring_call) its x exponents.
        o.h_rows = take(e * h_row);
        // The narrow jobs take the tensor-core narrow kernels, which read the call's x limbs and their gate/up CTA
        // counts (a16_x_row_bytes per token: 7,680 at Flash-Next's geometry).
        o.has_nmma = nmma_shape(shape) && a16_nmma_columns(columns) && !ring_call(shape, activation, wide_a16, columns);
        if (ring_call(shape, activation, wide_a16, columns) || o.has_nmma) { o.x_emax = take(t * sizeof(std::int32_t)); }
        if (o.has_nmma) {
            o.x_limbs  = take(t * x_row);
            o.job_ctas = take(j * sizeof(std::uint32_t));
        }
        o.h_emax        = take(e * sizeof(std::int32_t));
        o.x_terms_plane  = take(e * static_cast<std::size_t>(x_terms_row_bytes(shape, terms.x)));
        o.x_row_scale    = take(t * sizeof(float));
        o.x_slot_entries = take(e * sizeof(std::int32_t));
        o.h_terms_plane = take(e * static_cast<std::size_t>(h_terms_row_bytes(shape, terms.h)));
        o.h_row_scale   = take(e * sizeof(float));
    } else if (activation == ExpertActivation::kA16) {
        o.x_limbs = take(t * x_row);
        o.h_rows  = take(e * h_row);
        o.x_emax  = take(t * sizeof(std::int32_t));
        o.h_emax  = take(e * sizeof(std::int32_t));
        o.job_ctas = take(j * sizeof(std::uint32_t));
        if (shape == kMistral5Shape) { o.job_lines = take(job_line_words(j) * sizeof(std::uint32_t)); }
        // The MXFP8 wide routes at a block-FP8 bank's geometry also encode every token's x as MXFP8 terms (the
        // workspace does not know the bank kind: an NVFP4 W4A16 bank there leaves the plane unused under kA8).
        o.has_fp8_a8 = fp8_a8_route(wide_a16) && fp8_shape(shape);
        if (o.has_fp8_a8) { o.x_terms_plane = take(t * static_cast<std::size_t>(fp8_a8_x_row_bytes(shape.hidden))); }
    } else {
        // W4A4 at a4_shape (shape_supported): an h block row and an A4(x) row per entry at the bank's geometry.
        o.h_blocks = take(e * static_cast<std::size_t>(shape.h_blocks()) * sizeof(canon::A4Block));
        o.x_plane  = take(e * static_cast<std::size_t>(with_nmma_geometry(shape, [&]<class G>() {
                                  return W4A4Planes<G>::kXRowBytes;
                              })));
        // The entry and input scale of each dispatched value, for the per-column A4(x) encode of a wide Qwen4-35B-A3B call.
        o.has_a4_columns = shape == kQwen4_35BShape;
        if (o.has_a4_columns) {
            o.x_slot_entries = take(e * sizeof(std::int32_t));
            o.x_slot_scales  = take(e * sizeof(float));
        }
        // The tensor-core narrow kernels' per-job gate/up CTA counts at decode and verify widths (candidates ZK-04).
        o.has_a4_counts = columns <= kMaxColumns;
        if (o.has_a4_counts) { o.job_ctas = take(j * sizeof(std::uint32_t)); }
    }
    if (ring_call(shape, activation, wide_a16, columns)) {
        o.x_acts        = take(t * static_cast<std::size_t>(shape.gate_up_blocks()) * kA16ActBytes);
        o.h_acts        = take(e * static_cast<std::size_t>(shape.h_blocks()) * kA16ActBytes);
        o.ring_jobs     = take(2 * j * sizeof(std::uint32_t));
        o.ring_counters = take(2 * kRingCounterSlots * sizeof(std::uint32_t));
        o.has_ring      = true;
    }
    o.end = p;
    return o;
}

constexpr int kEncodeWarps = 8;

// Every token's x limbs and column exponent (W4A16 wide calls): one CTA per token, one 16-element
// block per thread.
template <class G>
__global__ void __launch_bounds__(G::kHidden / 16)
    encode_x_kernel(const std::uint16_t* __restrict__ x, std::uint8_t* __restrict__ limbs, std::int32_t* __restrict__ emax) {
    constexpr int kThreads = G::kHidden / 16;
    static_assert(kThreads % 32 == 0);
    __shared__ unsigned keys[kThreads / 32];
    const int t = static_cast<int>(blockIdx.x), b = static_cast<int>(threadIdx.x);
    const auto* source = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(t) * G::kHidden + 16 * b);
    std::uint16_t v[16];
    unpack16(source[0], source[1], v);
    const unsigned key = __reduce_max_sync(0xFFFFFFFFU, a16_key(v));
    if (b % 32 == 0) { keys[b / 32] = key; }
    __syncthreads();
    unsigned all = 0;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) { all = max(all, keys[w]); }
    const int e = a16_emax(all);
    store_a16_block(limbs + static_cast<std::size_t>(t) * A16Planes<G>::kXRowBytes, b, v, e);
    if (b == 0) { emax[t] = e; }
}

// The pass's wide entries' h rows rewritten in place from BF16 to limbs, with their exponents: one
// warp per entry, which holds the whole BF16 row in registers before it writes.
template <class G>
__global__ void __launch_bounds__(kEncodeWarps * 32)
    encode_h_kernel(MoeDispatch dispatch, const std::int32_t* __restrict__ tiles, const std::int32_t* __restrict__ pass_tiles,
                    int pass, std::uint8_t* __restrict__ h_rows, std::int32_t* __restrict__ h_emax) {
    constexpr int kBlocks = G::kIntermediate / 16; // 32, 40 or 64: lane l holds block l, and l + 32 if there is one
    static_assert(kBlocks >= 32 && kBlocks <= 64);
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int warp = static_cast<int>(blockIdx.x) * kEncodeWarps + static_cast<int>(threadIdx.x) / 32;
    const int warps = static_cast<int>(gridDim.x) * kEncodeWarps;
    const int first_tile = pass_tiles[pass], tile_count = pass_tiles[pass + 1] - first_tile;
    for (int task = warp; task < tile_count * kTileColumns; task += warps) {
        const int tile = first_tile + task / kTileColumns, c = task % kTileColumns;
        const int job = tiles[2 * tile], column = tiles[2 * tile + 1];
        const int expert = dispatch.jobs[job];
        const int entry  = dispatch.offsets[expert] + column + c;
        if (entry >= dispatch.offsets[expert + 1]) { continue; } // warp-uniform
        std::uint8_t* row = h_rows + static_cast<std::size_t>(entry) * A16Planes<G>::kHRowBytes;
        const auto* source = reinterpret_cast<const uint4*>(row);
        std::uint16_t v0[16] = {}, v1[16] = {};
        unpack16(source[2 * lane], source[2 * lane + 1], v0);
        const bool second = lane + 32 < kBlocks;
        if (second) { unpack16(source[2 * (lane + 32)], source[2 * (lane + 32) + 1], v1); }
        const int e = a16_emax(__reduce_max_sync(0xFFFFFFFFU, max(a16_key(v0), a16_key(v1))));
        __syncwarp();
        store_a16_block(row, lane, v0, e);
        if (second) { store_a16_block(row, lane + 32, v1, e); }
        if (lane == 0) { h_emax[entry] = e; }
    }
}

// The pass's wide entries' BF16 h rows rewritten in place as their 8-bit codes (WideA16::kA8): ggml_a8.h's codec,
// the narrow 8-bit down kernels' codes of the same h. One warp per entry; lane l < I / 32 holds slice l (64 bytes)
// in registers before any lane writes: its codes at byte 32 l, its scale at byte I + 4 l.
template <class G>
__global__ void __launch_bounds__(kEncodeWarps * 32)
    encode_h_a8_kernel(MoeDispatch dispatch, const std::int32_t* __restrict__ tiles, const std::int32_t* __restrict__ pass_tiles,
                       int pass, std::uint8_t* __restrict__ h_rows) {
    namespace a8          = ::infernix::ggml::a8;
    constexpr int kSlices = G::kIntermediate / 32; // 20 or 32
    static_assert(kSlices <= 32 && G::kIntermediate + 4 * kSlices <= A16Planes<G>::kHRowBytes);
    const int lane  = static_cast<int>(threadIdx.x) % 32;
    const int warp  = static_cast<int>(blockIdx.x) * kEncodeWarps + static_cast<int>(threadIdx.x) / 32;
    const int warps = static_cast<int>(gridDim.x) * kEncodeWarps;
    const int first_tile = pass_tiles[pass], tile_count = pass_tiles[pass + 1] - first_tile;
    const bool mine = lane < kSlices;
    for (int task = warp; task < tile_count * kTileColumns; task += warps) {
        const int tile = first_tile + task / kTileColumns, c = task % kTileColumns;
        const int job = tiles[2 * tile], column = tiles[2 * tile + 1];
        const int expert = dispatch.jobs[job];
        const int entry  = dispatch.offsets[expert] + column + c;
        if (entry >= dispatch.offsets[expert + 1]) { continue; } // warp-uniform
        std::uint8_t* row = h_rows + static_cast<std::size_t>(entry) * A16Planes<G>::kHRowBytes;
        std::uint16_t v[32] = {};
        if (mine) {
            const auto* source = reinterpret_cast<const uint4*>(row + 64 * lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 u       = source[i];
                const unsigned w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    v[8 * i + 2 * k]     = static_cast<std::uint16_t>(w[k] & 0xFFFFU);
                    v[8 * i + 2 * k + 1] = static_cast<std::uint16_t>(w[k] >> 16);
                }
            }
        }
        __syncwarp(); // every lane has read its slice before any lane writes the row
        if (mine) {
            unsigned key = 0;
#pragma unroll
            for (int e = 0; e < 32; ++e) { key = max(key, static_cast<unsigned>(v[e] & 0x7FFFU)); }
            const a8::SliceScale sc = a8::slice_scale(key);
            int words[8];
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const unsigned b0 = static_cast<unsigned>(a8::code(v[4 * q], sc.inv)) & 0xFFU;
                const unsigned b1 = static_cast<unsigned>(a8::code(v[4 * q + 1], sc.inv)) & 0xFFU;
                const unsigned b2 = static_cast<unsigned>(a8::code(v[4 * q + 2], sc.inv)) & 0xFFU;
                const unsigned b3 = static_cast<unsigned>(a8::code(v[4 * q + 3], sc.inv)) & 0xFFU;
                words[q]          = static_cast<int>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            }
            auto* codes = reinterpret_cast<int4*>(row + 32 * lane);
            codes[0]    = make_int4(words[0], words[1], words[2], words[3]);
            codes[1]    = make_int4(words[4], words[5], words[6], words[7]);
            reinterpret_cast<float*>(row + G::kIntermediate)[lane] = sc.d;
        }
        __syncwarp(); // the row is written before the warp's next task
    }
}

// ---------------------------------------------------------- W4A16 two-term A4 (design §19.3.23)

// A row scale: amax / (6 * 448), so every block's first-term E4M3 scale stays finite. An all-zero row
// has scale 0 and zero terms; a non-finite row has scale NaN and zero terms, so the epilogues'
// products are NaN, as on the exact route.
__device__ __forceinline__ float residual_row_scale(float amax) {
    if (!isfinite(amax)) { return __int_as_float(0x7FC00000); }
    return amax > 0.0F ? amax / (6.0F * 448.0F) : 0.0F;
}

// The NVFP4 terms of one 16-element block of a BF16 row in the A4 plane layout: the A4 residual
// profile (ops/linear/nvfp4/nvfp4_codec.cuh, quantize_nvfp4_terms_k16) of the row divided by its row
// scale, with the codes re-paired from that codec's element order (byte i: elements 2i, 2i + 1) to
// the plane's (byte i: elements 8 (i / 4) + i % 4 and + 4, quantize_kernel's order).
template <int Terms>
struct TermBlock {
    unsigned low[Terms], high[Terms];
    std::uint8_t scale[Terms];
};

__device__ __forceinline__ void plane_order(std::uint32_t lo, std::uint32_t hi, unsigned& low, unsigned& high) {
    unsigned nibble[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) { nibble[k] = ((k < 8 ? lo : hi) >> (4 * (k % 8))) & 0xFU; }
    low = high = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        low |= (nibble[j] | (nibble[4 + j] << 4)) << (8 * j);
        high |= (nibble[8 + j] | (nibble[12 + j] << 4)) << (8 * j);
    }
}

// `block`: 16 BF16 values (16-byte aligned); `row_scale`: their row's (0 or NaN: zero terms).
template <int Terms>
__device__ __forceinline__ void term_block(const std::uint16_t* block, float row_scale, TermBlock<Terms>& out) {
    const float divisor = row_scale > 0.0F ? 1.0F / row_scale : 0.0F;
    ops::detail::Nvfp4QuantizedK16 terms[Terms];
    ops::detail::quantize_nvfp4_terms_k16<Terms>(reinterpret_cast<const __nv_bfloat16*>(block), divisor, terms);
#pragma unroll
    for (int term = 0; term < Terms; ++term) {
        plane_order(terms[term].codes_lo, terms[term].codes_hi, out.low[term], out.high[term]);
        out.scale[term] = terms[term].scale;
    }
}

// Writes block b's terms into a plane row: term t's A4 row at row + t * term_stride.
template <int Terms>
__device__ __forceinline__ void store_terms(std::uint8_t* row, int b, int code_bytes, int term_stride,
                                            const TermBlock<Terms>& q) {
    const int position = plane_block(b);
#pragma unroll
    for (int term = 0; term < Terms; ++term) {
        std::uint8_t* at = row + term * term_stride;
        *reinterpret_cast<uint2*>(at + 8 * position) = make_uint2(q.low[term], q.high[term]);
        at[code_bytes + position]                    = q.scale[term];
    }
}

// The entry of each dispatched value (column * top_k + slot, then shared_first + column with a shared job), over
// the map the caller cleared to -1. Only the dispatched entries hold values: a masked column's (MoeColumnMask: a
// verification round's padding columns) are not dispatched, so the entries past the last job's end are stale
// and the masked slots keep -1. The dispatched count is the furthest job's end in offsets[] (an exclusive scan;
// the jobs need not be in expert order). Writing every output row's value instead read stale entries: an
// out-of-range value faulted (Ornith-1.5-122B, fixed MTP rounds of a 16-column copy window, 2026-11-07), an
// in-range one moved a live slot's row (live outputs wrong by up to 6x their norm under the mask).
__global__ void x_slot_entries_kernel(MoeDispatch dispatch, int entries, std::int32_t* __restrict__ slot_entries) {
    const int jobs = *dispatch.job_count;
    int dispatched = 0;
    for (int j = 0; j < jobs; ++j) { dispatched = max(dispatched, dispatch.offsets[dispatch.jobs[j] + 1]); }
    dispatched = min(entries, dispatched);
    for (int p = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); p < dispatched;
         p += static_cast<int>(gridDim.x * blockDim.x)) {
        const int value = dispatch.entries[p];
        if (value >= 0 && value < entries) { slot_entries[value] = p; }
    }
}

// Every token's x row scale and the terms of x for every entry of its column: one CTA per token, one 16-element
// block per thread (160 or 192). A block's terms are formed once and stored in each entry's row (the column's
// top_k routed entries and its shared one; a narrow entry's row is written too and never read), where the
// terms were formed once per wide entry (11 times a token at top_k 10; candidates NQ-09). The same scale and
// terms: the row's amax is exact in any order and each block's terms take the same inputs.
template <class G, int Terms>
__global__ void __launch_bounds__(G::kHidden / 16)
    x_terms_kernel(const std::uint16_t* __restrict__ x, int top_k, MoeDispatch dispatch,
                   const std::int32_t* __restrict__ slot_entries, float* __restrict__ row_scale,
                   std::uint8_t* __restrict__ plane) {
    using P                = A4Planes<G>;
    constexpr int kThreads = G::kHidden / 16;
    static_assert(kThreads % 32 == 0 && kThreads == G::kGateUpBlocks);
    __shared__ float maxima[kThreads / 32];
    __shared__ float scale;
    const int t = static_cast<int>(blockIdx.x), b = static_cast<int>(threadIdx.x);
    const std::uint16_t* block = x + static_cast<std::size_t>(t) * G::kHidden + 16 * b;
    const auto* source         = reinterpret_cast<const uint4*>(block);
    std::uint16_t v[16];
    unpack16(source[0], source[1], v);
    float amax = 0.0F;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float a = fabsf(canon::bf16_to_f32(v[j]));
        amax          = a > amax || a != a ? a : amax; // NaN propagates (the row then has no terms)
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFU, amax, offset);
        amax              = other > amax || other != other ? other : amax;
    }
    if (b % 32 == 0) { maxima[b / 32] = amax; }
    __syncthreads();
    if (b == 0) {
        float all = 0.0F;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) { all = maxima[w] > all || maxima[w] != maxima[w] ? maxima[w] : all; }
        scale        = residual_row_scale(all);
        row_scale[t] = scale;
    }
    __syncthreads();
    TermBlock<Terms> q;
    term_block(block, scale, q);
    // A masked column's slots were not dispatched (-1): no row of theirs is read.
    const auto store = [&](int p) {
        if (p < 0) { return; }
        store_terms(plane + static_cast<std::size_t>(p) * P::x_terms_row_bytes(Terms), b, P::kXCodeBytes, P::kXRowBytes, q);
    };
    for (int slot = 0; slot < top_k; ++slot) { store(slot_entries[t * top_k + slot]); }
    if (dispatch.shared_first != 0x7FFFFFFF) { store(slot_entries[dispatch.shared_first + t]); }
}

// The entry of each dispatched value and its expert's gate (= up) input scale, over the map the caller cleared to -1
// (x_slot_entries_kernel's): a CTA takes whole jobs, its threads the job's entries.
__global__ void a4_slot_rows_kernel(MoeDispatch dispatch, int entries, const ExpertScales* __restrict__ scales,
                                    std::int32_t* __restrict__ slot_entries, float* __restrict__ slot_scales) {
    const int jobs = *dispatch.job_count;
    for (int j = static_cast<int>(blockIdx.x); j < jobs; j += static_cast<int>(gridDim.x)) {
        const int expert  = dispatch.jobs[j];
        const int end     = min(entries, dispatch.offsets[expert + 1]);
        const float scale = scales[expert].input_gate;
        for (int p = dispatch.offsets[expert] + static_cast<int>(threadIdx.x); p < end; p += static_cast<int>(blockDim.x)) {
            const int value = dispatch.entries[p];
            if (value >= 0 && value < entries) {
                slot_entries[value] = p;
                slot_scales[value]  = scale;
            }
        }
    }
}

// One 16-element block of A4(x) in the plane's byte order: canon::quantize_a4_codes' codes and scale word on the
// conversion instructions, a NaN taking the canonical encoders' codes (E4M3 0x7F; E2M1 7 with its sign).
struct A4PlaneBlock {
    unsigned low, high;
    std::uint8_t scale;
};

__device__ __forceinline__ A4PlaneBlock a4_plane_block(const float (&v)[16], float amax, float input_scale) {
    const float q = canon::div_rn(amax, canon::mul_rn(6.0F, input_scale));
    A4PlaneBlock out{0, 0, q != q ? std::uint8_t{0x7F} : canon::e4m3_hw(q < 448.0F ? q : 448.0F)};
    if (canon::e4m3_scaled(out.scale) == 0) { return out; }
    const canon::A4Divisor by = canon::a4_divisor(canon::mul_rn(canon::e4m3_value(out.scale), input_scale));
    const auto pair           = [&](float a, float b) {
        unsigned codes = canon::e2m1_pair(canon::a4_quotient(a, by), canon::a4_quotient(b, by));
        if (a != a) { codes = (codes & 0xF0U) | 7U | ((canon::f32_bits(a) >> 28) & 8U); }
        if (b != b) { codes = (codes & 0x0FU) | ((7U | ((canon::f32_bits(b) >> 28) & 8U)) << 4); }
        return codes;
    };
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out.low |= pair(v[j], v[4 + j]) << (8 * j);
        out.high |= pair(v[8 + j], v[12 + j]) << (8 * j);
    }
    return out;
}

// A4(x) of every dispatched entry of a W4A4 call: one CTA per column, one 16-element block per thread, whose values and
// maximum are read once and quantized once for each input scale that follows another among the column's entries (its
// routed ones, then the shared one): once where a layer's experts share one scale (NVIDIA's and RadixArk's checkpoints),
// up to top_k times where each expert has its own (QUASAR's). The rows and their bytes are quantize_kernel's, which reads
// and quantizes each block once per wide entry. Narrow entries' rows are written too: the FP4 narrow kernels read the
// same layout, so the call needs no narrow encode.
template <class G>
__global__ void __launch_bounds__(G::kGateUpBlocks)
    a4_columns_kernel(const std::uint16_t* __restrict__ x, int top_k, MoeDispatch dispatch,
                      const std::int32_t* __restrict__ slot_entries, const float* __restrict__ slot_scales,
                      std::uint8_t* __restrict__ plane) {
    using P        = A4Planes<G>;
    const int t    = static_cast<int>(blockIdx.x), b = static_cast<int>(threadIdx.x);
    const auto* source = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(t) * G::kHidden + 16 * b);
    std::uint16_t words[16];
    unpack16(source[0], source[1], words);
    float v[16];
    float amax = 0.0F;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        v[j]          = canon::bf16_to_f32(words[j]);
        const float a = fabsf(v[j]);
        amax          = a > amax ? a : amax; // a NaN is passed over, as in quantize_a4_codes
    }
    const int position = plane_block(b);
    A4PlaneBlock q{};
    float encoded    = -1.0F; // the scale q was made with: no input scale is negative
    const auto store = [&](int value) {
        const int p = slot_entries[value];
        if (p < 0) { return; } // a masked column's slots were not dispatched: no row of theirs is read
        const float scale = slot_scales[value];
        if (scale != encoded) {
            q       = a4_plane_block(v, amax, scale);
            encoded = scale;
        }
        std::uint8_t* row                             = plane + static_cast<std::size_t>(p) * P::kXRowBytes;
        *reinterpret_cast<uint2*>(row + 8 * position) = make_uint2(q.low, q.high);
        row[P::kXCodeBytes + position]                = q.scale;
    };
    for (int slot = 0; slot < top_k; ++slot) { store(t * top_k + slot); }
    if (dispatch.shared_first != 0x7FFFFFFF) { store(dispatch.shared_first + t); }
}

// The pass's wide entries' h (BF16 rows) as terms with their row scales: one warp per entry.
template <class G, int Terms>
__global__ void __launch_bounds__(kEncodeWarps * 32)
    quantize_h_terms_kernel(MoeDispatch dispatch, const std::int32_t* __restrict__ tiles,
                       const std::int32_t* __restrict__ pass_tiles, int pass, const std::uint8_t* __restrict__ h_rows,
                       std::uint8_t* __restrict__ plane, float* __restrict__ row_scale) {
    using P               = A4Planes<G>;
    constexpr int kBlocks = G::kIntermediate / 16; // 32, 40 or 64: lane l holds block l, and l + 32 if there is one
    static_assert(kBlocks >= 32 && kBlocks <= 64);
    const int lane  = static_cast<int>(threadIdx.x) % 32;
    const int warp  = static_cast<int>(blockIdx.x) * kEncodeWarps + static_cast<int>(threadIdx.x) / 32;
    const int warps = static_cast<int>(gridDim.x) * kEncodeWarps;
    const int first_tile = pass_tiles[pass], tile_count = pass_tiles[pass + 1] - first_tile;
    for (int task = warp; task < tile_count * kTileColumns; task += warps) {
        const int tile = first_tile + task / kTileColumns, c = task % kTileColumns;
        const int job = tiles[2 * tile], column = tiles[2 * tile + 1];
        const int expert = dispatch.jobs[job];
        const int entry  = dispatch.offsets[expert] + column + c;
        if (entry >= dispatch.offsets[expert + 1]) { continue; } // warp-uniform
        const auto* source =
            reinterpret_cast<const uint4*>(h_rows + static_cast<std::size_t>(entry) * A16Planes<G>::kHRowBytes);
        const bool second  = lane + 32 < kBlocks;
        std::uint16_t v0[16] = {}, v1[16] = {};
        unpack16(source[2 * lane], source[2 * lane + 1], v0);
        if (second) { unpack16(source[2 * (lane + 32)], source[2 * (lane + 32) + 1], v1); }
        float amax = 0.0F;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float a = fabsf(canon::bf16_to_f32(v0[j])), b = fabsf(canon::bf16_to_f32(v1[j]));
            amax = a > amax || a != a ? a : amax;
            amax = b > amax || b != b ? b : amax;
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other = __shfl_xor_sync(0xFFFFFFFFU, amax, offset);
            amax              = other > amax || other != other ? other : amax;
        }
        const float rs    = residual_row_scale(amax);
        const auto* h = reinterpret_cast<const std::uint16_t*>(h_rows + static_cast<std::size_t>(entry) *
                                                                            A16Planes<G>::kHRowBytes);
        std::uint8_t* row = plane + static_cast<std::size_t>(entry) * P::h_terms_row_bytes(Terms);
        TermBlock<Terms> q;
        term_block(h + 16 * lane, rs, q);
        store_terms(row, lane, P::kHCodeBytes, P::kHTermStride, q);
        if (second) {
            term_block(h + 16 * (lane + 32), rs, q);
            store_terms(row, lane + 32, P::kHCodeBytes, P::kHTermStride, q);
        }
        if (lane == 0) { row_scale[entry] = rs; }
    }
}

// Every term's TMA maps at geometry G (unused third-term maps, at two terms, are encoded but never read).
template <class G>
Descriptors make_descriptors_terms(const std::uint8_t* x_terms_plane, const std::uint8_t* h_terms_plane, int entries,
                                   ResidualTerms terms) {
    using P         = A4Planes<G>;
    const auto rows = static_cast<std::uint64_t>(entries);
    auto* x = const_cast<std::uint8_t*>(x_terms_plane);
    auto* h = const_cast<std::uint8_t*>(h_terms_plane);
    const auto x_stride = static_cast<std::uint64_t>(P::x_terms_row_bytes(terms.x));
    const auto h_stride = static_cast<std::uint64_t>(P::h_terms_row_bytes(terms.h));
    Descriptors d{};
    const auto x_maps = [&](std::uint8_t* base, CUtensorMap& codes, CUtensorMap& scales) {
        codes  = detail::nvfp4_make_tma_2d(base, CU_TENSOR_MAP_DATA_TYPE_UINT8, P::kXCodeBytes, rows, x_stride,
                                           Schedule::kCodeRowBytes, Schedule::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_64B,
                                           "encode wide A4 residual x codes TMA");
        scales = detail::nvfp4_make_tma_2d(base + P::kXCodeBytes, CU_TENSOR_MAP_DATA_TYPE_UINT8, P::kXScaleBytes, rows,
                                           x_stride, 16, Schedule::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_NONE,
                                           "encode wide A4 residual x scales TMA");
    };
    const auto h_maps = [&](std::uint8_t* base, CUtensorMap& codes, CUtensorMap& scales) {
        codes  = detail::nvfp4_make_tma_2d(base, CU_TENSOR_MAP_DATA_TYPE_UINT8, P::kHCodeBytes, rows, h_stride,
                                           Schedule::kCodeRowBytes, Schedule::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_64B,
                                           "encode wide A4 residual h codes TMA");
        scales = detail::nvfp4_make_tma_2d(base + P::kHCodeBytes, CU_TENSOR_MAP_DATA_TYPE_UINT8, P::kHScaleMapBytes,
                                           rows, h_stride, 16, Schedule::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_NONE,
                                           "encode wide A4 residual h scales TMA");
    };
    x_maps(x, d.x_codes, d.x_scales);
    x_maps(x + P::kXRowBytes, d.x2_codes, d.x2_scales);
    x_maps(x + 2 * P::kXRowBytes, d.x3_codes, d.x3_scales);
    h_maps(h, d.h_codes, d.h_scales);
    h_maps(h + P::kHTermStride, d.h2_codes, d.h2_scales);
    h_maps(h + 2 * P::kHTermStride, d.h3_codes, d.h3_scales);
    return d;
}

} // namespace

std::size_t experts_workspace_bytes(const ExpertShape& shape, std::int32_t max_jobs, std::int32_t entries,
                                    std::int32_t columns, ExpertActivation activation, WideA16 wide_a16) {
    std::size_t bytes = offsets(shape, max_jobs, entries, columns, activation, wide_a16).end;
    // A call of at most kA16NmmaCallColumns columns may hold x limbs a wider one does not (a16_nmma_columns): callers
    // size the widest call they make, so its bytes cover the widest call that holds them too.
    if (columns > kA16NmmaCallColumns) {
        const auto narrower = static_cast<std::int32_t>(
            (static_cast<std::int64_t>(entries) * kA16NmmaCallColumns + columns - 1) / columns);
        bytes = std::max(bytes, offsets(shape, max_jobs, narrower, kA16NmmaCallColumns, activation, wide_a16).end);
    }
    return bytes;
}

ExpertsWorkspace carve_experts_workspace(void* base, const ExpertShape& shape, std::int32_t max_jobs,
                                         std::int32_t entries, std::int32_t columns, ExpertActivation activation,
                                         WideA16 wide_a16) {
    const Offsets o = offsets(shape, max_jobs, entries, columns, activation, wide_a16);
    auto* p         = static_cast<std::byte*>(base);
    ExpertsWorkspace w{};
    w.job_records = reinterpret_cast<const std::uint8_t**>(p + o.job_records);
    w.cpu_flags   = reinterpret_cast<std::int32_t*>(p + o.cpu_flags);
    w.cpu_call    = p + o.cpu_call;
    w.tiles       = reinterpret_cast<std::int32_t*>(p + o.tiles);
    w.pass_tiles  = reinterpret_cast<std::int32_t*>(p + o.pass_tiles);
    if (wide_a16 == WideA16::kLossless) {
        w.lossless = reinterpret_cast<std::uint8_t*>(p + o.lossless);
    } else if (shape == kMistral5Shape && (activation == ExpertActivation::kA4 || wide_a16 == WideA16::kA8)) {
        w.x_limbs = reinterpret_cast<std::uint8_t*>(p + o.x_limbs);
        w.h_rows = reinterpret_cast<std::uint8_t*>(p + o.h_rows);
    } else if (wide_a16 == WideA16::kBf16 || wide_a16 == WideA16::kBf16Wide) {
        w.h_rows = reinterpret_cast<std::uint8_t*>(p + o.h_rows);
        if (shape == kMistral5Shape) { w.x_terms_plane = reinterpret_cast<std::uint8_t*>(p + o.x_terms_plane); }
        if (wide_a16 == WideA16::kBf16Wide) {
            w.x_limbs  = reinterpret_cast<std::uint8_t*>(p + o.x_limbs);
            w.x_emax   = reinterpret_cast<std::int32_t*>(p + o.x_emax);
            w.narrow_h = reinterpret_cast<std::uint8_t*>(p + o.narrow_h);
            w.h_emax   = reinterpret_cast<std::int32_t*>(p + o.h_emax);
            w.job_ctas = reinterpret_cast<std::uint32_t*>(p + o.job_ctas);
        }
    } else if (activation == ExpertActivation::kA16 && residual_terms(wide_a16).x != 0) {
        w.h_rows      = reinterpret_cast<std::uint8_t*>(p + o.h_rows);
        w.x_emax      = o.has_ring || o.has_nmma ? reinterpret_cast<std::int32_t*>(p + o.x_emax) : nullptr;
        w.x_limbs     = o.has_nmma ? reinterpret_cast<std::uint8_t*>(p + o.x_limbs) : nullptr;
        w.job_ctas    = o.has_nmma ? reinterpret_cast<std::uint32_t*>(p + o.job_ctas) : nullptr;
        w.h_emax      = reinterpret_cast<std::int32_t*>(p + o.h_emax);
        w.x_terms_plane = reinterpret_cast<std::uint8_t*>(p + o.x_terms_plane);
        w.x_row_scale = reinterpret_cast<float*>(p + o.x_row_scale);
        w.x_slot_entries = reinterpret_cast<std::int32_t*>(p + o.x_slot_entries);
        w.h_terms_plane = reinterpret_cast<std::uint8_t*>(p + o.h_terms_plane);
        w.h_row_scale = reinterpret_cast<float*>(p + o.h_row_scale);
    } else if (activation == ExpertActivation::kA16) {
        w.x_limbs = reinterpret_cast<std::uint8_t*>(p + o.x_limbs);
        w.h_rows  = reinterpret_cast<std::uint8_t*>(p + o.h_rows);
        w.x_emax  = reinterpret_cast<std::int32_t*>(p + o.x_emax);
        w.h_emax  = reinterpret_cast<std::int32_t*>(p + o.h_emax);
        w.job_ctas = reinterpret_cast<std::uint32_t*>(p + o.job_ctas);
        if (shape == kMistral5Shape) { w.job_lines = reinterpret_cast<std::uint32_t*>(p + o.job_lines); }
        if (o.has_fp8_a8) { w.x_terms_plane = reinterpret_cast<std::uint8_t*>(p + o.x_terms_plane); }
    } else {
        w.h_blocks = reinterpret_cast<canon::A4Block*>(p + o.h_blocks);
        w.x_plane  = reinterpret_cast<std::uint8_t*>(p + o.x_plane);
        if (o.has_a4_columns) {
            w.x_slot_entries = reinterpret_cast<std::int32_t*>(p + o.x_slot_entries);
            w.x_slot_scales  = reinterpret_cast<float*>(p + o.x_slot_scales);
        }
        if (o.has_a4_counts) { w.job_ctas = reinterpret_cast<std::uint32_t*>(p + o.job_ctas); }
    }
    if (o.has_ring) {
        w.x_acts        = reinterpret_cast<std::uint8_t*>(p + o.x_acts);
        w.h_acts        = reinterpret_cast<std::uint8_t*>(p + o.h_acts);
        w.ring_done     = reinterpret_cast<std::uint32_t*>(p + o.ring_jobs);
        w.ring_ready    = w.ring_done + max_jobs;
        w.ring_counters = reinterpret_cast<std::uint32_t*>(p + o.ring_counters);
    }
    return w;
}

int persistent_ctas() {
    static const int ctas = [] {
        int device = 0, sms = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        return sms * Schedule::kMinBlocksPerSm;
    }();
    return ctas;
}

Call prepare(const Tensor& x, const MoeDispatch& dispatch, const MoeExpertSource& source, std::int32_t top_k,
             std::int32_t max_jobs, std::int32_t pass_jobs, const ExpertsWorkspace& workspace, Tensor& outputs,
             cudaStream_t stream, bool x_limbs_encoded, bool all_jobs) {
    if (pass_jobs <= 0 || max_jobs <= 0) { throw std::invalid_argument("offloaded_sparse_moe wide: empty passes"); }
    // Every job wide only where every entry's A4(x) is encoded (the per-column branch below) and the narrow kernels'
    // bits are the wide route's: W4A4 at Qwen4-35B-A3B's geometry, each expert's gate and up on one input scale.
    if (all_jobs && (source.activation != ExpertActivation::kA4 || !source.a4_shared_input ||
                     source.shape != kQwen4_35BShape || dispatch.shared_first != 0x7FFFFFFF)) {
        throw std::logic_error("offloaded_sparse_moe wide: every job takes the wide route only in a Qwen4-35B-A3B W4A4 "
                               "call whose experts share their gate and up input scales, with no shared job");
    }
    const int entries = outputs.ne[1];
    Call call;
    call.dispatch    = dispatch;
    call.shape       = source.shape;
    call.scales      = source.scales;
    call.lora        = source.lora;
    call.job_records = workspace.job_records;
    call.tiles       = workspace.tiles;
    call.pass_tiles  = workspace.pass_tiles;
    call.h_plane     = reinterpret_cast<std::uint8_t*>(workspace.h_blocks);
    call.outputs     = static_cast<std::uint16_t*>(outputs.data);
    call.passes      = (max_jobs + pass_jobs - 1) / pass_jobs;
    // The routed experts' mean (the rule's measurements were routed-only): a shared job's entries and job left out.
    const int shared_job  = dispatch.shared_first != 0x7FFFFFFF ? 1 : 0;
    call.mean_job_columns = (shared_job != 0 ? dispatch.shared_first : entries) / std::max(1, max_jobs - shared_job);
    if (source.wide_a16 == WideA16::kBf16) {
        // The BF16 prompt route: every job's tiles (whatever its column count), x read as given, BF16 h per entry.
        if (source.activation != ExpertActivation::kA16 || !b16_shape(source.shape)) {
            throw std::invalid_argument("offloaded_sparse_moe wide: the BF16 prompt route takes NVFP4 W4A16 banks at "
                                        "its geometries");
        }
        call.b16          = true;
        call.x_bf16       = static_cast<const std::uint16_t*>(x.data);
        call.h_rows       = workspace.h_rows;
        call.top_k        = top_k;
        call.tile_columns = b16_tile_columns(static_cast<int>(x.ne[1]));
        plan_kernel<<<1, kPlanThreads, 0, stream>>>(dispatch, source.scales, max_jobs, pass_jobs, call.passes,
                                                    call.tile_columns, true, workspace.tiles, workspace.pass_tiles);
        check_launch("plan");
        return call;
    }
    plan_kernel<<<1, kPlanThreads, 0, stream>>>(dispatch, source.scales, max_jobs, pass_jobs, call.passes, kTileColumns,
                                                all_jobs, workspace.tiles, workspace.pass_tiles);
    check_launch("plan");
    call.all_jobs = all_jobs;
    if (source.activation == ExpertActivation::kA16 && source.wide_a16 == WideA16::kA8) {
        // W4A16 on 8-bit activations: every token's codes are already in the x region (moe_experts encodes them
        // once per call for the narrow kernels too, a8_x_rows); h is encoded per pass.
        call.a8      = true;
        call.x_limbs = a8_x_rows(workspace);
        call.h_rows  = workspace.h_rows;
        call.top_k   = top_k;
        return call;
    }
    const ResidualTerms terms =
        source.activation == ExpertActivation::kA16 ? residual_terms(source.wide_a16) : ResidualTerms{};
    if (terms.x != 0) {
        // W4A16 A4 residual: every token's row scale and its x terms, stored in each of its entries' rows; h's
        // terms are formed per pass from the BF16 h the gate/up epilogue writes.
        call.a4_residual   = true;
        call.terms         = terms;
        call.h_rows        = workspace.h_rows;
        call.top_k         = top_k;
        call.x_row_scale   = workspace.x_row_scale;
        call.h_terms_plane = workspace.h_terms_plane;
        call.h_row_scale   = workspace.h_row_scale;
        Descriptors descriptors{};
        with_expert_geometry(source.shape, [&]<class G>() {
            CUDA_CHECK(cudaMemsetAsync(workspace.x_slot_entries, 0xFF, sizeof(std::int32_t) * static_cast<std::size_t>(entries),
                                       stream));
            x_slot_entries_kernel<<<persistent_ctas(), kQuantizeThreads, 0, stream>>>(dispatch, entries,
                                                                                   workspace.x_slot_entries);
            check_launch("x slot entries");
            const auto quantize_x = [&]<int Terms>() {
                x_terms_kernel<G, Terms><<<x.ne[1], G::kHidden / 16, 0, stream>>>(
                    static_cast<const std::uint16_t*>(x.data), top_k, dispatch, workspace.x_slot_entries,
                    workspace.x_row_scale, workspace.x_terms_plane);
            };
            terms.x == 3 ? quantize_x.template operator()<3>() : quantize_x.template operator()<2>();
            check_launch("quantize A4 residual x");
            descriptors = make_descriptors_terms<G>(workspace.x_terms_plane, workspace.h_terms_plane, entries, terms);
        });
#ifdef _WIN32
        call.descriptors = descriptor_staging().stage(descriptors, stream);
#else
        host_descriptors() = descriptors;
        call.descriptors   = &host_descriptors();
#endif
        return call;
    }
    if (source.activation == ExpertActivation::kA16) {
        // W4A16: every token's x limbs once (a token feeds up to top_k experts); h is encoded per pass.
        call.a16     = true;
        call.x_limbs = workspace.x_limbs;
        call.h_rows  = workspace.h_rows;
        call.x_emax  = workspace.x_emax;
        call.h_emax  = workspace.h_emax;
        call.top_k   = top_k;
        if (x_limbs_encoded) { return call; }
        with_expert_geometry(source.shape, [&]<class G>() {
            encode_x_kernel<G><<<x.ne[1], G::kHidden / 16, 0, stream>>>(static_cast<const std::uint16_t*>(x.data),
                                                                       workspace.x_limbs, workspace.x_emax);
        });
        check_launch("encode x");
        return call;
    }
    // W4A4 at a4_shape (shape_supported).
    Descriptors descriptors{};
    with_nmma_geometry(source.shape, [&]<class G>() {
        if (source.a4_shared_input && G::kHidden == Qwen4_35BExperts::kHidden &&
            G::kIntermediate == Qwen4_35BExperts::kIntermediate) {
            // A column's A4(x) for every entry of the call, narrow ones included (Call::x_all_entries).
            CUDA_CHECK(cudaMemsetAsync(workspace.x_slot_entries, 0xFF,
                                       sizeof(std::int32_t) * static_cast<std::size_t>(entries), stream));
            a4_slot_rows_kernel<<<persistent_ctas(), kQuantizeThreads, 0, stream>>>(
                dispatch, entries, source.scales, workspace.x_slot_entries, workspace.x_slot_scales);
            check_launch("A4 x slot rows");
            a4_columns_kernel<G><<<x.ne[1], G::kGateUpBlocks, 0, stream>>>(
                static_cast<const std::uint16_t*>(x.data), top_k, dispatch, workspace.x_slot_entries,
                workspace.x_slot_scales, workspace.x_plane);
            check_launch("A4 x columns");
            call.x_all_entries = true;
        } else {
            quantize_kernel<G><<<persistent_ctas() * 2, kQuantizeThreads, 0, stream>>>(
                static_cast<const std::uint16_t*>(x.data), top_k, dispatch, source.scales, workspace.tiles,
                workspace.pass_tiles, call.passes, workspace.x_plane);
        }
        check_launch("quantize");
        descriptors = make_descriptors<G>(workspace.x_plane, call.h_plane, entries);
    });
#ifdef _WIN32
    call.descriptors = descriptor_staging().stage(descriptors, stream);
#else
    host_descriptors() = descriptors;
    call.descriptors   = &host_descriptors();
#endif
    return call;
}

// The W4A4 and A4-residual grouped GEMMs on WarpTile64 schedules (the same bits) from
// kWarpTile64MinColumns columns per expert on average.
bool wide_t64(const Call& call) { return call.mean_job_columns >= kWarpTile64MinColumns; }

namespace {

// As moe_pass::with_expert_lora: the gate/up epilogues with the expert hook for a call with low-rank expert terms.
template <class Launch>
void with_lora(const Call& call, Launch&& launch) {
    call.lora.present() ? launch.template operator()<true>() : launch.template operator()<false>();
}

} // namespace

void run_pass(const Call& call, std::int32_t pass, cudaStream_t stream) {
    if (pass < 0 || pass >= call.passes) { throw std::out_of_range("offloaded_sparse_moe wide: pass out of range"); }
    if (call.b16) {
        run_pass_b16(call, pass, stream);
        return;
    }
    if (call.a8) {
        with_expert_geometry(call.shape, [&]<class G>() {
            // A call with shared-expert jobs maps entries through entry_column; a routed-only call keeps the token row.
            with_lora(call, [&]<bool kLora>() {
                const GateUpEpilogueA8<G, kLora> gate_up{call.scales, call.h_rows, call.lora, call.dispatch.entries};
                if (call.dispatch.shared_first != 0x7FFFFFFF) {
                    launch_a8<A8Matrix<G, Matrix::GateUp, true>>(call, pass, gate_up, stream);
                } else {
                    launch_a8<A8Matrix<G, Matrix::GateUp>>(call, pass, gate_up, stream);
                }
            });
            encode_h_a8_kernel<G><<<persistent_ctas(), kEncodeWarps * 32, 0, stream>>>(call.dispatch, call.tiles,
                                                                                       call.pass_tiles, pass, call.h_rows);
            check_launch("encode h a8");
            launch_a8<A8Matrix<G, Matrix::Down>>(call, pass, DownEpilogueA8<G>{call.scales, call.dispatch.entries, call.outputs},
                                                 stream);
        });
        return;
    }
    if (call.a4_residual) {
        with_expert_geometry(call.shape, [&]<class G>() {
            const auto gate_up = [&]<int Terms>() {
                with_lora(call, [&]<bool kLora>() {
                    const GateUpEpilogueResidual<G, kLora> epilogue{call.scales, call.dispatch.entries, call.x_row_scale, call.h_rows,
                                                                    call.top_k, call.dispatch.shared_first, call.lora};
                    if (wide_t64(call)) {
                        launch<Matrix::GateUp, WarpTile64<ScheduleResidual<Terms, G>>, G>(call, pass, epilogue, stream);
                    } else {
                        launch<Matrix::GateUp, ScheduleResidual<Terms, G>, G>(call, pass, epilogue, stream);
                    }
                });
            };
            const auto down = [&]<int Terms>() {
                quantize_h_terms_kernel<G, Terms><<<persistent_ctas(), kEncodeWarps * 32, 0, stream>>>(
                    call.dispatch, call.tiles, call.pass_tiles, pass, call.h_rows, call.h_terms_plane, call.h_row_scale);
                check_launch("quantize A4 residual h");
                const DownEpilogueResidual<G> epilogue{call.scales, call.dispatch.entries, call.h_row_scale, call.outputs};
                if (wide_t64(call)) {
                    launch<Matrix::Down, WarpTile64<ScheduleResidual<Terms, G>>, G>(call, pass, epilogue, stream);
                } else {
                    launch<Matrix::Down, ScheduleResidual<Terms, G>, G>(call, pass, epilogue, stream);
                }
            };
            call.terms.x == 3 ? gate_up.template operator()<3>() : gate_up.template operator()<2>();
            call.terms.h == 3 ? down.template operator()<3>() : down.template operator()<2>();
        });
        return;
    }
    if (call.a16) {
        with_expert_geometry(call.shape, [&]<class G>() {
            // A call with shared-expert jobs maps entries through entry_column; a routed-only call
            // (every Qwen3.8-Flash-Next call) keeps the plain token row.
            with_lora(call, [&]<bool kLora>() {
                if (call.dispatch.shared_first != 0x7FFFFFFF) {
                    launch_a16<A16Matrix<G, Matrix::GateUp, true>>(
                        call, pass,
                        SharedGateUpEpilogueA16<G, kLora>{call.scales, call.dispatch.entries, call.x_emax, call.h_rows,
                                                          call.top_k, call.dispatch.shared_first, call.lora},
                        stream);
                } else {
                    launch_a16<A16Matrix<G, Matrix::GateUp>>(
                        call, pass,
                        GateUpEpilogueA16<G, kLora>{call.scales, call.dispatch.entries, call.x_emax, call.h_rows, call.top_k, call.lora},
                        stream);
                }
            });
            encode_h_kernel<G><<<persistent_ctas(), kEncodeWarps * 32, 0, stream>>>(
                call.dispatch, call.tiles, call.pass_tiles, pass, call.h_rows, call.h_emax);
            check_launch("encode h");
            launch_a16<A16Matrix<G, Matrix::Down>>(
                call, pass, DownEpilogueA16<G>{call.scales, call.dispatch.entries, call.h_emax, call.outputs}, stream);
        });
        return;
    }
    // W4A4 at a4_shape: Flash-Next's instances are the qualified and timed ones; Qwen4-35B-A3B's the same schedules
    // over its 8 gate/up and 16 down 128-row blocks, 16 and 4 K tiles.
    with_nmma_geometry(call.shape, [&]<class G>() {
        const DownEpilogue<G> down{call.scales, call.dispatch.entries, call.outputs};
        const auto both = [&]<class S>() {
            with_lora(call, [&]<bool kLora>() {
                launch<Matrix::GateUp, S, G>(call, pass, GateUpEpilogue<G, kLora>{call.scales, call.h_plane, call.lora, call.dispatch.entries}, stream);
            });
            launch<Matrix::Down, S, G>(call, pass, down, stream);
        };
        if (wide_t64(call)) {
            both.template operator()<WarpTile64<Schedule>>();
            return;
        }
        // Qwen4-35B-A3B's narrower calls skip the idle 16-column MMA tiles (ScheduleA4Skip); Flash-Next's keep Schedule.
        if constexpr (G::kHidden == Qwen4_35BExperts::kHidden && G::kIntermediate == Qwen4_35BExperts::kIntermediate) {
            both.template operator()<ScheduleA4Skip>();
        } else {
            both.template operator()<Schedule>();
        }
    });
}

} // namespace infernix::ops::offloaded_moe::wide
