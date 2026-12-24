// infernix/ops/q8_g128.h: the encoder, the products whose time is the matrix's reading, and the choice between them and those of the
// kernel with a copying warp (q8_g128_ring.cu).
//
// A tile takes all of a call's columns and reads its rows once. Its K loop holds stages of 128 inputs, copied by every thread: the next
// ones are on their way while the warps multiply one. A small matrix has fewer blocks than the GPU has SMs, so its tiles need more of them
// for the memory to be busy (2026-12-23, 6,656 x 19,968, one column: 101 us with three, 91 us with eight).

#include "infernix/ops/q8_g128.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/dynamic_shared.cuh"
#include "ops/linear/q8_g128/q8_g128_tile.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace detail::q8_g128 {
namespace {

constexpr int kStreamedColumns = 128; // the most of a launch
constexpr int kGatedStreamed = 64; // the most of the gated product's before it goes to the ring
constexpr int small_streamed(int limbs) { return limbs == 2 ? 32 : 64; } // and of a small matrix's

// A CTA a column.
template <int Limbs>
__global__ __launch_bounds__(256) void encode_kernel(const __nv_bfloat16* __restrict__ x, int k, Q8G128Planes planes) {
    pdl::enter();
    const int column = static_cast<int>(blockIdx.x), lane = static_cast<int>(threadIdx.x) & 31;
    const auto* from = x + static_cast<std::size_t>(column) * k;
    for (int group = static_cast<int>(threadIdx.x) >> 5; group < k / kGroup; group += 8) {
        q8_g128_encode_group<Limbs>(load_vec<uint2>(from + group * kGroup + lane * 4), column, group, k, planes);
    }
}

template <class T, int Limbs, class Rows>
__device__ __forceinline__ void copy_weights(const Matrix& w, Storage<T, Limbs>& shared, int group, int first, std::uint64_t policy) {
    auto& to = shared.stages[group % T::kStages];
    for (int item = static_cast<int>(threadIdx.x); item < T::kRows * 8; item += T::kThreads) {
        const int row = item >> 3, chunk = item & 7, from = min(Rows::template matrix_row<T>(first, row, w.rows), w.rows - 1);
        cp_async_hint<16, Cache::cg>(&to.weights[row][shared.byte(row, chunk)],
                                     w.codes + static_cast<std::size_t>(from) * w.k + group * kGroup + chunk * 16, policy);
    }
    if (group % 2 != 0) { return; }
    auto& scales = shared.weight_scales[(group >> 1) % Storage<T, Limbs>::kPairs];
    for (int row = static_cast<int>(threadIdx.x); row < T::kRows; row += T::kThreads) {
        const int from = min(Rows::template matrix_row<T>(first, row, w.rows), w.rows - 1);
        cp_async_hint<4>(scales[row], w.scales + static_cast<std::size_t>(from) * (w.k / kGroup) + group, policy);
    }
}

// The columns past the call's are left as they are: a column feeds its own sums alone, which nothing stores.
template <class T, int Limbs>
__device__ __forceinline__ void copy_input(const Q8G128Planes& x, int k, Storage<T, Limbs>& shared, int group, int column0, int live) {
    auto& to = shared.stages[group % T::kStages];
#pragma unroll
    for (int limb = 0; limb < Limbs; ++limb) {
        const auto* plane = limb == 0 ? reinterpret_cast<const std::uint8_t*>(x.high) : x.low;
        for (int item = static_cast<int>(threadIdx.x); item < live * 8; item += T::kThreads) {
            const int token = item >> 3, chunk = item & 7;
            cp_async<16>(&to.x[limb][token][shared.byte(token, chunk)],
                         plane + static_cast<std::size_t>(column0 + token) * k + group * kGroup + chunk * 16);
        }
    }
    for (int quad = static_cast<int>(threadIdx.x); quad < (live + 3) / 4; quad += T::kThreads) {
        cp_async<16>(&shared.token_scales[group % T::kStages][quad * 4], x.scales + static_cast<std::size_t>(group) * x.stride + column0 + quad * 4);
    }
}

// Block (c, b): columns [c Tokens, ...) and the row tiles b, b + gridDim.y, ... Blocks beside each other share their rows, so a matrix
// larger than L2 is read once for all of a call's column tiles.
template <class T, int PerSm, int Limbs, class Rows, class Finish>
__global__ __launch_bounds__(T::kThreads, PerSm) void streamed_kernel(Matrix w, Q8G128Planes x, int columns, Finish finish) {
    extern __shared__ __align__(1024) unsigned char q8_g128_shared[];
    auto& shared        = *reinterpret_cast<Storage<T, Limbs>*>(q8_g128_shared);
    constexpr int S     = T::kStages;
    const int groups    = w.k / kGroup;
    const int blocks    = div_up(w.rows, T::kRows);
    const int column0   = static_cast<int>(blockIdx.x) * T::kTokens, live = min(T::kTokens, columns - column0);
    const auto policy   = l2_weight_policy(w.streamed);
    constexpr bool Best = requires { finish.args.best; };
    if constexpr (Best) {
        static_assert(Limbs == 2 && T::kTokens <= T::kThreads); // a word and a thread a column
        if (static_cast<int>(threadIdx.x) < T::kTokens) { shared.words[threadIdx.x] = 0; }
    }
    // A matrix has two groups at least, and may have fewer than there are stages: those stay empty, their commits counted by the waits.
    const auto first_weights = [&](int first) {
#pragma unroll
        for (int group = 0; group < S; ++group) {
            if (group < 2 || group < groups) { copy_weights<T, Limbs, Rows>(w, shared, group, first, policy); }
            cp_commit();
        }
    };
    const int mine = static_cast<int>(blockIdx.y);
    first_weights(Rows::template first<T>(mine)); // which no kernel writes: before the wait for the input, and nothing else is
    pdl::enter_streaming();
#pragma unroll 1
    for (int block = mine; block < blocks; block += static_cast<int>(gridDim.y)) {
        const int first = Rows::template first<T>(block);
        if (block != mine) {
            __syncthreads(); // the finish before this block has read its stages
            first_weights(first);
        }
#pragma unroll
        for (int group = 0; group < S; ++group) {
            if (group < 2 || group < groups) { copy_input<T, Limbs>(x, w.k, shared, group, column0, live); }
            cp_commit();
        }
        Sums<T> sums = {};
#pragma unroll 1
        for (int group = 0; group < groups; ++group) {
            cp_wait<S - 1>(); // the copies end in order: all of this stage's
            __syncthreads();
            add_group<T, Limbs, Rows>(sums, shared, group % S, group, [] {});
            __syncthreads();
            if (group + S < groups) {
                copy_input<T, Limbs>(x, w.k, shared, group + S, column0, live);
                copy_weights<T, Limbs, Rows>(w, shared, group + S, first, policy);
            }
            cp_commit();
        }
        if (block + static_cast<int>(gridDim.y) >= blocks) { pdl::trigger_dependents(); }
        finish.template operator()<T, Limbs>(sums, shared, first, column0, live);
    }
    if constexpr (Best) {
        __syncthreads();
        if (finish.args.columns != nullptr && static_cast<int>(threadIdx.x) < live) {
            finish.args.best[static_cast<std::size_t>(blockIdx.y) * columns + threadIdx.x] = shared.words[threadIdx.x];
        }
    }
}

template <class T, int PerSm, int Limbs, class Rows, class Finish>
void launch(const Matrix& w, const Q8G128Planes& x, int columns, const Finish& finish, int row_blocks, cudaStream_t stream) {
    static constexpr auto kernel = streamed_kernel<T, PerSm, Limbs, Rows, Finish>;
    static_assert(sizeof(Storage<T, Limbs>) <= kSharedLimit);
    const int bytes = reserve_dynamic_shared<kernel, static_cast<int>(sizeof(Storage<T, Limbs>))>();
    const dim3 grid(static_cast<unsigned>(div_up(columns, T::kTokens)), static_cast<unsigned>(row_blocks));
    CUDA_CHECK(pdl::launch_consumer({grid, dim3(T::kThreads), static_cast<std::size_t>(bytes), stream}, kernel, w, x, columns, finish));
}

// A tile that holds all the columns.
template <int Limbs>
void streamed_linear(const Matrix& w, const Q8G128Planes& x, int columns, const StoreFinish& finish, cudaStream_t stream) {
    const auto with = [&]<class T, int PerSm>() { launch<T, PerSm, Limbs, PlainRows>(w, x, columns, finish, div_up(w.rows, T::kRows), stream); };
    if (!w.small()) {
        if (columns <= 8) { return with.template operator()<Tile<128, 8, 32, 8, 2>, 2>(); }
        if (columns <= 16) { return with.template operator()<Tile<128, 16, 32, 16, 2>, 2>(); }
        if (columns <= 32) { return with.template operator()<Tile<128, 32, 32, 32, 3>, 1>(); }
        if (columns <= 64) { return with.template operator()<Tile<128, 64, 64, 32, 3>, 1>(); }
        return with.template operator()<Tile<128, 128, 64, 32, 2>, 1>();
    }
    if (columns <= 8) { return with.template operator()<Tile<64, 8, 16, 8, 8>, 1>(); }
    if (columns <= 16) { return with.template operator()<Tile<64, 16, 16, 16, 8>, 1>(); }
    if (columns <= 32) { return with.template operator()<Tile<64, 32, 32, 16, 3>, 2>(); }
    if constexpr (Limbs == 1) { with.template operator()<Tile<64, 64, 32, 32, 3>, 1>(); }
}

template <int Limbs>
void streamed_swiglu(const Matrix& w, const Q8G128Planes& x, int columns, const SwiGluFinish& finish, cudaStream_t stream) {
    const auto with = [&]<class T>() { launch<T, 1, Limbs, PairedRows>(w, x, columns, finish, w.rows / T::kRows, stream); };
    if (columns <= 8) { return with.template operator()<Tile<256, 8, 64, 8, 2>>(); }
    if (columns <= 16) { return with.template operator()<Tile<256, 16, 64, 16, 2>>(); }
    if (columns <= 32) { return with.template operator()<Tile<256, 32, 64, 32, 2>>(); }
    with.template operator()<Tile<256, 64, 64, 32, 2>>();
}

template <class T, int PerSm>
void launch_head(const Matrix& w, const Q8G128Planes& x, int columns, const HeadFinish& finish, HeadWinner* winners, cudaStream_t stream) {
    // As many blocks as stay on the SMs, each over its share of the row tiles.
    static const int resident = [] {
        int device = 0, sms = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        return std::min(PerSm * sms, kHeadBlocks);
    }();
    const int blocks = std::min(div_up(w.rows, T::kRows), resident);
    launch<T, PerSm, 2, PlainRows>(w, x, columns, finish, blocks, stream);
    if (winners != nullptr) {
        rg16_winner_kernel<><<<columns, kRg16WinnerThreads, 0, stream>>>(finish.args.best, blocks, columns, winners);
        CUDA_CHECK(cudaGetLastError());
    }
}

[[noreturn]] void refuse(const char* what) { throw std::invalid_argument(std::string("q8_g128: ") + what); }

bool aligned(const void* p, std::size_t bytes) { return p != nullptr && reinterpret_cast<std::uintptr_t>(p) % bytes == 0; }

int limbs(Q8G128Input input) { return input == Q8G128Input::Bits16 ? 2 : 1; }

Matrix matrix(const Weight& w) {
    if (w.qtype != QType::Q8_G128_FP16 || w.layout != QuantLayout::RowSplit || w.n <= 0 || w.n % 64 != 0 || w.k <= 0 || w.k % 256 != 0 ||
        !aligned(w.qdata, 16) || !aligned(w.scales, 16)) {
        refuse("a Q8_G128_FP16 matrix [N, K] in rows, N a multiple of 64 and K of 256");
    }
    return {static_cast<const std::uint8_t*>(w.qdata), static_cast<const std::uint16_t*>(w.scales), w.n, w.k, w.streamed};
}

void check(const Q8G128Planes& x, int columns, int count) {
    if (columns <= 0 || !aligned(x.high, 16) || (count == 2) != (x.low != nullptr) || (count == 2 && !aligned(x.low, 16)) || !aligned(x.scales, 16) ||
        x.stride % 16 != 0 || x.stride < columns) {
        refuse("the input's planes");
    }
}

} // namespace
} // namespace detail::q8_g128

namespace impl = detail::q8_g128;

namespace {

template <class Arena>
Q8G128Planes carve(Arena& arena, std::int32_t input_rows, std::int32_t columns, Q8G128Input input) {
    if (input_rows <= 0 || input_rows % 256 != 0 || columns <= 0) { throw std::invalid_argument("q8_g128: planes of whole pairs of groups"); }
    const auto take = [&](std::size_t bytes) { return arena.alloc_bytes((bytes + 255) / 256 * 256, 256).data; };
    Q8G128Planes out;
    out.stride              = (columns + 15) / 16 * 16;
    const std::size_t plane = static_cast<std::size_t>(input_rows) * columns;
    out.high                = static_cast<std::int8_t*>(take(plane));
    if (input == Q8G128Input::Bits16) { out.low = static_cast<std::uint8_t*>(take(plane)); }
    out.scales = static_cast<float*>(take(sizeof(float) * (input_rows / impl::kGroup) * out.stride));
    return out;
}

template <class Arena>
unsigned long long* carve_best(Arena& arena, std::int32_t columns) {
    const std::size_t bytes = sizeof(unsigned long long) * impl::kHeadBlocks * static_cast<std::size_t>(std::min(columns, impl::kStreamedColumns));
    return static_cast<unsigned long long*>(arena.alloc_bytes((bytes + 255) / 256 * 256, 256).data);
}

// Columns [first, ...) of planes.
Q8G128Planes from_column(const Q8G128Planes& x, int first, int k) {
    Q8G128Planes out = x;
    const auto at    = static_cast<std::size_t>(first) * k;
    out.high += at;
    if (out.low != nullptr) { out.low += at; }
    out.scales += first; // a multiple of 16: the copies' alignment stays
    return out;
}

} // namespace

std::size_t q8_g128_planes_bytes(std::int32_t input_rows, std::int32_t columns, Q8G128Input input) {
    WorkspaceLayoutBuilder layout;
    (void)carve(layout, input_rows, columns, input);
    return layout.peak_bytes(1);
}

Q8G128Planes q8_g128_planes(WorkspaceArena& workspace, std::int32_t input_rows, std::int32_t columns, Q8G128Input input) {
    return carve(workspace, input_rows, columns, input);
}

void q8_g128_encode(const Tensor& x, const Q8G128Planes& planes, Q8G128Input input, cudaStream_t stream) {
    const int k = x.ne[0], columns = x.ne[1];
    if (x.dtype != DType::BF16 || !x.is_contiguous() || k <= 0 || k % 256 != 0 || x.ne[2] != 1 || x.ne[3] != 1 || !impl::aligned(x.data, 8)) {
        impl::refuse("BF16 columns of a multiple of 256 values");
    }
    impl::check(planes, columns, impl::limbs(input));
    const auto kernel = input == Q8G128Input::Bits16 ? impl::encode_kernel<2> : impl::encode_kernel<1>;
    CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<unsigned>(columns)), dim3(256), 0, stream}, kernel, static_cast<const __nv_bfloat16*>(x.data), k, planes));
}

void q8_g128_linear(const Q8G128Planes& x, Q8G128Input input, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const auto w      = impl::matrix(weight);
    const int columns = out.ne[1];
    const bool fp32   = out.dtype == DType::FP32;
    if ((!fp32 && out.dtype != DType::BF16) || (fp32 && input != Q8G128Input::Bits16) || !out.is_contiguous() || out.ne[0] != w.rows || out.ne[2] != 1 ||
        out.ne[3] != 1 || !impl::aligned(out.data, 16)) {
        impl::refuse("contiguous BF16 (or, of 16-bit inputs, FP32) outputs");
    }
    impl::check(x, columns, impl::limbs(input));
    const impl::StoreFinish finish{out.data, w.rows, fp32};
    if (w.small() ? columns > impl::small_streamed(impl::limbs(input)) : columns > impl::kStreamedColumns && w.rows % 128 == 0) {
        return impl::launch_ring_linear(w, x, impl::limbs(input), columns, finish, stream);
    }
    for (int first = 0; first < columns; first += impl::kStreamedColumns) {
        const int count      = std::min(columns - first, impl::kStreamedColumns);
        impl::StoreFinish to = finish;
        to.out               = static_cast<std::byte*>(out.data) + static_cast<std::size_t>(first) * w.rows * (fp32 ? 4 : 2);
        const auto part      = from_column(x, first, w.k);
        input == Q8G128Input::Bits16 ? impl::streamed_linear<2>(w, part, count, to, stream) : impl::streamed_linear<1>(w, part, count, to, stream);
    }
}

void q8_g128_swiglu(const Q8G128Planes& x, std::int32_t columns, Q8G128Input input, const Weight& gate_up, const Q8G128Planes& product,
                    cudaStream_t stream) {
    const auto w    = impl::matrix(gate_up);
    const int count = impl::limbs(input);
    if (w.rows % 256 != 0) { impl::refuse("gate and up of a multiple of 128 rows each"); }
    impl::check(x, columns, count);
    impl::check(product, columns, count);
    const impl::SwiGluFinish finish{product, w.rows / 2};
    if (columns > impl::kGatedStreamed) { return impl::launch_ring_swiglu(w, x, count, columns, finish, stream); }
    count == 2 ? impl::streamed_swiglu<2>(w, x, columns, finish, stream) : impl::streamed_swiglu<1>(w, x, columns, finish, stream);
}

std::size_t q8_g128_head_workspace_bytes(std::int32_t columns) {
    if (columns <= 0) { throw std::invalid_argument("q8_g128: an empty head call"); }
    WorkspaceLayoutBuilder layout;
    (void)carve_best(layout, columns);
    return layout.peak_bytes(1);
}

void q8_g128_head(const Q8G128Planes& x, const Weight& weight, const HeadCap& cap, const HeadColumn* columns, Tensor& logits, HeadWinner* winners,
                  WorkspaceArena& workspace, cudaStream_t stream) {
    const auto w    = impl::matrix(weight);
    const int total = logits.ne[1];
    if (logits.dtype != DType::FP32 || !logits.is_contiguous() || logits.ne[0] != w.rows || logits.ne[2] != 1 || logits.ne[3] != 1 ||
        !impl::aligned(logits.data, 16) || (columns == nullptr) != (winners == nullptr) || !std::isfinite(cap.multiplier) || !(cap.cap > 0.F) ||
        !std::isfinite(cap.cap)) {
        impl::refuse("FP32 logits [N, T], requests with their winners, a finite multiplier and a positive cap");
    }
    impl::check(x, total, 2);
    auto scope       = workspace.scope();
    auto* const best = carve_best(workspace, total);
    for (int first = 0; first < total; first += impl::kStreamedColumns) {
        const int count = std::min(total - first, impl::kStreamedColumns);
        const auto part = from_column(x, first, w.k);
        const impl::HeadFinish finish{static_cast<float*>(logits.data) + static_cast<std::size_t>(first) * w.rows, w.rows,
                                      {cap, columns == nullptr ? nullptr : columns + first, best}};
        HeadWinner* const to = winners == nullptr ? nullptr : winners + first;
        if (count <= 8) {
            impl::launch_head<impl::Tile<128, 8, 32, 8, 2>, 2>(w, part, count, finish, to, stream);
        } else if (count <= 16) {
            impl::launch_head<impl::Tile<128, 16, 32, 16, 2>, 2>(w, part, count, finish, to, stream);
        } else if (count <= 32) {
            impl::launch_head<impl::Tile<128, 32, 32, 32, 3>, 1>(w, part, count, finish, to, stream);
        } else if (count <= 64) {
            impl::launch_head<impl::Tile<128, 64, 64, 32, 3>, 1>(w, part, count, finish, to, stream);
        } else {
            impl::launch_head<impl::Tile<128, 128, 64, 32, 2>, 1>(w, part, count, finish, to, stream);
        }
    }
}

} // namespace infernix::ops
