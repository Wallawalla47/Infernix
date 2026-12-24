// The products of infernix/ops/q8_g128.h whose time is the tensor cores': prompts', and from 33 columns on (65 of 8-bit inputs) a small
// matrix's, which has only as many blocks as rows / 64. A block's producer warp fills the stages with tensor-map copies while eight consumer warps multiply;
// the producer warpgroup hands its registers to them. The sums are q8_g128_tile.cuh's, as the streamed kernel's.

#include "ops/linear/q8_g128/q8_g128_tile.cuh"

#include "core/device.h"
#include "core/pdl.cuh"
#include "core/tma_descriptor_staging.cuh"
#include "ops/common/dynamic_shared.cuh"
#include "ops/common/mbarrier.cuh"
#include "ops/linear/fp8/fp8_a8_tma_mma.cuh"

#include <cuda.h>

#include <cstdint>
#include <stdexcept>

namespace infernix::ops::detail::q8_g128 {
namespace {

struct alignas(128) Descriptors {
    CUtensorMap weights, high, low; // low: of 16-bit inputs
};

#ifdef _WIN32
TmaDescriptorStaging<Descriptors>& staging() {
    static TmaDescriptorStaging<Descriptors> instance;
    return instance;
}
#endif

constexpr int kProducerThreads = 128, kConsumerRegisters = 240, kProducerRegisters = 24;

template <class T, int Limbs>
struct Ring {
    static constexpr int kThreads = T::kThreads + kProducerThreads;
    // setmaxnreg.inc waits for what the producers release: it must be enough for all the consumers.
    static constexpr int kLaunchRegisters = 65536 / kThreads / 8 * 8;
    static_assert((kConsumerRegisters - kLaunchRegisters) * T::kThreads <= (kLaunchRegisters - kProducerRegisters) * kProducerThreads);
    static constexpr int kStageBytes = (T::kRows + Limbs * T::kTokens) * kGroup; // by tensor maps
    Storage<T, Limbs> tile;
    __device__ __forceinline__ std::uint64_t* full(int stage) { return &tile.words[stage]; }
    __device__ __forceinline__ std::uint64_t* empty(int stage) { return &tile.words[T::kStages + stage]; }
};

template <class T, int Limbs, class Rows, bool InPlace>
__device__ __forceinline__ void produce(Ring<T, Limbs>& ring, const Descriptors& maps, const Matrix& w, const Q8G128Planes& x, int first, int column0, int live) {
    constexpr int S = T::kStages, kPairs = Storage<T, Limbs>::kPairs;
    const int lane = static_cast<int>(threadIdx.x) & 31, groups = w.k / kGroup;
#ifdef _WIN32
    if (lane == 0) {
        acquire_staged_tensor_map<InPlace>(&maps.weights);
        acquire_staged_tensor_map<InPlace>(&maps.high);
        if constexpr (Limbs == 2) { acquire_staged_tensor_map<InPlace>(&maps.low); }
    }
#endif
    const auto copy_weights = [&](int group) {
        const int stage = group % S;
        auto& to        = ring.tile.stages[stage];
        cta_mbarrier_wait(ring.empty(stage), 1U ^ (static_cast<unsigned>(group / S) & 1U));
        if (lane == 0) {
            auto* const full = ring.full(stage);
            cta_mbarrier_arrive_expect_tx(full, static_cast<std::uint32_t>(Ring<T, Limbs>::kStageBytes));
            fp8_tma_load(to.weights, &maps.weights, group * kGroup, first, full);
            if constexpr (Rows::kPaired) { fp8_tma_load(to.weights[T::kRows / 2], &maps.weights, group * kGroup, first + w.rows / 2, full); }
        }
        if (group % 2 == 0) {
            auto& scales = ring.tile.weight_scales[(group >> 1) % kPairs];
#pragma unroll 1
            for (int row = lane; row < T::kRows; row += 32) {
                cp_async<4>(scales[row], w.scales + static_cast<std::size_t>(Rows::template matrix_row<T>(first, row, w.rows)) * (w.k / kGroup) + group);
            }
        }
    };
    const auto copy_input = [&](int group) {
        const int stage = group % S;
        if (lane == 0) {
            auto& to         = ring.tile.stages[stage];
            auto* const full = ring.full(stage);
            fp8_tma_load(to.x[0], &maps.high, group * kGroup, column0, full);
            if constexpr (Limbs == 2) { fp8_tma_load(to.x[1], &maps.low, group * kGroup, column0, full); }
        }
#pragma unroll 1
        for (int quad = lane; quad < (live + 3) / 4; quad += 32) {
            cp_async<16>(&ring.tile.token_scales[stage][quad * 4], x.scales + static_cast<std::size_t>(group) * x.stride + column0 + quad * 4);
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" : : "r"(smem_addr(ring.full(stage))) : "memory");
    };
    // A matrix has two groups at least, and may have fewer than there are stages.
#pragma unroll 1
    for (int group = 0; group < 2; ++group) { copy_weights(group); } // which no kernel writes: before the wait for the input
#pragma unroll
    for (int group = 2; group < S; ++group) {
        if (group < groups) { copy_weights(group); }
    }
    pdl::enter_streaming();
#pragma unroll 1
    for (int group = 0; group < 2; ++group) { copy_input(group); }
#pragma unroll
    for (int group = 2; group < S; ++group) {
        if (group < groups) { copy_input(group); }
    }
#pragma unroll 1
    for (int group = S; group < groups; ++group) {
        copy_weights(group);
        copy_input(group);
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
}

// Block (c, b): columns [c Tokens, ...) and row tile b: blocks beside each other share their rows, which stay in L2 for them.
template <class T, int Limbs, class Rows, class Finish, bool InPlace>
__global__ __launch_bounds__(Ring<T, Limbs>::kThreads, 1) void ring_kernel(
#ifdef _WIN32
    const __grid_constant__ TmaDescriptorParameter<Descriptors, InPlace> maps_pointer,
#else
    const __grid_constant__ Descriptors maps,
#endif
    Matrix w, Q8G128Planes x, int columns, Finish finish) {
#ifdef _WIN32
    const Descriptors& maps = *maps_pointer;
#endif
    extern __shared__ __align__(1024) unsigned char q8_g128_ring_shared[];
    auto& ring      = *reinterpret_cast<Ring<T, Limbs>*>(q8_g128_ring_shared);
    constexpr int S = T::kStages;
    if (threadIdx.x == 0) {
        if ((smem_addr(q8_g128_ring_shared) & 1023U) != 0) { __trap(); } // the maps' swizzle follows the address
#pragma unroll
        for (int stage = 0; stage < S; ++stage) {
            cta_mbarrier_init(ring.full(stage), 33); // the tensor maps' arrival and the producer warp's copies'
            cta_mbarrier_init(ring.empty(stage), T::kWarps);
        }
        cta_mbarrier_fence_init();
    }
    __syncthreads();
    const int first   = Rows::template first<T>(static_cast<int>(blockIdx.y));
    const int column0 = static_cast<int>(blockIdx.x) * T::kTokens, live = min(T::kTokens, columns - column0);
    if (static_cast<int>(threadIdx.x) >= T::kThreads) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" : : "n"(kProducerRegisters) : "memory");
        if (static_cast<int>(threadIdx.x) < T::kThreads + 32) {
            produce<T, Limbs, Rows, InPlace>(ring, maps, w, x, first, column0, live);
        } else {
            pdl::enter_streaming();
        }
        return;
    }
    pdl::enter_streaming();
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" : : "n"(kConsumerRegisters) : "memory");
    const int lane = static_cast<int>(threadIdx.x) & 31, groups = w.k / kGroup;
    Sums<T> sums = {};
#pragma unroll 1
    for (int group = 0; group < groups; ++group) {
        const int stage = group % S;
        cta_mbarrier_wait(ring.full(stage), static_cast<unsigned>(group / S) & 1U);
        add_group<T, Limbs, Rows>(sums, ring.tile, stage, group, [&] {
            fence_reads_before_async_refill();
            __syncwarp();
            if (lane == 0) { cta_mbarrier_arrive(ring.empty(stage)); }
        });
    }
    pdl::trigger_dependents();
    __syncthreads(); // the producers have left: every consumer is done with the stages, which the finish reuses
    finish.template operator()<T, Limbs>(sums, ring.tile, first, column0, live);
}

template <class T, int Limbs, class Rows, class Finish>
void launch(const Matrix& w, const Q8G128Planes& x, int columns, const Finish& finish, cudaStream_t stream) {
    constexpr int kRowBlock = Rows::kPaired ? T::kRows / 2 : T::kRows;
    if (w.rows % T::kRows != 0) { throw std::invalid_argument("q8_g128: a prompt call takes whole tiles of rows"); }
    Descriptors maps{};
    maps.weights = fp8_tma_map(w.codes, w.rows, w.k, kRowBlock, kGroup);
    maps.high    = fp8_tma_map(reinterpret_cast<const std::uint8_t*>(x.high), columns, w.k, T::kTokens, kGroup);
    if constexpr (Limbs == 2) { maps.low = fp8_tma_map(x.low, columns, w.k, T::kTokens, kGroup); }
    const dim3 grid(static_cast<unsigned>(div_up(columns, T::kTokens)), static_cast<unsigned>(w.rows / T::kRows));
    const auto run = [&]<bool InPlace>(std::bool_constant<InPlace>, const auto& parameter) {
        static constexpr auto kernel = ring_kernel<T, Limbs, Rows, Finish, InPlace>;
        static_assert(sizeof(Ring<T, Limbs>) <= kSharedLimit);
        const auto bytes = static_cast<std::size_t>(reserve_dynamic_shared<kernel, static_cast<int>(sizeof(Ring<T, Limbs>))>());
        CUDA_CHECK(pdl::launch_consumer({grid, dim3(Ring<T, Limbs>::kThreads), bytes, stream}, kernel, parameter, w, x, columns, finish));
    };
#ifdef _WIN32
    with_tma_descriptor_parameter(staging(), maps, stream, run);
#else
    run(std::false_type{}, maps);
#endif
}

template <int Limbs>
void linear(const Matrix& w, const Q8G128Planes& x, int columns, const StoreFinish& finish, cudaStream_t stream) {
    if (columns > 128 && w.rows % 128 == 0) { return launch<Tile<128, 128, 64, 32, Limbs == 2 ? 2 : 3>, Limbs, PlainRows>(w, x, columns, finish, stream); }
    if (columns > 64) { return launch<Tile<64, 128, 32, 32, Limbs == 2 ? 2 : 3>, Limbs, PlainRows>(w, x, columns, finish, stream); }
    if constexpr (Limbs == 2) { launch<Tile<64, 64, 16, 32, 4>, Limbs, PlainRows>(w, x, columns, finish, stream); }
}

} // namespace

void launch_ring_linear(const Matrix& w, const Q8G128Planes& x, int limbs, int columns, const StoreFinish& finish, cudaStream_t stream) {
    limbs == 2 ? linear<2>(w, x, columns, finish, stream) : linear<1>(w, x, columns, finish, stream);
}

void launch_ring_swiglu(const Matrix& w, const Q8G128Planes& x, int limbs, int columns, const SwiGluFinish& finish, cudaStream_t stream) {
    limbs == 2 ? launch<Tile<256, 64, 64, 32, 2>, 2, PairedRows>(w, x, columns, finish, stream)
               : launch<Tile<256, 64, 64, 32, 2>, 1, PairedRows>(w, x, columns, finish, stream);
}

} // namespace infernix::ops::detail::q8_g128
