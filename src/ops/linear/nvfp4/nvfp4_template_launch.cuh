#pragma once

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/common/token_slices.h"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/nvfp4/nvfp4_a16_gemv.cuh"
#include "ops/linear/nvfp4/nvfp4_a16_simt.cuh"
#include "ops/linear/nvfp4/nvfp4_a16_mma.cuh"
#include "ops/linear/nvfp4/nvfp4_a16_sliced_k_mma.cuh"
#include "ops/linear/nvfp4/nvfp4_a4_mma.cuh"

#include <type_traits>

namespace infernix::ops::detail {
// The one-column kernel reading every scale where it uses it. Staged first, a block's scales hold back its codes for one trip to
// the memory: on NVIDIA's 27B the staged [16384, 5120] and [5120, 17408] read at 1,376 and 1,430 GB/s, the gate/up matrix,
// whose scales are not staged, at 1,702 (RTX 5090, plain decode, a timeline of 22 November 2026). The same products.
template <class Schedule>
struct Nvfp4DirectScales { using type = Schedule; };
template <int Warps, int Rows, int Values, int Chains, Nvfp4CodeCache Cache, int PerSm, int K, int Capacity, bool Exact>
struct Nvfp4DirectScales<Nvfp4ScheduleInstance<
    Nvfp4A16GemvSchedule<Warps, Rows, Values, Chains, Nvfp4ScaleAccess::StagedRaw, Cache, PerSm>, K, Capacity, Exact>> {
    using type = Nvfp4ScheduleInstance<Nvfp4A16GemvSchedule<Warps, Rows, Values, Chains, Nvfp4ScaleAccess::Direct, Cache, PerSm>, K,
                                       Capacity, Exact>;
};

template <class Schedule, class Output, class Epilogue, class Rows = Nvfp4IdentityRows>
void launch_nvfp4_a16_gemv(const Nvfp4A16Operands& p, Output output, Epilogue epilogue,
                           cudaStream_t stream, Rows rows = {}) {
    using Direct = typename Nvfp4DirectScales<Schedule>::type;
    if constexpr (!std::is_same_v<Direct, Schedule>) { return launch_nvfp4_a16_gemv<Direct>(p, output, epilogue, stream, rows); }
    validate_nvfp4_operands<Schedule>(p);
    if (p.tokens != 1 || p.rows % Schedule::kBlockRows || (Rows::kPaired && p.rows % 256) ||
        p.k % (32 * Schedule::kValuesPerLane))
        throw std::invalid_argument("NVFP4 GEMV requires T=1 and complete row/K tiles");
    static_assert(Schedule::kStaticK > 0, "SIMT phase specialization requires a static K instance");
    CUDA_CHECK(pdl::launch_consumer({dim3(p.rows / Schedule::kBlockRows), dim3(Schedule::kThreads), 0, stream},
                                    nvfp4_a16_gemv_kernel<Schedule, Output, Epilogue, Rows>, p.x, p.codes, p.scales,
                                    p.alpha, output, epilogue, rows, p.rows));
}

template <class Schedule, class Output, class Epilogue, class Rows = Nvfp4IdentityRows>
void launch_nvfp4_a16_simt(const Nvfp4A16Operands& p, Output output, Epilogue epilogue,
                           cudaStream_t stream, Rows rows = {}) {
    validate_nvfp4_operands<Schedule>(p);
    if (p.rows % Schedule::kBlockRows || (Rows::kPaired && p.rows % 256) ||
        p.k % (32 * Schedule::kValuesPerLane * Schedule::kWarpsPerRow) ||
        (Schedule::kTokenCapacity && p.tokens > Schedule::kTokenCapacity) ||
        (Schedule::kExactTokens && p.tokens != Schedule::kTokenCapacity))
        throw std::invalid_argument(
            "NVFP4 SIMT requires complete row/K tiles and matching token capacity");
    if constexpr (requires { Epilogue::kRowTokens; }) {
        if (p.tokens != Epilogue::kRowTokens)
            throw std::invalid_argument("NVFP4 row epilogue requires its complete token interval");
    }
    static_assert(Schedule::kStaticK > 0 && Schedule::kTokenCapacity > 0);
    const int capacity = Schedule::kTokenCapacity;
    const int blocks   = p.rows / Schedule::kBlockRows * div_up(capacity, Schedule::kBlockTokens);
    nvfp4_a16_simt_kernel<Schedule><<<blocks, Schedule::kThreads, 0, stream>>>(
        p.x, p.codes, p.scales, p.alpha, output, epilogue, rows, p.rows, p.tokens);
    CUDA_CHECK(cudaGetLastError());
}

template <class Schedule, class Output, class Epilogue, class Rows = Nvfp4IdentityRows>
void launch_nvfp4_a16_mma(const Nvfp4A16Operands& p, Output output, Epilogue epilogue,
                          cudaStream_t stream, Rows rows = {}) {
    validate_nvfp4_operands<Schedule>(p);
    if (p.rows % Schedule::kBlockRows || p.k % Schedule::kBlockK)
        throw std::invalid_argument("NVFP4 A16 MMA requires complete row/K tiles");
    for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const dim3 grid(p.rows / Schedule::kBlockRows, div_up(count, Schedule::kBlockTokens));
        const auto launch = [&]<bool Full>() {
            constexpr auto kernel = nvfp4_a16_mma_kernel<Schedule, Full, Output, Epilogue, Rows>;
            const int bytes =
                prepare_dynamic_shared<nvfp4_mma_shared_bytes<Schedule, Epilogue>, kernel, true>();
            kernel<<<grid, Schedule::kThreads, bytes, stream>>>(p.x, p.codes, p.scales, p.alpha,
                                                                output, epilogue, rows, p.rows, p.k,
                                                                offset, count);
            CUDA_CHECK(cudaGetLastError());
        };
        if (count % Schedule::kBlockTokens == 0)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    });
}

// --lora: the A16 MMA tiles' adapter instances, compiled in their own translation unit
// (src/ops/lora/nvfp4_a16_mma_lora.cu explicitly instantiates each one a projection uses). A translation unit that
// held a tile's adapter instance beside its no-adapter instance compiled the no-adapter kernel differently (the
// K=6144 output projection's and two 5,120-input tiles' schedules, 2026-11-21): launch_nvfp4_a16_mma_any keeps those
// units' no-adapter kernels the code they were.
template <class Schedule, class Output, class Epilogue, class Rows>
void launch_nvfp4_a16_mma_lora(const Nvfp4A16Operands& p, Output output, Epilogue epilogue, cudaStream_t stream,
                               Rows rows);

template <class Schedule, class Output, class Epilogue, class Rows = Nvfp4IdentityRows>
void launch_nvfp4_a16_mma_any(const Nvfp4A16Operands& p, Output output, Epilogue epilogue, cudaStream_t stream,
                              Rows rows = {}) {
    if constexpr (kLoraEpilogue<Epilogue>) {
        launch_nvfp4_a16_mma_lora<Schedule, Output, Epilogue, Rows>(p, output, epilogue, stream, rows);
    } else {
        launch_nvfp4_a16_mma<Schedule>(p, output, epilogue, stream, rows);
    }
}

// An adapter's terms are added by the kernel of one row of tiles, whose bits a kernel of several gives.
template <class Schedule>
struct Nvfp4OneRowTile;
template <int Warps, int Tokens, int PerSm, Cache X, Cache W, Nvfp4ActivationStage Stage, int Stages, int RowTiles, int WeightStages, int K,
          int Capacity, bool Exact>
struct Nvfp4OneRowTile<Nvfp4ScheduleInstance<Nvfp4A16SlicedKMmaSchedule<Warps, Tokens, PerSm, X, W, Stage, Stages, RowTiles, WeightStages>, K,
                                             Capacity, Exact>> {
    using type = Nvfp4ScheduleInstance<Nvfp4SlicedInstance<Tokens, Warps, Stages>, K, Capacity, Exact>;
};

template <class Schedule, class Output, class Epilogue, class Rows = Nvfp4IdentityRows>
void launch_nvfp4_a16_sliced_k_mma(const Nvfp4A16Operands& p, Output output, Epilogue epilogue,
                                   cudaStream_t stream, Rows rows = {}) {
    if constexpr (Schedule::kRowTiles > 1 && kLoraEpilogue<Epilogue>) {
        launch_nvfp4_a16_sliced_k_mma<typename Nvfp4OneRowTile<Schedule>::type>(p, output, epilogue, stream, rows);
    } else {
        validate_nvfp4_operands<Schedule>(p);
        constexpr int capacity =
            Schedule::kTokenCapacity ? Schedule::kTokenCapacity : Schedule::kBlockTokens;
        static_assert(capacity > 0 && capacity <= Schedule::kBlockTokens);
        if (p.rows % Schedule::kBlockRows || p.k % Schedule::kBlockK ||
            (Schedule::kExactTokens && p.tokens != capacity))
            throw std::invalid_argument(
                "NVFP4 sliced-K requires complete row/K tiles and matching tokens");
        // Static: MSVC 2022 rejects the lambda's use of an automatic constexpr local (C2326).
        static constexpr auto kernel = nvfp4_a16_sliced_k_mma_kernel<Schedule, Output, Epilogue, Rows>;
        const int bytes              = prepare_dynamic_shared<Schedule::kSharedBytes, kernel>();
        int blocks = p.rows / Schedule::kBlockRows;
        if constexpr (kNvfp4Banked<Rows>) { blocks *= rows.banks; }
        // Behind its producer: started beside it, the early blocks slowed the norm in front of an output projection and the tile
        // itself, 0.12 ms of the 27B's 13.4 ms rounds (22 December 2026).
        for_each_token_slice(p.tokens, capacity, [&](int offset, int count) {
            const dim3 grid(blocks, div_up(count, capacity));
            CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized,
                                        {grid, dim3(Schedule::kThreads), static_cast<std::size_t>(bytes), stream}, kernel, p,
                                        output, epilogue, rows, offset));
        });
    }
}

template <class Schedule, class Output, class Epilogue, class Rows = Nvfp4IdentityRows>
void launch_nvfp4_a4_mma(const Nvfp4A4Operands& p, Output output, Epilogue epilogue,
                         cudaStream_t stream, Rows rows = {},
                         pdl::Dependency dependency = pdl::Dependency::Serialized) {
    validate_nvfp4_operands<Schedule>(p);
    if (p.rows % Schedule::kBlockRows || p.k % Schedule::kBlockK ||
        p.k / Schedule::kBlockK < Schedule::kStages)
        throw std::invalid_argument(
            "NVFP4 A4 MMA requires complete row/K tiles and enough K stages");
    if (p.scale_layout != Nvfp4ScaleLayout::RowMajor)
        throw std::invalid_argument("NVFP4 A4 MMA requires row-major activation scales");
    if (p.terms != Schedule::kTerms)
        throw std::invalid_argument("NVFP4 A4 MMA: activation planes do not match the schedule");
    for_each_token_slice(p.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const dim3 grid(p.rows / Schedule::kBlockRows, div_up(count, Schedule::kBlockTokens));
        const auto launch = [&]<bool Full>() {
            constexpr auto kernel = nvfp4_a4_mma_kernel<Schedule, Full, Epilogue, Output, Rows>;
            const int bytes =
                prepare_dynamic_shared<nvfp4_mma_shared_bytes<Schedule, Epilogue>, kernel>();
            CUDA_CHECK(pdl::launch_with(
                dependency,
                {grid, dim3(Schedule::kThreads), static_cast<std::size_t>(bytes), stream}, kernel,
                p.x, p.x_scales, p.codes, p.scales, p.rows, p.k, p.code_plane, p.scale_plane,
                p.alpha, output, epilogue, rows, offset, count, p.streamed));
        };
        if (count % Schedule::kBlockTokens == 0)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    });
}
} // namespace infernix::ops::detail
