#include "core/weight.h"
#include "ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_kernels.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/common/rowsplit_grouped_mma.cuh"
#include "ops/common/rowsplit_grouped_ring.cuh"
#include "ops/linear/common/rowsplit_ring_linear.cuh"
#include "ops/common/token_slices.h"

#include <cstdint>
#include <initializer_list>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

// The logical rows of the three jobs (q/k, value, z) in the term's single-parent order.
constexpr std::int32_t kQkBase    = 0;
constexpr std::int32_t kValueBase = 4096;
constexpr std::int32_t kZBase     = 10240;

RowSplitGroupedMmaJob make_job(const Weight& weight, std::int32_t weight_row_offset,
                               std::int32_t rows, Tensor& out, std::int32_t output_row_offset) {
    const std::int64_t groups = weight.padded_shape[1] / weight.group;
    const auto* codes         = static_cast<const std::uint8_t*>(weight.qdata) +
                        static_cast<std::int64_t>(weight_row_offset) * groups * 32;
    const auto* high   = weight.qtype == QType::Q5_G64_FP16
                             ? static_cast<const std::uint8_t*>(weight.qhigh) +
                                 static_cast<std::int64_t>(weight_row_offset) * groups * 8
                             : nullptr;
    const auto* scales = static_cast<const std::uint8_t*>(weight.scales) +
                         static_cast<std::int64_t>(weight_row_offset) * groups * 2;
    return RowSplitGroupedMmaJob{
        codes,
        high,
        scales,
        static_cast<__nv_bfloat16*>(out.data),
        rows,
        out.ne[0],
        output_row_offset,
        weight.qtype == QType::Q5_G64_FP16,
    };
}

// Calls launch(term) with LoraNone, or with the term of the rank's class from column `begin` (a token slice's first
// column) whose jobs start at the logical rows `bases`.
template <class Launch>
void with_grouped_lora(const LoraAddend* lora, std::int32_t begin, std::initializer_list<std::int32_t> bases,
                       Launch&& launch) {
    if (lora == nullptr || !lora->present()) {
        launch(LoraNone{});
        return;
    }
    const auto with_class = [&]<class Term, class Addend>() {
        Term term;
        term.addend = lora_device_addend<Addend>(lora_columns_from(*lora, begin));
        int j       = 0;
        for (const std::int32_t base : bases) { term.row_base[j++] = base; }
        launch(term);
    };
    if (lora_split(*lora)) {
        with_class.template operator()<RowSplitGroupedLoraSplit, LoraDeviceAddendSplit>();
    } else if (lora_narrow(*lora)) {
        with_class.template operator()<RowSplitGroupedLora, LoraDeviceAddend>();
    } else {
        with_class.template operator()<RowSplitGroupedLoraWide, LoraDeviceAddendWide>();
    }
}

template <class Schedule>
void launch_slice(bool full, const Tensor& x, const Weight& qk_weight, const Weight& value_z_weight,
                  Tensor& qkv, Tensor& z, cudaStream_t stream, const LoraAddend* lora, std::int32_t begin) {
    constexpr std::int32_t kValueRows = 6144;
    const RowSplitGroupedMmaJob qk    = make_job(qk_weight, 0, qk_weight.n, qkv, 0);
    const RowSplitGroupedMmaJob value = make_job(value_z_weight, 0, kValueRows, qkv, qk_weight.n);
    const RowSplitGroupedMmaJob output_gate =
        make_job(value_z_weight, kValueRows, kValueRows, z, 0);
    RowSplitGroupedMmaJob empty{};
    const int tiles = div_up(qk.n, Schedule::BM) + div_up(value.n, Schedule::BM) +
                      div_up(output_gate.n, Schedule::BM);
    const int cols = x.ne[1];
    const dim3 grid(static_cast<unsigned>(tiles),
                    static_cast<unsigned>(div_up(cols, Schedule::BN)));

    with_grouped_lora(lora, begin, {kQkBase, kValueBase, kZBase}, [&](auto term) {
        using Term = decltype(term);
        if (full) {
            rowsplit_grouped_mma_kernel<Schedule, true, RowSplitGroupedMmaCodec::Mixed, 4, Term>
                <<<grid, Schedule::THREADS, 0, stream>>>(static_cast<const __nv_bfloat16*>(x.data), qk,
                                                         value, output_gate, empty, x.ne[0], cols,
                                                         x.ne[0], term);
        } else {
            rowsplit_grouped_mma_kernel<Schedule, false, RowSplitGroupedMmaCodec::Mixed, 4, Term>
                <<<grid, Schedule::THREADS, 0, stream>>>(static_cast<const __nv_bfloat16*>(x.data), qk,
                                                         value, output_gate, empty, x.ne[0], cols,
                                                         x.ne[0], term);
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

// The wide route: the three jobs on the staging ring (ops/common/rowsplit_grouped_ring.cuh). A full launch reads no bounds:
// whole token tiles and whole row tiles of every job.
void launch_ring(const Tensor& x, const Weight& qk_weight, const Weight& value_z_weight, Tensor& qkv, Tensor& z,
                 cudaStream_t stream, const LoraAddend* lora) {
    using Tile = RowSplitRingTile128;
    using Ring = RowSplitRing<Tile, kRowSplitRingStages, kRowSplitRingProducerWarps>;
    constexpr std::int32_t kValueRows = 6144;
    for_each_token_slice(x.ne[1], Tile::BN, [&](std::int32_t offset, std::int32_t count) {
        const Tensor x_slice = x.slice(1, offset, count);
        Tensor qkv_slice     = qkv.slice(1, offset, count);
        Tensor z_slice       = z.slice(1, offset, count);
        const RowSplitGroupedMmaJob qk    = make_job(qk_weight, 0, qk_weight.n, qkv_slice, 0);
        const RowSplitGroupedMmaJob value = make_job(value_z_weight, 0, kValueRows, qkv_slice, qk_weight.n);
        const RowSplitGroupedMmaJob gate  = make_job(value_z_weight, kValueRows, kValueRows, z_slice, 0);
        const RowSplitGroupedMmaJob empty{};
        const dim3 grid(static_cast<unsigned>(div_up(qk.n, Tile::BM) + div_up(value.n, Tile::BM) +
                                              div_up(gate.n, Tile::BM)),
                        static_cast<unsigned>(div_up(count, Tile::BN)));
        const bool full = count % Tile::BN == 0 && qk.n % Tile::BM == 0 && kValueRows % Tile::BM == 0;
        with_grouped_lora(lora, offset, {kQkBase, kValueBase, kZBase}, [&](auto term) {
            using Term        = decltype(term);
            const auto launch = [&]<bool Full>() {
                constexpr auto kernel = rowsplit_grouped_ring_kernel<Tile, kRowSplitRingStages,
                                                                     kRowSplitRingProducerWarps, Full, 4, Term>;
                kernel<<<grid, Ring::kThreads, reserve_dynamic_shared<kernel, Ring::kSharedBytes>(), stream>>>(
                    static_cast<const __nv_bfloat16*>(x_slice.data), qk, value, gate, empty, x.ne[0], count, x.ne[0],
                    term);
                CUDA_CHECK(cudaGetLastError());
            };
            if (full) {
                launch.template operator()<true>();
            } else {
                launch.template operator()<false>();
            }
        });
    });
}

template <class Schedule>
void launch_grouped(const Tensor& x, const Weight& qk_weight, const Weight& value_z_weight,
                    Tensor& qkv, Tensor& z, cudaStream_t stream, const LoraAddend* lora) {
    constexpr std::int32_t kTileCols = Schedule::BN;
    const bool full                  = (x.ne[1] % kTileCols) == 0;
    for_each_token_slice(x.ne[1], kTileCols, [&](std::int32_t offset, std::int32_t count) {
        const Tensor x_slice = x.slice(1, offset, count);
        Tensor qkv_slice     = qkv.slice(1, offset, count);
        Tensor z_slice       = z.slice(1, offset, count);
        launch_slice<Schedule>(full, x_slice, qk_weight, value_z_weight, qkv_slice, z_slice,
                               stream, lora, offset);
    });
}

} // namespace

void q4_q5_gdn_input_grouped_mma_launch(const Tensor& x, const Weight& qk_weight,
                                        const Weight& value_z_weight, Tensor& qkv, Tensor& z,
                                        Q4Q5GdnInputScheduleId schedule, cudaStream_t stream,
                                        const LoraAddend* lora) {
    switch (schedule) {
    case Q4Q5GdnInputScheduleId::GroupedMixedMmaR32C32S2:
        launch_grouped<GemmCfg<32, 32, 64, 16, 16, 2, 1, false, true, true>>(
            x, qk_weight, value_z_weight, qkv, z, stream, lora);
        return;
    case Q4Q5GdnInputScheduleId::GroupedMixedMmaR32C64S4:
        launch_grouped<GemmCfg<32, 64, 64, 16, 16, 4, 1, false, true, true>>(
            x, qk_weight, value_z_weight, qkv, z, stream, lora);
        return;
    case Q4Q5GdnInputScheduleId::GroupedMixedRingC128:
        // RTX 5090, gdn_input_proj_bench (q4q5, CUDA graph, cold L2, A B B A), against the 64-row MMA tile this
        // route ran before: 256 columns -5.7 %, 512 -4.3 %, 896 -6.9 %, 1,024 -6.5 %, 2,048 -7.6 %, 4,096 -8.7 %
        // (2026-11-10).
        launch_ring(x, qk_weight, value_z_weight, qkv, z, stream, lora);
        return;
    case Q4Q5GdnInputScheduleId::IndependentDirectFixed:
    case Q4Q5GdnInputScheduleId::ColumnInvariant:
        break;
    }
    throw std::logic_error("Q4/Q5 GDN input: grouped MMA schedule is unknown");
}

} // namespace infernix::ops::detail
