#pragma once

#include "core/tensor.h"
#include "infernix/ops/expert_lora_factors.h"
#include "infernix/ops/lora.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

/**
 * Low-rank terms on a mixture's routed experts (--lora and --dynamic-lora). Expert e of token t with g = Wg x, u = Wu x (BF16, the base kernel's own), h = act(g, u)
 * and y = Wd h becomes
 *
 *   g' = bf16(g + bf16(Bg (Ag x))),  u' = bf16(u + bf16(Bu (Au x))),  h = act(g', u'),  y' = bf16(y + Bd (Ad h)),
 *
 * each operation in FP32: PEFT's order, with the scale already in A. A row product and the chain over the ranks are ops/expert_lora/expert_lora_math.h's, exact
 * sequences of IEEE operations, so a term's bits depend on neither placement, column count nor call width. A zero term leaves the base output's bits.
 *
 * The three uses: expert_lora_gate_up writes the terms of a call's gate and up rows once the route is known; the experts' gate/up kernels take them and hand out h
 * (ExpertLoraHook, MoeExpertSource::lora); expert_lora_down adds the down rows' terms to the experts' outputs.
 */

// What the experts' gate/up kernels read and write of a call's terms, by entry: column * top_k + slot, then a shared job's top_k * T + column. Entries from `entries`
// on take none (a shared expert the adapter leaves alone).
struct ExpertLoraHook {
    const std::uint16_t* terms = nullptr; // BF16 [2 I (gated: the gate's rows, then the up rows) or I, entries]; null: no gate or up term
    std::uint16_t* h           = nullptr; // BF16 [I, entries], written; null: no down term
    std::int32_t entries       = 0;       // K * T, or (K + 1) * T with a shared job's terms
    std::int32_t inter         = 0;       // I
    LoraLaneMask lanes{};                 // the columns that take the terms (none named: all)
    bool experts = true;                  // the routed experts have factors: the CPU service computes their terms too
    // The factors are an always-on adapter's alone, in a call without a request that the gate selected: the CPU service, which has them joined with the gated
    // adapter's, takes its columns as left out (ExpertLoraFactors::Rows::always).
    bool always_only = false;

    [[nodiscard]] bool present() const noexcept { return terms != nullptr || h != nullptr; }
};

// terms[:, entry] for every entry of `ids` (I32 [top_k, T], the route's experts): BF16 [2 I or I, top_k * T], of the always-on ranks alone (none: zero) in a column
// `lanes` leaves out. x BF16 [H, T].
// With form.shared, T more entries follow: one a column of a shared expert with those factors. Either set may lack the factors of a use; its entries then take zero.
struct ExpertLoraForm {
    const ExpertLoraFactors* shared = nullptr; // a shared expert's own factors (one expert), read during the call
    const std::int32_t* columns = nullptr; // device I32 [top_k * T]: each entry's column, for a route that packed its entries by expert; null: entry / top_k
    bool terms_alone            = false;   // expert_lora_down: outputs[:, entry] = bf16(Bd (Ad h[:, entry])), zero in a column left out: a plane for a kernel that adds it itself
    bool chained                = false;   // the kernel before on the stream ends after everything these read is written: a programmatic dependent of it (core/pdl.cuh)
};
void expert_lora_gate_up(const Tensor& x, const Tensor& ids, const ExpertLoraFactors& factors, const LoraLaneMask& lanes, Tensor& terms, cudaStream_t stream,
                         const ExpertLoraForm& form = {});

// outputs[:, entry] = bf16(outputs[:, entry] + Bd (Ad h[:, entry])) for every entry of `ids`: h BF16 [I, top_k * T], outputs BF16 [H, >= top_k * T]. A column
// that `lanes` leaves out takes the always-on ranks alone (none: it keeps its outputs).
void expert_lora_down(const Tensor& h, const Tensor& ids, const ExpertLoraFactors& factors, const LoraLaneMask& lanes, Tensor& outputs, cudaStream_t stream,
                      const ExpertLoraForm& form = {});

/**
 * The down rows' terms formed by the combine of a call (moe_combine, moe_combine_inject, hyper_connection_combine_mix), which reads the outputs anyway: the operations, and so the
 * bits, of expert_lora_down followed by that combine. For factors whose B every expert shares, of at most kCombineLoraMaxRank ranks: what a direction common to all
 * experts gives.
 */
inline constexpr std::int32_t kCombineLoraMaxRank = 4;
// Calls of fewer columns do better with expert_lora_down: there a pass over the outputs is cheap, and the ranks' launch is not (Qwen4-35B-A3B Dense8, plain decode, RTX 5090,
// 24 December 2026).
inline constexpr std::int32_t kCombineLoraMinColumns = 17;
struct CombineLora {
    struct Part {
        const std::uint16_t* a = nullptr; // BF16 [experts or 1, rank, I]
        const std::uint16_t* b = nullptr; // BF16 [rank, H]
        std::int32_t rank      = 0;       // 0: no term
        bool a_shared          = false;
        std::int32_t always    = 0;       // ExpertLoraFactors::down_always
    };
    Part routed, shared;               // `shared`: the shared expert's output, whose h stands at entry top_k * T + column
    const std::uint16_t* h  = nullptr; // BF16 [I, entries]
    const std::int32_t* ids = nullptr; // I32 [top_k, T]
    const float* u          = nullptr; // FP32 [kCombineLoraMaxRank, entries]: expert_lora_combine_ranks' output (hyper_connection_combine_mix forms its own)
    std::int32_t inter      = 0;       // I
    std::int32_t entries    = 0;       // top_k * T
    LoraLaneMask lanes{};

    [[nodiscard]] bool present() const noexcept { return h != nullptr; }
};
[[nodiscard]] inline bool combine_lora_takes(const ExpertLoraFactors& f) noexcept { return !f.down() || (f.down_b_shared && f.down_rank <= kCombineLoraMaxRank); }

// u[:, entry] = A h[:, entry] for a call's routed entries and its shared expert's (zero in a column left out): FP32 [kCombineLoraMaxRank, top_k * T or (top_k + 1) * T].
void expert_lora_combine_ranks(const CombineLora& lora, std::int32_t top_k, std::int32_t columns, Tensor& u, cudaStream_t stream);

} // namespace infernix::ops
