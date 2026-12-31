#pragma once

// Engine::plan's shared steps (infernix::EnginePlan): the device and Host readings, the refusal a
// start would give, the Qwen3.5 family's capacity resolution beside the weights, the RAM totals and
// the largest --max-context. The architectures' constructions (construct_model, construct_qwen4)
// run their own startup sequence up to the Program and fill the plan through these, so the sizing
// formulas stay the start's own (resolve_kv_capacity, the RAM ledger, size_expert_frames).

#include "core/host_memory.h"
#include "core/vram_budget.h"
#include "infernix/types/choices.h"
#include "infernix/types/memory.h"
#include "infernix/types/options.h"
#include "runtime/contract/resources.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>

namespace infernix::runtime {

// The device's name and size, and the free memory and OS budget of a reading; the Host's memory and
// the reserve (--ram-free-mib).
void plan_readings(EnginePlan& plan, std::string gpu_name, const VramSnapshot& vram, const HostMemorySnapshot& host,
                   const EngineOptions& options);

// The free device memory a start sizes its KV against: cudaMemGetInfo's, bounded under WDDM by the OS
// budget less this process's usage, as the expert frames are (size_expert_frames). The two differ (an RTX
// 5090: 24.10 GiB free against 21.88 the budget left, Basalt #28), and a KV sized past the budget is
// demoted to system memory, which the Program's spill guard refuses at startup (candidates VR-04).
[[nodiscard]] std::size_t free_device_bytes(const VramSnapshot& s) noexcept;

// What a resident model's start resolves its KV capacity in (kv_available_bytes), the Qwen3.5 family's and Inkling
// 2's alike: an automatic capacity leaves `headroom` of free device memory and, of the OS budget, the expert frames'
// margin (expert_offload::kVramBudgetMarginBytes) with the retry's extra headroom, so a budget below free memory is
// not stacked on the display headroom (it cost up to 960 MiB of KV with a display: 24.10 GiB free against 21.88 the
// budget left planned 20.88, now 21.82). Past the budget (--vram-past-budget) the source's free memory is already the
// widened budget less usage, whose allowance kept its own margin (kPastBudgetMargin): the headroom alone comes off
// it. The value includes the headroom, which the capacity's resolution takes off.
[[nodiscard]] std::size_t kv_sizing_bytes(const VramSnapshot& s, bool automatic, std::size_t headroom,
                                          std::size_t retry_headroom);

// A start's memory refusal: the plan does not fit, and the first refusal is its error.
void plan_refuse(EnginePlan& plan, std::string refusal);

// The free device memory a Qwen3.5-family start sizes its Program against, read where the start reads
// it after the weights: the plan's reading there less the weights' arena it did not allocate (and with
// --vision-offload on what the weights' pool maps beyond it, the arena's last partial chunk: the overlay
// window borrows evicted chunks).
[[nodiscard]] std::size_t planned_free_after_weights(std::size_t free_now, std::uint64_t weights_bytes,
                                                     std::uint64_t beside_weights_bytes = 0) noexcept;

// Qwen3.5 family: the device memory a start has taken when it reads free memory to size its Program, from the bytes
// of what it allocated (the weights' arena, the draft screen, the DSpine head-write table, the adapters' storage):
// each takes whole 2 MiB pages, and the load's first kernel launches (their images load lazily) one 2 MiB block
// more. Measured exactly on the RTX 5090 (2026-12-06, the official Qwen3.8-27B NVFP4 and Qwen3.6-35B-A3B, 29
// configurations: lanes 1-8, the reproducible route, --lora, --ablate, the loop adapter at 2, 3 and 8 passes): the
// start had 3,819,008 bytes less free than the bytes alone left on the 27B (689,664 + 1,032,192 bytes of pages for
// its weights and screen, and the block), 4,000,256 on the 35B, plus each adapter's pages.
[[nodiscard]] std::uint64_t planned_start_device_bytes(std::uint64_t weights_bytes, std::uint64_t screen_bytes,
                                                       std::uint64_t dspine_bytes, std::uint64_t adapter_bytes) noexcept;
// The same for any family: each allocation in whole 2 MiB pages, and the kernel images' 2 MiB block. Inkling 2's
// start (LoadPlan::device_allocations; its adapters come later, with the Parameters, and both sides subtract their
// bytes) took 6,192,664 bytes more than its weights' bytes on the RTX 5090 (2026-12-07), which this counts.
[[nodiscard]] std::uint64_t planned_start_device_bytes(std::span<const std::uint64_t> allocations) noexcept;
// Qwen4: the device memory a start has taken when its Program sizes the expert frames (or, with resident experts,
// once its Program is built), from the allocations it made apart (the weights' arena, packed block and companion
// arena, the 8-bit prompt copies, the adapters' storage, the Program's block, the expert cache's route log). The
// driver's rule (measured on the RTX 5090 under Windows and WSL2 Linux, 2026-12-07, every allocation of six starts:
// FP8 Qwen4-35B-A3B with and without --ablate, three Flash-Next artifacts, 2 and 8 lanes): one of 2 MiB or more takes
// whole 2 MiB pages; smaller ones share 2 MiB chunks, one chunk for all of a start's (its expert scale tables, the
// expert cache's tables, a sidecar's direction, the CPU service's counters: under 1 MiB together), counted whether
// `allocations` lists any or not; the kernel images take one 2 MiB block more.
[[nodiscard]] std::uint64_t planned_offload_start_device_bytes(std::span<const std::uint64_t> allocations) noexcept;

// The device memory beside the weights' arena a plan counts in planned_bytes: the draft screen and the adapter
// (EnginePlanVram::draft_screen_bytes, adapter_bytes).
[[nodiscard]] std::uint64_t planned_beside_weights_bytes(const EnginePlanVram& vram) noexcept;

// Qwen3.5 family: resolves `policy` on `curve` against `free_after_weights` with `headroom` as a start
// does (resolve_kv_capacity) and records the curve, the resolution and the device totals in plan.vram
// (weights_bytes, and draft_screen_bytes / adapter_bytes where the start has them, must be set). Returns the
// resolution, or empty after plan_refuse with the start's own message when it does not fit.
[[nodiscard]] std::optional<KvCapacityResolution> plan_capacity(EnginePlan& plan, const KvCapacityPolicy& policy,
                                                                const SequenceCapacityCurve& curve,
                                                                std::size_t free_after_weights, std::size_t headroom);

// The RAM totals: `planned` (everything the start plans in RAM) and what the available memory leaves
// beside it and the reserve.
void plan_ram_totals(EnginePlan& plan, std::uint64_t planned) noexcept;

// The page groups a KV pool of `tokens` takes, in wide arithmetic; std::invalid_argument when the count does not
// fit 32 bits (the layout's page counts are).
[[nodiscard]] std::uint32_t kv_pool_page_groups(std::uint64_t tokens, std::uint32_t page_tokens);

// A fixed KV pool (--kv-capacity N) is shared by the lanes and holds at least one request's whole context: refused
// when smaller than an explicit --max-context for generation (an automatic context is capped by the pool instead;
// causal scoring sizes its own window's KV), and when its page count is not representable. Qwen4's direct options;
// the other models check the same in their own starts.
void validate_fixed_kv_pool(const EngineOptions& options);

// The largest context in [lower, upper] that `fits`, by bisection from `hint`; a context the options cannot
// take may throw std::invalid_argument (not fitting). The search starts at `hint` (the context asked
// for), so a smallest context the planner refuses for other reasons does not hide the answer. Empty when
// none fits. Exact when `fits` holds for every smaller context once it holds for one; otherwise an edge
// (fits there, not one token past it), which settle_fitting_context completes.
[[nodiscard]] std::optional<std::uint32_t> largest_fitting_context(std::uint32_t upper, std::uint32_t hint,
                                                                   const std::function<bool(std::uint32_t)>& fits, std::uint32_t lower = 1);

// Where `fits` alternates for a while below the largest context (Qwen4: a pool's mapped floor counts whole
// KV chunks of planes laid out back to back, so its bytes rise and fall over a few dozen pages as the
// context grows), largest_fitting_context's answer is an edge that depends on its hint. This takes the
// largest of edge + step, edge + 2 x step, ... up to edge + above (within upper) that fits, else `edge`:
// the largest context when every context that fits lies within `above` of the edge. A context that throws
// std::invalid_argument does not fit.
[[nodiscard]] std::uint32_t settle_fitting_context(std::uint32_t edge, std::uint32_t upper, std::uint32_t above,
                                                   std::uint32_t step, const std::function<bool(std::uint32_t)>& fits);

} // namespace infernix::runtime
