#pragma once

#include "core/transfer_work.h"
#include "infernix/types/stats.h"
#include "runtime/contract/resources.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::runtime {

inline constexpr std::uint64_t kContextCostQ32One = 1ULL << 32U;

// One machine-level transfer model. Resource type, model, KV dtype, and speculative backend do
// not participate: their physical byte and copy-operation counts already capture the work.
struct ContextTransferCost {
    std::uint64_t batch_ns        = 0;
    std::uint64_t operation_ns    = 0;
    std::uint64_t ns_per_byte_q32 = 0;

    [[nodiscard]] friend constexpr bool operator==(ContextTransferCost,
                                                   ContextTransferCost) noexcept = default;
};

struct ContextPrefillCost {
    std::uint64_t chunk_ns              = 0;
    std::uint64_t token_ns_q32          = 0;
    std::uint64_t attention_pair_ns_q32 = 0;
    std::uint64_t vision_item_ns        = 0;
    std::uint64_t vision_patch_ns_q32   = 0;

    [[nodiscard]] friend constexpr bool operator==(ContextPrefillCost,
                                                   ContextPrefillCost) noexcept = default;
};

// Calibrated machine coefficients; the prefix cache prices admission sources and snapshot value
// with them (model_instance.cpp).
struct ContextMachineCostModel {
    // Direction order is DeviceToHost, HostToDevice, DeviceToDevice.
    std::array<ContextTransferCost, 3> transfer{};
    ContextPrefillCost prefill;

    [[nodiscard]] friend constexpr bool
    operator==(const ContextMachineCostModel&, const ContextMachineCostModel&) noexcept = default;
};

struct ContextCostIdentity {
    std::string hardware_class;
    std::string prefill_signature;
};

struct ContextPrefillPreset {
    std::string prefill_signature;
    ContextPrefillCost cost;
};

struct ContextCostMachinePreset {
    std::string hardware_class;
    std::optional<std::array<ContextTransferCost, 3>> transfer;
    std::vector<ContextPrefillPreset> prefill;
};

struct ResolvedContextMachineCost {
    ContextMachineCostModel model;
    ContextCostSummary summary;
};

// The class a calibration is keyed by: the GPU and its SM version, and, when the host link is known (the PCIe
// generation and width the device and system allow, GpuTelemetry::pcie_link), "-pcie<generation>x<width>": identical
// GPUs on x8 and x16 links transfer at different rates and must not share or overwrite a record (RX-1282).
[[nodiscard]] std::string context_cost_hardware_class(std::string_view gpu_name, int major, int minor,
                                                      std::uint32_t link_generation = 0,
                                                      std::uint32_t link_width      = 0);
[[nodiscard]] ContextMachineCostModel generic_context_machine_cost_model();

[[nodiscard]] std::vector<ContextCostMachinePreset>
parse_context_cost_presets(std::string_view json, std::string_view source_name);

// Transfer and prefill are resolved independently. Generic numerical defaults always exist;
// compiled hardware/model values and then matching external values override them.
[[nodiscard]] ResolvedContextMachineCost
resolve_context_machine_cost(const ContextCostIdentity& identity,
                             const std::filesystem::path& external_preset_path = {});

// Exclusive cross-process lock on one registry file (the sidecar `<path>.lock`, created and left in place), held for
// a whole read-merge-replace so concurrent calibrations cannot overwrite each other's rows. Readers need none: the
// replacement stays an atomic rename. Blocks until acquired; not reentrant.
class ContextCostRegistryLock {
  public:
    explicit ContextCostRegistryLock(const std::filesystem::path& registry_path);
    ~ContextCostRegistryLock();
    ContextCostRegistryLock(const ContextCostRegistryLock&)            = delete;
    ContextCostRegistryLock& operator=(const ContextCostRegistryLock&) = delete;

  private:
    std::intptr_t handle_ = -1;
};

// Test seam: the next registry write fails at its close, after the buffered write succeeded, as a late flush
// error would.
void fail_next_context_cost_close_for_test() noexcept;

// Calibration updates one independently measurable component and preserves every other component. Each upsert is
// serialized per registry file by ContextCostRegistryLock.
void upsert_context_transfer_cost_atomic(const std::filesystem::path& path,
                                         std::string_view hardware_class,
                                         const std::array<ContextTransferCost, 3>& transfer,
                                         std::string_view provenance_json);
void upsert_context_prefill_cost_atomic(const std::filesystem::path& path,
                                        const ContextCostIdentity& identity,
                                        const ContextPrefillCost& prefill,
                                        std::string_view provenance_json);

} // namespace infernix::runtime
