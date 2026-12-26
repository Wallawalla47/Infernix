#pragma once

// Load-time 8-bit weights (LOSSY, EngineOptions::q8_weights; EngineOptions::dense_weights on Qwen4-35B-A3B; Inkling 2's
// DSpark drafter): BF16 matrices converted to
// Q8_G32_FP16 RowSplit or q8_tiles16 (include/infernix/ops/q8_g32.h) for a family whose Ops read that form. As for
// bf16_packing.h: the artifact objects
// marked transient at planning (artifact::Binder::mark_device_transient) are converted into one device block, each
// object gets a Q8 WeightParent (row views of it address their rows' codes and scales), and the caller points its
// bound views at them (repoint) before freeing the BF16 copies (MaterializedArtifact::release_transient).

#include "artifact/binder.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/weight_view.h"

#include <cstdint>
#include <memory>
#include <stop_token>
#include <unordered_map>
#include <vector>

namespace infernix::models {

struct Q8Weights {
    DeviceBuffer storage;
    std::vector<std::unique_ptr<WeightParent>> parents;
    std::unordered_map<const WeightParent*, const WeightParent*> replaced; // BF16 parent -> its Q8 parent
    std::uint64_t source_bytes = 0; // the BF16 bytes they replace
    double seconds             = 0; // conversion's wall time (allocation and kernels)
};

// The order an object's codes and scales take: RowSplit (row_split_k128_v1, every Op reading Q8), or q8_tiles16 (core/
// weight.h QuantLayout::Q8Tiles16: the same values for an object only inkling2 projections_dmma reads, n a multiple
// of 16). ConverterRows: RowSplit in the converter's own rounding (ops::q8_g32_canonical_v1; Rows divides by the scale
// where the converter multiplies by its reciprocal, so a few codes differ by one), the words an artifact converted with
// these matrices in q8_g32_fp16 stores.
enum class Q8Order { Rows, Tiles16, ConverterRows };

struct Q8Object {
    artifact::ObjectHandle handle;
    Q8Order order = Q8Order::Rows;
};

// An object's Q8 device bytes for planning (exact: 256-aligned).
[[nodiscard]] std::uint64_t q8_bytes(const WeightGeometry& geometry, Q8Order order);

// Converts `objects` (transient BF16 [n, k] device matrices of the backing, k a multiple of 32) into device memory.
[[nodiscard]] Q8Weights quantize_q8_objects(const artifact::MaterializedArtifact& backing,
                                           const std::vector<Q8Object>& objects, DeviceContext& device);

// Points the parts of `view` whose parent was converted at the Q8 parent.
void repoint(WeightView& view, const Q8Weights& q8);

// Load forms declared by Uses. Unlike the transient-device conversion
// above, a source is never allocated in full. Each part names BF16 words
// in the artifact and optional row-major scale words in the same order.
struct LoadMatrix {
    artifact::ObjectHandle object;
    WeightGeometry geometry;
    std::vector<artifact::Part> scales;
    std::uint64_t prefix_bytes = 0; // unchanged BF16 rows before the encoded region
    std::uint64_t offset = 0;
};

struct LoadMatrixPlan {
    std::vector<LoadMatrix> matrices;
    std::uint64_t bytes = 0;
    std::size_t slot_bytes = 0; // two slots each on host and device

    // Optional stored prefix followed by the converted Uses must cover
    // one complete parent in row order. Only converted Uses need the form.
    void add(const artifact::Reader& reader, std::span<const artifact::Use* const> uses,
             artifact::LoadForm form, const artifact::Use* bf16_prefix = nullptr);
};

struct LoadedMatrices {
    DeviceBuffer storage;
    std::unique_ptr<AddressReservation> reservation;
    std::unordered_map<std::size_t, WeightParent> parents;
    std::unordered_map<std::size_t, WeightParent> prefixes;
};

// device == nullptr is geometry only. The resulting parents are backed
// by address reservations and no artifact bytes are read.
[[nodiscard]] LoadedMatrices load_matrices(const artifact::Reader& reader, const LoadMatrixPlan& plan,
                                            DeviceContext* device, std::stop_token stop = {});

} // namespace infernix::models
