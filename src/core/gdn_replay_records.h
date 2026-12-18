#pragma once

#include "core/layout.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix {

struct GdnReplayRecordSpec {
    std::int32_t layers          = 0;
    std::int32_t record_capacity = 0;
    std::int32_t width           = 0;
    std::int32_t conv_channels   = 0;
    std::int32_t qk_heads        = 0;
    std::int32_t value_heads     = 0;
    std::int32_t key_dim         = 0;
    std::int32_t value_dim       = 0;
    // Delta steps a token: 1 for Gated DeltaNet, 3 for Mistral 5's Gated DeltaProduct (a column records each step's
    // key and value, and the token's decay with each step's beta).
    std::int32_t steps = 1;
};

struct GdnReplayRecordLayout {
    GdnReplayRecordSpec spec;
    TensorRegion conv;
    TensorRegion key;
    TensorRegion value;
    TensorRegion gate;

    [[nodiscard]] std::size_t payload_bytes() const noexcept;
};

[[nodiscard]] GdnReplayRecordLayout plan_gdn_replay_records(LayoutBuilder& builder,
                                                            const GdnReplayRecordSpec& spec);

struct GdnReplayRecordLayer {
    Tensor conv;  // BF16 [conv_channels, width, rows]
    Tensor key;   // BF16 [key_dim * steps, qk_heads, width, rows], step-major within a head
    Tensor value; // BF16 [value_dim * steps, value_heads, width, rows], step-major within a head
    Tensor gate;  // FP32 [1 + steps, value_heads, width, rows], ordered {g, beta of each step}

    [[nodiscard]] GdnReplayRecordLayer single_row_prefix(std::int32_t width) const;
};

/**
 * Bound non-owning all-layer ReplaySSM transition records.
 *
 * Layer and physical record row share the outer index `layer * record_capacity + row` in every
 * plane. The object owns no allocation and stores no active-row or valid-prefix metadata.
 */
struct GdnReplayRecords {
    Tensor conv;
    Tensor key;
    Tensor value;
    Tensor gate;
    GdnReplayRecordSpec spec;

    GdnReplayRecords() = default;
    GdnReplayRecords(DeviceSpan backing, const GdnReplayRecordLayout& layout);

    [[nodiscard]] GdnReplayRecordLayer layer(std::int32_t layer, std::int32_t rows) const;

    /**
     * The same storage reinterpreted as dense records of `rows` rows of `width` columns a layer
     * (width * rows at most the storage's width * record_capacity): every plane keeps its base
     * address, layer l's row b starts at outer index l * rows + b. A round that records through
     * this view must be replayed through a fold bound to the same view; the native and narrowed
     * views alias and only one may hold a pending round.
     */
    [[nodiscard]] GdnReplayRecords narrowed(std::int32_t width, std::int32_t rows) const;
};

/**
 * In stream order, row `row` of every layer of the records viewed as narrowed(width, rows) becomes row 0 of the same
 * layer of the view narrowed(width, destination_rows) (the one a one-row round of that width reads): in every plane,
 * layer l's block l * rows + row (a row of `width` columns) is moved onto block l * destination_rows, in one launch (a
 * tree round's accepted path promoted to a one-row round). Every other byte is unchanged. Nothing is done when row is
 * 0 and rows is destination_rows. Both views fit the storage; the planes' bases and blocks are 16-byte aligned; row is
 * in [0, rows).
 */
void promote_gdn_replay_row(const GdnReplayRecords& records, std::int32_t width, std::int32_t rows, std::int32_t row,
                            std::int32_t destination_rows, cudaStream_t stream);

} // namespace infernix
