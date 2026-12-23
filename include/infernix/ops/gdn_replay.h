#pragma once

#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"
#include "core/tensor.h"
#include "infernix/ops/packed_rows.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace infernix::ops {

struct GdnReplayFoldRow {
    std::int32_t source_state_slot;
    std::int32_t destination_state_slot;
    std::int32_t commit_columns;
};

/**
 * Prepared Op: gdn_replay_fold
 *
 * Replays each row's [0,commit_columns) record prefix across every registered GDN layer and
 * updates the caller-selected absolute linear-attention destination state slot. rows[b] always maps
 * to physical record row b; rows are not filtered, compressed, or reordered. The active row count
 * is rows.size() and must be in [1,records.spec.record_capacity].
 * Record width is 2..64; widths above 16 admit one active row only.
 *
 * source_state_slot and destination_state_slot are in [0,states.spec.slot_count). A row may be
 * in-place. Destinations are distinct and cannot overwrite another active row's source.
 * source_state_slot is the absolute slot used to produce that row's records. commit_columns is in
 * [0,T]. Zero is a
 * strict no-op for the row: no record or state is read and neither recurrent state nor convolution
 * history is written. For a positive extent, the Op consumes raw key/value/{g,beta} records in
 * order, writes the final FP32 recurrent state, and sets convolution history to
 * tail_3(old_history || conv_record[0:commit_columns]). Both state regions must be bit-identical
 * to the corresponding Nth snapshot of the same full physical record-producing block, with the
 * same initial state and represented inputs. Projection is not re-evaluated at the commit width.
 *
 * Construction validates the immutable record/state geometry, layout, address ranges and
 * disjointness once. execute() validates only active rows, state selectors and commit extents.
 * The bound record/state addresses must remain stable for the plan lifetime. CUDA Graph capture
 * copies row descriptors by value; replay consumes record/state contents at the bound addresses,
 * while changing host row descriptors requires a new capture.
 *
 * The Op admits the registered all-layer geometries only (48 and 36 layers of 48 value heads over
 * 10240 channels, 30 layers of 32 over 8192, 36 of 64 over 12288, and the looped 27B's
 * 48 + 12 (T - 1) layers of 48 over 10240 for T = 2..8; and Mistral 5's Gated DeltaProduct, records with
 * steps 3 over 32 layers of 24 heads, key 128 and value 64, 16896 channels and FP32 state, replayed with
 * gated_delta_product's arithmetic so the state equals gated_delta_product_replay_record's), owns no
 * workspace or device allocation, and does not read query or generate token output. The four record planes are
 * read-only, disjoint, and do not overlap either state region.
 */
class GdnReplayFoldPlan {
public:
    GdnReplayFoldPlan(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states);

    void execute(std::span<const GdnReplayFoldRow> rows, cudaStream_t stream) const;

    /**
     * The same fold with in-place rows read from the device when the kernel runs, so one captured graph serves
     * every commit: row b (of `rows` active rows, record row b) folds commit_columns[b] columns into state slot
     * slots[b] (source and destination). `slots` and `commit_columns` are contiguous I32 [>= rows] device tensors;
     * the caller keeps the slots distinct. A row whose count is outside [0, T] or whose slot is outside the state's
     * slots folds nothing (no state is read or written). Same bits as execute() with {slots[b], slots[b],
     * commit_columns[b]}.
     * With `packed` (record_capacity 1, steps 1): the `rows` rows (1..8) share each layer's one record row of T columns, row b's at
     * [first[b], first[b + 1]), and its count is at most as many.
     */
    void execute_device(const Tensor& slots, const Tensor& commit_columns, std::int32_t rows, cudaStream_t stream,
                        const PackedRows* packed = nullptr) const;

private:
    GdnReplayRecords records_;
    LinearAttentionStateAllLayersView states_;
};

} // namespace infernix::ops
