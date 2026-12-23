#pragma once

#include "core/gdn_replay_records.h"
#include "infernix/ops/gated_delta_net.h"
#include "infernix/ops/speculative_tree.h"
#include "core/linear_attention_state.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops::detail::gated_delta_net {

struct alignas(16) GdnReplayFoldKernelRow {
    std::int32_t source_state_slot;
    std::int32_t destination_state_slot;
    std::int32_t commit_columns;
    std::int32_t reserved = 0;
};

struct alignas(16) GdnReplayFoldKernelRows {
    GdnReplayFoldKernelRow row[8];
};

void launch_recurrent(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                      const Tensor& beta, float scale, bool normalize_qk, Tensor& ssm_state,
                      Tensor& out, cudaStream_t stream);

void launch_recurrent_inout(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, float scale, bool normalize_qk,
                            const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                            cudaStream_t stream);

// The gating inputs of gated_delta_net_batch_update_gating (validated by the caller); a and b
// columns may be strided.
struct BatchUpdateGating {
    const Tensor& a;
    const Tensor& b;
    const Tensor& a_log;
    const Tensor& dt_bias;
};

// With `gating`, g and beta are evaluated from it (and the g/beta tensors are not read).
void launch_recurrent_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   bool normalize_qk, Tensor& ssm_states,
                                   const Tensor& source_state_slots,
                                   const Tensor& destination_state_slots, Tensor& out,
                                   cudaStream_t stream, const BatchUpdateGating* gating = nullptr,
                                   const GdnHeadNorm* norm = nullptr);

void launch_recurrent_record(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                             const Tensor& beta, float scale, const Tensor& ssm_states,
                             const Tensor& valid_columns, const Tensor& initial_state_slots,
                             Tensor& key_record, Tensor& value_record, Tensor& gate_record,
                             Tensor& out, cudaStream_t stream);

// gated_delta_net_replay_record_conv (validated by the caller): the record kernel computing its q, k, v from qkv
// by the causal convolution and its gates from a, b, A_log and dt_bias.
inline constexpr std::int32_t kRecordConvMaxWidth = kGdnReplayConvMaxWidth;

struct RecordConvInputs {
    const Tensor& qkv;
    const Tensor& conv_weight;
    const Tensor& conv_states;
    const Tensor& a;
    const Tensor& b;
    const Tensor& a_log;
    const Tensor& dt_bias;
    bool a_direct;
};

void launch_recurrent_record_conv(const RecordConvInputs& inputs, std::int32_t qk_heads, float scale,
                                  const Tensor& ssm_states, const Tensor& initial_state_slots, Tensor& key_record,
                                  Tensor& value_record, Tensor& gate_record, Tensor& out, cudaStream_t stream,
                                  const GdnHeadNorm* norm = nullptr, const PackedRows* packed = nullptr);

// Verification-tree replay (see recurrent_tree_walk_kernel; with closed_form,
// recurrent_tree_closed_form_kernel); valid_columns is required.
void launch_recurrent_tree_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                  const Tensor& g, const Tensor& beta, float scale,
                                  const Tensor& ssm_states, const Tensor& valid_columns,
                                  const Tensor& initial_state_slots, const Tensor& tree_rows,
                                  Tensor& key_record, Tensor& value_record, Tensor& gate_record,
                                  Tensor& out, cudaStream_t stream, bool closed_form);

void launch_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                        const GdnReplayFoldKernelRows& rows, std::int32_t active_rows,
                        cudaStream_t stream);

// The fold with in-place rows read from the device when the kernel runs (GdnReplayFoldPlan::execute_device).
struct GdnReplayFoldDeviceRows {
    const std::int32_t* slots         = nullptr; // [active_rows]
    const std::int32_t* commit_columns = nullptr; // [active_rows]
    const PackedRows* packed           = nullptr; // the rows' columns in the layers' one record row
};

void launch_replay_fold_device(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                               const GdnReplayFoldDeviceRows& rows, std::int32_t active_rows, cudaStream_t stream);

// The fold of Mistral 5's Gated DeltaProduct records (steps 3; validated by the caller), product.cu: `device_rows`
// set, the rows are read on the device and `rows` is unused.
void launch_gdp_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                            const GdnReplayFoldKernelRows& rows, const GdnReplayFoldDeviceRows* device_rows,
                            std::int32_t active_rows, cudaStream_t stream);

} // namespace infernix::ops::detail::gated_delta_net
