#pragma once

#include "core/device.h"
#include "infernix/ops/lora.h"
#include "models/qwen3_5/execution/parameters.h"

#include <initializer_list>
#include <optional>

namespace infernix::models::qwen3_5::execution {

// MoE projection parents without a fused term expose a BF16 boundary. Outputs follow
// the packed B segment order, including any unadapted segments.
void add_rounded_term(const ops::LoraAddend& term, std::initializer_list<Tensor*> outputs, cudaStream_t stream);

// Bytes of one BF16 [rows, columns] arena allocation (a LoRA U).
[[nodiscard]] std::size_t lora_u_bytes(std::int32_t rows, std::int32_t columns);

// The projection's workspace for every T in [first, last], with a LoRA input's U (--lora) before it.
[[nodiscard]] std::size_t
attention_projection_workspace_bytes(const AttentionParameters& parameters, std::int32_t first,
                                     std::int32_t last, ops::LinearRoutes routes = ops::LinearRoutes::Exact);
// With --lora (parameters.lora_input) the projection also takes q_proj/k_proj/v_proj's term over U = A hidden,
// allocated from `workspace` first.
void attention_projection(const Tensor& hidden, const AttentionParameters& parameters,
                          Tensor& query, Tensor& gate, Tensor& key, Tensor& value,
                          WorkspaceArena& workspace, cudaStream_t stream,
                          ops::LinearRoutes routes = ops::LinearRoutes::Exact);
// --lora: o_proj's term over U = A input (input: the gated attention output of exactly the columns the output
// projection runs over), U allocated from `workspace`; nullopt without an o_proj adapter.
[[nodiscard]] std::optional<ops::LoraAddend> attention_output_lora(const AttentionParameters& parameters,
                                                                   const Tensor& input, WorkspaceArena& workspace,
                                                                   cudaStream_t stream);

void text_rope(const Tensor& positions, const RopeConfig& config, const ops::PreparedRope& prepared,
               Tensor& query, DeviceExecutionView execution);

// Normalize q and k and rotate them with the prepared coefficients. Where the fused Op covers the
// geometry this is one graph node instead of three; everywhere else it is the three calls it
// replaces, which are the same arithmetic bit for bit. The fused Op carries the native schedule
// (theta 1e7, epsilon 1e-6), so a scaled YaRN coefficient or any other theta or epsilon takes the
// three-call form. It chooses a schedule, not a result.
void text_qk_norm_rope(const Tensor& positions, const RopeConfig& rope,
                       const AttentionConfig& attention, float rms_norm_eps,
                       const Tensor& q_norm_weight, const Tensor& k_norm_weight,
                       const ops::PreparedRope& prepared,
                       const Tensor& query, const Tensor& key, Tensor& normalized_query,
                       Tensor& normalized_key, DeviceExecutionView execution);

} // namespace infernix::models::qwen3_5::execution
