#pragma once

// The GPU units of offloaded_sparse_moe (build-system.md, "CUDA compilation boundaries"): moe_layer.cu (routing,
// dispatch, staging, the CPU and fetch channels, each call's pass launches, the lossless passes, the combine and the
// Op's entries), nvfp4_pass.cu (namespace moe_nvfp4: the W4A4 and W4A16 narrow kernels) and tile_pass.cu (moe_tile:
// the GGUF banks' kernels, the 8-bit NVFP4 route on the same 8-bit slices, block-FP8 banks on the same tiles). Their
// shared front is pass_common.cuh; these are the names their launches share and the launches moe_layer.cu makes.
// nvfp4_pass.cu also holds the MXFP4 banks' kernels (narrow_mxfp4.cuh), which share its A16 encoding.

#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

namespace moe_pass {

// Keep the routed softcap and its noise seed in the latent unit.
void lossless_routed_relu2(const std::uint16_t* up, std::size_t elements, std::uint16_t* h, cudaStream_t stream);

// Which matrices a pass launch computes: both, or (a split forked call's two launches) the gate/up
// matrix or the down matrix. A Down launch is an ordinary launch: an event wait precedes it.
enum class PassPart : int { Both = 0, GateUp = 1, Down = 2 };

// Which jobs a pass launch computes: all of them, only those resident in frames (their record is
// resolved directly, so they need not wait for the stage kernel), or only the others. InPlace: all of
// them, each record resolved directly (a frame-resident expert's, else the bank's own record, read in
// place): a call whose every record is already readable on the device (resident experts: the bank in
// device memory, no staging, CPU, fetch or prefetch) needs no stage kernel at all.
// InPlaceFrameless is InPlace for a source without a frame pool (frame_base null: Qwen4's resident experts), whose
// routed records are all the bank's, so a record's address needs no load of the frame table first: one dependent L2
// read off the start of a one-column call's chain. Same bits. Qwen4-35B-A3B Dense8, INT8 KV, RTX 5090, 16 x (512 +
// 256), two runs each (2026-12-04): plain decode 15.30-15.31 -> 15.20-15.24 s, DFlash2 one request 9.44-9.45 ->
// 9.39-9.40, four requests 4.971 -> 4.979-4.992 (that width's run-to-run round counts move it by as much).
enum class PassPhase : int { All = 0, Resident = 1, Staged = 2, InPlace = 3, InPlaceFrameless = 4 };

// Runs `launch<true>()` for a call with low-rank expert terms (MoeExpertSource::lora), else `launch<false>()`: the gate/up kernels' instances with the hook and those
// without it.
template <class Launch>
void with_expert_lora(const MoeExpertSource& source, Launch&& launch) {
    if (source.lora.present()) {
        launch.template operator()<true>();
    } else {
        launch.template operator()<false>();
    }
}

} // namespace moe_pass

namespace moe_nvfp4 {
void launch_pass_nvfp4(int columns, const __nv_bfloat16* x, const MoeDispatch& dispatch, const MoeExpertSource& source,
                       int top_k, const std::uint8_t* const* job_records, const std::int32_t* flags, int base,
                       int jobs, const offloaded_moe::wide::ExpertsWorkspace& layout, int columns_out,
                       __nv_bfloat16* outputs, cudaStream_t stream, moe_pass::PassPhase phase, moe_pass::PassPart part);
void launch_ring_prepare(const Tensor& x, const offloaded_moe::wide::ExpertsWorkspace& layout, int max_jobs, cudaStream_t stream);
void launch_prepare_a16_nmma(const Tensor& x, const offloaded_moe::ExpertShape& shape, int max_jobs,
                             const offloaded_moe::wide::ExpertsWorkspace& layout, cudaStream_t stream);
void launch_prepare_a16_rows(const Tensor& x, const offloaded_moe::ExpertShape& shape, int max_jobs,
                             const offloaded_moe::wide::ExpertsWorkspace& layout, cudaStream_t stream);
void launch_prepare_a4_nmma(int max_jobs, const offloaded_moe::wide::ExpertsWorkspace& layout, cudaStream_t stream);
// An MXFP4 bank (Mistral 5; narrow_mxfp4.cuh): x encoded once per call, then every job of a pass at every width.
void launch_encode_mxfp4(const Tensor& x, std::uint8_t* codes, cudaStream_t stream);
void launch_prepare_mxfp4(const Tensor& x, int max_jobs, const offloaded_moe::wide::ExpertsWorkspace& layout,
                          cudaStream_t stream);
void launch_pass_mxfp4(const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                       const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                       const offloaded_moe::wide::ExpertsWorkspace& layout, __nv_bfloat16* outputs, cudaStream_t stream,
                       moe_pass::PassPhase phase, moe_pass::PassPart part, int columns);
// WideA16::kBf16 on an MXFP4 bank (mxfp4_b16.cu): BF16 activations as two MXFP8 terms, every
// column's x once a call, then the passes.
void launch_encode_mxfp4_b16(const Tensor& x, std::uint8_t* records, cudaStream_t stream);
void launch_pass_mxfp4_b16(const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                           const std::uint8_t* const* job_records, int base, int jobs,
                           const offloaded_moe::wide::ExpertsWorkspace& layout,
                           __nv_bfloat16* outputs, cudaStream_t stream, int columns);
} // namespace moe_nvfp4

namespace moe_tile {
void launch_plan_ggml(const MoeDispatch& dispatch, int max_jobs, const offloaded_moe::wide::ExpertsWorkspace& layout, cudaStream_t stream);
void launch_encode_x_ggml(const Tensor& x, const offloaded_moe::ExpertShape& shape, int max_jobs,
                          const offloaded_moe::wide::ExpertsWorkspace& layout, cudaStream_t stream);
void launch_pass_ggml(const __nv_bfloat16* x, const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                      const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                      const offloaded_moe::wide::ExpertsWorkspace& layout, __nv_bfloat16* outputs, cudaStream_t stream,
                      moe_pass::PassPhase phase, int entries, int columns, moe_pass::PassPart part);
void launch_encode_x_ggml_a8(const Tensor& x, const offloaded_moe::wide::ExpertsWorkspace& layout, cudaStream_t stream);
void launch_pass_ggml_a8(const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                         const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                         const offloaded_moe::wide::ExpertsWorkspace& layout, __nv_bfloat16* outputs,
                         cudaStream_t stream, moe_pass::PassPhase phase, moe_pass::PassPart part, bool wide);
void launch_encode_x_nvfp4_a8(const Tensor& x, const MoeExpertSource& source, const offloaded_moe::wide::ExpertsWorkspace& layout,
                              cudaStream_t stream);
void launch_pass_nvfp4_a8(const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                          const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                          const offloaded_moe::wide::ExpertsWorkspace& layout, __nv_bfloat16* outputs,
                          cudaStream_t stream, moe_pass::PassPhase phase, moe_pass::PassPart part, bool wide = false);
void launch_expert_pass_fp8(const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                            const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                            const offloaded_moe::wide::ExpertsWorkspace& layout, __nv_bfloat16* outputs,
                            cudaStream_t stream, moe_pass::PassPhase phase, int entries, moe_pass::PassPart part);
void launch_encode_x_fp8_a8(const Tensor& x, const MoeExpertSource& source, const offloaded_moe::wide::ExpertsWorkspace& layout,
                            cudaStream_t stream);
// Every job of a call on BF16 tensor cores (fp8_b16_call; narrow_b16_fp8.cuh), x read as given.
void launch_expert_pass_fp8_b16(const __nv_bfloat16* x, int columns, const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                                const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                                const offloaded_moe::wide::ExpertsWorkspace& layout, __nv_bfloat16* outputs, cudaStream_t stream,
                                moe_pass::PassPhase phase, moe_pass::PassPart part);
} // namespace moe_tile

} // namespace infernix::ops
