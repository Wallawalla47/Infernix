# Host side of offloaded_sparse_moe (docs/maintainer/qwen3_8-flash-next-design.md §10, §16.2).
# A plain C++ archive: the CPU expert engine needs no CUDA, and its canonical arithmetic must be
# compiled without floating-point contraction or fast-math on every compiler.
add_library(infernix_offloaded_moe_cpu STATIC
  "${CMAKE_CURRENT_LIST_DIR}/cpu/w4a4_expert.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/cpu/w4a16_expert.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/cpu/w4a8_expert.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/cpu/a4r_expert.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/cpu/ggml_expert.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/cpu/fp8_expert.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/cpu/mxfp4_expert.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/cpu/expert_team.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/csf_record.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/../expert_lora/cpu_expert_lora.cpp")
infernix_internal_includes(infernix_offloaded_moe_cpu)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(infernix_offloaded_moe_cpu PRIVATE -ffp-contract=off -fno-fast-math)
elseif(MSVC)
  target_compile_options(infernix_offloaded_moe_cpu PRIVATE /fp:precise)
endif()
target_link_libraries(infernix_offloaded_moe_cpu PUBLIC Threads::Threads)
target_link_libraries(infernix_ops PUBLIC infernix_offloaded_moe_cpu)

# A whole MoE layer: routing, device-side dispatch, staging, the CPU and fetch channels, the lossless passes and the
# combine; the narrow pass kernels in two more units (cuda/passes.h): NVFP4, and the GGUF tile, 8-bit and block-FP8 ones.
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cuda/moe_layer.cu")
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cuda/latent.cu")
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cuda/nvfp4_pass.cu")
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cuda/tile_pass.cu")
# CSF host records' in-place expansion after copy-engine landings (csf_record.h).
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cuda/csf_expand.cu")
# The wide route: experts with more than eight columns on block-scaled tensor cores.
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cuda/wide_expert.cu")
# The 16-bit experts' BF16 prompt route (WideA16::kBf16): every job of a prompt call on BF16 tensor cores.
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cuda/wide_expert_b16.cu")
# Nano's MXFP4 experts on the same route.
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cuda/mxfp4_b16.cu")
# The canonical W4A16 dense projection of an nvfp4_rg16_v1 matrix (Qwen3.5-122B-A10B's head).
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cuda/rg16_linear.cu" "${CMAKE_CURRENT_LIST_DIR}/cuda/rg16_head_terms.cu")
# The host side of CPU-served misses: mapped channel buffers and the service thread.
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cpu/miss_service.cpp")
# The host side of the SSD tier's fetch channel: mapped request/response words and the responder.
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/cpu/fetch_channel.cpp")
