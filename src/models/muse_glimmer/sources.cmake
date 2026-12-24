# Muse Glimmer 1.5. The config, the parameter binders and their host tests do not need the CUDA Ops or the Program.
add_library(infernix_muse_glimmer_contract STATIC
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/text_parameters.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/dflash2_parameters.cpp"
)
infernix_internal_includes(infernix_muse_glimmer_contract)
target_link_libraries(infernix_muse_glimmer_contract PUBLIC infernix_artifact)

# --lora binds the shared head and embedding units.
target_sources(infernix_model_loading PRIVATE "${CMAKE_CURRENT_LIST_DIR}/execution/lora_binding.cpp")

target_sources(infernix_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/frontend/constraints.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/frontend.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/output_session.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/tool_calls.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/dflash2_drafter.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/lora.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/lossless.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/trunk.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/generation.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/prefix.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/program.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/score.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/trees.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/state.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/vision/cuda_geometry.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/vision/cuda_stage.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/vision/lanczos_rgb24.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/vision/media_cpu.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/vision/media_preparation.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/vision/media_tokens.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/vision/parameters.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/vision/tower.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/vision/tower_bindings.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/vision/tower_plan.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/vision/video_codec.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/vision/video_sampling.cpp"
)
target_link_libraries(infernix_model_runtime PRIVATE infernix_muse_glimmer_contract)
target_sources(infernix_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/execution/lossless_kernels.cu"
  "${CMAKE_CURRENT_LIST_DIR}/execution/residual_rms_fused.cu"
  "${CMAKE_CURRENT_LIST_DIR}/execution/target_attention_mma.cu"
  "${CMAKE_CURRENT_LIST_DIR}/execution/text_kernels.cu"
  "${CMAKE_CURRENT_LIST_DIR}/vision/cuda_geometry.cu"
  "${CMAKE_CURRENT_LIST_DIR}/vision/cuda_media_scatter.cu"
  "${CMAKE_CURRENT_LIST_DIR}/vision/packed_linear.cu"
)
# The tower's arithmetic is the processor's, step by step; its MXFP8 projections run on the Tensor Cores.
set_source_files_properties(
  "${CMAKE_CURRENT_LIST_DIR}/vision/cuda_geometry.cu"
  "${CMAKE_CURRENT_LIST_DIR}/vision/packed_linear.cu"
  TARGET_DIRECTORY infernix_ops PROPERTIES COMPILE_OPTIONS "--fmad=false")
set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/vision/packed_linear.cu" TARGET_DIRECTORY infernix_ops
  APPEND PROPERTY COMPILE_DEFINITIONS INFERNIX_MUSE_VISION_MX_SM120A)
