infernix_add_test(infernix_muse_glimmer_config_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_config.cpp"
  LIBRARIES infernix_muse_glimmer_contract
  NEEDS_SOURCE_DIR)

infernix_add_test(infernix_muse_glimmer_text_parameters_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_text_parameters.cpp"
  LIBRARIES infernix_muse_glimmer_contract
  NEEDS_SOURCE_DIR)

# Native CPU-only prompt, tokenizer and output-session replay against pinned NVFP4 assets.
infernix_add_test(infernix_muse_glimmer_call_stream_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_call_stream.cpp"
  LIBRARIES infernix_model_runtime infernix::json)
infernix_add_test(infernix_muse_glimmer_frontend_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend.cpp"
  LIBRARIES infernix_model_runtime infernix_text infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_muse_glimmer_frontend_test PROPERTIES SKIP_RETURN_CODE 77)


# How many drafts a round verifies: host arithmetic alone.
infernix_add_test(infernix_muse_glimmer_draft_policy_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_draft_policy.cpp"
  LIBRARIES infernix_model_runtime)

# Which columns of a shared prompt call each lane's tokens take: host arithmetic alone.
infernix_add_test(infernix_muse_glimmer_prompt_group_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prompt_group.cpp"
  LIBRARIES infernix_model_runtime)

# Pure host test; no media decoding, CUDA, artifact or checkpoint required.
infernix_add_test(infernix_muse_glimmer_media_preparation_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_media_preparation.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/vision/media_preparation.cpp")


# Validates exact companion metadata without reading any tensor payloads.
infernix_add_test(infernix_muse_glimmer_vision_parameters_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_parameters.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/vision/parameters.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/vision/tower_bindings.cpp"
  LIBRARIES infernix_artifact)

infernix_add_test(infernix_muse_glimmer_target_attention_mma_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_target_attention_mma.cpp"
  LIBRARIES infernix_ops infernix_core)
infernix_op_oracle_options(infernix_muse_glimmer_target_attention_mma_test)

# The target forward against the BF16 reference's best tokens, and its column invariance at decode widths.
infernix_add_test(infernix_muse_glimmer_text_forward_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_text_forward_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix_ops infernix_core
  ARGS "${CMAKE_CURRENT_LIST_DIR}/fixtures")
set_tests_properties(infernix_muse_glimmer_text_forward_real_test PROPERTIES SKIP_RETURN_CODE 77)


# --lora: a PEFT adapter's modules bound to the target, its refusals, and its terms against an FP64 oracle.
infernix_add_test(infernix_muse_glimmer_lora_binding_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lora_binding.cpp"
  LIBRARIES infernix_model_loading infernix::json)

infernix_add_test(infernix_muse_glimmer_lora_terms_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lora_terms.cpp"
  LIBRARIES infernix_model_runtime infernix_model_loading infernix_artifact infernix_ops infernix_core infernix::json)

# --lora, --ablate and the scored hidden states through the Engine on the real artifact: scoring and drafted generation.
infernix_add_test(infernix_muse_glimmer_adapters_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_adapters_real.cpp"
  LIBRARIES infernix_engine infernix::json)
set_tests_properties(infernix_muse_glimmer_adapters_real_test PROPERTIES SKIP_RETURN_CODE 77)

# --dynamic-ablation through the Engine on the real artifact: the gate's scores, decisions, restart and cached state.
infernix_add_test(infernix_muse_glimmer_gate_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gate_real.cpp"
  LIBRARIES infernix_engine infernix::json)
set_tests_properties(infernix_muse_glimmer_gate_real_test PROPERTIES SKIP_RETURN_CODE 77)

# The room planned for the CUDA graphs against what they take, on the real artifact.
infernix_add_test(infernix_muse_glimmer_graph_memory_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_graph_memory_real.cpp"
  LIBRARIES infernix_engine)
set_tests_properties(infernix_muse_glimmer_graph_memory_real_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME infernix_muse_glimmer_memory_census_real_test COMMAND infernix_muse_glimmer_graph_memory_real_test --census)
set_tests_properties(infernix_muse_glimmer_memory_census_real_test PROPERTIES LABELS "gpu;real" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 900)

# Native DFlash2 contract only: no artifact payloads, CUDA execution, or Engine dispatch.
infernix_add_test(infernix_muse_glimmer_dflash2_native_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash2_native.cpp"
  LIBRARIES infernix_muse_glimmer_contract
  ARGS "${PROJECT_SOURCE_DIR}")

infernix_add_test(infernix_muse_glimmer_text_kernels_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_text_kernels.cu"
  LIBRARIES infernix_ops infernix_core)
set_tests_properties(infernix_muse_glimmer_text_kernels_test PROPERTIES SKIP_RETURN_CODE 77)
# Experimental host references only; these targets never enable the model or media in Engine.
infernix_add_test(infernix_muse_glimmer_vision_cpu_reference_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_cpu_reference.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/vision/lanczos_rgb24.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/vision/media_preparation.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/vision/media_cpu.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/vision/video_sampling.cpp"
  LIBRARIES infernix_media_decode infernix::json
  NEEDS_SOURCE_DIR)

infernix_add_test(infernix_muse_glimmer_vision_tower_partial_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_tower_partial.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/vision/tower_plan.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/vision/tower_forward.cpp"
  LIBRARIES infernix_core infernix::json
  NEEDS_SOURCE_DIR)
if(MSVC)
  target_compile_options(infernix_muse_glimmer_vision_tower_partial_test PRIVATE /fp:strict)
else()
  target_compile_options(infernix_muse_glimmer_vision_tower_partial_test PRIVATE -ffp-contract=off -fno-fast-math)
endif()

infernix_add_test(infernix_muse_glimmer_vision_codec_reference_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_codec_reference.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/vision/lanczos_rgb24.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/vision/media_preparation.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/vision/media_cpu.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/vision/video_sampling.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/vision/video_codec.cpp"
  LIBRARIES infernix_media_decode
  NEEDS_SOURCE_DIR)

# Explicit maintainer capture tool, not a default build or CTest entry.
add_executable(muse_route_bench EXCLUDE_FROM_ALL "${CMAKE_CURRENT_LIST_DIR}/muse_route_bench.cpp")
infernix_test_includes(muse_route_bench)
target_link_libraries(muse_route_bench PRIVATE
  infernix_engine infernix_model_runtime infernix_ops infernix_core)

add_executable(muse_export_score EXCLUDE_FROM_ALL
  "${CMAKE_CURRENT_LIST_DIR}/muse_export_score.cpp")
infernix_test_includes(muse_export_score)
target_link_libraries(muse_export_score PRIVATE
  infernix_engine infernix_model_runtime infernix_ops infernix_core)


infernix_add_test(infernix_muse_glimmer_vision_cuda_schedule_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_cuda_schedule.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/vision/cuda_geometry.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/vision/tower_plan.cpp"
  LIBRARIES infernix_core)
infernix_op_oracle_options(infernix_muse_glimmer_vision_cuda_schedule_test)

infernix_add_test(infernix_muse_glimmer_media_tokens_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_media_tokens.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/vision/media_tokens.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/vision/media_preparation.cpp")

infernix_add_test(infernix_muse_glimmer_vision_mxfp8_tc_geometry_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_mxfp8_tc_geometry.cpp")
option(INFERNIX_MUSE_SM120A_VISION_MXFP8 "Build private Muse mixed vision Tensor Core test" OFF)
if(INFERNIX_MUSE_SM120A_VISION_MXFP8)
  if(NOT CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)120a(-real)?($|;)")
    message(FATAL_ERROR "Muse vision MXFP8 qualification requires SM120a")
  endif()
  infernix_add_test(infernix_muse_glimmer_vision_mxfp8_tc_device_test GPU
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_mxfp8_tc_device.cpp"
            "${PROJECT_SOURCE_DIR}/src/models/muse_glimmer/vision/packed_linear.cu"
            "${PROJECT_SOURCE_DIR}/src/ops/linear/mxfp8/mxfp8_format.cpp"
    LIBRARIES infernix_core)
  target_compile_definitions(infernix_muse_glimmer_vision_mxfp8_tc_device_test PRIVATE INFERNIX_MUSE_VISION_MX_SM120A)
  target_compile_options(infernix_muse_glimmer_vision_mxfp8_tc_device_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
  set_tests_properties(infernix_muse_glimmer_vision_mxfp8_tc_device_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;experimental")
endif()

# The projected media rows' scatter into the embeddings, and the plan of a prompt call's share of them.
set(muse_dir "${PROJECT_SOURCE_DIR}/src/models/muse_glimmer")
infernix_add_test(infernix_muse_glimmer_media_scatter_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_prefill_cuda.cpp"
          "${muse_dir}/vision/cuda_media_scatter.cu"
  LIBRARIES infernix_core)
set_tests_properties(infernix_muse_glimmer_media_scatter_test PROPERTIES SKIP_RETURN_CODE 77)
infernix_add_test(infernix_muse_glimmer_vision_prefill_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_prefill.cpp"
          "${muse_dir}/vision/vision_prefill.cpp"
          "${muse_dir}/vision/cuda_media_scatter.cpp"
          "${muse_dir}/vision/media_tokens.cpp"
          "${muse_dir}/vision/media_preparation.cpp"
  LIBRARIES infernix_core)

# The target's fused residual and norm, against the two Ops it replaces.
infernix_add_test(infernix_muse_glimmer_residual_rms_fused_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_residual_rms_fused.cpp"
  LIBRARIES infernix_core infernix_ops)
set_tests_properties(infernix_muse_glimmer_residual_rms_fused_test PROPERTIES SKIP_RETURN_CODE 77)

# The vision tower on the real weights against the CPU reference, from patch bytes to the prompt's embeddings.
infernix_add_test(infernix_muse_glimmer_vision_tower_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_tower_real.cpp"
          "${muse_dir}/vision/tower_forward.cpp"
  LIBRARIES infernix_model_runtime infernix_ops infernix_artifact infernix_core)
set_tests_properties(infernix_muse_glimmer_vision_tower_real_test PROPERTIES SKIP_RETURN_CODE 77)

# One to eight lanes, the drafter, the prefix cache and pause with Replay on the real artifact: a request's tokens never
# depend on them.
infernix_add_test(infernix_muse_glimmer_lossless_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lossless_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix_ops infernix_core infernix::json
  ARGS "${CMAKE_CURRENT_LIST_DIR}/fixtures")
set_tests_properties(infernix_muse_glimmer_lossless_real_test PROPERTIES SKIP_RETURN_CODE 77)
infernix_add_test(infernix_muse_glimmer_program_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_program_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix_ops infernix_core infernix::json
  ARGS "${CMAKE_CURRENT_LIST_DIR}/fixtures")
set_tests_properties(infernix_muse_glimmer_program_real_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME infernix_muse_glimmer_controls_real_test
  COMMAND infernix_muse_glimmer_program_real_test "${CMAKE_CURRENT_LIST_DIR}/fixtures" --controls)
set_tests_properties(infernix_muse_glimmer_controls_real_test PROPERTIES LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
