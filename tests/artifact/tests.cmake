infernix_add_test(infernix_artifact_reader_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_reader.cpp"
  LIBRARIES infernix_artifact)

infernix_add_test(infernix_artifact_peft_lora_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_peft_lora.cpp"
  LIBRARIES infernix_artifact)

# The ablation sidecar reader (--ablate, docs/ablate.md) on synthetic sidecars: every refusal names its cause.
infernix_add_test(infernix_artifact_ablate_sidecar_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ablate_sidecar.cpp"
  LIBRARIES infernix_artifact)

infernix_add_test(infernix_artifact_materialization_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_materialization.cpp" "${CMAKE_CURRENT_LIST_DIR}/materialization_cuda_errors.cpp"
  LIBRARIES infernix_artifact)

if(NOT WIN32)
target_link_options(infernix_artifact_materialization_test PRIVATE
  "LINKER:--wrap=cudaMalloc"
  "LINKER:--wrap=cudaMallocHost"
  "LINKER:--wrap=cudaFree"
  "LINKER:--wrap=cudaFreeHost"
  "LINKER:--wrap=cudaEventCreateWithFlags"
  "LINKER:--wrap=cudaEventRecord"
  "LINKER:--wrap=cudaMemcpyAsync"
  "LINKER:--wrap=cudaStreamSynchronize")
endif()

add_test(NAME infernix_artifact_writer_interop_test
  COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/writer_interop.py"
    $<TARGET_FILE:infernix_artifact_materialization_test>)
set_property(TEST infernix_artifact_writer_interop_test APPEND PROPERTY LABELS gpu)

set_tests_properties(
  infernix_artifact_writer_interop_test
  PROPERTIES SKIP_RETURN_CODE 77)

set_tests_properties(
  infernix_artifact_materialization_test
  PROPERTIES SKIP_RETURN_CODE 77)

# The ggml expert banks' formats and record geometry: tools/artifact/layouts.py and the C++ weight_geometry agree.
add_test(NAME infernix_artifact_ggml_expert_interop_test
  COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/ggml_expert_interop.py"
    $<TARGET_FILE:infernix_artifact_reader_test>)
set_property(TEST infernix_artifact_ggml_expert_interop_test APPEND PROPERTY LABELS cpu)

# Flash-Next expert banks and block-scaled FP8 written by Python and accepted by the C++ reader.
add_test(NAME infernix_artifact_flash_next_interop_test
  COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/flash_next_interop.py"
    $<TARGET_FILE:infernix_artifact_reader_test>)
set_property(TEST infernix_artifact_flash_next_interop_test APPEND PROPERTY LABELS cpu)
