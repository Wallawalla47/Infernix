# This target deliberately receives no src/, CUDA, artifact, kernel, or target
# include root. It proves that the public product headers stand alone.
add_executable(infernix_public_api_test "${CMAKE_CURRENT_LIST_DIR}/../test_public_api.cpp")
target_include_directories(infernix_public_api_test PRIVATE ${PROJECT_SOURCE_DIR}/include)
# It links the public Engine, as a consumer does, for the out-of-line definitions the options
# own (PrefixCacheSaveControl); infernix::engine exports only the include/ root.
target_link_libraries(infernix_public_api_test PRIVATE infernix::engine)
add_test(NAME infernix_public_api_test COMMAND infernix_public_api_test)
set_property(TEST infernix_public_api_test APPEND PROPERTY LABELS cpu)

infernix_add_test(infernix_launch_context_test GPU SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_launch_context.cu"
  LIBRARIES infernix_core)
set_tests_properties(infernix_launch_context_test PROPERTIES SKIP_RETURN_CODE 77)
infernix_add_test(infernix_device_test GPU       SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_device.cpp"
  LIBRARIES infernix_core)

# Asynchronous unbuffered reads for the SSD expert tier (CPU and disk only).
infernix_add_test(infernix_direct_read_queue_test CPU SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_direct_read_queue.cpp"
  LIBRARIES infernix_core)

# Unbuffered scratch storage for the prefix cache's SSD tier (CPU and disk only).
infernix_add_test(infernix_direct_scratch_file_test CPU SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_direct_scratch_file.cpp"
  LIBRARIES infernix_core)
if(NOT WIN32)
  # The test stands for a file system that refuses O_DIRECT and for one that cannot reserve: its __wrap_open and
  # __wrap_fallocate take the calls of open() and fallocate().
  target_link_options(infernix_direct_scratch_file_test PRIVATE "LINKER:--wrap=open" "LINKER:--wrap=fallocate")
endif()

# Threads started and joined through core/scoped_threads.h (CU-07, RX-18): a refused start under the fault seam stops
# and joins the started ones (the helper, HostWorkerPool, DirectScratchFile). CPU and disk only.
infernix_add_test(infernix_scoped_threads_test CPU SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_scoped_threads.cpp"
  LIBRARIES infernix_core)

# A save's temporary file beside its target (candidates RX-91): created under a new name, so no other file is touched;
# a dead process's leftover removed (CPU and disk only).
infernix_add_test(infernix_temporary_sibling_test CPU SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_temporary_sibling.cpp"
  LIBRARIES infernix_core)

# Unbuffered block reads through a ring (CPU and disk only).
infernix_add_test(infernix_read_only_file_test CPU SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_read_only_file.cpp"
  LIBRARIES infernix_core)

if(WIN32)
  # Direct reads refused at submission with a transient resource error are submitted again; a
  # persistent refusal or another error fails with its code (ReadFile intercepted; ~8.3 s).
  infernix_add_test(infernix_read_only_retry_test CPU SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_read_only_retry.cpp"
    LIBRARIES infernix_core)
endif()

# Pinned host blocks registered whole or in slices at object boundaries (candidates SS-02; a CUDA device).
infernix_add_test(infernix_host_memory_test GPU SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_host_memory.cpp"
  LIBRARIES infernix_core)
set_tests_properties(infernix_host_memory_test PROPERTIES SKIP_RETURN_CODE 77)
# The process page-locking limit (core/page_lock_limit.h): reservations, holds, a Host buffer refused before CUDA.
infernix_add_test(infernix_host_rows_test CPU SOURCES "${CMAKE_CURRENT_LIST_DIR}/../models/test_host_rows.cpp"
  LIBRARIES infernix_model_runtime)
infernix_add_test(infernix_host_rows_allocation_test GPU SOURCES "${CMAKE_CURRENT_LIST_DIR}/../models/test_host_rows.cpp"
  LIBRARIES infernix_model_runtime ARGS --allocate)
infernix_add_test(infernix_page_lock_limit_test CPU SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_page_lock_limit.cpp"
  LIBRARIES infernix_core)

set_tests_properties(infernix_device_test PROPERTIES
  ENVIRONMENT_MODIFICATION "INFERNIX_CUDA_SYNC=unset:")
set(sync_modes spin blocking yield auto)
set(sync_flags 1 4 2 0)
foreach(mode flags IN ZIP_LISTS sync_modes sync_flags)
  add_test(NAME infernix_device_sync_${mode}_test COMMAND infernix_device_test ${flags})
  set_property(TEST infernix_device_sync_${mode}_test APPEND PROPERTY LABELS gpu)
  set_tests_properties(infernix_device_sync_${mode}_test PROPERTIES
    ENVIRONMENT "INFERNIX_CUDA_SYNC=${mode}" SKIP_RETURN_CODE 77)
endforeach()
foreach(mode IN ITEMS invalid empty)
  add_test(NAME infernix_device_sync_${mode}_test COMMAND infernix_device_test --invalid-sync)
  set_property(TEST infernix_device_sync_${mode}_test APPEND PROPERTY LABELS gpu)
endforeach()
set_tests_properties(infernix_device_sync_invalid_test PROPERTIES
  ENVIRONMENT "INFERNIX_CUDA_SYNC=invalid")
set_tests_properties(infernix_device_sync_empty_test PROPERTIES
  ENVIRONMENT "INFERNIX_CUDA_SYNC=")

# INFERNIX_TMP_CONTINUING_PROMPT is parsed where every start lists the switches (temporary_switches::describe): a
# malformed value fails there, a fraction in (0, 1] is read as given, unset is 0.
infernix_add_test(infernix_temporary_switches_test CPU SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_temporary_switches.cpp"
  LIBRARIES infernix_core ARGS 0.25)
set_tests_properties(infernix_temporary_switches_test PROPERTIES ENVIRONMENT "INFERNIX_TMP_CONTINUING_PROMPT=0.25")
infernix_add_test(infernix_lossless_workspace_test CPU SOURCES "${CMAKE_CURRENT_LIST_DIR}/../ops/test_lossless_workspace.cpp"
  LIBRARIES infernix_ops)
add_test(NAME infernix_temporary_switches_unset_test COMMAND infernix_temporary_switches_test 0)
set_property(TEST infernix_temporary_switches_unset_test APPEND PROPERTY LABELS cpu)
set_tests_properties(infernix_temporary_switches_unset_test PROPERTIES
  ENVIRONMENT_MODIFICATION "INFERNIX_TMP_CONTINUING_PROMPT=unset:")
set(malformed_names suffix zero above)
set(malformed_values 0.5x 0 1.5)
foreach(name value IN ZIP_LISTS malformed_names malformed_values)
  add_test(NAME infernix_temporary_switches_${name}_test COMMAND infernix_temporary_switches_test malformed)
  set_property(TEST infernix_temporary_switches_${name}_test APPEND PROPERTY LABELS cpu)
  set_tests_properties(infernix_temporary_switches_${name}_test PROPERTIES
    ENVIRONMENT "INFERNIX_TMP_CONTINUING_PROMPT=${value}")
endforeach()
# A malformed offload switch fails the start of each model that reads it.
set(offload_names link_share cpu_placement)
set(offload_values INFERNIX_TMP_LINK_SHARE=banana INFERNIX_TMP_CPU_PLACEMENT=sideways)
foreach(name value IN ZIP_LISTS offload_names offload_values)
  add_test(NAME infernix_temporary_switches_${name}_test COMMAND infernix_temporary_switches_test offload-malformed)
  set_property(TEST infernix_temporary_switches_${name}_test APPEND PROPERTY LABELS cpu)
  set_tests_properties(infernix_temporary_switches_${name}_test PROPERTIES ENVIRONMENT "${value}")
endforeach()

# The prefill expert stream's gated plans with copy-ahead (candidates BX-09): slots, tables and record bytes; CSF banks'
# records expanded in their slots; CSF banks of layers bound to one parent compressed once (RX-1074).
infernix_add_test(infernix_expert_stream_test GPU SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_expert_stream.cpp"
  "${PROJECT_SOURCE_DIR}/src/runtime/expert_offload/expert_stream.cpp"
  "${PROJECT_SOURCE_DIR}/src/runtime/expert_offload/expert_bank.cpp"
  LIBRARIES infernix_core infernix_ops)
set_tests_properties(infernix_expert_stream_test PROPERTIES SKIP_RETURN_CODE 77)

infernix_add_test(infernix_decode_graph_test GPU SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_decode_graph.cpp"
  LIBRARIES infernix_core)
set_tests_properties(infernix_decode_graph_test PROPERTIES SKIP_RETURN_CODE 77)

infernix_add_test(infernix_decode_graph_gated_test GPU SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_decode_graph_gated.cu"
  LIBRARIES infernix_core)
set_tests_properties(infernix_decode_graph_gated_test PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME infernix_decode_graph_gated_traced_test COMMAND infernix_decode_graph_gated_test --gpu-step-trace)
set_tests_properties(infernix_decode_graph_gated_traced_test PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu)

# --gpu-step-trace: what it says and when, and on the device.
infernix_add_test(infernix_gpu_steps_report_test CPU SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_gpu_steps_report.cpp"
  LIBRARIES infernix_core)
infernix_add_test(infernix_gpu_steps_test GPU SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_gpu_steps.cu"
  LIBRARIES infernix_core)
set_tests_properties(infernix_gpu_steps_test PROPERTIES SKIP_RETURN_CODE 77)
infernix_add_test(infernix_clock_hold_test GPU SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_clock_hold.cu"
  LIBRARIES infernix_core)

if(INFERNIX_PDL_SKEW)
  # The PDL skew build's graph skew (core/pdl_skew.h): stale reads before the wait, none after it.
  infernix_add_test(infernix_pdl_skew_test GPU SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_pdl_skew.cu"
    LIBRARIES infernix_core)
  set_tests_properties(infernix_pdl_skew_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

infernix_add_test(infernix_tensor_test CPU       SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_tensor.cpp"
  LIBRARIES infernix_core)

infernix_add_test(infernix_arena_test GPU        SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_arena.cpp"
  LIBRARIES infernix_core)

infernix_add_test(infernix_layout_test CPU       SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_layout.cpp"
  LIBRARIES infernix_core)

infernix_add_test(infernix_kv_cache_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_kv_cache.cpp"
  LIBRARIES infernix_core)

infernix_add_test(infernix_kv_window_image_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_kv_window_image.cpp"
  LIBRARIES infernix_core)

infernix_add_test(infernix_copy_batch_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_copy_batch.cpp"
  LIBRARIES infernix_core)

infernix_add_test(infernix_block_copy_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_block_copy.cpp"
  LIBRARIES infernix_core)

infernix_add_test(infernix_range_batch_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_range_batch.cpp"
  LIBRARIES infernix_core)

infernix_add_test(infernix_host_context_arena_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_host_context_arena.cpp"
  LIBRARIES infernix_core)

infernix_add_test(infernix_state_store_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_state_store.cpp"
  LIBRARIES infernix_core)

infernix_add_test(infernix_gdn_replay_records_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_gdn_replay_records.cpp"
  LIBRARIES infernix_core)

infernix_add_test(infernix_gdn_replay_promote_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_gdn_replay_promote.cpp"
  LIBRARIES infernix_core)

set_tests_properties(
  infernix_device_test
  infernix_decode_graph_test
  infernix_decode_graph_gated_test
  infernix_arena_test
  infernix_copy_batch_test
  infernix_block_copy_test
  infernix_range_batch_test
  infernix_kv_cache_test
  infernix_host_context_arena_test
  infernix_state_store_test
  infernix_gdn_replay_promote_test
  PROPERTIES SKIP_RETURN_CODE 77)

infernix_add_test(infernix_constraint_validation_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_constraint_validation.cpp"
  LIBRARIES infernix_core)

infernix_add_test(infernix_submission_guards_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_submission_guards.cpp"
  LIBRARIES infernix_core)

infernix_add_test(infernix_joined_threads_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_joined_threads.cpp"
  LIBRARIES infernix_core)

infernix_add_test(infernix_host_timing_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_host_timing.cpp"
  LIBRARIES infernix_core)

infernix_add_test(infernix_host_load_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_host_load.cpp"
  LIBRARIES infernix_core)

infernix_add_test(infernix_cpu_topology_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_cpu_topology.cpp"
  LIBRARIES infernix_core infernix_expert_offload_cache)

infernix_add_test(infernix_io_priority_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_io_priority.cpp"
  LIBRARIES infernix_core)

if(NOT WIN32)
  # The WSL2 adapter facts through DXCore (skips outside WSL2 or without a CUDA device).
  infernix_add_test(infernix_dxcore_adapter_test GPU
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_dxcore_adapter.cpp"
    LIBRARIES infernix_core)
  set_tests_properties(infernix_dxcore_adapter_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

infernix_add_test(infernix_jinja_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_jinja.cpp"
  LIBRARIES infernix_jinja infernix::json)

# One JSON object by syntax alone, numbers of any size kept (RX-51).
infernix_add_test(infernix_json_object_text_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_json_object_text.cpp"
  LIBRARIES infernix_grammar infernix::json)

# The tokenizer's added-token matching, vocabulary overlays and NFC-seam boundaries (RX-284, RX-285, RX-286).
# A long text's repeated words come from a table (tokenizer.cpp, BpeWordMemo): the ids of the same text in short pieces.
infernix_add_test(infernix_tokenizer_words_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_tokenizer_words.cpp"
  LIBRARIES infernix_text infernix::json)
infernix_add_test(infernix_tokenizer_added_tokens_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_tokenizer_added_tokens.cpp"
  LIBRARIES infernix_text infernix::json)

# NFC normalization: its result, its diagnostic and the release of its buffer on allocation failure (RX-472).
infernix_add_test(infernix_unicode_normalize_nfc_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_unicode_normalize_nfc.cpp"
  LIBRARIES infernix_text)

add_test(NAME infernix_cuda_stack_tool_test
  COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/cuda_stack/test_check_cuda_stack.py)
set_property(TEST infernix_cuda_stack_tool_test APPEND PROPERTY LABELS cpu)
# Source layering and the temporary-switch registry (engine-architecture.md, "Source layering").
add_test(NAME infernix_source_rules_check
  COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tools/source_rules/check_source_rules.py check)
set_property(TEST infernix_source_rules_check APPEND PROPERTY LABELS cpu)
add_test(NAME infernix_source_rules_tool_test
  COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/source_rules/test_check_source_rules.py)
set_property(TEST infernix_source_rules_tool_test APPEND PROPERTY LABELS cpu)
# Register spills and local arrays: no kernel of the server may use more per-thread stack or local
# memory, or hold more local stores and loads (SASS STL, LDL) in its code, than
# the platform's list records (tools/cuda_stack/cuda_stack_allowlist.json on Windows,
# tools/cuda_stack/cuda_stack_allowlist_linux.json on Linux).
if(TARGET infernix-serve)
  add_test(NAME infernix_cuda_stack_check
    COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tools/cuda_stack/check_cuda_stack.py check
            $<TARGET_FILE:infernix-serve> --cuobjdump "${CUDAToolkit_BIN_DIR}/cuobjdump${CMAKE_EXECUTABLE_SUFFIX}")
  set_property(TEST infernix_cuda_stack_check APPEND PROPERTY LABELS cpu)
  # The hot kernels' registers (tools/cuda_stack/cuda_register_record*.json; op-development.md, rule 8).
  add_test(NAME infernix_cuda_register_check
    COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tools/cuda_stack/check_cuda_registers.py check
            $<TARGET_FILE:infernix-serve> --cuobjdump "${CUDAToolkit_BIN_DIR}/cuobjdump${CMAKE_EXECUTABLE_SUFFIX}")
  set_property(TEST infernix_cuda_register_check APPEND PROPERTY LABELS cpu)
endif()
add_test(NAME infernix_cuda_register_tool_test
  COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/cuda_stack/test_check_cuda_registers.py)
set_property(TEST infernix_cuda_register_tool_test APPEND PROPERTY LABELS cpu)
add_test(NAME infernix_sass_identity_tool_test
  COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/cuda_stack/test_sass_identity.py)
set_property(TEST infernix_sass_identity_tool_test APPEND PROPERTY LABELS cpu)

add_test(NAME infernix_pdl_wait_tool_test
  COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/cuda_stack/test_check_pdl_wait.py)
set_property(TEST infernix_pdl_wait_tool_test APPEND PROPERTY LABELS cpu)
# PDL waits: no kernel may load, before its griddepcontrol.wait, from a parameter that
# the platform's tools/cuda_stack/pdl_wait_allowlist*.json does not record as reviewed (a producer's output read
# there is a race, whether the source or the compiler put the load above the wait).
if(TARGET infernix_ops AND TARGET infernix_core)
  file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/pdl_wait_objects_$<CONFIG>.txt"
       CONTENT "$<JOIN:$<TARGET_OBJECTS:infernix_ops>;$<TARGET_OBJECTS:infernix_ops_relocatable>;$<TARGET_OBJECTS:infernix_core>,\n>\n")
  add_test(NAME infernix_pdl_wait_check
    COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tools/cuda_stack/check_pdl_wait.py check
            --objects-file "${CMAKE_BINARY_DIR}/pdl_wait_objects_$<CONFIG>.txt"
            --cuobjdump "${CUDAToolkit_BIN_DIR}/cuobjdump${CMAKE_EXECUTABLE_SUFFIX}")
  set_property(TEST infernix_pdl_wait_check APPEND PROPERTY LABELS cpu)
endif()

add_test(NAME infernix_chat_templates_test
  COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/text/test_chat_templates.py
          $<TARGET_FILE:infernix_jinja_test>)
set_property(TEST infernix_chat_templates_test APPEND PROPERTY LABELS cpu)
# Random conversations through every template: the text of Jinja2 with Transformers' settings.
add_test(NAME infernix_random_chats_test
  COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/text/test_random_chats.py
          $<TARGET_FILE:infernix_jinja_test>)
set_property(TEST infernix_random_chats_test APPEND PROPERTY LABELS cpu)
