find_package(Python3 REQUIRED COMPONENTS Interpreter)

include(cmake/InfernixTests.cmake)
include(cmake/CoreTests.cmake)
include(artifact/tests.cmake)
include(cmake/RuntimeTests.cmake)
include(cmake/ProductTests.cmake)
include(cmake/BenchSupportTests.cmake)
include(models/conformance/tests.cmake)
include(models/inkling2/tests.cmake)
include(models/mistral5/tests.cmake)
include(models/muse_glimmer/tests.cmake)
include(models/qwen3_5/tests.cmake)
include(models/qwen4/tests.cmake)
include(ops/tests.cmake)
infernix_finish_real_families()
# Machine probes of the Qwen3.8-Flash-Next memory track, built beside the tests.
include(${PROJECT_SOURCE_DIR}/tools/flash_next_probe/probes.cmake)
include(${PROJECT_SOURCE_DIR}/tools/kernel_routes/kernel_routes.cmake)

# One reservation for this CTest invocation, not one per executable. Use the
# base interpreter: on Windows a venv's redirector would be the fixture's
# parent instead of CTest. The fixture needs only the standard library.
execute_process(COMMAND "${Python3_EXECUTABLE}" -S -c "import sys; print(sys._base_executable)"
  OUTPUT_VARIABLE session_python OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/cmake/GpuSession.cmake")
add_test(NAME infernix_gpu_session
  COMMAND "${session_python}" -S "${PROJECT_SOURCE_DIR}/tools/gpu_session.py" --ctest)
set_tests_properties(infernix_gpu_session PROPERTIES
  FIXTURES_SETUP infernix_gpu LABELS gpu TIMEOUT 86400)

# Suite-wide scheduling rules, applied after every registration so new entries follow them:
# - an entry that loads a real artifact (name contains "_real") holds most of the device and its
#   pinned host memory, so it runs alone (RUN_SERIAL), labelled "gpu;real" (`ctest -LE real`
#   runs the rest) and skips (77) without its artifact;
# - one that is registered CPU reads a real model's resource files and no device: it keeps its label ("cpu;real"), so
#   `ctest -L cpu` runs it, and runs beside others;
# - every entry has a timeout, so a hung wait fails its entry instead of stalling the run.
get_property(infernix_registered_tests DIRECTORY PROPERTY TESTS)
foreach(test_name IN LISTS infernix_registered_tests)
  get_test_property(${test_name} LABELS test_labels)
  # A real family's single-case entries (label real_case) stay out of `-L real -LE real_case`: its groups run them;
  # a further artifact's pass (label artifact_pass) runs with `-L artifact_pass` alone.
  get_test_property(${test_name} INFERNIX_OWN_LABELS own_labels)
  if(test_name MATCHES "_real" AND NOT "real_case" IN_LIST test_labels AND NOT "artifact_pass" IN_LIST test_labels
     AND NOT own_labels)
    if("cpu" IN_LIST test_labels)
      set_tests_properties(${test_name} PROPERTIES LABELS "cpu;real" SKIP_RETURN_CODE 77)
    else()
      set_tests_properties(${test_name} PROPERTIES
        RUN_SERIAL TRUE LABELS "gpu;real" SKIP_RETURN_CODE 77)
    endif()
  endif()
  # Every entry says whether it needs a CUDA device (infernix_add_test's CPU / GPU), so `ctest -LE gpu` runs no
  # device test: an unlabelled op test there once crashed two timed A/B arms beside them.
  get_test_property(${test_name} LABELS test_labels)
  if(NOT "cpu" IN_LIST test_labels AND NOT "gpu" IN_LIST test_labels)
    message(FATAL_ERROR "${test_name}: label it cpu or gpu (infernix_add_test's CPU / GPU, or "
                        "set_property(TEST ... APPEND PROPERTY LABELS ...) after an add_test)")
  endif()
  if("cpu" IN_LIST test_labels AND "gpu" IN_LIST test_labels)
    message(FATAL_ERROR "${test_name}: labelled both cpu and gpu")
  endif()
  if("gpu" IN_LIST test_labels AND NOT test_name STREQUAL "infernix_gpu_session")
    set_property(TEST ${test_name} APPEND PROPERTY FIXTURES_REQUIRED infernix_gpu)
  endif()
  get_test_property(${test_name} TIMEOUT test_timeout)
  if(NOT test_timeout)
    if(test_name MATCHES "_real")
      set_tests_properties(${test_name} PROPERTIES TIMEOUT 3600)
    else()
      set_tests_properties(${test_name} PROPERTIES TIMEOUT 900)
    endif()
  endif()
endforeach()

# All test executables share one per-config runtime directory; stage the shared
# FFMPEG/curl DLL closure there once so fully-linked tests resolve their imports
# (the Windows loader only searches the exe's own dir, system dirs and PATH).
infernix_stage_test_runtime_dlls(infernix_device_test)
