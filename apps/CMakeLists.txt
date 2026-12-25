# Build id is stamped at BUILD time (see cmake/GenerateBuildId.cmake) into a
# generated header, so it always reflects the tree actually being compiled -- not
# a stale configure-time value. Every product binary records it in its startup
# log ("build <id>"); stamping one target stamps the shared header all of them
# use. The header is only rewritten when its content changes, so each main.cpp
# recompiles only when the id actually changes.
set(INFERNIX_BUILD_ID_HEADER "${CMAKE_BINARY_DIR}/generated/infernix_build_id.h")
add_custom_target(infernix_build_id_stamp ALL
  COMMAND ${CMAKE_COMMAND}
          -DSRC_DIR=${CMAKE_SOURCE_DIR}
          -DOUT=${INFERNIX_BUILD_ID_HEADER}
          -DCUDA_COMPILER_VERSION=${CMAKE_CUDA_COMPILER_VERSION}
          -P ${CMAKE_SOURCE_DIR}/cmake/GenerateBuildId.cmake
  BYPRODUCTS ${INFERNIX_BUILD_ID_HEADER}
  COMMENT "Stamping INFERNIX build id from git (build-time)"
  VERBATIM)

add_executable(infernix
  cli/main.cpp
  cli/options.cpp)
infernix_internal_includes(infernix)
target_link_libraries(infernix PRIVATE
  infernix_engine
  infernix_product_config
  infernix_product_logging
  infernix_product_prompt_input
  infernix_grammar
  infernix::json)
add_dependencies(infernix infernix_build_id_stamp)
target_sources(infernix PRIVATE ${INFERNIX_BUILD_ID_HEADER})
target_include_directories(infernix PRIVATE ${CMAKE_BINARY_DIR}/generated)
infernix_stage_runtime_dlls(infernix)
# The prompt and path arguments reach the program as UTF-8 on Windows whatever the system's ANSI code page
# (RX-740); the launcher already reads the wide command line itself.
infernix_utf8_manifest(infernix)

add_executable(infernix-serve serve/main.cpp)
add_dependencies(infernix-serve infernix_build_id_stamp)
# List the generated header as a source so MSBuild treats it as a real input of this target and
# recompiles main.cpp whenever the stamped id changes (the add_dependencies edge alone orders the
# projects but does not make the header a tracked input).
target_sources(infernix-serve PRIVATE ${INFERNIX_BUILD_ID_HEADER})
infernix_internal_includes(infernix-serve)
target_include_directories(infernix-serve PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party
  ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib
  ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(infernix-serve PRIVATE infernix_serve infernix_product_config infernix_product_logging)
infernix_stage_runtime_dlls(infernix-serve)
infernix_utf8_manifest(infernix-serve)

# A thread's stack on Windows is the program's own, 1 MiB unless the linker is told otherwise; on Linux it is 8 MiB. A
# request's schema, grammar and template are walked by recursion on the HTTP threads and the compile workers. Their depth is
# limited (kMaxSchemaLevels, kMaxJsonNesting); this leaves the same room above the limits on both. Reserved, not committed.
if(WIN32)
  foreach(program infernix infernix-serve)
    target_link_options(${program} PRIVATE "LINKER:/STACK:8388608")
  endforeach()
endif()

# The launcher: web UI and model-switching endpoint in front of infernix-serve (docs/launcher.md).
add_executable(infernix-launcher launcher/main.cpp)
add_dependencies(infernix-launcher infernix_build_id_stamp)
target_sources(infernix-launcher PRIVATE ${INFERNIX_BUILD_ID_HEADER})
infernix_internal_includes(infernix-launcher)
target_include_directories(infernix-launcher PRIVATE ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(infernix-launcher PRIVATE infernix_launcher ${INFERNIX_CURL_TARGET})
infernix_stage_runtime_dlls(infernix-launcher)

add_executable(infernix-perplexity
  perplexity/main.cpp
  perplexity/corpus.cpp
  perplexity/evaluation.cpp
  perplexity/distribution.cpp
  perplexity/output_paths.cpp)
infernix_internal_includes(infernix-perplexity)
target_include_directories(infernix-perplexity PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party
  ${CMAKE_CURRENT_SOURCE_DIR}/perplexity
  ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(infernix-perplexity PRIVATE
  infernix_engine infernix_artifact infernix_product_logging infernix::json)
add_dependencies(infernix-perplexity infernix_build_id_stamp)
target_sources(infernix-perplexity PRIVATE ${INFERNIX_BUILD_ID_HEADER})
infernix_stage_runtime_dlls(infernix-perplexity)
infernix_utf8_manifest(infernix-perplexity)

# The IQS-2 certification measurements (docs/maintainer/model-quality.md §6): references, prefill and
# decode arms per position; tools/quality/iqs.py decides.
add_executable(infernix-certify
  certify/main.cpp
  certify/iqs_corpus.cpp
  certify/llama_kld.cpp
  perplexity/distribution.cpp
  perplexity/output_paths.cpp)
infernix_internal_includes(infernix-certify)
target_include_directories(infernix-certify PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party
  ${CMAKE_CURRENT_SOURCE_DIR}/certify
  ${CMAKE_CURRENT_SOURCE_DIR}/perplexity
  ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(infernix-certify PRIVATE infernix_engine infernix::json)
add_dependencies(infernix-certify infernix_build_id_stamp)
target_sources(infernix-certify PRIVATE ${INFERNIX_BUILD_ID_HEADER})
infernix_stage_runtime_dlls(infernix-certify)
infernix_utf8_manifest(infernix-certify)
