# Immutable loading and mutable execution have separate compile owners.
# --ablate (docs/ablate.md): the sidecar's binding is Model data for every architecture, its device cuts Parameters.
add_library(infernix_model_loading STATIC registry.cpp ablate/binding.cpp ablate/parameters.cpp bf16_packing.cpp expert_lora_bank.cpp lora_pair.cpp moe_lora.cpp token_lora.cpp
  q8_weights.cpp)
infernix_internal_includes(infernix_model_loading)
target_link_libraries(infernix_model_loading PUBLIC infernix_artifact infernix_text infernix_ops)

# The DFlash2 drafter backbone (dflash2/backbone.h) is shared by the families that bind a DFlash2 companion.
add_library(infernix_model_runtime STATIC ablate/gate.cpp ablate/request_gate.cpp bounded_text.cpp call_loop.cpp dflash2/backbone.cpp digest.cpp
  host_rows.cpp json_argument_stream.cpp media_cache.cpp output_text.cpp published_output.cpp reasoning_loop.cpp tool_parameter_types.cpp tool_policy.cpp turn_grammar.cpp)
infernix_internal_includes(infernix_model_runtime)
target_link_libraries(infernix_model_runtime
  PUBLIC infernix_model_loading infernix_ops infernix_runtime_support
  PRIVATE infernix_media_decode infernix_jinja infernix_grammar infernix_xgrammar)
target_include_directories(infernix_model_runtime PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/cpp)
target_include_directories(infernix_model_runtime SYSTEM PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/3rdparty/picojson)

include(${PROJECT_SOURCE_DIR}/src/runtime/expert_offload/sources.cmake)
include(inkling2/sources.cmake)
include(mistral5/sources.cmake)
include(muse_glimmer/sources.cmake)
include(qwen3_5/loading_sources.cmake)
include(qwen3_5/frontend_sources.cmake)
include(qwen3_5/execution_sources.cmake)
include(qwen3_5/program_sources.cmake)
include(qwen4/program_sources.cmake)
