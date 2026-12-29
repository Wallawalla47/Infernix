# Muse Glimmer 1.5's target attention alone, over synthetic keys at the shapes of prompt calls. No artifact.
add_executable(infernix_muse_target_attention_bench
  "${CMAKE_CURRENT_LIST_DIR}/target_attention_bench.cpp")
infernix_internal_includes(infernix_muse_target_attention_bench)
target_link_libraries(infernix_muse_target_attention_bench PRIVATE
  infernix_engine infernix_model_runtime infernix_core)
