add_library(infernix_runtime_support STATIC
  engine/context_cache/context_cost.cpp
  engine/context_cache/context_cost_defaults.cpp
  engine/kv_capacity.cpp
  engine/public_types.cpp
  prefix_cache/block_hash.cpp
  prefix_cache/cache_ledger.cpp
  prefix_cache/lane_cache.cpp
  prefix_cache/host_slab_store.cpp
  prefix_cache/paged_cache.cpp
  prefix_cache/persist_file.cpp
  prefix_cache/prefix_index.cpp
  prefix_cache/prefix_index_host.cpp
  prefix_cache/prefix_index_invariants.cpp
  prefix_cache/prefix_index_persist.cpp
  prefix_cache/prefix_index_ssd.cpp
  prefix_cache/ssd_tier.cpp
  prefix_cache/ssd_write_budget.cpp
  prefix_cache/fp32_row_codec.cpp
  prefix_cache/source_policy.cpp
  prefix_cache/tap_planner.cpp
  speculative/ngram.cpp
  speculative/ngram_listings.cpp
  speculative/record_predictor.cpp
)
infernix_internal_includes(infernix_runtime_support)
target_link_libraries(infernix_runtime_support PUBLIC infernix_core PRIVATE infernix::json infernix_utf8proc)

# Public Engine and common contracts; model execution remains in the model layer.
# Which model kinds each launch option applies to (include/infernix/option_table.h): the Engine's starts and
# infernix-serve enforce it; the launcher's test reads its JSON (the launcher itself reads it from infernix-serve).
add_library(infernix_option_table STATIC contract/option_table.cpp)
infernix_internal_includes(infernix_option_table)
target_include_directories(infernix_option_table PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(infernix_option_table PRIVATE infernix::json)

add_library(infernix_engine STATIC
  engine/engine_plan.cpp
  engine/instance_common.cpp
  engine/expert_memory.cpp
  engine/model_instance.cpp
  engine/process_identity.cpp
  engine/qwen4_instance.cpp
  engine/inkling2_instance.cpp
  engine/mistral5_instance.cpp
  engine/muse_glimmer_instance.cpp
  engine/model_families.cpp
  engine/model_shelf.cpp
  contract/sampling.cpp
  engine/engine.cpp
)
infernix_internal_includes(infernix_engine)
target_include_directories(infernix_engine PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(infernix_engine PUBLIC infernix_option_table)
target_link_libraries(infernix_engine PRIVATE
  infernix_model_runtime
  infernix_artifact
  infernix_core
  infernix_runtime_support
  infernix_ops
  infernix_text
  infernix_media_decode)
add_library(infernix::engine ALIAS infernix_engine)
