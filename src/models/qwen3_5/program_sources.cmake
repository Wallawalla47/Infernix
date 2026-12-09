target_sources(infernix_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/ngram.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/measurement.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/state/decoder_state.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/state/state_image.cpp"

  "${CMAKE_CURRENT_LIST_DIR}/program/program.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/program_impl.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/context_work.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/ledger_splits.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/round_buffers.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/vision_control.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/graphs.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/prefill.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/constraint.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/decode.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/grammar_masks.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/offload.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/elastic_kv.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/dynamic_ablation.cpp"

  "${CMAKE_CURRENT_LIST_DIR}/program/planning/fast_paths.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/planning/startup.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/planning/graph_profiles.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/planning/request_plan.cpp"

  "${CMAKE_CURRENT_LIST_DIR}/program/storage/sequence.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/storage/draft_context.cpp"

  "${CMAKE_CURRENT_LIST_DIR}/program/transactions/context_transaction.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/transactions/binding.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/transactions/commit.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/transactions/pause.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/transactions/replay.cpp"

  "${CMAKE_CURRENT_LIST_DIR}/program/speculative/mtp.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/speculative/mtp_draft_policy.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/speculative/mtp_confidence_policy.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/speculative/dflash_width_policy.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/speculative/target_verification.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/speculative/tree_width_controller.cpp"

  "${CMAKE_CURRENT_LIST_DIR}/program/prefix/block_keys.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/prefix/hybrid_cache.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/prefix/hybrid_host_layout.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/prefix/hybrid_persist.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/prefix/hybrid_program.cpp"
)

# The Qwen3.5-122B-A10B's calibrated expert order (the expert cache's cold-start seed, offload design §9.2.1;
# generated data in program/calibrated_order.inc) is host-only data over the shared expert cache; its test links it.
add_library(infernix_qwen3_5_calibrated_order STATIC
  "${CMAKE_CURRENT_LIST_DIR}/program/calibrated_order.cpp")
infernix_internal_includes(infernix_qwen3_5_calibrated_order)
target_link_libraries(infernix_qwen3_5_calibrated_order PUBLIC infernix_expert_offload_cache)
target_link_libraries(infernix_model_runtime PUBLIC infernix_qwen3_5_calibrated_order)
