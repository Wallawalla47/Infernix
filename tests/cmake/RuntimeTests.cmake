infernix_add_test(infernix_scheduler_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_scheduler.cpp"
  LIBRARIES infernix_runtime_support)

infernix_add_test(infernix_context_cost_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_context_cost.cpp"
  LIBRARIES infernix_runtime_support infernix::json Threads::Threads)

infernix_add_test(infernix_expert_landing_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_expert_landing.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_expert_landing_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 60)

infernix_add_test(infernix_decode_promotions_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_decode_promotions.cpp"
  LIBRARIES infernix_runtime_support)

infernix_add_test(infernix_prefix_cache_index_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_prefix_cache_index.cpp"
  LIBRARIES infernix_runtime_support)

# The prefix cache's Host slab store over a real index and page-locked memory: its release and growth under RAM
# pressure (a CUDA device; skips without one).
infernix_add_test(infernix_host_slab_store_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_host_slab_store.cpp"
  LIBRARIES infernix_runtime_support)
set_tests_properties(infernix_host_slab_store_test PROPERTIES SKIP_RETURN_CODE 77)

# CausalScoreCore's callers over a Program that only records its calls: the order, the window announced as the next
# one, and a stop (a CUDA device for the core's thread, no kernel; skips without one).
infernix_add_test(infernix_causal_score_queue_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_causal_score_queue.cpp"
  LIBRARIES infernix_runtime_support)
set_tests_properties(infernix_causal_score_queue_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)

# The prefix cache's SSD tier driver over a real index and scratch file (CPU and disk only).
# The shared paged prefix cache and its ledger on a few pages: a failed request's withdrawal (GPU).
infernix_add_test(infernix_launch_retirement_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_launch_retirement.cpp"
  LIBRARIES infernix_core)
infernix_add_test(infernix_paged_prefix_cache_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_paged_prefix_cache.cpp"
  LIBRARIES infernix_runtime_support)

infernix_add_test(infernix_ssd_tier_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_ssd_tier.cpp"
  LIBRARIES infernix_runtime_support)

# What the prefix cache keeps for a conversation expected back after a tool call.
infernix_add_test(infernix_queue_holds_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_queue_holds.cpp"
  LIBRARIES infernix_engine)

# A request that waits for the snapshot of a lane computing the same beginning.
infernix_add_test(infernix_sibling_wait_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_sibling_wait.cpp"
  LIBRARIES infernix_engine)

# The block drafters' draft-length policy (--draft-tokens auto with DFlash or DFlash2): the calibrated
# length, the expected tokens of a prefix and the calibration's updates.
infernix_add_test(infernix_copy_policy_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_copy_policy.cpp"
  LIBRARIES infernix_runtime_support)

# The next record of a reply that writes a list, drafted by its fields' rules or from a list in the prompt.
infernix_add_test(infernix_record_predictor_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_record_predictor.cpp"
  LIBRARIES infernix_runtime_support infernix_text)

# The same choice before drafting, for a serial drafter or several requests a round.
infernix_add_test(infernix_draft_depth_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_draft_depth.cpp"
  LIBRARIES infernix_runtime_support)

infernix_add_test(infernix_draft_length_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_draft_length.cpp"
  LIBRARIES infernix_runtime_support)

infernix_add_test(infernix_hybrid_cache_defaults_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_hybrid_cache_defaults.cpp"
  LIBRARIES infernix_engine infernix_core infernix::json)

infernix_add_test(infernix_kv_capacity_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_kv_capacity.cpp"
  LIBRARIES infernix_runtime_support)

# The EngineHost model shelf's reuse key against artifacts rewritten in place (RX-294, RX-295): the executable prints a
# key; model_shelf_interop.py writes the artifacts with the production writer and compares the keys.
add_executable(infernix_model_shelf_test "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_model_shelf.cpp")
infernix_test_includes(infernix_model_shelf_test)
target_link_libraries(infernix_model_shelf_test PRIVATE infernix_engine infernix_artifact)
add_test(NAME infernix_model_shelf_interop_test
  COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/../runtime/model_shelf_interop.py"
    $<TARGET_FILE:infernix_model_shelf_test>)
set_property(TEST infernix_model_shelf_interop_test APPEND PROPERTY LABELS cpu)

# Engine::plan's shared steps (infernix-serve --plan): the start's capacity resolution and refusals.
infernix_add_test(infernix_engine_plan_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_engine_plan.cpp"
  LIBRARIES infernix_engine infernix_runtime_support infernix_core)

infernix_add_test(infernix_sampling_defaults_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_sampling_defaults.cpp"
  LIBRARIES infernix_engine infernix_core)

# The hybrid prefix cache's counters reach RuntimeStats per counter (Flash-Next's taps_retried).
infernix_add_test(infernix_hybrid_runtime_stats_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_hybrid_runtime_stats.cpp"
  LIBRARIES infernix_engine infernix_core infernix::json)

# The Engine worker's lifecycle helpers under host allocation faults and a synthetic clock (RX-309/311/321/322).
infernix_add_test(infernix_engine_worker_lifecycle_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_engine_worker_lifecycle.cpp"
  LIBRARIES infernix_runtime_support)

# Round-3 defect fixes in the engine runtime (RAM monitor readings, option validation, ...), CPU only.
infernix_add_test(infernix_runtime_dr_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_runtime_dr.cpp"
  LIBRARIES infernix_engine infernix_runtime_support infernix_core infernix::json Threads::Threads)

infernix_add_test(infernix_grammar_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_grammar.cpp"
  LIBRARIES infernix_grammar)

infernix_add_test(infernix_regex_choice_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_regex_choice.cpp"
  LIBRARIES infernix_grammar infernix::json)

add_test(NAME infernix_regex_choice_oracle_test
  COMMAND ${CMAKE_COMMAND} -E env
    "INFERNIX_REGEX_PROBE=$<TARGET_FILE:infernix_regex_choice_test>"
    ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/text/test_regex_choice.py)
set_property(TEST infernix_regex_choice_oracle_test APPEND PROPERTY LABELS cpu)

# SHA-256 with and without the CPU's instructions for it (core/digest.h).
infernix_add_test(infernix_digest_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../models/test_digest.cpp"
  LIBRARIES infernix_core)
# The beginning that scoring windows share (models/score_beginning.h).
infernix_add_test(infernix_score_beginning_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../models/test_score_beginning.cpp"
  LIBRARIES infernix_model_runtime)
# The guard on a tool call that never ends (models/call_loop.h).
infernix_add_test(infernix_call_loop_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../models/test_call_loop.cpp"
  LIBRARIES infernix_model_runtime)

# A strict string's length bound, counted (models/bounded_text.h), against its definition.
infernix_add_test(infernix_bounded_text_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../models/test_bounded_text.cpp"
  LIBRARIES infernix_model_runtime infernix::json)

infernix_add_test(infernix_json_schema_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_json_schema.cpp"
  LIBRARIES infernix_grammar infernix::json)

add_test(NAME infernix_json_schema_oracle_test
  COMMAND ${CMAKE_COMMAND} -E env
    "INFERNIX_SCHEMA_PROBE=$<TARGET_FILE:infernix_json_schema_test>"
    ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/text/test_json_schema.py)
set_property(TEST infernix_json_schema_oracle_test APPEND PROPERTY LABELS cpu)

# Random schemas and values: what the constraint admits is valid for the independent validator.
add_test(NAME infernix_random_schemas_test
  COMMAND ${CMAKE_COMMAND} -E env
    "INFERNIX_SCHEMA_PROBE=$<TARGET_FILE:infernix_json_schema_test>"
    ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/text/test_random_schemas.py)
set_property(TEST infernix_random_schemas_test APPEND PROPERTY LABELS cpu)

add_test(NAME infernix_tokenizer_corpus_test
  COMMAND ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/text/test_tokenizer_corpus.py)
set_property(TEST infernix_tokenizer_corpus_test APPEND PROPERTY LABELS cpu)

infernix_add_test(infernix_engine_options_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_engine_options.cpp"
  LIBRARIES infernix_engine infernix_core)

set_tests_properties(infernix_engine_options_test PROPERTIES SKIP_RETURN_CODE 77)
