infernix_add_test(infernix_ngram_proposer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_proposer.cpp")

# N-gram trees on the host: the proposer's candidates and the tree rows they build.
infernix_add_test(infernix_ngram_tree_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_tree.cpp"
  LIBRARIES infernix_ops)

infernix_add_test(infernix_ngram_archive_test SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/test_ngram_archive.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/ngram.cpp")

# Fast-path selection rules: where each path applies and which configurations qualify it, and the routes
# --a8-activations gives each configuration.
infernix_add_test(infernix_qwen3_5_fast_paths_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fast_paths.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix::json)

# The Qwen3.5-122B-A10B's calibrated expert order (offload design §9.2.1): its shape guard and conversion, the
# built-in table, and a saved state's precedence over it at the warm start (host only).
infernix_add_test(infernix_qwen3_5_calibrated_order_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_calibrated_order.cpp"
  LIBRARIES infernix_qwen3_5_calibrated_order)

# idle-wide-prefill planning rules: the idle width ladder and the flexible-tap step limit.
infernix_add_test(infernix_qwen3_5_idle_prefill_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_idle_prefill.cpp")

# The prefix cache's online cost corrections: the measured Host-to-Device rate and the prefill scale (host only).
infernix_add_test(infernix_qwen3_5_online_cost_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_online_cost.cpp")

infernix_add_test(infernix_qwen3_5_tree_width_controller_test SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/test_tree_width_controller.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/program/speculative/tree_width_controller.cpp")

# adaptive-mtp draft-length policy (host logic only).
infernix_add_test(infernix_qwen3_5_mtp_draft_policy_test SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/test_mtp_draft_policy.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/program/speculative/mtp_draft_policy.cpp")

# Confidence-gated MTP extents (host logic only).
infernix_add_test(infernix_qwen3_5_mtp_confidence_policy_test SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/test_mtp_confidence_policy.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/program/speculative/mtp_confidence_policy.cpp")

# The adaptive-dflash verify-width policy: its width ladders, the rate-maximizing choice against an
# exhaustive evaluation, row limits, probes and calibration updates.
infernix_add_test(infernix_qwen3_5_dflash_width_policy_test SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/test_dflash_width_policy.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/program/speculative/dflash_width_policy.cpp"
  LIBRARIES infernix_core)

infernix_add_test(infernix_ngram_graph_planning_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_graph_planning.cpp"
  LIBRARIES infernix_engine infernix_core infernix::json)
add_test(NAME infernix_ngram_graph_planning_real
  COMMAND infernix_ngram_graph_planning_test --real)
set_tests_properties(infernix_ngram_graph_planning_real PROPERTIES SKIP_RETURN_CODE 77)

foreach(check lifecycle archive thinking stop_chat concurrent)
  infernix_add_test(infernix_ngram_${check}_real
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_${check}_real.cpp"
    LIBRARIES infernix_engine)
  set_tests_properties(infernix_ngram_${check}_real PROPERTIES SKIP_RETURN_CODE 77)
endforeach()

infernix_add_test(infernix_qwen3_5_loading_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loading_real.cpp"
  LIBRARIES infernix_model_loading)

infernix_add_test(infernix_qwen3_5_loading_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loading.cpp"
  LIBRARIES infernix_model_loading)

# --lora: a PEFT adapter's modules bound to a Qwen3.5 text configuration, and every refusal (host only).
infernix_add_test(infernix_qwen3_5_lora_binding_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lora_binding.cpp"
  LIBRARIES infernix_model_loading infernix::json)

infernix_add_test(infernix_qwen3_5_frontend_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES infernix_engine infernix_core infernix::json)

# The reasoning-loop guard's repeated-passage measure (CPU only).
infernix_add_test(infernix_qwen3_5_reasoning_loop_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_reasoning_loop.cpp"
  LIBRARIES infernix_model_runtime)

infernix_add_test(infernix_qwen3_5_runtime_mechanisms_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_runtime_mechanisms.cpp"
  LIBRARIES infernix_engine infernix_core infernix::json)

infernix_add_test(infernix_qwen3_5_state_image_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_state_image.cpp"
  LIBRARIES infernix_engine infernix_core)

infernix_add_test(infernix_qwen3_5_state_image_layout_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_state_image_layout.cpp"
  LIBRARIES infernix_engine infernix_core)

infernix_add_test(infernix_qwen3_5_context_store_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_context_store.cpp"
  LIBRARIES infernix_engine infernix_core)

infernix_add_test(infernix_qwen3_5_native_transactions_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_native_transactions.cpp"
  LIBRARIES infernix_model_runtime infernix_model_loading infernix_core)

infernix_add_test(infernix_qwen3_5_prefix_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_prefix_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)

infernix_add_test(infernix_qwen3_5_prefill_group_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_prefill_group_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)

infernix_add_test(infernix_qwen3_5_preemption_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_preemption_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix::json)

infernix_add_test(infernix_qwen3_5_grammar_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_grammar_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix::json)

infernix_add_test(infernix_qwen3_5_tools_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_tools_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix::json)

infernix_add_test(infernix_qwen3_5_hybrid_prefix_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_hybrid_prefix_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)

infernix_add_test(infernix_qwen3_5_invariance_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_invariance_real.cpp"
  LIBRARIES infernix_engine)

# A continuation resumed from the prefix cache after speculative decoding against a cold run (the
# artifact must hold both drafters).
infernix_add_test(infernix_qwen3_5_resume_cold_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_resume_cold_real.cpp"
  LIBRARIES infernix_engine
  ARGS mtp dflash2)

set_tests_properties(
  infernix_qwen3_5_hybrid_prefix_real_test infernix_qwen3_5_invariance_real_test
  infernix_qwen3_5_resume_cold_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

# A KV window (vq2) with no drafter: a generation prompt's trimmed last layer stores its skipped columns through the
# batched append, which finds the window's row by slot (it failed every such prompt from 2026-11-12 to 11-17), and
# the pair window keeps the cut there (hybrid spec §7.10).
add_test(NAME infernix_qwen3_5_hybrid_prefix_vq2_real_test COMMAND infernix_qwen3_5_hybrid_prefix_real_test)
set_tests_properties(infernix_qwen3_5_hybrid_prefix_vq2_real_test PROPERTIES
  ENVIRONMENT "INFERNIX_HYBRID_KV_DTYPE=vq2;INFERNIX_HYBRID_REAL_SCENARIO=pair-window"
  SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real")

# Recovery from a unit out of device memory (fix sweep FS-01): an injected shortage at a sweep of CUDA_CHECK
# counts fails the request in flight, the Engine keeps serving with an intact prefix cache, a queued request
# completes, and eight failures in a row stop the Engine (tests/memory_exhausted_recovery.h).
infernix_add_test(infernix_qwen3_5_memory_exhausted_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_memory_exhausted_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_qwen3_5_memory_exhausted_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 1800)

# --ablate on each Qwen3.5-family artifact (docs/ablate.md): the dense 27B, the 35B-A3B and the 122B-A10B with the
# drafters each holds; INFERNIX_TEST_LORA adds the dense entry's --lora check.
infernix_add_test(infernix_qwen3_5_ablate_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_ablate_real.cpp"
  LIBRARIES infernix_engine infernix::json
  ARGS dense mtp dflash2)
add_test(NAME infernix_qwen3_5_ablate_moe_real_test COMMAND infernix_qwen3_5_ablate_real_test moe mtp dflash)
add_test(NAME infernix_qwen3_5_ablate_offloaded_real_test COMMAND infernix_qwen3_5_ablate_real_test offloaded mtp dflash2)
set_tests_properties(infernix_qwen3_5_ablate_real_test infernix_qwen3_5_ablate_moe_real_test
  infernix_qwen3_5_ablate_offloaded_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

infernix_add_test(infernix_qwen3_5_score_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_score_real.cpp"
  LIBRARIES infernix_engine)
# The same checks on the offloaded artifact (the 122B-A10B): its scoring keeps the 16,384-token default chunk.
add_test(NAME infernix_qwen3_5_score_offloaded_real_test COMMAND infernix_qwen3_5_score_real_test offloaded)

infernix_add_test(infernix_qwen3_5_lossless_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_lossless_real.cpp"
  LIBRARIES infernix_engine)

infernix_add_test(infernix_qwen3_5_lossless_generation_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_lossless_generation_real.cpp"
  LIBRARIES infernix_engine)

# Speculation invariance of the reproducible route: every drafter against one plain run (the artifact
# must hold them).
add_executable(infernix_qwen3_5_speculation_invariance_real_test
  "${CMAKE_CURRENT_LIST_DIR}/test_engine_speculation_invariance_real.cpp")
infernix_test_includes(infernix_qwen3_5_speculation_invariance_real_test)
target_link_libraries(infernix_qwen3_5_speculation_invariance_real_test PRIVATE infernix_engine)
add_test(NAME infernix_qwen3_5_speculation_invariance_real_test
  COMMAND infernix_qwen3_5_speculation_invariance_real_test mtp mtp-cut mtp-sampled dflash2 dflash2-ngram
  dflash2-ngram15 dflash2-ngram16 dflash2-ngram63)
set_tests_properties(infernix_qwen3_5_speculation_invariance_real_test PROPERTIES SKIP_RETURN_CODE 77)
# The same against a DSpine drafter artifact (INFERNIX_TEST_DSPINE_DRAFTER, for the 27B; skipped without it).
add_test(NAME infernix_qwen3_5_speculation_invariance_dspine_real_test
  COMMAND infernix_qwen3_5_speculation_invariance_real_test dspine dspine-ngram)
set_tests_properties(infernix_qwen3_5_speculation_invariance_dspine_real_test PROPERTIES SKIP_RETURN_CODE 77)

infernix_add_test(infernix_qwen3_5_readout_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_readout_real.cpp"
  LIBRARIES infernix_engine)

set_tests_properties(
  infernix_qwen3_5_readout_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

infernix_add_test(infernix_qwen3_5_constraint_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_constraint_real.cpp"
  LIBRARIES infernix_engine)

set_tests_properties(
  infernix_qwen3_5_constraint_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

infernix_add_test(infernix_qwen3_5_vision_workspace_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_workspace.cpp"
  LIBRARIES infernix_model_runtime infernix_engine)

infernix_add_test(infernix_qwen3_5_dflash2_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_dflash2_real.cpp"
  LIBRARIES infernix_engine)

# DFlash2 tree verification at K=7 over every batch-size route, on the INT8, K8V4, NVFP4, VQ2 and
# K4V2 caches.
foreach(kv IN ITEMS int8 k8v4 nvfp4 vq2 k4v2)
  add_test(NAME infernix_qwen3_5_dflash2_tree_${kv}_real_test
    COMMAND infernix_qwen3_5_dflash2_real_test 7 1 1 4 ${kv} 0 3 16,12,12,10)
  list(APPEND infernix_qwen3_5_tree_real_tests infernix_qwen3_5_dflash2_tree_${kv}_real_test)
endforeach()
add_test(NAME infernix_qwen3_5_dflash2_tree_auto_real_test
  COMMAND infernix_qwen3_5_dflash2_real_test 7 1 1 4 int8 0 3 auto)

# Greedy tree-decoded streams against the target's own greedy choice at every position.
infernix_add_test(infernix_qwen3_5_dflash2_tree_greedy_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_dflash2_tree_greedy_real.cpp"
  LIBRARIES infernix_engine)
# The same oracle for adaptive-dflash block rounds (--draft-tokens auto, the Engine's ceiling): a
# DFlash2 artifact (the 27B) and a DFlash one (the 35B-A3B).
add_test(NAME infernix_qwen3_5_dflash2_block_greedy_real_test
  COMMAND infernix_qwen3_5_dflash2_tree_greedy_real_test int8 block 160 0 dflash2)
add_test(NAME infernix_qwen3_5_dflash_block_greedy_real_test
  COMMAND infernix_qwen3_5_dflash2_tree_greedy_real_test int8 block 160 0 dflash)
# Block rounds beside n-gram copy rounds (15 drafts), as the 27B serving command runs them.
add_test(NAME infernix_qwen3_5_dflash2_block_ngram_greedy_real_test
  COMMAND infernix_qwen3_5_dflash2_tree_greedy_real_test int8 block 160 0 dflash2 15)
# Two streams at once with the automatic copy window: rounds of two rows (the NVFP4 27B's plain
# batch rounds) beside one-row block rounds.
add_test(NAME infernix_qwen3_5_dflash2_block_batch_greedy_real_test
  COMMAND infernix_qwen3_5_dflash2_tree_greedy_real_test int8 block 160 0 dflash2 auto 2)
# MTP trees (the NVFP4 27B): leaves on a 3-draft chain, 8 columns, one stream and two at once.
add_test(NAME infernix_qwen3_5_mtp_tree_greedy_real_test
  COMMAND infernix_qwen3_5_dflash2_tree_greedy_real_test int8 8 160 3 mtp)
add_test(NAME infernix_qwen3_5_mtp_tree_batch_greedy_real_test
  COMMAND infernix_qwen3_5_dflash2_tree_greedy_real_test int8 8 160 3 mtp 0 2)
# DFlash trees (the 35B-A3B): 16-column trees at K=7, one stream and two at once.
add_test(NAME infernix_qwen3_5_dflash_tree_greedy_real_test
  COMMAND infernix_qwen3_5_dflash2_tree_greedy_real_test int8 16 160 7 dflash)
add_test(NAME infernix_qwen3_5_dflash_tree_batch_greedy_real_test
  COMMAND infernix_qwen3_5_dflash2_tree_greedy_real_test int8 16 160 7 dflash 0 2)

# N-gram trees: two-version copies verified as 16-column trees take the other source's branch and commit the
# chain arm's tokens up to a near-tie of the target. DFlash2 and MTP (the NVFP4 27B), DFlash (the 35B-A3B), one
# stream and two at once.
infernix_add_test(infernix_qwen3_5_ngram_tree_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_ngram_tree_real.cpp"
  LIBRARIES infernix_engine)
add_test(NAME infernix_qwen3_5_ngram_tree_batch_real_test COMMAND infernix_qwen3_5_ngram_tree_real_test dflash2 2)
add_test(NAME infernix_qwen3_5_mtp_ngram_tree_real_test COMMAND infernix_qwen3_5_ngram_tree_real_test mtp)
add_test(NAME infernix_qwen3_5_dflash_ngram_tree_real_test COMMAND infernix_qwen3_5_ngram_tree_real_test dflash 2)
set_tests_properties(infernix_qwen3_5_ngram_tree_real_test infernix_qwen3_5_ngram_tree_batch_real_test
  infernix_qwen3_5_mtp_ngram_tree_real_test infernix_qwen3_5_dflash_ngram_tree_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real")

foreach(kv IN ITEMS k8v4 nvfp4 vq2 k4v2)
  add_test(NAME infernix_qwen3_5_dflash2_tree_greedy_${kv}_real_test
    COMMAND infernix_qwen3_5_dflash2_tree_greedy_real_test ${kv})
  list(APPEND infernix_qwen3_5_tree_real_tests infernix_qwen3_5_dflash2_tree_greedy_${kv}_real_test)
endforeach()
set_tests_properties(${infernix_qwen3_5_tree_real_tests}
  infernix_qwen3_5_dflash2_tree_auto_real_test
  infernix_qwen3_5_dflash2_tree_greedy_real_test
  infernix_qwen3_5_dflash2_block_greedy_real_test
  infernix_qwen3_5_dflash_block_greedy_real_test
  infernix_qwen3_5_dflash2_block_ngram_greedy_real_test
  infernix_qwen3_5_dflash2_block_batch_greedy_real_test
  infernix_qwen3_5_dflash_tree_greedy_real_test
  infernix_qwen3_5_dflash_tree_batch_greedy_real_test
  infernix_qwen3_5_mtp_tree_greedy_real_test
  infernix_qwen3_5_mtp_tree_batch_greedy_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real")
infernix_add_test(infernix_qwen3_5_dflash_prefill_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash_prefill_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix_model_loading infernix_core)

# The MoE test reads INFERNIX_TEST_MOE_ARTIFACT (the 35B-A3B); its offloaded entry reads
# INFERNIX_TEST_OFFLOADED_ARTIFACT (the 122B-A10B), so one run with both variables covers both.
infernix_add_test(infernix_qwen3_5_moe_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_moe_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
add_test(NAME infernix_qwen3_5_moe_offloaded_real_test COMMAND infernix_qwen3_5_moe_real_test offloaded)

infernix_add_test(infernix_qwen3_5_dflash_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_dflash_real.cpp"
  LIBRARIES infernix_engine)

# The tokenizer against Hugging Face `tokenizers` ids on a real tokenizer.json: skips without
# INFERNIX_TEST_TOKENIZER_DIR (generate_tokenizer_golden.py writes the directory from an artifact).
infernix_add_test(infernix_qwen3_5_tokenizer_golden_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tokenizer_golden_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_qwen3_5_tokenizer_golden_real_test PROPERTIES SKIP_RETURN_CODE 77)

# Video messages against the reference processor's whole prompt ids (candidates VK-03): skips without
# INFERNIX_TEST_VIDEO_RESOURCES_DIR (generate_video_golden.py writes the directory from an artifact); CPU only.
infernix_add_test(infernix_qwen3_5_video_golden_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_video_golden_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_qwen3_5_video_golden_real_test PROPERTIES SKIP_RETURN_CODE 77)

# Past replies in the history encoded as the reference tokenizer encodes them, in one pass (GitHub #95), through
# the real Frontend on the same INFERNIX_TEST_TOKENIZER_DIR; CPU only.
infernix_add_test(infernix_qwen3_5_echoed_empty_reasoning_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_echoed_empty_reasoning.cpp"
  LIBRARIES infernix_engine infernix_core
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_qwen3_5_echoed_empty_reasoning_test PROPERTIES SKIP_RETURN_CODE 77)

# Recorded generations (request body + generated ids) through the Qwen output session, CPU only: the stream events
# and final parse of each, for comparing two builds' readers of the output protocol on a local corpus
# (output_replay.cpp's header). A maintainer tool, not a registered test.
add_executable(infernix_output_replay "${CMAKE_CURRENT_LIST_DIR}/output_replay.cpp")
infernix_test_includes(infernix_output_replay)
target_link_libraries(infernix_output_replay PRIVATE infernix_serve infernix_engine infernix::json)

infernix_add_test(infernix_tool_call_parser_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../../test_tool_call_parser.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix::json)
# Qwen's declarative response_template (tokenizer_config.json, 2026-11-07) as a second oracle for the
# parser's split of canonical outputs into calls and content.
add_test(NAME infernix_qwen3_5_response_template_oracle_test
  COMMAND ${CMAKE_COMMAND} -E env
    "INFERNIX_TOOL_PARSER_PROBE=$<TARGET_FILE:infernix_tool_call_parser_test>"
    ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/test_response_template_oracle.py")

infernix_add_test(infernix_qwen3_5_visual_scatter_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_visual_scatter.cpp"
  LIBRARIES infernix_engine infernix_core)

add_test(NAME infernix_qwen3_5_agent_continuation_real_test
  COMMAND infernix_qwen3_5_prefix_real_test)
set_tests_properties(infernix_qwen3_5_agent_continuation_real_test PROPERTIES
  ENVIRONMENT "INFERNIX_PREFIX_REAL_SCENARIO=agent-continuation")

# A real-model test owns the single GPU while its artifact is resident.
set(infernix_qwen3_5_real_tests
  infernix_qwen3_5_loading_real_test
  infernix_qwen3_5_native_transactions_test
  infernix_qwen3_5_prefix_real_test
  infernix_qwen3_5_agent_continuation_real_test
  infernix_qwen3_5_prefill_group_real_test
  infernix_qwen3_5_preemption_real_test
  infernix_qwen3_5_grammar_real_test
  infernix_qwen3_5_tools_real_test
  infernix_qwen3_5_score_real_test
  infernix_qwen3_5_score_offloaded_real_test
  infernix_qwen3_5_vision_workspace_test
  infernix_qwen3_5_dflash2_real_test
  infernix_qwen3_5_dflash_prefill_real_test
  infernix_qwen3_5_moe_real_test
  infernix_qwen3_5_dflash_real_test)
set_tests_properties(${infernix_qwen3_5_real_tests} PROPERTIES
  SKIP_RETURN_CODE 77
  RUN_SERIAL TRUE
  LABELS "gpu;real")

set_tests_properties(
  infernix_qwen3_5_state_image_test
  infernix_qwen3_5_context_store_test
  infernix_qwen3_5_visual_scatter_test
  PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu")

infernix_add_test(infernix_qwen3_5_tool_constraints_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tool_constraints.cpp"
  LIBRARIES infernix_model_runtime infernix_grammar infernix::json)

# The constrained tool route's companion and its token table against CallFraming's reading of every token, CPU only:
# a synthetic vocabulary always, and INFERNIX_TEST_TOKENIZER_DIR's tokenizer when it is set.
infernix_add_test(infernix_qwen3_5_tool_call_rules_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tool_call_rules.cpp"
  LIBRARIES infernix_model_runtime infernix_grammar infernix_text infernix::json)

add_test(NAME infernix_qwen3_5_tool_schema_oracle_test
  COMMAND ${CMAKE_COMMAND} -E env
    "INFERNIX_TOOL_PROBE=$<TARGET_FILE:infernix_qwen3_5_tool_constraints_test>"
    ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/test_tool_schema.py")

infernix_add_test(infernix_qwen3_5_text_qk_norm_rope_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_text_qk_norm_rope.cpp"
  LIBRARIES infernix_engine infernix_core infernix::json)

set_tests_properties(
  infernix_qwen3_5_text_qk_norm_rope_test
  PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu")
