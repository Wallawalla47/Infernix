infernix_add_test(infernix_ngram_proposer_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_proposer.cpp"
  LIBRARIES infernix_runtime_support infernix::json)

# The per-request index's lazy, recycled storage (Qwen3.5) proposes exactly what eagerly written storage does.
infernix_add_test(infernix_ngram_storage_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_storage.cpp"
  LIBRARIES infernix_runtime_support)

# N-gram trees on the host: the proposer's candidates and the tree rows they build.
infernix_add_test(infernix_ngram_tree_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_tree.cpp"
  LIBRARIES infernix_runtime_support infernix_ops)

infernix_add_test(infernix_ngram_archive_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_archive.cpp"
  LIBRARIES infernix_runtime_support)

# Fast-path selection rules: where each path applies and which configurations qualify it, and the routes
# --a8-activations gives each configuration.
infernix_add_test(infernix_qwen3_5_fast_paths_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fast_paths.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix::json)

# The Qwen3.5-122B-A10B's calibrated expert order (offload design §9.2.1): its shape guard and conversion, the
# built-in table, and a saved state's precedence over it at the warm start (host only).
infernix_add_test(infernix_qwen3_5_calibrated_order_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_calibrated_order.cpp"
  LIBRARIES infernix_qwen3_5_calibrated_order)

# idle-wide-prefill planning rules: the idle width ladder and the flexible-tap step limit.
infernix_add_test(infernix_qwen3_5_idle_prefill_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_idle_prefill.cpp")

# A prompt readout's host side: arming and harvesting its pinned slot (candidates RX-60).
infernix_add_test(infernix_qwen3_5_prompt_readout_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prompt_readout.cpp")

# The prefix cache's online cost corrections: the measured Host-to-Device rate and the prefill scale (host only).
infernix_add_test(infernix_qwen3_5_online_cost_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_online_cost.cpp")

infernix_add_test(infernix_qwen3_5_tree_width_controller_test CPU SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/test_tree_width_controller.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/program/speculative/tree_width_controller.cpp")

# adaptive-mtp draft-length policy (host logic only).
infernix_add_test(infernix_qwen3_5_mtp_draft_policy_test CPU SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/test_mtp_draft_policy.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/program/speculative/mtp_draft_policy.cpp")

# Confidence-gated MTP extents (host logic only).
infernix_add_test(infernix_qwen3_5_mtp_confidence_policy_test CPU SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/test_mtp_confidence_policy.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/program/speculative/mtp_confidence_policy.cpp")

# The adaptive-dflash verify-width policy: its width ladders, the rate-maximizing choice against an
# exhaustive evaluation, row limits, probes and calibration updates.
infernix_add_test(infernix_qwen3_5_dflash_width_policy_test CPU SOURCES
  "${CMAKE_CURRENT_LIST_DIR}/test_dflash_width_policy.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/program/speculative/dflash_width_policy.cpp"
  LIBRARIES infernix_core)

infernix_add_test(infernix_ngram_graph_planning_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_graph_planning.cpp"
  LIBRARIES infernix_engine infernix_core infernix::json)
add_test(NAME infernix_ngram_graph_planning_real
  COMMAND infernix_ngram_graph_planning_test --real)
set_property(TEST infernix_ngram_graph_planning_real APPEND PROPERTY LABELS gpu)
set_tests_properties(infernix_ngram_graph_planning_real PROPERTIES SKIP_RETURN_CODE 77)

# The Qwen3.5 real tests below are cases of the qwen3_5 real family (tests/real_family.h): each keeps its entry, labelled
# real_case, and the release runs them in the groups at the end of this file.
foreach(check lifecycle archive thinking stop_chat concurrent)
  infernix_add_real_case(infernix_ngram_${check}_real
    FAMILY qwen3_5 MEMBER ngram_${check}
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_${check}_real.cpp"
    LIBRARIES infernix_engine)
endforeach()

infernix_add_test(infernix_qwen3_5_loading_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loading_real.cpp"
  LIBRARIES infernix_model_loading)

infernix_add_test(infernix_qwen3_5_loading_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loading.cpp"
  LIBRARIES infernix_model_loading)

# --lora: a PEFT adapter's modules bound to a Qwen3.5 text configuration, and every refusal (host only).
infernix_add_test(infernix_qwen3_5_lora_binding_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lora_binding.cpp"
  LIBRARIES infernix_model_loading infernix::json)

infernix_add_test(infernix_qwen3_5_frontend_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES infernix_engine infernix_core infernix::json)

# RX-27: the media cache's retention under a failed allocation at every point it reaches (this binary replaces
# operator new; host only).
infernix_add_test(infernix_qwen3_5_media_cache_faults_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_media_cache_faults.cpp"
  LIBRARIES infernix_engine infernix_core infernix::json)

# A throwing cancellation callback never strands a media preparation's shared flight (RX-471; host only).
infernix_add_test(infernix_qwen3_5_media_cache_cancellation_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_media_cache_cancellation.cpp"
  LIBRARIES infernix_engine infernix_core infernix::json)

# The reasoning-loop guard's repeated-passage measure (CPU only).
infernix_add_test(infernix_qwen3_5_reasoning_loop_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_reasoning_loop.cpp"
  LIBRARIES infernix_model_runtime)

infernix_add_test(infernix_qwen3_5_runtime_mechanisms_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_runtime_mechanisms.cpp"
  LIBRARIES infernix_engine infernix_core infernix::json)

infernix_add_test(infernix_qwen3_5_state_image_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_state_image.cpp"
  LIBRARIES infernix_engine infernix_core)

infernix_add_test(infernix_qwen3_5_state_image_layout_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_state_image_layout.cpp"
  LIBRARIES infernix_engine infernix_core)

infernix_add_test(infernix_qwen3_5_context_store_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_context_store.cpp"
  LIBRARIES infernix_engine infernix_core)

infernix_add_test(infernix_qwen3_5_native_transactions_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_native_transactions.cpp"
  LIBRARIES infernix_model_runtime infernix_model_loading infernix_core)

infernix_add_real_case(infernix_qwen3_5_prefix_real_test
  FAMILY qwen3_5
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_prefix_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)

infernix_add_real_case(infernix_qwen3_5_prefill_group_real_test
  FAMILY qwen3_5
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_prefill_group_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)

infernix_add_real_case(infernix_qwen3_5_preemption_real_test
  FAMILY qwen3_5
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_preemption_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix::json)

infernix_add_real_case(infernix_qwen3_5_grammar_real_test
  FAMILY qwen3_5
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_grammar_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix::json)

infernix_add_real_case(infernix_qwen3_5_tools_real_test
  FAMILY qwen3_5
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_tools_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix::json)

# The hybrid prefix cache's scenarios (a process of its own: it sets and clears the Qwen3.5 test switches itself).
infernix_add_real_case(infernix_qwen3_5_hybrid_prefix_real_test
  FAMILY qwen3_5
  SOLO
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_hybrid_prefix_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)

infernix_add_real_case(infernix_qwen3_5_invariance_real_test
  FAMILY qwen3_5
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_invariance_real.cpp"
  LIBRARIES infernix_engine)

# A continuation resumed from the prefix cache after speculative decoding against a cold run (the
# artifact must hold both drafters).
infernix_add_real_case(infernix_qwen3_5_resume_cold_real_test
  FAMILY qwen3_5
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_resume_cold_real.cpp"
  LIBRARIES infernix_engine
  ARGS mtp dflash2)

# The KV formats with an exact window (k4v2, nvfp4, k8v4), no drafter. hybrid_prefix: a generation prompt's trimmed last layer
# stores its skipped columns through the batched append, which finds the window's row by slot (it failed every such
# prompt from 2026-11-12 to 11-17), and pair windows (hybrid spec §7.10). hybrid_restore: a snapshot, which holds only
# the window rows a resume reads, restores exactly.
foreach(kv k4v2 nvfp4 k8v4)
  infernix_add_real_case(infernix_qwen3_5_hybrid_prefix_${kv}_real_test FAMILY qwen3_5 MEMBER hybrid_prefix SOLO)
  set_tests_properties(infernix_qwen3_5_hybrid_prefix_${kv}_real_test PROPERTIES
    ENVIRONMENT "INFERNIX_HYBRID_KV_DTYPE=${kv};INFERNIX_HYBRID_REAL_SCENARIO=pair-window")
  infernix_add_real_case(infernix_qwen3_5_hybrid_restore_${kv}_real_test FAMILY qwen3_5 MEMBER hybrid_prefix SOLO)
  set_tests_properties(infernix_qwen3_5_hybrid_restore_${kv}_real_test PROPERTIES
    ENVIRONMENT "INFERNIX_HYBRID_KV_DTYPE=${kv};INFERNIX_HYBRID_REAL_SCENARIO=restore-exact")
endforeach()

# Recovery from a unit out of device memory (fix sweep FS-01): an injected shortage at a sweep of CUDA_CHECK
# counts fails the request in flight, the Engine keeps serving with an intact prefix cache, a queued request
# completes, and eight failures in a row stop the Engine (tests/memory_exhausted_recovery.h).
infernix_add_real_case(infernix_qwen3_5_memory_exhausted_real_test
  FAMILY qwen3_5
  SOLO
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_memory_exhausted_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_qwen3_5_memory_exhausted_real_test PROPERTIES TIMEOUT 1800)
# The same steps for a workspace overflow (GitHub #115): an injected ArenaExhausted at a sweep of DeviceArena
# allocation counts fails the requests in flight with the internal error and the Engine keeps serving.
infernix_add_real_case(infernix_qwen3_5_workspace_overflow_real_test FAMILY qwen3_5 MEMBER memory_exhausted ARGS workspace SOLO)
set_tests_properties(infernix_qwen3_5_workspace_overflow_real_test PROPERTIES TIMEOUT 1800)

# --ablate on each Qwen3.5-family artifact (docs/ablate.md): the dense 27B, the 35B-A3B and the 122B-A10B with the
# drafters each holds; INFERNIX_TEST_LORA adds the dense entry's --lora check.
infernix_add_real_case(infernix_qwen3_5_ablate_real_test
  FAMILY qwen3_5
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_ablate_real.cpp"
  LIBRARIES infernix_engine infernix::json
  ARGS dense mtp dflash2)
# --dynamic-ablation on the dense 27B (docs/ablate.md#dynamic-ablation), reproducible route, a synthetic gate split by
# form: stock requests keep the plain run's bits, cut ones (probed, paused and resumed by the cut's keys, or decided by
# the table) the always-on sidecar's, beside each other in one decode batch and under each drafter named.
infernix_add_real_case(infernix_qwen3_5_dynamic_ablation_real_test
  FAMILY qwen3_5
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_dynamic_ablation_real.cpp"
  LIBRARIES infernix_engine infernix::json
  ARGS mtp dflash2)
infernix_add_real_case(infernix_qwen3_5_ablate_moe_real_test FAMILY qwen3_5 MEMBER ablate ARGS moe mtp dflash)
# The offloaded artifact's cases (the 122B-A10B, INFERNIX_TEST_OFFLOADED_ARTIFACT) start processes of their own.
infernix_add_real_case(infernix_qwen3_5_ablate_offloaded_real_test FAMILY qwen3_5 MEMBER ablate
  ARGS offloaded mtp dflash2 SOLO)

infernix_add_real_case(infernix_qwen3_5_score_real_test
  FAMILY qwen3_5
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_score_real.cpp"
  LIBRARIES infernix_engine)
# The same checks on the offloaded artifact (the 122B-A10B): its scoring keeps the 16,384-token default chunk.
infernix_add_real_case(infernix_qwen3_5_score_offloaded_real_test FAMILY qwen3_5 MEMBER score ARGS offloaded SOLO)

infernix_add_real_case(infernix_qwen3_5_lossless_real_test
  FAMILY qwen3_5
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_lossless_real.cpp"
  LIBRARIES infernix_engine)
# A wide prompt call's logged experts on the offloaded artifact (the 122B-A10B).
infernix_add_real_case(infernix_qwen3_5_lossless_offloaded_real_test FAMILY qwen3_5 MEMBER lossless ARGS offloaded SOLO)

infernix_add_real_case(infernix_qwen3_5_lossless_generation_real_test
  FAMILY qwen3_5
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_lossless_generation_real.cpp"
  LIBRARIES infernix_engine)

# Speculation invariance of the reproducible route: every drafter against one plain run (the artifact
# must hold them).
infernix_add_real_case(infernix_qwen3_5_speculation_invariance_real_test
  FAMILY qwen3_5
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_speculation_invariance_real.cpp"
  LIBRARIES infernix_engine
  ARGS mtp mtp-cut mtp-sampled dflash2 dflash2-ngram dflash2-ngram15 dflash2-ngram16 dflash2-ngram63)
# The same against a DSpine drafter artifact (INFERNIX_TEST_DSPINE_DRAFTER, for the 27B; skipped without it).
infernix_add_real_case(infernix_qwen3_5_speculation_invariance_dspine_real_test FAMILY qwen3_5
  MEMBER speculation_invariance ARGS dspine dspine-ngram SOLO)

infernix_add_real_case(infernix_qwen3_5_readout_real_test
  FAMILY qwen3_5
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_readout_real.cpp"
  LIBRARIES infernix_engine)

# Prompt-readout placement (candidates RX-60): engagement of the first head's logits and the readout's invariants,
# per route.
infernix_add_real_case(infernix_qwen3_5_readout_placement_real_test
  FAMILY qwen3_5
  SOLO
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_readout_placement_real.cpp"
  LIBRARIES infernix_engine)

infernix_add_real_case(infernix_qwen3_5_constraint_real_test
  FAMILY qwen3_5
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_constraint_real.cpp"
  LIBRARIES infernix_engine)

infernix_add_test(infernix_qwen3_5_vision_workspace_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_workspace.cpp"
  LIBRARIES infernix_model_runtime infernix_engine)

infernix_add_real_case(infernix_qwen3_5_dflash2_real_test
  FAMILY qwen3_5
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_dflash2_real.cpp"
  LIBRARIES infernix_engine)

# DFlash2 tree verification at K=7 over every batch-size route, on the INT8, K8V4, NVFP4 and
# K4V2 caches.
foreach(kv IN ITEMS int8 k8v4 nvfp4 k4v2)
  infernix_add_real_case(infernix_qwen3_5_dflash2_tree_${kv}_real_test FAMILY qwen3_5 MEMBER dflash2
    ARGS 7 1 1 4 ${kv} 0 3 16,12,12,10)
endforeach()
infernix_add_real_case(infernix_qwen3_5_dflash2_tree_auto_real_test FAMILY qwen3_5 MEMBER dflash2
  ARGS 7 1 1 4 int8 0 3 auto)

# Greedy tree-decoded streams against the target's own greedy choice at every position.
infernix_add_real_case(infernix_qwen3_5_dflash2_tree_greedy_real_test
  FAMILY qwen3_5
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_dflash2_tree_greedy_real.cpp"
  LIBRARIES infernix_engine)
foreach(kv IN ITEMS k8v4 nvfp4 k4v2)
  infernix_add_real_case(infernix_qwen3_5_dflash2_tree_greedy_${kv}_real_test FAMILY qwen3_5
    MEMBER dflash2_tree_greedy ARGS ${kv})
endforeach()
# The same oracle for adaptive-dflash block rounds (--draft-tokens auto, the Engine's ceiling): a
# DFlash2 artifact (the 27B, whose block rounds verify free trees, on every KV format with an accepted path to move, and its
# chains) and a DFlash one (the 35B-A3B).
infernix_add_real_case(infernix_qwen3_5_dflash2_block_greedy_real_test FAMILY qwen3_5 MEMBER dflash2_tree_greedy
  ARGS int8 block 160 0 dflash2)
foreach(kv IN ITEMS k8v4 nvfp4 k4v2)
  infernix_add_real_case(infernix_qwen3_5_dflash2_block_greedy_${kv}_real_test FAMILY qwen3_5 MEMBER dflash2_tree_greedy
    ARGS ${kv} block 160 0 dflash2)
endforeach()
infernix_add_real_case(infernix_qwen3_5_dflash2_chains_greedy_real_test FAMILY qwen3_5 MEMBER dflash2_tree_greedy
  ARGS int8 chains 160 0 dflash2)
infernix_add_real_case(infernix_qwen3_5_dflash_block_greedy_real_test FAMILY qwen3_5 MEMBER dflash2_tree_greedy
  ARGS int8 block 160 0 dflash)
# Block rounds beside n-gram copy rounds (15 drafts), as the 27B serving command runs them.
infernix_add_real_case(infernix_qwen3_5_dflash2_block_ngram_greedy_real_test FAMILY qwen3_5
  MEMBER dflash2_tree_greedy ARGS int8 block 160 0 dflash2 15)
# Two streams at once with the automatic copy window: rounds of two rows (the NVFP4 27B's plain
# batch rounds) beside one-row block rounds.
infernix_add_real_case(infernix_qwen3_5_dflash2_block_batch_greedy_real_test FAMILY qwen3_5
  MEMBER dflash2_tree_greedy ARGS int8 block 160 0 dflash2 auto 2)
# MTP trees (the NVFP4 27B): leaves on a 3-draft chain, 8 columns, one stream and two at once.
infernix_add_real_case(infernix_qwen3_5_mtp_tree_greedy_real_test FAMILY qwen3_5 MEMBER dflash2_tree_greedy
  ARGS int8 8 160 3 mtp)
infernix_add_real_case(infernix_qwen3_5_mtp_tree_batch_greedy_real_test FAMILY qwen3_5 MEMBER dflash2_tree_greedy
  ARGS int8 8 160 3 mtp 0 2)
# DFlash trees (the 35B-A3B): 16-column trees at K=7, one stream and two at once.
infernix_add_real_case(infernix_qwen3_5_dflash_tree_greedy_real_test FAMILY qwen3_5 MEMBER dflash2_tree_greedy
  ARGS int8 16 160 7 dflash)
infernix_add_real_case(infernix_qwen3_5_dflash_tree_batch_greedy_real_test FAMILY qwen3_5
  MEMBER dflash2_tree_greedy ARGS int8 16 160 7 dflash 0 2)

# N-gram trees: two-version copies verified as 16-column trees take the other source's branch and commit the
# chain arm's tokens up to a near-tie of the target. DFlash2 and MTP (the NVFP4 27B), DFlash (the 35B-A3B), one
# stream and two at once.
infernix_add_real_case(infernix_qwen3_5_ngram_tree_real_test
  FAMILY qwen3_5
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_ngram_tree_real.cpp"
  LIBRARIES infernix_engine)
infernix_add_real_case(infernix_qwen3_5_ngram_tree_batch_real_test FAMILY qwen3_5 MEMBER ngram_tree ARGS dflash2 2)
infernix_add_real_case(infernix_qwen3_5_mtp_ngram_tree_real_test FAMILY qwen3_5 MEMBER ngram_tree ARGS mtp)
infernix_add_real_case(infernix_qwen3_5_dflash_ngram_tree_real_test FAMILY qwen3_5 MEMBER ngram_tree ARGS dflash 2)

infernix_add_real_case(infernix_qwen3_5_dflash_prefill_real_test
  FAMILY qwen3_5
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash_prefill_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix_model_loading infernix_core)

# The MoE test reads INFERNIX_TEST_MOE_ARTIFACT (the 35B-A3B); its offloaded entry reads
# INFERNIX_TEST_OFFLOADED_ARTIFACT (the 122B-A10B), so one run with both variables covers both.
infernix_add_real_case(infernix_qwen3_5_moe_real_test
  FAMILY qwen3_5
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_moe_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
infernix_add_real_case(infernix_qwen3_5_moe_offloaded_real_test FAMILY qwen3_5 MEMBER moe ARGS offloaded SOLO)

infernix_add_real_case(infernix_qwen3_5_dflash_real_test
  FAMILY qwen3_5
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_dflash_real.cpp"
  LIBRARIES infernix_engine)

# The tokenizer against Hugging Face `tokenizers` ids on a real tokenizer.json: skips without
# INFERNIX_TEST_TOKENIZER_DIR (generate_tokenizer_golden.py writes the directory from an artifact).
infernix_add_test(infernix_qwen3_5_tokenizer_golden_real_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tokenizer_golden_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_qwen3_5_tokenizer_golden_real_test PROPERTIES SKIP_RETURN_CODE 77)

# Video messages against the reference processor's whole prompt ids (candidates VK-03): skips without
# INFERNIX_TEST_VIDEO_RESOURCES_DIR (generate_video_golden.py writes the directory from an artifact); CPU only.
infernix_add_test(infernix_qwen3_5_video_golden_real_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_video_golden_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_qwen3_5_video_golden_real_test PROPERTIES SKIP_RETURN_CODE 77)

# Past replies in the history encoded as the reference tokenizer encodes them, in one pass (GitHub #95), through
# the real Frontend on the same INFERNIX_TEST_TOKENIZER_DIR; CPU only.
infernix_add_test(infernix_qwen3_5_echoed_empty_reasoning_test CPU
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

infernix_add_test(infernix_tool_call_parser_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../../test_tool_call_parser.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix::json)
# Qwen's declarative response_template (tokenizer_config.json, 2026-11-07) as a second oracle for the
# parser's split of canonical outputs into calls and content.
add_test(NAME infernix_qwen3_5_response_template_oracle_test
  COMMAND ${CMAKE_COMMAND} -E env
    "INFERNIX_TOOL_PARSER_PROBE=$<TARGET_FILE:infernix_tool_call_parser_test>"
    ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/test_response_template_oracle.py")
set_property(TEST infernix_qwen3_5_response_template_oracle_test APPEND PROPERTY LABELS cpu)

infernix_add_test(infernix_qwen3_5_visual_scatter_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_visual_scatter.cpp"
  LIBRARIES infernix_engine infernix_core)

# The prefix test's agent-continuation scenario (INFERNIX_PREFIX_REAL_SCENARIO, so a process of its own).
infernix_add_real_case(infernix_qwen3_5_agent_continuation_real_test FAMILY qwen3_5 MEMBER prefix SOLO)
set_tests_properties(infernix_qwen3_5_agent_continuation_real_test PROPERTIES
  ENVIRONMENT "INFERNIX_PREFIX_REAL_SCENARIO=agent-continuation")

# The release entries of the qwen3_5 real family (tests/real_family.h): each runs its cases in order in one process,
# so a case's Engines start on the EngineHost the earlier cases left (the same weights are not read again) without a
# process start each. Grouped by the artifact the cases read, so a group passes only with its artifact present: the
# dense 27B (INFERNIX_TEST_ARTIFACT) in three, the long cases apart, and the 35B-A3B
# (INFERNIX_TEST_MOE_ARTIFACT) in one. The SOLO cases above start processes of their own (scenarios chosen by an
# environment variable, the DSpine drafter's and the offloaded 122B-A10B's, each of which skips without its own variable,
# hybrid_prefix's own test switches and memory_exhausted).
infernix_add_real_group(infernix_qwen3_5_dense_group_real_test FAMILY qwen3_5 CASES
  constraint
  readout
  grammar
  tools
  score
  lossless
  "resume_cold mtp dflash2"
  prefill_group
  prefix
  dflash_prefill
  ngram_archive
  ngram_concurrent
  ngram_lifecycle
  ngram_stop_chat
  ngram_thinking)
infernix_add_real_group(infernix_qwen3_5_trees_group_real_test FAMILY qwen3_5 CASES
  dflash2
  "dflash2 7 1 1 4 int8 0 3 16,12,12,10"
  "dflash2 7 1 1 4 k8v4 0 3 16,12,12,10"
  "dflash2 7 1 1 4 nvfp4 0 3 16,12,12,10"
  "dflash2 7 1 1 4 k4v2 0 3 16,12,12,10"
  "dflash2 7 1 1 4 int8 0 3 auto"
  dflash2_tree_greedy
  "dflash2_tree_greedy k8v4"
  "dflash2_tree_greedy nvfp4"
  "dflash2_tree_greedy k4v2"
  "dflash2_tree_greedy int8 block 160 0 dflash2"
  "dflash2_tree_greedy k8v4 block 160 0 dflash2"
  "dflash2_tree_greedy nvfp4 block 160 0 dflash2"
  "dflash2_tree_greedy k4v2 block 160 0 dflash2"
  "dflash2_tree_greedy int8 chains 160 0 dflash2"
  "dflash2_tree_greedy int8 block 160 0 dflash2 15"
  "dflash2_tree_greedy int8 block 160 0 dflash2 auto 2"
  "dflash2_tree_greedy int8 8 160 3 mtp"
  "dflash2_tree_greedy int8 8 160 3 mtp 0 2"
  ngram_tree
  "ngram_tree dflash2 2"
  "ngram_tree mtp")
infernix_add_real_group(infernix_qwen3_5_long_group_real_test FAMILY qwen3_5 CASES
  invariance
  "speculation_invariance mtp mtp-cut mtp-sampled dflash2 dflash2-ngram dflash2-ngram15 dflash2-ngram16 dflash2-ngram63"
  lossless_generation
  "ablate dense mtp dflash2"
  "dynamic_ablation mtp dflash2"
  preemption)
infernix_add_real_group(infernix_qwen3_5_moe_group_real_test FAMILY qwen3_5 CASES
  moe
  dflash
  "dflash2_tree_greedy int8 block 160 0 dflash"
  "dflash2_tree_greedy int8 16 160 7 dflash"
  "dflash2_tree_greedy int8 16 160 7 dflash 0 2"
  "ngram_tree dflash 2"
  "ablate moe mtp dflash")

# A real-model test owns the single GPU while its artifact is resident.
set(infernix_qwen3_5_real_tests
  infernix_qwen3_5_loading_real_test
  infernix_qwen3_5_native_transactions_test
  infernix_qwen3_5_vision_workspace_test)
set_tests_properties(${infernix_qwen3_5_real_tests} PROPERTIES
  SKIP_RETURN_CODE 77
  RUN_SERIAL TRUE
  LABELS "gpu;real")

set_tests_properties(
  infernix_qwen3_5_state_image_test
  infernix_qwen3_5_context_store_test
  infernix_qwen3_5_visual_scatter_test
  PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu")

infernix_add_test(infernix_qwen3_5_tool_constraints_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tool_constraints.cpp"
  LIBRARIES infernix_model_runtime infernix_grammar infernix::json)

# The constrained tool route's companion and its token table against CallFraming's reading of every token, CPU only:
# a synthetic vocabulary always, and INFERNIX_TEST_TOKENIZER_DIR's tokenizer when it is set.
infernix_add_test(infernix_qwen3_5_tool_call_rules_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tool_call_rules.cpp"
  LIBRARIES infernix_model_runtime infernix_grammar infernix_text infernix::json)

add_test(NAME infernix_qwen3_5_tool_schema_oracle_test
  COMMAND ${CMAKE_COMMAND} -E env
    "INFERNIX_TOOL_PROBE=$<TARGET_FILE:infernix_qwen3_5_tool_constraints_test>"
    ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/test_tool_schema.py")
set_property(TEST infernix_qwen3_5_tool_schema_oracle_test APPEND PROPERTY LABELS cpu)

# --lora's down_proj term on a feed-forward with a Q6 gate/up (synthetic weights).
infernix_add_test(infernix_qwen3_5_ffn_lora_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ffn_lora.cpp"
  LIBRARIES infernix_model_runtime infernix_ops)
set_tests_properties(infernix_qwen3_5_ffn_lora_test PROPERTIES SKIP_RETURN_CODE 77)

infernix_add_test(infernix_qwen3_5_text_qk_norm_rope_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_text_qk_norm_rope.cpp"
  LIBRARIES infernix_engine infernix_core infernix::json)

set_tests_properties(
  infernix_qwen3_5_text_qk_norm_rope_test
  PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu")
