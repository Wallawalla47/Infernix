# The Qwen4 tokenizer pipeline against tiktoken ids (Qwen4's reference) on the real tokenizer.json: skips without
# INFERNIX_TEST_QWEN4_TOKENIZER_DIR (generate_qwen4_tokenizer_golden.py writes the directory from an artifact).
infernix_add_test(infernix_qwen4_tokenizer_golden_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qwen4_tokenizer_golden_real.cpp"
  LIBRARIES infernix_text infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_qwen4_tokenizer_golden_real_test PROPERTIES SKIP_RETURN_CODE 77)

# Qwen4's chat encoding: the compat template through the frontend's renderer and encoder against the reference encoder's
# text and ids (generate_qwen4_chat_golden.py); skips without INFERNIX_TEST_QWEN4_TOKENIZER_DIR. CPU only.
infernix_add_test(infernix_qwen4_chat_golden_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qwen4_chat_golden_real.cpp"
  LIBRARIES infernix_engine infernix_core infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_qwen4_chat_golden_real_test PROPERTIES SKIP_RETURN_CODE 77)

# Qwen4's replies (reasoning, text, calls joined directly, a thinking budget's control) through the real Frontend's
# output session and back into the next request's history as the same ids, so the prefix cache resumes from a reply's
# end; skips without INFERNIX_TEST_QWEN4_TOKENIZER_DIR. CPU only.
infernix_add_test(infernix_qwen4_reply_echo_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qwen4_reply_echo_real.cpp"
  LIBRARIES infernix_engine infernix_core infernix::json)
set_tests_properties(infernix_qwen4_reply_echo_real_test PROPERTIES SKIP_RETURN_CODE 77)

# Infernix's tool-call parser (strict and tolerant) against Qwen4-35B-A3B's release parser, qwen4_detector.py
# (generate_qwen4_tool_call_golden.py), fed whole and in pieces, on the unconstrained and constrained routes, with its
# differences listed. CPU only.
infernix_add_test(infernix_qwen4_tool_calls_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qwen4_tool_calls.cpp"
  LIBRARIES infernix_engine infernix_core infernix_grammar infernix::json
  NEEDS_SOURCE_DIR)

infernix_add_test(infernix_qwen4_expert_cache_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_cache.cpp"
  LIBRARIES infernix_qwen4_calibrated_order
  NEEDS_SOURCE_DIR)

# The SSD tier's host level (design §19.3.7, R10 host part): slots, read agent, admission. CPU and disk.
infernix_add_test(infernix_qwen4_host_expert_tier_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_host_expert_tier.cpp"
  LIBRARIES infernix_model_runtime)
# --fetch: the tier also as the responder of a fetch channel (mapped words, so a CUDA context).
add_test(NAME infernix_qwen4_host_expert_tier_fetch_test COMMAND infernix_qwen4_host_expert_tier_test --fetch)
set_tests_properties(infernix_qwen4_host_expert_tier_fetch_test PROPERTIES LABELS "gpu")

# The SSD tier's RAM-level controller (design §19.3.7 RT2), host only.
infernix_add_test(infernix_qwen4_host_tier_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_host_tier.cpp"
  LIBRARIES infernix_expert_offload_cache)

# The fused multiplicity miss planner inside moe_route_dispatch_plan, startup calibration, skew
# controller and link factor, and a non-pinned miss read through the CPU service's RecordProvider. Skips GPU
# sections without a GPU.
infernix_add_test(infernix_qwen4_multiplicity_planner_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_multiplicity_planner.cpp"
  LIBRARIES infernix_model_runtime)
set_tests_properties(infernix_qwen4_multiplicity_planner_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu" TIMEOUT 600)

# --loop-adapter: a Looped Qwen adapter read against a text configuration in both layouts, the gate-slot rule, the
# visit expansion, the device bytes a plan counts and every refusal (host only, synthetic adapters).
infernix_add_test(infernix_qwen4_loop_adapter_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loop_adapter.cpp"
  LIBRARIES infernix_model_loading infernix::json)

infernix_add_test(infernix_qwen4_ngram_hash_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_hash.cpp"
  LIBRARIES infernix_model_loading
  NEEDS_SOURCE_DIR)

# The routed experts' activation precision as the config resolves it, with --expert-a4-activations
# (host only, a synthetic directory).
infernix_add_test(infernix_qwen4_expert_activations_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_activations.cpp"
  LIBRARIES infernix_model_loading)

# The n-gram volume reader on a synthetic volume (CPU and disk only).
infernix_add_test(infernix_qwen4_ngram_volume_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_volume.cpp"
  LIBRARIES infernix_model_runtime)

# The forward pass on the real artifact (INFERNIX_QWEN4_ARTIFACT) against the FP64 reference.
infernix_add_test(infernix_qwen4_forward_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_forward_real.cpp"
  LIBRARIES infernix_model_runtime)
set_tests_properties(infernix_qwen4_forward_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# Causal scoring through the Engine against the Forward's teacher-forced logits (a --dump-logits
# reference of the same ids). Skips without INFERNIX_QWEN4_ARTIFACT and its arguments.
infernix_add_test(infernix_qwen4_score_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_score_real.cpp"
  LIBRARIES infernix_engine)
set_tests_properties(infernix_qwen4_score_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# The lossless route on the real artifact (docs/maintainer/lossless-route.md): deterministic, width- and
# selection-invariant scores. Skips without INFERNIX_QWEN4_ARTIFACT.
infernix_add_test(infernix_qwen4_lossless_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lossless_real.cpp"
  LIBRARIES infernix_engine)
set_tests_properties(infernix_qwen4_lossless_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

infernix_add_test(infernix_qwen4_lossless_generation_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lossless_generation_real.cpp"
  LIBRARIES infernix_engine)
set_tests_properties(infernix_qwen4_lossless_generation_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# The SSD tier's in-place records on the real artifact (memory track R6, RT3/RT4): streamed records
# read through DirectReadQueue equal the pinned load's bytes. Skips without INFERNIX_QWEN4_ARTIFACT.
infernix_add_test(infernix_qwen4_expert_store_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_store_real.cpp"
  LIBRARIES infernix_model_loading)
set_tests_properties(infernix_qwen4_expert_store_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# The internal route trace through the public Engine on the real artifact (memory track R0): ids
# identical with the trace on, the trace consistent with the requests, and the graph executables'
# device memory. Skips without INFERNIX_QWEN4_ARTIFACT and a prompt list (arguments).
infernix_add_test(infernix_qwen4_route_trace_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_route_trace_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix::json)
set_tests_properties(infernix_qwen4_route_trace_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# Engine-level VRAM pressure (memory RT13): the expert cache shrinks and grows under a fake source.
infernix_add_test(infernix_qwen4_vram_pressure_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vram_pressure_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_qwen4_vram_pressure_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# Engine-level recovery from a failed expert read: the round's requests fail, the Engine keeps
# serving, and a later request equals the run before the fault.
infernix_add_test(infernix_qwen4_expert_fault_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_fault_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_qwen4_expert_fault_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# A Vision window the expert cache cannot lend (a test hook's limit, and a long prefill's leases on the
# other lane): the image request waits or is refused alone (media_budget_exceeded) and the Engine keeps
# serving (candidates SS-01). Needs a Qwen4 artifact with the vision tower.
infernix_add_test(infernix_qwen4_vision_lend_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_lend_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_qwen4_vision_lend_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# A new chat asking about the same image resumes past it (a structural tap at the media's end) and encodes no
# image (QC-01). Needs a Qwen4 artifact with the vision tower.
infernix_add_test(infernix_qwen4_media_reask_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_media_reask_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_qwen4_media_reask_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 1800)

# A request that finishes while another request's binding spans Engine cycles (a test hook holds it open, as a
# Vision encode lent its window runs): its result arrives before the binding ends, with its usage fields, both
# requests keep their solo ids, and its next turn resumes from the endpoint it published (QN-04).
infernix_add_test(infernix_qwen4_finish_beside_binding_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_finish_beside_binding_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_qwen4_finish_beside_binding_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 1800)

# A request waiting for the KV cache to grow is bound at a long prompt's walk-span boundary, when the prompt's
# lent frames can go back, not after the whole prompt (GitHub #24); both requests keep their solo ids.
infernix_add_test(infernix_qwen4_queued_growth_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_queued_growth_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_qwen4_queued_growth_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 1800)

# An idle Engine's KV pool growth whose chunk the device refuses in the memory the free-memory reading offered (a test
# seam; under WDDM it refused a request that fit, HTTP 503, 2026-11-28) takes the memory from the expert frames: the
# request completes and keeps its ids.
infernix_add_test(infernix_qwen4_kv_growth_refusal_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kv_growth_refusal_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_qwen4_kv_growth_refusal_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 1800)

# Non-finite logits after a request published prefix-cache entries (a test hook): its entries are
# withdrawn, a retry resumes from nothing and equals a cache-off run, and a saved cache file cannot
# bring them back (hybrid-prefix-cache-spec §7.8, candidates SQ-01).
infernix_add_test(infernix_qwen4_nonfinite_withdraw_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nonfinite_withdraw_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_qwen4_nonfinite_withdraw_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# The Engine's no-progress watch (candidates ZK-02): a test hook stalls the Engine with a request bound, the
# watch warns and heals within its test-shortened bounds, and a request queued behind the stall completes.
infernix_add_test(infernix_qwen4_no_progress_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_no_progress_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_qwen4_no_progress_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 1800)

# Recovery from a unit out of device memory (fix sweep FS-01): an injected shortage at a sweep of CUDA_CHECK
# counts fails the request in flight, the Engine keeps serving with an intact prefix cache, a queued request
# completes, and eight failures in a row stop the Engine (tests/memory_exhausted_recovery.h).
infernix_add_test(infernix_qwen4_memory_exhausted_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_memory_exhausted_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_qwen4_memory_exhausted_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# The Vision encode window's placement and visual columns (host only).
infernix_add_test(infernix_qwen4_vision_window_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_window.cpp"
  LIBRARIES infernix_model_runtime)

# FP4-Local's nvfp4_rg16_v1 vision MLP and merger at binding, Linear planning and offload staging
# (host only).
infernix_add_test(infernix_qwen4_vision_rg16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_rg16.cpp"
  LIBRARIES infernix_model_loading)

# The prefix cache's prefill call planner: coverage, grids, exact-tap admission (host only).
infernix_add_test(infernix_qwen4_call_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_call_plan.cpp"
  LIBRARIES infernix_model_runtime)

# --dynamic-ablation's host pieces (host only): the gate score against an FP64 oracle, the decision table, its saved
# bytes, the cut's prefix-cache tag and Qwen4-35B-A3B's user turn ends.
infernix_add_test(infernix_qwen4_dynamic_ablation_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dynamic_ablation.cpp"
  LIBRARIES infernix_model_runtime)

# What a pause leaves in the prefix cache, as pause_replay_tokens prices it (host only).
infernix_add_test(infernix_qwen4_prefix_pause_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefix_pause.cpp"
  LIBRARIES infernix_model_runtime)

# RoPE staging of a lane: prompt M-RoPE, later tokens, block starts, MTP sub-chunks (host only).
infernix_add_test(infernix_qwen4_rope_positions_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_rope_positions.cpp"
  LIBRARIES infernix_model_runtime)

# The startup RAM ledger (host only).
infernix_add_test(infernix_qwen4_memory_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_memory_plan.cpp"
  LIBRARIES infernix_engine infernix_model_loading)

# Prefix-cache state images and page records on synthetic Device pools (no model; skips without a GPU).
infernix_add_test(infernix_qwen4_prefix_state_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefix_state_image.cpp"
  LIBRARIES infernix_model_runtime)
set_tests_properties(infernix_qwen4_prefix_state_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# ExpertResidency::shrink_bytes on an unevenly mapped cache (three record strides, a grow its limit stopped after the
# first pool): the bytes asked for unmapped and no pool grown, where frames at the average frame freed less (GPU with
# VMM, synthetic: no model; skips without one).
infernix_add_test(infernix_qwen4_expert_residency_shrink_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_residency_shrink.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_qwen4_expert_residency_shrink_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
  LABELS "gpu" TIMEOUT 600)

# The prefix cache through the public Engine on the real artifact (INFERNIX_QWEN4_ARTIFACT): tap,
# Host-block and endpoint resumes against cold and lane-resident runs, plain and MTP; and the capture results it keeps
# do not grow over 17 requests, pairs cancelled 400 ms after submission among them (--capture-growth runs that case
# alone).
infernix_add_test(infernix_qwen4_prefix_cache_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefix_cache_real.cpp"
  LIBRARIES infernix_engine)
set_tests_properties(infernix_qwen4_prefix_cache_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# A continuation resumed after speculative decoding against a cold run, MTP and DFlash2 (INFERNIX_QWEN4_DFLASH2),
# on the reproducible route (bit-identical) and the default route (a teacher-forced log-probability bound).
# The DFlash2 case is an entry of its own (as in every test here that has one): it skips without
# INFERNIX_QWEN4_DFLASH2, and inside the MTP entry that skip read as a pass.
infernix_add_test(infernix_qwen4_resume_cold_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_resume_cold_real.cpp"
  LIBRARIES infernix_engine
  ARGS mtp)
add_test(NAME infernix_qwen4_resume_cold_dflash2_real_test COMMAND infernix_qwen4_resume_cold_real_test dflash2)
set_tests_properties(infernix_qwen4_resume_cold_real_test infernix_qwen4_resume_cold_dflash2_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)
infernix_add_test(infernix_qwen4_resume_width_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_resume_width_real.cpp"
  LIBRARIES infernix_engine)
set_tests_properties(infernix_qwen4_resume_width_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# The reproducible route's prefill bits across call widths over one call grid: whether its chunk could follow the
# expert cache by merging whole grid calls (real artifact).
infernix_add_test(infernix_qwen4_prefill_width_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefill_width_real.cpp"
  LIBRARIES infernix_engine)
set_tests_properties(infernix_qwen4_prefill_width_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# Prefill groups (KJ-02): prompts admitted together prefill their last units in one joint call, each keeping its own
# readout, reply and taps bit for bit (real artifact).
infernix_add_test(infernix_qwen4_prefill_group_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefill_group_real.cpp"
  LIBRARIES infernix_engine)
set_tests_properties(infernix_qwen4_prefill_group_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)
# The same with the prefill-groups fast path as a candidate: on W4A4 and expert-a4-residual artifacts its groups form
# and their differences from the alone runs are counted; elsewhere it is the exact entry's run again.
add_test(NAME infernix_qwen4_prefill_group_candidate_real_test COMMAND infernix_qwen4_prefill_group_real_test)
set_tests_properties(infernix_qwen4_prefill_group_candidate_real_test PROPERTIES
  ENVIRONMENT "INFERNIX_QWEN4_GROUP_CANDIDATE=1" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# --ablate (docs/ablate.md) on the reproducible route: a negligible cut keeps the plain run's bits on every cut path, a
# cut of the last layer's lanes or layer 0's moves the first-token readouts, a strong cut's decode agrees with its
# prefill, and a cut prompt reads the same bits at two prefill chunks of one grid.
infernix_add_test(infernix_qwen4_ablate_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ablate_real.cpp"
  LIBRARIES infernix_engine)
set_tests_properties(infernix_qwen4_ablate_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# --dynamic-ablation on Qwen4-35B-A3B (docs/ablate.md#dynamic-ablation), reproducible route, a synthetic gate split by
# form: stock requests keep the plain run's bits, cut ones (probed or decided by the table) the always-on sidecar's,
# beside each other in one decode batch; raw (stock) and templated (cut) requests of the same tokens never share
# cached state; the reported score equals the FP64 sum over the scoring Engine's hidden states at the user turn's end.
infernix_add_test(infernix_qwen4_dynamic_ablation_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dynamic_ablation_real.cpp"
  LIBRARIES infernix_engine)
set_tests_properties(infernix_qwen4_dynamic_ablation_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
  LABELS "gpu;real" TIMEOUT 3600)

# Startup capture (candidates §23 NU-04; tests turn it off through testing::set_startup_capture): the graph set captured at startup against
# capture at first use, plain, MTP and DFlash2 (INFERNIX_QWEN4_DFLASH2): reproducible-route ids equal, and no graph
# captured after startup on either route.
infernix_add_test(infernix_qwen4_startup_capture_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_startup_capture_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime
  ARGS plain mtp)
add_test(NAME infernix_qwen4_startup_capture_dflash2_real_test
  COMMAND infernix_qwen4_startup_capture_real_test dflash2)
set_tests_properties(infernix_qwen4_startup_capture_real_test infernix_qwen4_startup_capture_dflash2_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# The decode and verification expert calls' fork route at every width up to eight columns, MTP and DFlash2
# (INFERNIX_QWEN4_DFLASH2): no call offered it may lose it to the staging slots (NVFP4-QAD's shared job, design §6.1.3);
# rows: Qwen4-35B-A3B FP8's dflash2-rows rounds of up to eight rows, every call of up to 16 columns.
infernix_add_test(infernix_qwen4_fork_route_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fork_route_real.cpp"
  LIBRARIES infernix_engine infernix_ops
  ARGS mtp)
add_test(NAME infernix_qwen4_fork_route_dflash2_real_test COMMAND infernix_qwen4_fork_route_real_test dflash2)
add_test(NAME infernix_qwen4_fork_route_rows_real_test COMMAND infernix_qwen4_fork_route_real_test rows)
set_tests_properties(infernix_qwen4_fork_route_real_test infernix_qwen4_fork_route_dflash2_real_test
  infernix_qwen4_fork_route_rows_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# A long prompt's layer walk while another lane decodes, with SSD-only experts (issue #5): both
# requests complete with their solo ids and no call reports a silent host.
infernix_add_test(infernix_qwen4_walk_interleave_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_walk_interleave_real.cpp"
  LIBRARIES infernix_engine)
set_tests_properties(infernix_qwen4_walk_interleave_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

infernix_add_test(infernix_qwen4_preemption_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_preemption_real.cpp"
  LIBRARIES infernix_engine)
set_tests_properties(infernix_qwen4_preemption_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# The wide prefill workspace against its plan (design §19.3.7): every wide scope's peak stays within its arena and the
# forward's own allocation plan, on the expert banks, the SSD tier, MTP, DFlash2, two lanes, causal scoring,
# --a8-activations, the packed BF16 KV cache, a chat prompt's pair call, the reproducible route, every KV storage, a
# 48K prompt's 32,768-column MoE group (long) and a walk whose chunks a structural tap cuts below the prefill chunk
# (cut); the _a4_ entry runs the expert-A4 routes (FP4-Local's W4A16 banks only; they skip on every other artifact).
# An entry's scenarios run one after another in one process on one EngineHost, so only its first start page-locks the
# SSD tier's slots and reads their records; each scenario prints its own verdict and the rest run after a failure.
infernix_add_test(infernix_qwen4_wide_plan_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_wide_plan_real.cpp"
  LIBRARIES infernix_engine
  ARGS banks tier mtp two-lanes scoring a8 bf16p chat reproducible kv-bf16 kv-fp8 kv-nvfp4 kv-k8v4 kv-vq2
       kv-k4v2 long cut)
add_test(NAME infernix_qwen4_wide_plan_a4_real_test
  COMMAND infernix_qwen4_wide_plan_real_test a4 a4-residual a4-residual-3)
# dflash2 apart: it skips without INFERNIX_QWEN4_DFLASH2, which inside the main entry read as a pass.
add_test(NAME infernix_qwen4_wide_plan_dflash2_real_test COMMAND infernix_qwen4_wide_plan_real_test dflash2)
set_tests_properties(infernix_qwen4_wide_plan_real_test infernix_qwen4_wide_plan_a4_real_test
  infernix_qwen4_wide_plan_dflash2_real_test
  PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# MTP drafts (one-hot and sampled-mtp-drafts) and a DFlash2 companion drafter (--draft-model) against
# one plain-decoding reference: the sampler's output distribution, greedy tokens, concurrency and the
# drafter's ring through a prefix resume.
infernix_add_test(infernix_qwen4_speculative_sampling_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_speculative_sampling_real.cpp"
  LIBRARIES infernix_engine)
set_tests_properties(infernix_qwen4_speculative_sampling_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# N-gram trees (verify_paths): greedy copies of a two-version prompt verified as trees take the other source's
# branch, and commit the chain arm's tokens up to a near-tie of the target.
infernix_add_test(infernix_qwen4_ngram_tree_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_tree_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_qwen4_ngram_tree_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# Thinking budgets in drafted rounds: a reached budget commits the control (Qwen's guidance or
# --thinking-budget-message, closed by the template's close) after exactly the budget's model tokens, in plain,
# MTP, DFlash2, pair, rows and DFlash2 tree rounds.
infernix_add_test(infernix_qwen4_thinking_budget_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_thinking_budget_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_qwen4_thinking_budget_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

infernix_add_test(infernix_qwen4_decide_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_decide_real.cpp"
  LIBRARIES infernix_engine)
set_tests_properties(infernix_qwen4_decide_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# An EngineHost's reused SSD expert tier: Engines started one after another on one host keep the records the last left
# in its slots and give the reproducible-route tokens of an Engine without a host (the other real tests start on one).
infernix_add_test(infernix_qwen4_engine_host_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_host_real.cpp"
  LIBRARIES infernix_engine)
set_tests_properties(infernix_qwen4_engine_host_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# Fast-path selection rules: where each path applies and which configurations qualify it, and the routes
# --a8-activations gives each configuration.
infernix_add_test(infernix_qwen4_fast_paths_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fast_paths.cpp"
  LIBRARIES infernix_model_runtime)
