# The Qwen4 tokenizer pipeline against tiktoken ids (Qwen4's reference) on the real tokenizer.json: skips without
# INFERNIX_TEST_QWEN4_TOKENIZER_DIR (generate_qwen4_tokenizer_golden.py writes the directory from an artifact).
infernix_add_test(infernix_qwen4_tokenizer_golden_real_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qwen4_tokenizer_golden_real.cpp"
  LIBRARIES infernix_text infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_qwen4_tokenizer_golden_real_test PROPERTIES SKIP_RETURN_CODE 77)

# Qwen4's chat encoding: the compat template through the frontend's renderer and encoder against the reference encoder's
# text and ids (generate_qwen4_chat_golden.py); skips without INFERNIX_TEST_QWEN4_TOKENIZER_DIR. CPU only.
infernix_add_test(infernix_qwen4_chat_golden_real_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qwen4_chat_golden_real.cpp"
  LIBRARIES infernix_engine infernix_core infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_qwen4_chat_golden_real_test PROPERTIES SKIP_RETURN_CODE 77)

# Qwen4's replies (reasoning, text, calls joined directly, a thinking budget's control) through the real Frontend's
# output session and back into the next request's history as the same ids, so the prefix cache resumes from a reply's
# end; skips without INFERNIX_TEST_QWEN4_TOKENIZER_DIR. CPU only.
infernix_add_test(infernix_qwen4_reply_echo_real_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qwen4_reply_echo_real.cpp"
  LIBRARIES infernix_engine infernix_core infernix::json)
set_tests_properties(infernix_qwen4_reply_echo_real_test PROPERTIES SKIP_RETURN_CODE 77)

# Infernix's tool-call parser (strict and tolerant) against Qwen4-35B-A3B's release parser, qwen4_detector.py
# (generate_qwen4_tool_call_golden.py), fed whole and in pieces, on the unconstrained and constrained routes, with its
# differences listed. CPU only.
infernix_add_test(infernix_qwen4_tool_calls_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qwen4_tool_calls.cpp"
  LIBRARIES infernix_engine infernix_core infernix_grammar infernix::json
  NEEDS_SOURCE_DIR)

# The decode round timings that choose draft lengths (round_timing.h): the draft-cost fit's gap bounds and the rows
# rounds' plain-cycle probes, replaying candidates RX-69 and RX-71. CPU only.
infernix_add_test(infernix_qwen4_round_timing_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_round_timing.cpp")

# How a shared round's columns divide among its requests (packed_round.h).
infernix_add_test(infernix_qwen4_packed_round_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_packed_round.cpp"
  LIBRARIES infernix_core)

infernix_add_test(infernix_qwen4_expert_cache_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_cache.cpp"
  LIBRARIES infernix_qwen4_calibrated_order
  NEEDS_SOURCE_DIR)

# The SSD tier's host level (design §19.3.7, R10 host part): slots, read agent, admission. CPU and disk.
infernix_add_test(infernix_qwen4_host_expert_tier_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_host_expert_tier.cpp"
  LIBRARIES infernix_model_runtime)
# --fetch: the tier also as the responder of a fetch channel (mapped words, so a CUDA context).
add_test(NAME infernix_qwen4_host_expert_tier_fetch_test COMMAND infernix_qwen4_host_expert_tier_test --fetch)
set_property(TEST infernix_qwen4_host_expert_tier_fetch_test APPEND PROPERTY LABELS gpu)
set_tests_properties(infernix_qwen4_host_expert_tier_fetch_test PROPERTIES LABELS "gpu")

# The SSD tier's RAM-level controller (design §19.3.7 RT2), host only.
infernix_add_test(infernix_qwen4_host_tier_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_host_tier.cpp"
  LIBRARIES infernix_expert_offload_cache)

# The fused multiplicity miss planner inside moe_route_dispatch_plan, startup calibration, skew
# controller and link factor, and a non-pinned miss read through the CPU service's RecordProvider. Skips GPU
# sections without a GPU.
infernix_add_test(infernix_qwen4_multiplicity_planner_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_multiplicity_planner.cpp"
  LIBRARIES infernix_model_runtime)
set_tests_properties(infernix_qwen4_multiplicity_planner_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu" TIMEOUT 600)

# --loop-adapter: a Looped Qwen adapter read against a text configuration in both layouts, the gate-slot rule, the
# visit expansion, the device bytes a plan counts and every refusal (host only, synthetic adapters).
infernix_add_test(infernix_qwen4_loop_adapter_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loop_adapter.cpp"
  LIBRARIES infernix_model_loading infernix::json)

# --lora on Qwen4-35B-A3B: a PEFT adapter's modules bound to the text configuration, q_proj's row order, the device
# bytes a plan counts on both routes, and every refusal (host only, synthetic adapters).
infernix_add_test(infernix_qwen4_lora_binding_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lora_binding.cpp"
  LIBRARIES infernix_model_loading infernix::json)

infernix_add_test(infernix_qwen4_ngram_hash_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_hash.cpp"
  LIBRARIES infernix_model_loading
  NEEDS_SOURCE_DIR)
# The n-gram hash's reciprocal remainders against the 64-bit division: boundaries, extremes, EOS everywhere.
infernix_add_test(infernix_qwen4_ngram_hash_remainder_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_hash_remainder.cpp"
  LIBRARIES infernix_model_loading)

# The routed experts' activation precision as the config resolves it, with --expert-a4-activations
# (host only, a synthetic directory).
infernix_add_test(infernix_qwen4_expert_activations_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_activations.cpp"
  LIBRARIES infernix_model_loading)
# TEMPORARY (candidates DP-02): the same resolution with W4A4 banks' 16-bit decode switched on.
add_test(NAME infernix_qwen4_expert_activations_a16_decode_test COMMAND infernix_qwen4_expert_activations_test)
set_property(TEST infernix_qwen4_expert_activations_a16_decode_test APPEND PROPERTY LABELS cpu)
set_tests_properties(infernix_qwen4_expert_activations_a16_decode_test PROPERTIES ENVIRONMENT "INFERNIX_TMP_A16_DECODE=1")

# The radix order of the n-gram volume's misses equals sorting the full key.
infernix_add_test(infernix_qwen4_miss_order_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_miss_order.cpp")

# The n-gram volume reader on a synthetic volume (CPU and disk only).
infernix_add_test(infernix_qwen4_ngram_volume_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_volume.cpp"
  LIBRARIES infernix_model_runtime)

# The forward pass on the real artifact (INFERNIX_QWEN4_ARTIFACT): decoding against the prompt route. Its text: 300 ids of
# bench/fixtures/bench_corpus.ids (the Qwen families share the vocabulary).
set(infernix_qwen4_forward_ids "@${PROJECT_SOURCE_DIR}/tests/fixtures/qwen4/forward.ids")
set(infernix_qwen4_score_reference "${CMAKE_CURRENT_BINARY_DIR}/qwen4_score_reference.bin")
# ARGS is needed: without a text the program skips whatever variable is set.
infernix_add_test(infernix_qwen4_forward_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_forward_real.cpp"
  LIBRARIES infernix_model_runtime
  ARGS "${infernix_qwen4_forward_ids}")
set_tests_properties(infernix_qwen4_forward_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)
# A decode row's bits at one to eight rows a call, and a prompt's trimmed last layer against the whole one.
foreach(check decode_widths trim_last_layer)
  string(REPLACE "_" "-" option "--${check}")
  add_test(NAME infernix_qwen4_forward_${check}_real_test
    COMMAND infernix_qwen4_forward_real_test "${infernix_qwen4_forward_ids}" ${option})
  set_tests_properties(infernix_qwen4_forward_${check}_real_test PROPERTIES
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)
endforeach()

# Causal scoring through the Engine against the Forward's teacher-forced logits of the same ids. The forward test writes
# them first (300 rows of the vocabulary, 0.3 GB) and they are removed after it. Skips without INFERNIX_QWEN4_ARTIFACT.
add_test(NAME infernix_qwen4_score_reference_real_test
  COMMAND infernix_qwen4_forward_real_test "${infernix_qwen4_forward_ids}"
          --dump-logits "${infernix_qwen4_score_reference}" --chunk 256 --kv int8)
set_tests_properties(infernix_qwen4_score_reference_real_test PROPERTIES
  SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600 FIXTURES_SETUP infernix_qwen4_score_reference)
add_test(NAME infernix_qwen4_score_reference_removed_real_test
  COMMAND "${CMAKE_COMMAND}" -E rm -f "${infernix_qwen4_score_reference}")
set_tests_properties(infernix_qwen4_score_reference_removed_real_test PROPERTIES
  LABELS "gpu;real" FIXTURES_CLEANUP infernix_qwen4_score_reference)
# --no-fast-paths: the dump runs none of them (test_score_real.cpp).
infernix_add_test(infernix_qwen4_score_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_score_real.cpp"
  LIBRARIES infernix_engine
  ARGS "${infernix_qwen4_forward_ids}" "${infernix_qwen4_score_reference}" --chunk 256 --no-fast-paths)
set_tests_properties(infernix_qwen4_score_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600
  FIXTURES_REQUIRED infernix_qwen4_score_reference)
# Two checks that read no reference: selected logits rows against the scores, and a result that cannot be reserved.
foreach(check logits_rows reserve_fault)
  string(REPLACE "_" "-" option "--${check}")
  add_test(NAME infernix_qwen4_score_${check}_real_test
    COMMAND infernix_qwen4_score_real_test "${infernix_qwen4_forward_ids}" none ${option})
  set_tests_properties(infernix_qwen4_score_${check}_real_test PROPERTIES
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)
endforeach()

# GenerationService::score's preparation control on a real causal-scoring server (cancellation and deadline during
# preparation, RX-307). Skips without INFERNIX_QWEN4_ARTIFACT.
infernix_add_test(infernix_qwen4_score_service_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_score_service_real.cpp"
  LIBRARIES infernix_serve infernix_engine)
set_tests_properties(infernix_qwen4_score_service_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 1800)

# The lossless route on the real artifact (docs/maintainer/lossless-route.md): deterministic, width- and
# selection-invariant scores. Skips without INFERNIX_QWEN4_ARTIFACT.
infernix_add_real_case(infernix_qwen4_lossless_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lossless_real.cpp"
  LIBRARIES infernix_engine)

infernix_add_real_case(infernix_qwen4_lossless_generation_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lossless_generation_real.cpp"
  LIBRARIES infernix_engine)

# The SSD tier's in-place records on the real artifact (memory track R6, RT3/RT4): streamed records
# read through DirectReadQueue equal the pinned load's bytes. Skips without INFERNIX_QWEN4_ARTIFACT.
infernix_add_test(infernix_qwen4_expert_store_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_store_real.cpp"
  LIBRARIES infernix_model_loading)
# Also in the further artifact's pass (label artifact_pass): it reads that artifact's own expert records.
set_tests_properties(infernix_qwen4_expert_store_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
                     LABELS "gpu;real;artifact_pass" TIMEOUT 3600)

# The internal route trace through the public Engine on the real artifact (memory track R0): ids
# identical with the trace on, the trace consistent with the requests, and the graph executables'
# device memory. Skips without INFERNIX_QWEN4_ARTIFACT.
infernix_add_test(infernix_qwen4_route_trace_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_route_trace_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix::json
  ARGS "${PROJECT_SOURCE_DIR}/tests/fixtures/qwen4/route_trace_prompts.json"
       "${CMAKE_CURRENT_BINARY_DIR}/qwen4_route_trace.bin" --max-context 4096)
set_tests_properties(infernix_qwen4_route_trace_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# Engine-level VRAM pressure (memory RT13): the expert cache shrinks and grows under a fake source.
infernix_add_real_case(infernix_qwen4_vram_pressure_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vram_pressure_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)

# Engine-level recovery from a failed expert read: the round's requests fail, the Engine keeps
# serving, and a later request equals the run before the fault.
infernix_add_real_case(infernix_qwen4_expert_fault_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_fault_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)

# A Vision window the expert cache cannot lend (a test hook's limit, and a long prefill's leases on the
# other lane): the image request waits or is refused alone (media_budget_exceeded) and the Engine keeps
# serving (candidates SS-01). Needs a Qwen4 artifact with the vision tower.
infernix_add_real_case(infernix_qwen4_vision_lend_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_lend_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)

# A new chat asking about the same image resumes past it (a structural tap at the media's end) and encodes no
# image (QC-01). Needs a Qwen4 artifact with the vision tower.
infernix_add_real_case(infernix_qwen4_media_reask_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_media_reask_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)

# A request that finishes while another request's binding spans Engine cycles (a test hook holds it open, as a
# Vision encode lent its window runs): its result arrives before the binding ends, with its usage fields, both
# requests keep their solo ids, and its next turn resumes from the endpoint it published (QN-04).
infernix_add_real_case(infernix_qwen4_finish_beside_binding_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_finish_beside_binding_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)

# A request waiting for the KV cache to grow is bound at a long prompt's walk-span boundary, when the prompt's
# lent frames can go back, not after the whole prompt (GitHub #24); both requests keep their solo ids.
infernix_add_real_case(infernix_qwen4_queued_growth_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_queued_growth_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)

# An idle Engine's KV pool growth whose chunk the device refuses in the memory the free-memory reading offered (a test
# seam; under WDDM it refused a request that fit, HTTP 503, 2026-11-28) takes the memory from the expert frames: the
# request completes and keeps its ids.
infernix_add_real_case(infernix_qwen4_kv_growth_refusal_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kv_growth_refusal_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)

# The Engine's no-progress watch (candidates ZK-02): a test hook stalls the Engine with a request bound, the
# watch warns and heals within its test-shortened bounds, and a request queued behind the stall completes.
infernix_add_real_case(infernix_qwen4_no_progress_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_no_progress_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)

# Recovery from a unit out of device memory (fix sweep FS-01): an injected shortage at a sweep of CUDA_CHECK
# counts fails the request in flight, the Engine keeps serving with an intact prefix cache, a queued request
# completes, and eight failures in a row stop the Engine (tests/memory_exhausted_recovery.h).
infernix_add_real_case(infernix_qwen4_memory_exhausted_real_test
  FAMILY qwen4
  SOLO
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_memory_exhausted_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
# The same steps for a workspace overflow (GitHub #115): an injected ArenaExhausted at a sweep of DeviceArena
# allocation counts fails the requests in flight with the internal error and the Engine keeps serving.
infernix_add_real_case(infernix_qwen4_workspace_overflow_real_test FAMILY qwen4 MEMBER memory_exhausted ARGS workspace SOLO)
# A shortage while a DFlash2 round's results are awaited, its commit graph behind its gate (INFERNIX_QWEN4_DFLASH2): the
# Engine recovers at once, not at the gate's bound of 120 s.
infernix_add_real_case(infernix_qwen4_commit_wait_real_test FAMILY qwen4 MEMBER memory_exhausted ARGS commit_wait SOLO)

# The Vision encode window's placement and visual columns (host only).
infernix_add_test(infernix_qwen4_vision_window_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_window.cpp"
  LIBRARIES infernix_model_runtime)

# FP4-Local's nvfp4_rg16_v1 vision MLP and merger at binding, Linear planning and offload staging
# (host only).
infernix_add_test(infernix_qwen4_vision_rg16_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_rg16.cpp"
  LIBRARIES infernix_model_loading)

# The prefix cache's prefill call planner: coverage, grids, exact-tap admission (host only).
infernix_add_test(infernix_qwen4_call_plan_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_call_plan.cpp"
  LIBRARIES infernix_model_runtime)

# --dynamic-ablation's host pieces (host only): the gate score against an FP64 oracle, the decision table, its saved
# bytes, the cut's prefix-cache tag and Qwen4-35B-A3B's user turn ends.
infernix_add_test(infernix_qwen4_dynamic_ablation_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dynamic_ablation.cpp"
  LIBRARIES infernix_model_runtime)

# The CUDA graphs the startup capture leaves to their first use, as the KV top-up holds memory back (host only).
infernix_add_test(infernix_qwen4_graph_first_use_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_graph_first_use.cpp"
  LIBRARIES infernix_model_runtime)

# What a pause leaves in the prefix cache, as pause_replay_tokens prices it (host only).
infernix_add_test(infernix_qwen4_prefix_pause_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefix_pause.cpp"
  LIBRARIES infernix_model_runtime)

# RoPE staging of a lane: prompt M-RoPE, later tokens, block starts, MTP sub-chunks (host only).
infernix_add_test(infernix_qwen4_rope_positions_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_rope_positions.cpp"
  LIBRARIES infernix_model_runtime)

# The startup RAM ledger (host only).
infernix_add_test(infernix_qwen4_memory_plan_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_memory_plan.cpp"
  LIBRARIES infernix_engine infernix_model_loading)

# Prefix-cache state images and page records on synthetic Device pools (no model; skips without a GPU).
infernix_add_test(infernix_qwen4_prefix_state_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefix_state_image.cpp"
  LIBRARIES infernix_model_runtime)
set_tests_properties(infernix_qwen4_prefix_state_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# ExpertResidency::shrink_bytes on an unevenly mapped cache (three record strides, a grow its limit stopped after the
# first pool): the bytes asked for unmapped and no pool grown, where frames at the average frame freed less (GPU with
# VMM, synthetic: no model; skips without one).
infernix_add_test(infernix_qwen4_expert_residency_shrink_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_residency_shrink.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_qwen4_expert_residency_shrink_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
  LABELS "gpu" TIMEOUT 600)

# The prefix cache through the public Engine on the real artifact (INFERNIX_QWEN4_ARTIFACT): tap,
# Host-block and endpoint resumes against cold and lane-resident runs, plain and MTP; and the capture results it keeps
# do not grow over 17 requests, pairs cancelled 400 ms after submission among them (--capture-growth runs that case
# alone).
infernix_add_real_case(infernix_qwen4_prefix_cache_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefix_cache_real.cpp"
  LIBRARIES infernix_engine)
# NVFP4 and K8V4 KV, whose exact windows the lane images carry: the scenarios that depend on them (--window in the
# test's header). The grouped case above runs every scenario, on INT8.
foreach(kv nvfp4 k8v4)
  infernix_add_real_case(infernix_qwen4_prefix_cache_${kv}_real_test FAMILY qwen4 MEMBER prefix_cache SOLO
    ARGS --window)
  set_tests_properties(infernix_qwen4_prefix_cache_${kv}_real_test PROPERTIES ENVIRONMENT "INFERNIX_QWEN4_KV=${kv}")
endforeach()

# A continuation resumed after speculative decoding against a cold run, MTP and DFlash2 (INFERNIX_QWEN4_DFLASH2),
# on the reproducible route (bit-identical) and the default route (the resumed continuation no further from the
# lossless route's exact model than the cold one, within max(1.5 x, 0.05)).
# The DFlash2 case is an entry of its own (as in every test here that has one): it skips without
# INFERNIX_QWEN4_DFLASH2, and inside the MTP entry that skip read as a pass.
infernix_add_real_case(infernix_qwen4_resume_cold_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_resume_cold_real.cpp"
  LIBRARIES infernix_engine
  ARGS mtp)
infernix_add_real_case(infernix_qwen4_resume_cold_dflash2_real_test FAMILY qwen4 MEMBER resume_cold ARGS dflash2)
infernix_add_real_case(infernix_qwen4_resume_width_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_resume_width_real.cpp"
  LIBRARIES infernix_engine)

# The reproducible route's prefill bits across call widths over one call grid: whether its chunk could follow the
# expert cache by merging whole grid calls (real artifact).
infernix_add_real_case(infernix_qwen4_prefill_width_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefill_width_real.cpp"
  LIBRARIES infernix_engine)

# Prefill groups (KJ-02): prompts admitted together prefill their last units in one joint call, each keeping its own
# readout, reply and taps bit for bit (real artifact).
infernix_add_real_case(infernix_qwen4_prefill_group_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefill_group_real.cpp"
  LIBRARIES infernix_engine)
# The same with the prefill-groups fast path as a candidate: on W4A4 and expert-a4-residual artifacts its groups form
# and their differences from the alone runs are counted; elsewhere it is the exact entry's run again.
infernix_add_real_case(infernix_qwen4_prefill_group_candidate_real_test FAMILY qwen4 MEMBER prefill_group ARGS candidate)

# --ablate (docs/ablate.md) on the reproducible route: a negligible cut keeps the plain run's bits on every cut path, a
# cut of the last layer's lanes or layer 0's moves the first-token readouts, a strong cut's decode agrees with its
# prefill, and a cut prompt reads the same bits at two prefill chunks of one grid.
infernix_add_real_case(infernix_qwen4_ablate_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ablate_real.cpp"
  LIBRARIES infernix_engine infernix::json)

# --dynamic-ablation on Qwen4-35B-A3B (docs/ablate.md#dynamic-ablation), reproducible route, a synthetic gate split by
# form: stock requests keep the plain run's bits, cut ones (probed or decided by the table) the always-on sidecar's,
# beside each other in one decode batch; raw (stock) and templated (cut) requests of the same tokens never share
# cached state; the reported score equals the FP64 sum over the scoring Engine's hidden states at the user turn's end.
infernix_add_real_case(infernix_qwen4_dynamic_ablation_real_test
  FAMILY qwen4
  SOLO
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dynamic_ablation_real.cpp"
  LIBRARIES infernix_engine infernix::json)

# --lora on Qwen4-35B-A3B (docs/lora.md), synthetic adapters on every adapted module kind and layer: a zero adapter keeps
# the plain bits (reproducible and lossless scoring, reproducible generation); each fast route's effect of an adapter
# (at full depth, and of each module alone on the last two layers) follows the lossless route's exact adapter path;
# eight lanes give each prompt's outcome alone; DFlash2, --ablate,
# --dynamic-ablation and --loop-adapter (INFERNIX_QWEN4_LOOP_ADAPTER) beside the adapter keep their references.
infernix_add_real_case(infernix_qwen4_lora_real_test
  FAMILY qwen4
  SOLO
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lora_real.cpp"
  LIBRARIES infernix_engine infernix::json)
# Its scoring window is the perplexity corpus's first WikiText stream (eval/corpora/perplexity-1m).
set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/test_lora_real.cpp" PROPERTIES
  COMPILE_DEFINITIONS "INFERNIX_SOURCE_DIR=\"${PROJECT_SOURCE_DIR}\"")

# Startup capture (candidates §23 NU-04; tests turn it off through testing::set_startup_capture): the graph set captured at startup against
# capture at first use, plain, MTP and DFlash2 (INFERNIX_QWEN4_DFLASH2): reproducible-route ids equal, and no graph
# captured after startup on either route.
infernix_add_real_case(infernix_qwen4_startup_capture_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_startup_capture_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime
  ARGS plain mtp)
infernix_add_real_case(infernix_qwen4_startup_capture_dflash2_real_test FAMILY qwen4 MEMBER startup_capture ARGS dflash2)

# The decode and verification expert calls' fork route at every width up to eight columns, MTP and DFlash2
# (INFERNIX_QWEN4_DFLASH2): no call offered it may lose it to the staging slots (NVFP4-QAD's shared job, design §6.1.3);
# rows: Qwen4-35B-A3B FP8's dflash2-rows rounds of up to eight rows, every call of up to 16 columns.
infernix_add_real_case(infernix_qwen4_fork_route_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fork_route_real.cpp"
  LIBRARIES infernix_engine infernix_ops
  ARGS mtp)
infernix_add_real_case(infernix_qwen4_fork_route_dflash2_real_test FAMILY qwen4 MEMBER fork_route ARGS dflash2)
infernix_add_real_case(infernix_qwen4_fork_route_rows_real_test FAMILY qwen4 MEMBER fork_route ARGS rows SOLO)

# A long prompt's layer walk while another lane decodes, with SSD-only experts (issue #5): both
# requests complete with their solo ids and no call reports a silent host.
infernix_add_real_case(infernix_qwen4_walk_interleave_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_walk_interleave_real.cpp"
  LIBRARIES infernix_engine)

infernix_add_real_case(infernix_qwen4_preemption_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_preemption_real.cpp"
  LIBRARIES infernix_engine)

# The wide prefill workspace against its plan (design §19.3.7): every wide scope's peak stays within its arena and the
# forward's own allocation plan, on the expert banks, the SSD tier, MTP, DFlash2, two lanes, causal scoring,
# --a8-activations, the packed BF16 KV cache, a chat prompt's pair call, the reproducible route, every KV storage, a
# 48K prompt's 32,768-column MoE group (long) and a walk whose chunks a structural tap cuts below the prefill chunk
# (cut); the _a4_ entry runs the expert-A4 routes (FP4-Local's W4A16 banks only; they skip on every other artifact).
# An entry's scenarios run one after another in one process on one EngineHost, so only its first start page-locks the
# SSD tier's slots and reads their records; each scenario prints its own verdict and the rest run after a failure.
infernix_add_real_case(infernix_qwen4_wide_plan_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_wide_plan_real.cpp"
  LIBRARIES infernix_engine
  ARGS banks tier mtp two-lanes scoring a8 bf16p chat reproducible kv-bf16 kv-fp8 kv-nvfp4 kv-k8v4
       kv-k4v2 long cut)
infernix_add_real_case(infernix_qwen4_wide_plan_a4_real_test FAMILY qwen4 MEMBER wide_plan ARGS a4 a4-residual a4-residual-3 SOLO)
# dflash2 apart: it skips without INFERNIX_QWEN4_DFLASH2, which inside the main entry read as a pass.
infernix_add_real_case(infernix_qwen4_wide_plan_dflash2_real_test FAMILY qwen4 MEMBER wide_plan ARGS dflash2)
# dspine2 needs Qwen4-35B-A3B's FP8 artifact and INFERNIX_QWEN4_DSPINE2.
infernix_add_real_case(infernix_qwen4_wide_plan_dspine2_real_test FAMILY qwen4 MEMBER wide_plan ARGS dspine2 SOLO)
# DSpine2's inputs (INFERNIX_QWEN4_DSPINE2): each layer's last visit under a loop adapter, and a walked prompt's last row
# (offloaded experts: the FP8 artifact).
infernix_add_real_case(infernix_qwen4_dspine2_drafts_real_test
  FAMILY qwen4
  SOLO
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dspine2_drafts_real.cpp"
  LIBRARIES infernix_engine)

# The reproducible route with the routed experts resident in VRAM against offloaded to RAM: the same bits. It needs an
# NVFP4 Qwen4-35B-A3B artifact, whose experts fit the card, and skips on every other.
infernix_add_real_case(infernix_qwen4_expert_placement_real_test
  FAMILY qwen4
  SOLO
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_placement_real.cpp"
  LIBRARIES infernix_engine)

# MTP drafts (one-hot and sampled-mtp-drafts) and a DFlash2 companion drafter (--draft-model) against
# one plain-decoding reference: the sampler's output distribution, greedy tokens, concurrency and the
# drafter's ring through a prefix resume.
infernix_add_real_case(infernix_qwen4_speculative_sampling_real_test
  FAMILY qwen4
  SOLO
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_speculative_sampling_real.cpp"
  LIBRARIES infernix_engine)

# N-gram trees (verify_paths): greedy copies of a two-version prompt verified as trees take the other source's
# branch, and commit the chain arm's tokens up to a near-tie of the target.
infernix_add_real_case(infernix_qwen4_ngram_tree_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_tree_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)

# block-copies: reprints verified in prompt calls against the same replies in copy rounds.
infernix_add_test(infernix_qwen4_block_copies_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_block_copies_real.cpp"
  LIBRARIES infernix_engine)
set_tests_properties(infernix_qwen4_block_copies_real_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;real" TIMEOUT 600)

# Rounds several requests share, drafting (packed_round.h, dflash2-pairs), against each request alone under the lossless route's judgement.
infernix_add_real_case(infernix_qwen4_shared_rounds_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_shared_rounds_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)

# Thinking budgets in drafted rounds: a reached budget commits the control (Qwen's guidance or
# --thinking-budget-message, closed by the template's close) after exactly the budget's model tokens, in plain,
# MTP, DFlash2, pair, rows and DFlash2 tree rounds.
infernix_add_real_case(infernix_qwen4_thinking_budget_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_thinking_budget_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)

# The two reasoning closes on the reproducible route, beside the budget case in the same source.
infernix_add_real_case(infernix_qwen4_thinking_close_real_test FAMILY qwen4 SOLO)

# A prefill chunk of 128 tokens: a prompt's last chunk and its tail in one call (offloaded experts), and a
# --thinking-budget-message longer than the chunk (lossless: the reply of a start whose chunk holds it); and the few tokens at a
# prompt's end that run through the captured rounds.
infernix_add_real_case(infernix_qwen4_small_chunks_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_small_chunks_real.cpp"
  LIBRARIES infernix_engine)

# Where --max-context auto puts the experts of a Qwen4-35B-A3B as the free VRAM shrinks (plans alone).
infernix_add_real_case(infernix_qwen4_resident_room_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_resident_room_real.cpp"
  LIBRARIES infernix_engine)

# The certified output head: the replies of an Engine that computes every head whole, token for token.
infernix_add_real_case(infernix_qwen4_certified_head_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_certified_head_real.cpp"
  LIBRARIES infernix_engine)

# --weights dense8: the bit-exact artifact's dense matrices as the Dense8 artifact stores them, word for word
# (INFERNIX_QWEN4_ARTIFACT the Dense8 one, INFERNIX_QWEN4_BF16_ARTIFACT the bit-exact one, INFERNIX_QWEN4_FP8_ARTIFACT too when set).
infernix_add_real_case(infernix_qwen4_dense8_weights_real_test
  FAMILY qwen4
  SOLO
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dense8_weights_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)

infernix_add_real_case(infernix_qwen4_decide_real_test
  FAMILY qwen4
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_decide_real.cpp"
  LIBRARIES infernix_engine)

# An EngineHost's reused SSD expert tier: Engines started one after another on one host keep the records the last left
# in its slots and give the reproducible-route tokens of an Engine without a host (the other real tests start on one).
infernix_add_real_case(infernix_qwen4_engine_host_real_test
  FAMILY qwen4
  SOLO
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_host_real.cpp"
  LIBRARIES infernix_engine)

# Fast-path selection rules: where each path applies and which configurations qualify it, and the routes
# --a8-activations gives each configuration.
infernix_add_test(infernix_qwen4_fast_paths_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fast_paths.cpp"
  LIBRARIES infernix_model_runtime)

# The release entries of the qwen4 real family (tests/real_family.h): each runs its cases in order in one process,
# so the cases after its first start their Engines on the warm EngineHost (~25 s less each on Flash-Next than a process
# of their own) and each prints its own verdict, the rest running after a failure. Grouped by what they share: the
# test switches a case sets are cleared when it ends, but a case that crashes the process takes its group's later
# cases with it, so the long cases and the fault-injecting ones are in groups apart. The SOLO cases above start
# processes of their own (engine_host compares a cold start with warm ones; memory_exhausted exhausts the device;
# speculative_sampling is a quarter of the pass alone; the others skip by design on the release artifacts).
infernix_add_real_group(infernix_qwen4_long_group_real_test FAMILY qwen4 CASES
  prefix_cache
  "wide_plan banks tier mtp two-lanes scoring a8 bf16p chat reproducible kv-bf16 kv-fp8 kv-nvfp4 kv-k8v4 kv-k4v2 long cut"
  ablate
  ngram_tree
  lossless_generation
  prefill_width)
infernix_add_real_group(infernix_qwen4_core_group_real_test FAMILY qwen4 CASES
  certified_head
  resume_width
  prefill_group
  "startup_capture plain mtp"
  "resume_cold mtp"
  "fork_route mtp"
  lossless
  queued_growth
  media_reask
  vision_lend
  thinking_budget
  small_chunks
  resident_room)
# Test switches that stall, fail or squeeze the Engine (each case clears its own when it ends).
infernix_add_real_group(infernix_qwen4_hooks_group_real_test FAMILY qwen4 CASES
  vram_pressure
  no_progress
  expert_fault
  kv_growth_refusal
  walk_interleave
  "prefill_group candidate")
# The cases the release suite also runs on FP4-Local (with the _a4_ entry above).
infernix_add_real_group(infernix_qwen4_fp4_group_real_test FAMILY qwen4 CASES
  decide
  preemption
  finish_beside_binding)
# The DFlash2 companion's cases (INFERNIX_QWEN4_DFLASH2): without it the whole entry skips, never a pass.
infernix_add_real_group(infernix_qwen4_dflash2_group_real_test FAMILY qwen4 CASES
  "resume_cold dflash2"
  "startup_capture dflash2"
  "fork_route dflash2"
  "wide_plan dflash2"
  shared_rounds)

# The release suite's pass on a further Flash-Next artifact of another layout (NVIDIA NVFP4 Dense8, whose shared expert
# takes the dense path QAD's routed-bank layout skips): `ctest -L artifact_pass` runs the cases that compare outputs,
# numerics or memory forecasts, which a layout can change (12-07: ngram_tree and resume_cold failed on Dense8 alone).
# Scheduling, lifecycle and test-switch cases, which no weight layout reaches, run on the first artifact only.
infernix_add_real_group(infernix_qwen4_artifact_pass_real_test FAMILY qwen4 PASS artifact_pass CASES
  "wide_plan banks tier mtp two-lanes scoring a8 bf16p chat reproducible kv-bf16 kv-fp8 kv-nvfp4 kv-k8v4 kv-k4v2 long cut"
  ngram_tree
  lossless_generation
  prefill_width
  certified_head
  resume_width
  prefill_group
  "startup_capture plain mtp"
  "resume_cold mtp"
  "fork_route mtp"
  lossless)
# A member runs once a process, and a DFlash2 case that skips must not ride in a passing entry: two entries more.
infernix_add_real_group(infernix_qwen4_artifact_pass_candidate_real_test FAMILY qwen4 PASS artifact_pass CASES
  "prefill_group candidate")
infernix_add_real_group(infernix_qwen4_artifact_pass_dflash2_real_test FAMILY qwen4 PASS artifact_pass CASES
  "resume_cold dflash2")
