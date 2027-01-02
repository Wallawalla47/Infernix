# The Mistral 5 tokenizer (tekken v15) against mistral-common's ids on the real tekken.json (CPU only): skips without
# INFERNIX_TEST_MISTRAL5_TEKKEN (the checkpoint's tekken.json; generate_tokenizer_golden.py writes the golden).
infernix_add_test(infernix_mistral5_tokenizer_golden_real_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tokenizer_golden_real.cpp"
  LIBRARIES infernix_text infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_mistral5_tokenizer_golden_real_test PROPERTIES SKIP_RETURN_CODE 77)
# The perplexity tool's vocabulary fingerprint (header only), which a token ranking binds to.
target_include_directories(infernix_mistral5_tokenizer_golden_real_test PRIVATE ${PROJECT_SOURCE_DIR}/apps/perplexity)
# The text config on the checkpoint's params.json: sizes, blocks and every refusal (CPU only, fixture in the tree).
infernix_add_test(infernix_mistral5_config_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_config.cpp"
  LIBRARIES infernix_model_loading infernix::json
  NEEDS_SOURCE_DIR)
# The reply parser: channels, calls and fallbacks token by token, against the reference's literals and §15's
# departures (CPU only, no tokenizer).
infernix_add_test(infernix_mistral5_reply_parser_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_reply_parser.cpp"
  LIBRARIES infernix_model_runtime)
# The Program's host rules: snapshots between a prompt's calls (CPU only).
infernix_add_test(infernix_mistral5_program_rules_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_program_rules.cpp"
  LIBRARIES infernix_model_runtime)
# The output session on a synthetic tokenizer: transactions, stops, limits, budget, bans, raw (CPU only).
infernix_add_test(infernix_json_argument_stream_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_json_argument_stream.cpp"
  LIBRARIES infernix_model_runtime infernix_text infernix::json)
# Which image a vision tower's buffers hold, with a stand-in tower: prompts that take turns encode each image once.
infernix_add_test(infernix_encoded_runs_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_encoded_runs.cpp"
  LIBRARIES infernix_model_runtime infernix_core)
set_tests_properties(infernix_encoded_runs_test PROPERTIES SKIP_RETURN_CODE 77)
infernix_add_test(infernix_mistral5_output_session_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_output_session.cpp"
  LIBRARIES infernix_model_runtime infernix_text infernix::json)
# The frontend on the checkpoint's tekken.json: efforts, model-written flags, next-turn history, taps, tools, refusals,
# a session's call (CPU only): skips without INFERNIX_TEST_MISTRAL5_TEKKEN.
infernix_add_test(infernix_mistral5_frontend_real_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend_real.cpp"
  LIBRARIES infernix_model_runtime infernix_text infernix::json)
set_tests_properties(infernix_mistral5_frontend_real_test PROPERTIES SKIP_RETURN_CODE 77)
# The frontend's images on the checkpoint's tekken.json: spans and pixels in encoded order, geometry-only counts, prefix
# keys, the long-side cap and the image budget, refusals (CPU only, raw RGB images): skips without
# INFERNIX_TEST_MISTRAL5_TEKKEN.
infernix_add_test(infernix_mistral5_frontend_images_real_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend_images_real.cpp"
  LIBRARIES infernix_model_runtime infernix_text infernix::json)
set_tests_properties(infernix_mistral5_frontend_images_real_test PROPERTIES SKIP_RETURN_CODE 77)
# The constrained route on the checkpoint's tekken.json: mask walks of every constrained turn, the framing, refusals
# (CPU only): skips without INFERNIX_TEST_MISTRAL5_TEKKEN.
infernix_add_test(infernix_mistral5_constraints_real_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_constraints_real.cpp"
  LIBRARIES infernix_model_runtime infernix_text infernix::json)
set_tests_properties(infernix_mistral5_constraints_real_test PROPERTIES SKIP_RETURN_CODE 77)
# The image encoder against mistral-common's ImageEncoder with OpenCV: grids, tokens and processed images bit for bit
# (CPU only, fixture in the tree; generate_image_golden.py writes it).
infernix_add_test(infernix_mistral5_image_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image.cpp"
  LIBRARIES infernix_model_runtime infernix::json
  NEEDS_SOURCE_DIR)
# The v15 chat encoding against mistral-common's ids, and its Python JSON against Python's (CPU only): skips without
# INFERNIX_TEST_MISTRAL5_TEKKEN (generate_chat_golden.py writes the golden).
infernix_add_test(infernix_mistral5_chat_encoding_golden_real_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_chat_encoding_golden_real.cpp"
  LIBRARIES infernix_model_runtime infernix_text infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_mistral5_chat_encoding_golden_real_test PROPERTIES SKIP_RETURN_CODE 77)

infernix_add_test(infernix_mistral5_sparse_mqa_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sparse_mqa.cpp"
  LIBRARIES infernix_model_runtime)
set_tests_properties(infernix_mistral5_sparse_mqa_test PROPERTIES SKIP_RETURN_CODE 77)

infernix_add_test(infernix_mistral5_sparse_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sparse_real.cpp"
  LIBRARIES infernix_model_runtime infernix::json)
set_tests_properties(infernix_mistral5_sparse_real_test PROPERTIES SKIP_RETURN_CODE 77)

infernix_add_test(infernix_mistral5_gdp_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdp_real.cpp"
  LIBRARIES infernix_model_runtime infernix::json)
set_tests_properties(infernix_mistral5_gdp_real_test PROPERTIES SKIP_RETURN_CODE 77)

infernix_add_test(infernix_mistral5_ffn_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ffn_real.cpp"
  LIBRARIES infernix_model_runtime infernix::json)
set_tests_properties(infernix_mistral5_ffn_real_test PROPERTIES SKIP_RETURN_CODE 77)

infernix_add_test(infernix_mistral5_prefix_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefix_real.cpp"
  LIBRARIES infernix_model_runtime infernix::json)
set_tests_properties(infernix_mistral5_prefix_real_test PROPERTIES SKIP_RETURN_CODE 77)

infernix_add_test(infernix_mistral5_latent_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_latent.cpp"
  LIBRARIES infernix_model_runtime infernix::json)
set_tests_properties(infernix_mistral5_latent_test PROPERTIES SKIP_RETURN_CODE 77)

infernix_add_test(infernix_mistral5_trunk_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_trunk_real.cpp"
  LIBRARIES infernix_model_runtime infernix::json)
set_tests_properties(infernix_mistral5_trunk_real_test PROPERTIES SKIP_RETURN_CODE 77)

infernix_add_test(infernix_mistral5_vision_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_real.cpp"
  LIBRARIES infernix_model_runtime infernix::json)
set_tests_properties(infernix_mistral5_vision_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300)

infernix_add_test(infernix_mistral5_multimodal_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_multimodal_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix_core infernix::json)
set_tests_properties(infernix_mistral5_multimodal_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 360)

infernix_add_test(infernix_mistral5_tier_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tier_real.cpp"
  LIBRARIES infernix_engine infernix_core infernix::json)
set_tests_properties(infernix_mistral5_tier_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 460)

infernix_add_test(infernix_mistral5_vram_pressure_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vram_pressure_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_mistral5_vram_pressure_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240)

infernix_add_test(infernix_mistral5_cpu_assist_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_cpu_assist_real.cpp"
  LIBRARIES infernix_engine infernix_core infernix::json)
set_tests_properties(infernix_mistral5_cpu_assist_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300)

add_test(NAME infernix_mistral5_short_prompt_assist_real_test COMMAND infernix_mistral5_cpu_assist_real_test --short-prompts)
set_tests_properties(infernix_mistral5_short_prompt_assist_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300)

infernix_add_test(infernix_mistral5_engine_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_real.cpp"
  LIBRARIES infernix_engine infernix::json)
set_tests_properties(infernix_mistral5_engine_real_test PROPERTIES SKIP_RETURN_CODE 77)
foreach(kv int8 k4v2 nvfp4 k8v4 lossless)
  add_test(NAME infernix_mistral5_shared_score_${kv}_real_test COMMAND infernix_mistral5_engine_real_test --shared ${kv})
  set_tests_properties(infernix_mistral5_shared_score_${kv}_real_test PROPERTIES
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS gpu TIMEOUT 300)
endforeach()

infernix_add_test(infernix_mistral5_ablate_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ablate_real.cpp"
  LIBRARIES infernix_engine infernix::json)
set_tests_properties(infernix_mistral5_ablate_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300)
add_test(NAME infernix_mistral5_ablate_turns_real_test COMMAND infernix_mistral5_ablate_real_test --turns)
set_tests_properties(infernix_mistral5_ablate_turns_real_test PROPERTIES
  SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS gpu TIMEOUT 400)
add_test(NAME infernix_mistral5_ablate_full_real_test COMMAND infernix_mistral5_ablate_real_test --full)
set_tests_properties(infernix_mistral5_ablate_full_real_test PROPERTIES
  SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS gpu TIMEOUT 720)

infernix_add_test(infernix_mistral5_lora_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lora.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix_core infernix::json)
foreach(route slice full)
  add_test(NAME infernix_mistral5_lora_${route}_real_test COMMAND infernix_mistral5_lora_test --${route})
  set_tests_properties(infernix_mistral5_lora_${route}_real_test PROPERTIES
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS gpu TIMEOUT 450)
endforeach()

infernix_add_test(infernix_mistral5_host_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_host_real.cpp"
  LIBRARIES infernix_engine infernix::json)
set_tests_properties(infernix_mistral5_host_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 450)

infernix_add_test(infernix_mistral5_generation_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_generation_real.cpp"
  LIBRARIES infernix_engine infernix_core infernix::json)
set_tests_properties(infernix_mistral5_generation_real_test PROPERTIES SKIP_RETURN_CODE 77)

infernix_add_test(infernix_mistral5_chain_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_chain_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix_core infernix::json)
set_tests_properties(infernix_mistral5_chain_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600)
foreach(codec bf16p nvfp4 k8v4 k4v2)
  add_test(NAME infernix_mistral5_chain_${codec}_real_test COMMAND infernix_mistral5_chain_real_test --kv ${codec})
  set_tests_properties(infernix_mistral5_chain_${codec}_real_test PROPERTIES LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 360)
endforeach()
add_test(NAME infernix_mistral5_indexed_real_test COMMAND infernix_mistral5_chain_real_test --indexed)
set_tests_properties(infernix_mistral5_indexed_real_test PROPERTIES LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 520)
add_test(NAME infernix_mistral5_groups_real_test COMMAND infernix_mistral5_chain_real_test --groups)
set_tests_properties(infernix_mistral5_groups_real_test PROPERTIES LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 360)
add_test(NAME infernix_mistral5_controls_real_test COMMAND infernix_mistral5_chain_real_test --controls)
set_tests_properties(infernix_mistral5_controls_real_test PROPERTIES LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240)
add_test(NAME infernix_mistral5_draft_rows_real_test COMMAND infernix_mistral5_chain_real_test --rows)
set_tests_properties(infernix_mistral5_draft_rows_real_test PROPERTIES
  LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 900)
add_test(NAME infernix_mistral5_gate_real_test COMMAND infernix_mistral5_chain_real_test)
set_tests_properties(infernix_mistral5_gate_real_test PROPERTIES ENVIRONMENT "INFERNIX_TEST_MISTRAL5_GATE=1"
  LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 400)

# The output head by bits: the replies of an Engine that keeps it row by row and computes all of it, token for token.
infernix_add_test(infernix_mistral5_split_head_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_split_head_real.cpp"
  LIBRARIES infernix_engine)
set_tests_properties(infernix_mistral5_split_head_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300)

infernix_add_test(infernix_mistral5_logits_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_logits_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix::json)
set_tests_properties(infernix_mistral5_logits_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 280)

infernix_add_test(infernix_mistral5_pair_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_pair_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix::json)
set_tests_properties(infernix_mistral5_pair_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600)

infernix_add_test(infernix_mistral5_prefix_cache_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefix_cache_real.cpp"
  LIBRARIES infernix_engine infernix_core infernix::json)
set_tests_properties(infernix_mistral5_prefix_cache_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600)

add_test(NAME infernix_mistral5_window_prefix_real_test COMMAND infernix_mistral5_prefix_cache_real_test --window)
set_tests_properties(infernix_mistral5_window_prefix_real_test PROPERTIES
  LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 400)

add_test(NAME infernix_mistral5_pair_cache_real_test COMMAND infernix_mistral5_prefix_cache_real_test --pairs)
set_tests_properties(infernix_mistral5_pair_cache_real_test PROPERTIES
  LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 400)

add_test(NAME infernix_mistral5_reply_cache_real_test COMMAND infernix_mistral5_prefix_cache_real_test --replies)
set_tests_properties(infernix_mistral5_reply_cache_real_test PROPERTIES
  LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 400)

infernix_add_test(infernix_mistral5_preemption_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_preemption_real.cpp"
  LIBRARIES infernix_engine infernix_core infernix::json)
set_tests_properties(infernix_mistral5_preemption_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600)

infernix_add_test(infernix_mistral5_prefill_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefill_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix_core infernix::json)
set_tests_properties(infernix_mistral5_prefill_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600)
# Its other checks, each an entry (tests/README.md says what they compare): the default route's prompt paths, captured
# graphs and one or three drafts against plain eager decoding (also with 8-bit and 4-bit activations and the blocked FP8
# KV), prompts in memory lent by the expert cache, and calls of up to 16,384 tokens.
set(mistral5_prefill_fast "INFERNIX_TEST_MISTRAL5_FAST=1")
set(mistral5_prefill_graphs "INFERNIX_TEST_MISTRAL5_GRAPHS=1;INFERNIX_TEST_MISTRAL5_K3=1")
set(mistral5_prefill_a8 "INFERNIX_TEST_MISTRAL5_GRAPHS=1;INFERNIX_TEST_MISTRAL5_A8=1")
set(mistral5_prefill_a4 "INFERNIX_TEST_MISTRAL5_GRAPHS=1;INFERNIX_TEST_MISTRAL5_A4=1")
set(mistral5_prefill_blocked "INFERNIX_TEST_MISTRAL5_GRAPHS=1;INFERNIX_TEST_MISTRAL5_BLOCKED=1")
set(mistral5_prefill_lent "INFERNIX_TEST_MISTRAL5_LENT=1")
set(mistral5_prefill_wide "INFERNIX_TEST_MISTRAL5_WIDE=1")
set(mistral5_prefill_chunks "INFERNIX_TEST_MISTRAL5_WIDE=2")
foreach(mode fast graphs a8 a4 blocked lent wide chunks)
  add_test(NAME infernix_mistral5_prefill_${mode}_real_test COMMAND infernix_mistral5_prefill_real_test)
  set_tests_properties(infernix_mistral5_prefill_${mode}_real_test PROPERTIES ENVIRONMENT "${mistral5_prefill_${mode}}"
    LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 600)
endforeach()

if(TARGET infernix-serve)
  add_test(NAME infernix_mistral5_serve_real_test
    COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/serve_real.py" $<TARGET_FILE:infernix-serve>)
  set_tests_properties(infernix_mistral5_serve_real_test PROPERTIES
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 245 LABELS "gpu;real")
endif()
