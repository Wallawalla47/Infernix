# The Inkling 2 tokenizer against Hugging Face `tokenizers` ids on the real tokenizer.json: skips without
# INFERNIX_TEST_INKLING_TOKENIZER_DIR (generate_tokenizer_golden.py writes the directory from a checkpoint or artifact).
infernix_add_test(infernix_inkling2_tokenizer_golden_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tokenizer_golden_real.cpp"
  LIBRARIES infernix_text infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_inkling2_tokenizer_golden_real_test PROPERTIES SKIP_RETURN_CODE 77)

# The output session against the response_template's reference parser (transformers) on the real tokenizer (CPU only):
# skips without INFERNIX_TEST_INKLING_TOKENIZER_DIR.
infernix_add_test(infernix_inkling2_output_session_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_output_session_real.cpp"
  LIBRARIES infernix_model_runtime infernix_text infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_inkling2_output_session_real_test PROPERTIES SKIP_RETURN_CODE 77)

# The output session's stop strings across adjacent answer blocks, the thinking cap's licensed width and the finish
# reason when the thinking close does not fit, on a synthetic tokenizer (CPU only, no artifact).
infernix_add_test(infernix_inkling2_output_session_stops_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_output_session_stops.cpp"
  LIBRARIES infernix_model_runtime infernix_text infernix::json)

# The prompt's ids (template + literal spans) against Hugging Face's, and client text that spells markers (CPU only):
# skips without INFERNIX_TEST_INKLING_TOKENIZER_DIR.
infernix_add_test(infernix_inkling2_prompt_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prompt_real.cpp"
  LIBRARIES infernix_jinja infernix_text infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_inkling2_prompt_real_test PROPERTIES SKIP_RETURN_CODE 77)

# The frontend: requests against Hugging Face's ids, the echo of generated turns, refusals (CPU only): skips without
# INFERNIX_TEST_INKLING_TOKENIZER_DIR.
infernix_add_test(infernix_inkling2_frontend_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend_real.cpp"
  LIBRARIES infernix_model_runtime infernix_text infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_inkling2_frontend_real_test PROPERTIES SKIP_RETURN_CODE 77)

# The image geometry probe's checkpoint through the JPEG scanline and PNG chunk walks (CPU only).
infernix_add_test(infernix_inkling2_image_geometry_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_geometry.cpp"
  LIBRARIES infernix_model_runtime infernix_media_decode)

# The constrained route (content constraints, tool policies, both) through the frontend and the output session: seeded
# walks over the masks end in the declared language, refusals, and the masks' cost (CPU only); skips without
# INFERNIX_TEST_INKLING_TOKENIZER_DIR.
infernix_add_test(infernix_inkling2_constraints_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_constraints_real.cpp"
  LIBRARIES infernix_model_runtime infernix_text infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_inkling2_constraints_real_test PROPERTIES SKIP_RETURN_CODE 77)

# POST /v1/decide's recipe on the real tokenizer: labels, every generated primitive's schedule, and a prompt that opens
# the answer (CPU only); skips without INFERNIX_TEST_INKLING_TOKENIZER_DIR.
infernix_add_test(infernix_inkling2_decide_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_decide_real.cpp"
  LIBRARIES infernix_serve infernix_model_runtime infernix_text infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_inkling2_decide_real_test PROPERTIES SKIP_RETURN_CODE 77)

# Constrained decoding through the public Engine on a real artifact: graphs, DSpark and C = 4 beside unconstrained
# requests give the eager reference's tokens, in each request's language; skips without INFERNIX_INKLING2_ARTIFACT.
infernix_add_test(infernix_inkling2_constrained_engine_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_constrained_engine_real.cpp"
  LIBRARIES infernix_engine infernix::json)
set_tests_properties(infernix_inkling2_constrained_engine_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
  LABELS "gpu;real" TIMEOUT 1800)

# Through the public Engine (the Program's first slice), against an eager one-request Engine: the golden greedy
# continuation, graphs, request invariance at C = 2, 4 and 8, prefill chunk width, and a scoring Engine's logits against
# the forward test's prompt route (INFERNIX_INKLING2_PROMPT_LOGITS_GUARD, written by the forward test's
# INFERNIX_INKLING2_PROMPT_LOGITS_OUT; that check alone is skipped without it). Skips without INFERNIX_INKLING2_ARTIFACT and
# INFERNIX_INKLING2_REFERENCE.
infernix_add_test(infernix_inkling2_engine_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_real.cpp"
  LIBRARIES infernix_engine infernix::json)
set_tests_properties(infernix_inkling2_engine_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
  LABELS "gpu;real" TIMEOUT 1800)

# N-gram copies (--ngram-draft-tokens) through the public Engine: copy workloads (greedy raw and parsed, sampled, a
# constrained row) give plain decoding's tokens with copies alone, beside DSpark and beside the DFlash2 companion
# (INFERNIX_INKLING2_DFLASH2), forced wide copies (rejected ones among them) under every KV storage, and at C = 2; then
# n-gram and DFlash2 trees (--ngram-tree-nodes, --draft-tree-nodes) give the same tokens, side paths winning, under the
# storages trees take, at C = 2 and on the reproducible route; skips without INFERNIX_INKLING2_ARTIFACT.
infernix_add_test(infernix_inkling2_ngram_copies_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_copies_real.cpp"
  LIBRARIES infernix_engine infernix::json)
set_tests_properties(infernix_inkling2_ngram_copies_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
  LABELS "gpu;real" TIMEOUT 5400)

# The DFlash2 companion drafter (--spec dflash2 --draft-model): its drafts and confidences against an FP64 oracle of the
# drafter's mathematics (real context features of two repository documents, the text head and the --lm-head-draft
# shortlist; BF16, Q8 and NVFP4 projections decoded on the host), then through the Engine
# speculative tokens equal plain decoding's at C = 1, 2, 4 and 8 (greedy and sampled, graphs and eager, a prefix-cache
# resume). Skips without INFERNIX_INKLING2_ARTIFACT and INFERNIX_INKLING2_DFLASH2.
infernix_add_test(infernix_inkling2_dflash2_real_test GPU NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash2_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix_model_loading infernix_ops infernix_core)
set_tests_properties(infernix_inkling2_dflash2_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
  LABELS "gpu;real" TIMEOUT 1800)

# The prefix cache on a real artifact: a resumed request's output equals a cold run's bit for bit (every KV format,
# chunks of 100, a decoded prefix, DSpark, a Host-tier restore); skips without INFERNIX_INKLING2_ARTIFACT.
infernix_add_test(infernix_inkling2_prefix_cache_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefix_cache_real.cpp"
  LIBRARIES infernix_engine infernix_media_decode)
set_tests_properties(infernix_inkling2_prefix_cache_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
  LABELS "gpu;real" TIMEOUT 1800)

# The shared KV pool on a real artifact: requests that outgrow a one-context pool pause and resume, and each gives its
# tokens alone (plain, DSpark, INT8 KV, sampled at C = 3, a presence penalty, no prefix cache, two long prompts, n-gram
# trees with forced side wins), a thinking control longer than one call takes, and the
# owner's 240,000-token four-lane launcher configuration starts; skips without INFERNIX_INKLING2_ARTIFACT.
infernix_add_test(infernix_inkling2_preemption_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_preemption_real.cpp"
  LIBRARIES infernix_engine)
set_tests_properties(infernix_inkling2_preemption_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
  LABELS "gpu;real" TIMEOUT 3600)

# Recovery from a unit whose workspace overflowed (GitHub #115; tests/memory_exhausted_recovery.h): an injected
# ArenaExhausted (a request makes one workspace allocation here) fails the request in flight with the internal error,
# the Engine keeps serving with an intact prefix cache, a queued request completes, and nine failures in a row leave
# it serving; skips without INFERNIX_INKLING2_ARTIFACT.
infernix_add_test(infernix_inkling2_workspace_overflow_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_workspace_overflow_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_inkling2_workspace_overflow_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
  LABELS "gpu;real" TIMEOUT 1800)

# Withdrawal after non-finite logits on a real artifact (hybrid-prefix-cache-spec §7.8): alone, beside a lane that
# prefills the same prompt (it publishes at its prefill's end, so nothing is pinned), and with --prefix-cache-file; skips without INFERNIX_INKLING2_ARTIFACT.
infernix_add_test(infernix_inkling2_withdraw_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_withdraw_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_inkling2_withdraw_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
  LABELS "gpu;real" TIMEOUT 1800)

# The --lossless route on a real artifact: the cache form's logits equal the window form's byte for byte over mixed
# call widths, and generation's greedy tokens, prompt readouts and sampled tokens are a function of the request alone;
# skips without INFERNIX_INKLING2_ARTIFACT.
infernix_add_test(infernix_inkling2_lossless_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lossless_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_inkling2_lossless_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
  LABELS "gpu;real" TIMEOUT 3600)

# The forward on a real artifact against the CPU reference's per-visit dump (teacher-forced stages, free-running
# argmax, decode = verify): skips without INFERNIX_INKLING2_ARTIFACT and INFERNIX_INKLING2_REFERENCE.
infernix_add_test(infernix_inkling2_forward_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_forward_real.cpp" "${CMAKE_CURRENT_LIST_DIR}/graph_skeleton.cu"
  LIBRARIES infernix_model_runtime infernix::json)
set_tests_properties(infernix_inkling2_forward_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
  LABELS "gpu;real" TIMEOUT 1800)

# The vision path against tests/fixtures/inkling2/vision_golden.json: the image processor's pixel words exactly (CPU),
# and with INFERNIX_INKLING2_VISION_ARTIFACT the tower's rows within the reference criterion, the same bits re-encoded.
infernix_add_test(infernix_inkling2_vision_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_real.cpp"
  LIBRARIES infernix_model_runtime infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_inkling2_vision_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
  LABELS "gpu;real" TIMEOUT 600)

# Images through the public Engine on the vision artifact: the answer to a plain picture, request invariance with
# images (C = 3, chunk widths, graphs), DSpark equal to plain decoding, refusal without --vision. Skips without
# INFERNIX_INKLING2_VISION_ARTIFACT.
infernix_add_test(infernix_inkling2_engine_vision_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_vision_real.cpp"
  LIBRARIES infernix_engine infernix_media_decode infernix::json)
set_tests_properties(infernix_inkling2_engine_vision_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
  LABELS "gpu;real" TIMEOUT 1800)

# The official chat template through Infernix's Jinja engine against transformers' rendering (CPU only).
infernix_add_test(infernix_inkling2_chat_template_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_chat_template.cpp"
  LIBRARIES infernix_jinja infernix::json
  NEEDS_SOURCE_DIR)

# --spec dspark: the drafter's configuration against the geometry its kernels are built for (host only).
infernix_add_test(infernix_inkling2_dspark_config_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dspark_config.cpp"
  LIBRARIES infernix_model_loading)

# Automatic DFlash2 companion discovery counts only loadable companions; DSpark visits are integers (host only).
infernix_add_test(infernix_inkling2_companion_discovery_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_companion_discovery.cpp"
  LIBRARIES infernix_model_loading infernix::json)

# --lora: a PEFT adapter's modules bound to the text configuration, and every refusal (host only).
infernix_add_test(infernix_inkling2_lora_binding_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lora_binding.cpp"
  LIBRARIES infernix_model_loading infernix::json)

# --ablate: each of the forward's 48 visits takes its layer's alpha on its own pass (host only).
infernix_add_test(infernix_inkling2_ablate_visits_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ablate_visits.cpp"
  LIBRARIES infernix_model_runtime infernix::json)

# --lora and --ablate through the scoring Engine on a real artifact (generated adapter and sidecar): a zero adapter's and
# a tiny cut's logits bit for bit the plain model's on every route, the adapted route chunk-invariant, the hidden states'
# capture; skips without INFERNIX_INKLING2_ARTIFACT.
infernix_add_test(infernix_inkling2_adapters_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_adapters_real.cpp"
  LIBRARIES infernix_engine infernix::json)
set_tests_properties(infernix_inkling2_adapters_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
  LABELS "gpu;real" TIMEOUT 3600)

# The loader's plan on a real artifact (CPU only): skips without INFERNIX_INKLING2_ARTIFACT.
infernix_add_test(infernix_inkling2_load_plan_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_load_plan_real.cpp"
  LIBRARIES infernix_model_loading)
set_tests_properties(infernix_inkling2_load_plan_real_test PROPERTIES SKIP_RETURN_CODE 77)

# The turn grammar validates a supplied JSON answer schema under every tool policy, a required (or named) one included
# (RX-424), on a synthetic vocabulary (CPU only, no artifact).
infernix_add_test(infernix_inkling2_constraints_schema_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_constraints_schema.cpp"
  LIBRARIES infernix_model_runtime infernix_text infernix::json)

# DSpark's full-layer launch-width buckets (host only; the default, no switch)
# against the kernels' own split loop.
infernix_add_test(infernix_inkling2_draft_buckets_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_draft_buckets.cpp"
  LIBRARIES infernix_model_loading)
