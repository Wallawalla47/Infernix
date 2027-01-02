infernix_add_test(infernix_media_decode_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_media_decode.cpp"
  LIBRARIES infernix_media_decode)

# PDF render sizing, the page-text policy (RX-567, RX-586).
infernix_add_test(infernix_media_pdf_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_media_pdf.cpp"
  LIBRARIES infernix_media_pdf)

# One request to the system while something runs, withdrawn a while after it (and, on Windows, what the system then reports).
infernix_add_test(infernix_keep_awake_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_keep_awake.cpp"
  LIBRARIES infernix_keep_awake $<$<PLATFORM_ID:Windows>:powrprof>)

infernix_add_test(infernix_prompt_input_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_prompt_input.cpp"
  LIBRARIES infernix_product_prompt_input)

# Data URIs, media-root paths and a loopback HTTP server through media acquisition.
infernix_add_test(infernix_media_acquire_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_media_acquire.cpp"
  LIBRARIES infernix_media_acquire infernix_serve)

infernix_add_test(infernix_pretty_logging_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_pretty_logging.cpp"
  LIBRARIES infernix_product_logging infernix_media_decode infernix_core)

# The abort path: the --log-file already holds the CUDA_CHECK record when the process dies.
if(TARGET infernix_pretty_logging_test)
  add_test(NAME infernix_cuda_failure_log_test
    COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/../test_cuda_failure_log.py"
            $<TARGET_FILE:infernix_pretty_logging_test>)
  set_tests_properties(infernix_cuda_failure_log_test PROPERTIES TIMEOUT 60 LABELS "cpu;logging")
endif()

# Stable per-statistic console colouring (product/log_colour): family classification of the
# operational line prefixes and clause-aware colouring of the pretty stats format.
infernix_add_test(infernix_log_colour_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_log_colour.cpp")

infernix_add_test(infernix_perplexity_evaluation_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_perplexity_evaluation.cpp"
          ${PROJECT_SOURCE_DIR}/apps/perplexity/evaluation.cpp
  LIBRARIES infernix_core)

target_include_directories(infernix_perplexity_evaluation_test PRIVATE
  ${PROJECT_SOURCE_DIR}/apps/perplexity)

# The quality tools' outputs against their inputs (RX-72): a refused output leaves the reference it named intact.
infernix_add_test(infernix_quality_outputs_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_quality_outputs.cpp"
          ${PROJECT_SOURCE_DIR}/apps/perplexity/distribution.cpp
          ${PROJECT_SOURCE_DIR}/apps/perplexity/output_paths.cpp
          ${PROJECT_SOURCE_DIR}/apps/perplexity/corpus.cpp
  LIBRARIES infernix_engine infernix_artifact infernix_core infernix::json)

target_include_directories(infernix_quality_outputs_test PRIVATE
  ${PROJECT_SOURCE_DIR}/apps/perplexity)

infernix_add_test(infernix_llama_kld_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_llama_kld.cpp"
          ${PROJECT_SOURCE_DIR}/apps/certify/llama_kld.cpp
  LIBRARIES infernix_core infernix::json)

target_include_directories(infernix_llama_kld_test PRIVATE
  ${PROJECT_SOURCE_DIR}/apps/certify)

infernix_add_test(infernix_cli_options_test CPU NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_cli_options.cpp" ${PROJECT_SOURCE_DIR}/apps/cli/options.cpp
  LIBRARIES infernix_runtime_support infernix_product_config infernix_product_logging)

target_include_directories(infernix_cli_options_test PRIVATE ${PROJECT_SOURCE_DIR}/apps/cli)

infernix_add_test(infernix_cli_answer_sink_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_cli_answer_sink.cpp"
  LIBRARIES infernix_core)

target_include_directories(infernix_cli_answer_sink_test PRIVATE ${PROJECT_SOURCE_DIR}/apps/cli)

infernix_add_test(infernix_cli_strict_tool_numbers_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_cli_strict_tool_numbers.cpp"
  LIBRARIES infernix_grammar infernix::json)
target_include_directories(infernix_cli_strict_tool_numbers_test PRIVATE ${PROJECT_SOURCE_DIR}/apps/cli)

infernix_add_test(infernix_openai_schema_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_openai_schema.cpp"
  LIBRARIES infernix_serve)

infernix_add_test(infernix_openai_responses_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_openai_responses.cpp"
  LIBRARIES infernix_serve)

infernix_add_test(infernix_openai_responses_store_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_openai_responses_store.cpp"
  LIBRARIES infernix_serve)

infernix_add_test(infernix_decide_schema_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_decide_schema.cpp"
  LIBRARIES infernix_serve)

infernix_add_test(infernix_score_schema_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_score_schema.cpp"
  LIBRARIES infernix_serve)

infernix_add_test(infernix_score_queue_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_score_queue.cpp"
  LIBRARIES infernix_serve)

infernix_add_test(infernix_anthropic_schema_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_anthropic_schema.cpp"
  LIBRARIES infernix_serve)

# Citations and PDF documents: chunking, the cite-tag parser at every split, rendering, history identity, the
# response blocks, and PDFs through PDFium (skipped in a build without it).
infernix_add_test(infernix_citations_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_citations.cpp"
  LIBRARIES infernix_serve infernix_media_pdf infernix_media_decode)

infernix_add_test(infernix_tool_search_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_tool_search.cpp"
  LIBRARIES infernix_serve)

infernix_add_test(infernix_serve_options_test CPU NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_serve_options.cpp"
  LIBRARIES infernix_serve)

# The cross-turn tool-loop guard (--tool-loop-guard): loop counting, back-off and the guarded request (CPU only).
infernix_add_test(infernix_tool_loop_guard_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_tool_loop_guard.cpp"
  LIBRARIES infernix_serve)

# The resume gates' mean error (tests/models/resume_cold_probe.h): a value that is not finite is an error (CPU only).
infernix_add_test(infernix_resume_cold_probe_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../models/test_resume_cold_probe.cpp"
  LIBRARIES infernix_engine)

# Inkling 2's launch options: refused by flag, never ignored; the callers' configurations start (CPU only).
infernix_add_test(infernix_inkling2_options_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_inkling2_options.cpp"
  LIBRARIES infernix_serve infernix_engine infernix_core)

# Inkling 2's binding capacity judgement: a resume that fits the pool alone stays eligible (CPU only).
infernix_add_test(infernix_inkling2_binding_capacity_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_inkling2_binding_capacity.cpp"
  LIBRARIES infernix_engine infernix_core)

# Every launch option's accept / refuse outcome on every model kind, against its golden (CU-04).
infernix_add_test(infernix_option_matrix_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_option_matrix.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES infernix_serve infernix_engine infernix_core)

# A Windows executable built with infernix_utf8_manifest gets its narrow arguments as UTF-8 (RX-740).
if(WIN32)
  infernix_add_test(infernix_utf8_argv_test CPU
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_utf8_argv.cpp")
  infernix_utf8_manifest(infernix_utf8_argv_test)
endif()

infernix_add_test(infernix_request_log_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_request_log.cpp"
  LIBRARIES infernix_serve infernix_product_logging)

infernix_add_test(infernix_metrics_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_metrics.cpp"
  LIBRARIES infernix_serve)
infernix_add_test(infernix_metrics_contract_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_metrics_contract.cpp"
  LIBRARIES infernix_serve)

# infernix-serve --plan's JSON (docs/serving.md, "Sizing a start without loading").
infernix_add_test(infernix_plan_report_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_plan_report.cpp"
  LIBRARIES infernix_serve)
infernix_add_test(infernix_output_overlap_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_output_overlap.cpp"
  LIBRARIES infernix_serve)
infernix_add_test(infernix_prefix_miss_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_prefix_miss.cpp"
  LIBRARIES infernix_serve)
infernix_add_test(infernix_reasoning_store_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_reasoning_store.cpp"
  LIBRARIES infernix_serve)
infernix_add_test(infernix_console_stats_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_console_stats.cpp"
  LIBRARIES infernix_serve infernix_product_logging)

infernix_add_test(infernix_launcher_test CPU NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_launcher.cpp"
  LIBRARIES infernix_launcher infernix_option_table)
# The launcher's persistence, logging, telemetry and argument defects of the 2026-12-16 fix pass.
infernix_add_test(infernix_launcher_a_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_launcher_a.cpp"
  LIBRARIES infernix_launcher infernix_option_table)

# The launcher's script import, downloads, updates, scan caches, aliases, advice and Dynamic LoRA setup defects of the
# 2026-12-16 fix pass (launcher-b).
infernix_add_test(infernix_launcher_b_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_launcher_b.cpp"
  LIBRARIES infernix_launcher infernix_option_table)

# A whole launcher in the test's process, driven through its HTTP routes (no infernix-serve runs).
infernix_add_test(infernix_launcher_service_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_launcher_service.cpp"
  LIBRARIES infernix_launcher)

# The launcher's Configure form has a control for every infernix-serve option (it reads the
# server's option table and the form's option list; nothing is built or run).
add_test(NAME infernix_launcher_option_coverage_test
  COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/../test_launcher_option_coverage.py")
set_tests_properties(infernix_launcher_option_coverage_test PROPERTIES TIMEOUT 60 LABELS "cpu;launcher")

# infernix-certify capture refuses arguments that score no position before anything loads (no model needed).
if(TARGET infernix-certify)
  add_test(NAME infernix_certify_capture_args_test
    COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/../test_certify_capture_args.py"
            $<TARGET_FILE:infernix-certify>)
  set_tests_properties(infernix_certify_capture_args_test PROPERTIES TIMEOUT 120 LABELS cpu)
  # verify refuses mixed reference parts, an incomplete noisy reference and windows outside the set before loading.
  add_test(NAME infernix_certify_reference_args_test
    COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/../test_certify_reference_args.py"
            $<TARGET_FILE:infernix-certify>)
  set_tests_properties(infernix_certify_reference_args_test PROPERTIES TIMEOUT 120 LABELS cpu)
  # The corpus's documents are not outputs, window selections are checked by every command, decode starts cannot wrap.
  add_test(NAME infernix_certify_corpus_args_test
    COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/../test_certify_corpus_args.py"
            $<TARGET_FILE:infernix-certify>)
  set_tests_properties(infernix_certify_corpus_args_test PROPERTIES TIMEOUT 120 LABELS cpu)
endif()

# A stand-in infernix-serve for the launcher's watchdog and web UI checks (docs/launcher.md).
add_executable(infernix_launcher_fake_serve "${CMAKE_CURRENT_LIST_DIR}/../launcher_fake_serve.cpp")
target_link_libraries(infernix_launcher_fake_serve PRIVATE infernix_option_table infernix::json infernix::httplib
                      Threads::Threads)
if(WIN32)
  target_compile_definitions(infernix_launcher_fake_serve PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
  target_link_libraries(infernix_launcher_fake_serve PRIVATE ws2_32)
endif()
# The service test loads the stand-in for its watchdog check.
add_dependencies(infernix_launcher_service_test infernix_launcher_fake_serve)

infernix_add_test(infernix_stop_control_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_stop_control.cpp"
  LIBRARIES infernix_serve)
# A stop before the server listens, by SIGTERM and SIGINT, also as process 1 of a PID namespace (a container's server).
# Linux only, no GPU: the start is held at its log file.
if(TARGET infernix-serve AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_test(NAME infernix_serve_stop_while_loading_test
    COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/../test_serve_stop_while_loading.py"
            $<TARGET_FILE:infernix-serve>)
  set_tests_properties(infernix_serve_stop_while_loading_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180 LABELS cpu)
endif()
# --plan FILE when the command line or the artifact is refused: FILE holds the error (no model, no GPU).
if(TARGET infernix-serve)
  add_test(NAME infernix_serve_plan_refused_test
    COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/../test_serve_plan_refused.py"
            $<TARGET_FILE:infernix-serve>)
  set_tests_properties(infernix_serve_plan_refused_test PROPERTIES TIMEOUT 120 LABELS cpu)
endif()
# The whole server stopped (Ctrl+Break, SIGTERM) while a client streams: the stream ends with an error event,
# the prefix cache file is saved and the process exits 0 (INFERNIX_TEST_ARTIFACT: any Qwen3.5 artifact).
if(TARGET infernix-serve)
  add_test(NAME infernix_serve_shutdown_real_test
    COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/../test_serve_shutdown_real.py"
            $<TARGET_FILE:infernix-serve>)
  set_property(TEST infernix_serve_shutdown_real_test APPEND PROPERTY LABELS gpu)
  set_tests_properties(infernix_serve_shutdown_real_test PROPERTIES
    SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 900 LABELS "gpu;real")
endif()

infernix_add_test(infernix_http_error_handler_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_error_handler.cpp"
  LIBRARIES infernix_serve)

infernix_add_test(infernix_http_routes_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_routes.cpp"
  LIBRARIES infernix_serve infernix_product_logging)

# --restore-reasoning over loopback HTTP through the Chat Completions route: replies' reasoning is
# remembered (aggregate and streamed), echoed answers and tool calls reach the backend with it only
# under the option, and /metrics counts them either way.
infernix_add_test(infernix_http_reasoning_restore_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_reasoning_restore.cpp"
  LIBRARIES infernix_serve infernix_product_logging)

# Serve's reporting over loopback HTTP: a throwing completion log sink, a failure's duration, the live state and the
# idle live rates (CPU only).
infernix_add_test(infernix_http_server_reporting_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_server_reporting.cpp"
  LIBRARIES infernix_serve infernix_product_logging)

# HttpServer::listen()'s result for a stop before listen entered, a stop while serving and a socket that never listened
# (RX-357).
infernix_add_test(infernix_http_server_stop_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_server_stop.cpp"
  LIBRARIES infernix_serve infernix_product_logging)

# A --causal-scoring server's routes over loopback HTTP: generation refused (generation_not_enabled), /v1/score
# answered; a generation server refusing /v1/score (scoring_not_enabled).
infernix_add_test(infernix_http_scoring_routes_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_scoring_routes.cpp"
  LIBRARIES infernix_serve infernix_product_logging)

# Streaming requests refused before their stream starts (queue answers, a context overflow), over
# loopback HTTP against a refusing generation backend.
infernix_add_test(infernix_http_stream_refusals_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_stream_refusals.cpp"
  LIBRARIES infernix_serve infernix_product_logging)

# How the streaming routes end a stream that fails or is cut (an API error, an exception, a refused event, terminal
# output contradicting the stream, a cancelled generation), over loopback HTTP against a scripted backend.
infernix_add_test(infernix_http_stream_failures_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_stream_failures.cpp"
  LIBRARIES infernix_serve infernix_product_logging)

# cpp-httplib's worker pool under injected allocation failures (RX-1014): refused or retained jobs, no termination.
infernix_add_test(infernix_http_thread_pool_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_thread_pool.cpp"
  LIBRARIES infernix_serve)

# The server-side tool loops (Anthropic tool search, Responses hosted tool_search) over loopback HTTP against a
# scripted backend: every way a loop ends, and one streamed answer per API.
infernix_add_test(infernix_http_server_tool_rounds_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_server_tool_rounds.cpp"
  LIBRARIES infernix_serve infernix_product_logging)

# --claude-code-usage-compat on a streamed Messages answer, over loopback HTTP through the real route:
# the option reaches the streaming encoder, and only message_start's input_tokens differs from the
# same server with the flag off.
infernix_add_test(infernix_http_anthropic_usage_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_anthropic_usage_compat.cpp"
  LIBRARIES infernix_serve infernix_product_logging)

# A streamed reply whose only token is an incomplete UTF-8 character, over loopback HTTP on every
# streaming API: its U+FFFD (or no text) and the output limit's terminal events, and the stream ends.
infernix_add_test(infernix_http_stream_lone_token_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_stream_lone_token.cpp"
  LIBRARIES infernix_serve infernix_product_logging)

# IC-D272: a unit of the Engine that never returns is reported, and given up only while the GPU rests.
infernix_add_test(infernix_unit_watch_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_unit_watch.cpp"
  LIBRARIES infernix_serve)

# YH-01: a client that stops reading a stream for 7 s (past cpp-httplib's 5 s default write timeout)
# keeps it: every delta, the finish and [DONE] arrive once it reads again (one 7 s pause).
infernix_add_test(infernix_http_stream_stall_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_stream_stall.cpp"
  LIBRARIES infernix_serve infernix_product_logging)
set_tests_properties(infernix_http_stream_stall_test PROPERTIES TIMEOUT 60)

# Audit 2026-11-17 SV-07: non-streamed answers of a cancelled generation over loopback HTTP: Anthropic 499
# request_cancelled, a cancelled Response answered but not stored, Chat's cut answer.
infernix_add_test(infernix_http_cancelled_answer_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_cancelled_answer.cpp"
  LIBRARIES infernix_serve infernix_product_logging)

infernix_add_test(infernix_http_transport_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_http_transport.cpp"
  LIBRARIES infernix_serve)

infernix_add_test(infernix_muse_product_limits_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_muse_product_limits.cpp")

infernix_add_test(infernix_muse_product_parsers_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_muse_product_parsers.cpp"
          "${PROJECT_SOURCE_DIR}/apps/cli/options.cpp"
          "${PROJECT_SOURCE_DIR}/bench/inference/infernix_bench_support.cpp"
  LIBRARIES infernix_serve infernix_runtime_support infernix_product_config infernix_product_logging infernix::json)
target_include_directories(infernix_muse_product_parsers_test PRIVATE
  "${PROJECT_SOURCE_DIR}/apps/cli"
  "${PROJECT_SOURCE_DIR}/bench/inference"
  "${PROJECT_SOURCE_DIR}/bench/common")
