# Windows kept awake while requests or downloads run: for infernix-serve and the launcher, with nothing of the Engine.
add_library(infernix_keep_awake STATIC
  keep_awake.cpp
)
infernix_internal_includes(infernix_keep_awake)
target_link_libraries(infernix_keep_awake PUBLIC Threads::Threads)

add_library(infernix_serve STATIC
  http_transport.cpp
  request_validation.cpp
  openai_chat_request.cpp
  openai_chat_response.cpp
  openai_chat_http.cpp
  decide.cpp
  decide_http.cpp
  score.cpp
  score_http.cpp
  openai_common.cpp
  openai_responses_request.cpp
  openai_responses_state.cpp
  openai_responses_response.cpp
  anthropic_messages_request.cpp
  anthropic_messages_response.cpp
  anthropic_messages_http.cpp
  anthropic_tool_search.cpp
  citations.cpp
  documents.cpp
  tool_search.cpp
  server_tools.cpp
  openai_responses_store.cpp
  translate.cpp
  tool_loop_guard.cpp
  generation_service.cpp
  prefix_miss.cpp
  reasoning_store.cpp
  request_events.cpp
  console_stats.cpp
  operational_log.cpp
  request_log.cpp
  metrics.cpp
  metrics_json.cpp
  plan_report.cpp
  http_server.cpp
  openai_responses_http.cpp
  serve_options.cpp
  stop_control.cpp
)
infernix_internal_includes(infernix_serve)
target_link_libraries(infernix_serve
  PUBLIC infernix_engine Threads::Threads infernix::json infernix::httplib
  PRIVATE infernix_product_config infernix_media_acquire infernix_media_decode infernix_media_pdf infernix_core
          infernix_product_logging infernix_keep_awake infernix_grammar infernix_text infernix_cuda_runtime)
