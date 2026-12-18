# Mistral 5 Nano (MistralLarge5ForCausalLM, model family mistral_large5; docs/maintainer/mistral5_nano-design.md).
# Config interpretation joins infernix_model_loading.
target_sources(infernix_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
)
# Frontend: the v15 chat encoding (a native port of mistral-common's), the Python JSON it renders tool calls with, and
# the reply parser (channels and calls of a generated turn) and the output session around it.
target_sources(infernix_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/frontend/chat_encoding.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/constraints.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/frontend.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/output_session.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/python_json.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/reply_parser.cpp"
)
