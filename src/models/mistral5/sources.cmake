# Mistral 5 Nano (MistralLarge5ForCausalLM, model family mistral_large5; docs/maintainer/mistral5_nano-design.md).
# Config interpretation joins infernix_model_loading.
target_sources(infernix_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
)
# Frontend: the v15 chat encoding (a native port of mistral-common's) and the Python JSON it renders tool calls with.
target_sources(infernix_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/frontend/chat_encoding.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/python_json.cpp"
)
