# Mistral 5 Nano (MistralLarge5ForCausalLM, model family mistral_large5; docs/maintainer/mistral5_nano-design.md).
# Config interpretation joins infernix_model_loading.
target_sources(infernix_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/projection.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/gdp.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/ffn.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/wide.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/latent.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/trunk.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/lora.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/mtp.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/dflash2.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/sparse_mqa.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load/vision.cpp"
)
# Frontend: the v15 chat encoding (a native port of mistral-common's), the Python JSON it renders tool calls with, and
# the reply parser (channels and calls of a generated turn) and the output session around it.
target_sources(infernix_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/execution/gdp.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/lora.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/ffn.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/block.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/latent.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/trunk.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/mtp.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/dflash2.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/vision.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/state.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/score.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/generation.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/graphs.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/experts.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/cpu_assist.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/expert_tier.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/chain.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/lanes.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/prefix.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/prefill_group.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/trees.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/sparse_mqa.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/chat_encoding.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/chat_template.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/constraints.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/frontend.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/image.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/output_session.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/python_json.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/reply_parser.cpp"
)
# The image encoder reproduces OpenCV's float arithmetic bit for bit: no fused multiply-adds (MSVC's /fp:precise
# makes none).
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/frontend/image.cpp" PROPERTIES COMPILE_OPTIONS
                              "-ffp-contract=off")
endif()
