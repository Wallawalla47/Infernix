target_sources(infernix_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/gated_delta_net/gated_delta_net.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/gated_delta_net/replay.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/gated_delta_net/recurrent.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gated_delta_net/product.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gated_delta_net/chunked/prepare.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kimi_delta_attention/kimi_delta_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/kimi_delta_attention/recurrent.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kimi_delta_attention/chunked/prepare.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kimi_delta_attention/chunked/recurrence.cu"
)
# Relocatable: whole-program ptxas selects IMAD for the GDN recurrence's address arithmetic, 1-6 % slower (2026-12-13).
target_sources(infernix_ops_relocatable PRIVATE "${CMAKE_CURRENT_LIST_DIR}/gated_delta_net/chunked/recurrence.cu"
  "${CMAKE_CURRENT_LIST_DIR}/gated_delta_net/chunked/product.cu")
