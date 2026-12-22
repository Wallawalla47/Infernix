target_sources(infernix_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/append/kv_cache_append.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/append/launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/append/nvfp4_launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/append/bf16p_launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/append/k8v4_launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/append/vq2_launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/append/window_launch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/window_rows.cu"
)
