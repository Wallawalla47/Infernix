target_sources(infernix_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/dspine2_kernels.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dspine2_linear.cu"
  "${CMAKE_CURRENT_LIST_DIR}/dspine2_readers.cu"
)
