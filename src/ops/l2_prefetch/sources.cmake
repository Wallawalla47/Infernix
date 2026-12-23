# Weights a later kernel reads, asked for in L2 while memory is idle.
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/l2_prefetch.cu")
