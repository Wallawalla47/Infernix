# Vocabulary heads for draws from a column's best rows: a 5-bit copy bounds every row, the rows that could matter are computed exactly.
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/certified_head.cu")
