# QSA pooled-key indexer, block selection and block-sparse attention
# (docs/maintainer/qwen3_8-flash-next-design.md §8.10, §19.3.6 item 2), and the fused prepare.
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/qsa.cu" "${CMAKE_CURRENT_LIST_DIR}/qsa_select.cu"
                   "${CMAKE_CURRENT_LIST_DIR}/qsa_index_fp8.cu"
                   "${CMAKE_CURRENT_LIST_DIR}/qsa_index_select_fp8.cu"
                   "${CMAKE_CURRENT_LIST_DIR}/qsa_mqa_fp8_cache.cu"
                   "${CMAKE_CURRENT_LIST_DIR}/qsa_prompt.cu"
                   "${CMAKE_CURRENT_LIST_DIR}/qsa_prompt_column8.cu"
                   "${CMAKE_CURRENT_LIST_DIR}/qsa_prepare.cu")
# Relocatable: whole-program ptxas made the shared-key prompt kernel 2-10 % slower (2026-12-13).
target_sources(infernix_ops_relocatable PRIVATE "${CMAKE_CURRENT_LIST_DIR}/qsa_prompt_shared.cu")
