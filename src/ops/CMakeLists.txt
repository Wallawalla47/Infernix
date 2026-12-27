# Compile policy is owned here; each semantic family explicitly contributes sources.
add_library(infernix_ops STATIC)
infernix_internal_includes(infernix_ops)
infernix_cuda_archive(infernix_ops)
target_link_libraries(infernix_ops PUBLIC infernix_core)
# Units listed by their families under infernix_ops_relocatable: same options, relocatable device code.
add_library(infernix_ops_relocatable STATIC)
infernix_internal_includes(infernix_ops_relocatable)
infernix_cuda_relocatable_archive(infernix_ops_relocatable)
target_link_libraries(infernix_ops_relocatable PUBLIC infernix_core)
target_link_libraries(infernix_ops PUBLIC infernix_ops_relocatable)
# Its units call back into infernix_ops (the GDN chunk's prepare, QSA's column kernel): an interface edge only, so a
# consumer's link line repeats infernix_ops after it (GNU ld resolves an archive's symbols in order) and the archive's
# own device link gains no dependency.
target_link_libraries(infernix_ops_relocatable INTERFACE infernix_ops)
# The kernel images' RAM estimate follows the build's image size (launcher/kernel_images.cu): one source's definition,
# so switching the option recompiles every CUDA source for the flag itself and nothing else for this.
if(INFERNIX_CUDA_LINEINFO)
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/launcher/kernel_images.cu"
    PROPERTIES COMPILE_DEFINITIONS INFERNIX_CUDA_LINEINFO=1)
endif()

# Warp-specialized SM120 kernels use setmaxnreg to transfer registers from producer to consumer warpgroups:
# the NVFP4 8-bit rings and causal attention, the f16-accumulate split-register launches and the q8-dual-int8
# GEMM. Relocatable device code makes ptxas discard that contract, so those kernels' sources assert
# !__CUDACC_RDC__; the CUDA archives are built without it (cmake/InfernixTargets.cmake).

include(basic_sources.cmake)
include("${CMAKE_CURRENT_LIST_DIR}/attn_input_proj/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/candidate_selector/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/certified_head/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/clamped_relu2/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/context_kv_materialize/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/direction_cut/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/dspine/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/dspine2/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/dynamic_grouped_conv/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/expert_lora/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/gdn_gating_proj/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/gdn_input_proj/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/ggml/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/hyper_connection/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/kv_cache/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/l2_prefetch/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_add/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_attention/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_pair/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_swiglu/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_topk/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/offloaded_sparse_moe/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/ple/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/lora/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/lossless/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/w4a4_sparse_moe/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/inkling2/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/projection_fp32/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/qsa/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/resident_moe/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/rows/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/vision_patches/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/rmsnorm_rope/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/screened_head/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/softmax_attention/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/sparse_moe/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/speculative_tree/sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/wide_residual/sources.cmake")
