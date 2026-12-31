add_library(infernix_linear_test_support STATIC
  "${CMAKE_CURRENT_LIST_DIR}/linear_test_common.cpp")
infernix_test_includes(infernix_linear_test_support)
infernix_op_oracle_options(infernix_linear_test_support)
target_link_libraries(infernix_linear_test_support PUBLIC infernix_ops)

infernix_add_family_op_test(infernix_load_weight_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_load_weight.cpp")

infernix_add_family_op_test(infernix_linear_q4_a16_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q4_a16.cpp"
  LIBRARIES infernix_linear_test_support)

infernix_add_family_op_test(infernix_linear_q5_a16_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q5_a16.cpp"
  LIBRARIES infernix_linear_test_support)

infernix_add_family_op_test(infernix_linear_q6_a16_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q6_a16.cpp"
  LIBRARIES infernix_linear_test_support)

infernix_add_family_op_test(infernix_linear_q8_a16_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q8_a16.cpp"
  LIBRARIES infernix_linear_test_support)

# Projections that start beside the kernel which writes their input, in captured graphs behind a deliberately late one.
infernix_add_family_op_test(infernix_late_producer_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_late_producer.cu"
  LIBRARIES infernix_linear_test_support)

infernix_add_family_op_test(infernix_linear_nvfp4_a16_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_a16.cpp"
  LIBRARIES infernix_linear_test_support)

# The column-invariant NVFP4 A16 slice ring tile (from 17 columns, 32 at K=17408): bit for bit the
# sliced-K tiles at the 27B MLP shapes, repeatable over dirty shared memory, and the FP64 oracle.
infernix_add_family_op_test(infernix_nvfp4_a16_slice_ring_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_a16_slice_ring.cpp" "${CMAKE_CURRENT_LIST_DIR}/../dirty_shared_memory.cu"
  LIBRARIES infernix_ops)
set_tests_properties(infernix_nvfp4_a16_slice_ring_test PROPERTIES SKIP_RETURN_CODE 77)

infernix_add_family_op_test(infernix_linear_nvfp4_a4_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_a4.cpp"
  LIBRARIES infernix_linear_test_support)

# NVFP4 weights with 8-bit activations (A8Only, `--a8-activations`): linear, SwiGLU and residual-add routes at the
# 27B's shapes against the FP64 oracle over the 8-bit codec, the split GDN and attention outputs against linear's.
infernix_add_family_op_test(infernix_linear_nvfp4_a8_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_a8.cpp"
  LIBRARIES infernix_linear_test_support)
set_tests_properties(infernix_linear_nvfp4_a8_test PROPERTIES SKIP_RETURN_CODE 77)

# The DSpine2 drafter's projections finished in their own launch (ops::dspine2_linear).
infernix_add_family_op_test(infernix_dspine2_linear_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dspine2_linear.cpp"
  LIBRARIES infernix_linear_test_support)
set_tests_properties(infernix_dspine2_linear_test PROPERTIES SKIP_RETURN_CODE 77)

# ModelOpt's NVFP4 multiplier form (NVIDIA's NVFP4-QAD 27B): the output scales bit for bit, the 27B shapes on
# the A16 and A4 routes against the FP64 oracle, and the NVFP4 head's column invariance.
infernix_add_family_op_test(infernix_linear_nvfp4_mul_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_mul.cpp"
  LIBRARIES infernix_linear_test_support)
set_tests_properties(infernix_linear_nvfp4_mul_test PROPERTIES SKIP_RETURN_CODE 77)

# Muse Glimmer 1.5's NVFP4 problems: the attention projections and the statically calibrated W4A4 MLP against FP64
# oracles over dense weights (the MLP's activations encoded independently), and their column invariance.
infernix_add_family_op_test(infernix_linear_nvfp4_muse_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_muse.cpp"
  LIBRARIES infernix_linear_test_support)
set_tests_properties(infernix_linear_nvfp4_muse_test PROPERTIES SKIP_RETURN_CODE 77)

# The same matrices with BF16 activations on FP16 tensor cores, Muse Glimmer 1.5's replies under --a16-activations: precision against an FP64 oracle,
# column invariance across the tiles, the fused MLP.
infernix_add_family_op_test(infernix_linear_nvfp4_f16_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_f16.cpp"
  LIBRARIES infernix_linear_test_support)
set_tests_properties(infernix_linear_nvfp4_f16_test PROPERTIES SKIP_RETURN_CODE 77)

# And with two 4-bit terms on the same kind of tiles, the replies' default.
infernix_add_family_op_test(infernix_linear_nvfp4_terms_tile_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_terms_tile.cpp"
  LIBRARIES infernix_linear_test_support)
set_tests_properties(infernix_linear_nvfp4_terms_tile_test PROPERTIES SKIP_RETURN_CODE 77)

# The fused MLP encoder's group scale and its reciprocal without a division, over every input.
infernix_add_family_op_test(infernix_nvfp4_group_scale_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_group_scale.cu"
  LIBRARIES infernix_ops)
set_tests_properties(infernix_nvfp4_group_scale_test PROPERTIES SKIP_RETURN_CODE 77)

# The DFlash2 drafters' gate/up and Q/K/V projections with their activations as two 4-bit terms.
infernix_add_family_op_test(infernix_linear_nvfp4_drafter_terms_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_drafter_terms.cpp"
  LIBRARIES infernix_linear_test_support)
set_tests_properties(infernix_linear_nvfp4_drafter_terms_test PROPERTIES SKIP_RETURN_CODE 77)

# Back-to-back TMA staging race probe for both the plain Linear and fused LinearSwiGLU routes:
# distinct weights fired without inter-launch sync, each checked against an isolated reference.
infernix_add_family_op_test(infernix_nvfp4_tma_staging_race_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_tma_staging_race.cpp"
  LIBRARIES infernix_ops)

infernix_add_family_op_test(infernix_linear_fp8_a16_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fp8_a16.cpp"
  LIBRARIES infernix_linear_test_support)

infernix_add_family_op_test(infernix_linear_fp8_a8_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fp8_a8.cpp"
  LIBRARIES infernix_linear_test_support)

# Repeat determinism of fp8-a8-pair-block32 and fp8-a8-pair on recipe C's FP8 problems: thousands of
# identical calls on [2560,6144], every output bit compared on the device, eager and graph-replayed.
infernix_add_family_op_test(infernix_fp8_a8_pair_repeat_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fp8_a8_pair_repeat.cu"
  LIBRARIES infernix_linear_test_support)

# MXFP8 (fp8_e4m3fn_g32_e8m0) with 16-bit activations: NVIDIA FP4-Local's Flash-Next shapes and Mistral 5's.
infernix_add_family_op_test(infernix_linear_mxfp8_a16_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mxfp8_a16.cpp" "${CMAKE_CURRENT_LIST_DIR}/../dirty_shared_memory.cu"
  LIBRARIES infernix_linear_test_support)

infernix_add_family_op_test(infernix_mxfp8_activation_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mxfp8_activation.cpp"
  LIBRARIES infernix_linear_test_support)
set_tests_properties(infernix_mxfp8_activation_test PROPERTIES SKIP_RETURN_CODE 77)

infernix_add_family_op_test(infernix_mxfp8_product_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mxfp8_product.cpp"
  LIBRARIES infernix_linear_test_support)
set_tests_properties(infernix_mxfp8_product_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# f16-accumulate-prefill (FP16 Tensor Cores, FP16 chunk sums, FP32 carry) on the FP8 and MXFP8
# problems: FP64 oracle beside the exact route's error, encoder exactness, worst-case overflow,
# determinism, column invariance, seams, workspace and the MXFP8 GDN input rows.
infernix_add_family_op_test(infernix_linear_f16_accumulate_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_f16_accumulate.cpp"
  LIBRARIES infernix_linear_test_support)

# FP4-Local's MXFP8 shared expert on its own stream beside the offloaded routed experts, as the
# Qwen4 decode overlaps them: every output equals the serialized run's bits.
infernix_add_family_op_test(infernix_mxfp8_moe_overlap_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mxfp8_overlap.cu"
  LIBRARIES infernix_linear_test_support)

# Recipe C's FP8 shared expert on its own stream beside the offloaded routed experts, as the Qwen4
# decode overlaps them: every output equals the serialized run's bits.
infernix_add_family_op_test(infernix_fp8_moe_overlap_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fp8_moe_overlap.cu"
  LIBRARIES infernix_linear_test_support)

# The TMA-staged FP8 A8 route on its own stream beside the offloaded routed experts: every output equals
# the serialized run's bits (the consumers' proxy fence; unfenced it fails here, the other TMA routes do not).
infernix_add_family_op_test(infernix_tma_moe_overlap_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tma_moe_overlap.cu"
  LIBRARIES infernix_linear_test_support)

infernix_add_family_op_test(infernix_linear_bf16_a16_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_bf16_a16.cpp"
  LIBRARIES infernix_linear_test_support)

# bf16_p12 (lossless 12-bit BF16): the packing's planes against a host decoder and the format's rule, and Linear
# over packed weights on every registered route against FP64.
infernix_add_family_op_test(infernix_linear_bf16_p12_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_bf16_p12.cpp"
  LIBRARIES infernix_linear_test_support)

# FP32 vocabulary-head logits through ops::linear: Q6, Q8, row-FP8 and BF16 heads on every route, against
# FP64 and the same call's BF16 output.
infernix_add_family_op_test(infernix_linear_fp32_head_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_fp32_head.cpp"
  LIBRARIES infernix_linear_test_support)

add_test(NAME infernix_bf16_invariant_head_test COMMAND infernix_ops_linear_test bf16_invariant_head)
set_tests_properties(infernix_bf16_invariant_head_test PROPERTIES LABELS gpu)

# Windows TMA launches read their descriptors in place from the kernel parameters; these run every TMA
# family's staged instantiations, the fallback where the parameter block is misaligned, against the same
# oracles, the staging race probe and the overlap probe.
infernix_add_family_op_test(infernix_tma_staging_test FAMILY linear NO_TEST
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tma_staging.cu")
if(WIN32)
  foreach(tma_test infernix_linear_fp8_a8_test infernix_linear_fp8_a16_test infernix_fp8_a8_pair_repeat_test
          infernix_linear_mxfp8_a16_test infernix_mxfp8_product_test
          infernix_linear_f16_accumulate_test infernix_linear_nvfp4_a4_test
          infernix_nvfp4_tma_staging_race_test infernix_tma_moe_overlap_test infernix_linear_bf16_a16_test
          infernix_linear_bf16_p12_test)
    string(REGEX REPLACE "^infernix_(.*)_test$" "\\1" tma_member "${tma_test}")
    add_test(NAME ${tma_test}_staging COMMAND ${infernix_tma_staging_test_COMMAND} ${tma_member})
    set_property(TEST ${tma_test}_staging APPEND PROPERTY LABELS gpu)
    set_tests_properties(${tma_test}_staging PROPERTIES SKIP_RETURN_CODE 77)
  endforeach()
endif()

# FP32 projections (router and lm_head logits), BF16 and q8_g32_fp16 weights, against FP64.
infernix_add_family_op_test(infernix_projection_fp32_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_projection_fp32.cpp"
  LIBRARIES infernix_linear_test_support)

infernix_add_family_op_test(infernix_resident_moe_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_resident_moe.cpp"
  LIBRARIES infernix_linear_test_support)
