# The Engine conformance suite (test_conformance_real.cpp): the same scenarios on every model family through the public
# Engine, one entry a family. Each skips without its family's artifact variable (family_record.h).
infernix_add_test(infernix_conformance_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_conformance_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime
  ARGS qwen3_5)
set_tests_properties(infernix_conformance_real_test PROPERTIES TIMEOUT 1800)
foreach(family IN ITEMS qwen4 inkling2 mistral5 muse_glimmer)
  add_test(NAME infernix_conformance_${family}_real_test COMMAND infernix_conformance_real_test ${family})
  set_tests_properties(infernix_conformance_${family}_real_test PROPERTIES LABELS "gpu;real" TIMEOUT 1800)
endforeach()
