# The Engine conformance suite (test_conformance_real.cpp): the same scenarios on every model family through the public
# Engine, one entry a family. Each skips without its family's artifact variable (family_record.h).
infernix_add_test(infernix_conformance_real_test GPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_conformance_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix_media_decode
  ARGS qwen3_5)
set_tests_properties(infernix_conformance_real_test PROPERTIES TIMEOUT 3000)
foreach(family IN ITEMS qwen4 inkling2 mistral5 muse_glimmer)
  add_test(NAME infernix_conformance_${family}_real_test COMMAND infernix_conformance_real_test ${family})
  set_tests_properties(infernix_conformance_${family}_real_test PROPERTIES LABELS "gpu;real" TIMEOUT 3000)
endforeach()

# The four chat frontends held to the same rules of the public API (CPU only). Qwen's needs no model's files; the others
# are skipped by name without theirs (INFERNIX_TEST_INKLING_TOKENIZER_DIR, _MISTRAL5_TEKKEN, _MUSE_RELEASE_METADATA).
infernix_add_test(infernix_frontend_contract_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/frontend/test_frontend_contract.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix_text infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_frontend_contract_test PROPERTIES SKIP_RETURN_CODE 77)
