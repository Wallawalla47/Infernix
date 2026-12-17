# The Mistral 5 tokenizer (tekken v15) against mistral-common's ids on the real tekken.json (CPU only): skips without
# INFERNIX_TEST_MISTRAL5_TEKKEN (the checkpoint's tekken.json; generate_tokenizer_golden.py writes the golden).
infernix_add_test(infernix_mistral5_tokenizer_golden_real_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tokenizer_golden_real.cpp"
  LIBRARIES infernix_text infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_mistral5_tokenizer_golden_real_test PROPERTIES SKIP_RETURN_CODE 77)
