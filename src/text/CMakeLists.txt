add_library(infernix_text STATIC
  python_float.cpp
  unicode.cpp
  encoded_span_cache.cpp
  tokenizer.cpp
  ${PROJECT_SOURCE_DIR}/third_party/utf8proc/utf8proc.c
)
infernix_internal_includes(infernix_text)
target_include_directories(infernix_text PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
target_compile_definitions(infernix_text PUBLIC UTF8PROC_STATIC)
target_link_libraries(infernix_text PRIVATE infernix::json)

# Language evaluation reuses the engine's Unicode and JSON dependencies.
target_sources(infernix_jinja PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/jinja.cpp)
infernix_internal_includes(infernix_jinja)
target_include_directories(infernix_jinja PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(infernix_jinja PRIVATE infernix_text infernix::json)

add_library(infernix_grammar STATIC grammar.cpp json_schema.cpp schema_composition.cpp json_input.cpp open_tool_name.cpp)
infernix_internal_includes(infernix_grammar)
target_include_directories(infernix_grammar PRIVATE ${PROJECT_SOURCE_DIR}/third_party/xgrammar/cpp)
target_include_directories(infernix_grammar SYSTEM PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/3rdparty/picojson)
target_link_libraries(infernix_grammar PRIVATE infernix_xgrammar infernix_text infernix::json)
