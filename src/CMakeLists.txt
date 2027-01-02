# Components own targets and dependencies; source manifests remain explicit.
add_library(infernix_utf8proc STATIC ${PROJECT_SOURCE_DIR}/third_party/utf8proc/utf8proc.c)
target_include_directories(infernix_utf8proc PUBLIC ${PROJECT_SOURCE_DIR}/third_party)
target_compile_definitions(infernix_utf8proc PUBLIC UTF8PROC_STATIC)

add_subdirectory(core)
add_subdirectory(artifact)
add_subdirectory(text)
add_subdirectory(media)
add_subdirectory(ops)
add_subdirectory(models)
add_subdirectory(runtime)

if(INFERNIX_BUILD_PRODUCT_SUPPORT)
  add_subdirectory(product)
  add_subdirectory(serve)
  add_subdirectory(launcher)
endif()
