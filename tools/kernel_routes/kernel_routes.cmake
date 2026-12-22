# An artifact's stored matrices and the linear() route of each (kernel_routes.cpp). Built beside the tests, run by hand on
# a new artifact.
add_executable(infernix_kernel_routes "${CMAKE_CURRENT_LIST_DIR}/kernel_routes.cpp")
infernix_internal_includes(infernix_kernel_routes)
target_link_libraries(infernix_kernel_routes PRIVATE infernix_artifact infernix_ops)
infernix_utf8_manifest(infernix_kernel_routes)
