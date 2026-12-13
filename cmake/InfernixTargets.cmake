# Internal headers are private to each compile owner. External headers come from
# the dependency targets (or a component-local include for bundled C sources).
function(infernix_internal_includes target)
  target_include_directories(${target} PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src)
endfunction()

# A CUDA archive is compiled without separable compilation: each translation unit's kernels are a complete image of
# their own, so no relocatable device code rides in the objects and no device link runs (build-system.md, "CUDA
# compilation boundaries"). A __device__ variable or function is therefore visible only in its own unit.
function(infernix_cuda_archive target)
  set_target_properties(${target} PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${INFERNIX_CUDA_LINEINFO_FLAG}>)
endfunction()

# The few units whose kernels ptxas compiles measurably better as relocatable code (build-system.md, "CUDA
# compilation boundaries"): separable compilation with the archive's own device link, so they still need no link
# step of the consumer and their __device__ symbols stay their own.
function(infernix_cuda_relocatable_archive target)
  set_target_properties(${target} PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${INFERNIX_CUDA_LINEINFO_FLAG}>)
endfunction()


# Runtime DLL staging for the apps and tests.
#
# infernix / infernix-serve (and fully-linked test binaries) statically import the
# FFmpeg + libjpeg + libcurl runtime DLLs (avutil/avcodec/avformat/swscale/swresample/jpeg62/libcurl
# plus their own deps, e.g. z.dll). The vcpkg IMPORTED_LINK_DEPENDENT_LIBRARIES hook
# does not reliably stage them into the output tree, and the Windows loader will not
# search the vcpkg bin dir when the exe is launched directly -- it only searches the
# exe's own directory, system dirs, and PATH. An unresolved import aborts the process
# before main (0xC0000135). Stage the full closure next to each binary so it runs
# standalone.

# Collect the FFMPEG + libjpeg + libcurl runtime DLLs from the vcpkg bin tree into <out_var>.
function(infernix_runtime_dll_list out_var)
  set(_list "")
  if(WIN32 AND DEFINED FFMPEG_VCPKG_TREE)
    foreach(_infernix_dll_glob
      "avutil-*.dll" "avcodec-*.dll" "avformat-*.dll" "swscale-*.dll"
      "swresample-*.dll" "libcurl*.dll" "z.dll" "jpeg62.dll")
      file(GLOB _infernix_dlls "${FFMPEG_VCPKG_TREE}/bin/${_infernix_dll_glob}")
      list(APPEND _list ${_infernix_dlls})
    endforeach()
    # pdfium.dll comes from its own tree (cmake/Dependencies.cmake).
    if(INFERNIX_HAVE_PDFIUM AND PDFium_LIBRARY)
      list(APPEND _list "${PDFium_LIBRARY}")
    endif()
    list(REMOVE_DUPLICATES _list)
  endif()
  set(${out_var} "${_list}" PARENT_SCOPE)
endfunction()

function(infernix_stage_runtime_dlls target)
  infernix_runtime_dll_list(_infernix_rt_dlls)
  if(NOT _infernix_rt_dlls)
    if(WIN32 AND DEFINED FFMPEG_VCPKG_TREE)
      message(WARNING
        "infernix: no runtime DLLs found under ${FFMPEG_VCPKG_TREE}/bin; "
        "skipping staging for ${target}")
    endif()
    return()
  endif()
  # TARGET_FILE_DIR is the directory the linker actually wrote the executable to: apps/<Config>/
  # under a multi-config generator (Visual Studio), apps/ under a single-config one (Ninja).
  add_custom_command(TARGET ${target} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      ${_infernix_rt_dlls} "$<TARGET_FILE_DIR:${target}>"
    COMMENT "Staging runtime DLLs (ffmpeg/curl) next to ${target}"
    VERBATIM)
endfunction()

# Stage the shared FFMPEG/curl closure once next to the test executables. All test
# exes share a single per-config runtime directory, so one copy serves every one of
# them (anchored on any always-built test target for the directory).
function(infernix_stage_test_runtime_dlls anchor_target)
  if(NOT WIN32 OR NOT DEFINED FFMPEG_VCPKG_TREE)
    return()
  endif()
  infernix_runtime_dll_list(_infernix_test_rt_dlls)
  if(NOT _infernix_test_rt_dlls)
    return()
  endif()
  # The staging target does not depend on the anchor, so on a fresh build tree it can run before
  # the test output directory exists; create it first.
  add_custom_target(infernix_stage_test_runtime_dlls ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${anchor_target}>"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${_infernix_test_rt_dlls}
            "$<TARGET_FILE_DIR:${anchor_target}>"
    COMMENT "Staging runtime DLLs (ffmpeg/curl) next to test executables")
endfunction()
