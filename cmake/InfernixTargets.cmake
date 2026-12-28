# Internal headers are private to each compile owner. External headers come from
# the dependency targets (or a component-local include for bundled C sources).
function(infernix_internal_includes target)
  target_include_directories(${target} PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src)
endfunction()

# A Windows executable whose narrow argv, environment and file APIs are UTF-8 (apps/utf8_code_page.manifest: the
# process's ANSI code page is UTF-8, Windows 10 1903+). Elsewhere text is already bytes.
function(infernix_utf8_manifest target)
  if(MSVC)
    target_sources(${target} PRIVATE ${PROJECT_SOURCE_DIR}/apps/utf8_code_page.manifest)
  endif()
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
# plus their own deps, e.g. zlib). The vcpkg IMPORTED_LINK_DEPENDENT_LIBRARIES hook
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
      "swresample-*.dll" "dav1d*.dll" "libcurl*.dll" "z.dll" "libz.dll" "jpeg62.dll")
      # CONFIGURE_DEPENDS: a library replaced by a different file name (a new FFmpeg major, a curl version in the
      # name) re-runs CMake on the next build instead of leaving the staging bound to the old name.
      file(GLOB _infernix_dlls CONFIGURE_DEPENDS "${FFMPEG_VCPKG_TREE}/bin/${_infernix_dll_glob}")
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
  # One staging target for the directory the caller's executables are written to (<binary dir>/<Config>/ under a
  # multi-config generator, <binary dir>/ under a single-config one), which every build of one of them runs:
  # copy_if_different leaves current DLLs alone and stages a missing or changed one again (candidates RX-205: a
  # post-link copy ran only when the executable relinked). The executables do not depend on its files, so nothing
  # relinks for it. (A generator expression naming the executable would make the staging depend on it: a cycle.)
  get_property(_infernix_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
  if(_infernix_multi_config)
    set(_infernix_app_dir "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>")
  else()
    set(_infernix_app_dir "${CMAKE_CURRENT_BINARY_DIR}")
  endif()
  string(MD5 _infernix_dir_key "${CMAKE_CURRENT_BINARY_DIR}")
  string(SUBSTRING "${_infernix_dir_key}" 0 12 _infernix_dir_key)
  set(_infernix_stage infernix_stage_runtime_dlls_${_infernix_dir_key})
  if(NOT TARGET ${_infernix_stage})
    add_custom_target(${_infernix_stage}
      COMMAND ${CMAKE_COMMAND} -E make_directory "${_infernix_app_dir}"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_infernix_rt_dlls} "${_infernix_app_dir}"
      COMMENT "Staging runtime DLLs (ffmpeg/curl) in ${CMAKE_CURRENT_BINARY_DIR}"
      VERBATIM)
  endif()
  add_dependencies(${target} ${_infernix_stage})
endfunction()

# The launcher's embedded web UI and download catalog (src/launcher): a custom command writing the C++ source `out`
# from `ui` (gzip-compressed HTML, optional: a tree without it builds a launcher that says it has no UI) and
# `catalog`, by cmake/EmbedLauncherAssets.cmake. Whether `ui` exists is part of the build graph (candidates RX-204):
# CONFIGURE_DEPENDS re-checks it on every build, so adding or removing it after configure re-runs CMake, and the
# command names it only while it exists, so the source is written again either way.
function(infernix_embed_launcher_assets out ui catalog)
  file(GLOB _infernix_ui_present CONFIGURE_DEPENDS "${ui}")
  set(_infernix_inputs "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/EmbedLauncherAssets.cmake" "${catalog}")
  set(_infernix_ui_arg "")
  if(_infernix_ui_present)
    list(APPEND _infernix_inputs "${ui}")
    set(_infernix_ui_arg "${ui}")
  endif()
  add_custom_command(
    OUTPUT "${out}"
    COMMAND ${CMAKE_COMMAND} "-DUI=${_infernix_ui_arg}" "-DCATALOG=${catalog}" "-DOUT=${out}"
            -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/EmbedLauncherAssets.cmake"
    DEPENDS ${_infernix_inputs}
    COMMENT "Embedding the launcher's web UI and catalog"
    VERBATIM)
endfunction()

# Stage the shared FFMPEG/curl closure once next to the test executables. All test
# exes share a single per-config runtime directory, so one copy serves every one of
# them (anchored on any always-built test target for the directory). Every executable
# the calling directory has defined so far depends on the staging, so building one test
# alone stages the DLLs it needs; call this after the last executable is defined.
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
  get_directory_property(_infernix_test_targets BUILDSYSTEM_TARGETS)
  foreach(_infernix_test_target IN LISTS _infernix_test_targets)
    get_target_property(_infernix_test_type ${_infernix_test_target} TYPE)
    if(_infernix_test_type STREQUAL "EXECUTABLE")
      add_dependencies(${_infernix_test_target} infernix_stage_test_runtime_dlls)
    endif()
  endforeach()
endfunction()
