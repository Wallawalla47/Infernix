find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# CUDA runtime is exposed as a single interface target so every component links the
# same runtime flavour. On Windows the static runtime is used so the apps do not ship
# cudart*.dll and the final process keeps a single CRT; elsewhere it is shared.
add_library(infernix_cuda_runtime INTERFACE)
if(WIN32)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  target_link_libraries(infernix_cuda_runtime INTERFACE CUDA::cudart_static)
else()
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  target_link_libraries(infernix_cuda_runtime INTERFACE CUDA::cudart)
endif()

# FFmpeg: the prebuilt Windows vcpkg tree has no CMake package config, so it is resolved
# from VCPKG_ROOT/VCPKG_TARGET_TRIPLET via the local find module (which also exposes the
# tree as FFMPEG_VCPKG_TREE for DLL/zlib staging). Cross-platform builds use system
# FFmpeg via pkg-config.
if(WIN32)
  list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
  if(DEFINED ENV{VCPKG_ROOT} AND DEFINED ENV{VCPKG_TARGET_TRIPLET})
    file(TO_CMAKE_PATH "$ENV{VCPKG_ROOT}/installed/$ENV{VCPKG_TARGET_TRIPLET}" _infernix_vcpkg_tree)
    list(APPEND CMAKE_PREFIX_PATH "${_infernix_vcpkg_tree}")
  endif()
  find_package(FFMPEG REQUIRED)
  add_library(infernix_ffmpeg_dependencies INTERFACE)
  target_include_directories(infernix_ffmpeg_dependencies INTERFACE ${FFMPEG_INCLUDE_DIRS})
  target_link_directories(infernix_ffmpeg_dependencies INTERFACE ${FFMPEG_LIBRARY_DIRS})
  target_link_libraries(infernix_ffmpeg_dependencies INTERFACE ${FFMPEG_LIBRARIES})
  set(INFERNIX_FFMPEG_TARGET infernix_ffmpeg_dependencies)
else()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET
    libavformat>=60 libavcodec>=60 libavutil>=58 libswscale>=7)
  set(INFERNIX_FFMPEG_TARGET PkgConfig::FFMPEG)
endif()

# libjpeg(-turbo) decodes JPEG images as Pillow does (media decoding). Windows finds it in the
# same vcpkg tree (`vcpkg install libjpeg-turbo:x64-windows`), elsewhere the system package.
find_package(JPEG REQUIRED)

# PDFium reads PDF documents (src/media/pdf): bblanchon/pdfium-binaries' prebuilt library, the build without V8 and
# XFA, which tools/deps/fetch_pdfium.py downloads and checks against its pinned SHA-256. PDFIUM_ROOT (a cache
# entry, or the environment) names the unpacked tree, whose PDFiumConfig.cmake defines the `pdfium` target.
# Without it the build still succeeds and PDF documents are refused; Windows release packaging requires it.
set(PDFIUM_ROOT "$ENV{PDFIUM_ROOT}" CACHE PATH "Unpacked pdfium-binaries tree (tools/deps/fetch_pdfium.py)")
# find_package caches PDFium_DIR and PDFiumConfig.cmake caches the files it finds, so a PDFIUM_ROOT naming another
# tree (a new pinned release, a moved tree) drops them: the build links the tree PDFIUM_ROOT names.
if(NOT "${PDFIUM_ROOT}" STREQUAL "${INFERNIX_PDFIUM_ROOT_FOUND}")
  unset(PDFium_DIR CACHE)
  unset(PDFium_INCLUDE_DIR CACHE)
  unset(PDFium_LIBRARY CACHE)
  unset(PDFium_IMPLIB CACHE)
  set(INFERNIX_PDFIUM_ROOT_FOUND "${PDFIUM_ROOT}" CACHE INTERNAL "The PDFIUM_ROOT the cached PDFium paths came from")
endif()
set(INFERNIX_HAVE_PDFIUM OFF)
if(PDFIUM_ROOT)
  find_package(PDFium CONFIG PATHS "${PDFIUM_ROOT}" NO_DEFAULT_PATH)
  if(PDFium_FOUND AND TARGET pdfium)
    set(INFERNIX_HAVE_PDFIUM ON)
    message(STATUS "infernix: PDF documents through PDFium ${PDFium_VERSION} (${PDFIUM_ROOT})")
  else()
    message(WARNING "infernix: PDFIUM_ROOT=${PDFIUM_ROOT} holds no usable PDFium; PDF documents will be refused")
  endif()
else()
  message(STATUS "infernix: no PDFIUM_ROOT; PDF documents will be refused (tools/deps/fetch_pdfium.py)")
endif()

# Repository-pinned header dependencies. No configure-time downloads.
add_library(infernix::json INTERFACE IMPORTED GLOBAL)
target_include_directories(infernix::json INTERFACE
  ${PROJECT_SOURCE_DIR}/third_party)
add_library(infernix::toml INTERFACE IMPORTED GLOBAL)
target_include_directories(infernix::toml INTERFACE
  ${PROJECT_SOURCE_DIR}/third_party/tomlplusplus)

# Source base for the custom-template frontend; consumers will link it explicitly.
add_subdirectory(third_party/llama-jinja EXCLUDE_FROM_ALL)

# CPU grammar source base; consumers will link it explicitly.
add_subdirectory(third_party/xgrammar EXCLUDE_FROM_ALL)

if(INFERNIX_BUILD_PRODUCT_SUPPORT)
  # Media acquisition uses CURLOPT_PROTOCOLS_STR and CURLOPT_REDIR_PROTOCOLS_STR,
  # introduced in libcurl 7.85 (not merely the version of the maintainer environment).
  if(WIN32)
    find_package(CURL 7.85 REQUIRED)
    set(INFERNIX_CURL_TARGET CURL::libcurl)
    # The built-in FindCURL / vcpkg config exposes CURL::libcurl as an ALIAS of the
    # concrete imported target; import libs reference runtime DLLs that CMake only
    # stages when they are declared. Register them on the concrete target.
    if(TARGET CURL::libcurl_shared)
      set(_curl_real CURL::libcurl_shared)
    else()
      set(_curl_real CURL::libcurl_static)
    endif()
    if(TARGET ${_curl_real})
      file(GLOB _curl_dlls "${FFMPEG_VCPKG_TREE}/bin/*.dll")
      if(_curl_dlls)
        set_target_properties(${_curl_real} PROPERTIES
          IMPORTED_LINK_DEPENDENT_LIBRARIES "${_curl_dlls}")
      endif()
    endif()
  else()
    pkg_check_modules(LIBCURL REQUIRED IMPORTED_TARGET libcurl>=7.85)
    set(INFERNIX_CURL_TARGET PkgConfig::LIBCURL)
  endif()
  add_library(infernix::httplib INTERFACE IMPORTED GLOBAL)
  target_include_directories(infernix::httplib INTERFACE
    ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
  add_subdirectory(third_party/spdlog)
endif()
