cmake_minimum_required(VERSION 3.28)

# The current implementation is compiled only for sm_120a, as machine code alone (`-real`): the
# compute_120a PTX a plain `120a` adds is never loaded (an architecture-specific PTX compiles only for
# compute capability 12.0, whose sm_120a code the build already holds), and it was most of the
# executables' device images. Set and validate the architecture before CUDA compiler detection so
# CMake never injects a generic host-toolchain default or accepts an unsupported target.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 120a-real CACHE STRING "CUDA architectures to build")
endif()
if(NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "120a-real")
  message(FATAL_ERROR
    "Infernix supports only CMAKE_CUDA_ARCHITECTURES=120a-real (sm_120a machine code, no PTX); got "
    "'${CMAKE_CUDA_ARCHITECTURES}'. A build tree configured before 2026-12-11 holds 120a: "
    "reconfigure it with -DCMAKE_CUDA_ARCHITECTURES=120a-real")
endif()

project(infernix LANGUAGES C CXX CUDA)

# CUDA 13.4 is the oldest toolkit Infernix accepts: it is the one Infernix is built and tested with.
# CUDA 13.2 miscompiles sm_120a code: one of Infernix's kernels into an illegal instruction (#48),
# and another engine's into silently wrong output (Strata #4879); the toolkits before 13.4 are
# untested, and a wrong build would not announce itself.
if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.4)
  message(FATAL_ERROR
    "CUDA ${CMAKE_CUDA_COMPILER_VERSION} is older than 13.4, the toolkit Infernix is built and "
    "tested with. CUDA 13.2 miscompiles sm_120a code (an illegal instruction in one Infernix "
    "kernel, silently wrong output in another engine's), and older toolkits are untested. Install "
    "CUDA 13.4 or later and point CMAKE_CUDA_COMPILER at its nvcc.")
endif()

# --- Global settings ---------------------------------------------------------
option(INFERNIX_BUILD_APPS "Build the Infernix CLI, server, launcher, perplexity evaluator and certifier" ON)
option(BUILD_TESTING "Build Infernix tests" OFF)
option(INFERNIX_BUILD_BENCHMARKS "Build Infernix benchmarks" OFF)
# CUDA line information (-lineinfo) lets Nsight Compute attribute kernel time to source lines. It is carried in the
# kernel images, which the driver reads into host RAM when the module's first kernel launches: embedded PTX text and
# line tables were 1.5 GiB of the 2.1 GiB Ops image on 2026-11-14 (machine code and its metadata 0.6 GiB). Measured
# 2026-11-15 on the 27B: 1,467 MiB of RAM and 0.85 s of CUDA initialization without it, 4,596 MiB and 2.8 s with it;
# every kernel's machine code is byte-identical either way. Off by default; turn it on for a profiling build.
option(INFERNIX_CUDA_LINEINFO "Compile CUDA sources with -lineinfo (profiling attribution; +3 GiB of RAM)" OFF)
set(INFERNIX_CUDA_LINEINFO_FLAG "")
if(INFERNIX_CUDA_LINEINFO)
  set(INFERNIX_CUDA_LINEINFO_FLAG "-lineinfo")
endif()

# Test builds only: every PDL wait lets its dependents launch, waits, then spins (core/pdl.cuh), so producers
# write late and a kernel that reads its producer's output before its wait reads stale data and the output
# changes (docs/maintainer/op-development.md, programmatic dependent launch).
option(INFERNIX_PDL_SKEW "Skew programmatic dependent launches (a test build that exposes early reads)" OFF)
if(INFERNIX_PDL_SKEW)
  add_compile_definitions(INFERNIX_PDL_SKEW=1)
endif()

# Test builds only: the host code under AddressSanitizer and the standard library's own bounds checks, so a test stops at the
# first access outside a vector, span or string_view or to freed memory (tests/README.md, "Checked builds"). CUDA sources keep
# their host code as it is. The annotations that would tell the two apart are off: the libraries of vcpkg have none.
option(INFERNIX_MEMORY_CHECKS "Check every host memory access (a test build; several times slower)" OFF)
if(INFERNIX_MEMORY_CHECKS)
  add_compile_definitions(INFERNIX_MEMORY_CHECKS=1)
  if(MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/fsanitize=address;/Z7;/Oy-;/bigobj>")
    add_compile_definitions("$<$<COMPILE_LANGUAGE:C,CXX>:_MSVC_STL_HARDENING=1;_DISABLE_VECTOR_ANNOTATION;_DISABLE_STRING_ANNOTATION;_DISABLE_OPTIONAL_ANNOTATION>")
    add_link_options("$<HOST_LINK:/INFERASANLIBS;/INCREMENTAL:NO;/DEBUG;/IGNORE:4099;/STACK:67108864>") # a checked call's frame is several times larger
  else()
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-fsanitize=address;-fno-omit-frame-pointer;-g1>")
    add_compile_definitions("$<$<COMPILE_LANGUAGE:C,CXX>:_GLIBCXX_ASSERTIONS>")
    add_link_options("$<HOST_LINK:-fsanitize=address>")
  endif()
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# No C++20 modules: no dependency scan (MSBuild names its output by source file name, so a
# target's same-named sources, such as the five causal-cache plan.cpp, overwrite each other's).
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
# Each translation unit's fatbin holds its kernels' complete image (no relocatable device code), compressed by nvcc:
# its default and balance modes left one FP8 attention-input unit at 2.63 MiB, size mode at 0.11 MiB (2026-12-11).
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--compress-mode=size>)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)        # clangd / IDE tooling
if(MSVC)
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
  # Sources are UTF-8. Without /utf-8 MSVC reads them in the system code page, and the bundled fmt
  # rejects any code page but UTF-8 (a stock English or German Windows uses 1252).
  add_compile_options(
    $<$<COMPILE_LANGUAGE:C,CXX>:/Zc:preprocessor>
    $<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
  # CUDA's static runtime requests LIBCMT even when the application and vcpkg dependencies use
  # the project-wide /MD runtime. Keep one CRT in the final process.
  add_link_options($<HOST_LINK:/NODEFAULTLIB:LIBCMT>)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Ninja pool: host links and archives share infernix_link: each executable that links the Ops archive writes ~340 MB, and one such link peaked at 2.3 GiB of
# working set (2026-12-07), so the default allows one link per 8 GiB of RAM, at most 8. One at a time, the ~170 test
# links after the Ops device link took 4 of a clean build's 16.5 minutes.
if(CMAKE_GENERATOR MATCHES "Ninja")
  cmake_host_system_information(RESULT _infernix_ram_mib QUERY TOTAL_PHYSICAL_MEMORY)
  math(EXPR _infernix_link_jobs "${_infernix_ram_mib} / 8192")
  if(_infernix_link_jobs LESS 1)
    set(_infernix_link_jobs 1)
  elseif(_infernix_link_jobs GREATER 8)
    set(_infernix_link_jobs 8)
  endif()
  set(INFERNIX_LINK_JOBS ${_infernix_link_jobs} CACHE STRING "Concurrent host links and archives under Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS infernix_link=${INFERNIX_LINK_JOBS})
  set(CMAKE_JOB_POOL_LINK infernix_link)
endif()

# Tests also exercise product input, logging and protocol adapters.
set(INFERNIX_BUILD_PRODUCT_SUPPORT OFF)
if(INFERNIX_BUILD_APPS OR BUILD_TESTING)
  set(INFERNIX_BUILD_PRODUCT_SUPPORT ON)
endif()

include(cmake/Dependencies.cmake)
include(cmake/InfernixTargets.cmake)

# --- Subdirectories ----------------------------------------------------------
add_subdirectory(src)
if(INFERNIX_BUILD_APPS)
  add_subdirectory(apps)
endif()
if(BUILD_TESTING)
  enable_testing()
  add_subdirectory(tests)
endif()
if(INFERNIX_BUILD_BENCHMARKS)
  add_subdirectory(bench)
endif()
