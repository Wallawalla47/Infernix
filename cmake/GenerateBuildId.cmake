# GenerateBuildId.cmake -- write the Infernix build id to a C header at BUILD time.
#
# Run as:  cmake -DSRC_DIR=<src> -DOUT=<out header> -P cmake/GenerateBuildId.cmake
#
# The id is `<base>[-dirty]`:
#
#   <base>   $INFERNIX_BUILD_ID if that env var is set and non-empty (the one-off restamp
#            build_*.bat scripts and the Dockerfile's build argument use it), otherwise
#            `git describe --always --tags` when the source tree is the top of a Git worktree,
#            otherwise `unknown` (which the release packager refuses).
#   -dirty   appended when the product sources differ from HEAD -- see below -- whether the base
#            came from $INFERNIX_BUILD_ID or from Git, provided SRC_DIR is the top of a worktree.
#
# Generating it at build time -- instead of configure time, as apps/CMakeLists.txt did -- means
# the baked id always reflects the tree that is actually being compiled, not a stale value from
# the last reconfigure. The header is only rewritten when its content changes, so main.cpp
# recompiles only when the id actually changes (no needless churn on every build).
#
# Why the dirty test is scoped instead of plain `git describe --dirty`: --dirty marks the whole
# worktree, so an uncommitted edit *outside* the compiled sources -- a converter script, a test, a
# README, a local log or watcher, an experiment directory -- stamps a release built from an
# otherwise pristine commit as dirty. That is what shipped on 2026-09-22: binaries built from
# eb5396bf reported eb5396bf-dirty only because tests/convert/test_sources.py and
# tools/convert/sources/compressed_tensors.py happened to be modified in the working tree.
#
# So the dirty test asks the narrower question that the id is meant to answer: do the files that
# are actually compiled into these binaries match HEAD? A tracked modification, or a newly added
# file, under one of the product source roots below means they do not; anything elsewhere cannot
# change the binary and must not taint its identity. Keep INFERNIX_PRODUCT_ROOTS in step with the
# layout -- a new top-level directory whose sources get compiled in belongs in this list, or
# changes to it would go unreported.

set(INFERNIX_PRODUCT_ROOTS src include apps cmake third_party)

set(_id "")
set(_dirty "")
set(_git_top FALSE)
if(DEFINED ENV{INFERNIX_BUILD_ID} AND NOT "$ENV{INFERNIX_BUILD_ID}" STREQUAL "")
  set(_id "$ENV{INFERNIX_BUILD_ID}")
endif()
find_program(_git_executable git)
if(_git_executable)
  # The id names SRC_DIR only if SRC_DIR is itself the top of a Git worktree: a source archive
  # extracted below some other repository would otherwise be stamped with that repository's commit.
  # `--show-prefix` is empty at the top level and names the subdirectory below it.
  execute_process(
    COMMAND "${_git_executable}" rev-parse --show-prefix
    WORKING_DIRECTORY "${SRC_DIR}"
    OUTPUT_VARIABLE _git_prefix
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _git_prefix_result
    ERROR_QUIET)
  # Identifier text is compared as a string, never as a CMake condition: a valid tag such as `OFF`
  # or `0` is false-like and would be taken for "no id".
  if(_git_prefix_result EQUAL 0 AND "${_git_prefix}" STREQUAL "")
    set(_git_top TRUE)
    if("${_id}" STREQUAL "")
      execute_process(
        COMMAND "${_git_executable}" describe --always --tags
        WORKING_DIRECTORY "${SRC_DIR}"
        OUTPUT_VARIABLE _id
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
    endif()
  endif()
  # A supplied id that names a commit of this checkout must name the one it is at (RX-810): a release
  # packaged from that other commit's checkout would otherwise take these binaries for its own. The
  # mismatch is recorded in the id (packaging refuses it, as it names no commit); a label that names no
  # commit stays a label.
  if(_git_top AND NOT "$ENV{INFERNIX_BUILD_ID}" STREQUAL "")
    execute_process(
      COMMAND "${_git_executable}" rev-parse --verify --quiet "${_id}^{commit}"
      WORKING_DIRECTORY "${SRC_DIR}"
      OUTPUT_VARIABLE _named_commit
      OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE _named_result
      ERROR_QUIET)
    execute_process(
      COMMAND "${_git_executable}" rev-parse --verify --quiet HEAD
      WORKING_DIRECTORY "${SRC_DIR}"
      OUTPUT_VARIABLE _head_commit
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET)
    if(_named_result EQUAL 0 AND NOT "${_named_commit}" STREQUAL "${_head_commit}")
      message(WARNING "INFERNIX_BUILD_ID ${_id} names commit ${_named_commit}, but the sources are at "
                      "${_head_commit}: the build id is marked -not-head, and packaging refuses it.")
      set(_id "${_id}-not-head")
    endif()
  endif()
  # The dirty test applies to the id however it was chosen: a supplied id names the commit the release
  # is built from, so it must not hide product edits made since.
  if(_git_top AND NOT "${_id}" STREQUAL "")
    # Tracked modifications and new files under the compiled roots, relative to HEAD. Untracked
    # files elsewhere (local logs, watchers, experiment output) are invisible here by design.
    execute_process(
      COMMAND "${_git_executable}" status --porcelain --untracked-files=normal --
              ${INFERNIX_PRODUCT_ROOTS} CMakeLists.txt CMakePresets.json
      WORKING_DIRECTORY "${SRC_DIR}"
      OUTPUT_VARIABLE _product_status
      OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE _status_result
      ERROR_QUIET)
    if(NOT _status_result EQUAL 0)
      # Cannot tell whether the sources match HEAD, so do not claim a clean identity the build
      # has not earned.
      set(_dirty "-dirty")
      message(WARNING "git status failed (${_status_result}); assuming the product sources "
                      "are dirty for the INFERNIX build id.")
    elseif(_product_status)
      set(_dirty "-dirty")
      message(STATUS "INFERNIX build id will be marked dirty -- product sources differ "
                     "from HEAD:\n${_product_status}")
    endif()
  endif()
endif()
if("${_id}" STREQUAL "")
  set(_id "unknown")
  # A build that cannot record its real identity must not pass silently: the startup log would
  # otherwise show "build unknown" for a real binary.
  message(WARNING "INFERNIX build id unavailable (git missing, or SRC_DIR is not the top of a "
                  "git worktree) -- the startup log will record 'build unknown', and "
                  "packaging/windows/package_release.ps1 refuses such a build. Rebuild from a git "
                  "checkout (or set INFERNIX_BUILD_ID) to record the real id.")
else()
  # A supplied id may already carry the suffix (`git describe --dirty`, as the Dockerfile's build argument).
  if("${_id}" MATCHES "-dirty$")
    set(_dirty "")
  endif()
  set(_id "${_id}${_dirty}")
endif()

# Escape for a C string literal: the backslash first, then the quote.
string(REPLACE "\\" "\\\\" _id_escaped "${_id}")
string(REPLACE "\"" "\\\"" _id_escaped "${_id_escaped}")
# Single string (not a list) so file(WRITE) does not inject a ';' list separator.
set(_content "// Auto-generated at build time by cmake/GenerateBuildId.cmake -- do not edit.\n#define INFERNIX_BUILD_ID \"${_id_escaped}\"\n")
# The nvcc that compiled the kernels (-DCUDA_COMPILER_VERSION, CMake's CMAKE_CUDA_COMPILER_VERSION), which
# the startup log prints beside the id: a toolkit's miscompile is otherwise invisible in a report.
if(CUDA_COMPILER_VERSION)
  string(APPEND _content "#define INFERNIX_CUDA_COMPILER_VERSION \"${CUDA_COMPILER_VERSION}\"\n")
endif()

if(EXISTS "${OUT}")
  file(READ "${OUT}" _existing)
  if(_existing STREQUAL _content)
    return()
  endif()
endif()

get_filename_component(_out_dir "${OUT}" DIRECTORY)
file(MAKE_DIRECTORY "${_out_dir}")
file(WRITE "${OUT}" "${_content}")
message(STATUS "INFERNIX build id: ${_id}")