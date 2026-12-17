# Test declarations are included from tests/CMakeLists.txt so executable paths and
# CTest working directories stay under build/tests.
function(infernix_test_includes target)
  infernix_internal_includes(${target})
  target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/tests)
endfunction()

# ARGS are passed to the executable by the registered test of the same name. CPU or GPU (one, required) labels the
# entry: GPU when it needs a CUDA device, so `ctest -LE gpu` runs only entries that need none. An entry another
# registration adds (add_test) labels itself the same way; configuring fails on an entry with neither label.
function(infernix_add_test name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "NEEDS_SOURCE_DIR;CPU;GPU" "" "SOURCES;LIBRARIES;ARGS")
  if(arg_CPU STREQUAL arg_GPU)
    message(FATAL_ERROR "${name}: say CPU or GPU (whether the test needs a CUDA device)")
  endif()
  add_executable(${name} ${arg_SOURCES})
  infernix_test_includes(${name})
  target_link_libraries(${name} PRIVATE ${arg_LIBRARIES})
  if(arg_NEEDS_SOURCE_DIR)
    target_compile_definitions(${name} PRIVATE
      INFERNIX_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
      INFERNIX_PYTHON_EXECUTABLE="${Python3_EXECUTABLE}")
  endif()
  add_test(NAME ${name} COMMAND ${name} ${arg_ARGS})
  if(arg_GPU)
    set_property(TEST ${name} APPEND PROPERTY LABELS gpu)
  else()
    set_property(TEST ${name} APPEND PROPERTY LABELS cpu)
  endif()
endfunction()

# Apply these to the translation unit containing the oracle, including shared
# test support libraries. Executable options do not propagate into those libraries.
function(infernix_op_oracle_options target)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math>
      $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
  endif()
endfunction()

function(infernix_add_op_test name)
  infernix_add_test(${name} GPU ${ARGN})
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
  infernix_op_oracle_options(${name})
endfunction()

# The op tests under tests/ops link into one executable per family, infernix_ops_<family>_test
# (tests/ops/op_family.h), instead of one each: a test's sources and libraries join its family, its
# CTest entry runs `infernix_ops_<family>_test <name>` (name: the stem of infernix_<name>_test), and
# ${<test>_COMMAND} holds that command for further entries of the same test. NO_TEST adds the test to
# its family without an entry of its own. infernix_finish_op_families() creates the executables.
function(infernix_add_family_op_test name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "NO_TEST" "FAMILY" "SOURCES;LIBRARIES;ARGS")
  if(NOT arg_FAMILY)
    message(FATAL_ERROR "${name}: an op test needs its FAMILY")
  endif()
  string(REGEX REPLACE "^infernix_(.*)_test$" "\\1" member "${name}")
  set(target infernix_ops_${arg_FAMILY}_test)
  set_property(GLOBAL APPEND PROPERTY INFERNIX_OP_FAMILIES ${arg_FAMILY})
  set_property(GLOBAL APPEND PROPERTY INFERNIX_OP_FAMILY_${arg_FAMILY}_SOURCES ${arg_SOURCES})
  set_property(GLOBAL APPEND PROPERTY INFERNIX_OP_FAMILY_${arg_FAMILY}_LIBRARIES ${arg_LIBRARIES})
  if(NOT arg_NO_TEST)
    add_test(NAME ${name} COMMAND ${target} ${member} ${arg_ARGS})
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu)
  endif()
  set(${name}_COMMAND ${target} ${member} PARENT_SCOPE)
endfunction()

# The real-artifact tests of a model family link into one executable, infernix_<family>_real_cases
# (tests/real_family.h), so that a release run starts their cases in a few processes instead of one each: a
# Flash-Next process pays its first Engine's cold start (page-locking and reading the SSD tier's slots, the CPU
# rates) once, and its later cases start on the warm EngineHost.
#
# infernix_add_real_case(<name> FAMILY <family> [MEMBER <member>] [SOURCES ...] [LIBRARIES ...] [ARGS ...] [SOLO])
#   <member> defaults to the stem of infernix_<family>_<member>_real_test; SOURCES (with an INFERNIX_REAL_TEST(<member>)
#   entry) and LIBRARIES join the family. The entry <name> runs `infernix_<family>_real_cases <member> ARGS` alone,
#   labelled real_case (`ctest -L real_case -R <name>` reruns one case). SOLO makes it a release entry of its own
#   instead (label real): a case that must start its process (engine_host, memory_exhausted) or skips by design on the
#   release artifacts, so CTest's skip count stays its own.
# infernix_add_real_group(<name> FAMILY <family> CASES "<member> [arguments]"... [TIMEOUT s] [PASS <label>])
#   A release entry (label real) running the cases in order in one process; it fails if any case fails, skips (77)
#   only if every case skips. Every non-SOLO case of a family is in exactly one group (checked at configure time).
#   PASS names another release pass instead (label <label>, e.g. artifact_pass): a group of registered cases the
#   release runs again on a further artifact, outside the exactly-one-group rule.
#
# The release suite runs `ctest -L real -LE real_case`: the groups, the SOLO cases and every other real entry; a
# further artifact's pass runs `ctest -L <label>`.
function(infernix_add_real_case name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "SOLO" "FAMILY;MEMBER" "SOURCES;LIBRARIES;ARGS")
  if(NOT arg_FAMILY)
    message(FATAL_ERROR "${name}: a real case needs its FAMILY")
  endif()
  set(member "${arg_MEMBER}")
  if(NOT member)
    string(REGEX REPLACE "^infernix_${arg_FAMILY}_(.*)_real_test$" "\\1" member "${name}")
    if(member STREQUAL name)
      message(FATAL_ERROR "${name}: name a MEMBER (the name is not infernix_${arg_FAMILY}_<member>_real_test)")
    endif()
  endif()
  set(target infernix_${arg_FAMILY}_real_cases)
  set_property(GLOBAL APPEND PROPERTY INFERNIX_REAL_FAMILIES ${arg_FAMILY})
  set_property(GLOBAL APPEND PROPERTY INFERNIX_REAL_FAMILY_${arg_FAMILY}_SOURCES ${arg_SOURCES})
  set_property(GLOBAL APPEND PROPERTY INFERNIX_REAL_FAMILY_${arg_FAMILY}_LIBRARIES ${arg_LIBRARIES})
  add_test(NAME ${name} COMMAND ${target} ${member} ${arg_ARGS})
  if(arg_SOLO)
    set_tests_properties(${name} PROPERTIES LABELS "gpu;real")
  else()
    set_tests_properties(${name} PROPERTIES LABELS "gpu;real_case")
    list(JOIN arg_ARGS " " args)
    string(STRIP "${member} ${args}" key)
    set_property(GLOBAL APPEND PROPERTY INFERNIX_REAL_FAMILY_${arg_FAMILY}_CASES "${key}")
  endif()
  set_tests_properties(${name} PROPERTIES RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 3600)
endfunction()

function(infernix_add_real_group name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "FAMILY;TIMEOUT;PASS" "CASES")
  if(NOT arg_FAMILY OR NOT arg_CASES)
    message(FATAL_ERROR "${name}: a real group needs its FAMILY and CASES")
  endif()
  set(label real)
  set(grouped INFERNIX_REAL_FAMILY_${arg_FAMILY}_GROUPED)
  if(arg_PASS)
    set(label ${arg_PASS})
    set(grouped INFERNIX_REAL_FAMILY_${arg_FAMILY}_PASS_${arg_PASS})
    set_property(GLOBAL APPEND PROPERTY INFERNIX_REAL_FAMILY_${arg_FAMILY}_PASSES ${arg_PASS})
  endif()
  set(command)
  foreach(case IN LISTS arg_CASES)
    separate_arguments(words UNIX_COMMAND "${case}")
    list(JOIN words " " key)
    set_property(GLOBAL APPEND PROPERTY ${grouped} "${key}")
    if(command)
      list(APPEND command +)
    endif()
    list(APPEND command ${words})
  endforeach()
  if(NOT arg_TIMEOUT)
    set(arg_TIMEOUT 7200)
  endif()
  add_test(NAME ${name} COMMAND infernix_${arg_FAMILY}_real_cases ${command})
  set_tests_properties(${name} PROPERTIES LABELS "gpu;${label}" RUN_SERIAL TRUE SKIP_RETURN_CODE 77
                                           TIMEOUT ${arg_TIMEOUT})
  if(arg_PASS)
    # tests/CMakeLists.txt's suite-wide labelling leaves a further pass's own label alone (DR-832).
    set_property(TEST ${name} PROPERTY INFERNIX_OWN_LABELS TRUE)
  endif()
endfunction()

function(infernix_finish_real_families)
  get_property(families GLOBAL PROPERTY INFERNIX_REAL_FAMILIES)
  list(REMOVE_DUPLICATES families)
  foreach(family IN LISTS families)
    get_property(sources GLOBAL PROPERTY INFERNIX_REAL_FAMILY_${family}_SOURCES)
    get_property(libraries GLOBAL PROPERTY INFERNIX_REAL_FAMILY_${family}_LIBRARIES)
    get_property(cases GLOBAL PROPERTY INFERNIX_REAL_FAMILY_${family}_CASES)
    get_property(grouped GLOBAL PROPERTY INFERNIX_REAL_FAMILY_${family}_GROUPED)
    # Every case in exactly one group: a case left out would never run in a release.
    foreach(case IN LISTS cases)
      list(FIND grouped "${case}" at)
      if(at EQUAL -1)
        message(FATAL_ERROR "real family ${family}: the case \"${case}\" is in no group (infernix_add_real_group)")
      endif()
    endforeach()
    set(seen)
    foreach(case IN LISTS grouped)
      list(FIND cases "${case}" at)
      if(at EQUAL -1)
        message(FATAL_ERROR "real family ${family}: the group case \"${case}\" is no registered case")
      endif()
      list(FIND seen "${case}" again)
      if(NOT again EQUAL -1)
        message(FATAL_ERROR "real family ${family}: the case \"${case}\" is in two groups")
      endif()
      list(APPEND seen "${case}")
    endforeach()
    # A further artifact's pass: registered cases, each once.
    get_property(passes GLOBAL PROPERTY INFERNIX_REAL_FAMILY_${family}_PASSES)
    list(REMOVE_DUPLICATES passes)
    foreach(pass IN LISTS passes)
      get_property(pass_cases GLOBAL PROPERTY INFERNIX_REAL_FAMILY_${family}_PASS_${pass})
      set(seen)
      foreach(case IN LISTS pass_cases)
        list(FIND cases "${case}" at)
        if(at EQUAL -1)
          message(FATAL_ERROR "real family ${family}: the ${pass} case \"${case}\" is no registered case")
        endif()
        list(FIND seen "${case}" again)
        if(NOT again EQUAL -1)
          message(FATAL_ERROR "real family ${family}: the case \"${case}\" is in the ${pass} pass twice")
        endif()
        list(APPEND seen "${case}")
      endforeach()
    endforeach()
    list(REMOVE_DUPLICATES sources)
    list(REMOVE_DUPLICATES libraries)
    set(target infernix_${family}_real_cases)
    add_executable(${target} "${PROJECT_SOURCE_DIR}/tests/real_family.cpp" ${sources})
    infernix_test_includes(${target})
    target_link_libraries(${target} PRIVATE ${libraries})
  endforeach()
endfunction()

function(infernix_finish_op_families)
  get_property(families GLOBAL PROPERTY INFERNIX_OP_FAMILIES)
  list(REMOVE_DUPLICATES families)
  foreach(family IN LISTS families)
    get_property(sources GLOBAL PROPERTY INFERNIX_OP_FAMILY_${family}_SOURCES)
    get_property(libraries GLOBAL PROPERTY INFERNIX_OP_FAMILY_${family}_LIBRARIES)
    list(REMOVE_DUPLICATES sources)
    list(REMOVE_DUPLICATES libraries)
    set(target infernix_ops_${family}_test)
    add_executable(${target} "${PROJECT_SOURCE_DIR}/tests/ops/op_family.cpp" ${sources})
    infernix_test_includes(${target})
    target_link_libraries(${target} PRIVATE ${libraries})
    infernix_op_oracle_options(${target})
  endforeach()
endfunction()
