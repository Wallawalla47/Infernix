# bench_io.h: strict parsing, staged output files, alias checks and the writer lock shared by the benchmarks.
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/common)
include(cmake/InfernixBenchmarks.cmake)
include(ops/benchmarks.cmake)
include(inference/benchmarks.cmake)
include(decode_quality/benchmarks.cmake)
include(context_cost/benchmarks.cmake)
include(models/qwen3_5/benchmarks.cmake)
include(text/benchmarks.cmake)
