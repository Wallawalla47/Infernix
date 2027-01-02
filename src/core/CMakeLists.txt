if(WIN32)
  set(INFERNIX_READ_ONLY_FILE_SOURCE read_only_file_win32.cpp)
else()
  set(INFERNIX_READ_ONLY_FILE_SOURCE read_only_file_posix.cpp)
endif()

add_library(infernix_core STATIC
  ${INFERNIX_READ_ONLY_FILE_SOURCE}
  arena.cu
  block_copy.cu
  copy_batch.cpp
  cpu_topology.cpp
  evictable_weight_pool.cu
  vmm_arena.cu
  device.cu
  content_hash.cpp
  digest.cpp
  direct_read_queue.cpp
  direct_scratch_file.cpp
  dtype.cpp
  gpu_telemetry.cpp
  host_load.cpp
  host_memory.cpp
  page_lock_limit.cpp
  timer_resolution.cpp
  host_memory_worker.cpp
  host_worker_pool.cpp
  io_priority.cpp
  launch_context.cpp
  link_probe.cu
  power_throttling.cpp
  range_batch.cu
  temporary_switches.cpp
  temporary_sibling.cpp
  vram_budget.cpp
  gdn_replay_records.cpp
  gdn_replay_promote.cu
  cyclic_kv_cache.cpp
  host_context_arena.cpp
  host_kv_arena.cpp
  kv_window_image.cpp
  paged_kv_cache.cpp
  plan_exceeded.cpp
  linear_attention_state.cpp
  layout.cpp
  tensor.cpp
  weight_view.cpp
  decode_graph.cpp
  decode_graph_gate.cu
  gpu_steps.cu
  gpu_steps_report.cpp
  clock_hold.cu
  graph_node_name.cpp
)
if(INFERNIX_PDL_SKEW)
  target_sources(infernix_core PRIVATE pdl_skew.cu)
endif()
infernix_internal_includes(infernix_core)
infernix_cuda_archive(infernix_core)
target_link_libraries(infernix_core PUBLIC infernix_cuda_runtime CUDA::nvtx3 CUDA::cuda_driver Threads::Threads)
if(WIN32)
  # DXGI: the OS video-memory budget and display outputs of the CUDA adapter (vram_budget.cpp); winmm: the timer
  # resolution (timer_resolution.cpp).
  target_link_libraries(infernix_core PRIVATE dxgi winmm)
else()
  # DXCore under WSL2: the Windows adapter's shared system memory (vram_budget.cpp).
  target_sources(infernix_core PRIVATE dxcore_adapter.cpp)
  target_link_libraries(infernix_core PRIVATE ${CMAKE_DL_LIBS})
endif()
