# Evaluated by CTest, once per invocation. An outer campaign can already
# own the GPU. The setup fixture checks ownership before reusing its ID.
if(NOT DEFINED ENV{INFERNIX_GPU_SESSION})
  string(RANDOM LENGTH 32 session_id)
  set(ENV{INFERNIX_GPU_SESSION} "${session_id}")
endif()
