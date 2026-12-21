# A still image's Vision patches expanded from their 8-bit samples (candidates RX-87).
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/vision_patches.cu")
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/vision_rope.cu")
target_sources(infernix_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/pixtral.cu")
