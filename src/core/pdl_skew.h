#pragma once

// The PDL skew build (CMake INFERNIX_PDL_SKEW, tests only; candidates LE-12; docs/maintainer/op-development.md, "The
// PDL skew test build"). It changes no device code, only when the captured kernels start, so it tests exactly the
// normal build's kernels: any device-side change (even a delay after the wait) changes how the compiler schedules the
// code before the wait.

#include <cuda_runtime.h>

namespace infernix::pdl {

// Skews one captured graph's own nodes before it is instantiated:
// - each programmatic edge releases its dependent once every block of its producer has begun
//   (cudaGraphKernelNodePortLaunchCompletion) rather than at the producer's trigger or exit, so the dependent runs
//   its code before the wait while the producer has not yet written its outputs;
// - each producer of such an edge that itself waits (a kernel some capture launched as a dependent) gets one more
//   programmatic predecessor: a delay kernel with the producer's own predecessors, which waits for them and then
//   spins. The producer's wait then returns INFERNIX_PDL_SKEW_DELAY_NS (default 20000; 0: no delay kernels) after
//   its inputs are ready, so it writes late even when it writes at once.
// INFERNIX_PDL_SKEW_EARLY=0 leaves the graph as captured (the normal build's timing for the selected kernels), and
// INFERNIX_PDL_SKEW_LOG=1 prints each graph's counts. A conditional node's bodies are graphs of their own: with
// conditional_bodies_listed the caller skews each of them itself; otherwise a graph holding a conditional or child
// graph node is refused, since its bodies would run unskewed.
void skew_graph(cudaGraph_t graph, bool conditional_bodies_listed = false);

} // namespace infernix::pdl
