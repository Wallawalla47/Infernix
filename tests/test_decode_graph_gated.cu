// A gated graph chain (DecodeGraphDefinition::capture_gated_chain): body j > 0 runs only while every
// gate before it passed, the gate applies the host's binary64 comparison of a float with a double
// threshold, and bodies may hold programmatic dependent kernels and device copies, as the
// Qwen3.8-Flash-Next draft steps do. Replays with different values take different paths.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/gpu_steps.h"
#include "core/pdl.cuh"
#include "runtime/speculative/draft_length.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

constexpr int kSteps = 5;

bool cuda_unavailable(cudaError_t err) {
    return err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver;
}

// A step's two dependent kernels: the first marks the step, the second turns the scripted value it
// was copied into the step's confidence (a device copy between them, as a draft step has).
__global__ void mark_kernel(int* trace, int step) {
    infernix::pdl::enter();
    if (threadIdx.x == 0) { trace[step] += 1; }
}

__global__ void confidence_kernel(const float* staged, float* confidence, int step) {
    infernix::pdl::enter();
    if (threadIdx.x == 0) { confidence[step] = staged[step]; }
}

void enqueue_step(cudaStream_t stream, int* trace, const float* script, float* staged, float* confidence, int step) {
    const infernix::pdl::LaunchConfig launch{dim3(1), dim3(32), 0, stream};
    CUDA_CHECK(infernix::pdl::launch_consumer(launch, mark_kernel, trace, step));
    CUDA_CHECK(cudaMemcpyAsync(staged + step, script + step, sizeof(float), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(infernix::pdl::launch_consumer(launch, confidence_kernel, static_cast<const float*>(staged), confidence, step));
}

// The host's cut: steps run up to and including the first whose value is below the threshold, and
// at most `limit` steps (the limited gate).
std::vector<int> expected_trace(const std::vector<float>& script, double threshold, int limit = kSteps) {
    std::vector<int> out(kSteps, 0);
    for (int j = 0; j < kSteps; ++j) {
        out[j] = 1;
        if (script[j] < threshold || j + 1 >= limit) { break; }
    }
    return out;
}

} // namespace

// With --gpu-step-trace the same chains run with a note behind every step (core/gpu_steps.h).
int main(int argc, char** argv) {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(count_err) || (count_err == cudaSuccess && count == 0)) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (count_err != cudaSuccess) {
        std::cerr << "cudaGetDeviceCount failed: " << cudaGetErrorString(count_err) << '\n';
        return 1;
    }
    try {
        const bool traced = argc > 1 && std::string_view(argv[1]) == "--gpu-step-trace";
        if (traced) { infernix::gpu_steps::enable(); }
        infernix::DeviceContext device(0);
        const cudaStream_t s = device.stream;
        infernix::DeviceArena trace_memory(sizeof(int) * kSteps);
        infernix::DeviceArena floats(sizeof(float) * kSteps * 3);
        auto* trace      = static_cast<int*>(trace_memory.base());
        auto* script     = static_cast<float*>(floats.base());
        float* staged    = script + kSteps;
        float* confidence = script + 2 * kSteps;
        // log(0.5) as --spec-min-p's cut: a float rounding of it lies below the double threshold.
        const double threshold = std::log(0.5);

        infernix::DecodeGraphDefinition definition;
        definition.capture_gated_chain(
            s, kSteps, [&](std::int32_t j) { enqueue_step(s, trace, script, staged, confidence, j); },
            [&](std::int32_t j, cudaGraphConditionalHandle next) {
                infernix::launch_graph_gate(confidence + j, threshold, next, s);
            });
        infernix::DecodeGraphExecutable executable;
        executable.instantiate(definition);

        const float nan = std::numeric_limits<float>::quiet_NaN();
        std::vector<std::vector<float>> scripts{
            {0.0F, 0.0F, 0.0F, 0.0F, 0.0F},                              // every gate passes
            {-5.0F, 0.0F, 0.0F, 0.0F, 0.0F},                             // only the first step
            {0.0F, -1.0F, 0.0F, 0.0F, 0.0F},                             // two steps
            {0.0F, 0.0F, 0.0F, -2.0F, 0.0F},                             // four steps
            {nan, 0.0F, static_cast<float>(threshold), 0.0F, 0.0F},      // NaN passes; the float log(0.5) is below
            {static_cast<float>(threshold) + 1e-6F, 0.0F, 0.0F, 0.0F, -9.0F}, // just above passes
        };
        std::mt19937 rng(17);
        std::uniform_real_distribution<float> values(-1.5F, 0.0F);
        for (int i = 0; i < 64; ++i) {
            std::vector<float> random(kSteps);
            for (float& v : random) { v = values(rng); }
            scripts.push_back(random);
        }
        int failures = 0;
        for (std::size_t i = 0; i < scripts.size(); ++i) {
            CUDA_CHECK(cudaMemcpyAsync(script, scripts[i].data(), sizeof(float) * kSteps, cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemsetAsync(trace, 0, sizeof(int) * kSteps, s));
            executable.launch(s);
            std::vector<int> got(kSteps);
            CUDA_CHECK(cudaMemcpyAsync(got.data(), trace, sizeof(int) * kSteps, cudaMemcpyDeviceToHost, s));
            device.synchronize();
            if (got != expected_trace(scripts[i], threshold)) {
                std::cerr << "script " << i << ": steps run";
                for (int v : got) { std::cerr << ' ' << v; }
                std::cerr << '\n';
                ++failures;
            }
        }
        std::cout << scripts.size() << " gated chains replayed, " << failures << " mismatching\n";

        // The limited gate (a device step limit beside the threshold, as the Qwen3.5 MTP proposal
        // chain's) and a tail after the chain holding what a body may not: a copy to pinned host
        // memory of the trace. Every limit 1..kSteps against every script.
        infernix::DeviceArena limit_memory(sizeof(std::int32_t));
        auto* limit = static_cast<std::int32_t*>(limit_memory.base());
        infernix::PinnedHostBuffer host_trace(sizeof(int) * kSteps);
        infernix::DecodeGraphDefinition limited;
        limited.capture_gated_chain(
            s, kSteps, [&](std::int32_t j) { enqueue_step(s, trace, script, staged, confidence, j); },
            [&](std::int32_t j, cudaGraphConditionalHandle next) {
                infernix::launch_graph_gate(confidence + j, threshold, limit, j, next, s);
            },
            [&] {
                CUDA_CHECK(cudaMemcpyAsync(host_trace.data(), trace, sizeof(int) * kSteps, cudaMemcpyDeviceToHost, s));
            });
        infernix::DecodeGraphExecutable limited_executable;
        limited_executable.instantiate(limited);
        int limited_failures = 0;
        for (std::int32_t bound = 1; bound <= kSteps; ++bound) {
            for (std::size_t i = 0; i < scripts.size(); ++i) {
                CUDA_CHECK(cudaMemcpyAsync(script, scripts[i].data(), sizeof(float) * kSteps, cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(limit, &bound, sizeof(bound), cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemsetAsync(trace, 0, sizeof(int) * kSteps, s));
                std::fill_n(static_cast<int*>(host_trace.data()), kSteps, -1);
                limited_executable.launch(s);
                device.synchronize();
                const auto* got = static_cast<const int*>(host_trace.data());
                if (!std::equal(got, got + kSteps, expected_trace(scripts[i], threshold, bound).begin())) {
                    std::cerr << "limit " << bound << " script " << i << ": steps run";
                    for (int j = 0; j < kSteps; ++j) { std::cerr << ' ' << got[j]; }
                    std::cerr << '\n';
                    ++limited_failures;
                }
            }
        }
        std::cout << kSteps * scripts.size() << " limited chains replayed, " << limited_failures << " mismatching\n";

        // The binned-product gate (Flash-Next MTP's cumulative cut): body j + 1 runs while the product of
        // steps 0..j's bin rates is not below the threshold word, which a replay may change; the host's
        // graph_gate_product decides the expected cut. Bin edges and rates as the Flash-Next MTP rule's.
        const infernix::GraphGateBins bins{
            {-1.20397280F, -0.693147181F, -0.356674944F, -0.223143551F, -0.105360516F, -0.0512932944F, -0.0100503359F},
            {0.12F, 0.26F, 0.43F, 0.51F, 0.59F, 0.66F, 0.79F, 0.96F}};
        infernix::DeviceArena threshold_memory(sizeof(float));
        auto* threshold_word = static_cast<float*>(threshold_memory.base());
        infernix::DecodeGraphDefinition product;
        product.capture_gated_chain(
            s, kSteps, [&](std::int32_t j) { enqueue_step(s, trace, script, staged, confidence, j); },
            [&](std::int32_t j, cudaGraphConditionalHandle next) {
                infernix::launch_graph_gate_product(confidence, 1, j, bins, threshold_word, next, s);
            });
        infernix::DecodeGraphExecutable product_executable;
        product_executable.instantiate(product);
        int product_failures = 0;
        for (const float cut : {0.35F, 0.25F, 0.5F, 0.9F}) {
            for (std::size_t i = 0; i < scripts.size(); ++i) {
                CUDA_CHECK(cudaMemcpyAsync(script, scripts[i].data(), sizeof(float) * kSteps, cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(threshold_word, &cut, sizeof(cut), cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemsetAsync(trace, 0, sizeof(int) * kSteps, s));
                product_executable.launch(s);
                std::vector<int> got(kSteps);
                CUDA_CHECK(cudaMemcpyAsync(got.data(), trace, sizeof(int) * kSteps, cudaMemcpyDeviceToHost, s));
                device.synchronize();
                std::vector<int> want(kSteps, 0);
                for (int j = 0; j < kSteps; ++j) {
                    want[j] = 1;
                    if (infernix::graph_gate_product(scripts[i].data(), 1, j, bins) < cut) { break; }
                }
                if (got != want) {
                    std::cerr << "product gate " << cut << " script " << i << ": steps run";
                    for (int v : got) { std::cerr << ' ' << v; }
                    std::cerr << '\n';
                    ++product_failures;
                }
            }
        }
        std::cout << 4 * scripts.size() << " product-gated chains replayed, " << product_failures << " mismatching\n";

        // The draft-length gate (Qwen4's DSpine2 tail): gates after two and four of five steps, so a body holds one or
        // two. The steps run and the NaN left behind the last one, against graph_gate_draft_length on the host.
        infernix::DeviceArena gate_memory(sizeof(infernix::GraphGateDraftLength));
        auto* gate_words = static_cast<infernix::GraphGateDraftLength*>(gate_memory.base());
        infernix::DecodeGraphDefinition lengths;
        constexpr int kBegin[4] = {0, 2, 4, kSteps};
        lengths.capture_gated_chain(
            s, 3,
            [&](std::int32_t j) {
                for (int step = kBegin[j]; step < kBegin[j + 1]; ++step) {
                    enqueue_step(s, trace, script, staged, confidence, step);
                }
            },
            [&](std::int32_t j, cudaGraphConditionalHandle next) {
                infernix::launch_graph_gate_draft_length(confidence, kBegin[j + 1], kSteps, gate_words, next, s);
            });
        infernix::DecodeGraphExecutable length_executable;
        length_executable.instantiate(lengths);
        int length_failures = 0, length_chains = 0;
        std::vector<int> stops(kSteps + 1, 0);
        std::vector<std::vector<float>> probabilities;
        std::mt19937 draws(7);
        std::uniform_real_distribution<float> unit(0.0F, 1.0F);
        for (int i = 0; i < 64; ++i) {
            std::vector<float> row(kSteps);
            for (float& p : row) { p = i % 2 == 0 ? unit(draws) : 1.0F - 0.2F * unit(draws); }
            if (i == 10) { row[1] = std::numeric_limits<float>::quiet_NaN(); }
            if (i == 11) { row[0] = 1.0F; } // the last decile's upper edge
            probabilities.push_back(row);
        }
        for (const float onward : {0.5F, 0.8F, 1.0F}) {
            infernix::GraphGateDraftLength gate{};
            for (int i = 0; i < infernix::GraphGateDraftLength::kBins; ++i) {
                gate.accept[i] = (static_cast<float>(i) + 0.5F) / infernix::GraphGateDraftLength::kBins;
            }
            gate.onward = onward;
            gate.round  = 1.27F;
            gate.step   = 0.0145F;
            gate.column = 0.09F;
            for (const std::vector<float>& row : probabilities) {
                CUDA_CHECK(cudaMemcpyAsync(script, row.data(), sizeof(float) * kSteps, cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(gate_words, &gate, sizeof(gate), cudaMemcpyHostToDevice, s));
                CUDA_CHECK(cudaMemsetAsync(trace, 0, sizeof(int) * kSteps, s));
                CUDA_CHECK(cudaMemsetAsync(confidence, 0, sizeof(float) * kSteps, s));
                length_executable.launch(s);
                std::vector<int> got(kSteps);
                std::vector<float> left(kSteps);
                CUDA_CHECK(cudaMemcpyAsync(got.data(), trace, sizeof(int) * kSteps, cudaMemcpyDeviceToHost, s));
                CUDA_CHECK(cudaMemcpyAsync(left.data(), confidence, sizeof(float) * kSteps, cudaMemcpyDeviceToHost, s));
                device.synchronize();
                int made = kBegin[1];
                while (made < kSteps && infernix::graph_gate_draft_length(row.data(), made, kSteps, gate)) {
                    made = made == kBegin[1] ? kBegin[2] : kSteps;
                }
                bool ok = made == kSteps || std::isnan(left[made]);
                for (int step = 0; step < kSteps; ++step) {
                    ok = ok && got[step] == (step < made ? 1 : 0);
                    if (step < made && !std::isnan(row[step])) { ok = ok && left[step] == row[step]; }
                }
                ++length_chains;
                ++stops[made];
                if (!ok) {
                    std::cerr << "length gate, onward " << onward << ", want " << made << " steps: steps run";
                    for (int v : got) { std::cerr << ' ' << v; }
                    std::cerr << '\n';
                    ++length_failures;
                }
            }
        }
        std::cout << length_chains << " length-gated chains replayed (" << stops[2] << " stopped after 2 steps, "
                  << stops[4] << " after 4, " << stops[5] << " ran 5), " << length_failures << " mismatching\n";
        // The rule against the policy it serves (calibrated_draft_length, in binary64): a tail that may expect every
        // later draft to be accepted, at no cost a step, stops only where the whole block's length would be no longer.
        {
            using infernix::runtime::speculative::calibrated_draft_length;
            using infernix::runtime::speculative::DraftCalibration;
            int stopped = 0, went_on = 0;
            for (int i = 0; i < 20000; ++i) {
                constexpr int kBlock = 7;
                DraftCalibration calibration;
                infernix::GraphGateDraftLength gate{};
                for (std::size_t b = 0; b < DraftCalibration::kBins; ++b) {
                    calibration.accept[b] = unit(draws);
                    gate.accept[b]        = static_cast<float>(calibration.accept[b]);
                }
                gate.onward = 1.0F;
                gate.round  = 1.37F;
                gate.column = 0.05F + 0.3F * unit(draws);
                std::vector<float> row(kBlock);
                for (float& p : row) { p = unit(draws); }
                const int whole = calibrated_draft_length(calibration, row, kBlock, gate.column, gate.round - 1.0F);
                for (int done = 1; done < kBlock; ++done) {
                    const bool go = infernix::graph_gate_draft_length(row.data(), done, kBlock, gate);
                    (go ? went_on : stopped) += 1;
                    if (!go && whole > done) {
                        std::cerr << "the length gate stops after " << done << " of " << whole << " drafts\n";
                        ++length_failures;
                    }
                }
            }
            std::cout << "length rule: " << stopped << " stops and " << went_on << " continuations\n";
            if (stopped < 1000 || went_on < 1000) { ++length_failures; }
        }
        if (stops[2] == 0 || stops[4] == 0 || stops[5] == 0) {
            std::cerr << "the length gate's cases do not reach every stop\n";
            ++length_failures;
        }
        // Traced: every step is noted, also of the chains that stopped early (the last notes come a moment after the stream).
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        while (!infernix::gpu_steps::unfinished().empty() && std::chrono::steady_clock::now() < until) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const std::vector<std::string> open = infernix::gpu_steps::unfinished();
        for (const std::string& line : open) { std::cerr << "never noted: " << line << '\n'; }
        std::cout << (traced ? "traced\n" : "");
        return failures == 0 && limited_failures == 0 && product_failures == 0 && length_failures == 0 && open.empty() ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "gated decode graph test failed: " << error.what() << '\n';
        return 1;
    }
}
