// --lora on a dense feed-forward whose gate/up is Q6 (the qwen3_8_27b_q6 recipe: Q6 gate/up, Q5 down): gate_proj and
// up_proj take no adapter there, down_proj does. ffn() with the down site against the composition of its Ops, bit for
// bit (linear(), silu_mul(), lora_shrink() and linear_add() with the term, each qualified against its own FP64 oracle by
// its Op test), at decode and prompt widths, in a workspace of exactly ffn_workspace_bytes(); and against the unadapted
// call, whose residual the term must move. Synthetic weights of the 27B's shapes; skips (77) without a CUDA device.

#include "infernix/ops/linear.h"
#include "infernix/ops/linear_add.h"
#include "infernix/ops/lora.h"
#include "infernix/ops/silu_mul.h"
#include "models/qwen3_5/execution/ffn.h"
#include "ops/input_projection_test_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <iostream>
#include <random>
#include <vector>

using namespace infernix;
using namespace infernix::test;
using namespace infernix::test::input_projection;
namespace ex = infernix::models::qwen3_5::execution;

namespace {

constexpr int kHidden = 5120, kIntermediate = 17408, kGateUpRows = 2 * kIntermediate, kRank = 16;

std::vector<std::uint16_t> uniform(std::size_t count, std::uint32_t seed, float bound) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-bound, bound);
    std::vector<float> values(count);
    for (float& v : values) { v = dist(rng); }
    return bf16_bits(values);
}

int run_case(const ex::DenseParameters& adapted, int tokens) {
    int failures             = 0;
    const auto hidden_bits   = bf16_bits(make_bf16_activation(kHidden, tokens, 911U + tokens));
    const auto residual_bits = bf16_bits(make_bf16_activation(kHidden, tokens, 977U + tokens));
    DeviceBuffer hidden_io   = to_device(hidden_bits);
    Tensor hidden(hidden_io.p, DType::BF16, {kHidden, tokens});

    const auto through_ffn = [&](const ex::DenseParameters& parameters) {
        DeviceBuffer io = to_device(residual_bits);
        Tensor residual(io.p, DType::BF16, {kHidden, tokens});
        DeviceArena workspace(ex::ffn_workspace_bytes(parameters, tokens, tokens));
        ex::ffn(hidden, parameters, residual, {}, workspace, {});
        cuda_synchronize();
        return from_device<std::uint16_t>(io.p, residual_bits.size());
    };
    const auto actual = through_ffn(adapted);

    const Weight& gate_up = adapted.gate_up.weight;
    const Weight& down    = adapted.down.weight;
    DeviceBuffer io       = to_device(residual_bits);
    Tensor residual(io.p, DType::BF16, {kHidden, tokens});
    const std::size_t ops_bytes =
        std::max(ops::linear_workspace_capacity_bytes(gate_up.qtype, gate_up.n, gate_up.k, adapted.gate_up.policy, tokens, tokens),
                 ops::linear_add_workspace_capacity_bytes(down.qtype, down.n, down.k, adapted.down.policy, tokens, tokens));
    DeviceArena workspace(ops_bytes + static_cast<std::size_t>(kGateUpRows + kIntermediate + kRank) * tokens * 2 + (1U << 16));
    Tensor product    = workspace.alloc(DType::BF16, {kGateUpRows, tokens});
    Tensor activation = workspace.alloc(DType::BF16, {kIntermediate, tokens});
    Tensor u          = workspace.alloc(DType::BF16, {kRank, tokens});
    {
        auto scope = workspace.scope();
        ops::linear(hidden, gate_up, product, adapted.gate_up.policy, workspace, nullptr);
    }
    ops::silu_mul(product.slice(0, 0, kIntermediate), product.slice(0, kIntermediate, kIntermediate), activation, nullptr);
    ops::lora_shrink(activation, adapted.lora_down->a, u, nullptr);
    ops::LoraAddend term = adapted.lora_down->addend;
    term.u               = u.data;
    {
        auto scope = workspace.scope();
        ops::linear_add(activation, down, residual, adapted.down.policy, workspace, nullptr, ops::LinearRoutes::Exact, &term);
    }
    cuda_synchronize();
    if (actual != from_device<std::uint16_t>(io.p, residual_bits.size())) {
        std::cerr << "T=" << tokens << ": the feed-forward's residual differs from its Ops' with the down term\n";
        ++failures;
    }
    ex::DenseParameters plain = adapted;
    plain.lora_down.reset();
    if (actual == through_ffn(plain)) {
        std::cerr << "T=" << tokens << ": the down adapter changed nothing\n";
        ++failures;
    }
    return failures;
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { return 77; }
    try {
        const auto gate_up      = quantized_weight::make_patterned_weight(QType::Q6_G64_FP16, kGateUpRows, kHidden, 31U);
        const auto down         = quantized_weight::make_patterned_weight(QType::Q5_G64_FP16, kHidden, kIntermediate, 37U);
        DeviceBuffer gate_up_io = to_device(gate_up.payload), down_io = to_device(down.payload);
        DeviceBuffer a          = to_device(uniform(static_cast<std::size_t>(kRank) * kIntermediate, 41U, 0.03F));
        DeviceBuffer b          = to_device(uniform(static_cast<std::size_t>(kHidden) * kRank, 43U, 0.05F));
        ex::DenseParameters parameters;
        parameters.gate_up = {.weight = gate_up.device_weight(gate_up_io.p)};
        parameters.down    = {.weight = down.device_weight(down_io.p)};
        if (!ops::linear_add_lora_supported(parameters.down.weight.qtype, kHidden, kIntermediate)) {
            std::cerr << "the Q5 down projection takes no adapter\n";
            return 1;
        }
        ops::LoraSite site;
        site.a                 = {a.p, kRank, kIntermediate};
        site.addend.b          = b.p;
        site.addend.rank       = kRank;
        site.addend.u_rows     = kRank;
        site.addend.segments   = 1;
        site.addend.segment[0] = {kHidden, 0, 1.5F};
        parameters.lora_down   = site;
        int failures           = 0;
        for (const int tokens : {1, 8, 33, 300, 1024}) { failures += run_case(parameters, tokens); }
        if (failures == 0) { std::cout << "PASS the Q6 feed-forward's down adapter\n"; }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Q6 feed-forward adapter test: " << error.what() << '\n';
        return 1;
    }
}
