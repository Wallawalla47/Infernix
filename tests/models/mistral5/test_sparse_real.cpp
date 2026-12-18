// INFERNIX_TEST_MISTRAL5_ARTIFACT selects the converted Nano artifact.
// Plan every sparse layer without CUDA, check all deployed MXFP8 planes,
// and score a real first token at the mixer boundary in each weight set.
#include "models/mistral5/load/sparse_mqa.h"
#include "models/mistral5/config.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using namespace infernix;
namespace m = infernix::models::mistral5;
namespace t = infernix::test;
using Word = std::uint16_t;
using Byte = std::uint8_t;

void check(bool ok, const char* what) {
    if (!ok) { throw std::runtime_error(what); }
}

Byte encode(float x) {
    int e;
    const double fraction = std::frexp(std::abs(static_cast<double>(x)), &e);
    const int binade = std::max(e - 1, -6);
    const int sig = static_cast<int>(std::nearbyint(std::ldexp(fraction, e - binade + 3)));
    return static_cast<Byte>(std::min(126, 8 * (binade + 6) + sig) | (std::signbit(x) ? 128 : 0));
}

void inspect_planes(const artifact::Reader& reader, const models::LoadMatrix& item,
                    const models::LoadedMatrices& loaded) {
    const auto& g = item.geometry;
    const auto* data = loaded.parents.at(item.object.index).device;
    const auto codes = t::from_device<Byte>(data, g.elements);
    const auto scales = t::from_device<Byte>(data + g.scale_offset, g.elements / 32);
    std::vector<Word> source(g.elements);
    reader.read_into(reader.directory().tensor(item.object).offset, std::as_writable_bytes(std::span(source)));
    std::vector<Word> aux(g.elements / 32);
    std::size_t first = 0;
    for (const auto& part : item.scales) {
        reader.read_into(reader.directory().tensor(part.object).offset + 2 * part.begin,
                         std::as_writable_bytes(std::span(aux).subspan(first, part.end - part.begin)));
        first += part.end - part.begin;
    }
    check(first == aux.size(), "scale coverage");
    const auto groups = g.shape[1] / 32;
    for (std::size_t i = 0; i < aux.size(); ++i) {
        const auto row = i / groups;
        const auto at = (row / 16 * groups + i % groups) * 16 + row % 16;
        check(scales[at] * 128 == aux[i], "wrong stored exponent");
        const float s = t::bf16_to_f32(aux[i]);
        for (int j = 0; j < 32; ++j) {
            const auto d = i * 32 + j;
            check(codes[d] == encode(t::bf16_to_f32(source[d]) / s), "wrong MXFP8 code");
        }
    }
}

struct Matrix {
    int k;
    QType type;
    std::vector<Word> bf16, half;
    std::vector<Byte> codes, scales;

    explicit Matrix(const Weight& w) : k(w.k), type(w.qtype) {
        const auto n = static_cast<std::size_t>(w.n) * k;
        if (type == QType::BF16) { bf16 = t::from_device<Word>(w.qdata, n); }
        else {
            codes = t::from_device<Byte>(w.qdata, n);
            if (type == QType::FP8_E4M3FN_G32_E8M0) { scales = t::from_device<Byte>(w.scales, n / 32); }
            else {
                check(type == QType::Q8_G32_FP16, "test requires the BF16 or Q8 draft projection fixture");
                half = t::from_device<Word>(w.scales, n / 32);
            }
        }
    }

    double operator()(int row, int d) const {
        const auto at = row * k + d;
        if (!bf16.empty()) { return t::bf16_to_f32(bf16[at]); }
        const int code = codes[at];
        if (!half.empty()) { return (code >= 128 ? code - 256 : code) * t::fp16_to_f32(half[at / 32]); }
        const int e = (code >> 3) & 15;
        const int s = scales[(row / 16 * (k / 32) + d / 32) * 16 + row % 16];
        const double v = std::ldexp((e ? 8 : 0) + (code & 7), std::max(1, e) - 10 + s - 127);
        return code & 128 ? -v : v;
    }
};

// Position zero attends only to itself, so the output is Wo times
// 16 copies of V, including V's BF16 projection and FP16 cache casts.
void first_token(const m::SparseMqaOperands& p, DeviceContext& device, const char* label) {
    constexpr int H = 3072;
    std::vector<Word> input(H);
    input[37] = t::f32_to_bf16(1);
    auto x = t::to_device(input);
    auto zero = t::to_device(std::vector<int>{0});
    const Tensor index(zero.p, DType::I32, {1});
    m::SparseMqaCall call{.batch = {.block_tables = index, .table_rows = index, .positions = index,
                                    .batch = 1, .width = 1},
                          .index_tables = index, .index_slots = index, .max_context = 64};
    DeviceBuffer keys(64 * 256 * 2), values(keys.bytes), codes(64 * 128), scales(64 * 4), result(H * 2);
    m::SparseMqaCache cache;
    cache.index_codes = Tensor(codes.p, DType::FP8_E4M3FN, {128, 64, 1, 1});
    cache.index_scales = Tensor(scales.p, DType::FP32, {1, 64, 1, 1});
    cache.layer.kv = {.k_pages = Tensor(keys.p, DType::BF16, {256, 64, 1, 1}),
                      .v_pages = Tensor(values.p, DType::FP16, {256, 64, 1, 1}),
                      .head_dim = 256, .num_kv_heads = 1};
    WorkspaceArena work(m::sparse_mqa_workspace_bytes(p, 1, 64, KvCacheStorage::BFloat16));
    Tensor out(result.p, DType::BF16, {H, 1});
    m::sparse_mqa(p, Tensor(x.p, DType::BF16, {H, 1}), cache, call, out, work, device.stream);
    device.synchronize();
    const auto got = t::from_device<Word>(result, H);
    const Matrix parent(p.qkv), output(p.output);
    double v[256];
    for (int d = 0; d < 256; ++d) {
        const float x0 = t::bf16_to_f32(t::f32_to_bf16(static_cast<float>(parent(4352 + d, 37))));
        v[d] = t::fp16_to_f32(t::f32_to_fp16_saturated(x0));
    }
    double error = 0, norm = 0, max_error = 0, max_ref = 0;
    for (int i = 0; i < H; ++i) {
        double ref = 0;
        for (int d = 0; d < 4096; ++d) { ref += output(i, d) * v[d % 256]; }
        const double diff = t::bf16_to_f32(got[i]) - ref;
        max_error = std::max(max_error, std::abs(diff));
        max_ref = std::max(max_ref, std::abs(ref));
        error += diff * diff;
        norm += ref * ref;
    }
    std::printf("%s L2=%.9g max=%.9g peak=%.9g\n", label, std::sqrt(error / norm), max_error, max_ref);
    check(norm > 0 && std::sqrt(error / norm) <= 0.0028 && max_error <= 0.001 + 0.0027 * max_ref,
          "first-token oracle");
}


void run(const artifact::Reader& reader, m::WeightSet set, DeviceContext* device) {
    artifact::Binder binder(reader);
    models::LoadMatrixPlan plan;
    const auto& cfg = reader.directory().components.at("text").config;
    const auto text = m::parse_text_config(cfg);
    std::vector<m::SparseMqaBinding> bound;
    for (const auto& block : text.blocks) {
        if (block.mixer == m::Mixer::SparseMqa) {
            bound.push_back(m::bind_sparse_mqa(binder, plan, block.index, set));
        }
    }
    check(bound.size() == 8, "wrong sparse block count");
    (void)m::parse_mtp_config(reader.directory().components.at("mtp").config, cfg);
    const auto draft = m::bind_sparse_mqa(binder, plan, std::nullopt, set);
    auto direct = std::move(binder).finish();
    const bool exact = set == m::WeightSet::Exact;
    check(plan.matrices.size() == (exact ? 0 : 24) && plan.slot_bytes <= (16u << 20) &&
              !direct.transient_capacity_bytes, "conversion budget");
    auto backing = device ? artifact::materialize(reader, std::move(direct), *device)
                          : artifact::materialize_geometry(reader, std::move(direct));
    if (device && !plan.matrices.empty()) {
        std::stop_source stop;
        stop.request_stop();
        bool rejected = false;
        try { (void)models::load_matrices(reader, plan, device, stop.get_token()); }
        catch (const std::runtime_error&) { rejected = true; }
        check(rejected, "ignored cancellation");

        // Keep all lengths legal but point the final scale plane at BF16
        // weights. Queued earlier conversions must drain on failure.
        auto broken = plan;
        auto& last = broken.matrices.back();
        last.scales.front().object = last.object;
        rejected = false;
        try { (void)models::load_matrices(reader, broken, device); }
        catch (const artifact::ArtifactError& e) {
            rejected = std::string_view(e.what()).find("invalid weights or scales") != std::string_view::npos;
        }
        check(rejected, "accepted corrupted stored scales");
        std::puts("PASS cancellation and wrong final scale source");
    }
    auto converted = models::load_matrices(reader, plan, device);
    for (const auto& b : bound) {
        const auto p = m::sparse_mqa_operands(b, backing, converted);
        check(p.qkv.qtype == (exact ? QType::BF16 : QType::FP8_E4M3FN_G32_E8M0) &&
              p.index_key.n == 132, "wrong sparse weight projection");
        (void)m::sparse_mqa_workspace_bytes(p, 16, 8192, KvCacheStorage::BFloat16);
    }
    const auto d = m::sparse_mqa_operands(draft, backing, converted);
    if (device) {
        for (const auto& item : plan.matrices) { inspect_planes(reader, item, converted); }
        first_token(m::sparse_mqa_operands(bound.front(), backing, converted), *device, exact ? "BF16" : "served");
        if (!exact) { first_token(d, *device, "draft"); }
    }
    std::printf("converted %zu objects, %llu bytes, slot %zu bytes\n", plan.matrices.size(),
                static_cast<unsigned long long>(plan.bytes), plan.slot_bytes);
}

} // namespace

int main() {
    try {
        const auto* path = std::getenv("INFERNIX_TEST_MISTRAL5_ARTIFACT");
        if (!path || !*path) { return 77; }
        artifact::Reader reader(path);
        run(reader, m::WeightSet::Exact, nullptr);
        run(reader, m::WeightSet::Served, nullptr);
        run(reader, m::WeightSet::Default, nullptr);
        if (t::cuda_unavailable()) { return 77; }
        DeviceContext device;
        run(reader, m::WeightSet::Exact, &device);
        run(reader, m::WeightSet::Served, &device);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
