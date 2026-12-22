// Real Nano prefix M-M-M through the two reads at the first sparse block.
// Reproducible prefill vs four stateful decode calls on the same tokens.
#include "models/mistral5/execution/block.h"
#include "models/mistral5/execution/trunk.h"
#include "models/mistral5/program/state.h"
#include "models/mistral5/load/gdp.h"
#include "models/mistral5/load/ffn.h"
#include "core/paged_kv_storage.h"
#include "real_matrix.h"

#include <array>
#include <cstring>

namespace {

constexpr int H = 3072, C = 16896, S = 24 * 64 * 128, T = 4;
constexpr auto invariant = ops::LinearPolicy::A16ColumnInvariant;

struct Prefix {
    std::array<m::GdpOperands, 3> gdp;
    std::array<m::FfnOperands, 2> ffn;
    std::array<m::WideBlock, 4> blocks;
};

struct Trace {
    std::vector<Word> streams, main, shortcut, history;
    std::vector<float> state;
};

Trace forward(const Prefix& p, const DeviceBuffer& input, int width, DeviceContext& device) {
    DeviceBuffer state(3 * S * 4), history(3 * C * 3 * 2);
    state.fill();
    history.fill();
    DeviceBuffer streams(3 * H * T * 2), main(H * T * 2), shortcut(H * T * 2), mixer(H * width * 2);
    auto zero = t::to_device(std::vector<int>{0});
    const Tensor slot(zero.p, DType::I32, {1});
    const auto stream = device.stream;
    const auto view = [&](const DeviceBuffer& buffer, int col, int rows) {
        return Tensor(static_cast<Word*>(buffer.p) + col * rows, DType::BF16, {rows, width});
    };
    std::size_t bytes = 0;
    for (const auto& g : p.gdp) { bytes = std::max(bytes, m::gdp_workspace_bytes(g, width)); }
    for (const auto& f : p.ffn) { bytes = std::max(bytes, m::finish_block_workspace_bytes(&f, width)); }
    WorkspaceArena work(bytes);
    for (int col = 0; col < T; col += width) {
        auto y = view(streams, col, 3 * H);
        auto x = view(main, col, H);
        auto update = view(mixer, 0, H);
        m::expand_streams(view(input, col, H), y, m::block_reads(p.blocks[0], x), stream);
        for (int i = 0; i < 3; ++i) {
            m::GdpState layer{
                Tensor(static_cast<Word*>(history.p) + i * C * 3, DType::BF16, {C, 3}),
                Tensor(static_cast<float*>(state.p) + i * S, DType::FP32, {128, 64, 24})};
            if (width == 1) {
                m::gdp_decode(p.gdp[i], x, layer, slot, slot, update, work, device.execution_view());
            } else {
                m::gdp_sequence(p.gdp[i], x, layer, layer, update, work, device.execution_view());
            }
            const auto next = m::block_reads(p.blocks[i + 1], x, i == 2 ? view(shortcut, col, H) : Tensor{});
            m::finish_block(p.blocks[i], i < 2 ? &p.ffn[i] : nullptr, y, update, nullptr, next, work, stream);
        }
    }
    device.synchronize();
    std::printf("prefix width %d peak %zu planned %zu\n", width, work.peak_used(), bytes);
    return {t::from_device<Word>(streams, 3 * H * T), t::from_device<Word>(main, H * T),
            t::from_device<Word>(shortcut, H * T), t::from_device<Word>(history, 9 * C),
            t::from_device<float>(state, 3 * S)};
}

// Decode the next reader's logits and RMS weight directly from the file,
// independently of the folded host parameters.
void verify_read(artifact::Binder& binder, const Trace& trace, bool shortcut) {
    const auto values = [&](const char* name, std::uint64_t count) {
        const auto b = binder.parameter(std::string("text/blocks/3/") + name, {count}, artifact::Residency::Values);
        const auto v = binder.values(b.binding, QType::BF16);
        std::vector<Word> out(count);
        std::memcpy(out.data(), v.data.data(), count * 2);
        return out;
    };
    const auto r = values(shortcut ? "moe/reader" : "attention_connection/read", 3);
    const auto w = values(shortcut ? "moe/pre_norm" : "attention_norm", H);
    const auto round = [](double v) { return t::bf16_to_f32(t::f32_to_bf16(static_cast<float>(v))); };
    double a[3];
    for (int s = 0; s < 3; ++s) { a[s] = round(1 / (1 + std::exp(-static_cast<double>(t::bf16_to_f32(r[s]))))); }
    double err = 0, norm = 0, max_error = 0, peak = 0;
    const auto& got = shortcut ? trace.shortcut : trace.main;
    for (int col = 0; col < T; ++col) {
        std::vector<double> z(H);
        double ss = 0;
        for (int d = 0; d < H; ++d) {
            for (int s = 0; s < 3; ++s) { z[d] += a[s] * t::bf16_to_f32(trace.streams[(col * 3 + s) * H + d]); }
            z[d] = round(z[d]);
            ss += z[d] * z[d];
        }
        for (int d = 0; d < H; ++d) {
            const double ref = t::bf16_to_f32(w[d]) * round(z[d] / std::sqrt(ss / H + 1e-5));
            const double diff = t::bf16_to_f32(got[col * H + d]) - ref;
            err += diff * diff;
            norm += ref * ref;
            max_error = std::max(max_error, std::abs(diff));
            peak = std::max(peak, std::abs(ref));
        }
    }
    std::printf("shortcut=%d L2=%.9g max=%.9g peak=%.9g\n", shortcut, std::sqrt(err / norm), max_error, peak);
    check(norm > 0 && std::sqrt(err / norm) <= 0.0028 && max_error <= 0.001 + 0.005 * peak, "next read oracle");
}

void exercise(const artifact::Reader& reader, m::WeightSet set, DeviceContext& device) {
    artifact::Binder binder(reader);
    models::LoadMatrixPlan plan;
    const auto cfg = m::parse_text_config(reader.directory().components.at("text").config);
    std::vector<m::GdpConstants> host(3);
    std::array<m::GdpBinding, 3> g;
    std::array<m::FfnBinding, 2> f;
    std::vector<m::WideBlockBinding> w;
    for (const auto& block : cfg.blocks) { w.push_back(m::bind_wide_block(binder, block, cfg)); }
    const auto final = m::bind_readout(binder);
    for (int i = 0; i < 3; ++i) {
        check(cfg.blocks[i].mixer == m::Mixer::Gdp && cfg.blocks[i].ffn == (i < 2 ? m::Ffn::Dense : m::Ffn::None),
              "expected Nano prefix");
        g[i] = m::bind_gdp(binder, plan, i, set, cfg.norm_eps, host[i]);
        if (i < 2) { f[i] = m::bind_ffn(binder, plan, cfg.blocks[i], set, cfg.relu2_clamp); }
    }
    const auto embeddings = binder.parameter("text/token_embedding", {cfg.vocab_size, H},
                                             artifact::Residency::Values, QType::BF16);
    check(embeddings.binding.parts.size() == 1, "embedding fixture");
    const auto& part = embeddings.binding.parts.front();
    const auto base = reader.directory().tensor(part.object).offset + part.begin * 2;
    constexpr int ids[T] = {1, 197, 1239, 65081};
    std::vector<Word> tokens(T * H);
    for (int i = 0; i < T; ++i) {
        reader.read_into(base + 2 * H * ids[i], std::as_writable_bytes(std::span(tokens).subspan(i * H, H)));
    }
    auto x = t::to_device(tokens);
    auto backing = artifact::materialize(reader, std::move(binder).finish(), device);
    auto converted = models::load_matrices(reader, plan, &device);
    DeviceBuffer constants(sizeof(m::GdpConstants) * 3);
    constants.copy_from_host(host.data(), constants.bytes);
    Prefix p;
    for (int i = 0; i < 3; ++i) {
        p.gdp[i] = m::gdp_operands(g[i], backing, converted, static_cast<m::GdpConstants*>(constants.p) + i);
        p.gdp[i].policy = invariant;
        if (i < 2) {
            p.ffn[i] = m::ffn_operands(f[i], backing, converted);
            p.ffn[i].policy = invariant;
        }
    }
    for (std::size_t i = 0; i < w.size(); ++i) {
        auto block = m::wide_block(w[i], backing);
        check(block.shortcut.has_value() == (cfg.blocks[i].ffn == m::Ffn::Moe), "shortcut presence");
        if (i < p.blocks.size()) { p.blocks[i] = block; }
    }
    (void)m::wide_read(final, backing);
    const auto prefill = forward(p, x, T, device);
    const auto decode = forward(p, x, 1, device);
    check(prefill.history == decode.history && prefill.state == decode.state, "prefix split state");
    check(prefill.streams == decode.streams && prefill.main == decode.main && prefill.shortcut == decode.shortcut,
          "prefix split streams or reads");
    artifact::Binder oracle(reader);
    verify_read(oracle, prefill, false);
    verify_read(oracle, prefill, true);
    p.blocks[0].attention.write = {};
    check(forward(p, x, T, device).main != prefill.main, "missing first write escaped");
    std::printf("PASS prefix converted %zu, %zu blocks, split and mutation\n", plan.matrices.size(), w.size());
}

void state_sizes(const m::TextConfig& cfg) {
    using K = KvCacheStorage;
    struct Case { K type; std::size_t row_bytes; };
    constexpr Case cases[] = {{K::BFloat16, 1024}, {K::Bf16Packed, 784}, {K::Int8Group64, 528},
                              {K::Fp8E4M3Row256, 516}, {K::Fp8Blocked, 528}, {K::Nvfp4Group16, 288},
                              {K::Fp8KeyNvfp4Value, 402}, {K::Q4KeyVq2Value, 196}};
    for (const auto& c : cases) {
        // Three main pages and a distinct one-page draft pool. Two
        // independent slots. The single-byte scales can leave alignment gaps.
        const auto layout = m::plan_state(cfg, {2, 2, 3, 1, c.type});
        const auto payload = (c.row_bytes + 132) * 8 * 3 * 64;
        check(layout.main.payload_bytes() == payload && layout.draft->payload_bytes() == 1156 * 64,
              "physical capacity");
        const bool window = kv_storage_has_exact_window(c.type); // k4v2, nvfp4 and k8v4
        const std::size_t side = window ? 8 * 2 * 1088 * (512 + 16 + 8) : 0;
        const auto minimum = payload + 1156 * 64 + 32 * 2 * (S * 4 + C * 3 * 2) + side;
        check(layout.bytes >= minimum && layout.bytes < minimum + layout.main.planes.size() * 256,
              "state budget");
        check(layout.flag_bytes == (c.type == K::Bf16Packed ? 8 : 0), "packed flag budget");
        AddressReservation space(layout.bytes);
        int flags[2]{};
        Tensor slots(space.data(), DType::I32, {2});
        const auto views = layout.bind({space.data(), layout.bytes}, slots, flags);
        check(views.recurrent.size() == 32 && views.attention.size() == 8 && views.draft.has_value(),
              "state block count");
        for (const auto& a : views.attention) {
            check(a.index_codes.ne[3] == 3 && a.layer.kv.window.present() == window &&
                  bool(a.blocked.data) == (c.type == K::Fp8Blocked) &&
                  bool(a.layer.kv.unpackable) == (c.type == K::Bf16Packed),
                  "codec side planes");
        }
        const auto end = window ? layout.windows.back().tags.region : layout.draft->planes.back().storage.region;
        bool rejected = false;
        try { (void)layout.bind({space.data(), end.offset + end.bytes - 1}, slots, flags); }
        catch (const std::invalid_argument&) { rejected = true; }
        check(rejected, "accepted truncated final plane");
    }
    std::puts("PASS nine cache layouts, draft and truncated plane");
}

void geometry(const artifact::Reader& reader, m::WeightSet set) {
    auto plan = m::plan_trunk(reader, set);
    const auto bytes = plan.device_bytes();
    const auto pinned = plan.direct.pinned_capacity_bytes;
    const auto count = plan.converted.matrices.size();
    check(count == (set == m::WeightSet::Dense8 ? 209 : set == m::WeightSet::Mixed8 ? 88 : 0),
          "conversion coverage");
    const auto encoded = plan.converted.bytes;
    // The sets other than dense8 pack the BF16 head to 12 bits at load (bf16_p12), unless the packing is switched off.
    const bool packed_head = std::find(plan.packed_objects.begin(), plan.packed_objects.end(), plan.head) !=
                             plan.packed_objects.end();
    const auto packed_bytes = plan.packed_bytes; // the plan's bound on the packed matrices' device bytes
    const auto trunk = m::load_trunk(reader, std::move(plan), nullptr);
    if (set == m::WeightSet::Dense8) { state_sizes(trunk.config); }
    check(trunk.layers.size() == 40 && trunk.embedding.n == 262144 && trunk.head.n == 262144, "trunk geometry");
    check(trunk.head.qtype == (set == m::WeightSet::Dense8 ? QType::Q8_G32_FP16
                               : packed_head                 ? QType::BF16_P12
                                                             : QType::BF16),
          "head type");
    check(trunk.converted.prefixes.size() == (set == m::WeightSet::Dense8 ? 28 : 0), "mixed parents");
    std::uint64_t records = 0;
    for (const auto& layer : trunk.layers) {
        if (!layer.bank) { continue; }
        const auto& bank = *layer.bank;
        check(bank.device_records && bank.record_bytes == 3342336 && bank.experts == 512, "expert bank");
        records += bank.record_stride * bank.experts;
    }
    check(records == 28ULL * 512 * 3342336 && pinned == records + 262144ULL * H * 2, "pinned budget");
    check(bytes == trunk.backing.stats().device_capacity_bytes + encoded + packed_bytes +
                   trunk.config.blocks_of(m::Mixer::Gdp) * sizeof(m::GdpConstants) + 131072, "device budget");
    const auto workspace = m::trunk_workspace_bytes(trunk, 16, 8192, KvCacheStorage::BFloat16);
    std::printf("trunk set %d conversions %zu device %llu pinned %llu scratch %zu\n", static_cast<int>(set),
                count, static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(pinned),
                workspace.main + workspace.experts);
}

} // namespace

int main() {
    try {
        const auto* path = std::getenv("INFERNIX_TEST_MISTRAL5_ARTIFACT");
        if (!path || !*path || t::cuda_unavailable()) { return 77; }
        artifact::Reader reader(path);
        for (const auto set : {m::WeightSet::Exact, m::WeightSet::Mixed8, m::WeightSet::Dense8}) {
            geometry(reader, set);
        }
        DeviceContext device;
        exercise(reader, m::WeightSet::Dense8, device);
        exercise(reader, m::WeightSet::Mixed8, device);
        exercise(reader, m::WeightSet::Exact, device);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
