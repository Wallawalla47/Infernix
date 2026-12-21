// Explicit opt-in: pins the entire text embedding and 28 routed expert
// banks (~49.5 GB). Compare a real two-token call to two stateful decodes.
#include "models/mistral5/execution/trunk.h"
#include "models/mistral5/program/state.h"
#include "core/decode_graph.h"
#include "infernix/ops/bf16_p12.h"
#include "infernix/ops/gdn_replay.h"
#include "real_matrix.h"

#include <cstring>

namespace {

constexpr int H = 3072, V = 262144, T = 2;

struct Trace {
    std::vector<Word> hidden;
    std::vector<float> logits;
    std::vector<Byte> state;
};

Trace run(const m::TextTrunk& model, int width, int staging_slots, DeviceContext& device, bool verify = false) {
    auto ids = t::to_device(std::vector<int>{1, 197});
    auto positions = t::to_device(std::vector<int>{0, 1});
    auto zero = t::to_device(std::vector<int>{0});
    const Tensor table(zero.p, DType::I32, {1});
    auto missing = t::to_device(std::vector<int>(512, -1));
    DeviceBuffer staging(staging_slots * 3342336);
    std::vector<ops::MoeExpertSource> sources(28);
    for (auto& source : sources) {
        source.frames = static_cast<int*>(missing.p);
        source.staging_base = static_cast<Byte*>(staging.p);
        source.staging_slots = staging_slots;
    }
    const auto layout = m::plan_state(model.config, {1, 1, 1, 0, KvCacheStorage::BFloat16});
    DeviceBuffer state(layout.bytes);
    state.fill();
    auto views = layout.bind({state.p, state.bytes});
    const auto bytes = m::trunk_workspace_bytes(model, width, 64, KvCacheStorage::BFloat16);
    WorkspaceArena work(bytes.main), expert_work(bytes.experts);
    CudaCompletionEvent ready(device), done(device);
    m::ExpertStream experts{width == 1 ? device.stream : device.transfer_stream, ready, done};
    DeviceBuffer output(H * T * 2), logits(V * T * 4);
    m::TrunkCall call{.recurrent = views.recurrent, .attention = views.attention, .residency = sources};
    if (width == 1) { call.source_slots = call.destination_slots = table; }
    DeviceBuffer data;
    GdnReplayRecords records;
    std::optional<ops::GdnReplayFoldPlan> fold;
    if (verify) {
        LayoutBuilder builder;
        const auto replay = plan_gdn_replay_records(builder, {32, 1, width, 16896, 24, 24, 128, 64, 3});
        data = DeviceBuffer(builder.finish(256));
        records = GdnReplayRecords({data.p, data.bytes}, replay);
        fold.emplace(records, views.all_layers);
        call.records = &records;
        call.source_slots = table;
    }
    DecodeGraphDefinition graph;
    DecodeGraphExecutable executable;
    for (int t0 = 0; t0 < T; t0 += width) {
        Tensor pos(static_cast<int*>(positions.p) + t0, DType::I32, {width});
        call.sparse = {.batch = {.block_tables = table, .table_rows = table, .positions = pos,
                                  .batch = 1, .width = width},
                       .index_tables = table, .index_slots = pos, .max_context = 64};
        Tensor tokens(static_cast<int*>(ids.p) + t0, DType::I32, {width});
        Tensor hidden(static_cast<Word*>(output.p) + t0 * H, DType::BF16, {H, width});
        Tensor scores(static_cast<float*>(logits.p) + t0 * V, DType::FP32, {V, width});
        const auto launch = [&] {
            m::trunk_forward(model, tokens, call, hidden, &scores, work, expert_work, device.execution_view(), experts);
        };
        if (verify) {
            graph.capture(device.stream, launch);
            executable.instantiate(graph);
            executable.launch(device.stream);
            const ops::GdnReplayFoldRow row{0, 0, width};
            fold->execute({&row, 1}, device.stream);
        } else {
            launch();
        }
    }
    device.synchronize();
    std::printf("T=%d staging %d planned %zu/%zu peak %zu/%zu\n", width, staging_slots, bytes.main,
                bytes.experts, work.peak_used(), expert_work.peak_used());
    return {t::from_device<Word>(output, H * T), t::from_device<float>(logits, V * T),
            t::from_device<Byte>(state, state.bytes)};
}

template <class T0>
void same(const std::vector<T0>& a, const std::vector<T0>& b, const char* name) {
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(T0)) != 0) { throw std::runtime_error(name); }
}

void verify(const artifact::Reader& reader, m::WeightSet set, DeviceContext& device) {
    auto plan = m::plan_trunk(reader, set);
    const auto expected = plan.device_bytes();
    // Packed BF16 matrices (the sets other than dense8) take what their escapes need, at most the plan's estimate.
    const bool packed = !plan.packed_objects.empty();
    auto trunk = m::load_trunk(reader, std::move(plan), &device);
    const auto& stats = trunk.backing.stats();
    const auto held = stats.device_capacity_bytes + trunk.converted.storage.bytes + trunk.packed.storage.bytes +
                      trunk.constants.bytes;
    check(packed ? held <= expected && held + (64ULL << 20) >= expected : held == expected,
          "device budget differs from plan");
    std::printf("loaded set %d pinned %llu device %llu\n", static_cast<int>(set),
                static_cast<unsigned long long>(stats.pinned_bytes), static_cast<unsigned long long>(expected));
    const auto prefill = run(trunk, 2, 20, device);
    const auto decode = run(trunk, 1, 3, device);
    same(prefill.state, decode.state, "GDP, index or KV state differs");
    same(prefill.hidden, decode.hidden, "hidden differs");
    same(prefill.logits, decode.logits, "logits differ");
    const auto replay = run(trunk, 2, 7, device, true);
    same(prefill.state, replay.state, "verification graph and replay state differ");
    same(prefill.hidden, replay.hidden, "verification graph hidden differs");
    same(prefill.logits, replay.logits, "verification graph logits differ");
    for (float value : prefill.logits) { check(std::isfinite(value), "non-finite logits"); }
    // Project a spread of vocabulary rows from the represented hidden
    // state. Read each physical BF16 or Q8 row without the projection Op;
    // a 12-bit packed head (the sets other than dense8) decodes to its BF16 rows first, bit for bit.
    Weight head = trunk.head;
    DeviceBuffer decoded;
    if (head.qtype == QType::BF16_P12) {
        decoded = DeviceBuffer(2ULL * head.n * H);
        Tensor rows(decoded.p, DType::BF16, {H, head.n});
        ops::bf16_p12_decode(trunk.head, rows, device.stream);
        device.synchronize();
        head.qtype = QType::BF16;
        head.qdata = decoded.p;
        head.scales = nullptr;
    }
    double worst = 0;
    for (int r : {0, 1, 127, 16384, 65535, 131071, 262143}) {
        Weight row = head;
        row.n = 1;
        const bool q8 = head.qtype == QType::Q8_G32_FP16;
        row.qdata = static_cast<const Byte*>(head.qdata) + std::size_t(r) * H * (q8 ? 1 : 2);
        if (q8) { row.scales = static_cast<const Word*>(head.scales) + std::size_t(r) * H / 32; }
        Matrix w(row);
        for (int col = 0; col < T; ++col) {
            double dot = 0, absolute = 0;
            for (int d = 0; d < H; ++d) {
                const double term = w(0, d) * t::bf16_to_f32(prefill.hidden[col * H + d]);
                dot += term;
                absolute += std::abs(term);
            }
            const double error = std::abs(dot - prefill.logits[col * V + r]);
            check(absolute > 0 && error <= absolute * H * 0x1p-24, "vocabulary projection");
            worst = std::max(worst, error / absolute);
        }
    }
    std::printf("PASS whole trunk split, 14 head dots worst normalized error %.9g\n", worst);
}

} // namespace

int main() {
    try {
        const auto* path = std::getenv("INFERNIX_TEST_MISTRAL5_FULL");
        if (!path || !*path || t::cuda_unavailable()) { return 77; }
        artifact::Reader reader(path);
        DeviceContext device;
        verify(reader, m::WeightSet::Dense8, device);
        verify(reader, m::WeightSet::Mixed8, device);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
