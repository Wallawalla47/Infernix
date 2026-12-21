// INFERNIX_TEST_MISTRAL5_ARTIFACT selects the converted Nano artifact.
// Plan every sparse layer without CUDA, check all deployed MXFP8 planes,
// and score a real first token at the mixer boundary in each weight set.
#include "models/mistral5/load/sparse_mqa.h"
#include "models/mistral5/load/mtp.h"
#include "infernix/ops/resident_moe.h"
#include "ops/offloaded_sparse_moe/cpu/mxfp4_expert.h"
#include "models/mistral5/config.h"
#include "real_matrix.h"

#include <random>
#include <string_view>

namespace {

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


void resident_oracle(const m::DraftBlock& draft, const std::vector<Word>& table, const Word* activation,
                     DeviceContext& device) {
    constexpr int H = 768, I = 4096;
    const std::vector<int> experts{511, 0, 177, 256, 7, 1, 393, 9, 214, 510};
    const auto* bank = std::get_if<ExpertBankPlanes>(&draft.experts);
    const auto* rows = std::get_if<m::DraftRows>(&draft.experts);
    const int bits = bank ? 0 : rows->up.qtype == QType::Q2_G64_FP16 ? 2 : 4;
    check(bank || ((rows->up.qtype == QType::Q2_G64_FP16 || rows->up.qtype == QType::Q4_G64_FP16) &&
                   rows->down.qtype == rows->up.qtype), "expected Q2, Q4 or packed MXFP4 MTP expert fixture");
    auto ids = t::to_device(experts);
    std::vector<Word> input(H);
    input[67] = t::f32_to_bf16(1);
    auto x = t::to_device(input);
    DeviceBuffer h(I * 10 * 2), y(H * 10 * 2);
    Tensor tmp(h.p, DType::BF16, {I, 10}), out(y.p, DType::BF16, {H, 10});
    const Tensor in(x.p, DType::BF16, {H, 1}), selected(ids.p, DType::I32, {10, 1});
    if (bank) { ops::resident_latent_experts(in, selected, *bank, activation, tmp, out, device.stream); }
    else { ops::resident_latent_experts(in, selected, rows->up, rows->down, activation, tmp, out, device.stream); }
    device.synchronize();
    const auto middle = t::from_device<Word>(h, I * 10);
    const auto actual = t::from_device<Word>(y, H * 10);
    const auto decode = [bits](const auto& codes, const auto& scales, int i) {
        const int u = (codes[i * bits / 8] >> (i * bits % 8)) & ((1 << bits) - 1);
        return static_cast<double>(u < (1 << (bits - 1)) ? u : u - (1 << bits)) * t::fp16_to_f32(scales[i / 64]);
    };
    double a = 0, b = 0, gross = 0, peak = 0;
    for (int t0 = 0; t0 < 10; ++t0) {
        const std::size_t first = std::size_t(experts[t0]) * I * H;
        const auto codes = [&](const Weight& w) {
            return t::from_device<Byte>(static_cast<const Byte*>(w.qdata) + first * bits / 8, H * I * bits / 8);
        };
        const auto scales = [&](const Weight& w) {
            return t::from_device<Word>(static_cast<const Word*>(w.scales) + first / 64, H * I / 64);
        };
        std::vector<Byte> u, d, record;
        std::vector<Word> us, ds;
        if (bank) {
            record = t::from_device<Byte>(bank->device_records + experts[t0] * bank->record_stride, bank->record_bytes);
        } else {
            u = codes(rows->up);
            d = codes(rows->down);
            us = scales(rows->up);
            ds = scales(rows->down);
        }
        const auto value = [&](bool up, int r, int j) -> double {
            if (!bank) { return up ? decode(u, us, r * H + j) : decode(d, ds, r * I + j); }
            const int groups = (up ? H : I) / 32;
            const auto* block = record.data() + (up ? 0 : bank->gate_up_bytes) + 272 * (r / 16 * groups + j / 32);
            const int packed = block[32 * ((j % 32) / 4) + 4 * (r % 8) + j % 4];
            const int code = (packed >> (4 * ((r / 8) % 2))) & 15;
            constexpr double magnitude[]{0, .5, 1, 1.5, 2, 3, 4, 6};
            return std::ldexp((code >= 8 ? -1 : 1) * magnitude[code % 8], block[256 + r % 16] - 127);
        };
        std::vector<double> values(I);
        for (int i = 0; i < I; ++i) {
            const auto word = t::f32_to_bf16(static_cast<float>(value(true, i, 67)));
            check(middle[t0 * I + i] == table[word], "MTP expert or routed activation");
            values[i] = t::bf16_to_f32(table[word]);
        }
        for (int i = 0; i < H; ++i) {
            double ref = 0;
            for (int j = 0; j < I; ++j) { ref += values[j] * value(false, i, j); }
            const double diff = ref - t::bf16_to_f32(actual[t0 * H + i]);
            a += diff * diff;
            b += ref * ref;
            gross = std::max(gross, std::abs(diff));
            peak = std::max(peak, std::abs(ref));
        }
    }
    const char* format = bank ? "MXFP4" : bits == 2 ? "Q2" : "Q4";
    std::printf("MTP %s experts L2=%.9g max=%.9g peak=%.9g\n", format, std::sqrt(a / b), gross, peak);
    check(b > 0 && std::sqrt(a / b) <= 0.0028 && gross <= 0.001 + peak * 0.004, "MTP expert projection");
}

// Trial controls. Allocate the actual bank geometry, populating only
// selected experts. Every nonzero product and partial sum is exact.
void trial_banks(const std::vector<Word>& table, const Word* activation, DeviceContext& device, bool packed) {
    constexpr std::size_t H = 768, I = 4096, size = H * I;
    const auto bytes = packed ? size / 2 : 2 * size;
    const auto scales = packed ? size / 64 * 2 : 0;
    DeviceBuffer up(512 * (bytes + scales)), down(up.bytes);
    const std::vector<int> selected{511, 16, 1, 0, 300, 17, 70, 443, 118, 267};
    std::vector<Word> input(H);
    input[234] = t::f32_to_bf16(1);
    auto x = t::to_device(input), ids = t::to_device(selected);
    DeviceBuffer middle(I * 10 * 2), output(H * 10 * 2);
    Tensor h(middle.p, DType::BF16, {4096, 10}), y(output.p, DType::BF16, {768, 10});
    const auto make = [&](const DeviceBuffer& buffer, int n, int k) {
        Weight w;
        w.n = w.shape[0] = w.padded_shape[0] = n * 512;
        w.k = w.shape[1] = w.padded_shape[1] = k;
        w.ndim = 2;
        w.qtype = packed ? QType::Q4_G64_FP16 : QType::BF16;
        w.layout = packed ? QuantLayout::RowSplit : QuantLayout::Contiguous;
        w.qdata = buffer.p;
        if (packed) {
            w.scales = static_cast<Byte*>(buffer.p) + bytes * 512;
            w.group_size = w.group = 64;
            w.scale_dtype = DType::FP16;
        }
        return w;
    };
    for (int expert : selected) {
        const int code = 1 + expert % 7;
        if (packed) {
            std::vector<Byte> words(bytes, static_cast<Byte>(0x80 | code));
            up.copy_from_host(words.data(), bytes, bytes * expert);
            std::fill(words.begin(), words.end(), 0xf3);
            down.copy_from_host(words.data(), bytes, bytes * expert);
            std::vector<Word> factors(size / 64, t::f32_to_fp16_saturated(0.125F));
            for (auto* buffer : {&up, &down}) {
                buffer->copy_from_host(factors.data(), scales, 512 * bytes + scales * expert);
            }
        } else {
            std::vector<Word> words(size, t::f32_to_bf16(code * 0.125F));
            up.copy_from_host(words.data(), bytes, bytes * expert);
            std::fill(words.begin(), words.end(), t::f32_to_bf16(0.125F));
            down.copy_from_host(words.data(), bytes, bytes * expert);
        }
    }
    ops::resident_latent_experts(Tensor(x.p, DType::BF16, {768, 1}), Tensor(ids.p, DType::I32, {10, 1}),
                                 make(up, I, H), make(down, H, I), activation, h, y, device.stream);
    device.synchronize();
    auto got = t::from_device<Word>(output, H * 10);
    for (std::size_t i = 0; i < got.size(); ++i) {
        const auto u = t::f32_to_bf16((1 + selected[i / H] % 7) * 0.125F);
        const auto expected = t::f32_to_bf16(t::bf16_to_f32(table[u]) * 512);
        check(got[i] == expected, "trial bank result");
    }
    std::printf("PASS %s trial control\n", packed ? "Q4" : "BF16");
}

// Exercise both resident bank representations against decoded FP64
// dots. Each column permutes the same ten IDs. Powers of two bound
// the first dot so that even its unrounded sum fits FP32 exactly.
void packed_trial(const std::vector<Word>& table, const Word* activation, DeviceContext& device) {
    constexpr int H = 768, I = 4096, K = 10, T = 8;
    constexpr std::size_t words = H * I, matrix = words / 32 * 17, stride = 2 * matrix;
    DeviceBuffer storage(512 * stride), up(512 * words * 2), down(up.bytes);
    ExpertBankPlanes bank;
    bank.records = bank.device_records = static_cast<const std::byte*>(storage.p);
    bank.record_bytes = bank.record_stride = stride;
    bank.gate_up_bytes = matrix;
    bank.hidden = H;
    bank.intermediate = I;
    bank.experts = 512;
    bank.gate_up_format = bank.down_format = QType::MXFP4_E2M1_G32_E8M0;
    const auto dense = [](DeviceBuffer& buffer, int rows, int cols) {
        Weight w;
        w.n = w.shape[0] = w.padded_shape[0] = rows * 512;
        w.k = w.shape[1] = w.padded_shape[1] = cols;
        w.ndim = 2;
        w.qtype = QType::BF16;
        w.layout = QuantLayout::Contiguous;
        w.qdata = buffer.p;
        return w;
    };
    std::mt19937 rng(5922);
    const int selected[K]{511, 0, 177, 256, 7, 1, 393, 9, 214, 510};
    std::vector<int> selection(T * K);
    std::vector<Word> input(H * T), expected(T * K * I);
    std::vector<double> gold(T * K * H);
    for (auto& x : input) { x = t::f32_to_bf16((static_cast<int>(rng() % 17) - 8) * 0.125F); }
    for (int index = 0; index < K; ++index) {
        const int id = selected[index];
        std::vector<Byte> record(stride);
        for (std::size_t u = 0; u < stride; u += 272) {
            for (int j = 0; j < 256; ++j) { record[u + j] = static_cast<Byte>(rng()); }
            for (int j = 256; j < 272; ++j) { record[u + j] = static_cast<Byte>(119 + rng() % 4); }
        }
        storage.copy_from_host(record.data(), stride, stride * id);
        for (bool first : {true, false}) {
            const auto* data = record.data() + (first ? 0 : matrix);
            const int n = first ? I : H, k = first ? H : I;
            std::vector<Word> weights(words);
            constexpr float e2m1[]{0, .5F, 1, 1.5F, 2, 3, 4, 6, 0, -.5F, -1, -1.5F, -2, -3, -4, -6};
            for (int r = 0; r < n; ++r) {
                for (int g = 0; g < k / 32; ++g) {
                    const auto* unit = data + (r / 16 * (k / 32) + g) * 272;
                    const int exponent = unit[256 + r % 16] - 127;
                    for (int j = 0; j < 32; ++j) {
                        const int byte = unit[32 * (j / 4) + 4 * (r % 8) + j % 4];
                        const int code = r % 16 < 8 ? byte & 15 : byte >> 4;
                        weights[r * k + 32 * g + j] = t::f32_to_bf16(std::ldexp(e2m1[code], exponent));
                    }
                }
            }
            (first ? up : down).copy_from_host(weights.data(), words * 2, words * 2 * id);
            for (int c = 0; c < T; ++c) {
                const int entry = K * c + (index + c) % K;
                selection[entry] = id;
                const auto* x = first ? input.data() + c * H : expected.data() + entry * I;
                for (int r = 0; r < n; ++r) {
                    double y = 0;
                    for (int j = 0; j < k; ++j) {
                        y += static_cast<double>(t::bf16_to_f32(weights[r * k + j])) * t::bf16_to_f32(x[j]);
                    }
                    if (first) { expected[entry * I + r] = table[t::f32_to_bf16(static_cast<float>(y))]; }
                    else { gold[entry * H + r] = y; }
                }
            }
        }
    }
    auto x = t::to_device(input), ids = t::to_device(selection);
    DeviceBuffer middle(expected.size() * 2), output(gold.size() * 2);
    double worst = 0;
    for (int width : {1, 2, 7, T}) {
        Tensor in(x.p, DType::BF16, {H, width}), map(ids.p, DType::I32, {K, width});
        Tensor h(middle.p, DType::BF16, {I, K * width}), y(output.p, DType::BF16, {H, K * width});
        if (width == 1) {
            auto invalid = bank;
            invalid.gate_up_bytes -= 272;
            bool refused = false;
            try { ops::resident_latent_experts(in, map, invalid, activation, h, y, device.stream); }
            catch (const std::invalid_argument&) { refused = true; }
            check(refused, "bad MTP record boundary");
        }
        ops::resident_latent_experts(in, map, bank, activation, h, y, device.stream);
        device.synchronize();
        auto inner = t::from_device<Word>(middle, I * K * width);
        auto result = t::from_device<Word>(output, H * K * width);
        check(std::equal(inner.begin(), inner.end(), expected.begin()), "MXFP4 draft rounded activation");
        for (int entry = 0; entry < K * width; ++entry) {
            double error = 0, norm = 0, gross = 0, peak = 0;
            for (int j = entry * H; j < (entry + 1) * H; ++j) {
                const double delta = t::bf16_to_f32(result[j]) - gold[j];
                error += delta * delta;
                norm += gold[j] * gold[j];
                gross = std::max(gross, std::abs(delta));
                peak = std::max(peak, std::abs(gold[j]));
            }
            check(norm > 0 && std::sqrt(error / norm) <= 0.0028 && gross <= 0.001 + peak * 0.004,
                  "MXFP4 draft FP64 expert");
            worst = std::max(worst, std::sqrt(error / norm));
        }
        ops::resident_latent_experts(in, map, dense(up, I, H), dense(down, H, I), activation, h, y, device.stream);
        device.synchronize();
        check(inner == t::from_device<Word>(middle, inner.size()) &&
              result == t::from_device<Word>(output, result.size()), "packed and expanded draft experts differ");
    }
    std::printf("PASS MXFP4 resident draft control worst per-entry L2=%.9g\n", worst);
}

void history(const m::DraftBlock& draft, DeviceContext& device) {
    const auto& p = draft.stem;
    std::vector<Word> table_words(65536);
    ops::offloaded_moe::mxfp4_relu2_table(16, table_words.data());
    auto lut = t::to_device(table_words);
    const auto* activation = static_cast<const Word*>(lut.p);
    resident_oracle(draft, table_words, activation, device);
    trial_banks(table_words, activation, device, true);
    trial_banks(table_words, activation, device, false);
    packed_trial(table_words, activation, device);
    constexpr int H = 3072, N = 5;
    std::vector<Word> next(H * N), prior(H * N);
    for (int i = 0; i < N; ++i) {
        next[i * H + 7 + i] = t::f32_to_bf16(1);
        prior[i * H + 2013 + i] = t::f32_to_bf16(-0.5F);
    }
    auto emb = t::to_device(next), h = t::to_device(prior);
    auto positions = t::to_device(std::vector<int>{0, 1, 2, 3, 4});
    const Tensor table(positions.p, DType::I32, {1});
    DeviceBuffer keys(64 * 256 * 2), values(keys.bytes), codes(64 * 128), scales(64 * 4);
    m::SparseMqaCache cache;
    cache.index_codes = Tensor(codes.p, DType::FP8_E4M3FN, {128, 64, 1, 1});
    cache.index_scales = Tensor(scales.p, DType::FP32, {1, 64, 1, 1});
    cache.layer.kv = {.k_pages = Tensor(keys.p, DType::BF16, {256, 64, 1, 1}),
                      .v_pages = Tensor(values.p, DType::FP16, {256, 64, 1, 1}),
                      .head_dim = 256, .num_kv_heads = 1};
    const auto clear = [&] {
        keys.fill(0x55);
        values.fill(0x55);
        codes.fill(0x55);
        scales.fill(0x55);
    };
    const auto snapshot = [&] {
        device.synchronize();
        std::vector<Byte> bytes;
        for (const auto* buf : {&keys, &values, &codes, &scales}) {
            const auto plane = t::from_device<Byte>(*buf, buf->bytes);
            bytes.insert(bytes.end(), plane.begin(), plane.end());
        }
        return bytes;
    };
    const auto bytes = m::mtp_history_workspace_bytes(p, N);
    WorkspaceArena work(bytes);
    WorkspaceArena full(m::sparse_mqa_workspace_bytes(p.attention, N, 64, KvCacheStorage::BFloat16));
    WorkspaceArena proposal(m::draft_workspace_bytes(draft, N, 64));
    DeviceBuffer stem(H * N * 2), norm(stem.bytes), result(stem.bytes);
    const auto run = [&](int start, int n, bool project, bool complete = false) {
        Tensor pos(static_cast<int*>(positions.p) + start, DType::I32, {n});
        m::SparseMqaCall call{.batch = {.block_tables = table, .table_rows = table, .positions = pos,
                                      .batch = 1, .width = n},
                              .index_tables = table, .index_slots = pos, .max_context = 64};
        Tensor e(static_cast<Word*>(emb.p) + start * H, DType::BF16, {H, n});
        Tensor x(static_cast<Word*>(h.p) + start * H, DType::BF16, {H, n});
        if (!project) {
            m::mtp_history(p, e, x, cache, call, work, device.stream);
            return;
        }
        Tensor residual(stem.p, DType::BF16, {H, n}), z(norm.p, DType::BF16, {H, n});
        Tensor y(result.p, DType::BF16, {H, n});
        if (complete) {
            m::draft_forward(draft, e, x, cache, call, activation, y, proposal, device.stream);
            return;
        }
        m::mtp_stem(p, e, x, residual, z, work, device.stream);
        m::sparse_mqa(p.attention, z, cache, call, y, full, device.stream);
    };
    clear();
    run(0, N, true);
    const auto expected = snapshot();
    const auto original = t::from_device<Word>(result, H * N);
    // The basis rows let the independent stem oracle read just two
    // columns of each projection row after the two norm casts.
    const auto ew = t::from_device<Word>(p.embedding_norm.data, H);
    const auto hw = t::from_device<Word>(p.hidden_norm.data, H);
    const auto aw = t::from_device<Word>(p.attention_norm.data, H);
    const auto raw = t::from_device<Word>(stem, H * N), z = t::from_device<Word>(norm, H * N);
    const Matrix matrix(p.stem);
    const auto round = [](double v) { return t::bf16_to_f32(t::f32_to_bf16(static_cast<float>(v))); };
    double err = 0, reference = 0;
    for (int i = 0; i < N; ++i) {
        const float a = round(round(1 / std::sqrt(1.0 / H + 1e-5)) * t::bf16_to_f32(ew[7 + i]));
        const float b = round(round(-0.5 / std::sqrt(0.25 / H + 1e-5)) * t::bf16_to_f32(hw[2013 + i]));
        double ss = 0;
        for (int d = 0; d < H; ++d) {
            const double y = a * matrix(d, 7 + i) + b * matrix(d, H + 2013 + i);
            const double value = t::bf16_to_f32(raw[i * H + d]);
            const double diff = value - y;
            err += diff * diff;
            reference += y * y;
            ss += value * value;
        }
        for (int d = 0; d < H; ++d) {
            const auto j = i * H + d;
            const auto ref = round(round(t::bf16_to_f32(raw[j]) / std::sqrt(ss / H + 1e-5)) * t::bf16_to_f32(aw[d]));
            check(t::bf16_to_f32(z[j]) == ref, "MTP norm");
        }
    }
    std::printf("MTP stem L2 %.9g history bytes %zu\n", std::sqrt(err / reference), bytes);
    check(reference > 0 && std::sqrt(err / reference) <= 0.0028, "MTP stem");
    for (int split = 0; split <= N; ++split) {
        clear();
        if (split) { run(0, split, false); }
        for (int i = split; i < N; ++i) { run(i, 1, false); }
        check(snapshot() == expected, "MTP history differs from attention");
    }
    clear();
    run(0, 2, false);
    run(2, 2, false);
    run(4, 1, true);
    check(snapshot() == expected, "ragged MTP cache");
    const auto last = t::from_device<Word>(result, H);
    check(std::equal(last.begin(), last.end(), original.begin() + 4 * H), "next draft attention");
    clear();
    run(0, N, true, true);
    check(snapshot() == expected, "proposal cache");
    const auto features = t::from_device<Word>(result, H * N);
    clear();
    run(0, 4, false);
    run(4, 1, true, true);
    check(snapshot() == expected, "history + proposal cache");
    const auto next_hidden = t::from_device<Word>(result, H);
    check(std::equal(next_hidden.begin(), next_hidden.end(), features.begin() + 4 * H), "next draft features");
    check(std::all_of(features.begin(), features.end(), [](Word v) { return std::isfinite(t::bf16_to_f32(v)); }),
          "nonfinite draft features");
    next[4 * H + 11] = 0;
    next[4 * H + 19] = t::f32_to_bf16(1);
    emb.copy_from_host(next.data(), emb.bytes);
    run(4, 1, false);
    const auto replaced = snapshot();
    check(replaced != expected, "stale rejected pair");
    clear();
    run(0, N, true);
    check(snapshot() == replaced, "replacement pair differs from replay");
    std::puts("PASS MTP history splits, next attention and replacement");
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
    const auto draft = m::bind_draft(binder, plan, text);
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
        // weights. Queued earlier conversions must drain on failure. Only
        // MXFP8 conversions (--a8-activations) read stored scales: Q8 ones
        // quantize the stored BF16 rows themselves.
        if (!plan.matrices.back().scales.empty()) {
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
        } else {
            std::puts("PASS cancellation (Q8 conversions read no stored scales)");
        }
    }
    auto converted = models::load_matrices(reader, plan, device);
    for (const auto& b : bound) {
        const auto p = m::sparse_mqa_operands(b, backing, converted);
        // The checkpoint-scaled matrices convert to Q8 at load (MXFP8 only for --a8-activations).
        check(p.qkv.qtype == (exact ? QType::BF16 : QType::Q8_G32_FP16) &&
              p.index_key.n == 132, "wrong sparse weight projection");
        (void)m::sparse_mqa_workspace_bytes(p, 16, 8192, KvCacheStorage::BFloat16);
    }
    const auto d = m::draft_operands(draft, backing, converted);
    if (device) {
        std::puts("checking the converted planes");
        for (const auto& item : plan.matrices) {
            if (item.geometry.format == QType::Q8_G32_FP16) {
                check_q8(reader, item, converted);
            } else {
                inspect_planes(reader, item, converted);
            }
        }
        first_token(m::sparse_mqa_operands(bound.front(), backing, converted), *device, exact ? "BF16" : "served");
        if (!exact) {
            std::puts("draft first token");
            first_token(d.stem.attention, *device, "draft");
            std::puts("draft history");
            history(d, *device);
        }
    }
    std::printf("converted %zu objects, %llu bytes, slot %zu bytes\n", plan.matrices.size(),
                static_cast<unsigned long long>(plan.bytes), plan.slot_bytes);
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0); // the steps' lines survive a crash
    try {
        const auto* path = std::getenv("INFERNIX_TEST_MISTRAL5_ARTIFACT");
        if (!path || !*path) { return 77; }
        artifact::Reader reader(path);
        run(reader, m::WeightSet::Exact, nullptr);
        run(reader, m::WeightSet::Mixed8, nullptr);
        run(reader, m::WeightSet::Dense8, nullptr);
        if (t::cuda_unavailable()) { return 77; }
        DeviceContext device;
        run(reader, m::WeightSet::Exact, &device);
        run(reader, m::WeightSet::Mixed8, &device);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
