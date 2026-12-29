// Low-rank expert terms (MoeExpertSource::lora) through moe_experts, for every kind of bank and every route of the experts' kernels.
//
// Oracle: the CPU engine's output of each routed (column, expert) pair with the same factors (its own contract test: test_expert_lora_cpu), one column at a time.
//   - The exact routes equal it bit for bit at every width, wherever the record lies: in VRAM, staged, or computed by the CPU miss service, whose y carries the terms
//     and joins the entries the GPU adapts itself. Columns a lane mask leaves out equal the unadapted expert, beside adapted ones of the same expert; where the first
//     ranks are an always-on adapter's, they equal the expert with those alone, as does a call that has them alone (ExpertLoraHook::always_only).
//   - The rounded routes (BF16 tiles, FP4 terms, 8-bit activations) are compared through their own error: with the adapter their distance to the exact adapted
//     output stays within 1.5 times the distance of their unadapted output to the exact unadapted one, plus a BF16 rounding of the output. What the adapter
//     changes there is what it changes in the exact output, within a tenth and the route's own relative error.
//   - On every route, factors whose B is zero leave the bits of the call without an adapter.
// Qwen4-35B-A3B's BF16 narrow passes also run rounds of 9 to 32 columns, whose dispatch splits an expert into jobs of eight entries, and a GGUF bank (IQ3_S gate and up, IQ4_NL down) runs the exact,
// BF16-prefill-tile and 8-bit-activation routes. Adapters of gate and up terms alone are first held, on the CPU, to differ from the same ones exchanged.
// Eager, and captured in a graph and replayed (the decode routes' programmatic launches).

#include "infernix/ops/offloaded_sparse_moe.h"

#include "ops/expert_lora/cpu_expert_lora.h"
#include "ops/fp8_block/fp8_exact.h"
#include "ops/ggml_expert_records.h"
#include "ops/mxfp4_expert_fixtures.h"
#include "ops/offloaded_moe_fixtures.h"
#include "ops/offloaded_sparse_moe/cpu/expert_team.h"
#include "ops/offloaded_sparse_moe/cpu/miss_service.h"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ops      = infernix::ops;
namespace moe      = infernix::ops::offloaded_moe;
namespace canon    = infernix::ops::canon;
namespace fixtures = infernix::test::offloaded_moe;
using infernix::DType;
using infernix::QType;
using infernix::Tensor;
using infernix::test::cuda_check;
using Halves = std::vector<std::uint16_t>;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

template <class T>
struct Device {
    T* p = nullptr;
    explicit Device(std::size_t n) { cuda_check(cudaMalloc(&p, std::max<std::size_t>(n, 1) * sizeof(T)), "cudaMalloc"); }
    explicit Device(const std::vector<T>& v) : Device(v.size()) {
        if (!v.empty()) { cuda_check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload"); }
    }
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { (void)cudaFree(p); }
    [[nodiscard]] std::vector<T> read(std::size_t n) const {
        std::vector<T> out(n);
        cuda_check(cudaDeviceSynchronize(), "synchronize");
        cuda_check(cudaMemcpy(out.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return out;
    }
};

struct Pinned {
    std::uint8_t* host   = nullptr;
    std::uint8_t* device = nullptr;
    explicit Pinned(std::size_t bytes) {
        cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&host), bytes, cudaHostAllocMapped), "cudaHostAlloc");
        cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&device), host, 0), "cudaHostGetDevicePointer");
        std::memset(host, 0, bytes);
    }
    Pinned(const Pinned&)            = delete;
    Pinned& operator=(const Pinned&) = delete;
    ~Pinned() { (void)cudaFreeHost(host); }
};

enum class Kind { A16, A4, A4Shared, Fp8, Mxfp4, Ggml };

struct Family {
    const char* name;
    Kind kind;
    moe::ExpertShape shape;
    int top_k;
    bool job = false; // the bank stores a shared expert too, the call's last job
    bool rounded = false; // an MXFP4 bank's calls under --a8-activations: x and h take MXFP8's values, the sums stay exact
    bool tiles = false; // a GGUF bank's BF16 prefill tiles alone, which begin at 512 columns: gate and up terms only
};

constexpr int kExperts = 20, kRecords = kExperts + 1; // the last record: the shared expert's

struct Bank {
    Family family;
    std::uint64_t record = 0, stride = 0;
    std::unique_ptr<Pinned> host;
    std::unique_ptr<Device<std::uint8_t>> frames; // every record in VRAM, expert by expert
    std::vector<moe::ExpertScales> scales;
    moe::GgmlExpertFormat ggml{};
    Halves relu2;

    Bank(const Family& f, std::mt19937& rng) : family(f) {
        std::vector<std::vector<std::uint8_t>> records;
        for (int e = 0; e < kRecords; ++e) {
            if (f.kind == Kind::Fp8) {
                const std::size_t gate = static_cast<std::size_t>(f.shape.intermediate) * f.shape.hidden, tiles = 3 * gate / (128 * 128);
                std::vector<std::uint8_t> r(3 * gate + 2 * tiles);
                for (std::size_t i = 0; i < 3 * gate; ++i) {
                    r[i] = static_cast<std::uint8_t>(rng());
                    if ((r[i] & 0x7F) == 0x7F) { r[i] ^= 1; }
                }
                auto* s = reinterpret_cast<std::uint16_t*>(r.data() + 3 * gate);
                for (std::size_t t = 0; t < tiles; ++t) { s[t] = static_cast<std::uint16_t>(((127 - 14 + rng() % 8) << 7) | (rng() & 0x7F)); }
                records.push_back(std::move(r));
            } else if (f.kind == Kind::Ggml) {
                namespace gg = infernix::test::ggml_expert;
                const auto format = gg::format_of(QType::GGML_IQ3_S, QType::GGML_IQ4_NL, f.shape);
                std::vector<std::uint8_t> r(2ULL * f.shape.intermediate * format.gate_row_bytes + static_cast<std::size_t>(f.shape.hidden) * format.down_row_bytes);
                gg::random_rows(QType::GGML_IQ3_S, 2 * f.shape.intermediate, f.shape.hidden, rng, r.data());
                gg::random_rows(QType::GGML_IQ4_NL, f.shape.hidden, f.shape.intermediate, rng, r.data() + 2ULL * f.shape.intermediate * format.gate_row_bytes);
                records.push_back(std::move(r));
            } else if (f.kind == Kind::Mxfp4) {
                using namespace infernix::test::mxfp4_fixtures;
                records.push_back(pack_record(f.shape, random_matrix(f.shape.intermediate, f.shape.hidden, 26, rng), random_matrix(f.shape.hidden, f.shape.intermediate, 26, rng)));
            } else {
                auto expert = f.kind == Kind::A16 ? fixtures::random_a16_expert(rng, f.shape) : fixtures::random_expert(rng, f.kind == Kind::A4 && e % 3 == 0);
                scales.push_back(expert.scales);
                records.push_back(std::move(expert.record));
            }
        }
        record = records.front().size();
        stride = (record + 4095) / 4096 * 4096;
        host   = std::make_unique<Pinned>(stride * kRecords);
        for (int e = 0; e < kRecords; ++e) { std::memcpy(host->host + stride * e, records[static_cast<std::size_t>(e)].data(), record); }
        frames = std::make_unique<Device<std::uint8_t>>(std::vector<std::uint8_t>(host->host, host->host + stride * kRecords));
        if (f.kind == Kind::Fp8) {
            ggml.gate_up = ggml.down = QType::FP8_E4M3FN_B128;
            ggml.gate_row_bytes      = static_cast<std::uint32_t>(f.shape.hidden);
            ggml.down_row_bytes      = static_cast<std::uint32_t>(f.shape.intermediate);
        }
        if (f.kind == Kind::Ggml) { ggml = infernix::test::ggml_expert::format_of(QType::GGML_IQ3_S, QType::GGML_IQ4_NL, f.shape); }
        if (f.kind == Kind::Mxfp4) {
            relu2.resize(65536);
            moe::mxfp4_relu2_table(16.0F, relu2.data());
        }
    }
    [[nodiscard]] bool a4() const { return family.kind == Kind::A4 || family.kind == Kind::A4Shared; }
    [[nodiscard]] moe::ExpertActivation activation() const { return a4() ? moe::ExpertActivation::kA4 : moe::ExpertActivation::kA16; }
    // One expert on one column by the CPU engine; `place` is where `lora` holds it.
    [[nodiscard]] Halves cpu(moe::CpuExpertTeam& team, int e, const std::uint16_t* x, const ops::ExpertLoraFactors* lora, int place) const {
        Halves y(static_cast<std::size_t>(family.shape.hidden));
        moe::CpuExpertJob job;
        job.record = host->host + stride * e;
        if (!scales.empty()) { job.scales = scales[static_cast<std::size_t>(e)]; }
        job.ggml  = ggml;
        job.ncols = 1, job.x[0] = x, job.y[0] = y.data();
        job.lora = lora, job.expert = place, job.adapted = lora != nullptr ? 1U : 0U;
        job.a8 = family.rounded;
        team.run({&job, 1});
        return y;
    }
    [[nodiscard]] moe::CpuExpertTeam::Options team() const {
        moe::CpuExpertTeam::Options o;
        o.workers = 8, o.activation = activation(), o.shape = family.shape, o.lora = true;
        o.ggml = ggml.valid(), o.mxfp4 = family.kind == Kind::Mxfp4;
        return o;
    }
};

// How much larger the GGUF bank's B is. Its random rows give outputs of a million, of which the other banks' B changes 0.2 to 0.3 %: as much as the BF16 roundings of
// two such outputs differ by.
constexpr float kGgmlSize = 16.0F;

struct Ranks {
    const char* name;
    int gate, up, down;
    float size; // of B
    int shared_gate = 0, shared_up = 0, shared_down = 0;
    bool always = false; // the first half of every part's ranks are an always-on adapter's
};

// Random factors of `experts` experts.
struct Factors {
    Halves in_a, gate_b, up_b, down_a, down_b;
    ops::ExpertLoraFactors host;

    Factors(const Family& f, int experts, int gate, int up, int down, float size, std::mt19937& rng) {
        std::normal_distribution<float> normal(0.0F, 1.0F);
        const auto make = [&](int rank, int width, float of) {
            Halves v(static_cast<std::size_t>(experts) * rank * width);
            for (auto& h : v) { h = canon::f32_to_bf16_rn(of * normal(rng)); }
            return v;
        };
        const int H = f.shape.hidden, I = f.shape.intermediate;
        const bool one = experts == 1;
        host.gate_rows = f.kind != Kind::Mxfp4;
        if (!host.gate_rows) { gate = 0; }
        if (gate + up > 0) {
            in_a = make(gate + up, H, 0.02F), gate_b = make(gate, I, size), up_b = make(up, I, size);
            host.in_a = in_a.data(), host.in_rank = gate + up, host.in_a_shared = one;
            if (gate > 0) { host.gate = {gate_b.data(), 0, gate, one}; }
            if (up > 0) { host.up = {up_b.data(), gate, up, one}; }
        }
        if (down > 0) {
            down_a = make(down, I, 0.02F), down_b = make(down, H, size);
            host.down_a = down_a.data(), host.down_b = down_b.data(), host.down_rank = down, host.down_a_shared = host.down_b_shared = one;
        }
    }
};

// The always-on ranks of `f` alone.
ops::ExpertLoraFactors kept(ops::ExpertLoraFactors f) { return f.gate.always = f.up.always = f.down_always = 0, f; }

struct Adapter {
    Factors experts, shared;
    Adapter(const Family& f, const Ranks& r, std::mt19937& rng)
        : experts(f, kExperts, r.gate, r.up, r.down, f.kind == Kind::Ggml ? kGgmlSize * r.size : r.size, rng), shared(f, 1, r.shared_gate, r.shared_up, r.shared_down, r.size, rng) {
        for (ops::ExpertLoraFactors* f : {&experts.host, &shared.host}) {
            if (r.always) { f->gate.always = (f->gate.rank + 1) / 2, f->up.always = (f->up.rank + 1) / 2, f->down_always = (f->down_rank + 1) / 2; }
        }
    }
    // The always-on adapter by itself: the rows of A past its ranks are zero.
    [[nodiscard]] Adapter always_on(const Family& f) const {
        Adapter out(*this);
        for (Factors* part : {&out.experts, &out.shared}) {
            const ops::ExpertLoraFactors& h = part->host;
            const auto cut = [](Halves& a, int ranks, int first, int rank, int keep, int in) {
                for (std::size_t e = 0; ranks > 0 && e < a.size() / (static_cast<std::size_t>(ranks) * in); ++e) {
                    const auto at = a.begin() + static_cast<std::ptrdiff_t>((e * ranks + first) * in);
                    std::fill(at + static_cast<std::ptrdiff_t>(keep) * in, at + static_cast<std::ptrdiff_t>(rank) * in, std::uint16_t{0});
                }
            };
            cut(part->in_a, h.in_rank, h.gate.first, h.gate.rank, h.gate.always, f.shape.hidden), cut(part->in_a, h.in_rank, h.up.first, h.up.rank, h.up.always, f.shape.hidden);
            cut(part->down_a, h.down_rank, 0, h.down_rank, h.down_always, f.shape.intermediate);
            part->host = kept(h);
            if (h.in_a != nullptr) { part->host.in_a = part->in_a.data(), part->host.gate.b = h.gate.b != nullptr ? part->gate_b.data() : nullptr, part->host.up.b = h.up.b != nullptr ? part->up_b.data() : nullptr; }
            if (h.down_a != nullptr) { part->host.down_a = part->down_a.data(), part->host.down_b = part->down_b.data(); }
        }
        return out;
    }
};

struct FactorsOnDevice {
    Device<std::uint16_t> in_a, gate_b, up_b, down_a, down_b;
    ops::ExpertLoraFactors f;
    explicit FactorsOnDevice(const Factors& a) : in_a(a.in_a), gate_b(a.gate_b), up_b(a.up_b), down_a(a.down_a), down_b(a.down_b), f(a.host) {
        if (f.in_a != nullptr) { f.in_a = in_a.p, f.gate.b = f.gate.b != nullptr ? gate_b.p : nullptr, f.up.b = f.up.b != nullptr ? up_b.p : nullptr; }
        if (f.down_a != nullptr) { f.down_a = down_a.p, f.down_b = down_b.p; }
    }
};

struct OnDevice {
    FactorsOnDevice experts, shared;
    explicit OnDevice(const Adapter& a) : experts(a.experts), shared(a.shared) {}
};

enum class Place { Vram, Staged, Cpu, Mixed };
constexpr const char* kPlaces[] = {"VRAM", "staged", "CPU", "a third in VRAM, CPU and link"};

struct Route {
    const char* name;
    moe::NarrowA16 narrow;
    moe::WideA16 wide;
    bool exact;
    bool ggml_a8 = false; // a GGUF bank's 8-bit activation kernels
};

// One call of the layer; `adapter` null: without terms.
class Call {
public:
    Call(const Bank& bank, int columns, std::mt19937& rng)
        : bank_(bank), T_(columns), K_(bank.family.top_k), J_(bank.family.job ? 1 : 0), x_(fixtures::random_activations(rng, columns, bank.family.shape.hidden)), dx_(x_),
          ids_(static_cast<std::size_t>(K_) * T_), weights_(static_cast<std::size_t>(K_) * T_), gate_(static_cast<std::size_t>(T_)),
          dispatch_bytes_(ops::moe_dispatch_bytes(std::max(kExperts + J_, (K_ + J_) * T_), (K_ + J_) * T_)) {
        std::normal_distribution<float> normal(0.0F, 1.0F);
        std::vector<float> logits(static_cast<std::size_t>(kExperts + 1) * T_);
        for (auto& v : logits) { v = normal(rng); }
        if (bank.family.rounded) { // as the caller rounds it
            moe::mxfp8_round(x_.data(), static_cast<int>(x_.size()), x_.data());
            cuda_check(cudaMemcpy(dx_.p, x_.data(), x_.size() * sizeof(x_[0]), cudaMemcpyHostToDevice), "upload");
        }
        const Device<float> d(logits);
        ops::MoeRouting routing = route();
        ops::moe_route(Tensor(d.p, DType::FP32, {kExperts + 1, T_}), K_, routing, nullptr);
        host_ids_ = ids_.read(static_cast<std::size_t>(K_) * T_);
    }
    [[nodiscard]] const Halves& x() const { return x_; }
    // The routed entries, column * K + slot, then the shared job's, one a column.
    [[nodiscard]] int routed() const { return K_ * T_; }
    [[nodiscard]] int entries() const { return (K_ + J_) * T_; }
    [[nodiscard]] int expert(int entry) const { return entry < routed() ? host_ids_[static_cast<std::size_t>(entry)] : kExperts; }
    [[nodiscard]] int column(int entry) const { return entry < routed() ? entry / K_ : entry - routed(); }
    // Whether the call's operands still hold what they were given.
    [[nodiscard]] std::string written() const {
        std::string out;
        if (dx_.read(x_.size()) != x_) { out += " x"; }
        if (ids_.read(host_ids_.size()) != host_ids_) { out += " ids"; }
        const std::size_t bytes = static_cast<std::size_t>(bank_.stride) * kRecords;
        const std::vector<std::uint8_t> got = bank_.frames->read(bytes);
        if (!std::equal(got.begin(), got.end(), bank_.host->host)) { // where, and whether a second read has it too: a stray write or a bad read
            std::size_t n = 0, first = bytes, last = 0;
            for (std::size_t i = 0; i < bytes; ++i) {
                if (got[i] != bank_.host->host[i]) { ++n, first = std::min(first, i), last = i; }
            }
            char text[240];
            std::snprintf(text, sizeof(text), " frames (%zu bytes, %zu to %zu of %zu, stride %llu, %02x for %02x; a second read %s)", n, first, last, bytes,
                          static_cast<unsigned long long>(bank_.stride), got[first], bank_.host->host[first], bank_.frames->read(bytes) == got ? "agrees" : "differs");
            out += text;
        }
        return out;
    }

    // `inside`: the down terms in the experts' own pass, where the route has them (`took_inside` says so).
    bool took_inside = false;
    bool was_split   = false; // a run of this call had its experts split into jobs of eight entries
    Halves run(const Route& route_of, Place place, const OnDevice* adapter, const ops::LoraLaneMask& lanes, moe::CpuMissService* service, bool captured, bool inside = false, bool always_only = false) {
        const auto& shape = bank_.family.shape;
        std::vector<std::int32_t> frames(kExperts, -1);
        for (int e = 0; e < kExperts; ++e) {
            if (place == Place::Vram || (place == Place::Mixed && e % 3 == 0)) { frames[static_cast<std::size_t>(e)] = e; }
        }
        const Device<std::int32_t> dframes(frames), derror(std::vector<std::int32_t>{0});
        const Device<moe::ExpertScales> dscales(bank_.scales);
        const Device<std::uint16_t> drelu2(bank_.relu2);
        const Device<std::uint8_t> staging(place == Place::Staged || place == Place::Mixed ? bank_.stride * 8 : 1);
        ops::MoeExpertSource source{.frame_base = bank_.frames->p, .frames = dframes.p, .host_records = bank_.host->device, .record_stride = bank_.stride};
        source.error  = reinterpret_cast<std::uint32_t*>(derror.p);
        source.scales = bank_.scales.empty() ? nullptr : dscales.p;
        source.shape = shape, source.activation = bank_.activation();
        source.narrow_a16 = route_of.narrow, source.wide_a16 = route_of.wide;
        source.misses_in_place = bank_.family.kind == Kind::Fp8 && route_of.narrow == moe::NarrowA16::kBf16;
        source.a4_shared_input = bank_.family.kind == Kind::A4Shared;
        if (place == Place::Staged || place == Place::Mixed) { source.staging_base = staging.p, source.staging_slots = 8; }
        if (bank_.family.kind == Kind::Ggml) {
            source.ggml = {.gate_up_format = bank_.ggml.gate_up, .down_format = bank_.ggml.down, .gate_row_bytes = bank_.ggml.gate_row_bytes,
                           .down_row_bytes = bank_.ggml.down_row_bytes, .record_bytes = (bank_.record + 15) / 16 * 16, .a8 = route_of.ggml_a8};
        } else if (bank_.family.kind == Kind::Fp8) {
            source.ggml = {.gate_up_format = QType::FP8_E4M3FN_B128, .down_format = QType::FP8_E4M3FN_B128, .gate_row_bytes = bank_.ggml.gate_row_bytes,
                           .down_row_bytes = bank_.ggml.down_row_bytes, .record_bytes = (bank_.record + 15) / 16 * 16};
        } else if (bank_.family.kind == Kind::Mxfp4) {
            source.ggml = {.gate_up_format = QType::MXFP4_E2M1_G32_E8M0, .down_format = QType::MXFP4_E2M1_G32_E8M0, .record_bytes = bank_.record, .relu2 = drelu2.p,
                           .mxfp8_inputs = bank_.family.rounded};
        }
        if (service != nullptr) { source.cpu = service->channel(0); }
        if (J_ != 0) { source.shared_expert = kExperts, source.shared_record = bank_.frames->p + bank_.stride * kExperts; }
        const int split = route_of.narrow == moe::NarrowA16::kBf16 && T_ > moe::kMaxColumns ? ops::moe_split_columns(source, T_, entries()) : 0;
        const int max_jobs = split != 0 ? entries() : std::min(kExperts, routed()) + J_;
        const int slots    = split != 0 ? std::max(kExperts + J_, entries()) : kExperts + J_;
        was_split |= split != 0;
        const Device<std::uint8_t> workspace(ops::moe_experts_workspace_bytes(shape, max_jobs, entries(), T_, source.activation, source.wide_a16));
        const Device<std::uint16_t> out(Halves(static_cast<std::size_t>(entries()) * shape.hidden, 0x7FC1));
        const std::size_t terms_rows = static_cast<std::size_t>(shape.intermediate) * (bank_.family.kind == Kind::Mxfp4 ? 1 : 2);
        const Device<std::uint16_t> terms(Halves(terms_rows * entries(), 0x7FC2)), h(Halves(static_cast<std::size_t>(shape.intermediate) * entries(), 0x7FC3));
        ops::MoeExpertLora lora;
        if (adapter != nullptr) {
            lora.factors     = adapter->experts.f;
            lora.shared      = adapter->shared.f;
            lora.ids         = ids_.p;
            source.lora_call = &lora;
            source.lora      = {.terms = lora.gate_up() ? terms.p : nullptr, .h = lora.down() ? h.p : nullptr, .entries = lora.entries(K_, T_), .inter = shape.intermediate, .lanes = lanes,
                                .experts = lora.factors.present(), .always_only = always_only};
            took_inside = inside && ops::moe_experts_take_down(Tensor(dx_.p, DType::BF16, {shape.hidden, T_}), lora, source, max_jobs, workspace.p,
                                                               Tensor(out.p, DType::BF16, {shape.hidden, entries()}));
            if (took_inside) { lora.down_in_experts = true, source.lora.h = nullptr; }
        }
        ops::MoeRouting routing = route();
        ops::MoeDispatch dispatch = ops::carve_moe_dispatch(dispatch_bytes_.p, slots, entries());
        dispatch.split_columns    = split;
        Tensor outputs(out.p, DType::BF16, {shape.hidden, entries()});
        const Tensor x(dx_.p, DType::BF16, {shape.hidden, T_});
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
        const auto launch = [&] {
            ops::moe_dispatch(routing, kExperts, dispatch, nullptr, stream, J_ != 0);
            ops::moe_experts(x, dispatch, source, K_, max_jobs, workspace.p, outputs, stream);
        };
        cuda_check(cudaStreamSynchronize(nullptr), "settle the uploads"); // a copy from pageable memory returns before it lands
        if (captured) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "begin capture");
            launch();
            cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
            cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
            for (int replay = 0; replay < 2; ++replay) { cuda_check(cudaGraphLaunch(exec, stream), "graph launch"); }
            cuda_check(cudaStreamSynchronize(stream), "synchronize");
            cuda_check(cudaGraphExecDestroy(exec), "destroy");
            cuda_check(cudaGraphDestroy(graph), "destroy");
        } else {
            launch();
        }
        cuda_check(cudaStreamSynchronize(stream), "synchronize");
        cuda_check(cudaStreamDestroy(stream), "cudaStreamDestroy");
        const auto error = derror.read(1);
        check(error[0] == 0, "the call set its error word: " + std::to_string(error[0]));
        return out.read(static_cast<std::size_t>(entries()) * shape.hidden);
    }

private:
    ops::MoeRouting route() const {
        return {Tensor(ids_.p, DType::I32, {K_, T_}), Tensor(weights_.p, DType::FP32, {K_, T_}), Tensor(gate_.p, DType::FP32, {T_})};
    }
    const Bank& bank_;
    int T_, K_, J_;
    Halves x_;
    Device<std::uint16_t> dx_;
    Device<std::int32_t> ids_;
    Device<float> weights_, gate_;
    Device<std::uint8_t> dispatch_bytes_;
    std::vector<std::int32_t> host_ids_;
};

int differing(const Halves& a, const Halves& b, int hidden, int entries) {
    int n = 0;
    for (int e = 0; e < entries; ++e) {
        const auto at = static_cast<std::ptrdiff_t>(e) * hidden;
        n += !std::equal(a.begin() + at, a.begin() + at + hidden, b.begin() + at);
    }
    return n;
}

// " (N of M values, U never written, the first at I: 3f80 for 3f81)".
std::string difference(const Halves& got, const Halves& want) {
    std::size_t n = 0, unwritten = 0, at = got.size();
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i] == want[i]) { continue; }
        ++n, unwritten += got[i] == 0x7FC1, at = std::min(at, i);
    }
    if (n == 0) { return {}; }
    char text[160];
    std::snprintf(text, sizeof(text), " (%zu of %zu values, %zu never written, the first at %zu: %04x for %04x)", n, got.size(), unwritten, at, got[at], want[at]);
    return text;
}

// The squared differences by entry.
struct Spread {
    double all = 0, worst = 0; // of every entry, of the worst
    std::size_t at = 0;        // the worst's first value
    int differ = 0;            // entries that do
    std::string text() const { return ", " + std::to_string(differ) + " entries differ, the worst has " + std::to_string(all > 0 ? 100 * worst / all : 0.0) + " % of it"; }
};
Spread spread(const Halves& a, const Halves& b, std::size_t hidden) {
    Spread out;
    for (std::size_t e = 0; e < a.size(); e += hidden) {
        double own = 0;
        for (std::size_t i = e; i < e + hidden; ++i) {
            const double d = double(canon::bf16_to_f32(a[i])) - canon::bf16_to_f32(b[i]);
            own += d * d;
        }
        out.all += own, out.differ += own > 0;
        if (own > out.worst) { out.worst = own, out.at = e; }
    }
    return out;
}

double distance(const Halves& a, const Halves& b) {
    double sum = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = double(canon::bf16_to_f32(a[i])) - canon::bf16_to_f32(b[i]);
        sum += d * d;
    }
    return std::sqrt(sum / double(a.size()));
}

// The part of the change c - d that a - b has: their product over the square of c - d. Rounding noise has no direction, so that of a - b leaves it at 1; that of
// c - d is in the square, so the change must be large beside it (kGgmlSize).
double change(const Halves& a, const Halves& b, const Halves& c, const Halves& d) {
    double along = 0, square = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double got = double(canon::bf16_to_f32(a[i])) - canon::bf16_to_f32(b[i]), want = double(canon::bf16_to_f32(c[i])) - canon::bf16_to_f32(d[i]);
        along += got * want, square += want * want;
    }
    return along / square;
}

void test_family(const Family& family, const std::vector<int>& widths, unsigned seed) {
    std::mt19937 rng(seed), always_rng(seed + 1000); // the always-on cases' own, so that the others keep their values
    const Bank bank(family, rng);
    moe::CpuExpertTeam team(bank.team());
    const int H = family.shape.hidden;
    const std::vector<Ranks> routed_only{{"all three parts", 2, 3, 2, 0.5F}, {"down alone", 0, 0, 1, 0.5F}, {"up alone", 0, 4, 0, 0.5F}, {"gate and up alone", 2, 3, 0, 0.5F}, {"zero B", 2, 2, 2, 0.0F},
                                         {"an always-on half", 2, 3, 3, 0.5F, 0, 0, 0, true}};
    const std::vector<Ranks> with_shared{{"all parts of both", 2, 3, 2, 0.5F, 3, 1, 4}, {"down of both", 0, 0, 1, 0.5F, 0, 0, 2}, {"the shared expert alone", 0, 0, 0, 0.5F, 2, 2, 2},
                                         {"the routed experts alone", 2, 0, 2, 0.5F}, {"gate and up of the routed", 2, 3, 0, 0.5F}, {"routed down, shared gate", 0, 0, 2, 0.5F, 3, 0, 0}, {"zero B", 2, 2, 2, 0.0F, 2, 2, 2}, {"an always-on half of both", 2, 3, 3, 0.5F, 3, 1, 4, true}};
    const std::vector<Ranks> tile_ranks{{"gate and up alone", 2, 3, 0, 0.5F}};
    const std::vector<Ranks>& adapters = family.tiles ? tile_ranks : family.job ? with_shared : routed_only;
    std::vector<Route> routes{{"exact", moe::NarrowA16::kExact, moe::WideA16::kExact, true}};
    if (family.kind == Kind::A16 && family.shape == moe::kFlashNextShape) {
        routes.push_back({"two FP4 terms", moe::NarrowA16::kA4Residual, moe::WideA16::kA4Residual, false});
        routes.push_back({"three FP4 terms", moe::NarrowA16::kExact, moe::WideA16::kA4Residual3, false});
    }
    if (family.kind == Kind::A16) {
        routes.push_back({"BF16 tiles", moe::NarrowA16::kExact, moe::WideA16::kBf16, false});
        routes.push_back({"8-bit activations", moe::NarrowA16::kA8, moe::WideA16::kA8, false});
    }
    if (family.kind == Kind::A16 && family.shape == moe::kQwen4_35BShape) { routes.push_back({"BF16 narrow", moe::NarrowA16::kBf16, moe::WideA16::kExact, false}); }
    if (family.kind == Kind::Fp8) { routes.push_back({"MXFP8 tiles", moe::NarrowA16::kExact, moe::WideA16::kA8, false}); }
    if (family.kind == Kind::Fp8 && family.shape == moe::kQwen4_35BShape) { routes.push_back({"BF16 narrow", moe::NarrowA16::kBf16, moe::WideA16::kExact, false}); }
    if (family.kind == Kind::Ggml && !family.tiles) { routes.push_back({"8-bit activations", moe::NarrowA16::kExact, moe::WideA16::kA8, false, true}); }
    if (family.tiles) { routes = {{"BF16 prefill tiles", moe::NarrowA16::kExact, moe::WideA16::kGgmlBf16, false}}; }
    if (family.kind == Kind::Mxfp4 && !family.rounded) {
        routes.push_back({"BF16 tiles", moe::NarrowA16::kExact, moe::WideA16::kBf16, false});
        routes.push_back({"MXFP8 activations", moe::NarrowA16::kExact, moe::WideA16::kA8, false});
    }
    int compared = 0, refused = 0, inside = 0, split = 0;
    double worst_error = 0, worst_effect = 0; // of their limits, on the rounded routes
    for (const int columns : widths) {
        Call call(bank, columns, rng);
        const int entries = call.entries();
        // Lane 1 of every four is off, a lane a column.
        const std::vector<std::uint8_t> on{1, 0, 1, 1};
        std::vector<std::int32_t> slots(static_cast<std::size_t>(columns));
        for (int t = 0; t < columns; ++t) { slots[static_cast<std::size_t>(t)] = t % 4; }
        const Device<std::uint8_t> don(on);
        const Device<std::int32_t> dslots(slots);
        const auto reference = [&](const Adapter* adapter) {
            Halves y;
            for (int e = 0; e < entries; ++e) {
                const bool job = call.expert(e) == kExperts;
                const ops::ExpertLoraFactors* lora = adapter == nullptr ? nullptr : job ? &adapter->shared.host : &adapter->experts.host;
                const Halves one = bank.cpu(team, call.expert(e), &call.x()[static_cast<std::size_t>(call.column(e)) * H], lora != nullptr && lora->present() ? lora : nullptr,
                                            job ? 0 : call.expert(e));
                y.insert(y.end(), one.begin(), one.end());
            }
            return y;
        };
        const Halves stock = reference(nullptr);
        std::vector<int> per(kRecords, 0);
        for (int e = 0; e < entries; ++e) { ++per[static_cast<std::size_t>(call.expert(e))]; }
        const bool wide = *std::max_element(per.begin(), per.end()) > moe::kMaxColumns;
        for (const Ranks& ranks : adapters) {
            const Adapter adapter(family, ranks, ranks.always ? always_rng : rng);
            const OnDevice device(adapter);
            const Halves want = ranks.size == 0.0F ? stock : reference(&adapter);
            if (ranks.size != 0.0F && ranks.gate > 0 && ranks.up > 0 && ranks.down == 0 && !ranks.always && adapter.experts.host.gate_rows) {
                Adapter exchanged(adapter);
                std::swap(exchanged.experts.host.gate, exchanged.experts.host.up);
                const Halves other = reference(&exchanged);
                const double effect = change(other, stock, want, stock);
                check(std::abs(effect - 1) > 0.3, std::string(family.name) + ", " + std::to_string(columns) + " columns, " + ranks.name +
                                                      ": the case is too weak, exchanged gate and up terms have " + std::to_string(effect) + " of the effect");
            }
            const Adapter first(adapter.always_on(family)); // without always-on ranks: no term at all
            const OnDevice first_device(first);
            const Halves out  = ranks.always ? reference(&first) : stock;
            Halves masked     = want;
            for (int e = 0; e < entries; ++e) {
                if (on[static_cast<std::size_t>(call.column(e) % 4)] == 0) { std::copy_n(out.begin() + static_cast<std::ptrdiff_t>(e) * H, H, masked.begin() + static_cast<std::ptrdiff_t>(e) * H); }
            }
            for (const Route& route : routes) {
                for (const Place place : {Place::Vram, Place::Staged, Place::Cpu, Place::Mixed}) {
                    const bool cpu = place == Place::Cpu || place == Place::Mixed;
                    if (cpu && (!route.exact || columns > 64)) { continue; }
                    if (!route.exact && place != Place::Vram) { continue; }
                    // W4A4 experts of more than eight columns take the FP4 tensor cores' FP32 sums, not the CPU engine's exact ones.
                    const bool exact = route.exact && !(bank.a4() && wide);
                    const std::string label = std::string(family.name) + ", " + route.name + ", " + kPlaces[static_cast<int>(place)] + ", " + std::to_string(columns) + " columns, " + ranks.name;
                    std::unique_ptr<moe::CpuMissService> service;
                    const auto serve = [&](const ops::ExpertLoraFactors* lora) {
                        service.reset();
                        if (!cpu) { return; }
                        moe::CpuMissService::Options o;
                        o.workers = 8, o.max_jobs = moe::kMaxCpuJobs, o.max_columns = 64, o.pcie_divisor = place == Place::Cpu ? 0 : 2;
                        o.activation = bank.activation(), o.shape = family.shape, o.mxfp4 = family.kind == Kind::Mxfp4;
                        service = std::make_unique<moe::CpuMissService>(
                            std::vector<moe::CpuMissService::Layer>{{.records = bank.host->host, .record_stride = bank.stride,
                                                                     .scales = bank.scales.empty() ? nullptr : bank.scales.data(), .ggml = bank.ggml, .lora = lora}}, o);
                    };
                    Halves base;
                    try {
                        serve(nullptr);
                        base = call.run(route, place, nullptr, {}, service.get(), false);
                    } catch (const std::invalid_argument&) { // a route this width does not take
                        ++refused;
                        continue;
                    }
                    if (const std::string stray = call.written(); !stray.empty()) { throw std::runtime_error(label + ", without an adapter: the call wrote its operands:" + stray); }
                    if (exact) { check(base == stock, label + ": the call without an adapter differs from the CPU engine" + difference(base, stock)); }
                    serve(adapter.experts.host.present() ? &adapter.experts.host : nullptr);
                    // No request selected: the always-on factors on the device, both adapters' with the CPU service. And the call with every request selected.
                    Halves only, every;
                    if (ranks.always) {
                        only  = call.run(route, place, &first_device, {}, service.get(), false, false, true);
                        every = call.run(route, place, &device, {}, service.get(), false);
                        check(!exact || only == out, label + ", always-on factors alone: " + std::to_string(differing(only, out, H, entries)) + " of " + std::to_string(entries) + " entries differ from the CPU engine");
                        check(only != every && only != base, label + ": the always-on ranks alone are another adapter than both, and than none");
                        ++compared;
                    }
                    for (const bool captured : {false, true}) {
                        if (captured && (columns > 8 || place == Place::Staged)) { continue; }
                        for (const bool lanes : {false, true}) {
                            const Halves got = call.run(route, place, &device, lanes ? ops::LoraLaneMask{don.p, dslots.p, 1} : ops::LoraLaneMask{}, service.get(), captured);
                            const std::string at = label + (captured ? ", captured" : "") + (lanes ? ", masked" : "");
                            ++compared;
                            split += call.was_split;
                            if (route.narrow == moe::NarrowA16::kBf16 && ranks.down > 0) {
                                const Halves again = call.run(route, place, &device, lanes ? ops::LoraLaneMask{don.p, dslots.p, 1} : ops::LoraLaneMask{}, service.get(), captured, true);
                                check(call.took_inside == ((columns <= moe::kMaxColumns || call.was_split) && family.kind != Kind::Fp8),
                                      at + ": the down pass takes its terms in calls of at most eight columns, or split into jobs of eight, a block-FP8 bank's never");
                                check(again == got, at + ": the down pass's own terms differ from the separate step" + difference(again, got));
                                inside += call.took_inside;
                            }
                            if (const std::string stray = call.written(); !stray.empty()) { throw std::runtime_error(at + ": the call wrote its operands:" + stray); }
                            if (ranks.always) { // on every route, bit for bit: a column left out as in the call with the always-on factors alone
                                Halves expected = every;
                                for (int e = 0; lanes && e < entries; ++e) {
                                    if (on[static_cast<std::size_t>(call.column(e) % 4)] == 0) { std::copy_n(only.begin() + static_cast<std::ptrdiff_t>(e) * H, H, expected.begin() + static_cast<std::ptrdiff_t>(e) * H); }
                                }
                                check(got == expected, at + ": " + std::to_string(differing(got, expected, H, entries)) + " of " + std::to_string(entries) + " entries differ from the route's own calls");
                                check(!exact || got == (lanes ? masked : want), at + ": entries differ from the CPU engine");
                            } else if (ranks.size == 0.0F) {
                                check(got == base, at + ": " + std::to_string(differing(got, base, H, entries)) + " of " + std::to_string(entries) + " entries lost the unadapted bits");
                            } else if (exact) {
                                const Halves& expected = lanes ? masked : want;
                                check(got == expected, at + ": " + std::to_string(differing(got, expected, H, entries)) + " of " + std::to_string(entries) + " entries differ from the CPU engine");
                            } else {
                                const Halves& expected = lanes ? masked : want;
                                // The route's own rounding stays what it is without an adapter, and what the adapter changes is what it changes in the exact arithmetic.
                                const double own = distance(base, stock), now = distance(got, expected), size = distance(expected, Halves(expected.size(), 0)), moved = distance(expected, stock);
                                const double effect = change(got, base, expected, stock); // 0 where the call left the adapter out
                                // Sixteen 4-bit activations share an 8-bit scale: a last bit of the largest moves it to its neighbour now and then, and with it an entry. So
                                // of a W4A4 call one entry may miss the limit, by less than half of what the adapter changes there.
                                const Spread error = spread(got, expected, static_cast<std::size_t>(H));
                                const auto entry   = [&](const Halves& v) { return Halves(v.begin() + static_cast<std::ptrdiff_t>(error.at), v.begin() + static_cast<std::ptrdiff_t>(error.at) + H); };
                                const bool moved_scale = bank.a4() && 2 * distance(entry(got), entry(expected)) < distance(entry(expected), entry(stock));
                                const double rest      = moved_scale ? std::sqrt((error.all - error.worst) / double(got.size())) : now;
                                // The adapter's terms are of the route's own x and h, which are as far from the exact ones as its output is.
                                const double limit = 1.5 * own + 0x1p-9 * size, off = 0.1 + own / size;
                                worst_error = std::max(worst_error, rest / limit), worst_effect = std::max(worst_effect, std::abs(effect - 1) / off);
                                check(rest <= limit && std::abs(effect - 1) <= off, at + ": error " + std::to_string(now) + ", unadapted " + std::to_string(own) +
                                                                                                 ", the adapter's effect " + std::to_string(moved) + ", of which the call has " + std::to_string(effect) +
                                                                                                 ", output " + std::to_string(size) + error.text());
                            }
                        }
                    }
                }
            }
        }
    }
    if (family.kind == Kind::A16 && family.shape == moe::kQwen4_35BShape) {
        check(split > 0, std::string(family.name) + ": no call split an expert: the BF16 narrow passes' rounds of 9 and more columns did not run");
    }
    std::printf("%-28s %d calls compared, %d with the down terms inside the down pass, %d with split experts, %d route and width pairs the Op refuses; rounded routes: %.2f of the "
                "error's limit, %.2f of the effect's\n", family.name, compared, inside, split, refused, worst_error, worst_effect);
    std::fflush(stdout);
}

} // namespace

INFERNIX_OP_TEST(offloaded_moe_lora) {
    if (infernix::test::cuda_unavailable()) { return 77; }
    // No argument: every bank. NAME: that one. `part K N`: every Nth bank from the Kth on, how CTest runs them side by side.
    const std::string only = argc > 1 ? argv[1] : "";
    const bool parted      = only == "part" && argc == 4;
    const unsigned part = parted ? std::stoul(argv[2]) : 0, parts = parted ? std::stoul(argv[3]) : 1;
    if (part >= parts) { throw std::invalid_argument("offloaded_moe_lora part K N: K must be below N"); }
    const std::vector<int> widths{1, 3, 8, 40, 200};
    const std::pair<const char*, Family> families[] = {
        {"flash", {"Flash-Next W4A16", Kind::A16, moe::kFlashNextShape, 10}},       {"flash-a4", {"Flash-Next W4A4", Kind::A4, moe::kFlashNextShape, 10}},
        {"flash-a4-shared", {"Flash-Next W4A4, one input scale", Kind::A4Shared, moe::kFlashNextShape, 10}},
        {"35b", {"Qwen4-35B W4A16", Kind::A16, moe::kQwen4_35BShape, 8}},           {"122b", {"Qwen3.5-122B W4A16", Kind::A16, moe::kQwen3_5_122BShape, 8}},
        {"flash-fp8", {"Flash-Next FP8", Kind::Fp8, moe::kFlashNextShape, 10}},     {"35b-fp8", {"Qwen4-35B FP8", Kind::Fp8, moe::kQwen4_35BShape, 8}},
        {"nano", {"Mistral 5 Nano MXFP4", Kind::Mxfp4, moe::kMistral5Shape, 10}},
        {"nano-a8", {"Mistral 5 Nano MXFP4, x and h in MXFP8", Kind::Mxfp4, moe::kMistral5Shape, 10, false, true}},
        {"flash-job", {"Flash-Next W4A16, a shared job", Kind::A16, moe::kFlashNextShape, 10, true}},
        {"flash-a4-job", {"Flash-Next W4A4, a shared job", Kind::A4, moe::kFlashNextShape, 10, true}},
        {"122b-job", {"Qwen3.5-122B W4A16, a shared job", Kind::A16, moe::kQwen3_5_122BShape, 8, true}},
        {"flash-iq3", {"Flash-Next IQ3_S", Kind::Ggml, moe::kFlashNextShape, 10}},
        {"flash-iq3-tiles", {"Flash-Next IQ3_S, BF16 tiles", Kind::Ggml, moe::kFlashNextShape, 2, false, false, true}},
    };
    const std::vector<int> tile_widths{moe::wide::kGgmlStageDecodeMinColumns};
    const std::vector<int> split_widths{1, 3, 8, 9, 16, 32, 40, 200}; // Qwen4-35B's W4A16 bank
    unsigned seed = 1, ran = 0;
    for (const auto& [name, family] : families) {
        const unsigned index = seed++ - 1; // a bank's data are the same however it is chosen
        if (parted ? index % parts != part : !only.empty() && only != name) { continue; }
        ++ran;
        test_family(family, family.tiles ? tile_widths : std::string(name) == "35b" ? split_widths : widths, seed);
    }
    check(ran != 0, "no bank is named " + only);
    std::printf("%s\n", g_failures == 0 ? "offloaded_moe_lora: passed" : "offloaded_moe_lora: FAILED");
    return g_failures == 0 ? 0 : 1;
}
