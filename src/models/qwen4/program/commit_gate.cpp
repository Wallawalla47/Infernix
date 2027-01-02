// Gated n-gram reads: ProgramImpl's members declared in program_impl.h.

#include "core/cpu_topology.h"
#include "models/qwen4/program/ngram_gate_testing.h"
#include "models/qwen4/program/program_impl.h"

namespace infernix::models::qwen4::testing {

static std::atomic<std::chrono::milliseconds::rep> publication_delay_ms{0};
static std::atomic<std::chrono::milliseconds::rep> prompt_rows_delay_ms{0};
static std::atomic<double> assumed_read_rate{0.0};
static std::atomic<std::chrono::milliseconds::rep> prompt_hold_ms{0};

void delay_next_ngram_publication(std::chrono::milliseconds delay) noexcept {
    publication_delay_ms.store(delay.count(), std::memory_order_relaxed);
}

void delay_next_gated_prompt_rows(std::chrono::milliseconds delay) noexcept {
    prompt_rows_delay_ms.store(delay.count(), std::memory_order_relaxed);
}

bool gated_prompt_rows_delay_armed() noexcept { return prompt_rows_delay_ms.load(std::memory_order_relaxed) > 0; }

void hold_next_gated_prompt_call(std::chrono::milliseconds hold) noexcept {
    prompt_hold_ms.store(hold.count(), std::memory_order_relaxed);
}

bool gated_prompt_hold_armed() noexcept { return prompt_hold_ms.load(std::memory_order_relaxed) > 0; }

void assume_ngram_read_rate(double reads_per_second) noexcept {
    assumed_read_rate.store(reads_per_second, std::memory_order_relaxed);
}

} // namespace infernix::models::qwen4::testing

namespace infernix::models::qwen4::detail {

void ProgramImpl::read_behind_gate(Lane& lane, std::uint32_t word, std::size_t bytes, const std::function<void()>& read) {
    GateRelease release_gate{this, word, bytes};
    const auto start = Clock::now();
    device_.flush();
    const NgramVolume::Counters before = volume_.counters();
    read();
    const NgramVolume::Counters& after = volume_.counters();
    if (testing::publication_delay_ms.load(std::memory_order_relaxed) > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(testing::publication_delay_ms.exchange(0)));
    }
    release_gate.owner = nullptr;
    publish_pinned_word(gate_ready(), word);
    ++lane.gate.rounds;
    lane.gate.reads += after.reads - before.reads;
    lane.gate.read_ns += after.read_ns - before.read_ns;
    // Submission, scheduling and row assembly can delay publication even when the volume is fast.
    // Only the device knows how much of that interval it spent waiting.
    if (const auto ns = elapsed_ns(start); ns > kSlowGatedReadNs) {
        diagnostic("n-gram rows behind the gate took " + std::to_string(ns / 1000000) +
                       " ms to publish (" + std::to_string(after.reads - before.reads) + " volume reads in " +
                       std::to_string((after.read_ns - before.read_ns) / 1000000) + " ms)",
                   DiagnosticLevel::Warning);
    }
}

void ProgramImpl::run(std::int32_t batch, std::int32_t width, std::int32_t logit_columns,
             const execution::MtpChunk* chunk, const execution::VisionInput* vision,
             bool streamed, const execution::NgramRowGate* gate, bool control) {
    const cudaStream_t s = device_.stream;
    // Read by the SMs, so it never queues on the copy engine behind expert promotions (W7). The call's own n-gram
    // rows (the gate's land on their own) and the words after the rows.
    upload_pinned(io_device_.p, io_host_.data(), gate != nullptr ? io_layout_.ngram : io_prefix(batch * width), s);
    upload_pinned(static_cast<std::byte*>(io_device_.p) + io_tail(), host_io() + io_tail(), io_layout_.bytes - io_tail(),
                  s);
    if (cpu_service_) { cpu_service_->wake(); } // its first request comes within this call
    settle_round(); // a deferred update precedes the next forward
    // Forced tokens can run between the steps of another lane's layer walk, which keeps its pins and stream slots.
    residency_->before_round(s, /*landing=*/false, /*walking=*/walk_.active);
    // Declared first, so it outlives the stream's end and the route download; built after the stream begins.
    std::optional<WideWork> wide;
    // A call the CPU can share (design §19.3.12) gates the stream on each layer's routing.
    StreamSpan span(*this, streamed, streamed && split_policy_ && batch * width <= split_columns());
    // Its fallback allocation can fail the call (RecoverableExecutionError). The plan reads the split flag.
    wide.emplace(*this, batch * width, testing::WideSite::Call,
                 batch * width > plan_.static_columns ? planned_call(batch, width, logit_columns, chunk) : 0);
    // Single sequences with consecutive positions, fixed device inputs and
    // no temporary views can replay the exact final prompt or control shape.
    DecodeGraph* replay = nullptr;
    if (control && width == kCloseWidth) {
        replay = &close_graph_;
    } else if (width >= kFirstPromptWidth && width - kFirstPromptWidth < static_cast<int>(prompt_graphs_.size()) &&
               batch == 1 && host_lanes_[0] == 0 && logit_columns == 1 && !chunk && !vision && !streamed && !gate && !scoring_) {
        replay = &prompt_graphs_[width - kFirstPromptWidth];
    }
    if (replay && replay->executable.ready() &&
        *reinterpret_cast<const std::int32_t*>(host_io() + io_layout_.positions) + width <= (control ? kCloseContext : kPromptContext) &&
        !embed_gathered_ && !walk_.active && !block_call_.runs && !block_call_.columns) {
        // The drafter's event follows every layer's restore or copy-out.
        for (const auto events : next_waits_) {
            if (!events.empty()) { CUDA_CHECK(cudaStreamWaitEvent(s, events.back(), 0)); }
        }
        next_waits_ = {};
        replay->executable.launch(s);
    } else {
        forward_call(batch, width, logit_columns, nullptr, chunk, vision, gate, streamed);
    }
    if (dflash2_) { dflash2_call_context(batch, width); }
    span.end();
    if (streamed) { expert_stream_->require_retired(); }
    residency_->enqueue_route_download(s, batch * width);
}

bool ProgramImpl::gather_beside(const std::vector<std::int32_t>& history, std::int32_t begin, std::int32_t width) {
    const Weight& table = parameters_.token_embedding;
    if (embed_rows_.bytes == 0 || walk_.active || prompt_call_done_.ready() || table.qtype != QType::BF16_P12 ||
        table.layout != QuantLayout::P12Rows || width <= 0 ||
        4ULL * static_cast<std::size_t>(width) > embed_ids_host_.size() ||
        2ULL * c_.hidden_size * static_cast<std::size_t>(width) > embed_rows_.bytes) {
        return false;
    }
    const std::int32_t* ids = history.data() + begin;
    for (std::int32_t i = 0; i < width; ++i) {
        if (ids[i] < 0 || static_cast<std::int64_t>(ids[i]) >= static_cast<std::int64_t>(table.n)) { return false; }
    }
    embed_ready_.synchronize(); // the previous gather has read its ids (long done: it ran beside a call)
    std::memcpy(embed_ids_host_.data(), ids, 4ULL * static_cast<std::size_t>(width));
    embed_free_.wait(overlap_.embed_stream); // the call that took the previous rows has read them
    const Tensor ids_view(embed_ids_host_.data(), DType::I32, {width});
    Tensor rows(embed_rows_.p, DType::BF16, {dim(c_.hidden_size), width});
    ops::embedding_beside(ids_view, table, rows, overlap_.embed_stream, kEmbedBesideCtas);
    embed_ready_.record(overlap_.embed_stream);
    return true;
}

bool ProgramImpl::rows_fit_gate(std::int32_t width) const noexcept {
    if (volume_.resident()) { return true; }
    const double assumed = testing::assumed_read_rate.load(std::memory_order_relaxed);
    const double rate    = assumed > 0.0 ? assumed : ngram_reads_per_second_;
    // Under WDDM a quarter of a second, or a sixteenth: at most half of the shortest wait row_gate_timeout_ns gives.
    const double wait    = gpu_under_wddm() ? 0.5 : static_cast<double>(execution::row_gate_timeout_ns()) * 1e-9;
    const double limit   = wait / (tier_ ? 8.0 : 2.0);
    return NgramVolume::prompt_read_seconds(static_cast<double>(width), rate) <= limit;
}

void ProgramImpl::run_rows_behind(Lane& lane, std::int32_t begin, std::int32_t width, std::int32_t logit_columns,
                         const execution::MtpChunk* chunk, const execution::VisionInput* vision, bool streamed, std::byte* rows,
                         CudaCompletionEvent* done) {
    const std::uint32_t word = next_gate_word();
    const execution::NgramRowGate gate{
        .pinned_rows = rows,
        .ready       = prompt_gate_ready(),
        .expected    = reinterpret_cast<const std::uint32_t*>(static_cast<std::byte*>(io_device_.p) + io_layout_.gate)};
    std::exception_ptr failed;
    std::thread reader([&, word] {
        (void)raise_current_thread(); // the GPU waits for these rows
        try {
            const nvtx::ScopedRange rows_range(nvtx::Name::PrefillPleRows, nvtx::Category::Prefill,
                                               static_cast<std::uint64_t>(width));
            ngram_window(lane.history, begin, width);
            read_ngram_to(lane, width, rows);
            if (testing::gated_prompt_rows_delay_armed()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(testing::prompt_rows_delay_ms.exchange(0)));
            }
        } catch (...) {
            failed = std::current_exception();
            std::memset(rows, 0, io_prefix(width) - io_layout_.ngram);
        }
        publish_pinned_word(prompt_gate_ready(), word);
    });
    try {
        if (const auto hold = testing::prompt_hold_ms.exchange(0); hold > 0) {
            // A gate whose word never comes: the device waits for the whole bound, as behind work of that length, and copies nothing.
            // (Behind a host function the driver lets this thread enqueue no further, so the call was never left waiting.)
            std::uint32_t* never = gate_ready() + 24;
            never[0]             = 0;
            never[4]             = 1;
            upload_pinned_when(never, never, 16, never, never + 4, nullptr, nullptr, DeviceFault{}, device_.stream,
                               static_cast<std::uint64_t>(hold) * 1'000'000U);
        }
        run(1, width, logit_columns, chunk, vision, streamed, &gate);
    } catch (...) {
        reader.join();
        if (done != nullptr) { done->record(device_.stream); }
        throw;
    }
    reader.join();
    if (done != nullptr) { done->record(device_.stream); }
    if (failed) { std::rethrow_exception(failed); }
}

} // namespace infernix::models::qwen4::detail
