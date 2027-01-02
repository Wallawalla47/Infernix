#include "runtime/expert_offload/retire_writers.h"
#include "runtime/expert_offload/expert_stream.h"

#include "core/copy_batch.h"
#include "core/device.h"
#include "ops/offloaded_sparse_moe/csf_expand.h"
#include "runtime/contract/execution.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::runtime::expert_offload {
namespace {

constexpr std::size_t kAlign = 256;

std::size_t align_up(std::size_t bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; }

} // namespace

ExpertStream::ExpertStream(std::uint32_t layers, std::uint32_t experts, std::uint64_t record_stride, RecordOf record_of,
                           bool one_allocation, Hold hold, std::vector<std::uint64_t> host_strides, SsdReads ssd)
    : experts_(experts), layers_(layers), stride_(record_stride), host_strides_(std::move(host_strides)),
      record_of_(std::move(record_of)), hold_(std::move(hold)), one_allocation_(one_allocation), ssd_(std::move(ssd)) {
    if (experts_ == 0 || layers_ == 0 || stride_ == 0 || stride_ % 16 != 0 || !record_of_) {
        throw std::invalid_argument("expert stream: empty geometry or unaligned records");
    }
    if (ssd_.layer_cap && (!ssd_.read || !ssd_.wait || !ssd_.release)) {
        throw std::invalid_argument("expert stream: stream slots without their reads");
    }
    ssd_planned_.resize(layers_);
    ssd_slots_.resize(layers_);
    ssd_requested_.assign(layers_, 0);
    if (!host_strides_.empty() &&
        (host_strides_.size() != layers_ ||
         std::any_of(host_strides_.begin(), host_strides_.end(), [&](std::uint64_t s) { return s == 0 || s > stride_ || s % 16 != 0; }))) {
        throw std::invalid_argument("expert stream: a bank's record stride exceeds the ring's slots");
    }
    tables_host_ = PinnedHostBuffer(static_cast<std::size_t>(layers_) * experts_ * sizeof(std::int32_t));
    // Host bookkeeping first: its allocations cannot then fail between creating CUDA handles and the cleanup scope.
    streams_.assign(layers_, 0);
    complete_.assign(layers_, 0);
    guessed_.assign(layers_, 0);
    ahead_.assign(layers_, 0);
    try {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&start_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&uploaded_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&drained_, cudaEventDisableTiming));
        landed_.resize(layers_);
        consumed_.resize(layers_);
        for (std::uint32_t l = 0; l < layers_; ++l) {
            CUDA_CHECK(cudaEventCreateWithFlags(&landed_[l], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&consumed_[l], cudaEventDisableTiming));
        }
    } catch (...) {
        release();
        throw;
    }
}

ExpertStream::~ExpertStream() { release(); }

void ExpertStream::release() noexcept {
    if (stream_ != nullptr) { (void)cudaStreamSynchronize(stream_); }
    if (expand_stream_ != nullptr) {
        (void)cudaStreamSynchronize(expand_stream_);
        (void)cudaStreamDestroy(expand_stream_);
    }
    if (copied_ != nullptr) { (void)cudaEventDestroy(copied_); }
    if (expanded_ != nullptr) { (void)cudaEventDestroy(expanded_); }
    if (drained_ != nullptr) { (void)cudaEventDestroy(drained_); }
    for (auto event : bounced_) {
        if (event != nullptr) { (void)cudaEventDestroy(event); }
    }
    for (auto event : landed_) {
        if (event != nullptr) { (void)cudaEventDestroy(event); }
    }
    for (auto event : consumed_) {
        if (event != nullptr) { (void)cudaEventDestroy(event); }
    }
    if (uploaded_ != nullptr) { (void)cudaEventDestroy(uploaded_); }
    if (start_ != nullptr) { (void)cudaEventDestroy(start_); }
    if (stream_ != nullptr) { (void)cudaStreamDestroy(stream_); }
}

void ExpertStream::set_staging(Staging staging) {
    if (active_) { throw std::logic_error("expert stream: staging changed during a chunk"); }
    if (staging.per_part > 0 && (!staging.unpinned || !staging.slot || !staging.copy)) {
        throw std::invalid_argument("expert stream: incomplete staging");
    }
    staging_ = std::move(staging);
    for (auto& event : bounced_) {
        if (event == nullptr && staging_.per_part > 0) { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
    }
}

void ExpertStream::set_csf(std::vector<ops::offloaded_moe::csf::BankTables> tables,
                           const ops::offloaded_moe::ExpertShape& shape) {
    if (active_ || tables.size() != layers_ || !ops::offloaded_moe::registered_shape(shape)) {
        throw std::logic_error("expert stream: CSF banks are set between chunks, one per layer");
    }
    csf_tables_ = std::move(tables);
    start_expansions(shape);
}

void ExpertStream::set_tier_csf(TableOf table_of, const ops::offloaded_moe::ExpertShape& shape) {
    if (active_ || !table_of || !ops::offloaded_moe::registered_shape(shape)) {
        throw std::logic_error("expert stream: the tier's CSF slots are set between chunks");
    }
    tier_table_ = std::move(table_of);
    start_expansions(shape);
}

void ExpertStream::start_expansions(const ops::offloaded_moe::ExpertShape& shape) {
    csf_shape_ = shape;
    csf_words_ = static_cast<std::uint32_t>(ops::offloaded_moe::csf::Geometry::of(shape).table_words());
    if (expand_stream_ == nullptr) {
        // The greatest priority: a layer's MoE waits for its expansions.
        int least = 0, greatest = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
        CUDA_CHECK(cudaStreamCreateWithPriority(&expand_stream_, cudaStreamNonBlocking, greatest));
        CUDA_CHECK(cudaEventCreateWithFlags(&copied_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&expanded_, cudaEventDisableTiming));
    }
}

bool ExpertStream::takes(std::uint32_t layer, std::uint32_t e, std::uint32_t taken, std::uint32_t& staged) const {
    if (taken >= half_) { return false; }
    if (record_of_(layer, e) != nullptr) { return true; }
    if (staged < staging_.per_part && staging_.unpinned && staging_.unpinned(layer, e) != nullptr) {
        ++staged;
        return true;
    }
    return false;
}

std::uint32_t ExpertStream::slots_in(std::size_t bytes) const noexcept {
    const std::size_t tables = align_up(static_cast<std::size_t>(layers_) * experts_ * sizeof(std::int32_t));
    if (bytes <= tables) { return 0; }
    return static_cast<std::uint32_t>((bytes - tables) / stride_) & ~1U;
}

void ExpertStream::begin(DeviceSpan ring, const std::int32_t* residency, cudaStream_t compute, bool gated, bool ssd) {
    if (active_) { throw std::logic_error("expert stream: a chunk is already streaming"); }
    const std::uint32_t slots = slots_in(ring.bytes);
    if (slots < 2 || ring.data == nullptr) { throw std::invalid_argument("expert stream: the ring holds no slots"); }
    half_    = slots / 2;
    tables_  = static_cast<std::int32_t*>(ring.data);
    records_ = static_cast<std::uint8_t*>(ring.data) +
               align_up(static_cast<std::size_t>(layers_) * experts_ * sizeof(std::int32_t));
    // The previous chunk's table upload may still be pending: its pinned source is rewritten now.
    if (uploading_) { CUDA_CHECK(cudaEventSynchronize(uploaded_)); }
    // A gated chunk's rows upload on the copy stream: the previous chunk's must have left them.
    if (gated_) { CUDA_CHECK(cudaStreamSynchronize(stream_)); }
    gated_     = gated;
    residency_ = residency;
    for (std::uint32_t l = 0; l < layers_; ++l) { // a gated chunk streams no SSD-only expert
        ssd_planned_[l].clear();
        ssd_slots_[l].clear();
        ssd_requested_[l] = 0;
    }
    std::fill(guessed_.begin(), guessed_.end(), std::uint8_t{0});
    std::fill(ahead_.begin(), ahead_.end(), 0U);
    // No expert has a slot until its layer's row arrives. The ring's bytes are the lender's records: a row whose upload the device
    // lost (out of memory) would send the kernels to addresses made of weights before a wait reports the loss.
    CUDA_CHECK(cudaMemsetAsync(tables_, 0xFF, static_cast<std::size_t>(layers_) * experts_ * sizeof(std::int32_t), compute));
    if (gated) {
        uploading_ = false;
        std::fill(streams_.begin(), streams_.end(), std::uint8_t{0});
        std::fill(complete_.begin(), complete_.end(), std::uint8_t{0});
        CUDA_CHECK(cudaEventRecord(start_, compute));
        CUDA_CHECK(cudaStreamWaitEvent(stream_, start_, 0));
        active_ = true;
        return;
    }
    auto* tables = static_cast<std::int32_t*>(tables_host_.data());
    // Stream slots are held from a layer's read request to its copy's landing: about kReadAhead + 2
    // layers' worth at once, so each layer takes at most that share of its record size's slots.
    for (std::uint32_t l = 0; l < layers_; ++l) {
        const std::uint32_t ssd_cap = ssd && ssd_.layer_cap ? ssd_.layer_cap(l) : 0;
        std::int32_t* row = tables + static_cast<std::size_t>(l) * experts_;
        const std::int32_t* frames = residency + static_cast<std::size_t>(l) * experts_;
        std::uint32_t taken = 0, staged = 0;
        bool complete = true;
        for (std::uint32_t e = 0; e < experts_; ++e) {
            row[e] = -1;
            if (frames[e] >= 0) { continue; }
            if (taken >= half_) {
                complete = false;
                continue;
            }
            if (takes(l, e, taken, staged)) { // a pinned record, or an unpinned one while staging has room
                row[e] = static_cast<std::int32_t>((l % 2) * half_ + taken++);
                if (hold_) { hold_(l, e); }
            } else if (record_of_(l, e) == nullptr && (!staging_.unpinned || staging_.unpinned(l, e) == nullptr) &&
                       ssd_planned_[l].size() < ssd_cap) { // SSD-only: a stream read
                row[e] = static_cast<std::int32_t>((l % 2) * half_ + taken++);
                ssd_planned_[l].emplace_back(e, row[e]);
            } else {
                complete = false;
            }
        }
        ssd_slots_[l].assign(ssd_planned_[l].size(), -1);
        streams_[l]  = taken > 0 ? 1 : 0;
        complete_[l] = complete ? 1 : 0;
    }
    const std::size_t table_bytes = static_cast<std::size_t>(layers_) * experts_ * sizeof(std::int32_t);
    // Read by the SMs (upload_pinned): the compute stream's table never waits behind the ring's own
    // copies on the copy engine (W7).
    upload_pinned(tables_, tables_host_.data(), table_bytes, compute);
    CUDA_CHECK(cudaEventRecord(uploaded_, compute));
    uploading_ = true;
    // The ring's previous readers (the last chunk's experts, the lender's last use) come first.
    CUDA_CHECK(cudaEventRecord(start_, compute));
    CUDA_CHECK(cudaStreamWaitEvent(stream_, start_, 0));
    active_ = true;
    // A failed first enqueue (a read request, a copy) ends the chunk here: the caller's span is not active yet,
    // so it would not end it, and the next chunk would find the stream still streaming.
    try {
        enqueue(0);
        if (layers_ > 1) { enqueue(1); }
    } catch (...) {
        end(compute);
        throw;
    }
}

std::uint32_t ExpertStream::plan_layer(std::uint32_t layer, std::span<const std::int32_t> columns,
                                       std::span<const std::uint8_t> cpu) {
    if (!active_ || !gated_ || layer >= layers_ || columns.size() < experts_ || cpu.size() < experts_) {
        throw std::logic_error("expert stream: plan_layer outside a gated chunk");
    }
    auto* row                  = static_cast<std::int32_t*>(tables_host_.data()) + static_cast<std::size_t>(layer) * experts_;
    const std::int32_t* frames = residency_ + static_cast<std::size_t>(layer) * experts_;
    // A guessed layer's row already holds the slots plan_ahead filled (and -1 elsewhere).
    const bool guessed         = guessed_[layer] != 0;
    const std::uint32_t ahead  = ahead_[layer];
    std::uint32_t taken        = ahead, staged = 0;
    for (std::uint32_t e = 0; e < experts_; ++e) {
        if (guessed && row[e] >= 0) { // copied ahead: the slot stays, routed or not
            stats_.ahead_used += columns[e] > 0 ? 1U : 0U;
            if (columns[e] > ahead_rows_) {
                ++stats_.heavy;
                ++stats_.heavy_ahead;
            }
            continue;
        }
        if (guessed && columns[e] > ahead_rows_ && frames[e] < 0) { ++stats_.heavy; }
        // An SSD-only expert has no host record to copy: the CPU or the fetch channel serves it.
        const bool copy = columns[e] > 0 && frames[e] < 0 && cpu[e] == 0 && takes(layer, e, taken, staged);
        row[e]          = copy ? static_cast<std::int32_t>((layer % 2) * half_ + taken++) : -1;
        if (copy && hold_) { hold_(layer, e); }
    }
    if (guessed) { stats_.late += taken - ahead; }
    streams_[layer] = 1; // the MoE waits for the table upload even when nothing is copied
    // The half's previous readers (layer - 2's experts) release it first; the table rides ahead of
    // the copies on the copy stream, so the layer's landed event covers both (and the copies ahead,
    // enqueued earlier on the same stream).
    if (layer >= 2) { CUDA_CHECK(cudaStreamWaitEvent(stream_, consumed_[layer - 2], 0)); }
    CUDA_CHECK(cudaMemcpyAsync(tables_ + static_cast<std::size_t>(layer) * experts_, row, experts_ * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream_));
    enqueue(layer, ahead);
    return taken - ahead;
}

std::uint32_t ExpertStream::plan_ahead(std::uint32_t layer, std::span<const std::int32_t> guess, std::int32_t rows,
                                       std::uint32_t most) {
    if (!active_ || !gated_ || layer >= layers_ || guess.size() < experts_ || rows < 0 || guessed_[layer] != 0) {
        throw std::logic_error("expert stream: plan_ahead outside a gated chunk");
    }
    auto* row                  = static_cast<std::int32_t*>(tables_host_.data()) + static_cast<std::size_t>(layer) * experts_;
    const std::int32_t* frames = residency_ + static_cast<std::size_t>(layer) * experts_;
    // Non-resident experts with a pinned record (an unpinned one would hold the host at the bounce);
    // the heaviest guesses when there are more than the limit.
    pick_.clear();
    for (std::uint32_t e = 0; e < experts_; ++e) {
        if (guess[e] > rows && frames[e] < 0 && record_of_(layer, e) != nullptr) { pick_.emplace_back(guess[e], e); }
    }
    const std::uint32_t limit = most > 0 ? std::min(most, half_) : half_;
    if (pick_.size() > limit) {
        std::nth_element(pick_.begin(), pick_.begin() + limit, pick_.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        pick_.resize(limit);
    }
    // In ascending ids, so adjacent records of one allocation copy as one run.
    std::sort(pick_.begin(), pick_.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    std::fill(row, row + experts_, -1);
    std::uint32_t taken = 0;
    for (const auto& pick : pick_) {
        row[pick.second] = static_cast<std::int32_t>((layer % 2) * half_ + taken++);
        if (hold_) { hold_(layer, pick.second); }
    }
    guessed_[layer] = 1;
    ahead_[layer]   = taken;
    ahead_rows_     = rows;
    stats_.ahead += taken;
    if (taken > 0) {
        streams_[layer] = 1;
        enqueue(layer); // behind the release of layer - 2's half
    }
    return taken;
}

void ExpertStream::mask_ahead(std::uint32_t layer, std::span<std::int32_t> columns) const {
    if (!active_ || !gated_ || layer >= layers_ || ahead_[layer] == 0) { return; }
    const auto* row = static_cast<const std::int32_t*>(tables_host_.data()) + static_cast<std::size_t>(layer) * experts_;
    const std::size_t n = std::min<std::size_t>(experts_, columns.size());
    for (std::size_t e = 0; e < n; ++e) {
        if (row[e] >= 0) { columns[e] = 0; }
    }
}

std::uint32_t ExpertStream::uncovered(std::uint32_t layer) const noexcept {
    if (!active_ || residency_ == nullptr || layer >= layers_) { return 0; }
    const auto* row            = static_cast<const std::int32_t*>(tables_host_.data()) + static_cast<std::size_t>(layer) * experts_;
    const std::int32_t* frames = residency_ + static_cast<std::size_t>(layer) * experts_;
    std::uint32_t n = 0;
    for (std::uint32_t e = 0; e < experts_; ++e) { n += row[e] < 0 && frames[e] < 0 ? 1U : 0U; }
    return n;
}

const std::int32_t* ExpertStream::slots(std::uint32_t layer) const noexcept {
    return tables_ + static_cast<std::size_t>(layer) * experts_;
}

bool ExpertStream::release_landed(bool wait) {
    bool released = false;
    while (!ssd_held_.empty()) {
        const std::uint32_t l = ssd_held_.front();
        if (wait && !released) {
            CUDA_CHECK(cudaEventSynchronize(landed_[l]));
        } else {
            const cudaError_t status = event_state(landed_[l]);
            if (status == cudaErrorNotReady) {
                (void)cudaGetLastError();
                break;
            }
            CUDA_CHECK(status);
        }
        for (std::int32_t& s : ssd_slots_[l]) {
            if (s >= 0) { ssd_.release(s); }
            s = -1;
        }
        ssd_held_.erase(ssd_held_.begin());
        released = true;
    }
    return released;
}

void ExpertStream::request_reads(std::uint32_t layer) {
    if (layer >= layers_ || ssd_requested_[layer] != 0) { return; }
    ssd_requested_[layer] = 1;
    for (std::size_t i = 0; i < ssd_planned_[layer].size(); ++i) {
        std::int32_t s = ssd_.read(layer, ssd_planned_[layer][i].first);
        // Slots come back as earlier layers' copies land (a layer's share always fits once they have).
        while (s < 0) {
            if (!release_landed(true)) {
                throw runtime::RecoverableExecutionError("expert stream: no slot came free for layer " + std::to_string(layer) + "'s records");
            }
            s = ssd_.read(layer, ssd_planned_[layer][i].first);
        }
        ssd_slots_[layer][i] = s;
    }
}

void ExpertStream::enqueue(std::uint32_t layer, std::uint32_t first) {
    if (layer >= 2) { CUDA_CHECK(cudaStreamWaitEvent(stream_, consumed_[layer - 2], 0)); }
    // The stream reads of this layer and the next kReadAhead (the drive reads while these copy).
    (void)release_landed(false);
    for (std::uint32_t l = layer; l <= layer + kReadAhead && l < layers_; ++l) { request_reads(l); }
    const auto* row = static_cast<const std::int32_t*>(tables_host_.data()) + static_cast<std::size_t>(layer) * experts_;
    // Slots before `first` were copied by an earlier enqueue of this layer (plan_ahead's).
    const std::int32_t lowest = static_cast<std::int32_t>((layer % 2) * half_ + first);
    // Runs of consecutive experts in consecutive slots and adjacent records of one allocation: one
    // copy per run (a copy may not span two pinned allocations, even adjacent ones), all enqueued as
    // one batch so the host does not wait on the copy queue.
    CopyBatch copies(stream_, CopyBatch::Destinations::Distinct); // each expert has a slot of its own
    try {
        enqueue_copies(layer, row, lowest, copies);
    } catch (...) {
        // RX-985: copies that read this layer's SSD slots (or the bounce) may be queued (the flush, or an overlap's
        // early one) while landed_[layer] does not follow them, or is an earlier enqueue's of the layer: nothing may
        // return those sources before the copy queue has read them. A queue that cannot be drained keeps the layer's
        // slots for good.
        if (copies.calls() != 0 && cudaStreamSynchronize(stream_) != cudaSuccess) {
            (void)cudaGetLastError();
            for (std::int32_t& s : ssd_slots_[layer]) { s = -1; } // quarantined: never released
        }
        throw;
    }
}

void ExpertStream::enqueue_copies(std::uint32_t layer, const std::int32_t* row, std::int32_t lowest, CopyBatch& copies) {
    std::size_t next_ssd = 0; // ssd_planned_[layer] is in ascending expert order, as `row`
    staged_.clear();
    // A bank whose records are narrower than the ring's slots (a GGUF import's layer) copies record by
    // record; equal strides copy runs. A CSF bank's records copy one by one, each its compressed bytes, and are
    // expanded in their slots once copied.
    const std::uint64_t host = host_strides_.empty() ? stride_ : host_strides_[layer];
    const ops::offloaded_moe::csf::BankTables* csf = csf_tables_.empty() || !csf_tables_[layer] ? nullptr : &csf_tables_[layer];
    ops::offloaded_moe::csf::InPlaceJobs expansions;
    std::vector<ops::offloaded_moe::csf::InPlaceJob>& jobs = expansions_;
    jobs.clear();
    // A stream read's record, `at` of ssd_planned_[layer], once landed (the host waits for the drive here).
    const auto copy_read = [&](std::size_t at) {
        const std::uint8_t* source = ssd_.wait(ssd_slots_[layer][at]);
        // As a failed read of a decode round (ExpertOffload::check_error): the unit's requests fail and the Engine
        // keeps serving. The record is not copied and its layer's experts are not enqueued, so no kernel reads
        // it; the caller ends the stream (end) on the way out.
        if (source == nullptr) {
            throw RecoverableExecutionError("expert stream: layer " + std::to_string(layer) +
                                            ": an SSD-only expert's record could not be read");
        }
        const std::size_t bytes = host_strides_.empty() ? stride_ : host_strides_[layer];
        copies.add(records_ + static_cast<std::size_t>(row[ssd_planned_[layer][at].first]) * stride_, source, bytes);
        stats_.streamed += 1;
        stats_.ssd += 1;
        stats_.bytes += bytes;
        ++stats_.copies;
    };
    late_.clear();
    for (std::uint32_t e = 0; e < experts_;) {
        if (row[e] < lowest) {
            ++e;
            continue;
        }
        if (next_ssd < ssd_planned_[layer].size() && ssd_planned_[layer][next_ssd].first == e) {
            // One still on its way waits behind the records that are here.
            if (ssd_.landed && !ssd_.landed(ssd_slots_[layer][next_ssd])) {
                late_.push_back(next_ssd);
            } else {
                copy_read(next_ssd);
            }
            ++next_ssd;
            ++e;
            continue;
        }
        const std::uint8_t* source = record_of_(layer, e);
        if (source == nullptr) { // an unpinned record: bounced below
            staged_.emplace_back(records_ + static_cast<std::size_t>(row[e]) * stride_, staging_.unpinned(layer, e));
            ++e;
            continue;
        }
        // A CSF record (a bank's, or the tier's compressed slot): its compressed bytes, expanded in its ring slot.
        const std::uint32_t* host_table   = nullptr;
        const std::uint32_t* device_table = nullptr;
        if (csf != nullptr) {
            const std::size_t at = static_cast<std::size_t>(e) * csf_words_;
            host_table           = csf->host + at;
            device_table         = csf->device + at;
        } else if (tier_table_) {
            host_table = device_table = tier_table_(layer, e);
        }
        if (host_table != nullptr) {
            const std::size_t bytes = host_table[csf_words_ - 1];
            std::uint8_t* slot      = records_ + static_cast<std::size_t>(row[e]) * stride_;
            copies.add(slot, source, bytes);
            jobs.push_back({slot, device_table});
            stats_.streamed += 1;
            stats_.bytes += bytes;
            ++stats_.copies;
            ++e;
            continue;
        }
        std::uint32_t end = e + 1;
        while (host == stride_ && one_allocation_ && !tier_table_ && end < experts_ && row[end] == row[end - 1] + 1 &&
               record_of_(layer, end) == source + static_cast<std::size_t>(end - e) * stride_) {
            ++end;
        }
        const std::size_t bytes = static_cast<std::size_t>(end - e) * host;
        copies.add(records_ + static_cast<std::size_t>(row[e]) * stride_, source, bytes);
        stats_.streamed += end - e;
        stats_.bytes += bytes;
        ++stats_.copies;
        e = end;
    }
    if (!staged_.empty()) {
        // The layer's part of the bounce: free once its last DMA (layer - 4's, or an earlier
        // chunk's) has read it; the host fills it, then the DMA reads it in stream order.
        const std::uint32_t h = layer % kBounceParts;
        if (bounce_used_[h]) { CUDA_CHECK(cudaEventSynchronize(bounced_[h])); }
        fill_.clear();
        for (std::size_t i = 0; i < staged_.size(); ++i) {
            fill_.emplace_back(staging_.slot(h * staging_.per_part + static_cast<std::uint32_t>(i)), staged_[i].second);
        }
        staging_.copy(fill_);
        for (std::size_t i = 0; i < staged_.size(); ++i) { copies.add(staged_[i].first, fill_[i].first, host); }
        stats_.streamed += staged_.size();
        stats_.bytes += staged_.size() * host;
        stats_.staged += staged_.size();
        stats_.copies += staged_.size();
    }
    copies.flush();
    if (!staged_.empty()) {
        const std::uint32_t h = layer % kBounceParts;
        CUDA_CHECK(cudaEventRecord(bounced_[h], stream_));
        bounce_used_[h] = true;
    }
    // The copies above run while the drive reads the rest; each time one has landed, those that have too go with it.
    while (!late_.empty()) {
        copy_read(late_.front());
        late_.erase(late_.begin());
        std::erase_if(late_, [&](std::size_t at) {
            if (!ssd_.landed(ssd_slots_[layer][at])) { return false; }
            copy_read(at);
            return true;
        });
        copies.flush();
    }
    if (csf != nullptr || tier_table_) {
        // Every enqueue of a CSF layer (every layer of a CSF tier) lands on the expansion stream, after its copies and
        // any earlier enqueue's expansions of the layer (a gated chunk's copies ahead), even when it copies nothing.
        CUDA_CHECK(cudaEventRecord(copied_, stream_));
        CUDA_CHECK(cudaStreamWaitEvent(expand_stream_, copied_, 0));
        for (std::size_t at = 0; at < jobs.size(); at += ops::offloaded_moe::csf::kMaxInPlaceJobs) {
            expansions.count = static_cast<int>(std::min<std::size_t>(ops::offloaded_moe::csf::kMaxInPlaceJobs, jobs.size() - at));
            std::copy_n(jobs.begin() + static_cast<std::ptrdiff_t>(at), expansions.count, expansions.job);
            ops::offloaded_moe::csf::expand_in_place(csf_shape_, expansions, expand_stream_);
        }
        CUDA_CHECK(cudaEventRecord(landed_[layer], expand_stream_));
    } else {
        CUDA_CHECK(cudaEventRecord(landed_[layer], stream_));
    }
    if (!ssd_planned_[layer].empty()) { ssd_held_.push_back(layer); } // its slots return once landed
}

void ExpertStream::require_retired() const {
    if (active_ || quarantined_) { throw std::runtime_error("expert stream: ring still owned by GPU writers"); }
}

bool ExpertStream::end(cudaStream_t compute) noexcept {
    if (quarantined_) { return false; }
    if (!active_) { return true; }
    // A cancellation can leave writes for unreached layers. Return the
    // ring ordered after compute only once both edges are installed, or
    // after the writers have demonstrably finished on the error path.
    const auto retirement = retire_writers(expand_stream_ != nullptr, [&](bool expansion) {
        const auto event = expansion ? expanded_ : drained_;
        CUDA_CHECK(cudaEventRecord(event, expansion ? expand_stream_ : stream_));
        CUDA_CHECK(cudaStreamWaitEvent(compute, event, 0));
    }, [&](bool expansion) noexcept {
        const auto status = cudaStreamSynchronize(expansion ? expand_stream_ : stream_);
        if (status != cudaSuccess) { (void)cudaGetLastError(); }
        return status == cudaSuccess;
    });
    if (retirement == Retirement::Quarantined) {
        quarantined_ = true;
        return false;
    }
    active_ = false;
    // Every read requested is waited for (a read in flight still writes its slot), every copy has
    // landed (the chunk's work waited for each), then the slots go back. Each slot on its own, so
    // one failed wait or release (after a failed call) does not keep the others lent.
    for (std::uint32_t l = 0; l < layers_; ++l) {
        for (std::int32_t& s : ssd_slots_[l]) {
            if (s >= 0 && std::find(ssd_held_.begin(), ssd_held_.end(), l) == ssd_held_.end()) {
                try {
                    (void)ssd_.wait(s);
                    ssd_.release(s);
                } catch (...) {}
                s = -1;
            }
        }
    }
    try {
        while (release_landed(true)) {}
    } catch (...) {}
    return true;
}

void ExpertStream::before_experts(std::uint32_t layer, cudaStream_t compute) {
    if (active_ && streams_[layer] != 0) { CUDA_CHECK(cudaStreamWaitEvent(compute, landed_[layer], 0)); }
}

void ExpertStream::after_experts(std::uint32_t layer, cudaStream_t compute) {
    if (!active_) { return; }
    CUDA_CHECK(cudaEventRecord(consumed_[layer], compute));
    if (!gated_ && layer + 2 < layers_) { enqueue(layer + 2); }
}

} // namespace infernix::runtime::expert_offload
