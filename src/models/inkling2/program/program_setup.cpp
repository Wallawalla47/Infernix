#include "models/inkling2/program/program_impl.h"

namespace infernix::models::inkling2::detail {

ProgramImpl::ProgramImpl(const Parameters& parameters, DeviceContext& device, ProgramOptions options) : p_(parameters), c_(parameters.model.config().text), device_(device), o_(std::move(options)), plan_(Program::plan_device(o_, parameters.model.config())), shadows_(tree_shadow_lanes(o_)), physical_lanes_(o_.max_concurrency + shadows_), forward_(parameters, static_cast<std::int32_t>(physical_lanes_), forward_capacity(o_), expert_activation(o_), o_.a8, o_.window_codec, o_.bf16_logits), vocab_(static_cast<std::int32_t>(c_.vocab_size)), lanes_(o_.max_concurrency), sampling_(ops::sampling_workspace_capacity_bytes(vocab_, 1, static_cast<std::int32_t>(kMaximumConcurrency)) + 4096), host_(align_256(sizeof(ops::SamplingConfig) * kMaxSampleRows) + 3 * align_256(4 * kMaxSampleRows) + align_256(4) + align_256(4 * kMaximumConcurrency)) {
        forward_.set_prompt_paths(o_.prompt_pv16, o_.prompt_int8_scores);
        const StateLayout& layout = forward_.layout();
        const std::uint32_t pages = pages_per_lane(o_.max_context);
        if (o_.lossless) {
            lossless_ = std::make_unique<LosslessForward>(p_, lossless_columns(o_), o_.reference, lossless_keys(o_),
                                          o_.bf16_logits);
        } else if (o_.causal_scoring) { // ScoreOptions::prompt_hidden_states: BF16 [layers][H]
            score_hidden_ = DeviceBuffer(static_cast<std::size_t>(c_.num_hidden_layers) * c_.hidden_size * 2);
            score_beginning_.emplace(o_.prefill_chunk);
        }
        if (o_.dynamic_ablation) {
            // The gate's one byte a lane (ResidualCut::lane_on), every lane stock until a probe cuts it, and the probe's
            // pinned rows ([lanes][H] BF16) the host scores.
            const auto* ablate = p_.model.ablate();
            if (o_.lossless || ablate == nullptr || !ablate->sidecar.gate || (!p_.ablate && !ablate->gate_only()) || o_.gate_end_token < 0 ||
o_.gate_user_token < 0) {
throw std::invalid_argument("Inkling 2: --dynamic-ablation on needs --ablate with a gated sidecar, off "
                            "the lossless route");
            }
            gate_ = &*ablate->sidecar.gate;
            if (gate_->direction.size() != gate_->layers.size() * c_.hidden_size || gate_->weights.size() != gate_->layers.size()) {
throw std::logic_error("Inkling 2: the gate's rows");
            }
            gate_mask_ = DeviceBuffer(align_256(lanes_.size()));
            gate_mask_.fill(0);
            gate_host_.emplace(lanes_.size() * gate_->layers.size() * c_.hidden_size * 2);
            forward_.set_gate_mask(static_cast<const std::uint8_t*>(gate_mask_.p));
        }
        // The state of every physical lane: the logical lanes', then tree verification's shadow lanes'.
        // Zeroed: attention multiplies a masked key's V by zero, and a snapshot of a short text or a shadow lane's copy leaves the window
        // rows behind its frontier as they are, which must be numbers.
        images_ = DeviceBuffer(static_cast<std::size_t>(layout.lane_words) * 2 * physical_lanes_);
        images_.fill(0);
        if (o_.window_codec != ops::inkling2::KvCodec::Bf16) {
            if (o_.lossless) { throw std::invalid_argument("Inkling 2: the lossless route keeps BF16 windows"); }
            // The quantized windows' codes and side records, zeroed (zero scales decode zero codes to zero).
            window_codes_ = DeviceBuffer(static_cast<std::size_t>(window_code_bytes(layout, o_.window_codec)) * physical_lanes_);
            window_side_  = DeviceBuffer(static_cast<std::size_t>(window_side_bytes(layout, o_.window_codec)) * physical_lanes_);
            window_codes_.fill(0);
            window_side_.fill(0);
            view_.window_codes  = static_cast<std::uint8_t*>(window_codes_.p);
            view_.window_side   = static_cast<std::uint8_t*>(window_side_.p);
            view_.window_planes = 2 * layout.sliding_visits;
        }
        view_.window_codec = o_.window_codec;
        // The full visits' page pool and the lanes' block-table rows (kv_layout), zeroed: a key beyond a lane's frontier
        // is masked, never NaN, and zero scales decode zero codes to zero.
        const KvLayout kv = kv_layout(o_, layout.full_visits);
        kv_backing_       = DeviceBuffer(kv.bytes);
        kv_backing_.fill(0);
        const DeviceSpan span{kv_backing_.p, kv_backing_.bytes};
        pool_   = std::make_unique<DeviceKVPagePool>(span, kv.pool);
        tables_ = std::make_unique<KVExecutionTablePool>(span, kv.tables, *pool_);
        // The scratch page (the lowest) every unmapped table entry names: a row past its lane's frontier is never read.
        std::optional<DeviceKVPageReservation> scratch = pool_->reserve(1);
        if (!scratch) { throw std::logic_error("Inkling 2: the KV pool has no scratch page"); }
        scratch_ = pool_->materialize_one(*scratch);
        for (std::uint32_t i = 0; i < physical_lanes_; ++i) { // a shadow lane's row: a copy of its row's (sync_shadow)
            kv_rows_.push_back(tables_->acquire(static_cast<std::int32_t>(i)));
            tables_->publish_repeated(kv_rows_.back().handle(), scratch_.handle(), pages, device_.stream);
        }
        if (shadows_ != 0) {
            // Each shadow lane's two pages: its copies of a round's last pages, which its row maps in their place.
            std::optional<DeviceKVPageReservation> own = pool_->reserve(2U * shadows_);
            if (!own) { throw std::logic_error("Inkling 2: the KV pool has no shadow pages"); }
            for (std::uint32_t p = 0; p < 2U * shadows_; ++p) { shadow_pages_.push_back(pool_->materialize_one(*own)); }
        }
        kv_lanes_.resize(lanes_.size());
        for (LaneKv& kv : kv_lanes_) { kv.pages.resize(pages); }
        view_.images     = static_cast<std::uint16_t*>(images_.p);
        view_.lane_words = layout.lane_words;
        const std::size_t per_visit = kv_planes_per_visit(o_.kv_codec);
        for (std::int32_t s = 0; s < layout.full_visits; ++s) {
            const std::size_t at = static_cast<std::size_t>(s) * per_visit;
            view_.pool_k.push_back(static_cast<std::uint16_t*>(pool_->plane(at).data));
            view_.pool_v.push_back(static_cast<std::uint16_t*>(pool_->plane(at + 1).data));
            if (per_visit == 4) {
view_.side_k.push_back(static_cast<std::uint8_t*>(pool_->plane(at + 2).data));
view_.side_v.push_back(static_cast<std::uint8_t*>(pool_->plane(at + 3).data));
            }
        }
        view_.codec        = o_.kv_codec;
        view_.pool_pages   = static_cast<std::int64_t>(pool_->capacity_pages());
        view_.table        = static_cast<const std::int32_t*>(tables_->matrix().data);
        view_.table_stride = static_cast<std::int32_t>(tables_->logical_page_capacity());
        counts_            = DeviceBuffer(static_cast<std::size_t>(vocab_) * 4 * lanes_.size());
        configs_           = DeviceBuffer(sizeof(ops::SamplingConfig) * kMaxSampleRows);
        positions_         = DeviceBuffer(4 * kMaxSampleRows);
        sampled_           = DeviceBuffer(4 * kMaxSampleRows);
        if (const std::uint64_t bytes = mask_bytes(o_, static_cast<std::uint64_t>(vocab_)); bytes != 0) {
            masks_ = DeviceBuffer(bytes);
            host_masks_.emplace(bytes);
        }
        if (const std::uint64_t bytes = constraint_bytes(o_); bytes != 0) {
            constraint_ = DeviceBuffer(bytes);
            constraint_host_.emplace(bytes);
        }
        auto* base         = static_cast<std::byte*>(host_.data());
        host_configs_ = reinterpret_cast<ops::SamplingConfig*>(base);
        base += align_256(sizeof(ops::SamplingConfig) * kMaxSampleRows);
        host_positions_ = reinterpret_cast<std::int32_t*>(base);
        base += align_256(4 * kMaxSampleRows);
        host_sampled_ = reinterpret_cast<std::int32_t*>(base);
        base += align_256(4 * kMaxSampleRows);
        nonfinite_ = reinterpret_cast<std::int32_t*>(base);
        base += align_256(4 * kMaxSampleRows);
        // The MoE's error word, mapped: a down CTA that waited past its bound sets it, and finish_sample reads it after
        // the round's own synchronization (no copy).
        moe_error_  = reinterpret_cast<std::uint32_t*>(base);
        *moe_error_ = 0;
        forward_.set_moe_error_word(moe_error_);
        base += align_256(4);
        host_unpackable_ = reinterpret_cast<std::uint32_t*>(base);
        if (o_.kv_codec == ops::inkling2::KvCodec::Bf16Packed || o_.window_codec == ops::inkling2::KvCodec::Bf16Packed) {
            // bf16p pools or rings: each lane's lowest appended position with no packed form (atomicMin; 0xFFFFFFFF:
            // none).
            unpackable_ = DeviceBuffer(4 * kMaximumConcurrency);
            CUDA_CHECK(cudaMemset(unpackable_.p, 0xFF, 4 * kMaximumConcurrency));
            view_.unpackable = static_cast<std::uint32_t*>(unpackable_.p);
        }
        if (o_.dspark && !o_.causal_scoring) {
            if (!p_.dspark) { throw std::invalid_argument("Inkling 2: --spec dspark needs the drafter's parameters"); }
            if (o_.draft_tokens < 1 || o_.draft_tokens > static_cast<std::uint32_t>(ops::inkling2::kMarkovSteps)) {
throw std::invalid_argument("Inkling 2: DSpark drafts 1-7 tokens a round");
            }
            // The full layer's context: the pool's last two planes (BF16), or last four (INT8: codes then side records),
            // through the lanes' block-table rows.
            const std::size_t planes = pool_->plane_count();
            DSparkPagedContext full{.table = view_.table, .table_stride = view_.table_stride};
            if (dspark_int8(o_.kv_codec)) {
const auto u8 = [&](std::size_t i) { return static_cast<std::uint8_t*>(pool_->plane(i).data); };
full.int8 = {.codes_k = u8(planes - 4), .codes_v = u8(planes - 3), .side_k = u8(planes - 2),
             .side_v = u8(planes - 1)};
            } else {
full.k = static_cast<std::uint16_t*>(pool_->plane(planes - 2).data);
full.v = static_cast<std::uint16_t*>(pool_->plane(planes - 1).data);
            }
            // Its rings at every physical lane: a tree round's verify call appends its context rows on the shadow lanes
            // too, and the accepted path's are copied back (promote_shadow).
            drafter_ = std::make_unique<Drafter>(p_, forward_, static_cast<std::int32_t>(physical_lanes_), o_.max_context,
                                 forward_capacity(o_), full);
        }
        if (o_.dflash2 && !o_.causal_scoring) {
            if (o_.dspark || !p_.dflash2) {
throw std::invalid_argument("Inkling 2: --spec dflash2 needs the companion drafter's parameters alone");
            }
            if (o_.draft_tokens < 1 || o_.draft_tokens > static_cast<std::uint32_t>(DFlash2Drafter::kDrafts)) {
throw std::invalid_argument("Inkling 2: DFlash2 drafts 1-7 tokens a round");
            }
            // Its rings at the logical lanes: a tree round's accepted path commits into its row's (context_into).
            dflash2_ = std::make_unique<DFlash2Drafter>(p_, forward_, static_cast<std::int32_t>(lanes_.size()),
                                        o_.max_context, static_cast<std::int32_t>(o_.draft_tree_nodes));
        }
        if (o_.ngram_draft_tokens != 0 && !o_.causal_scoring) {
            if (o_.lossless || o_.ngram_draft_tokens > kMaxCopyDrafts || o_.ngram_min_match < 4 || o_.ngram_min_match > 64) {
throw std::invalid_argument("Inkling 2: n-gram copies draft 1-15 tokens with a minimum match of 4-64, "
                            "off the lossless route");
            }
            // A proposer a lane, its ring holding a whole context up to the Qwen request index's 2^20 tokens (36 MiB with
            // its buckets, of which it takes what its histories reach; each request's history indexed into it: index_copies), allocated once: a binding empties its
            // lane's (in O(1)) at the lane's first indexing.
            const std::size_t tokens =
std::min<std::size_t>(std::size_t{1} << 20U,
                      std::bit_ceil(std::max<std::size_t>(64, std::size_t{o_.max_context} + 64)));
            for (std::size_t i = 0; i < lanes_.size(); ++i) {
proposers_.push_back(std::make_unique<runtime::speculative::NgramProposer>(tokens, tokens / 2, /*lazy_storage=*/true));
            }
        }
        if (shadows_ != 0) { build_tree_rings(); }
        if (o_.vision) {
            if (!p_.vision || !parameters.model.config().vision) {
throw std::invalid_argument("Inkling 2: --vision needs the tower's parameters");
            }
            // --vision-offload on: the model's pinned tower, streamed through the tower's slots on the transfer stream.
            const auto& host = parameters.model.vision_host();
            vision_ = std::make_unique<VisionTower>(*parameters.model.config().vision, *p_.vision, o_.vision_max_cells,
                                    host ? &*host : nullptr, device_.transfer_stream);
        }
        if (o_.prefix_cache && !o_.causal_scoring) {
            // A snapshot's image: the lane's state image and the drafter's rings (DSpark's sliding ones, DFlash2's).
            runtime::paged_prefix::PrefixCacheConfig config;
            config.model_name = "Inkling 2";
            config.file_magic = {'N', 'I', 'N', 'F', 'I', 'K', '2', 'C'};
            config.taps     = {.max_new_taps   = o_.prefix_max_new_taps,
               .ladder_tokens  = o_.prefix_ladder_tokens,
               .min_gap_tokens = o_.prefix_min_gap_tokens};
            config.kv_pages = pool_->capacity_pages();
            // The source choice's machine model (runtime/prefix_cache/cost.h): the prompt route's rates (prompt_cost) and
            // Host-to-Device at 22 GB/s, an estimate for the PCIe x8 link (restores are not measured yet). It ranks a
            // snapshot against a root start, values snapshots for eviction and prices a coalescing wait (await_sibling).
            config.index.cost                        = prompt_cost_;
            config.index.cost.h2d_bytes_per_second   = 22.0e9;
            config.ssd_bytes                         = o_.prefix_ssd_bytes;
            config.ssd_directory                     = o_.prefix_ssd_directory;
            config.ssd_write_bytes_per_hour          = o_.prefix_ssd_write_bytes_per_hour;
            config.ssd_kept_file                     = o_.prefix_ssd_kept_file;
            config.host_ceiling_bytes                = o_.prefix_host_ceiling_bytes;
            runtime::paged_prefix::LaneImages images;
            const std::size_t lane_bytes = static_cast<std::size_t>(forward_.layout().lane_words) * 2;
            auto* const lane_images      = static_cast<std::byte*>(images_.p);
            // Rings of a row a position, one a head: a part each, of which a snapshot of a shorter text moves the rows it has.
            const auto add_rings = [&](std::byte* base, std::size_t stride, std::size_t bytes, std::size_t heads, std::size_t position) {
                for (std::size_t h = 0; h < heads; ++h) { images.parts.push_back({base + h * (bytes / heads), stride, bytes / heads, position}); }
            };
            constexpr std::size_t kWindowPositions = std::size_t{ops::inkling2::kWindowRingPages} * ops::inkling2::kKeyUnit;
            std::size_t at = 0; // of the lane's image: the conv rings whole, a BF16 window by its heads
            for (const VisitState& v : forward_.layout().visits) {
                if (v.window_k < 0) { continue; }
                const std::size_t first = static_cast<std::size_t>(v.window_k) * 2;
                const std::size_t bytes = 2 * (static_cast<std::size_t>(v.window_v) * 2 - first); // V follows K (build_tree_rings)
                images.parts.push_back({lane_images + at, lane_bytes, first - at});
                add_rings(lane_images + first, lane_bytes, bytes, 2 * ops::inkling2::kKvHeads, ops::inkling2::kHeadDim * 2);
                at = first + bytes;
            }
            if (at < lane_bytes) { images.parts.push_back({lane_images + at, lane_bytes, lane_bytes - at}); }
            for (const DeviceBuffer* window : {&window_codes_, &window_side_}) { // quantized windows (design §7.6)
                if (window->bytes == 0) { continue; }
                const std::size_t bytes = window->bytes / physical_lanes_;
                const std::size_t heads = std::size_t{2} * forward_.layout().sliding_visits * ops::inkling2::kKvHeads;
                add_rings(static_cast<std::byte*>(window->p), bytes, bytes, heads, bytes / heads / kWindowPositions);
            }
            const auto add_drafter = [&](const auto& parts) { // the rings of its lane's last window
                for (const DSparkStatePart& part : parts) {
                    const std::size_t bytes = static_cast<std::size_t>(part.lane_words) * 2;
                    add_rings(reinterpret_cast<std::byte*>(part.base), bytes, bytes, static_cast<std::size_t>(part.heads),
                              static_cast<std::size_t>(part.row_words) * 2);
                }
            };
            if (drafter_) { add_drafter(drafter_->snapshot_parts()); }
            if (dflash2_) { add_drafter(dflash2_->snapshot_parts()); }
            tool_holds_.enable(o_.tool_call_holds);
            if (plan_.capture_stage != 0) {
                if (images.image_bytes() != plan_.capture_stage) { throw std::logic_error("Inkling 2: a snapshot's size and its plan disagree"); }
                capture_stage_       = DeviceBuffer(plan_.capture_stage);
                config.capture_stage = static_cast<std::byte*>(capture_stage_.p);
            }
            prefix_ = std::make_unique<runtime::paged_prefix::PrefixCache>(config, *pool_, images, o_.prefix_host_bytes, device_.stream);
        }
        if (o_.use_cuda_graph && !o_.causal_scoring && !o_.lossless) {
            const std::unique_ptr<VramBudgetSource> graph_vram = open_vram_budget_source(device_.device);
            const VramSnapshot before                          = graph_vram->query();
            capture_decode_graphs();
            capture_round_graphs();
            CUDA_CHECK(cudaStreamSynchronize(device_.stream));
            // Executables the sysmem fallback placed in shared system memory fail the attempt (core/vram_budget.h
            // graph_memory; CU-01), as the Qwen3.5 resident start does: an automatic KV pool starts again with more
            // headroom (inkling2_instance.cpp), an explicit one fails by name instead of every replay reading them
            // over the link. Inkling page-locks nothing during the capture.
            const GraphMemoryReading reading = graph_memory(before, graph_vram->query(), true);
            if (o_.diagnostics.callback) {
                char text[160];
                std::snprintf(text, sizeof(text), "Inkling 2: the startup capture raised shared system memory by %.1f MiB",
                              static_cast<double>(reading.shared_rise) / (1024.0 * 1024.0));
                report(DiagnosticLevel::Debug, text); // never throws (RX-1000)
            }
            if (reading.spilled != 0) {
                throw GraphMemoryExhausted("CUDA Graph preparation: " + std::to_string(reading.spilled >> 20) +
                                           " MiB of the startup executables were placed in shared system memory by "
                                           "the driver's sysmem fallback");
            }
            round_captured_ = false;
            if (o_.diagnostics.callback) {
char text[200];
std::snprintf(text, sizeof(text), "Inkling 2: %u CUDA graphs captured at startup, %.1f MiB (KV pool: %zu planes)",
              graph_executables_.load(std::memory_order_relaxed),
              static_cast<double>(graph_bytes_.load(std::memory_order_relaxed)) / (1024.0 * 1024.0), pool_->plane_count());
report(DiagnosticLevel::Debug, text);
            }
            // Past the plan's allowance the graphs took the device headroom: say so (the allowance is a measured figure).
            if (graph_bytes_.load(std::memory_order_relaxed) > plan_.graphs && o_.diagnostics.callback) {
char text[200];
std::snprintf(text, sizeof(text),
              "Inkling 2: the startup CUDA graphs took %.1f MiB, past their %.1f MiB allowance",
              static_cast<double>(graph_bytes_.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
              static_cast<double>(plan_.graphs) / (1024.0 * 1024.0));
report(DiagnosticLevel::Warning, text);
            }
        }
    }

} // namespace infernix::models::inkling2::detail
