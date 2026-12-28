// The device layout plan, the constructor and the Program's state queries: ProgramImpl's members declared in program_impl.h.

#include "models/qwen4/program/program_impl.h"

#include "core/kv_window_rows.h"

#include <limits>
#include <stdexcept>

namespace infernix::models::qwen4::detail {

DeviceLayout ProgramImpl::plan_device(const ProgramOptions& o, const Config& config, std::int32_t public_tokens) {
    DeviceLayout d = plan_device_pages(o, config, public_tokens, 0);
    if (!o.kv_top_up || !o.resident_experts || d.pool.spec.geometry.device_plane_order != PagedKVPlaneOrder::PageMajor) {
        return d;
    }
    // A topped-up pool's range: its floor and the pages the graph reserve past its fixed 128 MiB would hold (the
    // most top_up_kv can find free, every graph captured at startup taking nothing).
    std::uint64_t page_bytes = 0;
    for (const auto& plane : d.pool.planes) { page_bytes += plane.storage.region.bytes / d.pool.spec.page_group_count; }
    const std::uint64_t reserve =
        internal_reserve(d.bytes.graph_bound, runtime::expert_offload::graph_executable_bytes(), false);
    const std::uint64_t spare = reserve - std::min(reserve, kTopUpKeptBytes);
    const auto extra = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        (spare + page_bytes - 1) / std::max<std::uint64_t>(1, page_bytes), std::uint64_t{0x7FFF0000} / kPagedKVPageSize));
    return extra != 0 ? plan_device_pages(o, config, public_tokens, extra) : d;
}

DeviceLayout ProgramImpl::plan_device_pages(const ProgramOptions& o, const Config& config, std::int32_t public_tokens,
                                          std::uint32_t top_up_pages) {
    const TextConfig& c = config.text;
    // TEMPORARY (INFERNIX_TMP_ROWS_MAX_COLUMNS): a malformed value refuses the plan and the start here, before
    // rows_max_columns() (noexcept, read in the rounds) would fall back to kRowsMaxColumns without a word.
    (void)temporary_switches::integer("INFERNIX_TMP_ROWS_MAX_COLUMNS", kRowsMaxColumns, 2, kRowsColumnLimit);
    if (o.max_concurrency == 0 || o.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Qwen4: max_concurrency must be in [1,8]");
    }
    if (o.max_context == 0 || o.prefill_chunk == 0) {
        throw std::invalid_argument("Qwen4: max_context and prefill_chunk must be nonzero");
    }
    if (o.max_context > c.context_ceiling()) {
        throw std::invalid_argument("Qwen4: max_context " + std::to_string(o.max_context) + " exceeds the " +
                                    std::to_string(c.context_ceiling()) +
                                    " positions of the model (native positions x the YaRN factor, at most "
                                    "1,048,576)");
    }
    if (o.ngram_draft_tokens > 15 ||
        (o.ngram_draft_tokens > 0 && (o.ngram_min_match < 4 || o.ngram_min_match > 64))) {
        throw std::invalid_argument("Qwen4: n-gram drafts must be 0..15 with a minimum match of 4..64");
    }
    if (config.mtp && (o.mtp_draft_tokens == 0 || o.mtp_draft_tokens > 7)) {
        throw std::invalid_argument("Qwen4: MTP needs 1..7 draft tokens");
    }
    // The DFlash2 round machinery's drafter: DFlash2's own, or DSpine2's in its round geometry (dspine2_round_config).
    const std::optional<DFlash2Config> round =
        config.dflash2 ? config.dflash2
                       : (config.dspine2 ? std::optional<DFlash2Config>(dspine2_round_config(*config.dspine2)) : std::nullopt);
    // Verification widths up to 8 keep the dense routes column-invariant (design 11.3).
    if (round && (o.dflash2_draft_tokens == 0 || o.dflash2_draft_tokens > 7 || config.mtp)) {
        throw std::invalid_argument("Qwen4: DFlash2 and DSpine2 need 1..7 draft tokens and no MTP drafter");
    }
    if (config.dspine2 && o.kv_cache == KvCacheStorage::Q4KeyVq2Value) {
        throw std::invalid_argument("Qwen4: the DSpine2 drafter does not read the vector-quantized KV storage (--kv-dtype k4v2)");
    }
    // Its drafts are verified with their laws (sparse acceptance, which serves one token domain).
    if (round &&
        !sparse_acceptance(public_tokens, 1 + std::max(static_cast<std::int32_t>(o.ngram_draft_tokens),
                                                      static_cast<std::int32_t>(o.dflash2_draft_tokens)),
                           static_cast<std::int32_t>(o.max_concurrency))) {
        throw std::invalid_argument("Qwen4: DFlash2 needs the sparse acceptance's token domain");
    }
    DeviceLayout d;
    d.lanes         = static_cast<std::int32_t>(o.max_concurrency);
    d.token_domain  = public_tokens;
    d.mtp           = config.mtp;
    d.head_rows     = config.proposal_rows != 0 ? dim(config.proposal_rows) : dim(c.vocab_size);
    d.chunk         = static_cast<std::int32_t>(std::min(o.prefill_chunk, o.max_context));
    // Without free cache resume every prefill call starts on the GDN prefill's 16-token grid.
    if (!o.free_cache_resume) {
        constexpr auto grid = static_cast<std::int32_t>(kGdnGrid);
        d.chunk             = std::max(grid, d.chunk / grid * grid);
    }
    d.mtp_k         = d.mtp ? static_cast<std::int32_t>(o.mtp_draft_tokens) : 0;
    d.dflash2       = round.has_value();
    d.dspine2       = config.dspine2.has_value();
    d.dspine2_candidates = config.dspine2 ? config.dspine2->candidates : 0;
    d.dflash_k      = d.dflash2 ? static_cast<std::int32_t>(o.dflash2_draft_tokens) : 0;
    d.dflash2_config = round;
    d.chain_width   = 1 + std::max({static_cast<std::int32_t>(o.ngram_draft_tokens), d.mtp_k, d.dflash_k});
    d.max_width     = d.chain_width;
    if (o.ngram_tree_nodes != 0 &&
        (o.ngram_draft_tokens == 0 || o.ngram_tree_nodes < 4 || o.ngram_tree_nodes > 32 || o.ngram_tree_paths < 2 ||
         o.ngram_tree_paths > kNgramTreeMaximumPaths)) {
        throw std::invalid_argument("Qwen4: n-gram trees need n-gram copies, 4..32 tokens and 2.." +
                                    std::to_string(kNgramTreeMaximumPaths) + " paths");
    }
    if (o.draft_tree_nodes != 0 &&
        (!d.dflash2 || d.dflash_k < 1 || o.draft_tree_nodes < static_cast<std::uint32_t>(d.dflash_k) + 2U ||
         o.draft_tree_nodes > static_cast<std::uint32_t>(ops::kSpeculativeTreeMaxNodes) || o.draft_tree_paths < 2 ||
         o.draft_tree_paths > kNgramTreeMaximumPaths)) {
        throw std::invalid_argument("Qwen4: DFlash2 trees need the DFlash2 or DSpine2 drafter, draft tokens + 2..32 tokens "
                                    "and 2.." + std::to_string(kNgramTreeMaximumPaths) + " paths");
    }
    // A tree round verifies one row's paths as rows whose columns together fit one row's widest round
    // (verify_paths), so its records, logits and io need no more columns than a one-row round's. N-gram trees
    // fit the chains' widest round; DFlash2 trees widen it to their paths' columns, at most 16 on resident experts
    // (a round's positions then span at most two KV pages, tree_pages) and 8 on offloaded ones
    // (kOffloadedTreeColumns, within the chains' widest), while copies stay at the chains' (chain_width).
    d.ngram_tree_paths = o.ngram_tree_nodes != 0 ? static_cast<std::int32_t>(o.ngram_tree_paths) : 0;
    d.ngram_tree_nodes = d.ngram_tree_paths != 0
                             ? static_cast<std::int32_t>(std::min<std::uint32_t>(o.ngram_tree_nodes,
                                                                                 static_cast<std::uint32_t>(d.chain_width)))
                             : 0;
    if (o.draft_tree_nodes != 0) {
        const auto paths = static_cast<std::int32_t>(o.draft_tree_paths);
        d.neural_tree_paths   = paths;
        d.neural_tree_columns = std::min(o.resident_experts ? kTreeRoundColumns : kOffloadedTreeColumns,
                                         paths * (1 + d.dflash_k));
        // The most a tree of `paths` leaves holds (the main chain and a full-depth branch for each other leaf),
        // and what fits the round's columns: R >= 2 rows of W columns hold at most 1 + R (W - 1) tokens.
        d.neural_tree_nodes = std::min({static_cast<std::int32_t>(o.draft_tree_nodes), 1 + paths * d.dflash_k,
                                        d.neural_tree_columns - 1, ops::kSpeculativeTreeMaxNodes});
        d.max_width         = std::max(d.chain_width, d.neural_tree_columns);
    }
    d.tree_paths    = std::max(d.ngram_tree_paths, d.neural_tree_paths);
    d.tree_nodes    = std::max(d.ngram_tree_nodes, d.neural_tree_nodes);
    // A prefill group's chunks take a row each, two a lane in a pair call (ProgramImpl::prefill_joins); a packed
    // round's columns one each.
    const bool packed = row_rounds(o, d, d.lanes) && rows_packed(o, d);
    d.io_rows         = std::max({2 * d.lanes, d.tree_paths, packed ? kPackedColumns : 0});
    d.columns       = std::max(d.chunk, d.lanes * d.max_width);
    d.route_columns = std::max(d.columns, d.chunk + kPairTailColumns);
    d.pages_per_row = (dim(o.max_context) + kPagedKVPageSize - 1) / kPagedKVPageSize;
    // Page counts in wide arithmetic: the token sum and its rounding overflow 32 bits at the largest options.
    const std::uint64_t kv_tokens = o.kv_capacity_tokens != 0
                                        ? std::uint64_t{o.kv_capacity_tokens}
                                        : std::uint64_t{o.max_context} * o.max_concurrency;
    std::uint64_t kv_pages_wide   = (kv_tokens + kPagedKVPageSize - 1) / kPagedKVPageSize;
    const std::int32_t lanes = d.lanes, W = d.max_width;
    // The fork is a decode and verification question: those calls keep a block-FP8 bank's exact route whatever the
    // prompt fast paths (Forward::expert_wide_a16: expert-fp8-pair and --a8-activations change prompt calls only),
    // so wide_a16(o), the prompt calls' route, would give the MXFP8 routes' 8 columns and 64 slots.
    d.fork_columns   = !o.resident_experts && (o.expert_ram_bytes == 0 || o.expert_ram_exclusive)
                           ? ops::moe_narrow_call_columns(c.expert_format, ops::offloaded_moe::WideA16::kExact)
                           : 0;
    d.verify_rows    = verify_rows(o, d, lanes);
    d.verify_columns = verify_columns(o, d, lanes);
    d.round_columns  = round_columns(o, d, lanes);
    // One copy-on-write page per lane, so a whole-extent resume always fits (design §19.3.1).
    if (o.prefix_cache) { kv_pages_wide += static_cast<std::uint32_t>(lanes); }
    // A tree round's side rows write their columns into copies of the row's last pages: two per side row (a
    // round's max_width <= 16 columns span at most two 64-position pages).
    d.tree_pages = d.tree_paths > 1 ? 2U * static_cast<std::uint32_t>(d.tree_paths - 1) : 0U;
    kv_pages_wide += d.tree_pages;
    const std::uint64_t floor_pages_wide = kv_pages_wide;
    kv_pages_wide += top_up_pages;
    // Before any slot or byte count is computed from them.
    if (kv_pages_wide > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("the KV pool's page count does not fit 32 bits");
    }
    d.kv_pages = static_cast<std::uint32_t>(kv_pages_wide);
    if (top_up_pages != 0) { d.kv_floor_pages = static_cast<std::uint32_t>(floor_pages_wide); }
    const std::size_t width = c.residual_width(), di = c.qsa.index_head_dim, r = c.qsa.compress_ratio;

    // Recurrent state: one slot per lane; the PLE history; one QSA tail slab per attention
    // layer, and one more for the MTP block.
    LayoutBuilder state_builder;
    d.gdn       = plan_linear_attention_state_pool(state_builder, {
                                                                .layers         = c.gdn_layers,
                                                                .conv_channels  = dim(c.gdn.conv_channels()),
                                                                .conv_width     = dim(c.gdn.conv_kernel - 1),
                                                                .value_heads    = dim(c.gdn.value_heads),
                                                                .value_head_dim = dim(c.gdn.value_head_dim),
                                                                .key_head_dim   = dim(c.gdn.key_head_dim),
                                                                .slot_count     = lanes,
                                                                .recurrent_dtype = o.fp16_gdn_state ? DType::FP16
                                                                                                    : DType::FP32,
                                                            });
    d.gdn_bytes = state_builder.finish(256);
    d.ple       = width * c.ple.conv_span() * lanes * 2;
    d.kv_layers = c.attention_layers + (d.mtp ? 1U : 0U);
    d.tails     = d.kv_layers * di * (r - 1) * lanes * 2;
    d.window    = prefix::kv_window_geometry(c, o.kv_cache, d.mtp, static_cast<std::uint32_t>(lanes)).bytes();
    // A tree round's paths together verify at most max_width columns.
    d.held_rows = d.window != 0 && d.tree_paths > 1 ? kv_window_rows_bytes(d.max_width, dim(c.attention.kv_heads)) : 0U;

    // Paged KV: one page group holds 64 positions of every attention layer.
    // The page group's planes, in the order the prefix cache's records also use.
    const prefix::KvPageGeometry kv_geometry = prefix::kv_page_geometry(c, o.kv_cache, d.mtp);
    LayoutBuilder kv_builder;
    d.pool   = plan_device_kv_page_pool(kv_builder, {.page_group_count = d.kv_pages, .geometry = kv_geometry.geometry});
    // Side rows of a tree round map through table rows of their own after the lanes'.
    d.tables = plan_kv_execution_tables(
        kv_builder, {.logical_page_capacity = static_cast<std::uint32_t>(d.pages_per_row),
                     .table_rows            = lanes + std::max(0, d.tree_paths - 1)});
    d.kv = kv_builder.finish(256);
    // Pages [0, n) are a prefix of each page-major plane, so growth maps whole chunks at each plane's end.
    // Resident experts have no frames to grow KV from: the pool is allocated whole.
    d.kv_elastic = !o.resident_experts && d.pool.spec.geometry.device_plane_order == PagedKVPlaneOrder::PageMajor;
    d.kv_base_pages = std::min<std::uint32_t>(d.kv_pages, kKvBaseTokens / kPagedKVPageSize);

    // Per-call inputs, logits and sampling counts.
    const std::size_t heads     = NgramHash(c.ple.ngram, 0).heads();
    const std::size_t row_bytes = (o.ngram_table ? *o.ngram_table : c.ple.table).row_bytes;
    const std::size_t columns   = static_cast<std::size_t>(d.columns);
    const std::size_t mtp_subchunks = (columns + 1 + execution::kMtpChunkColumns - 1) / execution::kMtpChunkColumns;
    d.io.ids            = 0;
    d.io.positions      = align(d.io.ids + 4ULL * columns);
    d.io.rope           = align(d.io.positions + 4ULL * columns);
    d.io.block_rope     = align(d.io.rope + 12ULL * columns);
    const auto io_rows  = static_cast<std::size_t>(d.io_rows);
    d.io.slots          = align(d.io.block_rope + 12ULL * io_rows);
    d.io.rows           = align(d.io.slots + 4ULL * io_rows);
    d.io.columns        = align(d.io.rows + 4ULL * io_rows);
    d.io.gate           = align(d.io.columns + 4ULL * columns);
    d.io.divisor        = d.io.gate + 4; // I32: plain decode's one-column CPU divisor this round
    d.io.head_ranks     = d.io.divisor + 4; // I32 [kCertifiedHeadMaxColumns] and the two behind it: ForwardBatch::head_ranks, head_slack and head_rows
    d.io.head_slack     = d.io.head_ranks + 4 * ops::kCertifiedHeadMaxColumns;
    d.io.mask_slots     = d.io.head_slack + 4 * ops::kCertifiedHeadMaxColumns;
    d.io.costs          = (d.io.mask_slots + 4 * ops::kCertifiedHeadMaxColumns + 63) / 64 * 64; // ops::offloaded_moe::MissCostParams, on its boundary
    d.io.ngram          = align(d.io.costs + sizeof(ops::offloaded_moe::MissCostParams));
    d.io.mtp_ids        = align(d.io.ngram + row_bytes * heads * columns);
    d.io.mtp_cells      = align(d.io.mtp_ids + 4ULL * (columns + 1));
    d.io.mtp_rope       = align(d.io.mtp_cells + 4ULL * (columns + 1));
    d.io.mtp_block_rope = align(d.io.mtp_rope + 12ULL * (columns + 1));
    d.io.vision_columns     = align(d.io.mtp_block_rope + 12ULL * mtp_subchunks);
    d.io.mtp_vision_columns = align(d.io.vision_columns + 4ULL * columns);
    d.io.bytes              = align(d.io.mtp_vision_columns + 4ULL * (columns + 1));
    if (d.io.block_rope + 12ULL * io_rows > d.io.ngram || d.io.columns + 4ULL * columns > d.io.ngram) {
        throw std::logic_error("Qwen4: decode io must precede the n-gram rows");
    }
    d.pair_io = align(d.io.ngram + row_bytes * heads * static_cast<std::size_t>(kPairTailColumns));
    d.embed_rows = o.resident_experts && o.packed_embedding && !o.causal_scoring
                       ? align(2ULL * c.hidden_size * static_cast<std::size_t>(d.chunk))
                       : 0;
    // The head's FP32 logits, which the sampler, verification, constraints and the prompt readout read; with
    // BF16 logits their BF16 rounding beside them (the lossless head writes only that).
    const bool bf16_head = o.bf16_logits && c.lossless;
    const auto round_columns = static_cast<std::size_t>(d.round_columns);
    d.logits32     = bf16_head ? 0 : sizeof(float) * c.vocab_size * round_columns;
    d.logits16     = o.bf16_logits ? 2ULL * c.vocab_size * round_columns : 0;
    d.token_counts = 4ULL * static_cast<std::size_t>(d.token_domain) * lanes;
    if (o.causal_scoring) {
        d.score_residuals = align(2ULL * width * o.max_context);
        d.score_logits    = bf16_head ? 0 : align(sizeof(float) * c.vocab_size * kScoreTileColumns);
        d.score_logits16  = o.bf16_logits ? align(2ULL * c.vocab_size * kScoreTileColumns) : 0;
        d.score_io        = align(4ULL * kScoreIoWords);
        d.score_hidden    = align(2ULL * c.hidden_size * c.stored_layers()); // a loop's: a row a stored layer
    }
    if (o.resident_experts && !o.causal_scoring && !c.lossless && !c.loops() && lanes > 1 &&
        d.chunk >= static_cast<std::int32_t>(kResidentWalkColumns)) {
        const auto columns = static_cast<std::size_t>(d.chunk);
        d.resident_walk    = align(2ULL * width * columns) + align(d.io.bytes) + align(2ULL * c.hidden_size * columns) + align(4ULL * c.hc.streams * columns);
    }
    if (o.block_copies) {
        // The image of a lane without a drafter's rings, and the KV windows whole (state_ranges), of which an image packs the rows in use.
        d.block_state     = prefix::plan_state_image(prefix::state_image_spec(c, false, o.kv_cache, {}, o.fp16_gdn_state ? DType::FP16 : DType::FP32)).image_bytes +
                        (d.window != 0 ? d.window / static_cast<std::size_t>(lanes) + 5ULL * 256U * c.attention_layers : 0U);
        d.block_residuals = align(2ULL * width * (runtime::speculative::BlockCopies::kLongest + 1));
    }
    if (o.ablation_gate != nullptr) {
        d.gate_probe = o.causal_scoring ? 0 : align(2ULL * c.hidden_size * c.stored_layers() * kGateProbeColumns); // a row a stored layer
        d.gate_lanes = align(static_cast<std::size_t>(lanes));
    }

    // The workspace arena (the forward pass, sampling, draft acceptance and the drafter) covers
    // decode, verification and calls of up to kStaticWorkColumns columns; a wider prefill call
    // swaps in an arena of the chunk's size lent from expert frames (design §19.3.7, VRAM item 1).
    // Resident experts lend nothing, so their arena covers the whole chunk.
    d.static_columns = o.resident_experts ? std::max(d.round_columns, d.chunk)
                                          : std::max(d.round_columns, std::min(d.chunk, kStaticWorkColumns));
    d.work           = workspace_bytes(c, o, d, lanes, d.static_columns);
    d.wide_work      = d.chunk > d.static_columns ? workspace_bytes(c, o, d, lanes, d.chunk) : 0;

    // Verification (W > 1): GDN replay records (verify_rows rows of up to W columns a layer), PLE and QSA records
    // (verify_columns columns), the round's I32 arrays.
    if (W > 1) {
        LayoutBuilder records_builder;
        // GDN replay records hold the verification's simultaneous columns (verify_columns, in rows of the widest W),
        // not verify_rows rows of W: the widest window and the most rows never run together (candidates RX-187). A
        // width's layer stride is replay_rows(width). A packed round's columns are one row.
        const std::int32_t record_width = packed ? std::max(W, kPackedColumns) : W;
        d.records       = plan_gdn_replay_records(records_builder, {.layers          = dim(c.gdn_layers),
                                                                    .record_capacity = (d.verify_columns + record_width - 1) / record_width,
                                                                    .width           = record_width,
                                                                    .conv_channels   = dim(c.gdn.conv_channels()),
                                                                    .qk_heads        = dim(c.gdn.key_heads),
                                                                    .value_heads     = dim(c.gdn.value_heads),
                                                                    .key_dim         = dim(c.gdn.key_head_dim),
                                                                    .value_dim       = dim(c.gdn.value_head_dim)});
        d.records_bytes = records_builder.finish(256);
        d.ple_records   = 2ULL * width * static_cast<std::size_t>(d.verify_columns);
        d.qsa_records   = 2ULL * di * static_cast<std::size_t>(d.verify_columns) * c.attention_layers;
        const std::size_t cells = static_cast<std::size_t>(lanes) * W;
        std::size_t at          = 0;
        const auto take         = [&](std::size_t words) {
            const std::size_t begin = at;
            at += (words + 63) / 64 * 64;
            return begin;
        };
        d.spec.target   = take(cells);
        d.spec.drafts   = take(cells);
        d.spec.extents  = take(lanes);
        d.spec.lengths  = take(lanes);
        d.spec.anchors  = take(lanes);
        d.spec.gate     = take(1);
        d.spec.keep_laws = take(d.dflash2 ? lanes : 0);
        d.spec.first    = take(packed ? kPackedRows + 1 : 0);
        d.spec.row      = take(packed ? kPackedColumns : 0);
        d.spec.slots    = take(packed ? kPackedRows : 0);
        d.spec.licensed = take(cells);
        d.spec.counts   = take(lanes);
        d.spec.accepted = take(lanes);
        d.spec.commit   = take(packed ? kPackedRows + kPackedColumns : lanes);
        d.spec.words    = at;
    }
    if (d.tree_paths != 0) {
        const auto N   = static_cast<std::size_t>(d.tree_nodes);
        const auto C   = static_cast<std::size_t>(ops::kSparseSpeculativeCandidates);
        auto take_tree = [at = std::size_t{0}](std::size_t words) mutable {
            const std::size_t begin = at;
            at += (words + 63) / 64 * 64;
            return begin;
        };
        d.tree_io.target     = take_tree(N);
        d.tree_io.drafts     = take_tree(N - 1);
        d.tree_io.candidates = take_tree(C * (N - 1));
        d.tree_io.q          = take_tree(C * (N - 1));
        d.tree_io.extents    = take_tree(1);
        d.tree_io.lengths    = take_tree(1);
        d.tree_io.anchors    = take_tree(1);
        d.tree_io.row        = take_tree(static_cast<std::size_t>(ops::kSpeculativeTreeRowWords));
        d.tree_io.licensed   = take_tree(N);
        d.tree_io.counts     = take_tree(1);
        d.tree_io.accepted   = take_tree(1);
        d.tree_io.path       = take_tree(N);
        d.tree_io.branch     = take_tree(1);
        if (d.neural_tree_paths != 0) {
            d.tree_io.masks   = take_tree(N);
            d.tree_io.valid   = take_tree(1);
            d.tree_io.current = take_tree(1);
        }
        d.tree_io.words      = take_tree(0);
    }

    // The MTP drafter (design 11.2): residual columns, the saved and chain columns, its QSA
    // records, the HC ones and its io.
    if (d.mtp) {
        // A prompt call's cells: its columns and, resumed after a differing token, the cell before them (stage_mtp_chunk).
        d.mtp_columns      = std::max(d.round_columns, std::min(d.chunk + 1, execution::kMtpChunkColumns));
        d.mtp_column_bytes = 2ULL * width;
        d.mtp_ones         = sizeof(float) * c.hc.streams * static_cast<std::size_t>(d.mtp_columns);
        const auto k       = static_cast<std::size_t>(d.mtp_k);
        d.mtp_io.ids              = 0;
        d.mtp_io.cells            = d.mtp_io.ids + lanes;
        d.mtp_io.rope_cells       = d.mtp_io.cells + lanes * k;
        d.mtp_io.block_rope_cells = d.mtp_io.rope_cells + 3 * lanes * k;
        d.mtp_io.slots            = d.mtp_io.block_rope_cells + 3 * lanes * k;
        d.mtp_io.rows             = d.mtp_io.slots + lanes;
        // The cumulative cut: the one-row round's FP32 threshold (uploaded with the round).
        d.mtp_io.cumulative       = d.mtp_io.rows + lanes;
        d.mtp_io.drafts           = d.mtp_io.cumulative + 1;
        d.mtp_io.up_ids    = d.mtp_io.drafts + lanes * k;
        d.mtp_io.gather    = d.mtp_io.up_ids + static_cast<std::size_t>(lanes) * W;
        d.mtp_io.up_cells  = d.mtp_io.gather + lanes;
        d.mtp_io.logprobs  = d.mtp_io.up_cells + static_cast<std::size_t>(lanes) * W;
        // Sampled drafts (sampled-mtp-drafts; planned whether or not it runs, a few KiB).
        const auto ranks      = static_cast<std::size_t>(kSampledDraftRanks);
        const auto candidates = static_cast<std::size_t>(ops::kSparseSpeculativeCandidates);
        const auto verified   = static_cast<std::size_t>(lanes) * static_cast<std::size_t>(W - 1);
        d.mtp_io.sample_rows       = d.mtp_io.logprobs + lanes * k;
        d.mtp_io.sample_logprobs   = d.mtp_io.sample_rows + ranks * lanes * k;
        d.mtp_io.draft_candidates  = d.mtp_io.sample_logprobs + ranks * lanes * k;
        d.mtp_io.draft_q           = d.mtp_io.draft_candidates + candidates * lanes * k;
        d.mtp_io.verify_candidates = d.mtp_io.draft_q + candidates * lanes * k;
        d.mtp_io.verify_q          = d.mtp_io.verify_candidates + candidates * verified;
        static_assert(alignof(ops::SamplingConfig) <= 8 && sizeof(ops::SamplingConfig) % 8 == 0);
        d.mtp_io.configs = (d.mtp_io.verify_q + candidates * verified + 1) / 2 * 2;
        d.mtp_io.words   = d.mtp_io.configs + sizeof(ops::SamplingConfig) / 4 * lanes;
        // The drafter pool: the drafter's pooled experts (their banks are pinned, not in the
        // model's device bytes).
        if (config.mtp_expert_slots > 0) {
            d.drafter_pool = runtime::expert_offload::DrafterExpertPool::device_bytes(config.mtp_expert_bytes, dim(config.mtp_expert_slots),
                                                             dim(c.moe.experts));
        }
    }

    // The DFlash2 drafter: the target features of every verification column or a call's last
    // window, every lane's context ring and the drafter's io.
    if (d.dflash2) {
        const DFlash2Config& f = *round;
        d.dflash_round_columns = lanes * W;
        d.dflash_columns       = d.dflash_round_columns + dim(f.window);
        d.dflash_features      = align(2ULL * f.feature_width(c.hidden_size) * static_cast<std::size_t>(d.dflash_columns));
        LayoutBuilder ring_builder;
        d.dflash_ring_layout = plan_cyclic_kv_cache(ring_builder, f.layers, f.window, dim(f.attention.kv_heads),
                                                    dim(f.attention.head_dim), lanes);
        d.dflash_ring        = ring_builder.finish(256);
        const auto L = static_cast<std::size_t>(lanes), K = static_cast<std::size_t>(d.dflash_k);
        const auto C = static_cast<std::size_t>(ops::kSparseSpeculativeCandidates);
        auto take = [at = std::size_t{0}](std::size_t words) mutable {
            const std::size_t begin = at;
            at += (words + 63) / 64 * 64;
            return begin;
        };
        d.dflash_io.anchors           = take(L);
        d.dflash_io.frontiers         = take(L);
        d.dflash_io.valid             = take(L);
        d.dflash_io.slots             = take(L);
        d.dflash_io.gate              = d.dspine2 ? take(sizeof(GraphGateDraftLength) / 4) : take(0);
        d.dflash_io.ids               = take((K + 1) * L);
        d.dflash_io.positions         = take((K + 1) * L);
        d.dflash_io.drafts            = take(K * L);
        d.dflash_io.confidence        = take(K * L);
        d.dflash_io.candidates        = take(C * K * L);
        d.dflash_io.q                 = take(C * K * L);
        d.dflash_io.verify_candidates = take(C * static_cast<std::size_t>(W - 1) * L);
        d.dflash_io.verify_q          = take(C * static_cast<std::size_t>(W - 1) * L);
        d.dflash_io.context_positions = take(f.window);
        d.dflash_io.context_count     = take(1);
        d.dflash_io.context_slot      = take(1);
        if (d.neural_tree_paths != 0) {
            d.dflash_io.lattice_scores    = take(C * K);
            d.dflash_io.lattice_projected = take((static_cast<std::size_t>(f.selector_rank) * K + 1) / 2);
        }
        d.dflash_io.words             = take(0);
    }

    // Staging slots for each layer call's misses (design 8.6), one expert record each.
    const std::uint64_t shape[] = {c.moe.experts, c.hidden_size, c.moe.intermediate};
    // The largest record (staging, stream-ring and RAM slots): the NVFP4 record's, or an exact
    // bank's largest per-layer record; and the expert cache's average frame (its sizing unit).
    d.record_stride = c.expert_frame_stride != 0
                          ? c.expert_frame_stride
                          : weight_geometry(QType::NVFP4_MUL, QuantLayout::ExpertRg16, shape).record_stride;
    d.frame_bytes   = c.expert_frame_bytes != 0 ? c.expert_frame_bytes : d.record_stride;
    // Without the SSD tier, a verification call's misses (up to top_k per column) stage in one
    // pass, so it keeps the fork route (ops::moe_experts): eight columns (seven drafts) route up
    // to 80 experts, and 80 slots ran MTP 4 + n-gram 7 on the IQ3_S import at 204.0 tok/s
    // against 190.3 with 64 (+7.2 %, 3 runs, 2026-10-16). With the tier the larger staging and
    // its ring took RAM and frames from the cache: the FP8 import with n-gram 7 ran 48.6-49.8
    // against 51.2 with 64 (SSD reads 59.0 against 35.2 GiB), so a tier short of RAM keeps 64. The
    // exclusive layout's tier holds every expert VRAM does not, and with 64 slots its eight-column
    // verification calls lost the fork: IQ3_S struct decode 363.7 -> 419.4 tok/s with 80 (2026-10-28).
    // INFERNIX_TMP_STAGING_SLOTS fixes the count (a temporary A/B: n-gram 15 asks for 160 slots).
    // A shared expert bank (MoeConfig::shared_bank) adds the call's last job, so a call of the widest width has one
    // job more than it routes; the fork needs every job within the slots (ops::moe_experts), so it takes one slot
    // more: without it NVIDIA NVFP4-QAD's eight-column verification calls lost the fork, MTP decode 15 % behind
    // FP4-Local's (2026-11-17).
    // dflash2-rows' rounds verify every row in one call of up to round_columns columns: within the bank's widest
    // narrow call (fork_columns) the slots cover that call's jobs too: Qwen4-35B-A3B's FP8 artifact (no shared bank)
    // takes 112 at seven lanes and 128 at eight. Measured on it (exclusive layout, own FP8 n-gram volume, INT8 KV,
    // 16 segments of 512 + 256 tokens, temperature 1, wall seconds, A B B A, RTX 5090, 2026-12-06) with 113 slots
    // set by a switch (rounds of up to seven rows, 14 columns) against the 64 that top_k x max_width gave: five lanes
    // 9.67-9.71 -> 9.71-9.72 s, six 9.56-9.61 -> 9.42-9.43, seven 9.52-9.60 -> 9.25-9.26, eight 9.72-9.73 ->
    // 9.56-9.60 (not explained: its rounds of eight rows were plain, which 64 slots hold, and its 137 drafted rows as
    // the batch drained, at seven lanes' 0.6-0.9 ms a round of 409, account for at most 0.09-0.12 s); one lane of
    // eight 16.26-16.45 -> 16.29-16.31 and four 9.81-9.83 -> 9.78-9.80 (48 frames fewer of 8,175).
    const std::int32_t fixed_slots = temporary_switches::offload().staging_slots;
    const std::int32_t shared_job  = c.moe.shared_bank ? 1 : 0;
    const auto fork_slots          = [&](std::int32_t columns) {
        return std::clamp(static_cast<std::int32_t>(c.moe.top_k) * columns + shared_job, kStagingSlots,
                          kMaxStagingSlots);
    };
    const std::int32_t rows_width = row_rounds(o, d, lanes) ? std::min(d.round_columns, d.fork_columns) : 0;
    // Decode that reads its misses in place stages none: the slots serve prompt calls alone.
    const bool in_place = o.fast_paths.expert_fp8_decode && o.expert_ram_bytes == 0 && !o.expert_ram_exclusive &&
                          c.expert_format == QType::FP8_E4M3FN_B128;
    d.staging_slots               = o.resident_experts                                   ? 0
                                    : fixed_slots > 0                                     ? fixed_slots
                                    : in_place || (o.expert_ram_bytes != 0 && !o.expert_ram_exclusive) ? kStagingSlots
                                                                                         : fork_slots(std::max(d.max_width, rows_width));
    d.staging       = static_cast<std::size_t>(d.staging_slots) * d.record_stride;

    auto& b     = d.bytes;
    // Each of the constructor's allocate() calls, once: its bytes, and their place in the block (the constructor
    // carves them in its own order; the sum does not depend on it).
    std::uint64_t block = 0;
    const auto part     = [&block](std::uint64_t bytes) {
        block += (bytes + kProgramBlockAlignment - 1) / kProgramBlockAlignment * kProgramBlockAlignment;
        return bytes;
    };
    b.kv_pages     = d.kv_floor_pages != 0 ? d.kv_floor_pages : d.kv_pages;
    b.kv_pages_max = d.kv_pages;
    b.kv_mapped    = d.kv_elastic       ? kv_mapped_bytes(d, d.kv_base_pages)
                     : d.kv_floor_pages ? kv_mapped_bytes(d, d.kv_floor_pages)
                                        : 0;
    b.kv           = d.kv_elastic || d.kv_floor_pages != 0 ? b.kv_mapped : part(d.kv);
    b.kv_max       = d.kv_floor_pages != 0 ? kv_mapped_bytes(d, d.kv_pages) : d.kv;
    if (d.kv_elastic || d.kv_floor_pages != 0) {
        // The mapped pages' whole chunks (kv_chunks): each plane and the block tables round up by under two chunks,
        // while a page more adds every plane's page bytes, so a context that fits lies within this many pages of
        // the edge a bisection of the fitting contexts stops at.
        std::uint64_t page_bytes = 0;
        for (const auto& plane : d.pool.planes) { page_bytes += plane.storage.region.bytes / d.pool.spec.page_group_count; }
        const std::uint64_t rounding = 2 * (d.pool.planes.size() + 1) * kKvChunkBytes;
        b.kv_settle_pages = static_cast<std::uint32_t>((rounding + page_bytes - 1) / std::max<std::uint64_t>(page_bytes, 1)) + 1;
    }
    b.workspace = part(d.work);
    b.staging   = part(d.staging);
    const std::uint64_t mtp_column = d.mtp ? d.mtp_column_bytes * lanes : 0;
    const std::uint64_t drafter_state =
        (d.mtp ? part(mtp_column * W) + part(mtp_column) + part(mtp_column) + part(2ULL * di * W * lanes) : 0) +
        part(d.dflash_features) + part(d.dflash_ring) + part(d.drafter_pool);
    const std::uint64_t drafter_io = part(d.mtp_ones) + part(4ULL * d.mtp_io.words) + part(4ULL * d.dflash_io.words);
    b.state   = part(d.gdn_bytes) + part(d.ple) + part(d.tails) + part(d.window) +
                part(d.held_rows * c.attention_layers) + part(d.records_bytes) +
                part(d.ple_records) + part(d.qsa_records) + drafter_state;
    b.drafter = drafter_state + drafter_io;
    b.io = part(d.io.bytes) + part(d.pair_io) + part(d.embed_rows) + part(d.logits32) + part(d.logits16) + part(4ULL * d.tree_io.words) +
           part(4ULL * lanes) + part(4ULL * lanes) + part(sizeof(ops::SamplingConfig) * lanes) + part(d.token_counts) +
           part(4ULL * d.spec.words) + drafter_io + part(kGateStatsBytes * lanes) +
           part(o.ngram_table && o.ngram_table->fp8_scale ? sizeof(std::uint16_t) : 0) +
           part(o.ngram_table && o.ngram_table->nvfp4_scale ? sizeof(std::uint32_t) : 0) +
           part(constraint_bytes(lanes, W)) + part(grammar_mask_bytes(d.token_domain, lanes, W)) +
           part(d.score_residuals) + part(d.score_logits) + part(d.score_logits16) + part(d.score_io) +
           part(d.score_hidden) + part(d.gate_probe) + part(d.gate_lanes) + part(d.block_state) + part(d.block_residuals) +
           part(d.resident_walk);
    // A resident residency holds only its tables (no route log or landing frames); they are its own allocations.
    b.residency            = o.resident_experts ? 4ULL * c.stored_layers() * c.moe.experts
                                                : ExpertResidency::table_bytes(expert_layout(c), d.route_columns);
    b.residency_route      = o.resident_experts ? 0U : ExpertResidency::route_bytes(expert_layout(c), d.route_columns);
    // The resident mode's Vision encode window (design §15B): an offloaded Program lends its frames instead.
    b.vision_window        = part(o.resident_experts ? o.resident_vision_window_bytes : 0U);
    b.block                = block;
    b.expert_record_stride = d.record_stride;
    b.expert_tier_list_slots =
        tier_ring_slots(o, d.staging_slots) + HostExpertTier::Options{}.prefetch + HostExpertTier::Options{}.demotion;
    b.expert_tier_stream_slots = o.prefill_stream && o.expert_cache ? kStreamReadSlots : 0;
    b.expert_frame_bytes   = o.resident_experts ? 0U : d.frame_bytes;
    b.max_frames           = o.resident_experts ? 0U : ExpertResidency::max_frames(expert_layout(c));
    // The CUDA graphs the Program can instantiate (reachable_graphs); the lossless route and a scoring Program run
    // their calls eagerly and capture none.
    b.graph_bound = c.lossless || o.causal_scoring ? 0U : reachable_graphs(o, d, d.lanes);
    return d;
}

std::vector<std::uint8_t> ProgramImpl::kv_chunks(const DeviceLayout& d, std::uint32_t pages) {
    return runtime::expert_offload::kv_chunks(d.pool, d.kv, pages, d.tables.block_tables.region);
}

ops::offloaded_moe::WideA16 ProgramImpl::wide_a16(const ProgramOptions& o) noexcept {
    if (o.fast_paths.a8_experts_wide || o.fast_paths.fp8_a8_experts_wide) { return ops::offloaded_moe::WideA16::kA8; }
    if (o.fast_paths.expert_fp8_pair) {
        return o.fast_paths.expert_fp8_2h1 ? ops::offloaded_moe::WideA16::kFp8Pair2H1 : ops::offloaded_moe::WideA16::kFp8Pair;
    }
    if (o.fast_paths.expert_a4_terms == 3) {
        return o.fast_paths.expert_a4_h_terms == 2 ? ops::offloaded_moe::WideA16::kA4Residual3H2
                                                   : ops::offloaded_moe::WideA16::kA4Residual3;
    }
    if (o.fast_paths.expert_a4_terms == 2) { return ops::offloaded_moe::WideA16::kA4Residual; }
    return ops::has_route(o.fast_paths.prefill_routes, ops::LinearRoutes::GgmlBf16Wide) ? ops::offloaded_moe::WideA16::kGgmlBf16
                                                                                        : ops::offloaded_moe::WideA16::kExact;
}

std::size_t ProgramImpl::workspace_bytes(const TextConfig& c, const ProgramOptions& o, const DeviceLayout& d,
                                       std::int32_t lanes, std::int32_t columns) {
    const std::int32_t W      = d.max_width;
    const std::int32_t rounds = round_columns(o, d, lanes);
    std::size_t bytes =
        execution::Forward::workspace_bytes(c, std::max(columns, rounds), dim(o.max_context), o.kv_cache,
                                            wide_a16(o)) +
        ops::sampling_workspace_capacity_bytes(d.token_domain, 1, lanes);
    // A prefill projection's input encoded for its prefill route, K up to the GDN/QSA value width (the output
    // projections' input): f16-accumulate-prefill's FP16 columns, or the two E4M3 planes of --a8-activations'
    // block-scaled pair (MXFP8 dense, in place of f16-accumulate-prefill).
    {
        const std::size_t k = std::max<std::size_t>({std::size_t(c.hidden_size), std::size_t(c.gdn.value_width()),
                                                     std::size_t(c.attention.query_width())});
        if (ops::has_route(o.fast_paths.prefill_routes, ops::LinearRoutes::F16Accumulate)) {
            bytes += ops::linear_f16_accumulate_workspace_bytes(dim(k), std::max(columns, rounds));
        }
        if (ops::has_route(o.fast_paths.prefill_routes, ops::LinearRoutes::Fp8A8PairBlock32)) {
            bytes += ops::linear_fp8_a8_pair_block32_workspace_bytes(dim(k), std::max(columns, rounds));
        }
    }
    if (W > 1) {
        // Acceptance runs on a verification's rows only.
        const std::int32_t rows = verify_rows(o, d, lanes);
        std::size_t accept =
            ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(d.token_domain, 1, W - 1, 1, rows);
        if (((o.sampled_mtp_drafts && d.mtp) || d.dflash2) && sparse_acceptance(d.token_domain, W, lanes)) {
            accept = std::max(accept, ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                                          d.token_domain, ops::SpeculativeAcceptExecutionEnvelope{}, 1, W - 1, 1,
                                          rows));
        }
        // An n-gram tree round's gathered logits [vocab, tree_nodes] beside its acceptance (verify_paths).
        if (d.tree_paths != 0) {
            const std::size_t gathered = (o.bf16_logits ? 2ULL : 4ULL) * static_cast<std::size_t>(c.vocab_size) *
                                         static_cast<std::size_t>(d.tree_nodes);
            accept = std::max(accept, align(gathered) + ops::speculative_accept_sparse_tree_workspace_capacity_bytes(
                                                            d.token_domain, d.tree_nodes, 1, 1));
        }
        bytes += accept;
    }
    if (d.mtp) {
        bytes += execution::Forward::mtp_workspace_bytes(c, std::max(rounds, std::min(d.chunk + 1, execution::kMtpChunkColumns)), lanes,
                                                         d.head_rows, dim(o.max_context), o.kv_cache);
    }
    // The lossless route's calls: a scored window, or (generation) the cache form over the lanes.
    if (c.lossless) {
        bytes = std::max(bytes, execution::Forward::lossless_workspace_bytes(
                                    c, std::max(columns, rounds), o.causal_scoring ? 0 : dim(o.max_context), lanes) +
                                    ops::sampling_workspace_capacity_bytes(d.token_domain, 1, lanes));
    }
    // The DFlash2 drafter runs between Forward calls, in the same arena.
    if (d.dspine2) {
        bytes = std::max(bytes, execution::DSpine2::workspace_bytes(c, lanes, o.max_context, d.dspine2_candidates));
    } else if (d.dflash2) {
        bytes = std::max(bytes, execution::DFlash2::workspace_bytes(c, *d.dflash2_config, lanes, d.dflash_k + 1,
                                                                    dim(d.dflash2_config->window), o.max_context,
                                                                    d.neural_tree_paths != 0));
    }
    return bytes;
}

namespace {
// The resident table's read: the one the start began, or one begun here; empty for a table read from its volume.
std::shared_ptr<NgramTableRead> table_read(ProgramOptions& options, const NgramTableConfig& table) {
    auto read = std::move(options.ngram_read);
    if (options.ngram_in_ram && read == nullptr) { read = std::make_shared<NgramTableRead>(options.ngram_volume, table); }
    return read;
}
} // namespace

ProgramImpl::ProgramImpl(const execution::Parameters& parameters, DeviceContext& device, ProgramOptions options)
    : parameters_(parameters), device_(device), c_(parameters.model.config().text),
          options_(std::move(options)),
          volume_(options_.ngram_volume, ngram_table(), table_read(options_, ngram_table()).get()), hash_(c_.ple.ngram, 0),
          plan_(plan_device(options_, parameters.model.config(), dim(parameters.model.resources().public_token_count))) {
    const auto& head = parameters_.draft_head;
    mtp_             = parameters_.mtp.has_value();
    dflash2_         = parameters_.dflash2.has_value() || parameters_.dspine2.has_value(); // the DFlash2 rounds' drafter
    if (dflash2_ != plan_.dflash2) { throw std::logic_error("Qwen4: the bound DFlash2 drafter differs from its configuration"); }
    if (mtp_ != plan_.mtp || (mtp_ && (head.rows ? dim(head.rows->weight.n) : dim(c_.vocab_size)) != plan_.head_rows)) {
        throw std::logic_error("Qwen4: the bound drafter differs from its configuration");
    }
    const std::int32_t lanes = plan_.lanes;
    vocab_         = dim(c_.vocab_size);
    token_domain_  = plan_.token_domain;
    chunk_         = plan_.chunk;
    smallest_chunk_ = plan_.chunk;
    nominal_chunk_ = plan_.chunk;
    mtp_k_         = plan_.mtp_k;
    dflash_k_      = plan_.dflash_k;
    max_width_     = plan_.max_width;
    chain_width_   = plan_.chain_width;
    row_speculation_ = row_rounds(options_, plan_, plan_.lanes);
    rows_packed_     = row_speculation_ && rows_packed(options_, plan_);
    columns_       = plan_.columns;
    kv_pages_      = plan_.kv_pages;
    width_         = dim(c_.residual_width());
    span_          = dim(c_.ple.conv_span());
    di_            = dim(c_.qsa.index_head_dim);
    r_             = dim(c_.qsa.compress_ratio);
    draft_min_logprob_ = options_.draft_min_p > 0.0 ? std::log(options_.draft_min_p)
                                                    : -std::numeric_limits<double>::infinity();
    sampled_drafts_ = options_.sampled_mtp_drafts && plan_.mtp && max_width_ > 1 &&
                      sparse_acceptance(plan_.token_domain, max_width_, plan_.lanes);
    if (options_.sampled_mtp_drafts && plan_.mtp && !sampled_drafts_) {
        diagnostic("sampled MTP drafts need the sparse acceptance's token domain; drafts stay one-hot",
                   DiagnosticLevel::Warning);
    }
    dflash_process_calibration_.reset();
    // The reproducible route keeps its present width choices.
    dflash_process_calibration_.by_position = options_.free_cache_resume;
    screened_head_ = options_.certified_head && parameters_.certified_head; // a head whose packing did not fit has no copy
    probe_ngram_volume();

    // Every fixed allocation below is checked against the plan and against device free memory
    // (an allocation the driver placed in system memory fails startup, design §19.3.7).
    vram_ = open_vram_budget_source(device_.device, options_.vram_past_budget);
    SpillGuard guard(*vram_);
    guard.begin();
    std::uint64_t allocated = 0;
    block_ = DeviceBuffer(plan_.bytes.block);
    // What the step page-locks beside its device allocations (the io images and the expert cache's host tables),
    // which the guard takes off the shared system memory use it reads (SpillGuard::end).
    const std::uint64_t pinned_before = pinned_buffer_bytes();

    allocate(state_backing_, plan_.gdn_bytes, allocated);
    state_backing_.fill(0);
    gdn_ = std::make_unique<LinearAttentionStatePool>(DeviceSpan{state_backing_.p, state_backing_.bytes}, plan_.gdn);
    allocate(ple_backing_, plan_.ple, allocated);
    ple_backing_.fill(0);
    allocate(tails_backing_, plan_.tails, allocated);
    tails_backing_.fill(0);
    window_geometry_ = prefix::kv_window_geometry(c_, options_.kv_cache, mtp_,
                                                  static_cast<std::uint32_t>(options_.max_concurrency));
    if (window_geometry_.present()) {
        allocate(window_backing_, plan_.window, allocated);
        window_backing_.fill(0); // zero tags never match a row's (tags are odd)
    }
    if (plan_.held_rows != 0) { allocate(held_backing_, plan_.held_rows * c_.attention_layers, allocated); }

    kv_geometry_ = prefix::kv_page_geometry(c_, options_.kv_cache, mtp_);
    if (plan_.kv_elastic) {
        kv_elastic_ = std::make_unique<runtime::expert_offload::ElasticKv>(
            device_.device, plan_.pool, plan_.kv, plan_.kv_base_pages, device_.stream,
            [this](const std::string& text, DiagnosticLevel level) { diagnostic(text, level); }, plan_.tables.block_tables.region);
        kv_span_ = kv_elastic_->span();
        allocated += kv_elastic_->mapped_bytes();
    } else if (plan_.kv_floor_pages != 0) {
        // A topped-up pool's range (a member of its own: none of the elastic pool's growth and shrinking applies).
        kv_top_up_vmm_ = std::make_unique<VmmRange>(device_.device, plan_.kv, kKvChunkBytes);
        kv_span_       = DeviceSpan{kv_top_up_vmm_->base(), plan_.kv};
        if (!runtime::expert_offload::map_kv_chunks(*kv_top_up_vmm_, kv_chunks(plan_, plan_.kv_floor_pages),
                                                    device_.stream, runtime::expert_offload::KvMapping::FixedFloor)) {
            throw std::runtime_error("Qwen4: the KV pool's pages do not fit");
        }
        allocated += kv_top_up_vmm_->mapped_bytes();
    } else {
        allocate(kv_backing_, plan_.kv, allocated);
        kv_backing_.fill(0);
        kv_span_ = DeviceSpan{kv_backing_.p, kv_backing_.bytes};
    }
    pool_   = std::make_unique<DeviceKVPagePool>(kv_span_, plan_.pool);
    tables_ = std::make_unique<KVExecutionTablePool>(kv_span_, plan_.tables, *pool_);
    if (plan_.kv_elastic) { pool_->set_backed_pages(plan_.kv_base_pages); }
    if (plan_.kv_floor_pages != 0) { pool_->set_backed_pages(plan_.kv_floor_pages); }
    // N-gram trees: each side row's table row and copy-on-write pages, held for the Program's life (the lowest
    // pages, inside an elastic pool's base).
    if (plan_.tree_paths > 1) {
        for (std::int32_t r = 1; r < plan_.tree_paths; ++r) { tree_rows_.push_back(tables_->acquire(lanes + r - 1)); }
        std::optional<DeviceKVPageReservation> reservation = pool_->reserve(plan_.tree_pages);
        if (!reservation) { throw std::runtime_error("Qwen4: the KV pool holds no n-gram tree pages"); }
        tree_reservation_ = std::move(*reservation);
        tree_pages_.reserve(plan_.tree_pages);
        pool_->materialize(tree_reservation_, plan_.tree_pages, tree_pages_);
    }

    io_layout_ = plan_.io;
    allocate(io_device_, io_layout_.bytes, allocated);
    io_host_ = PinnedHostBuffer(io_layout_.bytes);
    allocate(pair_io_, plan_.pair_io, allocated);
    pair_host_ = PinnedHostBuffer(plan_.pair_io);
    if (plan_.embed_rows != 0) {
        allocate(embed_rows_, plan_.embed_rows, allocated);
        embed_ids_host_ = PinnedHostBuffer(4ULL * static_cast<std::size_t>(plan_.chunk));
        // The least priority: the call it runs beside keeps its SMs first.
        int least_priority = 0, greatest_priority = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority));
        CUDA_CHECK(cudaStreamCreateWithPriority(&overlap_.embed_stream, cudaStreamNonBlocking, least_priority));
    }
    allocate(logits32_, plan_.logits32, allocated);
    allocate(logits16_, plan_.logits16, allocated);
    if (plan_.tree_paths != 0) {
        allocate(tree_device_, 4ULL * plan_.tree_io.words, allocated);
        tree_host_ = PinnedHostBuffer(4ULL * plan_.tree_io.words);
    }
    allocate(sampled_, 4ULL * lanes, allocated);
    allocate(sample_pos_, 4ULL * lanes, allocated);
    allocate(configs_, sizeof(ops::SamplingConfig) * lanes, allocated);
    allocate(token_counts_, plan_.token_counts, allocated);
    token_counts_.fill(0);
    host_sampled_ = PinnedHostBuffer(4ULL * lanes);
    host_configs_ = PinnedHostBuffer(sizeof(ops::SamplingConfig) * lanes);
    allocate(gate_stats_, kGateStatsBytes * lanes, allocated);
    gate_stats_.fill(0);
    // Another FP8 volume's per-tensor scale or NVFP4 volume's multiplier (resolve_ngram_volume): the
    // artifact's ngram_scale serves only its own table.
    if (const auto scale = ngram_table().fp8_scale) {
        allocate(ngram_scale_, sizeof(*scale), allocated);
        ngram_scale_.copy_from_host(&*scale, sizeof(*scale), 0);
    }
    if (const auto scale = ngram_table().nvfp4_scale) {
        allocate(ngram_scale_, sizeof(*scale), allocated);
        ngram_scale_.copy_from_host(&*scale, sizeof(*scale), 0);
    }
    allocate(constraint_, constraint_bytes(lanes, max_width_), allocated);
    constraint_pinned_ = PinnedHostBuffer(constraint_bytes(lanes, max_width_));
    readout_host_      = PinnedHostBuffer(sizeof(ReadoutRecord) * static_cast<std::size_t>(lanes));
    allocate(grammar_masks_, grammar_mask_bytes(token_domain_, lanes, max_width_), allocated);
    grammar_host_ = PinnedHostBuffer(grammar_mask_bytes(token_domain_, lanes, max_width_));
    grammar_held_.assign(static_cast<std::size_t>(lanes) * static_cast<std::size_t>(max_width_), nullptr);
    if (plan_.resident_walk != 0) { allocate(walk_buffer_, plan_.resident_walk, allocated); }
    if (options_.block_copies) {
        allocate(block_state_, plan_.block_state, allocated);
        allocate(block_residuals_, plan_.block_residuals, allocated);
        const auto tiles = static_cast<std::size_t>((runtime::speculative::BlockCopies::kLongest + max_width_) / max_width_ + 1);
        block_results_   = PinnedHostBuffer(4 * tiles * (plan_.spec.commit - plan_.spec.licensed)); // spec_layout_ is filled later
    }
    if (options_.causal_scoring) {
        allocate(score_residuals_, plan_.score_residuals, allocated);
        allocate(score_logits_, plan_.score_logits, allocated);
        allocate(score_logits16_, plan_.score_logits16, allocated);
        allocate(score_io_, plan_.score_io, allocated);
        allocate(score_hidden_, plan_.score_hidden, allocated);
        score_host_ = PinnedHostBuffer(plan_.score_io);
        if (options_.resident_experts && !c_.lossless) { score_beginning_.emplace(static_cast<std::uint32_t>(chunk_)); }
    }
    init_ablation(allocated);
    constraint_host_.assign(static_cast<std::size_t>(lanes * max_width_), -1);
    publish_pinned_word(gate_ready(), 0); // pinned memory starts undefined; 0 is never a round's word
    publish_pinned_word(prompt_gate_ready(), 0);
    publish_pinned_word(commit_gate_ready(), 0);

    execution::ForwardState state;
    state.gdn      = gdn_.get();
    state.ple_conv = Tensor(ple_backing_.p, DType::BF16, {width_, span_, lanes});
    for (std::uint32_t l = 0; l < c_.attention_layers; ++l) {
        state.qsa_tails.push_back(Tensor(static_cast<std::byte*>(tails_backing_.p) +
                                             static_cast<std::size_t>(l) * di_ * (r_ - 1) * lanes * 2,
                                         DType::BF16, {di_, r_ - 1, lanes}));
    }
    const auto layout   = c_.lossless ? paged_kv_lossless_storage_layout(dim(c_.attention.head_dim))
                                      : paged_kv_storage_layout(options_.kv_cache, dim(c_.attention.head_dim));
    const auto kv_heads = dim(c_.attention.kv_heads);
    execution::ForwardKV kv;
    kv.block_tables  = tables_->matrix();
    std::fill_n(unpackable_flag(0), kUnpackableFlags, 0);
    for (std::uint32_t l = 0; l < plan_.kv_layers; ++l) {
        const prefix::PlaneRange planes = prefix::kv_layer_planes(kv_geometry_, l);
        std::size_t plane               = planes.begin;
        ops::QsaKVLayer layer;
        layer.kv.storage      = options_.kv_cache;
        layer.kv.head_dim     = dim(c_.attention.head_dim);
        layer.kv.num_kv_heads = kv_heads;
        layer.kv.unpackable   = unpackable_flag(0); // indexed by table row (ops::QsaKVLayer)
        layer.kv.k_pages      = pool_->plane(plane++);
        if (layout.key.has_scale()) { layer.kv.k_scale_pages = pool_->plane(plane++); }
        layer.kv.v_pages = pool_->plane(plane++);
        if (layout.value.has_scale()) { layer.kv.v_scale_pages = pool_->plane(plane++); }
        layer.pooled_pages = pool_->plane(plane++);
        if (window_geometry_.present()) { layer.kv.window = prefix::kv_window_view(window_geometry_, window_backing_.p, l); }
        if (plane != planes.end) { throw std::logic_error("Qwen4: KV planes do not match the page geometry"); }
        if (l < c_.attention_layers) {
            kv.layers.push_back(layer);
        } else {
            kv.mtp = layer;
        }
    }
    if (mtp_) {
        state.mtp_tails = Tensor(static_cast<std::byte*>(tails_backing_.p) +
                                     static_cast<std::size_t>(c_.attention_layers) * di_ * (r_ - 1) * lanes * 2,
                                 DType::BF16, {di_, r_ - 1, lanes});
        allocate_mtp(lanes, allocated);
        state.mtp_ones = Tensor(mtp_ones_.p, DType::FP32, {dim(c_.hc.streams), mtp_columns_});
    }
    execution::ForwardExperts experts;
    experts.frames.assign(c_.num_hidden_layers, nullptr);
    if (max_width_ > 1) { allocate_verification(lanes, allocated); }
    if (plan_.dflash2) { allocate_dflash2(lanes, allocated); }
    if (plan_.drafter_pool > 0) { create_drafter_pool(experts, allocated); }
    work_capacity_ = plan_.work;
    wide_work_     = plan_.wide_work;
    work_          = std::make_unique<WorkspaceArena>(carve(work_capacity_));
    allocated += work_capacity_;
    // The wide arena's planner (candidates QG-01), from the parameters alone: the load-time chunk fits below run
    // before the Forward exists. The lossless route keeps its workspace formula.
    if (!c_.lossless) {
        planner_ = execution::Forward::planner(parameters_, device_, *work_, dim(options_.max_context),
                                               options_.fast_paths, options_.kv_cache);
        // The chunk's wide arena by the forward's plan (the device plan's figure is the formula's, made before
        // the parameters bound).
        if (wide_work_ > 0) { wide_work_ = wide_need(chunk_); }
    }

    // The promotions' copy sources: the banks where the device reads them (cudaMemcpyBatchAsync
    // faults on a registered block's host address where the device maps it elsewhere: WDDM).
    std::vector<const std::uint8_t*> banks;
    std::vector<std::uint64_t> host_strides; // each bank's own record stride (a GGUF import's vary)
    std::uint64_t record_stride = 0;
    // The pinned banks' CSF tables (runtime::expert_offload::compress_banks; empty when none is compressed):
    // promotions and the prefill ring copy those records' compressed bytes and expand them on the device.
    std::vector<ops::offloaded_moe::csf::BankTables> csf_banks;
    if (options_.resident_experts != parameters_.model.resident_experts() ||
        (options_.resident_experts && (options_.expert_cache || options_.prefill_stream || options_.prefill_cpu_split ||
                                       options_.cpu_expert_jobs != 0 || options_.cpu_assist_jobs != 0 ||
                                       options_.expert_ram_bytes != 0 || plan_.drafter_pool > 0))) {
        throw std::logic_error("Qwen4: the resident expert mode needs resident banks and no offload service");
    }
    if (options_.resident_experts) {
        // Every routed expert is read in place from its device-resident bank (forward.cpp's expert source passes the
        // bank as the records, an all -1 frame table and no staging): the residency keeps only its tables.
        for (const execution::BlockParameters* stored : stored_layer_parameters()) {
            const execution::BlockParameters& layer = *stored;
            if (layer.moe.bank->planes.records != nullptr || layer.moe.bank->planes.device_records == nullptr) {
                throw std::logic_error("Qwen4: a resident expert bank holds device records only");
            }
        }
        allocate(staging_, plan_.staging, allocated);
        residency_ = std::make_unique<ExpertResidency>(ExpertResidency::Resident{}, expert_layout(c_));
        // The Vision encode window an offloaded Program lends from its frames (vision_lend).
        if (plan_.bytes.vision_window != 0) { allocate(vision_window_, plan_.bytes.vision_window, allocated); }
    } else {
        for (const execution::BlockParameters* stored : stored_layer_parameters()) {
            const execution::BlockParameters& layer = *stored;
            banks.push_back(reinterpret_cast<const std::uint8_t*>(layer.moe.bank->planes.device_records));
            host_strides.push_back(layer.moe.bank->planes.record_stride);
            record_stride = std::max(record_stride, layer.moe.bank->planes.record_stride);
            bank_host_bytes_ += layer.moe.bank->planes.record_stride * c_.moe.experts;
            csf_banks.push_back(layer.moe.bank->planes.records != nullptr ? layer.moe.bank->csf
                                                                           : ops::offloaded_moe::csf::BankTables{});
        }
        if (std::none_of(csf_banks.begin(), csf_banks.end(), [](const auto& t) { return static_cast<bool>(t); })) {
            csf_banks.clear();
        }
        if (record_stride != plan_.record_stride ||
            (!c_.exact_experts && std::any_of(host_strides.begin(), host_strides.end(),
                                             [&](std::uint64_t s) { return s != record_stride; }))) {
            throw std::logic_error("Qwen4: the expert banks' record stride differs from their format's");
        }
        // Staging slots for each layer call's misses (copied with a compact read window, design
        // 8.6), allocated before the frames take the remaining memory.
        allocate(staging_, plan_.staging, allocated);
        experts.staging_base  = static_cast<std::uint8_t*>(staging_.p);
        experts.staging_slots = plan_.staging_slots;
        // The expert cache's tables and route log; its frames come last (below).
        // A GGUF import's experts take Basalt's adaptive tier (IQ3_S decode 1.070-1.076x the LFRU in four A/Bs,
        // 2026-10-27/28, hit rate 84.6 against 85.1 % with half the promotions); NVFP4 and block-FP8 banks keep the LFRU
        // (Dense8 0.971x adaptive; FP4-Local with the candidate floor 1, 2026-10-30, 3 interleaved runs: 16K decode
        // 0.979x and struct 0.993x, slower in every pair, hit rate 88.9 against 89.4 %).
        const QType experts_format = parameters_.layers.front().moe.bank->planes.gate_up_format;
        const auto policy = experts_format != QType::NVFP4_MUL && experts_format != QType::FP8_E4M3FN_B128
                                ? ExpertResidency::VramPolicy::Adaptive
                                : ExpertResidency::VramPolicy::Lfru;
        auto layout         = expert_layout(c_);
        layout.decode_lands = !misses_in_place();
        if (options_.fast_paths.expert_fp8_decode && !misses_in_place()) {
            diagnostic("8-bit experts: decode stages its misses, since not every expert is kept in RAM (the exclusive layout or the SSD tier); "
                       "--expert-ram-layout full keeps them all where RAM allows");
        }
        residency_ = std::make_unique<ExpertResidency>(layout, std::move(banks), record_stride, plan_.route_columns, device_.device,
                                                       host_strides, policy);
        if (!csf_banks.empty()) { residency_->set_csf(csf_banks, parameters_.layers.front().moe.bank->shape()); }
    }
    frames_ = std::make_unique<runtime::expert_offload::ElasticFrames>(
        *residency_, *vram_, [this](const std::string& text, DiagnosticLevel level) { diagnostic(text, level); });
    allocated += plan_.bytes.residency;
    if (allocated != plan_.bytes.fixed_bytes() || block_carved_ != plan_.bytes.block) {
        throw std::logic_error("Qwen4: the Program's device allocations differ from its device plan");
    }
    // The Program's own pinned buffers as they grew in the step, and the residency's (built in it). The drafter
    // pool's drain word and each buffer's rounding to pages are not counted: kilobytes, inside the guard's
    // tolerance.
    const std::uint64_t pinned_now  = pinned_buffer_bytes() + residency_->pinned_bytes();
    const std::uint64_t pinned_step = pinned_now > pinned_before ? pinned_now - pinned_before : 0;
    if (const std::uint64_t spilled = guard.end(allocated, pinned_step); spilled != 0) {
        throw std::runtime_error(spill_message(spilled, guard.readings(allocated)));
    }
    // The staging, shared-expert and split streams at the device's greatest priority (the decode graphs keep
    // it as node priorities, core/decode_graph.cpp), so their short kernels take an SM as the routed experts'
    // CTAs retire: the tensor-core gate/up holds ~90 % of an SM's registers and shared memory, and the shared
    // expert's SwiGLU waited ~30 us a layer for an SM. IQ3_S full layout, 2 runs each (2026-10-29): 16K
    // 263.6 -> 265.3 tok/s, struct 456.5 -> 463.3; the shared stream alone 265.8 / 455.4. (With the dp4a
    // kernels' smaller CTAs this measured 0.999x and was removed on 2026-10-28.) The 8-bit GGUF expert route and
    // FP4-Local's default route take the least priority instead (ProgramOptions::side_streams_least_priority).
    int least_priority = 0, greatest_priority = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority));
    const int side_priority = options_.side_streams_least_priority ? least_priority : greatest_priority;
    CUDA_CHECK(cudaStreamCreateWithPriority(&overlap_.stream, cudaStreamNonBlocking, side_priority));
    for (auto& event : overlap_.events) { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
    experts.overlap_stream = overlap_.stream;
    experts.overlap_events = overlap_.events;
    CUDA_CHECK(cudaStreamCreateWithPriority(&overlap_.shared_stream, cudaStreamNonBlocking, side_priority));
    for (auto& event : overlap_.shared_events) { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
    experts.shared_stream = overlap_.shared_stream;
    experts.shared_events = overlap_.shared_events;
    experts.shared_early  = options_.shared_expert_early;
    if (options_.resident_experts || misses_in_place()) {
        const std::size_t bytes = ops::moe_front_exchange_bytes();
        CUDA_CHECK(cudaMalloc(&overlap_.front_exchange, bytes));
        clear_front_exchange();
        experts.front_exchange = overlap_.front_exchange;
    }
    // An offloaded model's uploads push the lines out again and its rounds wait for the link: Flash-Next's next parent took 25 to 28 us instead of
    // 18.6 behind the same requests. Qwen4-35B-A3B FP8 with every expert in RAM or VRAM uploads a tenth of that and gains: 466.4 -> 517.0 tok/s with one request, a round 6.24 ->
    // 5.71 ms (INT8 KV, DFlash2, six replies a start, two starts an arm, RTX 5090, 26 December 2026).
    if (options_.resident_experts || fp8_in_memory()) {
        CUDA_CHECK(cudaStreamCreateWithPriority(&overlap_.ahead_stream, cudaStreamNonBlocking, least_priority));
        for (auto& event : overlap_.ahead_events) { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
        experts.ahead_stream = overlap_.ahead_stream;
        experts.ahead_events = overlap_.ahead_events;
    }
    // The stream on which a forked call's staged misses compute (their down rows stage beside the gate/up pass;
    // Dense8 MTP decode +6.7 / +1.3 / +10.3 %, Ornith +1.6 / +8.0 / +4.6 %, IQ3_S within spread, 2026-10-27).
    {
        CUDA_CHECK(cudaStreamCreateWithPriority(&overlap_.split_stream, cudaStreamNonBlocking, side_priority));
        for (auto& event : overlap_.split_events) {
            CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        }
        experts.split_stream = overlap_.split_stream;
        experts.split_events = overlap_.split_events;
    }
    // The branch a graphed DFlash2 commit runs its fold, tails and PLE commit on, beside the drafter's context
    // (commit_body; resident experts only: Qwen4-35B-A3B FP8 was level with it, 517.0 and 516.9 tok/s, 26 December 2026).
    if (options_.resident_experts) {
        CUDA_CHECK(cudaStreamCreateWithPriority(&overlap_.commit_stream, cudaStreamNonBlocking, side_priority));
        for (auto& event : overlap_.commit_events) {
            CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        }
    }
    // The prefill chunk the expert cache can lend a wide workspace for, from the frames the
    // cache would start with now (sized below with the same demand, after the allocations
    // between); before the SSD tier, whose tickets are sized by the chunk.
    const std::int32_t planned_chunk = chunk_;
    const std::size_t planned_work   = wide_work_;
    if (options_.expert_cache) {
        const VramDemand demand = expert_frame_demand(residency_->frame_bytes());
        const VramSnapshot now  = vram_->query();
        const auto fit_start    = Clock::now();
        fit_wide_work_to_cache(size_expert_frames(now, demand).frames,
                               size_expert_frames(nominal_snapshot(now), demand).frames);
        // The forward's plans are made here first (Forward::plan_run and its siblings, memoized per shape).
        diagnostic("prefill chunk fitted to the expert cache in " +
                       std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - fit_start).count()) +
                       " ms (wide arena " + std::to_string(wide_work_ >> 20) + " MiB at " + std::to_string(chunk_) +
                       " tokens)",
                   DiagnosticLevel::Debug);
    }
    // The SSD expert tier (design §19.3.7): the banks were not pinned; RAM slots hold the
    // records the tier keeps and the rest are read from the artifact when a round needs them.
    if (const auto& store = parameters_.model.expert_store(); store.has_value()) {
        for (std::uint32_t l = 0; l < store->layers(); ++l) {
            if (store->record_bytes(l) != host_strides[l]) {
                throw std::logic_error("Qwen4: the expert store's records differ from the banks' strides");
            }
        }
        // Slots pooled by record size (a GGUF import's layers differ; HostExpertTier): a VRAM victim's
        // demotion copies its frame (its layer's pitch) into a slot of that size.
        HostExpertTier::Options tier;
        tier.ring = tier_ring_slots(options_, plan_.staging_slots);
        tier.busiest_call = tier_cpu_jobs(options_) + static_cast<std::uint32_t>(plan_.staging_slots);
        const std::uint32_t lists = tier.ring + tier.prefetch + tier.demotion;
        const std::uint64_t keys  = static_cast<std::uint64_t>(store->layers()) * store->experts();
        // Pinned slots up to every key besides the lists; unpinned records for the keys they leave.
        // With unpinned records, tier.bounce of the pinned slots stage their promotions and
        // tier.stream_bounce the prefill stream's copies of them.
        if (options_.prefill_stream && options_.expert_cache) {
            // A wide chunk streams about a layer's unpinned share of its experts.
            const double share = std::min(1.0, static_cast<double>(options_.expert_unpinned_bytes / record_stride) /
                                                   static_cast<double>(keys));
            const auto per_part = std::clamp<std::uint32_t>(
                (static_cast<std::uint32_t>(std::ceil(share * store->experts())) + 15U) / 16U * 16U,
                kStreamBounceMin, kStreamBounceMax);
            tier.stream_bounce = ExpertStream::kBounceParts * per_part;
        }
        tier.slots    = HostExpertTier::slots_for_bytes(*store, options_.expert_ram_bytes, tier);
        // The prefill stream's reads of SSD-only experts (one per layer walk span instead of one
        // per call) borrow RAM slots for the span (the lowest-ranked residents leave RAM).
        if (options_.prefill_stream && options_.expert_cache) { tier.stream = std::min(kStreamReadSlots, tier.slots / 8); }
        // The exclusive layout keeps RAM copies of as many VRAM experts as the RAM plan's reserve for a prefill's
        // loan and the KV growth (a loan takes shadowed experts first): without a floor the
        // shadows were RAM's first victims, a loan found 804 of its ~3,250 and the experts it evicted without a copy
        // came back from the SSD (2026-10-28, IQ3_S at 16K).
        if (options_.expert_ram_exclusive && options_.expert_cache) {
            // The frames the cache is sized to: its average frame, as every other sizing (a GGUF import's records
            // differ by layer, and the largest record undercounted the frames, and so the shadows, by their ratio).
            const std::uint64_t frames =
                size_expert_frames(vram_->query(), expert_frame_demand(residency_->frame_bytes())).frames;
            tier.shadow_floor =
                static_cast<std::uint32_t>(std::llround(static_cast<double>(frames) * options_.expert_shadow_share));
        }
        const std::uint32_t reserved =
            options_.expert_unpinned_bytes >= record_stride ? lists + tier.bounce + tier.stream_bounce : lists;
        tier.unpinned = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            options_.expert_unpinned_bytes / record_stride, keys - std::min<std::uint64_t>(keys, tier.slots - std::min(tier.slots, reserved))));
        tier.min_slots    = std::max<std::uint32_t>(kMinTierSlots, lists + kMinTierSlots / 2);
        tier.pin_reserve  = options_.later_pinned_bytes;
        const std::uint32_t needed = tier.min_slots + (tier.unpinned > 0 ? tier.bounce + tier.stream_bounce : 0U);
        if (tier.slots < needed) {
            throw std::runtime_error(
                who() + ": the SSD expert tier needs RAM for at least " + std::to_string(needed) +
                " pinned expert slots (" + std::to_string(tier.slots) +
                " fit in the RAM ledger's page-locked expert share; on Windows page-locked memory is limited to "
                "the GPU's shared memory, so lower --host-context-mib or close programs that use it)");
        }
        fetch_channel_ = std::make_unique<ops::offloaded_moe::FetchChannel>();
        tier.fetch     = fetch_channel_.get();
        // A layer walk's step calls ceil(layers / n) layers once per chunk of its n-chunk span (one
        // tier round per step): at most layers + n - 1 layer calls, with the narrowest chunk the KV
        // pool's growth cuts the default route's to.
        // A looping adapter visits its core layers once a pass, and each visit asks for its missing experts again (IC-D262).
        const auto visits = static_cast<std::uint32_t>(std::max<std::size_t>(store->layers(), c_.loops() ? c_.loop->visits.size() : 0U));
        tier.layer_calls  = visits + kWalkMaxTokens / static_cast<std::uint32_t>(std::max(smallest_chunk_, 1)) + 1U;
        // An expert stripe on a second drive: each record's tail is read from it while its head
        // is read from the artifact, at the same depth per drive.
        const ExpertStore* records = &*store;
        if (!options_.expert_stripe.empty()) {
            striped_store_.emplace(with_stripe(*store, read_expert_stripe(options_.expert_stripe),
                                               parameters_.model.info().artifact_id));
            records = &*striped_store_;
            tier.io.demand_depth *= 2;
            tier.io.total_depth = tier.io.demand_depth + tier.io.restore_depth + tier.io.prefetch_depth;
            diagnostic("SSD tier: expert record tails from " + options_.expert_stripe.string(),
                       DiagnosticLevel::Info);
        }
        // An EngineHost's slots: the records a chunk holds are this artifact's (its id), read whole; a stripe reads
        // the same bytes, so it shares them.
        if (options_.expert_slot_pool) {
            tier.pool          = options_.expert_slot_pool;
            tier.pool_identity = pool_identity();
        }
        // --expert-csf (LoadOptions::expert_csf) with NVFP4 banks: the RAM slots hold CSF records (the fill's and the
        // refills', compressed on the copy threads), ~5 % fewer bytes for each promotion, staged miss and CPU walk.
        if (parameters_.model.options().expert_csf) {
            std::vector<const runtime::expert_offload::ExpertBank*> banks;
            for (const execution::BlockParameters* stored : stored_layer_parameters()) {
                banks.push_back(stored->moe.bank);
            }
            tier.csf = runtime::expert_offload::tier_csf_shape(banks);
        }
        // The slots page-lock beside the startup fill's reads (HostExpertTier::fill_pool, candidates QK-06): a pool of
        // this start's own holds the chunks with the first keys of the fill order read into them, and the tier takes
        // them and keeps those records. Not with an EngineHost's pool (its chunks already hold records), an expert
        // stripe or CSF records.
        if (!options_.expert_slot_pool && options_.expert_stripe.empty() && !tier.csf) {
            const auto [load, source] = startup_expert_state(false);
            (void)source;
            const std::vector<std::uint32_t> order = tier_fill_order(load.state ? &*load.state : nullptr);
            startup_pool_ = std::make_shared<runtime::expert_offload::HostSlotPool>([](void* p) { (void)cudaFreeHost(p); });
            startup_fill_ = HostExpertTier::fill_pool(*records, tier, order, *startup_pool_, pool_identity());
            tier.pool          = startup_pool_;
            tier.pool_identity = pool_identity();
            char line[256];
            std::snprintf(line, sizeof(line),
                          "SSD expert tier: %u records (%.1f GiB) read into %u slot chunks while they were "
                          "page-locked, in %.1f s (page-locking %.1f s), %u reads failed",
                          startup_fill_.records,
                          static_cast<double>(startup_fill_.records) * static_cast<double>(records->record_bytes()) /
                              (1ULL << 30),
                          startup_fill_.chunks, startup_fill_.seconds, startup_fill_.pin_seconds, startup_fill_.failed);
            diagnostic(line, DiagnosticLevel::Debug);
        }
        tier_ = std::make_unique<HostExpertTier>(*records, std::move(tier));
        // What the tier did not take (another size, more than it pins) is released before anything else is
        // page-locked, so the Program ends with the memory a start without the host would hold.
        if (options_.expert_slot_pool) { options_.expert_slot_pool->release_idle(); }
        if (startup_pool_) { startup_pool_->release_idle(); }
        residency_->attach_tier(tier_.get(), options_.expert_ram_exclusive);
        if (tier_->refused_slots() > 0) {
            diagnostic("SSD expert tier: Windows refused to page-lock " + std::to_string(tier_->refused_slots()) +
                           " of the planned expert slots (its limit is the GPU's shared memory); they are kept as "
                           "unpinned records the CPU serves",
                       DiagnosticLevel::Warning);
        }
        if (!tier_->unpinned_lock_failure().empty()) {
            diagnostic("SSD expert tier: the OS would not lock the " + std::to_string(tier_->unpinned_records()) +
                           " unpinned expert records in RAM (" + tier_->unpinned_lock_failure() +
                           "); they still work, but under memory pressure the OS may page them out and responses slow down",
                       DiagnosticLevel::Warning);
        }
    }
    // After the tier (whose pinned slots are the probe's source when the banks stay in the
    // artifact), before the CPU service and the split take the measured rate.
    measure_link();
    device_error_ = PinnedHostBuffer(64);
    std::memset(device_error_.data(), 0, 64);
    experts.error = static_cast<std::uint32_t*>(device_error_.data());
    // TEMPORARY (INFERNIX_TMP_REPLAY_BENCH): the replay bench's round clock and CPU-wait word.
    if (temporary_switches::integer("INFERNIX_TMP_REPLAY_BENCH", -1, -1, std::int64_t{1} << 40) >= 0) {
        replay_clock_ = std::make_unique<RoundClock>();
        replay_wait_  = DeviceBuffer(256); // outside the planned ledger: one word, bench runs only
        replay_wait_.fill(0);
        experts.wait_ns = static_cast<unsigned long long*>(replay_wait_.p);
    }
    // The prefill stream copies records into ring slots of the frame pitch; a GGUF import's
    // banks keep their own (smaller) strides.
    if (options_.prefill_stream && options_.expert_cache) {
        ExpertStream::RecordOf record_of;
        if (tier_) {
            record_of = [tier = tier_.get()](std::uint32_t layer, std::uint32_t expert) {
                return tier->record(tier->key(layer, expert));
            };
        } else {
            std::vector<const std::uint8_t*> banks; // device addresses: the stream batches its copies
            for (const execution::BlockParameters* stored : stored_layer_parameters()) {
                banks.push_back(reinterpret_cast<const std::uint8_t*>(stored->moe.bank->planes.device_records));
            }
            record_of = [banks = std::move(banks), host_strides](std::uint32_t layer, std::uint32_t expert) {
                return banks[layer] + static_cast<std::size_t>(expert) * host_strides[layer];
            };
        }
        ExpertStream::Hold hold;
        ExpertStream::SsdReads ssd;
        if (tier_) {
            hold = [tier = tier_.get()](std::uint32_t layer, std::uint32_t expert) {
                tier->stream_pin(tier->key(layer, expert));
            };
            ssd.read = [tier = tier_.get()](std::uint32_t layer, std::uint32_t expert) {
                return tier->stream_read(tier->key(layer, expert));
            };
            ssd.wait    = [tier = tier_.get()](std::int32_t slot) { return tier->stream_wait(slot); };
            ssd.release = [tier = tier_.get()](std::int32_t slot) { tier->stream_release(slot); };
            ssd.landed  = [tier = tier_.get()](std::int32_t slot) { return tier->stream_landed(slot); };
            ssd.layer_cap = [tier = tier_.get()](std::uint32_t layer) { return tier->stream_layer_cap(layer); };
        }
        expert_stream_ = std::make_unique<ExpertStream>(c_.stored_layers(), c_.moe.experts, record_stride,
                                                                   std::move(record_of), !tier_, std::move(hold),
                                                                   host_strides, std::move(ssd));
        if (!csf_banks.empty()) { expert_stream_->set_csf(csf_banks, parameters_.layers.front().moe.bank->shape()); }
        if (tier_ && tier_->csf()) {
            expert_stream_->set_tier_csf(
                [tier = tier_.get()](std::uint32_t layer, std::uint32_t expert) {
                    return tier->record_csf(tier->key(layer, expert));
                },
                *tier_->csf());
        }
        if (tier_ && tier_->stream_bounce_slots() > 0) {
            // Unpinned records stream through the tier's bounce slots, still two layers ahead.
            HostExpertTier* tier = tier_.get();
            expert_stream_->set_staging(ExpertStream::Staging{
                .unpinned = [tier](std::uint32_t layer, std::uint32_t expert) {
                    return tier->unpinned_record(tier->key(layer, expert));
                },
                .slot     = [tier](std::uint32_t i) { return tier->stream_bounce_slot(i); },
                .copy     = [tier](std::span<const std::pair<std::uint8_t*, const std::uint8_t*>> copies) {
                    tier->copy_records(copies);
                },
                .per_part = tier->stream_bounce_slots() / ExpertStream::kBounceParts});
        }
        experts.stream = expert_stream_.get();
    }
    // Without the expert stream, a prompt call enqueued on an idle device reads its n-gram rows behind the gate
    // into a pinned image of its own (run_rows_behind): the io image's rows are restaged for the next call while
    // this call's gated copy may still wait at ple.layer.
    if (!expert_stream_ && io_layout_.mtp_ids > io_layout_.ngram) {
        gate_rows_host_ = PinnedHostBuffer(io_layout_.mtp_ids - io_layout_.ngram);
    }
    // CPU-served misses for decode and verify calls, and for every call of at most
    // kMaxCpuColumns columns (short prompts, chunk remainders, forced tokens), whose experts are
    // all thin and so give the same bits on either device (design 16.2); wider prefill chunks
    // stay on the GPU.
    // A GGUF import's records are computed by the ggml CPU route (ops/offloaded_sparse_moe/cpu/ggml_expert.h).
    // What the offload switches resolved to (their values are in the startup log's temporary switches line).
    {
        // Every expert in RAM (no SSD tier) or the exclusive layout's tier: the staging rule's own case (plan).
        testing::note_staging(plan_.staging_slots, options_.expert_ram_bytes == 0 || options_.expert_ram_exclusive);
        std::string line = "expert offload (temporary switches resolved): staging slots " +
                           std::to_string(plan_.staging_slots);
        if (one_column_divisor() != 0) {
            line += "; plain decode one-column divisor " + std::to_string(plain_divisor(0)) + " below " +
                    std::to_string(runtime::expert_offload::kPlainDivisorContext) + " context tokens, " +
                    std::to_string(plain_divisor(runtime::expert_offload::kPlainDivisorContext)) + " from there";
        }
        diagnostic(line, DiagnosticLevel::Debug);
    }
    // The team's size and CPUs (INFERNIX_TMP_CPU_PLACEMENT; today unpinned). The engine thread is not
    // isolated: Dense8 +0.15 %, IQ3_S -0.14 % (2026-10-28).
    placement_ = runtime::expert_offload::cpu_placement(
        temporary_switches::offload(),
        c_.exact_experts ? options_.cpu_ggml_expert_workers : options_.cpu_expert_workers);
    const std::uint32_t cpu_workers = this->cpu_workers();
    const std::uint32_t cpu_jobs    = options_.cpu_expert_jobs;
    const std::uint32_t assist_jobs = options_.cpu_assist_jobs;
    if (cpu_workers > 0 && cpu_jobs > 0) {
        // An A/B arm of the placement, or a team the host cut, shows without debug logging.
        if (!placement_.text.empty()) {
            diagnostic(placement_.text, placement_.announce ? DiagnosticLevel::Info : DiagnosticLevel::Debug);
        }
        // The team's rate sets the decode miss split (design §19.3.12): the service starts on the
        // reference rates, and its channels take the measured split after the warm start (below).
        // Decode and verification calls are CPU-served up to decode_columns; prefill calls up to
        // assist_max_columns take the assist cap (wider chunks stream or stage on the GPU).
        const int decode_columns = std::max(ops::offloaded_moe::kMaxCpuColumns, lanes * max_width_);
        const bool assist        = assist_jobs > 0 && decode_columns < assist_max_columns();
        // With the multiplicity planner (mult_miss_plan) the channels' job cap scales
        // with the round's column budget (lanes * max_width_ * top_k, at most min(E, kMaxCpuJobs)), so
        // the planner's cost cut, not the cap of cpu_expert_jobs, decides how many thin misses go to the
        // CPU. The calls the planner does not plan keep cpu_expert_jobs (ForwardExperts::unplanned_cpu_jobs).
        const std::uint32_t decode_cpu_jobs = [&]() -> std::uint32_t {
            const std::uint32_t limit = static_cast<std::uint32_t>(ops::offloaded_moe::kMaxCpuJobs);
            if (!mult_miss_plan()) { return std::min<std::uint32_t>(cpu_jobs, limit); }
            const std::uint64_t upper = static_cast<std::uint64_t>(lanes) *
                                        static_cast<std::uint64_t>(max_width_) *
                                        static_cast<std::uint64_t>(c_.moe.top_k);
            const std::uint64_t cap   = std::min<std::uint64_t>(c_.moe.experts, limit);
            return static_cast<std::uint32_t>(std::min<std::uint64_t>(cap, std::max<std::uint64_t>(cpu_jobs, upper)));
        }();
        std::vector<ops::offloaded_moe::CpuMissService::Layer> service_layers;
        const LoraBinding* adapter = parameters_.model.lora();
        for (const execution::BlockParameters* stored : stored_layer_parameters()) {
            const execution::BlockParameters& layer = *stored;
            service_layers.push_back({.records       = reinterpret_cast<const std::uint8_t*>(layer.moe.bank->planes.records),
                                      .record_stride = layer.moe.bank->planes.record_stride,
                                      .csf           = layer.moe.bank->planes.records != nullptr ? layer.moe.bank->csf.host
                                                                                                 : nullptr,
                                      .scales        = layer.moe.bank->scales.data(),
                                      .ggml          = ggml_format(*layer.moe.bank),
                                      .decode_scales = layer.moe.bank->decode_scales.empty()
                                                           ? nullptr
                                                           : layer.moe.bank->decode_scales.data(),
                                      .lora          = adapter != nullptr && adapter->experts ? adapter->experts->host(service_layers.size()) : nullptr});
        }
        cpu_service_ = std::make_unique<ops::offloaded_moe::CpuMissService>(
            std::move(service_layers),
            ops::offloaded_moe::CpuMissService::Options{
                .workers     = static_cast<int>(cpu_workers),
                .max_jobs    = static_cast<int>(decode_cpu_jobs),
                .max_columns = assist ? assist_max_columns() : decode_columns,
                .pcie_divisor = pcie_divisor(),
                .one_column_divisor = one_column_divisor(),
                .pcie_share  = pcie_share(),
                .wide_from   = assist ? decode_columns + 1 : 0,
                .wide_jobs   = assist ? static_cast<int>(std::min<std::uint32_t>(assist_jobs, ops::offloaded_moe::kMaxCpuJobs)) : 0,
                .cpus        = placement_.cpus,
                .activation  = parameters_.layers.front().moe.bank->activation,
                .narrow_a16  = cpu_narrow_a16(),
                .ggml_a8     = cpu_ggml_a8(),
                .nvfp4_a8    = cpu_narrow_a16() == ops::offloaded_moe::NarrowA16::kA8,
                // W4A4 banks' W4A16 decode and verification calls (MoeConfig::a16_decode).
                .a16_requests = c_.moe.a16_decode,
                // The banks' geometry (Flash-Next's, or Qwen4-35B-A3B's with its experts offloaded): the
                // default, Flash-Next's, made the 35B's smaller records read as an incomplete layer.
                .shape       = parameters_.layers.front().moe.bank->shape(),
                .experts     = static_cast<int>(c_.moe.experts),
                .records     = tier_.get(), // tier mode: SSD-only jobs read through the tier
                .tier_csf_pitch = tier_ && tier_->csf() ? tier_->csf_pitch() : 0,
                // Reported when it happens; check_device_error then stops the Engine with it.
                .on_failure  = [this](const std::string& why) {
                    diagnostic(who() + ": the CPU expert service stopped serving misses: " + why,
                               DiagnosticLevel::Error);
                }});
        for (std::uint32_t l = 0; l < c_.num_hidden_layers; ++l) {
            experts.cpu.push_back(cpu_service_->channel(static_cast<int>(c_.stored_layer(l))));
            // Plain decode's divisor follows the context (plain_divisor): the calls read it from
            // the io word each round uploads.
            if (one_column_divisor() != 0) {
                experts.cpu.back().one_column_divisor_device =
                    reinterpret_cast<const std::int32_t*>(static_cast<std::byte*>(io_device_.p) + io_layout_.divisor);
            }
        }
        if (decode_cpu_jobs != std::min<std::uint32_t>(cpu_jobs, ops::offloaded_moe::kMaxCpuJobs)) {
            experts.unplanned_cpu_jobs = static_cast<std::int32_t>(std::min<std::uint32_t>(cpu_jobs, ops::offloaded_moe::kMaxCpuJobs));
        }
        if (assist && expert_stream_ && options_.prefill_cpu_split) {
            split_policy_                 = std::make_unique<SplitPolicy>(*this);
            experts.split                 = split_policy_.get();
            experts.split_keep_columns    = split_keep_columns();
            experts.split_wide_keep_below = split_wide_keep_below();
        }
    }
    create_prefix_cache();

    // The VRAM expert cache takes what the fixed allocations, the reserve for graph
    // executables and the display headroom leave (design §19.3.7). Its frames are the one
    // elastic allocation: a chunk the driver places in system memory (another program took
    // memory since the reading) is given back and the cache stops growing there.
    std::optional<std::uint64_t> free_after_frames; // the debug line before the graphs' capture
    // Resident experts size no frames: their reserve is the one Engine::plan's sizing kept beside the KV pool
    // (plan_device_memory: a fixed pool's internal_reserve for the plan's graphs), which the memory summary and
    // the VRAM ledger report.
    if (!options_.expert_cache) { sizing_.reserve = internal_reserve(plan_.bytes.graph_bound, VramDemand{}.graph_bytes, false); }
    if (options_.expert_cache) {
        const VramDemand demand = expert_frame_demand(residency_->frame_bytes());
        sizing_                 = size_expert_frames(vram_->query(), demand);
        // Each pool maps whole chunks: one chunk of slack per pool (Engine::plan's too).
        const std::uint32_t slack =
            pool_slack_frames(residency_->pools(), ExpertResidency::kChunkBytes, residency_->frame_bytes());
        sizing_.frames = sizing_.frames > slack ? sizing_.frames - slack : 0U;
        diagnostic(sizing_.describe(), DiagnosticLevel::Debug); // its frames are the "of M frames" below
        const auto grown =
            residency_->resize(sizing_.frames, device_.stream, *vram_, GrowthLimit{sizing_.headroom, sizing_.reserve});
        if (grown.spilled != 0) {
            diagnostic(std::to_string(grown.spilled >> 20) + " MiB of the expert frames were placed in system memory "
                   "and given back; the expert cache starts with " + std::to_string(grown.frames) + " of " +
                   std::to_string(sizing_.frames) + " frames", DiagnosticLevel::Warning);
            diagnostic("expert frames: the chunk read as placed in system memory: " + grown.spill_readings,
                       DiagnosticLevel::Debug);
        } else if (grown.short_of_room) {
            diagnostic(short_of_room_line(grown.frames, sizing_.frames), DiagnosticLevel::Info);
        } else if (grown.refused) {
            diagnostic("the GPU refused expert-cache memory; the cache starts with " +
                                                 std::to_string(grown.frames) + " of " +
                                                 std::to_string(sizing_.frames) + " frames", DiagnosticLevel::Warning);
        }
        sizing_.frames = grown.frames;
        free_after_frames = vram_->query().device_free;
        start_vram_monitor(demand);
        const std::uint32_t nominal = size_expert_frames(nominal_snapshot(sizing_.snapshot), demand).frames;
        const std::uint64_t lends   = fit_wide_work_to_cache(grown.frames, nominal > slack ? nominal - slack : 0U);
        if (chunk_ != planned_chunk) {
            const bool narrows = options_.free_cache_resume && smallest_chunk_ < chunk_;
            diagnostic("prefill chunk " + std::to_string(planned_chunk) + " needs " + std::to_string(planned_work >> 20) +
                           " MiB of workspace, more than the expert cache can lend" +
                           (options_.free_cache_resume ? "" : " with the KV pool at its capacity") + " (" +
                           std::to_string(lends >> 20) + " MiB); prefilling at " + std::to_string(chunk_) + " tokens" +
                           (narrows ? ", and down to " + std::to_string(smallest_chunk_) + " as contexts fill the KV pool" : ""),
                       DiagnosticLevel::Warning);
        }
        if (options_.reproducible && options_.vram_in_use_before_load && chunk_ < nominal_chunk_) {
            diagnostic("the expert cache is smaller than the one the reproducible route fits its prefill chunk to (" +
                           std::to_string(*options_.vram_in_use_before_load >> 20) + " MiB of VRAM were in use before "
                           "loading, against a nominal " + std::to_string(runtime::expert_offload::kNominalInUseBytes >> 20) +
                           "): this launch prefills at " + std::to_string(chunk_) + " tokens instead of " +
                           std::to_string(nominal_chunk_) + ", so its output can differ from a launch that fits " +
                           std::to_string(nominal_chunk_) + " (free VRAM, or set --prefill-chunk " +
                           std::to_string(chunk_) + " on every launch)",
                       DiagnosticLevel::Warning);
        }
    }
    if (!options_.resident_experts) { // resident: no frames (ForwardExperts::frame_bases empty)
        for (std::uint32_t l = 0; l < c_.num_hidden_layers; ++l) {
            experts.frame_bases.push_back(residency_->frame_base(c_.stored_layer(l)));
            experts.frame_pitches.push_back(residency_->frame_pitch(c_.stored_layer(l)));
        }
    }
    experts.route_log    = residency_->route_log();
    experts.route_stride = residency_->route_stride();
    for (std::uint32_t l = 0; l < c_.num_hidden_layers; ++l) { experts.frames[l] = residency_->table(c_.stored_layer(l)); }
    experts.landing       = residency_->landing_table();
    experts.landed        = residency_->landed_log();
    experts.landing_slots = static_cast<std::int32_t>(ExpertResidency::kLandingSlots);
    experts.misses_in_place = misses_in_place();
    experts.tail_skip_rank = static_cast<std::int32_t>(options_.expert_tail_skip);
    if (tier_) {
        for (std::uint32_t l = 0; l < c_.num_hidden_layers; ++l) {
            experts.host_tables.push_back(residency_->record_table(c_.stored_layer(l)));
            experts.fetch.push_back(fetch_channel_->channel(static_cast<int>(c_.stored_layer(l))));
        }
        experts.tier_csf_pitch = tier_->csf() ? tier_->csf_pitch() : 0;
    }
    if (!options_.resident_experts) { warm_start_experts(); }
    // The CPU team's rates, read until they settle (cpu_rates.cpp) on the pinned banks or the SSD tier's
    // RAM copies (it has none before its fill), so the decode miss split follows this record size and CPU,
    // not the reference.
    if (cpu_service_) {
        measure_cpu_rate_settled(record_stride);
        const auto [wide_share, wide_from] = wide_link_share();
        const AssistShare assist           = assist_link_share();
        for (auto& channel : experts.cpu) {
            channel.pcie_divisor      = pcie_divisor();
            channel.pcie_share        = pcie_share();
            channel.wide_share        = wide_share;
            channel.wide_share_from   = wide_from;
            channel.assist_share      = assist.share;
            channel.assist_share_wide = assist.wide;
            channel.assist_ramp_from  = assist.ramp_from;
        }
    }
    if (mult_miss_plan()) { init_mult_miss_plan(experts); }
    if (!options_.route_trace.empty() && !options_.resident_experts) { // resident: no route log to trace
        trace_ = std::make_unique<RouteTrace>(
            options_.route_trace,
            RouteTraceSetup{.layers             = c_.num_hidden_layers,
                            .experts            = c_.moe.experts,
                            .top_k              = c_.moe.top_k,
                            .frames             = residency_->frames(),
                            .max_columns        = static_cast<std::uint32_t>(columns_),
                            .lanes              = options_.max_concurrency,
                            .max_width          = static_cast<std::uint32_t>(max_width_),
                            .mtp_draft_tokens   = static_cast<std::uint32_t>(mtp_k_),
                            .ngram_draft_tokens = options_.ngram_draft_tokens,
                            .prefill_chunk      = static_cast<std::uint32_t>(chunk_)});
    }
    if (plan_.dspine2) { dspine2_kv_ = kv; } // the DSpine2 drafter reads the target's K/V too
    forward_ = std::make_unique<execution::Forward>(parameters_, device_, *work_, std::move(state), std::move(kv),
                                                    std::move(experts), dim(options_.max_context), options_.fast_paths);
    // --dynamic-ablation: every cut reads the lanes' bytes, before any graph captures a call.
    if (gate_lanes_.p != nullptr) {
        forward_->set_lane_cut(static_cast<const std::uint8_t*>(gate_lanes_.p), gate_lanes_host_.data());
    }
    if (dflash2_) { create_dflash2_drafter(); }
    if (free_after_frames) {
        // What startup takes from the device after the frames' sizing, before the graphs (the sizing planned for
        // the graphs' reserve and the headroom only).
        device_.synchronize();
        diagnostic("VRAM after the expert frames: " + std::to_string(*free_after_frames >> 20) + " MiB free; " +
                       std::to_string(vram_->query().device_free >> 20) + " MiB before the CUDA graphs' capture",
                   DiagnosticLevel::Debug);
    }
    capture_graph_set();
    device_.synchronize();
    report_lane_cost(lanes, residency_->frame_bytes());
    report_prefill_groups();
}

} // namespace infernix::models::qwen4::detail
