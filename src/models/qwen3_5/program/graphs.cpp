#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/context_work.h"
#include "models/qwen3_5/program/execution_context.h"
#include "models/qwen3_5/program/planning/graph_profiles.h"
#include "core/nvtx.h"
#include "core/device.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::models::qwen3_5::detail {

namespace {

void validate_graph_profiles(const std::vector<GraphExecutionProfile>& profiles,
                             std::uint32_t max_frontier, const char* label);

void validate_graph_profiles(const std::vector<GraphExecutionProfile>& profiles,
                             std::uint32_t max_frontier, const char* label) {
    if (profiles.empty() || profiles.front().min != 0 || profiles.back().max != max_frontier) {
        throw std::logic_error(std::string(label) + " CUDA Graph coverage has invalid endpoints");
    }
    for (std::size_t i = 0; i < profiles.size(); ++i) {
        if (profiles[i].min > profiles[i].max ||
            (i != 0 && profiles[i].min != profiles[i - 1].max + 1)) {
            throw std::logic_error(std::string(label) + " CUDA Graph coverage has a gap");
        }
    }
}

void instantiate_graph_family(DecodeGraphFamily& family, const char* label, DeviceContext& device) {
    if (family.profiles.empty()) {
        throw std::logic_error(std::string(label) + " CUDA Graph family has no profiles");
    }

    for (std::size_t i = 0; i < family.profiles.size(); ++i) {
        DecodeGraphProfile& profile = family.profiles[i];
        if (!profile.definition.ready()) {
            throw std::logic_error(std::string(label) + " CUDA Graph definition is empty");
        }
        const auto existing =
            std::find_if(family.topologies.begin(), family.topologies.end(),
                         [&](const DecodeGraphTopology& topology) {
                             return topology.topology_class == profile.topology_class;
                         });
        if (existing != family.topologies.end()) { continue; }

        family.topologies.emplace_back();
        DecodeGraphTopology& topology = family.topologies.back();
        topology.topology_class       = profile.topology_class;
        topology.executable.instantiate(profile.definition);
        topology.installed_profile = i;
    }

    const auto install_and_upload = [&](DecodeGraphTopology& topology, std::size_t profile_index) {
        DecodeGraphProfile& profile = family.profiles[profile_index];
        if (topology.installed_profile != profile_index) {
            topology.executable.update(profile.definition);
            topology.installed_profile = profile_index;
        }
        topology.executable.upload(device.stream);
        device.synchronize();
    };

    for (DecodeGraphTopology& topology : family.topologies) {
        std::optional<std::size_t> first_profile;
        for (std::size_t i = 0; i < family.profiles.size(); ++i) {
            if (family.profiles[i].topology_class == topology.topology_class) {
                if (!first_profile) {
                    first_profile = i;
                    install_and_upload(topology, i);

                    continue;
                }
                install_and_upload(topology, i);
            }
        }
        if (!first_profile) {
            throw std::logic_error(std::string(label) + " CUDA Graph topology has no definitions");
        }
        if (topology.installed_profile != *first_profile) {
            install_and_upload(topology, *first_profile);
        }
    }
}

} // namespace

DecodeGraphProfile& DecodeGraphFamily::select(std::uint32_t batch_size, std::uint32_t frontier) {
    const auto it =
        std::find_if(profiles.begin(), profiles.end(), [&](const DecodeGraphProfile& p) {
            return p.batch_size == batch_size && p.min_execution_frontier <= frontier &&
                   frontier <= p.max_execution_frontier;
        });
    if (it == profiles.end()) {
        throw std::logic_error("CUDA Graph profile coverage is incomplete");
    }
    return *it;
}

DecodeGraphExecutable& DecodeGraphFamily::install(DecodeGraphProfile& profile) {
    const auto it =
        std::find_if(topologies.begin(), topologies.end(), [&](const DecodeGraphTopology& t) {
            return t.topology_class == profile.topology_class;
        });
    if (it == topologies.end()) { throw std::logic_error("CUDA Graph topology is unavailable"); }
    const auto index = static_cast<std::size_t>(&profile - profiles.data());
    if (it->installed_profile != index) {
        it->installed_profile = std::numeric_limits<std::size_t>::max(); // a refused update leaves the executable undefined
        it->executable.update(profile.definition);
        it->installed_profile = index;
    }
    return it->executable;
}

void ProgramImpl::prepare_graphs() {
    if (!use_cuda_graph) { return; }
    // The graphs are captured at the default loop depth; a round at another depth runs eagerly (round_graphs).
    io.loop_depth = graph_loop_depth;
    nvtx::ScopedRange prepare_range(nvtx::Name::CudaGraphPrepare, nvtx::Category::Graph);

    std::array<StateImageHandle, kMaximumConcurrency> capture_states{};
    for (std::uint32_t row = 0; row < max_concurrency; ++row) {
        std::optional<StateImageHandle> state = state_store->reserve_reset(device.stream);
        if (!state) { throw std::bad_alloc(); }
        capture_states[row] = *state;
    }
    const auto capture_state_slot = [&](std::uint32_t row) {
        return state_store->physical_slot(capture_states.at(row));
    };

    std::vector<KVAddressSpaceHandle> text_capture_allocations;
    std::vector<KVAddressSpaceHandle> mtp_capture_allocations;
    std::vector<KVAddressSpaceHandle> dflash_capture_allocations;
    const auto reserve_capture_rows = [&](qwen3_5::PagedKVCache& cache,
                                          KVAddressSpaceStore& addresses,
                                          std::vector<KVAddressSpaceHandle>& allocations,
                                          const char* label) {
        DeviceKVPagePool& pool       = cache.page_pool();
        KVExecutionTablePool& tables = cache.execution_tables();
        if (pool.capacity_pages() < max_concurrency) {
            throw std::invalid_argument(std::string(label) +
                                        " cannot provide one Paged KV page per concurrent request");
        }
        allocations.reserve(max_concurrency);
        for (std::uint32_t row = 0; row < max_concurrency; ++row) {
            std::optional<KVAddressSpaceHandle> allocation =
                addresses.create_active(1, static_cast<std::int32_t>(row), device.stream);
            if (!allocation) { throw std::bad_alloc(); }
            allocations.push_back(*allocation);
            addresses.ensure_mapped_to_tokens(*allocation, 1, device.stream);

            // Capture profiles exercise arbitrary context envelopes. Repeating each row's private
            // page across its temporary table keeps every dummy read/write address valid without
            // reserving C full contexts solely for graph construction.
            tables.publish_repeated(addresses.execution_row(*allocation).handle(),
                                    addresses.physical_page(*allocation, 0),
                                    tables.logical_page_capacity(), device.stream);
        }
    };
    reserve_capture_rows(decoder->text_kv, *text_kv_addresses, text_capture_allocations,
                         "target KV cache");
    if (speculative_backend == SpeculativeBackend::Mtp) {
        reserve_capture_rows(*decoder->mtp_cache(), *backend_kv_addresses, mtp_capture_allocations,
                             "MTP KV cache");
    } else if (dflash && dflash->full) {
        reserve_capture_rows(*dflash->full, *backend_kv_addresses, dflash_capture_allocations,
                             "DFlash Full KV cache");
    }
    device.synchronize();

    const auto clear_stable_controls = [&] {
        std::vector<Tensor> controls{
            io.token,
            io.pos,
            io.rope_pos,
            io.rope_delta,
        };
        if (io.mtp) {
            controls.push_back(io.mtp->position);
            controls.push_back(io.mtp->draft_tokens);
            controls.push_back(io.mtp->target_input_ids);
            controls.push_back(io.mtp->target_positions);
        }
        if (io.dflash_prefill) { controls.push_back(io.dflash_prefill->local_append_count); }
        for (const Tensor& tensor : controls) {
            CUDA_CHECK(cudaMemsetAsync(tensor.data, 0, tensor.bytes(), device.stream));
        }
    };
    const auto zero_capture_pages =
        [&](qwen3_5::PagedKVCache& cache, const KVAddressSpaceStore& addresses,
            const std::vector<KVAddressSpaceHandle>& allocations, std::uint32_t batch_size) {
            std::vector<DeviceKVPageHandle> pages;
            pages.reserve(batch_size);
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                pages.push_back(addresses.physical_page(allocations[row], 0));
            }
            cache.page_pool().zero_pages(pages, device.stream);
        };
    // capture_tree selects a tree round: rows whose whole tree fits verify a tree of
    // capture_drafts + 1 columns built from capture_proposal_drafts main-chain proposals.
    // capture_ngram_tree: an n-gram tree family's representative, whose rows verify chain rows (the
    // round's tree rows and masks come from the ingress).
    const auto prepare_representative = [&](std::uint32_t frontier, std::uint32_t batch_size,
                                            std::uint32_t capture_drafts,
                                            std::uint32_t capture_proposal_drafts,
                                            bool capture_tree = false, bool capture_ngram_tree = false) {
        if (batch_size == 0 || batch_size > max_concurrency) {
            throw std::logic_error("CUDA Graph representative batch is invalid");
        }
        work.reset();
        clear_stable_controls();
        zero_capture_pages(decoder->text_kv, *text_kv_addresses, text_capture_allocations,
                           batch_size);
        if (decoder->mtp_cache() != nullptr) {
            zero_capture_pages(*decoder->mtp_cache(), *backend_kv_addresses,
                               mtp_capture_allocations, batch_size);
        }
        if (dflash && dflash->full) {
            zero_capture_pages(*dflash->full, *backend_kv_addresses, dflash_capture_allocations,
                               batch_size);
        }
        for (std::uint32_t row = 0; row < batch_size; ++row) {
            state_images->zero_slot(capture_state_slot(row), device.stream);
            if (dflash) {
                const Tensor pending =
                    dflash->pending_features.slice(2, static_cast<std::int32_t>(row), 1);
                CUDA_CHECK(cudaMemsetAsync(pending.data, 0, pending.bytes(), device.stream));
            }
        }
        set_device_i32(io.pos, checked_i32(frontier, "graph representative position"));
        set_device_i32(io.rope_pos, checked_i32(frontier, "graph representative rope position"));
        if (io.mtp) {
            set_device_i32(io.mtp->position,
                           checked_i32(frontier, "graph representative MTP position"));
        }
        if (io.dflash_decode) {
            *dflash_host_ingress = {};
            *dflash_host_egress  = {};
            const std::uint32_t width = capture_drafts + 1U;
            const bool tree_row       = capture_tree && capacity - frontier - 1U >= capture_drafts;
            const std::uint32_t extent =
                tree_row ? capture_drafts
                         : std::min({capture_drafts, capture_proposal_drafts, capacity - frontier - 1U});
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                for (std::uint32_t step = 0; step < capture_drafts; ++step) {
                    const auto base = row * capture_drafts * ops::kSparseSpeculativeCandidates +
                                      step * ops::kSparseSpeculativeCandidates;
                    dflash_host_ingress->ngram_q[base] = 1.0F;
                    for (std::uint32_t slot = 0; slot < ops::kSparseSpeculativeCandidates; ++slot) {
                        dflash_host_ingress->ngram_candidates[base + slot] = slot;
                    }
                }
            }
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                dflash_host_ingress->anchors[row] = 0;
                dflash_host_ingress->execution_frontiers[row] =
                    checked_i32(frontier, "graph representative DFlash frontier");
                dflash_host_ingress->context_frontiers[row] =
                    checked_i32(frontier, "graph representative DFlash context frontier");
                dflash_host_ingress->proposal_valid_columns[row] =
                    static_cast<std::int32_t>((is_sparse_draft_backend(speculative_backend)
                                                   ? capture_proposal_drafts
                                                   : std::min(extent, capture_proposal_drafts)) +
                                              1U);
                dflash_host_ingress->proposal_extents[row] = static_cast<std::int32_t>(extent);
                dflash_host_ingress->target_valid_columns[row] =
                    static_cast<std::int32_t>(extent + 1U);
                for (std::uint32_t column = 0; column < width; ++column) {
                    // The device adds a tree column's depth to the anchor position.
                    const std::uint32_t offset = tree_row ? 0U : std::min(column, extent);
                    dflash_host_ingress->target_rope_positions[row * width + column] = checked_i32(
                        frontier + offset, "graph representative DFlash target RoPE position");
                }
                dflash_host_ingress->text_kv_table_rows[row]      = static_cast<std::int32_t>(row);
                dflash_host_ingress->dflash_kv_table_rows[row]    = static_cast<std::int32_t>(row);
                dflash_host_ingress->active_lanes[row]            = static_cast<std::int32_t>(row);
                dflash_host_ingress->state_source_slots[row]      = capture_state_slot(row);
                dflash_host_ingress->state_destination_slots[row] = capture_state_slot(row);
                dflash_host_ingress->sampling[row]                = {};
                dflash_host_ingress->copy_rows[row]               = 1;
                if (capture_ngram_tree) {
                    const ops::SpeculativeTreeRow chain = runtime::speculative::ngram_chain_row(extent);
                    dflash_host_ingress->ngram_tree_rows[row] = chain;
                    runtime::speculative::write_ngram_tree_masks(chain, width,
                                           std::span<std::uint32_t>(dflash_host_ingress->ngram_tree_masks)
                                               .subspan(row * width, width));
                }
            }
        }
        if (io.mtp_decode) {
            *mtp_host_ingress = {};
            *mtp_host_egress  = {};
            // A tree family's representative rows verify the whole tree where it fits, built on
            // one-hot proposals of the window's chain (the sparse planes at the chain length).
            const bool tree_row        = capture_tree && capacity - frontier - 1U >= capture_drafts;
            const std::uint32_t extent = tree_row ? capture_drafts
                                         : capture_tree
                                             ? std::min(neural_draft_window, capacity - frontier - 1U)
                                             : std::min(capture_drafts, capacity - frontier - 1U);
            const std::uint32_t width  = capture_drafts + 1U;
            const std::uint32_t sparse = capture_tree ? neural_draft_window : capture_drafts;
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                mtp_host_ingress->anchors[row] = 0;
                mtp_host_ingress->base_frontiers[row] =
                    checked_i32(frontier, "graph representative MTP frontier");
                mtp_host_ingress->remaining_budgets[row] =
                    checked_i32(capacity, "graph representative MTP budget");
                mtp_host_ingress->current_extents[row] = static_cast<std::int32_t>(extent);
                mtp_host_ingress->target_valid_columns[row] =
                    static_cast<std::int32_t>(extent + 1U);
                for (std::uint32_t step = 0; step < capture_drafts; ++step) {
                    mtp_host_ingress->current_drafts[row * capture_drafts + step] = 0;
                }
                // The deepest proposal any round may run, and (sampled-mtp-drafts) one-hot
                // proposals of the representative drafts.
                mtp_host_ingress->proposal_limits[row] = static_cast<std::int32_t>(neural_draft_window);
                if (execution_schedule.sampled_mtp_drafts && sparse <= kMtpDecodeMaximumDrafts) {
                    for (std::uint32_t step = 0; step < sparse; ++step) {
                        const auto base = (row * sparse + step) * kMtpSparseSlots;
                        for (std::uint32_t slot = 0; slot < kMtpSparseSlots; ++slot) {
                            mtp_host_ingress->current_candidates[base + slot] = static_cast<TokenId>(slot);
                            mtp_host_ingress->current_q[base + slot]          = slot == 0 ? 1.0F : 0.0F;
                        }
                        const auto scores = (row * sparse + step) * kMtpSampledDraftRanks;
                        for (std::int32_t rank = 0; rank < kMtpSampledDraftRanks; ++rank) {
                            mtp_host_ingress->current_scores[scores + static_cast<std::uint32_t>(rank)] =
                                rank == 0 ? 0.0F : -std::numeric_limits<float>::infinity();
                        }
                    }
                }
                for (std::uint32_t column = 0; column < width; ++column) {
                    // The device adds a tree column's depth to the anchor position.
                    const std::uint32_t offset = tree_row ? 0U : std::min(column, extent);
                    mtp_host_ingress->target_rope_positions[row * width + column] =
                        checked_i32(frontier + offset, "graph representative MTP RoPE position");
                }
                mtp_host_ingress->text_kv_table_rows[row]      = static_cast<std::int32_t>(row);
                mtp_host_ingress->mtp_kv_table_rows[row]       = static_cast<std::int32_t>(row);
                mtp_host_ingress->state_source_slots[row]      = capture_state_slot(row);
                mtp_host_ingress->state_destination_slots[row] = capture_state_slot(row);
                mtp_host_ingress->rope_deltas[row]             = 0;
                mtp_host_ingress->sampling[row]                = {};
                if (capture_ngram_tree) {
                    // Chain rows of one-hot laws at the representative drafts.
                    const ops::SpeculativeTreeRow chain = runtime::speculative::ngram_chain_row(extent);
                    mtp_host_ingress->ngram_tree_rows[row] = chain;
                    runtime::speculative::write_ngram_tree_masks(chain, width,
                                           std::span<std::uint32_t>(mtp_host_ingress->ngram_tree_masks)
                                               .subspan(row * width, width));
                    for (std::uint32_t step = 0; step < capture_drafts; ++step) {
                        const auto base = (row * capture_drafts + step) * kMtpSparseSlots;
                        for (std::uint32_t slot = 0; slot < kMtpSparseSlots; ++slot) {
                            mtp_host_ingress->ngram_tree_candidates[base + slot] = static_cast<TokenId>(slot);
                            mtp_host_ingress->ngram_tree_q[base + slot]          = slot == 0 ? 1.0F : 0.0F;
                        }
                    }
                }
            }
        }
        if (io.ordinary) {
            *ordinary_host_ingress = {};
            *ordinary_host_egress  = {};
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                ordinary_host_ingress->tokens[row] = 0;
                ordinary_host_ingress->cache_positions[row] =
                    checked_i32(frontier, "graph representative ordinary position");
                ordinary_host_ingress->rope_positions[row] =
                    checked_i32(frontier, "graph representative ordinary RoPE position");
                ordinary_host_ingress->text_kv_table_rows[row] = static_cast<std::int32_t>(row);
                ordinary_host_ingress->state_source_slots[row] = capture_state_slot(row);
                ordinary_host_ingress->state_destination_slots[row] = capture_state_slot(row);
                ordinary_host_ingress->sampling[row]                = {};
            }
        }
    };
    const auto prepare_ordinary = [&](std::uint32_t frontier, std::uint32_t batch_size) {
        prepare_representative(frontier, batch_size, 0, 0);
    };
    const auto execution_core = [&] {
        return execution::ExecutionCore{device,
                                        parameters,
                                        work,
                                        *state_images,
                                        replay_records ? &*replay_records : nullptr,
                                        io,
                                        prefill_hidden,
                                        prefill_chunk,
                                        proposal_head,
                                        execution_schedule};
    };

    if (speculative_backend == SpeculativeBackend::None) {
        const auto ordinary_profiles = ordinary_graph_profiles(capacity);
        validate_graph_profiles(ordinary_profiles, capacity - 1, "ordinary");
        const std::uint32_t ordinary_batch_limit = max_concurrency;
        execution::OrdinaryBatchContext ordinary_state{
            execution_core(),      decoder->text_kv,
            *io.ordinary,          *ordinary_host_ingress,
            *ordinary_host_egress, state_images->continuation_hidden_store()};
        const GraphExecutionProfile code_warm = ordinary_profiles.front();
        prepare_ordinary(code_warm.min, 1);
        device.synchronize();
        execution::ordinary_decode_batch(ordinary_state, 1, {code_warm.min + 1, code_warm.max + 1},
                                         nullptr);
        device.synchronize();

        const bool conditional = parameters.model.options().dynamic_lora;
        const auto capture_family = [&](DecodeGraphFamily& family, bool stock) {
            family.profiles.reserve(ordinary_profiles.size() * ordinary_batch_limit);
            for (std::uint32_t batch_size = 1; batch_size <= ordinary_batch_limit; ++batch_size) {
                for (const GraphExecutionProfile planned : ordinary_profiles) {
                    family.profiles.emplace_back();
                    DecodeGraphProfile& profile    = family.profiles.back();
                    profile.batch_size             = batch_size;
                    profile.min_execution_frontier = planned.min;
                    profile.max_execution_frontier = planned.max;
                    profile.topology_class =
                        planned.topology_class * ordinary_batch_limit + (batch_size - 1U);
                    const ops::CausalAttentionExecutionEnvelope envelope{planned.min + 1,
                                                                         planned.max + 1};
                    ordinary_state.adapter_call = stock ? execution::AblateCutCall::None :
                        conditional && batch_size == 1 ? execution::AblateCutCall::All : execution::AblateCutCall::Lanes;
                    execution::capture_ordinary_decode_batch(ordinary_state,
                                                             static_cast<std::int32_t>(batch_size),
                                                             envelope, profile.definition);
                }
            }

            instantiate_graph_family(family, stock ? "ordinary stock" : "ordinary", device);
            for (auto& topology : family.topologies) {
                const auto& profile = family.profiles[*topology.installed_profile];
                prepare_ordinary(profile.min_execution_frontier, profile.batch_size);
                device.synchronize();
                topology.executable.launch(device.stream);
                device.synchronize();
            }
        };
        capture_family(ordinary_graphs, false);
        if (conditional) { capture_family(stock_graphs, true); }
    }
    if (speculative_backend != SpeculativeBackend::None) {
        using execution::SpeculativePhase;
        const bool mtp = speculative_backend == SpeculativeBackend::Mtp;
        // adaptive-dflash: one proposal graph per batch size and drafter profile drafts the whole
        // block; each split family's Verify reads its leading drafts. Captured first so the split
        // families' warm-ups run on a real proposal.
        const bool split_rounds =
            std::any_of(round_families.begin(), round_families.end(),
                        [](const SpeculativeRoundFamily& round) { return round.shape.split; });
        // Only one row splits its rounds where a batch length runs the others plain.
        const std::uint32_t split_batches =
            std::any_of(round_families.begin(), round_families.end(),
                        [](const SpeculativeRoundFamily& round) {
                            return round.shape.split && !round.shape.single_row;
                        })
                ? max_concurrency
                : 1U;
        const auto propose_context = [&] {
            execution::DFlashBatchContext state{execution_core(),
                                                decoder->text_kv,
                                                *dflash,
                                                *io.dflash_decode,
                                                *dflash_host_ingress,
                                                *dflash_host_egress,
                                                state_images->continuation_hidden_store(),
                                                dflash_draft_handoff->tokens(),
                                                dflash_draft_handoff->ready};
            state.host_confidence        = dflash_draft_handoff->confidence();
            state.neural_proposal_drafts = neural_draft_window;
            return state;
        };
        const auto propose_envelope = [&](std::uint32_t frontier) {
            return ops::CausalAttentionExecutionEnvelope{
                1, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                       capacity, static_cast<std::uint64_t>(frontier) + neural_draft_window + 1ULL))};
        };
        if (split_rounds) {
            const auto profiles = dflash_graph_profiles(speculative_backend, capacity, neural_draft_window);
            validate_graph_profiles(profiles, capacity - 1, "dflash proposal");
            prepare_representative(profiles.front().min, 1, neural_draft_window, neural_draft_window);
            device.synchronize();
            {
                auto state = propose_context();
                execution::dflash_decode_batch(state, 1, neural_draft_window,
                                               dflash_envelopes(profiles.front().min, profiles.front().max, execution_schedule.rows_draft_alone(), capacity),
                                               propose_envelope(profiles.front().max), nullptr,
                                               SpeculativePhase::Propose);
            }
            device.synchronize();
            dflash_propose_graphs.profiles.reserve(profiles.size() * split_batches);
            for (std::uint32_t batch = 1; batch <= split_batches; ++batch) {
                for (const auto planned : profiles) {
                    dflash_propose_graphs.profiles.emplace_back();
                    auto& profile                  = dflash_propose_graphs.profiles.back();
                    profile.batch_size             = batch;
                    profile.min_execution_frontier = planned.min;
                    profile.max_execution_frontier = planned.max;
                    profile.topology_class         = planned.topology_class * max_concurrency + batch - 1U;
                    auto state                     = propose_context();
                    execution::capture_dflash_decode_batch(
                        state, static_cast<std::int32_t>(batch), neural_draft_window,
                        dflash_envelopes(planned.min, planned.max, execution_schedule.rows_draft_alone(), capacity), propose_envelope(planned.max),
                        profile.definition, SpeculativePhase::Propose);
                }
            }
            instantiate_graph_family(dflash_propose_graphs, "dflash proposal", device);
        }
        // Every planned round family captures a Forward/Finish pair at its own width for every
        // batch size, on the one frame viewed at that width, and records ReplaySSM transitions
        // through the record view of the same width. Every MTP round proposes the next round's
        // drafts at its neural family's draft length (copy rounds at the configured neural
        // depth); a batch>1 DFlash ngram round also runs the
        // drafter so rows without a copy keep their neural proposal. A tree family serves
        // only the batch sizes that may verify its width, and an adaptive-mtp single-row family
        // only one row. Chain families serve every batch size:
        // a round with a constrained row verifies the chain whatever the tree table selects.
        // With the proposal chain a neural family's one-row rounds propose through the gated chain
        // at the configured depth (the round's limit stops them), its other rounds at its length.
        const bool chain = execution_schedule.mtp_proposal_chain;
        for (SpeculativeRoundFamily& round : round_families) {
            const bool ngram_tree             = round.shape.kind == SpeculativeRoundKind::NgramTree;
            const bool ngram                  = round.shape.kind == SpeculativeRoundKind::Ngram || ngram_tree;
            const bool tree                   = round.shape.kind == SpeculativeRoundKind::Tree;
            const std::uint32_t verify_drafts = round.shape.verify_drafts;
            const std::uint32_t ar_depth = mtp_family_proposal_drafts(round.shape, neural_draft_window, chain);
            const auto serves            = [&](std::uint32_t batch) {
                return round_shape_serves(round.shape, tree_widths, batch);
            };
            bool used = false;
            for (std::uint32_t batch = 1; batch <= max_concurrency; ++batch) {
                used = used || serves(batch);
            }
            if (!used) { continue; }
            // The DFlash drafter proposes at its own width, a neural family (the configured one or
            // adaptive-dflash's batch-only one) at the family's, and a copy family's batched rows
            // without a copy at the batch length where one is set; a split family's representative
            // verifies its own width of the proposal graph's block.
            const bool split                    = round.shape.split;
            const std::uint32_t proposal_drafts =
                mtp || split || round.shape.kind == SpeculativeRoundKind::Neural ? verify_drafts
                : ngram && dflash_batch_drafts != 0                             ? dflash_batch_drafts
                                                                                : neural_draft_window;
            // Free trees of batches past the automatic ones hold the batch length's proposal.
            const auto proposal_of = [&, proposal_drafts, tree](std::uint32_t batch) {
                return tree && tree_widths.free_chain && batch > tree_widths.automatic_max_batch ? dflash_batch_drafts : proposal_drafts;
            };
            const auto forward_phase            = split ? SpeculativePhase::Verify : SpeculativePhase::Forward;
            const auto prepare = [&, verify_drafts, tree, ngram_tree](std::uint32_t frontier, std::uint32_t batch) {
                prepare_representative(frontier, batch, verify_drafts, proposal_of(batch), tree, ngram_tree);
            };
            auto& forward_family = round.forward;
            auto& finish_family  = round.finish;
            const auto forward_profiles =
                mtp     ? mtp_graph_profiles(capacity, verify_drafts, ar_depth,
                                             mtp_chained_round(round.shape, 1U, chain))
                : split ? dflash_verify_graph_profiles(capacity, verify_drafts)
                        : dflash_graph_profiles(speculative_backend, capacity, verify_drafts);
            // DFlash acceptance has no context-dependent nodes or resource envelope.
            const auto finish_profiles =
                mtp ? forward_profiles : std::vector<GraphExecutionProfile>{{0, capacity - 1}};
            validate_graph_profiles(forward_profiles, capacity - 1, "speculative forward");
            validate_graph_profiles(finish_profiles, capacity - 1, "speculative finish");
            const auto mtp_context = [&](std::uint32_t batch) {
                execution::ExecutionCore core = execution_core();
                core.replay_records           = round_replay_records(verify_drafts);
                execution::MtpBatchContext state{core,
                                                 decoder->text_kv,
                                                 *decoder->mtp_cache(),
                                                 *io.mtp_decode,
                                                 *mtp_host_ingress,
                                                 *mtp_host_egress,
                                                 state_images->continuation_hidden_store()};
                state.neural_proposal_drafts = mtp_proposal_drafts(round.shape, neural_draft_window, batch, chain);
                state.proposal_chain         = mtp_chained_round(round.shape, batch, chain);
                state.tree                   = tree;
                state.chain_drafts           = neural_draft_window;
                state.tree_paths             = draft_tree_paths;
                state.tree_proposals         = mtp_tree_rounds;
                state.ngram_tree             = ngram_tree;
                return state;
            };
            const auto dflash_context = [&](std::uint32_t batch) {
                execution::ExecutionCore core = execution_core();
                core.replay_records           = round_replay_records(verify_drafts);
                execution::DFlashBatchContext state{core,
                                                    decoder->text_kv,
                                                    *dflash,
                                                    *io.dflash_decode,
                                                    *dflash_host_ingress,
                                                    *dflash_host_egress,
                                                    state_images->continuation_hidden_store(),
                                                    dflash_draft_handoff->tokens(),
                                                    dflash_draft_handoff->ready};
                state.host_confidence        = dflash_draft_handoff->confidence();
                state.ngram                  = ngram;
                state.drafter_always         = execution_schedule.fixed_speculation;
                state.neural_proposal_drafts = split ? neural_draft_window : proposal_of(batch);
                state.tree                   = tree;
                state.tree_paths             = draft_tree_paths;
                state.tree_free              = tree_widths.free_chain;
                state.ngram_tree             = ngram_tree;
                return state;
            };
            // A split family's Verify reads the block the proposal graph of its batch size and
            // frontier drafted.
            const auto propose_first = [&](std::uint32_t frontier, std::uint32_t batch) {
                if (!split) { return; }
                auto& profile = dflash_propose_graphs.select(batch, frontier);
                dflash_propose_graphs.install(profile).launch(device.stream);
            };
            const auto target_envelope = [&](std::uint32_t frontier) {
                return ops::CausalAttentionExecutionEnvelope{
                    1, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                           capacity, static_cast<std::uint64_t>(frontier) + verify_drafts + 1ULL))};
            };
            const auto mtp_envelopes = [&](std::uint32_t frontier) {
                return mtp_causal_attention_envelopes(frontier, verify_drafts, capacity, ar_depth);
            };
            const auto run = [&](SpeculativePhase phase, std::int32_t batch,
                                 std::uint32_t min_frontier, std::uint32_t max_frontier,
                                 DecodeGraphExecutable* executable) {
                if (mtp) {
                    auto state = mtp_context(static_cast<std::uint32_t>(batch));
                    execution::mtp_decode_batch(state, batch, verify_drafts,
                                                mtp_envelopes(max_frontier), executable, phase);
                } else {
                    auto state = dflash_context(static_cast<std::uint32_t>(batch));
                    execution::dflash_decode_batch(
                        state, batch, verify_drafts,
                        dflash_envelopes(min_frontier, max_frontier,
                                         execution_schedule.rows_draft_alone(), capacity),
                        target_envelope(max_frontier), executable, phase);
                }
            };
            const auto capture = [&](SpeculativePhase phase, DecodeGraphProfile& profile) {
                const auto batch = static_cast<std::int32_t>(profile.batch_size);
                const auto low   = profile.min_execution_frontier;
                const auto high  = profile.max_execution_frontier;
                if (mtp) {
                    auto state = mtp_context(profile.batch_size);
                    execution::capture_mtp_decode_batch(state, batch, verify_drafts,
                                                        mtp_envelopes(high), profile.definition,
                                                        phase);
                } else {
                    auto state = dflash_context(profile.batch_size);
                    execution::capture_dflash_decode_batch(
                        state, batch, verify_drafts,
                        dflash_envelopes(low, high, execution_schedule.rows_draft_alone(),
                                         capacity),
                        target_envelope(high), profile.definition, phase);
                }
            };

            std::uint32_t warm_batch = 1;
            while (!serves(warm_batch)) { ++warm_batch; }
            const auto code_warm = forward_profiles.front();
            prepare(code_warm.min, warm_batch);
            device.synchronize();
            propose_first(code_warm.min, warm_batch);
            run(forward_phase, static_cast<std::int32_t>(warm_batch), code_warm.min, code_warm.max,
                nullptr);
            run(SpeculativePhase::Finish, static_cast<std::int32_t>(warm_batch), code_warm.min,
                code_warm.max, nullptr);
            device.synchronize();

            for (const auto phase : {forward_phase, SpeculativePhase::Finish}) {
                const bool forward           = phase != SpeculativePhase::Finish;
                auto& family                 = forward ? forward_family : finish_family;
                const auto& planned_profiles = forward ? forward_profiles : finish_profiles;
                family.profiles.reserve(planned_profiles.size() * max_concurrency);
                for (std::uint32_t batch = 1; batch <= max_concurrency; ++batch) {
                    if (!serves(batch)) { continue; }
                    for (const auto planned : planned_profiles) {
                        family.profiles.emplace_back();
                        auto& profile                  = family.profiles.back();
                        profile.batch_size             = batch;
                        profile.min_execution_frontier = planned.min;
                        profile.max_execution_frontier = planned.max;
                        profile.topology_class =
                            planned.topology_class * max_concurrency + batch - 1U;
                        capture(phase, profile);
                    }
                }
                const char* label = forward ? (ngram_tree ? "ngram tree forward"
                                               : ngram    ? "ngram forward"
                                               : tree     ? "tree forward"
                                               : split    ? "dflash verify"
                                                          : "speculative forward")
                                            : (ngram_tree ? "ngram tree finish"
                                               : ngram    ? "ngram finish"
                                               : tree     ? "tree finish"
                                                          : "speculative finish");
                instantiate_graph_family(family, label, device);
            }

            // Warm complete transactions: finish consumes persistent outputs of its paired forward.
            for (auto& topology : forward_family.topologies) {
                auto& forward = forward_family.profiles[*topology.installed_profile];
                auto& finish =
                    finish_family.select(forward.batch_size, forward.min_execution_frontier);
                auto& finish_exec = finish_family.install(finish);
                prepare(forward.min_execution_frontier, forward.batch_size);
                device.synchronize();
                propose_first(forward.min_execution_frontier, forward.batch_size);
                topology.executable.launch(device.stream);
                finish_exec.launch(device.stream);
                device.synchronize();
            }
        }
    }

    clear_stable_controls();
    state_images->zero_all(device.stream);
    if (dflash) {
        CUDA_CHECK(cudaMemsetAsync(dflash->prefill_features.data, 0,
                                   dflash->prefill_features.bytes(), device.stream));
        CUDA_CHECK(cudaMemsetAsync(dflash->prefill_positions.data, 0,
                                   dflash->prefill_positions.bytes(), device.stream));
        CUDA_CHECK(cudaMemsetAsync(dflash->pending_features.data, 0,
                                   dflash->pending_features.bytes(), device.stream));
    }
    CUDA_CHECK(cudaMemsetAsync(token_counts.data, 0, token_counts.bytes(), device.stream));
    device.synchronize();
    for (std::uint32_t row = 0; row < max_concurrency; ++row) {
        if (!state_store->release(capture_states[row])) {
            throw std::logic_error("CUDA Graph capture StateImage could not be released");
        }
    }

    const auto release_capture_rows = [](KVAddressSpaceStore& addresses,
                                         std::vector<KVAddressSpaceHandle>& allocations) {
        for (const KVAddressSpaceHandle allocation : allocations) {
            addresses.deactivate(allocation);
            if (!addresses.release(allocation)) {
                throw std::logic_error("CUDA Graph capture KV address space could not be released");
            }
        }
        allocations.clear();
    };
    if (!dflash_capture_allocations.empty()) {
        release_capture_rows(*backend_kv_addresses, dflash_capture_allocations);
    }
    if (!mtp_capture_allocations.empty()) {
        release_capture_rows(*backend_kv_addresses, mtp_capture_allocations);
    }
    release_capture_rows(*text_kv_addresses, text_capture_allocations);
}


} // namespace infernix::models::qwen3_5::detail
