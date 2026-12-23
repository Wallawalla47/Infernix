#pragma once

// A generation as its consumer sees it: deltas, observations, timings and the result. A part of infernix/types.h.

#include "infernix/types/basic.h"
#include "infernix/types/choices.h"
#include "infernix/types/prompt.h"
#include "infernix/types/request.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace infernix {

enum class FinishReason : std::uint8_t {
    None,
    OutputLimit,
    ContextCapacity,
    StopToken,
    StopString,
    Cancelled,
};

struct OutputDelta {
    OutputChannel channel = OutputChannel::Content;
    std::string text;
};

// One step of a tool call as the constrained tool route generates it (calls of free tool output
// arrive whole, in GenerationResult::tool_calls). A call's first delta names its tool; every delta
// carries the next bytes of its arguments JSON, and the call's last one is marked complete. A
// call's deltas concatenate to the arguments_json the result holds for it; a call cut by the output
// limit, the context or a cancellation never completes and stays out of the result.
struct ToolCallDelta {
    std::uint32_t index = 0; // the call's position among the turn's calls
    std::string name;        // the tool's name, on the call's first delta only
    std::string arguments;
    bool complete = false;
};

// Exact prompt accounting selected at admission. Streaming consumers receive this once before any
// OutputDelta, after the prefix choice and materialization reservation are committed and before
// transfer/prefill execution.
struct GenerationStart {
    PromptSummary prompt;
    std::uint32_t reused_prompt_tokens = 0;
};

// Cumulative prompt frontier published only after the corresponding Program work has completed.
// The Engine owns the request-relative clock and accounting; protocol adapters choose names and
// units for the wire representation.
struct PromptProgress {
    std::uint32_t total_prompt_tokens     = 0;
    std::uint32_t reused_prompt_tokens    = 0;
    std::uint32_t processed_prompt_tokens = 0;
    std::uint64_t elapsed_ns              = 0;
};

// Cumulative timing snapshot at one stable output-commit boundary. Generated tokens count model
// and Engine-injected tokens accepted into the sequence, independently of whether the Frontend has
// enough visible bytes to publish an OutputDelta for that boundary.
struct GenerationTimingObservation {
    std::uint32_t generated_tokens      = 0;
    std::uint64_t prompt_elapsed_ns     = 0;
    std::uint64_t generation_elapsed_ns = 0;
};

class OutputSink {
public:
    virtual ~OutputSink()                                   = default;
    virtual void start(GenerationStart start)               = 0;
    virtual void progress(PromptProgress progress)          = 0;
    virtual void timing(GenerationTimingObservation timing) = 0;
    virtual void publish(OutputDelta delta)                 = 0;
    // Published after the content that precedes the call, in generation order.
    virtual void tool_call(ToolCallDelta delta)             = 0;
};

enum class OutputConsumerMode : std::uint8_t {
    Aggregate,
    Streaming,
};

enum class GenerationSchedulingTransition : std::uint8_t {
    PauseStarted,
    Paused,
    RestoreStarted,
    Restored,
    ReplayComplete,
    RecoveryComplete,
    Terminal,
};

// A paused request recovers by Replay from the deepest state the prefix cache holds.
enum class GenerationRecoveryRoute : std::uint8_t { None, Replay };

// Sparse lifecycle observations captured by the Engine worker and delivered by wait() on the
// consumer thread. Counter deltas between boundaries, less the request's own deltas, measure
// other requests' completed work during recovery. Decode includes forced control tokens.
struct GenerationSchedulingObservation {
    GenerationSchedulingTransition transition = GenerationSchedulingTransition::PauseStarted;
    GenerationRecoveryRoute route             = GenerationRecoveryRoute::None;
    std::uint64_t engine_request_id           = 0;
    std::uint64_t steady_ns                   = 0;
    std::uint64_t elapsed_ns                  = 0;
    std::uint64_t preemption_index            = 0;
    std::uint64_t global_prefill_tokens       = 0;
    std::uint64_t global_decode_tokens        = 0;
    std::uint64_t global_replayed_tokens      = 0;
    std::uint64_t request_prefill_tokens      = 0;
    std::uint64_t request_decode_tokens       = 0;
    std::uint64_t request_replayed_tokens     = 0;
};

using GenerationSchedulingObserver = std::function<void(const GenerationSchedulingObservation&)>;

// Emitted once on the first accepted model/control token, delivered by wait() in either consumer
// mode. Submission elapsed includes queueing and binding; preparation is reported separately.
struct GenerationFirstTokenObservation {
    double prepare_seconds              = 0.0;
    double elapsed_since_submit_seconds = 0.0;
    double queue_wait_seconds           = 0.0;
};

using GenerationFirstTokenObserver = std::function<void(const GenerationFirstTokenObservation&)>;

// A request's latest position, for a live view of the requests in flight (a server's metrics). The
// Engine worker publishes it at admission, after each completed prefill unit and at each committed
// output, and keeps only the newest: wait() delivers it on the consumer thread, in either consumer
// mode, at its next wakeup (within about 10 ms), so a consumer sees the latest state rather than
// every step. Nothing is published before admission. processed_prompt_tokens counts the reused
// prefix, as PromptProgress does; generated_tokens counts accepted tokens, as
// GenerationTimingObservation does.
struct GenerationProgressObservation {
    // The Engine's request id (GenerationResult::engine_request_id, RequestMonitorEntry's).
    std::uint64_t engine_request_id       = 0;
    std::uint32_t prompt_tokens           = 0;
    std::uint32_t reused_prompt_tokens    = 0;
    std::uint32_t processed_prompt_tokens = 0;
    std::uint32_t generated_tokens        = 0;
};

using GenerationProgressObserver = std::function<void(const GenerationProgressObservation&)>;

// Observation affects only request publication. It never changes model execution, output
// semantics, scheduling, or cache selection. Live output timings and prompt progress require a
// Streaming consumer; phase timings and the scheduling, first-token and progress observers also
// support Aggregate consumers.
struct GenerationObservationOptions {
    bool phase_timings   = false;
    bool live_timings    = false;
    bool prompt_progress = false;
    // Optional for either consumer mode. No scheduling events are retained when unset.
    GenerationSchedulingObserver scheduling;
    GenerationFirstTokenObserver first_token;
    // Optional for either consumer mode; nothing is published when unset.
    GenerationProgressObserver progress;
};

// Request-stage wall timings retained for end-to-end latency/rate reporting. Prefill/decode are
// Program execution elapsed time and include Device completion waits: prefill is the prompt's calls
// and the commit of its first token, decode each later round's decode and commit calls (the Engine's
// work between them is not counted); total also includes queueing and other request lifetime. They
// are not Host-work phases. GenerationEngineTiming below is the direct, mutually-exclusive Host
// observation contract.
struct GenerationTimings {
    double prepare_seconds     = 0.0;
    double first_token_seconds = 0.0;
    double vision_seconds      = 0.0;
    double prefill_seconds     = 0.0;
    double decode_seconds      = 0.0;
    // decode_seconds with each compact-batch unit's elapsed time divided among the requests it
    // served. Unlike decode_seconds, summing it over concurrent requests counts each unit once, so
    // summed decode tokens over summed shares is aggregate decode throughput.
    double decode_share_seconds = 0.0;
    // Prompt wall time begins at the successful initial binding attempt and ends at the first
    // accepted output token. Generation spans the first through last accepted output token and
    // therefore has N-1 token intervals.
    double prompt_wall_seconds     = 0.0;
    double generation_wall_seconds = 0.0;
    // The longest wall time between two successive output commits (a speculative round commits several tokens at
    // once): the longest pause the consumer saw after its first token, a preemption's included. Observed with
    // phase timings, as generation_wall_seconds is; unset for fewer than two commits.
    std::optional<double> max_output_gap_seconds;
    double total_seconds           = 0.0;
    // Vision offload: duration and traffic of the encode window that streamed the vision tower
    // from system RAM through borrowed device memory.
    double vision_offload_window_seconds       = 0.0;
    double vision_offload_evict_seconds        = 0.0;
    double vision_offload_restore_seconds      = 0.0;
    std::uint64_t vision_offload_evicted_bytes = 0;
    std::uint64_t vision_offload_staged_bytes  = 0;
};

// Wall elapsed time directly observed in Engine-owned regions. "Exposed" values are latency
// exposure: every active request delayed by one compact-batch unit observes that unit's full
// elapsed time, so values from concurrent requests must not be summed. Device wait is reported
// separately from Host-active work.
struct GenerationEngineTiming {
    double queue_wait_seconds                    = 0.0;
    double engine_boundary_exposed_seconds       = 0.0;
    double program_submit_exposed_seconds        = 0.0;
    double program_post_exposed_seconds          = 0.0;
    double engine_commit_output_exposed_seconds  = 0.0;
    double engine_maintenance_exposed_seconds    = 0.0;
    double device_wait_exposed_seconds           = 0.0;
    double constraint_draft_wait_exposed_seconds = 0.0;
    double decode_host_exposed_seconds           = 0.0;
    double decode_device_wait_exposed_seconds    = 0.0;
    std::uint64_t prefill_units                  = 0;
    std::uint64_t decode_rounds                  = 0;
    std::uint64_t control_units                  = 0;
};

// Request-owned scheduling observations. Restore counters count completed restorations: a
// snapshot restore resumed from a prefix-cache snapshot at the paused frontier itself, a replay
// restore recomputed past the deepest cached state. A request paused before its first prefill
// chunk restores nothing and counts as neither. replayed_tokens counts tokens actually
// recomputed, including previously generated output; these tokens are separate from initial
// prompt prefill and delivered output. paused_ns covers pause preparation, waiting and binding
// restoration, excluding replay computation.
struct GenerationSchedulingStats {
    std::uint64_t preemptions       = 0;
    std::uint64_t snapshot_restores = 0;
    std::uint64_t replay_restores   = 0;
    std::uint64_t replayed_tokens   = 0;
    std::uint64_t paused_ns         = 0;
};

// Request-owned execution work. GPU stream intervals overlap Host submission and completion
// waits; they are evidence about Device work, not an additional wall-time component.
struct GenerationWorkTiming {
    double submit_seconds = 0.0;
    double wait_seconds   = 0.0;
    double post_seconds   = 0.0;
    double gpu_seconds    = 0.0;
};

// Frozen immediately before the first nonempty public output delta is published. This boundary
// differs from the first accepted model token and from the client's first HTTP output. Elapsed
// starts at Engine submission, excluding Frontend preparation. Initial queue, initial binding,
// paused time and the remaining resident interval partition this Engine wall time.
struct GenerationFirstOutputTiming {
    double elapsed_seconds         = 0.0;
    // From the binding's start, at the end of an Engine cycle, to its completion at the next cycle's start: it
    // includes the round the other lanes run in between (about 0.1 s at 100K-token contexts beside it), not only
    // the binding's own work.
    double initial_binding_seconds = 0.0;
    GenerationEngineTiming engine;
    GenerationWorkTiming prefill;
    GenerationWorkTiming replay;
    GenerationSchedulingStats scheduling;
    std::uint32_t computed_prefill_tokens = 0;
};

struct SpeculativeStats {
    SpeculativeBackend backend    = SpeculativeBackend::None;
    bool enabled                  = false;
    std::uint32_t draft_window    = 0;
    std::uint64_t rounds          = 0;
    std::uint64_t drafted_tokens  = 0;
    std::uint64_t accepted_tokens = 0;
    std::uint64_t fallback_steps  = 0;
    std::vector<std::uint64_t> accepted_per_position;
    // Qwen3.5-family MTP, DFlash and DFlash2: entry k-1 counts the all-neural rounds (fallback
    // steps excluded) that verified k drafts. Every one verifies the configured window (fewer near
    // the output limit) unless adaptive-mtp or adaptive-dflash chooses it per round. Empty for other
    // models.
    std::vector<std::uint64_t> rounds_by_draft_length;
    std::uint64_t ngram_rounds                  = 0;
    std::uint64_t ngram_drafted_tokens          = 0;
    std::uint64_t ngram_accepted_tokens         = 0;
    std::uint64_t ngram_archive_rounds          = 0;
    std::uint64_t ngram_archive_drafted_tokens  = 0;
    std::uint64_t ngram_archive_accepted_tokens = 0;
    // Tree-verified rounds, those whose accepted path left the main chain, and the drafts those
    // paths accepted after leaving it (what the main chain alone would not have accepted).
    std::uint64_t tree_rounds               = 0;
    std::uint64_t tree_side_rounds          = 0;
    std::uint64_t tree_side_accepted_tokens = 0;
    // N-gram trees (--ngram-tree-nodes): the rounds in which a copy row verified its sources' tree (part
    // of ngram_rounds), those whose accepted path left the main chain (the best source's copy) for another
    // source, and the drafts those paths accepted after leaving it.
    std::uint64_t ngram_tree_rounds               = 0;
    std::uint64_t ngram_tree_side_rounds          = 0;
    std::uint64_t ngram_tree_side_accepted_tokens = 0;
    // Every verified round in order (fallback steps excluded): the drafts it verified, how many it
    // accepted and whether they were n-gram (copy) drafts. Qwen3.5-family MTP and DFlash rounds and
    // Qwen3.8-Flash-Next rounds; empty for other models.
    struct RoundStep {
        std::uint16_t drafted  = 0;
        std::uint16_t accepted = 0;
        bool ngram             = false;
    };
    std::vector<RoundStep> round_steps;
};

struct ThinkingBudgetStats {
    std::optional<std::uint32_t> configured_budget;
    // Model-origin tokens accepted while capped thinking remained open.
    std::uint32_t model_thinking_tokens = 0;
    // Complete tokenizer-derived target-control suffix committed by Engine.
    std::uint32_t injected_tokens = 0;
    bool applied                  = false;
    // The reasoning-loop guard fired: after this many model-origin thinking tokens, at this
    // repeated-passage coverage (ThinkingControlOptions::loop decided the action). loop_run_on_chars is
    // the hyphen-joined run-on that fired it, in characters, or 0 when repeated passages or a periodic
    // tail did.
    bool loop_detected               = false;
    std::uint32_t loop_thinking_tokens = 0;
    float loop_coverage              = 0.0F;
    std::uint32_t loop_run_on_chars  = 0;
};

enum class ConstraintCacheAccess : std::uint8_t { Hit, Built, Waited };
enum class ConstraintOutputBranch : std::uint8_t { Undecided, Content, Tools };

// State describes the committed output language, including an assistant continuation prefix.
// Work includes speculative lookahead that was subsequently rolled back. Times are subintervals
// of existing request timings, not extra latency to add to them.
struct ConstraintObservation {
    ConstraintOutputBranch branch   = ConstraintOutputBranch::Undecided;
    bool complete                   = false;
    bool terminated                 = false;
    // The request's grammars (a Qwen tool request's: its values grammar and its JSON answer's, Hit with neither):
    // Built when one was built, else Waited when one waited for another request's compile.
    ConstraintCacheAccess cache     = ConstraintCacheAccess::Hit;
    bool timings_collected          = false;
    double prepare_seconds          = 0.0;
    // A new grammar's token-mask compile when it ran beside the prefill (not part of prepare; with a
    // values grammar, the longer of the two), and how long the request's first mask waited for them.
    double compile_seconds          = 0.0;
    double wait_seconds             = 0.0;
    double mask_seconds             = 0.0;
    double matcher_seconds          = 0.0;
    std::uint64_t mask_positions    = 0;
    std::uint64_t mask_upload_bytes = 0;
};

// A root start, or a prefix-cache snapshot: a previous generation's endpoint, or a prefill tap.
enum class PrefixReusePath : std::uint8_t {
    Root,
    HybridEndpoint,
    HybridSnapshot,
};

enum class AdmissionFallbackReason : std::uint8_t {
    None,
    SourceInvalid,
    CapacityLimit,
    IsolatedCapacity,
};

struct GenerationAdmissionStats {
    std::uint32_t preferred_reused_tokens = 0;
    // Subset of initial queue wait, not additional TTFT: the time from the request's first source quote to its
    // binding. A request is quoted only once a lane is free for it, so waiting for a lane is not in it.
    double source_wait_seconds              = 0.0;
    AdmissionFallbackReason fallback_reason = AdmissionFallbackReason::None;
};

struct NgramArchiveStats {
    bool enabled              = false;
    bool bound                = false;
    bool published            = false;
    std::uint64_t generation  = 0;
    std::size_t sources       = 0;
    std::size_t session_bytes = 0;
    std::size_t total_bytes   = 0;
    // Effective seed after request-domain separation; archive state is also needed for replay.
    std::optional<std::uint64_t> sampling_seed;
};

// The next-token distribution after the whole prompt, read before the first output token.
struct PromptReadout {
    // log p(readout_tokens[i] | prompt) over the model's public tokens, in request order.
    std::vector<float> logprobs;
    // The unrestricted most probable next token and its log-probability.
    TokenId top_token = 0;
    float top_logprob = 0.0F;
};

// Offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B): the routed-expert lookups, and those its VRAM expert
// cache served, during one request's interval (the engine's counters read at the request's start and end). With one
// lane in use that is the request's own; with several lanes each request's interval includes the others' lookups.
// A diagnostic: it drives no scheduling.
struct ExpertCacheStats {
    std::uint64_t routed = 0;
    std::uint64_t hits   = 0;
    // Of those, the lookups of decode and verification rounds.
    std::uint64_t decode_routed = 0;
    std::uint64_t decode_hits   = 0;
};

// An offloaded-expert model (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B): the VRAM expert cache's
// cumulative counters since startup and its current size (RuntimeStats::expert_cache, exported by
// /metrics). Absent for models without one.
struct ExpertCacheTotals {
    std::uint32_t frames     = 0; // frames backed now, one routed expert each
    std::uint64_t routed     = 0; // routed (layer, expert) uses
    std::uint64_t hits       = 0; // of those, served from a frame
    std::uint64_t promotions = 0; // experts copied into frames by the cache policy
    std::uint64_t landed     = 0; // staged misses adopted into frames
    std::uint64_t duplicate_landings = 0; // live staged copies already loading or resident in another frame
    std::uint64_t cpu_served = 0; // misses computed by the CPU expert team
};

// --dynamic-ablation on (docs/ablate.md): a request's refusal-gate decision. The gate scores each of the prompt's user
// turns at its end on the stock model (an agent's tool turns follow the user turn they serve); `score` is the highest,
// and the request ran with the sidecar's cut when it reached the threshold of the request's form, one turn that does
// keeping the conversation cut. It prefilled `cut_prefill_tokens` prompt positions again with the cut (the prompt past
// the cut state the prefix cache held, each position once: a resume's rebuild within that pass is not counted again),
// after `stock_prefill_tokens` positions of a stock pass past its reused prefix, up to the turn that cut it (none when
// the conversation's earlier turn cut it at admission, so its one pass is the cut's). The request's
// computed_prefill_tokens counts the prompt once, as the cut pass completed it; the server's prefill counters count both
// passes. A probe that read a non-finite hidden state adds nothing (and warns); a request whose every turn did reports a
// NaN score and runs stock.
struct AblationGateDecision {
    double score                       = 0.0; // the highest score of the prompt's user turns (NaN: none finite)
    double threshold                   = 0.0;
    bool cut                           = false;
    std::uint32_t cut_prefill_tokens   = 0;
    std::uint32_t stock_prefill_tokens = 0; // 0 for a stock request
    // The first user turn whose score reached the threshold (by its index among the prompt's user messages, 0 the
    // first): none for a stock request, and for a cut one whose earlier turns the decision table no longer holds.
    std::optional<std::uint32_t> turn;
};

struct GenerationResult {
    // Unique within this Engine instance; diagnostic correlation only.
    std::uint64_t engine_request_id = 0;
    PromptSummary prompt;
    std::vector<TokenId> generated_token_ids;
    std::string content;
    std::string reasoning;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics tool_call_parse;
    std::uint32_t reasoning_tokens = 0;
    FinishReason finish_reason     = FinishReason::None;
    std::optional<std::string> matched_stop_string;
    std::uint32_t reused_prompt_tokens = 0;
    // Completed initial prefill, excluding cached tokens and separately counted replay work.
    std::uint32_t computed_prefill_tokens = 0;
    PrefixReusePath prefix_reuse_path     = PrefixReusePath::Root;
    // With the prefix cache: the longest prompt prefix it held as full blocks at admission, whether a
    // snapshot made it reusable or not. Above reused_prompt_tokens, the blocks were there but no state
    // to resume from them was (an evicted or unsaved snapshot), so the rest was prefilled again.
    std::uint32_t cached_block_tokens = 0;
    GenerationTimings timings;
    GenerationEngineTiming engine_timing;
    GenerationSchedulingStats scheduling;
    GenerationAdmissionStats admission;
    std::optional<GenerationFirstOutputTiming> first_output_timing;
    SpeculativeStats speculative;
    NgramArchiveStats ngram_archive;
    ThinkingBudgetStats thinking;
    // Present for models that cache routed experts in VRAM (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B)
    // and requests that finished normally.
    std::optional<ExpertCacheStats> expert_cache;
    // With the prefix cache, for a request that finished normally: the prompt tokens past its reused
    // prefix whose state its snapshots made reusable for a later request (Anthropic's
    // cache_creation_input_tokens). Absent without the cache or for a prompt that does not publish.
    std::optional<std::uint32_t> cache_created_prompt_tokens;
    // Present exactly when the request named readout tokens and its prompt completed.
    std::optional<PromptReadout> readout;
    // One entry per generated token of a constrained request, in output order.
    std::vector<ConstrainedDraw> constrained_draws;
    std::optional<ConstraintObservation> constraint;
    // --dynamic-ablation on: the request's gate decision; absent without the option, for a prompt the gate does not
    // read (raw tokens) and for a request that ended before its probe.
    std::optional<AblationGateDecision> ablation_gate;
};

} // namespace infernix
