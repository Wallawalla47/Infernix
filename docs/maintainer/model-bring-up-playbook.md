# Model bring-up playbook

How to add the next model, or the next member of a supported family, to Infernix with full functionality and
optimised kernels in the fewest working days. Start with §0. Phase numbers identify deliverables. Independent
work can start as soon as its inputs exist. The following references govern the work:

- [engine architecture](engine-architecture.md): ownership
- [op development](op-development.md): Op qualification and performance evidence
- [model quality §6](model-quality.md#6-numerical-acceptance-policy-and-fast-paths): fast paths
- the model's own design document: model facts, decisions and status

The historical record below was written 2026-12-10 from the Qwen4-35B-A3B bring-up (2026-12-04 to 2026-12-10). It also draws on the Inkling 2 and
Qwen3.8-Flash-Next records:

- [Inkling 2 design §3.2](inkling2_mini-design.md#32-lessons-from-infernixs-record-applied-here), lessons L1-L27
- [Flash-Next design §19.3](qwen3_8-flash-next-design.md), the measured results

---

## 0. Start here

### Choose the work from the diff

Read the checkpoint and compare it with a supported model (§2). Choose per component, since a derivative
can reuse the decoder and still need a new frontend or drafter. All three cases owe the same applicable
features and release checks.

| What changed | Shortest route to evidence |
|---|---|
| Training weights, packaging or recipe, same kernel configuration | Exercise the existing converter and Engine first. Verify binding, stored formats, activation permissions, tokenizer, template, sampling defaults and components. Cite the existing census and qualifications that apply. Run the artifact's own real and release checks. No checkpoint-specific execution registration. |
| New shapes, packing, residency or route in a known family | Diff the census against that family. Probe and tune the affected rows, including tails and dispatch boundaries. Recheck planning, graphs, cache state and callers that depend on them. |
| New mathematics or state | Specify the equations, independent oracle, casts and state transitions before implementing the affected Ops. For a new family, check the Program contract and shared startup steps (§4.2) early. Reuse the existing Engine and serving contracts. |

A shared name or parameter count proves no equivalence. Check the selected kernels, operand formats, shapes,
options and costs under [model quality §6.1](model-quality.md#61-the-reproducible-route-and-the-fast-paths).
If any differ, reopen the affected rows. Keep valid evidence for the rest, including negative results.

### First GPU window

Aim for one real artifact through conversion, planning, load, prefill, decode and teacher-forced scoring in
the first available GPU window. For a supported configuration, try this before writing code. Check token
IDs and the first scored positions against an independent reference. Trace the first mismatch back to
the earliest divergent boundary. Run a second request with a warm prefix and a short concurrent peer
to expose ownership and state errors early.

For a new architecture, run the longest correct prefix of that path available. Exercise the first new
block at its actual shape against its oracle while the remaining blocks are being built. Record the
first missing dependency and attack it next. Keep partial work on the development branch. An existing
generic implementation can unblock an experiment if its use is visible in the census. It cannot close
a tuned row, supply a release timing or silently reach the shipped default.

### Keep the next build moving

Review competing designs at the next integration build. Give each a rejection criterion, the smallest
real workload that can decide it and the next test if inconclusive. Drop a design on a decisive failure.
For example, change a tile that exceeds the shared memory limit before spending a whole-model window
on it. A close untuned timing is inconclusive (§3.3).

Order GPU time by the decision it unlocks. Reproduce the first wrong score or missing route, run short
discriminating comparisons, then batch stable qualification runs. Schedule long reference jobs in
available windows from the start. Keep comparable arms on the same fixtures and build options.

### Plan by dependency

1. **From the checkpoint headers** start the parity table (§2.4), provisional census, converter checks,
   reference fixtures and performance targets. Identify missing inputs and tests while the first run starts.
2. **From confirmed interfaces and shapes** work on binding, frontend, launcher, test fixtures, Ops and
   Program planning together. Size for the agreed envelope. Race plausible precision choices in isolated
   builds against the same fixtures. Use provisional settings for experiments and record what can change.
3. **As each route is runnable** exercise it through the public Engine (§6). Bring up prefill,
   decode and scoring together, then each applicable feature as its dependencies land. Begin qualification
   on stable configurations. Keep experimental paths out of automatic selection.
4. **Before declaring parity** join the completed routes, check their interactions, qualify the combined
   defaults and verify the final profiles (§7). Revisit only evidence invalidated by changes. Finish §8.

For example, a derivative with identical kernels and a different chat template can go straight to token-ID
goldens and real artifact checks while reusing the kernel evidence. A new hidden width reopens projection
and norm coverage even if the template is identical.

---

## 1. Why this playbook exists: the Qwen4-35B record

### 1.1 What happened

The 35B was well planned. Its [design](qwen4_35b_a3b-design.md) had:

- a requirements table (R1-R15) and the decisions D1-D15
- a fixed battery with predictions
- the lessons L1-L27 applied
- a parity table (§16)
- milestones whose gates required optimised kernels (R7)

The design work started at about 03:00 on 2026-12-04; the downloads started at 03:13. The first resident commit,
`1106e5970` (2026-12-04 15:33, 184 files, +11,306 / −975 lines), ran the model end to end about twelve and a half hours
later. The release carrying the 35B was tagged `windows-2026.12.07` on 2026-12-08 at 02:39 UTC. Follow-ups ran to 2026-12-10, among them
`mtp-rows`, rows rounds of five and six, trees and LoRA.

Over those days there were about 130 non-merge commits whose subjects name Qwen4 or the 35B. Some of them are
Flash-Next work in the shared `qwen4` family.

**Prefill (Dense8, INT8 KV).** The first measured state (2026-12-04 20:41) was pp4096 12,754 tok/s. By 2026-12-05
evening, after many rounds:

- the 16-bit default: pp4096 21,840 tok/s
- `--expert-a4-activations`: about 30,700 tok/s

The three-term `a4r3` default (2026-12-06) added +7.4 % at ~8K prompts over the fastest 16-bit route. The
README's comparison (2026-12-07, cold 8K prompt) has prefill at 24.8K tok/s on the default route and 35.3K with
`--expert-a4-activations`, against NInfer's 42.3K.

**Decode.** C1 sampled with DFlash2 auto was 430 tok/s in the first measured state.

### 1.2 Where the time went

Of the perf and fix commits, these four kinds of work account for most of them.

| Bin | What | Examples (commit, date) | Avoidable by a plan? |
|---|---|---|---|
| **A. Gaps in the first implementation** | Shapes with no tuned route. Offload plumbing left on the resident path. Fusions the design named but did not build first. Lessons already on record and not applied. Memory-plan inputs set after the plan | `8ee4a38fd` (12-04 22:52): the QSA parent [9856,2048] ran a generic BF16 GEMM at 26 TFLOP/s (70 of 310 ms of pp4096), the resident path still ran the offload stage kernel, and there were no BF16 shapes at K 2,048. `9a054c32c`: a device sync between prompt chunks. `d25dba3a9` (12-06): combine folded into the next norm (design D5). `fd8532d9f` (12-05): encode A4(x) once a column (lesson L10). `1a6fd419d`: `fast_paths` set after `plan_device`. `feb67a042`: the CPU split never copied `shape`. `c228da7fa`: 1M native context shown as 262K. `2f20eed9a`: PDL pre-wait audit after the fact | **Yes.** Census (§4) and gates (§6, §7) |
| **B. Decision churn** | The prompt-expert arithmetic was decided four times. Each time, routes, registrations and docs were rebuilt | design D3 predicted two-term FP4. `f84c4ccd9` (12-04): two-term as the default. `df2377ea5` (12-05): Dense8 A16. `77f8e925e`: A4 prompt-only, with that day's A4 rows removed. `92577faea` / `46da2050a` (12-06): three-term `a4r3`. `a4r3` failed chunk-width invariance, which was found at 07:47 on 12-06 and left out of that morning's report | **Mostly.** The owner needed op-level speed and error numbers to decide, and those came one route at a time. One probe matrix (§3.3) gives them at once |
| **C. Width envelope grown in steps** | Drafted rounds were widened four times, and each step went back over the narrow kernels and staging | `d592f0fab`: rows of 2-4. `93934e15b`: offloaded rows. `e10c08ff2`: 16-column rounds, then the staging fix `e944517f6`. `963e759a8`: `mtp-rows`. `91151d175`: rows of 5-6. `3aff2b72a`: trees | **Yes.** Fix the envelope in Phase 2 (§3.4) |
| **D. Reference studied late** | NInfer's per-kernel profile came on 12-05 06:20, about 15 hours after the first commit (27 after the design started). HC prefill was then written three times, and the prefill gap analysis only came on 12-07 | HC prefill `88fa542f5`, then the NInfer-structure route `fc88b7237` and merge `e554db22c` (12-05). Exact prefill levers `d77afeccb` (12-07) | **Partly.** NInfer published its 35B port during 12-04, after the design was written. A scheduled re-survey (§2.3) catches that |

**E. An incomplete design scope.** The owner asked for a *feature-complete* implementation. The design's parity table
was built from Qwen3.8-27B's feature inventory alone and left out features Infernix already had on its other models:

- the official FP8 checkpoint on offloaded experts (Flash-Next's expert cache, CPU miss service and SSD tier)
- loop adapters
- tree verification, n-gram copies and rows rounds past four requests
- `--lora`, which the design deferred ("later", O6) instead of scheduling

Each was added as its own round afterwards (`f07ff163c`, `7faa18ab7`, `3aff2b72a`, `a3708d8af`), and each went back
over kernels, the memory plan and the launcher. That cost was avoidable: the omission was the design's failing, not
new scope. The release's engine comparison and README tables were likewise owed by the requirement "fastest in the
world", and needed a harness planned from the start. §10 records what the 35B ran. §2.4 checks the next design against all families.

Not avoidable:

- **External changes:**
  - Qwen's 2026-12-07 MTP heads, which `tools/convert --refresh` now splices
  - the architecture name becoming final, which led to the `qwen4_exp` → `qwen4` rename `817f4395b`. That rename broke
    persisted strings (`c4724b28e`), which *was* avoidable.
- **Legitimate experiments:** the dual-int8 rework, W4A4 on block-scaled FP4, MC1 against MA1, and the 2:4 sparse
  third term. Rejected experiments are the normal cost of finding a best route. They are wasted only when repeated:
  the IMAD exponent add was rejected on 12-05 (T1) and again on 12-06 (EX1), because the first rejection lived only
  in `.local`.

**Tally (one reviewer's judgement, per commit in [appendix B](#appendix-b-the-35b-perf-and-fix-commits-by-cause)).**
There are 68 perf and fix commits from 2026-12-04 to 2026-12-10 that touch the 35B. They fall into these groups:

| Group | Commits | Of which |
|---|---:|---|
| A | 33 | 5 improved the PDL and stack checkers themselves |
| B | 6 | the feat commits that switched defaults are counted apart |
| C | 6 | |
| D | 4 | |
| Experiments | 8 | |
| E. Features ported in later rounds, and their fixes | 11 | dynamic ablation, loop adapters, LoRA |

A, B and C together are 45 of 68, about two thirds; with E, 56 of 68. B was largely owner decisions made on
measurements as they arrived.

**Moved work is not removed work.** Most of A still had to be built: the BF16 shapes, the fusions, the plan inputs. A
plan only moves it earlier. What a plan removes is:

- the find-diagnose-revalidate cost around each A item: profiles, separate commits, re-runs of real tests and timed
  windows
- the true rework in B, C and D: routes rebuilt, rows registered then removed, kernels re-widened, HC prefill written
  three times

**Estimate, not a measurement.** The playbook mainly saves *work*: routes rebuilt, defaults re-registered, validation
windows and fix rounds. Elapsed time falls less. §9.5 puts the critical path for the full feature set at about
3.25-4.5 days. That set includes trees, `mtp-rows` and the adapters, which landed after the release. The 35B took ~4
days to release plus ~2 days of follow-ups, about 6 in all. "Half the work" is plausible; "half
the elapsed time" is not shown.

Three things argue against the estimate:

- The owner's precision choices needed measurements, and some of them existed only after kernels were built and tuned.
- NInfer's 35B appeared mid-design.
- GPU time was shared with peer sessions, so timed windows queued.

The features of bin E still take their own build time when planned. Planning them removes the extra rounds: kernels
re-widened, memory plans re-checked, launcher and docs edited again.

### 1.3 What was missing

The owner asked for a feature-complete, optimised implementation. The 35B design said "optimised from the first
implementation", but the scope was incomplete and four mechanisms that would enforce it were missing:

1. **No exhaustive census.** The kernels were templated on geometry, but nobody listed every (Op, shape, width band,
   route, artifact) that the model would call. Tuned tables, registrations and literals keyed on Flash-Next widths
   fell through to generic paths, and only profiles found them.
2. **No per-op targets before coding.** Byte floors existed (§8 of the design). No per-kernel measurement of the
   fastest other engine was taken at the model's shapes, so "optimised" had no number to meet.
0. **The scope was not the whole engine.** The parity table came from one other model's inventory, not from everything
   Infernix supports, and some rows were marked "later" without the owner asking for less (bin E).
3. **Precision and envelope were left open.** Both were left to "decide by measurement" after integration, so every
   decision reopened integrated code.
4. **No integration gate on a whole-model profile.** Integration shipped once tests passed. The first whole-model
   profile then turned up bin-A items for two more days.

This playbook adds the cross-family check (§2.4 and §10) and those four mechanisms, plus durable records (§9.3) so that
rejected ideas are not tried again.

### 1.4 The same pattern in earlier bring-ups

All three recent families were brought up functional-first and then tuned over a long tail.

**Inkling 2.** Its first builds, measured 2026-11-21 against NInfer-all on the same corpus
([Inkling 2 design §3.4](inkling2_mini-design.md#34-ideas-from-ninfer-all-reviewed-2026-11-21)), were:

- prefill 2,048: 752.8 against 8,542.8 tok/s, 11.3× behind, because prefill still ran the decode kernels
- decode: 10.5 % behind, which missed its own 185 tok/s target

About 260 commits mention Inkling from 2026-11-20 to 2026-12-09 (a subject-and-body match, not a count of Inkling-only
work). The 16-bit decode, `a4r3` and fused-epilogue rounds were still landing on 12-08 and 12-09.

**Qwen3.8-Flash-Next.** About 700 commits match Flash-Next or `qwen4_exp` from 2026-10-03 to 2026-12-10, by the same
kind of match. Its design's §19.3 is a long record of measured speed rounds after the first end-to-end run. The
lessons L1-L27 came out of it.

**The lossless route.** It needed four optimisation rounds after its first version (2026-10-21):

- 16-way bank conflicts
- per-CTA re-encoding
- local-memory accumulators
- one CTA per SM

That led to the owner's standing rule to build the optimised version first.

**What the 35B changed.** It absorbed the lessons as *design text*, and its first commit came quickly. The pattern
still recurred, because nothing *checked* the first implementation against per-op numbers before the speed rounds
began (§1.3).

### 1.5 Process lessons from the Inkling 2 bring-up

The Inkling 2 timeline:

- design pushed 2026-11-20
- implementation 11-21 to 11-24, published 11-24
- then the follow-up rounds below

Its *kernel* lessons are L1-L27. The *process* lessons below are the ones that cost rounds, and each is built into a
phase of this playbook.

| # | What happened on Inkling 2 (dated, from commits and session records) | Built in at |
|---|---|---|
| I1 | **The prefill route came after decode.** Prefill first ran the decode kernels, 16 columns a call, at 752.8 against NInfer-all's 8,542.8 tok/s (11-21). It was then rebuilt in slices: 128-column calls `3ab94d121`, any width `639f162ff`, tensor-core prompt projections, the wide experts. The prefill rounds were still running on 12-01/02 (`67ad7dba3`, -6 to -25 % at the same bits). | §4.1: the prompt route's rows are census rows from the start. §5: prompt Ops meet their targets in Phase 4, beside decode |
| I2 | **Prompt-route bits differ from decode-route bits.** This was found while building pause and resume. Exact replay then had to use the prompt route below the prompt's end and the decode route past it, with a separate cache key for decode-computed blocks. | §3.3: the invariance column of the probe decides prompt and decode equivalence before integration. §6: preemption and replay are real tests of Phase 5 |
| I3 | **Each lane reserved its whole context.** A 4 × 240K + vision launch ran out of memory, and the shared KV pool with pause and exact replay was built after publication (`8dfb51c69`, 11-25) "like the Qwen 27B". | §4.2: reuse the engine's standard capacity, pool and preemption contracts. They are parity rows, not later work |
| I4 | **A KV form shipped untimed and without a census.** The bf16p sliding windows (`c0e69d556`) were later measured at -3.5 to -3.7 % decode, then partly recovered by a lean instance and an encoder search. | §5 item 2: every format and instance ships with its timing |
| I5 | **Adapters came after publication.** `--lora` / `--ablate` landed the same day as publication (`8ee3149fa`), so the published card said "unsupported". Changing published files needs the owner's word. | §3.3: adapter scope in the register. §8: the cards are written after the feature set is final |
| I6 | **Launcher defaults trailed the engine.** `--lm-head-draft` became the launcher default a day later (`6488258de`). | §6 item 4: the launcher matches the engine's recommended configuration in Phase 5 |
| I7 | **Concurrency features came in a later batch.** Prompts admitted together sharing one prompt call (`c3cdaceb9`, 11-26: TTFT mean -16 to -27 % at four at once) and batched DSpark rows arrived that way. | §3.4: prefill groups and rows rounds belong to the envelope |
| I8 | **The precision class reopened two weeks later.** Basalt and NInfer decode the experts at 16-bit activations. Inkling's 16-bit decode campaign ran 12-08/09, after publication, as the 35B's did. | §3.2: the reference profile records *the arithmetic* the references run, not only their times. §3.3: decide per route class against that |
| I9 | **Narrow kernels carried wide-only code.** The fused attention in the shared instance cost the other calls +0.18 %. | §5 item 3: route-only code in its own instance |
| I10 | **A change judged on the call total hid a stage regression.** `9cc2d8afe` made 2,048-column prompts' message gates +0.31 ms inside an "in spread" total. It was fixed in `451bbe0f7`. | §6 item 6 and §9.2: read the touched stage's profile row as well as the total |
| I11 | **Shared-memory ceilings were found by trying.** A 4-stage ring needed 103,568 B against the 101,376 B opt-in ceiling. | §5 item 3: state each tile plan's shared bytes against the ceiling before writing it |
| I12 | **Invariance checks held a speed win.** Tensor-core decode and verify attention (+15.4 % at 4 × 122K) was held because the forward test's position-31 check flips. | §5 item 4: invariance is tested before the speed is quoted, and decides default or fast path |

The pattern is the same as the 35B's. Publication came after a functional, partly optimised first version, and the
contracts the engine already had were then added piece by piece: KV pool, prefill route, adapters, concurrency and
precision class. Each addition cost its own round of fixes and validation.

---

## 2. Phase 0: intake and first execution attempt

**Entry:** the model, available checkpoints and requested deliverable are identified.

### 2.1 Facts

- Read `config.json`, the safetensors index and the tensor headers (HTTP range reads are enough). Read the
  Transformers modeling file, the tokenizer files, the chat template, the tool-call parser and the drafters' configs.
- Write the **diff against the nearest supported family**: widths, counts, new mathematics, stored formats and scales.
  Most Qwen releases are "same mathematics, other widths". This diff decides whether the work is mainly the census
  (§4) or new Ops.
- List the semantic questions, as the 35B's Q1-Q4 were: rounding points, taps, causal masks, `norm_topk_prob`. Settle
  each by evidence before coding: acceptance runs, references or upstream code.
- **Fix the final architecture names now.** That covers the artifact architecture, the model family, the stored
  vision and MTP names and the GGUF names. Every persisted string written later (artifacts, sidecars, n-gram volumes,
  rate files, launcher catalogs) must survive the release. Grep stored strings before any rename (the `c4724b28e`
  lesson).

### 2.2 Downloads and references

- Check local inputs by explicit path. Start in-scope downloads together. Bundle any outstanding decisions on
  large or external inputs with size, destination and first dependent check.
- Store the reference logits (llama.cpp BF16 GGUF or Transformers, cross-checked) for the KLD corpus
  ([quality reference](../quality.md)).

### 2.3 The survey: other engines, and when to look again

- Reuse current findings on NInfer, Basalt, Strata, SGLang, vLLM, TokenSpeed and llama.cpp. Investigate
  changes that could affect a decision or requested comparison on SM120 alongside the first build.
- **Schedule re-surveys** at the start of Phases 4 and 6, and before the release. A new port of the same model by a
  faster engine changes the targets: NInfer's 35B appeared hours after the 35B design was written.

### 2.4 Build the parity table from the whole engine

Use §10 as a starting example. Check the [CLI](../cli.md), [serving](../serving.md), executable help,
[model guides](../README.md), launcher options and [tests](../../tests/README.md) for **all** families.
Do this at intake and reconcile changes before sign-off. Keep one table in the model design, outside the
runtime. Split a row whenever its expected behaviour, implementation or evidence differs.

| Feature and source | Applicable artifact, route and conditions | Expected behaviour | Work and dependency | Check and evidence | Result |
|---|---|---|---|---|---|
| Example from Qwen4, fixed DFlash2 tree with packed BF16 KV | Explicit tree size | Startup refuses it | Reuse validation | Exercise the refusal and check its reason | Pending |
| Same configuration, automatic tree selection | Automatic size | Warn and verify chains | Reuse dispatch | Check warning and actual chain rounds | Pending |
| Same drafter, supported KV and shape | Eligible tree forced in a test | Verify a tree and commit the accepted branch | Instantiate verifier and state updates | Count tree rounds and check committed state | Pending |

These examples describe Qwen4, not limits to impose on another model. Include at least these cross-family
differences when deciding applicability:

- **Drafting** covers MTP, DFlash, DFlash2, DSpark and DSpine, bundled and external companions,
  proposal heads, copies, chains, rows and trees. Qwen3.5-family MTP trees exist even though the 35B
  refuses them. Check explicit selection, automatic choice, absent components and mismatched companions.
- **Memory and precision** include sliding-window KV separate from main KV, weight and activation options,
  expert scale compression, striping and tail skipping. Check [CLI options](../cli.md#common-options)
  for restrictions. A model without RoPE cannot use YaRN.
- **Frontend and integrations** include sampling presets, special tokens, stops, continuation, custom
  templates, constraints, media, adapters, loop pass controls, request overrides, streaming and scoring.
  Compare CLI, API and launcher behaviour where each exposes the feature.

Track work (reuse, instantiate, build) separately from results (pending, blocked, failed, passed).
Give each inapplicable row its architectural reason and record scope decisions per §3.3. An unavailable
test artifact is a blocker for that check. For example, a missing published LoRA need not block a
generated adapter test. A documented refusal is evidence only for that restriction. It cannot close
a missing applicable capability.

**Exit:** the design records the diff, the applicable features, open questions with their deciding checks,
inputs and expected test coverage. Settle each open question before its dependent implementation.

---

## 3. Phases 1 and 2: targets and decisions

### 3.1 Byte and FLOP floors (Phase 1)

Reuse valid targets for unchanged rows. For new or changed critical Ops, estimate bytes, FLOPs, calls
per token or chunk and launch cost at the applicable widths:

- decode widths (1, 2, 4, 8, 16 columns)
- verify widths
- prompt chunks (512, 4K, 16K)

Use the calibrated costs (L1: ~1.4 µs + bytes / 1.67 TB/s; the tensor-core peaks on record), not the specification
sheet. Record the inputs in the design. The local 35B scripts are optional examples (§9.3).

### 3.2 Reference profile (Phase 1)

For new targets, use a comparable implementation on the RTX 5090 when available. Check the arithmetic,
fusion boundaries and work per call before comparing times. For an unmatched Op, use the calibrated model
and nearest measured kernel, label estimates and keep the external comparison open if requested.

1. Reuse a matching profile or profile the comparator with nsys at prefill 4K and decode C1.
2. Write the **per-op target table**. For each Op, record:
   - its floor
   - the reference kernel's time
   - Infernix's nearest existing kernel's time at these shapes (an op bench)
   - the target, which is the better of floor-derived and reference
3. Record the reference's *structure* and *arithmetic*, not only its times: what it fuses, which weight formats it
   uses, which activation precision it runs per route class (decode, verify, prompt), and how many kernels a layer
   (I8).
   The 35B's HC prefill was rebuilt on NInfer's structure only after two other versions.

This table is the contract for Phase 4: an Op is not done until it meets its target or its gap is explained by a
measured cause.

### 3.3 Precision probe, then the decision register (Phase 2)

For changed rows, compare applicable candidates per **route class** before selecting defaults: decode, verify, prompt experts, prompt
dense, head and KV. The candidates are:

- A16
- int8 A8 (one limb, dual limb)
- two-term and three-term FP4
- canonical W4A4
- FP8 pair

Measure each at the model's real shapes:

- **Speed:** op benches across the width envelope.
- **Error:** an op-level error against the FP64 oracle, and a short-corpus KLD estimate where a quick end-to-end run
  is possible on the nearest family. Use this estimate for triage only.
- **Invariance:** for each route, is it chunk-width and column invariant? Use the result to check eligibility for the reproducible route. A fast path can be on
  by default after qualification ([model quality §6](model-quality.md#6-numerical-acceptance-policy-and-fast-paths)).

**What the probe instantiates.** The probe uses the existing kernels of each arithmetic, templated on geometry and
instantiated at the new shapes with their default tiles: no tuning and no new kernels. Where an arithmetic has no
kernel at all, an estimate from the floors stands in, labelled as such. Two consequences:

- Rankings within about 10 % are **provisional**. They are re-measured once Phase 4 has tuned the competing routes.
  On the 35B, `a4r3` and W4A4 overtook the 16-bit route only after their kernels were tuned.
- The register records a provisional entry as "default X, reopen after Phase 4 with Y". It does not record a final
  choice.

Record existing requirements and inherited decisions first. Present unresolved choices together. For
comparisons, fix the baseline, workloads, metrics, aggregation and pass criteria before measuring. Identify
the model-level quality criterion to use, since [model quality §6](model-quality.md#6-numerical-acceptance-policy-and-fast-paths)
describes the policy but leaves the standard under revision.

| Item | Options presented with their numbers | Owner answer |
|---|---|---|
| Artifacts / recipes | e.g. Dense8, bit-exact, official FP8 (offloaded or resident), GGUF imports | |
| Default arithmetic per route class and artifact | the probe matrix | |
| Opt-ins (`--a8-activations`, `--expert-a4-activations`, `--a16-activations`) and what each maps to | | |
| Envelope (§3.4) | | |
| Feature scope | **Every applicable row of §2.4 is in scope.** Record architecture exclusions and missing inputs separately. Only the owner reduces scope | |
| Comparators and release tables: engines, quality reference, workloads | | |
| Publication bar | | |

Reopen a decision when evidence changes its assumptions or ranking. Record the reason and date, and
recheck dependent rows, including memory, graphs, default selection and joint quality where affected.

**Exit:** the register records settled and provisional choices, the evidence that decides each open
choice and its dependent work. Only a decision that changes an interface or envelope holds up work
that needs that interface or envelope. Resolve provisional entries before selecting shipping defaults.

### 3.4 Size for the full envelope

Derive the supported combinations from the model, companions and product contracts before sizing narrow
kernels. The numbers below are examples from existing families. Record the limit, the behaviour beyond
it and which call shapes actually occur:

- **Columns per call.** Decode and verify up to 16 (and 32, if trees need it); prompt chunk widths.
- **Lanes:** 1-8.
- **Drafted round shapes:**
  - MTP chains, DFlash2 chains and rows rounds (`dflash2-rows`, `mtp-rows`) up to 8 rows
  - trees (nodes, paths)
  - n-gram copies
- **Concurrent prompts:** prefill groups, meaning prompts admitted together share one prompt call (I7).
- **Per artifact:** resident or offloaded experts. An offloaded route's narrow kernels have their own column limit.
- **Reproducible route:** for each Op, which width band has one arithmetic class (L16).

Every narrow kernel, staging size, graph set and workspace plan is sized for the whole envelope from the first
version.

---

## 4. Phase 3: census and reuse map

**Entry:** draft from the model diff during the probe. Finalise affected rows once decisions are known.

### 4.1 The census

Use the instance config and actual dispatch conditions to list reachable calls. Include partial prompt
chunks, ragged groups, the widths on either side of dispatch boundaries and the largest legal calls.
Group identical rows with the reason and evidence for equivalence. Link back to §2.4.

| Op | Shape | Widths | Route | Artifact and residency | KV format | Kernel and tuned entry | Registration key | Target (§3.2) | Evidence and status |
|---|---|---|---|---|---|---|---|---|---|

- Every row whose "existing tuned entry" is *generic*, *fallback* or *none* is work for Phase 4. It must not be left
  for a profile to find.
- Start from `infernix_kernel_routes ARTIFACT` ([source](../../tools/kernel_routes/kernel_routes.cpp), built beside the
  tests): it lists the stored projections by format and shape, and says whether `linear()` has the shape registered, runs it
  on the format's runtime-shape kernels (Q8, BF16 and packed BF16 do so without saying it), or computes
  `--reproducible` decode one column a call. It reads the
  artifact's directory alone, so it runs as soon as a converter does. It lists stored objects, not calls: a binding that
  slices or joins objects gives `linear()` another shape, a vocabulary head's FP32 logits take the runtime-shape kernels
  unless its shape has a head of its own, and rows of other Ops (fused projections, routed experts, attention) still come
  from the instance's dispatch.
- Include the drafters' Ops (MTP layer, DFlash2 drafter, proposal and screened heads), vision, LoRA sites and ablation
  cut sites.
- **Grep for geometry literals and architecture keys** in the instance, loader, load options, launcher, fast-path
  registry, `call_route_fraction`, screen widths and DFlash2 target checks. The 35B design §5.1 lists the kinds of
  thing to look for. Key every default by geometry or residency, never by architecture.

### 4.2 Reuse map and ownership

Map each new requirement onto the existing family, Program and Ops: reuse, template on geometry, or build. Prefer a
mode inside the existing Program to a duplicate: the 35B design §5.1 counted 450 lines of change against
5,500-6,500 of duplication. Follow [engine architecture](engine-architecture.md) for ownership.

For a new family, compile against [EngineProgramContract](../../src/runtime/contract/program.h) early,
answer every row of [ProgramFeatures](../../src/runtime/contract/program_features.h) (built, or absent and why),
add the family to [ModelFamilies](../../src/runtime/engine/model_families.h) and its kind to
[kModelKinds](../../include/infernix/model_kinds.h),
and use the [shared startup functions](../../src/runtime/engine/instance_common.h). When a cache block is one page of the KV
pool and a snapshot one lane image, a Program binds, publishes and releases through
[lane_cache.h](../../src/runtime/prefix_cache/lane_cache.h). A frontend starts from the shared parts in `src/models`
(published output, turn grammar, tool policy, reasoning-loop guard). Check scheduling,
cache maintenance and lifecycle behaviour through the Engine. A compile-time check alone cannot verify them.

A model in a new family still takes the engine's standard contracts from the first version, never a model-local
stand-in to be replaced later (I3):

- the shared KV pool and `--kv-capacity` / `--max-context auto`
- preemption with exact replay
- the hybrid prefix cache
- lanes and decision lanes
- the fast-path registry

### 4.3 Plan inputs

List every `ProgramOptions` / `LoadOptions` field that `plan_device` or the RAM plan reads. The instance must set
them *before* planning, as `1a6fd419d` had to fix. The startup warning ("the VRAM plan counted … the Program plans …")
must stay silent on every route of every artifact.

### 4.4 Prove the checks will run

Map each required row to a real test case, fixture and explicit artifact or companion path. Inspect the
[certification planner](../../tools/quality/certify.py) configuration list, conformance representatives,
functional suites and generated steps. Compare planned arms with the register. Adding a file path alone
does not create a configuration. Extend the affected harness early where coverage is missing.

### 4.5 Before trying an idea

Before spending a GPU window on a speed idea, check the following records where available:

- each design's rejected-alternatives table (checked in)
- the newest local candidates list, `.local/improvement-candidates-<date>.md`: its open rows and its "Tried before" record

**Exit:** the census is complete, with every row assigned (reuse / register / tune / build) and every literal key
listed.

---

## 5. Phase 4: Ops at target, in parallel

**Entry per Op:** its semantics, shape and oracle are known. Start independent rows immediately.
Re-survey the reference engines (§2.3) alongside this work.

Work through the census rows ordered by their share of the token or chunk time from §3.1. Independent Ops go to
sub-agents in their own worktrees. They build in parallel; GPU windows are queued through the GPU lock.

Every changed Op meets the following before it is accepted. Link existing evidence for reused Ops.

1. **Oracle:** FP32/FP64 or exact, at the real shapes and across the whole envelope, with packed inputs decoded from
   their stored scales ([op development](op-development.md)).
2. **Target:** the op bench (nsys kernel spans in graph replay with PDL, first run discarded, L26) meets the §3.2
   target, or the gap is explained by an ncu-measured cause and written down.
3. **First-build checks:**
   - registers and shared memory per CTA (≥ 2 CTAs/SM where intended; L19). Each tile plan states its shared bytes
     against the 101,376 B opt-in ceiling before it is written (I11).
   - SASS spill check (not `-res-usage`)
   - the PDL pre-wait audit (L8)
   - the TMA proxy fence (L20)
   - route-only code in its own instance, so that narrow calls do not carry wide-only code (I9)
   - every format and instance timed before it ships (I4)
4. **Invariance:** check column and prompt chunk invariance wherever scheduling can vary them. A route
   that couples requests is a fast-path candidate only. Every route still meets the Op's required invariants.
5. **Fusions decided now:** every fusion the design names is built, or rejected by its op bench, in this phase. On
   the 35B the combine into the next norm, encode-once, the side-stream control projection and the shared-expert
   overlap all came later.
6. **Adapter hooks:** if LoRA or loop adapters are in scope, the projection epilogues take the LoRA terms from the
   first version (the 35B needed a second round, LF-01 `62b69e819`).
7. **Fast-path candidates** ship to integration with an explicit measurement switch and workspace sizing.
   Keep automatic selection limited to qualified configurations. Use §7 to admit a new candidate.

Use faster reference structures where applicable. Preserve the target model's verified rounding and
state boundaries, including any differences from the nearest family.

**Exit per row:** record oracle results, timings against target and explained gaps. Integration can
exercise a candidate earlier. Keep its result provisional until these checks pass.

---

## 6. Phase 5: continuous integration through the public Engine

**Entry per route:** the required components can run together. Start with §0. Add each feature and
its test as its dependencies become available, including the speculation work in §7.

1. **Artifact.** Verify every recipe's names, tensor bindings, scales, companion pairing and stored
   resources. Exercise a real conversion and load where semantics changed.
2. **Frontend and model.** Compare rendered bytes, token IDs, stops, tool calls and reasoning controls
   with goldens. Check prefill and decode logits at fixed positions and causal scores through the Engine.
   Use the independent reference at each semantic boundary. Plausible text cannot establish correctness.
3. **Route behaviour.** Check default, opt-ins and candidates explicitly. For `--reproducible`, compare
   exact request outputs at fixed options and seed across lanes, peers, warm and cold caches and pressure,
   including greedy and sampled speculation where supported. For [lossless](lossless-route.md), check
   exact oracles and bit equality across legal chunk and execution boundaries. Exercise documented
   refusals separately, such as explicit non-BF16 KV with lossless execution.
4. **Resources and launcher.** For each supported artifact, route and KV combination, compare `--plan`,
   actual startup, graph reserve, steady headroom and the RAM plan. Require silent plan checks and explain
   any discrepancy. Check the launcher's native context, fit forecast, defaults and actual server options.
5. **State and recovery.** Exercise grouped prompts, decode widths, startup capture, prefix restore, cold
   resume and preemption with Replay on routes that admit it. Prove the event occurred. Check cancellation
   and lane reuse, pressure at the memory boundary and a successful request after a recoverable failure.
   Include adapter and media cache separation where applicable. Add the family's record to the Engine conformance suite
   ([family_record.h](../../tests/models/conformance/family_record.h)) with the first runnable Engine: its scenarios
   (withdrawal after a failure, forced tokens, cancellation, concurrent requests) then need no test of the family's own. The chat
   frontend's record ([family.h](../../tests/models/conformance/frontend/family.h)) needs no GPU and comes as soon as the frontend builds.
6. **Profile early.** Trace the first runnable prefill and decode. Compare stage times and totals with
   §3.2, flag unexpected dispatch, synchronisation between chunks and resident-path staging immediately.
   Feed discrepancies to the responsible workstream while the remaining features are being built.

**Exit per route:** record the observed behaviour and open gaps. A pending feature can continue in
parallel. The complete configuration must pass §7.

---

## 7. Phase 6: feature parity, selection and final profiles

**Entry:** start each feature from its contract. Complete this phase on the integrated build.
Re-survey references alongside it.

### 7.1 Prove each feature runs

- Exercise every applicable §2.4 row, including reused functionality. Cover CLI and launcher settings,
  scoring, tools and constraints, media, adapters, static and dynamic ablation, and serving. Pair schema
  checks with real streaming and non-streaming requests for affected protocols.
- Calibrate each applicable drafter and automatic choice. Check chains, rows, trees, copies, accepted
  state and startup graphs across the supported envelope. Record drafted, verified, accepted and plain
  work. Force an eligible case in a test when automatic selection would never exercise it.
- Test combinations that share mutable state or compete for resources. Examples include adapter changes
  across cache restores, a rejected draft across a page boundary, concurrent vision and long text, and
  a short KV pool with offloaded experts. Verify the expected outcome at the limit and just beyond it.
- Run [grouped real cases](../../tests/README.md) with explicit inputs. Use `ctest -L real -LE real_case`
  in the build tree with the relevant family filter, and individual cases for diagnosis. Inspect per-case
  results. A group can pass while a required member skips. Reconcile expected, executed and skipped cases.

### 7.2 Select defaults as evidence arrives

For each changed configuration follow [model quality §6.1](model-quality.md#61-the-reproducible-route-and-the-fast-paths).
Test a candidate with `--fast-path NAME` alongside the other selected paths. Check Op qualification,
joint fidelity against the stored reference and a resolved speedup at the claimed scope before registering
a new arithmetic path. Cover every required KV format for attention or KV changes. Use the policy's
distribution checks for sampling paths that change no logits. Confirm the final selection in the load
summary. Retain failed results and recheck affected combinations after any change of defaults.

### 7.3 Close the whole-model gate

On the final routes, reconcile the census with nsys profiles of 4K and 16K prefill and C1 and C8 decode,
plain and drafted where supported. Compare with targets and comparable reference profiles. Resolve
unplanned fallbacks, host syncs between chunks, staging on resident routes and unexplained gaps. Read
each touched stage as well as the total. Reuse valid profiles from §6. Measure each applicable speculation
shape across supported C1–C8 counts, greedy and sampled, against matching plain runs.

**Exit:** each required row has passing evidence on the intended configuration. No required case is
missing, skipped or blocked. Plans, realised routes and final profiles agree. Report remaining measured
costs and explained target gaps.

---

## 8. Phase 7: quality, comparison, docs, release

**Entry for sign-off:** §7 is complete. Reconcile the parity table with current product changes and
the actual certification steps and results. Reuse applicable evidence gathered earlier.

- **Quality:**
  - KLD against the agreed reference for every default and opt-in route
  - fast-path gates per [model quality §6](model-quality.md#6-numerical-acceptance-policy-and-fast-paths)
  - the battery reported in full, failures included
- **Comparison tables:** the engines and workloads fixed in the register, measured on one build with the standard
  harness (§9.2).
- **Docs:** the model guide, CLI and serving references, performance and quality pages, README, the deploy `.bat`, and
  the model cards. Cards are written once the feature set in the register is final. Changing a published card needs
  the owner's word (I5).
- **Exit:** report supported configurations, exclusions, adverse findings and evidence against the
  agreed criteria. Distinguish Engine readiness from any requested publication. Publish only with
  the owner's approval, verified before upload.

---

## 9. Standing practices for the whole bring-up

### 9.1 One design document, kept current

Create `docs/maintainer/<model>-design.md` in Phase 0 from the 35B design's skeleton:

- requirements
- decisions
- baselines and battery
- facts
- prior art
- architecture
- census
- per-op targets
- parity table from §2.4 with dependencies, expected behaviour and evidence per row
- milestones
- owner decisions
- risks
- rejected alternatives

Status lines are updated in place; there are no parallel plans.

### 9.2 One measurement harness

- **Use the checked-in tools:** `tools/bench/abba.py`, `run_infernix_bench_matrix.py`, `run_serve_corpus.py`,
  `run_serve_ttft.py`, `bench/` and [methodology](../performance/methodology.md). Do not write per-campaign scripts.
  The 35B campaign accumulated 267 scripts in `.local/qwen4-35b/scripts`, including three `abba_servers` variants.
- **Extend the shared tool** when it lacks something, in its own commit.
- **Known gap:** `abba.py` times `infernix_bench` arms. Interleaved *server* A/B, which covers served-corpus drafted
  decode at C1-C8 and TTFT, is not checked in. The 35B campaign used `.local/qwen4-35b/scripts/abba_servers.py` for
  it. Promote such a script into `tools/bench` before the next campaign needs it.
- **Fix acceptance bars before a window runs.**

### 9.3 Records that survive cleanups

`.local` folders and session notes are deleted at cleanups, so the following go into the design document's
rejected-alternatives table or the candidates document, with numbers, when they happen:

- every rejected experiment and why
- every reversed decision
- every disclosure (such as a route failing invariance)

Report an adverse finding (an invariance failure, a slower arm) in the same report as the result it qualifies.

**Local-only sources.** Several sources this playbook names exist only under `.local`. A cleanup can delete them, so
copy what a new design needs into it:

- the 35B planning arithmetic (`.local/qwen4-27b-plan/perfmodel35.py`, `budget35.py`) and research reports A-G
- the campaign log `.local/qwen4-35b/OPT_PLAN.md`
- the candidates list

The 35B's rejected speed experiments, with their numbers, are now in its design's
[§21](qwen4_35b_a3b-design.md#21-rejected-alternatives).

### 9.4 Parallel work

- Assign one integration owner. Start independent work as in §0, using separate worktrees where useful.
  Share fixtures and interface decisions immediately. Merge the smallest testable changes into the
  development branch. Keep competing implementations isolated and remove losers once the evidence decides.
- Run CPU tests, conversion and builds while GPU checks run. Start the slow reference and quality arms
  as soon as their inputs are stable. Restart only invalidated work.
- Timed GPU windows follow the GPU lock protocol and are batched: several arms in one window, interleaved ABBA.

### 9.5 A day budget (estimate, from the 35B)

This is the original 35B-based estimate. Measure the next port from intake to first correct scored
tokens, full applicable parity and release readiness separately. Record GPU queue time and rework.
Compare like scopes before claiming time savings. The original overlap assumptions were:

- the converter, frontend goldens and launcher during Phase 4
- quality runs during Phase 6

| Phase | 35B actual (calendar, shared GPU) | Target on the critical path |
|---|---|---|
| 0 intake + 1 targets | ~0.5 day, with no reference profile | 0.5 day (the reference build and profile run beside the downloads) |
| 2 probe + register | spread over 12-04..12-06, four reversals | 0.25-0.5 day |
| 3 census | not done as a step | beside the probe's GPU windows (0 on the critical path) |
| 4 Ops at target | mixed with 5 and the speed campaign, 12-04..12-07 | 1-1.5 days, in parallel worktrees |
| 5 integration + whole-model gate | first commit 12-04 15:33, then fixes to 12-07 | 0.5 day |
| 6 features, speculation | 12-04..12-09, in steps | 0.5-1 day |
| 7 quality, tables, release | 12-05..12-08 | 0.5 day after Phase 6 |
| **Total** | **~4 days to release, ~2 more of follow-ups** | **~3.25-4.5 days** |

The estimate has not been validated for the overlapping schedule or for a new mathematical family.

---

## 10. Worked inventory for Qwen4-35B-A3B (2026-12-10)

Use this dated example to seed §2.4. Check the [35B guide](../qwen4-35b-a3b.md#routes-and-precision),
[CLI](../cli.md) and [serving](../serving.md) for current behaviour. For example, on 2026-12-12 Dense8
adopted 8-bit-class prompt routes by default and decode and verification began using the 8-bit attention
parent copies. Copying the 2026-12-10 defaults into a new plan would also misstate the memory budget.

The *Where* column indicates the work involved. **Instantiate** means include the new geometry's shape
tables, registrations, tile plans and tests in the census. All new fast-path registrations require §7.2.

### 10.1 Artifacts, conversion and stored resources

| Item | On the 35B | Where |
|---|---|---|
| Recipes | Dense8 (8-bit dense, HC and head; experts and n-gram table byte for byte), bit-exact (BF16 dense bound as `bf16_p12` at load), and the official FP8 checkpoint (block-FP8 experts) | Phase 5; choice in §3.3 |
| Bundled drafters | MTP from the checkpoint; the DFlash2 companion, with its feature tap and causal mask recorded by the converter | Phases 0 and 5 |
| Heads | the Q4 proposal head (`--lm-head-draft`), the screened full head and the `--screen-heads` 2-bit copies, all at the model's width | instantiate |
| Vision | the tower in the artifact; images, video, PDF | Phase 5 |
| Per-layer n-gram (PLE) tables | the FP8 volume byte for byte and the lossless BF16 P12 volume, in RAM or read from NVMe (`--ngram-volume`, `--ngram-residency auto/ram/volume`); `--ngram-reuse` | Phase 5 (if the model has them) |
| Upstream re-publication | `tools/convert --refresh COMPONENTS=ARTIFACT` splices changed objects (the 2026-12-07 MTP heads) | reuse |
| Sidecars beside the artifact | `.conversion.json`, CPU-rate files, `.expert-state`, ablation sidecars, LoRA PEFT folders, loop adapters | Phase 5 |
| Final names | the stored architecture, family, vision and MTP names fixed before any artifact is written (§2.1) | Phase 0 |
| Publication | Hugging Face repositories with cards, n-gram volumes, the sidecar, the loop adapter folder and a deploy `.bat` | Phase 7 |

### 10.2 Execution, memory and scheduling

| Item | On the 35B | Where |
|---|---|---|
| Resident experts | in place: no staging, route log or expert stream on the resident path; prompt chunks without a device sync between them | Phase 4/5 |
| Offloaded experts | the FP8 artifact: VRAM expert cache, RAM tier (`--expert-ram-layout exclusive/full`, `--expert-ram-mib`), the SSD tier, CPU miss service with the W4A16 / FP8 CPU kernels, the multiplicity miss planner with its link price, warm start from `.expert-state` and a built-in calibrated expert order, and elastic KV that grows into expert frames | Phase 5 (an artifact whose experts may not fit) |
| Lanes and scheduling | 1-8 lanes, decision lanes, FIFO ingress with bypass, preemption with exact Replay, free-cache resume, prefill groups, `--prefill-chunk` (4,096 by default, resident) | reuse; Phase 5 tests |
| CUDA Graphs | every (B, T) and drafted-round shape captured at startup; `--no-cuda-graph` | Phase 5 |
| KV cache | all seven storages (`bf16`, `bf16p`, `int8`, `fp8`, `nvfp4`, `k8v4`, `k4v2`) with the reference KV semantics; one pool shared by the lanes (`--kv-capacity`); `--max-context auto` to the native context (1,048,576 here) | instantiate per storage |
| Memory plan | `--plan` ("Will it fit?"), `--vram-headroom-mib`, `--vram-past-budget`, `--embedding-host`, the RAM plan for offloaded starts; plan inputs set before planning (§4.3) | Phase 5 gate |
| Prefix cache | the hybrid cache with device, host and SSD tiers, persistence, taps and holds; the model's state (GDN, conv, PLE, QSA rings) in its StateImage; `--cache-host-state` | Phase 5 |
| Vision serving | `--vision`, `--vision-offload auto/on`, media caches, the encode window (own memory when resident, lent frames when offloaded) | Phase 5 |

### 10.3 Numerical routes and fast paths

| Item | On the 35B | Where |
|---|---|---|
| Default route | the NVFP4 artifacts:<br>- three-term A4 prompt experts (`expert-a4-residual-3`)<br>- exact A16 decode and verification<br>- `q8-dual-int8` dense prompt projections on Dense8<br><br>The FP8 artifact: `expert-fp8-pair` prompts, `expert-fp8-decode` decode and verification | §3.3 decides |
| `--reproducible` | deterministic and request-invariant; column-invariant decode and verify schedules up to 16 columns; checked by the forward test's `--decode-widths` | Phase 4/5 |
| `--lossless` | correctly rounded kernels at the model's K values; `lossless_real` and `lossless_generation_real` | instantiate |
| Opt-ins | `--a16-activations`, `--a8-activations` (two A4 terms for the experts, one int8 limb for Dense8's dense), `--expert-a4-activations` (canonical W4A4 on the static scales, prompt calls only), `--fast-path` / `--no-fast-path`, `--logits-dtype` | §3.3 decides; Phase 4 |
| Registered fast paths | `screened-lm-head`, `router-mma`, `qsa-prepare-fused`, `q8-dual-int8`, `expert-a4-residual` (-3, -3h2 opt-in), `expert-fp8-pair` (-2h1 opt-in), `expert-fp8-decode`, `dflash2-rows`, `dflash2-pairs`, `mtp-rows`, `adaptive-speculation`, `free-cache-resume`. Each is keyed on geometry and qualified on every KV storage ([model quality §6](model-quality.md#6-numerical-acceptance-policy-and-fast-paths)) | Phase 4 |
| Quality | KLD against the agreed reference for every route; the official-checkpoint quality rows (as multiples of SGLang's) | Phase 7 |

### 10.4 Speculation

| Item | On the 35B | Where |
|---|---|---|
| Drafters | MTP, DFlash2, n-gram copies (`--ngram-draft-tokens`, auto), the proposal head (`--lm-head-draft`) | Phase 6 |
| Lengths and choice | `--draft-tokens auto` with per-request calibrated lengths; `--spec auto/mtp/dflash2/off` measured per lane count; `--spec-min-p` | Phase 6 |
| Batched rounds | `dflash2-rows` and `mtp-rows` up to 8 requests; 16-column rounds; packed rounds on resident experts (every request its own number of drafts, `ops/packed_rows.h`) | envelope §3.4 |
| Trees | DFlash2 trees (`--draft-tree-nodes`, `--draft-tree-paths`, auto) as path rows, captured graphs on resident experts and ≤ 8 columns on offloaded ones; n-gram trees (`--ngram-tree-nodes`); MTP trees refused | envelope §3.4 |

### 10.5 Frontend, serving and tools

| Item | On the 35B | Where |
|---|---|---|
| Chat encoding | the release's segment encoder (compat template), checked against its reference encoder in golden cases | Phase 5 |
| Thinking | effort mapping, budgets and `--thinking-budget-message`, preserved and restored reasoning, the reasoning loop | Phase 5 |
| Tools | Infernix's parser (`--tolerant-tool-calls on/off`), every `tool_choice` form, parallel, strict, custom and deferred tools, the parity list against the release's detector | Phase 5 |
| Constrained decoding | GBNF, JSON object and schema, regex, choice, in every HTTP form | reuse |
| APIs | OpenAI chat and responses, Anthropic messages, `/v1/decide`, score, models, metrics, slots, monitor, SSE details | reuse; schema tests |
| Scoring | `--causal-scoring`, `infernix-perplexity`, `infernix-certify` | reuse |
| RoPE | `--rope-yarn-factor` | reuse |

### 10.6 Adapters and steering

| Item | On the 35B | Where |
|---|---|---|
| Static ablation | `--ablate`, attention and MLP lanes of every layer, cut inside the HC injects | Phase 6 |
| Dynamic ablation | `--dynamic-ablation on`: the per-request gate at user-turn ends, sticky conversations, saved turn scores, prefix-cache separation; `tools/ablate` fitting; a published refusal-cut sidecar with a gate | Phase 6, sidecar in Phase 7 |
| LoRA | `--lora` HF PEFT up to rank 128 on every route and artifact (resident or offloaded), with drafting; terms in the projection epilogues (ranks ≤ 64 on prompts); not the router or routed experts | Phase 4 hooks, Phase 6 |
| Loop adapter | `--loop-adapter`, `--loop-passes`, `--loop-prompt-split` where offered, with ablation and LoRA in any mix (two-part LoRA B) | Phase 6 (if one is published for the model) |

### 10.7 Launcher, docs and benchmarks

| Item | On the 35B | Where |
|---|---|---|
| Launcher | family classification by geometry and residency, catalog entries for every artifact and n-gram volume, option rules and defaults matching the recommended configuration, the native context, "Will it fit?" through `--plan`, the Dynamic LoRA page, adapter matching | Phase 5 |
| Docs | model guide, CLI and serving references, performance and quality pages, README rows, the recommended configuration with an explicit `--spec` | Phase 7 |
| Comparison | the engines, workloads and quality reference fixed in the register, one build, the standard harness (§9.2); the README speed, precision and agentic-replay tables | Phase 7 (harness planned in Phase 1) |
| Checks | op oracles and benches at the new shapes; real tests (`prefill_width`, `startup_capture`, preemption, prefix cache, `resume_cold` against the exact model, vision, drafters' engagement, trees, ablation, LoRA, loop); the CUDA stack and PDL pre-wait lists for Windows and Linux | Phases 4-6 |

### 10.8 Optimisations to instantiate

These are the 35B's kernel routes and fusions, by component. A model with the same components instantiates each at its
own shapes and checks it against its §3.2 target, instead of rediscovering it. The commits name the first form.

| Component | Routes and fusions |
|---|---|
| Hyper-connections | a fused two-kernel decode mixer with weights before the PDL wait; the combine folded into the next norm on decode and prompt calls (`d25dba3a9`); the prefill route on NInfer's structure (`fc88b7237`: combine-norm-encode, TMA up, down with its injection rows), int8 mixers under 8-bit routes; the norm's register cap for 2-3 CTAs/SM (`71f16f837`); the cut-inject kernels holding residuals packed (`34854caec`) |
| Sparse attention (QSA) | group-N decode on tensor cores over every KV storage; radix top-k; group-sized prompt kernels (`69781154f`); a prompt call's selection sized by its bound (`1ada5d958`); the tensor-core indexer screen and the fused prepare (`d77afeccb`, `qsa-prepare-fused`) |
| Gated DeltaNet | the column-invariant input-projection schedule for decode widths; the warp-local chunked recurrence with prepare fused in (`227b22146`); the conv in the input projection's epilogue and the gated norm writing Q8 planes (`d77afeccb`); the control projection on a side stream (`8ee4a38fd`) |
| Resident MoE | in-place expert records (`494cb1486`); router GEMV + top-k in one CTA (`router-mma`); exact A16 narrow kernels for decode and verify; BF16 tensor-core prompt experts with compile-time live tiles (`1e1aa01bf`, `1f27eee14`); the A4 prompt routes: A4(x) once a column, idle-tile skip, narrow jobs on block-scaled FP4 (`fd8532d9f`, `9a12a3a9a`); the shared expert beside the routed ones on a side stream |
| Dense projections | tuned Q8 and BF16 tables at every new shape (`8ee4a38fd`, `9c3ac59fc`); the tensor-core Q8 head and three-stage Q8 decode (`494cb1486`); `q8-dual-int8` warp-specialized, TMA-fed, with a tail tile (`b5fe76332`, `48f8a9215`, `b19b3981b`); `bf16_p12` packing at load for the bit-exact artifact; the shared-expert down in one pass at 9-16 columns (`a15d9052d`); PLE projection TMA tiles past 8 columns (`e10c08ff2`) |
| Heads | the screened full head and the screened BF16 head on the bit-exact artifact (`93934e15b`); the Q4 proposal head |
| Pipeline | at most two prompt calls in flight, with no sync between chunks (`9a054c32c`); 8-bit prompt copies counted in the plan; graphs for every drafted round shape at startup |
| Offloaded experts | FP8 narrow calls to 16 columns and rows rounds on offloaded experts (`e10c08ff2`, `93934e15b`); the multiplicity miss planner (`dfd93b977`) with the link-price floor (`85d9ba33f`); CPU expert kernels on two-limb narrow blocks (`2165d67d2`) |

## Appendix A: Qwen4-27B (when released)

Only what the 35B design §22 and the 2026-12-04 research reports (`.local/qwen4-27b-plan/`, reports B and C) record.
Nothing here is verified against a released checkpoint.

- **Carries over:**
  - the shared `qwen4` model code
  - the resident Program mode, with a dense-FFN stage in place of the MoE
  - every Op templated on H, re-instantiated at the 27B's widths
  - the frontend
  - the quality harness
- **Known trap:** the HC norm's limit of 4,096 must be lifted for a 5,120-wide model.
- **Reference:** NInfer's 27B Op preparations, recorded in report C: HC at H 5,120, FP8 `hc_mix` at rank 640, 4-head
  QSA, a partitioned top-512 indexer, compact sparse GQA, `hc_combine_norm`, ReplaySSM fold.

  They inform the census and the per-op targets; their shapes must be checked against the released config in
  Phase 0.
- **Comparator:** the dense Qwen3.8-27B (`docs/performance/qwen3.8-27b.md`), whose feature inventory is report A.

---

## Appendix B: the 35B perf and fix commits by cause

The classification is a judgement made from each subject and the campaign log (2026-12-10).

**Excluded as not specific to the 35B (14):** `6a3b83ccb`, `85d9ba33f`, `2165d67d2`, `de3b1366e`, `e5a764a88`,
`e4be7d332`, `99bdee19b`, `b481ad915`, `23538fcac`, `65b803e39`, `4a99f86cd`, `6e56de6db`, `d15c0b801`, `950311f4a`.

| Group | Commits |
|---|---|
| A. Gaps in the first implementation (33) | **Shape tables, plumbing, fusions and registrations:** `bee54599c`, `8ee4a38fd`, `494cb1486`, `6a7a2f1a3`, `9c3ac59fc`, `a15d9052d`, `bc426cb68`, `fd8532d9f`, `1b1125c8e`, `9a054c32c`, `71f16f837`, `d25dba3a9`, `1ada5d958`, `69781154f`. **Audits and spills:** `2f20eed9a`, `34854caec`, `6d1d57b5d`, `f75bc09c5`, `c098b73bc`; the checkers' own fixes `519825b71`, `4de7ea87f`, `8a8a0d985`, `60009ab56`, `528878e90`. **Memory plan and launcher:** `feb67a042`, `1a6fd419d`, `54cd15f44`, `4ec5ae5af`, `a22818f70`, `40235af02`, `97752c997`, `c228da7fa`. **Persisted names:** `c4724b28e` |
| B. Default-arithmetic churn (6, plus the feat commits `df2377ea5`, `77f8e925e`, `92577faea` and `46da2050a`) | `f84c4ccd9`, `4d50946c9`, `f30c8f64a`, `382a0f950`, `802909ecd`, `99ddd0cb6` |
| C. Envelope grown in steps (6) | `d592f0fab`, `e10c08ff2`, `e944517f6`, `ae03f1ba0`, `91151d175`, `4e266a009` |
| D. Reference structure adopted late (4) | `88fa542f5`, `fc88b7237`, `bc7b89e96`, `d77afeccb` |
| Experiments (8) | `0fa507b35`, `b5fe76332`, `b19b3981b`, `48f8a9215`, `227b22146`, `b7ddfe53b`, `9a12a3a9a`, `1f27eee14` |
| Feature ports and their fixes (11) | `b4c157b60`, `c93d836f8`, `812931a37`, `6cc03150f`, `9ba9761b9`, `a36e2a414`, `e02ca29a3`, `e84736d78`, `08f0551ac`, `262596f6e`, `62b69e819` |
