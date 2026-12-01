# Prepared-graph scheduling in Helios

Helios selects prepared physical graphs by expected useful value per execution
time. Request-level token and delivery prices provide fairness. A decode-age
continuation term prices the delay caused by a nonpreemptible graph, and a
first-output age term prices the wait of a prompt beside decoding requests. The
implementation is `helios/src/scheduler.rs` (commit, completion, and request
resources) and the modules in `helios/src/scheduler/`: `policy.rs` (candidates
and selection), `utility.rs` (value arithmetic and cohort selection),
`service.rs` (service prices), `cost.rs` (duration estimates), `refresh.rs`
(timing-refresh and acceptance-learning credit), `learning.rs` (acceptance
probes), `rounds.rs` (speculative round candidates and confidence forecasts),
and `speculation.rs` (acceptance estimates).
[`scheduling-utility.md`](scheduling-utility.md) defines the utility and price
flow. Python experiments are in `scripts/scheduling_sim/`; they do not run in
Helios. The diagnostic `ignition debug-serve --direct` path has its own Python
scheduler in `ignition/direct/`. It reproduces the selection specified here
only for decode rounds, and it estimates graph costs with a 7/8 moving average
that reverts to unmeasured after 30 seconds. The duration estimates, funded
refresh, and acceptance learning specified below describe Helios alone.

The native catalog contains prefill, terminal prefill, scored prefill, ordinary
decode, complete speculative generation, mixed prefill/generation, vision, and
state operations.
A complete speculative graph contains proposal generation, optional confidence
and prefix allocation, target verification, and accepted-state commit. Proposal
and verification are internal stages, not independently scheduled operations.
Ignition captures mixed graphs only when given `--mixed-prefill`, and only for
recipes that declare mixed capture; the Qwen3.8 Flash recipe
(`ignition/recipes/qwen38`, alias `qwen3.8-flash`) is the one that does.

## Speculative graph coverage

A speculative physical program is identified by request capacity B, captured
proposal depth D, per-request target capacity W including the pending token,
and aggregate target capacity P. All four extents are explicit; rectangular
programs declare P = B × W. W and P do not imply D. Width-one programs have D = 0
and maintain the draft context needed to resume wider rounds. Their execution
cost competes with wider programs at every captured request bucket.
For learned proposals D counts produced candidate positions, including greedy
proposals.

Ignition captures request buckets from its preparation catalog
(`1, 2, 4, 6, 8, 12, 16, 24, 32, 64`) through padded concurrency; Helios
enumerates and schedules whatever valid batch capacities (`1..=request_slots`)
the loaded core declares.
The `--speculative-token-capacity R` envelope bounds aggregate target rows for
wider programs. Rectangular programs require B × W <= R; ragged programs require
P <= R. Each recipe captures its concrete supported shapes. Load-time selection
can reduce capacities only where those physical programs exist. Fixed selection
supports host-allocated ragged programs; device confidence allocation requires
adaptive selection.

For each selected physical program, the prepared value source determines who
allocates target rows. An exact `QueryLength` binding supplies host-selected
lengths whose sum fits P. The host uses completed acceptance observations and
measured complete-program costs, fixing those lengths before proposal draws.
A `SpeculativePrefixLimit` binding supplies immutable lane ceilings. The GPU
program generates its actual D proposals, evaluates causal confidence, and
allocates within P. It cannot change the cohort or request identities. Each
ceiling is bounded by `min(D + 1, W, request limit)`, but ceilings may sum above
P. Reservation covers every ceiling and the declared cache draft extent.

Device allocation repeatedly admits the best immediate causal frontier using
joint prefix probability, with ties resolved by shorter prefixes and original
request slots. Frozen host service prices rank cohorts, not the GPU's causal
frontier. Host and device allocation both price the complete captured program,
including unused physical rows. Neither path schedules a separate proposal
completion or retains proposals for later verification dispatches.

## Completed confidence and acceptance

For prefix-survival estimates `s_i`, expected output at width W is
`1 + sum(s_1..s_(W-1))`, bounded by actual proposal work, output limits, and
context capacity. Speculative selection scores raise each `s_i` to the exponent
`adaptive_verification_alpha`, which defaults to one. Each request tracks
prefix acceptance. Accepted prefixes
supply positive observations; a rejection supplies zero to longer offered
prefixes. Termination censors the remaining suffix. Width-one rounds measure
cost without supplying acceptance observations.

A confidence-producing program declares `confidence_width`, equal to its actual
D. Its FP32 sidecar has shape `[2, request_slots, draft_capacity]`, covering every
produced prefix. Only completed rounds update host forecasts. Rank zero's
confidence drives host decisions; peer estimates must be valid probabilities
but need not agree bitwise. Exact request identities, consumption, emitted
prefixes, and committed state agree across ranks.

Confidence forecasts and verified acceptance are separate observations.
A request's stored forecast averages its completed joint-prefix probabilities,
starting from a population prior. That prior begins at `0.5^d` for the `d`-th
draft position and moves toward each observed prefix value with weight one
sixty-fourth. It is one mean per position across all requests, so it follows
whichever traffic ran most recently. A model whose graphs allocate prefix
lengths on the GPU takes the stored value from the completed prefix probability
of each lane in the round's confidence sidecar; a model with any such graph is
treated this way for all its rounds. Every other model takes it from the
verification outcome: for each position a completed MTP round determined, the
value is the reported survival, or one for an accepted position and zero for a
rejected one. On this path only lanes whose request is live and whose status
is not an error count, which are the rounds the request's own acceptance
profile learns from. Each round updates the population once, by one of the two
sources. On a model without GPU confidence a new request's MTP acceptance
estimates start at the population with weight two; with GPU confidence, they
start at `0.5^d`. Forecast and acceptance prefix
estimates start with weight two, cap at 128, and age with a half-life of 128
generated tokens.
Unobserved suffixes retain their means.

When pricing candidate shapes on a GPU-confidence model, the stored per-request
confidence forecast is adjusted by two online corrections derived solely from
completed rounds:

1. **Hierarchical per-request, per-step drafter calibration (`RequestCalibration`
   + `DepthCalibration`):** Calibration models the per-step conditional ratio
   `clamp(realized / predicted, 0.0, 4.0)` (`CALIBRATION_FACTOR_MAX = 4.0`,
   defaulting to `1.0` when `predicted <= 1e-6`) from offered, determined prefix
   outcomes computed once in `complete_inner` (Rao-Blackwellized with
   `completion_speculative_survival` when reported, else binary
   acceptance/rejection). For each lane at depth `d`, let `w_d` be the preceding
   depth's realized prefix survival clamped to `[0, 1]` (with `w_0 = 1.0`). When
   `w_d > 1e-6`, the conditional realized step probability
   `clamp(realized_d / w_d, 0.0, 1.0)` and raw per-step GPU confidence
   `clamp(step_c_d, 0.0, 1.0)` supply an observation of weight `w_d`. A slow
   round-level global prior `DepthCalibration` (initialized at
   `realized == predicted == 0.5` with prior weight `4.0` and marked unobserved,
   updated **once per completed round** from the contributing lanes'
   survival-weighted conditional means with round weight
   `clamp(sum(w_d) / count, 0.0, 1.0)` and EWMA cap `64.0`) provides immediate
   model-wide protection for new requests while preventing a single correlated
   large-batch dip from overwriting the prior in one step. Each live request
   maintains its own aged per-step `RequestCalibration` (seeded
   scale-invariantly at `anchor = max(cond_pred, 0.05)` and
   `realized = clamp(anchor * prior_factor, 0.0, 1.0)` with decayed prior weight
   `2.0` on its first observation at that depth, updated with sample weight
   `w_d`, EWMA cap `32.0`, and 128-token half-life aging matching
   `PrefixEstimate`) so sequential workloads, context lengths, and heterogeneous
   concurrent lanes do not bleed calibration across requests, and unobserved
   depths decay their prior weight so a single funded acceptance probe can
   escape stale priors. When a depth has no request-local observation, its
   per-step factor (and first-observation seed `prior_factor`) uses the global
   `DepthCalibration` at that depth if observed; otherwise it inherits the
   deepest observed shallower depth (`prev` from `depth - 1` down to `0`,
   preferring the request's local factor over the global factor at each depth),
   defaulting to `1.0` when no shallower depth has been observed. Pricing
   multiplies each depth's stored cumulative prefix mean by the cumulative
   product of per-step calibration factors across `0..=depth`, adds the
   Hoeffding optimistic margin using the minimum aged weight of the confidence
   forecast and verification calibration during funded acceptance learning,
   clamps to `[0, 1]`, and enforces nonincreasing prefix survival across depths.
2. **Cross-lane order-statistic allocation surplus (`SurplusHistory`):** Inside
   a packed GPU-allocated round (`B >= 2`, `P < B * W`, `depth >= 1`), the
   device allocator observes fresh per-step confidences across all active lanes
   and allocates the `P - B` draft slots to the highest-confidence
   `(lane, depth)` pairs of that step. By Jensen's inequality, `E[sum
   Top-(P-B)(S_step)] >= sum Top-(P-B)(E[S])`, so pricing packed rounds from
   time-averaged lane curves systematically undervalues crowded packed graphs
   relative to plain `W=1` and uncrowded small batches. The scheduler maintains
   two 256-entry rolling ring buffers (8 full `C=32` / 4 full `C=64` rounds): a
   deep ring for `depth >= 2` paired `(actual_calibrated, pre_step_forecast)`
   lane curves and a dedicated depth-1 (`width = 2`) ring fed by every round
   with `depth >= 1` so sustained `W=2` traffic keeps depth-1 surplus fresh
   without evicting deeper curves. Table construction (`min 4` samples) uses the
   deepest `eff_depth` in `2..=depth` with at least `4` entries in the deep
   ring (falling back to the depth-1 ring when querying `depth == 1` or when no
   deeper history exists yet, never extrapolating beyond observed depths),
   computes the normalized Lorenz concentration ratio over linear calibrated
   survival at quota `r = (P - b) / b`, scales the excess surplus by `(1 - 1/b)
   * min(alpha, 1.0)` (so it applies in full at `alpha = 1.0` and dampens
   smoothly when `alpha < 1.0` already applies a concave boost), clamps to
   `[1.0, 2.0]`, and caps total draft value by the physical `draft_budget`
   maximum (100% survival per allocated draft row). The normalized ratio equals
   `1.0` identically for single-lane cohorts (`b = 1`), uncrowded graphs
   (`P - b >= total_ceiling_drafts` or `r >= eff_depth`), pure mean shifts, and
   pure between-request heterogeneity (preventing double-counting of
   per-request forecasts).

Ordinary selection uses the calibrated historical means (plus cross-lane
allocation surplus on crowded GPU-allocated shapes); funded acceptance learning
uses the bounded optimistic estimate
`min(1, calibrated_mean + sqrt(ln(20) / (2 * aged_weight)))`.

A prepared program may also write `completion_speculative_survival`, cumulative
products of `min(1, p(token)/q(token))` for evaluated prefixes. These replace
binary acceptance observations at those depths. They affect future selection,
never the proposals or allocation of the completed program.

Cost samples use GPU replay intervals for the full graph, including proposal
work, allocation, verification, commit, and collectives, with the embedding-readiness
correction described below. Host delays and queue wait do not enter graph estimates.
A trace attaches physical B/D/W/P, selected cost, observation
age, selection reason, and exploration credit to each committed plan.
`flare_speculative_*` counters cover complete speculative programs rather than
separate producer and target calls.

## Useful service and selection

Prompt progress counts consumed uncached prompt tokens. Output progress counts
committed target tokens, including accepted speculative tokens and a replacement
or bonus token. Padding, rejected proposals, inactive rows, restored prompt
history, and state copies contribute no committed token service. A visible
speculative burst supplies one delivery regardless of its token count.

For a request with token rate `x` and delivery rate `z`, the utility gradient
prices are

```text
prefill token: 1 + f/x
output token: beta + f/x
output delivery: g/z
```

When active decoders are under-batched relative to the measured decode or
speculative catalog and queued prefills can enter decode (`max_new_tokens > 1`,
not `prompt_logprobs`), each queued prefiller's per-token prefill price receives
an additional coalescing continuation term pricing the multi-step `K -> K + m`
decode-batch throughput surplus over a bounded per-stream decode horizon
(`coalescing_horizon_tokens`, default `64.0`, clamped to each prefiller's
post-prefill output budget and the active decoders' minimum remaining budget),
amortized uniformly across the prefiller's uncached prompt tokens so total
credit sums to 1× regardless of chunking and chunk sizing stays smooth under
active decoder waiting age. The surplus is valued at intrinsic
`output_token_value`, avoiding amplification of low-rate fairness prices, and
vanishes when active decode capacity is already saturated or when a queued
prefiller cannot enter decode (`max_new_tokens == 1`).

Only decoding requests have a delivery coordinate or output-age cost. A request
whose prompt is unfinished has the separate
[first-output age value](#first-output-age). Normalized
service prices follow the entropy-dual update in `scheduling-utility.md`. When a
prefilling request's maximum feasible token rate changes between chunks (for
example from a faster intermediate `PREFILL` chunk to a slower
`TERMINAL_PREFILL` chunk or a short prompt tail), `ServicePrice::rebase`
rescales its stored token price by the rate ratio so its normalized GPU-time
share `p * m` stays continuous across prefill transitions. When the request
completes prompt consumption and enters decode, `ServicePrice::rebase_upward`
caps any upward feasible-rate jump (such as exiting a slow padded prefill tail
into speculative decode) so normalized decode priority cannot inflate above its
pre-transition share, then clears the tracked prefill rate while leaving
downward rate transitions into decode unchanged. Individually feasible prefill
service rates price each request from the prefill catalog and operation it can
execute (`PREFILL`, `TERMINAL_PREFILL`, or `SCORED_PREFILL`), excluding `MIXED`
durations for `prompt_logprobs` requests and for requests holding incomplete
deferred prefill state. Actual
service updates history; expected acceptance scores choices. Conditional
acceptance is estimated per request, started from the population mean when the
model reports no GPU confidence, and respects available proposals, grammar and stop
restrictions, output limits, and remaining context.

Let `T` be the graph duration in milliseconds and `A_i` the age of a decoding
request's last visible output. The reference interval `sigma_i` uses the fastest
batch-feasible delivery rate. For `K` delivery-bearing streams and a family of
`k` streams, choose the measured graph minimizing `T/min(batch_capacity,k)`;
then `sigma_i = K*T/min(batch_capacity,k)`. This corresponds to independent
uniform cohorts within each family and wall-time shares proportional to family
size. Prefill-only requests do not enlarge `K`. Multistage blocked streams use
an individual future-delivery reference.
For a ready inference graph, selection maximizes

```text
(sum of expected priced token and delivery service
 + sum over served decoders of c_i*sigma_i*(A_i+T)) / T
 - T/2 * sum over active decoders of c_i.
```

All values in one decision share a positive scaling factor to keep large prices
representable. `ScheduledPlan::selection_value_rate()` exposes the scaled score;
`selection_log_scale()` exposes the logarithm of that factor. An unknown duration
has an optimistic work score instead of a division by zero.

Every loaded physical batch capacity and selected verification width competes.
For a graph whose row budget does not constrain individual prefixes, duration
and excluded-stream waiting cost do not depend on cohort membership, so the best
cohort contains its highest additive lane values. Fixed host allocation retains
complete prefixes, shortened only by request limits; a constrained ragged graph
selects the highest-value cohort fitting both B and P. Adaptive ragged selection
evaluates cohort prefixes under three bounded orderings: total lane value,
pending-token delivery value, and value per target row. Each cohort is priced
using its resulting causal prefix allocation. This search does not enumerate
every possible cohort.

Selection is bounded to 64 request slots. Before ordinary selection, candidates for
the same graph kind, request cohort, and logical per-request prefixes discard any physical
shape whose capacities are all at least as large as an alternative, with at
least one strictly larger capacity. Mixed candidates also require the same prompt
row and logical prompt work. Speculative candidates also require the same
actual proposal depth. Timing estimates cannot make redundant padding preferable.
A batch-four candidate serving three requests competes with a batch-two
candidate serving two requests. Bounded cost-refresh probes are separate
from ordinary selection. Selection does not enumerate exponentially many
request subsets.

Each prefill capacity competes using the checkpoint selection loop's predicted
work, including optional cuts and their split and copy budgets
([checkpoint retention](#prerequisites-and-completion)), without quoting snapshot
storage. Estimates and quoted selections are cached separately within each
planning scope. Both paths reuse a stored selection when it contains any
non-anchor cut. Submission quotes storage for the winning prompt row. When no
quote fails, estimated and submitted work agree. Storage shortage can change
which cuts fit the work budget, so the estimate and quoted selection can differ
in either direction. If the quoted work differs from the winning estimate, an
ordinary prefill or mixed plan advances toward the quoted cut up to the catalog
maximum and uses the smallest catalog capacity covering that work, with duration
and value recomputed. Mixed plans resize only the prompt capacity among shapes
with the same batch capacity and decode width; decode lanes retain their token
counts. If a required lookup is unavailable, it retains the winning candidate
and clips work to that candidate's capacity. Refresh and discovery plans
retain their capacities and clip work to fit. Atomic image spans, feature windows,
and prompt length also restrict logical work. A graph with 64 useful prompt tokens
earns 64 prompt units and at most one output token, regardless of physical capacity.
Apart from the natural-fit restriction on unmeasured pure prefill graphs
described below, candidate scoring has no smallest-fitting-shape filter,
duration ceiling, forced oldest-request filter, or prefill deadline. Two terms
depend on how long a prompt has waited. With positive token fairness, occupied
device time raises the token-service price of a prompt that receives no service,
which can make a waiting prefill tail win at a first-output age price of zero.
The [first-output age value](#first-output-age) prices the wait directly.

When a prepared model registers `TERMINAL_PREFILL` graphs for a subset of
aligned prefill capacities, Helios infers the tail-protection window as the
largest ordinary `PREFILL` capacity absent from the terminal catalog. For
capacities present in the terminal catalog, Helios schedules `TERMINAL_PREFILL`
at prompt completion, checkpoint cuts, conditioned-window boundaries, and any
penultimate chunk leaving at most the tail-protection window, while earlier
chunks run `PREFILL`. Committing a non-terminal `PREFILL` chunk at a capacity
present in the terminal catalog marks the request as holding deferred
continuation state until a `TERMINAL_PREFILL` chunk completes. While deferred
state is active, the scheduler excludes the request from `MIXED` graphs and
suppresses checkpoint and early-retirement snapshot capture so incomplete
continuation state is never published. Checkpoint cut budgeting prices
non-terminal and terminal chunks using their separate measured durations with
sibling fallback when only one operation is measured.

With no active decoder, the age terms vanish. Fully occupied large prefill
graphs win when their useful value rate is highest. With decoding streams, a
smaller prefill can win near a throughput knee because it imposes less waiting.
Increasing a stream's output age raises its delivery value; it does not make
inefficient operations mandatory at a fixed deadline.

### First-output age

A request whose prompt is not fully consumed has no delivery clock. Its token
price alone lets a ready short prefill wait behind many generation rounds,
although the pause it imposes on the decoders is the same whenever it runs.
The first-output age value prices that wait. It is shared selector policy: it
reads no model identity, recipe, or contract field, and applies to `PREFILL`,
`TERMINAL_PREFILL`, `SCORED_PREFILL`, the prompt row of a mixed graph, and the
initialization, restore, vision, and intermediate snapshot graphs that precede
a prompt's first output.

- **Clock.** A resident request holds a first-output wait clock while its prompt
  is not fully consumed and it is not in terminal cleanup. Its age `A` runs from
  its wait-start timestamp to the queue's expected end. At admission, that
  timestamp starts at `arrival_ns` (or `max(arrival_ns, readmitted_output_ns)`
  for a readmitted request, where `readmitted_output_ns` is the last output
  publication timestamp carried across preemption or host-side forced reasoning
  close via `set_arrival`). While a non-terminal `PREFILL` frame is queued for
  the request, two-frame pipelining projects the wait start from that queued
  submission's expected finish time. When a prefill chunk completes without
  finishing the prompt, the wait-start timestamp advances to completion time
  unless the chunk was cut solely by a prompt checkpoint boundary and the whole
  interval (executed chunk plus remaining prompt tokens) fits in a single
  prefill graph of the catalog's largest prefill capacity for an unrestricted
  full-prompt prefill. Preserving the wait start across a single-graph
  checkpoint cut keeps the short post-cut tail from restarting at zero age and
  waiting behind another generation round. A request past its prompt keeps the
  decode clock above.
- **Reference.** `sigma` is the full batch-feasible delivery interval the
  request would face if it were decoding: with `K` streams holding a decode or
  first-output clock and `k` of them in the generation family or waiting for
  first output, the measured generation graph minimizing
  `T/min(feasible_batch,k)` across the active generation family (ordinary
  `Decode` when speculative widths are absent, otherwise `Speculative`) and
  declared `Mixed` graphs gives `sigma = K*T/min(feasible_batch,k)`. It
  does not depend on the request's prompt length or any queued prefill chunk.
  Under adaptive verification `feasible_batch` is `batch_capacity`; under a
  fixed speculative width, packed ragged graphs bound `feasible_batch` to
  `min(batch_capacity, tokens / length)` for the request's first-round
  verification length `length` (which accounts for the one token emitted when
  the prompt completes). Decoders keep the reference intervals above. A request
  without a measured generation graph has no term.
- **Value.** A graph of duration `T` that leaves an estimated `F` milliseconds
  of exclusive work before the request's first output adds
  `first_output_age_price * sigma * (A + T) * T / (T + F)` to that lane. `F` is
  zero for the graph that completes the prompt. In a two-graph sequence `T` is
  the sequence horizon, `F` is the work left after both graphs, and the lane
  earns the value once, in the following graph.
- **Remaining work.** `F` sums measured durations only: the prefill chunks from
  the graph's end to each estimated checkpoint cut and to the prompt end, one
  snapshot copy for each cut before the prompt end, the active window's
  remaining vision graphs, and the snapshot, restore, and vision graphs of each
  later conditioned window. A chunk ends at each cut and at the end of each of
  the request's conditioned windows, and the chunk that reaches one is priced as
  the terminal prefill graph where a terminal graph of its capacity exists.
  Where the rest of such an interval fits the largest capacity and the smallest
  capacity that covers it has a terminal graph, the rest is priced as terminal
  chunks, as dispatch requires. Elsewhere each chunk takes the capacity with the
  least time per consumed token, and a larger graph that consumes no more than a
  smaller one is skipped. Remaining-work estimation uses each graph family's own
  measured durations without ordinary/terminal sibling fallback: when a measured
  graph at or above the interval covers the remaining work, smaller unmeasured
  non-target capacities are skipped; when the covering target capacity itself is
  unmeasured, the remaining duration is unknown and the lane earns no
  first-output value. No duration is invented. The estimate is not a replay of
  dispatch: with a partly measured catalog it can be unknown where a measured
  route exists.
- **Activation.** The value applies while at least one resident request holds
  a decode delivery clock. Otherwise every lane's value is zero and the price
  does not enter the decision's common scale, so prompts without a decoder
  select the same graphs at any price.
- **Waiting cost.** The price is not added to the common waiting-cost sum
  `T/2 * sum c_i`, so it adds no common waiting penalty. It credits served
  lanes only, and it can change which capacity wins for a prompt.

Per millisecond the value is `first_output_age_price * sigma * (A + T) / (T + F)`,
wait plus service over remaining service, so a short prompt outranks a long one
of the same age and a long prompt's rank still rises while it waits. This is a
scheduling approximation like the multistage continuation index; the stationary
rate-utility result does not cover it. `first_output_age_price` defaults to
zero, which removes the term.

The term is implemented for every model. A price of 1 has been measured against
price 0 on one configuration: the signed
`deepseek-ai/DeepSeek-V4.1-Flash-1017@gb202-tp4-202611252109` core (`sm_120`,
32 request slots, 8,192-token prefill chunks, seven draft tokens with adaptive
verification at `--mtp-adaptive-verification-alpha 1.0`) served by `flare run`
on four NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition GPUs (97,887 MiB
each) with `--embedding-table-storage disk` (default 4 GiB host row cache and
resident scales, because the core's ~189 GiB Engram companion tables exceed
available host RAM headroom alongside four TP ranks) and
`--bypass-performance-check` (host Resizable BAR and P2P driver parameters were
unset). The benchmark used a plain directory containing three repository source
files (`helios/src/scheduler/sharing.rs`, `helios/src/scheduler/speculation.rs`,
and `helios/src/scheduler/valuation.rs`, totaling 24,235 bytes). Four fresh
`flare run` processes ran in `price 0, price 1, price 1, price 0` order with
identical settings otherwise (`single`, `burst`, and `sustained` over 30 s and
`closed` with 8 agents and chain length 8 over 60 s beside 16 background
streams, plus `cold` with 5 uncached prompts and 0 background streams over
30 s). Values pool both visits per price; `Baseline spread` is the range
between the two price-0 visits:

| Workload | Measure | Price 0 | Price 1 | Baseline spread |
|---|---|---|---|---|
| `closed` (8 agents beside 16 streams) | valid steps per minute | 127.0 | 244.0 | 2.0 |
| `closed` (8 agents beside 16 streams) | complete-call p95 | 2.787 s | 1.326 s | 0.017 s |
| `closed` (8 agents beside 16 streams) | TTFT p50 / p95 | 2.365 s / 2.520 s | 0.823 s / 1.009 s | 0.042 s (p95) |
| `closed` (8 agents beside 16 streams) | background output lost per valid step | 0.142 s | 0.126 s | 0.011 s |
| `closed` (8 agents beside 16 streams) | background tokens in two 60 s visits | 158,409 | 118,122 | 305 |
| `closed` (8 agents beside 16 streams) | background p95 gap | 71.5 ms | 100.9 ms | 0.6 ms |
| `single` (1 return beside 16 streams) | TTFT (visit 1 / visit 2) | 2.453 s / 2.458 s | 0.480 s / 0.508 s | 0.005 s |
| `single` (1 return beside 16 streams) | complete-call p95 | 3.281 s | 1.160 s | 0.232 s |
| `single` (1 return beside 16 streams) | background tokens in two 30 s visits | 107,118 | 107,678 | 1,250 |
| `single` (1 return beside 16 streams) | background p95 / p99 gap | 28.9 ms / 36.0 ms | 28.7 ms / 36.0 ms | 2.0 ms / 3.3 ms |
| `burst` (5 returns beside 16 streams) | TTFT p50 / p95 | 2.563 s / 3.100 s | 0.678 s / 1.073 s | 0.017 s (p95) |
| `burst` (5 returns beside 16 streams) | complete-call p95 | 3.534 s | 1.907 s | 0.178 s |
| `burst` (5 returns beside 16 streams) | background tokens in two 30 s visits | 106,501 | 100,860 | 1,073 |
| `burst` (5 returns beside 16 streams) | background p95 / p99 gap | 29.8 ms / 46.5 ms | 39.1 ms / 52.9 ms | 3.9 ms / 1.5 ms |
| `sustained` (1 long + 12 short returns beside 16 streams) | TTFT p50 / p95 | 2.978 s / 11.040 s | 0.735 s / 8.317 s | 0.125 s (p95) |
| `sustained` (1 long + 12 short returns beside 16 streams) | complete-call p95 | 12.161 s | 9.088 s | 0.012 s |
| `sustained` (1 long + 12 short returns beside 16 streams) | background tokens in two 30 s visits | 101,065 | 101,807 | 529 |
| `sustained` (1 long + 12 short returns beside 16 streams) | background p95 / p99 gap | 33.2 ms / 71.3 ms | 30.1 ms / 93.9 ms | 0.7 ms / 3.0 ms |
| `cold` (5 uncached prompts, 0 streams) | time until the last finished | 1.749 s | 1.606 s | 0.032 s |

Across all four visits, every pattern completed with zero invalid calls and
zero sampled preemptions (in `closed`, 254 of 256 attempted steps were valid at
price 0 with 2 unfinished at horizon cutoff, and 488 of 498 were valid at price
1 with 10 unfinished at horizon cutoff; latency percentiles are computed over
valid completed steps). In both visit orders, `closed` valid steps per minute
and complete-call p95, `single`/`burst`/`sustained` TTFT p95 and complete-call
p95, and `cold` finish time all improved by more than their baseline spread (on
`single`, after-admission wait dropped from 2.447 s in both price-0 visits to
0.473 s and 0.503 s at price 1; on `sustained`, the 26,289-token long append
completed in 9.154 s and 9.088 s vs 12.161 s and 12.173 s at price 0; `cold`
complete-call p50 improved by 0.037 s in pair 1 against a 0.082 s baseline
spread). Thirty-six of the 42 paired analyzer gate checks passed:

- `closed` passed 6 of 6 checks (`closed_loop_improves`, `step_cost_holds`, and
  `invalid_steps_hold` in both visit pairs). Under closed-loop agent load, a
  nonzero price lowers total background output and lengthens background gaps
  because the agents complete nearly twice as many steps (244 vs 127 per
  minute), while background output lost per valid step decreased (0.126 s vs
  0.142 s).
- `cold` passed 4 of 4 checks (`cold_prompts_hold` and `invalid_steps_hold` in
  both pairs).
- `single` passed 9 of 10 checks; `incumbent_gaps_hold` failed in pair 1 (p99
  gap 36.8 ms vs 36.7 ms 1.10x limit against visit 1's 33.3 ms baseline, where
  the second baseline visit measured 36.6 ms) and passed in pair 2 (p99 35.7 ms
  vs 36.6 ms baseline).
- `burst` passed 7 of 10 checks; `incumbent_gaps_hold` failed in both pairs
  (pair 1 p95 43.9 ms vs 30.2 ms and p99 55.0 ms vs 47.5 ms; pair 2 p95 29.9 ms
  vs 26.3 ms while p99 dropped to 39.9 ms vs 46.1 ms) and
  `incumbent_tokens_hold` failed in pair 1 (47,820 vs 53,787 tokens, -11.1%)
  and passed in pair 2 (53,040 vs 52,714 tokens, +0.6%).
- `sustained` passed 10 of 12 checks (`incumbent_tokens_hold`,
  `longest_stall_holds`, `returns_complete`, `long_return_completes`, and
  `invalid_steps_hold` passed in both pairs); `incumbent_gaps_hold` failed in
  both pairs because background p99 gap increased from 70.0 ms and 72.9 ms to
  93.5 ms and 94.2 ms, even though background p95 gap improved (30.3 ms and
  29.8 ms vs 32.9 ms and 33.6 ms) and total background tokens increased.

The price does not change admission. These measurements cover only price 1 vs
price 0 on the same build under disk-backed Engram serving with
`--bypass-performance-check`; RAM-backed Engram serving, other decoder counts
(including full-slot admission wait), partial-catalog non-terminal-prefill
cores, other model cores, and other GPU classes are not qualified and remain in
[`docs/TODO.txt`](TODO.txt). Because fixed-work background gap and token gates
did not all pass and broader qualification is pending, `first_output_age_price`
stays opt-in with default zero.

## Prerequisites and completion

Initialization, restore, vision execution, and intermediate snapshots enable
subsequent useful work. When a prerequisite immediately enables inference,
compare every pair of prepared prerequisite and following inference shapes.
Both cohorts are selected jointly. The first graph can also finish terminal
requests; the following graph can include already ready requests.

For fixed graph durations and capacities, lane values are additive. Enumerate
the number `k` of newly ready rows served by the following graph. Choose the
`k` largest such contributions, fill its remaining capacity with the largest
already ready contributions, and fill the prerequisite's remaining capacity with
the largest terminal-completion contributions. Sorted prefix sums give the best
choice over all `k` without enumerating request subsets. This solves the cohort
choice exactly for those two fixed shapes. At least one newly ready row must
participate in the following graph.

Score the sequence using total duration `T+F` and expected useful service,
with output ages resetting at the following graph's completion. Terminal
requests completed in the first graph stop accumulating age at time `T`.
Compare the productive first-stage prefix as well as the complete sequence.
Unused prerequisite capacity can advance additional rows at no extra physical
cost; equal value rates prefer advancing more requests.

The submitted plan retains the prerequisite's physical duration `T`; lookahead
time must not enter execution timing or cost learning. Only the first graph
executes before replanning. Setup never earns committed tokens.

For chains with more prerequisite stages before token production, an individual
continuation supplies value `V` in a further `F` milliseconds. Its cohort-ranking
contribution is `V*T/(T+F)`. Sum these contributions, divide by `T`, and apply
the cost of delaying active decoders. The continuation includes remaining image
operations. Unknown durations compare optimistically by useful value. A request
waiting for its first output also earns its
[first-output age value](#first-output-age) for the prerequisite, with all
remaining work through the first output as `F`.

A two-graph sequence serves only requests whose next graph is inference, and
where one exists it defines the prerequisite's candidate. A request that waits
for first output and needs a further prerequisite, such as a second image,
earns its age value in the standalone cohort alone. When the standalone cohort
holds such a request and the graph earns it a nonzero age value, the cohort
and the best sequence compete by value rate and the higher one defines the
candidate, so the request's rank still rises with its wait. Otherwise the
sequence defines it, including at price zero and for a graph of unknown
duration.

This is bounded lookahead, not an optimal schedule over all future execution
sequences. The fixed-pair cohort calculation is exact; longer multistage chains
use the individual continuation index. The stationary rate-utility result does
not establish optimality for those multistage decisions.

Image dependencies are grouped into whole-image windows bounded by prepared
feature storage. Vision prerequisites populate the active window; prefill stops
before the following window's first dependency. Atomic image spans remain within
one prefill chunk. A request spanning multiple windows reserves one private
snapshot row. At each window boundary, submitted work drains before snapshotting
the exact consumed state. Restore binds that state to a fresh request generation,
then the next window's vision graphs write compact feature offsets from zero.
The logical request retains its original prompt, seed, sampling settings, and
usage counters. Private window snapshots neither publish prefix-cache entries
nor require host caching. Snapshot and restore operations preserve
partial pages and every declared continuation history.

A terminal snapshot enables the visible response completion and frees the
request's execution resources. Terminal retirement has its own value and age
cost, independent of output-token and streaming-delivery prices. Its age starts
when validated completion identifies termination, or when preemption initiates
retirement. Queued work and final-token publication do not reset that clock.
Preemption retires a resident execution request without completing its response.

For snapshot duration `T`, terminal age `A`, and the snapshot family's
batch-feasible reference interval `sigma`, the lane contributes
`terminal_value + terminal_age_price * sigma * (A + T)`. Its age coefficient also
enters every candidate's common waiting cost. In a two-stage sequence, a terminal
row's age stops at its snapshot completion, including the saved waiting cost over
the remaining sequence. Nonterminal snapshots retain prerequisite utility.

Terminal work competes through the same value-per-time score, cohort selection,
and padding rules as inference. It has no priority override or admission-order
constraint. Unknown snapshot timings follow the discovery rules; no duration or
reference interval is invented. Snapshot execution earns no token or streaming
burst credit. Both balanced and throughput policies apply terminal value and
urgency. Successful snapshot completion and cache publication precede admission
of an immediate continuation after normal response completion. Error and
cancellation paths preserve fenced resource ownership regardless of utility.

## Duration estimates

Each prepared graph descriptor has one `estimated_duration_ns` field. Native
estimates start at zero, including descriptors supplied with a nonzero value.
Zero means indeterminate. Physical graph kind, batch capacity, token capacity,
proposal depth, mixed prefill capacity, and packed verification capacity identify
a cost entry; active row count does not change its identity.

Every selected complete speculative program enters the cost catalog with its
actual B/D/W/P. A smaller captured producer is a distinct physical program;
metadata must not relabel it as a deeper producer.

The first positive device observation sets the estimate. For non-prefill
graphs, further valid samples while fresh use the median of the last nine
replay observations, averaging the middle pair when fewer than nine samples give
an even count. For pure prefill graphs (`PREFILL`, `TERMINAL_PREFILL`, and
`SCORED_PREFILL`), samples are stratified across six fill-ratio and KV-context
depth buckets (`u <= 0.5` vs `u > 0.5` crossed with `< 4096`, `4096..32768`,
and `>= 32768` starting tokens), each retaining a nine-sample rolling median.
Predictions fit a three-parameter nonnegative linear model
`theta_0 + theta_1 * u + theta_2 * u * (start_position / 4096)` by exact
relative-error-weighted nonnegative least squares over populated stratum
medians; when only a narrow fill regime (spread `< 0.15`) has been observed,
queries above `u_max` apply a bounded constant-throughput upward floor
`t_at_umax * min(u / u_max, 4)` to the base term (before adding `theta_2 * h`)
so partial fills cannot discount full-chunk cost estimates or lock out a large
capacity after TTL reset. When a smaller prefill capacity has no deep-context observations
(`start_position >= 4096`), it borrows the per-token KV-context slope
`theta_2 / peer_capacity` from the largest fresh strictly larger peer of the
same graph kind so deep prompts do not drift down onto stale shallow smaller
capacities. An entry becomes stale after 30 seconds
without a valid observation. Its measured cost remains available for selection
and service-rate normalization. The first valid observation of a stale entry
replaces its estimate directly (clearing all prefill strata); elapsed time alone
never makes a measured graph unknown. When multiple packed speculative shapes
cover a `(batch, width)` lookup for service-rate normalization or continuation
pricing, Helios takes the minimum positive measured duration across matching
shapes and returns zero only when every matching shape is unmeasured.

The raw device observation is the maximum positive rank-local CUDA replay interval.
When the prepared graphs expose frame-owned readiness timestamps, the cost sample
subtracts exposed embedding-delivery delay after aggregating the ranks' intervals.
This covers RAM and disk delivery, including CPU mailbox coordination. Service
charges and reported throughput use the raw replay and wall durations.
Graph estimates use these GPU observations for both isolated and queued executions.
Host dispatch, completion delivery, and polling time do not enter a graph's cost.
Missing or zero device intervals neither change an estimate nor make it fresh.

Pure prefill exploration restricts unmeasured graphs (`PREFILL`,
`TERMINAL_PREFILL`, and `SCORED_PREFILL`) to the natural-fit capacity: the
smallest registered catalog capacity that achieves the maximum single-step
token work through the next checkpoint cut, atomic span, or prompt endpoint
(respecting terminal-completion requirements). Smaller unmeasured prefill
shapes do not preempt larger fitting graphs during cold discovery, and larger
padded unmeasured shapes that consume no additional tokens are excluded.
Measured prefill graphs of every capacity remain eligible according to their
observed costs and funded timing refresh.

An indeterminate candidate wins over a determinate candidate, then competes by
expected useful value. Equal values prefer shorter known time, more served
requests, less recently used requests, and smaller physical padding, in that
order. Unknown graphs require an empty
submission queue and completion feedback. A lone cold request consequently tries
its largest useful prefill or speculation extent without a solo-request rule.

Stale physical dispatches also require an empty queue and completion feedback,
while retaining their measured costs for ranking. Commit rechecks freshness
because a saved plan can outlive the estimate's freshness interval.

## Funded timing refresh

Ordinary valid completions earn `0.002 / 0.998` times their measured execution
duration, capped at 5 ms. For queued executions, credited time is the maximum
positive device interval; for isolated executions it is the larger of that
interval and wall time. Initial discovery earns no credit.

Full credit permits one stale alternative to displace the ordinary measured
winner. Feasible alternatives are ordered by the later of their last valid
observation and last attempted dispatch, then by ordinary useful-value ranking.
Attempts advance only on committed execution. Invalid timing does not make
the estimate fresh, and its isolated wall time pays for the attempt.
Ordinary winners update their costs through normal service without spending
refresh credit.

A funded speculative refresh executes one complete captured program. It pays
that program's actual duration once, including proposal and verification work.
Cancellation suppresses publication without inventing a timing observation.
Another episode requires full credit after the preceding episode closes.

For credited ordinary duration `O`, refresh duration `P`, and the actual duration
`D` of the current or last refresh episode:

```text
P <= 0.002 / 0.998 * O + D.
```

The allowance bounds aggregate expense with one nonpreemptible episode overrun;
it does not cap individual decode stalls. Funding the first refresh requires
2,495 ms of cumulative credited ordinary execution, accumulated across
idle-separated requests because idle intervals add neither credit nor ordinary
duration. When full credit carries across an idle gap longer than the freshness
lifetime, the first waking request can execute one refresh episode before
negative debt suppresses further probes.

## Funded acceptance learning

Ordinary completions also earn a separate `0.01 / 0.99` share of raw execution
time, capped at 5 ms. Full credit permits an acceptance probe that offers a
request at least one depth beyond the ordinary choice, can beat the ordinary
choice under its optimistic yield estimate, and leaves future output in which
to use the observation. Candidates rank by optimistic score improvement per
physical execution time. Timing refresh takes precedence; only one probe
episode can be active. Equal gains prefer the least-informed added prefix,
then the shorter execution and smaller physical geometry.
Fixed-width execution does not probe acceptance.

An acceptance episode pays one complete graph interval, including readiness
stalls. Forecast observations stop at each lane's frozen `min(D + 1, W)`
ceiling. Timing and acceptance ledgers never charge the same execution. An
already-started episode can incur debt; another episode waits for full credit.
For ordinary duration `O`, acceptance-probe duration `P`, and one episode's
actual duration `D`, the bound is `P <= 0.01 / 0.99 * O + D`. Initial cost
discovery is accounted separately. Both timing-refresh and acceptance-learning
ledgers retain bounded earned credit (`<= 5 ms`) and negative debt across idle,
while abort discards positive credit and preserves debt. Cost-model estimates
are median replay durations corrected for measured readiness stalls; exploration
budgets use raw physical time.
`flare_scheduler_execution_nanoseconds_total` and
`flare_scheduler_executions_total` expose ordinary, discovery, timing-refresh,
and acceptance-learning execution separately.

## Service accounting and publication

`commit` records resident runnable handles and generations, with token and
delivery normalizers from the applicable measured catalog. Requests admitted
after dispatch and requests waiting for external restoration are outside that
interval's participant set. A cancelled handle cannot charge a later request
reusing its slot.

`complete` validates every lane before updating graph costs, acceptance, service
prices, or committed state. Useful service comes from differences against
committed counters, never counters saved before earlier queued work completed.
Each successful frame with a positive device interval contributes one measured
interval to service history: the maximum rank-local device interval for a
queued frame, and the larger of that interval and the host wall interval from
dispatch through observed completion for an isolated frame. Unselected
participants receive zero service over that interval.
Accounting changes do not invalidate unrelated immutable plans.

Completion initially records zero deliveries. The first successful visible
publication for the same fence replaces that interval's delivery update with one
served delivery; subsequent tokens in the burst do not change the count. Stop
buffering and output parsing can postpone visible output. A publication must be
reported before processing another completion, so the correction never rewinds
through later service observations. Output age uses the actual host publication
time independently of device service accounting.

A first published burst initializes a missing delivery history to one delivery
over its measured frame duration. Token and delivery prices are stored in
physical service units. Phase transitions, acceptance updates, and timing
normalizer changes preserve those prices until actual service changes them.

## Planning and the execution queue

```rust
fn advance_to(&mut self, now_ns: u64) -> Result<()>;
fn plan(&self) -> Option<ScheduledPlan>;
fn commit(&mut self, plan: &ScheduledPlan, fence: Fence) -> Result<()>;
fn complete(&mut self, fence: Fence, records: &[CompletionRecord],
            timing: ExecutionTiming) -> Result<Vec<GeneratedToken>>;
fn published_output(&mut self, handle: RequestHandle, fence: Fence) -> Result<()>;
```

A speculative program with D > 0 whose target rows the device allocates must
complete through `complete_packed_round`, which also takes its confidence
sidecar. The `complete_with_survival` and `complete_packed_round_with_survival`
variants add the `completion_speculative_survival` rows.

A plan freezes physical shape, logical lane work, request epochs, estimated
execution duration, and selection score. Commit checks ownership, epochs,
resource availability, and feedback dependencies without rerunning selection.
Cancellation stops further selection immediately; pages and state slots remain
owned through their last submitted fence.

The transport has two frame slots. Ordinary decode, complete speculative
generation, and consecutive nonterminal `PREFILL` chunks may occupy both when
they neither reach prompt completion or a conditioned-window limit nor arm or
land on a checkpoint cut. Terminal prefill (`TERMINAL_PREFILL`), scored prefill,
mixed execution, resume, vision, and state operations drain the window. Unknown
or stale costs, grammar, copy-only proposals, host-fed pending tokens or
committed cursors, history inputs, and phase transitions also require completion
feedback. Dependency checks apply to the actual selected program. A finishing
prefill exposes its decoder and checkpoint operation only after completion.

Checkpoint retention uses the exact token endpoints supplied by the native
frontend. Zero snapshot capacity disables all checkpoint cuts. Otherwise, the last
eligible completed message is a best-effort conversation anchor, falling back to
the prompt end when no message is eligible or when
`scheduler_checkpoint_extra_work_fraction` is zero and splitting prefill at an
interior message boundary would add predicted prefill work. Earlier
messages are considered in reverse order, followed by a distinct prompt end.
Additional prefill splits and snapshot copies must fit a request-local allowance
of `scheduler_checkpoint_extra_work_fraction` times estimated uncached prefill
work, defaulting to 0.05. Prefill predictions use measured costs, including stale
estimates retained for dispatch ranking. Pricing skips unmeasured capacities
that consume no additional tokens over a smaller capacity, and unmeasured
capacities other than the chunk's pricing capacity: the smallest catalog
capacity covering the tokens remaining before the chunk's limit, falling back
to the largest catalog capacity when none does. Pure prefill dispatch discovers
only the natural-fit capacity, and an atomic span can make the natural fit
smaller than the pricing capacity. An unmeasured pricing capacity that consumes
additional tokens leaves the prefill cost unknown. Unknown prefill costs and
unknown or stale snapshot-copy costs disable extras while preserving the
selected anchor; when the fraction is zero, unknown prefill costs fall back from
an interior message boundary to the prompt-end anchor. Productive completed
decode earns the same fraction of measured time for a distinct terminal capture.
There is no fixed capture count or concurrency-based snapshot share.

An extra prefill cut is selected only with an obtainable snapshot destination.
If its cost expires after dispatch, its copy can be skipped after the split has
already executed. A row guarded for the later anchor protects it from earlier
optional captures; mandatory execution
may revoke an unused guard. Armed destinations and in-flight copies retain their
rows through GPU completion and cancellation. The alias-aware global allocator
uses demand recency, checkpoint role, and endpoint length to compare eligible
victims; optional `Endpoint` captures additionally bound cumulative
age-discounted protected victim cost (`leaf_tokens / (1 + age)` for
higher-role/root leaves and role-destroying compactions) by their marginal token
gain beyond their resident parent, while leaving role-preserving single-child
compactions and older non-root `Endpoint` leaves eligible at zero protected
cost. Early finish under page pressure may
reclaim storage directly for the decoder state. See
[complete-state checkpoint ownership](core-design.md#exact-endpoint-capture)
for publication, preemption accounting, and retention rules.

Feedback-dependent candidates remain visible while ordinary work is queued.
Selection uses projected prices and ages at the queue's expected end. When the
final winner requires an empty window, the scheduler submits nothing until
queued work drains, then replans. Lower-value queueable work cannot displace that
winner merely because it is immediately submit-ready. This gate also applies to
discovery and probe selections.

There is no millisecond cap on either a frame or the sum of queued frames.
Expected finish times provide the planning start time of an appended frame. An
overrun suspends further queueing until completion supplies feedback; it does
not make that graph ineligible in later decisions.

At submission, the scheduler freezes each queued generation program's expected
token and delivery service. Selection projects that service into copies of
request prices at the queue's expected end. A request with a queued expected
delivery has projected age measured from that expected delivery, rather than
from its preceding observed publication. Observed service history changes only
from validated completions, and visible output age resets only when output is
actually published. Projection never publishes tokens or commits sampled state.

A queued speculative lane can advance by at most `min(lane ceiling, P)` tokens.
Output limits and continuation positions account for that bound. Page reservations
cover the full execution ceiling and declared draft storage, and stay
pinned through the lane's last submitted fence.

## Policy preferences

`PolicyConfig` can be supplied before admission through `configure_policy`.
Defaults specify these preferences:

| Field | Default | Meaning |
|---|---:|---|
| `output_token_value` | 64 | Prompt-value units per output token |
| `token_fairness` | 16 | Token-rate log-utility coefficient, value/ms |
| `delivery_fairness` | 4 | Delivery-rate log-utility coefficient, value/ms |
| `decode_age_price` | 0.1 | Linear output-age cost coefficient, value/ms² |
| `terminal_value` | 256 | Value per terminal retirement, in prompt-token units |
| `terminal_age_price` | 1 | Linear terminal-wait cost coefficient, value/ms² |
| `first_output_age_price` | 0 | Linear cost coefficient for waiting for first output beside a decoding request, value/ms² |
| `adaptation_ms` | 100 | Service-price adaptation time |
| `estimate_ttl_ns` | 30,000,000,000 | Timing freshness interval |
| `adaptive_verification_alpha` | 1 | Exponent on prefix-survival estimates in speculative selection scores |
| `coalescing_horizon_tokens` | 64 | Output-token horizon for decode-batch coalescing bonus on queued prefills |

These weights express a throughput/cadence tradeoff. They are not graph timing
measurements or latency guarantees. Setting fairness or age coefficients to zero
removes the corresponding preference; intrinsic throughput alone does not ensure
starvation freedom. `flare run` defaults to `--scheduler-policy balanced`,
which uses these coefficients. `--scheduler-policy throughput` retains token
fairness and output-token value while setting delivery fairness, decode-age
price, and first-output age price to zero. It favors token throughput and can
select longer output bursts.
It changes scheduling preferences without changing captured capacities or
sampling policy. `--scheduler-terminal-value` and `--scheduler-terminal-age-price`
override the terminal coefficients after preset selection. Values must be finite
and nonnegative; zero disables the corresponding preference. Disabling both
removes terminal service value under throughput policy.
`--scheduler-first-output-age-price` overrides the first-output age price the
same way. These coefficients are preferences, not latency bounds. `--mtp-adaptive-verification-alpha` sets
`adaptive_verification_alpha`; it must be finite and greater than zero, and
[the CLI design](cli-design.md) describes its effect.

## Mixed execution contract

A mixed graph declares `batch_capacity` total physical request rows,
`token_capacity` decode verification positions per row, and `prefill_capacity`
prompt tokens. The batch capacity is an integer from 2 through `request_slots`
(at most 64), enumerated from the loaded core metadata; decode
width is 1 through the core's completion token capacity, which is eight when
the core declares none; prompt capacity is positive and aligned to 64. Other graph
families set `prefill_capacity` to zero. Core selection retains the explicit
`speculation_enabled` variant matching the loaded decode mode, including width
one with draft-state maintenance enabled. Fixed-width limits apply to mixed and
separate speculative graphs alike.

At most one active row performs prefill. `prefill_row`, an `int32[1]` input,
identifies its index in the dense active lane list; -1 means no prompt row.
`ScheduledStep::mixed` carries that role and the selected decode mode. Every row
has a logical query length. Packed token offsets are prefix sums of those
lengths, independent of physical slot IDs. Prompt tokens, positions, and image
metadata are uploaded at the prompt row's packed offset; decoder pending tokens
and proposals follow the model's captured input contract. Inactive rows and
unused token capacity must perform no state mutation. The maximum packed extent
is `prefill_capacity + (batch_capacity - 1) * token_capacity`; prompt capacity
is at least decode width, so a decode-only population also fits.

For each shape, selection compares the best decode-only cohort with the best
prompt row plus the highest-value decoders fitting the remaining row capacity.
A prompt-only population is legal. Every comparison uses the same useful value
per full graph duration; padding earns no value. Duration estimates are keyed
by graph kind, physical batch, decode width, and prompt capacity. Mixed shapes
also participate in service-rate references and prerequisite lookahead. For a
prerequisite followed by mixed inference, the prompt can be absent, already
ready, or enabled by the prerequisite. Each case leaves an exact two-stage
capacity problem for the decode and terminal rows.

Completion validates and updates each row by its phase. A prompt row commits
its full scheduled prompt extent and can publish one first output token; a
speculative row commits the accepted prefix. Prompt checkpoints, acceptance
learning, publication prices, cancellation generations, and fenced page
retirement follow the same contracts as in separate graphs. Mixed submissions require completion
feedback before another graph is queued. State-row reservation covers the
maximum verification width across separate and mixed catalogs.

A captured mixed forward must share the packed target execution across phases
and include proposals, accepted-state commit, output projection, collectives,
and sampling. Width one uses decode attention and direct updates while retaining
the draft context required by its selected mode. Recurrent-state rollback and
prompt absorption belong in the prepared model implementation. Helios executes
only supplied captures; it does not synthesize a mixed graph from serial prefills
and decodes.

Qwen shares target projections, hyperconnections, expert execution, and the
vocabulary projection across packed prompt and verification tokens. QSA consumes
per-row phase metadata. GDN and PLE gather their projected operands into fixed
prompt and decode workspaces for phase-specific convolution and recurrent-state
updates, then return the results to the packed target layout. Prompt consumption,
accepted verification prefixes, and draft-context absorption retain separate
state updates. Completion publication combines their disjoint physical slots.
Prompt image features use the prompt's packed offset. Workspaces are shared
across serial graph variants and allocated before capture.

Qwen allocates sampling, target-distribution, proposal, verification, and MTP
feedback buffers at the largest prepared capacity. Each variant binds contiguous
views of those typed buffers before compilation. Sequential proposal positions
reuse one workspace after copying their probabilities into the round's draft
probability buffer. Target probabilities, saved draft probabilities, verification
operands, and prompt residuals remain disjoint while simultaneously live. MTP
feedback rows and raw-cache backups are shared across serialized calls. Persistent
request state and overlapping b12x operations retain separate storage.

`ignition/components/capacity.py::mixed_shapes` bounds the joint catalog before
tuning and compilation when `--mixed-prefill` is enabled. Each batch bucket of at
least two rows has every prompt bucket at verification width one and one prompt
bucket for each wider width within the target-token envelope.
The latter bucket minimizes `max(P / P_min, P_max / P)`, balancing the worst
multiplicative distance to short and long prompt chunks; ties choose the smaller
bucket. The prompt bucket limits the prompt/depth combinations; the target-token
envelope limits the batch/depth combinations. Graph durations measured by Helios determine which
captured alternatives execute.

For each mixed batch bucket, speculative capture adds every prompt bucket at
width one and one graph per eligible wider width. Ordinary execution adds every
prompt bucket at width one without draft-state updates. Qwen concurrency four,
4096-token chunks, five draft tokens, and the default token capacity six add 22
speculative and 20 ordinary mixed graphs. Adaptive
speculative width one preserves draft state; loading with zero drafts selects
the ordinary catalog. Planning reports the same catalog used by preparation and
includes its maximum packed token extent in capture headroom.

## Verification

`helios/src/scheduler/policy_tests.rs` exercises the production selector with
measured synthetic catalogs: one, two, and sixteen long prefills; fitting and
padded tails; high- and low-acceptance speculation; heterogeneous cohorts;
padded batch capacities; long decode pairs; prefill/decode contention; graph
expiry and recovery; and output gaps. The first-output tests in
`helios/src/scheduler/first_output_tests.rs` cover prefill, checkpoint-cut wait
preservation, two-frame pipelined prefill wait projection, prerequisites,
readmission, and selection with the price disabled. On a fully measured
synthetic text catalog, remaining-work estimates after Init stay within 10% of
the summed estimates for dispatched graphs in the tested 9,000- to 60,000-token
cases. This comparison uses estimated graph times throughout. Mixed tests compare every legal cohort
against exhaustive useful-work/time enumeration, exercise fitting prompt tails,
ordinary and speculative decode rows, malformed completions, independent shape
expiry, and concurrent prompt/decode workloads. Native input tests check packed
prompt offsets, one query-length upload, row sampling masks, and role validation.
Scheduler lifecycle tests separately
exercise prescribed cache and resource transitions without assuming those
operations always outrank another runnable request. Run the scheduler and
runtime phase tests without a GPU:

```sh
cargo test --manifest-path helios/Cargo.toml --features server --lib scheduler::
cargo test --manifest-path helios/Cargo.toml --features server --lib \
  server::runtime::phase_tests::
```

Five- and sixteen-request startup traces cover zero, three, and seven accepted
drafts, with both untrained and preseeded acceptance histories. On the measured
synthetic catalog, each 64-token prompt must deliver its first output within
100 ms, subsequent gaps stay below 150 ms, and another hundred rounds give every
stream progress with a spread of at most one eight-token burst. A separate test
varies snapshot cost to check that enabling a shared decode batch wins only
when the complete sequence has sufficient value per time.

The runtime phase tests cover actual worker completion, publication, stop
buffering, and input packing. `tests/server/test_scheduler.py` exercises an idle
native HTTP service with four request slots and a 4096-token prefill capacity.
It checks complete responses for concurrent long prompts, two and four decode
streams, a long prompt arriving during decode, short/long prompt contention,
and cancellation followed by slot reuse. Run it for ordinary, fixed-width, and
adaptive speculative execution:

```sh
FLARE_RUN_CUDA_TESTS=1 FLARE_SCHEDULER_TEST_URL=http://127.0.0.1:18131 \
  .venv/bin/python -m pytest -q -s tests/server/test_scheduler.py
```

The HTTP tests print actual prompt/output token counts, client SSE arrival
gaps, and server graph-counter deltas. SSE arrival gaps are not GPU execution
times or per-token latencies. Mixed capture correctness requires cores that
contain mixed model forwards. Synthetic scheduler traces do not establish GPU
throughput.

### Returning-agent qualification

`scripts/benchmark_ready_prefill.py` measures returning agent steps beside
background streams through `flare run`, and `scripts/analyze_ready_prefill.py`
compares two scheduler configurations from its output. Start a fresh `flare run`
process for each visit on an isolated port (18612 by default) with identical
hardware and launch settings apart from the scheduler flag under test, for
example:

```sh
flare-cli/target/release/flare run CORE --port 18612 \
    --scheduler-first-output-age-price 1
```

The benchmark takes its tool results from the directory that `--corpus` names,
supporting two modes:

- If `manifest.json` exists in that directory, each listed entry carries a
  `group`, a `fixture` path inside the directory, and a SHA-256 digest. The
  benchmark verifies every `coding`-group digest, decodes UTF-8, and requires
  at least two coding files.
- Otherwise, the benchmark loads direct non-hidden regular files in sorted
  filename order (ignoring dotfiles and subdirectories), requires at least two
  files, and rejects empty or non-UTF-8 files with `ValueError`.

Measured values depend on the supplied corpus; the recorded visits above used
three Rust source files copied from `helios/src/scheduler/`.

With a corpus in `CORPUS`, this command measures one five-return burst beside
16 background streams and writes client events to standard output. Save the
output as `burst-20-16.jsonl` in the visit directory. Pass `--model` when the
served core advertises a model name other than `DeepSeek-V4.1-Flash`, and
`--port` when `flare run` listens on a port other than `18612`.

```sh
python3 scripts/benchmark_ready_prefill.py \
    --corpus CORPUS --model DeepSeek-V4.1-Flash --port 18612 \
    --pattern burst --rep 20 --decoders 16 --horizon 30 \
    --phase-samples burst-20-16.phases
```

Every pattern observes a fixed horizon of `--horizon` seconds, 30 by default,
from the first measured request. The background streams run to the end of the
horizon in every visit, and a measured request still in flight there is cut
and recorded as unfinished. Incumbent measures therefore do not depend on when
the measured requests finish. `--decoders` takes any count from 0 to `--slots`,
the request slots of the served core, 32 by default.

- `single` and `burst` alternate short calls and reasoning turns.
- `paired` repeats the same short task with separate session prefixes.
- `sustained` puts a long append ahead of twelve short arrivals.
- `closed` runs `--agents` agents for the horizon. Each waits for a complete
  call and `--tool-delay` before returning its next tool result. A session ends
  after `--chain` results or an invalid call. With `--context-chars N`, agents
  prime their contexts with N corpus characters before the background streams
  start, post their first result at the horizon start, and stop when the primed
  session ends. Set `--chain` above the expected steps per agent for a
  full-horizon run. `--result-chars N` sets each result's corpus excerpt length
  in characters; the default uses the first 600 characters of the second file.
- `cold` posts `--agents` uncached prompts together, one of them long, with no
  background stream.
- `full` requires `--decoders` equal to `--slots`. Its background requests end
  at `--incumbent-tokens` output tokens and are not resubmitted, so the single
  return is the only request waiting for a slot.

In the first four patterns each session must complete the requested read and
submit the correct identifier to the record tool; a closed-loop step must call
the tool and argument that its tool result names. A session whose priming call
is invalid counts as one attempted, invalid step. The benchmark records actual
cached and generated tokens and timestamps each visible SSE event.
`--phase-samples` samples the admission, pending-request, preemption, and graph
counters every `--sample-interval` seconds, 0.01 by default. Use the same repeat
numbers and decoder counts for every policy. Alternate visits and repeat in
reverse order.

`python3 scripts/analyze_ready_prefill.py --baseline stock1 stock2 --variant price1 price2`
pairs each baseline visit with one variant visit. Visit directories must
contain the corresponding workload files, with the counter samples beside each
client file under the same stem. For each workload it reports:

- attempted, valid, invalid, and unfinished steps, valid steps per minute of
  horizon, and the median and p95 of complete-call time and time to first token
  over valid steps;
- the nearest-rank p50 of the cached, uncached prompt, and completion tokens of
  the valid steps, as the service's usage reports them (the generated length is
  the model's and is not controlled);
- for a closed loop beside background streams, the background output lost per
  valid step, in seconds;
- incumbent tokens over the horizon, the p95, p99, and longest visible gap, and
  the count of gaps longer than twice the median gap in the two seconds before
  the horizon. Visible events of one stream less than 2 ms apart are one
  delivery, so a gap is the interval between two deliveries. A gap is clipped to
  the horizon; a resubmitted background lane counts its in-horizon wait from
  repost to first visible delivery, and a stream silent until horizon cutoff or
  normal completion contributes the time since its last delivery;
- a sampled, process-wide estimate of the mean time to admission, computed as
  the horizon-clipped integral of `flare_pending_requests` (when every sample
  from the pre-start baseline through the last in-horizon sample reports that
  gauge) divided by the delta of `flare_requests_admitted_total` across those
  endpoints. Both are process-wide; no per-request admission record exists. For
  a single measured request with no subsequent background repost or priming
  request within the horizon, it also reports the time before admission (taken
  at the first increment of the admission counter after the request is posted
  and within the horizon) and the time from admission to first token (when the
  first token arrives within the horizon). Workload-wide sampled `preemptions`
  (summed across each repeat's covered pre-start through last in-horizon
  samples) is reported only when every repeat in the workload has `.phases`
  telemetry and reports `flare_preemptions_total` at both endpoints, omitting
  the sum when any repeat lacks that telemetry;
- for requests that all finished, the time from the first post until the last
  had completed;
- `baseline_spread`, the largest difference of each measure between the
  baseline visits; `--baseline` alone reports it. The criteria below use it as
  their margin. It is the range of the visits given: with two visits it can be
  zero, and two or three visits give no calibrated bound on the variation
  between visits.

`gate` holds one entry per visit pair. For workloads whose measured requests
are a fixed amount of work (`single`, `burst`, `paired`, `sustained`, `full`)
beside background streams, `incumbent_tokens_hold` allows a 5% loss,
`incumbent_gaps_hold` a 10% increase of the p95 and p99 gaps, and
`longest_stall_holds` an increase of the longest gap by 100 ms or 25%,
whichever is larger. A closed loop is judged differently, because a policy that
finishes steps sooner completes more of them and every completed step takes
output from the background streams. `closed_loop_improves` requires valid steps
per minute and complete-call p95 to improve by more than their spread. A
variant visit that completes no valid step fails it when its baseline visit
completes at least one, with or without a spread. `step_cost_holds` requires
the background output lost per valid step to exceed the baseline's by at most
its spread; that cost is the horizon minus the background tokens divided by
their rate in the two seconds before it, divided by the valid steps. It sets no
floor on the background streams' total output, which can fall while this
criterion holds. `long_return_completes` matches repeats by repeat key and
requires the long return of `sustained` to be valid within twice its baseline
time, and `cold_prompts_hold` requires all cold prompts to finish within 2% of
the baseline. Before gating, `analyze_ready_prefill.py` checks that `closed`
and `cold` visits match recorded `window.agents` counts per repeat; for `cold`,
when `window.agents` is recorded every visit must contain all
`{repeat}-cold-0..agents-1` prompts, while older logs without `window.agents`
must contain contiguous `0..N-1` prompt keys and matching prompt counts across
visits. `invalid_steps_hold` requires invalid steps to exceed the
baseline's by at most their spread. `returns_complete` requires a fixed-work
visit to finish at least as many valid calls as its baseline visit. A step is a
posted tool result, or a completed invalid priming call; a priming call cut at
the horizon is not a step, and neither is a request posted after the horizon
ended. A step is unfinished when its stream was cut at the horizon or was read
to its end after the recorded end of the horizon. The horizon ends on its own
clock: a workload that spaces its posts stops posting when it ends. In a closed
loop, unfinished steps are reported and not limited: they are the requests in
flight when the horizon ends, at most one for each concurrent session. A
criterion holds for a policy only when it holds in every visit pair.

`tests/test_ready_prefill_benchmark.py` runs the benchmark patterns and the
analysis against a local stand-in for the chat endpoint.
