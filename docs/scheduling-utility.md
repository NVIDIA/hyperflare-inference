# Ongoing service utility and decode-age continuation

[`scripts/scheduling_sim/utility.py`](../scripts/scheduling_sim/utility.py)
implements a known-cost scheduling experiment for ongoing requests. It combines
intrinsic useful work, proportional-fair service prices, and a continuation
value for output age. The corresponding Rust arithmetic and fixed-shape cohort
selection are in
[`helios/src/scheduler/utility.rs`](../helios/src/scheduler/utility.rs).
Native completion and publication update these service prices through
[`helios/src/scheduler/service.rs`](../helios/src/scheduler/service.rs).
Native dispatch uses these prices and the decode-age score in
[`helios/src/scheduler/policy.rs`](../helios/src/scheduler/policy.rs).
Helios implements the service-weighted price update; the exponential and
cumulative rate histories below are simulator-only alternatives.
The native catalog holds separate prefill and decode graphs and, in cores
exported with mixed capture, mixed prefill/decode graphs;
[the native design](scheduling-runtime-design.md) lists every graph family.

The model has one nonpreemptible graph in flight. Prepared shape costs are fixed,
positive, and supplied. Acceptance probabilities are conditional on accepting
the preceding prefix. Output limits are observable; actual EOS is hidden.
Arrival, departure, and phase transitions are simulated, but the stationary
allocation results below assume a frozen set of backlogged requests.

## Progress and delivery are different services

Let `x_i` be request `i`'s useful-token rate, counting consumed prompt tokens and
emitted output tokens. Let `s_i in (0, 1]` be its served delivery-time share
while decoding: the fraction of wall time spent in rounds that deliver visible
output to stream `i`. A served decode round of duration `T` that emits eight
tokens earns eight output units and `T` milliseconds of served delivery time
(rate `1`); an excluded round of duration `T` earns zero delivery time
(rate `0`). Rejected drafts, padding, and inactive rows earn neither service.
An unfinished prefill chunk earns prompt progress and no delivery share.

The stationary rate utility is

```text
F = intrinsic useful work per millisecond
    + sum_i f_i log(x_i / m_i)
    + sum_{i in decode} g_i log(s_i).
```

Intrinsic work is `sum_i w_i(P_i + beta D_i)`. The constant `m_i` is the
maximum individually feasible token rate from the catalog; it normalizes the
token logarithm without setting intrinsic token values. Delivery share `s_i` is
dimensionless with maximum rate `1`. Holding the catalog fixed, normalizations
only add constants to `F`.

`beta` prices an output token relative to a prompt token. `f_i` and `g_i` price
token-rate fairness and served delivery-share fairness in value units per
millisecond. The experiment uses `f_i = w_i * token_fairness` and
`g_i = w_i * delivery_fairness`. A zero coefficient disables its utility term.

The gradient prices are

```text
prompt price_i = w_i + f_i / x_i
output price_i = w_i * beta + f_i / x_i
delivery price_i = g_i / s_i.
```

In candidate scoring over a round of duration `T`, a served decoder earns
`delivery price_i * T`, which divides by `T` to a constant `+g_i / s_i`
independent of `T`, while an excluded decoder earns zero. Delivery fairness
therefore prioritizes skipped or underserved decoders against competing work
without penalizing longer, higher-throughput speculative rounds when no stream
is excluded. Summing these prices times expected service and dividing by
expected graph time gives the supporting-direction calculation for `F`. Decode
value remains in the calculation; it does not cancel as it does in a finite
episode where every request must finish and collect a fixed total reward.

Gradient scheduling with averaged rates has an asymptotic foundation for fixed
service slots and sufficiently slow adaptation. See
[Stolyar's gradient scheduling analysis](https://stolyar.ise.illinois.edu/pfgen_or.pdf).
The simulator uses variable-duration graph rounds. Its finite adaptation window,
phase transitions, and age continuation require additional validation; the
fixed-slot result is not a proof for the combined dispatch policy.

## Exponential and cumulative rate references

For an execution lasting `T`, update the normalized token-rate history with
actual consumed and emitted tokens `Y_i`:

```text
r_i <- exp(-T/tau) * r_i
       + (1 - exp(-T/tau)) * Y_i / (m_i * T).
```

Delivery history uses the same update with `Y_i` equal to `T` when stream `i`
publishes visible output during the interval and `0` otherwise, with normalizer
`1`. This estimator tracks served-time share across the occupied interval;
output-age accounting still places delivery at completion.
Equal-rate intervals compose consistently when split into different launch
durations. A launch-count EMA would not have that property.

New token histories start at `1 / active_request_count`. Changing the normalizer
from `m` to `m'` rescales a stored fraction by `m/m'`, preserving the physical
service rate and its marginal price. This includes the prefill-to-decode
transition, changes in speculative acceptance, and timing updates. Changing a
normalization constant inside a logarithm must not itself reprice a token.

The first visible output initializes delivery history to served share `1`. A
request already decoding without an observed delivery starts from the
batch-feasible served share defined below.
Token and delivery histories then persist until the request departs.

The implementation stores logarithms of rate fractions. An unserved interval
decreases log rate by `T/tau`, so long stalls remain representable. All candidate
values share a positive scaling factor to avoid overflowing their reciprocal
rate prices. Traces record the scaled `selection_score` and its
`selection_log_scale`; comparisons use a common scale for the whole decision.

`tau` controls history, not graph eligibility. Every legal graph remains a
candidate regardless of whether its duration exceeds `tau`.

`--rate-history cumulative` instead keeps the time-weighted mean of all observed
normalized service, initialized with `tau` milliseconds of prior service at
fraction `1/n`. Its reciprocal grows linearly during a long unserved interval.
It retains lifetime history, including across changes in the active set.

## Service-weighted prices

`--rate-history service` implements entropy mirror descent on the rate-utility
dual. It is also the price update implemented by Rust `ServicePrice`.
Let `u_i` be normalized service rate and `q_i` its price. Suppressing constants
from logarithm normalization, the dual objective for a frozen service region is

```text
G(q) = max_{feasible u} [intrinsic value rate(u) + sum_i q_i*u_i]
       + sum_i f_i * (log(f_i/q_i) - 1).
```

The maximizing service vector gives a subgradient
`g_i = u_i - f_i/q_i`. Coordinates with zero fairness coefficient are omitted.
Using the entropy mirror map gives the continuous price flow

```text
dq_i/dt = -q_i*g_i/tau = (f_i - q_i*u_i)/tau.
```

For any dual optimum `q*`, the nonnegative relative entropy

```text
B(q*,q) = sum_i [q*_i log(q*_i/q_i) - q*_i + q_i]
```

satisfies `dB/dt = -(q-q*) dot g / tau <= -(G(q)-G(q*))/tau` along the flow.
This provides a common optimization basis for the price update and graph
selection; an arbitrary time-since-service multiplier is unnecessary.

A nonpreemptible graph holds its selected service rates through its duration.
For observed normalized service rate `u`, the price update integrates the flow
for that held action exactly:

```text
q' = q*exp(-u*T/tau) + (f/u)*(1-exp(-u*T/tau)),   u > 0
q' = q + f*T/tau,                              u = 0.
```

The scheduler uses actual service for this update. Selection uses expected
accepted tokens. Output volume and delivery count remain separate coordinates.
The initial token price is `f*n`, corresponding to normalized rate `1/n`.
Rust stores the physical marginal price `p=q/m`, divided by its coefficient,
as `log(p/f)`. For physical service rate `y`, its equivalent update is

```text
dp/dt = (f - p*y)/(m*tau).
```

The normalizer controls adaptation speed but cannot change `p` without an
observed service interval. Python stores the normalized fraction and rebases it
when `m` changes, preserving the same physical price.

An unserved interval increases price linearly. Received service turns over its
history. Unlike an exponential rate estimator, this rule does not exponentially
inflate prices merely because a full service round takes longer than `tau`.
For sixteen requests, fifteen 66 ms prefills, and `tau=100 ms`, an unserved
request's price changes from `16f` to `25.9f`. The exponential rate rule changes
it from `16f` to `16f*exp(9.9)`.

During a graph, the action that maximizes value under the changing prices may
differ from the already running action. That difference is a nonnegative
selection error in the dual calculation. The continuous-flow inequality does
not establish an exact bound for finite graph durations, sampled acceptance,
phase transitions, or age-aware dispatch. Stationary tests compare both
exponential-rate and service-weighted controllers with the same offline rate
optimum; neither changes the supplied utility coefficients or graph timings.

## Pricing the delay caused by a graph

Rate utility distinguishes token volume from served delivery share, but an
average service share alone does not specify individual gaps. Let `A_i` be
elapsed time since request `i`'s last output and `c_i` a price per millisecond
squared. A stream incurs waiting cost only while excluded from execution.
During a nonpreemptible graph of duration `T`, an excluded stream `j` pays the
linear age cost

```text
c_j * (A_j*T + T*T/2)
```

and advances to `A_j' = A_j + T`. A selected stream makes active progress during
the graph, incurs zero waiting cost, and resets `A_i' = 0` at completion.
Prefill has no decode-age clock; the wait for a prompt's first output has
[its own price](#pricing-the-wait-for-first-output).

Consider a reference that independently chooses an action each round from a
fixed distribution with duration `T` and served subset `S`. Let
`p_i = P(i in S)` be its probability of serving stream `i`. Then

```text
sigma_i = E[T * 1_{i not in S}] / p_i
h(A) = -sum_i c_i * sigma_i * A_i
```

is the age-dependent part of its average-reward continuation value. To verify
it, substitute the excluded-only waiting cost and the transition `A_i' = 0` on
service and `A_i' = A_i + T` otherwise. The coefficient of each `A_i` in
`E[reward + h(A') - h(A)]` is
`c_i * (-E[T * 1_{i not in S}] + sigma_i*p_i) = 0`.
The remaining constant is the reference's net value per time multiplied by
`E[T]`. This identity holds when graph durations and service indicators are
correlated; the derivation does not replace their joint moments with independent
means. When `T` and `1_{i in S}` are independent with mean duration `mu`,
`sigma_i = ((1 - p_i) / p_i) * mu`.

For `K` decoding requests sharing a graph family, the reference chooses the
graph minimizing `T/min(batch_capacity,K)` (breaking ties toward larger served
batch `b = min(batch_capacity,K)`). Each round independently selects a uniform
cohort of `b` requests, giving served share `s_i = b/K` and excluded-wait
reference `sigma_i = (K - b) * T / b`. Partially occupied graphs use their
actual occupied row count. When every active decoder fits in one batch (`b = K`),
`s_i = 1` and `sigma_i = 0`. Speculation yields one delivery interval per served
stream, so accepted token count does not multiply this reference.

The native selector also has resume and terminal-snapshot families. It assigns
each family's wall-time fraction in proportion to its stream count. Within a
family of `k` streams, uniformly sampled cohorts of `b = min(capacity,k)` give
`s_i = b/K` and `sigma_i = (K - b) * T_family / b`, where `K` counts all
delivery-bearing streams.
The action probabilities are the wall-time fractions divided by their durations,
then normalized. This defines a realizable independent reference on frozen
ready families. Prefilling requests do not acquire a delivery clock or enlarge
`K`; their token service retains its own fairness price. Streams blocked by
additional prerequisite stages use an individual future-delivery reference
(`b = 1`). That multistage extension is a scheduling approximation.

Using `h` for one-step policy improvement gives

```text
score(a) = [expected priced token service
            + sum_{served decode i} (delivery_price_i*T + c_i*sigma_i*A_i)] / T
           + sum_{served decode i} c_i*(A_i + sigma_i)
           - T/2 * sum_{excluded decode j} c_j.
```

Equivalently, moving `c_i*(A_i*T + sigma_i*T + T*T/2)` into each served lane's
additive numerator leaves the common `-T/2 * sum_{active decode k} c_k` term
outside cohort selection. For a two-stage sequence with prerequisite duration
`t` and total horizon `H = t + d`, an already-ready decoder waits during `[0, t]`
and is served during `[t, H]`, contributing `delivery_price_i * d` and saving
`c_i * d * (A_i + (H + t)/2)` of waiting relative to exclusion over `[0, H]`.
Terms independent of the chosen action have been removed. Expected work and
waiting are expressed in the same value units before division by time.

For frozen prices, phases, and a fixed reference, this is an average-reward
policy-improvement calculation. A long-run improvement statement additionally
requires the continuation term to vanish after division by elapsed time.
Updating prices, changing the active set, and substituting finite prompt tails
change the reference; there is no global optimality claim for those transitions.
Variable-duration reward and continuation comparisons are instances of the
[renewal optimization framework](https://ee.usc.edu/stochastic-nets/docs/renewal-optimization.pdf).

With no active decoder, the age terms vanish. Full prefills compete by useful
value per time. Whenever every active decoder is served by a candidate and
`sigma_i = 0` — whether a single solo decoder, an uncontended full decode batch,
or a decoder taking its turn alongside a waiting prefiller — both delivery
fairness (`+delivery_price_i`) and age continuation (`+c_i*A_i`) are independent
of round duration `T`, so candidate selection maximizes priced token throughput
without underutilizing hardware to protect unarrived requests. Duration
trade-offs arise strictly in proportion to active decoders excluded by the
candidate: a prefill shrinks its chunk size when decoders wait, and an
oversubscribed decode batch (`K > b`) trades round duration against the waiting
cost of its excluded peers. No duration filter, preferred chunk size, or
request-count branch is involved.

### Pricing the wait for first output

A request whose prompt is not finished has no delivery clock, so its token
price alone lets a short prompt wait behind many generation rounds. The
simulator models Helios's first-output age price `e` (`--first-output-age-price`,
default 0 value/ms²). Let `A` be elapsed time since the request's arrival or
last consumed chunk. Unlike a decoding stream's excluded-wait reference
`(K - b) * T / b`, a waiting prompt is excluded from generation rounds even
when `K <= b`, so `sigma` is the full batch-feasible delivery interval it would
face if it were decoding: with `K` streams holding a decode or first-output
clock, the measured generation graph minimizing `T/min(batch_capacity, K)`
gives `sigma = K * T / min(batch_capacity, K)`. A graph of duration `T` that
leaves `F` milliseconds of exclusive work before the request's first output
adds to that lane (scaled by the request's weight `w_i`, which defaults to 1)

```text
w_i * e * sigma * (A + T) * T / (T + F).
```

`F` is zero for the graph that completes the prompt, and `T` is the sequence
horizon after a prerequisite. `F` uses measured durations only: in the
simulator, each remaining chunk uses the smallest capacity covering the
remaining tokens (or the largest capacity if larger) as its target capacity;
if that target capacity has no measured graph, `F` is unknown. Otherwise the
chunk chooses the measured prefill graph with the least time per consumed
token, skipping unmeasured non-target capacities. A graph of unknown duration
earns no first-output credit, and without a measured generation graph no lane
does. The value
applies only while a request is decoding; otherwise it is absent from every
lane and from the decision's common scale. The price does not enter the
waiting-cost sum `T/2 * sum c_i`, so it adds no common waiting penalty. It can
still change which capacity wins for a prompt.

Per millisecond the value is `w_i * e * sigma * (A + T) / (T + F)`: wait plus
service over remaining service. This is an index for ranking prompts, a scheduling
approximation, and no continuation value is derived for it. The stationary
allocation and policy-improvement statements above do not cover it. In the
simulator, the age restarts at each consumed chunk, so a long prompt does not
accumulate a priority that stalls decoders through whole chunks.
[The native design](scheduling-runtime-design.md#first-output-age) specifies
the checkpoint-cut wait preservation, two-frame pipelined projection, vision,
and readmission details that the simulator does not model; the simulator
consumes a prompt in prefill graphs alone with no checkpoint cut and no
snapshot.

`--measured-catalog deepseek-v41-flash-gb202-tp4-return` replaces the synthetic
graph table with durations of the signed DeepSeek V4.1 Flash GB202 TP4 core on
four RTX PRO 6000 Blackwell GPUs, taken as medians of the scheduler's estimates
in the choice traces of the
[returning-agent benchmark](scheduling-runtime-design.md#returning-agent-qualification).
It models a return of 204 appended tokens as a 202-token graph of 39.19 ms and
a 2-token graph of 16.52 ms, which stand for the chunk to the checkpoint cut
and the tail after it, and a generation round of `B` rows and width `W` as the
packed graph of batch capacity `B` with `B * W` positions; the catalog's
docstring in `scripts/scheduling_sim/workloads.py` names the three interpolated
durations and the rounds that are absent. The workloads `return_beside_8`,
`return_beside_16`, and `return_beside_31` put one such return beside that many
generations, each draft accepted with an assumed probability of 0.72. The
catalog covers that return and its rounds only; it has no long-prompt graph, no
snapshot, and no admission. Its results order rules within this simulation and
do not predict a served step rate.

For a fixed physical graph, the excluded-stream cost depends on its duration,
not cohort membership. Its best cohort therefore contains the largest additive
lane values. Rust uses a bounded array to select these lanes; it does not
enumerate joint speculative outcomes or every subset.

## Terminal retirement

Native terminal retirement uses an intrinsic value `v` and linear age-cost
coefficient `c`, independently of streaming-delivery fairness and decode age.
Its clock `A` starts when termination is observed, including preemption of a
resident request. The snapshot family supplies the batch-feasible excluded-wait
reference `sigma`. Under excluded-only waiting, a terminal row selected for
retirement in a snapshot of duration `T` (or retired during stage one of a
lookahead horizon `H`) incurs zero waiting cost over the horizon, contributing
`v + c*sigma*(A+H) + c*H*(A + H/2)` against the common `-c*H/2` denominator
term. This is the same age-continuation arithmetic as output delivery, with the
terminal event's own value and clock. It supplies no token or streaming-delivery
credit. There is no additional terminal rate-history coordinate.
All contributions use the decision's common positive scale.
The two-stage cohort solver therefore compares terminal retirement and enabled
inference without separate priority rules. These terminal terms remain active
under throughput policy; the stationary backlogged-stream analysis above does
not establish a latency bound for finite terminal events.

## Native completion accounting

Each committed submission records the resident runnable request handles,
including their generations, and their individually feasible token and delivery
rates at dispatch. Only measured graph estimates supply rate normalizers; a
measured estimate still supplies them after it becomes stale. Rates include
logical prompt lengths, remaining output budgets,
conditional speculative acceptance, and physical graph padding. An unknown
normalizer leaves that price coordinate uninitialized; it does not invent a
duration. Token prices persist across the prefill/decode transition. The first
published burst initializes a missing delivery history from its measured frame;
an already decoding request without that observation uses the feasible reference.

`RequestScheduler::complete` validates all records before learning graph cost or
updating service prices. It uses the change from committed request counters
and one service interval per frame. For a frame dispatched while another was
outstanding, that interval is the maximum positive rank-local GPU interval, so
queue wait adds nothing. For an isolated frame it is the larger of that GPU
interval and the host wall interval from dispatch through observed completion,
which includes input staging and completion delivery. Graph cost estimates use
the GPU interval alone, less measured embedding-readiness delay. Two queued
decode frames each credit their own completion delta. Publication delay does
not add a service interval. A missing or zero device interval leaves prices and
graph costs unchanged.

An unselected participant receives zero service over the measured interval.
Requests admitted after dispatch and requests waiting for an external restore
are outside that interval's participant set. Generation checks prevent an
unselected request's cancelled handle from charging a replacement in its slot.
Accounting changes do not invalidate immutable plans for unrelated requests.

Completion initially credits zero deliveries. The first visible publication for
its fence replaces that interval's delivery update with one served delivery;
further tokens in the same burst leave it unchanged. Buffered stop-sequence
tokens earn no delivery until the worker releases them. Publication must occur
before the next completion is processed, as enforced by `published_output`.
This permits an exact correction of the held-action price update without
rewinding through subsequent frames. Output age uses the actual publication
timestamp independently of GPU service time.

## Limitations and evaluation

The stationary derivation determines neither fairness weight. Token fairness
sets a startup/throughput preference: a smaller coefficient lets efficient
decode batches delay other requests' first output longer. The policy provides no
output-gap bound, and adding mixed graphs to a catalog does not create one.

The dispatcher has the immediate-value baseline's finite-tail limitation: a
129-token prompt may use 128 plus 1 tokens when a padded 256-token graph would
finish faster. The [completion oracle](scheduling-oracle.md) is the reference
for that effect. Neither an EOS prior nor a finite-tail continuation is part of
this ongoing-service policy.

Native dispatch compares unknown costs optimistically and projects queued work
into service prices before selecting a second frame. For prerequisites that
immediately enable token production, it compares complete two-graph sequences,
including already ready streams in the following batch. The simulator's
`UtilityScheduler.score(..., preceding_ms=...)` evaluates the corresponding
non-delivering prerequisite plus delivery graph with frozen prices and ages.

For each pair of prerequisite and following inference shapes, native dispatch
jointly selects both cohorts. It enumerates how many newly ready streams the
following graph serves, then uses sorted prefix sums for those streams, already
ready streams, and first-stage terminal completions. Exhaustive subset tests
check the resulting maximum. Longer prerequisite chains use an individual
continuation index. Exact fixed-pair cohort choice does not establish a globally
optimal schedule over arbitrary future sequences. Native mixed inference also
considers an absent, already ready, or newly enabled prompt row alongside the
decode cohort. Helios implements the mixed shape and row contract, and the
Qwen3.8 Flash recipe (`ignition/recipes/qwen38`) captures mixed graphs when
Ignition is given `--mixed-prefill`; no other recipe declares mixed capture.

[`tests/test_scheduling_utility.py`](../tests/test_scheduling_utility.py) holds
the simulator checks for this policy:

- `test_stationary_prices_match_offline_rate_allocation` runs the exponential
  and service-weighted controllers on three stationary service regions: unequal
  CPU-like rates with weighted fairness, the same rates with intrinsic
  preferences, and a batched region. With a 1000 ms history, the utility gap
  to `fair_allocation` after 25,000 warmup and 25,000 measurement rounds must
  be below 0.0001.
- `test_short_prompt_startup_and_subsequent_decode_gaps` runs five and sixteen
  simultaneous 64-token prompts with zero, three, and seven accepted drafts on
  the synthetic catalog with `beta=64`, token fairness 16, delivery fairness 4,
  `tau=100 ms`, service-weighted history, and age price 0.1. Every first output
  must arrive within 100 ms, every later gap must stay below 150 ms, and output
  counts must differ by at most eight tokens.
- `test_common_workloads_complete_or_make_progress_to_the_horizon` runs every
  workload in `scripts/scheduling_sim/workloads.py` with each rate history,
  with and without the synthetic mixed catalog. Every request must make
  progress, and every workload except `continuous_decode` must complete within
  the 15,000 ms horizon.
- First-output tests check the age credit, its dependence on measured graphs,
  and the absence of credit without a decoder. On the measured returning-step
  catalog, price 1 reduces simulated time to first output beside 8, 16, and 31
  streams (724 vs 2248 ms, 1148 vs 4188 ms, and 1744 vs 6434 ms). Generation
  can run between the prefill chunk and its tail in the simulator because
  consuming the chunk restarts the wait.

Mixed durations in the synthetic catalog are not GPU measurements.

Run the simulator with every preference supplied explicitly:

```sh
python -m scripts.scheduling_sim --policy utility --decode-values 64 \
  --rate-history service \
  --token-fairness 16 --delivery-fairness 4 --adaptation-ms 100 \
  --age-price 0.1 --first-output-age-price 0 --horizon-ms 15000 \
  --output /tmp/flare-utility
python -m pytest tests/test_scheduling_utility.py -q
```

Add `--mixed` for the synthetic mixed catalog, `--catalog PATH` for supplied
complete-graph durations, or `--measured-catalog NAME` with a `return_beside_N`
workload for the measured return. `summary.csv`, `requests.csv`, and `trace.jsonl` record
the preference values needed to interpret each measurement.
