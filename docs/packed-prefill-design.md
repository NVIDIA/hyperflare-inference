# Packed Multi-Request Prefill Design Proposal

> [!IMPORTANT]
> Status: Design proposal awaiting project-owner approval before implementation.
> Extending `GraphKind::Prefill` and `GraphKind::TerminalPrefill` beyond
> single-request batches (`batch_capacity == 1`) modifies the prefill operation
> contract and requires prior approval from the project owner before runtime,
> manifest, or recipe code changes begin.

## 1. Problem

Solo prefill graphs (`batch_capacity == 1`) require one full forward replay per
request, regardless of how many uncached prompt tokens that request contributes.
`GraphKind::Mixed` overlaps one prefill request with decode lanes, but still
admits at most one prefill request per step.

On memory-bandwidth-bound hardware such as four NVIDIA GB10 GPUs running
DeepSeek V4.1 Flash at tensor-parallel degree 4 (TP4), reading MoE expert
weights dominates feed-forward layer latency up to roughly 512–1,024 tokens:

- **Conditions:** Single NVIDIA GB10 (SM121), DeepSeek V4.1 Flash layer 3 TP4
  shard, uncompressed native-scale checkpoint, CUDA-graphed serial router plus
  routed and shared experts, median of 7 interleaved timing passes.
- **Measurements:**
  - `64` rows: `3,947.3 µs/layer` (`61.7 µs/token`)
  - `128` rows: `5,000.0 µs/layer` (`39.1 µs/token`)
  - `256` rows: `5,629.1 µs/layer` (`22.0 µs/token`)
  - `512` rows: `6,619.4 µs/layer` (`12.9 µs/token`)
  - `1,024` rows: `7,625.4 µs/layer` (`7.45 µs/token`)
- **Conclusion:** Processing 16 concurrent 64-token warm-prefix turns serially
  in solo prefill graphs costs roughly `16 × 3.95 ms = 63.2 ms/layer` in
  feed-forward execution alone, whereas packing the same 1,024 tokens into one
  replay costs `7.63 ms/layer` (`8.3×` lower per-layer FFN latency). Across full
  serving bursts of 4–16 concurrent short prompts or shared-prefix tool turns,
  single-request prefill serialization inflates p95/p99 time to first token
  (TTFT) by an estimated `3–6×` with no mathematical necessity.

## 2. Single-Request Prefill Constraints

| Layer | Location | Single-Request Constraint |
|---|---|---|
| Helios catalog | `helios/src/model/catalog.rs` | `GraphKind::Prefill`, `TerminalPrefill`, and `ScoredPrefill` require `batch_capacity == 1`. |
| Helios scheduler | `helios/src/scheduler/policy.rs`, `helios/src/scheduler/cost.rs` | Prefill graph lookup indexes only single-lane `(kind, batch_capacity = 1, token_capacity)`. |
| Helios input packing | `helios/src/model/packing.rs` | `ValueSource::ImageFeatureSlot` requires `InputIndexing::Scalar`; packed prefill token extent reads `graph.token_capacity` rather than `graph.packed_token_capacity` when `graph.kind.is_prefill()`. |
| Recipe batch wrapper | `hyperflare_recipes/components/paged_batch.py` | `PreparedBatch` rejects `mode == "prefill"` when `rows != 1` and validates scalar vision inputs. |
| Speculative draft capture | `hyperflare_recipes/components/dspark.py` | `PreparedFeedbackCapture` and `PreparedContext` assume `starts.numel() == 1` when `compact_prefill=True`. |
| DeepSeek V4.1 suffix packing | `hyperflare_recipes/recipes/deepseek41/decoder_prefill.py` | `PreparedDecoderSuffix` requires `metadata.starts.numel() == 1`. |

## 3. Proposed Shared Helios Contract

All runtime, packing, and scheduling behavior is derived strictly from declared
graph capacities and input bindings. No per-model flags, capability booleans,
or recipe allowlists are introduced.

### 3.1 Graph Descriptor Geometry

Reuse the three physical extent fields already defined in `helios/model-contract.md`
for packed speculative graphs:

- `batch_capacity` (`B`): maximum number of prefill requests packed into one
  replay (`B >= 2`).
- `token_capacity` (`W_req`): maximum prompt tokens contributed by any single
  active lane (`1 <= len_i <= W_req`).
- `packed_token_capacity` (`P`): aggregate packed prompt token rows across all
  `B` lanes (`B <= P <= B * W_req`, 64-aligned).

Single-request prefill graphs (`B == 1`) retain their existing geometry
(`packed_token_capacity == 0`, `token_capacity == chunk_size`) without semantic
change.

### 3.2 Input Bindings and Binding-Derived Eligibility

- Packed prefill graphs (`B >= 2`) bind `ValueSource::PromptToken` and
  `ValueSource::PromptPosition` with `InputIndexing::PackedToken` across `P`
  rows, and bind `ValueSource::QueryLength`, `ValueSource::SampleEnabled`,
  `ValueSource::RequestSlot`, `ValueSource::RequestGeneration`,
  `ValueSource::LiveStateRows`, and `ValueSource::PageTable` per request or
  submission row, matching the packing model used by `GraphKind::Mixed` and
  `GraphKind::Speculative`.
- When `graph.kind.is_prefill()` and `graph.packed_token_capacity > 0`,
  `helios/src/model/packing.rs` uses `graph.packed_token_capacity` as the
  `InputIndexing::PackedToken` extent and enforces `lane.tokens <= graph.token_capacity`
  per active lane and `sum(lane.tokens) <= graph.packed_token_capacity` across
  the batch.
- Packed prefill graphs (`B >= 2`) omit `ValueSource::ImageFeatureSlot` and
  other vision bindings. Helios derives text-only eligibility strictly from the
  absence of vision bindings on the candidate graph: requests with pending image
  features or prompt-logprob requirements continue using solo `B == 1` prefill
  graphs without model-specific checks.
- `GraphKind::TerminalPrefill` with `B >= 2` emits one sampled output record per
  lane with `SampleEnabled == 1`, matching `GraphKind::Decode` and
  `GraphKind::Speculative` completion handling. Inactive lanes carry
  `QueryLength == 0` and `SampleEnabled == 0` and do not mutate cache state.

### 3.3 Shared Scheduler Integration

- Extend `helios/src/scheduler/cost.rs` and `helios/src/scheduler/policy.rs` to
  index packed prefill shapes `(kind, B, W_req, P)` discovered directly from the
  loaded `ExecutionManifest`.
- When two or more admitted text-prefill requests are runnable (no unresolved
  vision prerequisite and no prompt-logprobs requirement), construct packed
  cohorts greedily by marginal value rate subject to `lane_work_i <= W_req` and
  `sum(lane_work_i) <= P`.
- Packed prefill candidates compete on the same age-priced value-rate objective
  against solo `Prefill(1, C)`, `Decode`/`Speculative`, and `Mixed` candidates.
  Single long prompts continue selecting solo `B == 1` prefill chunks, while
  concurrent short or warm-prefix bursts coalesce into packed `(B, W_req, P)`
  replays.
- KV page reservation, continuation state-row reservation, prefix-cache lookup,
  preemption, and partial cancellation apply identically across every
  participating lane and every supported cache scheme.

## 4. Recipe Integration Outline (DeepSeek V4.1)

- **Shared batch and draft components (`hyperflare_recipes/components/`):**
  - Lift the `mode == "prefill" and self.rows != 1` guard in `PreparedBatch`
    (`paged_batch.py`) for text-only packed graphs, validating per-lane
    `0 <= lengths[i] <= W_req` and `sum(lengths) <= P`.
  - In `PreparedFeedbackCapture` and `PreparedContext` (`dspark.py`), retain all
    `P` rows directly when `rows > 1` and `W_req <= 128`, avoiding single-lane
    suffix truncation since every lane fits inside the 128-token draft window.
- **DeepSeek V4.1 (`hyperflare_recipes/recipes/deepseek41/`):**
  - `PreparedCompressor`, `PreparedCompressedMLA` (`mode="extend"`),
    `PreparedMXFP4Indexer` (`mode="prefill"`), `PreparedTableRequests`, and
    `_commit_window` already index per-lane rows from `starts.numel()`.
  - Restricting packed `TerminalPrefill` shapes to `W_req <= 256` and
    `P <= 2,048` executes all 40 layers directly without `PreparedDecoderSuffix`
    bounded-replay approximation, preserving exact equivalence with serial solo
    prefill.
  - Per-layer `window_cache` allocation scales as `(B, (128 + W_req) * 528)`
    bytes (shared across layers via `layer_buffers.fork()`), requiring `2.16 MiB`
    at `B = 16, W_req = 128`.
  - Representative compact catalog addition (6 `TerminalPrefill` shapes,
    controlled by an explicit preparation option): `(B=4, W_req=128, P=512)`,
    `(4, 256, 1024)`, `(8, 128, 1024)`, `(8, 256, 2048)`, `(16, 128, 1024)`,
    and `(16, 128, 2048)`.

## 5. Open Design Questions for Approval

1. **Operation-contract approval:** Does extending `GraphKind::Prefill` and
   `GraphKind::TerminalPrefill` with `(B >= 2, W_req, P)` and binding-derived
   text-only eligibility satisfy the shared Helios contract boundaries?
2. **Contract versioning:** Should this extension bump `ModelContract` version,
   or remain additive within `ModelContract` 3 given that `B == 1` descriptors
   keep `packed_token_capacity == 0` and older runtimes already reject
   `batch_capacity != 1` prefill graphs at catalog validation?
3. **Non-terminal vs. terminal scope:** Should packed prefill support both
   `GraphKind::Prefill` (multi-chunk) and `GraphKind::TerminalPrefill`, or
   target `TerminalPrefill` only where short and warm-prefix bursts finish in
   one step?

## 6. Planned Validation

Implementation will not be considered complete without:

1. **Helios contract and packing tests:** Rejection of malformed `(B, W_req, P)`
   geometries, rejection of vision requests on packed graphs lacking
   `ImageFeatureSlot`, unsupported-version rejection if `ModelContract` bumps,
   and multi-lane completion/cancellation accounting across cache schemes.
2. **Scheduler policy tests:** Concurrent cold and warm-prefix bursts
   (`C = 4, 8, 16`), mixed short and long prefills, active-decode contention,
   and inactive-lane padding.
3. **GPU numerical parity tests:** Exact equivalence between packed
   `(B, W_req, P)` replay and `B` serial `(1, C)` replays across inactive lanes,
   mixed per-lane lengths (`1..W_req`), odd and even starting positions under
   `ratio = 2` KV compression, Engram commits, and DSpark context commits.
4. **End-to-end serving benchmarks:** Exported TP4 DeepSeek V4.1 packages run
   through `flare run` comparing solo vs. packed prefill p50/p95/p99 TTFT and
   throughput under concurrent shared-prefix bursts.
