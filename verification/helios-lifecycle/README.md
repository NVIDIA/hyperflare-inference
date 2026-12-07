# Helios lifecycle verification

TLA+ models, Rust observed-edge conformance tests, Kani sequential proofs, and scoped `cargo-mutants` checks verify Helios ownership, rank coordination, cache retention, speculation accounting, offload/async transfers, and validator arithmetic without a GPU or model checkpoint.

## Run the check

Prerequisites: Java 11+ (CI in `.github/workflows/helios-lifecycle.yml` uses Java 21), [TLA+ tools 1.7.4](https://github.com/tlaplus/tlaplus/releases/tag/v1.7.4), Python 3, Cargo, `protoc`, CMake, and a C compiler (for Helios's `server` feature / `libjpeg-turbo`).

```sh
python3 verification/helios-lifecycle/check.py --tlc-jar /path/to/tla2tools.jar
```

Useful flags: `--java /path/to/java`, `--target-dir /path/to/build-directory`, `--jobs N` / `-j N` (default `min(os.cpu_count(), 32)`). Temporary TLA modules and trace inputs are removed on exit.

In an idle worktree, add `--mutations` to verify deliberate model and Rust guard faults (retirement fencing, generation checks, unconfirmed drain, rank readiness/completion/commit ordering, `DispatchRing` `drain`-before-`decision`/`peer_exited`, protected-token budget & atomic `retain_snapshot` quote, `deferred_prefill` guard, seven packed-prefill guards covering image-lane rejection / aggregate token cap / non-terminal classification / sequential `SnapshotQuotePool` / cumulative `wait_snapshots` Anchor wait / simulated victim eviction / aliased backing pages, inherited cache fences, offload aggregation, speculative pending bounds, full-lane page reservation, and response producer/reader permit ownership). The runner mutates Rust source, requires behavioral failure, restores source, and reruns the clean conformance suite.

## TLA+ models and Rust conformance

Each model is checked exhaustively by TLC under its `.cfg` bounds, and a Rust test drives the corresponding production entry points, emits integer state projections for observed edges, and checks every observed edge with TLC against the model's `AllowedEdge` relation and invariants (see `verification/helios-lifecycle/*.{tla,cfg}` and `check.py` for exact bounds and integer projection layouts):

| Model (`.tla` / `.cfg`) | Production Rust entry points (`helios/src/`) | Key safety properties checked | Outside this model |
|---|---|---|---|
| `Lifecycle` | `RequestScheduler::{admit, admit_planned, commit, complete_inner, advance_retirement, cancel, retire, pause_for_park, finish_for_park, set_grammar_constrained, release_after_shutdown}` (`scheduler.rs`, `scheduler::lifecycle_tests` including `packed_prefill_scheduler_matches_lifecycle_model`) | Ordered completion; queued references retain slot/generation/private-page ownership through last-use fence; non-terminal/terminal packed prefill, mid-step cancel, and stale packed plans; exclusive feedback-dependent submissions; confirmed drain clears ownership; rejected operations preserve state. | Policy/fairness selection; speculative acceptance; kernel state; CUDA executor truth. |
| `ResponseLifecycle` | `ModelRuntime::generate_many`, `Incoming::{emit, fail}`, event receivers, `Generation::cancel`, drops (`server::runtime::phase_tests::response_lifecycle_tests`) + separate worker-completion and 4-protocol HTTP streaming tests | Group admission permits retained while any producer or reader lives; event conservation while reader lives; bounded queues; dropped reader cancels producer; unread output releases model slots while retaining host permits. | Non-streaming JSON response path; output-limit arithmetic; payload byte sizes; Tokio internals. |
| `RankProtocol` | Shared helpers in `execution/threaded/protocol.rs` used by `TensorParallelExecutor` (`parallel.rs`) and `ThreadedExecutor` (`threaded.rs`) | Preparing frames occupy window; 2nd reservation requires 1st committed; feedback frames exclusive; queue removal requires all ranks completed oldest frame (before completion agreement/timing merge). | CUDA launch/ordering; socket I/O and peer control loop in `parallel.rs`. |
| `DispatchRing` | `ThreadedExecutor` `coordinate_step`, `DispatchRing` atomics, `drain_outstanding_frames` (`execution/threaded.rs`, live multi-thread blocking collective barrier + full state graph) | Every-peer readiness before commit; peer `Commit` published before rank-0 local CUDA launch (`CommitBeforeLocalLaunch`); conflict-free parity-slot reuse; committed decisions observed before drain (`NoStrandedCollective`); in-flight work drained before peer close. | `poll_ranks`, `rank_loop`, poison teardown, and `close` against live CUDA executors. |
| `RankDispatch` | `dispatch_commit`, `commit_and_launch` over 3 real `mpsc` channels (`execution/threaded/protocol.rs`) | Exact accepted prefix and no later sends or local launch on peer disconnect; peer `Commit` completes before rank-0 local submission enters blocking collective barrier; failed dispatch retains ownership even if accepted peers finish. | Complete executor refinement; CUDA launch failures. |
| `CacheOwnership` | `PrefixCheckpointCache` (`cache.rs`, `cache::lifecycle_tests::bounded_cache_ownership_matches_tla`) + 36-config `reclaimable_if_pinned` + 225-pair scheduler alias test | Immutable descendant page chains; disjoint owned pages; inherited read fences; retirement retention; completion-gated reclamation; transactional rejection. | Victim demand/role ranking; physical CUDA memory aliasing. |
| `CheckpointReservation` | `RequestScheduler` capture planning/commit/complete/cancel, `allocate_terminal_capture`, guard revocation, `deferred_prefill` (`scheduler::checkpoint_lifecycle_tests`) | Mandatory allocation may revoke unused guards but never armed/copying destinations; cancellation releases guards & `deferred` immediately and retains in-flight destinations through final fence; `DeferredHasNoReadyCapture`; publication requires copy completion. | Optional-work arithmetic; victim ranking; physical CUDA aliases; exhaustive Rust-state exploration. |
| `Speculation` / `Speculation16` | `RequestScheduler::{plan, commit, complete}` across widths 1–8, 9, 16 (`Speculation.cfg` / `Speculation16.cfg`, page sizes 64/128/256) + direct malformed-record tests | Pending progress, output/context extents, and full-lane-ceiling page storage across page boundaries; completion capacities 8 and 16 match declared contracts; malformed records rejected without partial mutation. | Cancellation/slot-reuse lifecycle; GPU KV/draft contents; acceptance distributions; liveness. |
| `OffloadTransfer` | `Transfers::{submit, absorb, poll}` (`offload/transfer.rs`, `offload::transfer::lifecycle_tests`) | Pending ownership and rank counts persist until every accepted rank replies in FIFO order; exactly one aggregate reports first error and summed bytes; zero-acceptance rejected cleanly. | CUDA copies; physical slab ownership; worker channel lifetimes; shutdown drain. |
| `AsyncTransfer` | `TransferScheduler` (`async_transfer/mod.rs`, `async_transfer::lifecycle_tests`) across 5 phases (`IDLE`, `RUNNING`, `DRAINING`, `STOPPED`, `FAILED_DRAIN`) | `NoUnmapWhileInflight`; `FailedDrainRetainsResources`; `StoppedHasZeroInflight`; `BoundedHardwareDepth`; `BounceSlotConservation`; `DrainingHasEmptyQueues`; `FaultedDmaRetainsOwnership`; `UnflushedIoBounded`; `HwSignaledFaultedSafe`. | Linux `io_uring` SQEs; CUDA Copy Engine ordering; `cuStreamWriteValue64`; pinned memory registration. |

## Assumptions and limits

- Scheduler methods are serialized by one worker; the executor must supply ordered aggregate completion fences and truthful drain confirmation. These checks verify how host bookkeeping consumes those signals, not CUDA stream/kernel ordering, inactive-row GPU writes, physical memory aliasing, or live multi-GPU collectives.
- `RankProtocol` and `DispatchRing` verify extracted helpers, lock-free atomics, and host drain; `poll_ranks`, `rank_loop`, poison teardown, `close` against CUDA, and `execution/parallel.rs`'s socket loop require their own execution tests.
- Bounded Rust trace conformance prunes equivalent projected states and checks finite depths; it checks safety only (failed drain may retain resources indefinitely) and is not an unbounded refinement proof.
- When covered Rust changes, review transitions, projections, bounds, and rejection assertions against the model; replay counterexamples against actual Rust before treating a violation as a runtime bug versus a modeling error. See [docs/verification.md](../../docs/verification.md) for check selection.

## Sequential Rust proofs

Install pinned Kani `0.68.0` (CBMC 6.11.0, `nightly-2026-08-21`):

```sh
cargo install --locked kani-verifier --version 0.68.0
cargo kani setup
```

Run all Kani proofs (matches `.github/workflows/helios-lifecycle.yml`; `--features runtime-core` is required to include `core::schema::kani_proofs`) and the accompanying manifest-lookup diagnostic test:

```sh
cargo kani --manifest-path helios/Cargo.toml --features runtime-core --lib
cargo test --locked --manifest-path helios/Cargo.toml --lib \
  model::contract::tests::state_view_validation_resolves_buffers_and_preserves_storage_errors -- --exact
```

Harnesses live behind `#[cfg(kani)]` beside the production code they prove (enumerate exact proof functions with `git grep '#\[kani::proof\]' helios/src/`):

- `helios/src/async_transfer/kani_proofs.rs` (6 harnesses): control layout, extent entries, `resolve_pool_bytes`, `validate_command`, and host-RAM-aware bounce-pool bounds (including the 16 GiB threshold) against `u128` oracles.
- `helios/src/core/schema.rs` (`core::schema::kani_proofs`, 9 harnesses, requires `--features runtime-core`): `align_up_product`, `validate_strided_source`, `checked_strided_span`, 2D/3D `validate_strided_field`, and periodic cluster collapse (`collapse_periodic_cluster`) disjointness/containment/interleaving proofs against `u128` oracles.
- `helios/src/execution/transport/kani_proofs.rs`: completion-vector safety and reachability (lengths 0–16) plus 65-token / 63–64-draft signed copy-mask boundary.
- `helios/src/model/kani_proofs.rs`: `model::validate_completion` soundness and completeness (lengths 0–16, `u32` vocab/cursor lag) against an `i128` oracle.
- `helios/src/model/contract/kani_proofs.rs`: `StateView::contains`, `StateView::fits_storage` (all dtypes, empty/nonempty geometry via `u128` oracle; excludes manifest lookup covered by the `cargo test` above), and `core_parameter` validation/canonicalization.
- `helios/src/output/tagged/kani_proofs.rs`: `partial_marker` ASCII oracle and UTF-8 char boundaries, `TaggedTools::eos_decision` (uses `mem::forget` on empty `Arc` fixture to isolate the borrowed method), and `select_candidate` up to the 1 MiB parser bound.

Automatic safety, overflow, and unwinding checks remain enabled. Vector geometries above 16 (except the 65-token mask harness), cursor lags above `u32::MAX`, manifest lookup, allocation failures, resource destruction, concurrency, and GPU state are outside these proofs.

## Mutation coverage with cargo-mutants

Install `cargo-mutants` `27.1.0`. Run from the repository root with `TMPDIR="$PWD"` so the copied crate sits beside `eos/`, `selene/`, and `selene-manager/` (preserving relative dev/target dependency paths that `cargo-mutants` does not rewrite):

```sh
TMPDIR="$PWD" cargo mutants --manifest-path helios/Cargo.toml --no-config \
  --file src/execution/threaded/protocol.rs \
  --re '(ready_to_commit|pop_completed_front|dispatch_commit)' \
  --test-tool cargo --test-workspace=false --gitignore=false --cap-lints=false \
  --jobs 1 --jobserver-tasks 4 --build-timeout 300 --timeout 30 \
  --output /tmp/flare-protocol-mutants --cargo-arg=--lib \
  -- execution::threaded::protocol_tests::

TMPDIR="$PWD" cargo mutants --manifest-path helios/Cargo.toml --no-config \
  --file src/model/contract.rs --re 'StateView::fits_storage' \
  --test-tool cargo --test-workspace=false --gitignore=false --cap-lints=false \
  --jobs 1 --jobserver-tasks 4 --build-timeout 300 --timeout 30 \
  --output /tmp/flare-storage-mutants --cargo-arg=--lib \
  -- model::contract::tests::state_view_validation_resolves_buffers_and_preserves_storage_errors
```

Both selections expect zero surviving mutations (unviable mutations such as `Some(Default::default())` on `Pending` do not count as caught). Faults that `cargo-mutants` does not synthesize (such as `.all` -> `.any` or ignoring a failed commit send) are checked separately by `check.py --mutations`; strict-boundary `<` vs `<=` on `fits_storage` is also caught by Kani.
