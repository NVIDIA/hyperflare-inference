# Selene Manager Multi-Namespace GDSF Clock Verification

Bounded TLA+ models and an in-process Rust invariant scenario check for the
two-clock multi-namespace GDSF eviction policy in `selene-manager/src/store.rs`.

## Models

- `SeleneManagerGdsf.tla` / `SeleneManagerGdsf.cfg`:
  Finite-state model of two namespaces sharing a 4-unit buddy RAM arena
  (`arenaClock`) and a durable NVMe tier (`diskClock`) with 3-level prefix
  chains, RAM and streamed-durable admission, single-child endpoint row
  compaction, `!row` cascade eviction (`EvictDiskCascade`), duplicate-Put vs
  genuine-Get reuse attribution (tip-only L2 disk `reused` plus L1 RAM
  `arenaReused` and `arenaBase` refresh on RAM-served shared ancestors),
  per-record tier-base stamping, and buddy-arena demotion.
  Verifies 8 invariants across all reachable states: `TypeOK`, `BuddyDisjoint`,
  `PrefixClosure`, `DurabilityClosure`, `ReuseAuthenticity`,
  `ClockMonotonicity`, `ClockIsolation`, and `BaseStampingExact`.

  **Scope bounds:** The TLA+ specification models the two-clock GDSF core
  (clock monotonicity, L1/L2 clock isolation, reuse attribution, row compaction,
  and `!row` cascade eviction). It intentionally omits `#1226`'s
  `Location::promoted` / `nvme_under_pressure()` / unpromoted dirty shedding
  admissibility rules and `#1513`'s handoff-lease and ephemeral-record
  exclusions (`handoff_leased`, `handoff_claiming`, `handoff_ephemeral`,
  `handoff_consumed`), which are covered by Rust unit and integration tests in
  `selene-manager/src/store.rs` and `selene-manager/tests/`, and `RestoreHit`
  over-approximates Rust's `served_pages` grant filter.

- `SeleneManagerGdsfReachability.cfg`:
  Reachability check asserting `NoDiskCascade` (`lastAction # "EvictDiskCascade"`)
  against `SeleneManagerGdsf.tla` to prove `EvictDiskCascade` is reachable within
  `MAX_STEPS = 6` (expected TLC violation, exit code 12).

- `SeleneManagerGdsfSharedClockBug.tla` / `SeleneManagerGdsfSharedClockBug.cfg`:
  Illustrative 4-step trace showing how sharing a single inflation clock between
  L1 RAM demotion and L2 NVMe eviction allows arena-only pressure to contaminate
  the disk admission floor and evict a hot reused durable prefix ahead of a
  newly admitted one-shot prefix (expected TLC violation, exit code 12).

- `store::tests::gdsf_tla_invariant_scenario` (invoked by `check.py`):
  Hand-asserted in-process Rust invariant scenario test (not an
  `Observed`/`AllowedEdge` transition-relation projection) driving real `Store`
  transitions (`make_arena_room` / `Arena::plan_evictions`, `submit_get` ->
  `GetAnswer::Done`, and `make_room_evict`) and asserting the Rust counterparts
  of the TLA+ safety invariants. Pass `--mutations` to reproduce the 7 scoped
  guard-mutation kills in-tree.

## Running Verification

```bash
python3 verification/selene-manager-gdsf/check.py --tlc-jar /path/to/tla2tools.jar
python3 verification/selene-manager-gdsf/check.py --tlc-jar /path/to/tla2tools.jar --mutations
```
