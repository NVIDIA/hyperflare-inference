# Streaming Stop-Sequence Automaton Verification

Bounded TLA+ models for `StringStops` (sticky earliest-end byte-matching
semantics) in `helios/src/server/stops.rs`. Non-sticky `TokenStops` reset and
head-pointer compaction semantics are covered by exhaustive and randomized Rust
differential tests in `helios/src/server/stops.rs`.

## Models

- `StreamingStops.tla` / `StreamingStops.cfg`:
  Exhaustively explores all streams up to `MAX_LEN = 8` over a 3-symbol
  alphabet under arbitrary chunk partitions (lengths 0, 1, 2, 3) against a
  4-pattern set exercising earlier-end inner matches (`<<1,2,3,2>>` vs
  `<<2,3>>`), inherited failure-link output propagation (`<<1,2,3>>` inside `<<1,2,3,2>>`), same-end earliest-start tie-breaking (`<<3,2,3>>` vs `<<2,3>>`),
  and duplicate lowest-index tie-breaking (`<<2,3>>` at indices 2 and 4).
  Verifies step-for-step equivalence between the zero-buffer incremental
  automaton (`acState`, `acHeldLen`), the incremental legacy oracle, and the
  single-chunk batch specification across 6 invariants:
  `TypeOK`, `MatchedEquivalence`, `VisibleLenEquivalence`,
  `HeldLenEquivalence`, `PrefixConservation`, and `BatchEquivalence`.

- `StreamingStopsLeftmostBug.tla` / `StreamingStopsLeftmostBug.cfg`:
  Negative counterexample model proving that standard leftmost-longest matching
  diverges from Helios earliest-end streaming semantics on `<<1, 2, 3, 2>>`.

## Running TLC

Executed in CI via `.github/workflows/formal-verification.yml`:

```bash
python3 verification/helios-stops/check.py --tlc-jar /path/to/tla2tools.jar
```

Or invoke TLC directly:

```bash
java -Xmx1g -XX:+UseParallelGC -cp /path/to/tla2tools.jar tlc2.TLC -workers 1 \
  -metadir /tmp/helios-stops-states -deadlock \
  -config verification/helios-stops/StreamingStops.cfg \
  verification/helios-stops/StreamingStops.tla

java -Xmx1g -XX:+UseParallelGC -cp /path/to/tla2tools.jar tlc2.TLC -workers 1 \
  -metadir /tmp/helios-stops-states -deadlock \
  -config verification/helios-stops/StreamingStopsLeftmostBug.cfg \
  verification/helios-stops/StreamingStopsLeftmostBug.tla
```
