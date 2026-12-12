--------------------------- MODULE StreamingStops ---------------------------
(*
 * Bounded formal verification of incremental failure-link streaming stop
 * matching (`helios/src/server/stops.rs`) against the batch/legacy
 * `min(end, start, stop_idx)` specification.
 *
 * Proves that under arbitrary chunk partitions (including empty chunks,
 * overlapping prefixes, suffix-in-suffix patterns, and duplicate stops),
 * the zero-buffer incremental automaton tracking only `(acState, acHeldLen)`
 * agrees step-for-step with the buffered legacy oracle and the single-chunk
 * batch specification.
 *)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS MAX_LEN

SYM == {1, 2, 3}

(*
 * Pattern set exercising all tie-break and overlap regimes:
 *   1: <<1, 2, 3, 2>>  (non-terminal state <<1, 2, 3>> wins via inherited fail-link <<2, 3>>, emitting <<1>>)
 *   2: <<2, 3>>        (earlier-ending inner match; also duplicated by 4)
 *   3: <<3, 2, 3>>     (same end as 2 on <<3, 2, 3>>, must beat 2 via longer len)
 *   4: <<2, 3>>        (duplicate of 2, must lose via higher index)
 *)
PATTERNS == << <<1, 2, 3, 2>>, <<2, 3>>, <<3, 2, 3>>, <<2, 3>> >>
NUM_PATTERNS == Len(PATTERNS)

IsSuffix(suf, seq) ==
    /\ Len(suf) <= Len(seq)
    /\ SubSeq(seq, Len(seq) - Len(suf) + 1, Len(seq)) = suf

Prefixes ==
    UNION { { SubSeq(PATTERNS[i], 1, k) : k \in 0..Len(PATTERNS[i]) } : i \in 1..NUM_PATTERNS }

MatchingIndices(seq) ==
    { i \in 1..NUM_PATTERNS : IsSuffix(PATTERNS[i], seq) }

(* Best stop ending at state `seq`: max length, tie-broken by min index. *)
BetterStop(i, j) ==
    \/ Len(PATTERNS[i]) > Len(PATTERNS[j])
    \/ (Len(PATTERNS[i]) = Len(PATTERNS[j]) /\ i < j)

BestMatchAtState(seq) ==
    IF MatchingIndices(seq) = {} THEN 0
    ELSE CHOOSE i \in MatchingIndices(seq) :
        \A j \in MatchingIndices(seq) : i = j \/ BetterStop(i, j)

(* Failure-link transition: longest prefix in Prefixes that is a suffix of Append(st, sym). *)
StepState(st, sym) ==
    LET cand == { p \in Prefixes : IsSuffix(p, Append(st, sym)) }
    IN CHOOSE p \in cand : \A q \in cand : Len(p) >= Len(q)

(* Incremental automaton evaluation over a chunk of length 0..3. *)
RECURSIVE RunAcChunk(_, _, _, _)
RunAcChunk(st, prevHeld, chunk, pos) ==
    IF pos > Len(chunk) THEN
        LET retain == Len(st)
            total == prevHeld + Len(chunk)
        IN [matched |-> FALSE, stop |-> 0, visible |-> total - retain,
            nextState |-> st, nextHeld |-> retain]
    ELSE
        LET next == StepState(st, chunk[pos])
            win == BestMatchAtState(next)
        IN IF win # 0 THEN
            LET endPos == prevHeld + pos
                vis == endPos - Len(PATTERNS[win])
            IN [matched |-> TRUE, stop |-> win, visible |-> vis,
                nextState |-> <<>>, nextHeld |-> 0]
           ELSE
            RunAcChunk(next, prevHeld, chunk, pos + 1)

(* Independent legacy/batch specification: min(end, start, stop_idx) over a sequence. *)
Occurrences(seq) ==
    { <<at + Len(PATTERNS[i]) - 1, at, i>> :
        at \in 1..Len(seq), i \in 1..NUM_PATTERNS }

ValidOccurrences(seq) ==
    { occ \in Occurrences(seq) :
        /\ occ[1] <= Len(seq)
        /\ SubSeq(seq, occ[2], occ[1]) = PATTERNS[occ[3]] }

LexLt3(a, b) ==
    \/ a[1] < b[1]
    \/ (a[1] = b[1] /\ a[2] < b[2])
    \/ (a[1] = b[1] /\ a[2] = b[2] /\ a[3] < b[3])

ProperPrefixLengths(seq) ==
    { d \in 1..Len(seq) :
        \E i \in 1..NUM_PATTERNS :
            /\ d < Len(PATTERNS[i])
            /\ IsSuffix(SubSeq(PATTERNS[i], 1, d), seq) }

MaxRetain(seq) ==
    IF ProperPrefixLengths(seq) = {} THEN 0
    ELSE CHOOSE d \in ProperPrefixLengths(seq) :
        \A e \in ProperPrefixLengths(seq) : d >= e

BatchSpec(seq) ==
    LET hits == ValidOccurrences(seq)
    IN IF hits # {} THEN
        LET best == CHOOSE h \in hits : \A o \in hits : h = o \/ LexLt3(h, o)
        IN [matched |-> TRUE, stop |-> best[3], visible |-> best[2] - 1, held |-> <<>>]
       ELSE
        LET r == MaxRetain(seq)
        IN [matched |-> FALSE, stop |-> 0, visible |-> Len(seq) - r,
            held |-> IF r = 0 THEN <<>> ELSE SubSeq(seq, Len(seq) - r + 1, Len(seq))]

Chunks ==
    { <<>> }
    \cup { <<a>> : a \in SYM }
    \cup { <<a, b>> : a \in SYM, b \in SYM }
    \cup { <<a, b, c>> : a \in SYM, b \in SYM, c \in SYM }

VARIABLES
    stream,
    finished,
    acState,
    acHeldLen,
    acVisibleLen,
    acMatched,
    acMatchedStop,
    oracleHeld,
    oracleVisibleLen,
    oracleMatched,
    oracleMatchedStop

vars == <<stream, finished, acState, acHeldLen, acVisibleLen, acMatched, acMatchedStop,
          oracleHeld, oracleVisibleLen, oracleMatched, oracleMatchedStop>>

Init ==
    /\ stream = <<>>
    /\ finished = FALSE
    /\ acState = <<>>
    /\ acHeldLen = 0
    /\ acVisibleLen = 0
    /\ acMatched = FALSE
    /\ acMatchedStop = 0
    /\ oracleHeld = <<>>
    /\ oracleVisibleLen = 0
    /\ oracleMatched = FALSE
    /\ oracleMatchedStop = 0

PushChunk(chunk) ==
    /\ ~finished
    /\ Len(stream) + Len(chunk) <= MAX_LEN
    /\ stream' = stream \o chunk
    /\ finished' = FALSE
    /\ IF acMatched THEN
        /\ UNCHANGED <<acState, acHeldLen, acVisibleLen, acMatched, acMatchedStop>>
       ELSE
        LET r == RunAcChunk(acState, acHeldLen, chunk, 1)
        IN /\ acState' = r.nextState
           /\ acHeldLen' = r.nextHeld
           /\ acVisibleLen' = acVisibleLen + r.visible
           /\ acMatched' = r.matched
           /\ acMatchedStop' = r.stop
    /\ IF oracleMatched THEN
        /\ UNCHANGED <<oracleHeld, oracleVisibleLen, oracleMatched, oracleMatchedStop>>
       ELSE
        LET combined == oracleHeld \o chunk
            b == BatchSpec(combined)
        IN /\ oracleHeld' = b.held
           /\ oracleVisibleLen' = oracleVisibleLen + b.visible
           /\ oracleMatched' = b.matched
           /\ oracleMatchedStop' = b.stop

Finish ==
    /\ ~finished
    /\ finished' = TRUE
    /\ UNCHANGED <<stream, acMatched, acMatchedStop, oracleMatched, oracleMatchedStop>>
    /\ IF acMatched THEN
        /\ UNCHANGED <<acState, acHeldLen, acVisibleLen>>
       ELSE
        /\ acVisibleLen' = acVisibleLen + acHeldLen
        /\ acHeldLen' = 0
        /\ acState' = <<>>
    /\ IF oracleMatched THEN
        /\ UNCHANGED <<oracleHeld, oracleVisibleLen>>
       ELSE
        /\ oracleVisibleLen' = oracleVisibleLen + Len(oracleHeld)
        /\ oracleHeld' = <<>>

Next ==
    \/ \E chunk \in Chunks : PushChunk(chunk)
    \/ Finish

TypeOK ==
    /\ finished \in BOOLEAN
    /\ acState \in Prefixes
    /\ acHeldLen \in 0..MAX_LEN
    /\ acVisibleLen \in 0..MAX_LEN
    /\ acMatched \in BOOLEAN
    /\ acMatchedStop \in 0..NUM_PATTERNS
    /\ oracleMatched \in BOOLEAN
    /\ oracleMatchedStop \in 0..NUM_PATTERNS

MatchedEquivalence ==
    /\ acMatched = oracleMatched
    /\ acMatchedStop = oracleMatchedStop

VisibleLenEquivalence ==
    acVisibleLen = oracleVisibleLen

HeldLenEquivalence ==
    /\ acHeldLen = Len(oracleHeld)
    /\ (~acMatched /\ ~finished) => (acState = oracleHeld /\ acHeldLen = Len(acState))

PrefixConservation ==
    /\ (~acMatched /\ ~finished) => (acVisibleLen + acHeldLen = Len(stream))
    /\ (acMatched) => (acVisibleLen <= Len(stream) /\ acHeldLen = 0)
    /\ (finished /\ ~acMatched) => (acVisibleLen = Len(stream) /\ acHeldLen = 0)

BatchEquivalence ==
    LET b == BatchSpec(stream)
    IN /\ (acMatched => (b.matched /\ acVisibleLen = b.visible /\ acMatchedStop = b.stop))
       /\ (~acMatched => ~b.matched)
       /\ (finished /\ ~acMatched => acVisibleLen = Len(stream))

=============================================================================
