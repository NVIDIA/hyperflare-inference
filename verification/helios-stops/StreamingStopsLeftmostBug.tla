---------------------- MODULE StreamingStopsLeftmostBug ----------------------
(*
 * Negative counterexample model demonstrating that standard leftmost-start
 * matching (`min(start, -len, idx)`) violates the Helios streaming contract
 * `min(end, start, idx)` when an earlier-starting pattern finishes later than
 * a shorter inner pattern (e.g. patterns <<1, 2, 3, 2>> and <<2, 3>> on
 * stream <<1, 2, 3, 2>>).
 *)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS MAX_LEN

SYM == {1, 2, 3}
PATTERNS == << <<1, 2, 3, 2>>, <<2, 3>> >>
NUM_PATTERNS == Len(PATTERNS)

Occurrences(seq) ==
    { <<at + Len(PATTERNS[i]) - 1, at, i>> :
        at \in 1..Len(seq), i \in 1..NUM_PATTERNS }

ValidOccurrences(seq) ==
    { occ \in Occurrences(seq) :
        /\ occ[1] <= Len(seq)
        /\ SubSeq(seq, occ[2], occ[1]) = PATTERNS[occ[3]] }

(* Correct Helios ordering: earliest end, then earliest start, then lowest index. *)
EarliestEndLt(a, b) ==
    \/ a[1] < b[1]
    \/ (a[1] = b[1] /\ a[2] < b[2])
    \/ (a[1] = b[1] /\ a[2] = b[2] /\ a[3] < b[3])

(* Buggy leftmost-longest ordering: earliest start, then longest match, then lowest index. *)
LeftmostLongestLt(a, b) ==
    \/ a[2] < b[2]
    \/ (a[2] = b[2] /\ a[1] > b[1])
    \/ (a[2] = b[2] /\ a[1] = b[1] /\ a[3] < b[3])

VARIABLES stream

Init == stream = <<>>

Next ==
    /\ Len(stream) < MAX_LEN
    /\ \E s \in SYM : stream' = Append(stream, s)

LeftmostMatchesEarliestEnd ==
    LET hits == ValidOccurrences(stream)
    IN hits # {} =>
        LET right == CHOOSE h \in hits : \A o \in hits : h = o \/ EarliestEndLt(h, o)
            buggy == CHOOSE h \in hits : \A o \in hits : h = o \/ LeftmostLongestLt(h, o)
        IN right = buggy

=============================================================================
