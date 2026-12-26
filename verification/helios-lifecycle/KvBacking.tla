-------------------------- MODULE KvBacking --------------------------
EXTENDS Naturals, Integers, Sequences

VARIABLE state

Limits == 1..3
Demands(n) == {0} \cup ((n + 1)..3)
Make(n, owners, busy, need, failed) ==
    <<n, owners, 2^n - 1 - owners, busy, need, failed>>

Init == \E n \in Limits, busy \in 0..1 :
          \E owners \in 0..(2^n - 1), need \in Demands(n) :
              state = Make(n, owners, busy, need, 0)

\* Action outcome: 0 rejected before callback, 1 unchanged, 2 committed,
\* 3 callback failed with the affected suffix still inaccessible.
Outcome(s, n, fault) ==
    IF s[4] = 1 \/ n < s[5] \/ s[2] >= 2^n THEN 0
    ELSE IF n = s[1] THEN 1 ELSE IF fault = 0 THEN 2 ELSE 3

Resize(s, n, outcome) ==
    CASE outcome = 2 -> Make(n, s[2], s[4], 0, 0)
      [] outcome = 3 -> Make(IF n < s[1] THEN n ELSE s[1], s[2], s[4], s[5], 1)
      [] OTHER -> s

Next == /\ state[6] = 0
        /\ \E n \in Limits, fault \in 0..1 :
            state' = Resize(state, n, Outcome(state, n, fault))
Spec == Init /\ [][Next]_state

PagePartition == /\ state[1] \in Limits
                 /\ state[2] \in 0..(2^state[1] - 1)
                 /\ state[3] = 2^state[1] - 1 - state[2]
                 /\ state[5] \in Demands(state[1])

ObservedState(v) == v
AllowedEdge(edge) ==
    LET s == edge[1]
        a == edge[2]
    IN /\ a[3] = Outcome(s, a[1], a[2])
       /\ edge[3] = Resize(s, a[1], a[3])
======================================================================
