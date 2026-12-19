-------------------- MODULE MultiRankGrammarDelivery --------------------
EXTENDS Naturals, Sequences

CONSTANTS MaxSeq, MaxGen
VARIABLE state

Parities == {0, 1}
Ranks == {0, 1}
Masks == 0..3

BoolInt(b) == IF b THEN 1 ELSE 0
IntBool(i) == i = 1
BitVal(r) == IF r = 0 THEN 1 ELSE 2
HasBit(mask, r) == IF r = 0 THEN (mask % 2) = 1 ELSE (mask \div 2) = 1
SetBit(mask, r) == IF HasBit(mask, r) THEN mask ELSE mask + BitVal(r)
ClearBit(mask, r) == IF HasBit(mask, r) THEN mask - BitVal(r) ELSE mask

Initial == [
    frameActive |-> [p \in Parities |-> FALSE],
    frameSeq |-> [p \in Parities |-> 0],
    frameGen |-> [p \in Parities |-> 0],
    frameConstrained |-> [p \in Parities |-> FALSE],
    submitted |-> [p \in Parities |-> 0],
    completed |-> [p \in Parities |-> 0],
    dispatched |-> [p \in Parities |-> FALSE],
    released |-> [p \in Parities |-> FALSE],
    aborted |-> [p \in Parities |-> FALSE],
    cancelled |-> FALSE
]
Init == state = Initial

RankBegin(before, after, rank, seq, constrained) ==
    /\ rank \in Ranks
    /\ seq \in 1..MaxSeq
    /\ constrained \in BOOLEAN
    /\ ~before.cancelled
    /\ LET p == seq % 2
       IN IF ~before.frameActive[p]
          THEN /\ before.frameGen[p] < MaxGen
               /\ after = [before EXCEPT
                    !.frameActive[p] = TRUE,
                    !.frameSeq[p] = seq,
                    !.frameGen[p] = @ + 1,
                    !.frameConstrained[p] = constrained,
                    !.submitted[p] = BitVal(rank),
                    !.completed[p] = 0,
                    !.dispatched[p] = FALSE,
                    !.released[p] = ~constrained,
                    !.aborted[p] = FALSE]
          ELSE /\ ~before.aborted[p]
               /\ before.frameSeq[p] = seq
               /\ before.frameConstrained[p] = constrained
               /\ ~HasBit(before.submitted[p], rank)
               /\ after = [before EXCEPT
                    !.submitted[p] = SetBit(@, rank)]

DispatchWorker(before, after, p) ==
    /\ p \in Parities
    /\ ~before.cancelled
    /\ before.frameActive[p]
    /\ before.frameConstrained[p]
    /\ ~before.aborted[p]
    /\ ~before.dispatched[p]
    /\ ~before.released[p]
    /\ HasBit(before.submitted[p], 0)
    /\ after = [before EXCEPT !.dispatched[p] = TRUE]

PublishReady(before, after, p) ==
    /\ p \in Parities
    /\ before.frameActive[p]
    /\ before.frameConstrained[p]
    /\ before.dispatched[p]
    /\ ~before.released[p]
    /\ after = [before EXCEPT !.released[p] = TRUE]

RankFinish(before, after, rank, p) ==
    /\ rank \in Ranks
    /\ p \in Parities
    /\ before.frameActive[p]
    /\ HasBit(before.submitted[p], rank)
    /\ ~HasBit(before.completed[p], rank)
    /\ before.released[p]
    /\ LET nextComp == SetBit(before.completed[p], rank)
       IN IF nextComp = 3
          THEN after = [before EXCEPT
                !.frameActive[p] = FALSE,
                !.frameSeq[p] = 0,
                !.frameConstrained[p] = FALSE,
                !.submitted[p] = 0,
                !.completed[p] = 0,
                !.dispatched[p] = FALSE,
                !.released[p] = FALSE,
                !.aborted[p] = FALSE]
          ELSE after = [before EXCEPT !.completed[p] = nextComp]

RankAbort(before, after, rank, p) ==
    /\ rank \in Ranks
    /\ p \in Parities
    /\ before.frameActive[p]
    /\ HasBit(before.submitted[p], rank)
    /\ LET shouldRelease == before.frameConstrained[p] /\ ~before.dispatched[p] /\ ~before.released[p]
       IN after = [before EXCEPT
            !.submitted[p] = ClearBit(@, rank),
            !.aborted[p] = TRUE,
            !.released[p] = IF shouldRelease THEN TRUE ELSE @]

Cancel(before, after) ==
    /\ ~before.cancelled
    /\ after = [before EXCEPT
        !.cancelled = TRUE,
        !.released = [p \in Parities |->
            IF before.frameActive[p] /\ before.frameConstrained[p] /\ ~before.released[p] /\ ~before.dispatched[p]
            THEN TRUE ELSE before.released[p]],
        !.aborted = [p \in Parities |->
            IF before.frameActive[p] /\ before.frameConstrained[p] /\ ~before.released[p] /\ ~before.dispatched[p]
            THEN TRUE ELSE before.aborted[p]]]

Next == (\E r \in Ranks, seq \in 1..MaxSeq, c \in BOOLEAN : RankBegin(state, state', r, seq, c))
     \/ (\E p \in Parities : DispatchWorker(state, state', p))
     \/ (\E p \in Parities : PublishReady(state, state', p))
     \/ (\E r \in Ranks, p \in Parities : RankFinish(state, state', r, p))
     \/ (\E r \in Ranks, p \in Parities : RankAbort(state, state', r, p))
     \/ Cancel(state, state')
     \/ UNCHANGED state

WellTyped(st) ==
    /\ st.cancelled \in BOOLEAN
    /\ \A p \in Parities :
        /\ st.frameActive[p] \in BOOLEAN
        /\ st.frameSeq[p] \in 0..MaxSeq
        /\ st.frameGen[p] \in 0..MaxGen
        /\ st.frameConstrained[p] \in BOOLEAN
        /\ st.submitted[p] \in Masks
        /\ st.completed[p] \in Masks
        /\ st.dispatched[p] \in BOOLEAN
        /\ st.released[p] \in BOOLEAN
        /\ st.aborted[p] \in BOOLEAN
        /\ st.frameActive[p] => (st.frameSeq[p] >= 1 /\ st.frameSeq[p] % 2 = p /\ st.frameGen[p] >= 1)
        /\ ~st.frameActive[p] =>
            (st.frameSeq[p] = 0 /\ ~st.frameConstrained[p] /\ st.submitted[p] = 0
             /\ st.completed[p] = 0 /\ ~st.dispatched[p] /\ ~st.released[p] /\ ~st.aborted[p])

NoPrematureReuseAt(st) ==
    \A p \in Parities : st.frameActive[p] => st.completed[p] # 3

AbortedFrameRetainsSlotAt(st) ==
    \A p \in Parities : st.aborted[p] => st.frameActive[p]

CancelReleasesUndispatchedAt(st) ==
    st.cancelled =>
        \A p \in Parities :
            (st.frameActive[p] /\ st.frameConstrained[p]) => (st.released[p] \/ st.dispatched[p])

UnconstrainedAlwaysReadyAt(st) ==
    \A p \in Parities :
        (st.frameActive[p] /\ ~st.frameConstrained[p]) => st.released[p]

DispatchedRequiresConstrainedAt(st) ==
    \A p \in Parities :
        st.dispatched[p] => (st.frameActive[p] /\ st.frameConstrained[p])

ObservedSafe(st) ==
    /\ WellTyped(st)
    /\ NoPrematureReuseAt(st)
    /\ AbortedFrameRetainsSlotAt(st)
    /\ CancelReleasesUndispatchedAt(st)
    /\ UnconstrainedAlwaysReadyAt(st)
    /\ DispatchedRequiresConstrainedAt(st)

TypeOK == WellTyped(state)
NoPrematureReuse == NoPrematureReuseAt(state)
AbortedFrameRetainsSlot == AbortedFrameRetainsSlotAt(state)
CancelReleasesUndispatched == CancelReleasesUndispatchedAt(state)
UnconstrainedAlwaysReady == UnconstrainedAlwaysReadyAt(state)
DispatchedRequiresConstrained == DispatchedRequiresConstrainedAt(state)

Projection(st) == <<
    BoolInt(st.frameActive[0]),
    BoolInt(st.frameActive[1]),
    st.frameSeq[0],
    st.frameSeq[1],
    st.frameGen[0],
    st.frameGen[1],
    BoolInt(st.frameConstrained[0]),
    BoolInt(st.frameConstrained[1]),
    st.submitted[0],
    st.submitted[1],
    st.completed[0],
    st.completed[1],
    BoolInt(st.dispatched[0]),
    BoolInt(st.dispatched[1]),
    BoolInt(st.released[0]),
    BoolInt(st.released[1]),
    BoolInt(st.aborted[0]),
    BoolInt(st.aborted[1]),
    BoolInt(st.cancelled)
>>

Decode(v) == [
    frameActive |-> [p \in Parities |-> IntBool(v[1 + p])],
    frameSeq |-> [p \in Parities |-> v[3 + p]],
    frameGen |-> [p \in Parities |-> v[5 + p]],
    frameConstrained |-> [p \in Parities |-> IntBool(v[7 + p])],
    submitted |-> [p \in Parities |-> v[9 + p]],
    completed |-> [p \in Parities |-> v[11 + p]],
    dispatched |-> [p \in Parities |-> IntBool(v[13 + p])],
    released |-> [p \in Parities |-> IntBool(v[15 + p])],
    aborted |-> [p \in Parities |-> IntBool(v[17 + p])],
    cancelled |-> IntBool(v[19])
]

ObservedState(v) == Decode(v)

AllowedEdge(edge) ==
    LET before == Decode(edge[1])
        action == edge[2]
        after == Decode(edge[3])
    IN /\ Projection(before) = edge[1]
       /\ Projection(after) = edge[3]
       /\ ObservedSafe(before)
       /\ ObservedSafe(after)
       /\ CASE action[1] = 1 -> RankBegin(before, after, action[2], action[3] \div 2, IntBool(action[3] % 2))
         [] action[1] = 2 -> DispatchWorker(before, after, action[2])
         [] action[1] = 3 -> PublishReady(before, after, action[2])
         [] action[1] = 4 -> RankFinish(before, after, action[2], action[3])
         [] action[1] = 5 -> RankAbort(before, after, action[2], action[3])
         [] action[1] = 6 -> Cancel(before, after)
         [] OTHER -> FALSE

Spec == Init /\ [][Next]_state
=============================================================================
