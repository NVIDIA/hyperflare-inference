-------------------- MODULE MultiRankGrammarDelivery --------------------
EXTENDS Naturals, Sequences

CONSTANTS MaxSeq
VARIABLE state

Ranks == {0, 1}
Parities == {0, 1}
AllRanksMask == 3

BoolInt(b) == IF b THEN 1 ELSE 0
IntBool(i) == i = 1
RankBit(r) == IF r = 0 THEN 1 ELSE 2
HasBit(mask, r) == IF r = 0 THEN (mask % 2) = 1 ELSE (mask \div 2) = 1

Initial == [
    nextSeq |-> 0,
    frameActive |-> [p \in Parities |-> FALSE],
    frameSeq |-> [p \in Parities |-> 0],
    frameGen |-> [p \in Parities |-> 0],
    frameConstrained |-> [p \in Parities |-> FALSE],
    frameStarted |-> [p \in Parities |-> 0],
    frameFinished |-> [p \in Parities |-> 0],
    frameAborted |-> [p \in Parities |-> 0],
    frameReady |-> [p \in Parities |-> FALSE],
    frameNeedsCancelRelease |-> [p \in Parities |-> FALSE],
    cancelReleased |-> [p \in Parities |-> FALSE],
    peerActive |-> [p \in Parities |-> FALSE],
    peerSeq |-> [p \in Parities |-> 0],
    peerConstrained |-> [p \in Parities |-> FALSE],
    peerDelivered |-> [p \in Parities |-> FALSE],
    cancelled |-> FALSE
]

Init == state = Initial

BeginRank(before, after, seq, r, constrained) ==
    /\ r \in Ranks
    /\ constrained \in BOOLEAN
    /\ seq \in 1..MaxSeq
    /\ ~before.cancelled
    /\ LET p == seq % 2
           bit == RankBit(r)
       IN IF before.frameActive[p] THEN
              /\ before.frameSeq[p] = seq
              /\ ~HasBit(before.frameStarted[p], r)
              /\ before.frameAborted[p] = 0
              /\ constrained = before.frameConstrained[p]
              /\ after = [before EXCEPT !.frameStarted[p] = @ + bit]
          ELSE
              /\ seq = before.nextSeq + 1
              /\ after = [before EXCEPT
                      !.nextSeq = seq,
                      !.frameActive[p] = TRUE,
                      !.frameSeq[p] = seq,
                      !.frameGen[p] = @ + 1,
                      !.frameConstrained[p] = constrained,
                      !.frameStarted[p] = bit,
                      !.frameFinished[p] = 0,
                      !.frameAborted[p] = 0,
                      !.frameReady[p] = ~constrained,
                      !.frameNeedsCancelRelease[p] = constrained]

AbortRank(before, after, p, r) ==
    /\ p \in Parities
    /\ r \in Ranks
    /\ before.frameActive[p]
    /\ HasBit(before.frameStarted[p], r)
    /\ ~HasBit(before.frameFinished[p], r)
    /\ ~HasBit(before.frameAborted[p], r)
    /\ LET aborted == before.frameAborted[p] + RankBit(r)
           retired == (before.frameFinished[p] + aborted) = AllRanksMask
       IN after = [before EXCEPT
               !.frameAborted[p] = IF retired THEN 0 ELSE aborted,
               !.frameStarted[p] = IF retired THEN 0 ELSE @,
               !.frameFinished[p] = IF retired THEN 0 ELSE @,
               !.frameActive[p] = ~retired,
               !.frameSeq[p] = IF retired THEN 0 ELSE @,
               !.frameConstrained[p] = IF retired THEN FALSE ELSE @,
               !.frameReady[p] = IF retired THEN FALSE ELSE @]

PublishReady(before, after, p) ==
    /\ p \in Parities
    /\ ~before.cancelled
    /\ before.frameActive[p]
    /\ before.frameConstrained[p]
    /\ ~before.frameReady[p]
    /\ HasBit(before.frameStarted[p], 0)
    /\ after = [before EXCEPT
            !.frameReady[p] = TRUE,
            !.frameNeedsCancelRelease[p] = FALSE]

FinishRank(before, after, p, r) ==
    /\ p \in Parities
    /\ r \in Ranks
    /\ before.frameActive[p]
    /\ HasBit(before.frameStarted[p], r)
    /\ ~HasBit(before.frameFinished[p], r)
    /\ ~HasBit(before.frameAborted[p], r)
    /\ before.frameReady[p]
    /\ LET finished == before.frameFinished[p] + RankBit(r)
           retired == (finished + before.frameAborted[p]) = AllRanksMask
       IN after = [before EXCEPT
               !.frameFinished[p] = IF retired THEN 0 ELSE finished,
               !.frameStarted[p] = IF retired THEN 0 ELSE @,
               !.frameAborted[p] = IF retired THEN 0 ELSE @,
               !.frameActive[p] = ~retired,
               !.frameSeq[p] = IF retired THEN 0 ELSE @,
               !.frameConstrained[p] = IF retired THEN FALSE ELSE @,
               !.frameReady[p] = IF retired THEN FALSE ELSE @]

PeerBegin(before, after, seq, constrained) ==
    /\ seq \in 1..MaxSeq
    /\ constrained \in BOOLEAN
    /\ ~before.cancelled
    /\ LET p == seq % 2
       IN /\ ~before.peerActive[p]
          /\ before.frameActive[p]
          /\ before.frameSeq[p] = seq
          /\ before.frameConstrained[p] = constrained
          /\ after = [before EXCEPT
                  !.peerActive[p] = TRUE,
                  !.peerSeq[p] = seq,
                  !.peerConstrained[p] = constrained,
                  !.peerDelivered[p] = ~constrained]

PeerDeliver(before, after, p) ==
    /\ p \in Parities
    /\ ~before.cancelled
    /\ before.peerActive[p]
    /\ before.peerConstrained[p]
    /\ ~before.peerDelivered[p]
    /\ before.frameActive[p]
    /\ before.frameSeq[p] = before.peerSeq[p]
    /\ before.frameReady[p]
    /\ after = [before EXCEPT !.peerDelivered[p] = TRUE]

PeerFinish(before, after, p) ==
    /\ p \in Parities
    /\ before.peerActive[p]
    /\ before.peerDelivered[p]
    /\ after = [before EXCEPT
            !.peerActive[p] = FALSE,
            !.peerSeq[p] = 0,
            !.peerConstrained[p] = FALSE,
            !.peerDelivered[p] = FALSE]

Cancel(before, after) ==
    /\ ~before.cancelled
    /\ after = [before EXCEPT !.cancelled = TRUE]

CancelRelease(before, after, p) ==
    /\ p \in Parities
    /\ before.cancelled
    /\ ~before.cancelReleased[p]
    /\ after = [before EXCEPT
            !.cancelReleased[p] = TRUE,
            !.frameNeedsCancelRelease[p] = FALSE,
            !.frameReady[p] = IF before.frameActive[p] THEN TRUE ELSE before.frameReady[p]]

PeerCancelRelease(before, after, p) ==
    /\ p \in Parities
    /\ before.cancelled
    /\ before.peerActive[p]
    /\ before.peerConstrained[p]
    /\ ~before.peerDelivered[p]
    /\ after = [before EXCEPT !.peerDelivered[p] = TRUE]

DrainedIdle(before, after) ==
    /\ \A p \in Parities :
        before.frameActive[p] =>
            before.frameStarted[p] = before.frameFinished[p] + before.frameAborted[p]
    /\ ~before.peerActive[0] /\ ~before.peerActive[1]
    /\ after = before

Next == (\E seq \in 1..MaxSeq, r \in Ranks, c \in BOOLEAN : BeginRank(state, state', seq, r, c))
     \/ (\E p \in Parities, r \in Ranks : AbortRank(state, state', p, r))
     \/ (\E p \in Parities : PublishReady(state, state', p))
     \/ (\E p \in Parities, r \in Ranks : FinishRank(state, state', p, r))
     \/ (\E seq \in 1..MaxSeq, c \in BOOLEAN : PeerBegin(state, state', seq, c))
     \/ (\E p \in Parities : PeerDeliver(state, state', p))
     \/ (\E p \in Parities : PeerFinish(state, state', p))
     \/ Cancel(state, state')
     \/ (\E p \in Parities : CancelRelease(state, state', p))
     \/ (\E p \in Parities : PeerCancelRelease(state, state', p))
     \/ DrainedIdle(state, state')

WellTyped(st) ==
    /\ st.nextSeq \in 0..MaxSeq
    /\ st.cancelled \in BOOLEAN
    /\ \A p \in Parities :
        /\ st.frameActive[p] \in BOOLEAN
        /\ st.frameSeq[p] \in 0..MaxSeq
        /\ st.frameGen[p] \in 0..MaxSeq
        /\ st.frameConstrained[p] \in BOOLEAN
        /\ st.frameStarted[p] \in 0..AllRanksMask
        /\ st.frameFinished[p] \in 0..AllRanksMask
        /\ st.frameAborted[p] \in 0..AllRanksMask
        /\ st.frameReady[p] \in BOOLEAN
        /\ st.frameNeedsCancelRelease[p] \in BOOLEAN
        /\ st.cancelReleased[p] \in BOOLEAN
        /\ st.peerActive[p] \in BOOLEAN
        /\ st.peerSeq[p] \in 0..MaxSeq
        /\ st.peerConstrained[p] \in BOOLEAN
        /\ st.peerDelivered[p] \in BOOLEAN
        /\ st.frameActive[p] => (st.frameSeq[p] \in 1..st.nextSeq
                                  /\ st.frameSeq[p] % 2 = p
                                  /\ st.frameStarted[p] > 0)
        /\ ~st.frameActive[p] => (st.frameSeq[p] = 0
                                   /\ st.frameStarted[p] = 0
                                   /\ st.frameFinished[p] = 0
                                   /\ st.frameAborted[p] = 0
                                   /\ ~st.frameConstrained[p]
                                   /\ ~st.frameReady[p])
        /\ st.peerActive[p] => (st.peerSeq[p] \in 1..st.nextSeq /\ st.peerSeq[p] % 2 = p)
        /\ ~st.peerActive[p] => (st.peerSeq[p] = 0 /\ ~st.peerConstrained[p] /\ ~st.peerDelivered[p])
        /\ st.cancelReleased[p] => st.cancelled
        /\ st.frameNeedsCancelRelease[p] => (st.frameGen[p] > 0 /\ ~st.frameReady[p])

DisjointFinishAbortAt(st) ==
    \A p \in Parities :
        st.frameActive[p] =>
            /\ \A r \in Ranks :
                /\ HasBit(st.frameFinished[p], r) => HasBit(st.frameStarted[p], r)
                /\ HasBit(st.frameAborted[p], r) => HasBit(st.frameStarted[p], r)
                /\ ~(HasBit(st.frameFinished[p], r) /\ HasBit(st.frameAborted[p], r))
            /\ (st.frameFinished[p] + st.frameAborted[p]) < AllRanksMask

NoLateActivationAfterCancelReleaseAt(st) ==
    \A p \in Parities :
        ~(st.frameActive[p] /\ ~st.frameReady[p] /\ st.cancelReleased[p])

NoUnreleasedWaitAfterCancelReleaseAt(st) ==
    \A p \in Parities :
        st.cancelReleased[p] => ~st.frameNeedsCancelRelease[p]

UnconstrainedImmediateReadyAt(st) ==
    \A p \in Parities :
        /\ (st.frameActive[p] /\ ~st.frameConstrained[p]) => st.frameReady[p]
        /\ (st.peerActive[p] /\ ~st.peerConstrained[p]) => st.peerDelivered[p]

ObservedSafe(st) ==
    /\ WellTyped(st)
    /\ DisjointFinishAbortAt(st)
    /\ NoLateActivationAfterCancelReleaseAt(st)
    /\ NoUnreleasedWaitAfterCancelReleaseAt(st)
    /\ UnconstrainedImmediateReadyAt(st)

TypeOK == WellTyped(state)
DisjointFinishAbort == DisjointFinishAbortAt(state)
NoLateActivationAfterCancelRelease == NoLateActivationAfterCancelReleaseAt(state)
NoUnreleasedWaitAfterCancelRelease == NoUnreleasedWaitAfterCancelReleaseAt(state)
UnconstrainedImmediateReady == UnconstrainedImmediateReadyAt(state)

Projection(st) == <<
    st.nextSeq,
    BoolInt(st.frameActive[0]),
    BoolInt(st.frameActive[1]),
    st.frameSeq[0],
    st.frameSeq[1],
    st.frameGen[0],
    st.frameGen[1],
    BoolInt(st.frameConstrained[0]),
    BoolInt(st.frameConstrained[1]),
    st.frameStarted[0],
    st.frameStarted[1],
    st.frameFinished[0],
    st.frameFinished[1],
    st.frameAborted[0],
    st.frameAborted[1],
    BoolInt(st.frameReady[0]),
    BoolInt(st.frameReady[1]),
    BoolInt(st.cancelReleased[0]),
    BoolInt(st.cancelReleased[1]),
    BoolInt(st.peerActive[0]),
    BoolInt(st.peerActive[1]),
    st.peerSeq[0],
    st.peerSeq[1],
    BoolInt(st.peerConstrained[0]),
    BoolInt(st.peerConstrained[1]),
    BoolInt(st.peerDelivered[0]),
    BoolInt(st.peerDelivered[1]),
    BoolInt(st.cancelled),
    BoolInt(st.frameNeedsCancelRelease[0]),
    BoolInt(st.frameNeedsCancelRelease[1])
>>

Decode(v) == [
    nextSeq |-> v[1],
    frameActive |-> [p \in Parities |-> IntBool(v[2 + p])],
    frameSeq |-> [p \in Parities |-> v[4 + p]],
    frameGen |-> [p \in Parities |-> v[6 + p]],
    frameConstrained |-> [p \in Parities |-> IntBool(v[8 + p])],
    frameStarted |-> [p \in Parities |-> v[10 + p]],
    frameFinished |-> [p \in Parities |-> v[12 + p]],
    frameAborted |-> [p \in Parities |-> v[14 + p]],
    frameReady |-> [p \in Parities |-> IntBool(v[16 + p])],
    cancelReleased |-> [p \in Parities |-> IntBool(v[18 + p])],
    peerActive |-> [p \in Parities |-> IntBool(v[20 + p])],
    peerSeq |-> [p \in Parities |-> v[22 + p]],
    peerConstrained |-> [p \in Parities |-> IntBool(v[24 + p])],
    peerDelivered |-> [p \in Parities |-> IntBool(v[26 + p])],
    cancelled |-> IntBool(v[28]),
    frameNeedsCancelRelease |-> [p \in Parities |-> IntBool(v[29 + p])]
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
       /\ CASE action[1] = 1 -> BeginRank(before, after, action[2], action[3] \div 2, IntBool(action[3] % 2))
         [] action[1] = 2 -> AbortRank(before, after, action[2], action[3])
         [] action[1] = 3 -> PublishReady(before, after, action[2])
         [] action[1] = 4 -> FinishRank(before, after, action[2], action[3])
         [] action[1] = 5 -> PeerBegin(before, after, action[2], IntBool(action[3]))
         [] action[1] = 6 -> PeerDeliver(before, after, action[2])
         [] action[1] = 7 -> PeerFinish(before, after, action[2])
         [] action[1] = 8 -> Cancel(before, after)
         [] action[1] = 9 -> CancelRelease(before, after, action[2])
         [] action[1] = 10 -> PeerCancelRelease(before, after, action[2])
         [] OTHER -> FALSE

Spec == Init /\ [][Next]_state
=============================================================================
