------------------------- MODULE RankProtocol -------------------------
EXTENDS Naturals, Sequences, FiniteSets

CONSTANT MaxSubmissions
VARIABLE state

Peers == {0, 1}
Ranks == {0, 1, 2}
Initial == [submitted |-> 0, removed |-> 0, removedDone |-> {}, queue |-> <<>>,
            zeroPhase |-> 0, zeroPending |-> {}, drained |-> FALSE]
Init == state = Initial

Reserve(before, after, graph, barrier) ==
    /\ before.zeroPhase = 0
    /\ ~before.drained
    /\ before.submitted < MaxSubmissions
    /\ Len(before.queue) < 2
    /\ IF Len(before.queue) = 0 THEN TRUE ELSE before.queue[Len(before.queue)].committed
    /\ graph \in {2, 4} => barrier = 1
    /\ barrier = 0 \/ Len(before.queue) = 0
       \/ (graph \in {1, 2} /\ \A i \in 1..Len(before.queue) :
              before.queue[i].graph = 1 /\ before.queue[i].barrier = 0)
       \/ (graph = 3 /\ \A i \in 1..Len(before.queue) :
              before.queue[i].graph = 3 /\ before.queue[i].barrier = 0)
    /\ \A i \in 1..Len(before.queue) : before.queue[i].barrier = 0
    /\ LET fence == before.submitted + 1
           frame == [fence |-> fence, graph |-> graph, barrier |-> barrier,
                     ready |-> {}, committed |-> FALSE, done |-> {}]
       IN after = [before EXCEPT !.submitted = fence, !.queue = Append(@, frame)]

Ready(before, after, fence, peer) ==
    /\ before.zeroPhase \in {0, 1}
    /\ ~before.drained
    /\ \E i \in 1..Len(before.queue) :
        /\ before.queue[i].fence = fence
        /\ ~before.queue[i].committed
        /\ peer \notin before.queue[i].ready
        /\ after = [before EXCEPT !.queue[i].ready = @ \cup {peer}]

Commit(before, after, fence) ==
    /\ before.zeroPhase = 0
    /\ ~before.drained
    /\ \E i \in 1..Len(before.queue) :
        /\ before.queue[i].fence = fence
        /\ ~before.queue[i].committed
        /\ before.queue[i].ready = Peers
        /\ after = [before EXCEPT !.queue[i].committed = TRUE]

Complete(before, after, fence, rank) ==
    /\ before.zeroPhase \in {0, 1}
    /\ ~before.drained
    /\ (before.zeroPhase = 1 => rank \in {1, 2})
    /\ \E i \in 1..Len(before.queue) :
        /\ before.queue[i].fence = fence
        /\ rank \notin before.queue[i].done
        /\ before.queue[i].committed
        /\ (rank = 0 \/ \A j \in 1..(i - 1) : rank \in before.queue[j].done)
        /\ after = [before EXCEPT !.queue[i].done = @ \cup {rank}]

Remove(before, after) ==
    /\ before.zeroPhase = 0
    /\ ~before.drained
    /\ Len(before.queue) > 0
    /\ Head(before.queue).done = Ranks
    /\ after = [before EXCEPT !.removed = Head(before.queue).fence,
                             !.removedDone = Head(before.queue).done,
                             !.queue = Tail(@)]

\* Out-of-band ZERO_KV_PAGES / ZEROED_KV_PAGES barrier over reclaimed free pages:
\* allowed while frames are in flight; interleaved peer READY/COMPLETE messages
\* continue to apply while waiting for every peer's ZEROED_KV_PAGES reply; local
\* error after broadcast poisons the coordinator and leaves stray ZEROED_KV_PAGES
\* replies that drain_peers_on_close must discard before finishing poisoned drain.
BeginZero(before, after) ==
    /\ before.zeroPhase = 0
    /\ ~before.drained
    /\ after = [before EXCEPT !.zeroPhase = 1, !.zeroPending = Peers]

PeerZeroAck(before, after, peer) ==
    /\ before.zeroPhase = 1
    /\ ~before.drained
    /\ peer \in before.zeroPending
    /\ after = [before EXCEPT !.zeroPending = @ \ {peer}]

FinishZero(before, after) ==
    /\ before.zeroPhase = 1
    /\ ~before.drained
    /\ before.zeroPending = {}
    /\ after = [before EXCEPT !.zeroPhase = 0]

ZeroFailLocal(before, after) ==
    /\ before.zeroPhase = 1
    /\ ~before.drained
    /\ after = [before EXCEPT !.zeroPhase = 2]

DrainStrayZero(before, after, peer) ==
    /\ before.zeroPhase = 2
    /\ ~before.drained
    /\ peer \in before.zeroPending
    /\ after = [before EXCEPT !.zeroPending = @ \ {peer}]

FinishPoisonedDrain(before, after) ==
    /\ before.zeroPhase = 2
    /\ ~before.drained
    /\ before.zeroPending = {}
    /\ after = [before EXCEPT !.drained = TRUE]

Next == (\E graph \in 0..4, barrier \in 0..1 : Reserve(state, state', graph, barrier))
     \/ (\E fence \in 1..MaxSubmissions, peer \in Peers : Ready(state, state', fence, peer))
     \/ (\E fence \in 1..MaxSubmissions : Commit(state, state', fence))
     \/ (\E fence \in 1..MaxSubmissions, rank \in Ranks : Complete(state, state', fence, rank))
     \/ Remove(state, state')
     \/ BeginZero(state, state')
     \/ (\E peer \in Peers : PeerZeroAck(state, state', peer))
     \/ FinishZero(state, state')
     \/ ZeroFailLocal(state, state')
     \/ (\E peer \in Peers : DrainStrayZero(state, state', peer))
     \/ FinishPoisonedDrain(state, state')
     \/ UNCHANGED state

WellTyped(st) ==
    /\ st.submitted \in 0..MaxSubmissions
    /\ st.removed \in 0..st.submitted
    /\ st.removedDone \subseteq Ranks
    /\ Len(st.queue) <= 2
    /\ st.zeroPhase \in 0..2
    /\ st.zeroPending \subseteq Peers
    /\ st.drained \in BOOLEAN
    /\ \A i \in 1..Len(st.queue) :
        /\ st.queue[i].fence \in 1..st.submitted
        /\ st.queue[i].graph \in 0..4
        /\ st.queue[i].barrier \in 0..1
        /\ st.queue[i].ready \subseteq Peers
        /\ st.queue[i].committed \in BOOLEAN
        /\ st.queue[i].done \subseteq Ranks

CommitRequiresEveryPeerAt(st) ==
    \A i \in 1..Len(st.queue) : st.queue[i].committed => st.queue[i].ready = Peers
RemovalRequiresEveryRankAt(st) == st.removed > 0 => st.removedDone = Ranks
OrderedRemovalAt(st) ==
    /\ \A i \in 1..Len(st.queue) : st.queue[i].fence > st.removed
    /\ \A i \in 1..(Len(st.queue) - 1) : st.queue[i].fence < st.queue[i + 1].fence
FeedbackIsExclusiveAt(st) ==
    \A i \in 1..Len(st.queue) :
        /\ (st.queue[i].graph = 4 => st.queue[i].barrier = 1 /\ Len(st.queue) = 1)
        /\ (st.queue[i].barrier = 1 =>
               /\ i = Len(st.queue)
               /\ (i = 2 => st.queue[1].barrier = 0
                         /\ ((st.queue[1].graph = 1 /\ st.queue[2].graph \in {1, 2})
                             \/ (st.queue[1].graph = 3 /\ st.queue[2].graph = 3))))
ZeroIdleHasNoPendingAt(st) ==
    st.zeroPhase = 0 => st.zeroPending = {}
PoisonedDrainConsumesStrayZeroAt(st) ==
    st.drained => st.zeroPhase = 2 /\ st.zeroPending = {}

ObservedSafe(st) ==
    /\ WellTyped(st)
    /\ CommitRequiresEveryPeerAt(st)
    /\ RemovalRequiresEveryRankAt(st)
    /\ OrderedRemovalAt(st)
    /\ FeedbackIsExclusiveAt(st)
    /\ ZeroIdleHasNoPendingAt(st)
    /\ PoisonedDrainConsumesStrayZeroAt(st)

TypeOK == WellTyped(state)
CommitRequiresEveryPeer == CommitRequiresEveryPeerAt(state)
RemovalRequiresEveryRank == RemovalRequiresEveryRankAt(state)
OrderedRemoval == OrderedRemovalAt(state)
FeedbackIsExclusive == FeedbackIsExclusiveAt(state)
ZeroIdleHasNoPending == ZeroIdleHasNoPendingAt(state)
PoisonedDrainConsumesStrayZero == PoisonedDrainConsumesStrayZeroAt(state)

PeerMask(peers) == (IF 0 \in peers THEN 1 ELSE 0) + (IF 1 \in peers THEN 2 ELSE 0)
RankMask(ranks) == PeerMask(ranks) + (IF 2 \in ranks THEN 4 ELSE 0)
Unmask(mask, ids) == {i \in ids : (mask \div (2 ^ i)) % 2 = 1}
Fields(frame) == <<frame.fence, frame.graph, frame.barrier, PeerMask(frame.ready),
                   IF frame.committed THEN 1 ELSE 0, RankMask(frame.done)>>
FrameFields(st, i) == IF i <= Len(st.queue) THEN Fields(st.queue[i]) ELSE <<0, 0, 0, 0, 0, 0>>
Projection(st) == <<st.submitted, st.removed, Len(st.queue)>>
                  \o FrameFields(st, 1) \o FrameFields(st, 2)
                  \o <<st.zeroPhase, PeerMask(st.zeroPending), IF st.drained THEN 1 ELSE 0>>

Decode(v) ==
    LET frame(i) == LET start == 3 + (i - 1) * 6
                    IN [fence |-> v[start + 1], graph |-> v[start + 2],
                        barrier |-> v[start + 3], ready |-> Unmask(v[start + 4], Peers),
                        committed |-> v[start + 5] = 1, done |-> Unmask(v[start + 6], Ranks)]
    IN [submitted |-> v[1], removed |-> v[2], removedDone |-> IF v[2] = 0 THEN {} ELSE Ranks,
        queue |-> IF v[3] = 0 THEN <<>> ELSE IF v[3] = 1 THEN <<frame(1)>> ELSE <<frame(1), frame(2)>>,
        zeroPhase |-> v[16], zeroPending |-> Unmask(v[17], Peers), drained |-> v[18] = 1]

ObservedState(v) == Decode(v)

AllowedEdge(edge) ==
    LET before == Decode(edge[1])
        action == edge[2]
        after == Decode(edge[3])
    IN /\ Projection(before) = edge[1]
       /\ Projection(after) = edge[3]
       /\ ObservedSafe(before)
       /\ ObservedSafe(after)
       /\ CASE action[1] = 1 -> Reserve(before, after, action[2], action[3])
            [] action[1] = 2 -> Ready(before, after, action[2], action[3])
            [] action[1] = 3 -> Commit(before, after, action[2])
            [] action[1] = 4 -> Complete(before, after, action[2], action[3])
            [] action[1] = 5 -> Remove(before, after)
            [] action[1] = 6 -> after = before
            [] action[1] = 7 -> BeginZero(before, after)
            [] action[1] = 8 -> PeerZeroAck(before, after, action[2])
            [] action[1] = 9 -> FinishZero(before, after)
            [] action[1] = 10 -> ZeroFailLocal(before, after)
            [] action[1] = 11 -> DrainStrayZero(before, after, action[2])
            [] action[1] = 12 -> FinishPoisonedDrain(before, after)
            [] OTHER -> FALSE

Spec == Init /\ [][Next]_state
=============================================================================
