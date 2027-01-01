------------------------- MODULE EngramDelivery -------------------------
EXTENDS Naturals, Sequences

CONSTANTS MaxSeq
VARIABLE state

Parities == {0, 1}

GpuIdle == 0
GpuQueued == 1
GpuWaiting == 2
GpuRunning == 3
GpuResetDone == 4

WorkerIdle == 0
WorkerPending == 1
WorkerWriting == 2
WorkerSignaled == 3

BoolInt(b) == IF b THEN 1 ELSE 0
IntBool(i) == i = 1
Other(p) == 1 - p

Initial == [
    submitted |-> 0,
    completed |-> 0,
    freeWord |-> 0,
    readyWord |-> 0,
    cancelled |-> FALSE,
    retired |-> FALSE,
    frameActive |-> [p \in Parities |-> FALSE],
    frameSeq |-> [p \in Parities |-> 0],
    gpuStage |-> [p \in Parities |-> GpuIdle],
    workerStage |-> [p \in Parities |-> WorkerIdle],
    frameError |-> [p \in Parities |-> FALSE]
]
Init == state = Initial

EarlierGpuResetDone(st, p) ==
    LET q == Other(p)
    IN ~st.frameActive[q] \/ st.frameSeq[q] > st.frameSeq[p] \/ st.gpuStage[q] = GpuResetDone

EarlierWorkerDone(st, p) ==
    LET q == Other(p)
    IN ~st.frameActive[q] \/ st.frameSeq[q] > st.frameSeq[p] \/ st.workerStage[q] = WorkerSignaled

Enqueue(before, after) ==
    /\ ~before.cancelled
    /\ ~before.retired
    /\ ~before.frameError[0]
    /\ ~before.frameError[1]
    /\ before.submitted < MaxSeq
    /\ LET seq == before.submitted + 1
           p == seq % 2
       IN /\ ~before.frameActive[p]
          /\ after = [before EXCEPT !.submitted = seq,
                                    !.frameActive[p] = TRUE,
                                    !.frameSeq[p] = seq,
                                    !.gpuStage[p] = GpuQueued,
                                    !.workerStage[p] = WorkerPending,
                                    !.frameError[p] = FALSE]

GpuPublishFree(before, after, p) ==
    /\ p \in Parities
    /\ before.frameActive[p]
    /\ before.gpuStage[p] = GpuQueued
    /\ EarlierGpuResetDone(before, p)
    /\ after = [before EXCEPT !.freeWord = before.frameSeq[p],
                              !.gpuStage[p] = GpuWaiting]

WorkerStartWrite(before, after, p) ==
    /\ p \in Parities
    /\ ~before.cancelled
    /\ ~before.retired
    /\ before.frameActive[p]
    /\ before.workerStage[p] = WorkerPending
    /\ EarlierWorkerDone(before, p)
    /\ before.freeWord >= before.frameSeq[p]
    /\ after = [before EXCEPT !.workerStage[p] = WorkerWriting]

WorkerFinishWriteAndSignal(before, after, p) ==
    /\ p \in Parities
    /\ before.frameActive[p]
    /\ before.workerStage[p] = WorkerWriting
    /\ before.freeWord >= before.frameSeq[p]
    /\ after = [before EXCEPT !.workerStage[p] = WorkerSignaled,
                              !.readyWord = 1]

WorkerFailAndSignal(before, after, p) ==
    /\ p \in Parities
    /\ before.frameActive[p]
    /\ before.workerStage[p] = WorkerPending
    /\ EarlierWorkerDone(before, p)
    /\ before.freeWord >= before.frameSeq[p]
    /\ after = [before EXCEPT !.workerStage[p] = WorkerSignaled,
                              !.frameError[p] = TRUE,
                              !.cancelled = TRUE,
                              !.readyWord = 1]

GpuPassWait(before, after, p) ==
    /\ p \in Parities
    /\ before.frameActive[p]
    /\ before.gpuStage[p] = GpuWaiting
    /\ before.readyWord = 1
    /\ EarlierGpuResetDone(before, p)
    /\ after = [before EXCEPT !.gpuStage[p] = GpuRunning]

GpuFinishAndReset(before, after, p) ==
    /\ p \in Parities
    /\ before.frameActive[p]
    /\ before.gpuStage[p] = GpuRunning
    /\ after = [before EXCEPT !.gpuStage[p] = GpuResetDone,
                              !.readyWord = 0]

FinishFrame(before, after, p) ==
    /\ p \in Parities
    /\ before.frameActive[p]
    /\ before.gpuStage[p] = GpuResetDone
    /\ before.workerStage[p] = WorkerSignaled
    /\ before.frameSeq[p] = before.completed + 1
    /\ after = [before EXCEPT !.completed = before.frameSeq[p],
                              !.frameActive[p] = FALSE,
                              !.frameSeq[p] = 0,
                              !.gpuStage[p] = GpuIdle,
                              !.workerStage[p] = WorkerIdle,
                              !.frameError[p] = FALSE]

Cancel(before, after) ==
    /\ ~before.cancelled
    /\ after = [before EXCEPT !.cancelled = TRUE]

Retire(before, after) ==
    /\ ~before.retired
    /\ \A p \in Parities : before.frameActive[p] => before.gpuStage[p] = GpuResetDone
    /\ after = [before EXCEPT !.retired = TRUE]

DrainedIdle(before, after) ==
    /\ ~before.frameActive[0]
    /\ ~before.frameActive[1]
    /\ after = before

Next == Enqueue(state, state')
     \/ (\E p \in Parities : GpuPublishFree(state, state', p))
     \/ (\E p \in Parities : WorkerStartWrite(state, state', p))
     \/ (\E p \in Parities : WorkerFinishWriteAndSignal(state, state', p))
     \/ (\E p \in Parities : WorkerFailAndSignal(state, state', p))
     \/ (\E p \in Parities : GpuPassWait(state, state', p))
     \/ (\E p \in Parities : GpuFinishAndReset(state, state', p))
     \/ (\E p \in Parities : FinishFrame(state, state', p))
     \/ Cancel(state, state')
     \/ Retire(state, state')
     \/ DrainedIdle(state, state')

WellTyped(st) ==
    /\ st.submitted \in 0..MaxSeq
    /\ st.completed \in 0..MaxSeq
    /\ st.completed <= st.submitted
    /\ st.submitted <= st.completed + 2
    /\ st.freeWord \in 0..st.submitted
    /\ st.readyWord \in 0..1
    /\ st.cancelled \in BOOLEAN
    /\ st.retired \in BOOLEAN
    /\ \A p \in Parities :
        /\ st.frameActive[p] \in BOOLEAN
        /\ st.frameSeq[p] \in 0..st.submitted
        /\ st.gpuStage[p] \in GpuIdle..GpuResetDone
        /\ st.workerStage[p] \in WorkerIdle..WorkerSignaled
        /\ st.frameError[p] \in BOOLEAN
        /\ st.frameActive[p] => (st.frameSeq[p] > st.completed
                                  /\ st.frameSeq[p] % 2 = p
                                  /\ st.gpuStage[p] \in GpuQueued..GpuResetDone
                                  /\ st.workerStage[p] \in WorkerPending..WorkerSignaled)
        /\ ~st.frameActive[p] => (st.frameSeq[p] = 0
                                   /\ st.gpuStage[p] = GpuIdle
                                   /\ st.workerStage[p] = WorkerIdle
                                   /\ ~st.frameError[p])

FrameParityDisjointAt(st) ==
    /\ (st.frameActive[0] /\ st.frameActive[1]) => st.frameSeq[0] # st.frameSeq[1]
    /\ \A seq \in (st.completed + 1)..st.submitted :
        st.frameActive[seq % 2] /\ st.frameSeq[seq % 2] = seq

StagingNoDataRaceAt(st) ==
    \A p \in Parities :
        st.workerStage[p] = WorkerWriting =>
            /\ st.freeWord >= st.frameSeq[p]
            /\ st.gpuStage[p] = GpuWaiting
            /\ st.readyWord = 0
            /\ st.gpuStage[Other(p)] # GpuRunning

ReadyWordMonotonicOwnershipAt(st) ==
    /\ \A p \in Parities :
        (st.frameActive[p]
         /\ st.workerStage[p] = WorkerSignaled
         /\ st.gpuStage[p] \in {GpuQueued, GpuWaiting}) =>
            /\ st.readyWord = 1
            /\ st.freeWord >= st.frameSeq[p]
    /\ st.readyWord = 1 =>
        \E p \in Parities :
            st.frameActive[p]
            /\ st.workerStage[p] = WorkerSignaled
            /\ st.gpuStage[p] \in {GpuWaiting, GpuRunning}

GpuStreamOrderAt(st) ==
    /\ ~(st.gpuStage[0] \in {GpuWaiting, GpuRunning}
         /\ st.gpuStage[1] \in {GpuWaiting, GpuRunning})
    /\ \A p \in Parities :
        st.gpuStage[p] \in {GpuWaiting, GpuRunning} => st.freeWord = st.frameSeq[p]

NoDeadlockWhenActiveAt(st) ==
    (st.frameActive[0] \/ st.frameActive[1]) =>
        \E p \in Parities :
            st.frameActive[p] /\ (
                (st.gpuStage[p] = GpuQueued /\ EarlierGpuResetDone(st, p))
                \/ (st.gpuStage[p] = GpuWaiting /\ st.readyWord = 1 /\ EarlierGpuResetDone(st, p))
                \/ st.gpuStage[p] = GpuRunning
                \/ (st.workerStage[p] = WorkerPending
                    /\ EarlierWorkerDone(st, p)
                    /\ st.freeWord >= st.frameSeq[p])
                \/ st.workerStage[p] = WorkerWriting
                \/ (st.gpuStage[p] = GpuResetDone
                    /\ st.workerStage[p] = WorkerSignaled
                    /\ st.frameSeq[p] = st.completed + 1)
            )

RetireRequiresDrainedGpuAt(st) ==
    st.retired => \A p \in Parities : st.frameActive[p] => st.gpuStage[p] = GpuResetDone

ObservedSafe(st) ==
    /\ WellTyped(st)
    /\ FrameParityDisjointAt(st)
    /\ StagingNoDataRaceAt(st)
    /\ ReadyWordMonotonicOwnershipAt(st)
    /\ GpuStreamOrderAt(st)
    /\ NoDeadlockWhenActiveAt(st)
    /\ RetireRequiresDrainedGpuAt(st)

TypeOK == WellTyped(state)
FrameParityDisjoint == FrameParityDisjointAt(state)
StagingNoDataRace == StagingNoDataRaceAt(state)
ReadyWordMonotonicOwnership == ReadyWordMonotonicOwnershipAt(state)
GpuStreamOrder == GpuStreamOrderAt(state)
NoDeadlockWhenActive == NoDeadlockWhenActiveAt(state)
RetireRequiresDrainedGpu == RetireRequiresDrainedGpuAt(state)

Projection(st) == <<
    st.submitted,
    st.completed,
    st.freeWord,
    st.readyWord,
    BoolInt(st.cancelled),
    BoolInt(st.retired),
    BoolInt(st.frameActive[0]),
    BoolInt(st.frameActive[1]),
    st.frameSeq[0],
    st.frameSeq[1],
    st.gpuStage[0],
    st.gpuStage[1],
    st.workerStage[0],
    st.workerStage[1],
    BoolInt(st.frameError[0]),
    BoolInt(st.frameError[1])
>>

Decode(v) == [
    submitted |-> v[1],
    completed |-> v[2],
    freeWord |-> v[3],
    readyWord |-> v[4],
    cancelled |-> IntBool(v[5]),
    retired |-> IntBool(v[6]),
    frameActive |-> [p \in Parities |-> IntBool(v[7 + p])],
    frameSeq |-> [p \in Parities |-> v[9 + p]],
    gpuStage |-> [p \in Parities |-> v[11 + p]],
    workerStage |-> [p \in Parities |-> v[13 + p]],
    frameError |-> [p \in Parities |-> IntBool(v[15 + p])]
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
       /\ CASE action[1] = 1 -> Enqueue(before, after)
         [] action[1] = 2 -> GpuPublishFree(before, after, action[2])
         [] action[1] = 3 -> WorkerStartWrite(before, after, action[2])
         [] action[1] = 4 -> WorkerFinishWriteAndSignal(before, after, action[2])
         [] action[1] = 5 -> WorkerFailAndSignal(before, after, action[2])
         [] action[1] = 6 -> GpuPassWait(before, after, action[2])
         [] action[1] = 7 -> GpuFinishAndReset(before, after, action[2])
         [] action[1] = 8 -> FinishFrame(before, after, action[2])
         [] action[1] = 9 -> Cancel(before, after)
         [] action[1] = 10 -> Retire(before, after)
         [] OTHER -> FALSE

Spec == Init /\ [][Next]_state
=============================================================================
