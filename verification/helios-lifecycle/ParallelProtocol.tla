------------------------ MODULE ParallelProtocol ------------------------
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS PeerCount, MaxEpochs, MaxMigrations, MaxSleepCycles, MaxTuningGraphs
VARIABLE state

Peers == 0..(PeerCount - 1)
Epochs == 1..MaxEpochs
TuningGraphs == 1..MaxTuningGraphs
CoordPhases == {"Idle", "Draining", "Closed", "Abandoned"}
PeerPhases == {"Serving", "DrainingFrames", "DrainingMigration", "Closed", "Abandoned"}
MigStates == {"None", "InFlight", "RepliedOk", "RepliedDrainedErr", "RepliedUndrainedErr"}
MigReplies == {"None", "Ok", "DrainedErr", "UndrainedErr"}
SleepStates == {"Awake", "Sleeping", "WakeTuning"}
WakeTuneStates == {"Closed", "Ready", "Active"}
Cohorts == {0, 1, 2}

Initial == [
    coordPhase |-> "Idle",
    poisoned |-> FALSE,
    coordEpoch |-> 1,
    pending |-> {},
    committed |-> {},
    localInFlight |-> {},
    coordMigActive |-> FALSE,
    migEpoch |-> 0,
    coordMigPeerDone |-> [p \in Peers |-> FALSE],
    drainSent |-> [p \in Peers |-> FALSE],
    drainAcked |-> [p \in Peers |-> FALSE],
    peerPhase |-> [p \in Peers |-> "Serving"],
    peerPrepared |-> [p \in Peers |-> 0],
    peerReadySent |-> [p \in Peers |-> FALSE],
    peerInFlight |-> [p \in Peers |-> {}],
    peerLaunched |-> [p \in Peers |-> {}],
    peerMigState |-> [p \in Peers |-> "None"],
    peerMigReplyPending |-> [p \in Peers |-> "None"],
    peerLatchedUndrained |-> [p \in Peers |-> FALSE],
    sleepCycle |-> 0,
    sleepState |-> "Awake",
    tuneNext |-> 0,
    peerWakeTuneState |-> [p \in Peers |-> "Closed"],
    peerUndrainedTuning |-> [p \in Peers |-> FALSE],
    coordPages |-> 1,
    peerPages |-> [p \in Peers |-> 1],
    resizeActive |-> FALSE,
    coordCohort |-> 0,
    peerCohort |-> [p \in Peers |-> 0],
    adapterActive |-> FALSE,
    strandedCollective |-> FALSE,
    committedAfterUndrained |-> FALSE,
    submittedAfterPoison |-> FALSE,
    abandonedInFlight |-> FALSE,
    tunedWithoutWake |-> FALSE,
    servedWhileUntuned |-> FALSE,
    partialSleepWithoutPoison |-> FALSE,
    servedWithSplitPages |-> FALSE,
    servedWithSplitCohort |-> FALSE
]

Init == state = Initial

\* Rank zero dispatches PREPARE(coordEpoch) into the two-frame window.
\* Window rules allow a second frame only after frame 1 is committed.
CoordPrepare(before, after) ==
    /\ before.coordPhase = "Idle"
    /\ ~before.poisoned
    /\ before.sleepState = "Awake"
    /\ ~before.resizeActive
    /\ \A p \in Peers : before.peerPages[p] = before.coordPages
    /\ ~before.adapterActive
    /\ \A p \in Peers : before.peerCohort[p] = before.coordCohort
    /\ before.coordEpoch <= MaxEpochs
    /\ Cardinality(before.pending) < 2
    /\ (before.pending = {} \/ before.pending \subseteq before.committed)
    /\ after = [before EXCEPT
        !.pending = @ \cup {before.coordEpoch},
        !.coordEpoch = @ + 1,
        !.submittedAfterPoison = @ \/ before.poisoned,
        !.servedWhileUntuned = @ \/ (before.sleepState # "Awake"),
        !.servedWithSplitPages = @ \/ before.resizeActive \/ (\E p \in Peers : before.peerPages[p] # before.coordPages),
        !.servedWithSplitCohort = @ \/ before.adapterActive \/ (\E p \in Peers : before.peerCohort[p] # before.coordCohort)]

\* Peer validates PREPARE(e) and sends READY(e) immediately when offload leases do not defer it.
PeerPrepareReady(before, after, p, e) ==
    /\ before.peerPhase[p] = "Serving"
    /\ ~before.peerLatchedUndrained[p]
    /\ ~before.drainSent[p]
    /\ before.peerPrepared[p] = 0
    /\ e \in (before.pending \ before.committed)
    /\ e \notin before.peerLaunched[p]
    /\ \A other \in (before.pending \ before.peerLaunched[p]) : e <= other
    /\ after = [before EXCEPT
        !.peerPrepared[p] = e,
        !.peerReadySent[p] = TRUE,
        !.peerWakeTuneState[p] = "Closed"]

\* Peer validates PREPARE(e) while offload leases require draining before READY (ready_pending).
PeerPrepareDeferred(before, after, p, e) ==
    /\ before.peerPhase[p] = "Serving"
    /\ ~before.peerLatchedUndrained[p]
    /\ ~before.drainSent[p]
    /\ before.peerPrepared[p] = 0
    /\ e \in (before.pending \ before.committed)
    /\ e \notin before.peerLaunched[p]
    /\ \A other \in (before.pending \ before.peerLaunched[p]) : e <= other
    /\ after = [before EXCEPT
        !.peerPrepared[p] = e,
        !.peerReadySent[p] = FALSE,
        !.peerWakeTuneState[p] = "Closed"]

\* Peer sends READY once offload leases clear (ready_pending -> false).
PeerSendDelayedReady(before, after, p) ==
    /\ before.peerPhase[p] = "Serving"
    /\ ~before.peerLatchedUndrained[p]
    /\ ~before.drainSent[p]
    /\ before.peerPrepared[p] # 0
    /\ ~before.peerReadySent[p]
    /\ after = [before EXCEPT !.peerReadySent[p] = TRUE]

\* Rank zero sends COMMIT(e) to all peers and launches rank zero only after every peer is READY
\* and no peer has delivered an undrained migration error on the control channel.
CoordCommitAndLaunch(before, after, e) ==
    /\ before.coordPhase = "Idle"
    /\ ~before.poisoned
    /\ e \in (before.pending \ before.committed)
    /\ \A other \in (before.pending \ before.committed) : e <= other
    /\ \A p \in Peers : before.peerPrepared[p] = e /\ before.peerReadySent[p]
    /\ \A p \in Peers : before.peerMigReplyPending[p] # "UndrainedErr"
    /\ after = [before EXCEPT
        !.committed = @ \cup {e},
        !.localInFlight = @ \cup {e},
        !.committedAfterUndrained = @ \/ (\E p \in Peers : before.peerMigReplyPending[p] = "UndrainedErr")]

\* Peer receives COMMIT(e) and submits e. If an undrained migration error was latched while
\* awaiting COMMIT(e), the peer now drains all submitted frames (including e) before exiting.
PeerCommit(before, after, p) ==
    /\ before.peerPhase[p] = "Serving"
    /\ before.peerPrepared[p] # 0
    /\ before.peerReadySent[p]
    /\ before.peerPrepared[p] \in before.committed
    /\ LET e == before.peerPrepared[p]
       IN after = [before EXCEPT
           !.peerInFlight[p] = @ \cup {e},
           !.peerLaunched[p] = @ \cup {e},
           !.peerPrepared[p] = 0,
           !.peerReadySent[p] = FALSE,
           !.peerLatchedUndrained[p] = FALSE,
           !.peerPhase[p] = IF before.peerLatchedUndrained[p] THEN "DrainingFrames" ELSE "Serving"]

\* Peer finishes oldest in-flight GPU frame and sends COMPLETE.
PeerCompleteFrame(before, after, p, e) ==
    /\ before.peerPhase[p] \in {"Serving", "DrainingFrames"}
    /\ e \in before.peerInFlight[p]
    /\ \A other \in before.peerInFlight[p] : e <= other
    /\ after = [before EXCEPT !.peerInFlight[p] = @ \ {e}]

\* Rank zero finishes oldest local GPU frame.
LocalCompleteFrame(before, after, e) ==
    /\ before.coordPhase = "Idle"
    /\ e \in before.localInFlight
    /\ \A other \in before.localInFlight : e <= other
    /\ after = [before EXCEPT !.localInFlight = @ \ {e}]

\* Rank zero retires the oldest pending frame once local and every peer completed it.
CoordRetireFront(before, after, e) ==
    /\ before.coordPhase = "Idle"
    /\ ~before.poisoned
    /\ e \in (before.pending \cap before.committed)
    /\ \A other \in before.pending : e <= other
    /\ e \notin before.localInFlight
    /\ \A p \in Peers : e \in before.peerLaunched[p] /\ e \notin before.peerInFlight[p]
    /\ after = [before EXCEPT !.pending = @ \ {e}]

\* Rank zero dispatches MIGRATE_KV concurrently with in-flight frames (at most one active).
CoordStartMigration(before, after) ==
    /\ before.coordPhase = "Idle"
    /\ ~before.poisoned
    /\ before.sleepState = "Awake"
    /\ ~before.resizeActive
    /\ ~before.adapterActive
    /\ ~before.coordMigActive
    /\ before.migEpoch < MaxMigrations
    /\ \A p \in Peers : before.peerMigState[p] # "InFlight" /\ before.peerMigReplyPending[p] = "None"
    /\ after = [before EXCEPT
        !.migEpoch = @ + 1,
        !.coordMigActive = TRUE,
        !.coordMigPeerDone = [p \in Peers |-> FALSE],
        !.peerMigState = [p \in Peers |-> "None"],
        !.servedWhileUntuned = @ \/ (before.sleepState # "Awake")]

\* Peer accepts MIGRATE_KV and starts asynchronous copy without blocking frames.
PeerStartMigration(before, after, p) ==
    /\ before.peerPhase[p] = "Serving"
    /\ ~before.peerLatchedUndrained[p]
    /\ ~before.drainSent[p]
    /\ before.migEpoch > 0
    /\ before.peerMigState[p] = "None"
    /\ after = [before EXCEPT
        !.peerMigState[p] = "InFlight",
        !.peerWakeTuneState[p] = "Closed"]

\* Peer finishes migration cleanly or with a recoverable drained error and sends MIGRATED_KV.
PeerFinishMigrationDrained(before, after, p, isErr) ==
    /\ before.peerPhase[p] \in {"Serving", "DrainingMigration"}
    /\ ~before.peerLatchedUndrained[p]
    /\ before.peerMigState[p] = "InFlight"
    /\ isErr \in BOOLEAN
    /\ after = [before EXCEPT
        !.peerMigState[p] = IF isErr THEN "RepliedDrainedErr" ELSE "RepliedOk",
        !.peerMigReplyPending[p] = IF isErr THEN "DrainedErr" ELSE "Ok"]

\* Peer hits an undrained migration failure or peer migration timeout and sends
\* MIGRATED_KV(ERR_UNDRAINED). If READY was already sent for a prepared frame, it latches the
\* error until COMMIT or DRAIN/EOF resolves that frame; otherwise it drains submitted frames
\* immediately and exits.
PeerFailMigrationUndrained(before, after, p) ==
    /\ before.peerPhase[p] \in {"Serving", "DrainingMigration"}
    /\ ~before.peerLatchedUndrained[p]
    /\ before.peerMigState[p] = "InFlight"
    /\ LET hasReadyFrame == before.peerPhase[p] = "Serving"
                            /\ before.peerPrepared[p] # 0
                            /\ before.peerReadySent[p]
           nextPhase == IF before.peerPhase[p] = "DrainingMigration" THEN "Abandoned"
                        ELSE IF hasReadyFrame THEN "Serving"
                        ELSE IF before.peerInFlight[p] = {} THEN "Abandoned"
                        ELSE "DrainingFrames"
       IN after = [before EXCEPT
           !.peerMigState[p] = "RepliedUndrainedErr",
           !.peerMigReplyPending[p] = "UndrainedErr",
           !.peerLatchedUndrained[p] = hasReadyFrame,
           !.peerPrepared[p] = IF hasReadyFrame THEN before.peerPrepared[p] ELSE 0,
           !.peerReadySent[p] = IF hasReadyFrame THEN before.peerReadySent[p] ELSE FALSE,
           !.peerPhase[p] = nextPhase]

\* Rank zero reads MIGRATED_KV from peer p in poll_peer_channels().
\* An undrained failure immediately poisons rank zero and clears coordMigActive before any
\* subsequent commit or submission can run.
CoordPollPeerMigrationReply(before, after, p) ==
    /\ before.coordPhase = "Idle"
    /\ ~before.poisoned
    /\ before.coordMigActive
    /\ before.peerMigReplyPending[p] # "None"
    /\ LET reply == before.peerMigReplyPending[p]
           nextDone == [before.coordMigPeerDone EXCEPT ![p] = TRUE]
           allDone == \A q \in Peers : nextDone[q]
       IN IF reply = "UndrainedErr"
          THEN after = [before EXCEPT
              !.peerMigReplyPending[p] = "None",
              !.poisoned = TRUE,
              !.coordMigActive = FALSE]
          ELSE after = [before EXCEPT
              !.peerMigReplyPending[p] = "None",
              !.coordMigPeerDone = nextDone,
              !.coordMigActive = ~allDone]

\* Rank zero's migration deadline expires while at least one peer has not replied.
CoordMigrationTimeout(before, after) ==
    /\ before.coordPhase = "Idle"
    /\ ~before.poisoned
    /\ before.coordMigActive
    /\ \E p \in Peers : ~before.coordMigPeerDone[p]
    /\ after = [before EXCEPT
        !.poisoned = TRUE,
        !.coordMigActive = FALSE]

\* Rank zero enters close(). When no frames or migration remain pending (including after poison
\* when pending is empty), it sends DRAIN to every peer; when poisoned with pending frames, it
\* abandons and closes sockets so peers observe EOF.
CoordBeginClose(before, after) ==
    /\ before.coordPhase = "Idle"
    /\ ((before.pending = {} /\ ~before.coordMigActive /\ ~before.resizeActive /\ ~before.adapterActive /\ before.sleepState # "WakeTuning") \/ before.poisoned)
    /\ IF before.pending = {} /\ ~before.coordMigActive
       THEN after = [before EXCEPT
           !.coordPhase = "Draining",
           !.drainSent = [p \in Peers |-> TRUE]]
       ELSE after = [before EXCEPT !.coordPhase = "Abandoned"]

\* Peer observes DRAIN from coordinator while serving.
PeerObserveDrain(before, after, p) ==
    /\ before.peerPhase[p] = "Serving"
    /\ before.drainSent[p]
    /\ IF before.peerLatchedUndrained[p]
       THEN LET stranded == before.peerPrepared[p] \in before.committed
            IN after = [before EXCEPT
                !.peerPrepared[p] = 0,
                !.peerReadySent[p] = FALSE,
                !.peerLatchedUndrained[p] = FALSE,
                !.strandedCollective = @ \/ stranded,
                !.peerPhase[p] = IF before.peerInFlight[p] = {} THEN "Abandoned" ELSE "DrainingFrames"]
       ELSE /\ before.peerPrepared[p] = 0
            /\ before.peerInFlight[p] = {}
            /\ after = [before EXCEPT
                !.peerWakeTuneState[p] = "Closed",
                !.peerPhase[p] = IF before.peerMigState[p] = "InFlight"
                                 THEN "DrainingMigration"
                                 ELSE "Closed"]

\* Peer observes socket EOF after rank zero abandoned during poisoned close.
\* Because TCP delivers writes in FIFO order, any COMMIT(e) sent before close() shuts down
\* the socket is read by PeerCommit before EOF can be observed.
PeerObserveEof(before, after, p) ==
    /\ before.peerPhase[p] = "Serving"
    /\ before.coordPhase = "Abandoned"
    /\ before.peerPrepared[p] \notin before.committed
    /\ LET stranded == before.peerPrepared[p] \in before.committed
       IN after = [before EXCEPT
           !.peerPrepared[p] = 0,
           !.peerReadySent[p] = FALSE,
           !.peerLatchedUndrained[p] = FALSE,
           !.strandedCollective = @ \/ stranded,
           !.peerPhase[p] = IF before.peerInFlight[p] = {} THEN "Abandoned" ELSE "DrainingFrames"]

\* Peer finishes draining submitted frames and abandons.
PeerFinishDrainingFrames(before, after, p) ==
    /\ before.peerPhase[p] = "DrainingFrames"
    /\ before.peerInFlight[p] = {}
    /\ after = [before EXCEPT
        !.peerPhase[p] = "Abandoned",
        !.abandonedInFlight = @ \/ (before.peerInFlight[p] # {})]

\* Peer finishes draining its in-flight migration during DRAIN and closes cleanly (sends DRAINED).
PeerFinishDrainingMigration(before, after, p) ==
    /\ before.peerPhase[p] = "DrainingMigration"
    /\ before.peerMigState[p] \in {"RepliedOk", "RepliedDrainedErr"}
    /\ after = [before EXCEPT !.peerPhase[p] = "Closed"]

\* Coordinator's drain_peers_on_close consumes a trailing MIGRATED_KV sent before DRAINED.
CoordDrainConsumeTrailingMig(before, after, p) ==
    /\ before.coordPhase = "Draining"
    /\ before.drainSent[p]
    /\ ~before.drainAcked[p]
    /\ before.peerMigReplyPending[p] # "None"
    /\ after = [before EXCEPT !.peerMigReplyPending[p] = "None"]

\* Coordinator's drain_peers_on_close observes DRAINED (clean peer) or EOF (abandoned peer).
CoordDrainAckPeer(before, after, p) ==
    /\ before.coordPhase = "Draining"
    /\ before.drainSent[p]
    /\ ~before.drainAcked[p]
    /\ before.peerMigReplyPending[p] = "None"
    /\ before.peerPhase[p] \in {"Closed", "Abandoned"}
    /\ after = [before EXCEPT !.drainAcked[p] = TRUE]

\* Coordinator finishes close once every peer drain completed or failed over.
CoordFinishClose(before, after) ==
    /\ before.coordPhase = "Draining"
    /\ \A p \in Peers : before.drainAcked[p]
    /\ after = [before EXCEPT
        !.coordPhase = IF before.poisoned THEN "Abandoned" ELSE "Closed"]

ClusterIdle(st) ==
    /\ st.coordPhase = "Idle"
    /\ ~st.poisoned
    /\ st.pending = {}
    /\ ~st.coordMigActive
    /\ \A p \in Peers :
        /\ st.peerPhase[p] = "Serving"
        /\ st.peerPrepared[p] = 0
        /\ st.peerInFlight[p] = {}
        /\ st.peerMigState[p] # "InFlight"
        /\ st.peerMigReplyPending[p] = "None"

\* All peers accept SLEEP while the cluster is idle.
CoordSleepPeersOk(before, after) ==
    /\ ClusterIdle(before)
    /\ ~before.resizeActive
    /\ ~before.adapterActive
    /\ before.sleepState = "Awake"
    /\ before.sleepCycle < MaxSleepCycles
    /\ after = [before EXCEPT
        !.sleepCycle = @ + 1,
        !.sleepState = "Sleeping",
        !.tuneNext = 0,
        !.peerWakeTuneState = [p \in Peers |-> "Closed"]]

\* Partial peer sleep on an Execution.async_transfers core fails closed: poisons coordinator
\* without rolling back the sleeping subset via WAKE.
CoordSleepPeersPartialFail(before, after) ==
    /\ ClusterIdle(before)
    /\ ~before.resizeActive
    /\ ~before.adapterActive
    /\ before.sleepState = "Awake"
    /\ before.sleepCycle < MaxSleepCycles
    /\ after = [before EXCEPT
        !.sleepCycle = @ + 1,
        !.poisoned = TRUE,
        !.peerWakeTuneState = [p \in Peers |-> "Closed"],
        !.partialSleepWithoutPoison = @ \/ FALSE]

\* All peers complete WAKE (VMM remap + async_transfers channel restart) and enter WakeTuning
\* Ready state without starting their tuning deadline clock until the first TUNE packet.
\* Level-2 wake (`isLevel2 = TRUE`) reloads clean base weights on every rank and resets the
\* active adapter cohort to Base (0) on both rank zero and every peer.
CoordWakePeersOk(before, after, isLevel2) ==
    /\ ClusterIdle(before)
    /\ before.sleepState = "Sleeping"
    /\ isLevel2 \in BOOLEAN
    /\ after = [before EXCEPT
        !.sleepState = "WakeTuning",
        !.tuneNext = 1,
        !.peerWakeTuneState = [p \in Peers |-> "Ready"],
        !.coordCohort = IF isLevel2 THEN 0 ELSE @,
        !.peerCohort = IF isLevel2 THEN [p \in Peers |-> 0] ELSE @]

\* Coordinator dispatches TUNE(g) to all peers before launching locally; every peer must have
\* completed WAKE (Ready -> Active on first TUNE, Active -> Active on intermediate graphs, and
\* auto-closing back to Closed once the final tuning graph completes).
CoordTuneGraphOk(before, after, g) ==
    /\ ClusterIdle(before)
    /\ before.sleepState = "WakeTuning"
    /\ g \in TuningGraphs
    /\ before.tuneNext = g
    /\ \A p \in Peers : before.peerWakeTuneState[p] \in {"Ready", "Active"}
    /\ after = [before EXCEPT
        !.peerWakeTuneState = [p \in Peers |-> IF g = MaxTuningGraphs THEN "Closed" ELSE "Active"],
        !.sleepState = IF g = MaxTuningGraphs THEN "Awake" ELSE "WakeTuning",
        !.tuneNext = IF g = MaxTuningGraphs THEN 0 ELSE g + 1,
        !.tunedWithoutWake = @ \/ (\E p \in Peers : before.peerWakeTuneState[p] = "Closed")]

\* Peer p fails TUNE(g) after confirming CUDA stream drain: replies TUNED(err), coordinator
\* poisons without marking awake, and peer remains Serving so DRAIN can close cleanly.
CoordTuneGraphFailDrained(before, after, g, p) ==
    /\ ClusterIdle(before)
    /\ before.sleepState = "WakeTuning"
    /\ g \in TuningGraphs
    /\ before.tuneNext = g
    /\ p \in Peers
    /\ \A q \in Peers : before.peerWakeTuneState[q] \in {"Ready", "Active"}
    /\ after = [before EXCEPT
        !.poisoned = TRUE,
        !.peerWakeTuneState = [q \in Peers |-> "Closed"],
        !.tunedWithoutWake = @ \/ (\E q \in Peers : before.peerWakeTuneState[q] = "Closed")]

\* Peer p fails TUNE(g) with an undrained CUDA stream: replies TUNED(err), exits immediately
\* to Abandoned without waiting for DRAIN, and coordinator poisons without marking awake.
CoordTuneGraphFailUndrained(before, after, g, p) ==
    /\ ClusterIdle(before)
    /\ before.sleepState = "WakeTuning"
    /\ g \in TuningGraphs
    /\ before.tuneNext = g
    /\ p \in Peers
    /\ \A q \in Peers : before.peerWakeTuneState[q] \in {"Ready", "Active"}
    /\ after = [before EXCEPT
        !.poisoned = TRUE,
        !.peerWakeTuneState = [q \in Peers |-> "Closed"],
        !.peerUndrainedTuning[p] = TRUE,
        !.peerPhase[p] = "Abandoned",
        !.tunedWithoutWake = @ \/ (\E q \in Peers : before.peerWakeTuneState[q] = "Closed")]

\* All peers complete an idle RESIZE_KV (QUERY/ALIGN/EXECUTE) transition to `target` while awake,
\* updating both rank zero and every peer to the same active KV page ceiling.
CoordResizeKvOk(before, after, target) ==
    /\ ClusterIdle(before)
    /\ ~before.resizeActive
    /\ ~before.adapterActive
    /\ before.sleepState = "Awake"
    /\ target \in {0, 1}
    /\ target # before.coordPages
    /\ after = [before EXCEPT
        !.coordPages = target,
        !.peerPages = [p \in Peers |-> target]]

\* Peer `p` committed `target` while another peer rejected recoverably; the cluster enters
\* `resizeActive` with split peer page state until subset rollback or fail-closed poison finishes.
CoordResizeKvPartialCommit(before, after, p, target) ==
    /\ ClusterIdle(before)
    /\ ~before.resizeActive
    /\ ~before.adapterActive
    /\ before.sleepState = "Awake"
    /\ p \in Peers
    /\ target \in {0, 1}
    /\ target # before.coordPages
    /\ after = [before EXCEPT
        !.resizeActive = TRUE,
        !.peerPages[p] = target]

\* Partial peer RESIZE_KV recoverable failure rolls back the diverged peer subset to
\* `before.coordPages` and clears `resizeActive` without poisoning the coordinator.
CoordResizeKvRollbackSubset(before, after) ==
    /\ ClusterIdle(before)
    /\ before.resizeActive
    /\ before.sleepState = "Awake"
    /\ \E p \in Peers : before.peerPages[p] # before.coordPages
    /\ after = [before EXCEPT
        !.resizeActive = FALSE,
        !.peerPages = [p \in Peers |-> before.coordPages]]

\* Non-recoverable RESIZE_KV protocol violation (downward alignment, mismatched active pages,
\* or failed rollback) poisons the coordinator immediately so no new step can commit or launch.
CoordResizeKvPoison(before, after) ==
    /\ ClusterIdle(before)
    /\ ~before.adapterActive
    /\ before.sleepState = "Awake"
    /\ after = [before EXCEPT
        !.poisoned = TRUE,
        !.resizeActive = FALSE]

\* All peers and rank zero complete an idle APPLY_ADAPTER transition to `target` while awake,
\* updating both rank zero and every peer to the same active adapter cohort.
CoordApplyAdapterOk(before, after, target) ==
    /\ ClusterIdle(before)
    /\ ~before.resizeActive
    /\ ~before.adapterActive
    /\ before.sleepState = "Awake"
    /\ target \in Cohorts
    /\ target # before.coordCohort
    /\ after = [before EXCEPT
        !.coordCohort = target,
        !.peerCohort = [p \in Peers |-> target]]

\* Peer `p` applied non-base `target` while another peer rejected recoverably; the cluster enters
\* `adapterActive` with split peer cohort state until symmetric rollback to Base or poison finishes.
CoordApplyAdapterPartialCommit(before, after, p, target) ==
    /\ ClusterIdle(before)
    /\ ~before.resizeActive
    /\ ~before.adapterActive
    /\ before.sleepState = "Awake"
    /\ p \in Peers
    /\ target \in {1, 2}
    /\ target # before.coordCohort
    /\ after = [before EXCEPT
        !.adapterActive = TRUE,
        !.peerCohort[p] = target]

\* Starting from a non-base cohort, all peers reject a non-base `target` pre-load (keeping their
\* previous non-base cohort) and rank zero enters `adapterActive` rollback so both peers and
\* rank zero converge to Base (0) before serving resumes.
CoordApplyAdapterNonBaseReject(before, after) ==
    /\ ClusterIdle(before)
    /\ ~before.resizeActive
    /\ ~before.adapterActive
    /\ before.sleepState = "Awake"
    /\ before.coordCohort \in {1, 2}
    /\ after = [before EXCEPT
        !.adapterActive = TRUE,
        !.coordCohort = 0]

\* Starting from a non-base cohort, a recoverable Level-2 sleep rollback wakes a subset of peers
\* (or all peers when rank zero rejects) onto Base (0) while remaining ranks still hold the prior
\* non-base cohort. The cluster enters `adapterActive` until symmetric rollback restores all ranks
\* to Base (0) or poisons fail-closed.
CoordSleepLevel2PartialRollback(before, after, p) ==
    /\ ClusterIdle(before)
    /\ ~before.resizeActive
    /\ ~before.adapterActive
    /\ before.sleepState = "Awake"
    /\ before.sleepCycle < MaxSleepCycles
    /\ before.coordCohort \in {1, 2}
    /\ p \in Peers
    /\ after = [before EXCEPT
        !.sleepCycle = @ + 1,
        !.adapterActive = TRUE,
        !.peerCohort[p] = 0]

CoordSleepLevel2Rank0Reject(before, after) ==
    /\ ClusterIdle(before)
    /\ ~before.resizeActive
    /\ ~before.adapterActive
    /\ before.sleepState = "Awake"
    /\ before.sleepCycle < MaxSleepCycles
    /\ before.coordCohort \in {1, 2}
    /\ after = [before EXCEPT
        !.sleepCycle = @ + 1,
        !.adapterActive = TRUE,
        !.peerCohort = [p \in Peers |-> 0]]

\* Symmetric recoverable adapter rollback restores both rank zero and every peer unconditionally
\* to Base (0) and clears `adapterActive` without poisoning the coordinator.
CoordApplyAdapterRollbackBase(before, after) ==
    /\ ClusterIdle(before)
    /\ before.adapterActive
    /\ before.sleepState = "Awake"
    /\ after = [before EXCEPT
        !.adapterActive = FALSE,
        !.coordCohort = 0,
        !.peerCohort = [p \in Peers |-> 0]]

\* Non-recoverable APPLY_ADAPTER failure (failed pause_workers/drain, fatal peer error, failed
\* rollback, or split Base restore) poisons the coordinator immediately so no new step can launch.
CoordApplyAdapterPoison(before, after) ==
    /\ ClusterIdle(before)
    /\ ~before.resizeActive
    /\ before.sleepState = "Awake"
    /\ after = [before EXCEPT
        !.poisoned = TRUE,
        !.adapterActive = FALSE]

Next ==
    \/ CoordPrepare(state, state')
    \/ (\E p \in Peers, e \in Epochs : PeerPrepareReady(state, state', p, e))
    \/ (\E p \in Peers, e \in Epochs : PeerPrepareDeferred(state, state', p, e))
    \/ (\E p \in Peers : PeerSendDelayedReady(state, state', p))
    \/ (\E e \in Epochs : CoordCommitAndLaunch(state, state', e))
    \/ (\E p \in Peers : PeerCommit(state, state', p))
    \/ (\E p \in Peers, e \in Epochs : PeerCompleteFrame(state, state', p, e))
    \/ (\E e \in Epochs : LocalCompleteFrame(state, state', e))
    \/ (\E e \in Epochs : CoordRetireFront(state, state', e))
    \/ CoordStartMigration(state, state')
    \/ (\E p \in Peers : PeerStartMigration(state, state', p))
    \/ (\E p \in Peers, isErr \in BOOLEAN : PeerFinishMigrationDrained(state, state', p, isErr))
    \/ (\E p \in Peers : PeerFailMigrationUndrained(state, state', p))
    \/ (\E p \in Peers : CoordPollPeerMigrationReply(state, state', p))
    \/ CoordMigrationTimeout(state, state')
    \/ CoordBeginClose(state, state')
    \/ (\E p \in Peers : PeerObserveDrain(state, state', p))
    \/ (\E p \in Peers : PeerObserveEof(state, state', p))
    \/ (\E p \in Peers : PeerFinishDrainingFrames(state, state', p))
    \/ (\E p \in Peers : PeerFinishDrainingMigration(state, state', p))
    \/ (\E p \in Peers : CoordDrainConsumeTrailingMig(state, state', p))
    \/ (\E p \in Peers : CoordDrainAckPeer(state, state', p))
    \/ CoordFinishClose(state, state')
    \/ CoordSleepPeersOk(state, state')
    \/ CoordSleepPeersPartialFail(state, state')
    \/ (\E isLevel2 \in BOOLEAN : CoordWakePeersOk(state, state', isLevel2))
    \/ (\E g \in TuningGraphs : CoordTuneGraphOk(state, state', g))
    \/ (\E g \in TuningGraphs, p \in Peers : CoordTuneGraphFailDrained(state, state', g, p))
    \/ (\E g \in TuningGraphs, p \in Peers : CoordTuneGraphFailUndrained(state, state', g, p))
    \/ (\E target \in {0, 1} : CoordResizeKvOk(state, state', target))
    \/ (\E p \in Peers, target \in {0, 1} : CoordResizeKvPartialCommit(state, state', p, target))
    \/ CoordResizeKvRollbackSubset(state, state')
    \/ CoordResizeKvPoison(state, state')
    \/ (\E target \in Cohorts : CoordApplyAdapterOk(state, state', target))
    \/ (\E p \in Peers, target \in {1, 2} : CoordApplyAdapterPartialCommit(state, state', p, target))
    \/ CoordApplyAdapterNonBaseReject(state, state')
    \/ (\E p \in Peers : CoordSleepLevel2PartialRollback(state, state', p))
    \/ CoordSleepLevel2Rank0Reject(state, state')
    \/ CoordApplyAdapterRollbackBase(state, state')
    \/ CoordApplyAdapterPoison(state, state')
    \/ UNCHANGED state

WellTyped(st) ==
    /\ st.coordPhase \in CoordPhases
    /\ st.poisoned \in BOOLEAN
    /\ st.coordEpoch \in 1..(MaxEpochs + 1)
    /\ st.pending \subseteq Epochs
    /\ st.committed \subseteq Epochs
    /\ st.localInFlight \subseteq Epochs
    /\ st.coordMigActive \in BOOLEAN
    /\ st.migEpoch \in 0..MaxMigrations
    /\ st.coordMigPeerDone \in [Peers -> BOOLEAN]
    /\ st.drainSent \in [Peers -> BOOLEAN]
    /\ st.drainAcked \in [Peers -> BOOLEAN]
    /\ st.peerPhase \in [Peers -> PeerPhases]
    /\ st.peerPrepared \in [Peers -> 0..MaxEpochs]
    /\ st.peerReadySent \in [Peers -> BOOLEAN]
    /\ st.peerInFlight \in [Peers -> SUBSET Epochs]
    /\ st.peerLaunched \in [Peers -> SUBSET Epochs]
    /\ st.peerMigState \in [Peers -> MigStates]
    /\ st.peerMigReplyPending \in [Peers -> MigReplies]
    /\ st.peerLatchedUndrained \in [Peers -> BOOLEAN]
    /\ st.sleepCycle \in 0..MaxSleepCycles
    /\ st.sleepState \in SleepStates
    /\ st.tuneNext \in 0..MaxTuningGraphs
    /\ st.peerWakeTuneState \in [Peers -> WakeTuneStates]
    /\ st.peerUndrainedTuning \in [Peers -> BOOLEAN]
    /\ st.coordPages \in {0, 1}
    /\ st.peerPages \in [Peers -> {0, 1}]
    /\ st.resizeActive \in BOOLEAN
    /\ st.coordCohort \in Cohorts
    /\ st.peerCohort \in [Peers -> Cohorts]
    /\ st.adapterActive \in BOOLEAN
    /\ st.strandedCollective \in BOOLEAN
    /\ st.committedAfterUndrained \in BOOLEAN
    /\ st.submittedAfterPoison \in BOOLEAN
    /\ st.abandonedInFlight \in BOOLEAN
    /\ st.tunedWithoutWake \in BOOLEAN
    /\ st.servedWhileUntuned \in BOOLEAN
    /\ st.partialSleepWithoutPoison \in BOOLEAN
    /\ st.servedWithSplitPages \in BOOLEAN
    /\ st.servedWithSplitCohort \in BOOLEAN

CommitRequiresEveryPeerAt(st) ==
    \A e \in st.committed :
        \A p \in Peers :
            e \in st.peerLaunched[p] \/ (st.peerPrepared[p] = e /\ st.peerReadySent[p])

NoStrandedCollectiveAt(st) ==
    /\ ~st.strandedCollective
    /\ \A p \in Peers :
        st.peerPhase[p] \in {"DrainingFrames", "DrainingMigration", "Closed", "Abandoned"} =>
            (\A e \in st.committed : e \in st.peerLaunched[p])

UndrainedMigrationStopsServingAt(st) ==
    /\ ~st.committedAfterUndrained
    /\ ~st.submittedAfterPoison

NoAbandonedInFlightWorkAt(st) ==
    /\ ~st.abandonedInFlight
    /\ \A p \in Peers :
        /\ st.peerPhase[p] \in {"Closed", "Abandoned"} => st.peerInFlight[p] = {}
        /\ st.peerPhase[p] = "Closed" => st.peerMigState[p] # "InFlight"

DrainCompletesCleanlyAt(st) ==
    st.coordPhase = "Closed" =>
        /\ st.sleepState # "WakeTuning"
        /\ \A p \in Peers :
            st.drainAcked[p]
            /\ st.peerPhase[p] = "Closed"
            /\ st.peerMigReplyPending[p] = "None"
            /\ ~st.peerUndrainedTuning[p]

WakeTuningRequiresPriorWakeAt(st) ==
    /\ ~st.tunedWithoutWake
    /\ ~st.servedWhileUntuned
    /\ (st.sleepState = "WakeTuning" /\ ~st.poisoned) =>
        (\A p \in Peers : st.peerWakeTuneState[p] \in {"Ready", "Active"})
    /\ (st.sleepState = "Awake" /\ ~st.poisoned) =>
        (\A p \in Peers : st.peerWakeTuneState[p] = "Closed")

UndrainedTuningAbandonsPeerAt(st) ==
    /\ ~st.partialSleepWithoutPoison
    /\ \A p \in Peers :
        st.peerUndrainedTuning[p] => (st.peerPhase[p] = "Abandoned" /\ st.poisoned)

ResizeKeepsRanksAlignedAt(st) ==
    /\ ~st.servedWithSplitPages
    /\ (~st.poisoned /\ ~st.resizeActive) =>
        (\A p \in Peers : st.peerPages[p] = st.coordPages)
    /\ st.resizeActive =>
        (st.coordPhase = "Idle" /\ st.sleepState = "Awake" /\ st.pending = {})

AdapterKeepsRanksAlignedAt(st) ==
    /\ ~st.servedWithSplitCohort
    /\ (~st.poisoned /\ ~st.adapterActive) =>
        (\A p \in Peers : st.peerCohort[p] = st.coordCohort)
    /\ st.adapterActive =>
        (st.coordPhase = "Idle" /\ st.sleepState = "Awake" /\ st.pending = {})

WindowAndOrderAt(st) ==
    /\ Cardinality(st.pending) <= 2
    /\ st.localInFlight \subseteq st.committed
    /\ \A p \in Peers :
        /\ st.peerInFlight[p] \subseteq st.peerLaunched[p]
        /\ st.peerLaunched[p] \subseteq st.committed

ObservedSafe(st) ==
    /\ WellTyped(st)
    /\ CommitRequiresEveryPeerAt(st)
    /\ NoStrandedCollectiveAt(st)
    /\ UndrainedMigrationStopsServingAt(st)
    /\ NoAbandonedInFlightWorkAt(st)
    /\ DrainCompletesCleanlyAt(st)
    /\ WakeTuningRequiresPriorWakeAt(st)
    /\ UndrainedTuningAbandonsPeerAt(st)
    /\ ResizeKeepsRanksAlignedAt(st)
    /\ AdapterKeepsRanksAlignedAt(st)
    /\ WindowAndOrderAt(st)

TypeOK == WellTyped(state)
CommitRequiresEveryPeer == CommitRequiresEveryPeerAt(state)
NoStrandedCollective == NoStrandedCollectiveAt(state)
UndrainedMigrationStopsServing == UndrainedMigrationStopsServingAt(state)
NoAbandonedInFlightWork == NoAbandonedInFlightWorkAt(state)
DrainCompletesCleanly == DrainCompletesCleanlyAt(state)
WakeTuningRequiresPriorWake == WakeTuningRequiresPriorWakeAt(state)
UndrainedTuningAbandonsPeer == UndrainedTuningAbandonsPeerAt(state)
ResizeKeepsRanksAligned == ResizeKeepsRanksAlignedAt(state)
AdapterKeepsRanksAligned == AdapterKeepsRanksAlignedAt(state)
WindowAndOrder == WindowAndOrderAt(state)

Spec == Init /\ [][Next]_state

\* Projection encoding for Rust observed-edge conformance (PeerCount = 2, MaxEpochs = 2, MaxMigrations = 1).
CoordPhaseCode(phase) ==
    CASE phase = "Idle" -> 0
      [] phase = "Draining" -> 1
      [] phase = "Closed" -> 2
      [] OTHER -> 3

CoordPhaseOf(code) ==
    CASE code = 0 -> "Idle"
      [] code = 1 -> "Draining"
      [] code = 2 -> "Closed"
      [] OTHER -> "Abandoned"

PeerPhaseCode(phase) ==
    CASE phase = "Serving" -> 0
      [] phase = "DrainingFrames" -> 1
      [] phase = "DrainingMigration" -> 2
      [] phase = "Closed" -> 3
      [] OTHER -> 4

PeerPhaseOf(code) ==
    CASE code = 0 -> "Serving"
      [] code = 1 -> "DrainingFrames"
      [] code = 2 -> "DrainingMigration"
      [] code = 3 -> "Closed"
      [] OTHER -> "Abandoned"

MigStateCode(m) ==
    CASE m = "None" -> 0
      [] m = "InFlight" -> 1
      [] m = "RepliedOk" -> 2
      [] m = "RepliedDrainedErr" -> 3
      [] OTHER -> 4

MigStateOf(code) ==
    CASE code = 0 -> "None"
      [] code = 1 -> "InFlight"
      [] code = 2 -> "RepliedOk"
      [] code = 3 -> "RepliedDrainedErr"
      [] OTHER -> "RepliedUndrainedErr"

MigReplyCode(r) ==
    CASE r = "None" -> 0
      [] r = "Ok" -> 1
      [] r = "DrainedErr" -> 2
      [] OTHER -> 3

MigReplyOf(code) ==
    CASE code = 0 -> "None"
      [] code = 1 -> "Ok"
      [] code = 2 -> "DrainedErr"
      [] OTHER -> "UndrainedErr"

SleepStateCode(s) ==
    CASE s = "Awake" -> 0
      [] s = "Sleeping" -> 1
      [] OTHER -> 2

SleepStateOf(code) ==
    CASE code = 0 -> "Awake"
      [] code = 1 -> "Sleeping"
      [] OTHER -> "WakeTuning"

WakeTuneCode(w) ==
    CASE w = "Closed" -> 0
      [] w = "Ready" -> 1
      [] OTHER -> 2

WakeTuneOf(code) ==
    CASE code = 0 -> "Closed"
      [] code = 1 -> "Ready"
      [] OTHER -> "Active"

BoolCode(b) == IF b THEN 1 ELSE 0
EpochMask(es) == (IF 1 \in es THEN 1 ELSE 0) + (IF 2 \in es THEN 2 ELSE 0)
EpochsOf(mask) == {e \in Epochs : (mask \div (2 ^ (e - 1))) % 2 = 1}
PeerBoolMask(f) == BoolCode(f[0]) + 2 * BoolCode(f[1])
PeerBoolsOf(mask) == [p \in Peers |-> ((mask \div (2 ^ p)) % 2) = 1]

Projection(st) == <<
    CoordPhaseCode(st.coordPhase),
    BoolCode(st.poisoned),
    st.coordEpoch,
    EpochMask(st.pending),
    EpochMask(st.committed),
    EpochMask(st.localInFlight),
    BoolCode(st.coordMigActive),
    st.migEpoch,
    PeerBoolMask(st.coordMigPeerDone),
    PeerBoolMask(st.drainSent),
    PeerBoolMask(st.drainAcked),
    PeerPhaseCode(st.peerPhase[0]),
    PeerPhaseCode(st.peerPhase[1]),
    st.peerPrepared[0],
    st.peerPrepared[1],
    PeerBoolMask(st.peerReadySent),
    EpochMask(st.peerInFlight[0]),
    EpochMask(st.peerInFlight[1]),
    EpochMask(st.peerLaunched[0]),
    EpochMask(st.peerLaunched[1]),
    MigStateCode(st.peerMigState[0]),
    MigStateCode(st.peerMigState[1]),
    MigReplyCode(st.peerMigReplyPending[0]),
    MigReplyCode(st.peerMigReplyPending[1]),
    PeerBoolMask(st.peerLatchedUndrained),
    st.sleepCycle,
    SleepStateCode(st.sleepState),
    st.tuneNext,
    WakeTuneCode(st.peerWakeTuneState[0]),
    WakeTuneCode(st.peerWakeTuneState[1]),
    PeerBoolMask(st.peerUndrainedTuning),
    st.coordPages,
    st.peerPages[0],
    st.peerPages[1],
    BoolCode(st.resizeActive),
    st.coordCohort,
    st.peerCohort[0],
    st.peerCohort[1],
    BoolCode(st.adapterActive)
>>

Decode(v) == [
    coordPhase |-> CoordPhaseOf(v[1]),
    poisoned |-> v[2] = 1,
    coordEpoch |-> v[3],
    pending |-> EpochsOf(v[4]),
    committed |-> EpochsOf(v[5]),
    localInFlight |-> EpochsOf(v[6]),
    coordMigActive |-> v[7] = 1,
    migEpoch |-> v[8],
    coordMigPeerDone |-> PeerBoolsOf(v[9]),
    drainSent |-> PeerBoolsOf(v[10]),
    drainAcked |-> PeerBoolsOf(v[11]),
    peerPhase |-> [p \in Peers |-> PeerPhaseOf(v[12 + p])],
    peerPrepared |-> [p \in Peers |-> v[14 + p]],
    peerReadySent |-> PeerBoolsOf(v[16]),
    peerInFlight |-> [p \in Peers |-> EpochsOf(v[17 + p])],
    peerLaunched |-> [p \in Peers |-> EpochsOf(v[19 + p])],
    peerMigState |-> [p \in Peers |-> MigStateOf(v[21 + p])],
    peerMigReplyPending |-> [p \in Peers |-> MigReplyOf(v[23 + p])],
    peerLatchedUndrained |-> PeerBoolsOf(v[25]),
    sleepCycle |-> v[26],
    sleepState |-> SleepStateOf(v[27]),
    tuneNext |-> v[28],
    peerWakeTuneState |-> [p \in Peers |-> WakeTuneOf(v[29 + p])],
    peerUndrainedTuning |-> PeerBoolsOf(v[31]),
    coordPages |-> v[32],
    peerPages |-> [p \in Peers |-> v[33 + p]],
    resizeActive |-> v[35] = 1,
    coordCohort |-> v[36],
    peerCohort |-> [p \in Peers |-> v[37 + p]],
    adapterActive |-> v[39] = 1,
    strandedCollective |-> FALSE,
    committedAfterUndrained |-> FALSE,
    submittedAfterPoison |-> FALSE,
    abandonedInFlight |-> FALSE,
    tunedWithoutWake |-> FALSE,
    servedWhileUntuned |-> FALSE,
    partialSleepWithoutPoison |-> FALSE,
    servedWithSplitPages |-> FALSE,
    servedWithSplitCohort |-> FALSE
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
       /\ CASE action[1] = 1 -> CoordPrepare(before, after)
         [] action[1] = 2 -> PeerPrepareReady(before, after, action[2], action[3])
         [] action[1] = 3 -> PeerPrepareDeferred(before, after, action[2], action[3])
         [] action[1] = 4 -> PeerSendDelayedReady(before, after, action[2])
         [] action[1] = 5 -> CoordCommitAndLaunch(before, after, action[2])
         [] action[1] = 6 -> PeerCommit(before, after, action[2])
         [] action[1] = 7 -> PeerCompleteFrame(before, after, action[2], action[3])
         [] action[1] = 8 -> LocalCompleteFrame(before, after, action[2])
         [] action[1] = 9 -> CoordRetireFront(before, after, action[2])
         [] action[1] = 10 -> CoordStartMigration(before, after)
         [] action[1] = 11 -> PeerStartMigration(before, after, action[2])
         [] action[1] = 12 -> PeerFinishMigrationDrained(before, after, action[2], action[3] = 1)
         [] action[1] = 13 -> PeerFailMigrationUndrained(before, after, action[2])
         [] action[1] = 14 -> CoordPollPeerMigrationReply(before, after, action[2])
         [] action[1] = 15 -> CoordMigrationTimeout(before, after)
         [] action[1] = 16 -> CoordBeginClose(before, after)
         [] action[1] = 17 -> PeerObserveDrain(before, after, action[2])
         [] action[1] = 18 -> PeerObserveEof(before, after, action[2])
         [] action[1] = 19 -> PeerFinishDrainingFrames(before, after, action[2])
         [] action[1] = 20 -> PeerFinishDrainingMigration(before, after, action[2])
         [] action[1] = 21 -> CoordDrainConsumeTrailingMig(before, after, action[2])
         [] action[1] = 22 -> CoordDrainAckPeer(before, after, action[2])
         [] action[1] = 23 -> CoordFinishClose(before, after)
         [] action[1] = 24 -> CoordSleepPeersOk(before, after)
         [] action[1] = 25 -> CoordSleepPeersPartialFail(before, after)
         [] action[1] = 26 -> CoordWakePeersOk(before, after, action[2] = 1)
         [] action[1] = 27 -> CoordTuneGraphOk(before, after, action[2])
         [] action[1] = 28 -> CoordTuneGraphFailDrained(before, after, action[2], action[3])
         [] action[1] = 29 -> CoordTuneGraphFailUndrained(before, after, action[2], action[3])
         [] action[1] = 30 -> CoordResizeKvOk(before, after, action[2])
         [] action[1] = 31 -> CoordResizeKvPartialCommit(before, after, action[2], action[3])
         [] action[1] = 32 -> CoordResizeKvRollbackSubset(before, after)
         [] action[1] = 33 -> CoordResizeKvPoison(before, after)
         [] action[1] = 34 -> CoordApplyAdapterOk(before, after, action[2])
         [] action[1] = 35 -> CoordApplyAdapterPartialCommit(before, after, action[2], action[3])
         [] action[1] = 36 -> CoordApplyAdapterNonBaseReject(before, after)
         [] action[1] = 37 -> CoordApplyAdapterRollbackBase(before, after)
         [] action[1] = 38 -> CoordApplyAdapterPoison(before, after)
         [] OTHER -> FALSE
=========================================================================
