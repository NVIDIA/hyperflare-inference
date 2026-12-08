------------------------- MODULE CopyEngineGate -------------------------
EXTENDS Naturals, Sequences

CONSTANTS MaxPeers, MaxOffload, MaxUrgentStreak, MaxBackgroundStreak
VARIABLE state

PeerTurn == 0
UrgentTurn == 1
BackgroundTurn == 2

UrgentPrio == 0
BackgroundPrio == 1

Min(a, b) == IF a <= b THEN a ELSE b
BoolInt(b) == IF b THEN 1 ELSE 0
IntBool(i) == i = 1

OffloadActive(st) == st.urgentActive + st.bgActive

Initial == [
    peerActive |-> 0,
    peerWaiting |-> 0,
    urgentActive |-> 0,
    bgActive |-> 0,
    urgentWaiting |-> 0,
    bgWaiting |-> 0,
    bgUrgent |-> FALSE,
    peerStreak |-> 0,
    turn |-> PeerTurn,
    waveRemaining |-> 0,
    poisoned |-> FALSE,
    unconfirmedPeerLive |-> FALSE
]
Init == state = Initial

BackgroundStreakLimit(st) ==
    IF st.bgUrgent THEN MaxUrgentStreak ELSE MaxBackgroundStreak

CanArmUrgentWave(st) ==
    /\ ~st.poisoned
    /\ st.peerActive = 0
    /\ st.turn = PeerTurn
    /\ st.urgentWaiting > 0
    /\ st.peerStreak >= MaxUrgentStreak

CanArmBackgroundWave(st) ==
    /\ ~st.poisoned
    /\ st.peerActive = 0
    /\ st.turn = PeerTurn
    /\ st.urgentWaiting = 0
    /\ st.bgWaiting > 0
    /\ st.peerStreak >= BackgroundStreakLimit(st)

ArmUrgentWave(st) ==
    [st EXCEPT !.turn = UrgentTurn,
               !.waveRemaining = st.urgentWaiting,
               !.peerStreak = 0]

ArmBackgroundWave(st) ==
    [st EXCEPT !.turn = BackgroundTurn,
               !.waveRemaining = st.bgWaiting,
               !.peerStreak = 0]

MaybeArmOffloadWave(st) ==
    IF CanArmUrgentWave(st) THEN ArmUrgentWave(st)
    ELSE IF CanArmBackgroundWave(st) THEN ArmBackgroundWave(st)
    ELSE st

PeerNeedsWait(st) ==
    \/ OffloadActive(st) > 0
    \/ /\ st.peerActive = 0
       /\ st.turn # PeerTurn
       /\ st.waveRemaining > 0

OffloadMustWait(st, prio) ==
    IF st.peerActive > 0 THEN TRUE
    ELSE IF prio = UrgentPrio THEN
        (st.turn = BackgroundTurn /\ st.waveRemaining > 0)
        \/ (st.peerWaiting > 0 /\ ~(st.turn = UrgentTurn /\ st.waveRemaining > 0))
    ELSE
        IF st.urgentActive > 0 THEN TRUE
        ELSE IF st.turn = BackgroundTurn /\ st.waveRemaining > 0 THEN FALSE
        ELSE st.turn = UrgentTurn \/ st.peerWaiting > 0 \/ st.urgentWaiting > 0

TakeOffloadLease(st, prio) ==
    LET consumesWave ==
            (prio = UrgentPrio /\ st.turn = UrgentTurn /\ st.waveRemaining > 0)
            \/ (prio = BackgroundPrio /\ st.turn = BackgroundTurn /\ st.waveRemaining > 0)
        base ==
            IF consumesWave THEN
                [st EXCEPT !.waveRemaining = @ - 1,
                           !.turn = IF st.waveRemaining = 1 THEN PeerTurn ELSE st.turn]
            ELSE IF st.turn = PeerTurn /\ st.urgentWaiting = 0 THEN
                [st EXCEPT !.peerStreak = 0]
            ELSE
                st
    IN IF prio = UrgentPrio
       THEN [base EXCEPT !.urgentActive = @ + 1]
       ELSE [base EXCEPT !.bgActive = @ + 1]

PeerEnterImmediate(before, after) ==
    /\ ~before.poisoned
    /\ LET armed == MaybeArmOffloadWave(before)
       IN /\ armed.peerActive + armed.peerWaiting < MaxPeers
          /\ ~PeerNeedsWait(armed)
          /\ after = [armed EXCEPT !.turn = PeerTurn,
                                   !.peerStreak = IF armed.urgentWaiting > 0 \/ armed.bgWaiting > 0
                                                  THEN Min(armed.peerStreak + 1, MaxBackgroundStreak)
                                                  ELSE 0,
                                   !.peerActive = @ + 1]

PeerWaitStart(before, after) ==
    /\ ~before.poisoned
    /\ LET armed == MaybeArmOffloadWave(before)
       IN /\ armed.peerActive + armed.peerWaiting < MaxPeers
          /\ PeerNeedsWait(armed)
          /\ after = [armed EXCEPT !.peerWaiting = @ + 1]

PeerWakeAndEnter(before, after) ==
    /\ ~before.poisoned
    /\ before.peerWaiting > 0
    /\ ~PeerNeedsWait(before)
    /\ after = [before EXCEPT !.peerWaiting = @ - 1,
                              !.turn = PeerTurn,
                              !.peerStreak = IF before.urgentWaiting > 0 \/ before.bgWaiting > 0
                                             THEN Min(before.peerStreak + 1, MaxBackgroundStreak)
                                             ELSE 0,
                              !.peerActive = @ + 1]

PeerWaitTimeout(before, after) ==
    /\ ~before.poisoned
    /\ before.peerWaiting > 0
    /\ PeerNeedsWait(before)
    /\ after = [before EXCEPT !.peerWaiting = @ - 1]

PeerExit(before, after) ==
    /\ before.peerActive > 0
    /\ LET dec == [before EXCEPT !.peerActive = @ - 1]
       IN IF dec.peerActive > 0 \/ dec.poisoned
          THEN after = dec
          ELSE IF CanArmUrgentWave(dec)
               THEN after = ArmUrgentWave(dec)
               ELSE IF CanArmBackgroundWave(dec)
                    THEN after = ArmBackgroundWave(dec)
                    ELSE IF dec.urgentWaiting = 0 /\ dec.bgWaiting = 0
                         THEN after = [dec EXCEPT !.peerStreak = 0,
                                                  !.turn = IF dec.waveRemaining = 0
                                                           THEN PeerTurn
                                                           ELSE dec.turn]
                         ELSE after = dec

OffloadEnterImmediate(before, after, prio) ==
    /\ ~before.poisoned
    /\ prio \in {UrgentPrio, BackgroundPrio}
    /\ OffloadActive(before) + before.urgentWaiting + before.bgWaiting < MaxOffload
    /\ ~OffloadMustWait(before, prio)
    /\ after = TakeOffloadLease(before, prio)

OffloadWaitStart(before, after, prio) ==
    /\ ~before.poisoned
    /\ prio \in {UrgentPrio, BackgroundPrio}
    /\ OffloadActive(before) + before.urgentWaiting + before.bgWaiting < MaxOffload
    /\ OffloadMustWait(before, prio)
    /\ after = IF prio = UrgentPrio
               THEN [before EXCEPT !.urgentWaiting = @ + 1]
               ELSE [before EXCEPT !.bgWaiting = @ + 1]

OffloadWakeAndEnter(before, after, prio) ==
    /\ ~before.poisoned
    /\ prio \in {UrgentPrio, BackgroundPrio}
    /\ (IF prio = UrgentPrio THEN before.urgentWaiting > 0 ELSE before.bgWaiting > 0)
    /\ ~OffloadMustWait(before, prio)
    /\ LET dec == IF prio = UrgentPrio
                  THEN [before EXCEPT !.urgentWaiting = @ - 1]
                  ELSE [before EXCEPT !.bgWaiting = @ - 1]
       IN after = TakeOffloadLease(dec, prio)

OffloadTryReject(before, after, prio) ==
    /\ ~before.poisoned
    /\ prio \in {UrgentPrio, BackgroundPrio}
    /\ OffloadMustWait(before, prio)
    /\ after = before

OffloadExit(before, after, prio) ==
    /\ prio \in {UrgentPrio, BackgroundPrio}
    /\ IF prio = UrgentPrio
       THEN before.urgentActive > 0 /\ after = [before EXCEPT !.urgentActive = @ - 1]
       ELSE before.bgActive > 0 /\ after = [before EXCEPT !.bgActive = @ - 1]

ToggleBgUrgent(before, after, urgent) ==
    /\ ~before.poisoned
    /\ urgent \in BOOLEAN
    /\ before.bgUrgent # urgent
    /\ LET updated == [before EXCEPT !.bgUrgent = urgent]
       IN after = IF urgent THEN MaybeArmOffloadWave(updated) ELSE updated

Poison(before, after) ==
    /\ ~before.poisoned
    /\ after = [before EXCEPT !.poisoned = TRUE,
                              !.unconfirmedPeerLive = before.unconfirmedPeerLive
                                  \/ before.peerActive > 0
                                  \/ OffloadActive(before) = 0,
                              !.turn = PeerTurn,
                              !.waveRemaining = 0]

PeerAbortPoisoned(before, after) ==
    /\ before.poisoned
    /\ before.peerWaiting > 0
    /\ after = [before EXCEPT !.peerWaiting = @ - 1]

OffloadAbortPoisoned(before, after, prio) ==
    /\ before.poisoned
    /\ prio \in {UrgentPrio, BackgroundPrio}
    /\ (IF prio = UrgentPrio THEN before.urgentWaiting > 0 ELSE before.bgWaiting > 0)
    /\ after = IF prio = UrgentPrio
               THEN [before EXCEPT !.urgentWaiting = @ - 1]
               ELSE [before EXCEPT !.bgWaiting = @ - 1]

PoisonedReject(before, after) ==
    /\ before.poisoned
    /\ after = before

Next == PeerEnterImmediate(state, state')
     \/ PeerWaitStart(state, state')
     \/ PeerWakeAndEnter(state, state')
     \/ PeerWaitTimeout(state, state')
     \/ PeerExit(state, state')
     \/ (\E prio \in {UrgentPrio, BackgroundPrio} : OffloadEnterImmediate(state, state', prio))
     \/ (\E prio \in {UrgentPrio, BackgroundPrio} : OffloadWaitStart(state, state', prio))
     \/ (\E prio \in {UrgentPrio, BackgroundPrio} : OffloadWakeAndEnter(state, state', prio))
     \/ (\E prio \in {UrgentPrio, BackgroundPrio} : OffloadTryReject(state, state', prio))
     \/ (\E prio \in {UrgentPrio, BackgroundPrio} : OffloadExit(state, state', prio))
     \/ (\E urgent \in BOOLEAN : ToggleBgUrgent(state, state', urgent))
     \/ Poison(state, state')
     \/ PeerAbortPoisoned(state, state')
     \/ (\E prio \in {UrgentPrio, BackgroundPrio} : OffloadAbortPoisoned(state, state', prio))
     \/ PoisonedReject(state, state')

WellTyped(st) ==
    /\ st.peerActive \in 0..MaxPeers
    /\ st.peerWaiting \in 0..MaxPeers
    /\ st.peerActive + st.peerWaiting <= MaxPeers
    /\ st.urgentActive \in 0..MaxOffload
    /\ st.bgActive \in 0..MaxOffload
    /\ st.urgentWaiting \in 0..MaxOffload
    /\ st.bgWaiting \in 0..MaxOffload
    /\ OffloadActive(st) + st.urgentWaiting + st.bgWaiting <= MaxOffload
    /\ st.bgUrgent \in BOOLEAN
    /\ st.peerStreak \in 0..MaxBackgroundStreak
    /\ st.turn \in {PeerTurn, UrgentTurn, BackgroundTurn}
    /\ st.waveRemaining \in 0..MaxOffload
    /\ st.poisoned \in BOOLEAN
    /\ st.unconfirmedPeerLive \in BOOLEAN

MutualExclusionAt(st) ==
    ~(st.peerActive > 0 /\ OffloadActive(st) > 0)

UnconfirmedPeerExcludesOffloadAt(st) ==
    st.unconfirmedPeerLive => OffloadActive(st) = 0

PoisonedHasNoWaveAt(st) ==
    st.poisoned => (st.turn = PeerTurn /\ st.waveRemaining = 0)

OffloadWaveDrainableAt(st) ==
    /\ st.turn = UrgentTurn =>
        /\ ~st.poisoned
        /\ st.waveRemaining > 0
        /\ st.waveRemaining <= st.urgentWaiting
        /\ st.peerActive = 0
    /\ st.turn = BackgroundTurn =>
        /\ ~st.poisoned
        /\ st.waveRemaining > 0
        /\ st.waveRemaining <= st.bgWaiting
        /\ st.peerActive = 0
    /\ st.turn = PeerTurn => st.waveRemaining = 0

ProgressAvailableAt(st) ==
    (st.peerWaiting > 0 \/ st.urgentWaiting > 0 \/ st.bgWaiting > 0) =>
        IF st.poisoned THEN TRUE
        ELSE
            \/ st.peerActive > 0
            \/ OffloadActive(st) > 0
            \/ (st.peerWaiting > 0 /\ ~PeerNeedsWait(st))
            \/ (st.urgentWaiting > 0 /\ ~OffloadMustWait(st, UrgentPrio))
            \/ (st.bgWaiting > 0 /\ ~OffloadMustWait(st, BackgroundPrio))

ObservedSafe(st) ==
    /\ WellTyped(st)
    /\ MutualExclusionAt(st)
    /\ UnconfirmedPeerExcludesOffloadAt(st)
    /\ PoisonedHasNoWaveAt(st)
    /\ OffloadWaveDrainableAt(st)
    /\ ProgressAvailableAt(st)

TypeOK == WellTyped(state)
MutualExclusion == MutualExclusionAt(state)
UnconfirmedPeerExcludesOffload == UnconfirmedPeerExcludesOffloadAt(state)
PoisonedHasNoWave == PoisonedHasNoWaveAt(state)
OffloadWaveDrainable == OffloadWaveDrainableAt(state)
ProgressAvailable == ProgressAvailableAt(state)

Projection(st) == <<
    st.peerActive,
    st.peerWaiting,
    st.urgentActive,
    st.bgActive,
    st.urgentWaiting,
    st.bgWaiting,
    BoolInt(st.bgUrgent),
    st.peerStreak,
    st.turn,
    st.waveRemaining,
    BoolInt(st.poisoned),
    BoolInt(st.unconfirmedPeerLive)
>>

Decode(v) == [
    peerActive |-> v[1],
    peerWaiting |-> v[2],
    urgentActive |-> v[3],
    bgActive |-> v[4],
    urgentWaiting |-> v[5],
    bgWaiting |-> v[6],
    bgUrgent |-> IntBool(v[7]),
    peerStreak |-> v[8],
    turn |-> v[9],
    waveRemaining |-> v[10],
    poisoned |-> IntBool(v[11]),
    unconfirmedPeerLive |-> IntBool(v[12])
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
       /\ CASE action[1] = 1 -> PeerEnterImmediate(before, after)
         [] action[1] = 2 -> PeerWaitStart(before, after)
         [] action[1] = 3 -> PeerWakeAndEnter(before, after)
         [] action[1] = 4 -> PeerWaitTimeout(before, after)
         [] action[1] = 5 -> PeerExit(before, after)
         [] action[1] = 6 -> OffloadEnterImmediate(before, after, action[2])
         [] action[1] = 7 -> OffloadWaitStart(before, after, action[2])
         [] action[1] = 8 -> OffloadWakeAndEnter(before, after, action[2])
         [] action[1] = 9 -> OffloadTryReject(before, after, action[2])
         [] action[1] = 10 -> OffloadExit(before, after, action[2])
         [] action[1] = 11 -> ToggleBgUrgent(before, after, IntBool(action[2]))
         [] action[1] = 12 -> Poison(before, after)
         [] action[1] = 13 -> PeerAbortPoisoned(before, after)
         [] action[1] = 14 -> OffloadAbortPoisoned(before, after, action[2])
         [] action[1] = 15 -> PoisonedReject(before, after)
         [] OTHER -> FALSE

Spec == Init /\ [][Next]_state
=============================================================================
