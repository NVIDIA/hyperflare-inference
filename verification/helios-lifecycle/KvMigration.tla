--------------------------- MODULE KvMigration ---------------------------
EXTENDS Naturals, Integers, Sequences, FiniteSets

VARIABLE state

Pages == 0..4
DevicePages == {0, 1}
HostPages == {2, 3, 4}
AliasedPage == 4

Bits(mask) == {p \in Pages : (mask \div (2 ^ p)) % 2 = 1}
Mask(ids) == (IF 0 \in ids THEN 1 ELSE 0)
           + (IF 1 \in ids THEN 2 ELSE 0)
           + (IF 2 \in ids THEN 4 ELSE 0)
           + (IF 3 \in ids THEN 8 ELSE 0)
           + (IF 4 \in ids THEN 16 ELSE 0)
MinOf(S) == CHOOSE x \in S : \A y \in S : x <= y

\* Initial state: one ready checkpoint owns device page 0 and snapshot 0
\* (aliased onto host page 4, which removes page 4 from free_pages while held).
\* Pages {1, 2, 3} are in free_pages (bitmask 14).
Initial == [
    done |-> 0,
    lastUse |-> 0,
    cpPage |-> 0,
    cpPins |-> 0,
    readerPin |-> 0,
    activePin |-> 0,
    activeResPage |-> 0,
    activeSharedPage |-> 0,
    migDir |-> 0,
    migSrc |-> 0,
    migDst |-> 0,
    freeMask |-> 14,
    leakedMask |-> 0
]
Init == state = Initial

UnaliasedFree(st) == Bits(st.freeMask) \ {AliasedPage}
UnaliasedHostFree(st) == (Bits(st.freeMask) \cap HostPages) \ {AliasedPage}
UnaliasedDeviceFree(st) == (Bits(st.freeMask) \cap DevicePages) \ {AliasedPage}

BeginDemote(before, after) ==
    /\ before.migDir = 0
    /\ before.cpPins = 0
    /\ before.lastUse <= before.done
    /\ before.cpPage \in DevicePages
    /\ UnaliasedHostFree(before) # {}
    /\ LET dst == MinOf(UnaliasedHostFree(before))
       IN after = [before EXCEPT
              !.migDir = 1,
              !.migSrc = before.cpPage,
              !.migDst = dst,
              !.cpPins = @ + 1,
              !.freeMask = Mask(Bits(before.freeMask) \ {dst})]

CommitDemote(before, after) ==
    /\ before.migDir = 1
    /\ after = [before EXCEPT
           !.migDir = 0,
           !.migSrc = 0,
           !.migDst = 0,
           !.cpPins = @ - 1,
           !.cpPage = before.migDst,
           !.freeMask = Mask(Bits(before.freeMask) \cup {before.migSrc})]

BeginPromote(before, after) ==
    /\ before.migDir = 0
    /\ before.cpPins = 0
    /\ before.lastUse <= before.done
    /\ before.cpPage \in HostPages
    /\ UnaliasedDeviceFree(before) # {}
    /\ LET dst == MinOf(UnaliasedDeviceFree(before))
       IN after = [before EXCEPT
              !.migDir = 2,
              !.migSrc = before.cpPage,
              !.migDst = dst,
              !.cpPins = @ + 1,
              !.freeMask = Mask(Bits(before.freeMask) \ {dst})]

CommitPromote(before, after) ==
    /\ before.migDir = 2
    /\ after = [before EXCEPT
           !.migDir = 0,
           !.migSrc = 0,
           !.migDst = 0,
           !.cpPins = @ - 1,
           !.cpPage = before.migDst,
           !.freeMask = Mask(Bits(before.freeMask) \cup {before.migSrc})]

AdmitActive(before, after) ==
    /\ before.activePin = 0
    /\ before.migDir = 0
    /\ UnaliasedFree(before) # {}
    /\ LET res == MinOf(UnaliasedFree(before))
       IN after = [before EXCEPT
              !.activePin = 1,
              !.activeResPage = res,
              !.activeSharedPage = before.cpPage,
              !.cpPins = @ + 1,
              !.freeMask = Mask(Bits(before.freeMask) \ {res})]

CancelActive(before, after) ==
    /\ before.activePin = 1
    /\ before.migDir = 0
    /\ after = [before EXCEPT
           !.activePin = 0,
           !.activeResPage = 0,
           !.activeSharedPage = 0,
           !.cpPins = @ - 1,
           !.freeMask = Mask(Bits(before.freeMask) \cup {before.activeResPage})]

BeginActivePromote(before, after) ==
    /\ before.migDir = 0
    /\ before.activePin = 1
    /\ before.readerPin = 0
    /\ before.cpPins = before.activePin
    /\ before.lastUse <= before.done
    /\ before.cpPage \in HostPages
    /\ UnaliasedDeviceFree(before) # {}
    /\ LET dst == MinOf(UnaliasedDeviceFree(before))
       IN after = [before EXCEPT
              !.migDir = 3,
              !.migSrc = before.cpPage,
              !.migDst = dst,
              !.cpPins = @ + 1,
              !.freeMask = Mask(Bits(before.freeMask) \ {dst})]

CommitActivePromote(before, after) ==
    /\ before.migDir = 3
    /\ after = [before EXCEPT
           !.migDir = 0,
           !.migSrc = 0,
           !.migDst = 0,
           !.cpPins = @ - 1,
           !.cpPage = before.migDst,
           !.activeSharedPage = before.migDst,
           !.freeMask = Mask(Bits(before.freeMask) \cup {before.migSrc})]

AbortDrained(before, after) ==
    /\ before.migDir \in {1, 2, 3}
    /\ after = [before EXCEPT
           !.migDir = 0,
           !.migSrc = 0,
           !.migDst = 0,
           !.cpPins = @ - 1,
           !.freeMask = Mask(Bits(before.freeMask) \cup {before.migDst})]

AbortUnconfirmed(before, after) ==
    /\ before.migDir \in {1, 2, 3}
    /\ after = [before EXCEPT
           !.migDir = 0,
           !.migSrc = 0,
           !.migDst = 0,
           !.cpPins = @ - 1,
           !.leakedMask = Mask(Bits(before.leakedMask) \cup {before.migDst})]

PinReader(before, after) ==
    /\ before.readerPin = 0
    /\ before.migDir = 0
    /\ after = [before EXCEPT !.readerPin = 1, !.cpPins = @ + 1]

UseReader(before, after, fence) ==
    /\ before.readerPin = 1
    /\ fence \in (before.lastUse + 1)..2
    /\ after = [before EXCEPT !.lastUse = fence]

UnpinReader(before, after) ==
    /\ before.readerPin = 1
    /\ after = [before EXCEPT !.readerPin = 0, !.cpPins = @ - 1]

Complete(before, after, fence) ==
    /\ fence \in (before.done + 1)..2
    /\ after = [before EXCEPT !.done = fence]

Step(before, after) ==
    \/ BeginDemote(before, after)
    \/ CommitDemote(before, after)
    \/ BeginPromote(before, after)
    \/ CommitPromote(before, after)
    \/ AbortDrained(before, after)
    \/ AbortUnconfirmed(before, after)
    \/ PinReader(before, after)
    \/ (\E fence \in 1..2 : UseReader(before, after, fence))
    \/ UnpinReader(before, after)
    \/ (\E fence \in 1..2 : Complete(before, after, fence))
    \/ AdmitActive(before, after)
    \/ CancelActive(before, after)
    \/ BeginActivePromote(before, after)
    \/ CommitActivePromote(before, after)
Next == Step(state, state')

WellTyped(st) ==
    /\ st.done \in 0..2
    /\ st.lastUse \in 0..2
    /\ st.cpPage \in Pages
    /\ st.cpPins \in 0..3
    /\ st.readerPin \in 0..1
    /\ st.activePin \in 0..1
    /\ st.activeResPage \in Pages
    /\ st.activeSharedPage \in Pages
    /\ st.migDir \in 0..3
    /\ st.migSrc \in Pages
    /\ st.migDst \in Pages
    /\ st.freeMask \in 0..31
    /\ st.leakedMask \in 0..31

ActiveResSet(st) == IF st.activePin = 1 THEN {st.activeResPage} ELSE {}
ReservedSet(st) == IF st.migDir # 0 THEN {st.migDst} ELSE {}

PagePartitionAt(st) ==
    LET cp == {st.cpPage}
        aliased == {AliasedPage}
        activeRes == ActiveResSet(st)
        free == Bits(st.freeMask)
        res == ReservedSet(st)
        leaked == Bits(st.leakedMask)
    IN /\ cp \cap aliased = {}
       /\ cp \cap activeRes = {}
       /\ cp \cap free = {}
       /\ cp \cap res = {}
       /\ cp \cap leaked = {}
       /\ aliased \cap activeRes = {}
       /\ aliased \cap free = {}
       /\ aliased \cap res = {}
       /\ aliased \cap leaked = {}
       /\ activeRes \cap free = {}
       /\ activeRes \cap res = {}
       /\ activeRes \cap leaked = {}
       /\ free \cap res = {}
       /\ free \cap leaked = {}
       /\ res \cap leaked = {}
       /\ (cp \cup aliased \cup activeRes \cup free \cup res \cup leaked) = Pages

MigrationHoldsPinAndTierAt(st) ==
    /\ st.cpPins = st.readerPin + st.activePin + (IF st.migDir # 0 THEN 1 ELSE 0)
    /\ (st.migDir = 0 => st.migSrc = 0 /\ st.migDst = 0)
    /\ (st.migDir = 1 => st.migSrc = st.cpPage /\ st.migSrc \in DevicePages /\ st.migDst \in HostPages /\ st.activePin = 0 /\ st.readerPin = 0)
    /\ (st.migDir = 2 => st.migSrc = st.cpPage /\ st.migSrc \in HostPages /\ st.migDst \in DevicePages /\ st.activePin = 0 /\ st.readerPin = 0)
    /\ (st.migDir = 3 => st.migSrc = st.cpPage /\ st.migSrc \in HostPages /\ st.migDst \in DevicePages /\ st.activePin = 1 /\ st.readerPin = 0)

MigrationRequiresQuiescenceAt(st) ==
    st.migDir # 0 => st.lastUse <= st.done

AliasedPageNeverMigratedAt(st) ==
    /\ st.cpPage # AliasedPage
    /\ (st.migDir # 0 => st.migDst # AliasedPage)
    /\ (st.activePin = 1 => st.activeResPage # AliasedPage)
    /\ AliasedPage \notin Bits(st.leakedMask)

ActiveSharedMatchesCheckpointAt(st) ==
    /\ (st.activePin = 1 => st.activeSharedPage = st.cpPage)
    /\ (st.activePin = 0 => st.activeSharedPage = 0 /\ st.activeResPage = 0)

ObservedSafe(st) ==
    /\ WellTyped(st)
    /\ PagePartitionAt(st)
    /\ MigrationHoldsPinAndTierAt(st)
    /\ MigrationRequiresQuiescenceAt(st)
    /\ AliasedPageNeverMigratedAt(st)
    /\ ActiveSharedMatchesCheckpointAt(st)

TypeOK == WellTyped(state)
PagePartition == PagePartitionAt(state)
MigrationHoldsPinAndTier == MigrationHoldsPinAndTierAt(state)
MigrationRequiresQuiescence == MigrationRequiresQuiescenceAt(state)
AliasedPageNeverMigrated == AliasedPageNeverMigratedAt(state)
ActiveSharedMatchesCheckpoint == ActiveSharedMatchesCheckpointAt(state)

Projection(st) == <<st.done, st.lastUse, st.cpPage, st.cpPins, st.readerPin,
                    st.activePin, st.activeResPage, st.activeSharedPage,
                    st.migDir, st.migSrc, st.migDst, st.freeMask, st.leakedMask>>
Decode(v) == [done |-> v[1], lastUse |-> v[2], cpPage |-> v[3], cpPins |-> v[4],
              readerPin |-> v[5], activePin |-> v[6], activeResPage |-> v[7],
              activeSharedPage |-> v[8], migDir |-> v[9], migSrc |-> v[10],
              migDst |-> v[11], freeMask |-> v[12], leakedMask |-> v[13]]
ObservedState(v) == Decode(v)

AllowedEdge(edge) ==
    LET before == Decode(edge[1])
        action == edge[2]
        after == Decode(edge[3])
    IN /\ Projection(before) = edge[1] /\ Projection(after) = edge[3]
       /\ ObservedSafe(before) /\ ObservedSafe(after)
       /\ CASE action[1] = 1 -> BeginDemote(before, after)
            [] action[1] = 2 -> CommitDemote(before, after)
            [] action[1] = 3 -> BeginPromote(before, after)
            [] action[1] = 4 -> CommitPromote(before, after)
            [] action[1] = 5 -> AbortDrained(before, after)
            [] action[1] = 6 -> AbortUnconfirmed(before, after)
            [] action[1] = 7 -> PinReader(before, after)
            [] action[1] = 8 -> UseReader(before, after, action[3])
            [] action[1] = 9 -> UnpinReader(before, after)
            [] action[1] = 10 -> Complete(before, after, action[3])
            [] action[1] = 11 -> after = before
            [] action[1] = 12 -> AdmitActive(before, after)
            [] action[1] = 13 -> CancelActive(before, after)
            [] action[1] = 14 -> BeginActivePromote(before, after)
            [] action[1] = 15 -> CommitActivePromote(before, after)
            [] OTHER -> FALSE

Spec == Init /\ [][Next]_state
=============================================================================
