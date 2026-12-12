--------------------- MODULE ReclaimedPageZeroing ---------------------
EXTENDS Naturals, Integers, Sequences, FiniteSets

VARIABLE state

\* Three physical KV pages: {0, 1} are device VRAM pages, {2} is a host VMM page.
\* Snapshot 0 aliases onto device page 1; snapshot 1 aliases onto host page 2.
\* Snapshot 2 has an empty alias range (0..0) and backs the quiescent checkpoint `cp`
\* initially resident on clean device page 0.
Pages == {0, 1, 2}
DevicePages == {0, 1}
HostPages == {2}
SnapPages == {1, 2}
NonePage == 3

Bits(mask) == {p \in Pages : (mask \div (2 ^ p)) % 2 = 1}
Mask(ids) == (IF 0 \in ids THEN 1 ELSE 0)
           + (IF 1 \in ids THEN 2 ELSE 0)
           + (IF 2 \in ids THEN 4 ELSE 0)

\* Initial state:
\*   cpPage = 0 (clean ready checkpoint on device page 0)
\*   aliasedMask = 6 ({1, 2} held by snapshots 0 and 1)
\*   freeMask = 0, dirtyMask = 0
\*   reqPage = 3 (none), restorePage = 3 (none), restoreFetching = 0
\*   migDir = 0 (none), migDst = 3 (none), lastCleared = 3 (none)
Initial == [
    cpPage |-> 0,
    aliasedMask |-> 6,
    freeMask |-> 0,
    dirtyMask |-> 0,
    reqPage |-> NonePage,
    restorePage |-> NonePage,
    restoreFetching |-> 0,
    migDir |-> 0,
    migDst |-> NonePage,
    lastCleared |-> NonePage
]
Init == state = Initial

\* Release an aliased snapshot: last ref drops to zero, returning the page to free_pages
\* and marking page_holds_row_bytes[p] = TRUE (dirty).
ReleaseSnapshot(before, after, p) ==
    /\ p \in SnapPages
    /\ p \in Bits(before.aliasedMask)
    /\ after = [before EXCEPT
           !.aliasedMask = Mask(Bits(before.aliasedMask) \ {p}),
           !.freeMask = Mask(Bits(before.freeMask) \cup {p}),
           !.dirtyMask = Mask(Bits(before.dirtyMask) \cup {p}),
           !.lastCleared = NonePage]

\* Reserve an aliased snapshot over a currently free alias page (removes from free_pages).
ReserveSnapshot(before, after, p) ==
    /\ p \in SnapPages
    /\ p \in Bits(before.freeMask)
    /\ after = [before EXCEPT
           !.aliasedMask = Mask(Bits(before.aliasedMask) \cup {p}),
           !.freeMask = Mask(Bits(before.freeMask) \ {p}),
           !.lastCleared = NonePage]

\* Normal GPU allocation via RequestScheduler::commit(): consumes a free page into an
\* active request's private page table and atomically consumes page_holds_row_bytes[p]
\* into TextSubmission::cleared_pages (in-stream cuMemsetD8Async before cuGraphLaunch).
CommitReuse(before, after, p, wasDirty) ==
    /\ before.reqPage = NonePage
    /\ p \in Bits(before.freeMask)
    /\ wasDirty = (IF p \in Bits(before.dirtyMask) THEN 1 ELSE 0)
    /\ after = [before EXCEPT
           !.freeMask = Mask(Bits(before.freeMask) \ {p}),
           !.dirtyMask = Mask(Bits(before.dirtyMask) \ {p}),
           !.reqPage = p,
           !.lastCleared = IF wasDirty = 1 THEN p ELSE NonePage]

\* Request finishes/cancels and returns its clean private page to free_pages.
FinishRequest(before, after) ==
    /\ before.reqPage \in Pages
    /\ after = [before EXCEPT
           !.freeMask = Mask(Bits(before.freeMask) \cup {before.reqPage}),
           !.reqPage = NonePage,
           !.lastCleared = NonePage]

\* Host prefix restore reserves a free inbound page (dirty_reclaimed_pages peek does not clear).
BeginHostRestore(before, after, p) ==
    /\ before.restorePage = NonePage
    /\ p \in Bits(before.freeMask)
    /\ after = [before EXCEPT
           !.freeMask = Mask(Bits(before.freeMask) \ {p}),
           !.restorePage = p,
           !.restoreFetching = 0,
           !.lastCleared = NonePage]

\* Dirty inbound restore page is zeroed on dedicated zero stream, then clear_dirty_reclaimed_pages
\* clears its dirty bit strictly before HostStore::fetch starts.
ZeroRestoreOk(before, after) ==
    /\ before.restorePage \in Pages
    /\ before.restoreFetching = 0
    /\ before.restorePage \in Bits(before.dirtyMask)
    /\ after = [before EXCEPT
           !.dirtyMask = Mask(Bits(before.dirtyMask) \ {before.restorePage}),
           !.restoreFetching = 1,
           !.lastCleared = NonePage]

\* Clean inbound restore page enters HostStore::fetch directly without zeroing.
StartFetchClean(before, after) ==
    /\ before.restorePage \in Pages
    /\ before.restoreFetching = 0
    /\ before.restorePage \notin Bits(before.dirtyMask)
    /\ after = [before EXCEPT
           !.restoreFetching = 1,
           !.lastCleared = NonePage]

\* Failed GPU zeroing during host restore preserves dirty bit and aborts before HostStore::fetch.
ZeroRestoreErr(before, after) ==
    /\ before.restorePage \in Pages
    /\ before.restoreFetching = 0
    /\ before.restorePage \in Bits(before.dirtyMask)
    /\ after = [before EXCEPT
           !.freeMask = Mask(Bits(before.freeMask) \cup {before.restorePage}),
           !.restorePage = NonePage,
           !.lastCleared = NonePage]

\* Host restore completes and releases the restored page back to free_pages (clean).
FinishHostRestore(before, after) ==
    /\ before.restorePage \in Pages
    /\ before.restoreFetching = 1
    /\ after = [before EXCEPT
           !.freeMask = Mask(Bits(before.freeMask) \cup {before.restorePage}),
           !.restorePage = NonePage,
           !.restoreFetching = 0,
           !.lastCleared = NonePage]

\* Two-tier device->host demotion reserves a free host destination page (may be dirty).
BeginDemote(before, after, dst) ==
    /\ before.migDir = 0
    /\ before.cpPage \in DevicePages
    /\ dst \in (Bits(before.freeMask) \cap HostPages)
    /\ after = [before EXCEPT
           !.freeMask = Mask(Bits(before.freeMask) \ {dst}),
           !.migDir = 1,
           !.migDst = dst,
           !.lastCleared = NonePage]

\* Full-page D2H demotion commit overwrites dst, clears its dirty bit, and frees clean src.
CommitDemote(before, after) ==
    /\ before.migDir = 1
    /\ before.migDst \in HostPages
    /\ after = [before EXCEPT
           !.cpPage = before.migDst,
           !.freeMask = Mask(Bits(before.freeMask) \cup {before.cpPage}),
           !.dirtyMask = Mask(Bits(before.dirtyMask) \ {before.migDst}),
           !.migDir = 0,
           !.migDst = NonePage,
           !.lastCleared = NonePage]

\* Aborted demotion returns dst to free_pages without clearing dirtyMask.
AbortDemote(before, after) ==
    /\ before.migDir = 1
    /\ before.migDst \in HostPages
    /\ after = [before EXCEPT
           !.freeMask = Mask(Bits(before.freeMask) \cup {before.migDst}),
           !.migDir = 0,
           !.migDst = NonePage,
           !.lastCleared = NonePage]

\* Two-tier host->device promotion reserves a free device destination page (may be dirty).
BeginPromote(before, after, dst) ==
    /\ before.migDir = 0
    /\ before.cpPage \in HostPages
    /\ dst \in (Bits(before.freeMask) \cap DevicePages)
    /\ after = [before EXCEPT
           !.freeMask = Mask(Bits(before.freeMask) \ {dst}),
           !.migDir = 2,
           !.migDst = dst,
           !.lastCleared = NonePage]

\* Full-page H2D promotion commit overwrites dst, clears its dirty bit, and frees clean src.
CommitPromote(before, after) ==
    /\ before.migDir = 2
    /\ before.migDst \in DevicePages
    /\ after = [before EXCEPT
           !.cpPage = before.migDst,
           !.freeMask = Mask(Bits(before.freeMask) \cup {before.cpPage}),
           !.dirtyMask = Mask(Bits(before.dirtyMask) \ {before.migDst}),
           !.migDir = 0,
           !.migDst = NonePage,
           !.lastCleared = NonePage]

\* Aborted promotion returns dst to free_pages without clearing dirtyMask.
AbortPromote(before, after) ==
    /\ before.migDir = 2
    /\ before.migDst \in DevicePages
    /\ after = [before EXCEPT
           !.freeMask = Mask(Bits(before.freeMask) \cup {before.migDst}),
           !.migDir = 0,
           !.migDst = NonePage,
           !.lastCleared = NonePage]

Step(before, after) ==
    (\E p \in SnapPages : ReleaseSnapshot(before, after, p) \/ ReserveSnapshot(before, after, p))
    \/ (\E p \in Pages, d \in 0..1 : CommitReuse(before, after, p, d))
    \/ FinishRequest(before, after)
    \/ (\E p \in Pages : BeginHostRestore(before, after, p))
    \/ ZeroRestoreOk(before, after)
    \/ StartFetchClean(before, after)
    \/ ZeroRestoreErr(before, after)
    \/ FinishHostRestore(before, after)
    \/ (\E dst \in HostPages : BeginDemote(before, after, dst))
    \/ CommitDemote(before, after)
    \/ AbortDemote(before, after)
    \/ (\E dst \in DevicePages : BeginPromote(before, after, dst))
    \/ CommitPromote(before, after)
    \/ AbortPromote(before, after)
Next == Step(state, state')

WellTyped(st) ==
    /\ st.cpPage \in Pages
    /\ st.aliasedMask \in 0..7
    /\ st.freeMask \in 0..7
    /\ st.dirtyMask \in 0..7
    /\ st.reqPage \in 0..NonePage
    /\ st.restorePage \in 0..NonePage
    /\ st.restoreFetching \in 0..1
    /\ st.migDir \in 0..2
    /\ st.migDst \in 0..NonePage
    /\ st.lastCleared \in 0..NonePage

ReqSet(st) == IF st.reqPage \in Pages THEN {st.reqPage} ELSE {}
RestoreSet(st) == IF st.restorePage \in Pages THEN {st.restorePage} ELSE {}
MigSet(st) == IF st.migDst \in Pages THEN {st.migDst} ELSE {}

PagePartitionAt(st) ==
    LET cp == {st.cpPage}
        aliased == Bits(st.aliasedMask)
        free == Bits(st.freeMask)
        req == ReqSet(st)
        res == RestoreSet(st)
        mig == MigSet(st)
    IN /\ aliased \subseteq SnapPages
       /\ cp \cap aliased = {}
       /\ cp \cap free = {}
       /\ cp \cap req = {}
       /\ cp \cap res = {}
       /\ cp \cap mig = {}
       /\ aliased \cap free = {}
       /\ aliased \cap req = {}
       /\ aliased \cap res = {}
       /\ aliased \cap mig = {}
       /\ free \cap req = {}
       /\ free \cap res = {}
       /\ free \cap mig = {}
       /\ req \cap res = {}
       /\ req \cap mig = {}
       /\ res \cap mig = {}
       /\ (cp \cup aliased \cup free \cup req \cup res \cup mig) = Pages

NoUnzeroedActiveUseAt(st) ==
    /\ st.cpPage \notin Bits(st.dirtyMask)
    /\ (st.reqPage \in Pages => st.reqPage \notin Bits(st.dirtyMask))
    /\ (st.restoreFetching = 1 => st.restorePage \notin Bits(st.dirtyMask))

LastClearedMatchesCleanOwnerAt(st) ==
    st.lastCleared \in Pages =>
        /\ st.lastCleared = st.reqPage
        /\ st.lastCleared \notin Bits(st.dirtyMask)

MigrationAndRestoreConsistencyAt(st) ==
    /\ (st.migDir = 0 <=> st.migDst = NonePage)
    /\ (st.migDir = 1 => st.cpPage \in DevicePages /\ st.migDst \in HostPages)
    /\ (st.migDir = 2 => st.cpPage \in HostPages /\ st.migDst \in DevicePages)
    /\ (st.restoreFetching = 1 => st.restorePage \in Pages)

ObservedSafe(st) ==
    /\ WellTyped(st)
    /\ PagePartitionAt(st)
    /\ NoUnzeroedActiveUseAt(st)
    /\ LastClearedMatchesCleanOwnerAt(st)
    /\ MigrationAndRestoreConsistencyAt(st)

TypeOK == WellTyped(state)
PagePartition == PagePartitionAt(state)
NoUnzeroedActiveUse == NoUnzeroedActiveUseAt(state)
LastClearedMatchesCleanOwner == LastClearedMatchesCleanOwnerAt(state)
MigrationAndRestoreConsistency == MigrationAndRestoreConsistencyAt(state)

Projection(st) == <<st.cpPage, st.aliasedMask, st.freeMask, st.dirtyMask,
                    st.reqPage, st.restorePage, st.restoreFetching,
                    st.migDir, st.migDst, st.lastCleared>>
Decode(v) == [
    cpPage |-> v[1],
    aliasedMask |-> v[2],
    freeMask |-> v[3],
    dirtyMask |-> v[4],
    reqPage |-> v[5],
    restorePage |-> v[6],
    restoreFetching |-> v[7],
    migDir |-> v[8],
    migDst |-> v[9],
    lastCleared |-> v[10]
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
       /\ CASE action[1] = 1 -> ReleaseSnapshot(before, after, action[2])
            [] action[1] = 2 -> ReserveSnapshot(before, after, action[2])
            [] action[1] = 3 -> CommitReuse(before, after, action[2], action[3])
            [] action[1] = 4 -> FinishRequest(before, after)
            [] action[1] = 5 -> BeginHostRestore(before, after, action[2])
            [] action[1] = 6 -> ZeroRestoreOk(before, after)
            [] action[1] = 7 -> StartFetchClean(before, after)
            [] action[1] = 8 -> ZeroRestoreErr(before, after)
            [] action[1] = 9 -> FinishHostRestore(before, after)
            [] action[1] = 10 -> BeginDemote(before, after, action[2])
            [] action[1] = 11 -> CommitDemote(before, after)
            [] action[1] = 12 -> AbortDemote(before, after)
            [] action[1] = 13 -> BeginPromote(before, after, action[2])
            [] action[1] = 14 -> CommitPromote(before, after)
            [] action[1] = 15 -> AbortPromote(before, after)
            [] action[1] = 16 -> after = before
            [] OTHER -> FALSE

Spec == Init /\ [][Next]_state
=============================================================================
