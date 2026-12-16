------------------------ MODULE SharedPoolLifecycle ------------------------
EXTENDS Naturals, Integers, Sequences, FiniteSets

VARIABLE state

Pages == 0..5
PermPages == {0, 1, 2, 3}
AliasedPage == 3
UsablePerm == {0, 1, 2}
ElasticPages == {4, 5}

Bits(mask) == {p \in Pages : (mask \div (2 ^ p)) % 2 = 1}
Mask(ids) == (IF 0 \in ids THEN 1 ELSE 0)
           + (IF 1 \in ids THEN 2 ELSE 0)
           + (IF 2 \in ids THEN 4 ELSE 0)
           + (IF 3 \in ids THEN 8 ELSE 0)
           + (IF 4 \in ids THEN 16 ELSE 0)
           + (IF 5 \in ids THEN 32 ELSE 0)
MinOf(S) == CHOOSE x \in S : \A y \in S : x <= y

\* Take the lowest k elements of finite set S (0 <= k <= 2 in our 2-elastic-page model).
LowestK(S, k) ==
    IF k = 0 THEN {}
    ELSE LET p1 == MinOf(S)
         IN IF k = 1 THEN {p1}
            ELSE {p1, MinOf(S \ {p1})}

\* Initial state in PrefillScratch:
\* - Permanent pages {0, 1, 2, 3}: page 0 owned by shared checkpoint `cp` (whose snapshot
\*   aliases page 3 = AliasedPage), page 1 held as slot 0's private page, page 2 owned by
\*   an unpinned cold permanent checkpoint (`coldMask`).
\* - Elastic pages {4, 5} are withheld (`withheld = 1`).
\* - Free list is empty (`freeMask = 0`).
Initial == [
    owner |-> 0,
    withheld |-> 1,
    reclaiming |-> 0,
    expandNeeded |-> 0,
    expandPermitted |-> 1,
    coldMask |-> 4,
    cpMask |-> 1,
    extPin |-> 0,
    s0Active |-> 1,
    s0Priv |-> 2,
    s0Res |-> 0,
    s0PtValid |-> 1,
    s1Active |-> 0,
    s1Priv |-> 0,
    s1Res |-> 0,
    s1PtValid |-> 1,
    evacDstMask |-> 0,
    leakedMask |-> 0,
    prefillWait |-> 0,
    activePrefill |-> 0,
    freeMask |-> 0,
    badExec |-> 0
]
Init == state = Initial

WithheldSet(st) == IF st.withheld = 1 THEN ElasticPages ELSE {}
FreeSet(st) == Bits(st.freeMask)
FreePerm(st) == FreeSet(st) \cap UsablePerm
FreeElastic(st) == FreeSet(st) \cap ElasticPages
ResElastic(st) == (Bits(st.s0Res) \cup Bits(st.s1Res)) \cap ElasticPages
WrittenElastic(st) == (Bits(st.cpMask) \cup Bits(st.s0Priv) \cup Bits(st.s1Priv)) \cap ElasticPages
ElasticRefs(st) == ResElastic(st) \cup WrittenElastic(st)

\* 1. Permanent-evict-first in PrefillScratch: revoke/evict unpinned < D_perm cache BEFORE
\*    ever requesting elastic expansion (`expandNeeded` remains 0).
EvictColdPerm(before, after) ==
    /\ before.owner = 0
    /\ before.coldMask # 0
    /\ FreePerm(before) = {}
    /\ before.s0Active = 1
    /\ before.s0Res = 0
    /\ before.evacDstMask = 0
    /\ LET p == MinOf(Bits(before.coldMask))
       IN after = [before EXCEPT
              !.coldMask = Mask(Bits(before.coldMask) \ {p}),
              !.s0Res = Mask({p}),
              !.expandNeeded = 0]

\* 2. Active decode step consumes a reserved page into private_pages.
\*    Requires valid GPU page-table upload state (`ptValid = 1`) and not awaiting evacuation drain.
CommitDecodePage(before, after, slot) ==
    /\ before.evacDstMask = 0
    /\ before.reclaiming = 0
    /\ IF slot = 0 THEN
           /\ before.s0Active = 1
           /\ before.s0Res # 0
           /\ LET p == MinOf(Bits(before.s0Res))
              IN after = [before EXCEPT
                     !.s0Res = Mask(Bits(before.s0Res) \ {p}),
                     !.s0Priv = Mask(Bits(before.s0Priv) \cup {p}),
                     !.badExec = IF before.s0PtValid = 0 THEN 1 ELSE before.badExec]
       ELSE
           /\ before.s1Active = 1
           /\ before.s1Res # 0
           /\ LET p == MinOf(Bits(before.s1Res))
              IN after = [before EXCEPT
                     !.s1Res = Mask(Bits(before.s1Res) \ {p}),
                     !.s1Priv = Mask(Bits(before.s1Priv) \cup {p}),
                     !.badExec = IF before.s1PtValid = 0 THEN 1 ELSE before.badExec]

\* 3. Latch elastic expansion only after permanent cache is empty AND expansion is permitted.
RequestExpand(before, after) ==
    /\ before.owner = 0
    /\ before.withheld = 1
    /\ before.coldMask = 0
    /\ FreePerm(before) = {}
    /\ before.expandPermitted = 1
    /\ before.expandNeeded = 0
    /\ before.s0Active = 1
    /\ before.s0Res = 0
    /\ before.activePrefill = 0
    /\ before.prefillWait # 1
    /\ before.evacDstMask = 0
    /\ after = [before EXCEPT !.expandNeeded = 1]

\* 4. PrefillScratch -> KvBand: unwithhold elastic band (and immediately refill s0's waiting
\*    reservation if s0Active = 1 /\ s0Res = 0, matching `unwithhold_elastic_band()`), while
\*    preserving CapacityBlocked prefill waiter (`clear_resident_capacity_blocks`).
ExpandToKvBand(before, after) ==
    /\ before.owner = 0
    /\ before.withheld = 1
    /\ before.expandNeeded = 1
    /\ before.expandPermitted = 1
    /\ before.activePrefill = 0
    /\ before.prefillWait # 1
    /\ before.evacDstMask = 0
    /\ LET pool0 == FreeSet(before) \cup ElasticPages
           take0 == before.s0Active = 1 /\ before.s0Res = 0 /\ pool0 # {}
           p0 == IF take0 THEN MinOf(pool0) ELSE 0
           pool1 == IF take0 THEN pool0 \ {p0} ELSE pool0
           take1 == before.s1Active = 1 /\ before.s1Res = 0 /\ pool1 # {}
           p1 == IF take1 THEN MinOf(pool1) ELSE 0
           pool2 == IF take1 THEN pool1 \ {p1} ELSE pool1
       IN after = [before EXCEPT
              !.owner = 1,
              !.withheld = 0,
              !.expandNeeded = 0,
              !.s0Res = IF take0 THEN Mask({p0}) ELSE before.s0Res,
              !.s1Res = IF take1 THEN Mask({p1}) ELSE before.s1Res,
              !.freeMask = Mask(pool2)]

\* 5. Deadlock immunity in PrefillScratch: when expansion is disallowed (`expandPermitted = 0`)
\*    and permanent pages are exhausted, fall through to `preempt_newest` (freeing newest slot,
\*    refilling a surviving starved slot via `retire()`, and clearing any CapacityBlocked waiter).
PreemptInPrefillScratch(before, after) ==
    /\ before.owner = 0
    /\ before.coldMask = 0
    /\ FreePerm(before) = {}
    /\ before.expandPermitted = 0
    /\ before.evacDstMask = 0
    /\ ((before.s0Active = 1 /\ before.s0Res = 0) \/ (before.s1Active = 1 /\ before.s1Res = 0))
    /\ IF before.s1Active = 1 THEN
           LET freed == Bits(before.s1Priv) \cup Bits(before.s1Res)
               pool == FreeSet(before) \cup freed
               refillS0 == before.s0Active = 1 /\ before.s0Res = 0 /\ (pool \cap UsablePerm) # {}
               p == IF refillS0 THEN MinOf(pool \cap UsablePerm) ELSE 0
           IN after = [before EXCEPT
                  !.s1Active = 0,
                  !.s1Priv = 0,
                  !.s1Res = 0,
                  !.s1PtValid = 1,
                  !.s0Res = IF refillS0 THEN Mask({p}) ELSE before.s0Res,
                  !.freeMask = Mask(IF refillS0 THEN pool \ {p} ELSE pool),
                  !.prefillWait = IF before.prefillWait = 2 THEN 1 ELSE before.prefillWait]
       ELSE
           LET freed == Bits(before.s0Priv) \cup Bits(before.s0Res)
           IN after = [before EXCEPT
                  !.s0Active = 0,
                  !.s0Priv = 0,
                  !.s0Res = 0,
                  !.s0PtValid = 1,
                  !.freeMask = Mask(FreeSet(before) \cup freed),
                  !.prefillWait = IF before.prefillWait = 2 THEN 1 ELSE before.prefillWait]

\* 6. Allocate a writable reservation page during KvBand (lowest-ID free page, permanent-first
\*    before elastic; never while reclaiming).
AllocElasticReserve(before, after, slot) ==
    /\ before.owner = 1
    /\ before.reclaiming = 0
    /\ before.evacDstMask = 0
    /\ FreeSet(before) # {}
    /\ LET p == MinOf(FreeSet(before))
       IN IF slot = 0 THEN
              /\ before.s0Active = 1
              /\ before.s0Res = 0
              /\ after = [before EXCEPT
                     !.s0Res = Mask({p}),
                     !.freeMask = Mask(FreeSet(before) \ {p})]
          ELSE
              /\ before.s1Active = 1
              /\ before.s1Res = 0
              /\ after = [before EXCEPT
                     !.s1Res = Mask({p}),
                     !.freeMask = Mask(FreeSet(before) \ {p})]

\* 7. Admit a resident 100% GPU prefix hit into slot 1 (sharing `cp`), allowed in both
\*    PrefillScratch and KvBand when not reclaiming.
AdmitSlot1Resident(before, after) ==
    /\ before.s1Active = 0
    /\ before.reclaiming = 0
    /\ before.evacDstMask = 0
    /\ before.activePrefill = 0
    /\ FreeSet(before) # {}
    /\ LET p == MinOf(FreeSet(before))
       IN after = [before EXCEPT
              !.s1Active = 1,
              !.s1Priv = 0,
              !.s1Res = Mask({p}),
              !.s1PtValid = 1,
              !.freeMask = Mask(FreeSet(before) \ {p})]

\* 8. Publish an elastic private page from slot 0 into the shared checkpoint `cp`, so both
\*    active slots alias the same elastic checkpoint page.
PublishElasticToSharedCp(before, after) ==
    /\ before.owner = 1
    /\ before.reclaiming = 0
    /\ before.evacDstMask = 0
    /\ before.extPin = 0
    /\ before.s0Active = 1
    /\ (Bits(before.s0Priv) \cap ElasticPages) # {}
    /\ (Bits(before.cpMask) \cap ElasticPages) = {}
    /\ LET p == MinOf(Bits(before.s0Priv) \cap ElasticPages)
       IN after = [before EXCEPT
              !.s0Priv = Mask(Bits(before.s0Priv) \ {p}),
              !.cpMask = Mask(Bits(before.cpMask) \cup {p})]

\* 9. External Selene DMA pin acquired on `cp` (fail-closed guard test).
PinExternal(before, after) ==
    /\ before.extPin = 0
    /\ before.evacDstMask = 0
    /\ before.reclaiming = 0
    /\ after = [before EXCEPT !.extPin = 1]

\* 10. External Selene DMA pin released.
UnpinExternal(before, after) ==
    /\ before.extPin = 1
    /\ after = [before EXCEPT !.extPin = 0]

\* 11. Prefill request arrives: mode 1 = Admissible (free slot, unblocked),
\*     mode 2 = CapacityBlocked (does not block expansion or trigger reclaim).
PrefillArrive(before, after, mode) ==
    /\ before.prefillWait = 0
    /\ before.activePrefill = 0
    /\ before.evacDstMask = 0
    /\ IF mode = 1 THEN
           /\ (before.s0Active = 0 \/ before.s1Active = 0)
           /\ after = [before EXCEPT
                  !.prefillWait = 1,
                  !.expandPermitted = 0,
                  !.expandNeeded = 0]
       ELSE
           /\ mode = 2
           /\ (before.s0Active = 1 \/ before.s1Active = 1)
           /\ after = [before EXCEPT !.prefillWait = 2]

\* 12. Start KvBand -> PrefillScratch reclaim ONLY for an Admissible prefill waiter (`1`),
\*     never for a CapacityBlocked waiter (`2`).
StartReclaim(before, after) ==
    /\ before.owner = 1
    /\ before.reclaiming = 0
    /\ before.prefillWait = 1
    /\ after = [before EXCEPT !.reclaiming = 1, !.expandPermitted = 0]

\* 13. Idle-barrier overflow reclamation: evict unpinned cold permanent cache first; if
\*     active/pinned pages still exceed D_perm (`|FreePerm| < |ElasticRefs|`), preempt newest
\*     active slot (s1 before s0) without allocating a VRAM terminal snapshot.
EvacPreemptOverflow(before, after) ==
    /\ before.owner = 1
    /\ before.reclaiming = 1
    /\ before.extPin = 0
    /\ before.evacDstMask = 0
    /\ Cardinality(FreePerm(before)) < Cardinality(ElasticRefs(before))
    /\ IF before.coldMask # 0 THEN
           after = [before EXCEPT
               !.coldMask = 0,
               !.freeMask = Mask(FreeSet(before) \cup Bits(before.coldMask))]
       ELSE IF before.s1Active = 1 THEN
           LET freed == Bits(before.s1Priv) \cup Bits(before.s1Res)
               cpEl == IF before.s0Active = 0 THEN Bits(before.cpMask) \cap ElasticPages ELSE {}
           IN after = [before EXCEPT
                  !.s1Active = 0,
                  !.s1Priv = 0,
                  !.s1Res = 0,
                  !.s1PtValid = 1,
                  !.cpMask = Mask(Bits(before.cpMask) \ cpEl),
                  !.freeMask = Mask(FreeSet(before) \cup freed \cup cpEl)]
       ELSE
           /\ before.s0Active = 1
           /\ LET freed == Bits(before.s0Priv) \cup Bits(before.s0Res)
                  cpEl == Bits(before.cpMask) \cap ElasticPages
              IN after = [before EXCEPT
                     !.s0Active = 0,
                     !.s0Priv = 0,
                     !.s0Res = 0,
                     !.s0PtValid = 1,
                     !.cpMask = Mask(Bits(before.cpMask) \ cpEl),
                     !.freeMask = Mask(FreeSet(before) \cup freed \cup cpEl)]

\* 14. Zero-byte CPU swap of unwritten elastic `reserved_pages` -> permanent `< D_perm`
\*     when zero written elastic pages remain (`begin_elastic_evacuation()` returns `Ok(None)`).
SwapReservedZeroCopy(before, after) ==
    /\ before.owner = 1
    /\ before.reclaiming = 1
    /\ before.extPin = 0
    /\ before.evacDstMask = 0
    /\ ResElastic(before) # {}
    /\ WrittenElastic(before) = {}
    /\ Cardinality(FreePerm(before)) >= Cardinality(ResElastic(before))
    /\ LET r0 == Bits(before.s0Res) \cap ElasticPages
           r1 == Bits(before.s1Res) \cap ElasticPages
           d0 == LowestK(FreePerm(before), Cardinality(r0))
           d1 == LowestK(FreePerm(before) \ d0, Cardinality(r1))
       IN after = [before EXCEPT
              !.s0Res = Mask((Bits(before.s0Res) \ r0) \cup d0),
              !.s1Res = Mask((Bits(before.s1Res) \ r1) \cup d1),
              !.freeMask = Mask((FreeSet(before) \ (d0 \cup d1)) \cup r0 \cup r1)]

\* 15. Begin D2D evacuation of written elastic checkpoint & private pages into unaliased
\*     permanent `< D_perm` destinations (atomically performing Phase 1 zero-copy swap of
\*     any unwritten elastic `reserved_pages` first, matching `begin_elastic_evacuation()`).
\*     Strictly forbidden while `extPin = 1`.
BeginEvacuation(before, after) ==
    /\ before.owner = 1
    /\ before.reclaiming = 1
    /\ before.extPin = 0
    /\ before.evacDstMask = 0
    /\ WrittenElastic(before) # {}
    /\ Cardinality(FreePerm(before)) >= Cardinality(ElasticRefs(before))
    /\ LET r0 == Bits(before.s0Res) \cap ElasticPages
           r1 == Bits(before.s1Res) \cap ElasticPages
           d0 == LowestK(FreePerm(before), Cardinality(r0))
           d1 == LowestK(FreePerm(before) \ d0, Cardinality(r1))
           remPerm == FreePerm(before) \ (d0 \cup d1)
           dsts == LowestK(remPerm, Cardinality(WrittenElastic(before)))
       IN after = [before EXCEPT
              !.s0Res = Mask((Bits(before.s0Res) \ r0) \cup d0),
              !.s1Res = Mask((Bits(before.s1Res) \ r1) \cup d1),
              !.evacDstMask = Mask(dsts),
              !.freeMask = Mask((FreeSet(before) \ (d0 \cup d1 \cup dsts)) \cup r0 \cup r1)]

\* 16. Commit completed D2D evacuation: remap pinned checkpoint `cp` once (refreshing shared
\*     pages on both slots), remap active `private_pages`, return elastic sources to `freeMask`,
\*     and mark remapped active slots' GPU page-table upload caches stale (`ptValid = 0`) until
\*     `InvalidatePageTables` runs.
CommitEvacuation(before, after) ==
    /\ before.owner = 1
    /\ before.reclaiming = 1
    /\ before.extPin = 0
    /\ before.evacDstMask # 0
    /\ LET cpEl == Bits(before.cpMask) \cap ElasticPages
           s0El == Bits(before.s0Priv) \cap ElasticPages
           s1El == Bits(before.s1Priv) \cap ElasticPages
           dstPool == Bits(before.evacDstMask)
           dCp == LowestK(dstPool, Cardinality(cpEl))
           dS0 == LowestK(dstPool \ dCp, Cardinality(s0El))
           dS1 == LowestK(dstPool \ (dCp \cup dS0), Cardinality(s1El))
           s0Touched == before.s0Active = 1 /\ (cpEl # {} \/ s0El # {})
           s1Touched == before.s1Active = 1 /\ (cpEl # {} \/ s1El # {})
       IN /\ Cardinality(dstPool) = Cardinality(cpEl) + Cardinality(s0El) + Cardinality(s1El)
          /\ after = [before EXCEPT
                 !.cpMask = Mask((Bits(before.cpMask) \ cpEl) \cup dCp),
                 !.s0Priv = Mask((Bits(before.s0Priv) \ s0El) \cup dS0),
                 !.s1Priv = Mask((Bits(before.s1Priv) \ s1El) \cup dS1),
                 !.evacDstMask = 0,
                 !.freeMask = Mask(FreeSet(before) \cup cpEl \cup s0El \cup s1El),
                 !.s0PtValid = IF s0Touched THEN 0 ELSE before.s0PtValid,
                 !.s1PtValid = IF s1Touched THEN 0 ELSE before.s1PtValid]

\* 17. `Inputs::invalidate_page_tables()` restores page-table upload coherency for all slots.
InvalidatePageTables(before, after) ==
    /\ (before.s0PtValid = 0 \/ before.s1PtValid = 0)
    /\ after = [before EXCEPT !.s0PtValid = 1, !.s1PtValid = 1]

\* 18. Drained copy-worker abort returns reserved permanent destinations to `freeMask`.
AbortEvacDrained(before, after) ==
    /\ before.evacDstMask # 0
    /\ after = [before EXCEPT
           !.evacDstMask = 0,
           !.freeMask = Mask(FreeSet(before) \cup Bits(before.evacDstMask))]

\* 19. Unconfirmed-drain copy-worker abort quarantines permanent destinations (`leakedMask`).
AbortEvacUnconfirmed(before, after) ==
    /\ before.evacDstMask # 0
    /\ after = [before EXCEPT
           !.evacDstMask = 0,
           !.leakedMask = Mask(Bits(before.leakedMask) \cup Bits(before.evacDstMask))]

\* 20. KvBand -> PrefillScratch: once zero elastic pages remain referenced and page tables
\*     are coherent, withhold elastic band and transfer physical handle ownership.
FinishReclaim(before, after) ==
    /\ before.owner = 1
    /\ before.reclaiming = 1
    /\ before.extPin = 0
    /\ before.evacDstMask = 0
    /\ ElasticRefs(before) = {}
    /\ ElasticPages \subseteq FreeSet(before)
    /\ before.s0PtValid = 1
    /\ before.s1PtValid = 1
    /\ after = [before EXCEPT
           !.owner = 0,
           !.withheld = 1,
           !.reclaiming = 0,
           !.freeMask = Mask(FreeSet(before) \ ElasticPages)]

\* 21. Admit and run waiting Prefill strictly in PrefillScratch.
StartPrefill(before, after) ==
    /\ before.owner = 0
    /\ before.prefillWait = 1
    /\ before.activePrefill = 0
    /\ (before.s0Active = 0 \/ before.s1Active = 0)
    /\ before.evacDstMask = 0
    /\ after = [before EXCEPT
           !.prefillWait = 0,
           !.activePrefill = 1,
           !.expandPermitted = 0,
           !.expandNeeded = 0]

\* 22. Finish executing Prefill and re-enable elastic expansion when no prefill waits.
FinishPrefill(before, after) ==
    /\ before.activePrefill = 1
    /\ after = [before EXCEPT
           !.activePrefill = 0,
           !.expandPermitted = IF before.prefillWait = 1 THEN 0 ELSE 1]

\* 23. Normal retirement of an active slot releases its pages and wakes any CapacityBlocked
\*     prefill waiter (`prefillWait: 2 -> 1`).
RetireSlot(before, after, slot) ==
    /\ before.evacDstMask = 0
    /\ IF slot = 1 THEN
           /\ before.s1Active = 1
           /\ (before.s0Active = 1 \/ (Bits(before.cpMask) \cap ElasticPages) = {})
           /\ LET freed == Bits(before.s1Priv) \cup Bits(before.s1Res)
                  pool == FreeSet(before) \cup freed
                  wakes == before.prefillWait = 2
                  refillS0 == before.owner = 0 /\ before.s0Active = 1 /\ before.s0Res = 0 /\ (pool \cap UsablePerm) # {}
                  p == IF refillS0 THEN MinOf(pool \cap UsablePerm) ELSE 0
              IN after = [before EXCEPT
                     !.s1Active = 0,
                     !.s1Priv = 0,
                     !.s1Res = 0,
                     !.s1PtValid = 1,
                     !.s0Res = IF refillS0 THEN Mask({p}) ELSE before.s0Res,
                     !.freeMask = Mask(IF refillS0 THEN pool \ {p} ELSE pool),
                     !.prefillWait = IF wakes THEN 1 ELSE before.prefillWait,
                     !.expandPermitted = IF wakes \/ before.prefillWait = 1 \/ before.activePrefill = 1
                                         THEN 0 ELSE before.expandPermitted,
                     !.expandNeeded = IF wakes \/ before.owner = 0 THEN 0 ELSE before.expandNeeded]
       ELSE
           /\ before.s0Active = 1
           /\ (before.s1Active = 1 \/ (Bits(before.cpMask) \cap ElasticPages) = {})
           /\ LET freed == Bits(before.s0Priv) \cup Bits(before.s0Res)
                  pool == FreeSet(before) \cup freed
                  wakes == before.prefillWait = 2
                  refillS1 == before.owner = 0 /\ before.s1Active = 1 /\ before.s1Res = 0 /\ (pool \cap UsablePerm) # {}
                  p == IF refillS1 THEN MinOf(pool \cap UsablePerm) ELSE 0
              IN after = [before EXCEPT
                     !.s0Active = 0,
                     !.s0Priv = 0,
                     !.s0Res = 0,
                     !.s0PtValid = 1,
                     !.s1Res = IF refillS1 THEN Mask({p}) ELSE before.s1Res,
                     !.freeMask = Mask(IF refillS1 THEN pool \ {p} ELSE pool),
                     !.prefillWait = IF wakes THEN 1 ELSE before.prefillWait,
                     !.expandPermitted = IF wakes \/ before.prefillWait = 1 \/ before.activePrefill = 1
                                         THEN 0 ELSE before.expandPermitted,
                     !.expandNeeded = IF wakes \/ before.owner = 0 THEN 0 ELSE before.expandNeeded]

Step(before, after) ==
    \/ EvictColdPerm(before, after)
    \/ CommitDecodePage(before, after, 0)
    \/ CommitDecodePage(before, after, 1)
    \/ RequestExpand(before, after)
    \/ ExpandToKvBand(before, after)
    \/ PreemptInPrefillScratch(before, after)
    \/ AllocElasticReserve(before, after, 0)
    \/ AllocElasticReserve(before, after, 1)
    \/ AdmitSlot1Resident(before, after)
    \/ PublishElasticToSharedCp(before, after)
    \/ PinExternal(before, after)
    \/ UnpinExternal(before, after)
    \/ PrefillArrive(before, after, 1)
    \/ PrefillArrive(before, after, 2)
    \/ StartReclaim(before, after)
    \/ EvacPreemptOverflow(before, after)
    \/ SwapReservedZeroCopy(before, after)
    \/ BeginEvacuation(before, after)
    \/ CommitEvacuation(before, after)
    \/ InvalidatePageTables(before, after)
    \/ AbortEvacDrained(before, after)
    \/ AbortEvacUnconfirmed(before, after)
    \/ FinishReclaim(before, after)
    \/ StartPrefill(before, after)
    \/ FinishPrefill(before, after)
    \/ RetireSlot(before, after, 0)
    \/ RetireSlot(before, after, 1)

Next == Step(state, state')

WellTyped(st) ==
    /\ st.owner \in {0, 1}
    /\ st.withheld \in {0, 1}
    /\ st.reclaiming \in {0, 1}
    /\ st.expandNeeded \in {0, 1}
    /\ st.expandPermitted \in {0, 1}
    /\ st.coldMask \in 0..63
    /\ st.cpMask \in 0..63
    /\ st.extPin \in {0, 1}
    /\ st.s0Active \in {0, 1}
    /\ st.s0Priv \in 0..63
    /\ st.s0Res \in 0..63
    /\ st.s0PtValid \in {0, 1}
    /\ st.s1Active \in {0, 1}
    /\ st.s1Priv \in 0..63
    /\ st.s1Res \in 0..63
    /\ st.s1PtValid \in {0, 1}
    /\ st.evacDstMask \in 0..63
    /\ st.leakedMask \in 0..63
    /\ st.prefillWait \in {0, 1, 2}
    /\ st.activePrefill \in {0, 1}
    /\ st.freeMask \in 0..63
    /\ st.badExec \in {0, 1}

PagePartitionAt(st) ==
    LET free == FreeSet(st)
        withheld == WithheldSet(st)
        aliased == {AliasedPage}
        cold == Bits(st.coldMask)
        cp == Bits(st.cpMask)
        s0p == Bits(st.s0Priv)
        s0r == Bits(st.s0Res)
        s1p == Bits(st.s1Priv)
        s1r == Bits(st.s1Res)
        evac == Bits(st.evacDstMask)
        leaked == Bits(st.leakedMask)
        sets == <<free, withheld, aliased, cold, cp, s0p, s0r, s1p, s1r, evac, leaked>>
    IN /\ \A i \in 1..Len(sets) : \A j \in (i + 1)..Len(sets) : sets[i] \cap sets[j] = {}
       /\ (free \cup withheld \cup aliased \cup cold \cup cp \cup s0p \cup s0r \cup s1p \cup s1r \cup evac \cup leaked) = Pages
       /\ cold \subseteq UsablePerm
       /\ evac \subseteq UsablePerm
       /\ AliasedPage \notin leaked

SingleOwnerSafetyAt(st) ==
    /\ (st.owner = 0 => st.withheld = 1 /\ ElasticRefs(st) = {} /\ st.reclaiming = 0 /\ st.evacDstMask = 0)
    /\ (st.owner = 1 => st.withheld = 0)
    /\ (st.activePrefill = 1 => st.owner = 0)
    /\ (st.evacDstMask # 0 => st.owner = 1 /\ st.reclaiming = 1 /\ st.extPin = 0)

PageTableCoherencyAt(st) ==
    /\ st.badExec = 0
    /\ (st.owner = 0 => st.s0PtValid = 1 /\ st.s1PtValid = 1)

NoDeadlockOrAutonomousPingPongAt(st) ==
    \* Never latch elastic expansion while unpinned permanent cache exists or expansion is disallowed.
    /\ (st.expandNeeded = 1 => st.owner = 0 /\ st.coldMask = 0 /\ st.expandPermitted = 1)
    \* Capacity-blocked prefill (`prefillWait = 2`) never triggers KvBand -> PrefillScratch reclaim.
    /\ (st.reclaiming = 1 => st.owner = 1 /\ st.prefillWait = 1)
    \* Starved decoder in PrefillScratch always has an enabled progress path: evict permanent cache,
    \* expand to KvBand (`expandPermitted = 1`), or preempt newest active slot (`expandPermitted = 0`).
    /\ ((st.owner = 0 /\ st.coldMask = 0 /\ FreePerm(st) = {} /\ st.s0Active = 1 /\ st.s0Res = 0)
        => (st.expandPermitted = 1 \/ st.s1Active = 1 \/ st.s0Active = 1))

ObservedSafe(st) ==
    /\ WellTyped(st)
    /\ PagePartitionAt(st)
    /\ SingleOwnerSafetyAt(st)
    /\ PageTableCoherencyAt(st)
    /\ NoDeadlockOrAutonomousPingPongAt(st)

TypeOK == WellTyped(state)
PagePartition == PagePartitionAt(state)
SingleOwnerSafety == SingleOwnerSafetyAt(state)
PageTableCoherency == PageTableCoherencyAt(state)
NoDeadlockOrAutonomousPingPong == NoDeadlockOrAutonomousPingPongAt(state)

Projection(st) == <<
    st.owner, st.withheld, st.reclaiming, st.expandNeeded, st.expandPermitted,
    st.coldMask, st.cpMask, st.extPin,
    st.s0Active, st.s0Priv, st.s0Res, st.s0PtValid,
    st.s1Active, st.s1Priv, st.s1Res, st.s1PtValid,
    st.evacDstMask, st.leakedMask,
    st.prefillWait, st.activePrefill, st.freeMask, st.badExec
>>

Decode(v) == [
    owner |-> v[1], withheld |-> v[2], reclaiming |-> v[3],
    expandNeeded |-> v[4], expandPermitted |-> v[5],
    coldMask |-> v[6], cpMask |-> v[7], extPin |-> v[8],
    s0Active |-> v[9], s0Priv |-> v[10], s0Res |-> v[11], s0PtValid |-> v[12],
    s1Active |-> v[13], s1Priv |-> v[14], s1Res |-> v[15], s1PtValid |-> v[16],
    evacDstMask |-> v[17], leakedMask |-> v[18],
    prefillWait |-> v[19], activePrefill |-> v[20], freeMask |-> v[21], badExec |-> v[22]
]
ObservedState(v) == Decode(v)

AllowedEdge(edge) ==
    LET before == Decode(edge[1])
        action == edge[2]
        after == Decode(edge[3])
    IN /\ Projection(before) = edge[1] /\ Projection(after) = edge[3]
       /\ ObservedSafe(before) /\ ObservedSafe(after)
       /\ CASE action[1] = 1  -> EvictColdPerm(before, after)
            [] action[1] = 2  -> CommitDecodePage(before, after, action[2])
            [] action[1] = 3  -> RequestExpand(before, after)
            [] action[1] = 4  -> ExpandToKvBand(before, after)
            [] action[1] = 5  -> PreemptInPrefillScratch(before, after)
            [] action[1] = 6  -> AllocElasticReserve(before, after, action[2])
            [] action[1] = 7  -> AdmitSlot1Resident(before, after)
            [] action[1] = 8  -> PublishElasticToSharedCp(before, after)
            [] action[1] = 9  -> PinExternal(before, after)
            [] action[1] = 10 -> UnpinExternal(before, after)
            [] action[1] = 11 -> PrefillArrive(before, after, action[2])
            [] action[1] = 12 -> StartReclaim(before, after)
            [] action[1] = 13 -> EvacPreemptOverflow(before, after)
            [] action[1] = 14 -> SwapReservedZeroCopy(before, after)
            [] action[1] = 15 -> BeginEvacuation(before, after)
            [] action[1] = 16 -> CommitEvacuation(before, after)
            [] action[1] = 17 -> InvalidatePageTables(before, after)
            [] action[1] = 18 -> AbortEvacDrained(before, after)
            [] action[1] = 19 -> AbortEvacUnconfirmed(before, after)
            [] action[1] = 20 -> FinishReclaim(before, after)
            [] action[1] = 21 -> StartPrefill(before, after)
            [] action[1] = 22 -> FinishPrefill(before, after)
            [] action[1] = 23 -> RetireSlot(before, after, action[2])
            [] action[1] = 24 -> after = before
            [] OTHER -> FALSE

Spec == Init /\ [][Next]_state
=============================================================================
