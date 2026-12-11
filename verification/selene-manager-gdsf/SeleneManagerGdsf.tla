------------------------- MODULE SeleneManagerGdsf -------------------------
(*
 * Bounded finite-state model of multi-namespace GDSF clock eviction in
 * `selene-manager/src/store.rs`.
 *
 * Models two independent namespaces sharing:
 *   - L1 buddy-allocated RAM arena (4 contiguous units, size 1 extents)
 *     governed by `arenaClock`
 *   - L2 durable NVMe pool governed by `diskClock`
 * with prefix chains (root 1 -> mid 2 -> leaf 3), single-child endpoint row
 * compaction, `!row` cascade eviction, streamed durable admission,
 * duplicate-Put vs genuine-Get reuse semantics (tip-only L2 disk `reused` +
 * L1 RAM `arenaReused` and `arenaBase` refresh on RAM-served ancestors),
 * per-record base-stamping isolation, and minimax-optimal buddy coalescing
 * demotion.
 *)
EXTENDS Naturals, FiniteSets

CONSTANTS MAX_STEPS

NS == {1, 2}
KEYS == {1, 2, 3}
UNITS == {0, 1, 2, 3}
NO_RAM == 4
NO_NODE == <<0, 0>>

Parent(k) == IF k = 1 THEN 0 ELSE k - 1
Tokens(k) == k * 2
ReloadCost(k) == IF k = 1 THEN 1 ELSE 2
RowCost == 1
PageCost == 1

Max2(a, b) == IF a >= b THEN a ELSE b
CeilDiv(num, den) == (num + den - 1) \div den

(* Integer scaled GDSF density (scale 4 matching u128 ceiling division). *)
Density(cost, reclaim, isReused) ==
    IF cost = 0 \/ reclaim = 0 THEN 0
    ELSE LET mult == IF isReused THEN 4 ELSE 1
         IN CeilDiv(cost * mult * 4, reclaim)

VARIABLES
    step,
    present,        \* [ns \in NS, k \in KEYS] -> BOOLEAN
    hasRow,         \* [ns \in NS, k \in KEYS] -> BOOLEAN
    durable,        \* [ns \in NS, k \in KEYS] -> BOOLEAN
    ramOff,         \* [ns \in NS, k \in KEYS] -> NO_RAM or 0..3
    ramSize,        \* [ns \in NS, k \in KEYS] -> 0 or 1
    reused,         \* [ns \in NS, k \in KEYS] -> BOOLEAN (tip-only L2 reuse)
    arenaReused,    \* [ns \in NS, k \in KEYS] -> BOOLEAN (L1 RAM tip or RAM-served ancestor reuse)
    restoredEver,   \* ghost: TRUE iff RestoreHit ever targeted (ns, k) as tip
    ramServedEver,  \* ghost: TRUE iff RestoreHit ever served (ns, k) from L1 RAM
    arenaBase,      \* [ns \in NS, k \in KEYS] -> Nat
    diskBase,       \* [ns \in NS, k \in KEYS] -> Nat
    arenaClock,     \* Nat
    diskClock,      \* Nat
    lastAction,     \* string tag for action-level safety invariants
    lastNode,       \* <<ns, k>> or NO_NODE
    prevArenaClock,
    prevDiskClock,
    prevArenaBase,
    prevDiskBase,
    prevReused,
    prevArenaReused,
    prevRamSize,
    prevDurable

vars == <<step, present, hasRow, durable, ramOff, ramSize, reused, arenaReused,
          restoredEver, ramServedEver, arenaBase, diskBase, arenaClock, diskClock,
          lastAction, lastNode, prevArenaClock, prevDiskClock, prevArenaBase,
          prevDiskBase, prevReused, prevArenaReused, prevRamSize, prevDurable>>

NodeUnits(off, sz) ==
    IF sz = 0 THEN {}
    ELSE {off}

UsedUnits ==
    UNION { NodeUnits(ramOff[<<ns, k>>], ramSize[<<ns, k>>]) : ns \in NS, k \in KEYS }

Children(ns, k) ==
    { c \in KEYS : present[<<ns, c>>] /\ Parent(c) = k }

DiskBytesNode(ns, k) ==
    IF ~present[<<ns, k>>] THEN 0
    ELSE PageCost + (IF hasRow[<<ns, k>>] THEN RowCost ELSE 0)

(* Exact cascade set when removing leaf k in namespace ns (matches Tree::remove). *)
CascadeKeys(ns, k) ==
    IF k = 3 /\ present[<<ns, 2>>] /\ ~hasRow[<<ns, 2>>] /\ Cardinality(Children(ns, 2)) = 1 THEN
        IF present[<<ns, 1>>] /\ ~hasRow[<<ns, 1>>] /\ Cardinality(Children(ns, 1)) = 1
        THEN {1, 2, 3}
        ELSE {2, 3}
    ELSE IF k = 2 /\ present[<<ns, 1>>] /\ ~hasRow[<<ns, 1>>] /\ Cardinality(Children(ns, 1)) = 1 THEN
        {1, 2}
    ELSE {k}

FallbackTokens(ns, k) ==
    LET casc == CascadeKeys(ns, k)
        survAnc == { a \in KEYS : a < k /\ a \notin casc /\ present[<<ns, a>>] /\ hasRow[<<ns, a>>] }
    IN IF survAnc = {} THEN 0
       ELSE LET deepest == CHOOSE a \in survAnc : \A b \in survAnc : a >= b
            IN Tokens(deepest)

CascadeDiskBytes(ns, k) ==
    LET casc == CascadeKeys(ns, k)
    IN (IF 1 \in casc THEN DiskBytesNode(ns, 1) ELSE 0)
     + (IF 2 \in casc THEN DiskBytesNode(ns, 2) ELSE 0)
     + (IF 3 \in casc THEN DiskBytesNode(ns, 3) ELSE 0)

ArenaPriority(ns, k) ==
    IF ~hasRow[<<ns, k>>] /\ Children(ns, k) = {} THEN 0
    ELSE arenaBase[<<ns, k>>] + Density(ReloadCost(k), ramSize[<<ns, k>>], arenaReused[<<ns, k>>] \/ reused[<<ns, k>>])

DiskPriority(ns, k) ==
    IF ~hasRow[<<ns, k>>] THEN 0
    ELSE LET lost == Tokens(k) - FallbackTokens(ns, k)
             reclaim == CascadeDiskBytes(ns, k)
         IN diskBase[<<ns, k>>] + Density(lost, reclaim, reused[<<ns, k>>])

CleanRamVictims ==
    { <<ns, k>> \in NS \X KEYS : present[<<ns, k>>] /\ durable[<<ns, k>>] /\ ramSize[<<ns, k>>] > 0 }

Block2Units(b) == IF b = 0 THEN {0, 1} ELSE {2, 3}

VictimsInBlock2(b) ==
    { v \in CleanRamVictims : NodeUnits(ramOff[v], ramSize[v]) \subseteq Block2Units(b) }

Block2Feasible(b) ==
    LET bu == Block2Units(b)
        cleanUnits == UNION { NodeUnits(ramOff[v], ramSize[v]) : v \in VictimsInBlock2(b) }
    IN (UsedUnits \cap bu) \subseteq cleanUnits

Block2MaxPriority(b) ==
    LET vs == VictimsInBlock2(b)
    IN IF vs = {} THEN 0
       ELSE LET hi == CHOOSE v \in vs : \A w \in vs : ArenaPriority(v[1], v[2]) >= ArenaPriority(w[1], w[2])
            IN ArenaPriority(hi[1], hi[2])

EligibleCompactions ==
    { <<ns, k>> \in NS \X KEYS :
        /\ present[<<ns, k>>]
        /\ durable[<<ns, k>>]
        /\ hasRow[<<ns, k>>]
        /\ Parent(k) # 0
        /\ Cardinality(Children(ns, k)) = 1
        /\ \E c \in Children(ns, k) : durable[<<ns, c>>] /\ hasRow[<<ns, c>>] }

EligibleDiskLeaves ==
    { <<ns, k>> \in NS \X KEYS :
        /\ present[<<ns, k>>]
        /\ durable[<<ns, k>>]
        /\ Children(ns, k) = {} }

Init ==
    /\ step = 0
    /\ present = [p \in NS \X KEYS |-> FALSE]
    /\ hasRow = [p \in NS \X KEYS |-> FALSE]
    /\ durable = [p \in NS \X KEYS |-> FALSE]
    /\ ramOff = [p \in NS \X KEYS |-> NO_RAM]
    /\ ramSize = [p \in NS \X KEYS |-> 0]
    /\ reused = [p \in NS \X KEYS |-> FALSE]
    /\ arenaReused = [p \in NS \X KEYS |-> FALSE]
    /\ restoredEver = [p \in NS \X KEYS |-> FALSE]
    /\ ramServedEver = [p \in NS \X KEYS |-> FALSE]
    /\ arenaBase = [p \in NS \X KEYS |-> 0]
    /\ diskBase = [p \in NS \X KEYS |-> 0]
    /\ arenaClock = 0
    /\ diskClock = 0
    /\ lastAction = "Init"
    /\ lastNode = NO_NODE
    /\ prevArenaClock = 0
    /\ prevDiskClock = 0
    /\ prevArenaBase = [p \in NS \X KEYS |-> 0]
    /\ prevDiskBase = [p \in NS \X KEYS |-> 0]
    /\ prevReused = [p \in NS \X KEYS |-> FALSE]
    /\ prevArenaReused = [p \in NS \X KEYS |-> FALSE]
    /\ prevRamSize = [p \in NS \X KEYS |-> 0]
    /\ prevDurable = [p \in NS \X KEYS |-> FALSE]

SavePrev ==
    /\ prevArenaClock' = arenaClock
    /\ prevDiskClock' = diskClock
    /\ prevArenaBase' = arenaBase
    /\ prevDiskBase' = diskBase
    /\ prevReused' = reused
    /\ prevArenaReused' = arenaReused
    /\ prevRamSize' = ramSize
    /\ prevDurable' = durable

(* Admit a new node into RAM (size 1 buddy unit) when its parent is present. *)
AdmitRam(ns, k, off) ==
    /\ step < MAX_STEPS
    /\ ~present[<<ns, k>>]
    /\ (IF Parent(k) = 0 THEN TRUE ELSE present[<<ns, Parent(k)>>])
    /\ off \in UNITS
    /\ off \notin UsedUnits
    /\ step' = step + 1
    /\ SavePrev
    /\ present' = [present EXCEPT ![<<ns, k>>] = TRUE]
    /\ hasRow' = [hasRow EXCEPT ![<<ns, k>>] = TRUE]
    /\ durable' = [durable EXCEPT ![<<ns, k>>] = FALSE]
    /\ ramOff' = [ramOff EXCEPT ![<<ns, k>>] = off]
    /\ ramSize' = [ramSize EXCEPT ![<<ns, k>>] = 1]
    /\ reused' = [reused EXCEPT ![<<ns, k>>] = FALSE]
    /\ arenaReused' = [arenaReused EXCEPT ![<<ns, k>>] = FALSE]
    /\ restoredEver' = [restoredEver EXCEPT ![<<ns, k>>] = FALSE]
    /\ ramServedEver' = [ramServedEver EXCEPT ![<<ns, k>>] = FALSE]
    /\ arenaBase' = [arenaBase EXCEPT ![<<ns, k>>] = arenaClock]
    /\ diskBase' = [diskBase EXCEPT ![<<ns, k>>] = diskClock]
    /\ UNCHANGED <<arenaClock, diskClock>>
    /\ lastAction' = "AdmitRam"
    /\ lastNode' = <<ns, k>>

(* Streamed-to-disk durable Put admission (models disk-direct Put when parent is durable). *)
AdmitDurable(ns, k) ==
    /\ step < MAX_STEPS
    /\ ~present[<<ns, k>>]
    /\ (IF Parent(k) = 0 THEN TRUE ELSE durable[<<ns, Parent(k)>>])
    /\ step' = step + 1
    /\ SavePrev
    /\ present' = [present EXCEPT ![<<ns, k>>] = TRUE]
    /\ hasRow' = [hasRow EXCEPT ![<<ns, k>>] = TRUE]
    /\ durable' = [durable EXCEPT ![<<ns, k>>] = TRUE]
    /\ ramOff' = [ramOff EXCEPT ![<<ns, k>>] = NO_RAM]
    /\ ramSize' = [ramSize EXCEPT ![<<ns, k>>] = 0]
    /\ reused' = [reused EXCEPT ![<<ns, k>>] = FALSE]
    /\ arenaReused' = [arenaReused EXCEPT ![<<ns, k>>] = FALSE]
    /\ restoredEver' = [restoredEver EXCEPT ![<<ns, k>>] = FALSE]
    /\ ramServedEver' = [ramServedEver EXCEPT ![<<ns, k>>] = FALSE]
    /\ arenaBase' = [arenaBase EXCEPT ![<<ns, k>>] = arenaClock]
    /\ diskBase' = [diskBase EXCEPT ![<<ns, k>>] = diskClock]
    /\ UNCHANGED <<arenaClock, diskClock>>
    /\ lastAction' = "AdmitDurable"
    /\ lastNode' = <<ns, k>>

(* Complete dirty writeback: flips durable TRUE and stamps diskBase = diskClock. *)
CompleteWriteback(ns, k) ==
    /\ step < MAX_STEPS
    /\ present[<<ns, k>>]
    /\ ~durable[<<ns, k>>]
    /\ (IF Parent(k) = 0 THEN TRUE ELSE durable[<<ns, Parent(k)>>])
    /\ step' = step + 1
    /\ SavePrev
    /\ durable' = [durable EXCEPT ![<<ns, k>>] = TRUE]
    /\ diskBase' = [diskBase EXCEPT ![<<ns, k>>] = diskClock]
    /\ UNCHANGED <<present, hasRow, ramOff, ramSize, reused, arenaReused, restoredEver, ramServedEver, arenaBase, arenaClock, diskClock>>
    /\ lastAction' = "CompleteWriteback"
    /\ lastNode' = <<ns, k>>

(* Coalesced duplicate Put: MUST NOT mark reused/arenaReused or refresh GDSF bases. *)
DuplicatePut(ns, k) ==
    /\ step < MAX_STEPS
    /\ present[<<ns, k>>]
    /\ step' = step + 1
    /\ SavePrev
    /\ UNCHANGED <<present, hasRow, durable, ramOff, ramSize, reused, arenaReused, restoredEver, ramServedEver, arenaBase, diskBase, arenaClock, diskClock>>
    /\ lastAction' = "DuplicatePut"
    /\ lastNode' = <<ns, k>>

(* Completed Get restore hit on usable endpoint k:
 *   - Marks L2 tip `reused = TRUE` and refreshes `diskBase` on tip k ONLY.
 *   - Refreshes L1 `arenaReused = TRUE` and `arenaBase = Max2(@, arenaClock)` on every
 *     RAM-resident node on the restored chain (tip k and RAM-served ancestors < k). *)
RestoreHit(ns, k) ==
    /\ step < MAX_STEPS
    /\ present[<<ns, k>>]
    /\ hasRow[<<ns, k>>]
    /\ step' = step + 1
    /\ SavePrev
    /\ reused' = [reused EXCEPT ![<<ns, k>>] = TRUE]
    /\ restoredEver' = [restoredEver EXCEPT ![<<ns, k>>] = TRUE]
    /\ arenaReused' = [p \in NS \X KEYS |->
            IF p[1] = ns /\ p[2] <= k /\ present[p] /\ ramSize[p] > 0
            THEN TRUE
            ELSE arenaReused[p]]
    /\ ramServedEver' = [p \in NS \X KEYS |->
            IF p[1] = ns /\ p[2] <= k /\ present[p] /\ ramSize[p] > 0
            THEN TRUE
            ELSE ramServedEver[p]]
    /\ arenaBase' = [p \in NS \X KEYS |->
            IF p[1] = ns /\ p[2] <= k /\ present[p] /\ ramSize[p] > 0
            THEN Max2(arenaBase[p], arenaClock)
            ELSE arenaBase[p]]
    /\ diskBase' = [diskBase EXCEPT ![<<ns, k>>] = IF durable[<<ns, k>>] THEN Max2(@, diskClock) ELSE @]
    /\ UNCHANGED <<present, hasRow, durable, ramOff, ramSize, arenaClock, diskClock>>
    /\ lastAction' = "RestoreHit"
    /\ lastNode' = <<ns, k>>

(* Rooted L1 buddy demotion for a size-2 block: picks minimax-optimal feasible block,
 * demotes only clean extents inside it, clears their arenaReused, and advances
 * arenaClock ONLY by max demoted priority. *)
DemoteCleanBuddy(b) ==
    /\ step < MAX_STEPS
    /\ b \in {0, 1}
    /\ Block2Feasible(b)
    /\ VictimsInBlock2(b) # {}
    /\ \A b2 \in {0, 1} : (Block2Feasible(b2) /\ VictimsInBlock2(b2) # {}) =>
            Block2MaxPriority(b) <= Block2MaxPriority(b2)
    /\ LET vs == VictimsInBlock2(b)
           hiPrio == Block2MaxPriority(b)
       IN /\ step' = step + 1
          /\ SavePrev
          /\ ramOff' = [p \in NS \X KEYS |-> IF p \in vs THEN NO_RAM ELSE ramOff[p]]
          /\ ramSize' = [p \in NS \X KEYS |-> IF p \in vs THEN 0 ELSE ramSize[p]]
          /\ arenaReused' = [p \in NS \X KEYS |-> IF p \in vs THEN FALSE ELSE arenaReused[p]]
          /\ arenaClock' = Max2(arenaClock, hiPrio)
          /\ UNCHANGED <<present, hasRow, durable, reused, restoredEver, ramServedEver, arenaBase, diskBase, diskClock>>
          /\ lastAction' = "DemoteCleanBuddy"
          /\ lastNode' = NO_NODE

(* Class 0: Single-child durable endpoint compaction (clock-neutral). *)
CompactEndpoint(ns, k) ==
    /\ step < MAX_STEPS
    /\ <<ns, k>> \in EligibleCompactions
    /\ step' = step + 1
    /\ SavePrev
    /\ hasRow' = [hasRow EXCEPT ![<<ns, k>>] = FALSE]
    /\ UNCHANGED <<present, durable, ramOff, ramSize, reused, arenaReused, restoredEver, ramServedEver, arenaBase, diskBase, arenaClock, diskClock>>
    /\ lastAction' = "CompactEndpoint"
    /\ lastNode' = <<ns, k>>

(* Class 1: Durable leaf eviction (only when no Class 0 compaction exists).
 * Removes leaf + !row cascade, advances diskClock ONLY by victim priority. *)
EvictDiskLeaf(ns, k) ==
    /\ step < MAX_STEPS
    /\ EligibleCompactions = {}
    /\ <<ns, k>> \in EligibleDiskLeaves
    /\ \A other \in EligibleDiskLeaves : DiskPriority(ns, k) <= DiskPriority(other[1], other[2])
    /\ LET casc == { <<ns, ck>> : ck \in CascadeKeys(ns, k) }
           prio == DiskPriority(ns, k)
       IN /\ step' = step + 1
          /\ SavePrev
          /\ present' = [p \in NS \X KEYS |-> IF p \in casc THEN FALSE ELSE present[p]]
          /\ hasRow' = [p \in NS \X KEYS |-> IF p \in casc THEN FALSE ELSE hasRow[p]]
          /\ durable' = [p \in NS \X KEYS |-> IF p \in casc THEN FALSE ELSE durable[p]]
          /\ ramOff' = [p \in NS \X KEYS |-> IF p \in casc THEN NO_RAM ELSE ramOff[p]]
          /\ ramSize' = [p \in NS \X KEYS |-> IF p \in casc THEN 0 ELSE ramSize[p]]
          /\ reused' = [p \in NS \X KEYS |-> IF p \in casc THEN FALSE ELSE reused[p]]
          /\ arenaReused' = [p \in NS \X KEYS |-> IF p \in casc THEN FALSE ELSE arenaReused[p]]
          /\ restoredEver' = [p \in NS \X KEYS |-> IF p \in casc THEN FALSE ELSE restoredEver[p]]
          /\ ramServedEver' = [p \in NS \X KEYS |-> IF p \in casc THEN FALSE ELSE ramServedEver[p]]
          /\ diskClock' = Max2(diskClock, prio)
          /\ UNCHANGED <<arenaBase, diskBase, arenaClock>>
          /\ lastAction' = IF Cardinality(casc) > 1 THEN "EvictDiskCascade" ELSE "EvictDiskLeaf"
          /\ lastNode' = <<ns, k>>

Next ==
    \/ \E ns \in NS, k \in KEYS, off \in UNITS : AdmitRam(ns, k, off)
    \/ \E ns \in NS, k \in KEYS : AdmitDurable(ns, k)
    \/ \E ns \in NS, k \in KEYS : CompleteWriteback(ns, k)
    \/ \E ns \in NS, k \in KEYS : DuplicatePut(ns, k)
    \/ \E ns \in NS, k \in KEYS : RestoreHit(ns, k)
    \/ \E b \in {0, 1} : DemoteCleanBuddy(b)
    \/ \E ns \in NS, k \in KEYS : CompactEndpoint(ns, k)
    \/ \E ns \in NS, k \in KEYS : EvictDiskLeaf(ns, k)

(* ======================== SAFETY INVARIANTS ======================== *)

TypeOK ==
    /\ step \in 0..MAX_STEPS
    /\ arenaClock \in Nat
    /\ diskClock \in Nat

BuddyDisjoint ==
    \A p, q \in NS \X KEYS :
        (p # q /\ ramSize[p] > 0 /\ ramSize[q] > 0) =>
            (NodeUnits(ramOff[p], ramSize[p]) \cap NodeUnits(ramOff[q], ramSize[q]) = {})

PrefixClosure ==
    \A ns \in NS, k \in KEYS :
        IF present[<<ns, k>>] /\ Parent(k) # 0 THEN present[<<ns, Parent(k)>>] ELSE TRUE

DurabilityClosure ==
    \A ns \in NS, k \in KEYS :
        IF durable[<<ns, k>>] /\ Parent(k) # 0 THEN durable[<<ns, Parent(k)>>] ELSE TRUE

ReuseAuthenticity ==
    /\ \A p \in NS \X KEYS : reused[p] => (present[p] /\ restoredEver[p])
    /\ \A p \in NS \X KEYS : arenaReused[p] => (present[p] /\ ramSize[p] > 0 /\ ramServedEver[p])

ClockMonotonicity ==
    /\ arenaClock >= prevArenaClock
    /\ diskClock >= prevDiskClock

ClockIsolation ==
    /\ (lastAction = "DemoteCleanBuddy" => diskClock = prevDiskClock)
    /\ (lastAction \in {"EvictDiskLeaf", "EvictDiskCascade"} => arenaClock = prevArenaClock)
    /\ (lastAction \in {"CompactEndpoint", "AdmitRam", "AdmitDurable", "CompleteWriteback", "DuplicatePut", "RestoreHit"} =>
            (arenaClock = prevArenaClock /\ diskClock = prevDiskClock))

(* Verifies exact per-record tier-base stamping and catches cross-tier contamination. *)
BaseStampingExact ==
    /\ (lastAction \in {"AdmitRam", "AdmitDurable"} =>
            /\ arenaBase[lastNode] = prevArenaClock
            /\ diskBase[lastNode] = prevDiskClock
            /\ ~reused[lastNode]
            /\ ~arenaReused[lastNode])
    /\ (lastAction = "CompleteWriteback" =>
            /\ diskBase[lastNode] = prevDiskClock
            /\ arenaBase = prevArenaBase
            /\ reused = prevReused
            /\ arenaReused = prevArenaReused)
    /\ (lastAction = "DuplicatePut" =>
            /\ arenaBase = prevArenaBase
            /\ diskBase = prevDiskBase
            /\ reused = prevReused
            /\ arenaReused = prevArenaReused)
    /\ (lastAction = "RestoreHit" =>
            /\ diskBase[lastNode] = (IF prevDurable[lastNode] THEN Max2(prevDiskBase[lastNode], prevDiskClock) ELSE prevDiskBase[lastNode])
            /\ \A p \in NS \X KEYS :
                    /\ (p # lastNode => (diskBase[p] = prevDiskBase[p] /\ reused[p] = prevReused[p]))
                    /\ (IF p[1] = lastNode[1] /\ p[2] <= lastNode[2] /\ present[p] /\ prevRamSize[p] > 0
                        THEN (arenaBase[p] = Max2(prevArenaBase[p], prevArenaClock) /\ arenaReused[p])
                        ELSE (arenaBase[p] = prevArenaBase[p] /\ arenaReused[p] = prevArenaReused[p])))

(* Negated reachability predicate used by SeleneManagerGdsfReachability.cfg to prove
 * that EvictDiskCascade is reachable within MAX_STEPS = 6 (expected TLC exit code 12). *)
NoDiskCascade == lastAction # "EvictDiskCascade"

=============================================================================
