------------------- MODULE SeleneManagerGdsfSharedClockBug -------------------
(*
 * Illustrative 4-step trace model demonstrating why L1 RAM buddy demotion and
 * L2 NVMe eviction MUST use independent inflation clocks.
 *
 * Scenario with a buggy single shared clock `sharedClock`:
 *   1. Admit durable hot A (cost 2, size 1) and demonstrate Get reuse (prio = 0 + 2*4 = 8).
 *   2. Admit clean RAM-only churn and demote it repeatedly under Arena pressure,
 *      inflating `sharedClock` to 10 (even though NVMe had ZERO evictions!).
 *   3. Admit new one-shot durable cold C (cost 2, size 1) stamped with
 *      `sharedClock = 10` -> prio(C) = 10 + 2*1 = 12 > prio(A) = 8!
 *   4. Under NVMe pressure, previously hot reused A is evicted BEFORE cold one-shot C!
 *)
EXTENDS Naturals

VARIABLES
    stage,
    sharedClock,
    hotBase,
    hotReused,
    coldBase,
    evictedHotBeforeCold

Init ==
    /\ stage = "Init"
    /\ sharedClock = 0
    /\ hotBase = 0
    /\ hotReused = FALSE
    /\ coldBase = 0
    /\ evictedHotBeforeCold = FALSE

AdmitAndReuseHotA ==
    /\ stage = "Init"
    /\ stage' = "HotAdmitted"
    /\ hotBase' = sharedClock
    /\ hotReused' = TRUE
    /\ UNCHANGED <<sharedClock, coldBase, evictedHotBeforeCold>>

ArenaPressureInflatesSharedClock ==
    /\ stage = "HotAdmitted"
    /\ stage' = "ArenaDemoted"
    \* Arena demotion of high-density RAM extent advances shared clock to 10.
    /\ sharedClock' = 10
    /\ UNCHANGED <<hotBase, hotReused, coldBase, evictedHotBeforeCold>>

AdmitColdOneShotC ==
    /\ stage = "ArenaDemoted"
    /\ stage' = "ColdAdmitted"
    /\ coldBase' = sharedClock
    /\ UNCHANGED <<sharedClock, hotBase, hotReused, evictedHotBeforeCold>>

DiskEvictWithSharedClock ==
    /\ stage = "ColdAdmitted"
    /\ LET prioHot == hotBase + (IF hotReused THEN 8 ELSE 2)
           prioCold == coldBase + 2
       IN /\ stage' = "Evicted"
          /\ evictedHotBeforeCold' = (prioHot < prioCold)
          /\ UNCHANGED <<sharedClock, hotBase, hotReused, coldBase>>

Next ==
    \/ AdmitAndReuseHotA
    \/ ArenaPressureInflatesSharedClock
    \/ AdmitColdOneShotC
    \/ DiskEvictWithSharedClock

HotSurvivesArenaOnlyPressure == ~evictedHotBeforeCold

=============================================================================
