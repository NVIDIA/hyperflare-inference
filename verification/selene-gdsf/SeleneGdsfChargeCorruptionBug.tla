------------------- MODULE SeleneGdsfChargeCorruptionBug -------------------
(*
 * Negative counterexample model proving `ResourceConservationStep` compares
 * post-state survivor charges against independently specified reclamation:
 * removing one leaf while corrupting a surviving node's physical charge must
 * violate `ResourceConservationCheck`.
 *)

EXTENDS SeleneGdsf

CapacityCommitCorruptSurvivor(needRow) ==
    /\ Eligible(needRow) # {}
    /\ LET v == GdsfVictim(needRow)
           priced == AllPriced(needRow)
           prio == Score(v, needRow)
       IN /\ IsEligibleLeaf(v)
          /\ LET rem == CascadeSet(v)
                 rec == SumUnits(rem)
                 surv == present \ rem
             IN /\ surv # {}
                /\ \E s \in surv :
                   /\ present' = surv
                   /\ parent' = [x \in Keys |-> IF x \in rem THEN 0 ELSE parent[x]]
                   /\ row' = [x \in Keys |-> IF x \in rem THEN FALSE ELSE row[x]]
                   /\ ready' = [x \in Keys |-> IF x \in rem THEN FALSE ELSE ready[x]]
                   /\ pinned' = [x \in Keys |-> IF x \in rem THEN FALSE ELSE pinned[x]]
                   /\ keepAnc' = [x \in Keys |-> IF x \in rem THEN FALSE ELSE keepAnc[x]]
                   /\ price' = [x \in Keys |-> IF x \in rem THEN 0 ELSE price[x]]
                   /\ physUnits' = [x \in Keys |->
                          IF x \in rem THEN 1
                          ELSE IF x = s THEN (IF physUnits[s] = 1 THEN 2 ELSE 1)
                          ELSE physUnits[x]]
                   /\ accessed' = [x \in Keys |-> IF x \in rem THEN 0 ELSE accessed[x]]
                   /\ reused' = [x \in Keys |-> IF x \in rem THEN FALSE ELSE reused[x]]
                   /\ clockBase' = [x \in Keys |-> IF x \in rem THEN 0 ELSE clockBase[x]]
                   /\ inflL' = IF priced /\ rec > 0 /\ prio > 0 THEN Max(inflL, prio) ELSE inflL
                   /\ lastProbe' = IF lastProbe \in rem THEN 0 ELSE lastProbe
                   /\ UNCHANGED <<tick>>

ResourceConservationCheck ==
    [][ResourceConservationStep]_vars

NextChargeBug ==
    \/ \E k \in Keys, p \in {0, 1, 2}, pr \in {0, 2} : Insert(k, p, 1, pr)
    \/ \E nr \in {FALSE, TRUE} : CapacityCommitCorruptSurvivor(nr)

SpecChargeBug == Init /\ [][NextChargeBug]_vars
=============================================================================
