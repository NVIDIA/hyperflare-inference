/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Order cold admissions and prompt work independently. Planning and failed
//! capacity probes do not spend turns on either clock.

use super::{
    GraphKind, LiveRequest, RequestHandle, RequestPhase, RequestScheduler, Result, policy,
};

/// Declaration order is the precedence order for admission and prompt work.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub enum ServiceTier {
    Priority,
    #[default]
    Standard,
    Flex,
}

#[derive(Clone, Copy, Debug)]
pub struct PriorityConfig {
    pub enabled: bool,
    pub max_interactive_burst: u32,
}

impl Default for PriorityConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_interactive_burst: 8,
        }
    }
}

impl PriorityConfig {
    pub(super) fn validate(self) -> Result<()> {
        if self.max_interactive_burst == 0 {
            return Err("maximum interactive burst must be positive".into());
        }
        Ok(())
    }

    // One turn in each period goes to the longest waiter. A minimum age
    // prevents a fresh burst arriving at a period boundary from inverting.
    fn aged(self, clock: u64, since: u64) -> bool {
        let burst = u64::from(self.max_interactive_burst.max(1));
        clock % (burst + 1) == burst && clock.saturating_sub(since) >= burst
    }
}

pub(super) fn is_prompt_work(request: &LiveRequest) -> bool {
    !matches!(
        request.phase,
        RequestPhase::Decode | RequestPhase::Resume | RequestPhase::Finishing
    ) && !policy::terminal_cleanup(request)
}

impl RequestScheduler {
    pub fn set_service_tier(&mut self, handle: RequestHandle, tier: ServiceTier) -> Result<()> {
        let request = self.request_mut(handle)?;
        if request.last_use.0 != 0 {
            return Err("service tier must be assigned before dispatch".into());
        }
        request.accounting.service_tier = tier;
        Ok(())
    }

    #[cfg(feature = "server")]
    pub(crate) fn request_priority_enabled(&self) -> bool {
        self.policy.priority.enabled
    }

    #[cfg(feature = "server")]
    pub(crate) fn admission_clock(&self) -> u64 {
        self.text_admissions
    }

    /// A worker may reserve and cancel several handles before activating one request.
    #[cfg(feature = "server")]
    pub(crate) fn record_text_admission(&mut self) {
        self.text_admissions += 1;
    }

    /// Input order breaks ties. Include capacity waiters but not requests
    /// awaiting an external lookup or transfer. When the oldest is due, stop
    /// backfilling its pages until running requests release enough capacity.
    /// When `reserve_blocked_aged` is true (export headroom sizing), return
    /// the blocked overdue waiter so headroom is still reserved for it.
    #[cfg(feature = "server")]
    pub(crate) fn priority_admission(
        &self,
        mut queue: impl Iterator<Item = (usize, ServiceTier, u64, bool)>,
        reserve_blocked_aged: bool,
    ) -> Option<usize> {
        let config = self.policy.priority;
        if !config.enabled {
            return queue.find_map(|(index, _, _, blocked)| (!blocked).then_some(index));
        }
        let mut best = None;
        let mut oldest = None;
        for (index, priority, since, blocked) in queue {
            if oldest.is_none_or(|(start, _, _, _)| since < start) {
                oldest = Some((since, index, priority, blocked));
            }
            if !blocked && best.is_none_or(|(p, _)| priority < p) {
                best = Some((priority, index));
            }
        }
        let (since, first, oldest_priority, oldest_blocked) = oldest?;
        let aged = config.aged(self.text_admissions, since);
        let target = if aged { oldest_priority } else { best?.0 };
        if target == ServiceTier::Flex
            && self.limits.max_active > 1
            && self.active_request_count() + 1 >= self.limits.max_active
        {
            // Diffusion uses shared slots but has no text service tier.
            let mut active = self
                .slots
                .iter()
                .filter_map(|s| s.request.as_ref())
                .peekable();
            if active.peek().is_some()
                && active.all(|r| r.accounting.service_tier == ServiceTier::Flex)
            {
                // Even an aged bulk request leaves the last slot for interactive arrivals.
                return best.and_then(|(tier, index)| (tier != ServiceTier::Flex).then_some(index));
            }
        }
        if aged {
            if !oldest_blocked || reserve_blocked_aged {
                return Some(first);
            }
            return None;
        }
        let (priority, index) = best?;
        if priority == ServiceTier::Flex {
            let waiting = self
                .slots
                .iter()
                .filter_map(|s| s.request.as_ref())
                .any(|r| {
                    r.accounting.service_tier != ServiceTier::Flex
                        && is_prompt_work(r)
                        && self.eligible(r)
                });
            if waiting {
                return None;
            }
        }
        Some(index)
    }

    pub(super) fn priority_turn(&self) -> Turn {
        let mut turn = Turn::default();
        if !self.policy.priority.enabled {
            return turn;
        }
        let mut tier_masks = [0u64; 3];
        let mut prompts = 0u64;
        let mut oldest: Option<((u64, u64), ServiceTier, u32)> = None;
        let mut best: Option<((ServiceTier, u64), ServiceTier, u32)> = None;
        let mut first_tier: Option<ServiceTier> = None;
        let mut heterogeneous = false;
        for r in self.slots.iter().filter_map(|s| s.request.as_ref()) {
            if !is_prompt_work(r) || !self.eligible(r) {
                continue;
            }
            let tier = r.accounting.service_tier;
            let bit = 1u64 << r.handle.slot;
            prompts |= bit;
            tier_masks[tier as usize] |= bit;
            if let Some(first) = first_tier {
                if tier != first {
                    heterogeneous = true;
                }
            } else {
                first_tier = Some(tier);
            }
            let oldest_key = (r.accounting.last_dispatch, r.admission_order);
            if oldest.is_none_or(|(key, _, _)| oldest_key < key) {
                oldest = Some((oldest_key, tier, r.handle.slot));
            }
            let best_key = (tier, r.admission_order);
            if best.is_none_or(|(key, _, _)| best_key < key) {
                best = Some((best_key, tier, r.handle.slot));
            }
        }
        let Some(((oldest_dispatch, _), oldest_tier, oldest_slot)) = oldest else {
            return turn;
        };
        if !heterogeneous {
            return turn;
        }
        turn.aged = self.policy.priority.aged(self.text_steps, oldest_dispatch);
        let (leader_tier, leader_slot) = if turn.aged {
            (oldest_tier, oldest_slot)
        } else {
            let (_, best_tier, best_slot) = best.unwrap();
            (best_tier, best_slot)
        };
        turn.prompts = prompts;
        turn.leader = 1u64 << leader_slot;
        turn.peers = tier_masks[leader_tier as usize];
        turn
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Turn {
    prompts: u64,
    pub(super) leader: u64,
    peers: u64,
    pub(super) aged: bool,
}

impl Turn {
    pub(super) fn active(&self) -> bool {
        self.leader != 0
    }

    pub(super) fn mask(&self, eligible: u64) -> u64 {
        eligible & (!self.prompts | self.leader)
    }

    pub(super) fn batch_mask(&self, eligible: u64, kind: GraphKind, batch: usize) -> (u64, u64) {
        if self.active() && batch >= 2 && matches!(kind, GraphKind::Init | GraphKind::Restore) {
            let required = eligible & self.leader;
            if required != 0 {
                (eligible & (!self.prompts | self.peers), required)
            } else {
                (0, 0)
            }
        } else {
            (self.mask(eligible), 0)
        }
    }

    pub(super) fn allows_mixed_prefill(&self, slot: usize) -> bool {
        !self.active() || (self.leader & (1u64 << slot) != 0)
    }

    pub(super) fn allows_packed_prefill(&self, slot: usize) -> bool {
        !self.active() || self.peers & (1u64 << slot) != 0
    }

    pub(super) fn allows(&self, candidate: &policy::Candidate) -> bool {
        let prompts = candidate.mask & self.prompts;
        prompts == 0 || (prompts & self.leader != 0 && prompts & !self.peers == 0)
    }
}
