/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Order cold admissions and prompt work independently. Planning and failed
//! capacity probes do not spend turns on either clock.

use super::{LiveRequest, RequestHandle, RequestPhase, RequestScheduler, Result, policy};

#[derive(Clone, Copy, Debug)]
pub struct PriorityConfig {
    pub bulk_threshold: i32,
    pub max_interactive_burst: u32,
}

impl Default for PriorityConfig {
    fn default() -> Self {
        Self {
            bulk_threshold: 100,
            max_interactive_burst: 8,
        }
    }
}

impl PriorityConfig {
    pub(super) fn validate(self) -> Result<()> {
        if self.bulk_threshold <= 0 || self.max_interactive_burst == 0 {
            return Err("bulk threshold and maximum interactive burst must be positive".into());
        }
        Ok(())
    }

    // One turn in each period goes to the longest waiter. A minimum age
    // prevents a fresh burst arriving at a period boundary from inverting.
    fn aged(self, clock: u64, since: u64) -> bool {
        let burst = u64::from(self.max_interactive_burst);
        clock % (burst + 1) == burst && clock - since >= burst
    }
}

pub(super) fn is_prompt_work(request: &LiveRequest) -> bool {
    !matches!(
        request.phase,
        RequestPhase::Decode | RequestPhase::Finishing
    ) && !policy::terminal_cleanup(request)
}

impl RequestScheduler {
    pub fn set_priority(&mut self, handle: RequestHandle, priority: i32) -> Result<()> {
        let request = self.request_mut(handle)?;
        if request.last_use.0 != 0 {
            return Err("priority must be assigned before dispatch".into());
        }
        request.accounting.priority = priority;
        Ok(())
    }

    #[cfg(feature = "server")]
    pub(crate) fn admission_clock(&self) -> u64 {
        self.text_admissions
    }

    /// Input order breaks ties. Include capacity waiters but not requests
    /// awaiting an external lookup or transfer. When the oldest is due, stop
    /// backfilling its pages until running requests release enough capacity.
    /// When `reserve_blocked_aged` is true (export headroom sizing), return
    /// the blocked overdue waiter so headroom is still reserved for it.
    #[cfg(feature = "server")]
    pub(crate) fn priority_admission(
        &self,
        queue: impl Iterator<Item = (usize, i32, u64, bool)>,
        reserve_blocked_aged: bool,
    ) -> Option<usize> {
        let config = self.policy.priority;
        let mut best = None;
        let mut oldest = None;
        let mut prioritized = false;
        for (index, priority, since, blocked) in queue {
            prioritized |= priority != 0;
            if oldest.is_none_or(|(start, _, _, _)| since < start) {
                oldest = Some((since, index, priority, blocked));
            }
            if !blocked && best.is_none_or(|(p, _)| priority < p) {
                best = Some((priority, index));
            }
        }
        let (since, first, oldest_priority, oldest_blocked) = oldest?;
        if !prioritized {
            return best.map(|(_, index)| index);
        }
        let aged = config.aged(self.text_admissions, since);
        let active_text_count = self.slots.iter().filter(|s| s.request.is_some()).count();
        let all_active_text_bulk = active_text_count > 0
            && self
                .slots
                .iter()
                .filter_map(|s| s.request.as_ref())
                .all(|r| r.accounting.priority >= config.bulk_threshold);
        let target_is_bulk = if aged {
            oldest_priority >= config.bulk_threshold
        } else {
            best.is_some_and(|(priority, _)| priority >= config.bulk_threshold)
        };
        if target_is_bulk
            && self.limits.max_active > 1
            && self.active_request_count() + 1 >= self.limits.max_active
            && all_active_text_bulk
        {
            // Aging cannot consume the slot reserved for an interactive arrival,
            // though an unblocked interactive waiter may still claim it.
            return best.and_then(|(priority, index)| {
                (priority < config.bulk_threshold).then_some(index)
            });
        }
        if aged {
            if !oldest_blocked || reserve_blocked_aged {
                return Some(first);
            }
            return None;
        }
        let (priority, index) = best?;
        if priority >= config.bulk_threshold {
            let waiting = self
                .slots
                .iter()
                .filter_map(|s| s.request.as_ref())
                .any(|r| {
                    r.accounting.priority < config.bulk_threshold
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
        if !self.slots.iter().any(|s| {
            s.request
                .as_ref()
                .is_some_and(|r| r.accounting.priority != 0)
        }) {
            return turn;
        }
        let ready = self
            .slots
            .iter()
            .filter_map(|s| s.request.as_ref())
            .filter(|r| is_prompt_work(r) && self.eligible(r));
        let Some(oldest) = ready
            .clone()
            .min_by_key(|r| (r.accounting.last_dispatch, r.admission_order))
        else {
            return turn;
        };
        turn.aged = self
            .policy
            .priority
            .aged(self.text_steps, oldest.accounting.last_dispatch);
        let leader = if turn.aged {
            oldest
        } else {
            ready
                .clone()
                .min_by_key(|r| (r.accounting.priority, r.admission_order))
                .unwrap()
        };
        turn.leader = 1 << leader.handle.slot;
        for r in ready {
            let bit = 1 << r.handle.slot;
            turn.prompts |= bit;
            if r.accounting.priority == leader.accounting.priority {
                turn.peers |= bit;
            }
        }
        turn
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Turn {
    prompts: u64,
    leader: u64,
    peers: u64,
    aged: bool,
}

impl Turn {
    pub(super) fn active(&self) -> bool {
        self.leader != 0
    }

    pub(super) fn mask(&self, eligible: u64) -> u64 {
        eligible & (!self.prompts | self.leader)
    }

    pub(super) fn allows_mixed_prefill(&self, slot: usize) -> bool {
        !self.active() || (self.leader & (1u64 << slot) != 0)
    }

    pub(super) fn packed_prefill_peers(&self) -> Option<u64> {
        self.active().then_some(self.peers)
    }

    pub(super) fn packed_prefill_leader(&self) -> u64 {
        self.leader
    }

    pub(super) fn protects(&self, ordinary: &policy::Candidate) -> bool {
        self.aged && ordinary.mask & self.leader != 0
    }

    pub(super) fn allows(&self, candidate: &policy::Candidate) -> bool {
        let prompts = candidate.mask & self.prompts;
        prompts == 0 || (prompts & self.leader != 0 && prompts & !self.peers == 0)
    }
}
