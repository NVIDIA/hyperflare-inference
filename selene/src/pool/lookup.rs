/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The ticket a queued request holds for its asynchronous pool lookup.

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

/// UDS lookup p99 was 0.55 ms; allow host scheduling headroom.
pub const LOOKUP_GRACE: Duration = Duration::from_millis(2);

use crate::plan;

use super::types::PoolCandidate;

/// What a lookup produced for one request.
#[derive(Debug)]
pub struct Answer {
    pub candidates: Vec<PoolCandidate>,
}

impl Answer {
    /// The candidates in the planner's terms. The planner checks each against
    /// the request's history and drops one that disagrees.
    pub fn plan_candidates(&self) -> Vec<plan::Candidate> {
        self.candidates
            .iter()
            .map(|candidate| candidate.plan.clone())
            .collect()
    }
}

#[derive(Clone, Debug)]
pub enum LookupState {
    /// No reply yet.
    Pending,
    /// The lookup finished with an answer, possibly with no candidates.
    Ready(Arc<Answer>),
    /// There is no answer and none will come: the pool is not ready, the lookup
    /// was refused or timed out, or the session was lost.
    None,
}

pub(crate) struct TicketInner {
    state: Mutex<LookupState>,
}

impl TicketInner {
    pub(crate) fn new(state: LookupState) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(state),
        })
    }

    pub(crate) fn set(&self, state: LookupState) {
        *self.state.lock().unwrap() = state;
    }

    pub(crate) fn get(&self) -> LookupState {
        self.state.lock().unwrap().clone()
    }
}

/// The handle one request holds for its lookup. Dropping it withdraws the
/// lookup still on the wire; a late reply is discarded.
pub struct LookupTicket {
    inner: Arc<TicketInner>,
    withdraw: Option<Box<dyn FnOnce() + Send>>,
    grace: Duration,
    resident: u64,
}

impl LookupTicket {
    pub(crate) fn new(
        inner: Arc<TicketInner>,
        withdraw: Box<dyn FnOnce() + Send>,
        grace: Duration,
        resident: u64,
    ) -> Self {
        Self {
            inner,
            withdraw: Some(withdraw),
            grace,
            resident,
        }
    }

    /// A ticket that will never have an answer and owns nothing.
    pub fn none() -> Self {
        Self {
            inner: TicketInner::new(LookupState::None),
            withdraw: None,
            grace: LOOKUP_GRACE,
            resident: 0,
        }
    }

    /// Maximum admission hold for this lookup.
    pub fn grace(&self) -> Duration {
        self.grace
    }

    /// GPU-resident token count the lookup was requested above.
    pub fn resident(&self) -> u64 {
        self.resident
    }

    /// The current state. Never waits for a reply.
    pub fn state(&self) -> LookupState {
        self.inner.get()
    }
}

#[cfg(any(test, feature = "test-support"))]
impl LookupTicket {
    /// Complete a watched lookup without a manager.
    pub fn set_state(&self, state: LookupState) {
        self.inner.set(state);
    }

    /// A ticket in `state` that runs `withdraw` when it is dropped, for tests of
    /// the code that holds tickets.
    pub fn watched(state: LookupState, withdraw: impl FnOnce() + Send + 'static) -> Self {
        Self::watched_at(state, 0, withdraw)
    }

    /// Like [`LookupTicket::watched`], recording the GPU-resident token count
    /// the lookup was requested above.
    pub fn watched_at(
        state: LookupState,
        resident: u64,
        withdraw: impl FnOnce() + Send + 'static,
    ) -> Self {
        Self {
            inner: TicketInner::new(state),
            withdraw: Some(Box::new(withdraw)),
            grace: LOOKUP_GRACE,
            resident,
        }
    }
}

impl Drop for LookupTicket {
    fn drop(&mut self) {
        if let Some(withdraw) = self.withdraw.take() {
            withdraw();
        }
    }
}

impl std::fmt::Debug for LookupTicket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LookupTicket")
            .field("state", &self.state())
            .field("resident", &self.resident)
            .finish()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnnounceState {
    /// Waiting for preceding notices to reach the pool manager index.
    Pending,
    /// The pool manager processed the ordered stream through the barrier.
    Confirmed,
    /// The pool session was unavailable, overflowed, timed out, or rejected the barrier.
    Unconfirmed,
}

pub(crate) struct BarrierInner {
    state: Mutex<AnnounceState>,
    notify: tokio::sync::Notify,
}

impl BarrierInner {
    pub(crate) fn new(state: AnnounceState) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(state),
            notify: tokio::sync::Notify::new(),
        })
    }

    pub(crate) fn set(&self, state: AnnounceState) {
        *self.state.lock().unwrap() = state;
        self.notify.notify_waiters();
    }

    pub(crate) fn get(&self) -> AnnounceState {
        *self.state.lock().unwrap()
    }
}

/// Handle for an ordered pool announcement barrier. Dropping it before
/// confirmation cancels any pending wire probe.
pub struct AnnounceTicket {
    inner: Arc<BarrierInner>,
    withdraw: Option<Box<dyn FnOnce() + Send>>,
}

impl AnnounceTicket {
    pub(crate) fn new(
        inner: Arc<BarrierInner>,
        withdraw: Box<dyn FnOnce() + Send>,
    ) -> Self {
        Self {
            inner,
            withdraw: Some(withdraw),
        }
    }

    /// Ticket resolved immediately as unconfirmed without hitting the wire.
    pub fn unconfirmed() -> Self {
        Self {
            inner: BarrierInner::new(AnnounceState::Unconfirmed),
            withdraw: None,
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    /// Ticket resolved immediately as confirmed for tests.
    pub fn confirmed() -> Self {
        Self {
            inner: BarrierInner::new(AnnounceState::Confirmed),
            withdraw: None,
        }
    }

    /// Current barrier state without blocking.
    pub fn state(&self) -> AnnounceState {
        self.inner.get()
    }

    /// Wait up to `timeout` for the barrier to resolve. Returns `true` only when confirmed.
    pub async fn wait(self, timeout: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let notified = self.inner.notify.notified();
            // Register the waiter before checking state so a concurrent set() + notify_waiters()
            // between get() and await never drops the wakeup.
            tokio::pin!(notified);
            notified.as_mut().enable();
            match self.inner.get() {
                AnnounceState::Confirmed => return true,
                AnnounceState::Unconfirmed => return false,
                AnnounceState::Pending => {}
            }
            if tokio::time::timeout_at(deadline, notified).await.is_err() {
                return matches!(self.inner.get(), AnnounceState::Confirmed);
            }
        }
    }
}

impl Drop for AnnounceTicket {
    fn drop(&mut self) {
        if let Some(withdraw) = self.withdraw.take() {
            withdraw();
        }
    }
}

impl std::fmt::Debug for AnnounceTicket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnnounceTicket")
            .field("state", &self.state())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ticket_without_a_lookup_has_no_answer() {
        let ticket = LookupTicket::none();
        assert!(matches!(ticket.state(), LookupState::None));
    }

    #[tokio::test]
    async fn announce_ticket_waits_for_confirmation_or_timeout() {
        let unconfirmed = AnnounceTicket::unconfirmed();
        assert_eq!(unconfirmed.state(), AnnounceState::Unconfirmed);
        assert!(!unconfirmed.wait(Duration::from_millis(50)).await);

        let inner = BarrierInner::new(AnnounceState::Pending);
        let notify_inner = inner.clone();
        let ticket = AnnounceTicket::new(inner, Box::new(|| {}));
        let waiter = tokio::spawn(async move { ticket.wait(Duration::from_secs(1)).await });
        tokio::task::yield_now().await;
        notify_inner.set(AnnounceState::Confirmed);
        assert!(waiter.await.unwrap());

        let inner_timeout = BarrierInner::new(AnnounceState::Pending);
        let timed = AnnounceTicket::new(inner_timeout, Box::new(|| {}));
        assert!(!timed.wait(Duration::from_millis(5)).await);

        let inner_pre = BarrierInner::new(AnnounceState::Pending);
        let ticket_pre = AnnounceTicket::new(inner_pre.clone(), Box::new(|| {}));
        inner_pre.set(AnnounceState::Confirmed);
        let start = tokio::time::Instant::now();
        assert!(ticket_pre.wait(Duration::from_secs(5)).await);
        assert!(start.elapsed() < Duration::from_secs(1));
    }
}
