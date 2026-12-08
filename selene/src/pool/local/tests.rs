/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::store::TierStore;
use std::sync::{Arc, Mutex};

/// Records which pool hooks reached it.
#[derive(Clone, Default)]
struct Hooks {
    log: Arc<Mutex<Vec<String>>>,
    can_fetch_result: Arc<std::sync::atomic::AtomicBool>,
}

impl HostStore for Hooks {
    fn lookup(&mut self, _: &dyn crate::History, _: u64, _: u64) -> Option<HostHit> {
        None
    }
    fn store(&mut self, _: &PublishedCheckpoint) -> crate::Result<StoreOutcome> {
        Ok(StoreOutcome::Present)
    }

    fn can_fetch(&self, _: &HostHit) -> bool {
        self.can_fetch_result.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn fetch(&mut self, _: HostHit, _: InboundTicket) -> crate::Result<()> {
        Ok(())
    }
    fn poll(&mut self, _: &mut Vec<crate::StoreEvent>) -> crate::Result<()> {
        Ok(())
    }
    fn stats(&self) -> StoreStats {
        StoreStats::default()
    }
    fn close(&mut self) -> crate::Result<()> {
        Ok(())
    }
    fn evicted(&mut self, key: PrefixKey, heir: Option<&PublishedCheckpoint>) {
        self.log.lock().unwrap().push(format!(
            "evicted {} {}",
            key.consumed_tokens,
            heir.map_or(0, |h| h.key.consumed_tokens)
        ));
    }
    fn compacted(&mut self, evicted: PrefixKey, heir: PrefixKey) {
        self.log.lock().unwrap().push(format!(
            "compacted {} {}",
            evicted.consumed_tokens, heir.consumed_tokens
        ));
    }
    fn evictions_lost(&mut self) {
        self.log.lock().unwrap().push("evictions_lost".into());
    }
}

impl crate::store::TierStore for Hooks {
    fn drain_on_shutdown(&mut self) {
        self.log.lock().unwrap().push("drain".into());
    }
    fn pending_pool_drain(&self) -> usize {
        self.log.lock().unwrap().push("pending_pool_drain".into());
        3
    }
    fn pin_export(
        &mut self,
        tier: crate::pool::Tier,
        _: PrefixKey,
        _: u64,
        _: bool,
    ) -> std::result::Result<Box<dyn crate::pool::HostPin>, ExportRefusal> {
        self.log.lock().unwrap().push(format!("pin {tier:?}"));
        Err(ExportRefusal::ChainGap)
    }
    fn set_spill(&mut self, enabled: bool) {
        self.log.lock().unwrap().push(format!("spill {enabled}"));
    }
    fn persisted_in_pool(&self, key: PrefixKey) -> bool {
        self.log
            .lock()
            .unwrap()
            .push(format!("persisted_in_pool {}", key.consumed_tokens));
        true
    }
    fn take_retiring(&mut self) -> Vec<crate::Retiring> {
        self.log.lock().unwrap().push("take_retiring".into());
        Vec::new()
    }
    fn retired(
        &mut self,
        _: PrefixKey,
        tier: crate::pool::Tier,
        how: crate::Retirement,
        offered: &[crate::Retiring],
    ) {
        self.log
            .lock()
            .unwrap()
            .push(format!("retired {tier:?} {how:?} {}", offered.len()));
    }
}

#[test]
fn the_tiers_beneath_a_pooled_store_receive_every_pool_hook() {
    let hooks = Hooks::default();
    let mut tiers = Tiers::new(Some(Box::new(hooks.clone())));
    let key = PrefixKey {
        consumed_tokens: 64,
        digest: [1; 16],
    };
    let heir = PublishedCheckpoint {
        capture_role: crate::CaptureRole::Endpoint,
        id: crate::CheckpointId::new(1),
        key: PrefixKey {
            consumed_tokens: 128,
            digest: [2; 16],
        },
        ancestors: vec![],
        bucket: [3; 16],
        chain_pages: vec![],
        tail_pages: 1,
        slot: crate::StateSlotId(0),
        prefill_saved_ns: 0,
    };
    tiers.evicted(key, Some(&heir));
    tiers.compacted(key, heir.key);
    tiers.evictions_lost();
    tiers.drain_on_shutdown();
    assert_eq!(tiers.pending_pool_drain(), 3);
    tiers.set_spill(true);
    assert!(tiers.persisted_in_pool(key));
    assert!(tiers.take_retiring().is_empty());
    tiers.retired(key, crate::pool::Tier::Dram, crate::Retirement::Moved, &[]);
    assert!(matches!(
        tiers.pin_export(crate::pool::Tier::Dram, key, 0, true),
        Err(ExportRefusal::ChainGap)
    ));
    assert_eq!(
        *hooks.log.lock().unwrap(),
        [
            "evicted 64 128",
            "compacted 64 128",
            "evictions_lost",
            "drain",
            "pending_pool_drain",
            "spill true",
            "persisted_in_pool 64",
            "take_retiring",
            "retired Dram Moved 0",
            "pin Dram"
        ]
    );
    // With no tiers there is nothing to reach.
    let mut none = Tiers::new(None);
    none.evicted(key, Some(&heir));
    none.compacted(key, heir.key);
    none.evictions_lost();
    assert_eq!(none.pending_pool_drain(), 0);
    assert!(!none.persisted_in_pool(key));
    assert!(none.take_retiring().is_empty());
    assert!(matches!(
        none.pin_export(crate::pool::Tier::Dram, key, 0, true),
        Err(ExportRefusal::NotFound)
    ));
    let dummy_hit = HostHit {
        key,
        consumed_tokens: 64,
        resident_tokens: 0,
        pages: 0,
        bytes: 0,
        estimated_seconds: 0.0,
        tier: crate::Tier::Nvme,
        pooled: false,
        chain: crate::index::Match {
            key,
            consumed_tokens: 64,
            resident_tokens: 0,
            pages: 0,
            skip_pages: 0,
            nodes: Vec::new(),
        },
    };
    assert!(none.can_fetch(&dummy_hit));
    let hooks_cf = Hooks::default();
    let tiers_cf = Tiers::new(Some(Box::new(hooks_cf.clone())));
    assert!(!tiers_cf.can_fetch(&dummy_hit));
    hooks_cf
        .can_fetch_result
        .store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(tiers_cf.can_fetch(&dummy_hit));
}
