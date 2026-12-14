/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use blake2::digest::consts::U16;
use blake2::{Blake2b, Digest};

use crate::Result;

pub use flare_selene::{HASH_BLOCK_TOKENS, PrefixKey};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConditioningEvent {
    pub position: u64,
    pub identity: [u8; 32],
}

/// Incremental token and conditioning identity for a single model/recipe.
/// Hash blocks contain 64 tokens independently of physical cache page geometry.
///
/// Events belong to token positions in the appended segment. Events at the same
/// position retain caller order. A boundary at N contains positions less than N;
/// appending conditioning at N cannot change that boundary's digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ContinuationAnchorState {
    root_digest: [u8; 16],
    key: PrefixKey,
    bucket: [u8; 16],
}

#[derive(Clone, Debug)]
pub struct PrefixHistory {
    identity: [u8; 32],
    anchor: Option<ContinuationAnchorState>,
    boundaries: Vec<PrefixKey>,
    tail: Vec<u32>,
    tail_events: Vec<ConditioningEvent>,
    tokens: Vec<u32>,
    events: Vec<ConditioningEvent>,
}

impl PrefixHistory {
    pub fn new(identity: [u8; 32]) -> Self {
        Self::with_core_parameters(identity, std::iter::empty::<(&str, f32)>())
    }

    pub fn with_core_parameters<'a>(
        identity: [u8; 32],
        parameters: impl IntoIterator<Item = (&'a str, f32)>,
    ) -> Self {
        Self::with_core_parameters_and_salt(identity, parameters, None)
    }

    pub fn with_core_parameters_and_salt<'a>(
        identity: [u8; 32],
        parameters: impl IntoIterator<Item = (&'a str, f32)>,
        cache_salt: Option<&str>,
    ) -> Self {
        let mut hash = Blake2b::<U16>::new();
        hash.update(b"flare-prefix-root-v1\0");
        hash.update(identity);
        for (name, value) in parameters {
            let value = crate::model::contract::canonical_core_parameter(value);
            hash.update((name.len() as u64).to_le_bytes());
            hash.update(name.as_bytes());
            hash.update(value.to_bits().to_le_bytes());
        }
        if let Some(salt) = cache_salt.filter(|s| !s.is_empty()) {
            hash.update(b"flare-prefix-salt-v1\0");
            hash.update((salt.len() as u64).to_le_bytes());
            hash.update(salt.as_bytes());
        }
        Self {
            identity,
            anchor: None,
            boundaries: vec![PrefixKey {
                consumed_tokens: 0,
                digest: hash.finalize().into(),
            }],
            tail: Vec::with_capacity(HASH_BLOCK_TOKENS),
            tail_events: Vec::new(),
            tokens: Vec::new(),
            events: Vec::new(),
        }
    }

    /// Construct a continuation-anchored prefix history starting at an authenticated checkpoint
    /// `(anchor_key, anchor_bucket)` without materializing the preceding prefix tokens.
    pub fn from_continuation(
        identity: [u8; 32],
        anchor_key: PrefixKey,
        anchor_bucket: [u8; 16],
    ) -> Result<Self> {
        Self::from_continuation_with_core_parameters(
            identity,
            std::iter::empty::<(&str, f32)>(),
            anchor_key,
            anchor_bucket,
        )
    }

    /// Construct a continuation-anchored prefix history with core parameters bound into the root key.
    pub fn from_continuation_with_core_parameters<'a>(
        identity: [u8; 32],
        parameters: impl IntoIterator<Item = (&'a str, f32)>,
        anchor_key: PrefixKey,
        anchor_bucket: [u8; 16],
    ) -> Result<Self> {
        if anchor_key.consumed_tokens == 0 {
            return Err("continuation anchor requires positive consumed_tokens".into());
        }
        let mut root_hash = Blake2b::<U16>::new();
        root_hash.update(b"flare-prefix-root-v1\0");
        root_hash.update(identity);
        for (name, value) in parameters {
            let value = crate::model::contract::canonical_core_parameter(value);
            root_hash.update((name.len() as u64).to_le_bytes());
            root_hash.update(name.as_bytes());
            root_hash.update(value.to_bits().to_le_bytes());
        }
        let root_digest: [u8; 16] = root_hash.finalize().into();
        let aligned = anchor_key.consumed_tokens
            - anchor_key.consumed_tokens % HASH_BLOCK_TOKENS as u64;
        let mut boundaries = Vec::new();
        if aligned > 0 {
            boundaries.push(PrefixKey {
                consumed_tokens: aligned,
                digest: anchor_bucket,
            });
        }
        Ok(Self {
            identity,
            anchor: Some(ContinuationAnchorState {
                root_digest,
                key: anchor_key,
                bucket: anchor_bucket,
            }),
            boundaries,
            tail: Vec::with_capacity(HASH_BLOCK_TOKENS),
            tail_events: Vec::new(),
            tokens: Vec::new(),
            events: Vec::new(),
        })
    }

    pub fn identity(&self) -> [u8; 32] {
        self.identity
    }

    pub fn token_count(&self) -> u64 {
        if let Some(anchor) = self.anchor {
            anchor.key.consumed_tokens + self.tokens.len() as u64
        } else {
            self.boundaries.last().unwrap().consumed_tokens + self.tail.len() as u64
        }
    }

    pub fn key_at(&self, consumed_tokens: u64) -> Option<PrefixKey> {
        if let Some(anchor) = self.anchor {
            let base = anchor.key.consumed_tokens;
            let aligned_base = base - base % HASH_BLOCK_TOKENS as u64;
            if consumed_tokens == 0 {
                return Some(PrefixKey {
                    consumed_tokens: 0,
                    digest: if aligned_base == 0 {
                        anchor.bucket
                    } else {
                        anchor.root_digest
                    },
                });
            }
            if consumed_tokens == base {
                return Some(anchor.key);
            }
            if consumed_tokens == aligned_base {
                return Some(PrefixKey {
                    consumed_tokens: aligned_base,
                    digest: anchor.bucket,
                });
            }
            if consumed_tokens < base || consumed_tokens > self.token_count() {
                return None;
            }
            if base.is_multiple_of(HASH_BLOCK_TOKENS as u64) {
                let rel_end = usize::try_from(consumed_tokens - base).ok()?;
                let block_idx = rel_end / HASH_BLOCK_TOKENS;
                let boundary_idx = usize::from(aligned_base > 0).saturating_sub(1) + block_idx;
                let parent = if block_idx == 0 {
                    anchor.key
                } else {
                    *self.boundaries.get(boundary_idx)?
                };
                if rel_end.is_multiple_of(HASH_BLOCK_TOKENS) {
                    return Some(parent);
                }
                let rel_start = block_idx * HASH_BLOCK_TOKENS;
                let abs_start = base + rel_start as u64;
                let mut hash = Blake2b::<U16>::new();
                hash.update(b"flare-prefix-tail-v1\0");
                hash.update(self.identity);
                hash.update(parent.digest);
                hash.update(consumed_tokens.to_le_bytes());
                for token in &self.tokens[rel_start..rel_end] {
                    hash.update(token.to_le_bytes());
                }
                let first = self.events.partition_point(|e| e.position < abs_start);
                let last = self
                    .events
                    .partition_point(|e| e.position < consumed_tokens);
                hash.update(((last - first) as u64).to_le_bytes());
                for event in &self.events[first..last] {
                    hash.update(event.position.to_le_bytes());
                    hash.update(event.identity);
                }
                return Some(PrefixKey {
                    consumed_tokens,
                    digest: hash.finalize().into(),
                });
            }
            let block = HASH_BLOCK_TOKENS as u64;
            let first_aligned = aligned_base + block;
            if consumed_tokens < first_aligned {
                let rel_end = usize::try_from(consumed_tokens - base).ok()?;
                let mut hash = Blake2b::<U16>::new();
                hash.update(b"flare-prefix-cont-tail-v1\0");
                hash.update(self.identity);
                hash.update(anchor.key.digest);
                hash.update(base.to_le_bytes());
                hash.update(consumed_tokens.to_le_bytes());
                for token in &self.tokens[..rel_end] {
                    hash.update(token.to_le_bytes());
                }
                let first = self.events.partition_point(|e| e.position < base);
                let last = self
                    .events
                    .partition_point(|e| e.position < consumed_tokens);
                hash.update(((last - first) as u64).to_le_bytes());
                for event in &self.events[first..last] {
                    hash.update(event.position.to_le_bytes());
                    hash.update(event.identity);
                }
                return Some(PrefixKey {
                    consumed_tokens,
                    digest: hash.finalize().into(),
                });
            }
            let aligned_target = consumed_tokens - consumed_tokens % block;
            let parent = self
                .boundaries
                .iter()
                .copied()
                .find(|b| b.consumed_tokens == aligned_target)?;
            if consumed_tokens == aligned_target {
                return Some(parent);
            }
            let rel_start = usize::try_from(aligned_target - base).ok()?;
            let rel_end = usize::try_from(consumed_tokens - base).ok()?;
            let mut hash = Blake2b::<U16>::new();
            hash.update(b"flare-prefix-tail-v1\0");
            hash.update(self.identity);
            hash.update(parent.digest);
            hash.update(consumed_tokens.to_le_bytes());
            for token in &self.tokens[rel_start..rel_end] {
                hash.update(token.to_le_bytes());
            }
            let first = self.events.partition_point(|e| e.position < aligned_target);
            let last = self
                .events
                .partition_point(|e| e.position < consumed_tokens);
            hash.update(((last - first) as u64).to_le_bytes());
            for event in &self.events[first..last] {
                hash.update(event.position.to_le_bytes());
                hash.update(event.identity);
            }
            return Some(PrefixKey {
                consumed_tokens,
                digest: hash.finalize().into(),
            });
        }
        let end = usize::try_from(consumed_tokens).ok()?;
        if end > self.tokens.len() {
            return None;
        }
        let index = end / HASH_BLOCK_TOKENS;
        let parent = *self.boundaries.get(index)?;
        if end.is_multiple_of(HASH_BLOCK_TOKENS) {
            return Some(parent);
        }
        let start = index * HASH_BLOCK_TOKENS;
        let mut hash = Blake2b::<U16>::new();
        hash.update(b"flare-prefix-tail-v1\0");
        hash.update(self.identity);
        hash.update(parent.digest);
        hash.update(consumed_tokens.to_le_bytes());
        for token in &self.tokens[start..end] {
            hash.update(token.to_le_bytes());
        }
        let first = self.events.partition_point(|e| e.position < start as u64);
        let last = self
            .events
            .partition_point(|e| e.position < consumed_tokens);
        hash.update(((last - first) as u64).to_le_bytes());
        for event in &self.events[first..last] {
            hash.update(event.position.to_le_bytes());
            hash.update(event.identity);
        }
        Some(PrefixKey {
            consumed_tokens,
            digest: hash.finalize().into(),
        })
    }

    pub fn aligned_boundaries(&self) -> &[PrefixKey] {
        if self.anchor.is_some() {
            &self.boundaries[..]
        } else {
            &self.boundaries[1..]
        }
    }

    /// Digest of the aligned boundary at or below `consumed_tokens`, which keys
    /// every endpoint inside that hash block in host-store buckets.
    pub fn bucket_at(&self, consumed_tokens: u64) -> Option<[u8; 16]> {
        let aligned = consumed_tokens - consumed_tokens % HASH_BLOCK_TOKENS as u64;
        if let Some(anchor) = self.anchor {
            let aligned_base = anchor.key.consumed_tokens
                - anchor.key.consumed_tokens % HASH_BLOCK_TOKENS as u64;
            if aligned == aligned_base {
                return Some(anchor.bucket);
            }
            if aligned == 0 {
                return Some(anchor.root_digest);
            }
            if aligned < aligned_base {
                return None;
            }
            return self
                .boundaries
                .iter()
                .find(|b| b.consumed_tokens == aligned)
                .map(|b| b.digest);
        }
        self.key_at(aligned).map(|key| key.digest)
    }

    pub fn append(&mut self, tokens: &[u32], events: &[ConditioningEvent]) -> Result<()> {
        let start = self.token_count();
        let end = start
            .checked_add(tokens.len() as u64)
            .ok_or("token length overflow")?;
        let mut last_position = start;
        for event in events {
            if event.position < last_position || event.position >= end {
                return Err(
                    "conditioning events must be ordered within the appended token segment".into(),
                );
            }
            last_position = event.position;
        }
        self.tokens.extend_from_slice(tokens);
        self.events.extend_from_slice(events);
        if let Some(anchor) = self.anchor {
            let base = anchor.key.consumed_tokens;
            if base.is_multiple_of(HASH_BLOCK_TOKENS as u64) {
                let mut event_index = 0;
                for (index, token) in tokens.iter().enumerate() {
                    let position = start + index as u64;
                    while event_index < events.len() && events[event_index].position == position {
                        self.tail_events.push(events[event_index]);
                        event_index += 1;
                    }
                    self.tail.push(*token);
                    if self.tail.len() == HASH_BLOCK_TOKENS {
                        let parent = *self.boundaries.last().unwrap_or(&anchor.key);
                        let consumed_tokens = parent.consumed_tokens + HASH_BLOCK_TOKENS as u64;
                        let mut hash = Blake2b::<U16>::new();
                        hash.update(b"flare-prefix-block-v1\0");
                        hash.update(self.identity);
                        hash.update(parent.digest);
                        hash.update(consumed_tokens.to_le_bytes());
                        for token in &self.tail {
                            hash.update(token.to_le_bytes());
                        }
                        hash.update((self.tail_events.len() as u64).to_le_bytes());
                        for event in &self.tail_events {
                            hash.update(event.position.to_le_bytes());
                            hash.update(event.identity);
                        }
                        self.boundaries.push(PrefixKey {
                            consumed_tokens,
                            digest: hash.finalize().into(),
                        });
                        self.tail.clear();
                        self.tail_events.clear();
                    }
                }
            } else {
                let block = HASH_BLOCK_TOKENS as u64;
                let first_aligned = (base - base % block) + block;
                let mut event_index = 0;
                for (index, token) in tokens.iter().enumerate() {
                    let position = start + index as u64;
                    while event_index < events.len() && events[event_index].position == position {
                        self.tail_events.push(events[event_index]);
                        event_index += 1;
                    }
                    self.tail.push(*token);
                    let next_pos = position + 1;
                    if next_pos == first_aligned {
                        let mut hash = Blake2b::<U16>::new();
                        hash.update(b"flare-prefix-cont-block-v1\0");
                        hash.update(self.identity);
                        hash.update(anchor.key.digest);
                        hash.update(base.to_le_bytes());
                        hash.update(next_pos.to_le_bytes());
                        for tok in &self.tail {
                            hash.update(tok.to_le_bytes());
                        }
                        hash.update((self.tail_events.len() as u64).to_le_bytes());
                        for event in &self.tail_events {
                            hash.update(event.position.to_le_bytes());
                            hash.update(event.identity);
                        }
                        self.boundaries.push(PrefixKey {
                            consumed_tokens: next_pos,
                            digest: hash.finalize().into(),
                        });
                        self.tail.clear();
                        self.tail_events.clear();
                    } else if next_pos > first_aligned && self.tail.len() == HASH_BLOCK_TOKENS {
                        let parent = *self.boundaries.last().unwrap_or(&anchor.key);
                        let consumed_tokens = parent.consumed_tokens + block;
                        let mut hash = Blake2b::<U16>::new();
                        hash.update(b"flare-prefix-block-v1\0");
                        hash.update(self.identity);
                        hash.update(parent.digest);
                        hash.update(consumed_tokens.to_le_bytes());
                        for tok in &self.tail {
                            hash.update(tok.to_le_bytes());
                        }
                        hash.update((self.tail_events.len() as u64).to_le_bytes());
                        for event in &self.tail_events {
                            hash.update(event.position.to_le_bytes());
                            hash.update(event.identity);
                        }
                        self.boundaries.push(PrefixKey {
                            consumed_tokens,
                            digest: hash.finalize().into(),
                        });
                        self.tail.clear();
                        self.tail_events.clear();
                    }
                }
            }
            return Ok(());
        }
        let mut event_index = 0;
        for (index, token) in tokens.iter().enumerate() {
            let position = start + index as u64;
            while event_index < events.len() && events[event_index].position == position {
                self.tail_events.push(events[event_index]);
                event_index += 1;
            }
            self.tail.push(*token);
            if self.tail.len() == HASH_BLOCK_TOKENS {
                let parent = *self.boundaries.last().unwrap();
                let consumed_tokens = parent.consumed_tokens + HASH_BLOCK_TOKENS as u64;
                let mut hash = Blake2b::<U16>::new();
                hash.update(b"flare-prefix-block-v1\0");
                hash.update(self.identity);
                hash.update(parent.digest);
                hash.update(consumed_tokens.to_le_bytes());
                for token in &self.tail {
                    hash.update(token.to_le_bytes());
                }
                hash.update((self.tail_events.len() as u64).to_le_bytes());
                for event in &self.tail_events {
                    hash.update(event.position.to_le_bytes());
                    hash.update(event.identity);
                }
                self.boundaries.push(PrefixKey {
                    consumed_tokens,
                    digest: hash.finalize().into(),
                });
                self.tail.clear();
                self.tail_events.clear();
            }
        }
        Ok(())
    }
}

impl flare_selene::History for PrefixHistory {
    fn token_count(&self) -> u64 {
        PrefixHistory::token_count(self)
    }

    fn key_at(&self, consumed_tokens: u64) -> Option<PrefixKey> {
        PrefixHistory::key_at(self, consumed_tokens)
    }

    fn aligned_boundaries(&self) -> &[PrefixKey] {
        PrefixHistory::aligned_boundaries(self)
    }

    fn anchor_tokens(&self) -> Option<u64> {
        self.anchor.map(|a| a.key.consumed_tokens)
    }
}

#[cfg(test)]
mod continuation_hash_tests {
    use super::*;

    #[test]
    fn continuation_history_matches_full_history_for_aligned_and_unaligned_anchors() {
        let identity = [0x42; 32];
        let block = HASH_BLOCK_TOKENS as u64;
        let full_tokens: Vec<u32> = (10..(10 + HASH_BLOCK_TOKENS * 2 + 16) as u32).collect();
        let mut full = PrefixHistory::new(identity);
        full.append(&full_tokens, &[]).unwrap();

        // Aligned anchor (block = 64): delta extension must produce bit-exact keys, root, & buckets!
        let aligned_key = full.key_at(block).unwrap();
        let aligned_bucket = full.bucket_at(block).unwrap();
        let mut cont_aligned =
            PrefixHistory::from_continuation(identity, aligned_key, aligned_bucket).unwrap();
        assert_eq!(cont_aligned.token_count(), block);
        assert_eq!(cont_aligned.key_at(0), full.key_at(0));
        assert_eq!(cont_aligned.key_at(block), Some(aligned_key));
        assert_eq!(cont_aligned.bucket_at(block), Some(aligned_bucket));
        assert_eq!(cont_aligned.aligned_boundaries(), &[aligned_key]);
        cont_aligned.append(&full_tokens[HASH_BLOCK_TOKENS..], &[]).unwrap();
        assert_eq!(cont_aligned.token_count(), full_tokens.len() as u64);
        for pos in [0u64, block, block + 1, block * 2 - 1, block * 2, block * 2 + 10] {
            assert_eq!(
                cont_aligned.key_at(pos),
                full.key_at(pos),
                "aligned continuation key_at({pos}) must match full history"
            );
            assert_eq!(
                cont_aligned.bucket_at(pos),
                full.bucket_at(pos),
                "aligned continuation bucket_at({pos}) must match full history"
            );
        }

        // Unaligned anchor < HASH_BLOCK_TOKENS (5 tokens): key_at(0) and bucket_at(5) resolve anchor_bucket.
        let short_key = full.key_at(5).unwrap();
        let short_bucket = full.bucket_at(5).unwrap();
        let mut cont_short =
            PrefixHistory::from_continuation(identity, short_key, short_bucket).unwrap();
        assert_eq!(cont_short.key_at(5), Some(short_key));
        assert_eq!(cont_short.bucket_at(5), Some(short_bucket));
        assert_eq!(cont_short.key_at(0).unwrap().digest, short_bucket);
        cont_short.append(&[999, 1000], &[]).unwrap();
        assert_eq!(cont_short.token_count(), 7);
        assert!(cont_short.key_at(7).is_some());
        assert_eq!(cont_short.bucket_at(7), Some(short_bucket));

        // Unaligned anchor > HASH_BLOCK_TOKENS (block + 13): anchor key + bucket + root match full history,
        // and multi-turn chaining past 2*block produces deterministic unique keys & boundaries.
        let unaligned_pos = block + 13;
        let unaligned_key = full.key_at(unaligned_pos).unwrap();
        let unaligned_bucket = full.bucket_at(unaligned_pos).unwrap();
        let mut cont_u1 =
            PrefixHistory::from_continuation(identity, unaligned_key, unaligned_bucket).unwrap();
        let mut cont_u2 =
            PrefixHistory::from_continuation(identity, unaligned_key, unaligned_bucket).unwrap();
        assert_eq!(cont_u1.key_at(0), full.key_at(0));
        let delta: Vec<u32> = (500..(500 + HASH_BLOCK_TOKENS as u32)).collect();
        cont_u1.append(&delta, &[]).unwrap();
        cont_u2.append(&delta, &[]).unwrap();
        assert_eq!(cont_u1.key_at(unaligned_pos + block), cont_u2.key_at(unaligned_pos + block));
        assert_eq!(cont_u1.bucket_at(unaligned_pos + block), cont_u2.bucket_at(unaligned_pos + block));
        assert_eq!(cont_u1.aligned_boundaries().len(), 2);
        assert_eq!(cont_u1.aligned_boundaries()[0].consumed_tokens, block);
        assert_eq!(cont_u1.aligned_boundaries()[1].consumed_tokens, block * 2);
        assert_eq!(flare_selene::History::anchor_tokens(&cont_u1), Some(unaligned_pos));
        assert_eq!(flare_selene::History::anchor_tokens(&cont_aligned), Some(block));
        assert_eq!(flare_selene::History::anchor_tokens(&full), None);

        // Multi-block O(delta) unaligned extension must be invariant to append chunking.
        let long_delta: Vec<u32> = (500..760).collect();
        let mut cont_one_shot =
            PrefixHistory::from_continuation(identity, short_key, short_bucket).unwrap();
        cont_one_shot.append(&long_delta, &[]).unwrap();
        let mut cont_chunked =
            PrefixHistory::from_continuation(identity, short_key, short_bucket).unwrap();
        for chunk in long_delta.chunks(17) {
            cont_chunked.append(chunk, &[]).unwrap();
        }
        for pos in [5u64, 63, 64, 65, 128, 192, 265] {
            assert_eq!(
                cont_chunked.key_at(pos),
                cont_one_shot.key_at(pos),
                "chunked unaligned continuation key_at({pos}) must match single-shot append"
            );
            assert_eq!(cont_chunked.bucket_at(pos), cont_one_shot.bucket_at(pos));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_history_cache_salt_isolates_root_and_blocks() {
        let identity = [7u8; 32];
        let tokens: Vec<u32> = (1..=(HASH_BLOCK_TOKENS as u32 * 2)).collect();

        let mut unsalted = PrefixHistory::with_core_parameters(identity, []);
        unsalted.append(&tokens, &[]).unwrap();

        let mut none_salt = PrefixHistory::with_core_parameters_and_salt(identity, [], None);
        none_salt.append(&tokens, &[]).unwrap();

        let mut empty_salt = PrefixHistory::with_core_parameters_and_salt(identity, [], Some(""));
        empty_salt.append(&tokens, &[]).unwrap();

        let mut salt_a1 = PrefixHistory::with_core_parameters_and_salt(identity, [], Some("cold-1"));
        salt_a1.append(&tokens, &[]).unwrap();

        let mut salt_a2 = PrefixHistory::with_core_parameters_and_salt(identity, [], Some("cold-1"));
        salt_a2.append(&tokens, &[]).unwrap();

        let mut salt_b = PrefixHistory::with_core_parameters_and_salt(identity, [], Some("cold-2"));
        salt_b.append(&tokens, &[]).unwrap();

        assert_eq!(unsalted.aligned_boundaries(), none_salt.aligned_boundaries());
        assert_eq!(unsalted.aligned_boundaries(), empty_salt.aligned_boundaries());
        assert_eq!(salt_a1.aligned_boundaries(), salt_a2.aligned_boundaries());
        assert_ne!(unsalted.aligned_boundaries()[0], salt_a1.aligned_boundaries()[0]);
        assert_ne!(salt_a1.aligned_boundaries()[0], salt_b.aligned_boundaries()[0]);
        assert_ne!(
            salt_a1.key_at(HASH_BLOCK_TOKENS as u64),
            salt_b.key_at(HASH_BLOCK_TOKENS as u64)
        );
        assert_ne!(
            unsalted.key_at(HASH_BLOCK_TOKENS as u64),
            salt_a1.key_at(HASH_BLOCK_TOKENS as u64)
        );
    }
}
