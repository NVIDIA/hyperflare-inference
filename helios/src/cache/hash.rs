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

const PREFIX_BLOCK_DOMAIN: &[u8; 22] = b"flare-prefix-block-v1\0";

#[inline]
fn update_tokens_le(hash: &mut Blake2b<U16>, tokens: &[u32]) {
    let mut buf = [0u8; HASH_BLOCK_TOKENS * 4];
    for chunk in tokens.chunks(HASH_BLOCK_TOKENS) {
        for (dst, &token) in buf.chunks_exact_mut(4).zip(chunk) {
            dst.copy_from_slice(&token.to_le_bytes());
        }
        hash.update(&buf[..chunk.len() * 4]);
    }
}

#[inline]
fn prefix_block_base_hasher(identity: [u8; 32]) -> Blake2b<U16> {
    let mut hash = Blake2b::<U16>::new();
    hash.update(PREFIX_BLOCK_DOMAIN);
    hash.update(identity);
    hash
}

#[inline]
fn finalize_prefix_block(
    base_hash: &Blake2b<U16>,
    parent: PrefixKey,
    tokens: &[u32],
    events: &[ConditioningEvent],
) -> PrefixKey {
    debug_assert_eq!(tokens.len(), HASH_BLOCK_TOKENS);
    let consumed_tokens = parent.consumed_tokens + HASH_BLOCK_TOKENS as u64;
    let mut hash = base_hash.clone();
    let mut header = [0u8; 24];
    header[..16].copy_from_slice(&parent.digest);
    header[16..24].copy_from_slice(&consumed_tokens.to_le_bytes());
    hash.update(header);
    update_tokens_le(&mut hash, tokens);
    if events.is_empty() {
        hash.update([0u8; 8]);
    } else {
        hash.update((events.len() as u64).to_le_bytes());
        for event in events {
            hash.update(event.position.to_le_bytes());
            hash.update(event.identity);
        }
    }
    PrefixKey {
        consumed_tokens,
        digest: hash.finalize().into(),
    }
}

/// Incremental token and conditioning identity for a single model/recipe.
/// Hash blocks contain 64 tokens independently of physical cache page geometry.
///
/// Events belong to token positions in the appended segment. Events at the same
/// position retain caller order. A boundary at N contains positions less than N;
/// appending conditioning at N cannot change that boundary's digest.
#[derive(Clone, Debug)]
pub struct PrefixHistory {
    identity: [u8; 32],
    boundaries: Vec<PrefixKey>,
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
            boundaries: vec![PrefixKey {
                consumed_tokens: 0,
                digest: hash.finalize().into(),
            }],
            tokens: Vec::new(),
            events: Vec::new(),
        }
    }

    pub fn identity(&self) -> [u8; 32] {
        self.identity
    }

    pub fn token_count(&self) -> u64 {
        self.tokens.len() as u64
    }

    pub fn key_at(&self, consumed_tokens: u64) -> Option<PrefixKey> {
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
        update_tokens_le(&mut hash, &self.tokens[start..end]);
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
        &self.boundaries[1..]
    }

    /// Digest of the aligned boundary at or below `consumed_tokens`, which keys
    /// every endpoint inside that hash block in host-store buckets.
    pub fn bucket_at(&self, consumed_tokens: u64) -> Option<[u8; 16]> {
        let aligned = consumed_tokens - consumed_tokens % HASH_BLOCK_TOKENS as u64;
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
        let already_hashed = self.boundaries.len() - 1;
        let target_blocks = self.tokens.len() / HASH_BLOCK_TOKENS;
        if target_blocks > already_hashed {
            self.boundaries.reserve(target_blocks - already_hashed);
            let base_hash = prefix_block_base_hasher(self.identity);
            let mut parent = *self.boundaries.last().unwrap();
            let mut event_index = if self.events.is_empty() || already_hashed == 0 {
                0
            } else {
                let start_pos = (already_hashed * HASH_BLOCK_TOKENS) as u64;
                self.events.partition_point(|e| e.position < start_pos)
            };
            for block_idx in already_hashed..target_blocks {
                let tok_start = block_idx * HASH_BLOCK_TOKENS;
                let block_end_pos = ((block_idx + 1) * HASH_BLOCK_TOKENS) as u64;
                let ev_start = event_index;
                while event_index < self.events.len()
                    && self.events[event_index].position < block_end_pos
                {
                    event_index += 1;
                }
                let boundary = finalize_prefix_block(
                    &base_hash,
                    parent,
                    &self.tokens[tok_start..tok_start + HASH_BLOCK_TOKENS],
                    &self.events[ev_start..event_index],
                );
                self.boundaries.push(boundary);
                parent = boundary;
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

    fn reference_prefix_block(
        identity: [u8; 32],
        parent: PrefixKey,
        tokens: &[u32],
        events: &[ConditioningEvent],
    ) -> PrefixKey {
        assert_eq!(tokens.len(), HASH_BLOCK_TOKENS);
        let consumed_tokens = parent.consumed_tokens + HASH_BLOCK_TOKENS as u64;
        let mut hash = Blake2b::<U16>::new();
        hash.update(b"flare-prefix-block-v1\0");
        hash.update(identity);
        hash.update(parent.digest);
        hash.update(consumed_tokens.to_le_bytes());
        for token in tokens {
            hash.update(token.to_le_bytes());
        }
        hash.update((events.len() as u64).to_le_bytes());
        for event in events {
            hash.update(event.position.to_le_bytes());
            hash.update(event.identity);
        }
        PrefixKey {
            consumed_tokens,
            digest: hash.finalize().into(),
        }
    }

    fn reference_prefix_tail(
        identity: [u8; 32],
        parent: PrefixKey,
        consumed_tokens: u64,
        tokens: &[u32],
        events: &[ConditioningEvent],
    ) -> PrefixKey {
        let mut hash = Blake2b::<U16>::new();
        hash.update(b"flare-prefix-tail-v1\0");
        hash.update(identity);
        hash.update(parent.digest);
        hash.update(consumed_tokens.to_le_bytes());
        for token in tokens {
            hash.update(token.to_le_bytes());
        }
        hash.update((events.len() as u64).to_le_bytes());
        for event in events {
            hash.update(event.position.to_le_bytes());
            hash.update(event.identity);
        }
        PrefixKey {
            consumed_tokens,
            digest: hash.finalize().into(),
        }
    }

    #[test]
    fn preseeded_hasher_and_batched_tokens_bit_exact_with_reference() {
        let identity: [u8; 32] =
            std::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(11));
        let num_blocks = 2048;
        let total_tokens = num_blocks * HASH_BLOCK_TOKENS + 19;
        let tokens: Vec<u32> = (0..total_tokens)
            .map(|i| ((i as u32).wrapping_mul(2654435761)) ^ 0xA5A5_5A5A)
            .collect();

        let mut history = PrefixHistory::new(identity);
        history.append(&tokens, &[]).unwrap();

        let mut parent = history.key_at(0).unwrap();
        let aligned = history.aligned_boundaries();
        assert_eq!(aligned.len(), num_blocks);
        for (block_idx, &actual) in aligned.iter().enumerate() {
            let start = block_idx * HASH_BLOCK_TOKENS;
            let expected = reference_prefix_block(
                identity,
                parent,
                &tokens[start..start + HASH_BLOCK_TOKENS],
                &[],
            );
            assert_eq!(
                actual, expected,
                "block {block_idx} digest diverged from reference Blake2b<U16>"
            );
            parent = expected;
        }
        let expected_tail = reference_prefix_tail(
            identity,
            parent,
            total_tokens as u64,
            &tokens[num_blocks * HASH_BLOCK_TOKENS..],
            &[],
        );
        assert_eq!(history.key_at(total_tokens as u64), Some(expected_tail));

        let events = vec![
            ConditioningEvent {
                position: 0,
                identity: [0x11; 32],
            },
            ConditioningEvent {
                position: 64,
                identity: [0x22; 32],
            },
            ConditioningEvent {
                position: 64,
                identity: [0x23; 32],
            },
            ConditioningEvent {
                position: 191,
                identity: [0x33; 32],
            },
            ConditioningEvent {
                position: 325,
                identity: [0x44; 32],
            },
        ];
        let mut whole = PrefixHistory::new(identity);
        whole.append(&tokens[..330], &events).unwrap();

        let mut piecewise = PrefixHistory::new(identity);
        piecewise.append(&tokens[..17], &events[..1]).unwrap();
        piecewise.append(&tokens[17..135], &events[1..3]).unwrap();
        piecewise.append(&tokens[135..200], &events[3..4]).unwrap();
        piecewise.append(&tokens[200..330], &events[4..]).unwrap();
        assert_eq!(piecewise.aligned_boundaries(), whole.aligned_boundaries());
        assert_eq!(piecewise.key_at(320), whole.key_at(320));
        assert_eq!(piecewise.key_at(330), whole.key_at(330));
    }
}
