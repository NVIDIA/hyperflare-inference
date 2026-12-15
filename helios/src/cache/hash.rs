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
#[derive(Clone, Debug)]
pub struct PrefixHistory {
    identity: [u8; 32],
    root: PrefixKey,
    anchor: Option<PrefixKey>,
    // Consecutive aligned keys starting at the block containing the anchor, or zero.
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
        let root = PrefixKey {
            consumed_tokens: 0,
            digest: hash.finalize().into(),
        };
        Self {
            identity,
            root,
            anchor: None,
            boundaries: vec![root],
            tokens: Vec::new(),
            events: Vec::new(),
        }
    }

    #[cfg(test)]
    fn from_continuation(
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
    #[cfg(test)]
    pub fn from_continuation_with_core_parameters<'a>(
        identity: [u8; 32],
        parameters: impl IntoIterator<Item = (&'a str, f32)>,
        anchor_key: PrefixKey,
        anchor_bucket: [u8; 16],
    ) -> Result<Self> {
        Self::from_continuation_with_core_parameters_and_salt(
            identity,
            parameters,
            None,
            anchor_key,
            anchor_bucket,
        )
    }

    /// Construct a continuation-anchored prefix history with core parameters and `cache_salt`
    /// bound into the root key.
    pub fn from_continuation_with_core_parameters_and_salt<'a>(
        identity: [u8; 32],
        parameters: impl IntoIterator<Item = (&'a str, f32)>,
        cache_salt: Option<&str>,
        anchor_key: PrefixKey,
        anchor_bucket: [u8; 16],
    ) -> Result<Self> {
        if anchor_key.consumed_tokens == 0 {
            return Err("continuation anchor requires positive consumed_tokens".into());
        }
        let mut history = Self::with_core_parameters_and_salt(identity, parameters, cache_salt);
        let base = anchor_key.consumed_tokens;
        let aligned = base - base % HASH_BLOCK_TOKENS as u64;
        if (aligned == 0 && anchor_bucket != history.root.digest)
            || (aligned == base && anchor_bucket != anchor_key.digest)
        {
            return Err("continuation bucket does not match its prefix boundary".into());
        }
        history.anchor = Some(anchor_key);
        history.boundaries[0] = PrefixKey {
            consumed_tokens: aligned,
            digest: anchor_bucket,
        };
        Ok(history)
    }

    pub fn identity(&self) -> [u8; 32] {
        self.identity
    }

    fn offset(&self) -> u64 {
        self.anchor.map_or(0, |key| key.consumed_tokens)
    }

    pub fn token_count(&self) -> u64 {
        self.offset() + self.tokens.len() as u64
    }

    pub fn key_at(&self, consumed_tokens: u64) -> Option<PrefixKey> {
        if consumed_tokens == 0 {
            return Some(self.root);
        }
        if consumed_tokens == self.offset() {
            return self.anchor;
        }
        if consumed_tokens > self.token_count() {
            return None;
        }
        let distance = consumed_tokens.checked_sub(self.boundaries[0].consumed_tokens)?;
        let index = usize::try_from(distance / HASH_BLOCK_TOKENS as u64).ok()?;
        let boundary = *self.boundaries.get(index)?;
        if consumed_tokens == boundary.consumed_tokens {
            return Some(boundary);
        }
        if consumed_tokens < self.offset() {
            return None;
        }
        Some(self.hash_segment(boundary, consumed_tokens))
    }

    pub fn aligned_boundaries(&self) -> &[PrefixKey] {
        &self.boundaries[usize::from(self.boundaries[0].consumed_tokens == 0)..]
    }

    /// Digest of the aligned boundary at or below `consumed_tokens`, which keys
    /// every endpoint inside that hash block in host-store buckets.
    pub fn bucket_at(&self, consumed_tokens: u64) -> Option<[u8; 16]> {
        let aligned = consumed_tokens - consumed_tokens % HASH_BLOCK_TOKENS as u64;
        self.key_at(aligned).map(|key| key.digest)
    }

    /// Hash a complete block or a partial endpoint. Only the first block after an
    /// unaligned anchor lacks the original token bytes between the boundary and
    /// the anchor. Bind that segment to the exact anchor in a separate domain.
    fn hash_segment(&self, boundary: PrefixKey, end: u64) -> PrefixKey {
        let offset = self.offset();
        let partial_start = boundary.consumed_tokens < offset;
        let parent = if partial_start {
            self.anchor.unwrap()
        } else {
            boundary
        };
        let start = parent.consumed_tokens;
        let domain: &[u8] = match (partial_start, end.is_multiple_of(HASH_BLOCK_TOKENS as u64)) {
            (false, true) => b"flare-prefix-block-v1\0",
            (false, false) => b"flare-prefix-tail-v1\0",
            (true, true) => b"flare-prefix-cont-block-v1\0",
            (true, false) => b"flare-prefix-cont-tail-v1\0",
        };
        let mut hash = Blake2b::<U16>::new();
        hash.update(domain);
        hash.update(self.identity);
        hash.update(parent.digest);
        if partial_start {
            hash.update(start.to_le_bytes());
        }
        hash.update(end.to_le_bytes());
        for token in &self.tokens[(start - offset) as usize..(end - offset) as usize] {
            hash.update(token.to_le_bytes());
        }
        let first = self.events.partition_point(|e| e.position < start);
        let last = self.events.partition_point(|e| e.position < end);
        hash.update(((last - first) as u64).to_le_bytes());
        for event in &self.events[first..last] {
            hash.update(event.position.to_le_bytes());
            hash.update(event.identity);
        }
        PrefixKey {
            consumed_tokens: end,
            digest: hash.finalize().into(),
        }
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
        let block = HASH_BLOCK_TOKENS as u64;
        for index in start / block + 1..=end / block {
            let parent = *self.boundaries.last().unwrap();
            self.boundaries.push(self.hash_segment(parent, index * block));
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
        self.anchor.map(|key| key.consumed_tokens)
    }
}

#[cfg(test)]
mod continuation_hash_tests {
    use super::*;

    #[test]
    fn continuation_rejects_a_bucket_contradicting_the_root_or_aligned_anchor() {
        let identity = [2; 32];
        let mut full = PrefixHistory::new(identity);
        full.append(&[7; HASH_BLOCK_TOKENS], &[]).unwrap();
        for end in [1, HASH_BLOCK_TOKENS as u64] {
            let mut bucket = full.bucket_at(end).unwrap();
            bucket[0] ^= 1;
            assert!(PrefixHistory::from_continuation(identity, full.key_at(end).unwrap(), bucket).is_err());
        }
    }

    #[test]
    fn continuation_preserves_aligned_keys_and_separates_unaligned_extensions() {
        let identity = [0x42; 32];
        let block = HASH_BLOCK_TOKENS as u64;
        let full_tokens: Vec<u32> = (10..(10 + HASH_BLOCK_TOKENS * 2 + 16) as u32).collect();
        let mut full = PrefixHistory::new(identity);
        full.append(&full_tokens, &[]).unwrap();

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

        let unaligned_pos = block + 13;
        let unaligned_key = full.key_at(unaligned_pos).unwrap();
        let unaligned_bucket = full.bucket_at(unaligned_pos).unwrap();
        let mut cont_u1 =
            PrefixHistory::from_continuation(identity, unaligned_key, unaligned_bucket).unwrap();
        let mut cont_u2 =
            PrefixHistory::from_continuation(identity, unaligned_key, unaligned_bucket).unwrap();
        assert_eq!(cont_u1.key_at(0), full.key_at(0));
        assert_eq!(cont_u1.key_at(block), full.key_at(block));
        assert_eq!(cont_u1.key_at(unaligned_pos - 1), None);
        let delta = &full_tokens[unaligned_pos as usize..];
        cont_u1.append(delta, &[]).unwrap();
        cont_u2.append(delta, &[]).unwrap();
        for pos in [unaligned_pos + 1, 2 * block, 2 * block + 1] {
            let key = cont_u1.key_at(pos).unwrap();
            assert_ne!(Some(key), full.key_at(pos));
            assert_eq!(Some(key), cont_u2.key_at(pos));
            assert_eq!(cont_u1.bucket_at(pos), cont_u2.bucket_at(pos));
        }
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

    #[test]
    fn from_continuation_salted_short_anchor_enforces_salt() {
        let id = [7u8; 32];
        let mut h = PrefixHistory::with_core_parameters_and_salt(
            id,
            std::iter::empty::<(&str, f32)>(),
            Some("tenant-a"),
        );
        h.append(&[1u32; 16], &[]).unwrap();
        let key = h.key_at(16).unwrap();
        let bucket = h.bucket_at(16).unwrap();
        assert!(PrefixHistory::from_continuation_with_core_parameters_and_salt(
            id,
            std::iter::empty::<(&str, f32)>(),
            Some("tenant-a"),
            key,
            bucket,
        )
        .is_ok());
        assert!(PrefixHistory::from_continuation_with_core_parameters_and_salt(
            id,
            std::iter::empty::<(&str, f32)>(),
            Some("tenant-b"),
            key,
            bucket,
        )
        .is_err());
        assert!(PrefixHistory::from_continuation_with_core_parameters_and_salt(
            id,
            std::iter::empty::<(&str, f32)>(),
            None,
            key,
            bucket,
        )
        .is_err());
    }
}
