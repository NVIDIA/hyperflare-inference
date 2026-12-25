/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Prefixes that admitted prompts share with earlier admitted prompts.
//!
//! A checkpoint exists only at an endpoint some request captured, so two prompts
//! that agree on a long prefix and then differ reuse nothing unless one of them
//! captures a checkpoint where they part. This index finds that token count at
//! admission from the chained 64-token block digests of `PrefixHistory`, without
//! retaining prompt tokens.

use std::collections::VecDeque;

use crate::cache::{HASH_BLOCK_TOKENS, PrefixHistory, PrefixKey};

/// Aligned block digests of the most recently admitted prompts.
///
/// A block digest chains every earlier block, so two prompts agree on block `n`
/// exactly when they agree on all tokens and conditioning before the end of that
/// block, and the agreeing blocks form a prefix of both digest sequences.
#[derive(Debug)]
pub(super) struct SharedPrefixIndex {
    /// Most prompts retained.
    prompt_capacity: usize,
    /// Most block digests retained across all prompts.
    block_capacity: usize,
    blocks: usize,
    /// Oldest first.
    prompts: VecDeque<Vec<[u8; 16]>>,
    /// The prompt the most recent `record` replaced, restored if `forget` removes the
    /// prompt that replaced it.
    replaced: Option<Vec<[u8; 16]>>,
}

impl SharedPrefixIndex {
    /// Retains at most `prompt_capacity` prompts covering at most `token_capacity`
    /// tokens together. A cache can hold one checkpoint per snapshot and no more
    /// tokens than its pages, so its snapshot count and page tokens bound both.
    pub(super) fn new(prompt_capacity: usize, token_capacity: usize) -> Self {
        Self {
            prompt_capacity,
            block_capacity: token_capacity / HASH_BLOCK_TOKENS,
            blocks: 0,
            prompts: VecDeque::new(),
            replaced: None,
        }
    }

    fn shared_blocks(recorded: &[[u8; 16]], keys: &[PrefixKey]) -> usize {
        let (mut agree, mut differ) = (0, recorded.len().min(keys.len()));
        // Most recorded prompts are unrelated and differ in the first block.
        if differ == 0 || recorded[0] != keys[0].digest {
            return 0;
        }
        while agree < differ {
            let middle = agree + (differ - agree) / 2;
            if recorded[middle] == keys[middle].digest {
                agree = middle + 1;
            } else {
                differ = middle;
            }
        }
        agree
    }

    /// Whether `keys` starts with every block of `recorded`. Digests chain, so the last
    /// recorded block decides.
    fn extends(recorded: &[[u8; 16]], keys: &[PrefixKey]) -> bool {
        recorded
            .len()
            .checked_sub(1)
            .and_then(|last| keys.get(last))
            .is_some_and(|key| recorded.last() == Some(&key.digest))
    }

    /// Tokens of `history`, in whole hash blocks, that equal the start of a recorded prompt.
    pub(super) fn shared_tokens(&self, history: &PrefixHistory) -> usize {
        let keys = history.aligned_boundaries();
        self.prompts
            .iter()
            .map(|recorded| Self::shared_blocks(recorded, keys))
            .max()
            .unwrap_or(0)
            * HASH_BLOCK_TOKENS
    }

    /// Records `history` as the most recent prompt. A recorded prompt that `history`
    /// extends is replaced, since every prefix it shares with a later prompt is also
    /// shared by `history`; a conversation therefore occupies one entry.
    /// The oldest prompts are dropped to stay within both capacities, and a prompt
    /// longer than the token capacity is not recorded.
    pub(super) fn record(&mut self, history: &PrefixHistory) {
        let keys = history.aligned_boundaries();
        self.replaced = None;
        if keys.is_empty() || keys.len() > self.block_capacity || self.prompt_capacity == 0 {
            return;
        }
        if let Some(index) = self
            .prompts
            .iter()
            .position(|recorded| Self::extends(recorded, keys))
        {
            self.replaced = self.prompts.remove(index);
            self.blocks -= self.replaced.as_ref().map_or(0, Vec::len);
        }
        while self.prompts.len() == self.prompt_capacity
            || self.blocks + keys.len() > self.block_capacity
        {
            self.blocks -= self
                .prompts
                .pop_front()
                .map_or(0, |recorded| recorded.len());
        }
        self.blocks += keys.len();
        self.prompts
            .push_back(keys.iter().map(|key| key.digest).collect());
    }

    /// Removes the most recent recorded prompt equal to `history`, if any. When it is the
    /// prompt the latest `record` added, the prompt that record replaced is restored; it
    /// fits, because the prompt it extended was at least as long.
    pub(super) fn forget(&mut self, history: &PrefixHistory) {
        let keys = history.aligned_boundaries();
        if let Some(index) = self
            .prompts
            .iter()
            .rposition(|recorded| recorded.len() == keys.len() && Self::extends(recorded, keys))
        {
            let latest = index + 1 == self.prompts.len();
            self.blocks -= self
                .prompts
                .remove(index)
                .map_or(0, |recorded| recorded.len());
            if latest && let Some(replaced) = self.replaced.take() {
                self.blocks += replaced.len();
                self.prompts.push_back(replaced);
            }
        }
    }

    /// Drops every recorded prompt.
    pub(super) fn clear(&mut self) {
        self.prompts.clear();
        self.blocks = 0;
        self.replaced = None;
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.prompts.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn history(tokens: impl IntoIterator<Item = u32>) -> PrefixHistory {
        let mut history = PrefixHistory::new([7; 32]);
        history
            .append(&tokens.into_iter().collect::<Vec<_>>(), &[])
            .unwrap();
        history
    }

    #[test]
    fn shared_tokens_is_the_longest_whole_block_prefix_of_any_recorded_prompt() {
        let mut index = SharedPrefixIndex::new(4, 1 << 20);
        assert_eq!(index.shared_tokens(&history(0..1000)), 0);
        index.record(&history(0..1000));
        // Identical through token 1000: 15 whole blocks are recorded.
        assert_eq!(index.shared_tokens(&history(0..2000)), 960);
        // Differs at token 300: blocks 0..4 agree, block 4 does not.
        assert_eq!(
            index.shared_tokens(&history((0..300).chain(5000..6000))),
            256
        );
        // Differs inside the first block.
        assert_eq!(index.shared_tokens(&history(1..1000)), 0);
        index.record(&history((0..300).chain(5000..6000)));
        assert_eq!(
            index.shared_tokens(&history((0..300).chain(5000..5500).chain(1..9))),
            768
        );
    }

    #[test]
    fn conditioning_identity_ends_the_shared_prefix() {
        let mut index = SharedPrefixIndex::new(4, 1 << 20);
        index.record(&history(0..1000));
        let mut conditioned = PrefixHistory::new([7; 32]);
        conditioned
            .append(
                &(0..1000).collect::<Vec<_>>(),
                &[crate::cache::ConditioningEvent {
                    position: 200,
                    identity: [3; 32],
                }],
            )
            .unwrap();
        assert_eq!(index.shared_tokens(&conditioned), 192);
    }

    #[test]
    fn record_replaces_an_extended_prompt_and_drops_the_oldest_at_capacity() {
        let mut index = SharedPrefixIndex::new(2, 1 << 20);
        index.record(&history(0..640));
        index.record(&history(0..1280));
        assert_eq!(index.len(), 1);
        assert_eq!(index.shared_tokens(&history(0..2000)), 1280);
        index.record(&history(10_000..10_640));
        index.record(&history(20_000..20_640));
        assert_eq!(index.len(), 2);
        assert_eq!(index.shared_tokens(&history(0..2000)), 0);
        assert_eq!(index.shared_tokens(&history(10_000..11_000)), 640);
        // A prompt shorter than one hash block has no aligned digest to record.
        index.record(&history(30_000..30_010));
        assert_eq!(index.len(), 2);
        let mut disabled = SharedPrefixIndex::new(0, 1 << 20);
        disabled.record(&history(0..640));
        assert_eq!(disabled.shared_tokens(&history(0..640)), 0);
    }

    #[test]
    fn forget_removes_the_most_recent_equal_prompt() {
        let mut index = SharedPrefixIndex::new(4, 1 << 20);
        index.record(&history(0..640));
        index.record(&history(10_000..10_640));
        index.forget(&history(0..640));
        assert_eq!(index.len(), 1);
        assert_eq!(index.shared_tokens(&history(0..640)), 0);
        // A prompt that only shares a prefix with a recorded prompt removes nothing.
        index.forget(&history(10_000..10_320));
        assert_eq!(index.len(), 1);
        assert_eq!(index.shared_tokens(&history(10_000..11_000)), 640);
    }

    #[test]
    fn forget_restores_the_prompt_the_latest_record_replaced() {
        let mut index = SharedPrefixIndex::new(4, 1 << 20);
        index.record(&history(0..33_000));
        index.record(&history((0..33_000).chain(50_000..50_060)));
        assert_eq!(index.len(), 1);
        index.forget(&history((0..33_000).chain(50_000..50_060)));
        assert_eq!(index.len(), 1);
        assert_eq!(index.shared_tokens(&history(0..40_000)), 32_960);
        // Once a later prompt is recorded, forgetting an earlier one restores nothing.
        index.record(&history(0..34_000));
        index.record(&history(10_000..10_640));
        index.forget(&history(0..34_000));
        assert_eq!(index.len(), 1);
        assert_eq!(index.shared_tokens(&history(0..40_000)), 0);
        // Forgetting a prompt the latest record did not add restores nothing either.
        index.record(&history(0..640));
        index.record(&history(0..1280));
        index.forget(&history(10_000..10_640));
        assert_eq!(index.len(), 1);
        assert_eq!(index.shared_tokens(&history(0..640)), 640);
        assert_eq!(index.shared_tokens(&history(0..2000)), 1280);
    }

    #[test]
    fn clear_drops_every_recorded_prompt() {
        let mut index = SharedPrefixIndex::new(4, 1280);
        index.record(&history(0..640));
        index.record(&history(0..1280));
        index.clear();
        assert_eq!(index.len(), 0);
        assert_eq!(index.shared_tokens(&history(0..1280)), 0);
        // The full token capacity is available again, and nothing replaced is restored.
        index.record(&history(10_000..11_280));
        index.forget(&history(10_000..11_280));
        assert_eq!(index.len(), 0);
    }

    #[test]
    fn record_keeps_retained_blocks_within_the_token_capacity() {
        // Room for 20 blocks: two 10-block prompts fit, a third drops the oldest.
        let mut index = SharedPrefixIndex::new(8, 1280);
        index.record(&history(0..640));
        index.record(&history(10_000..10_640));
        index.record(&history(20_000..20_640));
        assert_eq!(index.len(), 2);
        assert_eq!(index.shared_tokens(&history(0..640)), 0);
        assert_eq!(index.shared_tokens(&history(10_000..10_640)), 640);
        // A 15-block prompt needs both remaining entries gone.
        index.record(&history(30_000..30_960));
        assert_eq!(index.len(), 1);
        assert_eq!(index.shared_tokens(&history(30_000..31_000)), 960);
        // A prompt beyond the whole capacity leaves the index unchanged.
        index.record(&history(40_000..42_000));
        assert_eq!(index.len(), 1);
        assert_eq!(index.shared_tokens(&history(40_000..42_000)), 0);
    }
}
