/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::{Error, ExecutionError, Result};

pub const MAX_READINESS_INTERVALS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadinessIntervals {
    pub(crate) intervals: [[u64; 2]; MAX_READINESS_INTERVALS],
    pub(crate) len: usize,
    pub(crate) grammar_wait_ns: u64,
}

impl Default for ReadinessIntervals {
    fn default() -> Self {
        Self {
            intervals: [[0; 2]; MAX_READINESS_INTERVALS],
            len: 0,
            grammar_wait_ns: 0,
        }
    }
}

impl ReadinessIntervals {
    pub(crate) fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.is_empty() || bytes.len() % 24 != 0 || bytes.len() / 24 > MAX_READINESS_INTERVALS {
            return Err(invalid("invalid readiness timestamp extent"));
        }
        let mut result = Self {
            len: bytes.len() / 24,
            ..Self::default()
        };
        for (output, sample) in result.intervals.iter_mut().zip(bytes.chunks_exact(24)) {
            let mut values = sample
                .chunks_exact(8)
                .map(|value| u64::from_ne_bytes(value.try_into().unwrap()));
            let (before, ready, finished) = (
                values.next().unwrap(),
                values.next().unwrap(),
                values.next().unwrap(),
            );
            if before == 0 || before > ready || ready > finished {
                return Err(invalid("readiness timestamps must be positive and ordered"));
            }
            *output = [finished - before, finished - ready];
        }
        Ok(result)
    }

    pub(crate) fn decode_grammar_only(bytes: &[u8]) -> Result<Self> {
        let single = Self::decode(bytes)?;
        if single.len != 1 {
            return Err(invalid("grammar readiness expects a single interval"));
        }
        Ok(Self {
            grammar_wait_ns: single.embedding_wait_ns(),
            ..Self::default()
        })
    }

    pub(crate) fn with_grammar_wait(mut self, grammar_wait_ns: u64) -> Self {
        self.grammar_wait_ns = grammar_wait_ns;
        self
    }

    pub(crate) fn merge(&mut self, peer: Self) -> Result<()> {
        if self.len != peer.len {
            return Err(invalid("rank readiness interval counts differ"));
        }
        for (local, remote) in self.intervals[..self.len]
            .iter_mut()
            .zip(&peer.intervals[..peer.len])
        {
            local[0] = local[0].min(remote[0]);
            local[1] = local[1].min(remote[1]);
        }
        self.grammar_wait_ns = self.grammar_wait_ns.max(peer.grammar_wait_ns);
        Ok(())
    }

    pub fn embedding_wait_ns(&self) -> u64 {
        // With a shared barrier endpoint E, min(E - arrival) - min(E - ready)
        // is max(ready) - max(arrival). Rank-local clocks cancel in each span.
        self.intervals[..self.len]
            .iter()
            .fold(0u64, |total, pair| {
                total.saturating_add(pair[0].saturating_sub(pair[1]))
            })
    }

    pub fn grammar_wait_ns(&self) -> u64 {
        self.grammar_wait_ns
    }

    pub fn wait_ns(&self) -> u64 {
        self.embedding_wait_ns().saturating_add(self.grammar_wait_ns)
    }
}

fn invalid(message: &str) -> Error {
    Error::execution(ExecutionError::Completion, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(values: &[[u64; 3]]) -> ReadinessIntervals {
        let bytes = values.iter().flatten().flat_map(|value| value.to_ne_bytes()).collect::<Vec<_>>();
        ReadinessIntervals::decode(&bytes).unwrap()
    }

    #[test]
    fn collective_wait_propagation_is_removed_without_comparing_rank_clocks() {
        // Rank clocks have independent offsets; both barriers complete at the same physical instant.
        let mut first = sample(&[[100, 110, 111]]);
        let second = sample(&[[1002, 1008, 1011]]);
        assert_eq!(first.wait_ns(), 10);
        assert_eq!(second.wait_ns(), 6);
        first.merge(second).unwrap();
        assert_eq!(first.wait_ns(), 8);
    }

    #[test]
    fn delivery_overlapped_by_peer_computation_is_not_charged_as_a_group_stall() {
        let mut first = sample(&[[100, 110, 121]]);
        first.merge(sample(&[[1020, 1020, 1021]])).unwrap();
        assert_eq!(first.wait_ns(), 0);
    }

    #[test]
    fn independent_delivery_intervals_accumulate_after_rank_aggregation() {
        let mut first = sample(&[[100, 110, 111], [200, 200, 207]]);
        first.merge(sample(&[[1002, 1008, 1011], [1202, 1206, 1207]])).unwrap();
        assert_eq!(first.wait_ns(), 12);
    }

    #[test]
    fn malformed_samples_and_rank_catalog_mismatches_are_rejected() {
        assert!(ReadinessIntervals::decode(&[]).is_err());
        assert!(ReadinessIntervals::decode(&[0; 24]).is_err());
        let mut first = sample(&[[100, 101, 102]]);
        assert!(first.merge(sample(&[[100, 101, 102], [200, 201, 202]])).is_err());
    }

    #[test]
    fn grammar_readiness_wait_decodes_separately_and_merges_with_embedding_wait() {
        let grammar_bytes: Vec<u8> = [500u64, 535, 540]
            .into_iter()
            .flat_map(u64::to_ne_bytes)
            .collect();
        let grammar_only = ReadinessIntervals::decode_grammar_only(&grammar_bytes).unwrap();
        assert_eq!(grammar_only.embedding_wait_ns(), 0);
        assert_eq!(grammar_only.grammar_wait_ns(), 35);
        assert_eq!(grammar_only.wait_ns(), 35);

        let mut combined = sample(&[[100, 112, 115]]).with_grammar_wait(40);
        assert_eq!(combined.embedding_wait_ns(), 12);
        assert_eq!(combined.grammar_wait_ns(), 40);
        assert_eq!(combined.wait_ns(), 52);

        let peer = sample(&[[1004, 1008, 1015]]).with_grammar_wait(25);
        combined.merge(peer).unwrap();
        assert_eq!(combined.embedding_wait_ns(), 8);
        assert_eq!(combined.grammar_wait_ns(), 40);
        assert_eq!(combined.wait_ns(), 48);

        // Two intervals passed to decode_grammar_only must be rejected.
        let two_bytes: Vec<u8> = [10u64, 11, 12, 20, 21, 22]
            .into_iter()
            .flat_map(u64::to_ne_bytes)
            .collect();
        assert!(ReadinessIntervals::decode_grammar_only(&two_bytes).is_err());
    }
}
