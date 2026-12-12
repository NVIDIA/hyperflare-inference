/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Request-local suffix proposals compared with completed target output.
//! The index borrows token IDs from the request, never from another draft.

use super::{LiveRequest, RequestPhase, Result};
use std::ops::Range;

const ANCHOR: usize = 3;
const MAX_WINDOW: usize = 65_536;
const MAX_SEARCH: usize = 16;
const MAX_DEPTH: usize = 64;

/// Shadow measurements, not the captured graph's acceptance counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuffixObservation<'a> {
    /// Unverified continuation after the pending token. Never deliver these IDs.
    pub draft: &'a [u32],
    /// Cumulative draft positions equal to completed output before the first difference.
    pub matched: u64,
    /// Number of drafts with an observed first difference.
    pub divergences: u64,
}

impl LiveRequest {
    pub fn suffix_observation(&self) -> Option<SuffixObservation<'_>> {
        let probe = self.suffix_probe.as_ref()?;
        let draft = if self.phase == RequestPhase::Decode
            && !self.grammar_constrained
            && !self.paused_for_park
            && self.pending == 0
        {
            &self.tokens[probe.draft.clone()]
        } else {
            &[]
        };
        Some(SuffixObservation {
            draft,
            matched: probe.matched,
            divergences: probe.divergences,
        })
    }
}

// Both links are absolute continuation offsets. Zero denotes an empty chain.
// Heads are addressed by hash, predecessors by offset modulo the window.
#[derive(Clone, Copy, Default)]
struct Entry {
    head: usize,
    previous: usize,
}

pub(super) struct SuffixProbe {
    entries: Box<[Entry]>,
    max_drafts: usize,
    draft: Range<usize>,
    prefix: usize,
    match_ema: f64,
    matched: u64,
    divergences: u64,
}

impl SuffixProbe {
    pub(super) fn new(history: &[u32], window: usize, max_drafts: usize) -> Result<Self> {
        if !(ANCHOR + 1..=MAX_WINDOW).contains(&window) {
            return Err("suffix history window must contain 4 through 65536 tokens".into());
        }
        let mut probe = Self {
            entries: vec![Entry::default(); window].into_boxed_slice(),
            max_drafts,
            draft: 0..0,
            prefix: 0,
            match_ema: 0.5,
            matched: 0,
            divergences: 0,
        };
        probe.index(history, history.len().saturating_sub(window) + ANCHOR);
        Ok(probe)
    }

    fn bucket(&self, history: &[u32], end: usize) -> usize {
        let hash = history[end - ANCHOR..end].iter().fold(0u32, |hash, token| {
            (hash ^ token).wrapping_mul(0x9e37_79b1).rotate_left(13)
        });
        hash as usize % self.entries.len()
    }

    fn index(&mut self, history: &[u32], from: usize) {
        let window = self.entries.len();
        for end in from.max(ANCHOR)..history.len() {
            let bucket = self.bucket(history, end);
            let previous = std::mem::replace(&mut self.entries[bucket].head, end);
            self.entries[end % window].previous = previous;
        }
    }

    fn propose(&self, history: &[u32], limit: usize) -> Range<usize> {
        let n = history.len();
        if limit == 0 || n <= ANCHOR {
            return 0..0;
        }
        let first = n.saturating_sub(self.entries.len());
        let mut end = self.entries[self.bucket(history, n)].head;
        let mut best = 0;
        let mut depth = ANCHOR - 1;
        for _ in 0..MAX_SEARCH {
            // A wrapped predecessor is already outside the window. Never follow it.
            if end < first + ANCHOR {
                break;
            }
            let length = history[first..end]
                .iter()
                .rev()
                .zip(history.iter().rev())
                .take(MAX_DEPTH)
                .take_while(|(a, b)| a == b)
                .count();
            if length > depth {
                depth = length;
                best = end;
                if depth == MAX_DEPTH {
                    break;
                }
            }
            end = self.entries[end % self.entries.len()].previous;
        }
        if best == 0 {
            return 0..0;
        }
        let cap = depth.min(limit).min(self.max_drafts).min(n - best);
        let count = (cap as f64 * self.match_ema).ceil() as usize;
        best..best + count.max(1)
    }

    /// Compare only a draft made before this burst. A short matching burst leaves
    /// its suffix unresolved; a mismatch rules out every longer prefix.
    pub(super) fn observe(
        &mut self,
        history: &[u32],
        emitted: usize,
        remaining: usize,
        constrained: bool,
    ) {
        let start = history.len() - emitted;
        self.index(history, start);
        if constrained {
            self.draft = 0..0;
            self.prefix = 0;
            return;
        }
        let matched = history[self.draft.clone()]
            .iter()
            .zip(&history[start..])
            .take_while(|(a, b)| a == b)
            .count();
        self.matched += matched as u64;
        self.prefix += matched;
        self.draft.start += matched;
        if !self.draft.is_empty() && matched == emitted {
            return;
        }
        let diverged = !self.draft.is_empty();
        self.divergences += u64::from(diverged);
        let offered = self.prefix + self.draft.len();
        if offered != 0 {
            let survival = self.prefix as f64 / offered as f64;
            self.match_ema += (survival - self.match_ema) * 0.25;
        }
        self.prefix = 0;
        self.draft = self.propose(history, remaining.saturating_sub(1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::hint::black_box;
    use std::time::Instant;

    #[test]
    fn bounded_index_matches_exhaustive_search_across_wraps_and_collisions() {
        // A window no larger than the search bound covers even a single bucket.
        for window in 4..=MAX_SEARCH {
            let mut history = vec![u32::MAX; 37];
            let mut probe = SuffixProbe::new(&history, window, 8).unwrap();
            let mut seed = 71u32;
            for _ in 0..1024 {
                let n = history.len();
                let first = n - window;
                let mut expected = 0..0;
                for depth in 3..window {
                    let Some(pos) = history[first..n - 1]
                        .windows(depth)
                        .rposition(|span| span == &history[n - depth..])
                    else {
                        break;
                    };
                    let start = first + pos + depth;
                    let cap = depth.min(8).min(n - start);
                    expected = start..start + cap.div_ceil(2);
                }
                assert_eq!(probe.propose(&history, 8), expected);
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                history.push([0, 1, 0, u32::MAX][(seed >> 30) as usize]);
                probe.index(&history, n);
            }
        }
    }

    #[test]
    fn depth_budget_and_observed_prefix_control_draft_length() {
        let mut lengths = Vec::new();
        for matches in 0..=4 {
            let mut history: Vec<_> = (1..=16).chain(1..=7).collect();
            let mut probe = SuffixProbe::new(&history, 64, 8).unwrap();
            history.push(8);
            probe.observe(&history, 1, 50, false);
            assert_eq!(&history[probe.draft.clone()], &[9, 10, 11, 12]);
            assert!(probe.propose(&history, 0).is_empty());
            assert_eq!(probe.propose(&history, 1).len(), 1);
            let start = history.len();
            history.extend(9..=12);
            if matches < 4 {
                history[start + matches] = 99;
            }
            history.extend(0..=8);
            probe.observe(&history, history.len() - start, 20, false);
            assert_eq!(probe.matched, matches as u64);
            assert_eq!(probe.divergences, u64::from(matches < 4));
            lengths.push(probe.draft.len());
        }
        assert_eq!(lengths, [3, 4, 4, 5, 5]);
    }

    #[test]
    fn partial_bursts_wait_for_evidence_and_grammar_censors_the_tail() {
        let mut history: Vec<_> = (1..=16).chain(1..=7).collect();
        let mut probe = SuffixProbe::new(&history, 64, 8).unwrap();
        history.push(8);
        probe.observe(&history, 1, 16, false);
        history.push(9);
        probe.observe(&history, 1, 15, false);
        assert_eq!(&history[probe.draft.clone()], &[10, 11, 12]);
        let prior = probe.match_ema;
        history.push(20);
        probe.observe(&history, 1, 14, true);
        assert!(probe.draft.is_empty());
        assert_eq!((probe.matched, probe.divergences), (1, 0));
        assert_eq!(probe.match_ema, prior);
    }

    // Shared lexical IDs keep this replay independent of model tokenizer assets.
    fn coding_transcript() -> (Vec<u32>, Vec<u32>) {
        let prompt = r#"user: Rename load_config to read_config. Preserve error handling.
assistant: {"name":"read_file","arguments":{"path":"settings.rs"}}
tool: use std::io;
use std::path::Path;

pub fn load_config(path: &Path) -> io::Result<Config> {
    let contents = std::fs::read_to_string(path)?;
    serde_json::from_str(&contents).map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))
}

#[test]
fn missing_config() {
    let err = load_config(Path::new("missing.json")).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::NotFound);
}
assistant: "#;
        let output = r#"{"name":"write_file","arguments":{"path":"settings.rs"}}
```rust
use std::io;
use std::path::Path;

pub fn read_config(path: &Path) -> io::Result<Config> {
    let contents = std::fs::read_to_string(path)?;
    serde_json::from_str(&contents).map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))
}

#[test]
fn missing_config() {
    let err = read_config(Path::new("missing.json")).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::NotFound);
}
```"#;
        let mut vocabulary = HashMap::new();
        let mut encode = |text: &'static str| {
            text.split_inclusive(|c: char| !c.is_alphanumeric() && c != '_')
                .map(|word| {
                    let next = vocabulary.len() as u32;
                    *vocabulary.entry(word).or_insert(next)
                })
                .collect()
        };
        (encode(prompt), encode(output))
    }

    #[test]
    fn coding_edit_matches_repeated_spans_but_not_changed_identifiers() {
        let (mut history, output) = coding_transcript();
        let mut probe = SuffixProbe::new(&history, 512, 8).unwrap();
        let mut proposed = 0;
        let mut longest = 0;
        for (i, &token) in output.iter().enumerate() {
            history.push(token);
            let previous = probe.draft.len();
            probe.observe(&history, 1, output.len() - i - 1, false);
            if probe.prefix == 0 {
                proposed += probe.draft.len();
                longest = longest.max(probe.draft.len());
            } else {
                assert_eq!(probe.draft.len(), previous - 1);
            }
        }
        eprintln!(
            "coding edit: output={}, proposed={proposed}, matched={}, divergences={}",
            output.len(),
            probe.matched,
            probe.divergences
        );
        assert!((4..=8).contains(&longest));
        assert!(probe.divergences > 0);
        assert!(probe.matched as usize > output.len() / 2);
        assert!((probe.matched as usize) < proposed);
    }

    #[test]
    #[ignore = "CPU timing for the bounded index and suffix lookup"]
    fn suffix_cpu_timing() {
        let (prompt, output) = coding_transcript();
        let mut history = prompt.repeat(128);
        let start = history.len();
        history.extend(output.repeat(256));
        let mut probe = SuffixProbe::new(&history[..start], 8192, 8).unwrap();
        let entries = probe.entries.as_ptr();
        let begin = Instant::now();
        let mut proposed = 0;
        for n in start + 1..=history.len() {
            probe.index(&history[..n], n - 1);
            proposed += black_box(probe.propose(&history[..n], 8)).len();
        }
        let elapsed = begin.elapsed();
        let steps = history.len() - start;
        assert!(proposed > steps);
        assert_eq!(entries, probe.entries.as_ptr());
        eprintln!(
            "8192-token window: {steps} appends with lookup in {elapsed:?}, {:.1} ns/step",
            elapsed.as_nanos() as f64 / steps as f64
        );
    }
}
