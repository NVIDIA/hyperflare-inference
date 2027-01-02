/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::{AdmissionError, Error, Result};
use std::collections::VecDeque;

const MAX_TOKEN_STOP_SEQUENCES: usize = 16;
const MAX_TOKEN_STOP_LEN: usize = 64;
const TOKEN_HELD_COMPACT_HEAD: usize = 64;

#[derive(Clone, Copy)]
struct TokenState {
    fail: u16,
    depth: u16,
    /// Longest stop sequence matching a suffix ending at this state
    /// (propagated along failure links); zero means no stop matches here.
    match_len: u16,
    edge_len: u8,
    single_token: u32,
    single_next: u16,
    edge_start: u16,
}

impl TokenState {
    const fn empty(depth: u16) -> Self {
        Self {
            fail: 0,
            depth,
            match_len: 0,
            edge_len: 0,
            single_token: 0,
            single_next: 0,
            edge_start: 0,
        }
    }
}

struct TokenAutomaton {
    states: Vec<TokenState>,
    extra_edges: Vec<(u32, u16)>,
}

impl TokenAutomaton {
    fn new(sequences: &[Vec<u32>]) -> Self {
        // At most 16 * 64 + 1 = 1025 states and 1024 edges.
        // Single-child states keep their edge inline; branching states spill into
        // one flat linked-list pool so construction performs zero per-state Vec
        // allocations.
        let total_tokens: usize = sequences.iter().map(Vec::len).sum();
        let mut states = Vec::with_capacity(total_tokens + 1);
        let mut branch_nodes: Vec<(u32, u16, u16)> = Vec::new();
        states.push(TokenState::empty(0));

        for sequence in sequences {
            let mut state = 0usize;
            for (step, &token) in sequence.iter().enumerate() {
                let existing = match states[state].edge_len {
                    0 => None,
                    1 => (states[state].single_token == token)
                        .then_some(states[state].single_next),
                    _ => {
                        let mut node = states[state].edge_start;
                        let mut found = None;
                        while node != u16::MAX {
                            let (edge_token, child, prev) = branch_nodes[usize::from(node)];
                            if edge_token == token {
                                found = Some(child);
                                break;
                            }
                            node = prev;
                        }
                        found
                    }
                };
                let next = if let Some(child) = existing {
                    usize::from(child)
                } else {
                    let child = u16::try_from(states.len())
                        .expect("token stop automaton state count fits in u16");
                    let depth = u16::try_from(step + 1)
                        .expect("token stop sequence length fits in u16");
                    states.push(TokenState::empty(depth));
                    let edge_len = states[state].edge_len;
                    if edge_len == 0 {
                        states[state].single_token = token;
                        states[state].single_next = child;
                        states[state].edge_len = 1;
                    } else if edge_len == 1 {
                        let first_idx = u16::try_from(branch_nodes.len())
                            .expect("token stop branch edge index fits in u16");
                        debug_assert_ne!(first_idx, u16::MAX);
                        branch_nodes.push((
                            states[state].single_token,
                            states[state].single_next,
                            u16::MAX,
                        ));
                        let second_idx = u16::try_from(branch_nodes.len())
                            .expect("token stop branch edge index fits in u16");
                        debug_assert_ne!(second_idx, u16::MAX);
                        branch_nodes.push((token, child, first_idx));
                        states[state].edge_start = second_idx;
                        states[state].edge_len = 2;
                    } else {
                        let next_idx = u16::try_from(branch_nodes.len())
                            .expect("token stop branch edge index fits in u16");
                        debug_assert_ne!(next_idx, u16::MAX);
                        let prev = states[state].edge_start;
                        branch_nodes.push((token, child, prev));
                        states[state].edge_start = next_idx;
                        states[state].edge_len = edge_len
                            .checked_add(1)
                            .expect("token stop state fanout fits in u8");
                    }
                    usize::from(child)
                };
                state = next;
            }
            let len = u16::try_from(sequence.len())
                .expect("token stop sequence length fits in u16");
            if len > states[state].match_len {
                states[state].match_len = len;
            }
        }

        let mut extra_edges = Vec::with_capacity(branch_nodes.len());
        for st in &mut states {
            if st.edge_len > 1 {
                let start = u16::try_from(extra_edges.len())
                    .expect("token stop extra edge offset fits in u16");
                let mut node = st.edge_start;
                while node != u16::MAX {
                    let (token, child, prev) = branch_nodes[usize::from(node)];
                    extra_edges.push((token, child));
                    node = prev;
                }
                extra_edges[usize::from(start)..].reverse();
                st.edge_start = start;
            }
        }

        let mut automaton = Self {
            states,
            extra_edges,
        };

        // BFS failure-link construction and longest-suffix match propagation.
        let mut queue = VecDeque::with_capacity(automaton.states.len());
        let root_len = automaton.states[0].edge_len;
        if root_len == 1 {
            let child = automaton.states[0].single_next;
            automaton.states[usize::from(child)].fail = 0;
            queue.push_back(child);
        } else if root_len > 1 {
            let start = usize::from(automaton.states[0].edge_start);
            let end = start + usize::from(root_len);
            for k in start..end {
                let child = automaton.extra_edges[k].1;
                automaton.states[usize::from(child)].fail = 0;
                queue.push_back(child);
            }
        }
        while let Some(u) = queue.pop_front() {
            let u_st = automaton.states[usize::from(u)];
            let u_fail = u_st.fail;
            let mut idx = 0usize;
            let count = usize::from(u_st.edge_len);
            while idx < count {
                let (token, child) = if count == 1 {
                    (u_st.single_token, u_st.single_next)
                } else {
                    automaton.extra_edges[usize::from(u_st.edge_start) + idx]
                };
                idx += 1;
                let mut f = u_fail;
                let fail_state = loop {
                    if let Some(next) = automaton.next_edge(f, token) {
                        break next;
                    }
                    if f == 0 {
                        break 0;
                    }
                    f = automaton.states[usize::from(f)].fail;
                };
                let child_idx = usize::from(child);
                automaton.states[child_idx].fail = fail_state;
                let fail_match = automaton.states[usize::from(fail_state)].match_len;
                if fail_match > automaton.states[child_idx].match_len {
                    automaton.states[child_idx].match_len = fail_match;
                }
                queue.push_back(child);
            }
        }

        automaton
    }

    #[inline]
    fn next_edge(&self, state: u16, token: u32) -> Option<u16> {
        let st = self.states[usize::from(state)];
        if st.edge_len == 0 {
            None
        } else if st.edge_len == 1 {
            (st.single_token == token).then_some(st.single_next)
        } else {
            let start = usize::from(st.edge_start);
            let end = start + usize::from(st.edge_len);
            for &(edge_token, next) in &self.extra_edges[start..end] {
                if edge_token == token {
                    return Some(next);
                }
            }
            None
        }
    }

    #[inline]
    fn step(&self, mut state: u16, token: u32) -> u16 {
        loop {
            if let Some(next) = self.next_edge(state, token) {
                return next;
            }
            if state == 0 {
                return 0;
            }
            state = self.states[usize::from(state)].fail;
        }
    }
}

pub(super) struct TokenStops {
    automaton: Option<TokenAutomaton>,
    held: Vec<u32>,
    head: usize,
    state: u16,
}

pub(super) fn validate_token_sequences(sequences: &[Vec<u32>], vocabulary: usize) -> Result<()> {
    if sequences.len() > MAX_TOKEN_STOP_SEQUENCES
        || sequences.iter().any(|sequence| {
            sequence.is_empty()
                || sequence.len() > MAX_TOKEN_STOP_LEN
                || sequence.iter().any(|token| *token as usize >= vocabulary)
        })
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "token stops allow at most sixteen nonempty sequences of at most 64 vocabulary IDs",
        ));
    }
    Ok(())
}

impl TokenStops {
    pub fn new(sequences: Vec<Vec<u32>>, vocabulary: usize) -> Result<Self> {
        validate_token_sequences(&sequences, vocabulary)?;
        let automaton = (!sequences.is_empty()).then(|| TokenAutomaton::new(&sequences));
        let capacity = if automaton.is_some() {
            MAX_TOKEN_STOP_LEN * 2
        } else {
            0
        };
        Ok(Self {
            automaton,
            held: Vec::with_capacity(capacity),
            head: 0,
            state: 0,
        })
    }

    pub fn push_into(&mut self, token: u32, out: &mut Vec<u32>) -> bool {
        let Some(automaton) = &self.automaton else {
            out.push(token);
            return false;
        };
        self.held.push(token);
        let next = automaton.step(self.state, token);
        let st = automaton.states[usize::from(next)];
        let live_len = self.held.len() - self.head;
        if st.match_len != 0 {
            let match_len = usize::from(st.match_len);
            debug_assert!(match_len <= live_len);
            let emit_end = self.held.len() - match_len;
            if emit_end > self.head {
                out.extend_from_slice(&self.held[self.head..emit_end]);
            }
            self.held.clear();
            self.head = 0;
            self.state = 0;
            return true;
        }
        let retain = usize::from(st.depth);
        debug_assert!(retain <= live_len);
        let emit_end = self.held.len() - retain;
        if emit_end > self.head {
            out.extend_from_slice(&self.held[self.head..emit_end]);
        }
        self.state = next;
        if retain == 0 {
            self.held.clear();
            self.head = 0;
        } else {
            self.head = emit_end;
            if self.head >= TOKEN_HELD_COMPACT_HEAD {
                self.held.copy_within(self.head.., 0);
                self.held.truncate(retain);
                self.head = 0;
            }
        }
        false
    }

    pub fn finish(&mut self) -> Vec<u32> {
        let mut visible = std::mem::take(&mut self.held);
        if self.head > 0 {
            visible.drain(..self.head);
        }
        self.head = 0;
        self.state = 0;
        visible
    }
}

pub(super) fn validate_strings(strings: &[String], token_stops: bool) -> Result<()> {
    if strings.len() > 4
        || strings.iter().any(String::is_empty)
        || strings.iter().map(String::len).sum::<usize>() > 4096
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "stop allows at most four nonempty strings totaling at most 4096 UTF-8 bytes",
        ));
    }
    if !strings.is_empty() && token_stops {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "stop cannot be combined with stop_token_ids or stop_token_sequences",
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct ByteState {
    fail: u16,
    depth: u16,
    /// Best stop matching a suffix ending at this state (precomputed along failure links).
    /// Minimizing `(end, start, stop_idx)` at fixed `end` is equivalent to maximizing
    /// `match_len` and breaking ties by smallest `match_stop`. Zero means no match.
    match_len: u16,
    single_next: u16,
    edge_start: u16,
    single_byte: u8,
    edge_len: u8,
    match_stop: u8,
}

impl ByteState {
    const fn empty(depth: u16) -> Self {
        Self {
            fail: 0,
            depth,
            match_len: 0,
            single_next: 0,
            edge_start: 0,
            single_byte: 0,
            edge_len: 0,
            match_stop: 0,
        }
    }
}

#[inline]
fn prefer_byte_match(current: (u16, u8), candidate: (u16, u8)) -> (u16, u8) {
    let (cur_len, cur_idx) = current;
    let (cand_len, cand_idx) = candidate;
    if cand_len == 0 {
        current
    } else if cur_len == 0 || cand_len > cur_len || (cand_len == cur_len && cand_idx < cur_idx) {
        candidate
    } else {
        current
    }
}

struct ByteAutomaton {
    root_next: Box<[u16; 256]>,
    states: Vec<ByteState>,
    extra_edges: Vec<(u8, u16)>,
}

impl ByteAutomaton {
    fn new(strings: &[String]) -> Self {
        // At most 4 strings totaling <= 4096 bytes -> at most 4097 states.
        // Single-child states keep their edge inline; branching states spill into
        // one flat linked-list pool so construction performs zero per-state Vec
        // allocations.
        let total_bytes: usize = strings.iter().map(String::len).sum();
        let mut states = Vec::with_capacity(total_bytes + 1);
        let mut branch_nodes: Vec<(u8, u16, u16)> = Vec::new();
        states.push(ByteState::empty(0));

        for (stop_idx, stop) in strings.iter().enumerate() {
            let mut state = 0usize;
            for (step, &byte) in stop.as_bytes().iter().enumerate() {
                let existing = match states[state].edge_len {
                    0 => None,
                    1 => (states[state].single_byte == byte)
                        .then_some(states[state].single_next),
                    _ => {
                        let mut node = states[state].edge_start;
                        let mut found = None;
                        while node != u16::MAX {
                            let (edge_byte, child, prev) = branch_nodes[usize::from(node)];
                            if edge_byte == byte {
                                found = Some(child);
                                break;
                            }
                            node = prev;
                        }
                        found
                    }
                };
                let next = if let Some(child) = existing {
                    usize::from(child)
                } else {
                    let child = u16::try_from(states.len())
                        .expect("byte stop automaton state count fits in u16");
                    let depth = u16::try_from(step + 1)
                        .expect("byte stop length fits in u16");
                    states.push(ByteState::empty(depth));
                    let edge_len = states[state].edge_len;
                    if edge_len == 0 {
                        states[state].single_byte = byte;
                        states[state].single_next = child;
                        states[state].edge_len = 1;
                    } else if edge_len == 1 {
                        let first_idx = u16::try_from(branch_nodes.len())
                            .expect("byte stop branch edge index fits in u16");
                        debug_assert_ne!(first_idx, u16::MAX);
                        branch_nodes.push((
                            states[state].single_byte,
                            states[state].single_next,
                            u16::MAX,
                        ));
                        let second_idx = u16::try_from(branch_nodes.len())
                            .expect("byte stop branch edge index fits in u16");
                        debug_assert_ne!(second_idx, u16::MAX);
                        branch_nodes.push((byte, child, first_idx));
                        states[state].edge_start = second_idx;
                        states[state].edge_len = 2;
                    } else {
                        let next_idx = u16::try_from(branch_nodes.len())
                            .expect("byte stop branch edge index fits in u16");
                        debug_assert_ne!(next_idx, u16::MAX);
                        let prev = states[state].edge_start;
                        branch_nodes.push((byte, child, prev));
                        states[state].edge_start = next_idx;
                        states[state].edge_len = edge_len
                            .checked_add(1)
                            .expect("byte stop state fanout fits in u8");
                    }
                    usize::from(child)
                };
                state = next;
            }
            let stop_len = u16::try_from(stop.len())
                .expect("byte stop length fits in u16");
            let stop_idx = u8::try_from(stop_idx)
                .expect("byte stop index fits in u8");
            let best = prefer_byte_match(
                (states[state].match_len, states[state].match_stop),
                (stop_len, stop_idx),
            );
            states[state].match_len = best.0;
            states[state].match_stop = best.1;
        }

        let mut extra_edges = Vec::with_capacity(branch_nodes.len());
        for st in &mut states {
            if st.edge_len > 1 {
                let start = u16::try_from(extra_edges.len())
                    .expect("byte stop extra edge offset fits in u16");
                let mut node = st.edge_start;
                while node != u16::MAX {
                    let (byte, child, prev) = branch_nodes[usize::from(node)];
                    extra_edges.push((byte, child));
                    node = prev;
                }
                extra_edges[usize::from(start)..].reverse();
                st.edge_start = start;
            }
        }

        let mut root_next = Box::new([0u16; 256]);
        let root_len = states[0].edge_len;
        if root_len == 1 {
            root_next[usize::from(states[0].single_byte)] = states[0].single_next;
        } else if root_len > 1 {
            let start = usize::from(states[0].edge_start);
            let end = start + usize::from(root_len);
            for &(byte, child) in &extra_edges[start..end] {
                root_next[usize::from(byte)] = child;
            }
        }

        let mut automaton = Self {
            root_next,
            states,
            extra_edges,
        };

        let mut queue = VecDeque::with_capacity(automaton.states.len());
        if root_len == 1 {
            let child = automaton.states[0].single_next;
            automaton.states[usize::from(child)].fail = 0;
            queue.push_back(child);
        } else if root_len > 1 {
            let start = usize::from(automaton.states[0].edge_start);
            let end = start + usize::from(root_len);
            for k in start..end {
                let child = automaton.extra_edges[k].1;
                automaton.states[usize::from(child)].fail = 0;
                queue.push_back(child);
            }
        }
        while let Some(u) = queue.pop_front() {
            let u_st = automaton.states[usize::from(u)];
            let u_fail = u_st.fail;
            let mut idx = 0usize;
            let count = usize::from(u_st.edge_len);
            while idx < count {
                let (byte, child) = if count == 1 {
                    (u_st.single_byte, u_st.single_next)
                } else {
                    automaton.extra_edges[usize::from(u_st.edge_start) + idx]
                };
                idx += 1;
                let mut f = u_fail;
                let fail_state = loop {
                    if f == 0 {
                        break automaton.root_next[usize::from(byte)];
                    }
                    if let Some(next) = automaton.next_nonroot_edge(f, byte) {
                        break next;
                    }
                    f = automaton.states[usize::from(f)].fail;
                };
                let child_idx = usize::from(child);
                automaton.states[child_idx].fail = fail_state;
                let fail_st = automaton.states[usize::from(fail_state)];
                let best = prefer_byte_match(
                    (
                        automaton.states[child_idx].match_len,
                        automaton.states[child_idx].match_stop,
                    ),
                    (fail_st.match_len, fail_st.match_stop),
                );
                automaton.states[child_idx].match_len = best.0;
                automaton.states[child_idx].match_stop = best.1;
                queue.push_back(child);
            }
        }

        automaton
    }

    #[inline]
    fn next_nonroot_edge(&self, state: u16, byte: u8) -> Option<u16> {
        let st = self.states[usize::from(state)];
        if st.edge_len == 0 {
            None
        } else if st.edge_len == 1 {
            (st.single_byte == byte).then_some(st.single_next)
        } else {
            let start = usize::from(st.edge_start);
            let end = start + usize::from(st.edge_len);
            for &(edge_byte, next) in &self.extra_edges[start..end] {
                if edge_byte == byte {
                    return Some(next);
                }
            }
            None
        }
    }

    #[inline]
    fn step(&self, mut state: u16, byte: u8) -> u16 {
        if state == 0 {
            return self.root_next[usize::from(byte)];
        }
        loop {
            if let Some(next) = self.next_nonroot_edge(state, byte) {
                return next;
            }
            state = self.states[usize::from(state)].fail;
            if state == 0 {
                return self.root_next[usize::from(byte)];
            }
        }
    }
}

/// Incremental UTF-8 stop-sequence scanner backed by a failure-link automaton.
///
/// Tracks only the automaton state and retained suffix length (`held_len`) without
/// duplicating buffered text bytes: `TextStops` already owns the pending spans and
/// advances `visible_bytes` solely by the count returned from `push_len` / `finish_len`.
///
/// UTF-8 self-synchronization guarantees that any suffix of valid UTF-8 input matching
/// a prefix of a valid UTF-8 stop string begins and ends on a UTF-8 character boundary.
struct StringStops {
    strings: Vec<String>,
    automaton: Option<ByteAutomaton>,
    state: u16,
    held_len: usize,
    matched: Option<String>,
}

impl StringStops {
    fn new(strings: Vec<String>) -> Result<Self> {
        validate_strings(&strings, false)?;
        let automaton = (!strings.is_empty()).then(|| ByteAutomaton::new(&strings));
        Ok(Self {
            strings,
            automaton,
            state: 0,
            held_len: 0,
            matched: None,
        })
    }

    fn push_len(&mut self, text: &str) -> (usize, bool) {
        if self.matched.is_some() {
            return (0, true);
        }
        let Some(automaton) = &self.automaton else {
            return (text.len(), false);
        };
        let prev_held = self.held_len;
        let mut state = self.state;
        for (idx, &byte) in text.as_bytes().iter().enumerate() {
            state = automaton.step(state, byte);
            let st = automaton.states[usize::from(state)];
            if st.match_len != 0 {
                let match_len = usize::from(st.match_len);
                let end = prev_held + idx + 1;
                debug_assert!(end >= match_len);
                let visible_len = end - match_len;
                self.held_len = 0;
                self.state = 0;
                self.matched = Some(self.strings[usize::from(st.match_stop)].clone());
                return (visible_len, true);
            }
        }
        let retain = usize::from(automaton.states[usize::from(state)].depth);
        let total = prev_held + text.len();
        debug_assert!(retain <= total);
        self.held_len = retain;
        self.state = state;
        (total - retain, false)
    }

    fn finish_len(&mut self) -> usize {
        let remaining = self.held_len;
        self.held_len = 0;
        self.state = 0;
        remaining
    }
}

struct Span {
    tokens: Vec<u32>,
    text: String,
    entries: Vec<(usize, super::token_spans::ReturnedLogprob)>,
}

pub(super) struct TextStops<'a> {
    frontend: &'a crate::frontend::Frontend,
    decoder: crate::frontend::IncrementalDecoder<'a>,
    tracked: Option<super::token_spans::TokenSpans<'a>>,
    pending_entries: Vec<(usize, super::token_spans::ReturnedLogprob)>,
    stops: StringStops,
    pending_tokens: Vec<u32>,
    spans: std::collections::VecDeque<Span>,
    visible_bytes: usize,
}
impl<'a> TextStops<'a> {
    pub fn matched(&self) -> Option<&str> {
        self.stops.matched.as_deref()
    }
    pub fn new(frontend: &'a crate::frontend::Frontend, strings: Vec<String>) -> Result<Self> {
        Ok(Self {
            frontend,
            decoder: frontend.incremental_decoder(false),
            tracked: None,
            pending_entries: vec![],
            stops: StringStops::new(strings)?,
            pending_tokens: Vec::new(),
            spans: std::collections::VecDeque::new(),
            visible_bytes: 0,
        })
    }
    pub fn track(&mut self, frontend: &'a crate::frontend::Frontend) {
        self.tracked = Some(super::token_spans::TokenSpans::new(frontend));
    }
    pub fn push_logprob(
        &mut self,
        token: u32,
        value: crate::execution::TokenLogprobs,
        silent: bool,
    ) -> Result<(Vec<crate::output::Piece>, bool)> {
        self.push_tracked(token, Some(value), silent)
    }
    fn push_tracked(
        &mut self,
        token: u32,
        value: Option<crate::execution::TokenLogprobs>,
        silent: bool,
    ) -> Result<(Vec<crate::output::Piece>, bool)> {
        let tracked = self
            .tracked
            .as_mut()
            .ok_or("logprob stop decoder was not initialized")?;
        let span = if silent {
            tracked.silent(token, value)
        } else {
            tracked.push(token, value)?
        };
        Ok(span.map_or((vec![], false), |span| self.accept_span(span, false)))
    }
    fn accept_span(&mut self, span: super::token_spans::Span, finish: bool) -> (Vec<crate::output::Piece>, bool) {
        let silent = !span.tokens.is_empty()
            && span.tokens.iter().all(|token| token.logprob.as_ref().is_some_and(|e| e.silent));
        for token in span.tokens {
            self.pending_tokens.push(token.token);
            if let Some(entry) = token.logprob {
                self.pending_entries.push((token.start, entry));
            }
        }
        if silent && span.text.is_empty() {
            self.spans.push_back(Span {
                text: String::new(), tokens: std::mem::take(&mut self.pending_tokens),
                entries: std::mem::take(&mut self.pending_entries),
            });
        }
        self.accept_text(span.text, finish)
    }
    pub fn push(&mut self, token: u32) -> Result<(Vec<crate::output::Piece>, bool)> {
        if self.tracked.is_some() {
            return self.push_tracked(token, None, false);
        }
        self.pending_tokens.push(token);
        let text = self.decoder.push(&[token])?;
        Ok(self.accept_text(text.unwrap_or_default(), false))
    }
    pub fn finish(&mut self, eos: Option<u32>) -> Result<(Vec<crate::output::Piece>, bool)> {
        let (mut pieces, matched) = if let Some(tracked) = &mut self.tracked {
            let span = tracked.finish()?;
            self.accept_span(span, true)
        } else {
            let text = self.decoder.finish()?;
            self.accept_text(text, true)
        };
        if !matched {
            pieces.extend(self.pending_entries.drain(..).map(|(_, entry)| crate::output::Piece::Logprob(entry)));
            pieces.extend(
                self.pending_tokens
                    .drain(..)
                    .map(crate::output::Piece::Token),
            );
            pieces.extend(eos.map(crate::output::Piece::Token));
        }
        Ok((pieces, matched))
    }
    fn accept_text(&mut self, text: String, finish: bool) -> (Vec<crate::output::Piece>, bool) {
        use crate::output::Piece;
        let (visible_len, matched) = self.stops.push_len(&text);
        self.visible_bytes += visible_len;
        if !text.is_empty() {
            self.spans.push_back(Span {
                tokens: std::mem::take(&mut self.pending_tokens),
                entries: std::mem::take(&mut self.pending_entries),
                text,
            });
        }
        if finish && !matched {
            self.visible_bytes += self.stops.finish_len();
        }
        let mut pieces = Vec::new();
        while self
            .spans
            .front()
            .is_some_and(|span| span.text.len() <= self.visible_bytes)
        {
            let span = self.spans.pop_front().unwrap();
            self.visible_bytes -= span.text.len();
            pieces.extend(span.entries.into_iter().map(|(_, entry)| Piece::Logprob(entry)));
            pieces.extend(span.tokens.into_iter().map(Piece::Token));
            pieces.push(Piece::Text(span.text));
        }
        if matched {
            // A clipped token cannot act as a whole-token protocol control, and a
            // clipped control token must not emit its raw marker prefix or logprob.
            if let Some(span) = self.spans.front() {
                let text_limit = span
                    .tokens
                    .last()
                    .copied()
                    .and_then(|token| self.frontend.control_text(token))
                    .and_then(|marker| span.text.strip_suffix(&marker).map(str::len))
                    .map_or(self.visible_bytes, |prefix| self.visible_bytes.min(prefix));
                let mut discarded = false;
                for (start, entry) in &span.entries {
                    if *start < text_limit || (entry.silent && !discarded) {
                        pieces.push(Piece::Logprob(entry.clone()));
                    } else {
                        discarded = true;
                    }
                }
                if text_limit != 0 {
                    debug_assert!(span.text.is_char_boundary(text_limit));
                    pieces.push(Piece::Text(span.text[..text_limit].to_owned()));
                }
            }
            self.visible_bytes = 0;
            self.pending_tokens.clear();
            self.pending_entries.clear();
            self.spans.clear();
        }
        (pieces, matched)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct LegacyTokenStops {
        sequences: Vec<Vec<u32>>,
        held: Vec<u32>,
    }

    impl LegacyTokenStops {
        fn new(sequences: Vec<Vec<u32>>) -> Self {
            Self {
                sequences,
                held: Vec::with_capacity(64),
            }
        }
        fn push(&mut self, token: u32) -> (Vec<u32>, bool) {
            self.held.push(token);
            if let Some(length) = self
                .sequences
                .iter()
                .filter(|sequence| self.held.ends_with(sequence))
                .map(Vec::len)
                .max()
            {
                let visible = self.held.drain(..self.held.len() - length).collect();
                self.held.clear();
                return (visible, true);
            }
            let retain = self
                .sequences
                .iter()
                .flat_map(|sequence| {
                    (1..sequence.len())
                        .rev()
                        .filter(|length| self.held.ends_with(&sequence[..*length]))
                        .take(1)
                })
                .max()
                .unwrap_or(0);
            (self.held.drain(..self.held.len() - retain).collect(), false)
        }
        fn finish(&mut self) -> Vec<u32> {
            std::mem::take(&mut self.held)
        }
    }

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        }
        fn range(&mut self, n: usize) -> usize {
            (self.next() as usize) % n
        }
    }

    #[test]
    fn invalid_stop_admission_has_typed_errors() {
        assert!(matches!(
            TokenStops::new(vec![vec![]], 10).err().unwrap(),
            Error::Admission(AdmissionError::Invalid(_))
        ));
        assert!(matches!(
            TokenStops::new(vec![vec![1]; MAX_TOKEN_STOP_SEQUENCES + 1], 10)
                .err()
                .unwrap(),
            Error::Admission(AdmissionError::Invalid(_))
        ));
        assert!(matches!(
            TokenStops::new(vec![vec![1; MAX_TOKEN_STOP_LEN + 1]], 10)
                .err()
                .unwrap(),
            Error::Admission(AdmissionError::Invalid(_))
        ));
        assert!(matches!(
            TokenStops::new(vec![vec![10]], 10).err().unwrap(),
            Error::Admission(AdmissionError::Invalid(_))
        ));
        assert!(matches!(
            validate_strings(&[String::new()], false).unwrap_err(),
            Error::Admission(AdmissionError::Invalid(_))
        ));
        assert!(matches!(
            validate_strings(&["end".into()], true).unwrap_err(),
            Error::Admission(AdmissionError::Invalid(_))
        ));
    }

    #[test]
    fn overlapping_stop_prefixes_are_held_without_losing_ordinary_tokens() {
        let mut stops = TokenStops::new(vec![vec![1, 2, 3], vec![2, 4]], 248320).unwrap();
        let mut out = Vec::new();
        assert!(!stops.push_into(9, &mut out));
        assert_eq!(out, vec![9]);
        out.clear();
        assert!(!stops.push_into(1, &mut out));
        assert!(out.is_empty());
        assert!(!stops.push_into(2, &mut out));
        assert!(out.is_empty());
        assert!(stops.push_into(4, &mut out));
        assert_eq!(out, vec![1]);
        assert!(stops.finish().is_empty());
    }
    #[test]
    fn terminal_flush_preserves_an_unfinished_stop_prefix() {
        let mut stops = TokenStops::new(vec![vec![1, 2, 3]], 248320).unwrap();
        let mut out = Vec::new();
        assert!(!stops.push_into(1, &mut out));
        assert!(out.is_empty());
        assert_eq!(stops.finish(), vec![1]);
    }

    #[test]
    fn token_stops_match_legacy_oracle_across_randomized_and_overlapping_traces() {
        let mut rng = SplitMix64(0x5eed_cafe_1234_5678);
        let mut out = Vec::new();
        // Focused suffix-in-suffix & duplicate edge cases.
        let edge_sets = vec![
            vec![],
            vec![vec![2], vec![1, 2]],
            vec![vec![1, 2], vec![2]],
            vec![vec![1], vec![1, 2], vec![1, 2, 3]],
            vec![vec![1, 1, 2], vec![1, 2], vec![1, 1, 1]],
            vec![vec![0, 1, 0, 1, 2], vec![1, 0, 1, 2], vec![0, 1, 2]],
            vec![vec![3, 3], vec![3, 3]],
        ];
        for seqs in edge_sets {
            for trial in 0..64 {
                let mut fast = TokenStops::new(seqs.clone(), 64).unwrap();
                let mut legacy = LegacyTokenStops::new(seqs.clone());
                let len = 1 + (trial % 24);
                for _ in 0..len {
                    let tok = (rng.range(4)) as u32;
                    out.clear();
                    let matched = fast.push_into(tok, &mut out);
                    let (expected, expected_matched) = legacy.push(tok);
                    assert_eq!((out.as_slice(), matched), (expected.as_slice(), expected_matched));
                }
                assert_eq!(fast.finish(), legacy.finish());
            }
        }
        // 1,500 randomized traces up to full 16 x 64 limits.
        for case in 0..1500 {
            let alphabet = match case % 4 {
                0 => 2,
                1 => 3,
                2 => 5,
                _ => 16,
            };
            let num_seqs = rng.range(MAX_TOKEN_STOP_SEQUENCES + 1);
            let mut seqs = Vec::with_capacity(num_seqs);
            for _ in 0..num_seqs {
                let seq_len = if case % 7 == 0 {
                    1 + rng.range(MAX_TOKEN_STOP_LEN)
                } else {
                    1 + rng.range(8)
                };
                let seq: Vec<u32> = (0..seq_len).map(|_| rng.range(alphabet) as u32).collect();
                seqs.push(seq);
            }
            let mut fast = TokenStops::new(seqs.clone(), 128).unwrap();
            let mut legacy = LegacyTokenStops::new(seqs);
            let stream_len = 1 + rng.range(160);
            for step in 0..stream_len {
                let tok = rng.range(alphabet) as u32;
                out.clear();
                let matched = fast.push_into(tok, &mut out);
                let (expected, expected_matched) = legacy.push(tok);
                assert_eq!(
                    (out.as_slice(), matched),
                    (expected.as_slice(), expected_matched),
                    "token mismatch at case={case} step={step}"
                );
            }
            assert_eq!(fast.finish(), legacy.finish(), "finish mismatch at case={case}");
        }
    }

    #[test]
    fn token_stops_linear_under_max_shared_prefix_load() {
        let mut seqs = Vec::with_capacity(MAX_TOKEN_STOP_SEQUENCES);
        for i in 0..MAX_TOKEN_STOP_SEQUENCES {
            let mut seq = vec![7u32; MAX_TOKEN_STOP_LEN - 1];
            seq.push(100 + i as u32);
            seqs.push(seq);
        }
        let mut stops = TokenStops::new(seqs, 256).unwrap();
        let mut out = Vec::new();
        let mut emitted = 0usize;
        for _ in 0..20_000 {
            out.clear();
            let hit = stops.push_into(7, &mut out);
            assert!(!hit);
            emitted += out.len();
        }
        let tail = stops.finish();
        assert_eq!(tail.len(), MAX_TOKEN_STOP_LEN - 1);
        assert_eq!(emitted + tail.len(), 20_000);
    }
}

#[cfg(test)]
pub(super) mod string_tests {
    use super::*;
    use crate::frontend::{Asset, Frontend, FrontendAssets};
    use sha2::{Digest, Sha256};

    /// Frozen legacy quadratic implementation kept strictly as a differential oracle.
    struct LegacyStringStops {
        strings: Vec<String>,
        held: String,
        matched: Option<String>,
    }

    impl LegacyStringStops {
        fn new(strings: Vec<String>) -> Result<Self> {
            validate_strings(&strings, false)?;
            Ok(Self {
                strings,
                held: String::new(),
                matched: None,
            })
        }
        fn push(&mut self, text: &str) -> (String, bool) {
            if self.matched.is_some() {
                return (String::new(), true);
            }
            self.held.push_str(text);
            if let Some((_, at, matched)) = self
                .strings
                .iter()
                .enumerate()
                .filter_map(|(i, stop)| self.held.find(stop).map(|at| (at + stop.len(), at, i)))
                .min()
            {
                let visible = self.held[..at].to_owned();
                self.held.clear();
                self.matched = Some(self.strings[matched].clone());
                return (visible, true);
            }
            let retain = self
                .strings
                .iter()
                .flat_map(|stop| {
                    stop.char_indices()
                        .skip(1)
                        .map(|(length, _)| length)
                        .filter(|length| self.held.ends_with(&stop[..*length]))
                })
                .max()
                .unwrap_or(0);
            (self.held.drain(..self.held.len() - retain).collect(), false)
        }
        fn finish(&mut self) -> String {
            std::mem::take(&mut self.held)
        }
    }

    /// Test-only buffered adapter around zero-buffer `StringStops` to verify exact
    /// emitted slices and char-boundary safety on every push.
    struct BufferedStringStops {
        inner: StringStops,
        buf: String,
    }

    impl BufferedStringStops {
        fn new(strings: Vec<String>) -> Result<Self> {
            Ok(Self {
                inner: StringStops::new(strings)?,
                buf: String::new(),
            })
        }
        fn matched(&self) -> Option<&str> {
            self.inner.matched.as_deref()
        }
        fn push(&mut self, text: &str) -> (String, bool) {
            let (visible_len, matched) = self.inner.push_len(text);
            if matched {
                if !self.buf.is_empty() || !text.is_empty() {
                    self.buf.push_str(text);
                    assert!(
                        self.buf.is_char_boundary(visible_len),
                        "match cut {visible_len} not on UTF-8 boundary of {:?}",
                        self.buf
                    );
                    let visible = self.buf[..visible_len].to_owned();
                    self.buf.clear();
                    return (visible, true);
                }
                return (String::new(), true);
            }
            self.buf.push_str(text);
            assert!(
                self.buf.is_char_boundary(visible_len),
                "retain cut {visible_len} not on UTF-8 boundary of {:?}",
                self.buf
            );
            let visible = self.buf.drain(..visible_len).collect();
            (visible, false)
        }
        fn finish(&mut self) -> String {
            let remaining = self.inner.finish_len();
            assert_eq!(remaining, self.buf.len());
            std::mem::take(&mut self.buf)
        }
    }

    pub(crate) fn frontend() -> Frontend {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "flare-stop-tokenizer-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = [
            "before", "ENDafter", "<0xE4>", "<0xB8>", "<0x96>", "<0xE7>", "<0x95>", "<0x8C>", "x",
            "ST", "OP", "<0xEF>", "<0xBF>", "<0xBD>",
        ]
        .into_iter()
        .enumerate()
        .map(|(i, t)| (t.to_owned(), i as u32))
        .collect();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer.with_decoder(Some(tokenizers::decoders::sequence::Sequence::new(vec![
            tokenizers::decoders::byte_fallback::ByteFallback::default().into(),
            tokenizers::decoders::fuse::Fuse::default().into(),
        ])));
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let result = Frontend::load(
            FrontendAssets {
                tokenizer: asset(
                    "tokenizer.json",
                    tokenizer.to_string(false).unwrap().as_bytes(),
                ),
                tokens: Default::default(),
                chat_template: Some(asset("chat_template.jinja", b"{% mark %}{{ messages[0].content }}")),
            },
            Default::default(),
        )
        .unwrap();
        std::fs::remove_dir_all(root).unwrap();
        result
    }

    #[test]
    fn first_stop_wins_inside_a_token_and_overlapping_prefixes_are_held() {
        for splits in [vec!["abcSTOPtailEND"], vec!["a", "bcST", "OPtailEND"]] {
            let mut stops =
                BufferedStringStops::new(vec!["END".into(), "STOP".into(), "STORK".into()])
                    .unwrap();
            let mut visible = String::new();
            let mut matched = false;
            for piece in splits {
                let (text, hit) = stops.push(piece);
                visible.push_str(&text);
                matched |= hit;
            }
            assert_eq!(visible, "abc");
            assert!(matched);
            assert_eq!(stops.matched(), Some("STOP"));
            assert_eq!(stops.push("more"), (String::new(), true));
            assert_eq!(stops.finish(), "");
        }
        let mut stops = BufferedStringStops::new(vec!["abc".into(), "bX".into()]).unwrap();
        assert_eq!(stops.push("ab"), (String::new(), false));
        assert_eq!(stops.push("Xafter"), ("a".into(), true));
    }

    #[test]
    fn every_utf8_chunk_boundary_preserves_visible_prefix_and_unmatched_suffix() {
        let full = "café 世界ENDdiscard";
        for split in full.char_indices().map(|(at, _)| at) {
            let mut stops =
                BufferedStringStops::new(vec!["世界END".into(), "é!".into()]).unwrap();
            let (a, _) = stops.push(&full[..split]);
            let (b, hit) = stops.push(&full[split..]);
            assert!(hit);
            assert_eq!(a + &b, "café ");
            assert_eq!(stops.matched(), Some("世界END"));
        }
        let mut stops = BufferedStringStops::new(vec!["世界END".into()]).unwrap();
        assert_eq!(stops.push("ok世界EN"), ("ok".into(), false));
        assert_eq!(stops.finish(), "世界EN");
    }

    fn text(pieces: Vec<crate::output::Piece>) -> String {
        pieces
            .into_iter()
            .filter_map(|piece| match piece {
                crate::output::Piece::Text(text) => Some(text),
                _ => None,
            })
            .collect()
    }
    fn push_text(stops: &mut TextStops<'_>, token: u32) -> (String, bool) {
        let (pieces, matched) = stops.push(token).unwrap();
        (text(pieces), matched)
    }
    fn finish_text(stops: &mut TextStops<'_>) -> (String, bool) {
        let (pieces, matched) = stops.finish(None).unwrap();
        (text(pieces), matched)
    }

    #[test]
    fn incremental_decoder_handles_split_utf8_and_subtoken_stops() {
        let frontend = frontend();
        let mut stops = TextStops::new(&frontend, vec!["世界".into()]).unwrap();
        assert_eq!(push_text(&mut stops, 0), ("before".into(), false));
        for token in [2, 3, 4, 5, 6] {
            assert_eq!(push_text(&mut stops, token), (String::new(), false));
        }
        assert_eq!(push_text(&mut stops, 7), (String::new(), true));
        assert_eq!(finish_text(&mut stops), (String::new(), true));
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        assert_eq!(push_text(&mut stops, 0), ("before".into(), false));
        assert_eq!(push_text(&mut stops, 1), (String::new(), true));
        let mut stops = TextStops::new(&frontend, vec!["STOP".into()]).unwrap();
        assert_eq!(push_text(&mut stops, 9), (String::new(), false));
        assert_eq!(finish_text(&mut stops), ("ST".into(), false));
        let mut stops = TextStops::new(&frontend, vec!["\u{fffd}".into()]).unwrap();
        assert_eq!(push_text(&mut stops, 2), (String::new(), false));
        assert_eq!(finish_text(&mut stops), (String::new(), true));
    }

    #[test]
    fn invalid_or_incompatible_stop_contracts_are_rejected() {
        for values in [
            vec![String::new()],
            vec!["a".into(); 5],
            vec!["x".repeat(4097)],
        ] {
            assert!(validate_strings(&values, false).is_err());
        }
        assert!(validate_strings(&["STOP".into()], true).is_err());
        assert!(validate_strings(&["STOP".into()], false).is_ok());
        assert!(validate_strings(&[], true).is_ok());
    }
    #[test]
    fn held_spans_release_before_later_token_controls_and_clipped_tokens_have_no_control() {
        use crate::output::Piece::{Text, Token};
        let frontend =
            crate::server::output::tests::frontend(&["beforeST", "<control>", "visibleENDhidden"]);
        let mut stops = TextStops::new(&frontend, vec!["STOP".into()]).unwrap();
        assert_eq!(stops.push(0).unwrap(), (vec![], false));
        assert_eq!(
            stops.push(1).unwrap(),
            (
                vec![
                    Token(0),
                    Text("beforeST".into()),
                    Token(1),
                    Text("<control>".into())
                ],
                false
            )
        );
        assert_eq!(stops.finish(Some(99)).unwrap(), (vec![Token(99)], false));
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        assert_eq!(stops.push(2).unwrap(), (vec![Text("visible".into())], true));
        assert_eq!(stops.finish(Some(99)).unwrap(), (vec![], true));
    }
    #[test]
    fn first_completed_overlap_is_independent_of_every_chunk_partition() {
        let input = "abcdef";
        for split_bits in 0..(1 << (input.len() - 1)) {
            let mut stops = BufferedStringStops::new(vec!["abcdef".into(), "bc".into()]).unwrap();
            let mut start = 0;
            let mut output = String::new();
            let mut matched = false;
            for end in 1..=input.len() {
                if end == input.len() || split_bits & (1 << (end - 1)) != 0 {
                    let (text, hit) = stops.push(&input[start..end]);
                    output.push_str(&text);
                    matched |= hit;
                    start = end;
                }
            }
            assert!(matched);
            assert_eq!(output, "a", "partition {split_bits}");
        }
        let mut stops = BufferedStringStops::new(vec!["bc".into(), "abc".into()]).unwrap();
        assert_eq!(stops.push("abc"), (String::new(), true));
    }

    #[test]
    fn clipped_control_tokens_discard_marker_prefixes_but_preserve_ordinary_text() {
        use crate::output::Piece::{Text, Token};

        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "flare-stop-control-tokenizer-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let vocab: tokenizers::models::bpe::Vocab =
            ["hello", "visibleENDhidden", "<0xE4>"]
                .into_iter()
                .enumerate()
                .map(|(i, t)| (t.to_owned(), i as u32))
                .collect();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer.with_decoder(Some(tokenizers::decoders::sequence::Sequence::new(vec![
            tokenizers::decoders::byte_fallback::ByteFallback::default().into(),
            tokenizers::decoders::fuse::Fuse::default().into(),
        ])));
        tokenizer
            .add_special_tokens([
                tokenizers::AddedToken::from("<|close|>", true),
                tokenizers::AddedToken::from("<|eos|>", true),
            ])
            .unwrap();
        let _ = tokenizer.add_tokens([tokenizers::AddedToken::from("<tool_call>", false)]);
        let close_id = tokenizer.token_to_id("<|close|>").unwrap();
        let eos_id = tokenizer.token_to_id("<|eos|>").unwrap();
        let tool_call_id = tokenizer.token_to_id("<tool_call>").unwrap();
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: asset(
                    "tokenizer.json",
                    tokenizer.to_string(false).unwrap().as_bytes(),
                ),
                tokens: Default::default(),
                chat_template: Some(asset("chat_template.jinja", b"{% mark %}{{ messages[0].content }}")),
            },
            Default::default(),
        )
        .unwrap()
        .with_controls([tool_call_id]);
        std::fs::remove_dir_all(root).unwrap();

        // Single clipped control token: discard `"<|"` instead of emitting raw control prefix.
        let mut stops = TextStops::new(&frontend, vec!["close".into()]).unwrap();
        assert_eq!(
            stops.push(0).unwrap(),
            (vec![Token(0), Text("hello".into())], false)
        );
        assert_eq!(stops.push(close_id).unwrap(), (vec![], true));
        assert_eq!(stops.finish(None).unwrap(), (vec![], true));

        // Non-special added token registered via `with_controls` also omits its clipped prefix.
        let mut stops = TextStops::new(&frontend, vec!["tool_call".into()]).unwrap();
        assert_eq!(stops.push(tool_call_id).unwrap(), (vec![], true));

        // Multi-token span (`<0xE4>` followed by `<|close|>`): keep ordinary replacement char,
        // discard clipped control prefix `"<|"`.
        let mut stops = TextStops::new(&frontend, vec!["close".into()]).unwrap();
        assert_eq!(stops.push(2).unwrap(), (vec![], false));
        assert_eq!(
            stops.push(close_id).unwrap(),
            (vec![Text("\u{fffd}".into())], true)
        );

        // Ordinary clipped token still emits its visible prefix before the stop string.
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        assert_eq!(
            stops.push(1).unwrap(),
            (vec![Text("visible".into())], true)
        );

        // Silent control token inside a multi-token span before an ordinary token does not hide
        // ordinary text.
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        stops.track(&frontend);
        let value = |token: u32| crate::execution::TokenLogprobs {
            token,
            logprob: -1.0,
            top: vec![],
        };
        assert_eq!(stops.push_logprob(2, value(2), false).unwrap().1, false);
        assert_eq!(stops.push_logprob(eos_id, value(eos_id), true).unwrap().1, false);
        let (pieces, matched) = stops.push_logprob(1, value(1), false).unwrap();
        assert!(matched);
        assert_eq!(text(pieces), "\u{fffd}visible");

        let logprob_tokens = |pieces: &[crate::output::Piece]| -> Vec<u32> {
            pieces
                .iter()
                .filter_map(|piece| match piece {
                    crate::output::Piece::Logprob(entry) => Some(entry.value.token),
                    _ => None,
                })
                .collect()
        };

        // Clipped control token with logprobs enabled emits neither Piece::Text nor Piece::Logprob.
        let mut stops = TextStops::new(&frontend, vec!["close".into()]).unwrap();
        stops.track(&frontend);
        let (pieces, matched) = stops.push_logprob(0, value(0), false).unwrap();
        assert!(!matched);
        assert_eq!(logprob_tokens(&pieces), vec![0]);
        assert_eq!(text(pieces), "hello");
        let (pieces, matched) = stops.push_logprob(close_id, value(close_id), false).unwrap();
        assert!(matched);
        assert!(logprob_tokens(&pieces).is_empty());
        assert!(pieces.is_empty());

        // Multi-token span (`<0xE4>` followed by clipped `<|close|>`): emits only `<0xE4>`'s
        // logprob and replacement char, excluding `<|close|>`'s logprob and prefix.
        let mut stops = TextStops::new(&frontend, vec!["close".into()]).unwrap();
        stops.track(&frontend);
        assert_eq!(stops.push_logprob(2, value(2), false).unwrap().1, false);
        let (pieces, matched) = stops.push_logprob(close_id, value(close_id), false).unwrap();
        assert!(matched);
        assert_eq!(logprob_tokens(&pieces), vec![2]);
        assert_eq!(text(pieces), "\u{fffd}");

        // Multi-token span with a silent token before clipped `<|close|>` (`<0xE4>`, silent eos,
        // `<|close|>`): retains `<0xE4>` and silent eos logprobs while excluding `<|close|>`.
        let mut stops = TextStops::new(&frontend, vec!["close".into()]).unwrap();
        stops.track(&frontend);
        assert_eq!(stops.push_logprob(2, value(2), false).unwrap().1, false);
        assert_eq!(stops.push_logprob(eos_id, value(eos_id), true).unwrap().1, false);
        let (pieces, matched) = stops.push_logprob(close_id, value(close_id), false).unwrap();
        assert!(matched);
        assert_eq!(logprob_tokens(&pieces), vec![2, eos_id]);
        assert_eq!(text(pieces), "\u{fffd}");

        // End-to-end with `OutputPipeline` (XTML): stopping inside `<|close|>` emits only
        // ordinary content.
        let mut stops = TextStops::new(&frontend, vec!["close".into()]).unwrap();
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(crate::model::contract::ToolParser {
            kind: crate::model::contract::ToolParserKind::Xtml,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let mut parser = crate::output::OutputPipeline::new(crate::output::OutputConfig {
            syntax,
            control_tokens: vec![(close_id, "<|close|>".into())],
            structured_allows_tools: false,
            content: crate::output::tagged::OutputConfig {
                structured: false,
                start: crate::output::tagged::OutputStart::Content,
                tools: vec![],
            },
            structured_allows_tools: false,
        });
        let mut content = String::new();
        for token in [0, close_id] {
            let (pieces, matched) = stops.push(token).unwrap();
            for piece in pieces {
                let events = match piece {
                    crate::output::Piece::Token(id) => {
                        parser.push(crate::output::Input::Token(id)).unwrap()
                    }
                    crate::output::Piece::Text(t) => {
                        parser.push(crate::output::Input::Text(&t)).unwrap()
                    }
                    crate::output::Piece::Logprob(_) => vec![],
                };
                for event in events {
                    if let crate::output::Event::Content(t) = event {
                        content.push_str(&t);
                    }
                }
            }
            if matched {
                break;
            }
        }
        for event in parser.finish(crate::output::Termination::UserStop).unwrap() {
            if let crate::output::Event::Content(t) = event {
                content.push_str(&t);
            }
        }
        assert_eq!(content, "hello");
    }

    #[test]
    fn string_stops_match_legacy_oracle_across_exhaustive_tie_breaks_and_unicode() {
        // Explicit tricky overlap, prefix/suffix, and duplicate cases across all partitions.
        let tricky_cases: &[(&[&str], &str)] = &[
            (&["abc", "b"], "abc"),
            (&["b", "ab"], "ab"),
            (&["a", "ab"], "ab"),
            (&["ab", "ab"], "ab"),
            (&["aa", "aaa"], "aaaa"),
            (&["bc", "abc", "abcd"], "xabcd"),
            (&["€x", "‚y"], "a‚€‚€x"),
            (&["e\u{0301}!", "\u{0301}!"], "cafe\u{0301}!z"),
            (&["👨\u{200d}👩\u{200d}👧", "👩\u{200d}👧"], "hi👨\u{200d}👩\u{200d}👧end"),
        ];
        for &(stops_raw, input) in tricky_cases {
            let stops_vec: Vec<String> = stops_raw.iter().map(|s| (*s).to_owned()).collect();
            let boundaries: Vec<usize> = input
                .char_indices()
                .map(|(i, _)| i)
                .chain(std::iter::once(input.len()))
                .collect();
            let num_cuts = boundaries.len().saturating_sub(2);
            let max_mask = 1usize << num_cuts.min(10);
            for mask in 0..max_mask {
                let mut fast = BufferedStringStops::new(stops_vec.clone()).unwrap();
                let mut legacy = LegacyStringStops::new(stops_vec.clone()).unwrap();
                let mut start = 0;
                for c in 0..num_cuts {
                    if mask & (1 << (c % 10)) != 0 {
                        let end = boundaries[c + 1];
                        assert_eq!(fast.push(&input[start..end]), legacy.push(&input[start..end]));
                        assert_eq!(fast.matched(), legacy.matched.as_deref());
                        start = end;
                    }
                }
                assert_eq!(fast.push(&input[start..]), legacy.push(&input[start..]));
                assert_eq!(fast.matched(), legacy.matched.as_deref());
                // Also verify post-match idempotence and empty chunks.
                assert_eq!(fast.push(""), legacy.push(""));
                assert_eq!(fast.push("tail"), legacy.push("tail"));
                assert_eq!(fast.finish(), legacy.finish());
                assert_eq!(fast.matched(), legacy.matched.as_deref());
            }
        }

        // 2,500 randomized multi-byte Unicode & ASCII traces against frozen legacy oracle.
        let mut state: u64 = 0xfeed_face_dead_beef;
        let mut next = || -> usize {
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            (z ^ (z >> 31)) as usize
        };
        let alphabet: &[&str] = &["a", "b", "c", "é", "€", "‚", "世", "界", "🔥", "\n", "\u{0301}"];
        for case in 0..2500 {
            let pool = if case % 3 == 0 { 3 } else { alphabet.len() };
            let num_stops = next() % 5;
            let mut stops_vec = Vec::with_capacity(num_stops);
            for _ in 0..num_stops {
                let len = 1 + (next() % 7);
                let mut s = String::new();
                for _ in 0..len {
                    s.push_str(alphabet[next() % pool]);
                }
                stops_vec.push(s);
            }
            let mut fast = BufferedStringStops::new(stops_vec.clone()).unwrap();
            let mut legacy = LegacyStringStops::new(stops_vec).unwrap();
            let chunks = 1 + (next() % 28);
            for chunk_idx in 0..chunks {
                let chunk_chars = next() % 6;
                let mut chunk = String::new();
                for _ in 0..chunk_chars {
                    chunk.push_str(alphabet[next() % pool]);
                }
                assert_eq!(
                    fast.push(&chunk),
                    legacy.push(&chunk),
                    "string mismatch at case={case} chunk={chunk_idx}"
                );
                assert_eq!(fast.matched(), legacy.matched.as_deref());
            }
            assert_eq!(fast.finish(), legacy.finish(), "finish mismatch at case={case}");
            assert_eq!(fast.matched(), legacy.matched.as_deref());
        }
    }

    #[test]
    fn string_stops_linear_under_4096_byte_adversarial_near_match() {
        let mut stop = "a".repeat(4095);
        stop.push('b');
        let mut stops = StringStops::new(vec![stop]).unwrap();
        let chunk = "a".repeat(64);
        let mut visible_total = 0usize;
        for _ in 0..1500 {
            let (vis, hit) = stops.push_len(&chunk);
            assert!(!hit);
            visible_total += vis;
        }
        // 1500 * 64 = 96,000 bytes fed; 4,095 bytes held.
        assert_eq!(visible_total, 96_000 - 4095);
        // Now trigger match on the very next byte.
        let (vis, hit) = stops.push_len("bTAIL");
        assert!(hit);
        assert_eq!(vis, 0);
        assert_eq!(stops.finish_len(), 0);
        assert_eq!(stops.matched.as_deref().map(str::len), Some(4096));
    }

    #[test]
    #[ignore = "CPU release microbenchmark; run with --release -- --ignored --nocapture"]
    fn bench_stops_scaling_legacy_vs_automaton() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1. Disabled stops (100k chunks)
        let n_disabled = 100_000usize;
        let mut leg_d = LegacyStringStops::new(vec![]).unwrap();
        let t0 = Instant::now();
        for _ in 0..n_disabled {
            black_box(leg_d.push("hello "));
        }
        let leg_d_ns = t0.elapsed().as_nanos() as f64 / n_disabled as f64;

        let mut fast_d = StringStops::new(vec![]).unwrap();
        let t0 = Instant::now();
        for _ in 0..n_disabled {
            black_box(fast_d.push_len("hello "));
        }
        let fast_d_ns = t0.elapsed().as_nanos() as f64 / n_disabled as f64;
        println!(
            "STOPS_DISABLED: legacy={leg_d_ns:.1} ns/chunk fast={fast_d_ns:.1} ns/chunk speedup={:.2}x",
            leg_d_ns / fast_d_ns.max(0.1)
        );

        // 2. Typical 4 realistic delimiter stops (50k chunks of 8 bytes)
        let typical: Vec<String> = vec![
            "<|im_end|>".into(),
            "\n\nUser:".into(),
            "\n```\n".into(),
            "</s>".into(),
        ];
        let n_typ = 50_000usize;
        let mut leg_t = LegacyStringStops::new(typical.clone()).unwrap();
        let t0 = Instant::now();
        for i in 0..n_typ {
            let chunk = if i % 8 == 0 { "\n`code " } else { "token_ab" };
            black_box(leg_t.push(chunk));
        }
        let leg_t_ns = t0.elapsed().as_nanos() as f64 / n_typ as f64;

        let mut fast_t = StringStops::new(typical).unwrap();
        let t0 = Instant::now();
        for i in 0..n_typ {
            let chunk = if i % 8 == 0 { "\n`code " } else { "token_ab" };
            black_box(fast_t.push_len(chunk));
        }
        let fast_t_ns = t0.elapsed().as_nanos() as f64 / n_typ as f64;
        println!(
            "STOPS_TYPICAL_4: legacy={leg_t_ns:.1} ns/chunk fast={fast_t_ns:.1} ns/chunk speedup={:.2}x",
            leg_t_ns / fast_t_ns.max(0.1)
        );

        // 3. Adversarial scaling curve: stop = "a"^(L-1) + "b", stream = 2000 chunks of "a"*16
        let chunk16 = "a".repeat(16);
        let chunks = 2_000usize;
        for len in [32usize, 64, 128, 256, 512, 1024, 2048, 4096] {
            let mut stop = "a".repeat(len - 1);
            stop.push('b');
            let mut leg = LegacyStringStops::new(vec![stop.clone()]).unwrap();
            let t0 = Instant::now();
            for _ in 0..chunks {
                black_box(leg.push(&chunk16));
            }
            let leg_ns = t0.elapsed().as_nanos() as f64 / chunks as f64;

            let mut fast = StringStops::new(vec![stop]).unwrap();
            let t0 = Instant::now();
            for _ in 0..chunks {
                black_box(fast.push_len(&chunk16));
            }
            let fast_ns = t0.elapsed().as_nanos() as f64 / chunks as f64;
            println!(
                "STOPS_ADVERSARIAL L={len:4}: legacy={leg_ns:10.1} ns/chunk fast={fast_ns:6.1} ns/chunk speedup={:7.1}x",
                leg_ns / fast_ns.max(0.1)
            );
        }

        // 4. Max 16x64 shared-prefix TokenStops (20k tokens)
        let mut seqs = Vec::with_capacity(MAX_TOKEN_STOP_SEQUENCES);
        for i in 0..MAX_TOKEN_STOP_SEQUENCES {
            let mut seq = vec![7u32; MAX_TOKEN_STOP_LEN - 1];
            seq.push(100 + i as u32);
            seqs.push(seq);
        }
        let n_tok = 20_000usize;
        // Local legacy copy for TokenStops
        let mut leg_held = Vec::with_capacity(64);
        let t0 = Instant::now();
        for _ in 0..n_tok {
            leg_held.push(7u32);
            let retain = seqs
                .iter()
                .flat_map(|sequence| {
                    (1..sequence.len())
                        .rev()
                        .filter(|length| leg_held.ends_with(&sequence[..*length]))
                        .take(1)
                })
                .max()
                .unwrap_or(0);
            let vis: Vec<u32> = leg_held.drain(..leg_held.len() - retain).collect();
            black_box(vis);
        }
        let leg_tok_ns = t0.elapsed().as_nanos() as f64 / n_tok as f64;

        let mut fast_tok = TokenStops::new(seqs, 256).unwrap();
        let mut scratch = Vec::with_capacity(64);
        let t0 = Instant::now();
        for _ in 0..n_tok {
            scratch.clear();
            black_box(fast_tok.push_into(7u32, &mut scratch));
            black_box(&scratch);
        }
        let fast_into_ns = t0.elapsed().as_nanos() as f64 / n_tok as f64;
        println!(
            "TOKEN_STOPS_16x64: legacy={leg_tok_ns:.1} ns/tok fast_push_into={fast_into_ns:.1} ns/tok ({:.2}x)",
            leg_tok_ns / fast_into_ns.max(0.1)
        );

        // 5. Construction + short-output request cost (4 typical stops, 16 chunks; and 1x4096-byte stop, 16 chunks)
        let short_typ: Vec<String> = vec![
            "<|im_end|>".into(),
            "\n\nUser:".into(),
            "\n```\n".into(),
            "</s>".into(),
        ];
        let reqs = 2_000usize;
        let t0 = Instant::now();
        for _ in 0..reqs {
            let mut m = LegacyStringStops::new(short_typ.clone()).unwrap();
            for i in 0..16 {
                let chunk = if i % 4 == 0 { "\n`code " } else { "token_ab" };
                black_box(m.push(chunk));
            }
            black_box(m.finish());
        }
        let leg_short_us = t0.elapsed().as_nanos() as f64 / reqs as f64 / 1000.0;

        let t0 = Instant::now();
        for _ in 0..reqs {
            let mut m = StringStops::new(short_typ.clone()).unwrap();
            for i in 0..16 {
                let chunk = if i % 4 == 0 { "\n`code " } else { "token_ab" };
                black_box(m.push_len(chunk));
            }
            black_box(m.finish_len());
        }
        let fast_short_us = t0.elapsed().as_nanos() as f64 / reqs as f64 / 1000.0;
        println!(
            "STOPS_SHORT_WITH_SETUP_4x: legacy={leg_short_us:.2} us/req fast={fast_short_us:.2} us/req ratio={:.2}x",
            leg_short_us / fast_short_us.max(0.001)
        );

        let long_stop = vec![format!("{}b", "a".repeat(4095))];
        let long_reqs = 500usize;
        let t0 = Instant::now();
        for _ in 0..long_reqs {
            let mut m = LegacyStringStops::new(long_stop.clone()).unwrap();
            for _ in 0..16 {
                black_box(m.push(&chunk16));
            }
            black_box(m.finish());
        }
        let leg_long_setup_us = t0.elapsed().as_nanos() as f64 / long_reqs as f64 / 1000.0;

        let t0 = Instant::now();
        for _ in 0..long_reqs {
            let mut m = StringStops::new(long_stop.clone()).unwrap();
            for _ in 0..16 {
                black_box(m.push_len(&chunk16));
            }
            black_box(m.finish_len());
        }
        let fast_long_setup_us = t0.elapsed().as_nanos() as f64 / long_reqs as f64 / 1000.0;
        println!(
            "STOPS_SHORT_WITH_SETUP_4096B: legacy={leg_long_setup_us:.2} us/req fast={fast_long_setup_us:.2} us/req speedup={:.2}x",
            leg_long_setup_us / fast_long_setup_us.max(0.001)
        );
    }
}
