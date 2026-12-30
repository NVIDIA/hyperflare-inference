/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Reusable output syntax and transport-neutral incremental events.

#[cfg(feature = "server")]
mod argument_tags;
#[cfg(feature = "server")]
mod gemma_call;
#[cfg(feature = "server")]
mod minimax_xml;
#[cfg(feature = "server")]
pub(crate) mod delimited_args;
#[cfg(feature = "server")]
pub mod chatml;
#[cfg(feature = "server")]
mod pipeline;
#[cfg(feature = "server")]
mod recipient;
#[cfg(feature = "server")]
mod tagged_json;
#[cfg(feature = "server")]
pub(crate) mod tml;
pub mod tagged;
#[cfg(any(feature = "server", all(kani, feature = "runtime-core")))]
mod xml_function;
#[cfg(feature = "server")]
mod xtml;
#[cfg(feature = "server")]
pub use pipeline::{OutputConfig, OutputPipeline};

use crate::Result;

#[cfg(any(feature = "server", all(kani, feature = "runtime-core")))]
pub(crate) enum ToolLookup<'a> {
    Found(&'a serde_json::Value),
    Ambiguous,
    NotFound,
}

/// Look up an emitted tool name against registered parser tool definitions,
/// distinguishing ambiguous bare namespaced matches from missing tools.
#[cfg(any(feature = "server", all(kani, feature = "runtime-core")))]
pub(crate) fn lookup_tool_function<'a>(
    tools: &'a [serde_json::Value],
    emitted: &str,
) -> ToolLookup<'a> {
    if let Some(exact) = tools
        .iter()
        .filter_map(|tool| tool.get("function"))
        .find(|function| function.get("name").and_then(serde_json::Value::as_str) == Some(emitted))
    {
        return ToolLookup::Found(exact);
    }
    let mut bare_matches = tools.iter().filter_map(|tool| {
        let function = tool.get("function")?;
        let ns = function.get("namespace")?.as_str()?;
        let full = function.get("name")?.as_str()?;
        let bare = full.strip_prefix(ns)?.strip_prefix("__")?;
        (bare == emitted).then_some(function)
    });
    let Some(first) = bare_matches.next() else {
        return ToolLookup::NotFound;
    };
    if bare_matches.next().is_some() {
        ToolLookup::Ambiguous
    } else {
        ToolLookup::Found(first)
    }
}

/// Resolve an emitted tool name against registered parser tool definitions.
///
/// Exact `function.name` matches always win. Otherwise, if exactly one
/// registered tool carries declared `function.namespace` metadata whose
/// `namespace__bare` name ends in `emitted`, resolve to that unique tool.
/// Ambiguous, un-namespaced, or unknown bare names return `None`.
#[cfg(any(feature = "server", all(kani, feature = "runtime-core")))]
pub(crate) fn resolve_tool_function<'a>(
    tools: &'a [serde_json::Value],
    emitted: &str,
) -> Option<&'a serde_json::Value> {
    match lookup_tool_function(tools, emitted) {
        ToolLookup::Found(function) => Some(function),
        ToolLookup::Ambiguous | ToolLookup::NotFound => None,
    }
}

#[cfg(feature = "server")]
pub(crate) fn resolve_tool_name<'a>(
    tools: &'a [serde_json::Value],
    emitted: &str,
) -> Option<&'a str> {
    resolve_tool_function(tools, emitted)?
        .get("name")
        .and_then(serde_json::Value::as_str)
}

#[cfg(any(feature = "server", all(kani, feature = "runtime-core")))]
pub(crate) fn resolve_tool<'a>(
    tools: &'a [serde_json::Value],
    emitted: &'a str,
) -> (&'a str, Option<&'a serde_json::Value>) {
    let function = resolve_tool_function(tools, emitted);
    let name = function
        .and_then(|f| f.get("name"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or(emitted);
    (name, function)
}

/// Presented token IDs and stable decoded deltas are independent ordered
/// inputs. A token may produce no text or complete UTF-8 bytes emitted by
/// preceding tokens. Runtime stop filtering precedes this interface; raw
/// generation observations retain IDs suppressed by that filtering.
#[derive(Clone, Copy, Debug)]
pub enum Input<'a> {
    Token(u32),
    Text(&'a str),
}

/// Ordered presentation input after worker-owned string-stop filtering.
/// Token IDs accompany only fully visible spans; clipped spans carry text.
#[derive(Clone, Debug, PartialEq)]
pub enum Piece {
    #[cfg(feature = "server")]
    Logprob(crate::server::token_spans::ReturnedLogprob),
    Token(u32),
    Text(String),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Termination {
    Eos,
    OutputLimit,
    UserStop,
    ProtocolStop,
    Cancelled,
    ExecutionError,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    #[cfg(feature = "server")]
    TokenLogprobs(Vec<crate::server::token_spans::ReturnedLogprob>),
    #[cfg(feature = "server")]
    ContentLogprobs(Vec<crate::server::token_spans::ReturnedLogprob>),
    Content(String),
    Reasoning(String),
    ToolBegin {
        index: usize,
        name: String,
        id: Option<String>,
    },
    ToolArguments {
        index: usize,
        text: String,
    },
    ToolEnd {
        index: usize,
    },
}

/// An active protocol frame may end within a decoded span. Its composer owns
/// the remainder and decides which parser receives it.
#[derive(Default)]
pub struct Progress {
    pub events: Vec<Event>,
    pub remainder: Option<String>,
}

pub trait ReasoningParser {
    fn push(&mut self, input: Input<'_>) -> Result<Progress>;
    fn finish(&mut self, cause: Termination) -> Result<Vec<Event>>;
}

pub trait ToolCallParser {
    fn push(&mut self, input: Input<'_>) -> Result<Progress>;
    fn finish(&mut self, cause: Termination) -> Result<Vec<Event>>;
}

/// Concrete associated types keep model selection outside the token loop.
pub trait ModelOutput {
    /// One span per Content event from the latest push/finish, in event order.
    /// Ranges use absolute byte offsets in concatenated Input::Text strings;
    /// token inputs add no bytes. None marks synthetic content without source bytes.
    fn content_spans(&self) -> Vec<Option<std::ops::Range<usize>>>;
    /// Monotonic byte watermark in the same coordinates: future content cannot
    /// refer to earlier bytes. Attribution entries starting below this watermark
    /// may be discarded after processing the latest events and their spans.
    fn consumed_bytes(&self) -> usize;
    type Config;
    fn new(config: Self::Config) -> Self;
    #[cfg(feature = "server")]
    fn grammar_envelope(_: &Self::Config) -> Option<crate::grammar::OutputEnvelope> {
        None
    }
    fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>>;
    fn finish(&mut self, cause: Termination) -> Result<Vec<Event>>;
}

#[cfg(feature = "server")]
pub(crate) mod dsml;
