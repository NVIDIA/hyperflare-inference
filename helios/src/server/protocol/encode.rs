/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::Protocol;
use crate::{
    Result,
    output::{Event, Termination},
    server::{
        inference::{Tool, ToolChoice},
        output::{Accumulator, Block, Change, ChatDelta, ResponseOutput, drops_unfinished_call},
        runtime::RequestTimings,
    },
};
use serde::{Serialize, Serializer};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub(super) fn thinking_signature(text: &str) -> String {
    format!("flare-thinking-v1:{:x}", Sha256::digest(text.as_bytes()))
}

fn responses_tool_entry(tool: &Tool) -> Value {
    let mut entry = if tool.custom {
        let format = match &tool.grammar {
            Some(grammar) => json!({
                "type": "grammar",
                "syntax": grammar.syntax,
                "definition": grammar.source,
            }),
            None => json!({"type": "text"}),
        };
        json!({
            "type": "custom",
            "name": tool.name,
            "format": format,
        })
    } else {
        json!({
            "type": "function",
            "name": tool.name,
            "parameters": if tool.declared_parameters {
                tool.parameters.clone()
            } else {
                Value::Null
            },
            "strict": tool.strict,
        })
    };
    if !tool.description.is_empty() {
        entry["description"] = json!(tool.description);
    }
    entry
}
fn build_responses_tools(tools: &[Tool]) -> Value {
    let mut out: Vec<Value> = Vec::new();
    let mut namespaces: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for tool in tools {
        let entry = responses_tool_entry(tool);
        if let Some(ns) = tool.namespace.as_deref() {
            if let Some(&index) = namespaces.get(ns) {
                out[index]["tools"].as_array_mut().unwrap().push(entry);
            } else {
                namespaces.insert(ns, out.len());
                out.push(json!({
                    "type": "namespace",
                    "name": ns,
                    "description": tool.namespace_description.as_deref().unwrap_or(""),
                    "tools": [entry],
                }));
            }
        } else {
            out.push(entry);
        }
    }
    Value::Array(out)
}
/// Pure-value JSON frame payload: hot streaming frames store their directly
/// serialized JSON string and stream metadata without constructing a
/// `serde_json::Value` DOM unless a caller mutates `frame.data_mut()`.
#[derive(Clone, Debug)]
pub(crate) enum FrameData {
    Value(Value),
    Serialized {
        json: String,
        has_stream_text: bool,
        sequence_number: Option<u64>,
        is_chat_finish: bool,
    },
}

impl FrameData {
    fn from_serialized(
        json: String,
        has_stream_text: bool,
        sequence_number: Option<u64>,
    ) -> Self {
        Self::Serialized {
            json,
            has_stream_text,
            sequence_number,
            is_chat_finish: false,
        }
    }

    fn from_value(value: Value) -> Self {
        Self::Value(value)
    }

    fn into_json_string(self) -> String {
        match self {
            Self::Serialized { json, .. } => json,
            Self::Value(value) => value.to_string(),
        }
    }

    fn as_value_mut(&mut self) -> &mut Value {
        if let Self::Serialized { json, .. } = self {
            let value = serde_json::from_str::<Value>(json).unwrap_or(Value::Null);
            *self = Self::Value(value);
        }
        match self {
            Self::Value(value) => value,
            Self::Serialized { .. } => unreachable!(),
        }
    }

    #[cfg(test)]
    pub(crate) fn to_value(&self) -> Value {
        match self {
            Self::Value(value) => value.clone(),
            Self::Serialized { json, .. } => {
                serde_json::from_str::<Value>(json).unwrap_or(Value::Null)
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn is_serialized_only(&self) -> bool {
        matches!(self, Self::Serialized { .. })
    }
}

#[cfg(test)]
impl PartialEq<Value> for FrameData {
    fn eq(&self, other: &Value) -> bool {
        self.to_value() == *other
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Frame {
    pub event: Option<&'static str>,
    pub data: FrameData,
    pub done: bool,
}

impl Frame {
    pub(crate) fn json(data: Value) -> Self {
        Self {
            event: None,
            data: FrameData::from_value(data),
            done: false,
        }
    }

    fn named(name: &'static str, data: Value) -> Self {
        Self {
            event: Some(name),
            data: FrameData::from_value(data),
            done: false,
        }
    }

    fn serialized<T: Serialize>(
        event: Option<&'static str>,
        payload: &T,
        capacity_hint: usize,
        has_stream_text: bool,
        sequence_number: Option<u64>,
    ) -> Self {
        let mut buf = Vec::with_capacity(capacity_hint);
        serde_json::to_writer(&mut buf, payload)
            .expect("infallible serialization of streaming frame view");
        let json = String::from_utf8(buf).expect("serde_json emits valid UTF-8");
        Self {
            event,
            data: FrameData::from_serialized(json, has_stream_text, sequence_number),
            done: false,
        }
    }

    fn done_frame() -> Self {
        Self {
            event: None,
            data: FrameData::from_value(Value::Null),
            done: true,
        }
    }

    pub(crate) fn has_stream_text(&self) -> bool {
        match &self.data {
            FrameData::Serialized { has_stream_text, .. } => *has_stream_text,
            FrameData::Value(value) => crate::server::latency::stream_text(value),
        }
    }

    pub(crate) fn sequence_number(&self) -> Option<u64> {
        match &self.data {
            FrameData::Serialized { sequence_number, .. } => *sequence_number,
            FrameData::Value(value) => value.get("sequence_number").and_then(Value::as_u64),
        }
    }

    pub(crate) fn is_responses_terminal(&self) -> bool {
        match &self.data {
            FrameData::Serialized { .. } => {
                matches!(
                    self.event,
                    Some("response.completed" | "response.incomplete")
                )
            }
            FrameData::Value(value) => matches!(
                value.get("type").and_then(Value::as_str),
                Some("response.completed" | "response.incomplete")
            ),
        }
    }

    fn with_chat_finish(mut self, finish: bool) -> Self {
        if let FrameData::Serialized {
            ref mut is_chat_finish,
            ..
        } = self.data
        {
            *is_chat_finish = finish;
        }
        self
    }

    pub(crate) fn is_chat_finish_frame(&self) -> bool {
        match &self.data {
            FrameData::Serialized { is_chat_finish, .. } => *is_chat_finish,
            FrameData::Value(value) => value["choices"][0]["finish_reason"].is_string(),
        }
    }

    pub(crate) fn data_mut(&mut self) -> &mut Value {
        self.data.as_value_mut()
    }

    pub(crate) fn into_json_text(self) -> String {
        self.data.into_json_string()
    }

    pub fn sse(self) -> axum::response::sse::Event {
        let mut event = axum::response::sse::Event::default();
        if let Some(name) = self.event {
            event = event.event(name);
        }
        event.data(if self.done {
            "[DONE]".to_owned()
        } else {
            self.data.into_json_string()
        })
    }
}

#[derive(Clone, Copy, Serialize)]
struct MultimodalTokensView {
    image: usize,
}

#[derive(Clone, Copy, Serialize)]
struct PromptTokensDetailsView {
    cached_tokens: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    multimodal_tokens: Option<MultimodalTokensView>,
}

#[derive(Clone, Copy, Serialize)]
struct CompletionTokensDetailsView {
    reasoning_tokens: u64,
}

#[derive(Clone, Copy, Serialize)]
struct ChatCompletionsUsageView {
    prompt_tokens: usize,
    completion_tokens: u64,
    total_tokens: u64,
    prompt_tokens_details: PromptTokensDetailsView,
    #[serde(skip_serializing_if = "Option::is_none")]
    completion_tokens_details: Option<CompletionTokensDetailsView>,
}

#[derive(Clone, Copy)]
enum OptionalUsageView {
    Omit,
    Null,
    Present(ChatCompletionsUsageView),
}

impl OptionalUsageView {
    fn is_omit(&self) -> bool {
        matches!(self, Self::Omit)
    }
}

impl Serialize for OptionalUsageView {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Self::Omit | Self::Null => serializer.serialize_none(),
            Self::Present(usage) => usage.serialize(serializer),
        }
    }
}

#[derive(Serialize)]
struct EmptyObjectView {}

#[derive(Serialize)]
struct ChatRoleDeltaView {
    role: &'static str,
    content: &'static str,
}

#[derive(Serialize)]
struct ChatContentDeltaView<'a> {
    content: &'a str,
}

#[derive(Serialize)]
struct ChatReasoningDeltaView<'a> {
    reasoning_content: &'a str,
}

#[derive(Serialize)]
struct ChatToolBeginFnView<'a> {
    name: &'a str,
    arguments: &'static str,
}

#[derive(Serialize)]
struct ChatToolBeginItemView<'a> {
    index: usize,
    id: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    function: ChatToolBeginFnView<'a>,
}

#[derive(Serialize)]
struct ChatToolBeginDeltaView<'a> {
    tool_calls: [ChatToolBeginItemView<'a>; 1],
}

#[derive(Serialize)]
struct ChatToolArgsFnView<'a> {
    arguments: &'a str,
}

#[derive(Serialize)]
struct ChatToolArgsItemView<'a> {
    index: usize,
    function: ChatToolArgsFnView<'a>,
}

#[derive(Serialize)]
struct ChatToolArgsDeltaView<'a> {
    tool_calls: [ChatToolArgsItemView<'a>; 1],
}

#[derive(Serialize)]
struct ChatChoiceView<'a, D: Serialize> {
    index: usize,
    delta: D,
    finish_reason: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<&'a Value>,
}

#[derive(Serialize)]
struct ChatChunkView<'a, D: Serialize> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [ChatChoiceView<'a, D>; 1],
    #[serde(skip_serializing_if = "OptionalUsageView::is_omit")]
    usage: OptionalUsageView,
}

#[derive(Serialize)]
struct CompletionsChoiceView<'a> {
    index: usize,
    text: &'a str,
    logprobs: Option<&'a Value>,
    finish_reason: Option<&'a str>,
}

#[derive(Serialize)]
struct CompletionsChunkView<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [CompletionsChoiceView<'a>; 1],
    #[serde(skip_serializing_if = "OptionalUsageView::is_omit")]
    usage: OptionalUsageView,
}

#[derive(Serialize)]
struct UsageOnlyChunkView<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [EmptyObjectView; 0],
    usage: ChatCompletionsUsageView,
}

#[derive(Serialize)]
struct MessagesTextDeltaView<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    text: &'a str,
}

#[derive(Serialize)]
struct MessagesThinkingDeltaView<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    thinking: &'a str,
}

#[derive(Serialize)]
struct MessagesJsonDeltaView<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    partial_json: &'a str,
}

#[derive(Serialize)]
struct MessagesSignatureDeltaView<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    signature: &'a str,
}

#[derive(Serialize)]
struct MessagesBlockDeltaFrameView<D: Serialize> {
    index: usize,
    delta: D,
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Serialize)]
struct MessagesBlockStopFrameView {
    index: usize,
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Serialize)]
struct MessagesStopFrameView {
    #[serde(rename = "type")]
    kind: &'static str,
}

struct ResponsesItemId<'a>(&'a str, usize);

impl Serialize for ResponsesItemId<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.collect_str(&format_args!("item_{}_{}", self.0, self.1))
    }
}

#[derive(Serialize)]
struct ResponsesTextDeltaFrameView<'a> {
    item_id: ResponsesItemId<'a>,
    output_index: usize,
    delta: &'a str,
    content_index: usize,
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<&'a [Value]>,
}

#[derive(Serialize)]
struct ResponsesToolArgsDeltaFrameView<'a> {
    item_id: ResponsesItemId<'a>,
    output_index: usize,
    delta: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
}
#[derive(Clone, Default)]
struct Usage {
    generated: u32,
    cached: u64,
    reasoning: u32,
    /// The runtime ended the choice's generation as cancelled.
    cancelled: bool,
}
#[derive(Clone, Copy, Default)]
pub(crate) struct PromptUsage {
    pub tokens: usize,
    pub image_tokens: usize,
}

pub(super) fn duration_ms(start: Option<u64>, end: Option<u64>) -> f64 {
    match (start, end) {
        (Some(start), Some(end)) if end >= start => (end - start) as f64 / 1_000_000.0,
        _ => 0.0,
    }
}

pub(super) fn finite_ratio(numerator: f64, denominator: f64) -> f64 {
    if !numerator.is_finite() || !denominator.is_finite() || denominator <= 0.0 {
        return 0.0;
    }
    let value = numerator / denominator;
    if value.is_finite() { value } else { 0.0 }
}

pub(crate) struct Encoder {
    logprob_format: Option<(crate::server::inference::LogprobOptions, std::sync::Arc<crate::frontend::Frontend>)>,
    logprob_entries: Vec<Vec<crate::server::logprobs::Formatted>>,
    part_logprobs: Vec<Vec<Value>>,
    prompt_format: Option<(usize, std::sync::Arc<crate::frontend::Frontend>)>,
    prompt_values: Vec<Vec<Value>>,
    prompt_legacy: Vec<Value>,
    prompt_positions: Vec<usize>,
    prompt_offsets: Vec<usize>,
    echo_offsets: Vec<usize>,
    echo_logprobs: bool,
    streaming: bool,
    pub protocol: Protocol,
    pub id: String,
    pub model: String,
    pub created: u64,
    pub include_usage: bool,
    continuous_usage: bool,
    pub outputs: Vec<ResponseOutput>,
    chats: Vec<Accumulator>,
    tools: Vec<Tool>,
    tool_choice: ToolChoice,
    parallel_tool_calls: bool,
    tool_limit_reached: Vec<bool>,
    tool_grammars: std::collections::HashMap<String, crate::grammar::TextGrammar>,
    strict_validators: std::collections::HashMap<String, crate::grammar::TextGrammar>,
    pending_strict_calls: Vec<Option<(usize, String, Option<String>, String)>>,
    prompts: Vec<PromptUsage>,
    choices_per_prompt: usize,
    usage: Vec<Usage>,
    timings: Vec<RequestTimings>,
    suppress_timings: bool,
    reasons: Vec<Option<&'static str>>,
    stop: Option<String>,
    sequence: u64,
    metadata: Value,
    responses_tools: Value,
    text_format: Option<Value>,
    completed_items: usize,
    incomplete_item: Option<usize>,
    previous_response_id: Option<String>,
    store: bool,
}
impl Encoder {
    pub fn new(
        protocol: Protocol,
        id: String,
        model: String,
        created: u64,
        choices_per_prompt: usize,
        prompts: Vec<PromptUsage>,
        tools: Vec<Tool>,
        tool_choice: ToolChoice,
        parallel_tool_calls: bool,
        include_usage: bool,
        metadata: Value,
    ) -> Self {
        let choices = prompts.len() * choices_per_prompt;
        let responses_tools = if protocol == Protocol::Responses {
            build_responses_tools(&tools)
        } else {
            Value::Null
        };
        Self {
            protocol,
            logprob_format: None,
            logprob_entries: vec![vec![]; choices],
            part_logprobs: vec![],
            prompt_format: None,
            prompt_values: vec![],
            prompt_legacy: vec![],
            prompt_positions: vec![],
            prompt_offsets: vec![],
            echo_offsets: vec![],
            echo_logprobs: false,
            streaming: false,
            chats: (0..choices)
                .map(|i| Accumulator::new(format!("{id}_{i}")))
                .collect(),
            outputs: (0..choices).map(|_| ResponseOutput::default()).collect(),
            usage: vec![Usage::default(); choices],
            timings: vec![RequestTimings::default(); choices],
            suppress_timings: false,
            reasons: vec![None; choices],
            id,
            model,
            created,
            tools,
            tool_choice,
            parallel_tool_calls,
            tool_limit_reached: vec![false; choices],
            tool_grammars: Default::default(),
            strict_validators: Default::default(),
            pending_strict_calls: vec![None; choices],
            prompts,
            choices_per_prompt,
            include_usage,
            continuous_usage: false,
            stop: None,
            sequence: 0,
            metadata,
            responses_tools,
            text_format: None,
            completed_items: 0,
            incomplete_item: None,
            previous_response_id: None,
            store: false,
        }
    }
    pub fn set_previous_response_id(&mut self, previous_response_id: Option<String>) {
        self.previous_response_id = previous_response_id;
    }
    pub fn set_store(&mut self, store: bool) {
        self.store = store;
    }
    pub fn assistant_message(&self) -> Option<crate::server::inference::Message> {
        use crate::server::inference::{Message, Part, Role};
        let mut parts = Vec::new();
        for block in &self.outputs[0].blocks {
            match block {
                Block::Text(text) => parts.push(Part::Text(text.clone())),
                Block::Reasoning(text) => parts.push(Part::Reasoning(text.clone())),
                Block::Tool {
                    id,
                    name,
                    arguments,
                    ..
                } => {
                    let parsed = serde_json::from_str::<Value>(arguments)
                        .ok()
                        .filter(Value::is_object)
                        .unwrap_or_else(|| json!({}));
                    let is_custom = self.tool(name).is_some_and(|t| t.custom);
                    parts.push(Part::ToolCall {
                        id: Some(id.clone()),
                        name: name.clone(),
                        arguments: parsed,
                        arguments_source: (!is_custom).then(|| arguments.clone()),
                    });
                }
            }
        }
        (!parts.is_empty()).then_some(Message {
            role: Role::Assistant,
            parts,
            phase: None,
        })
    }
    pub fn set_text_format(&mut self, format: Option<Value>) {
        self.text_format = format;
    }
    pub fn set_tool_grammars(
        &mut self,
        grammars: std::collections::HashMap<String, crate::grammar::TextGrammar>,
    ) {
        self.tool_grammars = grammars;
    }
    pub(crate) fn set_strict_validators(
        &mut self,
        validators: std::collections::HashMap<String, crate::grammar::TextGrammar>,
    ) {
        self.strict_validators = validators;
    }
    pub fn set_logprobs(&mut self, options: Option<crate::server::inference::LogprobOptions>, frontend: std::sync::Arc<crate::frontend::Frontend>, streaming: bool) {
        self.logprob_format = options.map(|options| (options, frontend));
        self.streaming = streaming;
    }
    pub fn set_prompt_logprobs(&mut self, top: Option<usize>, frontend: std::sync::Arc<crate::frontend::Frontend>,
        echo: bool, echo_offsets: Vec<usize>) {
        if top.is_none() { return; }
        let choices = self.outputs.len();
        self.prompt_values = vec![vec![]; choices];
        self.prompt_positions = vec![0; choices];
        self.prompt_offsets = vec![0; choices];
        if echo {
            self.prompt_legacy = vec![json!({"tokens":[],"token_logprobs":[],"top_logprobs":[],"text_offset":[]}); choices];
        }
        self.prompt_format = top.map(|top| (top, frontend));
        self.echo_logprobs = echo;
        self.echo_offsets = echo_offsets;
    }

    pub fn prompt_logprobs(&mut self, index: usize, start: usize, tokens: &[u32],
        values: &[Option<crate::execution::PromptLogprobs>]) -> Result<Vec<Frame>> {
        if self.prompt_positions[index] != start { return Err("prompt logprob chunks are out of order".into()); }
        let (top, frontend) = self.prompt_format.as_ref().ok_or("unexpected prompt logprobs")?;
        let token_ids = self.logprob_format.as_ref().is_some_and(|(o, _)| o.token_ids);
        let (dictionaries, mut legacy) = crate::server::logprobs::prompt(tokens, values, *top,
            token_ids, frontend, &mut self.prompt_offsets[index], self.echo_logprobs)?;
        self.prompt_positions[index] += tokens.len();
        if self.echo_logprobs {
            let requested = self.logprob_format.as_ref().unwrap().0.top;
            if requested != *top {
                let mut offset = legacy["text_offset"][0].as_u64().unwrap_or(0) as usize;
                legacy = crate::server::logprobs::prompt(tokens, values, requested, token_ids, frontend, &mut offset, true)?.1;
            }
        }
        if !self.streaming {
            self.prompt_values[index].extend(dictionaries);
            if self.echo_logprobs { crate::server::logprobs::append_legacy(&mut self.prompt_legacy[index], legacy); }
            return Ok(vec![]);
        }
        debug_assert_eq!(self.protocol, Protocol::Completions);
        let frame = self.completions_chunk_frame(index, "", Some(&legacy), None);
        Ok(vec![frame])
    }

    pub fn set_continuous_usage(&mut self, enabled: bool) {
        self.continuous_usage = self.include_usage && enabled;
    }

    /// Count raw generated tokens before text decoding can merge or hide them.
    pub fn observe_generated_token(&mut self, index: usize) {
        self.usage[index].generated += 1;
    }
    /// Record the reused prompt tokens finalized when a choice produces its
    /// first token so streaming usage reports cache hits before `finish`.
    pub fn report_cached_tokens(&mut self, index: usize, cached: u64) {
        self.usage[index].cached = cached;
    }
    pub fn report_timings(&mut self, index: usize, timings: RequestTimings) {
        self.timings[index] = timings;
    }

    pub fn finished_with_tool_calls(&self, index: usize) -> bool {
        self.reasons[index] == Some("tool_calls")
    }

    /// Record how many of a choice's generated tokens the output pipeline
    /// published as reasoning. The count is absolute, so streaming usage can
    /// refresh it with the decoder's running total on every chunk.
    pub fn report_reasoning_tokens(&mut self, index: usize, tokens: u32) {
        self.usage[index].reasoning = tokens;
    }
    fn named(&mut self, name: &'static str, mut data: Value) -> Frame {
        data["type"] = json!(name);
        if self.protocol == Protocol::Responses {
            data["sequence_number"] = json!(self.sequence);
            self.sequence += 1;
        }
        Frame::named(name, data)
    }

    fn next_responses_sequence(&mut self) -> u64 {
        let seq = self.sequence;
        self.sequence += 1;
        seq
    }
    pub fn tool_limit_reached(&self, index: usize) -> bool {
        self.tool_limit_reached[index]
    }
    #[cfg(test)]
    pub(super) fn set_tool_limit_reached(&mut self, index: usize, reached: bool) {
        self.tool_limit_reached[index] = reached;
    }

    fn chat_completions_usage_view(&self) -> ChatCompletionsUsageView {
        let prompt_tokens: usize = self.prompts.iter().map(|p| p.tokens).sum();
        let image_tokens: usize = self.prompts.iter().map(|p| p.image_tokens).sum();
        let generated: u64 = self.usage.iter().map(|u| u.generated as u64).sum();
        let reasoning: u64 = self.usage.iter().map(|u| u.reasoning as u64).sum();
        let cached = self.cached_tokens();
        ChatCompletionsUsageView {
            prompt_tokens,
            completion_tokens: generated,
            total_tokens: prompt_tokens as u64 + generated,
            prompt_tokens_details: PromptTokensDetailsView {
                cached_tokens: cached,
                multimodal_tokens: (image_tokens > 0)
                    .then_some(MultimodalTokensView { image: image_tokens }),
            },
            completion_tokens_details: (self.protocol == Protocol::Chat)
                .then_some(CompletionTokensDetailsView {
                    reasoning_tokens: reasoning,
                }),
        }
    }

    fn optional_usage_view(&self) -> OptionalUsageView {
        if !self.include_usage {
            OptionalUsageView::Omit
        } else if self.continuous_usage {
            OptionalUsageView::Present(self.chat_completions_usage_view())
        } else {
            OptionalUsageView::Null
        }
    }

    fn chat_chunk_frame<D: Serialize>(
        &self,
        index: usize,
        delta: D,
        finish_reason: Option<&str>,
        logprobs: Option<&Value>,
        has_stream_text: bool,
        text_len_hint: usize,
    ) -> Frame {
        let usage = self.optional_usage_view();
        Self::serialize_chat_chunk(
            &self.id,
            self.created,
            &self.model,
            index,
            delta,
            finish_reason,
            logprobs,
            usage,
            has_stream_text,
            text_len_hint,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn serialize_chat_chunk<D: Serialize>(
        id: &str,
        created: u64,
        model: &str,
        index: usize,
        delta: D,
        finish_reason: Option<&str>,
        logprobs: Option<&Value>,
        usage: OptionalUsageView,
        has_stream_text: bool,
        text_len_hint: usize,
    ) -> Frame {
        let view = ChatChunkView {
            id,
            object: "chat.completion.chunk",
            created,
            model,
            choices: [ChatChoiceView {
                index,
                delta,
                finish_reason,
                logprobs,
            }],
            usage,
        };
        let cap = 144 + id.len() + model.len() + text_len_hint;
        Frame::serialized(None, &view, cap, has_stream_text, None)
            .with_chat_finish(finish_reason.is_some())
    }

    fn completions_chunk_frame(
        &self,
        index: usize,
        text: &str,
        logprobs: Option<&Value>,
        finish_reason: Option<&str>,
    ) -> Frame {
        let view = CompletionsChunkView {
            id: &self.id,
            object: "text_completion",
            created: self.created,
            model: &self.model,
            choices: [CompletionsChoiceView {
                index,
                text,
                logprobs,
                finish_reason,
            }],
            usage: self.optional_usage_view(),
        };
        let cap = 144 + self.id.len() + self.model.len() + text.len();
        Frame::serialized(None, &view, cap, !text.is_empty(), None)
    }

    fn usage_only_frame(&self) -> Frame {
        let object = if self.protocol == Protocol::Completions {
            "text_completion"
        } else {
            "chat.completion.chunk"
        };
        let view = UsageOnlyChunkView {
            id: &self.id,
            object,
            created: self.created,
            model: &self.model,
            choices: [],
            usage: self.chat_completions_usage_view(),
        };
        let cap = 224 + self.id.len() + self.model.len();
        Frame::serialized(None, &view, cap, false, None)
    }

    fn responses_delta_frame(
        &mut self,
        index: usize,
        text: &str,
        logprobs: Option<&[Value]>,
    ) -> Option<Frame> {
        match &self.outputs[0].blocks[index] {
            Block::Text(_) => {
                let seq = self.next_responses_sequence();
                let view = ResponsesTextDeltaFrameView {
                    item_id: ResponsesItemId(&self.id, index),
                    output_index: index,
                    delta: text,
                    content_index: 0,
                    kind: "response.output_text.delta",
                    sequence_number: seq,
                    logprobs,
                };
                let cap = 160 + self.id.len() + text.len();
                Some(Frame::serialized(
                    Some("response.output_text.delta"),
                    &view,
                    cap,
                    !text.is_empty(),
                    Some(seq),
                ))
            }
            Block::Reasoning(_) => {
                let seq = self.next_responses_sequence();
                let view = ResponsesTextDeltaFrameView {
                    item_id: ResponsesItemId(&self.id, index),
                    output_index: index,
                    delta: text,
                    content_index: 0,
                    kind: "response.reasoning_text.delta",
                    sequence_number: seq,
                    logprobs: None,
                };
                let cap = 160 + self.id.len() + text.len();
                Some(Frame::serialized(
                    Some("response.reasoning_text.delta"),
                    &view,
                    cap,
                    !text.is_empty(),
                    Some(seq),
                ))
            }
            Block::Tool { name, .. } => {
                if self.tool(name).is_some_and(|t| t.custom) {
                    return None;
                }
                let seq = self.next_responses_sequence();
                let view = ResponsesToolArgsDeltaFrameView {
                    item_id: ResponsesItemId(&self.id, index),
                    output_index: index,
                    delta: text,
                    kind: "response.function_call_arguments.delta",
                    sequence_number: seq,
                };
                let cap = 160 + self.id.len() + text.len();
                Some(Frame::serialized(
                    Some("response.function_call_arguments.delta"),
                    &view,
                    cap,
                    false,
                    Some(seq),
                ))
            }
        }
    }

    pub fn start_choice(&self, index: usize) -> Frame {
        self.chat_chunk_frame(
            index,
            ChatRoleDeltaView {
                role: "assistant",
                content: "",
            },
            None,
            None,
            false,
            32,
        )
    }

    pub fn start(&mut self) -> Vec<Frame> {
        match self.protocol {
            Protocol::Chat => vec![self.start_choice(0)],
            Protocol::Completions => vec![],
            Protocol::Messages => {
                let mut message = self.response();
                message["content"] = json!([]);
                message["stop_reason"] = Value::Null;
                message["usage"]["output_tokens"] = json!(0);
                vec![self.named("message_start", json!({"message":message}))]
            }
            Protocol::Responses => {
                let response = self.response();
                vec![
                    self.named("response.created", json!({"response": response.clone()})),
                    self.named("response.in_progress", json!({"response": response})),
                ]
            }
        }
    }
    fn tool(&self, name: &str) -> Option<&Tool> {
        self.tools.iter().find(|t| t.native_name() == name)
    }
    fn item_id(&self, index: usize) -> String {
        format!("item_{}_{index}", self.id)
    }
    fn item(&self, index: usize, complete: bool) -> Value {
        let complete = complete || index < self.completed_items;
        let status = if self.incomplete_item == Some(index) {
            "incomplete"
        } else if complete {
            "completed"
        } else {
            "in_progress"
        };
        let id = self.item_id(index);
        match &self.outputs[0].blocks[index] {
            Block::Text(text) => {
                let mut part = json!({"type":"output_text","text":text,"annotations":[]});
                if self.logprob_format.is_some() {
                    part["logprobs"] = json!(self.part_logprobs.get(index).cloned().unwrap_or_default());
                }
                json!({"id":id,"type":"message","role":"assistant","status":status,"content":if complete{json!([part])}else{json!([])}})
            }
            Block::Reasoning(text) => {
                json!({"id":id,"type":"reasoning","status":status,"summary":[],"content":if complete{json!([{"type":"reasoning_text","text":text}])}else{json!([])}})
            }
            Block::Tool {
                id: call_id,
                name,
                arguments,
                ..
            } => {
                let tool = self.tool(name);
                if tool.is_some_and(|t| t.custom) {
                    let input = if complete {
                        serde_json::from_str::<Value>(arguments)
                            .ok()
                            .and_then(|v| v.get("input").cloned())
                            .unwrap_or(Value::Null)
                    } else {
                        json!("")
                    };
                    let mut item = json!({"id":id,"type":"custom_tool_call","status":status,"call_id":call_id,"name":tool.unwrap().name,"input":input});
                    if let Some(namespace) = tool.and_then(|t| t.namespace.as_ref()) {
                        item["namespace"] = json!(namespace);
                    }
                    item
                } else {
                    let mut item = json!({"id":id,"type":"function_call","status":status,"call_id":call_id,"name":tool.map(|t|t.name.as_str()).unwrap_or(name),"arguments":if complete{arguments.as_str()}else{""}});
                    if let Some(namespace) = tool.and_then(|t| t.namespace.as_ref()) {
                        item["namespace"] = json!(namespace);
                    }
                    item
                }
            }
        }
    }
    fn anthropic_block(&self, index: usize, complete: bool) -> Value {
        match &self.outputs[0].blocks[index] {
            Block::Text(text) => json!({"type":"text","text":if complete{text.as_str()}else{""}}),
            Block::Reasoning(text) => {
                json!({"type":"thinking","thinking":if complete{text.as_str()}else{""},"signature":if complete{thinking_signature(text)}else{String::new()}})
            }
            Block::Tool {
                id,
                name,
                arguments,
                ..
            } => {
                json!({"type":"tool_use","id":id,"name":name,"input":if complete{serde_json::from_str::<Value>(arguments).unwrap_or(json!({}))}else{json!({})}})
            }
        }
    }
    fn change(&mut self, change: Change) -> Result<Vec<Frame>> {
        let mut frames = vec![];
        match (self.protocol, change) {
            (Protocol::Messages, Change::Start(i)) => {
                let block = self.anthropic_block(i, false);
                frames.push(self.named(
                    "content_block_start",
                    json!({"index":i,"content_block":block}),
                ));
            }
            (Protocol::Messages, Change::Delta(i, text)) => {
                let cap = 96 + text.len();
                let frame = match &self.outputs[0].blocks[i] {
                    Block::Text(_) => {
                        let view = MessagesBlockDeltaFrameView {
                            index: i,
                            delta: MessagesTextDeltaView {
                                kind: "text_delta",
                                text: &text,
                            },
                            kind: "content_block_delta",
                        };
                        Frame::serialized(
                            Some("content_block_delta"),
                            &view,
                            cap,
                            !text.is_empty(),
                            None,
                        )
                    }
                    Block::Reasoning(_) => {
                        let view = MessagesBlockDeltaFrameView {
                            index: i,
                            delta: MessagesThinkingDeltaView {
                                kind: "thinking_delta",
                                thinking: &text,
                            },
                            kind: "content_block_delta",
                        };
                        Frame::serialized(
                            Some("content_block_delta"),
                            &view,
                            cap,
                            !text.is_empty(),
                            None,
                        )
                    }
                    Block::Tool { .. } => {
                        let view = MessagesBlockDeltaFrameView {
                            index: i,
                            delta: MessagesJsonDeltaView {
                                kind: "input_json_delta",
                                partial_json: &text,
                            },
                            kind: "content_block_delta",
                        };
                        Frame::serialized(Some("content_block_delta"), &view, cap, false, None)
                    }
                };
                frames.push(frame);
            }
            (Protocol::Messages, Change::End(i)) => {
                if let Block::Reasoning(text) = &self.outputs[0].blocks[i] {
                    let sig = thinking_signature(text);
                    let view = MessagesBlockDeltaFrameView {
                        index: i,
                        delta: MessagesSignatureDeltaView {
                            kind: "signature_delta",
                            signature: &sig,
                        },
                        kind: "content_block_delta",
                    };
                    frames.push(Frame::serialized(
                        Some("content_block_delta"),
                        &view,
                        128 + sig.len(),
                        false,
                        None,
                    ));
                }
                let stop_view = MessagesBlockStopFrameView {
                    index: i,
                    kind: "content_block_stop",
                };
                frames.push(Frame::serialized(
                    Some("content_block_stop"),
                    &stop_view,
                    64,
                    false,
                    None,
                ));
            }
            (Protocol::Responses, Change::Start(i)) => {
                frames.push(self.named(
                    "response.output_item.added",
                    json!({"output_index":i,"item":self.item(i,false)}),
                ));
                if matches!(
                    &self.outputs[0].blocks[i],
                    Block::Text(_) | Block::Reasoning(_)
                ) {
                    let kind = if matches!(&self.outputs[0].blocks[i], Block::Text(_)) {
                        "output_text"
                    } else {
                        "reasoning_text"
                    };
                    let mut part = if kind == "output_text" {
                        json!({"type":kind,"text":"","annotations":[]})
                    } else {
                        json!({"type":kind,"text":""})
                    };
                    if kind == "output_text" && self.logprob_format.is_some() { part["logprobs"] = json!([]); }
                    frames.push(self.named("response.content_part.added",json!({"item_id":self.item_id(i),"output_index":i,"content_index":0,"part":part})));
                }
            }
            (Protocol::Responses, Change::Delta(i, text)) => {
                if let Some(frame) = self.responses_delta_frame(i, &text, None) {
                    frames.push(frame);
                }
            }
            (Protocol::Responses, Change::End(i)) => {
                let abandoned = self.outputs[0].is_abandoned(i);
                let mut custom = false;
                if let Block::Tool { name, arguments, .. } = &self.outputs[0].blocks[i]
                    && self.tool(name).is_some_and(|tool| tool.custom)
                {
                    custom = true;
                    if !abandoned {
                        let value: Value = serde_json::from_str(arguments)
                            .map_err(|e| format!("invalid custom tool arguments: {e}"))?;
                        if !value.get("input").is_some_and(Value::is_string) {
                            return Err("custom tool input must be text".into());
                        }
                        if let Some(grammar) = self.tool_grammars.get(name) {
                            grammar.validate(value["input"].as_str().unwrap())?;
                        }
                    }
                }
                // A truncated custom call has no complete input, so its item
                // reports an empty string instead of the partial arguments.
                let complete = !(abandoned && custom);
                let item = self.item(i, complete);
                match &self.outputs[0].blocks[i] {
                    Block::Text(text) | Block::Reasoning(text) => {
                        let name = if matches!(&self.outputs[0].blocks[i], Block::Text(_)) {
                            "response.output_text.done"
                        } else {
                            "response.reasoning_text.done"
                        };
                        let mut data = json!({"item_id":self.item_id(i),"output_index":i,"content_index":0,"text":text});
                        if name == "response.output_text.done" && self.logprob_format.is_some() {
                            data["logprobs"] = item["content"][0]["logprobs"].clone();
                        }
                        frames.push(self.named(name, data));
                        frames.push(self.named("response.content_part.done",json!({"item_id":self.item_id(i),"output_index":i,"content_index":0,"part":item["content"][0]})));
                    }
                    Block::Tool { .. } => {
                        if item["type"] == "custom_tool_call" {
                            if !item["input"].is_string() {
                                return Err("custom tool input must be text".into());
                            }
                            if !abandoned {
                                frames.push(self.named("response.custom_tool_call_input.delta",json!({"item_id":self.item_id(i),"output_index":i,"delta":item["input"]})));
                                frames.push(self.named("response.custom_tool_call_input.done",json!({"item_id":self.item_id(i),"output_index":i,"input":item["input"]})));
                            }
                        } else {
                            frames.push(self.named("response.function_call_arguments.done",json!({"item_id":self.item_id(i),"output_index":i,"arguments":item["arguments"]})));
                        }
                    }
                }
                frames.push(self.named(
                    "response.output_item.done",
                    json!({"output_index":i,"item":item}),
                ));
                // A later response.failed must retain completed items. Count them
                // only after custom tool validation, not when the block closes.
                if self.incomplete_item != Some(i) {
                    self.completed_items = i + 1;
                }
            }
            _ => {}
        }
        Ok(frames)
    }
    pub fn apply(&mut self, index: usize, events: Vec<Event>) -> Result<Vec<Frame>> {
        let mut frames = vec![];
        let mut content_logprobs = Vec::new();
        for event in events {
            if self.tool_limit_reached[index] {
                break;
            }
            if matches!(self.tool_choice, ToolChoice::Named(_))
                && matches!(&event, Event::Content(_) | Event::ContentLogprobs(_))
            {
                continue;
            }
            match &event {
                Event::TokenLogprobs(entries) => {
                    if self.protocol != Protocol::Responses {
                        let (options, frontend) = self.logprob_format.as_ref().ok_or("unexpected logprob entries")?;
                        let entries = entries.iter().map(|e| {
                            let mut value = crate::server::logprobs::format(e, options, frontend)?;
                            value.offset += self.echo_offsets.get(index).copied().unwrap_or(0);
                            Ok(value)
                        }).collect::<Result<Vec<_>>>()?;
                        if !self.streaming { self.logprob_entries[index].extend(entries.iter().cloned()); }
                        if self.streaming && !entries.is_empty() {
                            let frame = if self.protocol == Protocol::Completions {
                                let lp = crate::server::logprobs::legacy(&entries);
                                self.completions_chunk_frame(index, "", Some(&lp), None)
                            } else {
                                let lp = crate::server::logprobs::chat(&entries);
                                self.chat_chunk_frame(
                                    index,
                                    EmptyObjectView {},
                                    None,
                                    Some(&lp),
                                    false,
                                    128,
                                )
                            };
                            frames.push(frame);
                        }
                    }
                    continue;
                }
                Event::ContentLogprobs(entries) => {
                    if self.protocol == Protocol::Responses {
                        let (options, frontend) = self.logprob_format.as_ref().ok_or("unexpected content logprobs")?;
                        content_logprobs = entries.iter().map(|e| crate::server::logprobs::format(e, options, frontend).map(|e| e.entry))
                            .collect::<Result<_>>()?;
                    }
                    continue;
                }
                _ => {}
            }
            if let Event::ToolBegin {
                index: call_idx,
                name,
                id,
            } = &event
            {
                if self.pending_strict_calls[index].is_some() {
                    return Err("tool call began before the pending strict call ended".into());
                }
                if !self.parallel_tool_calls && self.outputs[index].has_tools() {
                    self.tool_limit_reached[index] = true;
                    self.usage[index].cancelled = true;
                    break;
                }
                if let ToolChoice::Named(selected) = &self.tool_choice {
                    if name != selected {
                        return Err(format!("model emitted tool {name:?}, but tool_choice selects {selected:?}").into());
                    }
                }
                if let ToolChoice::Allowed { tools, .. } = &self.tool_choice
                    && !tools.iter().any(|allowed| allowed == name)
                {
                    return Err(format!("model emitted tool {name:?}, which is outside allowed_tools").into());
                }
                if self.tool_choice != ToolChoice::Auto && self.tool(name).is_none() {
                    return Err(format!("model emitted undeclared tool {name}").into());
                }
                if self.tool(name).is_some_and(|t| t.strict) {
                    self.pending_strict_calls[index] =
                        Some((*call_idx, name.clone(), id.clone(), String::new()));
                    continue;
                }
            }
            if let Event::ToolArguments { index: arg_idx, text } = &event
                && let Some((call_idx, _, _, pending_args)) = &mut self.pending_strict_calls[index]
            {
                if arg_idx != call_idx {
                    return Err("argument index does not match the pending strict call".into());
                }
                pending_args.push_str(text);
                continue;
            }
            let (single, group) = if let Event::ToolEnd { index: end_idx } = &event
                && let Some((pending_idx, ..)) = &self.pending_strict_calls[index]
            {
                if end_idx != pending_idx {
                    return Err("end index does not match the pending strict call".into());
                }
                let (call_idx, name, id, arguments) = self.pending_strict_calls[index].take().unwrap();
                self.strict_validators.get(&name)
                    .ok_or_else(|| format!("missing compiled strict validator for tool {name:?}"))?
                    .validate(&arguments)?;
                (None, Some([
                    Event::ToolBegin {
                        index: call_idx,
                        name,
                        id,
                    },
                    Event::ToolArguments {
                        index: call_idx,
                        text: arguments,
                    },
                    Event::ToolEnd { index: call_idx },
                ]))
            } else {
                (Some(event), None)
            };
            for event in single.into_iter().chain(group.into_iter().flatten()) {
                if self.protocol == Protocol::Chat {
                    let usage = self.optional_usage_view();
                    if let Some(delta) = self.chats[index].apply_one(&event)? {
                        let frame = match delta {
                            ChatDelta::Content(text) => Self::serialize_chat_chunk(
                                &self.id,
                                self.created,
                                &self.model,
                                index,
                                ChatContentDeltaView { content: text },
                                None,
                                None,
                                usage,
                                !text.is_empty(),
                                text.len(),
                            ),
                            ChatDelta::Reasoning(text) => Self::serialize_chat_chunk(
                                &self.id,
                                self.created,
                                &self.model,
                                index,
                                ChatReasoningDeltaView {
                                    reasoning_content: text,
                                },
                                None,
                                None,
                                usage,
                                !text.is_empty(),
                                text.len() + 16,
                            ),
                            ChatDelta::ToolBegin {
                                index: call_idx,
                                id: call_id,
                                name,
                            } => Self::serialize_chat_chunk(
                                &self.id,
                                self.created,
                                &self.model,
                                index,
                                ChatToolBeginDeltaView {
                                    tool_calls: [ChatToolBeginItemView {
                                        index: call_idx,
                                        id: call_id,
                                        kind: "function",
                                        function: ChatToolBeginFnView {
                                            name,
                                            arguments: "",
                                        },
                                    }],
                                },
                                None,
                                None,
                                usage,
                                false,
                                96 + call_id.len() + name.len(),
                            ),
                            ChatDelta::ToolArguments {
                                index: call_idx,
                                arguments,
                            } => Self::serialize_chat_chunk(
                                &self.id,
                                self.created,
                                &self.model,
                                index,
                                ChatToolArgsDeltaView {
                                    tool_calls: [ChatToolArgsItemView {
                                        index: call_idx,
                                        function: ChatToolArgsFnView { arguments },
                                    }],
                                },
                                None,
                                None,
                                usage,
                                false,
                                64 + arguments.len(),
                            ),
                        };
                        frames.push(frame);
                    }
                } else if self.protocol == Protocol::Completions {
                    if let Event::Content(text) = &event {
                        frames.push(self.completions_chunk_frame(index, text, None, None));
                    }
                }
                for change in self.outputs[index].apply(event, &self.id)? {
                    if let Change::Delta(part, text) = &change {
                        if self.protocol == Protocol::Responses
                            && self.logprob_format.is_some()
                            && matches!(self.outputs[index].blocks[*part], Block::Text(_))
                        {
                            self.part_logprobs
                                .resize_with(self.outputs[index].blocks.len(), Vec::new);
                            self.part_logprobs[*part].extend(content_logprobs.iter().cloned());
                            if let Some(frame) =
                                self.responses_delta_frame(*part, text, Some(&content_logprobs))
                            {
                                frames.push(frame);
                            }
                            content_logprobs.clear();
                            continue;
                        }
                    }
                    frames.extend(self.change(change)?);
                }
            }
        }
        Ok(frames)
    }
    pub fn finish_warmup(&mut self) -> Vec<Frame> {
        self.reasons[0] = Some("stop");
        self.usage[0] = Usage::default();
        let response = self.response();
        vec![self.named("response.completed", json!({"response": response}))]
    }
    pub fn finish(
        &mut self,
        index: usize,
        cause: Termination,
        generated: u32,
        cached: u64,
        stop: Option<String>,
    ) -> Result<Vec<Frame>> {
        let execution_error = cause == Termination::ExecutionError;
        let tool_limit = self.tool_limit_reached[index];
        let cancelled = cause == Termination::Cancelled || self.usage[index].cancelled;
        let cause = if tool_limit { Termination::Cancelled } else { cause };
        if execution_error || (!tool_limit && cause == Termination::Cancelled) {
            self.suppress_timings = true;
        }
        if let Some((_, name, _, _)) = self.pending_strict_calls[index].take()
            && cause == Termination::Eos
        {
            return Err(format!("incomplete strict tool call {name:?} at end of generation").into());
        }
        let stop = if tool_limit { None } else { stop };
        let mut frames = vec![];
        if self.protocol == Protocol::Chat {
            if drops_unfinished_call(cause) {
                self.chats[index].discard_unfinished_call();
            }
            self.chats[index].finish()?;
        }
        let mut abandoned = false;
        for change in self.outputs[index].finish(cause)? {
            if self.protocol == Protocol::Responses
                && let Change::End(i) = &change
            {
                // An abandoned block is incomplete whatever ended it. Any other
                // block is incomplete only when the output limit cut it short.
                let truncated = self.outputs[index].is_abandoned(*i);
                if truncated || cause == Termination::OutputLimit {
                    self.incomplete_item = Some(*i);
                }
                abandoned |= truncated;
            }
            frames.extend(self.change(change)?);
        }
        self.outputs[index].discard_abandoned();
        // The buffered response is rendered after this returns, so the marking
        // outlives the change that set it unless the item is gone.
        if abandoned {
            self.incomplete_item = None;
        }
        if matches!(
            self.tool_choice,
            ToolChoice::Required
                | ToolChoice::Named(_)
                | ToolChoice::Allowed { required: true, .. }
        ) && !self.outputs[index].has_tools()
        {
            return Err("required tool choice was not satisfied: the model did not produce a completed tool call".into());
        }
        let reason = if cause == Termination::OutputLimit {
            "length"
        } else if cause != Termination::UserStop && self.outputs[index].has_tools() {
            "tool_calls"
        } else {
            "stop"
        };
        self.reasons[index] = Some(reason);
        self.usage[index] = Usage {
            generated,
            cached,
            reasoning: self.usage[index].reasoning,
            cancelled,
        };
        self.stop = stop;
        if self.protocol == Protocol::Chat {
            frames.push(self.chat_chunk_frame(
                index,
                EmptyObjectView {},
                Some(reason),
                None,
                false,
                16,
            ));
        } else if self.protocol == Protocol::Completions {
            frames.push(self.completions_chunk_frame(index, "", None, Some(reason)));
        }
        if self.reasons.iter().all(Option::is_some) {
            match self.protocol {
                Protocol::Chat | Protocol::Completions => {
                    if self.include_usage {
                        frames.push(self.usage_only_frame());
                    }
                    frames.push(Frame::done_frame());
                }
                Protocol::Messages => {
                    let response = self.response();
                    frames.push(self.named("message_delta",json!({"delta":{"stop_reason":response["stop_reason"],"stop_sequence":response["stop_sequence"]},"usage":self.usage_value()})));
                    frames.push(Frame::serialized(
                        Some("message_stop"),
                        &MessagesStopFrameView {
                            kind: "message_stop",
                        },
                        32,
                        false,
                        None,
                    ));
                }
                Protocol::Responses => {
                    let response = self.response();
                    frames.push(self.named(
                        if reason == "length" {
                            "response.incomplete"
                        } else {
                            "response.completed"
                        },
                        json!({"response":response}),
                    ));
                }
            }
            // The final payload precedes [DONE] or message_stop. Responses has no sentinel.
            if let Some(timings) = self.timings_value()
                && let Some(frame) = frames.iter_mut().rev().find(|frame| {
                    !frame.done && frame.event.as_deref() != Some("message_stop")
                })
            {
                frame.data.as_value_mut()["timings"] = timings;
            }
        }
        Ok(frames)
    }

    pub(crate) fn cached_tokens(&self) -> u64 {
        // Prompt usage counts each input once even with n > 1. Use its first
        // choice's admission lookup, independent of completion order or reuse
        // by later siblings after that choice has published a checkpoint.
        self.usage
            .iter()
            .step_by(self.choices_per_prompt)
            .map(|u| u.cached)
            .sum()
    }

    fn timings_value(&self) -> Option<Value> {
        if self.suppress_timings || self.prompts.len() != 1 || self.usage.len() != 1 {
            return None;
        }
        let timing = self.timings[0];
        if timing.first_step_ns.is_none() || timing.first_token_ns.is_none() {
            return None;
        }
        let prompt_tokens = self.prompts[0].tokens as u64;
        let cache_n = self.usage[0].cached;
        let prompt_n = prompt_tokens.saturating_sub(cache_n);
        let predicted_n = u64::from(self.usage[0].generated);
        let intervals = predicted_n.saturating_sub(1);
        let prompt_ms = duration_ms(timing.first_step_ns, timing.first_token_ns);
        let predicted_ms = duration_ms(timing.first_token_ns, timing.last_token_ns);
        let offered = timing.offered_drafts;
        let accepted = timing.accepted_drafts;
        let mut value = json!({
            "cache_n": cache_n,
            "prompt_n": prompt_n,
            "prompt_ms": prompt_ms,
            "prompt_per_token_ms": finite_ratio(prompt_ms, prompt_n as f64),
            "prompt_per_second": finite_ratio(prompt_n as f64 * 1000.0, prompt_ms),
            "predicted_n": predicted_n,
            "predicted_ms": predicted_ms,
            "predicted_per_token_ms": finite_ratio(predicted_ms, intervals as f64),
            "predicted_per_second": finite_ratio(intervals as f64 * 1000.0, predicted_ms),
        });
        if offered > 0 {
            value["draft_n"] = json!(offered);
            value["draft_n_accepted"] = json!(accepted);
        }
        Some(value)
    }

    /// Generated-token count of each finished choice in response order, `None`
    /// for a choice whose generation the runtime ended as cancelled.
    pub fn choice_generated_tokens(&self) -> Vec<Option<u32>> {
        self.usage
            .iter()
            .map(|usage| (!usage.cancelled).then_some(usage.generated))
            .collect()
    }
    pub fn usage_value(&self) -> Value {
        let prompt_tokens: usize = self.prompts.iter().map(|p| p.tokens).sum();
        let image_tokens: usize = self.prompts.iter().map(|p| p.image_tokens).sum();
        let generated: u64 = self.usage.iter().map(|u| u.generated as u64).sum();
        let reasoning: u64 = self.usage.iter().map(|u| u.reasoning as u64).sum();
        let cached = self.cached_tokens();
        match self.protocol {
            Protocol::Chat | Protocol::Completions => {
                let mut details = json!({"cached_tokens":cached});
                if image_tokens > 0 {
                    details["multimodal_tokens"] = json!({"image":image_tokens});
                }
                let mut usage = json!({"prompt_tokens":prompt_tokens,"completion_tokens":generated,"total_tokens":prompt_tokens as u64+generated,"prompt_tokens_details":details});
                if self.protocol == Protocol::Chat {
                    usage["completion_tokens_details"] = json!({"reasoning_tokens":reasoning});
                }
                usage
            }
            Protocol::Messages => {
                json!({"input_tokens":prompt_tokens as u64-cached,"output_tokens":generated,"cache_creation_input_tokens":0,"cache_read_input_tokens":cached})
            }
            Protocol::Responses => {
                json!({"input_tokens":prompt_tokens,"output_tokens":generated,"total_tokens":prompt_tokens as u64+generated,"input_tokens_details":{"cached_tokens":cached},"output_tokens_details":{"reasoning_tokens":reasoning}})
            }
        }
    }
    pub fn response(&self) -> Value {
        match self.protocol {
            Protocol::Chat => {
                let choices: Vec<Value> = (0..self.chats.len())
                    .map(|i| {
                        let mut choice = json!({
                            "index": i,
                            "message": self.chats[i].message(),
                            "finish_reason": self.reasons[i],
                        });
                        if self.logprob_format.is_some() {
                            choice["logprobs"] =
                                crate::server::logprobs::chat(&self.logprob_entries[i]);
                        }
                        choice
                    })
                    .collect();
                let mut response = json!({"id":self.id,"object":"chat.completion","created":self.created,"model":self.model,"choices":choices,"usage":self.usage_value()});
                if self.prompt_format.is_some() { response["prompt_logprobs"] = json!(self.prompt_values[0]); }
                response
            }
            Protocol::Completions => {
                json!({"id":self.id,"object":"text_completion","created":self.created,"model":self.model,"choices":self.outputs.iter().enumerate().map(|(i,o)| {
                    let logprobs = if self.logprob_format.is_some() {
                        let generated = crate::server::logprobs::legacy(&self.logprob_entries[i]);
                        if self.echo_logprobs {
                            let mut prompt = self.prompt_legacy[i].clone();
                            crate::server::logprobs::append_legacy(&mut prompt, generated);
                            prompt
                        } else { generated }
                    } else { Value::Null };
                    let mut choice = json!({"index":i,"text":o.text(),"logprobs":logprobs,"finish_reason":self.reasons[i]});
                    if self.prompt_format.is_some() { choice["prompt_logprobs"] = json!(self.prompt_values[i]); }
                    choice
                }).collect::<Vec<_>>(),"usage":self.usage_value()})
            }
            Protocol::Messages => {
                json!({"id":self.id,"type":"message","role":"assistant","model":self.model,"content":(0..self.outputs[0].blocks.len()).map(|i|self.anthropic_block(i,true)).collect::<Vec<_>>(),"stop_reason":self.reasons[0].map(|r|if r=="length"{"max_tokens"}else if r=="tool_calls"{"tool_use"}else if self.stop.is_some(){"stop_sequence"}else{"end_turn"}),"stop_sequence":self.stop,"usage":self.usage_value()})
            }
            Protocol::Responses => {
                let complete = self.reasons[0].is_some();
                let incomplete = self.reasons[0] == Some("length");
                let tool_choice = match &self.tool_choice {
                    ToolChoice::Auto => json!("auto"),
                    ToolChoice::None => json!("none"),
                    ToolChoice::Required => json!("required"),
                    ToolChoice::Named(name) => json!({
                        "type": if self.tool(name).is_some_and(|tool| tool.custom) { "custom" } else { "function" },
                        "name": name,
                    }),
                    ToolChoice::Allowed { tools, required } => json!({
                        "type": "allowed_tools",
                        "mode": if *required { "required" } else { "auto" },
                        "tools": tools.iter().map(|name| json!({"type": "function", "name": name})).collect::<Vec<_>>(),
                    }),
                };
                let text_format = self
                    .text_format
                    .clone()
                    .unwrap_or_else(|| json!({"type": "text"}));
                json!({"id":self.id,"object":"response","created_at":self.created,"model":self.model,"status":if !complete{"in_progress"}else if incomplete{"incomplete"}else{"completed"},"error":null,"incomplete_details":if incomplete{json!({"reason":"max_output_tokens"})}else{Value::Null},"output":(0..self.outputs[0].blocks.len()).map(|i|self.item(i,complete)).collect::<Vec<_>>(),"usage":if complete{self.usage_value()}else{Value::Null},"store":self.store,"previous_response_id":self.previous_response_id,"metadata":self.metadata,"parallel_tool_calls":self.parallel_tool_calls,"tool_choice":tool_choice,"tools":self.responses_tools,"text":{"format":text_format}})
            }
        }
    }
    pub fn complete_response(&self) -> Value {
        let mut response = self.response();
        if let Some(timings) = self.timings_value() {
            response["timings"] = timings;
        }
        response
    }

    pub fn failure(&mut self, error: &crate::Error) -> Frame {
        self.suppress_timings = true;
        let body = self.protocol.failure(error);
        match self.protocol {
            Protocol::Messages => Frame::named("error", body),
            Protocol::Responses => {
                let mut response = self.response();
                response["status"] = json!("failed");
                response["error"] =
                    json!({"code":body["error"]["code"],"message":body["error"]["message"]});
                self.named("response.failed", json!({"response":response}))
            }
            _ => Frame::json(body),
        }
    }
}

#[cfg(test)]
mod zero_dom_tests {
    use super::*;
    use crate::server::latency;

    fn make_encoder(
        protocol: Protocol,
        include_usage: bool,
        continuous_usage: bool,
        image_tokens: usize,
    ) -> Encoder {
        let tools = vec![Tool {
            name: "lookup".into(),
            description: "look up a value".into(),
            parameters: json!({"type": "object", "properties": {"q": {"type": "string"}}}),
            raw_parameters: None,
            declared_parameters: true,
            strict: false,
            custom: false,
            grammar: None,
            namespace: None,
            namespace_description: None,
            defer_loading: false,
        }];
        let mut enc = Encoder::new(
            protocol,
            "req_test_42".into(),
            "flare-test-model".into(),
            1_700_000_000,
            1,
            vec![PromptUsage {
                tokens: 17,
                image_tokens,
            }],
            tools,
            ToolChoice::Auto,
            true,
            include_usage,
            json!({}),
        );
        enc.set_continuous_usage(continuous_usage);
        enc.report_cached_tokens(0, 8);
        enc
    }

    fn assert_frame_parity(frame: &Frame, expected_event: Option<&str>, expected_json: &Value) {
        assert_eq!(frame.event, expected_event);
        assert_eq!(
            frame.has_stream_text(),
            latency::stream_text(expected_json),
            "has_stream_text mismatch for {expected_json}"
        );
        assert_eq!(
            frame.sequence_number(),
            expected_json.get("sequence_number").and_then(Value::as_u64),
            "sequence_number mismatch for {expected_json}"
        );
        assert_eq!(
            frame.is_responses_terminal(),
            matches!(
                expected_json.get("type").and_then(Value::as_str),
                Some("response.completed" | "response.incomplete")
            ),
            "terminal mismatch for {expected_json}"
        );
        let wire = frame.clone().into_json_text();
        assert_eq!(
            wire,
            expected_json.to_string(),
            "byte-for-byte JSON mismatch"
        );
        assert_eq!(frame.data.to_value(), *expected_json);
    }

    #[test]
    fn chat_zero_dom_frames_match_legacy_bytes_and_latency_classification() {
        for (include_usage, continuous_usage, image_tokens) in [
            (false, false, 0),
            (true, false, 0),
            (true, true, 0),
            (true, true, 4),
        ] {
            let mut enc = make_encoder(Protocol::Chat, include_usage, continuous_usage, image_tokens);
            let start = enc.start();
            assert_eq!(start.len(), 1);
            assert!(start[0].data.is_serialized_only());
            let mut expected_start = json!({
                "id": "req_test_42",
                "object": "chat.completion.chunk",
                "created": 1_700_000_000u64,
                "model": "flare-test-model",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]
            });
            if include_usage {
                expected_start["usage"] = if continuous_usage { enc.usage_value() } else { Value::Null };
            }
            assert_frame_parity(&start[0], None, &expected_start);

            enc.observe_generated_token(0);
            enc.report_reasoning_tokens(0, 1);
            let tricky = "hi\n\"quote\"\\\u{0000}\u{000b}\t世界🔥";
            let events = vec![
                Event::Reasoning("think\t1".into()),
                Event::Content(tricky.into()),
                Event::ToolBegin {
                    index: 0,
                    name: "lookup".into(),
                    id: Some("call_abc".into()),
                },
                Event::ToolArguments {
                    index: 0,
                    text: "{\"q\":\"x\"}".into(),
                },
                Event::ToolEnd { index: 0 },
            ];
            let frames = enc.apply(0, events).unwrap();
            assert_eq!(frames.len(), 4);
            for f in &frames {
                assert!(f.data.is_serialized_only(), "hot chat frame must stay DOM-free");
            }
            let expected_deltas = [
                json!({"reasoning_content": "think\t1"}),
                json!({"content": tricky}),
                json!({"tool_calls": [{"index": 0, "id": "call_abc", "type": "function", "function": {"name": "lookup", "arguments": ""}}]}),
                json!({"tool_calls": [{"index": 0, "function": {"arguments": "{\"q\":\"x\"}"}}]}),
            ];
            for (frame, delta) in frames.iter().zip(expected_deltas) {
                let mut expected = json!({
                    "id": "req_test_42",
                    "object": "chat.completion.chunk",
                    "created": 1_700_000_000u64,
                    "model": "flare-test-model",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
                });
                if include_usage {
                    expected["usage"] = if continuous_usage { enc.usage_value() } else { Value::Null };
                }
                assert_frame_parity(frame, None, &expected);
            }

            let terminal = enc.finish(0, Termination::Eos, 2, 8, None).unwrap();
            let mut expected_fin = json!({
                "id": "req_test_42",
                "object": "chat.completion.chunk",
                "created": 1_700_000_000u64,
                "model": "flare-test-model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]
            });
            if include_usage {
                expected_fin["usage"] = if continuous_usage { enc.usage_value() } else { Value::Null };
            }
            assert!(terminal[0].data.is_serialized_only());
            assert_frame_parity(&terminal[0], None, &expected_fin);
            if include_usage {
                assert_eq!(terminal.len(), 3);
                assert!(terminal[1].data.is_serialized_only());
                let expected_usage_frame = json!({
                    "id": "req_test_42",
                    "object": "chat.completion.chunk",
                    "created": 1_700_000_000u64,
                    "model": "flare-test-model",
                    "choices": [],
                    "usage": enc.usage_value()
                });
                assert_frame_parity(&terminal[1], None, &expected_usage_frame);
                assert!(terminal[2].done);
            } else {
                assert_eq!(terminal.len(), 2);
                assert!(terminal[1].done);
            }
        }
    }

    #[test]
    fn completions_messages_and_responses_zero_dom_frames_match_legacy_bytes() {
        // Completions
        let mut comp = make_encoder(Protocol::Completions, true, true, 0);
        comp.observe_generated_token(0);
        let comp_frames = comp
            .apply(0, vec![Event::Content("hello\nworld".into())])
            .unwrap();
        assert_eq!(comp_frames.len(), 1);
        assert!(comp_frames[0].data.is_serialized_only());
        let expected_comp = json!({
            "id": "req_test_42",
            "object": "text_completion",
            "created": 1_700_000_000u64,
            "model": "flare-test-model",
            "choices": [{"index": 0, "text": "hello\nworld", "logprobs": null, "finish_reason": null}],
            "usage": comp.usage_value()
        });
        assert_frame_parity(&comp_frames[0], None, &expected_comp);

        // Messages protocol
        let mut msg = make_encoder(Protocol::Messages, false, false, 0);
        let _ = msg.start();
        let msg_frames = msg
            .apply(
                0,
                vec![
                    Event::Reasoning("plan".into()),
                    Event::Content("answer".into()),
                    Event::ToolBegin {
                        index: 0,
                        name: "lookup".into(),
                        id: Some("call_1".into()),
                    },
                    Event::ToolArguments {
                        index: 0,
                        text: "{\"q\":\"a\"}".into(),
                    },
                    Event::ToolEnd { index: 0 },
                ],
            )
            .unwrap();
        // Verify every hot content_block_delta & content_block_stop frame stayed DOM-free
        // and matches exact legacy JSON & latency::stream_text.
        let mut saw_deltas = 0usize;
        for f in &msg_frames {
            if f.event == Some("content_block_delta") || f.event == Some("content_block_stop") {
                assert!(f.data.is_serialized_only());
                saw_deltas += 1;
            }
            let dom = f.data.to_value();
            assert_eq!(f.has_stream_text(), latency::stream_text(&dom));
        }
        assert!(saw_deltas >= 4);
        assert_frame_parity(
            &msg_frames[1],
            Some("content_block_delta"),
            &json!({"index": 0, "delta": {"type": "thinking_delta", "thinking": "plan"}, "type": "content_block_delta"}),
        );
        let fin_msg = msg.finish(0, Termination::Eos, 4, 8, None).unwrap();
        let stop_frame = fin_msg.last().unwrap();
        assert!(stop_frame.data.is_serialized_only());
        assert_frame_parity(stop_frame, Some("message_stop"), &json!({"type": "message_stop"}));

        // OpenAI Responses
        let mut resp = make_encoder(Protocol::Responses, false, false, 0);
        let start_resp = resp.start();
        assert_eq!(start_resp[0].sequence_number(), Some(0));
        assert_eq!(start_resp[1].sequence_number(), Some(1));
        let resp_frames = resp
            .apply(
                0,
                vec![
                    Event::Reasoning("r1".into()),
                    Event::Content("c1".into()),
                    Event::ToolBegin {
                        index: 0,
                        name: "lookup".into(),
                        id: Some("call_r".into()),
                    },
                    Event::ToolArguments {
                        index: 0,
                        text: "{\"q\":\"b\"}".into(),
                    },
                    Event::ToolEnd { index: 0 },
                ],
            )
            .unwrap();
        let mut saw_resp_deltas = 0usize;
        for f in &resp_frames {
            if matches!(
                f.event,
                Some(
                    "response.output_text.delta"
                        | "response.reasoning_text.delta"
                        | "response.function_call_arguments.delta"
                )
            ) {
                assert!(f.data.is_serialized_only());
                saw_resp_deltas += 1;
            }
            let dom = f.data.to_value();
            assert_eq!(f.has_stream_text(), latency::stream_text(&dom));
            assert_eq!(f.sequence_number(), dom.get("sequence_number").and_then(Value::as_u64));
        }
        assert_eq!(saw_resp_deltas, 3);
        let text_delta = resp_frames
            .iter()
            .find(|f| f.event == Some("response.output_text.delta"))
            .unwrap();
        assert_frame_parity(
            text_delta,
            Some("response.output_text.delta"),
            &json!({
                "item_id": "item_req_test_42_1",
                "output_index": 1,
                "delta": "c1",
                "content_index": 0,
                "type": "response.output_text.delta",
                "sequence_number": text_delta.sequence_number().unwrap()
            }),
        );
        let fin_resp = resp.finish(0, Termination::Eos, 3, 8, None).unwrap();
        assert!(fin_resp.last().unwrap().is_responses_terminal());

        // Cross-frame Responses item_id correlation: every delta frame must carry the exact
        // "item_..." identifier announced by response.output_item.added / done for its output_index.
        let mut announced: std::collections::HashMap<u64, String> = std::collections::HashMap::new();
        for f in resp_frames.iter().chain(&fin_resp) {
            if f.event == Some("response.output_item.added") {
                let idx = f.data.to_value()["output_index"].as_u64().unwrap();
                let id = f.data.to_value()["item"]["id"].as_str().unwrap().to_owned();
                assert!(id.starts_with("item_"), "announced item id must carry item_ prefix: {id}");
                announced.insert(idx, id);
            }
        }
        assert_eq!(announced.len(), 3, "expected reasoning, message, and function_call items");
        let mut checked_delta_events = std::collections::HashSet::new();
        let mut checked_done_indices = std::collections::HashSet::new();
        for f in resp_frames.iter().chain(&fin_resp) {
            match f.event {
                Some(
                    ev @ ("response.output_text.delta"
                        | "response.reasoning_text.delta"
                        | "response.function_call_arguments.delta"),
                ) => {
                    let val = f.data.to_value();
                    let idx = val["output_index"].as_u64().unwrap();
                    let delta_item_id = val["item_id"].as_str().unwrap();
                    assert_eq!(
                        Some(delta_item_id),
                        announced.get(&idx).map(String::as_str),
                        "delta item_id must match output_item.added for output_index {idx}"
                    );
                    checked_delta_events.insert(ev);
                }
                Some("response.output_item.done") => {
                    let val = f.data.to_value();
                    let idx = val["output_index"].as_u64().unwrap();
                    let done_id = val["item"]["id"].as_str().unwrap();
                    assert_eq!(Some(done_id), announced.get(&idx).map(String::as_str));
                    checked_done_indices.insert(idx);
                }
                _ => {}
            }
        }
        assert_eq!(checked_delta_events.len(), 3);
        assert_eq!(checked_done_indices.len(), 3);
    }

    #[test]
    fn frame_data_mut_invalidates_cached_serialization_and_derived_metadata() {
        let mut enc = make_encoder(Protocol::Chat, false, false, 0);
        let mut frame = enc.start().pop().unwrap();
        assert!(frame.data.is_serialized_only());
        assert!(!frame.has_stream_text());
        frame.data_mut()["prompt_token_ids"] = json!([1, 2, 3]);
        assert!(!frame.data.is_serialized_only());
        // Mutating content into a formerly empty role chunk must update has_stream_text().
        frame.data_mut()["choices"][0]["delta"]["content"] = json!("hello");
        assert!(frame.has_stream_text());
        assert_eq!(frame.has_stream_text(), latency::stream_text(&frame.data.to_value()));
        let wire: Value = serde_json::from_str(&frame.into_json_text()).unwrap();
        assert_eq!(wire["prompt_token_ids"], json!([1, 2, 3]));
        assert_eq!(wire["choices"][0]["delta"]["content"], "hello");

        // Mutating sequence_number and type on a Responses/DOM frame must update accessors.
        let mut seq_frame = Frame::json(json!({"type": "response.in_progress", "sequence_number": 7}));
        assert_eq!(seq_frame.sequence_number(), Some(7));
        assert!(!seq_frame.is_responses_terminal());
        seq_frame.data_mut()["sequence_number"] = json!(8);
        seq_frame.data_mut()["type"] = json!("response.completed");
        assert_eq!(seq_frame.sequence_number(), Some(8));
        assert!(seq_frame.is_responses_terminal());
    }

    #[test]
    #[ignore = "CPU release microbenchmark; run with --release -- --ignored --nocapture"]
    fn bench_sse_encode_legacy_dom_vs_zero_dom() {
        use std::hint::black_box;
        use std::time::Instant;

        let n = 50_000usize;
        let deltas = ["The ", "quick ", "brown ", "fox ", "jumps ", "over\n", "\"lazy\" ", "世界🔥 "];

        // Legacy DOM path helper matching pre-change Encoder::chunk + Accumulator::apply + latency::stream_text + Frame::sse
        let run_legacy_chat = |include_usage: bool, continuous: bool| -> f64 {
            let mut acc = Accumulator::new("req_bench_42".into());
            let mut enc = make_encoder(Protocol::Chat, include_usage, continuous, 0);
            let t0 = Instant::now();
            for i in 0..n {
                enc.observe_generated_token(0);
                let ev = Event::Content(deltas[i % deltas.len()].to_owned());
                for delta in acc.apply(vec![ev]).unwrap() {
                    let mut data = json!({
                        "id": "req_bench_42",
                        "object": "chat.completion.chunk",
                        "created": 1_700_000_000u64,
                        "model": "flare-test-model",
                        "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
                    });
                    if include_usage {
                        data["usage"] = if continuous { enc.usage_value() } else { Value::Null };
                    }
                    black_box(latency::stream_text(&data));
                    black_box(data.to_string());
                }
            }
            t0.elapsed().as_nanos() as f64 / n as f64
        };

        let run_fast_chat = |include_usage: bool, continuous: bool| -> f64 {
            let mut enc = make_encoder(Protocol::Chat, include_usage, continuous, 0);
            let t0 = Instant::now();
            for i in 0..n {
                enc.observe_generated_token(0);
                let frames = enc
                    .apply(0, vec![Event::Content(deltas[i % deltas.len()].to_owned())])
                    .unwrap();
                for frame in frames {
                    black_box(frame.has_stream_text());
                    black_box(frame.into_json_text());
                }
            }
            t0.elapsed().as_nanos() as f64 / n as f64
        };

        let leg_chat = run_legacy_chat(false, false);
        let fast_chat = run_fast_chat(false, false);
        println!(
            "SSE_CHAT_PLAIN: legacy_dom={leg_chat:.1} ns/tok zero_dom={fast_chat:.1} ns/tok speedup={:.2}x",
            leg_chat / fast_chat.max(0.1)
        );

        let leg_chat_u = run_legacy_chat(true, true);
        let fast_chat_u = run_fast_chat(true, true);
        println!(
            "SSE_CHAT_CONT_USAGE: legacy_dom={leg_chat_u:.1} ns/tok zero_dom={fast_chat_u:.1} ns/tok speedup={:.2}x",
            leg_chat_u / fast_chat_u.max(0.1)
        );

        // Messages protocol
        let t0 = Instant::now();
        for i in 0..n {
            let text = deltas[i % deltas.len()];
            let mut data = json!({"index": 0, "delta": {"type": "text_delta", "text": text}});
            data["type"] = json!("content_block_delta");
            black_box(latency::stream_text(&data));
            black_box(data.to_string());
        }
        let leg_msg = t0.elapsed().as_nanos() as f64 / n as f64;

        let mut enc_msg = make_encoder(Protocol::Messages, false, false, 0);
        let _ = enc_msg.start();
        let t0 = Instant::now();
        for i in 0..n {
            let frames = enc_msg
                .apply(0, vec![Event::Content(deltas[i % deltas.len()].to_owned())])
                .unwrap();
            for frame in frames {
                black_box(frame.has_stream_text());
                black_box(frame.into_json_text());
            }
        }
        let fast_msg = t0.elapsed().as_nanos() as f64 / n as f64;
        println!(
            "SSE_MESSAGES_TEXT: legacy_dom={leg_msg:.1} ns/tok zero_dom={fast_msg:.1} ns/tok speedup={:.2}x",
            leg_msg / fast_msg.max(0.1)
        );

        // OpenAI Responses
        let t0 = Instant::now();
        for i in 0..n {
            let text = deltas[i % deltas.len()];
            let mut data = json!({"item_id": format!("item_{}_{}", "req_test_42", 0), "output_index": 0, "delta": text});
            data["content_index"] = json!(0);
            data["type"] = json!("response.output_text.delta");
            data["sequence_number"] = json!(i as u64 + 2);
            black_box(latency::stream_text(&data));
            black_box(data.get("sequence_number").and_then(Value::as_u64));
            black_box(data.to_string());
        }
        let leg_resp = t0.elapsed().as_nanos() as f64 / n as f64;

        let mut enc_resp = make_encoder(Protocol::Responses, false, false, 0);
        let _ = enc_resp.start();
        let t0 = Instant::now();
        for i in 0..n {
            let frames = enc_resp
                .apply(0, vec![Event::Content(deltas[i % deltas.len()].to_owned())])
                .unwrap();
            for frame in frames {
                black_box(frame.has_stream_text());
                black_box(frame.sequence_number());
                black_box(frame.into_json_text());
            }
        }
        let fast_resp = t0.elapsed().as_nanos() as f64 / n as f64;
        println!(
            "SSE_RESPONSES_TEXT: legacy_dom={leg_resp:.1} ns/tok zero_dom={fast_resp:.1} ns/tok speedup={:.2}x",
            leg_resp / fast_resp.max(0.1)
        );
    }
}
