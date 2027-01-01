/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Recipient headers with internal message boundaries and ATEM function arguments.

use super::{Event, Input, Termination, tagged::OutputConfig};
use crate::Result;
use serde_json::{Map, Value};
use std::collections::VecDeque;

const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
const END: &str = "<|eom|>";
const TURN_END: &str = "<|eot|>";

#[derive(Clone, Copy)]
enum State {
    Header,
    Reasoning,
    Content,
    Tool,
    Closed,
}

pub struct RecipientOutput {
    buffer: String,
    header: String,
    state: State,
    tools: Vec<Value>,
    allow_undeclared_tools: bool,
    calls: usize,
    recipient: Option<String>,
    received: usize,
    spans: Vec<Option<std::ops::Range<usize>>>,
    control_tokens: Vec<(u32, String)>,
    pending_controls: VecDeque<String>,
    pending_text: String,
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace("<|", "&lt;|")
}
fn unescape(text: &str) -> String {
    text.replace("&lt;|", "<|").replace("&amp;", "&")
}

impl RecipientOutput {
    pub fn new(config: OutputConfig, control_tokens: Vec<(u32, String)>) -> Self {
        Self {
            buffer: String::new(),
            header: if config.start == super::tagged::OutputStart::RecipientFrame {
                String::new()
            } else {
                "assistant".into()
            },
            state: match config.start {
                super::tagged::OutputStart::RecipientHeader
                | super::tagged::OutputStart::RecipientFrame => State::Header,
                super::tagged::OutputStart::Reasoning => State::Reasoning,
                super::tagged::OutputStart::Content => State::Content,
                super::tagged::OutputStart::ToolBody => State::Tool,
            },
            tools: config.tools,
            allow_undeclared_tools: false,
            calls: 0,
            recipient: None,
            received: 0,
            spans: vec![],
            control_tokens,
            pending_controls: VecDeque::new(),
            pending_text: String::new(),
        }
    }

    pub fn with_allow_undeclared_tools(mut self, allow: bool) -> Self {
        self.allow_undeclared_tools = allow;
        self
    }
    pub fn reasoning_open(&self) -> bool {
        matches!(self.state, State::Reasoning)
    }

    pub fn content_spans(&self) -> Vec<Option<std::ops::Range<usize>>> {
        self.spans.clone()
    }
    pub fn consumed_bytes(&self) -> usize {
        self.received
            .saturating_sub(unescape(&self.buffer).len() + self.pending_text.len())
    }
    pub fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
        self.spans.clear();
        let text = match input {
            Input::Token(token) => {
                if let Some((_, marker)) = self.control_tokens.iter().find(|(id, _)| *id == token) {
                    self.pending_controls.push_back(marker.clone());
                }
                return Ok(vec![]);
            }
            Input::Text(text) => text,
        };
        self.received += text.len();
        self.pending_text.push_str(text);
        let mut encoded = String::new();
        while let Some(marker) = self.pending_controls.front() {
            if let Some(at) = self.pending_text.find(marker) {
                encoded.push_str(&escape(&self.pending_text[..at]));
                encoded.push_str(marker);
                self.pending_text.drain(..at + marker.len());
                self.pending_controls.pop_front();
            } else {
                let visible = self.pending_text.len()
                    - super::tagged::partial_marker(&self.pending_text, &[marker.as_str()]);
                encoded.push_str(&escape(&self.pending_text[..visible]));
                self.pending_text.drain(..visible);
                break;
            }
        }
        if self.pending_controls.is_empty() {
            encoded.push_str(&escape(&std::mem::take(&mut self.pending_text)));
        }
        self.buffer.push_str(&encoded);
        self.drain(false)
    }
    fn drain(&mut self, finishing: bool) -> Result<Vec<Event>> {
        let mut events = vec![];
        loop {
            match self.state {
                State::Header => {
                    let Some(at) = self.buffer.find(MESSAGE) else {
                        if self.buffer.len() + self.header.len() > 1 << 20 {
                            return Err("recipient header exceeds the 1 MiB parser bound".into());
                        }
                        break;
                    };
                    if self.buffer.starts_with(START) {
                        self.header.clear();
                    }
                    self.header.push_str(&unescape(&self.buffer[..at]));
                    self.buffer.drain(..at + MESSAGE.len());
                    let header = self.header.strip_prefix(START).unwrap_or(&self.header);
                    let header = header
                        .strip_prefix("assistant")
                        .ok_or("recipient frame requires assistant role")?;
                    let recipient = header.trim().strip_prefix("to=").unwrap_or("user").trim();
                    self.recipient = None;
                    if recipient.is_empty() {
                        return Err("recipient header is empty".into());
                    }
                    self.state = match recipient {
                        "self" => State::Reasoning,
                        "user" | "commentary" => State::Content,
                        "tool" => {
                            if self.tools.is_empty() && !self.allow_undeclared_tools {
                                return Err("recipient names an unavailable tool".into());
                            }
                            State::Tool
                        }
                        _ => match resolve_atem_tool(&self.tools, recipient) {
                            AtemToolLookup::Found(canonical, _) => {
                                self.recipient = Some(canonical.to_owned());
                                State::Tool
                            }
                            AtemToolLookup::Ambiguous => {
                                return Err("recipient names an ambiguous tool".into());
                            }
                            AtemToolLookup::NotFound if self.allow_undeclared_tools => {
                                self.recipient = Some(recipient.to_owned());
                                State::Tool
                            }
                            AtemToolLookup::NotFound => {
                                return Err("recipient names an unavailable tool".into());
                            }
                        },
                    };
                    self.header.clear();
                }
                State::Reasoning | State::Content | State::Tool => {
                    let boundary = [END, TURN_END]
                        .into_iter()
                        .filter_map(|m| self.buffer.find(m).map(|at| (at, m)))
                        .min_by_key(|(at, _)| *at);
                    if matches!(self.state, State::Tool) {
                        if self.buffer.len() > 1 << 20 {
                            return Err("recipient tool call exceeds the 1 MiB parser bound".into());
                        }
                        let Some((at, marker)) = boundary else { break };
                        let body = unescape(&self.buffer[..at]);
                        for (name, arguments) in self.parse_calls(&body)? {
                            let index = self.calls;
                            self.calls += 1;
                            events.extend([
                                Event::ToolBegin {
                                    index,
                                    name,
                                    id: None,
                                },
                                Event::ToolArguments {
                                    index,
                                    text: arguments,
                                },
                                Event::ToolEnd { index },
                            ]);
                        }
                        self.buffer.drain(..at + marker.len());
                        self.state = if marker == TURN_END {
                            State::Closed
                        } else {
                            State::Header
                        };
                        continue;
                    }
                    let visible = boundary.map(|(at, _)| at).unwrap_or_else(|| {
                        if finishing {
                            self.buffer.len()
                        } else {
                            self.buffer.len()
                                - super::tagged::partial_marker(&self.buffer, &[END, TURN_END])
                        }
                    });
                    if visible > 0 {
                        let start = self.consumed_bytes();
                        let text = unescape(&self.buffer[..visible]);
                        self.buffer.drain(..visible);
                        if matches!(self.state, State::Reasoning) {
                            events.push(Event::Reasoning(text));
                        } else {
                            self.spans.push(Some(start..start + text.len()));
                            events.push(Event::Content(text));
                        }
                    }
                    if let Some((_, marker)) = boundary {
                        self.buffer.drain(..marker.len());
                        self.state = if marker == TURN_END {
                            State::Closed
                        } else {
                            State::Header
                        };
                    } else {
                        break;
                    }
                }
                State::Closed => {
                    self.buffer.clear();
                    break;
                }
            }
        }
        Ok(events)
    }
    fn parse_calls(&self, body: &str) -> Result<Vec<(String, String)>> {
        let calls = parse_atem(body, &self.tools)?;
        if calls.len() != 1 {
            return Err("recipient frames require exactly one ATEM invocation".into());
        }
        if calls.iter().any(|(name, _, resolved)| {
            self.recipient
                .as_ref()
                .is_some_and(|recipient| recipient != name)
                || (!resolved && !self.allow_undeclared_tools)
        }) {
            return Err("ATEM invocation does not match its registered tool recipient".into());
        }
        Ok(calls
            .into_iter()
            .map(|(name, arguments, _)| (name, arguments))
            .collect())
    }

    pub fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
        self.spans.clear();
        self.buffer
            .push_str(&escape(&std::mem::take(&mut self.pending_text)));
        self.pending_controls.clear();
        let mut events = self.drain(true)?;
        if matches!(self.state, State::Tool) && cause == Termination::Eos {
            // EOS is suppressed before presentation, so it closes the final tool frame.
            for (name, arguments) in self.parse_calls(&unescape(&self.buffer))? {
                let index = self.calls;
                self.calls += 1;
                events.extend([
                    Event::ToolBegin {
                        index,
                        name,
                        id: None,
                    },
                    Event::ToolArguments {
                        index,
                        text: arguments,
                    },
                    Event::ToolEnd { index },
                ]);
            }
            self.buffer.clear();
        } else if matches!(self.state, State::Header)
            && !self.buffer.is_empty()
            && cause == Termination::Eos
        {
            return Err("unterminated recipient header".into());
        }
        Ok(events)
    }
}

enum AtemToolLookup<'a> {
    Found(&'a str, &'a Value),
    Ambiguous,
    NotFound,
}

/// Resolves an ATEM recipient or invocation name against registered tools,
/// preserving the distinction between ambiguous namespaced matches and
/// undeclared tool names.
///
/// Exact registered matches and unambiguous bare names for declared namespaced
/// tools always win via `crate::output::lookup_tool_function`. Otherwise, a
/// nonempty doubled `name.name` spelling collapses to `name` when registered
/// (for example `bash.bash` -> `bash`, or `lookup.lookup` -> `db__lookup` when
/// `db__lookup` is the sole namespaced tool named `lookup`), while unregistered
/// doubled names return `NotFound` so callers preserve them verbatim.
fn resolve_atem_tool<'a>(tools: &'a [Value], emitted: &str) -> AtemToolLookup<'a> {
    let classify = |lookup: crate::output::ToolLookup<'a>| match lookup {
        crate::output::ToolLookup::Found(function) => {
            match function.get("name").and_then(Value::as_str) {
                Some(name) => AtemToolLookup::Found(name, function),
                None => AtemToolLookup::NotFound,
            }
        }
        crate::output::ToolLookup::Ambiguous => AtemToolLookup::Ambiguous,
        crate::output::ToolLookup::NotFound => AtemToolLookup::NotFound,
    };
    match classify(crate::output::lookup_tool_function(tools, emitted)) {
        AtemToolLookup::NotFound => {}
        resolved => return resolved,
    }
    let Some((head, tail)) = emitted.split_once('.') else {
        return AtemToolLookup::NotFound;
    };
    if head.is_empty() || tail != head {
        return AtemToolLookup::NotFound;
    }
    classify(crate::output::lookup_tool_function(tools, head))
}

fn attribute(value: &str) -> String {
    value
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn parse_atem(text: &str, tools: &[Value]) -> Result<Vec<(String, String, bool)>> {
    let mut rest = text
        .trim()
        .strip_prefix("<atem:function_calls>")
        .ok_or("tool recipient requires ATEM function calls")?;
    let mut calls = vec![];
    loop {
        rest = rest.trim_start();
        if let Some(tail) = rest.strip_prefix("</atem:function_calls>") {
            if !tail.trim().is_empty() {
                return Err("unexpected content after ATEM calls".into());
            }
            break;
        }
        let tail = rest
            .strip_prefix("<atem:invoke name=\"")
            .ok_or("ATEM call requires invoke name")?;
        let (name, tail) = tail
            .split_once("\">")
            .ok_or("unterminated ATEM invoke name")?;
        let name = attribute(name);
        if name.is_empty() {
            return Err("ATEM function name is empty".into());
        }
        let (name, function, resolved) = match resolve_atem_tool(tools, &name) {
            AtemToolLookup::Found(canonical, function) => {
                (canonical.to_owned(), Some(function), true)
            }
            AtemToolLookup::Ambiguous => {
                return Err("ATEM invocation names an ambiguous tool".into());
            }
            AtemToolLookup::NotFound => (name, None, false),
        };
        rest = tail;
        let parameters = function.and_then(|f| f.get("parameters"));
        let mut work = super::tagged::SchemaWork::new(parameters);
        let mut args = Map::new();
        loop {
            rest = rest.trim_start();
            if let Some(tail) = rest.strip_prefix("</atem:invoke>") {
                rest = tail;
                break;
            }
            let tail = rest
                .strip_prefix("<atem:parameter name=\"")
                .ok_or("ATEM invoke requires parameter or closing tag")?;
            let (key, tail) = tail
                .split_once("\">")
                .ok_or("unterminated ATEM parameter name")?;
            let key = attribute(key);
            if key.is_empty() || args.contains_key(&key) {
                return Err("ATEM parameter names must be nonempty and unique".into());
            }
            let (raw, tail) = tail
                .split_once("</atem:parameter>")
                .ok_or("unterminated ATEM parameter")?;
            work.reset_budget();
            let schema =
                parameters.and_then(|p| super::tagged::lookup_property(p, &key, &mut work));
            args.insert(
                key.clone(),
                super::chatml::parameter_value(raw, schema, &mut work)?,
            );
            rest = tail;
        }
        calls.push((
            name,
            serde_json::to_string(&args).map_err(|e| e.to_string())?,
            resolved,
        ));
    }
    if calls.is_empty() {
        return Err("ATEM block contains no calls".into());
    }
    Ok(calls)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::tagged::OutputStart;
    use serde_json::json;

    fn parser() -> RecipientOutput {
        parser_with_start(OutputStart::RecipientHeader)
    }

    fn parser_with_start(start: OutputStart) -> RecipientOutput {
        RecipientOutput::new(
            OutputConfig {
                structured: false,
                start,
                tools: vec![
                    json!({"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{
                "text":{"type":"string"},"n":{"type":"integer"},"ok":{"type":"boolean"},"list":{"type":"array","items":{"type":"integer"}},"obj":{"type":"object","properties":{"n":{"type":"integer"}}},"maybe":{"type":["string","null"]}}}}}),
                ],
            },
            vec![
                (1, START.into()),
                (2, MESSAGE.into()),
                (3, END.into()),
                (4, TURN_END.into()),
            ],
        )
    }

    fn try_feed(parser: &mut RecipientOutput, text: &str, split: usize) -> Result<Vec<Event>> {
        let mut events = vec![];
        // Token observations precede their decoded bytes, including a decoder
        // delta that completes several previously observed tokens.
        let mut at = 0;
        for (offset, _) in text.match_indices('<') {
            let id = [(1, START), (2, MESSAGE), (3, END), (4, TURN_END)]
                .into_iter()
                .find(|(_, marker)| text[offset..].starts_with(marker));
            if let Some((id, marker)) = id {
                for cut in [split, offset] {
                    if cut > at && cut <= offset {
                        events.extend(parser.push(Input::Text(&text[at..cut]))?);
                        at = cut;
                    }
                }
                events.extend(parser.push(Input::Token(id))?);
                let end = offset + marker.len();
                if split > at && split < end {
                    events.extend(parser.push(Input::Text(&text[at..split]))?);
                    at = split;
                }
                events.extend(parser.push(Input::Text(&text[at..end]))?);
                at = end;
            }
        }
        if split > at {
            events.extend(parser.push(Input::Text(&text[at..split]))?);
            at = split;
        }
        events.extend(parser.push(Input::Text(&text[at..]))?);
        events.extend(parser.finish(Termination::Eos)?);
        Ok(events)
    }

    fn feed(parser: &mut RecipientOutput, text: &str, split: usize) -> Vec<Event> {
        try_feed(parser, text, split).unwrap()
    }

    #[test]
    fn recipient_channels_and_calls_survive_every_utf8_split() {
        let text = concat!(
            " to=self<|message|>Plan café 世界<|eom|>",
            "<|start|>assistant to=commentary<|message|>Checking.\n<|eom|>",
            "<|start|>assistant to=lookup<|message|><atem:function_calls>\n<atem:invoke name=\"lookup\">\n",
            "<atem:parameter name=\"text\">  café 世界\n</atem:parameter>\n",
            "<atem:parameter name=\"n\">0003</atem:parameter>\n",
            "<atem:parameter name=\"ok\">true</atem:parameter>\n",
            "<atem:parameter name=\"list\">[1,2]</atem:parameter>\n",
            "<atem:parameter name=\"obj\">{\"n\":\"4\"}</atem:parameter>\n",
            "<atem:parameter name=\"maybe\">null</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eom|>",
            "<|start|>assistant to=self<|message|>Done thinking.<|eom|>",
            "<|start|>assistant to=user<|message|>{\"answer\":\"世界\"}"
        );
        for split in text
            .char_indices()
            .map(|(at, _)| at)
            .chain(std::iter::once(text.len()))
        {
            let mut parser = parser();
            let events = feed(&mut parser, text, split);
            let content = events
                .iter()
                .filter_map(|e| {
                    if let Event::Content(s) = e {
                        Some(s.as_str())
                    } else {
                        None
                    }
                })
                .collect::<String>();
            let reasoning = events
                .iter()
                .filter_map(|e| {
                    if let Event::Reasoning(s) = e {
                        Some(s.as_str())
                    } else {
                        None
                    }
                })
                .collect::<String>();
            assert_eq!(content, "Checking.\n{\"answer\":\"世界\"}", "split {split}");
            assert_eq!(reasoning, "Plan café 世界Done thinking.", "split {split}");
            let args = events
                .iter()
                .find_map(|e| {
                    if let Event::ToolArguments { text, .. } = e {
                        Some(serde_json::from_str::<Value>(text).unwrap())
                    } else {
                        None
                    }
                })
                .unwrap();
            assert_eq!(
                args,
                json!({"text":"  café 世界\n","n":3,"ok":true,"list":[1,2],"obj":{"n":4},"maybe":null})
            );
            assert_eq!(
                events
                    .iter()
                    .filter(|e| matches!(e, Event::ToolBegin { .. }))
                    .count(),
                1
            );
        }
    }

    #[test]
    fn literal_boundary_spellings_do_not_close_content() {
        let mut parser = parser();
        parser.state = State::Content;
        let text = "Literal <|eom|><|start|>assistant to=self<|message|> text &amp; café";
        let events = parser.push(Input::Text(text)).unwrap();
        assert_eq!(events, vec![Event::Content(text.into())]);
        assert_eq!(parser.content_spans(), vec![Some(0..text.len())]);
    }

    #[test]
    fn final_tool_frame_closes_at_suppressed_eos() {
        let text = " to=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter name=\"text\">abc</atem:parameter></atem:invoke></atem:function_calls>";
        let events = feed(&mut parser(), text, text.len());
        assert!(
            events
                .iter()
                .any(|e| matches!(e, Event::ToolEnd { index: 0 }))
        );
    }

    #[test]
    fn incomplete_calls_fail_at_eos_and_remain_incomplete_at_limits() {
        for cause in [
            Termination::Eos,
            Termination::OutputLimit,
            Termination::Cancelled,
            Termination::ExecutionError,
            Termination::UserStop,
        ] {
            let mut parser = parser();
            parser.state = State::Tool;
            parser
                .push(Input::Text(
                    "<atem:function_calls><atem:invoke name=\"lookup\">",
                ))
                .unwrap();
            assert_eq!(parser.finish(cause).is_err(), cause == Termination::Eos);
        }
    }

    #[test]
    fn atem_attributes_decode_entities_and_preserve_scalar_strings() {
        let calls=parse_atem("<atem:function_calls><atem:invoke name=\"a&amp;&quot;&#39;&lt;&gt;\"><atem:parameter name=\"p&amp;\">  3\n</atem:parameter></atem:invoke></atem:function_calls>",&[]).unwrap();
        assert_eq!(calls[0].0, "a&\"'<>");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].1).unwrap(),
            json!({"p&":"  3\n"})
        );
    }
    #[test]
    fn recipient_and_invocation_must_name_the_selected_tool() {
        for (recipient, invoke) in [("other", "lookup"), ("lookup", "other")] {
            let text = format!(
                " to={recipient}<|message|><atem:function_calls><atem:invoke name=\"{invoke}\"></atem:invoke></atem:function_calls>"
            );
            let mut parser = parser();
            let (header, body) = text.split_once(MESSAGE).unwrap();
            parser.push(Input::Text(header)).unwrap();
            parser.push(Input::Token(2)).unwrap();
            let header_result = parser.push(Input::Text(MESSAGE));
            if recipient == "other" {
                assert!(header_result.is_err());
            } else {
                header_result.unwrap();
                parser.push(Input::Text(body)).unwrap();
                assert!(parser.finish(Termination::Eos).is_err());
            }
        }
    }
    #[test]
    fn complete_assistant_frames_parse_after_a_closed_prompt() {
        let mut parser = parser_with_start(OutputStart::RecipientFrame);
        let events = feed(
            &mut parser,
            "<|start|>assistant to=self<|message|>Plan<|eom|><|start|>assistant to=user<|message|>Done",
            0,
        );
        assert_eq!(
            events,
            vec![
                Event::Reasoning("Plan".into()),
                Event::Content("Done".into())
            ]
        );
    }
    #[test]
    fn generic_tool_recipient_uses_one_registered_invocation_per_frame() {
        let call = "<atem:function_calls><atem:invoke name=\"lookup\"></atem:invoke></atem:function_calls>";
        let text = format!(
            " to=tool<|message|>{call}<|eom|><|start|>assistant to=lookup<|message|>{call}"
        );
        let events = feed(&mut parser(), &text, 0);
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, Event::ToolBegin { .. }))
                .count(),
            2
        );
        let mut parser = parser();
        parser.push(Input::Text(" to=tool")).unwrap();
        parser.push(Input::Token(2)).unwrap();
        parser.push(Input::Text("<|message|><atem:function_calls><atem:invoke name=\"lookup\"></atem:invoke><atem:invoke name=\"lookup\"></atem:invoke></atem:function_calls>")).unwrap();
        assert!(parser.finish(Termination::Eos).is_err());
    }

    #[test]
    fn header_and_tool_buffers_enforce_one_mib_bound() {
        let oversized = "x".repeat((1 << 20) + 1);
        let mut header_parser = parser();
        let error = header_parser
            .push(Input::Text(&oversized))
            .err()
            .expect("oversized recipient header must fail");
        assert!(error.to_string().contains("1 MiB"), "{error}");

        let mut tool_parser = parser();
        tool_parser.push(Input::Text(" to=tool")).unwrap();
        tool_parser.push(Input::Token(2)).unwrap();
        tool_parser.push(Input::Text("<|message|>")).unwrap();
        let error = tool_parser
            .push(Input::Text(&oversized))
            .err()
            .expect("oversized recipient tool call must fail");
        assert!(error.to_string().contains("1 MiB"), "{error}");
    }

    #[test]
    fn atem_unconstrained_schemas_preserve_nested_and_top_level_json_values() {
        let tools = [json!({
            "type": "function",
            "function": {
                "name": "apply_filters",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filters": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "column": {"type": "string"},
                                    "value": {}
                                }
                            }
                        },
                        "payload": {},
                        "label": {"type": "string"}
                    },
                    "additionalProperties": true
                }
            }
        })];
        let body = concat!(
            "<atem:function_calls><atem:invoke name=\"apply_filters\">",
            "<atem:parameter name=\"filters\">",
            r#"[{"column":"name","value":["user_input"]},{"column":"type","value":["SPAN"]}]"#,
            "</atem:parameter>",
            "<atem:parameter name=\"payload\">[\"x\"]</atem:parameter>",
            "<atem:parameter name=\"label\">[\"keep_string\"]</atem:parameter>",
            "<atem:parameter name=\"extra\">plain text</atem:parameter>",
            "</atem:invoke></atem:function_calls>"
        );
        let calls = parse_atem(body, &tools).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].1).unwrap(),
            json!({
                "filters": [
                    {"column": "name", "value": ["user_input"]},
                    {"column": "type", "value": ["SPAN"]}
                ],
                "payload": ["x"],
                "label": "[\"keep_string\"]",
                "extra": "plain text"
            })
        );
    }

    fn parser_with_tools(tools: Vec<Value>) -> RecipientOutput {
        RecipientOutput::new(
            OutputConfig {
                structured: false,
                start: OutputStart::RecipientHeader,
                tools,
            },
            vec![
                (1, START.into()),
                (2, MESSAGE.into()),
                (3, END.into()),
                (4, TURN_END.into()),
            ],
        )
    }

    #[test]
    fn doubled_bare_tool_names_normalize_and_preserve_parameter_schemas() {
        for (recipient, invoke) in [
            ("lookup", "lookup.lookup"),
            ("lookup.lookup", "lookup.lookup"),
            ("lookup.lookup", "lookup"),
            ("tool", "lookup.lookup"),
        ] {
            let text = format!(
                concat!(
                    " to={recipient}<|message|><atem:function_calls>\n",
                    "<atem:invoke name=\"{invoke}\">\n",
                    "<atem:parameter name=\"text\">true</atem:parameter>\n",
                    "<atem:parameter name=\"n\">0003</atem:parameter>\n",
                    "<atem:parameter name=\"ok\">true</atem:parameter>\n",
                    "<atem:parameter name=\"list\">[1,2]</atem:parameter>\n",
                    "</atem:invoke>\n</atem:function_calls>"
                ),
                recipient = recipient,
                invoke = invoke,
            );
            let mut parser = parser();
            let events = feed(&mut parser, &text, text.len());
            let name = events
                .iter()
                .find_map(|e| match e {
                    Event::ToolBegin { name, .. } => Some(name.as_str()),
                    _ => None,
                })
                .expect("expected ToolBegin");
            assert_eq!(name, "lookup", "recipient={recipient} invoke={invoke}");
            let args = events
                .iter()
                .find_map(|e| match e {
                    Event::ToolArguments { text, .. } => {
                        Some(serde_json::from_str::<Value>(text).unwrap())
                    }
                    _ => None,
                })
                .expect("expected ToolArguments");
            // `"text": "true"` stays a string only when parameter schema lookup
            // resolves the normalized `"lookup"` tool definition.
            assert_eq!(
                args,
                json!({"text": "true", "n": 3, "ok": true, "list": [1, 2]}),
                "recipient={recipient} invoke={invoke}"
            );
        }
    }

    #[test]
    fn doubled_normalization_preserves_exact_names_and_rejects_other_dotted_spellings() {
        let with_sibling = vec![
            json!({"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}),
            json!({"type": "function", "function": {"name": "lookup.temperature", "parameters": {"type": "object", "properties": {}}}}),
        ];
        // Exact dotted registration wins over bare head.
        let mut p = parser_with_tools(with_sibling.clone());
        let events = feed(
            &mut p,
            r#" to=lookup.temperature<|message|><atem:function_calls><atem:invoke name="lookup.temperature"></atem:invoke></atem:function_calls>"#,
            0,
        );
        assert!(events.iter().any(|e| matches!(e, Event::ToolBegin { name, .. } if name == "lookup.temperature")));

        // Doubled bare tool name collapses even when dotted siblings exist.
        let mut p = parser_with_tools(with_sibling.clone());
        let events = feed(
            &mut p,
            r#" to=lookup<|message|><atem:function_calls><atem:invoke name="lookup.lookup"></atem:invoke></atem:function_calls>"#,
            0,
        );
        assert!(events.iter().any(|e| matches!(e, Event::ToolBegin { name, .. } if name == "lookup")));

        // Single-tool catalogs (as under ToolChoice::Named filtering) must still
        // reject non-doubled dotted names, trailing dots, multi-dot/whitespace
        // tails, and mismatched header/invoke pairs.
        let single_tool = vec![
            json!({"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}),
        ];
        for (recipient, invoke) in [
            ("lookup", "lookup.temperature"),
            ("lookup", "lookup.fetch"),
            ("lookup", "lookup."),
            ("lookup", "lookup.lookup."),
            ("lookup", "lookup.lookup.extra"),
            ("lookup", "lookup. lookup"),
            ("lookup.alpha", "lookup.beta"),
            ("tool", "lookup.fetch"),
            ("tool", "lookup."),
            ("tool", "weather.lookup"),
            ("lookup.fetch", "lookup"),
        ] {
            let mut p = parser_with_tools(single_tool.clone());
            let text = format!(
                r#" to={recipient}<|message|><atem:function_calls><atem:invoke name="{invoke}"></atem:invoke></atem:function_calls>"#
            );
            assert!(
                try_feed(&mut p, &text, 0).is_err(),
                "expected error for recipient={recipient} invoke={invoke}"
            );
        }

        // Distinct registered tools in `tail` must not collapse either.
        let two_bare = vec![
            json!({"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {}}}}),
            json!({"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {}}}}),
        ];
        for (recipient, invoke) in [
            ("bash", "bash.read"),
            ("bash", "bash.read."),
            ("bash", "bash.read.extra"),
            ("bash", "bash. read"),
            ("tool", "bash.read"),
            ("tool", "weather.read"),
            ("bash.read", "bash"),
        ] {
            let mut p = parser_with_tools(two_bare.clone());
            let text = format!(
                r#" to={recipient}<|message|><atem:function_calls><atem:invoke name="{invoke}"></atem:invoke></atem:function_calls>"#
            );
            assert!(
                try_feed(&mut p, &text, 0).is_err(),
                "expected error for recipient={recipient} invoke={invoke}"
            );
        }
    }

    #[test]
    fn ambiguous_bare_namespaced_dotted_name_does_not_fall_through_to_doubled_collapse() {
        let tools = vec![
            json!({"type": "function", "function": {"name": "a__lookup.lookup", "namespace": "a", "parameters": {"type": "object", "properties": {}}}}),
            json!({"type": "function", "function": {"name": "b__lookup.lookup", "namespace": "b", "parameters": {"type": "object", "properties": {}}}}),
            json!({"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}),
        ];
        // Emitting `lookup.lookup` matches two namespaced tools as a bare name and must
        // reject as ambiguous rather than collapsing `lookup.lookup` -> `lookup`.
        let mut p = parser_with_tools(tools.clone());
        assert!(
            try_feed(
                &mut p,
                r#" to=lookup.lookup<|message|><atem:function_calls><atem:invoke name="lookup.lookup"></atem:invoke></atem:function_calls>"#,
                0
            )
            .is_err()
        );
        let mut p = parser_with_tools(tools);
        assert!(
            try_feed(
                &mut p,
                r#" to=tool<|message|><atem:function_calls><atem:invoke name="lookup.lookup"></atem:invoke></atem:function_calls>"#,
                0
            )
            .is_err()
        );
    }
    #[test]
    fn atem_resolves_local_schema_refs_for_scalars_and_nested_containers() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "$defs": {
                        "Zip": {"type": "string"},
                        "Filter": {
                            "type": "object",
                            "properties": {
                                "limit": {"type": "integer"},
                                "zip": {"$ref": "#/$defs/Zip"}
                            }
                        }
                    },
                    "type": "object",
                    "properties": {
                        "zip": {"$ref": "#/$defs/Zip"},
                        "filter": {"anyOf": [{"$ref": "#/$defs/Filter"}, {"type": "null"}]}
                    }
                }
            }
        })];
        let mut p = parser_with_tools(tools);
        let text = concat!(
            " to=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\">",
            "<atem:parameter name=\"zip\">12345</atem:parameter>",
            "<atem:parameter name=\"filter\">{\"limit\":\"10\",\"zip\":\"001\"}</atem:parameter>",
            "</atem:invoke></atem:function_calls>"
        );
        let events = feed(&mut p, text, 0);
        let raw_args = events
            .iter()
            .find_map(|event| match event {
                Event::ToolArguments { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .unwrap();
        let args: Value = serde_json::from_str(raw_args).unwrap();
        assert_eq!(
            args,
            json!({"zip": "12345", "filter": {"limit": 10, "zip": "001"}})
        );

        // Large $ref-free array (>12,000 elements) and a budget-exhausting parameter placed first
        // do not corrupt subsequent string, container, or undeclared parameters.
        let n = 15_000;
        let ids_payload = format!("[{}]", vec!["\"1\""; n].join(","));
        let exhaust_branches: Vec<Value> = (0..(crate::output::tagged::MAX_SCHEMA_WORK + 64))
            .map(|_| json!({"type": "string"}))
            .collect();
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "batch",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "exhaust": {"anyOf": exhaust_branches},
                        "ids": {"type": "array", "items": {"type": "integer"}},
                        "zip": {"type": "string"}
                    }
                }
            }
        })];
        let mut p = parser_with_tools(tools);
        let text = format!(
            " to=batch<|message|><atem:function_calls><atem:invoke name=\"batch\">\
<atem:parameter name=\"exhaust\">999</atem:parameter>\
<atem:parameter name=\"ids\">{ids_payload}</atem:parameter>\
<atem:parameter name=\"zip\">12345</atem:parameter>\
<atem:parameter name=\"extra\">88</atem:parameter>\
</atem:invoke></atem:function_calls>"
        );
        let events = feed(&mut p, &text, 0);
        let raw_args = events
            .iter()
            .find_map(|event| match event {
                Event::ToolArguments { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .unwrap();
        let args: Value = serde_json::from_str(raw_args).unwrap();
        let ids = args["ids"].as_array().unwrap();
        assert_eq!(ids.len(), n);
        assert_eq!(ids[0], json!(1));
        assert_eq!(ids[n - 1], json!(1));
        assert_eq!(args["exhaust"], json!(999));
        assert_eq!(args["zip"], json!("12345"));
        assert_eq!(args["extra"], json!("88"));
    }

    #[test]
    fn multibyte_control_marker_does_not_panic_when_split_across_chunks() {
        let marker = "<｜ctrl｜>";
        let mut p = RecipientOutput::new(
            OutputConfig {
                structured: false,
                start: super::super::tagged::OutputStart::Content,
                tools: vec![],
            },
            vec![(99, marker.into())],
        );
        p.push(Input::Token(99)).unwrap();
        let mut events = p.push(Input::Text("hi<｜")).unwrap();
        events.extend(p.push(Input::Text("ctrl｜>bye")).unwrap());
        events.extend(p.finish(Termination::Eos).unwrap());
        let content: String = events
            .into_iter()
            .filter_map(|e| match e {
                Event::Content(t) => Some(t),
                _ => None,
            })
            .collect();
        assert_eq!(content, format!("hi{marker}bye"));
    }

    fn parser_with_options(
        start: OutputStart,
        tools: Vec<Value>,
        allow_undeclared: bool,
    ) -> RecipientOutput {
        RecipientOutput::new(
            OutputConfig {
                structured: false,
                start,
                tools,
            },
            vec![
                (1, START.into()),
                (2, MESSAGE.into()),
                (3, END.into()),
                (4, TURN_END.into()),
            ],
        )
        .with_allow_undeclared_tools(allow_undeclared)
    }

    fn single_call(events: &[Event]) -> (&str, Value) {
        let name = events
            .iter()
            .find_map(|e| match e {
                Event::ToolBegin { name, .. } => Some(name.as_str()),
                _ => None,
            })
            .expect("expected ToolBegin");
        let args = events
            .iter()
            .find_map(|e| match e {
                Event::ToolArguments { text, .. } => Some(serde_json::from_str::<Value>(text).unwrap()),
                _ => None,
            })
            .expect("expected ToolArguments");
        assert!(
            events.iter().any(|e| matches!(e, Event::ToolEnd { index: 0 })),
            "expected ToolEnd"
        );
        (name, args)
    }

    #[test]
    fn undeclared_tool_calls_pass_through_when_allowed() {
        let lookup_tool = vec![json!({
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}
            }
        })];

        // Declared tools present + undeclared named recipient; untyped parameters stay strings.
        let mut p = parser_with_options(OutputStart::RecipientHeader, lookup_tool.clone(), true);
        let events = feed(
            &mut p,
            concat!(
                " to=web_search<|message|><atem:function_calls>",
                "<atem:invoke name=\"web_search\">",
                "<atem:parameter name=\"query\">rust</atem:parameter>",
                "<atem:parameter name=\"limit\">0003</atem:parameter>",
                "<atem:parameter name=\"exact\">true</atem:parameter>",
                "</atem:invoke></atem:function_calls><|eom|>"
            ),
            0,
        );
        assert_eq!(
            single_call(&events),
            ("web_search", json!({"query": "rust", "limit": "0003", "exact": "true"}))
        );

        // Empty tool catalog + undeclared named recipient.
        let mut p = parser_with_options(OutputStart::RecipientHeader, vec![], true);
        let events = feed(
            &mut p,
            concat!(
                " to=recall<|message|><atem:function_calls>",
                "<atem:invoke name=\"recall\"><atem:parameter name=\"topic\">deploy</atem:parameter></atem:invoke>",
                "</atem:function_calls><|eom|>"
            ),
            0,
        );
        assert_eq!(single_call(&events), ("recall", json!({"topic": "deploy"})));

        // Generic `to=tool` with undeclared invocation (both with declared tools and `tools: []`).
        for tools in [lookup_tool.clone(), vec![]] {
            let mut p = parser_with_options(OutputStart::RecipientHeader, tools, true);
            let events = feed(
                &mut p,
                concat!(
                    " to=tool<|message|><atem:function_calls>",
                    "<atem:invoke name=\"web_fetch\"><atem:parameter name=\"url\">https://example.com</atem:parameter></atem:invoke>",
                    "</atem:function_calls><|eom|>"
                ),
                0,
            );
            assert_eq!(
                single_call(&events),
                ("web_fetch", json!({"url": "https://example.com"}))
            );
        }

        // Prompt-opened `OutputStart::ToolBody` with undeclared invocation.
        for tools in [lookup_tool, vec![]] {
            let mut p = parser_with_options(OutputStart::ToolBody, tools, true);
            let events = feed(
                &mut p,
                concat!(
                    "<atem:function_calls>",
                    "<atem:invoke name=\"web_fetch\"><atem:parameter name=\"url\">https://example.com</atem:parameter></atem:invoke>",
                    "</atem:function_calls><|eom|>"
                ),
                0,
            );
            assert_eq!(
                single_call(&events),
                ("web_fetch", json!({"url": "https://example.com"}))
            );
        }
    }

    #[test]
    fn undeclared_narration_then_call_survives_every_utf8_split() {
        let text = concat!(
            " to=self<|message|>Plan café 世界<|eom|>",
            "<|start|>assistant to=commentary<|message|>Searching café 世界…\n<|eom|>",
            "<|start|>assistant to=web_search<|message|><atem:function_calls>",
            "<atem:invoke name=\"web_search\"><atem:parameter name=\"query\">café 世界</atem:parameter></atem:invoke>",
            "</atem:function_calls><|eom|>"
        );
        for split in text
            .char_indices()
            .map(|(at, _)| at)
            .chain(std::iter::once(text.len()))
        {
            let mut p = parser().with_allow_undeclared_tools(true);
            let events = feed(&mut p, text, split);
            let content: String = events
                .iter()
                .filter_map(|e| match e {
                    Event::Content(s) => Some(s.as_str()),
                    _ => None,
                })
                .collect();
            let reasoning: String = events
                .iter()
                .filter_map(|e| match e {
                    Event::Reasoning(s) => Some(s.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(content, "Searching café 世界…\n", "split {split}");
            assert_eq!(reasoning, "Plan café 世界", "split {split}");
            assert_eq!(
                single_call(&events),
                ("web_search", json!({"query": "café 世界"}))
            );
        }
    }

    #[test]
    fn suppressed_eos_closes_undeclared_tool_frame() {
        for (tools, recipient) in [
            (vec![], "recall"),
            (vec![], "tool"),
            (
                vec![json!({"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}})],
                "web_search",
            ),
        ] {
            let invoke = if recipient == "tool" { "web_fetch" } else { recipient };
            let text = format!(
                " to={recipient}<|message|><atem:function_calls><atem:invoke name=\"{invoke}\"><atem:parameter name=\"q\">abc</atem:parameter></atem:invoke></atem:function_calls>"
            );
            let mut p = parser_with_options(OutputStart::RecipientHeader, tools, true);
            let events = feed(&mut p, &text, text.len());
            assert_eq!(single_call(&events), (invoke, json!({"q": "abc"})));
        }
    }

    #[test]
    fn undeclared_mode_rejects_empty_recipient_and_preserves_single_dot() {
        for empty_header in [" to=<|message|>", " to=   <|message|>"] {
            for tools in [
                vec![],
                vec![json!({"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}})],
            ] {
                for allow in [false, true] {
                    let mut p = parser_with_options(OutputStart::RecipientHeader, tools.clone(), allow);
                    let err = try_feed(&mut p, empty_header, 0)
                        .expect_err("empty recipient header must fail");
                    assert_eq!(err.to_string(), "recipient header is empty");
                }
            }
        }

        // `"."` must not collapse to `""` during doubled-name checking.
        let mut p = parser_with_options(OutputStart::RecipientHeader, vec![], true);
        let events = feed(
            &mut p,
            r#" to=.<|message|><atem:function_calls><atem:invoke name="."></atem:invoke></atem:function_calls><|eom|>"#,
            0,
        );
        assert_eq!(single_call(&events), (".", json!({})));

        let mut p = parser_with_options(OutputStart::RecipientHeader, vec![], true);
        let err = try_feed(
            &mut p,
            r#" to=.<|message|><atem:function_calls><atem:invoke name=""></atem:invoke></atem:function_calls><|eom|>"#,
            0,
        )
        .expect_err("empty invoke name must fail");
        assert_eq!(err.to_string(), "ATEM function name is empty");
    }

    #[test]
    fn undeclared_mode_rejects_recipient_invocation_mismatches_and_multi_calls() {
        for (recipient, invoke) in [
            ("web_search", "lookup"),
            ("lookup", "web_search"),
            ("web_search", "web_fetch"),
            ("web_search", "web_search.web_search"),
            ("foo.foo", "foo"),
        ] {
            let mut p = parser().with_allow_undeclared_tools(true);
            let text = format!(
                r#" to={recipient}<|message|><atem:function_calls><atem:invoke name="{invoke}"></atem:invoke></atem:function_calls><|eom|>"#
            );
            let err = try_feed(&mut p, &text, 0)
                .expect_err(&format!("expected mismatch error for {recipient} vs {invoke}"));
            assert!(
                err.to_string().contains("does not match"),
                "unexpected error for {recipient} vs {invoke}: {err}"
            );
        }

        let mut p = parser_with_options(OutputStart::RecipientHeader, vec![], true);
        let err = try_feed(
            &mut p,
            r#" to=tool<|message|><atem:function_calls><atem:invoke name="a"></atem:invoke><atem:invoke name="b"></atem:invoke></atem:function_calls><|eom|>"#,
            0,
        )
        .expect_err("multiple invocations must fail");
        assert_eq!(
            err.to_string(),
            "recipient frames require exactly one ATEM invocation"
        );
    }

    #[test]
    fn undeclared_mode_rejects_ambiguous_bare_dotted_and_doubled_names() {
        let dotted_ambiguous = vec![
            json!({"type": "function", "function": {"name": "a__lookup.lookup", "namespace": "a", "parameters": {"type": "object", "properties": {}}}}),
            json!({"type": "function", "function": {"name": "b__lookup.lookup", "namespace": "b", "parameters": {"type": "object", "properties": {}}}}),
            json!({"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}),
        ];
        for (recipient, invoke) in [("lookup.lookup", "lookup.lookup"), ("tool", "lookup.lookup")] {
            let mut p = parser_with_options(OutputStart::RecipientHeader, dotted_ambiguous.clone(), true);
            let text = format!(
                r#" to={recipient}<|message|><atem:function_calls><atem:invoke name="{invoke}"></atem:invoke></atem:function_calls><|eom|>"#
            );
            let err = try_feed(&mut p, &text, 0).expect_err("ambiguous dotted name must fail");
            assert!(err.to_string().contains("ambiguous"), "{err}");
        }
        let mut p = parser_with_options(OutputStart::ToolBody, dotted_ambiguous, true);
        let err = try_feed(
            &mut p,
            r#"<atem:function_calls><atem:invoke name="lookup.lookup"></atem:invoke></atem:function_calls><|eom|>"#,
            0,
        )
        .expect_err("ambiguous dotted ToolBody invocation must fail");
        assert!(err.to_string().contains("ambiguous"), "{err}");

        let bare_ambiguous = vec![
            json!({"type": "function", "function": {"name": "a__lookup", "namespace": "a", "parameters": {"type": "object", "properties": {}}}}),
            json!({"type": "function", "function": {"name": "b__lookup", "namespace": "b", "parameters": {"type": "object", "properties": {}}}}),
        ];
        for (recipient, invoke) in [
            ("lookup", "lookup"),
            ("tool", "lookup"),
            ("lookup.lookup", "lookup.lookup"),
            ("tool", "lookup.lookup"),
        ] {
            let mut p = parser_with_options(OutputStart::RecipientHeader, bare_ambiguous.clone(), true);
            let text = format!(
                r#" to={recipient}<|message|><atem:function_calls><atem:invoke name="{invoke}"></atem:invoke></atem:function_calls><|eom|>"#
            );
            let err = try_feed(&mut p, &text, 0)
                .expect_err(&format!("ambiguous {recipient}/{invoke} must fail"));
            assert!(err.to_string().contains("ambiguous"), "{err}");
        }
        for invoke in ["lookup", "lookup.lookup"] {
            let mut p = parser_with_options(OutputStart::ToolBody, bare_ambiguous.clone(), true);
            let text = format!(
                r#"<atem:function_calls><atem:invoke name="{invoke}"></atem:invoke></atem:function_calls><|eom|>"#
            );
            let err = try_feed(&mut p, &text, 0)
                .expect_err(&format!("ambiguous ToolBody {invoke} must fail"));
            assert!(err.to_string().contains("ambiguous"), "{err}");
        }
    }

    #[test]
    fn undeclared_mode_keeps_unregistered_doubled_names_verbatim_and_normalizes_registered() {
        // Unregistered doubled name stays verbatim.
        for recipient in ["foo.foo", "tool"] {
            let mut p = parser().with_allow_undeclared_tools(true);
            let text = format!(
                r#" to={recipient}<|message|><atem:function_calls><atem:invoke name="foo.foo"><atem:parameter name="n">0003</atem:parameter></atem:invoke></atem:function_calls><|eom|>"#
            );
            let events = feed(&mut p, &text, 0);
            assert_eq!(single_call(&events), ("foo.foo", json!({"n": "0003"})));
        }

        // Registered doubled name still normalizes to canonical name with schema coercion.
        for (recipient, invoke) in [
            ("lookup", "lookup.lookup"),
            ("lookup.lookup", "lookup"),
            ("lookup.lookup", "lookup.lookup"),
            ("tool", "lookup.lookup"),
        ] {
            let mut p = parser().with_allow_undeclared_tools(true);
            let text = format!(
                concat!(
                    " to={recipient}<|message|><atem:function_calls>",
                    "<atem:invoke name=\"{invoke}\">",
                    "<atem:parameter name=\"text\">true</atem:parameter>",
                    "<atem:parameter name=\"n\">0003</atem:parameter>",
                    "<atem:parameter name=\"ok\">true</atem:parameter>",
                    "</atem:invoke></atem:function_calls><|eom|>"
                ),
                recipient = recipient,
                invoke = invoke,
            );
            let events = feed(&mut p, &text, 0);
            assert_eq!(
                single_call(&events),
                ("lookup", json!({"text": "true", "n": 3, "ok": true}))
            );
        }
    }

    #[test]
    fn undeclared_tool_calls_are_rejected_when_disallowed() {
        // Declared tools present + undeclared named recipient.
        let mut p = parser();
        let err = try_feed(
            &mut p,
            r#" to=web_search<|message|><atem:function_calls><atem:invoke name="web_search"></atem:invoke></atem:function_calls><|eom|>"#,
            0,
        )
        .expect_err("undeclared named recipient must fail when disallowed");
        assert_eq!(err.to_string(), "recipient names an unavailable tool");

        // Empty tools + undeclared named recipient or `to=tool`.
        for header in ["recall", "tool"] {
            let mut p = parser_with_options(OutputStart::RecipientHeader, vec![], false);
            let text = format!(
                r#" to={header}<|message|><atem:function_calls><atem:invoke name="recall"></atem:invoke></atem:function_calls><|eom|>"#
            );
            let err = try_feed(&mut p, &text, 0)
                .expect_err(&format!("to={header} with tools=[] must fail when disallowed"));
            assert_eq!(err.to_string(), "recipient names an unavailable tool");
        }

        // Declared tools + `to=tool` with undeclared invocation.
        let mut p = parser();
        assert!(
            try_feed(
                &mut p,
                r#" to=tool<|message|><atem:function_calls><atem:invoke name="web_search"></atem:invoke></atem:function_calls><|eom|>"#,
                0
            )
            .is_err()
        );

        // `OutputStart::ToolBody` with undeclared invocation (both with declared tools and `tools: []`).
        for tools in [
            vec![json!({"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}})],
            vec![],
        ] {
            let mut p = parser_with_options(OutputStart::ToolBody, tools, false);
            assert!(
                try_feed(
                    &mut p,
                    r#"<atem:function_calls><atem:invoke name="web_search"></atem:invoke></atem:function_calls><|eom|>"#,
                    0
                )
                .is_err()
            );
        }
    }

    #[test]
    fn output_pipeline_wires_allow_undeclared_tools_into_recipient_output() {
        use crate::model::contract::{ToolParser, ToolParserKind};
        use crate::output::{OutputConfig as PipelineConfig, OutputPipeline};

        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::Atem,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let controls = vec![
            (1, START.into()),
            (2, MESSAGE.into()),
            (3, END.into()),
            (4, TURN_END.into()),
        ];

        for allow in [false, true] {
            let mut pipeline = OutputPipeline::new(PipelineConfig {
                syntax: syntax.clone(),
                control_tokens: controls.clone(),
                structured_allows_tools: false,
                allow_undeclared_tools: allow,
                content: OutputConfig {
                    structured: false,
                    start: OutputStart::RecipientHeader,
                    tools: vec![],
                },
            });
            pipeline.push(Input::Text(" to=web_search")).unwrap();
            pipeline.push(Input::Token(2)).unwrap();
            let header = pipeline.push(Input::Text(MESSAGE));
            if !allow {
                assert_eq!(
                    header.unwrap_err().to_string(),
                    "recipient names an unavailable tool"
                );
                continue;
            }
            header.unwrap();
            let mut events = pipeline
                .push(Input::Text(
                    r#"<atem:function_calls><atem:invoke name="web_search"><atem:parameter name="q">rust</atem:parameter></atem:invoke></atem:function_calls>"#,
                ))
                .unwrap();
            pipeline.push(Input::Token(3)).unwrap();
            events.extend(pipeline.push(Input::Text(END)).unwrap());
            events.extend(pipeline.finish(Termination::Eos).unwrap());
            assert_eq!(single_call(&events), ("web_search", json!({"q": "rust"})));
        }
    }
}
