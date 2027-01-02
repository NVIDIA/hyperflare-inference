/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! XML attribute function/parameter tags (`<function name="..."><param name="...">...</param></function>`)
//! with optional `<![CDATA[...]]>` value blocks.

use crate::{
    Result,
    output::tagged::{Candidate, RawArguments, ToolDialect, parameter_value, strict_nonstring_raw},
};
use serde_json::Value;
use std::borrow::Cow;

#[cfg(test)]
use crate::output::tagged::{OutputConfig, OutputStart, TaggedOutput};

/// Parameter element tokens read by `XmlFunctionElements` beyond `ToolDialect::OPEN`/`CLOSE`.
pub(crate) const PARAM_MARKERS: [&str; 2] = ["<param", "</param>"];

#[inline]
fn trim_xml_ws(mut s: &str) -> &str {
    while matches!(s.as_bytes().first(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
        s = &s[1..];
    }
    s
}

#[inline]
fn find_ascii_byte(s: &str, needle: u8) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn has_disallowed_name_byte(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if matches!(bytes[i], b'<' | b'>' | b'\n' | b'\r') {
            return true;
        }
        i += 1;
    }
    false
}

enum TagNameMatch<'a> {
    Matched { name: &'a str, tail: &'a str },
    Incomplete,
    Mismatch,
}

fn match_named_tag<'a>(text: &'a str, tag_prefix: Option<&str>) -> TagNameMatch<'a> {
    let after = match tag_prefix {
        Some(prefix) => match text.strip_prefix(prefix) {
            Some(rest) => {
                if rest.is_empty() {
                    return TagNameMatch::Incomplete;
                }
                rest
            }
            None => {
                return if prefix.starts_with(text) {
                    TagNameMatch::Incomplete
                } else {
                    TagNameMatch::Mismatch
                };
            }
        },
        None => text,
    };
    let s = trim_xml_ws(after);
    if s.is_empty() {
        return TagNameMatch::Incomplete;
    }
    let Some(after_name) = s.strip_prefix("name") else {
        return if "name".starts_with(s) {
            TagNameMatch::Incomplete
        } else {
            TagNameMatch::Mismatch
        };
    };
    let after_name = trim_xml_ws(after_name);
    if after_name.is_empty() {
        return TagNameMatch::Incomplete;
    }
    let Some(after_eq) = after_name.strip_prefix('=') else {
        return TagNameMatch::Mismatch;
    };
    let after_eq = trim_xml_ws(after_eq);
    if after_eq.is_empty() {
        return TagNameMatch::Incomplete;
    }
    let quote = match after_eq.as_bytes()[0] {
        q @ (b'"' | b'\'') => q,
        _ => return TagNameMatch::Mismatch,
    };
    let rest_q = &after_eq[1..];
    let Some(end_q) = find_ascii_byte(rest_q, quote) else {
        return if has_disallowed_name_byte(rest_q) {
            TagNameMatch::Mismatch
        } else {
            TagNameMatch::Incomplete
        };
    };
    let name = &rest_q[..end_q];
    if name.is_empty() || has_disallowed_name_byte(name) {
        return TagNameMatch::Mismatch;
    }
    let after_q = trim_xml_ws(&rest_q[end_q + 1..]);
    if after_q.is_empty() {
        return TagNameMatch::Incomplete;
    }
    match after_q.strip_prefix('>') {
        Some(tail) => TagNameMatch::Matched { name, tail },
        None => TagNameMatch::Mismatch,
    }
}

fn parse_named_tag<'a>(text: &'a str, tag_prefix: Option<&str>) -> Option<(&'a str, &'a str)> {
    match match_named_tag(text, tag_prefix) {
        TagNameMatch::Matched { name, tail } => Some((name, tail)),
        TagNameMatch::Incomplete | TagNameMatch::Mismatch => None,
    }
}

fn unescape_xml_entities(raw: &str) -> Cow<'_, str> {
    const MAX_ENTITY_BODY_BYTES: usize = 16;
    if !raw.contains('&') {
        return Cow::Borrowed(raw);
    }
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after_amp = &rest[amp + 1..];
        let mut semi_pos = None;
        for (i, &b) in after_amp.as_bytes().iter().take(MAX_ENTITY_BODY_BYTES).enumerate() {
            if b == b';' {
                semi_pos = Some(i);
                break;
            }
            if !matches!(b, b'#' | b'0'..=b'9' | b'A'..=b'Z' | b'a'..=b'z') {
                break;
            }
        }
        let decoded = semi_pos.and_then(|semi| {
            let entity = &after_amp[..semi];
            let ch = match entity {
                "lt" => Some('<'),
                "gt" => Some('>'),
                "amp" => Some('&'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                    u32::from_str_radix(&entity[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                }
                _ if entity.starts_with('#') => {
                    entity[1..].parse::<u32>().ok().and_then(char::from_u32)
                }
                _ => None,
            }?;
            Some((ch, semi + 1))
        });
        if let Some((ch, advance)) = decoded {
            out.push(ch);
            rest = &after_amp[advance..];
        } else {
            out.push('&');
            rest = after_amp;
        }
    }
    out.push_str(rest);
    Cow::Owned(out)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PendingXmlValue {
    #[default]
    Plain,
    /// Inside `<![CDATA[...` before the closing `]]>`.
    CdataBody,
    /// Past `]]>` inside a CDATA `<param>`, skipping optional XML whitespace before `</param>`.
    CdataAfterClose,
}

struct ActiveXmlJsonParam {
    param_offset: usize,
    value_offset: usize,
    key: String,
    json_scan_offset: usize,
    json_quoted: bool,
    json_escaped: bool,
}

#[derive(Default)]
pub struct XmlStreamState {
    parsed_up_to: usize,
    raw_function_name: Option<String>,
    arguments: RawArguments,
    remaining_call_budget: Option<usize>,
    pending_value: PendingXmlValue,
    active_json_param: Option<ActiveXmlJsonParam>,
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let mut i = 0;
    while i + needle.len() <= haystack.len() {
        if &haystack[i..i + needle.len()] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn scan_value_end_for_pending(
    tail: &str,
    pending: &mut PendingXmlValue,
) -> std::result::Result<usize, usize> {
    const PARAM_CLOSE: &[u8] = b"</param>";
    const CDATA_CLOSE: &[u8] = b"]]>";
    let bytes = tail.as_bytes();
    let mut offset = 0usize;

    if *pending == PendingXmlValue::Plain {
        return match find_subslice(bytes, PARAM_CLOSE) {
            Some(at) => Ok(at + PARAM_CLOSE.len()),
            None => Err(tail.len() - super::tagged::partial_marker(tail, &["</param>"])),
        };
    }

    if *pending == PendingXmlValue::CdataBody {
        let Some(at) = find_subslice(bytes, CDATA_CLOSE) else {
            return Err(tail.len() - super::tagged::partial_marker(tail, &["]]>"]));
        };
        offset = at + CDATA_CLOSE.len();
        *pending = PendingXmlValue::CdataAfterClose;
    }

    while offset < bytes.len() && matches!(bytes[offset], b' ' | b'\t' | b'\r' | b'\n') {
        offset += 1;
    }
    let rem = &tail[offset..];
    if rem.is_empty() {
        return Err(offset);
    }
    if rem.starts_with("</param>") {
        *pending = PendingXmlValue::Plain;
        return Ok(offset + PARAM_CLOSE.len());
    }
    if "</param>".starts_with(rem) {
        return Err(offset);
    }
    *pending = PendingXmlValue::Plain;
    Ok(offset)
}

pub struct XmlFunctionElements;

impl XmlFunctionElements {
    fn parse_body_with_state(
        body: &str,
        tools: &[Value],
        state: &mut XmlStreamState,
    ) -> Result<Candidate> {
        if state.parsed_up_to > body.len()
            || state
                .active_json_param
                .as_ref()
                .is_some_and(|p| p.json_scan_offset > body.len())
        {
            *state = XmlStreamState::default();
        }
        if state.raw_function_name.is_none() {
            let (raw_name, rest) = parse_named_tag(body, None)
                .ok_or("XML tool call requires function name attribute")?;
            state.raw_function_name = Some(raw_name.to_owned());
            state.parsed_up_to = body.len() - rest.len();
        }
        let raw_name = state.raw_function_name.as_deref().unwrap();
        let (name, function) = crate::output::resolve_tool(tools, raw_name);
        let strict = function.is_some_and(|f| f["strict"].as_bool() == Some(true));
        let parameters = function.and_then(|function| function.get("parameters"));
        let mut work = match state.remaining_call_budget {
            Some(budget) => super::tagged::SchemaWork::with_call_budget(parameters, budget),
            None => super::tagged::SchemaWork::new(parameters),
        };

        let mut rest = &body[state.parsed_up_to..];
        while !rest.trim().is_empty() {
            let trimmed = rest.trim_start();
            let param_offset = body.len() - trimmed.len();

            if let Some(active) = state.active_json_param.as_mut() {
                if active.param_offset == param_offset {
                    super::tagged::advance_json_string(
                        &body.as_bytes()[active.json_scan_offset..],
                        &mut active.json_quoted,
                        &mut active.json_escaped,
                    );
                    active.json_scan_offset = body.len();
                    if active.json_quoted {
                        state.parsed_up_to = param_offset;
                        state.remaining_call_budget = Some(work.remaining_call_budget());
                        return Ok(Candidate::InJsonString);
                    }
                    let value_tail = &body[active.value_offset..];
                    let v_trimmed = value_tail.trim_start();
                    let mut stream = serde_json::Deserializer::from_str(v_trimmed)
                        .into_iter::<Box<serde_json::value::RawValue>>();
                    if let Some(Ok(parsed)) = stream.next()
                        && let Some(next) = v_trimmed[stream.byte_offset()..]
                            .trim_start()
                            .strip_prefix("</param>")
                    {
                        let done = state.active_json_param.take().unwrap();
                        state.arguments.insert(done.key, parsed);
                        rest = next;
                        state.parsed_up_to = body.len() - rest.len();
                        continue;
                    }
                    if value_tail.split_once("</param>").is_none() {
                        state.parsed_up_to = param_offset;
                        state.remaining_call_budget = Some(work.remaining_call_budget());
                        state.pending_value = PendingXmlValue::Plain;
                        return Ok(Candidate::IncompleteValue);
                    }
                    state.active_json_param = None;
                } else {
                    state.active_json_param = None;
                }
            }

            let (key, value_tail) = parse_named_tag(trimmed, Some("<param"))
                .ok_or("XML function tool call requires <param name=\"...\"> or </function>")?;
            if state.arguments.contains_key(key) {
                return Err("XML tool parameter names must be unique".into());
            }
            let value_offset = body.len() - value_tail.len();

            let (raw_value, after_param, schema) =
                if let Some(cdata_body) = value_tail.trim_start().strip_prefix("<![CDATA[") {
                    let Some((inner, after_cdata)) = cdata_body.split_once("]]>") else {
                        state.parsed_up_to = param_offset;
                        state.remaining_call_budget = Some(work.remaining_call_budget());
                        state.pending_value = PendingXmlValue::CdataBody;
                        return Ok(Candidate::IncompleteValue);
                    };
                    let after_cdata_trimmed = after_cdata.trim_start();
                    let Some(after_close) = after_cdata_trimmed.strip_prefix("</param>") else {
                        return Err("unexpected text after CDATA block in XML <param>".into());
                    };
                    work.reset_budget();
                    let schema =
                        parameters.and_then(|p| super::tagged::lookup_property(p, key, &mut work));
                    (Cow::Borrowed(inner), after_close, schema)
                } else {
                    work.reset_budget();
                    let schema =
                        parameters.and_then(|p| super::tagged::lookup_property(p, key, &mut work));
                    match super::tagged::container_parameter(
                        value_tail,
                        schema.filter(|_| strict),
                        &mut work,
                    ) {
                        Err(in_str) => {
                            state.parsed_up_to = param_offset;
                            state.remaining_call_budget = Some(work.remaining_call_budget());
                            state.active_json_param = Some(ActiveXmlJsonParam {
                                param_offset,
                                value_offset,
                                key: key.to_owned(),
                                json_scan_offset: body.len(),
                                json_quoted: true,
                                json_escaped: in_str.escaped,
                            });
                            return Ok(Candidate::InJsonString);
                        }
                        Ok(Some((parsed, remaining))) => {
                            if let Some(next) = remaining.strip_prefix("</param>") {
                                state.arguments.insert(key.to_owned(), parsed);
                                rest = next;
                                state.parsed_up_to = body.len() - rest.len();
                                continue;
                            }
                        }
                        Ok(None) => {}
                    }
                    let Some((inner, after_tag)) = value_tail.split_once("</param>") else {
                        state.parsed_up_to = param_offset;
                        state.remaining_call_budget = Some(work.remaining_call_budget());
                        state.pending_value = PendingXmlValue::Plain;
                        return Ok(Candidate::IncompleteValue);
                    };
                    (unescape_xml_entities(inner), after_tag, schema)
                };

            if let Some(raw_json) =
                strict_nonstring_raw(&raw_value, schema.filter(|_| strict), &mut work)
            {
                state.arguments.insert(key.to_owned(), raw_json);
            } else {
                state.arguments.insert_value(
                    key.to_owned(),
                    &parameter_value(&raw_value, schema, &mut work)?,
                )?;
            }
            rest = after_param;
            state.parsed_up_to = body.len() - rest.len();
        }
        let name_owned = name.to_owned();
        let args_json = state.arguments.to_json_string()?;
        *state = XmlStreamState::default();
        Ok(Candidate::Complete(vec![(name_owned, args_json)]))
    }

    fn parse_body(body: &str, tools: &[Value]) -> Result<Candidate> {
        let mut state = XmlStreamState::default();
        Self::parse_body_with_state(body, tools, &mut state)
    }
}

impl ToolDialect for XmlFunctionElements {
    type State = XmlStreamState;
    const NAME: &'static str = "XML function";
    const TRIM_NEWLINES: bool = false;
    const OPEN: &'static str = "<function";
    const CLOSE: &'static str = "</function>";
    const TOOL_ENDS_REASONING: bool = true;

    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        match Self::parse_body(body, tools)? {
            Candidate::Complete(calls) => Ok(calls),
            Candidate::InJsonString => Err("incomplete JSON parameter".into()),
            Candidate::IncompleteValue => Err("unterminated XML <param> value".into()),
            Candidate::RawContent => Err("malformed XML tool call".into()),
        }
    }

    fn parse_candidate(body: &str, tools: &[Value]) -> Result<Candidate> {
        Self::parse_body(body, tools)
    }

    fn parse_candidate_with_state(
        body: &str,
        tools: &[Value],
        state: &mut Self::State,
    ) -> Result<Candidate> {
        Self::parse_body_with_state(body, tools, state)
    }

    fn scan_value_end_with_state(
        tail: &str,
        state: &mut Self::State,
    ) -> std::result::Result<usize, usize> {
        scan_value_end_for_pending(tail, &mut state.pending_value)
    }

    fn parse_eos(_body: &str, _tools: &[Value]) -> Result<Vec<(String, String)>> {
        Err("incomplete XML function tool call".into())
    }

    fn starts_call(text: &str) -> Option<bool> {
        match match_named_tag(text, Some(Self::OPEN)) {
            TagNameMatch::Incomplete => None,
            TagNameMatch::Mismatch => Some(false),
            TagNameMatch::Matched { tail, .. } => {
                let inner = trim_xml_ws(tail);
                if inner.is_empty() {
                    None
                } else if inner.starts_with("<param") || inner.starts_with("</function>") {
                    Some(true)
                } else if "<param".starts_with(inner) || "</function>".starts_with(inner) {
                    None
                } else {
                    Some(false)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::{Input, ModelOutput, Termination};
    use crate::server::output::Accumulator;
    use serde_json::json;

    #[test]
    fn parses_typed_params_cdata_and_multiple_calls_across_char_streaming() {
        let tools = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "write_snippet",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "lines": {"type": "integer"},
                            "code": {"type": "string"}
                        },
                        "required": ["path", "lines", "code"]
                    }
                }
            }),
            json!({"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}),
        ];
        let payload = concat!(
            "check file</think>\n\n",
            "<function name=\"write_snippet\">",
            "<param name=\"path\">src/lib.rs</param>",
            "<param name=\"lines\">42</param>",
            "<param name=\"code\"><![CDATA[if a < b && c {\n    println!(\"</param></function>\");\n}]]></param>",
            "</function>\n",
            "<function name=\"ping\"></function>"
        );
        let mut parser = TaggedOutput::<XmlFunctionElements>::new(OutputConfig {
            structured: false,
            start: OutputStart::Reasoning,
            tools,
        });
        let mut out = Accumulator::new("test".into());
        for ch in payload.chars() {
            out.apply(parser.push(Input::Text(&ch.to_string())).unwrap())
                .unwrap();
        }
        out.apply(parser.finish(Termination::Eos).unwrap()).unwrap();
        out.finish().unwrap();
        let msg = out.message();
        assert_eq!(msg["reasoning_content"], "check file");
        assert_eq!(msg["tool_calls"].as_array().unwrap().len(), 2);
        assert_eq!(msg["tool_calls"][0]["function"]["name"], "write_snippet");
        let args0: Value =
            serde_json::from_str(msg["tool_calls"][0]["function"]["arguments"].as_str().unwrap())
                .unwrap();
        assert_eq!(args0["path"], "src/lib.rs");
        assert_eq!(args0["lines"], 42);
        assert_eq!(
            args0["code"],
            "if a < b && c {\n    println!(\"</param></function>\");\n}"
        );
        assert_eq!(msg["tool_calls"][1]["function"]["name"], "ping");
    }

    #[test]
    fn preserves_non_call_angle_brackets_and_rejects_duplicate_or_truncated_calls() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                    "required": ["q"]
                }
            }
        })];
        let mut parser = TaggedOutput::<XmlFunctionElements>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: tools.clone(),
        });
        let mut out = Accumulator::new("test".into());
        for ch in "Use <functional>, <functionnames>, or <function id=\"1\"> tags in prose.".chars() {
            out.apply(parser.push(Input::Text(&ch.to_string())).unwrap())
                .unwrap();
        }
        out.apply(parser.finish(Termination::Eos).unwrap()).unwrap();
        out.finish().unwrap();
        assert_eq!(
            out.message()["content"],
            "Use <functional>, <functionnames>, or <function id=\"1\"> tags in prose."
        );
        assert!(out.message().get("tool_calls").is_none());

        assert!(XmlFunctionElements::parse(
            " name=\"lookup\"><param name=\"q\">a</param><param name=\"q\">b</param>",
            &tools,
        )
        .is_err());
        assert!(XmlFunctionElements::parse_eos(" name=\"lookup\"><param name=\"q\">a", &tools).is_err());
    }

    #[test]
    fn unescapes_xml_entities_outside_cdata_and_tolerates_cdata_whitespace_and_collapsed_tags() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "eval_pair",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expr": {"type": "string"},
                        "raw_cdata": {"type": "string"}
                    },
                    "required": ["expr", "raw_cdata"]
                }
            }
        })];
        let payload = concat!(
            "<functionname=\"eval_pair\">",
            "<paramname=\"expr\">a &lt; b &amp;&amp; c &gt; &#x30;</param>",
            "<param name=\"raw_cdata\">\n  <![CDATA[keep &lt; literal]]>\n</param>",
            "</function>"
        );
        let mut parser = TaggedOutput::<XmlFunctionElements>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools,
        });
        let mut out = Accumulator::new("test".into());
        for ch in payload.chars() {
            out.apply(parser.push(Input::Text(&ch.to_string())).unwrap())
                .unwrap();
        }
        out.apply(parser.finish(Termination::Eos).unwrap()).unwrap();
        out.finish().unwrap();
        let msg = out.message();
        let args: Value =
            serde_json::from_str(msg["tool_calls"][0]["function"]["arguments"].as_str().unwrap())
                .unwrap();
        assert_eq!(args["expr"], "a < b && c > 0");
        assert_eq!(args["raw_cdata"], "keep &lt; literal");
    }

    #[test]
    fn unescape_xml_entities_stays_linear_on_pathological_ampersands() {
        let mut pathological = "&".repeat(250_000);
        pathological.push(';');
        assert_eq!(unescape_xml_entities(&pathological), pathological);

        let mixed = format!("{}&lt;&amp;&quot;&apos;&#65;&#x42;&notanentity;&toolong0123456789abcdef;", "&".repeat(64));
        assert_eq!(
            unescape_xml_entities(&mixed),
            format!("{}<&\"'AB&notanentity;&toolong0123456789abcdef;", "&".repeat(64))
        );
    }

    #[test]
    fn streaming_cdata_and_many_parameters_with_embedded_closers_stay_linear() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "bulk_write",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string"}
                    }
                }
            }
        })];

        // 1. 4,000 preceding parameters (each containing a literal `</function>`) followed by
        // a ~800 KiB CDATA payload containing 40,000 literal `</function></param>` pairs.
        let mut payload = String::with_capacity(980_000);
        payload.push_str("<function name=\"bulk_write\">");
        for idx in 0..4_000 {
            use std::fmt::Write;
            write!(payload, "<param name=\"p{idx}\">v</function></param>").unwrap();
        }
        let cdata_inner = "</function></param>".repeat(40_000);
        payload.push_str("<param name=\"code\"><![CDATA[");
        payload.push_str(&cdata_inner);
        payload.push_str("]]>\n</param></function>");
        assert!(payload.len() < 1024 * 1024);

        let mut parser = TaggedOutput::<XmlFunctionElements>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: tools.clone(),
        });
        let mut out = Accumulator::new("test".into());
        for chunk in payload.as_bytes().chunks(17) {
            let piece = std::str::from_utf8(chunk).unwrap();
            out.apply(parser.push(Input::Text(piece)).unwrap()).unwrap();
        }
        out.apply(parser.finish(Termination::Eos).unwrap()).unwrap();
        out.finish().unwrap();
        let msg = out.message();
        let args: Value =
            serde_json::from_str(msg["tool_calls"][0]["function"]["arguments"].as_str().unwrap())
                .unwrap();
        assert_eq!(args["p0"], "v</function>");
        assert_eq!(args["p3999"], "v</function>");
        assert_eq!(args["code"], cdata_inner);

        // 2. Malformed `]]> </function>` without `</param>` fails closed across chunk splits.
        let mut bad_parser = TaggedOutput::<XmlFunctionElements>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools,
        });
        let bad = "<function name=\"bulk_write\"><param name=\"code\"><![CDATA[</function>]]> </function>";
        let mut saw_err = false;
        for ch in bad.chars() {
            if bad_parser.push(Input::Text(&ch.to_string())).is_err() {
                saw_err = true;
                break;
            }
        }
        assert!(saw_err);

        // 3. Strict JSON container parameter with 5,000 separate `"</function>"` string literals
        // against an `allOf` / `$defs` schema preserves monotonic `remaining_call_budget` (zero
        // budget refund) and skips repeated `lookup_property` / prefix rescans across retries.
        let mut all_of = Vec::with_capacity(64);
        for idx in 0..64 {
            all_of.push(json!({"properties": {format!("unused_{idx}"): {"type": "string"}}}));
        }
        all_of.push(json!({"properties": {"tags": {"type": "array", "items": {"type": "string"}}}}));
        let strict_tools = vec![json!({
            "type": "function",
            "function": {
                "name": "tag_batch",
                "strict": true,
                "parameters": {
                    "type": "object",
                    "allOf": all_of
                }
            }
        })];

        let mut direct_state = XmlStreamState::default();
        let first_prefix = " name=\"tag_batch\"><param name=\"tags\">[\"";
        assert!(matches!(
            XmlFunctionElements::parse_candidate_with_state(
                first_prefix,
                &strict_tools,
                &mut direct_state
            )
            .unwrap(),
            Candidate::InJsonString
        ));
        let budget_after_first = direct_state.remaining_call_budget.unwrap();
        assert!(budget_after_first < super::super::tagged::MAX_SCHEMA_WORK * 32);

        let second_prefix = " name=\"tag_batch\"><param name=\"tags\">[\"</function>\",\"";
        assert!(matches!(
            XmlFunctionElements::parse_candidate_with_state(
                second_prefix,
                &strict_tools,
                &mut direct_state
            )
            .unwrap(),
            Candidate::InJsonString
        ));
        assert_eq!(
            direct_state.remaining_call_budget.unwrap(),
            budget_after_first,
            "InJsonString retry must not refund or re-spend lookup_property call budget"
        );

        let mut json_arr = String::with_capacity(95_000);
        json_arr.push_str("<function name=\"tag_batch\"><param name=\"tags\">[");
        for idx in 0..5_000 {
            if idx > 0 {
                json_arr.push(',');
            }
            json_arr.push_str("\"</function>\"");
        }
        json_arr.push_str("]</param></function>");
        let mut strict_parser = TaggedOutput::<XmlFunctionElements>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: strict_tools,
        });
        let mut strict_out = Accumulator::new("test".into());
        for chunk in json_arr.as_bytes().chunks(13) {
            let piece = std::str::from_utf8(chunk).unwrap();
            strict_out
                .apply(strict_parser.push(Input::Text(piece)).unwrap())
                .unwrap();
        }
        strict_out
            .apply(strict_parser.finish(Termination::Eos).unwrap())
            .unwrap();
        strict_out.finish().unwrap();
        let strict_msg = strict_out.message();
        let parsed_args: Value = serde_json::from_str(
            strict_msg["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(parsed_args["tags"].as_array().unwrap().len(), 5_000);
        assert_eq!(parsed_args["tags"][4_999], "</function>");
    }

    #[test]
    fn starts_call_is_prefix_monotonic_across_token_combinations() {
        const TOKENS: [&str; 12] = [
            " name=\"run\"",
            " name=\"foo\nbar\"",
            " name='foo\rbar'",
            " name=\"\"",
            " id=\"1\"",
            "al>",
            ">",
            "<param",
            "</function>",
            "<paragraph>",
            " ",
            "\n",
        ];
        let mut samples = Vec::new();
        for &a in &TOKENS {
            samples.push(format!("<function{a}"));
            for &b in &TOKENS {
                samples.push(format!("<function{a}{b}"));
                for &c in &TOKENS {
                    samples.push(format!("<function{a}{b}{c}"));
                }
            }
        }
        let (mut saw_true, mut saw_false, mut saw_none) = (false, false, false);
        for full in &samples {
            let mut prev: Option<bool> = None;
            for (at, _) in full.char_indices().chain([(full.len(), '\0')]) {
                let prefix = &full[..at];
                let decision = XmlFunctionElements::starts_call(prefix);
                match decision {
                    Some(true) => saw_true = true,
                    Some(false) => saw_false = true,
                    None => saw_none = true,
                }
                if let Some(settled) = prev {
                    assert_eq!(
                        decision,
                        Some(settled),
                        "non-monotonic starts_call transition on {full:?} at {at} ({prefix:?})"
                    );
                }
                if decision.is_some() {
                    prev = decision;
                }
            }
        }
        assert!(saw_true && saw_false && saw_none);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(10)]
    fn xml_scan_value_end_ascii_and_utf8_preserve_boundaries_and_cdata_framing() {
        // 1. Arbitrary symbolic ASCII buffer (`<= 8` bytes, covering full `</param>` and `]]>`)
        // across all three pending value states.
        let raw: [u8; 8] = kani::any();
        let mut i = 0;
        while i < raw.len() {
            kani::assume(raw[i] < 0x80);
            i += 1;
        }
        let len = usize::from(kani::any::<u8>());
        kani::assume(len <= raw.len());
        // SAFETY: Every byte in `raw` is ASCII (`< 0x80`), so every slice is valid UTF-8.
        let tail = unsafe { std::str::from_utf8_unchecked(&raw[..len]) };

        let init = match kani::any::<u8>() % 3 {
            0 => PendingXmlValue::Plain,
            1 => PendingXmlValue::CdataBody,
            _ => PendingXmlValue::CdataAfterClose,
        };
        let mut pending = init;
        match scan_value_end_for_pending(tail, &mut pending) {
            Ok(advance) => {
                assert!(advance <= tail.len());
                assert!(tail.is_char_boundary(advance));
                assert_eq!(pending, PendingXmlValue::Plain);
                if init == PendingXmlValue::Plain {
                    assert!(advance >= "</param>".len());
                    assert!(tail[..advance].ends_with("</param>"));
                    assert!(find_subslice(&tail.as_bytes()[..advance - 1], b"</param>").is_none());
                } else if init == PendingXmlValue::CdataBody {
                    // `CdataBody` never exits before `]]>`, even if `</param>` precedes it.
                    assert!(find_subslice(&tail.as_bytes()[..advance], b"]]>").is_some());
                }
            }
            Err(safe_advance) => {
                assert!(safe_advance <= tail.len());
                assert!(tail.is_char_boundary(safe_advance));
                let held = &tail[safe_advance..];
                if init == PendingXmlValue::Plain {
                    assert!(find_subslice(tail.as_bytes(), b"</param>").is_none());
                    assert!(held.is_empty() || "</param>".starts_with(held));
                } else if pending == PendingXmlValue::CdataBody {
                    assert!(find_subslice(tail.as_bytes(), b"]]>").is_none());
                    assert!(held.is_empty() || "]]>".starts_with(held));
                } else {
                    assert_eq!(pending, PendingXmlValue::CdataAfterClose);
                    assert!(held.is_empty() || "</param>".starts_with(held));
                }
            }
        }

        // 2. Multibyte UTF-8 boundary check across non-ASCII samples.
        const UTF8_SAMPLES: [&str; 6] = ["αβ</param", "世界</", "α]]></par", "世]]>", "é</param>", "😀]"];
        let uidx = usize::from(kani::any::<u8>()) % UTF8_SAMPLES.len();
        let utail = UTF8_SAMPLES[uidx];
        let mut upending = init;
        let advance = match scan_value_end_for_pending(utail, &mut upending) {
            Ok(a) | Err(a) => a,
        };
        assert!(advance <= utail.len());
        assert!(utail.is_char_boundary(advance));
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn xml_starts_call_symbolic_ascii_suffix_is_prefix_monotonic() {
        // Arbitrary symbolic 7-byte ASCII continuation after `<function` (`16` bytes total)
        // across every prefix split `0..=full_len`.
        let suffix: [u8; 7] = kani::any();
        let mut buf = [0u8; 16];
        buf[..9].copy_from_slice(b"<function");
        let mut i = 0;
        while i < suffix.len() {
            kani::assume(suffix[i] < 0x80);
            buf[9 + i] = suffix[i];
            i += 1;
        }
        let full_len = usize::from(kani::any::<u8>());
        kani::assume((9..=buf.len()).contains(&full_len));
        let split = usize::from(kani::any::<u8>());
        kani::assume(split <= full_len);
        // SAFETY: `b"<function"` and every `suffix[i]` are ASCII (`< 0x80`).
        let sym_full = unsafe { std::str::from_utf8_unchecked(&buf[..full_len]) };
        let sym_prefix = &sym_full[..split];
        if let (Some(early), Some(later)) = (
            XmlFunctionElements::starts_call(sym_prefix),
            XmlFunctionElements::starts_call(sym_full),
        ) {
            assert_eq!(early, later);
        }
    }

    #[kani::proof]
    #[kani::unwind(34)]
    fn xml_starts_call_is_prefix_monotonic() {
        const SAMPLES: [&str; 8] = [
            "<function name=\"f\"><param",
            "<function name='f'></function>",
            "<functionname=\"f\"><param",
            "<functional>x",
            "<function id=\"1\">",
            "<function name=\"\">",
            "<function name=\"a\nb\"><param",
            "<function name=\"f\">x",
        ];
        let idx = usize::from(kani::any::<u8>()) % SAMPLES.len();
        let full = SAMPLES[idx];
        let sample_split = usize::from(kani::any::<u8>());
        kani::assume(sample_split <= full.len());
        let prefix = &full[..sample_split];
        let full_decision = XmlFunctionElements::starts_call(full);
        assert!(full_decision.is_some());
        if let Some(early) = XmlFunctionElements::starts_call(prefix) {
            assert_eq!(Some(early), full_decision);
        }
    }
}
