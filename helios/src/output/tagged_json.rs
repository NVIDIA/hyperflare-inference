/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Generic delimited JSON tool-call dialect (`<open>{"name":...,"arguments":...}<close>`).

use crate::Result;
use serde_json::Value;

pub struct TaggedJson;

/// Strip trailing commas before `}` or `]` outside JSON string literals.
/// Returns `None` when no strippable trailing comma is present (avoiding
/// allocation and preserving the original `serde_json` error location on
/// non-comma parse failures). Lone or repeated commas such as `{,}`, `[,]`,
/// and `[1,,]` are never stripped. Safe on UTF-8 because ASCII `,`, `"`, `\`,
/// `}`, `]`, `{`, `[`, `:`, and whitespace bytes never appear inside
/// multi-byte UTF-8 sequences.
fn strip_trailing_commas(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut out: Option<Vec<u8>> = None;
    let mut in_string = false;
    let mut escaped = false;
    let mut prev_non_ws: Option<u8> = None;
    for (i, &b) in bytes.iter().enumerate() {
        let was_in_string = in_string;
        super::tagged::step_json_string_byte(b, &mut in_string, &mut escaped);
        if was_in_string || in_string {
            if was_in_string && !in_string {
                // Closing `"` terminates a JSON string value.
                prev_non_ws = Some(b'"');
            }
            if let Some(buf) = &mut out {
                buf.push(b);
            }
            continue;
        }
        if b == b',' && !matches!(prev_non_ws, None | Some(b'{' | b'[' | b',' | b':')) {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && matches!(bytes[j], b'}' | b']') {
                if out.is_none() {
                    let mut buf = Vec::with_capacity(bytes.len() - 1);
                    buf.extend_from_slice(&bytes[..i]);
                    out = Some(buf);
                }
                continue;
            }
        }
        if !b.is_ascii_whitespace() {
            prev_non_ws = Some(b);
        }
        if let Some(buf) = &mut out {
            buf.push(b);
        }
    }
    out.map(|buf| String::from_utf8(buf).expect("removing ASCII commas preserves valid UTF-8"))
}

fn parse_json_lenient(input: &str) -> std::result::Result<Value, serde_json::Error> {
    match serde_json::from_str(input) {
        Ok(value) => Ok(value),
        Err(error) => match strip_trailing_commas(input) {
            Some(repaired) => serde_json::from_str(&repaired),
            None => Err(error),
        },
    }
}

impl TaggedJson {
    fn parse_body(body: &str, tools: &[Value], eos: bool) -> Result<Vec<(String, String)>> {
        let trimmed = body.trim();
        if trimmed.is_empty() && !eos {
            return Ok(vec![]);
        }
        let value: Value = parse_json_lenient(trimmed)
            .map_err(|error| format!("invalid tagged JSON tool call: {error}"))?;
        let object = value
            .as_object()
            .ok_or("tagged JSON tool call must be a JSON object")?;
        let name = object
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .ok_or("tagged JSON tool call requires a nonempty string name")?;
        let function = tools
            .iter()
            .filter_map(|tool| tool.get("function"))
            .find(|function| function.get("name").and_then(Value::as_str) == Some(name));
        if eos && function.is_some_and(|f| f["strict"].as_bool() == Some(true)) {
            return Err("incomplete strict tagged JSON tool call".into());
        }
        let arguments = match object.get("arguments") {
            None | Some(Value::Null) => "{}".to_owned(),
            Some(Value::Object(_)) => object["arguments"].to_string(),
            Some(Value::String(raw)) => {
                let parsed: Value = parse_json_lenient(raw.trim())
                    .map_err(|error| format!("tagged JSON tool call arguments string is invalid JSON: {error}"))?;
                if !parsed.is_object() {
                    return Err("tagged JSON tool call arguments must be a JSON object".into());
                }
                parsed.to_string()
            }
            Some(_) => return Err("tagged JSON tool call arguments must be a JSON object".into()),
        };
        Ok(vec![(name.to_owned(), arguments)])
    }
}

impl super::tagged::ToolDialect for TaggedJson {
    const NAME: &'static str = "tagged JSON";
    const TRIM_NEWLINES: bool = false;
    const OPEN: &'static str = "";
    const CLOSE: &'static str = "";
    const JSON_BODY: bool = true;

    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        Self::parse_body(body, tools, false)
    }

    fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        Self::parse_body(body, tools, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::tagged::{OutputConfig, OutputStart, TaggedOutput, ToolDialect};
    use crate::output::{Event, Input, ModelOutput, Termination};
    use serde_json::json;

    #[test]
    fn parses_object_string_and_omitted_arguments() {
        assert_eq!(
            TaggedJson::parse(r#"{"name":"search","arguments":{"q":"café","n":2}}"#, &[]).unwrap(),
            vec![("search".into(), r#"{"q":"café","n":2}"#.into())]
        );
        assert_eq!(
            TaggedJson::parse(r#"{"name":"ping","arguments":"{\"ok\":true}"}"#, &[]).unwrap(),
            vec![("ping".into(), r#"{"ok":true}"#.into())]
        );
        assert_eq!(
            TaggedJson::parse(r#"{"name":"ping"}"#, &[]).unwrap(),
            vec![("ping".into(), "{}".into())]
        );
        assert_eq!(
            TaggedJson::parse(r#"{"name":"ping","arguments":null}"#, &[]).unwrap(),
            vec![("ping".into(), "{}".into())]
        );
    }

    #[test]
    fn rejects_malformed_or_non_object_payloads() {
        for body in [
            "[]",
            "{,}",
            r#"{"name":""}"#,
            r#"{"arguments":{}}"#,
            r#"{"name":"f","arguments":[1,2]}"#,
            r#"{"name":"f","arguments":"not json"}"#,
            r#"{"name":"f","arguments":"[]"}"#,
            r#"{"name":"f","arguments":{}} trailing"#,
            r#"{"name":"edit","arguments":{,}}"#,
            r#"{"name":"edit","arguments":{"items":[,]}}"#,
            r#"{"name":"edit","arguments":{"items":[ , ]}}"#,
            r#"{"name":"edit","arguments":{"items":[1,,]}}"#,
            r#"{"name":"edit","arguments":{"items":[1, , ]}}"#,
            r#"{"name":"edit","arguments":{"a":1,,}}"#,
            r#"{"name":"edit","arguments":{"a":,}}"#,
            r#"{"name":"edit","arguments":"{,}"}"#,
            r#"{"name":"edit","arguments":"{\"items\":[1,,]}"}"#,
        ] {
            assert!(TaggedJson::parse(body, &[]).is_err(), "{body}");
        }
        assert!(TaggedJson::parse_eos("", &[]).is_err());
        assert!(strip_trailing_commas("{,}").is_none());
        assert!(strip_trailing_commas("[,]").is_none());
        assert!(strip_trailing_commas("[1,,]").is_none());
    }

    #[test]
    fn ignores_empty_tagged_body_in_stream() {
        assert_eq!(TaggedJson::parse("", &[]).unwrap(), vec![]);
        assert_eq!(TaggedJson::parse("   \n\t ", &[]).unwrap(), vec![]);
        let tools = vec![json!({"function":{"name":"echo","parameters":{"type":"object"}}})];
        for stream in ["before<ctrl3><ctrl4>after", "before<ctrl3> \n\t <ctrl4>after"] {
            let mut parser = TaggedOutput::<TaggedJson>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            })
            .with_tool_delimiters("<ctrl3>", "<ctrl4>");
            let mut events = Vec::new();
            for ch in stream.chars() {
                events.extend(parser.push(Input::Text(&ch.to_string())).unwrap());
            }
            events.extend(parser.finish(Termination::Eos).unwrap());
            let content: String = events
                .iter()
                .filter_map(|e| match e {
                    Event::Content(t) => Some(t.as_str()),
                    _ => None,
                })
                .collect();
            let tool_events = events
                .iter()
                .filter(|e| {
                    matches!(
                        e,
                        Event::ToolBegin { .. }
                            | Event::ToolArguments { .. }
                            | Event::ToolEnd { .. }
                    )
                })
                .count();
            assert_eq!(content, "beforeafter", "{stream}");
            assert_eq!(tool_events, 0, "{stream}");
        }
    }

    #[test]
    fn rejects_empty_tagged_envelope_in_structured_output() {
        let tools = vec![json!({"function":{"name":"echo","parameters":{"type":"object"}}})];
        for (start, stream) in [
            (OutputStart::Content, "<ctrl3><ctrl4>"),
            (OutputStart::Content, "<ctrl3> \n <ctrl4>"),
            (OutputStart::ToolBody, "<ctrl4>"),
        ] {
            let mut parser = TaggedOutput::<TaggedJson>::new(OutputConfig {
                structured: true,
                start,
                tools: tools.clone(),
            })
            .with_tool_delimiters("<ctrl3>", "<ctrl4>");
            let mut failed = false;
            for ch in stream.chars() {
                if parser.push(Input::Text(&ch.to_string())).is_err() {
                    failed = true;
                    break;
                }
            }
            assert!(
                failed,
                "structured: true must reject empty envelope ({start:?}, {stream:?})"
            );
        }
        // A non-empty tool call under structured: true still succeeds.
        let mut parser = TaggedOutput::<TaggedJson>::new(OutputConfig {
            structured: true,
            start: OutputStart::Content,
            tools,
        })
        .with_tool_delimiters("<ctrl3>", "<ctrl4>");
        let mut events = Vec::new();
        for ch in r#"<ctrl3>{"name":"echo","arguments":{"a":1,}}<ctrl4>"#.chars() {
            events.extend(parser.push(Input::Text(&ch.to_string())).unwrap());
        }
        events.extend(parser.finish(Termination::Eos).unwrap());
        assert!(
            events
                .iter()
                .any(|e| matches!(e, Event::ToolBegin { name, .. } if name == "echo"))
        );
    }

    #[test]
    fn repairs_trailing_commas_outside_strings() {
        assert_eq!(
            TaggedJson::parse(
                r#"{"name":"edit","arguments":{"a":1,"empty":"","esc":"\\","items":[1,2,],"keep":"x,},]",},}"#,
                &[]
            )
            .unwrap(),
            vec![(
                "edit".into(),
                r#"{"a":1,"empty":"","esc":"\\","items":[1,2],"keep":"x,},]"}"#.into()
            )]
        );
        assert_eq!(
            TaggedJson::parse(r#"{"name":"edit","arguments":"{\"a\":1,}"}"#, &[]).unwrap(),
            vec![("edit".into(), r#"{"a":1}"#.into())]
        );
        let non_strict = vec![json!({"function":{"name":"edit"}})];
        let strict = vec![json!({"function":{"name":"edit","strict":true}})];
        assert_eq!(
            TaggedJson::parse_eos(r#"{"name":"edit","arguments":{"a":1,},}"#, &non_strict).unwrap(),
            vec![("edit".into(), r#"{"a":1}"#.into())]
        );
        assert!(TaggedJson::parse_eos(r#"{"name":"edit","arguments":{"a":1,},}"#, &strict).is_err());
    }

    #[test]
    fn streams_custom_delimiters_and_allows_closing_tag_inside_json_string() {
        let tools = vec![json!({"function":{"name":"echo","parameters":{"type":"object"}}})];
        let mut parser = TaggedOutput::<TaggedJson>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools,
        })
        .with_tool_delimiters("<ctrl3>", "<ctrl4>");
        let stream = r#"before<ctrl3>{"name":"echo","arguments":{"text":"use <ctrl4> literally"}}<ctrl4>after"#;
        let mut events = Vec::new();
        for ch in stream.chars() {
            events.extend(parser.push(Input::Text(&ch.to_string())).unwrap());
        }
        events.extend(parser.finish(Termination::Eos).unwrap());
        let mut content = String::new();
        let mut calls = Vec::new();
        for event in events {
            match event {
                Event::Content(text) => content.push_str(&text),
                Event::ToolBegin { name, .. } => calls.push((name, String::new())),
                Event::ToolArguments { text, .. } => calls.last_mut().unwrap().1.push_str(&text),
                _ => {}
            }
        }
        assert_eq!(content, "beforeafter");
        assert_eq!(
            calls,
            vec![("echo".into(), r#"{"text":"use <ctrl4> literally"}"#.into())]
        );
    }

    #[test]
    fn eos_accepts_complete_non_strict_and_rejects_strict_calls() {
        let non_strict = vec![json!({"function":{"name":"ping"}})];
        let strict = vec![json!({"function":{"name":"ping","strict":true}})];
        assert_eq!(
            TaggedJson::parse_eos(r#"{"name":"ping","arguments":{}}"#, &non_strict).unwrap(),
            vec![("ping".into(), "{}".into())]
        );
        assert!(TaggedJson::parse_eos(r#"{"name":"ping","arguments":{}}"#, &strict).is_err());
    }

    #[test]
    fn incremental_json_scan_handles_escapes_and_many_embedded_closers() {
        let tools = vec![json!({"function":{"name":"batch","parameters":{"type":"object"}}})];
        let mut parser = TaggedOutput::<TaggedJson>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools,
        })
        .with_tool_delimiters("<ctrl3>", "<ctrl4>");
        let mut items = vec![r#"quote \"<ctrl4>\" and slash \\<ctrl4>"#.to_owned()];
        items.extend(std::iter::repeat_n("<ctrl4>".to_owned(), 2_000));
        let args = json!({ "items": items });
        let stream = format!(r#"<ctrl3>{{"name":"batch","arguments":{args}}}<ctrl4>"#);
        let mut events = Vec::new();
        for chunk in stream.as_bytes().chunks(13) {
            events.extend(
                parser
                    .push(Input::Text(std::str::from_utf8(chunk).unwrap()))
                    .unwrap(),
            );
        }
        events.extend(parser.finish(Termination::Eos).unwrap());
        let mut parsed_args = String::new();
        let mut name = String::new();
        for event in events {
            match event {
                Event::ToolBegin { name: n, .. } => name = n,
                Event::ToolArguments { text, .. } => parsed_args.push_str(&text),
                _ => {}
            }
        }
        assert_eq!(name, "batch");
        assert_eq!(serde_json::from_str::<Value>(&parsed_args).unwrap(), args);
    }
}
