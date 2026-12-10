/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Generic delimited JSON tool-call dialect (`<open>{"name":...,"arguments":...}<close>`).

use crate::Result;
use serde::Deserialize;
use serde_json::Value;
use serde_json::value::RawValue;

pub struct TaggedJson;

#[derive(Deserialize)]
struct RawTaggedCall<'a> {
    #[serde(default, borrow)]
    name: Option<&'a RawValue>,
    #[serde(default, borrow)]
    arguments: Option<&'a RawValue>,
}

impl TaggedJson {
    fn escape_control_chars_in_strings(input: &str) -> String {
        let mut out = String::with_capacity(input.len());
        let mut in_string = false;
        let mut escaped = false;
        for ch in input.chars() {
            if !in_string {
                if ch == '"' {
                    in_string = true;
                }
                out.push(ch);
            } else if escaped {
                escaped = false;
                out.push(ch);
            } else if ch == '\\' {
                escaped = true;
                out.push(ch);
            } else if ch == '"' {
                in_string = false;
                out.push(ch);
            } else if (ch as u32) < 0x20 {
                match ch {
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    other => out.push_str(&format!("\\u{:04x}", other as u32)),
                }
            } else {
                out.push(ch);
            }
        }
        out
    }

    fn repair_json_value(trimmed: &str) -> Option<Value> {
        let sanitized = Self::escape_control_chars_in_strings(trimmed);
        if sanitized != trimmed
            && let Ok(value) = serde_json::from_str::<Value>(&sanitized)
        {
            return Some(value);
        }

        // Trim extra trailing closing braces (e.g. `}}}}` after a complete JSON object).
        let mut stream = serde_json::Deserializer::from_str(&sanitized).into_iter::<Value>();
        if let Some(Ok(value)) = stream.next() {
            let rest = sanitized[stream.byte_offset()..].trim();
            if !rest.is_empty() && rest.bytes().all(|b| b == b'}') {
                return Some(value);
            }
        }

        // Close 1-2 missing trailing closing braces when all strings and arrays are balanced.
        if sanitized.starts_with('{') {
            let mut in_string = false;
            let mut escaped = false;
            let mut brace_depth: i32 = 0;
            let mut bracket_depth: i32 = 0;
            for ch in sanitized.chars() {
                if in_string {
                    if escaped {
                        escaped = false;
                    } else if ch == '\\' {
                        escaped = true;
                    } else if ch == '"' {
                        in_string = false;
                    }
                } else {
                    match ch {
                        '"' => in_string = true,
                        '{' => brace_depth += 1,
                        '}' => brace_depth -= 1,
                        '[' => bracket_depth += 1,
                        ']' => bracket_depth -= 1,
                        _ => {}
                    }
                }
            }
            if !in_string && bracket_depth == 0 && (1..=2).contains(&brace_depth) {
                let mut candidate = String::with_capacity(sanitized.len() + brace_depth as usize);
                candidate.push_str(&sanitized);
                for _ in 0..brace_depth {
                    candidate.push('}');
                }
                if let Ok(value) = serde_json::from_str::<Value>(&candidate) {
                    return Some(value);
                }
            }
        }

        None
    }

    fn parse_exact_body(trimmed: &str, tools: &[Value], eos: bool) -> std::result::Result<Result<Vec<(String, String)>>, serde_json::Error> {
        let raw_call: RawTaggedCall<'_> = match serde_json::from_str(trimmed) {
            Ok(call) => call,
            Err(error) => {
                // Distinguish a valid non-object JSON value (e.g. `[]`) from malformed JSON.
                if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
                    if !value.is_object() {
                        return Ok(Err("tagged JSON tool call must be a JSON object".into()));
                    }
                }
                return Err(error);
            }
        };
        let Some(name_raw) = raw_call.name else {
            return Ok(Err("tagged JSON tool call requires a nonempty string name".into()));
        };
        let Ok(name_owned) = serde_json::from_str::<String>(name_raw.get()) else {
            return Ok(Err("tagged JSON tool call requires a nonempty string name".into()));
        };
        let name = name_owned.trim();
        if name.is_empty() {
            return Ok(Err("tagged JSON tool call requires a nonempty string name".into()));
        }
        let function = tools
            .iter()
            .filter_map(|tool| tool.get("function"))
            .find(|function| function.get("name").and_then(Value::as_str) == Some(name));
        let is_strict = function.is_some_and(|f| f["strict"].as_bool() == Some(true));
        if is_strict && eos {
            return Ok(Err("incomplete strict tagged JSON tool call".into()));
        }
        let arguments = match raw_call.arguments {
            None => "{}".to_owned(),
            Some(args_raw) => {
                let args_trimmed = args_raw.get().trim();
                if args_trimmed == "null" {
                    "{}".to_owned()
                } else if args_trimmed.starts_with('{') {
                    // Preserve exact raw JSON tokens so >64-bit integers and exact bounded
                    // decimals survive strict post-completion validation without f64 drift.
                    args_trimmed.to_owned()
                } else if args_trimmed.starts_with('"') {
                    let raw_str: String = match serde_json::from_str(args_trimmed) {
                        Ok(s) => s,
                        Err(error) => {
                            return Ok(Err(format!(
                                "tagged JSON tool call arguments string is invalid JSON: {error}"
                            )
                            .into()));
                        }
                    };
                    let inner = raw_str.trim();
                    match serde_json::from_str::<&RawValue>(inner) {
                        Ok(parsed_raw) => {
                            let parsed_trimmed = parsed_raw.get().trim();
                            if !parsed_trimmed.starts_with('{') {
                                return Ok(Err(
                                    "tagged JSON tool call arguments must be a JSON object".into(),
                                ));
                            }
                            parsed_trimmed.to_owned()
                        }
                        Err(error) => {
                            if !eos
                                && !is_strict
                                && let Some(repaired_args) = Self::repair_json_value(inner)
                            {
                                if !repaired_args.is_object() {
                                    return Ok(Err(
                                        "tagged JSON tool call arguments must be a JSON object"
                                            .into(),
                                    ));
                                }
                                repaired_args.to_string()
                            } else {
                                return Ok(Err(format!(
                                    "tagged JSON tool call arguments string is invalid JSON: {error}"
                                )
                                .into()));
                            }
                        }
                    }
                } else {
                    return Ok(Err(
                        "tagged JSON tool call arguments must be a JSON object".into(),
                    ));
                }
            }
        };
        Ok(Ok(vec![(name.to_owned(), arguments)]))
    }

    fn parse_body(body: &str, tools: &[Value], eos: bool) -> Result<Vec<(String, String)>> {
        let trimmed = body.trim();
        let strict_error = match Self::parse_exact_body(trimmed, tools, eos) {
            Ok(result) => return result,
            Err(error) => error,
        };
        if eos {
            return Err(format!("invalid tagged JSON tool call: {strict_error}").into());
        }
        let Some(value) = Self::repair_json_value(trimmed) else {
            return Err(format!("invalid tagged JSON tool call: {strict_error}").into());
        };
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
        let is_strict = function.is_some_and(|f| f["strict"].as_bool() == Some(true));
        if is_strict {
            return Err(format!("invalid tagged JSON tool call: {strict_error}").into());
        }
        let arguments = match object.get("arguments") {
            None | Some(Value::Null) => "{}".to_owned(),
            Some(Value::Object(_)) => object["arguments"].to_string(),
            Some(Value::String(raw)) => {
                let raw_trimmed = raw.trim();
                let parsed: Value = match serde_json::from_str(raw_trimmed) {
                    Ok(value) => value,
                    Err(error) => {
                        if let Some(repaired_args) = Self::repair_json_value(raw_trimmed) {
                            repaired_args
                        } else {
                            return Err(format!(
                                "tagged JSON tool call arguments string is invalid JSON: {error}"
                            )
                            .into());
                        }
                    }
                };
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
    const FALLBACK_MALFORMED: bool = true;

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
            "",
            "[]",
            r#"{"name":""}"#,
            r#"{"arguments":{}}"#,
            r#"{"name":"f","arguments":[1,2]}"#,
            r#"{"name":"f","arguments":"not json"}"#,
            r#"{"name":"f","arguments":"[]"}"#,
            r#"{"name":"f","arguments":{}} trailing"#,
        ] {
            assert!(TaggedJson::parse(body, &[]).is_err(), "{body}");
        }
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

    #[test]
    fn repairs_non_strict_brace_count_and_control_chars_but_keeps_strict_strict() {
        let non_strict = vec![json!({"function":{"name":"bash","parameters":{"type":"object"}}})];
        let strict = vec![json!({"function":{"name":"bash","strict":true,"parameters":{"type":"object"}}})];

        // Missing 1 closing brace (exact Turn 351 seed=4 failure)
        let missing_brace = r#"{"name":"bash","arguments":{"command":"npm run dev -- --port 5173","name":"smb-dev","ready":{"port":5173,"timeout":30}}"#;
        let parsed = TaggedJson::parse(missing_brace, &non_strict).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].0, "bash");
        assert_eq!(
            serde_json::from_str::<Value>(&parsed[0].1).unwrap(),
            json!({"command":"npm run dev -- --port 5173","name":"smb-dev","ready":{"port":5173,"timeout":30}})
        );
        assert!(TaggedJson::parse(missing_brace, &strict).is_err());
        assert!(TaggedJson::parse_eos(missing_brace, &non_strict).is_err());

        // Extra trailing closing brace (exact Turn 351 seed=89 failure)
        let extra_brace = r#"{"name":"bash","arguments":{"command":"npm run dev","name":"smb-dev","ready":{"port":5173,"timeout":30}}}}"#;
        let parsed = TaggedJson::parse(extra_brace, &non_strict).unwrap();
        assert_eq!(parsed[0].0, "bash");
        assert_eq!(
            serde_json::from_str::<Value>(&parsed[0].1).unwrap(),
            json!({"command":"npm run dev","name":"smb-dev","ready":{"port":5173,"timeout":30}})
        );
        assert!(TaggedJson::parse(extra_brace, &strict).is_err());

        // Raw newline and tab inside a JSON string
        let raw_ctrl = "{\"name\":\"bash\",\"arguments\":{\"command\":\"echo a\n\tb\"}}";
        let parsed = TaggedJson::parse(raw_ctrl, &non_strict).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&parsed[0].1).unwrap(),
            json!({"command":"echo a\n\tb"})
        );
        assert!(TaggedJson::parse(raw_ctrl, &strict).is_err());
    }

    #[test]
    fn recovers_repeated_opener_and_falls_back_non_fatally_on_garbled_calls() {
        let tools = vec![json!({"function":{"name":"bash","parameters":{"type":"object"}}})];

        // Repeated <ctrl3> self-correction (exact Turn 351 seed=98 failure)
        let mut parser = TaggedOutput::<TaggedJson>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: tools.clone(),
        })
        .with_tool_delimiters("<ctrl3>", "<ctrl4>");
        let seed98 = concat!(
            r#"<ctrl3>{"name":"bash","arguments":{"command":"npm run dev -- --port 5173","name":"smb-dev","ready":{"port":5173,"timeout":30}}}}"#,
            r#"\u αξΘ? Wait extra.<ctrl2><ctrl3>"#,
            r#"{"name":"bash","arguments":{"command":"npm run dev -- --port 5173","name":"smb-dev","ready":{"port":5173,"timeout":30}}}<ctrl4>"#,
        );
        let mut events = parser.push(Input::Text(seed98)).unwrap();
        events.extend(parser.finish(Termination::Eos).unwrap());
        let mut calls = Vec::new();
        let mut content = String::new();
        for event in events {
            match event {
                Event::Content(text) => content.push_str(&text),
                Event::ToolBegin { name, .. } => calls.push((name, String::new())),
                Event::ToolArguments { text, .. } => calls.last_mut().unwrap().1.push_str(&text),
                _ => {}
            }
        }
        assert!(content.is_empty(), "unexpected fallback content: {content}");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "bash");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].1).unwrap(),
            json!({"command":"npm run dev -- --port 5173","name":"smb-dev","ready":{"port":5173,"timeout":30}})
        );

        // Unrepairable garbled JSON (exact Turn 351 seed=97 failure) falls back to content instead of erroring
        let mut parser = TaggedOutput::<TaggedJson>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: tools.clone(),
        })
        .with_tool_delimiters("<ctrl3>", "<ctrl4>");
        let seed97 = concat!(
            r#"<ctrl3>{"name":"bash","arguments":{"command":"npm run dev -- --port 5173","name":"smb-vite","ready":{"port":5173,"timeout":20}}","timeout":0}}<ctrl4>"#,
            "after"
        );
        let mut events = parser.push(Input::Text(seed97)).unwrap();
        events.extend(parser.finish(Termination::Eos).unwrap());
        let mut content = String::new();
        let mut tool_count = 0;
        for event in events {
            match event {
                Event::Content(text) => content.push_str(&text),
                Event::ToolBegin { .. } => tool_count += 1,
                _ => {}
            }
        }
        assert_eq!(tool_count, 0);
        assert_eq!(content, seed97);

        // Strict tool mode must still reject garbled calls (both on push and at EOS) instead of falling back
        let strict_tools = vec![json!({"function":{"name":"bash","strict":true,"parameters":{"type":"object"}}})];
        let mut strict_parser = TaggedOutput::<TaggedJson>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: strict_tools.clone(),
        })
        .with_tool_delimiters("<ctrl3>", "<ctrl4>");
        let _ = strict_parser.push(Input::Text(seed97)).unwrap();
        assert!(strict_parser.finish(Termination::Eos).is_err());

        // Balanced-quote garbled call falls back immediately on push for non-strict, errors immediately for strict
        let garbled_balanced = r#"<ctrl3>{"name":"bash","arguments":{"bad":}}<ctrl4>after"#;
        let mut non_strict_parser = TaggedOutput::<TaggedJson>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools,
        })
        .with_tool_delimiters("<ctrl3>", "<ctrl4>");
        let mut events = non_strict_parser.push(Input::Text(garbled_balanced)).unwrap();
        events.extend(non_strict_parser.finish(Termination::Eos).unwrap());
        let combined: String = events
            .into_iter()
            .filter_map(|e| match e {
                Event::Content(text) => Some(text),
                _ => None,
            })
            .collect();
        assert_eq!(combined, garbled_balanced);

        let mut strict_balanced = TaggedOutput::<TaggedJson>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: strict_tools,
        })
        .with_tool_delimiters("<ctrl3>", "<ctrl4>");
        assert!(strict_balanced.push(Input::Text(garbled_balanced)).is_err());

        // structured: true (response_format JSON Schema) must never fall back malformed calls to content
        let mut structured_push = TaggedOutput::<TaggedJson>::new(OutputConfig {
            structured: true,
            start: OutputStart::Content,
            tools: vec![json!({"function":{"name":"bash","parameters":{"type":"object"}}})],
        })
        .with_tool_delimiters("<ctrl3>", "<ctrl4>");
        assert!(structured_push.push(Input::Text(garbled_balanced)).is_err());

        let mut structured_eos = TaggedOutput::<TaggedJson>::new(OutputConfig {
            structured: true,
            start: OutputStart::Content,
            tools: vec![json!({"function":{"name":"bash","parameters":{"type":"object"}}})],
        })
        .with_tool_delimiters("<ctrl3>", "<ctrl4>");
        let _ = structured_eos.push(Input::Text(seed97)).unwrap();
        assert!(structured_eos.finish(Termination::Eos).is_err());
    }

    #[test]
    fn fallback_preserves_content_spans_and_consumed_bytes_and_strict_preserves_raw_numbers() {
        let tools = vec![json!({"function":{"name":"bash","parameters":{"type":"object"}}})];
        let mut parser = TaggedOutput::<TaggedJson>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools,
        })
        .with_tool_delimiters("<ctrl3>", "<ctrl4>");

        let prefix = "hi ";
        let partial = r#"<ctrl3>{"name":"bash","arguments":{"bad":"#;
        let close = r#"}}<ctrl4>ok"#;
        let e1 = parser.push(Input::Text(&format!("{prefix}{partial}"))).unwrap();
        assert_eq!(e1, vec![Event::Content("hi ".into())]);
        assert_eq!(parser.content_spans(), vec![Some(0..3)]);
        // Must hold consumed_bytes at the `<ctrl3>` envelope start while fallback is eligible.
        assert_eq!(parser.consumed_bytes(), 3);

        let e2 = parser.push(Input::Text(close)).unwrap();
        let fallback_len = partial.len() + "}}<ctrl4>".len();
        assert_eq!(
            e2,
            vec![
                Event::Content(format!("{partial}}}}}<ctrl4>")),
                Event::Content("ok".into()),
            ]
        );
        assert_eq!(
            parser.content_spans(),
            vec![Some(3..3 + fallback_len), Some(3 + fallback_len..3 + fallback_len + 2)]
        );
        assert_eq!(parser.consumed_bytes(), 3 + fallback_len + 2);

        // Exact raw JSON preservation for 30-digit integers and exact bounded decimals
        let strict_tools = vec![json!({"function":{"name":"calc","strict":true,"parameters":{"type":"object"}}})];
        let raw_num_call = r#"{"name":"calc","arguments":{"big":123456789012345678901234567890,"small":0.00001,"fixed":0.20}}"#;
        let parsed = TaggedJson::parse(raw_num_call, &strict_tools).unwrap();
        assert_eq!(
            parsed,
            vec![(
                "calc".into(),
                r#"{"big":123456789012345678901234567890,"small":0.00001,"fixed":0.20}"#.into()
            )]
        );
    }
}
