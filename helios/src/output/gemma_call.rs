/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Brace-delimited calls with bare keys and `<|"|>`-quoted strings.

use crate::{Result, output::tagged::Candidate};
use serde_json::{Map, Value};
use std::collections::HashSet;

const QUOTE: &str = "<|\"|>";

use super::{
    find_byte, is_canonical_json_int, push_json_quoted, push_json_value_compact, trim_fast,
    trim_start_fast,
};

#[inline]
fn find_quote(haystack: &str) -> Option<usize> {
    let bytes = haystack.as_bytes();
    let needle = QUOTE.as_bytes();
    let mut pos = 0usize;
    while pos + needle.len() <= bytes.len() {
        let rel = find_byte(&bytes[pos..bytes.len() - needle.len() + 1], b'<')?;
        let at = pos + rel;
        if bytes[at..at + needle.len()] == *needle {
            return Some(at);
        }
        pos = at + 1;
    }
    None
}

#[inline]
fn find_scalar_delim(haystack: &str) -> Option<usize> {
    let bytes = haystack.as_bytes();
    let m_comma = u64::from_le_bytes([b','; 8]);
    let m_rbrace = u64::from_le_bytes([b'}'; 8]);
    let m_rbrack = u64::from_le_bytes([b']'; 8]);
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let word = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        let x1 = word ^ m_comma;
        let x2 = word ^ m_rbrace;
        let x3 = word ^ m_rbrack;
        let h1 = x1.wrapping_sub(0x0101_0101_0101_0101) & !x1;
        let h2 = x2.wrapping_sub(0x0101_0101_0101_0101) & !x2;
        let h3 = x3.wrapping_sub(0x0101_0101_0101_0101) & !x3;
        let hits = (h1 | h2 | h3) & 0x8080_8080_8080_8080;
        if hits != 0 {
            return Some(i + (hits.trailing_zeros() >> 3) as usize);
        }
        i += 8;
    }
    while i < bytes.len() {
        if matches!(bytes[i], b',' | b'}' | b']') {
            return Some(i);
        }
        i += 1;
    }
    None
}

enum ParseError {
    UnterminatedQuote,
    Other(crate::Error),
}

impl From<&str> for ParseError {
    fn from(message: &str) -> Self {
        Self::Other(message.into())
    }
}

fn quoted<'a>(text: &mut &'a str) -> Option<std::result::Result<&'a str, ParseError>> {
    let current: &'a str = text;
    let body = current.strip_prefix(QUOTE)?;
    Some(match find_quote(body) {
        Some(at) => {
            *text = &body[at + QUOTE.len()..];
            Ok(&body[..at])
        }
        None => Err(ParseError::UnterminatedQuote),
    })
}

fn parse_dom_value(
    text: &mut &str,
    schema: Option<&Value>,
    depth: usize,
) -> std::result::Result<Value, ParseError> {
    if depth > 128 {
        return Err("tool call arguments exceed the nesting bound".into());
    }
    *text = trim_start_fast(text);
    if let Some(string) = quoted(text) {
        return Ok(Value::String(string?.into()));
    }
    let current = *text;
    let close = if let Some(rest) = current.strip_prefix('{') {
        *text = rest;
        '}'
    } else if let Some(rest) = current.strip_prefix('[') {
        *text = rest;
        ']'
    } else {
        let end = find_scalar_delim(current).unwrap_or(current.len());
        let raw = trim_fast(&current[..end]);
        *text = &current[end..];
        if raw.is_empty() {
            return Err("tool call argument is empty".into());
        }
        let string =
            schema.is_some_and(|s| s.get("type").and_then(Value::as_str) == Some("string"));
        if string {
            return Ok(Value::String(raw.into()));
        }
        let first = raw.as_bytes()[0];
        if !matches!(first, b'"' | b'-' | b'0'..=b'9' | b't' | b'f' | b'n') {
            return Ok(Value::String(raw.into()));
        }
        return Ok(match serde_json::from_str::<Value>(raw) {
            Ok(value) if !value.is_object() && !value.is_array() => value,
            _ => Value::String(raw.into()),
        });
    };
    let mut fields = Map::new();
    let mut items = Vec::new();
    loop {
        *text = trim_start_fast(text);
        if let Some(rest) = text.strip_prefix(close) {
            *text = rest;
            break;
        }
        if !(fields.is_empty() && items.is_empty()) {
            *text = trim_start_fast(
                text.strip_prefix(',')
                    .ok_or("tool call arguments require comma separators")?,
            );
        }
        if close == ']' {
            items.push(parse_dom_value(
                text,
                schema.and_then(|s| s.get("items")),
                depth + 1,
            )?);
            continue;
        }
        let key = match quoted(text) {
            Some(key) => key?.to_owned(),
            None => {
                let current = *text;
                let colon = find_byte(current.as_bytes(), b':')
                    .ok_or("tool call argument requires a key")?;
                let key = &current[..colon];
                if key
                    .bytes()
                    .any(|b| matches!(b, b',' | b'{' | b'}' | b'[' | b']'))
                {
                    return Err("tool call argument requires a key".into());
                }
                *text = &current[colon..];
                trim_fast(key).to_owned()
            }
        };
        *text = trim_start_fast(text)
            .strip_prefix(':')
            .ok_or("tool call argument requires a key separator")?;
        if key.is_empty() {
            return Err("tool call argument key is empty".into());
        }
        let property = schema.and_then(|s| {
            s.get("properties")
                .and_then(|p| p.get(&key))
                .or_else(|| s.get("additionalProperties"))
        });
        let parsed = parse_dom_value(text, property, depth + 1)?;
        fields.insert(key, parsed);
    }
    Ok(if close == ']' {
        Value::Array(items)
    } else {
        Value::Object(fields)
    })
}

/// Streams a Gemma-call value directly into compact JSON without allocating intermediate
/// `serde_json::Value` DOM nodes. Falls back to `parse_dom_value` only when an object repeats
/// a key so `preserve_order` last-wins-in-first-slot replacement remains byte-identical.
fn emit_value<'a>(
    text: &mut &'a str,
    schema: Option<&Value>,
    depth: usize,
    out: &mut String,
    scratch: &mut Vec<u8>,
) -> std::result::Result<(), ParseError> {
    if depth > 128 {
        return Err("tool call arguments exceed the nesting bound".into());
    }
    *text = trim_start_fast(text);
    if let Some(string) = quoted(text) {
        push_json_quoted(out, string?);
        return Ok(());
    }
    let current = *text;
    if let Some(rest) = current.strip_prefix('{') {
        let obj_text_start = current;
        let obj_out_start = out.len();
        *text = rest;
        out.push('{');
        const INLINE_KEYS: usize = 16;
        let mut inline_keys = [""; INLINE_KEYS];
        let mut key_count = 0usize;
        let mut extra_keys: Option<HashSet<&'a str>> = None;
        let properties = schema
            .and_then(|s| s.get("properties"))
            .and_then(Value::as_object);
        let additional = schema.and_then(|s| s.get("additionalProperties"));
        loop {
            *text = trim_start_fast(text);
            if let Some(rest) = text.strip_prefix('}') {
                *text = rest;
                out.push('}');
                return Ok(());
            }
            if key_count > 0 {
                *text = trim_start_fast(
                    text.strip_prefix(',')
                        .ok_or("tool call arguments require comma separators")?,
                );
            }
            let key: &'a str = match quoted(text) {
                Some(key) => key?,
                None => {
                    let cur = *text;
                    let colon = find_byte(cur.as_bytes(), b':')
                        .ok_or("tool call argument requires a key")?;
                    let raw_key = &cur[..colon];
                    if raw_key
                        .bytes()
                        .any(|b| matches!(b, b',' | b'{' | b'}' | b'[' | b']'))
                    {
                        return Err("tool call argument requires a key".into());
                    }
                    *text = &cur[colon..];
                    trim_fast(raw_key)
                }
            };
            *text = trim_start_fast(text)
                .strip_prefix(':')
                .ok_or("tool call argument requires a key separator")?;
            if key.is_empty() {
                return Err("tool call argument key is empty".into());
            }
            let is_dup = if key_count < INLINE_KEYS {
                inline_keys[..key_count].contains(&key)
            } else {
                let set = extra_keys.get_or_insert_with(|| {
                    let mut set = HashSet::with_capacity(INLINE_KEYS * 2);
                    for &k in &inline_keys {
                        set.insert(k);
                    }
                    set
                });
                !set.insert(key)
            };
            if is_dup {
                // Rewind this object and use the `Map`-backed path to preserve exact
                // insertion-order last-wins replacement.
                out.truncate(obj_out_start);
                *text = obj_text_start;
                let dom = parse_dom_value(text, schema, depth)?;
                let _ = push_json_value_compact(out, scratch, &dom);
                return Ok(());
            }
            if key_count < INLINE_KEYS {
                inline_keys[key_count] = key;
            }
            if key_count > 0 {
                out.push(',');
            }
            key_count += 1;
            push_json_quoted(out, key);
            out.push(':');
            let property = properties.and_then(|p| p.get(key)).or(additional);
            emit_value(text, property, depth + 1, out, scratch)?;
        }
    }
    if let Some(rest) = current.strip_prefix('[') {
        *text = rest;
        out.push('[');
        let item_schema = schema.and_then(|s| s.get("items"));
        let mut count = 0usize;
        loop {
            *text = trim_start_fast(text);
            if let Some(rest) = text.strip_prefix(']') {
                *text = rest;
                out.push(']');
                return Ok(());
            }
            if count > 0 {
                *text = trim_start_fast(
                    text.strip_prefix(',')
                        .ok_or("tool call arguments require comma separators")?,
                );
                out.push(',');
            }
            count += 1;
            emit_value(text, item_schema, depth + 1, out, scratch)?;
        }
    }
    let end = find_scalar_delim(current).unwrap_or(current.len());
    let raw = trim_fast(&current[..end]);
    *text = &current[end..];
    if raw.is_empty() {
        return Err("tool call argument is empty".into());
    }
    let is_string = schema.is_some_and(|s| s.get("type").and_then(Value::as_str) == Some("string"));
    if is_string {
        push_json_quoted(out, raw);
        return Ok(());
    }
    if raw == "true" || raw == "false" || raw == "null" || is_canonical_json_int(raw) {
        out.push_str(raw);
        return Ok(());
    }
    let first = raw.as_bytes()[0];
    if !matches!(first, b'"' | b'-' | b'0'..=b'9' | b't' | b'f' | b'n') {
        push_json_quoted(out, raw);
        return Ok(());
    }
    match serde_json::from_str::<Value>(raw) {
        Ok(value) if !value.is_object() && !value.is_array() => {
            let _ = push_json_value_compact(out, scratch, &value);
        }
        _ => push_json_quoted(out, raw),
    }
    Ok(())
}

pub struct GemmaCall;
impl GemmaCall {
    fn parse_body(body: &str, tools: &[Value], eos: bool) -> Result<Candidate> {
        let body = trim_start_fast(body);
        let call = body
            .strip_prefix("call:")
            .or_else(|| body.strip_prefix(':'))
            .ok_or("tool call requires a call: prefix")?;
        let brace = find_byte(call.as_bytes(), b'{')
            .ok_or("tool call requires brace-delimited arguments")?;
        let mut rest = &call[brace..];
        let name = trim_fast(&call[..brace]);
        if name.is_empty() {
            return Err("tool function name is empty".into());
        }
        let function = tools
            .iter()
            .filter_map(|tool| tool.get("function"))
            .find(|function| function.get("name").and_then(Value::as_str) == Some(name));
        if eos && function.is_some_and(|f| f.get("strict").and_then(Value::as_bool) == Some(true)) {
            return Err("incomplete strict Gemma call tool call".into());
        }
        let schema = function.and_then(|function| function.get("parameters"));
        let mut arguments = String::with_capacity(rest.len().saturating_add(16));
        let mut scratch = Vec::new();
        match emit_value(&mut rest, schema, 0, &mut arguments, &mut scratch) {
            Ok(()) => {}
            Err(ParseError::UnterminatedQuote) => return Ok(Candidate::IncompleteValue),
            Err(ParseError::Other(error)) => return Err(error),
        }
        if !trim_start_fast(rest).is_empty() {
            return Err("unexpected content after tool call arguments".into());
        }
        Ok(Candidate::Complete(vec![(name.to_owned(), arguments)]))
    }
}
impl super::tagged::ToolDialect for GemmaCall {
    const NAME: &'static str = "Gemma call";
    const TRIM_NEWLINES: bool = false;
    const OPEN: &'static str = "<|tool_call>";
    const CLOSE: &'static str = "<tool_call|>";

    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        match Self::parse_body(body, tools, false)? {
            Candidate::Complete(calls) => Ok(calls),
            Candidate::IncompleteValue => Err("unterminated tool call string".into()),
            Candidate::InJsonString => Err("incomplete JSON argument".into()),
        }
    }
    fn parse_candidate(body: &str, tools: &[Value]) -> Result<Candidate> {
        Self::parse_body(body, tools, false)
    }
    fn scan_value_end(tail: &str) -> std::result::Result<usize, usize> {
        match find_quote(tail) {
            Some(at) => Ok(at + QUOTE.len()),
            None => Err(tail.len() - super::tagged::partial_marker(tail, &[QUOTE])),
        }
    }
    fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        match Self::parse_body(body, tools, true)? {
            Candidate::Complete(calls) => Ok(calls),
            Candidate::IncompleteValue => Err("unterminated tool call string".into()),
            Candidate::InJsonString => Err("incomplete JSON argument".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::tagged::ToolDialect;
    use serde_json::json;

    fn parse(body: &str, tools: &[Value]) -> Result<(String, Value)> {
        let (name, arguments) = GemmaCall::parse(body, tools)?.remove(0);
        Ok((name, serde_json::from_str(&arguments).unwrap()))
    }

    #[test]
    fn nested_values_follow_the_template_argument_syntax() {
        let body = "call:plan{a:<|\"|>x, {y}: [z]<|\"|>,b:3,c:2.50,d:true,e:null,\
                    f:[1,<|\"|>two<|\"|>,{g:[]}],h:{<|\"|>quoted key<|\"|>:-1e3},i:{}}";
        assert_eq!(
            parse(body, &[]).unwrap(),
            (
                "plan".into(),
                json!({"a":"x, {y}: [z]","b":3,"c":2.5,"d":true,"e":null,
                       "f":[1,"two",{"g":[]}],"h":{"quoted key":-1e3},"i":{}})
            )
        );
    }

    #[test]
    fn declared_string_schemas_keep_bare_literals_as_text() {
        let tools = [
            json!({"function":{"name":"lookup","parameters":{"properties":{
            "zip":{"type":"string"},"n":{"type":"integer"},
            "tags":{"type":"array","items":{"type":"string"}}}}}}),
        ];
        let body = "call:lookup{zip:02139,n:7,tags:[1,true],word:bare text}";
        assert_eq!(
            parse(body, &tools).unwrap().1,
            json!({"zip":"02139","n":7,"tags":["1","true"],"word":"bare text"})
        );
        let (name, args) = parse("call:missing{zip:02139,n:7}", &tools).unwrap();
        assert_eq!(
            (name.as_str(), args),
            ("missing", json!({"zip":"02139","n":7}))
        );
    }

    #[test]
    fn bare_openers_and_empty_arguments() {
        assert_eq!(
            parse("\n:lookup{}", &[]).unwrap(),
            ("lookup".into(), json!({}))
        );
        assert_eq!(
            parse("call:lookup{ }", &[]).unwrap(),
            ("lookup".into(), json!({}))
        );
    }

    #[test]
    fn malformed_calls_are_rejected() {
        for body in [
            "lookup{}",
            "call:{}",
            "call:lookup",
            "call:lookup{a:1",
            "call:lookup{a:<|\"|>open}",
            "call:lookup{a:<|\"|>x<|\"|> b:2}",
            "call:lookup{a:}",
            "call:lookup{:1}",
            "call:lookup{a}",
            "call:lookup{a,b:1}",
            "call:lookup{}trailing",
        ] {
            assert!(GemmaCall::parse(body, &[]).is_err(), "{body}");
        }
        let nested = format!("call:lookup{{a:{}{}}}", "[".repeat(130), "]".repeat(130));
        assert!(GemmaCall::parse(&nested, &[]).is_err());
    }

    #[test]
    fn unclosed_gemma_calls_recover_balanced_braces_at_eos_and_reject_incomplete() {
        use crate::output::{
            Input, ModelOutput, Termination,
            tagged::{OutputConfig, OutputStart, TaggedOutput},
        };
        use crate::server::output::Accumulator;

        let tools = vec![
            json!({"function":{"name":"lookup","parameters":{"properties":{
                "n":{"type":"integer"},"q":{"type":"string"}
            }}}}),
        ];
        for (text, expected_calls) in [
            (
                "<|tool_call>call:lookup{n:3,q:<|\"|>a,b<|\"|>}",
                vec![("lookup", json!({"n":3,"q":"a,b"}))],
            ),
            ("<|tool_call>call:lookup{}\n", vec![("lookup", json!({}))]),
            ("<|tool_call>:lookup{n:1}", vec![("lookup", json!({"n":1}))]),
            (
                "<|tool_call>call:lookup{n:1}<tool_call|><|tool_call>call:other{q:<|\"|>café<|\"|>}",
                vec![("lookup", json!({"n":1})), ("other", json!({"q":"café"}))],
            ),
        ] {
            for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
                    structured: false,
                    start: OutputStart::Content,
                    tools: tools.clone(),
                });
                let mut output = Accumulator::new("gemma-eos".into());
                for part in [&text[..split], &text[split..]] {
                    output
                        .apply(parser.push(Input::Text(part)).unwrap())
                        .unwrap();
                }
                output
                    .apply(parser.finish(Termination::Eos).unwrap())
                    .unwrap();
                output.finish().unwrap();
                let calls = output.message()["tool_calls"].as_array().unwrap().clone();
                assert_eq!(calls.len(), expected_calls.len(), "{text:?} split {split}");
                for ((name, expected_args), call) in expected_calls.iter().zip(calls.iter()) {
                    assert_eq!(call["function"]["name"], *name, "{text:?} split {split}");
                    let args: Value =
                        serde_json::from_str(call["function"]["arguments"].as_str().unwrap())
                            .unwrap();
                    assert_eq!(&args, expected_args, "{text:?} split {split}");
                }
            }
        }
        for invalid in [
            "<|tool_call>",
            "<|tool_call>call:lookup",
            "<|tool_call>call:lookup{n:3",
            "<|tool_call>call:lookup{q:<|\"|>open}",
            "<|tool_call>call:lookup{n:3}<tool_call",
            "<|tool_call>call:lookup{n:3}trailing",
            "<|tool_call>call:lookup{n:1}<|tool_call>call:lookup{n:2}",
        ] {
            let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            parser.push(Input::Text(invalid)).unwrap();
            assert!(parser.finish(Termination::Eos).is_err(), "{invalid:?}");
        }
        // Strict tool rejects omitted `<tool_call|>` at EOS.
        let mut strict_parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: vec![
                json!({"function":{"name":"lookup","strict":true,"parameters":{
                    "type":"object","additionalProperties":false,"required":["n"],
                    "properties":{"n":{"type":"integer"}}
                }}}),
            ],
        });
        strict_parser
            .push(Input::Text("<|tool_call>call:lookup{n:3}"))
            .unwrap();
        assert!(strict_parser.finish(Termination::Eos).is_err());

        // Non-EOS termination causes always omit unclosed calls.
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::Cancelled,
            Termination::ExecutionError,
        ] {
            let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            parser
                .push(Input::Text("<|tool_call>call:lookup{n:3}"))
                .unwrap();
            assert!(parser.finish(cause).unwrap().is_empty(), "{cause:?}");
        }
    }

    #[test]
    fn literal_closing_tool_tag_inside_quoted_string_parses_across_splits() {
        use crate::output::{
            Input, ModelOutput, Termination,
            tagged::{OutputConfig, OutputStart, TaggedOutput},
        };
        use crate::server::output::Accumulator;

        let tools = vec![
            json!({"function":{"name":"lookup","parameters":{"properties":{
                "q":{"type":"string"},"items":{"type":"array","items":{"type":"string"}}
            }}}}),
        ];
        let text = "<|tool_call>call:lookup{q:<|\"|>grep <tool_call|> pattern<|\"|>,items:[<|\"|>a<tool_call|>b<|\"|>]}<tool_call|>";
        for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
            let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            let mut output = Accumulator::new("gemma-literal-close".into());
            for part in [&text[..split], &text[split..]] {
                output
                    .apply(parser.push(Input::Text(part)).unwrap())
                    .unwrap();
            }
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let calls = output.message()["tool_calls"].as_array().unwrap().clone();
            assert_eq!(calls.len(), 1, "split {split}");
            let args: Value =
                serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(
                args,
                json!({"q": "grep <tool_call|> pattern", "items": ["a<tool_call|>b"]}),
                "split {split}"
            );
        }

        // Single-character streaming also preserves literal `<tool_call|>`.
        let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: tools.clone(),
        });
        let mut output = Accumulator::new("gemma-char-by-char".into());
        let mut char_buf = [0u8; 4];
        for ch in text.chars() {
            let s = ch.encode_utf8(&mut char_buf);
            output.apply(parser.push(Input::Text(s)).unwrap()).unwrap();
        }
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        let args: Value = serde_json::from_str(
            output.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            args,
            json!({"q": "grep <tool_call|> pattern", "items": ["a<tool_call|>b"]})
        );

        // Unterminated `<|"|>` string followed by `<tool_call|>` and EOS still fails.
        let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: tools.clone(),
        });
        let pushed = parser.push(Input::Text(
            "<|tool_call>call:lookup{q:<|\"|>unfinished<tool_call|>",
        ));
        assert!(pushed.is_err() || parser.finish(Termination::Eos).is_err());

        // Many literal `<tool_call|>` markers inside one `<|"|>` string scan linearly.
        let repeated = "<tool_call|>".repeat(40_000);
        let large = format!("<|tool_call>call:lookup{{q:<|\"|>{repeated}<|\"|>}}<tool_call|>");
        let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools,
        });
        let mut output = Accumulator::new("gemma-linear".into());
        for chunk in large.as_bytes().chunks(4096) {
            let s = std::str::from_utf8(chunk).unwrap();
            output.apply(parser.push(Input::Text(s)).unwrap()).unwrap();
        }
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        let args: Value = serde_json::from_str(
            output.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(args["q"].as_str().unwrap(), repeated);
    }

    /// Verbatim pre-optimization DOM parser for differential parity testing.
    fn legacy_quoted<'a>(text: &mut &'a str) -> Option<std::result::Result<&'a str, ParseError>> {
        let current: &'a str = text;
        let body = current.strip_prefix(QUOTE)?;
        Some(match body.split_once(QUOTE) {
            Some((value, rest)) => {
                *text = rest;
                Ok(value)
            }
            None => Err(ParseError::UnterminatedQuote),
        })
    }

    fn legacy_value(
        text: &mut &str,
        schema: Option<&Value>,
        depth: usize,
    ) -> std::result::Result<Value, ParseError> {
        if depth > 128 {
            return Err("tool call arguments exceed the nesting bound".into());
        }
        *text = text.trim_start();
        if let Some(string) = legacy_quoted(text) {
            return Ok(Value::String(string?.into()));
        }
        let current = *text;
        let close = if let Some(rest) = current.strip_prefix('{') {
            *text = rest;
            '}'
        } else if let Some(rest) = current.strip_prefix('[') {
            *text = rest;
            ']'
        } else {
            let end = current.find([',', '}', ']']).unwrap_or(current.len());
            let raw = current[..end].trim();
            *text = &current[end..];
            if raw.is_empty() {
                return Err("tool call argument is empty".into());
            }
            let string = schema.is_some_and(|s| s["type"] == "string");
            return Ok(match serde_json::from_str::<Value>(raw) {
                Ok(value) if !string && !value.is_object() && !value.is_array() => value,
                _ => Value::String(raw.into()),
            });
        };
        let mut fields = Map::new();
        let mut items = Vec::new();
        loop {
            *text = text.trim_start();
            if let Some(rest) = text.strip_prefix(close) {
                *text = rest;
                break;
            }
            if !(fields.is_empty() && items.is_empty()) {
                *text = text
                    .strip_prefix(',')
                    .ok_or("tool call arguments require comma separators")?
                    .trim_start();
            }
            if close == ']' {
                items.push(legacy_value(
                    text,
                    schema.and_then(|s| s.get("items")),
                    depth + 1,
                )?);
                continue;
            }
            let key = match legacy_quoted(text) {
                Some(key) => key?.to_owned(),
                None => {
                    let current = *text;
                    let (key, _) = current
                        .split_once(':')
                        .ok_or("tool call argument requires a key")?;
                    if key.contains([',', '{', '}', '[', ']']) {
                        return Err("tool call argument requires a key".into());
                    }
                    *text = &current[key.len()..];
                    key.trim().to_owned()
                }
            };
            *text = text
                .trim_start()
                .strip_prefix(':')
                .ok_or("tool call argument requires a key separator")?;
            if key.is_empty() {
                return Err("tool call argument key is empty".into());
            }
            let property = schema.and_then(|s| {
                s.get("properties")
                    .and_then(|p| p.get(&key))
                    .or_else(|| s.get("additionalProperties"))
            });
            let parsed = legacy_value(text, property, depth + 1)?;
            fields.insert(key, parsed);
        }
        Ok(if close == ']' {
            Value::Array(items)
        } else {
            Value::Object(fields)
        })
    }

    fn legacy_parse_body(body: &str, tools: &[Value], eos: bool) -> Result<Candidate> {
        let body = body.trim_start();
        let call = body
            .strip_prefix("call:")
            .or_else(|| body.strip_prefix(':'))
            .ok_or("tool call requires a call: prefix")?;
        let (name, _) = call
            .split_once('{')
            .ok_or("tool call requires brace-delimited arguments")?;
        let mut rest = &call[name.len()..];
        let name = name.trim();
        if name.is_empty() {
            return Err("tool function name is empty".into());
        }
        let function = tools
            .iter()
            .filter_map(|tool| tool.get("function"))
            .find(|function| function.get("name").and_then(Value::as_str) == Some(name));
        if eos && function.is_some_and(|f| f["strict"].as_bool() == Some(true)) {
            return Err("incomplete strict Gemma call tool call".into());
        }
        let schema = function.and_then(|function| function.get("parameters"));
        let arguments = match legacy_value(&mut rest, schema, 0) {
            Ok(arguments) => arguments,
            Err(ParseError::UnterminatedQuote) => return Ok(Candidate::IncompleteValue),
            Err(ParseError::Other(error)) => return Err(error),
        };
        if !rest.trim().is_empty() {
            return Err("unexpected content after tool call arguments".into());
        }
        Ok(Candidate::Complete(vec![(
            name.to_owned(),
            arguments.to_string(),
        )]))
    }

    #[test]
    fn streaming_gemma_call_matches_legacy_dom_oracle_bit_for_bit() {
        // Verify JSON string escaping for every ASCII byte and multibyte UTF-8.
        let mut all_ascii = String::new();
        for b in 0u8..128 {
            all_ascii.push(b as char);
        }
        all_ascii.push_str("café 🚀 日本語 \u{0000}\u{0008}\u{000c}\n\r\t\"\\");
        let mut escaped = String::new();
        push_json_quoted(&mut escaped, &all_ascii);
        assert_eq!(escaped, serde_json::to_string(&all_ascii).unwrap());

        let tools = vec![
            json!({"function": {"name": "edit", "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "count": {"type": "integer"},
                "flag": {"type": "boolean"},
                "ratio": {"type": "number"},
                "items": {"type": "array", "items": {"type": "string"}},
                "meta": {"type": "object", "additionalProperties": {"type": "string"}}
            }}}}),
            json!({"function": {"name": "strict_fn", "strict": true, "parameters": {"type": "object"}}}),
        ];

        // Wide (>16 keys), duplicate keys (at <16 and >16), negative zero, large ints,
        // unicode whitespace, control chars, nested arrays/objects, bare words, errors.
        let mut wide_unique = String::from("call:edit{");
        for i in 0..24 {
            if i > 0 {
                wide_unique.push(',');
            }
            wide_unique.push_str(&format!("k{i}:<|\"|>val_{i}_\"quoted\"\\n\t<|\"|>"));
        }
        wide_unique.push('}');

        let mut wide_dup = String::from("call:edit{");
        for i in 0..20 {
            if i > 0 {
                wide_dup.push(',');
            }
            wide_dup.push_str(&format!("k{i}:{i}"));
        }
        wide_dup.push_str(",k3:999}");

        let cases = vec![
            "call:edit{}".to_owned(),
            ":edit{path:<|\"|>a/b/c.rs<|\"|>,count:42,flag:true,ratio:-0,items:[1,true,null,<|\"|>x<|\"|>]}".to_owned(),
            "call:edit{path:12345,count:-999999999999999999,ratio:1e30,extra:bare_ident,nil:null,neg:-0.0,big:99999999999999999999999}".to_owned(),
            "call:edit{a:1,b:2,a:3}".to_owned(),
            "call:edit{meta:{a:1,b:2,a:<|\"|>override<|\"|>}}".to_owned(),
            "call:edit{path:<|\"|>line1\n\t\r\"\\<\x01\x1fcafé<|\"|>,quoted_str:\"hello\"}".to_owned(),
            "\u{00a0}call:edit{path:\u{00a0}42\u{00a0}}".to_owned(),
            wide_unique,
            wide_dup,
            "call:strict_fn{a:1}".to_owned(),
            "call:edit{path:<|\"|>unterminated".to_owned(),
            "call:edit{a:1} trailing".to_owned(),
            "call:edit{:1}".to_owned(),
            "call:edit{a:}".to_owned(),
            "call:{a:1}".to_owned(),
            "bad:edit{a:1}".to_owned(),
            "call:edit{a:1 b:2}".to_owned(),
        ];

        for body in &cases {
            for eos in [false, true] {
                let got = GemmaCall::parse_body(body, &tools, eos);
                let expected = legacy_parse_body(body, &tools, eos);
                match (&got, &expected) {
                    (Ok(Candidate::Complete(g)), Ok(Candidate::Complete(e))) => {
                        assert_eq!(g, e, "mismatch eos={eos} body={body:?}");
                    }
                    (Ok(Candidate::IncompleteValue), Ok(Candidate::IncompleteValue)) => {}
                    (Ok(Candidate::InJsonString), Ok(Candidate::InJsonString)) => {}
                    (Err(_), Err(_)) => {}
                    _ => panic!(
                        "outcome mismatch eos={eos} body={body:?}: got={:?} expected={:?}",
                        got.as_ref().map(|_| "ok"),
                        expected.as_ref().map(|_| "ok")
                    ),
                }
            }
            // Verify scan_value_end matches std::str::find(QUOTE).
            let legacy_scan = match body.find(QUOTE) {
                Some(at) => Ok(at + QUOTE.len()),
                None => Err(body.len() - super::super::tagged::partial_marker(body, &[QUOTE])),
            };
            assert_eq!(
                <GemmaCall as super::super::tagged::ToolDialect>::scan_value_end(body),
                legacy_scan,
                "scan_value_end mismatch for {body:?}"
            );
        }
    }

    #[test]
    #[ignore = "A/B microbenchmark: run with --release -- --ignored --nocapture --test-threads=1"]
    fn bench_gemma_call_hot_paths() {
        use std::hint::black_box;
        use std::time::Instant;

        let tools = vec![
            json!({"function": {"name": "write_file", "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "line": {"type": "integer"},
                "overwrite": {"type": "boolean"}
            }}}}),
        ];
        let code_body = "fn step(x: usize) -> usize { x.wrapping_mul(31) ^ 0x55aa }\n".repeat(400);
        let large_call = format!(
            "call:write_file{{path:<|\"|>helios/src/scheduler/cache.rs<|\"|>,line:128,overwrite:true,content:<|\"|>{code_body}<|\"|>}}"
        );
        let mut wide_call = String::from("call:write_file{");
        for i in 0..24 {
            if i > 0 {
                wide_call.push(',');
            }
            wide_call.push_str(&format!(
                "field_{i}:<|\"|>value_payload_{i}_abcdef0123456789<|\"|>"
            ));
        }
        wide_call.push('}');
        let scan_tail = format!("{}<|\"|>rest", "x".repeat(32_768));

        let mut checksum = 0usize;
        let t0 = Instant::now();
        for _ in 0..500 {
            let res = GemmaCall::parse_body(black_box(&large_call), &tools, false).unwrap();
            if let Candidate::Complete(v) = res {
                checksum = checksum.wrapping_add(v[0].1.len());
            }
        }
        let large_us = t0.elapsed().as_secs_f64() * 1e6 / 500.0;

        let t1 = Instant::now();
        for _ in 0..5_000 {
            let res = GemmaCall::parse_body(black_box(&wide_call), &tools, false).unwrap();
            if let Candidate::Complete(v) = res {
                checksum = checksum.wrapping_add(v[0].1.len());
            }
        }
        let wide_us = t1.elapsed().as_secs_f64() * 1e6 / 5_000.0;

        let t2 = Instant::now();
        for _ in 0..5_000 {
            let at = <GemmaCall as super::super::tagged::ToolDialect>::scan_value_end(black_box(
                &scan_tail,
            ))
            .unwrap();
            checksum = checksum.wrapping_add(at);
        }
        let scan_us = t2.elapsed().as_secs_f64() * 1e6 / 5_000.0;

        println!(
            "BENCH gemma_call large_24k={large_us:.3}us wide_24k={wide_us:.3}us scan_32k={scan_us:.3}us chk={checksum}"
        );
    }

    #[test]
    fn trim_fast_matches_str_trim_across_all_ascii_whitespace_including_vt_and_ff() {
        for byte in 0u8..=0x7f {
            let ch = byte as char;
            let sample = format!("{ch}tok{ch}");
            assert_eq!(
                trim_start_fast(&sample),
                sample.trim_start(),
                "byte={byte:#x}"
            );
            assert_eq!(trim_fast(&sample), sample.trim(), "byte={byte:#x}");
        }
        for ws in ["\x0b", "\x0c", "\x0b\x0c "] {
            let body = format!("{ws}call:lookup{ws}{{{ws}k{ws}:{ws}<|\"|>v<|\"|>{ws}}}{ws}");
            assert_eq!(
                GemmaCall::parse_body(&body, &[], false).unwrap(),
                Candidate::Complete(vec![("lookup".into(), r#"{"k":"v"}"#.into())]),
                "ws={ws:?}"
            );
        }
    }

    #[test]
    fn large_prefix_followed_by_many_floats_matches_dom_linearly() {
        let schema = json!({
            "type": "object",
            "properties": {
                "blob": {"type": "string"},
                "xs": {"type": "array", "items": {"type": "number"}}
            }
        });
        let tools = [json!({"function": {"name": "bulk", "parameters": schema}})];
        let blob = "é".repeat(131_072);
        let mut body = format!("call:bulk{{blob:{QUOTE}{blob}{QUOTE},xs:[");
        for i in 0..4_000 {
            if i > 0 {
                body.push(',');
            }
            body.push_str(&format!("{i}.5"));
        }
        body.push_str("]}");
        let Candidate::Complete(calls) = GemmaCall::parse_body(&body, &tools, false).unwrap()
        else {
            panic!("expected complete call");
        };
        let parsed: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(parsed["blob"].as_str().unwrap().len(), blob.len());
        assert_eq!(parsed["xs"].as_array().unwrap().len(), 4_000);
        assert_eq!(parsed["xs"][0], json!(0.5));
        assert_eq!(parsed["xs"][3999], json!(3999.5));
    }
}
