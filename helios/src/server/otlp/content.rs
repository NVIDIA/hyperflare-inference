/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! OTel GenAI message and tool-definition content serialization.

use super::{TraceChoiceOutput, TraceOutputBlock};
use crate::server::inference::{Input, Part, RawPrompt, Role, Tool};
use serde_json::{Map, Value, json};

use std::io::{self, Write};

pub const MAX_CONTENT_ATTR_BYTES: usize = 1024 * 1024;

struct CountingWriter {
    count: usize,
    limit: usize,
}

impl Write for CountingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let next = self.count.saturating_add(buf.len());
        if next > self.limit {
            return Err(io::Error::new(io::ErrorKind::WriteZero, "byte limit exceeded"));
        }
        self.count = next;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn fits_json_len(value: &Value, limit: usize) -> bool {
    let mut counter = CountingWriter { count: 0, limit };
    serde_json::to_writer(&mut counter, value).is_ok()
}

fn fits_json_capped(value: &Value, max_leaf_bytes: usize, limit: usize) -> bool {
    let mut counter = CountingWriter { count: 0, limit };
    write_json_capped(&mut counter, value, false, max_leaf_bytes).is_ok()
}

fn is_payload_key(key: &str) -> bool {
    matches!(
        key,
        "content" | "response" | "description" | "arguments" | "parameters" | "uri"
    )
}

struct BoundedVecWriter {
    buf: Vec<u8>,
    limit: usize,
}

impl Write for BoundedVecWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.buf.len().saturating_add(buf.len()) > self.limit {
            return Err(io::Error::new(io::ErrorKind::WriteZero, "byte limit exceeded"));
        }
        self.buf.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn child_inside_payload(parent_inside: bool, key: &str, value: &Value) -> bool {
    if parent_inside {
        return true;
    }
    if key == "response" && matches!(value, Value::Array(_)) {
        // Multi-part tool results hold structured part objects (`type`, `modality`, `mime_type`,
        // `content`, `uri`); keep part metadata intact and truncate only inner payload keys.
        return false;
    }
    is_payload_key(key)
}

fn max_payload_string_len(value: &Value, inside_payload: bool) -> usize {
    match value {
        Value::String(text) if inside_payload => text.len(),
        Value::Array(items) => items
            .iter()
            .map(|item| max_payload_string_len(item, inside_payload))
            .max()
            .unwrap_or(0),
        Value::Object(map) => map
            .iter()
            .map(|(key, item)| {
                max_payload_string_len(item, child_inside_payload(inside_payload, key, item))
            })
            .max()
            .unwrap_or(0),
        _ => 0,
    }
}

fn write_json_capped<W: Write>(
    writer: &mut W,
    value: &Value,
    inside_payload: bool,
    max_leaf_bytes: usize,
) -> io::Result<()> {
    match value {
        Value::Null | Value::Bool(_) | Value::Number(_) => {
            serde_json::to_writer(writer, value).map_err(io::Error::other)
        }
        Value::String(text) => {
            let slice = if inside_payload && text.len() > max_leaf_bytes {
                let boundary = crate::floor_char_boundary(text, max_leaf_bytes);
                &text[..boundary]
            } else {
                text.as_str()
            };
            serde_json::to_writer(writer, slice).map_err(io::Error::other)
        }
        Value::Array(items) => {
            writer.write_all(b"[")?;
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    writer.write_all(b",")?;
                }
                write_json_capped(writer, item, inside_payload, max_leaf_bytes)?;
            }
            writer.write_all(b"]")
        }
        Value::Object(map) => {
            writer.write_all(b"{")?;
            for (index, (key, item)) in map.iter().enumerate() {
                if index > 0 {
                    writer.write_all(b",")?;
                }
                serde_json::to_writer(&mut *writer, key).map_err(io::Error::other)?;
                writer.write_all(b":")?;
                let next_inside = child_inside_payload(inside_payload, key, item);
                write_json_capped(writer, item, next_inside, max_leaf_bytes)?;
            }
            writer.write_all(b"}")
        }
    }
}

pub(super) fn truncate_json_with_limit(value: &Value, max_bytes: usize) -> (String, bool) {
    let mut fast = BoundedVecWriter {
        buf: Vec::new(),
        limit: max_bytes,
    };
    if serde_json::to_writer(&mut fast, value).is_ok() {
        return (
            String::from_utf8(fast.buf).expect("JSON output is valid UTF-8"),
            false,
        );
    }
    drop(fast);
    if max_bytes < 2 {
        return (String::new(), true);
    }

    if let Value::Array(items) = value {
        let mut out = Vec::with_capacity(max_bytes);
        out.push(b'[');
        let mut first = true;
        for item in items {
            let sep = usize::from(!first);
            let Some(remaining) = max_bytes.checked_sub(out.len() + sep + 1) else {
                break;
            };
            if fits_json_len(item, remaining) {
                if !first {
                    out.push(b',');
                }
                let _ = serde_json::to_writer(&mut out, item);
                first = false;
                continue;
            }
            let max_str = max_payload_string_len(item, false);
            if max_str > 0 && fits_json_capped(item, 0, remaining) {
                let mut lo = 0usize;
                let mut hi = max_str.min(remaining);
                while lo < hi {
                    let mid = lo + (hi - lo).div_ceil(2);
                    if fits_json_capped(item, mid, remaining) {
                        lo = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
                if !first {
                    out.push(b',');
                }
                let _ = write_json_capped(&mut out, item, false, lo);
            }
            break;
        }
        out.push(b']');
        assert!(out.len() <= max_bytes);
        out.shrink_to_fit();
        return (String::from_utf8(out).expect("JSON output is valid UTF-8"), true);
    }

    let mut fallback = "{}".to_owned();
    fallback.shrink_to_fit();
    (fallback, true)
}

fn truncate_json(value: &Value) -> (String, bool) {
    truncate_json_with_limit(value, MAX_CONTENT_ATTR_BYTES)
}

fn role_name(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::Developer => "developer",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

fn media_descriptor(modality: &str, source: &str) -> Value {
    let Some(rest) = source
        .get(..5)
        .filter(|prefix| prefix.eq_ignore_ascii_case("data:"))
        .map(|_| &source[5..])
    else {
        return json!({"type": "uri", "modality": modality, "uri": source});
    };
    let (metadata, payload) = rest.split_once(',').unwrap_or((rest, ""));
    let mime_type = metadata.split(';').next().unwrap_or("").trim();
    let payload = payload.trim();
    let padding = payload
        .as_bytes()
        .iter()
        .rev()
        .take_while(|byte| **byte == b'=')
        .count()
        .min(2);
    let size_bytes = base64_byte_estimate(payload.len(), padding);
    let mut part = Map::new();
    part.insert("type".into(), json!("blob"));
    part.insert("modality".into(), json!(modality));
    if !mime_type.is_empty() {
        part.insert("mime_type".into(), json!(mime_type));
    }
    part.insert("size_bytes".into(), json!(size_bytes));
    Value::Object(part)
}

fn base64_byte_estimate(payload_len: usize, padding: usize) -> usize {
    (payload_len.saturating_mul(3) / 4).saturating_sub(padding)
}

fn serialize_content_parts_or_text(parts: &[Part]) -> Value {
    if parts.is_empty() {
        return Value::String(String::new());
    }
    if parts.iter().all(|part| matches!(part, Part::Text(_))) {
        let mut text = String::new();
        for part in parts {
            if let Part::Text(value) = part {
                text.push_str(value);
            }
        }
        return Value::String(text);
    }
    Value::Array(parts.iter().map(serialize_part).collect())
}

fn serialize_part(part: &Part) -> Value {
    match part {
        Part::Text(text) => json!({"type": "text", "content": text}),
        Part::Reasoning(text) => json!({"type": "reasoning", "content": text}),
        Part::ToolCall {
            id,
            name,
            arguments,
            ..
        } => {
            let mut entry = Map::new();
            entry.insert("type".into(), json!("tool_call"));
            if let Some(id) = id {
                entry.insert("id".into(), json!(id));
            }
            entry.insert("name".into(), json!(name));
            entry.insert("arguments".into(), arguments.clone());
            Value::Object(entry)
        }
        Part::ToolResult {
            id,
            name,
            content,
            is_error,
        } => {
            let mut entry = Map::new();
            entry.insert("type".into(), json!("tool_call_response"));
            if let Some(id) = id {
                entry.insert("id".into(), json!(id));
            }
            if let Some(name) = name {
                entry.insert("name".into(), json!(name));
            }
            entry.insert("is_error".into(), json!(is_error));
            entry.insert("response".into(), serialize_content_parts_or_text(content));
            Value::Object(entry)
        }
        Part::Image(source) => media_descriptor("image", source),
        Part::Video(source) => media_descriptor("video", source),
        Part::ToolReference(name) => json!({"type": "tool_reference", "name": name}),
    }
}

fn serialize_message(role: &str, parts: Vec<Value>) -> Value {
    json!({"role": role, "parts": parts})
}

pub fn serialize_input_messages(input: &Input) -> (String, bool) {
    let messages = match input {
        Input::Conversation(messages) => messages
            .iter()
            .map(|message| {
                serialize_message(
                    role_name(message.role),
                    message.parts.iter().map(serialize_part).collect(),
                )
            })
            .collect(),
        Input::Raw(prompts) => prompts
            .iter()
            .map(|prompt| {
                let part = match prompt {
                    RawPrompt::Text(text) => json!({"type": "text", "content": text}),
                    RawPrompt::Tokens(tokens) => json!({
                        "type": "text",
                        "content": format!("<{} token_ids>", tokens.len()),
                    }),
                };
                serialize_message("user", vec![part])
            })
            .collect(),
    };
    truncate_json(&Value::Array(messages))
}

pub fn serialize_tool_definitions(tools: &[Tool]) -> Option<(String, bool)> {
    if tools.is_empty() {
        return None;
    }
    let entries: Vec<Value> = tools
        .iter()
        .map(|tool| {
            let mut entry = Map::new();
            entry.insert(
                "type".into(),
                json!(if tool.custom { "custom" } else { "function" }),
            );
            entry.insert("name".into(), json!(tool.native_name()));
            if !tool.description.is_empty() {
                entry.insert("description".into(), json!(tool.description));
            }
            entry.insert("parameters".into(), tool.parameters.clone());
            Value::Object(entry)
        })
        .collect();
    Some(truncate_json(&Value::Array(entries)))
}

pub fn serialize_output_messages(outputs: &[TraceChoiceOutput]) -> (String, bool) {
    let messages: Vec<Value> = outputs
        .iter()
        .map(|choice| {
            let parts: Vec<Value> = choice
                .blocks
                .iter()
                .map(|block| match block {
                    TraceOutputBlock::Text(text) => json!({"type": "text", "content": text}),
                    TraceOutputBlock::Reasoning(text) => {
                        json!({"type": "reasoning", "content": text})
                    }
                    TraceOutputBlock::ToolCall {
                        id,
                        name,
                        arguments,
                    } => {
                        let arguments = serde_json::from_str::<Value>(arguments)
                            .unwrap_or_else(|_| Value::String(arguments.clone()));
                        json!({
                            "type": "tool_call",
                            "id": id,
                            "name": name,
                            "arguments": arguments,
                        })
                    }
                })
                .collect();
            let finish_reason: Value = match choice.finish_reason {
                Some(reason) => json!(reason),
                None => Value::Null,
            };
            json!({
                "role": "assistant",
                "parts": parts,
                "finish_reason": finish_reason,
            })
        })
        .collect();
    truncate_json(&Value::Array(messages))
}
