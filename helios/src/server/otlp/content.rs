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

struct CountingWriter(usize);

impl Write for CountingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0 += buf.len();
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn json_encoded_len(value: &Value) -> usize {
    let mut counter = CountingWriter(0);
    let _ = serde_json::to_writer(&mut counter, value);
    counter.0
}

fn is_payload_key(key: &str) -> bool {
    matches!(
        key,
        "content" | "response" | "description" | "arguments" | "parameters" | "uri"
    )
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
                max_payload_string_len(item, inside_payload || is_payload_key(key))
            })
            .max()
            .unwrap_or(0),
        _ => 0,
    }
}

fn truncate_payload_strings(value: &mut Value, inside_payload: bool, max_leaf_bytes: usize) {
    match value {
        Value::String(text) if inside_payload => {
            if text.len() > max_leaf_bytes {
                let boundary = crate::floor_char_boundary(text, max_leaf_bytes);
                text.truncate(boundary);
            }
        }
        Value::Array(items) => {
            for item in items {
                truncate_payload_strings(item, inside_payload, max_leaf_bytes);
            }
        }
        Value::Object(map) => {
            for (key, item) in map.iter_mut() {
                truncate_payload_strings(item, inside_payload || is_payload_key(key), max_leaf_bytes);
            }
        }
        _ => {}
    }
}

pub(super) fn truncate_json_with_limit(value: &Value, max_bytes: usize) -> (String, bool) {
    let total_len = json_encoded_len(value);
    if total_len <= max_bytes {
        return (value.to_string(), false);
    }

    if let Value::Array(items) = value {
        let mut out = Vec::with_capacity(max_bytes.min(total_len));
        out.push(b'[');
        let mut first = true;
        for item in items {
            let sep = usize::from(!first);
            let item_len = json_encoded_len(item);
            if out.len() + sep + item_len + 1 <= max_bytes {
                if !first {
                    out.push(b',');
                }
                let _ = serde_json::to_writer(&mut out, item);
                first = false;
                continue;
            }
            let remaining = max_bytes.saturating_sub(out.len() + sep + 1);
            let max_str = max_payload_string_len(item, false);
            if remaining >= 2 && max_str > 0 {
                let mut zero = item.clone();
                truncate_payload_strings(&mut zero, false, 0);
                if json_encoded_len(&zero) <= remaining {
                    let mut lo = 0usize;
                    let mut hi = max_str.min(remaining);
                    while lo < hi {
                        let mid = lo + (hi - lo).div_ceil(2);
                        let mut candidate = item.clone();
                        truncate_payload_strings(&mut candidate, false, mid);
                        if json_encoded_len(&candidate) <= remaining {
                            lo = mid;
                        } else {
                            hi = mid - 1;
                        }
                    }
                    let mut fitted = item.clone();
                    truncate_payload_strings(&mut fitted, false, lo);
                    if !first {
                        out.push(b',');
                    }
                    let _ = serde_json::to_writer(&mut out, &fitted);
                }
            }
            break;
        }
        out.push(b']');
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

fn image_descriptor(source: &str) -> Value {
    let Some(rest) = source.strip_prefix("data:") else {
        return json!({"type": "uri", "modality": "image", "uri": source});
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
    part.insert("modality".into(), json!("image"));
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
        Part::Image(source) => image_descriptor(source),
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
