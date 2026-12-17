/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! OTel GenAI message and tool-definition content serialization.

use super::{TraceChoiceOutput, TraceOutputBlock};
use crate::server::inference::{Input, Part, RawPrompt, Role, Tool};
use serde_json::{Map, Value, json};

pub const MAX_CONTENT_ATTR_BYTES: usize = 1024 * 1024;

pub fn truncate_utf8(mut text: String, max_bytes: usize) -> (String, bool) {
    if text.len() <= max_bytes {
        return (text, false);
    }
    let boundary = crate::floor_char_boundary(&text, max_bytes);
    text.truncate(boundary);
    text.shrink_to_fit();
    (text, true)
}

fn truncate_json(value: &Value) -> (String, bool) {
    truncate_utf8(value.to_string(), MAX_CONTENT_ATTR_BYTES)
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
