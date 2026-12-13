/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Gemini `generateContent` wire adapter. A request lowers to Chat Completions
//! and shares its admission, generation, and streaming; each reply raises back
//! to a Gemini `GenerateContentResponse`.

use axum::http::StatusCode;
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// The method that a `/v1beta/models/{model}:...` path names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Method {
    Generate,
    Stream,
    Count,
}

/// Parses `generateContent`, `streamGenerateContent`, and `countTokens`.
pub(crate) fn method(path: &str) -> Option<Method> {
    let (_, method) = path.strip_prefix("/v1beta/models/")?.rsplit_once(':')?;
    match method {
        "generateContent" => Some(Method::Generate),
        "streamGenerateContent" => Some(Method::Stream),
        "countTokens" => Some(Method::Count),
        _ => None,
    }
}

/// Whether a path belongs to this adapter and takes Google's error envelope.
pub(crate) fn route(path: &str) -> bool {
    path == "/v1beta/models" || method(path).is_some()
}

/// Whether a streaming method asked for Server-Sent Events; without `alt=sse`
/// Gemini returns the chunks as one JSON array.
pub(crate) fn sse(query: Option<&str>) -> bool {
    query.is_some_and(|query| query.split('&').any(|pair| pair == "alt=sse"))
}

/// Gemini error envelope for one HTTP status.
pub(crate) fn error_body(status: StatusCode, message: impl std::fmt::Display) -> Value {
    let reason = match status.as_u16() {
        400 | 413 | 415 | 422 => "INVALID_ARGUMENT",
        401 => "UNAUTHENTICATED",
        403 => "PERMISSION_DENIED",
        404 => "NOT_FOUND",
        408 | 504 => "DEADLINE_EXCEEDED",
        429 => "RESOURCE_EXHAUSTED",
        503 => "UNAVAILABLE",
        500..=599 => "INTERNAL",
        _ => "UNKNOWN",
    };
    json!({"error": {"code": status.as_u16(), "message": message.to_string(), "status": reason}})
}

/// Request settings that only shape the reply.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Reply {
    /// `thinkingConfig.includeThoughts`: reasoning streams as `thought` parts.
    pub thoughts: bool,
}

/// Lowers one `generateContent` body to the Chat Completions body that carries
/// the same conversation, tools, and generation settings.
pub(crate) fn chat_request(
    model: &str,
    stream: bool,
    body: &Value,
) -> Result<(Value, Reply), String> {
    if !body.is_object() {
        return Err("request must be a JSON object".into());
    }
    if field(body, "cachedContent").is_some() {
        return Err("cachedContent is not supported: the server keeps no cached content".into());
    }
    let mut messages = Vec::new();
    if let Some(instruction) = system_instruction(body)? {
        messages.push(json!({"role": "system", "content": instruction}));
    }
    let contents = match &body["contents"] {
        Value::Array(contents) if !contents.is_empty() => contents.as_slice(),
        content @ Value::Object(_) => std::slice::from_ref(content),
        _ => return Err("contents must hold at least one Content".into()),
    };
    for content in contents {
        messages.extend(turn(content)?);
    }
    bind_call_ids(&mut messages);
    let functions = functions(field(body, "tools"))?;
    let mut chat = json!({"model": model, "messages": messages, "stream": stream});
    if stream {
        chat["stream_options"] = json!({"include_usage": true});
    }
    if !functions.is_empty() {
        chat["tools"] = Value::Array(functions);
    }
    if let Some(choice) = tool_choice(field(body, "toolConfig"))? {
        chat["tool_choice"] = choice;
    }
    let mut reply = Reply::default();
    if let Some(config) = field(body, "generationConfig") {
        generation(&mut chat, config, &mut reply)?;
    }
    Ok((chat, reply))
}

fn field<'a>(value: &'a Value, key: &str) -> Option<&'a Value> {
    value.get(key).filter(|value| !value.is_null())
}

/// Gemini pairs a function response with its call by name and position; only
/// newer models carry ids. The Chat decode binds every tool message to a tool
/// call id, so lowering back-fills them: calls without an id get a stable
/// synthesized one, and a response without an id takes the id of the pending
/// call it matches — same name first, then the oldest unmatched call.
fn bind_call_ids(messages: &mut [Value]) {
    let mut pending: Vec<(String, String)> = Vec::new();
    let mut synthesized = 0;
    for message in messages {
        let role = message
            .get("role")
            .and_then(Value::as_str)
            .map(str::to_owned);
        match role.as_deref() {
            Some("assistant") => {
                for call in message
                    .get_mut("tool_calls")
                    .and_then(Value::as_array_mut)
                    .into_iter()
                    .flatten()
                {
                    let id = call
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|id| !id.is_empty())
                        .map(str::to_owned)
                        .unwrap_or_else(|| {
                            synthesized += 1;
                            format!("call_{synthesized}")
                        });
                    call["id"] = json!(id);
                    if let Some(name) = call["function"]["name"].as_str() {
                        pending.push((name.to_owned(), id));
                    }
                }
            }
            Some("tool") => {
                if let Some(id) = message.get("tool_call_id").and_then(Value::as_str) {
                    if let Some(index) = pending.iter().position(|(_, pending)| pending == id) {
                        pending.remove(index);
                    }
                    continue;
                }
                let name = message.get("name").and_then(Value::as_str).unwrap_or("");
                let index = pending
                    .iter()
                    .position(|(pending, _)| pending == name)
                    .or_else(|| (!pending.is_empty()).then_some(0));
                if let Some(index) = index {
                    let (_, id) = pending.remove(index);
                    message["tool_call_id"] = json!(id);
                }
            }
            _ => {}
        }
    }
}

fn string<'a>(value: &'a Value, key: &str) -> Result<&'a str, String> {
    field(value, key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{key} must be a string"))
}

fn system_instruction(body: &Value) -> Result<Option<String>, String> {
    let Some(value) = field(body, "systemInstruction") else {
        return Ok(None);
    };
    let text = match value {
        Value::String(text) => text.clone(),
        value => value
            .get("parts")
            .and_then(Value::as_array)
            .ok_or("systemInstruction must be text or a Content with parts")?
            .iter()
            .map(|part| string(part, "text"))
            .collect::<Result<Vec<_>, _>>()?
            .join(""),
    };
    Ok((!text.is_empty()).then_some(text))
}

const UNSUPPORTED_PART: &str = "unsupported content part: model turns take text, thought, and functionCall parts; user turns take text, inlineData, and functionResponse parts";

/// One Content lowers to a user or assistant message; function responses follow
/// as tool messages in arrival order.
fn turn(content: &Value) -> Result<Vec<Value>, String> {
    let model_turn = match field(content, "role").and_then(Value::as_str) {
        Some("user") => false,
        Some("model") => true,
        _ => return Err("contents roles must be user or model".into()),
    };
    let parts = content
        .get("parts")
        .and_then(Value::as_array)
        .ok_or("each content needs a parts array")?;
    let mut text = String::new();
    let mut thoughts = String::new();
    let mut media = Vec::new();
    let mut calls = Vec::new();
    let mut results = Vec::new();
    for part in parts {
        if let (true, Some(call)) = (model_turn, field(part, "functionCall")) {
            calls.push(json!({
                "id": call.get("id"),
                "type": "function",
                "function": {"name": string(call, "name")?, "arguments": arguments(call.get("args"))?},
            }));
        } else if let (false, Some(result)) = (model_turn, field(part, "functionResponse")) {
            results.push(function_result(result)?);
        } else if let (false, Some(inline)) = (model_turn, field(part, "inlineData")) {
            media.push(inline_image(inline)?);
        } else if let Some(value) = field(part, "text") {
            let value = value.as_str().ok_or("text parts must hold a string")?;
            if model_turn && part["thought"] == true {
                thoughts.push_str(value);
            } else {
                text.push_str(value);
            }
        } else if field(part, "thoughtSignature").is_none() {
            return Err(UNSUPPORTED_PART.into());
        }
    }
    let mut messages = Vec::new();
    if model_turn {
        if !text.is_empty() || !thoughts.is_empty() || !calls.is_empty() {
            let mut message = json!({"role": "assistant", "content": if text.is_empty() { Value::Null } else { Value::String(text) }});
            if !thoughts.is_empty() {
                message["reasoning_content"] = Value::String(thoughts);
            }
            if !calls.is_empty() {
                message["tool_calls"] = Value::Array(calls);
            }
            messages.push(message);
        }
    } else if !text.is_empty() || !media.is_empty() {
        if media.is_empty() {
            messages.push(json!({"role": "user", "content": text}));
        } else {
            let mut parts = Vec::new();
            if !text.is_empty() {
                parts.push(json!({"type": "text", "text": text}));
            }
            parts.extend(media);
            messages.push(json!({"role": "user", "content": parts}));
        }
    }
    messages.extend(results);
    Ok(messages)
}

fn arguments(args: Option<&Value>) -> Result<String, String> {
    match args {
        None | Some(Value::Null) => Ok("{}".into()),
        Some(value @ Value::Object(_)) => Ok(value.to_string()),
        Some(_) => Err("functionCall.args must be a JSON object".into()),
    }
}

/// `response` is `{output}` on success or `{error}` on failure; `parts` may add
/// images that Gemini function responses carry inline.
fn function_result(result: &Value) -> Result<Value, String> {
    let response = field(result, "response");
    let failed = response.is_some_and(|value| field(value, "error").is_some());
    let mut message = json!({"role": "tool", "name": string(result, "name")?, "is_error": failed});
    if let Some(id) = field(result, "id") {
        message["tool_call_id"] = id.clone();
    }
    let output = match response {
        Some(Value::String(output)) => output.clone(),
        Some(value) => value
            .get(if failed { "error" } else { "output" })
            .map(|value| {
                value
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| value.to_string())
            })
            .unwrap_or_else(|| value.to_string()),
        None => String::new(),
    };
    let mut content = Vec::new();
    if !output.is_empty() {
        content.push(json!({"type": "text", "text": output}));
    }
    for part in result["parts"].as_array().into_iter().flatten() {
        if let Some(inline) = field(part, "inlineData") {
            content.push(inline_image(inline)?);
        }
    }
    message["content"] = if content.len() == 1 && content[0]["type"] == "text" {
        json!(output)
    } else {
        Value::Array(content)
    };
    Ok(message)
}

fn inline_image(inline: &Value) -> Result<Value, String> {
    Ok(
        json!({"type": "image_url", "image_url": {"url": format!("data:{};base64,{}", string(inline, "mimeType")?, string(inline, "data")?)}}),
    )
}

/// Only client function declarations run; built-in tools need Google's services.
fn functions(tools: Option<&Value>) -> Result<Vec<Value>, String> {
    let mut functions = Vec::new();
    for tool in tools.and_then(Value::as_array).into_iter().flatten() {
        for key in tool
            .as_object()
            .ok_or("tools entries must be objects")?
            .keys()
        {
            if key != "functionDeclarations" {
                return Err(format!(
                    "tools.{key} is not supported: only function declarations run locally"
                ));
            }
        }
        for declaration in tool["functionDeclarations"]
            .as_array()
            .ok_or("functionDeclarations must be an array")?
        {
            let schema = field(declaration, "parameters")
                .or_else(|| field(declaration, "parametersJsonSchema"))
                .map(lower_schema)
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            let mut function = json!({"name": string(declaration, "name")?, "parameters": schema});
            if let Some(description) = field(declaration, "description") {
                function["description"] = description.clone();
            }
            functions.push(json!({"type": "function", "function": function}));
        }
    }
    Ok(functions)
}

/// Gemini schemas spell JSON types in upper case (`OBJECT`, `STRING`, ...).
fn lower_schema(value: &Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, value)| {
                    let value = match (key.as_str(), value) {
                        ("type", Value::String(name)) => Value::String(name.to_ascii_lowercase()),
                        _ => lower_schema(value),
                    };
                    (key.clone(), value)
                })
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(lower_schema).collect()),
        _ => value.clone(),
    }
}

fn tool_choice(config: Option<&Value>) -> Result<Option<Value>, String> {
    let Some(calling) = config.and_then(|config| field(config, "functionCallingConfig")) else {
        return Ok(None);
    };
    let mode = calling["mode"].as_str().unwrap_or("AUTO");
    let names: Vec<&str> = calling["allowedFunctionNames"]
        .as_array()
        .map(|names| names.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let choice = match (mode, names.as_slice()) {
        ("AUTO" | "MODE_UNSPECIFIED", _) => json!("auto"),
        ("NONE", _) => json!("none"),
        ("ANY" | "VALIDATED", [name]) => json!({"type": "function", "function": {"name": name}}),
        ("ANY" | "VALIDATED", _) => json!("required"),
        _ => return Err(format!("unsupported function calling mode {mode}")),
    };
    Ok(Some(choice))
}

fn generation(chat: &mut Value, config: &Value, reply: &mut Reply) -> Result<(), String> {
    if !config.is_object() {
        return Err("generationConfig must be a JSON object".into());
    }
    if field(config, "candidateCount").is_some_and(|count| count.as_u64() != Some(1)) {
        return Err("candidateCount must be 1".into());
    }
    if field(config, "responseModalities").is_some_and(|value| value != &json!(["TEXT"])) {
        return Err("responseModalities supports only TEXT".into());
    }
    if config["responseLogprobs"] == true {
        return Err("responseLogprobs is not supported".into());
    }
    for (gemini, chat_key) in [
        ("temperature", "temperature"),
        ("topP", "top_p"),
        ("topK", "top_k"),
        ("seed", "seed"),
        ("presencePenalty", "presence_penalty"),
        ("frequencyPenalty", "frequency_penalty"),
        ("maxOutputTokens", "max_tokens"),
    ] {
        if let Some(value) = field(config, gemini) {
            chat[chat_key] = value.clone();
        }
    }
    if let Some(stops) = field(config, "stopSequences") {
        chat["stop"] = stops.clone();
    }
    match field(config, "responseMimeType").and_then(Value::as_str) {
        None | Some("text/plain") => {}
        Some("application/json") => {
            chat["response_format"] = match field(config, "responseSchema") {
                Some(schema) => {
                    json!({"type": "json_schema", "json_schema": {"schema": lower_schema(schema)}})
                }
                None => json!({"type": "json_object"}),
            };
        }
        Some(other) => return Err(format!("unsupported responseMimeType {other}")),
    }
    if let Some(thinking) = field(config, "thinkingConfig") {
        reply.thoughts = thinking["includeThoughts"].as_bool().unwrap_or(false);
        if let Some(level) = field(thinking, "thinkingLevel") {
            let level = level
                .as_str()
                .map(str::to_ascii_lowercase)
                .filter(|level| ["minimal", "low", "medium", "high"].contains(&level.as_str()))
                .ok_or("thinkingLevel must be minimal, low, medium, or high")?;
            chat["reasoning_effort"] = json!(level);
        } else if let Some(budget) = field(thinking, "thinkingBudget") {
            match budget.as_i64() {
                Some(0) => chat["reasoning_effort"] = json!("none"),
                Some(budget) if budget > 0 => chat["thinking_token_budget"] = json!(budget),
                Some(_) => {}
                None => return Err("thinkingBudget must be an integer".into()),
            }
        }
    }
    Ok(())
}

/// Raises Chat Completions stream chunks to Gemini chunks. Tool calls arrive as
/// argument fragments and publish whole with the finish reason.
pub(crate) struct Stream {
    model: String,
    id: String,
    reply: Reply,
    calls: BTreeMap<u64, Call>,
}

#[derive(Default)]
struct Call {
    id: Option<String>,
    name: String,
    arguments: String,
}

impl Stream {
    pub(crate) fn new(model: &str, id: &str, reply: Reply) -> Self {
        Self {
            model: model.to_owned(),
            id: id.to_owned(),
            reply,
            calls: BTreeMap::new(),
        }
    }

    pub(crate) fn push(&mut self, chunk: &Value) -> Vec<Value> {
        let mut parts = Vec::new();
        let mut finish = Value::Null;
        for choice in chunk["choices"].as_array().into_iter().flatten() {
            let delta = &choice["delta"];
            if let Some(thought) = delta["reasoning_content"]
                .as_str()
                .filter(|thought| self.reply.thoughts && !thought.is_empty())
            {
                parts.push(json!({"thought": true, "text": thought}));
            }
            if let Some(text) = delta["content"].as_str().filter(|text| !text.is_empty()) {
                parts.push(json!({"text": text}));
            }
            for call in delta["tool_calls"].as_array().into_iter().flatten() {
                let index = call["index"].as_u64().unwrap_or(self.calls.len() as u64);
                let entry = self.calls.entry(index).or_default();
                if let Some(id) = call["id"].as_str().filter(|id| !id.is_empty()) {
                    entry.id = Some(id.to_owned());
                }
                if let Some(name) = call["function"]["name"]
                    .as_str()
                    .filter(|name| !name.is_empty())
                {
                    entry.name = name.to_owned();
                }
                if let Some(fragment) = call["function"]["arguments"].as_str() {
                    entry.arguments.push_str(fragment);
                }
            }
            if let Some(reason) = field(choice, "finish_reason").and_then(Value::as_str) {
                finish = json!(finish_reason(Some(reason)));
            }
        }
        if !finish.is_null() {
            parts.extend(self.calls.values().map(|call| {
                let mut function = json!({
                    "name": call.name,
                    "args": serde_json::from_str(&call.arguments).unwrap_or_else(|_| json!({})),
                });
                if let Some(id) = &call.id {
                    function["id"] = json!(id);
                }
                json!({"functionCall": function})
            }));
        }
        let usage = field(chunk, "usage");
        if parts.is_empty() && finish.is_null() && usage.is_none() {
            return Vec::new();
        }
        let mut candidate = json!({"content": {"role": "model", "parts": parts}, "index": 0});
        if !finish.is_null() {
            candidate["finishReason"] = finish;
        }
        let mut value = self.envelope();
        value["candidates"] = json!([candidate]);
        if let Some(usage) = usage {
            value["usageMetadata"] = usage_value(usage);
        }
        vec![value]
    }

    /// Raises one Chat Completions response to a Gemini response, reusing the
    /// stream path so both spell parts, finish reasons, and usage alike.
    pub(crate) fn response(model: &str, id: &str, reply: Reply, completion: &Value) -> Value {
        let choice = &completion["choices"][0];
        let chunk = json!({
            "choices": [{"delta": choice["message"], "finish_reason": choice["finish_reason"]}],
            "usage": completion["usage"],
        });
        let mut stream = Self::new(model, id, reply);
        let parts: Vec<Value> = stream
            .push(&chunk)
            .iter()
            .flat_map(|value| {
                value["candidates"][0]["content"]["parts"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default()
            })
            .collect();
        let mut value = stream.envelope();
        value["candidates"] = json!([{
            "content": {"role": "model", "parts": parts},
            "finishReason": finish_reason(choice["finish_reason"].as_str()),
            "index": 0,
        }]);
        value["usageMetadata"] = usage_value(&completion["usage"]);
        value
    }

    fn envelope(&self) -> Value {
        json!({"modelVersion": self.model, "responseId": self.id})
    }
}

fn finish_reason(reason: Option<&str>) -> &'static str {
    match reason {
        Some("length") => "MAX_TOKENS",
        Some("content_filter") => "SAFETY",
        Some("stop" | "tool_calls") => "STOP",
        _ => "OTHER",
    }
}

/// Gemini counts reasoning inside the candidate's tokens and reports it apart.
fn usage_value(usage: &Value) -> Value {
    let count = |value: &Value| value.as_u64().unwrap_or(0);
    let prompt = count(&usage["prompt_tokens"]);
    let completion = count(&usage["completion_tokens"]);
    let thoughts = count(&usage["completion_tokens_details"]["reasoning_tokens"]).min(completion);
    json!({
        "promptTokenCount": prompt,
        "candidatesTokenCount": completion - thoughts,
        "thoughtsTokenCount": thoughts,
        "cachedContentTokenCount": count(&usage["prompt_tokens_details"]["cached_tokens"]),
        "totalTokenCount": prompt + completion,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One Chat Completions usage block.
    fn usage() -> Value {
        json!({
            "prompt_tokens": 10,
            "completion_tokens": 7,
            "total_tokens": 17,
            "prompt_tokens_details": {"cached_tokens": 4},
            "completion_tokens_details": {"reasoning_tokens": 2},
        })
    }

    #[test]
    fn routes_name_the_three_methods() {
        assert_eq!(
            method("/v1beta/models/m:generateContent"),
            Some(Method::Generate)
        );
        assert_eq!(
            method("/v1beta/models/models/m:streamGenerateContent"),
            Some(Method::Stream)
        );
        assert_eq!(
            method("/v1beta/models/calibrator:countTokens"),
            Some(Method::Count)
        );
        assert_eq!(method("/v1beta/models/m:embedContent"), None);
        assert_eq!(method("/v1beta/models/m"), None);
        assert_eq!(method("/v1/chat/completions"), None);
        assert!(route("/v1beta/models"));
        assert!(route("/v1beta/models/m:generateContent"));
        assert!(!route("/v1/models"));
        assert!(sse(Some("alt=sse")));
        assert!(sse(Some("x=1&alt=sse&y=2")));
        assert!(!sse(Some("alt=json")));
        assert!(!sse(None));
    }

    #[test]
    fn errors_carry_google_status_names() {
        assert_eq!(
            error_body(StatusCode::UNAUTHORIZED, "missing or invalid API key"),
            json!({"error": {"code": 401, "message": "missing or invalid API key", "status": "UNAUTHENTICATED"}})
        );
        assert_eq!(
            error_body(StatusCode::BAD_REQUEST, "x")["error"]["status"],
            "INVALID_ARGUMENT"
        );
        assert_eq!(
            error_body(StatusCode::TOO_MANY_REQUESTS, "x")["error"]["status"],
            "RESOURCE_EXHAUSTED"
        );
        assert_eq!(
            error_body(StatusCode::NOT_FOUND, "x")["error"]["status"],
            "NOT_FOUND"
        );
        assert_eq!(
            error_body(StatusCode::SERVICE_UNAVAILABLE, "x")["error"]["status"],
            "UNAVAILABLE"
        );
        assert_eq!(
            error_body(StatusCode::INTERNAL_SERVER_ERROR, "x")["error"]["status"],
            "INTERNAL"
        );
    }

    #[test]
    fn requests_lower_contents_tools_and_generation_settings() {
        let request = json!({
            "systemInstruction": "Be brief.",
            "contents": [
                {"role": "user", "parts": [
                    {"text": "Weather in "},
                    {"text": "Paris?"},
                    {"inlineData": {"mimeType": "image/png", "data": "AAEC"}},
                ]},
                {"role": "model", "parts": [
                    {"thought": true, "thoughtSignature": "c2ln", "text": "Call the tool."},
                    {"thoughtSignature": "c2ln"},
                    {"functionCall": {"id": "call_1", "name": "weather", "args": {"city": "Paris"}}},
                ]},
                {"role": "user", "parts": [
                    {"functionResponse": {"name": "weather", "response": {"output": "18 C"}}},
                    {"functionResponse": {"name": "radar", "id": "call_9", "response": {"error": "offline"}}},
                ]},
            ],
            "tools": [{"functionDeclarations": [{
                "name": "weather",
                "description": "City weather",
                "parameters": {"type": "OBJECT", "properties": {"city": {"type": "STRING"}}, "required": ["city"]},
            }]}],
            "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["weather"]}},
            "generationConfig": {
                "temperature": 0.2, "topP": 0.9, "topK": 40, "maxOutputTokens": 256, "stopSequences": ["END"],
                "thinkingConfig": {"includeThoughts": true, "thinkingLevel": "low"},
            },
        });
        let (chat, reply) = chat_request("served", false, &request).unwrap();
        assert_eq!(
            chat,
            json!({
                "model": "served",
                "stream": false,
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": [
                        {"type": "text", "text": "Weather in Paris?"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAEC"}},
                    ]},
                    {"role": "assistant", "content": null, "reasoning_content": "Call the tool.", "tool_calls": [{
                        "id": "call_1", "type": "function",
                        "function": {"name": "weather", "arguments": "{\"city\":\"Paris\"}"},
                    }]},
                    {"role": "tool", "name": "weather", "is_error": false, "tool_call_id": "call_1", "content": "18 C"},
                    {"role": "tool", "name": "radar", "is_error": true, "tool_call_id": "call_9", "content": "offline"},
                ],
                "tools": [{"type": "function", "function": {
                    "name": "weather",
                    "description": "City weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                }}],
                "tool_choice": {"type": "function", "function": {"name": "weather"}},
                "temperature": 0.2,
                "top_p": 0.9,
                "top_k": 40,
                "max_tokens": 256,
                "stop": ["END"],
                "reasoning_effort": "low",
            })
        );
        assert_eq!(reply, Reply { thoughts: true });
    }

    #[test]
    fn function_responses_without_ids_pair_by_name_then_position() {
        let (chat, _) = chat_request(
            "served",
            false,
            &json!({"contents": [
                {"role": "model", "parts": [
                    {"functionCall": {"name": "clock", "args": {}}},
                    {"functionCall": {"name": "weather", "args": {}}},
                ]},
                {"role": "user", "parts": [
                    {"functionResponse": {"name": "weather", "response": {"output": "18 C"}}},
                    {"functionResponse": {"name": "clock", "response": {"output": "12:00"}}},
                    {"functionResponse": {"name": "radar", "response": {"error": "offline"}}},
                ]},
            ]}),
        )
        .unwrap();
        let calls = chat["messages"][0]["tool_calls"].as_array().unwrap();
        assert_eq!(calls[0]["id"], "call_1");
        assert_eq!(calls[1]["id"], "call_2");
        let tools: Vec<&Value> = chat["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|message| message["role"] == "tool")
            .collect();
        assert_eq!(tools[0]["tool_call_id"], "call_2");
        assert_eq!(tools[1]["tool_call_id"], "call_1");
        assert!(tools[2].get("tool_call_id").is_none());
    }

    #[test]
    fn streaming_requests_ask_for_usage_and_plain_turns_lower_to_text() {
        let (chat, reply) = chat_request(
            "served",
            true,
            &json!({"contents": {"role": "user", "parts": [{"text": "Hi"}, {"functionResponse": {"name": "f", "response": {"output": {"rows": 3}}}}]}}),
        )
        .unwrap();
        assert_eq!(chat["stream"], true);
        assert_eq!(chat["stream_options"], json!({"include_usage": true}));
        assert_eq!(
            chat["messages"],
            json!([
                {"role": "user", "content": "Hi"},
                {"role": "tool", "name": "f", "is_error": false, "content": "{\"rows\":3}"},
            ])
        );
        assert_eq!(reply, Reply::default());
        let (chat, _) = chat_request(
            "served",
            false,
            &json!({"contents": [{"role": "model", "parts": [{"text": "Done"}]}]}),
        )
        .unwrap();
        assert_eq!(
            chat["messages"],
            json!([{"role": "assistant", "content": "Done"}])
        );
    }

    #[test]
    fn function_results_keep_images_and_every_tool_mode_maps() {
        let (chat, _) = chat_request(
            "served",
            false,
            &json!({
                "contents": [{"role": "user", "parts": [{"functionResponse": {"name": "look", "response": {"output": "see"}, "parts": [{"inlineData": {"mimeType": "image/jpeg", "data": "AAEC"}}]}}]}],
                "tools": [{"functionDeclarations": [{"name": "look"}]}, {"functionDeclarations": [{"name": "fetch", "parametersJsonSchema": {"type": "OBJECT"}}]}],
                "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["look", "fetch"]}},
            }),
        )
        .unwrap();
        assert_eq!(
            chat["messages"][0]["content"],
            json!([
                {"type": "text", "text": "see"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAEC"}},
            ])
        );
        assert_eq!(chat["tool_choice"], "required");
        assert_eq!(
            chat["tools"][1]["function"],
            json!({"name": "fetch", "parameters": {"type": "object"}})
        );
        for (mode, names, expected) in [
            ("AUTO", json!(null), json!("auto")),
            ("NONE", json!(null), json!("none")),
            (
                "ANY",
                json!(["one"]),
                json!({"type": "function", "function": {"name": "one"}}),
            ),
            ("ANY", json!(["one", "two"]), json!("required")),
            ("VALIDATED", json!(null), json!("required")),
            (
                "VALIDATED",
                json!(["one"]),
                json!({"type": "function", "function": {"name": "one"}}),
            ),
        ] {
            let (chat, _) = chat_request(
                "served",
                false,
                &json!({"contents": [{"role": "user", "parts": [{"text": "Hi"}]}], "toolConfig": {"functionCallingConfig": {"mode": mode, "allowedFunctionNames": names}}}),
            )
            .unwrap();
            assert_eq!(chat["tool_choice"], expected);
        }
    }

    #[test]
    fn json_output_and_thinking_settings_lower() {
        let (chat, reply) = chat_request(
            "served",
            false,
            &json!({"contents": [{"role": "user", "parts": [{"text": "Hi"}]}], "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {"name": {"type": "STRING"}}}},
                "thinkingConfig": {"thinkingBudget": 0},
            }}),
        )
        .unwrap();
        assert_eq!(
            chat["response_format"],
            json!({"type": "json_schema", "json_schema": {"schema": {
                "type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}}},
            }}})
        );
        assert_eq!(chat["reasoning_effort"], "none");
        assert_eq!(reply.thoughts, false);
        let (chat, _) = chat_request(
            "served",
            false,
            &json!({"contents": [{"role": "user", "parts": [{"text": "Hi"}]}], "generationConfig": {"responseMimeType": "application/json", "thinkingConfig": {"thinkingBudget": 2048}}}),
        )
        .unwrap();
        assert_eq!(chat["response_format"], json!({"type": "json_object"}));
        assert_eq!(chat["thinking_token_budget"], 2048);
        let (chat, _) = chat_request(
            "served",
            false,
            &json!({"contents": [{"role": "user", "parts": [{"text": "Hi"}]}], "generationConfig": {"thinkingConfig": {"thinkingBudget": -1}}}),
        )
        .unwrap();
        assert!(chat.get("thinking_token_budget").is_none());
        assert!(chat.get("reasoning_effort").is_none());
    }

    #[test]
    fn unsupported_requests_name_what_was_asked() {
        let user = json!([{"role": "user", "parts": [{"text": "Hi"}]}]);
        for (request, expected) in [
            (
                json!({"contents": user, "cachedContent": "cachedContents/1"}),
                "cachedContent is not supported",
            ),
            (
                json!({"contents": user, "tools": [{"googleSearch": {}}]}),
                "tools.googleSearch is not supported",
            ),
            (
                json!({"contents": user, "generationConfig": {"candidateCount": 2}}),
                "candidateCount must be 1",
            ),
            (
                json!({"contents": user, "generationConfig": {"responseModalities": ["IMAGE"]}}),
                "responseModalities supports only TEXT",
            ),
            (
                json!({"contents": user, "generationConfig": {"responseLogprobs": true}}),
                "responseLogprobs is not supported",
            ),
            (
                json!({"contents": user, "generationConfig": {"responseMimeType": "audio/wav"}}),
                "unsupported responseMimeType",
            ),
            (
                json!({"contents": user, "generationConfig": {"thinkingConfig": {"thinkingLevel": "extreme"}}}),
                "thinkingLevel must be",
            ),
            (
                json!({"contents": user, "toolConfig": {"functionCallingConfig": {"mode": "MODE"}}}),
                "unsupported function calling mode",
            ),
            (
                json!({"contents": [{"role": "assistant", "parts": [{"text": "Hi"}]}]}),
                "contents roles must be user or model",
            ),
            (
                json!({"contents": [{"role": "user", "parts": [{"text": "Hi"}, {"functionCall": {"name": "f"}}]}]}),
                UNSUPPORTED_PART,
            ),
            (
                json!({"contents": [{"role": "user", "parts": [{"text": "Hi"}, {"fileData": {"fileUri": "gs://x"}}]}]}),
                UNSUPPORTED_PART,
            ),
            (
                json!({"contents": [{"role": "model", "parts": [{"functionCall": {"name": "f", "args": 3}}]}]}),
                "functionCall.args must be a JSON object",
            ),
            (
                json!({"contents": [{"role": "user", "parts": [{"functionResponse": {"response": {"output": "x"}}}]}]}),
                "name must be a string",
            ),
            (
                json!({"contents": []}),
                "contents must hold at least one Content",
            ),
        ] {
            let error = chat_request("served", false, &request).unwrap_err();
            assert!(error.contains(expected), "{error:?} lacks {expected:?}");
        }
    }

    #[test]
    fn responses_raise_message_tool_calls_and_usage() {
        let completion = json!({
            "id": "chatcmpl-1",
            "choices": [{"index": 0, "message": {
                "role": "assistant",
                "reasoning_content": "Think",
                "content": null,
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": "{\"city\":\"Paris\"}"}}],
            }, "finish_reason": "tool_calls"}],
            "usage": usage(),
        });
        let response = Stream::response(
            "served",
            "chatcmpl-1",
            Reply { thoughts: true },
            &completion,
        );
        assert_eq!(
            response,
            json!({
                "modelVersion": "served",
                "responseId": "chatcmpl-1",
                "candidates": [{"content": {"role": "model", "parts": [
                    {"thought": true, "text": "Think"},
                    {"functionCall": {"name": "weather", "args": {"city": "Paris"}, "id": "call_1"}},
                ]}, "finishReason": "STOP", "index": 0}],
                "usageMetadata": {
                    "promptTokenCount": 10, "candidatesTokenCount": 5, "thoughtsTokenCount": 2,
                    "cachedContentTokenCount": 4, "totalTokenCount": 17,
                },
            })
        );
        let hidden = Stream::response("served", "chatcmpl-1", Reply::default(), &completion);
        assert_eq!(
            hidden["candidates"][0]["content"]["parts"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        let cut = Stream::response(
            "served",
            "x",
            Reply { thoughts: true },
            &json!({"choices": [{"message": {"role": "assistant", "content": "Par"}, "finish_reason": "length"}], "usage": usage()}),
        );
        assert_eq!(cut["candidates"][0]["finishReason"], "MAX_TOKENS");
        assert_eq!(
            cut["candidates"][0]["content"]["parts"],
            json!([{"text": "Par"}])
        );
    }

    #[test]
    fn stream_chunks_raise_text_thoughts_tools_finish_and_usage() {
        let mut stream = Stream::new("served", "chatcmpl-2", Reply { thoughts: true });
        let role = json!({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}], "usage": null});
        assert!(stream.push(&role).is_empty());
        let thought = stream.push(&json!({"choices": [{"index": 0, "delta": {"reasoning_content": "Think"}, "finish_reason": null}]}));
        assert_eq!(
            thought[0]["candidates"][0]["content"]["parts"],
            json!([{"thought": true, "text": "Think"}])
        );
        assert_eq!(thought[0]["modelVersion"], "served");
        assert_eq!(thought[0]["responseId"], "chatcmpl-2");
        assert!(thought[0]["candidates"][0].get("finishReason").is_none());
        let text = stream.push(
            &json!({"choices": [{"index": 0, "delta": {"content": "Hel"}, "finish_reason": null}]}),
        );
        assert_eq!(
            text[0]["candidates"][0]["content"]["parts"],
            json!([{"text": "Hel"}])
        );
        assert!(stream.push(&json!({"choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": null}]})).is_empty());
        for call in [
            json!({"index": 0, "id": "call_a", "type": "function", "function": {"name": "weather", "arguments": ""}}),
            json!({"index": 0, "function": {"arguments": "{\"city\":"}}),
            json!({"index": 0, "function": {"arguments": "\"Paris\"}"}}),
            json!({"index": 1, "id": "call_b", "type": "function", "function": {"name": "clock", "arguments": "{}"}}),
        ] {
            assert!(stream.push(&json!({"choices": [{"index": 0, "delta": {"tool_calls": [call]}, "finish_reason": null}]})).is_empty());
        }
        let finish = stream
            .push(&json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}));
        assert_eq!(
            finish,
            vec![json!({
                "modelVersion": "served", "responseId": "chatcmpl-2",
                "candidates": [{"content": {"role": "model", "parts": [
                    {"functionCall": {"name": "weather", "args": {"city": "Paris"}, "id": "call_a"}},
                    {"functionCall": {"name": "clock", "args": {}, "id": "call_b"}},
                ]}, "finishReason": "STOP", "index": 0}],
            })]
        );
        let billed = stream.push(&json!({"choices": [], "usage": usage()}));
        assert_eq!(
            billed,
            vec![json!({
                "modelVersion": "served", "responseId": "chatcmpl-2",
                "candidates": [{"content": {"role": "model", "parts": []}, "index": 0}],
                "usageMetadata": {
                    "promptTokenCount": 10, "candidatesTokenCount": 5, "thoughtsTokenCount": 2,
                    "cachedContentTokenCount": 4, "totalTokenCount": 17,
                },
            })]
        );
        assert!(stream.push(&Value::Null).is_empty());
        let mut hidden = Stream::new("served", "chatcmpl-3", Reply::default());
        let chunk = hidden.push(&json!({"choices": [{"index": 0, "delta": {"reasoning_content": "Think", "content": "Yes"}, "finish_reason": null}]}));
        assert_eq!(
            chunk[0]["candidates"][0]["content"]["parts"],
            json!([{"text": "Yes"}])
        );
    }
}
