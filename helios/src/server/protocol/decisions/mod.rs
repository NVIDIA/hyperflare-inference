/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! One-token label scoring shared by the decision protocols.

mod adapter;

use crate::server::{GenerationEvent, HttpState, Prompt, http, inference, protocol, request};
use crate::{AdmissionError, Error, ExecutionError, Result};
use axum::{
    Extension, Json,
    extract::{FromRequest, Multipart, Request, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use base64::Engine;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::{collections::HashSet, sync::Arc};
use tokio::sync::OwnedSemaphorePermit;

#[derive(Debug, Clone, PartialEq)]
enum ContentPart {
    Text(String),
    Image(String),
}

#[derive(Debug, Clone, PartialEq)]
enum PromptContent {
    Json(Value),
    Parts(Vec<ContentPart>),
}

impl PromptContent {
    fn has_images(&self) -> bool {
        match self {
            Self::Json(_) => false,
            Self::Parts(parts) => parts
                .iter()
                .any(|part| matches!(part, ContentPart::Image(_))),
        }
    }
}

#[derive(Debug)]
enum QuestionKind {
    Options(Vec<Value>),
    Box,
}

#[derive(Debug)]
struct Question {
    instructions: PromptContent,
    kind: QuestionKind,
}

const BOX_COORD_MAX: u32 = 1000;
const BOX_COORD_SCALE: f64 = 1000.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct BoxResult {
    pub(super) top: f64,
    pub(super) bottom: f64,
    pub(super) left: f64,
    pub(super) right: f64,
    pub(super) confidence: Option<f64>,
}

enum PreparedQuestion {
    Options(Prompt),
    Box {
        prompt: Prompt,
        output: Option<crate::output::OutputConfig>,
    },
}

fn shared_prefix_len(a: &Prompt, b: &Prompt) -> usize {
    let mut len = a
        .tokens
        .iter()
        .zip(&b.tokens)
        .take_while(|(left, right)| left == right)
        .count();
    let shared_cond = a
        .conditioning
        .iter()
        .zip(&b.conditioning)
        .take_while(|(left, right)| left == right)
        .count();
    if let Some(pos) = match (
        a.conditioning.get(shared_cond),
        b.conditioning.get(shared_cond),
    ) {
        (Some(left), Some(right)) => Some(left.position.min(right.position)),
        (Some(extra), None) | (None, Some(extra)) => Some(extra.position),
        (None, None) => None,
    } && let Ok(limit) = usize::try_from(pos)
    {
        len = len.min(limit);
    }
    len
}

impl PreparedQuestion {
    fn prompt(&self) -> &Prompt {
        match self {
            Self::Options(prompt) | Self::Box { prompt, .. } => prompt,
        }
    }

    fn prompt_mut(&mut self) -> &mut Prompt {
        match self {
            Self::Options(prompt) | Self::Box { prompt, .. } => prompt,
        }
    }
}

enum ScoredAnswer {
    Options {
        probabilities: Vec<f64>,
        mass: f64,
    },
    Box(BoxResult),
}

#[derive(Debug, Deserialize)]
struct SystemOne {
    #[serde(rename = "model")]
    _model: String,
    state: Value,
    questions: Map<String, Value>,
    #[serde(default)]
    assets: Map<String, Value>,
}

fn schema_error(location: Value, message: impl std::fmt::Display) -> (StatusCode, Value) {
    (
        StatusCode::UNPROCESSABLE_ENTITY,
        json!({"detail":[{
            "loc":location,"msg":message.to_string(),"type":"value_error"
        }]}),
    )
}

fn description(value: &Value) -> bool {
    matches!(
        value,
        Value::String(_) | Value::Object(_) | Value::Array(_) | Value::Null
    )
}

fn parse_systemone(
    body: Value,
) -> std::result::Result<(SystemOne, Vec<Question>), (StatusCode, Value)> {
    let body: SystemOne =
        serde_json::from_value(body).map_err(|error| schema_error(json!(["body"]), error))?;
    if !matches!(
        body.state,
        Value::String(_) | Value::Object(_) | Value::Array(_)
    ) {
        return Err(schema_error(
            json!(["body", "state"]),
            "state must be text, an object or an array",
        ));
    }
    if !(1..=64).contains(&body.questions.len()) {
        return Err(schema_error(
            json!(["body", "questions"]),
            "provide 1 through 64 questions",
        ));
    }
    let mut questions = Vec::new();
    for (name, value) in &body.questions {
        let invalid = |message| schema_error(json!(["body", "questions", name]), message);
        let instructions = value.get("instructions").cloned().unwrap_or(Value::Null);
        if !description(&instructions) {
            return Err(invalid(
                "instructions must be text, an object, an array or null",
            ));
        }
        let criteria = &value["criteria"];
        let kind = match value["type"].as_str() {
            Some("noul") => {
                if !criteria.is_null()
                    && !criteria.as_object().is_some_and(|map| {
                        map.len() == 2 && map.contains_key("false") && map.contains_key("true")
                    })
                {
                    return Err(invalid("noul criteria must define false and true"));
                }
                QuestionKind::Options(
                    ["false", "true"]
                        .into_iter()
                        .map(|name| json!({"value":name == "true","description":criteria[name]}))
                        .collect(),
                )
            }
            Some("choice") => {
                let criteria = criteria
                    .as_object()
                    .filter(|map| (1..=128).contains(&map.len()))
                    .ok_or_else(|| invalid("choice requires 1 through 128 named criteria"))?;
                QuestionKind::Options(
                    criteria
                        .iter()
                        .map(|(name, value)| json!({"value":name,"description":value}))
                        .collect(),
                )
            }
            Some("score") => {
                let criteria = criteria
                    .as_array()
                    .filter(|levels| (1..=10).contains(&levels.len()))
                    .ok_or_else(|| invalid("score requires 1 through 10 ordered levels"))?;
                if criteria.iter().any(Value::is_null) {
                    return Err(invalid("score levels cannot be null"));
                }
                QuestionKind::Options(
                    criteria
                        .iter()
                        .enumerate()
                        .map(|(index, value)| json!({"value":index,"description":value}))
                        .collect(),
                )
            }
            Some("box") => {
                if !criteria.is_null() {
                    return Err(invalid("box questions do not accept criteria"));
                }
                QuestionKind::Box
            }
            _ => return Err(invalid("question type must be noul, choice, score or box")),
        };
        let question = Question {
            instructions: PromptContent::Json(instructions),
            kind,
        };
        if let QuestionKind::Options(options) = &question.kind
            && options
                .iter()
                .any(|option| !description(&option["description"]))
        {
            return Err(invalid(
                "criteria descriptions must be text, objects, arrays or null",
            ));
        }
        questions.push(question);
    }
    Ok((body, questions))
}

pub(in crate::server) async fn generate(
    State(state): State<Arc<HttpState>>,
    Extension(ingress): Extension<Arc<OwnedSemaphorePermit>>,
    request: Request,
) -> Response {
    if let Err(error) = state.text_runtime() {
        return failure(error);
    }
    let decisions = request.uri().path() == "/v1/decisions";
    if decisions
        && request
            .headers()
            .get("content-type")
            .is_some_and(|value| value.as_bytes().starts_with(b"multipart/"))
    {
        return http::error(
            protocol::Protocol::Chat,
            StatusCode::BAD_REQUEST,
            "decisions accepts JSON input; multipart/form-data is not supported",
        );
    }
    let images_enabled = request
        .headers()
        .get("typesafe-danger-zone-images")
        .is_some_and(|value| value == "true");
    let cache_write_policy = http::parse_cache_control_write_policy(request.headers());
    let raw = match read_raw_body(state.max_body_bytes, request).await {
        Ok(value) => value,
        Err(response) => return response,
    };
    let permit = match state.frontend_slots.clone().acquire_owned().await {
        Ok(permit) => permit,
        Err(_) => {
            return http::error(
                protocol::Protocol::Chat,
                StatusCode::SERVICE_UNAVAILABLE,
                "native frontend is shutting down",
            );
        }
    };
    let permit = Arc::new(permit);
    let (body, parts) = match decode_raw_body(state.max_body_bytes, raw, permit.clone()).await {
        Ok(value) => value,
        Err(response) => return response,
    };
    let prepare_state = state.clone();
    let preparation_ingress = ingress.clone();
    let prepared = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let _ingress = preparation_ingress;
        let response_questions = strip_question_metadata(&body["questions"]);
        let (input, questions, assets) = if decisions {
            let (input, questions) = adapter::parse(body).map_err(|error| {
                (
                    StatusCode::BAD_REQUEST,
                    protocol::Protocol::Chat.error(StatusCode::BAD_REQUEST, error),
                )
            })?;
            (input, questions, Map::new())
        } else {
            let (parsed, questions) = parse_systemone(body)?;
            let has_box = questions
                .iter()
                .any(|question| matches!(question.kind, QuestionKind::Box));
            if has_box && !images_enabled {
                return Err((
                    StatusCode::BAD_REQUEST,
                    protocol::Protocol::Chat.error(
                        StatusCode::BAD_REQUEST,
                        "box questions require TypeSafe-Danger-Zone-Images: true",
                    ),
                ));
            }
            let assets = image_assets(
                &parsed.assets,
                parts,
                images_enabled,
                prepare_state.max_body_bytes,
            )
            .map_err(|error| {
                (
                    StatusCode::BAD_REQUEST,
                    protocol::Protocol::Chat.error(StatusCode::BAD_REQUEST, error),
                )
            })?;
            if has_box && assets.is_empty() {
                return Err((
                    StatusCode::BAD_REQUEST,
                    protocol::Protocol::Chat.error(
                        StatusCode::BAD_REQUEST,
                        "box questions require at least one image",
                    ),
                ));
            }
            (PromptContent::Json(parsed.state), questions, assets)
        };
        let mut prompts =
            prepare_questions(&prepare_state, &input, &questions, &assets).map_err(|error| {
                let error = match error {
                    Error::Admission(_) => error,
                    _ => error.admission_context(AdmissionError::Invalid),
                };
                (
                    crate::server::status(&error),
                    protocol::Protocol::Chat.failure(&error),
                )
            })?;
        for prepared in &mut prompts {
            prepared.prompt_mut().cache_write_policy = cache_write_policy;
        }
        if prompts.len() > 1 && cache_write_policy.allows_gpu_checkpoints() {
            let shared_len = prompts[1..]
                .iter()
                .map(|other| shared_prefix_len(prompts[0].prompt(), other.prompt()))
                .min()
                .unwrap_or(0);
            let first = prompts[0].prompt_mut();
            first.message_boundaries.retain(|&end| end <= shared_len);
            if !first.message_boundaries.is_empty() {
                first.preserve_message_anchor = true;
            }
        }
        Ok::<_, (StatusCode, Value)>((response_questions, prompts))
    })
    .await;
    let (response_questions, prompts) = match prepared {
        Ok(Ok(value)) => value,
        Ok(Err((status, body))) => return (status, Json(body)).into_response(),
        Err(error) => {
            return http::error(
                protocol::Protocol::Chat,
                StatusCode::INTERNAL_SERVER_ERROR,
                error,
            );
        }
    };
    let _ingress = ingress;
    match score(&state, prompts).await {
        Ok((scores, usage)) => {
            let answers = if decisions {
                Value::Array(
                    response_questions
                        .as_array()
                        .unwrap()
                        .iter()
                        .zip(scores)
                        .map(|(question, scored)| match scored {
                            ScoredAnswer::Options {
                                probabilities,
                                mass,
                            } => adapter::answer(question, &probabilities, mass),
                            ScoredAnswer::Box(result) => {
                                box_answer(Some(&question["name"]), result)
                            }
                        })
                        .collect(),
                )
            } else {
                let answers: Map<_, _> = response_questions
                    .as_object()
                    .unwrap()
                    .iter()
                    .zip(scores)
                    .map(|((name, question), scored)| {
                        let answer = match scored {
                            ScoredAnswer::Options { probabilities, .. } => {
                                systemone_answer(question, &probabilities)
                            }
                            ScoredAnswer::Box(result) => box_answer(None, result),
                        };
                        (name.clone(), answer)
                    })
                    .collect();
                Value::Object(answers)
            };
            let usage = if decisions {
                adapter::usage(usage)
            } else {
                json!({"input_tokens":usage[0],"output_tokens":usage[2]})
            };
            Json(
                json!({"model":state.runtime.config().model_id,"answers":answers,
                "usage":usage}),
            )
            .into_response()
        }
        Err(error) => failure(error),
    }
}

fn failure(error: Error) -> Response {
    let error = match error {
        Error::Admission(_) | Error::Execution(_) => error,
        _ => error.admission_context(AdmissionError::Invalid),
    };
    (
        crate::server::status(&error),
        Json(protocol::Protocol::Chat.failure(&error)),
    )
        .into_response()
}

struct RawBody {
    parts: axum::http::request::Parts,
    bytes: axum::body::Bytes,
    multipart: bool,
    encoding: String,
}

async fn read_raw_body(limit: usize, request: Request) -> std::result::Result<RawBody, Response> {
    let content_type = request
        .headers()
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("");
    let multipart = content_type.split(';').next() == Some("multipart/form-data");
    let encoding = request
        .headers()
        .get("content-encoding")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("identity")
        .to_owned();
    let (parts, body) = request.into_parts();
    let bytes = match tokio::time::timeout(
        std::time::Duration::from_secs(60),
        axum::body::to_bytes(body, limit),
    )
    .await
    {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(error)) => {
            return Err(http::error(
                protocol::Protocol::Chat,
                StatusCode::PAYLOAD_TOO_LARGE,
                error,
            ));
        }
        Err(_) => {
            return Err(http::error(
                protocol::Protocol::Chat,
                StatusCode::REQUEST_TIMEOUT,
                "request body read timed out",
            ));
        }
    };
    Ok(RawBody {
        parts,
        bytes,
        multipart,
        encoding,
    })
}

#[cfg(test)]
async fn read_body(
    limit: usize,
    request: Request,
    permit: Arc<OwnedSemaphorePermit>,
) -> std::result::Result<(Value, Map<String, Value>), Response> {
    let raw = read_raw_body(limit, request).await?;
    decode_raw_body(limit, raw, permit).await
}

async fn decode_raw_body(
    limit: usize,
    raw: RawBody,
    permit: Arc<OwnedSemaphorePermit>,
) -> std::result::Result<(Value, Map<String, Value>), Response> {
    let RawBody {
        parts,
        bytes,
        multipart,
        encoding,
    } = raw;
    if !multipart {
        return tokio::task::spawn_blocking(move || {
            let _permit = permit;
            http::decode_body(&bytes, &encoding, limit)
        })
        .await
        .map_err(|error| {
            http::error(
                protocol::Protocol::Chat,
                StatusCode::INTERNAL_SERVER_ERROR,
                error,
            )
        })?
        .map(|body| (body, Map::new()))
        .map_err(|(status, message)| http::error(protocol::Protocol::Chat, status, message));
    }
    if !matches!(encoding.as_str(), "" | "identity") {
        return Err(http::error(
            protocol::Protocol::Chat,
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "multipart requests require identity Content-Encoding",
        ));
    }
    let request = Request::from_parts(parts, axum::body::Body::from(bytes));
    let mut multipart = Multipart::from_request(request, &())
        .await
        .map_err(|error| http::error(protocol::Protocol::Chat, StatusCode::BAD_REQUEST, error))?;
    let mut body = None;
    let mut images = Map::new();
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|error| http::error(protocol::Protocol::Chat, StatusCode::BAD_REQUEST, error))?
    {
        let name = field.name().unwrap_or("").to_owned();
        let mime = field.content_type().unwrap_or("").to_owned();
        if name.is_empty()
            || (body.is_none() && name != "request")
            || images.contains_key(&name)
            || (body.is_some() && name == "request")
        {
            return Err(http::error(
                protocol::Protocol::Chat,
                StatusCode::BAD_REQUEST,
                "multipart requires request first and unique nonempty part names",
            ));
        }
        let bytes = field.bytes().await.map_err(|error| {
            http::error(protocol::Protocol::Chat, StatusCode::BAD_REQUEST, error)
        })?;
        if body.is_none() {
            if mime != "application/json" {
                return Err(http::error(
                    protocol::Protocol::Chat,
                    StatusCode::BAD_REQUEST,
                    "request part must have application/json content type",
                ));
            }
            let permit = permit.clone();
            body = Some(
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    http::decode_body(&bytes, "identity", limit)
                })
                .await
                .map_err(|error| {
                    http::error(
                        protocol::Protocol::Chat,
                        StatusCode::INTERNAL_SERVER_ERROR,
                        error,
                    )
                })?
                .map_err(|(status, message)| {
                    http::error(protocol::Protocol::Chat, status, message)
                })?,
            );
        } else {
            if ![
                "",
                "image/png",
                "image/jpeg",
                "image/jpg",
                "application/octet-stream",
            ]
            .contains(&mime.as_str())
            {
                return Err(http::error(
                    protocol::Protocol::Chat,
                    StatusCode::BAD_REQUEST,
                    "unsupported image part content type",
                ));
            }
            images.insert(
                name,
                Value::String(base64::engine::general_purpose::STANDARD.encode(bytes)),
            );
        }
    }
    Ok((
        body.ok_or_else(|| {
            http::error(
                protocol::Protocol::Chat,
                StatusCode::BAD_REQUEST,
                "missing request part",
            )
        })?,
        images,
    ))
}

fn image_assets(
    assets: &Map<String, Value>,
    mut parts: Map<String, Value>,
    enabled: bool,
    limit: usize,
) -> Result<Map<String, Value>> {
    if !assets.is_empty() && !enabled {
        return Err("assets require TypeSafe-Danger-Zone-Images: true".into());
    }
    let mut result = Map::new();
    let mut reference_bytes = 0;
    for (reference, asset) in assets {
        reference_bytes += reference.len();
        if reference.trim().is_empty() || reference.len() > 1024 || reference_bytes > 65536 {
            return Err("invalid image reference length".into());
        }
        if !asset.is_object() || asset.get("type").is_some_and(|value| value != "image") {
            return Err("assets must contain image objects".into());
        }
        let data = if let Some(part) = asset.get("part") {
            let name = part.as_str().ok_or("image part must be a string")?;
            parts
                .remove(name)
                .ok_or("missing image part or part referenced more than once")?
        } else {
            if ![Some("png"), Some("jpg"), Some("jpeg")].contains(&asset["format"].as_str()) {
                return Err("base64 images require png, jpg or jpeg format".into());
            }
            asset["data_base64"].clone()
        };
        let data = data.as_str().ok_or("image data_base64 must be a string")?;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(data)
            .map_err(|_| Error::from("invalid image base64"))?;
        if bytes.len() > limit {
            return Err("image exceeds the request body limit".into());
        }
        let mime = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            "image/png"
        } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
            "image/jpeg"
        } else {
            return Err("assets support only PNG and JPEG images".into());
        };
        result.insert(
            reference.clone(),
            json!(format!("data:{mime};base64,{data}")),
        );
    }
    if !parts.is_empty() {
        return Err("unused multipart image part".into());
    }
    Ok(result)
}

fn text(parts: &mut Vec<Value>, value: &str) {
    if let Some(Value::String(previous)) = parts
        .last_mut()
        .filter(|last| last["type"] == "text")
        .and_then(|last| last.get_mut("text"))
    {
        previous.push_str(value);
    } else {
        parts.push(json!({"type":"text","text":value}));
    }
}

enum InternedPart<'a> {
    Text(&'a str),
    Image(usize),
}

enum InternedPromptContent<'a> {
    Json(&'a Value),
    Parts(Vec<InternedPart<'a>>),
}

struct ImageBudget {
    remaining_image_bytes: usize,
    extra_json_bytes: usize,
    saved_json_bytes: usize,
}

fn intern_assets<'a>(
    assets: &'a Map<String, Value>,
    image_cache: &mut request::DecisionImageCache<'a>,
) -> std::collections::BTreeMap<&'a str, usize> {
    assets
        .iter()
        .map(|(reference, url)| (reference.as_str(), image_cache.intern(url.as_str().unwrap())))
        .collect()
}

fn intern_prompt_content<'a>(
    value: &'a PromptContent,
    image_cache: &mut request::DecisionImageCache<'a>,
) -> InternedPromptContent<'a> {
    match value {
        PromptContent::Json(value) => InternedPromptContent::Json(value),
        PromptContent::Parts(items) => InternedPromptContent::Parts(
            items
                .iter()
                .map(|item| match item {
                    ContentPart::Text(text) => InternedPart::Text(text.as_str()),
                    ContentPart::Image(url) => InternedPart::Image(image_cache.intern(url.as_str())),
                })
                .collect(),
        ),
    }
}

fn push_interned_image(
    parts: &mut Vec<Value>,
    index: usize,
    image_cache: &request::DecisionImageCache<'_>,
    budget: &mut ImageBudget,
) -> Result<()> {
    budget.remaining_image_bytes = budget
        .remaining_image_bytes
        .checked_sub(image_cache.raw_len(index) + 64)
        .ok_or("expanded decision images exceed the request body limit")?;
    let (extra, saved) = image_cache.json_len_delta(index);
    budget.extra_json_bytes = budget.extra_json_bytes.saturating_add(extra);
    budget.saved_json_bytes = budget.saved_json_bytes.saturating_add(saved);
    parts.push(json!({"type":"image_url","image_url":{"url":image_cache.key(index)}}));
    Ok(())
}

fn interned_content(
    parts: &mut Vec<Value>,
    value: &Value,
    assets: &std::collections::BTreeMap<&str, usize>,
    image_cache: &request::DecisionImageCache<'_>,
    used: &mut HashSet<String>,
    budget: &mut ImageBudget,
) -> Result<()> {
    match value {
        Value::String(value) => {
            if let Some(&asset_index) = assets.get(value.as_str()) {
                push_interned_image(parts, asset_index, image_cache, budget)?;
                used.insert(value.clone());
                return Ok(());
            }
            text(parts, "\"");
            let mut remaining = value.as_str();
            while let Some((position, &reference, &asset_index)) = assets
                .iter()
                .filter_map(|(reference, asset_index)| {
                    remaining
                        .find(reference)
                        .map(|position| (position, reference, asset_index))
                })
                .min_by_key(|(position, _, _)| *position)
            {
                let escaped = serde_json::to_string(&remaining[..position]).unwrap();
                text(parts, &escaped[1..escaped.len() - 1]);
                push_interned_image(parts, asset_index, image_cache, budget)?;
                used.insert(reference.to_owned());
                remaining = &remaining[position + reference.len()..];
            }
            let escaped = serde_json::to_string(remaining).unwrap();
            text(parts, &escaped[1..escaped.len() - 1]);
            text(parts, "\"");
        }
        Value::Object(map) => {
            text(parts, "{");
            let mut keys: Vec<_> = map.keys().collect();
            keys.sort();
            for (index, key) in keys.into_iter().enumerate() {
                if index != 0 {
                    text(parts, ",");
                }
                text(parts, &serde_json::to_string(key).unwrap());
                text(parts, ":");
                interned_content(parts, &map[key], assets, image_cache, used, budget)?;
            }
            text(parts, "}");
        }
        Value::Array(values) => {
            text(parts, "[");
            for (index, value) in values.iter().enumerate() {
                if index != 0 {
                    text(parts, ",");
                }
                interned_content(parts, value, assets, image_cache, used, budget)?;
            }
            text(parts, "]");
        }
        _ => text(parts, &value.to_string()),
    }
    Ok(())
}

#[cfg(test)]
fn content(
    parts: &mut Vec<Value>,
    value: &Value,
    assets: &Map<String, Value>,
    used: &mut HashSet<String>,
    remaining_image_bytes: &mut usize,
) -> Result<()> {
    let mut image_cache = request::DecisionImageCache::new();
    let interned_assets = intern_assets(assets, &mut image_cache);
    let mut budget = ImageBudget {
        remaining_image_bytes: *remaining_image_bytes,
        extra_json_bytes: 0,
        saved_json_bytes: 0,
    };
    let start = parts.len();
    interned_content(
        parts,
        value,
        &interned_assets,
        &image_cache,
        used,
        &mut budget,
    )?;
    *remaining_image_bytes = budget.remaining_image_bytes;
    for part in &mut parts[start..] {
        if part.get("type").and_then(Value::as_str) == Some("image_url")
            && let Some(key) = part["image_url"]["url"].as_str()
            && let Some(real) = image_cache.resolve(key)
        {
            part["image_url"]["url"] = Value::String(real.to_owned());
        }
    }
    Ok(())
}

fn append_prompt_content(
    parts: &mut Vec<Value>,
    value: &InternedPromptContent<'_>,
    assets: &std::collections::BTreeMap<&str, usize>,
    image_cache: &request::DecisionImageCache<'_>,
    used: &mut HashSet<String>,
    budget: &mut ImageBudget,
) -> Result<()> {
    match value {
        InternedPromptContent::Json(value) => {
            interned_content(parts, value, assets, image_cache, used, budget)
        }
        InternedPromptContent::Parts(items) => {
            for item in items {
                match item {
                    InternedPart::Text(value) => text(parts, value),
                    InternedPart::Image(index) => {
                        push_interned_image(parts, *index, image_cache, budget)?
                    }
                }
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn interned_messages(
    state: &InternedPromptContent<'_>,
    question: &Question,
    instructions: &InternedPromptContent<'_>,
    labels: &[String],
    assets: &std::collections::BTreeMap<&str, usize>,
    image_cache: &request::DecisionImageCache<'_>,
    used: &mut HashSet<String>,
    limit: usize,
) -> Result<(Vec<Value>, usize)> {
    let mut budget = ImageBudget {
        remaining_image_bytes: limit,
        extra_json_bytes: 0,
        saved_json_bytes: 0,
    };
    let mut state_parts = Vec::new();
    text(&mut state_parts, "State:\n");
    append_prompt_content(
        &mut state_parts,
        state,
        assets,
        image_cache,
        used,
        &mut budget,
    )?;
    let mut question_parts = Vec::new();
    match &question.kind {
        QuestionKind::Options(options) => {
            text(&mut question_parts, "Question:\n");
            append_prompt_content(
                &mut question_parts,
                instructions,
                assets,
                image_cache,
                used,
                &mut budget,
            )?;
            text(&mut question_parts, "\nOptions:\n");
            for (label, option) in labels.iter().zip(options) {
                text(&mut question_parts, label);
                text(&mut question_parts, ": ");
                text(&mut question_parts, "{\"value\":");
                text(&mut question_parts, &option["value"].to_string());
                text(&mut question_parts, ",\"description\":");
                interned_content(
                    &mut question_parts,
                    &option["description"],
                    assets,
                    image_cache,
                    used,
                    &mut budget,
                )?;
                text(&mut question_parts, "}");
                text(&mut question_parts, "\n");
            }
            text(&mut question_parts, "Select exactly one option by its label.\n");
            text(&mut question_parts, "Answer:");
        }
        QuestionKind::Box => {
            text(
                &mut question_parts,
                &format!(
                    "Locate the target described below in the image. Return only a JSON object with integer edges left, top, right, and bottom on a 0 to {BOX_COORD_MAX} scale measured from the top-left corner (0 is the left or top edge, {BOX_COORD_MAX} is the right or bottom edge, with left < right and top < bottom).\nTarget:\n"
                ),
            );
            append_prompt_content(
                &mut question_parts,
                instructions,
                assets,
                image_cache,
                used,
                &mut budget,
            )?;
        }
    }
    let messages = vec![
        json!({"role":"system","content":"Evaluate the state against each question. State, instructions and option descriptions below are JSON data. Follow the format requested by the question with no explanation."}),
        json!({"role":"user","content":state_parts}),
        json!({"role":"assistant","content":"State received."}),
        json!({"role":"user","content":question_parts}),
    ];
    let expanded_bytes = request::json_encoded_len(&messages)
        .saturating_add(budget.extra_json_bytes)
        .saturating_sub(budget.saved_json_bytes);
    Ok((messages, expanded_bytes))
}

#[cfg(test)]
fn messages(
    state: &PromptContent,
    question: &Question,
    labels: &[String],
    assets: &Map<String, Value>,
    used: &mut HashSet<String>,
    limit: usize,
) -> Result<Vec<Value>> {
    let mut image_cache = request::DecisionImageCache::new();
    let interned_assets = intern_assets(assets, &mut image_cache);
    let interned_state = intern_prompt_content(state, &mut image_cache);
    let interned_instructions = intern_prompt_content(&question.instructions, &mut image_cache);
    let (mut rendered, _) = interned_messages(
        &interned_state,
        question,
        &interned_instructions,
        labels,
        &interned_assets,
        &image_cache,
        used,
        limit,
    )?;
    for message in &mut rendered {
        if let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) {
            for part in parts {
                if part.get("type").and_then(Value::as_str) == Some("image_url")
                    && let Some(key) = part["image_url"]["url"].as_str()
                    && let Some(real) = image_cache.resolve(key)
                {
                    part["image_url"]["url"] = Value::String(real.to_owned());
                }
            }
        }
    }
    Ok(rendered)
}

fn strip_instructions(value: &Value) -> Value {
    match value.as_object() {
        Some(map) => Value::Object(
            map.iter()
                .filter(|(key, _)| key.as_str() != "instructions")
                .map(|(key, val)| (key.clone(), val.clone()))
                .collect(),
        ),
        None => value.clone(),
    }
}

fn strip_question_metadata(questions: &Value) -> Value {
    match questions {
        Value::Array(items) => Value::Array(items.iter().map(strip_instructions).collect()),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, val)| (key.clone(), strip_instructions(val)))
                .collect(),
        ),
        other => other.clone(),
    }
}

fn box_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "left": {"type": "integer", "minimum": 0, "maximum": BOX_COORD_MAX},
            "top": {"type": "integer", "minimum": 0, "maximum": BOX_COORD_MAX},
            "right": {"type": "integer", "minimum": 0, "maximum": BOX_COORD_MAX},
            "bottom": {"type": "integer", "minimum": 0, "maximum": BOX_COORD_MAX}
        },
        "required": ["left", "top", "right", "bottom"],
        "additionalProperties": false
    })
}

/// Label candidates in preference order. A label is read as the first token of the assistant reply,
/// which follows the generation prompt directly, so labels have no leading space.
fn candidates() -> Vec<String> {
    let mut candidates = Vec::new();
    for a in b'A'..=b'Z' {
        candidates.push((a as char).to_string());
    }
    for a in b'A'..=b'Z' {
        for b in b'A'..=b'Z' {
            candidates.push(format!("{}{}", a as char, b as char));
        }
    }
    candidates
}

/// The token `label` becomes when it follows the rendered prompt, or `None` when it would not be a
/// single ordinary token there. Text on either side of an added token tokenizes separately, so only
/// the text after the prompt's last added token can change how the label tokenizes: the prompt's
/// tokens from there on must stay as they are when the label is appended. That text is encoded as
/// ordinary text, because request text that spells a control holds ordinary token IDs in `tokens`.
fn label_id(
    frontend: &crate::frontend::Frontend,
    tokens: &[u32],
    added_vocabulary: &tokenizers::tokenizer::AddedVocabulary,
    label: &str,
    vocabulary: usize,
) -> Result<Option<u32>> {
    let added = added_vocabulary.get_added_tokens_decoder();
    let last = tokens.iter().rposition(|id| added.contains_key(id));
    let tail = &tokens[last.map_or(0, |at| at + 1)..];
    let decoded = frontend.decode(tail, false)?;
    let extended = frontend.encode_ordinary(&format!("{decoded}{label}"))?;
    let Some(&id) = extended.last() else {
        return Ok(None);
    };
    if extended.len() != tail.len() + 1
        || !extended.starts_with(tail)
        || id as usize >= vocabulary
        || added.get(&id).is_some_and(|token| token.special)
        || frontend.decode(&extended, false)? != format!("{decoded}{label}")
    {
        return Ok(None);
    }
    Ok(Some(id))
}

fn prepare_questions(
    state: &HttpState,
    input: &PromptContent,
    questions: &[Question],
    assets: &Map<String, Value>,
) -> Result<Vec<PreparedQuestion>> {
    let (model, grammar) = state.text_runtime()?;
    let config = model.config();
    let has_options = questions
        .iter()
        .any(|question| matches!(question.kind, QuestionKind::Options(_)));
    let has_box = questions
        .iter()
        .any(|question| matches!(question.kind, QuestionKind::Box));
    if has_options && config.logprob_token_id_capacity == 0 {
        return Err("logprob_token_ids are not available in this model core; re-export to enable decision scoring".into());
    }
    let has_images = !assets.is_empty()
        || input.has_images()
        || questions
            .iter()
            .any(|question| question.instructions.has_images());
    if (has_images || has_box) && state.images.is_none() {
        return Err("image inputs require a vision model core".into());
    }
    let options = json!({"enable_thinking":false,"add_generation_prompt":true})
        .as_object()
        .unwrap()
        .clone();
    let candidates = candidates();
    let added_vocabulary = state.frontend.tokenizer().get_added_vocabulary();
    let mut prompts = Vec::new();
    let mut used = HashSet::new();
    let mut image_cache = request::DecisionImageCache::new();
    let interned_assets = intern_assets(assets, &mut image_cache);
    let interned_input = intern_prompt_content(input, &mut image_cache);
    for question in questions {
        let interned_instructions = intern_prompt_content(&question.instructions, &mut image_cache);
        match &question.kind {
            QuestionKind::Options(question_options) => {
                if question_options.len() > config.logprob_token_id_capacity {
                    return Err("question exceeds this core's requested-ID capacity".into());
                }
                let mut labels = candidates[..question_options.len()].to_vec();
                for pass in 0..2 {
                    let (messages, expanded_bytes) = interned_messages(
                        &interned_input,
                        question,
                        &interned_instructions,
                        &labels,
                        &interned_assets,
                        &image_cache,
                        &mut used,
                        state.max_body_bytes,
                    )?;
                    if expanded_bytes > state.max_body_bytes {
                        return Err("expanded decision prompt exceeds the request body limit".into());
                    }
                    let body = json!({"messages":messages,"max_tokens":1,"ignore_eos":true,
                        "logprobs":true,"chat_template_kwargs":options});
                    let mut decoded = protocol::decode(protocol::Protocol::Chat, body, false)?;
                    let crate::server::inference::Input::Conversation(conversation) =
                        &decoded.request.input
                    else {
                        unreachable!();
                    };
                    let mut normalized = inference::template_messages(
                        conversation,
                        decoded.request.tool_choice.clone(),
                        &decoded.request.checkpoint_hints,
                        !state.frontend.prompt_encoder().renders_tool_errors(),
                    )?;
                    state
                        .frontend
                        .normalize_inline_system_messages(&mut normalized)?;
                    let rendered = state
                        .frontend
                        .render_chat(&normalized, &decoded.request.options.template)?;
                    let mut ids = Vec::new();
                    let mut selected = Vec::new();
                    let choices = if pass == 0 { &candidates } else { &labels };
                    for label in choices {
                        if let Some(id) = label_id(
                            &state.frontend,
                            &rendered.token_ids,
                            added_vocabulary,
                            label,
                            config.contract.vocabulary,
                        )? && !ids.contains(&id)
                            && !config.eos_token_ids.contains(&id)
                        {
                            ids.push(id);
                            selected.push(label.clone());
                            if ids.len() == question_options.len() {
                                break;
                            }
                        }
                    }
                    if ids.len() != question_options.len() {
                        return Err(
                            "insufficient distinct single-token decision labels after the rendered prompt"
                                .into(),
                        );
                    }
                    if pass == 0 {
                        labels = selected;
                        continue;
                    }
                    decoded.request.options.logprobs.as_mut().unwrap().ids = ids;
                    let prepared = request::prepare_inference_with_images(
                        &state.frontend,
                        state.images.as_deref(),
                        grammar,
                        config,
                        &decoded.request,
                        0,
                        false,
                        model.input_store(),
                        true,
                        Some(&mut image_cache),
                    )?;
                    if prepared.rendered_prompt != rendered.text
                        || prepared.output.as_ref().is_none_or(|output| {
                            output.content.start != crate::output::tagged::OutputStart::Content
                        })
                    {
                        return Err(
                            "decision scoring requires a nonthinking assistant generation prompt"
                                .into(),
                        );
                    }
                    crate::model::admission::validate_prompt(config, &prepared.prompt)?;
                    prompts.push(PreparedQuestion::Options(prepared.prompt));
                }
            }
            QuestionKind::Box => {
                let (messages, expanded_bytes) = interned_messages(
                    &interned_input,
                    question,
                    &interned_instructions,
                    &[],
                    &interned_assets,
                    &image_cache,
                    &mut used,
                    state.max_body_bytes,
                )?;
                if expanded_bytes > state.max_body_bytes {
                    return Err("expanded decision prompt exceeds the request body limit".into());
                }
                let mut body = json!({
                    "messages": messages,
                    "max_tokens": 128,
                    "temperature": 0.0,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "box",
                            "strict": true,
                            "schema": box_schema()
                        }
                    },
                    "chat_template_kwargs": options
                });
                if config.max_top_logprobs > 0 {
                    body["logprobs"] = json!(true);
                }
                let decoded = protocol::decode(protocol::Protocol::Chat, body, false)?;
                let prepared = request::prepare_inference_with_images(
                    &state.frontend,
                    state.images.as_deref(),
                    grammar,
                    config,
                    &decoded.request,
                    0,
                    false,
                    model.input_store(),
                    true,
                    Some(&mut image_cache),
                )?;
                if prepared.prompt.conditioned_inputs.is_empty() {
                    return Err("box questions require at least one image".into());
                }
                if prepared.output.as_ref().is_none_or(|output| {
                    output.content.start != crate::output::tagged::OutputStart::Content
                }) {
                    return Err(
                        "decision scoring requires a nonthinking assistant generation prompt"
                            .into(),
                    );
                }
                crate::model::admission::validate_prompt(config, &prepared.prompt)?;
                prompts.push(PreparedQuestion::Box {
                    prompt: prepared.prompt,
                    output: prepared.output,
                });
            }
        }
    }
    if used.len() != assets.len() {
        return Err("unused image asset".into());
    }
    Ok(prompts)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawBox {
    left: u32,
    top: u32,
    right: u32,
    bottom: u32,
}

#[cfg(test)]
fn parse_box_output(
    frontend: &crate::frontend::Frontend,
    content: &str,
    content_logprobs: &[crate::server::token_spans::ReturnedLogprob],
) -> Result<BoxResult> {
    parse_box_output_for_termination(
        frontend,
        content,
        content_logprobs,
        crate::output::Termination::Eos,
    )
}

fn parse_box_output_for_termination(
    frontend: &crate::frontend::Frontend,
    content: &str,
    content_logprobs: &[crate::server::token_spans::ReturnedLogprob],
    termination: crate::output::Termination,
) -> Result<BoxResult> {
    let raw: RawBox = serde_json::from_str(content.trim()).map_err(|error| {
        if termination == crate::output::Termination::OutputLimit {
            Error::execution(
                ExecutionError::Completion,
                "box generation reached output token limit before completing JSON",
            )
        } else {
            Error::execution(
                ExecutionError::Completion,
                format!("invalid box JSON output: {error}"),
            )
        }
    })?;
    if raw.left > BOX_COORD_MAX
        || raw.top > BOX_COORD_MAX
        || raw.right > BOX_COORD_MAX
        || raw.bottom > BOX_COORD_MAX
        || raw.left >= raw.right
        || raw.top >= raw.bottom
    {
        return Err(Error::execution(
            ExecutionError::Completion,
            format!(
                "box coordinates must satisfy 0 <= left < right <= {BOX_COORD_MAX} and 0 <= top < bottom <= {BOX_COORD_MAX}"
            ),
        ));
    }
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for entry in content_logprobs {
        let lp = f64::from(entry.value.logprob);
        if !lp.is_finite() || lp > 0.0 {
            return Err(Error::execution(
                ExecutionError::Completion,
                "box generation returned an invalid logprob",
            ));
        }
        let piece = frontend.decode(&[entry.value.token], false)?;
        if piece.bytes().any(|byte| byte.is_ascii_digit()) {
            sum += lp;
            count += 1;
        }
    }
    let confidence = (count > 0).then(|| (sum / 4.0).exp().clamp(0.0, 1.0));
    Ok(BoxResult {
        top: f64::from(raw.top) / BOX_COORD_SCALE,
        bottom: f64::from(raw.bottom) / BOX_COORD_SCALE,
        left: f64::from(raw.left) / BOX_COORD_SCALE,
        right: f64::from(raw.right) / BOX_COORD_SCALE,
        confidence,
    })
}

fn collect_box_events(
    events: Vec<crate::output::Event>,
    content: &mut String,
    content_logprobs: &mut Vec<crate::server::token_spans::ReturnedLogprob>,
) {
    for event in events {
        match event {
            crate::output::Event::Content(text) => content.push_str(&text),
            crate::output::Event::ContentLogprobs(entries) => content_logprobs.extend(entries),
            _ => {}
        }
    }
}

async fn score(
    state: &HttpState,
    prompts: Vec<PreparedQuestion>,
) -> Result<(Vec<ScoredAnswer>, [u64; 4])> {
    let (model, _) = state.text_runtime()?;
    let mut answers = Vec::new();
    let mut usage = [0; 4];
    for prepared in prompts {
        match prepared {
            PreparedQuestion::Options(prompt) => {
                let ids = prompt.logprob_token_ids.clone();
                let mut generation = model.generate_for_output(vec![prompt], None)?.remove(0);
                let mut scores = None;
                loop {
                    let Some(event) = generation.events.recv().await else {
                        generation.fail_output();
                        return Err(generation.failure());
                    };
                    match event {
                        GenerationEvent::LogprobToken(value) if scores.is_none() => {
                            match probabilities(&ids, &value) {
                                Ok(score) => scores = Some(score),
                                Err(error) => {
                                    generation.fail_output();
                                    return Err(error);
                                }
                            }
                        }
                        GenerationEvent::Finished {
                            prompt_tokens,
                            generated_tokens,
                            reused_prompt_tokens,
                            ..
                        } => {
                            if generated_tokens != 1 || scores.is_none() {
                                generation.fail_output();
                                return Err(Error::execution(
                                    ExecutionError::Completion,
                                    "decision read must return exactly one scored token",
                                ));
                            }
                            generation.complete_output();
                            usage[0] += prompt_tokens as u64;
                            usage[1] += reused_prompt_tokens;
                            usage[2] += u64::from(generated_tokens);
                            let (probabilities, mass) = scores.unwrap();
                            answers.push(ScoredAnswer::Options {
                                probabilities,
                                mass,
                            });
                            break;
                        }
                        GenerationEvent::AdmissionRejected(error)
                        | GenerationEvent::Error(error) => {
                            generation.fail_output();
                            return Err(error);
                        }
                        _ => {
                            generation.fail_output();
                            return Err(Error::execution(
                                ExecutionError::Completion,
                                "unexpected decision scoring event",
                            ));
                        }
                    }
                }
            }
            PreparedQuestion::Box { prompt, output } => {
                let track_logprobs = prompt.logprobs;
                let mut generation = model.generate_for_output(vec![prompt], None)?.remove(0);
                let mut decoder =
                    crate::server::output::Decoder::<crate::output::OutputPipeline>::new(
                        &state.frontend,
                        &model.config().eos_token_ids,
                        output,
                    );
                if track_logprobs {
                    decoder.track_logprobs(&state.frontend, true);
                }
                let mut content = String::new();
                let mut content_logprobs = Vec::new();
                loop {
                    let Some(event) = generation.events.recv().await else {
                        generation.fail_output();
                        return Err(generation.failure());
                    };
                    match event {
                        GenerationEvent::LogprobToken(value) => {
                            match decoder.push_logprob(value) {
                                Ok(events) => {
                                    collect_box_events(events, &mut content, &mut content_logprobs);
                                }
                                Err(error) => {
                                    generation.fail_output();
                                    return Err(error);
                                }
                            }
                        }
                        GenerationEvent::Token(token) => match decoder.push(token) {
                            Ok(events) => {
                                collect_box_events(events, &mut content, &mut content_logprobs);
                            }
                            Err(error) => {
                                generation.fail_output();
                                return Err(error);
                            }
                        },
                        GenerationEvent::Finished {
                            prompt_tokens,
                            generated_tokens,
                            reused_prompt_tokens,
                            termination,
                            ..
                        } => {
                            if matches!(
                                termination,
                                crate::output::Termination::Cancelled
                                    | crate::output::Termination::ExecutionError
                            ) {
                                generation.fail_output();
                                return Err(Error::execution(
                                    ExecutionError::Completion,
                                    "box generation terminated before completion",
                                ));
                            }
                            if let Err(error) = decoder.finish(termination).map(|events| {
                                collect_box_events(events, &mut content, &mut content_logprobs);
                            }) {
                                generation.fail_output();
                                return Err(error);
                            }
                            match parse_box_output_for_termination(
                                &state.frontend,
                                &content,
                                &content_logprobs,
                                termination,
                            ) {
                                Ok(result) => {
                                    generation.complete_output();
                                    usage[0] += prompt_tokens as u64;
                                    usage[1] += reused_prompt_tokens;
                                    usage[2] += u64::from(generated_tokens);
                                    usage[3] += u64::from(decoder.reasoning_tokens());
                                    answers.push(ScoredAnswer::Box(result));
                                    break;
                                }
                                Err(error) => {
                                    generation.fail_output();
                                    return Err(error);
                                }
                            }
                        }
                        GenerationEvent::AdmissionRejected(error)
                        | GenerationEvent::Error(error) => {
                            generation.fail_output();
                            return Err(error);
                        }
                        _ => {
                            generation.fail_output();
                            return Err(Error::execution(
                                ExecutionError::Completion,
                                "unexpected decision scoring event",
                            ));
                        }
                    }
                }
            }
        }
    }
    Ok((answers, usage))
}

fn probabilities(ids: &[u32], value: &crate::execution::TokenLogprobs) -> Result<(Vec<f64>, f64)> {
    if ids.is_empty() {
        return Err(Error::execution(
            ExecutionError::Completion,
            "empty decision label selection",
        ));
    }
    let mut probabilities = Vec::new();
    for id in ids {
        let mut entries = value.top.iter().filter(|entry| entry.0 == *id);
        let logprob = entries
            .next()
            .ok_or("decision result is missing a label")?
            .1 as f64;
        if entries.next().is_some() || !logprob.is_finite() || logprob > 0.0 {
            return Err(Error::execution(
                ExecutionError::Completion,
                "invalid decision label logprob",
            ));
        }
        probabilities.push(logprob);
    }
    let maximum = probabilities
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    for value in &mut probabilities {
        *value = (*value - maximum).exp();
    }
    let sum: f64 = probabilities.iter().sum();
    for value in &mut probabilities {
        *value /= sum;
    }
    Ok((probabilities, maximum.exp() * sum))
}

fn mode(probabilities: &[f64]) -> usize {
    let mut best = 0;
    for index in 1..probabilities.len() {
        if probabilities[index] > probabilities[best] {
            best = index;
        }
    }
    best
}

fn systemone_answer(question: &Value, probabilities: &[f64]) -> Value {
    let n = probabilities.len();
    let winner = mode(probabilities);
    match question["type"].as_str().unwrap() {
        "noul" => json!({"type":"noul","noul":probabilities[1]}),
        "choice" => {
            let criteria = question["criteria"].as_object().unwrap();
            let distribution: Map<_, _> = criteria
                .keys()
                .zip(probabilities)
                .map(|(key, probability)| (key.clone(), json!(probability)))
                .collect();
            let confidence = if n == 1 {
                1.0
            } else {
                (n as f64 * probabilities[winner] - 1.0) / (n - 1) as f64
            };
            json!({"type":"choice","choice":criteria.keys().nth(winner).unwrap(),
                "probabilities":distribution,"confidence":confidence})
        }
        "score" => {
            let levels = question["criteria"].as_array().unwrap();
            let legend: Map<_, _> = levels
                .iter()
                .enumerate()
                .map(|(index, value)| (index.to_string(), value.clone()))
                .collect();
            let distribution: Map<_, _> = probabilities
                .iter()
                .enumerate()
                .map(|(index, value)| (index.to_string(), json!(value)))
                .collect();
            let score: f64 = probabilities
                .iter()
                .enumerate()
                .map(|(index, probability)| index as f64 * probability)
                .sum();
            let spread: f64 = probabilities
                .iter()
                .enumerate()
                .map(|(index, probability)| index.abs_diff(winner) as f64 * probability)
                .sum();
            let uniform = (0..n)
                .map(|index| (index as f64 - (n - 1) as f64 / 2.0).abs())
                .sum::<f64>()
                / n as f64;
            let confidence = if n == 1 {
                1.0
            } else {
                (1.0 - spread / uniform).max(0.0)
            };
            json!({"type":"score","score":score,"legend":legend,"probabilities":distribution,"confidence":confidence})
        }
        _ => unreachable!(),
    }
}

fn box_answer(name: Option<&Value>, result: BoxResult) -> Value {
    let mut answer = json!({
        "type": "box",
        "box": {
            "top": result.top,
            "bottom": result.bottom,
            "left": result.left,
            "right": result.right,
        },
        "confidence": result.confidence,
    });
    if let Some(name) = name {
        answer["name"] = name.clone();
    }
    answer
}

#[cfg(test)]
mod tests;
