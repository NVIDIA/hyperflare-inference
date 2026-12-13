/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{HttpState, admit_generation, http, protocol, request};
use crate::Result;
use axum::{
    Extension, Json,
    extract::{Request, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{sync::Arc, time::Duration};

#[derive(Deserialize)]
struct Options {
    model: Option<String>,
    prompt: Option<String>,
    add_special_tokens: Option<bool>,
    return_token_strs: Option<bool>,
    add_generation_prompt: Option<bool>,
    continue_final_message: Option<bool>,
    chat_template: Option<String>,
    mm_processor_kwargs: Option<serde_json::Map<String, Value>>,
}

fn wire_error(status: StatusCode, message: impl std::fmt::Display) -> Response {
    let kind = match status {
        StatusCode::NOT_FOUND => "NotFoundError",
        StatusCode::INTERNAL_SERVER_ERROR => "InternalServerError",
        _ => "BadRequestError",
    };
    (
        status,
        Json(json!({"error": {
            "message": message.to_string(), "type": kind, "param": null, "code": status.as_u16()
        }})),
    )
        .into_response()
}

fn tokenize(state: &HttpState, mut body: Value, opts: Options) -> Result<Value> {
    let frontend = &state.frontend;
    let config = state.runtime.config();
    let tokens = if let Some(text) = opts.prompt {
        frontend.encode(&text, opts.add_special_tokens.unwrap_or(true))?
    } else {
        let (model, _) = state.text_runtime()?;
        if opts.chat_template.is_some() {
            return Err("request chat templates are disabled".into());
        }
        if opts
            .mm_processor_kwargs
            .is_some_and(|options| !options.is_empty())
        {
            return Err("request multimodal processor overrides are disabled".into());
        }
        let continued = opts.continue_final_message.unwrap_or(false);
        let add_generation_prompt = opts.add_generation_prompt.unwrap_or(!continued);
        if continued && add_generation_prompt {
            return Err(
                "continue_final_message and add_generation_prompt cannot both be true".into(),
            );
        }

        let fields = body.as_object_mut().ok_or("expected a JSON object")?;
        fields.insert("add_generation_prompt".into(), add_generation_prompt.into());
        fields.insert("continue_final_message".into(), continued.into());
        let decoded = protocol::decode(protocol::Protocol::Chat, body, false)?;
        let (messages, _, options) = request::template_inputs(frontend, &decoded.request, 0)?;
        let rendered = frontend.render_chat(&messages, &options)?;
        let images = request::describe_images(
            &rendered.image_sources,
            state.images.as_deref(),
            model.input_store(),
        )?;
        let mut tokens = crate::model::prepare_image_inputs(
            config,
            frontend,
            state.images.as_deref(),
            &rendered,
            images,
        )?
        .tokens;
        if opts.add_special_tokens.unwrap_or(false) {
            // Apply the tokenizer's post-processor to the already rendered IDs so
            // message text retains the prompt encoder's special-token treatment.
            let tokenizer = frontend.tokenizer();
            let encoding = tokenizers::Encoding::from_tokens(
                tokens
                    .into_iter()
                    .map(|id| {
                        tokenizers::Token::new(
                            id,
                            tokenizer.id_to_token(id).unwrap_or_default(),
                            (0, 0),
                        )
                    })
                    .collect(),
                0,
            );
            tokens = tokenizer
                .post_process(encoding, None, true)
                .map_err(|error| error.to_string())?
                .get_ids()
                .to_vec();
        }
        tokens
    };
    let token_strs = opts.return_token_strs.unwrap_or(false).then(|| {
        tokens
            .iter()
            .map(|&id| frontend.tokenizer().id_to_token(id))
            .collect::<Vec<_>>()
    });
    Ok(json!({
        "count": tokens.len(), "max_model_len": config.limits.max_sequence_tokens,
        "tokens": tokens, "token_strs": token_strs
    }))
}

pub(super) async fn handle(
    State(state): State<Arc<HttpState>>,
    Extension(names): Extension<Arc<[String]>>,
    request: Request,
) -> Response {
    let ingress = match admit_generation(&state) {
        Ok(permit) => permit,
        Err((status, message)) => return wire_error(status, message),
    };
    let encoding = request
        .headers()
        .get("content-encoding")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("identity")
        .to_owned();
    let bytes = match tokio::time::timeout(
        Duration::from_secs(60),
        axum::body::to_bytes(request.into_body(), state.max_body_bytes),
    )
    .await
    {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(error)) => return wire_error(StatusCode::PAYLOAD_TOO_LARGE, error),
        Err(_) => return wire_error(StatusCode::REQUEST_TIMEOUT, "request body read timed out"),
    };
    let permit = match state.frontend_slots.clone().acquire_owned().await {
        Ok(permit) => permit,
        Err(_) => return wire_error(StatusCode::SERVICE_UNAVAILABLE, "frontend is shutting down"),
    };
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let _ingress = ingress;
        let body = match http::decode_body(&bytes, &encoding, state.max_body_bytes) {
            Ok(body) => body,
            Err((status, error)) => return wire_error(status, error),
        };
        let opts: Options = match Options::deserialize(&body) {
            Ok(opts) => opts,
            Err(error) => return wire_error(StatusCode::BAD_REQUEST, error),
        };
        if let Some(model) = &opts.model {
            if !names.contains(model) {
                return wire_error(
                    StatusCode::NOT_FOUND,
                    format!("The model `{model}` does not exist."),
                );
            }
        }
        match tokenize(&state, body, opts) {
            Ok(value) => Json(value).into_response(),
            Err(error) => wire_error(StatusCode::BAD_REQUEST, error),
        }
    })
    .await
    {
        Ok(response) => response,
        Err(error) => wire_error(StatusCode::INTERNAL_SERVER_ERROR, error),
    }
}
