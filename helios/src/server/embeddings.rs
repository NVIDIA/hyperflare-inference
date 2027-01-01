/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! OpenAI-compatible dense embeddings HTTP API (`POST /v1/embeddings`).

use std::{
    borrow::Cow,
    sync::{Arc, atomic::Ordering},
};

use axum::{
    Extension, Json,
    extract::{Request, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use base64::Engine as _;
use serde::Serialize;
use serde_json::{Map, Value};
use tokio::sync::OwnedSemaphorePermit;

use super::{
    HttpState,
    encode_runtime::{EncodeItem, EncodeOutputSelection, EncodeRequest},
    http,
    images::{rejection, with_request_id},
    protocol::Protocol,
};
use crate::{AdmissionError, Error, ExecutionError, Result, model::CoreParameters};

const BODY_READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EncodingFormat {
    Float,
    Base64,
}

#[derive(Clone, Debug)]
pub(super) enum MultimodalPart {
    Text(String),
    ImageUrl(Arc<str>),
}

#[derive(Clone, Debug)]
pub(super) struct MultimodalItem {
    pub(super) parts: Vec<MultimodalPart>,
}

impl MultimodalItem {
    pub(super) fn has_images(&self) -> bool {
        self.parts
            .iter()
            .any(|p| matches!(p, MultimodalPart::ImageUrl(_)))
    }
}

fn extract_image_url(value: &Value) -> Result<Arc<str>> {
    match value {
        Value::String(url) => Ok(Arc::from(url.as_str())),
        Value::Object(map) => {
            for key in map.keys() {
                if key != "url" {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!("unsupported field '{key}' in image_url object"),
                    ));
                }
            }
            map.get("url")
                .and_then(Value::as_str)
                .map(Arc::<str>::from)
                .ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        "image_url object must contain a string 'url' field",
                    )
                })
        }
        _ => Err(Error::admission(
            AdmissionError::Invalid,
            "image_url must be a string or an object containing a string 'url' field",
        )),
    }
}

fn parse_content_parts(items: &[Value]) -> Result<Vec<MultimodalPart>> {
    if items.is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "multimodal content array must not be empty",
        ));
    }
    let mut parts = Vec::with_capacity(items.len());
    for entry in items {
        let obj = entry.as_object().ok_or_else(|| {
            Error::admission(
                AdmissionError::Invalid,
                "each multimodal content part must be a JSON object",
            )
        })?;
        let kind = obj
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    "multimodal content part must contain a string 'type' field",
                )
            })?;
        match kind {
            "text" | "input_text" => {
                for key in obj.keys() {
                    if !matches!(key.as_str(), "type" | "text") {
                        return Err(Error::admission(
                            AdmissionError::Invalid,
                            format!("unsupported field '{key}' in text content part"),
                        ));
                    }
                }
                let text = obj
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        Error::admission(
                            AdmissionError::Invalid,
                            "text content part must contain a string 'text' field",
                        )
                    })?;
                parts.push(MultimodalPart::Text(text.to_owned()));
            }
            "image_url" | "input_image" | "image" => {
                let mut source_count = 0usize;
                for key in obj.keys() {
                    match key.as_str() {
                        "type" => {}
                        "image_url" | "image" | "url" => source_count += 1,
                        other => {
                            return Err(Error::admission(
                                AdmissionError::Invalid,
                                format!("unsupported field '{other}' in image content part"),
                            ));
                        }
                    }
                }
                if source_count != 1 {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        "image content part must specify exactly one of 'image_url', 'image', or 'url'",
                    ));
                }
                let raw = obj
                    .get("image_url")
                    .or_else(|| obj.get("image"))
                    .or_else(|| obj.get("url"))
                    .unwrap();
                parts.push(MultimodalPart::ImageUrl(extract_image_url(raw)?));
            }
            other => {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!("unsupported multimodal content part type '{other}'"),
                ));
            }
        }
    }
    Ok(parts)
}

pub(super) fn parse_multimodal_item(value: &Value) -> Result<MultimodalItem> {
    parse_multimodal_item_inner(value, false)
}

pub(super) fn parse_rerank_document_item(value: &Value) -> Result<MultimodalItem> {
    parse_multimodal_item_inner(value, true)
}

fn parse_multimodal_item_inner(
    value: &Value,
    allow_extra_metadata: bool,
) -> Result<MultimodalItem> {
    match value {
        Value::String(s) => Ok(MultimodalItem {
            parts: vec![MultimodalPart::Text(s.clone())],
        }),
        Value::Array(items) => Ok(MultimodalItem {
            parts: parse_content_parts(items)?,
        }),
        Value::Object(map) => {
            if !allow_extra_metadata {
                for key in map.keys() {
                    if !matches!(
                        key.as_str(),
                        "content" | "text" | "image_url" | "image" | "images"
                    ) {
                        return Err(Error::admission(
                            AdmissionError::Invalid,
                            format!("unsupported field '{key}' in multimodal item object"),
                        ));
                    }
                }
            }
            if let Some(content) = map.get("content") {
                if map.keys().any(|k| {
                    matches!(k.as_str(), "text" | "image_url" | "image" | "images")
                }) {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        "'content' cannot be combined with 'text', 'image_url', 'image', or 'images'",
                    ));
                }
                return match content {
                    Value::String(s) => Ok(MultimodalItem {
                        parts: vec![MultimodalPart::Text(s.clone())],
                    }),
                    Value::Array(arr) => Ok(MultimodalItem {
                        parts: parse_content_parts(arr)?,
                    }),
                    _ => Err(Error::admission(
                        AdmissionError::Invalid,
                        "'content' must be a string or an array of content parts",
                    )),
                };
            }
            let mut parts = Vec::new();
            let mut saw_field = false;
            if let Some(raw_text) = map.get("text") {
                let text = raw_text.as_str().ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        "'text' field in multimodal item must be a string",
                    )
                })?;
                saw_field = true;
                parts.push(MultimodalPart::Text(text.to_owned()));
            }
            if map.contains_key("image_url") && map.contains_key("image") {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "multimodal item cannot specify both 'image_url' and 'image'",
                ));
            }
            if let Some(raw_img) = map.get("image_url").or_else(|| map.get("image")) {
                saw_field = true;
                parts.push(MultimodalPart::ImageUrl(extract_image_url(raw_img)?));
            }
            if let Some(raw_images) = map.get("images") {
                let images = raw_images.as_array().ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        "'images' field in multimodal item must be an array",
                    )
                })?;
                if images.is_empty() {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        "'images' array must not be empty",
                    ));
                }
                saw_field = true;
                for raw_img in images {
                    parts.push(MultimodalPart::ImageUrl(extract_image_url(raw_img)?));
                }
            }
            if !saw_field {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "multimodal item object must contain 'content', 'text', 'image_url', 'image', or 'images'",
                ));
            }
            Ok(MultimodalItem { parts })
        }
        _ => Err(Error::admission(
            AdmissionError::Invalid,
            "multimodal item must be a string, object, or array of content parts",
        )),
    }
}

fn append_coalesced_parts(
    frontend: &crate::frontend::Frontend,
    parts: &[MultimodalPart],
    out: &mut Vec<u32>,
    image_token_id: Option<u32>,
) -> Result<()> {
    let mut text_buf = String::new();
    let flush_text = |buf: &mut String, out: &mut Vec<u32>| -> Result<()> {
        if !buf.is_empty() {
            out.extend_from_slice(&frontend.encode_ordinary_fast(buf)?);
            buf.clear();
        }
        Ok(())
    };
    for part in parts {
        match part {
            MultimodalPart::Text(text) => text_buf.push_str(text),
            MultimodalPart::ImageUrl(_) => {
                flush_text(&mut text_buf, out)?;
                if let Some(tok) = image_token_id {
                    out.push(tok);
                }
            }
        }
    }
    flush_text(&mut text_buf, out)
}

pub(super) struct CachedProcessedImage {
    processed: Arc<crate::frontend::images::ProcessedImages>,
    input: crate::frontend::images::ImageInput,
}

pub(super) type ProcessedImageCache = std::collections::HashMap<Arc<str>, CachedProcessedImage>;

pub(super) struct PreparedQueryPrefix {
    raw_tokens: Vec<u32>,
    processed: Vec<Arc<crate::frontend::images::ProcessedImages>>,
    image_inputs: Vec<crate::frontend::images::ImageInput>,
    image_features: usize,
    pub(super) shared_prefix_len: usize,
}

fn get_or_decode_cached_image<'a>(
    url: &Arc<str>,
    processor: &crate::frontend::images::ImageProcessor,
    processed_cache: &'a mut ProcessedImageCache,
) -> Result<&'a CachedProcessedImage> {
    use std::collections::hash_map::Entry;
    match processed_cache.entry(Arc::clone(url)) {
        Entry::Occupied(entry) => Ok(entry.into_mut()),
        Entry::Vacant(entry) => {
            let decoded = super::request::decode_image_data_url_rgb(url, processor)?;
            let description = processor
                .describe_image(&decoded)
                .map_err(|error| error.admission_context(AdmissionError::Image))?;
            let processed = processor
                .process(std::slice::from_ref(&decoded))
                .map_err(|error| error.admission_context(AdmissionError::Image))?;
            Ok(entry.insert(CachedProcessedImage {
                processed: Arc::new(processed),
                input: crate::frontend::images::ImageInput {
                    description,
                    source: crate::frontend::images::ImageSource::Decoded(Arc::new(decoded)),
                },
            }))
        }
    }
}

fn validate_encode_tokens(config: &crate::model::ModelConfig, tokens: &[u32]) -> Result<()> {
    let input_vocab = config.contract.input_vocabulary;
    if tokens.iter().any(|&t| (t as usize) >= input_vocab) {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "input token exceeds model input vocabulary",
        ));
    }
    let rejected_tokens = &config.contract.frontend.rejected_tokens;
    if !rejected_tokens.is_empty() && tokens.iter().any(|t| rejected_tokens.contains(t)) {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "input contains a token outside the prepared frontend contract",
        ));
    }
    Ok(())
}

/// Pre-tokenize and pre-process a rerank query once before iterating over documents,
/// avoiding O(D) query base64 cloning, URL hashing, and query re-tokenization.
pub(super) fn prepare_rerank_query_prefix(
    state: &HttpState,
    query_parts: &[MultimodalPart],
    prefix: &[u32],
    doc_prefix: &[u32],
    processed_cache: &mut ProcessedImageCache,
) -> Result<PreparedQueryPrefix> {
    let config = state.runtime.config();
    let image_urls: Vec<&Arc<str>> = query_parts
        .iter()
        .filter_map(|p| match p {
            MultimodalPart::ImageUrl(url) => Some(url),
            MultimodalPart::Text(_) => None,
        })
        .collect();
    if image_urls.is_empty() {
        let mut raw_tokens = Vec::with_capacity(prefix.len() + doc_prefix.len());
        raw_tokens.extend_from_slice(prefix);
        append_coalesced_parts(&state.frontend, query_parts, &mut raw_tokens, None)?;
        raw_tokens.extend_from_slice(doc_prefix);
        validate_encode_tokens(config, &raw_tokens)?;
        let shared_prefix_len = raw_tokens.len();
        return Ok(PreparedQueryPrefix {
            raw_tokens,
            processed: Vec::new(),
            image_inputs: Vec::new(),
            image_features: 0,
            shared_prefix_len,
        });
    }

    let processor = state.images.as_deref().ok_or_else(|| {
        Error::admission(
            AdmissionError::Feature,
            "prepared model does not support image inputs",
        )
    })?;
    if image_urls.len() > config.contract.vision.max_images {
        return Err(Error::admission(
            AdmissionError::Image,
            format!(
                "image count {} exceeds prepared max_images of {}",
                image_urls.len(),
                config.contract.vision.max_images
            ),
        ));
    }
    processor
        .check_batch(image_urls.len(), 0)
        .map_err(|error| error.admission_context(AdmissionError::Image))?;
    let image_token_id = config
        .contract
        .frontend
        .image_tokens
        .as_ref()
        .map(|t| t.feature_token)
        .ok_or_else(|| {
            Error::admission(
                AdmissionError::Feature,
                "prepared model contract has no image feature token",
            )
        })?;

    let mut processed = Vec::with_capacity(image_urls.len());
    let mut image_inputs = Vec::with_capacity(image_urls.len());
    let mut image_features = 0usize;
    for url in &image_urls {
        let cached = get_or_decode_cached_image(url, processor, processed_cache)?;
        for g in &cached.processed.geometry {
            image_features = image_features
                .checked_add(g.tokens)
                .filter(|&sum| sum <= config.contract.vision.features_per_request)
                .ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Image,
                        format!(
                            "cumulative image features exceed prepared features_per_request of {}",
                            config.contract.vision.features_per_request
                        ),
                    )
                })?;
        }
        processed.push(Arc::clone(&cached.processed));
        image_inputs.push(cached.input.clone());
    }

    let mut raw_tokens = Vec::with_capacity(prefix.len() + doc_prefix.len() + image_urls.len());
    raw_tokens.extend_from_slice(prefix);
    append_coalesced_parts(
        &state.frontend,
        query_parts,
        &mut raw_tokens,
        Some(image_token_id),
    )?;
    raw_tokens.extend_from_slice(doc_prefix);

    Ok(PreparedQueryPrefix {
        raw_tokens,
        processed,
        image_inputs,
        image_features,
        shared_prefix_len: 0,
    })
}

/// Append one rerank document to a pre-tokenized/pre-processed query prefix.
pub(super) fn encode_rerank_doc_with_prefix(
    state: &HttpState,
    query: &PreparedQueryPrefix,
    doc_parts: &[MultimodalPart],
    suffix: &[u32],
    processed_cache: &mut ProcessedImageCache,
) -> Result<(Vec<u32>, Vec<Arc<crate::frontend::images::ProcessedImages>>)> {
    let config = state.runtime.config();
    let doc_image_urls: Vec<&Arc<str>> = doc_parts
        .iter()
        .filter_map(|p| match p {
            MultimodalPart::ImageUrl(url) => Some(url),
            MultimodalPart::Text(_) => None,
        })
        .collect();
    if query.processed.is_empty() && doc_image_urls.is_empty() {
        let mut tokens = Vec::with_capacity(query.raw_tokens.len() + suffix.len());
        tokens.extend_from_slice(&query.raw_tokens);
        append_coalesced_parts(&state.frontend, doc_parts, &mut tokens, None)?;
        tokens.extend_from_slice(suffix);
        validate_encode_tokens(config, &tokens)?;
        return Ok((tokens, Vec::new()));
    }

    let processor = state.images.as_deref().ok_or_else(|| {
        Error::admission(
            AdmissionError::Feature,
            "prepared model does not support image inputs",
        )
    })?;
    let total_images = query.processed.len() + doc_image_urls.len();
    if total_images > config.contract.vision.max_images {
        return Err(Error::admission(
            AdmissionError::Image,
            format!(
                "image count {total_images} exceeds prepared max_images of {}",
                config.contract.vision.max_images
            ),
        ));
    }
    processor
        .check_batch(total_images, 0)
        .map_err(|error| error.admission_context(AdmissionError::Image))?;
    let image_token_id = config
        .contract
        .frontend
        .image_tokens
        .as_ref()
        .map(|t| t.feature_token)
        .ok_or_else(|| {
            Error::admission(
                AdmissionError::Feature,
                "prepared model contract has no image feature token",
            )
        })?;

    let mut per_image_processed = Vec::with_capacity(total_images);
    per_image_processed.extend(query.processed.iter().cloned());
    let mut image_inputs = Vec::with_capacity(total_images);
    image_inputs.extend(query.image_inputs.iter().cloned());
    let mut cumulative_features = query.image_features;
    for url in &doc_image_urls {
        let cached = get_or_decode_cached_image(url, processor, processed_cache)?;
        for g in &cached.processed.geometry {
            cumulative_features = cumulative_features
                .checked_add(g.tokens)
                .filter(|&sum| sum <= config.contract.vision.features_per_request)
                .ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Image,
                        format!(
                            "cumulative image features exceed prepared features_per_request of {}",
                            config.contract.vision.features_per_request
                        ),
                    )
                })?;
        }
        per_image_processed.push(Arc::clone(&cached.processed));
        image_inputs.push(cached.input.clone());
    }

    let mut raw_tokens =
        Vec::with_capacity(query.raw_tokens.len() + suffix.len() + doc_image_urls.len());
    raw_tokens.extend_from_slice(&query.raw_tokens);
    append_coalesced_parts(
        &state.frontend,
        doc_parts,
        &mut raw_tokens,
        Some(image_token_id),
    )?;
    raw_tokens.extend_from_slice(suffix);

    let rendered = crate::frontend::RenderedPrompt {
        image_sources: Vec::new(),
        image_checkpoint_hints: Vec::new(),
        text: String::new(),
        token_ids: raw_tokens,
        message_boundaries: Vec::new(),
        ordinary: Vec::new(),
    };
    let prepared = crate::model::prepare_image_inputs(
        config,
        &state.frontend,
        Some(processor),
        &rendered,
        image_inputs,
    )
    .map_err(|error| error.admission_context(AdmissionError::Image))?;
    validate_encode_tokens(config, &prepared.tokens)?;
    Ok((prepared.tokens, per_image_processed))
}

pub(super) fn encode_multimodal_parts_with_cache(
    state: &HttpState,
    parts: &[MultimodalPart],
    prefix: &[u32],
    suffix: &[u32],
    processed_cache: &mut ProcessedImageCache,
) -> Result<(Vec<u32>, Vec<Arc<crate::frontend::images::ProcessedImages>>)> {
    let config = state.runtime.config();
    let image_urls: Vec<&Arc<str>> = parts
        .iter()
        .filter_map(|p| match p {
            MultimodalPart::ImageUrl(url) => Some(url),
            MultimodalPart::Text(_) => None,
        })
        .collect();
    if image_urls.is_empty() {
        let mut tokens = Vec::with_capacity(prefix.len() + suffix.len());
        tokens.extend_from_slice(prefix);
        append_coalesced_parts(&state.frontend, parts, &mut tokens, None)?;
        tokens.extend_from_slice(suffix);
        validate_encode_tokens(config, &tokens)?;
        return Ok((tokens, Vec::new()));
    }

    let processor = state.images.as_deref().ok_or_else(|| {
        Error::admission(
            AdmissionError::Feature,
            "prepared model does not support image inputs",
        )
    })?;
    if image_urls.len() > config.contract.vision.max_images {
        return Err(Error::admission(
            AdmissionError::Image,
            format!(
                "image count {} exceeds prepared max_images of {}",
                image_urls.len(),
                config.contract.vision.max_images
            ),
        ));
    }
    processor
        .check_batch(image_urls.len(), 0)
        .map_err(|error| error.admission_context(AdmissionError::Image))?;
    let image_token_id = config
        .contract
        .frontend
        .image_tokens
        .as_ref()
        .map(|t| t.feature_token)
        .ok_or_else(|| {
            Error::admission(
                AdmissionError::Feature,
                "prepared model contract has no image feature token",
            )
        })?;

    let mut per_image_processed = Vec::with_capacity(image_urls.len());
    let mut image_inputs = Vec::with_capacity(image_urls.len());
    let mut cumulative_features = 0usize;
    for url in &image_urls {
        let cached = get_or_decode_cached_image(url, processor, processed_cache)?;
        for g in &cached.processed.geometry {
            cumulative_features = cumulative_features
                .checked_add(g.tokens)
                .filter(|&sum| sum <= config.contract.vision.features_per_request)
                .ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Image,
                        format!(
                            "cumulative image features exceed prepared features_per_request of {}",
                            config.contract.vision.features_per_request
                        ),
                    )
                })?;
        }
        per_image_processed.push(Arc::clone(&cached.processed));
        image_inputs.push(cached.input.clone());
    }

    let mut raw_tokens = Vec::with_capacity(prefix.len() + suffix.len() + image_urls.len());
    raw_tokens.extend_from_slice(prefix);
    append_coalesced_parts(&state.frontend, parts, &mut raw_tokens, Some(image_token_id))?;
    raw_tokens.extend_from_slice(suffix);

    let rendered = crate::frontend::RenderedPrompt {
        image_sources: Vec::new(),
        image_checkpoint_hints: Vec::new(),
        text: String::new(),
        token_ids: raw_tokens,
        message_boundaries: Vec::new(),
        ordinary: Vec::new(),
    };
    let prepared = crate::model::prepare_image_inputs(
        config,
        &state.frontend,
        Some(processor),
        &rendered,
        image_inputs,
    )
    .map_err(|error| error.admission_context(AdmissionError::Image))?;
    validate_encode_tokens(config, &prepared.tokens)?;
    Ok((prepared.tokens, per_image_processed))
}

enum EmbeddingInput {
    Strings(Vec<String>),
    TokenLists(Vec<Vec<u32>>),
    Multimodal(Vec<MultimodalItem>),
}

struct DecodedEmbeddingRequest {
    input: EmbeddingInput,
    encoding_format: EncodingFormat,
    dimensions: Option<usize>,
    core_parameters: CoreParameters,
}

fn decode_token_list(value: &Value) -> Result<Vec<u32>> {
    let items = value.as_array().ok_or_else(|| {
        Error::admission(
            AdmissionError::Invalid,
            "pretokenized embedding input must be an array of non-negative integers",
        )
    })?;
    if items.is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "pretokenized embedding input must be non-empty",
        ));
    }
    let mut tokens = Vec::with_capacity(items.len());
    for entry in items {
        let Some(raw) = entry.as_u64() else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "pretokenized embedding input must contain non-negative integer token IDs",
            ));
        };
        let token = u32::try_from(raw).map_err(|_| {
            Error::admission(
                AdmissionError::Invalid,
                "pretokenized token ID exceeds uint32 range",
            )
        })?;
        tokens.push(token);
    }
    Ok(tokens)
}

fn decode_input(value: &Value) -> Result<EmbeddingInput> {
    match value {
        Value::String(s) => Ok(EmbeddingInput::Strings(vec![s.clone()])),
        Value::Object(_) => Ok(EmbeddingInput::Multimodal(vec![parse_multimodal_item(value)?])),
        Value::Array(items) => {
            if items.is_empty() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "input array must not be empty",
                ));
            }
            let check_item_count = |len: usize| -> Result<()> {
                if len > super::encode_runtime::MAX_ENCODE_ITEMS_PER_REQUEST {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "input array exceeds maximum of {} items per request",
                            super::encode_runtime::MAX_ENCODE_ITEMS_PER_REQUEST
                        ),
                    ));
                }
                Ok(())
            };
            match &items[0] {
                Value::String(_) => {
                    check_item_count(items.len())?;
                    let mut out = Vec::with_capacity(items.len());
                    for entry in items {
                        let Some(s) = entry.as_str() else {
                            return Err(Error::admission(
                                AdmissionError::Invalid,
                                "input array elements must all be strings",
                            ));
                        };
                        out.push(s.to_owned());
                    }
                    Ok(EmbeddingInput::Strings(out))
                }
                Value::Number(_) => Ok(EmbeddingInput::TokenLists(vec![decode_token_list(value)?])),
                Value::Array(_) => {
                    check_item_count(items.len())?;
                    if items[0]
                        .as_array()
                        .and_then(|a| a.first())
                        .is_some_and(Value::is_object)
                    {
                        let mut out = Vec::with_capacity(items.len());
                        for entry in items {
                            out.push(parse_multimodal_item(entry)?);
                        }
                        return Ok(EmbeddingInput::Multimodal(out));
                    }
                    let mut out = Vec::with_capacity(items.len());
                    for entry in items {
                        out.push(decode_token_list(entry)?);
                    }
                    Ok(EmbeddingInput::TokenLists(out))
                }
                Value::Object(first_obj) => {
                    if first_obj.contains_key("type") {
                        // Single multimodal item passed as an array of content parts; every element must be a typed part.
                        return Ok(EmbeddingInput::Multimodal(vec![parse_multimodal_item(value)?]));
                    }
                    check_item_count(items.len())?;
                    let mut out = Vec::with_capacity(items.len());
                    for entry in items {
                        if entry.as_object().is_some_and(|o| o.contains_key("type")) {
                            return Err(Error::admission(
                                AdmissionError::Invalid,
                                "cannot mix typed content parts and multimodal item objects in input array",
                            ));
                        }
                        out.push(parse_multimodal_item(entry)?);
                    }
                    Ok(EmbeddingInput::Multimodal(out))
                }
                _ => Err(Error::admission(
                    AdmissionError::Invalid,
                    "input must be a string, array of strings, multimodal content, or array of token ID arrays",
                )),
            }
        }
        _ => Err(Error::admission(
            AdmissionError::Invalid,
            "input must be a string, array of strings, or array of token ID arrays",
        )),
    }
}

pub(super) fn decode_core_parameters(
    state: &HttpState,
    raw: Option<&Value>,
) -> Result<CoreParameters> {
    let mut requested = CoreParameters::new();
    if let Some(value) = raw.filter(|v| !v.is_null()) {
        let object = value.as_object().ok_or_else(|| {
            Error::admission(
                AdmissionError::Invalid,
                "core_parameters must be a JSON object",
            )
        })?;
        for (name, entry) in object {
            let wide = entry.as_f64().ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("core_parameters.{name} must be a finite FP32 number"),
                )
            })?;
            let narrowed =
                crate::model::contract::narrow_core_parameter(wide).ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("core_parameters.{name} must be a finite FP32 number"),
                    )
                })?;
            requested.insert(name.clone(), narrowed);
        }
    }
    state
        .runtime
        .config()
        .contract
        .resolve_core_parameters(&requested)
        .map_err(|error| Error::admission(AdmissionError::Invalid, error.to_string()))
}

fn decode_request(
    state: &HttpState,
    root: &Value,
    embedding_dim: usize,
) -> Result<DecodedEmbeddingRequest> {
    let object: &Map<String, Value> = root
        .as_object()
        .ok_or_else(|| Error::admission(AdmissionError::Invalid, "request body must be an object"))?;
    for key in object.keys() {
        if !matches!(
            key.as_str(),
            "model" | "input" | "encoding_format" | "dimensions" | "user" | "core_parameters"
        ) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("unsupported field '{key}' in /v1/embeddings request"),
            ));
        }
    }
    if let Some(model) = object.get("model").filter(|v| !v.is_null())
        && !model.is_string()
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "model must be a string",
        ));
    }
    if let Some(user) = object.get("user").filter(|v| !v.is_null())
        && !user.is_string()
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "user must be a string",
        ));
    }
    let raw_input = object
        .get("input")
        .ok_or_else(|| Error::admission(AdmissionError::Invalid, "missing required field 'input'"))?;
    let input = decode_input(raw_input)?;
    let item_count = match &input {
        EmbeddingInput::Strings(s) => s.len(),
        EmbeddingInput::TokenLists(t) => t.len(),
        EmbeddingInput::Multimodal(m) => m.len(),
    };
    let output_floats = item_count.checked_mul(embedding_dim).ok_or_else(|| {
        Error::admission(
            AdmissionError::Invalid,
            "requested embedding batch exceeds maximum output element budget",
        )
    })?;
    if output_floats > super::encode_runtime::MAX_ENCODE_OUTPUT_FLOATS_PER_REQUEST {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "requested embedding output ({item_count} x {embedding_dim} floats) exceeds maximum of {} floats per request",
                super::encode_runtime::MAX_ENCODE_OUTPUT_FLOATS_PER_REQUEST
            ),
        ));
    }
    let encoding_format = match object.get("encoding_format").filter(|v| !v.is_null()) {
        None => EncodingFormat::Float,
        Some(Value::String(s)) if s == "float" => EncodingFormat::Float,
        Some(Value::String(s)) if s == "base64" => EncodingFormat::Base64,
        Some(_) => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "encoding_format must be 'float' or 'base64'",
            ));
        }
    };
    let dimensions = match object.get("dimensions").filter(|v| !v.is_null()) {
        None => None,
        Some(value) => {
            let Some(raw) = value.as_u64() else {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "dimensions must be a positive integer",
                ));
            };
            let dim = usize::try_from(raw).map_err(|_| {
                Error::admission(
                    AdmissionError::Invalid,
                    "dimensions exceeds supported embedding dimension",
                )
            })?;
            if dim == 0 || dim > embedding_dim {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!("dimensions must be between 1 and {embedding_dim}"),
                ));
            }
            Some(dim)
        }
    };
    let core_parameters = decode_core_parameters(state, object.get("core_parameters"))?;
    Ok(DecodedEmbeddingRequest {
        input,
        encoding_format,
        dimensions,
        core_parameters,
    })
}

/// Truncate a vector to `target_dim` and L2-renormalize in f32 when `target_dim < vector.len()`.
pub(crate) fn matryoshka_project(vector: &[f32], target_dim: usize) -> Cow<'_, [f32]> {
    if target_dim >= vector.len() {
        return Cow::Borrowed(vector);
    }
    let mut out = vector[..target_dim].to_vec();
    let norm_sq: f64 = out.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let norm = norm_sq.sqrt();
    if norm > 0.0 && norm.is_finite() {
        for v in &mut out {
            *v = (f64::from(*v) / norm) as f32;
        }
    }
    Cow::Owned(out)
}

#[derive(Serialize)]
#[serde(untagged)]
enum EmbeddingPayload<'a> {
    Float(Cow<'a, [f32]>),
    Base64(String),
}

#[derive(Serialize)]
struct EmbeddingDataItem<'a> {
    object: &'static str,
    index: usize,
    embedding: EmbeddingPayload<'a>,
}

#[derive(Serialize)]
struct EmbeddingUsage {
    prompt_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize)]
struct EmbeddingsResponse<'a> {
    object: &'static str,
    data: Vec<EmbeddingDataItem<'a>>,
    model: &'a str,
    usage: EmbeddingUsage,
}

fn encode_f32_base64(values: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    base64::engine::general_purpose::STANDARD.encode(&bytes)
}

pub(super) async fn create(
    State(state): State<Arc<HttpState>>,
    Extension(_ingress): Extension<Arc<OwnedSemaphorePermit>>,
    request: Request,
) -> Response {
    state.runtime.metrics().http_requests[super::metrics::Metrics::HTTP_REQUEST_EMBEDDINGS]
        .fetch_add(1, Ordering::Relaxed);
    let seq = state.ids.fetch_add(1, Ordering::Relaxed);
    let id = format!("embd-{:016x}-{seq}", state.run);

    let Some(embedding_dim) = state.capabilities.embedding_dim else {
        return rejection(
            &state,
            &id,
            "admission",
            Error::admission(
                AdmissionError::Feature,
                "embeddings are not supported by this model core",
            ),
        );
    };
    let Some(encode_runtime) = state.runtime.encode_runtime() else {
        return rejection(
            &state,
            &id,
            "admission",
            Error::admission(
                AdmissionError::Feature,
                "embeddings are not supported by this model core",
            ),
        );
    };

    let encoding = request
        .headers()
        .get(header::CONTENT_ENCODING)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    let bytes = match super::read_bounded_body(
        request.into_body(),
        state.max_body_bytes,
        BODY_READ_TIMEOUT,
    )
    .await
    {
        Ok(bytes) => bytes,
        Err((status, message)) => {
            return with_request_id(http::error(Protocol::Chat, status, message), &id);
        }
    };
    let payload = match http::decode_body(&bytes, &encoding, state.max_body_bytes) {
        Ok(body) => body,
        Err((status, message)) => {
            return with_request_id(http::error(Protocol::Chat, status, message), &id);
        }
    };

    let decoded = match decode_request(&state, &payload, embedding_dim) {
        Ok(decoded) => decoded,
        Err(error) => return rejection(&state, &id, "decode", error),
    };

    let encode_frontend = state.runtime.config().contract.frontend.encode.as_ref();
    let input_vocab = state.runtime.config().contract.input_vocabulary;
    let rejected_tokens = &state.runtime.config().contract.frontend.rejected_tokens;

    let (token_lists, item_images): (
        Vec<Vec<u32>>,
        Vec<Vec<Arc<crate::frontend::images::ProcessedImages>>>,
    ) = match decoded.input {
        EmbeddingInput::TokenLists(lists) => {
            if !encode_frontend.is_some_and(|e| e.allow_pretokenized) {
                return rejection(
                    &state,
                    &id,
                    "admission",
                    Error::admission(
                        AdmissionError::Feature,
                        "pretokenized input is not enabled by this model core",
                    ),
                );
            }
            for tokens in &lists {
                if tokens.iter().any(|&t| (t as usize) >= input_vocab) {
                    return rejection(
                        &state,
                        &id,
                        "prepare",
                        Error::admission(
                            AdmissionError::Invalid,
                            "pretokenized token ID exceeds model input vocabulary",
                        ),
                    );
                }
                if !rejected_tokens.is_empty()
                    && tokens.iter().any(|t| rejected_tokens.contains(t))
                {
                    return rejection(
                        &state,
                        &id,
                        "prepare",
                        Error::admission(
                            AdmissionError::Invalid,
                            "pretokenized input contains a rejected token ID",
                        ),
                    );
                }
            }
            (lists, Vec::new())
        }
        EmbeddingInput::Multimodal(mm_items) => {
            let Ok(frontend_permit) = state.frontend_slots.clone().acquire_owned().await else {
                return with_request_id(
                    http::error(
                        Protocol::Chat,
                        StatusCode::SERVICE_UNAVAILABLE,
                        "server is shutting down",
                    ),
                    &id,
                );
            };
            let state_for_mm = state.clone();
            let prefix = encode_frontend.map_or_else(Vec::new, |e| e.single_prefix_tokens.clone());
            let suffix = encode_frontend.map_or_else(Vec::new, |e| e.single_suffix_tokens.clone());
            let prepared = tokio::task::spawn_blocking(move || {
                let _permit = frontend_permit;
                let mut processed_cache = ProcessedImageCache::new();
                let mut toks = Vec::with_capacity(mm_items.len());
                let mut imgs = Vec::with_capacity(mm_items.len());
                let mut total_tokens = 0usize;
                for item in &mm_items {
                    let (t, img) = encode_multimodal_parts_with_cache(
                        &state_for_mm,
                        &item.parts,
                        &prefix,
                        &suffix,
                        &mut processed_cache,
                    )?;
                    total_tokens = total_tokens
                        .checked_add(t.len())
                        .filter(|&sum| sum <= super::encode_runtime::MAX_ENCODE_TOTAL_TOKENS_PER_REQUEST)
                        .ok_or_else(|| {
                            Error::admission(
                                AdmissionError::Invalid,
                                format!(
                                    "total materialized embedding tokens exceed maximum of {} per request",
                                    super::encode_runtime::MAX_ENCODE_TOTAL_TOKENS_PER_REQUEST
                                ),
                            )
                        })?;
                    toks.push(t);
                    imgs.push(img);
                }
                Ok::<_, Error>((toks, imgs))
            })
            .await;
            match prepared {
                Ok(Ok(pair)) => pair,
                Ok(Err(error)) => {
                    let error = match error {
                        Error::Admission(_) => error,
                        other => Error::admission(AdmissionError::Invalid, other.to_string()),
                    };
                    return rejection(&state, &id, "prepare", error);
                }
                Err(_) => {
                    return rejection(
                        &state,
                        &id,
                        "prepare",
                        Error::execution(
                            ExecutionError::Worker,
                            "frontend multimodal preparation worker failed",
                        ),
                    );
                }
            }
        }
        EmbeddingInput::Strings(strings) => {
            let Ok(frontend_permit) = state.frontend_slots.clone().acquire_owned().await else {
                return with_request_id(
                    http::error(
                        Protocol::Chat,
                        StatusCode::SERVICE_UNAVAILABLE,
                        "server is shutting down",
                    ),
                    &id,
                );
            };
            let frontend = state.frontend.clone();
            let prefix = encode_frontend.map_or_else(Vec::new, |e| e.single_prefix_tokens.clone());
            let suffix = encode_frontend.map_or_else(Vec::new, |e| e.single_suffix_tokens.clone());
            let tokenized = tokio::task::spawn_blocking(move || -> Result<Vec<Vec<u32>>> {
                let _permit = frontend_permit;
                let refs: Vec<&str> = strings.iter().map(String::as_str).collect();
                let raw = frontend.encode_ordinary_batch(&refs)?;
                let mut framed = Vec::with_capacity(raw.len());
                for ids in raw {
                    let mut seq = Vec::with_capacity(prefix.len() + ids.len() + suffix.len());
                    seq.extend_from_slice(&prefix);
                    seq.extend_from_slice(&ids);
                    seq.extend_from_slice(&suffix);
                    framed.push(seq);
                }
                Ok(framed)
            })
            .await;
            match tokenized {
                Ok(Ok(lists)) => {
                    for tokens in &lists {
                        if tokens.iter().any(|&t| (t as usize) >= input_vocab) {
                            return rejection(
                                &state,
                                &id,
                                "prepare",
                                Error::admission(
                                    AdmissionError::Invalid,
                                    "input token exceeds model input vocabulary",
                                ),
                            );
                        }
                        if !rejected_tokens.is_empty()
                            && tokens.iter().any(|t| rejected_tokens.contains(t))
                        {
                            return rejection(
                                &state,
                                &id,
                                "prepare",
                                Error::admission(
                                    AdmissionError::Invalid,
                                    "input contains a token outside the prepared frontend contract",
                                ),
                            );
                        }
                    }
                    (lists, Vec::new())
                }
                Ok(Err(error)) => {
                    return rejection(
                        &state,
                        &id,
                        "prepare",
                        Error::admission(AdmissionError::Invalid, error.to_string()),
                    );
                }
                Err(_) => {
                    return rejection(
                        &state,
                        &id,
                        "prepare",
                        Error::execution(
                            ExecutionError::Worker,
                            "frontend tokenization worker failed",
                        ),
                    );
                }
            }
        }
    };

    let prompt_tokens: usize = token_lists.iter().map(Vec::len).sum();
    let items: Vec<EncodeItem> = token_lists
        .into_iter()
        .map(|tokens| EncodeItem {
            tokens,
            shared_prefix_len: 0,
        })
        .collect();

    let ticket = match encode_runtime.submit_with_images(
        EncodeRequest {
            items,
            output: EncodeOutputSelection::Embedding,
            core_parameters: decoded.core_parameters,
        },
        item_images,
    ) {
        Ok(ticket) => ticket,
        Err(error) => return rejection(&state, &id, "submit", error),
    };

    let result = match ticket.wait().await {
        Ok(result) => result,
        Err(error) => return rejection(&state, &id, "execute", error),
    };

    let target_dim = decoded.dimensions.unwrap_or(result.dim);
    let data: Vec<EmbeddingDataItem<'_>> = result
        .values
        .chunks_exact(result.dim)
        .enumerate()
        .map(|(index, row)| {
            let projected = matryoshka_project(row, target_dim);
            let embedding = match decoded.encoding_format {
                EncodingFormat::Float => EmbeddingPayload::Float(projected),
                EncodingFormat::Base64 => EmbeddingPayload::Base64(encode_f32_base64(&projected)),
            };
            EmbeddingDataItem {
                object: "embedding",
                index,
                embedding,
            }
        })
        .collect();

    let mut response = Json(EmbeddingsResponse {
        object: "list",
        data,
        model: &state.response_model,
        usage: EmbeddingUsage {
            prompt_tokens,
            total_tokens: prompt_tokens,
        },
    })
    .into_response();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("application/json"),
    );
    with_request_id(response, &id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use crate::{
        model::contract::{EncodeFrontendContract, OutputKind},
        server::{
            HttpState, ServingRuntime,
            encode_runtime::{
                EncodeRuntime,
                tests::{FakeEncodeExecutor, encode_fixture},
            },
            images::tests::raw_text_frontend,
            router,
        },
    };
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn spawn_test_server(
        allow_pretokenized: bool,
        output_kind: OutputKind,
        output_dim: usize,
    ) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>, Arc<EncodeRuntime>) {
        let enc_fe = EncodeFrontendContract {
            single_prefix_tokens: vec![0],
            single_suffix_tokens: vec![2],
            pair_prefix_tokens: vec![0],
            pair_query_prefix_tokens: vec![],
            pair_doc_prefix_tokens: vec![2, 2],
            pair_suffix_tokens: vec![2],
            default_instruction: String::new(),
            allow_pretokenized,
        };
        let (config, manifest) = encode_fixture(
            &[(1, 16, 16), (4, 32, 64)],
            output_kind,
            output_dim,
            false,
            Some(enc_fe),
        );
        let capabilities = Arc::new(
            crate::model::CoreCapabilities::from_contract(&config.contract, &manifest).unwrap(),
        );
        let (exec, _, _, _) = FakeEncodeExecutor::new(manifest.clone(), output_kind, output_dim);
        let runtime = Arc::new(
            EncodeRuntime::start_with_executor(&manifest, config.clone(), 16, move || Ok(exec))
                .unwrap(),
        );
        let state = Arc::new(HttpState {
            first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: ServingRuntime::Encode(runtime.clone()),
            capabilities,
            frontend: Arc::new(raw_text_frontend()),
            images: None,
            frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
            ingress_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            websockets: Arc::new(crate::server::websocket::WebSocketLimits::for_http_connections(
                64,
            )),
            max_body_bytes: 32 << 20,
            frontend_capacity: 2,
            ingress_capacity: 16,
            run: 7,
            ids: std::sync::atomic::AtomicU64::new(1),
            api_key: None,
            allowed_origins: vec![],
            videos: None,
            voice_store: None,
            responses: Arc::new(crate::server::responses::ResponseStore::try_default().unwrap()),
            continuations: Arc::new(crate::server::continuations::ContinuationStore::default()),
            served_names: vec![],
            thinking_token_budget: None,
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model: config.model_id.clone(),
            started: std::time::Instant::now(),
            generated: std::sync::Mutex::new(std::collections::VecDeque::new()),
            accepting: std::sync::Mutex::new(true),
            sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
            wake_on_request: false,
            last_activity_ms: std::sync::atomic::AtomicU64::new(0),
            shutdown_tx: tokio::sync::watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: std::sync::Mutex::new(None),
            chat_prefixes: std::sync::Mutex::new(crate::server::http::ChatPrefixCache::default()),
            prefill_pool: std::sync::OnceLock::new(),
        });
        let app = router(state, &[], 32 << 20);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (addr, serving, runtime)
    }

    async fn http_json(
        addr: std::net::SocketAddr,
        method: &str,
        uri: &str,
        body: Option<String>,
    ) -> (u16, String, Value) {
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req = match body {
            Some(payload) => format!(
                "{method} {uri} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            ),
            None => format!(
                "{method} {uri} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
            ),
        };
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).await.unwrap();
        let split = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let head = std::str::from_utf8(&raw[..split]).unwrap().to_owned();
        let status: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let json: Value = serde_json::from_slice(&raw[split + 4..]).unwrap();
        (status, head, json)
    }

    #[tokio::test]
    async fn embeddings_route_serves_float_base64_matryoshka_and_pretokenized() {
        let (addr, serving, runtime) = spawn_test_server(true, OutputKind::EmbeddingF32, 4).await;

        // 1. Float batch embedding + Matryoshka truncation + L2 renormalization.
        let (status, head, body) = http_json(
            addr,
            "POST",
            "/v1/embeddings",
            Some(json!({ "input": ["hello", "world"], "dimensions": 2 }).to_string()),
        )
        .await;
        assert_eq!(status, 200);
        assert!(head.to_ascii_lowercase().contains("x-request-id:"));
        assert_eq!(body["object"], "list");
        assert_eq!(body["data"].as_array().unwrap().len(), 2);
        for item in body["data"].as_array().unwrap() {
            let vec: Vec<f64> = item["embedding"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            assert_eq!(vec.len(), 2);
            let norm = (vec[0] * vec[0] + vec[1] * vec[1]).sqrt();
            assert!((norm - 1.0).abs() < 1e-5, "expected unit norm, got {norm}");
        }

        // 2. Base64 + pretokenized input.
        let (status, _, body) = http_json(
            addr,
            "POST",
            "/v1/embeddings",
            Some(json!({ "input": [1, 2, 3], "encoding_format": "base64" }).to_string()),
        )
        .await;
        assert_eq!(status, 200);
        let b64 = body["data"][0]["embedding"].as_str().unwrap();
        let raw = base64::engine::general_purpose::STANDARD.decode(b64).unwrap();
        assert_eq!(raw.len(), 16);
        let first = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        assert_eq!(first, 6.0);
        assert_eq!(body["usage"]["prompt_tokens"], 3);

        // 3. Invalid dimensions (0 and > D) rejected with 400.
        for bad_dim in [0usize, 5] {
            let (status, _, _) = http_json(
                addr,
                "POST",
                "/v1/embeddings",
                Some(json!({ "input": "hi", "dimensions": bad_dim }).to_string()),
            )
            .await;
            assert_eq!(status, 400);
        }

        // 4. Discovery reports embedding mode and endpoints.
        let (status, _, info) = http_json(addr, "GET", "/v1/model/info", None).await;
        assert_eq!(status, 200);
        assert_eq!(info["data"][0]["model_info"]["mode"], "embedding");
        assert_eq!(
            info["data"][0]["model_info"]["supported_endpoints"],
            json!(["/v1/embeddings"])
        );

        serving.abort();
        runtime.close();
    }

    #[tokio::test]
    async fn embeddings_route_rejects_disallowed_pretokenized_and_rerank_only_core() {
        let (addr, serving, runtime) = spawn_test_server(false, OutputKind::EmbeddingF32, 4).await;
        let (status, _, _) = http_json(
            addr,
            "POST",
            "/v1/embeddings",
            Some(json!({ "input": [1, 2] }).to_string()),
        )
        .await;
        assert_eq!(status, 400);
        serving.abort();
        runtime.close();

        let (r_addr, r_serving, r_runtime) =
            spawn_test_server(false, OutputKind::ScoreF32, 1).await;
        let (status, _, _) = http_json(
            r_addr,
            "POST",
            "/v1/embeddings",
            Some(json!({ "input": "hello" }).to_string()),
        )
        .await;
        assert_eq!(status, 400);
        r_serving.abort();
        r_runtime.close();
    }

    #[test]
    fn matryoshka_project_handles_subnormal_prefix_without_inf_or_nan() {
        let input = [1e-40_f32, 0.0_f32, 1.0_f32];
        assert!(matches!(matryoshka_project(&input, 3), Cow::Borrowed(_)));
        let projected = matryoshka_project(&input, 2);
        assert!(matches!(projected, Cow::Owned(_)));
        assert_eq!(projected.len(), 2);
        assert!(projected.iter().all(|v| v.is_finite()), "{projected:?}");
        assert!((projected[0] - 1.0).abs() < 1e-6, "{projected:?}");
        assert_eq!(projected[1], 0.0);
    }

    #[test]
    fn encode_bootstrap_rejects_prefill_servers() {
        use sha2::{Digest, Sha256};

        let enc_fe = EncodeFrontendContract {
            single_prefix_tokens: vec![0],
            single_suffix_tokens: vec![2],
            pair_prefix_tokens: vec![0],
            pair_query_prefix_tokens: vec![],
            pair_doc_prefix_tokens: vec![2, 2],
            pair_suffix_tokens: vec![2],
            default_instruction: String::new(),
            allow_pretokenized: false,
        };
        let (config, manifest) = encode_fixture(
            &[(1, 16, 16)],
            OutputKind::EmbeddingF32,
            4,
            false,
            Some(enc_fe),
        );
        let dir = std::env::temp_dir().join(format!(
            "flare-encode-bootstrap-{}",
            crate::server::images::os_random_seed()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let tok_path = dir.join("tokenizer.json");
        let vocab: serde_json::Map<String, Value> = (0u32..128)
            .map(|i| (char::from(i as u8).to_string(), Value::from(i)))
            .collect();
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Split", "pattern": { "Regex": "." }, "behavior": "Isolated", "invert": false },
            "post_processor": null,
            "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "?" }
        });
        let raw = serde_json::to_vec(&tok_json).unwrap();
        let digest = format!("{:x}", Sha256::digest(&raw));
        std::fs::write(&tok_path, &raw).unwrap();

        let base_config = json!({
            "model_id": config.model_id,
            "identity": "42".repeat(32),
            "model_contract": config.contract,
            "max_sequence_tokens": config.prepared_sequence_tokens,
            "prefill_chunk_size": 0,
            "pages": 0,
            "state_rows": 0,
            "snapshots": 0,
            "page_tokens": 0,
            "frontend": {
                "prompt_encoder": 4,
                "tokenizer": {},
                "eos_token_ids": [],
            },
            "assets": {
                "tokenizer": {
                    "path": tok_path.to_str().unwrap(),
                    "sha256": digest,
                }
            },
        });
        let loaded = crate::server::Bootstrap::load(&base_config.to_string(), &manifest).unwrap();
        assert!(loaded.model.contract.is_encode_only());

        let mut with_prefill = base_config;
        with_prefill["prefill_servers"] = json!(["http://127.0.0.1:8001"]);
        let err = crate::server::Bootstrap::load(&with_prefill.to_string(), &manifest)
            .err()
            .expect("encode core must reject prefill_servers");
        assert!(
            err.to_string()
                .contains("not supported for diffusion or encode models"),
            "{err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multimodal_item_parsing_accepts_empty_text_and_rejects_malformed_fields() {
        // Explicit empty text object is accepted.
        let empty = parse_multimodal_item(&json!({"text": ""})).unwrap();
        assert_eq!(empty.parts.len(), 1);
        assert!(!empty.has_images());

        // Rerank document objects preserve extra metadata keys while validating known keys.
        let doc_with_meta =
            parse_rerank_document_item(&json!({"text": "hello", "meta": 1})).unwrap();
        assert_eq!(doc_with_meta.parts.len(), 1);
        assert!(parse_rerank_document_item(&json!({"text": 123, "meta": 1})).is_err());

        // Strict multimodal item parsing rejects unknown fields, mistyped fields, and conflicts.
        for bad in [
            json!({"text": "hi", "extra": 1}),
            json!({"text": 123}),
            json!({"text": "hi", "images": "not-an-array"}),
            json!({"content": "hi", "text": "also"}),
            json!([{"type": "text", "text": "hi", "extra": true}]),
            json!([{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA==", "detail": "high"}}]),
        ] {
            assert!(
                parse_multimodal_item(&bad).is_err(),
                "expected rejection for {bad}"
            );
        }
    }

    #[tokio::test]
    async fn embeddings_route_enforces_rejected_tokens_on_multimodal_text_items() {
        let frontend = Arc::new(raw_text_frontend());
        let blocked_tok = frontend.encode_ordinary_fast("blocked").unwrap()[0];
        let enc_fe = EncodeFrontendContract {
            single_prefix_tokens: vec![0],
            single_suffix_tokens: vec![2],
            pair_prefix_tokens: vec![0],
            pair_query_prefix_tokens: vec![],
            pair_doc_prefix_tokens: vec![2, 2],
            pair_suffix_tokens: vec![2],
            default_instruction: String::new(),
            allow_pretokenized: false,
        };
        let (mut config, manifest) = encode_fixture(
            &[(1, 16, 16), (4, 32, 64)],
            OutputKind::EmbeddingF32,
            4,
            false,
            Some(enc_fe),
        );
        config.contract.frontend.rejected_tokens = vec![blocked_tok];
        let capabilities = Arc::new(
            crate::model::CoreCapabilities::from_contract(&config.contract, &manifest).unwrap(),
        );
        let (exec, _, _, _) =
            FakeEncodeExecutor::new(manifest.clone(), OutputKind::EmbeddingF32, 4);
        let runtime = Arc::new(
            EncodeRuntime::start_with_executor(&manifest, config.clone(), 16, move || Ok(exec))
                .unwrap(),
        );
        let state = Arc::new(HttpState {
            first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: ServingRuntime::Encode(runtime.clone()),
            capabilities,
            frontend,
            images: None,
            frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
            ingress_slots: Arc::new(tokio::sync::Semaphore::new(16)),
            websockets: Arc::new(crate::server::websocket::WebSocketLimits::for_http_connections(
                64,
            )),
            max_body_bytes: 32 << 20,
            frontend_capacity: 2,
            ingress_capacity: 16,
            run: 11,
            ids: std::sync::atomic::AtomicU64::new(1),
            api_key: None,
            allowed_origins: vec![],
            videos: None,
            voice_store: None,
            responses: Arc::new(crate::server::responses::ResponseStore::try_default().unwrap()),
            continuations: Arc::new(crate::server::continuations::ContinuationStore::default()),
            served_names: vec![],
            thinking_token_budget: None,
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model: config.model_id.clone(),
            started: std::time::Instant::now(),
            generated: std::sync::Mutex::new(std::collections::VecDeque::new()),
            accepting: std::sync::Mutex::new(true),
            sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
            wake_on_request: false,
            last_activity_ms: std::sync::atomic::AtomicU64::new(0),
            shutdown_tx: tokio::sync::watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: std::sync::Mutex::new(None),
            chat_prefixes: std::sync::Mutex::new(crate::server::http::ChatPrefixCache::default()),
            prefill_pool: std::sync::OnceLock::new(),
        });
        let app = router(state, &[], 32 << 20);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let (status, _, _) = http_json(
            addr,
            "POST",
            "/v1/embeddings",
            Some(json!({ "input": [{"type": "text", "text": "blocked"}] }).to_string()),
        )
        .await;
        assert_eq!(status, 400);

        let (status, _, _) = http_json(
            addr,
            "POST",
            "/v1/embeddings",
            Some(json!({ "input": [{"type": "text", "text": "ok"}] }).to_string()),
        )
        .await;
        assert_eq!(status, 200);

        serving.abort();
        runtime.close();
    }
}
