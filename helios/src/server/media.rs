/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Binary video and audio generation routes with checked RIFF containers.

use std::sync::{Arc, atomic::Ordering};

use axum::{
    Extension,
    body::{Body, Bytes},
    extract::{Request, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use futures_util::StreamExt;
use serde_json::Value;
use tokio::sync::OwnedSemaphorePermit;

use super::{
    HttpState,
    diffusion_runtime::{DecodedMedia, DiffusionEvent, DiffusionGeneration, DiffusionRequest},
    http,
    images::{
        next_optional_generation_event, os_random_seed, read_request_body, rejection,
        resolve_diffusion_core_parameters, with_request_id,
    },
    outputs::OutputCatalog,
    protocol::Protocol,
};
use crate::{
    AdmissionError, Error, ExecutionError, Result,
    model::{CoreParameters, Modality, contract::PreparedContract},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MediaKind {
    Video,
    Audio,
}

impl MediaKind {
    fn modality(self) -> Modality {
        match self {
            Self::Video => Modality::Video,
            Self::Audio => Modality::Audio,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Video => "video",
            Self::Audio => "audio",
        }
    }

    fn output_format(self) -> &'static str {
        match self {
            Self::Video => "avi",
            Self::Audio => "wav",
        }
    }

    fn metric_index(self) -> usize {
        match self {
            Self::Video => super::metrics::Metrics::HTTP_REQUEST_VIDEOS_GENERATIONS,
            Self::Audio => super::metrics::Metrics::HTTP_REQUEST_AUDIO_GENERATIONS,
        }
    }
}

struct DecodedMediaRequest {
    prompt: String,
    resolution_index: usize,
    n: usize,
    seed: Option<u64>,
    total_steps: u32,
    core_parameters: CoreParameters,
}

fn decode_request(
    body: Value,
    contract: &PreparedContract,
    outputs: &OutputCatalog,
    max_n: usize,
    kind: MediaKind,
) -> Result<DecodedMediaRequest> {
    let bounds = contract.iteration_bounds.ok_or_else(|| {
        Error::admission(
            AdmissionError::Feature,
            format!(
                "{} generation is not supported by this model core",
                kind.label()
            ),
        )
    })?;
    let object = body.as_object().ok_or_else(|| {
        Error::admission(
            AdmissionError::Invalid,
            "request body must be a JSON object",
        )
    })?;
    if let Some(model) = object.get("model")
        && !model.is_null()
        && !model.is_string()
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "model must be a string",
        ));
    }
    let prompt = object
        .get("prompt")
        .and_then(Value::as_str)
        .filter(|prompt| !prompt.is_empty())
        .ok_or_else(|| {
            Error::admission(
                AdmissionError::Invalid,
                "prompt is required and must be a nonempty string",
            )
        })?
        .to_owned();
    let size = match object.get("size") {
        None | Some(Value::Null) => None,
        Some(Value::String(size)) => Some(size.as_str()),
        Some(_) => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "size must be a WxH string",
            ));
        }
    };
    let resolution_index = outputs.resolve_index(kind.modality(), size)?;
    let n = match object.get("n") {
        None | Some(Value::Null) => 1usize,
        Some(value) => value
            .as_u64()
            .and_then(|count| usize::try_from(count).ok())
            .filter(|&count| count > 0 && count <= max_n)
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("n must be between 1 and {max_n}"),
                )
            })?,
    };
    if let Some(format) = object.get("output_format") {
        match format {
            Value::Null => {}
            Value::String(format) if format == kind.output_format() => {}
            Value::String(format) => {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "unsupported output_format '{format}'; supported format: {}",
                        kind.output_format()
                    ),
                ));
            }
            _ => {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "output_format must be a string",
                ));
            }
        }
    }
    if object.get("stream").is_some_and(|stream| !stream.is_null()) {
        match object.get("stream") {
            Some(Value::Bool(false)) => {}
            Some(Value::Bool(true)) => {
                return Err(Error::admission(
                    AdmissionError::Feature,
                    format!("stream is not supported for {} generation", kind.label()),
                ));
            }
            _ => {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "stream must be a boolean",
                ));
            }
        }
    }
    if object
        .get("partial_images")
        .is_some_and(|value| !value.is_null() && value != &Value::from(0))
    {
        return Err(Error::admission(
            AdmissionError::Feature,
            "partial_images is only supported for image generation",
        ));
    }
    for unsupported in [
        "response_format",
        "output_compression",
        "quality",
        "style",
        "background",
        "moderation",
        "input_fidelity",
    ] {
        if object.get(unsupported).is_some_and(|value| !value.is_null()) {
            return Err(Error::admission(
                AdmissionError::Feature,
                format!("{unsupported} is not supported for {} generation", kind.label()),
            ));
        }
    }
    match object.get("negative_prompt") {
        None | Some(Value::Null) => {}
        Some(Value::String(text)) if text.is_empty() => {}
        Some(Value::String(_)) => {
            return Err(Error::admission(
                AdmissionError::Feature,
                "negative_prompt is not supported",
            ));
        }
        Some(_) => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "negative_prompt must be a string",
            ));
        }
    }
    let seed = match object.get("seed") {
        None | Some(Value::Null) => None,
        Some(value) => Some(value.as_u64().ok_or_else(|| {
            Error::admission(
                AdmissionError::Invalid,
                "seed must be a nonnegative 64-bit integer",
            )
        })?),
    };
    let total_steps = match object.get("num_inference_steps") {
        None | Some(Value::Null) => bounds.default_steps,
        Some(value) => {
            let steps = value
                .as_u64()
                .and_then(|steps| u32::try_from(steps).ok())
                .filter(|&steps| steps >= bounds.min_steps && steps <= bounds.max_steps)
                .ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "num_inference_steps is outside supported range {}..={}",
                            bounds.min_steps, bounds.max_steps
                        ),
                    )
                })?;
            steps
        }
    };
    let core_parameters = resolve_diffusion_core_parameters(contract, object)?;
    Ok(DecodedMediaRequest {
        prompt,
        resolution_index,
        n,
        seed,
        total_steps,
        core_parameters,
    })
}

pub(super) async fn video(
    state: State<Arc<HttpState>>,
    ingress: Extension<Arc<OwnedSemaphorePermit>>,
    request: Request,
) -> Response {
    generate(state, ingress, request, MediaKind::Video).await
}

pub(super) async fn audio(
    state: State<Arc<HttpState>>,
    ingress: Extension<Arc<OwnedSemaphorePermit>>,
    request: Request,
) -> Response {
    generate(state, ingress, request, MediaKind::Audio).await
}

async fn generate(
    State(state): State<Arc<HttpState>>,
    Extension(ingress): Extension<Arc<OwnedSemaphorePermit>>,
    request: Request,
    kind: MediaKind,
) -> Response {
    state.runtime.metrics().http_requests[kind.metric_index()].fetch_add(1, Ordering::Relaxed);
    let id = format!(
        "{}-{:016x}-{}",
        kind.label(),
        state.run,
        state.ids.fetch_add(1, Ordering::Relaxed)
    );
    let outputs = match state.output_catalog() {
        Ok(outputs) => outputs,
        Err(failure) => return rejection(&state, &id, "admission", failure),
    };
    let encoding = request
        .headers()
        .get(header::CONTENT_ENCODING)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    let bytes = match read_request_body(request.into_body(), state.max_body_bytes).await {
        Ok(bytes) => bytes,
        Err((status, message)) => {
            return with_request_id(http::error(Protocol::Chat, status, message), &id);
        }
    };
    let body = match http::decode_body(&bytes, &encoding, state.max_body_bytes) {
        Ok(body) => body,
        Err((status, message)) => {
            return with_request_id(http::error(Protocol::Chat, status, message), &id);
        }
    };
    let decoded = match decode_request(
        body,
        &state.runtime.config().contract,
        outputs,
        state.ingress_capacity,
        kind,
    ) {
        Ok(decoded) => decoded,
        Err(failure) => return rejection(&state, &id, "decode", failure),
    };
    let extra_ingress = if decoded.n > 1 {
        match state
            .ingress_slots
            .clone()
            .try_acquire_many_owned((decoded.n - 1) as u32)
        {
            Ok(permits) => Some(permits),
            Err(_) => {
                return with_request_id(
                    http::error(
                        Protocol::Chat,
                        StatusCode::TOO_MANY_REQUESTS,
                        "native generation admission is full",
                    ),
                    &id,
                );
            }
        }
    } else {
        None
    };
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
    let prompt = decoded.prompt.clone();
    let prompt_tokens = match tokio::task::spawn_blocking(move || -> Result<Vec<u32>> {
        let _permit = frontend_permit;
        frontend.render_prompt(&prompt)
    })
    .await
    {
        Ok(Ok(tokens)) => tokens,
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
    };
    let contract = &state.runtime.config().contract;
    if prompt_tokens
        .iter()
        .any(|&token| token as usize >= contract.input_vocabulary)
    {
        return rejection(
            &state,
            &id,
            "prepare",
            Error::admission(
                AdmissionError::Invalid,
                "prompt token exceeds model input vocabulary",
            ),
        );
    }
    if prompt_tokens
        .iter()
        .any(|token| contract.frontend.rejected_tokens.contains(token))
    {
        return rejection(
            &state,
            &id,
            "prepare",
            Error::admission(
                AdmissionError::Invalid,
                "prompt contains an input token outside the prepared frontend contract",
            ),
        );
    }
    let mut requests = Vec::with_capacity(decoded.n);
    for index in 0..decoded.n {
        requests.push(DiffusionRequest {
            prompt_tokens: prompt_tokens.clone(),
            prompt_positions: Vec::new(),
            vision_token_indices: Vec::new(),
            vision_images: Vec::new(),
            resolution_index: decoded.resolution_index,
            total_steps: decoded.total_steps,
            partial_images: 0,
            seed: decoded
                .seed
                .map_or_else(os_random_seed, |seed| seed.wrapping_add(index as u64)),
            core_parameters: decoded.core_parameters.clone(),
        });
    }
    let generations = match state.generate_diffusion(requests) {
        Ok(generations) => generations,
        Err(failure) => return rejection(&state, &id, "admission", failure),
    };
    binary_response(&state, id, generations, kind, ingress, extra_ingress).await
}

struct EncodedMedia {
    content_type: &'static str,
    bytes: Vec<u8>,
}

async fn binary_response(
    state: &HttpState,
    id: String,
    generations: Vec<DiffusionGeneration>,
    kind: MediaKind,
    _ingress: Arc<OwnedSemaphorePermit>,
    _extra_ingress: Option<OwnedSemaphorePermit>,
) -> Response {
    let count = generations.len();
    let mut active: Vec<Option<DiffusionGeneration>> = generations.into_iter().map(Some).collect();
    let mut encoded: Vec<Option<EncodedMedia>> = (0..count).map(|_| None).collect();
    let mut remaining = count;
    let mut tasks = futures_util::stream::FuturesUnordered::new();
    while remaining > 0 || !tasks.is_empty() {
        tokio::select! {
            biased;
            Some(result) = tasks.next(), if !tasks.is_empty() => {
                match result {
                    Ok((index, Ok(media))) => encoded[index] = Some(media),
                    Ok((_, Err(error))) => {
                        drop(active);
                        return rejection(state, &id, "encode", error);
                    }
                    Err(_) => {
                        drop(active);
                        return rejection(
                            state,
                            &id,
                            "encode",
                            Error::execution(ExecutionError::Worker, "media encoding worker failed"),
                        );
                    }
                }
            }
            Some((index, event)) = next_optional_generation_event(&mut active), if remaining > 0 => {
                match event {
                    Some(DiffusionEvent::Progress { .. } | DiffusionEvent::Preview(_)) => {}
                    Some(DiffusionEvent::CompletedMedia(media)) => {
                        let matches_kind = matches!(
                            (kind, &media),
                            (MediaKind::Video, DecodedMedia::Video { .. })
                                | (MediaKind::Audio, DecodedMedia::Audio { .. })
                        );
                        if !matches_kind {
                            drop(active);
                            return rejection(
                                state,
                                &id,
                                "generation",
                                Error::execution(
                                    ExecutionError::Completion,
                                    format!("{} route received a mismatched media terminal output", kind.label()),
                                ),
                            );
                        }
                        remaining -= 1;
                        active[index] = None;
                        tasks.push(tokio::task::spawn_blocking(move || {
                            (index, encode_media(media))
                        }));
                    }
                    Some(DiffusionEvent::Completed(_)) => {
                        drop(active);
                        return rejection(
                            state,
                            &id,
                            "generation",
                            Error::execution(
                                ExecutionError::Completion,
                                format!("{} route received an image terminal output", kind.label()),
                            ),
                        );
                    }
                    Some(DiffusionEvent::Error(error)) => {
                        drop(active);
                        return rejection(state, &id, "generation", error);
                    }
                    None => {
                        let error = active[index]
                            .take()
                            .map(|generation| generation.failure())
                            .unwrap_or_else(|| {
                                Error::execution(
                                    ExecutionError::Worker,
                                    "diffusion worker closed without completing media",
                                )
                            });
                        drop(active);
                        return rejection(state, &id, "generation", error);
                    }
                }
            }
        }
    }
    let encoded = encoded
        .into_iter()
        .map(|media| {
            media.ok_or_else(|| {
                Error::execution(
                    ExecutionError::Worker,
                    "media generation completed without an encoded payload",
                )
            })
        })
        .collect::<Result<Vec<_>>>();
    let encoded = match encoded {
        Ok(encoded) => encoded,
        Err(error) => return rejection(state, &id, "encode", error),
    };
    if encoded.len() == 1 {
        let media = encoded.into_iter().next().unwrap();
        return with_request_id(
            ([(header::CONTENT_TYPE, media.content_type)], media.bytes).into_response(),
            &id,
        );
    }
    let boundary = format!("flare-{id}");
    match stream_multipart(&boundary, encoded) {
        Ok(body) => with_request_id(
            (
                [(
                    header::CONTENT_TYPE,
                    format!("multipart/mixed; boundary={boundary}"),
                )],
                body,
            )
                .into_response(),
            &id,
        ),
        Err(error) => rejection(state, &id, "encode", error),
    }
}

fn stream_multipart(boundary: &str, items: Vec<EncodedMedia>) -> Result<Body> {
    if boundary.is_empty()
        || !boundary
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"-_".contains(&byte))
    {
        return Err(Error::execution(
            ExecutionError::Completion,
            "invalid multipart boundary",
        ));
    }
    let boundary = boundary.to_owned();
    let stream = async_stream::stream! {
        for item in items {
            let header = format!(
                "--{boundary}\r\nContent-Type: {}\r\nContent-Length: {}\r\n\r\n",
                item.content_type,
                item.bytes.len()
            );
            yield Ok::<Bytes, std::convert::Infallible>(Bytes::from(header));
            yield Ok(Bytes::from(item.bytes));
            yield Ok(Bytes::from_static(b"\r\n"));
        }
        yield Ok(Bytes::from(format!("--{boundary}--\r\n")));
    };
    Ok(Body::from_stream(stream))
}

fn encode_media(media: DecodedMedia) -> Result<EncodedMedia> {
    match media {
        DecodedMedia::Video {
            frames,
            width,
            height,
            rate_hz,
            bytes,
        } => Ok(EncodedMedia {
            content_type: "video/x-msvideo",
            bytes: encode_avi(frames, width, height, rate_hz, &bytes)?,
        }),
        DecodedMedia::Audio {
            channels,
            samples,
            rate_hz,
            bytes,
        } => Ok(EncodedMedia {
            content_type: "audio/wav",
            bytes: encode_wav(channels, samples, rate_hz, &bytes)?,
        }),
    }
}

fn media_error(message: impl Into<String>) -> Error {
    Error::execution(ExecutionError::Completion, message)
}

fn push_u16(bytes: &mut Vec<u8>, value: u16) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_fourcc(bytes: &mut Vec<u8>, value: &[u8; 4]) {
    bytes.extend_from_slice(value);
}

fn checked_u32(value: usize, label: &str) -> Result<u32> {
    u32::try_from(value).map_err(|_| media_error(format!("{label} exceeds RIFF size limits")))
}

fn encode_wav(channels: u32, samples: u32, rate_hz: u32, pcm: &[u8]) -> Result<Vec<u8>> {
    if channels == 0 || samples == 0 || rate_hz == 0 {
        return Err(media_error(
            "audio output dimensions and rate must be positive",
        ));
    }
    let channels_u16 = u16::try_from(channels)
        .map_err(|_| media_error("audio channel count exceeds WAV limits"))?;
    let data_bytes = (channels as usize)
        .checked_mul(samples as usize)
        .and_then(|values| values.checked_mul(4))
        .ok_or_else(|| media_error("audio output byte extent overflow"))?;
    if pcm.len() != data_bytes {
        return Err(media_error(
            "audio output byte length does not match its shape",
        ));
    }
    if pcm
        .chunks_exact(4)
        .any(|bytes| !f32::from_le_bytes(bytes.try_into().unwrap()).is_finite())
    {
        return Err(media_error(
            "audio output contains NaN or infinite PCM samples",
        ));
    }
    let data_u32 = checked_u32(data_bytes, "audio data")?;
    // WAVE_FORMAT_IEEE_FLOAT (0x0003) requires an 18-byte fmt chunk (cbSize=0) and a 12-byte fact chunk.
    let riff_size = 50usize
        .checked_add(data_bytes)
        .ok_or_else(|| media_error("WAV container size overflow"))?;
    let riff_u32 = checked_u32(riff_size, "WAV container")?;
    let block_align = channels_u16
        .checked_mul(4)
        .ok_or_else(|| media_error("audio block alignment exceeds WAV limits"))?;
    let byte_rate = rate_hz
        .checked_mul(u32::from(block_align))
        .ok_or_else(|| media_error("audio byte rate exceeds WAV limits"))?;
    let mut wav = Vec::with_capacity(riff_size + 8);
    push_fourcc(&mut wav, b"RIFF");
    push_u32(&mut wav, riff_u32);
    push_fourcc(&mut wav, b"WAVE");
    push_fourcc(&mut wav, b"fmt ");
    push_u32(&mut wav, 18);
    push_u16(&mut wav, 3);
    push_u16(&mut wav, channels_u16);
    push_u32(&mut wav, rate_hz);
    push_u32(&mut wav, byte_rate);
    push_u16(&mut wav, block_align);
    push_u16(&mut wav, 32);
    push_u16(&mut wav, 0);
    push_fourcc(&mut wav, b"fact");
    push_u32(&mut wav, 4);
    push_u32(&mut wav, samples);
    push_fourcc(&mut wav, b"data");
    push_u32(&mut wav, data_u32);
    // The contract stores planar [C,S] data. WAV stores one interleaved frame per sample.
    if channels == 1 {
        wav.extend_from_slice(pcm);
    } else {
        for sample in 0..samples as usize {
            for channel in 0..channels as usize {
                let offset = (channel * samples as usize + sample) * 4;
                wav.extend_from_slice(&pcm[offset..offset + 4]);
            }
        }
    }
    Ok(wav)
}

fn encode_avi(frames: u32, width: u32, height: u32, rate_hz: u32, rgb: &[u8]) -> Result<Vec<u8>> {
    if frames == 0 || width == 0 || height == 0 || rate_hz == 0 {
        return Err(media_error(
            "video output dimensions and rate must be positive",
        ));
    }
    if width > i16::MAX as u32 || height > i16::MAX as u32 {
        return Err(media_error(
            "video dimensions exceed uncompressed AVI limits",
        ));
    }
    let source_frame = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| media_error("video frame extent overflow"))?;
    let source_bytes = source_frame
        .checked_mul(frames as usize)
        .ok_or_else(|| media_error("video output byte extent overflow"))?;
    if rgb.len() != source_bytes {
        return Err(media_error(
            "video output byte length does not match its shape",
        ));
    }
    let row_bytes = (width as usize)
        .checked_mul(3)
        .ok_or_else(|| media_error("video row extent overflow"))?;
    let stride = row_bytes
        .checked_add(3)
        .map(|row| row & !3)
        .ok_or_else(|| media_error("video stride overflow"))?;
    let frame_bytes = stride
        .checked_mul(height as usize)
        .ok_or_else(|| media_error("AVI frame extent overflow"))?;
    let frame_u32 = checked_u32(frame_bytes, "AVI frame")?;
    let movi_payload = (8usize + frame_bytes)
        .checked_mul(frames as usize)
        .ok_or_else(|| media_error("AVI movie extent overflow"))?;
    let movi_size = 4usize
        .checked_add(movi_payload)
        .ok_or_else(|| media_error("AVI movie size overflow"))?;
    let index_bytes = 16usize
        .checked_mul(frames as usize)
        .ok_or_else(|| media_error("AVI index extent overflow"))?;
    let hdrl_size = 192usize;
    let riff_size = 4usize
        .checked_add(8 + hdrl_size)
        .and_then(|size| size.checked_add(8 + movi_size))
        .and_then(|size| size.checked_add(8 + index_bytes))
        .ok_or_else(|| media_error("AVI container size overflow"))?;
    let riff_u32 = checked_u32(riff_size, "AVI container")?;
    let movi_u32 = checked_u32(movi_size, "AVI movie")?;
    let index_u32 = checked_u32(index_bytes, "AVI index")?;
    let microseconds = ((1_000_000u64 + u64::from(rate_hz) / 2) / u64::from(rate_hz)).max(1);
    let max_byte_rate = u64::from(frame_u32)
        .checked_mul(u64::from(rate_hz))
        .ok_or_else(|| media_error("video byte rate overflow"))?
        .min(u64::from(u32::MAX)) as u32;
    let mut avi = Vec::with_capacity(riff_size + 8);
    push_fourcc(&mut avi, b"RIFF");
    push_u32(&mut avi, riff_u32);
    push_fourcc(&mut avi, b"AVI ");
    push_fourcc(&mut avi, b"LIST");
    push_u32(&mut avi, hdrl_size as u32);
    push_fourcc(&mut avi, b"hdrl");
    push_fourcc(&mut avi, b"avih");
    push_u32(&mut avi, 56);
    for value in [
        microseconds as u32,
        max_byte_rate,
        0,
        0x10,
        frames,
        0,
        1,
        frame_u32,
        width,
        height,
        0,
        0,
        0,
        0,
    ] {
        push_u32(&mut avi, value);
    }
    push_fourcc(&mut avi, b"LIST");
    push_u32(&mut avi, 116);
    push_fourcc(&mut avi, b"strl");
    push_fourcc(&mut avi, b"strh");
    push_u32(&mut avi, 56);
    push_fourcc(&mut avi, b"vids");
    push_fourcc(&mut avi, b"DIB ");
    push_u32(&mut avi, 0);
    push_u16(&mut avi, 0);
    push_u16(&mut avi, 0);
    for value in [0, 1, rate_hz, 0, frames, frame_u32, u32::MAX, 0] {
        push_u32(&mut avi, value);
    }
    for value in [0u16, 0, width as u16, height as u16] {
        push_u16(&mut avi, value);
    }
    push_fourcc(&mut avi, b"strf");
    push_u32(&mut avi, 40);
    for value in [40, width, height] {
        push_u32(&mut avi, value);
    }
    push_u16(&mut avi, 1);
    push_u16(&mut avi, 24);
    push_u32(&mut avi, 0);
    for value in [frame_u32, 0, 0, 0, 0] {
        push_u32(&mut avi, value);
    }
    push_fourcc(&mut avi, b"LIST");
    push_u32(&mut avi, movi_u32);
    push_fourcc(&mut avi, b"movi");
    let row_padding = stride - row_bytes;
    for frame in rgb.chunks_exact(source_frame) {
        push_fourcc(&mut avi, b"00db");
        push_u32(&mut avi, frame_u32);
        for row in frame.chunks_exact(row_bytes).rev() {
            for pixel in row.chunks_exact(3) {
                avi.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
            }
            avi.resize(avi.len() + row_padding, 0);
        }
    }
    push_fourcc(&mut avi, b"idx1");
    push_u32(&mut avi, index_u32);
    let mut offset = 4u32;
    for _ in 0..frames {
        push_fourcc(&mut avi, b"00db");
        push_u32(&mut avi, 0x10);
        push_u32(&mut avi, offset);
        push_u32(&mut avi, frame_u32);
        offset = offset
            .checked_add(8 + frame_u32)
            .ok_or_else(|| media_error("AVI index offset overflow"))?;
    }
    Ok(avi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn field(bytes: &[u8], offset: usize) -> u32 {
        u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
    }

    #[test]
    fn wav_preserves_float_pcm_and_rejects_nonfinite_samples() {
        let pcm = [0.0f32, 0.5, -0.5, 1.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        let wav = encode_wav(2, 2, 48000, &pcm).unwrap();
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(field(&wav, 4) as usize + 8, wav.len());
        assert_eq!(&wav[20..22], &3u16.to_le_bytes());
        assert_eq!(&wav[22..24], &2u16.to_le_bytes());
        assert_eq!(field(&wav, 24), 48000);
        assert_eq!(field(&wav, 28), 48000 * 8);
        assert_eq!(field(&wav, 16), 18);
        assert_eq!(&wav[36..38], &0u16.to_le_bytes());
        assert_eq!(&wav[38..42], b"fact");
        assert_eq!(field(&wav, 42), 4);
        assert_eq!(field(&wav, 46), 2);
        assert_eq!(&wav[50..54], b"data");
        let samples: Vec<_> = wav[58..]
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        assert_eq!(samples, [0.0, -0.5, 0.5, 1.0]);
        assert_eq!(&encode_wav(1, 4, 48000, &pcm).unwrap()[58..], pcm);
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let bytes = invalid.to_le_bytes();
            let mut bad = pcm.clone();
            bad[0..4].copy_from_slice(&bytes);
            assert!(encode_wav(2, 2, 48000, &bad).is_err());
        }
        assert!(encode_wav(2, 2, 48000, &pcm[..pcm.len() - 1]).is_err());
        assert!(encode_wav(0, 2, 48000, &pcm).is_err());
    }

    #[test]
    fn avi_frames_are_bottom_up_bgr_with_exact_rate_and_index() {
        let rgb = [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
        ];
        let avi = encode_avi(2, 2, 2, 24, &rgb).unwrap();
        assert_eq!(&avi[0..4], b"RIFF");
        assert_eq!(&avi[8..12], b"AVI ");
        assert_eq!(field(&avi, 4) as usize + 8, avi.len());
        let strh = avi.windows(4).position(|window| window == b"strh").unwrap();
        assert_eq!(field(&avi, strh + 28), 1);
        assert_eq!(field(&avi, strh + 32), 24);
        assert_eq!(field(&avi, strh + 40), 2);
        let movi = avi.windows(4).position(|window| window == b"movi").unwrap();
        assert_eq!(&avi[movi + 4..movi + 8], b"00db");
        assert_eq!(
            &avi[movi + 12..movi + 28],
            &[9, 8, 7, 12, 11, 10, 0, 0, 3, 2, 1, 6, 5, 4, 0, 0]
        );
        assert_eq!(&avi[movi + 28..movi + 32], b"00db");
        assert_eq!(
            &avi[movi + 36..movi + 52],
            &[21, 20, 19, 24, 23, 22, 0, 0, 15, 14, 13, 18, 17, 16, 0, 0]
        );
        assert!(avi.windows(4).any(|window| window == b"idx1"));
        assert!(encode_avi(2, 2, 2, 0, &rgb).is_err());
        assert!(encode_avi(2, 2, 2, 24, &rgb[..rgb.len() - 1]).is_err());
    }

    #[tokio::test]
    async fn video_route_serves_avi_and_advertises_its_endpoint() {
        use crate::{
            model::contract::OutputKind,
            server::{
                diffusion_runtime::tests::test_media_manifest_and_config,
                images::tests::{diffusion_http_app_for_manifest, send_json},
            },
        };
        let (manifest, config) = test_media_manifest_and_config(OutputKind::VideoRgbU8);
        let (addr, serving, runtime, _) = diffusion_http_app_for_manifest(manifest, config).await;
        let (status, headers, body) = send_json(
            addr,
            "POST",
            "/v1/videos/generations",
            Some(json!({ "prompt": "cat", "num_inference_steps": 1, "seed": 7 })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        assert!(
            headers
                .to_ascii_lowercase()
                .contains("content-type: video/x-msvideo")
        );
        assert_eq!(&body[..4], b"RIFF");
        assert_eq!(&body[8..12], b"AVI ");
        let strh = body
            .windows(4)
            .position(|window| window == b"strh")
            .unwrap();
        assert_eq!(field(&body, strh + 28), 1);
        assert_eq!(field(&body, strh + 32), 24);
        assert_eq!(field(&body, strh + 40), 2);
        let (status, _, body) = send_json(addr, "GET", "/v1/model/info", None).await;
        assert_eq!(status, StatusCode::OK);
        let info: Value = serde_json::from_slice(&body).unwrap();
        assert!(
            info["data"][0]["model_info"]["supported_endpoints"]
                .as_array()
                .unwrap()
                .contains(&json!("/v1/videos/generations"))
        );
        runtime.close();
        serving.abort();
    }

    #[tokio::test]
    async fn audio_route_serves_finite_wav_and_rejects_invalid_requests() {
        use crate::{
            model::contract::OutputKind,
            server::{
                diffusion_runtime::tests::test_media_manifest_and_config,
                images::tests::{diffusion_http_app_for_manifest, send_json},
            },
        };
        let (manifest, config) = test_media_manifest_and_config(OutputKind::AudioPcmF32);
        let (addr, serving, runtime, _) = diffusion_http_app_for_manifest(manifest, config).await;
        let (status, headers, body) = send_json(
            addr,
            "POST",
            "/v1/audio/generations",
            Some(json!({ "prompt": "cat", "num_inference_steps": 1, "seed": 9 })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        assert!(
            headers
                .to_ascii_lowercase()
                .contains("content-type: audio/wav")
        );
        assert_eq!(&body[..4], b"RIFF");
        assert_eq!(&body[8..12], b"WAVE");
        assert_eq!(&body[20..22], &3u16.to_le_bytes());
        assert_eq!(field(&body, 24), 48000);
        assert_eq!(&body[38..42], b"fact");
        assert_eq!(&body[50..54], b"data");
        assert_eq!(body[58..].len() % 4, 0);
        assert!(
            body[58..]
                .chunks_exact(4)
                .all(|sample| f32::from_le_bytes(sample.try_into().unwrap()).is_finite())
        );
        for request in [
            json!({ "prompt": "cat", "stream": true }),
            json!({ "prompt": "cat", "size": "16x16" }),
            json!({ "prompt": "cat", "num_inference_steps": 0 }),
            json!({ "prompt": "cat", "n": 0 }),
            json!({ "prompt": "cat", "output_format": "mp3" }),
        ] {
            let (status, _, body) =
                send_json(addr, "POST", "/v1/audio/generations", Some(request)).await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{}",
                String::from_utf8_lossy(&body)
            );
            let error: Value = serde_json::from_slice(&body).unwrap();
            assert!(error["error"]["code"].is_string());
        }
        let (status, _, body) = send_json(
            addr,
            "POST",
            "/v1/videos/generations",
            Some(json!({ "prompt": "cat" })),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(String::from_utf8_lossy(&body).contains("video generation is not supported"));
        runtime.close();
        serving.abort();
    }

    #[tokio::test]
    async fn multiple_videos_use_length_delimited_multipart() {
        use crate::{
            model::contract::OutputKind,
            server::{
                diffusion_runtime::tests::test_media_manifest_and_config,
                images::tests::{diffusion_http_app_for_manifest, send_json},
            },
        };
        let (manifest, config) = test_media_manifest_and_config(OutputKind::VideoRgbU8);
        let (addr, serving, runtime, _) = diffusion_http_app_for_manifest(manifest, config).await;
        let (status, headers, body) = send_json(
            addr,
            "POST",
            "/v1/videos/generations",
            Some(json!({ "prompt": "cat", "n": 2, "num_inference_steps": 1 })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        assert!(
            headers
                .to_ascii_lowercase()
                .contains("content-type: multipart/mixed; boundary=")
        );
        assert_eq!(
            body.windows(4).filter(|window| *window == b"00db").count(),
            8
        );
        assert_eq!(
            body.windows(4).filter(|window| *window == b"RIFF").count(),
            2
        );
        assert!(body.ends_with(b"--\r\n"));
        runtime.close();
        serving.abort();
    }

    #[tokio::test]
    async fn multipart_frames_every_item_with_length_and_terminal_boundary() {
        let body = stream_multipart(
            "flare-test",
            vec![
                EncodedMedia {
                    content_type: "video/x-msvideo",
                    bytes: vec![1, 2],
                },
                EncodedMedia {
                    content_type: "audio/wav",
                    bytes: vec![3],
                },
            ],
        )
        .unwrap();
        let bytes = axum::body::to_bytes(body, usize::MAX).await.unwrap();
        let text = String::from_utf8_lossy(&bytes);
        assert!(
            text.starts_with(
                "--flare-test\r\nContent-Type: video/x-msvideo\r\nContent-Length: 2\r\n"
            )
        );
        assert!(text.contains("Content-Type: audio/wav\r\nContent-Length: 1\r\n"));
        assert!(bytes.ends_with(b"--flare-test--\r\n"));
        assert!(stream_multipart("bad boundary", vec![]).is_err());
    }

    #[test]
    fn avi_stream_header_sets_variable_sample_size_zero() {
        let rgb = vec![128u8; 2 * 4 * 4 * 3];
        let avi = encode_avi(2, 4, 4, 24, &rgb).unwrap();
        let strh = avi
            .windows(4)
            .position(|window| window == b"strh")
            .expect("AVI must contain strh chunk");
        // strh payload starts at strh + 8; dwSampleSize sits at payload offset 44.
        assert_eq!(field(&avi, strh + 8 + 44), 0);
    }

    #[tokio::test]
    async fn media_routes_increment_metrics_and_reject_unsupported_fields() {
        use crate::{
            model::contract::OutputKind,
            server::{
                diffusion_runtime::tests::test_media_manifest_and_config,
                images::tests::{diffusion_http_app_for_manifest, send_json},
            },
        };

        for (kind, route, metric_api) in [
            (
                OutputKind::VideoRgbU8,
                "/v1/videos/generations",
                "videos_generations",
            ),
            (
                OutputKind::AudioPcmF32,
                "/v1/audio/generations",
                "audio_generations",
            ),
        ] {
            let (manifest, config) = test_media_manifest_and_config(kind);
            let (addr, serving, runtime, _) =
                diffusion_http_app_for_manifest(manifest, config).await;

            for field_name in [
                "response_format",
                "output_compression",
                "quality",
                "style",
                "background",
                "moderation",
                "input_fidelity",
            ] {
                let mut payload = json!({ "prompt": "cat" });
                payload[field_name] = json!("value");
                let (status, _, body) = send_json(addr, "POST", route, Some(payload)).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{route} {field_name}");
                let err: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(err["error"]["code"], "unsupported_feature", "{field_name}");
            }

            let metrics = runtime.metrics().render();
            assert!(
                metrics.contains(&format!(
                    "flare_http_requests_total{{api=\"{metric_api}\"}} 7\n"
                )),
                "missing counter for {metric_api}: {metrics}"
            );

            runtime.close();
            serving.abort();
        }
    }
}
