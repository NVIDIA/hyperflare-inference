/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Model discovery uses the same effective configuration as request admission.

use crate::{
    AdmissionError, Error, Result,
    execution::{AdapterCohort, AdapterSpec},
    model::{CoreCapabilities, Modality, ModelConfig},
};
use axum::{
    Json, RequestExt, Router,
    extract::{Path, Request, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

type ScopeProvider = Arc<dyn Fn() -> Option<super::runtime::PoolScopeInfo> + Send + Sync>;

pub(super) struct ModelCatalog {
    card: Value,
    model_info: Value,
    names: HashSet<String>,
    ollama_model: Value,
    ollama_info: Value,
    scope_provider: Option<ScopeProvider>,
}

pub(super) fn response_name<'a>(model: &'a ModelConfig, served_names: &'a [String]) -> &'a str {
    served_names
        .iter()
        .find(|name| !name.is_empty())
        .map(String::as_str)
        .unwrap_or(&model.model_id)
}

pub(super) fn model_names(model: &ModelConfig, served_names: &[String]) -> Vec<String> {
    std::iter::once(&model.model_id)
        .chain(served_names)
        .filter(|name| !name.is_empty())
        .cloned()
        .collect()
}

impl ModelCatalog {
    pub(super) fn new(
        model: &ModelConfig,
        capabilities: &CoreCapabilities,
        served_names: &[String],
        thinking_token_budget: Option<u32>,
    ) -> Self {
        // The timestamp describes this serving instance, not the source checkpoint.
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let id = response_name(model, served_names);
        let names = model_names(model, served_names).into_iter().collect();
        // One card represents the loaded model; its other names only resolve lookups.
        // Bootstrap validated these capacities before serving; a text-only core has none.
        let limits = model
            .contract
            .vision
            .enabled()
            .then(|| {
                super::config::image_limits(
                    &model.contract.vision,
                    model.limits.max_sequence_tokens,
                )
                .ok()
            })
            .flatten();
        let core_parameters: Vec<_> = model
            .contract
            .core_parameters
            .iter()
            .map(|parameter| {
                let range = parameter.range.map(|range| {
                    crate::model::contract::CoreParameterRange {
                        min: crate::model::contract::canonical_core_parameter(range.min),
                        max: crate::model::contract::canonical_core_parameter(range.max),
                    }
                });
                json!({
                    "name": &parameter.name,
                    "default": crate::model::contract::canonical_core_parameter(parameter.default_value),
                    "range": range,
                })
            })
            .collect();
        let produces_text = capabilities.produces(Modality::Text);
        let produces_image = capabilities.produces(Modality::Image);
        let produces_video = capabilities.serves_video();
        let accepts_image = capabilities.accepts(Modality::Image);
        let vocab_size = if produces_text {
            model.contract.vocabulary
        } else {
            model.contract.input_vocabulary
        };
        let mut flare = serde_json::Map::new();
        flare.insert("vocab_size".into(), json!(vocab_size));
        flare.insert("max_concurrency".into(), json!(model.limits.max_active));
        flare.insert("core_parameters".into(), json!(core_parameters));
        if produces_text {
            flare.insert("max_top_logprobs".into(), json!(model.max_top_logprobs));
            flare.insert(
                "prefill_chunk_size".into(),
                json!(model.limits.prefill_chunk_size),
            );
            flare.insert("default_max_tokens".into(), json!(model.max_new_tokens));
            flare.insert("sampling_defaults".into(), json!(model.sampling_defaults));
            flare.insert(
                "thinking_token_budget".into(),
                json!(thinking_token_budget),
            );
            flare.insert("sampling_ranges".into(), json!(model.sampling_ranges));
        }
        if accepts_image || produces_text {
            flare.insert(
                "max_images_per_prompt".into(),
                json!(limits.map_or(0, |l| l.max_images)),
            );
            flare.insert(
                "max_image_tokens_per_prompt".into(),
                json!(limits.map_or(0, |l| l.max_image_tokens_per_prompt())),
            );
            flare.insert(
                "image_feature_window_tokens".into(),
                json!(model.contract.vision.features_per_request),
            );
            flare.insert(
                "max_image_tokens_per_image".into(),
                json!(limits.map_or(0, |l| l.max_image_tokens_per_image())),
            );
            flare.insert(
                "max_image_pixels".into(),
                json!(limits.map_or(0, |l| l.max_input_pixels)),
            );
            flare.insert(
                "max_image_bytes".into(),
                json!(limits.map_or(0, |l| l.max_encoded_bytes)),
            );
        }
        if produces_image {
            let resolutions: Vec<String> = capabilities
                .image_outputs
                .iter()
                .map(|variant| format!("{}x{}", variant.width, variant.height))
                .collect();
            let default_resolution = capabilities
                .default_image_output()
                .map(|variant| format!("{}x{}", variant.width, variant.height))
                .unwrap_or_default();
            flare.insert("resolutions".into(), json!(resolutions));
            flare.insert("default_resolution".into(), json!(default_resolution));
            flare.insert("image_editing".into(), json!(capabilities.image_editing));
            flare.insert("preview_images".into(), json!(capabilities.preview_images));
        }
        if produces_video {
            let video_variants: Vec<Value> = capabilities
                .video_outputs
                .iter()
                .map(|variant| {
                    json!({
                        "size": format!("{}x{}", variant.width, variant.height),
                        "width": variant.width,
                        "height": variant.height,
                        "frames": variant.frames,
                        "fps": variant.fps,
                        "seconds": super::videos::format_video_seconds(variant.frames, variant.fps),
                        "has_audio": variant.audio.is_some(),
                        "default": variant.default_variant,
                    })
                })
                .collect();
            let default_variant = capabilities.default_video_output();
            let default_video_size = default_variant
                .map(|variant| format!("{}x{}", variant.width, variant.height))
                .unwrap_or_default();
            let default_video_seconds = default_variant
                .map(|variant| super::videos::format_video_seconds(variant.frames, variant.fps))
                .unwrap_or_default();
            flare.insert("video_variants".into(), json!(video_variants));
            flare.insert("default_video_size".into(), json!(default_video_size));
            flare.insert("default_video_seconds".into(), json!(default_video_seconds));
            flare.insert("video_i2v".into(), json!(capabilities.image_editing));
        }
        if let Some(dim) = capabilities.embedding_dim {
            flare.insert("embedding_dim".into(), json!(dim));
        }
        if let Some(dim) = capabilities.score_dim {
            flare.insert("score_dim".into(), json!(dim));
        }
        if let Some(bounds) = capabilities.iteration_bounds {
            flare.insert(
                "steps".into(),
                json!({
                    "default": bounds.default_steps,
                    "min": bounds.min_steps,
                    "max": bounds.max_steps,
                }),
            );
        }
        let input_modalities: Vec<&str> = capabilities
            .input_modalities
            .iter()
            .map(|modality| modality.as_str())
            .collect();
        let output_modalities: Vec<&str> = capabilities
            .output_modalities
            .iter()
            .map(|modality| modality.as_str())
            .collect();
        let architecture = json!({
            "modality": format!("{}->{}", input_modalities.join("+"), output_modalities.join("+")),
            "input_modalities": &input_modalities,
            "output_modalities": &output_modalities,
        });
        flare.insert("input_modalities".into(), json!(&input_modalities));
        flare.insert("output_modalities".into(), json!(&output_modalities));
        let flare_metadata = Value::Object(flare);
        // Match vLLM's ModelCard / ModelPermission wire fields while
        // advertising only features supported by this server.
        let card = json!({
            "id": id,
            "object": "model",
            "created": created,
            "owned_by": "local",
            "root": model.model_id,
            "parent": null,
            "max_model_len": model.limits.max_sequence_tokens,
            "architecture": architecture,
            "permission": [{
                "id": format!("modelperm-{created}-0"),
                "object": "model_permission",
                "created": created,
                "allow_create_engine": false,
                "allow_sampling": produces_text,
                "allow_logprobs": capabilities.logprobs && model.max_top_logprobs != 0,
                "allow_search_indices": false,
                "allow_view": true,
                "allow_fine_tuning": false,
                "organization": "*",
                "group": null,
                "is_blocking": false,
            }],
            "flare": flare_metadata,
        });
        let dedicated_transcription = capabilities.is_dedicated_audio_transcription();
        let mode = if dedicated_transcription {
            "audio_transcription"
        } else if produces_text {
            "chat"
        } else if produces_image {
            "image_generation"
        } else if produces_video {
            "video_generation"
        } else if capabilities.serves_audio_speech() {
            "audio_speech"
        } else if capabilities.serves_embeddings() {
            "embedding"
        } else if capabilities.serves_rerank() {
            "rerank"
        } else {
            "chat"
        };
        let mut supported_endpoints = Vec::new();
        if produces_text && !dedicated_transcription {
            supported_endpoints.extend([
                "/v1/chat/completions",
                "/v1/responses",
                "/v1/messages",
                "/v1/completions",
            ]);
        }
        if produces_image {
            supported_endpoints.push("/v1/images/generations");
            if capabilities.image_editing {
                supported_endpoints.push("/v1/images/edits");
            }
        }
        if produces_video {
            supported_endpoints.push("/v1/videos");
        }
        if capabilities.serves_audio_speech() {
            supported_endpoints.push("/v1/audio/speech");
            supported_endpoints.push("/v1/audio/voices");
        }
        if capabilities.serves_embeddings() {
            supported_endpoints.push("/v1/embeddings");
        }
        if capabilities.serves_rerank() {
            supported_endpoints.push("/v1/rerank");
            supported_endpoints.push("/rerank");
        }
        if capabilities.serves_audio_transcription() {
            supported_endpoints.push("/v1/audio/transcriptions");
        }
        if capabilities.serves_audio_translation() {
            supported_endpoints.push("/v1/audio/translations");
        }
        let mut info_fields = serde_json::Map::new();
        info_fields.insert("mode".into(), json!(mode));
        info_fields.insert("supported_endpoints".into(), json!(supported_endpoints));
        info_fields.insert("supports_vision".into(), json!(accepts_image));
        info_fields.insert(
            "max_input_tokens".into(),
            json!(model.limits.max_sequence_tokens),
        );
        if produces_image {
            let resolutions: Vec<String> = capabilities
                .image_outputs
                .iter()
                .map(|variant| format!("{}x{}", variant.width, variant.height))
                .collect();
            let default_resolution = capabilities
                .default_image_output()
                .map(|variant| format!("{}x{}", variant.width, variant.height))
                .unwrap_or_default();
            info_fields.insert("supported_sizes".into(), json!(resolutions));
            info_fields.insert("default_size".into(), json!(default_resolution));
        }
        if produces_video {
            let mut sizes = Vec::new();
            for variant in &capabilities.video_outputs {
                let label = format!("{}x{}", variant.width, variant.height);
                if !sizes.contains(&label) {
                    sizes.push(label);
                }
            }
            let default_video_size = capabilities
                .default_video_output()
                .map(|variant| format!("{}x{}", variant.width, variant.height))
                .unwrap_or_default();
            info_fields.insert("supported_video_sizes".into(), json!(sizes));
            info_fields.insert("default_video_size".into(), json!(default_video_size));
        }
        let model_info = json!({
            "model_name": id,
            "model_info": Value::Object(info_fields),
        });
        let mut ollama_capabilities = Vec::new();
        if produces_text && !dedicated_transcription {
            ollama_capabilities.push("completion");
        }
        if accepts_image {
            ollama_capabilities.push("vision");
        }
        if model.contract.frontend.tools.is_some() {
            ollama_capabilities.push("tools");
        }
        if model.contract.frontend.reasoning.is_some() {
            ollama_capabilities.push("thinking");
        }
        if produces_image {
            ollama_capabilities.push("image_generation");
        }
        if produces_video {
            ollama_capabilities.push("video_generation");
        }
        if capabilities.serves_audio_speech() {
            ollama_capabilities.push("audio_speech");
        }
        if capabilities.serves_embeddings() {
            ollama_capabilities.push("embedding");
        }
        if capabilities.serves_rerank() {
            ollama_capabilities.push("rerank");
        }
        if capabilities.serves_audio_transcription() {
            ollama_capabilities.push("audio_transcription");
        }
        if capabilities.serves_audio_translation() {
            ollama_capabilities.push("audio_translation");
        }
        let details = json!({
            "parent_model": "",
            "format": "flare",
            "family": "",
            "families": [],
            "parameter_size": "",
            "quantization_level": "",
        });
        let ollama_info = json!({
            "details": details,
            "capabilities": ollama_capabilities,
            "model_info": {
                "general.name": id,
                "flare.context_length": model.limits.max_sequence_tokens,
                "flare.vocab_size": vocab_size,
            },
        });
        // Discovery clients cache /api/show by digest, including across server restarts.
        let mut digest = Sha256::new();
        digest.update(model.identity);
        digest.update(ollama_info.to_string().as_bytes());
        let ollama_model = json!({
            "name": id,
            "model": id,
            "modified_at": "0001-01-01T00:00:00Z",
            "size": 0,
            "digest": format!("{:x}", digest.finalize()),
            "details": details,
        });
        Self {
            card,
            model_info,
            names,
            ollama_model,
            ollama_info,
            scope_provider: None,
        }
    }

    pub(super) fn with_scope_provider(
        mut self,
        provider: impl Fn() -> Option<super::runtime::PoolScopeInfo> + Send + Sync + 'static,
    ) -> Self {
        self.scope_provider = Some(Arc::new(provider));
        self
    }

    pub(super) fn accepts(&self, name: &str) -> bool {
        self.names.contains(name)
    }
}

pub(super) fn parse_request_adapters(
    object: &serde_json::Map<String, Value>,
) -> Result<Vec<AdapterSpec>> {
    let Some(raw) = object.get("adapters") else {
        return Ok(Vec::new());
    };
    if raw.is_null() {
        return Ok(Vec::new());
    }
    let items = raw.as_array().ok_or_else(|| {
        Error::admission(
            AdmissionError::Invalid,
            "adapters must be an array of {id, scale?} objects",
        )
    })?;
    let mut specs = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let entry = item.as_object().ok_or_else(|| {
            Error::admission(
                AdmissionError::Invalid,
                format!("adapters[{idx}] must be a JSON object with an 'id' field"),
            )
        })?;
        for key in entry.keys() {
            if key != "id" && key != "scale" {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "adapters[{idx}] contains unsupported field '{key}'; supported fields: id, scale"
                    ),
                ));
            }
        }
        let id = entry
            .get("id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("adapters[{idx}].id must be a nonempty string"),
                )
            })?
            .to_owned();
        let scale = match entry.get("scale") {
            None | Some(Value::Null) => None,
            Some(value) => {
                let number = value.as_f64().ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("adapters[{idx}].scale must be a finite number"),
                    )
                })?;
                let narrowed = number as f32;
                if !narrowed.is_finite() || (number != 0.0 && narrowed == 0.0) {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!("adapters[{idx}].scale is outside the finite FP32 range"),
                    ));
                }
                Some(narrowed)
            }
        };
        specs.push(AdapterSpec { id, scale });
    }
    Ok(specs)
}

pub(super) const ADAPTER_SWITCH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(600);

fn require_adapter_controller_for_specs<'a>(
    controller: Option<&'a Arc<dyn crate::execution::AdapterController>>,
    specs: &[AdapterSpec],
) -> Result<Option<&'a Arc<dyn crate::execution::AdapterController>>> {
    if specs.is_empty() {
        return Ok(None);
    }
    controller.map(Some).ok_or_else(|| {
        Error::admission(
            AdmissionError::Feature,
            "dynamic adapters are not configured for this server",
        )
    })
}

pub(super) fn resolve_request_cohort_sync(
    controller: Option<&Arc<dyn crate::execution::AdapterController>>,
    specs: &[AdapterSpec],
) -> Result<AdapterCohort> {
    let Some(ctrl) = require_adapter_controller_for_specs(controller, specs)? else {
        return Ok(AdapterCohort::base());
    };
    ctrl.resolve_cohort(specs)
}

pub(super) async fn resolve_request_cohort(
    controller: Option<&Arc<dyn crate::execution::AdapterController>>,
    specs: &[AdapterSpec],
) -> Result<AdapterCohort> {
    let Some(ctrl) = require_adapter_controller_for_specs(controller, specs)? else {
        return Ok(AdapterCohort::base());
    };
    let ctrl = Arc::clone(ctrl);
    let owned_specs = specs.to_vec();
    tokio::task::spawn_blocking(move || ctrl.resolve_cohort(&owned_specs))
        .await
        .map_err(|error| {
            Error::execution(
                crate::ExecutionError::Worker,
                format!("adapter cohort resolution task failed: {error}"),
            )
        })?
}

/// Reconcile dynamic adapter weights onto `AdapterCohort::base()` after a recoverable Level-2
/// VMM sleep rollback on a multi-host cluster.
///
/// - When `peers_need_base_sync` is `true` (`sleep_peers(Level2)` itself returned a recoverable
///   `Error::Admission(_)`), restores both peer ranks and rank 0 to Base via
///   [`apply_cohort_coordinated`] so every rank converges onto Base regardless of whether any peer
///   slept and woke onto Base before rejecting.
/// - When `peers_need_base_sync` is `false` (all peers already woke from Level-2 onto Base after
///   rank 0 rejected sleep), restores only rank 0's local [`AdapterController`] to Base.
///
/// Any reconciliation failure returns `Error::Execution(ExecutionError::Worker)` so the caller
/// fails closed rather than resuming serving with mismatched adapter weights across ranks.
pub(super) fn reconcile_level2_sleep_rollback_adapters(
    adapter_controller: Option<&dyn crate::execution::AdapterController>,
    peers_need_base_sync: bool,
    cause: &Error,
    mut apply_peers: impl FnMut(
        &AdapterCohort,
        std::time::Duration,
    ) -> Result<Option<crate::execution::AdapterSwitchOutcome>>,
) -> Result<()> {
    let Some(controller) = adapter_controller else {
        return Ok(());
    };
    if controller.active_cohort().is_base() {
        return Ok(());
    }
    let base = AdapterCohort::base();
    if peers_need_base_sync {
        if let Err((rb_err, _)) =
            apply_cohort_coordinated(controller, &base, |target, timeout| {
                apply_peers(target, timeout)
            })
        {
            return Err(Error::execution(
                crate::ExecutionError::Worker,
                format!(
                    "level-2 sleep rollback failed to reconcile adapter weights to base after peer rejection ({cause}): {rb_err}"
                ),
            ));
        }
    } else if let Err(rb_err) = controller.apply_cohort(&base) {
        return Err(Error::execution(
            crate::ExecutionError::Worker,
            format!(
                "level-2 sleep rollback failed to restore rank 0 adapter weights to base after rank 0 rejected ({cause}): {rb_err}"
            ),
        ));
    }
    Ok(())
}

/// Apply `target` across peer ranks (when multi-host) and local ranks with symmetric rollback to
/// `AdapterCohort::base()` on recoverable failure so all ranks stay on the same cohort.
///
/// On error, returns `(error, recoverable)` where `recoverable == true` guarantees every rank
/// remains drained, unpoisoned, and synchronized on `controller.active_cohort()`, and
/// `recoverable == false` always returns `Error::Execution(_)` so admin drain callers classify
/// the failure as fatal.
pub(super) fn apply_cohort_coordinated(
    controller: &dyn crate::execution::AdapterController,
    target: &AdapterCohort,
    mut apply_peers: impl FnMut(
        &AdapterCohort,
        std::time::Duration,
    ) -> Result<Option<crate::execution::AdapterSwitchOutcome>>,
) -> std::result::Result<crate::execution::AdapterSwitchOutcome, (Error, bool)> {
    let unrecoverable = |err: Error, context: &str| -> (Error, bool) {
        let err = match err {
            Error::Execution(_) => err,
            other => Error::execution(
                crate::ExecutionError::Worker,
                format!("{context}: {other}"),
            ),
        };
        (err, false)
    };
    let peer_outcome = match apply_peers(target, ADAPTER_SWITCH_TIMEOUT) {
        Ok(outcome) => outcome,
        Err(peer_err) => {
            if matches!(peer_err, Error::Admission(_)) {
                if !target.is_base() && !controller.active_cohort().is_base() {
                    if let Err(local_rb_err) = controller.apply_cohort(&AdapterCohort::base()) {
                        return Err((
                            Error::execution(
                                crate::ExecutionError::Worker,
                                format!(
                                    "local base-weight rollback failed after peer adapter rejection ({peer_err}): {local_rb_err}"
                                ),
                            ),
                            false,
                        ));
                    }
                }
                return Err((peer_err, true));
            }
            return Err(unrecoverable(peer_err, "peer adapter switch failed"));
        }
    };
    match controller.apply_cohort(target) {
        Ok(mut local_out) => {
            if let Some(peer_out) = peer_outcome {
                local_out.switched |= peer_out.switched;
                local_out.restored_base |= peer_out.restored_base;
                local_out.reloaded_bytes = local_out
                    .reloaded_bytes
                    .saturating_add(peer_out.reloaded_bytes);
                local_out.phases_executed = local_out
                    .phases_executed
                    .saturating_add(peer_out.phases_executed);
            }
            Ok(local_out)
        }
        Err(local_err) => {
            if controller.is_poisoned() || controller.has_undrained_work() {
                return Err(unrecoverable(
                    local_err,
                    "adapter controller poisoned or undrained during switch",
                ));
            }
            if peer_outcome.is_some() {
                if target.is_base() {
                    if !controller.active_cohort().is_base() {
                        return Err(unrecoverable(
                            local_err,
                            "rank-0 failed to restore base weights after peers restored base",
                        ));
                    }
                    return Err((local_err, true));
                }
                if let Err(peer_rb_err) =
                    apply_peers(&AdapterCohort::base(), ADAPTER_SWITCH_TIMEOUT)
                {
                    return Err((
                        Error::execution(
                            crate::ExecutionError::Worker,
                            format!(
                                "peer base-weight rollback failed after rank-0 adapter rejection ({local_err}): {peer_rb_err}"
                            ),
                        ),
                        false,
                    ));
                }
                if !controller.active_cohort().is_base() {
                    if let Err(local_rb_err) = controller.apply_cohort(&AdapterCohort::base()) {
                        return Err((
                            Error::execution(
                                crate::ExecutionError::Worker,
                                format!(
                                    "local base-weight rollback failed after rank-0 adapter rejection ({local_err}): {local_rb_err}"
                                ),
                            ),
                            false,
                        ));
                    }
                }
            }
            Err((local_err, true))
        }
    }
}

pub(super) async fn list_adapters(State(state): State<Arc<super::HttpState>>) -> Response {
    let Some(ctrl) = state.runtime.adapter_controller() else {
        return Json(json!({
            "object": "list",
            "data": [],
            "active_cohort": [],
        }))
        .into_response();
    };
    let result = tokio::task::spawn_blocking(move || -> Result<(AdapterCohort, Vec<crate::execution::AdapterDescriptor>)> {
        let active = ctrl.active_cohort();
        let adapters = ctrl.list_adapters()?;
        Ok((active, adapters))
    })
    .await;
    let listed = match result {
        Ok(res) => res,
        Err(error) => Err(Error::execution(
            crate::ExecutionError::Worker,
            format!("adapter listing task failed: {error}"),
        )),
    };
    match listed {
        Ok((active, adapters)) => {
            let active_cohort: Vec<Value> = active
                .entries()
                .iter()
                .map(|entry| {
                    let core_id: String = entry.core_id.iter().map(|b| format!("{b:02x}")).collect();
                    json!({
                        "id": entry.id,
                        "adapter_name": entry.adapter_name,
                        "core_id": core_id,
                        "scale": entry.scale,
                    })
                })
                .collect();
            Json(json!({
                "object": "list",
                "data": adapters,
                "active_cohort": active_cohort,
            }))
            .into_response()
        }
        Err(error) => {
            let (status, body) = super::http::failure_body(&state, super::protocol::Protocol::Chat, error);
            (status, Json(body)).into_response()
        }
    }
}

pub(super) fn router_with_catalog<S>(catalog: Arc<ModelCatalog>) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    Router::new()
        .route("/v1/models", get(list))
        // A wildcard also accepts repository IDs such as organization/model.
        .route("/v1/models/{*model}", get(retrieve))
        .route("/v1/model/info", get(model_info))
        .route("/model/info", get(model_info))
        .route("/api/tags", get(ollama_list))
        .route("/api/show", post(ollama_show))
        .with_state(catalog)
}

#[cfg(test)]
pub(super) fn router<S>(
    model: &ModelConfig,
    capabilities: &CoreCapabilities,
    served_names: &[String],
    thinking_token_budget: Option<u32>,
) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    router_with_catalog(Arc::new(ModelCatalog::new(
        model,
        capabilities,
        served_names,
        thinking_token_budget,
    )))
}

async fn ollama_list(State(catalog): State<Arc<ModelCatalog>>) -> Json<Value> {
    Json(json!({"models": [&catalog.ollama_model]}))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShowRequest {
    model: String,
    #[serde(default, rename = "verbose")]
    _verbose: bool,
}

fn is_json_content_type(headers: &axum::http::HeaderMap) -> bool {
    let Some(raw) = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
    else {
        return false;
    };
    let essence = raw.split(';').next().unwrap_or("").trim().as_bytes();
    essence.eq_ignore_ascii_case(b"application/json")
        || (essence.len() > 17
            && essence[..12].eq_ignore_ascii_case(b"application/")
            && essence[essence.len() - 5..].eq_ignore_ascii_case(b"+json"))
}

async fn ollama_show(
    State(catalog): State<Arc<ModelCatalog>>,
    request: Request,
) -> Response {
    if !is_json_content_type(request.headers()) {
        return (
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            Json(json!({"error": "Expected request with `Content-Type: application/json`"})),
        )
            .into_response();
    }
    let body = match super::read_bounded_body(
        request.into_limited_body(),
        super::CONTROL_MAX_BODY_BYTES,
        super::CONTROL_BODY_READ_TIMEOUT,
    )
    .await
    {
        Ok(bytes) => bytes,
        Err((status, message)) => {
            return (status, Json(json!({"error": message}))).into_response();
        }
    };
    let request: ShowRequest = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(error) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": error.to_string()})),
            )
                .into_response();
        }
    };
    if request.model.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "model is required"})),
        )
            .into_response();
    }
    if catalog.names.contains(&request.model) {
        Json(catalog.ollama_info.clone()).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(json!({
                "error": format!("model '{}' not found", request.model),
            })),
        )
            .into_response()
    }
}

async fn list(State(catalog): State<Arc<ModelCatalog>>) -> Json<Value> {
    Json(json!({"object": "list", "data": [&catalog.card]}))
}

async fn model_info(State(catalog): State<Arc<ModelCatalog>>) -> Json<Value> {
    let mut entry = catalog.model_info.clone();
    if let Some(provider) = catalog.scope_provider.clone()
        && let Ok(Some(scope)) = tokio::task::spawn_blocking(move || provider()).await
        && let Some(object) = entry.as_object_mut()
    {
        object.insert(
            "flare".into(),
            json!({
                "selene": {
                    "attached": scope.selene_attached,
                    "ready": scope.selene_ready,
                    "scope_id": scope.selene_scope_id.as_ref().map(|id| super::prefill_grpc::format_hex(id)),
                    "offload_identity": scope.offload_identity.as_ref().map(|id| super::prefill_grpc::format_hex(id)),
                    "compression": super::prefill_grpc::compression_label(scope.compression),
                }
            }),
        );
    }
    Json(json!({"data": [entry]}))
}

pub(super) fn model_not_found_body(model: &str) -> Value {
    json!({"error": {
        "message": format!("The model `{model}` does not exist."),
        "type": "invalid_request_error",
        "param": "model",
        "code": "model_not_found",
    }})
}

async fn retrieve(State(catalog): State<Arc<ModelCatalog>>, Path(model): Path<String>) -> Response {
    if catalog.names.contains(&model) {
        Json(catalog.card.clone()).into_response()
    } else {
        (StatusCode::NOT_FOUND, Json(model_not_found_body(&model))).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        model::{SamplingParameters, VisionCapabilities},
        scheduler::SchedulerLimits,
    };
    use std::{
        io::{Read, Write},
        net::{SocketAddr, TcpStream},
        time::Duration,
    };

    fn config() -> ModelConfig {
        ModelConfig {
            completion_token_capacity: 16,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 16384,
            contract: crate::model::PreparedContract {
                vocabulary: 1024,
                input_vocabulary: 1024,
                ..crate::model::testing::metadata()
            },
            identity: [0; 32],
            model_id: "organization/model".into(),
            limits: SchedulerLimits {
                request_slots: 4,
                max_active: 3,
                max_sequence_tokens: 8192,
                prefill_chunk_size: 512,
                pages: 64,
                snapshots: 8,
            },
            eos_token_ids: vec![2],
            sampling_ranges: Default::default(),
            sampling_defaults: SamplingParameters {
                temperature: 0.75,
                top_p: 1.,
                top_k: -1,
                ..Default::default()
            },
            max_new_tokens: 2048,
            speculative_widths: vec![],
            speculative_fixed_width: None,
            speculative_token_capacity: 512,
            decode_weight_bytes: 0,
            device_pages: None,
        }
    }

    fn capabilities_for(model: &ModelConfig) -> CoreCapabilities {
        let manifest = crate::model::testing::manifest(model);
        CoreCapabilities::from_contract(&model.contract, &manifest).unwrap()
    }

    #[test]
    fn metadata_reports_effective_limits_and_prepared_modalities() {
        let mut model = config();
        let text = ModelCatalog::new(&model, &capabilities_for(&model), &[], None).card;
        assert_eq!(text["max_model_len"], 8192);
        assert_eq!(text["flare"]["max_concurrency"], 3);
        assert_eq!(text["flare"]["prefill_chunk_size"], 512);
        assert_eq!(text["flare"]["vocab_size"], 1024);
        assert_eq!(text["flare"]["default_max_tokens"], 2048);
        assert_eq!(text["flare"]["thinking_token_budget"], Value::Null);
        assert!(text["flare"].get("reasoning_effort").is_none());
        assert_eq!(
            text["flare"]["sampling_defaults"],
            json!(model.sampling_defaults)
        );
        assert_eq!(
            text["flare"]["sampling_ranges"],
            json!(model.sampling_ranges)
        );
        assert_eq!(text["flare"]["core_parameters"], json!([]));
        // A declared reasoning-effort vocabulary is a continuation-service capability; the
        // OpenAI model card carries no entry for it.
        let mut declared = config();
        declared.contract.frontend.reasoning_effort =
            Some(crate::model::contract::EnumValues {
                values: vec!["low".into(), "high".into()],
                default_value: "high".into(),
            });
        let declared_card =
            ModelCatalog::new(&declared, &capabilities_for(&declared), &[], None).card;
        assert!(declared_card["flare"].get("reasoning_effort").is_none());
        model.contract.core_parameters = vec![
            crate::model::contract::CoreParameter {
                name: "gain".into(),
                default_value: -0.,
                range: Some(crate::model::contract::CoreParameterRange {
                    min: -0.,
                    max: 1.,
                }),
            },
            crate::model::contract::CoreParameter {
                name: "residual_gain".into(),
                default_value: 0.25,
                range: None,
            },
        ];
        let parameter_card =
            ModelCatalog::new(&model, &capabilities_for(&model), &[], None).card;
        assert_eq!(
            parameter_card["flare"]["core_parameters"],
            json!([
                {"name":"gain","default":0.,"range":{"min":0.,"max":1.}},
                {"name":"residual_gain","default":0.25,"range":null},
            ])
        );
        assert_eq!(
            parameter_card["flare"]["core_parameters"][0]["default"]
                .as_f64()
                .unwrap()
                .to_bits(),
            0.0f64.to_bits()
        );
        assert_eq!(text["flare"]["input_modalities"], json!(["text"]));
        assert_eq!(text["flare"]["output_modalities"], json!(["text"]));
        assert_eq!(
            text["architecture"],
            json!({
                "modality": "text->text",
                "input_modalities": ["text"],
                "output_modalities": ["text"],
            })
        );
        assert_eq!(text["flare"]["max_images_per_prompt"], 0);
        assert_eq!(text["flare"]["max_image_tokens_per_image"], 0);
        assert_eq!(text["flare"]["max_image_pixels"], 0);
        assert_eq!(text["flare"]["max_image_bytes"], 0);
        assert_eq!(text["permission"][0]["allow_logprobs"], false);
        assert_eq!(text["permission"][0]["allow_sampling"], true);
        assert_eq!(text["permission"][0]["allow_fine_tuning"], false);
        assert!(text["created"].as_u64().unwrap() > 0);
        assert_eq!(text["permission"][0]["created"], text["created"]);

        assert_eq!(text["flare"]["max_top_logprobs"], 0);
        model.max_top_logprobs = crate::execution::MAX_TOP_LOGPROBS;
        let logprobs = ModelCatalog::new(&model, &capabilities_for(&model), &[], None).card;
        assert_eq!(logprobs["permission"][0]["allow_logprobs"], true);
        assert_eq!(
            logprobs["flare"]["max_top_logprobs"],
            crate::execution::MAX_TOP_LOGPROBS
        );
        model.limits.max_sequence_tokens = 4096;
        model.contract.vision = VisionCapabilities {
            feature_slots: 4,
            max_images: 4,
            features_per_request: 256,
            patches_per_feature: 4,
            patch_capacities: vec![1024],
            patch_features: 0,
        };
        let vision = ModelCatalog::new(&model, &capabilities_for(&model), &[], None).card;
        assert_eq!(vision["max_model_len"], 4096);
        assert_eq!(
            vision["flare"]["input_modalities"],
            json!(["text", "image"])
        );
        assert_eq!(
            vision["architecture"],
            json!({
                "modality": "text+image->text",
                "input_modalities": ["text", "image"],
                "output_modalities": ["text"],
            })
        );
        assert_eq!(
            vision["flare"]["max_images_per_prompt"],
            model.limits.max_sequence_tokens
        );
        assert_eq!(
            vision["flare"]["max_image_tokens_per_prompt"],
            model.limits.max_sequence_tokens
        );
        assert_eq!(vision["flare"]["image_feature_window_tokens"], 256);
        // One image fits the smaller of one graph's patches and the live feature window.
        assert_eq!(vision["flare"]["max_image_tokens_per_image"], 256);
        assert_eq!(vision["flare"]["max_image_pixels"], 64 * 1024 * 1024);
        assert_eq!(vision["flare"]["max_image_bytes"], 32 * 1024 * 1024);
    }

    #[test]
    fn discovery_uses_the_first_nonempty_alias_or_checkpoint_id() {
        for (aliases, expected) in [
            (vec![], "organization/model"),
            (vec!["", ""], "organization/model"),
            (vec!["", "alias", "alias", "other"], "alias"),
            (vec!["organization/model", "alias"], "organization/model"),
        ] {
            let aliases = aliases.into_iter().map(String::from).collect::<Vec<_>>();
            let model = config();
            let catalog = ModelCatalog::new(&model, &capabilities_for(&model), &aliases, None);
            assert_eq!(catalog.card["id"], expected);
            assert_eq!(catalog.card["root"], "organization/model");
            assert!(catalog.names.contains("organization/model"));
            assert!(!catalog.names.contains(""));
            assert!(
                aliases
                    .iter()
                    .filter(|name| !name.is_empty())
                    .all(|name| catalog.names.contains(name))
            );
        }
    }

    fn get(address: SocketAddr, path: &str) -> (u16, Value) {
        request(address, "GET", path, "")
    }

    fn request(address: SocketAddr, method: &str, path: &str, body: &str) -> (u16, Value) {
        let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(5)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let request = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(request.as_bytes()).unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let (headers, body) = response.split_once("\r\n\r\n").unwrap();
        assert!(headers.contains("application/json"));
        let status = headers.split_whitespace().nth(1).unwrap().parse().unwrap();
        (status, serde_json::from_str(body).unwrap())
    }

    #[test]
    fn ollama_capabilities_follow_prepared_frontend_and_vision() {
        use crate::model::contract::{
            ReasoningParser, ReasoningParserKind, ToolParser, ToolParserKind,
        };
        for vision in [false, true] {
            for tools in [false, true] {
                for thinking in [false, true] {
                    let mut model = config();
                    if vision {
                        model.contract.vision = VisionCapabilities {
                            feature_slots: 4,
                            max_images: 4,
                            features_per_request: 256,
                            patches_per_feature: 4,
                            patch_capacities: vec![1024],
                            patch_features: 0,
                        };
                    }
                    model.contract.frontend.tools = tools.then(|| ToolParser {
                        kind: ToolParserKind::QwenCoder,
                        wrapping_newlines: 0,
                        tag_separator: String::new(),
                        open: String::new(),
                        close: String::new(),
                        args_marker: String::new(),
                        call_id_marker: String::new(),
                    });
                    model.contract.frontend.reasoning = thinking.then(|| ReasoningParser {
                        kind: ReasoningParserKind::ThinkTags,
                        open: "<think>".into(),
                        close: "</think>".into(),
                        wrapping_newlines: 0,
                        terminal_markers: vec![],
                    });
                    let catalog = ModelCatalog::new(&model, &capabilities_for(&model), &[], None);
                    let capabilities = catalog.ollama_info["capabilities"].as_array().unwrap();
                    assert!(capabilities.contains(&json!("completion")));
                    assert_eq!(capabilities.contains(&json!("vision")), vision);
                    assert_eq!(capabilities.contains(&json!("tools")), tools);
                    assert_eq!(capabilities.contains(&json!("thinking")), thinking);
                    assert_eq!(
                        capabilities.len(),
                        1 + vision as usize + tools as usize + thinking as usize
                    );
                }
            }
        }
    }

    #[test]
    fn ollama_digest_invalidates_cached_metadata() {
        let mut model = config();
        let caps = capabilities_for(&model);
        let original = ModelCatalog::new(&model, &caps, &[], None).ollama_model["digest"].clone();
        assert_eq!(
            original,
            ModelCatalog::new(&model, &caps, &[], None).ollama_model["digest"]
        );
        model.limits.max_sequence_tokens /= 2;
        let reduced = ModelCatalog::new(&model, &caps, &[], None).ollama_model["digest"].clone();
        assert_ne!(original, reduced);
        model.identity[0] = 1;
        assert_ne!(
            reduced,
            ModelCatalog::new(&model, &caps, &[], None).ollama_model["digest"]
        );
        let fresh = config();
        assert_ne!(
            original,
            ModelCatalog::new(&fresh, &capabilities_for(&fresh), &["alias".into()], None)
                .ollama_model["digest"]
        );
    }

    #[tokio::test]
    async fn ollama_http_discovery_resolves_aliases_and_validates_requests() {
        let aliases = [
            "alias",
            "organization/model",
            "alias",
            "",
            "alias with space",
        ]
        .map(String::from);
        let model = config();
        let router = router::<()>(&model, &capabilities_for(&model), &aliases, None)
            .layer(axum::extract::DefaultBodyLimit::max(1024));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let result = tokio::task::spawn_blocking(move || {
            let (status, tags) = get(address, "/api/tags");
            assert_eq!(status, 200);
            let models = tags["models"].as_array().unwrap();
            assert_eq!(models.len(), 1);
            let model = &models[0];
            assert_eq!(model["name"], "alias");
            assert_eq!(model["model"], "alias");
            assert_eq!(model["details"]["format"], "flare");
            for field in ["family", "parameter_size", "quantization_level"] {
                assert!(model["details"][field].is_string());
            }
            assert_eq!(model["modified_at"], "0001-01-01T00:00:00Z");
            assert_eq!(model["size"], 0);
            assert_eq!(model["digest"].as_str().unwrap().len(), 64);
            let show = |body: Value| request(address, "POST", "/api/show", &body.to_string());
            let (status, info) = show(json!({"model": "alias"}));
            assert_eq!(status, 200);
            assert_eq!(info["details"], model["details"]);
            assert_eq!(info["capabilities"], json!(["completion"]));
            assert_eq!(info["model_info"]["general.name"], "alias");
            assert_eq!(info["model_info"]["flare.context_length"], 8192);
            assert_eq!(info["model_info"]["flare.vocab_size"], 1024);
            for name in ["organization/model", "alias with space"] {
                assert_eq!(
                    show(json!({"model": name, "verbose": true})),
                    (200, info.clone())
                );
            }
            assert_eq!(get(address, "/api/tags").1, tags);
            for body in [
                json!({}),
                json!({"model": ""}),
                json!({"model": null}),
                json!({"model": 1}),
                json!({"model": "alias", "verbose": "true"}),
                json!({"model": "alias", "options": {"num_ctx": 1}}),
            ] {
                let (status, error) = show(body);
                assert_eq!(status, 400);
                assert!(error["error"].is_string());
            }
            let (status, error) = show(json!({"model": "unknown"}));
            assert_eq!(status, 404);
            assert!(error["error"].as_str().unwrap().contains("unknown"));
            assert_eq!(request(address, "POST", "/api/show", "{").0, 400);
            assert_eq!(show(json!({"model": "x".repeat(2048)})).0, 413);
        })
        .await;
        serving.abort();
        result.unwrap();
    }

    #[tokio::test]
    async fn ollama_show_enforces_control_body_limit_even_under_large_default_limit() {
        let model = config();
        let router = router::<()>(&model, &capabilities_for(&model), &["alias".into()], None)
            .layer(axum::extract::DefaultBodyLimit::max(1024 * 1024));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let result = tokio::task::spawn_blocking(move || {
            let oversized = json!({"model": "x".repeat(super::super::CONTROL_MAX_BODY_BYTES + 128)});
            let (status, _) = request(address, "POST", "/api/show", &oversized.to_string());
            assert_eq!(status, 413);
        })
        .await;
        serving.abort();
        result.unwrap();
    }

    #[tokio::test]
    async fn http_discovery_and_lookup_share_cards_and_handle_repository_ids() {
        let aliases = [
            "alias",
            "organization/model",
            "alias",
            "",
            "alias with space",
        ]
        .map(String::from);
        let model = config();
        let router = router::<()>(&model, &capabilities_for(&model), &aliases, Some(1536));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let result = tokio::task::spawn_blocking(move || {
            let (status, list) = get(address, "/v1/models");
            assert_eq!(status, 200);
            assert_eq!(list["object"], "list");
            let cards = list["data"].as_array().unwrap();
            assert_eq!(cards.len(), 1);
            let card = &cards[0];
            assert_eq!(card["id"], "alias");
            assert_eq!(card["object"], "model");
            assert_eq!(card["owned_by"], "local");
            assert_eq!(card["root"], "organization/model");
            assert_eq!(card.get("parent"), Some(&Value::Null));
            assert_eq!(card["max_model_len"], 8192);
            assert_eq!(card["flare"]["thinking_token_budget"], 1536);
            assert_eq!(card["permission"][0]["object"], "model_permission");
            for path in [
                "/v1/models/organization/model",
                "/v1/models/organization%2Fmodel",
                "/v1/models/alias",
                "/v1/models/alias%20with%20space",
            ] {
                let (status, retrieved) = get(address, path);
                assert_eq!(status, 200, "{path}");
                assert_eq!(&retrieved, card);
            }
            assert_eq!(get(address, "/v1/models").1, list);
            let (status, info) = get(address, "/v1/model/info");
            assert_eq!(status, 200);
            assert_eq!(info["data"][0]["model_name"], "alias");
            assert_eq!(info["data"][0]["model_info"]["mode"], "chat");
            assert_eq!(
                info["data"][0]["model_info"]["supported_endpoints"],
                json!([
                    "/v1/chat/completions",
                    "/v1/responses",
                    "/v1/messages",
                    "/v1/completions"
                ])
            );
            assert_eq!(info["data"][0]["model_info"]["supports_vision"], false);
            assert_eq!(info["data"][0]["model_info"]["max_input_tokens"], 8192);
            assert_eq!(get(address, "/model/info"), (200, info));
            for path in ["/v1/models/unknown", "/v1/models/organization/model/extra"] {
                let (status, error) = get(address, path);
                assert_eq!(status, 404);
                assert_eq!(error["error"]["type"], "invalid_request_error");
                assert_eq!(error["error"]["param"], "model");
                assert_eq!(error["error"]["code"], "model_not_found");
            }
        })
        .await;
        serving.abort();
        result.unwrap();
    }

    #[test]
    fn video_catalog_advertises_video_variants_endpoints_and_i2v() {
        let model = config();
        let caps = CoreCapabilities {
            input_modalities: vec![Modality::Text, Modality::Image],
            output_modalities: vec![Modality::Video, Modality::Audio],
            logprobs: false,
            prompt_logprobs: false,
            image_editing: true,
            preview_images: false,
            image_outputs: vec![],
            audio_outputs: vec![],
            embedding_dim: None,
            score_dim: None,
            speech: None,
            transcription: None,
            video_outputs: vec![crate::model::VideoOutputVariant {
                graph_name: "decode_720p".into(),
                graph_index: 2,
                buffer: "video_out".into(),
                kind: crate::model::contract::OutputKind::VideoNv12U8,
                width: 1280,
                height: 720,
                frames: 121,
                fps: 24,
                patch_tokens: 4096,
                default_variant: true,
                audio: Some(crate::model::AudioOutputSpec {
                    buffer: "audio_out".into(),
                    sample_rate: 24_000,
                    channels: 2,
                    samples_per_channel: 121_000,
                }),
            }],
            iteration_bounds: Some(crate::model::contract::IterationBounds {
                default_steps: 20,
                min_steps: 4,
                max_steps: 50,
            }),
        };
        let catalog = ModelCatalog::new(&model, &caps, &[], None);
        assert_eq!(catalog.model_info["model_info"]["mode"], "video_generation");
        assert_eq!(
            catalog.model_info["model_info"]["supported_endpoints"],
            json!(["/v1/videos"])
        );
        assert_eq!(
            catalog.model_info["model_info"]["supported_video_sizes"],
            json!(["1280x720"])
        );
        assert_eq!(
            catalog.model_info["model_info"]["default_video_size"],
            "1280x720"
        );
        assert_eq!(
            catalog.ollama_info["capabilities"],
            json!(["vision", "video_generation"])
        );
        assert_eq!(catalog.card["flare"]["default_video_size"], "1280x720");
        assert_eq!(catalog.card["flare"]["default_video_seconds"], "5.04");
        assert_eq!(catalog.card["flare"]["video_i2v"], true);
        assert_eq!(
            catalog.card["flare"]["video_variants"][0],
            json!({
                "size": "1280x720",
                "width": 1280,
                "height": 720,
                "frames": 121,
                "fps": 24,
                "seconds": "5.04",
                "has_audio": true,
                "default": true,
            })
        );

        // Unimplemented VIDEO_RGB_U8 (Modality::Video with empty video_outputs) must not
        // advertise video_generation mode or /v1/videos.
        let mut rgb_only_caps = caps;
        rgb_only_caps.video_outputs.clear();
        let rgb_catalog = ModelCatalog::new(&model, &rgb_only_caps, &[], None);
        assert_ne!(
            rgb_catalog.model_info["model_info"]["mode"],
            "video_generation"
        );
        assert_eq!(
            rgb_catalog.model_info["model_info"]["supported_endpoints"],
            json!([])
        );
        assert!(!rgb_catalog.ollama_info["capabilities"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "video_generation"));
    }

    #[test]
    fn dedicated_transcription_core_advertises_audio_transcription_mode_without_chat_routes() {
        let mut model = config();
        model.contract.frontend.assistant_marker.clear();
        let caps = CoreCapabilities {
            input_modalities: vec![Modality::Text, Modality::Audio],
            output_modalities: vec![Modality::Text],
            logprobs: false,
            prompt_logprobs: false,
            image_editing: false,
            preview_images: false,
            image_outputs: Vec::new(),
            video_outputs: Vec::new(),
            audio_outputs: Vec::new(),
            speech: None,
            transcription: Some(crate::model::TranscriptionCapabilities {
                has_transcription: true,
                has_translation: true,
                binds_language_index: false,
                dedicated: true,
            }),
            iteration_bounds: None,
            embedding_dim: None,
            score_dim: None,
        };
        let dedicated = ModelCatalog::new(&model, &caps, &[], None);
        assert_eq!(
            dedicated.model_info["model_info"]["mode"],
            "audio_transcription"
        );
        assert_eq!(
            dedicated.model_info["model_info"]["supported_endpoints"],
            json!(["/v1/audio/transcriptions", "/v1/audio/translations"])
        );
        let dedicated_ollama = dedicated.ollama_info["capabilities"].as_array().unwrap();
        assert!(!dedicated_ollama.iter().any(|v| v == "completion"));
        assert!(dedicated_ollama.iter().any(|v| v == "audio_transcription"));
        assert!(dedicated_ollama.iter().any(|v| v == "audio_translation"));

        // Translation-only dedicated core advertises only /v1/audio/translations.
        let mut translate_only_caps = caps.clone();
        translate_only_caps.transcription.as_mut().unwrap().has_transcription = false;
        let translate_only = ModelCatalog::new(&model, &translate_only_caps, &[], None);
        assert_eq!(
            translate_only.model_info["model_info"]["supported_endpoints"],
            json!(["/v1/audio/translations"])
        );
        let translate_ollama = translate_only.ollama_info["capabilities"].as_array().unwrap();
        assert!(!translate_ollama.iter().any(|v| v == "audio_transcription"));
        assert!(translate_ollama.iter().any(|v| v == "audio_translation"));

        // Hybrid chat+ASR core with nonempty assistant_marker keeps mode="chat" and chat routes.
        model.contract.frontend.assistant_marker = "<|im_start|>assistant\n".into();
        let mut hybrid_caps = caps;
        hybrid_caps.transcription.as_mut().unwrap().dedicated = false;
        let hybrid = ModelCatalog::new(&model, &hybrid_caps, &[], None);
        assert_eq!(hybrid.model_info["model_info"]["mode"], "chat");
        let endpoints = hybrid.model_info["model_info"]["supported_endpoints"]
            .as_array()
            .unwrap();
        assert!(endpoints.iter().any(|v| v == "/v1/chat/completions"));
        assert!(endpoints.iter().any(|v| v == "/v1/completions"));
        assert!(endpoints.iter().any(|v| v == "/v1/audio/transcriptions"));
        assert!(endpoints.iter().any(|v| v == "/v1/audio/translations"));
        assert!(hybrid.ollama_info["capabilities"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "completion"));
    }

    #[test]
    fn parse_request_adapters_validates_entries_and_rejects_malformed_input() {
        let empty = serde_json::Map::new();
        assert!(parse_request_adapters(&empty).unwrap().is_empty());

        let parsed = parse_request_adapters(
            json!({"adapters": [{"id": "style-a"}, {"id": "style-b", "scale": 0.5}]})
                .as_object()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].id, "style-a");
        assert_eq!(parsed[0].scale, None);
        assert_eq!(parsed[1].id, "style-b");
        assert_eq!(parsed[1].scale, Some(0.5));

        assert!(
            parse_request_adapters(json!({"adapters": "bad"}).as_object().unwrap()).is_err()
        );
        assert!(
            parse_request_adapters(json!({"adapters": [{"id": ""}]}).as_object().unwrap()).is_err()
        );
        assert!(
            parse_request_adapters(
                json!({"adapters": [{"id": "a", "weight": 1.0}]})
                    .as_object()
                    .unwrap()
            )
            .is_err()
        );
        assert!(
            parse_request_adapters(
                json!({"adapters": [{"id": "a", "scale": "high"}]})
                    .as_object()
                    .unwrap()
            )
            .is_err()
        );
    }

    #[test]
    fn apply_cohort_coordinated_keeps_rank0_and_peers_synchronized_on_rejections() {
        use crate::execution::{
            AdapterCohort, AdapterController, AdapterDescriptor, AdapterSpec,
            AdapterSwitchOutcome, ResolvedAdapter,
        };
        use std::sync::Mutex;

        struct StubController {
            active: Mutex<AdapterCohort>,
            reject_core: Mutex<Option<[u8; 32]>>,
            reject_base: std::sync::atomic::AtomicBool,
        }
        impl AdapterController for StubController {
            fn list_adapters(&self) -> Result<Vec<AdapterDescriptor>> {
                Ok(Vec::new())
            }
            fn resolve_cohort(&self, _requested: &[AdapterSpec]) -> Result<AdapterCohort> {
                Ok(AdapterCohort::base())
            }
            fn active_cohort(&self) -> AdapterCohort {
                self.active.lock().unwrap().clone()
            }
            fn apply_cohort(&self, target: &AdapterCohort) -> Result<AdapterSwitchOutcome> {
                if target.is_base() && self.reject_base.load(std::sync::atomic::Ordering::Acquire) {
                    return Err(Error::admission(
                        AdmissionError::Conflict,
                        "simulated rank0 base rejection",
                    ));
                }
                if let Some(reject) = *self.reject_core.lock().unwrap()
                    && target.entries().iter().any(|e| e.core_id == reject)
                {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        "simulated rank0 missing adapter",
                    ));
                }
                let mut active = self.active.lock().unwrap();
                let switched = *active != *target;
                let restored_base = switched && !active.is_base();
                *active = target.clone();
                Ok(AdapterSwitchOutcome {
                    switched,
                    restored_base,
                    reloaded_bytes: 0,
                    phases_executed: usize::from(!target.is_base()),
                    elapsed_ms: 0.1,
                })
            }
            fn note_base_weights_restored(&self) {
                *self.active.lock().unwrap() = AdapterCohort::base();
            }
        }

        let cohort_a = AdapterCohort::from_resolved(vec![ResolvedAdapter {
            id: "a".into(),
            adapter_name: "a".into(),
            core_id: [0x11; 32],
            scale: 1.0,
        }])
        .unwrap();
        let cohort_b = AdapterCohort::from_resolved(vec![ResolvedAdapter {
            id: "b".into(),
            adapter_name: "b".into(),
            core_id: [0x22; 32],
            scale: 1.0,
        }])
        .unwrap();

        // 1. Cluster starts on cohort_a. Peers switch to cohort_b, then rank 0 rejects cohort_b
        //    pre-load (staying on cohort_a). Coordinated rollback must restore BOTH peers AND
        //    rank 0 to Base so they never diverge.
        let local = StubController {
            active: Mutex::new(cohort_a.clone()),
            reject_core: Mutex::new(Some([0x22; 32])),
            reject_base: std::sync::atomic::AtomicBool::new(false),
        };
        let mut peer_active = cohort_a.clone();
        let (err, recoverable) =
            apply_cohort_coordinated(&local, &cohort_b, |cohort, _| {
                peer_active = cohort.clone();
                Ok(Some(AdapterSwitchOutcome {
                    switched: true,
                    restored_base: true,
                    reloaded_bytes: 0,
                    phases_executed: usize::from(!cohort.is_base()),
                    elapsed_ms: 0.1,
                }))
            })
            .unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Invalid(_))));
        assert!(recoverable);
        assert_eq!(peer_active, AdapterCohort::base());
        assert_eq!(local.active_cohort(), AdapterCohort::base());

        // 2. Cluster starts on cohort_a. Peers switch to Base, then rank 0 rejects Base while
        //    remaining on cohort_a -> split Base state is unrecoverable (false) and must escalate
        //    `Error::Admission(_)` to `Error::Execution(_)` so sleep/balloon drain loops treat it
        //    as fatal.
        *local.active.lock().unwrap() = cohort_a.clone();
        local
            .reject_base
            .store(true, std::sync::atomic::Ordering::Release);
        peer_active = cohort_a.clone();
        let (err, recoverable) =
            apply_cohort_coordinated(&local, &AdapterCohort::base(), |cohort, _| {
                peer_active = cohort.clone();
                Ok(Some(AdapterSwitchOutcome {
                    switched: true,
                    restored_base: true,
                    reloaded_bytes: 0,
                    phases_executed: 0,
                    elapsed_ms: 0.1,
                }))
            })
            .unwrap_err();
        assert!(!recoverable);
        assert!(
            matches!(err, Error::Execution(crate::ExecutionError::Worker(_))),
            "unrecoverable split-Base failure must be Error::Execution, got {err:?}"
        );

        // 3. Poisoned controller returning Error::Admission(_) must also escalate to
        //    Error::Execution(_) with recoverable == false.
        struct PoisonedAdmissionController;
        impl AdapterController for PoisonedAdmissionController {
            fn list_adapters(&self) -> Result<Vec<AdapterDescriptor>> {
                Ok(Vec::new())
            }
            fn resolve_cohort(&self, _specs: &[AdapterSpec]) -> Result<AdapterCohort> {
                Ok(AdapterCohort::base())
            }
            fn active_cohort(&self) -> AdapterCohort {
                AdapterCohort::base()
            }
            fn apply_cohort(&self, _target: &AdapterCohort) -> Result<AdapterSwitchOutcome> {
                Err(Error::admission(
                    AdmissionError::Conflict,
                    "controller poisoned during sleeping reload",
                ))
            }
            fn note_base_weights_restored(&self) {}
            fn is_poisoned(&self) -> bool {
                true
            }
        }
        let (err, recoverable) = apply_cohort_coordinated(
            &PoisonedAdmissionController,
            &AdapterCohort::base(),
            |_, _| Ok(None),
        )
        .unwrap_err();
        assert!(!recoverable);
        assert!(
            matches!(err, Error::Execution(crate::ExecutionError::Worker(_))),
            "unrecoverable poisoned failure must be Error::Execution, got {err:?}"
        );
    }
}
