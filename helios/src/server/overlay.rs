/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Fail-closed model-name routing, internal core-parameter ACL enforcement,
//! and content-digest prefix-cache projection for runtime overlays.

use crate::model::{CoreParameters, ModelConfig};
use axum::http::StatusCode;
use std::collections::{BTreeMap, HashSet};

/// One runtime-loaded overlay exposed alongside the base served model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OverlayVariant {
    pub name: String,
    pub slot: u32,
    pub sha256: [u8; 32],
    pub sha256_hex: String,
}

impl OverlayVariant {
    /// Parses a validated overlay descriptor carrying a 64-character hexadecimal SHA-256 digest.
    pub fn from_hex(
        name: impl Into<String>,
        slot: u32,
        sha256_hex: impl Into<String>,
    ) -> crate::Result<Self> {
        let name = name.into();
        let sha256_hex = sha256_hex.into().to_ascii_lowercase();
        if name.is_empty()
            || name.trim() != name
            || name.starts_with('/')
            || name.chars().any(char::is_control)
        {
            return Err("overlay variant name must be nonempty without leading '/', surrounding whitespace, or control characters".into());
        }
        if slot == 0 {
            return Err("overlay variant slot must be positive".into());
        }
        if sha256_hex.len() != 64 || !sha256_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("overlay variant sha256 must be 64 hexadecimal characters".into());
        }
        let mut sha256 = [0u8; 32];
        for (i, byte) in sha256.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&sha256_hex[i * 2..i * 2 + 2], 16)
                .map_err(|_| "invalid hexadecimal digest in overlay variant")?;
        }
        Ok(Self {
            name,
            slot,
            sha256,
            sha256_hex,
        })
    }
}

/// Resolved per-request variant routing and effective core parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedVariant {
    pub response_model: String,
    pub slot: u32,
    pub overlay_digest: Option<[u8; 32]>,
    pub effective_core_parameters: CoreParameters,
}

/// Server-side mapping from served model names to base or runtime overlay slots.
#[derive(Clone, Debug)]
pub struct OverlayRegistry {
    base_response_name: String,
    base_aliases: HashSet<String>,
    selector_parameter: Option<String>,
    internal_parameters: HashSet<String>,
    variants: Vec<OverlayVariant>,
    by_name: BTreeMap<String, usize>,
}

impl OverlayRegistry {
    /// Builds an `OverlayRegistry` from a validated `ModelConfig`, base served aliases,
    /// and startup-loaded overlay variants.
    pub fn from_model_and_config(
        model: &ModelConfig,
        served_names: &[String],
        variants: &[OverlayVariant],
    ) -> crate::Result<Self> {
        let base_response_name = super::models::response_name(model, served_names).to_owned();
        let base_aliases =
            std::iter::once(model.model_id.clone()).chain(served_names.iter().cloned());
        let internal_parameters: Vec<String> = model
            .contract
            .internal_core_parameter_names()
            .map(str::to_owned)
            .collect();
        if variants.is_empty() {
            let mut registry = Self::empty(base_response_name, base_aliases, internal_parameters);
            if let Some(overlay) = &model.contract.overlay {
                registry.selector_parameter = Some(overlay.selector_parameter.clone());
                registry
                    .internal_parameters
                    .insert(overlay.selector_parameter.clone());
            }
            return Ok(registry);
        }
        let overlay_contract =
            model.contract.overlay.as_ref().ok_or(
                "runtime_overlays configured for a model core without an overlay contract",
            )?;
        if variants.len() > overlay_contract.max_slots as usize {
            return Err(format!(
                "configured {} runtime overlays, but model core supports at most {}",
                variants.len(),
                overlay_contract.max_slots
            )
            .into());
        }
        for variant in variants {
            if variant.slot == 0 || variant.slot > overlay_contract.max_slots {
                return Err(format!(
                    "overlay {:?} slot {} is outside core range 1..={}",
                    variant.name, variant.slot, overlay_contract.max_slots
                )
                .into());
            }
        }
        Self::with_variants(
            base_response_name,
            base_aliases,
            overlay_contract.selector_parameter.clone(),
            internal_parameters,
            variants.to_vec(),
        )
    }

    /// Registry with zero runtime overlays (preserves single-model routing behavior).
    pub fn empty(
        base_response_name: impl Into<String>,
        base_aliases: impl IntoIterator<Item = String>,
        internal_parameters: impl IntoIterator<Item = String>,
    ) -> Self {
        Self {
            base_response_name: base_response_name.into(),
            base_aliases: base_aliases.into_iter().filter(|s| !s.is_empty()).collect(),
            selector_parameter: None,
            internal_parameters: internal_parameters.into_iter().collect(),
            variants: Vec::new(),
            by_name: BTreeMap::new(),
        }
    }

    /// Registry backed by one or more validated runtime overlays bound to `selector_parameter`.
    pub fn with_variants(
        base_response_name: impl Into<String>,
        base_aliases: impl IntoIterator<Item = String>,
        selector_parameter: impl Into<String>,
        internal_parameters: impl IntoIterator<Item = String>,
        variants: Vec<OverlayVariant>,
    ) -> crate::Result<Self> {
        let base_response_name = base_response_name.into();
        let selector_parameter = selector_parameter.into();
        if selector_parameter.is_empty() {
            return Err("overlay selector_parameter must be nonempty".into());
        }
        let mut base_aliases: HashSet<String> =
            base_aliases.into_iter().filter(|s| !s.is_empty()).collect();
        if !base_response_name.is_empty() {
            base_aliases.insert(base_response_name.clone());
        }
        let mut internal_parameters: HashSet<String> = internal_parameters.into_iter().collect();
        internal_parameters.insert(selector_parameter.clone());

        let mut by_name = BTreeMap::new();
        let mut seen_slots = HashSet::new();
        for (index, variant) in variants.iter().enumerate() {
            if variant.name.is_empty() || variant.slot == 0 {
                return Err("overlay variant requires nonempty name and positive slot".into());
            }
            if !seen_slots.insert(variant.slot) {
                return Err(format!("duplicate overlay slot {}", variant.slot).into());
            }
            if base_aliases.contains(&variant.name) {
                return Err(format!(
                    "overlay name {:?} collides with a base served model name",
                    variant.name
                )
                .into());
            }
            if by_name.insert(variant.name.clone(), index).is_some() {
                return Err(format!("duplicate overlay name {:?}", variant.name).into());
            }
        }
        Ok(Self {
            base_response_name,
            base_aliases,
            selector_parameter: Some(selector_parameter),
            internal_parameters,
            variants,
            by_name,
        })
    }

    pub fn is_active(&self) -> bool {
        !self.variants.is_empty()
    }

    pub fn is_internal_parameter(&self, name: &str) -> bool {
        self.internal_parameters.contains(name)
    }

    pub fn variants(&self) -> &[OverlayVariant] {
        &self.variants
    }

    /// Resolves `requested_model` and validates client-supplied `core_parameters` fail-closed.
    ///
    /// - Any client attempt to supply an internal parameter (such as `overlay_slot`) is rejected
    ///   with `HTTP 400` regardless of whether overlays are active.
    /// - When overlays are active, a missing or empty `requested_model` returns `HTTP 400`, and an
    ///   unrecognized `requested_model` returns `HTTP 404`.
    /// - When overlays are inactive, legacy single-model routing is preserved unchanged.
    pub fn resolve(
        &self,
        requested_model: Option<&str>,
        requested_core_parameters: &CoreParameters,
    ) -> std::result::Result<ResolvedVariant, (StatusCode, String)> {
        for name in requested_core_parameters.keys() {
            if self.internal_parameters.contains(name) {
                return Err((
                    StatusCode::BAD_REQUEST,
                    format!("core_parameters.{name} is controlled by the server"),
                ));
            }
        }

        let mut effective = requested_core_parameters.clone();
        if !self.is_active() {
            if let Some(selector) = &self.selector_parameter {
                effective.insert(selector.clone(), 0.0);
            }
            return Ok(ResolvedVariant {
                response_model: self.base_response_name.clone(),
                slot: 0,
                overlay_digest: None,
                effective_core_parameters: effective,
            });
        }

        let model = requested_model.filter(|m| !m.is_empty()).ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                "model is required when runtime overlays are loaded".to_owned(),
            )
        })?;

        if self.base_aliases.contains(model) {
            if let Some(selector) = &self.selector_parameter {
                effective.insert(selector.clone(), 0.0);
            }
            return Ok(ResolvedVariant {
                response_model: self.base_response_name.clone(),
                slot: 0,
                overlay_digest: None,
                effective_core_parameters: effective,
            });
        }

        if let Some(&index) = self.by_name.get(model) {
            let variant = &self.variants[index];
            if let Some(selector) = &self.selector_parameter {
                effective.insert(selector.clone(), variant.slot as f32);
            }
            return Ok(ResolvedVariant {
                response_model: variant.name.clone(),
                slot: variant.slot,
                overlay_digest: Some(variant.sha256),
                effective_core_parameters: effective,
            });
        }

        Err((
            StatusCode::NOT_FOUND,
            format!("The model `{model}` does not exist."),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::PrefixHistory;

    fn sample_variants() -> Vec<OverlayVariant> {
        vec![
            OverlayVariant {
                name: "base-alpha".into(),
                slot: 1,
                sha256: [0x11; 32],
                sha256_hex: "11".repeat(32),
            },
            OverlayVariant {
                name: "base-beta".into(),
                slot: 2,
                sha256: [0x22; 32],
                sha256_hex: "22".repeat(32),
            },
        ]
    }

    #[test]
    fn empty_registry_preserves_single_model_routing_and_blocks_internal_params() {
        let registry = OverlayRegistry::empty(
            "org/base",
            ["org/base".into(), "alias".into()],
            ["overlay_slot".into()],
        );
        assert!(!registry.is_active());

        let mut public_params = CoreParameters::new();
        public_params.insert("steering_scale".into(), 0.75);
        let resolved = registry
            .resolve(Some("any-legacy-client-name"), &public_params)
            .unwrap();
        assert_eq!(resolved.response_model, "org/base");
        assert_eq!(resolved.slot, 0);
        assert_eq!(resolved.overlay_digest, None);
        assert_eq!(resolved.effective_core_parameters["steering_scale"], 0.75);

        let mut smuggled = CoreParameters::new();
        smuggled.insert("overlay_slot".into(), 1.0);
        let err = registry.resolve(Some("org/base"), &smuggled).unwrap_err();
        assert_eq!(err.0, StatusCode::BAD_REQUEST);
        assert!(err.1.contains("overlay_slot"));
    }

    #[test]
    fn active_registry_routes_fail_closed_composes_core_params_and_survives_slot_swaps() {
        let variants_ab = sample_variants();
        let registry_ab = OverlayRegistry::with_variants(
            "org/base",
            ["org/base".into(), "base-alias".into()],
            "overlay_slot",
            [],
            variants_ab.clone(),
        )
        .unwrap();

        // Missing or empty model returns HTTP 400; unknown model returns HTTP 404.
        assert_eq!(
            registry_ab
                .resolve(None, &CoreParameters::new())
                .unwrap_err()
                .0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            registry_ab
                .resolve(Some(""), &CoreParameters::new())
                .unwrap_err()
                .0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            registry_ab
                .resolve(Some("unknown"), &CoreParameters::new())
                .unwrap_err()
                .0,
            StatusCode::NOT_FOUND
        );

        // Smuggling overlay_slot fails closed with HTTP 400 on both base and overlay.
        let mut smuggled = CoreParameters::new();
        smuggled.insert("overlay_slot".into(), 2.0);
        assert_eq!(
            registry_ab
                .resolve(Some("org/base"), &smuggled)
                .unwrap_err()
                .0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            registry_ab
                .resolve(Some("base-alpha"), &smuggled)
                .unwrap_err()
                .0,
            StatusCode::BAD_REQUEST
        );

        // Public core_parameters compose cleanly with server-injected overlay_slot.
        let mut req_params = CoreParameters::new();
        req_params.insert("steering_scale".into(), 0.8);
        let base_res = registry_ab
            .resolve(Some("base-alias"), &req_params)
            .unwrap();
        assert_eq!(base_res.slot, 0);
        assert_eq!(base_res.overlay_digest, None);
        assert_eq!(base_res.effective_core_parameters["overlay_slot"], 0.0);
        assert_eq!(base_res.effective_core_parameters["steering_scale"], 0.8);

        let alpha_ab = registry_ab
            .resolve(Some("base-alpha"), &req_params)
            .unwrap();
        assert_eq!(alpha_ab.response_model, "base-alpha");
        assert_eq!(alpha_ab.slot, 1);
        assert_eq!(alpha_ab.overlay_digest, Some([0x11; 32]));
        assert_eq!(alpha_ab.effective_core_parameters["overlay_slot"], 1.0);
        assert_eq!(alpha_ab.effective_core_parameters["steering_scale"], 0.8);

        // Restart with swapped --overlay order (beta=slot 1, alpha=slot 2).
        let variants_ba = vec![
            OverlayVariant {
                slot: 1,
                ..variants_ab[1].clone()
            },
            OverlayVariant {
                slot: 2,
                ..variants_ab[0].clone()
            },
        ];
        let registry_ba = OverlayRegistry::with_variants(
            "org/base",
            ["org/base".into(), "base-alias".into()],
            "overlay_slot",
            [],
            variants_ba,
        )
        .unwrap();
        let alpha_ba = registry_ba
            .resolve(Some("base-alpha"), &req_params)
            .unwrap();
        assert_eq!(alpha_ba.slot, 2);
        assert_eq!(alpha_ba.effective_core_parameters["overlay_slot"], 2.0);

        // Content-digest prefix-cache key is invariant across slot swap.
        let identity = [7u8; 32];
        let tokens: Vec<u32> = (1..=64).collect();
        fn project(res: &ResolvedVariant) -> (Vec<(&str, f32)>, Option<[u8; 32]>) {
            let params = res
                .effective_core_parameters
                .iter()
                .filter(|(name, _)| name.as_str() != "overlay_slot")
                .map(|(name, &v)| (name.as_str(), v))
                .collect();
            (params, res.overlay_digest)
        }
        let (p1, d1) = project(&alpha_ab);
        let (p2, d2) = project(&alpha_ba);
        let mut h1 = PrefixHistory::with_core_parameters_and_overlay(identity, p1, d1);
        let mut h2 = PrefixHistory::with_core_parameters_and_overlay(identity, p2, d2);
        h1.append(&tokens, &[]).unwrap();
        h2.append(&tokens, &[]).unwrap();
        assert_eq!(h1.key_at(64), h2.key_at(64));

        // Base history matches non-overlay PrefixHistory byte-for-byte.
        let (pb, db) = project(&base_res);
        let mut hb = PrefixHistory::with_core_parameters_and_overlay(identity, pb, db);
        let mut h_legacy = PrefixHistory::with_core_parameters(identity, [("steering_scale", 0.8)]);
        hb.append(&tokens, &[]).unwrap();
        h_legacy.append(&tokens, &[]).unwrap();
        assert_eq!(hb.key_at(64), h_legacy.key_at(64));
        assert_ne!(hb.key_at(64), h1.key_at(64));
    }

    #[test]
    fn rejects_duplicate_slots_and_invalid_hex_digests() {
        let dup_slots = vec![
            OverlayVariant::from_hex("a", 1, "aa".repeat(32)).unwrap(),
            OverlayVariant::from_hex("b", 1, "bb".repeat(32)).unwrap(),
        ];
        assert!(
            OverlayRegistry::with_variants("base", ["base".into()], "overlay_slot", [], dup_slots)
                .is_err()
        );
        assert!(OverlayVariant::from_hex("a", 0, "aa".repeat(32)).is_err());
        assert!(OverlayVariant::from_hex("a", 1, "short").is_err());
        assert!(OverlayVariant::from_hex("a", 1, "zz".repeat(32)).is_err());
    }
}
