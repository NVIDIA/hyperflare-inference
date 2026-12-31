// SPDX-License-Identifier: Apache-2.0
//! Named model resolution, protocol-accurate 404 formatting, and multi-model alias-group routing
//! (`ordered`, `loaded`, `least-busy`, and `overflow` with conversation affinity).

use crate::swap::{
    config::{AliasBalance, AliasGroupConfig, SwapCatalogue},
    turns::{SchedulerReport, WorkerRuntimeState},
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    sync::Mutex,
    time::{Duration, Instant},
};

/// Response header naming the canonical swap model ID that answered an alias-group request.
pub const HEADER_ANSWERED_BY: &str = "X-Flare-Swap-Model";
/// Response header naming the alias group that routed the request.
pub const HEADER_ALIAS_GROUP: &str = "X-Flare-Swap-Alias-Group";

/// Window during which a model that failed pre-first-byte with an unreachable host or failed start
/// is skipped by alias groups (`30 s`).
pub const ALIAS_GROUP_DOWN_DURATION: Duration = Duration::from_secs(30);
/// Minimum interval between background `warm_home` attempts for `balance = "loaded"` (`60 s`).
pub const HOME_WARM_INTERVAL: Duration = Duration::from_secs(60);
/// Overlap window (`50 ms`) during which in-flight alias-group selections supplement the last
/// scheduler snapshot so concurrent requests distribute evenly before entering the scheduler queue.
const HAND_OVER_WINDOW: Duration = Duration::from_millis(50);
/// Conversation affinity retention duration (`30 min`) for `balance = "overflow"`.
const CONVERSATION_KEEP: Duration = Duration::from_secs(30 * 60);
/// Maximum entries in the `overflow` conversation affinity map before expired/bulk pruning.
const CONVERSATION_MAX_ENTRIES: usize = 10_000;
/// Reserved output token margin for open-ended requests (`max_tokens` omitted) on `overflow` copies.
const OPEN_OUTPUT_RESERVE: usize = 16_384;

/// Routing decision for a single attempt on an inbound inference request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteDecision {
    /// Canonical catalogue model ID selected for this attempt.
    pub target_model: String,
    /// Value to place in the forwarded JSON `model` field (`None` keeps the caller's body unchanged).
    pub rewrite_model_to: Option<String>,
    /// Alias group name when routed through `[alias_groups.<name>]`.
    pub alias_group: Option<String>,
    /// Forced scheduler priority band configured on the alias group, if any.
    pub forced_band: Option<usize>,
    /// `true` when routed via a non-`overflow` alias group (`wake_classes` exemption).
    pub any_model_group: bool,
    /// `true` when routed to a secondary (`index > 0`) member of an `overflow` group.
    pub overflow_secondary: bool,
    /// Optional primary `home` model to warm in the background (`balance = "loaded"`).
    pub warm_home: Option<String>,
    /// Opaque reservation token released when the attempt finishes.
    pub reservation_token: Option<u64>,
}

/// Reason why every candidate in an alias group was unable to serve a request (`HTTP 503`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AliasGroupUnavailable {
    pub group: String,
    pub message: String,
    pub retry_after: Duration,
}

#[derive(Clone, Debug)]
struct CandidateStatus {
    model_id: String,
    unavailable_reason: Option<String>,
    retry_in: Option<Duration>,
    loaded: bool,
    queued: usize,
    slots: usize,
    held: bool,
    snapshot_at: Option<Instant>,
}

#[derive(Clone, Debug)]
struct DownMark {
    until: Instant,
    reason: String,
}

#[derive(Clone, Debug)]
struct ConvMark {
    model: String,
    seen: Instant,
}

#[derive(Default)]
struct MutableGroupState {
    warmed: BTreeMap<String, Instant>,
    down: BTreeMap<String, DownMark>,
    conv: BTreeMap<u64, ConvMark>,
    busy: BTreeMap<String, Vec<(u64, Instant)>>,
    next_token: u64,
}

/// Parsed structural properties of a request body used by `overflow` alias groups.
#[derive(Clone, Copy, Debug, Default)]
pub struct OverflowRequestAsk {
    pub conversation_hash: u64,
    pub estimated_tokens: usize,
    pub open_output: bool,
    pub has_non_text_media: bool,
    pub primary_only: bool,
}

/// Thread-safe named model and alias-group router.
pub struct AliasGroupRouter {
    catalogue: SwapCatalogue,
    state: Mutex<MutableGroupState>,
}

impl AliasGroupRouter {
    pub fn new(catalogue: SwapCatalogue) -> Self {
        Self {
            catalogue,
            state: Mutex::new(MutableGroupState::default()),
        }
    }

    pub fn catalogue(&self) -> &SwapCatalogue {
        &self.catalogue
    }

    /// Record that `model_id` failed before delivering its first byte because its worker or host
    /// was unreachable, skipping it in alias groups for `ALIAS_GROUP_DOWN_DURATION`.
    pub fn mark_down(&self, model_id: &str, reason: impl Into<String>, now: Instant) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.down.insert(
            model_id.to_owned(),
            DownMark {
                until: now + ALIAS_GROUP_DOWN_DURATION,
                reason: reason.into(),
            },
        );
    }

    /// Release an in-flight load reservation acquired by `resolve`.
    pub fn release_reservation(&self, model_id: &str, token: Option<u64>) {
        let Some(tok) = token else {
            return;
        };
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(list) = st.busy.get_mut(model_id) {
            list.retain(|(t, _)| *t != tok);
            if list.is_empty() {
                st.busy.remove(model_id);
            }
        }
    }

    /// Resolve a requested `model_name` to a concrete `RouteDecision`, or return `None` when
    /// `model_name` is unknown (`HTTP 404`), or `Err(AliasGroupUnavailable)` when every member of
    /// a matched alias group is currently unavailable (`HTTP 503`).
    #[allow(clippy::too_many_arguments)]
    pub fn resolve(
        &self,
        queried_name: &str,
        auth_header: Option<&str>,
        json_body: Option<&[u8]>,
        force_primary_only: bool,
        excluded_models: &[String],
        worker_states: &BTreeMap<String, WorkerRuntimeState>,
        scheduler_report: Option<(&SchedulerReport, Instant)>,
        now: Instant,
    ) -> Result<Option<RouteDecision>, AliasGroupUnavailable> {
        // 1. Check alias groups first (including an `overflow` group sharing its primary model's ID
        // or triggered via one of that primary model's aliases).
        let matched_group: Option<(&str, &AliasGroupConfig)> =
            if let Some((k, g)) = self.catalogue.alias_groups.get_key_value(queried_name) {
                Some((k.as_str(), g))
            } else if let Some(canonical) = self.catalogue.resolve_model_id(queried_name)
                && let Some((k, g)) = self.catalogue.alias_groups.get_key_value(canonical)
                && g.balance == AliasBalance::Overflow
            {
                Some((k.as_str(), g))
            } else {
                None
            };

        if let Some((group_name, group)) = matched_group {
            return self
                .resolve_group(
                    queried_name,
                    group_name,
                    group,
                    auth_header,
                    json_body,
                    force_primary_only,
                    excluded_models,
                    worker_states,
                    scheduler_report,
                    now,
                )
                .map(Some);
        }

        // 2. Direct model ID or declared model alias.
        let Some(canonical) = self.catalogue.resolve_model_id(queried_name) else {
            return Ok(None);
        };
        let rewrite = (!self.catalogue.model_declares_name(canonical, queried_name))
            .then(|| canonical.to_owned());
        Ok(Some(RouteDecision {
            target_model: canonical.to_owned(),
            rewrite_model_to: rewrite,
            alias_group: None,
            forced_band: None,
            any_model_group: false,
            overflow_secondary: false,
            warm_home: None,
            reservation_token: None,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_group(
        &self,
        queried_name: &str,
        group_name: &str,
        group: &AliasGroupConfig,
        auth_header: Option<&str>,
        json_body: Option<&[u8]>,
        force_primary_only: bool,
        excluded_models: &[String],
        worker_states: &BTreeMap<String, WorkerRuntimeState>,
        scheduler_report: Option<(&SchedulerReport, Instant)>,
        now: Instant,
    ) -> Result<RouteDecision, AliasGroupUnavailable> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut cands = self.build_candidates(
            &mut st,
            &group.models,
            excluded_models,
            worker_states,
            scheduler_report,
            now,
        );

        let (pick_idx, token, warm_home) = if group.balance == AliasBalance::Overflow {
            let mut ask = inspect_overflow_request(queried_name, group, auth_header, json_body);
            if force_primary_only {
                ask.primary_only = true;
            }
            let (idx, tok) = pick_overflow(&mut st, &cands, group, ask, now);
            (idx, tok, None)
        } else {
            let (idx, tok) = pick_standard(&mut st, &cands, group.balance, now);
            let warm = if let Some(chosen) = idx {
                home_to_warm(&mut st, &cands, chosen, group.balance, now)
            } else {
                None
            };
            (idx, tok, warm)
        };

        let Some(chosen_idx) = pick_idx else {
            let mut parts = Vec::with_capacity(cands.len());
            let mut retry: Option<Duration> = None;
            for c in &mut cands {
                let why = c.unavailable_reason.get_or_insert_with(|| {
                    "cannot satisfy request context window or modality limits".to_owned()
                });
                parts.push(format!("{}: {why}", c.model_id));
                if let Some(r) = c.retry_in
                    && !r.is_zero()
                    && retry.is_none_or(|prev| r < prev)
                {
                    retry = Some(r);
                }
            }
            return Err(AliasGroupUnavailable {
                group: group_name.to_owned(),
                message: format!(
                    "no model of {group_name} can serve now ({})",
                    parts.join("; ")
                ),
                retry_after: retry.unwrap_or(ALIAS_GROUP_DOWN_DURATION),
            });
        };

        let target = cands[chosen_idx].model_id.clone();
        // Preserve caller's `model` string when the chosen worker natively declares it; rewrite
        // when redirecting to a sibling model that does not recognize the group/alias name.
        let rewrite_model_to = (!self.catalogue.model_declares_name(&target, queried_name))
            .then(|| target.clone());

        Ok(RouteDecision {
            target_model: target,
            rewrite_model_to,
            alias_group: Some(group_name.to_owned()),
            forced_band: group.band,
            any_model_group: group.balance != AliasBalance::Overflow,
            overflow_secondary: group.balance == AliasBalance::Overflow && chosen_idx > 0,
            warm_home,
            reservation_token: token,
        })
    }

    fn build_candidates(
        &self,
        st: &mut MutableGroupState,
        models: &[String],
        excluded_models: &[String],
        worker_states: &BTreeMap<String, WorkerRuntimeState>,
        scheduler_report: Option<(&SchedulerReport, Instant)>,
        now: Instant,
    ) -> Vec<CandidateStatus> {
        let mut backoff = BTreeMap::new();
        let mut queued = BTreeMap::new();
        let mut limit = BTreeMap::new();
        let mut held = BTreeMap::new();
        let mut snapshot_at = None;

        if let Some((rep, as_of)) = scheduler_report {
            snapshot_at = Some(as_of);
            for m in &rep.models {
                if m.backoff_seconds > 0.0 {
                    backoff.insert(m.model.clone(), m.backoff_seconds);
                }
                let total_q = m.running + m.waiting.iter().sum::<usize>();
                queued.insert(m.model.clone(), total_q);
                limit.insert(m.model.clone(), m.limit);
                held.insert(m.model.clone(), m.held);
            }
        }

        let mut out = Vec::with_capacity(models.len());
        for id in models {
            let loaded = worker_states.get(id).copied() == Some(WorkerRuntimeState::Ready);
            let default_slots = self
                .catalogue
                .models
                .get(id)
                .map_or(16, |m| m.max_concurrency);
            let slots = limit.get(id).copied().unwrap_or(default_slots);

            let (unavailable_reason, retry_in) = if excluded_models.iter().any(|e| e == id) {
                (Some("already attempted".to_owned()), None)
            } else if let Some(&secs) = backoff.get(id) {
                (
                    Some("failed to start recently".to_owned()),
                    Some(Duration::from_secs_f64(secs)),
                )
            } else if let Some(mark) = st.down.get(id) {
                if now < mark.until {
                    (Some(mark.reason.clone()), Some(mark.until - now))
                } else {
                    st.down.remove(id);
                    (None, None)
                }
            } else {
                (None, None)
            };

            out.push(CandidateStatus {
                model_id: id.clone(),
                unavailable_reason,
                retry_in,
                loaded,
                queued: queued.get(id).copied().unwrap_or(0),
                slots,
                held: held.get(id).copied().unwrap_or(false),
                snapshot_at,
            });
        }
        out
    }
}

fn candidate_load(st: &MutableGroupState, c: &CandidateStatus) -> usize {
    let Some(as_of) = c.snapshot_at else {
        return st.busy.get(&c.model_id).map_or(0, Vec::len);
    };
    let mut n = c.queued;
    let cutoff = as_of.checked_sub(HAND_OVER_WINDOW).unwrap_or(as_of);
    if let Some(list) = st.busy.get(&c.model_id) {
        for &(_, at) in list {
            if at > cutoff {
                n += 1;
            }
        }
    }
    n
}

fn reserve_busy(st: &mut MutableGroupState, model_id: &str, now: Instant) -> u64 {
    st.next_token = st.next_token.wrapping_add(1).max(1);
    let token = st.next_token;
    st.busy
        .entry(model_id.to_owned())
        .or_default()
        .push((token, now));
    token
}

fn pick_standard(
    st: &mut MutableGroupState,
    cands: &[CandidateStatus],
    balance: AliasBalance,
    now: Instant,
) -> (Option<usize>, Option<u64>) {
    if balance == AliasBalance::Loaded {
        let mut pick = cands.iter().position(|c| c.unavailable_reason.is_none());
        for (i, c) in cands.iter().enumerate() {
            if c.unavailable_reason.is_none() && c.loaded {
                pick = Some(i);
                break;
            }
        }
        return (pick, None);
    }

    let mut pick: Option<usize> = None;
    let mut least = usize::MAX;
    for (i, c) in cands.iter().enumerate() {
        if c.unavailable_reason.is_some() {
            continue;
        }
        if pick.is_none() {
            pick = Some(i);
            if balance != AliasBalance::LeastBusy {
                break;
            }
        }
        if c.loaded {
            let load = candidate_load(st, c);
            if load < least {
                pick = Some(i);
                least = load;
            }
        }
    }
    if let Some(idx) = pick
        && balance == AliasBalance::LeastBusy
    {
        let tok = reserve_busy(st, &cands[idx].model_id, now);
        return (Some(idx), Some(tok));
    }
    (pick, None)
}

fn home_to_warm(
    st: &mut MutableGroupState,
    cands: &[CandidateStatus],
    pick: usize,
    balance: AliasBalance,
    now: Instant,
) -> Option<String> {
    if balance != AliasBalance::Loaded
        || pick == 0
        || cands.is_empty()
        || cands[0].unavailable_reason.is_some()
        || cands[0].loaded
    {
        return None;
    }
    let home = &cands[0].model_id;
    if let Some(&last) = st.warmed.get(home)
        && now.saturating_duration_since(last) < HOME_WARM_INTERVAL
    {
        return None;
    }
    st.warmed.insert(home.clone(), now);
    Some(home.clone())
}

fn pick_overflow(
    st: &mut MutableGroupState,
    cands: &[CandidateStatus],
    group: &AliasGroupConfig,
    ask: OverflowRequestAsk,
    now: Instant,
) -> (Option<usize>, Option<u64>) {
    if cands.is_empty() {
        return (None, None);
    }
    let takes = |i: usize| -> bool {
        if i == 0 {
            return cands[0].unavailable_reason.is_none();
        }
        if cands[i].unavailable_reason.is_some() || ask.primary_only {
            return false;
        }
        let lim = group
            .limits
            .get(&cands[i].model_id)
            .copied()
            .unwrap_or_default();
        if lim.text_only && ask.has_non_text_media {
            return false;
        }
        let mut need = ask.estimated_tokens;
        if ask.open_output && lim.max_tokens > 0 {
            need = need.saturating_add(OPEN_OUTPUT_RESERVE.min(lim.max_tokens / 4));
        }
        lim.max_tokens == 0 || need <= lim.max_tokens
    };

    let full = |st_ref: &MutableGroupState, i: usize| -> bool {
        cands[i].held || (cands[i].slots > 0 && candidate_load(st_ref, &cands[i]) >= cands[i].slots)
    };

    let first_ok = takes(0);
    let spill_threshold = group.spill.max(1);
    let first_free =
        first_ok && candidate_load(st, &cands[0]) < spill_threshold && !full(st, 0);
    let first_up = first_ok && cands[0].loaded && !cands[0].held;
    let first_open = first_up && (first_free || (cands[0].slots > 0 && !full(st, 0)));

    let mut pick: Option<usize> = None;
    if ask.conversation_hash != 0
        && let Some(mark) = st.conv.get(&ask.conversation_hash)
        && now.saturating_duration_since(mark.seen) < CONVERSATION_KEEP
    {
        for (i, c) in cands.iter().enumerate() {
            if c.model_id != mark.model || !takes(i) || (i > 0 && !c.loaded) {
                continue;
            }
            pick = Some(i);
            // Leave a full secondary copy only for an immediately open primary, never for another secondary.
            if i > 0 && first_open && full(st, i) {
                pick = Some(0);
            }
        }
    }

    if pick.is_none() {
        if first_free {
            pick = Some(0);
        } else {
            let mut least = usize::MAX;
            let mut waits = true;
            if first_ok {
                pick = Some(0);
                least = candidate_load(st, &cands[0]);
                waits = full(st, 0);
            }
            for i in 1..cands.len() {
                if first_up && full(st, i) {
                    continue;
                }
                if !cands[i].loaded || !takes(i) {
                    continue;
                }
                let w = full(st, i);
                let l = candidate_load(st, &cands[i]);
                if (waits && !w) || (w == waits && l < least) {
                    pick = Some(i);
                    least = l;
                    waits = w;
                }
            }
        }
    }

    if pick.is_none() {
        pick = (0..cands.len()).find(|&i| takes(i));
    }

    let Some(chosen) = pick else {
        return (None, None);
    };

    if ask.conversation_hash != 0 {
        if st.conv.len() >= CONVERSATION_MAX_ENTRIES {
            st.conv
                .retain(|_, m| now.saturating_duration_since(m.seen) < CONVERSATION_KEEP);
            if st.conv.len() >= CONVERSATION_MAX_ENTRIES {
                st.conv.clear();
            }
        }
        st.conv.insert(
            ask.conversation_hash,
            ConvMark {
                model: cands[chosen].model_id.clone(),
                seen: now,
            },
        );
    }

    let tok = reserve_busy(st, &cands[chosen].model_id, now);
    (Some(chosen), Some(tok))
}

/// Estimate upper-bound token count from raw JSON request bytes (`(bytes + ascii_digits + 1) / 2`).
pub fn estimate_body_tokens(body: &[u8]) -> usize {
    let digits = body.iter().filter(|b| b.is_ascii_digit()).count();
    (body.len() + digits + 1) / 2
}

/// Inspect a JSON generation request body for `overflow` conversation affinity, token budget, and
/// multimodal content detection.
pub fn inspect_overflow_request(
    queried_name: &str,
    group: &AliasGroupConfig,
    auth_header: Option<&str>,
    json_body: Option<&[u8]>,
) -> OverflowRequestAsk {
    let Some(body) = json_body else {
        return OverflowRequestAsk {
            primary_only: true,
            ..Default::default()
        };
    };
    let Ok(val) = serde_json::from_slice::<Value>(body) else {
        return OverflowRequestAsk {
            primary_only: true,
            ..Default::default()
        };
    };
    if val
        .get("previous_response_id")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.is_empty())
    {
        return OverflowRequestAsk {
            primary_only: true,
            ..Default::default()
        };
    }

    let max_out = ["max_tokens", "max_completion_tokens", "max_output_tokens"]
        .iter()
        .filter_map(|k| val.get(*k).and_then(Value::as_u64))
        .max()
        .unwrap_or(0) as usize;
    let open_output = max_out == 0;
    let promised = group.needs.get(queried_name).copied().unwrap_or(0);
    let estimated_tokens = (estimate_body_tokens(body) + max_out).max(promised);

    let mut hasher = Fnv1a64::new();
    for m in &group.models {
        hasher.write(m.as_bytes());
        hasher.write(b"\n");
    }
    hasher.write(b"\0");
    hasher.write(auth_header.unwrap_or("").as_bytes());
    if let Some(sys) = val.get("system") {
        hasher.write(sys.to_string().as_bytes());
    }
    if let Some(inst) = val.get("instructions") {
        hasher.write(inst.to_string().as_bytes());
    }

    let mut has_non_text_media = false;
    let msgs = val
        .get("messages")
        .and_then(Value::as_array)
        .or_else(|| val.get("input").and_then(Value::as_array));
    if let Some(arr) = msgs {
        let mut saw_first_user = false;
        for item in arr {
            if let Some(content) = item.get("content")
                && content_has_non_text(content)
            {
                has_non_text_media = true;
            }
            if !saw_first_user {
                hasher.write(item.to_string().as_bytes());
                if item.get("role").and_then(Value::as_str) == Some("user") {
                    saw_first_user = true;
                }
            }
        }
    } else {
        for key in ["input", "prompt"] {
            if let Some(v) = val.get(key) {
                let s = v.to_string();
                let slice = &s.as_bytes()[..s.len().min(2048)];
                hasher.write(slice);
            }
        }
    }

    let mut conv = hasher.finish();
    if conv == 0 {
        conv = 1;
    }

    OverflowRequestAsk {
        conversation_hash: conv,
        estimated_tokens,
        open_output,
        has_non_text_media,
        primary_only: false,
    }
}

fn content_has_non_text(content: &Value) -> bool {
    let Some(parts) = content.as_array() else {
        return false;
    };
    for part in parts {
        let Some(kind) = part.get("type").and_then(Value::as_str) else {
            continue;
        };
        match kind {
            "" | "text" | "input_text" | "output_text" | "refusal" | "thinking" | "reasoning"
            | "summary_text" | "tool_use" | "function_call" => {}
            "tool_result" | "function_call_output" => {
                if let Some(inner) = part.get("content")
                    && content_has_non_text(inner)
                {
                    return true;
                }
            }
            _ => return true,
        }
    }
    false
}

struct Fnv1a64(u64);

impl Fnv1a64 {
    const OFFSET: u64 = 0xcbf29ce484222325;
    const PRIME: u64 = 0x00000100000001b3;

    fn new() -> Self {
        Self(Self::OFFSET)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn finish(self) -> u64 {
        self.0
    }
}

/// Format a protocol-exact HTTP 404 JSON body for an unknown `model` (`not_found_error` on
/// Anthropic `/v1/messages*`, `model_not_found` on OpenAI/Responses/decision/tokenize routes).
pub fn format_model_not_found_body(path: &str, model: &str) -> Vec<u8> {
    let payload = if path == "/v1/messages" || path.starts_with("/v1/messages/") {
        json!({
            "type": "error",
            "error": {
                "type": "not_found_error",
                "message": format!("model: {model}"),
            }
        })
    } else {
        json!({
            "error": {
                "message": format!("The model `{model}` does not exist."),
                "type": "invalid_request_error",
                "param": "model",
                "code": "model_not_found",
            }
        })
    };
    serde_json::to_vec(&payload).unwrap_or_default()
}

/// Rewrite the top-level `"model"` field in a JSON object body while preserving all other fields.
pub fn rewrite_json_model_field(body: &[u8], new_model: &str) -> Result<Vec<u8>, String> {
    let mut val: Value =
        serde_json::from_slice(body).map_err(|e| format!("invalid JSON request body: {e}"))?;
    let Some(obj) = val.as_object_mut() else {
        return Err("JSON request body must be an object".into());
    };
    obj.insert("model".to_owned(), Value::String(new_model.to_owned()));
    serde_json::to_vec(&val).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::swap::turns::TurnsScheduler;

    #[test]
    fn loaded_and_least_busy_alias_groups_prefer_ready_models_and_warm_home() {
        let cat = SwapCatalogue::from_toml_str(
            r#"
[pools]
gpu0 = 10
gpu1 = 10
[models.home]
core = "h"
capacities = { gpu0 = 10 }
[models.standby]
core = "s"
capacities = { gpu1 = 10 }
[alias_groups.ha]
models = ["home", "standby"]
balance = "loaded"
[alias_groups.lb]
models = ["home", "standby"]
balance = "least-busy"
"#,
        )
        .unwrap();
        let router = AliasGroupRouter::new(cat);
        let t0 = Instant::now();

        // Only `standby` is Ready: `ha` (`loaded`) picks `standby` and triggers `warm_home = Some("home")` once!
        let states = BTreeMap::from([
            ("home".to_owned(), WorkerRuntimeState::Sleeping(2)),
            ("standby".to_owned(), WorkerRuntimeState::Ready),
        ]);
        let dec1 = router
            .resolve("ha", None, None, false, &[], &states, None, t0)
            .unwrap()
            .unwrap();
        assert_eq!(dec1.target_model, "standby");
        assert_eq!(dec1.warm_home.as_deref(), Some("home"));
        assert_eq!(dec1.rewrite_model_to.as_deref(), Some("standby"));
        assert!(dec1.any_model_group);

        // Second call 5s later keeps answering on `standby` without re-triggering `warm_home` within 60s.
        let dec2 = router
            .resolve(
                "ha",
                None,
                None,
                false,
                &[],
                &states,
                None,
                t0 + Duration::from_secs(5),
            )
            .unwrap()
            .unwrap();
        assert_eq!(dec2.target_model, "standby");
        assert_eq!(dec2.warm_home, None);

        // Both Ready under `least-busy`: concurrent arrivals alternate `home` then `standby` via reservation tokens!
        let both_ready = BTreeMap::from([
            ("home".to_owned(), WorkerRuntimeState::Ready),
            ("standby".to_owned(), WorkerRuntimeState::Ready),
        ]);
        let lb1 = router
            .resolve("lb", None, None, false, &[], &both_ready, None, t0)
            .unwrap()
            .unwrap();
        let lb2 = router
            .resolve("lb", None, None, false, &[], &both_ready, None, t0)
            .unwrap()
            .unwrap();
        assert_eq!(lb1.target_model, "home");
        assert_eq!(lb2.target_model, "standby");
        router.release_reservation(&lb1.target_model, lb1.reservation_token);
        router.release_reservation(&lb2.target_model, lb2.reservation_token);
    }

    #[test]
    fn overflow_group_respects_spill_conversation_affinity_and_member_limits() {
        let cat = SwapCatalogue::from_toml_str(
            r#"
[pools]
gpu0 = 10
gpu1 = 10
[models.chat]
core = "c1"
aliases = ["chat-alias"]
max_concurrency = 4
capacities = { gpu0 = 10 }
[models.chat-copy]
core = "c2"
max_concurrency = 2
capacities = { gpu1 = 10 }
[alias_groups.chat]
models = ["chat", "chat-copy"]
balance = "overflow"
spill = 1
limits = { chat-copy = { max_tokens = 4096, text_only = true } }
"#,
        )
        .unwrap();
        let sched = TurnsScheduler::from_catalogue(&cat);
        let router = AliasGroupRouter::new(cat);
        let t0 = Instant::now();
        let states = BTreeMap::from([
            ("chat".to_owned(), WorkerRuntimeState::Ready),
            ("chat-copy".to_owned(), WorkerRuntimeState::Ready),
        ]);
        let rep = sched.report(t0);

        // Conversation A turn 1: `chat` has load 0 < spill (1) -> goes to `chat` (preserving `chat-alias`!).
        let body_a1 = br#"{"model":"chat-alias","messages":[{"role":"user","content":"hello"}],"max_tokens":100}"#;
        let d_a1 = router
            .resolve(
                "chat-alias",
                Some("Bearer u1"),
                Some(body_a1),
                false,
                &[],
                &states,
                Some((&rep, t0)),
                t0,
            )
            .unwrap()
            .unwrap();
        assert_eq!(d_a1.target_model, "chat");
        assert_eq!(d_a1.rewrite_model_to, None); // `chat` natively declares `chat-alias`!

        // Conversation B arrives while Conversation A is still in flight on `chat` (load == 1 >= spill):
        // spills to `chat-copy`!
        let body_b1 = br#"{"model":"chat","messages":[{"role":"user","content":"different chat"}],"max_tokens":100}"#;
        let d_b1 = router
            .resolve(
                "chat",
                Some("Bearer u2"),
                Some(body_b1),
                false,
                &[],
                &states,
                Some((&rep, t0)),
                t0,
            )
            .unwrap()
            .unwrap();
        assert_eq!(d_b1.target_model, "chat-copy");
        assert!(d_b1.overflow_secondary);
        router.release_reservation(&d_a1.target_model, d_a1.reservation_token);
        router.release_reservation(&d_b1.target_model, d_b1.reservation_token);

        // Conversation B turn 2 (even after `chat` becomes completely idle!): sticks to `chat-copy` where its prefix cache lives!
        let body_b2 = br#"{"model":"chat","messages":[{"role":"user","content":"different chat"},{"role":"assistant","content":"hi"},{"role":"user","content":"turn 2"}],"max_tokens":100}"#;
        let d_b2 = router
            .resolve(
                "chat",
                Some("Bearer u2"),
                Some(body_b2),
                false,
                &[],
                &states,
                Some((&rep, t0)),
                t0 + Duration::from_secs(10),
            )
            .unwrap()
            .unwrap();
        assert_eq!(d_b2.target_model, "chat-copy");
        router.release_reservation(&d_b2.target_model, d_b2.reservation_token);

        // Multimodal image request while `chat` is busy: `chat-copy` is `text_only`, so it routes to `chat`!
        let hold_primary = router
            .resolve(
                "chat",
                Some("Bearer u1"),
                Some(body_a1),
                false,
                &[],
                &states,
                Some((&rep, t0)),
                t0 + Duration::from_secs(11),
            )
            .unwrap()
            .unwrap();
        let body_img = br#"{"model":"chat","messages":[{"role":"user","content":[{"type":"text","text":"look"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}],"max_tokens":100}"#;
        let d_img = router
            .resolve(
                "chat",
                Some("Bearer u3"),
                Some(body_img),
                false,
                &[],
                &states,
                Some((&rep, t0)),
                t0 + Duration::from_secs(11),
            )
            .unwrap()
            .unwrap();
        assert_eq!(d_img.target_model, "chat");
        router.release_reservation(&hold_primary.target_model, hold_primary.reservation_token);
        router.release_reservation(&d_img.target_model, d_img.reservation_token);
    }

    #[test]
    fn unknown_model_formats_protocol_exact_openai_and_anthropic_404() {
        let oai: Value =
            serde_json::from_slice(&format_model_not_found_body("/v1/chat/completions", "ghost"))
                .unwrap();
        assert_eq!(oai["error"]["code"], "model_not_found");
        let anth: Value =
            serde_json::from_slice(&format_model_not_found_body("/v1/messages", "ghost")).unwrap();
        assert_eq!(anth["error"]["type"], "not_found_error");
    }
}
