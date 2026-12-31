// SPDX-License-Identifier: Apache-2.0
//! Multi-model swap catalogue configuration (`TOML`) and fail-closed validation.

use serde::{Deserialize, Deserializer};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    net::{IpAddr, Ipv4Addr},
    path::{Path, PathBuf},
    time::Duration,
};

/// Default HTTP body ceiling (32 MiB) matching single-core `flare run`.
pub const DEFAULT_MAX_BODY_BYTES: u64 = 32 << 20;
/// Default queued-request byte ceiling across all waiting requests (256 MiB).
pub const DEFAULT_MAX_QUEUED_BYTES: u64 = 256 << 20;
/// Default queued-request count ceiling across all waiting requests.
pub const DEFAULT_MAX_QUEUED: usize = 256;
/// Default synthetic pool name created when `[pools]` is omitted.
pub const DEFAULT_EXCLUSIVE_POOL: &str = "default";

/// Complete validated multi-model swap catalogue loaded from TOML.
#[derive(Clone, Debug, PartialEq)]
pub struct SwapCatalogue {
    /// Global idle duration after which an inactive loaded model sleeps or stops (`None` = disabled).
    pub global_ttl: Option<Duration>,
    /// Front-door HTTP listener and authentication configuration.
    pub listen: ListenConfig,
    /// Named resource capacity pools (guaranteed non-empty after validation).
    pub pools: BTreeMap<String, u64>,
    /// Configured model entries keyed by canonical swap model ID.
    pub models: BTreeMap<String, ModelEntry>,
    /// Configured alias groups keyed by group name.
    pub alias_groups: BTreeMap<String, AliasGroupConfig>,
    /// Named API keys for caller authentication, band caps, and wake-class restrictions.
    pub keys: BTreeMap<String, ApiKeyEntry>,
    /// Scheduler policy and turn-based parameters.
    pub scheduler: SchedulerConfig,
    /// Lookup table from every declared model ID or model alias to its canonical model ID.
    alias_to_model: BTreeMap<String, String>,
}

/// Listener bind address, optional bearer authentication, and body size limit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListenConfig {
    pub host: IpAddr,
    pub port: u16,
    pub api_key: Option<String>,
    pub api_key_file: Option<PathBuf>,
    pub max_body_bytes: u64,
    /// When `true`, synthesize proxy-measured `timings` if an external non-Helios worker returns
    /// `usage` without `timings`. Off by default so engine-stamped timings are never conflated
    /// with proxy socket timings.
    pub synthesize_missing_timings: bool,
}

impl Default for ListenConfig {
    fn default() -> Self {
        Self {
            host: IpAddr::V4(Ipv4Addr::LOCALHOST),
            port: 8080,
            api_key: None,
            api_key_file: None,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            synthesize_missing_timings: false,
        }
    }
}

/// Lifecycle policy when evicting or idling a worker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SleepPolicy {
    /// `POST /v1/sleep?level=1` (host-DRAM weight backup for fast H2D wake).
    Level1,
    /// `POST /v1/sleep?level=2` (drops weight backing and reloads from local core files on wake).
    Level2,
    /// Try level 1 first and fall back to level 2 when the target GPU is unified-memory integrated.
    #[default]
    Auto,
    /// Terminate the child `flare run` process instead of invoking VMM sleep.
    Process,
}

impl SleepPolicy {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "level1" | "sleep1" => Ok(Self::Level1),
            "2" | "level2" | "sleep2" => Ok(Self::Level2),
            "auto" => Ok(Self::Auto),
            "off" | "none" | "process" | "cold" => Ok(Self::Process),
            other => Err(format!(
                "invalid sleep_level {other:?}: expected \"1\", \"2\", \"auto\", or \"process\""
            )),
        }
    }
}

/// One served model entry in the swap catalogue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelEntry {
    /// Local core path, installed core identifier, or Hugging Face repository passed to `flare run`.
    pub core: Option<String>,
    /// Pre-existing worker HTTP base URL (for example an Orbit rank-zero endpoint); mutually exclusive with `core`.
    pub endpoint: Option<String>,
    /// Additional served names accepted and echoed for this model.
    pub aliases: Vec<String>,
    /// Explicit visible GPU ordinals forwarded as `--gpus` to child `flare run`.
    pub gpus: Vec<u32>,
    /// Explicit tensor-parallel size forwarded as `--tensor-parallel`.
    pub tensor_parallel: Option<u32>,
    /// Explicit signed deployment identifier forwarded as `--deployment`.
    pub deployment: Option<String>,
    /// Per-GPU memory limit forwarded as `--memory-limit`.
    pub memory_limit: Option<String>,
    /// KV cache limit forwarded as `--kv-cache-limit`.
    pub kv_cache_limit: Option<String>,
    /// Maximum concurrent requests tracked by the swap scheduler (`concurrency_limit`).
    pub max_concurrency: usize,
    /// Explicit `max_concurrency` configured in TOML; forwarded as `--max-concurrency` to child
    /// `flare run` only when present so omitted values preserve zero-flag `flare run` auto-sizing.
    pub explicit_max_concurrency: Option<usize>,
    /// Additional validated `flare run` arguments (excluding listener and wake/sleep flags).
    pub extra_args: Vec<String>,
    /// Fixed loopback port for child `flare run` (`None` allocates an ephemeral loopback port).
    pub port: Option<u16>,
    /// Optional bearer token file used when calling the worker's admin and inference routes.
    pub api_key_file: Option<PathBuf>,
    /// Resource pool requirements consumed while this worker is awake or starting.
    pub capacities: BTreeMap<String, u64>,
    /// Relative eviction penalty minimized by `CapacityPlanner`.
    pub evict_cost: u64,
    /// VMM sleep policy applied when the scheduler evicts or idles this worker.
    pub sleep_level: SleepPolicy,
    /// Optional level-1 sleep backing (`"host_ram"` or `"host_vmm"`).
    pub sleep_backing: Option<String>,
    /// Optional `warm_index` parameter forwarded to `POST /v1/sleep`.
    pub warm_index: Option<bool>,
    /// Optional wake mode (`"blocking"` or `"progressive"`) forwarded to `POST /v1/wake_up`.
    pub wake_mode: Option<String>,
    /// Maximum drain wait forwarded as `timeout_seconds` to `POST /v1/sleep` (`1..=3600`).
    pub sleep_timeout: Duration,
    /// Maximum duration allowed for cold startup or VMM wake before failing into backoff.
    pub startup_timeout: Duration,
    /// Grace window for `SIGTERM` process shutdown before `SIGKILL`.
    pub stop_timeout: Duration,
    /// Per-model idle unload timeout (`None` inherits `global_ttl`; `Some(ZERO)` never idles out).
    pub ttl: Option<Duration>,
    /// Start or wake this model eagerly when `flare swap` boots.
    pub preload: bool,
}

/// Alias-group routing balance mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AliasBalance {
    /// Route to the first listed candidate that is currently available (`""` or `"ordered"`).
    #[default]
    Ordered,
    /// Prefer the first listed candidate already in `Ready`, warming `models[0]` in the background.
    Loaded,
    /// Route to the `Ready` candidate with the lowest active + queued load.
    LeastBusy,
    /// Keep requests on `models[0]` until `spill`, then spill compatible conversations onto loaded replicas.
    Overflow,
}

impl AliasBalance {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "ordered" => Ok(Self::Ordered),
            "loaded" => Ok(Self::Loaded),
            "least-busy" | "least_busy" => Ok(Self::LeastBusy),
            "overflow" => Ok(Self::Overflow),
            other => Err(format!(
                "invalid balance {other:?}: expected \"ordered\", \"loaded\", \"least-busy\", or \"overflow\""
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ordered => "ordered",
            Self::Loaded => "loaded",
            Self::LeastBusy => "least-busy",
            Self::Overflow => "overflow",
        }
    }
}

/// Per-member capability limits within an `overflow` alias group.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AliasMemberLimits {
    /// Maximum prompt + output token budget (`0` = unrestricted).
    pub max_tokens: usize,
    /// When `true`, requests carrying multimodal image/audio/video parts bypass this member.
    pub text_only: bool,
}

/// One alias group answering under a shared model name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AliasGroupConfig {
    /// Resolved canonical model IDs in preference order.
    pub models: Vec<String>,
    pub balance: AliasBalance,
    /// Number of active/queued requests `models[0]` absorbs before `overflow` spills to replicas.
    pub spill: usize,
    pub limits: BTreeMap<String, AliasMemberLimits>,
    pub needs: BTreeMap<String, usize>,
    pub band: Option<usize>,
    pub description: Option<String>,
    pub unlisted: bool,
}

/// Configured client API key identity used for band assignment and `wake_classes` gating.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApiKeyEntry {
    pub token: Option<String>,
    pub token_file: Option<PathBuf>,
    pub band: Option<usize>,
    /// Allowed request class names permitted to start/wake an unloaded model (`None` = unrestricted).
    pub wake_classes: Option<Vec<String>>,
}

/// Active scheduler algorithm.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SchedulerPolicy {
    #[default]
    Turns,
    Fifo,
}

/// Per-model eviction disruption policy under `turns`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DisruptionMode {
    /// Door may close once turn expires while requests are still running.
    #[default]
    Allowed,
    /// Model may be evicted only when `in_flight == 0`.
    WhenIdle,
    /// Model is pinned and never evicted by scheduler swaps.
    Never,
}

impl DisruptionMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "allowed" => Ok(Self::Allowed),
            "when_idle" | "whenIdle" => Ok(Self::WhenIdle),
            "never" => Ok(Self::Never),
            other => Err(format!(
                "invalid disruption mode {other:?}: expected \"allowed\", \"when_idle\", or \"never\""
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Allowed => "allowed",
            Self::WhenIdle => "whenIdle",
            Self::Never => "never",
        }
    }
}

/// Concurrency cap applied to other models after an interactive (`band == 0`) request runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PersonGuardConfig {
    pub concurrency: usize,
    pub window: Duration,
}

/// Pre-first-token preemption configuration for band-0 waiters blocked behind a closed door.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreemptConfig {
    pub after: Duration,
    pub max_replays: usize,
    pub max_body_bytes: u64,
}

impl Default for PreemptConfig {
    fn default() -> Self {
        Self {
            after: Duration::ZERO,
            max_replays: 2,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
        }
    }
}

/// Validated `turns` / `fifo` scheduler settings.
#[derive(Clone, Debug, PartialEq)]
pub struct SchedulerConfig {
    pub policy: SchedulerPolicy,
    pub fifo_priority: BTreeMap<String, i64>,
    pub min_turn: Duration,
    pub min_turn_by_band: Vec<Duration>,
    pub idle_release: Duration,
    pub idle_release_by_band: Vec<Duration>,
    pub quick_release: Option<Duration>,
    pub quick_cooldown: Duration,
    pub max_wait: Duration,
    pub band_weights: Vec<f64>,
    pub queue_timeout: Vec<Duration>,
    pub turn_factor: f64,
    pub max_turn_swap: Duration,
    pub default_swap_cost: Duration,
    pub swap_cost: BTreeMap<String, Duration>,
    pub fail_backoff: Duration,
    pub max_fail_backoff: Duration,
    pub restore_after_failed_start: bool,
    pub max_queued: usize,
    pub max_queued_bytes: u64,
    pub disruption: BTreeMap<String, DisruptionMode>,
    pub keep_one_copy: Vec<Vec<String>>,
    pub band_header: String,
    pub caller_header: Option<String>,
    pub default_band: usize,
    pub classes: BTreeMap<String, usize>,
    pub key_bands: BTreeMap<String, usize>,
    pub wake_classes: BTreeMap<String, Vec<String>>,
    pub person_guard: PersonGuardConfig,
    pub preempt: PreemptConfig,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            policy: SchedulerPolicy::Turns,
            fifo_priority: BTreeMap::new(),
            min_turn: Duration::from_secs(10),
            min_turn_by_band: Vec::new(),
            idle_release: Duration::from_secs(3),
            idle_release_by_band: vec![
                Duration::from_secs(1),
                Duration::from_secs(3),
                Duration::from_secs(10),
            ],
            quick_release: Some(Duration::from_millis(300)),
            quick_cooldown: Duration::from_secs(30),
            max_wait: Duration::ZERO,
            band_weights: vec![4.0, 2.0, 1.0],
            queue_timeout: vec![
                Duration::from_secs(5 * 60),
                Duration::from_secs(10 * 60),
                Duration::from_secs(30 * 60),
            ],
            turn_factor: 2.0,
            max_turn_swap: Duration::from_secs(15),
            default_swap_cost: Duration::from_secs(5),
            swap_cost: BTreeMap::new(),
            fail_backoff: Duration::from_secs(60),
            max_fail_backoff: Duration::from_secs(15 * 60),
            restore_after_failed_start: false,
            max_queued: DEFAULT_MAX_QUEUED,
            max_queued_bytes: DEFAULT_MAX_QUEUED_BYTES,
            disruption: BTreeMap::new(),
            keep_one_copy: Vec::new(),
            band_header: "X-Flare-Request-Class".to_owned(),
            caller_header: None,
            default_band: 1,
            classes: BTreeMap::new(),
            key_bands: BTreeMap::new(),
            wake_classes: BTreeMap::new(),
            person_guard: PersonGuardConfig {
                concurrency: 0,
                window: Duration::from_secs(5 * 60),
            },
            preempt: PreemptConfig::default(),
        }
    }
}

impl SwapCatalogue {
    /// Load and validate a TOML swap catalogue from `path`.
    pub fn load(path: &Path) -> Result<Self, String> {
        let content = fs::read_to_string(path)
            .map_err(|err| format!("cannot read swap catalogue {}: {err}", path.display()))?;
        Self::from_toml_str(&content)
            .map_err(|err| format!("invalid swap catalogue {}: {err}", path.display()))
    }

    /// Parse and validate a TOML swap catalogue string.
    pub fn from_toml_str(text: &str) -> Result<Self, String> {
        let raw: RawCatalogue = toml::from_str(text).map_err(|err| err.to_string())?;
        raw.into_validated()
    }

    /// Resolve a model ID or declared model alias to its canonical model ID.
    pub fn resolve_model_id(&self, name: &str) -> Option<&str> {
        self.alias_to_model.get(name).map(String::as_str)
    }

    /// Report whether `queried_name` is either `model_id` itself or one of `model_id`'s declared aliases.
    pub fn model_declares_name(&self, model_id: &str, queried_name: &str) -> bool {
        if model_id == queried_name {
            return true;
        }
        self.models
            .get(model_id)
            .is_some_and(|entry| entry.aliases.iter().any(|alias| alias == queried_name))
    }

    /// Effective idle TTL for `model_id` (`None` when automatic idle unloading is disabled).
    pub fn effective_ttl(&self, model_id: &str) -> Option<Duration> {
        let entry = self.models.get(model_id)?;
        match entry.ttl {
            Some(d) if d.is_zero() => None,
            Some(d) => Some(d),
            None => self.global_ttl.filter(|d| !d.is_zero()),
        }
    }
}

/// Parse a human-readable duration (`"300ms"`, `"10s"`, `"5m"`, `"1h"`, `"0"`, `"off"`).
pub fn parse_duration(raw: &str, field: &str) -> Result<Duration, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{field}: duration must not be empty"));
    }
    if trimmed.eq_ignore_ascii_case("off") || trimmed == "0" {
        return Ok(Duration::ZERO);
    }
    let split_at = trimmed
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(trimmed.len());
    let (num_str, unit) = trimmed.split_at(split_at);
    let value: f64 = num_str
        .parse()
        .map_err(|_| format!("{field}: invalid duration {raw:?}"))?;
    if !value.is_finite() || value < 0.0 {
        return Err(format!("{field}: duration {raw:?} must be non-negative and finite"));
    }
    let scale_secs = match unit.trim() {
        "ms" => 0.001,
        "s" | "" => 1.0,
        "m" => 60.0,
        "h" => 3600.0,
        _ => {
            return Err(format!(
                "{field}: invalid duration unit in {raw:?} (expected ms, s, m, or h)"
            ));
        }
    };
    let secs = value * scale_secs;
    if !secs.is_finite() || secs > (u64::MAX / 2) as f64 {
        return Err(format!("{field}: duration {raw:?} overflows range"));
    }
    Ok(Duration::from_secs_f64(secs))
}

/// Parse an integer or binary-suffixed byte count (`"32M"`, `"256MiB"`, `1048576`).
pub fn parse_byte_size(raw: &str, field: &str) -> Result<u64, String> {
    flare_helios::offload::parse_size(raw).map_err(|err| format!("{field}: {err}"))
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
enum SizeValue {
    Int(u64),
    Text(String),
}

impl SizeValue {
    fn into_bytes(self, field: &str) -> Result<u64, String> {
        match self {
            Self::Int(n) => Ok(n),
            Self::Text(s) => parse_byte_size(&s, field),
        }
    }
}

fn deserialize_optional_size<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<SizeValue>, D::Error> {
    Option::<SizeValue>::deserialize(deserializer)
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawCatalogue {
    global_ttl: Option<String>,
    listen: RawListen,
    pools: BTreeMap<String, u64>,
    models: BTreeMap<String, RawModel>,
    alias_groups: BTreeMap<String, RawAliasGroup>,
    keys: BTreeMap<String, RawKeyEntry>,
    scheduler: RawScheduler,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawListen {
    host: Option<IpAddr>,
    port: Option<u16>,
    api_key: Option<String>,
    api_key_file: Option<PathBuf>,
    #[serde(deserialize_with = "deserialize_optional_size")]
    max_body_bytes: Option<SizeValue>,
    synthesize_missing_timings: Option<bool>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawModel {
    core: Option<String>,
    endpoint: Option<String>,
    aliases: Vec<String>,
    gpus: Vec<u32>,
    tensor_parallel: Option<u32>,
    deployment: Option<String>,
    memory_limit: Option<String>,
    kv_cache_limit: Option<String>,
    max_concurrency: Option<usize>,
    extra_args: Vec<String>,
    port: Option<u16>,
    api_key_file: Option<PathBuf>,
    capacities: BTreeMap<String, u64>,
    evict_cost: Option<u64>,
    sleep_level: Option<String>,
    sleep_backing: Option<String>,
    warm_index: Option<bool>,
    wake_mode: Option<String>,
    sleep_timeout: Option<String>,
    startup_timeout: Option<String>,
    stop_timeout: Option<String>,
    ttl: Option<String>,
    preload: bool,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawAliasGroup {
    models: Vec<String>,
    balance: Option<String>,
    spill: Option<usize>,
    limits: BTreeMap<String, RawAliasLimits>,
    needs: BTreeMap<String, usize>,
    band: Option<usize>,
    description: Option<String>,
    unlisted: bool,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawAliasLimits {
    max_tokens: usize,
    text_only: bool,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawKeyEntry {
    token: Option<String>,
    token_file: Option<PathBuf>,
    band: Option<usize>,
    wake_classes: Option<Vec<String>>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawPersonGuard {
    concurrency: Option<usize>,
    window: Option<String>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawPreempt {
    after: Option<String>,
    max_replays: Option<usize>,
    #[serde(deserialize_with = "deserialize_optional_size")]
    max_body_bytes: Option<SizeValue>,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawScheduler {
    policy: Option<String>,
    fifo_priority: BTreeMap<String, i64>,
    min_turn: Option<String>,
    min_turn_by_band: Option<Vec<String>>,
    idle_release: Option<String>,
    idle_release_by_band: Option<Vec<String>>,
    quick_release: Option<String>,
    quick_cooldown: Option<String>,
    max_wait: Option<String>,
    band_weights: Option<Vec<f64>>,
    queue_timeout: Option<Vec<String>>,
    turn_factor: Option<f64>,
    max_turn_swap: Option<String>,
    default_swap_cost: Option<String>,
    swap_cost: BTreeMap<String, String>,
    fail_backoff: Option<String>,
    max_fail_backoff: Option<String>,
    restore_after_failed_start: Option<bool>,
    max_queued: Option<usize>,
    #[serde(deserialize_with = "deserialize_optional_size")]
    max_queued_bytes: Option<SizeValue>,
    disruption: BTreeMap<String, String>,
    keep_one_copy: Vec<Vec<String>>,
    band_header: Option<String>,
    caller_header: Option<String>,
    default_band: Option<usize>,
    classes: BTreeMap<String, usize>,
    key_bands: BTreeMap<String, usize>,
    wake_classes: BTreeMap<String, Vec<String>>,
    person_guard: Option<RawPersonGuard>,
    preempt: Option<RawPreempt>,
}

impl RawCatalogue {
    fn into_validated(self) -> Result<SwapCatalogue, String> {
        if self.models.is_empty() {
            return Err("catalogue must declare at least one [models.<id>] entry".into());
        }

        let global_ttl = match self.global_ttl {
            Some(raw) => {
                let d = parse_duration(&raw, "global_ttl")?;
                (!d.is_zero()).then_some(d)
            }
            None => None,
        };

        let api_key = self
            .listen
            .api_key
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        if api_key.is_some() && self.listen.api_key_file.is_some() {
            return Err("listen.api_key and listen.api_key_file are mutually exclusive".into());
        }
        let max_body_bytes = match self.listen.max_body_bytes {
            Some(v) => {
                let bytes = v.into_bytes("listen.max_body_bytes")?;
                if bytes == 0 {
                    return Err("listen.max_body_bytes must be positive".into());
                }
                bytes
            }
            None => DEFAULT_MAX_BODY_BYTES,
        };
        let listen = ListenConfig {
            host: self
                .listen
                .host
                .unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST)),
            port: self.listen.port.unwrap_or(8080),
            api_key,
            api_key_file: self.listen.api_key_file,
            max_body_bytes,
            synthesize_missing_timings: self.listen.synthesize_missing_timings.unwrap_or(false),
        };

        let explicit_pools = !self.pools.is_empty();
        let mut pools = self.pools;
        if explicit_pools {
            for (pool, &limit) in &pools {
                if pool.trim().is_empty() {
                    return Err("pools: pool name must not be empty".into());
                }
                if limit == 0 || limit > i64::MAX as u64 {
                    return Err(format!(
                        "pools.{pool}: limit must be between 1 and {}",
                        i64::MAX
                    ));
                }
            }
        } else {
            pools.insert(DEFAULT_EXCLUSIVE_POOL.to_owned(), 1);
        }

        let mut models = BTreeMap::new();
        let mut alias_to_model = BTreeMap::new();
        for (id, raw) in self.models {
            let trimmed_id = id.trim();
            if trimmed_id.is_empty() || trimmed_id != id {
                return Err(format!(
                    "models.{id:?}: model ID must be non-empty without leading or trailing whitespace"
                ));
            }
            if id.contains('+') || id.contains('>') {
                return Err(format!(
                    "models.{id}: model ID must not contain '+' or '>' (reserved for swap_cost direction keys)"
                ));
            }
            let core = raw.core.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty());
            let endpoint = raw
                .endpoint
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty());
            match (&core, &endpoint) {
                (Some(_), Some(_)) => {
                    return Err(format!(
                        "models.{id}: `core` and `endpoint` are mutually exclusive"
                    ));
                }
                (None, None) => {
                    return Err(format!(
                        "models.{id}: must specify either `core` or `endpoint`"
                    ));
                }
                _ => {}
            }
            if let Some(url) = &endpoint {
                let parsed = url::Url::parse(url)
                    .map_err(|err| format!("models.{id}.endpoint: invalid URL {url:?}: {err}"))?;
                if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
                    return Err(format!(
                        "models.{id}.endpoint: {url:?} must be an http:// or https:// URL with a host"
                    ));
                }
            }

            if let Some(prev) = alias_to_model.insert(id.clone(), id.clone()) {
                return Err(format!(
                    "models.{id}: conflicts with alias already declared on model {prev:?}"
                ));
            }
            let mut aliases = Vec::with_capacity(raw.aliases.len());
            for alias in raw.aliases {
                let trimmed = alias.trim();
                if trimmed.is_empty() {
                    return Err(format!("models.{id}.aliases: alias must not be empty"));
                }
                if let Some(prev) = alias_to_model.insert(trimmed.to_owned(), id.clone()) {
                    return Err(format!(
                        "models.{id}.aliases: {trimmed:?} conflicts with model or alias on {prev:?}"
                    ));
                }
                aliases.push(trimmed.to_owned());
            }

            let explicit_max_concurrency = raw.max_concurrency;
            let max_concurrency = explicit_max_concurrency.unwrap_or(16);
            if max_concurrency == 0 {
                return Err(format!("models.{id}.max_concurrency must be at least 1"));
            }
            if raw.tensor_parallel == Some(0) {
                return Err(format!("models.{id}.tensor_parallel must be at least 1"));
            }
            if raw.port == Some(0) {
                return Err(format!("models.{id}.port must be between 1 and 65535"));
            }
            validate_extra_args(&id, &raw.extra_args)?;

            let mut capacities = raw.capacities;
            if !explicit_pools {
                if !capacities.is_empty() {
                    return Err(format!(
                        "models.{id}.capacities requires a top-level [pools] table"
                    ));
                }
                capacities.insert(DEFAULT_EXCLUSIVE_POOL.to_owned(), 1);
            } else {
                for (pool, &req) in &capacities {
                    let Some(&limit) = pools.get(pool) else {
                        return Err(format!(
                            "models.{id}.capacities references undeclared pool {pool:?}"
                        ));
                    };
                    if req > limit {
                        return Err(format!(
                            "models.{id}.capacities.{pool} ({req}) exceeds pool limit ({limit})"
                        ));
                    }
                }
            }

            let evict_cost = raw.evict_cost.unwrap_or(0);
            if evict_cost > i64::MAX as u64 {
                return Err(format!("models.{id}.evict_cost exceeds {}", i64::MAX));
            }
            let sleep_level = match raw.sleep_level.as_deref() {
                Some(s) => SleepPolicy::parse(s).map_err(|e| format!("models.{id}: {e}"))?,
                None => SleepPolicy::Auto,
            };
            if let Some(backing) = raw.sleep_backing.as_deref()
                && !matches!(backing, "host_ram" | "host_vmm")
            {
                return Err(format!(
                    "models.{id}.sleep_backing: expected \"host_ram\" or \"host_vmm\", got {backing:?}"
                ));
            }
            if let Some(mode) = raw.wake_mode.as_deref()
                && !matches!(mode, "blocking" | "progressive")
            {
                return Err(format!(
                    "models.{id}.wake_mode: expected \"blocking\" or \"progressive\", got {mode:?}"
                ));
            }
            let sleep_timeout = match raw.sleep_timeout.as_deref() {
                Some(s) => parse_duration(s, &format!("models.{id}.sleep_timeout"))?,
                None => Duration::from_secs(30),
            };
            if sleep_timeout.as_secs() == 0 || sleep_timeout.as_secs() > 3600 {
                return Err(format!(
                    "models.{id}.sleep_timeout must be between 1s and 3600s"
                ));
            }
            let startup_timeout = match raw.startup_timeout.as_deref() {
                Some(s) => parse_duration(s, &format!("models.{id}.startup_timeout"))?,
                None => Duration::from_secs(300),
            };
            if startup_timeout.is_zero() {
                return Err(format!("models.{id}.startup_timeout must be positive"));
            }
            let stop_timeout = match raw.stop_timeout.as_deref() {
                Some(s) => parse_duration(s, &format!("models.{id}.stop_timeout"))?,
                None => Duration::from_secs(30),
            };
            if stop_timeout.is_zero() {
                return Err(format!("models.{id}.stop_timeout must be positive"));
            }
            let ttl = match raw.ttl.as_deref() {
                Some(s) => Some(parse_duration(s, &format!("models.{id}.ttl"))?),
                None => None,
            };

            models.insert(
                id,
                ModelEntry {
                    core,
                    endpoint,
                    aliases,
                    gpus: raw.gpus,
                    tensor_parallel: raw.tensor_parallel,
                    deployment: raw.deployment,
                    memory_limit: raw.memory_limit,
                    kv_cache_limit: raw.kv_cache_limit,
                    max_concurrency,
                    explicit_max_concurrency,
                    extra_args: raw.extra_args,
                    port: raw.port,
                    api_key_file: raw.api_key_file,
                    capacities,
                    evict_cost,
                    sleep_level,
                    sleep_backing: raw.sleep_backing,
                    warm_index: raw.warm_index,
                    wake_mode: raw.wake_mode,
                    sleep_timeout,
                    startup_timeout,
                    stop_timeout,
                    ttl,
                    preload: raw.preload,
                },
            );
        }

        // Check total pool requirements & evict_cost sums cannot overflow i64 in CapacityPlanner.
        let mut total_evict_cost: u128 = 0;
        for entry in models.values() {
            total_evict_cost += u128::from(entry.evict_cost);
        }
        if total_evict_cost > i64::MAX as u128 {
            return Err("sum of models.*.evict_cost overflows i64".into());
        }
        for pool in pools.keys() {
            let sum: u128 = models
                .values()
                .map(|m| u128::from(m.capacities.get(pool).copied().unwrap_or(0)))
                .sum();
            if sum > i64::MAX as u128 {
                return Err(format!("sum of capacities for pool {pool:?} overflows i64"));
            }
        }

        let mut scheduler = validate_scheduler(self.scheduler, &models, &alias_to_model)?;
        let bands = scheduler.band_weights.len();

        let mut keys = BTreeMap::new();
        for (name, raw) in self.keys {
            let trimmed = name.trim();
            if trimmed.is_empty() || trimmed != name {
                return Err(format!("keys.{name:?}: key name must be non-empty"));
            }
            let token = raw
                .token
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty());
            if token.is_some() && raw.token_file.is_some() {
                return Err(format!(
                    "keys.{name}: `token` and `token_file` are mutually exclusive"
                ));
            }
            if token.is_none() && raw.token_file.is_none() {
                return Err(format!(
                    "keys.{name}: must specify either `token` or `token_file`"
                ));
            }
            if let Some(b) = raw.band {
                if b >= bands {
                    return Err(format!(
                        "keys.{name}.band ({b}) is outside configured bands 0..{}",
                        bands - 1
                    ));
                }
                scheduler.key_bands.entry(name.clone()).or_insert(b);
            }
            if let Some(wc) = &raw.wake_classes {
                scheduler
                    .wake_classes
                    .entry(name.clone())
                    .or_insert_with(|| wc.clone());
            }
            keys.insert(
                name,
                ApiKeyEntry {
                    token,
                    token_file: raw.token_file,
                    band: raw.band,
                    wake_classes: raw.wake_classes,
                },
            );
        }

        let mut alias_groups = BTreeMap::new();
        for (group_name, raw) in self.alias_groups {
            let trimmed = group_name.trim();
            if trimmed.is_empty() || trimmed != group_name {
                return Err(format!(
                    "alias_groups.{group_name:?}: group name must be non-empty"
                ));
            }
            if raw.models.is_empty() {
                return Err(format!(
                    "alias_groups.{group_name}.models must list at least one model"
                ));
            }
            let balance = match raw.balance.as_deref() {
                Some(b) => {
                    AliasBalance::parse(b).map_err(|e| format!("alias_groups.{group_name}: {e}"))?
                }
                None => AliasBalance::Ordered,
            };
            let mut resolved_members = Vec::with_capacity(raw.models.len());
            let mut seen_members = BTreeSet::new();
            for (idx, member) in raw.models.iter().enumerate() {
                let Some(canonical) = alias_to_model.get(member.as_str()) else {
                    return Err(format!(
                        "alias_groups.{group_name}.models[{idx}]: unknown model or alias {member:?}"
                    ));
                };
                if !seen_members.insert(canonical.clone()) {
                    return Err(format!(
                        "alias_groups.{group_name}.models[{idx}]: model {canonical:?} is listed more than once"
                    ));
                }
                resolved_members.push(canonical.clone());
            }

            let owns_primary_name =
                balance == AliasBalance::Overflow && resolved_members[0] == group_name;
            if models.contains_key(&group_name) && !owns_primary_name {
                return Err(format!(
                    "alias_groups.{group_name}: name conflicts with model ID {group_name:?} (only `balance = \"overflow\"` may share its first model's ID)"
                ));
            }
            if let Some(owner) = alias_to_model.get(&group_name)
                && owner != &group_name
            {
                return Err(format!(
                    "alias_groups.{group_name}: name conflicts with model alias on {owner:?}"
                ));
            }

            if balance != AliasBalance::Overflow
                && (raw.spill.unwrap_or(0) != 0
                    || !raw.limits.is_empty()
                    || !raw.needs.is_empty())
            {
                return Err(format!(
                    "alias_groups.{group_name}: `spill`, `limits`, and `needs` are only valid with `balance = \"overflow\"`"
                ));
            }
            let mut limits = BTreeMap::new();
            for (member_key, lim) in raw.limits {
                let Some(canonical) = alias_to_model.get(&member_key) else {
                    return Err(format!(
                        "alias_groups.{group_name}.limits: unknown model {member_key:?}"
                    ));
                };
                if !seen_members.contains(canonical) {
                    return Err(format!(
                        "alias_groups.{group_name}.limits: {member_key:?} is not a member of the group"
                    ));
                }
                limits.insert(
                    canonical.clone(),
                    AliasMemberLimits {
                        max_tokens: lim.max_tokens,
                        text_only: lim.text_only,
                    },
                );
            }
            if let Some(b) = raw.band
                && b >= bands
            {
                return Err(format!(
                    "alias_groups.{group_name}.band ({b}) is outside configured bands 0..{}",
                    bands - 1
                ));
            }
            alias_groups.insert(
                group_name,
                AliasGroupConfig {
                    models: resolved_members,
                    balance,
                    spill: raw.spill.unwrap_or(0),
                    limits,
                    needs: raw.needs,
                    band: raw.band,
                    description: raw.description,
                    unlisted: raw.unlisted,
                },
            );
        }

        Ok(SwapCatalogue {
            global_ttl,
            listen,
            pools,
            models,
            alias_groups,
            keys,
            scheduler,
            alias_to_model,
        })
    }
}

fn validate_extra_args(model_id: &str, args: &[String]) -> Result<(), String> {
    const FORBIDDEN_PREFIXES: &[&str] = &[
        "--host",
        "--port",
        "--wake-on-request",
        "--no-wake-on-request",
        "--sleep-on-idle",
        "--sleep-on-idle-level",
        "--advertise",
        "--no-advertise",
    ];
    for arg in args {
        let trimmed = arg.trim();
        for forbidden in FORBIDDEN_PREFIXES {
            if trimmed == *forbidden || trimmed.starts_with(&format!("{forbidden}=")) {
                return Err(format!(
                    "models.{model_id}.extra_args: {forbidden} is managed exclusively by `flare swap`"
                ));
            }
        }
    }
    Ok(())
}

fn validate_scheduler(
    raw: RawScheduler,
    models: &BTreeMap<String, ModelEntry>,
    alias_to_model: &BTreeMap<String, String>,
) -> Result<SchedulerConfig, String> {
    let mut cfg = SchedulerConfig::default();
    if let Some(policy) = raw.policy.as_deref() {
        cfg.policy = match policy.trim().to_ascii_lowercase().as_str() {
            "turns" => SchedulerPolicy::Turns,
            "fifo" => SchedulerPolicy::Fifo,
            other => {
                return Err(format!(
                    "scheduler.policy: expected \"turns\" or \"fifo\", got {other:?}"
                ));
            }
        };
    }

    let mut seen_fifo = BTreeSet::new();
    for (name, prio) in raw.fifo_priority {
        let Some(canonical) = alias_to_model.get(&name) else {
            return Err(format!(
                "scheduler.fifo_priority: unknown model or alias {name:?}"
            ));
        };
        if !seen_fifo.insert(canonical.clone()) {
            return Err(format!(
                "scheduler.fifo_priority lists model {canonical:?} more than once (by ID or alias)"
            ));
        }
        cfg.fifo_priority.insert(canonical.clone(), prio);
    }

    if let Some(s) = raw.min_turn.as_deref() {
        cfg.min_turn = parse_duration(s, "scheduler.min_turn")?;
        if cfg.min_turn.is_zero() {
            return Err("scheduler.min_turn must be positive".into());
        }
    }
    if let Some(list) = raw.min_turn_by_band {
        cfg.min_turn_by_band = list
            .iter()
            .enumerate()
            .map(|(i, s)| parse_duration(s, &format!("scheduler.min_turn_by_band[{i}]")))
            .collect::<Result<Vec<_>, _>>()?;
    }

    let explicit_idle = raw.idle_release.is_some();
    if let Some(s) = raw.idle_release.as_deref() {
        cfg.idle_release = parse_duration(s, "scheduler.idle_release")?;
        if cfg.idle_release.is_zero() {
            return Err("scheduler.idle_release must be positive".into());
        }
    }
    if let Some(list) = raw.idle_release_by_band {
        if list.is_empty() {
            return Err("scheduler.idle_release_by_band must not be empty when set".into());
        }
        let mut parsed = Vec::with_capacity(list.len());
        for (i, s) in list.iter().enumerate() {
            let d = parse_duration(s, &format!("scheduler.idle_release_by_band[{i}]"))?;
            if d.is_zero() {
                return Err(format!(
                    "scheduler.idle_release_by_band[{i}] must be positive"
                ));
            }
            parsed.push(d);
        }
        cfg.idle_release_by_band = parsed;
    } else if explicit_idle {
        // An explicit scalar `idle_release` without `idle_release_by_band` applies uniformly.
        cfg.idle_release_by_band.clear();
    }

    if let Some(s) = raw.quick_release.as_deref() {
        if s.trim().eq_ignore_ascii_case("off") || s.trim().starts_with('-') {
            cfg.quick_release = None;
        } else {
            cfg.quick_release = Some(parse_duration(s, "scheduler.quick_release")?);
        }
    }
    if let Some(s) = raw.quick_cooldown.as_deref() {
        cfg.quick_cooldown = parse_duration(s, "scheduler.quick_cooldown")?;
        if cfg.quick_cooldown.is_zero() {
            return Err("scheduler.quick_cooldown must be positive".into());
        }
    }
    if let Some(s) = raw.max_wait.as_deref() {
        cfg.max_wait = parse_duration(s, "scheduler.max_wait")?;
    }
    if let Some(weights) = raw.band_weights {
        if weights.is_empty() {
            return Err("scheduler.band_weights must not be empty".into());
        }
        for (i, &w) in weights.iter().enumerate() {
            if !w.is_finite() || w <= 0.0 {
                return Err(format!(
                    "scheduler.band_weights[{i}] must be finite and positive"
                ));
            }
        }
        cfg.band_weights = weights;
    }
    if let Some(timeouts) = raw.queue_timeout {
        if timeouts.is_empty() {
            return Err("scheduler.queue_timeout must not be empty".into());
        }
        let mut parsed = Vec::with_capacity(timeouts.len());
        for (i, s) in timeouts.iter().enumerate() {
            let d = parse_duration(s, &format!("scheduler.queue_timeout[{i}]"))?;
            if d.is_zero() {
                return Err(format!("scheduler.queue_timeout[{i}] must be positive"));
            }
            parsed.push(d);
        }
        cfg.queue_timeout = parsed;
    }
    if let Some(tf) = raw.turn_factor {
        if !tf.is_finite() || tf <= 0.0 {
            return Err("scheduler.turn_factor must be finite and positive".into());
        }
        cfg.turn_factor = tf;
    }
    if let Some(s) = raw.max_turn_swap.as_deref() {
        cfg.max_turn_swap = parse_duration(s, "scheduler.max_turn_swap")?;
        if cfg.max_turn_swap.is_zero() {
            return Err("scheduler.max_turn_swap must be positive".into());
        }
    }
    if let Some(s) = raw.default_swap_cost.as_deref() {
        cfg.default_swap_cost = parse_duration(s, "scheduler.default_swap_cost")?;
        if cfg.default_swap_cost.is_zero() {
            return Err("scheduler.default_swap_cost must be positive".into());
        }
    }
    for (key, dur_str) in raw.swap_cost {
        let d = parse_duration(&dur_str, &format!("scheduler.swap_cost.{key:?}"))?;
        let referenced: Vec<&str> = if let Some((from, to)) = key.split_once('>') {
            if from.is_empty() || to.is_empty() || to.contains('>') || to.contains('+') {
                return Err(format!(
                    "scheduler.swap_cost: malformed directional key {key:?} (expected \"a>b\" or \"a+c>b\")"
                ));
            }
            let mut names: Vec<&str> = from.split('+').collect();
            names.push(to);
            names
        } else {
            vec![key.as_str()]
        };
        for name in referenced {
            if !models.contains_key(name) {
                return Err(format!(
                    "scheduler.swap_cost: unknown model ID {name:?} in {key:?}"
                ));
            }
        }
        cfg.swap_cost.insert(key, d);
    }

    if let Some(s) = raw.fail_backoff.as_deref() {
        cfg.fail_backoff = parse_duration(s, "scheduler.fail_backoff")?;
        if cfg.fail_backoff.is_zero() {
            return Err("scheduler.fail_backoff must be positive".into());
        }
    }
    if let Some(s) = raw.max_fail_backoff.as_deref() {
        cfg.max_fail_backoff = parse_duration(s, "scheduler.max_fail_backoff")?;
        if cfg.max_fail_backoff < cfg.fail_backoff {
            return Err(
                "scheduler.max_fail_backoff must be at least scheduler.fail_backoff".into(),
            );
        }
    }
    if let Some(restore) = raw.restore_after_failed_start {
        cfg.restore_after_failed_start = restore;
    }
    if let Some(mq) = raw.max_queued {
        if mq == 0 {
            return Err("scheduler.max_queued must be at least 1".into());
        }
        cfg.max_queued = mq;
    }
    if let Some(mqb) = raw.max_queued_bytes {
        let bytes = mqb.into_bytes("scheduler.max_queued_bytes")?;
        if bytes == 0 {
            return Err("scheduler.max_queued_bytes must be positive".into());
        }
        cfg.max_queued_bytes = bytes;
    }

    for (model_id, mode_str) in raw.disruption {
        if !models.contains_key(&model_id) {
            return Err(format!("scheduler.disruption: unknown model {model_id:?}"));
        }
        let mode = DisruptionMode::parse(&mode_str)
            .map_err(|e| format!("scheduler.disruption.{model_id}: {e}"))?;
        cfg.disruption.insert(model_id, mode);
    }

    for (idx, group) in raw.keep_one_copy.into_iter().enumerate() {
        if group.is_empty() {
            return Err(format!("scheduler.keep_one_copy[{idx}] must not be empty"));
        }
        for model_id in &group {
            if !models.contains_key(model_id) {
                return Err(format!(
                    "scheduler.keep_one_copy[{idx}]: unknown model {model_id:?}"
                ));
            }
        }
        cfg.keep_one_copy.push(group);
    }

    if let Some(header) = raw.band_header {
        let trimmed = header.trim();
        if trimmed.is_empty() {
            return Err("scheduler.band_header must not be empty".into());
        }
        cfg.band_header = trimmed.to_owned();
    }
    cfg.caller_header = raw
        .caller_header
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());

    let bands = cfg.band_weights.len();
    if let Some(db) = raw.default_band {
        if db >= bands {
            return Err(format!(
                "scheduler.default_band ({db}) is outside configured bands 0..{}",
                bands - 1
            ));
        }
        cfg.default_band = db;
    } else if cfg.default_band >= bands {
        cfg.default_band = bands - 1;
    }

    for (class_name, band) in raw.classes {
        if band >= bands {
            return Err(format!(
                "scheduler.classes.{class_name}: band {band} is outside configured bands 0..{}",
                bands - 1
            ));
        }
        cfg.classes
            .insert(class_name.trim().to_ascii_lowercase(), band);
    }
    for (key_name, band) in raw.key_bands {
        if band >= bands {
            return Err(format!(
                "scheduler.key_bands.{key_name}: band {band} is outside configured bands 0..{}",
                bands - 1
            ));
        }
        cfg.key_bands.insert(key_name, band);
    }
    cfg.wake_classes = raw.wake_classes;

    if let Some(pg) = raw.person_guard {
        let concurrency = pg.concurrency.unwrap_or(0);
        let window = match pg.window.as_deref() {
            Some(s) => parse_duration(s, "scheduler.person_guard.window")?,
            None => Duration::from_secs(5 * 60),
        };
        if concurrency > 0 && window.is_zero() {
            return Err(
                "scheduler.person_guard.window must be positive when concurrency > 0".into(),
            );
        }
        cfg.person_guard = PersonGuardConfig {
            concurrency,
            window,
        };
    }

    if let Some(pr) = raw.preempt {
        let after = match pr.after.as_deref() {
            Some(s) => parse_duration(s, "scheduler.preempt.after")?,
            None => Duration::ZERO,
        };
        let max_replays = pr.max_replays.unwrap_or(2);
        if max_replays == 0 {
            return Err("scheduler.preempt.max_replays must be at least 1".into());
        }
        let max_body_bytes = match pr.max_body_bytes {
            Some(v) => {
                let b = v.into_bytes("scheduler.preempt.max_body_bytes")?;
                if b == 0 {
                    return Err("scheduler.preempt.max_body_bytes must be positive".into());
                }
                b
            }
            None => DEFAULT_MAX_BODY_BYTES,
        };
        cfg.preempt = PreemptConfig {
            after,
            max_replays,
            max_body_bytes,
        };
    }

    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimal_single_gpu_catalogue_defaults_to_exclusive_pool_and_turns() {
        let cat = SwapCatalogue::from_toml_str(
            r#"
[models.qwen]
core = "Qwen/Qwen3-30B-FLARE"
aliases = ["coder"]

[models.glimmer]
core = "/srv/cores/glimmer.safetensors"
sleep_level = "1"
"#,
        )
        .unwrap();

        assert_eq!(cat.pools.get(DEFAULT_EXCLUSIVE_POOL), Some(&1));
        assert_eq!(
            cat.models["qwen"].capacities.get(DEFAULT_EXCLUSIVE_POOL),
            Some(&1)
        );
        assert_eq!(
            cat.models["glimmer"].capacities.get(DEFAULT_EXCLUSIVE_POOL),
            Some(&1)
        );
        assert_eq!(cat.models["glimmer"].sleep_level, SleepPolicy::Level1);
        assert_eq!(cat.resolve_model_id("coder"), Some("qwen"));
        assert_eq!(cat.resolve_model_id("qwen"), Some("qwen"));
        assert!(cat.model_declares_name("qwen", "coder"));
        assert!(!cat.model_declares_name("glimmer", "coder"));
        assert_eq!(cat.scheduler.policy, SchedulerPolicy::Turns);
        assert_eq!(cat.scheduler.min_turn, Duration::from_secs(10));
        assert_eq!(
            cat.scheduler.quick_release,
            Some(Duration::from_millis(300))
        );
    }

    #[test]
    fn full_catalogue_with_pools_alias_groups_keys_and_scheduler_parses_cleanly() {
        let cat = SwapCatalogue::from_toml_str(
            r#"
global_ttl = "10m"

[listen]
host = "0.0.0.0"
port = 9090
max_body_bytes = "64M"

[pools]
gpu0 = 32000
ram = 128000

[models.chat-a]
core = "/models/chat-a.safetensors"
aliases = ["chat-primary"]
capacities = { gpu0 = 28000, ram = 16000 }
evict_cost = 10
sleep_level = "2"
ttl = "0s"

[models.chat-b]
endpoint = "http://127.0.0.1:8102"
capacities = { gpu0 = 28000, ram = 24000 }
evict_cost = 20
sleep_level = "1"
sleep_backing = "host_vmm"
wake_mode = "progressive"

[models.embed]
core = "/models/embed.safetensors"
capacities = { gpu0 = 2000, ram = 2000 }
evict_cost = 100

[alias_groups."chat-a"]
models = ["chat-primary", "chat-b"]
balance = "overflow"
spill = 4
limits = { chat-b = { max_tokens = 65536, text_only = true } }
needs = { "chat-256k" = 262144 }

[alias_groups."embeddings"]
models = ["embed"]
balance = "least-busy"

[keys.farm]
token = "secret-farm-token"
band = 0
wake_classes = ["interactive"]

[scheduler]
policy = "turns"
min_turn = "12s"
min_turn_by_band = ["5s", "0s", "0s"]
idle_release_by_band = ["1s", "4s", "12s"]
quick_release = "250ms"
quick_cooldown = "45s"
band_weights = [8.0, 2.0, 1.0]
queue_timeout = ["3m", "10m", "30m"]
turn_factor = 2.5
max_turn_swap = "20s"
swap_cost = { "chat-a>chat-b" = "2s", "chat-b>chat-a" = "4.5s" }
disruption = { embed = "never" }
keep_one_copy = [["chat-a", "chat-b"]]
classes = { interactive = 0, agent = 1, batch = 2 }
person_guard = { concurrency = 2, window = "3m" }
preempt = { after = "20s", max_replays = 2, max_body_bytes = "16M" }
"#,
        )
        .unwrap();

        assert_eq!(cat.effective_ttl("chat-a"), None);
        assert_eq!(cat.effective_ttl("chat-b"), Some(Duration::from_secs(600)));
        assert_eq!(cat.listen.max_body_bytes, 64 << 20);
        assert_eq!(cat.alias_groups["chat-a"].models, vec!["chat-a", "chat-b"]);
        assert_eq!(cat.alias_groups["chat-a"].balance, AliasBalance::Overflow);
        assert_eq!(cat.scheduler.key_bands.get("farm"), Some(&0));
        assert_eq!(
            cat.scheduler.wake_classes.get("farm"),
            Some(&vec!["interactive".to_owned()])
        );
    }

    #[test]
    fn rejects_invalid_and_conflicting_configurations() {
        let invalid_cases = [
            ("", "at least one [models.<id>]"),
            (
                "[models.a]\ncore = \"x\"\nendpoint = \"http://127.0.0.1:8000\"\n",
                "mutually exclusive",
            ),
            ("[models.a]\naliases = [\"dup\"]\n[models.b]\ncore = \"y\"\n", "either `core` or `endpoint`"),
            (
                "[models.a]\ncore = \"x\"\naliases = [\"b\"]\n[models.b]\ncore = \"y\"\n",
                "conflicts",
            ),
            (
                "[pools]\ngpu0 = 10\n[models.a]\ncore = \"x\"\ncapacities = { gpu0 = 20 }\n",
                "exceeds pool limit",
            ),
            (
                "[models.a]\ncore = \"x\"\nextra_args = [\"--wake-on-request\"]\n",
                "managed exclusively",
            ),
            (
                "[models.a]\ncore = \"x\"\n[alias_groups.a]\nmodels = [\"a\"]\nbalance = \"loaded\"\n",
                "conflicts with model ID",
            ),
            (
                "[models.a]\ncore = \"x\"\n[alias_groups.g]\nmodels = [\"a\"]\nbalance = \"loaded\"\nspill = 2\n",
                "only valid with `balance = \"overflow\"`",
            ),
            (
                "[models.a]\ncore = \"x\"\n[scheduler]\nswap_cost = { \"a>missing\" = \"2s\" }\n",
                "unknown model ID",
            ),
            (
                "[models.a]\ncore = \"x\"\nunknown_key = 1\n",
                "unknown field",
            ),
        ];

        for (toml_str, expected_substring) in invalid_cases {
            let err = SwapCatalogue::from_toml_str(toml_str).unwrap_err();
            assert!(
                err.contains(expected_substring),
                "expected error containing {expected_substring:?}, got {err:?}"
            );
        }
    }
}
