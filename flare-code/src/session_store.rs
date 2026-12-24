/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Client-side session metadata storage and non-invasive Git working-tree snapshots.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::Write,
    path::{Component, Path, PathBuf},
    process::Command,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use ignore::WalkBuilder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("invalid session id {0:?}")]
    InvalidSessionId(String),
    #[error("session {0:?} not found")]
    NotFound(String),
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported session layout version {version} at {path}")]
    UnsupportedLayout { path: PathBuf, version: u32 },
    #[error("git tree restore error: {0}")]
    Git(String),
}

/// Public alias for [`StoreError`].
pub type SessionStoreError = StoreError;

/// Turn-boundary checkpoint persisted inside [`SessionRecord`] for atomic `/rewind`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnCheckpoint {
    pub turn_index: usize,
    pub continuation_id: String,
    pub git_tree_oid: Option<String>,
    pub summary: String,
    pub created_unix_ms: u64,
    pub transcript_len: usize,
}

/// Persisted assistant tool call inside [`StoredMessage`] for clean session rebuilds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

/// Fallback transcript entry persisted for recovery when an ephemeral continuation expires.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredMessage {
    pub role: String,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<StoredToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(default)]
    pub is_error: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub image_urls: Vec<String>,
}

/// Persistent client session record stored outside the workspace under XDG data storage.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionRecord {
    pub session_id: String,
    pub continuation_id: String,
    pub git_tree_oid: Option<String>,
    pub model_id: String,
    /// SHA-256 fingerprint of message 0 (system prompt) and the static session tool catalog used
    /// when `continuation_id` was created. When absent or mismatched on resume/rewind, the
    /// continuation is rebuilt from `transcript_fallback` so tool schemas and system instructions
    /// stay in sync across client upgrades and capability changes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_fingerprint: Option<String>,
    pub created_unix_ms: u64,
    pub updated_unix_ms: u64,
    pub title: String,
    #[serde(default)]
    pub transcript_fallback: Vec<StoredMessage>,
    #[serde(default)]
    pub checkpoints: Vec<TurnCheckpoint>,
}

impl SessionRecord {
    /// Listing metadata for this record, without the fallback transcript.
    pub fn summary(&self) -> SessionSummary {
        SessionSummary {
            session_id: self.session_id.clone(),
            title: self.title.clone(),
            model_id: self.model_id.clone(),
            created_unix_ms: self.created_unix_ms,
            updated_unix_ms: self.updated_unix_ms,
            message_count: self.transcript_fallback.len(),
            user_turns: user_turn_count(&self.transcript_fallback),
        }
    }
}

/// Listing metadata for one persisted session, which is all a session picker needs from a record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSummary {
    pub session_id: String,
    pub title: String,
    pub model_id: String,
    pub created_unix_ms: u64,
    pub updated_unix_ms: u64,
    /// Fallback transcript messages the session carries.
    pub message_count: usize,
    /// User messages in the fallback transcript.
    pub user_turns: usize,
}

/// Layout version of [`SessionManifest`]. A `{session_id}.json` without this version is a record
/// whose transcript was stored inline, and is migrated to a manifest plus transcript log when it is
/// first read.
const MANIFEST_VERSION: u32 = 1;

/// Metadata of one persisted session, stored as `{session_id}.json`.
///
/// The fallback transcript and the turn checkpoints live in the sibling transcript log, one entry
/// per line; `log_bytes` is the committed byte length of that log when this manifest was written.
/// Loading folds only bytes through `log_bytes`, and saving appends to the log only when both the
/// file on disk and the manifest match this store's recorded revision.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct SessionManifest {
    version: u32,
    session_id: String,
    continuation_id: String,
    git_tree_oid: Option<String>,
    model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prefix_fingerprint: Option<String>,
    created_unix_ms: u64,
    updated_unix_ms: u64,
    title: String,
    /// Fallback transcript messages the session carries.
    message_count: usize,
    /// User messages in the fallback transcript.
    user_turns: usize,
    log_bytes: u64,
}

impl SessionManifest {
    fn from_record(record: &SessionRecord, log_bytes: u64) -> Self {
        Self {
            version: MANIFEST_VERSION,
            session_id: record.session_id.clone(),
            continuation_id: record.continuation_id.clone(),
            git_tree_oid: record.git_tree_oid.clone(),
            model_id: record.model_id.clone(),
            prefix_fingerprint: record.prefix_fingerprint.clone(),
            created_unix_ms: record.created_unix_ms,
            updated_unix_ms: record.updated_unix_ms,
            title: record.title.clone(),
            message_count: record.transcript_fallback.len(),
            user_turns: user_turn_count(&record.transcript_fallback),
            log_bytes,
        }
    }

    fn summary(&self) -> SessionSummary {
        SessionSummary {
            session_id: self.session_id.clone(),
            title: self.title.clone(),
            model_id: self.model_id.clone(),
            created_unix_ms: self.created_unix_ms,
            updated_unix_ms: self.updated_unix_ms,
            message_count: self.message_count,
            user_turns: self.user_turns,
        }
    }

    fn into_record(
        self,
        transcript_fallback: Vec<StoredMessage>,
        checkpoints: Vec<TurnCheckpoint>,
    ) -> SessionRecord {
        SessionRecord {
            session_id: self.session_id,
            continuation_id: self.continuation_id,
            git_tree_oid: self.git_tree_oid,
            model_id: self.model_id,
            prefix_fingerprint: self.prefix_fingerprint,
            created_unix_ms: self.created_unix_ms,
            updated_unix_ms: self.updated_unix_ms,
            title: self.title,
            transcript_fallback,
            checkpoints,
        }
    }
}

fn user_turn_count(messages: &[StoredMessage]) -> usize {
    messages
        .iter()
        .filter(|message| message.role == "user")
        .count()
}

/// One line of the transcript log: either a fallback transcript message or a turn checkpoint.
/// Messages keep their relative order and checkpoints keep theirs, so the two kinds may interleave.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", content = "entry", rename_all = "snake_case")]
enum TranscriptLogEntry {
    Message(StoredMessage),
    Checkpoint(TurnCheckpoint),
}

/// Borrowed counterpart of [`TranscriptLogEntry`] for serializing an existing message or checkpoint
/// without cloning it.
#[derive(Serialize)]
struct TranscriptLogLine<'a, T: Serialize> {
    kind: &'static str,
    entry: &'a T,
}

/// Encodes the entries of a transcript log, one compact JSON line per message and per checkpoint.
fn encode_log_lines(
    messages: &[StoredMessage],
    checkpoints: &[TurnCheckpoint],
) -> Result<Vec<u8>, StoreError> {
    let mut payload = Vec::new();
    for message in messages {
        serde_json::to_writer(
            &mut payload,
            &TranscriptLogLine {
                kind: "message",
                entry: message,
            },
        )?;
        payload.push(b'\n');
    }
    for checkpoint in checkpoints {
        serde_json::to_writer(
            &mut payload,
            &TranscriptLogLine {
                kind: "checkpoint",
                entry: checkpoint,
            },
        )?;
        payload.push(b'\n');
    }
    Ok(payload)
}

/// Folds a transcript log into its messages and checkpoints.
///
/// The third element is the byte length of the complete lines: a final line that has no terminator
/// or does not parse is the tail of an interrupted append, and the fold ends before it.
fn fold_transcript_log(bytes: &[u8]) -> (Vec<StoredMessage>, Vec<TurnCheckpoint>, u64) {
    let mut messages = Vec::new();
    let mut checkpoints = Vec::new();
    let mut complete = 0u64;
    let mut start = 0usize;
    while let Some(offset) = bytes[start..].iter().position(|&b| b == b'\n') {
        let end = start + offset;
        let Ok(entry) = serde_json::from_slice::<TranscriptLogEntry>(&bytes[start..end]) else {
            break;
        };
        match entry {
            TranscriptLogEntry::Message(message) => messages.push(message),
            TranscriptLogEntry::Checkpoint(checkpoint) => checkpoints.push(checkpoint),
        }
        start = end + 1;
        complete = start as u64;
    }
    (messages, checkpoints, complete)
}

/// Probe for distinguishing versioned manifests from legacy inline records without falling back
/// from an unknown or malformed versioned manifest.
#[derive(Deserialize)]
struct LayoutProbe {
    version: Option<u32>,
}

/// Compact revision watermark for one session's transcript log.
#[derive(Clone, Debug, PartialEq, Eq)]
struct LogRevision {
    log_bytes: u64,
    message_count: usize,
    checkpoint_count: usize,
    digest: [u8; 32],
}

struct HashWriter<'a>(&'a mut Sha256);

impl Write for HashWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Computes a deterministic SHA-256 digest of the messages and checkpoints in order without
/// allocating a serialized copy of the transcript.
fn logical_digest(
    messages: &[StoredMessage],
    checkpoints: &[TurnCheckpoint],
) -> Result<[u8; 32], StoreError> {
    let mut hasher = Sha256::new();
    hasher.update((messages.len() as u64).to_le_bytes());
    for message in messages {
        hasher.update(b"M");
        serde_json::to_writer(HashWriter(&mut hasher), message)?;
        hasher.update(b"\n");
    }
    hasher.update((checkpoints.len() as u64).to_le_bytes());
    for checkpoint in checkpoints {
        hasher.update(b"C");
        serde_json::to_writer(HashWriter(&mut hasher), checkpoint)?;
        hasher.update(b"\n");
    }
    Ok(hasher.finalize().into())
}

/// Returns the current UNIX timestamp in milliseconds.
pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Generates a unique, sortable, filesystem-safe session identifier.
pub fn generate_session_id() -> String {
    let ms = now_unix_ms();
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let mut hasher = Sha256::new();
    hasher.update(ms.to_le_bytes());
    hasher.update(pid.to_le_bytes());
    hasher.update(seq.to_le_bytes());
    let digest = hasher.finalize();
    format!(
        "s-{ms:013x}-{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3]
    )
}

/// Computes the 16-hex-character repository hash key used to partition session and log directories.
pub fn repo_hash(repo_root: &Path) -> String {
    let canonical = fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
    let mut hasher = Sha256::new();
    hasher.update(canonical.to_string_lossy().as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(16);
    for byte in &digest[..8] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

/// Resolves the default user session store directory (`~/.local/share/flare-code/sessions`,
/// falling back to the system temp directory when `home` is `None`).
pub fn default_sessions_base_dir(home: Option<&Path>) -> PathBuf {
    if let Some(home) = home {
        return home
            .join(".local")
            .join("share")
            .join("flare-code")
            .join("sessions");
    }
    std::env::temp_dir().join("flare-code").join("sessions")
}

/// File-backed store for [`SessionRecord`]s scoped to one repository.
///
/// Each session is a `{session_id}.json` manifest holding its metadata, beside a
/// `{session_id}.transcript.jsonl` log holding its fallback transcript and turn checkpoints, one
/// JSON entry per line. A save that extends the transcript appends only the new entries and
/// rewrites the manifest, so its cost follows the new entries rather than the whole session.
#[derive(Clone, Debug)]
pub struct SessionStore {
    repo_dir: PathBuf,
    /// Compact revision watermark last written or loaded per session in this process.
    written: Arc<Mutex<BTreeMap<String, LogRevision>>>,
}

impl SessionStore {
    pub fn for_repo(repo_root: &Path, home: Option<&Path>) -> Self {
        Self::with_base_dir(default_sessions_base_dir(home), repo_root)
    }

    pub fn with_base_dir(base_dir: PathBuf, repo_root: &Path) -> Self {
        let hash = repo_hash(repo_root);
        Self {
            repo_dir: base_dir.join(hash),
            written: Arc::new(Mutex::new(BTreeMap::new())),
        }
    }

    pub fn repo_dir(&self) -> &Path {
        &self.repo_dir
    }

    pub fn logs_dir(&self) -> PathBuf {
        self.repo_dir.join("logs")
    }

    fn validate_session_id(session_id: &str) -> Result<(), StoreError> {
        if session_id.is_empty()
            || session_id.len() > 128
            || !session_id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Err(StoreError::InvalidSessionId(session_id.to_owned()));
        }
        Ok(())
    }

    fn record_path(&self, session_id: &str) -> Result<PathBuf, StoreError> {
        Self::validate_session_id(session_id)?;
        Ok(self.repo_dir.join(format!("{session_id}.json")))
    }

    /// Path of the transcript log holding the fallback transcript and turn checkpoints of
    /// `session_id`.
    fn log_path(&self, session_id: &str) -> Result<PathBuf, StoreError> {
        Self::validate_session_id(session_id)?;
        Ok(self.repo_dir.join(format!("{session_id}.transcript.jsonl")))
    }

    /// Writes the whole transcript log of `record` through a temporary file and rename, and returns
    /// the log's byte length.
    fn rewrite_log(&self, log_path: &Path, record: &SessionRecord) -> Result<u64, StoreError> {
        let payload = encode_log_lines(&record.transcript_fallback, &record.checkpoints)?;
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = self.repo_dir.join(format!(
            ".tmp-{}-{}-{seq}.jsonl",
            record.session_id,
            std::process::id()
        ));
        let write_result = (|| -> std::io::Result<()> {
            let mut file = File::create(&tmp_path)?;
            file.write_all(&payload)?;
            fs::rename(&tmp_path, log_path)?;
            Ok(())
        })();
        if let Err(source) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(StoreError::Io {
                path: log_path.to_path_buf(),
                source,
            });
        }
        Ok(payload.len() as u64)
    }

    /// Appends `payload` to the transcript log at `log_path`.
    fn append_log(&self, log_path: &Path, payload: &[u8]) -> Result<(), StoreError> {
        let mut file = File::options()
            .append(true)
            .open(log_path)
            .map_err(|source| StoreError::Io {
                path: log_path.to_path_buf(),
                source,
            })?;
        file.write_all(payload).map_err(|source| StoreError::Io {
            path: log_path.to_path_buf(),
            source,
        })
    }

    /// Writes `manifest` as `{session_id}.json` through a temporary file and rename.
    fn write_manifest(
        &self,
        manifest_path: &Path,
        manifest: &SessionManifest,
    ) -> Result<(), StoreError> {
        let payload = serde_json::to_vec(manifest)?;
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = self.repo_dir.join(format!(
            ".tmp-{}-{}-{seq}.json",
            manifest.session_id,
            std::process::id()
        ));
        let write_result = (|| -> std::io::Result<()> {
            let mut file = File::create(&tmp_path)?;
            file.write_all(&payload)?;
            file.write_all(b"\n")?;
            fs::rename(&tmp_path, manifest_path)?;
            Ok(())
        })();
        if let Err(source) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(StoreError::Io {
                path: manifest_path.to_path_buf(),
                source,
            });
        }
        Ok(())
    }

    /// Records the compact revision watermark for `record`'s transcript log.
    fn remember(&self, record: &SessionRecord, log_bytes: u64) {
        let Ok(digest) = logical_digest(&record.transcript_fallback, &record.checkpoints) else {
            return;
        };
        if let Ok(mut written) = self.written.lock() {
            written.insert(
                record.session_id.clone(),
                LogRevision {
                    log_bytes,
                    message_count: record.transcript_fallback.len(),
                    checkpoint_count: record.checkpoints.len(),
                    digest,
                },
            );
        }
    }

    /// Returns the revision watermark when the manifest and transcript log on disk still match
    /// what this store last wrote or loaded and `record` only adds entries after it.
    fn appendable(
        &self,
        record: &SessionRecord,
        manifest_path: &Path,
        log_path: &Path,
    ) -> Option<LogRevision> {
        let rev = self
            .written
            .lock()
            .ok()
            .and_then(|written| written.get(&record.session_id).cloned())?;
        let on_disk = fs::metadata(log_path).ok()?.len();
        if on_disk != rev.log_bytes {
            return None;
        }
        let manifest_bytes = fs::read(manifest_path).ok()?;
        let manifest: SessionManifest = serde_json::from_slice(&manifest_bytes).ok()?;
        if manifest.version != MANIFEST_VERSION || manifest.log_bytes != rev.log_bytes {
            return None;
        }
        if record.transcript_fallback.len() < rev.message_count
            || record.checkpoints.len() < rev.checkpoint_count
        {
            return None;
        }
        let prefix_digest = logical_digest(
            &record.transcript_fallback[..rev.message_count],
            &record.checkpoints[..rev.checkpoint_count],
        )
        .ok()?;
        if prefix_digest != rev.digest {
            return None;
        }
        Some(rev)
    }

    /// Persists `record` as its manifest plus transcript log and returns the manifest path.
    ///
    /// A save whose transcript and checkpoints only add entries after what this store last wrote for
    /// the session, while both the manifest and the log on disk still match that revision, appends
    /// the new entries. Any other save — one that shortens or rewrites the transcript, one in a
    /// process that did not load the session, or one whose manifest or log was changed by another
    /// writer or an interrupted append — rewrites the whole log through a temporary file and
    /// rename. The manifest is rewritten on every save, and both files are replaced by rename, so
    /// a reader sees either the previous or the new revision of each; loading folds only bytes up
    /// to `manifest.log_bytes`, so uncommitted trailing bytes are ignored.
    pub fn save_session(&self, record: &SessionRecord) -> Result<PathBuf, StoreError> {
        let manifest_path = self.record_path(&record.session_id)?;
        let log_path = self.log_path(&record.session_id)?;
        fs::create_dir_all(&self.repo_dir).map_err(|source| StoreError::Io {
            path: self.repo_dir.clone(),
            source,
        })?;

        let log_bytes = match self.appendable(record, &manifest_path, &log_path) {
            Some(rev) => {
                let payload = encode_log_lines(
                    &record.transcript_fallback[rev.message_count..],
                    &record.checkpoints[rev.checkpoint_count..],
                )?;
                let appended = if payload.is_empty() {
                    Ok(())
                } else {
                    self.append_log(&log_path, &payload)
                };
                match appended {
                    Ok(()) => rev.log_bytes + payload.len() as u64,
                    Err(_) => self.rewrite_log(&log_path, record)?,
                }
            }
            None => self.rewrite_log(&log_path, record)?,
        };

        let manifest = SessionManifest::from_record(record, log_bytes);
        self.write_manifest(&manifest_path, &manifest)?;
        self.remember(record, log_bytes);
        Ok(manifest_path)
    }

    /// Loads one persisted [`SessionRecord`] by `session_id`, folding its transcript log up to
    /// `manifest.log_bytes`.
    ///
    /// A `{session_id}.json` without a `version` field is a legacy record written with its
    /// transcript inline and is migrated to a manifest plus transcript log before being returned.
    /// Any versioned file with an unknown version or malformed manifest schema returns an error
    /// without touching its transcript log.
    pub fn load_session(&self, session_id: &str) -> Result<SessionRecord, StoreError> {
        let manifest_path = self.record_path(session_id)?;
        let bytes = match fs::read(&manifest_path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(StoreError::NotFound(session_id.to_owned()));
            }
            Err(source) => {
                return Err(StoreError::Io {
                    path: manifest_path,
                    source,
                });
            }
        };
        let probe: LayoutProbe = serde_json::from_slice(&bytes)?;
        if let Some(version) = probe.version {
            if version != MANIFEST_VERSION {
                return Err(StoreError::UnsupportedLayout {
                    path: manifest_path,
                    version,
                });
            }
            let manifest: SessionManifest = serde_json::from_slice(&bytes)?;
            let log_path = self.log_path(session_id)?;
            let log = match fs::read(&log_path) {
                Ok(log) => log,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => Vec::new(),
                Err(source) => {
                    return Err(StoreError::Io {
                        path: log_path,
                        source,
                    });
                }
            };
            let committed_len = log.len().min(manifest.log_bytes as usize);
            let committed_bytes = manifest.log_bytes;
            let (transcript_fallback, checkpoints, complete) =
                fold_transcript_log(&log[..committed_len]);
            let record = manifest.into_record(transcript_fallback, checkpoints);
            if complete == committed_bytes && log.len() as u64 == committed_bytes {
                self.remember(&record, committed_bytes);
            }
            return Ok(record);
        }
        let record: SessionRecord = serde_json::from_slice(&bytes)?;
        if let Ok(log_bytes) = self.migrate_record(&record) {
            self.remember(&record, log_bytes);
        }
        Ok(record)
    }

    /// Rewrites a record whose transcript was stored inline as a manifest plus transcript log.
    fn migrate_record(&self, record: &SessionRecord) -> Result<u64, StoreError> {
        let manifest_path = self.record_path(&record.session_id)?;
        let log_path = self.log_path(&record.session_id)?;
        fs::create_dir_all(&self.repo_dir).map_err(|source| StoreError::Io {
            path: self.repo_dir.clone(),
            source,
        })?;
        let log_bytes = self.rewrite_log(&log_path, record)?;
        let manifest = SessionManifest::from_record(record, log_bytes);
        self.write_manifest(&manifest_path, &manifest)?;
        Ok(log_bytes)
    }

    /// Lists persisted sessions for this repository sorted newest-first by `updated_unix_ms`.
    ///
    /// Each session is described by its manifest alone, so listing cost follows the number of
    /// sessions rather than the size of their transcripts. A `{session_id}.json` without a
    /// `version` field whose transcript is still stored inline is read once, migrated, and listed;
    /// versioned manifests with an unknown version or malformed schema are skipped without touching
    /// their transcript logs. A transcript log with no manifest is ignored.
    pub fn list_sessions(&self) -> Result<Vec<SessionSummary>, StoreError> {
        let entries = match fs::read_dir(&self.repo_dir) {
            Ok(entries) => entries,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(source) => {
                return Err(StoreError::Io {
                    path: self.repo_dir.clone(),
                    source,
                });
            }
        };
        let mut manifests: Vec<PathBuf> = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if !name.starts_with('.') && name.ends_with(".json") {
                manifests.push(path);
            }
        }
        let mut sessions = Vec::with_capacity(manifests.len());
        for path in manifests {
            let Ok(bytes) = fs::read(&path) else {
                continue;
            };
            let Ok(probe) = serde_json::from_slice::<LayoutProbe>(&bytes) else {
                continue;
            };
            if let Some(version) = probe.version {
                if version == MANIFEST_VERSION
                    && let Ok(manifest) = serde_json::from_slice::<SessionManifest>(&bytes)
                {
                    sessions.push(manifest.summary());
                }
                continue;
            }
            let Ok(record) = serde_json::from_slice::<SessionRecord>(&bytes) else {
                continue;
            };
            let _ = self.migrate_record(&record);
            sessions.push(record.summary());
        }
        sessions.sort_by(|a, b| {
            b.updated_unix_ms
                .cmp(&a.updated_unix_ms)
                .then_with(|| b.session_id.cmp(&a.session_id))
        });
        Ok(sessions)
    }
}

struct TempIndexGuard(PathBuf);

impl Drop for TempIndexGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        let mut lock = self.0.as_os_str().to_os_string();
        lock.push(".lock");
        let _ = fs::remove_file(PathBuf::from(lock));
    }
}

/// Captures a Git tree OID representing the current working tree using a private temporary
/// `GIT_INDEX_FILE` so the repository's `.git/index` is never modified.
pub fn capture_git_tree_oid(repo_root: &Path) -> Option<String> {
    let check = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-parse", "--is-inside-work-tree"])
        .output()
        .ok()?;
    if !check.status.success() || String::from_utf8_lossy(&check.stdout).trim() != "true" {
        return None;
    }

    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_index = std::env::temp_dir().join(format!(
        "flare-code-git-index-{}-{}-{seq}",
        std::process::id(),
        now_unix_ms()
    ));
    let _guard = TempIndexGuard(tmp_index.clone());

    let add_out = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .env("GIT_INDEX_FILE", &tmp_index)
        .args(["add", "-A"])
        .output()
        .ok()?;
    if !add_out.status.success() {
        return None;
    }

    let tree_out = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .env("GIT_INDEX_FILE", &tmp_index)
        .arg("write-tree")
        .output()
        .ok()?;
    if !tree_out.status.success() {
        return None;
    }

    let oid = String::from_utf8_lossy(&tree_out.stdout).trim().to_owned();
    if is_valid_git_oid(&oid) {
        Some(oid)
    } else {
        None
    }
}

fn is_valid_git_oid(oid: &str) -> bool {
    (oid.len() == 40 || oid.len() == 64) && oid.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_protected_workspace_path(rel: &str) -> bool {
    let path = Path::new(rel);
    for (idx, component) in path.components().enumerate() {
        match component {
            Component::Normal(seg) => {
                if seg.eq_ignore_ascii_case(".git") {
                    return true;
                }
                if idx == 0 && seg == "target" {
                    return true;
                }
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return true,
            Component::CurDir => {}
        }
    }
    false
}

fn prune_empty_parent_dirs(repo_root: &Path, start_dir: Option<&Path>) {
    let mut cur = start_dir;
    while let Some(dir) = cur {
        if dir == repo_root {
            break;
        }
        let Ok(rel) = dir.strip_prefix(repo_root) else {
            break;
        };
        if is_protected_workspace_path(&rel.to_string_lossy()) {
            break;
        }
        match fs::remove_dir(dir) {
            Ok(()) => cur = dir.parent(),
            Err(_) => break,
        }
    }
}

fn collect_visible_workspace_files(repo_root: &Path) -> Vec<String> {
    let mut files = BTreeSet::new();
    let mut builder = WalkBuilder::new(repo_root);
    builder
        .hidden(false)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .ignore(true)
        .parents(true)
        .require_git(false)
        .filter_entry(|entry| {
            let name = entry.file_name().to_string_lossy();
            if name == ".git" {
                return false;
            }
            if name == "target" && entry.file_type().is_some_and(|ft| ft.is_dir()) {
                return false;
            }
            true
        });

    for entry in builder.build().flatten() {
        if !entry
            .file_type()
            .is_some_and(|ft| ft.is_file() || ft.is_symlink())
        {
            continue;
        }
        let Ok(rel) = entry.path().strip_prefix(repo_root) else {
            continue;
        };
        let mut parts = Vec::new();
        let mut valid = true;
        for component in rel.components() {
            match component {
                Component::CurDir => {}
                Component::Normal(seg) => {
                    if let Some(s) = seg.to_str() {
                        parts.push(s);
                    } else {
                        valid = false;
                        break;
                    }
                }
                _ => {
                    valid = false;
                    break;
                }
            }
        }
        if valid && !parts.is_empty() {
            files.insert(parts.join("/"));
        }
    }
    files.into_iter().collect()
}

/// Atomically restores workspace files under `repo_root` to match `target_oid` using a private
/// temporary `GIT_INDEX_FILE`.
///
/// Files present in `target_oid` are checked out forcibly, non-ignored workspace files created
/// after `target_oid` are removed (pruning empty parent directories), `.git/` and ignored build
/// directories such as `target/` remain untouched, and the repository's real `.git/index` is
/// never modified.
pub fn restore_git_tree_oid(repo_root: &Path, target_oid: &str) -> Result<(), SessionStoreError> {
    if !is_valid_git_oid(target_oid) {
        return Err(StoreError::Git(format!("invalid git tree OID {target_oid:?}")));
    }

    let check = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-parse", "--is-inside-work-tree"])
        .output()
        .map_err(|err| StoreError::Git(format!("failed to execute git: {err}")))?;
    if !check.status.success() || String::from_utf8_lossy(&check.stdout).trim() != "true" {
        return Err(StoreError::Git(format!(
            "{} is not inside a git working tree",
            repo_root.display()
        )));
    }

    let kind_out = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["cat-file", "-t", target_oid])
        .output()
        .map_err(|err| StoreError::Git(format!("git cat-file failed: {err}")))?;
    if !kind_out.status.success() || String::from_utf8_lossy(&kind_out.stdout).trim() != "tree" {
        return Err(StoreError::Git(format!(
            "git object {target_oid} is not a valid tree"
        )));
    }

    let ls_out = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["ls-tree", "-r", "-z", "--name-only", target_oid])
        .output()
        .map_err(|err| StoreError::Git(format!("git ls-tree failed: {err}")))?;
    if !ls_out.status.success() {
        return Err(StoreError::Git(format!(
            "git ls-tree failed: {}",
            String::from_utf8_lossy(&ls_out.stderr).trim()
        )));
    }

    let mut target_files = BTreeSet::new();
    for entry in ls_out.stdout.split(|&b| b == 0) {
        if entry.is_empty() {
            continue;
        }
        let rel = String::from_utf8_lossy(entry).replace('\\', "/");
        if !rel.is_empty() {
            target_files.insert(rel);
        }
    }

    // Remove non-ignored workspace files that do not exist in target_oid before checkout so
    // directory/file type replacements cannot collide, while never touching .git/ or target/.
    let current_files = collect_visible_workspace_files(repo_root);
    for rel in current_files {
        if target_files.contains(&rel) || is_protected_workspace_path(&rel) {
            continue;
        }
        let abs = repo_root.join(&rel);
        match fs::remove_file(&abs) {
            Ok(()) => prune_empty_parent_dirs(repo_root, abs.parent()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(source) => {
                return Err(StoreError::Io { path: abs, source });
            }
        }
    }

    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_index = std::env::temp_dir().join(format!(
        "flare-code-git-restore-{}-{}-{seq}",
        std::process::id(),
        now_unix_ms()
    ));
    let _guard = TempIndexGuard(tmp_index.clone());

    let read_out = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .env("GIT_INDEX_FILE", &tmp_index)
        .args(["read-tree", target_oid])
        .output()
        .map_err(|err| StoreError::Git(format!("git read-tree failed: {err}")))?;
    if !read_out.status.success() {
        return Err(StoreError::Git(format!(
            "git read-tree {target_oid} failed: {}",
            String::from_utf8_lossy(&read_out.stderr).trim()
        )));
    }

    if !target_files.is_empty() {
        let checkout_out = Command::new("git")
            .arg("-C")
            .arg(repo_root)
            .env("GIT_INDEX_FILE", &tmp_index)
            .args(["checkout-index", "-a", "-f"])
            .output()
            .map_err(|err| StoreError::Git(format!("git checkout-index failed: {err}")))?;
        if !checkout_out.status.success() {
            return Err(StoreError::Git(format!(
                "git checkout-index failed: {}",
                String::from_utf8_lossy(&checkout_out.stderr).trim()
            )));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn atomic_save_load_and_list_sessions_sorted_newest_first() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = SessionStore::with_base_dir(base.path().to_path_buf(), repo.path());

        let first = SessionRecord {
            session_id: "sess-1".into(),
            continuation_id: "cont-1".into(),
            git_tree_oid: Some("a".repeat(40)),
            model_id: "model-a".into(),
            prefix_fingerprint: None,
            created_unix_ms: 1000,
            updated_unix_ms: 1000,
            title: "First task".into(),
            transcript_fallback: vec![StoredMessage {
                role: "user".into(),
                text: "hello".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                tool_name: None,
                is_error: false,
                image_urls: Vec::new(),
            }],
            checkpoints: vec![TurnCheckpoint {
                turn_index: 0,
                continuation_id: "cont-1".into(),
                git_tree_oid: Some("a".repeat(40)),
                summary: "session start".into(),
                created_unix_ms: 1000,
                transcript_len: 0,
            }],
        };
        let second = SessionRecord {
            session_id: "sess-2".into(),
            continuation_id: "cont-2".into(),
            git_tree_oid: None,
            model_id: "model-a".into(),
            prefix_fingerprint: None,
            created_unix_ms: 2000,
            updated_unix_ms: 2500,
            title: "Second task".into(),
            transcript_fallback: Vec::new(),
            checkpoints: Vec::new(),
        };

        store.save_session(&first).unwrap();
        store.save_session(&second).unwrap();

        let loaded = store.load_session("sess-1").unwrap();
        assert_eq!(loaded, first);

        let listed = store.list_sessions().unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].session_id, "sess-2");
        assert_eq!(listed[1].session_id, "sess-1");

        assert!(matches!(
            store.load_session("../escape"),
            Err(StoreError::InvalidSessionId(_))
        ));
    }

    fn message(role: &str, text: &str) -> StoredMessage {
        StoredMessage {
            role: role.into(),
            text: text.into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
            is_error: false,
            image_urls: Vec::new(),
        }
    }

    fn record_with(session_id: &str, title: &str, updated_unix_ms: u64) -> SessionRecord {
        SessionRecord {
            session_id: session_id.into(),
            continuation_id: format!("cont-{session_id}"),
            git_tree_oid: None,
            model_id: "model-a".into(),
            prefix_fingerprint: None,
            created_unix_ms: updated_unix_ms,
            updated_unix_ms,
            title: title.into(),
            transcript_fallback: vec![message("user", "hi"), message("assistant", "hello")],
            checkpoints: Vec::new(),
        }
    }

    fn store_in(base: &TempDir, repo: &TempDir) -> SessionStore {
        SessionStore::with_base_dir(base.path().to_path_buf(), repo.path())
    }

    #[test]
    fn saving_an_extended_session_appends_to_the_transcript_log() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let mut record = record_with("sess-1", "Refactor parser", 1000);
        let manifest_path = store.save_session(&record).unwrap();
        let log_path = store.log_path("sess-1").unwrap();
        let log_before = fs::read(&log_path).unwrap();
        assert_eq!(
            log_before.iter().filter(|&&b| b == b'\n').count(),
            2,
            "the log holds one line per stored message"
        );

        record
            .transcript_fallback
            .push(message("user", "next question"));
        record.checkpoints.push(TurnCheckpoint {
            turn_index: 1,
            continuation_id: "cont-sess-1".into(),
            git_tree_oid: None,
            summary: "turn 1".into(),
            created_unix_ms: 2000,
            transcript_len: 3,
        });
        record.updated_unix_ms = 2000;
        store.save_session(&record).unwrap();

        let log_after = fs::read(&log_path).unwrap();
        assert!(
            log_after.starts_with(&log_before),
            "extending a session keeps the entries the log already holds"
        );
        assert_eq!(
            log_after.iter().filter(|&&b| b == b'\n').count(),
            4,
            "the log gains one line per new message and per new checkpoint"
        );

        let manifest = fs::read_to_string(&manifest_path).unwrap();
        assert!(
            !manifest.contains("next question") && !manifest.contains("hello"),
            "the manifest carries no transcript text: {manifest}"
        );
        assert!(
            manifest.len() < 1024,
            "the manifest stays small as the transcript grows: {} bytes",
            manifest.len()
        );

        let loaded = store.load_session("sess-1").unwrap();
        assert_eq!(loaded, record);
        let listed = store.list_sessions().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].message_count, 3);
        assert_eq!(listed[0].user_turns, 2);
    }

    #[test]
    fn a_rewind_rewrites_the_transcript_log() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let mut record = record_with("sess-1", "Refactor parser", 1000);
        record.transcript_fallback = vec![
            message("user", "first"),
            message("assistant", "second"),
            message("user", "third"),
        ];
        store.save_session(&record).unwrap();
        let log_path = store.log_path("sess-1").unwrap();
        let log_before = fs::read(&log_path).unwrap();

        // A rewind shortens the transcript, so the entries of the dropped turns are no longer part
        // of the session and the log cannot be extended.
        let mut rewound = record.clone();
        rewound.transcript_fallback.truncate(1);
        rewound.updated_unix_ms = 3000;
        store.save_session(&rewound).unwrap();

        let log_after = fs::read(&log_path).unwrap();
        assert_ne!(log_after, log_before);
        assert_eq!(
            log_after.iter().filter(|&&b| b == b'\n').count(),
            1,
            "the rewritten log holds only the entries the session still has"
        );
        assert!(
            !String::from_utf8_lossy(&log_after).contains("third"),
            "a dropped turn leaves no entry in the log"
        );
        assert_eq!(store.load_session("sess-1").unwrap(), rewound);
        assert_eq!(store.list_sessions().unwrap()[0].message_count, 1);
    }

    #[test]
    fn a_log_changed_by_another_writer_is_replaced_rather_than_extended() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let mut record = record_with("sess-1", "Refactor parser", 1000);
        store.save_session(&record).unwrap();
        let log_path = store.log_path("sess-1").unwrap();

        // Another writer appended a complete entry behind this store's back, so the log on disk is
        // no longer the revision this store last wrote.
        let mut log = fs::read(&log_path).unwrap();
        log.extend_from_slice(
            br#"{"kind":"checkpoint","entry":{"turn_index":9,"continuation_id":"other","git_tree_oid":null,"summary":"foreign","created_unix_ms":1,"transcript_len":0}}"#,
        );
        log.push(b'\n');
        fs::write(&log_path, &log).unwrap();

        record
            .transcript_fallback
            .push(message("user", "next question"));
        store.save_session(&record).unwrap();

        let rewritten = fs::read(&log_path).unwrap();
        assert!(
            !String::from_utf8_lossy(&rewritten).contains("foreign"),
            "a log at another length is replaced, not extended"
        );
        assert_eq!(
            rewritten.iter().filter(|&&b| b == b'\n').count(),
            3,
            "the replacement log holds one line per stored message"
        );
        assert_eq!(store.load_session("sess-1").unwrap(), record);
    }

    #[test]
    fn load_drops_a_torn_final_log_entry() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let record = record_with("sess-1", "Refactor parser", 1000);
        store.save_session(&record).unwrap();
        let log_path = store.log_path("sess-1").unwrap();

        // An append interrupted mid-line leaves an unterminated entry after the complete ones.
        let mut log = fs::read(&log_path).unwrap();
        log.extend_from_slice(br#"{"kind":"message","entry":{"role":"assistant","text":"half"#);
        fs::write(&log_path, &log).unwrap();

        assert_eq!(
            store.load_session("sess-1").unwrap(),
            record,
            "the incomplete entry is dropped and the complete entries are kept"
        );

        // The next save rewrites the log without the entry the interrupted append left behind.
        let mut extended = record.clone();
        extended
            .transcript_fallback
            .push(message("user", "after recovery"));
        store.save_session(&extended).unwrap();
        let repaired = fs::read(&log_path).unwrap();
        assert_eq!(
            repaired.iter().filter(|&&b| b == b'\n').count(),
            3,
            "the repaired log holds one line per stored message"
        );
        assert!(
            !String::from_utf8_lossy(&repaired).contains("half"),
            "the incomplete entry is gone from the rewritten log"
        );
        assert_eq!(store.load_session("sess-1").unwrap(), extended);
    }

    #[test]
    fn legacy_inline_records_migrate_to_a_manifest_and_transcript_log() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        fs::create_dir_all(store.repo_dir()).unwrap();
        let mut record = record_with("legacy", "Legacy session", 2000);
        record.checkpoints.push(TurnCheckpoint {
            turn_index: 0,
            continuation_id: "cont-legacy".into(),
            git_tree_oid: None,
            summary: "session start".into(),
            created_unix_ms: 2000,
            transcript_len: 0,
        });
        let manifest_path = store.record_path("legacy").unwrap();
        let log_path = store.log_path("legacy").unwrap();
        // A session written with its transcript inline in `{session_id}.json`, and no log.
        fs::write(&manifest_path, serde_json::to_vec_pretty(&record).unwrap()).unwrap();
        assert!(!log_path.exists());

        assert_eq!(
            store.load_session("legacy").unwrap(),
            record,
            "migration preserves the record"
        );

        let manifest: SessionManifest =
            serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
        assert_eq!(manifest.version, MANIFEST_VERSION);
        assert_eq!(manifest.message_count, 2);
        assert_eq!(
            manifest.log_bytes,
            fs::read(&log_path).unwrap().len() as u64
        );
        assert!(
            !fs::read_to_string(&manifest_path)
                .unwrap()
                .contains("hello"),
            "the manifest left by migration carries no transcript text"
        );
        assert_eq!(
            store.load_session("legacy").unwrap(),
            record,
            "the migrated session reloads unchanged"
        );
    }

    #[test]
    fn listing_migrates_records_written_before_the_transcript_log() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        fs::create_dir_all(store.repo_dir()).unwrap();
        let record = record_with("legacy", "Legacy session", 2000);
        let manifest_path = store.record_path("legacy").unwrap();
        fs::write(&manifest_path, serde_json::to_vec_pretty(&record).unwrap()).unwrap();
        let log_path = store.log_path("legacy").unwrap();
        assert!(!log_path.exists());

        let listed = store.list_sessions().unwrap();
        assert_eq!(listed, vec![record.summary()]);
        assert!(
            log_path.exists(),
            "the first listing writes the transcript log the record lacked"
        );
        assert_eq!(
            store.list_sessions().unwrap(),
            listed,
            "the migrated manifest lists the same session"
        );
        assert_eq!(store.load_session("legacy").unwrap(), record);
    }

    #[test]
    fn listing_reads_the_manifest_rather_than_the_transcript_log() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let record = record_with("sess-1", "Refactor parser", 1000);
        store.save_session(&record).unwrap();
        let expected = record.summary();
        assert_eq!(expected.message_count, 2);
        assert_eq!(expected.user_turns, 1);

        // Replace the transcript log with bytes that hold no entry, so only a listing that reads
        // the manifest alone can still describe the session.
        fs::write(store.log_path("sess-1").unwrap(), vec![b'x'; 32]).unwrap();

        let listed = store.list_sessions().unwrap();
        assert_eq!(
            listed,
            vec![expected],
            "listing reads the manifest, not the transcript log"
        );
    }

    #[test]
    fn listing_ignores_a_transcript_log_without_a_manifest() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        store
            .save_session(&record_with("sess-1", "Kept", 1000))
            .unwrap();
        fs::write(
            store.repo_dir().join("ghost.transcript.jsonl"),
            b"{\"kind\":\"message\",\"entry\":{}}\n",
        )
        .unwrap();

        let listed = store.list_sessions().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].session_id, "sess-1");
    }

    #[test]
    fn a_manifest_of_another_layout_version_is_rejected_and_not_listed() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let record = record_with("sess-1", "Refactor parser", 1000);
        let manifest_path = store.save_session(&record).unwrap();
        let mut manifest: SessionManifest =
            serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
        manifest.version = 99;
        fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();

        assert!(matches!(
            store.load_session("sess-1"),
            Err(StoreError::UnsupportedLayout { version: 99, .. })
        ));
        assert!(
            store.list_sessions().unwrap().is_empty(),
            "a manifest of another layout version is not listed as a session"
        );
    }

    #[test]
    fn future_or_malformed_versioned_manifest_never_wipes_transcript_log() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let record = record_with("sess-v2", "Keep log", 1000);
        let manifest_path = store.save_session(&record).unwrap();
        let log_path = store.repo_dir().join("sess-v2.transcript.jsonl");
        let original_log = fs::read(&log_path).unwrap();
        assert!(!original_log.is_empty());

        // A future versioned manifest missing v1-only fields (`message_count`, `user_turns`,
        // `log_bytes`) must never fall back to legacy `SessionRecord` migration.
        let v2_manifest = serde_json::json!({
            "version": 2,
            "session_id": "sess-v2",
            "continuation_id": "c-2",
            "git_tree_oid": null,
            "model_id": "m",
            "created_unix_ms": 1,
            "updated_unix_ms": 2,
            "title": "Future"
        });
        fs::write(&manifest_path, serde_json::to_vec(&v2_manifest).unwrap()).unwrap();
        assert!(matches!(
            store.load_session("sess-v2"),
            Err(StoreError::UnsupportedLayout { version: 2, .. })
        ));
        assert!(store.list_sessions().unwrap().is_empty());
        assert_eq!(fs::read(&log_path).unwrap(), original_log);

        // A malformed v1 manifest missing `log_bytes` must error without overwriting the log.
        let malformed_v1 = serde_json::json!({
            "version": 1,
            "session_id": "sess-v2",
            "continuation_id": "c-1",
            "git_tree_oid": null,
            "model_id": "m",
            "created_unix_ms": 1,
            "updated_unix_ms": 2,
            "title": "Malformed"
        });
        fs::write(&manifest_path, serde_json::to_vec(&malformed_v1).unwrap()).unwrap();
        assert!(matches!(
            store.load_session("sess-v2"),
            Err(StoreError::Json(_))
        ));
        assert!(store.list_sessions().unwrap().is_empty());
        assert_eq!(fs::read(&log_path).unwrap(), original_log);
    }

    #[test]
    fn load_session_respects_manifest_log_bytes_commit_watermark() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let mut record = record_with("sess-wm", "Watermark", 1000);
        store.save_session(&record).unwrap();
        let log_path = store.repo_dir().join("sess-wm.transcript.jsonl");
        let committed_len = fs::metadata(&log_path).unwrap().len();

        // Simulate a crash after appending a complete JSONL line before updating the manifest.
        let extra = StoredMessage {
            role: "user".into(),
            text: "uncommitted turn".into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
            is_error: false,
            image_urls: Vec::new(),
        };
        let extra_bytes = encode_log_lines(&[extra], &[]).unwrap();
        let mut file = File::options().append(true).open(&log_path).unwrap();
        file.write_all(&extra_bytes).unwrap();

        let reloaded = store_in(&base, &repo).load_session("sess-wm").unwrap();
        assert_eq!(reloaded.transcript_fallback, record.transcript_fallback);
        assert_eq!(reloaded.checkpoints, record.checkpoints);

        // Next save on the same store must rewrite the log to remove the uncommitted trailing line.
        record.title = "Updated".into();
        let fresh_store = store_in(&base, &repo);
        let _ = fresh_store.load_session("sess-wm").unwrap();
        fresh_store.save_session(&record).unwrap();
        assert_eq!(fs::metadata(&log_path).unwrap().len(), committed_len);
    }

    #[test]
    fn list_sessions_migration_does_not_retain_revision_state() {
        let base = TempDir::new().unwrap();
        let repo = TempDir::new().unwrap();
        let store = store_in(&base, &repo);
        let record = record_with("sess-legacy", "Legacy", 1000);
        fs::create_dir_all(store.repo_dir()).unwrap();
        fs::write(
            store.repo_dir().join("sess-legacy.json"),
            serde_json::to_vec(&record).unwrap(),
        )
        .unwrap();

        let listed = store.list_sessions().unwrap();
        assert_eq!(listed.len(), 1);
        assert!(
            store.written.lock().unwrap().is_empty(),
            "list_sessions must not cache revision entries for listed sessions"
        );
    }

    #[test]
    fn capture_git_tree_oid_preserves_real_git_index_bytes() {
        let repo = TempDir::new().unwrap();
        let run_git = |args: &[&str]| {
            let status = Command::new("git")
                .arg("-C")
                .arg(repo.path())
                .args(args)
                .status()
                .expect("run git");
            assert!(status.success(), "git {args:?} failed");
        };

        run_git(&["init", "-q"]);
        run_git(&["config", "user.name", "Test"]);
        run_git(&["config", "user.email", "test@example.com"]);
        fs::write(repo.path().join("tracked.txt"), "v1\n").unwrap();
        run_git(&["add", "tracked.txt"]);
        run_git(&["commit", "-q", "-m", "initial"]);

        // Stage one partial edit in the real index, and also leave an untracked file on disk.
        fs::write(repo.path().join("tracked.txt"), "v2-staged\n").unwrap();
        run_git(&["add", "tracked.txt"]);
        fs::write(repo.path().join("untracked.txt"), "dirty-worktree\n").unwrap();

        let index_path = repo.path().join(".git/index");
        let index_before = fs::read(&index_path).unwrap();

        let oid1 = capture_git_tree_oid(repo.path()).expect("capture working tree OID");
        let index_after = fs::read(&index_path).unwrap();
        assert_eq!(index_before, index_after, ".git/index must remain untouched");

        // Modifying the untracked file changes the captured working-tree OID.
        fs::write(repo.path().join("untracked.txt"), "dirty-worktree-2\n").unwrap();
        let oid2 = capture_git_tree_oid(repo.path()).expect("capture updated tree OID");
        assert_ne!(oid1, oid2);
        assert_eq!(index_before, fs::read(&index_path).unwrap());
    }

    #[test]
    fn restore_git_tree_oid_rolls_back_edits_deletes_new_files_and_preserves_index_and_target() {
        let repo = TempDir::new().unwrap();
        let run_git = |args: &[&str]| {
            let status = Command::new("git")
                .arg("-C")
                .arg(repo.path())
                .args(args)
                .status()
                .expect("run git");
            assert!(status.success(), "git {args:?} failed");
        };

        run_git(&["init", "-q"]);
        run_git(&["config", "user.name", "Test"]);
        run_git(&["config", "user.email", "test@example.com"]);
        fs::write(repo.path().join(".gitignore"), "target/\n").unwrap();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::write(repo.path().join("src/lib.rs"), "pub fn v() -> i32 { 1 }\n").unwrap();
        run_git(&["add", ".gitignore", "src/lib.rs"]);
        run_git(&["commit", "-q", "-m", "initial"]);

        // Leave a staged change in real .git/index and an ignored build artifact in target/.
        fs::write(repo.path().join("src/lib.rs"), "pub fn v() -> i32 { 2 }\n").unwrap();
        run_git(&["add", "src/lib.rs"]);
        fs::create_dir_all(repo.path().join("target/release")).unwrap();
        fs::write(repo.path().join("target/release/keep.bin"), b"artifact-v1").unwrap();

        let index_path = repo.path().join(".git/index");
        let index_before = fs::read(&index_path).unwrap();

        // Snapshot working tree at v2.
        let oid_v2 = capture_git_tree_oid(repo.path()).expect("capture v2 tree");

        // Now edit existing file, delete nothing, create new files in nested dirs, and add target artifact.
        fs::write(repo.path().join("src/lib.rs"), "pub fn v() -> i32 { 999 }\n").unwrap();
        fs::create_dir_all(repo.path().join("src/created")).unwrap();
        fs::write(repo.path().join("src/created/temp.rs"), "pub fn extra() {}\n").unwrap();
        fs::write(repo.path().join("target/release/newer.bin"), b"artifact-v2").unwrap();

        restore_git_tree_oid(repo.path(), &oid_v2).expect("restore v2 tree");

        assert_eq!(
            fs::read_to_string(repo.path().join("src/lib.rs")).unwrap(),
            "pub fn v() -> i32 { 2 }\n"
        );
        assert!(!repo.path().join("src/created/temp.rs").exists());
        assert!(!repo.path().join("src/created").exists());
        assert_eq!(
            fs::read(repo.path().join("target/release/keep.bin")).unwrap(),
            b"artifact-v1"
        );
        assert_eq!(
            fs::read(repo.path().join("target/release/newer.bin")).unwrap(),
            b"artifact-v2"
        );
        assert_eq!(
            index_before,
            fs::read(&index_path).unwrap(),
            "real .git/index must remain byte-for-byte untouched across restore"
        );
        assert_eq!(capture_git_tree_oid(repo.path()).as_deref(), Some(oid_v2.as_str()));
    }
}
