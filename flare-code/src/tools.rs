/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Worker workspace tools (`read`, `grep`, `search_code`, `view_image`, `edit`, `write`, `shell`),
//! PTY-to-`Append` background output streaming, and disk-backed verbatim code pin hydration.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    ffi::OsString,
    fs::{self, File},
    future::Future,
    io::{Read, Write},
    path::{Component, Path, PathBuf},
    pin::Pin,
    sync::{
        Arc, LazyLock, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc as std_mpsc,
    },
    time::{Duration, Instant, SystemTime},
};

use ignore::{WalkBuilder, WalkState};
use portable_pty::{CommandBuilder, PtySize, native_pty_system};
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, watch};

use crate::{
    proto::AppendChunk,
    safety::{
        SafetyAction, contains_git_component, has_git_component, is_git_segment, is_within_repo,
        resolve_target_path,
    },
    workspace::{MergeConflict, is_always_ignored_dir_name},
};

/// Default maximum lines returned by one `read` call.
pub const DEFAULT_READ_MAX_LINES: usize = 2_000;
/// Maximum formatted text bytes returned by one `read` call (`64 KiB`).
pub const DEFAULT_READ_MAX_BYTES: usize = 64 * 1024;
/// Default maximum raw image file size (`16 MiB`, safely under the `32 MiB` gRPC frame ceiling
/// after base64 expansion).
pub const DEFAULT_MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;
/// Hard client cap on raw image bytes before base64 encoding (`22 MiB` raw ≈ `29.3 MiB` base64).
pub const MAX_CLIENT_IMAGE_BYTES: usize = 22 * 1024 * 1024;
/// Default `shell` timeout in seconds.
pub const DEFAULT_SHELL_TIMEOUT_SECS: u64 = 120;
/// Maximum permitted `shell` timeout in seconds.
pub const MAX_SHELL_TIMEOUT_SECS: u64 = 600;
/// Live head streaming budget before spilling full `shell` output to a session log (`24 KiB`).
pub const SHELL_LIVE_HEAD_BUDGET: usize = 24 * 1024;
/// Tail bytes included in the tool result after a `shell` spill (`8 KiB`).
pub const SHELL_SPILL_TAIL_BYTES: usize = 8 * 1024;
/// Flush threshold for incremental `Append` chunks during `shell` execution (`4 KiB`).
pub const SHELL_FLUSH_CHUNK_BYTES: usize = 4 * 1024;
/// Flush interval for incremental `Append` chunks during `shell` execution.
pub const SHELL_FLUSH_INTERVAL: Duration = Duration::from_millis(250);

/// Default maximum match lines returned by one `grep` call.
pub const DEFAULT_GREP_MAX_MATCHES: usize = 50;
/// Largest `max_matches` a `grep` call may request.
pub const MAX_GREP_MAX_MATCHES: usize = 500;
/// Maximum formatted bytes one `grep` call returns (`32 KiB`).
pub const GREP_MAX_OUTPUT_BYTES: usize = 32 * 1024;
/// Maximum characters of a matched line `grep` returns before clipping it.
pub const GREP_MAX_LINE_CHARS: usize = 500;

/// Context lines added above and below each conflict-marker span during auto-pinning.
pub const CONFLICT_PIN_CONTEXT_LINES: usize = 5;

/// Default maximum ranked hunks returned by one `search_code` call.
pub const DEFAULT_SEARCH_MAX_HUNKS: usize = 3;
/// Hard ceiling on ranked hunks returned by one `search_code` call.
pub const MAX_SEARCH_MAX_HUNKS: usize = 10;
/// Default context lines included above and below each match in `search_code`.
pub const DEFAULT_SEARCH_CONTEXT_LINES: usize = 25;
/// Hard ceiling on context lines included above and below each match in `search_code`.
pub const MAX_SEARCH_CONTEXT_LINES: usize = 50;
/// Hard wall-clock deadline for one `search_code` call (`2 s`).
pub const SEARCH_CODE_DEADLINE: Duration = Duration::from_millis(2_000);
/// Hard total UTF-8 output byte ceiling for one `search_code` call (`10 KiB`).
pub const SEARCH_CODE_MAX_TOTAL_BYTES: usize = 10 * 1024;
/// Hard per-hunk UTF-8 output byte ceiling for one `search_code` call (`3 KiB`).
pub const SEARCH_CODE_MAX_HUNK_BYTES: usize = 3 * 1024;

const SEARCH_MAX_FILE_BYTES: u64 = 1024 * 1024;
const SEARCH_MAX_QUERY_BYTES: usize = 4 * 1024;
const SEARCH_MAX_LITERAL_TERMS: usize = 64;
const SEARCH_MAX_LINE_DISPLAY_CHARS: usize = 240;
const SEARCH_MAX_HEADER_QUERY_CHARS: usize = 128;
const SEARCH_MAX_WALKER_THREADS: usize = 4;

const BINARY_PROBE_BYTES: usize = 8 * 1024;

static ATOMIC_SEQ: AtomicU64 = AtomicU64::new(0);

/// Authorization hook invoked before executing shell commands or out-of-repo file operations.
pub trait ActionAuthorizer: Send + Sync {
    fn authorize<'a>(
        &'a self,
        action: SafetyAction,
    ) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'a>>;
}

/// Authorizer that permits all actions without prompting (used for `--allow-unsafe` and unit tests).
pub struct AllowAllAuthorizer;

impl ActionAuthorizer for AllowAllAuthorizer {
    fn authorize<'a>(
        &'a self,
        _action: SafetyAction,
    ) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'a>> {
        Box::pin(async { Ok(()) })
    }
}

/// Authorizer that denies all screened actions (used for safety tests).
pub struct DenyAllAuthorizer;

impl ActionAuthorizer for DenyAllAuthorizer {
    fn authorize<'a>(
        &'a self,
        action: SafetyAction,
    ) -> Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'a>> {
        Box::pin(async move { Err(format!("action denied: {action:?}")) })
    }
}

/// Execution disposition for a `shell` tool call, distinguishing a process that actually ran from
/// pre-launch rejections (denied authorization or invalid/missing working directory or arguments).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShellExecutionDisposition {
    /// The shell process launched and produced an exit status or termination outcome.
    Executed,
    /// Authorization denied the shell request before process launch.
    Denied,
    /// The shell request was rejected before process launch (for example invalid arguments, a
    /// missing working directory, or a spawn failure).
    Skipped,
}

/// Structured output returned by executing one worker tool call.
#[derive(Clone, Debug)]
pub struct ToolOutcome {
    pub content: String,
    pub image_urls: Vec<String>,
    pub is_error: bool,
    pub summary: String,
    pub diff: Option<String>,
    pub spill_log_path: Option<String>,
    pub elapsed_ms: u64,
    pub inspected_paths: Vec<String>,
    pub shell_disposition: Option<ShellExecutionDisposition>,
}

/// Reference to a repository line range returned by a worker for disk-backed hydration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodePin {
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub note: String,
}

/// Reference to an in-repo image file returned by a worker for disk-backed hydration back into
/// the main thread's tool result.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImagePin {
    pub path: String,
    pub note: String,
}

/// Disk-verified image pin carrying the validated MIME type, optional pixel dimensions, byte size,
/// and base64 `data:` URL hydrated verbatim from disk.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HydratedImagePin {
    pub path: String,
    pub note: String,
    pub mime_type: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub byte_len: usize,
    pub data_url: String,
}

/// Result of validating and hydrating a worker's `image_pins` against live in-repo image files.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HydratedImagePinsResult {
    pub pins: Vec<HydratedImagePin>,
    pub dropped: usize,
}

/// Computes the effective raw image byte cap from a server-advertised `max_image_bytes` value.
pub fn effective_max_image_bytes(server_max_bytes: u64) -> usize {
    if server_max_bytes == 0 {
        DEFAULT_MAX_IMAGE_BYTES
    } else {
        usize::try_from(server_max_bytes)
            .unwrap_or(MAX_CLIENT_IMAGE_BYTES)
            .min(MAX_CLIENT_IMAGE_BYTES)
    }
}

/// Validates every requested [`ImagePin`] against live in-repo image files (excluding `.git/` and
/// out-of-repo paths), sniffs PNG/JPEG/WebP/GIF headers, enforces `max_image_bytes`, and hydrates
/// base64 `data:` URLs verbatim from disk.
pub fn hydrate_image_pins(
    repo_root: &Path,
    requested: &[ImagePin],
    max_image_bytes: usize,
) -> HydratedImagePinsResult {
    hydrate_image_pins_in_workspace(repo_root, None, requested, max_image_bytes)
}

/// Hydrates requested [`ImagePin`] references against an optional worker overlay `upper_dir` first
/// (so screenshots written to gitignored paths such as `tests/shots/*.png` inside the transaction
/// expand cleanly to the main thread without committing them to git), falling back to `repo_root`.
pub fn hydrate_image_pins_in_workspace(
    repo_root: &Path,
    upper_dir: Option<&Path>,
    requested: &[ImagePin],
    max_image_bytes: usize,
) -> HydratedImagePinsResult {
    let canonical_root = fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
    let canonical_upper =
        upper_dir.map(|dir| fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf()));
    let mut out = HydratedImagePinsResult::default();
    let mut seen_paths = std::collections::HashSet::new();

    for pin in requested {
        let raw_path = pin.path.trim();
        if raw_path.is_empty() {
            out.dropped += 1;
            continue;
        }
        let target = Path::new(raw_path);
        if has_git_component(&canonical_root, target).unwrap_or(true)
            || !is_within_repo(&canonical_root, target).unwrap_or(false)
        {
            out.dropped += 1;
            continue;
        }
        let Ok((_, resolved)) = resolve_target_path(&canonical_root, target) else {
            out.dropped += 1;
            continue;
        };
        let display = format_display_path(&canonical_root, &resolved);
        if !seen_paths.insert(display.clone()) {
            continue;
        }
        let load_path = if let (Some(upper), Ok(rel)) =
            (canonical_upper.as_deref(), resolved.strip_prefix(&canonical_root))
        {
            match resolve_overlay_read_path(&canonical_root, upper, rel) {
                Ok(mapped) if mapped.is_file() => mapped,
                _ => {
                    out.dropped += 1;
                    continue;
                }
            }
        } else {
            resolved
        };
        match load_hydrated_image(&display, &load_path, pin.note.trim(), max_image_bytes) {
            Ok(hydrated) => out.pins.push(hydrated),
            Err(_) => out.dropped += 1,
        }
    }

    out
}

/// Disk-verified code pin carrying exact verbatim numbered `L<n>:` lines from `repo_root`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HydratedPin {
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub note: String,
    pub snippet: String,
}

/// Result of validating and hydrating a worker's `pins` against live UTF-8 in-repo files.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HydratedPinsResult {
    pub pins: Vec<HydratedPin>,
    pub dropped: usize,
}

/// Validates every requested [`CodePin`] against live UTF-8 in-repo files (excluding `.git/` and
/// out-of-repo paths) and hydrates exact numbered `L<n>:` lines from disk verbatim, with no
/// count, line, or byte budget: a pin's requested `end_line` is clamped only to the file's own
/// line count.
pub fn hydrate_pins(repo_root: &Path, requested: &[CodePin]) -> HydratedPinsResult {
    let canonical_root = fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
    let mut out = HydratedPinsResult::default();

    for pin in requested {
        let raw_path = pin.path.trim();
        if raw_path.is_empty() {
            out.dropped += 1;
            continue;
        }
        let target = Path::new(raw_path);
        if has_git_component(&canonical_root, target).unwrap_or(true)
            || !is_within_repo(&canonical_root, target).unwrap_or(false)
        {
            out.dropped += 1;
            continue;
        }
        let Ok((_, resolved)) = resolve_target_path(&canonical_root, target) else {
            out.dropped += 1;
            continue;
        };
        let Ok(bytes) = fs::read(&resolved) else {
            out.dropped += 1;
            continue;
        };
        let probe = bytes.len().min(BINARY_PROBE_BYTES);
        if bytes[..probe].contains(&0) {
            out.dropped += 1;
            continue;
        }
        let Ok(text) = std::str::from_utf8(&bytes) else {
            out.dropped += 1;
            continue;
        };
        let lines: Vec<&str> = text.lines().collect();
        if lines.is_empty() {
            out.dropped += 1;
            continue;
        }

        let start = pin.start_line.max(1);
        if start > lines.len() {
            out.dropped += 1;
            continue;
        }
        let end = pin.end_line.max(start).min(lines.len());

        let mut snippet = String::new();
        let mut actual_end = start.saturating_sub(1);
        for (offset, line) in lines[start - 1..end].iter().enumerate() {
            let line_no = start + offset;
            snippet.push_str(&format!("L{line_no}: {line}\n"));
            actual_end = line_no;
        }

        let display = format_display_path(&canonical_root, &resolved);
        out.pins.push(HydratedPin {
            path: display,
            start_line: start,
            end_line: actual_end,
            note: pin.note.trim().to_owned(),
            snippet,
        });
    }

    out
}

/// Auto-hydrates verbatim disk pins spanning `±CONFLICT_PIN_CONTEXT_LINES` around every conflict
/// marker block reported in `conflicts`.
pub fn hydrate_conflict_pins(repo_root: &Path, conflicts: &[MergeConflict]) -> Vec<HydratedPin> {
    let mut requested = Vec::new();
    for conflict in conflicts {
        if conflict.conflict_spans.is_empty() {
            continue;
        }
        // Merge overlapping/adjacent expanded spans within the same file.
        let mut expanded: Vec<(usize, usize)> = conflict
            .conflict_spans
            .iter()
            .map(|span| {
                (
                    span.start_line.saturating_sub(CONFLICT_PIN_CONTEXT_LINES).max(1),
                    span.end_line.saturating_add(CONFLICT_PIN_CONTEXT_LINES),
                )
            })
            .collect();
        expanded.sort_by_key(|&(s, e)| (s, e));
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for (s, e) in expanded {
            if let Some((_, prev_e)) = merged.last_mut()
                && s <= prev_e.saturating_add(1)
            {
                *prev_e = (*prev_e).max(e);
            } else {
                merged.push((s, e));
            }
        }
        for (s, e) in merged {
            requested.push(CodePin {
                path: conflict.rel_path.clone(),
                start_line: s,
                end_line: e,
                note: format!("merge conflict: {}", conflict.reason),
            });
        }
    }
    hydrate_pins(repo_root, &requested).pins
}

#[derive(Clone, Debug)]
struct CachedFile {
    modified: Option<SystemTime>,
    len: u64,
    bytes: Vec<u8>,
}

/// Formats a byte count using binary units (`B`, `KiB`, `MiB`, `GiB`).
pub fn format_binary_size(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    if bytes < 1024 {
        format!("{bytes} B")
    } else if (bytes as f64) < MIB {
        format!("{:.1} KiB", bytes as f64 / KIB)
    } else if (bytes as f64) < GIB {
        format!("{:.1} MiB", bytes as f64 / MIB)
    } else {
        format!("{:.2} GiB", bytes as f64 / GIB)
    }
}

/// Optional rootless Linux `overlayfs` redirection for an isolated worker workspace.
#[derive(Clone, Debug)]
pub struct OverlayMountSpec {
    pub lower_dir: PathBuf,
    pub upper_dir: PathBuf,
    pub work_dir: PathBuf,
    pub merged_dir: PathBuf,
    /// When true (`scout` forks), bind-mount `lower_dir` read-only inside the private mount
    /// namespace so shell commands cannot mutate source files while keeping `target/` writable
    /// inside an isolated per-worker overlay for test/check builds.
    pub read_only: bool,
}

/// Stateful workspace tool executor maintaining spill log paths and an in-memory file cache.
pub struct ToolExecutor {
    repo_root: PathBuf,
    session_log_dir: PathBuf,
    spill_log_paths: Vec<String>,
    file_cache: HashMap<PathBuf, CachedFile>,
    overlay: Option<OverlayMountSpec>,
    max_image_bytes: usize,
}

#[derive(Deserialize)]
struct ReadArgs {
    path: String,
    #[serde(default)]
    start_line: Option<i64>,
    #[serde(default)]
    end_line: Option<i64>,
}

#[derive(Deserialize)]
struct GrepArgs {
    pattern: String,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    glob: Option<Vec<String>>,
    #[serde(default)]
    max_matches: Option<i64>,
    #[serde(default)]
    offset: Option<i64>,
}

#[derive(Deserialize)]
struct SearchCodeArgs {
    query: String,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    glob: Option<String>,
    #[serde(default)]
    max_hunks: Option<i64>,
    #[serde(default)]
    context_lines: Option<i64>,
    #[serde(default)]
    regex: Option<bool>,
}

#[derive(Clone, Copy, Debug)]
struct SearchLimits {
    deadline: Duration,
    max_total_bytes: usize,
    max_hunk_bytes: usize,
}

impl Default for SearchLimits {
    fn default() -> Self {
        Self {
            deadline: SEARCH_CODE_DEADLINE,
            max_total_bytes: SEARCH_CODE_MAX_TOTAL_BYTES,
            max_hunk_bytes: SEARCH_CODE_MAX_HUNK_BYTES,
        }
    }
}

#[derive(Deserialize)]
struct ViewImageArgs {
    path: String,
}

#[derive(Deserialize)]
struct EditArgs {
    path: String,
    target: String,
    replacement: String,
}

#[derive(Deserialize)]
struct WriteArgs {
    path: String,
    content: String,
}

#[derive(Deserialize)]
struct ShellArgs {
    command: String,
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    timeout_seconds: Option<i64>,
}

/// Monotonic tool-interrupt signal emitted on a steer-pending `Esc` press.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ToolInterruptSignal {
    /// Monotonic generation incremented on each `Esc` tool-interrupt request.
    pub seq: u64,
    /// Latest steer ID pending when the interrupt was requested (`0` when no steer was recorded).
    /// Workers whose steer cursor has already reached `target_steer_id` ignore the interrupt.
    pub target_steer_id: u64,
}

/// Per-worker hook watching [`ToolInterruptSignal`] against the worker's round baseline and
/// consumed steer cursor.
pub struct ToolInterruptHook {
    pub rx: watch::Receiver<ToolInterruptSignal>,
    pub baseline_seq: u64,
    pub worker_steer_cursor: u64,
}

impl ToolInterruptHook {
    fn is_triggered(&self) -> bool {
        let sig = *self.rx.borrow();
        sig.seq > self.baseline_seq
            && (sig.target_steer_id == 0 || self.worker_steer_cursor < sig.target_steer_id)
    }
}

/// Optional live streaming sinks attached to a `shell` invocation.
#[derive(Default)]
pub struct ShellStreamHooks {
    pub append_tx: Option<mpsc::Sender<AppendChunk>>,
    pub display_tx: Option<mpsc::UnboundedSender<String>>,
    pub cancel: Option<watch::Receiver<bool>>,
    /// Signal hook for interrupting a running shell command on a steer-pending `Esc` press
    /// without terminating the enclosing worker or interrupting siblings that already consumed
    /// the steer.
    pub tool_interrupt: Option<ToolInterruptHook>,
    /// Generation counter + baseline for terminating the enclosing worker on a
    /// second `Esc` press without aborting the entire trunk turn.
    pub worker_terminate: Option<(watch::Receiver<u64>, u64)>,
}

impl ToolExecutor {
    pub fn new(repo_root: PathBuf, session_log_dir: PathBuf) -> Self {
        let canonical = fs::canonicalize(&repo_root).unwrap_or(repo_root);
        Self {
            repo_root: canonical,
            session_log_dir,
            spill_log_paths: Vec::new(),
            file_cache: HashMap::new(),
            overlay: None,
            max_image_bytes: DEFAULT_MAX_IMAGE_BYTES,
        }
    }

    /// Creates a tool executor backed by a rootless Linux `overlayfs` mount spec so all
    /// in-repository mutations land strictly in `overlay.upper_dir` and `shell` runs inside the
    /// merged view without touching `repo_root`.
    pub fn new_overlay(
        repo_root: PathBuf,
        overlay: OverlayMountSpec,
        session_log_dir: PathBuf,
    ) -> Self {
        let canonical = fs::canonicalize(&repo_root).unwrap_or(repo_root);
        Self {
            repo_root: canonical,
            session_log_dir,
            spill_log_paths: Vec::new(),
            file_cache: HashMap::new(),
            overlay: Some(overlay),
            max_image_bytes: DEFAULT_MAX_IMAGE_BYTES,
        }
    }

    /// Configures the maximum raw image size accepted by `view_image`.
    pub fn with_max_image_bytes(mut self, max_image_bytes: usize) -> Self {
        self.max_image_bytes = max_image_bytes.clamp(1, MAX_CLIENT_IMAGE_BYTES);
        self
    }

    fn map_read_path(&self, resolved: &Path) -> Result<PathBuf, std::io::Error> {
        let Some(ov) = &self.overlay else {
            return Ok(resolved.to_path_buf());
        };
        let Ok(rel) = resolved.strip_prefix(&self.repo_root) else {
            return Ok(resolved.to_path_buf());
        };
        resolve_overlay_read_path(&self.repo_root, &ov.upper_dir, rel)
    }

    fn map_write_path(&self, resolved: &Path) -> Result<PathBuf, std::io::Error> {
        let Some(ov) = &self.overlay else {
            return Ok(resolved.to_path_buf());
        };
        let Ok(rel) = resolved.strip_prefix(&self.repo_root) else {
            return Ok(resolved.to_path_buf());
        };
        resolve_overlay_write_path(&ov.upper_dir, rel)
    }

    pub fn repo_root(&self) -> &Path {
        &self.repo_root
    }

    pub fn session_log_dir(&self) -> &Path {
        &self.session_log_dir
    }

    pub fn spill_log_paths(&self) -> &[String] {
        &self.spill_log_paths
    }

    pub fn register_spill_log(&mut self, path: String) {
        if !self.spill_log_paths.contains(&path) {
            self.spill_log_paths.push(path);
        }
    }

    /// Clears cached file bytes (called after external disk rollbacks such as `/rewind`).
    pub fn clear_caches(&mut self) {
        self.file_cache.clear();
    }

    /// Dispatches only read-only worker tools (`read`, `grep`, `search_code`, `view_image`, and
    /// `shell`) for `scout` and `audit` workers.
    pub async fn execute_readonly_json(
        &mut self,
        call_id: &str,
        name: &str,
        arguments_json: &str,
        authorizer: &dyn ActionAuthorizer,
        shell_hooks: ShellStreamHooks,
    ) -> ToolOutcome {
        match name {
            "read" | "grep" | "search_code" | "view_image" | "shell" => {
                self.execute_json(call_id, name, arguments_json, authorizer, shell_hooks)
                    .await
            }
            other => err_outcome(
                other,
                format!(
                    "tool {other:?} is not permitted in scout workers (allowed: read, grep, search_code, view_image, shell)"
                ),
            ),
        }
    }

    fn refresh_file_cache(&mut self, abs_path: &Path, bytes: &[u8]) {
        if let Ok(meta) = fs::metadata(abs_path) {
            self.file_cache.insert(
                abs_path.to_path_buf(),
                CachedFile {
                    modified: meta.modified().ok(),
                    len: meta.len(),
                    bytes: bytes.to_vec(),
                },
            );
        } else {
            self.file_cache.remove(abs_path);
        }
    }

    /// Dispatches a JSON worker tool call by name (`read`, `grep`, `search_code`, `view_image`,
    /// `edit`, `write`, `shell`).
    pub async fn execute_json(
        &mut self,
        call_id: &str,
        name: &str,
        arguments_json: &str,
        authorizer: &dyn ActionAuthorizer,
        shell_hooks: ShellStreamHooks,
    ) -> ToolOutcome {
        let started = Instant::now();
        let mut outcome = match name {
            "read" => match serde_json::from_str::<ReadArgs>(arguments_json) {
                Ok(args) => self.read(&args.path, args.start_line, args.end_line, authorizer).await,
                Err(err) => err_outcome("read", format!("invalid read arguments: {err}")),
            },
            "grep" => match serde_json::from_str::<GrepArgs>(arguments_json) {
                Ok(args) => {
                    self.grep_with_cancel(
                        &args.pattern,
                        args.path.as_deref(),
                        args.glob.as_deref(),
                        args.max_matches,
                        args.offset,
                        shell_hooks.cancel.clone(),
                        shell_hooks.worker_terminate.clone(),
                    )
                    .await
                }
                Err(err) => err_outcome("grep", format!("invalid grep arguments: {err}")),
            },
            "search_code" => match serde_json::from_str::<SearchCodeArgs>(arguments_json) {
                Ok(args) => {
                    self.search_code_with_limits_and_cancel(
                        &args,
                        SearchLimits::default(),
                        shell_hooks.cancel.clone(),
                        shell_hooks.worker_terminate.clone(),
                    )
                    .await
                }
                Err(err) => search_code_err_outcome(
                    "search_code",
                    format!("invalid search_code arguments: {err}"),
                    SEARCH_CODE_MAX_TOTAL_BYTES,
                ),
            },
            "view_image" => match serde_json::from_str::<ViewImageArgs>(arguments_json) {
                Ok(args) => self.view_image(&args.path, authorizer).await,
                Err(err) => err_outcome("view_image", format!("invalid view_image arguments: {err}")),
            },
            "edit" => match serde_json::from_str::<EditArgs>(arguments_json) {
                Ok(args) => {
                    self.edit(&args.path, &args.target, &args.replacement, authorizer)
                        .await
                }
                Err(err) => err_outcome("edit", format!("invalid edit arguments: {err}")),
            },
            "write" => match serde_json::from_str::<WriteArgs>(arguments_json) {
                Ok(args) => self.write(&args.path, &args.content, authorizer).await,
                Err(err) => err_outcome("write", format!("invalid write arguments: {err}")),
            },
            "shell" => match serde_json::from_str::<ShellArgs>(arguments_json) {
                Ok(args) => {
                    self.shell(
                        call_id,
                        &args.command,
                        args.cwd.as_deref(),
                        args.timeout_seconds,
                        authorizer,
                        shell_hooks,
                    )
                    .await
                }
                Err(err) => shell_err_outcome(
                    "shell",
                    format!("invalid shell arguments: {err}"),
                    ShellExecutionDisposition::Skipped,
                ),
            },
            other => err_outcome(other, format!("unknown worker tool {other:?}")),
        };
        outcome.elapsed_ms = started.elapsed().as_millis() as u64;
        outcome
    }

    fn is_registered_spill_log(&self, resolved: &Path) -> bool {
        self.spill_log_paths.iter().any(|logged| {
            let logged_path = Path::new(logged);
            logged_path == resolved
                || fs::canonicalize(logged_path)
                    .ok()
                    .is_some_and(|canon| canon == resolved)
        })
    }

    fn read_cached_bytes(&mut self, path: &Path) -> Result<Vec<u8>, std::io::Error> {
        let meta = fs::metadata(path)?;
        let modified = meta.modified().ok();
        let len = meta.len();
        if let Some(cached) = self.file_cache.get(path)
            && cached.len == len
            && cached.modified == modified
        {
            return Ok(cached.bytes.clone());
        }
        let bytes = fs::read(path)?;
        self.file_cache.insert(
            path.to_path_buf(),
            CachedFile {
                modified,
                len,
                bytes: bytes.clone(),
            },
        );
        Ok(bytes)
    }

    /// Reads numbered lines from a UTF-8 text file, enforcing 2,000-line and `64 KiB` caps.
    pub async fn read(
        &mut self,
        path: &str,
        start_line: Option<i64>,
        end_line: Option<i64>,
        authorizer: &dyn ActionAuthorizer,
    ) -> ToolOutcome {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return err_outcome("Read", "path must not be empty");
        }
        let target = Path::new(trimmed);
        let (_, resolved) = match resolve_target_path(&self.repo_root, target) {
            Ok(pair) => pair,
            Err(err) => return err_outcome(&format!("Read {trimmed}"), err.to_string()),
        };
        let within = is_within_repo(&self.repo_root, target).unwrap_or(false);
        if !within && !self.is_registered_spill_log(&resolved) {
            let action = SafetyAction::ExternalFileOp {
                op: "read".into(),
                path: resolved.to_string_lossy().into_owned(),
                repo_root: self.repo_root.to_string_lossy().into_owned(),
            };
            if let Err(reason) = authorizer.authorize(action).await {
                return err_outcome(&format!("Read {trimmed} (denied)"), reason);
            }
        }

        let start = match start_line {
            Some(v) if v < 1 => {
                return err_outcome(
                    &format!("Read {trimmed}"),
                    format!("start_line must be >= 1, got {v}"),
                );
            }
            Some(v) => v as usize,
            None => 1,
        };
        let requested_end = match end_line {
            Some(v) if v < 1 => {
                return err_outcome(
                    &format!("Read {trimmed}"),
                    format!("end_line must be >= 1, got {v}"),
                );
            }
            Some(v) if (v as usize) < start => {
                return err_outcome(
                    &format!("Read {trimmed}"),
                    format!("end_line ({v}) must be >= start_line ({start})"),
                );
            }
            Some(v) => v as usize,
            None => start.saturating_add(DEFAULT_READ_MAX_LINES - 1),
        };

        let read_path = match self.map_read_path(&resolved) {
            Ok(p) => p,
            Err(err) => {
                return err_outcome(
                    &format!("Read {trimmed}"),
                    format!("failed to read {trimmed}: {err}"),
                );
            }
        };
        let bytes = match self.read_cached_bytes(&read_path) {
            Ok(bytes) => bytes,
            Err(err) => {
                return err_outcome(
                    &format!("Read {trimmed}"),
                    format!("failed to read {trimmed}: {err}"),
                );
            }
        };

        let probe_len = bytes.len().min(BINARY_PROBE_BYTES);
        if bytes[..probe_len].contains(&0) {
            let size = format_binary_size(bytes.len() as u64);
            return err_outcome(
                &format!("Read {trimmed} (binary, {size})"),
                format!("binary file '{trimmed}' ({size}) cannot be read as text"),
            );
        }

        if bytes.is_empty() {
            let display = format_display_path(&self.repo_root, &resolved);
            return ToolOutcome {
                content: format!("[{trimmed}: empty file (0 B)]"),
                image_urls: Vec::new(),
                is_error: false,
                summary: format!("{trimmed} (empty)"),
                diff: None,
                spill_log_path: None,
                elapsed_ms: 0,
                inspected_paths: vec![display],
                shell_disposition: None,
            };
        }

        let text = String::from_utf8_lossy(&bytes);
        let lines: Vec<&str> = text.lines().collect();
        let total_lines = lines.len();
        if start > total_lines {
            return err_outcome(
                &format!("Read {trimmed}"),
                format!("start_line {start} exceeds file length ({total_lines} lines)"),
            );
        }

        let capped_end = requested_end
            .min(start.saturating_add(DEFAULT_READ_MAX_LINES - 1))
            .min(total_lines);

        let mut body = String::new();
        let mut actual_end = start - 1;
        for (idx, line) in lines[start - 1..capped_end].iter().enumerate() {
            let line_no = start + idx;
            let formatted = format!("L{line_no}: {line}\n");
            if !body.is_empty() && body.len() + formatted.len() > DEFAULT_READ_MAX_BYTES {
                break;
            }
            if body.is_empty() && formatted.len() > DEFAULT_READ_MAX_BYTES {
                let cut =
                    floor_char_boundary(&formatted, DEFAULT_READ_MAX_BYTES.saturating_sub(32));
                body.push_str(&formatted[..cut]);
                body.push_str("... [line truncated]\n");
                actual_end = line_no;
                break;
            }
            body.push_str(&formatted);
            actual_end = line_no;
        }

        let truncated = start > 1 || actual_end < total_lines;
        let line_count = actual_end.saturating_sub(start) + 1;
        let content = if truncated {
            format!("[{trimmed}: lines {start}-{actual_end} of {total_lines}]\n{body}")
        } else {
            body
        };

        let display = format_display_path(&self.repo_root, &resolved);
        ToolOutcome {
            content,
            image_urls: Vec::new(),
            is_error: false,
            summary: format!("{trimmed}:{start}-{actual_end} ({line_count} lines)"),
            diff: None,
            spill_log_path: None,
            elapsed_ms: 0,
            inspected_paths: vec![display],
            shell_disposition: None,
        }
    }

    /// Searches repository file contents for lines matching `pattern` and returns
    /// `path:line:text` matches in path order, capped at `max_matches` lines and
    /// [`GREP_MAX_OUTPUT_BYTES`] of formatted output.
    ///
    /// The search never leaves the workspace, so it runs no safety screen: an out-of-workspace
    /// `path` is rejected. Files are the ones `read` would see, so the walk honors ignore files,
    /// skips hidden and binary files, and reflects the worker's overlay (deleted files are
    /// skipped, files created in the overlay are searched).
    pub async fn grep(
        &mut self,
        pattern: &str,
        path: Option<&str>,
        globs: Option<&[String]>,
        max_matches: Option<i64>,
        offset: Option<i64>,
    ) -> ToolOutcome {
        self.grep_with_cancel(pattern, path, globs, max_matches, offset, None, None)
            .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn grep_with_cancel(
        &mut self,
        pattern: &str,
        path: Option<&str>,
        globs: Option<&[String]>,
        max_matches: Option<i64>,
        offset: Option<i64>,
        cancel_rx: Option<tokio::sync::watch::Receiver<bool>>,
        worker_terminate: Option<(tokio::sync::watch::Receiver<u64>, u64)>,
    ) -> ToolOutcome {
        let label = format!("Grep {}", clip_chars(pattern, 40));
        let repo_root = self.repo_root.clone();
        let overlay = self.overlay.clone();
        let pattern = pattern.to_owned();
        let path = path.map(str::to_owned);
        let globs = globs.map(<[String]>::to_vec);
        let cancel = GrepCancel {
            cancel_rx,
            worker_terminate,
        };
        let blocking = tokio::task::spawn_blocking(move || {
            run_grep_with_cancel(
                &repo_root,
                overlay.as_ref(),
                &pattern,
                path.as_deref(),
                globs.as_deref(),
                max_matches,
                offset,
                &cancel,
            )
        });
        match blocking.await {
            Ok(Ok((content, summary))) => ToolOutcome {
                content,
                image_urls: Vec::new(),
                is_error: false,
                summary,
                diff: None,
                spill_log_path: None,
                elapsed_ms: 0,
                inspected_paths: Vec::new(),
                shell_disposition: None,
            },
            Ok(Err(err)) => err_outcome(&label, err),
            Err(join) => err_outcome(&label, format!("grep search task failed: {join}")),
        }
    }

    /// Scans repository source files (respecting `.gitignore` and sandbox boundaries), ranks hits
    /// favoring symbol definitions over tests/boilerplate, merges overlapping match spans, and
    /// returns top-K numbered hunks under hard time and byte caps.
    pub async fn search_code(
        &mut self,
        query: &str,
        path: Option<&str>,
        glob: Option<&str>,
        max_hunks: Option<i64>,
        context_lines: Option<i64>,
        use_regex: bool,
    ) -> ToolOutcome {
        let args = SearchCodeArgs {
            query: query.to_owned(),
            path: path.map(str::to_owned),
            glob: glob.map(str::to_owned),
            max_hunks,
            context_lines,
            regex: Some(use_regex),
        };
        self.search_code_with_limits(&args, SearchLimits::default())
            .await
    }

    async fn search_code_with_limits(
        &mut self,
        args: &SearchCodeArgs,
        limits: SearchLimits,
    ) -> ToolOutcome {
        self.search_code_with_limits_and_cancel(args, limits, None, None)
            .await
    }

    async fn search_code_with_limits_and_cancel(
        &mut self,
        args: &SearchCodeArgs,
        limits: SearchLimits,
        cancel_rx: Option<tokio::sync::watch::Receiver<bool>>,
        worker_terminate: Option<(tokio::sync::watch::Receiver<u64>, u64)>,
    ) -> ToolOutcome {
        self.search_code_with_limits_and_cancel_inner(
            args,
            limits,
            cancel_rx,
            worker_terminate,
            #[cfg(test)]
            None,
        )
        .await
    }

    async fn search_code_with_limits_and_cancel_inner(
        &mut self,
        args: &SearchCodeArgs,
        limits: SearchLimits,
        cancel_rx: Option<tokio::sync::watch::Receiver<bool>>,
        worker_terminate: Option<(tokio::sync::watch::Receiver<u64>, u64)>,
        #[cfg(test)] pre_format_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> ToolOutcome {
        let dispatch_at = Instant::now();
        let hard_deadline = dispatch_at + limits.deadline;
        let cooperative_headroom = Duration::from_millis(50).min(limits.deadline / 5);
        let cooperative_deadline =
            dispatch_at + limits.deadline.saturating_sub(cooperative_headroom);

        let use_regex = args.regex.unwrap_or(false);
        let query_owned = if use_regex {
            if args.query.is_empty() {
                return search_code_err_outcome(
                    "Search",
                    "query must not be empty",
                    limits.max_total_bytes,
                );
            }
            args.query.clone()
        } else {
            let trimmed = args.query.trim();
            if trimmed.is_empty() {
                return search_code_err_outcome(
                    "Search",
                    "query must not be empty",
                    limits.max_total_bytes,
                );
            }
            trimmed.to_owned()
        };
        let path_trimmed = args
            .path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(".");
        let clamped_hunks = args
            .max_hunks
            .map(|v| v.clamp(1, MAX_SEARCH_MAX_HUNKS as i64) as usize)
            .unwrap_or(DEFAULT_SEARCH_MAX_HUNKS);
        let clamped_context = args
            .context_lines
            .map(|v| v.clamp(0, MAX_SEARCH_CONTEXT_LINES as i64) as usize)
            .unwrap_or(DEFAULT_SEARCH_CONTEXT_LINES);
        let glob_owned = args
            .glob
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let path_owned = path_trimmed.to_owned();
        let summary_label = format!("Search {}", clamp_chars(&query_owned, 48));
        let repo_root = self.repo_root.clone();
        let overlay = self.overlay.clone();
        let cancel = GrepCancel {
            cancel_rx,
            worker_terminate,
        };
        if cancel.is_cancelled() {
            return search_code_err_outcome(
                &summary_label,
                "search_code cancelled",
                limits.max_total_bytes,
            );
        }
        let caller_timed_out = Arc::new(AtomicBool::new(false));
        let candidate_files = Arc::new(AtomicU64::new(0));
        let top_hunks: Arc<Mutex<TopHunks>> = Arc::new(Mutex::new(TopHunks::new(clamped_hunks)));
        let query_for_timeout = query_owned.clone();
        let path_for_timeout = path_owned.clone();
        let cancel_for_timeout = cancel.clone();
        let task_timed_out = Arc::clone(&caller_timed_out);
        let task_candidate_files = Arc::clone(&candidate_files);
        let task_top_hunks = Arc::clone(&top_hunks);

        let mut task = tokio::task::spawn_blocking(move || {
            run_search_code(SearchCodeRequest {
                repo_root,
                overlay,
                raw_path: path_owned,
                query: query_owned,
                use_regex,
                glob: glob_owned,
                max_hunks: clamped_hunks,
                context_lines: clamped_context,
                limits,
                deadline_at: cooperative_deadline,
                caller_timed_out: task_timed_out,
                candidate_files: task_candidate_files,
                top_hunks: task_top_hunks,
                cancel,
                #[cfg(test)]
                pre_format_hook,
            })
        });

        let awaited = tokio::time::timeout_at(
            tokio::time::Instant::from_std(hard_deadline),
            &mut task,
        )
        .await;

        match awaited {
            Ok(Ok(Ok(outcome))) => outcome,
            Ok(Ok(Err(msg))) => {
                search_code_err_outcome(&summary_label, msg, limits.max_total_bytes)
            }
            Ok(Err(join_err)) => search_code_err_outcome(
                &summary_label,
                format!("search_code task failed: {join_err}"),
                limits.max_total_bytes,
            ),
            Err(_elapsed) => {
                caller_timed_out.store(true, Ordering::Relaxed);
                if cancel_for_timeout.is_cancelled() {
                    return search_code_err_outcome(
                        &summary_label,
                        "search_code cancelled",
                        limits.max_total_bytes,
                    );
                }
                if task.is_finished() {
                    return match task.await {
                        Ok(Ok(outcome)) => outcome,
                        Ok(Err(msg)) => {
                            search_code_err_outcome(&summary_label, msg, limits.max_total_bytes)
                        }
                        Err(join_err) => search_code_err_outcome(
                            &summary_label,
                            format!("search_code task failed: {join_err}"),
                            limits.max_total_bytes,
                        ),
                    };
                }
                let mut hunks_opt = None;
                for _ in 0..16 {
                    match top_hunks.try_lock() {
                        Ok(guard) => {
                            hunks_opt = Some(guard.snapshot_sorted());
                            break;
                        }
                        Err(std::sync::TryLockError::WouldBlock) => std::hint::spin_loop(),
                        Err(std::sync::TryLockError::Poisoned(poisoned)) => {
                            let guard = poisoned.into_inner();
                            hunks_opt = Some(guard.snapshot_sorted());
                            break;
                        }
                    }
                }
                let matched_files = candidate_files.load(Ordering::Acquire) as usize;
                if let Some(hunks) = hunks_opt {
                    let distinct_files = hunks
                        .iter()
                        .map(|h| h.path.as_str())
                        .collect::<HashSet<_>>()
                        .len();
                    format_search_code_outcome(
                        &query_for_timeout,
                        &path_for_timeout,
                        clamped_hunks,
                        limits,
                        matched_files.max(distinct_files),
                        hunks,
                        true,
                    )
                } else {
                    let display_query =
                        clamp_chars(&query_for_timeout, SEARCH_MAX_HEADER_QUERY_CHARS);
                    format_deadline_reached_outcome(
                        &query_for_timeout,
                        &display_query,
                        &path_for_timeout,
                        matched_files,
                        limits,
                    )
                }
            }
        }
    }

    /// Loads a local PNG, JPEG, WebP, or GIF image (overlay-aware inside `modify` workers)
    /// and returns it as a multimodal `data:` URL alongside format, dimension, and size metadata.
    pub async fn view_image(
        &mut self,
        path: &str,
        authorizer: &dyn ActionAuthorizer,
    ) -> ToolOutcome {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return err_outcome("View", "path must not be empty");
        }
        let target = Path::new(trimmed);
        match has_git_component(&self.repo_root, target) {
            Ok(true) => {
                return err_outcome(
                    &format!("View {trimmed} (rejected)"),
                    "refusing to read image files inside .git/ internals",
                );
            }
            Ok(false) => {}
            Err(err) => return err_outcome(&format!("View {trimmed} (rejected)"), err.to_string()),
        }
        let (_, resolved) = match resolve_target_path(&self.repo_root, target) {
            Ok(pair) => pair,
            Err(err) => return err_outcome(&format!("View {trimmed}"), err.to_string()),
        };
        let within = is_within_repo(&self.repo_root, target).unwrap_or(false);
        if !within {
            let action = SafetyAction::ExternalFileOp {
                op: "view_image".into(),
                path: resolved.to_string_lossy().into_owned(),
                repo_root: self.repo_root.to_string_lossy().into_owned(),
            };
            if let Err(reason) = authorizer.authorize(action).await {
                return err_outcome(&format!("View {trimmed} (denied)"), reason);
            }
        }

        let read_path = match self.map_read_path(&resolved) {
            Ok(p) => p,
            Err(err) => return err_outcome(&format!("View {trimmed}"), err.to_string()),
        };
        let display = format_display_path(&self.repo_root, &resolved);
        match load_hydrated_image(&display, &read_path, "", self.max_image_bytes) {
            Ok(img) => {
                let dims = match (img.width, img.height) {
                    (Some(w), Some(h)) => format!("{w}x{h}, "),
                    _ => String::new(),
                };
                let size = format_binary_size(img.byte_len as u64);
                ToolOutcome {
                    content: format!(
                        "[image {display}: {}, {dims}{size}]",
                        img.mime_type
                    ),
                    image_urls: vec![img.data_url],
                    is_error: false,
                    summary: format!("{trimmed} ({dims}{size})"),
                    diff: None,
                    spill_log_path: None,
                    elapsed_ms: 0,
                    inspected_paths: vec![display],
                    shell_disposition: None,
                }
            }
            Err(err) => err_outcome(&format!("View {trimmed}"), err),
        }
    }

    /// Replaces one exact occurrence of `target` with `replacement`, writes atomically, and
    /// returns a compact unified diff and updated line span.
    pub async fn edit(
        &mut self,
        path: &str,
        target: &str,
        replacement: &str,
        authorizer: &dyn ActionAuthorizer,
    ) -> ToolOutcome {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return err_outcome("Edit", "path must not be empty");
        }
        if target.is_empty() {
            return err_outcome(&format!("Edit {trimmed}"), "target text must not be empty");
        }
        let target_path = Path::new(trimmed);
        match has_git_component(&self.repo_root, target_path) {
            Ok(true) => {
                return err_outcome(
                    &format!("Edit {trimmed} (rejected)"),
                    "refusing to edit files inside .git/ internals",
                );
            }
            Ok(false) => {}
            Err(err) => return err_outcome(&format!("Edit {trimmed} (rejected)"), err.to_string()),
        }
        let (_, resolved) = match resolve_target_path(&self.repo_root, target_path) {
            Ok(pair) => pair,
            Err(err) => return err_outcome(&format!("Edit {trimmed}"), err.to_string()),
        };
        if !is_within_repo(&self.repo_root, target_path).unwrap_or(false) {
            let action = SafetyAction::ExternalFileOp {
                op: "edit".into(),
                path: resolved.to_string_lossy().into_owned(),
                repo_root: self.repo_root.to_string_lossy().into_owned(),
            };
            if let Err(reason) = authorizer.authorize(action).await {
                return err_outcome(&format!("Edit {trimmed} (denied)"), reason);
            }
        }

        let read_path = match self.map_read_path(&resolved) {
            Ok(p) => p,
            Err(err) => {
                return err_outcome(
                    &format!("Edit {trimmed}"),
                    format!("failed to read {trimmed}: {err}"),
                );
            }
        };
        let bytes = match self.read_cached_bytes(&read_path) {
            Ok(bytes) => bytes,
            Err(err) => {
                return err_outcome(
                    &format!("Edit {trimmed}"),
                    format!("failed to read {trimmed}: {err}"),
                );
            }
        };
        let content = match String::from_utf8(bytes) {
            Ok(text) => text,
            Err(_) => {
                return err_outcome(
                    &format!("Edit {trimmed}"),
                    format!("file '{trimmed}' is not valid UTF-8"),
                );
            }
        };

        let matches: Vec<usize> = content.match_indices(target).map(|(idx, _)| idx).collect();
        if matches.is_empty() {
            let hints = nearest_candidate_lines(&content, target, 3);
            let mut msg = format!("target not found in {trimmed}.");
            if !hints.is_empty() {
                msg.push_str("\nNearest candidate lines:\n");
                for (line_no, line) in hints {
                    msg.push_str(&format!("  L{line_no}: {line}\n"));
                }
            }
            return err_outcome(&format!("Edit {trimmed} (0 matches)"), msg);
        }
        if matches.len() >= 2 {
            let line_nums: Vec<String> = matches
                .iter()
                .map(|&idx| (1 + content[..idx].bytes().filter(|&b| b == b'\n').count()).to_string())
                .collect();
            return err_outcome(
                &format!("Edit {trimmed} ({} matches)", matches.len()),
                format!(
                    "target matched {} times in {trimmed} at lines {}; include more surrounding context",
                    matches.len(),
                    line_nums.join(", ")
                ),
            );
        }

        let offset = matches[0];
        let mut updated = String::with_capacity(content.len() - target.len() + replacement.len());
        updated.push_str(&content[..offset]);
        updated.push_str(replacement);
        updated.push_str(&content[offset + target.len()..]);

        let write_path = match self.map_write_path(&resolved) {
            Ok(p) => p,
            Err(err) => {
                return err_outcome(
                    &format!("Edit {trimmed}"),
                    format!("failed to prepare write path for {trimmed}: {err}"),
                );
            }
        };
        if let Err(err) = atomic_write_file(&write_path, updated.as_bytes()) {
            return err_outcome(
                &format!("Edit {trimmed}"),
                format!("failed to write {trimmed}: {err}"),
            );
        }

        let (diff, added, removed, new_start, new_end) =
            build_unified_diff(trimmed, &content, &updated);
        self.refresh_file_cache(&write_path, updated.as_bytes());

        let header = format!(
            "[{trimmed}: updated lines {new_start}-{new_end} (+{added} -{removed})]\n{diff}"
        );
        let display = format_display_path(&self.repo_root, &resolved);
        ToolOutcome {
            content: header,
            image_urls: Vec::new(),
            is_error: false,
            summary: format!("{trimmed} (+{added} -{removed})"),
            diff: Some(diff),
            spill_log_path: None,
            elapsed_ms: 0,
            inspected_paths: vec![display],
            shell_disposition: None,
        }
    }

    /// Creates or overwrites a UTF-8 file atomically, creating missing parent directories.
    pub async fn write(
        &mut self,
        path: &str,
        content: &str,
        authorizer: &dyn ActionAuthorizer,
    ) -> ToolOutcome {
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return err_outcome("Write", "path must not be empty");
        }
        let target_path = Path::new(trimmed);
        match has_git_component(&self.repo_root, target_path) {
            Ok(true) => {
                return err_outcome(
                    &format!("Write {trimmed} (rejected)"),
                    "refusing to write files inside .git/ internals",
                );
            }
            Ok(false) => {}
            Err(err) => {
                return err_outcome(&format!("Write {trimmed} (rejected)"), err.to_string());
            }
        }
        let (_, resolved) = match resolve_target_path(&self.repo_root, target_path) {
            Ok(pair) => pair,
            Err(err) => return err_outcome(&format!("Write {trimmed}"), err.to_string()),
        };
        if !is_within_repo(&self.repo_root, target_path).unwrap_or(false) {
            let action = SafetyAction::ExternalFileOp {
                op: "write".into(),
                path: resolved.to_string_lossy().into_owned(),
                repo_root: self.repo_root.to_string_lossy().into_owned(),
            };
            if let Err(reason) = authorizer.authorize(action).await {
                return err_outcome(&format!("Write {trimmed} (denied)"), reason);
            }
        }

        let write_path = match self.map_write_path(&resolved) {
            Ok(p) => p,
            Err(err) => {
                return err_outcome(
                    &format!("Write {trimmed}"),
                    format!("failed to prepare write path for {trimmed}: {err}"),
                );
            }
        };
        if let Some(parent) = write_path.parent()
            && let Err(err) = fs::create_dir_all(parent)
        {
            return err_outcome(
                &format!("Write {trimmed}"),
                format!("failed to create parent directory {}: {err}", parent.display()),
            );
        }
        if let Err(err) = atomic_write_file(&write_path, content.as_bytes()) {
            return err_outcome(
                &format!("Write {trimmed}"),
                format!("failed to write {trimmed}: {err}"),
            );
        }

        let lines = content.lines().count();
        self.refresh_file_cache(&write_path, content.as_bytes());
        let size = format_binary_size(content.len() as u64);
        let display = format_display_path(&self.repo_root, &resolved);
        ToolOutcome {
            content: format!("wrote {trimmed} ({lines} lines, {size})"),
            image_urls: Vec::new(),
            is_error: false,
            summary: format!("{trimmed} ({lines} lines, {size})"),
            diff: None,
            spill_log_path: None,
            elapsed_ms: 0,
            inspected_paths: vec![display],
            shell_disposition: None,
        }
    }

    /// Runs a shell command in a PTY (`bash -c` when available, `/bin/sh -c` fallback on Unix)
    /// with ANSI stripping, live `Append` head streaming (`24 KiB` head), and automatic session
    /// spill log + `8 KiB` tail on large output.
    pub async fn shell(
        &mut self,
        call_id: &str,
        command: &str,
        cwd: Option<&str>,
        timeout_seconds: Option<i64>,
        authorizer: &dyn ActionAuthorizer,
        hooks: ShellStreamHooks,
    ) -> ToolOutcome {
        let cmd_trimmed = command.trim();
        if cmd_trimmed.is_empty() {
            return shell_err_outcome(
                "Run",
                "command must not be empty",
                ShellExecutionDisposition::Skipped,
            );
        }
        let cwd_display = cwd.map(str::trim).filter(|s| !s.is_empty()).unwrap_or(".");
        let (_, resolved_cwd) = match resolve_target_path(&self.repo_root, Path::new(cwd_display)) {
            Ok(pair) => pair,
            Err(err) => {
                return shell_err_outcome(
                    &format!("Run {cmd_trimmed}"),
                    err.to_string(),
                    ShellExecutionDisposition::Skipped,
                );
            }
        };
        let cwd_exists = self
            .map_read_path(&resolved_cwd)
            .is_ok_and(|mapped| mapped.is_dir());
        if !cwd_exists {
            return shell_err_outcome(
                &format!("Run {cmd_trimmed}"),
                format!("working directory does not exist: {cwd_display}"),
                ShellExecutionDisposition::Skipped,
            );
        }

        let action = SafetyAction::ShellCommand {
            command: cmd_trimmed.to_owned(),
            cwd: cwd_display.to_owned(),
            repo_root: self.repo_root.to_string_lossy().into_owned(),
        };
        if let Err(reason) = authorizer.authorize(action).await {
            return shell_err_outcome(
                &format!("Run {cmd_trimmed} (denied)"),
                reason,
                ShellExecutionDisposition::Denied,
            );
        }

        let timeout_secs = match timeout_seconds {
            Some(v) => (v.clamp(1, MAX_SHELL_TIMEOUT_SECS as i64)) as u64,
            None => DEFAULT_SHELL_TIMEOUT_SECS,
        };

        let log_dir = self.session_log_dir.clone();
        let safe_call_id = sanitize_filename(call_id);
        let command_owned = cmd_trimmed.to_owned();
        let cwd_owned = resolved_cwd;
        let overlay_spec = self.overlay.clone();
        let repo_root_owned = self.repo_root.clone();

        let run_result = tokio::task::spawn_blocking(move || {
            run_pty_command(
                &safe_call_id,
                &command_owned,
                &cwd_owned,
                &repo_root_owned,
                overlay_spec.as_ref(),
                Duration::from_secs(timeout_secs),
                &log_dir,
                hooks,
            )
        })
        .await;

        match run_result {
            Ok(Ok(result)) => {
                if let Some(spill) = &result.spill_log_path {
                    self.register_spill_log(spill.clone());
                }
                let status_label = if result.timed_out {
                    format!("timed out after {timeout_secs}s")
                } else if result.interrupted_by_steer {
                    "interrupted by user steer".to_owned()
                } else if result.terminated_by_user {
                    "terminated by user".to_owned()
                } else if result.cancelled {
                    "cancelled".to_owned()
                } else {
                    format!("exit {}", result.exit_code)
                };
                ToolOutcome {
                    content: result.content,
                    image_urls: Vec::new(),
                    is_error: result.exit_code != 0
                        || result.timed_out
                        || result.cancelled
                        || result.interrupted_by_steer
                        || result.terminated_by_user,
                    summary: format!("{} ({status_label})", clamp_chars(cmd_trimmed, 60)),
                    diff: None,
                    spill_log_path: result.spill_log_path,
                    elapsed_ms: 0,
                    inspected_paths: Vec::new(),
                    shell_disposition: Some(ShellExecutionDisposition::Executed),
                }
            }
            Ok(Err(err)) => shell_err_outcome(
                &format!("Run {}", clamp_chars(cmd_trimmed, 60)),
                err,
                ShellExecutionDisposition::Skipped,
            ),
            Err(join_err) => shell_err_outcome(
                &format!("Run {}", clamp_chars(cmd_trimmed, 60)),
                format!("shell task failed: {join_err}"),
                ShellExecutionDisposition::Skipped,
            ),
        }
    }
}

struct PtyRunOutput {
    content: String,
    exit_code: i32,
    timed_out: bool,
    cancelled: bool,
    interrupted_by_steer: bool,
    terminated_by_user: bool,
    spill_log_path: Option<String>,
}

fn is_overlay_whiteout_metadata(meta: &fs::Metadata) -> bool {
    #[cfg(target_os = "linux")]
    {
        crate::workspace::is_overlay_whiteout_meta(meta)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = meta;
        false
    }
}

fn is_overlay_whiteout_file(path: &Path) -> bool {
    #[cfg(target_os = "linux")]
    {
        crate::workspace::is_overlay_whiteout(path)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        false
    }
}

fn is_overlay_opaque_directory(path: &Path) -> bool {
    #[cfg(target_os = "linux")]
    {
        crate::workspace::is_overlay_opaque_dir(path)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        false
    }
}

fn mark_overlay_opaque_directory(path: &Path) -> std::io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        crate::workspace::set_overlay_opaque_dir(path)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        Ok(())
    }
}

const MAX_OVERLAY_SYMLINK_HOPS: usize = 40;

fn path_has_git_segment(rel: &Path) -> bool {
    contains_git_component(rel)
}

/// Resolves a symlink target found at `current_rel/link_name` strictly inside `canonical_upper`.
/// Rejects targets that escape `canonical_upper` or (unless `allow_git_internals` is set for
/// `.git/info/exclude`) reference `.git/` internals.
fn resolve_overlay_symlink_target(
    canonical_upper: &Path,
    current_rel: &Path,
    target: &Path,
    allow_git_internals: bool,
) -> std::io::Result<PathBuf> {
    let mut resolved = if target.is_absolute() {
        let stripped = target.strip_prefix(canonical_upper).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!(
                    "overlay symlink target {} escapes worker workspace",
                    target.display()
                ),
            )
        })?;
        let mut base = PathBuf::new();
        for comp in stripped.components() {
            match comp {
                Component::Normal(seg) => base.push(seg),
                Component::CurDir => {}
                Component::ParentDir => {
                    if !base.pop() {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            "overlay symlink escapes worker workspace",
                        ));
                    }
                }
                Component::RootDir | Component::Prefix(_) => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "overlay symlink escapes worker workspace",
                    ));
                }
            }
        }
        base
    } else {
        let mut base = current_rel.to_path_buf();
        for comp in target.components() {
            match comp {
                Component::Normal(seg) => base.push(seg),
                Component::CurDir => {}
                Component::ParentDir => {
                    if !base.pop() {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            "overlay symlink escapes worker workspace",
                        ));
                    }
                }
                Component::RootDir | Component::Prefix(_) => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "overlay symlink escapes worker workspace",
                    ));
                }
            }
        }
        base
    };
    if resolved.as_os_str().is_empty() {
        resolved = PathBuf::new();
    }
    if !allow_git_internals && path_has_git_segment(&resolved) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "refusing to follow overlay symlink into .git/ internals",
        ));
    }
    Ok(resolved)
}

#[derive(Clone, Debug)]
enum OverlayPathComp {
    Parent,
    Normal(OsString),
}

fn push_overlay_path_components_front(
    queue: &mut VecDeque<OverlayPathComp>,
    rel: &Path,
) -> std::io::Result<()> {
    let mut segs = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => segs.push(OverlayPathComp::Normal(seg.to_os_string())),
            Component::ParentDir => segs.push(OverlayPathComp::Parent),
            Component::CurDir => {}
            Component::RootDir | Component::Prefix(_) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "overlay path escapes worker workspace",
                ));
            }
        }
    }
    for seg in segs.into_iter().rev() {
        queue.push_front(seg);
    }
    Ok(())
}

fn push_rel_components_front(queue: &mut VecDeque<OsString>, rel: &Path) -> std::io::Result<()> {
    let mut segs = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => segs.push(seg.to_os_string()),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "overlay path escapes worker workspace",
                ));
            }
        }
    }
    for seg in segs.into_iter().rev() {
        queue.push_front(seg);
    }
    Ok(())
}

/// Outcome of resolving a repository-relative path against an overlay workspace.
struct ResolvedOverlayRead {
    path: PathBuf,
    /// Canonical repository-relative path after resolving symlinks and parent (`..`) components
    /// against the merged overlay view.
    rel_path: PathBuf,
    followed_symlink: bool,
    opaque_ancestor: bool,
}

/// Resolves a repository-relative path `rel` for reading against an `overlayfs`
/// `upper_dir` and `repo_root` (`lowerdir`). Detects ancestor/leaf whiteouts and
/// `user.overlay.opaque=y` directories so deleted subtrees never fall back to `repo_root`, and
/// blocks symlinks inside `upper_dir` or `repo_root` that escape the workspace or target `.git/`.
fn resolve_overlay_read_path_canonical(
    canonical_root: &Path,
    canonical_upper: &Path,
    rel: &Path,
) -> std::io::Result<ResolvedOverlayRead> {
    let root_is_opaque = is_overlay_opaque_directory(canonical_upper);
    resolve_overlay_read_path_canonical_inner(
        canonical_root,
        canonical_upper,
        rel,
        root_is_opaque,
        false,
        false,
    )
}

fn resolve_overlay_read_path_canonical_inner(
    canonical_root: &Path,
    canonical_upper: &Path,
    rel: &Path,
    root_is_opaque: bool,
    lower_is_canonical_no_symlinks: bool,
    allow_git_internals: bool,
) -> std::io::Result<ResolvedOverlayRead> {
    let mut queue = VecDeque::new();
    push_overlay_path_components_front(&mut queue, rel)?;
    if queue.is_empty() {
        return Ok(ResolvedOverlayRead {
            path: canonical_upper.to_path_buf(),
            rel_path: PathBuf::new(),
            followed_symlink: false,
            opaque_ancestor: root_is_opaque,
        });
    }

    let mut current_rel = PathBuf::new();
    let mut opaque_stack = vec![root_is_opaque];
    let mut symlink_hops = 0usize;
    let mut followed_symlink = false;

    while let Some(comp) = queue.pop_front() {
        match comp {
            OverlayPathComp::Parent => {
                if !current_rel.pop() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "overlay path escapes repository workspace",
                    ));
                }
                opaque_stack.pop();
            }
            OverlayPathComp::Normal(seg) => {
                if !allow_git_internals && is_git_segment(&seg) {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "refusing to access .git/ internals",
                    ));
                }
                let opaque_ancestor = *opaque_stack.last().unwrap_or(&root_is_opaque);
                let upper_cur = canonical_upper.join(&current_rel).join(&seg);
                match fs::symlink_metadata(&upper_cur) {
                    Ok(meta) => {
                        if is_overlay_whiteout_metadata(&meta) {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::NotFound,
                                "file deleted in worker workspace",
                            ));
                        }
                        if meta.file_type().is_symlink() {
                            symlink_hops += 1;
                            if symlink_hops > MAX_OVERLAY_SYMLINK_HOPS {
                                return Err(std::io::Error::new(
                                    std::io::ErrorKind::InvalidInput,
                                    "too many symlink levels in worker workspace",
                                ));
                            }
                            let target = fs::read_link(&upper_cur)?;
                            if target.is_absolute() {
                                let stripped = target
                                    .strip_prefix(canonical_upper)
                                    .or_else(|_| target.strip_prefix(canonical_root))
                                    .map_err(|_| {
                                        std::io::Error::new(
                                            std::io::ErrorKind::PermissionDenied,
                                            format!(
                                                "overlay symlink target {} escapes worker workspace",
                                                target.display()
                                            ),
                                        )
                                    })?;
                                push_overlay_path_components_front(&mut queue, stripped)?;
                                current_rel.clear();
                                opaque_stack.truncate(1);
                            } else {
                                push_overlay_path_components_front(&mut queue, &target)?;
                            }
                            followed_symlink = true;
                            continue;
                        }
                        if meta.is_dir() {
                            let next_opaque =
                                opaque_ancestor || is_overlay_opaque_directory(&upper_cur);
                            current_rel.push(&seg);
                            opaque_stack.push(next_opaque);
                        } else {
                            if !queue.is_empty() {
                                return Err(std::io::Error::new(
                                    std::io::ErrorKind::NotFound,
                                    "path traverses a non-directory entry in worker workspace",
                                ));
                            }
                            let canonical_file = fs::canonicalize(&upper_cur)?;
                            if !canonical_file.starts_with(canonical_upper) {
                                return Err(std::io::Error::new(
                                    std::io::ErrorKind::PermissionDenied,
                                    "resolved overlay file escapes worker workspace",
                                ));
                            }
                            return Ok(ResolvedOverlayRead {
                                path: canonical_file,
                                rel_path: current_rel.join(&seg),
                                followed_symlink,
                                opaque_ancestor,
                            });
                        }
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                        if opaque_ancestor {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::NotFound,
                                "file deleted in worker workspace",
                            ));
                        }
                        // When a lower-layer directory walk already verified no symlinks or `..`
                        // along the remaining path, missing `upper_cur` proves no descendant exists
                        // in `upper_dir`, so the physical lower path is authoritative directly.
                        if !followed_symlink
                            && lower_is_canonical_no_symlinks
                            && queue
                                .iter()
                                .all(|c| matches!(c, OverlayPathComp::Normal(_)))
                        {
                            let mut full_rel = current_rel.join(&seg);
                            for rest in queue.drain(..) {
                                if let OverlayPathComp::Normal(s) = rest {
                                    if !allow_git_internals && is_git_segment(&s) {
                                        return Err(std::io::Error::new(
                                            std::io::ErrorKind::PermissionDenied,
                                            "refusing to access .git/ internals",
                                        ));
                                    }
                                    full_rel.push(s);
                                }
                            }
                            return Ok(ResolvedOverlayRead {
                                path: canonical_root.join(&full_rel),
                                rel_path: full_rel,
                                followed_symlink: false,
                                opaque_ancestor: false,
                            });
                        }
                        let lower_cur = canonical_root.join(&current_rel).join(&seg);
                        match fs::symlink_metadata(&lower_cur) {
                            Ok(meta) => {
                                if meta.file_type().is_symlink() {
                                    symlink_hops += 1;
                                    if symlink_hops > MAX_OVERLAY_SYMLINK_HOPS {
                                        return Err(std::io::Error::new(
                                            std::io::ErrorKind::InvalidInput,
                                            "too many symlink levels in worker workspace",
                                        ));
                                    }
                                    let target = fs::read_link(&lower_cur)?;
                                    if target.is_absolute() {
                                        let stripped =
                                            target.strip_prefix(canonical_root).map_err(|_| {
                                                std::io::Error::new(
                                                    std::io::ErrorKind::PermissionDenied,
                                                    "resolved lower path escapes repository workspace",
                                                )
                                            })?;
                                        push_overlay_path_components_front(&mut queue, stripped)?;
                                        current_rel.clear();
                                        opaque_stack.truncate(1);
                                    } else {
                                        push_overlay_path_components_front(&mut queue, &target)?;
                                    }
                                    followed_symlink = true;
                                    continue;
                                }
                                if meta.is_dir() {
                                    current_rel.push(&seg);
                                    opaque_stack.push(opaque_ancestor);
                                } else {
                                    if !queue.is_empty() {
                                        return Err(std::io::Error::new(
                                            std::io::ErrorKind::NotFound,
                                            "path traverses a non-directory entry in repository workspace",
                                        ));
                                    }
                                    return Ok(ResolvedOverlayRead {
                                        path: lower_cur,
                                        rel_path: current_rel.join(&seg),
                                        followed_symlink,
                                        opaque_ancestor: false,
                                    });
                                }
                            }
                            Err(err)
                                if err.kind() == std::io::ErrorKind::NotFound
                                    || err.kind() == std::io::ErrorKind::NotADirectory =>
                            {
                                return Err(std::io::Error::new(
                                    std::io::ErrorKind::NotFound,
                                    "path does not exist in worker workspace",
                                ));
                            }
                            Err(err) => return Err(err),
                        }
                    }
                    Err(err) => return Err(err),
                }
            }
        }
    }

    let opaque_ancestor = *opaque_stack.last().unwrap_or(&root_is_opaque);
    let upper_dir_path = canonical_upper.join(&current_rel);
    let resolved_dir_path = if upper_dir_path.is_dir() {
        upper_dir_path
    } else {
        canonical_root.join(&current_rel)
    };
    Ok(ResolvedOverlayRead {
        path: resolved_dir_path,
        rel_path: current_rel,
        followed_symlink,
        opaque_ancestor,
    })
}

/// Resolves a repository-relative path `rel` for reading against an `overlayfs` `upper_dir` and
/// `repo_root` (`lowerdir`).
fn resolve_overlay_read_path(
    repo_root: &Path,
    upper_dir: &Path,
    rel: &Path,
) -> std::io::Result<PathBuf> {
    let canonical_root = fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
    let canonical_upper = fs::canonicalize(upper_dir).unwrap_or_else(|_| upper_dir.to_path_buf());
    resolve_overlay_read_path_canonical(&canonical_root, &canonical_upper, rel).map(|r| r.path)
}

/// Resolves a repository-relative path `rel` for writing strictly inside `upper_dir`.
/// Rejects symlinks escaping `upper_dir` or targeting `.git/`, and replaces any ancestor whiteout
/// node with an opaque directory (`user.overlay.opaque=y`) so deleted lowerdir files stay hidden.
fn resolve_overlay_write_path(upper_dir: &Path, rel: &Path) -> std::io::Result<PathBuf> {
    let canonical_upper = fs::canonicalize(upper_dir).unwrap_or_else(|_| upper_dir.to_path_buf());
    let mut queue = VecDeque::new();
    push_rel_components_front(&mut queue, rel)?;
    if queue.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "write path must name a file inside worker workspace",
        ));
    }

    let mut current_rel = PathBuf::new();
    let mut symlink_hops = 0usize;

    while let Some(comp) = queue.pop_front() {
        if is_git_segment(&comp) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "refusing to write inside .git/ internals",
            ));
        }
        let upper_cur = canonical_upper.join(&current_rel).join(&comp);
        let is_last = queue.is_empty();
        match fs::symlink_metadata(&upper_cur) {
            Ok(meta) => {
                if is_overlay_whiteout_file(&upper_cur) {
                    fs::remove_file(&upper_cur)?;
                    if !is_last {
                        fs::create_dir(&upper_cur)?;
                        mark_overlay_opaque_directory(&upper_cur)?;
                    }
                    current_rel.push(&comp);
                } else if meta.file_type().is_symlink() {
                    symlink_hops += 1;
                    if symlink_hops > MAX_OVERLAY_SYMLINK_HOPS {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidInput,
                            "too many symlink levels in worker workspace",
                        ));
                    }
                    let target = fs::read_link(&upper_cur)?;
                    let resolved_rel = resolve_overlay_symlink_target(
                        &canonical_upper,
                        &current_rel,
                        &target,
                        false,
                    )?;
                    if resolved_rel.as_os_str().is_empty() {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            "overlay symlink resolves to workspace root",
                        ));
                    }
                    push_rel_components_front(&mut queue, &resolved_rel)?;
                    current_rel.clear();
                    continue;
                } else if meta.is_dir() {
                    if is_last {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::IsADirectory,
                            "write target is a directory",
                        ));
                    }
                    current_rel.push(&comp);
                } else {
                    if !is_last {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidInput,
                            "write path parent is not a directory",
                        ));
                    }
                    current_rel.push(&comp);
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                if !is_last {
                    fs::create_dir(&upper_cur)?;
                }
                current_rel.push(&comp);
            }
            Err(err) => return Err(err),
        }
    }

    let final_path = canonical_upper.join(&current_rel);
    if let Some(parent) = final_path.parent() {
        let canonical_parent = fs::canonicalize(parent)?;
        if !canonical_parent.starts_with(&canonical_upper) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "write destination escapes worker workspace",
            ));
        }
    }
    Ok(final_path)
}

/// Resolves the preferred Unix interactive shell executable (`bash` when present, falling back to
/// `/bin/sh`).
#[cfg(unix)]
fn preferred_unix_shell() -> &'static str {
    if Path::new("/bin/bash").is_file() {
        "/bin/bash"
    } else if Path::new("/usr/bin/bash").is_file() {
        "/usr/bin/bash"
    } else {
        "/bin/sh"
    }
}

fn kill_pty_process_group(child: &mut dyn portable_pty::Child) {
    #[cfg(unix)]
    if let Some(pid) = child.process_id()
        && let Ok(pgid) = libc::pid_t::try_from(pid)
        && pgid > 1
    {
        // PTY children start their own session (`pgid == pid`), so signalling `pgid` directly via
        // `libc::killpg` tears down wrapper shells and subprocesses together without spawning
        // `/bin/kill` (where `procps-ng` without `--` parses `-{pid}` into `kill(-1, SIGKILL)`).
        let _ = unsafe { libc::killpg(pgid, libc::SIGKILL) };
    }
    let _ = child.kill();
}

#[allow(clippy::too_many_arguments)]
fn run_pty_command(
    safe_call_id: &str,
    command: &str,
    cwd: &Path,
    repo_root: &Path,
    overlay: Option<&OverlayMountSpec>,
    timeout: Duration,
    session_log_dir: &Path,
    hooks: ShellStreamHooks,
) -> Result<PtyRunOutput, String> {
    let pty_system = native_pty_system();
    let pair = pty_system
        .openpty(PtySize {
            rows: 24,
            cols: 120,
            pixel_width: 0,
            pixel_height: 0,
        })
        .map_err(|err| format!("failed to allocate PTY: {err}"))?;

    let mut cmd = if let Some(ov) = overlay {
        // Mount the overlay at `merged_dir`, then bind-mount it directly over `lower_dir`
        // (`repo_root`) inside the private mount namespace so even absolute paths to `repo_root`
        // cannot read or mutate the live repository.
        let target_cwd = match cwd.strip_prefix(repo_root) {
            Ok(rel) if !rel.as_os_str().is_empty() => ov.lower_dir.join(rel),
            Ok(_) => ov.lower_dir.clone(),
            Err(_) => cwd.to_path_buf(),
        };
        #[cfg(unix)]
        let shell_bin = preferred_unix_shell();
        #[cfg(not(unix))]
        let shell_bin = "/bin/sh";

        // Retry transient `EBUSY` (exit 32) from asynchronous kernel `ovl_put_super` teardown on
        // back-to-back overlay mounts, synchronously `umount` before leaving the namespace, and
        // isolate each command in its own PID namespace (`--pid --fork --kill-child=SIGKILL`) so
        // detached/backgrounded or timed-out descendants can never outlive the `shell` call and
        // pin the `upperdir`/`workdir` overlay lock. Use a dedicated mount source name
        // (`flare-code-ov`) so `mount(8)` never blames an unrelated host `overlay` mount on EBUSY.
        let ov_mount_fn = "ov_mount() { \
_i=0; while :; do \
_err=$(mount -t overlay flare-code-ov -o \"$1\" \"$2\" 2>&1) && return 0; \
_rc=$?; _i=$((_i + 1)); \
if [ \"$_rc\" -ne 32 ] || [ \"$_i\" -ge 40 ]; then printf '%s\\n' \"$_err\" >&2; return \"$_rc\"; fi; \
sleep 0.05; \
done; }; \
mount -t proc proc /proc 2>/dev/null || true; ";

        let mut c = CommandBuilder::new("unshare");
        c.arg("--user");
        c.arg("--map-root-user");
        c.arg("--mount");
        c.arg("--pid");
        c.arg("--fork");
        c.arg("--kill-child=SIGKILL");
        c.arg("/bin/sh");
        c.arg("-c");
        if ov.read_only {
            c.arg(format!(
                "{ov_mount_fn}\
mount --bind \"$1\" \"$1\" && mount -o remount,ro,bind \"$1\" || exit $?; \
_ov_t=0; \
if [ -d \"$1/target\" ]; then \
  ov_mount \"userxattr,lowerdir=$1/target,upperdir=$2/target,workdir=$3/target\" \"$4/target\" || exit $?; \
  mount --bind \"$4/target\" \"$1/target\" || {{ umount \"$4/target\" 2>/dev/null; exit 1; }}; \
  _ov_t=1; \
else \
  export CARGO_TARGET_DIR=\"${{CARGO_TARGET_DIR:-$2/cargo-target}}\"; \
fi; \
export PYTHONDONTWRITEBYTECODE=1; \
(cd \"$5\" && {shell_bin} -c \"$6\"); \
_rc=$?; \
if [ \"$_ov_t\" -eq 1 ]; then \
  umount \"$1/target\" 2>/dev/null || umount -l \"$1/target\" 2>/dev/null || true; \
  umount \"$4/target\" 2>/dev/null || umount -l \"$4/target\" 2>/dev/null || true; \
fi; \
exit \"$_rc\""
            ));
        } else {
            c.arg(format!(
                "{ov_mount_fn}\
ov_mount \"userxattr,lowerdir=$1,upperdir=$2,workdir=$3\" \"$4\" || exit $?; \
mount --bind \"$4\" \"$1\" || {{ umount \"$4\" 2>/dev/null; exit 1; }}; \
(cd \"$5\" && {shell_bin} -c \"$6\"); \
_rc=$?; \
umount \"$1\" 2>/dev/null || umount -l \"$1\" 2>/dev/null || true; \
umount \"$4\" 2>/dev/null || umount -l \"$4\" 2>/dev/null || true; \
exit \"$_rc\""
            ));
        }
        c.arg("--");
        c.arg(ov.lower_dir.to_string_lossy().as_ref());
        c.arg(ov.upper_dir.to_string_lossy().as_ref());
        c.arg(ov.work_dir.to_string_lossy().as_ref());
        c.arg(ov.merged_dir.to_string_lossy().as_ref());
        c.arg(target_cwd.to_string_lossy().as_ref());
        c.arg(command);
        c.cwd("/");
        c
    } else {
        #[cfg(unix)]
        {
            let mut c = CommandBuilder::new(preferred_unix_shell());
            c.arg("-c");
            c.arg(command);
            c.cwd(cwd);
            c
        }
        #[cfg(windows)]
        {
            let mut c = CommandBuilder::new("powershell");
            c.arg("-NoProfile");
            c.arg("-Command");
            c.arg(command);
            c.cwd(cwd);
            c
        }
    };
    cmd.env("TERM", "xterm-256color");
    cmd.env("PAGER", "cat");

    let mut child = pair
        .slave
        .spawn_command(cmd)
        .map_err(|err| format!("failed to spawn command in PTY: {err}"))?;
    drop(pair.slave);

    let mut reader = pair
        .master
        .try_clone_reader()
        .map_err(|err| format!("failed to clone PTY reader: {err}"))?;

    let (chunk_tx, chunk_rx) = std_mpsc::channel::<Vec<u8>>();
    let reader_handle = std::thread::Builder::new()
        .name("flare-code-pty-reader".into())
        .spawn(move || {
            let mut buf = [0u8; 4096];
            loop {
                match reader.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if chunk_tx.send(buf[..n].to_vec()).is_err() {
                            break;
                        }
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(err) if err.raw_os_error() == Some(5) => break,
                    Err(_) => break,
                }
            }
        })
        .map_err(|err| format!("failed to start PTY reader thread: {err}"))?;

    let deadline = Instant::now() + timeout;
    let mut exit_code: Option<i32> = None;
    let mut timed_out = false;
    let mut cancelled = false;
    let mut interrupted_by_steer = false;
    let mut terminated_by_user = false;
    let mut child_exit_at: Option<Instant> = None;

    let mut raw_all_before_spill: Vec<u8> = Vec::new();
    let mut spill_file: Option<(PathBuf, File)> = None;
    let mut head_emitted = String::new();
    let mut pending_flush = String::new();
    let mut last_flush = Instant::now();
    let mut spilled = false;
    let mut total_sanitized_bytes: usize = 0;
    let mut tail_ring = String::new();

    let flush_pending = |pending: &mut String,
                         append_tx: &Option<mpsc::Sender<AppendChunk>>,
                         last: &mut Instant| {
        if pending.is_empty() {
            return;
        }
        let chunk = std::mem::take(pending);
        if let Some(tx) = append_tx {
            let _ = tx.blocking_send(AppendChunk {
                text: chunk,
                flush_prefill: true,
            });
        }
        *last = Instant::now();
    };

    loop {
        if exit_code.is_none()
            && let Ok(Some(status)) = child.try_wait()
        {
            exit_code = Some(status.exit_code() as i32);
            child_exit_at = Some(Instant::now());
        }

        if hooks.cancel.as_ref().is_some_and(|rx| *rx.borrow()) {
            cancelled = true;
            if exit_code.is_none() {
                kill_pty_process_group(&mut *child);
            }
            break;
        }
        if hooks
            .worker_terminate
            .as_ref()
            .is_some_and(|(rx, baseline)| *rx.borrow() > *baseline)
        {
            terminated_by_user = true;
            if exit_code.is_none() {
                kill_pty_process_group(&mut *child);
            }
            break;
        }
        if exit_code.is_none()
            && hooks
                .tool_interrupt
                .as_ref()
                .is_some_and(ToolInterruptHook::is_triggered)
        {
            interrupted_by_steer = true;
            kill_pty_process_group(&mut *child);
            break;
        }
        if exit_code.is_none() && Instant::now() >= deadline {
            timed_out = true;
            kill_pty_process_group(&mut *child);
            break;
        }

        match chunk_rx.recv_timeout(Duration::from_millis(25)) {
            Ok(raw_bytes) => {
                let raw_lossy = String::from_utf8_lossy(&raw_bytes);
                let clean = strip_ansi(&raw_lossy);
                if !clean.is_empty()
                    && let Some(tx) = &hooks.display_tx
                {
                    let _ = tx.send(clean.clone());
                }

                if spilled {
                    if let Some((_, file)) = spill_file.as_mut() {
                        let _ = file.write_all(&raw_bytes);
                    }
                } else {
                    raw_all_before_spill.extend_from_slice(&raw_bytes);
                }

                total_sanitized_bytes = total_sanitized_bytes.saturating_add(clean.len());
                append_tail_bounded(&mut tail_ring, &clean, SHELL_SPILL_TAIL_BYTES);

                if !spilled {
                    if head_emitted.len() + pending_flush.len() + clean.len()
                        <= SHELL_LIVE_HEAD_BUDGET
                    {
                        pending_flush.push_str(&clean);
                        if pending_flush.len() >= SHELL_FLUSH_CHUNK_BYTES
                            || last_flush.elapsed() >= SHELL_FLUSH_INTERVAL
                        {
                            head_emitted.push_str(&pending_flush);
                            flush_pending(&mut pending_flush, &hooks.append_tx, &mut last_flush);
                        }
                    } else {
                        let remaining_head = SHELL_LIVE_HEAD_BUDGET
                            .saturating_sub(head_emitted.len() + pending_flush.len());
                        let cut = floor_char_boundary(&clean, remaining_head);
                        if cut > 0 {
                            pending_flush.push_str(&clean[..cut]);
                        }
                        if !pending_flush.is_empty() {
                            head_emitted.push_str(&pending_flush);
                            flush_pending(&mut pending_flush, &hooks.append_tx, &mut last_flush);
                        }
                        spilled = true;
                        let spill_path = open_spill_log(session_log_dir, safe_call_id)?;
                        let mut file = File::create(&spill_path).map_err(|err| {
                            format!("failed to create spill log {}: {err}", spill_path.display())
                        })?;
                        file.write_all(&raw_all_before_spill).map_err(|err| {
                            format!("failed to write spill log {}: {err}", spill_path.display())
                        })?;
                        raw_all_before_spill.clear();
                        spill_file = Some((spill_path, file));
                    }
                }
            }
            Err(std_mpsc::RecvTimeoutError::Timeout) => {
                if !spilled
                    && !pending_flush.is_empty()
                    && last_flush.elapsed() >= SHELL_FLUSH_INTERVAL
                {
                    head_emitted.push_str(&pending_flush);
                    flush_pending(&mut pending_flush, &hooks.append_tx, &mut last_flush);
                }
                if let Some(exited) = child_exit_at
                    && exited.elapsed() >= Duration::from_millis(120)
                {
                    break;
                }
            }
            Err(std_mpsc::RecvTimeoutError::Disconnected) => {
                if exit_code.is_none()
                    && let Ok(status) = child.wait()
                {
                    exit_code = Some(status.exit_code() as i32);
                }
                break;
            }
        }
    }

    while let Ok(raw_bytes) = chunk_rx.try_recv() {
        let clean = strip_ansi(&String::from_utf8_lossy(&raw_bytes));
        if !clean.is_empty()
            && let Some(tx) = &hooks.display_tx
        {
            let _ = tx.send(clean.clone());
        }
        total_sanitized_bytes = total_sanitized_bytes.saturating_add(clean.len());
        append_tail_bounded(&mut tail_ring, &clean, SHELL_SPILL_TAIL_BYTES);
        if spilled {
            if let Some((_, file)) = spill_file.as_mut() {
                let _ = file.write_all(&raw_bytes);
            }
        } else if head_emitted.len() + pending_flush.len() + clean.len() <= SHELL_LIVE_HEAD_BUDGET
        {
            pending_flush.push_str(&clean);
        } else {
            raw_all_before_spill.extend_from_slice(&raw_bytes);
            let remaining_head = SHELL_LIVE_HEAD_BUDGET
                .saturating_sub(head_emitted.len() + pending_flush.len());
            let cut = floor_char_boundary(&clean, remaining_head);
            if cut > 0 {
                pending_flush.push_str(&clean[..cut]);
            }
            head_emitted.push_str(&pending_flush);
            flush_pending(&mut pending_flush, &hooks.append_tx, &mut last_flush);
            spilled = true;
            let spill_path = open_spill_log(session_log_dir, safe_call_id)?;
            let mut file = File::create(&spill_path).map_err(|err| {
                format!("failed to create spill log {}: {err}", spill_path.display())
            })?;
            let _ = file.write_all(&raw_all_before_spill);
            raw_all_before_spill.clear();
            spill_file = Some((spill_path, file));
        }
    }

    if exit_code.is_none() {
        exit_code = child.try_wait().ok().flatten().map(|s| s.exit_code() as i32);
    }
    drop(pair.master);
    if !timed_out && !cancelled && !interrupted_by_steer && !terminated_by_user {
        let _ = reader_handle.join();
    }

    let final_exit = exit_code.unwrap_or(if timed_out { 124 } else { 130 });
    let status_trailer = if timed_out {
        format!(
            "\n[timed out after {}s; exit code: {final_exit}]",
            timeout.as_secs()
        )
    } else if interrupted_by_steer {
        format!("\n[interrupted by user steering; exit code: {final_exit}]")
    } else if terminated_by_user {
        format!("\n[worker terminated by user; exit code: {final_exit}]")
    } else if cancelled {
        format!("\n[cancelled; exit code: {final_exit}]")
    } else {
        format!("\n[exit code: {final_exit}]")
    };

    let (content, spill_log_path) = if spilled {
        let (path, mut file) = spill_file.expect("spill file opened when spilled");
        let _ = file.flush();
        let path_str = path.to_string_lossy().into_owned();
        let omitted = total_sanitized_bytes.saturating_sub(head_emitted.len() + tail_ring.len());
        let footer = format!(
            "\n[... {omitted} bytes omitted, full log at {path_str} ...]\n{tail_ring}{status_trailer}"
        );
        if let Some(tx) = &hooks.append_tx {
            let _ = tx.blocking_send(AppendChunk {
                text: footer.clone(),
                flush_prefill: false,
            });
        }
        (format!("{head_emitted}{footer}"), Some(path_str))
    } else {
        let final_chunk = format!("{pending_flush}{status_trailer}");
        if let Some(tx) = &hooks.append_tx {
            let _ = tx.blocking_send(AppendChunk {
                text: final_chunk.clone(),
                flush_prefill: false,
            });
        }
        (format!("{head_emitted}{final_chunk}"), None)
    };

    Ok(PtyRunOutput {
        content,
        exit_code: final_exit,
        timed_out,
        cancelled,
        interrupted_by_steer,
        terminated_by_user,
        spill_log_path,
    })
}

fn open_spill_log(session_log_dir: &Path, safe_call_id: &str) -> Result<PathBuf, String> {
    fs::create_dir_all(session_log_dir).map_err(|err| {
        format!(
            "failed to create session log directory {}: {err}",
            session_log_dir.display()
        )
    })?;
    let seq = ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed);
    Ok(session_log_dir.join(format!("{safe_call_id}-{seq}.log")))
}

fn sanitize_filename(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    if cleaned.is_empty() {
        "call".to_owned()
    } else {
        cleaned
    }
}

fn append_tail_bounded(tail: &mut String, addition: &str, limit: usize) {
    tail.push_str(addition);
    if tail.len() > limit {
        let excess = tail.len() - limit;
        let cut = ceil_char_boundary(tail, excess);
        tail.drain(..cut);
    }
}

/// Strips ANSI CSI/OSC/ESC control sequences and normalizes CRLF line endings.
pub fn strip_ansi(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == 0x1b {
            i += 1;
            if i >= bytes.len() {
                break;
            }
            match bytes[i] {
                b'[' => {
                    i += 1;
                    while i < bytes.len() && !(0x40..=0x7e).contains(&bytes[i]) {
                        i += 1;
                    }
                    if i < bytes.len() {
                        i += 1;
                    }
                }
                b']' => {
                    i += 1;
                    while i < bytes.len() {
                        if bytes[i] == 0x07 {
                            i += 1;
                            break;
                        }
                        if bytes[i] == 0x1b && i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
                            i += 2;
                            break;
                        }
                        i += 1;
                    }
                }
                b'(' | b')' | b'*' | b'+' => {
                    i = (i + 2).min(bytes.len());
                }
                _ => {
                    i += 1;
                }
            }
        } else if bytes[i] == b'\r' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i += 1;
            } else {
                out.push(b'\n');
                i += 1;
            }
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Returns at most `max_chars` leading characters of `text`, marking a clip with `…`.
fn clip_chars(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let mut indices = text.char_indices();
    let keep = max_chars - 1;
    let Some((keep_end, _)) = indices.nth(keep) else {
        return text.to_owned();
    };
    if indices.next().is_some() {
        let mut clipped = String::with_capacity(keep_end + '…'.len_utf8());
        clipped.push_str(&text[..keep_end]);
        clipped.push('…');
        return clipped;
    }
    text.to_owned()
}

/// Match text of one `grep` result line: the matched line with its terminator and trailing
/// whitespace removed, clipped at [`GREP_MAX_LINE_CHARS`].
fn grep_line_text(bytes: &[u8]) -> String {
    let raw = String::from_utf8_lossy(bytes);
    let line = raw.trim_end_matches(['\n', '\r']).trim_end();
    clip_chars(line, GREP_MAX_LINE_CHARS)
}

/// Repository-relative display path of a `grep` match, using `/` separators.
fn grep_display_path(rel: &Path) -> String {
    rel.to_string_lossy().replace('\\', "/")
}

/// Builds the `glob` parameter's include/exclude filter rooted at `root`, or `None` when the
/// call specified no globs.
fn grep_overrides(
    root: &Path,
    globs: Option<&[String]>,
) -> Result<Option<ignore::overrides::Override>, String> {
    let Some(globs) = globs.filter(|globs| !globs.is_empty()) else {
        return Ok(None);
    };
    let mut builder = ignore::overrides::OverrideBuilder::new(root);
    for glob in globs {
        builder
            .add(glob)
            .map_err(|err| format!("invalid glob {glob:?}: {err}"))?;
    }
    builder
        .build()
        .map(Some)
        .map_err(|err| format!("invalid glob set: {err}"))
}

/// Cancellation signals polled by blocking `grep` and `search_code` walks and file scans.
#[derive(Clone)]
struct GrepCancel {
    cancel_rx: Option<tokio::sync::watch::Receiver<bool>>,
    worker_terminate: Option<(tokio::sync::watch::Receiver<u64>, u64)>,
}

impl GrepCancel {
    fn is_cancelled(&self) -> bool {
        if self.cancel_rx.as_ref().is_some_and(|rx| *rx.borrow()) {
            return true;
        }
        if let Some((rx, baseline)) = self.worker_terminate.as_ref()
            && *rx.borrow() > *baseline
        {
            return true;
        }
        false
    }
}

/// Evaluates whether a repository-relative file path is allowed by a root-anchored glob set.
fn glob_allows_file(overrides: Option<&ignore::overrides::Override>, repo_rel: &Path) -> bool {
    let Some(overrides) = overrides else {
        return true;
    };
    match overrides.matched(repo_rel, false) {
        ignore::Match::Ignore(_) => false,
        ignore::Match::Whitelist(_) => true,
        ignore::Match::None => overrides.num_whitelists() == 0,
    }
}

/// Reader wrapper that polls `GrepCancel` before each underlying read so long scans with no
/// matching lines stop promptly after cancellation.
struct CancellableReader<'a, R> {
    inner: R,
    cancel: &'a GrepCancel,
}

impl<R: std::io::Read> std::io::Read for CancellableReader<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.cancel.is_cancelled() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "grep search cancelled",
            ));
        }
        self.inner.read(buf)
    }
}

/// Streams repository-relative paths of the files under `root` that the ignore files,
/// hidden-file rules, Git metadata restriction, and repository-relative `overrides` leave visible.
/// Always evaluates repository ignore files through the shared workspace-confined
/// `OverlayIgnoreEvaluator` so symlinks outside the workspace are never read and overlay edits
/// (upper replacements, whiteouts, opaque directories, and `.git/info/exclude`) apply consistently.
fn build_grep_lower_walker(
    root: &Path,
    ignore_base: &Path,
    rel_base: &Path,
    overrides: Option<ignore::overrides::Override>,
    overlay_ignore: Arc<OverlayIgnoreEvaluator>,
    cancel: GrepCancel,
) -> impl Iterator<Item = (PathBuf, PathBuf)> {
    let filter_root = root.to_path_buf();
    let filter_ignore_base = ignore_base.to_path_buf();
    let filter_base = rel_base.to_path_buf();
    let filter_overrides = overrides.clone();
    let mut builder = ignore::WalkBuilder::new(root);
    builder
        .hidden(true)
        .parents(false)
        .git_ignore(false)
        .git_global(false)
        .git_exclude(false)
        .ignore(false)
        .follow_links(false)
        .sort_by_file_path(|a, b| a.cmp(b))
        .threads(1)
        .filter_entry(move |entry| {
            if cancel.is_cancelled() {
                return false;
            }
            let Ok(rel) = entry.path().strip_prefix(&filter_root) else {
                return true;
            };
            if rel.as_os_str().is_empty() {
                return true;
            }
            let repo_rel = filter_base.join(rel);
            let ignore_rel = filter_ignore_base.join(rel);
            if path_has_git_segment(&repo_rel) || path_has_git_segment(&ignore_rel) {
                return false;
            }
            let is_dir = entry.file_type().is_some_and(|ft| ft.is_dir());
            if is_dir
                && let Some(ov) = filter_overrides.as_ref()
                && matches!(ov.matched(&repo_rel, true), ignore::Match::Ignore(_))
            {
                return false;
            }
            if is_dir && overlay_ignore.lower_dir_hidden_by_upper(&ignore_rel) {
                return false;
            }
            match overlay_ignore.is_ignored_checked(
                &ignore_rel,
                is_dir,
                IgnoreLoadBudget::cancel_only(&cancel),
            ) {
                Ok(ignored) => !ignored,
                Err(_) => false,
            }
        });
    let root = root.to_path_buf();
    let ignore_base = ignore_base.to_path_buf();
    let rel_base = rel_base.to_path_buf();
    builder.build().filter_map(move |entry| {
        let entry = entry.ok()?;
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            return None;
        }
        let rel = entry.path().strip_prefix(&root).ok()?;
        if rel.as_os_str().is_empty() {
            return None;
        }
        let display_rel = rel_base.join(rel);
        let walk_rel = ignore_base.join(rel);
        if path_has_git_segment(&display_rel)
            || path_has_git_segment(&walk_rel)
            || !glob_allows_file(overrides.as_ref(), &display_rel)
        {
            return None;
        }
        Some((display_rel, walk_rel))
    })
}

/// Cooperative deadline and cancellation budget passed through ignore-file loading and parsing.
#[derive(Clone, Copy)]
struct IgnoreLoadBudget<'a> {
    deadline_at: Option<Instant>,
    cancel: Option<&'a GrepCancel>,
    caller_timed_out: Option<&'a AtomicBool>,
}

impl<'a> IgnoreLoadBudget<'a> {
    #[cfg(test)]
    fn none() -> Self {
        Self {
            deadline_at: None,
            cancel: None,
            caller_timed_out: None,
        }
    }

    fn cancel_only(cancel: &'a GrepCancel) -> Self {
        Self {
            deadline_at: None,
            cancel: Some(cancel),
            caller_timed_out: None,
        }
    }

    fn search(
        deadline_at: Instant,
        cancel: &'a GrepCancel,
        caller_timed_out: &'a AtomicBool,
    ) -> Self {
        Self {
            deadline_at: Some(deadline_at),
            cancel: Some(cancel),
            caller_timed_out: Some(caller_timed_out),
        }
    }

    fn check(&self) -> Result<(), ScanAbort> {
        if self.cancel.is_some_and(GrepCancel::is_cancelled) {
            return Err(ScanAbort::Cancelled);
        }
        if self
            .caller_timed_out
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
            || self.deadline_at.is_some_and(|dl| Instant::now() >= dl)
        {
            return Err(ScanAbort::TimedOut);
        }
        Ok(())
    }
}

/// Maximum byte length of a single pattern line read from a repository ignore file.
const MAX_IGNORE_FILE_LINE_BYTES: usize = 64 * 1024;

/// Resolves a repository-supplied ignore file (`rel_path`, such as `.gitignore`, `sub/.ignore`,
/// or `.git/info/exclude`) strictly within the workspace boundary (`canon_root` and optional
/// `canon_upper`), honoring overlay replacements, whiteouts, opaque directories, and symlink
/// confinement so ignore files can never read outside the workspace.
fn resolve_confined_ignore_file(
    canon_root: &Path,
    canon_upper: Option<&Path>,
    root_is_opaque: bool,
    dir_opaque: bool,
    rel_path: &Path,
    allow_git_internals: bool,
) -> Option<PathBuf> {
    if let Some(upper) = canon_upper {
        if !allow_git_internals
            && fs::symlink_metadata(upper.join(rel_path)).is_err()
            && (dir_opaque || fs::symlink_metadata(canon_root.join(rel_path)).is_err())
        {
            return None;
        }
        let info = resolve_overlay_read_path_canonical_inner(
            canon_root,
            upper,
            rel_path,
            root_is_opaque,
            false,
            allow_git_internals,
        )
        .ok()?;
        let canon = fs::canonicalize(&info.path).ok()?;
        if !canon.is_file() {
            return None;
        }
        let within_lower = canon
            .strip_prefix(canon_root)
            .is_ok_and(|sub| allow_git_internals || !path_has_git_segment(sub));
        let within_upper = canon
            .strip_prefix(upper)
            .is_ok_and(|sub| allow_git_internals || !path_has_git_segment(sub));
        return (within_lower || within_upper).then_some(canon);
    }

    let lower_path = canon_root.join(rel_path);
    fs::symlink_metadata(&lower_path).ok()?;
    let (_, resolved) = resolve_target_path(canon_root, rel_path).ok()?;
    let canon = fs::canonicalize(&resolved).ok()?;
    if !canon.is_file() {
        return None;
    }
    let within_lower = canon
        .strip_prefix(canon_root)
        .is_ok_and(|sub| allow_git_internals || !path_has_git_segment(sub));
    within_lower.then_some(canon)
}

/// Streams a workspace-confined ignore file into `builder` in bounded chunks while polling
/// `budget` between chunks and during line parsing so large ignore files stop cooperatively.
fn add_ignore_file_lines_budgeted(
    builder: &mut ignore::gitignore::GitignoreBuilder,
    path: &Path,
    budget: IgnoreLoadBudget<'_>,
) -> Result<(), ScanAbort> {
    budget.check()?;
    let Ok(mut file) = File::open(path) else {
        return Ok(());
    };
    let Ok(meta) = file.metadata() else {
        return Ok(());
    };
    if !meta.is_file() {
        return Ok(());
    }

    let mut chunk = [0u8; 64 * 1024];
    let mut pending: Vec<u8> = Vec::new();
    let mut skip_oversized_line = false;
    let mut line_idx = 0usize;

    let mut feed_line = |raw_bytes: &[u8], line_idx: &mut usize| -> Result<(), ScanAbort> {
        if (*line_idx & 63) == 0 {
            budget.check()?;
        }
        let trimmed = raw_bytes.strip_suffix(b"\r").unwrap_or(raw_bytes);
        let text = String::from_utf8_lossy(trimmed);
        let line = if *line_idx == 0 {
            text.trim_start_matches('\u{feff}')
        } else {
            text.as_ref()
        };
        let _ = builder.add_line(None, line);
        *line_idx += 1;
        Ok(())
    };

    loop {
        budget.check()?;
        let n = match file.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => return Ok(()),
        };
        let mut start = 0usize;
        while let Some(rel_nl) = chunk[start..n].iter().position(|&b| b == b'\n') {
            let nl_pos = start + rel_nl;
            if skip_oversized_line {
                skip_oversized_line = false;
                pending.clear();
                line_idx += 1;
            } else if pending.is_empty() {
                feed_line(&chunk[start..nl_pos], &mut line_idx)?;
            } else {
                let seg = &chunk[start..nl_pos];
                if pending.len().saturating_add(seg.len()) <= MAX_IGNORE_FILE_LINE_BYTES {
                    pending.extend_from_slice(seg);
                    feed_line(&pending, &mut line_idx)?;
                } else {
                    line_idx += 1;
                }
                pending.clear();
            }
            start = nl_pos + 1;
        }
        if start < n && !skip_oversized_line {
            let tail = &chunk[start..n];
            if pending.len().saturating_add(tail.len()) > MAX_IGNORE_FILE_LINE_BYTES {
                pending.clear();
                skip_oversized_line = true;
            } else {
                pending.extend_from_slice(tail);
            }
        }
    }
    if !skip_oversized_line && !pending.is_empty() {
        feed_line(&pending, &mut line_idx)?;
    }
    budget.check()
}

/// Loads a single visible ignore file (`file_name`, such as `.ignore`, `.gitignore`, or
/// `.git/info/exclude`) for `rel_dir` strictly within the workspace boundary, honoring overlay
/// replacements, whiteouts, and opaque directories. Returns `Ok(None)` when no non-empty rule
/// file is visible.
#[allow(clippy::too_many_arguments)]
fn load_confined_ignore_file(
    canon_root: &Path,
    canon_upper: Option<&Path>,
    root_is_opaque: bool,
    rel_dir: &Path,
    dir_opaque: bool,
    file_name: &str,
    allow_git_internals: bool,
    budget: IgnoreLoadBudget<'_>,
) -> Result<Option<ignore::gitignore::Gitignore>, ScanAbort> {
    budget.check()?;
    let rel_file = if rel_dir.as_os_str().is_empty() {
        PathBuf::from(file_name)
    } else {
        rel_dir.join(file_name)
    };
    let Some(path) = resolve_confined_ignore_file(
        canon_root,
        canon_upper,
        root_is_opaque,
        dir_opaque,
        &rel_file,
        allow_git_internals,
    ) else {
        return Ok(None);
    };
    let base_dir = if rel_dir.as_os_str().is_empty() {
        canon_root.to_path_buf()
    } else {
        canon_root.join(rel_dir)
    };
    let mut builder = ignore::gitignore::GitignoreBuilder::new(&base_dir);
    add_ignore_file_lines_budgeted(&mut builder, &path, budget)?;
    budget.check()?;
    let built = builder
        .build()
        .unwrap_or_else(|_| ignore::gitignore::Gitignore::empty());
    budget.check()?;
    Ok((!built.is_empty()).then_some(built))
}

/// One non-empty `.ignore` or `.gitignore` matcher anchored at `rel_dir`.
#[derive(Clone)]
struct DirRuleLayer {
    rel_dir: PathBuf,
    matcher: Arc<ignore::gitignore::Gitignore>,
}

/// Cached per-directory ignore state storing propagated overlay opacity, the directory's own
/// traversal decision (`dir_ignored`), and precomputed deepest-first chains of non-empty `.ignore`
/// and `.gitignore` layers. Separating `.ignore` from `.gitignore` preserves ripgrep's rule-file
/// precedence (`.ignore` > `.gitignore` > `.git/info/exclude` > global gitignore), while caching
/// the chains and `dir_ignored` allows sibling lookups to match only the entry itself in O(1)
/// mutex acquisitions without quadratic parent re-matching.
struct CachedDirState {
    opaque: bool,
    dir_ignored: bool,
    ignore_chain: Vec<DirRuleLayer>,
    gitignore_chain: Vec<DirRuleLayer>,
}

/// Shared workspace-confined ignore evaluator reused across lower and upper workspace walks so
/// both `grep` and `search_code` agree on visible `.ignore`, `.gitignore`, `.git/info/exclude`,
/// and global ignore rules with ripgrep precedence without reading outside the workspace or
/// blocking past deadlines.
struct OverlayIgnoreEvaluator {
    repo_root: PathBuf,
    upper_repo_root: Option<PathBuf>,
    root_is_opaque: bool,
    global_ignore: ignore::gitignore::Gitignore,
    git_exclude: ignore::gitignore::Gitignore,
    root_state: Arc<CachedDirState>,
    dir_cache: Mutex<HashMap<PathBuf, Arc<CachedDirState>>>,
}

impl OverlayIgnoreEvaluator {
    fn new(
        repo_root: &Path,
        upper_repo_root: Option<&Path>,
        root_is_opaque: bool,
        budget: IgnoreLoadBudget<'_>,
    ) -> Result<Self, ScanAbort> {
        budget.check()?;
        let canon_root =
            fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
        let canon_upper = upper_repo_root
            .map(|u| fs::canonicalize(u).unwrap_or_else(|_| u.to_path_buf()));
        let (global_ignore, _) = ignore::gitignore::Gitignore::global();
        budget.check()?;
        let git_exclude = load_confined_ignore_file(
            &canon_root,
            canon_upper.as_deref(),
            root_is_opaque,
            Path::new(""),
            root_is_opaque,
            ".git/info/exclude",
            true,
            budget,
        )?
        .unwrap_or_else(ignore::gitignore::Gitignore::empty);
        let root_dot_ignore = load_confined_ignore_file(
            &canon_root,
            canon_upper.as_deref(),
            root_is_opaque,
            Path::new(""),
            root_is_opaque,
            ".ignore",
            false,
            budget,
        )?;
        let root_dot_gitignore = load_confined_ignore_file(
            &canon_root,
            canon_upper.as_deref(),
            root_is_opaque,
            Path::new(""),
            root_is_opaque,
            ".gitignore",
            false,
            budget,
        )?;
        let mut ignore_chain = Vec::new();
        if let Some(matcher) = root_dot_ignore {
            ignore_chain.push(DirRuleLayer {
                rel_dir: PathBuf::new(),
                matcher: Arc::new(matcher),
            });
        }
        let mut gitignore_chain = Vec::new();
        if let Some(matcher) = root_dot_gitignore {
            gitignore_chain.push(DirRuleLayer {
                rel_dir: PathBuf::new(),
                matcher: Arc::new(matcher),
            });
        }
        let root_state = Arc::new(CachedDirState {
            opaque: root_is_opaque,
            dir_ignored: false,
            ignore_chain,
            gitignore_chain,
        });
        Ok(Self {
            repo_root: canon_root,
            upper_repo_root: canon_upper,
            root_is_opaque,
            global_ignore,
            git_exclude,
            root_state,
            dir_cache: Mutex::new(HashMap::new()),
        })
    }

    #[cfg(test)]
    fn with_ignores(
        repo_root: &Path,
        upper_repo_root: Option<&Path>,
        root_is_opaque: bool,
        global_ignore: ignore::gitignore::Gitignore,
        root_gitignore: ignore::gitignore::Gitignore,
    ) -> Self {
        let canon_root =
            fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
        let canon_upper = upper_repo_root
            .map(|u| fs::canonicalize(u).unwrap_or_else(|_| u.to_path_buf()));
        let mut gitignore_chain = Vec::new();
        if !root_gitignore.is_empty() {
            gitignore_chain.push(DirRuleLayer {
                rel_dir: PathBuf::new(),
                matcher: Arc::new(root_gitignore),
            });
        }
        let root_state = Arc::new(CachedDirState {
            opaque: root_is_opaque,
            dir_ignored: false,
            ignore_chain: Vec::new(),
            gitignore_chain,
        });
        Self {
            repo_root: canon_root,
            upper_repo_root: canon_upper,
            root_is_opaque,
            global_ignore,
            git_exclude: ignore::gitignore::Gitignore::empty(),
            root_state,
            dir_cache: Mutex::new(HashMap::new()),
        }
    }

    /// Evaluates `repo_rel` against `parent_state`'s precomputed deepest-first `.ignore` and
    /// `.gitignore` chains, followed by `.git/info/exclude` and global gitignore, matching
    /// ripgrep's rule-file precedence (`m_ignore.or(m_gi).or(m_gi_exclude).or(m_global)`).
    /// Because `parent_state.dir_ignored` already reflects every ancestor directory, each layer
    /// evaluates only `repo_rel` itself (`matched`) rather than re-walking ancestor components.
    fn match_entry_against_state(
        &self,
        parent_state: &CachedDirState,
        repo_rel: &Path,
        is_dir: bool,
    ) -> bool {
        if parent_state.dir_ignored {
            return true;
        }
        for layer in &parent_state.ignore_chain {
            let sub_rel = if layer.rel_dir.as_os_str().is_empty() {
                repo_rel
            } else {
                repo_rel.strip_prefix(&layer.rel_dir).unwrap_or(repo_rel)
            };
            match layer.matcher.matched(sub_rel, is_dir) {
                ignore::Match::Ignore(_) => return true,
                ignore::Match::Whitelist(_) => return false,
                ignore::Match::None => {}
            }
        }
        for layer in &parent_state.gitignore_chain {
            let sub_rel = if layer.rel_dir.as_os_str().is_empty() {
                repo_rel
            } else {
                repo_rel.strip_prefix(&layer.rel_dir).unwrap_or(repo_rel)
            };
            match layer.matcher.matched(sub_rel, is_dir) {
                ignore::Match::Ignore(_) => return true,
                ignore::Match::Whitelist(_) => return false,
                ignore::Match::None => {}
            }
        }
        match self.git_exclude.matched(repo_rel, is_dir) {
            ignore::Match::Ignore(_) => return true,
            ignore::Match::Whitelist(_) => return false,
            ignore::Match::None => {}
        }
        matches!(
            self.global_ignore.matched(repo_rel, is_dir),
            ignore::Match::Ignore(_)
        )
    }

    fn get_or_load_dir(
        &self,
        rel_dir: &Path,
        budget: IgnoreLoadBudget<'_>,
    ) -> Result<Arc<CachedDirState>, ScanAbort> {
        if rel_dir.as_os_str().is_empty() {
            return Ok(Arc::clone(&self.root_state));
        }
        let (missing, mut base_state) = {
            let cache = self.dir_cache.lock().unwrap();
            if let Some(hit) = cache.get(rel_dir) {
                return Ok(Arc::clone(hit));
            }
            let mut missing = Vec::new();
            let mut cursor = rel_dir;
            let base = loop {
                if cursor.as_os_str().is_empty() {
                    break Arc::clone(&self.root_state);
                }
                if let Some(hit) = cache.get(cursor) {
                    break Arc::clone(hit);
                }
                missing.push(cursor.to_path_buf());
                cursor = cursor.parent().unwrap_or_else(|| Path::new(""));
            };
            (missing, base)
        };

        for dir in missing.into_iter().rev() {
            budget.check()?;
            let dir_opaque = base_state.opaque
                || self
                    .upper_repo_root
                    .as_deref()
                    .is_some_and(|u| is_overlay_opaque_directory(&u.join(&dir)));
            let dir_ignored = base_state.dir_ignored
                || self.match_entry_against_state(&base_state, &dir, true);
            let (ignore_chain, gitignore_chain) = if dir_ignored {
                (Vec::new(), Vec::new())
            } else {
                let dot_ignore = load_confined_ignore_file(
                    &self.repo_root,
                    self.upper_repo_root.as_deref(),
                    self.root_is_opaque,
                    &dir,
                    dir_opaque,
                    ".ignore",
                    false,
                    budget,
                )?;
                let dot_gitignore = load_confined_ignore_file(
                    &self.repo_root,
                    self.upper_repo_root.as_deref(),
                    self.root_is_opaque,
                    &dir,
                    dir_opaque,
                    ".gitignore",
                    false,
                    budget,
                )?;
                let mut next_ignore = Vec::with_capacity(
                    base_state.ignore_chain.len() + usize::from(dot_ignore.is_some()),
                );
                if let Some(matcher) = dot_ignore {
                    next_ignore.push(DirRuleLayer {
                        rel_dir: dir.clone(),
                        matcher: Arc::new(matcher),
                    });
                }
                next_ignore.extend(base_state.ignore_chain.iter().cloned());

                let mut next_gitignore = Vec::with_capacity(
                    base_state.gitignore_chain.len() + usize::from(dot_gitignore.is_some()),
                );
                if let Some(matcher) = dot_gitignore {
                    next_gitignore.push(DirRuleLayer {
                        rel_dir: dir.clone(),
                        matcher: Arc::new(matcher),
                    });
                }
                next_gitignore.extend(base_state.gitignore_chain.iter().cloned());
                (next_ignore, next_gitignore)
            };

            let built = Arc::new(CachedDirState {
                opaque: dir_opaque,
                dir_ignored,
                ignore_chain,
                gitignore_chain,
            });
            let mut cache = self.dir_cache.lock().unwrap();
            base_state = Arc::clone(cache.entry(dir).or_insert(built));
        }

        Ok(base_state)
    }

    /// Evaluates whether `repo_rel` is ignored by visible `.ignore`, `.gitignore`,
    /// `.git/info/exclude`, or global gitignore (`core.excludesFile`) rules, polling `budget`
    /// cooperatively without holding `dir_cache` during I/O.
    fn is_ignored_checked(
        &self,
        repo_rel: &Path,
        is_dir: bool,
        budget: IgnoreLoadBudget<'_>,
    ) -> Result<bool, ScanAbort> {
        budget.check()?;
        if is_dir && let Some(cached) = self.dir_cache.lock().unwrap().get(repo_rel) {
            return Ok(cached.dir_ignored);
        }
        let parent_dir = repo_rel.parent().unwrap_or_else(|| Path::new(""));
        let parent_state = self.get_or_load_dir(parent_dir, budget)?;
        Ok(self.match_entry_against_state(&parent_state, repo_rel, is_dir))
    }

    #[cfg(test)]
    fn is_ignored(&self, repo_rel: &Path, is_dir: bool) -> bool {
        self.is_ignored_checked(repo_rel, is_dir, IgnoreLoadBudget::none())
            .unwrap_or(false)
    }

    /// Returns `true` when an upper-layer whiteout, opaque directory, or non-directory completely
    /// hides the lower-layer directory at `repo_rel` and its entire subtree.
    fn lower_dir_hidden_by_upper(&self, repo_rel: &Path) -> bool {
        let Some(upper_root) = self.upper_repo_root.as_deref() else {
            return false;
        };
        let upper_path = upper_root.join(repo_rel);
        match fs::symlink_metadata(&upper_path) {
            Ok(meta) => {
                is_overlay_whiteout_metadata(&meta)
                    || !meta.is_dir()
                    || is_overlay_opaque_directory(&upper_path)
            }
            Err(_) => false,
        }
    }
}

/// Resolved repository search target shared by `grep` and `search_code`.
struct ResolvedSearchTarget {
    canon_root: PathBuf,
    canon_upper_root: Option<PathBuf>,
    upper_for_resolve: Option<PathBuf>,
    root_is_opaque: bool,
    /// Requested repository-relative path (display prefix; empty for repository root).
    rel_root: PathBuf,
    /// Canonical repository-relative path to walk when searching a directory (differs from
    /// `rel_root` when `rel_root` is an overlay symlink pointing to another in-repo directory).
    walk_rel: PathBuf,
    /// Whether an opaque upper directory hides the lower layer at `walk_rel`.
    opaque_ancestor: bool,
    /// Physical file path to scan when the resolved target is a single file.
    single_file: Option<PathBuf>,
}

/// Resolves an explicit `path` argument for workspace search tools (`grep` and `search_code`).
/// In writable overlays, resolves lexically against the visible overlay view before following
/// lower-tree symlinks so upper regular files shadow lower symlinks and upper directory aliases
/// walk both layers of their resolved target while preserving the requested display prefix.
fn resolve_workspace_search_target(
    repo_root: &Path,
    overlay: Option<&OverlayMountSpec>,
    raw_path: &str,
    tool_name: &str,
) -> Result<ResolvedSearchTarget, String> {
    let target = Path::new(raw_path);
    let active_overlay = overlay.filter(|ov| !ov.read_only);
    let canon_root = fs::canonicalize(repo_root)
        .map_err(|err| format!("failed to resolve repository root: {err}"))?;
    let canon_upper_root = active_overlay.and_then(|ov| fs::canonicalize(&ov.upper_dir).ok());
    let upper_for_resolve = canon_upper_root
        .clone()
        .or_else(|| active_overlay.map(|ov| ov.upper_dir.clone()));
    let root_is_opaque = upper_for_resolve
        .as_deref()
        .is_some_and(is_overlay_opaque_directory);

    if let Some(upper_dir) = upper_for_resolve.as_deref() {
        let lexical_target = if target.is_absolute() {
            target
                .strip_prefix(&canon_root)
                .or_else(|_| target.strip_prefix(repo_root))
                .map_err(|_| {
                    format!(
                        "path {raw_path:?} is outside the repository workspace or inside .git/; {tool_name} searches only repository files"
                    )
                })?
                .to_path_buf()
        } else {
            target.to_path_buf()
        };
        let mut has_parent_dir = false;
        let mut clean_no_parent = PathBuf::new();
        for comp in lexical_target.components() {
            match comp {
                std::path::Component::CurDir => {}
                std::path::Component::Normal(seg) => {
                    if !has_parent_dir {
                        clean_no_parent.push(seg);
                    }
                }
                std::path::Component::ParentDir => {
                    has_parent_dir = true;
                }
                std::path::Component::RootDir | std::path::Component::Prefix(_) => {
                    return Err(format!(
                        "path {raw_path:?} is outside the repository workspace or inside .git/; {tool_name} searches only repository files"
                    ));
                }
            }
        }
        if path_has_git_segment(&lexical_target) {
            return Err(format!(
                "path {raw_path:?} is outside the repository workspace or inside .git/; {tool_name} searches only repository files"
            ));
        }
        if !has_parent_dir && clean_no_parent.as_os_str().is_empty() {
            return Ok(ResolvedSearchTarget {
                canon_root,
                canon_upper_root,
                upper_for_resolve,
                root_is_opaque,
                rel_root: PathBuf::new(),
                walk_rel: PathBuf::new(),
                opaque_ancestor: root_is_opaque,
                single_file: None,
            });
        }
        let resolved_info = match resolve_overlay_read_path_canonical_inner(
            &canon_root,
            upper_dir,
            &lexical_target,
            root_is_opaque,
            false,
            false,
        ) {
            Ok(info) => {
                let canon_info =
                    fs::canonicalize(&info.path).unwrap_or_else(|_| info.path.clone());
                let within_lower = canon_info
                    .strip_prefix(&canon_root)
                    .is_ok_and(|sub| !path_has_git_segment(sub));
                let within_upper = canon_upper_root.as_deref().is_some_and(|upper_root| {
                    canon_info
                        .strip_prefix(upper_root)
                        .is_ok_and(|sub| !path_has_git_segment(sub))
                });
                if !within_lower && !within_upper {
                    return Err(format!(
                        "path {raw_path:?} is outside the repository workspace or inside .git/; {tool_name} searches only repository files"
                    ));
                }
                info
            }
            Err(err) => {
                if err.kind() == std::io::ErrorKind::NotFound {
                    return Err(format!(
                        "path {raw_path:?} does not exist inside the repository workspace"
                    ));
                }
                if err.kind() == std::io::ErrorKind::PermissionDenied {
                    return Err(format!(
                        "path {raw_path:?} cannot be searched: {err} (outside the repository workspace or inside .git/)"
                    ));
                }
                return Err(format!("path {raw_path:?} cannot be searched: {err}"));
            }
        };

        let display_rel = if has_parent_dir {
            resolved_info.rel_path.clone()
        } else {
            clean_no_parent
        };
        let walk_rel = resolved_info.rel_path;

        if resolved_info.path.is_file() {
            return Ok(ResolvedSearchTarget {
                canon_root,
                canon_upper_root,
                upper_for_resolve,
                root_is_opaque,
                rel_root: display_rel,
                walk_rel,
                opaque_ancestor: resolved_info.opaque_ancestor,
                single_file: Some(resolved_info.path),
            });
        }
        if resolved_info.followed_symlink && !resolved_info.path.exists() {
            return Err(format!(
                "path {raw_path:?} does not exist inside the repository workspace"
            ));
        }
        let opaque_ancestor = resolved_info.opaque_ancestor;
        let lower_exists = !opaque_ancestor && canon_root.join(&walk_rel).is_dir();
        let upper_exists = upper_dir.join(&walk_rel).is_dir();
        if !lower_exists && !upper_exists {
            return Err(format!(
                "path {raw_path:?} does not exist inside the repository workspace"
            ));
        }
        return Ok(ResolvedSearchTarget {
            canon_root,
            canon_upper_root,
            upper_for_resolve,
            root_is_opaque,
            rel_root: display_rel,
            walk_rel,
            opaque_ancestor,
            single_file: None,
        });
    }

    let (_, resolved) = resolve_target_path(repo_root, target)
        .map_err(|err| format!("failed to resolve {raw_path}: {err}"))?;
    if !is_within_repo(repo_root, target).unwrap_or(false) {
        return Err(format!(
            "path {raw_path:?} is outside the repository workspace or inside .git/; {tool_name} searches only repository files"
        ));
    }
    let rel_root = resolved
        .strip_prefix(&canon_root)
        .map_err(|_| format!("path {raw_path:?} is outside the repository workspace"))?
        .to_path_buf();
    if resolved.is_file() {
        Ok(ResolvedSearchTarget {
            canon_root,
            canon_upper_root: None,
            upper_for_resolve: None,
            root_is_opaque: false,
            rel_root: rel_root.clone(),
            walk_rel: rel_root,
            opaque_ancestor: false,
            single_file: Some(resolved),
        })
    } else if resolved.is_dir() {
        Ok(ResolvedSearchTarget {
            canon_root,
            canon_upper_root: None,
            upper_for_resolve: None,
            root_is_opaque: false,
            rel_root: rel_root.clone(),
            walk_rel: rel_root,
            opaque_ancestor: false,
            single_file: None,
        })
    } else {
        Err(format!(
            "path {raw_path:?} does not exist inside the repository workspace"
        ))
    }
}

/// Resolves a candidate file at repository-relative `walk_file_rel` through the active writable
/// overlay (enforcing symlink containment and `.git/` rejection) or directly in `canon_root`.
fn resolve_candidate_file_for_search(
    canon_root: &Path,
    canon_upper_root: Option<&Path>,
    upper_for_resolve: Option<&Path>,
    root_is_opaque: bool,
    walk_file_rel: &Path,
    lower_is_canonical_no_symlinks: bool,
) -> Result<PathBuf, String> {
    let (read_path, followed_symlink) = match upper_for_resolve {
        Some(upper_dir) => match resolve_overlay_read_path_canonical_inner(
            canon_root,
            upper_dir,
            walk_file_rel,
            root_is_opaque,
            lower_is_canonical_no_symlinks,
            false,
        ) {
            Ok(info) => (info.path, info.followed_symlink),
            Err(err) => {
                return Err(format!(
                    "failed to resolve {}: {err}",
                    grep_display_path(walk_file_rel)
                ));
            }
        },
        None => (canon_root.join(walk_file_rel), false),
    };
    if followed_symlink {
        let canon = fs::canonicalize(&read_path).map_err(|err| {
            format!(
                "failed to read {}: {err}",
                grep_display_path(walk_file_rel)
            )
        })?;
        let within_lower = canon
            .strip_prefix(canon_root)
            .is_ok_and(|sub| !path_has_git_segment(sub));
        let within_upper = canon_upper_root.is_some_and(|upper_root| {
            canon
                .strip_prefix(upper_root)
                .is_ok_and(|sub| !path_has_git_segment(sub))
        });
        if !within_lower && !within_upper {
            return Err(format!(
                "path {:?} resolves outside the repository workspace",
                grep_display_path(walk_file_rel)
            ));
        }
        Ok(canon)
    } else {
        Ok(read_path)
    }
}

/// Streams repository-relative paths of the files that exist in an `overlayfs` upper directory.
/// Evaluates the visible merged ignore files across both layers and prunes `.git/` independent
/// of glob rules.
fn build_grep_upper_walker(
    upper_root: &Path,
    ignore_base: &Path,
    rel_base: &Path,
    overrides: Option<ignore::overrides::Override>,
    overlay_ignore: Arc<OverlayIgnoreEvaluator>,
    cancel: GrepCancel,
) -> impl Iterator<Item = (PathBuf, PathBuf)> {
    let filter_root = upper_root.to_path_buf();
    let filter_ignore_base = ignore_base.to_path_buf();
    let filter_base = rel_base.to_path_buf();
    let filter_overrides = overrides.clone();
    let mut builder = ignore::WalkBuilder::new(upper_root);
    builder
        .hidden(true)
        .parents(false)
        .git_ignore(false)
        .git_global(false)
        .git_exclude(false)
        .ignore(false)
        .follow_links(false)
        .sort_by_file_path(|a, b| a.cmp(b))
        .threads(1)
        .filter_entry(move |entry| {
            if cancel.is_cancelled() {
                return false;
            }
            let Ok(rel) = entry.path().strip_prefix(&filter_root) else {
                return true;
            };
            if rel.as_os_str().is_empty() {
                return true;
            }
            let repo_rel = filter_base.join(rel);
            let ignore_rel = filter_ignore_base.join(rel);
            if path_has_git_segment(&repo_rel) || path_has_git_segment(&ignore_rel) {
                return false;
            }
            let is_dir = entry.file_type().is_some_and(|ft| ft.is_dir());
            if is_dir
                && let Some(ov) = filter_overrides.as_ref()
                && matches!(ov.matched(&repo_rel, true), ignore::Match::Ignore(_))
            {
                return false;
            }
            match overlay_ignore.is_ignored_checked(
                &ignore_rel,
                is_dir,
                IgnoreLoadBudget::cancel_only(&cancel),
            ) {
                Ok(ignored) => !ignored,
                Err(_) => false,
            }
        });
    let upper_root = upper_root.to_path_buf();
    let ignore_base = ignore_base.to_path_buf();
    let rel_base = rel_base.to_path_buf();
    builder.build().filter_map(move |entry| {
        let entry = entry.ok()?;
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            return None;
        }
        let rel = entry.path().strip_prefix(&upper_root).ok()?;
        if rel.as_os_str().is_empty() {
            return None;
        }
        let display_rel = rel_base.join(rel);
        let walk_rel = ignore_base.join(rel);
        if path_has_git_segment(&display_rel)
            || path_has_git_segment(&walk_rel)
            || !glob_allows_file(overrides.as_ref(), &display_rel)
        {
            return None;
        }
        Some((display_rel, walk_rel))
    })
}

/// Why a `grep` search stopped before it ran out of matches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GrepTruncation {
    /// The search reached `max_matches` and at least one further match exists.
    Matches,
    /// The formatted output reached [`GREP_MAX_OUTPUT_BYTES`].
    Bytes,
}

/// Match state shared by every file one `grep` call searches.
#[derive(Debug)]
struct GrepAccumulator {
    offset_remaining: usize,
    max_matches: usize,
    line_limit: usize,
    emitted: usize,
    skipped: usize,
    files: usize,
    bytes: usize,
    truncated: Option<GrepTruncation>,
    stop: bool,
    lines: Vec<String>,
}

/// `grep_searcher` sink appending one file's matches to the shared accumulator.
struct GrepSink<'a> {
    accumulator: &'a mut GrepAccumulator,
    cancel: &'a GrepCancel,
    display_path: String,
    counted_file: bool,
}

impl grep_searcher::Sink for GrepSink<'_> {
    type Error = std::io::Error;

    fn matched(
        &mut self,
        _searcher: &grep_searcher::Searcher,
        mat: &grep_searcher::SinkMatch<'_>,
    ) -> Result<bool, Self::Error> {
        if self.cancel.is_cancelled() {
            return Ok(false);
        }
        if self.accumulator.stop {
            return Ok(false);
        }
        // A match past the cap is what proves the search holds more than it returned, so the walk
        // stops here rather than after reading the whole tree.
        if self.accumulator.emitted >= self.accumulator.max_matches {
            self.accumulator.truncated = Some(GrepTruncation::Matches);
            self.accumulator.stop = true;
            return Ok(false);
        }
        if self.accumulator.offset_remaining > 0 {
            self.accumulator.offset_remaining -= 1;
            self.accumulator.skipped += 1;
            return Ok(true);
        }
        let line_number = mat.line_number().unwrap_or(0);
        let line = format!(
            "{}:{}:{}",
            self.display_path,
            line_number,
            grep_line_text(mat.bytes())
        );
        if self.accumulator.bytes + line.len() + 1 > self.accumulator.line_limit {
            self.accumulator.truncated = Some(GrepTruncation::Bytes);
            self.accumulator.stop = true;
            return Ok(false);
        }
        self.accumulator.bytes += line.len() + 1;
        self.accumulator.lines.push(line);
        self.accumulator.emitted += 1;
        if !self.counted_file {
            self.counted_file = true;
            self.accumulator.files += 1;
        }
        Ok(true)
    }
}

/// Byte length reserved inside [`GREP_MAX_OUTPUT_BYTES`] for the truncation footer.
fn grep_marker_reserve(max_matches: usize) -> usize {
    let matches_footer = format!(
        "\n… stopped at {max_matches} matches; narrow path/glob, raise max_matches, or set offset"
    );
    let bytes_footer = format!(
        "\n… stopped at {GREP_MAX_OUTPUT_BYTES} bytes of output; narrow path/glob or set offset"
    );
    matches_footer.len().max(bytes_footer.len())
}

/// Runs one `grep` search and returns the formatted result body and the tool card summary.
#[allow(clippy::too_many_arguments)]
fn run_grep_with_cancel(
    repo_root: &Path,
    overlay: Option<&OverlayMountSpec>,
    pattern: &str,
    path: Option<&str>,
    globs: Option<&[String]>,
    max_matches: Option<i64>,
    offset: Option<i64>,
    cancel: &GrepCancel,
) -> Result<(String, String), String> {
    if pattern.is_empty() {
        return Err("pattern must not be empty".into());
    }
    let max_matches = match max_matches {
        Some(value) if value < 1 => return Err(format!("max_matches must be >= 1, got {value}")),
        Some(value) => (value as usize).min(MAX_GREP_MAX_MATCHES),
        None => DEFAULT_GREP_MAX_MATCHES,
    };
    let offset = match offset {
        Some(value) if value < 0 => return Err(format!("offset must be >= 0, got {value}")),
        Some(value) => value as usize,
        None => 0,
    };
    let matcher = grep_regex::RegexMatcherBuilder::new()
        .build(pattern)
        .map_err(|err| format!("invalid regular expression: {err}"))?;

    let raw_path = path.map(str::trim).filter(|p| !p.is_empty()).unwrap_or(".");
    let target = resolve_workspace_search_target(repo_root, overlay, raw_path, "grep")?;

    // Compile and validate globs against the canonical repository root once so direct-file,
    // lower-layer, and upper-layer searches all evaluate the same repository-relative patterns.
    let overrides = grep_overrides(&target.canon_root, globs)?;

    // Reserve space for the truncation footer once so the complete result stays within
    // GREP_MAX_OUTPUT_BYTES without reallocating footer strings on every match.
    let line_limit = GREP_MAX_OUTPUT_BYTES.saturating_sub(grep_marker_reserve(max_matches));
    let mut accumulator = GrepAccumulator {
        offset_remaining: offset,
        max_matches,
        line_limit,
        emitted: 0,
        skipped: 0,
        files: 0,
        bytes: 0,
        truncated: None,
        stop: false,
        lines: Vec::new(),
    };
    let mut searcher = grep_searcher::SearcherBuilder::new()
        .line_number(true)
        .binary_detection(grep_searcher::BinaryDetection::quit(b'\x00'))
        .build();
    let search_one = |display_rel: &Path,
                      walk_rel: &Path,
                      lower_is_canonical_no_symlinks: bool,
                      accumulator: &mut GrepAccumulator,
                      searcher: &mut grep_searcher::Searcher|
     -> Result<(), String> {
        if accumulator.stop
            || path_has_git_segment(display_rel)
            || path_has_git_segment(walk_rel)
        {
            return Ok(());
        }
        if cancel.is_cancelled() {
            return Err("grep search cancelled".into());
        }
        // A path the overlay deleted resolves to nothing, and an unreadable file or directory is
        // skipped during walks: one bad entry does not fail the search. Direct-file callers surface
        // the returned error.
        let canon_read = resolve_candidate_file_for_search(
            &target.canon_root,
            target.canon_upper_root.as_deref(),
            target.upper_for_resolve.as_deref(),
            target.root_is_opaque,
            walk_rel,
            lower_is_canonical_no_symlinks,
        )?;
        if !canon_read.is_file() {
            return Ok(());
        }
        let file = fs::File::open(&canon_read)
            .map_err(|err| format!("failed to read {}: {err}", grep_display_path(display_rel)))?;
        let sink = GrepSink {
            accumulator,
            cancel,
            display_path: grep_display_path(display_rel),
            counted_file: false,
        };
        match searcher.search_reader(&matcher, CancellableReader { inner: file, cancel }, sink) {
            Ok(()) => {
                if cancel.is_cancelled() {
                    Err("grep search cancelled".into())
                } else {
                    Ok(())
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted && cancel.is_cancelled() => {
                Err("grep search cancelled".into())
            }
            Err(err) => Err(format!(
                "failed to read {}: {err}",
                grep_display_path(display_rel)
            )),
        }
    };

    if target.single_file.is_some() {
        if glob_allows_file(overrides.as_ref(), &target.rel_root) {
            search_one(
                &target.rel_root,
                &target.walk_rel,
                false,
                &mut accumulator,
                &mut searcher,
            )?;
        }
    } else {
        let lower_walk_dir = if !target.opaque_ancestor {
            let candidate = target.canon_root.join(&target.walk_rel);
            candidate.is_dir().then_some(candidate)
        } else {
            None
        };
        let writable_upper_root = target.upper_for_resolve.as_deref();
        let upper_walk_dir = writable_upper_root.and_then(|upper_repo_root| {
            let candidate = upper_repo_root.join(&target.walk_rel);
            candidate.is_dir().then_some(candidate)
        });
        let overlay_ignore = Arc::new(
            OverlayIgnoreEvaluator::new(
                &target.canon_root,
                writable_upper_root,
                target.root_is_opaque,
                IgnoreLoadBudget::cancel_only(cancel),
            )
            .map_err(|_| "grep search cancelled".to_string())?,
        );
        let mut lower_iter = lower_walk_dir.as_deref().map(|dir| {
            build_grep_lower_walker(
                dir,
                &target.walk_rel,
                &target.rel_root,
                overrides.clone(),
                Arc::clone(&overlay_ignore),
                cancel.clone(),
            )
            .peekable()
        });
        let mut upper_iter = upper_walk_dir.as_deref().map(|upper| {
            build_grep_upper_walker(
                upper,
                &target.walk_rel,
                &target.rel_root,
                overrides,
                Arc::clone(&overlay_ignore),
                cancel.clone(),
            )
            .peekable()
        });
        if lower_iter.is_none() && upper_iter.is_none() {
            return Err(format!(
                "path {raw_path:?} does not exist inside the repository workspace"
            ));
        }
        loop {
            if accumulator.stop {
                break;
            }
            if cancel.is_cancelled() {
                return Err("grep search cancelled".into());
            }
            let (next_entry, from_lower_only) = match (
                lower_iter.as_mut().and_then(|it| it.peek()),
                upper_iter.as_mut().and_then(|it| it.peek()),
            ) {
                (Some(l), Some(u)) => match l.0.cmp(&u.0) {
                    std::cmp::Ordering::Less => (lower_iter.as_mut().unwrap().next(), true),
                    std::cmp::Ordering::Greater => (upper_iter.as_mut().unwrap().next(), false),
                    std::cmp::Ordering::Equal => {
                        let _ = upper_iter.as_mut().unwrap().next();
                        (lower_iter.as_mut().unwrap().next(), false)
                    }
                },
                (Some(_), None) => (lower_iter.as_mut().unwrap().next(), true),
                (None, Some(_)) => (upper_iter.as_mut().unwrap().next(), false),
                (None, None) => break,
            };
            let Some((display_rel, walk_rel)) = next_entry else {
                break;
            };
            if let Err(err) = search_one(
                &display_rel,
                &walk_rel,
                from_lower_only,
                &mut accumulator,
                &mut searcher,
            ) && cancel.is_cancelled()
            {
                return Err(err);
            }
        }
    }
    if cancel.is_cancelled() {
        return Err("grep search cancelled".into());
    }

    let clipped_pattern = clip_chars(pattern, 40);
    if accumulator.lines.is_empty() {
        let content = if accumulator.skipped > 0 {
            format!(
                "no matches at offset {offset}: the search found {} match(es) before it",
                accumulator.skipped
            )
        } else {
            "no matches".to_owned()
        };
        let summary = if accumulator.skipped > 0 {
            format!("{clipped_pattern} (no matches at offset {offset})")
        } else {
            format!("{clipped_pattern} (no matches)")
        };
        return Ok((content, summary));
    }

    let mut content = accumulator.lines.join("\n");
    match accumulator.truncated {
        Some(GrepTruncation::Matches) => content.push_str(&format!(
            "\n… stopped at {max_matches} matches; narrow path/glob, raise max_matches, or set offset"
        )),
        Some(GrepTruncation::Bytes) => content.push_str(&format!(
            "\n… stopped at {GREP_MAX_OUTPUT_BYTES} bytes of output; narrow path/glob or set offset"
        )),
        None => {}
    }
    let summary = if accumulator.truncated.is_some() {
        format!(
            "{clipped_pattern} ({}+ matches in {} file(s))",
            accumulator.emitted, accumulator.files
        )
    } else {
        format!(
            "{clipped_pattern} ({} matches in {} file(s))",
            accumulator.emitted, accumulator.files
        )
    };
    Ok((content, summary))
}

fn format_display_path(repo_root: &Path, abs: &Path) -> String {
    if let Ok(rel) = abs.strip_prefix(repo_root) {
        let s = rel.to_string_lossy().replace('\\', "/");
        if s.is_empty() { ".".to_owned() } else { s }
    } else {
        abs.to_string_lossy().replace('\\', "/")
    }
}

fn atomic_write_file(path: &Path, bytes: &[u8]) -> Result<(), std::io::Error> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let seq = ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".flare-code-tmp-{}-{seq}", std::process::id()));
    let existing_perms = fs::metadata(path).ok().map(|m| m.permissions());
    let write_res = (|| -> std::io::Result<()> {
        let mut file = File::create(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        if let Some(perms) = existing_perms {
            let _ = fs::set_permissions(&tmp_path, perms);
        }
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

fn nearest_candidate_lines(content: &str, target: &str, limit: usize) -> Vec<(usize, String)> {
    let probe = target
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or_else(|| target.trim());
    if probe.is_empty() {
        return Vec::new();
    }
    let probe_lower = probe.to_ascii_lowercase();
    let probe_tokens: Vec<&str> = probe_lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|tok| !tok.is_empty())
        .collect();

    let mut scored: Vec<(usize, usize, String)> = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        let mut score = 0usize;
        if lower == probe_lower {
            score += 100;
        } else if lower.contains(&probe_lower) || probe_lower.contains(&lower) {
            score += 50;
        }
        for tok in &probe_tokens {
            if lower.contains(tok) {
                score += tok.len().min(12);
            }
        }
        if score > 0 {
            scored.push((score, idx + 1, clamp_chars(line, 120)));
        }
    }
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored
        .into_iter()
        .take(limit)
        .map(|(_, line_no, text)| (line_no, text))
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiffOp {
    Equal(usize, usize),
    Delete(usize),
    Insert(usize),
}

/// Computes a minimal line-level Myers edit script over `a` and `b`, returning `None` if edit
/// distance exceeds `max_d` so large generated rewrites fall back cleanly without excess memory.
fn myers_diff_lines(a: &[&str], b: &[&str], max_d: usize) -> Option<Vec<DiffOp>> {
    let n = a.len();
    let m = b.len();
    let limit = (n + m).min(max_d);
    let offset = limit as isize;
    let mut v = vec![0usize; 2 * limit + 1];
    let mut trace: Vec<Vec<usize>> = Vec::new();

    for d in 0..=limit {
        trace.push(v.clone());
        let d_i = d as isize;
        let mut k = -d_i;
        while k <= d_i {
            let idx = (k + offset) as usize;
            let mut x = if k == -d_i || (k != d_i && v[idx - 1] < v[idx + 1]) {
                v[idx + 1]
            } else {
                v[idx - 1] + 1
            };
            let mut y = (x as isize - k) as usize;
            while x < n && y < m && a[x] == b[y] {
                x += 1;
                y += 1;
            }
            v[idx] = x;
            if x >= n && y >= m {
                // Backtrack through `trace` to reconstruct the exact edit script.
                let mut ops = Vec::new();
                let mut bx = n;
                let mut by = m;
                for step in (0..=d).rev() {
                    let prev_v = &trace[step];
                    let bk = bx as isize - by as isize;
                    let step_i = step as isize;
                    let prev_k = if step == 0 {
                        0
                    } else if bk == -step_i
                        || (bk != step_i
                            && prev_v[(bk - 1 + offset) as usize]
                                < prev_v[(bk + 1 + offset) as usize])
                    {
                        bk + 1
                    } else {
                        bk - 1
                    };
                    let prev_x = if step == 0 {
                        0
                    } else {
                        prev_v[(prev_k + offset) as usize]
                    };
                    let prev_y = (prev_x as isize - prev_k) as usize;
                    while bx > prev_x && by > prev_y {
                        bx -= 1;
                        by -= 1;
                        ops.push(DiffOp::Equal(bx, by));
                    }
                    if step > 0 {
                        if bx == prev_x {
                            by -= 1;
                            ops.push(DiffOp::Insert(by));
                        } else {
                            bx -= 1;
                            ops.push(DiffOp::Delete(bx));
                        }
                    }
                }
                ops.reverse();
                return Some(ops);
            }
            k += 2;
        }
    }
    None
}

/// Builds a real multi-hunk unified diff with 3 lines of context per hunk.
pub(crate) fn build_unified_diff(
    display_path: &str,
    old_text: &str,
    new_text: &str,
) -> (String, usize, usize, usize, usize) {
    let old_lines: Vec<&str> = old_text.lines().collect();
    let new_lines: Vec<&str> = new_text.lines().collect();

    let mut prefix = 0usize;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }

    let mut suffix = 0usize;
    while suffix < old_lines.len() - prefix
        && suffix < new_lines.len() - prefix
        && old_lines[old_lines.len() - 1 - suffix] == new_lines[new_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let old_change_end = old_lines.len() - suffix;
    let new_change_end = new_lines.len() - suffix;

    if prefix == old_change_end && prefix == new_change_end {
        return (String::new(), 0, 0, 1, 1);
    }

    let old_mid = &old_lines[prefix..old_change_end];
    let new_mid = &new_lines[prefix..new_change_end];

    let mut full_ops: Vec<DiffOp> = Vec::with_capacity(old_lines.len() + new_lines.len());
    for i in 0..prefix {
        full_ops.push(DiffOp::Equal(i, i));
    }
    if let Some(mid_ops) = myers_diff_lines(old_mid, new_mid, 4096) {
        for op in mid_ops {
            full_ops.push(match op {
                DiffOp::Equal(oi, ni) => DiffOp::Equal(prefix + oi, prefix + ni),
                DiffOp::Delete(oi) => DiffOp::Delete(prefix + oi),
                DiffOp::Insert(ni) => DiffOp::Insert(prefix + ni),
            });
        }
    } else {
        for oi in prefix..old_change_end {
            full_ops.push(DiffOp::Delete(oi));
        }
        for ni in prefix..new_change_end {
            full_ops.push(DiffOp::Insert(ni));
        }
    }
    for s in 0..suffix {
        full_ops.push(DiffOp::Equal(old_change_end + s, new_change_end + s));
    }

    let ctx = 3usize;
    let change_indices: Vec<usize> = full_ops
        .iter()
        .enumerate()
        .filter_map(|(i, op)| (!matches!(op, DiffOp::Equal(_, _))).then_some(i))
        .collect();

    let mut hunks: Vec<(usize, usize)> = Vec::new();
    for idx in change_indices {
        let start = idx.saturating_sub(ctx);
        let end = (idx + ctx + 1).min(full_ops.len());
        if let Some(last) = hunks.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            hunks.push((start, end));
        }
    }

    let mut diff = String::new();
    diff.push_str(&format!("--- a/{display_path}\n+++ b/{display_path}\n"));
    let mut total_added = 0usize;
    let mut total_removed = 0usize;

    for (h_start, h_end) in hunks {
        let mut old_start_idx: Option<usize> = None;
        let mut new_start_idx: Option<usize> = None;
        let mut old_count = 0usize;
        let mut new_count = 0usize;

        for op in &full_ops[h_start..h_end] {
            match *op {
                DiffOp::Equal(oi, ni) => {
                    old_start_idx.get_or_insert(oi);
                    new_start_idx.get_or_insert(ni);
                    old_count += 1;
                    new_count += 1;
                }
                DiffOp::Delete(oi) => {
                    old_start_idx.get_or_insert(oi);
                    old_count += 1;
                }
                DiffOp::Insert(ni) => {
                    new_start_idx.get_or_insert(ni);
                    new_count += 1;
                }
            }
        }
        let hunk_old_start = match old_start_idx {
            Some(oi) => oi + 1,
            None => 0,
        };
        let hunk_new_start = match new_start_idx {
            Some(ni) => ni + 1,
            None => 0,
        };
        diff.push_str(&format!(
            "@@ -{},{} +{},{} @@\n",
            hunk_old_start, old_count, hunk_new_start, new_count
        ));
        for op in &full_ops[h_start..h_end] {
            match *op {
                DiffOp::Equal(oi, _) => {
                    diff.push(' ');
                    diff.push_str(old_lines[oi]);
                    diff.push('\n');
                }
                DiffOp::Delete(oi) => {
                    total_removed += 1;
                    diff.push('-');
                    diff.push_str(old_lines[oi]);
                    diff.push('\n');
                }
                DiffOp::Insert(ni) => {
                    total_added += 1;
                    diff.push('+');
                    diff.push_str(new_lines[ni]);
                    diff.push('\n');
                }
            }
        }
    }

    let updated_start = (prefix + 1).min(new_lines.len().max(1));
    let updated_end = new_change_end.max(updated_start);
    (diff, total_added, total_removed, updated_start, updated_end)
}

fn err_outcome(summary: &str, message: impl Into<String>) -> ToolOutcome {
    ToolOutcome {
        content: message.into(),
        image_urls: Vec::new(),
        is_error: true,
        summary: summary.to_owned(),
        diff: None,
        spill_log_path: None,
        elapsed_ms: 0,
        inspected_paths: Vec::new(),
        shell_disposition: None,
    }
}

fn bound_search_error_message(mut message: String, max_total_bytes: usize) -> String {
    if message.len() <= max_total_bytes {
        return message;
    }
    const SUFFIX: &str = "… [truncated]";
    if max_total_bytes >= SUFFIX.len() {
        let cut = floor_char_boundary(&message, max_total_bytes - SUFFIX.len());
        message.truncate(cut);
        message.push_str(SUFFIX);
    } else {
        let cut = floor_char_boundary(&message, max_total_bytes);
        message.truncate(cut);
    }
    debug_assert!(message.len() <= max_total_bytes);
    message
}

fn search_code_err_outcome(
    summary: &str,
    message: impl Into<String>,
    max_total_bytes: usize,
) -> ToolOutcome {
    err_outcome(
        summary,
        bound_search_error_message(message.into(), max_total_bytes),
    )
}

fn shell_err_outcome(
    summary: &str,
    message: impl Into<String>,
    disposition: ShellExecutionDisposition,
) -> ToolOutcome {
    let mut outcome = err_outcome(summary, message);
    outcome.shell_disposition = Some(disposition);
    outcome
}

fn load_hydrated_image(
    display_path: &str,
    disk_path: &Path,
    note: &str,
    max_image_bytes: usize,
) -> Result<HydratedImagePin, String> {
    let meta = fs::metadata(disk_path)
        .map_err(|err| format!("failed to stat image {display_path}: {err}"))?;
    if !meta.is_file() {
        return Err(format!("{display_path} is not a regular file"));
    }
    let byte_len = usize::try_from(meta.len())
        .map_err(|_| format!("image {display_path} exceeds addressable size"))?;
    if byte_len == 0 {
        return Err(format!("image {display_path} is empty (0 B)"));
    }
    if byte_len > max_image_bytes {
        return Err(format!(
            "image {display_path} exceeds size limit ({} > {})",
            format_binary_size(byte_len as u64),
            format_binary_size(max_image_bytes as u64)
        ));
    }
    let bytes =
        fs::read(disk_path).map_err(|err| format!("failed to read image {display_path}: {err}"))?;
    if bytes.len() > max_image_bytes {
        return Err(format!(
            "image {display_path} exceeds size limit ({} > {})",
            format_binary_size(bytes.len() as u64),
            format_binary_size(max_image_bytes as u64)
        ));
    }
    let Some((mime_type, dims)) = sniff_image_format(&bytes) else {
        return Err(format!(
            "unsupported image format for {display_path}; expected PNG, JPEG, WebP, or GIF"
        ));
    };
    let encoded = encode_base64(&bytes);
    let data_url = format!("data:{mime_type};base64,{encoded}");
    Ok(HydratedImagePin {
        path: display_path.to_owned(),
        note: note.to_owned(),
        mime_type: mime_type.to_owned(),
        width: dims.map(|(w, _)| w),
        height: dims.map(|(_, h)| h),
        byte_len: bytes.len(),
        data_url,
    })
}

fn sniff_image_format(bytes: &[u8]) -> Option<(&'static str, Option<(u32, u32)>)> {
    // PNG: 8-byte signature followed by IHDR chunk carrying big-endian width/height at [16..24].
    if bytes.len() >= 8 && bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        let dims = if bytes.len() >= 24 && &bytes[12..16] == b"IHDR" {
            let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
            let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
            (w > 0 && h > 0).then_some((w, h))
        } else {
            None
        };
        return Some(("image/png", dims));
    }
    // JPEG: SOI marker 0xFF 0xD8 0xFF.
    if bytes.len() >= 3 && bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Some(("image/jpeg", parse_jpeg_dimensions(bytes)));
    }
    // GIF87a / GIF89a: little-endian u16 width/height at [6..10].
    if bytes.len() >= 10 && (bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a")) {
        let w = u32::from(u16::from_le_bytes([bytes[6], bytes[7]]));
        let h = u32::from(u16::from_le_bytes([bytes[8], bytes[9]]));
        return Some(("image/gif", (w > 0 && h > 0).then_some((w, h))));
    }
    // WebP: RIFF....WEBP.
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some(("image/webp", parse_webp_dimensions(bytes)));
    }
    None
}

fn parse_jpeg_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    let mut i = 2usize;
    while i + 4 <= bytes.len() {
        while i < bytes.len() && bytes[i] == 0xFF {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let marker = bytes[i];
        i += 1;
        // Standalone markers with no payload length.
        if matches!(marker, 0xD8 | 0xD9 | 0x01 | 0xD0..=0xD7) {
            continue;
        }
        if i + 2 > bytes.len() {
            break;
        }
        let seg_len = usize::from(u16::from_be_bytes([bytes[i], bytes[i + 1]]));
        if seg_len < 2 || i + seg_len > bytes.len() {
            break;
        }
        if matches!(
            marker,
            0xC0 | 0xC1 | 0xC2 | 0xC3 | 0xC5 | 0xC6 | 0xC7 | 0xC9 | 0xCA | 0xCB | 0xCD | 0xCE | 0xCF
        ) && seg_len >= 7
        {
            let h = u32::from(u16::from_be_bytes([bytes[i + 3], bytes[i + 4]]));
            let w = u32::from(u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]));
            return (w > 0 && h > 0).then_some((w, h));
        }
        i += seg_len;
    }
    None
}

fn parse_webp_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 30 {
        return None;
    }
    match &bytes[12..16] {
        b"VP8X" => {
            let w = 1 + (u32::from(bytes[24]) | (u32::from(bytes[25]) << 8) | (u32::from(bytes[26]) << 16));
            let h = 1 + (u32::from(bytes[27]) | (u32::from(bytes[28]) << 8) | (u32::from(bytes[29]) << 16));
            Some((w, h))
        }
        b"VP8 " if bytes[23] == 0x9D && bytes[24] == 0x01 && bytes[25] == 0x2A => {
            let w = u32::from(u16::from_le_bytes([bytes[26], bytes[27]]) & 0x3FFF);
            let h = u32::from(u16::from_le_bytes([bytes[28], bytes[29]]) & 0x3FFF);
            (w > 0 && h > 0).then_some((w, h))
        }
        b"VP8L" if bytes.len() >= 25 && bytes[20] == 0x2F => {
            let bits = u32::from_le_bytes([bytes[21], bytes[22], bytes[23], bytes[24]]);
            let w = 1 + (bits & 0x3FFF);
            let h = 1 + ((bits >> 14) & 0x3FFF);
            Some((w, h))
        }
        _ => None,
    }
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut chunks = input.chunks_exact(3);
    for chunk in chunks.by_ref() {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push(TABLE[(n & 0x3F) as usize] as char);
    }
    let rem = chunks.remainder();
    if rem.len() == 1 {
        let n = u32::from(rem[0]) << 16;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem.len() == 2 {
        let n = (u32::from(rem[0]) << 16) | (u32::from(rem[1]) << 8);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push('=');
    }
    out
}

fn floor_char_boundary(s: &str, mut index: usize) -> usize {
    if index >= s.len() {
        return s.len();
    }
    while index > 0 && !s.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn ceil_char_boundary(s: &str, mut index: usize) -> usize {
    if index >= s.len() {
        return s.len();
    }
    while index < s.len() && !s.is_char_boundary(index) {
        index += 1;
    }
    index
}

fn clamp_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}…")
    } else {
        collected
    }
}

static SEARCH_PRIMARY_DEF_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?(?:extern\s+(?:"[^"]*"\s+)?)?(?:fn|struct|enum|trait|type|mod|class|def|interface|func)\s+([A-Za-z_][A-Za-z0-9_]*)"#,
    )
    .expect("compile primary definition regex")
});

static SEARCH_IMPL_DEF_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(?:unsafe\s+)?impl\b").expect("compile impl regex"));

static SEARCH_PUB_ITEM_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*pub(?:\([^)]*\))?\s+(?:static|const)\b").expect("compile pub item regex")
});

static SEARCH_TEST_FN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*(?:async\s+)?(?:fn|def)\s+test_|#\[(?:tokio::)?test\]")
        .expect("compile test fn regex")
});

static SEARCH_CFG_TEST_MOD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:pub(?:\([^)]*\))?\s+)?mod\s+[A-Za-z_][A-Za-z0-9_]*\b")
        .expect("compile cfg(test) mod regex")
});

static SEARCH_WANT_TEST_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:tests?|fixtures?)\b").expect("compile want_test regex")
});

static SEARCH_WANT_DOC_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:docs?|readme)\b").expect("compile want_doc regex"));

static SEARCH_IDENT_TOKEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[A-Za-z0-9_]{2,}").expect("compile ident token regex"));

struct SearchCodeRequest {
    repo_root: PathBuf,
    overlay: Option<OverlayMountSpec>,
    raw_path: String,
    query: String,
    use_regex: bool,
    glob: Option<String>,
    max_hunks: usize,
    context_lines: usize,
    limits: SearchLimits,
    deadline_at: Instant,
    caller_timed_out: Arc<AtomicBool>,
    candidate_files: Arc<AtomicU64>,
    top_hunks: Arc<Mutex<TopHunks>>,
    cancel: GrepCancel,
    #[cfg(test)]
    pre_format_hook: Option<Arc<dyn Fn() + Send + Sync>>,
}

struct QueryTerm {
    lower: String,
    word_re: Option<Regex>,
    weight: f64,
    /// When `true`, only `word_re` matches count (used for 1-char alphanumeric terms in
    /// multi-term literal queries so `"a || b"` does not match letters inside unrelated words).
    word_only: bool,
}

struct CompiledSearchQuery {
    matcher: Regex,
    is_regex: bool,
    terms: Vec<QueryTerm>,
    exact_phrase_lower: Option<String>,
    want_test: bool,
    want_doc: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScanAbort {
    TimedOut,
    Cancelled,
}

fn check_scan_abort(
    deadline_at: Instant,
    caller_timed_out: Option<&AtomicBool>,
    cancel: &GrepCancel,
) -> Result<(), ScanAbort> {
    if cancel.is_cancelled() {
        return Err(ScanAbort::Cancelled);
    }
    if caller_timed_out.is_some_and(|flag| flag.load(Ordering::Relaxed))
        || Instant::now() >= deadline_at
    {
        return Err(ScanAbort::TimedOut);
    }
    Ok(())
}

enum FileScanResult {
    Matched(Vec<SearchHunk>),
    NoMatches,
    TooLarge(u64),
    Binary,
    InvalidUtf8,
    IoError(std::io::Error),
    TimedOut,
    Cancelled,
}

#[derive(Clone)]
struct SearchHunk {
    path: String,
    start_line: usize,
    end_line: usize,
    match_line: usize,
    score: f64,
    lines: Vec<(usize, String)>,
}

struct CandidateRegion {
    primary_line: usize,
    min_line: usize,
    max_line: usize,
    score: f64,
    term_mask: u64,
}

struct MatchedLine {
    line_no: usize,
    score: f64,
    term_mask: u64,
}

fn strip_regex_escapes(pattern: &str) -> String {
    let mut out = String::with_capacity(pattern.len());
    let mut chars = pattern.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('p' | 'P') => {
                    if chars.peek() == Some(&'{') {
                        for c in chars.by_ref() {
                            if c == '}' {
                                break;
                            }
                        }
                    }
                    out.push(' ');
                }
                Some('x') => {
                    if chars.peek() == Some(&'{') {
                        for c in chars.by_ref() {
                            if c == '}' {
                                break;
                            }
                        }
                    } else {
                        let _ = chars.next();
                        let _ = chars.next();
                    }
                    out.push(' ');
                }
                Some('u' | 'U') => {
                    if chars.peek() == Some(&'{') {
                        for c in chars.by_ref() {
                            if c == '}' {
                                break;
                            }
                        }
                    }
                    out.push(' ');
                }
                Some(c) if c.is_ascii_alphabetic() => {
                    out.push(' ');
                }
                Some(c) => {
                    out.push(c);
                }
                None => {}
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn is_single_word_char_term(raw: &str) -> bool {
    raw.len() == 1 && raw.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn build_query_term(raw: &str, multi_term: bool) -> QueryTerm {
    let lower = raw.to_ascii_lowercase();
    let word_only = multi_term && is_single_word_char_term(raw);
    let is_ident = raw.contains('_') || raw.chars().any(|c| c.is_ascii_uppercase());
    let weight = if raw.len() == 1 {
        4.0
    } else if is_ident {
        14.0
    } else {
        10.0
    };
    let word_re = if word_only {
        Regex::new(&format!(r"(?i)\b{}\b", regex::escape(raw))).ok()
    } else if raw.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        Regex::new(&format!(r"\b{}\b", regex::escape(raw))).ok()
    } else {
        Regex::new(&regex::escape(raw)).ok()
    };
    QueryTerm {
        lower,
        word_re,
        weight,
        word_only,
    }
}

fn compile_search_query(query: &str, use_regex: bool) -> Result<CompiledSearchQuery, String> {
    if query.len() > SEARCH_MAX_QUERY_BYTES {
        return Err(format!(
            "search_code query exceeds maximum length of {SEARCH_MAX_QUERY_BYTES} bytes"
        ));
    }
    let want_test = SEARCH_WANT_TEST_RE.is_match(query);
    let want_doc = SEARCH_WANT_DOC_RE.is_match(query);

    if use_regex {
        let display_query = clamp_chars(query, SEARCH_MAX_HEADER_QUERY_CHARS);
        let re = RegexBuilder::new(query)
            .size_limit(1 << 20)
            .build()
            .map_err(|err| format!("invalid search_code regex {display_query:?}: {err}"))?;
        if re.is_match("") {
            return Err(format!(
                "search_code regex {display_query:?} matches empty lines; narrow the pattern"
            ));
        }
        let cleaned = strip_regex_escapes(query);
        let mut seen = HashSet::new();
        let mut raw_terms: Vec<String> = SEARCH_IDENT_TOKEN_RE
            .find_iter(&cleaned)
            .map(|m| m.as_str().to_owned())
            .filter(|t| seen.insert(t.to_ascii_lowercase()))
            .collect();
        raw_terms.sort_by(|a, b| {
            let a_id = a.contains('_') || a.chars().any(|c| c.is_ascii_uppercase());
            let b_id = b.contains('_') || b.chars().any(|c| c.is_ascii_uppercase());
            b_id.cmp(&a_id)
                .then_with(|| b.len().cmp(&a.len()))
                .then_with(|| a.cmp(b))
        });
        let multi = raw_terms.len() > 1;
        let terms = raw_terms
            .into_iter()
            .take(64)
            .map(|t| build_query_term(&t, multi))
            .collect();
        return Ok(CompiledSearchQuery {
            matcher: re,
            is_regex: true,
            terms,
            exact_phrase_lower: None,
            want_test,
            want_doc,
        });
    }

    let mut seen = HashSet::new();
    let mut raw_terms: Vec<String> = query
        .split_whitespace()
        .filter(|t| !t.is_empty())
        .map(str::to_owned)
        .filter(|t| seen.insert(t.to_ascii_lowercase()))
        .collect();
    if raw_terms.is_empty() {
        return Err("query must contain at least one non-whitespace term".into());
    }
    if raw_terms.len() > SEARCH_MAX_LITERAL_TERMS {
        return Err(format!(
            "search_code query contains {} unique terms, exceeding the maximum of {SEARCH_MAX_LITERAL_TERMS}; narrow the query",
            raw_terms.len()
        ));
    }
    raw_terms.sort_by(|a, b| {
        let a_multi = a.len() >= 2;
        let b_multi = b.len() >= 2;
        let a_id = a.contains('_') || a.chars().any(|c| c.is_ascii_uppercase());
        let b_id = b.contains('_') || b.chars().any(|c| c.is_ascii_uppercase());
        b_multi
            .cmp(&a_multi)
            .then_with(|| b_id.cmp(&a_id))
            .then_with(|| b.len().cmp(&a.len()))
            .then_with(|| a.cmp(b))
    });

    // Keep every unique literal term eligible to match (never truncating the matcher to a scoring
    // shortlist). In multi-term queries, single-character ASCII word tokens require word
    // boundaries so expressions like `a || b` still match standalone `a`/`b` without false-hitting
    // letters inside unrelated identifiers.
    let multi_term = raw_terms.len() > 1;
    let alt = raw_terms
        .iter()
        .map(|t| {
            if multi_term && is_single_word_char_term(t) {
                format!(r"\b{}\b", regex::escape(t))
            } else {
                regex::escape(t)
            }
        })
        .collect::<Vec<_>>()
        .join("|");
    let matcher = RegexBuilder::new(&alt)
        .case_insensitive(true)
        .size_limit(1 << 20)
        .build()
        .map_err(|err| format!("failed to compile search query: {err}"))?;
    let terms = raw_terms
        .into_iter()
        .take(64)
        .map(|t| build_query_term(&t, multi_term))
        .collect();
    let exact_phrase_lower = query
        .contains(char::is_whitespace)
        .then(|| query.to_ascii_lowercase());
    Ok(CompiledSearchQuery {
        matcher,
        is_regex: false,
        terms,
        exact_phrase_lower,
        want_test,
        want_doc,
    })
}

fn path_has_segment_lower(path_lower_slash: &str, seg_lower: &str) -> bool {
    path_lower_slash.split('/').any(|part| part == seg_lower)
}

/// Request-wide pre-normalized boilerplate filter so `search_code` normalizes `path` and `glob`
/// once per call rather than once per candidate file.
struct BoilerplateFilter {
    search_rel_lower_slash: String,
    search_rel_basename_lower: String,
    glob_lower_slash: Option<String>,
    targets_third_party: bool,
}

impl BoilerplateFilter {
    fn new(rel_root: &Path, walk_rel: &Path, glob: Option<&str>) -> Self {
        let search_rel_lower_slash = rel_root
            .to_string_lossy()
            .replace('\\', "/")
            .to_ascii_lowercase();
        let walk_rel_lower_slash = walk_rel
            .to_string_lossy()
            .replace('\\', "/")
            .to_ascii_lowercase();
        let search_rel_basename_lower = search_rel_lower_slash
            .rsplit('/')
            .next()
            .unwrap_or(&search_rel_lower_slash)
            .to_owned();
        let glob_lower_slash = glob.map(|g| g.replace('\\', "/").to_ascii_lowercase());
        let targets_third_party = path_has_segment_lower(&search_rel_lower_slash, "third_party")
            || path_has_segment_lower(&walk_rel_lower_slash, "third_party")
            || glob_lower_slash
                .as_deref()
                .is_some_and(|g| path_has_segment_lower(g, "third_party"));
        Self {
            search_rel_lower_slash,
            search_rel_basename_lower,
            glob_lower_slash,
            targets_third_party,
        }
    }

    /// Returns `true` when `rel_slash` is a build/dependency/generated/lockfile boilerplate path
    /// that should be skipped unless the caller's `path` or `glob` explicitly targets it.
    /// Always-ignored build/VCS directories (`.git`, `target`, `node_modules`, `.venv`,
    /// `__pycache__`) are unconditionally skipped.
    fn should_skip(&self, rel_slash: &str) -> bool {
        let lower = rel_slash.to_ascii_lowercase();
        for seg in lower.split('/') {
            if matches!(
                seg,
                "target" | "node_modules" | ".git" | "__pycache__" | ".venv"
            ) {
                return true;
            }
            if seg == "third_party" && !self.targets_third_party {
                return true;
            }
        }
        let file_name = lower.rsplit('/').next().unwrap_or(&lower);
        if matches!(
            file_name,
            "cargo.lock"
                | "package-lock.json"
                | "yarn.lock"
                | "pnpm-lock.yaml"
                | "uv.lock"
                | "bun.lock"
                | "bun.lockb"
                | "poetry.lock"
                | "flake.lock"
        ) {
            let search_targets = self.search_rel_basename_lower == file_name;
            let glob_targets = self
                .glob_lower_slash
                .as_deref()
                .is_some_and(|g| g.contains(file_name));
            return !(search_targets || glob_targets);
        }
        for suffix in [
            "_pb2.py",
            "_pb2_grpc.py",
            ".pb.go",
            ".min.js",
            ".min.css",
            ".map",
        ] {
            if file_name.ends_with(suffix) {
                let search_targets = self.search_rel_lower_slash.ends_with(suffix);
                let glob_targets = self
                    .glob_lower_slash
                    .as_deref()
                    .is_some_and(|g| g.contains(suffix));
                return !(search_targets || glob_targets);
            }
        }
        false
    }
}

struct RustBraceLexState {
    brace_depth: usize,
    block_comment_depth: usize,
    in_string: bool,
    in_raw_string: Option<usize>,
}

/// Scans `slice` of a Rust source line in one pass, updating string, comment, and (when
/// `stop_at_zero_brace` is set) brace nesting state while ignoring braces inside comments,
/// strings, raw strings, and character literals (and treating Rust lifetimes such as `'a` as
/// non-quotes). When `stop_at_zero_brace` is `true`, returns `Some(next_byte_idx)` as soon as
/// `state.brace_depth` returns to `0`.
fn advance_rust_braces(
    slice: &str,
    state: &mut RustBraceLexState,
    stop_at_zero_brace: bool,
) -> Option<usize> {
    let bytes = slice.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if let Some(hashes) = state.in_raw_string {
            if bytes[i] == b'"' {
                let mut h = 0usize;
                while h < hashes && i + 1 + h < bytes.len() && bytes[i + 1 + h] == b'#' {
                    h += 1;
                }
                if h == hashes {
                    state.in_raw_string = None;
                    i += 1 + hashes;
                    continue;
                }
            }
            i += 1;
            continue;
        }
        if state.in_string {
            if bytes[i] == b'\\' {
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                state.in_string = false;
            }
            i += 1;
            continue;
        }
        if state.block_comment_depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                state.block_comment_depth += 1;
                i += 2;
                continue;
            }
            if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                state.block_comment_depth -= 1;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }

        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            break;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            state.block_comment_depth = 1;
            i += 2;
            continue;
        }
        if bytes[i] == b'r' {
            let preceded_by_non_prefix_ident = i > 0
                && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_')
                && !(matches!(bytes[i - 1], b'b' | b'c')
                    && (i == 1
                        || !(bytes[i - 2].is_ascii_alphanumeric() || bytes[i - 2] == b'_')));
            if !preceded_by_non_prefix_ident {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j] == b'#' {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'"' {
                    state.in_raw_string = Some(j - (i + 1));
                    i = j + 1;
                    continue;
                }
            }
        }
        if bytes[i] == b'"' {
            state.in_string = true;
            i += 1;
            continue;
        }
        if bytes[i] == b'\'' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
                let mut j = i + 2;
                if j < bytes.len() {
                    j += 1;
                }
                let scan_end = (i + 14).min(bytes.len());
                while j < scan_end && bytes[j] != b'\'' {
                    j += 1;
                }
                if j < scan_end && bytes[j] == b'\'' {
                    i = j + 1;
                    continue;
                }
            } else if i + 1 < bytes.len()
                && bytes[i + 1] != b'\''
                && let Some(ch) = slice[i + 1..].chars().next()
            {
                let close_idx = i + 1 + ch.len_utf8();
                if close_idx < bytes.len() && bytes[close_idx] == b'\'' {
                    i = close_idx + 1;
                    continue;
                }
            }
            i += 1;
            continue;
        }
        if stop_at_zero_brace {
            if bytes[i] == b'{' {
                state.brace_depth += 1;
            } else if bytes[i] == b'}' && state.brace_depth > 0 {
                state.brace_depth -= 1;
                if state.brace_depth == 0 {
                    return Some(i + 1);
                }
            }
        }
        i += 1;
    }
    None
}

/// Strips any open or leading nested `/* ... */` block comments (and surrounding leading
/// whitespace) from `slice`, updating `depth`. Returns the remaining suffix of `slice` (never
/// trimming trailing whitespace, so `raw_line.len() - rem.len()` gives the exact byte offset in
/// `raw_line`). Returns `""` if a block comment remains open at the end of `slice`.
fn strip_leading_block_comments<'a>(mut slice: &'a str, depth: &mut usize) -> &'a str {
    loop {
        if *depth > 0 {
            let bytes = slice.as_bytes();
            let mut i = 0usize;
            while i + 1 < bytes.len() {
                if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    *depth += 1;
                    i += 2;
                    continue;
                }
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    *depth -= 1;
                    i += 2;
                    if *depth == 0 {
                        slice = &slice[i..];
                        break;
                    }
                    continue;
                }
                i += 1;
            }
            if *depth > 0 {
                return "";
            }
        }
        slice = slice.trim_start();
        if let Some(after_open) = slice.strip_prefix("/*") {
            *depth = 1;
            slice = after_open;
        } else {
            return slice;
        }
    }
}

/// Outcome of lexically scanning a Rust `mod <name> ...` header suffix for its opening `{` or
/// terminating `;` while skipping nested `/* ... */` block comments, `//` line comments, and
/// string literals.
enum ModHeaderScan {
    OpenBrace(usize),
    Semicolon(usize),
    NeedNextLine,
}

fn scan_mod_header_for_brace(slice: &str, state: &mut RustBraceLexState) -> ModHeaderScan {
    let bytes = slice.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if let Some(hashes) = state.in_raw_string {
            if bytes[i] == b'"' {
                let mut h = 0usize;
                while h < hashes && i + 1 + h < bytes.len() && bytes[i + 1 + h] == b'#' {
                    h += 1;
                }
                if h == hashes {
                    state.in_raw_string = None;
                    i += 1 + hashes;
                    continue;
                }
            }
            i += 1;
            continue;
        }
        if state.in_string {
            if bytes[i] == b'\\' {
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                state.in_string = false;
            }
            i += 1;
            continue;
        }
        if state.block_comment_depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                state.block_comment_depth += 1;
                i += 2;
                continue;
            }
            if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                state.block_comment_depth -= 1;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }

        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            break;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            state.block_comment_depth = 1;
            i += 2;
            continue;
        }
        if bytes[i] == b'{' {
            return ModHeaderScan::OpenBrace(i);
        }
        if bytes[i] == b';' {
            return ModHeaderScan::Semicolon(i);
        }
        i += 1;
    }
    ModHeaderScan::NeedNextLine
}

/// Returns sorted, disjoint inclusive 1-indexed `(start_line, end_line)` spans for every inline
/// `#[cfg(test)] mod <name> { ... }` block in a Rust file (both top-level and nested inside other
/// modules) in a single linear pass. Standalone `#[cfg(test)]` imports/fields/functions, string
/// and raw-string literals, comments, external `mod foo;` declarations, and production code after
/// each module's closing `}` stay unpenalized.
fn find_cfg_test_mod_ranges(
    lines: &[&str],
    deadline_at: Instant,
    caller_timed_out: Option<&AtomicBool>,
    cancel: &GrepCancel,
) -> Result<Vec<(usize, usize)>, ScanAbort> {
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut pending_cfg_test: Option<usize> = None;
    let mut awaiting_mod_brace = false;
    let mut active_block: Option<(usize, RustBraceLexState)> = None;
    let mut outer_lex = RustBraceLexState {
        brace_depth: 0,
        block_comment_depth: 0,
        in_string: false,
        in_raw_string: None,
    };

    for (idx, &raw_line) in lines.iter().enumerate() {
        if (idx & 255) == 0 {
            check_scan_abort(deadline_at, caller_timed_out, cancel)?;
        }
        let line_no = idx + 1;

        if let Some((start_line, mut lex)) = active_block.take() {
            if let Some(after_close) = advance_rust_braces(raw_line, &mut lex, true) {
                ranges.push((start_line, line_no));
                outer_lex = RustBraceLexState {
                    brace_depth: 0,
                    block_comment_depth: 0,
                    in_string: false,
                    in_raw_string: None,
                };
                advance_rust_braces(&raw_line[after_close..], &mut outer_lex, false);
            } else {
                active_block = Some((start_line, lex));
            }
            continue;
        }

        // Ignore lines starting inside an open multiline string or raw string literal.
        if outer_lex.in_string || outer_lex.in_raw_string.is_some() {
            advance_rust_braces(raw_line, &mut outer_lex, false);
            continue;
        }

        let rest = strip_leading_block_comments(raw_line, &mut outer_lex.block_comment_depth);
        if outer_lex.block_comment_depth > 0 || rest.is_empty() || rest.starts_with("//") {
            continue;
        }

        if let Some(start_line) = pending_cfg_test {
            if awaiting_mod_brace {
                if rest.starts_with('{') {
                    pending_cfg_test = None;
                    awaiting_mod_brace = false;
                    let brace_pos = raw_line.len() - rest.len();
                    let mut lex = RustBraceLexState {
                        brace_depth: 0,
                        block_comment_depth: 0,
                        in_string: false,
                        in_raw_string: None,
                    };
                    if let Some(after_close) =
                        advance_rust_braces(&raw_line[brace_pos..], &mut lex, true)
                    {
                        ranges.push((start_line, line_no));
                        advance_rust_braces(
                            &raw_line[brace_pos + after_close..],
                            &mut outer_lex,
                            false,
                        );
                    } else {
                        active_block = Some((start_line, lex));
                    }
                    continue;
                }
                pending_cfg_test = None;
                awaiting_mod_brace = false;
                // Fall through so a fresh `#[cfg(test)]` on this line is still recognized.
            } else if rest.starts_with("#[") {
                // Stay in pending state in O(1) while advancing outer lex state across the
                // attribute in case it opens a multiline string or block comment.
                advance_rust_braces(rest, &mut outer_lex, false);
                continue;
            } else if SEARCH_CFG_TEST_MOD_RE.is_match(rest) {
                match scan_mod_header_for_brace(rest, &mut outer_lex) {
                    ModHeaderScan::OpenBrace(brace_in_rest) => {
                        pending_cfg_test = None;
                        let brace_pos = (raw_line.len() - rest.len()) + brace_in_rest;
                        let mut lex = RustBraceLexState {
                            brace_depth: 0,
                            block_comment_depth: 0,
                            in_string: false,
                            in_raw_string: None,
                        };
                        if let Some(after_close) =
                            advance_rust_braces(&raw_line[brace_pos..], &mut lex, true)
                        {
                            ranges.push((start_line, line_no));
                            advance_rust_braces(
                                &raw_line[brace_pos + after_close..],
                                &mut outer_lex,
                                false,
                            );
                        } else {
                            active_block = Some((start_line, lex));
                        }
                        continue;
                    }
                    ModHeaderScan::Semicolon(semi_in_rest) => {
                        pending_cfg_test = None;
                        advance_rust_braces(&rest[semi_in_rest + 1..], &mut outer_lex, false);
                        continue;
                    }
                    ModHeaderScan::NeedNextLine => {
                        awaiting_mod_brace = true;
                        continue;
                    }
                }
            } else {
                pending_cfg_test = None;
                // Fall through in case this non-matching line starts a new `#[cfg(test)]` or
                // opens a multiline string/comment.
            }
        }

        let Some(after_attr) = rest.strip_prefix("#[cfg(test)]") else {
            advance_rust_braces(rest, &mut outer_lex, false);
            continue;
        };
        let after = strip_leading_block_comments(after_attr, &mut outer_lex.block_comment_depth);
        if outer_lex.block_comment_depth > 0
            || after.is_empty()
            || after.starts_with("//")
            || after.starts_with("#[")
        {
            pending_cfg_test = Some(line_no);
            awaiting_mod_brace = false;
            if after.starts_with("#[") {
                advance_rust_braces(after, &mut outer_lex, false);
            }
        } else if SEARCH_CFG_TEST_MOD_RE.is_match(after) {
            match scan_mod_header_for_brace(after, &mut outer_lex) {
                ModHeaderScan::OpenBrace(brace_in_after) => {
                    let brace_pos = (raw_line.len() - after.len()) + brace_in_after;
                    let mut lex = RustBraceLexState {
                        brace_depth: 0,
                        block_comment_depth: 0,
                        in_string: false,
                        in_raw_string: None,
                    };
                    if let Some(after_close) =
                        advance_rust_braces(&raw_line[brace_pos..], &mut lex, true)
                    {
                        ranges.push((line_no, line_no));
                        advance_rust_braces(
                            &raw_line[brace_pos + after_close..],
                            &mut outer_lex,
                            false,
                        );
                    } else {
                        active_block = Some((line_no, lex));
                    }
                }
                ModHeaderScan::Semicolon(semi_in_after) => {
                    advance_rust_braces(&after[semi_in_after + 1..], &mut outer_lex, false);
                }
                ModHeaderScan::NeedNextLine => {
                    pending_cfg_test = Some(line_no);
                    awaiting_mod_brace = true;
                }
            }
        } else {
            advance_rust_braces(after, &mut outer_lex, false);
        }
    }

    if let Some((start_line, _)) = active_block {
        ranges.push((start_line, lines.len()));
    }

    Ok(ranges)
}

fn line_in_cfg_test_ranges(ranges: &[(usize, usize)], line_no: usize) -> bool {
    let pos = ranges.partition_point(|&(_, end)| end < line_no);
    pos < ranges.len() && line_no >= ranges[pos].0
}

fn classify_test_or_doc(rel_slash: &str) -> (bool, bool) {
    let lower = rel_slash.to_ascii_lowercase();
    let is_doc = lower.starts_with("docs/")
        || lower.ends_with(".md")
        || lower.ends_with(".txt")
        || lower.ends_with(".rst");
    let padded = format!("/{lower}");
    let is_test = padded.contains("/tests/")
        || lower.starts_with("tests/")
        || lower.ends_with("_tests.rs")
        || lower.ends_with("_test.rs")
        || lower.ends_with("_test.py")
        || lower.ends_with("tests.rs")
        || padded.contains("/test_");
    (is_test, is_doc)
}

#[derive(Clone, Copy)]
struct FileScoreCtx<'a> {
    is_rust_file: bool,
    path_bonus: f64,
    cfg_test_ranges: &'a [(usize, usize)],
    is_test_file: bool,
    is_doc_file: bool,
}

/// Computes the per-line base score and matched-term bitmask in a single pass without quadratic
/// neighbor scans. Multi-term proximity within `±40` lines is applied afterward via an `O(H·T)`
/// sliding window over the precomputed bitmasks.
fn score_match_line_base(
    file: FileScoreCtx<'_>,
    line_no: usize,
    line_text: &str,
    compiled: &CompiledSearchQuery,
) -> (f64, u64) {
    let mut score = 0.0_f64;
    let mut line_lower: Option<String> = None;
    let mut same_line_hits = 0usize;
    let mut term_mask = 0u64;

    let prefilter_lower = compiled.terms.len() > 2;
    let line_is_ascii = line_text.is_ascii();
    if prefilter_lower {
        line_lower = Some(line_text.to_ascii_lowercase());
    }

    for (idx, term) in compiled.terms.iter().enumerate() {
        let mut known_lower_hit = false;
        if prefilter_lower {
            let lower = line_lower
                .as_deref()
                .expect("initialized for multi-term prefilter");
            if !term.word_only || line_is_ascii {
                if !lower.contains(&term.lower) {
                    continue;
                }
                known_lower_hit = true;
            }
        }
        let exact = term
            .word_re
            .as_ref()
            .is_some_and(|re| re.is_match(line_text));
        if exact {
            score += term.weight * 1.5;
            same_line_hits += 1;
            if idx < 64 {
                term_mask |= 1u64 << idx;
            }
        } else if !term.word_only {
            let matched_lower = known_lower_hit || {
                let lower = line_lower.get_or_insert_with(|| line_text.to_ascii_lowercase());
                lower.contains(&term.lower)
            };
            if matched_lower {
                score += term.weight;
                same_line_hits += 1;
                if idx < 64 {
                    term_mask |= 1u64 << idx;
                }
            }
        }
    }

    if compiled.terms.is_empty() || same_line_hits == 0 {
        score += 12.0;
    }
    if same_line_hits >= 2 {
        score += (same_line_hits as f64) * 14.0;
    }
    if let Some(phrase) = compiled.exact_phrase_lower.as_deref() {
        let lower = line_lower.get_or_insert_with(|| line_text.to_ascii_lowercase());
        if lower.contains(phrase) {
            score += 24.0;
        }
    }

    let trimmed_line = line_text.trim_start();
    let is_comment = trimmed_line.starts_with("//")
        || trimmed_line.starts_with("/*")
        || trimmed_line.starts_with("* ")
        || (trimmed_line.starts_with('#') && !trimmed_line.starts_with("#["));
    if is_comment {
        score -= 16.0;
    }

    if let Some(caps) = SEARCH_PRIMARY_DEF_RE.captures(line_text) {
        if compiled.terms.is_empty() {
            score += 32.0;
        } else {
            let defined_lower = caps[1].to_ascii_lowercase();
            let defines_query_term = compiled
                .terms
                .iter()
                .any(|t| defined_lower == t.lower || (!t.word_only && defined_lower.contains(&t.lower)));
            if defines_query_term {
                score += 32.0;
            } else {
                score += 8.0;
            }
        }
    } else if SEARCH_IMPL_DEF_RE.is_match(line_text) {
        score += 14.0;
    } else if SEARCH_PUB_ITEM_RE.is_match(line_text) {
        score += 12.0;
    }

    score += file.path_bonus;

    if file.is_doc_file && !compiled.want_doc {
        score -= 14.0;
    }
    if (file.is_test_file || SEARCH_TEST_FN_RE.is_match(line_text)) && !compiled.want_test {
        score -= 24.0;
    }
    if !compiled.want_test
        && file.is_rust_file
        && line_in_cfg_test_ranges(file.cfg_test_ranges, line_no)
    {
        score -= 20.0;
    }

    (score, term_mask)
}

fn decimal_digits(mut n: usize) -> usize {
    let mut digits = 1;
    while n >= 10 {
        n /= 10;
        digits += 1;
    }
    digits
}

/// Exact byte length of `--- {path}:{start_line}-{end_line} (match L{match_line}) ---\n`.
fn hunk_header_len(
    path_len: usize,
    start_line: usize,
    end_line: usize,
    match_line: usize,
) -> usize {
    4 + path_len
        + 1
        + decimal_digits(start_line)
        + 1
        + decimal_digits(end_line)
        + 9
        + decimal_digits(match_line)
        + 6
}

fn format_hunk_line(line_no: usize, raw_line: &str) -> String {
    let clamped = clamp_chars(raw_line, SEARCH_MAX_LINE_DISPLAY_CHARS);
    format!("L{line_no}: {clamped}\n")
}

/// Per-scan bounds and cancellation state passed through `scan_file_for_hunks` and
/// `build_hunk_from_region`.
#[derive(Clone, Copy)]
struct SearchScanConfig<'a> {
    context_lines: usize,
    max_hunk_bytes: usize,
    max_regions_to_emit: usize,
    deadline_at: Instant,
    caller_timed_out: &'a AtomicBool,
    cancel: &'a GrepCancel,
}

/// Lazily expands outward from `region.primary_line` within `[allowed_lines.0, allowed_lines.1]`,
/// formatting rows only as they are admitted to `scan.max_hunk_bytes` (including the rendered hunk
/// header). Temporary formatting work is strictly proportional to the emitted byte budget.
fn build_hunk_from_region(
    rel_slash: &str,
    lines: &[&str],
    region: &CandidateRegion,
    allowed_lines: (usize, usize),
    scan: SearchScanConfig<'_>,
    compiled: &CompiledSearchQuery,
) -> Option<SearchHunk> {
    let (allowed_min_line, allowed_max_line) = allowed_lines;
    let context_lines = scan.context_lines;
    let max_hunk_bytes = scan.max_hunk_bytes;
    let total_lines = lines.len();
    if total_lines == 0
        || region.primary_line < allowed_min_line
        || region.primary_line > allowed_max_line
        || region.primary_line == 0
        || region.primary_line > total_lines
    {
        return None;
    }

    let region_min = region.min_line.clamp(allowed_min_line, region.primary_line);
    let region_max = region.max_line.clamp(region.primary_line, allowed_max_line);
    let span = region_max.saturating_sub(region_min);
    let (raw_start, raw_end) = if span >= context_lines.saturating_mul(2) {
        let margin = 3.min(context_lines);
        (
            region_min.saturating_sub(margin).max(1),
            region_max.saturating_add(margin).min(total_lines),
        )
    } else {
        (
            region_min.saturating_sub(context_lines).max(1),
            region_max.saturating_add(context_lines).min(total_lines),
        )
    };
    let win_start = raw_start.max(allowed_min_line);
    let win_end = raw_end.min(allowed_max_line).min(total_lines);

    let mut lo = region.primary_line;
    let mut hi = region.primary_line;
    let primary_header_len = hunk_header_len(rel_slash.len(), lo, hi, region.primary_line);
    if max_hunk_bytes <= primary_header_len {
        return None;
    }

    let mut primary_row = format_hunk_line(lo, lines[lo - 1]);
    let mut chosen: VecDeque<(usize, String)> = VecDeque::new();
    if primary_header_len + primary_row.len() > max_hunk_bytes {
        let single_budget = max_hunk_bytes - primary_header_len;
        let cut = floor_char_boundary(&primary_row, single_budget.saturating_sub(1));
        let mut single = primary_row[..cut].to_owned();
        if !single.ends_with('\n') && single.len() < single_budget {
            single.push('\n');
        }
        if single.is_empty() {
            return None;
        }
        primary_row = single;
        chosen.push_back((lo, primary_row));
    } else {
        let mut body_bytes = primary_row.len();
        chosen.push_back((lo, primary_row));

        let mut expand_within = |min_bound: usize, max_bound: usize| {
            let mut can_right = hi < max_bound;
            let mut can_left = lo > min_bound;
            while can_right || can_left {
                let mut progressed = false;
                if can_right {
                    let next_ln = hi + 1;
                    let next_row = format_hunk_line(next_ln, lines[next_ln - 1]);
                    let next_hdr =
                        hunk_header_len(rel_slash.len(), lo, next_ln, region.primary_line);
                    if next_hdr + body_bytes + next_row.len() <= max_hunk_bytes {
                        hi = next_ln;
                        body_bytes += next_row.len();
                        chosen.push_back((next_ln, next_row));
                        progressed = true;
                        can_right = hi < max_bound;
                    } else {
                        can_right = false;
                    }
                }
                if can_left {
                    let prev_ln = lo - 1;
                    let prev_row = format_hunk_line(prev_ln, lines[prev_ln - 1]);
                    let prev_hdr =
                        hunk_header_len(rel_slash.len(), prev_ln, hi, region.primary_line);
                    if prev_hdr + body_bytes + prev_row.len() <= max_hunk_bytes {
                        lo = prev_ln;
                        body_bytes += prev_row.len();
                        chosen.push_front((prev_ln, prev_row));
                        progressed = true;
                        can_left = lo > min_bound;
                    } else {
                        can_left = false;
                    }
                }
                if !progressed {
                    break;
                }
            }
        };

        // Prioritize merged match lines before surrounding context so high-value hits are not
        // dropped when a hunk hits `max_hunk_bytes`.
        expand_within(region_min, region_max);
        expand_within(win_start, win_end);
    }

    let chosen_vec: Vec<(usize, String)> = chosen.into_iter().collect();
    let mut final_score = region.score;
    if compiled.terms.len() > 1 {
        let joined_lower: String = chosen_vec
            .iter()
            .map(|(_, row)| row.to_ascii_lowercase())
            .collect();
        let joined_is_ascii = joined_lower.is_ascii();
        for term in &compiled.terms {
            if term.word_only {
                if (!joined_is_ascii || joined_lower.contains(&term.lower))
                    && term.word_re.as_ref().is_some_and(|re| re.is_match(&joined_lower))
                {
                    final_score += 10.0;
                }
            } else if joined_lower.contains(&term.lower) {
                final_score += 10.0;
            }
        }
    }

    Some(SearchHunk {
        path: rel_slash.to_owned(),
        start_line: chosen_vec.first()?.0,
        end_line: chosen_vec.last()?.0,
        match_line: region.primary_line,
        score: final_score,
        lines: chosen_vec,
    })
}

/// Reads up to `SEARCH_MAX_FILE_BYTES` from `disk_path` in bounded chunks while polling
/// `deadline_at`, `caller_timed_out`, and `cancel` between chunks.
fn read_file_bounded_with_budget(
    disk_path: &Path,
    deadline_at: Instant,
    caller_timed_out: &AtomicBool,
    cancel: &GrepCancel,
) -> Result<Vec<u8>, FileScanResult> {
    if let Err(abort) = check_scan_abort(deadline_at, Some(caller_timed_out), cancel) {
        return Err(match abort {
            ScanAbort::TimedOut => FileScanResult::TimedOut,
            ScanAbort::Cancelled => FileScanResult::Cancelled,
        });
    }
    let meta = fs::metadata(disk_path).map_err(FileScanResult::IoError)?;
    if !meta.is_file() {
        return Err(FileScanResult::NoMatches);
    }
    if meta.len() > SEARCH_MAX_FILE_BYTES {
        return Err(FileScanResult::TooLarge(meta.len()));
    }
    if meta.len() == 0 {
        return Err(FileScanResult::NoMatches);
    }
    let mut file = File::open(disk_path).map_err(FileScanResult::IoError)?;
    let cap = (meta.len() as usize).min(SEARCH_MAX_FILE_BYTES as usize);
    let mut buf = Vec::with_capacity(cap);
    let mut chunk = [0u8; 64 * 1024];
    loop {
        if let Err(abort) = check_scan_abort(deadline_at, Some(caller_timed_out), cancel) {
            return Err(match abort {
                ScanAbort::TimedOut => FileScanResult::TimedOut,
                ScanAbort::Cancelled => FileScanResult::Cancelled,
            });
        }
        let n = file.read(&mut chunk).map_err(FileScanResult::IoError)?;
        if n == 0 {
            break;
        }
        let next_len = (buf.len() + n) as u64;
        if next_len > SEARCH_MAX_FILE_BYTES {
            return Err(FileScanResult::TooLarge(next_len));
        }
        if chunk[..n].contains(&0) {
            return Err(FileScanResult::Binary);
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    if buf.is_empty() {
        return Err(FileScanResult::NoMatches);
    }
    Ok(buf)
}

fn scan_file_for_hunks(
    rel_slash: &str,
    disk_path: &Path,
    compiled: &CompiledSearchQuery,
    scan: SearchScanConfig<'_>,
) -> FileScanResult {
    let context_lines = scan.context_lines;
    let max_regions_to_emit = scan.max_regions_to_emit;
    let deadline_at = scan.deadline_at;
    let caller_timed_out = scan.caller_timed_out;
    let cancel = scan.cancel;
    let bytes =
        match read_file_bounded_with_budget(disk_path, deadline_at, caller_timed_out, cancel) {
            Ok(b) => b,
            Err(early) => return early,
        };
    if let Err(abort) = check_scan_abort(deadline_at, Some(caller_timed_out), cancel) {
        return match abort {
            ScanAbort::TimedOut => FileScanResult::TimedOut,
            ScanAbort::Cancelled => FileScanResult::Cancelled,
        };
    }

    let Ok(text) = std::str::from_utf8(&bytes) else {
        return FileScanResult::InvalidUtf8;
    };
    // For literal mode, `compiled.matcher` contains only escaped non-whitespace terms with no
    // line anchors, so a whole-file prefilter is equivalent to line matching. For regex mode,
    // match directly per line so `^`, `$`, `\A`, `\z`, and CRLF line boundaries see the exact
    // same input used to select and rank result lines.
    if !compiled.is_regex && !compiled.matcher.is_match(text) {
        return FileScanResult::NoMatches;
    }

    let mut matched_indices: Vec<usize> = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if (idx & 255) == 0
            && let Err(abort) = check_scan_abort(deadline_at, Some(caller_timed_out), cancel)
        {
            return match abort {
                ScanAbort::TimedOut => FileScanResult::TimedOut,
                ScanAbort::Cancelled => FileScanResult::Cancelled,
            };
        }
        if compiled.matcher.is_match(line) {
            matched_indices.push(idx);
        }
    }
    if matched_indices.is_empty() {
        return FileScanResult::NoMatches;
    }

    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return FileScanResult::NoMatches;
    }

    let is_rust_file = rel_slash.ends_with(".rs");
    let cfg_test_ranges =
        if is_rust_file && !compiled.want_test && text.contains("#[cfg(test)]") {
            match find_cfg_test_mod_ranges(&lines, deadline_at, Some(caller_timed_out), cancel) {
                Ok(ranges) => ranges,
                Err(ScanAbort::TimedOut) => return FileScanResult::TimedOut,
                Err(ScanAbort::Cancelled) => return FileScanResult::Cancelled,
            }
        } else {
            Vec::new()
        };
    let (is_test_file, is_doc_file) = classify_test_or_doc(rel_slash);
    let rel_lower = rel_slash.to_ascii_lowercase();
    let path_bonus = compiled
        .terms
        .iter()
        .filter(|term| !term.word_only && rel_lower.contains(&term.lower))
        .count() as f64
        * 6.0;
    let file_ctx = FileScoreCtx {
        is_rust_file,
        path_bonus,
        cfg_test_ranges: &cfg_test_ranges,
        is_test_file,
        is_doc_file,
    };

    // Score every matching line across the entire file (bounded at 1 MiB) so common terms near
    // the top cannot mask definitions further down.
    let mut matched: Vec<MatchedLine> = Vec::with_capacity(matched_indices.len());
    for (hit_idx, &line_idx) in matched_indices.iter().enumerate() {
        if (hit_idx & 255) == 0
            && let Err(abort) = check_scan_abort(deadline_at, Some(caller_timed_out), cancel)
        {
            return match abort {
                ScanAbort::TimedOut => FileScanResult::TimedOut,
                ScanAbort::Cancelled => FileScanResult::Cancelled,
            };
        }
        let line_no = line_idx + 1;
        let (score, term_mask) =
            score_match_line_base(file_ctx, line_no, lines[line_idx], compiled);
        matched.push(MatchedLine {
            line_no,
            score,
            term_mask,
        });
    }

    if compiled.terms.len() > 1 {
        let term_count = compiled.terms.len().min(64);
        let mut counts = vec![0usize; term_count];
        let mut left = 0usize;
        let mut right = 0usize;
        for hit_idx in 0..matched.len() {
            if (hit_idx & 255) == 0
                && let Err(abort) = check_scan_abort(deadline_at, Some(caller_timed_out), cancel)
            {
                return match abort {
                    ScanAbort::TimedOut => FileScanResult::TimedOut,
                    ScanAbort::Cancelled => FileScanResult::Cancelled,
                };
            }
            let cur_line_no = matched[hit_idx].line_no;
            while right < matched.len() && matched[right].line_no <= cur_line_no + 40 {
                let mut mask = matched[right].term_mask;
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    if bit < term_count {
                        counts[bit] += 1;
                    }
                    mask &= mask - 1;
                }
                right += 1;
            }
            while left < right && matched[left].line_no + 40 < cur_line_no {
                let mut mask = matched[left].term_mask;
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    if bit < term_count {
                        counts[bit] -= 1;
                    }
                    mask &= mask - 1;
                }
                left += 1;
            }
            let distinct = counts.iter().filter(|&&c| c > 0).count();
            let mut bonus = (distinct as f64) * 12.0;
            if distinct == term_count {
                bonus += 16.0;
            }
            matched[hit_idx].score += bonus;
        }
    }

    matched.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.line_no.cmp(&b.line_no))
    });

    let merge_distance = context_lines.saturating_mul(2).max(1);
    let max_region_span = context_lines.saturating_mul(4).max(80);
    let max_candidate_regions = max_regions_to_emit.saturating_mul(4).max(8);
    let mut regions: Vec<CandidateRegion> = Vec::new();
    for (
        hit_idx,
        MatchedLine {
            line_no: ln,
            score: sc,
            term_mask: mask,
        },
    ) in matched.into_iter().enumerate()
    {
        if (hit_idx & 255) == 0
            && let Err(abort) = check_scan_abort(deadline_at, Some(caller_timed_out), cancel)
        {
            return match abort {
                ScanAbort::TimedOut => FileScanResult::TimedOut,
                ScanAbort::Cancelled => FileScanResult::Cancelled,
            };
        }
        // Merge only when proximity, score/new-term criteria, and span bound all hold; when a
        // nearby merge is declined, keep the hit eligible as a separate candidate region instead
        // of silently dropping it.
        if let Some(existing) = regions.iter_mut().find(|r| {
            if !(ln + merge_distance >= r.min_line && ln <= r.max_line + merge_distance) {
                return false;
            }
            let new_min = r.min_line.min(ln);
            let new_max = r.max_line.max(ln);
            if new_max.saturating_sub(new_min) > max_region_span {
                return false;
            }
            let new_terms = (mask & !r.term_mask).count_ones();
            let close_in_score = if r.score >= 0.0 {
                sc >= r.score * 0.65
            } else {
                sc >= r.score * 1.35
            };
            new_terms > 0 || close_in_score
        }) {
            let new_terms = (mask & !existing.term_mask).count_ones();
            existing.min_line = existing.min_line.min(ln);
            existing.max_line = existing.max_line.max(ln);
            existing.term_mask |= mask;
            if new_terms > 0 {
                existing.score += f64::from(new_terms) * 10.0;
            }
            continue;
        }
        let inside_existing_core = regions
            .iter()
            .any(|r| ln >= r.min_line && ln <= r.max_line);
        if inside_existing_core {
            continue;
        }
        if regions.len() < max_candidate_regions {
            regions.push(CandidateRegion {
                primary_line: ln,
                min_line: ln,
                max_line: ln,
                score: sc,
                term_mask: mask,
            });
        }
    }

    regions.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.primary_line.cmp(&b.primary_line))
    });

    let mut emitted_spans: Vec<(usize, usize)> = Vec::new();
    let mut hunks: Vec<SearchHunk> = Vec::new();
    for region in &regions {
        if hunks.len() >= max_regions_to_emit {
            break;
        }
        if let Err(abort) = check_scan_abort(deadline_at, Some(caller_timed_out), cancel) {
            return match abort {
                ScanAbort::TimedOut => FileScanResult::TimedOut,
                ScanAbort::Cancelled => FileScanResult::Cancelled,
            };
        }
        if emitted_spans
            .iter()
            .any(|&(s, e)| region.primary_line >= s && region.primary_line <= e)
        {
            continue;
        }
        let allowed_min_line = emitted_spans
            .iter()
            .filter(|&&(_, e)| e < region.primary_line)
            .map(|&(_, e)| e + 1)
            .max()
            .unwrap_or(1);
        let allowed_max_line = emitted_spans
            .iter()
            .filter(|&&(s, _)| s > region.primary_line)
            .map(|&(s, _)| s - 1)
            .min()
            .unwrap_or(lines.len());
        if let Some(hunk) = build_hunk_from_region(
            rel_slash,
            &lines,
            region,
            (allowed_min_line, allowed_max_line),
            scan,
            compiled,
        ) {
            emitted_spans.push((hunk.start_line, hunk.end_line));
            hunks.push(hunk);
        }
    }

    // `matched_indices` is guaranteed non-empty here, so return `Matched(hunks)` even when every
    // hunk header exceeded `max_hunk_bytes` so the caller emits a budget-omitted notice rather
    // than falsely reporting "No matches found".
    FileScanResult::Matched(hunks)
}

fn format_hunk_block(hunk: &SearchHunk, byte_budget: Option<usize>) -> String {
    if let Some(limit) = byte_budget {
        let primary_pos = hunk
            .lines
            .iter()
            .position(|(ln, _)| *ln == hunk.match_line)
            .unwrap_or(0);
        let primary_ln = hunk.lines[primary_pos].0;
        let primary_hdr_len =
            hunk_header_len(hunk.path.len(), primary_ln, primary_ln, hunk.match_line);
        if limit <= primary_hdr_len {
            return String::new();
        }
        let mut lo = primary_pos;
        let mut hi = primary_pos;
        let mut body_bytes = hunk.lines[primary_pos].1.len();
        if primary_hdr_len + body_bytes > limit {
            let exact_header = format!(
                "--- {}:{}-{} (match L{}) ---\n",
                hunk.path, primary_ln, primary_ln, hunk.match_line
            );
            debug_assert_eq!(exact_header.len(), primary_hdr_len);
            let single_budget = limit.saturating_sub(exact_header.len());
            if single_budget == 0 {
                return String::new();
            }
            let cut = floor_char_boundary(
                &hunk.lines[primary_pos].1,
                single_budget.saturating_sub(1),
            );
            let mut single = hunk.lines[primary_pos].1[..cut].to_owned();
            if !single.ends_with('\n') && single.len() < single_budget {
                single.push('\n');
            }
            if single.is_empty() {
                return String::new();
            }
            let out = format!("{exact_header}{single}");
            debug_assert!(out.len() <= limit);
            return out;
        }
        loop {
            let mut progressed = false;
            if hi + 1 < hunk.lines.len() {
                let next_end = hunk.lines[hi + 1].0;
                let next_hdr = hunk_header_len(
                    hunk.path.len(),
                    hunk.lines[lo].0,
                    next_end,
                    hunk.match_line,
                );
                let next_len = hunk.lines[hi + 1].1.len();
                if next_hdr + body_bytes + next_len <= limit {
                    hi += 1;
                    body_bytes += next_len;
                    progressed = true;
                }
            }
            if lo > 0 {
                let prev_start = hunk.lines[lo - 1].0;
                let prev_hdr = hunk_header_len(
                    hunk.path.len(),
                    prev_start,
                    hunk.lines[hi].0,
                    hunk.match_line,
                );
                let prev_len = hunk.lines[lo - 1].1.len();
                if prev_hdr + body_bytes + prev_len <= limit {
                    lo -= 1;
                    body_bytes += prev_len;
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
        let start_line = hunk.lines[lo].0;
        let end_line = hunk.lines[hi].0;
        let mut out = format!(
            "--- {}:{}-{} (match L{}) ---\n",
            hunk.path, start_line, end_line, hunk.match_line
        );
        debug_assert_eq!(
            out.len(),
            hunk_header_len(hunk.path.len(), start_line, end_line, hunk.match_line)
        );
        for (_, row) in &hunk.lines[lo..=hi] {
            out.push_str(row);
        }
        debug_assert!(out.len() <= limit);
        out
    } else {
        let mut out = format!(
            "--- {}:{}-{} (match L{}) ---\n",
            hunk.path, hunk.start_line, hunk.end_line, hunk.match_line
        );
        debug_assert_eq!(
            out.len(),
            hunk_header_len(hunk.path.len(), hunk.start_line, hunk.end_line, hunk.match_line)
        );
        for (_, row) in &hunk.lines {
            out.push_str(row);
        }
        out
    }
}

fn compare_search_hunks(a: &SearchHunk, b: &SearchHunk) -> std::cmp::Ordering {
    b.score
        .total_cmp(&a.score)
        .then_with(|| a.path.cmp(&b.path))
        .then_with(|| a.start_line.cmp(&b.start_line))
}

struct TopHunks {
    hunks: Vec<SearchHunk>,
    retain_limit: usize,
}

impl TopHunks {
    fn new(max_hunks: usize) -> Self {
        let retain_limit = max_hunks.saturating_mul(4).max(32);
        Self {
            hunks: Vec::new(),
            retain_limit,
        }
    }

    fn extend(&mut self, incoming: Vec<SearchHunk>) {
        self.hunks.extend(incoming);
        if self.hunks.len() > self.retain_limit.saturating_mul(2) {
            self.hunks.sort_by(compare_search_hunks);
            self.hunks.truncate(self.retain_limit);
        }
    }

    fn snapshot_sorted(&self) -> Vec<SearchHunk> {
        let mut hunks = self.hunks.clone();
        hunks.sort_by(compare_search_hunks);
        hunks
    }
}

struct CandidateScanCtx<'a> {
    boilerplate: &'a BoilerplateFilter,
    glob_matcher: Option<&'a ignore::overrides::Override>,
    compiled: &'a CompiledSearchQuery,
    context_lines: usize,
    max_hunks: usize,
    max_hunk_bytes: usize,
    deadline_at: Instant,
    caller_timed_out: &'a AtomicBool,
    cancel: &'a GrepCancel,
    timed_out: &'a AtomicBool,
    cancelled: &'a AtomicBool,
    candidate_files: &'a AtomicU64,
    top_hunks: &'a Mutex<TopHunks>,
}

/// Scans one candidate file discovered during a directory walk. Returns `WalkState::Quit` if
/// cancellation or the search deadline triggers during the scan.
fn maybe_scan_candidate_file(
    ctx: &CandidateScanCtx<'_>,
    display_rel: &Path,
    resolve_disk_path: impl FnOnce() -> Option<PathBuf>,
) -> WalkState {
    if ctx.cancel.is_cancelled() {
        ctx.cancelled.store(true, Ordering::Relaxed);
        return WalkState::Quit;
    }
    if ctx.caller_timed_out.load(Ordering::Relaxed) || Instant::now() >= ctx.deadline_at {
        ctx.timed_out.store(true, Ordering::Relaxed);
        return WalkState::Quit;
    }
    let rel_slash = grep_display_path(display_rel);
    if ctx.boilerplate.should_skip(&rel_slash) {
        return WalkState::Continue;
    }
    if !glob_allows_file(ctx.glob_matcher, display_rel) {
        return WalkState::Continue;
    }
    let Some(disk_path) = resolve_disk_path() else {
        return WalkState::Continue;
    };
    match scan_file_for_hunks(
        &rel_slash,
        &disk_path,
        ctx.compiled,
        SearchScanConfig {
            context_lines: ctx.context_lines,
            max_hunk_bytes: ctx.max_hunk_bytes,
            max_regions_to_emit: ctx.max_hunks,
            deadline_at: ctx.deadline_at,
            caller_timed_out: ctx.caller_timed_out,
            cancel: ctx.cancel,
        },
    ) {
        FileScanResult::Matched(hunks) => {
            if !hunks.is_empty() {
                ctx.top_hunks.lock().unwrap().extend(hunks);
            }
            ctx.candidate_files.fetch_add(1, Ordering::Release);
            WalkState::Continue
        }
        FileScanResult::TimedOut => {
            ctx.timed_out.store(true, Ordering::Relaxed);
            WalkState::Quit
        }
        FileScanResult::Cancelled => {
            ctx.cancelled.store(true, Ordering::Relaxed);
            WalkState::Quit
        }
        FileScanResult::NoMatches
        | FileScanResult::TooLarge(_)
        | FileScanResult::Binary
        | FileScanResult::InvalidUtf8
        | FileScanResult::IoError(_) => WalkState::Continue,
    }
}

fn format_deadline_reached_outcome(
    query: &str,
    display_query: &str,
    raw_path: &str,
    matched_files: usize,
    limits: SearchLimits,
) -> ToolOutcome {
    let display_path = clamp_chars(raw_path, 256);
    let mut content = if matched_files > 0 {
        format!(
            "Search deadline ({}ms) reached for query {:?} in {} ({matched_files} matching files found).",
            limits.deadline.as_millis(),
            display_query,
            display_path
        )
    } else {
        format!(
            "Search deadline ({}ms) reached before finding matches for query {:?} in {}.",
            limits.deadline.as_millis(),
            display_query,
            display_path
        )
    };
    if content.len() > limits.max_total_bytes {
        let cut = floor_char_boundary(&content, limits.max_total_bytes);
        content.truncate(cut);
    }
    debug_assert!(content.len() <= limits.max_total_bytes);
    ToolOutcome {
        content,
        image_urls: Vec::new(),
        is_error: false,
        summary: format!("{} (deadline reached)", clamp_chars(query, 48)),
        diff: None,
        spill_log_path: None,
        elapsed_ms: 0,
        inspected_paths: Vec::new(),
        shell_disposition: None,
    }
}

fn format_no_matches_outcome(
    query: &str,
    display_query: &str,
    raw_path: &str,
    did_timeout: bool,
    limits: SearchLimits,
) -> ToolOutcome {
    if did_timeout {
        return format_deadline_reached_outcome(query, display_query, raw_path, 0, limits);
    }
    let display_path = clamp_chars(raw_path, 256);
    let mut content = format!(
        "No matches found for query {:?} in {}.",
        display_query, display_path
    );
    if content.len() > limits.max_total_bytes {
        let cut = floor_char_boundary(&content, limits.max_total_bytes);
        content.truncate(cut);
    }
    debug_assert!(content.len() <= limits.max_total_bytes);
    ToolOutcome {
        content,
        image_urls: Vec::new(),
        is_error: false,
        summary: format!("{} (0 hunks)", clamp_chars(query, 48)),
        diff: None,
        spill_log_path: None,
        elapsed_ms: 0,
        inspected_paths: Vec::new(),
        shell_disposition: None,
    }
}

fn format_budget_omitted_outcome(
    query: &str,
    matched_files: usize,
    did_timeout: bool,
    limits: SearchLimits,
) -> ToolOutcome {
    let timeout_note = if did_timeout {
        format!(
            " (search deadline {}ms reached)",
            limits.deadline.as_millis()
        )
    } else {
        String::new()
    };
    let effective_budget = limits.max_total_bytes.min(limits.max_hunk_bytes);
    let mut content = format!(
        "[search_code: matched {matched_files} files, but no hunk fit within {effective_budget} bytes]{timeout_note}"
    );
    if content.len() > limits.max_total_bytes {
        let cut = floor_char_boundary(&content, limits.max_total_bytes);
        content.truncate(cut);
    }
    debug_assert!(content.len() <= limits.max_total_bytes);
    ToolOutcome {
        content,
        image_urls: Vec::new(),
        is_error: false,
        summary: format!(
            "{} (0 hunks shown; {matched_files} files matched)",
            clamp_chars(query, 48)
        ),
        diff: None,
        spill_log_path: None,
        elapsed_ms: 0,
        inspected_paths: Vec::new(),
        shell_disposition: None,
    }
}

fn run_search_code(req: SearchCodeRequest) -> Result<ToolOutcome, String> {
    let deadline_at = req.deadline_at;
    let caller_timed_out = req.caller_timed_out;
    if req.cancel.is_cancelled() {
        return Err("search_code cancelled".into());
    }
    let compiled = Arc::new(compile_search_query(&req.query, req.use_regex)?);
    let target = resolve_workspace_search_target(
        &req.repo_root,
        req.overlay.as_ref(),
        &req.raw_path,
        "search_code",
    )?;

    // Compile globs against the canonical repository root once so single-file, lower-layer, and
    // upper-layer searches all evaluate the same repository-relative patterns.
    let glob_matcher = grep_overrides(&target.canon_root, req.glob.as_ref().map(std::slice::from_ref))?
        .map(Arc::new);

    let timed_out = Arc::new(AtomicBool::new(false));
    let cancelled = Arc::new(AtomicBool::new(false));
    let candidate_files = req.candidate_files;
    let top_hunks = req.top_hunks;

    if let Err(abort) = check_scan_abort(deadline_at, Some(caller_timed_out.as_ref()), &req.cancel)
    {
        match abort {
            ScanAbort::TimedOut => timed_out.store(true, Ordering::Relaxed),
            ScanAbort::Cancelled => return Err("search_code cancelled".into()),
        }
    } else if let Some(file_path) = target.single_file.as_deref() {
        let rel_slash = grep_display_path(&target.rel_root);
        if glob_allows_file(glob_matcher.as_deref(), &target.rel_root) {
            match scan_file_for_hunks(
                &rel_slash,
                file_path,
                &compiled,
                SearchScanConfig {
                    context_lines: req.context_lines,
                    max_hunk_bytes: req.limits.max_hunk_bytes,
                    max_regions_to_emit: req.max_hunks,
                    deadline_at,
                    caller_timed_out: caller_timed_out.as_ref(),
                    cancel: &req.cancel,
                },
            ) {
                FileScanResult::Matched(hunks) => {
                    if !hunks.is_empty() {
                        top_hunks.lock().unwrap().extend(hunks);
                    }
                    candidate_files.fetch_add(1, Ordering::Release);
                }
                FileScanResult::NoMatches => {}
                FileScanResult::TimedOut => {
                    timed_out.store(true, Ordering::Relaxed);
                }
                FileScanResult::Cancelled => {
                    return Err("search_code cancelled".into());
                }
                FileScanResult::TooLarge(size) => {
                    return Err(format!(
                        "search_code skipped {rel_slash}: file size ({size} bytes) exceeds the 1 MiB ({SEARCH_MAX_FILE_BYTES} bytes) per-file limit"
                    ));
                }
                FileScanResult::Binary => {
                    return Err(format!("search_code skipped {rel_slash}: binary file"));
                }
                FileScanResult::InvalidUtf8 => {
                    return Err(format!(
                        "search_code skipped {rel_slash}: file is not valid UTF-8"
                    ));
                }
                FileScanResult::IoError(err) => {
                    return Err(format!("failed to read {rel_slash}: {err}"));
                }
            }
        }
    } else {
        let upper_has_changes = target.upper_for_resolve.as_deref().is_some_and(|u| {
            target.root_is_opaque
                || fs::read_dir(u)
                    .ok()
                    .and_then(|mut it| it.next())
                    .is_some()
        });
        let active_upper = upper_has_changes
            .then_some(target.upper_for_resolve.as_deref())
            .flatten();
        let ignore_eval = match OverlayIgnoreEvaluator::new(
            &target.canon_root,
            active_upper,
            target.root_is_opaque,
            IgnoreLoadBudget::search(deadline_at, &req.cancel, caller_timed_out.as_ref()),
        ) {
            Ok(eval) => Some(Arc::new(eval)),
            Err(ScanAbort::TimedOut) => {
                timed_out.store(true, Ordering::Relaxed);
                None
            }
            Err(ScanAbort::Cancelled) => return Err("search_code cancelled".into()),
        };

        if let Some(ignore_eval) = ignore_eval {
            let boilerplate = Arc::new(BoilerplateFilter::new(
                &target.rel_root,
                &target.walk_rel,
                req.glob.as_deref(),
            ));
            let prune_third_party = !boilerplate.targets_third_party;
            let seen_walk_rels: Arc<Mutex<HashSet<PathBuf>>> = Arc::new(Mutex::new(HashSet::new()));

            let lower_walk_dir = if !target.opaque_ancestor {
                let candidate = target.canon_root.join(&target.walk_rel);
                candidate.is_dir().then_some(candidate)
            } else {
                None
            };

            if let Some(lower_dir) = lower_walk_dir {
                let threads = std::thread::available_parallelism()
                    .map(|n| n.get().clamp(2, SEARCH_MAX_WALKER_THREADS))
                    .unwrap_or(2);
                let filter_lower_dir = lower_dir.clone();
                let filter_walk_rel = target.walk_rel.clone();
                let filter_rel_root = target.rel_root.clone();
                let filter_glob = glob_matcher.clone();
                let filter_ignore = Arc::clone(&ignore_eval);
                let filter_timed_out = Arc::clone(&timed_out);
                let filter_cancelled = Arc::clone(&cancelled);
                let filter_caller_timed_out = Arc::clone(&caller_timed_out);
                let filter_cancel = req.cancel.clone();

                let mut lower_builder = WalkBuilder::new(&lower_dir);
                lower_builder
                    .hidden(true)
                    .parents(false)
                    .ignore(false)
                    .git_ignore(false)
                    .git_global(false)
                    .git_exclude(false)
                    .follow_links(false)
                    .threads(threads)
                    .filter_entry(move |entry| {
                        let is_dir = entry.file_type().is_some_and(|ft| ft.is_dir());
                        if filter_cancelled.load(Ordering::Relaxed) || filter_cancel.is_cancelled()
                        {
                            filter_cancelled.store(true, Ordering::Relaxed);
                            return !is_dir;
                        }
                        if filter_timed_out.load(Ordering::Relaxed)
                            || filter_caller_timed_out.load(Ordering::Relaxed)
                            || Instant::now() >= deadline_at
                        {
                            filter_timed_out.store(true, Ordering::Relaxed);
                            return !is_dir;
                        }
                        let Ok(rel) = entry.path().strip_prefix(&filter_lower_dir) else {
                            return true;
                        };
                        if rel.as_os_str().is_empty() {
                            return true;
                        }
                        let display_rel = filter_rel_root.join(rel);
                        let ignore_rel = filter_walk_rel.join(rel);
                        if path_has_git_segment(&display_rel) || path_has_git_segment(&ignore_rel) {
                            return false;
                        }
                        if is_dir {
                            let name = entry.file_name();
                            if is_always_ignored_dir_name(name) {
                                return false;
                            }
                            if prune_third_party && name.eq_ignore_ascii_case("third_party") {
                                return false;
                            }
                            if let Some(ov) = filter_glob.as_deref()
                                && matches!(ov.matched(&display_rel, true), ignore::Match::Ignore(_))
                            {
                                return false;
                            }
                            if filter_ignore.lower_dir_hidden_by_upper(&ignore_rel) {
                                return false;
                            }
                        }
                        match filter_ignore.is_ignored_checked(
                            &ignore_rel,
                            is_dir,
                            IgnoreLoadBudget::search(
                                deadline_at,
                                &filter_cancel,
                                filter_caller_timed_out.as_ref(),
                            ),
                        ) {
                            Ok(ignored) => !ignored,
                            Err(ScanAbort::TimedOut) => {
                                filter_timed_out.store(true, Ordering::Relaxed);
                                !is_dir
                            }
                            Err(ScanAbort::Cancelled) => {
                                filter_cancelled.store(true, Ordering::Relaxed);
                                !is_dir
                            }
                        }
                    });

                let walker = lower_builder.build_parallel();
                let canon_root = Arc::new(target.canon_root.clone());
                let canon_upper_root = target.canon_upper_root.clone().map(Arc::new);
                let upper_for_resolve = target.upper_for_resolve.clone().map(Arc::new);
                let lower_dir_arc = Arc::new(lower_dir);
                let walk_rel_arc = Arc::new(target.walk_rel.clone());
                let rel_root_arc = Arc::new(target.rel_root.clone());
                let root_is_opaque = target.root_is_opaque;
                let active_upper_present = active_upper.is_some();

                walker.run(|| {
                    let compiled = Arc::clone(&compiled);
                    let glob_matcher = glob_matcher.clone();
                    let boilerplate = Arc::clone(&boilerplate);
                    let timed_out = Arc::clone(&timed_out);
                    let cancelled = Arc::clone(&cancelled);
                    let caller_timed_out = Arc::clone(&caller_timed_out);
                    let candidate_files = Arc::clone(&candidate_files);
                    let top_hunks = Arc::clone(&top_hunks);
                    let seen_walk_rels = Arc::clone(&seen_walk_rels);
                    let canon_root = Arc::clone(&canon_root);
                    let canon_upper_root = canon_upper_root.clone();
                    let upper_for_resolve = upper_for_resolve.clone();
                    let lower_dir_arc = Arc::clone(&lower_dir_arc);
                    let walk_rel_arc = Arc::clone(&walk_rel_arc);
                    let rel_root_arc = Arc::clone(&rel_root_arc);
                    let cancel = req.cancel.clone();
                    let context_lines = req.context_lines;
                    let max_hunks = req.max_hunks;
                    let max_hunk_bytes = req.limits.max_hunk_bytes;

                    Box::new(move |entry_res| {
                        if cancelled.load(Ordering::Relaxed) || cancel.is_cancelled() {
                            cancelled.store(true, Ordering::Relaxed);
                            return WalkState::Quit;
                        }
                        if timed_out.load(Ordering::Relaxed)
                            || caller_timed_out.load(Ordering::Relaxed)
                            || Instant::now() >= deadline_at
                        {
                            timed_out.store(true, Ordering::Relaxed);
                            return WalkState::Quit;
                        }
                        let Ok(entry) = entry_res else {
                            return WalkState::Continue;
                        };
                        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
                            return WalkState::Continue;
                        }
                        let entry_path = entry.path();
                        let Ok(rel) = entry_path.strip_prefix(lower_dir_arc.as_ref()) else {
                            return WalkState::Continue;
                        };
                        if rel.as_os_str().is_empty() {
                            return WalkState::Continue;
                        }
                        let display_rel = rel_root_arc.join(rel);
                        let walk_file_rel = walk_rel_arc.join(rel);
                        if path_has_git_segment(&display_rel) || path_has_git_segment(&walk_file_rel)
                        {
                            return WalkState::Continue;
                        }
                        let scan_ctx = CandidateScanCtx {
                            boilerplate: &boilerplate,
                            glob_matcher: glob_matcher.as_deref(),
                            compiled: &compiled,
                            context_lines,
                            max_hunks,
                            max_hunk_bytes,
                            deadline_at,
                            caller_timed_out: caller_timed_out.as_ref(),
                            cancel: &cancel,
                            timed_out: &timed_out,
                            cancelled: &cancelled,
                            candidate_files: &candidate_files,
                            top_hunks: &top_hunks,
                        };
                        maybe_scan_candidate_file(&scan_ctx, &display_rel, || {
                            if active_upper_present {
                                if let Some(upper) = upper_for_resolve.as_deref()
                                    && fs::symlink_metadata(upper.join(&walk_file_rel)).is_ok()
                                {
                                    seen_walk_rels.lock().unwrap().insert(walk_file_rel.clone());
                                }
                                resolve_candidate_file_for_search(
                                    canon_root.as_ref(),
                                    canon_upper_root.as_deref().map(PathBuf::as_path),
                                    upper_for_resolve.as_deref().map(PathBuf::as_path),
                                    root_is_opaque,
                                    &walk_file_rel,
                                    true,
                                )
                                .ok()
                                .filter(|p| p.is_file())
                            } else {
                                Some(entry_path.to_path_buf())
                            }
                        })
                    })
                });
            }

            // Walk files present in the writable overlay upper directory using the same
            // merged-view ignore evaluator (`OverlayIgnoreEvaluator`) under the shared deadline
            // and cancellation.
            if let Some(upper_repo_root) = active_upper
                && !timed_out.load(Ordering::Relaxed)
                && !cancelled.load(Ordering::Relaxed)
            {
                let upper_walk_dir = upper_repo_root.join(&target.walk_rel);
                if upper_walk_dir.is_dir() {
                    let seen_snapshot = std::mem::take(&mut *seen_walk_rels.lock().unwrap());
                    let filter_upper_dir = upper_walk_dir.clone();
                    let filter_walk_rel = target.walk_rel.clone();
                    let filter_rel_root = target.rel_root.clone();
                    let filter_glob = glob_matcher.clone();
                    let filter_eval = Arc::clone(&ignore_eval);
                    let filter_timed_out = Arc::clone(&timed_out);
                    let filter_cancelled = Arc::clone(&cancelled);
                    let filter_caller_timed_out = Arc::clone(&caller_timed_out);
                    let filter_cancel = req.cancel.clone();

                    let mut upper_builder = WalkBuilder::new(&upper_walk_dir);
                    upper_builder
                        .hidden(true)
                        .parents(false)
                        .ignore(false)
                        .git_ignore(false)
                        .git_global(false)
                        .git_exclude(false)
                        .follow_links(false)
                        .threads(1)
                        .filter_entry(move |entry| {
                            let is_dir = entry.file_type().is_some_and(|ft| ft.is_dir());
                            if filter_cancelled.load(Ordering::Relaxed)
                                || filter_cancel.is_cancelled()
                            {
                                filter_cancelled.store(true, Ordering::Relaxed);
                                return !is_dir;
                            }
                            if filter_timed_out.load(Ordering::Relaxed)
                                || filter_caller_timed_out.load(Ordering::Relaxed)
                                || Instant::now() >= deadline_at
                            {
                                filter_timed_out.store(true, Ordering::Relaxed);
                                return !is_dir;
                            }
                            let Ok(rel) = entry.path().strip_prefix(&filter_upper_dir) else {
                                return true;
                            };
                            if rel.as_os_str().is_empty() {
                                return true;
                            }
                            let display_rel = filter_rel_root.join(rel);
                            let ignore_rel = filter_walk_rel.join(rel);
                            if path_has_git_segment(&display_rel)
                                || path_has_git_segment(&ignore_rel)
                            {
                                return false;
                            }
                            if is_dir {
                                let name = entry.file_name();
                                if is_always_ignored_dir_name(name) {
                                    return false;
                                }
                                if prune_third_party && name.eq_ignore_ascii_case("third_party") {
                                    return false;
                                }
                                if let Some(ov) = filter_glob.as_deref()
                                    && matches!(
                                        ov.matched(&display_rel, true),
                                        ignore::Match::Ignore(_)
                                    )
                                {
                                    return false;
                                }
                            }
                            match filter_eval.is_ignored_checked(
                                &ignore_rel,
                                is_dir,
                                IgnoreLoadBudget::search(
                                    deadline_at,
                                    &filter_cancel,
                                    filter_caller_timed_out.as_ref(),
                                ),
                            ) {
                                Ok(ignored) => !ignored,
                                Err(ScanAbort::TimedOut) => {
                                    filter_timed_out.store(true, Ordering::Relaxed);
                                    !is_dir
                                }
                                Err(ScanAbort::Cancelled) => {
                                    filter_cancelled.store(true, Ordering::Relaxed);
                                    !is_dir
                                }
                            }
                        });

                    let scan_ctx = CandidateScanCtx {
                        boilerplate: &boilerplate,
                        glob_matcher: glob_matcher.as_deref(),
                        compiled: &compiled,
                        context_lines: req.context_lines,
                        max_hunks: req.max_hunks,
                        max_hunk_bytes: req.limits.max_hunk_bytes,
                        deadline_at,
                        caller_timed_out: caller_timed_out.as_ref(),
                        cancel: &req.cancel,
                        timed_out: &timed_out,
                        cancelled: &cancelled,
                        candidate_files: &candidate_files,
                        top_hunks: &top_hunks,
                    };
                    for entry_res in upper_builder.build() {
                        if cancelled.load(Ordering::Relaxed) || req.cancel.is_cancelled() {
                            cancelled.store(true, Ordering::Relaxed);
                            break;
                        }
                        if timed_out.load(Ordering::Relaxed)
                            || caller_timed_out.load(Ordering::Relaxed)
                            || Instant::now() >= deadline_at
                        {
                            timed_out.store(true, Ordering::Relaxed);
                            break;
                        }
                        let Ok(entry) = entry_res else {
                            continue;
                        };
                        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
                            continue;
                        }
                        let Ok(rel) = entry.path().strip_prefix(&upper_walk_dir) else {
                            continue;
                        };
                        if rel.as_os_str().is_empty() {
                            continue;
                        }
                        let walk_file_rel = target.walk_rel.join(rel);
                        if seen_snapshot.contains(&walk_file_rel) {
                            continue;
                        }
                        let display_rel = target.rel_root.join(rel);
                        if path_has_git_segment(&display_rel) || path_has_git_segment(&walk_file_rel)
                        {
                            continue;
                        }
                        if maybe_scan_candidate_file(&scan_ctx, &display_rel, || {
                            resolve_candidate_file_for_search(
                                &target.canon_root,
                                target.canon_upper_root.as_deref(),
                                target.upper_for_resolve.as_deref(),
                                target.root_is_opaque,
                                &walk_file_rel,
                                false,
                            )
                            .ok()
                            .filter(|p| p.is_file())
                        }) == WalkState::Quit
                        {
                            break;
                        }
                    }
                }
            }
        }
    }

    if cancelled.load(Ordering::Relaxed) || req.cancel.is_cancelled() {
        return Err("search_code cancelled".into());
    }

    let did_timeout = timed_out.load(Ordering::Relaxed) || caller_timed_out.load(Ordering::Relaxed);
    let matched_files = candidate_files.load(Ordering::Acquire) as usize;
    let hunks = top_hunks.lock().unwrap().snapshot_sorted();

    #[cfg(test)]
    if let Some(hook) = req.pre_format_hook.as_ref() {
        hook();
    }

    Ok(format_search_code_outcome(
        &req.query,
        &req.raw_path,
        req.max_hunks,
        req.limits,
        matched_files,
        hunks,
        did_timeout,
    ))
}

fn format_search_code_outcome(
    query: &str,
    raw_path: &str,
    max_hunks: usize,
    limits: SearchLimits,
    matched_files: usize,
    hunks: Vec<SearchHunk>,
    did_timeout: bool,
) -> ToolOutcome {
    let display_query = clamp_chars(query, SEARCH_MAX_HEADER_QUERY_CHARS);
    if matched_files == 0 {
        return format_no_matches_outcome(query, &display_query, raw_path, did_timeout, limits);
    }
    if hunks.is_empty() {
        return format_budget_omitted_outcome(query, matched_files, did_timeout, limits);
    }

    let footer = if did_timeout {
        "[search deadline reached; returning best partial matches]\n"
    } else {
        ""
    };
    let mut header_prefix = format!(
        "[search_code: query={:?}, files={matched_files}]\n",
        display_query
    );
    if header_prefix.len() + footer.len() > limits.max_total_bytes {
        let compact = format!("[search_code: files={matched_files}]\n");
        if compact.len() + footer.len() <= limits.max_total_bytes {
            header_prefix = compact;
        } else {
            let max_hdr = limits.max_total_bytes.saturating_sub(footer.len());
            let cut = floor_char_boundary(&header_prefix, max_hdr);
            header_prefix.truncate(cut);
        }
    }
    let envelope_bytes = header_prefix.len() + footer.len();

    let mut selected: Vec<(String, usize, usize)> = Vec::new();
    let mut blocks: Vec<String> = Vec::new();
    let mut inspected: Vec<String> = Vec::new();
    let mut used_bytes = envelope_bytes;

    for hunk in &hunks {
        if selected.len() >= max_hunks {
            break;
        }
        let overlaps = selected.iter().any(|(path, s, e)| {
            path == &hunk.path && !(hunk.end_line < *s || hunk.start_line > *e)
        });
        if overlaps {
            continue;
        }
        let remaining = limits.max_total_bytes.saturating_sub(used_bytes);
        if remaining == 0 {
            break;
        }
        let block_limit = remaining.min(limits.max_hunk_bytes);
        let full_len = hunk_header_len(
            hunk.path.len(),
            hunk.start_line,
            hunk.end_line,
            hunk.match_line,
        ) + hunk.lines.iter().map(|(_, row)| row.len()).sum::<usize>();
        let block = if full_len <= block_limit {
            format_hunk_block(hunk, None)
        } else if selected.is_empty() {
            format_hunk_block(hunk, Some(block_limit))
        } else {
            // Try subsequent smaller candidates instead of abandoning remaining budget.
            continue;
        };
        if block.is_empty() {
            continue;
        }
        debug_assert!(block.len() <= block_limit);
        used_bytes += block.len();
        selected.push((hunk.path.clone(), hunk.start_line, hunk.end_line));
        if !inspected.contains(&hunk.path) {
            inspected.push(hunk.path.clone());
        }
        blocks.push(block);
    }

    if selected.is_empty() {
        return format_budget_omitted_outcome(query, matched_files, did_timeout, limits);
    }

    let mut rendered = String::with_capacity(used_bytes);
    rendered.push_str(&header_prefix);
    for block in blocks {
        rendered.push_str(&block);
    }
    rendered.push_str(footer);
    debug_assert!(
        rendered.len() <= limits.max_total_bytes || footer.len() > limits.max_total_bytes
    );

    ToolOutcome {
        content: rendered,
        image_urls: Vec::new(),
        is_error: false,
        summary: format!(
            "{} ({} hunks in {matched_files} files)",
            clamp_chars(query, 48),
            selected.len()
        ),
        diff: None,
        spill_log_path: None,
        elapsed_ms: 0,
        inspected_paths: inspected,
        shell_disposition: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace::ConflictSpan;
    use tempfile::TempDir;

    fn make_executor() -> (TempDir, TempDir, ToolExecutor) {
        let repo = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        let exec = ToolExecutor::new(repo.path().to_path_buf(), logs.path().to_path_buf());
        (repo, logs, exec)
    }

    #[tokio::test]
    async fn read_handles_ranges_2000_line_cap_64k_byte_cap_and_binary_rejection() {
        let (repo, _logs, mut exec) = make_executor();
        let many_lines: String = (1..=2200).map(|i| format!("line-{i}\n")).collect();
        fs::write(repo.path().join("many.txt"), &many_lines).unwrap();

        let res = exec.read("many.txt", None, None, &AllowAllAuthorizer).await;
        assert!(!res.is_error);
        assert!(res.content.starts_with("[many.txt: lines 1-2000 of 2200]\n"));
        assert!(res.content.contains("L1: line-1\n"));
        assert!(res.content.contains("L2000: line-2000\n"));
        assert!(!res.content.contains("L2001: line-2001"));

        let slice = exec
            .read("many.txt", Some(10), Some(12), &AllowAllAuthorizer)
            .await;
        assert!(!slice.is_error);
        assert!(slice.content.starts_with("[many.txt: lines 10-12 of 2200]\n"));
        assert!(slice.content.contains("L10: line-10\nL11: line-11\nL12: line-12\n"));

        let wide_lines: String = (1..=200)
            .map(|i| format!("row-{i:03}-{}\n", "x".repeat(600)))
            .collect();
        fs::write(repo.path().join("wide.txt"), &wide_lines).unwrap();
        let capped = exec.read("wide.txt", None, None, &AllowAllAuthorizer).await;
        assert!(!capped.is_error);
        assert!(capped.content.len() <= DEFAULT_READ_MAX_BYTES + 128);
        assert!(capped.content.starts_with("[wide.txt: lines 1-"));

        fs::write(repo.path().join("blob.bin"), b"\x7fELF\x00\x01\x02\x03").unwrap();
        let bin = exec.read("blob.bin", None, None, &AllowAllAuthorizer).await;
        assert!(bin.is_error);
        assert!(bin.content.contains("binary file"));
    }

    #[tokio::test]
    async fn grep_searches_ignore_aware_files_in_path_order() {
        let (repo, _logs, mut exec) = make_executor();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::create_dir_all(repo.path().join("target")).unwrap();
        fs::write(repo.path().join(".gitignore"), "target\n").unwrap();
        fs::write(
            repo.path().join("src/beta.rs"),
            "fn beta() {}\nfn needle() {}\n",
        )
        .unwrap();
        fs::write(
            repo.path().join("src/alpha.rs"),
            "// needle\nfn alpha() {}\n",
        )
        .unwrap();
        fs::write(repo.path().join("target/ignored.rs"), "needle\n").unwrap();
        fs::write(repo.path().join(".hidden.rs"), "needle\n").unwrap();
        fs::write(repo.path().join("src/bin.dat"), b"\x00needle").unwrap();
        // A nested ignore file applies to its own directory, as it does for `rg`.
        fs::create_dir_all(repo.path().join("src/gen")).unwrap();
        fs::write(repo.path().join("src/gen/.gitignore"), "generated.rs\n").unwrap();
        fs::write(repo.path().join("src/gen/generated.rs"), "needle\n").unwrap();

        let found = exec.grep("needle", None, None, None, None).await;
        assert!(!found.is_error, "{}", found.content);
        assert_eq!(
            found.content,
            "src/alpha.rs:1:// needle\nsrc/beta.rs:2:fn needle() {}"
        );
        assert_eq!(found.summary, "needle (2 matches in 2 file(s))");

        // A `path` argument narrows the search to that file or directory.
        let narrowed = exec
            .grep("needle", Some("src/beta.rs"), None, None, None)
            .await;
        assert!(!narrowed.is_error, "{}", narrowed.content);
        assert_eq!(narrowed.content, "src/beta.rs:2:fn needle() {}");

        let no_match = exec.grep("absent_symbol", None, None, None, None).await;
        assert!(!no_match.is_error, "{}", no_match.content);
        assert_eq!(no_match.content, "no matches");
        assert_eq!(no_match.summary, "absent_symbol (no matches)");

        // The regex is a Rust regular expression, not a literal: alternations and classes match.
        let regex = exec.grep("fn (alpha|beta)", None, None, None, None).await;
        assert!(!regex.is_error, "{}", regex.content);
        assert!(regex.content.contains("src/alpha.rs:2:fn alpha() {}"));
        assert!(regex.content.contains("src/beta.rs:1:fn beta() {}"));
    }

    #[test]
    fn clip_chars_handles_zero_and_boundary_lengths() {
        assert_eq!(clip_chars("", 0), "");
        assert_eq!(clip_chars("abc", 0), "");
        assert_eq!(clip_chars("abc", 1), "…");
        assert_eq!(clip_chars("a", 1), "a");
        assert_eq!(clip_chars("abc", 3), "abc");
        assert_eq!(clip_chars("abcd", 3), "ab…");
    }

    #[tokio::test]
    async fn grep_caps_pages_clips_lines_and_reports_which_limit_stopped_it() {
        let (repo, _logs, mut exec) = make_executor();
        let lines: String = (1..=6).map(|i| format!("needle line {i}\n")).collect();
        fs::write(repo.path().join("hits.txt"), &lines).unwrap();

        let capped = exec.grep("needle", None, None, Some(2), None).await;
        assert!(!capped.is_error, "{}", capped.content);
        assert!(
            capped
                .content
                .starts_with("hits.txt:1:needle line 1\nhits.txt:2:needle line 2\n")
        );
        assert!(capped.content.ends_with(
            "… stopped at 2 matches; narrow path/glob, raise max_matches, or set offset"
        ));
        assert_eq!(capped.summary, "needle (2+ matches in 1 file(s))");

        // The last page ends without a truncation marker: no further match exists past it.
        let last_page = exec.grep("needle", None, None, Some(2), Some(4)).await;
        assert!(!last_page.is_error, "{}", last_page.content);
        assert!(
            last_page
                .content
                .starts_with("hits.txt:5:needle line 5\nhits.txt:6:needle line 6")
        );
        assert!(!last_page.content.contains("stopped at"));
        assert_eq!(last_page.summary, "needle (2 matches in 1 file(s))");

        let past_end = exec.grep("needle", None, None, Some(2), Some(9)).await;
        assert!(!past_end.is_error, "{}", past_end.content);
        assert_eq!(
            past_end.content,
            "no matches at offset 9: the search found 6 match(es) before it"
        );

        // A matched line wider than GREP_MAX_LINE_CHARS is clipped rather than returned whole.
        let wide = format!("needle {}\n", "x".repeat(900));
        fs::write(repo.path().join("wide.txt"), &wide).unwrap();
        let clipped = exec
            .grep("needle", Some("wide.txt"), None, None, None)
            .await;
        assert!(!clipped.is_error, "{}", clipped.content);
        let match_line = clipped.content.lines().next().unwrap();
        assert!(match_line.ends_with('…'), "{match_line}");
        assert_eq!(
            match_line.chars().count(),
            "wide.txt:1:".chars().count() + GREP_MAX_LINE_CHARS
        );

        // Enough matching lines to exceed GREP_MAX_OUTPUT_BYTES stop on the byte budget.
        let bulk: String = (1..=200)
            .map(|i| format!("needle-{i} {}\n", "y".repeat(400)))
            .collect();
        fs::write(repo.path().join("bulk.txt"), &bulk).unwrap();
        let budgeted = exec
            .grep("needle-", Some("bulk.txt"), None, Some(500), None)
            .await;
        assert!(!budgeted.is_error, "{}", budgeted.content);
        assert!(
            budgeted.content.ends_with(&format!(
                "… stopped at {GREP_MAX_OUTPUT_BYTES} bytes of output; narrow path/glob or set offset"
            )),
            "{}",
            budgeted.content
        );
        assert!(budgeted.content.len() <= GREP_MAX_OUTPUT_BYTES);
    }

    #[tokio::test]
    async fn grep_glob_filters_include_and_exclude_paths() {
        let (repo, _logs, mut exec) = make_executor();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::write(repo.path().join("src/keep.rs"), "needle\n").unwrap();
        fs::write(repo.path().join("src/skip.rs"), "needle\n").unwrap();
        fs::write(repo.path().join("notes.md"), "needle\n").unwrap();

        let included = exec
            .grep("needle", None, Some(&["*.rs".to_owned()]), None, None)
            .await;
        assert!(!included.is_error, "{}", included.content);
        assert!(!included.content.contains("notes.md"));
        assert!(included.content.contains("src/keep.rs:1:needle"));

        let excluded = exec
            .grep(
                "needle",
                None,
                Some(&["*.rs".to_owned(), "!src/skip.rs".to_owned()]),
                None,
                None,
            )
            .await;
        assert!(!excluded.is_error, "{}", excluded.content);
        assert_eq!(excluded.content, "src/keep.rs:1:needle");

        let bad_glob = exec
            .grep("needle", None, Some(&["[".to_owned()]), None, None)
            .await;
        assert!(bad_glob.is_error);
        assert!(
            bad_glob.content.contains("invalid glob"),
            "{}",
            bad_glob.content
        );

        // Direct-file searches must enforce the same glob validation and exclusion rules.
        let excluded_file = exec
            .grep(
                "needle",
                Some("notes.md"),
                Some(&["*.rs".to_owned()]),
                None,
                None,
            )
            .await;
        assert!(!excluded_file.is_error, "{}", excluded_file.content);
        assert_eq!(excluded_file.content, "no matches");

        let bad_glob_file = exec
            .grep("needle", Some("notes.md"), Some(&["[".to_owned()]), None, None)
            .await;
        assert!(bad_glob_file.is_error);
        assert!(
            bad_glob_file.content.contains("invalid glob"),
            "{}",
            bad_glob_file.content
        );
    }

    #[tokio::test]
    async fn grep_overlay_upper_respects_lower_nested_gitignore() {
        let lower = TempDir::new().unwrap();
        let upper = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(lower.path().join("sub")).unwrap();
        fs::write(lower.path().join("sub/.gitignore"), "generated.tmp\n").unwrap();
        fs::write(lower.path().join("sub/kept.rs"), "needle\n").unwrap();
        fs::create_dir_all(upper.path().join("sub")).unwrap();
        fs::write(upper.path().join("sub/generated.tmp"), "needle\n").unwrap();
        fs::write(upper.path().join("sub/new.rs"), "needle\n").unwrap();

        let mut exec = ToolExecutor::new_overlay(
            lower.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: lower.path().to_path_buf(),
                upper_dir: upper.path().to_path_buf(),
                work_dir: upper.path().to_path_buf(),
                merged_dir: upper.path().to_path_buf(),
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let result = exec.grep("needle", None, None, None, None).await;
        assert!(!result.is_error, "{}", result.content);
        assert!(
            result.content.contains("sub/kept.rs:1:needle"),
            "{}",
            result.content
        );
        assert!(
            result.content.contains("sub/new.rs:1:needle"),
            "{}",
            result.content
        );
        assert!(
            !result.content.contains("generated.tmp"),
            "overlay-created file excluded by nested .gitignore must be omitted: {}",
            result.content
        );
    }

    #[tokio::test]
    async fn grep_prunes_git_metadata_even_with_whitelisting_glob_and_in_overlay() {
        let lower = TempDir::new().unwrap();
        let upper = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(lower.path().join(".git")).unwrap();
        fs::write(lower.path().join(".git/config"), "needle-git-lower\n").unwrap();
        fs::create_dir_all(lower.path().join("git~1")).unwrap();
        fs::write(lower.path().join("git~1/config"), "needle-git-alias-lower\n").unwrap();
        fs::write(lower.path().join("kept.rs"), "needle-lower\n").unwrap();
        fs::create_dir_all(upper.path().join(".git")).unwrap();
        fs::write(upper.path().join(".git/config"), "needle-git-upper\n").unwrap();
        fs::create_dir_all(upper.path().join("git~1")).unwrap();
        fs::write(upper.path().join("git~1/config"), "needle-git-alias-upper\n").unwrap();
        fs::write(upper.path().join("upper.rs"), "needle-upper\n").unwrap();

        let mut exec = ToolExecutor::new_overlay(
            lower.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: lower.path().to_path_buf(),
                upper_dir: upper.path().to_path_buf(),
                work_dir: upper.path().to_path_buf(),
                merged_dir: upper.path().to_path_buf(),
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let result = exec
            .grep(
                "needle",
                None,
                Some(&[".git/**".to_owned(), "git~1/**".to_owned(), "*.rs".to_owned()]),
                None,
                None,
            )
            .await;
        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains("kept.rs:1:needle-lower"));
        assert!(result.content.contains("upper.rs:1:needle-upper"));
        assert!(
            !result.content.contains("needle-git"),
            ".git and git~1 metadata must remain excluded even when globs whitelist them: {}",
            result.content
        );
        let direct_overlay_alias = exec
            .grep("needle", Some("git~1/config"), None, None, None)
            .await;
        assert!(
            direct_overlay_alias.is_error,
            "direct overlay grep on git~1 must be rejected: {}",
            direct_overlay_alias.content
        );

        // Non-overlay direct and recursive grep must enforce the same git~1 exclusion.
        let mut plain_exec =
            ToolExecutor::new(lower.path().to_path_buf(), logs.path().to_path_buf());
        let plain_recursive = plain_exec
            .grep("needle", None, None, None, None)
            .await;
        assert!(!plain_recursive.is_error, "{}", plain_recursive.content);
        assert!(plain_recursive.content.contains("kept.rs:1:needle-lower"));
        assert!(
            !plain_recursive.content.contains("needle-git"),
            "non-overlay recursive grep must exclude git~1 alias: {}",
            plain_recursive.content
        );
        let plain_direct = plain_exec
            .grep("needle", Some("git~1/config"), None, None, None)
            .await;
        assert!(
            plain_direct.is_error,
            "non-overlay direct grep on git~1 must be rejected: {}",
            plain_direct.content
        );
    }

    #[tokio::test]
    async fn grep_uses_repo_root_globs_for_subdirectory_and_upper_ignore_rules() {
        let lower = TempDir::new().unwrap();
        let upper = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(lower.path().join("src")).unwrap();
        fs::write(lower.path().join("src/keep.rs"), "needle\n").unwrap();
        fs::write(lower.path().join("src/skip.rs"), "needle\n").unwrap();
        fs::write(upper.path().join(".ignore"), "ignored_by_upper.rs\n").unwrap();
        fs::write(upper.path().join("ignored_by_upper.rs"), "needle\n").unwrap();
        fs::write(upper.path().join("kept_by_upper.rs"), "needle\n").unwrap();

        let mut exec = ToolExecutor::new_overlay(
            lower.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: lower.path().to_path_buf(),
                upper_dir: upper.path().to_path_buf(),
                work_dir: upper.path().to_path_buf(),
                merged_dir: upper.path().to_path_buf(),
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let sub = exec
            .grep("needle", Some("src"), Some(&["!src/skip.rs".to_owned()]), None, None)
            .await;
        assert!(!sub.is_error, "{}", sub.content);
        assert!(sub.content.contains("src/keep.rs:1:needle"), "{}", sub.content);
        assert!(
            !sub.content.contains("src/skip.rs"),
            "repo-relative exclusion must apply when searching a subdirectory: {}",
            sub.content
        );

        let root = exec.grep("needle", None, None, None, None).await;
        assert!(!root.is_error, "{}", root.content);
        assert!(root.content.contains("kept_by_upper.rs:1:needle"), "{}", root.content);
        assert!(
            !root.content.contains("ignored_by_upper.rs"),
            "upper-layer .ignore must exclude upper-layer files: {}",
            root.content
        );
    }

    #[tokio::test]
    async fn grep_stops_when_cancelled() {
        let (repo, _logs, mut exec) = make_executor();
        fs::write(repo.path().join("a.rs"), "needle\n").unwrap();
        let (tx, rx) = tokio::sync::watch::channel(true);
        let outcome = exec
            .grep_with_cancel("needle", None, None, None, None, Some(rx), None)
            .await;
        drop(tx);
        assert!(outcome.is_error);
        assert!(outcome.content.contains("cancelled"), "{}", outcome.content);
    }

    #[tokio::test]
    async fn grep_rejects_outside_paths_and_invalid_arguments() {
        let (repo, _logs, mut exec) = make_executor();
        fs::write(repo.path().join("src.rs"), "needle\n").unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::write(repo.path().join(".git/config"), "needle\n").unwrap();

        let escaped = exec
            .grep("needle", Some("../outside"), None, None, None)
            .await;
        assert!(escaped.is_error);
        assert!(
            escaped.content.contains("outside the repository workspace"),
            "{}",
            escaped.content
        );

        let git = exec
            .grep("needle", Some(".git/config"), None, None, None)
            .await;
        assert!(git.is_error);
        assert!(git.content.contains(".git/"), "{}", git.content);

        let missing = exec
            .grep("needle", Some("no-such-dir"), None, None, None)
            .await;
        assert!(missing.is_error);
        assert!(
            missing.content.contains("does not exist"),
            "{}",
            missing.content
        );

        let bad_regex = exec.grep("needle(", None, None, None, None).await;
        assert!(bad_regex.is_error);
        assert!(
            bad_regex.content.contains("invalid regular expression"),
            "{}",
            bad_regex.content
        );

        let empty_pattern = exec.grep("", None, None, None, None).await;
        assert!(empty_pattern.is_error);
        assert!(empty_pattern.content.contains("pattern must not be empty"));

        let bad_offset = exec.grep("needle", None, None, None, Some(-1)).await;
        assert!(bad_offset.is_error);
        assert!(bad_offset.content.contains("offset must be >= 0"));

        let bad_max = exec.grep("needle", None, None, Some(0), None).await;
        assert!(bad_max.is_error);
        assert!(bad_max.content.contains("max_matches must be >= 1"));
    }

    #[tokio::test]
    async fn grep_json_dispatch_accepts_null_optionals_without_a_safety_screen() {
        let (repo, _logs, mut exec) = make_executor();
        fs::write(repo.path().join("a.rs"), "needle\n").unwrap();

        // The schema's nulls for the optional parameters deserialize, and a read-only worker may
        // call `grep` with an authorizer that denies everything: the search is never screened.
        let read_only = exec
            .execute_readonly_json(
                "call-grep",
                "grep",
                r#"{"pattern":"needle","path":null,"glob":null,"max_matches":null,"offset":null}"#,
                &DenyAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(!read_only.is_error, "{}", read_only.content);
        assert_eq!(read_only.content, "a.rs:1:needle");

        // `path` may be omitted entirely, which searches the repository root.
        let omitted_path = exec
            .execute_json(
                "call-root",
                "grep",
                r#"{"pattern":"needle"}"#,
                &DenyAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(!omitted_path.is_error, "{}", omitted_path.content);
        assert_eq!(omitted_path.content, "a.rs:1:needle");

        // Write tools stay unreachable in read-only workers.
        let denied = exec
            .execute_readonly_json(
                "call-edit",
                "edit",
                "{}",
                &DenyAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(denied.is_error);
        assert!(denied.content.contains("not permitted in scout workers"));
    }

    #[tokio::test]
    async fn grep_sees_overlay_created_and_modified_files_and_prunes_ignored_ones() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::create_dir_all(repo.path().join("deleted_dir")).unwrap();
        fs::write(repo.path().join(".gitignore"), "target\n").unwrap();
        fs::write(repo.path().join("src/keep.rs"), "fn keep() {}\n").unwrap();
        fs::write(
            repo.path().join("deleted_dir/gone.rs"),
            "needle in the deleted directory\n",
        )
        .unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("src")).unwrap();
        fs::create_dir_all(upper_dir.join("deleted_dir")).unwrap();
        fs::create_dir_all(upper_dir.join("target")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        // A file the worker created, one it rewrote, an opaque directory hiding a deleted file,
        // and ignored build output in the upper layer.
        fs::write(upper_dir.join("src/added.rs"), "needle created\n").unwrap();
        fs::write(upper_dir.join("src/keep.rs"), "needle rewritten\n").unwrap();
        mark_overlay_opaque_directory(&upper_dir.join("deleted_dir")).unwrap();
        fs::write(upper_dir.join("target/build.rs"), "needle build output\n").unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let found = exec.grep("needle", None, None, None, None).await;
        assert!(!found.is_error, "{}", found.content);
        assert_eq!(
            found.content,
            "src/added.rs:1:needle created\nsrc/keep.rs:1:needle rewritten"
        );
        assert!(
            !found.content.contains("needle in the deleted directory"),
            "deleted opaque directory must not be searched: {}",
            found.content
        );
        assert!(
            !found.content.contains("needle build output"),
            "ignored build output in the upper layer must not be searched: {}",
            found.content
        );
    }

    #[test]
    fn overlay_grep_respects_global_gitignore_rules() {
        let repo = TempDir::new().unwrap();
        let upper = TempDir::new().unwrap();
        let mut global_builder = ignore::gitignore::GitignoreBuilder::new(repo.path());
        global_builder.add_line(None, "*.log").unwrap();
        let global_ignore = global_builder.build().unwrap();
        let root_ignore = ignore::gitignore::Gitignore::empty();
        let eval = OverlayIgnoreEvaluator::with_ignores(
            repo.path(),
            Some(upper.path()),
            false,
            global_ignore,
            root_ignore,
        );

        assert!(eval.is_ignored(Path::new("src/debug.log"), false));
        assert!(!eval.is_ignored(Path::new("src/keep.rs"), false));
        // Ancestor `src` is cached once with its effective opacity, avoiding repeated xattr checks.
        let cache = eval.dir_cache.lock().unwrap();
        let cached_src = cache.get(Path::new("src")).expect("src should be cached");
        assert!(!cached_src.opaque);
        drop(cache);

        // When root is opaque, descendant cache entries inherit `opaque: true` and hide lower
        // `.gitignore` files without re-reading lower rules.
        fs::create_dir_all(repo.path().join("pkg/sub")).unwrap();
        fs::write(repo.path().join("pkg/.gitignore"), "*.gen\n").unwrap();
        let opaque_eval = OverlayIgnoreEvaluator::with_ignores(
            repo.path(),
            Some(upper.path()),
            true,
            ignore::gitignore::Gitignore::empty(),
            ignore::gitignore::Gitignore::empty(),
        );
        assert!(
            !opaque_eval.is_ignored(Path::new("pkg/sub/out.gen"), false),
            "opaque root must hide lower pkg/.gitignore"
        );
        let opaque_cache = opaque_eval.dir_cache.lock().unwrap();
        assert!(opaque_cache.get(Path::new("pkg")).unwrap().opaque);
        assert!(opaque_cache.get(Path::new("pkg/sub")).unwrap().opaque);
    }

    #[tokio::test]
    async fn grep_honors_upper_ignore_rules_for_lower_files() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::write(repo.path().join("masked.rs"), "needle hidden\n").unwrap();
        fs::write(repo.path().join("revealed.rs"), "needle visible\n").unwrap();
        fs::write(repo.path().join(".ignore"), "revealed.rs\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(&upper_dir).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        // Replacing `.ignore` in the upper layer hides `masked.rs` and un-hides `revealed.rs`.
        fs::write(upper_dir.join(".ignore"), "masked.rs\n").unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );
        let found = exec.grep("needle", None, None, None, None).await;
        assert!(!found.is_error, "{}", found.content);
        assert!(
            found.content.contains("revealed.rs:1:needle visible"),
            "expected upper .ignore override to reveal lower file: {}",
            found.content
        );
        assert!(
            !found.content.contains("masked.rs"),
            "expected upper .ignore rule to hide lower file: {}",
            found.content
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_explicit_path_resolves_overlay_before_lower_symlink() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::write(repo.path().join("original.txt"), "needle from lower target\n").unwrap();
        std::os::unix::fs::symlink(
            repo.path().join("original.txt"),
            repo.path().join("alias.txt"),
        )
        .unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(&upper_dir).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        fs::write(upper_dir.join("alias.txt"), "needle from upper file\n").unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );
        let found = exec.grep("needle", Some("alias.txt"), None, None, None).await;
        assert!(!found.is_error, "{}", found.content);
        assert!(
            found.content.contains("alias.txt:1:needle from upper file"),
            "expected upper regular file to shadow lower symlink: {}",
            found.content
        );
        assert!(
            !found.content.contains("lower target"),
            "must not follow lower symlink shadowed by upper file: {}",
            found.content
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_surfaces_read_error_for_explicit_file() {
        use std::os::unix::fs::PermissionsExt;
        // Root ignores mode 000 read checks, so skip when running as euid 0.
        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        let repo = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        let unreadable = repo.path().join("secret.txt");
        fs::write(&unreadable, "needle\n").unwrap();
        fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o000)).unwrap();

        let mut exec = ToolExecutor::new(repo.path().to_path_buf(), logs.path().to_path_buf());
        let res = exec.grep("needle", Some("secret.txt"), None, None, None).await;
        let _ = fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o644));
        assert!(
            res.is_error,
            "expected read error for unreadable direct file, got: {}",
            res.content
        );
    }

    #[test]
    fn cancellable_reader_stops_unmatched_scan_after_start() {
        use std::io::Read;
        struct DelayedCancelReader {
            reads: usize,
            cancel_tx: tokio::sync::watch::Sender<bool>,
        }
        impl Read for DelayedCancelReader {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.reads += 1;
                if self.reads == 2 {
                    let _ = self.cancel_tx.send(true);
                }
                let fill = b"no matching content here\n".repeat(64);
                let n = fill.len().min(buf.len());
                buf[..n].copy_from_slice(&fill[..n]);
                Ok(n)
            }
        }
        let (tx, rx) = tokio::sync::watch::channel(false);
        let cancel = GrepCancel {
            cancel_rx: Some(rx),
            worker_terminate: None,
        };
        let mut reader = CancellableReader {
            inner: DelayedCancelReader {
                reads: 0,
                cancel_tx: tx,
            },
            cancel: &cancel,
        };
        let mut buf = [0u8; 256];
        assert!(reader.read(&mut buf).is_ok());
        assert!(reader.read(&mut buf).is_ok());
        let err = reader.read(&mut buf).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::Interrupted);
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn grep_skips_overlayfs_leaf_whiteout() {
        let repo = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::write(repo.path().join("src/keep.rs"), "needle keep\n").unwrap();
        fs::write(repo.path().join("src/gone.rs"), "needle deleted\n").unwrap();
        if crate::workspace::OverlayfsBackend::is_available_for(repo.path()).is_err() {
            return;
        }
        use crate::workspace::WorkspaceBackend as _;
        let backend = crate::workspace::OverlayfsBackend;
        let ws = backend.create_branch(repo.path(), 78).unwrap();
        let mut exec = ws.tool_executor(logs.path().to_path_buf());
        let rm_out = exec
            .shell(
                "rm-leaf",
                "rm src/gone.rs",
                None,
                Some(30),
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(!rm_out.is_error, "rm src/gone.rs failed: {}", rm_out.content);

        let found = exec.grep("needle", None, None, None, None).await;
        assert!(!found.is_error, "{}", found.content);
        assert!(found.content.contains("src/keep.rs:1:needle keep"));
        assert!(
            !found.content.contains("needle deleted"),
            "leaf whiteout must hide deleted lower file from grep: {}",
            found.content
        );
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn grep_explicit_path_on_overlay_deleted_target_errors() {
        let repo = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::create_dir_all(repo.path().join("deleted_dir")).unwrap();
        fs::write(repo.path().join("src/gone.rs"), "needle deleted\n").unwrap();
        fs::write(repo.path().join("deleted_dir/inner.rs"), "needle inner\n").unwrap();
        if crate::workspace::OverlayfsBackend::is_available_for(repo.path()).is_err() {
            return;
        }
        use crate::workspace::WorkspaceBackend as _;
        let backend = crate::workspace::OverlayfsBackend;
        let ws = backend.create_branch(repo.path(), 79).unwrap();
        let mut exec = ws.tool_executor(logs.path().to_path_buf());
        let rm_out = exec
            .shell(
                "rm-targets",
                "rm src/gone.rs && rm -rf deleted_dir",
                None,
                Some(30),
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(!rm_out.is_error, "rm failed: {}", rm_out.content);

        let file_res = exec.grep("needle", Some("src/gone.rs"), None, None, None).await;
        assert!(
            file_res.is_error && file_res.content.contains("does not exist"),
            "explicit grep on deleted overlay file must error: {}",
            file_res.content
        );

        let dir_res = exec.grep("needle", Some("deleted_dir"), None, None, None).await;
        assert!(
            dir_res.is_error && dir_res.content.contains("does not exist"),
            "explicit grep on deleted overlay directory must error: {}",
            dir_res.content
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_explicit_path_on_overlay_symlink_escape_or_git_errors() {
        let repo = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::write(repo.path().join(".git/config"), "needle git-secret\n").unwrap();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        let outside_dir = outside.path().join("ext_dir");
        fs::create_dir_all(&outside_dir).unwrap();
        let outside_file = outside_dir.join("secret.txt");
        fs::write(&outside_file, "needle outside-secret\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("src")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        std::os::unix::fs::symlink(&outside_file, upper_dir.join("src/leak.txt")).unwrap();
        std::os::unix::fs::symlink(&outside_dir, upper_dir.join("src/ext_dir")).unwrap();
        std::os::unix::fs::symlink("../../.git/config", upper_dir.join("src/gitcfg")).unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        for target in ["src/leak.txt", "src/ext_dir", "src/gitcfg"] {
            let res = exec.grep("needle", Some(target), None, None, None).await;
            assert!(
                res.is_error && res.content.contains("cannot be searched"),
                "explicit grep on {target} must error instead of reporting no matches: {}",
                res.content
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_explicit_path_on_overlay_symlink_to_lower_file_finds_matches() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::write(repo.path().join("src/target.rs"), "fn needle_hit() {}\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("src")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        std::os::unix::fs::symlink("target.rs", upper_dir.join("src/alias.rs")).unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let res = exec
            .grep("needle_hit", Some("src/alias.rs"), None, None, None)
            .await;
        assert!(!res.is_error, "unexpected error: {}", res.content);
        assert!(
            res.content.contains("src/alias.rs:1:fn needle_hit() {}"),
            "expected match via overlay symlink to lower file, got: {}",
            res.content
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_explicit_path_on_overlay_symlink_to_lower_dir_finds_matches() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src/real")).unwrap();
        fs::write(repo.path().join("src/real/lib.rs"), "fn dir_needle() {}\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("src")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        std::os::unix::fs::symlink("real", upper_dir.join("src/alias")).unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let res = exec
            .grep("dir_needle", Some("src/alias"), None, None, None)
            .await;
        assert!(!res.is_error, "unexpected error: {}", res.content);
        assert!(
            res.content.contains("src/alias/lib.rs:1:fn dir_needle() {}"),
            "expected match via overlay symlink to lower directory, got: {}",
            res.content
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_explicit_path_on_overlay_symlink_to_merged_dir_finds_both_layers() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src/real")).unwrap();
        fs::write(repo.path().join("src/real/old.rs"), "fn needle_old() {}\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("src/real")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        fs::write(upper_dir.join("src/real/new.rs"), "fn needle_new() {}\n").unwrap();
        std::os::unix::fs::symlink("real", upper_dir.join("src/alias")).unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let res = exec
            .grep("needle_", Some("src/alias"), None, None, None)
            .await;
        assert!(!res.is_error, "unexpected error: {}", res.content);
        assert!(
            res.content.contains("src/alias/old.rs:1:fn needle_old() {}")
                && res.content.contains("src/alias/new.rs:1:fn needle_new() {}"),
            "expected matches from both lower and upper layers through symlink, got: {}",
            res.content
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_explicit_path_on_overlay_symlink_shadowing_lower_dir_follows_target() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src/item")).unwrap();
        fs::create_dir_all(repo.path().join("src/real")).unwrap();
        fs::write(repo.path().join("src/item/old.rs"), "fn needle_shadowed() {}\n").unwrap();
        fs::write(repo.path().join("src/real/new.rs"), "fn needle_target() {}\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("src")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        std::os::unix::fs::symlink("real", upper_dir.join("src/item")).unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let res = exec
            .grep("needle_", Some("src/item"), None, None, None)
            .await;
        assert!(!res.is_error, "unexpected error: {}", res.content);
        assert!(
            res.content.contains("src/item/new.rs:1:fn needle_target() {}")
                && !res.content.contains("needle_shadowed"),
            "expected symlink target matches without shadowed lower directory, got: {}",
            res.content
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_overlay_dir_symlink_evaluates_ignore_rules_on_target_dir() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src/real")).unwrap();
        fs::create_dir_all(repo.path().join("src/item")).unwrap();
        fs::write(repo.path().join("src/real/.gitignore"), "gen.rs\n").unwrap();
        fs::write(repo.path().join("src/real/keep.rs"), "fn needle_keep() {}\n").unwrap();
        fs::write(repo.path().join("src/real/gen.rs"), "fn needle_ignored_lower() {}\n").unwrap();
        fs::write(repo.path().join("src/item/.gitignore"), "*.rs\n").unwrap();
        fs::write(repo.path().join("src/item/old.rs"), "fn needle_shadowed() {}\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("src/real")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        fs::write(upper_dir.join("src/real/gen.rs"), "fn needle_ignored_upper() {}\n").unwrap();
        fs::write(upper_dir.join("src/real/new.rs"), "fn needle_upper_keep() {}\n").unwrap();
        std::os::unix::fs::symlink("real", upper_dir.join("src/alias")).unwrap();
        std::os::unix::fs::symlink("real", upper_dir.join("src/item")).unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let alias_res = exec
            .grep("needle_", Some("src/alias"), None, None, None)
            .await;
        assert!(!alias_res.is_error, "unexpected error: {}", alias_res.content);
        assert!(
            alias_res.content.contains("src/alias/keep.rs:1:fn needle_keep() {}")
                && alias_res.content.contains("src/alias/new.rs:1:fn needle_upper_keep() {}")
                && !alias_res.content.contains("gen.rs"),
            "expected lower target-dir .gitignore to exclude upper gen.rs, got: {}",
            alias_res.content
        );

        let item_res = exec
            .grep("needle_", Some("src/item"), None, None, None)
            .await;
        assert!(!item_res.is_error, "unexpected error: {}", item_res.content);
        assert!(
            item_res.content.contains("src/item/keep.rs:1:fn needle_keep() {}")
                && item_res.content.contains("src/item/new.rs:1:fn needle_upper_keep() {}")
                && !item_res.content.contains("gen.rs")
                && !item_res.content.contains("needle_shadowed"),
            "expected shadowed dir .gitignore not to suppress target matches, got: {}",
            item_res.content
        );
    }

    #[tokio::test]
    async fn grep_read_only_overlay_ignores_upper_dir() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::create_dir_all(repo.path().join("target/sub")).unwrap();
        fs::write(repo.path().join("src/lib.rs"), "fn needle_lower() {}\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("cargo-target")).unwrap();
        fs::create_dir_all(upper_dir.join("target/sub")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        fs::write(
            upper_dir.join("cargo-target/out.txt"),
            "needle_upper_cargo\n",
        )
        .unwrap();
        fs::write(
            upper_dir.join("target/sub/out.txt"),
            "needle_upper_target\n",
        )
        .unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: true,
            },
            logs.path().to_path_buf(),
        );

        let cargo_file = exec
            .grep("needle_", Some("cargo-target/out.txt"), None, None, None)
            .await;
        assert!(
            cargo_file.is_error && cargo_file.content.contains("does not exist"),
            "expected read_only grep to ignore unmounted upper cargo-target file, got: {:?}",
            cargo_file
        );

        let target_file = exec
            .grep("needle_", Some("target/sub/out.txt"), None, None, None)
            .await;
        assert!(
            target_file.is_error && target_file.content.contains("does not exist"),
            "expected read_only grep to ignore upper target file consistently with dir walk, got: {:?}",
            target_file
        );

        let target_dir = exec
            .grep("needle_", Some("target/sub"), None, None, None)
            .await;
        assert!(
            !target_dir.is_error && target_dir.content == "no matches",
            "expected read_only grep on lower target/sub dir to report no matches, got: {:?}",
            target_dir
        );

        let lower_res = exec
            .grep("needle_", Some("src"), None, None, None)
            .await;
        assert!(
            !lower_res.is_error
                && lower_res
                    .content
                    .contains("src/lib.rs:1:fn needle_lower() {}"),
            "expected read_only grep to still read lower repo tree, got: {:?}",
            lower_res
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_dangling_overlay_dir_symlink_reports_missing() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src/item")).unwrap();
        fs::write(repo.path().join("src/item/old.rs"), "fn needle_shadowed() {}\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("src")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        std::os::unix::fs::symlink("missing", upper_dir.join("src/item")).unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let res = exec.grep("needle_", Some("src/item"), None, None, None).await;
        assert!(
            res.is_error && res.content.contains("does not exist"),
            "expected dangling overlay dir symlink to report missing path, got: {:?}",
            res
        );
    }

    #[tokio::test]
    async fn grep_walks_upper_directory_when_overlay_replaces_lower_file_with_dir() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::write(repo.path().join("src/item"), "old file content\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("src/item")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        fs::write(
            upper_dir.join("src/item/child.rs"),
            "needle in replacement dir\n",
        )
        .unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let found = exec.grep("needle", Some("src/item"), None, None, None).await;
        assert!(!found.is_error, "{}", found.content);
        assert_eq!(
            found.content,
            "src/item/child.rs:1:needle in replacement dir"
        );
    }

    #[tokio::test]
    async fn edit_and_write_enforce_uniqueness_diffs_sequential_edits_and_git_rejection() {
        let (repo, _logs, mut exec) = make_executor();
        let w = exec
            .write(
                "src/lib.rs",
                "pub fn alpha() -> i32 {\n    1\n}\n\npub fn beta() -> i32 {\n    1\n}\n",
                &AllowAllAuthorizer,
            )
            .await;
        assert!(!w.is_error);

        let multi = exec
            .edit("src/lib.rs", "    1", "    2", &AllowAllAuthorizer)
            .await;
        assert!(multi.is_error);
        assert!(multi.content.contains("2") && multi.content.contains("6"));

        let zero = exec
            .edit("src/lib.rs", "pub fn alpha() -> u64", "x", &AllowAllAuthorizer)
            .await;
        assert!(zero.is_error);
        assert!(zero.content.contains("L1:"));

        let e1 = exec
            .edit(
                "src/lib.rs",
                "pub fn alpha() -> i32 {\n    1\n}",
                "pub fn alpha() -> i32 {\n    42\n}",
                &AllowAllAuthorizer,
            )
            .await;
        assert!(!e1.is_error, "{}", e1.content);
        let diff = e1.diff.as_deref().unwrap();
        assert!(diff.contains("-    1\n") && diff.contains("+    42\n"));

        let e2 = exec
            .edit(
                "src/lib.rs",
                "\npub fn beta() -> i32 {\n    1\n}\n",
                "",
                &AllowAllAuthorizer,
            )
            .await;
        assert!(!e2.is_error, "{}", e2.content);
        assert!(e2.summary.contains("(+0 -4)"), "got {}", e2.summary);
        assert_eq!(
            fs::read_to_string(repo.path().join("src/lib.rs")).unwrap(),
            "pub fn alpha() -> i32 {\n    42\n}\n"
        );

        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::write(repo.path().join(".git/config"), "[core]\n").unwrap();
        let bad_edit = exec
            .edit(".git/config", "[core]", "[hacked]", &AllowAllAuthorizer)
            .await;
        assert!(bad_edit.is_error);
        assert!(bad_edit.content.contains(".git/"));
        let bad_write = exec
            .write(".git/hooks/post-checkout", "#!/bin/sh\n", &AllowAllAuthorizer)
            .await;
        assert!(bad_write.is_error);
        assert!(bad_write.content.contains(".git/"));
    }

    #[tokio::test]
    async fn shell_supports_bashisms_strips_ansi_enforces_timeout_and_spills_with_append() {
        let (_repo, _logs, mut exec) = make_executor();

        #[cfg(unix)]
        if preferred_unix_shell().ends_with("bash") {
            let bashism = exec
                .shell(
                    "call-bash",
                    "set -o pipefail; [[ 'flare' == fl* ]] && echo bash-ok",
                    None,
                    Some(10),
                    &AllowAllAuthorizer,
                    ShellStreamHooks::default(),
                )
                .await;
            assert!(!bashism.is_error, "{}", bashism.content);
            assert!(bashism.content.contains("bash-ok"));
        }

        let color = exec
            .shell(
                "call-ansi",
                r#"printf '\033[31mhello\033[0m world\n'"#,
                None,
                Some(10),
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(!color.is_error, "{}", color.content);
        assert!(color.content.contains("hello world"));
        assert!(!color.content.contains('\x1b'));
        assert!(color.content.contains("[exit code: 0]"));

        let timed = exec
            .shell(
                "call-timeout",
                "sleep 10",
                None,
                Some(1),
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(timed.is_error);
        assert!(timed.content.contains("timed out"));

        let (append_tx, mut append_rx) = mpsc::channel(64);
        let spill = exec
            .shell(
                "call-big",
                "awk 'BEGIN { for (i = 1; i <= 1000; i++) printf(\"line-%04d %050d\\n\", i, i) }'",
                None,
                Some(15),
                &AllowAllAuthorizer,
                ShellStreamHooks {
                    append_tx: Some(append_tx),
                    ..Default::default()
                },
            )
            .await;
        assert!(!spill.is_error, "{}", spill.content);
        let log_path = spill
            .spill_log_path
            .as_deref()
            .expect("large output must spill to session log");
        assert!(Path::new(log_path).exists());
        assert!(exec.spill_log_paths().iter().any(|p| p == log_path));
        assert!(spill.content.contains("bytes omitted, full log at"));
        assert!(spill.content.contains("line-1000"));

        let mut streamed = String::new();
        let mut chunk_count = 0usize;
        while let Some(chunk) = append_rx.recv().await {
            streamed.push_str(&chunk.text);
            chunk_count += 1;
        }
        assert!(chunk_count >= 2, "expected multiple incremental Append chunks");
        assert_eq!(streamed, spill.content);

        let read_spill = exec
            .read(log_path, Some(1), Some(5), &DenyAllAuthorizer)
            .await;
        assert!(!read_spill.is_error, "{}", read_spill.content);
        assert!(read_spill.content.contains("L1: line-0001"));
    }

    #[test]
    fn hydrate_pins_enforces_in_repo_utf8_bounds_and_auto_pins_conflicts() {
        let repo = TempDir::new().unwrap();
        let lines: String = (1..=60).map(|i| format!("fn line_{i}() {{}}\n")).collect();
        fs::write(repo.path().join("src.rs"), &lines).unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::write(repo.path().join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(repo.path().join("bin.dat"), b"\x00\x01\x02").unwrap();

        let res = hydrate_pins(
            repo.path(),
            &[
                CodePin {
                    path: "src.rs".into(),
                    start_line: 2,
                    end_line: 55, // honored verbatim
                    note: "core fn".into(),
                },
                CodePin {
                    path: ".git/HEAD".into(),
                    start_line: 1,
                    end_line: 1,
                    note: "must drop".into(),
                },
                CodePin {
                    path: "../outside.txt".into(),
                    start_line: 1,
                    end_line: 1,
                    note: "must drop".into(),
                },
                CodePin {
                    path: "bin.dat".into(),
                    start_line: 1,
                    end_line: 1,
                    note: "must drop".into(),
                },
            ],
        );
        assert_eq!(res.pins.len(), 1);
        assert_eq!(res.dropped, 3);
        assert_eq!(res.pins[0].start_line, 2);
        assert_eq!(res.pins[0].end_line, 55);
        assert!(res.pins[0].snippet.contains("L2: fn line_2() {}\n"));
        assert!(res.pins[0].snippet.contains("L42: fn line_42() {}\n"));
        assert!(res.pins[0].snippet.ends_with("L55: fn line_55() {}\n"));
        assert!(!res.pins[0].snippet.contains("L56:"));

        let conflict_pins = hydrate_conflict_pins(
            repo.path(),
            &[MergeConflict {
                rel_path: "src.rs".into(),
                reason: "overlap".into(),
                conflict_spans: vec![ConflictSpan {
                    start_line: 20,
                    end_line: 24,
                }],
            }],
        );
        assert_eq!(conflict_pins.len(), 1);
        assert_eq!(conflict_pins[0].start_line, 15);
        assert_eq!(conflict_pins[0].end_line, 29);
        assert!(conflict_pins[0].snippet.contains("L15: fn line_15() {}\n"));
        assert!(conflict_pins[0].snippet.contains("L29: fn line_29() {}\n"));
    }

    #[test]
    fn build_unified_diff_emits_separate_hunks_for_distant_edits() {
        let old_lines: Vec<String> = (1..=200).map(|i| format!("line {i}")).collect();
        let mut new_lines = old_lines.clone();
        new_lines[4] = "line 5 MODIFIED".into();
        new_lines[194] = "line 195 MODIFIED".into();
        let old_text = format!("{}\n", old_lines.join("\n"));
        let new_text = format!("{}\n", new_lines.join("\n"));

        let (diff, added, removed, _, _) = build_unified_diff("big.rs", &old_text, &new_text);
        assert_eq!(added, 2);
        assert_eq!(removed, 2);
        let hunk_count = diff.lines().filter(|l| l.starts_with("@@ ")).count();
        assert_eq!(hunk_count, 2, "distant edits must emit 2 separate hunks:\n{diff}");
        assert!(!diff.contains("line 100"), "unchanged interior lines must not appear in diff:\n{diff}");
        assert!(diff.contains("-line 5\n+line 5 MODIFIED\n"));
        assert!(diff.contains("-line 195\n+line 195 MODIFIED\n"));
    }

    fn minimal_png_bytes(width: u32, height: u32) -> Vec<u8> {
        let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        out.extend_from_slice(&13u32.to_be_bytes());
        out.extend_from_slice(b"IHDR");
        out.extend_from_slice(&width.to_be_bytes());
        out.extend_from_slice(&height.to_be_bytes());
        out.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
        out.extend_from_slice(&0u32.to_be_bytes()); // dummy CRC for header sniff tests
        out
    }

    #[tokio::test]
    async fn view_image_and_hydrate_image_pins_validate_format_size_git_and_external_paths() {
        let repo = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();

        let png = minimal_png_bytes(12, 34);
        fs::write(repo.path().join("shot.png"), &png).unwrap();
        fs::write(repo.path().join("notes.txt"), b"not an image").unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::write(repo.path().join(".git/secret.png"), &png).unwrap();
        let ext_path = outside.path().join("external.png");
        fs::write(&ext_path, &png).unwrap();

        let mut exec = ToolExecutor::new(repo.path().to_path_buf(), logs.path().to_path_buf())
            .with_max_image_bytes(1024);

        // In-repo PNG loads cleanly via both direct and read-only dispatch.
        let ok = exec
            .execute_readonly_json(
                "c1",
                "view_image",
                r#"{"path":"shot.png"}"#,
                &DenyAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(!ok.is_error, "in-repo PNG should load without prompt: {}", ok.content);
        assert!(ok.content.contains("image/png") && ok.content.contains("12x34"));
        assert_eq!(ok.image_urls.len(), 1);
        assert!(ok.image_urls[0].starts_with("data:image/png;base64,"));

        // Non-image, .git/, and external paths (when denied) fail closed.
        let bad_fmt = exec.view_image("notes.txt", &AllowAllAuthorizer).await;
        assert!(bad_fmt.is_error && bad_fmt.image_urls.is_empty());

        let git_err = exec.view_image(".git/secret.png", &AllowAllAuthorizer).await;
        assert!(git_err.is_error && git_err.content.contains(".git/"));

        let ext_denied = exec
            .view_image(ext_path.to_str().unwrap(), &DenyAllAuthorizer)
            .await;
        assert!(ext_denied.is_error && ext_denied.image_urls.is_empty());

        let ext_allowed = exec
            .view_image(ext_path.to_str().unwrap(), &AllowAllAuthorizer)
            .await;
        assert!(!ext_allowed.is_error && ext_allowed.image_urls.len() == 1);

        // Size limit rejects oversized images.
        let mut tiny = ToolExecutor::new(repo.path().to_path_buf(), logs.path().to_path_buf())
            .with_max_image_bytes(16);
        let too_big = tiny.view_image("shot.png", &AllowAllAuthorizer).await;
        assert!(too_big.is_error && too_big.content.contains("exceeds size limit"));

        // hydrate_image_pins keeps valid unique in-repo images and drops invalid/external/.git/non-images.
        let hydrated = hydrate_image_pins(
            repo.path(),
            &[
                ImagePin {
                    path: "shot.png".into(),
                    note: "main view".into(),
                },
                ImagePin {
                    path: "./shot.png".into(),
                    note: "duplicate".into(),
                },
                ImagePin {
                    path: "notes.txt".into(),
                    note: "not image".into(),
                },
                ImagePin {
                    path: ".git/secret.png".into(),
                    note: "git".into(),
                },
                ImagePin {
                    path: ext_path.to_string_lossy().into_owned(),
                    note: "outside".into(),
                },
            ],
            1024,
        );
        assert_eq!(hydrated.pins.len(), 1);
        assert_eq!(hydrated.dropped, 3);
        assert_eq!(hydrated.pins[0].path, "shot.png");
        assert_eq!(hydrated.pins[0].width, Some(12));
        assert_eq!(hydrated.pins[0].height, Some(34));
        assert_eq!(hydrated.pins[0].data_url, ok.image_urls[0]);

        // Overlay-only images (e.g. gitignored `tests/shots/*.png` written in a worker) hydrate
        // from `upper_dir` while falling back to `repo_root` for untouched files.
        let upper = TempDir::new().unwrap();
        fs::create_dir_all(upper.path().join("tests/shots")).unwrap();
        fs::write(upper.path().join("tests/shots/midgame.png"), &png).unwrap();
        let overlay_hydrated = hydrate_image_pins_in_workspace(
            repo.path(),
            Some(upper.path()),
            &[
                ImagePin {
                    path: "tests/shots/midgame.png".into(),
                    note: "overlay-only gitignored capture".into(),
                },
                ImagePin {
                    path: "shot.png".into(),
                    note: "existing host image".into(),
                },
            ],
            1024,
        );
        assert_eq!(overlay_hydrated.dropped, 0);
        assert_eq!(overlay_hydrated.pins.len(), 2);
        assert_eq!(overlay_hydrated.pins[0].path, "tests/shots/midgame.png");
        assert_eq!(overlay_hydrated.pins[1].path, "shot.png");

        // RFC 4648 base64 sanity vectors.
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn overlay_tools_block_upper_dir_symlink_escapes_and_respect_opaque_and_whiteout_ancestors()
    {
        use std::os::unix::fs::symlink;

        let repo = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();

        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::write(repo.path().join(".git/config"), "[core]\n").unwrap();
        fs::create_dir_all(repo.path().join("subdir")).unwrap();
        fs::write(repo.path().join("subdir/old.rs"), "fn old() {}\n").unwrap();
        let secret_file = outside.path().join("secret.txt");
        fs::write(&secret_file, "top-secret-host-data\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(&upper_dir).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();

        // Symlinks in upper_dir pointing outside workspace or into `.git/` / `git~1/`.
        fs::create_dir_all(repo.path().join("git~1")).unwrap();
        fs::write(repo.path().join("git~1/config"), "[core]\n").unwrap();
        symlink(&secret_file, upper_dir.join("escape_file.txt")).unwrap();
        symlink(outside.path(), upper_dir.join("escape_dir")).unwrap();
        symlink(".git/config", upper_dir.join("git_link.txt")).unwrap();
        symlink("git~1/config", upper_dir.join("git_alias_link.txt")).unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir: upper_dir.clone(),
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        // read, view_image, edit, and write must all reject upper_dir symlink escapes without
        // reading or mutating host files outside the overlay.
        let r_file = exec
            .read("escape_file.txt", None, None, &DenyAllAuthorizer)
            .await;
        assert!(r_file.is_error, "read through upper symlink must fail");
        assert!(!r_file.content.contains("top-secret-host-data"));

        let r_dir = exec
            .read("escape_dir/secret.txt", None, None, &DenyAllAuthorizer)
            .await;
        assert!(r_dir.is_error, "read through upper dir symlink must fail");

        let r_git = exec
            .read("git_link.txt", None, None, &DenyAllAuthorizer)
            .await;
        assert!(r_git.is_error, "read through upper symlink into .git must fail");

        let r_git_alias = exec
            .read("git_alias_link.txt", None, None, &DenyAllAuthorizer)
            .await;
        assert!(
            r_git_alias.is_error,
            "read through upper symlink into git~1 must fail"
        );

        let w_git_alias = exec
            .write("git~1/hook", "blocked\n", &AllowAllAuthorizer)
            .await;
        assert!(
            w_git_alias.is_error,
            "overlay write into git~1 alias must fail"
        );
        let direct_overlay_write_err =
            resolve_overlay_write_path(&upper_dir, Path::new("git~1/hook")).unwrap_err();
        assert_eq!(
            direct_overlay_write_err.kind(),
            std::io::ErrorKind::PermissionDenied,
            "resolve_overlay_write_path must directly reject git~1 segments: {direct_overlay_write_err}"
        );
        let symlink_overlay_write_err =
            resolve_overlay_write_path(&upper_dir, Path::new("git_alias_link.txt")).unwrap_err();
        assert_eq!(
            symlink_overlay_write_err.kind(),
            std::io::ErrorKind::PermissionDenied,
            "resolve_overlay_write_path must reject symlinks targeting git~1: {symlink_overlay_write_err}"
        );
        assert!(!upper_dir.join("git~1/hook").exists());

        let v_escape = exec
            .view_image("escape_file.txt", &DenyAllAuthorizer)
            .await;
        assert!(v_escape.is_error, "view_image through upper symlink must fail");

        let e_escape = exec
            .edit(
                "escape_file.txt",
                "top-secret",
                "tampered",
                &DenyAllAuthorizer,
            )
            .await;
        assert!(e_escape.is_error, "edit through upper symlink must fail");

        let w_escape = exec
            .write("escape_file.txt", "overwritten\n", &DenyAllAuthorizer)
            .await;
        assert!(w_escape.is_error, "write through upper symlink must fail");

        let w_dir_escape = exec
            .write("escape_dir/pwned.txt", "overwritten\n", &DenyAllAuthorizer)
            .await;
        assert!(
            w_dir_escape.is_error,
            "write through upper dir symlink must fail"
        );
        assert_eq!(
            fs::read_to_string(&secret_file).unwrap(),
            "top-secret-host-data\n",
            "host file outside repo must remain untouched"
        );
        assert!(!outside.path().join("pwned.txt").exists());

        // An opaque upper directory must block lowerdir fallback (preventing deleted file
        // resurrection) while still allowing new files to be written and read inside it.
        let upper_subdir = upper_dir.join("subdir");
        fs::create_dir_all(&upper_subdir).unwrap();
        mark_overlay_opaque_directory(&upper_subdir).unwrap();
        let read_deleted = exec
            .read("subdir/old.rs", None, None, &DenyAllAuthorizer)
            .await;
        assert!(
            read_deleted.is_error,
            "read under opaque upper dir must not resurrect lowerdir subdir/old.rs"
        );
        let write_new = exec
            .write("subdir/new.rs", "fn fresh() {}\n", &DenyAllAuthorizer)
            .await;
        assert!(!write_new.is_error, "write under opaque upper dir failed: {}", write_new.content);
        let read_new = exec
            .read("subdir/new.rs", None, None, &DenyAllAuthorizer)
            .await;
        assert!(!read_new.is_error && read_new.content.contains("fn fresh()"));

        // Live overlayfs test when userns overlayfs is supported on this host: `rm -rf subdir`
        // creates an ancestor whiteout; `read`/`edit` must report deleted and `write` must
        // replace the ancestor whiteout with an opaque dir without resurrecting `subdir/old.rs`.
        if crate::workspace::OverlayfsBackend::is_available_for(repo.path()).is_ok() {
            use crate::workspace::WorkspaceBackend as _;
            let backend = crate::workspace::OverlayfsBackend;
            let ws = backend.create_branch(repo.path(), 77).unwrap();
            let mut live_exec = ws.tool_executor(logs.path().to_path_buf());
            let rm_out = live_exec
                .shell(
                    "rm-subdir",
                    "rm -rf subdir",
                    None,
                    Some(30),
                    &AllowAllAuthorizer,
                    ShellStreamHooks::default(),
                )
                .await;
            assert!(!rm_out.is_error, "rm -rf subdir failed: {}", rm_out.content);

            let read_after_rm = live_exec
                .read("subdir/old.rs", None, None, &DenyAllAuthorizer)
                .await;
            assert!(
                read_after_rm.is_error,
                "read after rm -rf subdir must not fall back to lowerdir: {}",
                read_after_rm.content
            );

            let write_after_rm = live_exec
                .write("subdir/new.rs", "fn recreated() {}\n", &DenyAllAuthorizer)
                .await;
            assert!(
                !write_after_rm.is_error,
                "write after rm -rf subdir must replace ancestor whiteout with opaque dir: {}",
                write_after_rm.content
            );

            let read_old_still_gone = live_exec
                .read("subdir/old.rs", None, None, &DenyAllAuthorizer)
                .await;
            assert!(
                read_old_still_gone.is_error,
                "subdir/old.rs must stay deleted after writing subdir/new.rs"
            );
            let read_recreated = live_exec
                .read("subdir/new.rs", None, None, &DenyAllAuthorizer)
                .await;
            assert!(!read_recreated.is_error && read_recreated.content.contains("fn recreated()"));
        }
    }

    #[tokio::test]
    async fn tool_interrupt_during_post_exit_pty_drain_does_not_fail_succeeded_shell() {
        let repo = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        let mut exec = ToolExecutor::new(repo.path().to_path_buf(), logs.path().to_path_buf());

        // 1. The parent shell exits 0 while a backgrounded subshell holds the PTY open. The
        // subshell waits until the parent is reaped, reports that, and then keeps writing until
        // the test releases it, so `tool_interrupt` is set while the drain loop already holds the
        // exit status and is still reading chunks. Firing it in that window must not turn the
        // succeeded command into an error.
        //
        // `run_pty_command` breaks out of the drain once a 25ms receive timeout elapses more than
        // 120ms after it saw the exit status, so the subshell's own writes are what hold the
        // drain open. The test releases the subshell only after setting the interrupt, and the
        // subshell caps its keepalive loop and prints `tail-after-exit` only when the release file
        // exists, so a missed drain window unblocks `reader_handle.join()` and fails the assertion
        // promptly while `tail-after-exit` remains evidence that the active drain loop saw the
        // interrupt.
        //
        // The parent shell is the PTY session leader, so its exit hangs up the terminal and
        // signals the subshell. The parent therefore waits for the subshell's readiness file
        // before exiting, so the subshell installs its `HUP` ignore before the hangup arrives.
        let ready_path = repo.path().join("post-exit-drain-ready");
        let ready_arg = ready_path.to_string_lossy().into_owned();
        let release_path = repo.path().join("post-exit-drain-release");
        let release_arg = release_path.to_string_lossy().into_owned();
        let (interrupt_tx, interrupt_rx) = watch::channel(ToolInterruptSignal::default());
        let (display_tx, mut display_rx) = mpsc::unbounded_channel::<String>();
        let interrupt_sender = interrupt_tx.clone();
        let trigger_release = release_path.clone();
        let trigger_task = tokio::spawn(async move {
            let mut seen = String::new();
            while let Some(chunk) = display_rx.recv().await {
                seen.push_str(&chunk);
                if seen.contains("subshell-saw-exit") {
                    let _ = interrupt_sender.send(ToolInterruptSignal {
                        seq: 1,
                        target_steer_id: 1,
                    });
                    fs::write(&trigger_release, "release\n").unwrap();
                    break;
                }
            }
        });

        let drain_command = format!(
            "echo parent-done; ( trap '' HUP; : > '{ready_arg}'; parent=$$; \
             while kill -0 \"$parent\" 2>/dev/null; do :; done; \
             echo subshell-saw-exit; \
             i=0; while [ ! -e '{release_arg}' ] && [ \"$i\" -lt 200 ]; do echo keepalive; sleep 0.01; i=$((i + 1)); done; \
             if [ -e '{release_arg}' ]; then echo tail-after-exit; fi ) & \
             while [ ! -e '{ready_arg}' ]; do :; done; exit 0"
        );
        let drain_out = exec
            .shell(
                "drain-ok",
                &drain_command,
                None,
                Some(10),
                &AllowAllAuthorizer,
                ShellStreamHooks {
                    display_tx: Some(display_tx),
                    tool_interrupt: Some(ToolInterruptHook {
                        rx: interrupt_rx,
                        baseline_seq: 0,
                        worker_steer_cursor: 0,
                    }),
                    ..Default::default()
                },
            )
            .await;
        trigger_task.await.unwrap();
        assert!(
            !drain_out.is_error,
            "tool_interrupt during post-exit drain must not fail exit-0 command: {} | {}",
            drain_out.summary,
            drain_out.content
        );
        assert!(drain_out.content.contains("parent-done"));
        assert!(drain_out.content.contains("tail-after-exit"));
        assert!(drain_out.content.contains("[exit code: 0]"));
        assert!(!drain_out.content.contains("interrupted by user steering"));

        // 2. A command whose worker already consumed `target_steer_id` ignores the interrupt.
        let (_already_tx, already_rx) = watch::channel(ToolInterruptSignal {
            seq: 1,
            target_steer_id: 1,
        });
        let skipped_out = exec
            .shell(
                "already-steered",
                "echo already-consumed-ok",
                None,
                Some(10),
                &AllowAllAuthorizer,
                ShellStreamHooks {
                    tool_interrupt: Some(ToolInterruptHook {
                        rx: already_rx,
                        baseline_seq: 0,
                        worker_steer_cursor: 1,
                    }),
                    ..Default::default()
                },
            )
            .await;
        assert!(
            !skipped_out.is_error && skipped_out.content.contains("already-consumed-ok"),
            "sibling that already consumed steer must not be interrupted: {}",
            skipped_out.content
        );

        // 3. A still-running command whose worker has not consumed `target_steer_id` is
        // interrupted promptly.
        let (live_tx, live_rx) = watch::channel(ToolInterruptSignal::default());
        let (live_display_tx, mut live_display_rx) = mpsc::unbounded_channel::<String>();
        let live_trigger = tokio::spawn(async move {
            let mut seen = String::new();
            while let Some(chunk) = live_display_rx.recv().await {
                seen.push_str(&chunk);
                if seen.contains("running-now") {
                    let _ = live_tx.send(ToolInterruptSignal {
                        seq: 1,
                        target_steer_id: 2,
                    });
                    break;
                }
            }
        });
        let started = Instant::now();
        let interrupted_out = exec
            .shell(
                "still-running",
                "echo running-now && sleep 30",
                None,
                Some(30),
                &AllowAllAuthorizer,
                ShellStreamHooks {
                    display_tx: Some(live_display_tx),
                    tool_interrupt: Some(ToolInterruptHook {
                        rx: live_rx,
                        baseline_seq: 0,
                        worker_steer_cursor: 1,
                    }),
                    ..Default::default()
                },
            )
            .await;
        live_trigger.await.unwrap();
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "active shell must be interrupted promptly"
        );
        assert!(interrupted_out.is_error);
        assert!(interrupted_out.content.contains("running-now"));
        assert!(
            interrupted_out
                .content
                .contains("interrupted by user steering")
        );
    }

    #[tokio::test]
    async fn search_code_ranks_definitions_merges_hunks_respects_gitignore_and_globs() {
        let (repo, _logs, mut exec) = make_executor();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::create_dir_all(repo.path().join("tests")).unwrap();
        fs::create_dir_all(repo.path().join("ignored_dir")).unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();

        fs::write(repo.path().join(".gitignore"), "ignored_dir/\n").unwrap();
        fs::write(
            repo.path().join("ignored_dir/secret.rs"),
            "pub fn route_packet() { /* ignored */ }\n",
        )
        .unwrap();
        fs::write(
            repo.path().join(".git/config"),
            "route_packet = QuantumRouter\n",
        )
        .unwrap();
        fs::write(
            repo.path().join("Cargo.lock"),
            "name = \"QuantumRouter\"\n# route_packet\n",
        )
        .unwrap();

        // Production definition file with two related symbols 10 lines apart (should merge).
        let mut engine_src = String::from("// core engine\n");
        for i in 0..8 {
            engine_src.push_str(&format!("const PAD_{i}: usize = {i};\n"));
        }
        engine_src.push_str("pub struct QuantumRouter {\n    pub lanes: usize,\n}\n");
        for i in 0..8 {
            engine_src.push_str(&format!("// filler {i}\n"));
        }
        engine_src.push_str(
            "impl QuantumRouter {\n    pub fn route_packet(&self, id: u64) -> u64 {\n        id % self.lanes as u64\n    }\n}\n",
        );
        engine_src.push_str("#[cfg(test)]\nmod tests {\n    #[test]\n    fn test_route_packet() {\n        let _ = 1;\n    }\n}\n");
        fs::write(repo.path().join("src/engine.rs"), &engine_src).unwrap();

        // Call-site file (not a definition).
        fs::write(
            repo.path().join("src/caller.rs"),
            "fn dispatch(r: &crate::engine::QuantumRouter) -> u64 {\n    r.route_packet(7)\n}\n",
        )
        .unwrap();

        // Separate test file (demoted below production definition).
        fs::write(
            repo.path().join("tests/engine_test.rs"),
            "#[test]\nfn test_quantum_router_route_packet() {\n    // QuantumRouter route_packet\n}\n",
        )
        .unwrap();

        // Python file for glob filtering.
        fs::write(
            repo.path().join("src/helper.py"),
            "def route_packet(x):\n    return x\n",
        )
        .unwrap();

        // Multi-term query via read-only dispatch: production definition ranks #1 and merges both
        // symbols into one hunk.
        let res = exec
            .execute_readonly_json(
                "sc-1",
                "search_code",
                r#"{"query":"QuantumRouter route_packet","path":".","glob":"","max_hunks":3,"context_lines":15,"regex":false}"#,
                &DenyAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(!res.is_error, "search_code failed: {}", res.content);
        assert!(res.content.starts_with("[search_code: "));
        assert!(!res.content.contains("<<<END_UNTRUSTED_CODE_SEARCH>>>"));
        let first_hunk_header = res
            .content
            .lines()
            .find(|l| l.starts_with("--- "))
            .expect("expected at least one hunk header");
        assert!(
            first_hunk_header.starts_with("--- src/engine.rs:"),
            "expected src/engine.rs definition to rank #1, got {first_hunk_header}\nfull:\n{}",
            res.content
        );
        // Merged hunk includes both the struct definition and the method definition.
        assert!(res.content.contains("pub struct QuantumRouter"));
        assert!(res.content.contains("pub fn route_packet"));
        // Ignored, lockfile, and .git entries must never appear.
        assert!(!res.content.contains("ignored_dir/secret.rs"));
        assert!(!res.content.contains("Cargo.lock"));
        assert!(!res.content.contains(".git/config"));

        // Glob filter restricts to Python files only while respecting .gitignore.
        let py_only = exec
            .execute_json(
                "sc-2",
                "search_code",
                r#"{"query":"route_packet","glob":"*.py"}"#,
                &DenyAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(!py_only.is_error, "{}", py_only.content);
        assert!(py_only.content.contains("--- src/helper.py:"));
        assert!(!py_only.content.contains("src/engine.rs"));

        // Out-of-schema `pattern` alias is rejected cleanly.
        let bad_alias = exec
            .execute_json(
                "sc-bad",
                "search_code",
                r#"{"pattern":"route_packet"}"#,
                &DenyAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(bad_alias.is_error);

        // Empty / no-match returns non-error summary cleanly.
        let miss = exec
            .search_code(
                "definitely_nonexistent_symbol_xyz_987",
                None,
                None,
                None,
                None,
                false,
            )
            .await;
        assert!(!miss.is_error);
        assert!(miss.content.contains("No matches found"));
        assert!(miss.inspected_paths.is_empty());
    }

    #[tokio::test]
    async fn search_code_enforces_sandbox_and_byte_and_time_caps() {
        let (repo, _logs, mut exec) = make_executor();
        let outside = TempDir::new().unwrap();
        fs::write(outside.path().join("leak.rs"), "pub fn secret_token() {}\n").unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::write(repo.path().join(".git/HEAD"), "ref: refs/heads/secret_token\n").unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(outside.path(), repo.path().join("escape_link")).unwrap();
        }

        // Sandbox rejections: parent traversal, absolute external path, .git, symlink escape.
        for bad_path in [
            "../outside",
            outside.path().to_str().unwrap(),
            ".git",
            ".git/HEAD",
            #[cfg(unix)]
            "escape_link",
        ] {
            let out = exec
                .search_code("secret_token", Some(bad_path), None, None, None, false)
                .await;
            assert!(
                out.is_error,
                "search_code must reject out-of-sandbox path {bad_path:?}, got: {}",
                out.content
            );
            assert!(!out.content.contains("pub fn secret_token"));
        }

        // Hard byte-cap truncation test with multibyte UTF-8 lines, multi-digit line-number
        // growth (`start_line` 9 -> `match_line` 100), and a query longer than 128 chars.
        let mut big = String::new();
        for i in 1..=140 {
            big.push_str(&format!(
                "pub fn mega_symbol_{i}() {{ let s = \"café世界{}\"; }}\n",
                "x".repeat(90)
            ));
        }
        fs::write(repo.path().join("big.rs"), &big).unwrap();

        // First verify the untruncated output is much larger than the tight cap we will apply.
        let uncapped = exec
            .search_code_with_limits(
                &SearchCodeArgs {
                    query: "mega_symbol_100".into(),
                    path: None,
                    glob: None,
                    max_hunks: Some(5),
                    context_lines: Some(50),
                    regex: Some(false),
                },
                SearchLimits::default(),
            )
            .await;
        assert!(!uncapped.is_error);
        assert!(
            uncapped.content.len() > 1_500,
            "expected uncapped hunk to exceed tight test cap, got {} bytes",
            uncapped.content.len()
        );

        let tight_cap = 320;
        let capped = exec
            .search_code_with_limits(
                &SearchCodeArgs {
                    query: "mega_symbol_100".into(),
                    path: None,
                    glob: None,
                    max_hunks: Some(5),
                    context_lines: Some(50),
                    regex: Some(false),
                },
                SearchLimits {
                    deadline: SEARCH_CODE_DEADLINE,
                    max_total_bytes: tight_cap,
                    max_hunk_bytes: 2_048,
                },
            )
            .await;
        assert!(!capped.is_error, "{}", capped.content);
        assert!(
            capped.content.len() <= tight_cap,
            "output exceeded {tight_cap}B hard cap: {} bytes\n{}",
            capped.content.len(),
            capped.content
        );
        assert!(
            capped.content.contains("mega_symbol_100"),
            "primary match line must stay present under tight byte cap:\n{}",
            capped.content
        );
        assert!(capped.content.ends_with('\n'));
        assert!(!capped.content.contains("<<<END_UNTRUSTED_CODE_SEARCH>>>"));

        // Directly verify `format_hunk_block` respects `limit` when narrowing grows `start_line`
        // from 1 digit (L9) to 3 digits (L100).
        let synthetic_hunk = SearchHunk {
            path: "big.rs".into(),
            start_line: 9,
            end_line: 110,
            match_line: 100,
            score: 50.0,
            lines: (9..=110)
                .map(|ln| (ln, format!("L{ln}: payload_{ln:03}_padding\n")))
                .collect(),
        };
        let exact_limit = "--- big.rs:9-110 (match L100) ---\n".len() + "L100: payload_100_padding\n".len();
        let trimmed = format_hunk_block(&synthetic_hunk, Some(exact_limit));
        assert!(
            trimmed.len() <= exact_limit,
            "narrowed hunk block exceeded byte budget {exact_limit}: {} bytes\n{trimmed}",
            trimmed.len()
        );

        // Long query is clamped in the header so it cannot blow the total byte budget.
        let long_query = format!("mega_symbol_100 {}", "extra_term_".repeat(40));
        let long_capped = exec
            .search_code_with_limits(
                &SearchCodeArgs {
                    query: long_query,
                    path: None,
                    glob: None,
                    max_hunks: Some(2),
                    context_lines: Some(10),
                    regex: Some(false),
                },
                SearchLimits {
                    deadline: SEARCH_CODE_DEADLINE,
                    max_total_bytes: 512,
                    max_hunk_bytes: 512,
                },
            )
            .await;
        assert!(!long_capped.is_error);
        assert!(long_capped.content.len() <= 512);
        assert!(long_capped.content.contains("mega_symbol_100"));

        // Hard deadline enforcement: zero-duration deadline terminates cleanly without hanging.
        for idx in 0..20 {
            fs::write(
                repo.path().join(format!("file_{idx:02}.rs")),
                format!("pub fn deadline_probe_{idx}() {{}}\n"),
            )
            .unwrap();
        }
        let started = Instant::now();
        let timed = exec
            .search_code_with_limits(
                &SearchCodeArgs {
                    query: "deadline_probe".into(),
                    path: None,
                    glob: None,
                    max_hunks: Some(3),
                    context_lines: Some(5),
                    regex: Some(false),
                },
                SearchLimits {
                    deadline: Duration::from_nanos(1),
                    max_total_bytes: SEARCH_CODE_MAX_TOTAL_BYTES,
                    max_hunk_bytes: SEARCH_CODE_MAX_HUNK_BYTES,
                },
            )
            .await;
        assert!(!timed.is_error);
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(
            timed.content.contains("deadline"),
            "expected deadline notice when zero budget expires, got:\n{}",
            timed.content
        );
    }

    #[tokio::test]
    async fn read_preserves_literal_control_markers_for_byte_exact_edit() {
        let (repo, _logs, mut exec) = make_executor();
        let src = "pub fn template_markers() -> (&'static str, &'static str) {\n    (\"<think>\", \"<|im_end|>\")\n}\n";
        fs::write(repo.path().join("markers.rs"), src).unwrap();

        let read_out = exec
            .read("markers.rs", None, None, &DenyAllAuthorizer)
            .await;
        assert!(!read_out.is_error, "{}", read_out.content);
        assert!(read_out.content.contains("L2:     (\"<think>\", \"<|im_end|>\")"));

        // Copy the exact line returned by `read()` into `edit()` and verify exact-match works
        // without corrupting literal markers into Unicode lookalikes.
        let edited = exec
            .edit(
                "markers.rs",
                "    (\"<think>\", \"<|im_end|>\")",
                "    (\"<think>\", \"<|endoftext|>\")",
                &DenyAllAuthorizer,
            )
            .await;
        assert!(!edited.is_error, "exact edit failed: {}", edited.content);
        let on_disk = fs::read_to_string(repo.path().join("markers.rs")).unwrap();
        assert!(on_disk.contains("\"<think>\""));
        assert!(on_disk.contains("\"<|endoftext|>\""));
        assert!(!on_disk.contains('‹'));
    }

    #[tokio::test]
    async fn search_code_overlay_upper_walk_respects_gitignore_prunes_build_dirs_and_filters_boilerplate() {
        let repo = TempDir::new().unwrap();
        let upper = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();

        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::create_dir_all(repo.path().join("third_party/vendored")).unwrap();
        fs::write(
            repo.path().join(".gitignore"),
            "ignored_upper/\n*.generated.rs\n",
        )
        .unwrap();
        fs::write(
            repo.path().join("src/base.rs"),
            "pub fn base_only() {}\n",
        )
        .unwrap();
        fs::write(
            repo.path().join("third_party/vendored/lib.rs"),
            "pub fn overlay_probe_sym() { /* vendored */ }\n",
        )
        .unwrap();
        fs::write(
            repo.path().join("src/proto_pb2.py"),
            "def overlay_probe_sym(): pass\n",
        )
        .unwrap();

        // Populate writable modify overlay `upper_dir` with:
        // - a newly created non-ignored source file (must be found)
        // - build artifacts under `target/` (must be pruned even with `glob: "*.rs"`)
        // - gitignored directory and pattern files (must be excluded)
        // - `node_modules/` file (must be pruned)
        fs::create_dir_all(upper.path().join("src")).unwrap();
        fs::create_dir_all(upper.path().join("target/debug/build/gen/out")).unwrap();
        fs::create_dir_all(upper.path().join("ignored_upper")).unwrap();
        fs::create_dir_all(upper.path().join("node_modules/pkg")).unwrap();

        fs::write(
            upper.path().join("src/new_worker_file.rs"),
            "pub fn overlay_probe_sym() -> usize { 42 }\n",
        )
        .unwrap();
        fs::write(
            upper.path().join("target/debug/build/gen/out/generated.rs"),
            "pub fn overlay_probe_sym() -> usize { 999 }\n",
        )
        .unwrap();
        fs::write(
            upper.path().join("ignored_upper/secret.rs"),
            "pub fn overlay_probe_sym() -> usize { 777 }\n",
        )
        .unwrap();
        fs::write(
            upper.path().join("src/foo.generated.rs"),
            "pub fn overlay_probe_sym() -> usize { 888 }\n",
        )
        .unwrap();
        fs::write(
            upper.path().join("node_modules/pkg/index.rs"),
            "pub fn overlay_probe_sym() -> usize { 666 }\n",
        )
        .unwrap();

        let overlay = OverlayMountSpec {
            lower_dir: repo.path().to_path_buf(),
            merged_dir: upper.path().to_path_buf(),
            upper_dir: upper.path().to_path_buf(),
            work_dir: upper.path().to_path_buf(),
            read_only: false,
        };
        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            overlay,
            logs.path().to_path_buf(),
        );

        // Even with `glob: "*.rs"`, `upper_walk` must respect `.gitignore`, prune `target/` and
        // `node_modules/`, and keep `third_party/` boilerplate filtering active.
        let res = exec
            .search_code(
                "overlay_probe_sym",
                Some("."),
                Some("*.rs"),
                Some(10),
                Some(5),
                false,
            )
            .await;
        assert!(!res.is_error, "{}", res.content);
        assert!(res.content.contains("--- src/new_worker_file.rs:"));
        assert!(!res.content.contains("target/debug/build/gen/out/generated.rs"));
        assert!(!res.content.contains("ignored_upper/secret.rs"));
        assert!(!res.content.contains("foo.generated.rs"));
        assert!(!res.content.contains("node_modules/pkg/index.rs"));
        assert!(!res.content.contains("third_party/vendored/lib.rs"));

        // `*.py` glob still skips `*_pb2.py` boilerplate unless explicitly targeted.
        let py_res = exec
            .search_code(
                "overlay_probe_sym",
                Some("."),
                Some("*.py"),
                Some(5),
                Some(5),
                false,
            )
            .await;
        assert!(!py_res.is_error);
        assert!(py_res.content.contains("No matches found"));

        // Explicitly targeting `third_party` via `path` or path-scoped `glob` is permitted.
        let tp_via_path = exec
            .search_code(
                "overlay_probe_sym",
                Some("third_party"),
                Some("*.rs"),
                Some(5),
                Some(5),
                false,
            )
            .await;
        assert!(!tp_via_path.is_error);
        assert!(tp_via_path.content.contains("--- third_party/vendored/lib.rs:"));

        let tp_via_glob = exec
            .search_code(
                "overlay_probe_sym",
                Some("."),
                Some("third_party/**/*.rs"),
                Some(5),
                Some(5),
                false,
            )
            .await;
        assert!(!tp_via_glob.is_error);
        assert!(tp_via_glob.content.contains("--- third_party/vendored/lib.rs:"));
    }

    #[tokio::test]
    async fn search_code_scans_past_80_hits_and_only_penalizes_inline_cfg_test_modules() {
        let (repo, _logs, mut exec) = make_executor();
        fs::create_dir_all(repo.path().join("src")).unwrap();

        // Large file with:
        // - a `#[cfg(test)]` import near the top (must NOT penalize production code below it)
        // - a literal `"#[cfg(test)]"` string inside a function (must NOT penalize code below it)
        // - 120 occurrences of the common term `worker` before the actual target definition
        // - an inline `#[cfg(test)]\nmod tests { ... }` at the bottom (MUST be penalized)
        let mut big_rs = String::from("#[cfg(test)]\nuse std::collections::HashMap;\n\n");
        big_rs.push_str("fn inspect_attr(s: &str) -> bool {\n    s.contains(\"#[cfg(test)]\")\n}\n\n");
        for i in 0..120 {
            big_rs.push_str(&format!("// worker comment noise {i}\n"));
        }
        big_rs.push_str(
            "pub async fn run_single_worker(worker_id: usize) -> usize {\n    worker_id + 1\n}\n\n",
        );
        big_rs.push_str(
            "#[cfg(test)]\n#[allow(unused)]\nmod tests {\n    #[test]\n    fn test_worker() {\n        let _ = \"run_single_worker\";\n    }\n}\n",
        );
        fs::write(repo.path().join("src/runtime.rs"), &big_rs).unwrap();

        // Separate file with a non-definition mention to verify production code below the early
        // `#[cfg(test)]` import in `src/runtime.rs` is NOT penalized below it.
        fs::write(
            repo.path().join("src/caller.rs"),
            "pub fn invoke_runtime() {\n    // calls run_single_worker on worker\n}\n",
        )
        .unwrap();

        let res = exec
            .search_code(
                "worker run_single_worker",
                None,
                None,
                Some(2),
                Some(5),
                false,
            )
            .await;
        assert!(!res.is_error, "{}", res.content);
        let first_hdr = res
            .content
            .lines()
            .find(|l| l.starts_with("--- "))
            .expect("expected hunk header");
        assert!(
            first_hdr.starts_with("--- src/runtime.rs:"),
            "late definition past 80 hits must rank #1, got {first_hdr}\n{}",
            res.content
        );
        assert!(res.content.contains("pub async fn run_single_worker"));

        // Verify `find_cfg_test_mod_ranges` identifies only the inline `mod tests { ... }` span
        // and leaves production code after its closing brace unpenalized.
        big_rs.push_str(
            "\npub fn post_test_production(worker_id: usize) -> usize {\n    worker_id + 2\n}\n",
        );
        fs::write(repo.path().join("src/runtime.rs"), &big_rs).unwrap();
        let lines: Vec<&str> = big_rs.lines().collect();
        let cancel = GrepCancel {
            cancel_rx: None,
            worker_terminate: None,
        };
        let ranges = find_cfg_test_mod_ranges(
            &lines,
            Instant::now() + Duration::from_secs(5),
            None,
            &cancel,
        )
        .unwrap();
        assert_eq!(ranges.len(), 1, "expected exactly one inline cfg(test) mod range: {ranges:?}");
        let (cfg_start, cfg_end) = ranges[0];
        assert_eq!(lines[cfg_start - 1], "#[cfg(test)]");
        assert!(
            cfg_start > 125,
            "cfg(test) import/string literal must not trigger early cfg_start={cfg_start}"
        );
        let post_prod_line = lines
            .iter()
            .position(|l| l.starts_with("pub fn post_test_production"))
            .unwrap()
            + 1;
        assert!(
            post_prod_line > cfg_end && !line_in_cfg_test_ranges(&ranges, post_prod_line),
            "production item after closing brace must not be inside cfg(test) range {ranges:?}"
        );

        // Production item after an inline `#[cfg(test)] mod` must outrank a test-file definition
        // of the same symbol (proving the inline test penalty ended at `}`).
        fs::create_dir_all(repo.path().join("tests")).unwrap();
        fs::write(
            repo.path().join("tests/post_prod_test.rs"),
            "pub fn post_test_production(worker_id: usize) -> usize { worker_id }\n",
        )
        .unwrap();
        let post_res = exec
            .search_code("post_test_production", None, None, Some(2), Some(0), false)
            .await;
        assert!(!post_res.is_error, "{}", post_res.content);
        let post_first_hdr = post_res
            .content
            .lines()
            .find(|l| l.starts_with("--- "))
            .unwrap();
        assert!(
            post_first_hdr.starts_with("--- src/runtime.rs:"),
            "production item after inline cfg(test) mod must rank #1 ahead of tests/, got:\n{}",
            post_res.content
        );
    }

    #[tokio::test]
    async fn search_code_handles_literal_punctuation_explicit_regex_word_boundaries_and_context_lines() {
        let (repo, _logs, mut exec) = make_executor();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::create_dir_all(repo.path().join("tests")).unwrap();
        fs::create_dir_all(repo.path().join("docs")).unwrap();

        fs::write(
            repo.path().join("src/expr.rs"),
            "fn one() {}\nfn two() {}\nfn eval(a: bool, b: bool, args: &[i32], idx: usize) -> Result<i32, ()> {\n    if a || b {\n        let f = |x| x + 1;\n        let v = foo(x)?;\n        return Ok(f(args[idx]) + v);\n    }\n    Ok(0)\n}\nfn nine() {}\nfn ten() {}\n",
        )
        .unwrap();
        fs::write(
            repo.path().join("src/unrelated.rs"),
            "pub fn argsi() {}\npub fn foo() {}\npub fn plain_line() {}\n",
        )
        .unwrap();

        // Default literal mode matches Rust punctuation literally without regex misfires.
        for (query, expected) in [
            ("a || b", "if a || b {"),
            ("|x|", "let f = |x| x + 1;"),
            ("foo(x)?", "let v = foo(x)?;"),
            ("args[idx]", "return Ok(f(args[idx]) + v);"),
        ] {
            let res = exec
                .search_code(query, None, None, Some(3), Some(0), false)
                .await;
            assert!(!res.is_error, "query {query:?} failed: {}", res.content);
            assert!(
                res.content.contains("--- src/expr.rs:") && res.content.contains(expected),
                "literal query {query:?} missed {expected:?}:\n{}",
                res.content
            );
            assert!(
                !res.content.contains("src/unrelated.rs"),
                "literal query {query:?} matched unrelated file:\n{}",
                res.content
            );
        }

        // `context_lines: 0` returns strictly the matched line without ±3 expansion.
        let ctx0 = exec
            .search_code("foo(x)?", None, None, Some(1), Some(0), false)
            .await;
        assert!(!ctx0.is_error);
        assert!(ctx0.content.contains("--- src/expr.rs:6-6 (match L6) ---"));
        assert!(!ctx0.content.contains("L5:"));
        assert!(!ctx0.content.contains("L7:"));

        // `context_lines: 1` returns at most ±1 line around the match.
        let ctx1 = exec
            .search_code("foo(x)?", None, None, Some(1), Some(1), false)
            .await;
        assert!(!ctx1.is_error);
        assert!(ctx1.content.contains("--- src/expr.rs:5-7 (match L6) ---"));
        assert!(!ctx1.content.contains("L4:"));
        assert!(!ctx1.content.contains("L8:"));

        // Explicit `regex: true` supports regex patterns (including line-start and end-of-line
        // anchors on non-first lines), strips escapes from scoring terms, and rejects
        // empty-matching patterns.
        let rx_ok = exec
            .search_code(r"\bfn\s+eval\b", None, None, Some(2), Some(0), true)
            .await;
        assert!(!rx_ok.is_error, "{}", rx_ok.content);
        assert!(rx_ok.content.contains("fn eval("));

        for anchored_rx in [r"^fn two", r"fn two\(\) \{\}$", r"\Afn two\b"] {
            let rx_anchor = exec
                .search_code(anchored_rx, None, None, Some(2), Some(0), true)
                .await;
            assert!(!rx_anchor.is_error, "anchored regex {anchored_rx:?} failed: {}", rx_anchor.content);
            assert!(
                rx_anchor.content.contains("--- src/expr.rs:2-2 (match L2) ---")
                    && rx_anchor.content.contains("L2: fn two() {}"),
                "anchored regex {anchored_rx:?} missed line 2:\n{}",
                rx_anchor.content
            );
        }

        // CRLF file with end-of-line anchor matches identically to line selection.
        fs::write(
            repo.path().join("src/crlf_expr.rs"),
            "fn crlf_one() {}\r\nfn crlf_two() {}\r\n",
        )
        .unwrap();
        let rx_crlf = exec
            .search_code(r"^fn crlf_two\(\) \{\}$", None, None, Some(2), Some(0), true)
            .await;
        assert!(!rx_crlf.is_error, "{}", rx_crlf.content);
        assert!(
            rx_crlf.content.contains("--- src/crlf_expr.rs:2-2 (match L2) ---"),
            "CRLF anchored regex missed line 2:\n{}",
            rx_crlf.content
        );

        let compiled_rx = compile_search_query(r"\bfn\s+eval\b", true).unwrap();
        let term_names: Vec<&str> = compiled_rx.terms.iter().map(|t| t.lower.as_str()).collect();
        assert!(
            term_names.contains(&"eval") && term_names.contains(&"fn") && !term_names.contains(&"bfn"),
            "regex escapes leaked into scoring terms: {term_names:?}"
        );

        for empty_rx in ["a|", ".*", "|x|"] {
            let rx_err = exec
                .search_code(empty_rx, None, None, Some(2), Some(0), true)
                .await;
            assert!(
                rx_err.is_error,
                "empty-matching regex {empty_rx:?} must be rejected, got: {}",
                rx_err.content
            );
        }

        // Word-boundary `want_test` / `want_doc`: `latest_closed_gop_keyframe` and `protocol` do
        // not disable test/doc demotion, whereas whole words `tests` and `docs` do.
        let latest_q = compile_search_query("latest_closed_gop_keyframe", false).unwrap();
        assert!(!latest_q.want_test);
        let proto_q = compile_search_query("protocol docker document", false).unwrap();
        assert!(!proto_q.want_doc);
        let test_q = compile_search_query("unit tests fixture", false).unwrap();
        assert!(test_q.want_test);
        let doc_q = compile_search_query("readme docs", false).unwrap();
        assert!(doc_q.want_doc);

        fs::write(
            repo.path().join("src/video.rs"),
            "pub fn latest_closed_gop_keyframe() -> u64 { 0 }\n",
        )
        .unwrap();
        fs::write(
            repo.path().join("tests/video_test.rs"),
            "pub fn latest_closed_gop_keyframe() -> u64 { 1 }\n",
        )
        .unwrap();
        let prod_first = exec
            .search_code("latest_closed_gop_keyframe", None, None, Some(2), Some(0), false)
            .await;
        let first_hdr = prod_first
            .content
            .lines()
            .find(|l| l.starts_with("--- "))
            .unwrap();
        assert!(
            first_hdr.starts_with("--- src/video.rs:"),
            "expected production definition ahead of test file, got {first_hdr}\n{}",
            prod_first.content
        );
    }

    #[tokio::test]
    async fn search_code_applies_glob_on_single_file_target_and_respects_hidden_path_targeting() {
        let (repo, _logs, mut exec) = make_executor();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::create_dir_all(repo.path().join(".github/workflows")).unwrap();
        fs::write(
            repo.path().join("src/main.rs"),
            "pub fn single_target_probe() -> usize { 7 }\n",
        )
        .unwrap();
        fs::write(
            repo.path().join(".github/workflows/ci.yml"),
            "name: hidden_ci_probe\n",
        )
        .unwrap();

        // Single-file `path` with mismatched `glob` must return no matches instead of ignoring `glob`.
        let mismatched = exec
            .search_code(
                "single_target_probe",
                Some("src/main.rs"),
                Some("*.py"),
                Some(3),
                Some(2),
                false,
            )
            .await;
        assert!(!mismatched.is_error, "{}", mismatched.content);
        assert!(
            mismatched.content.contains("No matches found"),
            "expected glob mismatch on single-file target to return no matches, got:\n{}",
            mismatched.content
        );

        let mismatched_dir_glob = exec
            .search_code(
                "single_target_probe",
                Some("src/main.rs"),
                Some("other/*.rs"),
                Some(3),
                Some(2),
                false,
            )
            .await;
        assert!(!mismatched_dir_glob.is_error);
        assert!(mismatched_dir_glob.content.contains("No matches found"));

        // Matching basename and repo-relative path globs behave identically for both single-file
        // `path: "src/main.rs"` and directory `path: "src"`.
        for target_path in ["src/main.rs", "src"] {
            for matching_glob in ["*.rs", "src/*.rs", "main.rs"] {
                let matched = exec
                    .search_code(
                        "single_target_probe",
                        Some(target_path),
                        Some(matching_glob),
                        Some(3),
                        Some(2),
                        false,
                    )
                    .await;
                assert!(
                    !matched.is_error && matched.content.contains("--- src/main.rs:"),
                    "glob {matching_glob:?} on path {target_path:?} should match src/main.rs, got:\n{}",
                    matched.content
                );
            }
            for non_matching_glob in ["*.py", "other/*.rs"] {
                let missed = exec
                    .search_code(
                        "single_target_probe",
                        Some(target_path),
                        Some(non_matching_glob),
                        Some(3),
                        Some(2),
                        false,
                    )
                    .await;
                assert!(
                    !missed.is_error && missed.content.contains("No matches found"),
                    "glob {non_matching_glob:?} on path {target_path:?} should not match src/main.rs, got:\n{}",
                    missed.content
                );
            }
        }

        // Hidden dot-paths are skipped on repo-root search, but found when targeted via `path`.
        let root_hidden = exec
            .search_code("hidden_ci_probe", Some("."), None, Some(3), Some(2), false)
            .await;
        assert!(!root_hidden.is_error);
        assert!(root_hidden.content.contains("No matches found"));

        let targeted_hidden = exec
            .search_code(
                "hidden_ci_probe",
                Some(".github"),
                None,
                Some(3),
                Some(2),
                false,
            )
            .await;
        assert!(!targeted_hidden.is_error, "{}", targeted_hidden.content);
        assert!(targeted_hidden.content.contains("--- .github/workflows/ci.yml:"));
    }

    #[tokio::test]
    async fn search_code_overlay_respects_nested_gitignores_single_file_glob_and_deadline() {
        let repo = TempDir::new().unwrap();
        let upper = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();

        fs::create_dir_all(repo.path().join("src/sub")).unwrap();
        fs::create_dir_all(repo.path().join("unrelated_big")).unwrap();
        fs::write(repo.path().join(".gitignore"), "*.gen.rs\n").unwrap();
        // Nested lowerdir `.gitignore` unignores `keep.gen.rs` and ignores `local_drop.rs`.
        fs::write(
            repo.path().join("src/sub/.gitignore"),
            "!keep.gen.rs\nlocal_drop.rs\n",
        )
        .unwrap();
        fs::write(repo.path().join("src/base.rs"), "pub fn base_fn() {}\n").unwrap();
        // Unrelated directories in lowerdir should never be walked by overlay `.gitignore` loading.
        for i in 0..40 {
            let dir = repo.path().join(format!("unrelated_big/pkg_{i:02}"));
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join(".gitignore"), "*.tmp\n").unwrap();
            fs::write(dir.join("lib.rs"), format!("pub fn unrelated_{i}() {{}}\n")).unwrap();
        }

        // Populate writable `upper_dir` with nested files and an upper-created `.gitignore`.
        fs::create_dir_all(upper.path().join("src/sub")).unwrap();
        fs::create_dir_all(upper.path().join("src/upper_pkg")).unwrap();
        fs::write(
            upper.path().join("src/sub/keep.gen.rs"),
            "pub fn nested_overlay_probe() -> usize { 1 }\n",
        )
        .unwrap();
        fs::write(
            upper.path().join("src/sub/drop.gen.rs"),
            "pub fn nested_overlay_probe() -> usize { 2 }\n",
        )
        .unwrap();
        fs::write(
            upper.path().join("src/sub/local_drop.rs"),
            "pub fn nested_overlay_probe() -> usize { 3 }\n",
        )
        .unwrap();
        fs::write(
            upper.path().join("src/upper_pkg/.gitignore"),
            "upper_ignored.rs\n",
        )
        .unwrap();
        fs::write(
            upper.path().join("src/upper_pkg/upper_ignored.rs"),
            "pub fn nested_overlay_probe() -> usize { 4 }\n",
        )
        .unwrap();
        fs::write(
            upper.path().join("src/upper_pkg/upper_kept.rs"),
            "pub fn nested_overlay_probe() -> usize { 5 }\n",
        )
        .unwrap();

        let overlay = OverlayMountSpec {
            lower_dir: repo.path().to_path_buf(),
            merged_dir: upper.path().to_path_buf(),
            upper_dir: upper.path().to_path_buf(),
            work_dir: upper.path().to_path_buf(),
            read_only: false,
        };
        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            overlay,
            logs.path().to_path_buf(),
        );

        let scoped = exec
            .search_code(
                "nested_overlay_probe",
                Some("src"),
                Some("*.rs"),
                Some(10),
                Some(2),
                false,
            )
            .await;
        assert!(!scoped.is_error, "{}", scoped.content);
        assert!(scoped.content.contains("--- src/sub/keep.gen.rs:"));
        assert!(scoped.content.contains("--- src/upper_pkg/upper_kept.rs:"));
        assert!(!scoped.content.contains("src/sub/drop.gen.rs"));
        assert!(!scoped.content.contains("src/sub/local_drop.rs"));
        assert!(!scoped.content.contains("src/upper_pkg/upper_ignored.rs"));

        // Single-file `path` targeting an upper-only file also honors `glob`.
        let upper_single_miss = exec
            .search_code(
                "nested_overlay_probe",
                Some("src/upper_pkg/upper_kept.rs"),
                Some("*.py"),
                Some(3),
                Some(2),
                false,
            )
            .await;
        assert!(!upper_single_miss.is_error);
        assert!(upper_single_miss.content.contains("No matches found"));

        let upper_single_hit = exec
            .search_code(
                "nested_overlay_probe",
                Some("src/upper_pkg/upper_kept.rs"),
                Some("*.rs"),
                Some(3),
                Some(2),
                false,
            )
            .await;
        assert!(!upper_single_hit.is_error);
        assert!(upper_single_hit.content.contains("--- src/upper_pkg/upper_kept.rs:"));

        // Active `modify` overlay respects `deadline` cleanly instead of blocking in an unbounded
        // `.gitignore` walk.
        let started = Instant::now();
        let timed = exec
            .search_code_with_limits(
                &SearchCodeArgs {
                    query: "nested_overlay_probe".into(),
                    path: Some("src".into()),
                    glob: None,
                    max_hunks: Some(3),
                    context_lines: Some(2),
                    regex: Some(false),
                },
                SearchLimits {
                    deadline: Duration::from_nanos(1),
                    max_total_bytes: SEARCH_CODE_MAX_TOTAL_BYTES,
                    max_hunk_bytes: SEARCH_CODE_MAX_HUNK_BYTES,
                },
            )
            .await;
        assert!(!timed.is_error, "{}", timed.content);
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(
            timed.content.contains("deadline"),
            "expected deadline notice in active modify overlay, got:\n{}",
            timed.content
        );

        // Directly verify an already-expired deadline on a direct single-file target returns a
        // timeout notice without scanning or returning ordinary matches.
        let direct_timed = exec
            .search_code_with_limits(
                &SearchCodeArgs {
                    query: "nested_overlay_probe".into(),
                    path: Some("src/upper_pkg/upper_kept.rs".into()),
                    glob: None,
                    max_hunks: Some(3),
                    context_lines: Some(2),
                    regex: Some(false),
                },
                SearchLimits {
                    deadline: Duration::ZERO,
                    max_total_bytes: SEARCH_CODE_MAX_TOTAL_BYTES,
                    max_hunk_bytes: SEARCH_CODE_MAX_HUNK_BYTES,
                },
            )
            .await;
        assert!(!direct_timed.is_error, "{}", direct_timed.content);
        assert!(
            direct_timed.content.contains("deadline")
                && !direct_timed.content.contains("--- src/upper_pkg/upper_kept.rs:"),
            "expired budget on direct file must report deadline without scanning, got:\n{}",
            direct_timed.content
        );

        // An `upper_dir` containing solely a pruned `target/` directory returns lowerdir matches
        // cleanly without surfacing `target/` build artifacts.
        let target_only_upper = TempDir::new().unwrap();
        fs::create_dir_all(target_only_upper.path().join("target/debug")).unwrap();
        fs::write(
            target_only_upper.path().join("target/debug/gen.rs"),
            "pub fn base_fn() { /* build artifact */ }\n",
        )
        .unwrap();
        let mut target_only_exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                merged_dir: target_only_upper.path().to_path_buf(),
                upper_dir: target_only_upper.path().to_path_buf(),
                work_dir: target_only_upper.path().to_path_buf(),
                read_only: false,
            },
            logs.path().to_path_buf(),
        );
        let target_only_res = target_only_exec
            .search_code("base_fn", Some("."), None, Some(5), Some(2), false)
            .await;
        assert!(!target_only_res.is_error, "{}", target_only_res.content);
        assert!(target_only_res.content.contains("--- src/base.rs:"));
        assert!(!target_only_res.content.contains("target/debug/gen.rs"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn search_code_and_grep_share_overlay_symlink_and_ignore_visibility() {
        // 1) Upper regular file replacing a lower symlink must shadow the lower target in both
        //    `grep` and `search_code` while preserving the requested path `alias.txt`.
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src/real")).unwrap();
        fs::write(repo.path().join("original.txt"), "needle from lower target\n").unwrap();
        std::os::unix::fs::symlink(
            repo.path().join("original.txt"),
            repo.path().join("alias.txt"),
        )
        .unwrap();
        fs::write(repo.path().join("src/real/old.rs"), "pub fn dir_alias_old() {}\n").unwrap();
        fs::write(repo.path().join("masked.rs"), "pub fn ignore_flip_hit() {}\n").unwrap();
        fs::write(repo.path().join("revealed.rs"), "pub fn ignore_flip_hit() {}\n").unwrap();
        fs::write(repo.path().join(".gitignore"), "revealed.rs\n").unwrap();
        fs::write(repo.path().join("dot_masked.rs"), "pub fn dot_ignore_flip() {}\n").unwrap();
        fs::write(repo.path().join("dot_revealed.rs"), "pub fn dot_ignore_flip() {}\n").unwrap();
        fs::write(repo.path().join(".ignore"), "dot_revealed.rs\n").unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("src/real")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        fs::write(upper_dir.join("alias.txt"), "needle from upper file\n").unwrap();
        fs::write(upper_dir.join("src/real/new.rs"), "pub fn dir_alias_new() {}\n").unwrap();
        std::os::unix::fs::symlink("real", upper_dir.join("src/alias")).unwrap();
        // Upper `.gitignore` and `.ignore` invert visibility of lower-only files.
        fs::write(upper_dir.join(".gitignore"), "masked.rs\n").unwrap();
        fs::write(upper_dir.join(".ignore"), "dot_masked.rs\n").unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let grep_alias = exec.grep("needle", Some("alias.txt"), None, None, None).await;
        let sc_alias = exec
            .search_code("needle", Some("alias.txt"), None, Some(3), Some(0), false)
            .await;
        assert!(!grep_alias.is_error && grep_alias.content.contains("alias.txt:1:needle from upper file"));
        assert!(
            !sc_alias.is_error
                && sc_alias.content.contains("--- alias.txt:1-1 (match L1) ---")
                && sc_alias.content.contains("needle from upper file")
                && !sc_alias.content.contains("lower target")
                && !sc_alias.content.contains("original.txt"),
            "search_code must resolve upper regular file shadowing lower symlink:\n{}",
            sc_alias.content
        );

        // 2) Upper directory symlink to a merged lower+upper directory walks both layers and
        //    displays the requested alias prefix in both `grep` and `search_code`.
        let grep_dir = exec.grep("dir_alias_", Some("src/alias"), None, None, None).await;
        let sc_dir = exec
            .search_code("dir_alias_old dir_alias_new", Some("src/alias"), None, Some(5), Some(0), false)
            .await;
        assert!(
            !grep_dir.is_error
                && grep_dir.content.contains("src/alias/old.rs:1:")
                && grep_dir.content.contains("src/alias/new.rs:1:"),
            "grep dir alias failed:\n{}",
            grep_dir.content
        );
        assert!(
            !sc_dir.is_error
                && sc_dir.content.contains("--- src/alias/old.rs:")
                && sc_dir.content.contains("--- src/alias/new.rs:"),
            "search_code dir alias must see both lower and upper files under requested prefix:\n{}",
            sc_dir.content
        );

        // 3) Upper `.gitignore` and `.ignore` overrides apply to lower-only files in both tools.
        let grep_gi = exec.grep("ignore_flip_hit", None, None, None, None).await;
        let sc_gi = exec
            .search_code("ignore_flip_hit", None, None, Some(5), Some(0), false)
            .await;
        assert!(!grep_gi.is_error && grep_gi.content.contains("revealed.rs") && !grep_gi.content.contains("masked.rs"));
        assert!(
            !sc_gi.is_error
                && sc_gi.content.contains("--- revealed.rs:")
                && !sc_gi.content.contains("masked.rs"),
            "search_code must honor upper .gitignore override on lower-only files:\n{}",
            sc_gi.content
        );

        let grep_dot_ign = exec.grep("dot_ignore_flip", None, None, None, None).await;
        let sc_dot_ign = exec
            .search_code("dot_ignore_flip", None, None, Some(5), Some(0), false)
            .await;
        assert!(
            !grep_dot_ign.is_error
                && grep_dot_ign.content.contains("dot_revealed.rs")
                && !grep_dot_ign.content.contains("dot_masked.rs")
        );
        assert!(
            !sc_dot_ign.is_error
                && sc_dot_ign.content.contains("--- dot_revealed.rs:")
                && !sc_dot_ign.content.contains("dot_masked.rs"),
            "search_code must honor upper .ignore override on lower-only files:\n{}",
            sc_dot_ign.content
        );
    }

    #[tokio::test]
    async fn search_code_keeps_all_literal_terms_declined_merges_and_strict_budgets() {
        let (repo, _logs, mut exec) = make_executor();
        fs::create_dir_all(repo.path().join("src")).unwrap();

        // 1) All literal terms (beyond 6 and single-character tokens) stay eligible to match.
        fs::write(repo.path().join("src/seventh.rs"), "pub fn eta() -> usize { 7 }\n").unwrap();
        let seven_terms = exec
            .search_code(
                "alpha beta gamma delta epsilon zeta eta",
                None,
                None,
                Some(3),
                Some(0),
                false,
            )
            .await;
        assert!(
            !seven_terms.is_error && seven_terms.content.contains("--- src/seventh.rs:1-1 (match L1) ---"),
            "7th literal term `eta` must stay eligible to match:\n{}",
            seven_terms.content
        );

        // 2) Declined merge keeps valid hits as separate hunks (both `context_lines: 0` and
        //    positive context beyond the first hunk's window).
        fs::write(
            repo.path().join("src/merge_decline.rs"),
            "pub fn target_sym() {}\n// target_sym adjacent comment\nfn a() {}\nfn b() {}\nfn c() {}\nfn d() {}\n// target_sym beyond context\n",
        )
        .unwrap();
        let ctx0_both = exec
            .search_code(
                "target_sym",
                Some("src/merge_decline.rs"),
                None,
                Some(3),
                Some(0),
                false,
            )
            .await;
        assert!(!ctx0_both.is_error, "{}", ctx0_both.content);
        assert!(
            ctx0_both.content.contains("--- src/merge_decline.rs:1-1 (match L1) ---")
                && ctx0_both.content.contains("--- src/merge_decline.rs:2-2 (match L2) ---"),
            "declined merge with context_lines=0 must preserve adjacent comment hit:\n{}",
            ctx0_both.content
        );

        let ctx2_both = exec
            .search_code(
                "target_sym",
                Some("src/merge_decline.rs"),
                None,
                Some(3),
                Some(2),
                false,
            )
            .await;
        assert!(!ctx2_both.is_error, "{}", ctx2_both.content);
        assert!(
            ctx2_both.content.contains("--- src/merge_decline.rs:1-3 (match L1) ---")
                && ctx2_both.content.contains("match L7"),
            "declined merge beyond positive context must remain selectable:\n{}",
            ctx2_both.content
        );

        // 3) Per-hunk byte budget includes the `--- path:s-e (match Lx) ---\n` header, later
        //    smaller candidates are tried when a larger candidate exceeds remaining budget, and
        //    the no-match branch enforces `max_total_bytes` even on huge equivalent root paths.
        let mut dense = String::new();
        for i in 1..=200 {
            dense.push_str(&format!(
                "pub fn budget_probe_{i:03}() {{ let v = \"{}\"; }}\n",
                "x".repeat(70)
            ));
        }
        fs::write(repo.path().join("src/big_a.rs"), &dense).unwrap();
        fs::write(repo.path().join("src/big_b.rs"), &dense).unwrap();
        fs::write(
            repo.path().join("src/tiny_c.rs"),
            "// budget_probe small\n",
        )
        .unwrap();

        let per_hunk_cap = 300;
        let total_cap = 500;
        let budgeted = exec
            .search_code_with_limits(
                &SearchCodeArgs {
                    query: "budget_probe".into(),
                    path: Some("src".into()),
                    glob: None,
                    max_hunks: Some(5),
                    context_lines: Some(30),
                    regex: Some(false),
                },
                SearchLimits {
                    deadline: SEARCH_CODE_DEADLINE,
                    max_total_bytes: total_cap,
                    max_hunk_bytes: per_hunk_cap,
                },
            )
            .await;
        assert!(!budgeted.is_error, "{}", budgeted.content);
        assert!(
            budgeted.content.len() <= total_cap,
            "total rendered output exceeded {total_cap}: {}",
            budgeted.content.len()
        );
        // Every individual rendered hunk block (header + lines) must fit within `per_hunk_cap`.
        let block_sections: Vec<&str> = budgeted.content.split("--- ").skip(1).collect();
        assert!(
            block_sections.len() >= 2,
            "expected smaller candidate `src/tiny_c.rs` to fit after first hunk:\n{}",
            budgeted.content
        );
        assert!(
            budgeted.content.contains("--- src/tiny_c.rs:"),
            "expected selection to skip oversized second candidate and include smaller tiny_c.rs:\n{}",
            budgeted.content
        );
        for section in block_sections {
            let block_len = "--- ".len() + section.len();
            assert!(
                block_len <= per_hunk_cap,
                "rendered hunk block ({block_len}B) exceeded max_hunk_bytes ({per_hunk_cap}B):\n--- {section}"
            );
        }

        let long_root_path = "./".repeat(6_000);
        let no_match_budgeted = exec
            .search_code_with_limits(
                &SearchCodeArgs {
                    query: "definitely_absent_symbol_999".into(),
                    path: Some(long_root_path),
                    glob: None,
                    max_hunks: Some(3),
                    context_lines: Some(2),
                    regex: Some(false),
                },
                SearchLimits {
                    deadline: SEARCH_CODE_DEADLINE,
                    max_total_bytes: 256,
                    max_hunk_bytes: 256,
                },
            )
            .await;
        assert!(!no_match_budgeted.is_error);
        assert!(
            no_match_budgeted.content.len() <= 256,
            "no-match output exceeded 256B budget: {} bytes",
            no_match_budgeted.content.len()
        );

        // Synthetic tiny total budget where matches exist (`hunks` non-empty) but no hunk header
        // fits inside the remaining envelope emits a budget-omitted notice rather than reporting
        // "No matches found".
        let tiny_total_cap = 48;
        let budget_omitted = exec
            .search_code_with_limits(
                &SearchCodeArgs {
                    query: "budget_probe".into(),
                    path: Some("src/tiny_c.rs".into()),
                    glob: None,
                    max_hunks: Some(3),
                    context_lines: Some(1),
                    regex: Some(false),
                },
                SearchLimits {
                    deadline: SEARCH_CODE_DEADLINE,
                    max_total_bytes: tiny_total_cap,
                    max_hunk_bytes: 300,
                },
            )
            .await;
        assert!(!budget_omitted.is_error);
        assert!(
            budget_omitted.content.len() <= tiny_total_cap,
            "budget-omitted output exceeded {tiny_total_cap}B: {}",
            budget_omitted.content.len()
        );
        assert!(
            !budget_omitted.content.contains("No matches found")
                && budget_omitted.content.contains("matched 1 files"),
            "tiny-budget match omission must not report 'No matches found':\n{}",
            budget_omitted.content
        );
    }

    #[tokio::test]
    async fn search_code_reports_unsearched_explicit_files_and_handles_cfg_test_edge_cases() {
        let (repo, _logs, mut exec) = make_executor();
        fs::create_dir_all(repo.path().join("src")).unwrap();

        // 1) Explicit file > 1 MiB reports an explicit skipped error instead of "No matches found".
        let oversized = repo.path().join("src/huge.rs");
        fs::write(&oversized, "a".repeat(SEARCH_MAX_FILE_BYTES as usize + 64)).unwrap();
        let huge_res = exec
            .search_code("aaa", Some("src/huge.rs"), None, Some(3), Some(0), false)
            .await;
        assert!(
            huge_res.is_error && huge_res.content.contains("exceeds the 1 MiB"),
            "explicit oversized file must report skipped reason:\n{}",
            huge_res.content
        );

        // 2) Explicit binary file reports skipped binary error, while empty file is a genuine miss.
        fs::write(repo.path().join("src/blob.bin"), b"\x00needle\x01").unwrap();
        let bin_res = exec
            .search_code("needle", Some("src/blob.bin"), None, Some(3), Some(0), false)
            .await;
        assert!(
            bin_res.is_error && bin_res.content.contains("binary file"),
            "explicit binary file must report skipped reason:\n{}",
            bin_res.content
        );

        fs::write(repo.path().join("src/empty.rs"), "").unwrap();
        let empty_res = exec
            .search_code("needle", Some("src/empty.rs"), None, Some(3), Some(0), false)
            .await;
        assert!(!empty_res.is_error && empty_res.content.contains("No matches found"));

        // 3) Explicit unreadable file surfaces a read error (skipped under root euid 0).
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if unsafe { libc::geteuid() } != 0 {
                let secret = repo.path().join("src/unreadable.rs");
                fs::write(&secret, "pub fn needle() {}\n").unwrap();
                fs::set_permissions(&secret, fs::Permissions::from_mode(0o000)).unwrap();
                let err_res = exec
                    .search_code("needle", Some("src/unreadable.rs"), None, Some(3), Some(0), false)
                    .await;
                let _ = fs::set_permissions(&secret, fs::Permissions::from_mode(0o644));
                assert!(
                    err_res.is_error && err_res.content.contains("failed to read"),
                    "explicit unreadable file must surface read error:\n{}",
                    err_res.content
                );
            }
        }

        // 4) Single-pass `find_cfg_test_mod_ranges` stays linear on thousands of consecutive
        //    `#[cfg(test)]` attributes and accurately closes modules containing braces inside
        //    strings, raw strings, char literals, comments, and lifetimes.
        let mut attr_stress = String::new();
        for _ in 0..4_000 {
            attr_stress.push_str("#[cfg(test)]\n");
        }
        attr_stress.push_str("mod t {\n    fn f<'a>(s: &'a str) {\n        let _ = (\"}\", r#\"}\"# , '}', /* } */ // }\n        );\n    }\n}\npub fn after_braces() {}\n");
        let lines: Vec<&str> = attr_stress.lines().collect();
        let cancel = GrepCancel {
            cancel_rx: None,
            worker_terminate: None,
        };
        let started = Instant::now();
        let ranges = find_cfg_test_mod_ranges(
            &lines,
            Instant::now() + Duration::from_secs(5),
            None,
            &cancel,
        )
        .unwrap();
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "attribute scan should stay linear, took {:?}",
            started.elapsed()
        );
        assert_eq!(ranges, vec![(1, 4_006)]);
        assert!(!line_in_cfg_test_ranges(&ranges, 4_007));

        // Inline and multi-line block comments between `#[cfg(test)]` and `mod` on the same line
        // still identify the inline test module without bleeding into trailing production code.
        let comment_mod = "\
#[cfg(test)] /* inline note */ mod one {
    fn t1() {}
}
pub fn prod_between() {}
#[cfg(test)] /* multi
line /* nested */ end */ mod two {
    fn t2() {}
}
pub fn prod_after() {}
";
        let comment_lines: Vec<&str> = comment_mod.lines().collect();
        let comment_ranges = find_cfg_test_mod_ranges(
            &comment_lines,
            Instant::now() + Duration::from_secs(5),
            None,
            &cancel,
        )
        .unwrap();
        assert_eq!(comment_ranges, vec![(1, 3), (5, 8)]);
        assert!(!line_in_cfg_test_ranges(&comment_ranges, 4));
        assert!(!line_in_cfg_test_ranges(&comment_ranges, 9));

        // 5) Cancellation channel stops `search_code` promptly with an explicit error.
        let (tx, rx) = tokio::sync::watch::channel(true);
        let cancelled = exec
            .search_code_with_limits_and_cancel(
                &SearchCodeArgs {
                    query: "needle".into(),
                    path: Some("src/empty.rs".into()),
                    glob: None,
                    max_hunks: Some(3),
                    context_lines: Some(0),
                    regex: Some(false),
                },
                SearchLimits::default(),
                Some(rx),
                None,
            )
            .await;
        drop(tx);
        assert!(
            cancelled.is_error && cancelled.content.contains("cancelled"),
            "cancelled search_code must return cancelled error:\n{}",
            cancelled.content
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn ignore_file_reads_stay_confined_to_workspace_and_honor_overlay_git_exclude() {
        let outside = TempDir::new().unwrap();
        let outside_rules = outside.path().join("outside_rules.txt");
        fs::write(&outside_rules, "*.rs\n").unwrap();

        // 1) Non-overlay repo: root `.gitignore`, nested `.gitignore`, and `.git/info/exclude`
        //    symlinks pointing outside the workspace must never be read as ignore rules.
        let (repo, _logs, mut exec) = make_executor();
        fs::create_dir_all(repo.path().join(".git/info")).unwrap();
        fs::create_dir_all(repo.path().join("src/sub")).unwrap();
        fs::write(repo.path().join("src/visible.rs"), "pub fn confined_probe() {}\n").unwrap();
        fs::write(
            repo.path().join("src/sub/nested.rs"),
            "pub fn confined_probe_nested() {}\n",
        )
        .unwrap();
        std::os::unix::fs::symlink(&outside_rules, repo.path().join(".gitignore")).unwrap();
        std::os::unix::fs::symlink(&outside_rules, repo.path().join("src/sub/.gitignore"))
            .unwrap();
        std::os::unix::fs::symlink(&outside_rules, repo.path().join(".git/info/exclude"))
            .unwrap();

        let sc_non_ov = exec
            .search_code("confined_probe", None, None, Some(5), Some(0), false)
            .await;
        assert!(!sc_non_ov.is_error, "{}", sc_non_ov.content);
        assert!(
            sc_non_ov.content.contains("src/visible.rs")
                && sc_non_ov.content.contains("src/sub/nested.rs"),
            "outside-workspace ignore symlinks must not suppress non-overlay search_code:\n{}",
            sc_non_ov.content
        );
        let grep_non_ov = exec.grep("confined_probe", None, None, None, None).await;
        assert!(!grep_non_ov.is_error, "{}", grep_non_ov.content);
        assert!(
            grep_non_ov.content.contains("src/visible.rs")
                && grep_non_ov.content.contains("src/sub/nested.rs"),
            "outside-workspace ignore symlinks must not suppress non-overlay grep:\n{}",
            grep_non_ov.content
        );

        // 2) Writable overlay: lower-layer and upper-layer outside-workspace ignore symlinks are
        //    blocked, while in-repo symlinks still work, and upper `.git/info/exclude`
        //    replacements and opacity take precedence over lower `.git/info/exclude`.
        let ov_repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let ov_logs = TempDir::new().unwrap();
        fs::create_dir_all(ov_repo.path().join(".git/info")).unwrap();
        fs::create_dir_all(ov_repo.path().join("src/sub")).unwrap();
        fs::create_dir_all(ov_repo.path().join("rules")).unwrap();
        fs::write(ov_repo.path().join("rules/local.ignore"), "locally_ignored.rs\n").unwrap();
        fs::write(
            ov_repo.path().join(".git/info/exclude"),
            "lower_excluded.rs\n",
        )
        .unwrap();
        fs::write(
            ov_repo.path().join("src/lower_excluded.rs"),
            "pub fn exclude_probe_lower() {}\n",
        )
        .unwrap();
        fs::write(
            ov_repo.path().join("src/upper_excluded.rs"),
            "pub fn exclude_probe_upper() {}\n",
        )
        .unwrap();
        fs::write(
            ov_repo.path().join("src/locally_ignored.rs"),
            "pub fn exclude_probe_local() {}\n",
        )
        .unwrap();
        fs::write(
            ov_repo.path().join("src/sub/visible.rs"),
            "pub fn exclude_probe_sub() {}\n",
        )
        .unwrap();
        std::os::unix::fs::symlink(
            "rules/local.ignore",
            ov_repo.path().join(".gitignore"),
        )
        .unwrap();
        std::os::unix::fs::symlink(&outside_rules, ov_repo.path().join("src/sub/.gitignore"))
            .unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join(".git/info")).unwrap();
        fs::create_dir_all(upper_dir.join("src")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        // Upper `.ignore` symlink pointing outside must be ignored.
        std::os::unix::fs::symlink(&outside_rules, upper_dir.join(".ignore")).unwrap();
        // Upper `.git/info/exclude` replaces lower `.git/info/exclude`.
        fs::write(
            upper_dir.join(".git/info/exclude"),
            "upper_excluded.rs\n",
        )
        .unwrap();

        let mut ov_exec = ToolExecutor::new_overlay(
            ov_repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: ov_repo.path().to_path_buf(),
                upper_dir: upper_dir.clone(),
                work_dir,
                merged_dir,
                read_only: false,
            },
            ov_logs.path().to_path_buf(),
        );

        let sc_ov = ov_exec
            .search_code("exclude_probe", None, None, Some(10), Some(0), false)
            .await;
        assert!(!sc_ov.is_error, "{}", sc_ov.content);
        assert!(
            sc_ov.content.contains("src/lower_excluded.rs")
                && sc_ov.content.contains("src/sub/visible.rs")
                && !sc_ov.content.contains("src/upper_excluded.rs")
                && !sc_ov.content.contains("src/locally_ignored.rs"),
            "overlay search_code must honor upper .git/info/exclude, in-repo symlink, and reject outside symlinks:\n{}",
            sc_ov.content
        );
        let grep_ov = ov_exec.grep("exclude_probe", None, None, None, None).await;
        assert!(!grep_ov.is_error, "{}", grep_ov.content);
        assert!(
            grep_ov.content.contains("src/lower_excluded.rs")
                && grep_ov.content.contains("src/sub/visible.rs")
                && !grep_ov.content.contains("src/upper_excluded.rs")
                && !grep_ov.content.contains("src/locally_ignored.rs"),
            "overlay grep must match search_code on .git/info/exclude and confined ignore files:\n{}",
            grep_ov.content
        );

        // Removing upper `.git/info/exclude` and marking `upper/.git/info` opaque hides lower
        // `.git/info/exclude` too, leaving both `lower_excluded.rs` and `upper_excluded.rs` visible.
        fs::remove_file(upper_dir.join(".git/info/exclude")).unwrap();
        mark_overlay_opaque_directory(&upper_dir.join(".git/info")).unwrap();
        let sc_opaque = ov_exec
            .search_code("exclude_probe", None, None, Some(10), Some(0), false)
            .await;
        assert!(!sc_opaque.is_error, "{}", sc_opaque.content);
        assert!(
            sc_opaque.content.contains("src/lower_excluded.rs")
                && sc_opaque.content.contains("src/upper_excluded.rs"),
            "opaque upper .git/info must hide lower .git/info/exclude in search_code:\n{}",
            sc_opaque.content
        );
        let grep_opaque = ov_exec.grep("exclude_probe", None, None, None, None).await;
        assert!(!grep_opaque.is_error, "{}", grep_opaque.content);
        assert!(
            grep_opaque.content.contains("src/lower_excluded.rs")
                && grep_opaque.content.contains("src/upper_excluded.rs"),
            "opaque upper .git/info must hide lower .git/info/exclude in grep:\n{}",
            grep_opaque.content
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn lower_symlink_target_reads_merged_overlay_edits_and_deletions() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::write(
            repo.path().join("src/real.rs"),
            "pub fn symlink_target_probe() { /* lower original */ }\n",
        )
        .unwrap();
        std::os::unix::fs::symlink("src/real.rs", repo.path().join("alias.rs")).unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("src")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        fs::write(
            upper_dir.join("src/real.rs"),
            "pub fn symlink_target_probe() { /* upper edited */ }\n",
        )
        .unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir: upper_dir.clone(),
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let sc_edited = exec
            .search_code(
                "symlink_target_probe",
                Some("alias.rs"),
                None,
                Some(3),
                Some(0),
                false,
            )
            .await;
        assert!(!sc_edited.is_error, "{}", sc_edited.content);
        assert!(
            sc_edited.content.contains("upper edited")
                && !sc_edited.content.contains("lower original"),
            "search_code via lower symlink must read upper-edited target:\n{}",
            sc_edited.content
        );
        let grep_edited = exec
            .grep("symlink_target_probe", Some("alias.rs"), None, None, None)
            .await;
        assert!(!grep_edited.is_error, "{}", grep_edited.content);
        assert!(
            grep_edited.content.contains("upper edited")
                && !grep_edited.content.contains("lower original"),
            "grep via lower symlink must read upper-edited target:\n{}",
            grep_edited.content
        );

        // Deleting `src/real.rs` via an opaque upper `src/` directory must make `alias.rs`
        // resolve as missing instead of falling back to the original lower file.
        fs::remove_file(upper_dir.join("src/real.rs")).unwrap();
        mark_overlay_opaque_directory(&upper_dir.join("src")).unwrap();

        let sc_deleted = exec
            .search_code(
                "symlink_target_probe",
                Some("alias.rs"),
                None,
                Some(3),
                Some(0),
                false,
            )
            .await;
        assert!(
            sc_deleted.is_error && sc_deleted.content.contains("does not exist"),
            "search_code via lower symlink to deleted target must fail cleanly:\n{}",
            sc_deleted.content
        );
        let grep_deleted = exec
            .grep("symlink_target_probe", Some("alias.rs"), None, None, None)
            .await;
        assert!(
            grep_deleted.is_error && grep_deleted.content.contains("does not exist"),
            "grep via lower symlink to deleted target must fail cleanly:\n{}",
            grep_deleted.content
        );
    }

    #[tokio::test]
    async fn search_code_deadline_enforced_during_ignore_rule_loading() {
        let (repo, _logs, mut exec) = make_executor();
        fs::create_dir_all(repo.path().join("src/sub")).unwrap();
        fs::write(repo.path().join("src/sub/keep.rs"), "pub fn rule_deadline_probe() {}\n")
            .unwrap();

        // Build a large `.gitignore` with 120,000 patterns to exercise cooperative timeout during
        // both root and nested ignore-file loading.
        let mut huge_ignore = String::with_capacity(120_000 * 24);
        for i in 0..120_000 {
            huge_ignore.push_str(&format!("generated_pat_{i:06}/**/*.tmp\n"));
        }
        fs::write(repo.path().join(".gitignore"), &huge_ignore).unwrap();
        fs::write(repo.path().join("src/sub/.gitignore"), &huge_ignore).unwrap();

        let cancel = GrepCancel {
            cancel_rx: None,
            worker_terminate: None,
        };
        let caller_timed_out = AtomicBool::new(false);

        // 1) Cooperative timeout during root rule loading (`OverlayIgnoreEvaluator::new`).
        let root_started = Instant::now();
        let root_res = OverlayIgnoreEvaluator::new(
            repo.path(),
            None,
            false,
            IgnoreLoadBudget::search(
                Instant::now() + Duration::from_millis(5),
                &cancel,
                &caller_timed_out,
            ),
        );
        assert!(
            matches!(root_res, Err(ScanAbort::TimedOut)),
            "expected cooperative TimedOut while parsing huge root .gitignore"
        );
        assert!(
            root_started.elapsed() < Duration::from_millis(500),
            "root ignore loading should stop promptly on deadline, took {:?}",
            root_started.elapsed()
        );

        // 2) Cooperative timeout during nested cache-miss rule loading does not poison cache.
        let eval = OverlayIgnoreEvaluator::with_ignores(
            repo.path(),
            None,
            false,
            ignore::gitignore::Gitignore::empty(),
            ignore::gitignore::Gitignore::empty(),
        );
        let nested_started = Instant::now();
        let nested_res = eval.is_ignored_checked(
            Path::new("src/sub/keep.rs"),
            false,
            IgnoreLoadBudget::search(
                Instant::now() + Duration::from_millis(5),
                &cancel,
                &caller_timed_out,
            ),
        );
        assert!(
            matches!(nested_res, Err(ScanAbort::TimedOut)),
            "expected cooperative TimedOut while parsing huge nested .gitignore"
        );
        assert!(
            nested_started.elapsed() < Duration::from_millis(500),
            "nested ignore loading should stop promptly on deadline, took {:?}",
            nested_started.elapsed()
        );
        assert!(
            !eval.dir_cache.lock().unwrap().contains_key(Path::new("src/sub")),
            "aborted rule load must not cache partial rules"
        );

        // 3) End-to-end `search_code_with_limits` starts and enforces the deadline at dispatch.
        let call_started = Instant::now();
        let timed = exec
            .search_code_with_limits(
                &SearchCodeArgs {
                    query: "rule_deadline_probe".into(),
                    path: None,
                    glob: None,
                    max_hunks: Some(3),
                    context_lines: Some(0),
                    regex: Some(false),
                },
                SearchLimits {
                    deadline: Duration::from_millis(20),
                    max_total_bytes: SEARCH_CODE_MAX_TOTAL_BYTES,
                    max_hunk_bytes: SEARCH_CODE_MAX_HUNK_BYTES,
                },
            )
            .await;
        assert!(!timed.is_error, "{}", timed.content);
        assert!(
            call_started.elapsed() < Duration::from_millis(500),
            "search_code must return promptly when deadline expires during rule loading, took {:?}",
            call_started.elapsed()
        );
        assert!(
            timed.content.contains("deadline"),
            "expected deadline notice on rule-loading timeout:\n{}",
            timed.content
        );
    }

    #[tokio::test]
    async fn search_code_preserves_regex_whitespace_caps_errors_enforces_utf8_and_ranks_nested_tests() {
        let (repo, _logs, mut exec) = make_executor();
        fs::create_dir_all(repo.path().join("src/multi")).unwrap();

        // 1) Explicit regexes preserve leading and trailing whitespace.
        fs::write(
            repo.path().join("src/ws.rs"),
            "fn top_level() {}\n    fn indented_fn() {}\nfn_joined() {}\n",
        )
        .unwrap();
        let leading_ws = exec
            .search_code(" +fn", Some("src/ws.rs"), None, Some(3), Some(0), true)
            .await;
        assert!(!leading_ws.is_error, "{}", leading_ws.content);
        assert!(
            leading_ws.content.contains("indented_fn")
                && !leading_ws.content.contains("top_level"),
            "leading whitespace in explicit regex must be preserved:\n{}",
            leading_ws.content
        );
        let trailing_ws = exec
            .search_code("fn ", Some("src/ws.rs"), None, Some(3), Some(0), true)
            .await;
        assert!(!trailing_ws.is_error, "{}", trailing_ws.content);
        assert!(
            trailing_ws.content.contains("top_level")
                && !trailing_ws.content.contains("fn_joined"),
            "trailing whitespace in explicit regex must be preserved:\n{}",
            trailing_ws.content
        );

        // 2) Errors from oversized query, regex, glob, path, or JSON args stay <= 10 KiB on UTF-8 bounds.
        let huge_query = "[".repeat(12_000);
        let huge_q_err = exec
            .search_code(&huge_query, None, None, Some(3), Some(0), true)
            .await;
        assert!(
            huge_q_err.is_error
                && huge_q_err.content.len() <= SEARCH_CODE_MAX_TOTAL_BYTES
                && huge_q_err.content.contains("exceeds maximum length"),
            "oversized query error must be bounded:\n{}",
            huge_q_err.content
        );
        let bad_regex_within_cap = "[".repeat(3_500);
        let re_err = exec
            .search_code_with_limits(
                &SearchCodeArgs {
                    query: bad_regex_within_cap,
                    path: None,
                    glob: None,
                    max_hunks: Some(3),
                    context_lines: Some(0),
                    regex: Some(true),
                },
                SearchLimits {
                    deadline: SEARCH_CODE_DEADLINE,
                    max_total_bytes: 512,
                    max_hunk_bytes: 512,
                },
            )
            .await;
        assert!(re_err.is_error);
        assert!(
            re_err.content.len() <= 512 && re_err.content.contains("invalid search_code regex"),
            "oversized regex error must be bounded (len={}):\n{}",
            re_err.content.len(),
            &re_err.content[..re_err.content.len().min(200)]
        );
        let huge_bad_glob = "[".repeat(12_000);
        let glob_err = exec
            .search_code("ws", None, Some(&huge_bad_glob), Some(3), Some(0), false)
            .await;
        assert!(glob_err.is_error && glob_err.content.len() <= SEARCH_CODE_MAX_TOTAL_BYTES);
        let huge_utf8_path = format!("../{}", "é".repeat(6_000));
        let path_err = exec
            .search_code("ws", Some(&huge_utf8_path), None, Some(3), Some(0), false)
            .await;
        assert!(path_err.is_error && path_err.content.len() <= SEARCH_CODE_MAX_TOTAL_BYTES);
        let huge_bad_json = format!("{{\"query\": \"{}\"", "é".repeat(6_000));
        let json_err = exec
            .execute_json(
                "call-bad-json",
                "search_code",
                &huge_bad_json,
                &AllowAllAuthorizer,
                ShellStreamHooks::default(),
            )
            .await;
        assert!(json_err.is_error && json_err.content.len() <= SEARCH_CODE_MAX_TOTAL_BYTES);

        // 3) Strict UTF-8 contract: non-UTF-8 files without NUL bytes are skipped during walks
        //    and return an explicit error when targeted directly.
        fs::write(
            repo.path().join("src/invalid_utf8.rs"),
            b"pub fn utf8_probe() {}\n\xff\xfe\n",
        )
        .unwrap();
        fs::write(
            repo.path().join("src/valid_utf8.rs"),
            "pub fn utf8_probe() {}\n",
        )
        .unwrap();
        let walk_utf8 = exec
            .search_code("utf8_probe", Some("src"), None, Some(5), Some(0), false)
            .await;
        assert!(!walk_utf8.is_error, "{}", walk_utf8.content);
        assert!(
            walk_utf8.content.contains("src/valid_utf8.rs")
                && !walk_utf8.content.contains("invalid_utf8.rs")
                && !walk_utf8.content.contains('\u{fffd}'),
            "directory walk must skip invalid UTF-8 files:\n{}",
            walk_utf8.content
        );
        let direct_utf8 = exec
            .search_code(
                "utf8_probe",
                Some("src/invalid_utf8.rs"),
                None,
                Some(3),
                Some(0),
                false,
            )
            .await;
        assert!(
            direct_utf8.is_error && direct_utf8.content.contains("not valid UTF-8"),
            "direct target on invalid UTF-8 file must return explicit error:\n{}",
            direct_utf8.content
        );

        // 4) Per-hunk cap smaller than hunk header reports budget omission instead of "No matches".
        let per_hunk_omitted = exec
            .search_code_with_limits(
                &SearchCodeArgs {
                    query: "utf8_probe".into(),
                    path: Some("src/valid_utf8.rs".into()),
                    glob: None,
                    max_hunks: Some(3),
                    context_lines: Some(0),
                    regex: Some(false),
                },
                SearchLimits {
                    deadline: SEARCH_CODE_DEADLINE,
                    max_total_bytes: SEARCH_CODE_MAX_TOTAL_BYTES,
                    max_hunk_bytes: 20,
                },
            )
            .await;
        assert!(!per_hunk_omitted.is_error, "{}", per_hunk_omitted.content);
        assert!(
            !per_hunk_omitted.content.contains("No matches found")
                && per_hunk_omitted.content.contains("matched 1 files"),
            "per-hunk header overflow must report budget omission, not No matches:\n{}",
            per_hunk_omitted.content
        );

        // 5) Directory search passes requested `max_hunks` (K=3) into candidate scanning so a
        //    single file with 3 separated definitions returns all 3 hunks.
        let mut three_defs = String::new();
        three_defs.push_str("pub fn tri_def_alpha() {}\n");
        for _ in 0..90 {
            three_defs.push_str("// filler line\n");
        }
        three_defs.push_str("pub fn tri_def_beta() {}\n");
        for _ in 0..90 {
            three_defs.push_str("// filler line\n");
        }
        three_defs.push_str("pub fn tri_def_gamma() {}\n");
        fs::write(repo.path().join("src/multi/three.rs"), &three_defs).unwrap();
        let dir_three = exec
            .search_code("tri_def", Some("src/multi"), None, Some(3), Some(1), false)
            .await;
        assert!(!dir_three.is_error, "{}", dir_three.content);
        assert!(
            dir_three.content.contains("tri_def_alpha")
                && dir_three.content.contains("tri_def_beta")
                && dir_three.content.contains("tri_def_gamma"),
            "directory search with max_hunks=3 must return all 3 separated definitions:\n{}",
            dir_three.content
        );

        // 6) Broad regex with no extracted scoring terms still ranks definitions above comments.
        let broad_compiled = compile_search_query(r"\w+", true).unwrap();
        assert!(broad_compiled.terms.is_empty() && broad_compiled.exact_phrase_lower.is_none());
        let broad_res = exec
            .search_code(r"\w+", Some("src/valid_utf8.rs"), None, Some(1), Some(0), true)
            .await;
        assert!(!broad_res.is_error && broad_res.content.contains("pub fn utf8_probe"));

        // 7) Nested indented `#[cfg(test)] mod` blocks are recognized and demoted relative to
        //    production definitions, while multiline raw strings and block comments are excluded.
        let nested_src = "\
mod outer {
    const FAKE_DOC: &str = r#\"
        #[cfg(test)]
        mod fake_in_raw_string {
            pub fn unrelated_raw_string_fn() {}
        }
    \"#;

    /*
        #[cfg(test)]
        mod fake_in_comment {
            pub fn unrelated_comment_fn() {}
        }
    */

    #[cfg(test)]
    mod nested_tests {
        pub fn nested_rank_probe() {
            // indented test helper
        }
    }

    pub fn nested_rank_probe() {
        // real production definition
    }
}
";
        fs::write(repo.path().join("src/nested_mod.rs"), nested_src).unwrap();
        let nested_lines: Vec<&str> = nested_src.lines().collect();
        let cancel = GrepCancel {
            cancel_rx: None,
            worker_terminate: None,
        };
        let nested_ranges = find_cfg_test_mod_ranges(
            &nested_lines,
            Instant::now() + Duration::from_secs(5),
            None,
            &cancel,
        )
        .unwrap();
        assert_eq!(
            nested_ranges,
            vec![(16, 21)],
            "only the real indented #[cfg(test)] mod block should be spanned: {nested_ranges:?}"
        );
        let nested_res = exec
            .search_code(
                "nested_rank_probe",
                Some("src/nested_mod.rs"),
                None,
                Some(1),
                Some(1),
                false,
            )
            .await;
        assert!(!nested_res.is_error, "{}", nested_res.content);
        assert!(
            nested_res.content.contains("real production definition")
                && !nested_res.content.contains("indented test helper"),
            "production definition must outrank nested #[cfg(test)] mod definition:\n{}",
            nested_res.content
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_and_search_code_via_lower_dir_symlink_respect_upper_deletions_and_replacements() {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();
        fs::create_dir_all(repo.path().join("src/real")).unwrap();
        fs::write(
            repo.path().join("src/real/keep.rs"),
            "pub fn lower_dir_symlink_probe() { /* lower keep */ }\n",
        )
        .unwrap();
        fs::write(
            repo.path().join("src/real/edited.rs"),
            "pub fn lower_dir_symlink_probe() { /* stale lower edited */ }\n",
        )
        .unwrap();
        fs::write(
            repo.path().join("src/real/dir_replaced.rs"),
            "pub fn lower_dir_symlink_probe() { /* stale lower dir replaced */ }\n",
        )
        .unwrap();
        fs::write(
            repo.path().join("src/real/sym_replaced.rs"),
            "pub fn lower_dir_symlink_probe() { /* stale lower sym replaced */ }\n",
        )
        .unwrap();
        std::os::unix::fs::symlink("real", repo.path().join("src/alias")).unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("src/real/dir_replaced.rs")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        fs::write(
            upper_dir.join("src/real/edited.rs"),
            "pub fn lower_dir_symlink_probe() { /* upper edited */ }\n",
        )
        .unwrap();
        fs::write(
            upper_dir.join("src/real/added.rs"),
            "pub fn lower_dir_symlink_probe() { /* upper added */ }\n",
        )
        .unwrap();
        fs::write(
            upper_dir.join("src/other_target.rs"),
            "pub fn lower_dir_symlink_probe() { /* upper symlink target */ }\n",
        )
        .unwrap();
        std::os::unix::fs::symlink(
            "../other_target.rs",
            upper_dir.join("src/real/sym_replaced.rs"),
        )
        .unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir: upper_dir.clone(),
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let grep_res = exec
            .grep("lower_dir_symlink_probe", Some("src/alias"), None, None, None)
            .await;
        assert!(!grep_res.is_error, "{}", grep_res.content);
        assert!(
            grep_res.content.contains("src/alias/keep.rs:1:")
                && grep_res.content.contains("src/alias/edited.rs:1:")
                && grep_res.content.contains("upper edited")
                && grep_res.content.contains("src/alias/added.rs:1:")
                && grep_res.content.contains("upper added")
                && grep_res.content.contains("src/alias/sym_replaced.rs:1:")
                && grep_res.content.contains("upper symlink target")
                && !grep_res.content.contains("stale lower edited")
                && !grep_res.content.contains("stale lower dir replaced")
                && !grep_res.content.contains("stale lower sym replaced"),
            "grep through lower dir symlink must resolve upper replacements without resurrecting lower files:\n{}",
            grep_res.content
        );

        let sc_res = exec
            .search_code(
                "lower_dir_symlink_probe",
                Some("src/alias"),
                None,
                Some(10),
                Some(0),
                false,
            )
            .await;
        assert!(!sc_res.is_error, "{}", sc_res.content);
        assert!(
            sc_res.content.contains("src/alias/keep.rs")
                && sc_res.content.contains("upper edited")
                && sc_res.content.contains("upper added")
                && sc_res.content.contains("upper symlink target")
                && !sc_res.content.contains("stale lower edited")
                && !sc_res.content.contains("stale lower dir replaced")
                && !sc_res.content.contains("stale lower sym replaced"),
            "search_code through lower dir symlink must resolve upper replacements without resurrecting lower files:\n{}",
            sc_res.content
        );

        // When Linux overlayfs is available, also verify a real `S_IFCHR` leaf whiteout inside
        // the target directory is never resurrected by `grep` or `search_code` via `src/alias`.
        #[cfg(target_os = "linux")]
        if crate::workspace::OverlayfsBackend::is_available_for(repo.path()).is_ok() {
            use crate::workspace::WorkspaceBackend as _;
            let backend = crate::workspace::OverlayfsBackend;
            let ws = backend.create_branch(repo.path(), 1371).unwrap();
            let mut ov_exec = ws.tool_executor(logs.path().to_path_buf());
            let rm_out = ov_exec
                .shell(
                    "rm-lower-dir-sym-leaf",
                    "rm src/real/dir_replaced.rs",
                    None,
                    Some(30),
                    &AllowAllAuthorizer,
                    ShellStreamHooks::default(),
                )
                .await;
            assert!(!rm_out.is_error, "rm failed: {}", rm_out.content);

            let grep_wo = ov_exec
                .grep("lower_dir_symlink_probe", Some("src/alias"), None, None, None)
                .await;
            assert!(!grep_wo.is_error, "{}", grep_wo.content);
            assert!(
                grep_wo.content.contains("src/alias/keep.rs:1:")
                    && !grep_wo.content.contains("stale lower dir replaced"),
                "leaf whiteout under lower dir symlink must not be resurrected by grep:\n{}",
                grep_wo.content
            );

            let sc_wo = ov_exec
                .search_code(
                    "lower_dir_symlink_probe",
                    Some("src/alias"),
                    None,
                    Some(10),
                    Some(0),
                    false,
                )
                .await;
            assert!(!sc_wo.is_error, "{}", sc_wo.content);
            assert!(
                sc_wo.content.contains("src/alias/keep.rs")
                    && !sc_wo.content.contains("stale lower dir replaced"),
                "leaf whiteout under lower dir symlink must not be resurrected by search_code:\n{}",
                sc_wo.content
            );
        }
    }

    #[tokio::test]
    async fn search_code_deadline_preserves_partial_hunks_and_avoids_false_no_matches() {
        let (repo, _logs, mut exec) = make_executor();
        fs::create_dir_all(repo.path().join("src/a_fast")).unwrap();
        fs::create_dir_all(repo.path().join("src/z_slow")).unwrap();
        fs::write(
            repo.path().join("src/a_fast/found.rs"),
            "pub fn partial_deadline_probe() {}\n",
        )
        .unwrap();

        // 1) Zero-match timeout emits an unambiguous deadline-reached message rather than
        //    falsely claiming "No matches found".
        let zero_timeout = exec
            .search_code_with_limits(
                &SearchCodeArgs {
                    query: "partial_deadline_probe".into(),
                    path: Some("src/a_fast/found.rs".into()),
                    glob: None,
                    max_hunks: Some(3),
                    context_lines: Some(0),
                    regex: Some(false),
                },
                SearchLimits {
                    deadline: Duration::ZERO,
                    max_total_bytes: SEARCH_CODE_MAX_TOTAL_BYTES,
                    max_hunk_bytes: SEARCH_CODE_MAX_HUNK_BYTES,
                },
            )
            .await;
        assert!(!zero_timeout.is_error, "{}", zero_timeout.content);
        assert!(
            zero_timeout.content.contains("Search deadline")
                && !zero_timeout.content.contains("No matches found"),
            "timed-out search with 0 matched files must not say 'No matches found':\n{}",
            zero_timeout.content
        );

        // 2) Shared outcome formatting returns collected partial hunks with a deadline footer
        //    whenever at least one file already matched before cutoff.
        let partial_outcome = format_search_code_outcome(
            "partial_deadline_probe",
            "src",
            3,
            SearchLimits {
                deadline: Duration::from_millis(50),
                max_total_bytes: SEARCH_CODE_MAX_TOTAL_BYTES,
                max_hunk_bytes: SEARCH_CODE_MAX_HUNK_BYTES,
            },
            1,
            vec![SearchHunk {
                path: "src/a_fast/found.rs".into(),
                start_line: 1,
                end_line: 1,
                match_line: 1,
                score: 40.0,
                lines: vec![(1, "L1: pub fn partial_deadline_probe() {}\n".into())],
            }],
            true,
        );
        assert!(!partial_outcome.is_error);
        assert!(
            partial_outcome.content.contains("src/a_fast/found.rs")
                && partial_outcome.content.contains("partial matches")
                && !partial_outcome.content.contains("No matches found"),
            "partial timeout outcome must preserve matched hunks:\n{}",
            partial_outcome.content
        );

        // 3) End-to-end timeout during directory walk with a huge nested ignore file still
        //    returns promptly and never falsely reports "No matches found".
        let mut huge_ignore = String::with_capacity(2_400_000);
        for i in 0..120_000 {
            huge_ignore.push_str(&format!("ignored_entry_{i:06}.tmp\n"));
        }
        fs::write(repo.path().join("src/z_slow/.gitignore"), &huge_ignore).unwrap();
        fs::write(
            repo.path().join("src/z_slow/late.rs"),
            "pub fn partial_deadline_probe() {}\n",
        )
        .unwrap();
        let started = Instant::now();
        let dir_timed = exec
            .search_code_with_limits(
                &SearchCodeArgs {
                    query: "partial_deadline_probe".into(),
                    path: Some("src".into()),
                    glob: None,
                    max_hunks: Some(3),
                    context_lines: Some(0),
                    regex: Some(false),
                },
                SearchLimits {
                    deadline: Duration::from_millis(25),
                    max_total_bytes: SEARCH_CODE_MAX_TOTAL_BYTES,
                    max_hunk_bytes: SEARCH_CODE_MAX_HUNK_BYTES,
                },
            )
            .await;
        assert!(!dir_timed.is_error, "{}", dir_timed.content);
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "directory walk timeout should return promptly, took {:?}",
            started.elapsed()
        );
        assert!(
            !dir_timed.content.contains("No matches found"),
            "timed-out directory walk must return partial matches or deadline notice, never 'No matches found':\n{}",
            dir_timed.content
        );
    }

    #[tokio::test]
    async fn search_code_bounds_query_size_and_literal_terms_and_prefilters_multi_term_scoring() {
        let (repo, _logs, mut exec) = make_executor();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::write(
            repo.path().join("src/multi_terms.rs"),
            "pub fn term_alpha_64() {\n    let x = term_beta_01 + a;\n}\n// comment mentioning term_beta_01\n",
        )
        .unwrap();

        // 1) More than 64 unique literal terms returns an explicit bounded error.
        let too_many_terms: String = (0..65)
            .map(|i| format!("tok_{i:02}"))
            .collect::<Vec<_>>()
            .join(" ");
        let many_err = exec
            .search_code(&too_many_terms, Some("src"), None, Some(3), Some(0), false)
            .await;
        assert!(
            many_err.is_error && many_err.content.contains("exceeding the maximum of 64"),
            "queries with >64 unique literal terms must fail explicitly:\n{}",
            many_err.content
        );

        // 2) Up to 64 unique literal terms (including 7+ terms and a 1-char word_only token)
        //    compile cleanly, match all terms, and rank definitions above comments via the
        //    multi-term lowercased prefilter.
        let mut sixty_four: Vec<String> = (0..61).map(|i| format!("filler_{i:02}")).collect();
        sixty_four.push("term_alpha_64".into());
        sixty_four.push("term_beta_01".into());
        sixty_four.push("a".into());
        assert_eq!(sixty_four.len(), 64);
        let sixty_four_query = sixty_four.join(" ");
        let ok_64 = exec
            .search_code(
                &sixty_four_query,
                Some("src/multi_terms.rs"),
                None,
                Some(2),
                Some(0),
                false,
            )
            .await;
        assert!(!ok_64.is_error, "{}", ok_64.content);
        assert!(
            ok_64.content.contains("pub fn term_alpha_64"),
            "64-term literal query must match and prioritize the definition:\n{}",
            ok_64.content
        );

        // Verify `path_has_git_segment` matches `.git` case-insensitively (aligned with safety.rs).
        assert!(path_has_git_segment(Path::new(".git/config")));
        assert!(path_has_git_segment(Path::new("sub/.GIT/info/exclude")));
        assert!(path_has_git_segment(Path::new("sub/.Git/HEAD")));
        assert!(!path_has_git_segment(Path::new("src/.gitignore")));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn grep_and_search_code_resolve_chained_lower_symlinks_and_parent_after_symlink_in_overlay()
    {
        let repo = TempDir::new().unwrap();
        let ov_root = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        fs::create_dir_all(repo.path().join(".git")).unwrap();

        // Case 1: lower has `alias -> current -> old.rs`; upper replaces `current` with a regular
        // file. Both `grep` and `search_code` on `alias` must read upper `current`, not `old.rs`.
        fs::write(
            repo.path().join("old.rs"),
            "pub fn chain_probe() { /* stale chained target */ }\n",
        )
        .unwrap();
        std::os::unix::fs::symlink("old.rs", repo.path().join("current")).unwrap();
        std::os::unix::fs::symlink("current", repo.path().join("alias")).unwrap();

        // Case 2: lower has `dir_alias -> pkg/sub`, `pkg/config.rs`, and root `config.rs`.
        // Searching `dir_alias/../config.rs` must resolve `dir_alias` before applying `..` and
        // read `pkg/config.rs` (including upper overrides), never root `config.rs`.
        fs::create_dir_all(repo.path().join("pkg/sub")).unwrap();
        fs::write(
            repo.path().join("config.rs"),
            "pub fn parent_sym_probe() { /* wrong root config */ }\n",
        )
        .unwrap();
        fs::write(
            repo.path().join("pkg/config.rs"),
            "pub fn parent_sym_probe() { /* lower pkg config */ }\n",
        )
        .unwrap();
        std::os::unix::fs::symlink("pkg/sub", repo.path().join("dir_alias")).unwrap();

        let upper_dir = ov_root.path().join("upper");
        let work_dir = ov_root.path().join("work");
        let merged_dir = ov_root.path().join("merged");
        fs::create_dir_all(upper_dir.join("pkg")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&merged_dir).unwrap();
        fs::write(
            upper_dir.join("current"),
            "pub fn chain_probe() { /* fresh upper current */ }\n",
        )
        .unwrap();
        fs::write(
            upper_dir.join("pkg/config.rs"),
            "pub fn parent_sym_probe() { /* upper pkg config */ }\n",
        )
        .unwrap();

        let mut exec = ToolExecutor::new_overlay(
            repo.path().to_path_buf(),
            OverlayMountSpec {
                lower_dir: repo.path().to_path_buf(),
                upper_dir,
                work_dir,
                merged_dir,
                read_only: false,
            },
            logs.path().to_path_buf(),
        );

        let grep_chain = exec
            .grep("chain_probe", Some("alias"), None, None, None)
            .await;
        assert!(!grep_chain.is_error, "{}", grep_chain.content);
        assert!(
            grep_chain.content.contains("fresh upper current")
                && !grep_chain.content.contains("stale chained target"),
            "grep must resolve chained lower symlinks component-by-component against upper:\n{}",
            grep_chain.content
        );

        let sc_chain = exec
            .search_code("chain_probe", Some("alias"), None, Some(5), Some(0), false)
            .await;
        assert!(!sc_chain.is_error, "{}", sc_chain.content);
        assert!(
            sc_chain.content.contains("fresh upper current")
                && !sc_chain.content.contains("stale chained target"),
            "search_code must resolve chained lower symlinks component-by-component against upper:\n{}",
            sc_chain.content
        );

        let grep_parent = exec
            .grep(
                "parent_sym_probe",
                Some("dir_alias/../config.rs"),
                None,
                None,
                None,
            )
            .await;
        assert!(!grep_parent.is_error, "{}", grep_parent.content);
        assert!(
            grep_parent.content.contains("pkg/config.rs:1:")
                && grep_parent.content.contains("upper pkg config")
                && !grep_parent.content.contains("wrong root config"),
            "grep must expand dir_alias before applying `..`:\n{}",
            grep_parent.content
        );

        let sc_parent = exec
            .search_code(
                "parent_sym_probe",
                Some("dir_alias/../config.rs"),
                None,
                Some(5),
                Some(0),
                false,
            )
            .await;
        assert!(!sc_parent.is_error, "{}", sc_parent.content);
        assert!(
            sc_parent.content.contains("pkg/config.rs")
                && sc_parent.content.contains("upper pkg config")
                && !sc_parent.content.contains("wrong root config"),
            "search_code must expand dir_alias before applying `..`:\n{}",
            sc_parent.content
        );
    }

    #[tokio::test]
    async fn search_code_timeout_handoff_preserves_hunks_when_paused_before_publication() {
        let (repo, _logs, mut exec) = make_executor();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::write(
            repo.path().join("src/handoff.rs"),
            "pub fn timeout_handoff_probe() { /* preserved hunk */ }\n",
        )
        .unwrap();

        let hook_entered = Arc::new(AtomicBool::new(false));
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let hook_flag = Arc::clone(&hook_entered);
        let release_rx = Arc::new(Mutex::new(release_rx));
        let hook: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            hook_flag.store(true, Ordering::Release);
            let _ = release_rx
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(2));
        });

        let outcome = exec
            .search_code_with_limits_and_cancel_inner(
                &SearchCodeArgs {
                    query: "timeout_handoff_probe".into(),
                    path: Some("src".into()),
                    glob: None,
                    max_hunks: Some(3),
                    context_lines: Some(0),
                    regex: Some(false),
                },
                SearchLimits {
                    deadline: Duration::from_millis(200),
                    max_total_bytes: SEARCH_CODE_MAX_TOTAL_BYTES,
                    max_hunk_bytes: SEARCH_CODE_MAX_HUNK_BYTES,
                },
                None,
                None,
                Some(hook),
            )
            .await;
        let _ = release_tx.send(());

        assert!(
            hook_entered.load(Ordering::Acquire),
            "blocking worker should reach the post-snapshot pre-publication pause before deadline"
        );
        assert!(!outcome.is_error, "{}", outcome.content);
        assert!(
            outcome.content.contains("src/handoff.rs")
                && outcome.content.contains("preserved hunk")
                && outcome.content.contains("partial matches")
                && !outcome.content.contains("no hunk fit within"),
            "timeout handoff must return preserved hunks instead of empty budget-omitted notice:\n{}",
            outcome.content
        );
    }

    #[tokio::test]
    async fn grep_and_search_code_preserve_ripgrep_ignore_precedence_and_cache_ancestor_chains() {
        let (repo, _logs, mut exec) = make_executor();
        fs::create_dir_all(repo.path().join(".git/info")).unwrap();
        fs::create_dir_all(repo.path().join("src/nested/deep")).unwrap();
        fs::create_dir_all(repo.path().join("ignored_tree/sub")).unwrap();

        // Root `.ignore` excludes `src/generated.rs`; nested `src/.gitignore` tries to whitelist
        // `!generated.rs`. Under ripgrep precedence (`.ignore` > `.gitignore`), `src/generated.rs`
        // must remain excluded while `src/keep.rs` and `src/whitelisted_by_ignore.rs` stay visible.
        fs::write(repo.path().join(".ignore"), "src/generated.rs\n").unwrap();
        fs::write(
            repo.path().join(".gitignore"),
            "src/whitelisted_by_ignore.rs\nignored_tree/\n!src/excluded_by_git_info.rs\n",
        )
        .unwrap();
        fs::write(
            repo.path().join(".git/info/exclude"),
            "src/excluded_by_git_info.rs\n",
        )
        .unwrap();
        fs::write(repo.path().join("src/.gitignore"), "!generated.rs\n").unwrap();
        fs::write(repo.path().join("src/.ignore"), "!whitelisted_by_ignore.rs\n").unwrap();

        fs::write(
            repo.path().join("src/generated.rs"),
            "pub fn ignore_prec_probe() { /* root dot ignore must win */ }\n",
        )
        .unwrap();
        fs::write(
            repo.path().join("src/keep.rs"),
            "pub fn ignore_prec_probe() { /* visible keep */ }\n",
        )
        .unwrap();
        fs::write(
            repo.path().join("src/whitelisted_by_ignore.rs"),
            "pub fn ignore_prec_probe() { /* nested dot ignore overrides root gitignore */ }\n",
        )
        .unwrap();
        fs::write(
            repo.path().join("src/excluded_by_git_info.rs"),
            "pub fn ignore_prec_probe() { /* root gitignore overrides git info exclude */ }\n",
        )
        .unwrap();
        fs::write(
            repo.path().join("ignored_tree/sub/hidden.rs"),
            "pub fn ignore_prec_probe() { /* pruned ancestor dir */ }\n",
        )
        .unwrap();

        let grep_res = exec
            .grep("ignore_prec_probe", None, None, None, None)
            .await;
        assert!(!grep_res.is_error, "{}", grep_res.content);
        assert!(
            !grep_res.content.contains("src/generated.rs")
                && !grep_res.content.contains("ignored_tree/sub/hidden.rs")
                && grep_res.content.contains("src/keep.rs:1:")
                && grep_res.content.contains("src/whitelisted_by_ignore.rs:1:")
                && grep_res.content.contains("src/excluded_by_git_info.rs:1:"),
            "grep must preserve ripgrep precedence (.ignore > .gitignore > .git/info/exclude):\n{}",
            grep_res.content
        );

        let sc_res = exec
            .search_code("ignore_prec_probe", None, None, Some(10), Some(0), false)
            .await;
        assert!(!sc_res.is_error, "{}", sc_res.content);
        assert!(
            !sc_res.content.contains("src/generated.rs")
                && !sc_res.content.contains("ignored_tree/sub/hidden.rs")
                && sc_res.content.contains("src/keep.rs")
                && sc_res.content.contains("src/whitelisted_by_ignore.rs")
                && sc_res.content.contains("src/excluded_by_git_info.rs"),
            "search_code must preserve ripgrep precedence (.ignore > .gitignore > .git/info/exclude):\n{}",
            sc_res.content
        );

        // Verify per-directory cached chains and propagated `dir_ignored` state.
        let eval = OverlayIgnoreEvaluator::new(repo.path(), None, false, IgnoreLoadBudget::none())
            .unwrap();
        assert!(eval.is_ignored(Path::new("src/generated.rs"), false));
        assert!(!eval.is_ignored(Path::new("src/nested/deep/a.rs"), false));
        assert!(!eval.is_ignored(Path::new("src/nested/deep/b.rs"), false));
        assert!(eval.is_ignored(Path::new("ignored_tree/sub/hidden.rs"), false));
        let cache = eval.dir_cache.lock().unwrap();
        let deep_state = cache
            .get(Path::new("src/nested/deep"))
            .expect("deep dir state should be cached");
        assert!(!deep_state.dir_ignored);
        assert_eq!(deep_state.ignore_chain.len(), 2);
        assert_eq!(deep_state.gitignore_chain.len(), 2);
        let ignored_sub = cache
            .get(Path::new("ignored_tree/sub"))
            .expect("ignored subdir state should be cached");
        assert!(ignored_sub.dir_ignored);
    }

    #[tokio::test]
    async fn search_code_rejects_binary_file_with_nul_after_8kib_prefix() {
        let (repo, _logs, mut exec) = make_executor();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        let mut bytes = vec![b'a'; BINARY_PROBE_BYTES + 2048];
        bytes.push(b'\n');
        bytes.push(0);
        bytes.extend_from_slice(b"pub fn late_nul_binary_probe() {}\n");
        fs::write(repo.path().join("src/late_nul.rs"), &bytes).unwrap();

        let dir_res = exec
            .search_code(
                "late_nul_binary_probe",
                Some("src"),
                None,
                Some(5),
                Some(0),
                false,
            )
            .await;
        assert!(!dir_res.is_error, "{}", dir_res.content);
        assert!(
            dir_res.content.contains("No matches found")
                && !dir_res.content.contains("late_nul.rs"),
            "directory search must skip files containing a NUL byte past 8 KiB:\n{}",
            dir_res.content
        );

        let file_res = exec
            .search_code(
                "late_nul_binary_probe",
                Some("src/late_nul.rs"),
                None,
                Some(5),
                Some(0),
                false,
            )
            .await;
        assert!(
            file_res.is_error && file_res.content.contains("binary file"),
            "direct-file search must return a binary-file error when NUL appears past 8 KiB:\n{}",
            file_res.content
        );
    }

    #[tokio::test]
    async fn cfg_test_mod_range_finder_skips_commented_open_brace_in_header() {
        let cancel = GrepCancel {
            cancel_rx: None,
            worker_terminate: None,
        };
        let deadline = Instant::now() + Duration::from_secs(5);

        let inline_lines = vec![
            "#[cfg(test)] mod checks /* { */ { fn helper() { prod_after_comment_brace(); } }",
            "pub fn prod_after_comment_brace() {}",
        ];
        let inline_ranges = find_cfg_test_mod_ranges(&inline_lines, deadline, None, &cancel)
            .expect("inline range scan");
        assert_eq!(inline_ranges, vec![(1, 1)]);
        assert!(!line_in_cfg_test_ranges(&inline_ranges, 2));

        let split_lines = vec![
            "#[cfg(test)]",
            "mod checks /* { */ {",
            "    fn helper() { prod_after_comment_brace(); }",
            "}",
            "pub fn prod_after_comment_brace() {}",
        ];
        let split_ranges = find_cfg_test_mod_ranges(&split_lines, deadline, None, &cancel)
            .expect("split range scan");
        assert_eq!(split_ranges, vec![(1, 4)]);
        assert!(!line_in_cfg_test_ranges(&split_ranges, 5));

        let semi_comment_lines = vec![
            "#[cfg(test)] mod checks /* ; */ { fn helper() { prod_after_comment_brace(); } }",
            "pub fn prod_after_comment_brace() {}",
        ];
        let semi_ranges = find_cfg_test_mod_ranges(&semi_comment_lines, deadline, None, &cancel)
            .expect("commented semicolon range scan");
        assert_eq!(semi_ranges, vec![(1, 1)]);
        assert!(!line_in_cfg_test_ranges(&semi_ranges, 2));

        // Verify end-to-end ranking keeps the trailing production definition above the test call.
        let (repo, _logs, mut exec) = make_executor();
        fs::create_dir_all(repo.path().join("src")).unwrap();
        fs::write(
            repo.path().join("src/comment_brace.rs"),
            split_lines.join("\n") + "\n",
        )
        .unwrap();
        let res = exec
            .search_code(
                "prod_after_comment_brace",
                Some("src/comment_brace.rs"),
                None,
                Some(2),
                Some(0),
                false,
            )
            .await;
        assert!(!res.is_error, "{}", res.content);
        let prod_pos = res
            .content
            .find("L5: pub fn prod_after_comment_brace")
            .expect("production def must appear");
        let test_pos = res
            .content
            .find("L3:     fn helper()")
            .expect("test call must appear");
        assert!(
            prod_pos < test_pos,
            "production item after commented-brace test mod must rank first:\n{}",
            res.content
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn file_tools_preserve_filesystem_error_instead_of_git_message() {
        use std::os::unix::fs::PermissionsExt;

        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        let repo = TempDir::new().unwrap();
        let logs = TempDir::new().unwrap();
        let locked = repo.path().join("locked");
        fs::create_dir_all(&locked).unwrap();
        fs::write(locked.join("note.txt"), "hello\n").unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();

        struct RestoreMode(PathBuf);
        impl Drop for RestoreMode {
            fn drop(&mut self) {
                let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o755));
            }
        }
        let _restore = RestoreMode(locked);

        let expected_err = has_git_component(repo.path(), Path::new("locked/note.txt"))
            .unwrap_err()
            .to_string();
        let mut exec = ToolExecutor::new(repo.path().to_path_buf(), logs.path().to_path_buf());
        let outcomes = [
            (
                "view_image",
                exec.view_image("locked/note.txt", &AllowAllAuthorizer)
                    .await,
            ),
            (
                "edit",
                exec.edit("locked/note.txt", "hello", "world", &AllowAllAuthorizer)
                    .await,
            ),
            (
                "write",
                exec.write("locked/note.txt", "world\n", &AllowAllAuthorizer)
                    .await,
            ),
        ];
        for (tool_name, out) in outcomes {
            assert!(out.is_error, "{tool_name} must reject unverifiable path");
            assert!(
                !out.content.contains(".git/"),
                "{tool_name} must not misreport permission failure as .git/ access: {}",
                out.content
            );
            assert!(
                out.content.contains(&expected_err),
                "{tool_name} should preserve the exact resolver I/O error ({expected_err}), got: {}",
                out.content
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn kill_pty_process_group_terminates_session_descendants_and_ignores_unsafe_pids() {
        #[derive(Debug)]
        struct StubChild {
            pid: Option<u32>,
            killed: bool,
        }
        impl portable_pty::ChildKiller for StubChild {
            fn kill(&mut self) -> std::io::Result<()> {
                self.killed = true;
                Ok(())
            }
            fn clone_killer(&self) -> Box<dyn portable_pty::ChildKiller + Send + Sync> {
                Box::new(StubChild {
                    pid: self.pid,
                    killed: self.killed,
                })
            }
        }
        impl portable_pty::Child for StubChild {
            fn try_wait(&mut self) -> std::io::Result<Option<portable_pty::ExitStatus>> {
                Ok(None)
            }
            fn wait(&mut self) -> std::io::Result<portable_pty::ExitStatus> {
                Ok(portable_pty::ExitStatus::with_exit_code(0))
            }
            fn process_id(&self) -> Option<u32> {
                self.pid
            }
        }

        // Degenerate or overflowing PIDs (`0`, `1`, `u32::MAX` -> `-1`) must never signal the
        // caller's own process group (`0`), init (`1`), or every process owned by the UID (`-1`).
        for unsafe_pid in [None, Some(0), Some(1), Some(u32::MAX)] {
            let mut stub = StubChild {
                pid: unsafe_pid,
                killed: false,
            };
            kill_pty_process_group(&mut stub);
            assert!(stub.killed);
        }

        // Real PTY session leader + background descendant share `pgid == leader_pid` and both die.
        let pty_system = native_pty_system();
        let pair = pty_system
            .openpty(PtySize {
                rows: 24,
                cols: 80,
                pixel_width: 0,
                pixel_height: 0,
            })
            .unwrap();
        let tmp = TempDir::new().unwrap();
        let pid_file = tmp.path().join("grandchild.pid");
        let mut cmd = CommandBuilder::new(preferred_unix_shell());
        cmd.args([
            "-c",
            &format!(
                "sleep 60 </dev/null >/dev/null 2>&1 & echo $! > {}; wait",
                pid_file.display()
            ),
        ]);
        let mut child = pair.slave.spawn_command(cmd).unwrap();
        drop(pair.slave);

        let deadline = Instant::now() + Duration::from_secs(5);
        let grandchild_pid: libc::pid_t = loop {
            if let Ok(raw) = fs::read_to_string(&pid_file)
                && let Ok(parsed) = raw.trim().parse::<libc::pid_t>()
                && parsed > 1
            {
                break parsed;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for PTY grandchild PID file"
            );
            std::thread::sleep(Duration::from_millis(10));
        };

        kill_pty_process_group(child.as_mut());
        let _ = child.wait();

        let reap_deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let alive = unsafe { libc::kill(grandchild_pid, 0) } == 0;
            if !alive {
                break;
            }
            assert!(
                Instant::now() < reap_deadline,
                "PTY grandchild {grandchild_pid} survived kill_pty_process_group"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}
